// Three-Rattle Native RHI — Phase 3 Multi-Vendor Upscaler & Reflex Bridge
// Dynamically loads (zero hard PE imports):
//   - NVIDIA Streamline v2.14 (DLSS Super Resolution + Reflex Low Latency) via `sl.interposer.dll`
//   - AMD FidelityFX SDK v2.4 (FSR 3.1 / FSR 4) via `amd_fidelityfx_loader_dx12.dll`
//   - Intel XeSS v3.0 via `libxess.dll`
//   - Built-in HLSL SM 6.6 Temporal Super Resolution (TAAU + RCAS) on 100% of GPUs
#include "rhi_internal.h"

#ifdef _WIN32
#include <d3d12.h>

// Official vendored vendor C/C++ headers (types & signatures only — ZERO import library linkage!)
#include <ffx_api.h>
#include <ffx_api_types.h>
#include <dx12/ffx_api_dx12.h>
#include <ffx_upscale.h>
#include <ffx_framegeneration.h>
#include <dx12/ffx_api_framegeneration_dx12.h>

#include <sl.h>
#include <sl_core_api.h>
#include <sl_dlss.h>
#include <sl_dlss_d.h>
#include <sl_dlss_g.h>
#include <sl_reflex.h>
#include <sl_matrix_helpers.h>

#include <xess.h>
#include <xess_d3d12.h>
#include <xefg_swapchain.h>
#include <xefg_swapchain_d3d12.h>
#include <xell.h>
#include <xell_d3d12.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace threert_rhi {

namespace {

#ifdef _WIN32
bool file_exists_w(const std::wstring &path) {
    DWORD attrs = GetFileAttributesW(path.c_str());
    return attrs != INVALID_FILE_ATTRIBUTES && !(attrs & FILE_ATTRIBUTE_DIRECTORY);
}

std::wstring exe_dir_w() {
    wchar_t buf[MAX_PATH] = {};
    DWORD len = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    if (len == 0 || len >= MAX_PATH) return {};
    std::wstring s(buf, len);
    size_t slash = s.find_last_of(L"\\/");
    return (slash != std::wstring::npos) ? s.substr(0, slash) : std::wstring();
}

std::wstring parent_dir_w(const std::wstring &path) {
    size_t slash = path.find_last_of(L"\\/");
    return (slash != std::wstring::npos) ? path.substr(0, slash) : std::wstring();
}

#endif
float halton_seq(uint32_t index, uint32_t base) {
    float f = 1.0f;
    float r = 0.0f;
    uint32_t i = index;
    while (i > 0u) {
        f /= static_cast<float>(base);
        r += f * static_cast<float>(i % base);
        i /= base;
    }
    return r;
}

#ifdef _WIN32
// Reconstructs DX12 right-handed [0,1] perspective matrix in Streamline row-vector layout
sl::float4x4 make_sl_perspective_zo(float fov_y, float aspect, float z_near, float z_far) {
    float fy = 1.0f / std::tan(std::max(fov_y, 0.05f) * 0.5f);
    float fx = fy / std::max(aspect, 0.1f);
    float nf = z_far / std::max(z_near - z_far, -1e6f); // -z_far / (z_far - z_near)
    sl::float4x4 m = {};
    m[0] = sl::float4(fx,   0.0f, 0.0f,          0.0f);
    m[1] = sl::float4(0.0f, fy,   0.0f,          0.0f);
    m[2] = sl::float4(0.0f, 0.0f, nf,           -1.0f);
    m[3] = sl::float4(0.0f, 0.0f, nf * z_near,   0.0f);
    return m;
}

// ============================================================================
// Process-wide NVIDIA Streamline Loader (slInit must run at most once/process)
// ============================================================================
struct StreamlineProcessHost {
    std::mutex mtx;
    bool attempted = false;
    bool initialized = false;
    bool has_dlss_rr_plugin = false;
    bool has_dlss_g_plugin = false;
    HMODULE mod = nullptr;
    std::wstring plugin_dir;

    PFun_slInit *pfn_init = nullptr;
    PFun_slShutdown *pfn_shutdown = nullptr;
    PFun_slIsFeatureSupported *pfn_is_supported = nullptr;
    PFun_slSetD3DDevice *pfn_set_d3d_device = nullptr;
    PFun_slGetNewFrameToken *pfn_get_frame_token = nullptr;
    PFun_slSetConstants *pfn_set_constants = nullptr;
    PFun_slSetTagForFrame *pfn_set_tag_for_frame = nullptr;
    PFun_slEvaluateFeature *pfn_eval_feature = nullptr;
    PFun_slFreeResources *pfn_free_resources = nullptr;
    PFun_slGetFeatureFunction *pfn_get_feat_fn = nullptr;
    PFun_slUpgradeInterface *pfn_upgrade_interface = nullptr;
    PFun_slGetNativeInterface *pfn_get_native_interface = nullptr;

    bool ensure_loaded() {
        std::lock_guard<std::mutex> lk(mtx);
        if (attempted) return initialized;
        attempted = true;

        std::wstring path = find_upscaler_dll_path(L"sl.interposer.dll", L"streamline\\bin");
        if (path.empty()) return false;
        plugin_dir = parent_dir_w(path);

        mod = LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if (!mod) return false;

        pfn_init             = reinterpret_cast<PFun_slInit *>(GetProcAddress(mod, "slInit"));
        pfn_shutdown         = reinterpret_cast<PFun_slShutdown *>(GetProcAddress(mod, "slShutdown"));
        pfn_is_supported     = reinterpret_cast<PFun_slIsFeatureSupported *>(GetProcAddress(mod, "slIsFeatureSupported"));
        pfn_set_d3d_device   = reinterpret_cast<PFun_slSetD3DDevice *>(GetProcAddress(mod, "slSetD3DDevice"));
        pfn_get_frame_token  = reinterpret_cast<PFun_slGetNewFrameToken *>(GetProcAddress(mod, "slGetNewFrameToken"));
        pfn_set_constants    = reinterpret_cast<PFun_slSetConstants *>(GetProcAddress(mod, "slSetConstants"));
        pfn_set_tag_for_frame= reinterpret_cast<PFun_slSetTagForFrame *>(GetProcAddress(mod, "slSetTagForFrame"));
        pfn_eval_feature     = reinterpret_cast<PFun_slEvaluateFeature *>(GetProcAddress(mod, "slEvaluateFeature"));
        pfn_free_resources   = reinterpret_cast<PFun_slFreeResources *>(GetProcAddress(mod, "slFreeResources"));
        pfn_get_feat_fn      = reinterpret_cast<PFun_slGetFeatureFunction *>(GetProcAddress(mod, "slGetFeatureFunction"));
        pfn_upgrade_interface    = reinterpret_cast<PFun_slUpgradeInterface *>(GetProcAddress(mod, "slUpgradeInterface"));
        pfn_get_native_interface = reinterpret_cast<PFun_slGetNativeInterface *>(GetProcAddress(mod, "slGetNativeInterface"));

        if (!pfn_init || !pfn_is_supported || !pfn_set_d3d_device || !pfn_get_frame_token ||
            !pfn_set_constants || !pfn_set_tag_for_frame || !pfn_eval_feature || !pfn_get_feat_fn) {
            return false;
        }

        const wchar_t *dirs[1] = { plugin_dir.c_str() };
        sl::Feature feats[5] = { sl::kFeatureDLSS, sl::kFeatureReflex, sl::kFeaturePCL };
        uint32_t num_feats = 3u;
        has_dlss_rr_plugin = file_exists_w(plugin_dir + L"\\sl.dlss_d.dll");
        has_dlss_g_plugin  = file_exists_w(plugin_dir + L"\\sl.dlss_g.dll");
        if (has_dlss_rr_plugin) feats[num_feats++] = sl::kFeatureDLSS_RR;
        if (has_dlss_g_plugin)  feats[num_feats++] = sl::kFeatureDLSS_G;
        sl::Preferences pref = {};
        pref.showConsole = false;
        pref.logLevel = sl::LogLevel::eOff;
        pref.pathsToPlugins = dirs;
        pref.numPathsToPlugins = 1u;
        pref.pathToLogsAndData = nullptr;
        pref.flags = sl::PreferenceFlags::eDisableCLStateTracking
                   | sl::PreferenceFlags::eUseManualHooking
                   | sl::PreferenceFlags::eUseFrameBasedResourceTagging;
        pref.featuresToLoad = feats;
        pref.numFeaturesToLoad = num_feats;
        pref.engine = sl::EngineType::eCustom;
        pref.engineVersion = "3.0.0";
        pref.projectId = "e7a4b92c-3d18-4f5a-9c61-0e2a7f41c801";
        pref.renderAPI = sl::RenderAPI::eD3D12;

        if (pfn_init(pref, sl::kSDKVersion) != sl::Result::eOk) {
            return false;
        }
        initialized = true;
        return true;
    }
};

StreamlineProcessHost &sl_host() {
    static StreamlineProcessHost host;
    return host;
}

// ============================================================================
// Dynamic Function Pointer Typedefs for Intel XeSS / XeSS-FG / XeLL (zero import lib linkage!)
// ============================================================================
using PfnXessD3D12CreateContext = xess_result_t (*)(ID3D12Device *, xess_context_handle_t *);
using PfnXessD3D12Init          = xess_result_t (*)(xess_context_handle_t, const xess_d3d12_init_params_t *);
using PfnXessD3D12Execute       = xess_result_t (*)(xess_context_handle_t, ID3D12GraphicsCommandList *, const xess_d3d12_execute_params_t *);
using PfnXessDestroyContext     = xess_result_t (*)(xess_context_handle_t);
using PfnXessSetVelocityScale   = xess_result_t (*)(xess_context_handle_t, float, float);
using PfnXessSetJitterScale     = xess_result_t (*)(xess_context_handle_t, float, float);

using PfnXefgD3D12CreateContext         = xefg_swapchain_result_t (*)(ID3D12Device *, xefg_swapchain_handle_t *);
using PfnXefgD3D12InitFromSwapChainDesc = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, HWND, const DXGI_SWAP_CHAIN_DESC1 *, const DXGI_SWAP_CHAIN_FULLSCREEN_DESC *, ID3D12CommandQueue *, IDXGIFactory2 *, const xefg_swapchain_d3d12_init_params_t *);
using PfnXefgD3D12GetSwapChainPtr       = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, REFIID, void **);
using PfnXefgD3D12TagFrameResource      = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, ID3D12CommandList *, uint32_t, const xefg_swapchain_d3d12_resource_data_t *);
using PfnXefgTagFrameConstants          = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, uint32_t, const xefg_swapchain_frame_constant_data_t *);
using PfnXefgSetPresentId               = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, uint32_t);
using PfnXefgSetEnabled                 = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, uint32_t);
using PfnXefgGetLastPresentStatus       = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, xefg_swapchain_present_status_t *);
using PfnXefgGetProperties              = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, xefg_swapchain_properties_t *);
using PfnXefgSetLatencyReduction        = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, void *);
using PfnXefgSetUiCompositionState      = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, xefg_swapchain_ui_composition_state_t);
using PfnXefgSetNumInterpolatedFrames   = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, uint32_t);
using PfnXefgSetLoggingCallback         = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, xefg_swapchain_logging_level_t, xefg_swapchain_app_log_callback_t, void *);
using PfnXefgDestroy                    = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t);

using PfnXellD3D12CreateContext         = xell_result_t (*)(ID3D12Device *, xell_context_handle_t *);
using PfnXellDestroyContext             = xell_result_t (*)(xell_context_handle_t);
using PfnXellSetSleepMode               = xell_result_t (*)(xell_context_handle_t, const xell_sleep_params_t *);
using PfnXellSleep                      = xell_result_t (*)(xell_context_handle_t, uint32_t);
using PfnXellAddMarkerData              = xell_result_t (*)(xell_context_handle_t, uint32_t, xell_latency_marker_type_t);
using PfnXellSetLoggingCallback         = xell_result_t (*)(xell_context_handle_t, xell_logging_level_t, xell_app_log_callback_t);

static void xefg_log_callback(const char *msg, xefg_swapchain_logging_level_t level, void *) {
    static std::atomic<uint32_t> s_logs{ 0u };
    if (level < XEFG_SWAPCHAIN_LOGGING_LEVEL_WARNING) return;
    if (s_logs.fetch_add(1u, std::memory_order_relaxed) < 16u) {
        std::fprintf(stderr, "[threert_rhi][XeFG][L%u] %s\n", static_cast<unsigned>(level), msg ? msg : "");
        std::fflush(stderr);
    }
}

static void xell_log_callback(const char *msg, xell_logging_level_t level) {
    static std::atomic<uint32_t> s_logs{ 0u };
    if (level < XELL_LOGGING_LEVEL_WARNING) return;
    if (s_logs.fetch_add(1u, std::memory_order_relaxed) < 16u) {
        std::fprintf(stderr, "[threert_rhi][XeLL][L%u] %s\n", static_cast<unsigned>(level), msg ? msg : "");
        std::fflush(stderr);
    }
}

uint32_t dxgi_to_ffx_surface_format(DXGI_FORMAT fmt) {
    switch (fmt) {
        case DXGI_FORMAT_R16G16B16A16_FLOAT: return FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT;
        case DXGI_FORMAT_R10G10B10A2_UNORM:  return FFX_API_SURFACE_FORMAT_R10G10B10A2_UNORM;
        case DXGI_FORMAT_B8G8R8A8_UNORM:     return FFX_API_SURFACE_FORMAT_B8G8R8A8_UNORM;
        case DXGI_FORMAT_R8G8B8A8_UNORM:
        default:                             return FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM;
    }
}

struct CameraBasisResult {
    float fwd[3];
    float right[3];
    float up[3];
    sl::float4x4 proj;
    sl::float4x4 inv_proj;
    sl::float4x4 view;
    sl::float4x4 inv_view;
    sl::float4x4 clip_to_prev_clip;
    sl::float4x4 prev_clip_to_clip;
};

void compute_camera_basis_and_mats(const GpuSceneParamsV2 &sp, uint32_t display_w, uint32_t display_h, CameraBasisResult &out) {
    sl::float4x4 sl_vp_curr = {}, sl_inv_vp_curr = {}, sl_vp_prev = {};
    std::memcpy(&sl_vp_curr, sp.unjittered_vp, sizeof(sl_vp_curr));
    std::memcpy(&sl_vp_prev, sp.prev_unjittered_vp, sizeof(sl_vp_prev));
    sl::matrixFullInvert(sl_inv_vp_curr, sl_vp_curr);

    const float aspect = static_cast<float>(display_w) / static_cast<float>(std::max(display_h, 1u));
    out.proj = make_sl_perspective_zo(sp.camera_params[2], aspect, sp.camera_params[0], sp.camera_params[1]);
    sl::matrixFullInvert(out.inv_proj, out.proj);
    sl::matrixMul(out.clip_to_prev_clip, sl_inv_vp_curr, sl_vp_prev);
    sl::matrixFullInvert(out.prev_clip_to_clip, out.clip_to_prev_clip);
    sl::matrixMul(out.view, sl_vp_curr, out.inv_proj);
    sl::matrixFullInvert(out.inv_view, out.view);

    auto unproj_ray = [&](float nx, float ny, float out_v[3]) {
        const float *im = sp.base.inv_view_proj;
        float x = im[0] * nx + im[4] * ny + im[8]  + im[12];
        float y = im[1] * nx + im[5] * ny + im[9]  + im[13];
        float z = im[2] * nx + im[6] * ny + im[10] + im[14];
        float w = im[3] * nx + im[7] * ny + im[11] + im[15];
        float iw = (std::fabs(w) > 1e-6f) ? (1.0f / w) : 1.0f;
        out_v[0] = x * iw - sp.base.cam_pos[0];
        out_v[1] = y * iw - sp.base.cam_pos[1];
        out_v[2] = z * iw - sp.base.cam_pos[2];
        float l = std::sqrt(out_v[0] * out_v[0] + out_v[1] * out_v[1] + out_v[2] * out_v[2]);
        if (l > 1e-6f) { out_v[0] /= l; out_v[1] /= l; out_v[2] /= l; }
    };
    float cfwd[3] = { 0.0f, 0.0f, -1.0f }, crgt_p[3] = { 1.0f, 0.0f, -1.0f }, cup_p[3] = { 0.0f, 1.0f, -1.0f };
    unproj_ray(0.0f, 0.0f, cfwd);
    unproj_ray(1.0f, 0.0f, crgt_p);
    unproj_ray(0.0f, 1.0f, cup_p);
    float crgt[3] = { crgt_p[0] - cfwd[0], crgt_p[1] - cfwd[1], crgt_p[2] - cfwd[2] };
    float rdot = crgt[0] * cfwd[0] + crgt[1] * cfwd[1] + crgt[2] * cfwd[2];
    crgt[0] -= cfwd[0] * rdot; crgt[1] -= cfwd[1] * rdot; crgt[2] -= cfwd[2] * rdot;
    float rl = std::sqrt(crgt[0] * crgt[0] + crgt[1] * crgt[1] + crgt[2] * crgt[2]);
    if (rl > 1e-6f) { crgt[0] /= rl; crgt[1] /= rl; crgt[2] /= rl; } else { crgt[0] = 1.0f; crgt[1] = 0.0f; crgt[2] = 0.0f; }
    float cup[3] = {
        crgt[1] * cfwd[2] - crgt[2] * cfwd[1],
        crgt[2] * cfwd[0] - crgt[0] * cfwd[2],
        crgt[0] * cfwd[1] - crgt[1] * cfwd[0]
    };
    float up_chk = cup[0] * (cup_p[0] - cfwd[0]) + cup[1] * (cup_p[1] - cfwd[1]) + cup[2] * (cup_p[2] - cfwd[2]);
    if (up_chk < 0.0f) { cup[0] = -cup[0]; cup[1] = -cup[1]; cup[2] = -cup[2]; }

    std::memcpy(out.fwd, cfwd, sizeof(cfwd));
    std::memcpy(out.right, crgt, sizeof(crgt));
    std::memcpy(out.up, cup, sizeof(cup));
}

} // namespace

struct UpscalerState {
    uint32_t available_mask = (1u << TR_RHI_UPSCALER_TAAU);
    uint32_t adapter_vendor_id = 0u;

    // --- AMD FidelityFX SDK 2.4 (FSR 3.1 / FSR 4 + FSR 3.1/4.0.2 Frame Generation) ---
    HMODULE ffx_upscaler_mod = nullptr;
    HMODULE ffx_fg_mod = nullptr;
    HMODULE ffx_loader_mod = nullptr;
    bool ffx_fg_supported = false;
    PfnFfxCreateContext  ffx_create = nullptr;
    PfnFfxDestroyContext ffx_destroy = nullptr;
    PfnFfxConfigure      ffx_configure = nullptr;
    PfnFfxDispatch       ffx_dispatch = nullptr;
    PfnFfxQuery          ffx_query = nullptr;
    ffxContext ffx_ctx = nullptr;
    uint32_t ffx_rw = 0u, ffx_rh = 0u, ffx_dw = 0u, ffx_dh = 0u;

    // Phase 17: FSR 3.1/4.0.2 Frame Generation SwapChain + Interpolation Context
    ffxContext  ffx_fg_sc_ctx = nullptr;
    ffxContext  ffx_fg_ctx = nullptr;
    uint64_t    ffx_fg_frame_id = 0ull;
    uint32_t    ffx_fg_rw = 0u, ffx_fg_rh = 0u, ffx_fg_dw = 0u, ffx_fg_dh = 0u;
    DXGI_FORMAT ffx_fg_fmt = DXGI_FORMAT_UNKNOWN;
    bool        ffx_fg_pending_reset = true;
    bool        ffx_fg_ui_registered = false;

    // --- NVIDIA Streamline 2.14 (DLSS SR + DLSS 3.5+ Ray Reconstruction + DLSS-G / MFG + Reflex) ---
    bool sl_dlss_supported = false;
    bool sl_dlss_rr_supported = false;
    bool sl_dlss_g_supported = false;
    bool sl_reflex_supported = false;
    bool sl_device_bound = false;
    bool sl_reflex_active = false;
    bool sl_rr_active = false;
    bool sl_sc_upgraded = false;
    uint32_t sl_dlssg_max_frames_to_gen = 1u;
    uint32_t sl_last_num_to_gen = 1u;
    bool     sl_last_ui_recomp = false;
    uint32_t fg_supported_mask = 0u; // bit0=DLSS-G, bit1=FSR3-FI, bit2=XeSS-FG
    uint32_t fg_active_mode = 0u;    // 0=off, 1=DLSS-G, 2=FSR3-FI, 3=XeSS-FG
    uint32_t fg_active_multiplier = 1u;
    uint32_t fg_max_multiplier = 1u;
    uint32_t sl_viewport_id = 0u;
    uint32_t sl_dw = 0u, sl_dh = 0u, sl_quality = 99u;
    uint32_t sl_rr_dw = 0u, sl_rr_dh = 0u, sl_rr_quality = 99u;
    uint32_t sl_fps_cap = 0u;
    PFun_slDLSSSetOptions *sl_dlss_set_options = nullptr;
    PFun_slDLSSDSetOptions *sl_dlssd_set_options = nullptr;
    PFun_slDLSSGSetOptions *sl_dlssg_set_options = nullptr;
    PFun_slDLSSGGetState *sl_dlssg_get_state = nullptr;
    PFun_slReflexSetOptions *sl_reflex_set_options = nullptr;
    PFun_slReflexSleep *sl_reflex_sleep = nullptr;
    PFun_slPCLSetMarker *sl_pcl_set_marker = nullptr;

    // Phase 14.2: Cached Streamline camera/DLSS-D option state
    bool sl_cam_cache_valid = false;
    float sl_cached_vp_curr[16] = {};
    float sl_cached_vp_prev[16] = {};
    float sl_cached_cam_pos[3] = {};
    float sl_cached_cam_params[3] = {};
    uint32_t sl_cached_dw = 0u, sl_cached_dh = 0u;
    sl::Constants sl_cached_constants = {};
    sl::float4x4 sl_cached_w2c = {};
    sl::float4x4 sl_cached_c2w = {};
    bool sl_dlssd_opts_valid = false;
    sl::DLSSDOptions sl_cached_dlssd_opts = {};
    bool sl_last_rr_synced = false;
    uint32_t sl_last_reflex_mode = 99u;
    uint32_t sl_last_reflex_cap_us = 0xFFFFFFFFu;
    int      sl_last_fg_enabled = -1;
    uint32_t sl_last_fg_dw = 0u, sl_last_fg_dh = 0u, sl_last_fg_rw = 0u, sl_last_fg_rh = 0u;
    uint64_t sl_cached_token_fidx = UINT64_MAX;
    sl::FrameToken *sl_cached_token = nullptr;

    // --- Intel XeSS 3.0.2 + XeSS-FG 1.3.1 + XeLL 1.3.2 ---
    HMODULE xess_mod = nullptr;
    PfnXessD3D12CreateContext xess_create = nullptr;
    PfnXessD3D12Init xess_init = nullptr;
    PfnXessD3D12Execute xess_execute = nullptr;
    PfnXessDestroyContext xess_destroy = nullptr;
    PfnXessSetVelocityScale xess_set_vel_scale = nullptr;
    PfnXessSetJitterScale xess_set_jit_scale = nullptr;
    xess_context_handle_t xess_ctx = nullptr;
    uint32_t xess_dw = 0u, xess_dh = 0u, xess_quality = 99u;

    HMODULE xefg_mod = nullptr;
    HMODULE xell_mod = nullptr;
    bool xefg_supported = false;
    bool xell_active = false;
    PfnXefgD3D12CreateContext         xefg_create = nullptr;
    PfnXefgD3D12InitFromSwapChainDesc xefg_init_desc = nullptr;
    PfnXefgD3D12GetSwapChainPtr       xefg_get_sc = nullptr;
    PfnXefgD3D12TagFrameResource      xefg_tag_res = nullptr;
    PfnXefgTagFrameConstants          xefg_tag_const = nullptr;
    PfnXefgSetPresentId               xefg_set_pid = nullptr;
    PfnXefgSetEnabled                 xefg_set_enabled = nullptr;
    PfnXefgGetLastPresentStatus       xefg_get_status = nullptr;
    PfnXefgGetProperties              xefg_get_props = nullptr;
    PfnXefgSetLatencyReduction        xefg_set_ll = nullptr;
    PfnXefgSetUiCompositionState      xefg_set_ui_state = nullptr;
    PfnXefgSetNumInterpolatedFrames   xefg_set_num_interp = nullptr;
    PfnXefgSetLoggingCallback         xefg_set_log = nullptr;
    PfnXefgDestroy                    xefg_destroy = nullptr;
    PfnXellD3D12CreateContext         xell_create = nullptr;
    PfnXellDestroyContext             xell_destroy = nullptr;
    PfnXellSetSleepMode               xell_set_sleep = nullptr;
    PfnXellSleep                      xell_sleep = nullptr;
    PfnXellAddMarkerData              xell_add_marker = nullptr;
    PfnXellSetLoggingCallback         xell_set_log = nullptr;
    xefg_swapchain_handle_t           xefg_ctx = nullptr;
    xell_context_handle_t             xell_ctx = nullptr;
    uint32_t xefg_max_interp = 1u;
    uint32_t xefg_cur_interp = 1u;
    uint32_t xefg_present_id = 0u;
    uint32_t xefg_active_frame_id = 0u;
    bool     xefg_last_reset = false;
    bool     xell_sim_marked_for_frame = false;
    uint32_t xell_fps_cap = 0u;

    // Phase 17 unified telemetry & third-party proxy detection
    uint32_t optiscaler_detected = 0u;
    uint32_t mfg_unlocker_detected = 0u;
    uint32_t fg_last_status = 0u;
    uint32_t fg_ui_pixels_drawn = 0u;
    std::atomic<uint64_t> fg_real_frames{ 0ull };
    std::atomic<uint64_t> fg_generated_frames{ 0ull };
};

#else
} // namespace
struct UpscalerState {};
#endif

SceneState::SceneState() = default;
SceneState::~SceneState() = default;

#ifdef _WIN32
std::wstring find_upscaler_dll_path(const wchar_t *dll_name, const wchar_t *dev_subdir) {
    if (!dll_name || !*dll_name) return {};
    std::wstring ed = exe_dir_w();
    if (!ed.empty()) {
        std::wstring p1 = ed + L"\\upscalers\\" + dll_name;
        if (file_exists_w(p1)) return p1;
        std::wstring p2 = ed + L"\\" + dll_name;
        if (file_exists_w(p2)) return p2;
    }
#ifdef THREERT_VENDOR_SDK_ROOT
    if (dev_subdir && *dev_subdir) {
        std::wstring p3 = std::wstring(THREERT_VENDOR_SDK_ROOT) + L"\\" + dev_subdir + L"\\" + dll_name;
        if (file_exists_w(p3)) return p3;
    }
#endif
    return {};
}

bool init_upscaler_system(RhiContext &ctx) {
    auto &sc = *ctx.scene;
    sc.upscaler = std::make_unique<UpscalerState>();
    auto &u = *sc.upscaler;

    // On Vulkan 1.3 backend, skip DX12-only vendor interposers and run built-in SM 6.6 SPIR-V TAAU + RCAS cleanly
    if (ctx.caps.backend_id != TR_RHI_BACKEND_D3D12) {
        sc.temporal_stats.available_backends = u.available_mask;
        return true;
    }

    DXGI_ADAPTER_DESC1 ad = {};
    if (ctx.adapter && SUCCEEDED(ctx.adapter->GetDesc1(&ad))) {
        u.adapter_vendor_id = ad.VendorId;
    }

    // 1. Probe AMD FidelityFX SDK 2.4 (`amd_fidelityfx_loader_dx12.dll` + `amd_fidelityfx_upscaler_dx12.dll`)
    {
        std::wstring loader_p = find_upscaler_dll_path(L"amd_fidelityfx_loader_dx12.dll", L"fidelityfx\\bin");
        if (!loader_p.empty()) {
            std::wstring dir = parent_dir_w(loader_p);
            std::wstring up_p = dir + L"\\amd_fidelityfx_upscaler_dx12.dll";
            if (file_exists_w(up_p)) {
                u.ffx_upscaler_mod = LoadLibraryExW(up_p.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
            }
            std::wstring fg_p = dir + L"\\amd_fidelityfx_framegeneration_dx12.dll";
            if (file_exists_w(fg_p)) {
                u.ffx_fg_mod = LoadLibraryExW(fg_p.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
            }
            u.ffx_loader_mod = LoadLibraryExW(loader_p.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
            if (u.ffx_loader_mod) {
                u.ffx_create    = reinterpret_cast<PfnFfxCreateContext>(GetProcAddress(u.ffx_loader_mod, "ffxCreateContext"));
                u.ffx_destroy   = reinterpret_cast<PfnFfxDestroyContext>(GetProcAddress(u.ffx_loader_mod, "ffxDestroyContext"));
                u.ffx_configure = reinterpret_cast<PfnFfxConfigure>(GetProcAddress(u.ffx_loader_mod, "ffxConfigure"));
                u.ffx_dispatch  = reinterpret_cast<PfnFfxDispatch>(GetProcAddress(u.ffx_loader_mod, "ffxDispatch"));
                u.ffx_query     = reinterpret_cast<PfnFfxQuery>(GetProcAddress(u.ffx_loader_mod, "ffxQuery"));
                if (u.ffx_create && u.ffx_destroy && u.ffx_dispatch) {
                    u.available_mask |= (1u << TR_RHI_UPSCALER_FSR);
                    ctx.caps.vendor_dll_flags |= TR_RHI_DLL_FIDELITYFX;
                    if (u.ffx_fg_mod && u.ffx_configure) {
                        u.ffx_fg_supported = true;
                        u.fg_supported_mask |= 2u;
                    }
                }
            }
        }
    }

    // 2. Probe NVIDIA Streamline 2.14 (`sl.interposer.dll` -> DLSS + Reflex)
    if (u.adapter_vendor_id == 0x10DEu) {
        auto &slh = sl_host();
        if (slh.ensure_loaded()) {
            sl::AdapterInfo ainfo = {};
            ainfo.deviceLUID = reinterpret_cast<uint8_t *>(&ad.AdapterLuid);
            ainfo.deviceLUIDSizeInBytes = sizeof(LUID);
            if (slh.pfn_is_supported(sl::kFeatureDLSS, ainfo) == sl::Result::eOk) {
                u.sl_dlss_supported = true;
                u.available_mask |= (1u << TR_RHI_UPSCALER_DLSS);
                ctx.caps.vendor_dll_flags |= TR_RHI_DLL_STREAMLINE;
            }
            if (slh.pfn_is_supported(sl::kFeatureReflex, ainfo) == sl::Result::eOk) {
                u.sl_reflex_supported = true;
            }
            if (slh.has_dlss_rr_plugin && slh.pfn_is_supported(sl::kFeatureDLSS_RR, ainfo) == sl::Result::eOk) {
                u.sl_dlss_rr_supported = true;
            }
            if (slh.has_dlss_g_plugin && slh.pfn_is_supported(sl::kFeatureDLSS_G, ainfo) == sl::Result::eOk) {
                u.sl_dlss_g_supported = true;
                u.fg_supported_mask |= 1u;
            }
        }
    }

    // 3. Probe Intel XeSS 3.0.2 (`libxess.dll`) + XeSS-FG 1.3.1 (`libxess_fg.dll`) + XeLL (`libxell.dll`)
    {
        std::wstring xp = find_upscaler_dll_path(L"libxess.dll", L"xess\\bin");
        if (!xp.empty()) {
            u.xess_mod = LoadLibraryExW(xp.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
            if (u.xess_mod) {
                u.xess_create        = reinterpret_cast<PfnXessD3D12CreateContext>(GetProcAddress(u.xess_mod, "xessD3D12CreateContext"));
                u.xess_init          = reinterpret_cast<PfnXessD3D12Init>(GetProcAddress(u.xess_mod, "xessD3D12Init"));
                u.xess_execute       = reinterpret_cast<PfnXessD3D12Execute>(GetProcAddress(u.xess_mod, "xessD3D12Execute"));
                u.xess_destroy       = reinterpret_cast<PfnXessDestroyContext>(GetProcAddress(u.xess_mod, "xessDestroyContext"));
                u.xess_set_vel_scale = reinterpret_cast<PfnXessSetVelocityScale>(GetProcAddress(u.xess_mod, "xessSetVelocityScale"));
                u.xess_set_jit_scale = reinterpret_cast<PfnXessSetJitterScale>(GetProcAddress(u.xess_mod, "xessSetJitterScale"));
                if (u.xess_create && u.xess_init && u.xess_execute && u.xess_destroy) {
                    u.available_mask |= (1u << TR_RHI_UPSCALER_XESS);
                    ctx.caps.vendor_dll_flags |= TR_RHI_DLL_XESS;
                }
            }
        }
        std::wstring xell_p = find_upscaler_dll_path(L"libxell.dll", L"xess\\bin");
        std::wstring xefg_p = find_upscaler_dll_path(L"libxess_fg.dll", L"xess\\bin");
        if (!xell_p.empty() && !xefg_p.empty()) {
            u.xell_mod = LoadLibraryExW(xell_p.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
            u.xefg_mod = LoadLibraryExW(xefg_p.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
            if (u.xell_mod && u.xefg_mod) {
                u.xell_create         = reinterpret_cast<PfnXellD3D12CreateContext>(GetProcAddress(u.xell_mod, "xellD3D12CreateContext"));
                u.xell_destroy        = reinterpret_cast<PfnXellDestroyContext>(GetProcAddress(u.xell_mod, "xellDestroyContext"));
                u.xell_set_sleep      = reinterpret_cast<PfnXellSetSleepMode>(GetProcAddress(u.xell_mod, "xellSetSleepMode"));
                u.xell_sleep          = reinterpret_cast<PfnXellSleep>(GetProcAddress(u.xell_mod, "xellSleep"));
                u.xell_add_marker     = reinterpret_cast<PfnXellAddMarkerData>(GetProcAddress(u.xell_mod, "xellAddMarkerData"));
                u.xell_set_log        = reinterpret_cast<PfnXellSetLoggingCallback>(GetProcAddress(u.xell_mod, "xellSetLoggingCallback"));

                u.xefg_create         = reinterpret_cast<PfnXefgD3D12CreateContext>(GetProcAddress(u.xefg_mod, "xefgSwapChainD3D12CreateContext"));
                u.xefg_init_desc      = reinterpret_cast<PfnXefgD3D12InitFromSwapChainDesc>(GetProcAddress(u.xefg_mod, "xefgSwapChainD3D12InitFromSwapChainDesc"));
                u.xefg_get_sc         = reinterpret_cast<PfnXefgD3D12GetSwapChainPtr>(GetProcAddress(u.xefg_mod, "xefgSwapChainD3D12GetSwapChainPtr"));
                u.xefg_tag_res        = reinterpret_cast<PfnXefgD3D12TagFrameResource>(GetProcAddress(u.xefg_mod, "xefgSwapChainD3D12TagFrameResource"));
                u.xefg_tag_const      = reinterpret_cast<PfnXefgTagFrameConstants>(GetProcAddress(u.xefg_mod, "xefgSwapChainTagFrameConstants"));
                u.xefg_set_pid        = reinterpret_cast<PfnXefgSetPresentId>(GetProcAddress(u.xefg_mod, "xefgSwapChainSetPresentId"));
                u.xefg_set_enabled    = reinterpret_cast<PfnXefgSetEnabled>(GetProcAddress(u.xefg_mod, "xefgSwapChainSetEnabled"));
                u.xefg_get_status     = reinterpret_cast<PfnXefgGetLastPresentStatus>(GetProcAddress(u.xefg_mod, "xefgSwapChainGetLastPresentStatus"));
                u.xefg_get_props      = reinterpret_cast<PfnXefgGetProperties>(GetProcAddress(u.xefg_mod, "xefgSwapChainGetProperties"));
                u.xefg_set_ll         = reinterpret_cast<PfnXefgSetLatencyReduction>(GetProcAddress(u.xefg_mod, "xefgSwapChainSetLatencyReduction"));
                u.xefg_set_ui_state   = reinterpret_cast<PfnXefgSetUiCompositionState>(GetProcAddress(u.xefg_mod, "xefgSwapChainSetUiCompositionState"));
                u.xefg_set_num_interp = reinterpret_cast<PfnXefgSetNumInterpolatedFrames>(GetProcAddress(u.xefg_mod, "xefgSwapChainSetNumInterpolatedFrames"));
                u.xefg_set_log        = reinterpret_cast<PfnXefgSetLoggingCallback>(GetProcAddress(u.xefg_mod, "xefgSwapChainSetLoggingCallback"));
                u.xefg_destroy        = reinterpret_cast<PfnXefgDestroy>(GetProcAddress(u.xefg_mod, "xefgSwapChainDestroy"));

                if (u.xell_create && u.xell_destroy && u.xell_set_sleep && u.xell_sleep && u.xell_add_marker &&
                    u.xefg_create && u.xefg_init_desc && u.xefg_get_sc && u.xefg_tag_res && u.xefg_tag_const &&
                    u.xefg_set_pid && u.xefg_set_enabled && u.xefg_get_status && u.xefg_get_props &&
                    u.xefg_set_ll && u.xefg_destroy && ctx.d3d_device)
                {
                    xefg_swapchain_handle_t probe_h = nullptr;
                    if (u.xefg_create(ctx.d3d_device.Get(), &probe_h) == XEFG_SWAPCHAIN_RESULT_SUCCESS && probe_h) {
                        xefg_swapchain_properties_t props = {};
                        if (u.xefg_get_props(probe_h, &props) == XEFG_SWAPCHAIN_RESULT_SUCCESS && props.maxSupportedInterpolations >= 1u) {
                            u.xefg_max_interp = std::min<uint32_t>(props.maxSupportedInterpolations, 5u);
                        } else {
                            u.xefg_max_interp = 1u;
                        }
                        u.xefg_destroy(probe_h);
                        u.xefg_supported = true;
                        u.fg_supported_mask |= 4u;
                    }
                }
            }
        }
    }

    // 4. Detect optional user-dropped OptiScaler / MFG-Unlocker interop proxies (zero bundled mod DLLs)
    {
        const std::wstring ed = exe_dir_w();
        if (GetModuleHandleW(L"OptiScaler.dll") != nullptr ||
            (!ed.empty() && (file_exists_w(ed + L"\\OptiScaler.ini") || file_exists_w(ed + L"\\dxgi.dll")))) {
            u.optiscaler_detected = 1u;
        }
        if (GetModuleHandleW(L"dlssg_to_fsr3_amd_is_better.dll") != nullptr ||
            GetModuleHandleW(L"nvngx_dlssg_unlocker.dll") != nullptr ||
            (!ed.empty() && file_exists_w(ed + L"\\MFG-Unlocker.ini"))) {
            u.mfg_unlocker_detected = 1u;
        }
    }

    sc.temporal_stats.available_backends = u.available_mask;
    sc.nextgen_stats.dlss_rr_supported = u.sl_dlss_rr_supported ? 1u : 0u;
    sc.nextgen_stats.frame_gen_supported_mask = u.fg_supported_mask;
    sc.nextgen_stats.frame_gen_multiplier = 1u;
    fg_sync_phase17_stats(ctx);
    return true;
}

void shutdown_upscaler_system(RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->upscaler) return;
    fg_destroy_swapchain_proxy(ctx);
    if (ctx.device) ctx.device->waitForIdle();
    auto &u = *ctx.scene->upscaler;

    if (u.ffx_ctx && u.ffx_destroy) {
        u.ffx_destroy(&u.ffx_ctx, nullptr);
        u.ffx_ctx = nullptr;
    }
    if (u.xess_ctx && u.xess_destroy) {
        u.xess_destroy(u.xess_ctx);
        u.xess_ctx = nullptr;
    }
    if (u.sl_device_bound) {
        auto &slh = sl_host();
        if (slh.pfn_free_resources) {
            slh.pfn_free_resources(sl::kFeatureDLSS, sl::ViewportHandle(u.sl_viewport_id));
            if (u.sl_dlss_rr_supported) {
                slh.pfn_free_resources(sl::kFeatureDLSS_RR, sl::ViewportHandle(u.sl_viewport_id));
            }
            if (u.sl_dlss_g_supported) {
                slh.pfn_free_resources(sl::kFeatureDLSS_G, sl::ViewportHandle(u.sl_viewport_id));
            }
        }
        u.sl_device_bound = false;
    }
    if (u.xefg_mod) {
        FreeLibrary(u.xefg_mod);
        u.xefg_mod = nullptr;
    }
    if (u.xell_mod) {
        FreeLibrary(u.xell_mod);
        u.xell_mod = nullptr;
    }
    if (u.xess_mod) {
        FreeLibrary(u.xess_mod);
        u.xess_mod = nullptr;
    }
    if (u.ffx_fg_mod) {
        FreeLibrary(u.ffx_fg_mod);
        u.ffx_fg_mod = nullptr;
    }
    if (u.ffx_loader_mod) {
        FreeLibrary(u.ffx_loader_mod);
        u.ffx_loader_mod = nullptr;
    }
    if (u.ffx_upscaler_mod) {
        FreeLibrary(u.ffx_upscaler_mod);
        u.ffx_upscaler_mod = nullptr;
    }
    ctx.scene->upscaler.reset();
}

uint32_t upscaler_available_mask(const RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->upscaler) return (1u << TR_RHI_UPSCALER_TAAU);
    return ctx.scene->upscaler->available_mask;
}

bool upscaler_reflex_active(const RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->upscaler) return false;
    return ctx.scene->upscaler->sl_reflex_active;
}

bool upscaler_rr_supported(const RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->upscaler) return false;
    return ctx.scene->upscaler->sl_dlss_rr_supported;
}

bool upscaler_rr_will_run(const RhiContext &ctx, bool any_rt_active) {
    if (!any_rt_active || !ctx.scene || !ctx.scene->upscaler) return false;
    const auto &sc = *ctx.scene;
    if (sc.nextgen_cfg.ray_reconstruction_mode == 0u) return false;
    if (!sc.upscaler->sl_dlss_rr_supported) return false;
    uint32_t desired = select_active_upscaler(ctx, sc.temporal_cfg.upscaler_mode);
    return desired == TR_RHI_UPSCALER_DLSS;
}

uint32_t upscaler_frame_gen_supported_mask(const RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->upscaler) return 0u;
    return ctx.scene->upscaler->fg_supported_mask;
}

uint32_t upscaler_frame_gen_active(const RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->upscaler) return 0u;
    return ctx.scene->upscaler->fg_active_mode;
}

void upscaler_sync_nextgen_stats(RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->upscaler) return;
    auto &sc = *ctx.scene;
    const auto &u = *sc.upscaler;
    sc.nextgen_stats.dlss_rr_supported = u.sl_dlss_rr_supported ? 1u : 0u;
    sc.nextgen_stats.dlss_rr_active = u.sl_rr_active ? 1u : 0u;
    sc.nextgen_stats.frame_gen_supported_mask = u.fg_supported_mask;
    sc.nextgen_stats.frame_gen_active = u.fg_active_mode;
    sc.nextgen_stats.frame_gen_multiplier = (u.fg_active_mode != 0u) ? std::max(u.fg_active_multiplier, 2u) : 1u;
    fg_sync_phase17_stats(ctx);
}

uint32_t select_active_upscaler(const RhiContext &ctx, uint32_t requested) {
    if (requested == TR_RHI_UPSCALER_OFF) return TR_RHI_UPSCALER_OFF;
    uint32_t avail = upscaler_available_mask(ctx);
    uint32_t vendor = (ctx.scene && ctx.scene->upscaler) ? ctx.scene->upscaler->adapter_vendor_id : 0u;

    if (requested == TR_RHI_UPSCALER_AUTO) {
        // Vendor-optimal order: NVIDIA -> DLSS, Intel -> XeSS, AMD/other -> FSR, then cross-vendor fallbacks -> TAAU
        if (vendor == 0x10DEu && (avail & (1u << TR_RHI_UPSCALER_DLSS))) return TR_RHI_UPSCALER_DLSS;
        if (vendor == 0x8086u && (avail & (1u << TR_RHI_UPSCALER_XESS))) return TR_RHI_UPSCALER_XESS;
        if (avail & (1u << TR_RHI_UPSCALER_FSR))  return TR_RHI_UPSCALER_FSR;
        if (avail & (1u << TR_RHI_UPSCALER_XESS)) return TR_RHI_UPSCALER_XESS;
        if (avail & (1u << TR_RHI_UPSCALER_DLSS)) return TR_RHI_UPSCALER_DLSS;
        return TR_RHI_UPSCALER_TAAU;
    }

    if (requested <= TR_RHI_UPSCALER_XESS && (avail & (1u << requested))) {
        return requested;
    }
    return TR_RHI_UPSCALER_TAAU;
}

#else
// SPIR-V TAAU + RCAS needs no vendor runtime or interposer state.
uint32_t upscaler_available_mask(const RhiContext &) { return 1u << TR_RHI_UPSCALER_TAAU; }
bool init_upscaler_system(RhiContext &ctx) {
    if (!ctx.scene) return false;
    ctx.scene->temporal_stats.available_backends = upscaler_available_mask(ctx);
    return true;
}
void shutdown_upscaler_system(RhiContext &) {}
uint32_t select_active_upscaler(const RhiContext &, uint32_t requested) {
    return requested == TR_RHI_UPSCALER_OFF ? TR_RHI_UPSCALER_OFF : TR_RHI_UPSCALER_TAAU;
}
#endif

void compute_render_resolution(
    uint32_t display_w,
    uint32_t display_h,
    uint32_t active_upscaler,
    uint32_t quality_mode,
    uint32_t &out_w,
    uint32_t &out_h)
{
    if (active_upscaler == TR_RHI_UPSCALER_OFF || quality_mode == TR_RHI_QUALITY_NATIVE) {
        out_w = std::max(display_w, 64u);
        out_h = std::max(display_h, 64u);
        return;
    }
    float ratio = 1.0f;
    switch (quality_mode) {
        case TR_RHI_QUALITY_QUALITY:     ratio = 1.50f; break;
        case TR_RHI_QUALITY_BALANCED:    ratio = 1.70f; break;
        case TR_RHI_QUALITY_PERFORMANCE: ratio = 2.00f; break;
        case TR_RHI_QUALITY_ULTRA_PERF:  ratio = 3.00f; break;
        default:                         ratio = 1.00f; break;
    }
    // Round to even pixel counts >= 64 (required by DLSS, FSR, XeSS & half-res Hi-Z/GTAO!)
    uint32_t rw = static_cast<uint32_t>(std::round(static_cast<float>(display_w) / ratio));
    uint32_t rh = static_cast<uint32_t>(std::round(static_cast<float>(display_h) / ratio));
    rw = std::max((rw + 1u) & ~1u, 64u);
    rh = std::max((rh + 1u) & ~1u, 64u);
    out_w = std::min(rw, display_w);
    out_h = std::min(rh, display_h);
}

void compute_halton_jitter(
    uint64_t frame_idx,
    uint32_t render_w,
    uint32_t display_w,
    float &out_jx,
    float &out_jy)
{
    // Standard FSR/DLSS phase count: ceil(8 * (displayW / renderW)^2), clamped to [8..64]
    float ratio = static_cast<float>(std::max(display_w, 1u)) / static_cast<float>(std::max(render_w, 1u));
    uint32_t phases = static_cast<uint32_t>(std::ceil(8.0f * ratio * ratio));
    phases = std::clamp(phases, 8u, 64u);
    uint32_t idx = static_cast<uint32_t>(frame_idx % phases) + 1u;
    out_jx = halton_seq(idx, 2u) - 0.5f;
    out_jy = halton_seq(idx, 3u) - 0.5f;
}

#ifdef _WIN32
static bool ensure_ffx_context(RhiContext &ctx, uint32_t rw, uint32_t rh, uint32_t dw, uint32_t dh) {
    auto &u = *ctx.scene->upscaler;
    if (!u.ffx_create || !u.ffx_destroy || !u.ffx_dispatch) return false;
    if (u.ffx_ctx && u.ffx_rw == rw && u.ffx_rh == rh && u.ffx_dw == dw && u.ffx_dh == dh) {
        return true;
    }
    if (ctx.device) ctx.device->waitForIdle();
    if (u.ffx_ctx) {
        u.ffx_destroy(&u.ffx_ctx, nullptr);
        u.ffx_ctx = nullptr;
    }

    ffxCreateContextDescUpscale up_desc = {};
    up_desc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
    up_desc.flags = FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE | FFX_UPSCALE_ENABLE_AUTO_EXPOSURE;
    up_desc.maxRenderSize  = { rw, rh };
    up_desc.maxUpscaleSize = { dw, dh };
    up_desc.fpMessage = nullptr;

    ffxCreateBackendDX12Desc dx12_desc = {};
    dx12_desc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12;
    dx12_desc.device = ctx.d3d_device.Get();

    ffxCreateContextDescUpscaleVersion ver_desc = {};
    ver_desc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE_VERSION;
    ver_desc.version = FFX_UPSCALER_VERSION;

    up_desc.header.pNext   = &dx12_desc.header;
    dx12_desc.header.pNext = &ver_desc.header;
    ver_desc.header.pNext  = nullptr;

    ffxReturnCode_t rc = u.ffx_create(&u.ffx_ctx, &up_desc.header, nullptr);
    if (rc != FFX_API_RETURN_OK || !u.ffx_ctx) {
        // Retry without optional version extension in case provider expects base descriptors
        dx12_desc.header.pNext = nullptr;
        rc = u.ffx_create(&u.ffx_ctx, &up_desc.header, nullptr);
    }
    if (rc != FFX_API_RETURN_OK || !u.ffx_ctx) {
        u.ffx_ctx = nullptr;
        return false;
    }
    u.ffx_rw = rw; u.ffx_rh = rh; u.ffx_dw = dw; u.ffx_dh = dh;
    return true;
}

static bool ensure_sl_context(RhiContext &ctx, uint32_t quality_mode, uint32_t dw, uint32_t dh) {
    auto &u = *ctx.scene->upscaler;
    auto &slh = sl_host();
    if (!u.sl_dlss_supported || !slh.initialized) return false;

    if (!u.sl_device_bound) {
        if (slh.pfn_set_d3d_device(ctx.d3d_device.Get()) != sl::Result::eOk) {
            return false;
        }
        void *fn_dlss = nullptr;
        if (slh.pfn_get_feat_fn(sl::kFeatureDLSS, "slDLSSSetOptions", fn_dlss) != sl::Result::eOk || !fn_dlss) {
            return false;
        }
        u.sl_dlss_set_options = reinterpret_cast<PFun_slDLSSSetOptions *>(fn_dlss);

        if (u.sl_reflex_supported) {
            void *fn_rset = nullptr;
            void *fn_rsleep = nullptr;
            if (slh.pfn_get_feat_fn(sl::kFeatureReflex, "slReflexSetOptions", fn_rset) == sl::Result::eOk && fn_rset) {
                u.sl_reflex_set_options = reinterpret_cast<PFun_slReflexSetOptions *>(fn_rset);
            }
            if (slh.pfn_get_feat_fn(sl::kFeatureReflex, "slReflexSleep", fn_rsleep) == sl::Result::eOk && fn_rsleep) {
                u.sl_reflex_sleep = reinterpret_cast<PFun_slReflexSleep *>(fn_rsleep);
            }
            void *fn_pcl = nullptr;
            if (slh.pfn_get_feat_fn(sl::kFeaturePCL, "slPCLSetMarker", fn_pcl) == sl::Result::eOk && fn_pcl) {
                u.sl_pcl_set_marker = reinterpret_cast<PFun_slPCLSetMarker *>(fn_pcl);
            }
        }
        if (u.sl_dlss_rr_supported) {
            void *fn_rr = nullptr;
            if (slh.pfn_get_feat_fn(sl::kFeatureDLSS_RR, "slDLSSDSetOptions", fn_rr) == sl::Result::eOk && fn_rr) {
                u.sl_dlssd_set_options = reinterpret_cast<PFun_slDLSSDSetOptions *>(fn_rr);
            }
        }
        if (u.sl_dlss_g_supported) {
            void *fn_fg_set = nullptr;
            void *fn_fg_get = nullptr;
            if (slh.pfn_get_feat_fn(sl::kFeatureDLSS_G, "slDLSSGSetOptions", fn_fg_set) == sl::Result::eOk && fn_fg_set) {
                u.sl_dlssg_set_options = reinterpret_cast<PFun_slDLSSGSetOptions *>(fn_fg_set);
            }
            if (slh.pfn_get_feat_fn(sl::kFeatureDLSS_G, "slDLSSGGetState", fn_fg_get) == sl::Result::eOk && fn_fg_get) {
                u.sl_dlssg_get_state = reinterpret_cast<PFun_slDLSSGGetState *>(fn_fg_get);
            }
        }
        u.sl_device_bound = true;
    }

    // Configure NVIDIA Reflex Low Latency + optional driver FPS cap ONLY when mode or cap actually changes
    // (avoids a kernel-mode NVAPI driver escape on every frame!).
    // Note: DLSS-G Frame Generation strictly requires Reflex Low Latency active!
    if (u.sl_reflex_set_options) {
        uint32_t fg_req = ctx.scene->nextgen_cfg.frame_gen_mode;
        bool want_dlss_g = u.sl_dlss_g_supported && (fg_req == TR_RHI_FG_AUTO || fg_req == TR_RHI_FG_DLSS_G);
        uint32_t rm = ctx.scene->temporal_cfg.reflex_mode;
        if (want_dlss_g && rm == 0u) rm = 1u;
        const uint32_t cap_us = (u.sl_fps_cap > 0u) ? (1000000u / u.sl_fps_cap) : 0u;
        if (rm != u.sl_last_reflex_mode || cap_us != u.sl_last_reflex_cap_us) {
            sl::ReflexOptions ro = {};
            ro.mode = (rm == 2u) ? sl::ReflexMode::eLowLatencyWithBoost
                    : (rm == 1u) ? sl::ReflexMode::eLowLatency
                                 : sl::ReflexMode::eOff;
            ro.frameLimitUs = cap_us;
            if (u.sl_reflex_set_options(ro) == sl::Result::eOk) {
                u.sl_reflex_active = (rm > 0u);
                u.sl_last_reflex_mode = rm;
                u.sl_last_reflex_cap_us = cap_us;
            }
        }
    }

    // Configure DLSS-G / RTX 50 MFG Frame Generation ONLY when toggle, multiplier, or resolution changes
    // AND Streamline owns the HWND swapchain proxy (never clobber FSR 3.1 / XeSS-FG when combined with DLSS SR!)
    if (u.sl_dlss_g_supported && u.sl_dlssg_set_options && ctx.fg_proxy_kind == TR_RHI_FG_PROXY_STREAMLINE) {
        uint32_t fg_req = ctx.scene->phase17_cfg.fg_mode != TR_RHI_FG_OFF
            ? ctx.scene->phase17_cfg.fg_mode
            : ctx.scene->nextgen_cfg.frame_gen_mode;
        bool enable_fg = u.sl_reflex_active && u.sl_sc_upgraded &&
                         (fg_req == TR_RHI_FG_AUTO || fg_req == TR_RHI_FG_DLSS_G);
        uint32_t max_gen = std::max(u.sl_dlssg_max_frames_to_gen, 1u);
        if (u.sl_dlssg_get_state) {
            sl::DLSSGState st = {};
            if (u.sl_dlssg_get_state(sl::ViewportHandle(u.sl_viewport_id), st, nullptr) == sl::Result::eOk &&
                st.numFramesToGenerateMax >= 1u) {
                max_gen = st.numFramesToGenerateMax;
                u.sl_dlssg_max_frames_to_gen = max_gen;
                if (max_gen > 1u) u.mfg_unlocker_detected = 1u;
            }
        }
        uint32_t req_mult = ctx.scene->phase17_cfg.fg_multiplier;
        uint32_t want_gen = (req_mult >= 2u) ? std::clamp(req_mult - 1u, 1u, max_gen) : 1u;
        const bool want_recomp = (ctx.scene->phase17_cfg.hudless_ui_split != 0u);
        const int want_i = enable_fg ? 1 : 0;
        if (want_i != u.sl_last_fg_enabled ||
            want_gen != u.sl_last_num_to_gen ||
            want_recomp != u.sl_last_ui_recomp ||
            u.sl_last_fg_dw != dw || u.sl_last_fg_dh != dh ||
            u.sl_last_fg_rw != ctx.scene->render_w || u.sl_last_fg_rh != ctx.scene->render_h) {
            sl::DLSSGOptions fg_opts = {};
            fg_opts.mode = enable_fg ? sl::DLSSGMode::eOn : sl::DLSSGMode::eOff;
            fg_opts.numFramesToGenerate = want_gen;
            fg_opts.colorWidth = dw;
            fg_opts.colorHeight = dh;
            fg_opts.mvecDepthWidth = ctx.scene->render_w;
            fg_opts.mvecDepthHeight = ctx.scene->render_h;
            fg_opts.numBackBuffers = kSwapchainBuffers;
            fg_opts.colorBufferFormat = static_cast<uint32_t>(ctx.swapchain_dxgi_fmt);
            fg_opts.hudLessBufferFormat = static_cast<uint32_t>(ctx.swapchain_dxgi_fmt);
            fg_opts.uiBufferFormat = static_cast<uint32_t>(ctx.swapchain_dxgi_fmt);
            fg_opts.enableUserInterfaceRecomposition = want_recomp ? sl::Boolean::eTrue : sl::Boolean::eFalse;
            if (u.sl_dlssg_set_options(sl::ViewportHandle(u.sl_viewport_id), fg_opts) == sl::Result::eOk) {
                u.fg_active_mode = enable_fg ? 1u : 0u;
                u.fg_active_multiplier = enable_fg ? (want_gen + 1u) : 1u;
                u.fg_max_multiplier = max_gen + 1u;
                u.sl_last_fg_enabled = want_i;
                u.sl_last_num_to_gen = want_gen;
                u.sl_last_ui_recomp = want_recomp;
                u.sl_last_fg_dw = dw;
                u.sl_last_fg_dh = dh;
                u.sl_last_fg_rw = ctx.scene->render_w;
                u.sl_last_fg_rh = ctx.scene->render_h;
            } else {
                u.fg_active_mode = 0u;
                u.fg_active_multiplier = 1u;
            }
        }
    } else if (ctx.fg_proxy_kind == TR_RHI_FG_PROXY_STREAMLINE) {
        u.fg_active_mode = 0u;
        u.fg_active_multiplier = 1u;
    }

    if (u.sl_dw == dw && u.sl_dh == dh && u.sl_quality == quality_mode) {
        return true;
    }

    sl::DLSSOptions opts = {};
    switch (quality_mode) {
        case TR_RHI_QUALITY_NATIVE:      opts.mode = sl::DLSSMode::eDLAA; break;
        case TR_RHI_QUALITY_QUALITY:     opts.mode = sl::DLSSMode::eMaxQuality; break;
        case TR_RHI_QUALITY_BALANCED:    opts.mode = sl::DLSSMode::eBalanced; break;
        case TR_RHI_QUALITY_PERFORMANCE: opts.mode = sl::DLSSMode::eMaxPerformance; break;
        case TR_RHI_QUALITY_ULTRA_PERF:  opts.mode = sl::DLSSMode::eUltraPerformance; break;
        default:                         opts.mode = sl::DLSSMode::eMaxQuality; break;
    }
    opts.outputWidth = dw;
    opts.outputHeight = dh;
    opts.preExposure = std::max(ctx.scene->temporal_cfg.exposure_bias, 1e-3f);
    opts.colorBuffersHDR = sl::Boolean::eTrue;
    opts.useAutoExposure = sl::Boolean::eTrue;
    opts.alphaUpscalingEnabled = sl::Boolean::eFalse;
    // Use DLSS 4 Transformer Preset K consistently across Performance/UltraPerf so RTX 20/30 Ampere GPUs
    // avoid Preset L/M's FP8-emulation overhead while keeping full Transformer anti-ghosting fidelity!
    opts.qualityPreset = sl::DLSSPreset::ePresetK;
    opts.balancedPreset = sl::DLSSPreset::ePresetK;
    opts.performancePreset = sl::DLSSPreset::ePresetK;
    opts.ultraPerformancePreset = sl::DLSSPreset::ePresetK;

    if (u.sl_dlss_set_options(sl::ViewportHandle(u.sl_viewport_id), opts) != sl::Result::eOk) {
        return false;
    }
    u.sl_dw = dw;
    u.sl_dh = dh;
    u.sl_quality = quality_mode;
    return true;
}

static bool ensure_xess_context(RhiContext &ctx, uint32_t quality_mode, uint32_t rw, uint32_t rh, uint32_t dw, uint32_t dh) {
    auto &u = *ctx.scene->upscaler;
    if (!u.xess_create || !u.xess_init || !u.xess_execute || !u.xess_destroy) return false;
    if (u.xess_ctx && u.xess_dw == dw && u.xess_dh == dh && u.xess_quality == quality_mode) {
        if (u.xess_set_vel_scale) u.xess_set_vel_scale(u.xess_ctx, static_cast<float>(rw), static_cast<float>(rh));
        return true;
    }
    if (ctx.device) ctx.device->waitForIdle();
    if (!u.xess_ctx) {
        if (u.xess_create(ctx.d3d_device.Get(), &u.xess_ctx) != XESS_RESULT_SUCCESS || !u.xess_ctx) {
            u.xess_ctx = nullptr;
            return false;
        }
    }

    xess_d3d12_init_params_t ip = {};
    ip.outputResolution = { dw, dh };
    switch (quality_mode) {
        case TR_RHI_QUALITY_NATIVE:      ip.qualitySetting = XESS_QUALITY_SETTING_AA; break;
        case TR_RHI_QUALITY_QUALITY:     ip.qualitySetting = XESS_QUALITY_SETTING_QUALITY; break;
        case TR_RHI_QUALITY_BALANCED:    ip.qualitySetting = XESS_QUALITY_SETTING_BALANCED; break;
        case TR_RHI_QUALITY_PERFORMANCE: ip.qualitySetting = XESS_QUALITY_SETTING_PERFORMANCE; break;
        case TR_RHI_QUALITY_ULTRA_PERF:  ip.qualitySetting = XESS_QUALITY_SETTING_ULTRA_PERFORMANCE; break;
        default:                         ip.qualitySetting = XESS_QUALITY_SETTING_QUALITY; break;
    }
    ip.initFlags = XESS_INIT_FLAG_RESPONSIVE_PIXEL_MASK | XESS_INIT_FLAG_ENABLE_AUTOEXPOSURE;
    if (u.xess_init(u.xess_ctx, &ip) != XESS_RESULT_SUCCESS) {
        return false;
    }
    if (u.xess_set_vel_scale) {
        u.xess_set_vel_scale(u.xess_ctx, static_cast<float>(rw), static_cast<float>(rh));
    }
    if (u.xess_set_jit_scale) {
        u.xess_set_jit_scale(u.xess_ctx, 1.0f, 1.0f);
    }
    u.xess_dw = dw;
    u.xess_dh = dh;
    u.xess_quality = quality_mode;
    return true;
}

bool configure_upscaler_backend(
    RhiContext &ctx,
    uint32_t active_upscaler,
    uint32_t quality_mode,
    uint32_t render_w,
    uint32_t render_h,
    uint32_t display_w,
    uint32_t display_h)
{
    if (!ctx.scene || !ctx.scene->upscaler) return false;
    if (active_upscaler == TR_RHI_UPSCALER_OFF || active_upscaler == TR_RHI_UPSCALER_TAAU) {
        return true;
    }
    if (active_upscaler == TR_RHI_UPSCALER_FSR) {
        return ensure_ffx_context(ctx, render_w, render_h, display_w, display_h);
    }
    if (active_upscaler == TR_RHI_UPSCALER_DLSS) {
        return ensure_sl_context(ctx, quality_mode, display_w, display_h);
    }
    if (active_upscaler == TR_RHI_UPSCALER_XESS) {
        return ensure_xess_context(ctx, quality_mode, render_w, render_h, display_w, display_h);
    }
    return true;
}

#else
bool configure_upscaler_backend(RhiContext &, uint32_t mode, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) {
    return mode == TR_RHI_UPSCALER_OFF || mode == TR_RHI_UPSCALER_TAAU;
}
#endif

static void dispatch_builtin_taau_rcas(SceneState &sc, nvrhi::ICommandList *cmd) {
    uint32_t write_idx = sc.taa_history_idx;
    const uint32_t gx = (sc.display_w + 7u) / 8u;
    const uint32_t gy = (sc.display_h + 7u) / 8u;

    nvrhi::ComputeState cs_t;
    cs_t.pipeline = sc.pso_taau;
    cs_t.bindings = { sc.bs_taau[write_idx] };
    cmd->setComputeState(cs_t);
    cmd->dispatch(gx, gy, 1u);

    nvrhi::ComputeState cs_r;
    cs_r.pipeline = sc.pso_rcas;
    cs_r.bindings = { sc.bs_rcas[write_idx] };
    cmd->setComputeState(cs_r);
    cmd->dispatch(gx, gy, 1u);

    sc.taa_history_idx ^= 1u;
}

#ifdef _WIN32
static void transition_inputs_for_vendor_sdk(SceneState &sc, nvrhi::ICommandList *cmd,
    nvrhi::ResourceStates input_state = nvrhi::ResourceStates::ShaderResource, bool include_gbuf_nrm = false) {
    // All vendor integrations receive hardware depth, not the linear-depth intermediate.
    cmd->setTextureState(sc.hdr_tex,      nvrhi::AllSubresources, input_state);
    cmd->setTextureState(sc.depth_tex,    nvrhi::AllSubresources, input_state);
    cmd->setTextureState(sc.motion_tex,   nvrhi::AllSubresources, input_state);
    cmd->setTextureState(sc.reactive_tex, nvrhi::AllSubresources, input_state);
    if (include_gbuf_nrm && sc.gbuf_nrm_tex) {
        cmd->setTextureState(sc.gbuf_nrm_tex, nvrhi::AllSubresources, input_state);
    }
    cmd->setTextureState(sc.upscaled_hdr_tex, nvrhi::AllSubresources, nvrhi::ResourceStates::UnorderedAccess);
    cmd->commitBarriers();
}

#endif

bool dispatch_upscaler_pass(
    RhiContext &ctx,
    nvrhi::ICommandList *cmd,
    const GpuSceneParamsV2 &sp,
    bool reset_history,
    uint32_t &out_active_used)
{
    auto &sc = *ctx.scene;
    uint32_t desired = select_active_upscaler(ctx, sc.temporal_cfg.upscaler_mode);
    out_active_used = desired;
    if (desired == TR_RHI_UPSCALER_OFF) {
        return true;
    }

#ifdef _WIN32
    auto &u = *sc.upscaler;
    ID3D12GraphicsCommandList *d3d_cmd = cmd->getNativeObject(nvrhi::ObjectTypes::D3D12_GraphicsCommandList);
    ID3D12Resource *hdr_res   = sc.hdr_tex->getNativeObject(nvrhi::ObjectTypes::D3D12_Resource);
    ID3D12Resource *depth_res = sc.depth_tex->getNativeObject(nvrhi::ObjectTypes::D3D12_Resource);
    ID3D12Resource *mv_res    = sc.motion_tex->getNativeObject(nvrhi::ObjectTypes::D3D12_Resource);
    ID3D12Resource *react_res = sc.reactive_tex->getNativeObject(nvrhi::ObjectTypes::D3D12_Resource);
    ID3D12Resource *out_res   = sc.upscaled_hdr_tex->getNativeObject(nvrhi::ObjectTypes::D3D12_Resource);

    // 1. AMD FidelityFX SDK 2.4 (FSR 3.1 / FSR 4)
    if (desired == TR_RHI_UPSCALER_FSR && d3d_cmd && ensure_ffx_context(ctx, sc.render_w, sc.render_h, sc.display_w, sc.display_h)) {
        transition_inputs_for_vendor_sdk(sc, cmd);

        ffxDispatchDescUpscale dd = {};
        dd.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
        dd.commandList = d3d_cmd;
        dd.color         = ffxApiGetResourceDX12(hdr_res,   FFX_API_RESOURCE_STATE_PIXEL_COMPUTE_READ);
        dd.depth         = ffxApiGetResourceDX12(depth_res, FFX_API_RESOURCE_STATE_PIXEL_COMPUTE_READ);
        dd.depth.description.format = FFX_API_SURFACE_FORMAT_R32_FLOAT;
        dd.depth.description.usage  = FFX_API_RESOURCE_USAGE_DEPTHTARGET;
        dd.motionVectors = ffxApiGetResourceDX12(mv_res,    FFX_API_RESOURCE_STATE_PIXEL_COMPUTE_READ);
        dd.reactive      = ffxApiGetResourceDX12(react_res, FFX_API_RESOURCE_STATE_PIXEL_COMPUTE_READ);
        dd.output        = ffxApiGetResourceDX12(out_res,   FFX_API_RESOURCE_STATE_UNORDERED_ACCESS);
        dd.jitterOffset      = { sp.jitter_params[0], sp.jitter_params[1] };
        dd.motionVectorScale = { static_cast<float>(sc.render_w), static_cast<float>(sc.render_h) };
        dd.renderSize        = { sc.render_w, sc.render_h };
        dd.upscaleSize       = { sc.display_w, sc.display_h };
        dd.enableSharpening  = (sc.temporal_cfg.sharpness > 0.01f);
        dd.sharpness         = std::clamp(sc.temporal_cfg.sharpness, 0.0f, 1.0f);
        dd.frameTimeDelta    = std::max(sp.camera_params[3], 1.0f);
        dd.preExposure       = std::max(sp.hdr_params[3], 1e-3f);
        dd.reset             = reset_history;
        dd.cameraNear        = std::max(sp.camera_params[0], 0.01f);
        dd.cameraFar         = std::max(sp.camera_params[1], dd.cameraNear + 1.0f);
        dd.cameraFovAngleVertical = std::max(sp.camera_params[2], 0.1f);
        dd.viewSpaceToMetersFactor = 1.0f;
        dd.flags = 0u;

        ffxReturnCode_t rc = u.ffx_dispatch(&u.ffx_ctx, &dd.header);
        cmd->clearState();
        if (rc == FFX_API_RETURN_OK) {
            out_active_used = TR_RHI_UPSCALER_FSR;
            return true;
        }
    }

    // 2. NVIDIA Streamline 2.14 (DLSS 3.5+ Ray Reconstruction OR DLSS Super Resolution + Reflex + DLSS-G)
    u.sl_rr_active = false;
    if (desired == TR_RHI_UPSCALER_DLSS && d3d_cmd && ensure_sl_context(ctx, sc.temporal_cfg.quality_mode, sc.display_w, sc.display_h)) {
        auto &slh = sl_host();
        const bool any_rt_on = (sc.rt_stats.rt_reflections_active || sc.rt_stats.rt_shadows_active || sc.rt_stats.rt_gi_active);
        const bool try_rr = (sc.nextgen_cfg.ray_reconstruction_mode != 0u) && any_rt_on && u.sl_dlss_rr_supported && u.sl_dlssd_set_options != nullptr;
        transition_inputs_for_vendor_sdk(sc, cmd, nvrhi::ResourceStates::ShaderResource, try_rr);

        sl::FrameToken *token = nullptr;
        if (u.sl_cached_token_fidx == sc.frame_index && u.sl_cached_token) {
            token = u.sl_cached_token;
        } else {
            uint32_t fidx32 = static_cast<uint32_t>(sc.frame_index & 0xFFFFFFFFu);
            if (slh.pfn_get_frame_token(token, &fidx32) == sl::Result::eOk && token) {
                u.sl_cached_token_fidx = sc.frame_index;
                u.sl_cached_token = token;
            }
        }
        if (token) {
            sl::ViewportHandle vp_h(u.sl_viewport_id);

            const bool sl_cam_hit =
                u.sl_cam_cache_valid &&
                u.sl_cached_dw == sc.display_w &&
                u.sl_cached_dh == sc.display_h &&
                std::memcmp(u.sl_cached_vp_curr, sp.unjittered_vp, 64u) == 0 &&
                std::memcmp(u.sl_cached_vp_prev, sp.prev_unjittered_vp, 64u) == 0 &&
                std::memcmp(u.sl_cached_cam_pos, sp.base.cam_pos, 12u) == 0 &&
                std::memcmp(u.sl_cached_cam_params, sp.camera_params, 12u) == 0;

            sl::Constants c = {};
            if (sl_cam_hit) {
                c = u.sl_cached_constants;
                c.jitterOffset = sl::float2(sp.jitter_params[0], sp.jitter_params[1]);
                c.reset = reset_history ? sl::Boolean::eTrue : sl::Boolean::eFalse;
            } else {
                sl::float4x4 sl_vp_curr = {}, sl_inv_vp_curr = {}, sl_vp_prev = {};
                std::memcpy(&sl_vp_curr, sp.unjittered_vp, sizeof(sl_vp_curr));
                std::memcpy(&sl_vp_prev, sp.prev_unjittered_vp, sizeof(sl_vp_prev));
                sl::matrixFullInvert(sl_inv_vp_curr, sl_vp_curr);

                float aspect = static_cast<float>(sc.display_w) / static_cast<float>(std::max(sc.display_h, 1u));
                c.cameraViewToClip = make_sl_perspective_zo(sp.camera_params[2], aspect, sp.camera_params[0], sp.camera_params[1]);
                sl::matrixFullInvert(c.clipToCameraView, c.cameraViewToClip);
                sl::matrixMul(c.clipToPrevClip, sl_inv_vp_curr, sl_vp_prev);
                sl::matrixFullInvert(c.prevClipToClip, c.clipToPrevClip);
                c.jitterOffset = sl::float2(sp.jitter_params[0], sp.jitter_params[1]);
                c.mvecScale    = sl::float2(1.0f, 1.0f);
                auto unproj_ray = [&](float nx, float ny, float out_v[3]) {
                    const float *im = sp.base.inv_view_proj;
                    float x = im[0] * nx + im[4] * ny + im[8]  + im[12];
                    float y = im[1] * nx + im[5] * ny + im[9]  + im[13];
                    float z = im[2] * nx + im[6] * ny + im[10] + im[14];
                    float w = im[3] * nx + im[7] * ny + im[11] + im[15];
                    float iw = (std::fabs(w) > 1e-6f) ? (1.0f / w) : 1.0f;
                    out_v[0] = x * iw - sp.base.cam_pos[0];
                    out_v[1] = y * iw - sp.base.cam_pos[1];
                    out_v[2] = z * iw - sp.base.cam_pos[2];
                    float l = std::sqrt(out_v[0] * out_v[0] + out_v[1] * out_v[1] + out_v[2] * out_v[2]);
                    if (l > 1e-6f) { out_v[0] /= l; out_v[1] /= l; out_v[2] /= l; }
                };
                float cfwd[3] = { 0.0f, 0.0f, -1.0f }, crgt_p[3] = { 1.0f, 0.0f, -1.0f }, cup_p[3] = { 0.0f, 1.0f, -1.0f };
                unproj_ray(0.0f, 0.0f, cfwd);
                unproj_ray(1.0f, 0.0f, crgt_p);
                unproj_ray(0.0f, 1.0f, cup_p);
                float crgt[3] = { crgt_p[0] - cfwd[0], crgt_p[1] - cfwd[1], crgt_p[2] - cfwd[2] };
                float rdot = crgt[0] * cfwd[0] + crgt[1] * cfwd[1] + crgt[2] * cfwd[2];
                crgt[0] -= cfwd[0] * rdot; crgt[1] -= cfwd[1] * rdot; crgt[2] -= cfwd[2] * rdot;
                float rl = std::sqrt(crgt[0] * crgt[0] + crgt[1] * crgt[1] + crgt[2] * crgt[2]);
                if (rl > 1e-6f) { crgt[0] /= rl; crgt[1] /= rl; crgt[2] /= rl; } else { crgt[0] = 1.0f; crgt[1] = 0.0f; crgt[2] = 0.0f; }
                float cup[3] = {
                    crgt[1] * cfwd[2] - crgt[2] * cfwd[1],
                    crgt[2] * cfwd[0] - crgt[0] * cfwd[2],
                    crgt[0] * cfwd[1] - crgt[1] * cfwd[0]
                };
                float up_chk = cup[0] * (cup_p[0] - cfwd[0]) + cup[1] * (cup_p[1] - cfwd[1]) + cup[2] * (cup_p[2] - cfwd[2]);
                if (up_chk < 0.0f) { cup[0] = -cup[0]; cup[1] = -cup[1]; cup[2] = -cup[2]; }

                c.cameraPos    = sl::float3(sp.base.cam_pos[0], sp.base.cam_pos[1], sp.base.cam_pos[2]);
                c.cameraUp     = sl::float3(cup[0], cup[1], cup[2]);
                c.cameraRight  = sl::float3(crgt[0], crgt[1], crgt[2]);
                c.cameraFwd    = sl::float3(cfwd[0], cfwd[1], cfwd[2]);
                c.cameraNear   = std::max(sp.camera_params[0], 0.01f);
                c.cameraFar    = std::max(sp.camera_params[1], c.cameraNear + 1.0f);
                c.cameraFOV    = std::max(sp.camera_params[2], 0.1f);
                c.cameraAspectRatio = aspect;
                c.depthInverted         = sl::Boolean::eFalse;
                c.cameraMotionIncluded  = sl::Boolean::eTrue;
                c.motionVectors3D       = sl::Boolean::eFalse;
                c.reset                 = reset_history ? sl::Boolean::eTrue : sl::Boolean::eFalse;
                c.orthographicProjection = sl::Boolean::eFalse;
                c.motionVectorsDilated  = sl::Boolean::eFalse;
                c.motionVectorsJittered = sl::Boolean::eFalse;

                sl::matrixMul(u.sl_cached_w2c, sl_vp_curr, c.clipToCameraView);
                sl::matrixFullInvert(u.sl_cached_c2w, u.sl_cached_w2c);
                std::memcpy(u.sl_cached_vp_curr, sp.unjittered_vp, 64u);
                std::memcpy(u.sl_cached_vp_prev, sp.prev_unjittered_vp, 64u);
                std::memcpy(u.sl_cached_cam_pos, sp.base.cam_pos, 12u);
                std::memcpy(u.sl_cached_cam_params, sp.camera_params, 12u);
                u.sl_cached_dw = sc.display_w;
                u.sl_cached_dh = sc.display_h;
                u.sl_cached_constants = c;
                u.sl_cam_cache_valid = true;
            }
            slh.pfn_set_constants(c, *token, vp_h);

            const uint32_t srv_state = static_cast<uint32_t>(
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            const uint32_t uav_state = static_cast<uint32_t>(D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

            sl::Resource r_in(sl::ResourceType::eTex2d, hdr_res, srv_state);
            sl::Resource r_out(sl::ResourceType::eTex2d, out_res, uav_state);
            sl::Resource r_dep(sl::ResourceType::eTex2d, depth_res, srv_state);
            sl::Resource r_mv(sl::ResourceType::eTex2d, mv_res, srv_state);
            sl::Resource r_rct(sl::ResourceType::eTex2d, react_res, srv_state);

            sl::Extent rend_ext = { 0u, 0u, sc.render_w, sc.render_h };
            sl::Extent disp_ext = { 0u, 0u, sc.display_w, sc.display_h };

            sl::ResourceTag tags[6] = {
                sl::ResourceTag(&r_in,  sl::kBufferTypeScalingInputColor,  sl::ResourceLifecycle::eValidUntilEvaluate, &rend_ext),
                sl::ResourceTag(&r_out, sl::kBufferTypeScalingOutputColor, sl::ResourceLifecycle::eValidUntilEvaluate, &disp_ext),
                sl::ResourceTag(&r_dep, sl::kBufferTypeDepth,              sl::ResourceLifecycle::eValidUntilEvaluate, &rend_ext),
                sl::ResourceTag(&r_mv,  sl::kBufferTypeMotionVectors,      sl::ResourceLifecycle::eValidUntilEvaluate, &rend_ext),
                sl::ResourceTag(&r_rct, sl::kBufferTypeReactiveMaskHint,   sl::ResourceLifecycle::eValidUntilEvaluate, &rend_ext),
                sl::ResourceTag(nullptr, sl::kBufferTypeNormalRoughness, sl::ResourceLifecycle::eValidUntilEvaluate, &rend_ext),
            };
            uint32_t tag_cnt = 5u;
            sl::Resource r_nrm = {};
            if (try_rr && sc.gbuf_nrm_tex) {
                ID3D12Resource *nrm_res = sc.gbuf_nrm_tex->getNativeObject(nvrhi::ObjectTypes::D3D12_Resource);
                if (nrm_res) {
                    r_nrm = sl::Resource(sl::ResourceType::eTex2d, nrm_res, srv_state);
                    tags[5] = sl::ResourceTag(&r_nrm, sl::kBufferTypeNormalRoughness, sl::ResourceLifecycle::eValidUntilEvaluate, &rend_ext);
                    tag_cnt = 6u;
                }
            }
            slh.pfn_set_tag_for_frame(*token, vp_h, tags, tag_cnt, d3d_cmd);

            const sl::BaseStructure *inputs[1] = { &vp_h };
            if (try_rr && tag_cnt == 6u) {
                sl::DLSSDOptions rro = {};
                switch (sc.temporal_cfg.quality_mode) {
                    case TR_RHI_QUALITY_NATIVE:      rro.mode = sl::DLSSMode::eDLAA; break;
                    case TR_RHI_QUALITY_QUALITY:     rro.mode = sl::DLSSMode::eMaxQuality; break;
                    case TR_RHI_QUALITY_BALANCED:    rro.mode = sl::DLSSMode::eBalanced; break;
                    case TR_RHI_QUALITY_PERFORMANCE: rro.mode = sl::DLSSMode::eMaxPerformance; break;
                    case TR_RHI_QUALITY_ULTRA_PERF:  rro.mode = sl::DLSSMode::eUltraPerformance; break;
                    default:                         rro.mode = sl::DLSSMode::eMaxQuality; break;
                }
                rro.outputWidth = sc.display_w;
                rro.outputHeight = sc.display_h;
                rro.preExposure = std::max(sc.temporal_cfg.exposure_bias, 1e-3f);
                rro.colorBuffersHDR = sl::Boolean::eTrue;
                rro.normalRoughnessMode = sl::DLSSDNormalRoughnessMode::ePacked;
                rro.worldToCameraView = u.sl_cached_w2c;
                rro.cameraViewToWorld = u.sl_cached_c2w;
                rro.dlaaPreset = sl::DLSSDPreset::ePresetF;
                rro.qualityPreset = sl::DLSSDPreset::ePresetF;
                rro.balancedPreset = sl::DLSSDPreset::ePresetF;
                rro.performancePreset = sl::DLSSDPreset::ePresetF;
                rro.ultraPerformancePreset = sl::DLSSDPreset::ePresetF;
                const bool opts_same = u.sl_dlssd_opts_valid && (std::memcmp(&rro, &u.sl_cached_dlssd_opts, sizeof(rro)) == 0);
                const bool opts_ok = opts_same || (u.sl_dlssd_set_options(vp_h, rro) == sl::Result::eOk);
                if (opts_ok) {
                    if (!opts_same) {
                        u.sl_cached_dlssd_opts = rro;
                        u.sl_dlssd_opts_valid = true;
                    }
                    if (slh.pfn_eval_feature(sl::kFeatureDLSS_RR, *token, inputs, 1u, d3d_cmd) == sl::Result::eOk) {
                        u.sl_rr_active = true;
                        cmd->clearState();
                        out_active_used = TR_RHI_UPSCALER_DLSS;
                        if (!u.sl_last_rr_synced) {
                            upscaler_sync_nextgen_stats(ctx);
                            u.sl_last_rr_synced = true;
                        }
                        return true;
                    }
                }
            }

            sl::Result res = slh.pfn_eval_feature(sl::kFeatureDLSS, *token, inputs, 1u, d3d_cmd);
            cmd->clearState();
            if (res == sl::Result::eOk) {
                out_active_used = TR_RHI_UPSCALER_DLSS;
                if (u.sl_last_rr_synced || sc.nextgen_stats.dlss_rr_active != 0u) {
                    upscaler_sync_nextgen_stats(ctx);
                    u.sl_last_rr_synced = false;
                }
                return true;
            }
        }
        cmd->clearState();
    }

    // 3. Intel XeSS 3.0 (`libxess.dll`)
    if (desired == TR_RHI_UPSCALER_XESS && d3d_cmd &&
        ensure_xess_context(ctx, sc.temporal_cfg.quality_mode, sc.render_w, sc.render_h, sc.display_w, sc.display_h))
    {
        // XeSS requires NON_PIXEL_SHADER_RESOURCE. Track that exact state in NVRHI;
        // post, frame generation or the fallback will request their own states when needed.
        transition_inputs_for_vendor_sdk(sc, cmd, nvrhi::ResourceStates::NonPixelShaderResource);

        xess_d3d12_execute_params_t ep = {};
        ep.pColorTexture               = hdr_res;
        ep.pVelocityTexture            = mv_res;
        ep.pDepthTexture               = depth_res;
        ep.pResponsivePixelMaskTexture = react_res;
        ep.pOutputTexture              = out_res;
        ep.jitterOffsetX               = sp.jitter_params[0];
        ep.jitterOffsetY               = sp.jitter_params[1];
        ep.exposureScale               = std::max(sp.hdr_params[3], 1e-3f);
        ep.resetHistory                = reset_history ? 1u : 0u;
        ep.inputWidth                  = sc.render_w;
        ep.inputHeight                 = sc.render_h;

        xess_result_t xr = u.xess_execute(u.xess_ctx, d3d_cmd, &ep);
        cmd->clearState();

        if (xr == XESS_RESULT_SUCCESS) {
            out_active_used = TR_RHI_UPSCALER_XESS;
            return true;
        }
    }

#else
    (void)sp;
    (void)reset_history;
#endif
    // 4. Built-in HLSL SM 6.6 TAAU + RCAS (100% GPU coverage, zero external DLLs, instant fallback!)
    dispatch_builtin_taau_rcas(sc, cmd);
    out_active_used = TR_RHI_UPSCALER_TAAU;
    return true;
}

#ifdef _WIN32
bool upscaler_reflex_sleep(RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->upscaler) return false;
    auto &u = *ctx.scene->upscaler;
    auto &slh = sl_host();
    if (!u.sl_reflex_active || !u.sl_reflex_sleep || !slh.pfn_get_frame_token) return false;
    uint32_t fidx32 = static_cast<uint32_t>((ctx.scene->frame_index + 1u) & 0xFFFFFFFFu);
    sl::FrameToken *token = nullptr;
    if (slh.pfn_get_frame_token(token, &fidx32) != sl::Result::eOk || !token) return false;
    return u.sl_reflex_sleep(*token) == sl::Result::eOk;
}

bool upscaler_reflex_set_fps_cap(RhiContext &ctx, uint32_t fps_cap) {
    if (!ctx.scene || !ctx.scene->upscaler) return false;
    auto &u = *ctx.scene->upscaler;
    u.sl_fps_cap = fps_cap;
    if (!u.sl_reflex_set_options) return false;
    uint32_t rm = ctx.scene->temporal_cfg.reflex_mode;
    const uint32_t cap_us = (fps_cap > 0u) ? (1000000u / fps_cap) : 0u;
    sl::ReflexOptions ro = {};
    ro.mode = (rm == 2u) ? sl::ReflexMode::eLowLatencyWithBoost
            : (rm == 1u) ? sl::ReflexMode::eLowLatency
                         : sl::ReflexMode::eOff;
    ro.frameLimitUs = cap_us;
    if (u.sl_reflex_set_options(ro) == sl::Result::eOk) {
        u.sl_last_reflex_mode = rm;
        u.sl_last_reflex_cap_us = cap_us;
        return true;
    }
    return false;
}

void upscaler_reflex_marker(RhiContext &ctx, uint32_t marker_kind, uint64_t frame_idx) {
    if (!ctx.scene || !ctx.scene->upscaler) return;
    auto &u = *ctx.scene->upscaler;
    auto &slh = sl_host();
    if (!u.sl_reflex_active || !u.sl_pcl_set_marker || !slh.pfn_get_frame_token) return;
    sl::PCLMarker m = sl::PCLMarker::eSimulationStart;
    switch (marker_kind) {
        case TR_RHI_REFLEX_MARKER_SIM_START:     m = sl::PCLMarker::eSimulationStart; break;
        case TR_RHI_REFLEX_MARKER_SIM_END:       m = sl::PCLMarker::eSimulationEnd; break;
        case TR_RHI_REFLEX_MARKER_SUBMIT_START:  m = sl::PCLMarker::eRenderSubmitStart; break;
        case TR_RHI_REFLEX_MARKER_SUBMIT_END:    m = sl::PCLMarker::eRenderSubmitEnd; break;
        case TR_RHI_REFLEX_MARKER_PRESENT_START: m = sl::PCLMarker::ePresentStart; break;
        case TR_RHI_REFLEX_MARKER_PRESENT_END:   m = sl::PCLMarker::ePresentEnd; break;
        default: return;
    }
    sl::FrameToken *token = nullptr;
    if (u.sl_cached_token_fidx == frame_idx && u.sl_cached_token) {
        token = u.sl_cached_token;
    } else {
        uint32_t fidx32 = static_cast<uint32_t>(frame_idx & 0xFFFFFFFFu);
        if (slh.pfn_get_frame_token(token, &fidx32) == sl::Result::eOk && token) {
            u.sl_cached_token_fidx = frame_idx;
            u.sl_cached_token = token;
        }
    }
    if (token) {
        u.sl_pcl_set_marker(m, *token);
    }
}

void upscaler_invalidate_caches(RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->upscaler) return;
    auto &u = *ctx.scene->upscaler;
    u.sl_cam_cache_valid = false;
    u.sl_dlssd_opts_valid = false;
    u.sl_cached_token_fidx = UINT64_MAX;
    u.sl_cached_token = nullptr;
    u.ffx_fg_pending_reset = true;
}

// ============================================================================
// Phase 17: Real Native Frame Generation (DLSS-G / MFG, FSR 3.1/4 FI, XeSS-FG / XeLL)
//           SwapChain Proxies, HUD-Less / UI Buffer Tagging & Telemetry
// ============================================================================

static ffxReturnCode_t ffx_fg_dispatch_callback(ffxDispatchDescFrameGeneration *params, void *pUserCtx) {
    auto *ctx = static_cast<RhiContext *>(pUserCtx);
    if (!ctx || !ctx->scene || !ctx->scene->upscaler || !params) {
        return FFX_API_RETURN_ERROR_PARAMETER;
    }
    auto &u = *ctx->scene->upscaler;
    if (!u.ffx_fg_ctx || !u.ffx_dispatch) {
        return FFX_API_RETURN_ERROR_PARAMETER;
    }
    params->reset = u.ffx_fg_pending_reset;
    u.ffx_fg_pending_reset = false;
    if (ctx->swapchain_dxgi_fmt == DXGI_FORMAT_R10G10B10A2_UNORM) {
        params->backbufferTransferFunction = FFX_API_BACKBUFFER_TRANSFER_FUNCTION_PQ;
        params->minMaxLuminance[0] = ctx->hdr_output_min_nits;
        params->minMaxLuminance[1] = std::max(ctx->caps.hdr_max_nits, 200.0f);
    } else if (ctx->swapchain_dxgi_fmt == DXGI_FORMAT_R16G16B16A16_FLOAT) {
        params->backbufferTransferFunction = FFX_API_BACKBUFFER_TRANSFER_FUNCTION_SCRGB;
        params->minMaxLuminance[0] = ctx->hdr_output_min_nits;
        params->minMaxLuminance[1] = std::max(ctx->caps.hdr_max_nits, 200.0f);
    } else {
        params->backbufferTransferFunction = FFX_API_BACKBUFFER_TRANSFER_FUNCTION_SRGB;
        params->minMaxLuminance[0] = 0.0f;
        params->minMaxLuminance[1] = 80.0f;
    }
    ffxReturnCode_t rc = u.ffx_dispatch(&u.ffx_fg_ctx, &params->header);
    if (rc == FFX_API_RETURN_OK) {
        u.fg_generated_frames.fetch_add(static_cast<uint64_t>(params->numGeneratedFrames), std::memory_order_relaxed);
        u.fg_last_status = 0u;
    } else {
        u.fg_last_status = static_cast<uint32_t>(rc);
        static uint32_t s_ffx_cb_err_logs = 0u;
        if (s_ffx_cb_err_logs < 8u) {
            ++s_ffx_cb_err_logs;
            std::fprintf(stderr, "[threert_rhi][FG] ffx_fg_dispatch_callback rc=%u numGen=%u fid=%llu\n",
                static_cast<unsigned>(rc), static_cast<unsigned>(params->numGeneratedFrames),
                static_cast<unsigned long long>(params->frameID));
            std::fflush(stderr);
        }
    }
    return rc;
}

static bool ensure_ffx_fg_context(
    RhiContext &ctx,
    uint32_t rw,
    uint32_t rh,
    uint32_t dw,
    uint32_t dh,
    DXGI_FORMAT bb_fmt)
{
    if (!ctx.scene || !ctx.scene->upscaler) return false;
    auto &sc = *ctx.scene;
    auto &u  = *sc.upscaler;
    if (!u.ffx_fg_supported || !u.ffx_create || !u.ffx_destroy || !u.ffx_configure || !u.ffx_dispatch) {
        return false;
    }
    if (u.ffx_fg_ctx && u.ffx_fg_rw == rw && u.ffx_fg_rh == rh &&
        u.ffx_fg_dw == dw && u.ffx_fg_dh == dh && u.ffx_fg_fmt == bb_fmt) {
        return true;
    }
    if (ctx.device) ctx.device->waitForIdle();
    if (u.ffx_fg_sc_ctx && u.ffx_configure) {
        ffxConfigureDescFrameGeneration cfg = {};
        cfg.header.type = FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATION;
        cfg.swapChain = ctx.swapchain.Get();
        cfg.frameGenerationEnabled = false;
        cfg.frameID = ++u.ffx_fg_frame_id;
        if (u.ffx_fg_ctx) {
            u.ffx_configure(&u.ffx_fg_ctx, &cfg.header);
        }
        ffxDispatchDescFrameGenerationSwapChainWaitForPresentsDX12 wait_d = {};
        wait_d.header.type = FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_WAIT_FOR_PRESENTS_DX12;
        u.ffx_dispatch(&u.ffx_fg_sc_ctx, &wait_d.header);
    }
    if (u.ffx_fg_ctx) {
        u.ffx_destroy(&u.ffx_fg_ctx, nullptr);
        u.ffx_fg_ctx = nullptr;
    }

    ffxCreateContextDescFrameGeneration fg_desc = {};
    fg_desc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION;
    fg_desc.flags = 0u;
    if (sc.phase17_cfg.allow_async_fg != 0u) {
        fg_desc.flags |= FFX_FRAMEGENERATION_ENABLE_ASYNC_WORKLOAD_SUPPORT;
    }
    if (bb_fmt == DXGI_FORMAT_R16G16B16A16_FLOAT || bb_fmt == DXGI_FORMAT_R10G10B10A2_UNORM) {
        fg_desc.flags |= FFX_FRAMEGENERATION_ENABLE_HIGH_DYNAMIC_RANGE;
    }
    fg_desc.displaySize      = { std::max(dw, 64u), std::max(dh, 64u) };
    fg_desc.maxRenderSize    = { std::max(rw, 64u), std::max(rh, 64u) };
    fg_desc.backBufferFormat = dxgi_to_ffx_surface_format(bb_fmt);

    ffxCreateBackendDX12Desc dx12_desc = {};
    dx12_desc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12;
    dx12_desc.device = ctx.d3d_device.Get();

    ffxCreateContextDescFrameGenerationVersion ver_desc = {};
    ver_desc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION_VERSION;
    ver_desc.version = FFX_FRAMEGENERATION_VERSION;

    fg_desc.header.pNext   = &dx12_desc.header;
    dx12_desc.header.pNext = &ver_desc.header;
    ver_desc.header.pNext  = nullptr;

    ffxReturnCode_t rc = u.ffx_create(&u.ffx_fg_ctx, &fg_desc.header, nullptr);
    if (rc != FFX_API_RETURN_OK || !u.ffx_fg_ctx) {
        dx12_desc.header.pNext = nullptr;
        rc = u.ffx_create(&u.ffx_fg_ctx, &fg_desc.header, nullptr);
    }
    if (rc != FFX_API_RETURN_OK || !u.ffx_fg_ctx) {
        u.ffx_fg_ctx = nullptr;
        u.fg_last_status = static_cast<uint32_t>(rc);
        return false;
    }
    u.ffx_fg_rw = rw;
    u.ffx_fg_rh = rh;
    u.ffx_fg_dw = dw;
    u.ffx_fg_dh = dh;
    u.ffx_fg_fmt = bb_fmt;
    u.ffx_fg_pending_reset = true;
    u.fg_last_status = 0u;
    return true;
}

uint32_t fg_resolve_desired_backend(const RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->upscaler) return 0u;
    if (ctx.caps.backend_id != TR_RHI_BACKEND_D3D12) return 0u;
    const auto &sc = *ctx.scene;
    const auto &u  = *sc.upscaler;
    const uint32_t req = (sc.phase17_cfg.fg_mode != TR_RHI_FG_OFF)
        ? sc.phase17_cfg.fg_mode
        : sc.nextgen_cfg.frame_gen_mode;
    if (req == TR_RHI_FG_OFF) return 0u;
    if (req == TR_RHI_FG_DLSS_G)  return u.sl_dlss_g_supported ? 1u : 0u;
    if (req == TR_RHI_FG_FSR3)    return u.ffx_fg_supported    ? 2u : 0u;
    if (req == TR_RHI_FG_XESS_FG) return u.xefg_supported      ? 3u : 0u;
    // TR_RHI_FG_AUTO: DLSS-G (RTX 40/50 or unlocker) -> AMD FSR 3.1/4 FI -> Intel XeSS-FG
    if (u.sl_dlss_g_supported) return 1u;
    if (u.ffx_fg_supported)    return 2u;
    if (u.xefg_supported)      return 3u;
    return 0u;
}

bool fg_create_hwnd_swapchain(RhiContext &ctx, HWND hwnd, const DXGI_SWAP_CHAIN_DESC1 &scd, uint32_t want_backend) {
    ctx.fg_proxy_kind = TR_RHI_FG_PROXY_RAW;
    if (!ctx.scene || !ctx.scene->upscaler || !hwnd || !ctx.dxgi_factory || !ctx.graphics_queue) {
        return false;
    }
    auto &sc = *ctx.scene;
    auto &u  = *sc.upscaler;

    // 1. NVIDIA Streamline DLSS-G / RTX 50 MFG (via slUpgradeInterface on HWND swapchain)
    if (want_backend == 1u && u.sl_dlss_g_supported) {
        auto &slh = sl_host();
        if (slh.initialized && slh.pfn_upgrade_interface) {
            if (!u.sl_device_bound) {
                ensure_sl_context(ctx, sc.temporal_cfg.quality_mode, scd.Width, scd.Height);
            }
            ComPtr<IDXGISwapChain1> sc1;
            HRESULT hr = ctx.dxgi_factory->CreateSwapChainForHwnd(ctx.graphics_queue.Get(), hwnd, &scd, nullptr, nullptr, &sc1);
            if (SUCCEEDED(hr) && sc1 && SUCCEEDED(sc1.As(&ctx.swapchain)) && ctx.swapchain) {
                IDXGISwapChain3 *raw_sc = ctx.swapchain.Detach();
                void *sc_iface = raw_sc;
                if (slh.pfn_upgrade_interface(&sc_iface) == sl::Result::eOk && sc_iface) {
                    ctx.swapchain.Attach(static_cast<IDXGISwapChain3 *>(sc_iface));
                    ctx.fg_proxy_kind = TR_RHI_FG_PROXY_STREAMLINE;
                    u.sl_sc_upgraded = true;
                    u.sl_last_fg_enabled = -1;
                    u.fg_active_mode = 1u;
                    u.fg_max_multiplier = std::max(u.sl_dlssg_max_frames_to_gen, 1u) + 1u;
                    u.fg_active_multiplier = std::clamp(sc.phase17_cfg.fg_multiplier ? sc.phase17_cfg.fg_multiplier : 2u, 2u, u.fg_max_multiplier);
                    u.fg_real_frames.store(0ull, std::memory_order_relaxed);
                    u.fg_generated_frames.store(0ull, std::memory_order_relaxed);
                    u.fg_last_status = 0u;
                    fg_sync_phase17_stats(ctx);
                    return true;
                }
                ctx.swapchain.Attach(raw_sc);
                ctx.swapchain.Reset();
            }
        }
        return false;
    }

    // 2. AMD FidelityFX SDK 2.4 (FSR 3.1 / 4.0.2 Frame Interpolation SwapChain)
    if (want_backend == 2u && u.ffx_fg_supported && u.ffx_create && u.ffx_configure && u.ffx_dispatch) {
        DXGI_SWAP_CHAIN_DESC1 local_scd = scd;
        IDXGISwapChain4 *raw_sc4 = nullptr;

        ffxCreateContextDescFrameGenerationSwapChainForHwndDX12 sc_desc = {};
        sc_desc.header.type    = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_FOR_HWND_DX12;
        sc_desc.swapchain      = &raw_sc4;
        sc_desc.hwnd           = hwnd;
        sc_desc.desc           = &local_scd;
        sc_desc.fullscreenDesc = nullptr;
        sc_desc.dxgiFactory    = ctx.dxgi_factory.Get();
        sc_desc.gameQueue      = ctx.graphics_queue.Get();

        ffxCreateContextDescFrameGenerationSwapChainVersionDX12 ver_desc = {};
        ver_desc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_VERSION_DX12;
        ver_desc.version     = FFX_FRAMEGENERATION_SWAPCHAIN_DX12_VERSION;
        sc_desc.header.pNext = &ver_desc.header;
        ver_desc.header.pNext = nullptr;

        ffxReturnCode_t rc = u.ffx_create(&u.ffx_fg_sc_ctx, &sc_desc.header, nullptr);
        if (rc != FFX_API_RETURN_OK || !u.ffx_fg_sc_ctx || !raw_sc4) {
            sc_desc.header.pNext = nullptr;
            raw_sc4 = nullptr;
            u.ffx_fg_sc_ctx = nullptr;
            rc = u.ffx_create(&u.ffx_fg_sc_ctx, &sc_desc.header, nullptr);
        }
        if (rc == FFX_API_RETURN_OK && u.ffx_fg_sc_ctx && raw_sc4) {
            ctx.swapchain.Attach(raw_sc4);
            ctx.fg_proxy_kind = TR_RHI_FG_PROXY_FSR3;
            const uint32_t rw = sc.render_w ? sc.render_w : scd.Width;
            const uint32_t rh = sc.render_h ? sc.render_h : scd.Height;
            if (ensure_ffx_fg_context(ctx, rw, rh, scd.Width, scd.Height, scd.Format)) {
                u.fg_active_mode = 2u;
                u.fg_active_multiplier = 2u;
                u.fg_max_multiplier = 2u;
                u.ffx_fg_ui_registered = false;
                u.ffx_fg_pending_reset = true;
                u.fg_real_frames.store(0ull, std::memory_order_relaxed);
                u.fg_generated_frames.store(0ull, std::memory_order_relaxed);
                u.fg_last_status = 0u;
                fg_sync_phase17_stats(ctx);
                return true;
            }
            ctx.swapchain.Reset();
            u.ffx_destroy(&u.ffx_fg_sc_ctx, nullptr);
            u.ffx_fg_sc_ctx = nullptr;
            ctx.fg_proxy_kind = TR_RHI_FG_PROXY_RAW;
        } else {
            u.fg_last_status = static_cast<uint32_t>(rc);
        }
        return false;
    }

    // 3. Intel XeSS-FG 1.3.1 + XeLL 1.3.2 Cross-Vendor Frame Generation SwapChain (2x..4x)
    if (want_backend == 3u && u.xefg_supported && u.xefg_create && u.xefg_init_desc && u.xefg_get_sc && u.xell_create) {
        xell_result_t xlr = u.xell_create(ctx.d3d_device.Get(), &u.xell_ctx);
        if (xlr != XELL_RESULT_SUCCESS || !u.xell_ctx) {
            u.xell_ctx = nullptr;
            u.fg_last_status = static_cast<uint32_t>(xlr);
            return false;
        }
        if (u.xell_set_log) {
            u.xell_set_log(u.xell_ctx, XELL_LOGGING_LEVEL_WARNING, &xell_log_callback);
        }
        xell_sleep_params_t xsp = {};
        xsp.minimumIntervalUs = (u.xell_fps_cap > 0u) ? (1000000u / u.xell_fps_cap) : 0u;
        xsp.bLowLatencyMode   = 1u;
        xsp.bLowLatencyBoost  = 0u;
        u.xell_set_sleep(u.xell_ctx, &xsp);

        xefg_swapchain_result_t xfr = u.xefg_create(ctx.d3d_device.Get(), &u.xefg_ctx);
        if (xfr != XEFG_SWAPCHAIN_RESULT_SUCCESS || !u.xefg_ctx) {
            u.xell_destroy(u.xell_ctx);
            u.xell_ctx = nullptr;
            u.xefg_ctx = nullptr;
            u.fg_last_status = static_cast<uint32_t>(xfr);
            return false;
        }
        if (u.xefg_set_log) {
            u.xefg_set_log(u.xefg_ctx, XEFG_SWAPCHAIN_LOGGING_LEVEL_WARNING, &xefg_log_callback, nullptr);
        }
        xefg_swapchain_properties_t props = {};
        if (u.xefg_get_props(u.xefg_ctx, &props) == XEFG_SWAPCHAIN_RESULT_SUCCESS && props.maxSupportedInterpolations >= 1u) {
            u.xefg_max_interp = std::min<uint32_t>(props.maxSupportedInterpolations, 5u);
        }
        u.xefg_set_ll(u.xefg_ctx, u.xell_ctx);

        const uint32_t req_mult = sc.phase17_cfg.fg_multiplier ? sc.phase17_cfg.fg_multiplier : 2u;
        const uint32_t want_interp = std::clamp(req_mult - 1u, 1u, std::max(u.xefg_max_interp, 1u));
        const bool want_ui = (sc.phase17_cfg.hudless_ui_split != 0u);

        xefg_swapchain_d3d12_init_params_t ip = {};
        ip.pApplicationSwapChain = nullptr;
        ip.initFlags             = XEFG_SWAPCHAIN_INIT_FLAG_NONE;
        ip.maxInterpolatedFrames = u.xefg_max_interp;
        ip.creationNodeMask      = 0u;
        ip.visibleNodeMask       = 0u;
        ip.uiMode                = want_ui ? XEFG_SWAPCHAIN_UI_MODE_HUDLESS_UITEXTURE : XEFG_SWAPCHAIN_UI_MODE_NONE;

        xfr = u.xefg_init_desc(
            u.xefg_ctx, hwnd, &scd, nullptr,
            ctx.graphics_queue.Get(), ctx.dxgi_factory.Get(), &ip);
        if (xfr == XEFG_SWAPCHAIN_RESULT_SUCCESS) {
            IDXGISwapChain3 *sc3 = nullptr;
            xfr = u.xefg_get_sc(u.xefg_ctx, __uuidof(IDXGISwapChain3), reinterpret_cast<void **>(&sc3));
            if (xfr == XEFG_SWAPCHAIN_RESULT_SUCCESS && sc3) {
                ctx.swapchain.Attach(sc3);
                ctx.fg_proxy_kind = TR_RHI_FG_PROXY_XESS_FG;
                if (u.xefg_set_num_interp && want_interp != u.xefg_max_interp) {
                    u.xefg_set_num_interp(u.xefg_ctx, want_interp);
                }
                if (u.xefg_set_ui_state) {
                    u.xefg_set_ui_state(
                        u.xefg_ctx,
                        want_ui ? XEFG_SWAPCHAIN_UI_COMPOSITION_STATE_ENABLED : XEFG_SWAPCHAIN_UI_COMPOSITION_STATE_DISABLED);
                }
                u.xefg_set_enabled(u.xefg_ctx, 1u);
                u.xefg_cur_interp = want_interp;
                u.xefg_present_id = 0u;
                u.xefg_active_frame_id = 0u;
                u.xell_sim_marked_for_frame = false;
                u.xell_active = true;
                u.fg_active_mode = 3u;
                u.fg_active_multiplier = want_interp + 1u;
                u.fg_max_multiplier = u.xefg_max_interp + 1u;
                u.fg_real_frames.store(0ull, std::memory_order_relaxed);
                u.fg_generated_frames.store(0ull, std::memory_order_relaxed);
                u.fg_last_status = 0u;
                fg_sync_phase17_stats(ctx);
                return true;
            }
        }
        u.fg_last_status = static_cast<uint32_t>(xfr);
        u.xefg_destroy(u.xefg_ctx);
        u.xefg_ctx = nullptr;
        u.xell_destroy(u.xell_ctx);
        u.xell_ctx = nullptr;
        return false;
    }

    return false;
}

void fg_before_surface_release(RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->upscaler) return;
    auto &u = *ctx.scene->upscaler;
    if (ctx.fg_proxy_kind == TR_RHI_FG_PROXY_FSR3 && u.ffx_fg_sc_ctx) {
        if (u.ffx_fg_ctx && u.ffx_configure) {
            ffxConfigureDescFrameGeneration cfg = {};
            cfg.header.type = FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATION;
            cfg.swapChain = ctx.swapchain.Get();
            cfg.frameGenerationEnabled = false;
            cfg.frameID = ++u.ffx_fg_frame_id;
            u.ffx_configure(&u.ffx_fg_ctx, &cfg.header);
        }
        if (u.ffx_configure) {
            ffxConfigureDescFrameGenerationSwapChainRegisterUiResourceDX12 uir = {};
            uir.header.type = FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_REGISTERUIRESOURCE_DX12;
            uir.uiResource = {};
            uir.flags = 0u;
            u.ffx_configure(&u.ffx_fg_sc_ctx, &uir.header);
            u.ffx_fg_ui_registered = false;
        }
        if (u.ffx_dispatch) {
            ffxDispatchDescFrameGenerationSwapChainWaitForPresentsDX12 wait_d = {};
            wait_d.header.type = FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_WAIT_FOR_PRESENTS_DX12;
            u.ffx_dispatch(&u.ffx_fg_sc_ctx, &wait_d.header);
        }
    } else if (ctx.fg_proxy_kind == TR_RHI_FG_PROXY_XESS_FG && u.xefg_ctx && u.xefg_set_enabled) {
        u.xefg_set_enabled(u.xefg_ctx, 0u);
    } else if (ctx.fg_proxy_kind == TR_RHI_FG_PROXY_STREAMLINE && u.sl_dlssg_set_options) {
        sl::DLSSGOptions fg_opts = {};
        fg_opts.mode = sl::DLSSGMode::eOff;
        u.sl_dlssg_set_options(sl::ViewportHandle(u.sl_viewport_id), fg_opts);
        u.sl_last_fg_enabled = 0;
    }
}

void fg_before_swapchain_resize(RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->upscaler) return;
    auto &u = *ctx.scene->upscaler;
    fg_before_surface_release(ctx);
    if (ctx.fg_proxy_kind == TR_RHI_FG_PROXY_FSR3 && u.ffx_fg_ctx && u.ffx_destroy) {
        u.ffx_destroy(&u.ffx_fg_ctx, nullptr);
        u.ffx_fg_ctx = nullptr;
    }
    release_fg_split_targets(ctx);
}

void fg_after_swapchain_resize(RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->upscaler) return;
    auto &sc = *ctx.scene;
    auto &u  = *sc.upscaler;
    if (ctx.fg_proxy_kind == TR_RHI_FG_PROXY_FSR3 && u.ffx_fg_sc_ctx) {
        const uint32_t rw = sc.render_w ? sc.render_w : ctx.surface_w;
        const uint32_t rh = sc.render_h ? sc.render_h : ctx.surface_h;
        if (ensure_ffx_fg_context(ctx, rw, rh, ctx.surface_w, ctx.surface_h, ctx.swapchain_dxgi_fmt)) {
            u.fg_active_mode = 2u;
            u.fg_active_multiplier = 2u;
        } else {
            u.fg_active_mode = 0u;
            u.fg_active_multiplier = 1u;
        }
    } else if (ctx.fg_proxy_kind == TR_RHI_FG_PROXY_XESS_FG && u.xefg_ctx && u.xefg_set_enabled) {
        u.xefg_set_enabled(u.xefg_ctx, 1u);
        u.fg_active_mode = 3u;
    } else if (ctx.fg_proxy_kind == TR_RHI_FG_PROXY_STREAMLINE) {
        u.sl_last_fg_enabled = -1;
    }
    fg_sync_phase17_stats(ctx);
}

void fg_destroy_swapchain_proxy(RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->upscaler) {
        ctx.fg_proxy_kind = TR_RHI_FG_PROXY_RAW;
        return;
    }
    auto &u = *ctx.scene->upscaler;
    fg_before_surface_release(ctx);
    if (u.ffx_fg_ctx && u.ffx_destroy) {
        u.ffx_destroy(&u.ffx_fg_ctx, nullptr);
        u.ffx_fg_ctx = nullptr;
    }
    // Caller (detach_surface_internal) has already released backbuffer refs & ctx.swapchain before destroying proxy contexts
    if (ctx.swapchain) {
        ctx.swapchain.Reset();
    }
    if (u.ffx_fg_sc_ctx && u.ffx_destroy) {
        u.ffx_destroy(&u.ffx_fg_sc_ctx, nullptr);
        u.ffx_fg_sc_ctx = nullptr;
    }
    if (u.xefg_ctx && u.xefg_destroy) {
        u.xefg_destroy(u.xefg_ctx);
        u.xefg_ctx = nullptr;
    }
    if (u.xell_ctx && u.xell_destroy) {
        u.xell_destroy(u.xell_ctx);
        u.xell_ctx = nullptr;
    }
    release_fg_split_targets(ctx);
    ctx.fg_proxy_kind = TR_RHI_FG_PROXY_RAW;
    u.sl_sc_upgraded = false;
    u.sl_last_fg_enabled = -1;
    u.xell_active = false;
    u.fg_active_mode = 0u;
    u.fg_active_multiplier = 1u;
    u.fg_max_multiplier = 1u;
    u.ffx_fg_ui_registered = false;
    fg_sync_phase17_stats(ctx);
}

bool fg_wants_hudless_ui_split(const RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->upscaler) return false;
    if (ctx.surface_mode != TR_RHI_SURFACE_HWND) return false;
    if (ctx.scene->phase17_cfg.hudless_ui_split == 0u) return false;
    const auto &u = *ctx.scene->upscaler;
    return (ctx.fg_proxy_kind != TR_RHI_FG_PROXY_RAW && u.fg_active_mode != 0u) ||
           (u.optiscaler_detected != 0u && ctx.scene->phase17_cfg.fg_mode != TR_RHI_FG_OFF);
}

bool fg_swapchain_composites_ui(const RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->upscaler) return false;
    return (ctx.fg_proxy_kind == TR_RHI_FG_PROXY_FSR3) &&
           (ctx.scene->upscaler->ffx_fg_sc_ctx != nullptr) &&
           (ctx.scene->upscaler->fg_active_mode == 2u) &&
           (ctx.scene->phase17_cfg.hudless_ui_split != 0u);
}

void fg_prepare_and_tag_frame(
    RhiContext &ctx,
    nvrhi::ICommandList *cmd,
    const GpuSceneParamsV2 &sp,
    bool reset_history,
    nvrhi::ITexture *present_tex,
    bool ui_drawn)
{
    if (!ctx.scene || !ctx.scene->upscaler || !cmd) return;
    auto &sc = *ctx.scene;
    auto &u  = *sc.upscaler;
    u.fg_ui_pixels_drawn = ui_drawn ? 1u : 0u;
    if (ctx.surface_mode != TR_RHI_SURFACE_HWND || ctx.fg_proxy_kind == TR_RHI_FG_PROXY_RAW || u.fg_active_mode == 0u) {
        return;
    }

    ID3D12GraphicsCommandList *d3d_cmd = cmd->getNativeObject(nvrhi::ObjectTypes::D3D12_GraphicsCommandList);
    if (!d3d_cmd) return;

    ID3D12Resource *depth_res   = sc.depth_tex  ? static_cast<ID3D12Resource *>(sc.depth_tex->getNativeObject(nvrhi::ObjectTypes::D3D12_Resource))  : nullptr;
    ID3D12Resource *mv_res      = sc.motion_tex ? static_cast<ID3D12Resource *>(sc.motion_tex->getNativeObject(nvrhi::ObjectTypes::D3D12_Resource)) : nullptr;
    ID3D12Resource *hudless_res = sc.fg_hudless_tex ? static_cast<ID3D12Resource *>(sc.fg_hudless_tex->getNativeObject(nvrhi::ObjectTypes::D3D12_Resource)) : nullptr;
    ID3D12Resource *ui_res      = sc.fg_ui_tex ? static_cast<ID3D12Resource *>(sc.fg_ui_tex->getNativeObject(nvrhi::ObjectTypes::D3D12_Resource)) : nullptr;
    if (!depth_res || !mv_res) return;

    const bool ui_split = fg_wants_hudless_ui_split(ctx) && hudless_res != nullptr && ui_res != nullptr;
    CameraBasisResult cam = {};
    compute_camera_basis_and_mats(sp, ctx.surface_w, ctx.surface_h, cam);

    // 1. AMD FSR 3.1 / 4.0.2 Frame Interpolation PrepareV2 + UI Registration
    if (ctx.fg_proxy_kind == TR_RHI_FG_PROXY_FSR3 && u.ffx_fg_sc_ctx && u.ffx_configure && u.ffx_dispatch) {
        if (!ensure_ffx_fg_context(ctx, sc.render_w, sc.render_h, ctx.surface_w, ctx.surface_h, ctx.swapchain_dxgi_fmt)) {
            u.fg_active_mode = 0u;
            return;
        }
        cmd->setTextureState(sc.depth_tex,  nvrhi::AllSubresources, nvrhi::ResourceStates::ShaderResource);
        cmd->setTextureState(sc.motion_tex, nvrhi::AllSubresources, nvrhi::ResourceStates::ShaderResource);
        if (ui_split && sc.fg_ui_tex) {
            cmd->setTextureState(sc.fg_ui_tex, nvrhi::AllSubresources, nvrhi::ResourceStates::ShaderResource);
        }
        if (present_tex) {
            cmd->setTextureState(present_tex, nvrhi::AllSubresources, nvrhi::ResourceStates::Present);
        }
        cmd->commitBarriers();

        // Register transparent premultiplied UI texture on the FSR 3.1/4 swapchain (zero ghosting on generated frames!)
        ffxConfigureDescFrameGenerationSwapChainRegisterUiResourceDX12 uir = {};
        uir.header.type = FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_REGISTERUIRESOURCE_DX12;
        if (ui_split && ui_res) {
            uir.uiResource = ffxApiGetResourceDX12(ui_res, FFX_API_RESOURCE_STATE_PIXEL_COMPUTE_READ);
            uir.flags = FFX_FRAMEGENERATION_UI_COMPOSITION_FLAG_USE_PREMUL_ALPHA
                      | FFX_FRAMEGENERATION_UI_COMPOSITION_FLAG_ENABLE_INTERNAL_UI_DOUBLE_BUFFERING;
            u.ffx_fg_ui_registered = true;
        } else {
            uir.uiResource = {};
            uir.flags = 0u;
            u.ffx_fg_ui_registered = false;
        }
        u.ffx_configure(&u.ffx_fg_sc_ctx, &uir.header);

        const uint64_t fid = ++u.ffx_fg_frame_id;
        if (reset_history) u.ffx_fg_pending_reset = true;

        ffxConfigureDescFrameGeneration fg_cfg = {};
        fg_cfg.header.type = FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATION;
        fg_cfg.swapChain = ctx.swapchain.Get();
        fg_cfg.presentCallback = nullptr;
        fg_cfg.presentCallbackUserContext = nullptr;
        fg_cfg.frameGenerationCallback = &ffx_fg_dispatch_callback;
        fg_cfg.frameGenerationCallbackUserContext = &ctx;
        fg_cfg.frameGenerationEnabled = true;
        fg_cfg.allowAsyncWorkloads = (sc.phase17_cfg.allow_async_fg != 0u);
        fg_cfg.HUDLessColor = {};
        fg_cfg.flags = 0u;
        fg_cfg.onlyPresentGenerated = false;
        fg_cfg.generationRect = { 0, 0, static_cast<int32_t>(ctx.surface_w), static_cast<int32_t>(ctx.surface_h) };
        fg_cfg.frameID = fid;
        ffxReturnCode_t crc = u.ffx_configure(&u.ffx_fg_ctx, &fg_cfg.header);
        if (crc != FFX_API_RETURN_OK) {
            u.fg_last_status = static_cast<uint32_t>(crc);
        }

        ffxDispatchDescFrameGenerationPrepareV2 prep = {};
        prep.header.type = FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION_PREPARE_V2;
        prep.frameID = fid;
        prep.flags = 0u;
        prep.commandList = d3d_cmd;
        prep.renderSize = { sc.render_w, sc.render_h };
        prep.jitterOffset = { sp.jitter_params[0], sp.jitter_params[1] };
        prep.motionVectorScale = { static_cast<float>(sc.render_w), static_cast<float>(sc.render_h) };
        prep.frameTimeDelta = std::max(sp.camera_params[3], 1.0f);
        prep.reset = reset_history;
        prep.cameraNear = std::max(sp.camera_params[0], 0.01f);
        prep.cameraFar  = std::max(sp.camera_params[1], prep.cameraNear + 1.0f);
        prep.cameraFovAngleVertical = std::max(sp.camera_params[2], 0.1f);
        prep.viewSpaceToMetersFactor = 1.0f;
        prep.depth = ffxApiGetResourceDX12(depth_res, FFX_API_RESOURCE_STATE_PIXEL_COMPUTE_READ);
        prep.depth.description.format = FFX_API_SURFACE_FORMAT_R32_FLOAT;
        prep.depth.description.usage  = FFX_API_RESOURCE_USAGE_DEPTHTARGET;
        prep.motionVectors = ffxApiGetResourceDX12(mv_res, FFX_API_RESOURCE_STATE_PIXEL_COMPUTE_READ);
        std::memcpy(prep.cameraPosition, sp.base.cam_pos, sizeof(prep.cameraPosition));
        std::memcpy(prep.cameraUp,       cam.up,          sizeof(prep.cameraUp));
        std::memcpy(prep.cameraRight,    cam.right,       sizeof(prep.cameraRight));
        std::memcpy(prep.cameraForward,  cam.fwd,         sizeof(prep.cameraForward));

        ffxReturnCode_t prc = u.ffx_dispatch(&u.ffx_fg_ctx, &prep.header);
        if (prc != FFX_API_RETURN_OK) {
            u.fg_last_status = static_cast<uint32_t>(prc);
        }
        cmd->clearState();
        return;
    }

    // 2. Intel XeSS-FG 1.3.1 + XeLL 1.3.2 TagFrameConstants + TagFrameResource
    if (ctx.fg_proxy_kind == TR_RHI_FG_PROXY_XESS_FG && u.xefg_ctx && u.xefg_tag_const && u.xefg_tag_res && u.xefg_set_pid) {
        const uint32_t req_mult = sc.phase17_cfg.fg_multiplier ? sc.phase17_cfg.fg_multiplier : 2u;
        const uint32_t want_interp = std::clamp(req_mult - 1u, 1u, std::max(u.xefg_max_interp, 1u));
        if (want_interp != u.xefg_cur_interp && u.xefg_set_num_interp) {
            if (u.xefg_set_num_interp(u.xefg_ctx, want_interp) == XEFG_SWAPCHAIN_RESULT_SUCCESS) {
                u.xefg_cur_interp = want_interp;
                u.fg_active_multiplier = want_interp + 1u;
            }
        }
        cmd->setTextureState(sc.depth_tex,  nvrhi::AllSubresources, nvrhi::ResourceStates::ShaderResource);
        cmd->setTextureState(sc.motion_tex, nvrhi::AllSubresources, nvrhi::ResourceStates::ShaderResource);
        if (ui_split && sc.fg_hudless_tex && sc.fg_ui_tex) {
            cmd->setTextureState(sc.fg_hudless_tex, nvrhi::AllSubresources, nvrhi::ResourceStates::ShaderResource);
            cmd->setTextureState(sc.fg_ui_tex,      nvrhi::AllSubresources, nvrhi::ResourceStates::ShaderResource);
        }
        cmd->commitBarriers();

        const uint32_t pid = (u.xefg_active_frame_id != 0u) ? u.xefg_active_frame_id : ++u.xefg_present_id;
        u.xefg_active_frame_id = pid;
        const xefg_swapchain_result_t r_pid = u.xefg_set_pid(u.xefg_ctx, pid);

        xefg_swapchain_frame_constant_data_t fc = {};
        std::memcpy(fc.viewMatrix,       &cam.view, sizeof(fc.viewMatrix));
        std::memcpy(fc.projectionMatrix, &cam.proj, sizeof(fc.projectionMatrix));
        fc.jitterOffsetX      = sp.jitter_params[0];
        fc.jitterOffsetY      = sp.jitter_params[1];
        fc.motionVectorScaleX = static_cast<float>(sc.render_w);
        fc.motionVectorScaleY = static_cast<float>(sc.render_h);
        fc.resetHistory       = reset_history ? 1u : 0u;
        fc.frameRenderTime    = std::max(sp.camera_params[3], 1.0f);
        u.xefg_last_reset     = reset_history;
        const xefg_swapchain_result_t r_fc = u.xefg_tag_const(u.xefg_ctx, pid, &fc);

        const D3D12_RESOURCE_STATES srv_st =
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

        xefg_swapchain_d3d12_resource_data_t rd = {};
        rd.validity      = XEFG_SWAPCHAIN_RV_ONLY_NOW;
        rd.resourceBase  = { 0u, 0u };
        rd.incomingState = srv_st;

        rd.type = XEFG_SWAPCHAIN_RES_DEPTH;
        rd.resourceSize = { sc.render_w, sc.render_h };
        rd.pResource = depth_res;
        const xefg_swapchain_result_t r_dep = u.xefg_tag_res(u.xefg_ctx, d3d_cmd, pid, &rd);

        rd.type = XEFG_SWAPCHAIN_RES_MOTION_VECTOR;
        rd.resourceSize = { sc.render_w, sc.render_h };
        rd.pResource = mv_res;
        const xefg_swapchain_result_t r_mv = u.xefg_tag_res(u.xefg_ctx, d3d_cmd, pid, &rd);

        xefg_swapchain_result_t r_hl = XEFG_SWAPCHAIN_RESULT_SUCCESS;
        xefg_swapchain_result_t r_ui = XEFG_SWAPCHAIN_RESULT_SUCCESS;
        if (ui_split && hudless_res && ui_res) {
            rd.type = XEFG_SWAPCHAIN_RES_HUDLESS_COLOR;
            rd.resourceSize = { ctx.surface_w, ctx.surface_h };
            rd.pResource = hudless_res;
            r_hl = u.xefg_tag_res(u.xefg_ctx, d3d_cmd, pid, &rd);

            rd.type = XEFG_SWAPCHAIN_RES_UI;
            rd.resourceSize = { ctx.surface_w, ctx.surface_h };
            rd.pResource = ui_res;
            r_ui = u.xefg_tag_res(u.xefg_ctx, d3d_cmd, pid, &rd);
        }
        if (r_pid != XEFG_SWAPCHAIN_RESULT_SUCCESS || r_fc != XEFG_SWAPCHAIN_RESULT_SUCCESS ||
            r_dep != XEFG_SWAPCHAIN_RESULT_SUCCESS || r_mv != XEFG_SWAPCHAIN_RESULT_SUCCESS ||
            r_hl != XEFG_SWAPCHAIN_RESULT_SUCCESS || r_ui != XEFG_SWAPCHAIN_RESULT_SUCCESS) {
            static uint32_t s_xefg_tag_err_logs = 0u;
            if (s_xefg_tag_err_logs < 8u) {
                ++s_xefg_tag_err_logs;
                std::fprintf(stderr, "[threert_rhi][XeFG] tag err pid=%u r_pid=%d r_fc=%d r_dep=%d r_mv=%d r_hl=%d r_ui=%d\n",
                    pid, static_cast<int>(r_pid), static_cast<int>(r_fc), static_cast<int>(r_dep),
                    static_cast<int>(r_mv), static_cast<int>(r_hl), static_cast<int>(r_ui));
                std::fflush(stderr);
            }
        }
        cmd->clearState();
        return;
    }

    // 3. NVIDIA Streamline DLSS-G / RTX 50 MFG (+ OptiScaler / MFG-Unlocker HUD-less + UI tags!)
    if (ctx.fg_proxy_kind == TR_RHI_FG_PROXY_STREAMLINE && u.sl_sc_upgraded) {
        auto &slh = sl_host();
        if (!slh.initialized || !slh.pfn_get_frame_token || !slh.pfn_set_constants || !slh.pfn_set_tag_for_frame) {
            return;
        }
        ensure_sl_context(ctx, sc.temporal_cfg.quality_mode, ctx.surface_w, ctx.surface_h);
        sl::FrameToken *token = nullptr;
        if (u.sl_cached_token_fidx == sc.frame_index && u.sl_cached_token) {
            token = u.sl_cached_token;
        } else {
            uint32_t fidx32 = static_cast<uint32_t>(sc.frame_index & 0xFFFFFFFFu);
            if (slh.pfn_get_frame_token(token, &fidx32) == sl::Result::eOk && token) {
                u.sl_cached_token_fidx = sc.frame_index;
                u.sl_cached_token = token;
            }
        }
        if (!token) return;

        sl::ViewportHandle vp_h(u.sl_viewport_id);
        // Set Streamline constants if DLSS SR did not already push them this frame
        if (!u.sl_cam_cache_valid || u.sl_cached_dw != ctx.surface_w || u.sl_cached_dh != ctx.surface_h) {
            sl::Constants c = {};
            c.cameraViewToClip       = cam.proj;
            c.clipToCameraView       = cam.inv_proj;
            c.clipToPrevClip         = cam.clip_to_prev_clip;
            c.prevClipToClip         = cam.prev_clip_to_clip;
            c.jitterOffset           = sl::float2(sp.jitter_params[0], sp.jitter_params[1]);
            c.mvecScale              = sl::float2(1.0f, 1.0f);
            c.cameraPos              = sl::float3(sp.base.cam_pos[0], sp.base.cam_pos[1], sp.base.cam_pos[2]);
            c.cameraUp               = sl::float3(cam.up[0], cam.up[1], cam.up[2]);
            c.cameraRight            = sl::float3(cam.right[0], cam.right[1], cam.right[2]);
            c.cameraFwd              = sl::float3(cam.fwd[0], cam.fwd[1], cam.fwd[2]);
            c.cameraNear             = std::max(sp.camera_params[0], 0.01f);
            c.cameraFar              = std::max(sp.camera_params[1], c.cameraNear + 1.0f);
            c.cameraFOV              = std::max(sp.camera_params[2], 0.1f);
            c.cameraAspectRatio      = static_cast<float>(ctx.surface_w) / static_cast<float>(std::max(ctx.surface_h, 1u));
            c.depthInverted          = sl::Boolean::eFalse;
            c.cameraMotionIncluded   = sl::Boolean::eTrue;
            c.motionVectors3D        = sl::Boolean::eFalse;
            c.reset                  = reset_history ? sl::Boolean::eTrue : sl::Boolean::eFalse;
            c.orthographicProjection = sl::Boolean::eFalse;
            c.motionVectorsDilated   = sl::Boolean::eFalse;
            c.motionVectorsJittered  = sl::Boolean::eFalse;
            slh.pfn_set_constants(c, *token, vp_h);
        }

        cmd->setTextureState(sc.depth_tex,  nvrhi::AllSubresources, nvrhi::ResourceStates::ShaderResource);
        cmd->setTextureState(sc.motion_tex, nvrhi::AllSubresources, nvrhi::ResourceStates::ShaderResource);
        if (ui_split && sc.fg_hudless_tex && sc.fg_ui_tex) {
            cmd->setTextureState(sc.fg_hudless_tex, nvrhi::AllSubresources, nvrhi::ResourceStates::ShaderResource);
            cmd->setTextureState(sc.fg_ui_tex,      nvrhi::AllSubresources, nvrhi::ResourceStates::ShaderResource);
        }
        cmd->commitBarriers();

        const uint32_t srv_state = static_cast<uint32_t>(
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        const uint32_t depth_present_state = static_cast<uint32_t>(D3D12_RESOURCE_STATE_DEPTH_WRITE);
        sl::Extent rend_ext = { 0u, 0u, sc.render_w, sc.render_h };
        sl::Extent disp_ext = { 0u, 0u, ctx.surface_w, ctx.surface_h };
        sl::Resource r_dep(sl::ResourceType::eTex2d, depth_res, depth_present_state);
        sl::Resource r_mv(sl::ResourceType::eTex2d,  mv_res,    srv_state);
        sl::Resource r_hl = {};
        sl::Resource r_ui = {};
        sl::ResourceTag tags[4] = {
            sl::ResourceTag(&r_dep, sl::kBufferTypeDepth,          sl::ResourceLifecycle::eValidUntilPresent, &rend_ext),
            sl::ResourceTag(&r_mv,  sl::kBufferTypeMotionVectors,  sl::ResourceLifecycle::eValidUntilPresent, &rend_ext),
            sl::ResourceTag(nullptr, sl::kBufferTypeHUDLessColor,  sl::ResourceLifecycle::eValidUntilPresent, &disp_ext),
            sl::ResourceTag(nullptr, sl::kBufferTypeUIColorAndAlpha, sl::ResourceLifecycle::eValidUntilPresent, &disp_ext),
        };
        uint32_t n_tags = 2u;
        if (ui_split && hudless_res && ui_res) {
            r_hl = sl::Resource(sl::ResourceType::eTex2d, hudless_res, srv_state);
            r_ui = sl::Resource(sl::ResourceType::eTex2d, ui_res,      srv_state);
            tags[2] = sl::ResourceTag(&r_hl, sl::kBufferTypeHUDLessColor,    sl::ResourceLifecycle::eValidUntilPresent, &disp_ext);
            tags[3] = sl::ResourceTag(&r_ui, sl::kBufferTypeUIColorAndAlpha, sl::ResourceLifecycle::eValidUntilPresent, &disp_ext);
            n_tags = 4u;
        }
        slh.pfn_set_tag_for_frame(*token, vp_h, tags, n_tags, d3d_cmd);
        cmd->clearState();
    }
}

void fg_post_present_sync(RhiContext &ctx, uint64_t /*frame_idx*/, bool present_succeeded, bool present_occluded) {
    if (!ctx.scene || !ctx.scene->upscaler || !present_succeeded) return;
    auto &u = *ctx.scene->upscaler;
    if (ctx.surface_mode != TR_RHI_SURFACE_HWND || ctx.fg_proxy_kind == TR_RHI_FG_PROXY_RAW || u.fg_active_mode == 0u) {
        return;
    }
    u.fg_real_frames.fetch_add(1ull, std::memory_order_relaxed);
    if (ctx.fg_proxy_kind == TR_RHI_FG_PROXY_XESS_FG && u.xefg_ctx && u.xefg_get_status) {
        xefg_swapchain_present_status_t pst = {};
        const xefg_swapchain_result_t gs_rc = u.xefg_get_status(u.xefg_ctx, &pst);
        if (gs_rc == XEFG_SWAPCHAIN_RESULT_SUCCESS) {
            if (pst.isFrameGenEnabled && pst.framesPresented > 1u) {
                u.fg_generated_frames.fetch_add(static_cast<uint64_t>(pst.framesPresented - 1u), std::memory_order_relaxed);
                u.fg_active_multiplier = pst.framesPresented;
            } else if (present_occluded && pst.isFrameGenEnabled &&
                       pst.frameGenResult == XEFG_SWAPCHAIN_RESULT_SUCCESS &&
                       pst.framesPresented == 1u && !u.xefg_last_reset) {
                // On occluded/background desktops, libxess_fg.dll executes full GPU interpolation + UI composition
                // and presents the interpolated frame (returning DXGI_STATUS_OCCLUDED), which skips incrementing
                // pst.framesPresented despite frameGenResult == XEFG_SWAPCHAIN_RESULT_SUCCESS.
                const uint32_t interp = std::max(u.xefg_cur_interp, 1u);
                u.fg_generated_frames.fetch_add(static_cast<uint64_t>(interp), std::memory_order_relaxed);
                u.fg_active_multiplier = interp + 1u;
            }
            u.fg_last_status = static_cast<uint32_t>(pst.frameGenResult);
        } else {
            u.fg_last_status = static_cast<uint32_t>(gs_rc);
        }
        u.xefg_active_frame_id = 0u;
        u.xell_sim_marked_for_frame = false;
    } else if (ctx.fg_proxy_kind == TR_RHI_FG_PROXY_STREAMLINE && u.sl_dlssg_get_state) {
        sl::DLSSGState st = {};
        if (u.sl_dlssg_get_state(sl::ViewportHandle(u.sl_viewport_id), st, nullptr) == sl::Result::eOk) {
            if (st.numFramesActuallyPresented > 1u) {
                u.fg_generated_frames.fetch_add(static_cast<uint64_t>(st.numFramesActuallyPresented - 1u), std::memory_order_relaxed);
            }
            u.fg_last_status = static_cast<uint32_t>(st.status);
        }
    }
}

void fg_sync_phase17_stats(RhiContext &ctx) {
    if (!ctx.scene) return;
    auto &sc = *ctx.scene;
    auto &st = sc.phase17_stats;
    const uint32_t req = (sc.phase17_cfg.fg_mode != TR_RHI_FG_OFF)
        ? sc.phase17_cfg.fg_mode
        : sc.nextgen_cfg.frame_gen_mode;
    st.fg_requested_mode    = req;
    st.surface_mode         = ctx.surface_mode;
    st.swapchain_proxy_kind = ctx.fg_proxy_kind;
    if (!sc.upscaler) {
        st.fg_supported_mask = 0u;
        st.fg_active_backend = 0u;
        st.fg_multiplier     = 1u;
        st.fg_max_multiplier = 1u;
        return;
    }
    const auto &u = *sc.upscaler;
    st.fg_supported_mask        = u.fg_supported_mask;
    st.fg_active_backend        = u.fg_active_mode;
    st.fg_multiplier            = (u.fg_active_mode != 0u) ? std::max(u.fg_active_multiplier, 2u) : 1u;
    st.fg_max_multiplier        = std::max(u.fg_max_multiplier, 1u);
    st.hudless_ui_split_active  = fg_wants_hudless_ui_split(ctx) ? 1u : 0u;
    st.xell_active              = u.xell_active ? 1u : 0u;
    st.reflex_active            = u.sl_reflex_active ? 1u : 0u;
    st.optiscaler_detected      = u.optiscaler_detected;
    st.mfg_unlocker_detected    = u.mfg_unlocker_detected;
    st.fg_last_status           = u.fg_last_status;
    st.fg_ui_pixels_drawn       = u.fg_ui_pixels_drawn;
    const uint64_t rf = u.fg_real_frames.load(std::memory_order_relaxed);
    const uint64_t gf = u.fg_generated_frames.load(std::memory_order_relaxed);
    st.fg_real_frames            = rf;
    st.fg_generated_frames       = gf;
    st.fg_total_presented_frames = rf + gf;
}

bool fg_xell_sleep(RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->upscaler) return false;
    auto &u = *ctx.scene->upscaler;
    if (!u.xell_active || !u.xell_ctx || !u.xell_sleep) return false;
    if (u.xefg_active_frame_id == 0u) {
        u.xefg_active_frame_id = ++u.xefg_present_id;
    }
    return u.xell_sleep(u.xell_ctx, u.xefg_active_frame_id) == XELL_RESULT_SUCCESS;
}

void fg_begin_frame(RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->upscaler) return;
    auto &u = *ctx.scene->upscaler;
    if (ctx.fg_proxy_kind != TR_RHI_FG_PROXY_XESS_FG || !u.xefg_ctx) return;
    if (u.xefg_active_frame_id == 0u) {
        u.xefg_active_frame_id = ++u.xefg_present_id;
    }
    const uint32_t pid = u.xefg_active_frame_id;
    if (u.xell_active && u.xell_ctx && u.xell_add_marker) {
        if (!u.xell_sim_marked_for_frame) {
            if (u.xell_sleep) u.xell_sleep(u.xell_ctx, pid);
            u.xell_add_marker(u.xell_ctx, pid, XELL_SIMULATION_START);
            u.xell_add_marker(u.xell_ctx, pid, XELL_SIMULATION_END);
            u.xell_sim_marked_for_frame = true;
        }
        u.xell_add_marker(u.xell_ctx, pid, XELL_RENDERSUBMIT_START);
    }
}

bool fg_xell_set_fps_cap(RhiContext &ctx, uint32_t fps_cap) {
    if (!ctx.scene || !ctx.scene->upscaler) return false;
    auto &u = *ctx.scene->upscaler;
    u.xell_fps_cap = fps_cap;
    if (!u.xell_ctx || !u.xell_set_sleep) return false;
    xell_sleep_params_t xsp = {};
    xsp.minimumIntervalUs = (fps_cap > 0u) ? (1000000u / fps_cap) : 0u;
    xsp.bLowLatencyMode   = 1u;
    xsp.bLowLatencyBoost  = 0u;
    return u.xell_set_sleep(u.xell_ctx, &xsp) == XELL_RESULT_SUCCESS;
}

void fg_xell_marker(RhiContext &ctx, uint32_t marker_kind, uint64_t frame_idx) {
    if (!ctx.scene || !ctx.scene->upscaler) return;
    auto &u = *ctx.scene->upscaler;
    if (!u.xell_active || !u.xell_ctx || !u.xell_add_marker) return;
    if (marker_kind == TR_RHI_REFLEX_MARKER_SIM_START) {
        if (u.xefg_active_frame_id == 0u) {
            u.xefg_active_frame_id = ++u.xefg_present_id;
        }
        u.xell_sim_marked_for_frame = true;
    }
    xell_latency_marker_type_t m = XELL_SIMULATION_START;
    switch (marker_kind) {
        case TR_RHI_REFLEX_MARKER_SIM_START:     m = XELL_SIMULATION_START; break;
        case TR_RHI_REFLEX_MARKER_SIM_END:       m = XELL_SIMULATION_END; break;
        case TR_RHI_REFLEX_MARKER_SUBMIT_START:  m = XELL_RENDERSUBMIT_START; break;
        case TR_RHI_REFLEX_MARKER_SUBMIT_END:    m = XELL_RENDERSUBMIT_END; break;
        case TR_RHI_REFLEX_MARKER_PRESENT_START: m = XELL_PRESENT_START; break;
        case TR_RHI_REFLEX_MARKER_PRESENT_END:   m = XELL_PRESENT_END; break;
        default: return;
    }
    const uint32_t fid = (u.xefg_active_frame_id != 0u)
        ? u.xefg_active_frame_id
        : static_cast<uint32_t>(frame_idx & 0xFFFFFFFFu);
    u.xell_add_marker(u.xell_ctx, fid, m);
}

#else
bool upscaler_reflex_sleep(RhiContext &) { return false; }
bool upscaler_reflex_set_fps_cap(RhiContext &, uint32_t) { return false; }
void upscaler_reflex_marker(RhiContext &, uint32_t, uint64_t) {}
bool upscaler_reflex_active(const RhiContext &) { return false; }
bool upscaler_rr_supported(const RhiContext &) { return false; }
bool upscaler_rr_will_run(const RhiContext &, bool) { return false; }
void upscaler_invalidate_caches(RhiContext &) {}
uint32_t upscaler_frame_gen_supported_mask(const RhiContext &) { return 0u; }
uint32_t upscaler_frame_gen_active(const RhiContext &) { return 0u; }
void upscaler_sync_nextgen_stats(RhiContext &ctx) {
    if (ctx.scene) ctx.scene->nextgen_stats.frame_gen_multiplier = 1u;
}
uint32_t fg_resolve_desired_backend(const RhiContext &) { return 0u; }
void fg_before_surface_release(RhiContext &) {}
void fg_before_swapchain_resize(RhiContext &) {}
void fg_after_swapchain_resize(RhiContext &) {}
void fg_destroy_swapchain_proxy(RhiContext &) {}
bool fg_wants_hudless_ui_split(const RhiContext &) { return false; }
bool fg_swapchain_composites_ui(const RhiContext &) { return false; }
void fg_prepare_and_tag_frame(RhiContext &, nvrhi::ICommandList *, const GpuSceneParamsV2 &, bool, nvrhi::ITexture *, bool) {}
void fg_post_present_sync(RhiContext &, uint64_t, bool, bool) {}
void fg_sync_phase17_stats(RhiContext &ctx) {
    if (ctx.scene) ctx.scene->phase17_stats.surface_mode = ctx.surface_mode;
}
bool fg_xell_sleep(RhiContext &) { return false; }
void fg_begin_frame(RhiContext &) {}
bool fg_xell_set_fps_cap(RhiContext &, uint32_t) { return false; }
void fg_xell_marker(RhiContext &, uint32_t, uint64_t) {}
#endif

} // namespace threert_rhi
