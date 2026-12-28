// Three-Rattle Native RHI — Phase 3 Multi-Vendor Upscaler & Reflex Bridge
// Dynamically loads (zero hard PE imports):
//   - NVIDIA Streamline v2.14 (DLSS Super Resolution + Reflex Low Latency) via `sl.interposer.dll`
//   - AMD FidelityFX SDK v2.4 (FSR 3.1 / FSR 4) via `amd_fidelityfx_loader_dx12.dll`
//   - Intel XeSS v3.0 via `libxess.dll`
//   - Built-in HLSL SM 6.6 Temporal Super Resolution (TAAU + RCAS) on 100% of GPUs
#include "rhi_internal.h"

#include <d3d12.h>

// Official vendored vendor C/C++ headers (types & signatures only — ZERO import library linkage!)
#include <ffx_api.h>
#include <ffx_api_types.h>
#include <dx12/ffx_api_dx12.h>
#include <ffx_upscale.h>

#include <sl.h>
#include <sl_core_api.h>
#include <sl_dlss.h>
#include <sl_dlss_d.h>
#include <sl_dlss_g.h>
#include <sl_reflex.h>
#include <sl_matrix_helpers.h>

#include <xess.h>
#include <xess_d3d12.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace threert_rhi {

namespace {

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
// Dynamic Function Pointer Typedefs for Intel XeSS (zero import lib linkage!)
// ============================================================================
using PfnXessD3D12CreateContext = xess_result_t (*)(ID3D12Device *, xess_context_handle_t *);
using PfnXessD3D12Init          = xess_result_t (*)(xess_context_handle_t, const xess_d3d12_init_params_t *);
using PfnXessD3D12Execute       = xess_result_t (*)(xess_context_handle_t, ID3D12GraphicsCommandList *, const xess_d3d12_execute_params_t *);
using PfnXessDestroyContext     = xess_result_t (*)(xess_context_handle_t);
using PfnXessSetVelocityScale   = xess_result_t (*)(xess_context_handle_t, float, float);
using PfnXessSetJitterScale     = xess_result_t (*)(xess_context_handle_t, float, float);

} // namespace

struct UpscalerState {
    uint32_t available_mask = (1u << TR_RHI_UPSCALER_TAAU);
    uint32_t adapter_vendor_id = 0u;

    // --- AMD FidelityFX SDK 2.4 (FSR 3.1 / FSR 4 + optional FSR 3 Frame Generation) ---
    HMODULE ffx_upscaler_mod = nullptr;
    HMODULE ffx_fg_mod = nullptr;
    HMODULE ffx_loader_mod = nullptr;
    bool ffx_fg_supported = false;
    PfnFfxCreateContext ffx_create = nullptr;
    PfnFfxDestroyContext ffx_destroy = nullptr;
    PfnFfxDispatch ffx_dispatch = nullptr;
    PfnFfxQuery ffx_query = nullptr;
    ffxContext ffx_ctx = nullptr;
    uint32_t ffx_rw = 0u, ffx_rh = 0u, ffx_dw = 0u, ffx_dh = 0u;

    // --- NVIDIA Streamline 2.14 (DLSS SR + DLSS 3.5+ Ray Reconstruction + DLSS-G + Reflex) ---
    bool sl_dlss_supported = false;
    bool sl_dlss_rr_supported = false;
    bool sl_dlss_g_supported = false;
    bool sl_reflex_supported = false;
    bool sl_device_bound = false;
    bool sl_reflex_active = false;
    bool sl_rr_active = false;
    uint32_t fg_supported_mask = 0u; // bit0=DLSS-G, bit1=FSR3-FI
    uint32_t fg_active_mode = 0u;    // 0=off, 1=DLSS-G, 2=FSR3-FI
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

    // --- Intel XeSS 3.0 ---
    HMODULE xess_mod = nullptr;
    PfnXessD3D12CreateContext xess_create = nullptr;
    PfnXessD3D12Init xess_init = nullptr;
    PfnXessD3D12Execute xess_execute = nullptr;
    PfnXessDestroyContext xess_destroy = nullptr;
    PfnXessSetVelocityScale xess_set_vel_scale = nullptr;
    PfnXessSetJitterScale xess_set_jit_scale = nullptr;
    xess_context_handle_t xess_ctx = nullptr;
    uint32_t xess_dw = 0u, xess_dh = 0u, xess_quality = 99u;
};

SceneState::SceneState() = default;
SceneState::~SceneState() = default;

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
                if (u.ffx_fg_mod) {
                    u.ffx_fg_supported = true;
                    u.fg_supported_mask |= 2u;
                }
            }
            u.ffx_loader_mod = LoadLibraryExW(loader_p.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
            if (u.ffx_loader_mod) {
                u.ffx_create  = reinterpret_cast<PfnFfxCreateContext>(GetProcAddress(u.ffx_loader_mod, "ffxCreateContext"));
                u.ffx_destroy = reinterpret_cast<PfnFfxDestroyContext>(GetProcAddress(u.ffx_loader_mod, "ffxDestroyContext"));
                u.ffx_dispatch= reinterpret_cast<PfnFfxDispatch>(GetProcAddress(u.ffx_loader_mod, "ffxDispatch"));
                u.ffx_query   = reinterpret_cast<PfnFfxQuery>(GetProcAddress(u.ffx_loader_mod, "ffxQuery"));
                if (u.ffx_create && u.ffx_destroy && u.ffx_dispatch) {
                    u.available_mask |= (1u << TR_RHI_UPSCALER_FSR);
                    ctx.caps.vendor_dll_flags |= TR_RHI_DLL_FIDELITYFX;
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

    // 3. Probe Intel XeSS 3.0 (`libxess.dll`)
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
    }

    sc.temporal_stats.available_backends = u.available_mask;
    sc.nextgen_stats.dlss_rr_supported = u.sl_dlss_rr_supported ? 1u : 0u;
    sc.nextgen_stats.frame_gen_supported_mask = u.fg_supported_mask;
    sc.nextgen_stats.frame_gen_multiplier = 1u;
    return true;
}

void shutdown_upscaler_system(RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->upscaler) return;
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
    sc.nextgen_stats.frame_gen_multiplier = (u.fg_active_mode != 0u) ? 2u : 1u;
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

    // Configure NVIDIA Reflex Low Latency + optional driver FPS cap when requested
    // Note: DLSS-G Frame Generation strictly requires Reflex Low Latency active!
    if (u.sl_reflex_set_options) {
        uint32_t fg_req = ctx.scene->nextgen_cfg.frame_gen_mode;
        bool want_dlss_g = u.sl_dlss_g_supported && (fg_req == TR_RHI_FG_AUTO || fg_req == TR_RHI_FG_DLSS_G);
        uint32_t rm = ctx.scene->temporal_cfg.reflex_mode;
        if (want_dlss_g && rm == 0u) rm = 1u;
        sl::ReflexOptions ro = {};
        ro.mode = (rm == 2u) ? sl::ReflexMode::eLowLatencyWithBoost
                : (rm == 1u) ? sl::ReflexMode::eLowLatency
                             : sl::ReflexMode::eOff;
        ro.frameLimitUs = (u.sl_fps_cap > 0u) ? (1000000u / u.sl_fps_cap) : 0u;
        if (u.sl_reflex_set_options(ro) == sl::Result::eOk) {
            u.sl_reflex_active = (rm > 0u);
        }
    }

    // Configure DLSS-G Frame Generation when explicitly requested + hardware supported + Reflex active
    if (u.sl_dlss_g_supported && u.sl_dlssg_set_options) {
        uint32_t fg_req = ctx.scene->nextgen_cfg.frame_gen_mode;
        bool enable_fg = u.sl_reflex_active && (fg_req == TR_RHI_FG_AUTO || fg_req == TR_RHI_FG_DLSS_G);
        sl::DLSSGOptions fg_opts = {};
        fg_opts.mode = enable_fg ? sl::DLSSGMode::eOn : sl::DLSSGMode::eOff;
        fg_opts.numFramesToGenerate = 1u;
        fg_opts.colorWidth = dw;
        fg_opts.colorHeight = dh;
        fg_opts.mvecDepthWidth = ctx.scene->render_w;
        fg_opts.mvecDepthHeight = ctx.scene->render_h;
        fg_opts.numBackBuffers = 3u;
        if (u.sl_dlssg_set_options(sl::ViewportHandle(u.sl_viewport_id), fg_opts) == sl::Result::eOk) {
            u.fg_active_mode = enable_fg ? 1u : 0u;
        } else {
            u.fg_active_mode = 0u;
        }
    } else {
        u.fg_active_mode = 0u;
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

static void transition_inputs_for_vendor_sdk(SceneState &sc, nvrhi::ICommandList *cmd) {
    cmd->setTextureState(sc.hdr_tex,          nvrhi::AllSubresources, nvrhi::ResourceStates::ShaderResource);
    cmd->setTextureState(sc.depth_tex,        nvrhi::AllSubresources, nvrhi::ResourceStates::ShaderResource);
    cmd->setTextureState(sc.motion_tex,       nvrhi::AllSubresources, nvrhi::ResourceStates::ShaderResource);
    cmd->setTextureState(sc.reactive_tex,     nvrhi::AllSubresources, nvrhi::ResourceStates::ShaderResource);
    cmd->setTextureState(sc.linear_depth_tex, nvrhi::AllSubresources, nvrhi::ResourceStates::ShaderResource);
    cmd->setTextureState(sc.upscaled_hdr_tex, nvrhi::AllSubresources, nvrhi::ResourceStates::UnorderedAccess);
    cmd->commitBarriers();
}

bool dispatch_upscaler_pass(
    RhiContext &ctx,
    nvrhi::ICommandList *cmd,
    const GpuSceneParamsV2 &sp,
    bool reset_history,
    uint32_t &out_active_used)
{
    auto &sc = *ctx.scene;
    auto &u = *sc.upscaler;

    uint32_t desired = select_active_upscaler(ctx, sc.temporal_cfg.upscaler_mode);
    out_active_used = desired;
    if (desired == TR_RHI_UPSCALER_OFF) {
        return true;
    }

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
        transition_inputs_for_vendor_sdk(sc, cmd);
        const bool any_rt_on = (sc.rt_stats.rt_reflections_active || sc.rt_stats.rt_shadows_active || sc.rt_stats.rt_gi_active);
        const bool try_rr = (sc.nextgen_cfg.ray_reconstruction_mode != 0u) && any_rt_on && u.sl_dlss_rr_supported && u.sl_dlssd_set_options != nullptr;
        if (try_rr && sc.gbuf_nrm_tex) {
            cmd->setTextureState(sc.gbuf_nrm_tex, nvrhi::AllSubresources, nvrhi::ResourceStates::ShaderResource);
            cmd->commitBarriers();
        }

        uint32_t fidx32 = static_cast<uint32_t>(sc.frame_index & 0xFFFFFFFFu);
        sl::FrameToken *token = nullptr;
        if (slh.pfn_get_frame_token(token, &fidx32) == sl::Result::eOk && token) {
            sl::ViewportHandle vp_h(u.sl_viewport_id);

            sl::float4x4 sl_vp_curr = {}, sl_inv_vp_curr = {}, sl_vp_prev = {};
            std::memcpy(&sl_vp_curr, sp.unjittered_vp, sizeof(sl_vp_curr));
            std::memcpy(&sl_vp_prev, sp.prev_unjittered_vp, sizeof(sl_vp_prev));
            sl::matrixFullInvert(sl_inv_vp_curr, sl_vp_curr);

            sl::Constants c = {};
            float aspect = static_cast<float>(sc.display_w) / static_cast<float>(std::max(sc.display_h, 1u));
            c.cameraViewToClip = make_sl_perspective_zo(sp.camera_params[2], aspect, sp.camera_params[0], sp.camera_params[1]);
            sl::matrixFullInvert(c.clipToCameraView, c.cameraViewToClip);
            sl::matrixMul(c.clipToPrevClip, sl_inv_vp_curr, sl_vp_prev);
            sl::matrixFullInvert(c.prevClipToClip, c.clipToPrevClip);
            c.jitterOffset = sl::float2(sp.jitter_params[0], sp.jitter_params[1]);
            c.mvecScale    = sl::float2(1.0f, 1.0f);
            // Extract real world-space camera basis vectors from inv_view_proj for NVIDIA Streamline DLSS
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
            // Orient cup to agree with top-center NDC (+y) ray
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
                sl::matrixMul(rro.worldToCameraView, sl_vp_curr, c.clipToCameraView);
                sl::matrixFullInvert(rro.cameraViewToWorld, rro.worldToCameraView);
                rro.dlaaPreset = sl::DLSSDPreset::ePresetF;
                rro.qualityPreset = sl::DLSSDPreset::ePresetF;
                rro.balancedPreset = sl::DLSSDPreset::ePresetF;
                rro.performancePreset = sl::DLSSDPreset::ePresetF;
                rro.ultraPerformancePreset = sl::DLSSDPreset::ePresetF;
                if (u.sl_dlssd_set_options(vp_h, rro) == sl::Result::eOk &&
                    slh.pfn_eval_feature(sl::kFeatureDLSS_RR, *token, inputs, 1u, d3d_cmd) == sl::Result::eOk)
                {
                    u.sl_rr_active = true;
                    cmd->clearState();
                    out_active_used = TR_RHI_UPSCALER_DLSS;
                    upscaler_sync_nextgen_stats(ctx);
                    return true;
                }
            }

            sl::Result res = slh.pfn_eval_feature(sl::kFeatureDLSS, *token, inputs, 1u, d3d_cmd);
            cmd->clearState();
            if (res == sl::Result::eOk) {
                out_active_used = TR_RHI_UPSCALER_DLSS;
                upscaler_sync_nextgen_stats(ctx);
                return true;
            }
        }
        cmd->clearState();
    }

    // 3. Intel XeSS 3.0 (`libxess.dll`)
    if (desired == TR_RHI_UPSCALER_XESS && d3d_cmd &&
        ensure_xess_context(ctx, sc.temporal_cfg.quality_mode, sc.render_w, sc.render_h, sc.display_w, sc.display_h))
    {
        transition_inputs_for_vendor_sdk(sc, cmd);

        // XeSS expects strictly NON_PIXEL_SHADER_RESOURCE on input textures
        D3D12_RESOURCE_BARRIER to_np[4] = {};
        ID3D12Resource *x_in[4] = { hdr_res, depth_res, mv_res, react_res };
        for (int i = 0; i < 4; ++i) {
            to_np[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            to_np[i].Transition.pResource = x_in[i];
            to_np[i].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            to_np[i].Transition.StateBefore = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
            to_np[i].Transition.StateAfter  = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        }
        d3d_cmd->ResourceBarrier(4u, to_np);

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

        D3D12_RESOURCE_BARRIER from_np[4] = {};
        for (int i = 0; i < 4; ++i) {
            from_np[i] = to_np[i];
            std::swap(from_np[i].Transition.StateBefore, from_np[i].Transition.StateAfter);
        }
        d3d_cmd->ResourceBarrier(4u, from_np);
        cmd->clearState();

        if (xr == XESS_RESULT_SUCCESS) {
            out_active_used = TR_RHI_UPSCALER_XESS;
            return true;
        }
    }

    // 4. Built-in HLSL SM 6.6 TAAU + RCAS (100% GPU coverage, zero external DLLs, instant fallback!)
    dispatch_builtin_taau_rcas(sc, cmd);
    out_active_used = TR_RHI_UPSCALER_TAAU;
    return true;
}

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
    sl::ReflexOptions ro = {};
    ro.mode = (rm == 2u) ? sl::ReflexMode::eLowLatencyWithBoost
            : (rm == 1u) ? sl::ReflexMode::eLowLatency
                         : sl::ReflexMode::eOff;
    ro.frameLimitUs = (fps_cap > 0u) ? (1000000u / fps_cap) : 0u;
    return u.sl_reflex_set_options(ro) == sl::Result::eOk;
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
    uint32_t fidx32 = static_cast<uint32_t>(frame_idx & 0xFFFFFFFFu);
    sl::FrameToken *token = nullptr;
    if (slh.pfn_get_frame_token(token, &fidx32) == sl::Result::eOk && token) {
        u.sl_pcl_set_marker(m, *token);
    }
}

} // namespace threert_rhi
