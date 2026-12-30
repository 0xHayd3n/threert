// Three-Rattle Native RHI — NVRHI DirectX 12 Device, Agility SDK, DirectComposition & Swapchain Core
#include "rhi_internal.h"

#include <meshoptimizer.h>

#ifdef THREERT_HAS_DXIL
#include "g_phase0_vs_dxil.h"
#include "g_phase0_ps_dxil.h"
#include "g_phase0_cs_dxil.h"
#endif
#include "g_phase0_vs_spv.h"
#include "g_phase0_ps_spv.h"
#include "g_phase0_cs_spv.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <unordered_set>

namespace threert_rhi {

uint64_t now_us() {
#ifdef _WIN32
    static LARGE_INTEGER freq = {};
    if (freq.QuadPart == 0) {
        QueryPerformanceFrequency(&freq);
    }
    LARGE_INTEGER ctr = {};
    QueryPerformanceCounter(&ctr);
    return static_cast<uint64_t>((ctr.QuadPart * 1000000LL) / freq.QuadPart);
#else
    using namespace std::chrono;
    return static_cast<uint64_t>(duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count());
#endif
}

void RhiMessageCallback::message(nvrhi::MessageSeverity severity, const char *messageText) {
    if (!messageText) return;
    if (severity == nvrhi::MessageSeverity::Warning || severity == nvrhi::MessageSeverity::Error || severity == nvrhi::MessageSeverity::Fatal) {
        std::fprintf(stderr, "[threert_rhi][NVRHI] %s\n", messageText);
    }
}

// ============================================================================
// Phase 11.1: Persistent D3D12 PSO Pipeline Library (.dxilpso)
// ============================================================================
#ifdef _WIN32
struct D3D12PsoCacheState {
    static constexpr uint32_t kMagic   = 0x4F535054u; // 'TPSO'
    static constexpr uint32_t kVersion = 1u;

    struct DiskHeader {
        uint32_t magic;
        uint32_t version;
        uint32_t vendor_id;
        uint32_t device_id;
        uint32_t subsys_id;
        uint32_t revision;
        uint32_t nvrhi_ver;
        uint32_t key_count;
        uint64_t driver_ver;
        uint64_t payload_bytes;
        uint64_t payload_fnv1a;
    };

    std::shared_mutex mu;
    std::wstring cache_file_w;
    uint32_t vendor_id = 0u;
    uint32_t device_id = 0u;
    uint32_t subsys_id = 0u;
    uint32_t revision  = 0u;
    uint64_t driver_ver = 0ull;

    // D3D12 spec: loaded_blob MUST outlive lib1! Declare loaded_blob BEFORE lib1 so lib1 destroys first.
    std::vector<uint8_t> loaded_blob;
    ComPtr<ID3D12PipelineLibrary1> lib1;
    std::unordered_set<uint64_t> known_keys;

    std::atomic<uint32_t> hits{ 0u };
    std::atomic<uint32_t> misses{ 0u };
    uint32_t disk_kb = 0u;
    bool active = false;
    bool dirty = false;

    ~D3D12PsoCacheState() {
        lib1.Reset();
        loaded_blob.clear();
    }

    static uint64_t fnv1a64(const void *data, size_t len) {
        uint64_t h = 14695981039346656037ull;
        const auto *p = static_cast<const uint8_t *>(data);
        for (size_t i = 0u; i < len; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 1099511628211ull;
        }
        return h;
    }

    static void format_key_name(uint64_t key, wchar_t out[24]) {
        static constexpr wchar_t kHex[] = L"0123456789abcdef";
        out[0] = L'P';
        out[1] = L'_';
        for (int i = 0; i < 16; ++i) {
            out[2 + i] = kHex[(key >> ((15 - i) * 4)) & 0xFu];
        }
        out[18] = L'\0';
    }

    bool init(ID3D12Device *dev, IDXGIAdapter *adapter, const std::wstring &dir_w) {
        if (!dev || !adapter || dir_w.empty()) return false;
        ComPtr<ID3D12Device1> dev1;
        if (FAILED(dev->QueryInterface(IID_PPV_ARGS(&dev1))) || !dev1) return false;

        DXGI_ADAPTER_DESC ad = {};
        if (SUCCEEDED(adapter->GetDesc(&ad))) {
            vendor_id = ad.VendorId;
            device_id = ad.DeviceId;
            subsys_id = ad.SubSysId;
            revision  = ad.Revision;
        }
        LARGE_INTEGER umd = {};
        if (SUCCEEDED(adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &umd))) {
            driver_ver = static_cast<uint64_t>(umd.QuadPart);
        }

        CreateDirectoryW(dir_w.c_str(), nullptr);
        cache_file_w = dir_w + L"\\threert_dx12_pso_v1.dxilpso";

        HANDLE fh = CreateFileW(cache_file_w.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (fh != INVALID_HANDLE_VALUE) {
            LARGE_INTEGER fsz = {};
            if (GetFileSizeEx(fh, &fsz) && fsz.QuadPart >= static_cast<LONGLONG>(sizeof(DiskHeader)) &&
                fsz.QuadPart <= (256LL * 1024LL * 1024LL)) {
                DiskHeader hdr = {};
                DWORD rd = 0u;
                if (ReadFile(fh, &hdr, sizeof(hdr), &rd, nullptr) && rd == sizeof(hdr) &&
                    hdr.magic == kMagic && hdr.version == kVersion &&
                    hdr.vendor_id == vendor_id && hdr.device_id == device_id &&
                    hdr.subsys_id == subsys_id && hdr.revision == revision &&
                    hdr.driver_ver == driver_ver && hdr.nvrhi_ver == nvrhi::c_HeaderVersion &&
                    hdr.key_count <= 4096u) {
                    const uint64_t keys_bytes = static_cast<uint64_t>(hdr.key_count) * sizeof(uint64_t);
                    const uint64_t expect_sz = sizeof(DiskHeader) + keys_bytes + hdr.payload_bytes;
                    if (static_cast<uint64_t>(fsz.QuadPart) == expect_sz && hdr.payload_bytes > 0ull) {
                        std::vector<uint64_t> keys(hdr.key_count);
                        std::vector<uint8_t> blob(static_cast<size_t>(hdr.payload_bytes));
                        DWORD rd_k = 0u, rd_b = 0u;
                        const bool ok_k = (keys_bytes == 0ull) || (ReadFile(fh, keys.data(), static_cast<DWORD>(keys_bytes), &rd_k, nullptr) && rd_k == keys_bytes);
                        const bool ok_b = ReadFile(fh, blob.data(), static_cast<DWORD>(hdr.payload_bytes), &rd_b, nullptr) && rd_b == hdr.payload_bytes;
                        if (ok_k && ok_b && fnv1a64(blob.data(), blob.size()) == hdr.payload_fnv1a) {
                            loaded_blob = std::move(blob);
                            HRESULT hr = dev1->CreatePipelineLibrary(loaded_blob.data(), loaded_blob.size(), IID_PPV_ARGS(&lib1));
                            if (SUCCEEDED(hr) && lib1) {
                                for (uint64_t k : keys) known_keys.insert(k);
                                disk_kb = static_cast<uint32_t>((expect_sz + 1023ull) / 1024ull);
                                active = true;
                            } else {
                                lib1.Reset();
                                loaded_blob.clear();
                                known_keys.clear();
                            }
                        }
                    }
                }
            }
            CloseHandle(fh);
        }

        if (!lib1) {
            if (SUCCEEDED(dev1->CreatePipelineLibrary(nullptr, 0u, IID_PPV_ARGS(&lib1))) && lib1) {
                active = true;
            }
        }
        return active;
    }

    bool flush_to_disk() {
        std::unique_lock<std::shared_mutex> lk(mu);
        if (!active || !lib1 || !dirty || cache_file_w.empty()) return false;
        const size_t ser_sz = lib1->GetSerializedSize();
        if (ser_sz == 0u || ser_sz > (256u * 1024u * 1024u)) return false;
        std::vector<uint8_t> payload(ser_sz);
        if (FAILED(lib1->Serialize(payload.data(), payload.size()))) return false;

        std::vector<uint64_t> keys;
        keys.reserve(known_keys.size());
        for (uint64_t k : known_keys) keys.push_back(k);

        DiskHeader hdr = {};
        hdr.magic         = kMagic;
        hdr.version       = kVersion;
        hdr.vendor_id     = vendor_id;
        hdr.device_id     = device_id;
        hdr.subsys_id     = subsys_id;
        hdr.revision      = revision;
        hdr.nvrhi_ver     = nvrhi::c_HeaderVersion;
        hdr.key_count     = static_cast<uint32_t>(keys.size());
        hdr.driver_ver    = driver_ver;
        hdr.payload_bytes = static_cast<uint64_t>(payload.size());
        hdr.payload_fnv1a = fnv1a64(payload.data(), payload.size());

        std::wstring tmp_w = cache_file_w + L".tmp." + std::to_wstring(GetCurrentProcessId());
        HANDLE fh = CreateFileW(tmp_w.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (fh == INVALID_HANDLE_VALUE) return false;
        DWORD wr = 0u;
        bool ok = WriteFile(fh, &hdr, sizeof(hdr), &wr, nullptr) && wr == sizeof(hdr);
        if (ok && !keys.empty()) {
            const DWORD kb = static_cast<DWORD>(keys.size() * sizeof(uint64_t));
            ok = WriteFile(fh, keys.data(), kb, &wr, nullptr) && wr == kb;
        }
        if (ok) {
            const DWORD pb = static_cast<DWORD>(payload.size());
            ok = WriteFile(fh, payload.data(), pb, &wr, nullptr) && wr == pb;
        }
        CloseHandle(fh);
        if (!ok) {
            DeleteFileW(tmp_w.c_str());
            return false;
        }
        if (!MoveFileExW(tmp_w.c_str(), cache_file_w.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            DeleteFileW(tmp_w.c_str());
            return false;
        }
        const uint64_t total_b = sizeof(hdr) + keys.size() * sizeof(uint64_t) + payload.size();
        disk_kb = static_cast<uint32_t>((total_b + 1023ull) / 1024ull);
        dirty = false;
        return true;
    }

    static bool cb_try_load_gfx(void *ud, uint64_t key, const D3D12_GRAPHICS_PIPELINE_STATE_DESC *desc, ID3D12PipelineState **out) {
        auto *self = static_cast<D3D12PsoCacheState *>(ud);
        if (!self || !desc || !out) return false;
        std::shared_lock<std::shared_mutex> lk(self->mu);
        if (!self->active || !self->lib1 || self->known_keys.find(key) == self->known_keys.end()) {
            self->misses.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        wchar_t name[24];
        format_key_name(key, name);
        if (SUCCEEDED(self->lib1->LoadGraphicsPipeline(name, desc, IID_PPV_ARGS(out))) && *out) {
            self->hits.fetch_add(1u, std::memory_order_relaxed);
            return true;
        }
        self->misses.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    static bool cb_try_load_cs(void *ud, uint64_t key, const D3D12_COMPUTE_PIPELINE_STATE_DESC *desc, ID3D12PipelineState **out) {
        auto *self = static_cast<D3D12PsoCacheState *>(ud);
        if (!self || !desc || !out) return false;
        std::shared_lock<std::shared_mutex> lk(self->mu);
        if (!self->active || !self->lib1 || self->known_keys.find(key) == self->known_keys.end()) {
            self->misses.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        wchar_t name[24];
        format_key_name(key, name);
        if (SUCCEEDED(self->lib1->LoadComputePipeline(name, desc, IID_PPV_ARGS(out))) && *out) {
            self->hits.fetch_add(1u, std::memory_order_relaxed);
            return true;
        }
        self->misses.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    static bool cb_try_load_stream(void *ud, uint64_t key, const D3D12_PIPELINE_STATE_STREAM_DESC *desc, ID3D12PipelineState **out) {
        auto *self = static_cast<D3D12PsoCacheState *>(ud);
        if (!self || !desc || !out) return false;
        std::shared_lock<std::shared_mutex> lk(self->mu);
        if (!self->active || !self->lib1 || self->known_keys.find(key) == self->known_keys.end()) {
            self->misses.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        wchar_t name[24];
        format_key_name(key, name);
        if (SUCCEEDED(self->lib1->LoadPipeline(name, desc, IID_PPV_ARGS(out))) && *out) {
            self->hits.fetch_add(1u, std::memory_order_relaxed);
            return true;
        }
        self->misses.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    static void cb_store_pso(void *ud, uint64_t key, ID3D12PipelineState *pso) {
        auto *self = static_cast<D3D12PsoCacheState *>(ud);
        if (!self || !pso) return;
        std::unique_lock<std::shared_mutex> lk(self->mu);
        if (!self->active || !self->lib1) return;
        if (self->known_keys.find(key) != self->known_keys.end()) return;
        wchar_t name[24];
        format_key_name(key, name);
        if (SUCCEEDED(self->lib1->StorePipeline(name, pso))) {
            self->known_keys.insert(key);
            self->dirty = true;
        }
    }
};

void D3D12PsoCacheDeleter::operator()(D3D12PsoCacheState *p) const {
    delete p;
}

static std::mutex g_pso_cache_dir_mu;
static std::string g_pso_cache_dir_utf8;

static std::wstring resolve_pso_cache_dir_w() {
    std::string dir;
    {
        std::lock_guard<std::mutex> lk(g_pso_cache_dir_mu);
        dir = g_pso_cache_dir_utf8;
    }
    if (!dir.empty()) {
        int n = MultiByteToWideChar(CP_UTF8, 0, dir.c_str(), -1, nullptr, 0);
        if (n > 1) {
            std::wstring w(static_cast<size_t>(n - 1), L'\0');
            MultiByteToWideChar(CP_UTF8, 0, dir.c_str(), -1, w.data(), n);
            return w;
        }
    }
    wchar_t local_app[MAX_PATH] = {};
    if (GetEnvironmentVariableW(L"LOCALAPPDATA", local_app, MAX_PATH) > 0) {
        std::wstring root = std::wstring(local_app) + L"\\ThreeRTRHI";
        CreateDirectoryW(root.c_str(), nullptr);
        return root + L"\\pso_cache";
    }
    return {};
}

void query_pso_cache_stats(const RhiContext &ctx, uint32_t &active, uint32_t &hits, uint32_t &misses, uint32_t &cache_kb) {
    active = 0u; hits = 0u; misses = 0u; cache_kb = 0u;
    if (!ctx.pso_cache) return;
    std::shared_lock<std::shared_mutex> lk(ctx.pso_cache->mu);
    active   = ctx.pso_cache->active ? 1u : 0u;
    hits     = ctx.pso_cache->hits.load(std::memory_order_relaxed);
    misses   = ctx.pso_cache->misses.load(std::memory_order_relaxed);
    cache_kb = ctx.pso_cache->disk_kb;
}

bool flush_pso_cache_internal(RhiContext &ctx) {
    return ctx.pso_cache ? ctx.pso_cache->flush_to_disk() : false;
}
#else
void query_pso_cache_stats(const RhiContext &, uint32_t &active, uint32_t &hits, uint32_t &misses, uint32_t &kb) {
    active = hits = misses = kb = 0u;
}
bool flush_pso_cache_internal(RhiContext &) { return false; }
#endif

namespace {

struct SmokeParamsCpu {
    float viewport_time[4];
};

#ifdef _WIN32
std::string wide_to_utf8(const wchar_t *wstr) {
    if (!wstr || !*wstr) return {};
    int needed = WideCharToMultiByte(CP_UTF8, 0, wstr, -1, nullptr, 0, nullptr, nullptr);
    if (needed <= 1) return {};
    std::string out(static_cast<size_t>(needed - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wstr, -1, out.data(), needed, nullptr, nullptr);
    return out;
}

bool try_probe_dll(const wchar_t *filename) {
    HMODULE mod = LoadLibraryExW(filename, nullptr, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_APPLICATION_DIR);
    if (mod) {
        FreeLibrary(mod);
        return true;
    }
    return false;
}

bool file_exists_w(const std::wstring &path) {
    DWORD attrs = GetFileAttributesW(path.c_str());
    return attrs != INVALID_FILE_ATTRIBUTES && !(attrs & FILE_ATTRIBUTE_DIRECTORY);
}

std::wstring exe_directory_w() {
    wchar_t buf[MAX_PATH] = {};
    DWORD len = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    if (len == 0 || len >= MAX_PATH) return {};
    std::wstring s(buf, len);
    size_t slash = s.find_last_of(L"\\/");
    return (slash != std::wstring::npos) ? s.substr(0, slash) : std::wstring();
}

HRESULT create_d3d12_device_with_optional_agility(
    IDXGIAdapter4 *adapter,
    bool enable_validation,
    ComPtr<ID3D12Device> &out_device,
    uint32_t &out_agility_ver)
{
    out_agility_ver = 0u;
    std::wstring exe_dir = exe_directory_w();
    std::wstring candidate_dir;
    if (!exe_dir.empty() && file_exists_w(exe_dir + L"\\D3D12\\D3D12Core.dll")) {
        candidate_dir = exe_dir + L"\\D3D12";
    }

    if (!candidate_dir.empty()) {
        std::string dir_utf8 = wide_to_utf8(candidate_dir.c_str());
        ComPtr<ID3D12SDKConfiguration1> sdk_cfg;
        if (SUCCEEDED(D3D12GetInterface(CLSID_D3D12SDKConfiguration, IID_PPV_ARGS(&sdk_cfg))) && sdk_cfg) {
            ComPtr<ID3D12DeviceFactory> factory;
            if (SUCCEEDED(sdk_cfg->CreateDeviceFactory(kAgilitySdkVersion, dir_utf8.c_str(), IID_PPV_ARGS(&factory))) && factory) {
                char env_dbg[8] = {};
                char env_dred[8] = {};
                const bool want_d3d_dbg  = enable_validation && GetEnvironmentVariableA("THREERT_D3D12_DEBUG", env_dbg, sizeof(env_dbg)) > 0 && env_dbg[0] == '1';
                const bool want_d3d_dred = enable_validation && GetEnvironmentVariableA("THREERT_D3D12_DRED", env_dred, sizeof(env_dred)) > 0 && env_dred[0] == '1';
                if (want_d3d_dbg) {
                    ComPtr<ID3D12Debug> fdbg;
                    if (SUCCEEDED(factory->GetConfigurationInterface(CLSID_D3D12Debug, IID_PPV_ARGS(&fdbg))) && fdbg) {
                        fdbg->EnableDebugLayer();
                    }
                }
                if (want_d3d_dred) {
                    ComPtr<ID3D12DeviceRemovedExtendedDataSettings1> fdred;
                    if (SUCCEEDED(factory->GetConfigurationInterface(CLSID_D3D12DeviceRemovedExtendedData, IID_PPV_ARGS(&fdred))) && fdred) {
                        fdred->SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                        fdred->SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                        fdred->SetBreadcrumbContextEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                    }
                }
                if (SUCCEEDED(factory->CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&out_device))) && out_device) {
                    out_agility_ver = kAgilitySdkVersion;
                    return S_OK;
                }
            }
        }
    }

    return D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&out_device));
}
#endif

} // namespace

nvrhi::GraphicsPipelineHandle build_smoke_graphics_pipeline(
    RhiContext &ctx,
    const nvrhi::FramebufferInfo &fb_info)
{
    nvrhi::GraphicsPipelineDesc desc;
    desc.VS = ctx.vs_smoke;
    desc.PS = ctx.ps_smoke;
    desc.primType = nvrhi::PrimitiveType::TriangleList;
    desc.bindingLayouts = { ctx.gfx_layout };
    desc.renderState.depthStencilState.depthTestEnable = false;
    desc.renderState.depthStencilState.depthWriteEnable = false;
    desc.renderState.rasterState.cullMode = nvrhi::RasterCullMode::None;
    return ctx.device->createGraphicsPipeline(desc, fb_info);
}

bool init_smoke_resources(RhiContext &ctx) {
    ctx.cmd_list = ctx.device->createCommandList();
    if (!ctx.cmd_list) return false;

    ctx.vs_smoke = create_dual_shader(ctx, nvrhi::ShaderType::Vertex,  "VSMain", TR_SHADER_BYTES(ctx, g_phase0_vs));
    ctx.ps_smoke = create_dual_shader(ctx, nvrhi::ShaderType::Pixel,   "PSMain", TR_SHADER_BYTES(ctx, g_phase0_ps));
    ctx.cs_smoke = create_dual_shader(ctx, nvrhi::ShaderType::Compute, "CSMain", TR_SHADER_BYTES(ctx, g_phase0_cs));
    if (!ctx.vs_smoke || !ctx.ps_smoke || !ctx.cs_smoke) return false;

    nvrhi::BufferDesc cb_desc;
    cb_desc.byteSize = sizeof(SmokeParamsCpu);
    cb_desc.isConstantBuffer = true;
    cb_desc.initialState = nvrhi::ResourceStates::ConstantBuffer;
    cb_desc.keepInitialState = true;
    cb_desc.debugName = "SmokeParamsCB";
    ctx.params_cb = ctx.device->createBuffer(cb_desc);

    nvrhi::BufferDesc uav_desc;
    uav_desc.byteSize = 64u * sizeof(float) * 4u;
    uav_desc.structStride = sizeof(float) * 4u;
    uav_desc.canHaveUAVs = true;
    uav_desc.initialState = nvrhi::ResourceStates::UnorderedAccess;
    uav_desc.keepInitialState = true;
    uav_desc.debugName = "SmokeComputeOut";
    ctx.compute_out_buf = ctx.device->createBuffer(uav_desc);
    if (!ctx.params_cb || !ctx.compute_out_buf) return false;

    nvrhi::BindingLayoutDesc gfx_ld;
    gfx_ld.visibility = nvrhi::ShaderType::AllGraphics;
    gfx_ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
    ctx.gfx_layout = ctx.device->createBindingLayout(gfx_ld);

    nvrhi::BindingLayoutDesc cs_ld;
    cs_ld.visibility = nvrhi::ShaderType::Compute;
    cs_ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
    cs_ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(0));
    ctx.cs_layout = ctx.device->createBindingLayout(cs_ld);

    nvrhi::BindingSetDesc gfx_bd;
    gfx_bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, ctx.params_cb));
    ctx.gfx_binding_set = ctx.device->createBindingSet(gfx_bd, ctx.gfx_layout);

    nvrhi::BindingSetDesc cs_bd;
    cs_bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, ctx.params_cb));
    cs_bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(0, ctx.compute_out_buf));
    ctx.cs_binding_set = ctx.device->createBindingSet(cs_bd, ctx.cs_layout);

    nvrhi::ComputePipelineDesc cpd;
    cpd.CS = ctx.cs_smoke;
    cpd.bindingLayouts = { ctx.cs_layout };
    ctx.cs_pipeline = ctx.device->createComputePipeline(cpd);
    if (!ctx.cs_pipeline) return false;

    nvrhi::TextureDesc rt_desc;
    rt_desc.width = ctx.width;
    rt_desc.height = ctx.height;
    rt_desc.format = nvrhi::Format::RGBA8_UNORM;
    rt_desc.isRenderTarget = true;
    rt_desc.initialState = nvrhi::ResourceStates::RenderTarget;
    rt_desc.keepInitialState = true;
    rt_desc.debugName = "Phase0OffscreenRT";
    ctx.offscreen_rt = ctx.device->createTexture(rt_desc);

    nvrhi::FramebufferDesc fb_desc;
    fb_desc.addColorAttachment(ctx.offscreen_rt);
    ctx.offscreen_fb = ctx.device->createFramebuffer(fb_desc);

    nvrhi::TextureDesc st_desc;
    st_desc.width = ctx.width;
    st_desc.height = ctx.height;
    st_desc.format = nvrhi::Format::RGBA8_UNORM;
    st_desc.debugName = "Phase0ReadbackStaging";
    ctx.readback_staging = ctx.device->createStagingTexture(st_desc, nvrhi::CpuAccessMode::Read);

    ctx.offscreen_pipeline = build_smoke_graphics_pipeline(ctx, ctx.offscreen_fb->getFramebufferInfo());
    return ctx.offscreen_rt && ctx.offscreen_fb && ctx.readback_staging && ctx.offscreen_pipeline;
}

#ifdef _WIN32
namespace {

void flush_graphics_queue(RhiContext &ctx) {
    if (!ctx.d3d_device || !ctx.graphics_queue) return;
    ComPtr<ID3D12Fence> fence;
    if (FAILED(ctx.d3d_device->CreateFence(0u, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))) || !fence) return;
    HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!ev) return;
    if (SUCCEEDED(ctx.graphics_queue->Signal(fence.Get(), 1u))) {
        if (fence->GetCompletedValue() < 1u) {
            if (SUCCEEDED(fence->SetEventOnCompletion(1u, ev))) {
                WaitForSingleObject(ev, 5000u);
            }
        }
    }
    CloseHandle(ev);
}

void release_surface_resources(RhiContext &ctx) {
    fg_before_surface_release(ctx);
    if (ctx.device) {
        ctx.device->waitForIdle();
    }
    // Also flush DXGI Present() work queued on graphics_queue outside NVRHI's command-list fence!
    flush_graphics_queue(ctx);
    release_scene_surface_pipeline(ctx);
    ctx.surface_pipeline = nullptr;
    ctx.swapchain_fbs.clear();
    ctx.swapchain_textures.clear();
    ctx.swapchain_resources.clear();
    if (ctx.device) {
        ctx.device->runGarbageCollection();
    }
}

void detach_surface_internal(RhiContext &ctx) {
    release_surface_resources(ctx);
    if (ctx.dcomp_visual) {
        ctx.dcomp_visual->SetContent(nullptr);
    }
    if (ctx.dcomp_target) {
        ctx.dcomp_target->SetRoot(nullptr);
    }
    if (ctx.dcomp_device) {
        ctx.dcomp_device->Commit();
    }
    ctx.dcomp_visual.Reset();
    ctx.dcomp_target.Reset();
    ctx.dcomp_device.Reset();
    ctx.swapchain.Reset();
    fg_destroy_swapchain_proxy(ctx);
    ctx.surface_mode = TR_RHI_SURFACE_NONE;
    ctx.surface_w = 0u;
    ctx.surface_h = 0u;
    ctx.swapchain_dxgi_fmt = DXGI_FORMAT_UNKNOWN;
    ctx.swapchain_occluded = false;
    ctx.caps.surface_mode = TR_RHI_SURFACE_NONE;
}

bool wrap_swapchain_backbuffers(RhiContext &ctx) {
    ctx.swapchain_resources.resize(kSwapchainBuffers);
    ctx.swapchain_textures.resize(kSwapchainBuffers);
    ctx.swapchain_fbs.resize(kSwapchainBuffers);

    for (uint32_t i = 0; i < kSwapchainBuffers; ++i) {
        HRESULT hr = ctx.swapchain->GetBuffer(i, IID_PPV_ARGS(&ctx.swapchain_resources[i]));
        if (FAILED(hr) || !ctx.swapchain_resources[i]) {
            return false;
        }
        nvrhi::TextureDesc td;
        td.width = ctx.surface_w;
        td.height = ctx.surface_h;
        td.format = ctx.swapchain_nvrhi_fmt;
        td.isRenderTarget = true;
        td.initialState = nvrhi::ResourceStates::Present;
        td.keepInitialState = true;
        td.debugName = "SwapChainBackbuffer";

        ctx.swapchain_textures[i] = ctx.device->createHandleForNativeTexture(
            nvrhi::ObjectTypes::D3D12_Resource,
            nvrhi::Object(ctx.swapchain_resources[i].Get()),
            td);
        if (!ctx.swapchain_textures[i]) {
            return false;
        }

        nvrhi::FramebufferDesc fbd;
        fbd.addColorAttachment(ctx.swapchain_textures[i]);
        ctx.swapchain_fbs[i] = ctx.device->createFramebuffer(fbd);
        if (!ctx.swapchain_fbs[i]) {
            return false;
        }
    }

    ctx.surface_pipeline = build_smoke_graphics_pipeline(ctx, ctx.swapchain_fbs[0]->getFramebufferInfo());
    if (!ctx.surface_pipeline) return false;
    if (ctx.scene && !rebuild_scene_surface_pipeline(ctx)) return false;
    return true;
}

void choose_swapchain_format(uint32_t hdr_mode, DXGI_FORMAT &dxgi_fmt, nvrhi::Format &nvrhi_fmt, DXGI_COLOR_SPACE_TYPE &cs) {
    if (hdr_mode == TR_RHI_HDR_HDR10) {
        dxgi_fmt = DXGI_FORMAT_R10G10B10A2_UNORM;
        nvrhi_fmt = nvrhi::Format::R10G10B10A2_UNORM;
        cs = DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
    } else if (hdr_mode == TR_RHI_HDR_SCRGB) {
        dxgi_fmt = DXGI_FORMAT_R16G16B16A16_FLOAT;
        nvrhi_fmt = nvrhi::Format::RGBA16_FLOAT;
        cs = DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709;
    } else {
        dxgi_fmt = DXGI_FORMAT_R8G8B8A8_UNORM;
        nvrhi_fmt = nvrhi::Format::RGBA8_UNORM;
        cs = DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
    }
}

} // namespace

void refresh_display_hdr_caps(RhiContext &ctx) {
    if (ctx.caps.backend_id != TR_RHI_BACKEND_D3D12) return;
    ComPtr<IDXGIOutput> out0;
    if (ctx.swapchain) {
        ctx.swapchain->GetContainingOutput(&out0);
    }
    if (!out0 && ctx.adapter) {
        ctx.adapter->EnumOutputs(0u, &out0);
    }
    if (!out0) return;
    ComPtr<IDXGIOutput6> out6;
    if (SUCCEEDED(out0.As(&out6)) && out6) {
        DXGI_OUTPUT_DESC1 d1 = {};
        if (SUCCEEDED(out6->GetDesc1(&d1))) {
            ctx.caps.hdr_supported = (d1.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020) ? 1u : 0u;
            ctx.caps.hdr_max_nits  = (d1.MaxLuminance > 10.0f) ? d1.MaxLuminance : (ctx.caps.hdr_supported ? 1000.0f : 80.0f);
            ctx.hdr_output_min_nits = (d1.MinLuminance >= 0.0f) ? d1.MinLuminance : 0.0f;
        }
    }
}

#else
void refresh_display_hdr_caps(RhiContext &) {}
#endif

namespace {

bool execute_smoke_frame(
    RhiContext &ctx,
    nvrhi::IFramebuffer *fb,
    nvrhi::IGraphicsPipeline *pipe,
    uint32_t w,
    uint32_t h,
    float time_sec,
    bool copy_to_staging)
{
    SmokeParamsCpu params = {};
    params.viewport_time[0] = static_cast<float>(w);
    params.viewport_time[1] = static_cast<float>(h);
    params.viewport_time[2] = time_sec;
    params.viewport_time[3] = 1.0f;

    ctx.cmd_list->open();
    ctx.cmd_list->writeBuffer(ctx.params_cb, &params, sizeof(params));

    nvrhi::ComputeState cs_state;
    cs_state.pipeline = ctx.cs_pipeline;
    cs_state.bindings = { ctx.cs_binding_set };
    ctx.cmd_list->setComputeState(cs_state);
    ctx.cmd_list->dispatch(1, 1, 1);

    nvrhi::utils::ClearColorAttachment(ctx.cmd_list, fb, 0, nvrhi::Color(0.01f, 0.02f, 0.05f, 1.0f));
    nvrhi::GraphicsState gs;
    gs.pipeline = pipe;
    gs.framebuffer = fb;
    gs.viewport.addViewportAndScissorRect(nvrhi::Viewport(static_cast<float>(w), static_cast<float>(h)));
    gs.bindings = { ctx.gfx_binding_set };
    ctx.cmd_list->setGraphicsState(gs);

    nvrhi::DrawArguments args;
    args.vertexCount = 3;
    ctx.cmd_list->draw(args);

    if (copy_to_staging) {
        nvrhi::TextureSlice slice;
        slice.width = w;
        slice.height = h;
        ctx.cmd_list->copyTexture(ctx.readback_staging, slice, ctx.offscreen_rt, slice);
    }

    ctx.cmd_list->close();
    ctx.device->executeCommandList(ctx.cmd_list);
    return true;
}

#ifdef _WIN32
LRESULT CALLBACK test_wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    return DefWindowProcW(hwnd, msg, wp, lp);
}

struct EnumThreadCtx {
    HWND found = nullptr;
};

BOOL CALLBACK enum_thread_wnd_cb(HWND hwnd, LPARAM lparam) {
    auto *c = reinterpret_cast<EnumThreadCtx *>(lparam);
    if (!c->found && IsWindow(hwnd)) {
        wchar_t cls[64] = {};
        GetClassNameW(hwnd, cls, 64);
        if (wcscmp(cls, L"MSCTFIME UI") != 0 && wcscmp(cls, L"IME") != 0) {
            c->found = hwnd;
            return FALSE;
        }
    }
    return TRUE;
}
#endif

} // namespace

} // namespace threert_rhi

extern "C" {

uint32_t tr_rhi_probe_vendor_dlls(void) {
    uint32_t flags = 0u;
#ifdef _WIN32
    std::wstring exe_dir = threert_rhi::exe_directory_w();
    if (!exe_dir.empty() && threert_rhi::file_exists_w(exe_dir + L"\\D3D12\\D3D12Core.dll")) {
        flags |= TR_RHI_DLL_AGILITY_SDK;
    }
    if (!threert_rhi::find_upscaler_dll_path(L"sl.interposer.dll", L"streamline\\bin").empty() ||
        threert_rhi::try_probe_dll(L"sl.interposer.dll")) {
        flags |= TR_RHI_DLL_STREAMLINE;
    }
    if (!threert_rhi::find_upscaler_dll_path(L"amd_fidelityfx_loader_dx12.dll", L"fidelityfx\\bin").empty() ||
        threert_rhi::try_probe_dll(L"amd_fidelityfx_loader_dx12.dll") ||
        threert_rhi::try_probe_dll(L"amd_fidelityfx_dx12.dll")) {
        flags |= TR_RHI_DLL_FIDELITYFX;
    }
    if (!threert_rhi::find_upscaler_dll_path(L"libxess.dll", L"xess\\bin").empty() ||
        threert_rhi::try_probe_dll(L"libxess.dll")) {
        flags |= TR_RHI_DLL_XESS;
    }
    if ((!exe_dir.empty() && threert_rhi::file_exists_w(exe_dir + L"\\dstorage\\dstorage.dll")) ||
        !threert_rhi::find_upscaler_dll_path(L"dstorage.dll", L"dstorage\\bin\\x64").empty() ||
        threert_rhi::try_probe_dll(L"dstorage.dll")) {
        flags |= TR_RHI_DLL_DSTORAGE;
    }
#endif
    return flags;
}

#if defined(_WIN32) && defined(THREERT_HAS_DXIL)
uint64_t tr_rhi_create(uint32_t width, uint32_t height, uint32_t enable_validation) {
    if (width == 0u || height == 0u) return 0u;

    auto ctx = std::make_unique<threert_rhi::RhiContext>();
    ctx->width = width;
    ctx->height = height;
    ctx->validation_enabled = (enable_validation != 0u);

    UINT factory_flags = 0u;
    if (ctx->validation_enabled) {
        char env_dbg[8] = {};
        char env_dred[8] = {};
        if (GetEnvironmentVariableA("THREERT_D3D12_DEBUG", env_dbg, sizeof(env_dbg)) > 0 && env_dbg[0] == '1') {
            threert_rhi::ComPtr<ID3D12Debug> debug_ctrl;
            if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug_ctrl))) && debug_ctrl) {
                debug_ctrl->EnableDebugLayer();
                factory_flags |= DXGI_CREATE_FACTORY_DEBUG;
            }
        }
        if (GetEnvironmentVariableA("THREERT_D3D12_DRED", env_dred, sizeof(env_dred)) > 0 && env_dred[0] == '1') {
            threert_rhi::ComPtr<ID3D12DeviceRemovedExtendedDataSettings1> dred_cfg;
            if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dred_cfg))) && dred_cfg) {
                dred_cfg->SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                dred_cfg->SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                dred_cfg->SetBreadcrumbContextEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
            }
        }
    }

    if (FAILED(CreateDXGIFactory2(factory_flags, IID_PPV_ARGS(&ctx->dxgi_factory))) || !ctx->dxgi_factory) {
        return 0u;
    }

    for (UINT idx = 0; ; ++idx) {
        threert_rhi::ComPtr<IDXGIAdapter1> cand;
        if (ctx->dxgi_factory->EnumAdapterByGpuPreference(idx, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&cand)) == DXGI_ERROR_NOT_FOUND) {
            break;
        }
        DXGI_ADAPTER_DESC1 desc = {};
        if (FAILED(cand->GetDesc1(&desc))) continue;
        if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
        if (SUCCEEDED(cand.As(&ctx->adapter)) && ctx->adapter) {
            ctx->adapter_name = threert_rhi::wide_to_utf8(desc.Description);
            ctx->caps.dedicated_vram_mb = static_cast<uint32_t>(desc.DedicatedVideoMemory / (1024ull * 1024ull));
            break;
        }
    }
    if (!ctx->adapter) {
        threert_rhi::ComPtr<IDXGIAdapter1> warp;
        if (SUCCEEDED(ctx->dxgi_factory->EnumWarpAdapter(IID_PPV_ARGS(&warp))) && SUCCEEDED(warp.As(&ctx->adapter))) {
            DXGI_ADAPTER_DESC1 desc = {};
            if (SUCCEEDED(warp->GetDesc1(&desc))) {
                ctx->adapter_name = threert_rhi::wide_to_utf8(desc.Description);
            }
        }
    }
    if (!ctx->adapter) return 0u;

    uint32_t agility_ver = 0u;
    if (FAILED(threert_rhi::create_d3d12_device_with_optional_agility(ctx->adapter.Get(), ctx->validation_enabled, ctx->d3d_device, agility_ver)) || !ctx->d3d_device) {
        return 0u;
    }

    if (ctx->validation_enabled) {
        threert_rhi::ComPtr<ID3D12InfoQueue1> iq1;
        if (SUCCEEDED(ctx->d3d_device.As(&iq1)) && iq1) {
            DWORD cookie = 0u;
            iq1->RegisterMessageCallback(
                [](D3D12_MESSAGE_CATEGORY, D3D12_MESSAGE_SEVERITY sev, D3D12_MESSAGE_ID id, LPCSTR desc, void *) {
                    static uint32_t s_d3d_err_count = 0u;
                    if (sev <= D3D12_MESSAGE_SEVERITY_ERROR && desc && s_d3d_err_count < 60u) {
                        ++s_d3d_err_count;
                        std::fprintf(stderr, "[threert_rhi][D3D12 sev=%d id=%d] %s\n", static_cast<int>(sev), static_cast<int>(id), desc);
                        std::fflush(stderr);
                    }
                },
                D3D12_MESSAGE_CALLBACK_FLAG_NONE,
                nullptr,
                &cookie);
        }
    }

    D3D12_COMMAND_QUEUE_DESC qdesc = {};
    qdesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    if (FAILED(ctx->d3d_device->CreateCommandQueue(&qdesc, IID_PPV_ARGS(&ctx->graphics_queue)))) return 0u;

    qdesc.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
    if (FAILED(ctx->d3d_device->CreateCommandQueue(&qdesc, IID_PPV_ARGS(&ctx->compute_queue)))) return 0u;

    qdesc.Type = D3D12_COMMAND_LIST_TYPE_COPY;
    if (FAILED(ctx->d3d_device->CreateCommandQueue(&qdesc, IID_PPV_ARGS(&ctx->copy_queue)))) return 0u;

    ctx->caps.backend_id = TR_RHI_BACKEND_D3D12;
    ctx->caps.agility_sdk_ver = agility_ver;
    ctx->caps.nvrhi_header_ver = nvrhi::c_HeaderVersion;
    ctx->caps.vendor_dll_flags = tr_rhi_probe_vendor_dlls();
    if (agility_ver != 0u) ctx->caps.vendor_dll_flags |= TR_RHI_DLL_AGILITY_SDK;

    D3D12_FEATURE_DATA_SHADER_MODEL sm = { D3D_SHADER_MODEL_6_8 };
    if (SUCCEEDED(ctx->d3d_device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm)))) {
        ctx->caps.shader_model = static_cast<uint32_t>(sm.HighestShaderModel);
    } else {
        sm.HighestShaderModel = D3D_SHADER_MODEL_6_6;
        if (SUCCEEDED(ctx->d3d_device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm)))) {
            ctx->caps.shader_model = static_cast<uint32_t>(sm.HighestShaderModel);
        }
    }

    D3D12_FEATURE_DATA_D3D12_OPTIONS opt0 = {};
    if (SUCCEEDED(ctx->d3d_device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &opt0, sizeof(opt0)))) {
        ctx->caps.bindless_tier = static_cast<uint32_t>(opt0.ResourceBindingTier);
    }

    D3D12_FEATURE_DATA_D3D12_OPTIONS5 opt5 = {};
    if (SUCCEEDED(ctx->d3d_device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &opt5, sizeof(opt5)))) {
        ctx->caps.raytracing_tier = static_cast<uint32_t>(opt5.RaytracingTier);
    }

    D3D12_FEATURE_DATA_D3D12_OPTIONS6 opt6 = {};
    if (SUCCEEDED(ctx->d3d_device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS6, &opt6, sizeof(opt6)))) {
        ctx->vrs_tier = static_cast<uint32_t>(opt6.VariableShadingRateTier);
        ctx->vrs_tile_size = (opt6.ShadingRateImageTileSize > 0u) ? opt6.ShadingRateImageTileSize : 16u;
    }

    D3D12_FEATURE_DATA_D3D12_OPTIONS7 opt7 = {};
    if (SUCCEEDED(ctx->d3d_device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS7, &opt7, sizeof(opt7)))) {
        ctx->caps.mesh_shader_tier = static_cast<uint32_t>(opt7.MeshShaderTier);
    }

    D3D12_FEATURE_DATA_D3D12_OPTIONS12 opt12 = {};
    if (SUCCEEDED(ctx->d3d_device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, &opt12, sizeof(opt12)))) {
        ctx->caps.enhanced_barriers = opt12.EnhancedBarriersSupported ? 1u : 0u;
    }

    BOOL allow_tearing = FALSE;
    if (SUCCEEDED(ctx->dxgi_factory->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &allow_tearing, sizeof(allow_tearing)))) {
        ctx->caps.tearing_supported = allow_tearing ? 1u : 0u;
    }

    for (UINT oidx = 0; ; ++oidx) {
        threert_rhi::ComPtr<IDXGIOutput> output;
        if (ctx->adapter->EnumOutputs(oidx, &output) == DXGI_ERROR_NOT_FOUND) break;
        threert_rhi::ComPtr<IDXGIOutput6> out6;
        if (SUCCEEDED(output.As(&out6)) && out6) {
            DXGI_OUTPUT_DESC1 od = {};
            if (SUCCEEDED(out6->GetDesc1(&od))) {
                if (od.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020) {
                    ctx->caps.hdr_supported = 1u;
                    ctx->caps.hdr_max_nits = std::max(ctx->caps.hdr_max_nits, od.MaxLuminance);
                }
            }
        }
    }

    threert_rhi::ComPtr<IDCompositionDevice> probe_dcomp;
    if (SUCCEEDED(DCompositionCreateDevice(nullptr, IID_PPV_ARGS(&probe_dcomp))) && probe_dcomp) {
        ctx->caps.dcomp_supported = 1u;
    }

    // Phase 11.1: Initialize Persistent D3D12 PSO Pipeline Library (.dxilpso) before creating any PSOs!
    {
        std::wstring pso_dir = threert_rhi::resolve_pso_cache_dir_w();
        auto cache = std::unique_ptr<threert_rhi::D3D12PsoCacheState, threert_rhi::D3D12PsoCacheDeleter>(
            new threert_rhi::D3D12PsoCacheState());
        if (cache->init(ctx->d3d_device.Get(), ctx->adapter.Get(), pso_dir)) {
            ctx->pso_cache = std::move(cache);
        }
    }

    nvrhi::d3d12::DeviceDesc nvrhi_desc;
    nvrhi_desc.errorCB = &ctx->message_cb;
    nvrhi_desc.pDevice = ctx->d3d_device.Get();
    nvrhi_desc.pGraphicsCommandQueue = ctx->graphics_queue.Get();
    nvrhi_desc.pComputeCommandQueue = ctx->compute_queue.Get();
    nvrhi_desc.pCopyCommandQueue = ctx->copy_queue.Get();
    nvrhi_desc.shaderResourceViewHeapSize = 65536u;
    nvrhi_desc.samplerHeapSize = 1024u;
    nvrhi_desc.enableHeapDirectlyIndexed = (ctx->caps.shader_model >= D3D_SHADER_MODEL_6_6);
    if (ctx->pso_cache && ctx->pso_cache->active) {
        nvrhi_desc.pipelineLibrary.userData        = ctx->pso_cache.get();
        nvrhi_desc.pipelineLibrary.tryLoadGraphics = &threert_rhi::D3D12PsoCacheState::cb_try_load_gfx;
        nvrhi_desc.pipelineLibrary.tryLoadCompute  = &threert_rhi::D3D12PsoCacheState::cb_try_load_cs;
        nvrhi_desc.pipelineLibrary.tryLoadStream   = &threert_rhi::D3D12PsoCacheState::cb_try_load_stream;
        nvrhi_desc.pipelineLibrary.storePipeline   = &threert_rhi::D3D12PsoCacheState::cb_store_pso;
    }

    ctx->raw_device = nvrhi::d3d12::createDevice(nvrhi_desc);
    if (!ctx->raw_device) return 0u;

    ctx->device = ctx->validation_enabled
        ? nvrhi::validation::createValidationLayer(ctx->raw_device)
        : ctx->raw_device;

    if (!threert_rhi::init_smoke_resources(*ctx)) {
        return 0u;
    }

    if (ctx->d3d_device) {
        if (SUCCEEDED(ctx->d3d_device->CreateFence(0ull, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&ctx->frame_fence)))) {
            ctx->frame_fence_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
            ctx->frame_fence_value = 0ull;
        }
    }

    return reinterpret_cast<uint64_t>(ctx.release());
}

#else
// This entry point requests D3D12. Vulkan is selected explicitly by create_vulkan.
uint64_t tr_rhi_create(uint32_t, uint32_t, uint32_t) { return 0u; }
#endif

uint64_t tr_rhi_create_scene(
    uint32_t width,
    uint32_t height,
    uint32_t instance_cap,
    uint32_t enable_validation)
{
    const uint64_t t0 = threert_rhi::now_us();
    uint64_t handle = tr_rhi_create(width, height, enable_validation);
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!threert_rhi::init_scene_state(*ctx, instance_cap > 0u ? instance_cap : 64u)) {
        tr_rhi_destroy(handle);
        return 0u;
    }
    ctx->pso_init_us = static_cast<uint32_t>(std::min<uint64_t>(threert_rhi::now_us() - t0, 0xFFFFFFFFull));
    threert_rhi::flush_pso_cache_internal(*ctx);
    return handle;
}

#ifdef _WIN32
uint32_t tr_rhi_set_pso_cache_dir(const char *dir_utf8) {
    std::lock_guard<std::mutex> lk(threert_rhi::g_pso_cache_dir_mu);
    threert_rhi::g_pso_cache_dir_utf8 = (dir_utf8 && *dir_utf8) ? std::string(dir_utf8) : std::string();
    return 1u;
}

#else
uint32_t tr_rhi_set_pso_cache_dir(const char *) { return 0u; }
#endif

uint32_t tr_rhi_flush_pso_cache(uint64_t handle) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    return threert_rhi::flush_pso_cache_internal(*ctx) ? 1u : 0u;
}

void tr_rhi_destroy(uint64_t handle) {
    if (!handle) return;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    threert_rhi::flush_pso_cache_internal(*ctx);
    if (ctx->vk_rt && ctx->device) ctx->device->waitForIdle();
#ifdef _WIN32
    if (ctx->caps.backend_id != TR_RHI_BACKEND_VULKAN) {
        // Tear down HWND/DComp swapchains & Frame Generation proxies BEFORE unloading upscaler/FG DLLs!
        threert_rhi::detach_surface_internal(*ctx);
    }
#endif
    threert_rhi::shutdown_gpu_flora_system(*ctx);
    threert_rhi::shutdown_terrain_vt_system(*ctx);
    threert_rhi::shutdown_phase6_clouds(*ctx);
    threert_rhi::shutdown_gpu_skin_system(*ctx);
    threert_rhi::shutdown_gpu_vfx_system(*ctx);
    threert_rhi::shutdown_upscaler_system(*ctx);
    threert_rhi::shutdown_bc7_encoder(*ctx);
    threert_rhi::shutdown_sdf_generator(*ctx);
    threert_rhi::shutdown_stream_queue(*ctx);
    threert_rhi::shutdown_phase5_rt(*ctx);
    threert_rhi::shutdown_galaxy_renderer(*ctx);
    threert_rhi::shutdown_phase4_lighting(*ctx);
    if (ctx->caps.backend_id == TR_RHI_BACKEND_VULKAN) {
        threert_rhi::shutdown_vulkan_runtime(*ctx);
        delete ctx;
        return;
    }
    if (ctx->device) {
        ctx->device->waitForIdle();
    }
    threert_rhi::flush_all_deferred_and_pools(*ctx);
#ifdef _WIN32
    if (ctx->frame_fence_event) {
        CloseHandle(ctx->frame_fence_event);
        ctx->frame_fence_event = nullptr;
    }
    ctx->frame_fence.Reset();
#endif
    ctx->scene.reset();
    delete ctx;
}

uint32_t tr_rhi_query_caps(uint64_t handle, TrRhiCaps *caps_out) {
    if (!handle || !caps_out) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    *caps_out = ctx->caps;
    return 1u;
}

uint64_t tr_rhi_adapter_info(uint64_t handle, uint8_t *out, size_t out_len) {
    if (!handle || !out || out_len == 0u) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    size_t n = std::min(ctx->adapter_name.size(), out_len);
    if (n > 0u) {
        std::memcpy(out, ctx->adapter_name.data(), n);
    }
    return static_cast<uint64_t>(n);
}

uint32_t tr_rhi_backend_id(uint64_t handle) {
    if (!handle) return TR_RHI_BACKEND_NONE;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    return ctx->caps.backend_id;
}

uint32_t tr_rhi_has_bc_compression(uint64_t handle) {
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx || !ctx->device) return 0u;
    using F = nvrhi::Format;
    const auto required = nvrhi::FormatSupport::Texture | nvrhi::FormatSupport::ShaderSample;
    for (auto format : {F::BC1_UNORM, F::BC1_UNORM_SRGB, F::BC2_UNORM, F::BC2_UNORM_SRGB,
                        F::BC3_UNORM, F::BC3_UNORM_SRGB, F::BC4_UNORM, F::BC5_UNORM,
                        F::BC6H_UFLOAT, F::BC7_UNORM, F::BC7_UNORM_SRGB}) {
        if ((ctx->device->queryFormatSupport(format) & required) != required) return 0u;
    }
    return 1u;
}

uint32_t tr_rhi_surface_format(uint64_t handle) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
#ifdef _WIN32
    return static_cast<uint32_t>(ctx->swapchain_dxgi_fmt);
#else
    return ctx->swapchain_fbs.empty() ? 0u : static_cast<uint32_t>(ctx->swapchain_nvrhi_fmt);
#endif
}

uint32_t tr_rhi_render_smoke_rgba8(
    uint64_t handle,
    float time_sec,
    uint8_t *rgba_out,
    size_t rgba_len,
    TrRhiSmokeStats *stats_out)
{
    if (!handle || !rgba_out) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    const size_t need = static_cast<size_t>(ctx->width) * ctx->height * 4u;
    if (rgba_len < need) return 0u;

    const uint64_t t0 = threert_rhi::now_us();
    if (!threert_rhi::execute_smoke_frame(*ctx, ctx->offscreen_fb, ctx->offscreen_pipeline, ctx->width, ctx->height, time_sec, true)) {
        return 0u;
    }
    ctx->device->waitForIdle();
    const uint64_t t1 = threert_rhi::now_us();

    size_t row_pitch = 0u;
    nvrhi::TextureSlice slice;
    slice.width = ctx->width;
    slice.height = ctx->height;
    void *mapped = ctx->device->mapStagingTexture(ctx->readback_staging, slice, nvrhi::CpuAccessMode::Read, &row_pitch);
    if (!mapped) return 0u;

    const size_t dst_row = static_cast<size_t>(ctx->width) * 4u;
    const auto *src = static_cast<const uint8_t *>(mapped);
    for (uint32_t y = 0; y < ctx->height; ++y) {
        std::memcpy(rgba_out + static_cast<size_t>(y) * dst_row, src + static_cast<size_t>(y) * row_pitch, dst_row);
    }
    ctx->device->unmapStagingTexture(ctx->readback_staging);
    const uint64_t t2 = threert_rhi::now_us();

    if (stats_out) {
        stats_out->gpu_us = t1 - t0;
        stats_out->readback_us = t2 - t1;
        stats_out->total_us = t2 - t0;
        stats_out->draw_calls = 1u;
        stats_out->compute_dispatches = 1u;
#ifdef _WIN32
        stats_out->swapchain_format = static_cast<uint32_t>(DXGI_FORMAT_R8G8B8A8_UNORM);
#else
        stats_out->swapchain_format = static_cast<uint32_t>(nvrhi::Format::RGBA8_UNORM);
#endif
        stats_out->status = 0u;
    }
    return 1u;
}

#ifdef _WIN32
uint32_t tr_rhi_attach_hwnd(
    uint64_t handle,
    uint64_t hwnd_u64,
    uint32_t width,
    uint32_t height,
    uint32_t hdr_mode,
    uint32_t vsync)
{
    if (!handle || !hwnd_u64 || width == 0u || height == 0u) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (ctx->caps.backend_id == TR_RHI_BACKEND_VULKAN) {
        return threert_rhi::vulkan_attach_hwnd(*ctx, hwnd_u64, width, height, vsync) ? 1u : 0u;
    }
    threert_rhi::detach_surface_internal(*ctx);

    DXGI_FORMAT dxgi_fmt = DXGI_FORMAT_R8G8B8A8_UNORM;
    nvrhi::Format nvrhi_fmt = nvrhi::Format::RGBA8_UNORM;
    DXGI_COLOR_SPACE_TYPE color_space = DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
    threert_rhi::choose_swapchain_format(hdr_mode, dxgi_fmt, nvrhi_fmt, color_space);

    DXGI_SWAP_CHAIN_DESC1 scd = {};
    scd.Width = width;
    scd.Height = height;
    scd.Format = dxgi_fmt;
    scd.SampleDesc.Count = 1u;
    scd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    scd.BufferCount = threert_rhi::kSwapchainBuffers;
    scd.Scaling = DXGI_SCALING_STRETCH;
    scd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    scd.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
    const bool allow_tear = ctx->caps.tearing_supported && (!ctx->scene || ctx->scene->phase17_cfg.allow_tearing != 0u);
    scd.Flags = allow_tear ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0u;

    HWND hwnd = reinterpret_cast<HWND>(static_cast<uintptr_t>(hwnd_u64));
    const uint32_t want_fg = threert_rhi::fg_resolve_desired_backend(*ctx);
    bool created_fg_proxy = false;
    if (want_fg != 0u) {
        created_fg_proxy = threert_rhi::fg_create_hwnd_swapchain(*ctx, hwnd, scd, want_fg);
    }
    if (!created_fg_proxy) {
        threert_rhi::ComPtr<IDXGISwapChain1> sc1;
        HRESULT hr = ctx->dxgi_factory->CreateSwapChainForHwnd(ctx->graphics_queue.Get(), hwnd, &scd, nullptr, nullptr, &sc1);
        if (FAILED(hr) || !sc1 || FAILED(sc1.As(&ctx->swapchain))) {
            return 0u;
        }
        ctx->fg_proxy_kind = TR_RHI_FG_PROXY_RAW;
    }
    ctx->dxgi_factory->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);

    if (hdr_mode != TR_RHI_HDR_OFF) {
        UINT support = 0u;
        if (SUCCEEDED(ctx->swapchain->CheckColorSpaceSupport(color_space, &support)) &&
            (support & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT)) {
            ctx->swapchain->SetColorSpace1(color_space);
        }
    }

    ctx->surface_mode = TR_RHI_SURFACE_HWND;
    ctx->surface_w = width;
    ctx->surface_h = height;
    ctx->surface_hdr_mode = hdr_mode;
    ctx->surface_vsync = vsync;
    ctx->attached_hwnd_u64 = hwnd_u64;
    ctx->dcomp_topmost = false;
    ctx->swapchain_dxgi_fmt = dxgi_fmt;
    ctx->swapchain_nvrhi_fmt = nvrhi_fmt;
    ctx->caps.surface_mode = TR_RHI_SURFACE_HWND;

    if (!threert_rhi::wrap_swapchain_backbuffers(*ctx)) {
        threert_rhi::detach_surface_internal(*ctx);
        return 0u;
    }
    threert_rhi::refresh_display_hdr_caps(*ctx);
    threert_rhi::fg_sync_phase17_stats(*ctx);
    return 1u;
}

static uint32_t attach_dcomp_hwnd_impl(
    uint64_t handle,
    uint64_t hwnd_u64,
    uint32_t width,
    uint32_t height,
    uint32_t hdr_mode,
    BOOL topmost)
{
    if (!handle || !hwnd_u64 || width == 0u || height == 0u) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (ctx->caps.backend_id == TR_RHI_BACKEND_VULKAN) {
        return threert_rhi::vulkan_attach_hwnd(*ctx, hwnd_u64, width, height, 1u) ? 1u : 0u;
    }
    threert_rhi::detach_surface_internal(*ctx);

    DXGI_FORMAT dxgi_fmt = DXGI_FORMAT_R8G8B8A8_UNORM;
    nvrhi::Format nvrhi_fmt = nvrhi::Format::RGBA8_UNORM;
    DXGI_COLOR_SPACE_TYPE color_space = DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
    threert_rhi::choose_swapchain_format(hdr_mode, dxgi_fmt, nvrhi_fmt, color_space);

    DXGI_SWAP_CHAIN_DESC1 scd = {};
    scd.Width = width;
    scd.Height = height;
    scd.Format = dxgi_fmt;
    scd.SampleDesc.Count = 1u;
    scd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    scd.BufferCount = threert_rhi::kSwapchainBuffers;
    scd.Scaling = DXGI_SCALING_STRETCH;
    // Prefer FLIP_DISCARD + triple buffering on DirectComposition so DWM always displays the latest
    // 3D frame in lockstep with WebView2 (zero FIFO queueing lag and zero WAS_STILL_DRAWING drops!).
    scd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    // DComp requires DXGI_ALPHA_MODE_IGNORE for R10G10B10A2_UNORM (HDR10), while RGBA8/FP16 support PREMULTIPLIED.
    scd.AlphaMode = (dxgi_fmt == DXGI_FORMAT_R10G10B10A2_UNORM) ? DXGI_ALPHA_MODE_IGNORE : DXGI_ALPHA_MODE_PREMULTIPLIED;
    scd.Flags = 0u;

    threert_rhi::ComPtr<IDXGISwapChain1> sc1;
    HRESULT hr = ctx->dxgi_factory->CreateSwapChainForComposition(ctx->graphics_queue.Get(), &scd, nullptr, &sc1);
    if (FAILED(hr) || !sc1) {
        scd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL;
        hr = ctx->dxgi_factory->CreateSwapChainForComposition(ctx->graphics_queue.Get(), &scd, nullptr, &sc1);
    }
    if (FAILED(hr) || !sc1 || FAILED(sc1.As(&ctx->swapchain))) {
        return 0u;
    }

    if (hdr_mode != TR_RHI_HDR_OFF) {
        UINT support = 0u;
        if (SUCCEEDED(ctx->swapchain->CheckColorSpaceSupport(color_space, &support)) &&
            (support & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT)) {
            ctx->swapchain->SetColorSpace1(color_space);
        }
    }

    HWND hwnd = reinterpret_cast<HWND>(static_cast<uintptr_t>(hwnd_u64));
    if (FAILED(DCompositionCreateDevice(nullptr, IID_PPV_ARGS(&ctx->dcomp_device))) || !ctx->dcomp_device) {
        threert_rhi::detach_surface_internal(*ctx);
        return 0u;
    }
    if (FAILED(ctx->dcomp_device->CreateTargetForHwnd(hwnd, topmost, &ctx->dcomp_target)) || !ctx->dcomp_target) {
        threert_rhi::detach_surface_internal(*ctx);
        return 0u;
    }
    if (FAILED(ctx->dcomp_device->CreateVisual(&ctx->dcomp_visual)) || !ctx->dcomp_visual) {
        threert_rhi::detach_surface_internal(*ctx);
        return 0u;
    }
    if (FAILED(ctx->dcomp_visual->SetContent(ctx->swapchain.Get())) ||
        FAILED(ctx->dcomp_target->SetRoot(ctx->dcomp_visual.Get())) ||
        FAILED(ctx->dcomp_device->Commit())) {
        threert_rhi::detach_surface_internal(*ctx);
        return 0u;
    }

    ctx->surface_mode = TR_RHI_SURFACE_DCOMP;
    ctx->surface_w = width;
    ctx->surface_h = height;
    ctx->surface_hdr_mode = hdr_mode;
    ctx->surface_vsync = 1u;
    ctx->attached_hwnd_u64 = hwnd_u64;
    ctx->dcomp_topmost = (topmost != FALSE);
    ctx->swapchain_dxgi_fmt = dxgi_fmt;
    ctx->swapchain_nvrhi_fmt = nvrhi_fmt;
    ctx->caps.surface_mode = TR_RHI_SURFACE_DCOMP;

    if (!threert_rhi::wrap_swapchain_backbuffers(*ctx)) {
        threert_rhi::detach_surface_internal(*ctx);
        return 0u;
    }
    threert_rhi::refresh_display_hdr_caps(*ctx);
    return 1u;
}

uint32_t tr_rhi_attach_dcomp_hwnd(
    uint64_t handle,
    uint64_t hwnd_u64,
    uint32_t width,
    uint32_t height,
    uint32_t hdr_mode)
{
    return attach_dcomp_hwnd_impl(handle, hwnd_u64, width, height, hdr_mode, TRUE);
}

uint32_t tr_rhi_attach_dcomp_underlay_hwnd(
    uint64_t handle,
    uint64_t hwnd_u64,
    uint32_t width,
    uint32_t height,
    uint32_t hdr_mode)
{
    return attach_dcomp_hwnd_impl(handle, hwnd_u64, width, height, hdr_mode, FALSE);
}

#else
uint32_t tr_rhi_attach_hwnd(uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t) { return 0u; }
uint32_t tr_rhi_attach_dcomp_hwnd(uint64_t, uint64_t, uint32_t, uint32_t, uint32_t) { return 0u; }
uint32_t tr_rhi_attach_dcomp_underlay_hwnd(uint64_t, uint64_t, uint32_t, uint32_t, uint32_t) { return 0u; }
#endif

uint32_t tr_rhi_resize_surface(uint64_t handle, uint32_t width, uint32_t height, uint32_t vsync) {
    if (!handle || width == 0u || height == 0u) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (ctx->caps.backend_id == TR_RHI_BACKEND_VULKAN) {
        return threert_rhi::vulkan_resize_surface(*ctx, width, height, vsync) ? 1u : 0u;
    }
#ifdef _WIN32
    if (!ctx->swapchain) return 0u;

    threert_rhi::fg_before_swapchain_resize(*ctx);
    threert_rhi::release_surface_resources(*ctx);

    const bool allow_tear = ctx->caps.tearing_supported && (!ctx->scene || ctx->scene->phase17_cfg.allow_tearing != 0u);
    UINT flags = (ctx->surface_mode == TR_RHI_SURFACE_HWND && allow_tear)
        ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING
        : 0u;
    HRESULT hr = ctx->swapchain->ResizeBuffers(threert_rhi::kSwapchainBuffers, width, height, ctx->swapchain_dxgi_fmt, flags);
    if (FAILED(hr)) return 0u;

    ctx->surface_w = width;
    ctx->surface_h = height;
    ctx->surface_vsync = vsync;
    if (!threert_rhi::wrap_swapchain_backbuffers(*ctx)) return 0u;
    threert_rhi::fg_after_swapchain_resize(*ctx);
    if (ctx->dcomp_device) {
        ctx->dcomp_device->Commit();
    }
    return 1u;
#else
    return 0u;
#endif
}

uint32_t tr_rhi_set_surface_mode(uint64_t handle, uint32_t surface_mode, uint32_t vsync) {
#ifndef _WIN32
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx || ctx->swapchain_fbs.empty() || surface_mode != ctx->surface_mode) return 0u;
    return ctx->surface_vsync == vsync || threert_rhi::vulkan_resize_surface(*ctx, ctx->surface_w, ctx->surface_h, vsync);
#else
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (ctx->caps.backend_id == TR_RHI_BACKEND_VULKAN) {
        ctx->surface_vsync = vsync;
        return 1u;
    }
    if (!ctx->attached_hwnd_u64 || ctx->surface_w == 0u || ctx->surface_h == 0u) {
        return 0u;
    }
    const uint32_t want_mode = (surface_mode == TR_RHI_SURFACE_HWND) ? TR_RHI_SURFACE_HWND : TR_RHI_SURFACE_DCOMP;
    const uint32_t want_fg = (want_mode == TR_RHI_SURFACE_HWND) ? threert_rhi::fg_resolve_desired_backend(*ctx) : 0u;
    if (ctx->surface_mode == want_mode && ctx->fg_proxy_kind == want_fg) {
        ctx->surface_vsync = vsync;
        threert_rhi::fg_sync_phase17_stats(*ctx);
        return 1u;
    }
    const uint64_t hwnd_u64 = ctx->attached_hwnd_u64;
    const uint32_t w        = ctx->surface_w;
    const uint32_t h        = ctx->surface_h;
    const uint32_t hdr      = ctx->surface_hdr_mode;
    const BOOL topmost      = ctx->dcomp_topmost ? TRUE : FALSE;

    if (want_mode == TR_RHI_SURFACE_HWND) {
        return tr_rhi_attach_hwnd(handle, hwnd_u64, w, h, hdr, vsync);
    }
    const uint32_t ok = attach_dcomp_hwnd_impl(handle, hwnd_u64, w, h, hdr, topmost);
    if (ok) {
        threert_rhi::fg_sync_phase17_stats(*ctx);
    }
    return ok;
#endif
}

void tr_rhi_detach_surface(uint64_t handle) {
    if (!handle) return;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (ctx->caps.backend_id == TR_RHI_BACKEND_VULKAN) {
        threert_rhi::vulkan_detach_surface(*ctx);
        return;
    }
#ifdef _WIN32
    threert_rhi::detach_surface_internal(*ctx);
#endif
}

uint32_t tr_rhi_query_display_hdr(
    uint64_t handle,
    uint32_t *supported_out,
    float *max_nits_out,
    float *min_nits_out)
{
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    threert_rhi::refresh_display_hdr_caps(*ctx);
    if (supported_out) *supported_out = ctx->caps.hdr_supported;
    if (max_nits_out)  *max_nits_out  = ctx->caps.hdr_max_nits;
    if (min_nits_out)  *min_nits_out  = ctx->hdr_output_min_nits;
    return 1u;
}

#ifdef _WIN32
uint32_t tr_rhi_set_surface_hdr_mode(uint64_t handle, uint32_t hdr_mode, uint32_t force_enable) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (ctx->caps.backend_id == TR_RHI_BACKEND_VULKAN) {
        ctx->surface_hdr_mode = TR_RHI_HDR_OFF;
        return 1u;
    }
    threert_rhi::refresh_display_hdr_caps(*ctx);
    uint32_t target = (hdr_mode <= TR_RHI_HDR_SCRGB) ? hdr_mode : TR_RHI_HDR_OFF;
    if (target != TR_RHI_HDR_OFF && !force_enable && !ctx->caps.hdr_supported) {
        target = TR_RHI_HDR_OFF;
    }
    if (!ctx->swapchain || ctx->surface_mode == TR_RHI_SURFACE_NONE) {
        ctx->surface_hdr_mode = target;
        return 1u;
    }
    if (target == ctx->surface_hdr_mode) {
        return 1u;
    }

    auto try_switch = [&](uint32_t want_mode) -> bool {
        if (ctx->surface_mode == TR_RHI_SURFACE_HWND && ctx->attached_hwnd_u64) {
            return tr_rhi_attach_hwnd(handle, ctx->attached_hwnd_u64, ctx->surface_w, ctx->surface_h, want_mode, ctx->surface_vsync) != 0u;
        }
        DXGI_FORMAT dxgi_fmt = DXGI_FORMAT_R8G8B8A8_UNORM;
        nvrhi::Format nvrhi_fmt = nvrhi::Format::RGBA8_UNORM;
        DXGI_COLOR_SPACE_TYPE color_space = DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
        threert_rhi::choose_swapchain_format(want_mode, dxgi_fmt, nvrhi_fmt, color_space);

        threert_rhi::release_surface_resources(*ctx);
        ctx->swapchain.Reset();

        DXGI_SWAP_CHAIN_DESC1 scd = {};
        scd.Width = std::max(ctx->surface_w, 1u);
        scd.Height = std::max(ctx->surface_h, 1u);
        scd.Format = dxgi_fmt;
        scd.SampleDesc.Count = 1u;
        scd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        scd.BufferCount = threert_rhi::kSwapchainBuffers;
        scd.Scaling = DXGI_SCALING_STRETCH;
        scd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;

        threert_rhi::ComPtr<IDXGISwapChain1> sc1;
        HRESULT hr = E_FAIL;
        if (ctx->surface_mode == TR_RHI_SURFACE_DCOMP && ctx->dcomp_visual && ctx->dcomp_device) {
            // DComp requires DXGI_ALPHA_MODE_IGNORE for 10-bit HDR10 swapchains (R10G10B10A2_UNORM).
            scd.AlphaMode = (dxgi_fmt == DXGI_FORMAT_R10G10B10A2_UNORM) ? DXGI_ALPHA_MODE_IGNORE : DXGI_ALPHA_MODE_PREMULTIPLIED;
            scd.Flags = 0u;
            hr = ctx->dxgi_factory->CreateSwapChainForComposition(ctx->graphics_queue.Get(), &scd, nullptr, &sc1);
            if (FAILED(hr) || !sc1) {
                scd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL;
                hr = ctx->dxgi_factory->CreateSwapChainForComposition(ctx->graphics_queue.Get(), &scd, nullptr, &sc1);
            }
        } else if (ctx->surface_mode == TR_RHI_SURFACE_HWND && ctx->attached_hwnd_u64) {
            scd.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
            scd.Flags = ctx->caps.tearing_supported ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0u;
            HWND hwnd = reinterpret_cast<HWND>(static_cast<uintptr_t>(ctx->attached_hwnd_u64));
            hr = ctx->dxgi_factory->CreateSwapChainForHwnd(ctx->graphics_queue.Get(), hwnd, &scd, nullptr, nullptr, &sc1);
        }
        if (FAILED(hr) || !sc1 || FAILED(sc1.As(&ctx->swapchain))) {
            return false;
        }
        if (want_mode != TR_RHI_HDR_OFF) {
            UINT support = 0u;
            if (SUCCEEDED(ctx->swapchain->CheckColorSpaceSupport(color_space, &support)) &&
                (support & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT)) {
                ctx->swapchain->SetColorSpace1(color_space);
            }
        }
        if (ctx->surface_mode == TR_RHI_SURFACE_DCOMP && ctx->dcomp_visual && ctx->dcomp_device) {
            if (FAILED(ctx->dcomp_visual->SetContent(ctx->swapchain.Get())) ||
                FAILED(ctx->dcomp_device->Commit())) {
                return false;
            }
        }
        ctx->surface_hdr_mode = want_mode;
        ctx->swapchain_dxgi_fmt = dxgi_fmt;
        ctx->swapchain_nvrhi_fmt = nvrhi_fmt;
        return threert_rhi::wrap_swapchain_backbuffers(*ctx);
    };

    if (!try_switch(target)) {
        if (target != TR_RHI_HDR_OFF) {
            try_switch(TR_RHI_HDR_OFF);
        }
        return 0u;
    }
    if (ctx->scene) {
        ctx->scene->temporal_cfg.hdr_mode = ctx->surface_hdr_mode;
        ctx->scene->phase6_stats.hdr_active_mode = ctx->surface_hdr_mode;
    }
    return 1u;
}

#else
uint32_t tr_rhi_set_surface_hdr_mode(uint64_t handle, uint32_t hdr_mode, uint32_t) {
    return handle && hdr_mode == TR_RHI_HDR_OFF;
}
#endif

uint32_t tr_rhi_present_smoke(uint64_t handle, float time_sec, TrRhiSmokeStats *stats_out) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (ctx->caps.backend_id == TR_RHI_BACKEND_VULKAN) {
        if (ctx->swapchain_fbs.empty() || !ctx->surface_pipeline) return 0u;
        const uint64_t t0 = threert_rhi::now_us();
        uint32_t idx = 0u;
        if (!threert_rhi::vulkan_acquire_backbuffer(*ctx, idx)) return 0u;
        if (!threert_rhi::execute_smoke_frame(*ctx, ctx->swapchain_fbs[idx], ctx->surface_pipeline, ctx->surface_w, ctx->surface_h, time_sec, false)) {
            return 0u;
        }
        if (!threert_rhi::vulkan_present_backbuffer(*ctx, idx)) return 0u;
        const uint64_t t1 = threert_rhi::now_us();
        if (stats_out) {
            stats_out->gpu_us = t1 - t0;
            stats_out->readback_us = 0u;
            stats_out->total_us = t1 - t0;
            stats_out->draw_calls = 1u;
            stats_out->compute_dispatches = 1u;
            stats_out->swapchain_format = static_cast<uint32_t>(ctx->swapchain_nvrhi_fmt);
            stats_out->status = 0u;
        }
        return 1u;
    }
#ifdef _WIN32
    if (!ctx->swapchain || ctx->swapchain_fbs.empty() || !ctx->surface_pipeline) return 0u;

    const uint64_t t0 = threert_rhi::now_us();
    const uint32_t idx = ctx->swapchain->GetCurrentBackBufferIndex();
    if (idx >= ctx->swapchain_fbs.size()) return 0u;

    if (!threert_rhi::execute_smoke_frame(*ctx, ctx->swapchain_fbs[idx], ctx->surface_pipeline, ctx->surface_w, ctx->surface_h, time_sec, false)) {
        return 0u;
    }

    UINT sync_interval = (ctx->surface_mode == TR_RHI_SURFACE_DCOMP) ? 0u : (ctx->surface_vsync ? 1u : 0u);
    UINT present_flags = (ctx->surface_mode == TR_RHI_SURFACE_HWND && sync_interval == 0u && ctx->caps.tearing_supported)
        ? DXGI_PRESENT_ALLOW_TEARING
        : 0u;
    HRESULT hr = ctx->swapchain->Present(sync_interval, present_flags);
    if (FAILED(hr)) return 0u;

    if (ctx->dcomp_device) {
        ctx->dcomp_device->Commit();
    }
    const uint64_t t1 = threert_rhi::now_us();

    if (stats_out) {
        stats_out->gpu_us = t1 - t0;
        stats_out->readback_us = 0u;
        stats_out->total_us = t1 - t0;
        stats_out->draw_calls = 1u;
        stats_out->compute_dispatches = 1u;
        stats_out->swapchain_format = static_cast<uint32_t>(ctx->swapchain_dxgi_fmt);
        stats_out->status = 0u;
    }
    return 1u;
#else
    return 0u;
#endif
}

#ifdef _WIN32
uint64_t tr_rhi_create_test_hwnd(uint32_t width, uint32_t height, uint32_t layered_dcomp) {
    static std::once_flag reg_once;
    static const wchar_t *kClassName = L"ThreeRtRhiPhase0TestWindow";
    HINSTANCE hinst = GetModuleHandleW(nullptr);
    std::call_once(reg_once, [hinst]() {
        WNDCLASSEXW wc = {};
        wc.cbSize = sizeof(wc);
        wc.lpfnWndProc = threert_rhi::test_wnd_proc;
        wc.hInstance = hinst;
        wc.lpszClassName = kClassName;
        RegisterClassExW(&wc);
    });

    DWORD ex_style = layered_dcomp ? WS_EX_NOREDIRECTIONBITMAP : 0u;
    HWND hwnd = CreateWindowExW(
        ex_style,
        kClassName,
        L"ThreeRT RHI Surface",
        WS_POPUP,
        0, 0,
        static_cast<int>(width),
        static_cast<int>(height),
        nullptr, nullptr, hinst, nullptr);
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(hwnd));
}

void tr_rhi_destroy_test_hwnd(uint64_t hwnd_u64) {
    if (!hwnd_u64) return;
    HWND hwnd = reinterpret_cast<HWND>(static_cast<uintptr_t>(hwnd_u64));
    if (IsWindow(hwnd)) {
        DestroyWindow(hwnd);
    }
}

#else
uint64_t tr_rhi_create_test_hwnd(uint32_t, uint32_t, uint32_t) { return 0u; }
void tr_rhi_destroy_test_hwnd(uint64_t) {}
#endif

uint32_t tr_rhi_build_meshlets_probe(
    const float *positions_xyz,
    size_t float_count,
    const uint32_t *indices,
    size_t index_count,
    TrRhiMeshletStats *stats_out)
{
    if (!positions_xyz || !indices || float_count < 9u || (float_count % 3u) != 0u || index_count < 3u || (index_count % 3u) != 0u) {
        return 0u;
    }

    const size_t vertex_count = float_count / 3u;
    for (size_t i = 0; i < index_count; ++i) {
        if (indices[i] >= vertex_count) return 0u;
    }
    const size_t max_vertices = 64u;
    const size_t max_triangles = 124u;
    const float cone_weight = 0.25f;

    const size_t max_meshlets = meshopt_buildMeshletsBound(index_count, max_vertices, max_triangles);
    std::vector<meshopt_Meshlet> meshlets(max_meshlets);
    std::vector<unsigned int> meshlet_vertices(index_count);
    std::vector<unsigned char> meshlet_triangles(index_count);

    const size_t meshlet_count = meshopt_buildMeshlets(
        meshlets.data(),
        meshlet_vertices.data(),
        meshlet_triangles.data(),
        indices,
        index_count,
        positions_xyz,
        vertex_count,
        sizeof(float) * 3u,
        max_vertices,
        max_triangles,
        cone_weight);

    uint32_t total_v = 0u;
    uint32_t total_t = 0u;
    for (size_t i = 0; i < meshlet_count; ++i) {
        const meshopt_Meshlet &m = meshlets[i];
        total_v += m.vertex_count;
        total_t += m.triangle_count;
        volatile meshopt_Bounds b = meshopt_computeMeshletBounds(
            &meshlet_vertices[m.vertex_offset],
            &meshlet_triangles[m.triangle_offset],
            m.triangle_count,
            positions_xyz,
            vertex_count,
            sizeof(float) * 3u);
        (void)b.radius;
    }

    if (stats_out) {
        stats_out->meshlet_count = static_cast<uint32_t>(meshlet_count);
        stats_out->total_vertices = total_v;
        stats_out->total_triangles = total_t;
        stats_out->status = 0u;
    }
    return meshlet_count > 0u ? 1u : 0u;
}

#ifdef _WIN32
uint32_t tr_rhi_probe_thread_window(TrRhiWindowProbe *out) {
    if (!out) return 0u;
    threert_rhi::EnumThreadCtx c;
    EnumThreadWindows(GetCurrentThreadId(), threert_rhi::enum_thread_wnd_cb, reinterpret_cast<LPARAM>(&c));
    if (!c.found) {
        out->hwnd = 0u;
        out->style = 0u;
        out->ex_style = 0u;
        return 0u;
    }
    out->hwnd = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(c.found));
    out->style = static_cast<uint32_t>(GetWindowLongPtrW(c.found, GWL_STYLE));
    out->ex_style = static_cast<uint32_t>(GetWindowLongPtrW(c.found, GWL_EXSTYLE));
    return 1u;
}

uint32_t tr_rhi_probe_hwnd_dcomp(uint64_t hwnd_u64) {
    if (!hwnd_u64) return 0u;
    HWND hwnd = reinterpret_cast<HWND>(static_cast<uintptr_t>(hwnd_u64));
    threert_rhi::ComPtr<IDCompositionDevice> dev;
    if (FAILED(DCompositionCreateDevice(nullptr, IID_PPV_ARGS(&dev))) || !dev) return 0u;
    uint32_t bits = 0u;
    {
        threert_rhi::ComPtr<IDCompositionTarget> t_bot;
        if (SUCCEEDED(dev->CreateTargetForHwnd(hwnd, FALSE, &t_bot)) && t_bot) bits |= 1u;
    }
    {
        threert_rhi::ComPtr<IDCompositionTarget> t_top;
        if (SUCCEEDED(dev->CreateTargetForHwnd(hwnd, TRUE, &t_top)) && t_top) bits |= 2u;
    }
    return bits;
}

#else
uint32_t tr_rhi_probe_thread_window(TrRhiWindowProbe *out) {
    if (out) *out = {};
    return 0u;
}
uint32_t tr_rhi_probe_hwnd_dcomp(uint64_t) { return 0u; }
#endif

} // extern "C"
