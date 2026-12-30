// Three-Rattle Native RHI — Phase 5 Async Texture Streaming Engine (`IStreamQueue`)
// Implements:
//   1. Microsoft DirectStorage 1.4.0 backend (`dstorage.dll` + `dstoragecore.dll` dynamically loaded
//      via LoadLibraryExW — ZERO hard PE imports!) with:
//        - Zero-copy Disk File -> GPU VRAM streaming (`DSTORAGE_REQUEST_SOURCE_FILE`) for BPK1 & Workshop .MEG
//        - Memory + GPU Compute GDeflate decompression (`DSTORAGE_COMPRESSION_FORMAT_GDEFLATE`) -> VRAM
//        - Non-blocking per-frame fence polling + instant SM 6.6 Bindless Texture Heap descriptor swap
//   2. Automatic Vulkan-clean `CpuAsyncStreamQueue` fallback when DirectStorage DLLs are absent.
#include "rhi_internal.h"

#ifdef _WIN32
#pragma warning(push, 3)
#include <dstorage.h>
#pragma warning(pop)

#include <algorithm>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace threert_rhi {

namespace {

using PFN_DStorageSetConfiguration1      = HRESULT(WINAPI *)(DSTORAGE_CONFIGURATION1 const *);
using PFN_DStorageGetFactory             = HRESULT(WINAPI *)(REFIID, void **);
using PFN_DStorageCreateCompressionCodec = HRESULT(WINAPI *)(DSTORAGE_COMPRESSION_FORMAT, UINT32, REFIID, void **);

struct DxFormatInfo {
    DXGI_FORMAT   dxgi_fmt;
    nvrhi::Format nvrhi_fmt;
    uint32_t      block_dim;
    uint32_t      block_bytes;
    bool          valid;
};

DxFormatInfo dx_format_info(uint32_t format_id) {
    switch (format_id) {
        case TR_RHI_FMT_RGBA8_UNORM:  return { DXGI_FORMAT_R8G8B8A8_UNORM,      nvrhi::Format::RGBA8_UNORM,    1u, 4u,  true };
        case TR_RHI_FMT_SRGBA8_UNORM: return { DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, nvrhi::Format::SRGBA8_UNORM,   1u, 4u,  true };
        case TR_RHI_FMT_BC1_UNORM:    return { DXGI_FORMAT_BC1_UNORM,           nvrhi::Format::BC1_UNORM,      4u, 8u,  true };
        case TR_RHI_FMT_BC1_SRGB:     return { DXGI_FORMAT_BC1_UNORM_SRGB,      nvrhi::Format::BC1_UNORM_SRGB, 4u, 8u,  true };
        case TR_RHI_FMT_BC2_UNORM:    return { DXGI_FORMAT_BC2_UNORM,           nvrhi::Format::BC2_UNORM,      4u, 16u, true };
        case TR_RHI_FMT_BC2_SRGB:     return { DXGI_FORMAT_BC2_UNORM_SRGB,      nvrhi::Format::BC2_UNORM_SRGB, 4u, 16u, true };
        case TR_RHI_FMT_BC3_UNORM:    return { DXGI_FORMAT_BC3_UNORM,           nvrhi::Format::BC3_UNORM,      4u, 16u, true };
        case TR_RHI_FMT_BC3_SRGB:     return { DXGI_FORMAT_BC3_UNORM_SRGB,      nvrhi::Format::BC3_UNORM_SRGB, 4u, 16u, true };
        case TR_RHI_FMT_BC4_UNORM:    return { DXGI_FORMAT_BC4_UNORM,           nvrhi::Format::BC4_UNORM,      4u, 8u,  true };
        case TR_RHI_FMT_BC5_UNORM:    return { DXGI_FORMAT_BC5_UNORM,           nvrhi::Format::BC5_UNORM,      4u, 16u, true };
        case TR_RHI_FMT_BC6H_UF16:    return { DXGI_FORMAT_BC6H_UF16,           nvrhi::Format::BC6H_UFLOAT,    4u, 16u, true };
        case TR_RHI_FMT_BC7_UNORM:    return { DXGI_FORMAT_BC7_UNORM,           nvrhi::Format::BC7_UNORM,      4u, 16u, true };
        case TR_RHI_FMT_BC7_SRGB:     return { DXGI_FORMAT_BC7_UNORM_SRGB,      nvrhi::Format::BC7_UNORM_SRGB, 4u, 16u, true };
        case TR_RHI_FMT_RGBA16_FLOAT: return { DXGI_FORMAT_R16G16B16A16_FLOAT,  nvrhi::Format::RGBA16_FLOAT,   1u, 8u,  true };
        default:                      return { DXGI_FORMAT_UNKNOWN,             nvrhi::Format::UNKNOWN,        1u, 0u,  false };
    }
}

uint32_t clamp_mip_count(uint32_t w, uint32_t h, uint32_t req) {
    uint32_t max_m = 1u;
    uint32_t d = std::max(w, h);
    while (d > 1u) { d >>= 1u; ++max_m; }
    return std::clamp(req == 0u ? 1u : req, 1u, max_m);
}

uint64_t calc_texture_payload_bytes(const DxFormatInfo &fi, uint32_t w, uint32_t h, uint32_t mips) {
    uint64_t total = 0u;
    for (uint32_t m = 0u; m < mips; ++m) {
        uint32_t mw = std::max(1u, w >> m);
        uint32_t mh = std::max(1u, h >> m);
        uint64_t rb = (fi.block_dim == 4u)
            ? static_cast<uint64_t>(std::max(1u, (mw + 3u) / 4u)) * fi.block_bytes
            : static_cast<uint64_t>(mw) * fi.block_bytes;
        uint64_t rows = (fi.block_dim == 4u)
            ? static_cast<uint64_t>(std::max(1u, (mh + 3u) / 4u))
            : static_cast<uint64_t>(mh);
        total += rb * rows;
    }
    return total;
}

std::wstring utf8_to_wide(const uint8_t *s, size_t len) {
    if (!s || len == 0u) return {};
    int needed = MultiByteToWideChar(CP_UTF8, 0, reinterpret_cast<const char *>(s), static_cast<int>(len), nullptr, 0);
    if (needed <= 0) return {};
    std::wstring out(static_cast<size_t>(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, reinterpret_cast<const char *>(s), static_cast<int>(len), out.data(), needed);
    return out;
}

bool file_exists_local(const std::wstring &p) {
    DWORD a = GetFileAttributesW(p.c_str());
    return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
}

std::wstring find_dstorage_dir() {
    wchar_t buf[MAX_PATH] = {};
    DWORD len = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    if (len > 0u && len < MAX_PATH) {
        std::wstring s(buf, len);
        size_t slash = s.find_last_of(L"\\/");
        std::wstring exe_dir = (slash != std::wstring::npos) ? s.substr(0, slash) : std::wstring();
        if (!exe_dir.empty()) {
            std::wstring p1 = exe_dir + L"\\dstorage";
            if (file_exists_local(p1 + L"\\dstorage.dll")) return p1;
            if (file_exists_local(exe_dir + L"\\dstorage.dll")) return exe_dir;
        }
    }
#ifdef THREERT_VENDOR_SDK_ROOT
    std::wstring dev_dir = std::wstring(THREERT_VENDOR_SDK_ROOT) + L"\\dstorage\\bin\\x64";
    if (file_exists_local(dev_dir + L"\\dstorage.dll")) return dev_dir;
#endif
    return {};
}

bool read_file_slice_win32(const std::wstring &wpath, uint64_t offset, uint8_t *dst, uint32_t bytes) {
    HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER li;
    li.QuadPart = static_cast<LONGLONG>(offset);
    bool ok = false;
    if (SetFilePointerEx(h, li, nullptr, FILE_BEGIN)) {
        DWORD got = 0u;
        if (ReadFile(h, dst, bytes, &got, nullptr) && got == bytes) {
            ok = true;
        }
    }
    CloseHandle(h);
    return ok;
}

struct PendingStreamItem {
    uint32_t                 bindless_slot = 0u;
    uint32_t                 slot_generation = 0u;
    uint32_t                 format_id = 0u;
    uint32_t                 width = 0u;
    uint32_t                 height = 0u;
    uint32_t                 mip_count = 1u;
    uint64_t                 vram_bytes = 0u;
    uint64_t                 file_fence_value = 0u;
    uint64_t                 mem_fence_value = 0u;
    bool                     cpu_ready = false;
    bool                     needs_srv_transition = false;
    bool                     cancelled = false;
    ComPtr<ID3D12Resource>   d3d_tex;
    PlacedTexAlloc           placed_alloc;
    nvrhi::TextureHandle     nvrhi_tex;
    std::vector<uint8_t>     owned_src; // Keeps memory source alive until DirectStorage GPU fence completes
};

} // namespace

struct StreamQueueState {
    bool dstorage_active = false;
    bool gpu_decompression = false;

    HMODULE h_dstorage_core = nullptr;
    HMODULE h_dstorage = nullptr;
    PFN_DStorageSetConfiguration1      pfn_set_cfg1 = nullptr;
    PFN_DStorageGetFactory             pfn_get_factory = nullptr;
    PFN_DStorageCreateCompressionCodec pfn_create_codec = nullptr;

    ComPtr<IDStorageFactory>          factory;
    ComPtr<IDStorageQueue>            file_queue;
    ComPtr<IDStorageQueue>            mem_queue;
    ComPtr<IDStorageCompressionCodec> gdeflate_codec;
    std::mutex                        codec_mtx;

    ComPtr<ID3D12Fence> file_fence;
    ComPtr<ID3D12Fence> mem_fence;
    uint64_t            file_fence_val = 0u;
    uint64_t            mem_fence_val  = 0u;
    uint32_t            file_pending_enqueues = 0u;
    uint32_t            mem_pending_enqueues  = 0u;
    HANDLE              wait_event = nullptr;

    std::unordered_map<std::wstring, ComPtr<IDStorageFile>> open_files;
    std::deque<PendingStreamItem> pending;
};

void StreamQueueDeleter::operator()(StreamQueueState *p) const {
    if (!p) return;
    p->pending.clear();
    p->open_files.clear();
    p->gdeflate_codec.Reset();
    p->file_queue.Reset();
    p->mem_queue.Reset();
    p->factory.Reset();
    p->file_fence.Reset();
    p->mem_fence.Reset();
    if (p->wait_event) {
        CloseHandle(p->wait_event);
        p->wait_event = nullptr;
    }
    // Keep DirectStorage DLLs loaded until process exit so background I/O threads never race FreeLibrary.
    delete p;
}

namespace {

D3D12_RESOURCE_DESC make_tex2d_desc(DXGI_FORMAT fmt, uint32_t width, uint32_t height, uint32_t mips) {
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    rd.Width = width;
    rd.Height = height;
    rd.DepthOrArraySize = 1u;
    rd.MipLevels = static_cast<UINT16>(mips);
    rd.Format = fmt;
    rd.SampleDesc.Count = 1u;
    rd.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    rd.Flags = D3D12_RESOURCE_FLAG_NONE;
    return rd;
}

ComPtr<ID3D12Resource> create_d3d12_stream_texture(
    RhiContext &ctx,
    DXGI_FORMAT fmt,
    uint32_t width,
    uint32_t height,
    uint32_t mips,
    PlacedTexAlloc &out_alloc)
{
    out_alloc.reset();
    if (!ctx.d3d_device || !ctx.scene) return nullptr;
    ScopedHitch _h(&ctx.scene->hitch, kHitchTexCreate);
    D3D12_RESOURCE_DESC rd = make_tex2d_desc(fmt, width, height, mips);
    return ctx.scene->placed_tex_pool.create_texture(
        ctx.d3d_device.Get(), rd, D3D12_RESOURCE_STATE_COMMON, out_alloc);
}

constexpr uint64_t kMaxDStorageTexStagingBytes = 60ull * 1024ull * 1024ull;

// Packs tightly-packed mip subresources [first_sub .. first_sub + sub_count - 1] into the exact
// D3D12 GetCopyableFootprints layout required by DirectStorage MULTIPLE_SUBRESOURCES.
// Top mips whose row size already matches RowPitch copy with a single contiguous memcpy; only small
// tail mips (<=32px) copy row-by-row with zero-filled alignment padding (which GDeflate compresses to ~0B).
bool pack_mips_to_d3d12_footprints(
    ID3D12Device *dev,
    DXGI_FORMAT fmt,
    uint32_t width,
    uint32_t height,
    uint32_t total_mips,
    uint32_t first_sub,
    uint32_t sub_count,
    const uint8_t *src,
    size_t src_len,
    std::vector<uint8_t> &out_buf,
    uint64_t &out_total_bytes)
{
    if (!dev || !src || sub_count == 0u || first_sub + sub_count > total_mips || sub_count > 32u) return false;
    D3D12_RESOURCE_DESC rd = make_tex2d_desc(fmt, width, height, total_mips);
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT layouts[32] = {};
    UINT num_rows[32] = {};
    UINT64 row_sizes[32] = {};
    UINT64 total_bytes = 0u;
    dev->GetCopyableFootprints(&rd, first_sub, sub_count, 0u, layouts, num_rows, row_sizes, &total_bytes);
    if (total_bytes == 0u || total_bytes > kMaxDStorageTexStagingBytes) return false;

    out_buf.assign(static_cast<size_t>(total_bytes), 0u);
    size_t src_off = 0u;
    for (uint32_t i = 0u; i < sub_count; ++i) {
        const size_t src_rb = static_cast<size_t>(row_sizes[i]);
        const uint32_t rows = num_rows[i];
        const size_t dst_pitch = static_cast<size_t>(layouts[i].Footprint.RowPitch);
        const size_t dst_off = static_cast<size_t>(layouts[i].Offset);
        if (rows == 0u || src_rb == 0u) return false;
        const size_t mip_src_bytes = src_rb * rows;
        if (src_off + mip_src_bytes > src_len) return false;
        if (dst_off + dst_pitch * (rows - 1u) + src_rb > total_bytes) return false;

        if (dst_pitch == src_rb) {
            std::memcpy(out_buf.data() + dst_off, src + src_off, mip_src_bytes);
        } else {
            for (uint32_t r = 0u; r < rows; ++r) {
                std::memcpy(out_buf.data() + dst_off + r * dst_pitch, src + src_off + r * src_rb, src_rb);
            }
        }
        src_off += mip_src_bytes;
    }
    out_total_bytes = total_bytes;
    return true;
}

uint64_t query_d3d12_texture_footprint_bytes(
    ID3D12Device *dev,
    DXGI_FORMAT fmt,
    uint32_t width,
    uint32_t height,
    uint32_t mips)
{
    if (!dev || mips == 0u || mips > 32u) return 0u;
    D3D12_RESOURCE_DESC rd = make_tex2d_desc(fmt, width, height, mips);
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT layouts[32] = {};
    UINT num_rows[32] = {};
    UINT64 row_sizes[32] = {};
    UINT64 total_bytes = 0u;
    dev->GetCopyableFootprints(&rd, 0u, mips, 0u, layouts, num_rows, row_sizes, &total_bytes);
    return total_bytes;
}

IDStorageFile *open_dstorage_file_cached(StreamQueueState &sq, const std::wstring &wpath) {
    if (!sq.factory || wpath.empty()) return nullptr;
    auto it = sq.open_files.find(wpath);
    if (it != sq.open_files.end()) return it->second.Get();
    if (sq.pending.empty() && sq.open_files.size() >= 256u) {
        sq.open_files.clear();
    }
    ComPtr<IDStorageFile> nf;
    if (SUCCEEDED(sq.factory->OpenFile(wpath.c_str(), IID_PPV_ARGS(&nf))) && nf) {
        IDStorageFile *raw = nf.Get();
        sq.open_files.emplace(wpath, std::move(nf));
        return raw;
    }
    return nullptr;
}

uint64_t signal_file_queue(RhiContext &ctx, uint32_t req_count = 1u) {
    auto &sc = *ctx.scene;
    auto &sq = *sc.stream_q;
    const uint64_t fv = ++sq.file_fence_val;
    sq.file_queue->EnqueueSignal(sq.file_fence.Get(), fv);
    sq.file_pending_enqueues += req_count + 1u;
    if (!sc.upload_batch_active || sq.file_pending_enqueues >= 512u) {
        sq.file_queue->Submit();
        sq.file_pending_enqueues = 0u;
    }
    return fv;
}

uint64_t signal_mem_queue(RhiContext &ctx, uint32_t req_count = 1u) {
    auto &sc = *ctx.scene;
    auto &sq = *sc.stream_q;
    const uint64_t fv = ++sq.mem_fence_val;
    sq.mem_queue->EnqueueSignal(sq.mem_fence.Get(), fv);
    sq.mem_pending_enqueues += req_count + 1u;
    if (!sc.upload_batch_active || sq.mem_pending_enqueues >= 512u) {
        sq.mem_queue->Submit();
        sq.mem_pending_enqueues = 0u;
    }
    return fv;
}

nvrhi::TextureHandle upload_texture_cpu_fallback(
    RhiContext &ctx,
    const DxFormatInfo &fi,
    uint32_t width,
    uint32_t height,
    uint32_t mips,
    const uint8_t *data,
    size_t data_len,
    bool &out_needs_srv_transition)
{
    auto &sc = *ctx.scene;
    const bool use_async_copy = sc.async_copy_ready && sc.async_copy_cmd && !sc.upload_batch_active;

    nvrhi::TextureDesc td;
    td.width = width;
    td.height = height;
    td.mipLevels = mips;
    td.format = fi.nvrhi_fmt;
    td.dimension = nvrhi::TextureDimension::Texture2D;
    if (use_async_copy) {
        td.initialState = nvrhi::ResourceStates::Common;
        td.keepInitialState = false;
        td.debugName = "StreamedTex_AsyncCopy";
    } else {
        td.initialState = nvrhi::ResourceStates::ShaderResource;
        td.keepInitialState = true;
        td.debugName = "StreamedTex_CpuFallback";
    }
    auto tex = ctx.device->createTexture(td);
    if (!tex) return nullptr;

    nvrhi::ICommandList *cmd = nullptr;
    if (use_async_copy) {
        cmd = sc.async_copy_cmd.Get();
        cmd->open();
        cmd->beginTrackingTextureState(tex, nvrhi::AllSubresources, nvrhi::ResourceStates::Common);
    } else {
        cmd = begin_upload_cmd(ctx);
    }

    size_t off = 0u;
    for (uint32_t m = 0u; m < mips; ++m) {
        uint32_t mw = std::max(1u, width >> m);
        uint32_t mh = std::max(1u, height >> m);
        size_t rb = (fi.block_dim == 4u)
            ? static_cast<size_t>(std::max(1u, (mw + 3u) / 4u)) * fi.block_bytes
            : static_cast<size_t>(mw) * fi.block_bytes;
        size_t rows = (fi.block_dim == 4u)
            ? static_cast<size_t>(std::max(1u, (mh + 3u) / 4u))
            : static_cast<size_t>(mh);
        if (off + rb * rows > data_len) break;
        cmd->writeTexture(tex, 0u, m, data + off, rb);
        off += rb * rows;
    }

    if (use_async_copy) {
        cmd->setTextureState(tex, nvrhi::AllSubresources, nvrhi::ResourceStates::Common);
        cmd->commitBarriers();
        cmd->close();
        sc.pending_copy_fence_id = ctx.device->executeCommandList(cmd, nvrhi::CommandQueue::Copy);
        out_needs_srv_transition = true;
    } else {
        end_upload_cmd(ctx);
        out_needs_srv_transition = false;
    }
    return tex;
}

uint32_t finalize_completed_items(RhiContext &ctx, nvrhi::ICommandList *active_cmd) {
    if (!ctx.scene || !ctx.scene->stream_q) return 0u;
    auto &sc = *ctx.scene;
    auto &sq = *sc.stream_q;
    flush_stream_submits(ctx);
    if (sq.pending.empty()) return 0u;

    const uint64_t done_file = sq.file_fence ? sq.file_fence->GetCompletedValue() : 0u;
    const uint64_t done_mem  = sq.mem_fence  ? sq.mem_fence->GetCompletedValue()  : 0u;

    uint32_t bound_count = 0u;
    std::deque<PendingStreamItem> remaining;
    std::vector<nvrhi::TextureHandle> need_transition;

    while (!sq.pending.empty()) {
        PendingStreamItem item = std::move(sq.pending.front());
        sq.pending.pop_front();

        const bool file_ok = (item.file_fence_value == 0u) || (done_file >= item.file_fence_value);
        const bool mem_ok  = (item.mem_fence_value == 0u)  || (done_mem  >= item.mem_fence_value);
        const bool ready   = item.cpu_ready || (file_ok && mem_ok);
        if (!ready) {
            remaining.push_back(std::move(item));
            continue;
        }

        // Discard cancelled or stale-generation uploads safely AFTER their GPU fence has signalled,
        // preventing recycled bindless slots from ever being overwritten by an earlier texture's DMA!
        if (item.cancelled ||
            item.bindless_slot < 3u ||
            item.bindless_slot >= sc.bindless_entries.size() ||
            !sc.bindless_entries[item.bindless_slot].alive ||
            sc.bindless_entries[item.bindless_slot].generation != item.slot_generation) {
            item.nvrhi_tex = nullptr;
            item.d3d_tex.Reset();
            if (item.placed_alloc.valid()) {
                sc.placed_tex_pool.free_allocation(item.placed_alloc);
                item.placed_alloc.reset();
            }
            ++sc.stream_stats.requests_completed;
            continue;
        }

        if (!item.nvrhi_tex && item.d3d_tex) {
            const DxFormatInfo fi = dx_format_info(item.format_id);
            nvrhi::TextureDesc td;
            td.width = item.width;
            td.height = item.height;
            td.mipLevels = item.mip_count;
            td.format = fi.nvrhi_fmt;
            td.dimension = nvrhi::TextureDimension::Texture2D;
            td.initialState = nvrhi::ResourceStates::Common;
            td.keepInitialState = false;
            td.debugName = "DirectStorageTex2D";
            item.nvrhi_tex = ctx.device->createHandleForNativeTexture(
                nvrhi::ObjectTypes::D3D12_Resource,
                nvrhi::Object(item.d3d_tex.Get()),
                td);
            if (item.nvrhi_tex) {
                need_transition.push_back(item.nvrhi_tex);
            }
        } else if (item.nvrhi_tex && item.needs_srv_transition) {
            need_transition.push_back(item.nvrhi_tex);
        }

        if (item.nvrhi_tex) {
            if (bind_streamed_bindless_texture(
                    ctx, item.bindless_slot, item.slot_generation, item.nvrhi_tex,
                    std::move(item.d3d_tex), item.placed_alloc,
                    item.format_id, item.width, item.height, item.mip_count, item.vram_bytes)) {
                item.placed_alloc.reset();
                ++sc.stream_stats.requests_completed;
                sc.stream_stats.bytes_streamed += item.vram_bytes;
                ++bound_count;
            } else {
                item.nvrhi_tex = nullptr;
                item.d3d_tex.Reset();
                if (item.placed_alloc.valid()) {
                    sc.placed_tex_pool.free_allocation(item.placed_alloc);
                    item.placed_alloc.reset();
                }
            }
        } else if (item.placed_alloc.valid()) {
            item.d3d_tex.Reset();
            sc.placed_tex_pool.free_allocation(item.placed_alloc);
            item.placed_alloc.reset();
        }
    }

    sq.pending = std::move(remaining);
    sc.stream_stats.pending_requests = static_cast<uint32_t>(sq.pending.size());

    if (!need_transition.empty()) {
        if (active_cmd) {
            for (auto &t : need_transition) {
                active_cmd->beginTrackingTextureState(t, nvrhi::AllSubresources, nvrhi::ResourceStates::Common);
                active_cmd->setPermanentTextureState(t, nvrhi::ResourceStates::ShaderResource);
            }
            active_cmd->commitBarriers();
        } else {
            auto *cmd = begin_upload_cmd(ctx);
            for (auto &t : need_transition) {
                cmd->beginTrackingTextureState(t, nvrhi::AllSubresources, nvrhi::ResourceStates::Common);
                cmd->setPermanentTextureState(t, nvrhi::ResourceStates::ShaderResource);
            }
            cmd->commitBarriers();
            end_upload_cmd(ctx);
        }
    }
    return bound_count;
}

} // namespace

bool init_stream_queue(RhiContext &ctx) {
    auto &sc = *ctx.scene;
    std::memset(&sc.stream_stats, 0, sizeof(sc.stream_stats));
    auto sq = std::make_unique<StreamQueueState>();
    sq->wait_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);

    // DirectStorage 1.4.0 is DX12-specific; Vulkan 1.3 uses clean CpuAsyncStreamQueue automatically!
    if (ctx.caps.backend_id != TR_RHI_BACKEND_D3D12 || !ctx.d3d_device) {
        sc.stream_stats.dstorage_active   = 0u;
        sc.stream_stats.gpu_decompression = 0u;
        sc.stream_q.reset(sq.release());
        return true;
    }

    std::wstring ds_dir = find_dstorage_dir();
    if (!ds_dir.empty()) {
        std::wstring core_path = ds_dir + L"\\dstoragecore.dll";
        std::wstring main_path = ds_dir + L"\\dstorage.dll";
        if (file_exists_local(core_path)) {
            sq->h_dstorage_core = LoadLibraryExW(core_path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        }
        sq->h_dstorage = LoadLibraryExW(main_path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    }
    if (!sq->h_dstorage) {
        sq->h_dstorage = LoadLibraryExW(L"dstorage.dll", nullptr, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_APPLICATION_DIR);
    }

    if (sq->h_dstorage) {
        sq->pfn_set_cfg1     = reinterpret_cast<PFN_DStorageSetConfiguration1>(GetProcAddress(sq->h_dstorage, "DStorageSetConfiguration1"));
        sq->pfn_get_factory  = reinterpret_cast<PFN_DStorageGetFactory>(GetProcAddress(sq->h_dstorage, "DStorageGetFactory"));
        sq->pfn_create_codec = reinterpret_cast<PFN_DStorageCreateCompressionCodec>(GetProcAddress(sq->h_dstorage, "DStorageCreateCompressionCodec"));

        if (sq->pfn_set_cfg1) {
            DSTORAGE_CONFIGURATION1 cfg1 = {};
            cfg1.DisableTelemetry = TRUE;
            cfg1.DisableGpuDecompression = FALSE;
            sq->pfn_set_cfg1(&cfg1);
        }

        if (sq->pfn_get_factory && SUCCEEDED(sq->pfn_get_factory(IID_PPV_ARGS(&sq->factory))) && sq->factory) {
            if (ctx.validation_enabled) {
                sq->factory->SetDebugFlags(DSTORAGE_DEBUG_SHOW_ERRORS);
            }
            sq->factory->SetStagingBufferSize(64u * 1024u * 1024u);

            DSTORAGE_QUEUE_DESC qd = {};
            qd.Capacity = DSTORAGE_MAX_QUEUE_CAPACITY;
            qd.Priority = DSTORAGE_PRIORITY_NORMAL;
            qd.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
            qd.Device = ctx.d3d_device.Get();
            qd.Name = "ThreeRT_DStorage_FileQueue";
            HRESULT hr_f = sq->factory->CreateQueue(&qd, IID_PPV_ARGS(&sq->file_queue));

            qd.SourceType = DSTORAGE_REQUEST_SOURCE_MEMORY;
            qd.Name = "ThreeRT_DStorage_MemQueue";
            HRESULT hr_m = sq->factory->CreateQueue(&qd, IID_PPV_ARGS(&sq->mem_queue));

            HRESULT hr_ff = ctx.d3d_device->CreateFence(0u, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&sq->file_fence));
            HRESULT hr_mf = ctx.d3d_device->CreateFence(0u, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&sq->mem_fence));

            if (SUCCEEDED(hr_f) && SUCCEEDED(hr_m) && SUCCEEDED(hr_ff) && SUCCEEDED(hr_mf) &&
                sq->file_queue && sq->mem_queue && sq->file_fence && sq->mem_fence) {
                sq->dstorage_active = true;
                sq->gpu_decompression = true;
                ctx.caps.vendor_dll_flags |= TR_RHI_DLL_DSTORAGE;
            }
        }

        if (sq->pfn_create_codec) {
            // Single-threaded codec keeps background disk-cache cooking from ever contending with render/JS cores.
            sq->pfn_create_codec(DSTORAGE_COMPRESSION_FORMAT_GDEFLATE, 1u, IID_PPV_ARGS(&sq->gdeflate_codec));
        }
    }

    sc.stream_stats.dstorage_active   = sq->dstorage_active ? 1u : 0u;
    sc.stream_stats.gpu_decompression = sq->gpu_decompression ? 1u : 0u;
    sc.stream_q.reset(sq.release());
    return true;
}

void shutdown_stream_queue(RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->stream_q) return;
    tr_rhi_stream_flush(reinterpret_cast<uint64_t>(&ctx));
    ctx.scene->stream_q.reset();
}

void cancel_pending_stream_slot(RhiContext &ctx, uint32_t slot) {
    if (!ctx.scene || !ctx.scene->stream_q || slot == 0u) return;
    for (auto &item : ctx.scene->stream_q->pending) {
        if (item.bindless_slot == slot) {
            item.cancelled = true;
        }
    }
}

void flush_stream_submits(RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->stream_q) return;
    auto &sq = *ctx.scene->stream_q;
    if (!sq.dstorage_active) return;
    if (sq.file_pending_enqueues > 0u && sq.file_queue) {
        sq.file_queue->Submit();
        sq.file_pending_enqueues = 0u;
    }
    if (sq.mem_pending_enqueues > 0u && sq.mem_queue) {
        sq.mem_queue->Submit();
        sq.mem_pending_enqueues = 0u;
    }
}

uint32_t poll_stream_queue_on_cmd(RhiContext &ctx, nvrhi::ICommandList *cmd) {
    return finalize_completed_items(ctx, cmd);
}

bool dstorage_runtime_available(const RhiContext &ctx) {
    return ctx.scene && ctx.scene->stream_q && ctx.scene->stream_q->dstorage_active;
}

} // namespace threert_rhi

extern "C" {

uint32_t tr_rhi_stream_submit_file_dds(
    uint64_t handle,
    const uint8_t *path_utf8,
    size_t path_len,
    uint64_t file_offset,
    uint32_t file_bytes,
    uint32_t is_srgb)
{
    if (!handle || !path_utf8 || path_len == 0u) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene || !ctx->scene->stream_q) return 0u;

    const uint64_t t0 = threert_rhi::now_us();
    auto &sc = *ctx->scene;
    auto &sq = *sc.stream_q;

    std::wstring wpath = threert_rhi::utf8_to_wide(path_utf8, path_len);
    if (wpath.empty()) return 0u;

    // 1. Read only the tiny 148-byte DDS header (< 15 us) to determine format, dimensions, mip chain & payload offset
    uint8_t hdr[148] = {};
    uint32_t hdr_read = (file_bytes > 0u && file_bytes < 148u) ? file_bytes : 148u;
    if (hdr_read < 128u || !threert_rhi::read_file_slice_win32(wpath, file_offset, hdr, hdr_read)) {
        return 0u;
    }

    uint32_t fmt_id = 0u, w = 0u, h = 0u, mips = 1u, data_off = 128u;
    uint64_t payload_bytes = 0u;
    if (!threert_rhi::parse_dds_header_info(hdr, hdr_read, is_srgb, fmt_id, w, h, mips, data_off, payload_bytes)) {
        return 0u;
    }
    if (file_bytes > 0u && data_off + payload_bytes > static_cast<uint64_t>(file_bytes)) {
        // Clamp mip count to fit inside file_bytes if container slice has fewer mips
        const auto fi = threert_rhi::dx_format_info(fmt_id);
        uint32_t fit_m = 0u;
        uint64_t acc = 0u;
        for (uint32_t m = 0u; m < mips; ++m) {
            uint64_t m_sz = threert_rhi::calc_texture_payload_bytes(fi, std::max(1u, w >> m), std::max(1u, h >> m), 1u);
            if (data_off + acc + m_sz > static_cast<uint64_t>(file_bytes)) break;
            acc += m_sz;
            ++fit_m;
        }
        if (fit_m == 0u) return 0u;
        mips = fit_m;
        payload_bytes = acc;
    }

    uint32_t slot_gen = 0u;
    const uint32_t slot = threert_rhi::reserve_bindless_slot(*ctx, &slot_gen);
    if (slot == 0u) return 0u;

    const auto fi = threert_rhi::dx_format_info(fmt_id);
    if (!fi.valid) return 0u;

    threert_rhi::PendingStreamItem item;
    item.bindless_slot   = slot;
    item.slot_generation = slot_gen;
    item.format_id       = fmt_id;
    item.width         = w;
    item.height        = h;
    item.mip_count     = mips;
    item.vram_bytes    = payload_bytes;

    if (sq.dstorage_active && sq.factory && sq.file_queue && sq.mem_queue && ctx->d3d_device && mips <= 32u) {
        auto *ds_file = threert_rhi::open_dstorage_file_cached(sq, wpath);
        threert_rhi::PlacedTexAlloc pa;
        auto d3d_tex = ds_file ? threert_rhi::create_d3d12_stream_texture(*ctx, fi.dxgi_fmt, w, h, mips, pa) : nullptr;
        if (ds_file && d3d_tex) {
            D3D12_RESOURCE_DESC rd = threert_rhi::make_tex2d_desc(fi.dxgi_fmt, w, h, mips);
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT layouts[32] = {};
            UINT num_rows[32] = {};
            UINT64 row_sizes[32] = {};
            UINT64 total_bytes = 0u;
            ctx->d3d_device->GetCopyableFootprints(&rd, 0u, mips, 0u, layouts, num_rows, row_sizes, &total_bytes);

            // Top mips whose tightly-packed row stride equals D3D12 RowPitch stream ZERO-COPY NVMe -> VRAM!
            uint32_t aligned_mips = 0u;
            uint64_t aligned_bytes = 0u;
            for (uint32_t m = 0u; m < mips; ++m) {
                const uint32_t mw = std::max(1u, w >> m);
                const uint32_t mh = std::max(1u, h >> m);
                if (fi.block_dim == 4u && (mw < 4u || mh < 4u)) break;
                if (row_sizes[m] != layouts[m].Footprint.RowPitch) break;
                aligned_bytes += row_sizes[m] * num_rows[m];
                ++aligned_mips;
            }

            bool ok_stream = false;
            if (aligned_mips > 0u && aligned_bytes <= payload_bytes) {
                // Prepare optional tail mips BEFORE enqueueing any file requests so d3d_tex is never left in-flight on error.
                bool tail_ready = true;
                uint64_t tail_fp_bytes = 0u;
                if (aligned_mips < mips) {
                    const uint64_t tail_raw_bytes = payload_bytes - aligned_bytes;
                    std::vector<uint8_t> tail_raw(static_cast<size_t>(tail_raw_bytes));
                    if (tail_raw_bytes == 0u ||
                        !threert_rhi::read_file_slice_win32(wpath, file_offset + data_off + aligned_bytes, tail_raw.data(), static_cast<uint32_t>(tail_raw_bytes)) ||
                        !threert_rhi::pack_mips_to_d3d12_footprints(
                            ctx->d3d_device.Get(), fi.dxgi_fmt, w, h, mips,
                            aligned_mips, mips - aligned_mips,
                            tail_raw.data(), tail_raw.size(),
                            item.owned_src, tail_fp_bytes))
                    {
                        tail_ready = false;
                    }
                }

                if (tail_ready) {
                    // Enqueue aligned top mips directly from NVMe file -> VRAM
                    uint64_t off = 0u;
                    for (uint32_t m = 0u; m < aligned_mips; ++m) {
                        const uint32_t mw = std::max(1u, w >> m);
                        const uint32_t mh = std::max(1u, h >> m);
                        const uint64_t mip_bytes = row_sizes[m] * num_rows[m];
                        DSTORAGE_REQUEST req = {};
                        req.Options.CompressionFormat = DSTORAGE_COMPRESSION_FORMAT_NONE;
                        req.Options.SourceType        = DSTORAGE_REQUEST_SOURCE_FILE;
                        req.Options.DestinationType   = DSTORAGE_REQUEST_DESTINATION_TEXTURE_REGION;
                        req.Source.File.Source        = ds_file;
                        req.Source.File.Offset        = file_offset + data_off + off;
                        req.Source.File.Size          = static_cast<UINT32>(mip_bytes);
                        req.Destination.Texture.Resource         = d3d_tex.Get();
                        req.Destination.Texture.SubresourceIndex = m;
                        req.Destination.Texture.Region           = { 0u, 0u, 0u, mw, mh, 1u };
                        req.UncompressedSize          = static_cast<UINT32>(mip_bytes);
                        sq.file_queue->EnqueueRequest(&req);
                        off += mip_bytes;
                    }

                    uint64_t tail_mem_fv = 0u;
                    if (aligned_mips < mips) {
                        DSTORAGE_REQUEST treq = {};
                        treq.Options.CompressionFormat = DSTORAGE_COMPRESSION_FORMAT_NONE;
                        treq.Options.SourceType        = DSTORAGE_REQUEST_SOURCE_MEMORY;
                        treq.Options.DestinationType   = DSTORAGE_REQUEST_DESTINATION_MULTIPLE_SUBRESOURCES;
                        treq.Source.Memory.Source      = item.owned_src.data();
                        treq.Source.Memory.Size        = static_cast<UINT32>(tail_fp_bytes);
                        treq.Destination.MultipleSubresources.Resource        = d3d_tex.Get();
                        treq.Destination.MultipleSubresources.FirstSubresource = aligned_mips;
                        treq.UncompressedSize          = static_cast<UINT32>(tail_fp_bytes);
                        sq.mem_queue->EnqueueRequest(&treq);
                        tail_mem_fv = threert_rhi::signal_mem_queue(*ctx, 1u);
                    }

                    const uint64_t file_fv = threert_rhi::signal_file_queue(*ctx, aligned_mips);
                    item.d3d_tex          = std::move(d3d_tex);
                    item.placed_alloc     = pa;
                    pa.reset();
                    item.file_fence_value = file_fv;
                    item.mem_fence_value  = tail_mem_fv;
                    sq.pending.push_back(std::move(item));
                    ok_stream = true;
                }
            }

            if (ok_stream) {
                const uint64_t dt = threert_rhi::now_us() - t0;
                ++sc.stream_stats.requests_submitted;
                sc.stream_stats.pending_requests = static_cast<uint32_t>(sq.pending.size());
                sc.stream_stats.last_submit_us   = dt;
                if (dt > sc.stream_stats.peak_submit_us) sc.stream_stats.peak_submit_us = dt;
                return slot;
            }
            d3d_tex.Reset();
            if (pa.valid()) sc.placed_tex_pool.free_allocation(pa);
        }
    }

    // Fallback: synchronous CPU file read -> Async Copy / batched upload_cmd
    std::vector<uint8_t> buf(static_cast<size_t>(payload_bytes));
    if (!threert_rhi::read_file_slice_win32(wpath, file_offset + data_off, buf.data(), static_cast<uint32_t>(payload_bytes))) {
        return 0u;
    }
    item.nvrhi_tex = threert_rhi::upload_texture_cpu_fallback(*ctx, fi, w, h, mips, buf.data(), buf.size(), item.needs_srv_transition);
    if (!item.nvrhi_tex) return 0u;
    item.cpu_ready = true;
    sq.pending.push_back(std::move(item));

    const uint64_t dt = threert_rhi::now_us() - t0;
    ++sc.stream_stats.requests_submitted;
    sc.stream_stats.pending_requests = static_cast<uint32_t>(sq.pending.size());
    sc.stream_stats.last_submit_us   = dt;
    if (dt > sc.stream_stats.peak_submit_us) sc.stream_stats.peak_submit_us = dt;
    return slot;
}

uint32_t tr_rhi_stream_submit_memory_texture(
    uint64_t handle,
    uint32_t format_id,
    uint32_t width,
    uint32_t height,
    uint32_t mip_count,
    uint32_t compression_fmt,
    uint32_t uncompressed_bytes,
    const uint8_t *data,
    size_t data_len)
{
    if (!handle || !data || data_len == 0u || width == 0u || height == 0u) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene || !ctx->scene->stream_q) return 0u;

    const uint64_t t0 = threert_rhi::now_us();
    auto &sc = *ctx->scene;
    auto &sq = *sc.stream_q;

    const auto fi = threert_rhi::dx_format_info(format_id);
    if (!fi.valid) return 0u;
    if (fi.block_dim == 4u && (width < 4u || height < 4u || (width & 3u) != 0u || (height & 3u) != 0u)) {
        return 0u;
    }

    const uint32_t mips = threert_rhi::clamp_mip_count(width, height, mip_count);
    const uint64_t expected_uncomp = threert_rhi::calc_texture_payload_bytes(fi, width, height, mips);
    const uint32_t final_uncomp = (compression_fmt == TR_RHI_COMPRESS_NONE)
        ? static_cast<uint32_t>(expected_uncomp)
        : ((uncompressed_bytes > 0u) ? uncompressed_bytes : static_cast<uint32_t>(expected_uncomp));
    if (compression_fmt == TR_RHI_COMPRESS_NONE && data_len < expected_uncomp) return 0u;

    uint32_t slot_gen = 0u;
    const uint32_t slot = threert_rhi::reserve_bindless_slot(*ctx, &slot_gen);
    if (slot == 0u) return 0u;

    threert_rhi::PendingStreamItem item;
    item.bindless_slot   = slot;
    item.slot_generation = slot_gen;
    item.format_id       = format_id;
    item.width           = width;
    item.height          = height;
    item.mip_count       = mips;
    item.vram_bytes      = expected_uncomp;

    // Phase 2.3: Stream ALL mipmapped BC1-BC7/RGBA textures through DirectStorage 1.4.0 via a single
    // MULTIPLE_SUBRESOURCES request laid out with ID3D12Device::GetCopyableFootprints!
    if (sq.dstorage_active && sq.mem_queue && ctx->d3d_device && mips <= 32u) {
        threert_rhi::PlacedTexAlloc pa;
        auto d3d_tex = threert_rhi::create_d3d12_stream_texture(*ctx, fi.dxgi_fmt, width, height, mips, pa);
        if (d3d_tex) {
            bool enqueued = false;
            uint64_t fp_bytes = 0u;
            if (compression_fmt == TR_RHI_COMPRESS_NONE) {
                if (threert_rhi::pack_mips_to_d3d12_footprints(
                        ctx->d3d_device.Get(), fi.dxgi_fmt, width, height, mips,
                        0u, mips, data, static_cast<size_t>(expected_uncomp),
                        item.owned_src, fp_bytes))
                {
                    DSTORAGE_REQUEST req = {};
                    req.Options.CompressionFormat = DSTORAGE_COMPRESSION_FORMAT_NONE;
                    req.Options.SourceType        = DSTORAGE_REQUEST_SOURCE_MEMORY;
                    req.Options.DestinationType   = DSTORAGE_REQUEST_DESTINATION_MULTIPLE_SUBRESOURCES;
                    req.Source.Memory.Source      = item.owned_src.data();
                    req.Source.Memory.Size        = static_cast<UINT32>(fp_bytes);
                    req.Destination.MultipleSubresources.Resource        = d3d_tex.Get();
                    req.Destination.MultipleSubresources.FirstSubresource = 0u;
                    req.UncompressedSize          = static_cast<UINT32>(fp_bytes);
                    sq.mem_queue->EnqueueRequest(&req);
                    enqueued = true;
                }
            } else if (compression_fmt == TR_RHI_COMPRESS_GDEFLATE) {
                fp_bytes = threert_rhi::query_d3d12_texture_footprint_bytes(ctx->d3d_device.Get(), fi.dxgi_fmt, width, height, mips);
                if (fp_bytes > 0u && fp_bytes <= threert_rhi::kMaxDStorageTexStagingBytes &&
                    static_cast<uint64_t>(final_uncomp) == fp_bytes)
                {
                    item.owned_src.assign(data, data + data_len);
                    DSTORAGE_REQUEST req = {};
                    req.Options.CompressionFormat = DSTORAGE_COMPRESSION_FORMAT_GDEFLATE;
                    req.Options.SourceType        = DSTORAGE_REQUEST_SOURCE_MEMORY;
                    req.Options.DestinationType   = DSTORAGE_REQUEST_DESTINATION_MULTIPLE_SUBRESOURCES;
                    req.Source.Memory.Source      = item.owned_src.data();
                    req.Source.Memory.Size        = static_cast<UINT32>(item.owned_src.size());
                    req.Destination.MultipleSubresources.Resource        = d3d_tex.Get();
                    req.Destination.MultipleSubresources.FirstSubresource = 0u;
                    req.UncompressedSize          = static_cast<UINT32>(fp_bytes);
                    sq.mem_queue->EnqueueRequest(&req);
                    enqueued = true;
                }
            }
            if (enqueued) {
                const uint64_t fv = threert_rhi::signal_mem_queue(*ctx, 1u);
                item.d3d_tex          = std::move(d3d_tex);
                item.placed_alloc     = pa;
                pa.reset();
                item.mem_fence_value  = fv;
                item.file_fence_value = 0u;
                sq.pending.push_back(std::move(item));

                const uint64_t dt = threert_rhi::now_us() - t0;
                ++sc.stream_stats.requests_submitted;
                if (compression_fmt == TR_RHI_COMPRESS_GDEFLATE) {
                    ++sc.stream_stats.gdeflate_requests;
                    sc.stream_stats.gdeflate_bytes_in  += static_cast<uint64_t>(data_len);
                    sc.stream_stats.gdeflate_bytes_out += fp_bytes;
                }
                sc.stream_stats.pending_requests = static_cast<uint32_t>(sq.pending.size());
                sc.stream_stats.last_submit_us   = dt;
                if (dt > sc.stream_stats.peak_submit_us) sc.stream_stats.peak_submit_us = dt;
                return slot;
            }
            d3d_tex.Reset();
            if (pa.valid()) sc.placed_tex_pool.free_allocation(pa);
        }
    }

    // CPU fallback (supports GDeflate via codec if available or raw, routed via Async Copy queue when unbatched)
    std::vector<uint8_t> decomp;
    const uint8_t *src_ptr = data;
    size_t src_sz = data_len;
    if (compression_fmt == TR_RHI_COMPRESS_GDEFLATE) {
        if (!sq.gdeflate_codec) return 0u;
        decomp.resize(final_uncomp);
        size_t got = 0u;
        HRESULT hr = E_FAIL;
        {
            std::lock_guard<std::mutex> lk(sq.codec_mtx);
            hr = sq.gdeflate_codec->DecompressBuffer(data, data_len, decomp.data(), decomp.size(), &got);
        }
        if (FAILED(hr)) return 0u;
        src_ptr = decomp.data();
        src_sz = got;
    }

    item.nvrhi_tex = threert_rhi::upload_texture_cpu_fallback(*ctx, fi, width, height, mips, src_ptr, src_sz, item.needs_srv_transition);
    if (!item.nvrhi_tex) return 0u;
    item.cpu_ready = true;
    sq.pending.push_back(std::move(item));

    const uint64_t dt = threert_rhi::now_us() - t0;
    ++sc.stream_stats.requests_submitted;
    sc.stream_stats.pending_requests = static_cast<uint32_t>(sq.pending.size());
    sc.stream_stats.last_submit_us   = dt;
    if (dt > sc.stream_stats.peak_submit_us) sc.stream_stats.peak_submit_us = dt;
    return slot;
}

uint32_t tr_rhi_stream_submit_memory_dds(
    uint64_t handle,
    const uint8_t *dds_bytes,
    size_t dds_len,
    uint32_t is_srgb)
{
    if (!handle || !dds_bytes || dds_len < 128u) return 0u;
    uint32_t fmt_id = 0u, w = 0u, h = 0u, mips = 1u, data_off = 128u;
    uint64_t payload_bytes = 0u;
    if (!threert_rhi::parse_dds_header_info(dds_bytes, std::min<size_t>(dds_len, 148u), is_srgb, fmt_id, w, h, mips, data_off, payload_bytes)) {
        return 0u;
    }
    if (data_off >= dds_len) return 0u;
    const size_t avail = dds_len - data_off;
    if (payload_bytes > avail) {
        const auto fi = threert_rhi::dx_format_info(fmt_id);
        if (!fi.valid) return 0u;
        uint32_t fit_m = 0u;
        uint64_t acc = 0u;
        for (uint32_t m = 0u; m < mips; ++m) {
            uint64_t m_sz = threert_rhi::calc_texture_payload_bytes(fi, std::max(1u, w >> m), std::max(1u, h >> m), 1u);
            if (acc + m_sz > avail) break;
            acc += m_sz;
            ++fit_m;
        }
        if (fit_m == 0u) return 0u;
        mips = fit_m;
        payload_bytes = acc;
    }
    return tr_rhi_stream_submit_memory_texture(
        handle, fmt_id, w, h, mips,
        TR_RHI_COMPRESS_NONE,
        static_cast<uint32_t>(payload_bytes),
        dds_bytes + data_off,
        static_cast<size_t>(payload_bytes));
}

uint32_t tr_rhi_stream_submit_file_gdeflate(
    uint64_t handle,
    const uint8_t *path_utf8,
    size_t path_len,
    uint64_t file_offset,
    uint32_t compressed_bytes,
    uint32_t format_id,
    uint32_t width,
    uint32_t height,
    uint32_t mip_count,
    uint32_t uncompressed_footprint_bytes)
{
    if (!handle || !path_utf8 || path_len == 0u || compressed_bytes == 0u || uncompressed_footprint_bytes == 0u || width == 0u || height == 0u) {
        return 0u;
    }
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene || !ctx->scene->stream_q || !ctx->d3d_device) return 0u;

    const uint64_t t0 = threert_rhi::now_us();
    auto &sc = *ctx->scene;
    auto &sq = *sc.stream_q;
    if (!sq.dstorage_active || !sq.factory || !sq.file_queue) return 0u;

    const auto fi = threert_rhi::dx_format_info(format_id);
    if (!fi.valid) return 0u;
    if (fi.block_dim == 4u && (width < 4u || height < 4u || (width & 3u) != 0u || (height & 3u) != 0u)) {
        return 0u;
    }
    const uint32_t mips = threert_rhi::clamp_mip_count(width, height, mip_count);
    if (mips > 32u) return 0u;

    const uint64_t expected_fp = threert_rhi::query_d3d12_texture_footprint_bytes(ctx->d3d_device.Get(), fi.dxgi_fmt, width, height, mips);
    if (expected_fp == 0u || expected_fp != static_cast<uint64_t>(uncompressed_footprint_bytes) ||
        expected_fp > threert_rhi::kMaxDStorageTexStagingBytes) {
        return 0u;
    }

    std::wstring wpath = threert_rhi::utf8_to_wide(path_utf8, path_len);
    if (wpath.empty()) return 0u;
    auto *ds_file = threert_rhi::open_dstorage_file_cached(sq, wpath);
    if (!ds_file) return 0u;

    threert_rhi::PlacedTexAlloc pa;
    auto d3d_tex = threert_rhi::create_d3d12_stream_texture(*ctx, fi.dxgi_fmt, width, height, mips, pa);
    if (!d3d_tex) return 0u;

    uint32_t slot_gen = 0u;
    const uint32_t slot = threert_rhi::reserve_bindless_slot(*ctx, &slot_gen);
    if (slot == 0u) {
        d3d_tex.Reset();
        if (pa.valid()) sc.placed_tex_pool.free_allocation(pa);
        return 0u;
    }

    DSTORAGE_REQUEST req = {};
    req.Options.CompressionFormat = DSTORAGE_COMPRESSION_FORMAT_GDEFLATE;
    req.Options.SourceType        = DSTORAGE_REQUEST_SOURCE_FILE;
    req.Options.DestinationType   = DSTORAGE_REQUEST_DESTINATION_MULTIPLE_SUBRESOURCES;
    req.Source.File.Source        = ds_file;
    req.Source.File.Offset        = file_offset;
    req.Source.File.Size          = compressed_bytes;
    req.Destination.MultipleSubresources.Resource        = d3d_tex.Get();
    req.Destination.MultipleSubresources.FirstSubresource = 0u;
    req.UncompressedSize          = uncompressed_footprint_bytes;
    sq.file_queue->EnqueueRequest(&req);

    const uint64_t fv = threert_rhi::signal_file_queue(*ctx, 1u);

    threert_rhi::PendingStreamItem item;
    item.bindless_slot    = slot;
    item.slot_generation  = slot_gen;
    item.format_id        = format_id;
    item.width            = width;
    item.height           = height;
    item.mip_count        = mips;
    item.vram_bytes       = threert_rhi::calc_texture_payload_bytes(fi, width, height, mips);
    item.d3d_tex          = std::move(d3d_tex);
    item.placed_alloc     = pa;
    item.file_fence_value = fv;
    item.mem_fence_value  = 0u;
    sq.pending.push_back(std::move(item));

    const uint64_t dt = threert_rhi::now_us() - t0;
    ++sc.stream_stats.requests_submitted;
    ++sc.stream_stats.gdeflate_requests;
    sc.stream_stats.gdeflate_bytes_in  += static_cast<uint64_t>(compressed_bytes);
    sc.stream_stats.gdeflate_bytes_out += expected_fp;
    sc.stream_stats.pending_requests = static_cast<uint32_t>(sq.pending.size());
    sc.stream_stats.last_submit_us   = dt;
    if (dt > sc.stream_stats.peak_submit_us) sc.stream_stats.peak_submit_us = dt;
    return slot;
}

uint32_t tr_rhi_stream_cook_gdeflate_texture(
    uint64_t handle,
    uint32_t format_id,
    uint32_t width,
    uint32_t height,
    uint32_t mip_count,
    const uint8_t *raw_mips,
    size_t raw_len,
    uint8_t *dst_out,
    size_t dst_cap,
    size_t *out_compressed_len,
    uint32_t *out_footprint_bytes)
{
    if (!handle || !out_compressed_len || !out_footprint_bytes || width == 0u || height == 0u) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene || !ctx->scene->stream_q || !ctx->d3d_device) return 0u;
    auto &sq = *ctx->scene->stream_q;
    if (!sq.dstorage_active || !sq.gdeflate_codec) return 0u;

    const auto fi = threert_rhi::dx_format_info(format_id);
    if (!fi.valid) return 0u;
    if (fi.block_dim == 4u && (width < 4u || height < 4u || (width & 3u) != 0u || (height & 3u) != 0u)) return 0u;
    const uint32_t mips = threert_rhi::clamp_mip_count(width, height, mip_count);
    if (mips > 32u) return 0u;

    const uint64_t fp_bytes = threert_rhi::query_d3d12_texture_footprint_bytes(ctx->d3d_device.Get(), fi.dxgi_fmt, width, height, mips);
    if (fp_bytes == 0u || fp_bytes > threert_rhi::kMaxDStorageTexStagingBytes) return 0u;

    size_t bound = 0u;
    {
        std::lock_guard<std::mutex> lk(sq.codec_mtx);
        bound = sq.gdeflate_codec->CompressBufferBound(static_cast<size_t>(fp_bytes));
    }
    if (bound == 0u) return 0u;

    *out_footprint_bytes = static_cast<uint32_t>(fp_bytes);
    if (!dst_out || dst_cap == 0u) {
        *out_compressed_len = bound;
        return 1u;
    }
    if (!raw_mips || raw_len == 0u || dst_cap < bound) return 0u;

    std::vector<uint8_t> packed;
    uint64_t packed_bytes = 0u;
    if (!threert_rhi::pack_mips_to_d3d12_footprints(
            ctx->d3d_device.Get(), fi.dxgi_fmt, width, height, mips,
            0u, mips, raw_mips, raw_len, packed, packed_bytes) ||
        packed_bytes != fp_bytes)
    {
        return 0u;
    }

    size_t actual = 0u;
    HRESULT hr = E_FAIL;
    {
        std::lock_guard<std::mutex> lk(sq.codec_mtx);
        hr = sq.gdeflate_codec->CompressBuffer(
            packed.data(), packed.size(), DSTORAGE_COMPRESSION_FASTEST, dst_out, dst_cap, &actual);
    }
    if (FAILED(hr) || actual == 0u) return 0u;
    *out_compressed_len = actual;
    return 1u;
}

uint32_t tr_rhi_stream_gdeflate_compress(
    uint64_t handle,
    const uint8_t *src,
    size_t src_len,
    uint8_t *dst_out,
    size_t dst_cap,
    size_t *out_len)
{
    if (!handle || !src || src_len == 0u || !dst_out || dst_cap == 0u || !out_len) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene || !ctx->scene->stream_q || !ctx->scene->stream_q->gdeflate_codec) return 0u;

    size_t actual = 0u;
    HRESULT hr = E_FAIL;
    {
        std::lock_guard<std::mutex> lk(ctx->scene->stream_q->codec_mtx);
        hr = ctx->scene->stream_q->gdeflate_codec->CompressBuffer(
            src, src_len, DSTORAGE_COMPRESSION_DEFAULT, dst_out, dst_cap, &actual);
    }
    if (FAILED(hr) || actual == 0u) return 0u;
    *out_len = actual;
    return 1u;
}

uint32_t tr_rhi_stream_poll(uint64_t handle) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    return threert_rhi::finalize_completed_items(*ctx, nullptr);
}

uint32_t tr_rhi_stream_flush(uint64_t handle) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene || !ctx->scene->stream_q) return 0u;
    auto &sq = *ctx->scene->stream_q;
    threert_rhi::flush_stream_submits(*ctx);

    if (sq.dstorage_active && sq.wait_event) {
        if (sq.file_fence && sq.file_fence_val > 0u && sq.file_fence->GetCompletedValue() < sq.file_fence_val) {
            if (SUCCEEDED(sq.file_fence->SetEventOnCompletion(sq.file_fence_val, sq.wait_event))) {
                WaitForSingleObject(sq.wait_event, 10000u);
            }
        }
        if (sq.mem_fence && sq.mem_fence_val > 0u && sq.mem_fence->GetCompletedValue() < sq.mem_fence_val) {
            if (SUCCEEDED(sq.mem_fence->SetEventOnCompletion(sq.mem_fence_val, sq.wait_event))) {
                WaitForSingleObject(sq.wait_event, 10000u);
            }
        }
    }
    return threert_rhi::finalize_completed_items(*ctx, nullptr);
}

} // extern "C"
#else
#include <fstream>
#include <limits>

namespace threert_rhi {
// Linux uses the regular NVRHI bindless upload path, not a DirectStorage
// queue. A successful submit returns a real texture slot, never a placeholder.
void StreamQueueDeleter::operator()(StreamQueueState *) const {}
bool init_stream_queue(RhiContext &) { return true; }
void shutdown_stream_queue(RhiContext &) {}
void cancel_pending_stream_slot(RhiContext &, uint32_t) {}
void flush_stream_submits(RhiContext &) {}
uint32_t poll_stream_queue_on_cmd(RhiContext &, nvrhi::ICommandList *) { return 0u; }
bool dstorage_runtime_available(const RhiContext &) { return false; }
} // namespace threert_rhi

extern "C" {
uint32_t tr_rhi_stream_submit_memory_texture(uint64_t handle, uint32_t format, uint32_t w, uint32_t h,
    uint32_t mips, uint32_t compression, uint32_t, const uint8_t *data, size_t len) {
    if (compression != TR_RHI_COMPRESS_NONE) return 0u;
    return tr_rhi_upload_compressed_bindless(handle, format, w, h, mips, data, len);
}

uint32_t tr_rhi_stream_submit_memory_dds(uint64_t handle, const uint8_t *data, size_t len, uint32_t srgb) {
    return tr_rhi_upload_dds_bindless(handle, data, len, srgb);
}

uint32_t tr_rhi_stream_submit_file_dds(uint64_t handle, const uint8_t *path, size_t len,
    uint64_t offset, uint32_t bytes, uint32_t srgb) {
    if (!handle || !path || !len || offset > uint64_t(std::numeric_limits<std::streamoff>::max())) return 0u;
    std::ifstream file(std::string(reinterpret_cast<const char *>(path), len), std::ios::binary | std::ios::ate);
    const auto end = file.tellg();
    if (end < 0 || offset > uint64_t(end)) return 0u;
    const uint64_t available = uint64_t(end) - offset;
    const uint64_t count = bytes ? bytes : available;
    if (count < 128u || count > available || count > UINT32_MAX) return 0u;
    file.seekg(static_cast<std::streamoff>(offset));
    std::vector<uint8_t> data(count);
    if (!file.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(count))) return 0u;
    return tr_rhi_stream_submit_memory_dds(handle, data.data(), data.size(), srgb);
}

uint32_t tr_rhi_stream_submit_file_gdeflate(uint64_t, const uint8_t *, size_t, uint64_t,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) { return 0u; }
uint32_t tr_rhi_stream_cook_gdeflate_texture(uint64_t, uint32_t, uint32_t, uint32_t, uint32_t,
    const uint8_t *, size_t, uint8_t *, size_t, size_t *len, uint32_t *footprint) {
    if (len) *len = 0u;
    if (footprint) *footprint = 0u;
    return 0u;
}
uint32_t tr_rhi_stream_gdeflate_compress(uint64_t, const uint8_t *, size_t, uint8_t *, size_t, size_t *len) {
    if (len) *len = 0u;
    return 0u;
}
uint32_t tr_rhi_stream_poll(uint64_t) { return 0u; }
uint32_t tr_rhi_stream_flush(uint64_t) { return 0u; }
} // extern "C"
#endif

extern "C" uint32_t tr_rhi_stream_stats(uint64_t handle, TrRhiStreamStats *stats_out) {
    if (!handle || !stats_out) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    *stats_out = ctx->scene->stream_stats;
    return 1u;
}
