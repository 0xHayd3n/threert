// Three-Rattle Native RHI — Phase 20 GPU Compute Mipmap Generator & BC7 Block Encoder
// 100% game-agnostic DX12 GPU Compute BC7 auto-transcoder (Mode 6 + Mode 5 channel rotations)
// writing directly into PlacedTextureHeapPool BC7_UNORM / BC7_UNORM_SRGB bindless textures
// with optional non-blocking fence-polled readback for DirectStorage GDeflate disk caching.

#include "rhi_internal.h"

#include "g_bc7_downsample_cs_dxil.h"
#include "g_bc7_downsample_cs_spv.h"
#include "g_bc7_encode_cs_dxil.h"
#include "g_bc7_encode_cs_spv.h"

#include <algorithm>
#include <cstring>
#include <deque>
#include <vector>

namespace threert_rhi {

namespace {

struct Bc7EncodePushCpu {
    uint32_t src_w;
    uint32_t src_h;
    uint32_t dst_w;
    uint32_t dst_h;
    uint32_t is_srgb;
    uint32_t dst_block_offset;
    uint32_t dst_row_stride_blocks;
    uint32_t try_mode5;
};
static_assert(sizeof(Bc7EncodePushCpu) == 32u, "Bc7EncodePushCpu size mismatch");

constexpr uint32_t kMaxPendingBc7Readbacks = 16u;
constexpr uint32_t kBc7MaxDim = 4096u;
constexpr uint32_t kBc7MaxMips = 13u;

uint32_t calc_mip_count(uint32_t w, uint32_t h, uint32_t gen_mips) {
    if (!gen_mips) return 1u;
    uint32_t m = 1u;
    uint32_t d = std::max(w, h);
    while (d > 1u && m < kBc7MaxMips) {
        d >>= 1u;
        ++m;
    }
    return m;
}

uint64_t calc_tight_bc7_bytes(uint32_t w, uint32_t h, uint32_t mips) {
    uint64_t total = 0ull;
    for (uint32_t m = 0u; m < mips; ++m) {
        const uint32_t mw = std::max(1u, w >> m);
        const uint32_t mh = std::max(1u, h >> m);
        const uint64_t bw = std::max<uint64_t>(1ull, (mw + 3u) >> 2u);
        const uint64_t bh = std::max<uint64_t>(1ull, (mh + 3u) >> 2u);
        total += bw * bh * 16ull;
    }
    return total;
}

uint64_t calc_tight_rgba_bytes(uint32_t w, uint32_t h, uint32_t mips) {
    uint64_t total = 0ull;
    for (uint32_t m = 0u; m < mips; ++m) {
        const uint64_t mw = std::max(1u, w >> m);
        const uint64_t mh = std::max(1u, h >> m);
        total += mw * mh * 4ull;
    }
    return total;
}

struct PendingBc7Readback {
    uint64_t tex_hash = 0ull;
    uint64_t fence_target = 0ull;
    uint32_t format_id = 0u;
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint32_t mip_count = 1u;
    uint32_t tight_bytes = 0u;
    uint32_t footprint_bytes = 0u;
    uint32_t mip_offsets[kBc7MaxMips] = {};
    uint32_t mip_row_pitches[kBc7MaxMips] = {};
    uint32_t mip_row_bytes[kBc7MaxMips] = {};
    uint32_t mip_rows[kBc7MaxMips] = {};
    nvrhi::BufferHandle staging_buf;
};

} // namespace

struct Bc7EncoderState {
    bool initialized = false;
    bool ready = false;

    nvrhi::ShaderHandle          cs_down;
    nvrhi::ShaderHandle          cs_enc;
    nvrhi::BindingLayoutHandle   bl_down;
    nvrhi::BindingLayoutHandle   bl_enc;
    nvrhi::ComputePipelineHandle pso_down;
    nvrhi::ComputePipelineHandle pso_enc;

    // Persistent growable GPU scratch buffers (zero per-upload texture creation!)
    nvrhi::BufferHandle mip_buf[2];
    nvrhi::BufferHandle bc7_out_buf;
    uint64_t            mip0_cap_pixels = 0ull;
    uint64_t            mip1_cap_pixels = 0ull;
    uint64_t            bc7_out_cap_blocks = 0ull;

    nvrhi::BindingSetHandle bs_down[2];
    nvrhi::BindingSetHandle bs_enc[2];

    std::deque<PendingBc7Readback> pending_readbacks;
};

void Bc7EncoderDeleter::operator()(Bc7EncoderState *p) const {
    delete p;
}

namespace {

bool rebuild_bc7_binding_sets(RhiContext &ctx, Bc7EncoderState &st) {
    if (!ctx.device || !st.bl_down || !st.bl_enc || !st.mip_buf[0] || !st.mip_buf[1] || !st.bc7_out_buf) {
        return false;
    }
    for (uint32_t i = 0u; i < 2u; ++i) {
        nvrhi::BindingSetDesc bdd;
        bdd.addItem(nvrhi::BindingSetItem::PushConstants(0, sizeof(Bc7EncodePushCpu)));
        bdd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, st.mip_buf[i]));
        bdd.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(0, st.mip_buf[1u - i]));
        st.bs_down[i] = ctx.device->createBindingSet(bdd, st.bl_down);

        nvrhi::BindingSetDesc bde;
        bde.addItem(nvrhi::BindingSetItem::PushConstants(0, sizeof(Bc7EncodePushCpu)));
        bde.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, st.mip_buf[i]));
        bde.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(1, st.bc7_out_buf));
        st.bs_enc[i] = ctx.device->createBindingSet(bde, st.bl_enc);

        if (!st.bs_down[i] || !st.bs_enc[i]) return false;
    }
    return true;
}

bool ensure_bc7_scratch_capacity(
    RhiContext &ctx,
    Bc7EncoderState &st,
    uint64_t need_mip0_pixels,
    uint64_t need_mip1_pixels,
    uint64_t need_bc7_blocks)
{
    if (!ctx.device || !ctx.scene) return false;
    auto &sc = *ctx.scene;
    bool changed = false;

    auto retire_buf = [&](nvrhi::BufferHandle &old_buf) {
        if (!old_buf) return;
        if (ctx.frame_fence) {
            DeferredReleaseEntry dre;
            dre.fence_value = next_retire_fence(ctx);
            dre.buf = std::move(old_buf);
            sc.deferred_release.enqueue(std::move(dre));
        } else {
            old_buf = nullptr;
        }
    };

    if (!st.mip_buf[0] || st.mip0_cap_pixels < need_mip0_pixels) {
        const uint64_t cap = std::max<uint64_t>(need_mip0_pixels, 2048ull * 1024ull);
        retire_buf(st.mip_buf[0]);
        nvrhi::BufferDesc bd;
        bd.byteSize = cap * 4ull;
        bd.structStride = 4u;
        bd.canHaveUAVs = true;
        bd.enableAutomaticStateTracking(nvrhi::ResourceStates::Common);
        bd.debugName = "Bc7ScratchMip0";
        st.mip_buf[0] = ctx.device->createBuffer(bd);
        if (!st.mip_buf[0]) return false;
        st.mip0_cap_pixels = cap;
        changed = true;
    }
    if (!st.mip_buf[1] || st.mip1_cap_pixels < need_mip1_pixels) {
        const uint64_t cap = std::max<uint64_t>(need_mip1_pixels, 1024ull * 512ull);
        retire_buf(st.mip_buf[1]);
        nvrhi::BufferDesc bd;
        bd.byteSize = cap * 4ull;
        bd.structStride = 4u;
        bd.canHaveUAVs = true;
        bd.enableAutomaticStateTracking(nvrhi::ResourceStates::Common);
        bd.debugName = "Bc7ScratchMip1";
        st.mip_buf[1] = ctx.device->createBuffer(bd);
        if (!st.mip_buf[1]) return false;
        st.mip1_cap_pixels = cap;
        changed = true;
    }
    if (!st.bc7_out_buf || st.bc7_out_cap_blocks < need_bc7_blocks) {
        const uint64_t cap = std::max<uint64_t>(need_bc7_blocks, 262144ull); // 4 MiB default (>= 2048x1024 full mip chain)
        retire_buf(st.bc7_out_buf);
        nvrhi::BufferDesc bd;
        bd.byteSize = cap * 16ull;
        bd.structStride = 16u;
        bd.canHaveUAVs = true;
        bd.enableAutomaticStateTracking(nvrhi::ResourceStates::Common);
        bd.debugName = "Bc7ScratchBlocksOut";
        st.bc7_out_buf = ctx.device->createBuffer(bd);
        if (!st.bc7_out_buf) return false;
        st.bc7_out_cap_blocks = cap;
        changed = true;
    }

    if (changed || !st.bs_down[0] || !st.bs_enc[0]) {
        return rebuild_bc7_binding_sets(ctx, st);
    }
    return true;
}

bool ensure_bc7_encoder_init(RhiContext &ctx) {
    if (!ctx.scene || !ctx.device) return false;
    auto &sc = *ctx.scene;
    if (sc.bc7_enc && sc.bc7_enc->initialized) {
        return sc.bc7_enc->ready;
    }

    auto st = std::make_unique<Bc7EncoderState>();
    st->initialized = true;

#ifdef _WIN32
    if (ctx.caps.backend_id != TR_RHI_BACKEND_D3D12 || !ctx.d3d_device) {
        st->ready = false;
        sc.bc7_enc.reset(st.release());
        sc.phase20_stats.bc7_encoder_ready = 0u;
        return false;
    }

    st->cs_down = create_dual_shader(
        ctx, nvrhi::ShaderType::Compute, "cs_bc7_downsample",
        g_bc7_downsample_cs, sizeof(g_bc7_downsample_cs),
        g_bc7_downsample_cs_spv, sizeof(g_bc7_downsample_cs_spv));
    st->cs_enc = create_dual_shader(
        ctx, nvrhi::ShaderType::Compute, "cs_bc7_encode",
        g_bc7_encode_cs, sizeof(g_bc7_encode_cs),
        g_bc7_encode_cs_spv, sizeof(g_bc7_encode_cs_spv));
    if (!st->cs_down || !st->cs_enc) {
        sc.bc7_enc.reset(st.release());
        sc.phase20_stats.bc7_encoder_ready = 0u;
        return false;
    }

    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Compute;
        ld.addItem(nvrhi::BindingLayoutItem::PushConstants(0, sizeof(Bc7EncodePushCpu)));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(0));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(0));
        st->bl_down = ctx.device->createBindingLayout(ld);
    }
    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Compute;
        ld.addItem(nvrhi::BindingLayoutItem::PushConstants(0, sizeof(Bc7EncodePushCpu)));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(0));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(1));
        st->bl_enc = ctx.device->createBindingLayout(ld);
    }
    if (!st->bl_down || !st->bl_enc) {
        sc.bc7_enc.reset(st.release());
        sc.phase20_stats.bc7_encoder_ready = 0u;
        return false;
    }

    {
        nvrhi::ComputePipelineDesc cpd;
        cpd.CS = st->cs_down;
        cpd.bindingLayouts = { st->bl_down };
        st->pso_down = ctx.device->createComputePipeline(cpd);
    }
    {
        nvrhi::ComputePipelineDesc cpd;
        cpd.CS = st->cs_enc;
        cpd.bindingLayouts = { st->bl_enc };
        st->pso_enc = ctx.device->createComputePipeline(cpd);
    }
    if (!st->pso_down || !st->pso_enc) {
        sc.bc7_enc.reset(st.release());
        sc.phase20_stats.bc7_encoder_ready = 0u;
        return false;
    }

    st->ready = true;
    sc.bc7_enc.reset(st.release());
    sc.phase20_stats.bc7_encoder_ready = 1u;
    sc.phase20_stats.auto_bc7_enabled = sc.phase20_cfg.auto_bc7_enabled ? 1u : 0u;
    return true;
#else
    st->ready = false;
    sc.bc7_enc.reset(st.release());
    sc.phase20_stats.bc7_encoder_ready = 0u;
    return false;
#endif
}

} // namespace

void shutdown_bc7_encoder(RhiContext &ctx) {
    if (!ctx.scene) return;
    auto &sc = *ctx.scene;
    if (sc.bc7_enc) {
        sc.bc7_enc->pending_readbacks.clear();
        sc.bc7_enc.reset();
    }
    sc.phase20_stats.bc7_encoder_ready = 0u;
    sc.phase20_stats.bc7_readbacks_pending = 0u;
}

} // namespace threert_rhi

extern "C" {

uint32_t tr_rhi_configure_phase20(uint64_t handle, const TrRhiPhase20Config *cfg) {
    if (!handle || !cfg) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    sc.phase20_cfg.auto_bc7_enabled      = cfg->auto_bc7_enabled ? 1u : 0u;
    sc.phase20_cfg.auto_bc7_min_dim      = std::clamp(cfg->auto_bc7_min_dim ? cfg->auto_bc7_min_dim : 128u, 16u, 2048u);
    sc.phase20_cfg.bc7_try_mode5         = cfg->bc7_try_mode5 ? 1u : 0u;
    sc.phase20_cfg.bc7_gdeflate_readback = cfg->bc7_gdeflate_readback ? 1u : 0u;
    sc.phase20_stats.auto_bc7_enabled    = sc.phase20_cfg.auto_bc7_enabled;
    return 1u;
}

uint32_t tr_rhi_phase20_stats(uint64_t handle, TrRhiPhase20Stats *stats_out) {
    if (!handle || !stats_out) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    sc.phase20_stats.auto_bc7_enabled = sc.phase20_cfg.auto_bc7_enabled ? 1u : 0u;
    sc.phase20_stats.bc7_encoder_ready = (sc.bc7_enc && sc.bc7_enc->ready) ? 1u : 0u;
    sc.phase20_stats.bc7_readbacks_pending = sc.bc7_enc
        ? static_cast<uint32_t>(sc.bc7_enc->pending_readbacks.size())
        : 0u;
    *stats_out = sc.phase20_stats;
    return 1u;
}

void tr_rhi_note_bc7_gdeflate_hit(uint64_t handle, uint32_t width, uint32_t height, uint32_t mip_count) {
    if (!handle) return;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return;
    auto &sc = *ctx->scene;
    const uint32_t mips = std::max(1u, std::min(mip_count, threert_rhi::kBc7MaxMips));
    const uint64_t bc7_b  = threert_rhi::calc_tight_bc7_bytes(width, height, mips);
    const uint64_t rgba_b = threert_rhi::calc_tight_rgba_bytes(width, height, mips);
    ++sc.phase20_stats.bc7_gdeflate_warm_hits;
    sc.phase20_stats.bc7_total_vram_bytes += bc7_b;
    if (rgba_b > bc7_b) {
        sc.phase20_stats.bc7_vram_saved_bytes += (rgba_b - bc7_b);
    }
}

uint32_t tr_rhi_upload_rgba_as_bc7_bindless(
    uint64_t handle,
    uint32_t width,
    uint32_t height,
    uint32_t is_srgb,
    uint32_t gen_mips,
    uint64_t tex_hash,
    const uint8_t *rgba,
    size_t rgba_len)
{
    if (!handle || !rgba || width == 0u || height == 0u || width > 16384u || height > 16384u) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;

    const size_t base_bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
    if (rgba_len < base_bytes) return 0u;

    const uint32_t min_dim = sc.phase20_cfg.auto_bc7_min_dim ? sc.phase20_cfg.auto_bc7_min_dim : 128u;
    const bool eligible =
        (sc.phase20_cfg.auto_bc7_enabled != 0u) &&
        (width >= min_dim && height >= min_dim) &&
        (width <= threert_rhi::kBc7MaxDim && height <= threert_rhi::kBc7MaxDim) &&
        ((width & 3u) == 0u && (height & 3u) == 0u) &&
        threert_rhi::ensure_bc7_encoder_init(*ctx);

    if (!eligible) {
        ++sc.phase20_stats.rgba_fallback_count;
        return tr_rhi_upload_rgba_bindless(handle, width, height, is_srgb, gen_mips, rgba, rgba_len);
    }

#ifdef _WIN32
    const uint64_t t0 = threert_rhi::now_us();
    auto &st = *sc.bc7_enc;

    const uint32_t mips = threert_rhi::calc_mip_count(width, height, gen_mips);
    const DXGI_FORMAT dxgi_fmt = is_srgb ? DXGI_FORMAT_BC7_UNORM_SRGB : DXGI_FORMAT_BC7_UNORM;
    const nvrhi::Format nvrhi_fmt = is_srgb ? nvrhi::Format::BC7_UNORM_SRGB : nvrhi::Format::BC7_UNORM;
    const uint32_t fmt_id = is_srgb ? TR_RHI_FMT_BC7_SRGB : TR_RHI_FMT_BC7_UNORM;

    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    rd.Width = width;
    rd.Height = height;
    rd.DepthOrArraySize = 1u;
    rd.MipLevels = static_cast<UINT16>(mips);
    rd.Format = dxgi_fmt;
    rd.SampleDesc.Count = 1u;
    rd.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    rd.Flags = D3D12_RESOURCE_FLAG_NONE;

    D3D12_PLACED_SUBRESOURCE_FOOTPRINT layouts[threert_rhi::kBc7MaxMips] = {};
    UINT num_rows[threert_rhi::kBc7MaxMips] = {};
    UINT64 row_sizes[threert_rhi::kBc7MaxMips] = {};
    UINT64 total_fp_bytes = 0ull;
    ctx->d3d_device->GetCopyableFootprints(&rd, 0u, mips, 0u, layouts, num_rows, row_sizes, &total_fp_bytes);
    if (total_fp_bytes == 0ull || (total_fp_bytes & 15ull) != 0ull) {
        ++sc.phase20_stats.rgba_fallback_count;
        return tr_rhi_upload_rgba_bindless(handle, width, height, is_srgb, gen_mips, rgba, rgba_len);
    }

    const uint64_t mip0_pixels = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
    const uint64_t mip1_pixels = static_cast<uint64_t>(std::max(1u, width >> 1u)) * static_cast<uint64_t>(std::max(1u, height >> 1u));
    const uint64_t need_blocks = total_fp_bytes / 16ull;

    if (!threert_rhi::ensure_bc7_scratch_capacity(*ctx, st, mip0_pixels, mip1_pixels, need_blocks)) {
        ++sc.phase20_stats.rgba_fallback_count;
        return tr_rhi_upload_rgba_bindless(handle, width, height, is_srgb, gen_mips, rgba, rgba_len);
    }

    threert_rhi::PlacedTexAlloc pa;
    threert_rhi::ComPtr<ID3D12Resource> d3d_tex;
    {
        threert_rhi::ScopedHitch _h(&sc.hitch, threert_rhi::kHitchTexCreate);
        d3d_tex = sc.placed_tex_pool.create_texture(
            ctx->d3d_device.Get(), rd, D3D12_RESOURCE_STATE_COMMON, pa);
    }
    if (!d3d_tex) {
        ++sc.phase20_stats.rgba_fallback_count;
        return tr_rhi_upload_rgba_bindless(handle, width, height, is_srgb, gen_mips, rgba, rgba_len);
    }

    nvrhi::TextureDesc td;
    td.width = width;
    td.height = height;
    td.mipLevels = mips;
    td.format = nvrhi_fmt;
    td.dimension = nvrhi::TextureDimension::Texture2D;
    td.initialState = nvrhi::ResourceStates::Common;
    td.keepInitialState = false;
    td.debugName = "BindlessGpuBc7Tex2D";
    auto nvrhi_tex = ctx->device->createHandleForNativeTexture(
        nvrhi::ObjectTypes::D3D12_Resource,
        nvrhi::Object(d3d_tex.Get()),
        td);
    if (!nvrhi_tex) {
        d3d_tex.Reset();
        if (pa.valid()) sc.placed_tex_pool.free_allocation(pa);
        ++sc.phase20_stats.rgba_fallback_count;
        return tr_rhi_upload_rgba_bindless(handle, width, height, is_srgb, gen_mips, rgba, rgba_len);
    }

    auto *cmd = threert_rhi::begin_upload_cmd(*ctx);
    // 1. Upload raw RGBA8 mip 0 into persistent GPU structured buffer (no temp Texture2D!)
    cmd->writeBuffer(st.mip_buf[0], rgba, base_bytes);

    // 2. Encode mip 0 -> bc7_out_buf, then GPU downsample + encode mips 1..N-1 in ping-pong buffers
    uint32_t cur_w = width;
    uint32_t cur_h = height;
    for (uint32_t m = 0u; m < mips; ++m) {
        const uint32_t buf_idx = m & 1u;
        if (m > 0u) {
            const uint32_t prev_w = cur_w;
            const uint32_t prev_h = cur_h;
            cur_w = std::max(1u, cur_w >> 1u);
            cur_h = std::max(1u, cur_h >> 1u);

            threert_rhi::Bc7EncodePushCpu dp = {};
            dp.src_w = prev_w;
            dp.src_h = prev_h;
            dp.dst_w = cur_w;
            dp.dst_h = cur_h;
            dp.is_srgb = is_srgb ? 1u : 0u;

            nvrhi::ComputeState cs;
            cs.pipeline = st.pso_down;
            cs.bindings = { st.bs_down[1u - buf_idx] };
            cmd->setComputeState(cs);
            cmd->setPushConstants(&dp, sizeof(dp));
            cmd->dispatch((cur_w + 7u) / 8u, (cur_h + 7u) / 8u, 1u);
        }

        const uint32_t bw = (cur_w + 3u) >> 2u;
        const uint32_t bh = (cur_h + 3u) >> 2u;
        threert_rhi::Bc7EncodePushCpu ep = {};
        ep.src_w = cur_w;
        ep.src_h = cur_h;
        ep.dst_w = bw;
        ep.dst_h = bh;
        ep.is_srgb = is_srgb ? 1u : 0u;
        ep.dst_block_offset = static_cast<uint32_t>(layouts[m].Offset / 16ull);
        ep.dst_row_stride_blocks = static_cast<uint32_t>(layouts[m].Footprint.RowPitch / 16u);
        ep.try_mode5 = sc.phase20_cfg.bc7_try_mode5 ? 1u : 0u;

        nvrhi::ComputeState cs;
        cs.pipeline = st.pso_enc;
        cs.bindings = { st.bs_enc[buf_idx] };
        cmd->setComputeState(cs);
        cmd->setPushConstants(&ep, sizeof(ep));
        cmd->dispatch((bw + 7u) / 8u, (bh + 7u) / 8u, 1u);
    }

    // 3. Copy BC7 blocks directly from GPU compute output buffer into the PlacedTextureHeapPool BC7 texture
    cmd->setBufferState(st.bc7_out_buf, nvrhi::ResourceStates::CopySource);
    cmd->beginTrackingTextureState(nvrhi_tex, nvrhi::AllSubresources, nvrhi::ResourceStates::Common);
    cmd->setTextureState(nvrhi_tex, nvrhi::AllSubresources, nvrhi::ResourceStates::CopyDest);
    cmd->commitBarriers();

    ID3D12GraphicsCommandList *d3d_cmd = cmd->getNativeObject(nvrhi::ObjectTypes::D3D12_GraphicsCommandList);
    ID3D12Resource *src_buf_res = st.bc7_out_buf->getNativeObject(nvrhi::ObjectTypes::D3D12_Resource);
    if (d3d_cmd && src_buf_res) {
        for (uint32_t m = 0u; m < mips; ++m) {
            D3D12_TEXTURE_COPY_LOCATION dst_loc = {};
            dst_loc.pResource = d3d_tex.Get();
            dst_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            dst_loc.SubresourceIndex = m;

            D3D12_TEXTURE_COPY_LOCATION src_loc = {};
            src_loc.pResource = src_buf_res;
            src_loc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            src_loc.PlacedFootprint = layouts[m];

            d3d_cmd->CopyTextureRegion(&dst_loc, 0u, 0u, 0u, &src_loc, nullptr);
        }
    }

    cmd->setPermanentTextureState(nvrhi_tex, nvrhi::ResourceStates::ShaderResource);
    cmd->commitBarriers();

    // 4. Optional non-blocking async readback for background DirectStorage GDeflate `.ewrgd` cooking
    const uint64_t tight_bc7_bytes = threert_rhi::calc_tight_bc7_bytes(width, height, mips);
    if (sc.phase20_cfg.bc7_gdeflate_readback != 0u &&
        tex_hash != 0ull &&
        ctx->frame_fence != nullptr &&
        st.pending_readbacks.size() < threert_rhi::kMaxPendingBc7Readbacks &&
        total_fp_bytes <= (32ull * 1024ull * 1024ull))
    {
        nvrhi::BufferDesc rbd;
        rbd.byteSize = total_fp_bytes;
        rbd.cpuAccess = nvrhi::CpuAccessMode::Read;
        rbd.initialState = nvrhi::ResourceStates::CopyDest;
        rbd.keepInitialState = true;
        rbd.debugName = "Bc7AsyncReadbackStaging";
        auto rb = ctx->device->createBuffer(rbd);
        if (rb) {
            cmd->copyBuffer(rb, 0u, st.bc7_out_buf, 0u, total_fp_bytes);
            threert_rhi::PendingBc7Readback pr;
            pr.tex_hash = tex_hash;
            pr.fence_target = ctx->frame_fence_value + 2ull;
            pr.format_id = fmt_id;
            pr.width = width;
            pr.height = height;
            pr.mip_count = mips;
            pr.tight_bytes = static_cast<uint32_t>(tight_bc7_bytes);
            pr.footprint_bytes = static_cast<uint32_t>(total_fp_bytes);
            for (uint32_t m = 0u; m < mips; ++m) {
                pr.mip_offsets[m] = static_cast<uint32_t>(layouts[m].Offset);
                pr.mip_row_pitches[m] = layouts[m].Footprint.RowPitch;
                pr.mip_row_bytes[m] = static_cast<uint32_t>(row_sizes[m]);
                pr.mip_rows[m] = num_rows[m];
            }
            pr.staging_buf = std::move(rb);
            st.pending_readbacks.push_back(std::move(pr));
        }
    }

    threert_rhi::end_upload_cmd(*ctx);

    const uint32_t slot = threert_rhi::register_placed_bindless_texture(
        *ctx, std::move(nvrhi_tex), std::move(d3d_tex), pa,
        fmt_id, width, height, mips, tight_bc7_bytes);
    if (slot == 0u) {
        if (pa.valid()) sc.placed_tex_pool.free_allocation(pa);
        ++sc.phase20_stats.rgba_fallback_count;
        return 0u;
    }

    const uint64_t rgba_bytes = threert_rhi::calc_tight_rgba_bytes(width, height, mips);
    const uint64_t dt_us = threert_rhi::now_us() - t0;
    ++sc.phase20_stats.bc7_gpu_encoded_count;
    sc.phase20_stats.bc7_gpu_encode_us_total += dt_us;
    sc.phase20_stats.bc7_total_vram_bytes += tight_bc7_bytes;
    if (rgba_bytes > tight_bc7_bytes) {
        sc.phase20_stats.bc7_vram_saved_bytes += (rgba_bytes - tight_bc7_bytes);
    }
    sc.phase20_stats.bc7_readbacks_pending = static_cast<uint32_t>(st.pending_readbacks.size());
    return slot;
#else
    (void)tex_hash;
    ++sc.phase20_stats.rgba_fallback_count;
    return tr_rhi_upload_rgba_bindless(handle, width, height, is_srgb, gen_mips, rgba, rgba_len);
#endif
}

uint32_t tr_rhi_poll_bc7_readback(
    uint64_t handle,
    TrRhiBc7ReadbackMeta *meta_out,
    uint8_t *dst_out,
    size_t dst_cap)
{
    if (!handle || !meta_out) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene || !ctx->scene->bc7_enc) return 0u;
    auto &sc = *ctx->scene;
    auto &st = *sc.bc7_enc;
    if (st.pending_readbacks.empty()) return 0u;

#ifdef _WIN32
    const uint64_t completed = ctx->frame_fence ? ctx->frame_fence->GetCompletedValue() : 0ull;
    auto &front = st.pending_readbacks.front();
    if (completed < front.fence_target) {
        return 0u;
    }

    meta_out->tex_hash  = front.tex_hash;
    meta_out->format_id = front.format_id;
    meta_out->width     = front.width;
    meta_out->height    = front.height;
    meta_out->mip_count = front.mip_count;
    meta_out->byte_size = front.tight_bytes;
    meta_out->reserved0 = 0u;

    // Peek mode: caller queries required size before allocating buffer
    if (!dst_out || dst_cap < front.tight_bytes) {
        return 1u;
    }

    void *mapped = ctx->device->mapBuffer(front.staging_buf, nvrhi::CpuAccessMode::Read);
    if (!mapped) {
        st.pending_readbacks.pop_front();
        sc.phase20_stats.bc7_readbacks_pending = static_cast<uint32_t>(st.pending_readbacks.size());
        return 0u;
    }

    const auto *src = static_cast<const uint8_t *>(mapped);
    size_t dst_off = 0u;
    for (uint32_t m = 0u; m < front.mip_count; ++m) {
        const uint32_t src_off = front.mip_offsets[m];
        const uint32_t pitch   = front.mip_row_pitches[m];
        const uint32_t rb      = front.mip_row_bytes[m];
        const uint32_t rows    = front.mip_rows[m];
        if (pitch == rb) {
            const size_t sz = static_cast<size_t>(rb) * rows;
            std::memcpy(dst_out + dst_off, src + src_off, sz);
            dst_off += sz;
        } else {
            for (uint32_t r = 0u; r < rows; ++r) {
                std::memcpy(dst_out + dst_off, src + src_off + static_cast<size_t>(r) * pitch, rb);
                dst_off += rb;
            }
        }
    }
    ctx->device->unmapBuffer(front.staging_buf);
    st.pending_readbacks.pop_front();
    ++sc.phase20_stats.bc7_readbacks_completed;
    sc.phase20_stats.bc7_readbacks_pending = static_cast<uint32_t>(st.pending_readbacks.size());
    return 1u;
#else
    (void)dst_out;
    (void)dst_cap;
    return 0u;
#endif
}

} // extern "C"
