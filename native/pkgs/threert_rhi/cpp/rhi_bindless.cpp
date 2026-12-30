// Three-Rattle Native RHI — Phase 2 SM 6.6 Unbounded Bindless Texture Heap (BC1/BC2/BC3/BC4/BC5/BC6H/BC7/RGBA)
// & FNV-1a-64 Asset Key/Hash Override Table (RTX Remix Pattern for Stock/Workshop/Remaster Isolation)
#include "rhi_internal.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace threert_rhi {

namespace {

inline uint32_t rd_u32_le(const uint8_t *p, size_t off) {
    return static_cast<uint32_t>(p[off]) |
           (static_cast<uint32_t>(p[off + 1u]) << 8u) |
           (static_cast<uint32_t>(p[off + 2u]) << 16u) |
           (static_cast<uint32_t>(p[off + 3u]) << 24u);
}

struct FormatMeta {
    nvrhi::Format nvrhi_fmt;
    uint32_t block_dim;   // 4 for BC*, 1 for uncompressed
    uint32_t block_bytes; // bytes per 4x4 block (8 or 16) or bytes per pixel (4 or 8)
    bool valid;
};

FormatMeta format_meta_for_id(uint32_t format_id) {
    switch (format_id) {
        case TR_RHI_FMT_RGBA8_UNORM:  return { nvrhi::Format::RGBA8_UNORM,    1u, 4u,  true };
        case TR_RHI_FMT_SRGBA8_UNORM: return { nvrhi::Format::SRGBA8_UNORM,   1u, 4u,  true };
        case TR_RHI_FMT_BC1_UNORM:    return { nvrhi::Format::BC1_UNORM,      4u, 8u,  true };
        case TR_RHI_FMT_BC1_SRGB:     return { nvrhi::Format::BC1_UNORM_SRGB, 4u, 8u,  true };
        case TR_RHI_FMT_BC2_UNORM:    return { nvrhi::Format::BC2_UNORM,      4u, 16u, true };
        case TR_RHI_FMT_BC2_SRGB:     return { nvrhi::Format::BC2_UNORM_SRGB, 4u, 16u, true };
        case TR_RHI_FMT_BC3_UNORM:    return { nvrhi::Format::BC3_UNORM,      4u, 16u, true };
        case TR_RHI_FMT_BC3_SRGB:     return { nvrhi::Format::BC3_UNORM_SRGB, 4u, 16u, true };
        case TR_RHI_FMT_BC4_UNORM:    return { nvrhi::Format::BC4_UNORM,      4u, 8u,  true };
        case TR_RHI_FMT_BC5_UNORM:    return { nvrhi::Format::BC5_UNORM,      4u, 16u, true };
        case TR_RHI_FMT_BC6H_UF16:    return { nvrhi::Format::BC6H_UFLOAT,    4u, 16u, true };
        case TR_RHI_FMT_BC7_UNORM:    return { nvrhi::Format::BC7_UNORM,      4u, 16u, true };
        case TR_RHI_FMT_BC7_SRGB:     return { nvrhi::Format::BC7_UNORM_SRGB, 4u, 16u, true };
        case TR_RHI_FMT_RGBA16_FLOAT: return { nvrhi::Format::RGBA16_FLOAT,   1u, 8u,  true };
        default:                      return { nvrhi::Format::UNKNOWN,        1u, 0u,  false };
    }
}

uint32_t max_mips_for_dim(uint32_t w, uint32_t h) {
    uint32_t m = 1u;
    uint32_t d = std::max(w, h);
    while (d > 1u) {
        d >>= 1u;
        ++m;
    }
    return m;
}

uint32_t alloc_bindless_slot(RhiContext &ctx) {
    auto &sc = *ctx.scene;
    if (!sc.bindless_free_list.empty()) {
        uint32_t id = sc.bindless_free_list.back();
        sc.bindless_free_list.pop_back();
        ++sc.bindless_entries[id].generation;
        return id;
    }
    uint32_t id = static_cast<uint32_t>(sc.bindless_entries.size());
    if (id >= TR_RHI_MAX_BINDLESS_TEXTURES) return 0u;

    if (id >= sc.bindless_capacity) {
        uint32_t next_cap = std::min<uint32_t>(std::max<uint32_t>(sc.bindless_capacity * 2u, kBindlessInitialCap), TR_RHI_MAX_BINDLESS_TEXTURES);
        if (next_cap <= sc.bindless_capacity) return 0u;
        ctx.device->waitForIdle();
        ctx.device->resizeDescriptorTable(sc.bindless_table, next_cap, true);
        // Populate newly added descriptor slots with fallback white SRV so out-of-bounds reads are safe
        if (!sc.bindless_entries.empty() && sc.bindless_entries[TR_RHI_BINDLESS_WHITE].texture) {
            for (uint32_t s = sc.bindless_capacity; s < next_cap; ++s) {
                ctx.device->writeDescriptorTable(
                    sc.bindless_table,
                    nvrhi::BindingSetItem::Texture_SRV(s, sc.bindless_entries[TR_RHI_BINDLESS_WHITE].texture));
            }
        }
        sc.bindless_capacity = next_cap;
    }
    sc.bindless_entries.emplace_back();
    sc.bindless_entries[id].generation = 1u;
    return id;
}

uint32_t register_bindless_texture(
    RhiContext &ctx,
    nvrhi::TextureHandle tex,
    uint32_t format_id,
    uint32_t width,
    uint32_t height,
    uint32_t mip_count,
    uint64_t vram_bytes)
{
    if (!ctx.scene || !tex) return 0u;
    uint32_t slot = alloc_bindless_slot(ctx);
    if (slot == 0u) return 0u;

    auto &sc = *ctx.scene;
    auto &e = sc.bindless_entries[slot];
    e.texture = tex;
    e.format_id = format_id;
    e.width = width;
    e.height = height;
    e.mip_count = mip_count;
    e.vram_bytes = vram_bytes;
    e.last_used_frame = sc.frame_index;
    e.alive = true;

    ctx.device->writeDescriptorTable(sc.bindless_table, nvrhi::BindingSetItem::Texture_SRV(slot, tex));
    return slot;
}

nvrhi::TextureHandle create_solid_4x4_rgba(RhiContext &ctx, uint8_t r, uint8_t g, uint8_t b, uint8_t a, const char *name) {
    nvrhi::TextureDesc td;
    td.width = 4u;
    td.height = 4u;
    td.mipLevels = 1u;
    td.format = nvrhi::Format::RGBA8_UNORM;
    td.dimension = nvrhi::TextureDimension::Texture2D;
    td.initialState = nvrhi::ResourceStates::ShaderResource;
    td.keepInitialState = true;
    td.debugName = name;
    auto tex = ctx.device->createTexture(td);
    if (!tex) return nullptr;

    uint8_t px[4u * 4u * 4u];
    for (uint32_t i = 0u; i < 16u; ++i) {
        px[i * 4u + 0u] = r;
        px[i * 4u + 1u] = g;
        px[i * 4u + 2u] = b;
        px[i * 4u + 3u] = a;
    }
    auto &cmd = ctx.scene->upload_cmd;
    cmd->open();
    cmd->writeTexture(tex, 0u, 0u, px, 16u);
    cmd->close();
    ctx.device->executeCommandList(cmd);
    return tex;
}

void downsample_rgba_2x(const uint8_t *src, uint32_t sw, uint32_t sh, uint8_t *dst, uint32_t dw, uint32_t dh) {
    for (uint32_t y = 0u; y < dh; ++y) {
        uint32_t sy0 = std::min(y * 2u, sh - 1u);
        uint32_t sy1 = std::min(sy0 + 1u, sh - 1u);
        for (uint32_t x = 0u; x < dw; ++x) {
            uint32_t sx0 = std::min(x * 2u, sw - 1u);
            uint32_t sx1 = std::min(sx0 + 1u, sw - 1u);
            const uint8_t *p00 = src + (static_cast<size_t>(sy0) * sw + sx0) * 4u;
            const uint8_t *p10 = src + (static_cast<size_t>(sy0) * sw + sx1) * 4u;
            const uint8_t *p01 = src + (static_cast<size_t>(sy1) * sw + sx0) * 4u;
            const uint8_t *p11 = src + (static_cast<size_t>(sy1) * sw + sx1) * 4u;
            uint8_t *out = dst + (static_cast<size_t>(y) * dw + x) * 4u;
            for (uint32_t c = 0u; c < 4u; ++c) {
                out[c] = static_cast<uint8_t>((static_cast<uint32_t>(p00[c]) + p10[c] + p01[c] + p11[c] + 2u) >> 2u);
            }
        }
    }
}

uint32_t upload_compressed_internal(
    RhiContext &ctx,
    uint32_t format_id,
    uint32_t width,
    uint32_t height,
    uint32_t mip_count,
    const uint8_t *data,
    size_t data_len)
{
    if (!ctx.scene || !data || width == 0u || height == 0u || width > 16384u || height > 16384u) return 0u;
    const FormatMeta fm = format_meta_for_id(format_id);
    if (!fm.valid) return 0u;

    if (fm.block_dim == 4u) {
        // D3D12 requires BC top-level dimensions to be multiples of 4
        if (width < 4u || height < 4u || (width & 3u) != 0u || (height & 3u) != 0u) {
            return 0u;
        }
    }

    const uint32_t max_m = max_mips_for_dim(width, height);
    const uint32_t req_mips = std::clamp(mip_count == 0u ? 1u : mip_count, 1u, max_m);

    // Count how many mip levels fit inside `data_len` cleanly
    uint32_t valid_mips = 0u;
    size_t total_needed = 0u;
    for (uint32_t m = 0u; m < req_mips; ++m) {
        uint32_t mw = std::max(1u, width >> m);
        uint32_t mh = std::max(1u, height >> m);
        size_t row_bytes = (fm.block_dim == 4u)
            ? static_cast<size_t>(std::max(1u, (mw + 3u) / 4u)) * fm.block_bytes
            : static_cast<size_t>(mw) * fm.block_bytes;
        size_t rows = (fm.block_dim == 4u)
            ? static_cast<size_t>(std::max(1u, (mh + 3u) / 4u))
            : static_cast<size_t>(mh);
        size_t mip_bytes = row_bytes * rows;
        if (total_needed + mip_bytes > data_len) break;
        total_needed += mip_bytes;
        ++valid_mips;
    }
    if (valid_mips == 0u) return 0u;

    nvrhi::TextureDesc td;
    td.width = width;
    td.height = height;
    td.mipLevels = valid_mips;
    td.format = fm.nvrhi_fmt;
    td.dimension = nvrhi::TextureDimension::Texture2D;
    td.initialState = nvrhi::ResourceStates::ShaderResource;
    td.keepInitialState = true;
    td.debugName = "BindlessTex2D";

    auto tex = ctx.device->createTexture(td);
    if (!tex) return 0u;

    auto *cmd = begin_upload_cmd(ctx);
    size_t off = 0u;
    for (uint32_t m = 0u; m < valid_mips; ++m) {
        uint32_t mw = std::max(1u, width >> m);
        uint32_t mh = std::max(1u, height >> m);
        size_t row_bytes = (fm.block_dim == 4u)
            ? static_cast<size_t>(std::max(1u, (mw + 3u) / 4u)) * fm.block_bytes
            : static_cast<size_t>(mw) * fm.block_bytes;
        size_t rows = (fm.block_dim == 4u)
            ? static_cast<size_t>(std::max(1u, (mh + 3u) / 4u))
            : static_cast<size_t>(mh);
        cmd->writeTexture(tex, 0u, m, data + off, row_bytes);
        off += row_bytes * rows;
    }
    end_upload_cmd(ctx);

    return register_bindless_texture(ctx, tex, format_id, width, height, valid_mips, static_cast<uint64_t>(off));
}

} // namespace

bool init_bindless_heap(RhiContext &ctx) {
    auto &sc = *ctx.scene;
    auto bl_desc = nvrhi::BindlessLayoutDesc()
        .setVisibility(nvrhi::ShaderType::All)
        .setFirstSlot(0u)
        .setMaxCapacity(TR_RHI_MAX_BINDLESS_TEXTURES)
        .addRegisterSpace(nvrhi::BindingLayoutItem::Texture_SRV(1u));
    sc.bl_bindless = ctx.device->createBindlessLayout(bl_desc);
    if (!sc.bl_bindless) return false;

    sc.bindless_table = ctx.device->createDescriptorTable(sc.bl_bindless);
    if (!sc.bindless_table) return false;

    ctx.device->resizeDescriptorTable(sc.bindless_table, kBindlessInitialCap, false);
    sc.bindless_capacity = kBindlessInitialCap;
    sc.bindless_entries.clear();
    sc.bindless_free_list.clear();
    sc.bindless_entries.reserve(kBindlessInitialCap);

    // Built-in fallback slots:
    //   0 = TR_RHI_BINDLESS_WHITE       (solid white)
    //   1 = TR_RHI_BINDLESS_FLAT_NORMAL (flat tangent normal 0.5, 0.5, 1.0, gloss 0.5)
    //   2 = TR_RHI_BINDLESS_NEUTRAL_ORM (AO=1.0, Rough=0.6, Metal=0.0)
    auto tex_white = create_solid_4x4_rgba(ctx, 255u, 255u, 255u, 255u, "BindlessWhite");
    auto tex_norm  = create_solid_4x4_rgba(ctx, 128u, 128u, 255u, 128u, "BindlessFlatNormal");
    auto tex_orm   = create_solid_4x4_rgba(ctx, 255u, 153u, 0u,   255u, "BindlessNeutralORM");
    if (!tex_white || !tex_norm || !tex_orm) return false;

    auto push_builtin = [&](nvrhi::TextureHandle t) {
        BindlessTexEntry e;
        e.texture = std::move(t);
        e.format_id = TR_RHI_FMT_RGBA8_UNORM;
        e.width = 4u;
        e.height = 4u;
        e.mip_count = 1u;
        e.vram_bytes = 64u;
        e.last_used_frame = 0u;
        e.generation = 1u;
        e.alive = true;
        sc.bindless_entries.push_back(std::move(e));
    };
    push_builtin(tex_white);
    push_builtin(tex_norm);
    push_builtin(tex_orm);

    ctx.device->writeDescriptorTable(sc.bindless_table, nvrhi::BindingSetItem::Texture_SRV(0u, tex_white));
    ctx.device->writeDescriptorTable(sc.bindless_table, nvrhi::BindingSetItem::Texture_SRV(1u, tex_norm));
    ctx.device->writeDescriptorTable(sc.bindless_table, nvrhi::BindingSetItem::Texture_SRV(2u, tex_orm));
    for (uint32_t s = 3u; s < kBindlessInitialCap; ++s) {
        ctx.device->writeDescriptorTable(sc.bindless_table, nvrhi::BindingSetItem::Texture_SRV(s, tex_white));
    }
    return true;
}

uint32_t reserve_bindless_slot(RhiContext &ctx, uint32_t *out_generation) {
    if (!ctx.scene) return 0u;
    uint32_t slot = alloc_bindless_slot(ctx);
    if (slot == 0u) return 0u;
    auto &sc = *ctx.scene;
    auto &e = sc.bindless_entries[slot];
    e.texture = sc.bindless_entries[TR_RHI_BINDLESS_WHITE].texture;
    e.format_id = TR_RHI_FMT_RGBA8_UNORM;
    e.width = 4u;
    e.height = 4u;
    e.mip_count = 1u;
    e.vram_bytes = 0u;
    e.alive = true;
    if (out_generation) *out_generation = e.generation;
    ctx.device->writeDescriptorTable(sc.bindless_table, nvrhi::BindingSetItem::Texture_SRV(slot, e.texture));
    return slot;
}

uint32_t register_placed_bindless_texture(
    RhiContext &ctx,
    nvrhi::TextureHandle tex,
#ifdef _WIN32
    ComPtr<ID3D12Resource> d3d_owned_res,
#endif
    const PlacedTexAlloc &placed_alloc,
    uint32_t format_id,
    uint32_t width,
    uint32_t height,
    uint32_t mip_count,
    uint64_t vram_bytes)
{
    if (!ctx.scene || !tex) return 0u;
    uint32_t slot = alloc_bindless_slot(ctx);
    if (slot == 0u) return 0u;

    auto &sc = *ctx.scene;
    auto &e = sc.bindless_entries[slot];
    e.texture = std::move(tex);
#ifdef _WIN32
    e.d3d_owned_res = std::move(d3d_owned_res);
#endif
    e.placed_alloc = placed_alloc;
    e.format_id = format_id;
    e.width = width;
    e.height = height;
    e.mip_count = mip_count;
    e.vram_bytes = vram_bytes;
    e.last_used_frame = sc.frame_index;
    e.alive = true;

    ctx.device->writeDescriptorTable(sc.bindless_table, nvrhi::BindingSetItem::Texture_SRV(slot, e.texture));
    return slot;
}

bool bind_streamed_bindless_texture(
    RhiContext &ctx,
    uint32_t slot,
    uint32_t expected_generation,
    nvrhi::TextureHandle tex,
#ifdef _WIN32
    ComPtr<ID3D12Resource> d3d_owned_res,
#endif
    const PlacedTexAlloc &placed_alloc,
    uint32_t format_id,
    uint32_t width,
    uint32_t height,
    uint32_t mip_count,
    uint64_t vram_bytes)
{
    if (!ctx.scene || !tex || slot < 3u || slot >= ctx.scene->bindless_entries.size()) return false;
    auto &sc = *ctx.scene;
    auto &e = sc.bindless_entries[slot];
    if (!e.alive || e.generation != expected_generation) return false;
    // Unlike a released slot, a streaming placeholder is still addressable every frame.
    // Rename the table once per commit batch instead of racing readers of the white SRV.
    if (sc.bindless_stream_write_frame != sc.frame_index) {
        if (!ctx.frame_fence) {
            if (!ctx.device->waitForIdle()) return false;
        } else if (ctx.frame_fence->GetCompletedValue() < ctx.frame_fence_value) {
            auto next = ctx.device->createDescriptorTable(sc.bl_bindless);
            if (!next) return false;
            ctx.device->resizeDescriptorTable(next, sc.bindless_capacity, false);
            for (uint32_t i = 0; i < sc.bindless_capacity; ++i) {
                const auto &src = sc.bindless_entries[i < sc.bindless_entries.size() && sc.bindless_entries[i].alive
                    ? i : TR_RHI_BINDLESS_WHITE];
                if (!ctx.device->writeDescriptorTable(next, nvrhi::BindingSetItem::Texture_SRV(i, src.texture))) return false;
            }
            DeferredReleaseEntry old;
            old.fence_value = next_retire_fence(ctx);
            old.bset = sc.bindless_table;
            sc.deferred_release.enqueue(std::move(old));
            sc.bindless_table = std::move(next);
        }
        sc.bindless_stream_write_frame = sc.frame_index;
    }
    ++sc.bindless_stream_commit_seq;
    // If slot previously held a non-fallback placed/streamed texture, retire it cleanly via graveyard
    if (e.placed_alloc.valid()) {
        DeferredReleaseEntry dre;
        dre.fence_value = next_retire_fence(ctx);
        dre.tex = std::move(e.texture);
#ifdef _WIN32
        dre.d3d_obj = std::move(e.d3d_owned_res);
#endif
        dre.placed_alloc = e.placed_alloc;
        sc.deferred_release.enqueue(std::move(dre));
        e.placed_alloc.reset();
    }
    e.texture = std::move(tex);
#ifdef _WIN32
    e.d3d_owned_res = std::move(d3d_owned_res);
#endif
    e.placed_alloc = placed_alloc;
    e.format_id = format_id;
    e.width = width;
    e.height = height;
    e.mip_count = mip_count;
    e.vram_bytes = vram_bytes;
    e.last_used_frame = sc.frame_index;
    e.alive = true;
    ctx.device->writeDescriptorTable(sc.bindless_table, nvrhi::BindingSetItem::Texture_SRV(slot, e.texture));
    return true;
}

void touch_bindless_slots_for_mesh(SceneState &sc, const TrRhiMeshMaterial &mm, uint64_t frame_idx) {
    if ((mm.pbr_flags & TR_RHI_PBR_FLAG_BINDLESS) == 0u) return;
    auto touch = [&](uint32_t id) {
        if (id >= 3u && id < sc.bindless_entries.size() && sc.bindless_entries[id].alive) {
            sc.bindless_entries[id].last_used_frame = frame_idx;
        }
    };
    if ((mm.pbr_flags & TR_RHI_PBR_FLAG_TERRAIN_SPLAT) != 0u) {
        uint32_t packed[4] = { mm.pbr_albedo_slot, mm.pbr_normal_slot, mm.pbr_orm_slot, mm.pbr_wear_slot };
        for (uint32_t p : packed) {
            touch(p & 0xFFFFu);
            touch((p >> 16u) & 0xFFFFu);
        }
    } else {
        touch(mm.pbr_albedo_slot);
        touch(mm.pbr_normal_slot);
        touch(mm.pbr_orm_slot);
        touch(mm.pbr_wear_slot);
    }
}

uint32_t evict_unused_bindless_internal(RhiContext &ctx, uint64_t target_vram_bytes, uint32_t min_age_frames) {
    if (!ctx.scene || !ctx.device) return 0u;
    auto &sc = *ctx.scene;
    const size_t n = sc.bindless_entries.size();
    if (n <= 3u) return 0u;

    uint64_t total_vram = 0ull;
    for (size_t i = 3u; i < n; ++i) {
        if (sc.bindless_entries[i].alive) total_vram += sc.bindless_entries[i].vram_bytes;
    }
    if (target_vram_bytes > 0ull && total_vram <= target_vram_bytes) return 0u;

    std::vector<uint8_t> pinned(n, 0u);
    auto pin = [&](uint32_t id) {
        if (id >= 3u && id < n) pinned[id] = 1u;
    };
    for (const auto &ms : sc.meshes) {
        if (!ms.loaded || (ms.mat.pbr_flags & TR_RHI_PBR_FLAG_BINDLESS) == 0u) continue;
        if ((ms.mat.pbr_flags & TR_RHI_PBR_FLAG_TERRAIN_SPLAT) != 0u) {
            uint32_t packed[4] = { ms.mat.pbr_albedo_slot, ms.mat.pbr_normal_slot, ms.mat.pbr_orm_slot, ms.mat.pbr_wear_slot };
            for (uint32_t p : packed) {
                pin(p & 0xFFFFu);
                pin((p >> 16u) & 0xFFFFu);
            }
        } else {
            pin(ms.mat.pbr_albedo_slot);
            pin(ms.mat.pbr_normal_slot);
            pin(ms.mat.pbr_orm_slot);
            pin(ms.mat.pbr_wear_slot);
        }
    }
    for (uint32_t p : sc.terrain_layers) {
        pin(p & 0xFFFFu);
        pin((p >> 16u) & 0xFFFFu);
    }
    for (const auto &kv : sc.asset_overrides) {
        for (const auto &ov : kv.second) {
            pin(ov.bindless_albedo);
            pin(ov.bindless_normal);
            pin(ov.bindless_orm);
            pin(ov.bindless_wear);
        }
    }

    struct Cand { uint32_t id; uint64_t last_frame; uint64_t bytes; };
    std::vector<Cand> cands;
    for (size_t i = 3u; i < n; ++i) {
        const auto &e = sc.bindless_entries[i];
        if (!e.alive || pinned[i]) continue;
        if (sc.frame_index > e.last_used_frame && (sc.frame_index - e.last_used_frame) < min_age_frames) continue;
        cands.push_back({ static_cast<uint32_t>(i), e.last_used_frame, e.vram_bytes });
    }
    if (cands.empty()) return 0u;

    std::sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) {
        if (a.last_frame != b.last_frame) return a.last_frame < b.last_frame;
        return a.bytes > b.bytes;
    });

    flush_upload_batch(ctx);
    const bool use_deferred = (ctx.frame_fence != nullptr);
    if (!use_deferred) {
        ctx.device->waitForIdle();
    } else {
        ++sc.deferred_release.wait_for_idle_avoided;
    }
    const uint64_t retire_fv = use_deferred ? next_retire_fence(ctx) : 0ull;
    uint32_t evicted = 0u;
    for (const auto &c : cands) {
        if (target_vram_bytes > 0ull && total_vram <= target_vram_bytes) break;
        cancel_pending_stream_slot(ctx, c.id);
        auto &entry = sc.bindless_entries[c.id];
        const uint32_t next_gen = entry.generation + 1u;
        total_vram = (total_vram >= c.bytes) ? (total_vram - c.bytes) : 0ull;
        if (use_deferred) {
            DeferredReleaseEntry dre;
            dre.fence_value = retire_fv;
            dre.tex = std::move(entry.texture);
#ifdef _WIN32
            dre.d3d_obj = std::move(entry.d3d_owned_res);
#endif
            dre.placed_alloc = entry.placed_alloc;
            dre.recycle_bindless_slot = c.id;
            sc.deferred_release.enqueue(std::move(dre));
            entry = {};
            entry.generation = next_gen;
        } else {
            PlacedTexAlloc pa = entry.placed_alloc;
            entry = {};
            entry.generation = next_gen;
#ifdef _WIN32
            if (pa.valid()) sc.placed_tex_pool.free_allocation(pa);
#else
            (void)pa;
#endif
            recycle_bindless_slot(ctx, c.id);
        }
        ++evicted;
    }
    if (evicted > 0u) {
        if (!use_deferred) {
            ctx.device->runGarbageCollection();
        }
        sc.bindless_evictions_total += evicted;
    }
    return evicted;
}

bool parse_dds_header_info(
    const uint8_t *hdr_bytes,
    size_t hdr_len,
    uint32_t is_srgb,
    uint32_t &out_format_id,
    uint32_t &out_width,
    uint32_t &out_height,
    uint32_t &out_mip_count,
    uint32_t &out_data_offset,
    uint64_t &out_payload_bytes)
{
    if (!hdr_bytes || hdr_len < 128u) return false;
    if (rd_u32_le(hdr_bytes, 0u) != 0x20534444u) return false; // "DDS "
    const uint32_t height   = rd_u32_le(hdr_bytes, 12u);
    const uint32_t width    = rd_u32_le(hdr_bytes, 16u);
    const uint32_t mip_raw  = rd_u32_le(hdr_bytes, 28u);
    const uint32_t pf_flags = rd_u32_le(hdr_bytes, 80u);
    const uint32_t fourcc   = rd_u32_le(hdr_bytes, 84u);
    if (width == 0u || height == 0u || width > 16384u || height > 16384u) return false;
    if ((pf_flags & 0x4u) == 0u) return false;

    const bool srgb = (is_srgb != 0u);
    uint32_t data_off = 128u;
    uint32_t fmt_id = 0u;
    if (fourcc == 0x30315844u) { // "DX10"
        if (hdr_len < 148u) return false;
        data_off = 148u;
        const uint32_t dxgi = rd_u32_le(hdr_bytes, 128u);
        switch (dxgi) {
            case 71u: fmt_id = srgb ? TR_RHI_FMT_BC1_SRGB : TR_RHI_FMT_BC1_UNORM; break;
            case 72u: fmt_id = TR_RHI_FMT_BC1_SRGB; break;
            case 74u: fmt_id = srgb ? TR_RHI_FMT_BC2_SRGB : TR_RHI_FMT_BC2_UNORM; break;
            case 75u: fmt_id = TR_RHI_FMT_BC2_SRGB; break;
            case 77u: fmt_id = srgb ? TR_RHI_FMT_BC3_SRGB : TR_RHI_FMT_BC3_UNORM; break;
            case 78u: fmt_id = TR_RHI_FMT_BC3_SRGB; break;
            case 80u: fmt_id = TR_RHI_FMT_BC4_UNORM; break;
            case 83u: fmt_id = TR_RHI_FMT_BC5_UNORM; break;
            case 95u: fmt_id = TR_RHI_FMT_BC6H_UF16; break;
            case 98u: fmt_id = srgb ? TR_RHI_FMT_BC7_SRGB : TR_RHI_FMT_BC7_UNORM; break;
            case 99u: fmt_id = TR_RHI_FMT_BC7_SRGB; break;
            case 28u: fmt_id = srgb ? TR_RHI_FMT_SRGBA8_UNORM : TR_RHI_FMT_RGBA8_UNORM; break;
            case 29u: fmt_id = TR_RHI_FMT_SRGBA8_UNORM; break;
            case 10u: fmt_id = TR_RHI_FMT_RGBA16_FLOAT; break;
            default:  return false;
        }
    } else if (fourcc == 0x31545844u) { fmt_id = srgb ? TR_RHI_FMT_BC1_SRGB : TR_RHI_FMT_BC1_UNORM; }
    else if (fourcc == 0x33545844u)   { fmt_id = srgb ? TR_RHI_FMT_BC2_SRGB : TR_RHI_FMT_BC2_UNORM; }
    else if (fourcc == 0x35545844u)   { fmt_id = srgb ? TR_RHI_FMT_BC3_SRGB : TR_RHI_FMT_BC3_UNORM; }
    else if (fourcc == 0x31495441u || fourcc == 0x55344342u) { fmt_id = TR_RHI_FMT_BC4_UNORM; }
    else if (fourcc == 0x32495441u || fourcc == 0x55354342u) { fmt_id = TR_RHI_FMT_BC5_UNORM; }
    else if (fourcc == 113u)          { fmt_id = TR_RHI_FMT_RGBA16_FLOAT; }
    else { return false; }

    const FormatMeta fm = format_meta_for_id(fmt_id);
    if (!fm.valid) return false;
    if (fm.block_dim == 4u && (width < 4u || height < 4u || (width & 3u) != 0u || (height & 3u) != 0u)) {
        return false;
    }

    const uint32_t mips = std::clamp(std::max(1u, mip_raw), 1u, max_mips_for_dim(width, height));
    uint64_t total = 0u;
    for (uint32_t m = 0u; m < mips; ++m) {
        uint32_t mw = std::max(1u, width >> m);
        uint32_t mh = std::max(1u, height >> m);
        uint64_t rb = (fm.block_dim == 4u)
            ? static_cast<uint64_t>(std::max(1u, (mw + 3u) / 4u)) * fm.block_bytes
            : static_cast<uint64_t>(mw) * fm.block_bytes;
        uint64_t rows = (fm.block_dim == 4u)
            ? static_cast<uint64_t>(std::max(1u, (mh + 3u) / 4u))
            : static_cast<uint64_t>(mh);
        total += rb * rows;
    }

    out_format_id     = fmt_id;
    out_width         = width;
    out_height        = height;
    out_mip_count     = mips;
    out_data_offset   = data_off;
    out_payload_bytes = total;
    return true;
}

} // namespace threert_rhi

extern "C" {

uint32_t tr_rhi_upload_compressed_bindless(
    uint64_t handle,
    uint32_t format_id,
    uint32_t width,
    uint32_t height,
    uint32_t mip_count,
    const uint8_t *data,
    size_t data_len)
{
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    return threert_rhi::upload_compressed_internal(*ctx, format_id, width, height, mip_count, data, data_len);
}

uint32_t tr_rhi_upload_rgba_bindless(
    uint64_t handle,
    uint32_t width,
    uint32_t height,
    uint32_t is_srgb,
    uint32_t gen_mips,
    const uint8_t *rgba,
    size_t rgba_len)
{
    if (!handle || !rgba || width == 0u || height == 0u || width > 16384u || height > 16384u) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    const size_t base_bytes = static_cast<size_t>(width) * height * 4u;
    if (rgba_len < base_bytes) return 0u;

    const uint32_t fmt_id = is_srgb ? TR_RHI_FMT_SRGBA8_UNORM : TR_RHI_FMT_RGBA8_UNORM;
    if (!gen_mips || (width == 1u && height == 1u)) {
        return threert_rhi::upload_compressed_internal(*ctx, fmt_id, width, height, 1u, rgba, base_bytes);
    }

    const uint32_t mips = threert_rhi::max_mips_for_dim(width, height);
    std::vector<uint8_t> packed;
    packed.reserve(base_bytes + (base_bytes / 2u));
    packed.insert(packed.end(), rgba, rgba + base_bytes);

    std::vector<uint8_t> cur(rgba, rgba + base_bytes);
    std::vector<uint8_t> nxt;
    uint32_t cw = width, ch = height;
    for (uint32_t m = 1u; m < mips; ++m) {
        uint32_t nw = std::max(1u, cw >> 1u);
        uint32_t nh = std::max(1u, ch >> 1u);
        nxt.resize(static_cast<size_t>(nw) * nh * 4u);
        threert_rhi::downsample_rgba_2x(cur.data(), cw, ch, nxt.data(), nw, nh);
        packed.insert(packed.end(), nxt.begin(), nxt.end());
        cur.swap(nxt);
        cw = nw;
        ch = nh;
    }
    return threert_rhi::upload_compressed_internal(*ctx, fmt_id, width, height, mips, packed.data(), packed.size());
}

uint32_t tr_rhi_upload_dds_bindless(
    uint64_t handle,
    const uint8_t *dds_bytes,
    size_t dds_len,
    uint32_t is_srgb)
{
    if (!handle || !dds_bytes || dds_len < 128u) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    if (threert_rhi::rd_u32_le(dds_bytes, 0u) != 0x20534444u) return 0u; // "DDS "

    const uint32_t height   = threert_rhi::rd_u32_le(dds_bytes, 12u);
    const uint32_t width    = threert_rhi::rd_u32_le(dds_bytes, 16u);
    const uint32_t mip_raw  = threert_rhi::rd_u32_le(dds_bytes, 28u);
    const uint32_t pf_flags = threert_rhi::rd_u32_le(dds_bytes, 80u);
    const uint32_t fourcc   = threert_rhi::rd_u32_le(dds_bytes, 84u);
    if (width == 0u || height == 0u || width > 16384u || height > 16384u) return 0u;

    const uint32_t mips = std::max(1u, mip_raw);
    const bool srgb = (is_srgb != 0u);

    // 1. Compressed FourCC or DX10 extended header -> 100% zero-decode GPU upload!
    if ((pf_flags & 0x4u) != 0u) {
        size_t payload_off = 128u;
        uint32_t fmt_id = 0u;

        if (fourcc == 0x30315844u) { // "DX10"
            if (dds_len < 148u) return 0u;
            payload_off = 148u;
            const uint32_t dxgi = threert_rhi::rd_u32_le(dds_bytes, 128u);
            switch (dxgi) {
                case 71u: fmt_id = srgb ? TR_RHI_FMT_BC1_SRGB : TR_RHI_FMT_BC1_UNORM; break; // BC1_UNORM
                case 72u: fmt_id = TR_RHI_FMT_BC1_SRGB; break;                               // BC1_UNORM_SRGB
                case 74u: fmt_id = srgb ? TR_RHI_FMT_BC2_SRGB : TR_RHI_FMT_BC2_UNORM; break; // BC2_UNORM
                case 75u: fmt_id = TR_RHI_FMT_BC2_SRGB; break;                               // BC2_UNORM_SRGB
                case 77u: fmt_id = srgb ? TR_RHI_FMT_BC3_SRGB : TR_RHI_FMT_BC3_UNORM; break; // BC3_UNORM
                case 78u: fmt_id = TR_RHI_FMT_BC3_SRGB; break;                               // BC3_UNORM_SRGB
                case 80u: fmt_id = TR_RHI_FMT_BC4_UNORM; break;                              // BC4_UNORM
                case 83u: fmt_id = TR_RHI_FMT_BC5_UNORM; break;                              // BC5_UNORM
                case 95u: fmt_id = TR_RHI_FMT_BC6H_UF16; break;                              // BC6H_UF16
                case 98u: fmt_id = srgb ? TR_RHI_FMT_BC7_SRGB : TR_RHI_FMT_BC7_UNORM; break; // BC7_UNORM
                case 99u: fmt_id = TR_RHI_FMT_BC7_SRGB; break;                               // BC7_UNORM_SRGB
                case 28u: fmt_id = srgb ? TR_RHI_FMT_SRGBA8_UNORM : TR_RHI_FMT_RGBA8_UNORM; break;
                case 29u: fmt_id = TR_RHI_FMT_SRGBA8_UNORM; break;
                case 10u: fmt_id = TR_RHI_FMT_RGBA16_FLOAT; break;
                default:  return 0u;
            }
        } else if (fourcc == 0x31545844u) { // "DXT1"
            fmt_id = srgb ? TR_RHI_FMT_BC1_SRGB : TR_RHI_FMT_BC1_UNORM;
        } else if (fourcc == 0x33545844u) { // "DXT3"
            fmt_id = srgb ? TR_RHI_FMT_BC2_SRGB : TR_RHI_FMT_BC2_UNORM;
        } else if (fourcc == 0x35545844u) { // "DXT5"
            fmt_id = srgb ? TR_RHI_FMT_BC3_SRGB : TR_RHI_FMT_BC3_UNORM;
        } else if (fourcc == 0x31495441u || fourcc == 0x55344342u) { // "ATI1" / "BC4U"
            fmt_id = TR_RHI_FMT_BC4_UNORM;
        } else if (fourcc == 0x32495441u || fourcc == 0x55354342u) { // "ATI2" / "BC5U"
            fmt_id = TR_RHI_FMT_BC5_UNORM;
        } else if (fourcc == 113u) { // D3DFMT_A16B16G16R16F
            fmt_id = TR_RHI_FMT_RGBA16_FLOAT;
        } else {
            return 0u;
        }

        return threert_rhi::upload_compressed_internal(
            *ctx, fmt_id, width, height, mips,
            dds_bytes + payload_off, dds_len - payload_off);
    }

    // 2. Uncompressed legacy RGB/RGBA DDS (32-bit BGRA/RGBA or 24-bit BGR)
    if ((pf_flags & 0x40u) != 0u) {
        const uint32_t bpp = threert_rhi::rd_u32_le(dds_bytes, 88u);
        const uint32_t r_mask = threert_rhi::rd_u32_le(dds_bytes, 92u);
        const bool is_bgra = (r_mask == 0x00FF0000u);
        const size_t px_count = static_cast<size_t>(width) * height;
        if (bpp == 32u && dds_len >= 128u + px_count * 4u) {
            const uint8_t *src = dds_bytes + 128u;
            std::vector<uint8_t> rgba(px_count * 4u);
            for (size_t i = 0u; i < px_count; ++i) {
                if (is_bgra) {
                    rgba[i * 4u + 0u] = src[i * 4u + 2u];
                    rgba[i * 4u + 1u] = src[i * 4u + 1u];
                    rgba[i * 4u + 2u] = src[i * 4u + 0u];
                    rgba[i * 4u + 3u] = src[i * 4u + 3u];
                } else {
                    rgba[i * 4u + 0u] = src[i * 4u + 0u];
                    rgba[i * 4u + 1u] = src[i * 4u + 1u];
                    rgba[i * 4u + 2u] = src[i * 4u + 2u];
                    rgba[i * 4u + 3u] = src[i * 4u + 3u];
                }
            }
            return tr_rhi_upload_rgba_bindless(handle, width, height, is_srgb, 1u, rgba.data(), rgba.size());
        }
        if (bpp == 24u && dds_len >= 128u + px_count * 3u) {
            const uint8_t *src = dds_bytes + 128u;
            std::vector<uint8_t> rgba(px_count * 4u);
            for (size_t i = 0u; i < px_count; ++i) {
                rgba[i * 4u + 0u] = is_bgra ? src[i * 3u + 2u] : src[i * 3u + 0u];
                rgba[i * 4u + 1u] = src[i * 3u + 1u];
                rgba[i * 4u + 2u] = is_bgra ? src[i * 3u + 0u] : src[i * 3u + 2u];
                rgba[i * 4u + 3u] = 255u;
            }
            return tr_rhi_upload_rgba_bindless(handle, width, height, is_srgb, 1u, rgba.data(), rgba.size());
        }
    }

    return 0u;
}

uint32_t tr_rhi_update_bindless_subrect_rgba(
    uint64_t handle,
    uint32_t tex_id,
    uint32_t x,
    uint32_t y,
    uint32_t width,
    uint32_t height,
    const uint8_t *rgba,
    size_t rgba_len)
{
    if (!handle || tex_id < 3u || width == 0u || height == 0u || !rgba) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    if (tex_id >= sc.bindless_entries.size() || !sc.bindless_entries[tex_id].alive) return 0u;
    auto &entry = sc.bindless_entries[tex_id];
    if (!entry.texture || x >= entry.width || y >= entry.height ||
        width > entry.width - x || height > entry.height - y) return 0u;
    if (rgba_len < static_cast<size_t>(width) * height * 4u) return 0u;
    if (entry.format_id != TR_RHI_FMT_RGBA8_UNORM && entry.format_id != TR_RHI_FMT_SRGBA8_UNORM) return 0u;

    nvrhi::TextureDesc td;
    td.width = width;
    td.height = height;
    td.mipLevels = 1u;
    td.format = entry.texture->getDesc().format;
    td.dimension = nvrhi::TextureDimension::Texture2D;
    td.initialState = nvrhi::ResourceStates::CopySource;
    td.keepInitialState = true;
    td.debugName = "BindlessSubrectUpload";
    auto tmp = ctx->device->createTexture(td);
    if (!tmp) return 0u;

    nvrhi::TextureSlice src_slice;
    src_slice.x = 0u;
    src_slice.y = 0u;
    src_slice.width = width;
    src_slice.height = height;

    nvrhi::TextureSlice dst_slice;
    dst_slice.x = x;
    dst_slice.y = y;
    dst_slice.width = width;
    dst_slice.height = height;

    auto *cmd = threert_rhi::begin_upload_cmd(*ctx);
    cmd->writeTexture(tmp, 0u, 0u, rgba, static_cast<size_t>(width) * 4u);
    cmd->copyTexture(entry.texture, dst_slice, tmp, src_slice);
    threert_rhi::end_upload_cmd(*ctx);
    return 1u;
}

uint32_t tr_rhi_release_bindless_texture(uint64_t handle, uint32_t tex_id) {
    if (!handle || tex_id < 3u) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    if (tex_id >= sc.bindless_entries.size() || !sc.bindless_entries[tex_id].alive) return 0u;

    threert_rhi::flush_upload_batch(*ctx);
    threert_rhi::cancel_pending_stream_slot(*ctx, tex_id);
    const bool use_deferred = (ctx->frame_fence != nullptr);
    if (!use_deferred) {
        ctx->device->waitForIdle();
    } else {
        ++sc.deferred_release.wait_for_idle_avoided;
    }
    auto &entry = sc.bindless_entries[tex_id];
    const uint32_t next_gen = entry.generation + 1u;
    if (use_deferred) {
        threert_rhi::DeferredReleaseEntry dre;
        dre.fence_value = threert_rhi::next_retire_fence(*ctx);
        dre.tex = std::move(entry.texture);
#ifdef _WIN32
        dre.d3d_obj = std::move(entry.d3d_owned_res);
#endif
        dre.placed_alloc = entry.placed_alloc;
        dre.recycle_bindless_slot = tex_id;
        sc.deferred_release.enqueue(std::move(dre));
        entry = {};
        entry.generation = next_gen;
    } else {
        threert_rhi::PlacedTexAlloc pa = entry.placed_alloc;
        entry = {};
        entry.generation = next_gen;
#ifdef _WIN32
        if (pa.valid()) sc.placed_tex_pool.free_allocation(pa);
#else
        (void)pa;
#endif
        threert_rhi::recycle_bindless_slot(*ctx, tex_id);
    }
    return 1u;
}

uint32_t tr_rhi_bindless_stats(uint64_t handle, TrRhiBindlessStats *stats_out) {
    if (!handle || !stats_out) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;

    TrRhiBindlessStats st = {};
    st.heap_capacity = sc.bindless_capacity;
    st.max_capacity = TR_RHI_MAX_BINDLESS_TEXTURES;
    for (size_t i = 3u; i < sc.bindless_entries.size(); ++i) {
        const auto &e = sc.bindless_entries[i];
        if (!e.alive) continue;
        ++st.live_textures;
        st.vram_bytes += e.vram_bytes;
        switch (e.format_id) {
            case TR_RHI_FMT_BC7_UNORM:
            case TR_RHI_FMT_BC7_SRGB:    ++st.bc7_count;  break;
            case TR_RHI_FMT_BC6H_UF16:   ++st.bc6h_count; break;
            case TR_RHI_FMT_BC5_UNORM:   ++st.bc5_count;  break;
            case TR_RHI_FMT_BC3_UNORM:
            case TR_RHI_FMT_BC3_SRGB:
            case TR_RHI_FMT_BC2_UNORM:
            case TR_RHI_FMT_BC2_SRGB:    ++st.bc3_count;  break;
            case TR_RHI_FMT_BC1_UNORM:
            case TR_RHI_FMT_BC1_SRGB:    ++st.bc1_count;  break;
            case TR_RHI_FMT_BC4_UNORM:   ++st.bc4_count;  break;
            default:                     ++st.rgba_count; break;
        }
    }
    *stats_out = st;
    return 1u;
}

// Case-insensitive normalized FNV-1a-64 asset key hash (treats '\\' as '/' and uppercases ASCII).
uint64_t tr_rhi_hash_asset_key(const uint8_t *key, size_t key_len) {
    uint64_t h = 0xcbf29ce484222325ull;
    if (!key) return h;
    for (size_t i = 0u; i < key_len; ++i) {
        uint8_t c = key[i];
        if (c == '\\') c = '/';
        else if (c >= 'a' && c <= 'z') c = static_cast<uint8_t>(c - 'a' + 'A');
        h ^= static_cast<uint64_t>(c);
        h *= 0x00000100000001b3ull;
    }
    return h;
}

uint32_t tr_rhi_register_asset_override(uint64_t handle, const TrRhiAssetOverride *override_in) {
    if (!handle || !override_in || override_in->key_hash == 0u) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &vec = ctx->scene->asset_overrides[override_in->key_hash];
    for (auto &existing : vec) {
        if (existing.scope == override_in->scope) {
            existing = *override_in;
            return 1u;
        }
    }
    vec.push_back(*override_in);
    return 1u;
}

uint32_t tr_rhi_resolve_asset_override(
    uint64_t handle,
    uint64_t key_hash,
    uint32_t max_scope,
    TrRhiAssetOverride *override_out)
{
    if (!handle || key_hash == 0u || !override_out) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto it = ctx->scene->asset_overrides.find(key_hash);
    if (it == ctx->scene->asset_overrides.end()) return 0u;

    bool found = false;
    TrRhiAssetOverride best = {};
    for (const auto &cand : it->second) {
        if (cand.scope > max_scope) continue;
        if (!found || cand.priority > best.priority || (cand.priority == best.priority && cand.scope > best.scope)) {
            best = cand;
            found = true;
        }
    }
    if (!found) return 0u;
    *override_out = best;
    ++ctx->scene->asset_overrides_applied;
    return 1u;
}

void tr_rhi_clear_asset_overrides(uint64_t handle) {
    if (!handle) return;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (ctx->scene) {
        ctx->scene->asset_overrides.clear();
        ctx->scene->asset_overrides_applied = 0u;
        ctx->scene->nextgen_stats.asset_overrides_registered = 0u;
        ctx->scene->nextgen_stats.asset_overrides_applied = 0u;
    }
}

uint32_t tr_rhi_asset_override_count(uint64_t handle) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    uint32_t total = 0u;
    for (const auto &kv : ctx->scene->asset_overrides) {
        total += static_cast<uint32_t>(kv.second.size());
    }
    return total;
}

uint32_t tr_rhi_evict_unused_bindless(uint64_t handle, uint64_t target_vram_bytes, uint32_t min_age_frames) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    return threert_rhi::evict_unused_bindless_internal(*ctx, target_vram_bytes, min_age_frames);
}

} // extern "C"
