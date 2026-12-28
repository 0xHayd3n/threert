// Three-Rattle Native RHI — BC1/BC3/BC5 DDS Pass-Through, Fast BC3 Encoder & Mipmap Texture Pipeline
#include "rhi_internal.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace threert_rhi {

namespace {

inline uint16_t pack_rgb565_u8(uint8_t cr, uint8_t cg, uint8_t cb) {
    return static_cast<uint16_t>((static_cast<uint32_t>(cr >> 3u) << 11u) |
                                 (static_cast<uint32_t>(cg >> 2u) << 5u) |
                                 static_cast<uint32_t>(cb >> 3u));
}

inline void unpack_rgb565_u8(uint16_t c, uint8_t &or_, uint8_t &og, uint8_t &ob) {
    uint32_t r5 = (static_cast<uint32_t>(c) >> 11u) & 31u;
    uint32_t g6 = (static_cast<uint32_t>(c) >> 5u) & 63u;
    uint32_t b5 = static_cast<uint32_t>(c) & 31u;
    or_ = static_cast<uint8_t>((r5 << 3u) | (r5 >> 2u));
    og  = static_cast<uint8_t>((g6 << 2u) | (g6 >> 4u));
    ob  = static_cast<uint8_t>((b5 << 3u) | (b5 >> 2u));
}

inline uint32_t rd_u32_le(const uint8_t *p, size_t off) {
    return static_cast<uint32_t>(p[off]) |
           (static_cast<uint32_t>(p[off + 1u]) << 8u) |
           (static_cast<uint32_t>(p[off + 2u]) << 16u) |
           (static_cast<uint32_t>(p[off + 3u]) << 24u);
}

inline uint16_t rd_u16_le(const uint8_t *p, size_t off) {
    return static_cast<uint16_t>(static_cast<uint32_t>(p[off]) |
                                 (static_cast<uint32_t>(p[off + 1u]) << 8u));
}

// Fast bounding-box 4x4 BC3 (DXT5) block compressor (exact on solid colors & smooth gradients).
void encode_block_4x4_bc3(const uint8_t block_rgba[64], uint8_t out[16]) {
    uint8_t min_r = 255u, min_g = 255u, min_b = 255u, min_a = 255u;
    uint8_t max_r = 0u,   max_g = 0u,   max_b = 0u,   max_a = 0u;
    for (uint32_t p = 0u; p < 16u; ++p) {
        uint8_t pr = block_rgba[p * 4u + 0u];
        uint8_t pg = block_rgba[p * 4u + 1u];
        uint8_t pb = block_rgba[p * 4u + 2u];
        uint8_t pa = block_rgba[p * 4u + 3u];
        if (pr < min_r) min_r = pr;
        if (pr > max_r) max_r = pr;
        if (pg < min_g) min_g = pg;
        if (pg > max_g) max_g = pg;
        if (pb < min_b) min_b = pb;
        if (pb > max_b) max_b = pb;
        if (pa < min_a) min_a = pa;
        if (pa > max_a) max_a = pa;
    }

    // 1. Alpha block (8 bytes, 8-level interpolation when max_a > min_a)
    out[0] = max_a;
    out[1] = min_a;
    if (max_a == min_a) {
        std::memset(out + 2u, 0, 6u);
    } else {
        uint32_t atbl[8];
        atbl[0] = max_a;
        atbl[1] = min_a;
        atbl[2] = (6u * max_a + 1u * min_a) / 7u;
        atbl[3] = (5u * max_a + 2u * min_a) / 7u;
        atbl[4] = (4u * max_a + 3u * min_a) / 7u;
        atbl[5] = (3u * max_a + 4u * min_a) / 7u;
        atbl[6] = (2u * max_a + 5u * min_a) / 7u;
        atbl[7] = (1u * max_a + 6u * min_a) / 7u;
        uint64_t asel = 0u;
        for (uint32_t p = 0u; p < 16u; ++p) {
            int32_t av = static_cast<int32_t>(block_rgba[p * 4u + 3u]);
            uint32_t best_ai = 0u;
            int32_t best_ad = 1000000;
            for (uint32_t ai = 0u; ai < 8u; ++ai) {
                int32_t d = av - static_cast<int32_t>(atbl[ai]);
                if (d < 0) d = -d;
                if (d < best_ad) { best_ad = d; best_ai = ai; }
            }
            asel |= (static_cast<uint64_t>(best_ai) << (p * 3u));
        }
        for (uint32_t ab = 0u; ab < 6u; ++ab) {
            out[2u + ab] = static_cast<uint8_t>((asel >> (ab * 8u)) & 0xFFu);
        }
    }

    // 2. Color block (8 bytes, van Waveren inset bounding box + 4-color palette)
    uint8_t ir = static_cast<uint8_t>((max_r - min_r) >> 4u);
    uint8_t ig = static_cast<uint8_t>((max_g - min_g) >> 4u);
    uint8_t ib = static_cast<uint8_t>((max_b - min_b) >> 4u);
    uint16_t c0 = pack_rgb565_u8(static_cast<uint8_t>(max_r - ir), static_cast<uint8_t>(max_g - ig), static_cast<uint8_t>(max_b - ib));
    uint16_t c1 = pack_rgb565_u8(static_cast<uint8_t>(min_r + ir), static_cast<uint8_t>(min_g + ig), static_cast<uint8_t>(min_b + ib));
    if (c0 < c1) {
        std::swap(c0, c1);
    }
    out[8]  = static_cast<uint8_t>(c0 & 0xFFu);
    out[9]  = static_cast<uint8_t>(c0 >> 8u);
    out[10] = static_cast<uint8_t>(c1 & 0xFFu);
    out[11] = static_cast<uint8_t>(c1 >> 8u);
    if (c0 == c1) {
        std::memset(out + 12u, 0, 4u);
    } else {
        uint8_t pr[4], pg[4], pb[4];
        unpack_rgb565_u8(c0, pr[0], pg[0], pb[0]);
        unpack_rgb565_u8(c1, pr[1], pg[1], pb[1]);
        pr[2] = static_cast<uint8_t>((2u * pr[0] + pr[1]) / 3u);
        pg[2] = static_cast<uint8_t>((2u * pg[0] + pg[1]) / 3u);
        pb[2] = static_cast<uint8_t>((2u * pb[0] + pb[1]) / 3u);
        pr[3] = static_cast<uint8_t>((pr[0] + 2u * pr[1]) / 3u);
        pg[3] = static_cast<uint8_t>((pg[0] + 2u * pg[1]) / 3u);
        pb[3] = static_cast<uint8_t>((pb[0] + 2u * pb[1]) / 3u);
        uint32_t codes = 0u;
        for (uint32_t p = 0u; p < 16u; ++p) {
            int32_t vr = static_cast<int32_t>(block_rgba[p * 4u + 0u]);
            int32_t vg = static_cast<int32_t>(block_rgba[p * 4u + 1u]);
            int32_t vb = static_cast<int32_t>(block_rgba[p * 4u + 2u]);
            uint32_t best_ci = 0u;
            int32_t best_cd = 1000000000;
            for (uint32_t ci = 0u; ci < 4u; ++ci) {
                int32_t dr = vr - static_cast<int32_t>(pr[ci]);
                int32_t dg = vg - static_cast<int32_t>(pg[ci]);
                int32_t db = vb - static_cast<int32_t>(pb[ci]);
                int32_t d2 = dr * dr + dg * dg + db * db;
                if (d2 < best_cd) { best_cd = d2; best_ci = ci; }
            }
            codes |= (best_ci << (p * 2u));
        }
        out[12] = static_cast<uint8_t>(codes & 0xFFu);
        out[13] = static_cast<uint8_t>((codes >> 8u) & 0xFFu);
        out[14] = static_cast<uint8_t>((codes >> 16u) & 0xFFu);
        out[15] = static_cast<uint8_t>((codes >> 24u) & 0xFFu);
    }
}

void encode_image_dim_bc3(uint32_t dim, const uint8_t *rgba, uint8_t *out_bc3) {
    const uint32_t bw = dim / 4u;
    uint8_t blk_rgba[64];
    for (uint32_t by = 0u; by < bw; ++by) {
        for (uint32_t bx = 0u; bx < bw; ++bx) {
            for (uint32_t py = 0u; py < 4u; ++py) {
                const uint8_t *src = rgba + (static_cast<size_t>(by * 4u + py) * dim + bx * 4u) * 4u;
                std::memcpy(blk_rgba + py * 16u, src, 16u);
            }
            encode_block_4x4_bc3(blk_rgba, out_bc3 + (static_cast<size_t>(by) * bw + bx) * 16u);
        }
    }
}

void decode_bc1_block_rgba(const uint8_t blk[8], uint8_t out[64]) {
    uint16_t c0 = rd_u16_le(blk, 0u);
    uint16_t c1 = rd_u16_le(blk, 2u);
    uint32_t codes = rd_u32_le(blk, 4u);
    uint8_t cr[4], cg[4], cb[4], ca[4] = { 255u, 255u, 255u, 0u };
    unpack_rgb565_u8(c0, cr[0], cg[0], cb[0]);
    unpack_rgb565_u8(c1, cr[1], cg[1], cb[1]);
    if (c0 > c1) {
        cr[2] = static_cast<uint8_t>((2u * cr[0] + cr[1]) / 3u);
        cg[2] = static_cast<uint8_t>((2u * cg[0] + cg[1]) / 3u);
        cb[2] = static_cast<uint8_t>((2u * cb[0] + cb[1]) / 3u);
        cr[3] = static_cast<uint8_t>((cr[0] + 2u * cr[1]) / 3u);
        cg[3] = static_cast<uint8_t>((cg[0] + 2u * cg[1]) / 3u);
        cb[3] = static_cast<uint8_t>((cb[0] + 2u * cb[1]) / 3u);
        ca[3] = 255u;
    } else {
        cr[2] = static_cast<uint8_t>((cr[0] + cr[1]) >> 1u);
        cg[2] = static_cast<uint8_t>((cg[0] + cg[1]) >> 1u);
        cb[2] = static_cast<uint8_t>((cb[0] + cb[1]) >> 1u);
        cr[3] = 0u; cg[3] = 0u; cb[3] = 0u;
    }
    for (uint32_t p = 0u; p < 16u; ++p) {
        uint32_t ci = (codes >> (p * 2u)) & 3u;
        out[p * 4u + 0u] = cr[ci];
        out[p * 4u + 1u] = cg[ci];
        out[p * 4u + 2u] = cb[ci];
        out[p * 4u + 3u] = ca[ci];
    }
}

void decode_bc3_block_rgba(const uint8_t blk[16], uint8_t out[64]) {
    uint8_t a0 = blk[0];
    uint8_t a1 = blk[1];
    uint8_t atbl[8];
    atbl[0] = a0; atbl[1] = a1;
    if (a0 > a1) {
        atbl[2] = static_cast<uint8_t>((6u * a0 + 1u * a1) / 7u);
        atbl[3] = static_cast<uint8_t>((5u * a0 + 2u * a1) / 7u);
        atbl[4] = static_cast<uint8_t>((4u * a0 + 3u * a1) / 7u);
        atbl[5] = static_cast<uint8_t>((3u * a0 + 4u * a1) / 7u);
        atbl[6] = static_cast<uint8_t>((2u * a0 + 5u * a1) / 7u);
        atbl[7] = static_cast<uint8_t>((1u * a0 + 6u * a1) / 7u);
    } else {
        atbl[2] = static_cast<uint8_t>((4u * a0 + 1u * a1) / 5u);
        atbl[3] = static_cast<uint8_t>((3u * a0 + 2u * a1) / 5u);
        atbl[4] = static_cast<uint8_t>((2u * a0 + 3u * a1) / 5u);
        atbl[5] = static_cast<uint8_t>((1u * a0 + 4u * a1) / 5u);
        atbl[6] = 0u;
        atbl[7] = 255u;
    }
    uint64_t asel = static_cast<uint64_t>(rd_u32_le(blk, 2u)) | (static_cast<uint64_t>(rd_u16_le(blk, 6u)) << 32u);
    uint16_t c0 = rd_u16_le(blk, 8u);
    uint16_t c1 = rd_u16_le(blk, 10u);
    uint32_t codes = rd_u32_le(blk, 12u);
    uint8_t cr[4], cg[4], cb[4];
    unpack_rgb565_u8(c0, cr[0], cg[0], cb[0]);
    unpack_rgb565_u8(c1, cr[1], cg[1], cb[1]);
    cr[2] = static_cast<uint8_t>((2u * cr[0] + cr[1]) / 3u);
    cg[2] = static_cast<uint8_t>((2u * cg[0] + cg[1]) / 3u);
    cb[2] = static_cast<uint8_t>((2u * cb[0] + cb[1]) / 3u);
    cr[3] = static_cast<uint8_t>((cr[0] + 2u * cr[1]) / 3u);
    cg[3] = static_cast<uint8_t>((cg[0] + 2u * cg[1]) / 3u);
    cb[3] = static_cast<uint8_t>((cb[0] + 2u * cb[1]) / 3u);
    for (uint32_t p = 0u; p < 16u; ++p) {
        uint32_t ci = (codes >> (p * 2u)) & 3u;
        out[p * 4u + 0u] = cr[ci];
        out[p * 4u + 1u] = cg[ci];
        out[p * 4u + 2u] = cb[ci];
        out[p * 4u + 3u] = atbl[(asel >> (p * 3u)) & 7u];
    }
}

void decode_bc5_block_rgba(const uint8_t blk[16], uint8_t out[64]) {
    uint8_t ch[2][16];
    for (uint32_t c = 0u; c < 2u; ++c) {
        const uint8_t *cb = blk + c * 8u;
        uint8_t a0 = cb[0], a1 = cb[1];
        uint8_t tbl[8];
        tbl[0] = a0; tbl[1] = a1;
        if (a0 > a1) {
            tbl[2] = static_cast<uint8_t>((6u * a0 + 1u * a1) / 7u);
            tbl[3] = static_cast<uint8_t>((5u * a0 + 2u * a1) / 7u);
            tbl[4] = static_cast<uint8_t>((4u * a0 + 3u * a1) / 7u);
            tbl[5] = static_cast<uint8_t>((3u * a0 + 4u * a1) / 7u);
            tbl[6] = static_cast<uint8_t>((2u * a0 + 5u * a1) / 7u);
            tbl[7] = static_cast<uint8_t>((1u * a0 + 6u * a1) / 7u);
        } else {
            tbl[2] = static_cast<uint8_t>((4u * a0 + 1u * a1) / 5u);
            tbl[3] = static_cast<uint8_t>((3u * a0 + 2u * a1) / 5u);
            tbl[4] = static_cast<uint8_t>((2u * a0 + 3u * a1) / 5u);
            tbl[5] = static_cast<uint8_t>((1u * a0 + 4u * a1) / 5u);
            tbl[6] = 0u; tbl[7] = 255u;
        }
        uint64_t sel = static_cast<uint64_t>(rd_u32_le(cb, 2u)) | (static_cast<uint64_t>(rd_u16_le(cb, 6u)) << 32u);
        for (uint32_t p = 0u; p < 16u; ++p) {
            ch[c][p] = tbl[(sel >> (p * 3u)) & 7u];
        }
    }
    for (uint32_t p = 0u; p < 16u; ++p) {
        float nx = static_cast<float>(ch[0][p]) / 127.5f - 1.0f;
        float ny = static_cast<float>(ch[1][p]) / 127.5f - 1.0f;
        float z2 = 1.0f - nx * nx - ny * ny;
        float nz = z2 > 0.0f ? std::sqrt(z2) : 0.0f;
        int zb = static_cast<int>(nz * 127.5f + 127.5f);
        zb = std::clamp(zb, 0, 255);
        out[p * 4u + 0u] = ch[0][p];
        out[p * 4u + 1u] = ch[1][p];
        out[p * 4u + 2u] = static_cast<uint8_t>(zb);
        out[p * 4u + 3u] = 255u;
    }
}

void write_bc3_slice_immediate(
    RhiContext &ctx,
    nvrhi::ITexture *tex,
    uint32_t array_slice,
    uint32_t mip_level,
    uint32_t dim,
    const uint8_t *bc3_data)
{
    const uint32_t bw = std::max(dim / 4u, 1u);
    const size_t row_pitch = static_cast<size_t>(bw) * 16u;
    auto *cmd = begin_upload_cmd(ctx);
    cmd->writeTexture(tex, array_slice, mip_level, bc3_data, row_pitch, 0u);
    end_upload_cmd(ctx);
}

uint32_t upload_rgba_layer_512(
    RhiContext &ctx,
    nvrhi::ITexture *target_tex,
    uint32_t slot,
    uint32_t width,
    uint32_t height,
    const uint8_t *rgba,
    size_t rgba_len)
{
    if (!target_tex || slot == 0u || slot >= TR_RHI_MAX_TEXTURES ||
        width == 0u || height == 0u || width > 4096u || height > 4096u || !rgba) {
        return 0u;
    }
    const size_t need = static_cast<size_t>(width) * height * 4u;
    if (rgba_len < need) return 0u;

    const uint32_t tw = TR_RHI_TEX_ARRAY_SIZE;
    const uint32_t th = TR_RHI_TEX_ARRAY_SIZE;
    std::vector<uint8_t> resampled;
    const uint8_t *upload_ptr = rgba;

    if (width != tw || height != th) {
        resampled.resize(static_cast<size_t>(tw) * th * 4u);
        const float sx_scale = static_cast<float>(width) / static_cast<float>(tw);
        const float sy_scale = static_cast<float>(height) / static_cast<float>(th);
        for (uint32_t y = 0u; y < th; ++y) {
            float fy = (static_cast<float>(y) + 0.5f) * sy_scale - 0.5f;
            if (fy < 0.0f) fy = 0.0f;
            uint32_t y0 = std::min(static_cast<uint32_t>(fy), height - 1u);
            uint32_t y1 = std::min(y0 + 1u, height - 1u);
            float wy = std::clamp(fy - static_cast<float>(y0), 0.0f, 1.0f);
            const uint8_t *row0 = rgba + static_cast<size_t>(y0) * width * 4u;
            const uint8_t *row1 = rgba + static_cast<size_t>(y1) * width * 4u;
            uint8_t *dst_row = resampled.data() + static_cast<size_t>(y) * tw * 4u;
            for (uint32_t x = 0u; x < tw; ++x) {
                float fx = (static_cast<float>(x) + 0.5f) * sx_scale - 0.5f;
                if (fx < 0.0f) fx = 0.0f;
                uint32_t x0 = std::min(static_cast<uint32_t>(fx), width - 1u);
                uint32_t x1 = std::min(x0 + 1u, width - 1u);
                float wx = std::clamp(fx - static_cast<float>(x0), 0.0f, 1.0f);
                const uint8_t *p00 = row0 + static_cast<size_t>(x0) * 4u;
                const uint8_t *p10 = row0 + static_cast<size_t>(x1) * 4u;
                const uint8_t *p01 = row1 + static_cast<size_t>(x0) * 4u;
                const uint8_t *p11 = row1 + static_cast<size_t>(x1) * 4u;
                float w00 = (1.0f - wx) * (1.0f - wy);
                float w10 = wx * (1.0f - wy);
                float w01 = (1.0f - wx) * wy;
                float w11 = wx * wy;
                uint8_t *dp = dst_row + static_cast<size_t>(x) * 4u;
                for (uint32_t c = 0u; c < 4u; ++c) {
                    float v = p00[c] * w00 + p10[c] * w10 + p01[c] * w01 + p11[c] * w11;
                    dp[c] = static_cast<uint8_t>(std::clamp(static_cast<int>(v + 0.5f), 0, 255));
                }
            }
        }
        upload_ptr = resampled.data();
    }

    const uint32_t bw = tw / 4u;
    std::vector<uint8_t> bc_buf(static_cast<size_t>(bw) * bw * 16u);
    encode_image_dim_bc3(tw, upload_ptr, bc_buf.data());
    write_bc3_slice_immediate(ctx, target_tex, slot, 0u, tw, bc_buf.data());
    return 1u;
}

void fill_solid_bc3(std::vector<uint8_t> &buf, uint32_t dim, uint16_t c565) {
    const uint32_t bw = dim / 4u;
    const size_t n_blk = static_cast<size_t>(bw) * bw;
    buf.resize(n_blk * 16u);
    const uint8_t lo = static_cast<uint8_t>(c565 & 0xFFu);
    const uint8_t hi = static_cast<uint8_t>(c565 >> 8u);
    for (size_t bi = 0u; bi < n_blk; ++bi) {
        uint8_t *blk = buf.data() + bi * 16u;
        blk[0] = 0xFFu; blk[1] = 0xFFu;
        std::memset(blk + 2u, 0, 6u);
        blk[8] = lo; blk[9] = hi;
        blk[10] = lo; blk[11] = hi;
        std::memset(blk + 12u, 0, 4u);
    }
}

} // namespace

bool init_scene_texture_arrays(RhiContext &ctx) {
    auto &sc = *ctx.scene;
    auto make_array = [&](uint32_t dim, uint32_t layers, uint32_t mips, nvrhi::Format fmt, const char *name) {
        nvrhi::TextureDesc td;
        td.width = dim;
        td.height = dim;
        td.arraySize = layers;
        td.mipLevels = mips;
        td.format = fmt;
        td.dimension = nvrhi::TextureDimension::Texture2DArray;
        td.isShaderResource = true;
        td.initialState = nvrhi::ResourceStates::ShaderResource;
        td.keepInitialState = true;
        td.debugName = name;
        return ctx.device->createTexture(td);
    };

    sc.albedo_array     = make_array(TR_RHI_TEX_ARRAY_SIZE, TR_RHI_MAX_TEXTURES, 1u,                  nvrhi::Format::BC3_UNORM_SRGB, "AlbedoArray512");
    sc.normal_array     = make_array(TR_RHI_TEX_ARRAY_SIZE, TR_RHI_MAX_TEXTURES, 1u,                  nvrhi::Format::BC3_UNORM,      "NormalArray512");
    sc.pbr_albedo_array = make_array(TR_RHI_PBR_TEX_SIZE,   TR_RHI_PBR_LAYERS,   TR_RHI_PBR_MIPS,     nvrhi::Format::BC3_UNORM_SRGB, "PbrAlbedoArray1024");
    sc.pbr_normal_array = make_array(TR_RHI_PBR_TEX_SIZE,   TR_RHI_PBR_LAYERS,   TR_RHI_PBR_MIPS,     nvrhi::Format::BC3_UNORM,      "PbrNormalArray1024");
    sc.pbr_aux_array    = make_array(TR_RHI_PBR_AUX_SIZE,   TR_RHI_PBR_LAYERS,   TR_RHI_PBR_AUX_MIPS, nvrhi::Format::BC3_UNORM,      "PbrAuxArray512");
    if (!sc.albedo_array || !sc.normal_array || !sc.pbr_albedo_array || !sc.pbr_normal_array || !sc.pbr_aux_array) {
        return false;
    }

    // Populate Layer 0 neutral fallbacks across all 5 arrays in one command list batch
    std::vector<uint8_t> white_512, norm_512;
    fill_solid_bc3(white_512, TR_RHI_TEX_ARRAY_SIZE, 0xFFFFu);
    fill_solid_bc3(norm_512,  TR_RHI_TEX_ARRAY_SIZE, 0x841Fu); // (128, 128, 255, 255)

    // Precompute Layer 0 mip buffers for 1024/512 PBR arrays (solid white, flat normal, neutral ORM 0xFFE0)
    struct BankInit {
        nvrhi::ITexture *tex;
        uint32_t base_dim;
        uint32_t mips;
        uint16_t c565;
    };
    BankInit banks[3] = {
        { sc.pbr_albedo_array, TR_RHI_PBR_TEX_SIZE, TR_RHI_PBR_MIPS,     0xFFFFu },
        { sc.pbr_normal_array, TR_RHI_PBR_TEX_SIZE, TR_RHI_PBR_MIPS,     0x841Fu },
        { sc.pbr_aux_array,    TR_RHI_PBR_AUX_SIZE, TR_RHI_PBR_AUX_MIPS, 0xFFE0u },
    };

    std::vector<uint8_t> mip_buf;
    auto &cmd = sc.upload_cmd;
    cmd->open();
    cmd->writeTexture(sc.albedo_array, 0u, 0u, white_512.data(), (TR_RHI_TEX_ARRAY_SIZE / 4u) * 16u, 0u);
    cmd->writeTexture(sc.normal_array, 0u, 0u, norm_512.data(),  (TR_RHI_TEX_ARRAY_SIZE / 4u) * 16u, 0u);
    for (const auto &b : banks) {
        for (uint32_t m = 0u; m < b.mips; ++m) {
            uint32_t dim = b.base_dim >> m;
            fill_solid_bc3(mip_buf, dim, b.c565);
            cmd->writeTexture(b.tex, 0u, m, mip_buf.data(), (dim / 4u) * 16u, 0u);
        }
    }
    cmd->close();
    ctx.device->executeCommandList(cmd);
    ctx.device->waitForIdle();
    return true;
}

} // namespace threert_rhi

extern "C" {

uint32_t tr_rhi_upload_texture(
    uint64_t handle,
    uint32_t slot,
    uint32_t width,
    uint32_t height,
    const uint8_t *rgba,
    size_t rgba_len)
{
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    return threert_rhi::upload_rgba_layer_512(*ctx, ctx->scene->albedo_array, slot, width, height, rgba, rgba_len);
}

uint32_t tr_rhi_upload_normal_texture(
    uint64_t handle,
    uint32_t slot,
    uint32_t width,
    uint32_t height,
    const uint8_t *rgba,
    size_t rgba_len)
{
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    return threert_rhi::upload_rgba_layer_512(*ctx, ctx->scene->normal_array, slot, width, height, rgba, rgba_len);
}

uint32_t tr_rhi_upload_dds_texture(
    uint64_t handle,
    uint32_t slot,
    uint32_t is_normal,
    const uint8_t *dds_bytes,
    size_t dds_len)
{
    if (!handle || slot == 0u || slot >= TR_RHI_MAX_TEXTURES || !dds_bytes || dds_len < 128u) {
        return 0u;
    }
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    if (threert_rhi::rd_u32_le(dds_bytes, 0u) != 0x20534444u) return 0u; // "DDS "
    const uint32_t height = threert_rhi::rd_u32_le(dds_bytes, 12u);
    const uint32_t width  = threert_rhi::rd_u32_le(dds_bytes, 16u);
    if (width == 0u || height == 0u || width > 4096u || height > 4096u) return 0u;

    const uint32_t pf_flags = threert_rhi::rd_u32_le(dds_bytes, 80u);
    const uint32_t fourcc   = threert_rhi::rd_u32_le(dds_bytes, 84u);
    size_t data_off = 128u;
    uint32_t bc_kind = 0u; // 1=BC1, 3=BC3, 5=BC5

    if ((pf_flags & 4u) != 0u) {
        if (fourcc == 0x31545844u)      bc_kind = 1u; // DXT1
        else if (fourcc == 0x35545844u) bc_kind = 3u; // DXT5
        else if (fourcc == 0x32495441u) bc_kind = 5u; // ATI2 / BC5
        else if (fourcc == 0x30315844u) {             // DX10
            if (dds_len < 148u) return 0u;
            uint32_t dxgi = threert_rhi::rd_u32_le(dds_bytes, 128u);
            data_off = 148u;
            if (dxgi >= 70u && dxgi <= 72u)      bc_kind = 1u;
            else if (dxgi >= 76u && dxgi <= 78u) bc_kind = 3u;
            else if (dxgi >= 82u && dxgi <= 84u) bc_kind = 5u;
        }
    }
    if (bc_kind == 0u) return 0u;

    nvrhi::ITexture *target_tex = is_normal ? ctx->scene->normal_array.Get() : ctx->scene->albedo_array.Get();
    if (!target_tex) return 0u;

    const uint32_t bx = (width + 3u) / 4u;
    const uint32_t by = (height + 3u) / 4u;
    const size_t bsize = (bc_kind == 1u) ? 8u : 16u;
    const size_t src_bytes = static_cast<size_t>(bx) * by * bsize;
    if (dds_len < data_off + src_bytes) return 0u;
    const uint8_t *blocks = dds_bytes + data_off;

    // Fast Path #1: Zero-decode hardware DX12 BC3 pass-through for 512x512 DXT5/BC3!
    if (width == TR_RHI_TEX_ARRAY_SIZE && height == TR_RHI_TEX_ARRAY_SIZE && bc_kind == 3u) {
        threert_rhi::write_bc3_slice_immediate(*ctx, target_tex, slot, 0u, width, blocks);
        return 2u;
    }

    // Fast Path #2: Lossless BC1 -> BC3 wrap for 512x512 DXT1/BC1!
    if (width == TR_RHI_TEX_ARRAY_SIZE && height == TR_RHI_TEX_ARRAY_SIZE && bc_kind == 1u) {
        const size_t n_blocks = static_cast<size_t>(bx) * by;
        std::vector<uint8_t> bc3_buf(n_blocks * 16u);
        uint8_t tmp_rgba[64];
        for (size_t bi = 0u; bi < n_blocks; ++bi) {
            const uint8_t *sblk = blocks + bi * 8u;
            uint8_t *dblk = bc3_buf.data() + bi * 16u;
            uint16_t c0 = threert_rhi::rd_u16_le(sblk, 0u);
            uint16_t c1 = threert_rhi::rd_u16_le(sblk, 2u);
            if (c0 > c1) {
                dblk[0] = 0xFFu; dblk[1] = 0xFFu;
                std::memset(dblk + 2u, 0, 6u);
                std::memcpy(dblk + 8u, sblk, 8u);
            } else {
                threert_rhi::decode_bc1_block_rgba(sblk, tmp_rgba);
                threert_rhi::encode_block_4x4_bc3(tmp_rgba, dblk);
            }
        }
        threert_rhi::write_bc3_slice_immediate(*ctx, target_tex, slot, 0u, width, bc3_buf.data());
        return 2u;
    }

    // General Path: decode BC1/BC3/BC5 -> bilinear resample to 512x512 -> hardware BC3 upload
    std::vector<uint8_t> rgba(static_cast<size_t>(width) * height * 4u);
    uint8_t blk_out[64];
    for (uint32_t gy = 0u; gy < by; ++gy) {
        for (uint32_t gx = 0u; gx < bx; ++gx) {
            const uint8_t *sblk = blocks + (static_cast<size_t>(gy) * bx + gx) * bsize;
            if (bc_kind == 1u)      threert_rhi::decode_bc1_block_rgba(sblk, blk_out);
            else if (bc_kind == 3u) threert_rhi::decode_bc3_block_rgba(sblk, blk_out);
            else                    threert_rhi::decode_bc5_block_rgba(sblk, blk_out);
            for (uint32_t py = 0u; py < 4u; ++py) {
                uint32_t dy = gy * 4u + py;
                if (dy >= height) continue;
                for (uint32_t px = 0u; px < 4u; ++px) {
                    uint32_t dx = gx * 4u + px;
                    if (dx >= width) continue;
                    std::memcpy(rgba.data() + (static_cast<size_t>(dy) * width + dx) * 4u, blk_out + (py * 4u + px) * 4u, 4u);
                }
            }
        }
    }
    return threert_rhi::upload_rgba_layer_512(*ctx, target_tex, slot, width, height, rgba.data(), rgba.size());
}

uint32_t tr_rhi_upload_pbr_bc3_mips(
    uint64_t handle,
    uint32_t bank,
    uint32_t slot,
    uint32_t mip_count,
    const uint8_t *bc3_bytes,
    size_t bc3_len)
{
    if (!handle || bank > 2u || slot == 0u || slot >= TR_RHI_PBR_LAYERS || mip_count == 0u || !bc3_bytes) {
        return 0u;
    }
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    nvrhi::ITexture *target_tex = (bank == 0u) ? sc.pbr_albedo_array.Get()
                                : (bank == 1u) ? sc.pbr_normal_array.Get()
                                               : sc.pbr_aux_array.Get();
    if (!target_tex) return 0u;

    const uint32_t base_dim = (bank == 2u) ? TR_RHI_PBR_AUX_SIZE : TR_RHI_PBR_TEX_SIZE;
    const uint32_t max_mips = (bank == 2u) ? TR_RHI_PBR_AUX_MIPS : TR_RHI_PBR_MIPS;
    const uint32_t use_mips = std::min(mip_count, max_mips);

    // Validate full mip chain size upfront before recording command list
    size_t total_need = 0u;
    for (uint32_t m = 0u; m < use_mips; ++m) {
        uint32_t bw = (base_dim >> m) / 4u;
        total_need += static_cast<size_t>(bw) * bw * 16u;
    }
    if (total_need > bc3_len) return 0u;

    auto *cmd = threert_rhi::begin_upload_cmd(*ctx);
    size_t off = 0u;
    for (uint32_t m = 0u; m < use_mips; ++m) {
        uint32_t dim = base_dim >> m;
        uint32_t bw = dim / 4u;
        size_t need = static_cast<size_t>(bw) * bw * 16u;
        cmd->writeTexture(target_tex, slot, m, bc3_bytes + off, static_cast<size_t>(bw) * 16u, 0u);
        off += need;
    }
    threert_rhi::end_upload_cmd(*ctx);
    return 2u;
}

uint32_t tr_rhi_upload_pbr_rgba(
    uint64_t handle,
    uint32_t bank,
    uint32_t slot,
    uint32_t width,
    uint32_t height,
    const uint8_t *rgba,
    size_t rgba_len)
{
    if (!handle || bank > 2u || slot == 0u || slot >= TR_RHI_PBR_LAYERS ||
        width == 0u || height == 0u || width > 4096u || height > 4096u || !rgba) {
        return 0u;
    }
    if (rgba_len < static_cast<size_t>(width) * height * 4u) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    nvrhi::ITexture *target_tex = (bank == 0u) ? sc.pbr_albedo_array.Get()
                                : (bank == 1u) ? sc.pbr_normal_array.Get()
                                               : sc.pbr_aux_array.Get();
    if (!target_tex) return 0u;

    const uint32_t base_dim = (bank == 2u) ? TR_RHI_PBR_AUX_SIZE : TR_RHI_PBR_TEX_SIZE;
    const uint32_t mips = (bank == 2u) ? TR_RHI_PBR_AUX_MIPS : TR_RHI_PBR_MIPS;

    std::vector<uint8_t> cur(static_cast<size_t>(base_dim) * base_dim * 4u);
    if (width == base_dim && height == base_dim) {
        std::memcpy(cur.data(), rgba, cur.size());
    } else {
        const float sx = static_cast<float>(width) / static_cast<float>(base_dim);
        const float sy = static_cast<float>(height) / static_cast<float>(base_dim);
        for (uint32_t y = 0u; y < base_dim; ++y) {
            uint32_t sy0 = std::min(static_cast<uint32_t>(y * sy), height - 1u);
            for (uint32_t x = 0u; x < base_dim; ++x) {
                uint32_t sx0 = std::min(static_cast<uint32_t>(x * sx), width - 1u);
                std::memcpy(cur.data() + (static_cast<size_t>(y) * base_dim + x) * 4u,
                            rgba + (static_cast<size_t>(sy0) * width + sx0) * 4u, 4u);
            }
        }
    }

    std::vector<uint8_t> bc_buf(static_cast<size_t>(base_dim / 4u) * (base_dim / 4u) * 16u);
    auto *cmd = threert_rhi::begin_upload_cmd(*ctx);
    uint32_t dim = base_dim;
    for (uint32_t m = 0u; m < mips; ++m) {
        uint32_t bw = dim / 4u;
        threert_rhi::encode_image_dim_bc3(dim, cur.data(), bc_buf.data());
        cmd->writeTexture(target_tex, slot, m, bc_buf.data(), static_cast<size_t>(bw) * 16u, 0u);
        if (m + 1u < mips) {
            uint32_t ndim = dim >> 1u;
            for (uint32_t y = 0u; y < ndim; ++y) {
                for (uint32_t x = 0u; x < ndim; ++x) {
                    const uint8_t *p00 = cur.data() + (static_cast<size_t>(y * 2u) * dim + (x * 2u)) * 4u;
                    const uint8_t *p10 = p00 + 4u;
                    const uint8_t *p01 = cur.data() + (static_cast<size_t>(y * 2u + 1u) * dim + (x * 2u)) * 4u;
                    const uint8_t *p11 = p01 + 4u;
                    uint8_t *dp = cur.data() + (static_cast<size_t>(y) * ndim + x) * 4u;
                    for (uint32_t c = 0u; c < 4u; ++c) {
                        dp[c] = static_cast<uint8_t>((static_cast<uint32_t>(p00[c]) + p10[c] + p01[c] + p11[c] + 2u) >> 2u);
                    }
                }
            }
            dim = ndim;
        }
    }
    threert_rhi::end_upload_cmd(*ctx);
    return 1u;
}

} // extern "C"
