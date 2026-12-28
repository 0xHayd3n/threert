// Phase 2: Conservative MAX-Depth Hierarchical-Z (Hi-Z) Pyramid Builder (SM 6.6)
// Dual-compiled via DXC to DXIL and Vulkan 1.3 SPIR-V.
// Depth buffer uses standard [0, 1] near-to-far (LessEqual), so MAX depth is conservatively
// furthest: an object with nearest depth > hiz_max is guaranteed occluded.
#include "common.hlsli"

cbuffer HizCB : register(b0) {
    uint src_w;
    uint src_h;
    uint dst_w;
    uint dst_h;
};

Texture2D<float>   src_depth : register(t0);
RWTexture2D<float> dst_hiz   : register(u0);

float sample_src_clamped(uint x, uint y) {
    uint cx = min(x, max(src_w, 1u) - 1u);
    uint cy = min(y, max(src_h, 1u) - 1u);
    return src_depth.Load(int3(int(cx), int(cy), 0));
}

void reduce_max_2x2(uint2 dst_xy) {
    if (dst_xy.x >= dst_w || dst_xy.y >= dst_h) return;

    uint sx = dst_xy.x * 2u;
    uint sy = dst_xy.y * 2u;
    float d0 = sample_src_clamped(sx,      sy);
    float d1 = sample_src_clamped(sx + 1u, sy);
    float d2 = sample_src_clamped(sx,      sy + 1u);
    float d3 = sample_src_clamped(sx + 1u, sy + 1u);
    float m = max(max(d0, d1), max(d2, d3));

    // Conservative extra taps when source width/height is odd (last texel covers 3 columns/rows)
    bool extra_x = ((src_w & 1u) != 0u) && (dst_xy.x + 1u == dst_w) && (sx + 2u < src_w);
    bool extra_y = ((src_h & 1u) != 0u) && (dst_xy.y + 1u == dst_h) && (sy + 2u < src_h);
    if (extra_x) {
        m = max(m, max(sample_src_clamped(sx + 2u, sy), sample_src_clamped(sx + 2u, sy + 1u)));
    }
    if (extra_y) {
        m = max(m, max(sample_src_clamped(sx, sy + 2u), sample_src_clamped(sx + 1u, sy + 2u)));
    }
    if (extra_x && extra_y) {
        m = max(m, sample_src_clamped(sx + 2u, sy + 2u));
    }

    dst_hiz[dst_xy] = m;
}

[numthreads(8, 8, 1)]
void cs_hiz_mip0(uint3 gid : SV_DispatchThreadID) {
    reduce_max_2x2(gid.xy);
}

[numthreads(8, 8, 1)]
void cs_hiz_down(uint3 gid : SV_DispatchThreadID) {
    reduce_max_2x2(gid.xy);
}
