// Phase 11.4: Tier-2 Hardware Variable Rate Shading (VRS) Screen-Space Rate Image Generator
// Produces a per-tile R8_UINT shading-rate image preserving 1x1 full rate on center play area,
// high-contrast edges, and bright specular/emissive highlights while relaxing smooth outer
// periphery and high-velocity motion tiles to 2x1 / 1x2 / 2x2.
// Dual-compiled via DXC (-WX -O3) to DXIL and Vulkan 1.3 SPIR-V.

struct VrsPush {
    uint render_w;
    uint render_h;
    uint tile_size;
    uint vrs_mode;
};
#ifdef __spirv__
[[vk::push_constant]] VrsPush vrs_push;
#else
ConstantBuffer<VrsPush> vrs_push : register(b0);
#endif

Texture2D<float4> hdr_prev_tex : register(t0);
Texture2D<float2> motion_tex   : register(t1);
RWTexture2D<uint> vrs_rate_out : register(u0);

// D3D12_SHADING_RATE values (matches Vulkan VK_FRAGMENT_SHADING_RATE encoding on horizontal/vertical axes)
static const uint VRS_1X1 = 0x0u; // D3D12_SHADING_RATE_1X1
static const uint VRS_1X2 = 0x1u; // D3D12_SHADING_RATE_1X2
static const uint VRS_2X1 = 0x4u; // D3D12_SHADING_RATE_2X1
static const uint VRS_2X2 = 0x5u; // D3D12_SHADING_RATE_2X2

float vrs_luma(float3 c) {
    float l = dot(max(c, 0.0), float3(0.2126, 0.7152, 0.0722));
    return l / (1.0 + l);
}

[numthreads(8, 8, 1)]
void cs_vrs_rate_image(uint3 dtid : SV_DispatchThreadID) {
    uint ts = max(vrs_push.tile_size, 8u);
    uint tw = (vrs_push.render_w + ts - 1u) / ts;
    uint th = (vrs_push.render_h + ts - 1u) / ts;
    if (dtid.x >= tw || dtid.y >= th) return;

    if (vrs_push.vrs_mode == 0u) {
        vrs_rate_out[dtid.xy] = VRS_1X1;
        return;
    }

    uint2 base_px = dtid.xy * ts;
    uint2 max_px  = uint2(max(vrs_push.render_w, 1u) - 1u, max(vrs_push.render_h, 1u) - 1u);

    // Preserve 1x1 full shading rate across the central tactical focal area
    float2 tile_uv = (float2(base_px) + float(ts) * 0.5) / float2(float(max(vrs_push.render_w, 1u)), float(max(vrs_push.render_h, 1u)));
    float2 d_ctr = (tile_uv - 0.5) * float2(1.0, 1.15);
    float rad = length(d_ctr);

    // 4-point cross sample inside the tile for fast horizontal/vertical contrast & velocity estimation
    uint q1 = ts / 4u;
    uint q3 = (ts * 3u) / 4u;
    uint2 p00 = min(base_px + uint2(q1, q1), max_px);
    uint2 p10 = min(base_px + uint2(q3, q1), max_px);
    uint2 p01 = min(base_px + uint2(q1, q3), max_px);
    uint2 p11 = min(base_px + uint2(q3, q3), max_px);

    float3 c00 = hdr_prev_tex.Load(int3(p00, 0)).rgb;
    float3 c10 = hdr_prev_tex.Load(int3(p10, 0)).rgb;
    float3 c01 = hdr_prev_tex.Load(int3(p01, 0)).rgb;
    float3 c11 = hdr_prev_tex.Load(int3(p11, 0)).rgb;

    float l00 = vrs_luma(c00);
    float l10 = vrs_luma(c10);
    float l01 = vrs_luma(c01);
    float l11 = vrs_luma(c11);

    float grad_x = max(abs(l10 - l00), abs(l11 - l01));
    float grad_y = max(abs(l01 - l00), abs(l11 - l10));
    float max_hdr = max(max(dot(c00, 0.333), dot(c10, 0.333)), max(dot(c01, 0.333), dot(c11, 0.333)));

    float2 mv = motion_tex.Load(int3(min(base_px + uint2(ts / 2u, ts / 2u), max_px), 0));
    float mv_px = length(mv * float2(float(vrs_push.render_w), float(vrs_push.render_h)));

    // Keep sharp highlights, strong contrast edges, and core screen center at full 1x1
    uint rate = VRS_1X1;
    if (max_hdr > 1.35) {
        rate = VRS_1X1;
    } else if (mv_px > 10.0 && max(grad_x, grad_y) < 0.14) {
        rate = VRS_2X2;
    } else if (rad >= 0.44) {
        bool coarse_x = (grad_x < 0.045);
        bool coarse_y = (grad_y < 0.045);
        if (coarse_x && coarse_y && rad >= 0.56) {
            rate = VRS_2X2;
        } else if (coarse_x) {
            rate = VRS_2X1;
        } else if (coarse_y) {
            rate = VRS_1X2;
        }
    } else if (rad >= 0.32 && max(grad_x, grad_y) < 0.025) {
        rate = (grad_x <= grad_y) ? VRS_2X1 : VRS_1X2;
    }

    vrs_rate_out[dtid.xy] = rate;
}
