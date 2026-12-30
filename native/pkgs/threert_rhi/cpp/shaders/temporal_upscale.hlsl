// Phase 3: Linear Depth Prep, AAA Temporal Super Resolution (TAAU) & Robust Contrast-Adaptive Sharpening (RCAS)
// Dual-compiled via DXC SM 6.6 (-WX -O3) to DXIL (D3D12) and Vulkan 1.3 SPIR-V.
#include "common.hlsli"

cbuffer SceneCB : register(b0) {
    SceneParams scene;
};

cbuffer UpscaleCB : register(b1) {
    uint  render_w;
    uint  render_h;
    uint  display_w;
    uint  display_h;
    float jitter_x;
    float jitter_y;
    float sharpness;
    uint  reset_flag;
};

// ============================================================================
// Kernel 1: Hardware D32 -> Linear View-Space Depth (R32_FLOAT)
// ============================================================================
Texture2D<float>   in_depth_lin  : register(t0);
RWTexture2D<float> out_lin_depth : register(u0);

[numthreads(8, 8, 1)]
void cs_linear_depth(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= render_w || tid.y >= render_h) return;
    float d = in_depth_lin.Load(int3(int2(tid.xy), 0));
    float z_near = max(scene.camera_params.x, 0.01);
    float z_far  = max(scene.camera_params.y, z_near + 1.0);
    float lin = (d >= 0.99998) ? z_far : linearize_depth_zo(d, z_near, z_far);
    out_lin_depth[tid.xy] = lin;
}

// ============================================================================
// Kernel 2: Temporal Super Resolution (TAAU) — 5-Tap Catmull-Rom + YCoCg Variance Clip + Closest-Depth MV Dilation
// ============================================================================
Texture2D<float4>   taau_curr_hdr  : register(t0);
Texture2D<float>    taau_depth     : register(t1);
Texture2D<float2>   taau_mv        : register(t2);
Texture2D<float>    taau_reactive  : register(t3);
Texture2D<float4>   taau_history   : register(t4);
SamplerState        taau_lin_samp  : register(s0);
RWTexture2D<float4> taau_out_hdr   : register(u0);

float3 rgb_to_ycocg(float3 c) {
    float co = c.r - c.b;
    float t  = c.b + co * 0.5;
    float cg = c.g - t;
    float y  = t + cg * 0.5;
    return float3(y, co, cg);
}

float3 ycocg_to_rgb(float3 ycc) {
    float t = ycc.x - ycc.z * 0.5;
    float g = ycc.z + t;
    float b = t - ycc.y * 0.5;
    float r = b + ycc.y;
    return max(float3(r, g, b), float3(0.0, 0.0, 0.0));
}

// Karis reversible luminance compression so bright HDR sparks / energy bolts never corrupt temporal weights.
float3 hdr_compress(float3 c) {
    float lum = max(c.r, max(c.g, c.b));
    return c / (1.0 + lum);
}

float3 hdr_decompress(float3 c) {
    float lum = max(c.r, max(c.g, c.b));
    return c / max(1.0 - lum, 1e-4);
}

float3 clip_aabb(float3 aabb_min, float3 aabb_max, float3 prev_sample) {
    float3 center = 0.5 * (aabb_max + aabb_min);
    float3 ext    = max(0.5 * (aabb_max - aabb_min), float3(1e-5, 1e-5, 1e-5));
    float3 v_clip = prev_sample - center;
    float3 v_unit = v_clip / ext;
    float3 a_unit = abs(v_unit);
    float ma = max(a_unit.x, max(a_unit.y, a_unit.z));
    if (ma > 1.0) {
        return center + v_clip / ma;
    }
    return prev_sample;
}

// Sharp 5-tap Catmull-Rom bicubic history lookup (eliminates classic bilinear TAA blur!).
float3 sample_history_catmull_rom(float2 uv, float2 tex_size) {
    float2 sample_pos = uv * tex_size;
    float2 tc1 = floor(sample_pos - 0.5) + 0.5;
    float2 f = sample_pos - tc1;
    float2 f2 = f * f;
    float2 f3 = f2 * f;

    float2 w0 = f2 - 0.5 * (f3 + f);
    float2 w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
    float2 w3 = 0.5 * (f3 - f2);
    float2 w2 = 1.0 - w0 - w1 - w3;

    float2 w12 = w1 + w2;
    float2 inv_sz = 1.0 / tex_size;
    float2 tc0  = (tc1 - 1.0) * inv_sz;
    float2 tc3  = (tc1 + 2.0) * inv_sz;
    float2 tc12 = (tc1 + w2 / max(w12, float2(1e-5, 1e-5))) * inv_sz;

    float3 s0 = hdr_compress(safe_hdr3(taau_history.SampleLevel(taau_lin_samp, float2(tc12.x, tc0.y),  0.0).rgb, 64.0));
    float3 s1 = hdr_compress(safe_hdr3(taau_history.SampleLevel(taau_lin_samp, float2(tc0.x,  tc12.y), 0.0).rgb, 64.0));
    float3 s2 = hdr_compress(safe_hdr3(taau_history.SampleLevel(taau_lin_samp, float2(tc12.x, tc12.y), 0.0).rgb, 64.0));
    float3 s3 = hdr_compress(safe_hdr3(taau_history.SampleLevel(taau_lin_samp, float2(tc3.x,  tc12.y), 0.0).rgb, 64.0));
    float3 s4 = hdr_compress(safe_hdr3(taau_history.SampleLevel(taau_lin_samp, float2(tc12.x, tc3.y),  0.0).rgb, 64.0));

    float cw0 = w12.x * w0.y;
    float cw1 = w0.x  * w12.y;
    float cw2 = w12.x * w12.y;
    float cw3 = w3.x  * w12.y;
    float cw4 = w12.x * w3.y;
    float sum_w = max(cw0 + cw1 + cw2 + cw3 + cw4, 1e-5);
    float3 res = (s0 * cw0 + s1 * cw1 + s2 * cw2 + s3 * cw3 + s4 * cw4) / sum_w;
    return max(res, float3(0.0, 0.0, 0.0));
}

groupshared float3 taau_color_tile[100];
groupshared float  taau_depth_tile[100];
groupshared float  taau_react_tile[100];

struct TaauNeighborhood {
    float3 m1, m2, c_min, c_max;
    float3 spatial_accum;
    float spatial_wsum;
    int2 best_coord;
    float max_reactive;
};

TaauNeighborhood gather_taau(float2 r_pos, int2 r_center, int2 tile_center, bool use_tile) {
    int2 hi = int2(render_w, render_h) - 1;
    // 1. 3x3 neighborhood stats in compressed YCoCg + closest-depth velocity dilation + Lanczos-like spatial reconstruction
    float3 m1 = float3(0.0, 0.0, 0.0);
    float3 m2 = float3(0.0, 0.0, 0.0);
    float3 c_min = float3( 1e9,  1e9,  1e9);
    float3 c_max = float3(-1e9, -1e9, -1e9);
    float3 spatial_accum = float3(0.0, 0.0, 0.0);
    float  spatial_wsum  = 0.0;

    float best_depth = 1e9;
    int2  best_coord = r_center;
    float max_reactive = 0.0;

    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            // Keep the clamped render coordinate for both Gaussian weights and MV dilation.
            int2 p = clamp(r_center + int2(dx, dy), 0, hi);
            float3 comp;
            float d, react;
            if (use_tile) {
                int tap = (tile_center.y + dy) * 10 + tile_center.x + dx;
                comp = taau_color_tile[tap];
                d = taau_depth_tile[tap];
                react = taau_react_tile[tap];
            } else {
                comp = hdr_compress(safe_hdr3(taau_curr_hdr.Load(int3(p, 0)).rgb, 64.0));
                d = taau_depth.Load(int3(p, 0));
                react = taau_reactive.Load(int3(p, 0));
            }
            float3 ycc   = rgb_to_ycocg(comp);
            m1 += ycc;
            m2 += ycc * ycc;
            c_min = min(c_min, ycc);
            c_max = max(c_max, ycc);

            // Sub-pixel jitter-compensated Gaussian/Blackman-Harris spatial upsample kernel
            // Geometry at unjittered p_un lands at render pixel p_un - jitter, so render pixel p sampled p + jitter!
            float2 sample_unjit = float2(p) + float2(jitter_x, jitter_y);
            float2 delta = sample_unjit - r_pos;
            float d2 = dot(delta, delta);
            float w = exp(-2.25 * d2);
            spatial_accum += comp * w;
            spatial_wsum  += w;

            if (d < best_depth) {
                best_depth = d;
                best_coord = p;
            }
            max_reactive = max(max_reactive, react);
        }
    }

    TaauNeighborhood result = { m1, m2, c_min, c_max, spatial_accum, spatial_wsum, best_coord, max_reactive };
    return result;
}

[numthreads(8, 8, 1)]
void cs_taau(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint lane : SV_GroupIndex) {
    float2 disp_sz = float2(float(display_w), float(display_h));
    float2 rend_sz = float2(float(render_w),  float(render_h));
    int2 hi = int2(render_w, render_h) - 1;
    bool tiled = render_w <= display_w && render_h <= display_h;
    int2 base_r = 0;
    if (tiled) {
        // The eight display samples span at most eight render texels per axis.
        float2 first_uv = (float2(gid.xy * 8u) + 0.5) / disp_sz;
        int2 r_min = clamp(int2(floor(first_uv * rend_sz)), 0, hi);
        base_r = r_min - 1;
        for (uint i = lane; i < 100u; i += 64u) {
            int2 p = clamp(base_r + int2(i % 10u, i / 10u), 0, hi);
            taau_color_tile[i] = hdr_compress(safe_hdr3(taau_curr_hdr.Load(int3(p, 0)).rgb, 64.0));
            taau_depth_tile[i] = taau_depth.Load(int3(p, 0));
            taau_react_tile[i] = taau_reactive.Load(int3(p, 0));
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid.x >= display_w || tid.y >= display_h) return;

    // Map display pixel to render pixel space (unjittered sample center)
    float2 uv = (float2(tid.xy) + 0.5) / disp_sz;
    float2 r_pos = uv * rend_sz - 0.5;
    int2 r_center = clamp(int2(floor(r_pos + 0.5)), 0, hi);
    int2 tile_center = r_center - base_r;
    // Specialize once per pixel, not once per tap. Downscaling and out-of-halo rounding use direct loads.
    TaauNeighborhood n;
    [branch] if (tiled && all(tile_center >= 1) && all(tile_center <= 8)) {
        n = gather_taau(r_pos, r_center, tile_center, true);
    } else {
        n = gather_taau(r_pos, r_center, tile_center, false);
    }
    float3 curr_comp = (n.spatial_wsum > 1e-5)
        ? (n.spatial_accum / n.spatial_wsum)
        : hdr_compress(safe_hdr3(taau_curr_hdr.SampleLevel(taau_lin_samp, uv, 0.0).rgb, 64.0));

    if (reset_flag != 0u) {
        taau_out_hdr[tid.xy] = float4(safe_hdr3(hdr_decompress(curr_comp), 64.0), 1.0);
        return;
    }

    // 2. Reproject history via closest-depth dilated motion vector (prev_uv = curr_uv + mv)
    float2 mv = taau_mv.Load(int3(n.best_coord, 0));
    float2 prev_uv = uv + mv;
    bool offscreen = (prev_uv.x < 0.0 || prev_uv.x > 1.0 || prev_uv.y < 0.0 || prev_uv.y > 1.0);

    float3 prev_comp = offscreen ? curr_comp : sample_history_catmull_rom(prev_uv, disp_sz);

    // 3. YCoCg variance clipping (tightens automatically on reactive VFX/thrusters & fast motion -> zero ghosting!)
    float3 mean = n.m1 * (1.0 / 9.0);
    float3 var  = max(n.m2 * (1.0 / 9.0) - mean * mean, float3(0.0, 0.0, 0.0));
    float3 sigma = sqrt(var);
    float mv_px = length(mv * disp_sz);
    float gamma = lerp(1.20, 0.72, saturate(n.max_reactive * 0.85 + saturate(mv_px * 0.03) * 0.35));
    float3 box_min = max(n.c_min, mean - sigma * gamma);
    float3 box_max = min(n.c_max, mean + sigma * gamma);

    float3 prev_ycc = rgb_to_ycocg(prev_comp);
    float3 clipped_ycc = clip_aabb(box_min, box_max, prev_ycc);
    float3 clipped_comp = ycocg_to_rgb(clipped_ycc);

    // 4. Adaptive temporal accumulation weight (upscaling ratio aware + reactive VFX mask + disocclusion boost)
    float scale_ratio = max(disp_sz.x / max(rend_sz.x, 1.0), 1.0);
    float base_alpha = clamp(0.11 / scale_ratio, 0.055, 0.14);
    float clip_dist = length(prev_ycc - clipped_ycc);
    float disocc = smoothstep(0.02, 0.18, clip_dist) * 0.25;
    float alpha = offscreen ? 1.0 : saturate(max(base_alpha + disocc, n.max_reactive * 0.82));

    float3 resolved_comp = lerp(clipped_comp, curr_comp, alpha);
    float3 resolved_hdr = safe_hdr3(hdr_decompress(resolved_comp), 64.0);
    taau_out_hdr[tid.xy] = float4(resolved_hdr, 1.0);
}

// ============================================================================
// Kernel 3: FidelityFX-Style RCAS (Robust Contrast-Adaptive Sharpening in HDR Space)
// ============================================================================
Texture2D<float4>   rcas_in_hdr  : register(t0);
RWTexture2D<float4> rcas_out_hdr : register(u0);

[numthreads(8, 8, 1)]
void cs_rcas(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= display_w || tid.y >= display_h) return;

    int2 p = int2(tid.xy);
    int2 hi = int2(int(display_w) - 1, int(display_h) - 1);

    float3 e = safe_hdr3(rcas_in_hdr.Load(int3(p, 0)).rgb, 64.0);
    float sh = saturate(sharpness);
    if (sh <= 0.005) {
        rcas_out_hdr[tid.xy] = float4(e, 1.0);
        return;
    }

    float3 b = safe_hdr3(rcas_in_hdr.Load(int3(clamp(p + int2( 0, -1), int2(0, 0), hi), 0)).rgb, 64.0);
    float3 d = safe_hdr3(rcas_in_hdr.Load(int3(clamp(p + int2(-1,  0), int2(0, 0), hi), 0)).rgb, 64.0);
    float3 f = safe_hdr3(rcas_in_hdr.Load(int3(clamp(p + int2( 1,  0), int2(0, 0), hi), 0)).rgb, 64.0);
    float3 h = safe_hdr3(rcas_in_hdr.Load(int3(clamp(p + int2( 0,  1), int2(0, 0), hi), 0)).rgb, 64.0);

    // Work in compressed perceptual domain so RCAS preserves highlight dynamic range without ringing
    float3 ce = hdr_compress(e);
    float3 cb = hdr_compress(b);
    float3 cd = hdr_compress(d);
    float3 cf = hdr_compress(f);
    float3 ch = hdr_compress(h);

    float3 mn4 = min(min(cb, cd), min(cf, ch));
    float3 mx4 = max(max(cb, cd), max(cf, ch));
    float3 mn5 = min(mn4, ce);
    float3 mx5 = max(mx4, ce);

    // Compute anti-ringing negative lobe weight per RCAS formulation
    float3 hit_min = mn5 / max(4.0 * mx4, float3(1e-4, 1e-4, 1e-4));
    float3 hit_max = (1.0 - mx5) / max(4.0 * mn4 - 4.0, float3(-4.0, -4.0, -4.0));
    float3 lobe_rgb = max(-hit_min, hit_max);
    float lobe = max(-0.1875, min(max(lobe_rgb.r, max(lobe_rgb.g, lobe_rgb.b)), 0.0)) * sh;

    float3 out_c = (lobe * (cb + cd + cf + ch) + ce) / max(4.0 * lobe + 1.0, 1e-4);
    out_c = clamp(out_c, mn5 * 0.92, mx5 * 1.08);
    rcas_out_hdr[tid.xy] = float4(safe_hdr3(hdr_decompress(max(out_c, float3(0.0, 0.0, 0.0))), 64.0), 1.0);
}
