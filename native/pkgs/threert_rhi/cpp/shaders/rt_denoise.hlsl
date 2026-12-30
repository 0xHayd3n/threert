// Phase 5: NRD / SVGF-Architecture Spatiotemporal Motion-Vector Denoiser & Edge-Stopping A-Trous
// Filter for DXR 1.1 / Vulkan RayQuery Reflections, Soft Area-Light Shadows & Hybrid RTGI.
// Dual-compiled via DXC (-WX -O3) to DXIL (cs_6_6) and Vulkan 1.3 SPIR-V.
#include "common.hlsli"

cbuffer SceneCB : register(b0) {
    SceneParams scene;
};

cbuffer RtCB : register(b1) {
    RtParams rtp;
};

// ============================================================================
// Pass RT-2: Temporal Reprojection + Disocclusion Rejection + 3x3 Variance Clamp
// ============================================================================
Texture2D<float4>   rt_raw_in      : register(t0);
Texture2D<float4>   rt_hist_prev   : register(t1);
Texture2D<float2>   motion_tex     : register(t2);
Texture2D<float>    lin_depth_tex  : register(t3);
Texture2D<float4>   gbuf_nrm_tex   : register(t4);
Texture2D<float>    prev_depth_tex : register(t5);
Texture2D<float4>   rt_gi_raw_in   : register(t6);
Texture2D<float4>   rt_gi_prev     : register(t7);
SamplerState        lin_samp       : register(s0);

RWTexture2D<float4> rt_temp_out    : register(u0); // rgb = refl, a = soft shadow
RWTexture2D<float>  rt_depth_out   : register(u1); // trace-res linear depth history
RWTexture2D<float4> rt_gi_temp_out : register(u2); // rgb = denoised RTGI, a = hist weight

// Clamp in trace space first: an odd full-resolution extent need not be twice the trace extent.
uint2 rt_full_pixel(int2 q) {
    uint2 hi = max(uint2(rtp.rt_aux.w, rtp.rt_aux2.x), 1u) - 1u;
    return (rtp.rt_flags.x & 8u) != 0u ? min(uint2(q) * 2u, hi) : min(uint2(q), hi);
}

groupshared float4 temp_raw[100];
groupshared float4 temp_gi[100];
groupshared float  temp_depth[100];
groupshared float2 temp_nrm[100];

[numthreads(8, 8, 1)]
void cs_rt_temporal(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID,
                    uint3 gtid : SV_GroupThreadID, uint lane : SV_GroupIndex) {
    uint tw = rtp.rt_flags.y;
    uint th = rtp.rt_flags.z;
    int2 origin = int2(gid.xy) * 8 - 1;
    for (uint i = lane; i < 100u; i += 64u) {
        int2 p = clamp(origin + int2(i % 10u, i / 10u), 0, int2(tw, th) - 1);
        uint2 fp = rt_full_pixel(p);
        temp_raw[i] = rt_raw_in.Load(int3(p, 0));
        temp_gi[i] = rt_gi_raw_in.Load(int3(p, 0));
        temp_depth[i] = lin_depth_tex.Load(int3(fp, 0));
        temp_nrm[i] = gbuf_nrm_tex.Load(int3(fp, 0)).xy;
    }
    GroupMemoryBarrierWithGroupSync();
    if (dtid.x >= tw || dtid.y >= th) return;

    int center = int(gtid.y) * 10 + int(gtid.x) + 11;
    float curr_z = temp_depth[center];
    float4 curr_raw = temp_raw[center];
    float4 curr_gi  = temp_gi[center];
    rt_depth_out[dtid.xy] = curr_z;

    bool cb_skipped      = (curr_raw.r < -0.5);
    bool cb_shad_skipped = (curr_raw.a < -0.5);

    // Compute 3x3 local mean & std-dev for firefly-free neighborhood clamping + 4-neighbor bilateral checkerboard fill
    float3 m1_rgb = float3(0.0, 0.0, 0.0);
    float3 m2_rgb = float3(0.0, 0.0, 0.0);
    float  m_rgb_cnt = 0.0;
    float  m1_a = 0.0;
    float  m2_a = 0.0;
    float  m_a_cnt = 0.0;
    float4 g1 = float4(0.0, 0.0, 0.0, 0.0);
    float4 g2 = float4(0.0, 0.0, 0.0, 0.0);

    float3 cb_fill_sum = float3(0.0, 0.0, 0.0);
    float  cb_fill_w   = 0.0;
    float  cb_shad_sum = 0.0;
    float  cb_shad_w   = 0.0;
    bool   need_cb_nrm = cb_skipped || cb_shad_skipped;
    float3 n_c = need_cb_nrm ? oct_decode(temp_nrm[center]) : float3(0.0, 1.0, 0.0);

    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            int tap = center + dy * 10 + dx;
            float4 s = temp_raw[tap];
            bool is_orth = (abs(dx) + abs(dy) == 1);
            float w4 = 0.0;
            if (need_cb_nrm && is_orth && (s.r >= -0.5 || s.a >= -0.5)) {
                float pz = temp_depth[tap];
                float3 pn = oct_decode(temp_nrm[tap]);
                float wz = exp(-abs(curr_z - pz) / max(curr_z * 0.05, 0.12));
                float wn = pow(max(dot(n_c, pn), 0.0), 16.0);
                w4 = max(wz * wn, 1e-4);
            }
            if (s.r >= -0.5) {
                m1_rgb += s.rgb;
                m2_rgb += s.rgb * s.rgb;
                m_rgb_cnt += 1.0;
                if (cb_skipped && is_orth) {
                    cb_fill_sum += s.rgb * w4;
                    cb_fill_w += w4;
                }
            }
            if (s.a >= -0.5) {
                m1_a += s.a;
                m2_a += s.a * s.a;
                m_a_cnt += 1.0;
                if (cb_shad_skipped && is_orth) {
                    cb_shad_sum += s.a * w4;
                    cb_shad_w += w4;
                }
            }
            float4 sg = temp_gi[tap];
            g1 += sg;
            g2 += sg * sg;
        }
    }
    float inv_rgb = (m_rgb_cnt > 0.5) ? (1.0 / m_rgb_cnt) : 1.0;
    float inv_a   = (m_a_cnt > 0.5) ? (1.0 / m_a_cnt) : 1.0;
    m1_rgb *= inv_rgb;
    m2_rgb *= inv_rgb;
    m1_a   *= inv_a;
    m2_a   *= inv_a;
    if (m_a_cnt < 0.5) { m1_a = 1.0; m2_a = 1.0; }
    float3 cb_spatial_rgb = (cb_fill_w > 1e-4) ? (cb_fill_sum / cb_fill_w) : m1_rgb;
    float  cb_spatial_a   = (cb_shad_w > 1e-4) ? (cb_shad_sum / cb_shad_w) : m1_a;
    if (cb_skipped) {
        curr_raw.rgb = cb_spatial_rgb;
    }
    if (cb_shad_skipped) {
        curr_raw.a = cb_spatial_a;
    }

    bool reset = (rtp.rt_aux.y != 0u) || (scene.temporal_meta.w != 0u);
    if (reset) {
        rt_temp_out[dtid.xy]    = float4(safe_hdr3(curr_raw.rgb, 24.0), saturate(curr_raw.a));
        rt_gi_temp_out[dtid.xy] = curr_gi;
        return;
    }

    float4 m1 = float4(m1_rgb, m1_a);
    float4 m2 = float4(m2_rgb, m2_a);
    float4 sigma = sqrt(max(m2 - m1 * m1, float4(0.0, 0.0, 0.0, 0.0)));
    float4 box_min = max(m1 - sigma * 1.85, float4(0.0, 0.0, 0.0, 0.0));
    float4 box_max = m1 + sigma * 1.85;

    g1 *= (1.0 / 9.0);
    g2 *= (1.0 / 9.0);
    float4 gsig = sqrt(max(g2 - g1 * g1, float4(0.0, 0.0, 0.0, 0.0)));

    float2 uv = (float2(dtid.xy) + 0.5) / float2(float(tw), float(th));
    float2 mv = motion_tex.SampleLevel(lin_samp, uv, 0.0);
    float2 prev_uv = uv + mv;

    float alpha = clamp(rtp.rt_denoise.z, 0.05, 0.50);
    float4 result = curr_raw;
    float4 gi_res = curr_gi;

    if (prev_uv.x > 0.002 && prev_uv.x < 0.998 && prev_uv.y > 0.002 && prev_uv.y < 0.998) {
        float prev_z = prev_depth_tex.SampleLevel(lin_samp, prev_uv, 0.0);
        float rel_dz = abs(curr_z - prev_z) / max(curr_z, 0.25);
        if (rel_dz < 0.08) {
            float4 hist = rt_hist_prev.SampleLevel(lin_samp, prev_uv, 0.0);
            float4 hist_clamped = clamp(hist, box_min, box_max);
            float4 g_hist = clamp(rt_gi_prev.SampleLevel(lin_samp, prev_uv, 0.0), max(g1 - gsig * 2.0, 0.0), g1 + gsig * 2.0);
            float disocc_boost = saturate(rel_dz * 10.0) * 0.45;
            float a = clamp(alpha + disocc_boost, 0.06, 0.75);
            // Checkerboard alternate-frame pixels favor exact 1-frame temporal history + gentle bilateral spatial fill
            float a_rgb  = cb_skipped      ? clamp(0.14 + disocc_boost * 0.65, 0.14, 0.75) : a;
            float a_shad = cb_shad_skipped ? clamp(0.16 + disocc_boost * 0.65, 0.16, 0.75) : a;
            result = float4(lerp(hist_clamped.rgb, curr_raw.rgb, a_rgb), lerp(hist_clamped.a, curr_raw.a, a_shad));
            gi_res = lerp(g_hist, curr_gi, a);
        }
    }

    rt_temp_out[dtid.xy]    = float4(safe_hdr3(result.rgb, 24.0), saturate(result.a));
    rt_gi_temp_out[dtid.xy] = float4(safe_hdr3(gi_res.rgb, 8.0), saturate(gi_res.a));
}

// ============================================================================
// Pass RT-3: Edge-Stopping 5x5 A-Trous Wavelet Denoiser (Reflections + Shadows)
// ============================================================================
Texture2D<float4>   at_in         : register(t0);
Texture2D<float>    at_depth_tex  : register(t1);
Texture2D<float4>   at_nrm_tex    : register(t2);
RWTexture2D<float4> at_out        : register(u0);

groupshared float4 at_color[16][16];
groupshared float  at_depth[16][16];
groupshared float4 at_nrm[16][16];

// DXC specializes the tiled/direct paths at the call sites, not per tap.
void atrous_tap(int2 p, bool tiled, out float4 color, out float depth, out float4 nrm) {
    if (tiled) {
        color = at_color[p.y][p.x];
        depth = at_depth[p.y][p.x];
        nrm = at_nrm[p.y][p.x];
    } else {
        int2 q = clamp(p, 0, int2(rtp.rt_flags.yz) - 1);
        uint2 fq = rt_full_pixel(q);
        color = at_in.Load(int3(q, 0));
        depth = at_depth_tex.Load(int3(fq, 0));
        nrm = at_nrm_tex.Load(int3(fq, 0));
    }
}

float4 filter_atrous(int2 c, int step_sz, bool tiled) {
    float4 center, gn_c;
    float z_c;
    atrous_tap(c, tiled, center, z_c, gn_c);
    float3 n_c = oct_decode(gn_c.xy);
    float  r_c = saturate(gn_c.z);

    // Preserve mirror-sharp reflections on ultra-smooth obsidian/water/chrome while smoothing rough armor & shadows!
    float refl_kern_scale = smoothstep(0.06, 0.28, r_c);

    static const float kW[3] = { 0.375, 0.25, 0.0625 };

    float3 sum_refl = center.rgb;
    float  w_refl   = 1.0;
    float  sum_sh   = center.a;
    float  w_sh     = 1.0;

    [unroll]
    for (int dy = -2; dy <= 2; ++dy) {
        [unroll]
        for (int dx = -2; dx <= 2; ++dx) {
            if (dx == 0 && dy == 0) continue;
            float4 s, gn_q;
            float z_q;
            atrous_tap(c + int2(dx, dy) * step_sz, tiled, s, z_q, gn_q);
            float3 n_q = oct_decode(gn_q.xy);

            float kw = kW[abs(dx)] * kW[abs(dy)];
            float w_z = exp(-abs(z_c - z_q) / max(z_c * 0.035, 0.08));
            float w_n = pow(max(dot(n_c, n_q), 0.0), 28.0);
            float w_r = exp(-abs(r_c - saturate(gn_q.z)) * 8.0);
            float edge = kw * w_z * w_n;

            float wr = edge * w_r * refl_kern_scale;
            sum_refl += s.rgb * wr;
            w_refl   += wr;

            sum_sh += s.a * edge;
            w_sh   += edge;
        }
    }

    return float4(safe_hdr3(sum_refl / max(w_refl, 1e-4), 24.0), saturate(sum_sh / max(w_sh, 1e-4)));
}

[numthreads(8, 8, 1)]
void cs_rt_atrous(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID,
                  uint3 gtid : SV_GroupThreadID, uint lane : SV_GroupIndex) {
    uint tw = rtp.rt_flags.y;
    uint th = rtp.rt_flags.z;
    int step_sz = int(max(rtp.rt_aux.x, 1u));
    if (step_sz <= 2) {
        // A two-tap halo on each side needs 12x12 at step 1 or 16x16 at step 2.
        int halo = 2 * step_sz;
        uint tile_count = step_sz == 1 ? 12u * 12u : 16u * 16u;
        int2 origin = int2(gid.xy) * 8 - halo;
        for (uint i = lane; i < tile_count; i += 64u) {
            // Constant divisors avoid a dynamic integer divide in every lane.
            int2 p = step_sz == 1 ? int2(i % 12u, i / 12u) : int2(i % 16u, i / 16u);
            float4 color, nrm;
            float depth;
            atrous_tap(origin + p, false, color, depth, nrm);
            at_color[p.y][p.x] = color;
            at_depth[p.y][p.x] = depth;
            at_nrm[p.y][p.x] = nrm;
        }
        GroupMemoryBarrierWithGroupSync();
        if (dtid.x >= tw || dtid.y >= th) return;
        at_out[dtid.xy] = filter_atrous(int2(gtid.xy) + halo, step_sz, true);
    } else {
        if (dtid.x >= tw || dtid.y >= th) return;
        at_out[dtid.xy] = filter_atrous(int2(dtid.xy), step_sz, false);
    }
}

// ============================================================================
// Pass RT-4: Full-Res Bilateral Edge-Aware HDR Composite (Before Froxels & Upscaling!)
// ============================================================================
Texture2D<float4>   comp_rt_tex       : register(t0);
Texture2D<float>    comp_depth_tex    : register(t1);
Texture2D<float4>   comp_nrm_tex      : register(t2);
Texture2D<float4>   comp_gi_tex       : register(t3);
TextureCube<float4> comp_env_pmrem    : register(t4);
Texture2D<float4>   comp_restir_di    : register(t5);
SamplerState        comp_lin_samp     : register(s0);
RWTexture2D<float4> comp_hdr_rw       : register(u0);

[numthreads(8, 8, 1)]
void cs_rt_composite(uint3 dtid : SV_DispatchThreadID) {
    uint rw = max(rtp.rt_aux.w, 1u);
    uint rh = max(rtp.rt_aux2.x, 1u);
    if (dtid.x >= rw || dtid.y >= rh) return;

    float z_near = asfloat(rtp.rt_aux2.y);
    float z_far  = asfloat(rtp.rt_aux2.z);
    float lin_z  = comp_depth_tex.Load(int3(int2(dtid.xy), 0));
    if (lin_z <= z_near * 0.9 || lin_z >= z_far * 0.965 || rtp.rt_aux.z == 0u) return;

    float4 gn = comp_nrm_tex.Load(int3(int2(dtid.xy), 0));
    float3 N = oct_decode(gn.xy);
    float  rough = saturate(gn.z);
    bool   is_water_px = (gn.w < -0.0005) && ((rtp.rt_flags.x & 16u) != 0u);
    float  water_depth = is_water_px ? saturate(-gn.w) : 0.0;
    float  metallic = saturate(gn.w);

    float2 uv = (float2(dtid.xy) + 0.5) / float2(float(rw), float(rh));
    float4 pf4 = mul_col(scene.inv_view_proj, float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1.0, 1.0));
    float3 V = normalize(scene.cam_pos.xyz - pf4.xyz / max(abs(pf4.w), 1e-6));
    float ndv = clamp(dot(N, V), 0.001, 1.0);

    float4 rt_sample = comp_rt_tex.SampleLevel(comp_lin_samp, uv, 0.0);
    float4 hdr_in = comp_hdr_rw[dtid.xy];
    float3 hdr = safe_hdr3(hdr_in.rgb, 64.0);

    if (is_water_px) {
        // Hardware Raytraced Water: combine DXR Snell refraction (comp_gi_tex) + mirror reflection (comp_rt_tex) via Fresnel
        float4 refr_s = comp_gi_tex.SampleLevel(comp_lin_samp, uv, 0.0);
        float  fresnel_w = clamp(0.02 + 0.72 * pow(1.0 - ndv, 4.8), 0.02, 0.78) * smoothstep(0.0, 0.09, water_depth);
        float  shore_w = smoothstep(0.008, 0.085, water_depth);
        float3 rt_water = lerp(safe_hdr3(refr_s.rgb, 16.0), safe_hdr3(rt_sample.rgb, 24.0) * rtp.rt_tuning.x, fresnel_w);
        // Preserve crisp sun specular glints and shoreline surf foam from the raster water pass
        float3 spec_foam_keep = max(hdr - float3(0.32, 0.36, 0.38), float3(0.0, 0.0, 0.0));
        float3 water_final = lerp(hdr, rt_water + spec_foam_keep * 0.85, shore_w * 0.82);
        comp_hdr_rw[dtid.xy] = float4(safe_hdr3(water_final, 64.0), hdr_in.a);
        return;
    }

    // 1. Apply Hybrid DXR Soft Area-Light Sun Shadows (grounds contact penumbras cleanly without crushing sky/ambient!)
    if ((rtp.rt_flags.x & 2u) != 0u) {
        float3 L = normalize(scene.sun_dir_intensity.xyz);
        float ndl = saturate(dot(N, L));
        if (ndl > 0.02) {
            float rt_sh = saturate(rt_sample.a);
            float blend = saturate(rtp.rt_denoise.x) * smoothstep(0.02, 0.22, ndl);
            // Modulate direct-sun-facing surfaces smoothly when RT shadow detects occlusion
            float shadow_mul = lerp(1.0, lerp(0.46, 1.0, rt_sh), blend);
            hdr *= shadow_mul;
        }
    }

    // 2. Composite Hardware-Raytraced Specular Reflections with Fresnel-Schlick & Energy Conservation
    if ((rtp.rt_flags.x & 1u) != 0u) {
        // Gate dielectric RT reflections strictly to genuine glossy surfaces (water, wet puddles, glass: rough <= 0.22),
        // keeping matte terrain/foliage untouched while metallic ships use full roughness range.
        float smooth_w = 1.0 - smoothstep(0.06, 0.22, rough);
        float metal_w  = max(metallic, smooth_w * 0.65);
        float F0 = lerp(0.04, 0.82, metallic);
        float fresnel = F0 + (max(1.0 - rough, F0) - F0) * pow(1.0 - ndv, 4.2);
        float refl_w = saturate(fresnel * metal_w * rtp.rt_tuning.x * (1.0 - rough * 0.48));
        if (refl_w > 0.004) {
            if (metallic < 0.12) {
                // Energy-conserving convex blend for water, glass & wet puddles (never subtracts channels into blue/violet shifts!)
                hdr = lerp(hdr, rt_sample.rgb * 0.58 + hdr * 0.42, saturate(refl_w * 0.52));
            } else {
                float3 R = reflect(-V, N);
                float3 old_ibl = comp_env_pmrem.SampleLevel(comp_lin_samp, R, rough * 4.0).rgb;
                float3 delta_refl = rt_sample.rgb - old_ibl * 0.45;
                hdr = max(hdr + delta_refl * refl_w, hdr * 0.55);
            }
        }
    }

    // 3. Optional Hybrid 1-Bounce RayQuery / ReSTIR Diffuse GI (albedo-modulated so dark materials stay rich!)
    float3 est_albedo = float3(0.42, 0.42, 0.42);
    if ((rtp.rt_flags.x & (4u | 32u | 64u)) != 0u) {
        float3 L_est = normalize(scene.sun_dir_intensity.xyz);
        float ndl_est = saturate(dot(N, L_est));
        float sh_est = ((rtp.rt_flags.x & 2u) != 0u) ? saturate(rt_sample.a) : 0.85;
        float3 env_est = comp_env_pmrem.SampleLevel(comp_lin_samp, N, 4.0).rgb;
        float3 sun_est = ((scene.feature_flags & 128u) != 0u) ? get_land_sun_color(scene) : (float3(1.15, 0.98, 0.82) * scene.sun_dir_intensity.w);
        float3 white_irrad = max(env_est * 0.36 + sun_est * (ndl_est * sh_est * 0.48), float3(0.14, 0.14, 0.14));
        est_albedo = clamp(hdr / white_irrad, float3(0.025, 0.025, 0.025), float3(0.85, 0.85, 0.85));
    }
    if ((rtp.rt_flags.x & (4u | 64u)) != 0u) {
        float4 gi_s = comp_gi_tex.SampleLevel(comp_lin_samp, uv, 0.0);
        float land_boost = ((scene.feature_flags & 128u) != 0u) ? 0.24 : 0.26;
        float bounce_w = (1.0 - metallic * 0.72) * rtp.rt_denoise.y * land_boost;
        hdr += safe_hdr3(gi_s.rgb, 4.0) * est_albedo * bounce_w;
    }

    // 4. Phase 6.2: ReSTIR Direct Illumination (shadowed multi-light DXR 1.1 radiance boost, surface-albedo modulated)
    if ((rtp.rt_flags.x & 32u) != 0u) {
        float4 di_s = comp_restir_di.SampleLevel(comp_lin_samp, uv, 0.0);
        if (di_s.a > 0.01) {
            float3 di_tint = lerp(est_albedo, float3(0.62, 0.62, 0.62), metallic * 0.58);
            hdr += safe_hdr3(di_s.rgb, 6.0) * di_tint * 0.24;
        }
    }

    comp_hdr_rw[dtid.xy] = float4(safe_hdr3(hdr, 64.0), hdr_in.a);
}
