// Phase 6.3: Multi-Scattering 3D Volumetric Cloudscapes, 512x512 Live Cloud Shadow Map,
// and Orbital Volumetric Planetary Ring Bands with Analytic Planet Umbra Shadows.
// Runs on Async Compute overlapping with graphics/RT passes for near-zero wall-clock GPU overhead.
// Dual-compiled via DXC (-WX -O3) to DXIL (cs_6_6) and Vulkan 1.3 SPIR-V.
#include "common.hlsli"

struct CloudParams {
    uint4  dims;       // x=cloud_w, y=cloud_h, z=render_w, w=render_h
    float4 shadow_box; // xy=cam_xz, z=half_extent, w=shadow_strength
    float4 meta;       // x=z_near, y=z_far, z=reset_history, w=frame_idx_f
    float4 planet_geo; // xyz=planet_center_dir_or_pos, w=planet_radius_factor
};

cbuffer SceneCB : register(b0) {
    SceneParams scene;
};

cbuffer CloudCB : register(b1) {
    CloudParams clp;
};

Texture2D<float4>   cloud_prev_tex : register(t0);
Texture2D<float>    lin_depth_tex  : register(t1);
SamplerState        lin_samp       : register(s0);

RWTexture2D<float>  cloud_shadow_uav : register(u0); // 512x512 R16F transmittance [0..1]
RWTexture2D<float4> cloud_curr_uav   : register(u1); // Quarter-res RGBA16F (rgb=inscatter, a=transmittance)
RWTexture2D<float4> hdr_rw           : register(u2); // Full-res RGBA16F HDR composite

// Fast 3D hash + smooth value/Worley hybrid cloud noise (zero 3D LUT memory stall!)
float hash31_cl(float3 p) {
    p = frac(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return frac((p.x + p.y) * p.z);
}

float vnoise3_cl(float3 p) {
    float3 i = floor(p);
    float3 f = frac(p);
    float3 u = f * f * (3.0 - 2.0 * f);
    float n000 = hash31_cl(i + float3(0.0, 0.0, 0.0));
    float n100 = hash31_cl(i + float3(1.0, 0.0, 0.0));
    float n010 = hash31_cl(i + float3(0.0, 1.0, 0.0));
    float n110 = hash31_cl(i + float3(1.0, 1.0, 0.0));
    float n001 = hash31_cl(i + float3(0.0, 0.0, 1.0));
    float n101 = hash31_cl(i + float3(1.0, 0.0, 1.0));
    float n011 = hash31_cl(i + float3(0.0, 1.0, 1.0));
    float n111 = hash31_cl(i + float3(1.0, 1.0, 1.0));
    float nx00 = lerp(n000, n100, u.x);
    float nx10 = lerp(n010, n110, u.x);
    float nx01 = lerp(n001, n101, u.x);
    float nx11 = lerp(n011, n111, u.x);
    return lerp(lerp(nx00, nx10, u.y), lerp(nx01, nx11, u.y), u.z);
}

// Fast 3D cellular billow (Worley-style inverted ridge) for sculptural cumulus puff edges
float worley_billow3(float3 p) {
    float3 i = floor(p);
    float3 f = frac(p);
    float min_d2 = 1.0;
    [unroll]
    for (int dz = -1; dz <= 1; ++dz) {
        [unroll]
        for (int dy = -1; dy <= 1; ++dy) {
            [unroll]
            for (int dx = -1; dx <= 1; ++dx) {
                float3 o = float3(float(dx), float(dy), float(dz));
                float3 cell = i + o;
                float h = hash31_cl(cell);
                float3 rnd = float3(h, frac(h * 17.31), frac(h * 37.93));
                float3 d = o + rnd - f;
                min_d2 = min(min_d2, dot(d, d));
            }
        }
    }
    return 1.0 - saturate(sqrt(min_d2));
}

float hg_phase(float cos_t, float g) {
    float g2 = g * g;
    return (1.0 - g2) / (12.5663706 * pow(max(1.0 + g2 - 2.0 * g * cos_t, 0.002), 1.5));
}

// Shared 3D volumetric cloud density field evaluated identically by BOTH Cloud Shadow Map & 3D Raymarch!
float eval_3d_cloud_density(float3 wp, bool detail_erode) {
    float cov = saturate(scene.phase6_clouds.x);
    if (cov <= 0.02) return 0.0;

    float base_alt = max(scene.phase6_clouds.y, 40.0);
    float top_alt  = max(scene.phase6_clouds.z, base_alt + 40.0);
    float h_frac = (wp.y - base_alt) / (top_alt - base_alt);
    if (h_frac <= 0.0 || h_frac >= 1.0) return 0.0;

    float2 wind = (scene.wx_enabled != 0u) ? scene.wx_wind_fog.xy : float2(10.0, -5.0);
    float3 drift = float3(wind.x, 0.0, wind.y) * (scene.time_sec * 0.45);
    float3 p = (wp - drift) * float3(0.0028, 0.0042, 0.0028);
    // Gentle wind shear tilting cloud tops downwind
    p.xz += wind * (h_frac * 0.004);

    float n0 = vnoise3_cl(p);
    float n1 = vnoise3_cl(p * 2.15 + float3(4.3, -2.7, 1.9));
    float base_shape = n0 * 0.64 + n1 * 0.36;

    // Cumulus vertical profile: flat buoyant condensation base, rounded billowing crown
    float height_grad = smoothstep(0.0, 0.18, h_frac) * smoothstep(1.0, 0.52 + cov * 0.25, h_frac);
    float thresh = lerp(0.70, 0.30, cov);
    float dens = saturate((base_shape * height_grad - thresh * height_grad) / max(1.0 - thresh, 0.12));

    if (detail_erode && dens > 0.01) {
        float billow = worley_billow3(p * 3.1 + float3(0.0, scene.time_sec * 0.04, 0.0));
        float wisp = vnoise3_cl(p * 6.4 - float3(drift.x * 0.004, 0.0, drift.z * 0.004));
        float erode = (1.0 - billow) * 0.26 + (1.0 - wisp) * 0.14;
        dens = max(dens - erode * (1.0 - dens * 0.55), 0.0);
    }

    float ext_mul = max(scene.phase6_clouds.w, 0.1);
    return dens * ext_mul * 0.038;
}

// ============================================================================
// Pass C1: 512x512 Live World-Space Volumetric Cloud Shadow Map (R16_FLOAT)
// ============================================================================
[numthreads(8, 8, 1)]
void cs_cloud_shadow_map(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= 512u || dtid.y >= 512u) return;

    float cov = saturate(scene.phase6_clouds.x);
    float3 L_sun = normalize(scene.sun_dir_intensity.xyz);
    if (cov <= 0.02 || L_sun.y <= 0.06 || clp.shadow_box.z <= 1.0) {
        cloud_shadow_uav[dtid.xy] = 1.0;
        return;
    }

    float2 uv = (float2(dtid.xy) + 0.5) / 512.0;
    float2 world_xz = clp.shadow_box.xy + (uv - 0.5) * (2.0 * clp.shadow_box.z);

    float base_alt = max(scene.phase6_clouds.y, 40.0);
    float top_alt  = max(scene.phase6_clouds.z, base_alt + 40.0);
    float inv_sy = 1.0 / max(L_sun.y, 0.22);
    float t0 = base_alt * inv_sy;
    float t1 = top_alt * inv_sy;
    float dt = (t1 - t0) * (1.0 / 6.0);

    float3 ro = float3(world_xz.x, 0.0, world_xz.y);
    float tau = 0.0;
    [unroll]
    for (uint i = 0u; i < 6u; ++i) {
        float3 sp = ro + L_sun * (t0 + (float(i) + 0.5) * dt);
        tau += eval_3d_cloud_density(sp, false) * dt;
    }

    float raw_vis = exp(-tau * 1.15);
    float str = saturate(clp.shadow_box.w);
    float shadow_vis = lerp(1.0, clamp(raw_vis, 0.26, 1.0), str);
    cloud_shadow_uav[dtid.xy] = shadow_vis;
}

// ============================================================================
// Pass C2: Quarter-Res Multi-Scattering 3D Volumetric Cloudscape Raymarch (Async Compute)
// ============================================================================
[numthreads(8, 8, 1)]
void cs_clouds_raymarch(uint3 dtid : SV_DispatchThreadID) {
    uint cw = clp.dims.x;
    uint ch = clp.dims.y;
    if (dtid.x >= cw || dtid.y >= ch) return;

    bool is_atmo = (scene.feature_flags & 128u) != 0u;
    bool is_low_orb = (scene.feature_flags & 256u) != 0u;
    float cov = saturate(scene.phase6_clouds.x);
    if ((!is_atmo && !is_low_orb) || cov <= 0.02) {
        cloud_curr_uav[dtid.xy] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    float2 uv = (float2(dtid.xy) + 0.5) / float2(float(cw), float(ch));
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    float4 p_near = mul_col(scene.inv_view_proj, float4(ndc, 0.0, 1.0));
    float4 p_far  = mul_col(scene.inv_view_proj, float4(ndc, 1.0, 1.0));
    float3 ro = scene.cam_pos.xyz;
    float3 rd = normalize(p_far.xyz / max(abs(p_far.w), 1e-6) - p_near.xyz / max(abs(p_near.w), 1e-6));

    // Only march sky-facing hemisphere (or downward through cloud deck in Low Orbit)
    float base_alt = max(scene.phase6_clouds.y, 40.0);
    float top_alt  = max(scene.phase6_clouds.z, base_alt + 40.0);
    if (!is_low_orb && rd.y <= 0.015) {
        cloud_curr_uav[dtid.xy] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }
    if (abs(rd.y) < 0.012) {
        cloud_curr_uav[dtid.xy] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    float t_bot = (base_alt - ro.y) / rd.y;
    float t_top = (top_alt  - ro.y) / rd.y;
    float t_start = max(min(t_bot, t_top), 0.0);
    float t_end   = min(max(t_bot, t_top), 4200.0);
    if (t_end <= t_start + 1.0) {
        cloud_curr_uav[dtid.xy] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    // Blue-noise spatiotemporal start jitter removes banding completely after temporal reprojection
    float f_idx = clp.meta.w;
    float ign = frac(52.9829189 * frac(dot(float2(dtid.xy) + float2(5.5882 * f_idx, 3.1721 * f_idx), float2(0.06711056, 0.00583715))));

    const uint kSteps = 22u;
    float step_len = (t_end - t_start) / float(kSteps);
    float t = t_start + ign * step_len;

    float3 L_sun = normalize(scene.sun_dir_intensity.xyz);
    float3 sun_col = is_atmo ? get_land_sun_color(scene) : (float3(1.18, 1.02, 0.86) * scene.sun_dir_intensity.w);
    float night_f = (scene.wx_enabled != 0u) ? saturate(scene.wx_surface.w) : 0.0;
    float mu = dot(rd, L_sun);
    // Dual-lobe Henyey-Greenstein: strong forward silver-lining + subtle backscatter
    float phase_fwd = hg_phase(mu, 0.72);
    float phase_bck = hg_phase(mu, -0.26);
    float phase = lerp(phase_bck, phase_fwd, 0.78);
    float silver = pow(saturate(mu), 8.0) * 0.42;

    float3 sky_top = (scene.wx_enabled != 0u)
        ? max(scene.wx_zenith.rgb, float3(0.04, 0.07, 0.14))
        : max(scene.atmo_rayleigh.xyz * 0.45 + float3(0.08, 0.16, 0.34), float3(0.05, 0.08, 0.16));
    float3 sky_hor = (scene.wx_enabled != 0u) ? scene.wx_horizon.rgb : scene.fog_color_density.xyz;
    float3 amb_bot = lerp(sky_hor * 0.34, sky_top * 0.28, 0.45) * (1.0 - night_f * 0.65);
    float3 amb_top = lerp(sky_top * 0.78, sky_hor * 0.58, 0.35) * (1.0 - night_f * 0.55);

    float3 accum_l = float3(0.0, 0.0, 0.0);
    float  trans   = 1.0;

    for (uint s = 0u; s < kSteps; ++s) {
        if (trans < 0.025) break;
        float3 wp = ro + rd * t;
        float dens = eval_3d_cloud_density(wp, true);
        if (dens > 0.00025) {
            // 4-tap light march toward sun for self-shadowing + multi-scattering Frostbite/Nubis octaves
            float sun_tau = 0.0;
            float sl = (top_alt - base_alt) * 0.18;
            [unroll]
            for (uint ls = 0u; ls < 4u; ++ls) {
                float dist_l = sl * (0.35 + float(ls) * 0.75);
                sun_tau += eval_3d_cloud_density(wp + L_sun * dist_l, false) * sl;
            }
            // Multi-scattering approximation (2 octaves: direct Beer + broad multiple scatter)
            float beer0 = exp(-sun_tau * 1.45);
            float beer1 = exp(-sun_tau * 0.38) * 0.42;
            float powder = 1.0 - 0.65 * exp(-sun_tau * 2.2);
            float direct_energy = max(beer0 * lerp(1.0, powder * 1.55, 0.55), beer1);

            float h_f = saturate((wp.y - base_alt) / max(top_alt - base_alt, 1.0));
            float3 amb = lerp(amb_bot, amb_top, h_f);
            float3 direct = sun_col * (direct_energy * (phase * 1.65 + silver * beer0) * (1.0 - night_f * 0.80));

            // Sheet-lightning internal cloud flash illumination during electrical storms!
            if (scene.wx_enabled != 0u && scene.wx_lightning.w > 0.01) {
                direct += get_weather_lightning_tint(scene) * (scene.wx_lightning.w * 0.85 * (0.35 + 0.65 * (1.0 - h_f)));
            }
            // Volcanic under-cloud magma bounce
            if (scene.wx_enabled != 0u && scene.wx_volcanic_glow > 0.02) {
                amb += float3(1.15, 0.26, 0.04) * (scene.wx_volcanic_glow * (1.0 - h_f) * 0.55);
            }

            float step_trans = exp(-dens * step_len);
            float3 step_scat = (direct + amb) * (1.0 - step_trans);
            accum_l += trans * step_scat;
            trans *= step_trans;
        }
        t += step_len;
    }

    // Distance aerial fade toward horizon so distant cloud bases blend seamlessly into atmosphere (zero low-horizon shelf!)
    float hor_fade = is_low_orb ? 1.0 : smoothstep(0.028, 0.18, rd.y);
    float alpha = (1.0 - trans) * hor_fade;
    float aerial_mix = is_low_orb ? 1.0 : smoothstep(0.035, 0.24, abs(rd.y));
    float3 out_rgb = lerp(sky_hor * alpha, accum_l * hor_fade, aerial_mix);
    float4 curr = float4(safe_hdr3(out_rgb, 14.0), saturate(1.0 - alpha));

    // Temporal reprojection into previous quarter-res cloud buffer for noise-free silky clouds
    bool reset = (clp.meta.z > 0.5) || (scene.temporal_meta.w != 0u);
    if (!reset) {
        float3 far_p = ro + rd * 1200.0;
        float4 prev_clip = mul_col(scene.prev_unjittered_vp, float4(far_p, 1.0));
        if (prev_clip.w > 0.1) {
            float2 prev_ndc = prev_clip.xy / prev_clip.w;
            float2 prev_uv = float2(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
            if (prev_uv.x > 0.0 && prev_uv.x < 1.0 && prev_uv.y > 0.0 && prev_uv.y < 1.0) {
                float edge_w = smoothstep(0.0, 0.08, min(min(prev_uv.x, 1.0 - prev_uv.x), min(prev_uv.y, 1.0 - prev_uv.y)));
                float4 hist = cloud_prev_tex.SampleLevel(lin_samp, clamp(prev_uv, float2(0.002, 0.002), float2(0.998, 0.998)), 0.0);
                curr = lerp(curr, hist, 0.80 * edge_w);
            }
        }
    }

    cloud_curr_uav[dtid.xy] = curr;
}

// ============================================================================
// Analytic Volumetric Planetary Ring Bands + Planet Umbra Shadow (High / Low Orbit)
// ============================================================================
float4 eval_orbital_planetary_rings(float3 ro, float3 rd, float3 sun_dir) {
    float ring_int = scene.phase6_rings.x;
    if (ring_int <= 0.01) return float4(0.0, 0.0, 0.0, 1.0);

    // Place distant ringed world gracefully along the outer orbital horizon rather than wrapping around the camera!
    float3 p_dir_raw = scene.atmo_mie_clouds.xyz;
    float pl2 = dot(p_dir_raw, p_dir_raw);
    float3 base_dir = (pl2 > 1e-4) ? normalize(p_dir_raw) : normalize(float3(0.55, -0.35, -0.75));
    // Bias horizontally so rings sweep majestically across one orbital quadrant at true planetary scale
    float3 p_dir = normalize(float3(base_dir.x * 0.85 + 0.48, clamp(base_dir.y * 0.45 - 0.18, -0.48, 0.25), base_dir.z * 0.85 - 0.52));
    float planet_r = 1280.0;
    float3 planet_c = ro + p_dir * 9600.0;

    float tilt = clamp(scene.phase6_rings.y, -1.2, 1.2);
    float ct = cos(tilt + 0.24), st = sin(tilt + 0.24);
    float3 ring_n = normalize(float3(st * 0.52, ct, st * 0.85));

    float denom = dot(rd, ring_n);
    if (abs(denom) < 0.008) return float4(0.0, 0.0, 0.0, 1.0);
    float t_hit = dot(planet_c - ro, ring_n) / denom;
    if (t_hit <= 1800.0 || t_hit > 28000.0) return float4(0.0, 0.0, 0.0, 1.0);

    // Check if the planet sphere itself occludes this ring point from camera
    float2 p_cam = atmo_ray_sphere(ro - planet_c, rd, planet_r * 0.98);
    if (p_cam.x > 0.0 && p_cam.x < t_hit) return float4(0.0, 0.0, 0.0, 1.0);

    float3 hp = ro + rd * t_hit;
    float3 rel = hp - planet_c;
    float r_norm = length(rel) / planet_r;
    const float r_in = 1.32;
    const float r_out = 2.38;
    if (r_norm < r_in || r_norm > r_out) return float4(0.0, 0.0, 0.0, 1.0);

    float rf = saturate((r_norm - r_in) / (r_out - r_in));
    float edge_fade = smoothstep(0.0, 0.08, rf) * smoothstep(1.0, 0.90, rf);

    // Multi-frequency concentric ring bands: inner warm dusty C-ring, dense B-ring, Cassini/Encke/Colombo gaps, icy outer A-ring
    float b1 = 0.5 + 0.5 * sin(rf * 48.0 + 0.6);
    float b2 = 0.5 + 0.5 * sin(rf * 136.0 - 1.4);
    float b3 = 0.5 + 0.5 * cos(rf * 310.0 + 2.2);
    float b4 = 0.5 + 0.5 * sin(rf * 560.0 + 0.9);
    float c_ring_thin = lerp(0.46, 1.0, smoothstep(0.10, 0.24, rf));
    float colombo_gap = 1.0 - smoothstep(0.18, 0.195, rf) * (1.0 - smoothstep(0.205, 0.22, rf)) * 0.68;
    float cassini_gap = 1.0 - smoothstep(0.545, 0.572, rf) * (1.0 - smoothstep(0.632, 0.660, rf)) * 0.96;
    float encke_gap   = 1.0 - smoothstep(0.812, 0.824, rf) * (1.0 - smoothstep(0.838, 0.852, rf)) * 0.86;
    float az = atan2(rel.z, rel.x);
    float sparkle = 0.82 + 0.34 * vnoise2(float2(rf * 130.0, az * 34.0 + scene.time_sec * 0.015));
    float ring_den = saturate((0.18 + 0.36 * b1 + 0.24 * b2 + 0.14 * b3 + 0.08 * b4) * c_ring_thin * colombo_gap * cassini_gap * encke_gap * edge_fade * sparkle);
    if (ring_den <= 0.005) return float4(0.0, 0.0, 0.0, 1.0);

    // Analytic spherical planet umbra + soft penumbra shadow cast cleanly across the rings!
    float2 sh_hit = atmo_ray_sphere(hp - planet_c, sun_dir, planet_r * 1.015);
    float umbra = (sh_hit.x > 0.0) ? 0.04 : 1.0;

    // Ice/silicate dual-lobe Henyey-Greenstein phase + backlit icy-dust forward scatter shimmer
    float mu = dot(rd, sun_dir);
    float phase = 0.62 * hg_phase(mu, 0.52) + 0.38 * hg_phase(mu, -0.32);
    float backlit_ice = pow(saturate(mu), 5.5) * (0.35 + 0.65 * smoothstep(0.50, 0.92, rf)) * 0.85;
    float3 p_tint = (dot(scene.atmo_ground_tint.xyz, float3(1.0, 1.0, 1.0)) > 0.05)
        ? lerp(float3(0.70, 0.64, 0.56), scene.atmo_ground_tint.xyz * 1.18, 0.36)
        : float3(0.70, 0.65, 0.58);
    float3 inner_rock = p_tint * float3(0.90, 0.78, 0.64);
    float3 outer_ice  = lerp(p_tint * float3(0.78, 0.88, 1.05), float3(0.84, 0.92, 1.04), 0.35);
    float3 band_tint  = lerp(inner_rock, outer_ice, saturate(smoothstep(0.22, 0.82, rf) * 0.65 + b2 * 0.35));
    float3 sun_c = float3(1.10, 0.98, 0.86) * max(scene.sun_dir_intensity.w, 0.55);
    float3 ring_col = band_tint * sun_c * (umbra * (0.34 + phase * 2.55 + backlit_ice) + 0.028) * ring_int;

    float alpha = saturate(ring_den * 0.46 * min(ring_int, 1.20));
    return float4(safe_hdr3(ring_col * alpha, 5.2), 1.0 - alpha);
}

// ============================================================================
// Pass C3: Full-Res Depth-Aware Volumetric Clouds + Orbital Planetary Rings Composite
// ============================================================================
[numthreads(8, 8, 1)]
void cs_clouds_composite(uint3 dtid : SV_DispatchThreadID) {
    uint rw = clp.dims.z;
    uint rh = clp.dims.w;
    if (dtid.x >= rw || dtid.y >= rh) return;

    float z_far = max(clp.meta.y, 100.0);
    float lin_z = lin_depth_tex.Load(int3(int2(dtid.xy), 0));
    bool is_sky_px = (lin_z >= z_far * 0.935);
    if (!is_sky_px) return;

    float2 uv = (float2(dtid.xy) + 0.5) / float2(float(rw), float(rh));
    float4 hdr_in = hdr_rw[dtid.xy];
    float3 hdr = safe_hdr3(hdr_in.rgb, 64.0);

    bool is_atmo    = (scene.feature_flags & 128u) != 0u;
    bool is_space   = (scene.feature_flags & 32u)  != 0u;
    bool is_low_orb = (scene.feature_flags & 256u) != 0u;

    // 1. Composite Quarter-Res 3D Multi-Scattering Clouds on Land & Low Orbit skies
    if ((is_atmo || is_low_orb) && scene.phase6_clouds.x > 0.02) {
        float4 cl = cloud_prev_tex.SampleLevel(lin_samp, uv, 0.0);
        hdr = hdr * saturate(cl.a) + safe_hdr3(cl.rgb, 14.0);
    }

    // 2. Composite Analytic Volumetric Planetary Rings & Planet Umbra Shadow on High/Low Orbit skies
    if ((is_space || is_low_orb) && scene.phase6_rings.x > 0.01) {
        float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
        float4 p_near = mul_col(scene.inv_view_proj, float4(ndc, 0.0, 1.0));
        float4 p_far  = mul_col(scene.inv_view_proj, float4(ndc, 1.0, 1.0));
        float3 rd = normalize(p_far.xyz / max(abs(p_far.w), 1e-6) - p_near.xyz / max(abs(p_near.w), 1e-6));
        float3 L_sun = normalize(scene.sun_dir_intensity.xyz);
        float4 rings = eval_orbital_planetary_rings(scene.cam_pos.xyz, rd, L_sun);
        hdr = hdr * saturate(rings.a) + rings.rgb;
    }

    hdr_rw[dtid.xy] = float4(safe_hdr3(hdr, 64.0), hdr_in.a);
}
