// Pass 3 (Sky): Studio, Spiral Galaxy, Deep Space Starfield, Bruneton Atmosphere + Volumetric Clouds & Low Orbit
#include "common.hlsli"

cbuffer SceneCB : register(b0) {
    SceneParams scene;
};

struct SkyOut {
    float4 pos : SV_Position;
    float2 ndc : TEXCOORD0;
};

SkyOut vs_sky(uint vid : SV_VertexID) {
    static const float2 kPos[3] = {
        float2(-1.0, -1.0),
        float2( 3.0, -1.0),
        float2(-1.0,  3.0)
    };
    SkyOut o;
    o.pos = float4(kPos[vid], 0.99999, 1.0);
    o.ndc = kPos[vid];
    return o;
}

struct SkyPsOut {
    float4 hdr      : SV_Target0;
    float2 mv       : SV_Target1;
    float  reactive : SV_Target2;
    float4 gbuf_nrm : SV_Target3;
};

SkyPsOut make_sky_out(float3 hdr, float2 mv) {
    SkyPsOut o;
    o.hdr = float4(hdr, 1.0);
    o.mv = mv;
    o.reactive = 0.0;
    o.gbuf_nrm = float4(0.0, 0.0, 1.0, 0.0);
    return o;
}

SkyPsOut fs_sky(SkyOut inp) {
    float4 near_h = mul_col(scene.inv_view_proj, float4(inp.ndc, 0.0, 1.0));
    float4 far_h  = mul_col(scene.inv_view_proj, float4(inp.ndc, 1.0, 1.0));
    float3 dir = normalize(far_h.xyz / far_h.w - near_h.xyz / near_h.w);
    float3 sun = normalize(scene.sun_dir_intensity.xyz);
    // Rotation-only sky motion vector (zero camera translation parallax for stars & sky dome!)
    float4 sky_curr = mul_col(scene.unjittered_vp,      float4(scene.cam_pos.xyz      + dir * 1000.0, 1.0));
    float4 sky_prev = mul_col(scene.prev_unjittered_vp, float4(scene.prev_cam_pos.xyz + dir * 1000.0, 1.0));
    float2 sky_mv   = compute_uv_motion(sky_curr, sky_prev);

    if ((scene.feature_flags & 64u) != 0u) {
        float gy = saturate(inp.ndc.y * 0.5 + 0.5);
        float3 studio = lerp(float3(2.45, 2.55, 2.75), float3(3.05, 3.15, 3.35), gy);
        return make_sky_out(studio, sky_mv);
    }

    if ((scene.feature_flags & 1024u) != 0u) {
        float3 d = dir;
        float3 col = float3(0.003, 0.008, 0.018);
        if (d.y < -0.020) {
            float t_plane = (-22.0 - scene.cam_pos.y) / d.y;
            float2 hit_xz = scene.cam_pos.xz + d.xz * min(t_plane, 480.0);
            float gx = hit_xz.x * 0.0175;
            float gz = (hit_xz.y - 3.0) * 0.0205;
            float r = sqrt(gx * gx + gz * gz) + 0.001;
            float ang = atan2(gz, gx);
            float log_r = log(r + 0.16);
            float twist = ang + log_r * 3.25 - scene.time_sec * 0.007;
            float sw1 = sin(gx * 2.1 + gz * 1.4 + sin(gz * 1.8 - gx * 1.2) * 1.15);
            float sw2 = cos(gz * 2.3 - gx * 1.7 + cos(gx * 1.9 + gz * 1.5) * 1.10);
            float sw3 = sin(gx * 4.4 - gz * 3.6 + sw1 * 1.45) * 0.5 + 0.5;
            float sw4 = cos(gx * 7.2 + gz * 6.5 - sw2 * 1.35) * 0.5 + 0.5;
            float arm_a = 0.5 + 0.5 * cos(twist * 2.0 + sw1 * 0.85 + sw2 * 0.45);
            float arm_b = 0.5 + 0.5 * cos(twist * 3.0 - sw2 * 0.72 + 1.15);
            float arm_fine = 0.5 + 0.5 * cos(twist * 4.0 + sw1 * 1.10 - 0.60);
            float radial_env = exp(-r * r * 0.34) * (1.0 - smoothstep(1.65, 3.10, r));
            float arm_density = pow(max(arm_a, 0.0), 1.55) * 0.62
                              + pow(max(arm_b, 0.0), 1.80) * 0.26
                              + pow(max(arm_fine, 0.0), 2.2) * 0.18;
            float wisp = 0.58 + 0.42 * (sw3 * 0.65 + sw4 * 0.35);
            float dust = lerp(0.32, 1.08, smoothstep(0.18, 0.84, 0.5 + 0.32 * sw1 + 0.26 * (sw3 - 0.5) + 0.22 * arm_a));
            float core_glow = exp(-r * r * 2.85) * (0.78 + 0.22 * sw3);
            float3 deep_navy  = float3(0.008, 0.036, 0.075);
            float3 mid_teal   = float3(0.028, 0.245, 0.355);
            float3 bright_cyn = float3(0.180, 0.640, 0.760);
            float3 core_col   = float3(0.640, 0.920, 1.000);
            float3 neb = lerp(deep_navy, mid_teal, saturate(arm_density * 1.25 * wisp)) * (0.18 + 1.05 * radial_env);
            neb += bright_cyn * (arm_density * wisp * radial_env * 0.78);
            neb *= dust;
            neb += core_col * core_glow * 0.82;
            float hor_fade = smoothstep(-0.020, -0.22, d.y);
            col += neb * hor_fade;
        }
        float3 p_g = d * 185.0;
        float3 c_g = floor(p_g);
        float3 f_g = frac(p_g) - float3(0.5, 0.5, 0.5);
        float h_g = frac(sin(dot(c_g, float3(12.9898, 78.233, 37.719))) * 43758.5453);
        float3 j_g = float3(frac(h_g * 13.7), frac(h_g * 29.3), frac(h_g * 53.1)) - float3(0.5, 0.5, 0.5);
        float d_g = length(f_g - j_g * 0.42);
        float s_g = smoothstep(0.946, 0.999, h_g) * exp(-d_g * d_g * 58.0);
        col += lerp(float3(0.68, 0.90, 1.0), float3(1.0, 0.94, 0.82), frac(h_g * 137.0)) * s_g * 1.45;
        return make_sky_out(clamp(col, float3(0.0, 0.0, 0.0), float3(12.0, 12.0, 12.0)), sky_mv);
    }

    if ((scene.feature_flags & 32u) != 0u) {
        // Cinema Deep Space: multi-octave Milky Way dust lanes, sector-tinted nebula wisps,
        // and a 3-tier derivative-antialiased pinpoint spectral starfield (zero blurry polka dots!)
        float3 d = dir;
        float3 sec_hue = (dot(scene.atmo_rayleigh.xyz, float3(1.0, 1.0, 1.0)) > 0.04)
            ? scene.atmo_rayleigh.xyz
            : float3(0.14, 0.30, 0.62);
        float neb_gain = (scene.atmo_mie_clouds.w > 0.01) ? scene.atmo_mie_clouds.w : 0.75;

        // Tilted galactic plane + seam-free 3D directional fBM clouds & dark dust rifts (zero atan2 seam!)
        float gal_y = d.y * 0.86 + d.x * 0.38 - d.z * 0.33;
        float band = exp(-abs(gal_y) * 3.8);
        float narrow_band = exp(-abs(gal_y) * 9.5);
        float3 sd0 = d * 2.65 + float3(1.7, -0.9, 2.3);
        float n1 = vnoise3(sd0) * 0.52 + vnoise3(sd0 * 2.08 + float3(3.1, -2.4, 1.9)) * 0.31 + vnoise3(sd0 * 4.25 + float3(-1.8, 4.7, -3.2)) * 0.17;
        float3 sd1 = d * 5.40 + float3(n1 * 1.45, -n1 * 1.15, n1 * 0.95);
        float n2 = vnoise3(sd1) * 0.56 + vnoise3(sd1 * 2.12 + float3(-2.7, 1.8, 3.5)) * 0.29 + vnoise3(sd1 * 4.35 + float3(4.1, -3.3, 1.2)) * 0.15;
        float3 sd2 = d * 8.20 + float3(-2.3, 4.1, -1.7);
        float dr_n = vnoise3(sd2) * 0.58 + vnoise3(sd2 * 2.15 + float3(2.9, -1.4, 3.8)) * 0.42;
        float dust_rift = smoothstep(0.42, 0.76, dr_n);
        float milky_mask = band * (0.45 + 0.55 * n1) * (1.0 - dust_rift * 0.62 * narrow_band);

        float3 deep_vac = float3(0.0004, 0.0007, 0.0018);
        float neb_wisp1 = pow(saturate(n1 * 1.15 - 0.18), 2.4);
        float neb_wisp2 = pow(saturate(n2 * 1.18 - 0.22), 2.8);
        float3 neb_primary = sec_hue * (band * neb_wisp1 * 0.055 + narrow_band * neb_wisp2 * 0.048) * neb_gain;
        float3 neb_warm = float3(0.36, 0.14, 0.06) * narrow_band * pow(max(n2, 0.0), 3.0) * (0.065 * neb_gain);
        float3 mw_core = float3(0.11, 0.15, 0.24) * pow(saturate(milky_mask), 1.8) * 0.048;
        float3 col = deep_vac + neb_primary + neb_warm + mw_core;

        // Screen-space angular pixel footprint + seam-free 2D cubemap-face tangent lattice:
        // guarantees 100% circular, subpixel-sharp pinpoint stars with ZERO 3D voxel-cube clipping!
        float ang_px = clamp(max(length(ddx(d)), length(ddy(d))), 0.00035, 0.0045);
        float3 ad = abs(d);
        float2 cuv;
        float fid;
        if (ad.x >= ad.y && ad.x >= ad.z) {
            cuv = float2(d.z, d.y) / max(ad.x, 1e-5);
            fid = (d.x >= 0.0) ? 1.0 : 2.0;
        } else if (ad.y >= ad.x && ad.y >= ad.z) {
            cuv = float2(d.x, d.z) / max(ad.y, 1e-5);
            fid = (d.y >= 0.0) ? 3.0 : 4.0;
        } else {
            cuv = float2(d.x, d.y) / max(ad.z, 1e-5);
            fid = (d.z >= 0.0) ? 5.0 : 6.0;
        }
        float jac = sqrt(1.0 + dot(cuv, cuv));

        // Tier 1: Ultra-dense faint star dust concentrated along the galactic plane
        {
            float grid1 = 190.0;
            float2 p1 = cuv * grid1;
            float2 c1 = floor(p1);
            float2 f1 = frac(p1) - float2(0.5, 0.5);
            float h1 = frac(sin(dot(float3(c1, fid), float3(12.9898, 78.233, 37.719))) * 43758.5453);
            float2 j1 = float2(frac(h1 * 13.7), frac(h1 * 29.3)) - float2(0.5, 0.5);
            float d1 = length(f1 - j1 * 0.28);
            float r1 = clamp(ang_px * grid1 * jac * 0.62, 0.016, 0.11);
            float win1 = smoothstep(0.34, 0.14, d1);
            float s1 = smoothstep(lerp(0.925, 0.845, band), 0.998, h1) * exp(-(d1 * d1) / max(r1 * r1, 1e-6)) * win1;
            float3 t1 = lerp(float3(0.70, 0.84, 1.0), float3(1.0, 0.90, 0.74), frac(h1 * 137.0));
            col += t1 * s1 * (0.72 + 0.65 * band);
        }

        // Tier 2: Crisp mid-magnitude spectral pinpoint stars (O/B blue-white -> G yellow -> K/M amber)
        {
            float grid2 = 96.0;
            float2 p2 = cuv * grid2 + float2(19.3, 7.1);
            float2 c2 = floor(p2);
            float2 f2 = frac(p2) - float2(0.5, 0.5);
            float h2 = frac(sin(dot(float3(c2, fid), float3(39.346, 11.135, 83.155))) * 24634.6345);
            float2 j2 = float2(frac(h2 * 17.3), frac(h2 * 41.9)) - float2(0.5, 0.5);
            float d2 = length(f2 - j2 * 0.28);
            float r2 = clamp(ang_px * grid2 * jac * 0.78, 0.013, 0.095);
            float win2 = smoothstep(0.34, 0.14, d2);
            float s2 = smoothstep(0.955, 0.9992, h2) * exp(-(d2 * d2) / max(r2 * r2, 1e-6)) * win2;
            float sp = frac(h2 * 91.0);
            float3 t2 = (sp < 0.35) ? float3(0.66, 0.84, 1.0)
                      : (sp < 0.72) ? float3(0.96, 0.97, 1.0)
                      : float3(1.0, 0.82, 0.58);
            col += t2 * s2 * 2.15;
        }

        // Tier 3: Rare luminous hero stars with tight core + strictly circular optical halo
        {
            float grid3 = 44.0;
            float2 p3 = cuv * grid3 + float2(73.1, 29.4);
            float2 c3 = floor(p3);
            float2 f3 = frac(p3) - float2(0.5, 0.5);
            float h3 = frac(sin(dot(float3(c3, fid), float3(67.123, 23.456, 91.789))) * 51823.1234);
            float2 j3 = float2(frac(h3 * 23.1), frac(h3 * 59.7)) - float2(0.5, 0.5);
            float d3 = length(f3 - j3 * 0.26);
            float r3 = clamp(ang_px * grid3 * jac * 0.92, 0.010, 0.075);
            float rh3 = clamp(ang_px * grid3 * jac * 2.50, 0.025, 0.115);
            float win3 = smoothstep(0.34, 0.12, d3);
            float core3 = exp(-(d3 * d3) / max(r3 * r3, 1e-6));
            float halo3 = exp(-d3 / max(rh3, 1e-4)) * 0.14 * smoothstep(0.30, 0.07, d3);
            float s3 = smoothstep(0.985, 0.9996, h3) * (core3 + halo3) * win3;
            float3 t3 = lerp(float3(0.72, 0.88, 1.0), float3(1.0, 0.86, 0.64), frac(h3 * 113.0));
            col += t3 * s3 * 3.9;
        }

        // Physically layered solar corona & star disk
        float sdot = max(dot(d, sun), 0.0);
        float3 sun_tint = float3(1.05, 0.92, 0.74);
        col += sun_tint * (pow(sdot, 14.0) * 0.09 + pow(sdot, 96.0) * 0.48 + pow(sdot, 720.0) * 4.5);
        return make_sky_out(clamp(col, float3(0.0, 0.0, 0.0), float3(24.0, 24.0, 24.0)), sky_mv);
    }

    bool is_atmo = (scene.feature_flags & 128u) != 0u;
    bool is_low_orb = (scene.feature_flags & 256u) != 0u;
    if (is_atmo || is_low_orb) {
        float alt_km = is_low_orb ? max(scene.atmo_rayleigh.w, 18.0) : max(scene.atmo_rayleigh.w, 0.05);
        float mie_d = (scene.atmo_mie_clouds.x > 0.01) ? scene.atmo_mie_clouds.x : 1.15;
        float mie_g = (scene.atmo_mie_clouds.y > 0.01) ? scene.atmo_mie_clouds.y : 0.78;
        float cov   = scene.atmo_mie_clouds.z;
        float spd   = (scene.atmo_mie_clouds.w > 0.001) ? scene.atmo_mie_clouds.w : 1.0;
        float3 gnd_a = (dot(scene.atmo_ground_tint.xyz, float3(1.0, 1.0, 1.0)) > 0.01)
            ? scene.atmo_ground_tint.xyz : float3(0.22, 0.22, 0.20);
        float3 eval_dir = is_low_orb ? normalize(float3(dir.x, max(dir.y, -0.082), dir.z)) : dir;

        if (!is_low_orb && scene.wx_enabled != 0u) {
            // Native DX12/Vulkan Full ImmersiveWeather & Planetary Atmosphere Sky:
            // Supports 37 parametric weather presets, Day/Morning/Dusk/Night time-of-day, volcanic magma under-glow,
            // Haboob/Blizzard horizon walls, sheet lightning, stars/moon/rings, and 9 celestial sky phenomena!
            float h = max(0.0, dir.y);
            float dust = saturate(scene.wx_optics.z);
            float seed = scene.wx_sky_flow.z;
            float3 horizon = max(scene.wx_horizon.rgb, float3(0.001, 0.001, 0.002));
            float3 zenith  = max(scene.wx_zenith.rgb,  float3(0.0005, 0.0008, 0.0018));
            float night_f  = saturate(scene.wx_surface.w);
            float star_vis = saturate(scene.wx_optics.w);
            float sun_glare = saturate(scene.wx_optics.x);
            float mu = max(0.0, dot(dir, sun));
            float warm_sky = smoothstep(-0.04, 0.14, horizon.r - horizon.b);
            float volcanic_sky = max(saturate(scene.wx_volcanic_glow),
                                     smoothstep(0.08, 0.24, horizon.r - horizon.b) * smoothstep(0.20, 0.04, zenith.b));
            float3 sun_tint = lerp(float3(0.94, 0.97, 1.0), float3(1.05, 0.92, 0.74), warm_sky);

            // Physical sky dome gradient + Bruneton low-sun twilight & Belt of Venus scattering
            float3 air = lerp(horizon, zenith, lerp(pow(max(h, 1e-4), lerp(0.54, 0.70, star_vis)), smoothstep(0.02, 0.65, h), dust));
            float sun_y = clamp(sun.y, -0.25, 1.0);
            float twilight = smoothstep(-0.08, 0.14, sun_y) * (1.0 - smoothstep(0.14, 0.44, sun_y)) * sun_glare * (1.0 - dust * 0.65) * warm_sky * (1.0 - night_f * 0.85);
            float anti_mu = max(0.0, dot(dir, -sun));
            float3 sunset_band = float3(1.0, 0.40, 0.12) * (pow(mu, 3.2) * exp(-h * 4.2) * 0.58 * twilight);
            float3 venus_belt  = float3(0.42, 0.18, 0.44) * (pow(anti_mu, 2.0) * exp(-abs(h - 0.13) * 10.5) * 0.26 * twilight);
            float3 sky_air = air + sunset_band + venus_belt;

            // Curved spherical cloud-shell projection (C1-smooth through horizon, zero kink or banding)
            float sh_r = 48.0;
            float h_cl = h + 0.008 * exp(-abs(dir.y) * 26.0);
            float sh_dist = sqrt(sh_r * sh_r * h_cl * h_cl + 2.0 * sh_r + 1.0) - sh_r * h_cl;
            float2 sphere_uv = float2(dir.x, -dir.z) * (sh_dist * 0.205);
            float wind_stretch = 1.0 + min(max(scene.wx_optics.y, 1.0) - 1.0, 2.2) * 0.28;
            float2 flow = scene.wx_sky_flow.xy;
            float2 q_base = (sphere_uv * 1.12 + flow) / float2(wind_stretch, 1.0) + float2(seed, -0.47 * seed);

            float3 morph = scene.wx_formation.xyz;
            float deck = scene.wx_formation.w;
            float cover = clamp(max(scene.wx_horizon.w, cov * 0.65) + 0.24 * deck + 0.08 * morph.y, 0.0, 0.94);
            float horizon_vis = smoothstep(-0.025, 0.075, dir.y);

            // 5-slice volumetric cloud slab raymarch with self-shadowing storm bellies & silver linings
            float cloud_trans = 1.0;
            float cloud_scat = 0.0;
            float cloud_h_sum = 0.0;
            float cloud_d_sum = 0.0;
            float upper_cloud = 0.0;
            float body_n = 0.0;
            float warp_n = 0.0;
            float fine_n = 0.0;
            float fwd_phase = 0.72 * henyey_greenstein(mu, 0.68) + 0.28 * henyey_greenstein(mu, -0.25);
            float phase_lift = clamp(0.45 + 0.95 * fwd_phase, 0.35, 2.35);

            if (horizon_vis > 0.005 && dust < 0.96) {
                float base_warp = vnoise2(q_base * 0.54 + float2(4.7, -2.1));
                float base_body = vnoise2(q_base * 0.95 + float2(base_warp - 0.5, 0.5 - base_warp) * 0.38);
                warp_n = base_warp;
                body_n = base_body;
                [unroll]
                for (int si = 0; si < 5; ++si) {
                    float f_s = (float(si) + 0.5) * 0.20;
                    float alt_sc = 1.0 - f_s * 0.26;
                    float2 qs = (sphere_uv * (1.12 * alt_sc) + flow * (1.0 + f_s * 0.22)) / float2(wind_stretch, 1.0) + float2(seed, -0.47 * seed);
                    float2 qsw = qs + float2(base_warp - 0.5, 0.5 - base_body) * (0.44 + 0.14 * f_s);
                    float macro_n = fbm2_cloud(qsw * 1.05 + float2(f_s * 1.37, -f_s * 0.91));
                    float billow = 1.0 - abs(2.0 * vnoise2(qsw * 2.35 + float2(2.7, -3.1 + f_s * 1.9)) - 1.0);
                    float detail_n = vnoise2(qsw * 4.8 + float2(-1.9, 4.3));
                    float rolls = 0.5 + 0.5 * cos(4.2 * qs.y + 3.8 * base_warp + base_body * 1.4);
                    float shaped = saturate(macro_n * 0.64 + billow * 0.24 + detail_n * 0.12
                        + 0.26 * morph.x * (detail_n - 0.46)
                        + 0.28 * morph.y * (billow - 0.48)
                        + 0.24 * morph.z * (rolls - 0.50));
                    float v_prof = smoothstep(0.0, 0.22, f_s) * (1.0 - smoothstep(0.58 + 0.26 * cover, 1.02, f_s));
                    float thresh = lerp(0.58, 0.24, cover);
                    float local_d = smoothstep(thresh, thresh + 0.28, shaped) * v_prof;
                    if (si >= 3) upper_cloud = max(upper_cloud, local_d);
                    if (si == 2) fine_n = detail_n;
                    if (local_d > 0.004) {
                        float2 sun_step = float2(sun.x, -sun.z) * (0.16 + 0.18 * f_s);
                        float s1 = fbm2_cloud(qsw * 1.05 + sun_step);
                        float s2 = fbm2_cloud(qsw * 1.05 + sun_step * 2.35);
                        float sun_tau = max(0.0, (s1 * 0.58 + s2 * 0.42 - thresh) * 2.6 + cover * 0.65 * (1.0 - f_s * 0.72));
                        float beer = exp(-sun_tau * 1.45);
                        float loc_pow = 1.0 - 0.62 * exp(-sun_tau * 2.5);
                        float multi_s = max(beer * lerp(1.0, loc_pow * 1.45, 0.58), exp(-sun_tau * 0.32) * 0.24);
                        float step_ext = local_d * (0.62 + 0.78 * cover);
                        float step_t = exp(-step_ext);
                        float lit_s = multi_s * phase_lift * (0.42 + 0.78 * f_s);
                        cloud_scat += cloud_trans * lit_s * (1.0 - step_t);
                        cloud_h_sum += cloud_trans * f_s * (1.0 - step_t);
                        cloud_d_sum += cloud_trans * (1.0 - step_t);
                        cloud_trans *= step_t;
                    }
                }
            }

            float cloud = saturate(1.0 - cloud_trans) * horizon_vis;
            if ((scene.feature_flags & 134217728u) != 0u && scene.phase6_clouds.x > 0.02) {
                // Phase 6.3: 3D Volumetric Cloudscape handles the primary multi-scattering cloud layer
                cloud *= 0.14;
            }
            float avg_h = cloud_h_sum / max(cloud_d_sum, 0.001);
            float norm_scat = cloud_scat / max(cloud_d_sum, 0.001);

            // High-altitude wispy cirrus veil drifting above the main cloud slab
            float2 cirrus_q = sphere_uv * 0.78 + flow * 0.34 + float2(-seed * 0.63, seed * 0.81);
            float cirrus_n = vnoise2(cirrus_q) * 0.60 + vnoise2(cirrus_q * 2.45 + float2(3.4, -1.9)) * 0.40;
            float cirrus = smoothstep(0.56, 0.86, cirrus_n) * smoothstep(0.03, 0.24, h) * (1.0 - cloud * 0.88) * (1.0 - dust) * 0.36 * (0.30 + 0.70 * sun_glare);
            float3 cirrus_col = lerp(horizon, float3(1.05, 0.98, 0.90) * (1.0 - night_f * 0.85), 0.58) + sunset_band * 0.92;
            float3 air_cirrus = lerp(sky_air, cirrus_col, cirrus);

            // Sculptural cloud shading: brooding shadowed storm bellies + silver-lined crests + volcanic magma under-glow
            float frosted_air = smoothstep(0.50, 0.80, horizon.b) * smoothstep(0.14, 0.40, zenith.b);
            float storm_mood = smoothstep(0.32, 0.84, cover);
            float3 dark_belly = lerp(lerp(zenith * 0.40, horizon * 0.44, 0.45), lerp(zenith * 0.22, horizon * 0.26, 0.42), storm_mood);
            float3 cloud_dark = lerp(dark_belly, lerp(zenith * 0.72, horizon * 0.82, 0.55), max(frosted_air * 0.68, star_vis * (1.0 - smoothstep(0.02, 0.24, h)) * 0.42));
            float3 cloud_lit = lerp(horizon, get_land_sun_color(scene) * 0.62, 0.52 * sun_glare) + sunset_band * 0.82;
            float silver_lining = pow(mu, 9.0) * cloud * (1.0 - cloud * 0.45) * sun_glare * (0.4 + 0.6 * avg_h);
            float3 magma_glow = float3(1.15, 0.24, 0.03) * (volcanic_sky * (1.0 - avg_h) * (0.38 + 0.62 * cloud) * (1.0 - smoothstep(0.06, 0.58, h)) * 0.82);
            float3 cloud_col = lerp(cloud_dark, cloud_lit, clamp(norm_scat * (0.52 + 0.55 * avg_h), 0.06, 1.25))
                             + float3(1.15, 0.96, 0.74) * (0.46 * silver_lining)
                             + magma_glow;

            float dist_fade = smoothstep(-0.02, 0.16, h);
            float3 cloud_blended = lerp(lerp(horizon, cloud_col, 0.58), cloud_col, dist_fade);
            float3 layer = lerp(air_cirrus, cloud_blended, cloud * (1.0 - dust * 0.82) * (0.74 + 0.24 * cover));

            // Approaching / Active Haboob Sandstorm Dust Wall & Blizzard Squall Shelf along the horizon
            float2 az_dir = normalize(float2(dir.x, -dir.z) + float2(0.0001, 0.0));
            float shelf_az = vnoise2(az_dir * 2.35 + float2(seed * 3.1, flow.x * 0.35));
            float shelf_h = smoothstep(0.0, 0.04, dir.y + 0.04) * (1.0 - smoothstep(0.08 + 0.14 * shelf_az, 0.28 + 0.18 * shelf_az, h));
            float haboob_tex = fbm2_cloud(az_dir * 3.4 + flow * 0.48 + float2(0.0, h * 5.6));
            float haboob_mask = dust * shelf_h * smoothstep(0.18, 0.82, haboob_tex + 0.22);
            float3 haboob_col = lerp(horizon * 0.64, horizon * 1.14 + sun_tint * (0.24 * pow(mu, 4.0)), smoothstep(0.18, 0.85, haboob_tex) * smoothstep(0.0, 0.18, h));
            float3 layer_shelf = lerp(layer, haboob_col, clamp(haboob_mask * 0.78, 0.0, 0.82));

            float glare = min(0.85, sun_glare * lerp(0.24 * pow(mu, 24.0) + 1.45 * smoothstep(0.99935, 0.99985, mu), 0.28 * pow(mu, 5.5) + 0.12 * pow(mu, 36.0), dust) * (1.0 - 0.82 * cloud));
            float veil = dust * (haboob_tex - 0.46) * 0.12 * (1.0 - smoothstep(0.02, 0.46, h));

            // Stars, crescent moon, planetary rings, rain shafts, 22-deg / Prismatic Crystal Halo, Auroras & Celestial Sky Events
            float3 accents = float3(0.0, 0.0, 0.0);
            if (star_vis > 0.01) {
                float3 lat_s = dir * 165.0 + float3(seed, seed, seed);
                float3 cid = floor(lat_s);
                float sh = frac(sin(dot(cid, float3(12.9898, 78.233, 37.719))) * 43758.5453);
                float hk = frac(sin(dot(cid + float3(17.3, 9.1, 4.7), float3(39.346, 11.135, 83.155))) * 24634.6345);
                float3 st_tint = lerp(float3(0.72, 0.86, 1.05), float3(1.05, 0.92, 0.74), hk);
                float pin = (1.0 - smoothstep(0.03, 0.20, length(frac(lat_s) - float3(0.5, 0.5, 0.5)))) * smoothstep(0.82, 0.999, sh);
                accents += st_tint * (star_vis * pin * smoothstep(0.015, 0.28, h) * (1.0 - cloud) * 1.85);
            }
            if (dust < 0.45 && dir.y > 0.04) {
                float m_az = frac(seed * 0.3183) * 6.28318;
                float m_el = 0.22 + frac(seed * 0.713) * 0.34;
                float m_cos = cos(m_el);
                float3 m_dir = normalize(float3(cos(m_az) * m_cos, sin(m_el), -sin(m_az) * m_cos));
                float m_cosa = dot(dir, m_dir);
                float m_rad = 0.032 + frac(seed * 0.517) * 0.028;
                if (m_cosa > (1.0 - m_rad * m_rad * 0.5)) {
                    float3 m_tan = dir - m_dir * m_cosa;
                    float m_dist = saturate(length(m_tan) / max(m_rad, 0.001));
                    float3 m_nrm = normalize(m_tan / max(m_rad, 0.001) + m_dir * sqrt(max(0.0, 1.0 - m_dist * m_dist)));
                    float m_ph = smoothstep(-0.08, 0.28, dot(m_nrm, sun));
                    float m_cr = 0.78 + 0.22 * vnoise2(m_nrm.xz * 14.0 + float2(seed, seed * 1.7));
                    float m_edge = 1.0 - smoothstep(0.90, 1.0, m_dist);
                    float3 m_tint = lerp(float3(0.84, 0.80, 0.74), float3(0.76, 0.84, 0.96), frac(seed * 1.37));
                    float m_vis = m_edge * (1.0 - cloud * 0.92) * (1.0 - dust * 1.8) * smoothstep(0.04, 0.16, h);
                    accents += m_tint * (m_ph * m_cr * (0.42 + 0.52 * star_vis) * m_vis);
                }
            }
            if (scene.wx_sky_flow.w > 0.01 && dir.y > 0.14) {
                // Multi-band astronomical planetary ring arc — fades out cleanly into horizon haze so low sky stays spotless!
                float ring_s = dot(dir, normalize(float3(0.46, 0.81, 0.36))) - 0.17;
                float band = abs(ring_s);
                float ring_env = smoothstep(0.056, 0.032, band) * smoothstep(0.010, 0.022, band);
                float rf = saturate((band - 0.010) / 0.046);
                float ringlets = 0.48 + 0.34 * sin(rf * 34.0 + 0.6) + 0.18 * cos(rf * 74.0 - 1.1);
                float cassini = 1.0 - smoothstep(0.44, 0.50, rf) * (1.0 - smoothstep(0.56, 0.62, rf)) * 0.92;
                float ring_vis = ring_env * ringlets * cassini * smoothstep(0.14, 0.40, h) * (1.0 - cloud * 0.94) * (1.0 - dust * 0.88);
                float3 ring_col = lerp(float3(0.24, 0.22, 0.20), float3(0.34, 0.29, 0.24) * sun_tint, 0.45 + 0.40 * pow(mu, 2.0));
                accents += ring_col * (scene.wx_sky_flow.w * ring_vis * 0.68);
            }
            float low = (1.0 - smoothstep(0.015, 0.28, h)) * smoothstep(-0.10, 0.025, dir.y);
            float shafts = scene.wx_phenomena.x * low * smoothstep(0.38, 0.74, body_n) * (0.22 + 0.46 * fine_n);
            float haze = min(1.0, scene.wx_phenomena.w) * low * (0.24 + 0.18 * warp_n);

            // 22-degree Ice Halo + Sun-Dogs OR Christophsis Prismatic Rainbow Crystalstorm Halo
            float raw_halo = scene.wx_phenomena.y;
            float halo_ring = 1.0 - smoothstep(0.001, 0.014, abs(mu - 0.9272));
            float sundog = pow(max(0.0, 1.0 - abs(dir.y - max(0.04, sun.y)) * 6.5), 2.0) * halo_ring * 1.65;
            float halo = min(1.0, raw_halo) * (halo_ring + sundog) * smoothstep(0.015, 0.14, h) * (1.0 - 0.72 * cloud);
            if (raw_halo > 1.15 && h > 0.01) {
                float p_str = saturate((raw_halo - 1.15) * 1.25);
                float r_ring = 1.0 - smoothstep(0.002, 0.016, abs(mu - 0.918));
                float g_ring = 1.0 - smoothstep(0.002, 0.016, abs(mu - 0.927));
                float b_ring = 1.0 - smoothstep(0.002, 0.016, abs(mu - 0.936));
                float3 prism_ring = float3(r_ring * 1.15, g_ring * 1.10, b_ring * 1.25) + float3(1.1, 0.85, 1.25) * (sundog * 0.65);
                accents += prism_ring * (p_str * smoothstep(0.01, 0.14, h) * 0.92);
            }

            // All 9 Celestial & Atmospheric Sky Phenomena (wx_phenomena.z in 0..5)
            float eclipse_cut = 0.0;
            if (scene.wx_phenomena.z > 0.005) {
                float raw_aur = scene.wx_phenomena.z;
                float rx = dir.x;
                float ry = -dir.z;
                float bow1 = 0.052 + 0.042 * sin(3.4 * rx + seed) + 0.022 * sin(8.5 * ry + 0.42 * flow.x);
                float arc1 = h - bow1;
                float curt1 = smoothstep(-0.022, 0.016, arc1) * (1.0 - smoothstep(0.024, 0.22, arc1));
                float bow2 = 0.135 + 0.052 * cos(2.7 * ry - seed * 1.3) + 0.025 * sin(6.8 * rx - 0.35 * flow.x);
                float arc2 = h - bow2;
                float curt2 = smoothstep(-0.026, 0.018, arc2) * (1.0 - smoothstep(0.026, 0.24, arc2)) * 0.68;
                float stria = 0.42 + 0.78 * vnoise2(float2(rx * 9.2 + ry * 5.4 + flow.x * 0.32, h * 2.1 + seed));

                if (raw_aur > 4.5) {
                    // Planetary Deflector Shield Dome Cascade
                    float sh_str = saturate((raw_aur - 4.5) * 2.0);
                    float sh_t = flow.x + scene.time_sec * 0.35;
                    float2 dome_p = float2(rx, ry) / (max(dir.y, 0.03) + 0.24) * 5.8;
                    float2 hex_r = float2(1.0, 1.73205);
                    float2 hex_h = hex_r * 0.5;
                    float2 ha = frac(dome_p / hex_r) * hex_r - hex_h;
                    float2 hb = frac((dome_p - hex_h) / hex_r) * hex_r - hex_h;
                    float2 hgv = (dot(ha, ha) < dot(hb, hb)) ? ha : hb;
                    float h_dist = max(abs(hgv.x), dot(abs(hgv), normalize(hex_r)));
                    float hex_line = smoothstep(0.41, 0.485, h_dist);
                    float hex_shim = 0.45 + 0.55 * sin(dome_p.x * 1.4 - dome_p.y * 1.2 + sh_t * 1.6);
                    float ic1 = frac(sh_t * 0.26);
                    float ic2 = frac(sh_t * 0.21 + 0.53);
                    float3 id1 = normalize(float3(0.48, 0.42, -0.62));
                    float3 id2 = normalize(float3(-0.56, 0.46, -0.52));
                    float d1 = acos(clamp(dot(dir, id1), -1.0, 1.0));
                    float d2 = acos(clamp(dot(dir, id2), -1.0, 1.0));
                    float rip1 = exp(-pow((d1 - ic1 * 0.65) / 0.045, 2.0)) * (1.0 - ic1) * 1.85 + exp(-d1 * d1 * 55.0) * (1.0 - smoothstep(0.0, 0.38, ic1)) * 2.2;
                    float rip2 = exp(-pow((d2 - ic2 * 0.62) / 0.045, 2.0)) * (1.0 - ic2) * 1.65 + exp(-d2 * d2 * 55.0) * (1.0 - smoothstep(0.0, 0.38, ic2)) * 2.0;
                    float imp = rip1 + rip2;
                    float dome_f = smoothstep(0.015, 0.14, h);
                    float3 sh_base = float3(0.14, 0.62, 1.35) * (hex_line * (0.42 + 0.55 * hex_shim) + 0.09);
                    float3 sh_hit = lerp(float3(0.28, 1.15, 1.85), float3(1.35, 1.65, 1.95), saturate(imp * 0.45)) * (imp * (0.38 + 1.15 * hex_line));
                    accents += (sh_base + sh_hit) * (sh_str * dome_f * 1.22);
                } else if (raw_aur > 4.0) {
                    // Celestial Energy Polarity Shift
                    float mo_str = saturate((raw_aur - 4.0) * 2.0);
                    float mo_t = flow.x + scene.time_sec * 0.25;
                    float mo_pol = 0.5 + 0.5 * sin(mo_t * 0.52);
                    float mo_wash = smoothstep(0.01, 0.35, h) * (1.0 - cloud * 0.42);
                    float3 mo_tint = lerp(float3(0.58, 0.10, 0.92), float3(1.25, 0.92, 0.34), mo_pol);
                    float pw1 = pow(max(0.0, 0.5 + 0.5 * sin(rx * 8.5 - ry * 5.5 + mo_t * 0.25)), 14.0) * exp(-max(0.0, h - 0.04) * 2.6);
                    float pw2 = pow(max(0.0, 0.5 + 0.5 * cos(ry * 7.5 + rx * 6.5 - mo_t * 0.20)), 16.0) * exp(-max(0.0, h - 0.05) * 2.2);
                    float pil_b = (pw1 * 1.35 + pw2 * 1.15) * (0.72 + 0.28 * sin(h * 26.0 - mo_t * 2.2)) * smoothstep(0.01, 0.09, h);
                    float3 pil_c = lerp(float3(1.05, 0.34, 1.95), float3(1.95, 1.62, 0.72), saturate(mo_pol * 0.65 + pw1 * 0.45));
                    accents += mo_tint * (mo_str * mo_wash * 0.48) + pil_c * (mo_str * pil_b * 1.85);
                } else if (raw_aur > 3.5) {
                    // Operation: Cinder Climate Disruption Array Vortex
                    float ci_str = saturate((raw_aur - 3.5) * 2.0);
                    float ci_t = (flow.x + scene.time_sec * 0.35) * 0.65;
                    float ci_n = vnoise2(float2(rx * 5.2 + ci_t * 0.45, ry * 5.2 - ci_t * 0.35));
                    float ci_sw = 0.5 + 0.5 * sin(rx * 9.5 - ry * 7.5 + h * 14.0 - ci_t * 2.2 + ci_n * 4.2) * cos(ry * 8.5 + rx * 6.5 - ci_t * 1.4);
                    float ci_band = smoothstep(0.04, 0.22, h) * (1.0 - smoothstep(0.48, 0.88, h));
                    float ci_arc = pow(ci_sw, 3.6) * ci_band;
                    float3 ci_col = lerp(float3(1.38, 0.20, 0.24), float3(0.34, 1.32, 1.95), smoothstep(0.32, 0.85, ci_sw));
                    accents += ci_col * (ci_str * (ci_arc * 1.65 + ci_band * 0.26));
                } else if (raw_aur > 3.0) {
                    // Prismatic Crystal Polar Borealis
                    float kb_str = saturate((raw_aur - 3.0) * 2.0);
                    float kb_f = (flow.x + scene.time_sec * 0.35) * 0.42;
                    float w1 = 0.06 + 0.055 * sin(rx * 3.6 + ry * 2.4 + kb_f) + 0.028 * sin(ry * 7.8 - kb_f * 1.3);
                    float w2 = 0.14 + 0.068 * cos(rx * 2.9 - ry * 3.2 - kb_f * 0.85) + 0.032 * sin(rx * 8.4 + kb_f * 1.1);
                    float w3 = 0.22 + 0.052 * sin(ry * 4.1 + rx * 3.1 + kb_f * 0.65);
                    float a1 = h - w1; float a2 = h - w2; float a3 = h - w3;
                    float c1 = smoothstep(-0.015, 0.025, a1) * exp(-max(0.0, a1) * 5.4);
                    float c2 = smoothstep(-0.018, 0.030, a2) * exp(-max(0.0, a2) * 4.6) * 0.86;
                    float c3 = smoothstep(-0.022, 0.034, a3) * exp(-max(0.0, a3) * 4.2) * 0.68;
                    float r1 = 0.38 + 0.92 * pow(0.5 + 0.5 * sin(rx * 26.0 + ry * 18.0 + kb_f * 2.1 + vnoise2(float2(rx * 8.0, ry * 8.0)) * 4.2), 2.0);
                    float r2 = 0.42 + 0.88 * pow(0.5 + 0.5 * cos(ry * 22.0 - rx * 16.0 - kb_f * 1.7), 2.0);
                    float kh = saturate((h - 0.06) * 2.4);
                    float3 kb_col = lerp(float3(0.12, 1.95, 1.05), lerp(float3(0.14, 1.35, 1.88), float3(0.82, 0.34, 1.82), smoothstep(0.38, 0.86, kh)), smoothstep(0.06, 0.52, kh));
                    float kb_mask = (c1 * r1 + c2 * r2 + c3 * stria) * smoothstep(0.015, 0.10, h) * (1.0 - cloud * 0.45);
                    accents += kb_col * (kb_str * kb_mask * 1.28);
                } else if (raw_aur > 2.5) {
                    // Total Planetary Eclipse Occultation Disc + Golden Corona
                    float e_str = saturate((raw_aur - 2.5) * 2.0);
                    float3 ecl_dir = normalize(float3(sun.x, clamp(sun.y, 0.14, 0.23), sun.z));
                    float e_mu = dot(dir, ecl_dir);
                    float occ = smoothstep(0.9936, 0.9952, e_mu) * e_str;
                    float cn = 0.72 + 0.56 * vnoise2(float2(rx * 16.0 + flow.x * 0.18, ry * 16.0 - dir.y * 10.0));
                    float c_ring = exp(-pow((e_mu - 0.9932) / 0.0044, 2.0)) * cn * (1.0 - occ * 0.96);
                    float c_out = pow(max(0.0, e_mu), 34.0) * (1.0 - occ) * 0.82;
                    float3 e_right = normalize(cross(float3(0.0, 1.0, 0.0), ecl_dir));
                    float3 e_up = normalize(cross(ecl_dir, e_right));
                    float sx = dot(dir - ecl_dir, e_right);
                    float sy = dot(dir - ecl_dir, e_up);
                    float streamer = exp(-sy * sy * 950.0) * exp(-sx * sx * 18.0) * (1.0 - occ) * 0.95;
                    float twi_r = (1.0 - smoothstep(0.0, 0.24, h)) * smoothstep(-0.04, 0.04, dir.y) * e_str;
                    eclipse_cut = occ;
                    accents += float3(2.15, 1.48, 0.68) * ((c_ring * 2.15 + streamer * 1.35) * e_str)
                             + float3(1.05, 0.56, 0.24) * (c_out * e_str)
                             + float3(0.64, 0.28, 0.20) * (twi_r * 0.58);
                } else if (raw_aur > 2.0) {
                    // Aldhani "The Eye" Celestial Emerald-Gold-Violet River
                    float eye_s = saturate((raw_aur - 2.0) * 2.0);
                    float eye_w = max(curt1, curt2 * 1.15) * stria * smoothstep(0.02, 0.12, h);
                    float3 eye_c = lerp(float3(0.12, 1.25, 0.88), lerp(float3(1.22, 0.96, 0.32), float3(0.68, 0.36, 1.22), smoothstep(0.10, 0.22, max(arc1, arc2))), smoothstep(0.02, 0.11, max(arc1, arc2)));
                    accents += eye_c * (eye_s * eye_w * 1.75);
                } else if (raw_aur > 1.5) {
                    // Crimson Energy Vortex
                    float f_s = saturate((raw_aur - 1.5) * 2.0);
                    float f_m = f_s * max(curt1, curt2) * stria * smoothstep(0.02, 0.14, h);
                    float3 f_c = lerp(float3(0.98, 0.14, 0.34), float3(0.72, 0.16, 0.96), smoothstep(0.02, 0.18, max(arc1, arc2)));
                    accents += f_c * (f_m * 1.55);
                } else if (raw_aur > 1.0) {
                    // Solar Radiation Flare Sky
                    float s_s = saturate((raw_aur - 1.0) * 2.0);
                    float s_m = s_s * max(curt1, curt2) * stria * smoothstep(0.04, 0.22, h) * (1.0 - cloud * 0.45);
                    float3 s_c = lerp(float3(1.15, 0.72, 0.20), float3(1.05, 0.34, 0.58), smoothstep(0.02, 0.20, max(arc1, arc2)));
                    accents += s_c * (s_m * 1.18);
                } else {
                    // Polar Aurora
                    float aur = raw_aur * star_vis * max(curt1, curt2) * stria * (1.0 - cloud * 0.62);
                    float3 a_c = lerp(float3(0.10, 0.86, 0.56), lerp(float3(0.08, 0.58, 0.78), float3(0.28, 0.24, 0.72), smoothstep(0.09, 0.22, max(arc1, arc2))), smoothstep(0.015, 0.11, max(arc1, arc2)));
                    accents += a_c * (aur * 1.35);
                }
            }

            // Blazing Orbital Debris Meteors (1.15..2.05) OR Aldhani Crystal Comets (>2.10)
            if (scene.wx_phenomena.w > 1.15 && h > 0.03) {
                float is_ec = (scene.wx_phenomena.w > 2.10) ? 1.0 : 0.0;
                float m_str = saturate(lerp((scene.wx_phenomena.w - 1.15) * 1.25, (scene.wx_phenomena.w - 2.10) * 1.25, is_ec));
                float2 m_uv = float2(dir.x * 4.2 - dir.z * 3.1, h * 6.8 - (flow.x + scene.time_sec * 0.35) * lerp(1.85, 1.15, is_ec));
                float2 m_cell = floor(m_uv);
                float2 m_loc = frac(m_uv) - float2(0.5, 0.5);
                float m_h = frac(sin(dot(float3(m_cell, seed * 7.0), float3(12.9898, 78.233, 37.719))) * 43758.5453);
                if (m_h > lerp(0.62, 0.48, is_ec)) {
                    float diag = m_loc.x * 0.76 + m_loc.y * 0.65;
                    float perp = abs(m_loc.x * 0.65 - m_loc.y * 0.76);
                    float streak = exp(-perp * perp * 420.0) * smoothstep(-0.42, 0.28, diag) * (1.0 - smoothstep(0.28, 0.44, diag));
                    float head = exp(-((diag - 0.26) * (diag - 0.26) * 120.0 + perp * perp * 280.0));
                    float3 tail_t = lerp(float3(1.35, 0.46, 0.10), float3(0.28, 1.55, 1.18), is_ec);
                    float3 head_t = lerp(float3(1.85, 1.45, 0.92), float3(1.85, 1.65, 0.72), is_ec);
                    accents += (tail_t * streak + head_t * head) * (m_str * smoothstep(0.03, 0.18, h) * 1.45);
                }
            }

            // Dramatic in-cloud volumetric sheet lightning
            if (scene.wx_lightning.w > 0.005) {
                float3 ldir = normalize(scene.wx_lightning.xyz + float3(0.0, 0.0001, 0.0));
                float b_mu = max(0.0, dot(dir, ldir));
                float vein = smoothstep(0.62, 0.92, 1.0 - abs(2.0 * vnoise2(q_base * 3.6 + float2(ldir.x * 9.0, -ldir.z * 9.0)) - 1.0));
                float sheet_p = cloud * (0.28 + 0.88 * pow(b_mu, 2.4)) * (0.58 + 0.72 * fine_n + 0.55 * vein);
                float core_p = pow(b_mu, 7.5) * 0.82 * smoothstep(-0.04, 0.26, dir.y) * (0.45 + 0.65 * upper_cloud);
                accents += get_weather_lightning_tint(scene) * (scene.wx_lightning.w * (sheet_p + core_p) * 1.15);
            }

            float3 radiance = (lerp(layer_shelf, horizon, min(0.68, shafts + haze)) + float3(veil, veil, veil) + sun_tint * glare) * (1.0 - eclipse_cut * 0.98);
            float3 out_sky = max(float3(0.0, 0.0, 0.0), (radiance + accents + float3(0.22, 0.19, 0.15) * halo) * (1.0 - eclipse_cut * 0.995));
            return make_sky_out(clamp(out_sky, float3(0.0, 0.0, 0.0), float3(64.0, 64.0, 64.0)), sky_mv);
        }

        float3 col = eval_bruneton_sky(eval_dir, sun, scene.atmo_rayleigh.xyz, alt_km, mie_d, mie_g, gnd_a, scene.sun_dir_intensity.w);

        if (is_low_orb) {
            float limb_glow = exp(-pow((dir.y + 0.085) * 9.5, 2.0));
            float3 limb_col = float3(0.34, 0.72, 1.0) * (0.48 + 0.35 * max(dot(dir, sun), 0.0)) * scene.sun_dir_intensity.w * 0.38;
            col = col * lerp(1.0, 0.16, smoothstep(0.00, 0.28, dir.y)) + limb_col * limb_glow;
            float3 p_st = dir * 165.0;
            float3 c_st = floor(p_st);
            float3 f_st = frac(p_st) - float3(0.5, 0.5, 0.5);
            float h_st = frac(sin(dot(c_st, float3(12.9898, 78.233, 37.719))) * 43758.5453);
            float3 j_st = float3(frac(h_st * 13.7), frac(h_st * 29.3), frac(h_st * 53.1)) - float3(0.5, 0.5, 0.5);
            float d_st = length(f_st - j_st * 0.42);
            float star = smoothstep(0.962, 0.999, h_st) * exp(-d_st * d_st * 50.0) * smoothstep(0.01, 0.28, dir.y);
            col += lerp(float3(0.78, 0.88, 1.0), float3(1.0, 0.92, 0.78), frac(h_st * 91.0)) * star * 1.95;
            if (dir.y > 0.02 && cov > 0.05) {
                float2 c_uv = (dir.xz / max(dir.y, 0.08)) * 0.38 + float2(scene.time_sec * 0.005 * spd, -scene.time_sec * 0.002 * spd);
                float cir = smoothstep(0.58, 0.86, fbm2_cloud(c_uv) * 0.65 + fbm2_cloud(c_uv * 2.4 + float2(3.1, 1.4)) * 0.35);
                float cir_a = cir * smoothstep(0.02, 0.14, dir.y) * smoothstep(0.52, 0.18, dir.y) * cov * 0.22;
                col = lerp(col, float3(0.90, 0.95, 1.0) * (0.38 + 0.42 * max(sun.y, 0.1)) * scene.sun_dir_intensity.w * 0.34, cir_a);
            }
        } else if (dir.y > 0.025 && cov > 0.02) {
            float c_bot = (scene.atmo_ground_tint.w > 4.0) ? scene.atmo_ground_tint.w : 24.0;
            float c_top = c_bot + 14.0;
            float3 sky_a = lerp(scene.fog_color_density.xyz * 0.55, float3(0.24, 0.44, 0.76), 0.65);
            float3 sun_c = get_land_sun_color(scene);
            float4 cld = march_cloud_slab(float3(0.0, 0.0, 0.0), dir, c_bot, c_top, 460.0, sun, cov, scene.time_sec, spd, sky_a, sun_c, inp.pos.xy);
            float hor_fade = smoothstep(0.025, 0.14, dir.y);
            float cld_a = (1.0 - cld.a) * hor_fade;
            col = col * (1.0 - cld_a) + cld.rgb * hor_fade;
            float2 ci_uv = (dir.xz / max(dir.y, 0.08)) * 0.34 + float2(scene.time_sec * 0.008 * spd, scene.time_sec * 0.004 * spd);
            float cir = smoothstep(0.58, 0.86, fbm2_cloud(ci_uv * float2(1.6, 0.7)) * 0.7 + fbm2_cloud(ci_uv * 2.9) * 0.3);
            float cir_m = cir * cld.a * smoothstep(0.06, 0.25, dir.y) * cov * 0.24;
            col = lerp(col, float3(0.98, 0.96, 0.94) * (0.42 + 0.32 * scene.sun_dir_intensity.w), cir_m);
        }
        return make_sky_out(clamp(col, float3(0.0, 0.0, 0.0), float3(64.0, 64.0, 64.0)), sky_mv);
    }

    float h = saturate(dir.y);
    float fog_lum = dot(scene.fog_color_density.xyz, float3(0.299, 0.587, 0.114));
    float day_t = smoothstep(0.14, 0.52, fog_lum);
    float3 zenith  = lerp(float3(0.020, 0.022, 0.042), float3(0.095, 0.255, 0.580), day_t);
    float3 mid_sky = lerp(float3(0.075, 0.055, 0.055), float3(0.240, 0.440, 0.720), day_t);
    float3 horizon = scene.fog_color_density.xyz * lerp(1.35, 1.12, day_t);
    float3 col = lerp(horizon, mid_sky, smoothstep(0.0, 0.26, h));
    col = lerp(col, zenith, smoothstep(0.22, 0.85, h));
    float sdot = max(dot(dir, sun), 0.0);
    col += float3(1.25, 0.88, 0.52) * (pow(sdot, 10.0) * 0.38 + pow(sdot, 220.0) * 4.2);
    float3 star_cell = floor(dir * 260.0);
    float sh = frac(sin(dot(star_cell, float3(12.9898, 78.233, 37.719))) * 43758.5453);
    col += float3(0.8, 0.9, 1.0) * smoothstep(0.9965, 0.9998, sh) * smoothstep(0.18, 0.62, h) * (1.2 - day_t * 0.95);
    return make_sky_out(col, sky_mv);
}
