// Pass 0: Cached 64x64x6 x 5-Mip RGBA16F Pre-Filtered Radiance Environment Map (PMREM) Compute Baker
#include "common.hlsli"

cbuffer PmremCB : register(b0) {
    float4 sun_dir_intensity;
    float4 fog_color_mode;
    float4 mip_params;
    float4 atmo_rayleigh;
    float4 atmo_mie_clouds;
    float4 atmo_ground_tint;
    float4 wx_meta;      // x = enabled, y = storm_level, z = volcanic_glow, w = night_factor
    float4 wx_zenith;    // rgb = linear zenith, w = fog weight
    float4 wx_horizon;   // rgb = linear horizon, w = cloud cover
    float4 wx_lightning; // xyz = flash dir, w = flash intensity
    float4 wx_optics;    // x = sunGlare, y = stretch, z = dust, w = starVis
    float4 wx_surface;   // x = groundFrost, y = rainLens, z = dustLens, w = nightFactor
};

RWTexture2DArray<float4> dst_cube : register(u0);

float3 cube_dir(uint face, float2 uv) {
    float s = uv.x * 2.0 - 1.0;
    float t = 1.0 - uv.y * 2.0;
    if (face == 0u) return normalize(float3( 1.0,    t,   -s));
    if (face == 1u) return normalize(float3(-1.0,    t,    s));
    if (face == 2u) return normalize(float3(   s,  1.0,   -t));
    if (face == 3u) return normalize(float3(   s, -1.0,    t));
    if (face == 4u) return normalize(float3(   s,    t,  1.0));
    return normalize(float3(-s, t, -1.0));
}

float3 eval_sky_radiance(float3 d) {
    float3 sun = normalize(sun_dir_intensity.xyz);
    float3 fog = fog_color_mode.xyz;
    float mode = fog_color_mode.w;
    float h = saturate(d.y * 0.5 + 0.5);
    float sdot = max(dot(d, sun), 0.0);

    if (mode > 2.5) {
        bool is_lo = mode > 3.5;
        float3 gnd_a = (dot(atmo_ground_tint.xyz, float3(1.0, 1.0, 1.0)) > 0.01)
            ? atmo_ground_tint.xyz : float3(0.22, 0.22, 0.20);
        if (!is_lo && wx_meta.x > 0.5) {
            // Native Weather & Time-of-Day synchronized PMREM IBL (exact match to sky.hlsl!)
            float night_f = saturate(wx_meta.w);
            float cov_w   = saturate(wx_horizon.w);
            float volc_g  = saturate(wx_meta.z);
            float glare_w = saturate(wx_optics.x);
            float dust_w  = saturate(wx_optics.z);
            float3 hz = max(wx_horizon.rgb, float3(0.002, 0.002, 0.004));
            float3 zn = max(wx_zenith.rgb,  float3(0.001, 0.0015, 0.003));
            if (d.y < -0.04) {
                float3 g_bounce = lerp(gnd_a * 0.68, hz * 0.58, 0.38)
                                * lerp(0.55 + 0.45 * max(sun.y, 0.08), 0.14, night_f)
                                * max(sun_dir_intensity.w, 0.20) * 0.48;
                g_bounce += float3(0.65, 0.14, 0.02) * (volc_g * 0.22);
                return clamp(g_bounce, float3(0.002, 0.002, 0.004), float3(4.0, 4.0, 4.0));
            }
            float h_up = max(0.0, d.y);
            float3 sky = lerp(hz, zn, pow(max(h_up, 1e-4), lerp(0.54, 0.72, night_f)));
            // Cloud deck diffuse contribution (darkens storm IBL & reflects volcanic magma glow!)
            float3 cld_avg = lerp(lerp(zn * 0.35, hz * 0.50, 0.5), lerp(hz, float3(0.95, 0.94, 0.92), 0.45 * glare_w), 0.48);
            cld_avg += float3(0.95, 0.22, 0.03) * (volc_g * (1.0 - smoothstep(0.05, 0.65, h_up)) * 0.65);
            sky = lerp(sky, cld_avg, cov_w * (1.0 - dust_w * 0.6) * 0.55 * smoothstep(0.02, 0.30, h_up));
            // Solar lobe + live lightning flash contribution into IBL reflections & diffuse ambient
            float3 sun_lobe = lerp(float3(0.94, 0.97, 1.0), float3(1.15, 0.98, 0.78), smoothstep(-0.04, 0.14, hz.r - hz.b));
            sky += sun_lobe * (pow(sdot, 10.0) * 0.42 + pow(sdot, 96.0) * 1.85) * glare_w * (1.0 - cov_w * 0.78) * (1.0 - night_f * 0.85) * max(sun_dir_intensity.w, 0.15);
            if (wx_lightning.w > 0.02) {
                float b_mu = max(0.0, dot(d, normalize(wx_lightning.xyz + float3(0.0, 0.0001, 0.0))));
                float3 l_tint = lerp(float3(0.72, 0.88, 1.32), float3(1.25, 0.64, 0.96), volc_g);
                sky += l_tint * (wx_lightning.w * (0.28 + 0.72 * pow(b_mu, 2.5)) * 0.95);
            }
            return clamp(sky, float3(0.002, 0.003, 0.005), float3(12.0, 12.0, 12.0));
        }
        if (d.y < -0.04) {
            float3 g_bounce = lerp(gnd_a * 0.72, fog * 0.65, 0.35)
                            * (0.45 + 0.55 * max(sun.y, 0.1)) * sun_dir_intensity.w * 0.42;
            return is_lo ? lerp(g_bounce, float3(0.55, 0.62, 0.72), atmo_mie_clouds.z * 0.45) : g_bounce;
        }
        const float R_bot = 6360.0;
        const float R_top = 6420.0;
        float3 beta_r = ((dot(atmo_rayleigh.xyz, float3(1.0, 1.0, 1.0)) > 0.1)
            ? atmo_rayleigh.xyz : float3(5.802, 13.558, 33.1)) * 0.001;
        float mie_d = (atmo_mie_clouds.x > 0.01) ? atmo_mie_clouds.x : 1.15;
        float ms = mie_d * 0.003996;
        float me = mie_d * 0.004440;
        float alt = is_lo ? max(atmo_rayleigh.w, 14.0) : max(atmo_rayleigh.w, 0.05);
        float3 ro = float3(0.0, R_bot + alt, 0.0);
        float3 rd = normalize(float3(d.x, max(d.y, 0.015), d.z));
        float2 ht = atmo_ray_sphere(ro, rd, R_top);
        float3 sr_acc = float3(0.0, 0.0, 0.0);
        float3 sm_acc = float3(0.0, 0.0, 0.0);
        float or_acc = 0.0;
        float om_acc = 0.0;
        float ds = ht.y * 0.25;
        for (uint i = 0u; i < 4u; ++i) {
            float3 p = ro + rd * ((float(i) + 0.5) * ds);
            float hk = max(length(p) - R_bot, 0.0);
            float dr = exp(-hk / 8.0);
            float dm = exp(-hk / 1.2);
            or_acc += dr * ds;
            om_acc += dm * ds;
            float2 sh = atmo_ray_sphere(p, sun, R_top);
            float s_opt = exp(-hk / 8.0) * sh.y * 0.42;
            float m_opt = exp(-hk / 1.2) * sh.y * 0.22;
            float3 att = exp(-(beta_r * (or_acc + s_opt) + float3(me, me, me) * (om_acc + m_opt)));
            sr_acc += att * dr * ds;
            sm_acc += att * dm * ds;
        }
        float mu = clamp(dot(rd, sun), -1.0, 1.0);
        float ph_r = (3.0 / (16.0 * 3.14159265)) * (1.0 + mu * mu);
        float ph_m = 0.14 + pow(max(mu, 0.0), 8.0) * 1.15;
        float3 sky = (sr_acc * beta_r * ph_r + sm_acc * ms * ph_m) * (sun_dir_intensity.w * 4.2);
        sky += normalize(beta_r + float3(0.001, 0.001, 0.001)) * 0.22 * smoothstep(-0.1, 0.25, sun.y);
        sky = lerp(sky, float3(0.82, 0.85, 0.90) * (0.35 + 0.25 * sun_dir_intensity.w),
                   atmo_mie_clouds.z * 0.24 * smoothstep(0.05, 0.45, rd.y));
        return clamp(sky, float3(0.02, 0.02, 0.02), float3(8.0, 8.0, 8.0));
    }

    if (mode > 1.5) {
        float3 dome = lerp(float3(0.42, 0.44, 0.48), float3(0.92, 0.96, 1.04), smoothstep(0.08, 0.92, h));
        float3 key = float3(1.45, 1.40, 1.32) * pow(sdot, 18.0);
        return dome + key;
    }

    if (mode > 0.5) {
        // G4: Dynamic Sector-Accurate Space PMREM IBL (deep vacuum + sector nebula band + planetshine disc + sun)
        float3 sec_hue = (dot(atmo_rayleigh.xyz, float3(1.0, 1.0, 1.0)) > 0.04)
            ? atmo_rayleigh.xyz : float3(0.14, 0.28, 0.56);
        float neb_gain = (atmo_mie_clouds.w > 0.01) ? atmo_mie_clouds.w : 0.75;
        float gal_y = d.y * 0.86 + d.x * 0.38 - d.z * 0.33;
        float band = exp(-abs(gal_y) * 3.2);
        float3 neb = float3(0.008, 0.012, 0.024) + sec_hue * (band * 0.24 * neb_gain);
        // Planetshine hemisphere reflection on metallic hulls & cockpit glass
        float p_str = saturate(atmo_rayleigh.w);
        float3 p_col = atmo_ground_tint.xyz;
        if (p_str > 0.01 && dot(p_col, float3(1.0, 1.0, 1.0)) > 0.01) {
            float3 p_dir_raw = atmo_mie_clouds.xyz;
            float pl2 = dot(p_dir_raw, p_dir_raw);
            float3 p_dir = (pl2 > 1e-4) ? (p_dir_raw * rsqrt(pl2)) : float3(0.0, -1.0, 0.0);
            float p_disc = smoothstep(-0.10, 0.72, dot(d, p_dir));
            neb += p_col * (p_disc * p_str * 0.62);
        }
        float3 star = float3(1.85, 1.68, 1.42) * (pow(sdot, 22.0) * 0.95 + pow(sdot, 128.0) * 2.2);
        return neb + star;
    }

    float fog_lum = dot(fog, float3(0.299, 0.587, 0.114));
    float day_t = smoothstep(0.14, 0.52, fog_lum);
    float3 zenith = lerp(float3(0.06, 0.05, 0.07), float3(0.11, 0.30, 0.68), day_t);
    float3 horiz = clamp(fog * lerp(1.30, 1.08, day_t) + float3(0.08, 0.09, 0.11) * day_t,
                         float3(0.04, 0.04, 0.04), float3(1.45, 1.45, 1.45));
    float3 sky = lerp(horiz, zenith, pow(saturate(d.y), 0.55));
    float3 gnd = lerp(fog * 0.48, float3(0.16, 0.14, 0.11), 0.35) * (0.65 + 0.35 * saturate(-d.y));
    float3 env = lerp(gnd, sky, smoothstep(-0.08, 0.10, d.y));
    float3 mie = float3(1.40, 1.15, 0.82) * (pow(sdot, 9.0) * 0.48 + pow(sdot, 96.0) * 2.2);
    return env + mie;
}

[numthreads(8, 8, 1)]
void cs_bake_pmrem(uint3 gid : SV_DispatchThreadID) {
    uint dim = uint(mip_params.x + 0.5);
    uint face = gid.z;
    if (gid.x >= dim || gid.y >= dim || face >= 6u) return;

    float2 uv = (float2(float(gid.x), float(gid.y)) + 0.5) / float(dim);
    float3 N = cube_dir(face, uv);
    float rough = clamp(mip_params.y, 0.02, 1.0);
    float3 up_ref = (abs(N.y) < 0.95) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 T = normalize(cross(up_ref, N));
    float3 B = cross(N, T);
    float a = rough * rough;
    float3 acc = float3(0.0, 0.0, 0.0);
    float wsum = 0.0;
    for (uint i = 0u; i < 24u; ++i) {
        float fi = (float(i) + 0.5) / 24.0;
        float phi = float(i) * 2.39996323;
        float cos_t = sqrt((1.0 - fi) / (1.0 + (a * a - 1.0) * fi));
        float sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
        float3 H = T * (cos(phi) * sin_t) + B * (sin(phi) * sin_t) + N * cos_t;
        float3 L = normalize(2.0 * dot(N, H) * H - N);
        float ndl = max(dot(N, L), 0.0);
        if (ndl > 0.0) {
            acc += eval_sky_radiance(L) * ndl;
            wsum += ndl;
        }
    }
    float3 col = (rough > 0.06) ? (acc / max(wsum, 0.001)) : eval_sky_radiance(N);
    dst_cube[uint3(gid.x, gid.y, face)] = float4(clamp(col, float3(0.0, 0.0, 0.0), float3(32.0, 32.0, 32.0)), 1.0);
}
