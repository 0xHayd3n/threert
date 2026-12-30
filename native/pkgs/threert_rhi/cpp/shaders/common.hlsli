// Three-Rattle Native RHI — Shared HLSL SM 6.6 Structures & Physically-Based Helpers
// Dual-compiled via DXC to DXIL (D3D12) and Vulkan 1.3 SPIR-V (-fvk-t/s/b/u-shift).
#ifndef THREERT_RHI_COMMON_HLSLI
#define THREERT_RHI_COMMON_HLSLI

#ifdef __spirv__
#define TR_PUSH_CONSTANT [[vk::push_constant]]
#else
#define TR_PUSH_CONSTANT
#endif

// Explicit column-major 4x4 matrix matching Blood `threert_math.Mat4` and WGSL `mat4x4<f32>`.
// Immune to HLSL row-major / column-major default packing differences across DXIL and SPIR-V.
struct Mat4Cols {
    float4 c0;
    float4 c1;
    float4 c2;
    float4 c3;
};

float4 mul_col(Mat4Cols m, float4 v) {
    return m.c0 * v.x + m.c1 * v.y + m.c2 * v.z + m.c3 * v.w;
}

Mat4Cols blend_skin4(
    Mat4Cols m0, float w0,
    Mat4Cols m1, float w1,
    Mat4Cols m2, float w2,
    Mat4Cols m3, float w3)
{
    Mat4Cols o;
    o.c0 = m0.c0 * w0 + m1.c0 * w1 + m2.c0 * w2 + m3.c0 * w3;
    o.c1 = m0.c1 * w0 + m1.c1 * w1 + m2.c1 * w2 + m3.c1 * w3;
    o.c2 = m0.c2 * w0 + m1.c2 * w1 + m2.c2 * w2 + m3.c2 * w3;
    o.c3 = m0.c3 * w0 + m1.c3 * w1 + m2.c3 * w2 + m3.c3 * w3;
    return o;
}

float4 unpack_rgba8_unorm(uint c) {
    return float4(
        float(c & 0xFFu) * (1.0 / 255.0),
        float((c >> 8u) & 0xFFu) * (1.0 / 255.0),
        float((c >> 16u) & 0xFFu) * (1.0 / 255.0),
        float((c >> 24u) & 0xFFu) * (1.0 / 255.0)
    );
}

float3 safe_hdr3(float3 v, float max_val) {
    bool bad = any(isnan(v)) || any(isinf(v));
    return bad ? float3(0.0, 0.0, 0.0) : clamp(v, float3(0.0, 0.0, 0.0), float3(max_val, max_val, max_val));
}

// Shared structured-buffer layout; must match GpuCullMeshMeta in rhi_internal.h.
struct CullMeshMeta {
    uint  mesh_offset;
    float bound_radius;
    uint  base_vertex;
    uint  first_index;
    uint  index_count;
    uint  first_meshlet;
    uint  meshlet_count;
    uint  mesh_kind;
    uint  bucket_capacity;
};

struct SceneParams {
    Mat4Cols view_proj;
    Mat4Cols inv_view_proj;
    Mat4Cols light_vp;
    float4 cam_pos; // xyz = camera world pos, w = optional 24-bit packed Land sun RGB (r8 | g8<<8 | b8<<16, 127 = 1.0)
    float4 sun_dir_intensity;
    float4 fog_color_density;
    float4 post_params; // x=exposure, y=bloom_strength, z=tonemap(0=AgX,1=ACES), w=bloom_threshold
    uint feature_flags;
    uint light_count;
    uint total_instances;
    float time_sec;
    Mat4Cols light_vp1;
    Mat4Cols light_vp2;
    float4 csm_splits;
    float4 atmo_rayleigh;
    float4 atmo_mie_clouds;
    float4 atmo_ground_tint;
    // Phase 3 ABI v2 temporal, motion-vector & HDR fields (+224B -> 688B total)
    Mat4Cols unjittered_vp;
    Mat4Cols prev_unjittered_vp;
    float4 prev_cam_pos;      // xyz = prev camera world pos, w = prev_time_sec
    float4 jitter_params;     // xy = curr jitter_px, zw = prev jitter_px
    float4 viewport_params;   // xy = render_wh, zw = display_wh
    float4 camera_params;     // x = near, y = far, z = fov_y_rad, w = frame_delta_ms
    float4 hdr_params;        // x = peak_nits, y = paper_white_nits, z = sharpness, w = exposure_bias
    uint4  temporal_meta;     // x = upscaler_active, y = debug_view, z = frame_idx, w = reset_history
    // Native Weather & Atmosphere v1 (+160B -> 848B total, exact match to TrRhiWeatherConfig)
    uint   wx_enabled;
    uint   wx_storm_mode;
    float  wx_storm_level;
    float  wx_volcanic_glow;
    float4 wx_zenith;         // rgb = linear zenith sky color, w = fog tint weight
    float4 wx_horizon;        // rgb = linear horizon sky color, w = cloud cover [0..1]
    float4 wx_optics;         // x = sunGlare, y = windStretch, z = dust/haboob [0..1], w = starVis [0..1]
    float4 wx_formation;      // xyz = cloud morph (detail, billow, rolls), w = low storm deck [0..1]
    float4 wx_phenomena;      // x = rainShafts, y = halo(>1.15 prism), z = aurora/special(0..5), w = haze(>1.15 meteors/>2.1 comets)
    float4 wx_lightning;      // xyz = Y-up flash direction, w = live sheet-lightning flash intensity [0..2]
    float4 wx_sky_flow;       // xy = wind-driven sky/cloud UV flow, z = planet sky seed, w = planetary rings [0..1]
    float4 wx_surface;        // x = groundFrost [0..1], y = rainLens [0..1], z = dustLens [0..1], w = nightFactor [0..1]
    float4 wx_wind_fog;       // xy = live wind (wx, wz) Y-up, z = fogStart, w = fogEnd
    // Reactive Foliage & Battlefield Stamp Map bounds (+16B -> 864B total)
    float4 foliage_stamp_bounds; // x = world_min_x, y = world_min_z, z = inv_world_span, w = active (0/1)
    // Phase 6 Cluster LOD, HDR calibration, Volumetric Clouds & Planetary Rings (+48B -> 912B total)
    float4 phase6_lod_hdr;       // x = cluster_lod_error_px, y = hdr_shadow_lift, z = tonemap_mode, w = cloud_shadow_half_ext
    float4 phase6_clouds;        // x = coverage, y = base_alt, z = top_alt, w = density
    float4 phase6_rings;         // x = ring_intensity, y = ring_tilt_rad, z = cloud_shadow_strength, w = flags
    // Phase 7 GPU Terrain Crater Displacement & Deferred Battle-Scar Decal Ring (+32B -> 944B total)
    float4 crater_map_bounds;    // x = world_min_x, y = world_min_z, z = inv_world_span, w = active_depth_scale (0=off)
    float4 phase7_scars;         // x = active_scar_count, y = scar_heat_scale, z = crater_tex_res, w = flags
    // Phase 23 GPU Virtual Terrain Clipmap & True Refractive Water (+48B -> 992B total)
    float4 phase23_vt_near;      // x = min_x, y = min_z, z = inv_span, w = active (0/1)
    float4 phase23_vt_far;       // x = min_x, y = min_z, z = inv_span, w = active (0/1)
    float4 phase23_water;        // x = refract_active (0/1), y = inv_render_w, z = inv_render_h, w = skirt_blend_enabled
};

struct BattleScarData {
    float4 pos_radius;
    float4 normal_temp;
    float4 birth_cool_seed_flags;
    float4 color_tint;
};

// Computes physical storm lightning flash RGB tint matching Land storm weather family
float3 get_weather_lightning_tint(SceneParams sc) {
    float is_force = smoothstep(1.45, 1.65, sc.wx_phenomena.z) * (1.0 - smoothstep(1.98, 2.05, sc.wx_phenomena.z));
    float is_acid  = smoothstep(0.04, 0.16, sc.wx_horizon.g - max(sc.wx_horizon.r, sc.wx_horizon.b));
    float is_ion   = (sc.wx_storm_mode == 9u || sc.wx_storm_mode == 33u || sc.wx_storm_mode == 36u) ? 1.0 : 0.0;
    float3 base_c  = lerp(float3(0.72, 0.88, 1.32), float3(1.25, 0.64, 0.96), saturate(sc.wx_volcanic_glow));
    base_c = lerp(base_c, float3(0.36, 1.05, 1.52), is_ion);
    base_c = lerp(base_c, float3(0.76, 1.32, 0.34), is_acid);
    return lerp(base_c, float3(1.48, 0.24, 0.68), is_force);
}

// Decodes true planet biome sun color packed in `cam_pos.w` (exact 24-bit IEEE-754 integer mantissa, zero ABI break!).
float3 get_land_sun_color(SceneParams sc) {
    if (sc.cam_pos.w > 1.5) {
        uint pk = uint(sc.cam_pos.w + 0.5);
        float3 tint = float3(
            float(pk & 255u) * (1.0 / 127.0),
            float((pk >> 8u) & 255u) * (1.0 / 127.0),
            float((pk >> 16u) & 255u) * (1.0 / 127.0)
        );
        return clamp(tint, float3(0.35, 0.35, 0.35), float3(1.85, 1.85, 1.85)) * sc.sun_dir_intensity.w;
    }
    return float3(1.18, 1.06, 0.90) * sc.sun_dir_intensity.w;
}

// Computes screen-space UV motion vector `prev_uv - curr_uv` from unjittered current & previous clip positions.
// Matches NVIDIA DLSS (`mvecScale=(1,1)`), AMD FSR 3.1 (`motionVectorScale=renderSize`), Intel XeSS, and built-in TAAU.
float2 compute_uv_motion(float4 curr_clip, float4 prev_clip) {
    float cw = (abs(curr_clip.w) > 1e-5) ? curr_clip.w : ((curr_clip.w < 0.0) ? -1e-5 : 1e-5);
    float pw = (abs(prev_clip.w) > 1e-5) ? prev_clip.w : ((prev_clip.w < 0.0) ? -1e-5 : 1e-5);
    float2 curr_ndc = curr_clip.xy / cw;
    float2 prev_ndc = prev_clip.xy / pw;
    float2 curr_uv = float2(curr_ndc.x * 0.5 + 0.5, 0.5 - curr_ndc.y * 0.5);
    float2 prev_uv = float2(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
    float2 mv = prev_uv - curr_uv;
    bool bad = any(isnan(mv)) || any(isinf(mv));
    return bad ? float2(0.0, 0.0) : clamp(mv, float2(-4.0, -4.0), float2(4.0, 4.0));
}

// Reconstructs positive view-space linear depth from DX12 [0, 1] perspective hardware depth.
float linearize_depth_zo(float d, float z_near, float z_far) {
    float denom = max(z_far - d * (z_far - z_near), 1e-5);
    return (z_near * z_far) / denom;
}

struct InstanceData {
    float4 m0;
    float4 m1;
    float4 m2;
    float4 m3;
    float4 color_emissive;
    float4 mat_meta;
};

struct PointLight {
    float4 pos_radius;
    float4 color_intensity;
};

struct DrawMeta {
    uint mesh_offset;
    uint mesh_id;
    uint skin_base;
    uint pbr_flags;
    uint pbr_albedo_slot;
    uint pbr_normal_slot;
    uint pbr_orm_slot;
    uint pbr_wear_slot;
    float uv_scale;
    float metallic_override;
    float roughness_override;
    float pad_m0;
    float4 base_color;
    float4 emissive_rgb;
};

// Phase 2.1 / 12.2: Per-instance 12-bit skin_slot packed in mat_meta.w bits 10..21 (1-based; 0 = DrawMeta fallback)
uint resolve_instance_skin_base(InstanceData inst, DrawMeta dm) {
    uint packed = uint(inst.mat_meta.w + 0.5);
    uint inst_skin = (packed >> 10u) & 0xFFFu;
    return (inst_skin > 0u) ? ((inst_skin - 1u) * 128u) : dm.skin_base;
}

struct VfxInstance {
    float4 p0_rad;
    float4 p1_kind;
    float4 color_intensity;
};

// --- Fast Procedural Noise, Bruneton Spherical Atmosphere & Volumetric Clouds ---

float hash21(float2 p) {
    float2 q = frac(p * float2(123.34, 456.21));
    float2 r = q + dot(q, q + 45.32);
    return frac(r.x * r.y);
}

float vnoise2(float2 p) {
    float2 i = floor(p);
    float2 f = frac(p);
    float2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + float2(1.0, 0.0));
    float c = hash21(i + float2(0.0, 1.0));
    float d = hash21(i + float2(1.0, 1.0));
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

float fbm2_cloud(float2 p_in) {
    float v = 0.0;
    float a = 0.52;
    float2 p = p_in;
    [unroll]
    for (uint i = 0u; i < 4u; ++i) {
        v += a * vnoise2(p);
        p = float2(p.x * 1.66 - p.y * 1.14 + 4.3, p.x * 1.14 + p.y * 1.66 + 2.1);
        a *= 0.49;
    }
    return v;
}

float2 atmo_ray_sphere(float3 ro, float3 rd, float rad) {
    float b = dot(ro, rd);
    float c = dot(ro, ro) - rad * rad;
    float d = b * b - c;
    if (d < 0.0) return float2(-1.0, -1.0);
    float s = sqrt(d);
    return float2(-b - s, -b + s);
}

float3 eval_bruneton_sky(
    float3 dir,
    float3 sun,
    float3 ray_km,
    float alt_km,
    float mie_den,
    float mie_g,
    float3 gnd_alb,
    float sun_pow)
{
    const float R_bot = 6360.0;
    const float R_top = 6420.0;
    float3 beta_r = ((dot(ray_km, float3(1.0, 1.0, 1.0)) > 0.1) ? ray_km : float3(5.802, 13.558, 33.1)) * 0.001;
    float ms = max(mie_den, 0.20) * 0.003996;
    float me = max(mie_den, 0.20) * 0.004440;
    float3 beta_o = float3(0.650, 1.881, 0.085) * 0.001;
    float alt = clamp(alt_km, 0.02, 42.0);
    float3 ro = float3(0.0, R_bot + alt, 0.0);
    float2 hit_top = atmo_ray_sphere(ro, dir, R_top);
    float2 hit_gnd = atmo_ray_sphere(ro, dir, R_bot);
    float t_max = (hit_gnd.x > 0.0) ? min(hit_top.y, hit_gnd.x) : hit_top.y;
    if (t_max <= 0.0) return float3(0.005, 0.008, 0.018);

    float3 sum_r = float3(0.0, 0.0, 0.0);
    float3 sum_m = float3(0.0, 0.0, 0.0);
    float opt_r = 0.0;
    float opt_m = 0.0;
    float opt_o = 0.0;
    float t_prev = 0.0;
    for (uint i = 1u; i <= 8u; ++i) {
        float f = float(i) / 8.0;
        float t_cur = t_max * (0.28 * f + 0.72 * f * f);
        float ds = t_cur - t_prev;
        float tm = 0.5 * (t_prev + t_cur);
        float3 p = ro + dir * tm;
        float h = max(length(p) - R_bot, 0.0);
        float dr = exp(-h / 8.0);
        float dm = exp(-h / 1.2);
        float doz = max(0.0, 1.0 - abs(h - 25.0) / 15.0);
        opt_r += dr * ds;
        opt_m += dm * ds;
        opt_o += doz * ds;
        float2 sh = atmo_ray_sphere(p, sun, R_top);
        float2 sg = atmo_ray_sphere(p, sun, R_bot);
        if (sg.x <= 0.0 && sh.y > 0.0) {
            float sr = 0.0; float sm = 0.0; float so = 0.0;
            float sds = sh.y * 0.25;
            for (uint j = 0u; j < 4u; ++j) {
                float3 sp = p + sun * ((float(j) + 0.5) * sds);
                float sh_km = max(length(sp) - R_bot, 0.0);
                sr += exp(-sh_km / 8.0) * sds;
                sm += exp(-sh_km / 1.2) * sds;
                so += max(0.0, 1.0 - abs(sh_km - 25.0) / 15.0) * sds;
            }
            float3 tau = beta_r * (opt_r + sr) + float3(me, me, me) * (opt_m + sm) + beta_o * (opt_o + so);
            float3 att = exp(-tau);
            sum_r += att * dr * ds;
            sum_m += att * dm * ds;
        }
        t_prev = t_cur;
    }

    float mu = clamp(dot(dir, sun), -1.0, 1.0);
    float ph_r = (3.0 / (16.0 * 3.14159265)) * (1.0 + mu * mu);
    float g = clamp((mie_g > 0.05) ? mie_g : 0.78, 0.1, 0.94);
    float g2 = g * g;
    float ph_m = (3.0 / (8.0 * 3.14159265)) * ((1.0 - g2) * (1.0 + mu * mu))
               / ((2.0 + g2) * pow(max(1.0 + g2 - 2.0 * g * mu, 0.001), 1.5));
    float3 solar = float3(1.04, 0.98, 0.92) * (sun_pow * 4.4);
    float3 col = (sum_r * beta_r * ph_r + sum_m * ms * ph_m) * solar;

    float3 trans_view = exp(-(beta_r * opt_r + float3(me, me, me) * opt_m + beta_o * opt_o));
    float sun_vis = smoothstep(-0.14, 0.22, sun.y);
    float alt_fade = exp(-max(alt - 2.0, 0.0) / 14.0);
    float3 ms_sky = normalize(beta_r + float3(0.001, 0.001, 0.001))
                  * (0.09 + 0.14 * (1.0 - trans_view.z)) * sun_vis * sun_pow * 0.36 * (0.28 + 0.72 * alt_fade);
    col += ms_sky + gnd_alb * (1.0 - trans_view) * 0.18 * sun_vis * alt_fade;
    if (hit_gnd.x <= 0.0) {
        col += trans_view * float3(1.4, 1.25, 0.98) * smoothstep(0.99935, 0.99985, mu) * sun_pow * 3.2;
    }
    return max(col, float3(0.0, 0.0, 0.0));
}

float cloud_density_at(float2 xz, float h_frac, float cov, float t_sec, float spd) {
    float2 wind = float2(t_sec * 0.030 * spd, t_sec * 0.014 * spd);
    float2 p = xz * 0.034 + wind + float2(h_frac * 0.16, -h_frac * 0.12);
    float2 warp = float2(vnoise2(p * 1.10 + float2(2.4, 7.1)), vnoise2(p * 1.10 + float2(6.8, 1.9))) - float2(0.5, 0.5);
    float base = fbm2_cloud(p + warp * 0.65);
    float billow = fbm2_cloud(p * 2.65 - wind * 0.55 + warp * 0.32);
    float shape = base * 0.76 + billow * 0.24 - h_frac * (1.0 - billow) * 0.20;
    float h_prof = smoothstep(0.0, 0.26, h_frac) * smoothstep(1.0, 0.32, h_frac);
    float thresh = lerp(0.76, 0.34, saturate(cov));
    return max(shape - thresh, 0.0) * h_prof * 4.6;
}

float4 march_cloud_slab(
    float3 ro, float3 rd,
    float y_bot, float y_top, float max_dist,
    float3 sun, float cov, float t_sec, float spd,
    float3 sky_amb, float3 sun_col, float2 frag_xy)
{
    if (abs(rd.y) < 0.025 || cov <= 0.01) return float4(0.0, 0.0, 0.0, 1.0);
    float t0 = (y_bot - ro.y) / rd.y;
    float t1 = (y_top - ro.y) / rd.y;
    float ta = max(min(t0, t1), 0.5);
    float tb = min(max(t0, t1), max_dist);
    if (tb <= ta) return float4(0.0, 0.0, 0.0, 1.0);
    float slab_h = max(y_top - y_bot, 1.0);
    float march_len = min(tb - ta, slab_h * 5.2);
    const uint steps = 18u;
    float dt = march_len / float(steps);
    float inv_h = 1.0 / slab_h;
    float jitter = frac(52.9829189 * frac(dot(frag_xy, float2(0.06711056, 0.00583715))));
    float mu = clamp(dot(rd, sun), -1.0, 1.0);
    float hg = lerp(0.30, 1.48, pow(saturate(mu * 0.5 + 0.5), 3.6)) + pow(max(mu, 0.0), 14.0) * 0.95;

    float3 light = float3(0.0, 0.0, 0.0);
    float trans = 1.0;
    for (uint i = 0u; i < steps; ++i) {
        float tc = ta + (float(i) + jitter) * dt;
        float3 pos = ro + rd * tc;
        float hf = saturate((pos.y - y_bot) * inv_h);
        float d = cloud_density_at(pos.xz, hf, cov, t_sec, spd);
        if (d > 0.004) {
            float3 s1 = pos + sun * (slab_h * 0.36);
            float3 s2 = pos + sun * (slab_h * 0.85);
            float ds1 = cloud_density_at(s1.xz, saturate((s1.y - y_bot) * inv_h), cov, t_sec, spd);
            float ds2 = cloud_density_at(s2.xz, saturate((s2.y - y_bot) * inv_h), cov, t_sec, spd);
            float sun_tau = (ds1 * 0.52 + ds2 * 0.78) * 2.05;
            float beer = exp(-sun_tau);
            float powder = 1.0 - exp(-d * 2.4) * 0.52;
            float3 c_sun = sun_col * (0.20 + 0.80 * beer) * powder * hg * 0.58;
            float3 c_amb = sky_amb * (0.30 + 0.70 * hf);
            float step_a = 1.0 - exp(-d * dt * 0.22);
            light += trans * (c_sun + c_amb) * step_a;
            trans *= (1.0 - step_a);
            if (trans < 0.025) break;
        }
    }
    float dist_fade = exp(-max(ta - 48.0, 0.0) * 0.0026);
    float final_a = 1.0 - (1.0 - trans) * dist_fade;
    return float4(light * dist_fade, final_a);
}

// --- Cook-Torrance GGX BRDF & Screen-Space Cotangent Normal Mapping ---

float3 perturb_normal_cotangent(float3 N, float3 dpx, float3 dpy, float2 duvx, float2 duvy, float3 tn) {
    float3 dp2perp = cross(dpy, N);
    float3 dp1perp = cross(N, dpx);
    float3 T = dp2perp * duvx.x + dp1perp * duvy.x;
    float3 B = dp2perp * duvx.y + dp1perp * duvy.y;
    float max_l2 = max(dot(T, T), dot(B, B));
    if (max_l2 <= 1e-10) return N;
    float invmax = rsqrt(max_l2);
    float3 out_n = T * (invmax * tn.x) + B * (invmax * tn.y) + N * tn.z;
    float ol2 = dot(out_n, out_n);
    return (ol2 > 1e-8) ? (out_n * rsqrt(ol2)) : N;
}

float3 brdf_ggx(float3 N, float3 V, float3 L, float3 albedo, float metallic, float rough) {
    float ndl = max(dot(N, L), 0.0);
    if (ndl <= 0.0) return float3(0.0, 0.0, 0.0);
    float3 H = normalize(L + V);
    float ndv = max(dot(N, V), 0.001);
    float ndh = max(dot(N, H), 0.0);
    float vdh = max(dot(V, H), 0.0);
    float a = max(rough * rough, 0.02);
    float a2 = a * a;
    float denom = ndh * ndh * (a2 - 1.0) + 1.0;
    float D = a2 / (3.14159265 * denom * denom + 0.0001);
    float k = (rough + 1.0) * (rough + 1.0) * 0.125;
    float G = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));
    float3 F0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
    float3 F = F0 + (float3(1.0, 1.0, 1.0) - F0) * pow(saturate(1.0 - vdh), 5.0);
    float3 spec = (D * G * F) / max(4.0 * ndv * ndl, 0.001);
    float3 kd = (float3(1.0, 1.0, 1.0) - F) * (1.0 - metallic);
    return (kd * albedo * 0.31830989 + spec) * ndl;
}

// ============================================================================
// Phase 4: 16K Virtual Shadow Maps, 4,096+ Clustered Lights, Brixel GI & Froxels
// ============================================================================

static const uint VSM_CLIPMAPS      = 4u;
static const uint VSM_VPAGES        = 32u;
static const uint VSM_PAGE_SIZE     = 128u;
static const uint VSM_PHYS_X        = 32u;
static const uint VSM_PHYS_Y        = 32u;
static const uint VSM_PHYS_TOTAL      = 1024u;
static const uint VSM_MAX_DIRTY_PAGES = 512u;
static const uint VSM_PTE_ALLOCATED   = 1024u;
static const uint VSM_PTE_DIRTY     = 2048u;
static const uint VSM_PTE_REQUESTED = 4096u;
static const uint VSM_PTE_CACHED    = 8192u;

static const uint CLUSTER_X          = 16u;
static const uint CLUSTER_Y          = 9u;
static const uint CLUSTER_Z          = 24u;
static const uint CLUSTER_MAX_LIGHTS = 128u;
static const uint CLUSTER_MAX_SCARS  = 32u;

static const uint GI_DIM_XZ = 32u;
static const uint GI_DIM_Y  = 16u;

static const uint FROXEL_X = 160u;
static const uint FROXEL_Y = 90u;
static const uint FROXEL_Z = 64u;

struct LightingParams {
    Mat4Cols vsm_vp[4];
    float4   vsm_extents;      // world half-extents of clipmaps 0..3
    int4     vsm_shift_xy[4];  // x=dx_pages, y=dy_pages, z=invalidate_all, w=clip_idx
    float4   gi_near_origin;   // xyz = near cascade min corner, w = voxel size (2.0)
    float4   gi_far_origin;    // xyz = far cascade min corner, w = voxel size (8.0)
    float4   gi_params;        // x = intensity, y = ao_strength, z = temporal_alpha, w = vsm_bias
    float4   vol_params;       // x = density, y = height_falloff, z = scatter_g, w = smoke_gain
    float4   vol_color;        // xyz = tint, w = nebula_gain
    float4   cluster_params;   // x = z_near, y = z_far, z = log_scale, w = log_bias
    uint4    lighting_flags;   // x = p4_bits, y = unused, z = active_lights, w = frame_idx
    float4   vsm_tuning;       // x = bias, y = softness, z = moving_sphere_count, w = reset_gi
    uint4    terrain_layers[16]; // 64 packed (albedo_id | (normal_id << 16)) .TED terrain splat entries
};

struct VsmDirtyPage {
    uint clip_idx;
    uint vx;
    uint vy;
    uint phys_idx;
};

struct VsmPageDrawPair {
    uint instance_idx;
    uint dirty_page_idx;
};

struct MovingSphere {
    float4 xyz_rad;
};

struct ClusterAabb {
    float4 min_xyz;
    float4 max_xyz;
};

// Logarithmic slice index for Clustered Forward+ [0..23] and Froxel Volumetrics [0..63]
uint compute_log_slice(float lin_z, float z_near, float z_far, uint num_slices) {
    float zc = clamp(lin_z, z_near, z_far);
    float norm = log(zc / max(z_near, 1e-4)) / max(log(z_far / max(z_near, 1e-4)), 1e-4);
    return min(uint(saturate(norm) * float(num_slices)), num_slices - 1u);
}

float slice_to_linear_z(float slice_f, float z_near, float z_far, uint num_slices) {
    float t = saturate(slice_f / float(num_slices));
    return z_near * pow(max(z_far / max(z_near, 1e-4), 1.01), t);
}

float henyey_greenstein(float cos_theta, float g) {
    float g2 = g * g;
    float denom = max(1.0 + g2 - 2.0 * g * cos_theta, 0.001);
    return (1.0 - g2) / (4.0 * 3.14159265 * pow(denom, 1.5));
}

// Fast 3D procedural value noise for battle smoke plumes & space nebulae
float hash31(float3 p) {
    p = frac(p * float3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return frac((p.x + p.y) * p.z);
}

float vnoise3(float3 p) {
    float3 i = floor(p);
    float3 f = frac(p);
    float3 u = f * f * (3.0 - 2.0 * f);
    float n000 = hash31(i + float3(0.0, 0.0, 0.0));
    float n100 = hash31(i + float3(1.0, 0.0, 0.0));
    float n010 = hash31(i + float3(0.0, 1.0, 0.0));
    float n110 = hash31(i + float3(1.0, 1.0, 0.0));
    float n001 = hash31(i + float3(0.0, 0.0, 1.0));
    float n101 = hash31(i + float3(1.0, 0.0, 1.0));
    float n011 = hash31(i + float3(0.0, 1.0, 1.0));
    float n111 = hash31(i + float3(1.0, 1.0, 1.0));
    float nx00 = lerp(n000, n100, u.x);
    float nx10 = lerp(n010, n110, u.x);
    float nx01 = lerp(n001, n101, u.x);
    float nx11 = lerp(n011, n111, u.x);
    float nxy0 = lerp(nx00, nx10, u.y);
    float nxy1 = lerp(nx01, nx11, u.y);
    return lerp(nxy0, nxy1, u.z);
}

// ============================================================================
// Phase 5: Octahedral Normal Encoding & Hardware Ray Tracing Shared Structs
// ============================================================================

float2 oct_encode(float3 n) {
    float l1 = abs(n.x) + abs(n.y) + abs(n.z);
    float3 p = (l1 > 1e-6) ? (n / l1) : float3(0.0, 1.0, 0.0);
    float2 e = p.xy;
    if (p.z < 0.0) {
        float2 s = float2(e.x >= 0.0 ? 1.0 : -1.0, e.y >= 0.0 ? 1.0 : -1.0);
        e = (1.0 - abs(e.yx)) * s;
    }
    return e;
}

float3 oct_decode(float2 e) {
    float3 n = float3(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    float t = saturate(-n.z);
    n.x += (n.x >= 0.0) ? -t : t;
    n.y += (n.y >= 0.0) ? -t : t;
    float l2 = dot(n, n);
    return (l2 > 1e-8) ? (n * rsqrt(l2)) : float3(0.0, 1.0, 0.0);
}

// Matches GpuRtParams (80B)
struct RtParams {
    uint4  rt_flags;   // x=flags(1=refl,2=shad,4=gi,8=half_res), y=trace_w, z=trace_h, w=frame_idx
    float4 rt_tuning;  // x=refl_intensity, y=rough_cutoff, z=max_dist, w=sun_radius
    float4 rt_denoise; // x=shadow_blend, y=rt_gi_intensity, z=temporal_alpha, w=normal_bias
    uint4  rt_aux;     // x=atrous_step, y=reset_history, z=tlas_count, w=render_w
    uint4  rt_aux2;    // x=render_h, y=z_near_bits, z=z_far_bits, w=pad
};

// Matches GpuRtMeshInfo (32B)
struct RtMeshInfo {
    uint base_vertex;
    uint first_index;
    uint mesh_kind;    // 0=rigid, 1=skinned, 2=pbr_ext
    uint skin_slot;
    uint vertex_count;
    uint index_count;
    uint albedo_slot;
    uint pbr_flags;
};

#endif // THREERT_RHI_COMMON_HLSLI
