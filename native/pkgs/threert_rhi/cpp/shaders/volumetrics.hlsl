// Phase 4: 160x90x64 Temporal Froxel Volumetric Fog, Battle Smoke & Space Nebulae
// Lit by 16K Virtual Shadow Maps (Sun God Rays), 4,096+ Clustered Lights (Projectiles/Explosions),
// and Brixel GI Cascades, with temporal reprojection & in-place HDR compositing.
// Dual-compiled via DXC (-WX -O3) to DXIL and Vulkan 1.3 SPIR-V.
#include "common.hlsli"

cbuffer SceneCB : register(b0) {
    SceneParams scene;
};

cbuffer LightingCB : register(b2) {
    LightingParams lp;
};

struct SmokeDomainsParams {
    float4 center_half[4]; // xyz = world center, w = half-extent
    float4 gain_mode[4];   // x = gain (0 = inactive), y = zero_g (1=space, 0=land), z = density_scale, w = emit_scale
};

cbuffer SmokeDomainsCB : register(b3) {
    SmokeDomainsParams smoke_doms;
};

// ============================================================================
// Pass F1: Inject Froxel Media Density, Sun God-Rays (VSM/CSM), Clustered Lights, GI & 4-Domain Fluid Smoke
// ============================================================================
Texture2D<float>               vsm_phys_atlas  : register(t0);
Texture2DArray<uint>           vsm_page_table  : register(t1);
Texture2DArray<float>          csm_shadow_map  : register(t2);
StructuredBuffer<PointLight>   vol_lights      : register(t3);
StructuredBuffer<uint2>        vol_cl_grid     : register(t4);
StructuredBuffer<uint>         vol_cl_indices  : register(t5);
Texture3D<float4>              vol_gi_near     : register(t6);
Texture3D<float4>              vol_gi_far      : register(t7);
Texture3D<float4>              vol_scat_prev   : register(t8);
Texture3D<float4>              smoke_dom_0     : register(t12);
Texture3D<float4>              smoke_dom_1     : register(t13);
Texture3D<float4>              smoke_dom_2     : register(t14);
Texture3D<float4>              smoke_dom_3     : register(t15);
SamplerComparisonState         vol_sh_samp     : register(s0);
SamplerState                   vol_lin_samp    : register(s1);
RWTexture3D<float4>            vol_scat_out    : register(u0);

float4 sample_smoke_dom_tex(uint idx, float3 uvw) {
    if (idx == 0u) return smoke_dom_0.SampleLevel(vol_lin_samp, uvw, 0.0);
    if (idx == 1u) return smoke_dom_1.SampleLevel(vol_lin_samp, uvw, 0.0);
    if (idx == 2u) return smoke_dom_2.SampleLevel(vol_lin_samp, uvw, 0.0);
    return smoke_dom_3.SampleLevel(vol_lin_samp, uvw, 0.0);
}

float3 froxel_kelvin_ember(float h) {
    float3 c = lerp(float3(0.45, 0.04, 0.005), float3(1.65, 0.36, 0.03), smoothstep(0.05, 0.42, h));
    c = lerp(c, float3(2.45, 1.35, 0.28), smoothstep(0.40, 0.80, h));
    return lerp(c, float3(3.10, 2.75, 2.15), smoothstep(0.78, 1.15, h));
}

float sample_vol_shadow(float3 wp, float cam_dist) {
    if ((scene.feature_flags & 1u) == 0u) return 1.0;
    if ((scene.feature_flags & 32768u) != 0u) {
        // Direct O(1) clipmap selection by camera distance + single-tap hardware comparison!
        uint c = (cam_dist < lp.vsm_extents.x * 1.15) ? 0u
               : ((cam_dist < lp.vsm_extents.y * 1.15) ? 1u
               : ((cam_dist < lp.vsm_extents.z * 1.15) ? 2u : 3u));
        float4 lc = mul_col(lp.vsm_vp[c], float4(wp, 1.0));
        float3 lndc = lc.xyz / max(abs(lc.w), 1e-5);
        float2 suv = float2(lndc.x * 0.5 + 0.5, 0.5 - lndc.y * 0.5);
        if (suv.x > 0.02 && suv.x < 0.98 && suv.y > 0.02 && suv.y < 0.98 && lndc.z > 0.0 && lndc.z < 1.0) {
            float2 pf = suv * float(VSM_VPAGES);
            uint2 pg = min(uint2(pf), uint2(VSM_VPAGES - 1u, VSM_VPAGES - 1u));
            uint pte = vsm_page_table.Load(int4(int2(pg), int(c), 0));
            if ((pte & VSM_PTE_ALLOCATED) != 0u) {
                uint phys = pte & 0x3FFu;
                float2 in_p = clamp(frac(pf), float2(0.01, 0.01), float2(0.99, 0.99));
                float2 auv = (float2(float(phys % VSM_PHYS_X), float(phys / VSM_PHYS_X)) + in_p) / float2(float(VSM_PHYS_X), float(VSM_PHYS_Y));
                return vsm_phys_atlas.SampleCmpLevelZero(vol_sh_samp, auv, saturate(lndc.z - 0.0012));
            }
        }
        return 1.0;
    }
    // Fallback to cascade 1/2 CSM
    float4 lp1 = mul_col(scene.light_vp1, float4(wp, 1.0));
    float3 ndc1 = lp1.xyz / max(abs(lp1.w), 1e-5);
    float2 uv1 = float2(ndc1.x * 0.5 + 0.5, 0.5 - ndc1.y * 0.5);
    if (uv1.x > 0.01 && uv1.x < 0.99 && uv1.y > 0.01 && uv1.y < 0.99 && ndc1.z > 0.0 && ndc1.z < 1.0) {
        return csm_shadow_map.SampleCmpLevelZero(vol_sh_samp, float3(uv1, 1.0), saturate(ndc1.z - 0.001));
    }
    return 1.0;
}

float3 sample_vol_gi(float3 wp) {
    float3 u0 = (wp - lp.gi_near_origin.xyz) / (max(lp.gi_near_origin.w, 0.25) * float3(float(GI_DIM_XZ), float(GI_DIM_Y), float(GI_DIM_XZ)));
    if (all(u0 > float3(0.02, 0.02, 0.02)) && all(u0 < float3(0.98, 0.98, 0.98))) {
        return vol_gi_near.SampleLevel(vol_lin_samp, u0, 0.0).rgb;
    }
    float3 u1 = (wp - lp.gi_far_origin.xyz) / (max(lp.gi_far_origin.w, 0.25) * float3(float(GI_DIM_XZ), float(GI_DIM_Y), float(GI_DIM_XZ)));
    if (all(u1 > float3(0.02, 0.02, 0.02)) && all(u1 < float3(0.98, 0.98, 0.98))) {
        return vol_gi_far.SampleLevel(vol_lin_samp, u1, 0.0).rgb;
    }
    return scene.fog_color_density.xyz * 0.35;
}

[numthreads(4, 4, 4)]
void cs_froxel_inject(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= FROXEL_X || dtid.y >= FROXEL_Y || dtid.z >= FROXEL_Z) return;

    float z_near = max(lp.cluster_params.x, 0.20);
    float z_far  = max(lp.cluster_params.y, z_near + 2.0);
    float j_z = frac(hash31(float3(dtid) + float(lp.lighting_flags.w & 63u) * 0.371));
    float lin_z = slice_to_linear_z(float(dtid.z) + 0.15 + 0.70 * j_z, z_near, z_far, FROXEL_Z);

    float2 uv = (float2(dtid.xy) + 0.5) / float2(float(FROXEL_X), float(FROXEL_Y));
    float ndc_x = uv.x * 2.0 - 1.0;
    float ndc_y = 1.0 - uv.y * 2.0;

    float4 pc_far4 = mul_col(scene.inv_view_proj, float4(0.0, 0.0, 1.0, 1.0));
    float3 cam_fwd = normalize(pc_far4.xyz / max(abs(pc_far4.w), 1e-6) - scene.cam_pos.xyz);
    float4 pf4 = mul_col(scene.inv_view_proj, float4(ndc_x, ndc_y, 1.0, 1.0));
    float3 pf  = pf4.xyz / max(abs(pf4.w), 1e-6);
    float3 view_dir = normalize(pf - scene.cam_pos.xyz);
    float cos_a = max(dot(view_dir, cam_fwd), 0.08);
    float3 wp = scene.cam_pos.xyz + view_dir * (lin_z / cos_a);

    bool is_space  = (scene.feature_flags & 32u) != 0u;
    bool is_studio = (scene.feature_flags & 64u) != 0u;
    bool is_galaxy = (scene.feature_flags & 1024u) != 0u;
    if (is_studio || is_galaxy) {
        vol_scat_out[dtid] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    float base_den = max(lp.vol_params.x, 0.0);
    float h_fall   = max(lp.vol_params.y, 0.005);
    float g_aniso  = clamp(lp.vol_params.z, -0.75, 0.88);
    float smoke_g  = max(lp.vol_params.w, 0.0);
    float nebula_g = max(lp.vol_color.w, 0.0);

    float density = 0.0;
    float space_wisp_cache = 0.0;
    float land_mist_cache = 0.0;
    float land_storm_cache = 0.0;
    float3 medium_albedo = (dot(lp.vol_color.xyz, float3(1.0, 1.0, 1.0)) > 0.02)
        ? lp.vol_color.xyz
        : max(scene.fog_color_density.xyz * 1.45 + float3(0.06, 0.07, 0.09), float3(0.08, 0.10, 0.14));

    if (is_space) {
        // G4/P13/P24: True zero-haze obsidian vacuum baseline + self-shadowing fly-through 3D volumetric
        // nebula gas filaments + combat-illuminated ion clouds & zero-G fluid battle smoke!
        float3 np0 = wp * 0.0038 + float3(scene.time_sec * 0.0055, -scene.time_sec * 0.0022, -scene.time_sec * 0.0040);
        float n0 = vnoise3(np0);
        float3 curl_w = float3(
            vnoise3(np0 * 1.35 + float3(2.3, -1.7, 4.1)) - 0.5,
            vnoise3(np0 * 1.35 + float3(-3.1, 2.9, -1.8)) - 0.5,
            vnoise3(np0 * 1.35 + float3(1.9, -3.4, 2.6)) - 0.5
        );
        float n1 = vnoise3(np0 * 2.25 + curl_w * 2.15);
        float n2 = vnoise3(np0 * 4.40 - curl_w * 1.45 + float3(7.1, 3.3, -5.2));
        float cloud_f = n0 * 0.44 + n1 * 0.36 + n2 * 0.20;
        float ridge1 = 1.0 - abs(n1 * 2.0 - 1.0);
        float ridge2 = 1.0 - abs(n2 * 2.0 - 1.0);
        float filament = ridge1 * ridge1 * ridge1 * 0.72 + ridge2 * ridge2 * ridge2 * 0.42;
        // Dark molecular dust lane absorption carves dramatic 3D silhouettes through fly-through clouds
        float dust_lane = smoothstep(0.56, 0.84, vnoise3(np0 * 1.85 + float3(13.7, -8.9, 6.4)));
        float wisp = (smoothstep(0.56, 0.90, cloud_f) * 0.82 + filament * smoothstep(0.48, 0.84, n0) * 0.62) * (1.0 - 0.60 * dust_lane);
        space_wisp_cache = wisp;
        // Smooth fly-through near fade (keep immediate foreground crisp vacuum while mid/far volumes glow!)
        float dist_fade = smoothstep(130.0, 560.0, lin_z) * smoothstep(4800.0, 1450.0, lin_z);
        density = (wisp * 0.00032 * nebula_g * dist_fade) * base_den;
        float3 sec_hue = (dot(lp.vol_color.xyz, float3(1.0, 1.0, 1.0)) > 0.04)
            ? lp.vol_color.xyz
            : ((dot(scene.atmo_rayleigh.xyz, float3(1.0, 1.0, 1.0)) > 0.04) ? scene.atmo_rayleigh.xyz : float3(0.16, 0.30, 0.58));
        float3 hot_fil = lerp(sec_hue * 1.55, float3(0.96, 0.88, 0.80), 0.36);
        medium_albedo = lerp(sec_hue * (0.64 + 0.58 * n0), hot_fil, saturate(filament * 0.76));
    } else {
        // P8/L6/W1: Live Weather-Responsive Volumetric Fog, Valley Mist, Storm Curtains & Battle Smoke
        float night_f = (scene.wx_enabled != 0u) ? saturate(scene.wx_surface.w) : 0.0;
        float storm_l = (scene.wx_enabled != 0u) ? saturate(scene.wx_storm_level) : 0.0;
        land_storm_cache = storm_l;
        float2 wind_xz = (scene.wx_enabled != 0u) ? scene.wx_wind_fog.xy : float2(6.0, -4.5);
        float h_den = exp(-max(wp.y + 3.0, 0.0) * h_fall);
        float valley_band = exp(-max(wp.y + 4.5, 0.0) * lerp(0.058, 0.024, storm_l));
        float3 mp = wp * 0.016 - float3(wind_xz.x, 0.0, wind_xz.y) * (scene.time_sec * 0.0085);
        float mist_wisp = smoothstep(0.30, 0.82, vnoise3(mp) * 0.65 + vnoise3(mp * 2.2) * 0.35);
        land_mist_cache = mist_wisp;
        float smoke = 0.0;
        if (smoke_g > 0.01 && wp.y < 36.0) {
            float3 sp = wp * 0.072 - float3(wind_xz.x * 0.012, 0.04, wind_xz.y * 0.012) * scene.time_sec;
            smoke = smoothstep(0.45, 0.84, vnoise3(sp)) * exp(-max(wp.y + 1.0, 0.0) * 0.09) * smoke_g;
        }
        float near_clear = smoothstep(lerp(180.0, 52.0, storm_l), lerp(680.0, 260.0, storm_l), lin_z);
        float clear_atten = lerp(0.18, 1.0, smoothstep(0.06, 0.40, storm_l));
        float fog_base = clamp(scene.fog_color_density.w * (0.28 + 0.85 * storm_l), 0.00005, 0.0052) * near_clear * clear_atten;
        float valley_mist = valley_band * mist_wisp * lerp(0.00020, 0.00145, storm_l) * smoothstep(lerp(180.0, 60.0, storm_l), lerp(520.0, 240.0, storm_l), lin_z);
        density = (fog_base * h_den + valley_mist * (1.0 - night_f * 0.34) + smoke * 0.0038) * base_den;
    }

    // Inject multi-domain 3D Navier-Stokes volumetric fluid smoke density & blackbody fire directly into Froxel grid
    float ns_smoke_den = 0.0;
    float3 ns_fire_emit = float3(0.0, 0.0, 0.0);
    [unroll]
    for (uint d = 0u; d < 4u; ++d) {
        float d_gain = smoke_doms.gain_mode[d].x;
        float half_e = smoke_doms.center_half[d].w;
        if (d_gain > 0.01 && half_e > 1.0) {
            float3 rel = (wp - smoke_doms.center_half[d].xyz) / (2.0 * half_e) + float3(0.5, 0.5, 0.5);
            if (all(rel > float3(0.01, 0.01, 0.01)) && all(rel < float3(0.99, 0.99, 0.99))) {
                float3 bd = min(rel, float3(1.0, 1.0, 1.0) - rel);
                float edge_m = smoothstep(0.0, 0.12, min(bd.x, min(bd.y, bd.z)));
                float4 sd = sample_smoke_dom_tex(d, rel);
                float d_loc = sd.x * edge_m * d_gain;
                float h_loc = sd.y * edge_m * d_gain;
                ns_smoke_den += d_loc * smoke_doms.gain_mode[d].z;
                if (h_loc > 0.02) {
                    ns_fire_emit += froxel_kelvin_ember(h_loc * 1.15) * (h_loc * smoke_doms.gain_mode[d].w);
                }
            }
        }
    }
    density += min(ns_smoke_den, 0.14);
    if (ns_smoke_den > 0.002) {
        medium_albedo = lerp(medium_albedo, float3(0.32, 0.30, 0.28), saturate(ns_smoke_den * 18.0));
    }

    uint2 gr_cl = uint2(0u, 0u);
    if ((scene.feature_flags & 8u) != 0u && (scene.feature_flags & 65536u) != 0u) {
        uint cx = min(dtid.x * CLUSTER_X / FROXEL_X, CLUSTER_X - 1u);
        uint cy = min(dtid.y * CLUSTER_Y / FROXEL_Y, CLUSTER_Y - 1u);
        uint cz = min(dtid.z * CLUSTER_Z / FROXEL_Z, CLUSTER_Z - 1u);
        gr_cl = vol_cl_grid[(cz * CLUSTER_Y + cy) * CLUSTER_X + cx];
    }

    float3 L_sun = normalize(scene.sun_dir_intensity.xyz);
    float v_dot_l = dot(view_dir, L_sun);
    float night_v = (!is_space && scene.wx_enabled != 0u) ? saturate(scene.wx_surface.w) : 0.0;
    // Phase 24: Compute horizontal-view & sun-shaft eligibility BEFORE early-out so steep RTS top-down views pay 0.00 ms!
    float horiz_view = (!is_space) ? smoothstep(-0.62, -0.14, view_dir.y) : 0.0;
    bool land_godray_zone = (horiz_view > 0.02 && base_den > 0.02 && night_v < 0.72 && L_sun.y > 0.08 && L_sun.y < 0.88 && lin_z > 32.0 && lin_z < 520.0 && wp.y > -2.0 && wp.y < 72.0 && v_dot_l > -0.25);

    float ns_fire_mag = dot(ns_fire_emit, float3(1.0, 1.0, 1.0));
    if (density < 0.00012 && gr_cl.y == 0u && ns_fire_mag < 0.001 && !land_godray_zone) {
        vol_scat_out[dtid] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    float3 sun_col = is_space ? (float3(1.18, 1.00, 0.82) * scene.sun_dir_intensity.w) : get_land_sun_color(scene);
    float sh_vis = sample_vol_shadow(wp, lin_z);
    if (is_space && density > 0.00005) {
        // P13: Directional 3D cloud self-shadowing along L_sun for sculptural volumetric nebula depth
        float3 sp_sh = (wp + L_sun * 75.0) * 0.0038 + float3(scene.time_sec * 0.0055, -scene.time_sec * 0.0022, -scene.time_sec * 0.0040);
        float sh_d = smoothstep(0.45, 0.88, vnoise3(sp_sh));
        sh_vis *= lerp(1.0, 0.36, sh_d);
    }
    float eff_g = is_space ? max(g_aniso, 0.56) : max(g_aniso, 0.70);
    float phase_sun = henyey_greenstein(v_dot_l, eff_g);
    float3 inscatter = sun_col * sh_vis * phase_sun * (is_space ? 0.36 : (1.42 * (1.0 - night_v * 0.72)));

    // Phase 24: Shadowed Land Canopy / Canyon Volumetric Sun God Rays (heroic low/mid-angle sun shafts, zero top-down stripes or shadow haze!)
    float3 canopy_shaft_scat = float3(0.0, 0.0, 0.0);
    if (land_godray_zone && sh_vis > 0.14) {
        float shaft_z = smoothstep(32.0, 120.0, lin_z) * smoothstep(520.0, 220.0, lin_z);
        float shaft_h = smoothstep(-2.0, 5.0, wp.y) * exp(-max(wp.y - 2.0, 0.0) * 0.038);
        float shaft_ang = henyey_greenstein(v_dot_l, 0.80) * 0.72 + 0.08 * pow(saturate(v_dot_l * 0.5 + 0.5), 2.0);
        float storm_suppress = 1.0 - smoothstep(0.45, 0.90, land_storm_cache) * 0.65;
        float shaft_den = 0.00046 * horiz_view * shaft_z * shaft_h * (0.55 + 0.45 * land_mist_cache) * storm_suppress * (1.0 - night_v * 0.88) * clamp(base_den * 3.5, 0.25, 1.10);
        float3 shaft_tint = lerp(sun_col, sun_col * float3(1.06, 0.98, 0.82), 0.45);
        canopy_shaft_scat = shaft_tint * (sh_vis * shaft_ang * shaft_den);
    }

    // Live sheet-lightning illumination through Land storm mist & precipitation curtains!
    if (!is_space && scene.wx_enabled != 0u && scene.wx_lightning.w > 0.01) {
        float3 ldir_w = normalize(scene.wx_lightning.xyz + float3(0.0, 0.0001, 0.0));
        float l_ph = 0.45 + 0.55 * henyey_greenstein(dot(view_dir, ldir_w), 0.42);
        inscatter += get_weather_lightning_tint(scene) * (scene.wx_lightning.w * l_ph * 1.45);
    }

    // Ambient indirect scatter from Brixel GI cascade (illuminates shadowed fog naturally!)
    float3 gi_amb = ((scene.feature_flags & 131072u) != 0u) ? sample_vol_gi(wp) : (scene.fog_color_density.xyz * 0.45);
    inscatter += gi_amb * (is_space ? 0.16 : lerp(0.30, 0.14, night_v));

    // Local clustered weapon / explosion / thruster lights illuminate nearby battle smoke & fly-through nebulae!
    float3 space_neb_lit = float3(0.0, 0.0, 0.0);
    if ((scene.feature_flags & 8u) != 0u) {
        if ((scene.feature_flags & 65536u) != 0u) {
            uint lim = min(gr_cl.y, 12u);
            float extra_smoke = 0.0;
            float3 smoke_emit = float3(0.0, 0.0, 0.0);
            float neb_gas_k = is_space ? (saturate(nebula_g) * (0.28 + 0.72 * space_wisp_cache) * clamp(base_den * 1.4, 0.25, 1.35)) : 0.0;
            for (uint k = 0u; k < lim; ++k) {
                PointLight pt = vol_lights[vol_cl_indices[gr_cl.x + k]];
                if (pt.color_intensity.w <= 0.0) continue;
                float3 to_l = pt.pos_radius.xyz - wp;
                float d2 = dot(to_l, to_l);
                float r = pt.pos_radius.w;
                if (d2 < r * r) {
                    float d = sqrt(max(d2, 0.001));
                    float att = saturate(1.0 - d / r);
                    att = (att * att) / (d2 + 2.2);
                    float ph = 0.72 * henyey_greenstein(dot(view_dir, to_l / d), 0.48)
                             + 0.28 * henyey_greenstein(dot(view_dir, to_l / d), -0.22);
                    float3 l_contrib = pt.color_intensity.xyz * (pt.color_intensity.w * att * ph * (is_space ? 2.65 : 0.90));
                    inscatter += l_contrib;
                    // Phase 24: Combat broadside / detonation illumination inside 3D Space nebula & ion clouds!
                    if (is_space && neb_gas_k > 0.02) {
                        space_neb_lit += l_contrib * (0.00072 * neb_gas_k);
                    }
                    // P13: Zero-G curled 3D battle smoke ribbons around burning capital hulls & major detonations
                    if (is_space && pt.color_intensity.w > 2.2 && r > 45.0) {
                        float3 rel_s = (wp - pt.pos_radius.xyz) * 0.042;
                        float3 sw = float3(-rel_s.z, rel_s.y * 0.4, rel_s.x) * 0.35;
                        float curl_s = vnoise3(rel_s + sw + float3(scene.time_sec * 0.32, -scene.time_sec * 0.24, scene.time_sec * 0.18));
                        float curl_f = vnoise3(rel_s * 2.15 - sw * 1.4 + float3(curl_s * 1.8, -curl_s * 1.4, curl_s * 1.2));
                        float ribbon = smoothstep(0.42, 0.84, curl_s * 0.55 + curl_f * 0.45) * saturate(1.0 - d / (r * 0.65));
                        float is_fire_l = smoothstep(0.15, 0.65, pt.color_intensity.x - pt.color_intensity.z);
                        extra_smoke += ribbon * saturate(pt.color_intensity.w * att * 0.22) * (0.0024 + 0.0034 * is_fire_l) * smoke_g;
                        smoke_emit += pt.color_intensity.xyz * (ribbon * is_fire_l * saturate(pt.color_intensity.w * att * 0.30) * 0.42);
                    } else {
                        extra_smoke += saturate(pt.color_intensity.w * att * 0.12) * 0.0018 * smoke_g;
                    }
                }
            }
            density += min(extra_smoke, (is_space ? 0.0068 : 0.0045) * max(smoke_g, 0.25));
            inscatter += smoke_emit;
        } else {
            uint lim = min(scene.light_count, 16u);
            for (uint k = 0u; k < lim; ++k) {
                PointLight pt = vol_lights[k];
                if (pt.color_intensity.w <= 0.0) continue;
                float3 to_l = pt.pos_radius.xyz - wp;
                float d2 = dot(to_l, to_l);
                float r = pt.pos_radius.w;
                if (d2 < r * r) {
                    float d = sqrt(max(d2, 0.001));
                    float att = saturate(1.0 - d / r);
                    att = (att * att) / (d2 + 2.2);
                    inscatter += pt.color_intensity.xyz * (pt.color_intensity.w * att * 0.55);
                }
            }
        }
    }

    float3 scat_soft = inscatter / (1.0 + inscatter * 0.22);
    float3 neb_lit_soft = space_neb_lit / (1.0 + space_neb_lit * 0.30);
    float3 scat_curr = safe_hdr3(scat_soft * medium_albedo * density + ns_fire_emit + canopy_shaft_scat + neb_lit_soft, 6.0);
    float4 curr = float4(scat_curr, clamp(density, 0.0, 0.35));

    // Temporal reprojection into previous frame froxel grid for silky noise-free god rays
    bool reset = (scene.temporal_meta.w != 0u) || (lp.vsm_tuning.w > 0.5);
    if (!reset) {
        float4 prev_clip = mul_col(scene.prev_unjittered_vp, float4(wp, 1.0));
        if (prev_clip.w > 0.05) {
            float3 prev_ndc = prev_clip.xyz / prev_clip.w;
            float2 prev_uv = float2(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
            float prev_lin_z = linearize_depth_zo(saturate(prev_ndc.z), z_near, z_far);
            float prev_zf = log(clamp(prev_lin_z, z_near, z_far) / z_near) / max(log(z_far / z_near), 1e-4);
            if (prev_uv.x > 0.0 && prev_uv.x < 1.0 && prev_uv.y > 0.0 && prev_uv.y < 1.0 && prev_zf > 0.0 && prev_zf < 1.0) {
                float edge_w = smoothstep(0.0, 0.08, min(min(prev_uv.x, 1.0 - prev_uv.x), min(prev_uv.y, 1.0 - prev_uv.y)))
                             * smoothstep(0.0, 0.06, min(prev_zf, 1.0 - prev_zf));
                float4 hist = vol_scat_prev.SampleLevel(vol_lin_samp, float3(prev_uv, prev_zf), 0.0);
                curr = lerp(curr, hist, 0.78 * edge_w);
            }
        }
    }
    vol_scat_out[dtid] = curr;
}

// ============================================================================
// Pass F2: Front-to-Back Analytical Froxel Transmittance Ray-March (160x90)
Texture3D<float4>   frox_scat_in  : register(t9);
RWTexture3D<float4> frox_int_out  : register(u1);

[numthreads(8, 8, 1)]
void cs_froxel_integrate(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= FROXEL_X || dtid.y >= FROXEL_Y) return;

    float z_near = max(lp.cluster_params.x, 0.20);
    float z_far  = max(lp.cluster_params.y, z_near + 2.0);

    float3 accum_light = float3(0.0, 0.0, 0.0);
    float  accum_trans = 1.0;
    float  z_prev = z_near;

    for (uint fz = 0u; fz < FROXEL_Z; ++fz) {
        float z_next = slice_to_linear_z(float(fz + 1u), z_near, z_far, FROXEL_Z);
        float ds = max(z_next - z_prev, 0.01);
        z_prev = z_next;

        float4 s = frox_scat_in.Load(int4(int(dtid.x), int(dtid.y), int(fz), 0));
        float sigma_t = max(s.a, 0.0);
        float slice_trans = exp(-sigma_t * ds);
        float3 slice_int = (sigma_t > 1e-5)
            ? (s.rgb * (1.0 - slice_trans) / sigma_t)
            : (s.rgb * ds);

        accum_light += accum_trans * slice_int;
        accum_trans *= slice_trans;
        frox_int_out[uint3(dtid.xy, fz)] = float4(safe_hdr3(accum_light, 16.0), clamp(accum_trans, 0.08, 1.0));
    }
}

// ============================================================================
// Pass F3: In-Place HDR Froxel Volumetric Composite (before Upscaler & Bloom!)
Texture3D<float4>   frox_int_in    : register(t10);
Texture2D<float>    frox_lin_depth : register(t11);
RWTexture2D<float4> frox_hdr_rw    : register(u2);

[numthreads(8, 8, 1)]
void cs_volumetric_apply(uint3 dtid : SV_DispatchThreadID) {
    uint rw = uint(max(scene.viewport_params.x, 1.0));
    uint rh = uint(max(scene.viewport_params.y, 1.0));
    if (dtid.x >= rw || dtid.y >= rh) return;

    float z_near = max(lp.cluster_params.x, 0.20);
    float z_far  = max(lp.cluster_params.y, z_near + 2.0);
    float ld = frox_lin_depth.Load(int3(dtid.xy, 0));
    bool is_sky_px = (ld <= 0.0 || ld >= z_far * 0.96);
    float z_eval = clamp(is_sky_px ? z_far : ld, z_near, z_far);
    float z_norm = log(z_eval / z_near) / max(log(z_far / z_near), 1e-4);

    float2 uv = (float2(dtid.xy) + 0.5) / float2(float(rw), float(rh));
    float4 vol = frox_int_in.SampleLevel(vol_lin_samp, float3(uv, saturate(z_norm)), 0.0);

    // W1: Protect Land sky dome (`sky.hlsl` clouds, stars, auroras, Eclipse, Shield Dome) from being buried
    // under ground froxel fog! Keep smooth horizon mist right along the ridge line, fade cleanly to 0 overhead.
    if (is_sky_px && (scene.feature_flags & 128u) != 0u) {
        float ndc_x = uv.x * 2.0 - 1.0;
        float ndc_y = 1.0 - uv.y * 2.0;
        float4 pf4 = mul_col(scene.inv_view_proj, float4(ndc_x, ndc_y, 1.0, 1.0));
        float3 vdir = normalize(pf4.xyz / max(abs(pf4.w), 1e-6) - scene.cam_pos.xyz);
        float storm_s = (scene.wx_enabled != 0u) ? saturate(scene.wx_storm_level) : 0.0;
        float sky_keep = smoothstep(0.005, lerp(0.11, 0.24, storm_s), max(vdir.y, 0.0));
        float sky_fog_w = (1.0 - sky_keep) * lerp(0.24, 0.78, storm_s);
        vol.rgb *= sky_fog_w;
        vol.a = lerp(1.0, vol.a, sky_fog_w);
    }

    float4 hdr = frox_hdr_rw[dtid.xy];
    float3 out_rgb = safe_hdr3(hdr.rgb * vol.a + vol.rgb, 64.0);
    frox_hdr_rw[dtid.xy] = float4(out_rgb, hdr.a);
}
