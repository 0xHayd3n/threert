// Shared PBR Shading Core (used by BOTH Forward Pixel Shaders `pbr.hlsl` AND Compute Visibility Buffer `vbuffer.hlsl`).
// Requires caller to declare: SceneCB (`scene`), LightingCB (`light_p`), `lights`, `shadow_map`, `albedo_array`,
// `normal_array`, `pbr_albedo_array`, `pbr_normal_array`, `pbr_aux_array`, `env_pmrem`, `draw_metas`,
// `vsm_phys_atlas`, `vsm_page_table`, `cluster_grid`, `cluster_indices`, `gi_rad_near`, `gi_rad_far`,
// `foliage_stamp_tex`, `bindless_textures[]`, `shadow_sampler`, `albedo_sampler`, `pbr_sampler`, `pbr_clamp_sampler`.
#ifndef THREERT_PBR_SHADING_HLSLI
#define THREERT_PBR_SHADING_HLSLI

struct PbrShadeResult {
    float4 hdr;
    float2 mv;
    float  reactive;
    float4 gbuf_nrm;
    bool   discarded;
};

PbrShadeResult make_pbr_result(float3 hdr, float2 mv, float reactive, float3 N, float rough, float metallic) {
    PbrShadeResult o;
    o.hdr = float4(hdr, 1.0);
    o.mv = mv;
    o.reactive = reactive;
    o.gbuf_nrm = float4(oct_encode(N), saturate(rough), saturate(metallic));
    o.discarded = false;
    return o;
}

PbrShadeResult make_pbr_water_result(float3 hdr, float2 mv, float reactive, float3 N, float rough, float depth_eff) {
    PbrShadeResult o;
    o.hdr = float4(hdr, 1.0);
    o.mv = mv;
    o.reactive = reactive;
    o.gbuf_nrm = float4(oct_encode(N), saturate(rough), -clamp(depth_eff, 0.005, 1.0));
    o.discarded = false;
    return o;
}

PbrShadeResult make_pbr_discard() {
    PbrShadeResult o;
    o.hdr = float4(0.0, 0.0, 0.0, 0.0);
    o.mv = float2(0.0, 0.0);
    o.reactive = 0.0;
    o.gbuf_nrm = float4(0.0, 0.0, 1.0, 0.0);
    o.discarded = true;
    return o;
}

// Shared reactive foliage wind + persistent GPU stamp displacement (matches vs_pbr_ext, ms_pbr_ext_meshlet & vbuffer)
void apply_foliage_vertex_disp(
    inout float4 world,
    inout float4 prev_world,
    inout float3 inst_rgb,
    float inst_root_y)
{
    float blade_h = clamp(max(world.y - inst_root_y, 0.0), 0.0, 14.0);
    float tip_k = saturate(blade_h * 0.22);
    float storm_w = (scene.wx_enabled != 0u) ? saturate(scene.wx_storm_level) : 0.0;
    float2 live_w = (scene.wx_enabled != 0u) ? scene.wx_wind_fog.xy : float2(8.0, 4.0);
    float w_spd = length(live_w);
    float2 w_dir = (w_spd > 0.5) ? (live_w / w_spd) : float2(0.86, 0.51);
    float wind_gain = 1.0 + storm_w * 1.45 + saturate(w_spd * 0.015) * 0.85;
    float tip_bend = blade_h * (0.042 + 0.018 * tip_k) * wind_gain;
    float w_proj = world.x * w_dir.x + world.z * w_dir.y;
    float w_perp = -world.x * w_dir.y + world.z * w_dir.x;
    float wave_band = 0.55 + 0.45 * sin(w_proj * 0.021 - scene.time_sec * (1.48 + storm_w * 1.85) + sin(w_perp * 0.012) * 0.8);
    float gust_ph = scene.time_sec * (1.85 + storm_w * 2.2) + w_proj * 0.052 + w_perp * 0.035;
    float fine_ph = scene.time_sec * (2.85 + storm_w * 2.6) + world.x * 0.31 + world.z * 0.24;
    float gust_push = (0.35 * storm_w + sin(gust_ph) * 0.72 * wave_band + sin(fine_ph) * 0.28) * tip_bend;
    float cross_push = (cos(gust_ph * 0.84 + 1.1) * 0.48 * wave_band + cos(fine_ph * 0.91 + 0.7) * 0.22) * tip_bend;
    float sway_x = w_dir.x * gust_push - w_dir.y * cross_push;
    float sway_z = w_dir.y * gust_push + w_dir.x * cross_push;

    float2 trample_xz = float2(0.0, 0.0);
    float trample_down = 0.0;
    float blast_char = 0.0;
    if (scene.foliage_stamp_bounds.w > 0.5 && blade_h > 0.06 && blade_h < 12.0) {
        float2 st_uv = (world.xz - scene.foliage_stamp_bounds.xy) * scene.foliage_stamp_bounds.z;
        if (st_uv.x > 0.001 && st_uv.x < 0.999 && st_uv.y > 0.001 && st_uv.y < 0.999) {
            float4 st = foliage_stamp_tex.SampleLevel(pbr_clamp_sampler, st_uv, 0.0);
            trample_xz += st.xy * (blade_h * 0.62);
            trample_down = max(trample_down, saturate(st.z) * blade_h * 0.78);
            blast_char = max(blast_char, saturate(st.w));
        }
    } else if (scene.light_count > 0u && blade_h > 0.08 && blade_h < 9.5) {
        uint t_lim = min(scene.light_count, 24u);
        for (uint ti = 0u; ti < t_lim; ++ti) {
            PointLight tm = lights[scene.light_count - 1u - ti];
            if (tm.color_intensity.w > -0.5) break;
            if (tm.color_intensity.w <= -2.0) continue;
            bool is_blast = (tm.color_intensity.w < -1.52);
            float2 dv = world.xz - tm.pos_radius.xz;
            float r = max(tm.pos_radius.w, 1.0);
            float d2 = dot(dv, dv);
            if (d2 < r * r) {
                float d = sqrt(max(d2, 0.04));
                float fall = saturate(1.0 - d / r);
                float push = pow(fall, is_blast ? 1.15 : 1.45) * blade_h * (is_blast ? 1.15 : 0.85);
                trample_xz += (dv / d) * push;
                trample_down = max(trample_down, fall * blade_h * (is_blast ? 0.84 : 0.42));
                if (is_blast) {
                    blast_char = max(blast_char, smoothstep(0.08, 0.72, fall));
                }
            }
        }
    }
    world.x += sway_x + trample_xz.x;
    world.z += sway_z + trample_xz.y;
    world.y -= trample_down;
    float p_wave = 0.55 + 0.45 * sin(prev_world.x * 0.021 + prev_world.z * 0.015 - scene.prev_cam_pos.w * 1.48);
    float p_gust = scene.prev_cam_pos.w * 1.85 + prev_world.x * 0.052 + prev_world.z * 0.039;
    float p_fine = scene.prev_cam_pos.w * 2.85 + prev_world.x * 0.31 + prev_world.z * 0.24;
    prev_world.x += (sin(p_gust) * 0.72 * p_wave + sin(p_fine) * 0.28) * tip_bend + trample_xz.x;
    prev_world.z += (cos(p_gust * 0.84 + 1.1) * 0.72 * p_wave + cos(p_fine * 0.91 + 0.7) * 0.28) * tip_bend * 0.76 + trample_xz.y;
    prev_world.y -= trample_down;
    if (blast_char > 0.01) {
        inst_rgb = lerp(inst_rgb, float3(0.11, 0.09, 0.07), blast_char * 0.82);
    }
}

// Phase 7.3: Shared GPU Terrain Crater & Footfall Vertex Displacement (matches vs_pbr_ext, ms_pbr_ext_meshlet & vbuffer)
void apply_terrain_crater_disp(inout float4 world, inout float4 prev_world) {
    if (scene.crater_map_bounds.w <= 0.01) return;
    float2 cr_uv = (world.xz - scene.crater_map_bounds.xy) * scene.crater_map_bounds.z;
    if (cr_uv.x > 0.001 && cr_uv.x < 0.999 && cr_uv.y > 0.001 && cr_uv.y < 0.999) {
        float4 cr = terrain_crater_tex.SampleLevel(pbr_clamp_sampler, cr_uv, 0.0);
        float dh = cr.r * scene.crater_map_bounds.w;
        world.y += dh;
        prev_world.y += dh;
    }
}

// Phase 7.2 + Phase 13.1: Clustered O(1) Deferred Projected Battle-Scar Decal Ring
// Uses the 16x9x24 3D frustum cluster grid (`scar_cluster_grid` / `scar_cluster_indices`) so pixels
// only evaluate scars inside their own 3D frustum cell (0..4 typical) instead of scanning all 1,024!
void apply_deferred_battle_scars(
    float4 clip_pos,
    float4 curr_clip,
    float3 world_pos,
    float3 N_geom,
    inout float3 N,
    inout float3 albedo,
    inout float rough,
    inout float metallic,
    inout float3 em_out)
{
    uint scar_cnt = uint(scene.phase7_scars.x + 0.5);
    if (scar_cnt == 0u) return;
    float heat_scale = max(scene.phase7_scars.y, 0.0);

    bool use_cl = (scene.feature_flags & 65536u) != 0u;
    uint base_off = 0u;
    uint lim = 0u;
    if (use_cl) {
        float2 screen_uv = saturate(clip_pos.xy / max(scene.viewport_params.xy, float2(1.0, 1.0)));
        uint cx = min(uint(screen_uv.x * float(CLUSTER_X)), CLUSTER_X - 1u);
        uint cy = min(uint(screen_uv.y * float(CLUSTER_Y)), CLUSTER_Y - 1u);
        float z_near = max(light_p.cluster_params.x, 0.05);
        float z_far  = max(light_p.cluster_params.y, z_near + 1.0);
        float lin_z  = max(curr_clip.w, z_near);
        uint cz = compute_log_slice(lin_z, z_near, z_far, CLUSTER_Z);
        uint cid = cx + cy * CLUSTER_X + cz * (CLUSTER_X * CLUSTER_Y);
        uint2 cl = scar_cluster_grid[cid];
        base_off = cl.x;
        lim = min(cl.y, CLUSTER_MAX_SCARS);
        if (lim == 0u) return;
    } else {
        lim = min(scar_cnt, 64u);
    }

    for (uint k = 0u; k < lim; ++k) {
        uint si = use_cl ? scar_cluster_indices[base_off + k] : k;
        BattleScarData s = battle_scars[si];
        float r = s.pos_radius.w;
        if (r <= 0.05) continue;
        float3 d = world_pos - s.pos_radius.xyz;
        float d2 = dot(d, d);
        if (d2 >= r * r) continue;

        float nd = dot(N_geom, s.normal_temp.xyz);
        if (nd < 0.15) continue;

        float seed = s.birth_cool_seed_flags.z;
        float2 np = float2(world_pos.x + world_pos.y * 0.45, world_pos.z - world_pos.y * 0.35);
        float jn = vnoise2(np * (1.8 / max(r, 1.0)) + float2(seed * 13.7, seed * 7.9));
        float dist = sqrt(max(d2, 1e-6));
        float tn = (dist / r) / (0.84 + jn * 0.32);
        if (tn >= 1.0) continue;

        float char_m = smoothstep(1.0, 0.14, tn) * saturate(s.color_tint.a) * smoothstep(0.15, 0.55, nd);
        if (char_m <= 0.005) continue;

        // Permanent charred carbonized blast mark + matte roughness
        bool is_space_scar = ((scene.feature_flags & 32u) != 0u) || ((scene.feature_flags & 256u) != 0u);
        albedo = lerp(albedo, float3(0.024, 0.021, 0.019), char_m * 0.92);
        rough = lerp(rough, 0.95, char_m * 0.88);
        metallic = lerp(metallic, 0.06, char_m * 0.78);

        // Radial crater-lip bump perturbation
        float rim_bump = exp(-pow((tn - 0.68) * 6.2, 2.0)) * char_m * 0.34;
        float3 rad_dir = d / max(dist, 0.02);
        N = normalize(N + rad_dir * rim_bump);

        // Phase 24: Heavy orbital hull impacts expose recessed internal deck girders + breach rim
        float breach_open = 0.0;
        float girder_mask = 0.0;
        if (is_space_scar && r >= 2.2 && tn < 0.62) {
            float inner_hole = smoothstep(0.56, 0.18, tn) * char_m;
            float2 gp = np * (5.2 / max(r, 2.2)) + float2(seed * 5.7, -seed * 4.3);
            float gx = smoothstep(0.14, 0.04, abs(frac(gp.x) - 0.5));
            float gy = smoothstep(0.14, 0.04, abs(frac(gp.y) - 0.5));
            girder_mask = saturate(max(gx, gy)) * inner_hole;
            breach_open = inner_hole * (1.0 - girder_mask * 0.88);
            // Recessed dark interior void with exposed torn steel ribs
            albedo = lerp(albedo, float3(0.008, 0.007, 0.007), breach_open * 0.94);
            albedo = lerp(albedo, float3(0.09, 0.095, 0.105), girder_mask * 0.78);
            metallic = lerp(metallic, 0.68, girder_mask * 0.65);
            rough = lerp(rough, 0.42, girder_mask * 0.55);
        }

        // Kelvin blackbody cooling curve: dark charred obsidian pit veined with molten orange-gold fissures
        float age = max(scene.time_sec - s.birth_cool_seed_flags.x, 0.0);
        float cool_dur = max(s.birth_cool_seed_flags.y, 1.5);
        float heat = saturate(s.normal_temp.w * exp(-age / cool_dur)) * heat_scale;
        if (heat > 0.025 || (is_space_scar && breach_open > 0.08 && age < cool_dur * 3.2)) {
            float cn1 = vnoise2(np * (3.8 / max(r, 1.0)) + float2(seed * 21.3, -seed * 15.1));
            float cn2 = vnoise2(np * (8.4 / max(r, 1.0)) + float2(-seed * 11.7 + cn1 * 1.4, seed * 19.3));
            float vein1 = 1.0 - smoothstep(0.0, 0.14, abs(cn1 - 0.5));
            float vein2 = 1.0 - smoothstep(0.0, 0.11, abs(cn2 - 0.5));
            float cracks = saturate(vein1 * 0.85 + vein2 * 0.55);
            float rim_glow = exp(-pow((tn - 0.58) * (is_space_scar ? 10.0 : 8.5), 2.0)) * (0.28 + 0.62 * cracks);
            float core_glow = smoothstep(0.78, 0.08, tn) * (0.12 + 0.88 * cracks) + smoothstep(0.28, 0.0, tn) * 0.32;
            float molten_m = saturate(core_glow + rim_glow) * char_m;

            uint sflags = uint(s.birth_cool_seed_flags.w + 0.5);
            float3 glow_c;
            if ((sflags & 8u) != 0u) {
                glow_c = lerp(float3(0.08, 0.38, 1.35), float3(0.45, 0.88, 1.75), saturate(heat * 1.1));
            } else {
                float3 low_c  = float3(0.65, 0.06, 0.008);
                float3 mid_c  = float3(1.55, 0.38, 0.025);
                float3 high_c = float3(2.35, 1.15, 0.24);
                glow_c = lerp(low_c, mid_c, smoothstep(0.05, 0.55, heat));
                glow_c = lerp(glow_c, high_c, smoothstep(0.55, 1.0, heat));
                glow_c *= lerp(float3(1.0, 1.0, 1.0), max(s.color_tint.rgb, float3(0.2, 0.2, 0.2)), 0.30);
            }
            em_out += glow_c * (molten_m * heat * 1.50);

            if (is_space_scar && breach_open > 0.05) {
                // Lingering internal deck fire behind exposed girders + flickering damaged conduit sparks!
                float deck_fade = saturate(exp(-age / max(cool_dur * 2.4, 4.0))) * heat_scale;
                float fire_pulse = 0.72 + 0.28 * sin(scene.time_sec * 8.5 + seed * 17.0 + cn1 * 6.0);
                em_out += float3(1.65, 0.44, 0.06) * (breach_open * (0.45 + 0.55 * cn2) * fire_pulse * deck_fade * 0.95);
                float spark_t = frac(scene.time_sec * (1.7 + frac(seed * 7.1) * 1.4) + seed * 11.3);
                float spark_burst = smoothstep(0.84, 0.96, spark_t) * smoothstep(1.0, 0.96, spark_t);
                float spark_spot = exp(-pow((tn - 0.52) * 16.0, 2.0)) * smoothstep(0.76, 0.94, cn2) * char_m;
                em_out += float3(0.55, 0.92, 1.85) * (spark_spot * spark_burst * deck_fade * 2.4);
            }
        }
    }
}

// --- Phase 4: 16K Virtual Shadow Maps (5-Tap Rotated Poisson PCF + Cross-Clipmap Blend) ---

float2 sample_vsm_clipmap(uint c, float3 world_pos, float3 N, float3 L, float2 frag_xy) {
    float ext = max(light_p.vsm_extents[c], 1.0);
    float texel_w = ext / 2048.0;
    float bias_m = max(light_p.vsm_tuning.x, 0.2);
    float ndl_cl = saturate(dot(N, L));
    float slope_s = 1.0 + (1.0 - ndl_cl) * 2.6;
    float3 bias_pos = world_pos + N * (texel_w * (2.6 + (1.0 - ndl_cl) * 4.2) * bias_m) + L * (texel_w * 1.35 * bias_m);
    float4 lpos = mul_col(light_p.vsm_vp[c], float4(bias_pos, 1.0));
    float3 ndc = lpos.xyz / max(abs(lpos.w), 1e-5);
    float2 suv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    float edge = min(min(suv.x, 1.0 - suv.x), min(suv.y, 1.0 - suv.y));
    if (edge <= 0.008 || ndc.z <= 0.0 || ndc.z >= 1.0) {
        return float2(1.0, 0.0);
    }

    float2 pf = suv * float(VSM_VPAGES);
    uint2 pg = min(uint2(pf), uint2(VSM_VPAGES - 1u, VSM_VPAGES - 1u));
    uint pte = vsm_page_table.Load(int4(int2(pg), int(c), 0));
    if ((pte & VSM_PTE_ALLOCATED) == 0u) {
        return float2(1.0, 0.0);
    }

    uint phys = pte & 0x3FFu;
    float2 tile_org = float2(float(phys % VSM_PHYS_X), float(phys / VSM_PHYS_X));
    float2 in_px = frac(pf) * float(VSM_PAGE_SIZE);
    float2 inv_atlas = float2(1.0 / float(VSM_PHYS_X * VSM_PAGE_SIZE), 1.0 / float(VSM_PHYS_Y * VSM_PAGE_SIZE));
    float2 tile_px_org = tile_org * float(VSM_PAGE_SIZE);

    float ref_z = saturate(ndc.z - 0.00042 * slope_s * (1.0 + float(c) * 0.55) * bias_m);
    float soft_r = 1.65 * max(light_p.vsm_tuning.y, 0.25);

    float ign = frac(52.9829189 * frac(dot(frag_xy, float2(0.06711056, 0.00583715))));
    float ang = ign * 6.2831853;
    float ca = cos(ang);
    float sa = sin(ang);

    static const float2 kPoisson5[5] = {
        float2( 0.000,  0.000),
        float2( 0.640,  0.260),
        float2(-0.260,  0.640),
        float2(-0.640, -0.260),
        float2( 0.260, -0.640)
    };

    float sum = 0.0;
    [unroll]
    for (uint i = 0u; i < 5u; ++i) {
        float2 p = kPoisson5[i];
        float2 rot = float2(p.x * ca - p.y * sa, p.x * sa + p.y * ca) * soft_r;
        float2 cl_px = clamp(in_px + rot, float2(0.5, 0.5), float2(float(VSM_PAGE_SIZE) - 0.5, float(VSM_PAGE_SIZE) - 0.5));
        float2 auv = (tile_px_org + cl_px) * inv_atlas;
        sum += vsm_phys_atlas.SampleCmpLevelZero(shadow_sampler, auv, ref_z);
    }

    float vis = sum * 0.20;
    float cov = smoothstep(0.008, 0.075, edge);
    return float2(vis, cov);
}

float2 sample_cascade_pcf3x3(int c_idx, Mat4Cols lvp, float bias_scale, float3 world_pos, float3 N, float3 L) {
    float3 bias_pos = world_pos + N * (0.09 * bias_scale) + L * (0.045 * bias_scale);
    float4 lpos = mul_col(lvp, float4(bias_pos, 1.0));
    float3 ndc = lpos.xyz / lpos.w;
    float2 suv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    float edge = min(min(suv.x, 1.0 - suv.x), min(suv.y, 1.0 - suv.y));
    bool in_bounds = edge > 0.004 && ndc.z > 0.0 && ndc.z < 1.0;
    const float texel = 1.0 / 2048.0;
    float ref_z = saturate(ndc.z - 0.00045 * bias_scale);
    float sum = 0.0;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            float2 off = float2(float(dx), float(dy)) * texel;
            sum += shadow_map.SampleCmpLevelZero(shadow_sampler, float3(saturate(suv + off), float(c_idx)), ref_z);
        }
    }
    float vis = in_bounds ? (sum * 0.11111111) : 1.0;
    float cov = in_bounds ? smoothstep(0.004, 0.065, edge) : 0.0;
    return float2(vis, cov);
}

float sample_shadow_pcf3x3(float3 world_pos, float3 N, float3 L, float2 frag_xy) {
    if ((scene.feature_flags & 1u) == 0u) return 1.0;
    if ((scene.feature_flags & 32768u) != 0u) {
        float cam_dist = length(world_pos - scene.cam_pos.xyz);
        [unroll]
        for (uint c = 0u; c < VSM_CLIPMAPS; ++c) {
            if (c < 3u && cam_dist > light_p.vsm_extents[c] * 1.35) continue;
            float2 v0 = sample_vsm_clipmap(c, world_pos, N, L, frag_xy);
            if (v0.y > 0.001) {
                if (v0.y < 0.99 && c + 1u < VSM_CLIPMAPS) {
                    float2 v1 = sample_vsm_clipmap(c + 1u, world_pos, N, L, frag_xy);
                    if (v1.y > 0.001) {
                        return lerp(v1.x, v0.x, v0.y);
                    }
                }
                return v0.x;
            }
        }
        return 1.0;
    }
    if (scene.csm_splits.x < 0.0) {
        return 1.0;
    }
    if (scene.csm_splits.x <= 0.0) {
        return sample_cascade_pcf3x3(0, scene.light_vp, 1.15, world_pos, N, L).x;
    }
    float2 s0 = sample_cascade_pcf3x3(0, scene.light_vp,  0.62, world_pos, N, L);
    float2 s1 = sample_cascade_pcf3x3(1, scene.light_vp1, 1.15, world_pos, N, L);
    float2 s2 = sample_cascade_pcf3x3(2, scene.light_vp2, 2.35, world_pos, N, L);
    float far_vis = lerp(1.0, s2.x, s2.y);
    float mid_vis = lerp(far_vis, s1.x, s1.y);
    return lerp(mid_vis, s0.x, s0.y);
}

float3 eval_dynamic_lights(
    float4 clip_pos,
    float4 curr_clip,
    float3 world_pos,
    float3 N,
    float3 V,
    float3 albedo,
    float metallic,
    float rough,
    float att_bias,
    uint legacy_cap)
{
    if ((scene.feature_flags & 8u) == 0u || (scene.light_count == 0u && (scene.feature_flags & 536870912u) == 0u)) {
        return float3(0.0, 0.0, 0.0);
    }
    float3 acc = float3(0.0, 0.0, 0.0);
    if ((scene.feature_flags & 65536u) != 0u) {
        float2 screen_uv = saturate(clip_pos.xy / max(scene.viewport_params.xy, float2(1.0, 1.0)));
        uint cx = min(uint(screen_uv.x * float(CLUSTER_X)), CLUSTER_X - 1u);
        uint cy = min(uint(screen_uv.y * float(CLUSTER_Y)), CLUSTER_Y - 1u);
        float z_near = max(light_p.cluster_params.x, 0.05);
        float z_far  = max(light_p.cluster_params.y, z_near + 1.0);
        float lin_z  = max(curr_clip.w, z_near);
        uint cz = compute_log_slice(lin_z, z_near, z_far, CLUSTER_Z);
        uint cid = cx + cy * CLUSTER_X + cz * (CLUSTER_X * CLUSTER_Y);
        uint2 cl = cluster_grid[cid];
        uint cnt = min(cl.y, 32u);
        for (uint i = 0u; i < cnt; ++i) {
            uint li = cluster_indices[cl.x + i];
            PointLight pt = lights[li];
            if (pt.color_intensity.w <= 0.0) continue;
            float3 to_l = pt.pos_radius.xyz - world_pos;
            float d2 = dot(to_l, to_l);
            float r = pt.pos_radius.w;
            if (d2 < r * r && dot(N, to_l) > 0.0) {
                float d = sqrt(max(d2, 0.0001));
                float ratio = d / r;
                float r2 = ratio * ratio;
                float win = max(1.0 - r2 * r2, 0.0);
                float att = (win * win) / (d2 + att_bias);
                acc += brdf_ggx(N, V, to_l / d, albedo, metallic, rough) * pt.color_intensity.xyz * (pt.color_intensity.w * att);
            }
        }
        return acc;
    }

    uint lc = min(scene.light_count, legacy_cap);
    for (uint li = 0u; li < lc; ++li) {
        PointLight pt = lights[li];
        if (pt.color_intensity.w <= 0.0) continue;
        float3 to_l = pt.pos_radius.xyz - world_pos;
        float d2 = dot(to_l, to_l);
        float r = pt.pos_radius.w;
        if (d2 < r * r) {
            float d = sqrt(max(d2, 0.0001));
            float ratio = d / r;
            float r2 = ratio * ratio;
            float win = max(1.0 - r2 * r2, 0.0);
            float att = (win * win) / (d2 + att_bias);
            acc += brdf_ggx(N, V, to_l / d, albedo, metallic, rough) * pt.color_intensity.xyz * (pt.color_intensity.w * att);
        }
    }
    return acc;
}

float4 sample_brixel_gi(float3 world_pos, float3 N) {
    if ((scene.feature_flags & 131072u) == 0u) {
        return float4(0.0, 0.0, 0.0, 1.0);
    }
    float3 sample_p = world_pos + N * 0.85;
    float3 dims = float3(float(GI_DIM_XZ), float(GI_DIM_Y), float(GI_DIM_XZ));
    float3 u0 = (sample_p - light_p.gi_near_origin.xyz) / (max(light_p.gi_near_origin.w, 0.25) * dims);
    float3 u1 = (sample_p - light_p.gi_far_origin.xyz)  / (max(light_p.gi_far_origin.w,  0.25) * dims);

    float4 gi0 = float4(0.0, 0.0, 0.0, 0.0);
    float4 gi1 = float4(0.0, 0.0, 0.0, 0.0);
    float w0 = 0.0;
    float w1 = 0.0;
    if (all(u0 > float3(0.01, 0.01, 0.01)) && all(u0 < float3(0.99, 0.99, 0.99))) {
        gi0 = gi_rad_near.SampleLevel(pbr_clamp_sampler, u0, 0.0);
        float3 d0 = min(u0, 1.0 - u0);
        w0 = smoothstep(0.01, 0.14, min(d0.x, min(d0.y, d0.z)));
    }
    if (all(u1 > float3(0.01, 0.01, 0.01)) && all(u1 < float3(0.99, 0.99, 0.99))) {
        gi1 = gi_rad_far.SampleLevel(pbr_clamp_sampler, u1, 0.0);
        float3 d1 = min(u1, 1.0 - u1);
        w1 = smoothstep(0.01, 0.14, min(d1.x, min(d1.y, d1.z)));
    }

    float4 blended = lerp(gi1 * w1, gi0, w0);
    float occ = saturate(blended.a);
    float sdf_ao = lerp(1.0, 1.0 - occ * 0.58, saturate(light_p.gi_params.y));
    float3 bounce = blended.rgb * max(light_p.gi_params.x, 0.0);
    return float4(bounce, sdf_ao);
}

float apply_specular_aa_grad(float3 dnx, float3 dny, float rough) {
    float var = clamp(0.25 * (dot(dnx, dnx) + dot(dny, dny)), 0.0, 0.18);
    return clamp(sqrt(rough * rough + min(2.0 * var, 0.18)), 0.06, 0.98);
}

// Phase 24: True 3D ray-box interior parallax rooms for illuminated hull viewports & bridges
float3 eval_interior_parallax_window(float3 world_pos, float3 V, float3 N, float3 base_rgb, float cell_scale) {
    float3 an = abs(N);
    float3 tU = (an.x > an.z) ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
    float3 tV = (an.y > 0.72) ? float3(0.0, 0.0, 1.0) : float3(0.0, 1.0, 0.0);
    float2 plane_p = float2(dot(world_pos, tU), dot(world_pos, tV)) * cell_scale;
    float2 room_id = floor(plane_p);
    float2 uv = frac(plane_p) * 2.0 - float2(1.0, 1.0);
    float rU = dot(-V, tU);
    float rV = dot(-V, tV);
    float rD = max(0.16, abs(dot(-V, N)));
    float depth_d = 1.38;
    float tBack = depth_d / rD;
    float tSideU = (sign(rU) - uv.x) / ((abs(rU) > 1e-4) ? rU : (rU >= 0.0 ? 1e-4 : -1e-4));
    float tSideV = (sign(rV) - uv.y) / ((abs(rV) > 1e-4) ? rV : (rV >= 0.0 ? 1e-4 : -1e-4));
    float tHit = min(tBack, min(max(tSideU, 0.0), max(tSideV, 0.0)));
    float2 hit_uv = clamp(uv + float2(rU, rV) * tHit, float2(-1.0, -1.0), float2(1.0, 1.0));
    float hit_depth = saturate(tHit * rD / depth_d);
    float is_back  = step(0.96, hit_depth);
    float is_ceil  = step(0.90, hit_uv.y) * (1.0 - is_back);
    float is_floor = step(0.90, -hit_uv.y) * (1.0 - is_back);
    float is_side  = (1.0 - is_back) * (1.0 - is_ceil) * (1.0 - is_floor);
    float seed  = hash21(room_id);
    float seed2 = hash21(room_id + float2(9.1, 4.7));
    float seed3 = hash21(room_id + float2(19.3, -7.2));
    float occ   = step(0.16, seed);

    // Overhead recessed deck light strips + illuminated bulkhead panels + glossy deck floor reflection
    float ceil_lamp = is_ceil * smoothstep(0.68, 0.10, abs(hit_uv.x)) * (0.85 + 0.65 * smoothstep(0.25, 0.75, abs(sin(hit_depth * 6.283)))) * 1.65;
    float floor_ref = is_floor * smoothstep(0.62, 0.08, abs(hit_uv.x)) * (1.0 - hit_depth * 0.55) * 0.42;
    float bulkhead_rib = 0.78 + 0.22 * smoothstep(0.08, 0.24, abs(frac(hit_depth * 2.5) - 0.5));
    float back_panel = is_back * (0.48 + 0.52 * smoothstep(0.10, 0.22, abs(hit_uv.x))) * lerp(0.55, 1.15, hit_uv.y * 0.5 + 0.5);
    float side_wall  = is_side * (1.0 - hit_depth * 0.56) * lerp(0.52, 1.05, hit_uv.y * 0.5 + 0.5) * bulkhead_rib;

    // Subtle command console / status pip glints along lower back wall on bridge/ops decks
    float console_band = is_back * smoothstep(-0.78, -0.45, hit_uv.y) * smoothstep(-0.08, -0.35, hit_uv.y);
    float console_pip = console_band * smoothstep(0.68, 0.94, hash21(floor(hit_uv * 6.0) + room_id * 3.1)) * (0.70 + 0.30 * sin(scene.time_sec * (2.5 + seed3 * 4.0) + seed2 * 12.0));

    // Authentic multi-deck palette: warm amber crew quarters, cool cyan command bridges, crisp alabaster hangars
    float3 warm_deck = float3(1.04, 0.78, 0.46);
    float3 cyan_deck = float3(0.52, 0.86, 1.18);
    float3 deck_tint = (seed2 > 0.64) ? cyan_deck : lerp(warm_deck, float3(0.98, 0.94, 0.86), step(0.40, seed2) * 0.55);
    float3 pip_col = (seed2 > 0.64) ? float3(1.15, 0.76, 0.32) : float3(0.42, 0.92, 1.25);

    // Metallic viewport mullion frame + subtle recessed frame depth shading
    float mullion = smoothstep(0.055, 0.135, 1.0 - abs(uv.x)) * smoothstep(0.055, 0.135, 1.0 - abs(uv.y));
    float room_l = ceil_lamp + floor_ref + back_panel + side_wall;
    float3 room_rgb = base_rgb * deck_tint * room_l + pip_col * (console_pip * 0.85);
    return room_rgb * mullion * (0.30 + 0.70 * occ);
}

float3 eval_clearcoat_lobe(float3 N, float3 V, float3 L, float3 sun_col, float shadow, float coat_w, float coat_rough) {
    if (coat_w <= 0.005) return float3(0.0, 0.0, 0.0);
    float ndl = max(dot(N, L), 0.0);
    if (ndl <= 0.001) return float3(0.0, 0.0, 0.0);
    float ndv = max(dot(N, V), 0.001);
    float3 H = normalize(V + L);
    float ndh = max(dot(N, H), 0.0);
    float vdh = max(dot(V, H), 0.0);
    float a = coat_rough * coat_rough;
    float a2 = a * a;
    float d = ndh * ndh * (a2 - 1.0) + 1.0;
    float D = a2 / (3.14159265 * d * d + 1e-5);
    float k = (coat_rough + 1.0) * (coat_rough + 1.0) * 0.125;
    float G = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));
    float F = 0.04 + 0.96 * pow(1.0 - vdh, 5.0);
    return sun_col * (D * G * F / max(4.0 * ndv * ndl, 1e-4) * ndl * shadow * coat_w);
}

// Phase 24: 2-Octave beveled orbital hull plating, micro-greeble rivets/vents, seam cavity AO & roughness breakup
void apply_space_hull_detail(
    float2 uv,
    float3 albedo_in,
    float cam_dist,
    float3 N_geom,
    float3 dpx,
    float3 dpy,
    float2 duvx,
    float2 duvy,
    inout float3 N,
    inout float3 albedo,
    inout float rough,
    inout float metallic,
    inout float ao)
{
    float fade = smoothstep(1480.0, 150.0, cam_dist);
    if (fade <= 0.01) return;

    // Mask gently off saturated faction liveries & very dark shadow recesses
    float cmax = max(albedo_in.r, max(albedo_in.g, albedo_in.b));
    float cmin = min(albedo_in.r, min(albedo_in.g, albedo_in.b));
    float sat_h = (cmax - cmin) / max(cmax, 0.001);
    float livery_m = 1.0 - smoothstep(0.24, 0.52, sat_h) * 0.72;
    float eff_fade = fade * livery_m;

    // Octave 1: Macro beveled hull armor plates
    float2 p1 = uv * 22.0;
    float2 cell1 = floor(p1);
    float2 f1 = frac(p1);
    float h1 = hash21(cell1);
    float seam1_x = smoothstep(0.0, 0.044, min(f1.x, 1.0 - f1.x));
    float seam1_y = smoothstep(0.0, 0.044, min(f1.y, 1.0 - f1.y));
    float seam1 = seam1_x * seam1_y;
    float bev1_x = (smoothstep(0.036, 0.095, f1.x) - smoothstep(0.905, 0.964, f1.x)) * 2.0 - 1.0;
    float bev1_y = (smoothstep(0.036, 0.095, f1.y) - smoothstep(0.905, 0.964, f1.y)) * 2.0 - 1.0;
    float2 grad_xy = float2(
        (1.0 - seam1_x) * (f1.x < 0.5 ? -1.0 : 1.0) * 0.28 + bev1_x * 0.055,
        (1.0 - seam1_y) * (f1.y < 0.5 ? -1.0 : 1.0) * 0.28 + bev1_y * 0.055
    );

    // Octave 2 (Close-up < 540u): Sub-plate micro-greeble seams, corner rivets & hull vent louvers
    float close_f = smoothstep(540.0, 95.0, cam_dist) * livery_m;
    float micro_ao = 1.0;
    float micro_r = 0.0;
    if (close_f > 0.01) {
        float2 p2 = uv * 68.0 + float2(h1 * 3.0, -h1 * 2.0);
        float2 cell2 = floor(p2);
        float2 f2 = frac(p2);
        float h2 = hash21(cell2 + float2(13.7, 7.3));
        float s2x = smoothstep(0.0, 0.052, min(f2.x, 1.0 - f2.x));
        float s2y = smoothstep(0.0, 0.052, min(f2.y, 1.0 - f2.y));
        float seam2 = s2x * s2y;
        // Corner micro-rivets on armor plate corners
        float2 corner_d = abs(abs(f2 - 0.5) - float2(0.36, 0.36));
        float rivet = 1.0 - smoothstep(0.035, 0.070, length(corner_d));
        // Occasional recessed louver vents on select sub-panels
        float has_vent = step(0.84, h2) * smoothstep(0.14, 0.24, min(f2.x, 1.0 - f2.x)) * smoothstep(0.18, 0.28, min(f2.y, 1.0 - f2.y));
        float louver = has_vent * (0.5 + 0.5 * sin(f2.y * 37.7));
        float brushed = (vnoise2(uv * float2(180.0, 52.0)) - 0.5) * 0.14;
        grad_xy += float2(
            (1.0 - s2x) * (f2.x < 0.5 ? -1.0 : 1.0) * 0.15 + brushed,
            (1.0 - s2y) * (f2.y < 0.5 ? -1.0 : 1.0) * 0.15 + louver * 0.22 - brushed
        ) * close_f;
        micro_ao = lerp(1.0, lerp(0.80, 1.0, seam2) * (1.0 - rivet * 0.22) * (1.0 - louver * 0.32), close_f);
        micro_r = ((h2 - 0.5) * 0.12 + (1.0 - seam2) * 0.12 + louver * 0.18) * close_f;
    }

    float grain = (vnoise2(uv * 96.0) - 0.5) * 0.14;
    float3 tn_det = normalize(float3(
        (grad_xy.x + grain) * eff_fade,
        (grad_xy.y - grain) * eff_fade,
        1.0
    ));
    N = perturb_normal_cotangent(N, dpx, dpy, duvx, duvy, tn_det);

    float luma = dot(albedo_in, float3(0.2126, 0.7152, 0.0722));
    float panel_tone = lerp(0.89, 1.09, h1) * lerp(0.80, 1.0, seam1);
    albedo *= lerp(1.0, panel_tone, eff_fade * 0.62) * lerp(1.0, micro_ao, 0.55);
    ao *= lerp(1.0, lerp(0.72, 1.02, seam1) * lerp(0.78, 1.06, smoothstep(0.06, 0.65, luma)), eff_fade * 0.68) * micro_ao;
    rough = clamp(rough + ((h1 - 0.5) * 0.20 + (1.0 - seam1) * 0.18) * eff_fade + micro_r, 0.11, 0.94);
    metallic = saturate(metallic + (h1 - 0.45) * 0.16 * eff_fade);
}

float3 eval_space_planetshine(float3 N, float3 V, float3 L, float3 albedo, float metallic, float rough, float3 sun_col) {
    float p_str = saturate(scene.atmo_rayleigh.w);
    float3 p_col = scene.atmo_ground_tint.xyz;
    float3 out_c = float3(0.0, 0.0, 0.0);
    float ndv = clamp(dot(N, V), 0.001, 1.0);
    if (p_str > 0.01 && dot(p_col, float3(1.0, 1.0, 1.0)) > 0.01) {
        float3 p_dir_raw = scene.atmo_mie_clouds.xyz;
        float pl2 = dot(p_dir_raw, p_dir_raw);
        float3 p_dir = (pl2 > 1e-4) ? (p_dir_raw * rsqrt(pl2)) : float3(0.0, -1.0, 0.0);
        float ndp = dot(N, p_dir);
        float p_wrap = saturate(ndp * 0.54 + 0.46);
        float ventral_rim = pow(1.0 - ndv, 2.4) * saturate(ndp * 0.65 + 0.35);
        out_c += albedo * p_col * (p_wrap * p_str * 0.42 * (1.0 - metallic * 0.50));
        out_c += brdf_ggx(N, V, p_dir, albedo, metallic, clamp(rough + 0.15, 0.18, 0.94)) * p_col * (p_str * 0.52);
        out_c += p_col * lerp(float3(0.18, 0.18, 0.20), albedo, 0.55) * (ventral_rim * p_str * (0.16 + 0.22 * metallic));
    }
    float rim = pow(1.0 - ndv, 3.8) * saturate(dot(N, L) * 0.55 + 0.45);
    out_c += sun_col * lerp(float3(0.06, 0.08, 0.12), albedo, 0.5) * (rim * 0.22);
    return out_c;
}

// Phase 23: Sample 2-level GPU Virtual Terrain Clipmap (Slice 0 = near 512u, Slice 1 = far 2560u)
bool select_terrain_vt_slice(
    float2 wxz,
    float2 dpx_xz,
    float2 dpy_xz,
    out float4 out_geom,
    out float  out_slice,
    out float2 out_uv,
    out float2 out_duvx,
    out float2 out_duvy)
{
    out_geom = float4(0.0, 0.0, 0.0, 0.0);
    out_slice = 0.0;
    out_uv = float2(0.0, 0.0);
    out_duvx = float2(0.0, 0.0);
    out_duvy = float2(0.0, 0.0);

    if (scene.phase23_vt_near.w > 0.5) {
        float2 uv0 = (wxz - scene.phase23_vt_near.xy) * scene.phase23_vt_near.z;
        if (uv0.x > 0.015 && uv0.x < 0.985 && uv0.y > 0.015 && uv0.y < 0.985) {
            float4 g0 = terrain_vt_geom.SampleLevel(pbr_clamp_sampler, float3(uv0, 0.0), 0.0);
            if (g0.a > 0.85) {
                float2 gx0 = dpx_xz * scene.phase23_vt_near.z;
                float2 gy0 = dpy_xz * scene.phase23_vt_near.z;
                out_geom = g0;
                out_slice = 0.0;
                out_uv = uv0;
                out_duvx = gx0;
                out_duvy = gy0;
                return true;
            }
        }
    }
    if (scene.phase23_vt_far.w > 0.5) {
        float2 uv1 = (wxz - scene.phase23_vt_far.xy) * scene.phase23_vt_far.z;
        if (uv1.x > 0.015 && uv1.x < 0.985 && uv1.y > 0.015 && uv1.y < 0.985) {
            float4 g1 = terrain_vt_geom.SampleLevel(pbr_clamp_sampler, float3(uv1, 1.0), 0.0);
            if (g1.a > 0.85) {
                float2 gx1 = dpx_xz * scene.phase23_vt_far.z;
                float2 gy1 = dpy_xz * scene.phase23_vt_far.z;
                out_geom = g1;
                out_slice = 1.0;
                out_uv = uv1;
                out_duvx = gx1;
                out_duvy = gy1;
                return true;
            }
        }
    }
    return false;
}

void apply_land_terrain_skirt(
    float3 wp, float3 N_geom, float foot_h,
    inout float3 albedo, inout float rough, inout float metallic, inout float ao)
{
    if (foot_h >= -2.0 && foot_h <= 6.5) {
        float eff_h = foot_h;
        float3 gnd = scene.atmo_ground_tint.xyz;
        bool used_vt_soil = false;
        // Phase 23: Fast 1-2 tap clipmap contact lookup ONLY inside the ground contact band (skips 95% of geometry!)
        if (scene.phase23_water.w > 0.5 && scene.phase23_vt_near.w > 0.5) {
            float2 uv0 = (wp.xz - scene.phase23_vt_near.xy) * scene.phase23_vt_near.z;
            float sl = -1.0;
            float2 suv = float2(0.0, 0.0);
            if (uv0.x > 0.015 && uv0.x < 0.985 && uv0.y > 0.015 && uv0.y < 0.985) {
                sl = 0.0; suv = uv0;
            } else if (scene.phase23_vt_far.w > 0.5) {
                float2 uv1 = (wp.xz - scene.phase23_vt_far.xy) * scene.phase23_vt_far.z;
                if (uv1.x > 0.015 && uv1.x < 0.985 && uv1.y > 0.015 && uv1.y < 0.985) {
                    sl = 1.0; suv = uv1;
                }
            }
            if (sl >= 0.0) {
                float4 vt_g = terrain_vt_geom.SampleLevel(pbr_clamp_sampler, float3(suv, sl), 0.0);
                if (vt_g.a > 0.85) {
                    float true_h = wp.y - vt_g.r;
                    if (true_h > -1.2 && true_h < 3.6) {
                        eff_h = true_h;
                        float3 vt_col = terrain_vt_albedo_h.SampleLevel(pbr_clamp_sampler, float3(suv, sl), 0.0).rgb;
                        gnd = max(vt_col, float3(0.03, 0.03, 0.03));
                        used_vt_soil = true;
                    }
                }
            }
        }
        if (eff_h >= -1.4 && eff_h <= 4.2 && dot(gnd, float3(1.0, 1.0, 1.0)) > 0.02) {
            float n1 = vnoise2(wp.xz * 0.22);
            float n2 = vnoise2(wp.xz * 0.68 + float2(7.1, 13.7));
            float skirt_span = (used_vt_soil ? 1.85 : 2.2) + (n1 - 0.5) * 1.05 + (n2 - 0.5) * 0.40;
            float contact = smoothstep(-1.2, 0.04, eff_h) * smoothstep(-0.22, 0.14, N_geom.y);
            float matte_w = 1.0 - smoothstep(0.60, 0.92, metallic) * (1.0 - smoothstep(0.18, 0.48, rough));
            float skirt = pow(1.0 - smoothstep(0.0, skirt_span, max(eff_h, 0.0)), 1.45) * contact * matte_w;
            if (skirt > 0.005) {
                float3 soil_col = gnd * (used_vt_soil ? (0.92 + 0.16 * n2) : (0.84 + 0.24 * n2));
                albedo = lerp(albedo, soil_col, clamp(skirt * (used_vt_soil ? 0.66 : 0.58), 0.0, 0.68));
                rough = lerp(rough, 0.92, clamp(skirt * 0.68, 0.0, 0.72));
                metallic *= (1.0 - skirt * 0.65);
                float foot_ao = lerp(0.66, 1.0, smoothstep(0.0, 1.35, max(eff_h, 0.0)));
                ao *= lerp(1.0, foot_ao, contact);
            }
        }
    }
    float3 atmo_gnd = scene.atmo_ground_tint.xyz;
    float min_gnd = min(atmo_gnd.r, min(atmo_gnd.g, atmo_gnd.b));
    float wx_frost = (scene.wx_enabled != 0u) ? saturate(scene.wx_surface.x) : 0.0;
    float alpine_gnd = (atmo_gnd.b >= atmo_gnd.r * 0.94) ? smoothstep(0.64, 0.78, min_gnd) : 0.0;
    float frost_driver = max(alpine_gnd, wx_frost * 0.92);
    if (frost_driver > 0.02 && metallic < 0.35 && (rough > 0.50 || wx_frost > 0.05) && N_geom.y > 0.30) {
        float n1 = vnoise2(wp.xz * 0.22);
        float n2 = vnoise2(wp.xz * 0.68 + float2(7.1, 13.7));
        float snow_top = smoothstep(0.30, 0.78, N_geom.y + (n1 - 0.5) * 0.26) * frost_driver;
        if (snow_top > 0.02) {
            float3 snow_base = (min_gnd > 0.38) ? atmo_gnd * 0.96 : float3(0.78, 0.84, 0.94);
            float3 frost = lerp(snow_base, float3(0.86, 0.92, 1.00), 0.42) * (0.90 + 0.14 * n2);
            albedo = lerp(albedo, frost, snow_top * 0.68);
            rough = lerp(rough, 0.72, snow_top * 0.50);
        }
    }
}

// Phase 24: Weather-reactive surface response for outdoor units, armor & structures
// (rain wetness + animated vertical rain streaks + clearcoat sheen, metallic frost dusting,
// lower-chassis mud/sand weathering, and volcanic molten underglow on downward overhangs).
void apply_land_unit_weather_response(
    float3 wp,
    float3 N_geom,
    float  foot_h,
    inout float3 albedo,
    inout float  rough,
    inout float  metallic,
    inout float  ao,
    out float    extra_coat,
    out float3   extra_em)
{
    extra_coat = 0.0;
    extra_em = float3(0.0, 0.0, 0.0);
    bool wx_on = (scene.wx_enabled != 0u);
    float raw_wet = scene.csm_splits.w; // >0 = surface wetness, <0 = arid/volcanic heat mirage
    if (!wx_on && abs(raw_wet) <= 0.04) return;

    float storm_l = wx_on ? saturate(scene.wx_storm_level) : 0.0;
    float rain_l  = wx_on ? saturate(scene.wx_surface.y) : 0.0;
    float wet_w   = saturate(max(rain_l, max(raw_wet, 0.0) * (0.28 + 0.72 * storm_l)));
    if (wet_w > 0.14) {
        // Porous darkening on matte surfaces + glossy rain film on upward faces + animated vertical rivulets only during active rain/storm
        float up_f = smoothstep(0.10, 0.72, N_geom.y);
        float riv = 0.0;
        if (rain_l > 0.05 || storm_l > 0.12) {
            float side_f = smoothstep(0.88, 0.25, abs(N_geom.y));
            float riv_u = (wp.x + wp.z) * 1.45;
            float riv_v = wp.y * 0.52 + scene.time_sec * (2.6 + storm_l * 2.2);
            riv = smoothstep(0.56, 0.88, vnoise2(float2(riv_u, riv_v))) * side_f;
        }
        float film = saturate(wet_w * (0.48 + 0.52 * up_f) + wet_w * riv * 0.55);
        albedo *= lerp(1.0, 0.80, film * (1.0 - metallic * 0.78));
        rough = lerp(rough, min(rough, 0.14), film * 0.68);
        extra_coat = film * 0.58;
    }

    // Frost/snow accumulation on metallic armor & vehicle hulls (supplements matte roof frost in skirt pass)
    float frost_w = wx_on ? saturate(scene.wx_surface.x) : 0.0;
    if (frost_w > 0.06 && metallic >= 0.35 && N_geom.y > 0.42) {
        float fn = vnoise2(wp.xz * 0.34 + float2(3.1, -5.7));
        float f_top = smoothstep(0.42, 0.82, N_geom.y + (fn - 0.5) * 0.24) * frost_w;
        if (f_top > 0.02) {
            albedo = lerp(albedo, float3(0.84, 0.90, 0.98) * (0.90 + 0.14 * fn), f_top * 0.52);
            rough = lerp(rough, 0.58, f_top * 0.48);
            metallic *= (1.0 - f_top * 0.58);
        }
    }

    // Lower-chassis arid sand / storm mud dusting strictly inside foot contact band (skipped for upper hulls!)
    if (foot_h >= -0.5 && foot_h < 3.4) {
        float arid_w = saturate(-raw_wet);
        float dust_w = max(arid_w * 0.75, wx_on ? saturate(scene.wx_surface.z) * 0.85 : 0.0);
        float mud_w  = wet_w * (0.45 + 0.55 * storm_l);
        float grime_driver = max(dust_w, mud_w);
        if (grime_driver > 0.08 && dot(scene.atmo_ground_tint.xyz, float3(1.0, 1.0, 1.0)) > 0.03) {
            float gn = vnoise2(wp.xz * 0.55 + float2(wp.y * 0.35, -wp.y * 0.25));
            float h_m = pow(1.0 - smoothstep(0.0, 2.8 + gn * 0.8, max(foot_h, 0.0)), 1.55) * grime_driver;
            if (h_m > 0.01) {
                float3 grime_col = (mud_w > dust_w)
                    ? (scene.atmo_ground_tint.xyz * 0.54)
                    : (scene.atmo_ground_tint.xyz * 1.06);
                albedo = lerp(albedo, grime_col, h_m * 0.44);
                rough = lerp(rough, (mud_w > dust_w) ? 0.42 : 0.90, h_m * 0.46);
                metallic *= (1.0 - h_m * 0.48);
            }
        }
    }

    // Volcanic molten magma upward underglow on downward-facing unit bellies & cliff overhangs
    float volc_w = wx_on ? saturate(scene.wx_volcanic_glow) : 0.0;
    if (volc_w > 0.05 && foot_h < 28.0) {
        float down_f = smoothstep(0.32, -0.68, N_geom.y);
        float alt_f = smoothstep(28.0, 0.0, max(foot_h, 0.0));
        if (down_f * alt_f > 0.01) {
            float flick = 0.82 + 0.18 * sin(scene.time_sec * 3.8 + wp.x * 0.14 + wp.z * 0.11);
            float3 magma_c = float3(1.25, 0.28, 0.04) * (volc_w * down_f * alt_f * flick * 0.34);
            extra_em += magma_c * lerp(albedo, float3(0.55, 0.48, 0.42), 0.45);
        }
    }
}

float eval_land_cloud_shadow(float3 wp, float3 L) {
    float vis = 1.0;
    if (scene.phase6_lod_hdr.w > 1.0 && L.y > 0.05) {
        // Phase 6.3: Sample live 512x512 world-space volumetric 3D Cloud Shadow Map!
        float half_ext = scene.phase6_lod_hdr.w;
        float2 cs_uv = (wp.xz - scene.cam_pos.xz) / (2.0 * half_ext) + float2(0.5, 0.5);
        float edge = min(min(cs_uv.x, 1.0 - cs_uv.x), min(cs_uv.y, 1.0 - cs_uv.y));
        if (edge > 0.0) {
            float cs_vis = cloud_shadow_tex.SampleLevel(pbr_clamp_sampler, saturate(cs_uv), 0.0);
            vis = lerp(1.0, clamp(cs_vis, 0.25, 1.0), smoothstep(0.0, 0.08, edge));
        }
    } else {
        float cov = scene.atmo_mie_clouds.z;
        if (cov > 0.04 && L.y > 0.05) {
            float spd = (scene.atmo_mie_clouds.w > 0.001) ? scene.atmo_mie_clouds.w : 1.0;
            float c_bot = (scene.atmo_ground_tint.w > 4.0) ? scene.atmo_ground_tint.w : 28.0;
            float2 sh_pos = wp.xz * 0.24 + L.xz * (c_bot / max(L.y, 0.28)) * 0.24;
            float cld = cloud_density_at(sh_pos, 0.45, cov, scene.time_sec, spd);
            vis = lerp(1.0, 0.70, saturate(cld * 0.62));
        }
    }
    float verdant = smoothstep(0.01, 0.07, scene.atmo_ground_tint.g - scene.atmo_ground_tint.r * 0.90)
                  * smoothstep(0.10, 0.22, scene.atmo_ground_tint.g);
    if (verdant > 0.02) {
        float2 d_uv = wp.xz * 0.048 + float2(scene.time_sec * 0.09, -scene.time_sec * 0.06);
        float d1 = vnoise2(d_uv);
        float d2 = vnoise2(d_uv * 2.35 + float2(d1 * 1.4, -d1 * 1.2));
        float gobo = smoothstep(0.32, 0.78, d1 * 0.58 + d2 * 0.42);
        vis *= lerp(1.0, lerp(0.84, 1.04, gobo), verdant * 0.72);
    }
    return vis;
}

float2 eval_rain_ripple_grad(float2 xz, float t) {
    float2 cell = floor(xz * 0.42);
    float2 f = frac(xz * 0.42) - 0.5;
    float h = frac(sin(dot(cell, float2(127.1, 311.7))) * 43758.5453);
    float2 ctr = (float2(frac(h * 17.3), frac(h * 37.9)) - 0.5) * 0.42;
    float2 d = f - ctr;
    float r = length(d);
    float phase = frac(t * (0.75 + h * 0.55) + h * 6.2831);
    float ring_r = phase * 0.44;
    float env = exp(-abs(r - ring_r) * 18.0) * (1.0 - phase) * smoothstep(0.02, 0.08, r);
    float wave = cos((r - ring_r) * 34.0) * env;
    return (r > 0.005) ? ((d / r) * wave * 0.14) : float2(0.0, 0.0);
}

float3 apply_land_aerial_perspective(float3 lit, float3 V, float3 L, float cam_dist) {
    bool vol_on = (scene.feature_flags & 262144u) != 0u;
    if (scene.fog_color_density.w <= 1e-6 && (!scene.wx_enabled || scene.wx_wind_fog.w <= 1.0)) return lit;
    float night_f = (scene.wx_enabled != 0u) ? saturate(scene.wx_surface.w) : 0.0;
    float storm_l = (scene.wx_enabled != 0u) ? saturate(scene.wx_storm_level) : 0.0;
    float fog = 0.0;
    if (scene.wx_enabled != 0u && scene.wx_wind_fog.w > scene.wx_wind_fog.z + 20.0) {
        float f_lin = saturate((cam_dist - scene.wx_wind_fog.z) / max(scene.wx_wind_fog.w - scene.wx_wind_fog.z, 60.0));
        float f_exp = clamp(1.0 - exp(-max(cam_dist - scene.wx_wind_fog.z * 0.35, 0.0) * scene.fog_color_density.w), 0.0, 0.92);
        fog = saturate(max(f_lin * f_lin * (3.0 - 2.0 * f_lin) * 0.85, f_exp));
    } else {
        fog = clamp(1.0 - exp(-cam_dist * scene.fog_color_density.w), 0.0, 0.88);
    }
    if (vol_on) {
        float far_w = lerp(smoothstep(420.0, 1850.0, cam_dist), smoothstep(180.0, 820.0, cam_dist), storm_l);
        fog *= lerp(0.32, 0.72, storm_l) * far_w;
    }
    if (fog <= 0.001) return lit;
    float sun_align = saturate(dot(-V, L));
    float glare_w = (scene.wx_enabled != 0u) ? saturate(scene.wx_optics.x) : 1.0;
    float mie = (pow(sun_align, 5.5) * 0.36 + pow(sun_align, 1.8) * 0.12) * glare_w * (1.0 - night_f * 0.90);
    float3 base_fog = scene.fog_color_density.xyz;
    float3 mie_col = get_land_sun_color(scene) * 0.24;
    float3 atmo_col = base_fog + mie_col * mie;
    if (scene.wx_enabled != 0u && scene.wx_lightning.w > 0.01) {
        atmo_col += get_weather_lightning_tint(scene) * (scene.wx_lightning.w * 0.28);
    }
    return lerp(lit, atmo_col, clamp(fog, 0.0, 0.92));
}

float3 eval_land_lightning_flash(float3 N, float3 V, float3 albedo, float metallic, float rough) {
    if (scene.wx_enabled == 0u || scene.wx_lightning.w <= 0.01) return float3(0.0, 0.0, 0.0);
    float3 L_fl = normalize(float3(scene.wx_lightning.x, max(scene.wx_lightning.y, 0.42), scene.wx_lightning.z));
    float3 fl_col = get_weather_lightning_tint(scene) * (scene.wx_lightning.w * 1.65);
    return brdf_ggx(N, V, L_fl, albedo, metallic, rough) * fl_col + albedo * fl_col * (0.14 * (1.0 - metallic));
}

void sample_terrain_hex_2tap(
    uint aid, uint nid, bool normal_bc5,
    float2 uv, float2 dwx, float2 dwy,
    out float4 out_col, out float3 out_tn, out float out_rough)
{
    float2 cell = floor(uv * 0.68);
    float2 f = frac(uv * 0.68);
    float h0 = frac(sin(dot(cell, float2(127.1, 311.7))) * 43758.5453);
    float h1 = frac(sin(dot(cell + float2(1.0, 0.0), float2(269.5, 183.3))) * 43758.5453);
    float ang = h0 * 6.2831853;
    float ca = cos(ang);
    float sa = sin(ang);
    float2 uv_b = float2(uv.x * ca - uv.y * sa, uv.x * sa + uv.y * ca) * 0.86 + float2(h0 * 0.73 + 0.17, h1 * 0.67 + 0.29);
    float2 gx_b = float2(dwx.x * ca - dwx.y * sa, dwx.x * sa + dwx.y * ca) * 0.86;
    float2 gy_b = float2(dwy.x * ca - dwy.y * sa, dwy.x * sa + dwy.y * ca) * 0.86;
    float border_d = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y));
    float blend_k = (1.0 - smoothstep(0.02, 0.24, border_d)) * 0.50;

    float4 ca0 = (aid > 0u) ? bindless_textures[NonUniformResourceIndex(aid)].SampleGrad(pbr_sampler, uv, dwx * 0.82, dwy * 0.82) : float4(0.55, 0.52, 0.45, 0.5);
    float4 ca1 = (aid > 0u && blend_k > 0.01) ? bindless_textures[NonUniformResourceIndex(aid)].SampleGrad(pbr_sampler, uv_b, gx_b * 0.82, gy_b * 0.82) : ca0;
    float w0 = 1.0 - blend_k;
    float w1 = blend_k;
    float4 ca_m = ca0 * w0 + ca1 * w1;
    float var_inv = rsqrt(max(w0 * w0 + w1 * w1, 0.5));
    float3 mean_est = (ca0.rgb + ca1.rgb) * 0.5;
    out_col = float4(saturate(mean_est + (ca_m.rgb - mean_est) * lerp(1.0, var_inv, 0.55)), ca_m.a);

    float3 tn0 = float3(0.0, 0.0, 1.0);
    float3 tn1 = float3(0.0, 0.0, 1.0);
    float r0 = 0.80;
    float r1 = 0.80;
    if (nid > 0u) {
        float4 nm0 = bindless_textures[NonUniformResourceIndex(nid)].SampleGrad(pbr_sampler, uv, dwx * 0.82, dwy * 0.82);
        float2 nxy0 = nm0.xy * 2.0 - 1.0;
        float nz0 = normal_bc5 ? sqrt(max(1.0 - dot(nxy0, nxy0), 0.01)) : max(nm0.z * 2.0 - 1.0, 0.12);
        tn0 = float3(nxy0, nz0);
        r0 = clamp(nm0.a, 0.36, 0.98);

        if (blend_k > 0.01) {
            float4 nm1 = bindless_textures[NonUniformResourceIndex(nid)].SampleGrad(pbr_sampler, uv_b, gx_b * 0.82, gy_b * 0.82);
            float2 nxy1 = nm1.xy * 2.0 - 1.0;
            float nz1 = normal_bc5 ? sqrt(max(1.0 - dot(nxy1, nxy1), 0.01)) : max(nm1.z * 2.0 - 1.0, 0.12);
            tn1 = float3(nxy1.x * ca + nxy1.y * sa, -nxy1.x * sa + nxy1.y * ca, nz1);
            r1 = clamp(nm1.a, 0.36, 0.98);
        } else {
            tn1 = tn0;
            r1 = r0;
        }
    }
    out_tn = normalize(lerp(tn0, tn1, blend_k) + float3(0.0, 0.0, 1e-4));
    out_rough = lerp(r0, r1, blend_k);
}

// --- Shared Standard Rigid/Skinned PBR Surface Evaluator (Forward PS + Visibility Buffer CS) ---
PbrShadeResult eval_pbr_std_core(
    uint mid,
    float4 clip_pos,
    float3 world_pos,
    float3 dpx,
    float3 dpy,
    float3 world_n,
    float3 dnx_geom,
    float3 dny_geom,
    float2 uv,
    float2 duvx,
    float2 duvy,
    float3 inst_color,
    float4 mat_info,
    float  tex_flags,
    float4 curr_clip,
    float4 prev_clip,
    float  foot_h)
{
    float2 mv = compute_uv_motion(curr_clip, prev_clip);
    float n_l2 = dot(world_n, world_n);
    float3 N_geom = (n_l2 > 1e-8) ? (world_n * rsqrt(n_l2)) : float3(0.0, 1.0, 0.0);
    float3 v_raw = scene.cam_pos.xyz - world_pos;
    float v_l2 = dot(v_raw, v_raw);
    float cam_dist = sqrt(max(v_l2, 1e-6));
    float3 V = v_raw / cam_dist;
    float3 L = normalize(scene.sun_dir_intensity.xyz);
    float shadow = sample_shadow_pcf3x3(world_pos, N_geom, L, clip_pos.xy);

    uint flags_u = uint(tex_flags + 0.5) & 0x3FFu;
    DrawMeta dm = draw_metas[mid];
    uint pf = dm.pbr_flags;
    bool use_bindless     = (pf & 16384u)  != 0u;
    bool normal_bc5       = (pf & 32768u)  != 0u;
    bool self_illum_a     = (pf & 65536u)  != 0u;
    bool gloss_in_norm_a  = (pf & 131072u) != 0u;
    bool want_hull_detail = (pf & 262144u) != 0u;
    bool is_specglow      = (pf & 524288u) != 0u;
    bool is_space         = (scene.feature_flags & 32u) != 0u;
    float uv_s = (dm.uv_scale > 0.001) ? dm.uv_scale : 1.0;
    float2 uv_b = uv * uv_s;
    float2 duvx_b = duvx * uv_s;
    float2 duvy_b = duvy * uv_s;

    float4 tex_sample;
    if (use_bindless) {
        uint a_id = dm.pbr_albedo_slot;
        tex_sample = (a_id > 0u)
            ? bindless_textures[NonUniformResourceIndex(a_id)].SampleGrad(pbr_sampler, uv_b, duvx_b, duvy_b)
            : float4(1.0, 1.0, 1.0, 1.0);
    } else {
        uint tex_slot = flags_u & 255u;
        tex_sample = albedo_array.SampleLevel(albedo_sampler, float3(uv, float(min(tex_slot, 255u))), 0.0);
    }
    if ((flags_u & 256u) != 0u && tex_sample.a < 0.35) {
        return make_pbr_discard();
    }

    float3 albedo = inst_color * tex_sample.rgb;
    float emissive = mat_info.x;
    float metallic = saturate((dm.metallic_override >= 0.0) ? dm.metallic_override : mat_info.y);
    float rough = clamp((dm.roughness_override >= 0.0) ? dm.roughness_override : mat_info.z, 0.05, 1.0);
    float ao = 1.0;
    float3 N = N_geom;
    float3 window_glow = float3(0.0, 0.0, 0.0);

    if (use_bindless) {
        uint n_id = dm.pbr_normal_slot;
        float nm_alpha = 0.0;
        if (n_id > 0u) {
            float4 nm = bindless_textures[NonUniformResourceIndex(n_id)].SampleGrad(pbr_sampler, uv_b, duvx_b, duvy_b);
            nm_alpha = nm.a;
            float2 nxy = nm.xy * 2.0 - 1.0;
            float nz = normal_bc5 ? sqrt(max(1.0 - dot(nxy, nxy), 0.01)) : max(nm.z * 2.0 - 1.0, 0.08);
            N = perturb_normal_cotangent(N_geom, dpx, dpy, duvx_b, duvy_b, float3(nxy, nz));
            if ((gloss_in_norm_a || (flags_u & 131072u) != 0u) && !normal_bc5 && !is_specglow) {
                rough = clamp(rough * lerp(1.28, 0.38, nm.a), 0.10, 0.96);
                metallic = saturate(metallic + smoothstep(0.42, 0.90, nm.a) * 0.24);
            }
        }
        uint o_id = dm.pbr_orm_slot;
        if (is_specglow) {
            if (o_id > 0u) {
                float4 st = bindless_textures[NonUniformResourceIndex(o_id)].SampleGrad(pbr_sampler, uv_b, duvx_b, duvy_b);
                float spec_l = dot(st.rgb, float3(0.299, 0.587, 0.114));
                rough = clamp(lerp(0.76, 0.20, max(spec_l, st.a)), 0.12, 0.92);
                metallic = saturate(max(metallic, spec_l * 0.72));
            }
            if (n_id > 0u && !normal_bc5 && nm_alpha > 0.04) {
                float3 em_lin = pow(max(dm.emissive_rgb.xyz, float3(0.0, 0.0, 0.0)), float3(2.2, 2.2, 2.2));
                float3 win_col = (dot(dm.emissive_rgb.xyz, float3(1.0, 1.0, 1.0)) > 0.05)
                    ? em_lin
                    : lerp(float3(1.0, 0.80, 0.45), tex_sample.rgb * 1.2 + float3(0.18, 0.22, 0.28), 0.35);
                float em_gain = (dm.emissive_rgb.w > 0.01) ? min(dm.emissive_rgb.w, 2.0) * 1.45 : 1.15;
                float3 base_w = win_col * (nm_alpha * em_gain);
                if (is_space && cam_dist < 760.0 && nm_alpha > 0.10) {
                    float3 room_w = eval_interior_parallax_window(world_pos, V, N, win_col, 0.15) * (nm_alpha * em_gain * 1.42);
                    base_w = lerp(base_w, room_w, (1.0 - smoothstep(280.0, 760.0, cam_dist)) * 0.72);
                }
                window_glow += base_w;
            }
        } else if ((pf & 4u) != 0u && o_id > 0u) {
            float4 orm = bindless_textures[NonUniformResourceIndex(o_id)].SampleGrad(pbr_sampler, uv_b, duvx_b, duvy_b);
            if ((pf & 64u) != 0u) {
                ao *= lerp(0.40, 1.0, orm.r);
                rough = clamp(orm.g, 0.06, 0.96);
                metallic = saturate(orm.b);
            } else {
                ao *= lerp(0.55, 1.0, orm.r);
                rough = clamp(rough + (orm.g - 0.5) * 0.28, 0.08, 0.98);
                metallic = saturate(metallic + (orm.b - 0.5) * 0.14 * step(0.05, metallic));
            }
        }
        if (self_illum_a && (flags_u & 256u) == 0u) {
            rough = clamp(lerp(0.78, 0.22, tex_sample.a), 0.12, 0.94);
            metallic = saturate(metallic + smoothstep(0.45, 0.92, tex_sample.a) * 0.26);
        }
        if (want_hull_detail && is_space) {
            apply_space_hull_detail(uv_b, albedo, cam_dist, N_geom, dpx, dpy, duvx_b, duvy_b, N, albedo, rough, metallic, ao);
        }
    } else {
        uint normal_slot = (flags_u >> 9u) & 255u;
        if (normal_slot > 0u) {
            float4 nm = normal_array.SampleLevel(albedo_sampler, float3(uv, float(min(normal_slot, 255u))), 0.0);
            float3 tn = float3(nm.x * 2.0 - 1.0, nm.y * 2.0 - 1.0, max(nm.z * 2.0 - 1.0, 0.08));
            N = perturb_normal_cotangent(N_geom, dpx, dpy, duvx, duvy, tn);
            if ((flags_u & 131072u) != 0u) {
                rough = clamp(rough * lerp(1.22, 0.45, nm.a), 0.08, 0.96);
            }
        }
    }
    uint mesh_id = uint(mat_info.w + 0.5);

    if (mesh_id == 4u && (scene.feature_flags & 16u) != 0u) {
        float2 gp = world_pos.xz;
        float2 fw_gp = abs(dpx.xz) + abs(dpy.xz);
        float2 minor_c = abs(frac(gp * 0.25 - 0.5) - 0.5) / max(fw_gp * 0.25, float2(0.001, 0.001));
        float minor = 1.0 - min(min(minor_c.x, minor_c.y), 1.0);
        float2 major_c = abs(frac(gp * 0.05 - 0.5) - 0.5) / max(fw_gp * 0.05, float2(0.001, 0.001));
        float major = 1.0 - min(min(major_c.x, major_c.y), 1.0);
        float radial = length(gp);
        float ring = smoothstep(0.12, 0.0, abs(frac(radial * 0.0625) - 0.5)) * smoothstep(55.0, 8.0, radial);
        float3 grid_e = float3(0.10, 0.55, 0.95) * (minor * 0.14 + major * 0.45) + float3(1.0, 0.62, 0.20) * ring * 0.35;
        albedo = lerp(albedo, float3(0.16, 0.22, 0.30), major * 0.35);
        rough = lerp(rough, 0.32, major * 0.5);
        float3 sun_col = float3(1.05, 0.90, 0.72) * scene.sun_dir_intensity.w;
        float3 hemi = lerp(float3(0.04, 0.06, 0.11), float3(0.24, 0.38, 0.62), N.y * 0.5 + 0.5);
        float3 lit = albedo * hemi * 0.72 + brdf_ggx(N, V, L, albedo, metallic, rough) * sun_col * shadow + grid_e * (0.45 + 0.55 * shadow);
        lit += eval_dynamic_lights(clip_pos, curr_clip, world_pos, N, V, albedo, metallic, rough, 1.0, 128u);
        float4 gi_g = sample_brixel_gi(world_pos, N);
        lit += albedo * gi_g.rgb * (1.0 - metallic * 0.65) * 0.70;
        float3 out_c = lit;
        if ((scene.feature_flags & 262144u) == 0u) {
            float fog = 1.0 - exp(-cam_dist * scene.fog_color_density.w);
            out_c = lerp(lit, scene.fog_color_density.xyz, clamp(fog, 0.0, 0.85));
        }
        return make_pbr_result(out_c, mv, 0.0, N, rough, metallic);
    }

    bool is_land_std = !is_space && (scene.feature_flags & 64u) == 0u && (scene.feature_flags & 1024u) == 0u;
    float wx_coat_std = 0.0;
    float3 wx_em_std = float3(0.0, 0.0, 0.0);
    if (is_land_std) {
        apply_land_terrain_skirt(world_pos, N_geom, foot_h, albedo, rough, metallic, ao);
        apply_land_unit_weather_response(world_pos, N_geom, foot_h, albedo, rough, metallic, ao, wx_coat_std, wx_em_std);
        shadow *= eval_land_cloud_shadow(world_pos, L);
    }
    float3 scar_em_std = float3(0.0, 0.0, 0.0);
    apply_deferred_battle_scars(clip_pos, curr_clip, world_pos, N_geom, N, albedo, rough, metallic, scar_em_std);
    rough = apply_specular_aa_grad(dnx_geom, dny_geom, rough);
    float3 sun_col = is_space ? (float3(1.28, 1.12, 0.96) * scene.sun_dir_intensity.w) : (get_land_sun_color(scene) * 1.62);
    float3 pmrem_diff = env_pmrem.SampleLevel(pbr_clamp_sampler, N, 4.0).rgb;
    float pmrem_lum = dot(pmrem_diff, float3(0.2126, 0.7152, 0.0722));
    float3 land_sky_d = lerp(float3(pmrem_lum, pmrem_lum, pmrem_lum), pmrem_diff, 0.86);
    float3 land_gnd_d = (dot(scene.atmo_ground_tint.xyz, float3(1.0, 1.0, 1.0)) > 0.02)
        ? (scene.atmo_ground_tint.xyz * 0.48) : float3(0.14, 0.13, 0.11);
    float3 hemi = is_space
        ? lerp(float3(0.018, 0.026, 0.048), pmrem_diff, 0.78)
        : lerp(land_gnd_d, land_sky_d * 0.84, saturate(N.y * 0.5 + 0.5));
    float ndv = clamp(dot(N, V), 0.001, 1.0);
    float3 R_leg = reflect(-V, N);
    float3 env_leg = env_pmrem.SampleLevel(pbr_clamp_sampler, R_leg, rough * 4.0).rgb;
    float3 F0_leg = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
    float3 F_leg = F0_leg + (max(float3(1.0 - rough, 1.0 - rough, 1.0 - rough), F0_leg) - F0_leg) * pow(1.0 - ndv, 5.0);
    float4 gi_s = sample_brixel_gi(world_pos, N);
    float amb_scale = is_space ? (0.34 - 0.18 * metallic) : (0.32 - 0.16 * metallic);
    float spec_ibl_s = is_space ? (0.42 + 0.52 * metallic) : (0.28 + 0.46 * metallic);
    float3 lit = albedo * hemi * amb_scale * ao * gi_s.a + brdf_ggx(N, V, L, albedo, metallic, rough) * sun_col * shadow;
    float lum_a = dot(albedo, float3(0.2126, 0.7152, 0.0722));
    float sat_a = (max(albedo.r, max(albedo.g, albedo.b)) - min(albedo.r, min(albedo.g, albedo.b))) / max(max(albedo.r, max(albedo.g, albedo.b)), 0.001);
    float plastoid_cc = (!is_space) ? max(smoothstep(0.42, 0.74, lum_a) * (1.0 - smoothstep(0.12, 0.32, sat_a)) * (1.0 - metallic) * 0.48, wx_coat_std) : ((1.0 - smoothstep(0.14, 0.34, rough)) * 0.28);
    lit += eval_clearcoat_lobe(N, V, L, sun_col, shadow, plastoid_cc, apply_specular_aa_grad(dnx_geom, dny_geom, lerp(0.14, 0.08, saturate(wx_coat_std * 1.5))));
    lit += env_leg * F_leg * spec_ibl_s * ao * gi_s.a + wx_em_std;
    if (is_space) {
        lit += eval_space_planetshine(N, V, L, albedo, metallic, rough, sun_col) * ao;
    }
    lit += albedo * gi_s.rgb * (1.0 - metallic * 0.65) * (is_land_std ? 0.34 : 0.85);
    if (is_land_std) {
        lit += eval_land_lightning_flash(N, V, albedo, metallic, rough);
    }
    lit += eval_dynamic_lights(clip_pos, curr_clip, world_pos, N, V, albedo, metallic, rough, 1.0, 128u);

    float3 em_mesh = (dm.emissive_rgb.w > 0.01 && !is_specglow)
        ? (tex_sample.rgb * dm.emissive_rgb.xyz * (dm.emissive_rgb.w * 2.2))
        : (tex_sample.rgb * inst_color * (emissive * 2.4));
    lit += em_mesh + window_glow + scar_em_std;
    float3 final_hdr = lit;
    if (is_land_std) {
        final_hdr = apply_land_aerial_perspective(lit, V, L, cam_dist);
    } else if ((scene.feature_flags & 262144u) == 0u) {
        float fog = 1.0 - exp(-cam_dist * scene.fog_color_density.w);
        final_hdr = lerp(lit, scene.fog_color_density.xyz, clamp(fog, 0.0, 0.85));
    }
    float react = saturate((emissive + max(window_glow.r, max(window_glow.g, window_glow.b))) * 0.45);
    return make_pbr_result(safe_hdr3(final_hdr, 64.0), mv, react, N, rough, metallic);
}

// --- Shared Extended PBR Surface Evaluator (Terrain Splat + Foliage + Units + Architecture + Lightmaps) ---
// Water (`TR_RHI_PBR_FLAG_WATER`) and Orbital Planets (`TR_RHI_PBR_FLAG_PLANET_ORBITAL`) stay on forward `fs_pbr_ext`.
float4 sample_ext_albedo(bool bindless, uint slot, float2 uv, float2 gx, float2 gy) {
    if (bindless) {
        return (slot > 0u) ? bindless_textures[NonUniformResourceIndex(slot)].SampleGrad(pbr_sampler, uv, gx, gy)
                           : float4(1.0, 1.0, 1.0, 1.0);
    }
    return pbr_albedo_array.SampleGrad(pbr_sampler, float3(uv, float(slot)), gx, gy);
}

// All entry points pass literal specialization flags. Keep one lighting implementation.
PbrShadeResult eval_pbr_ext_opaque_core(
    uint mid,
    float4 clip_pos,
    float3 world_pos,
    float3 dpx,
    float3 dpy,
    float3 world_n,
    float3 dnx_geom,
    float3 dny_geom,
    float2 uv,
    float2 duvx_raw,
    float2 duvy_raw,
    float2 uv2,
    float2 duv2x,
    float2 duv2y,
    float4 vcolor,
    float3 inst_color,
    float4 mat_info,
    float4 curr_clip,
    float4 prev_clip,
    float  foot_h,
    bool   flip_foliage_to_view,
    bool   terrain_only,
    bool   foliage_only,
    float4 foliage_albedo)
{
    float2 mv = compute_uv_motion(curr_clip, prev_clip);
    DrawMeta dm = draw_metas[mid];
    float uv_scale = (dm.uv_scale > 0.001) ? dm.uv_scale : 1.0;
    float2 uv_tiled = uv * uv_scale;
    float2 duvx = duvx_raw * uv_scale;
    float2 duvy = duvy_raw * uv_scale;

    uint pf = dm.pbr_flags;
    bool is_terrain  = terrain_only || (!foliage_only && (pf & 128u) != 0u);
    bool is_foliage  = foliage_only || (!terrain_only && (pf & 512u) != 0u);
    bool is_glass    = (pf & 8u)    != 0u;
    bool is_thruster = (pf & 16u)   != 0u;
    bool is_metal_fl = (pf & 32u)   != 0u;
    bool is_lightmap = (pf & 2048u) != 0u;
    bool is_obsidian = (pf & 4096u) != 0u;
    bool is_unlit_em = (pf & 8192u) != 0u;
    bool is_space    = (scene.feature_flags & 32u) != 0u;
    bool is_studio   = (scene.feature_flags & 64u) != 0u;

    float n_l2 = dot(world_n, world_n);
    float3 N_geom = (n_l2 > 1e-8) ? (world_n * rsqrt(n_l2)) : float3(0.0, 1.0, 0.0);
    float3 v_raw = scene.cam_pos.xyz - world_pos;
    float v_l2 = dot(v_raw, v_raw);
    float cam_dist = sqrt(max(v_l2, 1e-6));
    float3 V = v_raw / cam_dist;
    if (is_foliage && flip_foliage_to_view && dot(N_geom, V) < 0.0) {
        N_geom = -N_geom;
    }
    float3 L = normalize(scene.sun_dir_intensity.xyz);
    float shadow = is_studio ? 1.0 : sample_shadow_pcf3x3(world_pos, N_geom, L, clip_pos.xy);
    float3 sun_col = (is_studio ? float3(1.05, 1.02, 0.98) : float3(1.15, 0.98, 0.82)) * scene.sun_dir_intensity.w;

    // --- Path A: 4-Layer Height-Weighted Splat PBR Terrain + Phase 23 Virtual Terrain Clipmap Fast Path ---
    if (is_terrain) {
        bool use_bindless_t = (pf & 16384u) != 0u;
        bool normal_bc5_t   = (pf & 32768u) != 0u;
        bool is_photoreal_t = (pf & 64u) != 0u;
        float3 albedo;
        float3 N;
        float rough;
        float vt_baked_ao = 1.0;
        bool used_vt = false;
        // Phase 23 Fast Path: 2 coherent clipmap fetches replace ~27 divergent 4-layer splat+hex+POM fetches!
        // Steep canyon/cliff walls (N_geom.y <= 0.54) stay on direct triplanar cliff strata so vertical walls never stretch.
        if (scene.phase23_vt_near.w > 0.5 && N_geom.y > 0.54) {
            float4 vt_g;
            float vt_sl;
            float2 vt_uv, vt_gx, vt_gy;
            if (select_terrain_vt_slice(world_pos.xz, dpx.xz, dpy.xz, vt_g, vt_sl, vt_uv, vt_gx, vt_gy) &&
                abs(vt_g.r - world_pos.y) < 10.0) {
                float pom_sh_vt = 1.0;
                // Distance-adaptive 4-step micro-POM on high-res Slice 0 ONLY when close to camera (< 175u)
                float pom_fade_vt = (vt_sl < 0.5) ? ((1.0 - smoothstep(60.0, 175.0, cam_dist)) * smoothstep(0.55, 0.85, N_geom.y)) : 0.0;
                if (pom_fade_vt > 0.04) {
                    float2 v_xz = clamp(V.xz / max(abs(V.y) + 0.36, 0.42), float2(-1.6, -1.6), float2(1.6, 1.6));
                    float2 pom_off = v_xz * (scene.phase23_vt_near.z * 1.85 * pom_fade_vt);
                    float2 pom_step = pom_off * 0.25;
                    float2 cur_uv = vt_uv + pom_off * 0.5;
                    float cur_layer = 1.0;
                    float prev_diff = 0.0;
                    float2 prev_uv = cur_uv;
                    float hit_h = 0.0; // Every march iteration writes this, including the first-step hit.
                    [unroll]
                    for (uint ps = 0u; ps < 4u; ++ps) {
                        float sh_h = terrain_vt_albedo_h.SampleLevel(pbr_clamp_sampler, float3(saturate(cur_uv), 0.0), 0.0).a;
                        float diff = cur_layer - sh_h;
                        if (diff <= 0.0) {
                            float wt = saturate(prev_diff / max(prev_diff - diff, 0.0001));
                            cur_uv = lerp(prev_uv, cur_uv, wt);
                            hit_h = sh_h;
                            break;
                        }
                        prev_diff = diff;
                        prev_uv = cur_uv;
                        cur_uv -= pom_step;
                        cur_layer -= 0.25;
                        hit_h = sh_h;
                    }
                    vt_uv = saturate(cur_uv);
                    if (L.y > 0.10) {
                        float2 l_off = clamp(L.xz / max(L.y + 0.38, 0.42), float2(-1.4, -1.4), float2(1.4, 1.4)) * (scene.phase23_vt_near.z * 1.15 * pom_fade_vt);
                        float h_l = terrain_vt_albedo_h.SampleLevel(pbr_clamp_sampler, float3(saturate(vt_uv + l_off), 0.0), 0.0).a;
                        pom_sh_vt = lerp(1.0, 1.0 - saturate((h_l - (hit_h + 0.14)) * 1.6) * 0.34, pom_fade_vt);
                    }
                }
                // Fetch the material once at the final UV, retaining the undisplaced gradients.
                float4 vt_ah = terrain_vt_albedo_h.SampleGrad(pbr_clamp_sampler, float3(vt_uv, vt_sl), vt_gx, vt_gy);
                float4 vt_nr = terrain_vt_nrm_rgh.SampleGrad(pbr_clamp_sampler, float3(vt_uv, vt_sl), vt_gx, vt_gy);
                albedo = vt_ah.rgb * pom_sh_vt;
                float2 nxy_vt = vt_nr.rg * 2.0 - 1.0;
                float nz_vt = sqrt(max(1.0 - dot(nxy_vt, nxy_vt), 0.04));
                float3 tn_vt = float3(nxy_vt, nz_vt);
                float2 dwx_vt = float2(dpx.x, -dpx.z);
                float2 dwy_vt = float2(dpy.x, -dpy.z);
                N = perturb_normal_cotangent(N_geom, dpx, dpy, dwx_vt, dwy_vt, tn_vt);
                rough = clamp(lerp(vt_nr.a, 0.92, smoothstep(110.0, 420.0, cam_dist) * 0.34), 0.34, 0.98);
                vt_baked_ao = clamp(vt_nr.b, 0.24, 1.0);
                used_vt = true;
            }
        }
        if (used_vt) {
            // Virtual Terrain Clipmap hit: skipped 27-tap splat+hex+POM cleanly!
        } else if (use_bindless_t) {
            uint4 lids = min(uint4(vcolor * 255.0 + 0.5), uint4(63u, 63u, 63u, 63u));
            float2 w_xy = float2(world_pos.x, -world_pos.z);
            float tile_div = is_photoreal_t ? 78.0 : 64.0;
            float inv_td = (1.0 / tile_div) * uv_scale;
            float2 uv_w = w_xy * inv_td;
            float2 dwx = float2(dpx.x, -dpx.z) * inv_td;
            float2 dwy = float2(dpy.x, -dpy.z) * inv_td;

            bool single_l = (lids.x == lids.y && lids.x == lids.z && lids.x == lids.w);
            float4 w4 = float4(1.0, 0.0, 0.0, 0.0);
            if (!single_l) {
                float2 c = saturate(uv);
                float nw = (vnoise2(w_xy * 0.068) - 0.5) * 0.42 + (vnoise2(w_xy * 0.19 + float2(17.3, 9.1)) - 0.5) * 0.22 + (vnoise2(w_xy * 0.47 - float2(5.1, 13.7)) - 0.5) * 0.08;
                float2 edge_m = 4.0 * c * (1.0 - c);
                float2 cw = saturate(c + float2(nw, -nw * 0.88) * edge_m);
                w4 = float4((1.0 - cw.x) * (1.0 - cw.y), cw.x * (1.0 - cw.y), (1.0 - cw.x) * cw.y, cw.x * cw.y);
                if (lids.y == lids.x) { w4.x += w4.y; w4.y = 0.0; }
                if (lids.z == lids.x) { w4.x += w4.z; w4.z = 0.0; } else if (lids.z == lids.y) { w4.y += w4.z; w4.z = 0.0; }
                if (lids.w == lids.x) { w4.x += w4.w; w4.w = 0.0; } else if (lids.w == lids.y) { w4.y += w4.w; w4.w = 0.0; } else if (lids.w == lids.z) { w4.z += w4.w; w4.w = 0.0; }
            }

            uint lid_arr[4] = { lids.x, lids.y, lids.z, lids.w };
            float w_arr[4]  = { w4.x, w4.y, w4.z, w4.w };

            float2 uv_sample = uv_w;
            float pom_sh = 1.0;
            float pom_fade = (1.0 - smoothstep(75.0, 360.0, cam_dist)) * smoothstep(0.32, 0.72, N_geom.y);
            if (pom_fade > 0.03) {
                uint dom_li = 0u;
                float dom_w = w_arr[0];
                if (w_arr[1] > dom_w) { dom_w = w_arr[1]; dom_li = 1u; }
                if (w_arr[2] > dom_w) { dom_w = w_arr[2]; dom_li = 2u; }
                if (w_arr[3] > dom_w) { dom_w = w_arr[3]; dom_li = 3u; }
                uint dom_idx = lid_arr[dom_li];
                uint dom_aid = light_p.terrain_layers[dom_idx >> 2u][dom_idx & 3u] & 0xFFFFu;
                if (dom_aid > 0u && dom_w >= 0.35) {
                    float2 v_uv = clamp(float2(V.x, -V.z) / max(abs(V.y) + 0.34, 0.40), float2(-1.8, -1.8), float2(1.8, 1.8));
                    float2 pom_off = v_uv * ((is_photoreal_t ? 0.036 : 0.028) * pom_fade);
                    float2 pom_step = pom_off * 0.125;
                    float2 cur_uv = uv_w + pom_off * 0.5;
                    float cur_layer = 1.0;
                    float prev_diff = 0.0;
                    float2 prev_uv = cur_uv;
                    float hit_h = 0.5;
                    [unroll]
                    for (uint ps = 0u; ps < 8u; ++ps) {
                        float4 pc4 = bindless_textures[NonUniformResourceIndex(dom_aid)].SampleGrad(pbr_sampler, cur_uv, dwx, dwy);
                        float sh_h = is_photoreal_t ? pc4.a : dot(pc4.rgb, float3(0.299, 0.587, 0.114));
                        float diff = cur_layer - sh_h;
                        if (diff <= 0.0) {
                            float wt = saturate(prev_diff / max(prev_diff - diff, 0.0001));
                            cur_uv = lerp(prev_uv, cur_uv, wt);
                            hit_h = sh_h;
                            break;
                        }
                        prev_diff = diff;
                        prev_uv = cur_uv;
                        cur_uv -= pom_step;
                        cur_layer -= 0.125;
                        hit_h = sh_h;
                    }
                    uv_sample = cur_uv;
                    if (L.y > 0.08 && pom_fade > 0.10) {
                        float2 l_uv = clamp(float2(L.x, -L.z) / max(L.y + 0.34, 0.40), float2(-1.6, -1.6), float2(1.6, 1.6)) * (0.024 * pom_fade);
                        float occ = 0.0;
                        [unroll]
                        for (uint ss = 1u; ss <= 3u; ++ss) {
                            float fss = float(ss) * 0.3333;
                            float4 sc4 = bindless_textures[NonUniformResourceIndex(dom_aid)].SampleGrad(pbr_sampler, uv_sample + l_uv * fss, dwx, dwy);
                            float s_h = is_photoreal_t ? sc4.a : dot(sc4.rgb, float3(0.299, 0.587, 0.114));
                            occ = max(occ, (s_h - (hit_h + fss * 0.16)) * 1.75);
                        }
                        pom_sh = lerp(1.0, 1.0 - saturate(occ) * 0.40, pom_fade);
                    }
                }
            }

            float4 cols[4];
            float3 nrms[4];
            float rghs[4];
            float hts[4];
            float hmax = -1e9;
            uint dom_aid_cliff = 0u;
            uint dom_nid_cliff = 0u;
            float dom_w_cliff = -1.0;
            [unroll]
            for (uint li = 0u; li < 4u; ++li) {
                if (w_arr[li] > 0.008) {
                    uint l_idx = lid_arr[li];
                    uint packed = light_p.terrain_layers[l_idx >> 2u][l_idx & 3u];
                    uint aid = packed & 0xFFFFu;
                    uint nid = (packed >> 16u) & 0xFFFFu;
                    if (w_arr[li] > dom_w_cliff) {
                        dom_w_cliff = w_arr[li];
                        dom_aid_cliff = aid;
                        dom_nid_cliff = nid;
                    }
                    float4 ca;
                    float3 tn;
                    float r_l;
                    if (is_photoreal_t) {
                        sample_terrain_hex_2tap(aid, nid, normal_bc5_t, uv_sample, dwx, dwy, ca, tn, r_l);
                    } else {
                        ca = (aid > 0u)
                            ? bindless_textures[NonUniformResourceIndex(aid)].SampleGrad(pbr_sampler, uv_sample, dwx, dwy)
                            : float4(0.55, 0.52, 0.45, 1.0);
                        tn = float3(0.0, 0.0, 1.0);
                        r_l = 0.80;
                        if (nid > 0u) {
                            float4 nm = bindless_textures[NonUniformResourceIndex(nid)].SampleGrad(pbr_sampler, uv_sample, dwx, dwy);
                            float2 nxy = nm.xy * 2.0 - 1.0;
                            float nz = normal_bc5_t ? sqrt(max(1.0 - dot(nxy, nxy), 0.01)) : max(nm.z * 2.0 - 1.0, 0.12);
                            tn = float3(nxy, nz);
                        }
                    }
                    cols[li] = ca;
                    nrms[li] = tn;
                    rghs[li] = r_l;
                    float luma = dot(ca.rgb, float3(0.299, 0.587, 0.114));
                    float h_src = is_photoreal_t ? lerp(luma, ca.a, 0.78) : luma;
                    float h_gain = is_photoreal_t ? 0.58 : 0.36;
                    hts[li] = w_arr[li] + h_src * h_gain * smoothstep(0.0, 0.35, w_arr[li]);
                    hmax = max(hmax, hts[li]);
                } else {
                    cols[li] = float4(0.0, 0.0, 0.0, 0.0);
                    nrms[li] = float3(0.0, 0.0, 1.0);
                    rghs[li] = 0.82;
                    hts[li] = -10.0;
                }
            }
            float wsum = 0.0;
            float3 col_acc = float3(0.0, 0.0, 0.0);
            float3 nrm_acc = float3(0.0, 0.0, 0.0);
            float rgh_acc = 0.0;
            float hcut = hmax - (is_photoreal_t ? 0.088 : 0.16);
            [unroll]
            for (uint li2 = 0u; li2 < 4u; ++li2) {
                if (w_arr[li2] > 0.008) {
                    float bw = max(hts[li2] - hcut, 0.001) * w_arr[li2];
                    col_acc += cols[li2].rgb * bw;
                    nrm_acc += nrms[li2] * bw;
                    rgh_acc += rghs[li2] * bw;
                    wsum += bw;
                }
            }
            float inv_ws = 1.0 / max(wsum, 1e-5);
            float3 base_tint = (dm.base_color.w > 0.5) ? dm.base_color.xyz : float3(1.0, 1.0, 1.0);
            albedo = (col_acc * inv_ws) * base_tint * inst_color;
            float3 tn_blend = normalize(nrm_acc * inv_ws + float3(0.0, 0.0, 1e-4));
            float phys_rough = clamp(rgh_acc * inv_ws, 0.38, 0.98);

            float steep = 1.0 - smoothstep(0.42, 0.78, N_geom.y);
            if (steep > 0.01 && dom_aid_cliff > 0u) {
                bool use_x_wall = abs(N_geom.x) > abs(N_geom.z);
                float ws_k = uv_scale / 56.0;
                float2 wall_uv = (use_x_wall ? float2(world_pos.z, world_pos.y) : float2(world_pos.x, world_pos.y)) * ws_k;
                float2 wg_x = (use_x_wall ? float2(dpx.z, dpx.y) : float2(dpx.x, dpx.y)) * ws_k;
                float2 wg_y = (use_x_wall ? float2(dpy.z, dpy.y) : float2(dpy.x, dpy.y)) * ws_k;
                float3 wall_col = bindless_textures[NonUniformResourceIndex(dom_aid_cliff)].SampleGrad(pbr_sampler, wall_uv, wg_x, wg_y).rgb * base_tint * inst_color;
                float w_noise = sin(world_pos.x * 0.023 + world_pos.z * 0.029) * 3.6 + sin(world_pos.x * 0.067 - world_pos.z * 0.053) * 1.5;
                float warp_y = world_pos.y * 0.105 + w_noise;
                float strata = sin(warp_y) * 0.55 + sin(warp_y * 2.41 + w_noise * 0.7) * 0.30 + sin(world_pos.x * 0.085 + world_pos.z * 0.073 + world_pos.y * 0.13) * 0.15;
                float strata_slope = (cos(warp_y) * 0.55 + cos(warp_y * 2.41 + w_noise * 0.7) * 0.72) * 0.24 * steep;
                float crevice = 1.0 - smoothstep(-0.86, 0.24, strata);
                float fissure = smoothstep(0.68, 0.97, abs(sin(world_pos.x * 0.09 - world_pos.z * 0.08 + world_pos.y * 0.05))) * steep;
                wall_col *= (1.0 - 0.18 * steep * crevice - 0.09 * fissure);
                albedo = lerp(albedo, wall_col, steep);
                if (dom_nid_cliff > 0u) {
                    float4 wnm = bindless_textures[NonUniformResourceIndex(dom_nid_cliff)].SampleGrad(pbr_sampler, wall_uv, wg_x, wg_y);
                    float2 wnxy = wnm.xy * 2.0 - 1.0;
                    float wnz = normal_bc5_t ? sqrt(max(1.0 - dot(wnxy, wnxy), 0.01)) : max(wnm.z * 2.0 - 1.0, 0.12);
                    float3 cliff_tn = normalize(float3(wnxy.x + fissure * 0.18, wnxy.y + strata_slope, wnz));
                    tn_blend = normalize(lerp(tn_blend, cliff_tn, steep));
                }
            }

            float p_luma = dot(albedo, float3(0.2126, 0.7152, 0.0722));
            float p_max = max(albedo.r, max(albedo.g, albedo.b));
            float p_min = min(albedo.r, min(albedo.g, albedo.b));
            float p_sat = (p_max - p_min) / max(p_max, 0.001);
            float green_ex = smoothstep(0.04, 0.21, albedo.g - max(albedo.r, albedo.b)) * smoothstep(0.28, 0.66, p_sat);
            float3 photo_base = lerp(albedo, float3(p_luma, p_luma, p_luma), 0.20 * green_ex);
            float3 nat_green = photo_base * float3(1.04, 0.80, 0.84);
            albedo = lerp(photo_base, nat_green, green_ex * (is_photoreal_t ? 0.45 : 0.78));

            float macro_150 = (vnoise2(w_xy * 0.0042 + float2(3.1, 11.7)) - 0.5) * 0.28;
            float macro_m = macro_150 + (vnoise2(w_xy * 0.0135) - 0.5) * 0.20 + (vnoise2(w_xy * 0.036 + float2(7.3, 13.1)) - 0.5) * 0.12;
            float grit_fade = 1.0 - smoothstep(95.0, 440.0, cam_dist);
            float g1 = sin(w_xy.x * 0.53 + w_xy.y * 0.41) * cos(w_xy.x * 0.37 - w_xy.y * 0.61);
            float g2 = sin(w_xy.x * 1.67 - w_xy.y * 1.39 + g1 * 1.4) * cos(w_xy.x * 1.23 + w_xy.y * 1.81);
            float g3 = (vnoise2(w_xy * 1.85) - 0.5) * 2.0;
            float grit_v = g1 * 0.35 + g2 * 0.35 + g3 * 0.30;
            float3 biome_drift = lerp(float3(0.95, 0.99, 0.94), float3(1.06, 1.01, 0.93), saturate(macro_150 * 2.4 + 0.5));
            albedo *= biome_drift * clamp(1.0 + macro_m + 0.085 * grit_v * grit_fade, 0.68, 1.28);
            float n_boost = lerp(1.38, 1.06, smoothstep(85.0, 380.0, cam_dist));
            tn_blend = normalize(float3(tn_blend.xy * n_boost, tn_blend.z) + float3((g1 + g3 * 0.65) * 0.095, (g2 - g3 * 0.65) * 0.095, 0.0) * grit_fade);

            N = perturb_normal_cotangent(N_geom, dpx, dpy, dwx, dwy, tn_blend);
            float micro_cav = lerp(0.74, 1.0, saturate(tn_blend.z * 0.5 + 0.5)) * pom_sh;
            albedo *= micro_cav;
            float base_r = is_photoreal_t ? phys_rough : 0.78;
            rough = clamp(lerp(base_r, 0.92, smoothstep(110.0, 420.0, cam_dist) * 0.36) - macro_m * 0.22, 0.34, 0.98);
        } else {
            float l0 = float(min(dm.pbr_albedo_slot, 79u));
            float l1 = float(min(dm.pbr_normal_slot, 79u));
            float l2 = float(min(dm.pbr_orm_slot,    79u));
            float l3 = float(min(dm.pbr_wear_slot,   79u));
            float4 a0 = pbr_albedo_array.SampleGrad(pbr_sampler, float3(uv_tiled, l0), duvx, duvy);
            float4 a1 = pbr_albedo_array.SampleGrad(pbr_sampler, float3(uv_tiled, l1), duvx, duvy);
            float4 a2 = pbr_albedo_array.SampleGrad(pbr_sampler, float3(uv_tiled, l2), duvx, duvy);
            float4 a3 = pbr_albedo_array.SampleGrad(pbr_sampler, float3(uv_tiled, l3), duvx, duvy);
            float4 n0 = pbr_normal_array.SampleGrad(pbr_sampler, float3(uv_tiled, l0), duvx, duvy);
            float4 n1 = pbr_normal_array.SampleGrad(pbr_sampler, float3(uv_tiled, l1), duvx, duvy);
            float4 n2 = pbr_normal_array.SampleGrad(pbr_sampler, float3(uv_tiled, l2), duvx, duvy);
            float4 n3 = pbr_normal_array.SampleGrad(pbr_sampler, float3(uv_tiled, l3), duvx, duvy);

            float2 uv_mac = float2(uv_tiled.x * 0.19 - uv_tiled.y * 0.11 + 0.37, uv_tiled.x * 0.11 + uv_tiled.y * 0.19 + 0.21);
            float2 dmx = float2(duvx.x * 0.19 - duvx.y * 0.11, duvx.x * 0.11 + duvx.y * 0.19);
            float2 dmy = float2(duvy.x * 0.19 - duvy.y * 0.11, duvy.x * 0.11 + duvy.y * 0.19);
            float3 m0 = pbr_albedo_array.SampleGrad(pbr_sampler, float3(uv_mac, l0), dmx, dmy).rgb;
            float3 m3 = pbr_albedo_array.SampleGrad(pbr_sampler, float3(uv_mac, l3), dmx, dmy).rgb;

            float4 w = vcolor;
            float cliff = smoothstep(0.18, 0.48, 1.0 - N_geom.y);
            w.w = max(w.w, cliff * 1.35);
            float h0 = a0.a * 0.38 + w.x;
            float h1 = a1.a * 0.38 + w.y;
            float h2 = a2.a * 0.38 + w.z;
            float h3 = a3.a * 0.38 + w.w;
            float hmax = max(max(h0, h1), max(h2, h3)) - 0.22;
            float bw0 = max(h0 - hmax, 0.001) * (0.04 + w.x);
            float bw1 = max(h1 - hmax, 0.001) * (0.04 + w.y);
            float bw2 = max(h2 - hmax, 0.001) * (0.04 + w.z);
            float bw3 = max(h3 - hmax, 0.001) * (0.04 + w.w);
            float inv_w = 1.0 / (bw0 + bw1 + bw2 + bw3);
            float sw0 = bw0 * inv_w; float sw1 = bw1 * inv_w; float sw2 = bw2 * inv_w; float sw3 = bw3 * inv_w;

            float3 base_tint = (dm.base_color.w > 0.5) ? dm.base_color.xyz : float3(1.0, 1.0, 1.0);
            albedo = a0.rgb * sw0 + a1.rgb * sw1 + a2.rgb * sw2 + a3.rgb * sw3;
            float3 macro_col = lerp(m0, m3, saturate(sw3 + cliff * 0.5));
            float macro_mix = smoothstep(14.0, 96.0, cam_dist) * 0.42 + 0.14;
            albedo = lerp(albedo, albedo * (0.68 + macro_col * 0.68), macro_mix) * base_tint * inst_color;

            float4 n_blend = n0 * sw0 + n1 * sw1 + n2 * sw2 + n3 * sw3;
            float3 tn = float3(n_blend.x * 2.0 - 1.0, n_blend.y * 2.0 - 1.0, max(n_blend.z * 2.0 - 1.0, 0.12));
            N = perturb_normal_cotangent(N_geom, dpx, dpy, duvx, duvy, tn);
            rough = clamp(lerp(n_blend.a, 0.88, smoothstep(55.0, 190.0, cam_dist) * 0.45), 0.35, 0.98);
        }
        float wet_amt = saturate(scene.csm_splits.w);
        float frost_amt = (scene.wx_enabled != 0u) ? saturate(scene.wx_surface.x) : 0.0;
        float puddle_m = 0.0;
        if (wet_amt > 0.04 && N_geom.y > 0.86) {
            float2 pw_xy = float2(world_pos.x, -world_pos.z);
            float pn1 = vnoise2(pw_xy * 0.014);
            float pn2 = vnoise2(pw_xy * 0.039 + float2(pn1 * 1.35 + 5.2, -pn1 * 1.15 - 3.7));
            float p_field = pn1 * 0.62 + pn2 * 0.38;
            float p_lo = lerp(0.74, 0.46, wet_amt);
            float p_hi = lerp(0.88, 0.66, wet_amt);
            puddle_m = smoothstep(p_lo, p_hi, p_field) * smoothstep(0.86, 0.98, N_geom.y) * smoothstep(0.04, 0.28, wet_amt);
            float damp_ring = smoothstep(p_lo - 0.12, p_hi, p_field) * smoothstep(0.82, 0.96, N_geom.y) * wet_amt;
            albedo *= lerp(1.0, 0.64, saturate(damp_ring * 0.62 + puddle_m * 0.36));
            if (puddle_m > 0.02) {
                float3 p_nrm = N_geom;
                if (wet_amt > 0.52 && frost_amt < 0.35 && cam_dist < 220.0) {
                    float2 r_grad = eval_rain_ripple_grad(world_pos.xz, scene.time_sec) * smoothstep(0.52, 0.90, wet_amt) * (1.0 - smoothstep(100.0, 220.0, cam_dist));
                    p_nrm = normalize(float3(N_geom.x + r_grad.x, N_geom.y, N_geom.z + r_grad.y));
                }
                N = normalize(lerp(N, p_nrm, puddle_m * 0.92));
                rough = lerp(rough, lerp(0.055, 0.14, frost_amt), puddle_m);
            }
        }
        if (frost_amt > 0.03) {
            float2 fw_xy = float2(world_pos.x, -world_pos.z);
            float fn_mac = vnoise2(fw_xy * 0.018);
            float fn_mid = vnoise2(fw_xy * 0.058 + float2(fn_mac * 1.45, -fn_mac * 1.15));
            float fn_mic = vnoise2(fw_xy * 0.24);
            float fn = fn_mac * 0.44 + fn_mid * 0.36 + fn_mic * 0.20;
            float slope_y = saturate(lerp(N_geom.y, N.y, 0.55) + (fn - 0.5) * 0.46);
            float slope_m = smoothstep(0.22, 0.78, slope_y);
            float f_cov = smoothstep(lerp(0.84, 0.14, frost_amt), lerp(0.98, 0.54, frost_amt), fn) * slope_m * frost_amt;
            float3 snow_alb = lerp(float3(0.72, 0.81, 0.92), float3(0.92, 0.96, 1.00), fn_mid * 0.6 + fn_mic * 0.4);
            albedo = lerp(albedo, snow_alb, f_cov * 0.82);
            rough = lerp(rough, 0.58, f_cov * 0.62);
        }
        // Phase 7.3: GPU Crater Displacement Map normal perturbation + blast soot/footfall soil compaction
        float3 terr_scar_em = float3(0.0, 0.0, 0.0);
        if (scene.crater_map_bounds.w > 0.01) {
            float2 cr_uv = (world_pos.xz - scene.crater_map_bounds.xy) * scene.crater_map_bounds.z;
            if (cr_uv.x > 0.001 && cr_uv.x < 0.999 && cr_uv.y > 0.001 && cr_uv.y < 0.999) {
                float4 cr = terrain_crater_tex.SampleLevel(pbr_clamp_sampler, cr_uv, 0.0);
                float slope_len = abs(cr.g) + abs(cr.b);
                if (slope_len > 0.002) {
                    N = normalize(N + float3(cr.g, 0.0, cr.b) * (0.78 * scene.crater_map_bounds.w));
                }
                if (cr.a > 0.01) {
                    float sc_t = saturate(cr.a);
                    albedo = lerp(albedo, albedo * float3(0.24, 0.21, 0.19), sc_t * 0.88);
                    rough = lerp(rough, 0.94, sc_t * 0.82);
                } else if (cr.r < -0.02) {
                    float comp_m = saturate(-cr.r * 1.6);
                    albedo *= lerp(1.0, 0.78, comp_m * 0.55);
                    rough = lerp(rough, 0.72, comp_m * 0.45);
                }
            }
        }
        float terr_metal_tmp = 0.0;
        apply_deferred_battle_scars(clip_pos, curr_clip, world_pos, N_geom, N, albedo, rough, terr_metal_tmp, terr_scar_em);
        float cloud_sh_t = is_studio ? 1.0 : eval_land_cloud_shadow(world_pos, L);
        float crater_scorch = saturate(uv2.x);
        float3 crater_ember = terr_scar_em;
        if (crater_scorch > 0.01) {
            float ash_n = vnoise2(world_pos.xz * 0.45) * 0.55 + vnoise2(world_pos.xz * 1.65) * 0.45;
            float3 soot_col = lerp(float3(0.028, 0.024, 0.021), float3(0.085, 0.072, 0.060), ash_n);
            albedo = lerp(albedo, soot_col, crater_scorch * 0.88);
            rough = lerp(rough, 0.96, crater_scorch * 0.85);
            float fresh_heat = saturate(uv2.x - 1.0);
            if (fresh_heat > 0.01) {
                float crack = smoothstep(0.68, 0.92, ash_n) * smoothstep(0.45, 0.95, crater_scorch);
                crater_ember += float3(1.55, 0.38, 0.06) * (crack * fresh_heat * (0.78 + 0.22 * sin(scene.time_sec * 4.5 + world_pos.x)));
            }
        }
        float ao = used_vt ? vt_baked_ao : clamp(uv2.y, 0.24, 1.12);
        float3 env_diff_raw = env_pmrem.SampleLevel(pbr_clamp_sampler, N, 4.0).rgb;
        float env_d_lum = dot(env_diff_raw, float3(0.2126, 0.7152, 0.0722));
        float3 env_diff = lerp(float3(env_d_lum, env_d_lum, env_d_lum), env_diff_raw, 0.86);
        float3 R = reflect(-V, N);
        float3 env_spec = env_pmrem.SampleLevel(pbr_clamp_sampler, R, rough * 4.0).rgb;
        float ndv = clamp(dot(N, V), 0.001, 1.0);
        float F_t = 0.03 + (max(1.0 - rough, 0.03) - 0.03) * pow(1.0 - ndv, 5.0);
        float4 gi_t = sample_brixel_gi(world_pos, N);
        float night_t = (scene.wx_enabled != 0u) ? saturate(scene.wx_surface.w) : 0.0;
        float spec_gain_t = lerp(0.26, 1.15, puddle_m);
        float3 land_sun_t = get_land_sun_color(scene);
        float3 lit = albedo * env_diff * ao * gi_t.a * lerp(0.30, 0.18, night_t)
                   + brdf_ggx(N, V, L, albedo, 0.02, rough) * land_sun_t * (shadow * cloud_sh_t * lerp(1.72, 1.20, night_t))
                   + env_spec * F_t * spec_gain_t * ao * gi_t.a
                   + albedo * gi_t.rgb * lerp(0.54, 0.24, night_t)
                   + crater_ember;
        lit += eval_land_lightning_flash(N, V, albedo, 0.02, rough);
        lit += eval_dynamic_lights(clip_pos, curr_clip, world_pos, N, V, albedo, 0.02, rough, 1.0, 128u);
        float3 out_t = apply_land_aerial_perspective(lit, V, L, cam_dist);
        return make_pbr_result(safe_hdr3(out_t, 64.0), mv, max(puddle_m * 0.35, saturate(crater_ember.r * 0.4)), N, rough, 0.02);
    }

    // --- Path C: High-Res PBR Units, Architecture, UV2 GI Lightmaps & Foliage ---
    bool use_bindless = (pf & 16384u) != 0u;
    bool normal_bc5   = (pf & 32768u) != 0u;
    uint a_slot = use_bindless ? dm.pbr_albedo_slot : min(dm.pbr_albedo_slot, 79u);
    uint n_slot = use_bindless ? dm.pbr_normal_slot : min(dm.pbr_normal_slot, 79u);
    uint o_slot = use_bindless ? dm.pbr_orm_slot    : min(dm.pbr_orm_slot,    79u);
    uint w_slot = use_bindless ? dm.pbr_wear_slot   : min(dm.pbr_wear_slot,   79u);
    float4 tex_albedo = foliage_albedo;
    if (!foliage_only) tex_albedo = sample_ext_albedo(use_bindless, a_slot, uv_tiled, duvx, duvy);
    float4 tex_normal;
    float4 tex_orm;
    float4 tex_wear;
    if (use_bindless) {
        tex_normal = (n_slot > 0u)
            ? bindless_textures[NonUniformResourceIndex(n_slot)].SampleGrad(pbr_sampler, uv_tiled, duvx, duvy)
            : float4(0.5, 0.5, 1.0, 0.5);
        tex_orm = (o_slot > 0u)
            ? bindless_textures[NonUniformResourceIndex(o_slot)].SampleGrad(pbr_sampler, uv_tiled, duvx, duvy)
            : float4(1.0, 0.6, 0.0, 1.0);
        tex_wear = (w_slot > 0u)
            ? bindless_textures[NonUniformResourceIndex(w_slot)].SampleGrad(pbr_clamp_sampler, uv2, duv2x, duv2y)
            : float4(1.0, 0.5, 0.0, 1.0);
    } else {
        tex_normal = pbr_normal_array.SampleGrad(pbr_sampler, float3(uv_tiled, float(n_slot)), duvx, duvy);
        tex_orm    = pbr_aux_array.SampleGrad(pbr_sampler, float3(uv_tiled, float(o_slot)), duvx, duvy);
        tex_wear   = pbr_aux_array.SampleGrad(pbr_clamp_sampler, float3(uv2, float(w_slot)), duv2x, duv2y);
    }

    if (is_unlit_em) {
        float3 em_base = (a_slot > 0u) ? tex_albedo.rgb : float3(1.0, 1.0, 1.0);
        float3 em_hdr = em_base * dm.emissive_rgb.xyz * max(dm.emissive_rgb.w, 1.0);
        return make_pbr_result(clamp(em_hdr, float3(0.0, 0.0, 0.0), float3(24.0, 24.0, 24.0)), mv, 0.70, N_geom, 0.90, 0.0);
    }

    if (!foliage_only && is_foliage && a_slot > 0u && tex_albedo.a < 0.34) {
        return make_pbr_discard();
    }

    float3 base_tint = (dm.base_color.w > 0.5) ? dm.base_color.xyz : float3(1.0, 1.0, 1.0);
    float3 albedo = tex_albedo.rgb * base_tint * inst_color;
    float metallic = saturate((dm.metallic_override >= 0.0) ? dm.metallic_override : mat_info.y);
    float rough = clamp((dm.roughness_override >= 0.0) ? dm.roughness_override : mat_info.z, 0.05, 0.98);
    float ao = 1.0;

    float3 N = N_geom;
    float3 ext_window_glow = float3(0.0, 0.0, 0.0);
    bool is_specglow_ext = (pf & 524288u) != 0u;
    bool gloss_norm_ext  = (pf & 131072u) != 0u;
    bool self_illum_ext  = (pf & 65536u)  != 0u;
    bool hull_det_ext    = (pf & 262144u) != 0u;
    if (n_slot > 0u && !is_glass && !is_thruster) {
        float2 nxy = tex_normal.xy * 2.0 - 1.0;
        float nz = normal_bc5 ? sqrt(max(1.0 - dot(nxy, nxy), 0.01)) : max(tex_normal.z * 2.0 - 1.0, 0.08);
        N = perturb_normal_cotangent(N_geom, dpx, dpy, duvx, duvy, float3(nxy, nz));
        if (gloss_norm_ext && !normal_bc5 && !is_specglow_ext) {
            rough = clamp(rough * lerp(1.28, 0.38, tex_normal.a), 0.10, 0.96);
            metallic = saturate(metallic + smoothstep(0.42, 0.90, tex_normal.a) * 0.24);
        }
    }

    if (is_specglow_ext && !is_thruster && !is_foliage) {
        if (o_slot > 0u) {
            float spec_l = dot(tex_orm.rgb, float3(0.299, 0.587, 0.114));
            rough = clamp(lerp(0.76, 0.20, max(spec_l, tex_orm.a)), 0.12, 0.92);
            metallic = saturate(max(metallic, spec_l * 0.72));
        }
        if (n_slot > 0u && !normal_bc5 && tex_normal.a > 0.04) {
            float3 em_lin = pow(max(dm.emissive_rgb.xyz, float3(0.0, 0.0, 0.0)), float3(2.2, 2.2, 2.2));
            float3 win_col = (dot(dm.emissive_rgb.xyz, float3(1.0, 1.0, 1.0)) > 0.05)
                ? em_lin
                : lerp(float3(1.0, 0.80, 0.45), tex_albedo.rgb * 1.2 + float3(0.18, 0.22, 0.28), 0.35);
            float em_gain = (dm.emissive_rgb.w > 0.01) ? min(dm.emissive_rgb.w, 2.0) * 1.45 : 1.15;
            float3 base_w = win_col * (tex_normal.a * em_gain);
            if (is_space && cam_dist < 760.0 && tex_normal.a > 0.10) {
                float3 room_w = eval_interior_parallax_window(world_pos, V, N, win_col, 0.15) * (tex_normal.a * em_gain * 1.42);
                base_w = lerp(base_w, room_w, (1.0 - smoothstep(280.0, 760.0, cam_dist)) * 0.72);
            }
            ext_window_glow += base_w;
        }
    } else if ((pf & 4u) != 0u && o_slot > 0u && !is_thruster && !is_foliage) {
        if ((pf & 64u) != 0u) {
            ao *= lerp(0.40, 1.0, tex_orm.r);
            rough = clamp(tex_orm.g, 0.06, 0.96);
            metallic = saturate(tex_orm.b);
        } else {
            ao *= lerp(0.55, 1.0, tex_orm.r);
            rough = clamp(rough + (tex_orm.g - 0.5) * 0.28, 0.08, 0.98);
            metallic = saturate(metallic + (tex_orm.b - 0.5) * 0.14 * step(0.05, metallic));
        }
    }
    if (self_illum_ext && !is_foliage && !is_glass && !is_thruster) {
        rough = clamp(lerp(0.78, 0.22, tex_albedo.a), 0.12, 0.94);
        metallic = saturate(metallic + smoothstep(0.45, 0.92, tex_albedo.a) * 0.26);
    }
    if (hull_det_ext && is_space && !is_glass && !is_thruster && !is_foliage) {
        apply_space_hull_detail(uv_tiled, albedo, cam_dist, N_geom, dpx, dpy, duvx, duvy, N, albedo, rough, metallic, ao);
    }

    // Phase 21.3: Game-Agnostic Triplanar World-Scale Scan & Organic Micro-Relief Shading (TR_RHI_PBR_FLAG_TRIPLANAR_ORGANIC = 1<<22).
    // Supports BOTH authored 2K triplanar albedo+normal scans (zero UV stretching on large cliffs/aprons)
    // AND zero-texture procedural triplanar mineral/bark/dermal relief with derivative bump and cavity AO.
    bool is_triplanar_organic = (pf & 4194304u) != 0u;
    if (is_triplanar_organic && !is_glass && !is_thruster && !is_foliage) {
        float3 tri_w = pow(max(abs(N_geom), float3(1e-4, 1e-4, 1e-4)), float3(4.0, 4.0, 4.0));
        tri_w /= max(tri_w.x + tri_w.y + tri_w.z, 1e-4);
        float tri_freq = max(dm.uv_scale, 0.015) * 1.85;
        float2 p_yz = world_pos.zy * tri_freq;
        float2 p_xz = world_pos.xz * tri_freq;
        float2 p_xy = world_pos.xy * tri_freq;
        float tex_freq = tri_freq * 0.25;
        if (a_slot > 0u && use_bindless) {
            float4 cx = bindless_textures[NonUniformResourceIndex(a_slot)].SampleGrad(pbr_sampler, p_yz * 0.25, dpx.zy * tex_freq, dpy.zy * tex_freq);
            float4 cy = bindless_textures[NonUniformResourceIndex(a_slot)].SampleGrad(pbr_sampler, p_xz * 0.25, dpx.xz * tex_freq, dpy.xz * tex_freq);
            float4 cz = bindless_textures[NonUniformResourceIndex(a_slot)].SampleGrad(pbr_sampler, p_xy * 0.25, dpx.xy * tex_freq, dpy.xy * tex_freq);
            albedo = (cx.rgb * tri_w.x + cy.rgb * tri_w.y + cz.rgb * tri_w.z) * base_tint * inst_color;
        }
        if (n_slot > 0u && use_bindless) {
            float4 nx_s = bindless_textures[NonUniformResourceIndex(n_slot)].SampleGrad(pbr_sampler, p_yz * 0.25, dpx.zy * tex_freq, dpy.zy * tex_freq);
            float4 ny_s = bindless_textures[NonUniformResourceIndex(n_slot)].SampleGrad(pbr_sampler, p_xz * 0.25, dpx.xz * tex_freq, dpy.xz * tex_freq);
            float4 nz_s = bindless_textures[NonUniformResourceIndex(n_slot)].SampleGrad(pbr_sampler, p_xy * 0.25, dpx.xy * tex_freq, dpy.xy * tex_freq);
            float2 b_x = nx_s.xy * 2.0 - 1.0;
            float2 b_y = ny_s.xy * 2.0 - 1.0;
            float2 b_z = nz_s.xy * 2.0 - 1.0;
            float3 tx = normal_bc5 ? float3(b_x, sqrt(max(1.0 - dot(b_x, b_x), 0.01))) : (nx_s.xyz * 2.0 - 1.0);
            float3 ty = normal_bc5 ? float3(b_y, sqrt(max(1.0 - dot(b_y, b_y), 0.01))) : (ny_s.xyz * 2.0 - 1.0);
            float3 tz = normal_bc5 ? float3(b_z, sqrt(max(1.0 - dot(b_z, b_z), 0.01))) : (nz_s.xyz * 2.0 - 1.0);
            float3 tri_slope = float3(0.0, tx.y, tx.x) * tri_w.x
                             + float3(ty.x, 0.0, ty.y) * tri_w.y
                             + float3(tz.x, tz.y, 0.0) * tri_w.z;
            N = normalize(N_geom + (tri_slope - dot(tri_slope, N_geom) * N_geom) * 0.85);
            if (!normal_bc5) {
                float tri_r = nx_s.a * tri_w.x + ny_s.a * tri_w.y + nz_s.a * tri_w.z;
                if (tri_r > 0.04 && tri_r < 0.99) rough = clamp(tri_r, 0.24, 0.96);
            }
        } else {
            // Multi-octave procedural triplanar dermal/mineral micro-relief & derivative bump (when no authored 2K normal scan is bound)
            float n_x1 = vnoise2(p_yz * 2.3);
            float n_x2 = vnoise2(p_yz * 6.7 + float2(n_x1 * 1.4, -n_x1 * 1.1));
            float n_y1 = vnoise2(p_xz * 2.3 + float2(7.1, 3.3));
            float n_y2 = vnoise2(p_xz * 6.7 + float2(n_y1 * 1.4, -n_y1 * 1.1));
            float n_z1 = vnoise2(p_xy * 2.3 + float2(13.7, 5.9));
            float n_z2 = vnoise2(p_xy * 6.7 + float2(n_z1 * 1.4, -n_z1 * 1.1));
            float rx = n_x1 * 0.58 + n_x2 * 0.42;
            float ry = n_y1 * 0.58 + n_y2 * 0.42;
            float rz = n_z1 * 0.58 + n_z2 * 0.42;
            float relief = rx * tri_w.x + ry * tri_w.y + rz * tri_w.z;
            float eps = 0.08;
            float dx_x = vnoise2((p_yz + float2(eps, 0.0)) * 5.2) - vnoise2((p_yz - float2(eps, 0.0)) * 5.2);
            float dy_x = vnoise2((p_yz + float2(0.0, eps)) * 5.2) - vnoise2((p_yz - float2(0.0, eps)) * 5.2);
            float dx_y = vnoise2((p_xz + float2(eps, 0.0)) * 5.2) - vnoise2((p_xz - float2(eps, 0.0)) * 5.2);
            float dy_y = vnoise2((p_xz + float2(0.0, eps)) * 5.2) - vnoise2((p_xz - float2(0.0, eps)) * 5.2);
            float dx_z = vnoise2((p_xy + float2(eps, 0.0)) * 5.2) - vnoise2((p_xy - float2(eps, 0.0)) * 5.2);
            float dy_z = vnoise2((p_xy + float2(0.0, eps)) * 5.2) - vnoise2((p_xy - float2(0.0, eps)) * 5.2);
            float3 tri_bump = float3(
                dy_y * tri_w.y + dx_z * tri_w.z,
                dy_x * tri_w.x + dy_z * tri_w.z,
                dx_x * tri_w.x + dx_y * tri_w.y
            ) * 0.62;
            N = normalize(N + tri_bump - N_geom * dot(tri_bump, N_geom));
            float pore_ao = lerp(0.68, 1.12, relief);
            albedo *= pore_ao;
            rough = clamp(rough + (0.5 - relief) * 0.24, 0.26, 0.94);
            metallic = min(metallic, 0.08);
            ao *= lerp(0.76, 1.0, smoothstep(0.18, 0.78, relief));
        }
    }

    if ((pf & 2u) != 0u && w_slot > 0u && !is_glass && !is_thruster) {
        float uWearAo = saturate(tex_wear.r);
        float uWearChip = saturate(tex_wear.b);
        float uWearSoot = saturate((0.46 - tex_wear.g) * 2.4);
        float uWearMod = clamp(0.42 + tex_wear.g * 1.16, 0.34, 1.24) * lerp(0.28, 1.0, uWearAo);
        albedo *= uWearMod;
        albedo = lerp(albedo, float3(0.22, 0.24, 0.28), uWearChip * 0.72);
        metallic = lerp(metallic, 0.74, uWearChip * 0.65);
        rough = clamp(lerp(rough, 0.34, uWearChip * 0.55) + uWearSoot * 0.14, 0.08, 0.98);
        ao *= lerp(0.42, 1.0, uWearAo);
    } else if ((pf & 1u) != 0u && !is_glass && !is_thruster) {
        albedo *= vcolor.rgb;
        ao *= clamp(dot(vcolor.rgb, float3(0.3333, 0.3333, 0.3333)), 0.35, 1.0);
    }

    bool is_land_ext = !is_space && !is_studio && !is_lightmap && (scene.feature_flags & 1024u) == 0u;
    float wx_coat_ext = 0.0;
    float3 wx_em_ext = float3(0.0, 0.0, 0.0);
    if (is_foliage) {
        rough = max(rough, 0.56);
        metallic = min(metallic, 0.04);
    }
    if (is_glass) {
        rough = min(rough, 0.12);
        metallic = max(metallic, 0.12);
    } else if (is_land_ext && !is_foliage && !is_thruster) {
        apply_land_terrain_skirt(world_pos, N_geom, foot_h, albedo, rough, metallic, ao);
        apply_land_unit_weather_response(world_pos, N_geom, foot_h, albedo, rough, metallic, ao, wx_coat_ext, wx_em_ext);
    }
    if (is_land_ext) {
        shadow *= eval_land_cloud_shadow(world_pos, L);
    }
    rough = apply_specular_aa_grad(dnx_geom, dny_geom, rough);

    float ndv = clamp(dot(N, V), 0.001, 1.0);
    float3 R = reflect(-V, N);
    float3 env_spec = env_pmrem.SampleLevel(pbr_clamp_sampler, R, rough * 4.0).rgb;
    float3 env_diff_raw = env_pmrem.SampleLevel(pbr_clamp_sampler, N, 4.0).rgb;
    float env_p_lum = dot(env_diff_raw, float3(0.2126, 0.7152, 0.0722));
    float3 env_diff = is_land_ext ? lerp(float3(env_p_lum, env_p_lum, env_p_lum), env_diff_raw, 0.86) : env_diff_raw;
    float3 F0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
    float3 F_ibl = F0 + (max(float3(1.0 - rough, 1.0 - rough, 1.0 - rough), F0) - F0) * pow(1.0 - ndv, 5.0);
    float ibl_base = is_glass ? 0.96 : ((is_metal_fl || metallic > 0.55) ? 0.72 : 0.26);
    float ibl_gain = ibl_base * (1.0 - rough * 0.52);

    float3 fill_dir = normalize(float3(-L.x, max(-L.y, 0.28), -L.z));
    float night_ext = (is_land_ext && scene.wx_enabled != 0u) ? saturate(scene.wx_surface.w) : 0.0;
    float3 gnd_bounce = ((dot(scene.atmo_ground_tint.xyz, float3(1.0, 1.0, 1.0)) > 0.02)
        ? (scene.atmo_ground_tint.xyz * 0.34) : float3(0.15, 0.13, 0.11)) * (1.0 - night_ext * 0.78);
    float3 fill_col = is_studio ? float3(0.44, 0.48, 0.56)
                    : (is_space ? float3(0.06, 0.09, 0.16) : gnd_bounce);
    float diff_ibl_scale = is_studio ? 0.58 : (is_space ? 0.34 : 0.30);
    float3 key_sun = is_land_ext ? (get_land_sun_color(scene) * 1.66) : sun_col;

    float3 scar_em_ext = float3(0.0, 0.0, 0.0);
    if (!is_foliage && !is_glass && !is_thruster) {
        apply_deferred_battle_scars(clip_pos, curr_clip, world_pos, N_geom, N, albedo, rough, metallic, scar_em_ext);
    }
    float4 gi_p = is_studio ? float4(0.0, 0.0, 0.0, 1.0) : sample_brixel_gi(world_pos, N);
    float3 lit = albedo * env_diff * (diff_ibl_scale * lerp(1.0, 0.52, night_ext)) * ao * gi_p.a * (1.0 - metallic * 0.58)
               + brdf_ggx(N, V, L, albedo, metallic, rough) * key_sun * shadow
               + brdf_ggx(N, V, fill_dir, albedo, metallic, rough) * fill_col * ao * gi_p.a
               + env_spec * F_ibl * ibl_gain * ao * gi_p.a
               + albedo * gi_p.rgb * (1.0 - metallic * 0.58) * (is_land_ext ? lerp(0.34, 0.16, night_ext) : 0.85);
    if (is_land_ext) {
        lit += eval_land_lightning_flash(N, V, albedo, metallic, rough);
    }
    float ext_cc = is_glass ? 0.65 : max((1.0 - smoothstep(0.14, 0.34, rough)) * 0.28, wx_coat_ext);
    lit += eval_clearcoat_lobe(N, V, L, key_sun, shadow, ext_cc, apply_specular_aa_grad(dnx_geom, dny_geom, lerp(0.13, 0.08, saturate(wx_coat_ext * 1.5)))) + wx_em_ext;
    if (is_space && !is_studio) {
        lit += eval_space_planetshine(N, V, L, albedo, metallic, rough, sun_col) * ao;
    }

    if (is_foliage) {
        float leaf_tip = saturate(uv.y);
        // Phase 24: Organic per-clump chlorophyll/dryness micro-variation + richer backlit canopy translucency
        float clump_h = hash21(floor(world_pos.xz * 0.14));
        float3 clump_shift = lerp(float3(0.92, 1.05, 0.90), float3(1.10, 0.98, 0.84), clump_h);
        albedo *= lerp(float3(1.0, 1.0, 1.0), clump_shift, 0.55);
        if (!is_space && !is_studio && dot(scene.atmo_ground_tint.xyz, float3(1.0, 1.0, 1.0)) > 0.02) {
            float root_m = (1.0 - smoothstep(0.0, 0.44, leaf_tip)) * 0.48;
            albedo = lerp(albedo, scene.atmo_ground_tint.xyz * 0.90, root_m);
        }
        float root_ao = lerp(0.68, 1.0, smoothstep(0.0, 0.38, leaf_tip));
        lit *= root_ao;
        float3 lt_dir = normalize(L + N * 0.26);
        float fwd = saturate(dot(V, -lt_dir));
        float back_sun = pow(fwd, 3.2) * 1.05 + pow(fwd, 1.5) * 0.28 + saturate(dot(-N_geom, L)) * 0.32;
        float rim_w = pow(1.0 - ndv, 2.6) * (0.28 + 0.72 * pow(saturate(dot(-V, L)), 1.5)) * 0.52;
        float3 chloro_t = lerp(float3(1.18, 1.28, 0.58), float3(0.55, 0.78, 1.05), night_ext);
        lit += albedo * chloro_t * key_sun * ((back_sun + rim_w) * (0.34 + 0.66 * shadow) * (0.30 + 0.34 * leaf_tip) * (1.0 - night_ext * 0.82));
    }

    if (!is_studio) {
        lit += eval_dynamic_lights(clip_pos, curr_clip, world_pos, N, V, albedo, metallic, rough, 1.0, 128u);
    }

    if (is_lightmap) {
        float3 lm_raw = (w_slot > 0u) ? tex_wear.rgb : float3(0.18, 0.22, 0.28);
        float3 lm_lin = pow(max(lm_raw, float3(0.002, 0.002, 0.002)), float3(2.1, 2.1, 2.1));
        float lm_gain = is_obsidian ? 0.92 : 1.48;
        float3 b_lit = albedo * (lm_lin * lm_gain + float3(0.012, 0.017, 0.026));
        b_lit += brdf_ggx(N, V, normalize(float3(0.0, 0.85, -0.52)), albedo, metallic, rough) * float3(0.36, 0.44, 0.56);
        b_lit += env_spec * F_ibl * (is_obsidian ? 0.65 : 0.28);
        if (is_obsidian) {
            float seam_x = smoothstep(0.008, 0.024, abs(frac(world_pos.x * 1.05 + 0.5) - 0.5));
            float seam_z = smoothstep(0.006, 0.020, abs(frac(world_pos.z * 0.82) - 0.5));
            float panel_m = 0.78 + 0.22 * seam_x * seam_z;
            float fres_f = lerp(0.22, 1.0, pow(1.0 - ndv, 2.6));
            float strip_glint = exp(-pow(world_pos.x * 1.15, 2.0)) * smoothstep(5.5, -3.5, world_pos.z);
            float3 vp_refl = float3(0.38, 0.56, 0.78) * strip_glint * fres_f * 0.48;
            float ceil_band = pow(max(0.5 + 0.5 * cos(world_pos.z * 1.75 + 0.4), 0.0), 6.0) * exp(-pow(world_pos.x * 0.95, 2.0));
            float3 ceil_refl = float3(0.72, 0.84, 1.0) * ceil_band * fres_f * 0.42;
            b_lit = b_lit * panel_m + (vp_refl + ceil_refl) * panel_m;
        }
        b_lit += eval_dynamic_lights(clip_pos, curr_clip, world_pos, N, V, albedo, metallic, rough, 0.65, 32u);
        b_lit += dm.emissive_rgb.xyz * dm.emissive_rgb.w;
        return make_pbr_result(clamp(b_lit, float3(0.0, 0.0, 0.0), float3(24.0, 24.0, 24.0)), mv, 0.0, N, is_obsidian ? 0.12 : rough, is_obsidian ? 0.85 : metallic);
    }

    float3 em_term = (is_specglow_ext ? float3(0.0, 0.0, 0.0) : (dm.emissive_rgb.xyz * dm.emissive_rgb.w * (a_slot > 0u ? tex_albedo.rgb : float3(1.0, 1.0, 1.0))))
                   + inst_color * (mat_info.x * (is_specglow_ext ? 0.0 : 2.2))
                   + ext_window_glow;
    if (is_thruster) {
        float thrust_core = pow(ndv, 2.2) * 0.48;
        float thrust_peak = max(em_term.r, max(em_term.g, em_term.b));
        em_term = lerp(em_term, float3(1.0, 0.96, 0.90) * thrust_peak, thrust_core) * 2.2;
    }
    lit += em_term + scar_em_ext;

    float3 final_hdr = lit;
    if (is_land_ext) {
        final_hdr = apply_land_aerial_perspective(lit, V, L, cam_dist);
    } else if (!is_studio && (scene.feature_flags & 262144u) == 0u) {
        float fog = 1.0 - exp(-cam_dist * scene.fog_color_density.w);
        final_hdr = lerp(lit, scene.fog_color_density.xyz, clamp(fog, 0.0, 0.85));
    }
    float react_ext = is_thruster ? 0.75 : (is_glass ? 0.45 : 0.0);
    return make_pbr_result(safe_hdr3(final_hdr, 64.0), mv, react_ext, N, rough, metallic);
}

#endif // THREERT_PBR_SHADING_HLSLI
