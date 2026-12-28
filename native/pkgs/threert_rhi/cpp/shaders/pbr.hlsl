// Pass 3 (Geometry): HDR Cook-Torrance GGX PBR + GPU Skinning + 4-Layer Splat Terrain + Water/Lava + Orbital Planets + PMREM + 3-Cascade CSM
// Shares the exact PBR lighting core (`pbr_shading.hlsli`) with the Phase 5.2 Compute Visibility Buffer (`vbuffer.hlsl`).
#include "common.hlsli"

cbuffer SceneCB : register(b0) {
    SceneParams scene;
};

cbuffer LightingCB : register(b2) {
    LightingParams light_p;
};

struct DrawPush {
    uint draw_mesh_id;
};
#ifdef __spirv__
[[vk::push_constant]] DrawPush draw_push;
#else
ConstantBuffer<DrawPush> draw_push : register(b1);
#endif

StructuredBuffer<InstanceData> instances       : register(t0);
StructuredBuffer<uint>         visible_indices : register(t1);
StructuredBuffer<PointLight>   lights          : register(t2);
Texture2DArray<float>          shadow_map      : register(t3);
Texture2DArray<float4>         albedo_array    : register(t4);
StructuredBuffer<Mat4Cols>     skin_mats       : register(t5);
Texture2DArray<float4>         normal_array    : register(t6);
Texture2DArray<float4>         pbr_albedo_array: register(t7);
Texture2DArray<float4>         pbr_normal_array: register(t8);
Texture2DArray<float4>         pbr_aux_array   : register(t9);
TextureCube<float4>            env_pmrem       : register(t10);
StructuredBuffer<DrawMeta>     draw_metas      : register(t11);
StructuredBuffer<Mat4Cols>     prev_models     : register(t12);
StructuredBuffer<Mat4Cols>     prev_skin_mats  : register(t13);
Texture2D<float>               vsm_phys_atlas  : register(t14);
Texture2DArray<uint>           vsm_page_table  : register(t15);
StructuredBuffer<uint2>        cluster_grid    : register(t16);
StructuredBuffer<uint>         cluster_indices : register(t17);
Texture3D<float4>              gi_rad_near     : register(t18);
Texture3D<float4>              gi_rad_far      : register(t19);
Texture2D<float4>              foliage_stamp_tex : register(t20);
Texture2D<float4>              bindless_textures[] : register(t0, space1);

Texture2D<float>       cloud_shadow_tex  : register(t22);
Texture2D<float4>      terrain_crater_tex: register(t23);
StructuredBuffer<BattleScarData> battle_scars : register(t24);

SamplerComparisonState shadow_sampler    : register(s0);
SamplerState           albedo_sampler    : register(s1);
SamplerState           pbr_sampler       : register(s2);
SamplerState           pbr_clamp_sampler : register(s3);

#include "pbr_shading.hlsli"

struct VertIn {
    float3 pos    : POSITION;
    float3 normal : NORMAL;
    float2 uv     : TEXCOORD0;
};

struct SkinnedVertIn {
    float3 pos     : POSITION;
    float3 normal  : NORMAL;
    float2 uv      : TEXCOORD0;
    uint4  joints  : BLENDINDICES;
    float4 weights : BLENDWEIGHT;
};

struct PbrVertIn {
    float3 pos    : POSITION;
    float3 normal : NORMAL;
    float2 uv     : TEXCOORD0;
    float2 uv2    : TEXCOORD1;
    uint   color  : COLOR0;
};

struct PbrOut {
    float4 clip_pos  : SV_Position;
    float3 world_pos : TEXCOORD0;
    float3 world_n   : TEXCOORD1;
    float2 uv        : TEXCOORD2;
    float3 color     : TEXCOORD3;
    float4 mat_info  : TEXCOORD4; // x=emissive, y=metallic, z=roughness, w=mesh_id
    float  tex_flags : TEXCOORD5;
    float4 curr_clip : TEXCOORD6;
    float4 prev_clip : TEXCOORD7;
    float  foot_h    : TEXCOORD8;
};

struct PbrExtOut {
    float4 clip_pos   : SV_Position;
    float3 world_pos  : TEXCOORD0;
    float3 world_n    : TEXCOORD1;
    float2 uv         : TEXCOORD2;
    float2 uv2        : TEXCOORD3;
    float4 vcolor     : TEXCOORD4;
    float3 inst_color : TEXCOORD5;
    float4 mat_info   : TEXCOORD6;
    float4 curr_clip  : TEXCOORD7;
    float4 prev_clip  : TEXCOORD8;
    float  foot_h     : TEXCOORD9;
};

struct ScenePsOut {
    float4 hdr      : SV_Target0;
    float2 mv       : SV_Target1;
    float  reactive : SV_Target2;
    float4 gbuf_nrm : SV_Target3;
};

ScenePsOut make_scene_out(float3 hdr, float2 mv, float reactive, float3 N, float rough, float metallic) {
    ScenePsOut o;
    o.hdr = float4(hdr, 1.0);
    o.mv = mv;
    o.reactive = reactive;
    o.gbuf_nrm = float4(oct_encode(N), saturate(rough), saturate(metallic));
    return o;
}

ScenePsOut make_water_scene_out(float3 hdr, float2 mv, float reactive, float3 N, float rough, float depth_eff) {
    ScenePsOut o;
    o.hdr = float4(hdr, 1.0);
    o.mv = mv;
    o.reactive = reactive;
    // Negative .w in RGBA16F normal G-buffer tags water pixels and passes optical depth to DXR RT Water with zero extra memory.
    o.gbuf_nrm = float4(oct_encode(N), saturate(rough), -clamp(depth_eff, 0.005, 1.0));
    return o;
}

ScenePsOut shade_result_to_ps(PbrShadeResult r) {
    if (r.discarded) discard;
    ScenePsOut o;
    o.hdr = r.hdr;
    o.mv = r.mv;
    o.reactive = r.reactive;
    o.gbuf_nrm = r.gbuf_nrm;
    return o;
}

// --- Standard + Skinned Vertex Shaders ---

PbrOut vs_pbr(VertIn v, uint iid : SV_InstanceID) {
    DrawMeta dm = draw_metas[draw_push.draw_mesh_id];
    bool use_gpu_cull = (scene.feature_flags & 4u) != 0u;
    uint slot_idx = dm.mesh_offset + iid;
    uint idx = use_gpu_cull ? visible_indices[slot_idx] : slot_idx;
    InstanceData inst = instances[idx];
    Mat4Cols model = { inst.m0, inst.m1, inst.m2, inst.m3 };
    float4 world = mul_col(model, float4(v.pos, 1.0));

    float3 n0 = inst.m0.xyz / max(dot(inst.m0.xyz, inst.m0.xyz), 1e-6);
    float3 n1 = inst.m1.xyz / max(dot(inst.m1.xyz, inst.m1.xyz), 1e-6);
    float3 n2 = inst.m2.xyz / max(dot(inst.m2.xyz, inst.m2.xyz), 1e-6);
    float3 wn_raw = n0 * v.normal.x + n1 * v.normal.y + n2 * v.normal.z;
    float wn_l2 = dot(wn_raw, wn_raw);
    float3 wn = (wn_l2 > 1e-8) ? (wn_raw * rsqrt(wn_l2)) : float3(0.0, 1.0, 0.0);

    PbrOut o;
    o.clip_pos = mul_col(scene.view_proj, world);
    o.world_pos = world.xyz;
    o.world_n = wn;
    o.uv = v.uv;
    o.color = inst.color_emissive.xyz;
    o.mat_info = float4(inst.color_emissive.w, inst.mat_meta.x, inst.mat_meta.y, inst.mat_meta.z);
    o.tex_flags = inst.mat_meta.w;
    o.curr_clip = mul_col(scene.unjittered_vp, world);
    float4 prev_world = mul_col(prev_models[idx], float4(v.pos, 1.0));
    o.prev_clip = mul_col(scene.prev_unjittered_vp, prev_world);
    o.foot_h = world.y - inst.m3.y;
    return o;
}

PbrOut vs_pbr_skinned(SkinnedVertIn v, uint iid : SV_InstanceID) {
    DrawMeta dm = draw_metas[draw_push.draw_mesh_id];
    bool use_gpu_cull = (scene.feature_flags & 4u) != 0u;
    uint slot_idx = dm.mesh_offset + iid;
    uint idx = use_gpu_cull ? visible_indices[slot_idx] : slot_idx;
    InstanceData inst = instances[idx];
    uint sb = resolve_instance_skin_base(inst, dm);
    Mat4Cols skin_m = blend_skin4(
        skin_mats[sb + min(v.joints.x, 127u)], v.weights.x,
        skin_mats[sb + min(v.joints.y, 127u)], v.weights.y,
        skin_mats[sb + min(v.joints.z, 127u)], v.weights.z,
        skin_mats[sb + min(v.joints.w, 127u)], v.weights.w
    );
    Mat4Cols prev_skin_m = blend_skin4(
        prev_skin_mats[sb + min(v.joints.x, 127u)], v.weights.x,
        prev_skin_mats[sb + min(v.joints.y, 127u)], v.weights.y,
        prev_skin_mats[sb + min(v.joints.z, 127u)], v.weights.z,
        prev_skin_mats[sb + min(v.joints.w, 127u)], v.weights.w
    );
    float3 local_p = mul_col(skin_m, float4(v.pos, 1.0)).xyz;
    float3 prev_local_p = mul_col(prev_skin_m, float4(v.pos, 1.0)).xyz;
    float3 sn_raw = mul_col(skin_m, float4(v.normal, 0.0)).xyz;
    float sn_l2 = dot(sn_raw, sn_raw);
    float3 sn = (sn_l2 > 1e-8) ? (sn_raw * rsqrt(sn_l2)) : float3(0.0, 1.0, 0.0);

    Mat4Cols model = { inst.m0, inst.m1, inst.m2, inst.m3 };
    float4 world = mul_col(model, float4(local_p, 1.0));
    float4 prev_world = mul_col(prev_models[idx], float4(prev_local_p, 1.0));
    float3 n0 = inst.m0.xyz / max(dot(inst.m0.xyz, inst.m0.xyz), 1e-6);
    float3 n1 = inst.m1.xyz / max(dot(inst.m1.xyz, inst.m1.xyz), 1e-6);
    float3 n2 = inst.m2.xyz / max(dot(inst.m2.xyz, inst.m2.xyz), 1e-6);
    float3 wn_raw = n0 * sn.x + n1 * sn.y + n2 * sn.z;
    float wn_l2 = dot(wn_raw, wn_raw);
    float3 wn = (wn_l2 > 1e-8) ? (wn_raw * rsqrt(wn_l2)) : float3(0.0, 1.0, 0.0);

    PbrOut o;
    o.clip_pos = mul_col(scene.view_proj, world);
    o.world_pos = world.xyz;
    o.world_n = wn;
    o.uv = v.uv;
    o.color = inst.color_emissive.xyz;
    o.mat_info = float4(inst.color_emissive.w, inst.mat_meta.x, inst.mat_meta.y, inst.mat_meta.z);
    o.tex_flags = inst.mat_meta.w;
    o.curr_clip = mul_col(scene.unjittered_vp, world);
    o.prev_clip = mul_col(scene.prev_unjittered_vp, prev_world);
    o.foot_h = -100.0;
    return o;
}

// --- Standard & Skinned PBR Fragment Shader ---

ScenePsOut fs_pbr(PbrOut inp) {
    float3 dpx = ddx(inp.world_pos);
    float3 dpy = ddy(inp.world_pos);
    float2 duvx = ddx(inp.uv);
    float2 duvy = ddy(inp.uv);
    float n_l2 = dot(inp.world_n, inp.world_n);
    float3 N_geom = (n_l2 > 1e-8) ? (inp.world_n * rsqrt(n_l2)) : float3(0.0, 1.0, 0.0);
    float3 dnx = ddx(N_geom);
    float3 dny = ddy(N_geom);
    PbrShadeResult r = eval_pbr_std_core(
        draw_push.draw_mesh_id, inp.clip_pos, inp.world_pos, dpx, dpy,
        inp.world_n, dnx, dny, inp.uv, duvx, duvy,
        inp.color, inp.mat_info, inp.tex_flags, inp.curr_clip, inp.prev_clip, inp.foot_h);
    return shade_result_to_ps(r);
}

// --- Extended High-Res Mipmapped PBR Vertex & Fragment Shaders ---

PbrExtOut vs_pbr_ext(PbrVertIn v, uint iid : SV_InstanceID) {
    DrawMeta dm = draw_metas[draw_push.draw_mesh_id];
    bool use_gpu_cull = (scene.feature_flags & 4u) != 0u;
    uint slot_idx = dm.mesh_offset + iid;
    uint idx = use_gpu_cull ? visible_indices[slot_idx] : slot_idx;
    InstanceData inst = instances[idx];
    Mat4Cols model = { inst.m0, inst.m1, inst.m2, inst.m3 };
    float4 world = mul_col(model, float4(v.pos, 1.0));
    float4 prev_world = mul_col(prev_models[idx], float4(v.pos, 1.0));
    if ((dm.pbr_flags & 128u) != 0u && scene.crater_map_bounds.w > 0.01) {
        apply_terrain_crater_disp(world, prev_world);
    }
    if ((dm.pbr_flags & 512u) != 0u) {
        apply_foliage_vertex_disp(world, prev_world, inst.color_emissive.xyz, inst.m3.y);
    }
    float3 n0 = inst.m0.xyz / max(dot(inst.m0.xyz, inst.m0.xyz), 1e-6);
    float3 n1 = inst.m1.xyz / max(dot(inst.m1.xyz, inst.m1.xyz), 1e-6);
    float3 n2 = inst.m2.xyz / max(dot(inst.m2.xyz, inst.m2.xyz), 1e-6);
    float3 wn_raw = n0 * v.normal.x + n1 * v.normal.y + n2 * v.normal.z;
    float wn_l2 = dot(wn_raw, wn_raw);
    float3 wn = (wn_l2 > 1e-8) ? (wn_raw * rsqrt(wn_l2)) : float3(0.0, 1.0, 0.0);

    PbrExtOut o;
    o.clip_pos = mul_col(scene.view_proj, world);
    o.world_pos = world.xyz;
    o.world_n = wn;
    o.uv = v.uv;
    o.uv2 = v.uv2;
    o.vcolor = unpack_rgba8_unorm(v.color);
    o.inst_color = inst.color_emissive.xyz;
    o.mat_info = float4(inst.color_emissive.w, inst.mat_meta.x, inst.mat_meta.y, inst.mat_meta.z);
    o.curr_clip = mul_col(scene.unjittered_vp, world);
    o.prev_clip = mul_col(scene.prev_unjittered_vp, prev_world);
    o.foot_h = world.y - inst.m3.y;
    return o;
}

float lava_fbm(float2 p) {
    float v = 0.0;
    float a = 0.52;
    float2 q = p;
    [unroll]
    for (uint i = 0u; i < 4u; ++i) {
        v += a * vnoise2(q);
        q = float2(q.x * 1.62 - q.y * 1.18 + 3.1, q.x * 1.18 + q.y * 1.62 + 1.7);
        a *= 0.50;
    }
    return v;
}

float3 water_wave_normal(float2 xz, float t) {
    float2 q0 = xz * 0.055 + float2(t * 0.14, -t * 0.11);
    float2 q1 = xz * 0.145 + float2(-t * 0.22, t * 0.17);
    float2 q2 = xz * 0.380 + float2(t * 0.42, t * 0.31);
    float eps = 0.35;
    float h0 = vnoise2(q0) * 0.55 + vnoise2(q1) * 0.30 + vnoise2(q2) * 0.15;
    float hx = vnoise2(q0 + float2(eps * 0.055, 0.0)) * 0.55 + vnoise2(q1 + float2(eps * 0.145, 0.0)) * 0.30 + vnoise2(q2 + float2(eps * 0.380, 0.0)) * 0.15;
    float hz = vnoise2(q0 + float2(0.0, eps * 0.055)) * 0.55 + vnoise2(q1 + float2(0.0, eps * 0.145)) * 0.30 + vnoise2(q2 + float2(0.0, eps * 0.380)) * 0.15;
    float p0 = dot(xz, float2( 0.19,  0.13)) + t * 1.35 + h0 * 2.4;
    float p1 = dot(xz, float2(-0.15,  0.24)) - t * 1.10 + h0 * 1.8;
    float p2 = dot(xz, float2( 0.48, -0.34)) + t * 2.15 - h0 * 1.4;
    float dx = (hx - h0) * 3.8 + cos(p0) * 0.075 - cos(p1) * 0.062 + cos(p2) * 0.048;
    float dz = (hz - h0) * 3.8 + cos(p0) * 0.052 + cos(p1) * 0.078 - cos(p2) * 0.042;
    return normalize(float3(-dx, 1.0, -dz));
}

ScenePsOut fs_pbr_ext(PbrExtOut inp, bool is_front : SV_IsFrontFace) {
    DrawMeta dm = draw_metas[draw_push.draw_mesh_id];
    float3 dpx = ddx(inp.world_pos);
    float3 dpy = ddy(inp.world_pos);
    float2 duvx_raw = ddx(inp.uv);
    float2 duvy_raw = ddy(inp.uv);
    float2 duv2x = ddx(inp.uv2);
    float2 duv2y = ddy(inp.uv2);

    uint pf = dm.pbr_flags;
    bool is_water   = (pf & 256u)  != 0u;
    bool is_foliage = (pf & 512u)  != 0u;
    bool is_orbital = (pf & 1024u) != 0u;

    // Shared Terrain Splat (Path A) and PBR Units/Architecture/Foliage/Lightmaps (Path C)
    if (!is_water && !is_orbital) {
        float3 wn = inp.world_n;
        if (is_foliage && !is_front) wn = -wn;
        float n_l2 = dot(wn, wn);
        float3 N_g = (n_l2 > 1e-8) ? (wn * rsqrt(n_l2)) : float3(0.0, 1.0, 0.0);
        float3 dnx = ddx(N_g);
        float3 dny = ddy(N_g);
        PbrShadeResult r = eval_pbr_ext_opaque_core(
            draw_push.draw_mesh_id, inp.clip_pos, inp.world_pos, dpx, dpy,
            wn, dnx, dny, inp.uv, duvx_raw, duvy_raw, inp.uv2, duv2x, duv2y,
            inp.vcolor, inp.inst_color, inp.mat_info, inp.curr_clip, inp.prev_clip,
            inp.foot_h, false);
        return shade_result_to_ps(r);
    }

    float2 mv = compute_uv_motion(inp.curr_clip, inp.prev_clip);
    float uv_scale = (dm.uv_scale > 0.001) ? dm.uv_scale : 1.0;
    float2 uv_tiled = inp.uv * uv_scale;
    float2 duvx = duvx_raw * uv_scale;
    float2 duvy = duvy_raw * uv_scale;
    bool is_studio = (scene.feature_flags & 64u) != 0u;

    float n_l2 = dot(inp.world_n, inp.world_n);
    float3 N_geom = (n_l2 > 1e-8) ? (inp.world_n * rsqrt(n_l2)) : float3(0.0, 1.0, 0.0);
    float3 v_raw = scene.cam_pos.xyz - inp.world_pos;
    float v_l2 = dot(v_raw, v_raw);
    float cam_dist = sqrt(max(v_l2, 1e-6));
    float3 V = v_raw / cam_dist;
    float3 L = normalize(scene.sun_dir_intensity.xyz);
    float shadow = is_studio ? 1.0 : sample_shadow_pcf3x3(inp.world_pos, N_geom, L, inp.clip_pos.xy);
    float3 sun_col = (is_studio ? float3(1.05, 1.02, 0.98) : float3(1.15, 0.98, 0.82)) * scene.sun_dir_intensity.w;

    // --- Path B: Reflective Animated Water / Glowing Molten Lava ---
    if (is_water) {
        float depth = saturate(inp.vcolor.r);
        if (dm.emissive_rgb.w > 0.5) {
            float2 flow = float2(scene.time_sec * 0.14, -scene.time_sec * 0.09);
            float2 uv0 = inp.world_pos.xz * 0.14 + flow;
            float2 warp = float2(lava_fbm(uv0 + float2(1.7, 9.2)), lava_fbm(uv0 + float2(8.3, 2.8)));
            float plate_f = lava_fbm(uv0 * 1.45 + warp * 1.55);
            float fine_f  = lava_fbm(uv0 * 3.80 - warp * 1.25 + flow * 0.6);
            float c_major = 1.0 - smoothstep(0.0, 0.095, abs(plate_f - 0.51));
            float c_minor = (1.0 - smoothstep(0.0, 0.055, abs(fine_f - 0.50))) * 0.72;
            float hot_core = (1.0 - smoothstep(0.0, 0.032, abs(plate_f - 0.51))) * smoothstep(0.25, 0.95, depth);
            float molten = saturate(c_major * 0.92 + c_minor + hot_core * 0.45) * (0.28 + 0.72 * smoothstep(0.02, 0.42, depth));
            float3 crust_n = normalize(float3((fine_f - 0.5) * 0.55, 1.0, (plate_f - 0.5) * 0.55));
            float3 crust_col = float3(0.024, 0.018, 0.018) + float3(0.065, 0.020, 0.008) * pow(max(dot(crust_n, L), 0.0), 2.5);
            float3 deep_red = float3(0.68, 0.045, 0.006);
            float3 molten_org = float3(1.0, 0.24, 0.015);
            float3 hot_gold = float3(1.0, 0.78, 0.18);
            float3 magma_col = lerp(lerp(deep_red, molten_org, smoothstep(0.18, 0.62, molten)), hot_gold, smoothstep(0.74, 0.98, molten));
            float3 lit_l = lerp(crust_col * (0.55 + 0.45 * shadow), magma_col * dm.emissive_rgb.w * 1.15, smoothstep(0.08, 0.82, molten));
            float fog_l = 1.0 - exp(-cam_dist * scene.fog_color_density.w);
            float3 out_l = lerp(lit_l, scene.fog_color_density.xyz, clamp(fog_l, 0.0, 0.85));
            return make_scene_out(clamp(out_l, float3(0.0, 0.0, 0.0), float3(64.0, 64.0, 64.0)), mv, 0.65, crust_n, 0.72, 0.05);
        }
        if (depth < 0.19) discard;
        float3 N = water_wave_normal(inp.world_pos.xz, scene.time_sec);
        float wet_w = saturate(scene.csm_splits.w);
        if (wet_w > 0.50 && cam_dist < 240.0) {
            float2 wr = eval_rain_ripple_grad(inp.world_pos.xz * 1.15, scene.time_sec) * smoothstep(0.50, 0.90, wet_w);
            N = normalize(float3(N.x + wr.x, N.y, N.z + wr.y));
        }
        float cloud_sh_w = eval_land_cloud_shadow(inp.world_pos, L);
        float sun_vis_w = shadow * cloud_sh_w;
        float ndv = clamp(dot(N, V), 0.001, 1.0);
        float3 R = reflect(-V, N);
        float3 env_refl = env_pmrem.SampleLevel(pbr_clamp_sampler, float3(R.x, max(R.y, 0.06), R.z), 0.45).rgb;
        float depth_eff = max(depth - 0.19, 0.0);
        float depth_m = depth_eff * 15.0;
        float3 beer_trans = exp(-float3(0.42, 0.20, 0.16) * depth_m);
        float3 deep_col = (dm.base_color.w > 0.5)
            ? lerp(float3(0.008, 0.036, 0.044), dm.base_color.xyz * 0.34, 0.45)
            : float3(0.008, 0.038, 0.050);
        float3 bed_tint = (dot(scene.atmo_ground_tint.xyz, float3(1.0, 1.0, 1.0)) > 0.02)
            ? scene.atmo_ground_tint.xyz * float3(0.36, 0.42, 0.34) : float3(0.09, 0.12, 0.09);
        float2 cw_warp = float2(vnoise2(inp.world_pos.xz * 0.12 + float2(scene.time_sec * 0.18, 0.0)),
                                vnoise2(inp.world_pos.xz * 0.12 + float2(5.7, -scene.time_sec * 0.15)));
        float c_n1 = 1.0 - abs(vnoise2(inp.world_pos.xz * 0.28 + cw_warp * 1.45 + float2(scene.time_sec * 0.25, -scene.time_sec * 0.18)) * 2.0 - 1.0);
        float c_n2 = 1.0 - abs(vnoise2(inp.world_pos.xz * 0.52 - cw_warp * 1.20 + float2(-scene.time_sec * 0.21, scene.time_sec * 0.24)) * 2.0 - 1.0);
        float caust = pow(saturate(c_n1 * c_n2), 2.8) * smoothstep(0.45, 0.04, depth_eff) * smoothstep(0.01, 0.08, depth_eff) * sun_vis_w;
        float3 shallow_bed = (bed_tint + sun_col * caust * 0.14) * (0.34 + 0.66 * sun_vis_w);
        float sss_w = pow(saturate(dot(V, -L + N * 0.45)), 3.2) * saturate(0.4 + 0.6 * depth_eff) * sun_vis_w;
        float3 water_body = lerp(deep_col * (0.32 + 0.68 * sun_vis_w), shallow_bed, beer_trans)
                          + float3(0.018, 0.092, 0.084) * sss_w * 0.55;
        float fresnel = clamp(0.02 + 0.56 * pow(1.0 - ndv, 4.8), 0.02, 0.58) * smoothstep(0.0, 0.10, depth_eff);
        float3 sun_spec = brdf_ggx(N, V, L, float3(0.03, 0.03, 0.03), 0.0, 0.075) * sun_col * sun_vis_w * 2.15;
        float fn1 = vnoise2(inp.world_pos.xz * 0.48 + float2(scene.time_sec * 0.28, -scene.time_sec * 0.22));
        float fn2 = vnoise2(inp.world_pos.xz * 1.35 - float2(scene.time_sec * 0.36, scene.time_sec * 0.26));
        float foam = smoothstep(0.065, 0.005, depth_eff) * smoothstep(0.58, 0.88, fn1 * 0.6 + fn2 * 0.4) * 0.28;
        float3 lit_w = lerp(water_body, env_refl * 0.48, fresnel) + sun_spec;
        lit_w = lerp(lit_w, float3(0.68, 0.74, 0.76) * (0.48 + 0.52 * sun_vis_w), foam);
        float3 out_w = apply_land_aerial_perspective(lit_w, V, L, cam_dist);
        return make_water_scene_out(clamp(out_w, float3(0.0, 0.0, 0.0), float3(64.0, 64.0, 64.0)), mv, 0.32, N, 0.08, depth_eff);
    }

    // --- Path D: High Orbit Planet Globes & Curved Low Orbit Horizons (Bindless SM 6.6 + Legacy Array) ---
    bool use_bindless_o = (pf & 16384u) != 0u;
    bool normal_bc5_o   = (pf & 32768u) != 0u;
    uint a_sl = use_bindless_o ? dm.pbr_albedo_slot : min(dm.pbr_albedo_slot, 79u);
    uint n_sl = use_bindless_o ? dm.pbr_normal_slot : min(dm.pbr_normal_slot, 79u);
    uint c_sl = use_bindless_o ? dm.pbr_orm_slot    : min(dm.pbr_orm_slot,    79u);
    float4 alb_s = use_bindless_o
        ? ((a_sl > 0u) ? bindless_textures[NonUniformResourceIndex(a_sl)].SampleGrad(pbr_sampler, uv_tiled, duvx, duvy) : float4(0.35, 0.42, 0.55, 1.0))
        : pbr_albedo_array.SampleGrad(pbr_sampler, float3(uv_tiled, float(a_sl)), duvx, duvy);
    float4 srf_s = use_bindless_o
        ? ((n_sl > 0u) ? bindless_textures[NonUniformResourceIndex(n_sl)].SampleGrad(pbr_sampler, uv_tiled, duvx, duvy) : float4(0.5, 0.5, 1.0, 0.0))
        : pbr_normal_array.SampleGrad(pbr_sampler, float3(uv_tiled, float(n_sl)), duvx, duvy);
    bool is_low_hor = dm.base_color.w >= 1.5;
    bool is_gal_sky = (scene.feature_flags & 1024u) != 0u;
    bool is_asteroid = (is_gal_sky && dm.base_color.w > 0.05 && dm.base_color.w < 0.50);

    float3 L_p = L;
    if (is_gal_sky && !is_low_hor && scene.atmo_rayleigh.w > 10.0) {
        float3 to_core = scene.atmo_rayleigh.xyz - inp.world_pos;
        float dist_xz = length(to_core.xz);
        float r_norm = dist_xz / max(scene.atmo_rayleigh.w, 60.0);
        float w_rad = 0.68 * saturate((r_norm - 0.08) / 0.24);
        float3 core_dir = (dist_xz > 1.0)
            ? normalize(float3(to_core.x / dist_xz, 0.58, to_core.z / dist_xz))
            : float3(-0.76, 0.58, 0.30);
        float3 base_key = normalize(float3(-0.76, 0.58, 0.30));
        L_p = normalize(lerp(base_key, core_dir, w_rad));
    }

    float3 N_o = N_geom;
    float ocean_from_rgb = smoothstep(0.06, 0.24, alb_s.b - max(alb_s.r, alb_s.g * 0.92));
    float ocean_m = is_asteroid ? 0.0 : ((n_sl > 0u && !normal_bc5_o) ? max(smoothstep(0.45, 0.92, srf_s.a), ocean_from_rgb * 0.8) : ocean_from_rgb);
    float micro_h3 = 0.5;
    if (n_sl > 0u) {
        float2 nxy = srf_s.xy * 2.0 - 1.0;
        float nz = normal_bc5_o ? sqrt(max(1.0 - dot(nxy, nxy), 0.01)) : max(srf_s.z * 2.0 - 1.0, 0.14);
        N_o = perturb_normal_cotangent(N_geom, dpx, dpy, duvx, duvy, float3(nxy, nz));
    } else if (is_gal_sky && !is_low_hor) {
        float3 pn = N_geom * (is_asteroid ? 14.0 : 9.5);
        float n3a = vnoise3(pn);
        float n3b = vnoise3(pn * 2.35 + float3(4.3, -2.7, 3.1));
        micro_h3 = n3a * 0.62 + n3b * 0.38;
        float h_tot = dot(alb_s.rgb, float3(0.30, 0.59, 0.11)) * 0.72 + micro_h3 * 0.28;
        float dhx = ddx(h_tot);
        float dhy = ddy(h_tot);
        float3 r1 = cross(dpy, N_geom);
        float3 r2 = cross(N_geom, dpx);
        float det = dot(dpx, r1);
        if (abs(det) > 1e-6) {
            float3 surf_grad = sign(det) * (dhx * r1 + dhy * r2) / max(abs(det), 1e-5);
            float bump_k = is_asteroid ? 0.62 : (1.0 - ocean_m) * 0.24;
            N_o = normalize(N_geom - surf_grad * bump_k);
        }
    }
    float ndl_g = dot(N_geom, L_p);
    float ndv = clamp(dot(N_geom, V), 0.001, 1.0);
    if (is_low_hor) {
        float cov = scene.atmo_mie_clouds.z;
        float spd = (scene.atmo_mie_clouds.w > 0.001) ? scene.atmo_mie_clouds.w : 1.0;
        float det_n = fbm2_cloud(inp.world_pos.xz * 0.045);
        float3 base_c = alb_s.rgb * inp.inst_color * (0.82 + det_n * 0.36);
        float2 sh_pos = inp.world_pos.xz + L.xz * (26.0 / max(L.y, 0.25));
        float cld_sh = clamp(cloud_density_at(sh_pos, 0.45, cov, scene.time_sec, spd) * 0.55, 0.0, 0.72);
        float ocean_m_h = smoothstep(0.55, 0.92, srf_s.a);
        float rough_o = lerp(0.84, 0.18, ocean_m_h);
        float3 env_d = env_pmrem.SampleLevel(pbr_clamp_sampler, N_o, 4.0).rgb;
        float3 direct_o = brdf_ggx(N_o, V, L, base_c, 0.02, rough_o) * sun_col * (1.0 - cld_sh);
        float3 surf_c = base_c * env_d * 0.52 + direct_o;

        float alt_km = max(scene.atmo_rayleigh.w, 18.0);
        float mie_d = (scene.atmo_mie_clouds.x > 0.01) ? scene.atmo_mie_clouds.x : 1.15;
        float mie_g = (scene.atmo_mie_clouds.y > 0.01) ? scene.atmo_mie_clouds.y : 0.78;
        float3 gnd_a = (dot(scene.atmo_ground_tint.xyz, float3(1.0, 1.0, 1.0)) > 0.01)
            ? scene.atmo_ground_tint.xyz : float3(0.22, 0.22, 0.20);
        float3 vdir = -V;
        float3 eval_dir = normalize(float3(vdir.x, max(vdir.y, -0.082), vdir.z));
        float limb_glow = exp(-pow((vdir.y + 0.085) * 9.5, 2.0));
        float3 limb_col = float3(0.36, 0.72, 1.0) * (0.45 + 0.35 * max(dot(vdir, L), 0.0)) * scene.sun_dir_intensity.w * 0.35;
        float3 sky_h = eval_bruneton_sky(eval_dir, L, scene.atmo_rayleigh.xyz, alt_km, mie_d, mie_g, gnd_a, scene.sun_dir_intensity.w) + limb_col * limb_glow;
        float ring_t = saturate(inp.uv2.x);
        float haze = saturate(1.0 - exp(-cam_dist * 0.0014) + smoothstep(0.62, 0.99, ring_t) * 0.98);
        surf_c = lerp(surf_c, sky_h, haze);
        if (cov > 0.02) {
            float c_bot = (scene.atmo_ground_tint.w < -4.0) ? (scene.atmo_ground_tint.w - 6.0) : -24.0;
            float c_top = c_bot + 12.0;
            float3 cld_amb = lerp(sky_h * 0.36, float3(0.28, 0.44, 0.68), 0.45);
            float4 cld = march_cloud_slab(scene.cam_pos.xyz, vdir, c_bot, c_top, cam_dist, L, cov, scene.time_sec, spd, cld_amb, sun_col, inp.clip_pos.xy);
            float c_fade = 1.0 - smoothstep(0.56, 0.94, ring_t);
            surf_c = lerp(surf_c, surf_c * cld.a + cld.rgb, c_fade);
        }
        return make_scene_out(clamp(surf_c, float3(0.0, 0.0, 0.0), float3(64.0, 64.0, 64.0)), mv, 0.0, N_o, 0.85, 0.02);
    }

    if (is_asteroid) {
        float term_a = smoothstep(-0.10, 0.24, ndl_g);
        float rock_ao = 0.64 + 0.36 * micro_h3;
        float3 rock_alb = alb_s.rgb * inp.inst_color * float3(0.56, 0.54, 0.58) * rock_ao;
        float3 day_rock = brdf_ggx(N_o, V, L_p, rock_alb, 0.08, 0.90) * sun_col * 0.95 * (0.015 + 0.985 * term_a);
        float3 amb_rock = rock_alb * float3(0.006, 0.009, 0.018);
        float3 rim_rock = float3(0.16, 0.26, 0.42) * pow(1.0 - ndv, 3.8) * smoothstep(-0.20, 0.42, ndl_g) * 0.34;
        float3 r_col = day_rock + amb_rock + rim_rock;
        return make_scene_out(clamp(r_col, float3(0.0, 0.0, 0.0), float3(64.0, 64.0, 64.0)), mv, 0.0, N_o, 0.90, 0.08);
    }

    float2 cld_uv = float2(uv_tiled.x + scene.time_sec * 0.0022, uv_tiled.y);
    float2 cld_sh_uv = cld_uv - float2(0.0045, -0.0025);
    float4 cld_s = float4(0.0, 0.0, 0.0, 0.0);
    float cld_sh_a = 0.0;
    if (c_sl > 0u) {
        cld_s = use_bindless_o
            ? bindless_textures[NonUniformResourceIndex(c_sl)].SampleGrad(pbr_sampler, cld_uv, duvx, duvy)
            : pbr_aux_array.SampleGrad(pbr_sampler, float3(cld_uv, float(c_sl)), duvx, duvy);
        cld_sh_a = use_bindless_o
            ? bindless_textures[NonUniformResourceIndex(c_sl)].SampleGrad(pbr_sampler, cld_sh_uv, duvx, duvy).a
            : pbr_aux_array.SampleGrad(pbr_sampler, float3(cld_sh_uv, float(c_sl)), duvx, duvy).a;
    } else if (use_bindless_o) {
        float cw1 = fbm2_cloud(cld_uv * float2(10.0, 5.0));
        float cw2 = fbm2_cloud(cld_uv * float2(22.0, 11.0) + float2(cw1 * 0.75, -cw1 * 0.45));
        float ca = smoothstep(0.52, 0.82, cw1 * 0.62 + cw2 * 0.38) * 0.42;
        float cws1 = fbm2_cloud(cld_sh_uv * float2(10.0, 5.0));
        float cws2 = fbm2_cloud(cld_sh_uv * float2(22.0, 11.0) + float2(cws1 * 0.75, -cws1 * 0.45));
        cld_s = float4(0.95, 0.97, 1.0, ca);
        cld_sh_a = smoothstep(0.52, 0.82, cws1 * 0.62 + cws2 * 0.38) * 0.42;
    }
    float term = smoothstep(-0.14, 0.22, ndl_g);
    float sunset_band = exp(-pow((ndl_g + 0.01) * 5.6, 2.0));
    float rough_g = lerp(0.86, 0.14, ocean_m);
    float night_floor = is_gal_sky ? 0.015 : 0.16;
    float3 day_surf = brdf_ggx(N_o, V, L_p, alb_s.rgb * inp.inst_color, 0.02, rough_g) * sun_col * (is_gal_sky ? 1.24 : 1.0) * (1.0 - cld_sh_a * 0.64) * (night_floor + (1.0 - night_floor) * term);
    float3 amb_surf = alb_s.rgb * inp.inst_color * (is_gal_sky ? float3(0.006, 0.011, 0.024) : float3(0.012, 0.018, 0.032)) * (0.35 + 0.65 * term);
    float3 sunset_scatter = alb_s.rgb * float3(0.95, 0.42, 0.14) * sunset_band * (is_gal_sky ? 0.16 : 0.08);
    float3 p_col = day_surf + amb_surf + sunset_scatter;

    float em_pow = max(dm.emissive_rgb.w, 0.35);
    float night_m = smoothstep(0.10, -0.24, ndl_g);
    bool is_lava_world = (dm.emissive_rgb.x > 0.8 && dm.emissive_rgb.y < 0.40) || (alb_s.r > alb_s.b * 2.1 && alb_s.r > 0.35 && alb_s.g < 0.28);
    if (is_lava_world) {
        float lava_mask = smoothstep(0.14, 0.48, alb_s.r - alb_s.b * 0.55);
        float3 l_tint = (dm.emissive_rgb.w > 0.05) ? dm.emissive_rgb.xyz : float3(1.0, 0.34, 0.06);
        p_col += l_tint * (em_pow * 1.30) * (0.38 + 0.62 * night_m) * lava_mask;
    } else if (night_m > 0.01) {
        float alb_lum = dot(alb_s.rgb, float3(0.30, 0.59, 0.11));
        float city_hubs = smoothstep(0.22, 0.58, alb_lum) * (1.0 - ocean_m);
        float grid_a = vnoise2(uv_tiled * float2(260.0, 130.0));
        float grid_b = vnoise2(uv_tiled * float2(740.0, 370.0));
        float sparkle = pow(smoothstep(0.48, 0.86, grid_a * 0.45 + grid_b * 0.55), 1.90);
        float arteries = smoothstep(0.32, 0.68, city_hubs) * (0.16 + 0.84 * sparkle);
        float3 city_col = (dm.emissive_rgb.w > 0.05) ? dm.emissive_rgb.xyz : float3(1.0, 0.78, 0.44);
        p_col += city_col * (em_pow * 1.15) * night_m * arteries * (1.0 - cld_s.a * 0.55);
    }
    float3 cld_tint = lerp(float3(1.0, 1.0, 1.0), float3(1.15, 0.66, 0.36), sunset_band * 0.68);
    float3 cld_lit = cld_s.rgb * cld_tint * (sun_col * 0.44 * max(ndl_g, 0.0) * (0.04 + 0.96 * term) + float3(0.008, 0.012, 0.024));
    p_col = lerp(p_col, cld_lit, clamp(cld_s.a * 0.88, 0.0, 0.92));
    float3 auto_limb = lerp(float3(0.30, 0.66, 1.0), normalize(alb_s.rgb + float3(0.18, 0.28, 0.45)), 0.35);
    float3 limb_hue = (dm.base_color.w > 0.5 && dot(dm.base_color.xyz, float3(1,1,1)) < 2.85) ? dm.base_color.xyz : auto_limb;
    float fres_limb = pow(1.0 - ndv, 3.6);
    float term_band = exp(-ndl_g * ndl_g * 16.0) * fres_limb;
    float day_limb = fres_limb * smoothstep(-0.18, 0.36, ndl_g);
    p_col += limb_hue * day_limb * (0.88 + 0.40 * scene.sun_dir_intensity.w * 0.42);
    p_col += float3(1.0, 0.46, 0.16) * term_band * 0.76;
    return make_scene_out(clamp(p_col, float3(0.0, 0.0, 0.0), float3(64.0, 64.0, 64.0)), mv, 0.0, N_o, rough_g, 0.02);
}
