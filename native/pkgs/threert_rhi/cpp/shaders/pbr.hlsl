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
StructuredBuffer<uint2> scar_cluster_grid     : register(t25);
StructuredBuffer<uint>  scar_cluster_indices  : register(t26);
Texture2D<float4>      water_refract_hdr_tex  : register(t27);
Texture2D<float>       water_refract_depth_tex: register(t28);
Texture2DArray<float4> terrain_vt_albedo_h    : register(t29);
Texture2DArray<float4> terrain_vt_nrm_rgh     : register(t30);
Texture2DArray<float4> terrain_vt_geom        : register(t31);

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
    uint raw_push = draw_push.draw_mesh_id;
    uint mid = raw_push & 0xFFFFu;
    bool is_gpu_flora = (raw_push & 0x80000000u) != 0u;
    DrawMeta dm = draw_metas[mid];
    bool use_gpu_cull = (scene.feature_flags & 4u) != 0u;
    uint slot_idx = dm.mesh_offset + iid;
    uint idx = is_gpu_flora ? (((raw_push >> 16u) & 0x7Fu) * 4096u + iid) : (use_gpu_cull ? visible_indices[slot_idx] : slot_idx);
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
        draw_push.draw_mesh_id & 0xFFFFu, inp.clip_pos, inp.world_pos, dpx, dpy,
        inp.world_n, dnx, dny, inp.uv, duvx, duvy,
        inp.color, inp.mat_info, inp.tex_flags, inp.curr_clip, inp.prev_clip, inp.foot_h);
    return shade_result_to_ps(r);
}

// --- Extended High-Res Mipmapped PBR Vertex & Fragment Shaders ---

PbrExtOut vs_pbr_ext(PbrVertIn v, uint iid : SV_InstanceID) {
    uint raw_push = draw_push.draw_mesh_id;
    uint mid = raw_push & 0xFFFFu;
    bool is_gpu_flora = (raw_push & 0x80000000u) != 0u;
    DrawMeta dm = draw_metas[mid];
    bool use_gpu_cull = (scene.feature_flags & 4u) != 0u;
    uint slot_idx = dm.mesh_offset + iid;
    uint idx = is_gpu_flora ? (((raw_push >> 16u) & 0x7Fu) * 4096u + iid) : (use_gpu_cull ? visible_indices[slot_idx] : slot_idx);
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

float3 water_qnoise_grad(float2 p) {
    float2 i = floor(p);
    float2 f = frac(p);
    float2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float2 du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    float a = hash21(i);
    float b = hash21(i + float2(1.0, 0.0));
    float c = hash21(i + float2(0.0, 1.0));
    float d = hash21(i + float2(1.0, 1.0));
    float k0 = a;
    float k1 = b - a;
    float k2 = c - a;
    float k3 = a - b - c + d;
    float val = k0 + k1 * u.x + k2 * u.y + k3 * u.x * u.y;
    float2 grad = du * float2(k1 + k3 * u.y, k2 + k3 * u.x);
    return float3(val, grad);
}

float3 water_wave_normal(float2 xz, float t) {
    // 3 non-orthogonal rotated C2-quintic noise octaves (zero axis-aligned grid artifacts!)
    const float2x2 R0 = float2x2( 0.8829, -0.4695,  0.4695,  0.8829);
    const float2x2 R1 = float2x2(-0.2250, -0.9744,  0.9744, -0.2250);
    const float2x2 R2 = float2x2(-0.9563,  0.2924, -0.2924, -0.9563);
    float2 q0 = mul(R0, xz * 0.052) + float2(t * 0.16, -t * 0.11);
    float2 q1 = mul(R1, xz * 0.135) + float2(-t * 0.24, t * 0.19);
    float2 q2 = mul(R2, xz * 0.340) + float2(t * 0.38,  t * 0.29);
    float3 n0 = water_qnoise_grad(q0);
    float3 n1 = water_qnoise_grad(q1);
    float3 n2 = water_qnoise_grad(q2);
    float2 g0 = mul(transpose(R0), n0.yz) * (0.052 * 1.45);
    float2 g1 = mul(transpose(R1), n1.yz) * (0.135 * 0.72);
    float2 g2 = mul(transpose(R2), n2.yz) * (0.340 * 0.34);
    float h_warp = n0.x * 1.85 + n1.x * 0.95;
    // Directional wind-driven capillary swells
    float p0 = dot(xz, float2( 0.17,  0.12)) + t * 1.35 + h_warp;
    float p1 = dot(xz, float2(-0.14,  0.23)) - t * 1.12 + h_warp * 0.75;
    float p2 = dot(xz, float2( 0.44, -0.31)) + t * 2.10 - h_warp * 0.55;
    float2 swell = float2(0.17, 0.12) * (cos(p0) * 0.36)
                 + float2(-0.14, 0.23) * (cos(p1) * 0.28)
                 + float2(0.44, -0.31) * (cos(p2) * 0.14);
    float2 grad = g0 + g1 + g2 + swell;
    return normalize(float3(-grad.x, 1.0, -grad.y));
}

ScenePsOut shade_pbr_ext(PbrExtOut inp, bool is_front, bool foliage_only);

ScenePsOut fs_pbr_ext(PbrExtOut inp, bool is_front : SV_IsFrontFace) {
    return shade_pbr_ext(inp, is_front, false);
}

ScenePsOut fs_pbr_foliage(PbrExtOut inp, bool is_front : SV_IsFrontFace) {
    return shade_pbr_ext(inp, is_front, true);
}

ScenePsOut shade_pbr_ext(PbrExtOut inp, bool is_front, bool foliage_only) {
    uint mid_ext = draw_push.draw_mesh_id & 0xFFFFu;
    DrawMeta dm = draw_metas[mid_ext];
    float3 dpx = ddx(inp.world_pos);
    float3 dpy = ddy(inp.world_pos);
    float2 duvx_raw = ddx(inp.uv);
    float2 duvy_raw = ddy(inp.uv);
    float2 duv2x = ddx(inp.uv2);
    float2 duv2y = ddy(inp.uv2);

    uint pf = dm.pbr_flags;
    bool is_water   = (pf & 256u)  != 0u;
    bool is_foliage = foliage_only || (pf & 512u) != 0u;
    bool is_orbital = (pf & 1024u) != 0u;

    // Shared Terrain Splat (Path A) and PBR Units/Architecture/Foliage/Lightmaps (Path C)
    if (foliage_only || (!is_water && !is_orbital)) {
        float3 wn = inp.world_n;
        if (is_foliage && !is_front) wn = -wn;
        float n_l2 = dot(wn, wn);
        float3 N_g = (n_l2 > 1e-8) ? (wn * rsqrt(n_l2)) : float3(0.0, 1.0, 0.0);
        float3 dnx = ddx(N_g);
        float3 dny = ddy(N_g);
        // All derivatives above the cutout: surviving lanes only use explicit gradients/LOD.
        float4 leaf = 0.0;
        if (foliage_only) {
            bool bindless = (pf & 16384u) != 0u;
            uint slot = bindless ? dm.pbr_albedo_slot : min(dm.pbr_albedo_slot, 79u);
            float scale = (dm.uv_scale > 0.001) ? dm.uv_scale : 1.0;
            leaf = sample_ext_albedo(bindless, slot, inp.uv * scale, duvx_raw * scale, duvy_raw * scale);
            [branch] if ((pf & 8192u) == 0u && slot > 0u && leaf.a < 0.34) {
                discard;
                return (ScenePsOut)0;
            }
        }
        PbrShadeResult r = eval_pbr_ext_opaque_core(
            mid_ext, inp.clip_pos, inp.world_pos, dpx, dpy,
            wn, dnx, dny, inp.uv, duvx_raw, duvy_raw, inp.uv2, duv2x, duv2y,
            inp.vcolor, inp.inst_color, inp.mat_info, inp.curr_clip, inp.prev_clip,
            inp.foot_h, false, false, foliage_only, leaf);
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

    // --- Path B: Phase 23 True Refractive Water / Glowing Molten Lava with Optical Depth & Contact Foam ---
    if (is_water) {
        float depth = saturate(inp.vcolor.r);
        bool use_refract = (scene.phase23_water.x > 0.5) && (scene.phase23_water.y > 0.0);
        float2 screen_uv = saturate(inp.clip_pos.xy * scene.phase23_water.yz);

        // Reconstruct true vertical water/lava column depth from opaque pre-water depth snapshot
        float h_depth = max(depth - 0.04, 0.0) * 14.0;
        float d_scene = 1.0;
        if (use_refract) {
            d_scene = water_refract_depth_tex.SampleLevel(pbr_clamp_sampler, screen_uv, 0.0);
            if (d_scene < 0.99985) {
                float2 ndc_s = float2(screen_uv.x * 2.0 - 1.0, 1.0 - screen_uv.y * 2.0);
                float4 bed_h = mul_col(scene.inv_view_proj, float4(ndc_s, d_scene, 1.0));
                float bed_y = bed_h.y / max(abs(bed_h.w), 1e-5);
                h_depth = max(inp.world_pos.y - bed_y, 0.0);
            }
        }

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
            // Incandescent shoreline slag collar where molten lava contacts rocks/terrain
            float shore_slag = use_refract ? (smoothstep(5.5, 0.25, h_depth) * smoothstep(0.0, 0.45, h_depth) * (0.55 + 0.45 * fine_f)) : 0.0;
            molten = saturate(molten + shore_slag * 0.58);
            float3 crust_n = normalize(float3((fine_f - 0.5) * 0.55, 1.0, (plate_f - 0.5) * 0.55));
            float3 crust_col = float3(0.024, 0.018, 0.018) + float3(0.065, 0.020, 0.008) * pow(max(dot(crust_n, L), 0.0), 2.5);
            float3 deep_red = float3(0.68, 0.045, 0.006);
            float3 molten_org = float3(1.0, 0.24, 0.015);
            float3 hot_gold = float3(1.0, 0.78, 0.18);
            float3 magma_col = lerp(lerp(deep_red, molten_org, smoothstep(0.18, 0.62, molten)), hot_gold, smoothstep(0.74, 0.98, molten));
            float3 lit_l = lerp(crust_col * (0.55 + 0.45 * shadow), magma_col * dm.emissive_rgb.w * 1.15, smoothstep(0.08, 0.82, molten));
            float fog_l = 1.0 - exp(-cam_dist * scene.fog_color_density.w);
            float3 out_l = lerp(lit_l, scene.fog_color_density.xyz, clamp(fog_l, 0.0, 0.85));
            if (use_refract && h_depth < 1.6) {
                float3 bank_hdr = water_refract_hdr_tex.SampleLevel(pbr_clamp_sampler, screen_uv, 0.0).rgb;
                float lava_edge = smoothstep(0.0, 1.25, h_depth);
                out_l = lerp(bank_hdr + float3(0.65, 0.15, 0.02) * (1.0 - lava_edge) * 0.42, out_l, lava_edge);
            }
            return make_scene_out(clamp(out_l, float3(0.0, 0.0, 0.0), float3(64.0, 64.0, 64.0)), mv, 0.65, crust_n, 0.72, 0.05);
        }

        if (!use_refract) {
            if (depth < 0.05) discard;
        } else {
            if (depth < 0.004 && h_depth < 0.012) discard;
        }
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
        float depth_eff = use_refract ? saturate(h_depth * (1.0 / 24.0)) : max(depth - 0.05, 0.0);
        float depth_m = use_refract ? (h_depth * 0.22) : (depth_eff * 5.0);
        float3 beer_trans = exp(-float3(0.42, 0.19, 0.14) * depth_m);
        float3 deep_col = (dm.base_color.w > 0.5)
            ? lerp(float3(0.008, 0.036, 0.044), dm.base_color.xyz * 0.34, 0.45)
            : float3(0.008, 0.038, 0.050);

        // Dual-layer animated underwater sun caustics
        float2 cw_warp = float2(vnoise2(inp.world_pos.xz * 0.12 + float2(scene.time_sec * 0.18, 0.0)),
                                vnoise2(inp.world_pos.xz * 0.12 + float2(5.7, -scene.time_sec * 0.15)));
        float c_n1 = 1.0 - abs(vnoise2(inp.world_pos.xz * 0.28 + cw_warp * 1.45 + float2(scene.time_sec * 0.25, -scene.time_sec * 0.18)) * 2.0 - 1.0);
        float c_n2 = 1.0 - abs(vnoise2(inp.world_pos.xz * 0.52 - cw_warp * 1.20 + float2(-scene.time_sec * 0.21, scene.time_sec * 0.24)) * 2.0 - 1.0);
        float caust = pow(saturate(c_n1 * c_n2), 2.4) * smoothstep(4.5, 0.15, depth_m) * smoothstep(0.02, 0.20, depth_m) * sun_vis_w;

        float3 shallow_bed;
        float3 raw_underwater = float3(0.0, 0.0, 0.0);
        if (use_refract) {
            float refr_amp = (0.018 * saturate(depth_m * 0.45)) / max(cam_dist * 0.009, 0.40);
            float2 refr_uv = clamp(screen_uv + N.xz * refr_amp, float2(0.002, 0.002), float2(0.998, 0.998));
            float d_refr = water_refract_depth_tex.SampleLevel(pbr_clamp_sampler, refr_uv, 0.0);
            // Foreground depth guard: never refract above-water bridge piers, boulders, or wading legs into water!
            if (d_refr <= inp.clip_pos.z + 1e-6) {
                refr_uv = screen_uv;
            }
            raw_underwater = water_refract_hdr_tex.SampleLevel(pbr_clamp_sampler, refr_uv, 0.0).rgb;
            shallow_bed = raw_underwater + sun_col * (caust * 0.36);
        } else {
            float3 bed_tint = (dot(scene.atmo_ground_tint.xyz, float3(1.0, 1.0, 1.0)) > 0.02)
                ? scene.atmo_ground_tint.xyz * float3(0.36, 0.42, 0.34) : float3(0.09, 0.12, 0.09);
            shallow_bed = (bed_tint + sun_col * caust * 0.14) * (0.34 + 0.66 * sun_vis_w);
        }

        float sss_w = pow(saturate(dot(V, -L + N * 0.45)), 3.2) * saturate(0.35 + 0.65 * depth_eff) * sun_vis_w;
        float3 water_body = lerp(deep_col * (0.32 + 0.68 * sun_vis_w), shallow_bed, beer_trans)
                          + float3(0.018, 0.092, 0.084) * sss_w * 0.55;
        float fresnel = clamp(0.02 + 0.58 * pow(1.0 - ndv, 4.8), 0.02, 0.62) * smoothstep(0.0, 1.4, h_depth);
        float3 sun_spec = brdf_ggx(N, V, L, float3(0.03, 0.03, 0.03), 0.0, 0.072) * sun_col * sun_vis_w * 2.25;
        float fn1 = vnoise2(inp.world_pos.xz * 0.42 + float2(scene.time_sec * 0.28, -scene.time_sec * 0.22));
        float fn2 = vnoise2(inp.world_pos.xz * 1.18 - float2(scene.time_sec * 0.36, scene.time_sec * 0.26));
        float foam_zone = use_refract ? smoothstep(4.6, 0.20, h_depth) : smoothstep(0.065, 0.005, depth_eff);
        float foam = foam_zone * smoothstep(0.42, 0.84, fn1 * 0.55 + fn2 * 0.45) * (use_refract ? 0.48 : 0.28);
        float3 lit_w = lerp(water_body, env_refl * 0.52, fresnel) + sun_spec;
        lit_w = lerp(lit_w, float3(0.76, 0.82, 0.84) * (0.48 + 0.52 * sun_vis_w), foam);
        float3 out_w = apply_land_aerial_perspective(lit_w, V, L, cam_dist);
        if (use_refract) {
            // Ultra-smooth shoreline feathering so water melts seamlessly into wet riverbank soil
            float shore_fade = smoothstep(0.0, 1.75, h_depth);
            out_w = lerp(raw_underwater, out_w, shore_fade);
        }
        return make_water_scene_out(clamp(out_w, float3(0.0, 0.0, 0.0), float3(64.0, 64.0, 64.0)), mv, 0.32, N, 0.08, max(depth_eff, 0.01));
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

    // Phase 24: Dual-Layer View-Parallax Orbital Clouds + Light-Projected Shadows + True Ocean Sun-Glint + Sunset Terminator
    float3 t_up = (abs(N_o.y) < 0.94) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 T_o = normalize(cross(t_up, N_o));
    float3 B_o = cross(N_o, T_o);
    float2 v_tan = clamp(float2(dot(V, T_o), dot(V, B_o)) / max(ndv, 0.30), float2(-2.2, -2.2), float2(2.2, 2.2));
    float2 l_tan = clamp(float2(dot(L_p, T_o), dot(L_p, B_o)) / max(abs(ndl_g) + 0.28, 0.32), float2(-2.0, -2.0), float2(2.0, 2.0));

    // Layer 1 (Lower Cumulus Deck) + light-direction-projected cloud shadow onto terrain & oceans
    float2 cld_uv = float2(uv_tiled.x + scene.time_sec * 0.0020, uv_tiled.y) - v_tan * 0.0024;
    float2 cld_sh_uv = cld_uv - l_tan * 0.0052;
    // Layer 2 (Upper Wispy Cirrus Deck — higher altitude => stronger view parallax & faster jetstream drift)
    float2 cir_uv = float2(uv_tiled.x * 1.18 + scene.time_sec * 0.0036 + 0.31, uv_tiled.y * 1.12 - 0.14) - v_tan * 0.0056;
    float4 cld_s = float4(0.0, 0.0, 0.0, 0.0);
    float cld_sh_a = 0.0;
    float cir_a = 0.0;
    if (c_sl > 0u) {
        cld_s = use_bindless_o
            ? bindless_textures[NonUniformResourceIndex(c_sl)].SampleGrad(pbr_sampler, cld_uv, duvx, duvy)
            : pbr_aux_array.SampleGrad(pbr_sampler, float3(cld_uv, float(c_sl)), duvx, duvy);
        cld_sh_a = use_bindless_o
            ? bindless_textures[NonUniformResourceIndex(c_sl)].SampleGrad(pbr_sampler, cld_sh_uv, duvx, duvy).a
            : pbr_aux_array.SampleGrad(pbr_sampler, float3(cld_sh_uv, float(c_sl)), duvx, duvy).a;
        float cir_raw = use_bindless_o
            ? bindless_textures[NonUniformResourceIndex(c_sl)].SampleGrad(pbr_sampler, cir_uv, duvx * 1.2, duvy * 1.2).a
            : pbr_aux_array.SampleGrad(pbr_sampler, float3(cir_uv, float(c_sl)), duvx * 1.2, duvy * 1.2).a;
        cir_a = smoothstep(0.32, 0.84, cir_raw) * 0.38;
    } else if (use_bindless_o) {
        float cw1 = fbm2_cloud(cld_uv * float2(10.0, 5.0));
        float cw2 = fbm2_cloud(cld_uv * float2(22.0, 11.0) + float2(cw1 * 0.75, -cw1 * 0.45));
        float ca = smoothstep(0.50, 0.82, cw1 * 0.62 + cw2 * 0.38) * 0.46;
        float cws1 = fbm2_cloud(cld_sh_uv * float2(10.0, 5.0));
        float cws2 = fbm2_cloud(cld_sh_uv * float2(22.0, 11.0) + float2(cws1 * 0.75, -cws1 * 0.45));
        cld_s = float4(0.95, 0.97, 1.0, ca);
        cld_sh_a = smoothstep(0.50, 0.82, cws1 * 0.62 + cws2 * 0.38) * 0.46;
        float cr1 = fbm2_cloud(cir_uv * float2(15.0, 6.0));
        float cr2 = fbm2_cloud(cir_uv * float2(34.0, 14.0) + float2(cr1 * 0.9, -cr1 * 0.4));
        cir_a = smoothstep(0.58, 0.88, cr1 * 0.55 + cr2 * 0.45) * 0.28;
    }
    float cld_sh_tot = saturate(cld_sh_a * 0.72 + cir_a * 0.22);
    float term = smoothstep(-0.15, 0.20, ndl_g);
    float sunset_gold = exp(-pow((ndl_g - 0.04) * 5.8, 2.0));
    float sunset_crim = exp(-pow((ndl_g + 0.05) * 6.8, 2.0));
    float sunset_band = saturate(sunset_gold * 0.85 + sunset_crim * 0.65);
    float rough_g = lerp(0.86, 0.12, ocean_m);
    float night_floor = is_gal_sky ? 0.015 : 0.15;
    float3 day_surf = brdf_ggx(N_o, V, L_p, alb_s.rgb * inp.inst_color, 0.02, rough_g) * sun_col * (is_gal_sky ? 1.24 : 1.05) * (1.0 - cld_sh_tot * 0.72) * (night_floor + (1.0 - night_floor) * term);
    // True crisp GGX ocean sun-glint specular across planetary seas (masked by cloud shadows!)
    if (ocean_m > 0.20 && ndl_g > 0.0) {
        float3 H_oc = normalize(V + L_p);
        float swell = (vnoise2(uv_tiled * float2(160.0, 80.0) + float2(scene.time_sec * 0.03, 0.0)) - 0.5) * 0.035;
        float3 N_oc = normalize(N_o + (T_o * swell - B_o * swell));
        float ndh_oc = max(dot(N_oc, H_oc), 0.0);
        float glint_d = pow(ndh_oc, 110.0) * 1.45 + pow(ndh_oc, 24.0) * 0.22;
        float fres_oc = 0.04 + 0.96 * pow(1.0 - saturate(dot(V, H_oc)), 5.0);
        float3 glint_tint = lerp(sun_col, float3(1.18, 0.82, 0.44), sunset_band * 0.65);
        day_surf += glint_tint * (glint_d * fres_oc * ocean_m * smoothstep(0.0, 0.24, ndl_g) * (1.0 - cld_sh_tot * 0.85) * 2.15);
    }
    float3 amb_surf = alb_s.rgb * inp.inst_color * (is_gal_sky ? float3(0.006, 0.011, 0.024) : float3(0.012, 0.018, 0.032)) * (0.35 + 0.65 * term);
    float3 sunset_col = float3(1.05, 0.54, 0.16) * sunset_gold + float3(0.92, 0.20, 0.09) * sunset_crim;
    float3 sunset_scatter = alb_s.rgb * sunset_col * (is_gal_sky ? 0.18 : 0.11);
    float3 p_col = day_surf + amb_surf + sunset_scatter;

    float em_pow = max(dm.emissive_rgb.w, 0.35);
    float night_m = smoothstep(0.10, -0.24, ndl_g);
    bool is_lava_world = (dm.emissive_rgb.x > 0.8 && dm.emissive_rgb.y < 0.40) || (alb_s.r > alb_s.b * 2.1 && alb_s.r > 0.35 && alb_s.g < 0.28);
    if (is_lava_world) {
        float lava_mask = smoothstep(0.14, 0.48, alb_s.r - alb_s.b * 0.55);
        float3 l_tint = (dm.emissive_rgb.w > 0.05) ? dm.emissive_rgb.xyz : float3(1.0, 0.34, 0.06);
        p_col += l_tint * (em_pow * 1.32) * (0.38 + 0.62 * night_m) * lava_mask;
    } else if (night_m > 0.01) {
        float alb_lum = dot(alb_s.rgb, float3(0.30, 0.59, 0.11));
        float city_hubs = smoothstep(0.22, 0.58, alb_lum) * (1.0 - ocean_m);
        float grid_a = vnoise2(uv_tiled * float2(260.0, 130.0));
        float grid_b = vnoise2(uv_tiled * float2(740.0, 370.0));
        float sparkle = pow(smoothstep(0.48, 0.86, grid_a * 0.45 + grid_b * 0.55), 1.90);
        float arteries = smoothstep(0.32, 0.68, city_hubs) * (0.16 + 0.84 * sparkle);
        float3 city_col = (dm.emissive_rgb.w > 0.05) ? dm.emissive_rgb.xyz : float3(1.0, 0.78, 0.44);
        p_col += city_col * (em_pow * 1.18) * night_m * arteries * (1.0 - cld_s.a * 0.55);
    }
    // Composite lower cumulus deck + upper high-altitude parallax cirrus catching golden-crimson terminator light
    float3 cld_tint = lerp(float3(1.0, 1.0, 1.0), float3(1.22, 0.58, 0.24), sunset_gold * 0.72) + float3(0.55, 0.12, 0.06) * sunset_crim;
    float3 cld_lit = cld_s.rgb * cld_tint * (sun_col * 0.46 * max(ndl_g, 0.0) * (0.04 + 0.96 * term) + float3(0.008, 0.012, 0.024));
    p_col = lerp(p_col, cld_lit, clamp(cld_s.a * 0.90, 0.0, 0.93));
    if (cir_a > 0.01) {
        float cir_term = smoothstep(-0.20, 0.16, ndl_g); // High cirrus catches sunlight past the ground terminator!
        float3 cir_tint = lerp(float3(0.95, 0.98, 1.02), float3(1.28, 0.62, 0.28), saturate(sunset_band * 0.85));
        float3 cir_lit = cir_tint * (sun_col * 0.42 * max(ndl_g + 0.08, 0.0) * (0.05 + 0.95 * cir_term) + float3(0.010, 0.015, 0.028));
        p_col = lerp(p_col, cir_lit, clamp(cir_a * (1.0 - cld_s.a * 0.35), 0.0, 0.52));
    }
    float3 auto_limb = lerp(float3(0.30, 0.68, 1.0), normalize(alb_s.rgb + float3(0.18, 0.28, 0.45)), 0.35);
    float3 limb_hue = (dm.base_color.w > 0.5 && dot(dm.base_color.xyz, float3(1,1,1)) < 2.85) ? dm.base_color.xyz : auto_limb;
    float fres_limb = pow(1.0 - ndv, 3.4);
    float fres_outer = pow(1.0 - ndv, 6.2);
    float term_band = exp(-pow((ndl_g + 0.02) * 4.4, 2.0)) * fres_limb;
    float day_limb = fres_limb * smoothstep(-0.18, 0.36, ndl_g);
    float night_limb = fres_outer * smoothstep(0.12, -0.35, ndl_g);
    p_col += limb_hue * (day_limb * (0.95 + 0.42 * scene.sun_dir_intensity.w * 0.42) + fres_outer * smoothstep(-0.08, 0.52, ndl_g) * 0.45);
    p_col += lerp(float3(1.05, 0.48, 0.14), float3(0.95, 0.22, 0.12), sunset_crim) * term_band * 0.96;
    p_col += lerp(limb_hue, float3(0.18, 0.34, 0.72), 0.55) * (night_limb * 0.16);
    return make_scene_out(clamp(p_col, float3(0.0, 0.0, 0.0), float3(64.0, 64.0, 64.0)), mv, 0.0, N_o, rough_g, 0.02);
}
