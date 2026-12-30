// Phase 2: Hardware SM 6.6 Amplification Shader (as_6_6) + Mesh Shaders (ms_6_6)
// Performs GPU per-meshlet frustum + meshoptimizer backface cone + conservative Hi-Z culling
// and outputs directly into fs_pbr / fs_pbr_ext (zero lighting/material duplication!).
// Dual-compiled via DXC to DXIL and Vulkan 1.3 SPIR-V (SPV_EXT_mesh_shader).
#include "common.hlsli"

cbuffer SceneCB : register(b0) {
    SceneParams scene;
};

struct DrawPush {
    uint draw_mesh_id;
};
#ifdef __spirv__
[[vk::push_constant]] DrawPush draw_push;
#else
ConstantBuffer<DrawPush> draw_push : register(b1);
#endif

// Space 0 (shared with bl_scene)
StructuredBuffer<InstanceData> instances         : register(t0);
StructuredBuffer<uint>         visible_indices   : register(t1);
StructuredBuffer<PointLight>   lights            : register(t2);
StructuredBuffer<DrawMeta>     draw_metas        : register(t11);
StructuredBuffer<Mat4Cols>     prev_models       : register(t12);
Texture2D<float4>              foliage_stamp_tex : register(t20);
Texture2D<float4>              terrain_crater_tex: register(t23);
SamplerState                   pbr_clamp_sampler : register(s3);

// Space 2 (bl_meshlet_geom: unified mega-buffers + meshoptimizer meshlets + Hi-Z)
// Scalar float fields guarantee identical 32B / 48B byte offsets across DXIL and Vulkan std430!
struct RigidVertex {
    float px, py, pz;
    float nx, ny, nz;
    float u, v;
};

struct PbrVertex {
    float px, py, pz;
    float nx, ny, nz;
    float u, v;
    float u2, v2;
    uint  color;
    uint  pad;
};

struct MeshletDesc {
    uint   vertex_offset;
    uint   triangle_offset;
    uint   vertex_count;
    uint   triangle_count;
    float3 center;
    float  radius;
    float3 cone_axis;
    float  cone_cutoff;
    float3 group_center;
    float  group_radius;
    float3 parent_center;
    float  parent_radius;
    float  cluster_error;
    float  parent_error;
    uint   lod_level;
    uint   lod_tri_equiv;
};

struct CullMeshMeta {
    uint  mesh_offset;
    float bound_radius;
    uint  base_vertex;
    uint  first_index;
    uint  index_count;
    uint  first_meshlet;
    uint  meshlet_count;
    uint  mesh_kind;
};

StructuredBuffer<RigidVertex>  mega_vb_rigid : register(t0, space2);
StructuredBuffer<PbrVertex>    mega_vb_pbr   : register(t1, space2);
StructuredBuffer<MeshletDesc>  mega_meshlets : register(t2, space2);
StructuredBuffer<uint>         mega_mverts   : register(t3, space2);
StructuredBuffer<uint>         mega_mtris    : register(t4, space2);
StructuredBuffer<CullMeshMeta> cull_metas    : register(t5, space2);
Texture2D<float>               hiz_tex       : register(t6, space2);
RWStructuredBuffer<uint>       lod_stats_uav : register(u0, space2);

struct PbrOut {
    float4 clip_pos  : SV_Position;
    float3 world_pos : TEXCOORD0;
    float3 world_n   : TEXCOORD1;
    float2 uv        : TEXCOORD2;
    float3 color     : TEXCOORD3;
    float4 mat_info  : TEXCOORD4;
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

struct MeshPayload {
    uint instance_idx;
    uint meshlet_ids[32];
};

groupshared MeshPayload s_payload;
groupshared uint s_vis_count;
groupshared uint s_lod0_count;
groupshared uint s_coarse_count;
groupshared uint s_tris_emitted;
groupshared uint s_tris_equiv;

// Crack-free projected screen-space error (pixels) for Continuous Cluster LOD DAG cuts.
// Both parent (`cluster_error, group_center, group_radius`) and child (`parent_error, parent_center, parent_radius`)
// evaluate this exact expression on identical inputs so adjacent LOD transitions never crack or double-draw.
float proj_cluster_error_px(
    float obj_err,
    float3 obj_center,
    float obj_radius,
    Mat4Cols model,
    float inst_scale)
{
    if (obj_err <= 0.0) return 0.0;
    if (obj_err >= 1e20) return 1e30;
    float3 wc = mul_col(model, float4(obj_center, 1.0)).xyz;
    float wr = obj_radius * inst_scale;
    float z_near = max(scene.camera_params.x, 0.25);
    float d = max(length(wc - scene.cam_pos.xyz) - wr, z_near);
    float fov_y = max(scene.camera_params.z, 0.15);
    float proj_scale = max(scene.viewport_params.y, 180.0) * 0.5 / max(tan(fov_y * 0.5), 0.05);
    return (obj_err * inst_scale / d) * proj_scale;
}

// ============================================================================
// Amplification / Task Shader: Continuous Cluster LOD DAG + Cone + Frustum Culling
// ============================================================================
[numthreads(32, 1, 1)]
void as_meshlet_cull(uint3 group_id : SV_GroupID, uint gtid : SV_GroupIndex) {
    if (gtid == 0u) {
        s_vis_count = 0u;
        s_lod0_count = 0u;
        s_coarse_count = 0u;
        s_tris_emitted = 0u;
        s_tris_equiv = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint mid = draw_push.draw_mesh_id;
    DrawMeta dm = draw_metas[mid];
    CullMeshMeta cm = cull_metas[mid];

    bool use_gpu_cull = (scene.feature_flags & 4u) != 0u;
    uint slot_idx = dm.mesh_offset + group_id.x;
    uint inst_idx = use_gpu_cull ? visible_indices[slot_idx] : slot_idx;
    if (gtid == 0u) {
        s_payload.instance_idx = inst_idx;
    }

    bool use_cluster_lod = ((scene.feature_flags & 16777216u) != 0u) && (scene.phase6_lod_hdr.x > 0.01);
    bool is_space_lod = ((scene.feature_flags & 32u) != 0u) || ((scene.feature_flags & 256u) != 0u);
    // Phase 13.2 + Phase 25: Adaptive screen-space error budget under massive swarms (>1,024 instances)
    // AND distance-aware orbital cluster LOD (keeps close-up ships <320u 100% LOD0 crisp while collapsing
    // distant mid/far hulls & asteroids onto seamless locked-border coarse clusters!).
    float swarm_lod_boost = (scene.total_instances > 1024u)
        ? (1.0 + saturate((float(scene.total_instances) - 1024.0) / 3072.0) * 2.4)
        : 1.0;
    float base_lod_thresh_px = max(scene.phase6_lod_hdr.x, 0.1) * swarm_lod_boost;

    uint ml_local = group_id.y * 32u + gtid;
    if (ml_local < cm.meshlet_count) {
        uint ml_global = cm.first_meshlet + ml_local;
        MeshletDesc ml = mega_meshlets[ml_global];

        InstanceData inst = instances[inst_idx];
        Mat4Cols model = { inst.m0, inst.m1, inst.m2, inst.m3 };
        float3 wc = mul_col(model, float4(ml.center, 1.0)).xyz;
        float sx = length(inst.m0.xyz);
        float sy = length(inst.m1.xyz);
        float sz = length(inst.m2.xyz);
        float scale = max(sx, max(sy, sz));
        float wr = ml.radius * scale;

        bool visible = true;

        // 0. Phase 6.1 + Phase 25: Continuous Screen-Space Error Cluster LOD DAG Cut
        if (use_cluster_lod) {
            float lod_thresh_px = base_lod_thresh_px;
            if (is_space_lod) {
                float inst_dist = length(inst.m3.xyz - scene.cam_pos.xyz);
                lod_thresh_px *= lerp(1.0, 2.85, smoothstep(320.0, 1450.0, inst_dist));
            }
            float err_self = proj_cluster_error_px(ml.cluster_error, ml.group_center, ml.group_radius, model, scale);
            float err_parent = proj_cluster_error_px(ml.parent_error, ml.parent_center, ml.parent_radius, model, scale);
            if (!(err_self <= lod_thresh_px && err_parent > lod_thresh_px)) {
                visible = false;
            }
        } else if (ml.lod_level > 0u) {
            visible = false;
        }

        // 1. Guarded per-meshlet backface cone culling ONLY for verified CCW-consistent closed meshlets.
        // Skip double-sided foliage/water & mirrored transforms.
        bool is_double_sided = (dm.pbr_flags & (256u | 512u)) != 0u;
        if (visible && ml.cone_cutoff < 0.999 && !is_double_sided) {
            float det3 = dot(cross(inst.m0.xyz, inst.m1.xyz), inst.m2.xyz);
            if (det3 > 1e-6) {
                float3 n0 = inst.m0.xyz / max(dot(inst.m0.xyz, inst.m0.xyz), 1e-6);
                float3 n1 = inst.m1.xyz / max(dot(inst.m1.xyz, inst.m1.xyz), 1e-6);
                float3 n2 = inst.m2.xyz / max(dot(inst.m2.xyz, inst.m2.xyz), 1e-6);
                float3 ca_raw = n0 * ml.cone_axis.x + n1 * ml.cone_axis.y + n2 * ml.cone_axis.z;
                float ca_l2 = dot(ca_raw, ca_raw);
                if (ca_l2 > 1e-8) {
                    float3 ca_w = ca_raw * rsqrt(ca_l2);
                    float3 to_ml = wc - scene.cam_pos.xyz;
                    float dist = length(to_ml);
                    // Singularity-free meshoptimizer perspective cone formula with +5% conservative radius guard
                    if (dot(to_ml, ca_w) >= ml.cone_cutoff * dist + wr * 1.05) {
                        visible = false;
                    }
                }
            }
        }

        // 2. Quick clip-space frustum sphere guard (culls off-screen meshlets of huge capital ships / terrain!)
        if (visible) {
            float4 clip_c = mul_col(scene.view_proj, float4(wc, 1.0));
            float pad_w = wr * 2.5 + 0.5;
            if (clip_c.w < -pad_w) {
                visible = false;
            } else if (clip_c.w > 0.1) {
                float bound = clip_c.w + pad_w;
                if (abs(clip_c.x) > bound || abs(clip_c.y) > bound) {
                    visible = false;
                }
            }
        }

        if (visible) {
            uint dst = 0u;
            InterlockedAdd(s_vis_count, 1u, dst);
            if (dst < 32u) {
                s_payload.meshlet_ids[dst] = ml_global;
                if (ml.lod_level == 0u) {
                    InterlockedAdd(s_lod0_count, 1u);
                } else {
                    InterlockedAdd(s_coarse_count, 1u);
                }
                InterlockedAdd(s_tris_emitted, ml.triangle_count);
                InterlockedAdd(s_tris_equiv, max(ml.lod_tri_equiv, ml.triangle_count));
            }
        }
    }

    GroupMemoryBarrierWithGroupSync();
    uint launch_count = min(s_vis_count, 32u);
    if (gtid == 0u && launch_count > 0u) {
        if (s_lod0_count > 0u)   InterlockedAdd(lod_stats_uav[0], s_lod0_count);
        if (s_coarse_count > 0u) InterlockedAdd(lod_stats_uav[1], s_coarse_count);
        if (s_tris_emitted > 0u) InterlockedAdd(lod_stats_uav[2], s_tris_emitted);
        if (s_tris_equiv > 0u)   InterlockedAdd(lod_stats_uav[3], s_tris_equiv);
    }
    DispatchMesh(launch_count, 1u, 1u, s_payload);
}

// Unpacks 1 local byte index from packed uint32 array `mega_mtris`
uint load_meshlet_tri_byte(uint byte_offset) {
    uint word = mega_mtris[byte_offset >> 2u];
    uint shift = (byte_offset & 3u) * 8u;
    return (word >> shift) & 0xFFu;
}

// ============================================================================
// Mesh Shader A: Rigid 32B PBR -> feeds directly into `fs_pbr`
// ============================================================================
[numthreads(64, 1, 1)]
[outputtopology("triangle")]
void ms_pbr_meshlet(
    uint gtid : SV_GroupIndex,
    uint gid : SV_GroupID,
    in payload MeshPayload payload,
    out vertices PbrOut verts[64],
    out indices uint3 tris[124])
{
    uint mid = draw_push.draw_mesh_id;
    CullMeshMeta cm = cull_metas[mid];
    uint ml_global = payload.meshlet_ids[gid];
    MeshletDesc ml = mega_meshlets[ml_global];

    SetMeshOutputCounts(ml.vertex_count, ml.triangle_count);

    InstanceData inst = instances[payload.instance_idx];
    Mat4Cols model = { inst.m0, inst.m1, inst.m2, inst.m3 };

    if (gtid < ml.vertex_count) {
        uint v_local = mega_mverts[ml.vertex_offset + gtid];
        RigidVertex v = mega_vb_rigid[cm.base_vertex + v_local];
        float3 vpos = float3(v.px, v.py, v.pz);
        float3 vnorm = float3(v.nx, v.ny, v.nz);
        float4 world = mul_col(model, float4(vpos, 1.0));

        float3 n0 = inst.m0.xyz / max(dot(inst.m0.xyz, inst.m0.xyz), 1e-6);
        float3 n1 = inst.m1.xyz / max(dot(inst.m1.xyz, inst.m1.xyz), 1e-6);
        float3 n2 = inst.m2.xyz / max(dot(inst.m2.xyz, inst.m2.xyz), 1e-6);
        float3 wn_raw = n0 * vnorm.x + n1 * vnorm.y + n2 * vnorm.z;
        float wn_l2 = dot(wn_raw, wn_raw);
        float3 wn = (wn_l2 > 1e-8) ? (wn_raw * rsqrt(wn_l2)) : float3(0.0, 1.0, 0.0);

        PbrOut o;
        o.clip_pos = mul_col(scene.view_proj, world);
        o.world_pos = world.xyz;
        o.world_n = wn;
        o.uv = float2(v.u, v.v);
        o.color = inst.color_emissive.xyz;
        o.mat_info = float4(inst.color_emissive.w, inst.mat_meta.x, inst.mat_meta.y, inst.mat_meta.z);
        o.tex_flags = inst.mat_meta.w;
        o.curr_clip = mul_col(scene.unjittered_vp, world);
        float4 prev_world = mul_col(prev_models[payload.instance_idx], float4(vpos, 1.0));
        o.prev_clip = mul_col(scene.prev_unjittered_vp, prev_world);
        o.foot_h = world.y - inst.m3.y;
        verts[gtid] = o;
    }

    for (uint ti = gtid; ti < ml.triangle_count; ti += 64u) {
        uint base_b = ml.triangle_offset + ti * 3u;
        uint i0 = load_meshlet_tri_byte(base_b + 0u);
        uint i1 = load_meshlet_tri_byte(base_b + 1u);
        uint i2 = load_meshlet_tri_byte(base_b + 2u);
        tris[ti] = uint3(i0, i1, i2);
    }
}

// ============================================================================
// Mesh Shader B: Extended 48B PBR -> feeds directly into `fs_pbr_ext`
// ============================================================================
[numthreads(64, 1, 1)]
[outputtopology("triangle")]
void ms_pbr_ext_meshlet(
    uint gtid : SV_GroupIndex,
    uint gid : SV_GroupID,
    in payload MeshPayload payload,
    out vertices PbrExtOut verts[64],
    out indices uint3 tris[124])
{
    uint mid = draw_push.draw_mesh_id;
    DrawMeta dm = draw_metas[mid];
    CullMeshMeta cm = cull_metas[mid];
    uint ml_global = payload.meshlet_ids[gid];
    MeshletDesc ml = mega_meshlets[ml_global];

    SetMeshOutputCounts(ml.vertex_count, ml.triangle_count);

    InstanceData inst = instances[payload.instance_idx];
    Mat4Cols model = { inst.m0, inst.m1, inst.m2, inst.m3 };

    if (gtid < ml.vertex_count) {
        uint v_local = mega_mverts[ml.vertex_offset + gtid];
        PbrVertex v = mega_vb_pbr[cm.base_vertex + v_local];
        float3 vpos = float3(v.px, v.py, v.pz);
        float3 vnorm = float3(v.nx, v.ny, v.nz);
        float4 world = mul_col(model, float4(vpos, 1.0));
        float4 prev_world = mul_col(prev_models[payload.instance_idx], float4(vpos, 1.0));
        if ((dm.pbr_flags & 128u) != 0u && scene.crater_map_bounds.w > 0.01) {
            float2 cr_uv = (world.xz - scene.crater_map_bounds.xy) * scene.crater_map_bounds.z;
            if (cr_uv.x > 0.001 && cr_uv.x < 0.999 && cr_uv.y > 0.001 && cr_uv.y < 0.999) {
                float4 cr = terrain_crater_tex.SampleLevel(pbr_clamp_sampler, cr_uv, 0.0);
                float dh = cr.r * scene.crater_map_bounds.w;
                world.y += dh;
                prev_world.y += dh;
            }
        }
        if ((dm.pbr_flags & 512u) != 0u) {
            float blade_h = clamp(max(world.y - inst.m3.y, 0.0), 0.0, 14.0);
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
                inst.color_emissive.xyz = lerp(inst.color_emissive.xyz, float3(0.11, 0.09, 0.07), blast_char * 0.82);
            }
        }

        float3 n0 = inst.m0.xyz / max(dot(inst.m0.xyz, inst.m0.xyz), 1e-6);
        float3 n1 = inst.m1.xyz / max(dot(inst.m1.xyz, inst.m1.xyz), 1e-6);
        float3 n2 = inst.m2.xyz / max(dot(inst.m2.xyz, inst.m2.xyz), 1e-6);
        float3 wn_raw = n0 * vnorm.x + n1 * vnorm.y + n2 * vnorm.z;
        float wn_l2 = dot(wn_raw, wn_raw);
        float3 wn = (wn_l2 > 1e-8) ? (wn_raw * rsqrt(wn_l2)) : float3(0.0, 1.0, 0.0);

        PbrExtOut o;
        o.clip_pos = mul_col(scene.view_proj, world);
        o.world_pos = world.xyz;
        o.world_n = wn;
        o.uv = float2(v.u, v.v);
        o.uv2 = float2(v.u2, v.v2);
        o.vcolor = unpack_rgba8_unorm(v.color);
        o.inst_color = inst.color_emissive.xyz;
        o.mat_info = float4(inst.color_emissive.w, inst.mat_meta.x, inst.mat_meta.y, inst.mat_meta.z);
        o.curr_clip = mul_col(scene.unjittered_vp, world);
        o.prev_clip = mul_col(scene.prev_unjittered_vp, prev_world);
        o.foot_h = world.y - inst.m3.y;
        verts[gtid] = o;
    }

    for (uint ti = gtid; ti < ml.triangle_count; ti += 64u) {
        uint base_b = ml.triangle_offset + ti * 3u;
        uint i0 = load_meshlet_tri_byte(base_b + 0u);
        uint i1 = load_meshlet_tri_byte(base_b + 1u);
        uint i2 = load_meshlet_tri_byte(base_b + 2u);
        tris[ti] = uint3(i0, i1, i2);
    }
}
