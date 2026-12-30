// Phase 5.2: 64-Bit Visibility Buffer (RG32_UINT) Mesh Shaders + Deferred Compute PBR Material Shading
// Rasterizes opaque & alpha-tested meshlets with zero overdraw shading into a compact 64-bit Visibility ID buffer:
//   vis.x = (mesh_id & 0x3FFFu) | ((instance_idx & 0x3FFFFu) << 14u)
//   vis.y = ((meshlet_global + 1u) << 7u) | (tri_idx & 0x7Fu)   [0 = sky/empty]
// Then `cs_vbuffer_shade` evaluates full PBR + VSM + Clustered 4096 Lights + Brixel GI + Weather EXACTLY ONCE per visible pixel!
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

// Space 0 (exact match to bl_scene / bl_vbuf_shade)
StructuredBuffer<InstanceData> instances         : register(t0);
StructuredBuffer<uint>         visible_indices   : register(t1);
StructuredBuffer<PointLight>   lights            : register(t2);
Texture2DArray<float>          shadow_map        : register(t3);
Texture2DArray<float4>         albedo_array      : register(t4);
Texture2DArray<float4>         normal_array      : register(t6);
Texture2DArray<float4>         pbr_albedo_array  : register(t7);
Texture2DArray<float4>         pbr_normal_array  : register(t8);
Texture2DArray<float4>         pbr_aux_array     : register(t9);
TextureCube<float4>            env_pmrem         : register(t10);
StructuredBuffer<DrawMeta>     draw_metas        : register(t11);
StructuredBuffer<Mat4Cols>     prev_models       : register(t12);
Texture2D<float>               vsm_phys_atlas    : register(t14);
Texture2DArray<uint>           vsm_page_table    : register(t15);
StructuredBuffer<uint2>        cluster_grid      : register(t16);
StructuredBuffer<uint>         cluster_indices   : register(t17);
Texture3D<float4>              gi_rad_near       : register(t18);
Texture3D<float4>              gi_rad_far        : register(t19);
Texture2D<float4>              foliage_stamp_tex : register(t20);
Texture2D<uint2>               vbuf_tex          : register(t21);
Texture2D<float>               cloud_shadow_tex  : register(t22);
Texture2D<float4>              terrain_crater_tex: register(t23);
StructuredBuffer<BattleScarData> battle_scars    : register(t24);
StructuredBuffer<uint2>        scar_cluster_grid    : register(t25);
StructuredBuffer<uint>         scar_cluster_indices : register(t26);
Texture2DArray<float4>         terrain_vt_albedo_h  : register(t29);
Texture2DArray<float4>         terrain_vt_nrm_rgh   : register(t30);
Texture2DArray<float4>         terrain_vt_geom      : register(t31);

SamplerComparisonState shadow_sampler    : register(s0);
SamplerState           albedo_sampler    : register(s1);
SamplerState           pbr_sampler       : register(s2);
SamplerState           pbr_clamp_sampler : register(s3);

// Space 1 (Unbounded Bindless Texture Heap)
Texture2D<float4> bindless_textures[] : register(t0, space1);

// Space 2 (Unified Mega-Buffers + Meshoptimizer Meshlets + Hi-Z)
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

StructuredBuffer<RigidVertex>  mega_vb_rigid : register(t0, space2);
StructuredBuffer<PbrVertex>    mega_vb_pbr   : register(t1, space2);
StructuredBuffer<MeshletDesc>  mega_meshlets : register(t2, space2);
StructuredBuffer<uint>         mega_mverts   : register(t3, space2);
StructuredBuffer<uint>         mega_mtris    : register(t4, space2);
StructuredBuffer<CullMeshMeta> cull_metas    : register(t5, space2);
Texture2D<float>               hiz_tex       : register(t6, space2);

// Compute Shading UAV Outputs (HDR, Motion Vectors, Reactive Mask, Normal/Rough/Metal G-Buffer)
RWTexture2D<float4> uav_hdr      : register(u0);
RWTexture2D<float2> uav_motion   : register(u1);
RWTexture2D<float>  uav_reactive : register(u2);
RWTexture2D<float4> uav_gbuf_nrm : register(u3);

#include "pbr_shading.hlsli"

struct MeshPayload {
    uint instance_idx;
    uint meshlet_ids[32];
};

struct VBufVertOut {
    float4 clip_pos : SV_Position;
    float2 uv       : TEXCOORD0;
};

struct VBufPrimOut {
    nointerpolation uint2 vis_id : TEXCOORD1;
};

uint load_vbuf_tri_byte(uint byte_offset) {
    uint word = mega_mtris[byte_offset >> 2u];
    uint shift = (byte_offset & 3u) * 8u;
    return (word >> shift) & 0xFFu;
}

// ============================================================================
// Visibility Buffer Mesh Shaders (paired with `as_meshlet_cull` from meshlet.hlsl)
// ============================================================================
[numthreads(64, 1, 1)]
[outputtopology("triangle")]
void ms_vbuf_rigid(
    uint gtid : SV_GroupIndex,
    uint gid : SV_GroupID,
    in payload MeshPayload payload,
    out vertices VBufVertOut verts[64],
    out primitives VBufPrimOut prims[124],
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
        float4 world = mul_col(model, float4(v.px, v.py, v.pz, 1.0));
        VBufVertOut o;
        o.clip_pos = mul_col(scene.view_proj, world);
        o.uv = float2(v.u, v.v);
        verts[gtid] = o;
    }

    uint packed_x = (mid & 0x3FFFu) | ((payload.instance_idx & 0x3FFFFu) << 14u);
    uint ml_hi = (ml_global + 1u) << 7u;
    for (uint ti = gtid; ti < ml.triangle_count; ti += 64u) {
        uint base_b = ml.triangle_offset + ti * 3u;
        tris[ti] = uint3(
            load_vbuf_tri_byte(base_b + 0u),
            load_vbuf_tri_byte(base_b + 1u),
            load_vbuf_tri_byte(base_b + 2u));
        VBufPrimOut po;
        po.vis_id = uint2(packed_x, ml_hi | (ti & 0x7Fu));
        prims[ti] = po;
    }
}

[numthreads(64, 1, 1)]
[outputtopology("triangle")]
void ms_vbuf_pbr_ext(
    uint gtid : SV_GroupIndex,
    uint gid : SV_GroupID,
    in payload MeshPayload payload,
    out vertices VBufVertOut verts[64],
    out primitives VBufPrimOut prims[124],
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
        float4 world = mul_col(model, float4(v.px, v.py, v.pz, 1.0));
        if ((dm.pbr_flags & 128u) != 0u && scene.crater_map_bounds.w > 0.01) {
            float4 dummy_prev = world;
            apply_terrain_crater_disp(world, dummy_prev);
        }
        if ((dm.pbr_flags & 512u) != 0u) {
            float4 dummy_prev = world;
            float3 dummy_rgb = inst.color_emissive.xyz;
            apply_foliage_vertex_disp(world, dummy_prev, dummy_rgb, inst.m3.y);
        }
        VBufVertOut o;
        o.clip_pos = mul_col(scene.view_proj, world);
        o.uv = float2(v.u, v.v);
        verts[gtid] = o;
    }

    uint packed_x = (mid & 0x3FFFu) | ((payload.instance_idx & 0x3FFFFu) << 14u);
    uint ml_hi = (ml_global + 1u) << 7u;
    for (uint ti = gtid; ti < ml.triangle_count; ti += 64u) {
        uint base_b = ml.triangle_offset + ti * 3u;
        tris[ti] = uint3(
            load_vbuf_tri_byte(base_b + 0u),
            load_vbuf_tri_byte(base_b + 1u),
            load_vbuf_tri_byte(base_b + 2u));
        VBufPrimOut po;
        po.vis_id = uint2(packed_x, ml_hi | (ti & 0x7Fu));
        prims[ti] = po;
    }
}

// ============================================================================
// Visibility Buffer Pixel Shaders (Zero Lighting / Zero VSM / Zero Overdraw Waste!)
// ============================================================================
uint2 ps_vbuf_opaque(VBufVertOut inp, VBufPrimOut prim) : SV_Target0 {
    return prim.vis_id;
}

uint2 ps_vbuf_alpha(VBufVertOut inp, VBufPrimOut prim) : SV_Target0 {
    uint mid = prim.vis_id.x & 0x3FFFu;
    uint inst_idx = (prim.vis_id.x >> 14u) & 0x3FFFFu;
    DrawMeta dm = draw_metas[mid];
    uint pf = dm.pbr_flags;
    float uv_s = (dm.uv_scale > 0.001) ? dm.uv_scale : 1.0;
    float2 uvt = inp.uv * uv_s;
    float a = 1.0;
    float cut = 0.34;
    if ((pf & 512u) != 0u) {
        if ((pf & 16384u) != 0u) {
            uint a_slot = dm.pbr_albedo_slot;
            if (a_slot > 0u) {
                a = bindless_textures[NonUniformResourceIndex(a_slot)].Sample(pbr_sampler, uvt).a;
            }
        } else {
            a = pbr_albedo_array.Sample(pbr_sampler, float3(uvt, float(min(dm.pbr_albedo_slot, 79u)))).a;
        }
    } else {
        uint flags_u = uint(instances[inst_idx].mat_meta.w + 0.5) & 0x3FFu;
        if ((flags_u & 256u) != 0u) {
            cut = 0.35;
            if ((pf & 16384u) != 0u) {
                uint a_slot = dm.pbr_albedo_slot;
                if (a_slot > 0u) {
                    a = bindless_textures[NonUniformResourceIndex(a_slot)].Sample(pbr_sampler, uvt).a;
                }
            } else {
                uint tex_slot = flags_u & 255u;
                a = albedo_array.SampleLevel(albedo_sampler, float3(inp.uv, float(min(tex_slot, 255u))), 0.0).a;
            }
        }
    }
    if (a < cut) discard;
    return prim.vis_id;
}

// ============================================================================
// Exact Analytic Perspective-Correct Barycentrics + Screen-Space Partial Derivatives
// ============================================================================
struct BaryDeriv {
    float3 b;
    float3 db_dx;
    float3 db_dy;
};

BaryDeriv compute_bary_derivs(float4 c0, float4 c1, float4 c2, float2 p_ndc, float2 d_ndc) {
    float3 inv_w = float3(
        1.0 / (abs(c0.w) > 1e-6 ? c0.w : (c0.w >= 0.0 ? 1e-6 : -1e-6)),
        1.0 / (abs(c1.w) > 1e-6 ? c1.w : (c1.w >= 0.0 ? 1e-6 : -1e-6)),
        1.0 / (abs(c2.w) > 1e-6 ? c2.w : (c2.w >= 0.0 ? 1e-6 : -1e-6))
    );
    float2 ndc0 = c0.xy * inv_w.x;
    float2 ndc1 = c1.xy * inv_w.y;
    float2 ndc2 = c2.xy * inv_w.z;

    float det = (ndc1.x - ndc0.x) * (ndc2.y - ndc0.y) - (ndc2.x - ndc0.x) * (ndc1.y - ndc0.y);
    if (abs(det) < 1e-9) {
        BaryDeriv deg;
        deg.b = float3(0.3333333, 0.3333333, 0.3333334);
        deg.db_dx = float3(0.0, 0.0, 0.0);
        deg.db_dy = float3(0.0, 0.0, 0.0);
        return deg;
    }
    float inv_det = 1.0 / det;

    float l0 = ((ndc1.x - p_ndc.x) * (ndc2.y - p_ndc.y) - (ndc2.x - p_ndc.x) * (ndc1.y - p_ndc.y)) * inv_det;
    float l1 = ((ndc2.x - p_ndc.x) * (ndc0.y - p_ndc.y) - (ndc0.x - p_ndc.x) * (ndc2.y - p_ndc.y)) * inv_det;
    float l2 = 1.0 - l0 - l1;
    float3 l = float3(l0, l1, l2);

    float2 dl0_dq = float2(ndc1.y - ndc2.y, ndc2.x - ndc1.x) * inv_det;
    float2 dl1_dq = float2(ndc2.y - ndc0.y, ndc0.x - ndc2.x) * inv_det;
    float2 dl2_dq = -dl0_dq - dl1_dq;

    float3 dl_dx = float3(dl0_dq.x, dl1_dq.x, dl2_dq.x) * d_ndc.x;
    float3 dl_dy = float3(dl0_dq.y, dl1_dq.y, dl2_dq.y) * d_ndc.y;

    float3 num = l * inv_w;
    float denom = num.x + num.y + num.z;
    float inv_denom = 1.0 / (abs(denom) > 1e-12 ? denom : 1e-12);
    float3 b = num * inv_denom;

    float3 dnum_dx = dl_dx * inv_w;
    float ddenom_dx = dnum_dx.x + dnum_dx.y + dnum_dx.z;
    float3 dnum_dy = dl_dy * inv_w;
    float ddenom_dy = dnum_dy.x + dnum_dy.y + dnum_dy.z;

    BaryDeriv o;
    o.b = clamp(b, float3(-0.5, -0.5, -0.5), float3(1.5, 1.5, 1.5));
    o.db_dx = clamp((dnum_dx - b * ddenom_dx) * inv_denom, float3(-4.0, -4.0, -4.0), float3(4.0, 4.0, 4.0));
    o.db_dy = clamp((dnum_dy - b * ddenom_dy) * inv_denom, float3(-4.0, -4.0, -4.0), float3(4.0, 4.0, 4.0));
    return o;
}

float3 transform_normal_inst(InstanceData inst, float3 vnorm) {
    float3 n0 = inst.m0.xyz / max(dot(inst.m0.xyz, inst.m0.xyz), 1e-6);
    float3 n1 = inst.m1.xyz / max(dot(inst.m1.xyz, inst.m1.xyz), 1e-6);
    float3 n2 = inst.m2.xyz / max(dot(inst.m2.xyz, inst.m2.xyz), 1e-6);
    float3 wn_raw = n0 * vnorm.x + n1 * vnorm.y + n2 * vnorm.z;
    float wn_l2 = dot(wn_raw, wn_raw);
    return (wn_l2 > 1e-8) ? (wn_raw * rsqrt(wn_l2)) : float3(0.0, 1.0, 0.0);
}

// ============================================================================
// Compute Deferred Material Shading Pass (1x Shading Per Visible Pixel!)
// ============================================================================
// Separate classifier UAVs and shading SRV so indirect arguments and tile lists
// transition out of UAV state before either consumer. Space 3 selects the list.
RWStructuredBuffer<uint> vbuf_terrain_tiles_buf : register(u4);
RWStructuredBuffer<uint> vbuf_generic_tiles_buf : register(u5);
RWStructuredBuffer<uint> vbuf_indirect_args     : register(u6);
StructuredBuffer<CullMeshMeta> classify_metas   : register(t32);
StructuredBuffer<uint> vbuf_tiles              : register(t0, space3);
groupshared uint tile_classes;

[numthreads(8, 8, 1)]
void cs_vbuffer_classify(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uint lane : SV_GroupIndex) {
    if (lane == 0u) tile_classes = 0u;
    GroupMemoryBarrierWithGroupSync();
    // Classify in horizontal strips on very large targets (65535 indirect groups per axis).
    uint2 tile = gid.xy + uint2(0u, draw_push.draw_mesh_id);
    uint2 px = tile * 8u + tid.xy;
    if (all(px < uint2(scene.viewport_params.xy + 0.5))) {
        uint2 vis = vbuf_tex.Load(int3(px, 0));
        if (vis.y != 0u) {
            uint mid = vis.x & 0x3FFFu;
            uint pf = draw_metas[mid].pbr_flags;
            // Match eval_pbr_ext_opaque_core's terrain branch (TERRAIN_SPLAT set, FOLIAGE clear, PBR mesh).
            bool terrain = ((pf & (128u | 512u)) == 128u) && (classify_metas[mid].mesh_kind == 2u);
            InterlockedOr(tile_classes, terrain ? 1u : 2u);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u && tile_classes != 0u) {
        uint packed = tile.x | (tile.y << 16u);
        uint slot;
        if (tile_classes == 1u) {
            InterlockedAdd(vbuf_indirect_args[0], 1u, slot);
            vbuf_terrain_tiles_buf[slot] = packed;
        } else {
            InterlockedAdd(vbuf_indirect_args[3], 1u, slot);
            vbuf_generic_tiles_buf[slot] = packed;
        }
    }
}

void shade_vbuffer_pixel(uint3 dtid, bool terrain_only) {
    uint rw = uint(scene.viewport_params.x + 0.5);
    uint rh = uint(scene.viewport_params.y + 0.5);
    if (dtid.x >= rw || dtid.y >= rh) return;

    uint2 vis = vbuf_tex.Load(int3(int2(dtid.xy), 0));
    if (vis.y == 0u) return;

    uint mid       = vis.x & 0x3FFFu;
    uint inst_idx  = (vis.x >> 14u) & 0x3FFFFu;
    uint ml_global = (vis.y >> 7u) - 1u;
    uint tri_idx   = vis.y & 0x7Fu;

    DrawMeta dm     = draw_metas[mid];
    CullMeshMeta cm = cull_metas[mid];
    MeshletDesc ml  = mega_meshlets[ml_global];
    InstanceData inst = instances[inst_idx];
    Mat4Cols model  = { inst.m0, inst.m1, inst.m2, inst.m3 };
    Mat4Cols pmodel = prev_models[inst_idx];

    uint base_b = ml.triangle_offset + tri_idx * 3u;
    uint i0 = mega_mverts[ml.vertex_offset + load_vbuf_tri_byte(base_b + 0u)];
    uint i1 = mega_mverts[ml.vertex_offset + load_vbuf_tri_byte(base_b + 1u)];
    uint i2 = mega_mverts[ml.vertex_offset + load_vbuf_tri_byte(base_b + 2u)];

    float2 frag_xy = float2(float(dtid.x) + 0.5, float(dtid.y) + 0.5);
    float2 inv_vp  = 1.0 / max(scene.viewport_params.xy, float2(1.0, 1.0));
    float2 p_ndc   = float2(frag_xy.x * inv_vp.x * 2.0 - 1.0, 1.0 - frag_xy.y * inv_vp.y * 2.0);
    float2 d_ndc   = float2(2.0 * inv_vp.x, -2.0 * inv_vp.y);

    PbrShadeResult res;
    if (terrain_only || cm.mesh_kind == 2u) {
        PbrVertex v0 = mega_vb_pbr[cm.base_vertex + i0];
        PbrVertex v1 = mega_vb_pbr[cm.base_vertex + i1];
        PbrVertex v2 = mega_vb_pbr[cm.base_vertex + i2];

        float4 w0 = mul_col(model, float4(v0.px, v0.py, v0.pz, 1.0));
        float4 w1 = mul_col(model, float4(v1.px, v1.py, v1.pz, 1.0));
        float4 w2 = mul_col(model, float4(v2.px, v2.py, v2.pz, 1.0));
        float4 pw0 = mul_col(pmodel, float4(v0.px, v0.py, v0.pz, 1.0));
        float4 pw1 = mul_col(pmodel, float4(v1.px, v1.py, v1.pz, 1.0));
        float4 pw2 = mul_col(pmodel, float4(v2.px, v2.py, v2.pz, 1.0));

        float3 c_inst0 = inst.color_emissive.xyz;
        float3 c_inst1 = c_inst0;
        float3 c_inst2 = c_inst0;
        if ((terrain_only || (dm.pbr_flags & 128u) != 0u) && scene.crater_map_bounds.w > 0.01) {
            apply_terrain_crater_disp(w0, pw0);
            apply_terrain_crater_disp(w1, pw1);
            apply_terrain_crater_disp(w2, pw2);
        }
        if (!terrain_only && (dm.pbr_flags & 512u) != 0u) {
            apply_foliage_vertex_disp(w0, pw0, c_inst0, inst.m3.y);
            apply_foliage_vertex_disp(w1, pw1, c_inst1, inst.m3.y);
            apply_foliage_vertex_disp(w2, pw2, c_inst2, inst.m3.y);
        }

        float4 c0 = mul_col(scene.view_proj, w0);
        float4 c1 = mul_col(scene.view_proj, w1);
        float4 c2 = mul_col(scene.view_proj, w2);
        BaryDeriv bd = compute_bary_derivs(c0, c1, c2, p_ndc, d_ndc);

        float3 world_pos = w0.xyz * bd.b.x + w1.xyz * bd.b.y + w2.xyz * bd.b.z;
        float3 dpx = w0.xyz * bd.db_dx.x + w1.xyz * bd.db_dx.y + w2.xyz * bd.db_dx.z;
        float3 dpy = w0.xyz * bd.db_dy.x + w1.xyz * bd.db_dy.y + w2.xyz * bd.db_dy.z;

        float3 wn0 = transform_normal_inst(inst, float3(v0.nx, v0.ny, v0.nz));
        float3 wn1 = transform_normal_inst(inst, float3(v1.nx, v1.ny, v1.nz));
        float3 wn2 = transform_normal_inst(inst, float3(v2.nx, v2.ny, v2.nz));
        float3 world_n = wn0 * bd.b.x + wn1 * bd.b.y + wn2 * bd.b.z;
        float3 dnx = wn0 * bd.db_dx.x + wn1 * bd.db_dx.y + wn2 * bd.db_dx.z;
        float3 dny = wn0 * bd.db_dy.x + wn1 * bd.db_dy.y + wn2 * bd.db_dy.z;

        float2 uv0 = float2(v0.u, v0.v), uv1 = float2(v1.u, v1.v), uv2_v = float2(v2.u, v2.v);
        float2 uv = uv0 * bd.b.x + uv1 * bd.b.y + uv2_v * bd.b.z;
        float2 duvx = uv0 * bd.db_dx.x + uv1 * bd.db_dx.y + uv2_v * bd.db_dx.z;
        float2 duvy = uv0 * bd.db_dy.x + uv1 * bd.db_dy.y + uv2_v * bd.db_dy.z;

        float2 u2_0 = float2(v0.u2, v0.v2), u2_1 = float2(v1.u2, v1.v2), u2_2 = float2(v2.u2, v2.v2);
        float2 uv2_i = u2_0 * bd.b.x + u2_1 * bd.b.y + u2_2 * bd.b.z;
        float2 duv2x = u2_0 * bd.db_dx.x + u2_1 * bd.db_dx.y + u2_2 * bd.db_dx.z;
        float2 duv2y = u2_0 * bd.db_dy.x + u2_1 * bd.db_dy.y + u2_2 * bd.db_dy.z;

        float4 vc0 = unpack_rgba8_unorm(v0.color);
        float4 vc1 = unpack_rgba8_unorm(v1.color);
        float4 vc2 = unpack_rgba8_unorm(v2.color);
        float4 vcolor = vc0 * bd.b.x + vc1 * bd.b.y + vc2 * bd.b.z;
        float3 inst_color = c_inst0 * bd.b.x + c_inst1 * bd.b.y + c_inst2 * bd.b.z;

        float3 prev_world = pw0.xyz * bd.b.x + pw1.xyz * bd.b.y + pw2.xyz * bd.b.z;
        float4 curr_clip = mul_col(scene.unjittered_vp, float4(world_pos, 1.0));
        float4 prev_clip = mul_col(scene.prev_unjittered_vp, float4(prev_world, 1.0));
        float4 mat_info = float4(inst.color_emissive.w, inst.mat_meta.x, inst.mat_meta.y, inst.mat_meta.z);
        float foot_h = world_pos.y - inst.m3.y;

        res = eval_pbr_ext_opaque_core(
            mid, float4(frag_xy, 0.0, 1.0), world_pos, dpx, dpy, world_n, dnx, dny,
            uv, duvx, duvy, uv2_i, duv2x, duv2y, vcolor, inst_color, mat_info,
            curr_clip, prev_clip, foot_h, true, terrain_only, false, 0.0);
    } else {
        RigidVertex v0 = mega_vb_rigid[cm.base_vertex + i0];
        RigidVertex v1 = mega_vb_rigid[cm.base_vertex + i1];
        RigidVertex v2 = mega_vb_rigid[cm.base_vertex + i2];

        float4 w0 = mul_col(model, float4(v0.px, v0.py, v0.pz, 1.0));
        float4 w1 = mul_col(model, float4(v1.px, v1.py, v1.pz, 1.0));
        float4 w2 = mul_col(model, float4(v2.px, v2.py, v2.pz, 1.0));
        float4 pw0 = mul_col(pmodel, float4(v0.px, v0.py, v0.pz, 1.0));
        float4 pw1 = mul_col(pmodel, float4(v1.px, v1.py, v1.pz, 1.0));
        float4 pw2 = mul_col(pmodel, float4(v2.px, v2.py, v2.pz, 1.0));

        float4 c0 = mul_col(scene.view_proj, w0);
        float4 c1 = mul_col(scene.view_proj, w1);
        float4 c2 = mul_col(scene.view_proj, w2);
        BaryDeriv bd = compute_bary_derivs(c0, c1, c2, p_ndc, d_ndc);

        float3 world_pos = w0.xyz * bd.b.x + w1.xyz * bd.b.y + w2.xyz * bd.b.z;
        float3 dpx = w0.xyz * bd.db_dx.x + w1.xyz * bd.db_dx.y + w2.xyz * bd.db_dx.z;
        float3 dpy = w0.xyz * bd.db_dy.x + w1.xyz * bd.db_dy.y + w2.xyz * bd.db_dy.z;

        float3 wn0 = transform_normal_inst(inst, float3(v0.nx, v0.ny, v0.nz));
        float3 wn1 = transform_normal_inst(inst, float3(v1.nx, v1.ny, v1.nz));
        float3 wn2 = transform_normal_inst(inst, float3(v2.nx, v2.ny, v2.nz));
        float3 world_n = wn0 * bd.b.x + wn1 * bd.b.y + wn2 * bd.b.z;
        float3 dnx = wn0 * bd.db_dx.x + wn1 * bd.db_dx.y + wn2 * bd.db_dx.z;
        float3 dny = wn0 * bd.db_dy.x + wn1 * bd.db_dy.y + wn2 * bd.db_dy.z;

        float2 uv0 = float2(v0.u, v0.v), uv1 = float2(v1.u, v1.v), uv2_v = float2(v2.u, v2.v);
        float2 uv = uv0 * bd.b.x + uv1 * bd.b.y + uv2_v * bd.b.z;
        float2 duvx = uv0 * bd.db_dx.x + uv1 * bd.db_dx.y + uv2_v * bd.db_dx.z;
        float2 duvy = uv0 * bd.db_dy.x + uv1 * bd.db_dy.y + uv2_v * bd.db_dy.z;

        float3 prev_world = pw0.xyz * bd.b.x + pw1.xyz * bd.b.y + pw2.xyz * bd.b.z;
        float4 curr_clip = mul_col(scene.unjittered_vp, float4(world_pos, 1.0));
        float4 prev_clip = mul_col(scene.prev_unjittered_vp, float4(prev_world, 1.0));
        float4 mat_info = float4(inst.color_emissive.w, inst.mat_meta.x, inst.mat_meta.y, inst.mat_meta.z);
        float foot_h = world_pos.y - inst.m3.y;

        res = eval_pbr_std_core(
            mid, float4(frag_xy, 0.0, 1.0), world_pos, dpx, dpy, world_n, dnx, dny,
            uv, duvx, duvy, inst.color_emissive.xyz, mat_info, inst.mat_meta.w,
            curr_clip, prev_clip, foot_h);
    }

    if (!res.discarded) {
        uav_hdr[dtid.xy]      = res.hdr;
        uav_motion[dtid.xy]   = res.mv;
        uav_reactive[dtid.xy] = res.reactive;
        uav_gbuf_nrm[dtid.xy] = res.gbuf_nrm;
    }
}

uint3 vbuffer_tile_pixel(uint group, uint3 tid) {
    uint tile = vbuf_tiles[group];
    return uint3(uint2(tile & 0xFFFFu, tile >> 16u) * 8u + tid.xy, 0u);
}

[numthreads(8, 8, 1)]
void cs_vbuffer_shade_terrain(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
    shade_vbuffer_pixel(vbuffer_tile_pixel(gid.x, tid), true);
}

[numthreads(8, 8, 1)]
void cs_vbuffer_shade_tiled(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
    shade_vbuffer_pixel(vbuffer_tile_pixel(gid.x, tid), false);
}

[numthreads(8, 8, 1)]
void cs_vbuffer_shade(uint3 dtid : SV_DispatchThreadID) {
    shade_vbuffer_pixel(dtid, false);
}
