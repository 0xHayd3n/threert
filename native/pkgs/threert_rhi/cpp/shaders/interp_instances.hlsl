// Three-Rattle Native RHI — Phase 14 GPU Pose Interpolation & GPU Indirect Reset (SM 6.6)
// Dual-compiled via DXC (-WX -O3) to DXIL (D3D12) and Vulkan 1.3 SPIR-V.
// Zero game-specific logic: purely generic TRS pose-snapshot interpolation & indirect arg reset.
#include "common.hlsli"

struct PoseSample {
    float3 pos;
    uint   mesh_slot;
    float4 quat;
    float3 scale;
    uint   flags_skin;
    uint   color_rgba8;
    float  emissive;
    float  metallic;
    float  roughness;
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

struct IndirectArgs {
    uint index_count;
    uint instance_count;
    uint first_index;
    int  base_vertex;
    uint first_instance;
};

struct DispatchMeshArgs {
    uint groups_x;
    uint groups_y;
    uint groups_z;
};

struct Phase14Push {
    uint  count;
    uint  dst_offset;
    float alpha_curr;
    float alpha_prev;
    uint  flags;       // bit0 = reset_prev_to_curr
    uint  max_meshes;
    uint  clear_pass2;
    uint  pad0;
};
#ifdef __spirv__
[[vk::push_constant]] Phase14Push p14_push;
#else
ConstantBuffer<Phase14Push> p14_push : register(b0);
#endif

StructuredBuffer<PoseSample>   pose_prev_in     : register(t0);
StructuredBuffer<PoseSample>   pose_curr_in     : register(t1);
StructuredBuffer<CullMeshMeta> reset_metas_in   : register(t2);

RWStructuredBuffer<InstanceData>     instances_out           : register(u0);
RWStructuredBuffer<Mat4Cols>         prev_models_out         : register(u1);
RWStructuredBuffer<IndirectArgs>     indirect_out            : register(u2);
RWStructuredBuffer<DispatchMeshArgs> meshlet_indirect_out    : register(u3);
RWStructuredBuffer<IndirectArgs>     indirect_pass2_out      : register(u4);
RWStructuredBuffer<DispatchMeshArgs> meshlet_indirect_p2_out : register(u5);
RWStructuredBuffer<uint>             occluded_count_out      : register(u6);

Mat4Cols compose_trs_col(float3 pos, float4 q_in, float3 sc) {
    float len_sq = dot(q_in, q_in);
    float4 q = (len_sq > 1e-8) ? (q_in * rsqrt(len_sq)) : float4(0.0, 0.0, 0.0, 1.0);
    float x2 = q.x + q.x;
    float y2 = q.y + q.y;
    float z2 = q.z + q.z;
    float xx = q.x * x2;
    float xy = q.x * y2;
    float xz = q.x * z2;
    float yy = q.y * y2;
    float yz = q.y * z2;
    float zz = q.z * z2;
    float wx = q.w * x2;
    float wy = q.w * y2;
    float wz = q.w * z2;

    Mat4Cols m;
    m.c0 = float4((1.0 - (yy + zz)) * sc.x, (xy + wz) * sc.x,         (xz - wy) * sc.x,         0.0);
    m.c1 = float4((xy - wz) * sc.y,         (1.0 - (xx + zz)) * sc.y, (yz + wx) * sc.y,         0.0);
    m.c2 = float4((xz + wy) * sc.z,         (yz - wx) * sc.z,         (1.0 - (xx + yy)) * sc.z, 0.0);
    m.c3 = float4(pos.x,                    pos.y,                    pos.z,                    1.0);
    return m;
}

[numthreads(64, 1, 1)]
void cs_interp_instances(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    if (idx >= p14_push.count) return;

    PoseSample p0 = pose_prev_in[idx];
    PoseSample p1 = pose_curr_in[idx];

    float4 q0 = p0.quat;
    float4 q1 = p1.quat;
    if (dot(q0, q1) < 0.0) {
        q1 = -q1;
    }

    float ac = saturate(p14_push.alpha_curr);
    float ap = ((p14_push.flags & 1u) != 0u) ? ac : saturate(p14_push.alpha_prev);

    float3 pos_c = lerp(p0.pos, p1.pos, ac);
    float4 q_c   = lerp(q0, q1, ac);
    float3 sc_c  = lerp(p0.scale, p1.scale, ac);
    Mat4Cols mc  = compose_trs_col(pos_c, q_c, sc_c);

    float3 pos_p = lerp(p0.pos, p1.pos, ap);
    float4 q_p   = lerp(q0, q1, ap);
    float3 sc_p  = lerp(p0.scale, p1.scale, ap);
    Mat4Cols mp  = compose_trs_col(pos_p, q_p, sc_p);

    float4 tint = unpack_rgba8_unorm(p1.color_rgba8);

    InstanceData inst;
    inst.m0 = mc.c0;
    inst.m1 = mc.c1;
    inst.m2 = mc.c2;
    inst.m3 = mc.c3;
    inst.color_emissive = float4(tint.rgb, p1.emissive);
    inst.mat_meta = float4(p1.metallic, p1.roughness, float(p1.mesh_slot), float(p1.flags_skin));

    uint out_idx = p14_push.dst_offset + idx;
    instances_out[out_idx]   = inst;
    prev_models_out[out_idx] = mp;
}

[numthreads(64, 1, 1)]
void cs_reset_indirect(uint3 dtid : SV_DispatchThreadID) {
    uint m = dtid.x;
    if (m == 0u && p14_push.clear_pass2 != 0u) {
        occluded_count_out[0] = 0u;
    }
    if (m >= p14_push.max_meshes) return;

    CullMeshMeta cm = reset_metas_in[m];

    IndirectArgs ia;
    ia.index_count    = cm.index_count;
    ia.instance_count = 0u;
    ia.first_index    = cm.first_index;
    ia.base_vertex    = int(cm.base_vertex);
    ia.first_instance = 0u;

    DispatchMeshArgs dma;
    dma.groups_x = 0u;
    dma.groups_y = (cm.meshlet_count > 0u) ? ((cm.meshlet_count + 31u) / 32u) : 1u;
    dma.groups_z = 1u;

    indirect_out[m]         = ia;
    meshlet_indirect_out[m] = dma;

    if (p14_push.clear_pass2 != 0u) {
        indirect_pass2_out[m]      = ia;
        meshlet_indirect_p2_out[m] = dma;
    }
}
