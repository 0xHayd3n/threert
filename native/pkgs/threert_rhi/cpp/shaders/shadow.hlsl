// Pass 2: 3-Cascade 2048x2048x3 Directional CSM Shadow Depth Passes (Rigid + Skinned + Extended PBR)
#include "common.hlsli"

cbuffer ShadowPassCB : register(b0) {
    Mat4Cols light_vp;
    float4 time_sec;
};

struct DrawPush {
    uint draw_mesh_id;
};
#ifdef __spirv__
[[vk::push_constant]] DrawPush draw_push;
#else
ConstantBuffer<DrawPush> draw_push : register(b1);
#endif

StructuredBuffer<InstanceData> instances : register(t0);
StructuredBuffer<Mat4Cols> skin_mats : register(t1);
StructuredBuffer<DrawMeta> draw_metas : register(t2);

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

float4 vs_shadow(VertIn v, uint iid : SV_InstanceID) : SV_Position {
    DrawMeta dm = draw_metas[draw_push.draw_mesh_id];
    InstanceData inst = instances[dm.mesh_offset + iid];
    Mat4Cols model = { inst.m0, inst.m1, inst.m2, inst.m3 };
    float4 world = mul_col(model, float4(v.pos, 1.0));
    return mul_col(light_vp, world);
}

float4 vs_shadow_skinned(SkinnedVertIn v, uint iid : SV_InstanceID) : SV_Position {
    DrawMeta dm = draw_metas[draw_push.draw_mesh_id];
    InstanceData inst = instances[dm.mesh_offset + iid];
    uint sb = resolve_instance_skin_base(inst, dm);
    Mat4Cols skin_m = blend_skin4(
        skin_mats[sb + min(v.joints.x, 127u)], v.weights.x,
        skin_mats[sb + min(v.joints.y, 127u)], v.weights.y,
        skin_mats[sb + min(v.joints.z, 127u)], v.weights.z,
        skin_mats[sb + min(v.joints.w, 127u)], v.weights.w
    );
    float3 local_p = mul_col(skin_m, float4(v.pos, 1.0)).xyz;
    Mat4Cols model = { inst.m0, inst.m1, inst.m2, inst.m3 };
    float4 world = mul_col(model, float4(local_p, 1.0));
    return mul_col(light_vp, world);
}

float4 vs_shadow_pbr(PbrVertIn v, uint iid : SV_InstanceID) : SV_Position {
    DrawMeta dm = draw_metas[draw_push.draw_mesh_id];
    InstanceData inst = instances[dm.mesh_offset + iid];
    Mat4Cols model = { inst.m0, inst.m1, inst.m2, inst.m3 };
    float4 world = mul_col(model, float4(v.pos, 1.0));
    if ((dm.pbr_flags & 512u) != 0u) {
        float sway_h = max(v.pos.y, 0.0) * 0.065;
        float ph = time_sec.x * 1.85 + world.x * 0.32 + world.z * 0.25;
        world.x += sin(ph) * sway_h;
        world.z += cos(ph * 0.82 + 1.1) * sway_h * 0.72;
    }
    return mul_col(light_vp, world);
}
