// Phase 5: Compute Vertex Skinning for Dynamic DXR 1.1 / Vulkan RT Skinned BLAS Refit
// Dual-compiled via DXC (-WX -O3) to DXIL and Vulkan 1.3 SPIR-V.
#include "common.hlsli"

struct SkinnedVertexRaw {
    float3 pos;
    float3 normal;
    float2 uv;
    uint4  joints;
    float4 weights;
};

struct RtSkinPush {
    uint base_vertex;
    uint vertex_count;
    uint skin_base;
    uint dst_offset;
};
#ifdef __spirv__
[[vk::push_constant]] RtSkinPush skin_push;
#else
ConstantBuffer<RtSkinPush> skin_push : register(b0);
#endif

StructuredBuffer<SkinnedVertexRaw> mega_skinned_vb : register(t0);
StructuredBuffer<Mat4Cols>         skin_mats       : register(t1);
RWStructuredBuffer<float3>         rt_posed_pos    : register(u0);

[numthreads(64, 1, 1)]
void cs_rt_skin_verts(uint3 dtid : SV_DispatchThreadID) {
    uint vi = dtid.x;
    if (vi >= skin_push.vertex_count) return;

    SkinnedVertexRaw v = mega_skinned_vb[skin_push.base_vertex + vi];
    uint sb = min(skin_push.skin_base, (2048u - 1u) * 128u);
    float wsum = v.weights.x + v.weights.y + v.weights.z + v.weights.w;
    Mat4Cols m = blend_skin4(
        skin_mats[sb + min(v.joints.x, 127u)], v.weights.x,
        skin_mats[sb + min(v.joints.y, 127u)], v.weights.y,
        skin_mats[sb + min(v.joints.z, 127u)], v.weights.z,
        skin_mats[sb + min(v.joints.w, 127u)], v.weights.w
    );
    float3 safe_v = all(isfinite(v.pos)) ? clamp(v.pos, -1e3.xxx, 1e3.xxx) : float3(0.0, 0.0, 0.0);
    float m_energy = dot(m.c0.xyz, m.c0.xyz) + dot(m.c1.xyz, m.c1.xyz) + dot(m.c2.xyz, m.c2.xyz);
    float3 posed = safe_v;
    if (wsum > 0.01 && isfinite(m_energy) && m_energy > 0.01 && m_energy < 1e4) {
        float3 cand = mul_col(m, float4(safe_v, 1.0)).xyz;
        float3 delta = cand - safe_v;
        if (all(isfinite(cand)) && dot(delta, delta) <= 2500.0) {
            posed = cand;
        }
    }
    rt_posed_pos[skin_push.dst_offset + vi] = posed;
}
