// Three-Rattle Native RHI — Phase 14 GPU TLAS Instance Descriptor Builder (SM 6.6)
// Dual-compiled via DXC (-WX -O3) to DXIL (D3D12) and Vulkan 1.3 SPIR-V.
// Writes exact 64-byte D3D12_RAYTRACING_INSTANCE_DESC / VkAccelerationStructureInstanceKHR directly
// from GPU-resident InstanceData + BLAS GPU virtual addresses with GPU distance pruning.
#include "common.hlsli"

struct GpuBlasMeta {
    uint  blas_va_lo;
    uint  blas_va_hi;
    float bound_radius;
    uint  pbr_flags;
};

struct GpuTlasInstanceDesc {
    float4 row0;
    float4 row1;
    float4 row2;
    uint   id_and_mask;       // bits 0..23 = InstanceID, bits 24..31 = InstanceMask (0xFF active, 0x00 pruned)
    uint   contrib_and_flags; // bits 0..23 = HitGroupContrib (0), bits 24..31 = Flags (0x04 = FORCE_OPAQUE)
    uint   blas_va_lo;
    uint   blas_va_hi;
};

struct TlasBuildPush {
    float4 cam_pos_prune; // xyz = camera world pos, w = effective prune distance (0 = disabled)
    uint   instance_count;
    uint   max_meshes;
    uint   flags;         // bit0 = do_prune
    uint   pad0;
};
#ifdef __spirv__
[[vk::push_constant]] TlasBuildPush tlas_push;
#else
ConstantBuffer<TlasBuildPush> tlas_push : register(b0);
#endif

StructuredBuffer<InstanceData>          instances_in   : register(t0);
StructuredBuffer<GpuBlasMeta>           blas_metas_in  : register(t1);
RWStructuredBuffer<GpuTlasInstanceDesc> tlas_descs_out : register(u0);
RWStructuredBuffer<uint>                tlas_stats_out : register(u1); // [0] = pruned_count, [1] = active_count

static const uint kTerrainFlag = 4u;

[numthreads(64, 1, 1)]
void cs_tlas_build(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    if (idx >= tlas_push.instance_count) return;

    InstanceData inst = instances_in[idx];
    uint mid = min(uint(max(inst.mat_meta.z, 0.0) + 0.5), max(tlas_push.max_meshes, 1u) - 1u);
    GpuBlasMeta bm = blas_metas_in[mid];

    GpuTlasInstanceDesc d;
    d.row0 = float4(inst.m0.x, inst.m1.x, inst.m2.x, inst.m3.x);
    d.row1 = float4(inst.m0.y, inst.m1.y, inst.m2.y, inst.m3.y);
    d.row2 = float4(inst.m0.z, inst.m1.z, inst.m2.z, inst.m3.z);
    d.contrib_and_flags = (4u << 24u); // FORCE_OPAQUE on both D3D12 & Vulkan 1.3

    bool has_blas = (bm.blas_va_lo != 0u || bm.blas_va_hi != 0u);
    bool finite_ok =
        !any(isnan(d.row0)) && !any(isinf(d.row0)) &&
        !any(isnan(d.row1)) && !any(isinf(d.row1)) &&
        !any(isnan(d.row2)) && !any(isinf(d.row2)) &&
        all(abs(d.row0) <= 1e6) && all(abs(d.row1) <= 1e6) && all(abs(d.row2) <= 1e6);

    float energy =
        dot(d.row0.xyz, d.row0.xyz) +
        dot(d.row1.xyz, d.row1.xyz) +
        dot(d.row2.xyz, d.row2.xyz);

    if (!has_blas) {
        d.row0 = float4(0.0, 0.0, 0.0, 0.0);
        d.row1 = float4(0.0, 0.0, 0.0, 0.0);
        d.row2 = float4(0.0, 0.0, 0.0, 0.0);
        d.id_and_mask = 0u;
        d.blas_va_lo = 0u;
        d.blas_va_hi = 0u;
        tlas_descs_out[idx] = d;
        return;
    }

    // DXR 1.1 PerformUpdate spec: NEVER flip AccelerationStructure between NULL (0) and non-NULL during refit.
    // For degenerate/zero-scale instances of a valid BLAS, keep valid blas_va with InstanceMask = 0x00!
    if (!finite_ok || energy <= 1e-8) {
        d.row0 = float4(0.001, 0.0,   0.0,   0.0);
        d.row1 = float4(0.0,   0.001, 0.0,   0.0);
        d.row2 = float4(0.0,   0.0,   0.001, 0.0);
        d.id_and_mask = (idx & 0xFFFFFFu); // InstanceMask = 0x00
        d.blas_va_lo  = bm.blas_va_lo;
        d.blas_va_hi  = bm.blas_va_hi;
        tlas_descs_out[idx] = d;
        return;
    }

    uint mask = 0xFFu;
    if ((tlas_push.flags & 1u) != 0u && tlas_push.cam_pos_prune.w > 1.0 && (bm.pbr_flags & kTerrainFlag) == 0u) {
        float3 delta = inst.m3.xyz - tlas_push.cam_pos_prune.xyz;
        float d2 = dot(delta, delta);
        float s0 = dot(inst.m0.xyz, inst.m0.xyz);
        float s1 = dot(inst.m1.xyz, inst.m1.xyz);
        float s2 = dot(inst.m2.xyz, inst.m2.xyz);
        float max_s = sqrt(max(max(s0, s1), max(s2, 1e-4)));
        float wr = max(bm.bound_radius, 0.5) * max_s;
        float pd = tlas_push.cam_pos_prune.w;
        float pd_near = pd * 0.50;
        float pd_far  = pd * 2.20;
        if ((wr < 1.35 && d2 > pd_near * pd_near) ||
            (wr < 4.20 && d2 > pd * pd) ||
            (wr < 9.00 && d2 > pd_far * pd_far)) {
            mask = 0x00u;
            uint prev_p = 0u;
            InterlockedAdd(tlas_stats_out[0], 1u, prev_p);
        }
    }

    if (mask != 0u) {
        uint prev_a = 0u;
        InterlockedAdd(tlas_stats_out[1], 1u, prev_a);
    }

    // Keeping valid blas_va while toggling InstanceMask (0x00 <-> 0xFF) is 100% legal for DXR PerformUpdate refits!
    d.id_and_mask = (idx & 0xFFFFFFu) | (mask << 24u);
    d.blas_va_lo  = bm.blas_va_lo;
    d.blas_va_hi  = bm.blas_va_hi;
    tlas_descs_out[idx] = d;
}
