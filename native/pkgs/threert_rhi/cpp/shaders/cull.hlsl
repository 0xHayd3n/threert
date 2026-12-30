// Pass 1 & Pass 2: GPU Uncapped Frustum + 2-Pass Conservative Hi-Z Occlusion Culling (SM 6.6)
// Compacts visible instances into mega-buffer DrawIndexedIndirect AND DispatchMeshIndirect args.
#include "common.hlsli"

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

cbuffer SceneCB : register(b0) {
    SceneParams scene;
};

cbuffer CullCB : register(b1) {
    float4 planes[6];
    float4 hiz_params; // x=hiz_w, y=hiz_h, z=hiz_mips, w=use_hiz (0 or 1)
    uint   max_meshes;
    uint   pass_static;            // bit0 = pass_index (0/1), bits[1..31] = static_instance_count
    float  icon_cutoff_px;         // Phase 16: >0 culls small dynamic 3D entities below px diameter
    float  icon_cutoff_max_radius; // Phase 16: max world bound_radius eligible for strategic icon cutoff
};

StructuredBuffer<InstanceData>   instances         : register(t0);
StructuredBuffer<CullMeshMeta>   mesh_metas        : register(t1);
Texture2D<float>                 hiz_tex           : register(t2);
StructuredBuffer<uint>           occluded_in       : register(t3);
StructuredBuffer<uint>           occluded_count_in : register(t4);

RWStructuredBuffer<uint>             visible_indices    : register(u0);
RWStructuredBuffer<IndirectArgs>     indirect           : register(u1);
RWStructuredBuffer<uint>             occluded_out       : register(u2);
RWStructuredBuffer<uint>             occluded_count_out : register(u3);
RWStructuredBuffer<DispatchMeshArgs> meshlet_indirect   : register(u4);

bool test_hiz_occluded(float3 center, float radius, bool use_prev_vp) {
    if (hiz_params.w < 0.5) return false;
    Mat4Cols vp;
    if (use_prev_vp) {
        vp = scene.prev_unjittered_vp;
    } else {
        vp = scene.view_proj;
    }

    float min_u = 1.0, max_u = 0.0;
    float min_v = 1.0, max_v = 0.0;
    float min_z = 1.0;

    [unroll]
    for (uint c = 0u; c < 8u; ++c) {
        float3 corner = center + float3(
            ((c & 1u) != 0u) ? radius : -radius,
            ((c & 2u) != 0u) ? radius : -radius,
            ((c & 4u) != 0u) ? radius : -radius
        );
        float4 clip = mul_col(vp, float4(corner, 1.0));
        // If any AABB corner crosses near plane or behind camera, conservatively keep visible
        if (clip.w <= 0.15) return false;
        float inv_w = 1.0 / clip.w;
        float3 ndc = clip.xyz * inv_w;
        float u = ndc.x * 0.5 + 0.5;
        float v = 0.5 - ndc.y * 0.5;
        min_u = min(min_u, u);
        max_u = max(max_u, u);
        min_v = min(min_v, v);
        max_v = max(max_v, v);
        min_z = min(min_z, ndc.z);
    }

    if (min_z <= 0.0) return false;
    min_u = saturate(min_u);
    max_u = saturate(max_u);
    min_v = saturate(min_v);
    max_v = saturate(max_v);
    if (max_u <= min_u || max_v <= min_v) return false;

    float hiz_w = max(hiz_params.x, 1.0);
    float hiz_h = max(hiz_params.y, 1.0);
    float span = max((max_u - min_u) * hiz_w, (max_v - min_v) * hiz_h);
    uint max_mip = (hiz_params.z > 1.0) ? (uint(hiz_params.z) - 1u) : 0u;
    uint mip = min(uint(ceil(log2(max(span, 1.0)))), max_mip);

    uint mw = max(uint(hiz_w) >> mip, 1u);
    uint mh = max(uint(hiz_h) >> mip, 1u);
    int x0 = clamp(int(floor(min_u * float(mw))), 0, int(mw) - 1);
    int x1 = clamp(int(floor(max_u * float(mw))), 0, int(mw) - 1);
    int y0 = clamp(int(floor(min_v * float(mh))), 0, int(mh) - 1);
    int y1 = clamp(int(floor(max_v * float(mh))), 0, int(mh) - 1);

    float d00 = hiz_tex.Load(int3(x0, y0, int(mip)));
    float d10 = hiz_tex.Load(int3(x1, y0, int(mip)));
    float d01 = hiz_tex.Load(int3(x0, y1, int(mip)));
    float d11 = hiz_tex.Load(int3(x1, y1, int(mip)));
    float hiz_max = max(max(d00, d10), max(d01, d11));

    return (min_z > hiz_max + 0.0005);
}

void emit_visible(uint mid, uint idx, CullMeshMeta cm) {
    if (cm.mesh_offset >= scene.total_instances) return;
    uint capacity = min(cm.bucket_capacity, scene.total_instances - cm.mesh_offset);
    uint local_slot = 0u;
    InterlockedAdd(indirect[mid].instance_count, 1u, local_slot);
    if (local_slot >= capacity) {
        // Clamp indirect draws too: otherwise the draw would read into the next bucket.
        InterlockedMin(indirect[mid].instance_count, capacity);
        return;
    }
    if (cm.meshlet_count > 0u) {
        uint dummy = 0u;
        InterlockedAdd(meshlet_indirect[mid].groups_x, 1u, dummy);
    }
    uint dst = cm.mesh_offset + local_slot;
    visible_indices[dst] = idx;
}

[numthreads(64, 1, 1)]
void cs_cull_indirect(uint3 gid : SV_DispatchThreadID) {
    uint idx = gid.x;
    if (idx >= scene.total_instances) return;

    InstanceData inst = instances[idx];
    uint mid = min(uint(inst.mat_meta.z + 0.5), max(max_meshes, 1u) - 1u);
    CullMeshMeta cm = mesh_metas[mid];

    float3 center = inst.m3.xyz;
    float sx = length(inst.m0.xyz);
    float sy = length(inst.m1.xyz);
    float sz = length(inst.m2.xyz);
    float local_r = max(cm.bound_radius, 1.0);
    float radius = max(sx, max(sy, sz)) * local_r;

    bool vis = true;
    [unroll]
    for (uint p = 0u; p < 6u; ++p) {
        float4 pl = planes[p];
        if (dot(pl.xyz, center) + pl.w < -radius) {
            vis = false;
            break;
        }
    }
    if (!vis) return;

    // Phase 16: Strategic-Zoom Icon Cutoff — skip 3D mesh submission for tiny distant dynamic units
    // when their projected pixel diameter falls below `icon_cutoff_px` (rendered as GPU SDF icons in Pass 6c2).
    const uint static_count = (pass_static >> 1u);
    if (icon_cutoff_px > 0.5 && idx >= static_count && radius <= icon_cutoff_max_radius) {
        float4 clip_c = mul_col(scene.unjittered_vp, float4(center, 1.0));
        if (clip_c.w > 0.15) {
            float proj_y = max(length(float3(scene.unjittered_vp.c0.y, scene.unjittered_vp.c1.y, scene.unjittered_vp.c2.y)), 0.25);
            float vp_h = max(scene.viewport_params.w, scene.viewport_params.y);
            float px_diam = (radius * proj_y * vp_h) / clip_c.w;
            if (px_diam < icon_cutoff_px) {
                return;
            }
        }
    }

    // Conservative Hi-Z test against previous frame's depth pyramid using prev_unjittered_vp (if enabled)
    if (test_hiz_occluded(center, radius, true)) {
        uint occ_slot = 0u;
        InterlockedAdd(occluded_count_out[0], 1u, occ_slot);
        if (occ_slot < scene.total_instances) {
            occluded_out[occ_slot] = idx;
        }
        return;
    }

    emit_visible(mid, idx, cm);
}

[numthreads(64, 1, 1)]
void cs_cull_pass2(uint3 gid : SV_DispatchThreadID) {
    uint occ_total = min(occluded_count_in[0], scene.total_instances);
    if (gid.x >= occ_total) return;

    uint idx = occluded_in[gid.x];
    InstanceData inst = instances[idx];
    uint mid = min(uint(inst.mat_meta.z + 0.5), max(max_meshes, 1u) - 1u);
    CullMeshMeta cm = mesh_metas[mid];

    float3 center = inst.m3.xyz;
    float sx = length(inst.m0.xyz);
    float sy = length(inst.m1.xyz);
    float sz = length(inst.m2.xyz);
    float local_r = max(cm.bound_radius, 1.0);
    float radius = max(sx, max(sy, sz)) * local_r;

    // Re-test against current frame's Hi-Z pyramid; if disoccluded, draw in Pass 2!
    if (!test_hiz_occluded(center, radius, false)) {
        emit_visible(mid, idx, cm);
    }
}
