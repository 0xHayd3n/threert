// Phase 4: 4,096+ Clustered Forward+ Lighting (16 x 9 x 24 Logarithmic 3D Frustum Clusters)
// Enables thousands of simultaneous turbolasers, blasters, ion blasts, explosions & engine lights
// at O(1) per-pixel cost. Dual-compiled via DXC (-WX -O3) to DXIL and Vulkan 1.3 SPIR-V.
#include "common.hlsli"

cbuffer SceneCB : register(b0) {
    SceneParams scene;
};

cbuffer LightingCB : register(b2) {
    LightingParams lp;
};

// ============================================================================
// Pass L1: Build Tight View-Space Frustum Cluster AABBs (3,456 clusters)
// Eliminates diagonal world-space AABB bloat by aligning clusters directly to (cam_right, cam_up, cam_fwd).
// ============================================================================
RWStructuredBuffer<ClusterAabb> cluster_aabbs_out : register(u0);

void extract_camera_basis(out float3 cam_r, out float3 cam_u, out float3 cam_f, out float tan_x, out float tan_y) {
    float4 pc4 = mul_col(scene.inv_view_proj, float4(0.0, 0.0, 1.0, 1.0));
    float4 pr4 = mul_col(scene.inv_view_proj, float4(1.0, 0.0, 1.0, 1.0));
    float4 pu4 = mul_col(scene.inv_view_proj, float4(0.0, 1.0, 1.0, 1.0));
    float3 vc = pc4.xyz / max(abs(pc4.w), 1e-6) - scene.cam_pos.xyz;
    float3 vr = pr4.xyz / max(abs(pr4.w), 1e-6) - scene.cam_pos.xyz;
    float3 vu = pu4.xyz / max(abs(pu4.w), 1e-6) - scene.cam_pos.xyz;

    cam_f = normalize(vc);
    float3 r_perp = vr - cam_f * dot(vr, cam_f);
    float3 u_perp = vu - cam_f * dot(vu, cam_f);
    cam_r = normalize(r_perp);
    cam_u = normalize(u_perp);
    tan_x = abs(dot(vr, cam_r)) / max(abs(dot(vr, cam_f)), 1e-4);
    tan_y = abs(dot(vu, cam_u)) / max(abs(dot(vu, cam_f)), 1e-4);
}

[numthreads(64, 1, 1)]
void cs_cluster_build_aabb(uint3 dtid : SV_DispatchThreadID) {
    uint cid = dtid.x;
    uint total = CLUSTER_X * CLUSTER_Y * CLUSTER_Z;
    if (cid >= total) return;

    uint cx = cid % CLUSTER_X;
    uint cy = (cid / CLUSTER_X) % CLUSTER_Y;
    uint cz = cid / (CLUSTER_X * CLUSTER_Y);

    float3 cam_r, cam_u, cam_f;
    float tan_x, tan_y;
    extract_camera_basis(cam_r, cam_u, cam_f, tan_x, tan_y);

    float z_near = max(lp.cluster_params.x, 0.05);
    float z_far  = max(lp.cluster_params.y, z_near + 1.0);
    float z0 = slice_to_linear_z(float(cz),       z_near, z_far, CLUSTER_Z);
    float z1 = slice_to_linear_z(float(cz + 1u),  z_near, z_far, CLUSTER_Z);

    float x0 = (float(cx)      / float(CLUSTER_X)) * 2.0 - 1.0;
    float x1 = (float(cx + 1u) / float(CLUSTER_X)) * 2.0 - 1.0;
    // Screen Y top-to-bottom -> NDC +1 to -1
    float y0 = 1.0 - (float(cy + 1u) / float(CLUSTER_Y)) * 2.0;
    float y1 = 1.0 - (float(cy)      / float(CLUSTER_Y)) * 2.0;

    float min_vx = min(x0 * z0, x0 * z1) * tan_x;
    float max_vx = max(x1 * z0, x1 * z1) * tan_x;
    float min_vy = min(y0 * z0, y0 * z1) * tan_y;
    float max_vy = max(y1 * z0, y1 * z1) * tan_y;

    ClusterAabb box;
    box.min_xyz = float4(min_vx, min_vy, z0, 0.0);
    box.max_xyz = float4(max_vx, max_vy, z1, 0.0);
    cluster_aabbs_out[cid] = box;
}

// ============================================================================
// Pass L2: Parallel 128-Thread View-Space Batched Light-to-Cluster Culling (up to 4,096 lights!)
// Dispatched with (CLUSTER_X * CLUSTER_Y * CLUSTER_Z, 1, 1) groups of 128 threads
// ============================================================================
StructuredBuffer<PointLight>  cull_lights_in  : register(t0);
StructuredBuffer<ClusterAabb> cull_aabbs_in   : register(t1);
RWStructuredBuffer<uint2>     cluster_grid_u  : register(u1); // x = base offset, y = light count
RWStructuredBuffer<uint>      cluster_idx_u   : register(u2);

groupshared float4 s_batch[128]; // xyz = view-space pos, w = radius
groupshared float3 s_cam_r;
groupshared float3 s_cam_u;
groupshared float3 s_cam_f;
groupshared uint   s_count;

[numthreads(128, 1, 1)]
void cs_cluster_cull_lights(uint3 gid : SV_GroupID, uint gtid : SV_GroupIndex) {
    uint cid = gid.x;
    uint total = CLUSTER_X * CLUSTER_Y * CLUSTER_Z;
    if (cid >= total) return;

    if (gtid == 0u) {
        s_count = 0u;
        float3 cr, cu, cf;
        float tx, ty;
        extract_camera_basis(cr, cu, cf, tx, ty);
        s_cam_r = cr;
        s_cam_u = cu;
        s_cam_f = cf;
    }
    GroupMemoryBarrierWithGroupSync();

    ClusterAabb box = cull_aabbs_in[cid];
    uint lc = min(scene.light_count, 4096u);
    uint base_off = cid * CLUSTER_MAX_LIGHTS;

    for (uint b = 0u; b < lc; b += 128u) {
        uint li = b + gtid;
        if (li < lc) {
            PointLight pl = cull_lights_in[li];
            float4 pr = pl.pos_radius;
            float3 rel = pr.xyz - scene.cam_pos.xyz;
            float eff_r = (pl.color_intensity.w > 0.0) ? pr.w : -1.0;
            s_batch[gtid] = float4(dot(rel, s_cam_r), dot(rel, s_cam_u), dot(rel, s_cam_f), eff_r);
        }
        GroupMemoryBarrierWithGroupSync();

        uint batch_n = min(128u, lc - b);
        if (gtid < batch_n) {
            float4 vp_r = s_batch[gtid];
            float r = vp_r.w;
            if (r > 0.001 && vp_r.z + r >= box.min_xyz.z && vp_r.z - r <= box.max_xyz.z) {
                float3 p = vp_r.xyz;
                float3 clamped = clamp(p, box.min_xyz.xyz, box.max_xyz.xyz);
                float3 diff = p - clamped;
                if (dot(diff, diff) <= r * r) {
                    uint dst = 0u;
                    InterlockedAdd(s_count, 1u, dst);
                    if (dst < CLUSTER_MAX_LIGHTS) {
                        cluster_idx_u[base_off + dst] = b + gtid;
                    }
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (gtid == 0u) {
        cluster_grid_u[cid] = uint2(base_off, min(s_count, CLUSTER_MAX_LIGHTS));
    }
}
