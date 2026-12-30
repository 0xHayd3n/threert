// Phase 4: 4,096+ Clustered Forward+ Lighting (16 x 9 x 24 Logarithmic 3D Frustum Clusters)
// Enables thousands of simultaneous plasma beams, projectiles, ion blasts, explosions & engine lights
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
StructuredBuffer<PointLight>  cull_lights_in      : register(t0);
StructuredBuffer<ClusterAabb> cull_aabbs_in       : register(t1);
StructuredBuffer<uint>        cull_light_count_in : register(t2);
RWStructuredBuffer<uint2>     cluster_grid_u      : register(u1); // x = base offset, y = light count
RWStructuredBuffer<uint>      cluster_idx_u       : register(u2);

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
    uint lc = min(max(scene.light_count, cull_light_count_in[0]), 4096u);
    uint base_off = cid * CLUSTER_MAX_LIGHTS;

    for (uint b = 0u; b < lc; b += 128u) {
        uint li = b + gtid;
        if (li < lc) {
            PointLight pl = cull_lights_in[li];
            float4 pr = pl.pos_radius;
            float3 rel = pr.xyz - scene.cam_pos.xyz;
            float vz = dot(rel, s_cam_f);
            float eff_r = (pl.color_intensity.w > 0.0) ? pr.w : -1.0;
            // Under dense light swarms (>512 active lights), prune distant dim micro-lights so clusters stay crisp
            if (lc > 512u && eff_r > 0.001 && vz > 1.0) {
                float energy = pl.color_intensity.w * eff_r * eff_r / (vz * vz);
                if (energy < 0.0015) eff_r = -1.0;
            }
            s_batch[gtid] = float4(dot(rel, s_cam_r), dot(rel, s_cam_u), vz, eff_r);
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

// ============================================================================
// Pass L3 (Phase 13): Parallel 128-Thread View-Space Deferred Battle-Scar Culling
// Bins up to 1,024 active BattleScarData spheres into the exact same 16x9x24 3D frustum clusters
// so per-pixel shading tests O(0..4) scars instead of brute-forcing 1,024 per pixel!
// ============================================================================
StructuredBuffer<BattleScarData> cull_scars_in : register(t0);

[numthreads(128, 1, 1)]
void cs_cluster_cull_scars(uint3 gid : SV_GroupID, uint gtid : SV_GroupIndex) {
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
    uint sc = min(uint(scene.phase7_scars.x + 0.5), 1024u);
    uint base_off = cid * CLUSTER_MAX_SCARS;
    float fov_y = max(scene.camera_params.z, 0.15);
    float proj_scale = max(scene.viewport_params.y, 180.0) * 0.5 / max(tan(fov_y * 0.5), 0.05);

    for (uint b = 0u; b < sc; b += 128u) {
        uint si = b + gtid;
        if (si < sc) {
            BattleScarData sd = cull_scars_in[si];
            float r = sd.pos_radius.w;
            float3 rel = sd.pos_radius.xyz - scene.cam_pos.xyz;
            float vz = dot(rel, s_cam_f);
            float eff_r = (r > 0.05) ? r : -1.0;
            // Prune sub-pixel distant scars (<0.65 px projected radius) early
            if (eff_r > 0.05 && vz > eff_r + 1.0 && (eff_r / vz) * proj_scale < 0.65) {
                eff_r = -1.0;
            }
            s_batch[gtid] = float4(dot(rel, s_cam_r), dot(rel, s_cam_u), vz, eff_r);
        }
        GroupMemoryBarrierWithGroupSync();

        uint batch_n = min(128u, sc - b);
        if (gtid < batch_n) {
            float4 vp_r = s_batch[gtid];
            float r = vp_r.w;
            if (r > 0.05 && vp_r.z + r >= box.min_xyz.z && vp_r.z - r <= box.max_xyz.z) {
                float3 p = vp_r.xyz;
                float3 clamped = clamp(p, box.min_xyz.xyz, box.max_xyz.xyz);
                float3 diff = p - clamped;
                if (dot(diff, diff) <= r * r) {
                    uint dst = 0u;
                    InterlockedAdd(s_count, 1u, dst);
                    if (dst < CLUSTER_MAX_SCARS) {
                        cluster_idx_u[base_off + dst] = b + gtid;
                    }
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (gtid == 0u) {
        cluster_grid_u[cid] = uint2(base_off, min(s_count, CLUSTER_MAX_SCARS));
    }
}

// ============================================================================
// Pass L0 (Phase 14): Zero-CPU GPU Bolt & Explosion Point Light Emitter
// Scans GPU-resident VfxInstance buffer (beams, impacts, shields, explosions)
// and appends clustered dynamic point lights directly into sc.lights_buf!
// ============================================================================
struct BoltLightPush {
    uint vfx_count;
    uint base_light_count;
    uint max_bolt_lights;
    uint max_total_lights;
};
#ifdef __spirv__
[[vk::push_constant]] BoltLightPush bolt_push;
#else
ConstantBuffer<BoltLightPush> bolt_push : register(b1);
#endif

StructuredBuffer<VfxInstance>  bolt_vfx_in          : register(t3);
RWStructuredBuffer<PointLight> bolt_lights_out      : register(u3);
RWStructuredBuffer<uint>       bolt_light_count_out : register(u4); // [0] = total_lights, [1] = gpu_bolts_emitted

[numthreads(64, 1, 1)]
void cs_emit_bolt_lights(uint3 dtid : SV_DispatchThreadID) {
    uint i = dtid.x;
    if (i >= bolt_push.vfx_count) return;

    VfxInstance v = bolt_vfx_in[i];
    uint kind = uint(max(v.p1_kind.w, 0.0) + 0.5);
    float raw_i = v.color_intensity.w;
    if (raw_i <= 0.25) return;

    // Luminous combat emitters: 0=BEAM, 1=GLOW/FLASH, 3=SHIELD_RIPPLE, 4=EXPLOSION, 7=SHOCKWAVE
    bool is_beam  = (kind == 0u);
    bool is_blast = (kind == 4u || kind == 7u);
    bool is_flash = (kind == 1u || kind == 3u);
    if (!is_beam && !is_blast && !is_flash) return;

    float3 mid = is_beam ? (0.5 * (v.p0_rad.xyz + v.p1_kind.xyz)) : v.p0_rad.xyz;
    float base_r = max(v.p0_rad.w, 0.25);

    // Space / Orbital scenes (TR_RHI_FEAT_SPACE_SKY=32u | TR_RHI_FEAT_LOW_ORBIT=256u) operate at
    // ~10x larger world/camera distances than ground terrain, so scale light radius and energy threshold.
    bool is_space = (scene.feature_flags & (32u | 256u)) != 0u;
    float radius = 16.0;
    float power  = raw_i;
    if (is_space) {
        if (is_beam) {
            radius = clamp(max(base_r * 22.0, 95.0), 80.0, 180.0);
            power  = clamp(raw_i * 1.45, 1.20, 6.50);
        } else if (is_blast) {
            radius = clamp(max(base_r * 6.5, 130.0), 110.0, 280.0);
            power  = clamp(raw_i * 2.10, 1.80, 9.00);
        } else {
            // Only promote bright flashes/shield impacts (skip dim engine plumes/dust halos)
            if (raw_i < 0.85 || base_r < 3.5) return;
            radius = clamp(base_r * 5.0, 60.0, 140.0);
            power  = clamp(raw_i * 1.00, 0.90, 4.20);
        }
    } else {
        if (is_beam) {
            radius = clamp(max(base_r * 7.5, 16.0), 14.0, 48.0);
            power  = clamp(raw_i * 1.10, 0.35, 3.60);
        } else if (is_blast) {
            radius = clamp(max(base_r * 4.0, 24.0), 22.0, 96.0);
            power  = clamp(raw_i * 1.55, 0.55, 5.80);
        } else {
            // Only promote bright flashes/shield arcs (avoid flooding clusters with faint sprite halos)
            if (raw_i < 0.85 || base_r < 2.2) return;
            radius = clamp(base_r * 3.2, 12.0, 42.0);
            power  = clamp(raw_i * 0.72, 0.30, 2.40);
        }
    }

    // Distance-energy priority culling so the cap concentrates on bright combat emitters in view
    float3 rel = mid - scene.cam_pos.xyz;
    float d2 = max(dot(rel, rel), 4.0);
    float energy = power * radius * radius / d2;
    float min_energy = is_space ? 0.00025 : 0.0018;
    if (energy < min_energy) return;

    uint slot = 0u;
    InterlockedAdd(bolt_light_count_out[1], 1u, slot);
    if (slot >= bolt_push.max_bolt_lights) return;

    uint dst = bolt_push.base_light_count + slot;
    if (dst >= bolt_push.max_total_lights) return;

    PointLight pl;
    pl.pos_radius = float4(mid, radius);
    pl.color_intensity = float4(saturate(v.color_intensity.rgb * 1.15), power);
    bolt_lights_out[dst] = pl;

    uint prev_max = 0u;
    InterlockedMax(bolt_light_count_out[0], dst + 1u, prev_max);
}
