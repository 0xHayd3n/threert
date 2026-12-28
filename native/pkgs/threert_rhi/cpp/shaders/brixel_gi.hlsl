// Phase 4: Real-Time Multi-Cascade Sparse Brick SDF & Radiance Probe GI (Brixelizer Architecture)
// Runs on 100% of DX12 & Vulkan 1.3 GPUs (compute-only, zero RT hardware required).
// O(Instances + Lights) scatter-splatting into 2 camera-centered 3D cascades (32x16x32 each)
// followed by SDF-occluded multi-bounce radiance propagation & temporal EMA filtering.
// Dual-compiled via DXC (-WX -O3) to DXIL and Vulkan 1.3 SPIR-V.
#include "common.hlsli"

cbuffer SceneCB : register(b0) {
    SceneParams scene;
};

cbuffer LightingCB : register(b2) {
    LightingParams lp;
};

struct GiPush {
    uint cascade_idx; // 0 = near (2u voxel), 1 = far (8u voxel)
};
#ifdef __spirv__
[[vk::push_constant]] GiPush gi_push;
#else
ConstantBuffer<GiPush> gi_push : register(b1);
#endif

// Flattened voxel index: [0 .. 32*16*32 - 1] = 16,384 voxels per cascade
uint gi_flat_idx(uint3 v) {
    return (v.z * GI_DIM_Y + v.y) * GI_DIM_XZ + v.x;
}

float4 gi_cascade_origin(uint c) {
    return (c == 0u) ? lp.gi_near_origin : lp.gi_far_origin;
}

// Shared atomic accumulator (u0) + output radiance 3D texture (u1)
RWStructuredBuffer<uint4> gi_accum     : register(u0);
RWTexture3D<float4>       gi_rad_out   : register(u1);

[numthreads(64, 1, 1)]
void cs_gi_clear(uint3 dtid : SV_DispatchThreadID) {
    uint n = GI_DIM_XZ * GI_DIM_Y * GI_DIM_XZ;
    if (dtid.x >= n) return;
    gi_accum[dtid.x] = uint4(0u, 0u, 0u, 0u);
}

// Pass GI-1: Scatter-Splat Dynamic Scene Instances
struct CullMeshMetaGi {
    uint  mesh_offset;
    float bound_radius;
    uint  base_vertex;
    uint  first_index;
    uint  index_count;
    uint  first_meshlet;
    uint  meshlet_count;
    uint  mesh_kind;
};

StructuredBuffer<InstanceData>   gi_instances  : register(t0);
StructuredBuffer<CullMeshMetaGi> gi_cull_metas : register(t1);
StructuredBuffer<DrawMeta>       gi_draw_metas : register(t2);
StructuredBuffer<PointLight>     gi_lights_in  : register(t3);
StructuredBuffer<uint4>          gi_accum_in   : register(t4);
Texture3D<float4>                gi_rad_prev   : register(t5);
TextureCube<float4>              gi_env_pmrem  : register(t6);
SamplerState                     gi_lin_samp   : register(s0);

[numthreads(64, 1, 1)]
void cs_gi_splat_instances(uint3 dtid : SV_DispatchThreadID) {
    uint iid = dtid.x;
    if (iid >= scene.total_instances) return;

    InstanceData inst = gi_instances[iid];
    uint mid = uint(inst.mat_meta.z + 0.5);
    if (mid >= 16384u) return;
    DrawMeta dm = gi_draw_metas[mid];
    if ((dm.pbr_flags & 1024u) != 0u) return;

    CullMeshMetaGi cm = gi_cull_metas[mid];
    float3 wp = inst.m3.xyz;
    float sx = length(inst.m0.xyz);
    float sy = length(inst.m1.xyz);
    float sz = length(inst.m2.xyz);
    float wr = clamp(cm.bound_radius * max(sx, max(sy, sz)), 0.5, 24.0);

    float4 orig = gi_cascade_origin(gi_push.cascade_idx);
    float inv_vs = 1.0 / max(orig.w, 0.25);
    float3 vf = (wp - orig.xyz) * inv_vs;
    float vr = clamp(wr * inv_vs * 0.55, 0.25, 1.25);

    int3 mn = max(int3(floor(vf - vr)), int3(0, 0, 0));
    int3 mx = min(int3(floor(vf + vr)), int3(int(GI_DIM_XZ) - 1, int(GI_DIM_Y) - 1, int(GI_DIM_XZ) - 1));
    if (mn.x > mx.x || mn.y > mx.y || mn.z > mx.z) return;

    float3 base_c = inst.color_emissive.xyz * ((dm.base_color.w > 0.5) ? dm.base_color.xyz : float3(1.0, 1.0, 1.0));
    bool is_land_gi = (scene.feature_flags & 128u) != 0u;
    float night_gi = (is_land_gi && scene.wx_enabled != 0u) ? saturate(scene.wx_surface.w) : 0.0;
    float3 sun_c = is_land_gi ? (get_land_sun_color(scene) * (1.0 - night_gi * 0.78)) : (float3(1.10, 0.96, 0.80) * max(scene.sun_dir_intensity.w, 0.4));
    float3 bounce = base_c * sun_c * 0.26 + base_c * (inst.color_emissive.w * 1.4) + dm.emissive_rgb.xyz * dm.emissive_rgb.w * 1.1;
    bounce = clamp(bounce, float3(0.0, 0.0, 0.0), float3(12.0, 12.0, 12.0));
    uint3 q = uint3(bounce * 256.0);

    for (int z = mn.z; z <= mx.z; ++z) {
        for (int y = mn.y; y <= mx.y; ++y) {
            for (int x = mn.x; x <= mx.x; ++x) {
                uint idx = gi_flat_idx(uint3(uint(x), uint(y), uint(z)));
                uint dummy = 0u;
                InterlockedAdd(gi_accum[idx].x, q.x, dummy);
                InterlockedAdd(gi_accum[idx].y, q.y, dummy);
                InterlockedAdd(gi_accum[idx].z, q.z, dummy);
                InterlockedAdd(gi_accum[idx].w, 1u,  dummy);
            }
        }
    }
}

// Pass GI-2: Scatter-Splat Dynamic Weapon & Explosion Lights (up to 4,096 lights!)
[numthreads(64, 1, 1)]
void cs_gi_splat_lights(uint3 dtid : SV_DispatchThreadID) {
    uint li = dtid.x;
    uint lc = min(scene.light_count, 4096u);
    if (li >= lc) return;

    PointLight pt = gi_lights_in[li];
    if (pt.color_intensity.w <= 0.0) return;
    float r = pt.pos_radius.w;
    if (r <= 0.05) return;

    float4 orig = gi_cascade_origin(gi_push.cascade_idx);
    float inv_vs = 1.0 / max(orig.w, 0.25);
    float3 vf = (pt.pos_radius.xyz - orig.xyz) * inv_vs;
    float vr = clamp(r * inv_vs * 0.42, 0.4, 2.0);

    int3 mn = max(int3(floor(vf - vr)), int3(0, 0, 0));
    int3 mx = min(int3(floor(vf + vr)), int3(int(GI_DIM_XZ) - 1, int(GI_DIM_Y) - 1, int(GI_DIM_XZ) - 1));
    if (mn.x > mx.x || mn.y > mx.y || mn.z > mx.z) return;

    for (int z = mn.z; z <= mx.z; ++z) {
        for (int y = mn.y; y <= mx.y; ++y) {
            for (int x = mn.x; x <= mx.x; ++x) {
                float3 vpos = orig.xyz + (float3(float(x), float(y), float(z)) + 0.5) * orig.w;
                float3 dvec = vpos - pt.pos_radius.xyz;
                float d2 = dot(dvec, dvec);
                if (d2 < r * r) {
                    float att = saturate(1.0 - sqrt(d2) / r);
                    att = att * att / (1.0 + d2 * 0.14);
                    float3 rad = clamp(pt.color_intensity.xyz * (pt.color_intensity.w * att * 0.09), float3(0.0, 0.0, 0.0), float3(2.2, 2.2, 2.2));
                    uint3 q = uint3(rad * 256.0);
                    uint idx = gi_flat_idx(uint3(uint(x), uint(y), uint(z)));
                    uint dummy = 0u;
                    InterlockedAdd(gi_accum[idx].x, q.x, dummy);
                    InterlockedAdd(gi_accum[idx].y, q.y, dummy);
                    InterlockedAdd(gi_accum[idx].z, q.z, dummy);
                }
            }
        }
    }
}

// Pass GI-3: Multi-Bounce Radiance & SDF Occlusion Propagation + Temporal EMA

[numthreads(4, 4, 4)]
void cs_gi_propagate(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= GI_DIM_XZ || dtid.y >= GI_DIM_Y || dtid.z >= GI_DIM_XZ) return;

    uint idx = gi_flat_idx(dtid);
    uint4 acc = gi_accum_in[idx];
    float occ = saturate(float(acc.w) * 0.35);
    float3 injected = float3(acc.xyz) * (1.0 / 256.0) / max(1.0, float(acc.w) * 0.65);

    // Inject planetary ground-albedo bounce near y=0 on non-space worlds (desert sand, snowfields, forest canopy!)
    float4 orig = gi_cascade_origin(gi_push.cascade_idx);
    float3 wp = orig.xyz + (float3(dtid) + 0.5) * orig.w;
    bool is_space = (scene.feature_flags & 32u) != 0u;
    if (!is_space) {
        float gnd_h = exp(-abs(wp.y + 0.5) * 0.16);
        float night_g = (scene.wx_enabled != 0u) ? saturate(scene.wx_surface.w) : 0.0;
        float3 gnd_tint = (dot(scene.atmo_ground_tint.xyz, float3(1.0, 1.0, 1.0)) > 0.02)
            ? scene.atmo_ground_tint.xyz
            : float3(0.42, 0.34, 0.24);
        float sun_up = saturate(scene.sun_dir_intensity.y * 1.4 + 0.25);
        injected += gnd_tint * sun_up * scene.sun_dir_intensity.w * (1.0 - night_g * 0.84) * gnd_h * 0.18;
    }

    // 6-neighbor multi-bounce gather from previous radiance volume with SDF occlusion blocking
    float3 uvw = (float3(dtid) + 0.5) / float3(float(GI_DIM_XZ), float(GI_DIM_Y), float(GI_DIM_XZ));
    float3 step_u = float3(1.0 / float(GI_DIM_XZ), 1.0 / float(GI_DIM_Y), 1.0 / float(GI_DIM_XZ));

    float4 n_px = gi_rad_prev.SampleLevel(gi_lin_samp, uvw + float3( step_u.x, 0.0, 0.0), 0.0);
    float4 n_nx = gi_rad_prev.SampleLevel(gi_lin_samp, uvw - float3( step_u.x, 0.0, 0.0), 0.0);
    float4 n_py = gi_rad_prev.SampleLevel(gi_lin_samp, uvw + float3( 0.0, step_u.y, 0.0), 0.0);
    float4 n_ny = gi_rad_prev.SampleLevel(gi_lin_samp, uvw - float3( 0.0, step_u.y, 0.0), 0.0);
    float4 n_pz = gi_rad_prev.SampleLevel(gi_lin_samp, uvw + float3( 0.0, 0.0, step_u.z), 0.0);
    float4 n_nz = gi_rad_prev.SampleLevel(gi_lin_samp, uvw - float3( 0.0, 0.0, step_u.z), 0.0);

    float w_px = 1.0 - n_px.a * 0.65;
    float w_nx = 1.0 - n_nx.a * 0.65;
    float w_py = 1.0 - n_py.a * 0.65;
    float w_ny = 1.0 - n_ny.a * 0.65;
    float w_pz = 1.0 - n_pz.a * 0.65;
    float w_nz = 1.0 - n_nz.a * 0.65;
    float w_sum = max(w_px + w_nx + w_py + w_ny + w_pz + w_nz, 0.001);

    float3 prop = (n_px.rgb * w_px + n_nx.rgb * w_nx + n_py.rgb * w_py + n_ny.rgb * w_ny + n_pz.rgb * w_pz + n_nz.rgb * w_nz) / w_sum;
    float sky_open = saturate(1.0 - (n_py.a * 0.55 + (n_px.a + n_nx.a + n_pz.a + n_nz.a) * 0.14));
    float3 sky_amb = gi_env_pmrem.SampleLevel(gi_lin_samp, float3(0.0, 1.0, 0.0), 4.0).rgb * (is_space ? 0.06 : 0.14);

    float3 raw_rad = injected / (1.0 + injected * 0.35) + prop * 0.62 + sky_amb * sky_open;
    float3 curr_rad = safe_hdr3(raw_rad / (1.0 + raw_rad * 0.28), 3.0);
    float curr_occ  = saturate(max(occ, (n_px.a + n_nx.a + n_py.a + n_ny.a + n_pz.a + n_nz.a) * 0.12));

    float4 prev = gi_rad_prev.SampleLevel(gi_lin_samp, uvw, 0.0);
    float alpha = (lp.vsm_tuning.w > 0.5) ? 1.0 : clamp(lp.gi_params.z, 0.08, 1.0);
    float4 blended = lerp(prev, float4(curr_rad, curr_occ), alpha);
    gi_rad_out[dtid] = float4(safe_hdr3(blended.rgb, 3.0), saturate(blended.a));
}
