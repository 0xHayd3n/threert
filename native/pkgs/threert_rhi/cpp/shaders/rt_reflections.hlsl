// Phase 5: Hardware DXR 1.1 / Vulkan 1.3 Inline RayQuery Specular Reflections,
// Soft Area-Light Sun Shadows, and Hybrid 1-Bounce RTGI.
// Dual-compiled via DXC (-WX -O3) to DXIL (cs_6_6) and Vulkan 1.3 SPIR-V (SPV_KHR_ray_query).
#include "common.hlsli"

struct RigidVertRaw {
    float3 pos;
    float3 normal;
    float2 uv;
};

struct PbrVertRaw {
    float3 pos;
    float3 normal;
    float2 uv;
    float2 uv2;
    uint   color;
    uint   pad;
};

struct SkinnedVertRaw {
    float3 pos;
    float3 normal;
    float2 uv;
    uint4  joints;
    float4 weights;
};

cbuffer SceneCB : register(b0) {
    SceneParams scene;
};

cbuffer RtCB : register(b1) {
    RtParams rtp;
};

cbuffer LightingCB : register(b2) {
    LightingParams lp;
};

RaytracingAccelerationStructure tlas            : register(t0);
Texture2D<float>                lin_depth_tex   : register(t1);
Texture2D<float4>               gbuf_nrm_tex    : register(t2);
StructuredBuffer<InstanceData>  instances       : register(t3);
StructuredBuffer<DrawMeta>      draw_metas      : register(t4);
StructuredBuffer<RtMeshInfo>    rt_mesh_infos   : register(t5);
StructuredBuffer<RigidVertRaw>  mega_rigid_vb   : register(t6);
StructuredBuffer<PbrVertRaw>    mega_pbr_vb     : register(t7);
StructuredBuffer<uint>          mega_ib         : register(t8);
StructuredBuffer<PointLight>    rt_lights       : register(t9);
TextureCube<float4>             env_pmrem       : register(t10);
StructuredBuffer<SkinnedVertRaw> mega_skinned_vb : register(t11);
StructuredBuffer<Mat4Cols>      skin_mats       : register(t12);
StructuredBuffer<uint2>         rt_cl_grid      : register(t13);
StructuredBuffer<uint>          rt_cl_indices   : register(t14);
Texture2D<float4>               bindless_tex[]  : register(t0, space1);

SamplerState                    lin_samp        : register(s0);
SamplerState                    wrap_samp       : register(s1);

RWTexture2D<float4>             rt_raw_out      : register(u0); // rgb = reflection radiance, a = soft shadow vis
RWTexture2D<float4>             rt_gi_out       : register(u1); // rgb = hybrid 1-bounce RTGI, a = hit mask

// Build orthonormal tangent basis from unit normal
void build_onb(float3 N, out float3 T, out float3 B) {
    float3 up = (abs(N.y) < 0.96) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    T = normalize(cross(up, N));
    B = cross(N, T);
}

// Temporal Interleaved Gradient Noise + R2 quasirandom sequence for crisp convergence
float2 sample_blue_noise2(uint2 px, uint frame_idx) {
    float f = float(frame_idx & 63u);
    float ign0 = frac(52.9829189 * frac(dot(float2(px) + float2(5.588238 * f, 3.1721 * f), float2(0.06711056, 0.00583715))));
    float ign1 = frac(52.9829189 * frac(dot(float2(px) + float2(11.317 * f, 7.823 * f), float2(0.06711056, 0.00583715))));
    return float2(ign0, ign1);
}

// GGX Importance Sampled Half-Vector in World Space
float3 sample_ggx_reflect(float3 N, float3 V, float rough, float2 xi) {
    float a = max(rough * rough, 0.004);
    float a2 = a * a;
    float phi = 6.2831853 * xi.x;
    float cos_t = sqrt(saturate((1.0 - xi.y) / max(1.0 + (a2 - 1.0) * xi.y, 1e-5)));
    float sin_t = sqrt(saturate(1.0 - cos_t * cos_t));
    float3 T, B;
    build_onb(N, T, B);
    float3 H = normalize(T * (cos(phi) * sin_t) + B * (sin(phi) * sin_t) + N * cos_t);
    float3 R = reflect(-V, H);
    if (dot(R, N) <= 0.01) {
        R = reflect(-V, N);
    }
    return normalize(R);
}

float3 sample_cosine_hemi(float3 N, float2 xi) {
    float r = sqrt(saturate(xi.x));
    float phi = 6.2831853 * xi.y;
    float z = sqrt(saturate(1.0 - xi.x));
    float3 T, B;
    build_onb(N, T, B);
    return normalize(T * (r * cos(phi)) + B * (r * sin(phi)) + N * z);
}

float3 eval_miss_sky(float3 dir, float rough_mip) {
    float3 env_c = env_pmrem.SampleLevel(lin_samp, dir, clamp(rough_mip, 0.0, 4.0)).rgb;
    if ((scene.feature_flags & 32u) != 0u) {
        // Crisp pinpoint specular star glints on reflective ship hulls (matching sky.hlsl!)
        float3 p = dir * 240.0;
        float3 c = floor(p);
        float3 f = frac(p) - float3(0.5, 0.5, 0.5);
        float h = frac(sin(dot(c, float3(12.9898, 78.233, 37.719))) * 43758.5453);
        float d = length(f);
        float s = smoothstep(0.986, 0.9995, h) * exp(-d * d * 72.0);
        env_c += float3(0.85, 0.92, 1.0) * s * 1.8;
    }
    return safe_hdr3(env_c, 16.0);
}

// Fetch hit triangle geometry + material from unified mega-buffers & SM 6.6 bindless heap
float3 shade_rt_hit(
    uint inst_id,
    uint prim_id,
    float2 bary,
    float3 hit_pos,
    float3 ray_dir,
    float3 sun_dir,
    float3 sun_col,
    bool do_hit_shadow)
{
    InstanceData inst = instances[inst_id];
    uint mesh_id = uint(max(inst.mat_meta.z, 0.0) + 0.5);
    DrawMeta dm = draw_metas[mesh_id];
    RtMeshInfo mi = rt_mesh_infos[mesh_id];

    float w0 = 1.0 - bary.x - bary.y;
    float w1 = bary.x;
    float w2 = bary.y;

    float3 local_n = float3(0.0, 1.0, 0.0);
    float2 hit_uv  = float2(0.0, 0.0);
    float3 vtx_col = float3(1.0, 1.0, 1.0);

    uint tri_base = mi.first_index + prim_id * 3u;
    if (mi.index_count >= (prim_id + 1u) * 3u) {
        uint i0 = mega_ib[tri_base + 0u];
        uint i1 = mega_ib[tri_base + 1u];
        uint i2 = mega_ib[tri_base + 2u];
        if (mi.mesh_kind == 2u) {
            PbrVertRaw v0 = mega_pbr_vb[mi.base_vertex + i0];
            PbrVertRaw v1 = mega_pbr_vb[mi.base_vertex + i1];
            PbrVertRaw v2 = mega_pbr_vb[mi.base_vertex + i2];
            local_n = v0.normal * w0 + v1.normal * w1 + v2.normal * w2;
            hit_uv  = v0.uv * w0 + v1.uv * w1 + v2.uv * w2;
            if ((mi.pbr_flags & 1u) != 0u) {
                vtx_col = unpack_rgba8_unorm(v0.color).rgb * w0
                        + unpack_rgba8_unorm(v1.color).rgb * w1
                        + unpack_rgba8_unorm(v2.color).rgb * w2;
            }
        } else if (mi.mesh_kind == 0u) {
            RigidVertRaw v0 = mega_rigid_vb[mi.base_vertex + i0];
            RigidVertRaw v1 = mega_rigid_vb[mi.base_vertex + i1];
            RigidVertRaw v2 = mega_rigid_vb[mi.base_vertex + i2];
            local_n = v0.normal * w0 + v1.normal * w1 + v2.normal * w2;
            hit_uv  = v0.uv * w0 + v1.uv * w1 + v2.uv * w2;
        } else if (mi.mesh_kind == 1u) {
            SkinnedVertRaw v0 = mega_skinned_vb[mi.base_vertex + i0];
            SkinnedVertRaw v1 = mega_skinned_vb[mi.base_vertex + i1];
            SkinnedVertRaw v2 = mega_skinned_vb[mi.base_vertex + i2];
            uint sb = min(resolve_instance_skin_base(inst, dm), (2048u - 1u) * 128u);
            Mat4Cols m0 = blend_skin4(
                skin_mats[sb + min(v0.joints.x, 127u)], v0.weights.x,
                skin_mats[sb + min(v0.joints.y, 127u)], v0.weights.y,
                skin_mats[sb + min(v0.joints.z, 127u)], v0.weights.z,
                skin_mats[sb + min(v0.joints.w, 127u)], v0.weights.w);
            Mat4Cols m1 = blend_skin4(
                skin_mats[sb + min(v1.joints.x, 127u)], v1.weights.x,
                skin_mats[sb + min(v1.joints.y, 127u)], v1.weights.y,
                skin_mats[sb + min(v1.joints.z, 127u)], v1.weights.z,
                skin_mats[sb + min(v1.joints.w, 127u)], v1.weights.w);
            Mat4Cols m2 = blend_skin4(
                skin_mats[sb + min(v2.joints.x, 127u)], v2.weights.x,
                skin_mats[sb + min(v2.joints.y, 127u)], v2.weights.y,
                skin_mats[sb + min(v2.joints.z, 127u)], v2.weights.z,
                skin_mats[sb + min(v2.joints.w, 127u)], v2.weights.w);
            float3 sn0 = mul_col(m0, float4(v0.normal, 0.0)).xyz;
            float3 sn1 = mul_col(m1, float4(v1.normal, 0.0)).xyz;
            float3 sn2 = mul_col(m2, float4(v2.normal, 0.0)).xyz;
            local_n = sn0 * w0 + sn1 * w1 + sn2 * w2;
            hit_uv  = v0.uv * w0 + v1.uv * w1 + v2.uv * w2;
        }
    }

    float3 n0 = inst.m0.xyz / max(dot(inst.m0.xyz, inst.m0.xyz), 1e-6);
    float3 n1 = inst.m1.xyz / max(dot(inst.m1.xyz, inst.m1.xyz), 1e-6);
    float3 n2 = inst.m2.xyz / max(dot(inst.m2.xyz, inst.m2.xyz), 1e-6);
    float3 wn_raw = n0 * local_n.x + n1 * local_n.y + n2 * local_n.z;
    float wn_l2 = dot(wn_raw, wn_raw);
    float3 N = (wn_l2 > 1e-8) ? (wn_raw * rsqrt(wn_l2)) : float3(0.0, 1.0, 0.0);
    if (dot(N, ray_dir) > 0.0) N = -N;

    float3 base_tint = (dm.base_color.w > 0.5) ? dm.base_color.xyz : float3(1.0, 1.0, 1.0);
    float3 albedo = inst.color_emissive.xyz * base_tint * vtx_col;
    if ((mi.pbr_flags & 128u) != 0u) {
        // L2: Bindless terrain hits use calibrated map soil/biome albedo instead of white (1,1,1)
        // so RTGI bounces rich emerald moss, warm desert sand, or crisp snow light onto buildings & units!
        float3 soil_a = (dot(scene.atmo_ground_tint.xyz, float3(1.0, 1.0, 1.0)) > 0.02)
            ? clamp(scene.atmo_ground_tint.xyz * 1.15, float3(0.06, 0.06, 0.06), float3(0.58, 0.58, 0.58))
            : float3(0.22, 0.24, 0.18);
        albedo = soil_a * base_tint;
    } else if ((mi.pbr_flags & 16384u) != 0u && mi.albedo_slot > 0u) {
        float2 uv_s = hit_uv * max(dm.uv_scale, 0.01);
        albedo *= bindless_tex[NonUniformResourceIndex(mi.albedo_slot)].SampleLevel(wrap_samp, uv_s, 1.5).rgb;
    }

    // 1-tap shadow ray from reflected hit point toward sun (skipped on rough/distant hits in Phase 11.3!)
    float hit_vis = 1.0;
    if (do_hit_shadow && dot(N, sun_dir) > 0.02 && (scene.feature_flags & 1u) != 0u) {
        RayDesc sr;
        sr.Origin    = hit_pos + N * 0.08;
        sr.Direction = sun_dir;
        sr.TMin      = 0.04;
        sr.TMax      = 160.0;
        RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> sq;
        sq.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, sr);
        sq.Proceed();
        if (sq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
            hit_vis = 0.0;
        }
    }

    float ndl = max(dot(N, sun_dir), 0.0);
    float3 env_amb = env_pmrem.SampleLevel(lin_samp, N, 4.0).rgb * 0.65;
    float3 lit = albedo * (env_amb + sun_col * (ndl * hit_vis * 0.85));

    // Clustered Forward+ 4,096-light lookup at hit point (falls back to linear loop if hit is off-frustum)
    bool used_cluster = false;
    if ((scene.feature_flags & 65536u) != 0u && lp.lighting_flags.z > 0u) {
        float4 hc = mul_col(scene.view_proj, float4(hit_pos, 1.0));
        if (hc.w > 0.05) {
            float3 hndc = hc.xyz / hc.w;
            if (abs(hndc.x) <= 1.0 && abs(hndc.y) <= 1.0 && hndc.z >= 0.0 && hndc.z <= 1.0) {
                float2 huv = float2(hndc.x * 0.5 + 0.5, 0.5 - hndc.y * 0.5);
                float h_zn = max(lp.cluster_params.x, 0.20);
                float h_zf = max(lp.cluster_params.y, h_zn + 2.0);
                float h_lz = linearize_depth_zo(saturate(hndc.z), h_zn, h_zf);
                uint cx = min(uint(saturate(huv.x) * float(CLUSTER_X)), CLUSTER_X - 1u);
                uint cy = min(uint(saturate(huv.y) * float(CLUSTER_Y)), CLUSTER_Y - 1u);
                uint cz = compute_log_slice(h_lz, h_zn, h_zf, CLUSTER_Z);
                uint2 gr = rt_cl_grid[(cz * CLUSTER_Y + cy) * CLUSTER_X + cx];
                uint lim = min(gr.y, 32u);
                for (uint k = 0u; k < lim; ++k) {
                    uint idx_off = gr.x + k;
                    if (idx_off >= CLUSTER_X * CLUSTER_Y * CLUSTER_Z * CLUSTER_MAX_LIGHTS) break;
                    uint li = rt_cl_indices[idx_off];
                    if (li >= scene.light_count) continue;
                    PointLight pt = rt_lights[li];
                    if (pt.color_intensity.w <= 0.0) continue;
                    float3 to_l = pt.pos_radius.xyz - hit_pos;
                    float d2 = dot(to_l, to_l);
                    float r = pt.pos_radius.w;
                    if (d2 < r * r) {
                        float d = sqrt(max(d2, 0.001));
                        float ndl_p = max(dot(N, to_l / d), 0.0);
                        float w = saturate(1.0 - d / r);
                        float att = (w * w) / (d2 + 1.5);
                        lit += albedo * pt.color_intensity.xyz * (pt.color_intensity.w * att * ndl_p * 0.75);
                    }
                }
                used_cluster = true;
            }
        }
    }
    if (!used_cluster) {
        uint lcap = min(scene.light_count, 24u);
        for (uint li = 0u; li < lcap; ++li) {
            PointLight pt = rt_lights[li];
            if (pt.color_intensity.w <= 0.0) continue;
            float3 to_l = pt.pos_radius.xyz - hit_pos;
            float d2 = dot(to_l, to_l);
            float r = pt.pos_radius.w;
            if (d2 < r * r) {
                float d = sqrt(max(d2, 0.001));
                float ndl_p = max(dot(N, to_l / d), 0.0);
                float w = saturate(1.0 - d / r);
                float att = (w * w) / (d2 + 1.5);
                lit += albedo * pt.color_intensity.xyz * (pt.color_intensity.w * att * ndl_p * 0.75);
            }
        }
    }

    // Emissive hull windows, engines, lightsabers, bridge consoles
    lit += dm.emissive_rgb.xyz * dm.emissive_rgb.w + inst.color_emissive.xyz * (inst.color_emissive.w * 2.2);
    return safe_hdr3(lit, 24.0);
}

[numthreads(8, 8, 1)]
void cs_rt_trace(uint3 dtid : SV_DispatchThreadID) {
    uint tw = rtp.rt_flags.y;
    uint th = rtp.rt_flags.z;
    if (dtid.x >= tw || dtid.y >= th) return;

    uint rw = max(rtp.rt_aux.w, 1u);
    uint rh = max(rtp.rt_aux2.x, 1u);
    bool half_res = (rtp.rt_flags.x & 8u) != 0u;
    // Match rt_denoise.hlsl 1:1 (dtid.xy * 2u) so half-res depth/normal pairs never shimmer on moving hulls
    uint2 full_px = half_res
        ? min(dtid.xy * 2u, uint2(rw - 1u, rh - 1u))
        : min(dtid.xy, uint2(rw - 1u, rh - 1u));

    float z_near = asfloat(rtp.rt_aux2.y);
    float z_far  = asfloat(rtp.rt_aux2.z);
    float lin_z  = lin_depth_tex.Load(int3(int2(full_px), 0));

    if (lin_z <= z_near * 0.9 || lin_z >= z_far * 0.965 || rtp.rt_aux.z == 0u) {
        rt_raw_out[dtid.xy] = float4(0.0, 0.0, 0.0, 1.0);
        rt_gi_out[dtid.xy]  = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    float4 gn = gbuf_nrm_tex.Load(int3(int2(full_px), 0));
    float3 N = oct_decode(gn.xy);
    float  rough = saturate(gn.z);
    bool   is_water_px = (gn.w < -0.0005) && ((rtp.rt_flags.x & 16u) != 0u);
    float  water_depth = is_water_px ? saturate(-gn.w) : 0.0;
    float  metallic = saturate(gn.w);

    float2 uv = (float2(full_px) + 0.5) / float2(float(rw), float(rh));
    float ndc_x = uv.x * 2.0 - 1.0;
    float ndc_y = 1.0 - uv.y * 2.0;

    float4 pc_far4 = mul_col(scene.inv_view_proj, float4(0.0, 0.0, 1.0, 1.0));
    float3 cam_fwd = normalize(pc_far4.xyz / max(abs(pc_far4.w), 1e-6) - scene.cam_pos.xyz);
    float4 pf4 = mul_col(scene.inv_view_proj, float4(ndc_x, ndc_y, 1.0, 1.0));
    float3 view_dir = normalize(pf4.xyz / max(abs(pf4.w), 1e-6) - scene.cam_pos.xyz);
    float3 V = -view_dir;
    float  cos_a = max(dot(view_dir, cam_fwd), 0.08);
    float3 world_pos = scene.cam_pos.xyz + view_dir * (lin_z / cos_a);

    float3 sun_dir = normalize(scene.sun_dir_intensity.xyz);
    bool is_land_rt = (scene.feature_flags & 128u) != 0u;
    float3 sun_col = is_land_rt ? get_land_sun_color(scene) : (float3(1.15, 0.96, 0.76) * scene.sun_dir_intensity.w);
    float  bias    = max(rtp.rt_denoise.w, 0.02) * (1.0 + lin_z * 0.008);
    float2 xi      = sample_blue_noise2(dtid.xy, rtp.rt_flags.w);

    // 1. Hardware RayQuery Soft Area-Light Sun Shadows (angular sun disk -> realistic contact-hardening penumbras!)
    // Phase 11.3: 2x1 checkerboard alternation for non-water soft shadows (reconstructed bilaterally + temporally in cs_rt_temporal!)
    bool phase11_cb_all = (rtp.rt_flags.x & 256u) != 0u;
    bool is_reset_all   = (rtp.rt_aux.y != 0u) || (scene.temporal_meta.w != 0u);
    bool cb_trace_px    = !phase11_cb_all || is_reset_all || (((dtid.x ^ dtid.y ^ rtp.rt_flags.w) & 1u) == 0u);
    float rt_shadow = 1.0;
    // Phase 25: Skip Land RT soft-shadow trace past 320u where 16K VSM already resolves distant shadows cleanly!
    bool rt_shadow_in_range = !is_land_rt || (lin_z <= 320.0);
    if ((rtp.rt_flags.x & 2u) != 0u && rt_shadow_in_range && dot(N, sun_dir) > 0.01) {
        if (!is_water_px && !cb_trace_px) {
            rt_shadow = -1.0;
        } else {
            float sun_r = clamp(rtp.rt_tuning.w, 0.001, 0.08);
            float3 sT, sB;
            build_onb(sun_dir, sT, sB);
            float rad = sun_r * sqrt(xi.x);
            float phi = 6.2831853 * xi.y;
            float3 s_dir = normalize(sun_dir + (sT * cos(phi) + sB * sin(phi)) * rad);

            RayDesc sr;
            sr.Origin    = world_pos + N * bias;
            sr.Direction = s_dir;
            sr.TMin      = 0.02;
            sr.TMax      = is_land_rt ? min(max(rtp.rt_tuning.z, 120.0), 220.0) : max(rtp.rt_tuning.z, 120.0);
            RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> sq;
            sq.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, sr);
            sq.Proceed();
            rt_shadow = (sq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? 0.0 : 1.0;
        }
    }

    // 2. Hardware RayQuery Specular Reflections (and Hardware Raytraced Water mirror reflection + Snell refraction)
    float3 rt_refl = float3(0.0, 0.0, 0.0);
    float4 rt_gi = float4(0.0, 0.0, 0.0, 0.0);
    if (is_water_px) {
        // 2a. Crisp mirror DXR reflection ray for water surface
        float3 R_w = reflect(-V, N);
        if (R_w.y < 0.01) R_w = normalize(float3(R_w.x, 0.02, R_w.z));
        RayDesc wr;
        wr.Origin    = world_pos + N * (bias * 1.15);
        wr.Direction = R_w;
        wr.TMin      = 0.04;
        wr.TMax      = max(rtp.rt_tuning.z, 120.0);
        RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> wrq;
        wrq.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, wr);
        wrq.Proceed();
        if (wrq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
            float wt = wrq.CommittedRayT();
            float3 hp = wr.Origin + wr.Direction * wt;
            bool phase11_opt = (rtp.rt_flags.x & 256u) != 0u;
            rt_refl = shade_rt_hit(
                wrq.CommittedInstanceID(),
                wrq.CommittedPrimitiveIndex(),
                wrq.CommittedTriangleBarycentrics(),
                hp, wr.Direction, sun_dir, sun_col,
                !phase11_opt || (wt <= 95.0));
        } else {
            rt_refl = eval_miss_sky(R_w, 0.35);
        }

        // 2b. Snell refraction ray + Beer-Lambert depth absorption + animated shoreline caustics
        float3 T_w = refract(-V, N, 0.75); // air (1.0) -> water (1.333)
        if (dot(T_w, T_w) < 1e-4) T_w = normalize(float3(-V.x * 0.5, -max(abs(V.y), 0.35), -V.z * 0.5));
        T_w = normalize(T_w);
        RayDesc tr;
        tr.Origin    = world_pos - float3(0.0, max(bias * 0.5, 0.02), 0.0);
        tr.Direction = T_w;
        tr.TMin      = 0.03;
        tr.TMax      = 48.0;
        RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> trq;
        trq.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, tr);
        trq.Proceed();

        float3 deep_scatter = float3(0.008, 0.040, 0.052) * (0.35 + 0.65 * rt_shadow);
        float3 refr_col = deep_scatter;
        if (trq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
            float water_dist = max(trq.CommittedRayT(), 0.05);
            float3 hp = tr.Origin + tr.Direction * water_dist;
            float3 bed_col = shade_rt_hit(
                trq.CommittedInstanceID(),
                trq.CommittedPrimitiveIndex(),
                trq.CommittedTriangleBarycentrics(),
                hp, tr.Direction, sun_dir, sun_col, false);
            // Animated dual-layer refractive caustics on submerged bed/props
            float2 cw = float2(
                vnoise2(hp.xz * 0.14 + float2(scene.time_sec * 0.22, -scene.time_sec * 0.14)),
                vnoise2(hp.xz * 0.14 + float2(4.9, scene.time_sec * 0.19)));
            float cn1 = 1.0 - abs(vnoise2(hp.xz * 0.32 + cw * 1.35 + float2(scene.time_sec * 0.28, -scene.time_sec * 0.21)) * 2.0 - 1.0);
            float cn2 = 1.0 - abs(vnoise2(hp.xz * 0.58 - cw * 1.15 + float2(-scene.time_sec * 0.24, scene.time_sec * 0.27)) * 2.0 - 1.0);
            float caust = pow(saturate(cn1 * cn2), 2.5) * exp(-water_dist * 0.14) * rt_shadow;
            bed_col += sun_col * (caust * 0.32);
            // Beer-Lambert optical absorption (red attenuates fastest, blue-green penetrates deepest)
            float3 beer = exp(-water_dist * float3(0.42, 0.16, 0.10));
            refr_col = lerp(deep_scatter, bed_col, beer);
        } else {
            float opt_d = water_depth * 14.0;
            float3 beer_fb = exp(-opt_d * float3(0.42, 0.18, 0.12));
            float3 soil_fb = (dot(scene.atmo_ground_tint.xyz, float3(1.0, 1.0, 1.0)) > 0.02)
                ? scene.atmo_ground_tint.xyz * float3(0.32, 0.38, 0.32) : float3(0.08, 0.11, 0.09);
            refr_col = lerp(deep_scatter, soil_fb * (0.38 + 0.62 * rt_shadow), beer_fb);
        }
        rt_gi = float4(safe_hdr3(refr_col, 16.0), 1.0);
    } else {
        // Phase 11.3 + Phase 25: Tight Land matte dielectric cutoff (zero wasted RT rays on dirt/grass/rock while
        // preserving full RT reflections on water, rain puddles, glass, shields, polished plastoid & metallic hulls!)
        bool phase11_cb = (rtp.rt_flags.x & 256u) != 0u;
        float eff_r_cut = is_land_rt ? min(rtp.rt_tuning.y, 0.48) : min(rtp.rt_tuning.y, 0.54);
        float eff_m_min = is_land_rt ? 0.22 : 0.18;
        float eff_d_cut = is_land_rt ? 0.26 : 0.26;
        bool want_refl_ray = (rtp.rt_flags.x & 1u) != 0u && (!is_land_rt || lin_z <= 360.0) && (
            phase11_cb
                ? ((metallic >= eff_m_min && rough <= eff_r_cut) || (rough <= eff_d_cut))
                : (rough <= eff_r_cut || metallic >= 0.22)
        );
        bool is_reset_frame = (rtp.rt_aux.y != 0u) || (scene.temporal_meta.w != 0u);
        bool cb_trace_now = !phase11_cb || is_reset_frame || (((dtid.x ^ dtid.y ^ rtp.rt_flags.w) & 1u) == 0u);
        bool cb_skipped = false;

        if (want_refl_ray) {
            if (!cb_trace_now) {
                // Checkerboard alternate parity: reconstructed cleanly in cs_rt_temporal from 1-frame history + 4-neighbor bilateral fill
                cb_skipped = true;
            } else {
                float2 xi_r = sample_blue_noise2(dtid.xy + uint2(17u, 29u), rtp.rt_flags.w + 7u);
                float3 R = sample_ggx_reflect(N, V, rough * 0.85, xi_r);
                RayDesc rr;
                rr.Origin    = world_pos + N * (bias * 1.15);
                rr.Direction = R;
                rr.TMin      = 0.03;
                rr.TMax      = is_land_rt ? min(max(rtp.rt_tuning.z, 60.0), 200.0) : min(max(rtp.rt_tuning.z, 60.0), 680.0);
                RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> rq;
                rq.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, rr);
                rq.Proceed();
                if (rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
                    float hit_t = rq.CommittedRayT();
                    float3 hp = rr.Origin + rr.Direction * hit_t;
                    bool do_sh = !phase11_cb || (rough <= 0.42 && hit_t <= 65.0);
                    rt_refl = shade_rt_hit(
                        rq.CommittedInstanceID(),
                        rq.CommittedPrimitiveIndex(),
                        rq.CommittedTriangleBarycentrics(),
                        hp, rr.Direction, sun_dir, sun_col, do_sh);
                } else {
                    rt_refl = eval_miss_sky(R, rough * 3.5);
                }
            }
        } else {
            float3 R_fb = reflect(-V, N);
            rt_refl = eval_miss_sky(R_fb, rough * 4.0);
        }

        // 3. Optional Hybrid 1-Bounce RayQuery Diffuse GI (bypassed when Phase 6.2 ReSTIR GI bit 64 is active)
        if ((rtp.rt_flags.x & 4u) != 0u && (rtp.rt_flags.x & 64u) == 0u) {
            float2 xi_g = sample_blue_noise2(dtid.xy + uint2(53u, 11u), rtp.rt_flags.w + 19u);
            float3 gd = sample_cosine_hemi(N, xi_g);
            RayDesc gr;
            gr.Origin    = world_pos + N * (bias * 1.15);
            gr.Direction = gd;
            gr.TMin      = 0.04;
            gr.TMax      = is_land_rt ? min(max(rtp.rt_tuning.z * 0.55, 42.0), 120.0) : min(max(rtp.rt_tuning.z * 0.45, 24.0), 64.0);
            RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> gq;
            gq.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, gr);
            gq.Proceed();
            if (gq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
                float hit_t = gq.CommittedRayT();
                float3 hp = gr.Origin + gr.Direction * hit_t;
                float3 hc = shade_rt_hit(
                    gq.CommittedInstanceID(),
                    gq.CommittedPrimitiveIndex(),
                    gq.CommittedTriangleBarycentrics(),
                    hp, gr.Direction, sun_dir, sun_col, !phase11_cb || (hit_t <= 48.0));
                rt_gi = float4(safe_hdr3(hc * 0.68, 6.0), 1.0);
            } else {
                // Sky miss already accounted for by PMREM IBL; never double-count bright sky onto shadows!
                rt_gi = float4(0.0, 0.0, 0.0, 0.0);
            }
        }

        if (cb_skipped) {
            rt_raw_out[dtid.xy] = float4(-1.0, -1.0, -1.0, rt_shadow);
            rt_gi_out[dtid.xy]  = rt_gi;
            return;
        }
    }

    rt_raw_out[dtid.xy] = float4(safe_hdr3(rt_refl, 24.0), rt_shadow);
    rt_gi_out[dtid.xy]  = rt_gi;
}
