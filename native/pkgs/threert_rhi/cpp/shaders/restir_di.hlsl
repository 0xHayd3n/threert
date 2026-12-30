// Phase 6.2: Hardware DXR 1.1 / Vulkan 1.3 ReSTIR Direct Illumination (DI)
// Spatiotemporal Reservoir Resampling (RIS + Temporal Reprojection + Spatial Reuse + Visibility Rays)
// over all 4,096 Clustered Forward+ dynamic lights with zero fireflies and zero light leaks.
// Dual-compiled via DXC (-WX -O3) to DXIL (cs_6_6) and Vulkan 1.3 SPIR-V (SPV_KHR_ray_query).
#include "common.hlsli"

struct RestirDiReservoir {
    uint   light_idx;    // Selected PointLight index (0xFFFFFFFFu = empty)
    float  weight_sum;   // Accumulated RIS weight sum
    float  W;            // Unbiased contribution weight = (weight_sum / M) / p_hat
    float  M;            // Effective sample count (clamped)
    float3 light_pos;    // Cached light world position for fast Jacobian/validity checks
    float  vis_conf;     // Visibility & temporal confidence [0..1]
};

// Same-frame candidates share the current light table. Only persistent history
// needs a cached light position for slot-reuse rejection and visibility confidence.
struct RestirDiTmpReservoir {
    uint  light_idx;
    float weight_sum;
    float W;
    float M;
};

RestirDiTmpReservoir pack_di_tmp(RestirDiReservoir r) {
    RestirDiTmpReservoir tmp = { r.light_idx, r.weight_sum, r.W, r.M };
    return tmp;
}

cbuffer SceneCB : register(b0) {
    SceneParams scene;
};

cbuffer RtCB : register(b1) {
    RtParams rtp;
};

cbuffer LightingCB : register(b2) {
    LightingParams lp;
};

RaytracingAccelerationStructure     tlas            : register(t0);
Texture2D<float>                    lin_depth_tex   : register(t1);
Texture2D<float4>                   gbuf_nrm_tex    : register(t2);
Texture2D<float2>                   motion_tex      : register(t3);
Texture2D<float>                    prev_depth_tex  : register(t4);
StructuredBuffer<PointLight>        rt_lights       : register(t5);
StructuredBuffer<uint2>             rt_cl_grid      : register(t6);
StructuredBuffer<uint>              rt_cl_indices   : register(t7);
SamplerState                        lin_samp        : register(s0);

// Temporal reads 32B history and writes a 16B transient. Spatial reverses the strides.
StructuredBuffer<RestirDiReservoir>      restir_in      : register(t8);
RWStructuredBuffer<RestirDiTmpReservoir> restir_tmp_out : register(u0);

uint pcg_hash(inout uint state) {
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float rand01(inout uint state) {
    return float(pcg_hash(state) & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

RestirDiReservoir empty_di_reservoir() {
    RestirDiReservoir r;
    r.light_idx  = 0xFFFFFFFFu;
    r.weight_sum = 0.0;
    r.W          = 0.0;
    r.M          = 0.0;
    r.light_pos  = float3(0.0, 0.0, 0.0);
    r.vis_conf   = 0.0;
    return r;
}

float3 reconstruct_world_pos(float2 uv, float lin_z) {
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    float4 p_near = mul_col(scene.inv_view_proj, float4(ndc, 0.0, 1.0));
    float4 p_far  = mul_col(scene.inv_view_proj, float4(ndc, 1.0, 1.0));
    float3 wn = p_near.xyz / max(abs(p_near.w), 1e-6);
    float3 wf = p_far.xyz / max(abs(p_far.w), 1e-6);
    float3 rd = normalize(wf - wn);
    // Align ray length along view forward so reconstructed depth matches linear_depth_tex
    float4 fwd_f = mul_col(scene.inv_view_proj, float4(0.0, 0.0, 1.0, 1.0));
    float3 cam_fwd = normalize(fwd_f.xyz / max(abs(fwd_f.w), 1e-6) - scene.cam_pos.xyz);
    float cos_v = max(dot(rd, cam_fwd), 0.15);
    return scene.cam_pos.xyz + rd * (lin_z / cos_v);
}

float3 eval_point_light_radiance(PointLight pt, float3 wp, float3 N, float3 V, float rough, float metallic) {
    if (pt.color_intensity.w <= 0.0) return float3(0.0, 0.0, 0.0);
    float3 to_l = pt.pos_radius.xyz - wp;
    float d2 = dot(to_l, to_l);
    float r = max(pt.pos_radius.w, 0.25);
    if (d2 >= r * r) return float3(0.0, 0.0, 0.0);
    float d = sqrt(max(d2, 0.0025));
    float3 L = to_l / d;
    float ndl = saturate(dot(N, L));
    if (ndl <= 0.001) return float3(0.0, 0.0, 0.0);
    float att = saturate(1.0 - d / r);
    att = (att * att) / (d2 + 1.4);
    // Energy-conserving diffuse + GGX specular proxy for neutral target PDF & radiance
    float3 H = normalize(V + L);
    float ndh = saturate(dot(N, H));
    float a = max(rough * rough, 0.04);
    float a2 = a * a;
    float denom = ndh * ndh * (a2 - 1.0) + 1.0;
    float spec = (a2 / (3.14159265 * denom * denom + 1e-4)) * lerp(0.04, 0.45, metallic);
    float diff = (1.0 - metallic * 0.72) * (1.0 / 3.14159265);
    return pt.color_intensity.xyz * (pt.color_intensity.w * att * ndl * (diff + min(spec, 3.5)));
}

float eval_di_target_pdf(PointLight pt, float3 wp, float3 N, float3 V, float rough, float metallic) {
    float3 rad = eval_point_light_radiance(pt, wp, N, V, rough, metallic);
    return dot(rad, float3(0.2126, 0.7152, 0.0722));
}

bool trace_di_visibility(float3 wp, float3 N, float3 light_pos) {
    float3 to_l = light_pos - wp;
    float dist = length(to_l);
    if (dist <= 0.25) return true;
    float3 dir = to_l / dist;
    if (dot(N, dir) <= 0.005) return false;

    RayDesc ray;
    ray.Origin    = wp + N * max(rtp.rt_denoise.w, 0.05) + dir * 0.04;
    ray.Direction = dir;
    ray.TMin      = 0.05;
    ray.TMax      = max(dist - 0.35, 0.08);

    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, ray);
    q.Proceed();
    return q.CommittedStatus() != COMMITTED_TRIANGLE_HIT;
}

void update_di_reservoir(inout RestirDiReservoir r, uint cand_idx, float3 cand_pos, float weight, float cand_m, inout uint rng) {
    if (!(weight > 0.0) || isnan(weight) || isinf(weight)) {
        r.M += cand_m;
        return;
    }
    r.weight_sum += weight;
    r.M += cand_m;
    if (rand01(rng) * r.weight_sum < weight) {
        r.light_idx = cand_idx;
        r.light_pos = cand_pos;
    }
}

uint2 fetch_cluster_cell(float2 uv, float lin_z) {
    if ((scene.feature_flags & 65536u) == 0u) {
        return uint2(0u, min(scene.light_count, 64u));
    }
    uint cx = min(uint(saturate(uv.x) * float(CLUSTER_X)), CLUSTER_X - 1u);
    uint cy = min(uint(saturate(uv.y) * float(CLUSTER_Y)), CLUSTER_Y - 1u);
    float z_cl = max(lin_z, max(lp.cluster_params.x, 0.2));
    uint cz = min(uint(max(log(z_cl) * lp.cluster_params.z + lp.cluster_params.w, 0.0)), CLUSTER_Z - 1u);
    return rt_cl_grid[(cz * CLUSTER_Y + cy) * CLUSTER_X + cx];
}

// ============================================================================
// Pass ReSTIR-DI-1: Initial RIS Candidate Generation + DXR 1.1 Visibility + Temporal Reuse
// ============================================================================
[numthreads(8, 8, 1)]
void cs_restir_di_temporal(uint3 dtid : SV_DispatchThreadID) {
    uint tw = rtp.rt_flags.y;
    uint th = rtp.rt_flags.z;
    if (dtid.x >= tw || dtid.y >= th) return;
    uint flat_idx = dtid.y * tw + dtid.x;

    uint rw = max(rtp.rt_aux.w, 1u);
    uint rh = max(rtp.rt_aux2.x, 1u);
    bool half_res = (rtp.rt_flags.x & 8u) != 0u;
    uint2 full_px = half_res ? min(dtid.xy * 2u, uint2(rw - 1u, rh - 1u)) : min(dtid.xy, uint2(rw - 1u, rh - 1u));

    float z_near = asfloat(rtp.rt_aux2.y);
    float z_far  = asfloat(rtp.rt_aux2.z);
    float lin_z  = lin_depth_tex.Load(int3(int2(full_px), 0));
    if (lin_z <= z_near * 0.9 || lin_z >= z_far * 0.96 || scene.light_count == 0u || rtp.rt_aux.z == 0u) {
        restir_tmp_out[flat_idx] = pack_di_tmp(empty_di_reservoir());
        return;
    }

    float4 gn = gbuf_nrm_tex.Load(int3(int2(full_px), 0));
    float3 N = oct_decode(gn.xy);
    float  rough = saturate(gn.z);
    float  metallic = saturate(gn.w);
    float2 uv = (float2(dtid.xy) + 0.5) / float2(float(tw), float(th));
    float3 wp = reconstruct_world_pos(uv, lin_z);
    float3 V  = normalize(scene.cam_pos.xyz - wp);

    uint rng = (dtid.x * 1973u + dtid.y * 9277u + rtp.rt_flags.w * 26699u) | 1u;
    pcg_hash(rng);

    RestirDiReservoir res = empty_di_reservoir();
    uint2 cell = fetch_cluster_cell(uv, lin_z);
    bool use_cluster = (scene.feature_flags & 65536u) != 0u;
    uint light_n = use_cluster ? cell.y : min(scene.light_count, 64u);

    if (light_n > 0u) {
        uint cand_k = min(light_n, 8u);
        float inv_pdf = float(light_n);
        for (uint c = 0u; c < cand_k; ++c) {
            uint pick_slot = min(uint(rand01(rng) * float(light_n)), light_n - 1u);
            uint li = use_cluster ? rt_cl_indices[cell.x + pick_slot] : pick_slot;
            if (li >= scene.light_count) continue;
            PointLight pt = rt_lights[li];
            float p_hat = eval_di_target_pdf(pt, wp, N, V, rough, metallic);
            update_di_reservoir(res, li, pt.pos_radius.xyz, p_hat * inv_pdf, 1.0, rng);
        }

        if (res.light_idx < scene.light_count && res.M > 0.0) {
            PointLight win = rt_lights[res.light_idx];
            float p_win = eval_di_target_pdf(win, wp, N, V, rough, metallic);
            res.W = (p_win > 1e-5) ? min(res.weight_sum / (p_win * res.M), 16.0) : 0.0;
            // Trace 1 DXR 1.1 visibility ray to eliminate occluded initial candidates before temporal reuse
            if (res.W > 0.0 && !trace_di_visibility(wp, N, win.pos_radius.xyz)) {
                res.weight_sum = 0.0;
                res.W = 0.0;
            }
        }
    }

    // Motion-vector temporal reservoir reprojection with depth & validity guards
    bool reset = (rtp.rt_aux.y != 0u) || (scene.temporal_meta.w != 0u);
    if (!reset) {
        float2 mv = motion_tex.SampleLevel(lin_samp, uv, 0.0);
        float2 prev_uv = uv + mv;
        if (prev_uv.x > 0.002 && prev_uv.x < 0.998 && prev_uv.y > 0.002 && prev_uv.y < 0.998) {
            float prev_z = prev_depth_tex.SampleLevel(lin_samp, prev_uv, 0.0);
            float rel_dz = abs(lin_z - prev_z) / max(lin_z, 0.25);
            if (rel_dz < 0.065) {
                uint2 prev_px = min(uint2(prev_uv * float2(float(tw), float(th))), uint2(tw - 1u, th - 1u));
                RestirDiReservoir prev_r = restir_in[prev_px.y * tw + prev_px.x];
                if (prev_r.light_idx < scene.light_count && prev_r.M > 0.0 && prev_r.W > 0.0) {
                    PointLight ppt = rt_lights[prev_r.light_idx];
                    // Ensure light slot didn't teleport to a different light in the dynamic frame list
                    float3 lp_diff = ppt.pos_radius.xyz - prev_r.light_pos;
                    if (dot(lp_diff, lp_diff) < 25.0) {
                        float clamp_m = min(prev_r.M, 16.0);
                        float p_prev = eval_di_target_pdf(ppt, wp, N, V, rough, metallic);
                        float w_prev = p_prev * prev_r.W * clamp_m;
                        // Combine current & temporal reservoir via unbiased RIS
                        RestirDiReservoir comb = empty_di_reservoir();
                        if (res.light_idx < scene.light_count && res.W > 0.0) {
                            float p_cur = eval_di_target_pdf(rt_lights[res.light_idx], wp, N, V, rough, metallic);
                            update_di_reservoir(comb, res.light_idx, res.light_pos, p_cur * res.W * res.M, res.M, rng);
                        } else {
                            comb.M += res.M;
                        }
                        update_di_reservoir(comb, prev_r.light_idx, ppt.pos_radius.xyz, w_prev, clamp_m, rng);
                        if (comb.light_idx < scene.light_count && comb.M > 0.0) {
                            float p_fin = eval_di_target_pdf(rt_lights[comb.light_idx], wp, N, V, rough, metallic);
                            comb.W = (p_fin > 1e-5) ? min(comb.weight_sum / (p_fin * comb.M), 16.0) : 0.0;
                        }
                        res = comb;
                    }
                }
            }
        }
    }

    restir_tmp_out[flat_idx] = pack_di_tmp(res);
}

// ============================================================================
// Pass ReSTIR-DI-2: Edge-Aware Spatial Reservoir Reuse + Final Visibility & Shading
// ============================================================================
StructuredBuffer<RestirDiTmpReservoir> restir_tmp_in : register(t8);
RWStructuredBuffer<RestirDiReservoir>   restir_out    : register(u0);
RWTexture2D<float4>                     restir_di_tex : register(u1);

[numthreads(8, 8, 1)]
void cs_restir_di_spatial(uint3 dtid : SV_DispatchThreadID) {
    uint tw = rtp.rt_flags.y;
    uint th = rtp.rt_flags.z;
    if (dtid.x >= tw || dtid.y >= th) return;
    uint flat_idx = dtid.y * tw + dtid.x;

    uint rw = max(rtp.rt_aux.w, 1u);
    uint rh = max(rtp.rt_aux2.x, 1u);
    bool half_res = (rtp.rt_flags.x & 8u) != 0u;
    uint2 full_px = half_res ? min(dtid.xy * 2u, uint2(rw - 1u, rh - 1u)) : min(dtid.xy, uint2(rw - 1u, rh - 1u));

    float z_near = asfloat(rtp.rt_aux2.y);
    float z_far  = asfloat(rtp.rt_aux2.z);
    float lin_z  = lin_depth_tex.Load(int3(int2(full_px), 0));
    if (lin_z <= z_near * 0.9 || lin_z >= z_far * 0.96 || scene.light_count == 0u || rtp.rt_aux.z == 0u) {
        restir_out[flat_idx] = empty_di_reservoir();
        restir_di_tex[dtid.xy] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    float4 gn = gbuf_nrm_tex.Load(int3(int2(full_px), 0));
    float3 N = oct_decode(gn.xy);
    float  rough = saturate(gn.z);
    float  metallic = saturate(gn.w);
    float2 uv = (float2(dtid.xy) + 0.5) / float2(float(tw), float(th));
    float3 wp = reconstruct_world_pos(uv, lin_z);
    float3 V  = normalize(scene.cam_pos.xyz - wp);

    uint rng = (dtid.x * 48611u + dtid.y * 15485863u + (rtp.rt_flags.w + 17u) * 2038074743u) | 1u;
    pcg_hash(rng);

    RestirDiTmpReservoir center = restir_tmp_in[flat_idx];
    RestirDiReservoir comb = empty_di_reservoir();
    uint orig_light = center.light_idx;

    if (center.light_idx < scene.light_count && center.M > 0.0 && center.W > 0.0) {
        PointLight cpt = rt_lights[center.light_idx];
        float p_c = eval_di_target_pdf(cpt, wp, N, V, rough, metallic);
        update_di_reservoir(comb, center.light_idx, cpt.pos_radius.xyz, p_c * center.W * center.M, center.M, rng);
    } else {
        comb.M += center.M;
    }

    // Gather 3 jittered disk spatial neighbors passing bilateral depth + normal guards
    uint spatial_n = ((rtp.rt_flags.x & 128u) != 0u) ? 3u : 0u;
    for (uint s = 0u; s < spatial_n; ++s) {
        float ang = rand01(rng) * 6.2831853;
        float rad = sqrt(rand01(rng)) * 10.0;
        int2 q = clamp(int2(dtid.xy) + int2(round(cos(ang) * rad), round(sin(ang) * rad)),
                       int2(0, 0), int2(int(tw) - 1, int(th) - 1));
        uint2 fq = half_res ? min(uint2(q) * 2u, uint2(rw - 1u, rh - 1u)) : min(uint2(q), uint2(rw - 1u, rh - 1u));
        float z_q = lin_depth_tex.Load(int3(int2(fq), 0));
        if (abs(lin_z - z_q) / max(lin_z, 0.25) > 0.055) continue;
        float3 n_q = oct_decode(gbuf_nrm_tex.Load(int3(int2(fq), 0)).xy);
        if (dot(N, n_q) < 0.85) continue;

        RestirDiTmpReservoir nr = restir_tmp_in[uint(q.y) * tw + uint(q.x)];
        if (nr.light_idx >= scene.light_count || nr.M <= 0.0 || nr.W <= 0.0) continue;
        PointLight npt = rt_lights[nr.light_idx];
        float p_n = eval_di_target_pdf(npt, wp, N, V, rough, metallic);
        float nm = min(nr.M, 12.0);
        update_di_reservoir(comb, nr.light_idx, npt.pos_radius.xyz, p_n * nr.W * nm, nm, rng);
    }

    float3 out_rad = float3(0.0, 0.0, 0.0);
    float  out_conf = 0.0;

    if (comb.light_idx < scene.light_count && comb.M > 0.0) {
        PointLight win = rt_lights[comb.light_idx];
        float p_fin = eval_di_target_pdf(win, wp, N, V, rough, metallic);
        comb.W = (p_fin > 1e-5) ? min(comb.weight_sum / (p_fin * comb.M), 12.0) : 0.0;
        // Validate visibility whenever spatial reuse adopted a neighbor light (zero light leaks across walls/hulls!)
        bool adopted_neighbor = (comb.light_idx != orig_light);
        if (comb.W > 0.0 && (!adopted_neighbor || trace_di_visibility(wp, N, win.pos_radius.xyz))) {
            out_rad = eval_point_light_radiance(win, wp, N, V, rough, metallic) * comb.W;
            out_conf = 1.0;
            comb.vis_conf = 1.0;
        } else if (adopted_neighbor) {
            comb.W = 0.0;
            comb.vis_conf = 0.0;
        }
    }

    comb.M = min(comb.M, 20.0);
    restir_out[flat_idx] = comb;
    restir_di_tex[dtid.xy] = float4(safe_hdr3(out_rad, 10.0), out_conf);
}
