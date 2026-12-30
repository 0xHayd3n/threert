// Phase 6.2: Hardware DXR 1.1 / Vulkan 1.3 ReSTIR Global Illumination (GI)
// 1-Bounce Diffuse/Glossy Path Reservoir Resampling with Motion-Vector Temporal Reprojection,
// Solid-Angle Jacobian Spatial Reuse, and Visibility Validation.
// Writes directly into `rt_gi_raw_tex` so existing temporal/DLSS-RR/composite denoising applies seamlessly.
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

struct RestirGiReservoir {
    float3 sample_pos;  // Secondary bounce hit world position
    float  W;           // Unbiased reservoir weight
    float3 sample_nrm;  // Secondary hit world normal
    float  M;           // Effective sample count (clamped)
    float3 radiance;    // Outgoing radiance from secondary hit
    float  weight_sum;  // Accumulated RIS weight sum
};

cbuffer SceneCB : register(b0) {
    SceneParams scene;
};

cbuffer RtCB : register(b1) {
    RtParams rtp;
};

RaytracingAccelerationStructure     tlas           : register(t0);
Texture2D<float>                    lin_depth_tex  : register(t1);
Texture2D<float4>                   gbuf_nrm_tex   : register(t2);
Texture2D<float2>                   motion_tex     : register(t3);
Texture2D<float>                    prev_depth_tex : register(t4);
StructuredBuffer<InstanceData>      instances      : register(t5);
StructuredBuffer<DrawMeta>          draw_metas     : register(t6);
StructuredBuffer<RtMeshInfo>        rt_mesh_infos  : register(t7);
StructuredBuffer<RigidVertRaw>      mega_rigid_vb  : register(t8);
StructuredBuffer<PbrVertRaw>        mega_pbr_vb    : register(t9);
StructuredBuffer<uint>              mega_ib        : register(t10);
TextureCube<float4>                 env_pmrem      : register(t11);
StructuredBuffer<RestirGiReservoir> gi_res_in      : register(t12);
Texture2D<float4>                   bindless_tex[] : register(t0, space1);

SamplerState                        lin_samp       : register(s0);
SamplerState                        wrap_samp      : register(s1);

RWStructuredBuffer<RestirGiReservoir> gi_res_out   : register(u0);

uint gi_pcg(inout uint state) {
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float gi_rand(inout uint state) {
    return float(gi_pcg(state) & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

void gi_build_onb(float3 N, out float3 T, out float3 B) {
    float3 up = (abs(N.y) < 0.96) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    T = normalize(cross(up, N));
    B = cross(N, T);
}

float3 gi_sample_cosine_hemi(float3 N, float2 xi) {
    float r = sqrt(saturate(xi.x));
    float phi = 6.2831853 * xi.y;
    float z = sqrt(saturate(1.0 - xi.x));
    float3 T, B;
    gi_build_onb(N, T, B);
    return normalize(T * (r * cos(phi)) + B * (r * sin(phi)) + N * z);
}

RestirGiReservoir empty_gi_reservoir() {
    RestirGiReservoir r;
    r.sample_pos = float3(0.0, 0.0, 0.0);
    r.W          = 0.0;
    r.sample_nrm = float3(0.0, 1.0, 0.0);
    r.M          = 0.0;
    r.radiance   = float3(0.0, 0.0, 0.0);
    r.weight_sum = 0.0;
    return r;
}

float3 gi_reconstruct_world(float2 uv, float lin_z) {
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    float4 p_near = mul_col(scene.inv_view_proj, float4(ndc, 0.0, 1.0));
    float4 p_far  = mul_col(scene.inv_view_proj, float4(ndc, 1.0, 1.0));
    float3 wn = p_near.xyz / max(abs(p_near.w), 1e-6);
    float3 wf = p_far.xyz / max(abs(p_far.w), 1e-6);
    float3 rd = normalize(wf - wn);
    float4 fwd_f = mul_col(scene.inv_view_proj, float4(0.0, 0.0, 1.0, 1.0));
    float3 cam_fwd = normalize(fwd_f.xyz / max(abs(fwd_f.w), 1e-6) - scene.cam_pos.xyz);
    return scene.cam_pos.xyz + rd * (lin_z / max(dot(rd, cam_fwd), 0.15));
}

float eval_gi_target_pdf(float3 wp, float3 N, float3 sample_pos, float3 radiance) {
    float3 dir = sample_pos - wp;
    float d2 = dot(dir, dir);
    if (d2 < 1e-4) return 0.0;
    float ndl = saturate(dot(N, dir * rsqrt(d2)));
    float lum = dot(radiance, float3(0.2126, 0.7152, 0.0722));
    return lum * ndl;
}

void update_gi_reservoir(
    inout RestirGiReservoir r,
    float3 pos,
    float3 nrm,
    float3 rad,
    float weight,
    float cand_m,
    inout uint rng)
{
    if (!(weight > 0.0) || isnan(weight) || isinf(weight)) {
        r.M += cand_m;
        return;
    }
    r.weight_sum += weight;
    r.M += cand_m;
    if (gi_rand(rng) * r.weight_sum < weight) {
        r.sample_pos = pos;
        r.sample_nrm = nrm;
        r.radiance   = rad;
    }
}

bool trace_gi_visibility(float3 wp, float3 N, float3 target_pos) {
    float3 to_p = target_pos - wp;
    float dist = length(to_p);
    if (dist <= 0.25) return true;
    float3 dir = to_p / dist;
    if (dot(N, dir) <= 0.01) return false;

    RayDesc ray;
    ray.Origin    = wp + N * max(rtp.rt_denoise.w, 0.06);
    ray.Direction = dir;
    ray.TMin      = 0.05;
    ray.TMax      = max(dist - 0.30, 0.08);

    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, ray);
    q.Proceed();
    return q.CommittedStatus() != COMMITTED_TRIANGLE_HIT;
}

void shade_gi_secondary_hit(
    uint inst_id,
    uint prim_id,
    float2 bary,
    float3 hit_pos,
    float3 ray_dir,
    float hit_dist,
    out float3 out_nrm,
    out float3 out_rad)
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
        } else if (mi.mesh_kind == 0u) {
            RigidVertRaw v0 = mega_rigid_vb[mi.base_vertex + i0];
            RigidVertRaw v1 = mega_rigid_vb[mi.base_vertex + i1];
            RigidVertRaw v2 = mega_rigid_vb[mi.base_vertex + i2];
            local_n = v0.normal * w0 + v1.normal * w1 + v2.normal * w2;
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
    out_nrm = N;

    float3 base_tint = (dm.base_color.w > 0.5) ? dm.base_color.xyz : float3(1.0, 1.0, 1.0);
    float3 albedo = inst.color_emissive.xyz * base_tint;
    if ((mi.pbr_flags & 128u) != 0u) {
        float3 soil_a = (dot(scene.atmo_ground_tint.xyz, float3(1.0, 1.0, 1.0)) > 0.02)
            ? clamp(scene.atmo_ground_tint.xyz * 1.15, float3(0.06, 0.06, 0.06), float3(0.58, 0.58, 0.58))
            : float3(0.22, 0.24, 0.18);
        albedo = soil_a * base_tint;
    } else if ((mi.pbr_flags & 16384u) != 0u && mi.albedo_slot > 0u) {
        albedo *= bindless_tex[NonUniformResourceIndex(mi.albedo_slot)].SampleLevel(wrap_samp, hit_uv * max(dm.uv_scale, 0.01), 2.0).rgb;
    }
    albedo = clamp(albedo, float3(0.02, 0.02, 0.02), float3(0.88, 0.88, 0.88));

    float3 L_sun = normalize(scene.sun_dir_intensity.xyz);
    bool is_land = (scene.feature_flags & 128u) != 0u;
    float3 sun_col = is_land ? get_land_sun_color(scene) : (float3(1.18, 1.02, 0.86) * scene.sun_dir_intensity.w);
    float ndl = saturate(dot(N, L_sun));
    float vis = 1.0;
    // Phase 25: Skip secondary sun shadow ray for distant GI hits (>64u) to cut incoherent DXR ray volume!
    if (ndl > 0.04 && hit_dist <= 64.0) {
        RayDesc sh_ray;
        sh_ray.Origin    = hit_pos + N * 0.15;
        sh_ray.Direction = L_sun;
        sh_ray.TMin      = 0.08;
        sh_ray.TMax      = min(rtp.rt_tuning.z, 160.0);
        RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> sq;
        sq.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, sh_ray);
        sq.Proceed();
        if (sq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) vis = 0.0;
    }

    float3 sky_amb = env_pmrem.SampleLevel(lin_samp, N, 3.5).rgb;
    float3 emissive = dm.emissive_rgb.rgb * max(inst.color_emissive.w, 0.0);
    out_rad = safe_hdr3(albedo * (sun_col * ndl * vis * 0.92 + sky_amb * 0.45) + emissive, 8.0);
}

// ============================================================================
// Pass ReSTIR-GI-1: 1-Bounce RayQuery Path Sample + Motion-Vector Temporal Reuse
// ============================================================================
[numthreads(8, 8, 1)]
void cs_restir_gi_temporal(uint3 dtid : SV_DispatchThreadID) {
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
    if (lin_z <= z_near * 0.9 || lin_z >= z_far * 0.96 || rtp.rt_aux.z == 0u) {
        gi_res_out[flat_idx] = empty_gi_reservoir();
        return;
    }

    float4 gn = gbuf_nrm_tex.Load(int3(int2(full_px), 0));
    // Skip water pixels (handled directly by RT water refraction in cs_rt_trace)
    if (gn.w < -0.0005 && (rtp.rt_flags.x & 16u) != 0u) {
        gi_res_out[flat_idx] = empty_gi_reservoir();
        return;
    }
    float3 N = oct_decode(gn.xy);
    float2 uv = (float2(dtid.xy) + 0.5) / float2(float(tw), float(th));
    float3 wp = gi_reconstruct_world(uv, lin_z);

    uint rng = (dtid.x * 3571u + dtid.y * 7919u + rtp.rt_flags.w * 104729u) | 1u;
    gi_pcg(rng);

    bool reset = (rtp.rt_aux.y != 0u) || (scene.temporal_meta.w != 0u);
    bool phase11_cb = (rtp.rt_flags.x & 256u) != 0u;
    bool cb_trace_gi = !phase11_cb || reset || (((dtid.x ^ dtid.y ^ rtp.rt_flags.w) & 1u) == 0u);

    // Phase 25: 2x1 temporal checkerboard alternation for ReSTIR-GI (~50% fewer DXR bounce + shadow rays!).
    // Off-parity pixels reuse their temporally reprojected reservoir directly; disoccluded edges fall back to tracing!
    bool has_prev = false;
    RestirGiReservoir prev_r = empty_gi_reservoir();
    if (!reset) {
        float2 mv = motion_tex.SampleLevel(lin_samp, uv, 0.0);
        float2 prev_uv = uv + mv;
        if (prev_uv.x > 0.002 && prev_uv.x < 0.998 && prev_uv.y > 0.002 && prev_uv.y < 0.998) {
            float prev_z = prev_depth_tex.SampleLevel(lin_samp, prev_uv, 0.0);
            if (abs(lin_z - prev_z) / max(lin_z, 0.25) < 0.07) {
                uint2 prev_px = min(uint2(prev_uv * float2(float(tw), float(th))), uint2(tw - 1u, th - 1u));
                prev_r = gi_res_in[prev_px.y * tw + prev_px.x];
                has_prev = (prev_r.M > 0.0 && prev_r.W > 0.0);
            }
        }
    }

    if (!cb_trace_gi && has_prev) {
        prev_r.M = min(prev_r.M, 14.0);
        gi_res_out[flat_idx] = prev_r;
        return;
    }

    float2 xi = float2(gi_rand(rng), gi_rand(rng));
    float3 bounce_dir = gi_sample_cosine_hemi(N, xi);

    RayDesc ray;
    ray.Origin    = wp + N * max(rtp.rt_denoise.w, 0.08);
    ray.Direction = bounce_dir;
    ray.TMin      = 0.08;
    ray.TMax      = min(rtp.rt_tuning.z * 0.60, 128.0);

    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, ray);
    q.Proceed();

    RestirGiReservoir res = empty_gi_reservoir();
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        float hit_t = q.CommittedRayT();
        float3 hit_pos = ray.Origin + bounce_dir * hit_t;
        float3 hit_nrm;
        float3 hit_rad;
        shade_gi_secondary_hit(
            q.CommittedInstanceID(),
            q.CommittedPrimitiveIndex(),
            q.CommittedTriangleBarycentrics(),
            hit_pos,
            bounce_dir,
            hit_t,
            hit_nrm,
            hit_rad);

        // Cosine hemisphere PDF = ndl / PI -> initial weight = p_hat / pdf = luma(hit_rad) * PI
        float lum = dot(hit_rad, float3(0.2126, 0.7152, 0.0722));
        res.sample_pos = hit_pos;
        res.sample_nrm = hit_nrm;
        res.radiance   = hit_rad;
        res.weight_sum = lum * 3.14159265;
        res.M          = 1.0;
        float p_hat = eval_gi_target_pdf(wp, N, hit_pos, hit_rad);
        res.W = (p_hat > 1e-5) ? min(res.weight_sum / p_hat, 8.0) : 0.0;
    } else {
        // Subtle sky-occlusion sample (PMREM IBL already provides base ambient; keep sky miss subtle)
        float3 sky_rad = safe_hdr3(env_pmrem.SampleLevel(lin_samp, bounce_dir, 3.0).rgb * 0.08, 1.5);
        float3 vpos = wp + bounce_dir * 200.0;
        float lum = dot(sky_rad, float3(0.2126, 0.7152, 0.0722));
        res.sample_pos = vpos;
        res.sample_nrm = -bounce_dir;
        res.radiance   = sky_rad;
        res.weight_sum = lum * 3.14159265;
        res.M          = 1.0;
        float p_hat = eval_gi_target_pdf(wp, N, vpos, sky_rad);
        res.W = (p_hat > 1e-5) ? min(res.weight_sum / p_hat, 6.0) : 0.0;
    }

    // Motion-vector temporal reservoir reuse
    if (has_prev) {
        float clamp_m = min(prev_r.M, 14.0);
        float p_prev = eval_gi_target_pdf(wp, N, prev_r.sample_pos, prev_r.radiance);
        RestirGiReservoir comb = empty_gi_reservoir();
        float p_cur = eval_gi_target_pdf(wp, N, res.sample_pos, res.radiance);
        update_gi_reservoir(comb, res.sample_pos, res.sample_nrm, res.radiance, p_cur * res.W * res.M, res.M, rng);
        update_gi_reservoir(comb, prev_r.sample_pos, prev_r.sample_nrm, prev_r.radiance, p_prev * prev_r.W * clamp_m, clamp_m, rng);
        float p_fin = eval_gi_target_pdf(wp, N, comb.sample_pos, comb.radiance);
        comb.W = (p_fin > 1e-5 && comb.M > 0.0) ? min(comb.weight_sum / (p_fin * comb.M), 8.0) : 0.0;
        res = comb;
    }

    gi_res_out[flat_idx] = res;
}

// ============================================================================
// Pass ReSTIR-GI-2: Spatial Reservoir Reuse with Solid-Angle Jacobian -> rt_gi_raw_tex
// ============================================================================
// Only spatial writes the radiance texture; temporal binds the reservoir UAV alone.
RWTexture2D<float4> rt_gi_out : register(u1);

[numthreads(8, 8, 1)]
void cs_restir_gi_spatial(uint3 dtid : SV_DispatchThreadID) {
    uint tw = rtp.rt_flags.y;
    uint th = rtp.rt_flags.z;
    if (dtid.x >= tw || dtid.y >= th) return;
    uint flat_idx = dtid.y * tw + dtid.x;

    uint rw = max(rtp.rt_aux.w, 1u);
    uint rh = max(rtp.rt_aux2.x, 1u);
    bool half_res = (rtp.rt_flags.x & 8u) != 0u;
    uint2 full_px = half_res ? min(dtid.xy * 2u, uint2(rw - 1u, rh - 1u)) : min(dtid.xy, uint2(rw - 1u, rh - 1u));

    float4 gn = gbuf_nrm_tex.Load(int3(int2(full_px), 0));
    // Preserve DXR Water refraction already written into rt_gi_raw_tex by cs_rt_trace!
    if (gn.w < -0.0005 && (rtp.rt_flags.x & 16u) != 0u) {
        gi_res_out[flat_idx] = empty_gi_reservoir();
        return;
    }

    float z_near = asfloat(rtp.rt_aux2.y);
    float z_far  = asfloat(rtp.rt_aux2.z);
    float lin_z  = lin_depth_tex.Load(int3(int2(full_px), 0));
    if (lin_z <= z_near * 0.9 || lin_z >= z_far * 0.96 || rtp.rt_aux.z == 0u) {
        gi_res_out[flat_idx] = empty_gi_reservoir();
        rt_gi_out[dtid.xy] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    float3 N = oct_decode(gn.xy);
    float2 uv = (float2(dtid.xy) + 0.5) / float2(float(tw), float(th));
    float3 wp = gi_reconstruct_world(uv, lin_z);

    uint rng = (dtid.x * 65537u + dtid.y * 131071u + (rtp.rt_flags.w + 31u) * 524287u) | 1u;
    gi_pcg(rng);

    RestirGiReservoir center = gi_res_in[flat_idx];
    RestirGiReservoir comb = empty_gi_reservoir();
    float3 orig_pos = center.sample_pos;

    if (center.M > 0.0 && center.W > 0.0) {
        float p_c = eval_gi_target_pdf(wp, N, center.sample_pos, center.radiance);
        update_gi_reservoir(comb, center.sample_pos, center.sample_nrm, center.radiance, p_c * center.W * center.M, center.M, rng);
    } else {
        comb.M += center.M;
    }

    uint spatial_n = ((rtp.rt_flags.x & 128u) != 0u) ? 3u : 0u;
    for (uint s = 0u; s < spatial_n; ++s) {
        float ang = gi_rand(rng) * 6.2831853;
        float rad = sqrt(gi_rand(rng)) * 12.0;
        int2 q = clamp(int2(dtid.xy) + int2(round(cos(ang) * rad), round(sin(ang) * rad)),
                       int2(0, 0), int2(int(tw) - 1, int(th) - 1));
        uint2 fq = half_res ? min(uint2(q) * 2u, uint2(rw - 1u, rh - 1u)) : min(uint2(q), uint2(rw - 1u, rh - 1u));
        float z_q = lin_depth_tex.Load(int3(int2(fq), 0));
        if (abs(lin_z - z_q) / max(lin_z, 0.25) > 0.06) continue;
        float4 gn_q = gbuf_nrm_tex.Load(int3(int2(fq), 0));
        if (gn_q.w < -0.0005 && (rtp.rt_flags.x & 16u) != 0u) continue;
        float3 n_q = oct_decode(gn_q.xy);
        if (dot(N, n_q) < 0.84) continue;

        RestirGiReservoir nr = gi_res_in[uint(q.y) * tw + uint(q.x)];
        if (nr.M <= 0.0 || nr.W <= 0.0) continue;

        // Solid-angle Jacobian shift from neighbor position wq -> current wp
        float2 uv_q = (float2(q) + 0.5) / float2(float(tw), float(th));
        float3 wq = gi_reconstruct_world(uv_q, z_q);
        float3 to_c = nr.sample_pos - wp;
        float3 to_q = nr.sample_pos - wq;
        float d2_c = max(dot(to_c, to_c), 0.04);
        float d2_q = max(dot(to_q, to_q), 0.04);
        float cos_c = abs(dot(nr.sample_nrm, -to_c * rsqrt(d2_c)));
        float cos_q = max(abs(dot(nr.sample_nrm, -to_q * rsqrt(d2_q))), 0.08);
        float jac = clamp((cos_c / cos_q) * (d2_q / d2_c), 0.1, 4.0);

        float p_n = eval_gi_target_pdf(wp, N, nr.sample_pos, nr.radiance);
        float nm = min(nr.M, 10.0);
        update_gi_reservoir(comb, nr.sample_pos, nr.sample_nrm, nr.radiance, (p_n / max(jac, 0.1)) * nr.W * nm, nm, rng);
    }

    float3 out_gi = float3(0.0, 0.0, 0.0);
    float  out_hit = 0.0;
    if (comb.M > 0.0) {
        float p_fin = eval_gi_target_pdf(wp, N, comb.sample_pos, comb.radiance);
        comb.W = (p_fin > 1e-5) ? min(comb.weight_sum / (p_fin * comb.M), 8.0) : 0.0;
        float3 dp = comb.sample_pos - orig_pos;
        bool adopted = (dot(dp, dp) > 1e-4);
        if (comb.W > 0.0 && (!adopted || trace_gi_visibility(wp, N, comb.sample_pos))) {
            float3 dir = normalize(comb.sample_pos - wp);
            float ndl = saturate(dot(N, dir));
            out_gi = comb.radiance * (ndl * comb.W * (1.0 / 3.14159265));
            out_hit = 1.0;
        } else if (adopted) {
            comb.W = 0.0;
        }
    }

    comb.M = min(comb.M, 16.0);
    gi_res_out[flat_idx] = comb;
    rt_gi_out[dtid.xy] = float4(safe_hdr3(out_gi, 6.0), out_hit);
}
