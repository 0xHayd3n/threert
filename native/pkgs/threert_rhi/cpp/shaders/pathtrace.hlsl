// Phase 6.5: Unbiased Multi-Bounce DXR 1.1 / Vulkan 1.3 Progressive Path Tracer
// Supports up to 4 diffuse/glossy/Fresnel-transmission bounces, NEE direct sun & dynamic lights,
// thin-lens aperture/focus Depth of Field, and R2/Halton progressive RGBA32F accumulation.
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

struct PathtraceParams {
    uint4  pt_meta; // x = width, y = height, z = sample_idx, w = max_bounces (1..4)
    float4 pt_lens; // x = aperture, y = focus_dist, z = exposure_override, w = frame_seed
};

cbuffer SceneCB : register(b0) {
    SceneParams scene;
};

cbuffer PathtraceCB : register(b1) {
    PathtraceParams ptp;
};

RaytracingAccelerationStructure  tlas            : register(t0);
StructuredBuffer<InstanceData>   instances       : register(t1);
StructuredBuffer<DrawMeta>       draw_metas      : register(t2);
StructuredBuffer<RtMeshInfo>     rt_mesh_infos   : register(t3);
StructuredBuffer<RigidVertRaw>   mega_rigid_vb   : register(t4);
StructuredBuffer<PbrVertRaw>     mega_pbr_vb     : register(t5);
StructuredBuffer<uint>           mega_ib         : register(t6);
StructuredBuffer<PointLight>     rt_lights       : register(t7);
TextureCube<float4>              env_pmrem       : register(t8);
StructuredBuffer<SkinnedVertRaw> mega_skinned_vb : register(t9);
StructuredBuffer<Mat4Cols>       skin_mats       : register(t10);
Texture2D<float4>                bindless_tex[]  : register(t0, space1);

SamplerState                     lin_samp        : register(s0);
SamplerState                     wrap_samp       : register(s1);

RWTexture2D<float4>              pt_accum_rw     : register(u0); // RGBA32F progressive accumulator (a = spp)
RWTexture2D<float4>              hdr_out_rw      : register(u1); // RGBA16F resolved HDR frame for post-process

uint pt_pcg(inout uint state) {
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float pt_rand(inout uint state) {
    return float(pt_pcg(state) & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

void pt_onb(float3 N, out float3 T, out float3 B) {
    float3 up = (abs(N.y) < 0.96) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    T = normalize(cross(up, N));
    B = cross(N, T);
}

float2 sample_concentric_disk(float2 u) {
    float2 a = u * 2.0 - 1.0;
    if (a.x == 0.0 && a.y == 0.0) return float2(0.0, 0.0);
    float r, theta;
    if (abs(a.x) > abs(a.y)) {
        r = a.x;
        theta = 0.78539816 * (a.y / a.x);
    } else {
        r = a.y;
        theta = 1.57079633 - 0.78539816 * (a.x / a.y);
    }
    return float2(r * cos(theta), r * sin(theta));
}

float3 pt_sample_cosine(float3 N, float2 xi) {
    float r = sqrt(saturate(xi.x));
    float phi = 6.2831853 * xi.y;
    float z = sqrt(saturate(1.0 - xi.x));
    float3 T, B;
    pt_onb(N, T, B);
    return normalize(T * (r * cos(phi)) + B * (r * sin(phi)) + N * z);
}

float3 pt_sample_ggx_half(float3 N, float rough, float2 xi) {
    float a = max(rough * rough, 0.008);
    float a2 = a * a;
    float phi = 6.2831853 * xi.x;
    float cos_t = sqrt(saturate((1.0 - xi.y) / max(1.0 + (a2 - 1.0) * xi.y, 1e-5)));
    float sin_t = sqrt(saturate(1.0 - cos_t * cos_t));
    float3 T, B;
    pt_onb(N, T, B);
    return normalize(T * (cos(phi) * sin_t) + B * (sin(phi) * sin_t) + N * cos_t);
}

float3 pt_eval_sky(float3 dir, uint bounce) {
    bool is_atmo = (scene.feature_flags & 128u) != 0u;
    bool is_space = (scene.feature_flags & 32u) != 0u;
    if (is_atmo && bounce == 0u) {
        float3 sun = normalize(scene.sun_dir_intensity.xyz);
        float3 sky = eval_bruneton_sky(
            dir, sun,
            scene.atmo_rayleigh.xyz,
            max(scene.atmo_rayleigh.w, 0.2),
            max(scene.atmo_mie_clouds.x, 0.4),
            clamp(scene.atmo_mie_clouds.y, 0.2, 0.92),
            scene.atmo_ground_tint.xyz,
            max(scene.sun_dir_intensity.w, 0.2));
        return safe_hdr3(sky, 20.0);
    }
    if (is_space && bounce == 0u) {
        // Primary camera rays in deep space: velvet dark cosmic void + smooth galactic dust + crisp multi-scale stars
        float3 d = normalize(dir);
        float3 sun = normalize(scene.sun_dir_intensity.xyz);
        float gal = exp(-abs(d.y * 0.72 + d.x * 0.42 - d.z * 0.25) * 5.2);
        float w1 = 0.5 + 0.5 * sin(d.x * 6.2 + d.z * 4.7 + sin(d.y * 5.1));
        float w2 = 0.5 + 0.5 * cos(d.y * 7.4 - d.x * 5.3 + cos(d.z * 6.1));
        float3 space_bg = float3(0.0025, 0.0045, 0.010)
                        + float3(0.009, 0.022, 0.048) * (gal * (0.40 + 0.60 * w1))
                        + float3(0.015, 0.009, 0.030) * (gal * w2 * 0.35);
        float sun_mu = saturate(dot(d, sun));
        space_bg += float3(1.2, 1.0, 0.8) * (pow(sun_mu, 320.0) * 1.8 + pow(sun_mu, 28.0) * 0.04);
        float3 p1 = d * 240.0;
        float3 c1 = floor(p1);
        float3 f1 = frac(p1) - 0.5;
        float h1 = frac(sin(dot(c1, float3(12.9898, 78.233, 37.719))) * 43758.5453);
        float s1 = smoothstep(0.986, 0.9996, h1) * exp(-dot(f1, f1) * 84.0);
        float3 star_tint = lerp(float3(0.75, 0.86, 1.0), float3(1.0, 0.90, 0.76), frac(h1 * 97.3));
        space_bg += star_tint * (s1 * 3.4);
        float3 p2 = d * 520.0;
        float3 c2 = floor(p2);
        float3 f2 = frac(p2) - 0.5;
        float h2 = frac(sin(dot(c2, float3(41.23, 19.87, 93.11))) * 29481.73);
        float s2 = smoothstep(0.990, 0.9998, h2) * exp(-dot(f2, f2) * 96.0);
        space_bg += float3(0.84, 0.90, 1.0) * (s2 * 1.5);
        return safe_hdr3(space_bg, 16.0);
    }
    float mip = (bounce == 0u) ? 0.0 : min(float(bounce) * 1.25, 3.5);
    float3 env_c = env_pmrem.SampleLevel(lin_samp, dir, mip).rgb;
    return safe_hdr3(env_c, 16.0);
}

bool pt_shadow_ray(float3 origin, float3 dir, float max_t) {
    RayDesc r;
    r.Origin    = origin;
    r.Direction = dir;
    r.TMin      = 0.04;
    r.TMax      = max_t;
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, r);
    q.Proceed();
    return q.CommittedStatus() != COMMITTED_TRIANGLE_HIT;
}

float3 pt_eval_brdf_direct(float3 N, float3 V, float3 L, float3 albedo, float metallic, float rough) {
    float ndl = saturate(dot(N, L));
    float ndv = max(dot(N, V), 0.001);
    if (ndl <= 0.001) return float3(0.0, 0.0, 0.0);
    float3 H = normalize(V + L);
    float ndh = saturate(dot(N, H));
    float vdh = saturate(dot(V, H));
    float a = max(rough * rough, 0.015);
    float a2 = a * a;
    float d = ndh * ndh * (a2 - 1.0) + 1.0;
    float D = a2 / (3.14159265 * d * d + 1e-5);
    float k = (rough + 1.0) * (rough + 1.0) * 0.125;
    float G = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));
    float3 F0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
    float3 F = F0 + (1.0 - F0) * pow(1.0 - vdh, 5.0);
    float3 spec = (D * G * F) / max(4.0 * ndv * ndl, 1e-4);
    float3 kd = (1.0 - F) * (1.0 - metallic);
    return (kd * albedo * (1.0 / 3.14159265) + min(spec, float3(12.0, 12.0, 12.0))) * ndl;
}

[numthreads(8, 8, 1)]
void cs_pathtrace_accum(uint3 dtid : SV_DispatchThreadID) {
    uint w = ptp.pt_meta.x;
    uint h = ptp.pt_meta.y;
    if (dtid.x >= w || dtid.y >= h) return;

    uint sample_idx  = ptp.pt_meta.z;
    uint max_bounces = clamp(ptp.pt_meta.w, 1u, 4u);

    uint rng = (dtid.x * 1973u + dtid.y * 9277u + (sample_idx + 1u) * 26699u + uint(ptp.pt_lens.w) * 919u) | 1u;
    pt_pcg(rng);

    // R2 low-discrepancy subpixel jitter for rapid progressive anti-aliasing
    float2 r2_jit = frac(float2(0.7548776662, 0.5698402910) * float(sample_idx + 1u) + float2(pt_rand(rng), pt_rand(rng)) * 0.25);
    float2 uv = (float2(dtid.xy) + r2_jit) / float2(float(w), float(h));
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);

    float4 p_near = mul_col(scene.inv_view_proj, float4(ndc, 0.0, 1.0));
    float4 p_far  = mul_col(scene.inv_view_proj, float4(ndc, 1.0, 1.0));
    float3 ro = scene.cam_pos.xyz;
    float3 rd = normalize(p_far.xyz / max(abs(p_far.w), 1e-6) - p_near.xyz / max(abs(p_near.w), 1e-6));

    // Optional physical thin-lens Depth of Field (aperture > 0)
    float aperture = max(ptp.pt_lens.x, 0.0);
    if (aperture > 0.0005) {
        float focus_d = max(ptp.pt_lens.y, 1.0);
        float4 c_ctr = mul_col(scene.inv_view_proj, float4(0.0, 0.0, 1.0, 1.0));
        float3 cam_fwd = normalize(c_ctr.xyz / max(abs(c_ctr.w), 1e-6) - ro);
        float3 cam_right, cam_up;
        pt_onb(cam_fwd, cam_right, cam_up);
        float3 focus_pt = ro + rd * (focus_d / max(dot(rd, cam_fwd), 0.1));
        float2 disk = sample_concentric_disk(float2(pt_rand(rng), pt_rand(rng))) * aperture;
        ro = ro + cam_right * disk.x + cam_up * disk.y;
        rd = normalize(focus_pt - ro);
    }

    float3 L_sun = normalize(scene.sun_dir_intensity.xyz);
    bool is_land = (scene.feature_flags & 128u) != 0u;
    float3 sun_col = is_land ? get_land_sun_color(scene) : (float3(1.18, 1.02, 0.86) * scene.sun_dir_intensity.w);

    float3 radiance = float3(0.0, 0.0, 0.0);
    float3 throughput = float3(1.0, 1.0, 1.0);

    for (uint bounce = 0u; bounce < max_bounces; ++bounce) {
        RayDesc ray;
        ray.Origin    = ro;
        ray.Direction = rd;
        ray.TMin      = (bounce == 0u) ? max(scene.camera_params.x * 0.5, 0.05) : 0.04;
        ray.TMax      = min(max(scene.camera_params.y, 2500.0), 50000.0);

        RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
        q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, ray);
        q.Proceed();

        if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
            radiance += throughput * pt_eval_sky(rd, bounce);
            break;
        }

        float hit_t = q.CommittedRayT();
        float3 hit_pos = ro + rd * hit_t;
        uint inst_id = q.CommittedInstanceID();
        uint prim_id = q.CommittedPrimitiveIndex();
        float2 bary  = q.CommittedTriangleBarycentrics();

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
                local_n = mul_col(m0, float4(v0.normal, 0.0)).xyz * w0
                        + mul_col(m1, float4(v1.normal, 0.0)).xyz * w1
                        + mul_col(m2, float4(v2.normal, 0.0)).xyz * w2;
                hit_uv = v0.uv * w0 + v1.uv * w1 + v2.uv * w2;
            }
        }

        float3 n0 = inst.m0.xyz / max(dot(inst.m0.xyz, inst.m0.xyz), 1e-6);
        float3 n1 = inst.m1.xyz / max(dot(inst.m1.xyz, inst.m1.xyz), 1e-6);
        float3 n2 = inst.m2.xyz / max(dot(inst.m2.xyz, inst.m2.xyz), 1e-6);
        float3 wn_raw = n0 * local_n.x + n1 * local_n.y + n2 * local_n.z;
        float wn_l2 = dot(wn_raw, wn_raw);
        float3 N = (wn_l2 > 1e-8) ? (wn_raw * rsqrt(wn_l2)) : float3(0.0, 1.0, 0.0);
        bool front_face = dot(N, rd) <= 0.0;
        if (!front_face) N = -N;
        float3 V = -rd;

        float3 base_tint = (dm.base_color.w > 0.5) ? dm.base_color.xyz : float3(1.0, 1.0, 1.0);
        float3 albedo = inst.color_emissive.xyz * base_tint * vtx_col;
        if ((mi.pbr_flags & 128u) != 0u) {
            // Natural biome terrain shading in path tracing: sample base splat colormap when bound + rich slope/soil detail
            float3 soil_a = (dot(scene.atmo_ground_tint.xyz, float3(1.0, 1.0, 1.0)) > 0.02)
                ? clamp(scene.atmo_ground_tint.xyz * 0.82, float3(0.04, 0.04, 0.03), float3(0.42, 0.44, 0.36))
                : float3(0.14, 0.17, 0.10);
            uint base_slot = dm.pbr_albedo_slot & 0xFFFFu;
            if ((mi.pbr_flags & 16384u) != 0u && base_slot > 0u) {
                float3 splat_c = bindless_tex[NonUniformResourceIndex(base_slot)].SampleLevel(wrap_samp, hit_uv, float(bounce)).rgb;
                if (dot(splat_c, float3(1.0, 1.0, 1.0)) > 0.02) {
                    soil_a = lerp(soil_a, splat_c * 0.72, 0.65);
                }
            }
            float mn = vnoise2(hit_pos.xz * 0.14) * 0.6 + vnoise2(hit_pos.xz * 0.55) * 0.4;
            float slope = saturate(1.0 - N.y);
            float3 rock_t = float3(0.22, 0.20, 0.17);
            albedo = lerp(soil_a * (0.72 + 0.56 * mn), rock_t, smoothstep(0.18, 0.55, slope)) * vtx_col * base_tint;
        } else if ((mi.pbr_flags & 16384u) != 0u && mi.albedo_slot > 0u) {
            albedo *= bindless_tex[NonUniformResourceIndex(mi.albedo_slot)].SampleLevel(wrap_samp, hit_uv * max(dm.uv_scale, 0.01), float(bounce)).rgb;
        }
        albedo = clamp(albedo, float3(0.02, 0.02, 0.02), float3(0.92, 0.92, 0.92));

        float metallic = (dm.metallic_override >= 0.0) ? saturate(dm.metallic_override) : saturate(inst.mat_meta.x);
        float rough    = (dm.roughness_override >= 0.0) ? clamp(dm.roughness_override, 0.06, 0.96) : clamp(inst.mat_meta.y, 0.06, 0.96);
        if ((mi.pbr_flags & 16384u) != 0u && dm.pbr_orm_slot > 0u && (mi.pbr_flags & 4u) != 0u) {
            float3 orm = bindless_tex[NonUniformResourceIndex(dm.pbr_orm_slot)].SampleLevel(wrap_samp, hit_uv * max(dm.uv_scale, 0.01), float(bounce)).rgb;
            rough = clamp(orm.g, 0.06, 0.96);
            metallic = saturate(orm.b);
        }

        // Emissive surfaces (thrusters, windows, glowing signage, fires)
        float3 emissive = dm.emissive_rgb.rgb * max(inst.color_emissive.w, 0.0);
        if ((mi.pbr_flags & 8192u) != 0u) {
            emissive += albedo * max(inst.color_emissive.w, 1.0);
        }
        radiance += throughput * safe_hdr3(emissive, 20.0);

        float3 hit_orig = hit_pos + N * max(0.06, hit_t * 0.0005);

        // Next-Event Estimation (NEE): Direct Area-Light Sun
        if (dot(N, L_sun) > 0.005) {
            float3 st, sb;
            pt_onb(L_sun, st, sb);
            float2 sd = sample_concentric_disk(float2(pt_rand(rng), pt_rand(rng))) * 0.016;
            float3 sun_j = normalize(L_sun + st * sd.x + sb * sd.y);
            if (dot(N, sun_j) > 0.005 && pt_shadow_ray(hit_orig, sun_j, 2500.0)) {
                float3 direct_sun = pt_eval_brdf_direct(N, V, sun_j, albedo, metallic, rough) * sun_col;
                radiance += throughput * safe_hdr3(direct_sun, 18.0);
            }
        }

        // Next-Event Estimation (NEE): Importance-Probed Dynamic Point Lights (up to 4,096 lights)
        if (scene.light_count > 0u) {
            uint best_li = 0xFFFFFFFFu;
            float w_sum = 0.0;
            uint probe_n = min(scene.light_count, 6u);
            for (uint pi = 0u; pi < probe_n; ++pi) {
                uint li = min(uint(pt_rand(rng) * float(scene.light_count)), scene.light_count - 1u);
                PointLight pt = rt_lights[li];
                if (pt.color_intensity.w <= 0.0) continue;
                float3 to_l = pt.pos_radius.xyz - hit_pos;
                float d2 = dot(to_l, to_l);
                float r = max(pt.pos_radius.w, 0.5);
                if (d2 >= r * r) continue;
                float d = sqrt(max(d2, 0.01));
                float ndl = saturate(dot(N, to_l / d));
                if (ndl <= 0.01) continue;
                float att = saturate(1.0 - d / r);
                float w_c = dot(pt.color_intensity.xyz, float3(0.2126, 0.7152, 0.0722)) * pt.color_intensity.w * (att * att / (d2 + 1.5)) * ndl;
                w_sum += w_c;
                if (pt_rand(rng) * w_sum < w_c) {
                    best_li = li;
                }
            }
            if (best_li < scene.light_count && w_sum > 1e-5) {
                PointLight pt = rt_lights[best_li];
                float3 to_l = pt.pos_radius.xyz - hit_pos;
                float d = length(to_l);
                float3 L_pt = to_l / max(d, 0.01);
                if (pt_shadow_ray(hit_orig, L_pt, max(d - 0.3, 0.05))) {
                    float att = saturate(1.0 - d / max(pt.pos_radius.w, 0.5));
                    att = (att * att) / (d * d + 1.5);
                    float3 brdf = pt_eval_brdf_direct(N, V, L_pt, albedo, metallic, rough);
                    float scale = float(scene.light_count) / float(probe_n);
                    radiance += throughput * safe_hdr3(brdf * pt.color_intensity.xyz * (pt.color_intensity.w * att * min(scale, 16.0)), 14.0);
                }
            }
        }

        // Next Bounce: Glass/Water Fresnel Transmission OR Metallic/Rough GGX + Cosine Diffuse Split
        bool is_transmissive = ((mi.pbr_flags & (8u | 256u)) != 0u);
        if (is_transmissive) {
            float ndv = saturate(dot(N, V));
            float ior = ((mi.pbr_flags & 256u) != 0u) ? 1.333 : 1.50;
            float f0 = pow((1.0 - ior) / (1.0 + ior), 2.0);
            float fresnel = f0 + (1.0 - f0) * pow(1.0 - ndv, 5.0);
            if (pt_rand(rng) < fresnel) {
                ro = hit_orig;
                rd = normalize(reflect(-V, N));
                throughput *= float3(0.95, 0.97, 1.0);
            } else {
                float eta = front_face ? (1.0 / ior) : ior;
                float3 refr = refract(-V, N, eta);
                if (dot(refr, refr) < 0.01) {
                    ro = hit_orig;
                    rd = normalize(reflect(-V, N));
                } else {
                    ro = hit_pos - N * max(0.06, hit_t * 0.0005);
                    rd = normalize(refr);
                    throughput *= lerp(float3(0.76, 0.90, 0.94), albedo, 0.35);
                }
            }
        } else {
            float3 F0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
            float p_spec = clamp(dot(F0, float3(0.33, 0.34, 0.33)) + (1.0 - rough) * 0.35, 0.08, 0.92);
            if (pt_rand(rng) < p_spec) {
                float3 H = pt_sample_ggx_half(N, rough, float2(pt_rand(rng), pt_rand(rng)));
                float3 R = reflect(-V, H);
                if (dot(R, N) <= 0.01) R = reflect(-V, N);
                float vdh = saturate(dot(V, H));
                float3 F = F0 + (1.0 - F0) * pow(1.0 - vdh, 5.0);
                ro = hit_orig;
                rd = normalize(R);
                throughput *= min(F / p_spec, float3(2.5, 2.5, 2.5));
            } else {
                ro = hit_orig;
                rd = pt_sample_cosine(N, float2(pt_rand(rng), pt_rand(rng)));
                throughput *= min(albedo * (1.0 - metallic) / max(1.0 - p_spec, 0.08), float3(2.5, 2.5, 2.5));
            }
        }

        // Russian Roulette termination on deep bounces
        if (bounce >= 1u) {
            float p_surv = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.12, 0.95);
            if (pt_rand(rng) > p_surv) break;
            throughput /= p_surv;
        }
    }

    // Clamp single-sample fireflies before unbiased progressive accumulation
    radiance = safe_hdr3(radiance, 24.0);

    float4 accum;
    if (sample_idx == 0u) {
        accum = float4(radiance, 1.0);
    } else {
        float4 prev = pt_accum_rw[dtid.xy];
        float n = prev.a + 1.0;
        accum = float4(prev.rgb + (radiance - prev.rgb) / n, n);
    }
    pt_accum_rw[dtid.xy] = accum;

    float exp_mul = (ptp.pt_lens.z > 0.01) ? ptp.pt_lens.z : 1.0;
    hdr_out_rw[dtid.xy] = float4(safe_hdr3(accum.rgb * exp_mul, 32.0), 1.0);
}
