// Phase 12.2 + Phase 21.1: GPU Compute Matrix-Palette Skinning & Analytic Two-Bone IK (`cs_skin_pose`)
// Dual-compiled via DXC (-WX -O3) to DXIL (D3D12 SM 6.6) and Vulkan 1.3 SPIR-V.
// Evaluates skeletal keyframe interpolation, optional 2-clip cross-fade blending,
// bone hierarchy concatenation, optional real-time analytic 2-bone leg IK with
// pelvis drop + GPU crater displacement sampling + ankle slope alignment, and
// inverse-bind multiplication entirely on GPU, writing directly into `skin_mats_buf`
// & `prev_skin_mats_buf`.
#include "common.hlsli"

static const uint SKIN_MAX_BONES = 128u;
static const uint SKIN_MAX_SLOTS = 2048u;
static const uint SKIN_INVALID_CLIP = 0xFFFFFFFFu;
static const uint SKIN_INVALID_BONE = 0xFFFFFFFFu;

struct GpuSkinRigBone {
    float3   rest_pos;
    int      parent_index;
    float4   rest_quat;
    float3   rest_scale;
    uint     flags;
    Mat4Cols inv_bind_mat;
};

struct GpuSkinRigHeader {
    uint bone_offset;
    uint bone_count;
    uint map_offset;
    uint map_count;
};

struct GpuSkinClipHeader {
    uint  key_offset;
    uint  bone_count;
    uint  frame_count;
    float fps;
};

struct GpuSkinKeyframe {
    float4 pos_vis; // xyz = local translation, w = visibility (>= 0.5 visible)
    float4 quat;    // xyzw = normalized local quaternion
};

struct GpuSkinEvalReq {
    uint  skin_slot;
    uint  rig_id;
    uint  clip_a;
    uint  frame_a0;
    uint  frame_a1;
    float alpha_a;
    uint  clip_b;
    uint  frame_b0;
    uint  frame_b1;
    float alpha_b;
    float blend_weight;
    uint  flags; // bit0 = reset_prev, bit1 = use_bone_map
};

// Matches TrRhiSkinIkChain (80 bytes, @repr(C, nopad))
struct GpuSkinIkChain {
    uint   skin_slot;
    uint   pelvis_bone;
    uint   hip_bone;
    uint   knee_bone;
    uint   ankle_bone;
    uint   flags; // bit0=active, bit1=crater_tex, bit2=ankle_slope, bit3=y_up
    float  weight;
    float  pelvis_drop;
    float3 target_model;
    float  max_reach_frac;
    float3 pole_model;
    float  ankle_slope_pitch;
    float2 foot_world_xz;
    float  ankle_slope_roll;
    float  crater_scale;
};

struct SkinPoseParams {
    uint   eval_count;
    uint   rig_count;
    uint   clip_count;
    uint   ik_flags;      // bit0 = gpu_ik_enabled, bit1 = gpu_ik_crater_sample
    float4 crater_bounds; // x=world_min_x, y=world_min_z, z=inv_world_span, w=depth_scale
};

cbuffer SkinPoseCB : register(b0) {
    SkinPoseParams g_params;
};

StructuredBuffer<GpuSkinRigBone>    g_rig_bones     : register(t0);
StructuredBuffer<GpuSkinRigHeader>  g_rig_headers   : register(t1);
StructuredBuffer<uint>              g_bone_maps     : register(t2);
StructuredBuffer<GpuSkinClipHeader> g_clip_hdrs     : register(t3);
StructuredBuffer<GpuSkinKeyframe>   g_keyframes     : register(t4);
StructuredBuffer<GpuSkinEvalReq>    g_eval_reqs     : register(t5);
StructuredBuffer<GpuSkinIkChain>    g_ik_chains     : register(t6);
Texture2D<float4>                   g_crater_tex    : register(t7);
StructuredBuffer<uint2>             g_slot_ik_range : register(t8);

SamplerState g_clamp_sampler : register(s0);

RWStructuredBuffer<Mat4Cols> g_skin_mats      : register(u0);
RWStructuredBuffer<Mat4Cols> g_prev_skin_mats : register(u1);

groupshared Mat4Cols gs_local[SKIN_MAX_BONES];
groupshared Mat4Cols gs_world[SKIN_MAX_BONES];
groupshared int      gs_parent[SKIN_MAX_BONES];
groupshared uint     gs_hidden_local[SKIN_MAX_BONES];
groupshared uint     gs_hidden_world[SKIN_MAX_BONES];
groupshared uint     gs_pelvis_bone;
groupshared float3   gs_pelvis_shift;
groupshared float3   gs_ankle_delta[16];
groupshared uint     gs_ankle_bone_id[16];
groupshared uint     gs_ankle_count;

float4 quat_normalize_safe(float4 q) {
    float l2 = dot(q, q);
    if (!isfinite(l2) || l2 < 1e-10) return float4(0.0, 0.0, 0.0, 1.0);
    return q * rsqrt(l2);
}

float4 quat_mul(float4 a, float4 b) {
    return float4(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
    );
}

float4 quat_from_to(float3 u, float3 v) {
    float d = clamp(dot(u, v), -1.0, 1.0);
    if (d > 0.99995) return float4(0.0, 0.0, 0.0, 1.0);
    if (d < -0.99995) {
        float3 ortho = (abs(u.x) < 0.85) ? float3(1.0, 0.0, 0.0) : float3(0.0, 1.0, 0.0);
        float3 ax = normalize(cross(u, ortho));
        return float4(ax, 0.0);
    }
    float3 c = cross(u, v);
    return quat_normalize_safe(float4(c, 1.0 + d));
}

float4 quat_from_axis_angle(float3 ax, float ang) {
    float ha = ang * 0.5;
    return float4(ax * sin(ha), cos(ha));
}

float3 quat_rotate_vec(float4 q, float3 v) {
    float3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

float4 quat_slerp_fast(float4 a, float4 b, float t) {
    float d = dot(a, b);
    if (d < 0.0) {
        b = -b;
        d = -d;
    }
    if (d > 0.96) {
        return quat_normalize_safe(lerp(a, b, t));
    }
    float cos_t = clamp(d, -1.0, 1.0);
    float theta = acos(cos_t);
    float sin_t = max(sin(theta), 1e-5);
    float w0 = sin((1.0 - t) * theta) / sin_t;
    float w1 = sin(t * theta) / sin_t;
    return quat_normalize_safe(a * w0 + b * w1);
}

Mat4Cols compose_trs_col(float3 p, float4 q, float3 s) {
    float x = q.x, y = q.y, z = q.z, w = q.w;
    float x2 = x + x, y2 = y + y, z2 = z + z;
    float xx = x * x2, xy = x * y2, xz = x * z2;
    float yy = y * y2, yz = y * z2, zz = z * z2;
    float wx = w * x2, wy = w * y2, wz = w * z2;

    Mat4Cols m;
    m.c0 = float4((1.0 - (yy + zz)) * s.x, (xy + wz) * s.x,         (xz - wy) * s.x,         0.0);
    m.c1 = float4((xy - wz) * s.y,         (1.0 - (xx + zz)) * s.y, (yz + wx) * s.y,         0.0);
    m.c2 = float4((xz + wy) * s.z,         (yz - wx) * s.z,         (1.0 - (xx + yy)) * s.z, 0.0);
    m.c3 = float4(p.x,                     p.y,                     p.z,                     1.0);
    return m;
}

Mat4Cols rotate_mat4_basis(Mat4Cols m, float4 q) {
    Mat4Cols o = m;
    o.c0 = float4(quat_rotate_vec(q, m.c0.xyz), 0.0);
    o.c1 = float4(quat_rotate_vec(q, m.c1.xyz), 0.0);
    o.c2 = float4(quat_rotate_vec(q, m.c2.xyz), 0.0);
    return o;
}

Mat4Cols mul_mat4_col(Mat4Cols A, Mat4Cols B) {
    Mat4Cols O;
    O.c0 = mul_col(A, B.c0);
    O.c1 = mul_col(A, B.c1);
    O.c2 = mul_col(A, B.c2);
    O.c3 = mul_col(A, B.c3);
    return O;
}

Mat4Cols identity_mat4_col() {
    Mat4Cols m;
    m.c0 = float4(1.0, 0.0, 0.0, 0.0);
    m.c1 = float4(0.0, 1.0, 0.0, 0.0);
    m.c2 = float4(0.0, 0.0, 1.0, 0.0);
    m.c3 = float4(0.0, 0.0, 0.0, 1.0);
    return m;
}

bool bone_has_ancestor(uint b, uint anc, uint bone_count) {
    int cur = int(b);
    [loop]
    for (uint depth = 0u; depth < bone_count && cur >= 0 && uint(cur) < bone_count; ++depth) {
        if (uint(cur) == anc) return true;
        cur = gs_parent[cur];
    }
    return false;
}

void sample_clip_bone(
    uint clip_id,
    uint frame0,
    uint frame1,
    float alpha,
    uint bone_idx,
    GpuSkinRigBone rig_bone,
    out float3 out_pos,
    out float4 out_quat,
    out float  out_vis)
{
    if (clip_id == SKIN_INVALID_CLIP || clip_id >= g_params.clip_count) {
        out_pos  = rig_bone.rest_pos;
        out_quat = quat_normalize_safe(rig_bone.rest_quat);
        out_vis  = ((rig_bone.flags & 1u) != 0u) ? 0.0 : 1.0;
        return;
    }
    GpuSkinClipHeader ch = g_clip_hdrs[clip_id];
    if (ch.frame_count == 0u || ch.bone_count == 0u || bone_idx >= ch.bone_count) {
        out_pos  = rig_bone.rest_pos;
        out_quat = quat_normalize_safe(rig_bone.rest_quat);
        out_vis  = ((rig_bone.flags & 1u) != 0u) ? 0.0 : 1.0;
        return;
    }
    uint f0 = min(frame0, ch.frame_count - 1u);
    uint f1 = min(frame1, ch.frame_count - 1u);
    float t = saturate(alpha);
    GpuSkinKeyframe k0 = g_keyframes[ch.key_offset + f0 * ch.bone_count + bone_idx];
    if (f0 == f1 || t <= 1e-5) {
        out_pos  = k0.pos_vis.xyz;
        out_quat = quat_normalize_safe(k0.quat);
        out_vis  = k0.pos_vis.w;
        return;
    }
    GpuSkinKeyframe k1 = g_keyframes[ch.key_offset + f1 * ch.bone_count + bone_idx];
    out_pos  = lerp(k0.pos_vis.xyz, k1.pos_vis.xyz, t);
    out_quat = quat_slerp_fast(quat_normalize_safe(k0.quat), quat_normalize_safe(k1.quat), t);
    out_vis  = k0.pos_vis.w;
}

[numthreads(64, 1, 1)]
void cs_skin_pose(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint eval_idx = gid.x;
    if (eval_idx >= g_params.eval_count) return;

    GpuSkinEvalReq req = g_eval_reqs[eval_idx];
    if (req.skin_slot >= SKIN_MAX_SLOTS || req.rig_id >= g_params.rig_count) return;

    GpuSkinRigHeader rh = g_rig_headers[req.rig_id];
    uint bone_count = min(rh.bone_count, SKIN_MAX_BONES);
    if (bone_count == 0u) return;

    // 1. Sample animation clips & build per-bone local TRS matrices in groupshared memory
    for (uint b = gtid.x; b < bone_count; b += 64u) {
        GpuSkinRigBone rb = g_rig_bones[rh.bone_offset + b];
        float3 pos_a;
        float4 quat_a;
        float  vis_a;
        sample_clip_bone(req.clip_a, req.frame_a0, req.frame_a1, req.alpha_a, b, rb, pos_a, quat_a, vis_a);

        float3 final_pos  = pos_a;
        float4 final_quat = quat_a;
        float  final_vis  = vis_a;

        if (req.clip_b != SKIN_INVALID_CLIP && req.blend_weight > 1e-4) {
            float3 pos_b;
            float4 quat_b;
            float  vis_b;
            sample_clip_bone(req.clip_b, req.frame_b0, req.frame_b1, req.alpha_b, b, rb, pos_b, quat_b, vis_b);
            float bw = saturate(req.blend_weight);
            final_pos  = lerp(pos_a, pos_b, bw);
            final_quat = quat_slerp_fast(quat_a, quat_b, bw);
            final_vis  = (bw >= 0.5) ? vis_b : vis_a;
        }

        float3 sc = float3(
            isfinite(rb.rest_scale.x) ? rb.rest_scale.x : 1.0,
            isfinite(rb.rest_scale.y) ? rb.rest_scale.y : 1.0,
            isfinite(rb.rest_scale.z) ? rb.rest_scale.z : 1.0
        );
        gs_local[b]  = compose_trs_col(final_pos, final_quat, sc);
        gs_parent[b] = rb.parent_index;
        gs_hidden_local[b] = (final_vis < 0.5) ? 1u : 0u;
    }

    GroupMemoryBarrierWithGroupSync();

    // 1.25. Concatenate model-space world matrices into groupshared memory
    for (uint bw = gtid.x; bw < bone_count; bw += 64u) {
        Mat4Cols wm = gs_local[bw];
        uint hid = gs_hidden_local[bw];
        int p = gs_parent[bw];
        [loop]
        for (uint depth = 0u; depth < bone_count && p >= 0 && uint(p) < bone_count; ++depth) {
            wm = mul_mat4_col(gs_local[p], wm);
            if (gs_hidden_local[p] != 0u) hid = 1u;
            p = gs_parent[p];
        }
        gs_world[bw] = wm;
        gs_hidden_world[bw] = hid;
    }

    GroupMemoryBarrierWithGroupSync();

    // 1.5. Phase 21.1: Optional Real-Time Analytic Two-Bone Leg IK + Pelvis Drop + GPU Crater Sampling
    bool ik_on = ((g_params.ik_flags & 1u) != 0u);
    uint2 ik_range = ik_on ? g_slot_ik_range[req.skin_slot] : uint2(0u, 0u);
    if (ik_on && ik_range.y > 0u) {
        uint chain_cnt = min(ik_range.y, 16u);
        if (gtid.x == 0u) {
            gs_pelvis_bone = SKIN_INVALID_BONE;
            gs_pelvis_shift = float3(0.0, 0.0, 0.0);
            gs_ankle_count = chain_cnt;
            // Scan shared pelvis drop across active leg chains
            float best_drop = 0.0;
            uint best_pelvis = SKIN_INVALID_BONE;
            bool best_yup = false;
            for (uint ci = 0u; ci < chain_cnt; ++ci) {
                GpuSkinIkChain ch = g_ik_chains[ik_range.x + ci];
                if ((ch.flags & 1u) == 0u) continue;
                if (ch.pelvis_bone < bone_count && ch.pelvis_drop < best_drop) {
                    best_drop = ch.pelvis_drop;
                    best_pelvis = ch.pelvis_bone;
                    best_yup = ((ch.flags & 8u) != 0u);
                }
            }
            if (best_pelvis < bone_count && abs(best_drop) > 1e-4) {
                gs_pelvis_bone = best_pelvis;
                gs_pelvis_shift = best_yup ? float3(0.0, best_drop, 0.0) : float3(0.0, 0.0, best_drop);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // Apply shared pelvis vertical drop to pelvis and all descendant bones
        if (gs_pelvis_bone < bone_count) {
            for (uint bp = gtid.x; bp < bone_count; bp += 64u) {
                if (bone_has_ancestor(bp, gs_pelvis_bone, bone_count)) {
                    gs_world[bp].c3.xyz += gs_pelvis_shift;
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }

        // Solve up to 16 independent 2-bone leg chains in parallel (1 thread per leg)
        if (gtid.x < chain_cnt) {
            GpuSkinIkChain ch = g_ik_chains[ik_range.x + gtid.x];
            gs_ankle_bone_id[gtid.x] = SKIN_INVALID_BONE;
            gs_ankle_delta[gtid.x] = float3(0.0, 0.0, 0.0);

            bool valid = ((ch.flags & 1u) != 0u) &&
                         ch.weight > 0.005 &&
                         ch.hip_bone < bone_count &&
                         ch.knee_bone < bone_count &&
                         ch.ankle_bone < bone_count &&
                         ch.hip_bone != ch.knee_bone &&
                         ch.knee_bone != ch.ankle_bone;

            if (valid) {
                float3 hip_p   = gs_world[ch.hip_bone].c3.xyz;
                float3 knee_p  = gs_world[ch.knee_bone].c3.xyz;
                float3 ankle_p = gs_world[ch.ankle_bone].c3.xyz;

                float l1 = length(knee_p - hip_p);
                float l2 = length(ankle_p - knee_p);
                if (l1 > 1e-4 && l2 > 1e-4) {
                    float3 target_p = ch.target_model;
                    // Optional live GPU Phase 7.3 terrain crater displacement sampling at foot world XZ
                    if (((g_params.ik_flags & 2u) != 0u) &&
                        ((ch.flags & 2u) != 0u) &&
                        g_params.crater_bounds.w > 0.01 &&
                        abs(ch.crater_scale) > 1e-4)
                    {
                        float2 cr_uv = (ch.foot_world_xz - g_params.crater_bounds.xy) * g_params.crater_bounds.z;
                        if (cr_uv.x > 0.001 && cr_uv.x < 0.999 && cr_uv.y > 0.001 && cr_uv.y < 0.999) {
                            float dh = g_crater_tex.SampleLevel(g_clamp_sampler, cr_uv, 0.0).r * g_params.crater_bounds.w * ch.crater_scale;
                            if ((ch.flags & 8u) != 0u) target_p.y += dh;
                            else target_p.z += dh;
                        }
                    }

                    float w = saturate(ch.weight);
                    float3 goal_p = lerp(ankle_p, target_p, w);
                    float3 diff = goal_p - hip_p;
                    float raw_d = length(diff);
                    float reach_k = clamp(ch.max_reach_frac > 0.1 ? ch.max_reach_frac : 0.996, 0.50, 0.999);
                    float min_d = abs(l1 - l2) + 1e-3;
                    float max_d = (l1 + l2) * reach_k;
                    float dist = clamp(raw_d, min_d, max_d);

                    float3 axis = (raw_d > 1e-5) ? (diff / raw_d) : (((ch.flags & 8u) != 0u) ? float3(0.0, -1.0, 0.0) : float3(0.0, 0.0, -1.0));
                    float3 pole_v = ch.pole_model - hip_p;
                    pole_v -= axis * dot(pole_v, axis);
                    float p_len = length(pole_v);
                    if (p_len < 1e-5) {
                        pole_v = knee_p - hip_p;
                        pole_v -= axis * dot(pole_v, axis);
                        p_len = length(pole_v);
                    }
                    if (p_len < 1e-5) {
                        pole_v = (abs(axis.z) < 0.9) ? float3(-axis.y, axis.x, 0.0) : float3(0.0, -axis.z, axis.y);
                        p_len = max(length(pole_v), 1e-5);
                    }
                    pole_v /= p_len;

                    float along = (dist * dist + l1 * l1 - l2 * l2) / (2.0 * dist);
                    float perp = sqrt(max(0.0, l1 * l1 - along * along));
                    float3 solved_knee  = hip_p + axis * along + pole_v * perp;
                    float3 solved_ankle = hip_p + axis * dist;

                    float3 old_u = normalize(knee_p - hip_p);
                    float3 new_u = normalize(solved_knee - hip_p);
                    float4 q_hip = quat_from_to(old_u, new_u);

                    float3 old_l = normalize(ankle_p - knee_p);
                    float3 new_l = normalize(solved_ankle - solved_knee);
                    float4 q_knee = quat_from_to(old_l, new_l);

                    gs_world[ch.hip_bone] = rotate_mat4_basis(gs_world[ch.hip_bone], q_hip);

                    Mat4Cols knee_m = rotate_mat4_basis(gs_world[ch.knee_bone], q_knee);
                    knee_m.c3 = float4(solved_knee, 1.0);
                    gs_world[ch.knee_bone] = knee_m;

                    Mat4Cols ankle_m = gs_world[ch.ankle_bone];
                    if ((ch.flags & 4u) != 0u) {
                        float sp = clamp(ch.ankle_slope_pitch, -0.42, 0.42) * w;
                        float sr = clamp(ch.ankle_slope_roll, -0.36, 0.36) * w;
                        float4 q_pitch = quat_from_axis_angle(float3(1.0, 0.0, 0.0), sp);
                        float4 q_roll  = quat_from_axis_angle(((ch.flags & 8u) != 0u) ? float3(0.0, 0.0, 1.0) : float3(0.0, 1.0, 0.0), sr);
                        ankle_m = rotate_mat4_basis(ankle_m, quat_normalize_safe(quat_mul(q_pitch, q_roll)));
                    }
                    ankle_m.c3 = float4(solved_ankle, 1.0);
                    gs_world[ch.ankle_bone] = ankle_m;

                    gs_ankle_bone_id[gtid.x] = ch.ankle_bone;
                    gs_ankle_delta[gtid.x] = solved_ankle - ankle_p;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // Propagate ankle displacement to any child foot/toe bones descending from a solved ankle
        for (uint bt = gtid.x; bt < bone_count; bt += 64u) {
            for (uint ci = 0u; ci < gs_ankle_count; ++ci) {
                uint ab = gs_ankle_bone_id[ci];
                if (ab < bone_count && bt != ab && bone_has_ancestor(bt, ab, bone_count)) {
                    gs_world[bt].c3.xyz += gs_ankle_delta[ci];
                    break;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // 2. Multiply inverse-bind matrices into output skin palette
    bool use_map = ((req.flags & 2u) != 0u) && (rh.map_count > 0u);
    uint out_count = min(use_map ? rh.map_count : bone_count, SKIN_MAX_BONES);
    uint slot_base = req.skin_slot * SKIN_MAX_BONES;
    bool reset_prev = (req.flags & 1u) != 0u;

    for (uint s = gtid.x; s < out_count; s += 64u) {
        uint bi = use_map ? g_bone_maps[rh.map_offset + s] : s;
        Mat4Cols skin_m = identity_mat4_col();
        if (bi < bone_count) {
            if (gs_hidden_world[bi] != 0u) {
                skin_m.c0 = float4(0.0, 0.0, 0.0, 0.0);
                skin_m.c1 = float4(0.0, 0.0, 0.0, 0.0);
                skin_m.c2 = float4(0.0, 0.0, 0.0, 0.0);
                skin_m.c3 = float4(0.0, 0.0, 0.0, 1.0);
            } else {
                GpuSkinRigBone rb = g_rig_bones[rh.bone_offset + bi];
                skin_m = mul_mat4_col(gs_world[bi], rb.inv_bind_mat);
                float energy = dot(skin_m.c0.xyz, skin_m.c0.xyz) + dot(skin_m.c1.xyz, skin_m.c1.xyz) + dot(skin_m.c2.xyz, skin_m.c2.xyz);
                if (!isfinite(energy) || energy > 1e8) {
                    skin_m = identity_mat4_col();
                }
            }
        }
        uint dst = slot_base + s;
        if (reset_prev) {
            g_prev_skin_mats[dst] = skin_m;
        } else {
            g_prev_skin_mats[dst] = g_skin_mats[dst];
        }
        g_skin_mats[dst] = skin_m;
    }
}
