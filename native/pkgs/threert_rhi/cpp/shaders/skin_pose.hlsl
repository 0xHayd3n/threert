// Phase 12.2: GPU Compute Matrix-Palette Skinning (`cs_skin_pose`)
// Dual-compiled via DXC (-WX -O3) to DXIL (D3D12 SM 6.6) and Vulkan 1.3 SPIR-V.
// Evaluates skeletal keyframe interpolation, optional 2-clip cross-fade blending,
// bone hierarchy parent-chain concatenation, and inverse-bind multiplication entirely
// in compute shaders, writing directly into `skin_mats_buf` & `prev_skin_mats_buf`.
#include "common.hlsli"

static const uint SKIN_MAX_BONES = 128u;
static const uint SKIN_MAX_SLOTS = 2048u;
static const uint SKIN_INVALID_CLIP = 0xFFFFFFFFu;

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

struct SkinPoseParams {
    uint eval_count;
    uint rig_count;
    uint clip_count;
    uint pad0;
};

cbuffer SkinPoseCB : register(b0) {
    SkinPoseParams g_params;
};

StructuredBuffer<GpuSkinRigBone>    g_rig_bones   : register(t0);
StructuredBuffer<GpuSkinRigHeader>  g_rig_headers : register(t1);
StructuredBuffer<uint>              g_bone_maps   : register(t2);
StructuredBuffer<GpuSkinClipHeader> g_clip_hdrs   : register(t3);
StructuredBuffer<GpuSkinKeyframe>   g_keyframes   : register(t4);
StructuredBuffer<GpuSkinEvalReq>    g_eval_reqs   : register(t5);

RWStructuredBuffer<Mat4Cols> g_skin_mats      : register(u0);
RWStructuredBuffer<Mat4Cols> g_prev_skin_mats : register(u1);

groupshared Mat4Cols gs_local[SKIN_MAX_BONES];
groupshared int      gs_parent[SKIN_MAX_BONES];
groupshared uint     gs_hidden[SKIN_MAX_BONES];

float4 quat_normalize_safe(float4 q) {
    float l2 = dot(q, q);
    if (!isfinite(l2) || l2 < 1e-10) return float4(0.0, 0.0, 0.0, 1.0);
    return q * rsqrt(l2);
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
        gs_hidden[b] = (final_vis < 0.5) ? 1u : 0u;
    }

    GroupMemoryBarrierWithGroupSync();

    // 2. Concatenate hierarchy parent chains & multiply inverse-bind matrices into output skin palette
    bool use_map = ((req.flags & 2u) != 0u) && (rh.map_count > 0u);
    uint out_count = min(use_map ? rh.map_count : bone_count, SKIN_MAX_BONES);
    uint slot_base = req.skin_slot * SKIN_MAX_BONES;
    bool reset_prev = (req.flags & 1u) != 0u;

    for (uint s = gtid.x; s < out_count; s += 64u) {
        uint bi = use_map ? g_bone_maps[rh.map_offset + s] : s;
        Mat4Cols skin_m = identity_mat4_col();
        if (bi < bone_count) {
            Mat4Cols world_m = gs_local[bi];
            bool hid = (gs_hidden[bi] != 0u);
            int p = gs_parent[bi];
            [loop]
            for (uint depth = 0u; depth < 32u && p >= 0 && uint(p) < bone_count; ++depth) {
                world_m = mul_mat4_col(gs_local[p], world_m);
                if (gs_hidden[p] != 0u) hid = true;
                p = gs_parent[p];
            }
            if (hid) {
                skin_m.c0 = float4(0.0, 0.0, 0.0, 0.0);
                skin_m.c1 = float4(0.0, 0.0, 0.0, 0.0);
                skin_m.c2 = float4(0.0, 0.0, 0.0, 0.0);
                skin_m.c3 = float4(0.0, 0.0, 0.0, 1.0);
            } else {
                GpuSkinRigBone rb = g_rig_bones[rh.bone_offset + bi];
                skin_m = mul_mat4_col(world_m, rb.inv_bind_mat);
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
