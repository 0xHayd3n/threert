// Phase 23: GPU Compute Procedural Ground Clutter & Foliage Scatterer (SM 6.6 Dual DXIL + Vulkan 1.3 SPIR-V)
// Scatters world-locked camera-centered grass, ferns, shrubs, scree & pebbles directly on the GPU
// by sampling the Virtual Terrain Clipmap (height, normal, local soil RGB), suitability mask, and
// reactive battlefield stamp map, outputting InstanceData + DrawIndexedIndirectArguments with zero CPU cost.
// Strictly game-agnostic.
#include "common.hlsli"

struct GpuFloraLayer {
    uint  mesh_slot;
    uint  mask_channel;
    uint  seed;
    uint  flags;          // bit0=active, bit1=is_plant, bit2=align_slope
    float spacing;
    float density;
    float min_grade;
    float max_grade;
    float scale_min;
    float scale_max;
    float width_gain;
    float max_dist;
    float3 base_rgb;
    float tint_mix;
    float water_level;
    float water_margin;
    float min_dist;
    float mask_threshold;
};

struct GpuFloraCB {
    float4 frustum[6];
    float4 focus_params;    // x=focus_x, y=focus_z, z=global_density_scale, w=water_level
    float4 mask_bounds;     // x=world_min_x, y=world_min_z, z=inv_world_span, w=has_mask
    float4 vt_near;         // x=min_x, y=min_z, z=inv_span, w=active
    float4 vt_far;          // x=min_x, y=min_z, z=inv_span, w=active
    uint4  meta;            // x=layer_count, y=grid_dim, z=layer_cap, w=frame_idx
    GpuFloraLayer layers[8];
};

struct DrawIndexedIndirectArgs {
    uint indexCount;
    uint instanceCount;
    uint startIndexLocation;
    int  baseVertexLocation;
    uint startInstanceLocation;
};

cbuffer FloraCB : register(b0) {
    GpuFloraCB flora;
};

struct FloraScatterPush {
    uint layer_idx;
    uint index_count;
    uint first_index;
    int  base_vertex;
};

#ifdef __spirv__
[[vk::push_constant]] FloraScatterPush f_push;
#else
ConstantBuffer<FloraScatterPush> f_push : register(b1);
#endif

Texture2DArray<float4> terrain_vt_albedo : register(t0);
Texture2DArray<float4> terrain_vt_geom   : register(t1);
Texture2D<float4>      flora_mask_tex    : register(t2);
Texture2D<float4>      foliage_stamp_tex : register(t3);
SamplerState           clamp_samp        : register(s0);

RWStructuredBuffer<InstanceData>            out_instances : register(u0);
RWStructuredBuffer<Mat4Cols>                out_prev_mats : register(u1);
RWStructuredBuffer<DrawIndexedIndirectArgs> out_indirect  : register(u2);

float flora_hash(int x, int z, uint seed, uint lane) {
    uint h = asuint(x) * 374761393u ^ asuint(z) * 668265263u ^ seed * 1597334677u ^ lane * 1013904223u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    return float(h ^ (h >> 16u)) * (1.0 / 4294967296.0);
}

bool flora_in_frustum(float3 p, float rad) {
    [unroll]
    for (uint i = 0u; i < 6u; ++i) {
        if (dot(flora.frustum[i].xyz, p) + flora.frustum[i].w < -rad) return false;
    }
    return true;
}

bool sample_vt_surface(float2 wxz, out float out_y, out float3 out_n, out float3 out_soil) {
    out_y = 0.0;
    out_n = float3(0.0, 1.0, 0.0);
    out_soil = float3(0.35, 0.35, 0.30);

    // Prefer high-res near clipmap slice 0 when inside interior margin
    if (flora.vt_near.w > 0.5) {
        float2 uv0 = (wxz - flora.vt_near.xy) * flora.vt_near.z;
        if (uv0.x > 0.01 && uv0.x < 0.99 && uv0.y > 0.01 && uv0.y < 0.99) {
            float4 g0 = terrain_vt_geom.SampleLevel(clamp_samp, float3(uv0, 0.0), 0.0);
            if (g0.a > 0.75) {
                out_y = g0.r;
                float ny = sqrt(max(1.0 - g0.g * g0.g - g0.b * g0.b, 0.01));
                out_n = normalize(float3(g0.g, ny, g0.b));
                out_soil = terrain_vt_albedo.SampleLevel(clamp_samp, float3(uv0, 0.0), 0.0).rgb;
                return true;
            }
        }
    }
    if (flora.vt_far.w > 0.5) {
        float2 uv1 = (wxz - flora.vt_far.xy) * flora.vt_far.z;
        if (uv1.x > 0.01 && uv1.x < 0.99 && uv1.y > 0.01 && uv1.y < 0.99) {
            float4 g1 = terrain_vt_geom.SampleLevel(clamp_samp, float3(uv1, 1.0), 0.0);
            if (g1.a > 0.75) {
                out_y = g1.r;
                float ny = sqrt(max(1.0 - g1.g * g1.g - g1.b * g1.b, 0.01));
                out_n = normalize(float3(g1.g, ny, g1.b));
                out_soil = terrain_vt_albedo.SampleLevel(clamp_samp, float3(uv1, 1.0), 0.0).rgb;
                return true;
            }
        }
    }
    return false;
}

[numthreads(8, 8, 1)]
void cs_flora_scatter(uint3 gid : SV_DispatchThreadID) {
    uint grid_dim = flora.meta.y;
    if (gid.x >= grid_dim || gid.y >= grid_dim) return;
    uint li = f_push.layer_idx;
    if (li >= flora.meta.x || li >= 8u) return;

    GpuFloraLayer L = flora.layers[li];
    if ((L.flags & 1u) == 0u || L.mesh_slot == 0u || L.spacing <= 0.25) return;

    float sp = L.spacing;
    int half_g = int(grid_dim >> 1u);
    int base_cx = int(floor(flora.focus_params.x / sp)) - half_g;
    int base_cz = int(floor(flora.focus_params.y / sp)) - half_g;
    int cx = base_cx + int(gid.x);
    int cz = base_cz + int(gid.y);

    float jx = flora_hash(cx, cz, L.seed, 1u);
    float jz = flora_hash(cx, cz, L.seed, 2u);
    float2 wxz = float2((float(cx) + 0.12 + jx * 0.76) * sp, (float(cz) + 0.12 + jz * 0.76) * sp);

    float2 d_foc = wxz - flora.focus_params.xy;
    float d2 = dot(d_foc, d_foc);
    if (d2 > L.max_dist * L.max_dist) return;
    if (L.min_dist > 0.5 && d2 < L.min_dist * L.min_dist) return;

    // Suitability & building/road/crater exclusion mask
    float suit = 1.0;
    if (flora.mask_bounds.w > 0.5) {
        float2 muv = (wxz - flora.mask_bounds.xy) * flora.mask_bounds.z;
        if (muv.x <= 0.002 || muv.x >= 0.998 || muv.y <= 0.002 || muv.y >= 0.998) return;
        float4 m = flora_mask_tex.SampleLevel(clamp_samp, muv, 0.0);
        if (m.a < 0.50) return; // Excluded by building pad, road, or crater
        if (L.mask_channel == 0u) suit = m.r;
        else if (L.mask_channel == 1u) suit = m.g;
        else if (L.mask_channel == 2u) suit = m.b;
        else suit = 1.0;
        if (suit < max(L.mask_threshold, 0.08)) return;
    }

    // Organic patch noise + density acceptance
    float p_noise = 0.5 + 0.36 * sin(wxz.x * 0.014 + float(L.seed % 97u) * 0.13 + sin(wxz.y * 0.011) * 1.4)
                        * cos(wxz.y * 0.013 + cos(wxz.x * 0.009) * 1.3);
    float eff_den = saturate(L.density * flora.focus_params.z * suit * lerp(0.55, 1.25, saturate(p_noise)));
    float r_den = flora_hash(cx, cz, L.seed, 3u);
    if (r_den > eff_den) return;

    // Sample GPU Terrain Clipmap surface height, normal, and local soil RGB
    float wy;
    float3 gn;
    float3 soil;
    if (!sample_vt_surface(wxz, wy, gn, soil)) return;

    float wlvl = max(L.water_level, flora.focus_params.w);
    if (wlvl > -1e5 && wy < wlvl + L.water_margin) return;

    float grade = sqrt(max(1.0 - gn.y * gn.y, 0.0));
    if (grade < L.min_grade || grade > L.max_grade) return;

    float sc_r = flora_hash(cx, cz, L.seed, 4u);
    float s_base = lerp(L.scale_min, L.scale_max, sc_r) * lerp(0.84, 1.16, saturate(suit));
    // Smooth outer distance fade-shrink so far edge dissolves organically
    float dist = sqrt(max(d2, 1e-4));
    float far_fade = 1.0 - smoothstep(L.max_dist * 0.78, L.max_dist, dist);
    s_base *= lerp(0.35, 1.0, far_fade);
    if (s_base < 0.08) return;

    float sink = ((L.flags & 2u) != 0u) ? (0.24 + grade * 1.15 * s_base) : (0.40 + grade * 1.40 * s_base);
    float3 wpos = float3(wxz.x, wy - sink, wxz.y);
    if (!flora_in_frustum(wpos, s_base * 4.5 + 3.0)) return;

    // Allocate slot in this layer's fixed GPU partition
    uint cap = flora.meta.z;
    uint slot_local = 0u;
    InterlockedAdd(out_indirect[li].instanceCount, 1u, slot_local);
    if (slot_local >= cap) {
        InterlockedMin(out_indirect[li].instanceCount, cap);
        return;
    }

    float yaw = flora_hash(cx, cz, L.seed, 5u) * 6.2831853;
    float cy = cos(yaw);
    float sy = sin(yaw);

    float3 up_v = ((L.flags & 4u) != 0u) ? gn : normalize(lerp(float3(0.0, 1.0, 0.0), gn, 0.32));
    float3 ref_fwd = float3(cy, 0.0, sy);
    float3 right_v = normalize(cross(up_v, ref_fwd));
    float3 fwd_v   = normalize(cross(right_v, up_v));

    float sx = s_base * max(L.width_gain, 0.25);
    float sy_s = s_base;
    float sz = sx;

    InstanceData inst;
    if ((L.flags & 8u) != 0u) {
        // Right-handed Z-up mesh basis (det = +1): local +Z maps to +up_v, local X/Y lie in tangent plane
        inst.m0 = float4(right_v * sx, 0.0);
        inst.m1 = float4(-fwd_v * sz, 0.0);
        inst.m2 = float4(up_v * sy_s, 0.0);
    } else {
        // Right-handed Y-up mesh basis (det = +1): local +Y maps to +up_v
        inst.m0 = float4(right_v * sx, 0.0);
        inst.m1 = float4(up_v * sy_s, 0.0);
        inst.m2 = float4(fwd_v * sz, 0.0);
    }
    inst.m3 = float4(wpos, 1.0);

    // Harmonize species tint to local soil color + per-tuft tonal micro-variation
    float tone = lerp(0.84, 1.16, flora_hash(cx, cz, L.seed, 6u));
    float3 col = lerp(L.base_rgb, soil * 1.12, saturate(L.tint_mix)) * tone;
    inst.color_emissive = float4(clamp(col, float3(0.04, 0.04, 0.04), float3(1.6, 1.6, 1.6)), 0.0);
    inst.mat_meta = float4(0.02, ((L.flags & 2u) != 0u) ? 0.68 : 0.84, float(L.mesh_slot), 0.0);

    uint dst_idx = li * cap + slot_local;
    out_instances[dst_idx] = inst;

    Mat4Cols pm;
    pm.c0 = inst.m0; pm.c1 = inst.m1; pm.c2 = inst.m2; pm.c3 = inst.m3;
    out_prev_mats[dst_idx] = pm;
}

// ============================================================================
// Vertex Shader for GPU-Scattered Flora/Clutter (pairs directly with fs_pbr_ext!)
// Uses the exact same register layout as `bl_scene` so `fs_pbr_ext` requires zero edits.
// ============================================================================
#ifdef FLORA_VS_ONLY
#endif
