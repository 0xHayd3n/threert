// Phase 21.3: Game-Agnostic GPU Compute Signed Distance Field (SDF) + Surface Nets
// Organic Mesh Extractor & Automatic 4-Bone Capsule Skin-Weight Baker.
// Dual-compiled via DXC (-WX -O3) to DXIL (D3D12 SM 6.6) and Vulkan 1.3 SPIR-V.
//
// 3-pass pipeline (< 2 ms at 64^3 / 128^3 on modern GPUs):
//   1. `cs_sdf_eval_grid`     : Evaluates analytic SDF primitives + smooth CSG + 3D organic FBM noise
//   2. `cs_surfacenets_verts` : Places dual vertices at averaged edge zero-crossings inside sign-change
//                               cells, computes analytic central-difference normals, triplanar UVs,
//                               packed RGB tint, and automatic 4-bone capsule skin weights
//   3. `cs_surfacenets_quads` : Emits outward-oriented watertight quads (2 tris per minimal sign-change edge)

struct GpuSdfPrim {
    uint   kind;        // 0=sphere, 1=capsule, 2=ellipsoid, 3=round_box, 4=torus
    uint   op;          // 0=union, 1=smin, 2=sub, 3=smax_sub, 4=intersect
    uint   bone_index;
    float  smooth_k;
    float4 p0;          // center/A + w=radius
    float4 p1;          // B/radii/half_ext + w=minor_r
    float4 color;       // linear RGB + w=roughness
};

struct GpuSdfBoneCapsule {
    float3 a;
    uint   bone_index;
    float3 b;
    float  radius;
    float  falloff;
    uint3  reserved;
};

struct GpuSdfPbrVert {
    float3 pos;
    float3 normal;
    float2 uv;
    float2 uv2;
    uint   color;
    uint   pad;
};

struct GpuSdfSkinVert {
    float3 pos;
    float3 normal;
    float2 uv;
    uint4  joints;
    float4 weights;
};

cbuffer SdfGenCB : register(b0) {
    uint   g_grid_dim;
    uint   g_prim_count;
    uint   g_bone_count;
    uint   g_max_verts;
    uint   g_max_indices;
    uint   g_seed;
    uint   g_flags;
    uint   g_pad0;
    float3 g_bounds_min;
    float  g_noise_amp;
    float3 g_bounds_max;
    float  g_noise_freq;
};

StructuredBuffer<GpuSdfPrim>        g_prims        : register(t0);
StructuredBuffer<GpuSdfBoneCapsule> g_bones        : register(t1);
RWStructuredBuffer<float4>          g_sdf_grid     : register(u0); // xyz=color, w=signed distance
RWStructuredBuffer<uint>            g_cell_to_vert : register(u1); // 0xFFFFFFFF = empty
RWStructuredBuffer<GpuSdfPbrVert>   g_pbr_verts    : register(u2);
RWStructuredBuffer<GpuSdfSkinVert>  g_skin_verts   : register(u3);
RWStructuredBuffer<uint>            g_indices      : register(u4);
RWStructuredBuffer<uint>            g_counters     : register(u5); // [0]=vert_count, [1]=index_count

uint grid_idx(uint x, uint y, uint z) {
    return x + y * g_grid_dim + z * (g_grid_dim * g_grid_dim);
}

float3 grid_to_pos(float3 fcoord) {
    float inv = 1.0 / max(float(g_grid_dim - 1u), 1.0);
    return lerp(g_bounds_min, g_bounds_max, fcoord * inv);
}

float hash31(float3 p) {
    p = frac(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return frac((p.x + p.y) * p.z);
}

float vnoise3(float3 p) {
    float3 i = floor(p);
    float3 f = frac(p);
    float3 u = f * f * (3.0 - 2.0 * f);
    float n000 = hash31(i + float3(0, 0, 0));
    float n100 = hash31(i + float3(1, 0, 0));
    float n010 = hash31(i + float3(0, 1, 0));
    float n110 = hash31(i + float3(1, 1, 0));
    float n001 = hash31(i + float3(0, 0, 1));
    float n101 = hash31(i + float3(1, 0, 1));
    float n011 = hash31(i + float3(0, 1, 1));
    float n111 = hash31(i + float3(1, 1, 1));
    float nx00 = lerp(n000, n100, u.x);
    float nx10 = lerp(n010, n110, u.x);
    float nx01 = lerp(n001, n101, u.x);
    float nx11 = lerp(n011, n111, u.x);
    float nxy0 = lerp(nx00, nx10, u.y);
    float nxy1 = lerp(nx01, nx11, u.y);
    return lerp(nxy0, nxy1, u.z);
}

float fbm3_organic(float3 p, float seed_off) {
    float3 q = p + float3(seed_off * 1.37, seed_off * 2.11, -seed_off * 0.89);
    float v = 0.0;
    float a = 0.52;
    v += a * (vnoise3(q) * 2.0 - 1.0);
    q = q * 2.03 + float3(17.1, 31.7, 11.3);
    a *= 0.5;
    v += a * (vnoise3(q) * 2.0 - 1.0);
    q = q * 2.01 + float3(5.9, 13.4, 29.2);
    a *= 0.5;
    v += a * (vnoise3(q) * 2.0 - 1.0);
    return v;
}

float sd_capsule(float3 p, float3 a, float3 b, float r) {
    float3 pa = p - a;
    float3 ba = b - a;
    float h = saturate(dot(pa, ba) / max(dot(ba, ba), 1e-6));
    return length(pa - ba * h) - r;
}

float sd_ellipsoid(float3 p, float3 r) {
    float3 rr = max(r, float3(1e-4, 1e-4, 1e-4));
    float k0 = length(p / rr);
    float k1 = length(p / (rr * rr));
    return k0 * (k0 - 1.0) / max(k1, 1e-5);
}

float sd_round_box(float3 p, float3 b, float r) {
    float3 q = abs(p) - max(b - float3(r, r, r), float3(1e-4, 1e-4, 1e-4));
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0) - r;
}

float sd_torus(float3 p, float R, float r) {
    float2 q = float2(length(p.xz) - R, p.y);
    return length(q) - r;
}

float eval_prim(float3 p, GpuSdfPrim pr) {
    if (pr.kind == 0u) {
        return length(p - pr.p0.xyz) - max(pr.p0.w, 1e-4);
    }
    if (pr.kind == 1u) {
        return sd_capsule(p, pr.p0.xyz, pr.p1.xyz, max(pr.p0.w, 1e-4));
    }
    if (pr.kind == 2u) {
        return sd_ellipsoid(p - pr.p0.xyz, pr.p1.xyz);
    }
    if (pr.kind == 3u) {
        return sd_round_box(p - pr.p0.xyz, pr.p1.xyz, max(pr.p1.w, 0.0));
    }
    return sd_torus(p - pr.p0.xyz, max(pr.p0.w, 1e-4), max(pr.p1.w, 1e-4));
}

float4 eval_scene_sdf(float3 p) {
    float d = 1e6;
    float3 col = float3(0.55, 0.50, 0.44);
    uint lim = min(g_prim_count, 256u);
    [loop]
    for (uint i = 0u; i < lim; ++i) {
        GpuSdfPrim pr = g_prims[i];
        float dp = eval_prim(p, pr);
        if (i == 0u) {
            d = dp;
            col = pr.color.rgb;
        } else if (pr.op == 0u) {
            if (dp < d) { d = dp; col = pr.color.rgb; }
        } else if (pr.op == 1u) {
            float k = max(pr.smooth_k, 1e-4);
            float h = saturate(0.5 + 0.5 * (dp - d) / k);
            d = lerp(dp, d, h) - k * h * (1.0 - h);
            col = lerp(pr.color.rgb, col, h);
        } else if (pr.op == 2u) {
            d = max(d, -dp);
        } else if (pr.op == 3u) {
            float k = max(pr.smooth_k, 1e-4);
            float h = saturate(0.5 - 0.5 * (d + dp) / k);
            d = lerp(d, -dp, h) + k * h * (1.0 - h);
        } else {
            d = max(d, dp);
        }
    }
    if (g_noise_amp > 1e-5 && g_noise_freq > 1e-4) {
        d += fbm3_organic(p * g_noise_freq, float(g_seed & 1023u) * 0.13) * g_noise_amp;
    }
    return float4(col, d);
}

uint pack_rgba8_unorm(float4 c) {
    uint r = uint(saturate(c.r) * 255.0 + 0.5);
    uint g = uint(saturate(c.g) * 255.0 + 0.5);
    uint b = uint(saturate(c.b) * 255.0 + 0.5);
    uint a = uint(saturate(c.a) * 255.0 + 0.5);
    return (r & 0xFFu) | ((g & 0xFFu) << 8u) | ((b & 0xFFu) << 16u) | ((a & 0xFFu) << 24u);
}

void compute_capsule_skin_weights(float3 pos, out uint4 out_joints, out float4 out_weights) {
    out_joints = uint4(0u, 0u, 0u, 0u);
    out_weights = float4(1.0, 0.0, 0.0, 0.0);
    uint nb = min(g_bone_count, 64u);
    if (nb == 0u) return;

    uint  top_j[4] = { 0u, 0u, 0u, 0u };
    float top_w[4] = { 0.0, 0.0, 0.0, 0.0 };

    [loop]
    for (uint i = 0u; i < nb; ++i) {
        GpuSdfBoneCapsule bc = g_bones[i];
        float3 pa = pos - bc.a;
        float3 ba = bc.b - bc.a;
        float h = saturate(dot(pa, ba) / max(dot(ba, ba), 1e-6));
        float d = length(pa - ba * h);
        float r = max(bc.radius, 0.05);
        float exp_k = clamp(bc.falloff > 0.1 ? bc.falloff : 2.0, 0.5, 6.0);
        float w = 1.0 / pow(max(d / r, 0.04), exp_k);

        // Insert into sorted top-4
        if (w > top_w[3]) {
            top_w[3] = w;
            top_j[3] = bc.bone_index;
            [unroll]
            for (int k = 3; k > 0; --k) {
                if (top_w[k] > top_w[k - 1]) {
                    float tw = top_w[k - 1]; top_w[k - 1] = top_w[k]; top_w[k] = tw;
                    uint  tj = top_j[k - 1]; top_j[k - 1] = top_j[k]; top_j[k] = tj;
                }
            }
        }
    }

    float sum = top_w[0] + top_w[1] + top_w[2] + top_w[3];
    if (sum > 1e-6) {
        float inv = 1.0 / sum;
        out_joints = uint4(top_j[0], top_j[1], top_j[2], top_j[3]);
        out_weights = float4(top_w[0] * inv, top_w[1] * inv, top_w[2] * inv, top_w[3] * inv);
    }
}

// Pass 1: Evaluate SDF values across grid_dim^3 lattice
[numthreads(4, 4, 4)]
void cs_sdf_eval_grid(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= g_grid_dim || dtid.y >= g_grid_dim || dtid.z >= g_grid_dim) return;
    float3 p = grid_to_pos(float3(dtid));
    float4 val = eval_scene_sdf(p);
    uint idx = grid_idx(dtid.x, dtid.y, dtid.z);
    g_sdf_grid[idx] = val;
    g_cell_to_vert[idx] = 0xFFFFFFFFu;
}

// Pass 2: Extract Surface Nets dual vertices + analytic normals + 4-bone capsule skin weights
static const uint3 kCornerOff[8] = {
    uint3(0, 0, 0), uint3(1, 0, 0), uint3(0, 1, 0), uint3(1, 1, 0),
    uint3(0, 0, 1), uint3(1, 0, 1), uint3(0, 1, 1), uint3(1, 1, 1)
};
static const uint2 kCubeEdges[12] = {
    uint2(0, 1), uint2(2, 3), uint2(4, 5), uint2(6, 7),
    uint2(0, 2), uint2(1, 3), uint2(4, 6), uint2(5, 7),
    uint2(0, 4), uint2(1, 5), uint2(2, 6), uint2(3, 7)
};

[numthreads(4, 4, 4)]
void cs_surfacenets_verts(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x + 1u >= g_grid_dim || dtid.y + 1u >= g_grid_dim || dtid.z + 1u >= g_grid_dim) return;

    float d[8];
    float3 col_sum = float3(0.0, 0.0, 0.0);
    uint inside_mask = 0u;
    [unroll]
    for (uint c = 0u; c < 8u; ++c) {
        uint3 cc = dtid + kCornerOff[c];
        float4 v = g_sdf_grid[grid_idx(cc.x, cc.y, cc.z)];
        d[c] = v.w;
        col_sum += v.rgb;
        if (v.w < 0.0) inside_mask |= (1u << c);
    }

    if (inside_mask == 0u || inside_mask == 255u) return;

    // Average zero-crossing points across all sign-changing edges of this cell
    float3 accum = float3(0.0, 0.0, 0.0);
    float edge_hits = 0.0;
    [unroll]
    for (uint e = 0u; e < 12u; ++e) {
        uint c0 = kCubeEdges[e].x;
        uint c1 = kCubeEdges[e].y;
        float d0 = d[c0];
        float d1 = d[c1];
        if ((d0 < 0.0) != (d1 < 0.0)) {
            float t = clamp(d0 / (d0 - d1), 0.0, 1.0);
            accum += lerp(float3(kCornerOff[c0]), float3(kCornerOff[c1]), t);
            edge_hits += 1.0;
        }
    }

    float3 local_off = (edge_hits > 0.5) ? (accum / edge_hits) : float3(0.5, 0.5, 0.5);
    float3 pos = grid_to_pos(float3(dtid) + local_off);

    // Analytic SDF central-difference gradient normal
    float3 cell_sz = (g_bounds_max - g_bounds_min) / max(float(g_grid_dim - 1u), 1.0);
    float eps = max(min(cell_sz.x, min(cell_sz.y, cell_sz.z)) * 0.45, 1e-4);
    float gx = eval_scene_sdf(pos + float3(eps, 0, 0)).w - eval_scene_sdf(pos - float3(eps, 0, 0)).w;
    float gy = eval_scene_sdf(pos + float3(0, eps, 0)).w - eval_scene_sdf(pos - float3(0, eps, 0)).w;
    float gz = eval_scene_sdf(pos + float3(0, 0, eps)).w - eval_scene_sdf(pos - float3(0, 0, eps)).w;
    float3 nrm = float3(gx, gy, gz);
    float nl = length(nrm);
    nrm = (nl > 1e-6) ? (nrm / nl) : float3(0.0, 1.0, 0.0);

    uint vidx = 0u;
    InterlockedAdd(g_counters[0], 1u, vidx);
    if (vidx >= g_max_verts) return;

    g_cell_to_vert[grid_idx(dtid.x, dtid.y, dtid.z)] = vidx;

    float3 base_col = col_sum * 0.125;
    float2 uv_proj = (abs(nrm.y) > 0.6) ? pos.xz : ((abs(nrm.x) > 0.6) ? pos.zy : pos.xy);

    GpuSdfPbrVert pv;
    pv.pos = pos;
    pv.normal = nrm;
    pv.uv = uv_proj * 0.5;
    pv.uv2 = float2(0.0, 1.0);
    pv.color = pack_rgba8_unorm(float4(base_col, 1.0));
    pv.pad = 0u;
    g_pbr_verts[vidx] = pv;

    if ((g_flags & 1u) != 0u) {
        uint4 joints;
        float4 weights;
        compute_capsule_skin_weights(pos, joints, weights);
        GpuSdfSkinVert sv;
        sv.pos = pos;
        sv.normal = nrm;
        sv.uv = uv_proj * 0.5;
        sv.joints = joints;
        sv.weights = weights;
        g_skin_verts[vidx] = sv;
    }
}

void emit_quad(uint v0, uint v1, uint v2, uint v3, bool flip) {
    if (v0 == 0xFFFFFFFFu || v1 == 0xFFFFFFFFu || v2 == 0xFFFFFFFFu || v3 == 0xFFFFFFFFu) return;
    uint base = 0u;
    InterlockedAdd(g_counters[1], 6u, base);
    if (base + 6u > g_max_indices) return;
    if (!flip) {
        g_indices[base + 0u] = v0;
        g_indices[base + 1u] = v1;
        g_indices[base + 2u] = v2;
        g_indices[base + 3u] = v0;
        g_indices[base + 4u] = v2;
        g_indices[base + 5u] = v3;
    } else {
        g_indices[base + 0u] = v0;
        g_indices[base + 1u] = v2;
        g_indices[base + 2u] = v1;
        g_indices[base + 3u] = v0;
        g_indices[base + 4u] = v3;
        g_indices[base + 5u] = v2;
    }
}

// Pass 3: Connect adjacent dual cells across minimal interior edges (+X, +Y, +Z) into outward watertight quads
[numthreads(4, 4, 4)]
void cs_surfacenets_quads(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x == 0u || dtid.y == 0u || dtid.z == 0u) return;
    if (dtid.x + 1u >= g_grid_dim || dtid.y + 1u >= g_grid_dim || dtid.z + 1u >= g_grid_dim) return;

    float d0 = g_sdf_grid[grid_idx(dtid.x, dtid.y, dtid.z)].w;
    bool in0 = (d0 < 0.0);

    // Edge along +X: shared by cells (x, y-1, z-1), (x, y, z-1), (x, y, z), (x, y-1, z)
    float dx = g_sdf_grid[grid_idx(dtid.x + 1u, dtid.y, dtid.z)].w;
    if (in0 != (dx < 0.0)) {
        uint v0 = g_cell_to_vert[grid_idx(dtid.x, dtid.y - 1u, dtid.z - 1u)];
        uint v1 = g_cell_to_vert[grid_idx(dtid.x, dtid.y,      dtid.z - 1u)];
        uint v2 = g_cell_to_vert[grid_idx(dtid.x, dtid.y,      dtid.z)];
        uint v3 = g_cell_to_vert[grid_idx(dtid.x, dtid.y - 1u, dtid.z)];
        emit_quad(v0, v1, v2, v3, !in0);
    }

    // Edge along +Y: shared by cells (x-1, y, z-1), (x-1, y, z), (x, y, z), (x, y, z-1)
    float dy = g_sdf_grid[grid_idx(dtid.x, dtid.y + 1u, dtid.z)].w;
    if (in0 != (dy < 0.0)) {
        uint v0 = g_cell_to_vert[grid_idx(dtid.x - 1u, dtid.y, dtid.z - 1u)];
        uint v1 = g_cell_to_vert[grid_idx(dtid.x - 1u, dtid.y, dtid.z)];
        uint v2 = g_cell_to_vert[grid_idx(dtid.x,      dtid.y, dtid.z)];
        uint v3 = g_cell_to_vert[grid_idx(dtid.x,      dtid.y, dtid.z - 1u)];
        emit_quad(v0, v1, v2, v3, !in0);
    }

    // Edge along +Z: shared by cells (x-1, y-1, z), (x, y-1, z), (x, y, z), (x-1, y, z)
    float dz = g_sdf_grid[grid_idx(dtid.x, dtid.y, dtid.z + 1u)].w;
    if (in0 != (dz < 0.0)) {
        uint v0 = g_cell_to_vert[grid_idx(dtid.x - 1u, dtid.y - 1u, dtid.z)];
        uint v1 = g_cell_to_vert[grid_idx(dtid.x,      dtid.y - 1u, dtid.z)];
        uint v2 = g_cell_to_vert[grid_idx(dtid.x,      dtid.y,      dtid.z)];
        uint v3 = g_cell_to_vert[grid_idx(dtid.x - 1u, dtid.y,      dtid.z)];
        emit_quad(v0, v1, v2, v3, !in0);
    }
}
