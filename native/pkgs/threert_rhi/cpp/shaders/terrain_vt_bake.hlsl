// Phase 23: GPU Virtual Terrain Clipmap Ortho Baker (SM 6.6 Dual DXIL + Vulkan 1.3 SPIR-V)
// Rasterizes uploaded TR_RHI_PBR_FLAG_TERRAIN_SPLAT PBR meshes top-down into 3 compact clipmap MRTs:
//   RT0 (RGBA8_UNORM):   RGB = baked 4-layer height-weighted hex-tiled + macro albedo, A = micro-relief height
//   RT1 (RGBA8_UNORM):   RG  = tangent normal XY [0..1], B = baked cavity/vertex AO, A = roughness
//   RT2 (RGBA16_FLOAT):  R   = exact world_y, G = geom_n.x, B = geom_n.z, A = valid_mask (1.0)
// Strictly game-agnostic: works identically on any chunked or single-mesh PBR terrain.
#include "common.hlsli"

cbuffer SceneCB : register(b0) {
    SceneParams scene;
};

cbuffer LightingCB : register(b2) {
    LightingParams light_p;
};

struct VtBakePush {
    uint  draw_mesh_id;
    float min_x;
    float min_z;
    float inv_span;
    float texel_world;
    uint  inst_offset;
    uint  pad0;
    uint  pad1;
};

#ifdef __spirv__
[[vk::push_constant]] VtBakePush vt_push;
#else
ConstantBuffer<VtBakePush> vt_push : register(b1);
#endif

StructuredBuffer<InstanceData> instances        : register(t0);
StructuredBuffer<DrawMeta>     draw_metas       : register(t1);
Texture2DArray<float4>         pbr_albedo_array : register(t2);
Texture2DArray<float4>         pbr_normal_array : register(t3);
Texture2D<float4>              bindless_textures[] : register(t0, space1);

SamplerState pbr_sampler : register(s0);

struct VtVertIn {
    float3 pos    : POSITION;
    float3 normal : NORMAL;
    float2 uv     : TEXCOORD0;
    float2 uv2    : TEXCOORD1;
    uint   color  : COLOR0;
};

struct VtVertOut {
    float4 clip_pos   : SV_Position;
    float3 world_pos  : TEXCOORD0;
    float3 world_n    : TEXCOORD1;
    float2 uv         : TEXCOORD2;
    float2 uv2        : TEXCOORD3;
    float4 vcolor     : TEXCOORD4;
    float3 inst_color : TEXCOORD5;
};

struct VtPsOut {
    float4 albedo_h : SV_Target0;
    float4 nrm_rgh  : SV_Target1;
    float4 geom     : SV_Target2;
};

VtVertOut vs_terrain_vt_bake(VtVertIn inp, uint inst_id : SV_InstanceID) {
    InstanceData inst = instances[vt_push.inst_offset + inst_id];
    Mat4Cols M;
    M.c0 = inst.m0; M.c1 = inst.m1; M.c2 = inst.m2; M.c3 = inst.m3;
    float4 world = mul_col(M, float4(inp.pos, 1.0));
    float3 wn = normalize(mul_col(M, float4(inp.normal, 0.0)).xyz);

    float2 uv_clip = (world.xz - float2(vt_push.min_x, vt_push.min_z)) * vt_push.inv_span;
    // Map [0..1] -> NDC [-1..1] with DX/Vulkan top-down Y convention (uv.y=0 at top -> ndc.y=+1)
    float ndc_x = uv_clip.x * 2.0 - 1.0;
    float ndc_y = 1.0 - uv_clip.y * 2.0;
    // Higher elevation maps to smaller depth [0..1] so upper terrain wins LessOrEqual test
    float ndc_z = saturate(1.0 - (world.y + 512.0) * (1.0 / 2048.0));

    VtVertOut o;
    o.clip_pos   = float4(ndc_x, ndc_y, ndc_z, 1.0);
    o.world_pos  = world.xyz;
    o.world_n    = wn;
    o.uv         = inp.uv;
    o.uv2        = inp.uv2;
    o.vcolor     = unpack_rgba8_unorm(inp.color);
    o.inst_color = inst.color_emissive.xyz;
    return o;
}

void vt_sample_hex_2tap(
    uint aid, uint nid, bool normal_bc5,
    float2 uv, float2 dwx, float2 dwy,
    out float4 out_col, out float3 out_tn, out float out_rough)
{
    float2 cell = floor(uv * 0.68);
    float2 f = frac(uv * 0.68);
    float h0 = frac(sin(dot(cell, float2(127.1, 311.7))) * 43758.5453);
    float h1 = frac(sin(dot(cell + float2(1.0, 0.0), float2(269.5, 183.3))) * 43758.5453);
    float ang = h0 * 6.2831853;
    float ca = cos(ang);
    float sa = sin(ang);
    float2 uv_b = float2(uv.x * ca - uv.y * sa, uv.x * sa + uv.y * ca) * 0.86 + float2(h0 * 0.73 + 0.17, h1 * 0.67 + 0.29);
    float2 gx_b = float2(dwx.x * ca - dwx.y * sa, dwx.x * sa + dwx.y * ca) * 0.86;
    float2 gy_b = float2(dwy.x * ca - dwy.y * sa, dwy.x * sa + dwy.y * ca) * 0.86;
    float border_d = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y));
    float blend_k = (1.0 - smoothstep(0.02, 0.24, border_d)) * 0.50;

    float4 ca0 = (aid > 0u) ? bindless_textures[NonUniformResourceIndex(aid)].SampleGrad(pbr_sampler, uv, dwx * 0.82, dwy * 0.82) : float4(0.55, 0.52, 0.45, 0.5);
    float4 ca1 = (aid > 0u && blend_k > 0.01) ? bindless_textures[NonUniformResourceIndex(aid)].SampleGrad(pbr_sampler, uv_b, gx_b * 0.82, gy_b * 0.82) : ca0;
    float w0 = 1.0 - blend_k;
    float w1 = blend_k;
    float4 ca_m = ca0 * w0 + ca1 * w1;
    float var_inv = rsqrt(max(w0 * w0 + w1 * w1, 0.5));
    float3 mean_est = (ca0.rgb + ca1.rgb) * 0.5;
    out_col = float4(saturate(mean_est + (ca_m.rgb - mean_est) * lerp(1.0, var_inv, 0.55)), ca_m.a);

    float3 tn0 = float3(0.0, 0.0, 1.0);
    float3 tn1 = float3(0.0, 0.0, 1.0);
    float r0 = 0.80;
    float r1 = 0.80;
    if (nid > 0u) {
        float4 nm0 = bindless_textures[NonUniformResourceIndex(nid)].SampleGrad(pbr_sampler, uv, dwx * 0.82, dwy * 0.82);
        float2 nxy0 = nm0.xy * 2.0 - 1.0;
        float nz0 = normal_bc5 ? sqrt(max(1.0 - dot(nxy0, nxy0), 0.01)) : max(nm0.z * 2.0 - 1.0, 0.12);
        tn0 = float3(nxy0, nz0);
        r0 = clamp(nm0.a, 0.36, 0.98);

        if (blend_k > 0.01) {
            float4 nm1 = bindless_textures[NonUniformResourceIndex(nid)].SampleGrad(pbr_sampler, uv_b, gx_b * 0.82, gy_b * 0.82);
            float2 nxy1 = nm1.xy * 2.0 - 1.0;
            float nz1 = normal_bc5 ? sqrt(max(1.0 - dot(nxy1, nxy1), 0.01)) : max(nm1.z * 2.0 - 1.0, 0.12);
            tn1 = float3(nxy1.x * ca + nxy1.y * sa, -nxy1.x * sa + nxy1.y * ca, nz1);
            r1 = clamp(nm1.a, 0.36, 0.98);
        } else {
            tn1 = tn0;
            r1 = r0;
        }
    }
    out_tn = normalize(lerp(tn0, tn1, blend_k) + float3(0.0, 0.0, 1e-4));
    out_rough = lerp(r0, r1, blend_k);
}

VtPsOut fs_terrain_vt_bake(VtVertOut inp) {
    DrawMeta dm = draw_metas[vt_push.draw_mesh_id];
    uint pf = dm.pbr_flags;
    float uv_scale = (dm.uv_scale > 0.001) ? dm.uv_scale : 1.0;
    bool use_bindless_t = (pf & 16384u) != 0u;
    bool normal_bc5_t   = (pf & 32768u) != 0u;
    bool is_photoreal_t = (pf & 64u)    != 0u;

    float3 N_geom = normalize(inp.world_n + float3(0.0, 1e-5, 0.0));
    float3 albedo = float3(0.45, 0.43, 0.38);
    float3 tn_blend = float3(0.0, 0.0, 1.0);
    float rough = 0.80;
    float baked_h = 0.50;
    float micro_cav = 1.0;

    if (use_bindless_t) {
        uint4 lids = min(uint4(inp.vcolor * 255.0 + 0.5), uint4(63u, 63u, 63u, 63u));
        float2 w_xy = float2(inp.world_pos.x, -inp.world_pos.z);
        float tile_div = is_photoreal_t ? 78.0 : 64.0;
        float inv_td = (1.0 / tile_div) * uv_scale;
        float2 uv_w = w_xy * inv_td;
        float2 dwx = float2(vt_push.texel_world * inv_td, 0.0);
        float2 dwy = float2(0.0, -vt_push.texel_world * inv_td);

        bool single_l = (lids.x == lids.y && lids.x == lids.z && lids.x == lids.w);
        float4 w4 = float4(1.0, 0.0, 0.0, 0.0);
        if (!single_l) {
            float2 c = saturate(inp.uv);
            float nw = (vnoise2(w_xy * 0.068) - 0.5) * 0.42 + (vnoise2(w_xy * 0.19 + float2(17.3, 9.1)) - 0.5) * 0.22 + (vnoise2(w_xy * 0.47 - float2(5.1, 13.7)) - 0.5) * 0.08;
            float2 edge_m = 4.0 * c * (1.0 - c);
            float2 cw = saturate(c + float2(nw, -nw * 0.88) * edge_m);
            w4 = float4((1.0 - cw.x) * (1.0 - cw.y), cw.x * (1.0 - cw.y), (1.0 - cw.x) * cw.y, cw.x * cw.y);
            if (lids.y == lids.x) { w4.x += w4.y; w4.y = 0.0; }
            if (lids.z == lids.x) { w4.x += w4.z; w4.z = 0.0; } else if (lids.z == lids.y) { w4.y += w4.z; w4.z = 0.0; }
            if (lids.w == lids.x) { w4.x += w4.w; w4.w = 0.0; } else if (lids.w == lids.y) { w4.y += w4.w; w4.w = 0.0; } else if (lids.w == lids.z) { w4.z += w4.w; w4.w = 0.0; }
        }

        uint lid_arr[4] = { lids.x, lids.y, lids.z, lids.w };
        float w_arr[4]  = { w4.x, w4.y, w4.z, w4.w };

        float4 cols[4];
        float3 nrms[4];
        float rghs[4];
        float hts[4];
        float hsrc[4];
        float hmax = -1e9;
        [unroll]
        for (uint li = 0u; li < 4u; ++li) {
            if (w_arr[li] > 0.008) {
                uint l_idx = lid_arr[li];
                uint packed = light_p.terrain_layers[l_idx >> 2u][l_idx & 3u];
                uint aid = packed & 0xFFFFu;
                uint nid = (packed >> 16u) & 0xFFFFu;
                float4 ca;
                float3 tn;
                float r_l;
                if (is_photoreal_t) {
                    vt_sample_hex_2tap(aid, nid, normal_bc5_t, uv_w, dwx, dwy, ca, tn, r_l);
                } else {
                    ca = (aid > 0u)
                        ? bindless_textures[NonUniformResourceIndex(aid)].SampleGrad(pbr_sampler, uv_w, dwx, dwy)
                        : float4(0.55, 0.52, 0.45, 1.0);
                    tn = float3(0.0, 0.0, 1.0);
                    r_l = 0.80;
                    if (nid > 0u) {
                        float4 nm = bindless_textures[NonUniformResourceIndex(nid)].SampleGrad(pbr_sampler, uv_w, dwx, dwy);
                        float2 nxy = nm.xy * 2.0 - 1.0;
                        float nz = normal_bc5_t ? sqrt(max(1.0 - dot(nxy, nxy), 0.01)) : max(nm.z * 2.0 - 1.0, 0.12);
                        tn = float3(nxy, nz);
                    }
                }
                cols[li] = ca;
                nrms[li] = tn;
                rghs[li] = r_l;
                float luma = dot(ca.rgb, float3(0.299, 0.587, 0.114));
                float h_s = is_photoreal_t ? lerp(luma, ca.a, 0.78) : luma;
                hsrc[li] = h_s;
                float h_gain = is_photoreal_t ? 0.58 : 0.36;
                hts[li] = w_arr[li] + h_s * h_gain * smoothstep(0.0, 0.35, w_arr[li]);
                hmax = max(hmax, hts[li]);
            } else {
                cols[li] = float4(0.0, 0.0, 0.0, 0.0);
                nrms[li] = float3(0.0, 0.0, 1.0);
                rghs[li] = 0.82;
                hts[li] = -10.0;
                hsrc[li] = 0.5;
            }
        }
        float wsum = 0.0;
        float3 col_acc = float3(0.0, 0.0, 0.0);
        float3 nrm_acc = float3(0.0, 0.0, 0.0);
        float rgh_acc = 0.0;
        float h_acc = 0.0;
        float hcut = hmax - (is_photoreal_t ? 0.088 : 0.16);
        [unroll]
        for (uint li2 = 0u; li2 < 4u; ++li2) {
            if (w_arr[li2] > 0.008) {
                float bw = max(hts[li2] - hcut, 0.001) * w_arr[li2];
                col_acc += cols[li2].rgb * bw;
                nrm_acc += nrms[li2] * bw;
                rgh_acc += rghs[li2] * bw;
                h_acc   += hsrc[li2] * bw;
                wsum += bw;
            }
        }
        float inv_ws = 1.0 / max(wsum, 1e-5);
        float3 base_tint = (dm.base_color.w > 0.5) ? dm.base_color.xyz : float3(1.0, 1.0, 1.0);
        albedo = (col_acc * inv_ws) * base_tint * inp.inst_color;
        tn_blend = normalize(nrm_acc * inv_ws + float3(0.0, 0.0, 1e-4));
        float phys_rough = clamp(rgh_acc * inv_ws, 0.38, 0.98);
        baked_h = saturate(h_acc * inv_ws);

        // Naturalize excessive neon green while preserving biome vibrancy (exact match to pbr_shading.hlsli)
        float p_luma = dot(albedo, float3(0.2126, 0.7152, 0.0722));
        float p_max = max(albedo.r, max(albedo.g, albedo.b));
        float p_min = min(albedo.r, min(albedo.g, albedo.b));
        float p_sat = (p_max - p_min) / max(p_max, 0.001);
        float green_ex = smoothstep(0.04, 0.21, albedo.g - max(albedo.r, albedo.b)) * smoothstep(0.28, 0.66, p_sat);
        float3 photo_base = lerp(albedo, float3(p_luma, p_luma, p_luma), 0.20 * green_ex);
        float3 nat_green = photo_base * float3(1.04, 0.80, 0.84);
        albedo = lerp(photo_base, nat_green, green_ex * (is_photoreal_t ? 0.45 : 0.78));

        // Macro variation & fine soil grit baked cleanly into clipmap
        float macro_150 = (vnoise2(w_xy * 0.0042 + float2(3.1, 11.7)) - 0.5) * 0.28;
        float macro_m = macro_150 + (vnoise2(w_xy * 0.0135) - 0.5) * 0.20 + (vnoise2(w_xy * 0.036 + float2(7.3, 13.1)) - 0.5) * 0.12;
        float g1 = sin(w_xy.x * 0.53 + w_xy.y * 0.41) * cos(w_xy.x * 0.37 - w_xy.y * 0.61);
        float g2 = sin(w_xy.x * 1.67 - w_xy.y * 1.39 + g1 * 1.4) * cos(w_xy.x * 1.23 + w_xy.y * 1.81);
        float g3 = (vnoise2(w_xy * 1.85) - 0.5) * 2.0;
        float grit_v = g1 * 0.35 + g2 * 0.35 + g3 * 0.30;
        float3 biome_drift = lerp(float3(0.95, 0.99, 0.94), float3(1.06, 1.01, 0.93), saturate(macro_150 * 2.4 + 0.5));
        albedo *= biome_drift * clamp(1.0 + macro_m + 0.065 * grit_v, 0.68, 1.28);
        tn_blend = normalize(float3(tn_blend.xy * 1.22, tn_blend.z) + float3((g1 + g3 * 0.65) * 0.075, (g2 - g3 * 0.65) * 0.075, 0.0));
        micro_cav = lerp(0.76, 1.0, saturate(tn_blend.z * 0.5 + 0.5));
        float base_r = is_photoreal_t ? phys_rough : 0.78;
        rough = clamp(base_r - macro_m * 0.22, 0.34, 0.98);
    } else {
        float2 uv_tiled = inp.uv * uv_scale;
        float2 duvx = float2(vt_push.texel_world * 0.02 * uv_scale, 0.0);
        float2 duvy = float2(0.0, vt_push.texel_world * 0.02 * uv_scale);
        float l0 = float(min(dm.pbr_albedo_slot, 79u));
        float l1 = float(min(dm.pbr_normal_slot, 79u));
        float l2 = float(min(dm.pbr_orm_slot,    79u));
        float l3 = float(min(dm.pbr_wear_slot,   79u));
        float4 a0 = pbr_albedo_array.SampleGrad(pbr_sampler, float3(uv_tiled, l0), duvx, duvy);
        float4 a1 = pbr_albedo_array.SampleGrad(pbr_sampler, float3(uv_tiled, l1), duvx, duvy);
        float4 a2 = pbr_albedo_array.SampleGrad(pbr_sampler, float3(uv_tiled, l2), duvx, duvy);
        float4 a3 = pbr_albedo_array.SampleGrad(pbr_sampler, float3(uv_tiled, l3), duvx, duvy);
        float4 n0 = pbr_normal_array.SampleGrad(pbr_sampler, float3(uv_tiled, l0), duvx, duvy);
        float4 n1 = pbr_normal_array.SampleGrad(pbr_sampler, float3(uv_tiled, l1), duvx, duvy);
        float4 n2 = pbr_normal_array.SampleGrad(pbr_sampler, float3(uv_tiled, l2), duvx, duvy);
        float4 n3 = pbr_normal_array.SampleGrad(pbr_sampler, float3(uv_tiled, l3), duvx, duvy);
        float4 w = inp.vcolor;
        float cliff = smoothstep(0.18, 0.48, 1.0 - N_geom.y);
        w.w = max(w.w, cliff * 1.35);
        float h0 = a0.a * 0.38 + w.x;
        float h1 = a1.a * 0.38 + w.y;
        float h2 = a2.a * 0.38 + w.z;
        float h3 = a3.a * 0.38 + w.w;
        float hmax = max(max(h0, h1), max(h2, h3)) - 0.22;
        float bw0 = max(h0 - hmax, 0.001) * (0.04 + w.x);
        float bw1 = max(h1 - hmax, 0.001) * (0.04 + w.y);
        float bw2 = max(h2 - hmax, 0.001) * (0.04 + w.z);
        float bw3 = max(h3 - hmax, 0.001) * (0.04 + w.w);
        float inv_w = 1.0 / (bw0 + bw1 + bw2 + bw3);
        float sw0 = bw0 * inv_w; float sw1 = bw1 * inv_w; float sw2 = bw2 * inv_w; float sw3 = bw3 * inv_w;
        float3 base_tint = (dm.base_color.w > 0.5) ? dm.base_color.xyz : float3(1.0, 1.0, 1.0);
        albedo = (a0.rgb * sw0 + a1.rgb * sw1 + a2.rgb * sw2 + a3.rgb * sw3) * base_tint * inp.inst_color;
        float4 n_blend = n0 * sw0 + n1 * sw1 + n2 * sw2 + n3 * sw3;
        tn_blend = normalize(float3(n_blend.x * 2.0 - 1.0, n_blend.y * 2.0 - 1.0, max(n_blend.z * 2.0 - 1.0, 0.12)));
        rough = clamp(n_blend.a, 0.35, 0.98);
        baked_h = saturate(a0.a * sw0 + a1.a * sw1 + a2.a * sw2 + a3.a * sw3);
    }

    float baked_ao = saturate(micro_cav * clamp(inp.uv2.y, 0.24, 1.0));
    VtPsOut o;
    o.albedo_h = float4(saturate(albedo), baked_h);
    o.nrm_rgh  = float4(saturate(tn_blend.xy * 0.5 + 0.5), baked_ao, saturate(rough));
    o.geom     = float4(inp.world_pos.y, N_geom.x, N_geom.z, 1.0);
    return o;
}
