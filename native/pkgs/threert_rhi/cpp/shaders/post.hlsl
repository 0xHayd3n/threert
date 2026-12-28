// Pass 6: Filmic AgX / ACES Post-Process + GTAO + Bloom + Vignette + SDR/scRGB/HDR10 Output (SM 6.6)
#include "common.hlsli"

cbuffer SceneCB : register(b0) {
    SceneParams scene;
};

cbuffer LightingCB : register(b2) {
    LightingParams light_p;
};

struct PostPush {
    uint output_mode; // 0 = SRGB RTV, 1 = manual sRGB (RGBA8_UNORM), 2 = scRGB HDR16F linear, 3 = HDR10 ST.2084 PQ
};
#ifdef __spirv__
[[vk::push_constant]] PostPush post_push;
#else
ConstantBuffer<PostPush> post_push : register(b1);
#endif

Texture2D<float4>       hdr_tex          : register(t0);
Texture2D<float4>       bloom_tex        : register(t1);
Texture2D<float4>       gtao_tex         : register(t2);
Texture2D<float2>       motion_tex       : register(t3);
Texture2D<float>        linear_depth_tex : register(t4);
Texture2D<float>        reactive_tex     : register(t5);
Texture3D<float4>       froxel_int_tex   : register(t6);
Texture3D<float4>       gi_near_tex      : register(t7);
StructuredBuffer<uint2> cluster_grid_dbg : register(t8);
Texture2DArray<uint>    vsm_pt_dbg       : register(t9);
Texture2D<float4>       rt_dbg_tex       : register(t10);
StructuredBuffer<float> auto_exposure_buf: register(t11);
SamplerState            lin_samp         : register(s0);

struct PostOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

PostOut vs_post(uint vid : SV_VertexID) {
    static const float2 kPos[3] = {
        float2(-1.0, -1.0),
        float2( 3.0, -1.0),
        float2(-1.0,  3.0)
    };
    PostOut o;
    o.pos = float4(kPos[vid], 0.0, 1.0);
    o.uv = float2(kPos[vid].x * 0.5 + 0.5, 0.5 - kPos[vid].y * 0.5);
    return o;
}

float3 agx_default_contrast(float3 x) {
    float3 x2 = x * x;
    float3 x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

// Column-explicit AgX matrices matching WGSL mat3x3 column construction identically.
float3 tonemap_agx(float3 col_in) {
    float3 x = max(col_in, float3(1e-6, 1e-6, 1e-6));
    float3 v = float3(0.842479062253094, 0.0423282422610123, 0.0423756549057051) * x.x
             + float3(0.0784335999999992, 0.878468636469772, 0.0784336) * x.y
             + float3(0.0792237451477643, 0.0791661274605434, 0.879142973793104) * x.z;
    v = clamp(log2(max(v, float3(1e-6, 1e-6, 1e-6))), float3(-12.47393, -12.47393, -12.47393), float3(4.026069, 4.026069, 4.026069));
    v = (v - (-12.47393)) / (4.026069 - (-12.47393));
    v = agx_default_contrast(v);
    float3 o = float3( 1.19687900512017, -0.0528968517574562, -0.0529716355144438) * v.x
             + float3(-0.0980208811401368, 1.15190312990417, -0.0980434501171241) * v.y
             + float3(-0.0990297440797205, -0.0989611768448433, 1.15107367264116) * v.z;
    float3 c = saturate(o);
    return pow(c, float3(2.2, 2.2, 2.2));
}

// ACES 2.0-inspired luminance-preserving gamut-compressed filmic display transform:
// Avoids classic ACES 1.0 red/blue hue skew while delivering crisp cinema contrast & clean specular rolloff.
float3 tonemap_aces2(float3 col_in) {
    float3 x = max(col_in, float3(0.0, 0.0, 0.0));
    // Soft Rec.709 -> compressed working primaries (tames neon laser/plasma clipping)
    float3 v = float3(
        0.8752 * x.r + 0.0880 * x.g + 0.0368 * x.b,
        0.0450 * x.r + 0.9080 * x.g + 0.0470 * x.b,
        0.0185 * x.r + 0.0685 * x.g + 0.9130 * x.b
    );
    const float a = 2.51;
    const float b = 0.025;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    float3 m = saturate((v * (a * v + b)) / (v * (c * v + d) + e));
    // Gentle inverse matrix back toward Rec.709 with hue-stable highlight desaturation
    float3 o = float3(
         1.1505 * m.r - 0.1095 * m.g - 0.0410 * m.b,
        -0.0562 * m.r + 1.1112 * m.g - 0.0550 * m.b,
        -0.0191 * m.r - 0.0819 * m.g + 1.1010 * m.b
    );
    return saturate(o);
}

float3 tonemap_aces(float3 x) {
    return tonemap_aces2(x);
}

float3 linear_to_srgb(float3 c) {
    float3 lo = c * 12.92;
    float3 hi = 1.055 * pow(max(c, float3(0.0, 0.0, 0.0)), float3(1.0 / 2.4, 1.0 / 2.4, 1.0 / 2.4)) - 0.055;
    return float3(
        (c.r <= 0.0031308) ? lo.r : hi.r,
        (c.g <= 0.0031308) ? lo.g : hi.g,
        (c.b <= 0.0031308) ? lo.b : hi.b
    );
}

float3 srgb_to_linear(float3 s) {
    float3 lo = s * (1.0 / 12.92);
    float3 hi = pow(max((s + 0.055) * (1.0 / 1.055), float3(0.0, 0.0, 0.0)), float3(2.4, 2.4, 2.4));
    return float3(
        (s.r <= 0.04045) ? lo.r : hi.r,
        (s.g <= 0.04045) ? lo.g : hi.g,
        (s.b <= 0.04045) ? lo.b : hi.b
    );
}

float3 linear_rec709_to_pq_nits(float3 nits709) {
    // Rec.709 -> Rec.2020 matrix, normalized to SMPTE ST.2084 PQ 10000-nit absolute scale
    float3 nits2020 = float3(
        0.6274040 * nits709.r + 0.3292820 * nits709.g + 0.0433136 * nits709.b,
        0.0690970 * nits709.r + 0.9195400 * nits709.g + 0.0113612 * nits709.b,
        0.0163916 * nits709.r + 0.0880132 * nits709.g + 0.8955950 * nits709.b
    );
    float3 y = saturate(max(nits2020, float3(0.0, 0.0, 0.0)) * (1.0 / 10000.0));
    const float m1 = 0.1593017578125;
    const float m2 = 78.84375;
    const float c1 = 0.8359375;
    const float c2 = 18.8515625;
    const float c3 = 18.6875;
    float3 ym1 = pow(max(y, float3(0.0, 0.0, 0.0)), float3(m1, m1, m1));
    return pow(saturate((c1 + c2 * ym1) / (1.0 + c3 * ym1)), float3(m2, m2, m2));
}

// True HDR peak-nits highlight-preserving shoulder (GT-style luminance rolloff):
// Preserves AgX/ACES SDR midtones at `paper_white` while expanding specular/emissive HDR peaks smoothly up to `peak_nits`.
float3 tonemap_true_hdr_nits(float3 hdr, float paper_white, float peak_nits, bool use_aces) {
    float3 sdr_base = use_aces ? tonemap_aces(hdr) : tonemap_agx(hdr);
    float luma = dot(hdr, float3(0.2126, 0.7152, 0.0722));
    float max_ratio = max(peak_nits / max(paper_white, 80.0), 1.5);
    // Smooth specular headroom curve above SDR 1.0: saturates smoothly toward `max_ratio`
    float excess = max(luma - 0.85, 0.0);
    float hdr_boost = 1.0 + (max_ratio - 1.0) * (excess / (excess + max_ratio * 1.35));
    // Desaturate ultra-bright cores gently toward white so laser bolts & suns glow naturally on HDR OLED/MiniLED
    float3 expanded = sdr_base * hdr_boost;
    float desat = saturate((hdr_boost - 1.2) / max(max_ratio * 1.4, 1.0)) * 0.35;
    float elum = dot(expanded, float3(0.2126, 0.7152, 0.0722));
    expanded = lerp(expanded, float3(elum, elum, elum), desat);
    return min(expanded * paper_white, float3(peak_nits, peak_nits, peak_nits));
}

float3 hsv_to_rgb_dbg(float h, float s, float v) {
    float3 k = float3(1.0, 2.0 / 3.0, 1.0 / 3.0);
    float3 p = abs(frac(float3(h, h, h) + k) * 6.0 - 3.0);
    return v * lerp(float3(1.0, 1.0, 1.0), saturate(p - 1.0), s);
}

float4 fs_post(PostOut inp) : SV_Target0 {
    uint dbg_view = scene.temporal_meta.y;
    if (dbg_view != 0u) {
        float3 dbg_c = float3(0.0, 0.0, 0.0);
        if (dbg_view == 1u) {
            // Motion Vector Debug View: HSV hue = screen direction, brightness = pixel speed
            float2 mv = motion_tex.SampleLevel(lin_samp, inp.uv, 0.0);
            float2 mv_px = mv * max(scene.viewport_params.xy, float2(320.0, 180.0));
            float mag = length(mv_px);
            float ang = atan2(mv_px.y, mv_px.x) * (1.0 / 6.2831853) + 0.5;
            float val = saturate(log2(1.0 + mag * 1.8) * 0.28);
            // Subtle dark scene underlay so ship silhouettes remain recognizable beneath vectors
            float3 under = tonemap_agx(safe_hdr3(hdr_tex.SampleLevel(lin_samp, inp.uv, 0.0).rgb, 64.0)) * 0.14;
            dbg_c = under + hsv_to_rgb_dbg(ang, 0.92, val);
        } else if (dbg_view == 2u) {
            float ld = linear_depth_tex.SampleLevel(lin_samp, inp.uv, 0.0);
            float z_far = max(scene.camera_params.y, 10.0);
            float v = 1.0 - saturate(log2(1.0 + max(ld, 0.0)) / log2(1.0 + z_far));
            dbg_c = float3(v, v * 0.92, v * 0.85);
        } else if (dbg_view == 3u) {
            float r = reactive_tex.SampleLevel(lin_samp, inp.uv, 0.0);
            float3 under = tonemap_agx(safe_hdr3(hdr_tex.SampleLevel(lin_samp, inp.uv, 0.0).rgb, 64.0)) * 0.20;
            dbg_c = under + float3(r, r * 0.45, r * 0.10);
        } else if (dbg_view == 4u) {
            // VSM Clipmap & Page Cache Visualizer (green=cached, red=dirty, tint=clipmap level)
            float ld = linear_depth_tex.SampleLevel(lin_samp, inp.uv, 0.0);
            float z_near = max(light_p.cluster_params.x, 0.05);
            float z_far  = max(light_p.cluster_params.y, z_near + 1.0);
            float3 under = tonemap_agx(safe_hdr3(hdr_tex.SampleLevel(lin_samp, inp.uv, 0.0).rgb, 64.0)) * 0.35;
            dbg_c = under;
            if (ld > z_near && ld < z_far * 0.98) {
                float4 pc_far4 = mul_col(scene.inv_view_proj, float4(0.0, 0.0, 1.0, 1.0));
                float3 cam_fwd = normalize(pc_far4.xyz / max(abs(pc_far4.w), 1e-6) - scene.cam_pos.xyz);
                float4 pf4 = mul_col(scene.inv_view_proj, float4(inp.uv.x * 2.0 - 1.0, 1.0 - inp.uv.y * 2.0, 1.0, 1.0));
                float3 rdir = normalize(pf4.xyz / max(abs(pf4.w), 1e-6) - scene.cam_pos.xyz);
                float3 wp = scene.cam_pos.xyz + rdir * (ld / max(dot(rdir, cam_fwd), 0.08));
                float cdist = length(wp - scene.cam_pos.xyz);
                static const float3 kClipCol[4] = {
                    float3(0.15, 0.95, 0.35), float3(0.20, 0.72, 1.00),
                    float3(1.00, 0.80, 0.18), float3(1.00, 0.32, 0.65)
                };
                [unroll]
                for (uint c = 0u; c < VSM_CLIPMAPS; ++c) {
                    if (c < 3u && cdist > light_p.vsm_extents[c] * 1.35) continue;
                    float4 lc = mul_col(light_p.vsm_vp[c], float4(wp, 1.0));
                    float2 suv = float2(lc.x / max(abs(lc.w), 1e-5) * 0.5 + 0.5, 0.5 - lc.y / max(abs(lc.w), 1e-5) * 0.5);
                    if (suv.x > 0.01 && suv.x < 0.99 && suv.y > 0.01 && suv.y < 0.99) {
                        float2 pf = suv * float(VSM_VPAGES);
                        uint2 pg = min(uint2(pf), uint2(VSM_VPAGES - 1u, VSM_VPAGES - 1u));
                        uint pte = vsm_pt_dbg.Load(int4(int2(pg), int(c), 0));
                        float2 grid_d = min(frac(pf), 1.0 - frac(pf));
                        float border = (min(grid_d.x, grid_d.y) < 0.04) ? 1.0 : 0.0;
                        float3 tile_c = ((pte & VSM_PTE_DIRTY) != 0u) ? float3(1.0, 0.25, 0.12) : kClipCol[c];
                        dbg_c = lerp(under + tile_c * 0.42, float3(1.0, 1.0, 1.0), border * 0.65);
                        break;
                    }
                }
            }
        } else if (dbg_view == 5u) {
            // Clustered Forward+ Light Density Heatmap
            float ld = linear_depth_tex.SampleLevel(lin_samp, inp.uv, 0.0);
            float z_near = max(light_p.cluster_params.x, 0.05);
            float z_far  = max(light_p.cluster_params.y, z_near + 1.0);
            uint cx = min(uint(inp.uv.x * float(CLUSTER_X)), CLUSTER_X - 1u);
            uint cy = min(uint(inp.uv.y * float(CLUSTER_Y)), CLUSTER_Y - 1u);
            uint cz = compute_log_slice(clamp(ld, z_near, z_far), z_near, z_far, CLUSTER_Z);
            uint cnt = cluster_grid_dbg[cx + cy * CLUSTER_X + cz * (CLUSTER_X * CLUSTER_Y)].y;
            float t = saturate(float(cnt) / 16.0);
            float3 heat = hsv_to_rgb_dbg(lerp(0.66, 0.0, t), 0.95, max(t, 0.08));
            float3 under = tonemap_agx(safe_hdr3(hdr_tex.SampleLevel(lin_samp, inp.uv, 0.0).rgb, 64.0)) * 0.28;
            dbg_c = under + heat * (cnt > 0u ? 0.78 : 0.0);
        } else if (dbg_view == 6u) {
            // Real-Time Brixel GI Radiance Visualizer
            float ld = linear_depth_tex.SampleLevel(lin_samp, inp.uv, 0.0);
            float z_near = max(light_p.cluster_params.x, 0.05);
            float z_far  = max(light_p.cluster_params.y, z_near + 1.0);
            float4 pc_far4 = mul_col(scene.inv_view_proj, float4(0.0, 0.0, 1.0, 1.0));
            float3 cam_fwd = normalize(pc_far4.xyz / max(abs(pc_far4.w), 1e-6) - scene.cam_pos.xyz);
            float4 pf4 = mul_col(scene.inv_view_proj, float4(inp.uv.x * 2.0 - 1.0, 1.0 - inp.uv.y * 2.0, 1.0, 1.0));
            float3 rdir = normalize(pf4.xyz / max(abs(pf4.w), 1e-6) - scene.cam_pos.xyz);
            float3 wp = scene.cam_pos.xyz + rdir * (clamp(ld, z_near, z_far) / max(dot(rdir, cam_fwd), 0.08));
            float3 dims = float3(float(GI_DIM_XZ), float(GI_DIM_Y), float(GI_DIM_XZ));
            float3 u0 = (wp - light_p.gi_near_origin.xyz) / (max(light_p.gi_near_origin.w, 0.25) * dims);
            float3 gi_c = (all(u0 > float3(0.0, 0.0, 0.0)) && all(u0 < float3(1.0, 1.0, 1.0)))
                ? gi_near_tex.SampleLevel(lin_samp, u0, 0.0).rgb
                : float3(0.02, 0.02, 0.04);
            dbg_c = tonemap_agx(gi_c * 2.2);
        } else if (dbg_view == 7u) {
            // Froxel Volumetric In-Scattering Visualizer
            float ld = linear_depth_tex.SampleLevel(lin_samp, inp.uv, 0.0);
            float z_near = max(light_p.cluster_params.x, 0.05);
            float z_far  = max(light_p.cluster_params.y, z_near + 1.0);
            float zn = log(clamp(ld, z_near, z_far) / z_near) / max(log(z_far / z_near), 1e-4);
            float4 v = froxel_int_tex.SampleLevel(lin_samp, float3(inp.uv, saturate(zn)), 0.0);
            dbg_c = tonemap_agx(v.rgb * 2.4 + float3(1.0 - v.a, 1.0 - v.a, 1.0 - v.a) * 0.15);
        } else if (dbg_view == 8u) {
            // Phase 5: Denoised Hardware DXR 1.1 / RayQuery Specular Reflections Visualizer
            float4 rts = rt_dbg_tex.SampleLevel(lin_samp, inp.uv, 0.0);
            dbg_c = tonemap_agx(safe_hdr3(rts.rgb, 32.0));
        } else if (dbg_view == 9u) {
            // Phase 5: Denoised Hardware DXR 1.1 / RayQuery Soft Area-Light Sun Shadows Visualizer
            float sh = saturate(rt_dbg_tex.SampleLevel(lin_samp, inp.uv, 0.0).a);
            dbg_c = float3(sh, sh, sh);
        }
        if (post_push.output_mode == 1u) return float4(linear_to_srgb(dbg_c), 1.0);
        if (post_push.output_mode == 3u) return float4(linear_rec709_to_pq_nits(dbg_c * 250.0), 1.0);
        return float4(dbg_c, 1.0);
    }

    float2 vp_sz = max(scene.viewport_params.xy, float2(320.0, 180.0));
    float2 sample_uv = inp.uv;
    float heat_disp = 0.0;
    float2 heat_off = float2(0.0, 0.0);

    // P15: Screen-Space Refractive Heat Distortion (ion exhaust plumes, reactor shockwaves & desert horizon mirage)
    if ((scene.feature_flags & 32u) != 0u && scene.atmo_ground_tint.w > 0.05) {
        float2 tx = 1.0 / vp_sz;
        float rC = reactive_tex.SampleLevel(lin_samp, inp.uv, 0.0);
        float rL = reactive_tex.SampleLevel(lin_samp, inp.uv - float2(tx.x * 3.0, 0.0), 0.0);
        float rR = reactive_tex.SampleLevel(lin_samp, inp.uv + float2(tx.x * 3.0, 0.0), 0.0);
        float rD = reactive_tex.SampleLevel(lin_samp, inp.uv - float2(0.0, tx.y * 3.0), 0.0);
        float rU = reactive_tex.SampleLevel(lin_samp, inp.uv + float2(0.0, tx.y * 3.0), 0.0);
        float rMax = max(rC, max(max(rL, rR), max(rD, rU)));
        float heat_m = smoothstep(0.42, 0.86, rMax);
        if (heat_m > 0.005) {
            float t_h = scene.time_sec;
            float2 wave = float2(
                sin(inp.uv.y * 145.0 - t_h * 19.5 + inp.uv.x * 38.0) + 0.55 * cos(inp.uv.x * 92.0 + t_h * 14.0),
                cos(inp.uv.x * 138.0 + t_h * 17.5 - inp.uv.y * 42.0) + 0.55 * sin(inp.uv.y * 86.0 - t_h * 13.0)
            );
            float2 grad = float2(rR - rL, rU - rD);
            heat_off = (wave * 0.65 + grad * 2.4) * (tx * 3.4 * heat_m);
            sample_uv = clamp(inp.uv + heat_off, float2(0.001, 0.001), float2(0.999, 0.999));
            heat_disp = heat_m;
        }
    } else if ((scene.feature_flags & 128u) != 0u && scene.csm_splits.w < -0.02) {
        // Desert / volcanic horizon thermal mirage (strictly distant depths > 165m; zero foreground blur!)
        float z_mir = linear_depth_tex.SampleLevel(lin_samp, inp.uv, 0.0);
        float mir_str = saturate(-scene.csm_splits.w);
        float dist_m = smoothstep(165.0, 620.0, z_mir) * smoothstep(0.88, 0.18, inp.uv.y);
        float mir = mir_str * dist_m;
        if (mir > 0.005) {
            float2 tx = 1.0 / vp_sz;
            float t_h = scene.time_sec;
            float w1 = sin(inp.uv.y * 170.0 + t_h * 9.5 + sin(inp.uv.x * 46.0 + t_h * 3.2) * 1.4);
            float w2 = cos(inp.uv.x * 110.0 - t_h * 7.2 + inp.uv.y * 65.0);
            heat_off = float2(w1 * 1.55, w2 * 0.85) * (tx * 2.1 * mir);
            sample_uv = clamp(inp.uv + heat_off, float2(0.001, 0.001), float2(0.999, 0.999));
            heat_disp = mir * 0.45;
        }
    }

    // W1: Photorealistic Refractive Raindrops on Camera Lens / Battlefront Visor (2 irregular layers,
    // optical refraction of live scene + subtle luma-scaled rim specular — zero opaque grey dots!)
    float lens_glint = 0.0;
    if ((scene.feature_flags & 128u) != 0u && scene.wx_enabled != 0u && scene.wx_surface.y > 0.03) {
        float r_str = saturate(scene.wx_surface.y);
        float2 aspect_uv = inp.uv * float2(vp_sz.x / max(vp_sz.y, 1.0), 1.0);
        float edge_bias = smoothstep(0.22, 0.68, length(inp.uv - float2(0.5, 0.5)));
        [unroll]
        for (int li = 0; li < 2; ++li) {
            float2 sc = (li == 0) ? float2(5.6, 3.8) : float2(11.4, 7.2);
            float2 gp = aspect_uv * sc + float2(float(li) * 3.71, float(li) * 1.93);
            float2 gi = floor(gp);
            float2 gf = frac(gp) - float2(0.5, 0.5);
            float rh = hash21(gi + float2(13.7 + float(li) * 31.1, 29.1));
            float thresh = (li == 0) ? 0.66 : 0.72;
            if (rh > thresh) {
                float cyc = frac(scene.time_sec * (0.18 + 0.28 * rh) + rh * 11.7);
                float slide_y = -0.32 + cyc * 0.64;
                float jx = (hash21(gi + float2(5.1, 41.3 + float(li) * 17.0)) - 0.5) * 0.62 + sin(cyc * 7.5 + rh * 14.0) * 0.025;
                float2 dp = gf - float2(jx, slide_y);
                float drop_r = (li == 0 ? 0.068 : 0.052) * (0.72 + 0.58 * frac(rh * 19.3));
                float d_drop = length(dp * float2(1.0, 0.78));
                float drop_m = (1.0 - smoothstep(drop_r * 0.45, drop_r, d_drop)) * smoothstep(0.0, 0.16, cyc) * (1.0 - smoothstep(0.74, 1.0, cyc));
                float active_drop = drop_m * r_str * (0.28 + 0.72 * edge_bias);
                if (active_drop > 0.01) {
                    float2 n_drop = dp / max(drop_r, 0.01);
                    sample_uv = clamp(sample_uv - n_drop * (0.014 * active_drop), float2(0.001, 0.001), float2(0.999, 0.999));
                    float rim_c = pow(saturate(d_drop / max(drop_r, 0.01)), 3.2) * smoothstep(0.10, 0.85, -n_drop.y);
                    lens_glint = max(lens_glint, active_drop * rim_c * 0.34);
                }
            }
        }
    }

    float3 hdr = safe_hdr3(hdr_tex.SampleLevel(lin_samp, sample_uv, 0.0).rgb, 64.0);
    // G7: Selective Star-Safe Edge Anti-Aliasing in Galaxy Native Mode (no temporal upscaler):
    // Smooths 3D planet silhouettes/rings and continuous diagonal hyperlane splines while leaving
    // every isolated 1px pinpoint star 100% razor-sharp!
    if ((scene.feature_flags & 1024u) != 0u && scene.temporal_meta.x == 0u) {
        float2 tx = 1.0 / vp_sz;
        float z_far = max(scene.camera_params.y, 100.0);
        float zC = linear_depth_tex.SampleLevel(lin_samp, sample_uv, 0.0);
        float zN = linear_depth_tex.SampleLevel(lin_samp, sample_uv + float2(0.0, -tx.y), 0.0);
        float zS = linear_depth_tex.SampleLevel(lin_samp, sample_uv + float2(0.0,  tx.y), 0.0);
        float zE = linear_depth_tex.SampleLevel(lin_samp, sample_uv + float2( tx.x, 0.0), 0.0);
        float zW = linear_depth_tex.SampleLevel(lin_samp, sample_uv + float2(-tx.x, 0.0), 0.0);
        bool near_planet = min(zC, min(min(zN, zS), min(zE, zW))) < (z_far * 0.85);

        float3 cNW = safe_hdr3(hdr_tex.SampleLevel(lin_samp, sample_uv + float2(-tx.x, -tx.y), 0.0).rgb, 64.0);
        float3 cNE = safe_hdr3(hdr_tex.SampleLevel(lin_samp, sample_uv + float2( tx.x, -tx.y), 0.0).rgb, 64.0);
        float3 cSW = safe_hdr3(hdr_tex.SampleLevel(lin_samp, sample_uv + float2(-tx.x,  tx.y), 0.0).rgb, 64.0);
        float3 cSE = safe_hdr3(hdr_tex.SampleLevel(lin_samp, sample_uv + float2( tx.x,  tx.y), 0.0).rgb, 64.0);
        float3 luma_w = float3(0.299, 0.587, 0.114);
        // Log-compressed luma keeps HDR planet rims & bright hyperlanes stable without clipping
        float lM  = log2(1.0 + dot(hdr, luma_w));
        float lNW = log2(1.0 + dot(cNW, luma_w));
        float lNE = log2(1.0 + dot(cNE, luma_w));
        float lSW = log2(1.0 + dot(cSW, luma_w));
        float lSE = log2(1.0 + dot(cSE, luma_w));
        float lMin = min(lM, min(min(lNW, lNE), min(lSW, lSE)));
        float lMax = max(lM, max(max(lNW, lNE), max(lSW, lSE)));
        float lRange = lMax - lMin;

        // Protect isolated 1px pinpoint stars (bright center surrounded by dark corners, outside 3D planets)
        bool is_pinpoint_star = !near_planet &&
            (lM > max(max(lNW, lNE), max(lSW, lSE)) * 1.28 + 0.025);

        if (!is_pinpoint_star && lRange > max(0.032, lMax * 0.10)) {
            float2 dir;
            dir.x = -((lNW + lNE) - (lSW + lSE));
            dir.y =  ((lNW + lSW) - (lNE + lSE));
            float dir_mag = length(dir);
            if (near_planet || dir_mag > 0.024) {
                float dir_red = max((lNW + lNE + lSW + lSE) * 0.03125, 0.0078125);
                float rcp_min = 1.0 / (min(abs(dir.x), abs(dir.y)) + dir_red);
                dir = clamp(dir * rcp_min, float2(-4.0, -4.0), float2(4.0, 4.0)) * tx;

                float3 rgbA = 0.5 * (
                    safe_hdr3(hdr_tex.SampleLevel(lin_samp, sample_uv + dir * (1.0 / 3.0 - 0.5), 0.0).rgb, 64.0) +
                    safe_hdr3(hdr_tex.SampleLevel(lin_samp, sample_uv + dir * (2.0 / 3.0 - 0.5), 0.0).rgb, 64.0)
                );
                float3 rgbB = rgbA * 0.5 + 0.25 * (
                    safe_hdr3(hdr_tex.SampleLevel(lin_samp, sample_uv + dir * -0.5, 0.0).rgb, 64.0) +
                    safe_hdr3(hdr_tex.SampleLevel(lin_samp, sample_uv + dir *  0.5, 0.0).rgb, 64.0)
                );
                float lB = log2(1.0 + dot(rgbB, luma_w));
                float3 aa_col = (lB < lMin || lB > lMax) ? rgbA : rgbB;
                float aa_blend = near_planet ? 0.92 : 0.78;
                hdr = lerp(hdr, aa_col, aa_blend);
            }
        }
    }
    if (heat_disp > 0.05) {
        // Subtle optical dispersion along strong refractive shockwaves & hot plasma exhaust
        float2 d_uv = heat_off * 0.24;
        float r_ch = safe_hdr3(hdr_tex.SampleLevel(lin_samp, clamp(sample_uv + d_uv, float2(0.001, 0.001), float2(0.999, 0.999)), 0.0).rgb, 64.0).r;
        float b_ch = safe_hdr3(hdr_tex.SampleLevel(lin_samp, clamp(sample_uv - d_uv, float2(0.001, 0.001), float2(0.999, 0.999)), 0.0).rgb, 64.0).b;
        hdr.r = lerp(hdr.r, r_ch, heat_disp * 0.55);
        hdr.b = lerp(hdr.b, b_ch, heat_disp * 0.55);
    }
    float ign_p = frac(52.9829189 * frac(dot(inp.pos.xy + float2(scene.time_sec * 17.0, scene.time_sec * 31.0), float2(0.06711056, 0.00583715))));

    // P4: Per-Object & Camera Velocity Motion Blur (180-deg shutter, zero blur on static pixels;
    // disabled in Galactic Conquest (TR_RHI_FEAT_GALAXY_SKY = 1024u) so planets & map never smear/drag on pan/zoom!)
    float2 mv_uv = motion_tex.SampleLevel(lin_samp, sample_uv, 0.0);
    float mv_px = length(mv_uv * vp_sz);
    if ((scene.feature_flags & 1024u) == 0u && mv_px > 1.35 && mv_px < 96.0) {
        float2 blur_v = clamp(mv_uv * 0.36, float2(-0.014, -0.014), float2(0.014, 0.014));
        float z_ref = linear_depth_tex.SampleLevel(lin_samp, inp.uv, 0.0);
        float3 mb_acc = hdr;
        float mb_w = 1.0;
        [unroll]
        for (int mi = 0; mi < 4; ++mi) {
            float t = ((float(mi) + ign_p) * 0.25 - 0.5);
            float2 suv = clamp(inp.uv + blur_v * t, float2(0.001, 0.001), float2(0.999, 0.999));
            float zs = linear_depth_tex.SampleLevel(lin_samp, suv, 0.0);
            float dw = smoothstep(max(z_ref * 0.25, 4.0), 0.0, abs(zs - z_ref));
            mb_acc += safe_hdr3(hdr_tex.SampleLevel(lin_samp, suv, 0.0).rgb, 64.0) * dw;
            mb_w += dw;
        }
        hdr = mb_acc / max(mb_w, 1.0);
    }

    // D5: Physical Bokeh Depth of Field (strictly gated via TR_RHI_FEAT_CINEMA_DOF to Title / Cinematic / Battlefront close-up;
    // completely bypassed during high RTS tactical camera so unit silhouettes & selection rings stay 100% razor-sharp!)
    if ((scene.feature_flags & 8388608u) != 0u) {
        float z_far = max(scene.camera_params.y, 100.0);
        float z_c = linear_depth_tex.SampleLevel(lin_samp, sample_uv, 0.0);
        // Keep distant starfield/skybox infinity pixels razor-sharp (cinema lenses at 150m+ focus are hyperfocal!)
        if (z_c < z_far * 0.78) {
            float z_f[5];
            z_f[0] = linear_depth_tex.SampleLevel(lin_samp, float2(0.50, 0.50), 0.0);
            z_f[1] = linear_depth_tex.SampleLevel(lin_samp, float2(0.45, 0.50), 0.0);
            z_f[2] = linear_depth_tex.SampleLevel(lin_samp, float2(0.55, 0.50), 0.0);
            z_f[3] = linear_depth_tex.SampleLevel(lin_samp, float2(0.50, 0.45), 0.0);
            z_f[4] = linear_depth_tex.SampleLevel(lin_samp, float2(0.50, 0.55), 0.0);
            float f_sum = 0.0;
            float f_cnt = 0.0;
            [unroll]
            for (int fi = 0; fi < 5; ++fi) {
                if (z_f[fi] > 2.0 && z_f[fi] < z_far * 0.78) {
                    f_sum += z_f[fi];
                    f_cnt += 1.0;
                }
            }
            float focus_z = clamp((f_cnt > 0.5) ? (f_sum / f_cnt) : 180.0, 14.0, 520.0);
            float dead_zone = max(focus_z * 0.55, 55.0);
            float coc_span = max(focus_z * 1.45, 145.0);
            float coc = saturate((abs(z_c - focus_z) - dead_zone) / coc_span);
            if (coc > 0.08) {
                float2 tx = 1.0 / vp_sz;
                float max_rad = coc * 2.15;
                float3 dof_acc = hdr;
                float dof_w = 1.0;
                static const float kGoldenAng = 2.39996323;
                [unroll]
                for (int di = 1; di <= 10; ++di) {
                    float frac_r = sqrt((float(di) + ign_p * 0.5) / 10.5);
                    float ang = float(di) * kGoldenAng + ign_p * 6.28318;
                    float2 off = float2(cos(ang), sin(ang)) * (frac_r * max_rad) * tx;
                    float2 suv = clamp(sample_uv + off, float2(0.001, 0.001), float2(0.999, 0.999));
                    float zs = linear_depth_tex.SampleLevel(lin_samp, suv, 0.0);
                    if (zs >= z_far * 0.78) continue;
                    float scoc = saturate((abs(zs - focus_z) - dead_zone) / coc_span);
                    float fg_ok = (zs < z_c) ? 1.0 : smoothstep(0.06, 0.28, scoc);
                    float3 sc = safe_hdr3(hdr_tex.SampleLevel(lin_samp, suv, 0.0).rgb, 32.0);
                    float lum = dot(sc, float3(0.2126, 0.7152, 0.0722));
                    float w = fg_ok * (0.88 + 0.18 * smoothstep(1.5, 5.0, lum));
                    dof_acc += sc * w;
                    dof_w += w;
                }
                hdr = lerp(hdr, dof_acc / max(dof_w, 1.0), smoothstep(0.08, 0.45, coc) * 0.52);
            }
        }
    }

    if ((scene.feature_flags & 512u) != 0u) {
        // P3/L2: Combined GTAO (r) + 10-step Screen-Space Sun Contact Micro-Shadows (b)
        float4 gtao_s = gtao_tex.SampleLevel(lin_samp, inp.uv, 0.0);
        float ao = clamp(gtao_s.r, 0.14, 1.0);
        float sun_c = (gtao_s.b > 0.02) ? clamp(gtao_s.b, 0.36, 1.0) : 1.0;
        float luma = dot(hdr, float3(0.2126, 0.7152, 0.0722));
        float em_protect = smoothstep(1.35, 3.60, luma);
        float ao_floor = ((scene.feature_flags & 128u) != 0u) ? 0.26 : 0.32;
        float ao_gain = lerp(lerp(ao_floor, 1.0, ao) * sun_c, 1.0, em_protect);
        hdr *= ao_gain;
    }
    if (lens_glint > 0.005) {
        float drop_luma = clamp(dot(hdr, float3(0.2126, 0.7152, 0.0722)), 0.04, 0.95);
        hdr += (hdr * 0.55 + float3(0.42, 0.48, 0.58) * drop_luma) * lens_glint;
    }
    // W1: Subtle peripheral storm dust / blizzard visor edge haze (strictly outer screen rim, never blurs center!)
    if ((scene.feature_flags & 128u) != 0u && scene.wx_enabled != 0u && scene.wx_surface.z > 0.03) {
        float2 dc = inp.uv - float2(0.5, 0.5);
        float rim_m = smoothstep(0.32, 0.76, length(dc)) * saturate(scene.wx_surface.z);
        float gust_n = vnoise2(inp.uv * float2(4.2, 2.8) - float2(scene.time_sec * 1.4, scene.time_sec * 0.45));
        float3 dust_c = max(scene.wx_horizon.rgb, scene.fog_color_density.xyz);
        hdr = lerp(hdr, dust_c * (0.85 + 0.30 * gust_n), rim_m * (0.14 + 0.14 * gust_n));
    }
    if ((scene.feature_flags & 2u) != 0u) {
        float3 bloom = safe_hdr3(bloom_tex.SampleLevel(lin_samp, inp.uv, 0.0).rgb, 32.0);
        hdr += bloom * scene.post_params.y;
    }
    float auto_exp = ((scene.feature_flags & 4194304u) != 0u)
        ? clamp(auto_exposure_buf[0], 0.78, 1.26)
        : 1.0;
    if ((scene.feature_flags & 128u) != 0u && scene.wx_enabled != 0u && scene.wx_surface.w > 0.05) {
        // Prevent auto-exposure from washing out genuine dark night / eclipse scenes!
        auto_exp = lerp(auto_exp, min(auto_exp, 0.96), saturate(scene.wx_surface.w));
    }
    hdr *= scene.post_params.x * auto_exp;

    // Phase 6.4: Parameterized shadow detail calibration (`hdrShadows` in [-1..+1]) before display tone mapping
    float shadow_lift = clamp(scene.phase6_lod_hdr.y, -1.0, 1.0);
    if (abs(shadow_lift) > 0.005) {
        float l_sh = dot(hdr, float3(0.2126, 0.7152, 0.0722));
        float toe_w = exp(-max(l_sh, 0.0) * 2.4);
        hdr *= exp2(shadow_lift * 0.65 * toe_w);
    }

    float2 d = inp.uv - float2(0.5, 0.5);
    hdr *= 1.0 - dot(d, d) * 0.24;

    bool use_aces = (scene.post_params.z > 0.5) || (scene.phase6_lod_hdr.z > 0.5);
    if (post_push.output_mode == 2u || post_push.output_mode == 3u) {
        float peak_nits   = (scene.hdr_params.x > 100.0) ? scene.hdr_params.x : 1000.0;
        float paper_white = (scene.hdr_params.y > 40.0)  ? scene.hdr_params.y : 203.0;
        float3 nits = tonemap_true_hdr_nits(hdr, paper_white, peak_nits, use_aces);
        if (post_push.output_mode == 3u) {
            return float4(linear_rec709_to_pq_nits(nits), 1.0);
        }
        // scRGB FP16 linear (1.0 == 80 nits, so 203 nits == 2.5375, 1000 nits == 12.5)
        return float4(nits * (1.0 / 80.0), 1.0);
    }

    float3 mapped = use_aces ? tonemap_aces(hdr) : tonemap_agx(hdr);
    // G6/P4/L2: Subtle cinema S-curve, vibrance retention & anti-banding optical micro-grain
    if ((scene.feature_flags & 32u) != 0u) {
        float ml = dot(mapped, float3(0.2126, 0.7152, 0.0722));
        mapped = lerp(float3(ml, ml, ml), mapped, 1.12);
        mapped = saturate(mapped * (0.94 + 0.14 * smoothstep(0.06, 0.65, ml)));
    } else if ((scene.feature_flags & 128u) != 0u) {
        // L2: Outdoor Daylight Cinema Filmic Grade (deepens shadowed crevices & retains natural chlorophyll/sand richness)
        float ml = dot(mapped, float3(0.2126, 0.7152, 0.0722));
        mapped = lerp(float3(ml, ml, ml), mapped, 1.10);
        mapped = saturate(mapped * (0.91 + 0.16 * smoothstep(0.08, 0.62, ml)));
    }
    // Perceptual sRGB-space static triangular-free anti-banding dither (±0.38 LSB in 8-bit sRGB):
    // Eliminates 8-bit banding cleanly without 12.92x linear-to-sRGB shadow snow or boiling grain in Space/Galaxy!
    float ign_static = frac(52.9829189 * frac(dot(inp.pos.xy, float2(0.06711056, 0.00583715))));
    float3 srgb_out = saturate(linear_to_srgb(mapped) + (ign_static - 0.5) * (0.76 / 255.0));
    if (post_push.output_mode == 1u) {
        return float4(srgb_out, 1.0);
    }
    // output_mode 0 (SRGBA8_UNORM hardware sRGB encodes linear -> sRGB back to srgb_out)
    return float4(srgb_to_linear(srgb_out), 1.0);
}
