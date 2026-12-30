// Pass 3b-alpha & 3b-lines: General World-Space Transparent/Additive Textured Triangles + Lines
// Renders selection rings, shields, engine plumes, clouds, water sheets, decals, hyperlane ribbons,
// and world-space tactical lines/arrows onto the HDR + Reactive MRT with SM 6.6 bindless texturing.
#include "common.hlsli"

cbuffer SceneCB : register(b0) {
    SceneParams scene;
};

struct AlphaPush {
    uint base_vert;
};
#ifdef __spirv__
[[vk::push_constant]] AlphaPush alpha_push;
#else
ConstantBuffer<AlphaPush> alpha_push : register(b1);
#endif

struct AlphaVertex {
    float3 pos;
    float2 uv;
    uint   color;
    uint   tex_id;
    uint   flags; // bit0=additive, bit1=hdr_emissive_boost, bit2=mask_from_luma
};

struct AlphaQuad {
    float3 center;
    uint   color;
    float3 axis_u;
    uint   tex_id;
    float3 axis_v;
    uint   flags;
    float4 uv_rect;
};

struct LineVertex {
    float3 pos;
    uint   color;
};

StructuredBuffer<AlphaVertex> alpha_verts : register(t0);
StructuredBuffer<LineVertex>  line_verts  : register(t1);
StructuredBuffer<AlphaQuad>   alpha_quads : register(t2);
Texture2D<float4> bindless_textures[]     : register(t0, space1);
SamplerState      alpha_sampler           : register(s0);

struct AlphaOut {
    float4 clip_pos  : SV_Position;
    float2 uv        : TEXCOORD0;
    float4 color     : TEXCOORD1;
    nointerpolation uint tex_id : TEXCOORD2;
    nointerpolation uint flags  : TEXCOORD3;
    float3 world_pos : TEXCOORD4;
};

struct AlphaPsOut {
    float4 hdr      : SV_Target0;
    float2 mv       : SV_Target1; // Write-masked off in PSO to preserve opaque MVs
    float  reactive : SV_Target2; // Reactive mask for DLSS/FSR/XeSS/TAAU
    float4 gbuf_nrm : SV_Target3; // Write-masked off in PSO
};

float alpha_h31(float3 p) {
    p = frac(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return frac((p.x + p.y) * p.z);
}

float alpha_noise3(float3 p) {
    float3 i = floor(p);
    float3 f = frac(p);
    f = f * f * (3.0 - 2.0 * f);
    float n00 = lerp(alpha_h31(i), alpha_h31(i + float3(1.0, 0.0, 0.0)), f.x);
    float n10 = lerp(alpha_h31(i + float3(0.0, 1.0, 0.0)), alpha_h31(i + float3(1.0, 1.0, 0.0)), f.x);
    float n01 = lerp(alpha_h31(i + float3(0.0, 0.0, 1.0)), alpha_h31(i + float3(1.0, 0.0, 1.0)), f.x);
    float n11 = lerp(alpha_h31(i + float3(0.0, 1.0, 1.0)), alpha_h31(i + float3(1.0, 1.0, 1.0)), f.x);
    return lerp(lerp(n00, n10, f.y), lerp(n01, n11, f.y), f.z);
}

float alpha_fbm3(float3 p) {
    float s = 0.56 * alpha_noise3(p);
    p = p * 2.05 + float3(7.3, -4.1, 5.7);
    s += 0.29 * alpha_noise3(p);
    p = p * 2.02 + float3(-5.1, 8.2, -3.4);
    s += 0.15 * alpha_noise3(p);
    return s;
}

AlphaOut vs_alpha(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    AlphaVertex v;
    if ((alpha_push.base_vert & 0x80000000u) != 0u) {
        static const float2 kCorners[6] = {
            float2(-1.0, -1.0), float2( 1.0, -1.0), float2( 1.0,  1.0),
            float2(-1.0, -1.0), float2( 1.0,  1.0), float2(-1.0,  1.0)
        };
        AlphaQuad q = alpha_quads[(alpha_push.base_vert & 0x7fffffffu) + iid];
        float2 c = kCorners[vid];
        v.pos    = q.center + c.x * q.axis_u + c.y * q.axis_v;
        v.uv     = lerp(q.uv_rect.xy, q.uv_rect.zw, c * 0.5 + 0.5);
        v.color  = q.color;
        v.tex_id = q.tex_id;
        v.flags  = q.flags;
    } else {
        v = alpha_verts[alpha_push.base_vert + vid];
    }
    AlphaOut o;
    float4 cp = mul_col(scene.view_proj, float4(v.pos, 1.0));
    if ((v.flags & 32u) != 0u) {
        cp.z = max(0.0, cp.z - 0.00012 * cp.w);
    }
    o.clip_pos  = cp;
    o.uv        = v.uv;
    o.color     = unpack_rgba8_unorm(v.color);
    o.tex_id    = v.tex_id;
    o.flags     = v.flags;
    o.world_pos = v.pos;
    return o;
}

float alpha_h21(float2 p) {
    return frac(sin(dot(p, float2(127.1, 311.7))) * 43758.5453);
}

float alpha_noise2(float2 p) {
    float2 i = floor(p);
    float2 f = frac(p);
    f = f * f * (3.0 - 2.0 * f);
    return lerp(
        lerp(alpha_h21(i), alpha_h21(i + float2(1.0, 0.0)), f.x),
        lerp(alpha_h21(i + float2(0.0, 1.0)), alpha_h21(i + float2(1.0, 1.0)), f.x),
        f.y
    );
}

float alpha_fbm2(float2 p) {
    float v = alpha_noise2(p) * 0.56;
    v += alpha_noise2(p * 2.13 + float2(3.7, -2.4)) * 0.28;
    v += alpha_noise2(p * 4.31 + float2(-5.2, 4.1)) * 0.16;
    return v;
}

AlphaPsOut fs_alpha(AlphaOut inp) {
    uint proc_mode = (inp.flags >> 8u) & 15u;
    uint sub_mode  = (inp.flags >> 12u) & 3u;

    float4 tex = float4(1.0, 1.0, 1.0, 1.0);
    if ((proc_mode == 0u || (proc_mode == 14u && sub_mode == 0u)) && inp.tex_id > 0u) {
        tex = bindless_textures[NonUniformResourceIndex(inp.tex_id)].Sample(alpha_sampler, inp.uv);
    }

    float3 rgb = tex.rgb * inp.color.rgb;
    float a = ((inp.flags & 32u) != 0u) ? inp.color.a : (tex.a * inp.color.a);
    float t = scene.time_sec;

    if (proc_mode == 0u) {
        if ((inp.flags & 128u) != 0u) {
            // D2: Multiply/MODULATE decal (`blob-modulate` uses `min(1, tex.rgb + col.rgb)` per render.js:423)
            float3 mod_c = ((inp.flags & 64u) != 0u) ? min(float3(1.0, 1.0, 1.0), tex.rgb + inp.color.rgb) : tex.rgb;
            float luma = dot(mod_c, float3(0.299, 0.587, 0.114));
            float dark = saturate(1.0 - luma) * tex.a * inp.color.a;
            if (dark < 0.01) discard;
            rgb = lerp(float3(0.022, 0.020, 0.018), mod_c * 0.42, 0.32);
            a = dark * ((inp.flags & 64u) != 0u ? 0.65 : 1.0);
        }
        if ((inp.flags & 16u) != 0u) {
            // P13: Fly-through 5-slice self-shadowing 3D volumetric parallax space nebula (parity with webgpu_nebula_fx.mjs)
            float3 vvec = inp.world_pos - scene.cam_pos.xyz;
            float cdist = max(length(vvec), 1.0);
            float3 vdir = vvec / cdist;
            float near_soft = smoothstep(28.0, 150.0, cdist);
            float src_peak = max(rgb.r, max(rgb.g, rgb.b));
            float src_mask = smoothstep(0.0, 0.22, src_peak);
            float3 drift = float3(t * 0.006, -t * 0.004, t * 0.003);
            float3 base_c = inp.world_pos * 0.00115 + drift;
            float3 step_v = vdir * 0.155;
            float3 ldir = normalize(scene.sun_dir_intensity.xyz);
            float3 acc_c = float3(0.0, 0.0, 0.0);
            float trans = 1.0;
            [unroll]
            for (int s = 0; s < 5; ++s) {
                float k = float(s) - 2.0;
                float3 q = base_c + step_v * k;
                float3 warp = float3(
                    alpha_noise3(q * 0.72 + float3(2.1, -1.7, 3.4)),
                    alpha_noise3(q * 0.72 + float3(-3.3, 4.1, 1.2)),
                    alpha_noise3(q * 0.72 + float3(1.5, 2.7, -4.3))
                ) - 0.5;
                float gas = alpha_fbm3(q + warp * 0.94);
                float ridge = saturate(1.0 - abs(gas * 2.0 - 1.0));
                float fil = ridge * ridge * ridge * sqrt(max(ridge, 0.0001));
                float sh_g = alpha_fbm3(q + warp * 0.6 + ldir * 0.24);
                float self_l = lerp(0.44, 1.26, saturate(1.0 - smoothstep(0.28, 0.84, sh_g) * 0.75));
                float dust = smoothstep(0.49, 0.79, alpha_fbm3(q * 1.48 + float3(13.1, -9.4, 6.2))) * (0.45 + 0.55 * step(0.0, -k));
                float sd = saturate((smoothstep(0.22, 0.84, gas) * 0.62 + fil * 0.60) * (1.0 - 0.70 * dust));
                float3 hot_c = lerp(rgb, float3(1.0, 0.94, 0.86) * src_peak, 0.44);
                float3 st = lerp(rgb * (0.56 + 0.74 * gas), hot_c * 1.42, fil * 0.60) * self_l;
                float dw = 1.0 - abs(k) * 0.18;
                acc_c += st * (sd * dw * 0.36 * trans);
                trans *= clamp(1.0 - dust * 0.38 - sd * 0.15, 0.15, 1.0);
            }
            float3 cell = floor(inp.world_pos * 0.0085);
            float3 fc = frac(inp.world_pos * 0.0085) - 0.5;
            float knot = step(0.968, alpha_h31(cell)) * exp(-dot(fc, fc) * 42.0);
            float3 nursery = lerp(rgb, float3(1.0, 0.96, 0.90) * src_peak, 0.72) * knot * src_mask * 1.25;
            rgb = max(float3(0.0, 0.0, 0.0), (acc_c * src_mask * 1.12 + rgb * (0.30 * trans) + nursery) * near_soft);
        }
        if ((inp.flags & 4u) != 0u && inp.tex_id > 0u) {
            float luma = max(tex.r, max(tex.g, tex.b));
            a = luma * inp.color.a;
        }
        if ((inp.flags & 8u) != 0u && inp.tex_id == 0u) {
            float d = abs(inp.uv.x * 2.0 - 1.0);
            float rail = smoothstep(0.96, 0.28, d);
            float core = exp(-d * d * 11.0) * 0.65;
            a *= (rail * 0.58 + core);
            rgb = lerp(rgb, float3(0.95, 0.94, 0.90), core * 0.48);
        }
        if ((inp.flags & 2u) != 0u) {
            rgb *= 2.2;
        }
    } else if (proc_mode == 1u) {
        // D3: Galactic Deep Space Regional 3D Volumetric Nebula (`deepSpaceNebula`)
        float2 q = inp.uv;
        float r2 = dot(q, q);
        if (r2 >= 1.0) discard;
        float ph = float(inp.tex_id & 1023u) * 0.00613592;
        float drift_spd = max(0.08, float((inp.tex_id >> 10u) & 255u) * 0.01);
        float drift = sin(t * 0.00523599) * 32.0 * drift_spd;
        float2 p = q * 2.15 + float2(cos(ph) * 1.4 + drift * 0.24, sin(ph) * 1.4 - drift * 0.18);
        float w1 = sin(p.x * 1.9 + sin(p.y * 2.3 + drift * 0.38 + ph)) * cos(p.y * 1.7 - cos(p.x * 2.1 - drift * 0.30));
        float w2 = sin(p.x * 3.7 - p.y * 2.9 + w1 * 1.45 + ph * 0.7 - drift * 0.26) * 0.5 + 0.5;
        float w3 = cos(p.x * 5.8 + p.y * 4.6 - w1 * 1.8 - drift * 0.36) * 0.5 + 0.5;
        float cloud = saturate(0.28 + 0.42 * (w1 * 0.5 + 0.5) + 0.34 * w2 * w3);
        float ridge = pow(saturate(w2 * (0.55 + 0.45 * w3)), 1.85);
        float env = pow(max(0.0, 1.0 - r2), 2.15);
        float dens = env * (cloud * 0.72 + ridge * 0.62) * inp.color.a;
        if (dens < 0.002) discard;
        rgb = lerp(inp.color.rgb, inp.color.rgb * 1.32 + float3(0.04, 0.16, 0.19), saturate(ridge * 0.75));
        a = dens;
    } else if (proc_mode == 2u) {
        // D3: Galactic Deep Space Territory Wash (0), Frontier Filament (1), Conquest Shockwave (2), Canon Region Ring (3)
        float2 q = inp.uv;
        float r = length(q);
        float ph = float(inp.tex_id & 1023u) * 0.001;
        if (sub_mode == 0u) {
            if (r >= 1.0) discard;
            float r2 = r * r;
            float ang = atan2(q.y, q.x + 1e-5);
            float wisp = 0.84 + 0.16 * sin(ang * 2.0 + ph * 6.28318 + r * 2.4 - t * 0.12);
            float silky = pow(max(0.0, 1.0 - r2), 2.35);
            a = silky * wisp * inp.color.a;
            rgb = inp.color.rgb;
        } else if (sub_mode == 1u) {
            float along = abs(q.x);
            if (along >= 1.0) discard;
            float bend = sin(q.x * 4.5 + ph * 6.28318 + t * 0.9) * 0.12;
            float across = abs(q.y - bend);
            float core = exp(-across * across * 32.0);
            float halo = exp(-across * across * 4.8) * 0.42;
            float ends = pow(max(0.0, 1.0 - along * along), 1.45);
            float crackle = 0.72 + 0.28 * sin(q.x * 16.0 - t * 3.4 + ph * 12.0);
            a = (core * 1.1 + halo) * ends * crackle * inp.color.a;
            rgb = lerp(inp.color.rgb, float3(1.0, 0.92, 0.84), saturate(core * 0.55));
        } else if (sub_mode == 2u) {
            if (r >= 1.0) discard;
            float age = saturate(ph);
            float front = lerp(0.14, 0.94, pow(max(age, 0.0001), 0.62));
            float ring1 = exp(-pow((r - front) / lerp(0.085, 0.036, age), 2.0));
            float ring2 = exp(-pow((r - front * 0.78) / 0.055, 2.0)) * 0.48;
            float fade = pow(max(0.0, 1.0 - age), 1.35) * (1.0 - smoothstep(0.86, 1.0, r));
            float ang2 = atan2(q.y, q.x + 1e-5);
            float harm = 0.82 + 0.18 * sin(ang2 * 6.0 - t * 2.4);
            a = (ring1 * 1.35 + ring2) * harm * fade * inp.color.a;
            rgb = lerp(inp.color.rgb, float3(0.98, 0.99, 1.0), saturate(ring1 * 0.62));
        } else {
            if (r >= 1.0) discard;
            float ang3 = atan2(q.y, q.x + 1e-5);
            float ring_rank = saturate(float((inp.tex_id >> 10u) & 255u) * 0.004);
            float wobble = 0.024 * sin(ang3 * 2.0 + ph * 6.28318) + 0.013 * cos(ang3 * 3.0 - ph * 4.1);
            float target_r = 0.91 + wobble * ring_rank;
            float d_ring = abs(r - target_r);
            float line_w = lerp(0.0056, 0.0022, ring_rank);
            float glow_w = lerp(0.015, 0.0072, ring_rank);
            float core_l = exp(-pow(d_ring / line_w, 2.0));
            float soft_g = exp(-pow(d_ring / glow_w, 2.0)) * 0.14;
            float dash_f = lerp(36.0, 74.0, ring_rank);
            float dash = lerp(0.55, 1.0, smoothstep(-0.22, 0.22, sin(ang3 * dash_f + ph * 11.0)));
            float west_dim = 1.0 - 0.58 * smoothstep(-0.35, -0.92, cos(ang3)) * ring_rank;
            a = (core_l * dash + soft_g) * west_dim * inp.color.a;
            rgb = lerp(inp.color.rgb, float3(1.0, 0.94, 0.78), saturate(core_l * 0.16));
        }
    } else if (proc_mode == 3u) {
        // D3: Galactic Parallax Bokeh Cosmic Dust (sub 0) & Planet Glow / Recorded Inactive World Mini-Orb (sub 1)
        float2 q = inp.uv;
        float r2 = dot(q, q);
        if (r2 >= 1.0) discard;
        if (sub_mode == 0u) {
            float core = exp(-r2 * 22.0) * 0.92;
            float bokeh = exp(-r2 * 5.2) * (1.0 - smoothstep(0.42, 1.0, r2)) * 0.14;
            a = (core + bokeh) * inp.color.a;
            rgb = lerp(inp.color.rgb, float3(1.0, 0.98, 0.95), saturate(core * 0.72));
        } else if (sub_mode == 2u) {
            // Elevated out-of-focus foreground parallax cosmic dust wisp (soft oblique diorama veil!)
            float ang_w = float(inp.tex_id & 1023u) * (6.2831853 / 1023.0);
            float cw = cos(ang_w), sw = sin(ang_w);
            float2 sq = float2(q.x * cw + q.y * sw, (-q.x * sw + q.y * cw) * 1.95);
            float d2 = dot(sq, sq);
            if (d2 >= 1.0) discard;
            float veil = pow(max(0.0, 1.0 - d2), 2.75) * (0.70 + 0.30 * alpha_fbm2(sq * 2.4 + float2(ang_w, t * 0.04)));
            a = veil * inp.color.a;
            rgb = inp.color.rgb * 1.15;
        } else if (sub_mode == 3u) {
            // Subtle Galactic Micro-Life: civilian trade freighters (kind=0), orbital shuttles (kind=1), shipyard weld sparks (kind=2)
            uint lkind = inp.tex_id & 3u;
            float core = exp(-r2 * 26.0);
            float halo = exp(-r2 * 6.5) * (1.0 - smoothstep(0.45, 1.0, r2)) * 0.28;
            float spark_cross = 0.0;
            if (lkind == 2u) {
                // Crisp 4-point optical arc-weld glint around active high-tier orbital shipyards
                spark_cross = 0.72 * (exp(-abs(q.y) * 16.0) * exp(-abs(q.x) * 3.0) + exp(-abs(q.x) * 16.0) * exp(-abs(q.y) * 3.0));
            }
            float m = saturate(core + halo + spark_cross);
            a = m * inp.color.a;
            rgb = lerp(inp.color.rgb * 1.45, float3(1.0, 0.98, 0.94) * 2.1, saturate(core * 0.78 + spark_cross * 0.45));
        } else {
            // Photorealistic non-additive recessed miniature 3D world (`deepSpaceRecordedWorlds`)
            // Proper sRGB->linear decoding so inactive planets are deeply shadowed, richly colored miniature
            // 3D globes with crisp galactic-core sunlit crescents & dark space nightsides — ZERO bright grey discs!
            float r = sqrt(max(r2, 1e-5));
            uint meta = inp.tex_id;
            float close_m = float(meta & 63u) * (1.0 / 63.0);
            uint style_id = (meta >> 6u) & 7u;
            float seed = float((meta >> 9u) & 63u) * (1.0 / 63.0);
            float sun_ang = float((meta >> 15u) & 31u) * (6.2831853 / 31.0);

            // Decode sRGB vertex tint to true linear HDR space!
            float3 base_lin = pow(max(inp.color.rgb, float3(0.01, 0.01, 0.01)), float3(2.2, 2.2, 2.2));

            // Compact recessed 3D sphere radius inside quad — clean anti-aliased silhouette with ZERO outline or rim halo!
            float orb_r = lerp(0.36, 0.60, close_m);
            float sr = r / orb_r;
            if (sr >= 1.0) discard;
            float in_orb = 1.0 - smoothstep(0.92, 1.00, sr);
            float2 sp = q / max(orb_r, 0.05);
            float nz = sqrt(max(0.0, 1.0 - min(dot(sp, sp), 1.0)));
            float3 N = normalize(float3(sp.x, sp.y, nz + 1e-4));
            // Dramatic side-raking galactic-core light (low Z = 0.20 => ~48% deep velvet shadow crescent!)
            float3 L_sun = normalize(float3(cos(sun_ang) * 0.94, sin(sun_ang) * 0.94, 0.20));
            float ndl_raw = dot(N, L_sun);
            float ndl = max(ndl_raw, 0.0);
            float term = smoothstep(-0.10, 0.26, ndl_raw);

            // Procedural spherical biome texture (continents, gas bands, volcanic cracks, polar ice, clouds)
            float lon = atan2(sp.x, nz + 1e-3) + seed * 6.28318 + t * 0.015;
            float lat = sp.y;
            float n1 = alpha_fbm2(float2(lon * 1.6 + seed * 9.0, lat * 3.0 - seed * 5.0));
            float n2 = alpha_noise2(float2(lon * 4.2 - seed * 3.0, lat * 6.5 + seed * 7.0));
            float n_surf = n1 * 0.68 + n2 * 0.32;
            float bands = 0.5 + 0.5 * sin(lat * 14.0 + sin(lon * 2.0 + seed * 7.0) * 0.45);
            float clouds = smoothstep(0.58, 0.86, alpha_fbm2(float2(lon * 2.2 - t * 0.02 + seed * 5.0, lat * 3.6)));

            float3 biome_c = base_lin;
            if (style_id == 3u) {
                // Banded gas giant
                biome_c *= lerp(0.52, 1.38, bands * 0.72 + n_surf * 0.28);
            } else if (style_id == 4u) {
                // Dark basalt volcanic world
                biome_c = lerp(biome_c * 0.28, biome_c * 1.15, smoothstep(0.42, 0.80, n_surf));
            } else if (style_id == 2u) {
                // Ice / frost world
                biome_c = lerp(biome_c * float3(0.55, 0.72, 0.95), biome_c * 1.25, smoothstep(0.30, 0.72, n_surf));
            } else {
                // Continents / ocean / desert / forest relief
                biome_c = lerp(biome_c * float3(0.40, 0.54, 0.82), biome_c * float3(1.24, 1.02, 0.84), smoothstep(0.36, 0.70, n_surf));
                biome_c = lerp(biome_c, float3(0.32, 0.36, 0.42), clouds * 0.28);
            }

            // Deep cosmic obsidian nightside + softly recessed matte sunlit crescent (NO rim glow, NO outer ring!)
            float3 dark_side = float3(0.0005, 0.0009, 0.0020);
            float3 lit_side = biome_c * (0.02 + 0.98 * pow(ndl, 0.88) * term) * 0.38;
            float sunset = exp(-pow((ndl_raw + 0.01) * 6.0, 2.0)) * 0.04;
            float3 lava_e = (style_id == 4u) ? (float3(0.85, 0.16, 0.02) * smoothstep(0.68, 0.88, n_surf) * (1.0 - term * 0.75) * 0.16) : float3(0.0, 0.0, 0.0);
            float3 globe_rgb = lerp(dark_side, lit_side, saturate(term * 0.96 + 0.04)) + base_lin * float3(1.0, 0.42, 0.14) * sunset + lava_e;

            float tot_a = in_orb * (0.64 + 0.26 * close_m) * inp.color.a;
            if (tot_a < 0.008) discard;
            rgb = globe_rgb;
            a = tot_a;
        }
    } else if (proc_mode == 4u) {
        // D2: Land 3D Weather Curtain (sub 0=rain, sub 1=snow/sand/ash/ember), Raindrop Splashes (sub 2), 3D Tornado/BDZ/Geyser (sub 3)
        float2 q = inp.uv;
        if (sub_mode == 0u) {
            float along = q.y * 0.5 + 0.5;
            float taper = lerp(0.55, 1.0, along);
            float across = abs(q.x) / max(taper, 0.1);
            float streak = exp(-across * across * 6.8) * smoothstep(0.0, 0.18, along) * smoothstep(1.0, 0.78, along);
            float head = exp(-across * across * 14.0) * exp(-pow((along - 0.86) * 7.5, 2.0)) * 0.65;
            a = saturate(streak + head) * inp.color.a;
            rgb = inp.color.rgb * (1.0 + head * 0.45);
        } else if (sub_mode == 1u) {
            uint wsub = (inp.tex_id >> 10u) & 7u;
            float seed = float(inp.tex_id & 1023u) * 0.001;
            float r2 = dot(q, q);
            if (r2 >= 1.0) discard;
            if (wsub == 0u) {
                float ang = seed * 6.283 + t * 2.2;
                float cs = cos(ang), sn = sin(ang);
                float2 rq = float2(q.x * cs - q.y * sn, q.x * sn + q.y * cs);
                float core = exp(-dot(rq, rq) * 4.2);
                float l0 = 1.0 - smoothstep(0.08, 0.42, length(rq - float2(-0.11, 0.08)));
                float l1 = 1.0 - smoothstep(0.08, 0.40, length(rq - float2(0.12, -0.06)));
                float l2 = 1.0 - smoothstep(0.06, 0.36, length(rq - float2(0.02, 0.14)));
                a = saturate(max(core, max(l0, max(l1, l2)) * 0.78)) * inp.color.a;
                rgb = inp.color.rgb;
            } else if (wsub == 1u) {
                float2 p = q * float2(2.3, 1.55) + float2(seed * 18.7, t * 0.38);
                float body = alpha_noise2(p) * 0.62 + alpha_noise2(p * 2.3 + float2(4.7, -3.1)) * 0.38;
                float radial = max(0.0, 1.0 - r2);
                a = smoothstep(0.26, 0.80, body) * radial * radial * inp.color.a;
                rgb = inp.color.rgb;
            } else if (wsub == 2u) {
                a = exp(-q.x * q.x * 5.2) * max(0.0, 1.0 - q.y * q.y) * inp.color.a;
                rgb = inp.color.rgb;
            } else if (wsub == 3u) {
                a = exp(-r2 * 5.5) * (0.75 + 0.25 * sin(t * 9.0 + seed * 18.0)) * inp.color.a;
                rgb = inp.color.rgb * 1.65;
            } else {
                float2 p = q * 2.2 + float2(seed * 11.7, t * 0.35);
                float n = alpha_noise2(p) * 0.65 + alpha_noise2(p * 2.4) * 0.35;
                a = smoothstep(0.25, 0.82, n) * max(0.0, 1.0 - r2) * 0.85 * inp.color.a;
                rgb = inp.color.rgb;
            }
        } else if (sub_mode == 2u) {
            float r = length(q);
            if (r >= 1.0) discard;
            float ph = float(inp.tex_id & 511u) * (1.0 / 511.0);
            float on_w = ((inp.tex_id & 512u) != 0u) ? 1.0 : 0.0;
            float ring_r = 0.24 + 0.64 * ph;
            float ring_w = lerp(0.065, 0.032, ph);
            float ring = exp(-pow((r - ring_r) / ring_w, 2.0)) * (1.0 - ph) * (1.0 - ph);
            float ring2 = on_w * exp(-pow((r - ring_r * 0.54) / (ring_w * 1.15), 2.0)) * (1.0 - ph) * 0.58;
            float ang = atan2(q.y, q.x + 1e-5);
            float sparks = pow(max(0.0, cos(ang * 4.0 + ph * 9.0)), 14.0) * exp(-pow((r - (0.16 + 0.34 * ph)) / 0.08, 2.0)) * smoothstep(0.65, 0.04, ph) * 0.78;
            a = clamp((ring * 0.68 + ring2 + sparks) * inp.color.a * (0.48 + 0.38 * on_w), 0.0, 0.64);
            rgb = lerp(inp.color.rgb, float3(0.95, 0.98, 1.0), saturate(sparks + on_w * 0.4));
        } else {
            // 3D Supercell Tornado Funnel, Debris Chunk, BDZ Orbital Beam & Thermal Geyser
            float r2 = dot(q, q);
            if (r2 >= 1.0) discard;
            uint tkind = (inp.tex_id >> 8u) & 7u;
            float hnorm = float(inp.tex_id & 255u) * (1.0 / 255.0);
            if (tkind == 1u) {
                float cs = cos(t * 4.0 + hnorm * 12.0), sn = sin(t * 4.0 + hnorm * 12.0);
                float2 rq = float2(q.x * cs - q.y * sn, q.x * sn + q.y * cs);
                float poly = max(abs(rq.x) * 1.15 + abs(rq.y) * 0.85, abs(rq.y) * 1.35);
                a = (1.0 - smoothstep(0.55, 0.88, poly)) * inp.color.a;
                rgb = inp.color.rgb * lerp(0.45, 0.92, smoothstep(0.32, 0.72, poly));
            } else if (tkind == 2u) {
                float beam_c = exp(-q.x * q.x * 34.0);
                float beam_h = exp(-q.x * q.x * 6.5) * (0.65 + 0.35 * sin(q.y * 14.0 - t * 9.0));
                float vfade = smoothstep(-1.0, -0.78, q.y) * (1.0 - smoothstep(0.84, 1.0, q.y));
                a = saturate((beam_c * 1.35 + beam_h * 0.72) * vfade * inp.color.a);
                rgb = lerp(inp.color.rgb, float3(1.4, 0.96, 0.72), saturate(beam_c * 0.85));
            } else if (tkind == 5u) {
                float col_w = 14.0 + (1.0 - (q.y * 0.5 + 0.5)) * 22.0;
                float gx = q.x - sin(q.y * 8.5 - t * 6.4) * 0.08;
                float magma = exp(-gx * gx * col_w) * smoothstep(-1.0, -0.58, q.y) * (1.0 - smoothstep(0.15, 0.92, q.y));
                float n = alpha_fbm2(float2(gx * 3.8 + t * 0.5, q.y * 3.2 - t * 2.4));
                float steam = exp(-gx * gx * 4.2) * smoothstep(-0.35, 0.45, q.y) * (1.0 - smoothstep(0.65, 1.0, q.y)) * (0.45 + 0.72 * n);
                a = saturate((magma * 1.35 + steam * 0.85) * (1.0 - smoothstep(0.62, 0.98, abs(q.x))) * inp.color.a);
                rgb = lerp(float3(0.84, 0.78, 0.72), inp.color.rgb * 1.5, saturate(magma * 0.92));
            } else {
                float2 uv_t = float2(q.x * 2.4 + t * 2.2, q.y * 1.9 + hnorm * 4.2);
                float n1 = alpha_fbm2(uv_t);
                float n2 = alpha_fbm2(uv_t * 2.05 + float2(n1 * 1.3, -n1 * 0.8));
                float hel = 0.5 + 0.5 * sin(q.x * 5.5 + q.y * 4.8 + t * 3.4 + n1 * 2.6);
                float body = smoothstep(0.14, 0.76, n1 * 0.42 + n2 * 0.36 + hel * 0.22);
                float radial = pow(max(0.0, 1.0 - r2), 1.08);
                float core_c = smoothstep(0.05, 0.86, 1.0 - abs(q.x));
                float rim_l = smoothstep(0.12, 0.92, q.x) * (0.45 + 0.55 * n2);
                rgb = lerp(inp.color.rgb * lerp(1.05, 0.42, core_c), inp.color.rgb * 1.45 + float3(0.14, 0.14, 0.16), saturate(rim_l * 0.78 + hel * 0.16));
                a = clamp((0.52 + 0.48 * body) * radial * inp.color.a, 0.0, 0.94);
            }
        }
    } else if (proc_mode == 5u) {
        // D1/D2: Space Cronau Shock-Ring (sub 0), Flak Puff (sub 1), Land War Smoke / Valley Mist / Dust Ejecta (sub 2), Hull Armor Scorch (sub 3)
        float2 q = inp.uv;
        float r = length(q);
        if (r >= 1.0) discard;
        float prog = float(inp.tex_id & 1023u) * 0.001;
        float ph = float((inp.tex_id >> 10u) & 63u) * 0.1;
        if (sub_mode == 0u) {
            float ang = atan2(q.y, q.x + 1e-5);
            float ripple = 0.010 * sin(ang * 10.0 + ph * 4.5 + t * 3.0) + 0.007 * cos(ang * 17.0 - ph * 3.5);
            float ring_r = lerp(0.24, 0.93, prog);
            float d = abs(r - (ring_r + ripple));
            float ring = exp(-d * d * 540.0);
            float chrom_o = exp(-pow(r - (ring_r + 0.022 + ripple), 2.0) * 320.0) * 0.42;
            float inner_g = exp(-pow(r - (ring_r - 0.075), 2.0) * 140.0) * 0.34;
            float rays = pow(0.5 + 0.5 * cos(ang * 24.0 + ph * 3.5), 6.0) * exp(-d * d * 95.0) * 0.38;
            float fade = inp.color.a * (1.0 - smoothstep(0.32, 1.0, prog)) * (1.0 - smoothstep(0.88, 1.0, r));
            rgb = lerp(inp.color.rgb, float3(0.86, 0.96, 1.0), saturate(ring * 0.48)) * (ring * 1.15 + inner_g + rays) + float3(0.42, 0.72, 1.25) * chrom_o;
            a = fade;
        } else if (sub_mode == 1u) {
            float ang = atan2(q.y, q.x + 1e-5);
            float n1 = sin(ang * 3.0 + ph * 2.1) * 0.16 + cos(ang * 5.0 - ph * 1.4) * 0.11 + sin(ang * 9.0 + ph * 3.7) * 0.06;
            float rn = r / max(0.38, 0.80 + n1);
            float billow = 0.72 + 0.28 * sin(r * 10.0 - ang * 3.0 + ph * 4.0);
            float smoke_m = (1.0 - smoothstep(0.18, 1.0, rn)) * billow * (1.0 - prog * 0.88) * 0.86;
            float flash_l = max(0.0, 1.0 - prog * 2.2);
            float hot_c = exp(-rn * rn * 10.5) * flash_l * flash_l * 1.55;
            float ember = exp(-rn * rn * 3.6) * flash_l * (0.55 + 0.45 * sin(ang * 4.0 + ph * 5.0));
            float3 smoke_c = float3(0.09, 0.10, 0.12) + inp.color.rgb * (0.50 * ember);
            float3 hot_col = lerp(inp.color.rgb, float3(1.0, 0.94, 0.78), 0.65) * hot_c;
            a = clamp(smoke_m * inp.color.a, 0.0, 0.88);
            rgb = smoke_c + hot_col / max(a, 0.25);
        } else if (sub_mode == 2u) {
            // Land War Smoke / Ground Atmosphere Valley Mist / Spindrift / Dirt Ejecta
            float2 uv_a = q * 0.72 + float2(ph * 3.1 + t * 0.10, ph * 5.3 - t * 0.06);
            float2 uv_b = q * 1.55 + float2(-ph * 4.2 - t * 0.15, ph * 2.7 - t * 0.11);
            float cloud = alpha_fbm2(uv_a) * 0.64 + alpha_noise2(uv_b) * 0.36;
            float ground_soft = smoothstep(-0.96, -0.35, q.y) * smoothstep(0.96, 0.30, q.y);
            float radial = (1.0 - smoothstep(0.16, 0.98, r + (cloud - 0.5) * 0.44)) * ground_soft;
            float dens = smoothstep(0.18, 0.74, cloud * 0.72 + radial * 0.56) * radial;
            float sun_rim = saturate(0.42 + 0.58 * (q.y * 0.55 + (cloud - 0.45) * 0.85));
            rgb = inp.color.rgb * (0.56 + 0.62 * sun_rim);
            if ((inp.tex_id & 1024u) != 0u) {
                float base_m = (1.0 - smoothstep(-0.78, 0.32, q.y)) * (0.45 + 0.55 * cloud);
                float flick = 0.76 + 0.24 * sin(t * 11.0 + ph * 19.0);
                rgb += float3(1.35, 0.42, 0.08) * (base_m * flick * 0.85);
            }
            a = clamp(dens * inp.color.a, 0.0, 0.78);
        } else {
            // Hull Armor Scorch Scar (`hull-scorch.js`: radial soot blast mark + cooling molten pit rim)
            float ang = atan2(q.y, q.x + 1e-5);
            float streak = 0.055 * sin(ang * 5.0 + ph * 6.283) + 0.04 * cos(ang * 9.0 - ph * 9.42) + 0.03 * sin(ang * 3.0 + ph * 3.14);
            float d = r * (1.0 + streak * smoothstep(0.18, 0.90, r));
            float grain = alpha_h21(q * 17.3 + float2(ph * 9.1, ph * 4.7));
            float soot = pow(max(0.0, 1.0 - d * d), 2.15) * (0.82 + 0.18 * grain);
            float core = 1.0 - smoothstep(0.06, 0.34, d);
            float pit = smoothstep(0.16, 0.30, d) * (1.0 - smoothstep(0.30, 0.46, d)) * (0.55 + 0.45 * grain);
            float3 char_c = lerp(float3(0.12, 0.11, 0.10), float3(0.024, 0.022, 0.021), saturate(core * 0.9 + soot * 0.4));
            float ember = (core * 0.65 + pit * 0.42) * prog * prog;
            rgb = char_c + float3(1.65, 0.42, 0.06) * ember;
            a = clamp((soot * 0.86 + core * 0.42) * inp.color.a, 0.0, 0.95);
        }
    } else if (proc_mode == 6u) {
        // D1: Hero Combat Spectacle (sub 0) & Space Ion Storms / Maw / Supernova / Meteoroids (sub 1,2,3)
        float2 q = inp.uv;
        float r2 = dot(q, q);
        if (r2 >= 1.0) discard;
        float r = sqrt(max(r2, 1e-5));
        if (sub_mode == 0u) {
            uint hmode = (inp.tex_id >> 10u) & 7u;
            float prog = float(inp.tex_id & 1023u) * 0.001;
            if (hmode == 0u) {
                float cs = cos(t * 2.5), sn = sin(t * 2.5);
                float2 rq = float2(q.x * cs - q.y * sn, q.x * sn + q.y * cs);
                float core = exp(-r2 * 14.0);
                float cH = exp(-abs(rq.y) * 16.0) * exp(-abs(rq.x) * 2.4);
                float cV = exp(-abs(rq.x) * 18.0) * exp(-abs(rq.y) * 3.0);
                float diag = (exp(-abs(rq.x - rq.y) * 16.0) + exp(-abs(rq.x + rq.y) * 16.0)) * exp(-r * 3.8) * 0.45;
                float halo = exp(-r2 * 3.2) * (1.0 - smoothstep(0.65, 1.0, r));
                float star = core * 1.45 + (cH + cV) * 0.78 + diag;
                rgb = lerp(inp.color.rgb, float3(1.0, 0.96, 0.86), saturate(core * 0.78 + (cH + cV) * 0.42)) * (star + halo * 0.42);
                a = inp.color.a * (1.0 - prog * prog);
            } else if (hmode == 1u) {
                float ang = atan2(q.y, q.x + 1e-5);
                float rip = 0.024 * sin(ang * 9.0 + t * 6.0) + 0.014 * cos(ang * 15.0 - t * 8.0);
                float rp = lerp(0.28, 0.88, prog);
                float mr = exp(-pow(r - (rp + rip), 2.0) * 220.0);
                float tr = exp(-pow(r - (rp - 0.13 + rip * 0.5), 2.0) * 70.0) * 0.34;
                float dome = pow(saturate(r / max(rp, 0.2)), 3.4) * smoothstep(rp + 0.04, rp - 0.04, r) * 0.16;
                float ef = 1.0 - smoothstep(0.86, 1.0, r);
                rgb = lerp(inp.color.rgb, float3(0.90, 0.97, 1.0), saturate(mr * 0.36)) * ((mr * 0.88 + tr + dome) * ef);
                a = inp.color.a * (1.0 - smoothstep(0.45, 1.0, prog));
            } else if (hmode == 2u) {
                float ang = atan2(q.y, q.x + 1e-5);
                float w1 = frac(r * 2.6 + t * 1.45);
                float imp = exp(-pow(w1 - 0.5, 2.0) * 38.0) * (0.40 + 0.45 * sin(ang * 5.0 - t * 9.0) * 0.5 + 0.20);
                float rim = exp(-pow(r - 0.78, 2.0) * 95.0) * (0.72 + 0.28 * sin(ang * 8.0 + t * 14.0));
                float cd = smoothstep(0.14, 0.64, r) * (1.0 - smoothstep(0.78, 1.0, r));
                rgb = lerp(inp.color.rgb, float3(1.0, 0.78, 0.72), saturate(rim * 0.30)) * ((rim * 0.85 + imp * cd * 0.45) * (1.0 - smoothstep(0.86, 1.0, r)));
                a = inp.color.a;
            } else if (hmode == 3u) {
                float ang = atan2(q.y, q.x + 1e-5) - t * 26.0;
                float blade = pow(abs(cos(ang)), 14.0) * smoothstep(0.06, 0.20, r) * (1.0 - smoothstep(0.86, 1.0, r));
                float arc = pow(0.5 + 0.5 * cos(ang * 2.0 - 0.6), 2.4) * smoothstep(0.26, 0.64, r) * (1.0 - smoothstep(0.84, 1.0, r));
                float orim = exp(-pow(r - 0.78, 2.0) * 44.0) * 0.62;
                float hub = exp(-r2 * 34.0) * 0.82;
                float wc = saturate(blade * 0.95 + hub * 0.65);
                rgb = inp.color.rgb * (arc * 0.75 + orim + blade * 0.80) + float3(1.0, 0.97, 0.94) * (wc * 0.95);
                a = inp.color.a;
            } else {
                float u = saturate(q.x * 0.5 + 0.5);
                float taper = lerp(0.24, 0.72, pow(max(u, 0.0001), 0.75)) * (1.0 - smoothstep(0.68, 1.0, u) * 0.62);
                float lat = abs(q.y) / max(taper, 0.08);
                if (lat > 1.25) discard;
                float fl = 0.88 + 0.12 * sin(t * 48.0 + u * 16.0);
                float core = exp(-lat * lat * 7.5) * exp(-u * 2.15) * fl;
                float sheath = exp(-lat * lat * 2.4) * smoothstep(0.0, 0.08, u) * (1.0 - smoothstep(0.45, 1.0, u));
                float diam = exp(-pow(frac(u * 4.2 - t * 6.0) - 0.5, 2.0) * 26.0) * exp(-lat * lat * 14.0) * (1.0 - u) * 0.85;
                rgb = float3(1.0, 0.96, 0.86) * (core * 1.55 + diam * 1.25) + inp.color.rgb * (sheath * 1.15 + core * 0.65);
                a = inp.color.a;
            }
        } else if (sub_mode == 1u) {
            // Space Ion Storm clouds, sparks, Supernova shockwave rings, Purrgil ribbons, Mynock swarms & Gravity Well rings
            uint skind = (inp.tex_id >> 8u) & 15u;
            float flash = float(inp.tex_id & 255u) * 0.01;
            if (skind == 1u) {
                float streak = exp(-q.y * q.y * 20.0) * max(0.0, 1.0 - q.x * q.x);
                float core = exp(-r2 * 18.0);
                float e = (core * 1.25 + streak * 0.72) * (0.76 + 0.24 * sin(t * 5.0)) * inp.color.a;
                rgb = lerp(inp.color.rgb * 1.35, float3(1.0, 0.99, 0.96), saturate(core * 0.85));
                a = e;
            } else if (skind == 4u) {
                float ang = atan2(q.y, q.x + 1e-5);
                float n = alpha_fbm2(float2(cos(ang) * 4.2 + t * 0.6, sin(ang) * 4.2 - t * 0.4));
                float front = exp(-pow((r - 0.84 + (n - 0.5) * 0.055) / 0.022, 2.0));
                float wake = smoothstep(0.56, 0.83, r) * (1.0 - smoothstep(0.84, 0.96, r)) * (0.25 + 0.75 * n) * 0.55;
                float is_core = (flash > 1.5) ? 1.0 : 0.0;
                float core_g = exp(-r2 * 42.0) * 1.65 + exp(-r2 * 7.5) * 0.55;
                float sp_a = exp(-abs(q.y) * 34.0) * exp(-abs(q.x) * 3.2);
                float sp_b = exp(-abs(q.x) * 34.0) * exp(-abs(q.y) * 3.2);
                float3 ring_rgb = lerp(inp.color.rgb * 1.25, float3(0.95, 0.99, 1.0), saturate(front * 0.85));
                float3 core_rgb = lerp(float3(0.28, 0.78, 1.0), float3(1.0, 0.99, 1.0), saturate(core_g));
                rgb = lerp(ring_rgb, core_rgb, is_core);
                a = saturate(lerp(front * 1.55 + wake, core_g + (sp_a + sp_b) * 0.85, is_core) * inp.color.a);
            } else if (skind == 5u) {
                // Lothal / Seatos Purrgil Hyperspace Migration Wake & Space-Whale Silhouettes
                float is_whale = (flash > 1.5) ? 1.0 : 0.0;
                float wave = sin(q.x * 4.2 + t * 1.3) * 0.16 + sin(q.x * 8.5 - t * 0.9) * 0.06;
                float rd = abs(q.y - wave);
                float r_core = exp(-rd * rd * 82.0) * smoothstep(1.0, 0.12, abs(q.x));
                float r_glow = exp(-rd * rd * 14.0) * (0.55 + 0.45 * alpha_noise2(float2(q.x * 6.0 - t * 2.2, q.y * 8.0))) * smoothstep(1.0, 0.08, abs(q.x));
                float rib_e = saturate((r_core * 1.35 + r_glow * 0.82) * inp.color.a);
                float3 rib_c = lerp(float3(0.24, 0.48, 1.35), lerp(float3(0.32, 1.25, 1.55), float3(1.45, 1.22, 0.56), smoothstep(-0.2, 0.7, q.x)), saturate(r_core + 0.35));
                float bx = (q.x - 0.18) * 1.65;
                float by = (q.y - sin(q.x * 3.4 - t * 2.4) * 0.06) * 3.4;
                float torso = exp(-(bx * bx * 3.4 + by * by * 4.2)) * smoothstep(-0.72, 0.52, q.x);
                float fin_a = exp(-((q.x - 0.08) * (q.x - 0.08) * 26.0 + (abs(q.y) - 0.24) * (abs(q.y) - 0.24) * 44.0)) * 0.85;
                float tent1 = exp(-pow(q.y - 0.12 * sin(q.x * 7.5 - t * 3.4) - 0.06, 2.0) * 180.0);
                float tent2 = exp(-pow(q.y - 0.12 * sin(q.x * 7.5 - t * 3.4 + 2.1) + 0.06, 2.0) * 180.0);
                float tents = (tent1 + tent2) * smoothstep(-0.96, -0.05, q.x) * (1.0 - smoothstep(-0.05, 0.14, q.x)) * 0.82;
                float whale_e = saturate((saturate(torso * 1.25 + fin_a + tents) * 1.15 + exp(-r2 * 3.6) * 0.42) * inp.color.a);
                float3 whale_c = lerp(float3(0.36, 0.72, 1.45), float3(1.15, 0.98, 0.62), saturate(torso * 0.7 + tents * 0.85));
                rgb = lerp(rib_c, whale_c, is_whale);
                a = lerp(rib_e, whale_e, is_whale);
            } else if (skind == 6u) {
                // Banking Swept-Wing Space-Mynock Swarm silhouettes with violet-magenta energy rim
                float tilt = sin(t * 0.85) * 0.42;
                float ct = cos(tilt), st = sin(tilt);
                float2 mq = float2(q.x * ct - q.y * st, q.x * st + q.y * ct);
                float flap = sin(t * 7.8) * 0.36;
                float ax = abs(mq.x);
                float wc = mq.y - (ax * 0.58 - ax * ax * 0.78) * (0.78 + flap);
                float wings = exp(-wc * wc * 95.0) * smoothstep(0.96, 0.10, ax);
                float body = exp(-(mq.x * mq.x * 78.0 + (mq.y - 0.04) * (mq.y - 0.04) * 28.0));
                float tail = exp(-pow(mq.x - sin(mq.y * 9.0 + t * 4.0) * 0.05, 2.0) * 180.0) * smoothstep(-0.82, -0.04, mq.y) * (1.0 - smoothstep(-0.04, 0.06, mq.y));
                float shape = saturate(wings * 0.95 + body + tail * 0.75);
                float tip_g = smoothstep(0.55, 0.92, ax) * wings;
                rgb = lerp(float3(0.46, 0.14, 0.82), float3(1.18, 0.42, 0.95), saturate(tip_g + body * 0.45)) + float3(0.95, 0.48, 0.18) * (tip_g * 0.45);
                a = saturate(shape * 0.95 * inp.color.a);
            } else if (skind == 8u) {
                float ang = atan2(q.y, q.x + 1e-5);
                float wave = 0.5 + 0.5 * sin(r * 26.0 - t * 2.8);
                float rings = pow(wave, 6.0) * smoothstep(0.08, 0.24, r) * (1.0 - smoothstep(0.76, 1.0, r));
                float outer_r = exp(-pow((r - 0.86) / 0.025, 2.0)) * 1.35;
                rgb = lerp(float3(0.24, 0.28, 1.25), float3(0.88, 0.95, 1.65), saturate(rings + outer_r));
                a = saturate((rings * 1.15 + outer_r + exp(-r2 * 18.0) * 0.85) * inp.color.a);
            } else {
                float ang = 1.15 * (1.0 - r) * (1.0 - r) + t * 0.16;
                float cs = cos(ang), sn = sin(ang);
                float2 rq = float2(q.x * cs - q.y * sn, q.x * sn + q.y * cs);
                float2 uv_s = rq * float2(2.3, 1.9) + float2(t * 0.22, -t * 0.14);
                float n1 = alpha_fbm2(uv_s);
                float n2 = alpha_fbm2(uv_s * 2.05 + float2(n1 * 1.5, -n1 * 1.2));
                float wispy = smoothstep(0.36, 0.86, n1 * 0.48 + n2 * 0.52);
                float radial = pow(max(0.0, 1.0 - r2), 1.55);
                float ridge = smoothstep(0.54, 0.88, n2) * smoothstep(0.08, 0.86, r) * (1.0 - smoothstep(0.72, 1.0, r));
                float e = (wispy * wispy * 0.72 + ridge * 0.92) * radial * inp.color.a;
                rgb = inp.color.rgb * (1.0 + ridge * 0.75 + flash * 0.85) + float3(0.45, 0.78, 1.0) * (ridge * 0.35 + flash * 0.45);
                a = clamp(e, 0.0, 0.92);
            }
        } else if (sub_mode == 2u) {
            // The Maw Black Hole Singularity (Event Horizon + Einstein Photon Ring + Doppler Accretion Disk!)
            float horizon = smoothstep(0.168, 0.180, r);
            float photon = exp(-pow((r - 0.181) / 0.009, 2.0)) * 2.35;
            float inner_l = exp(-pow((r - 0.198) / 0.022, 2.0)) * 0.72 * horizon;
            float2 dq = float2(q.x * 0.970 + q.y * 0.242, -q.x * 0.242 + q.y * 0.970);
            float disk_r = length(float2(dq.x, dq.y * 6.4));
            float swirl = alpha_fbm2(float2(dq.x * 7.2 + t * 1.4, dq.y * 22.0 - t * 0.8));
            float lanes = 0.50 + 0.50 * sin(disk_r * 44.0 - t * 2.8 + swirl * 4.2);
            float dopp = clamp(1.42 - dq.x * 0.72, 0.52, 1.92);
            float disk = smoothstep(0.17, 0.25, disk_r) * (1.0 - smoothstep(0.56, 0.99, disk_r)) * exp(-dq.y * dq.y * 88.0) * (0.45 + 0.85 * swirl) * lanes * dopp;
            float arch = exp(-pow(abs(r - 0.212 - abs(dq.y) * 0.12) / 0.026, 2.0)) * smoothstep(0.10, 0.45, abs(dq.y) / max(r, 0.05)) * (0.45 + 0.65 * swirl) * dopp * 0.86;
            float e = saturate((photon + inner_l + disk * 1.48 + arch) * horizon * inp.color.a);
            float hot = saturate(photon * 0.82 + disk * 0.58 * dopp);
            float3 cold_c = lerp(float3(0.86, 0.20, 0.03), float3(1.22, 0.56, 0.12), saturate(dopp * 0.55));
            rgb = lerp(cold_c, lerp(float3(1.34, 0.88, 0.36), float3(1.0, 0.98, 0.92), hot), saturate(disk * 0.9 + photon + arch * 0.6));
            a = e;
        } else {
            // Blazing Meteoroid Fireball & Great Hyperspace Disaster Rift
            float2 rq = float2(q.x * 0.9135 + q.y * 0.4067, -q.x * 0.4067 + q.y * 0.9135);
            if ((inp.tex_id & 1u) != 0u) {
                float slit = exp(-rq.y * rq.y * 115.0) * smoothstep(0.98, 0.14, abs(rq.x));
                float halo = exp(-rq.y * rq.y * 18.0) * (0.55 + 0.45 * alpha_noise2(float2(rq.x * 8.0 + t * 3.2, rq.y * 14.0))) * smoothstep(0.98, 0.08, abs(rq.x));
                rgb = lerp(float3(0.18, 0.52, 1.55), float3(0.95, 0.98, 1.35), saturate(slit * 0.95));
                a = saturate((slit * 1.55 + halo * 0.92) * inp.color.a);
            } else {
                float2 hp = float2((rq.x - 0.56) * 2.1, rq.y * 5.2);
                float hr2 = dot(hp, hp);
                float bow = exp(-hr2 * 14.0) * 1.65;
                float fb = exp(-hr2 * 3.8) * (0.72 + 0.38 * alpha_noise2(hp * 4.5 + float2(t * 1.4, -t)));
                float tail = smoothstep(-0.96, 0.56, rq.x) * (1.0 - smoothstep(0.56, 0.72, rq.x)) * exp(-rq.y * rq.y * (28.0 + (0.60 - rq.x) * 44.0));
                rgb = lerp(float3(1.10, 0.24, 0.03), lerp(float3(1.42, 0.84, 0.28), float3(1.0, 0.98, 0.90), saturate(bow * 0.85)), saturate(fb + bow));
                a = saturate((bow + fb * 0.95 + tail * 1.05) * inp.color.a);
            }
        }
    } else if (proc_mode == 7u) {
        // D1: True 3D Mesh-Conforming Conformal Energy Shield (`conformal-shields.js`)
        // Hugs the actual 3D warship shield cocoon geometry with Fresnel, flowing 3D plasma wisps & concentric liquid ripples!
        float3 dpx = ddx(inp.world_pos);
        float3 dpy = ddy(inp.world_pos);
        float3 cr = cross(dpx, dpy);
        float cr2 = dot(cr, cr);
        float3 N = (cr2 > 1e-10) ? (cr * rsqrt(cr2)) : float3(0.0, 1.0, 0.0);
        float3 V = normalize(scene.cam_pos.xyz - inp.world_pos);
        float ndv = abs(dot(N, V));
        float fresnel = pow(saturate(1.0 - ndv), 2.35);
        float rim_edge = pow(saturate(1.0 - ndv), 4.6);

        float w_scale = max(0.014, float(inp.tex_id) * 0.0005);
        float3 wp = inp.world_pos * w_scale;
        float wispA = alpha_fbm3(wp + float3(t * 0.28, -t * 0.22, t * 0.18));
        float wispB = alpha_fbm3(wp * 1.9 + float3(-t * 0.36, t * 0.31, -t * 0.24) + float3(wispA * 1.2, wispA * 1.2, wispA * 1.2));
        float plasma = saturate(wispA * 0.55 + wispB * 0.65);
        float filament = smoothstep(0.30, 0.84, plasma);

        float energy = 0.0;
        float crest_mix = 0.0;
        float core_mix = 0.0;
        // Phase 24: Detect strained low-integrity shield tint (violet/amber shift) for harmonic instability crackle
        float strain_sig = saturate((inp.color.r - inp.color.g * 0.62) * 1.65);
        // Project impact-crest micro-hex cell wave strictly along expanding shockwave front (zero idle dome grid!)
        float3 an_s = abs(N);
        float2 hex_p = ((an_s.y > 0.65) ? inp.world_pos.xz : ((an_s.x > an_s.z) ? inp.world_pos.zy : inp.world_pos.xy)) * (w_scale * 4.8);
        float2 hr = float2(1.0, 1.7320508);
        float2 hh = hr * 0.5;
        float2 ha = (hex_p - hr * floor(hex_p / hr)) - hh;
        float2 hb = ((hex_p - hh) - hr * floor((hex_p - hh) / hr)) - hh;
        float2 hgv = (dot(ha, ha) < dot(hb, hb)) ? ha : hb;
        float h_edge = smoothstep(0.39, 0.485, max(abs(hgv.x), dot(abs(hgv), normalize(hr))));
        if (inp.uv.x < -0.1) {
            // Full-bubble wispy sputtering collapse dissipation across entire 3D hull cocoon
            float collapse = saturate(inp.uv.y);
            float sputter = 0.35 + 0.65 * smoothstep(-0.3, 0.35, sin(t * 48.0 + wispA * 9.0));
            float c_fade = (1.0 - smoothstep(0.10, 1.0, collapse)) * sputter;
            float c_streak = smoothstep(0.48, 0.88, wispB) * (0.45 + 0.65 * fresnel);
            energy = (0.28 * fresnel + 0.46 * filament * (0.28 + 0.72 * fresnel) + 0.72 * c_streak + h_edge * c_streak * 0.55) * c_fade;
            crest_mix = saturate(c_streak * 0.55 + rim_edge * 0.45 + h_edge * 0.35);
        } else {
            // Strictly localized concentric fluid-plasma ripples + crest-riding energy cell harmonics on the struck 3D cocoon
            float nd = inp.uv.x + (wispB - 0.5) * 0.095;
            if (nd > 1.28) discard;
            float age = saturate(inp.uv.y);
            float patch_m = pow(1.0 - smoothstep(0.06, 0.94, nd), 1.65);
            float life_f = 1.0 - smoothstep(0.28, 1.0, age);
            float front = lerp(0.08, 0.88, pow(max(age, 0.0001), 0.60));
            float behind = smoothstep(front + 0.10, front - 0.03, nd) * smoothstep(max(-0.16, front - 0.56), front - 0.03, nd);
            float conc = pow(0.5 + 0.5 * cos((nd - front) * 21.0), 2.35) * behind;
            float lead = exp(-pow((nd - front) / lerp(0.085, 0.048, age), 2.0));
            float core = exp(-nd * nd * 24.0) * exp(-4.8 * age);
            float ridge = 1.0 - abs(wispB * 2.0 - 1.0);
            float arcs = pow(saturate(ridge), 7.5) * exp(-pow((nd - front * 0.92) * 7.5, 2.0)) * (1.25 + strain_sig * 0.75);
            float hex_crest = h_edge * (lead * 0.78 + conc * 0.35 + core * 0.55) * patch_m * life_f;
            float strain_flick = 1.0 - strain_sig * 0.28 * step(0.58, frac(sin(t * 27.0 + wispA * 14.0) * 43758.5453));
            float mist = patch_m * (0.14 + 0.42 * filament) * (0.45 + 0.55 * exp(-2.2 * age));
            float ripple = (lead * (0.58 + 0.42 * filament) + conc * (0.42 + 0.36 * wispB)) * patch_m * life_f;
            float local_e = patch_m * life_f * (fresnel * (0.36 + 0.44 * filament) + rim_edge * 0.78);
            energy = clamp((ripple * 0.78 + hex_crest * 0.62 + arcs * patch_m * life_f * 0.78 + mist * life_f * 0.24 + local_e * 0.62 + core * 1.32) * strain_flick, 0.0, 1.42) * inp.color.a;
            crest_mix = saturate(ripple * 0.52 + hex_crest * 0.65 + arcs * 0.72 + local_e * 0.30);
            core_mix = saturate(core * 0.92 + arcs * 0.38);
        }
        if (energy < 0.012) discard;
        // Thin-film spectral iridescence shift along curved Fresnel limb
        float3 irid = float3(
            0.94 + 0.14 * sin((1.0 - ndv) * 6.2 + plasma * 3.1),
            0.96 + 0.10 * sin((1.0 - ndv) * 6.2 + plasma * 3.1 + 2.09),
            1.02 + 0.12 * sin((1.0 - ndv) * 6.2 + plasma * 3.1 + 4.18)
        );
        float3 tint = inp.color.rgb * irid;
        float3 crest_c = lerp(tint, float3(0.88, 0.97, 1.0), 0.38);
        rgb = lerp(lerp(tint, crest_c, crest_mix), float3(1.0, 0.96, 0.88), core_mix) * 1.25;
        a = min(1.25, energy);
    } else if (proc_mode == 8u) {
        if (sub_mode == 1u) {
            // D3 fast path: Analytical ray-sphere planetary atmosphere limb halo (1 billboard quad per planet!)
            float r = length(inp.uv);
            if (r >= 1.0) discard;
            float az = float(inp.tex_id & 1023u) * (6.28318530718 / 1023.0);
            float el = (float((inp.tex_id >> 10u) & 1023u) * (2.0 / 1023.0) - 1.0) * 1.57079632679;
            float r_inner = lerp(0.76, 0.90, float((inp.tex_id >> 20u) & 255u) * (1.0 / 255.0));
            float cos_el = cos(el);
            float3 sun_vs = float3(cos_el * cos(az), cos_el * sin(az), sin(el));

            float r_outer_t = saturate((r - r_inner) / max(1.0 - r_inner, 0.05));
            float outer_falloff = pow(max(1.0 - r_outer_t, 0.0), 2.35) * smoothstep(r_inner - 0.06, r_inner + 0.025, r);
            float inner_rim = pow(saturate(r / max(r_inner, 0.1)), 5.0) * (1.0 - smoothstep(r_inner - 0.02, r_inner + 0.03, r)) * 0.42;
            float limb = outer_falloff + inner_rim;
            if (limb < 0.002) discard;

            float3 n_vs = normalize(float3(inp.uv.x, inp.uv.y, sqrt(max(0.01, 1.0 - min(r * r, 0.99)))));
            float ndl = dot(n_vs, sun_vs);
            float day = smoothstep(-0.34, 0.48, ndl);
            float twilight = exp(-pow((ndl + 0.05) / 0.25, 2.0)) * 0.82;
            float3 atmo_c = lerp(inp.color.rgb, float3(1.0, 0.64, 0.36), twilight * 0.46) * (1.48 * day + 0.17 + twilight * 0.66);
            float3 halo_rgb = atmo_c * (limb * inp.color.a);
            float peak = max(halo_rgb.r, max(halo_rgb.g, halo_rgb.b));
            rgb = halo_rgb / (1.0 + 0.50 * peak);
            a = 1.0;
        } else {
            // D3: Tight Photorealistic 3D Planet Atmospheric Rayleigh/Mie Fresnel Limb Crescent (`galaxy-planet-atmosphere.js`)
            // uv.x = dot(N_world, sunDir), uv.y = clamp(-dot(N_world, V_world), 0, 1) on BackSide 1.155x shell
            float ndl = inp.uv.x;
            float mu = saturate(inp.uv.y);
            float radial = saturate(mu / 0.485);
            float falloff = pow(max(radial, 0.0001), 3.45) * (0.36 + 0.64 * radial);
            float crisp_limb = pow(max(radial, 0.0001), 7.6);
            float day = smoothstep(-0.18, 0.36, ndl);
            float sun_glint = pow(max(0.0, ndl), 4.0) * crisp_limb * 0.88;
            float twilight = exp(-pow((ndl + 0.02) * 4.4, 2.0)) * smoothstep(-0.22, 0.16, ndl);
            float warm_atmo = (inp.color.r > inp.color.b * 1.15) ? 1.0 : 0.0;
            float3 tw_col = lerp(float3(0.96, 0.50, 0.24), float3(min(1.0, inp.color.r * 1.15), min(1.0, inp.color.g * 0.72 + 0.18), inp.color.b * 0.42), warm_atmo);
            float3 tint = lerp(inp.color.rgb, tw_col, twilight * 0.58);
            float3 glint_c = lerp(tint, float3(1.0, 0.98, 0.95), 0.70);
            float3 night_air = lerp(inp.color.rgb, float3(0.24, 0.44, 0.84), 0.42) * pow(max(radial, 0.0001), 5.6) * 0.032;
            float3 halo_rgb = (tint * falloff * (day * 1.65 + twilight * 0.72 + 0.015) + glint_c * sun_glint + night_air) * (inp.color.a * 1.12);
            float peak = max(halo_rgb.r, max(halo_rgb.g, halo_rgb.b));
            rgb = halo_rgb / (1.0 + 0.52 * peak);
            a = 1.0;
        }
    } else if (proc_mode == 9u) {
        // D3: High-Precision HDR Glass-Etched Astrogation Hyperlane Route (`ModernRouteBatch`)
        // uv.x = signed cross distance in nominal line-half-width units (0=center, 1=edge, >1=outer aura)
        // uv.y = [0..1] along route between planet sockets
        // sub_mode: 0 = local hairline, 1 = secondary/hub, 2 = major twin-rail highway, 3 = dashed jump/backwater
        uint meta = inp.tex_id;
        float len_w = max(2.0, float(meta & 255u) * 2.0);
        uint pulse_q = (meta >> 8u) & 127u;
        float focus_amt = float((meta >> 15u) & 15u) * (1.0 / 15.0);
        uint threat_mode = (meta >> 19u) & 3u;
        uint dir_code = (meta >> 21u) & 3u;
        float threat_dir = (dir_code == 1u) ? 1.0 : ((dir_code == 2u) ? -1.0 : 0.0);
        float threat_phase = float((meta >> 23u) & 63u) * (1.0 / 63.0);
        float has_inner = ((meta >> 29u) & 1u) != 0u ? 1.0 : 0.0;
        float threat_flash = float((meta >> 30u) & 3u) * (1.0 / 3.0);

        float d = abs(inp.uv.x);
        float aa = clamp(fwidth(d) * 0.95, 0.04, 0.30);
        float uv_y = inp.uv.y;

        // Clean orbital socket taper at planet rims
        float edge_frac = clamp(2.2 / len_w, 0.02, 0.16);
        float end_fade = smoothstep(0.0, edge_frac, uv_y) * smoothstep(1.0, 1.0 - edge_frac, uv_y);
        float shimmer = 0.94 + 0.06 * sin(uv_y * len_w * 0.34 - t * 0.8);
        float3 bone = float3(1.05, 1.00, 0.90);
        // Decode sRGB route tint into rich saturated linear HDR so faction & trade hues gleam cleanly!
        float3 base_c = pow(max(inp.color.rgb, float3(0.02, 0.02, 0.02)), float3(1.75, 1.75, 1.75)) * 1.35;
        float mask = 0.0;
        float3 out_c = base_c;

        // Subtle dark cosmic contrast backing behind the filament so routes stay razor-legible over bright core/nebulae
        float dark_back = exp(-d * d * 2.85) * 0.38 * (0.35 + 0.65 * end_fade);

        if (sub_mode == 2u) {
            // Major Super-Hyperlane: crisp twin optical rails + luminous warm alabaster-gold core thread
            float rail = smoothstep(0.105 + aa, max(0.0, 0.105 - aa), abs(d - 0.42));
            float channel = smoothstep(0.42 + aa, max(0.0, 0.42 - aa), d) * 0.14;
            float aura = exp(-d * d * 3.4) * (0.20 + 0.26 * focus_amt);
            float thread = smoothstep(0.095 + aa, max(0.0, 0.095 - aa), d) * (0.55 + 0.45 * has_inner);
            float3 rail_c = lerp(base_c * 1.15, bone * 1.18, 0.28 + 0.28 * focus_amt);
            float3 core_c = lerp(base_c * 1.25, float3(1.22, 1.10, 0.86), 0.56 + 0.26 * focus_amt);
            out_c = lerp(base_c * 0.95, rail_c, rail);
            out_c = lerp(out_c, core_c, saturate(thread * 0.88));
            mask = saturate(max(rail + channel + aura, thread * 1.02)) * shimmer * (0.42 + 0.58 * end_fade);
        } else if (sub_mode == 3u) {
            // Backwater / Direct Off-Route Jump: surgical micro-dashes
            float cyc = frac((uv_y * len_w) / 4.8);
            float dash = smoothstep(0.03, 0.09, cyc) * smoothstep(0.47, 0.40, cyc);
            float core = smoothstep(0.16 + aa, max(0.0, 0.16 - aa), d);
            float aura = exp(-d * d * 4.8) * (0.14 + 0.24 * focus_amt);
            out_c = lerp(base_c * 1.12, bone * 1.15, core * (0.32 + 0.30 * focus_amt));
            mask = saturate(core * 1.02 + aura) * dash * (0.36 + 0.64 * end_fade);
        } else if (sub_mode == 1u) {
            // Secondary / Hub Astrogation Route: razor-sharp incandescent bone core + vibrant faction sheath
            float core = smoothstep(0.16 + aa, max(0.0, 0.16 - aa), d);
            float sheath = smoothstep(0.48 + aa, max(0.0, 0.48 - aa), d) * 0.26;
            float aura = exp(-d * d * 3.8) * (0.24 + 0.28 * focus_amt);
            out_c = lerp(base_c * 1.22, bone * 1.24, core * (0.38 + 0.28 * focus_amt));
            mask = saturate(core * 1.05 + sheath + aura) * shimmer * (0.42 + 0.58 * end_fade);
        } else {
            // Local Astrogation Hairline: ultra-clean sleek glass-etched line + tight faction rim
            float core = smoothstep(0.15 + aa, max(0.0, 0.15 - aa), d);
            float aura = exp(-d * d * 4.0) * (0.22 + 0.26 * focus_amt);
            out_c = lerp(base_c * 1.20, bone * 1.22, core * (0.36 + 0.28 * focus_amt));
            mask = saturate(core * 1.04 + aura) * shimmer * (0.40 + 0.60 * end_fade);
        }

        // Focused / Major orbital docking anchor ticks near planet rims
        float dock_str = (sub_mode == 3u) ? (focus_amt * 0.60) : max(focus_amt * 0.88, (sub_mode == 2u) ? 0.38 : 0.0);
        if (dock_str > 0.05 && len_w > 6.0) {
            float end_dist_w = min(uv_y, 1.0 - uv_y) * len_w;
            float pip_along = smoothstep(1.15, 0.28, abs(end_dist_w - 0.85));
            float pip_across = smoothstep(0.46 + aa, max(0.0, 0.46 - aa), d);
            float pip = pip_along * pip_across * dock_str;
            out_c = lerp(out_c, lerp(base_c, bone * 1.4, 0.70), pip);
            mask = max(mask, pip * 0.94);
        }

        // Travelling luminous hyperspace slipstream packets (crisp plasma head + sleek comet wake!)
        if (pulse_q > 0u && len_w > 8.0 && threat_mode == 0u) {
            float p_phase = float(pulse_q - 1u) * (1.0 / 126.0);
            float head_w = clamp(2.4 / len_w, 0.010, 0.075);
            float tail_w = clamp(12.0 / len_w, 0.045, 0.24);
            float d1 = frac(p_phase - uv_y);
            float d2 = frac(p_phase + 0.5 - uv_y);
            float h1 = exp(-pow(min(d1, 1.0 - d1) / head_w, 2.0));
            float h2 = exp(-pow(min(d2, 1.0 - d2) / head_w, 2.0));
            float t1 = exp(-d1 / tail_w) * smoothstep(0.0, 0.015, d1) * 0.62;
            float t2 = exp(-d2 / tail_w) * smoothstep(0.0, 0.015, d2) * 0.62;
            float packet = max(max(h1, h2), max(t1, t2));
            float across_core = smoothstep(0.32 + aa, 0.0, d);
            float across_glow = exp(-d * d * 5.2);
            float head_v = max(h1, h2) * across_core * end_fade;
            float wake_v = packet * across_glow * end_fade;
            float3 slip_c = lerp(base_c * 1.45 + float3(0.18, 0.42, 0.68), float3(1.55, 1.50, 1.38), saturate(head_v * 1.15));
            out_c = lerp(out_c, slip_c, saturate(wake_v * 0.85));
            mask = max(mask, saturate(head_v * 1.05 + wake_v * 0.72));
        } else if (len_w > 12.0 && threat_mode == 0u && (sub_mode == 1u || sub_mode == 2u)) {
            // Subtle ambient astrogation slipstream wave along major trade corridors
            float flow = pow(0.5 + 0.5 * sin(uv_y * len_w * 0.12 - t * 1.35), 6.0);
            float flow_v = flow * smoothstep(0.28 + aa, 0.0, d) * end_fade * (sub_mode == 2u ? 0.34 : 0.22);
            out_c = lerp(out_c, out_c * 1.32 + float3(0.28, 0.34, 0.42), flow_v);
            mask = max(mask, flow_v * 0.55);
        }

        // Threat / Contested Assault Lens: pulsing crimson glow + 1->2->3 directional warning chevrons
        if (threat_mode > 0u) {
            float hot = (threat_mode > 1u) ? 1.0 : 0.0;
            float pulse_m = lerp(0.64, 1.24, threat_flash);
            float sheath = exp(-d * d * 2.0) * (0.24 + 0.30 * threat_flash) * end_fade;
            out_c = lerp(out_c, float3(1.55, 0.36, 0.28), threat_flash * (0.26 + 0.20 * hot));
            mask = saturate(max(mask * pulse_m, sheath));

            if (abs(threat_dir) > 0.5) {
                float uvy_px = max(length(float2(ddx(uv_y), ddy(uv_y))), 1e-5);
                float len_px = 1.0 / uvy_px;
                if (len_px > 24.0) {
                    float edge_px = min(uv_y, 1.0 - uv_y) * len_px;
                    float chev_end = smoothstep(6.0, 15.0, edge_px);
                    float d_per_px = max(fwidth(d), 1e-4);
                    float x_px = d / d_per_px;
                    float s_px = threat_dir * (uv_y - 0.5) * len_px;
                    float s_wrap = s_px + 78.0;
                    float s_local = (len_px > 230.0) ? (s_wrap - 156.0 * floor(s_wrap / 156.0) - 78.0) : s_px;
                    float arm_px = 6.6;
                    float step_px = clamp(len_px * 0.145, 9.2, 14.5);
                    float2 wing = float2(-arm_px * 0.92, arm_px);
                    float wing_len2 = max(dot(wing, wing), 1e-4);
                    float c_stroke = 0.0;
                    float c_lit = 0.5;
                    [unroll]
                    for (int k = 0; k < 3; ++k) {
                        float fk = float(k);
                        float c = (fk - 1.0) * step_px;
                        float2 p = float2(s_local - (c + arm_px * 0.48), x_px);
                        float h = saturate(dot(p, wing) / wing_len2);
                        float cd = length(p - wing * h);
                        float st = smoothstep(2.2, 0.88, cd);
                        float dp = abs(frac(threat_phase - (0.16 + fk * 0.28) + 0.5) - 0.5);
                        float lit = 0.26 + 0.74 * exp(-dp * dp * 38.0);
                        if (st > c_stroke) { c_stroke = st; c_lit = lit; }
                    }
                    float3 chev_c = lerp(float3(1.35, 0.22, 0.18), float3(1.75, 1.48, 1.38), pow(c_lit, 1.7));
                    float chev_v = saturate(c_stroke * (0.65 + 0.35 * c_lit) * chev_end);
                    out_c = lerp(out_c, chev_c, chev_v);
                    mask = max(mask, chev_v);
                }
            }
        }

        float base_a = pow(saturate(inp.color.a), 0.78);
        float lit_a = saturate(base_a * mask * 1.18);
        float back_a = saturate(base_a * dark_back * (1.0 - mask * 0.75));
        float tot_a = saturate(lit_a + back_a * (1.0 - lit_a));
        if (tot_a < 0.004) discard;
        // Blend dark space contrast backing cleanly under the HDR glowing filament
        rgb = lerp(float3(0.012, 0.018, 0.032), out_c * (1.18 + 0.28 * focus_amt), saturate(lit_a / max(tot_a, 1e-4)));
        a = tot_a;
    } else if (proc_mode == 10u) {
        // L2: Land Planetary & Personal Bubble Shields (`land-bubble-shields.js`)
        // True 3D Fresnel plasma shell, twin-layer animated caustic energy web, glowing terrain-contact collar & impact ripples!
        float3 dpx = ddx(inp.world_pos);
        float3 dpy = ddy(inp.world_pos);
        float3 n_raw = cross(dpx, dpy);
        float n_l2 = dot(n_raw, n_raw);
        float3 N = (n_l2 > 1e-10) ? (n_raw * rsqrt(n_l2)) : float3(0.0, 1.0, 0.0);
        float3 V = normalize(scene.cam_pos.xyz - inp.world_pos);
        float ndv = abs(dot(N, V));
        float fres_soft = pow(saturate(1.0 - ndv), 2.15);
        float fres_rim  = pow(saturate(1.0 - ndv), 4.8);
        bool is_dome = (sub_mode < 2u);
        bool is_outer = (sub_mode == 0u || sub_mode == 2u);

        float3 sp = inp.world_pos * (is_dome ? 0.036 : 0.14);
        float w1 = alpha_fbm3(sp + float3(t * 0.24, -t * 0.19, t * 0.15));
        float w2 = alpha_fbm3(sp * 1.85 + float3(-t * 0.28, t * 0.22, -t * 0.17) + w1 * 1.15);
        float ridge = 1.0 - abs(w2 * 2.0 - 1.0);
        float caustics = pow(saturate(ridge), 3.6);
        float silk = saturate(w1 * 0.6 + w2 * 0.4);

        float nd = inp.uv.x;
        float age = saturate(inp.uv.y);
        float ground_seam = is_dome ? saturate(inp.color.a) : 0.0;
        float strength = is_dome ? 1.0 : max(0.35, inp.color.a);

        float dome_alpha = 0.0;
        if (is_dome) {
            float base_a = is_outer
                ? (0.045 + 0.34 * fres_soft + 0.42 * fres_rim + caustics * (0.14 + 0.32 * fres_soft))
                : (0.025 + 0.18 * fres_soft + caustics * 0.10);
            dome_alpha = base_a + ground_seam * (is_outer ? 0.56 : 0.24) * (0.65 + 0.35 * silk);
        }

        float ripple = 0.0;
        float halo = 0.0;
        float spark = 0.0;
        float collapse_a = 0.0;
        if (nd < -0.5) {
            float sput = 0.32 + 0.68 * smoothstep(-0.25, 0.35, sin(t * 52.0 + silk * 10.0));
            collapse_a = (0.24 * fres_soft + 0.62 * caustics * (0.4 + 0.8 * fres_soft)) * (1.0 - smoothstep(0.08, 1.0, age)) * sput;
        } else if (nd < 1.8 && age < 0.995) {
            float lfade = pow(saturate(1.0 - age), 1.35);
            float front = lerp(0.04, 0.96, pow(max(age, 0.0001), 0.58));
            float df = nd - front;
            float behind = (1.0 - smoothstep(-0.008, 0.04, df)) * smoothstep(-0.42, -0.02, df);
            float lead = exp(-pow(df / lerp(0.028, 0.018, age), 2.0)) * (0.42 + 0.58 * caustics);
            float cap = pow(0.5 + 0.5 * cos(df * 58.0), 3.0) * behind * exp(df * 4.0) * (0.55 + 0.45 * silk);
            float pass_w = (is_dome && !is_outer) ? 0.30 : 1.0;
            ripple = (lead * 0.62 + cap * 0.72) * exp(-nd * 0.85) * lfade * strength * pass_w;
            halo = exp(-nd * nd * 4.2) * (0.18 + 0.86 * caustics) * lfade * strength * pass_w * 0.48;
            spark = exp(-nd * nd * 110.0) * exp(-5.8 * age) * strength * pass_w;
        }

        float tot_a = saturate(dome_alpha + ripple * 0.78 + halo * 0.48 + spark * 0.98 + collapse_a);
        if (tot_a < 0.008) discard;
        float3 base_c = inp.color.rgb;
        float3 deep_h = base_c * float3(0.42, 0.62, 0.96);
        float3 irid_h = lerp(base_c, float3(0.58, 0.94, 1.0), saturate(fres_rim * 0.76 + caustics * 0.35));
        float3 col_s = lerp(deep_h, irid_h, saturate(0.28 + fres_soft * 0.72 + silk * 0.25));
        col_s = lerp(col_s, lerp(base_c * 1.25, float3(0.84, 0.98, 1.0), 0.56), saturate(caustics * 0.65 + ground_seam * 0.62 + ripple * 0.85));
        col_s = lerp(col_s, float3(1.0, 0.97, 0.90), saturate(spark * 1.25));
        float hot_lift = 1.15 + saturate(ripple * 0.45 + spark * 1.2 + ground_seam * 0.42);
        rgb = col_s * hot_lift;
        a = min(tot_a, 0.90);
    } else if (proc_mode == 11u) {
        // L2: Volumetric Plasma Energy Blades (sub 0) & Sweeping Swing Ribbons (sub 1)
        if (sub_mode == 0u) {
            float ax = abs(inp.uv.x * 2.0 - 1.0);
            float along = saturate(inp.uv.y);
            if (ax >= 1.0) discard;
            float tip_cap = 1.0 - smoothstep(0.84, 1.0, along);
            float base_cap = smoothstep(0.0, 0.05, along);
            float hum = 0.93 + 0.07 * sin(t * 54.0 + along * 22.0 + inp.world_pos.x * 3.1);
            float core = exp(-ax * ax * 38.0) * tip_cap;
            float inner = exp(-ax * ax * 11.0);
            float halo = exp(-ax * ax * 2.8) * (1.0 - smoothstep(0.52, 1.0, ax));
            float3 saber_c = inp.color.rgb * (inner * 1.65 + halo * 0.72) + float3(1.0, 0.99, 0.97) * (core * 2.85);
            rgb = saber_c * (hum * base_cap);
            a = saturate((core + inner * 0.75 + halo * 0.45) * base_cap * inp.color.a);
        } else {
            float age_u = saturate(inp.uv.x);
            float along = saturate(inp.uv.y);
            float tail_f = pow(saturate(1.0 - age_u), 1.65);
            float tip_f = smoothstep(0.0, 0.14, along) * (1.0 - smoothstep(0.86, 1.0, along));
            float lead_hot = exp(-age_u * age_u * 42.0);
            float smear = tail_f * tip_f * inp.color.a;
            if (smear < 0.005) discard;
            rgb = lerp(inp.color.rgb * 1.55, float3(1.0, 0.98, 0.95) * 2.2, lead_hot * 0.72);
            a = saturate(smear * 0.92);
        }
    } else if (proc_mode == 12u) {
        // L2: 3D Jagged Storm Lightning Bolts (`storm-bolts.js` — electric, volcanic, ion, force, acid)
        float ax = abs(inp.uv.x);
        if (ax >= 1.0) discard;
        float edge_f = 1.0 - smoothstep(0.42, 1.0, ax);
        float core = exp(-ax * ax * 42.0);
        float corona = exp(-ax * ax * 8.2);
        float bloom = exp(-ax * ax * 2.2) * edge_f;
        float energy = saturate(inp.uv.y) * inp.color.a;
        if (energy < 0.004) discard;
        rgb = float3(1.0, 0.98, 0.96) * (core * 2.45) + inp.color.rgb * (corona * 1.10 + bloom * 0.45);
        a = saturate(energy * (core + corona * 0.75 + bloom * 0.4));
    } else if (proc_mode == 13u) {
        // L2: 3D Tactical Command Ground FX (`tactical-command-fx.js`: Orders, Firing Arcs, Veteran Rank Halos)
        float2 q = inp.uv;
        float r = length(q);
        if (r >= 1.0) discard;
        float ang = atan2(q.y, q.x + 1e-5);
        float anim = float(inp.tex_id & 255u) * (1.0 / 255.0);
        float det_a = float((inp.tex_id >> 8u) & 255u) * (1.0 / 255.0);
        float det_b = float((inp.tex_id >> 16u) & 255u) * (1.0 / 255.0);
        if (sub_mode == 0u) {
            // Order pulse: move / attack / flank / ability
            float front = lerp(0.12, 0.92, pow(max(anim, 0.001), 0.65));
            float ring1 = exp(-pow((r - front) / 0.048, 2.0));
            float ring2 = exp(-pow((r - front * 0.66) / 0.042, 2.0)) * 0.55;
            float ticks = exp(-pow((r - 0.82) / 0.032, 2.0)) * smoothstep(0.35, 0.85, cos(ang * 4.0));
            float center_pip = exp(-r * r * 28.0) * (1.0 - anim * 0.75);
            float fade = pow(saturate(1.0 - anim), 1.15);
            float shape = (ring1 * 1.15 + ring2 + ticks * 0.75 + center_pip * 0.85) * fade;
            a = saturate(shape * inp.color.a);
            rgb = lerp(inp.color.rgb, float3(1.0, 0.98, 0.92), saturate(ring1 * 0.45 + center_pip * 0.5));
        } else if (sub_mode == 1u) {
            // Turret firing arc sector & radar sweep
            float half_arc = lerp(0.25, 3.14159265, det_a);
            float inner_r = clamp(det_b * 0.5, 0.08, 0.48);
            float abs_a = abs(ang);
            float in_arc = (half_arc < 2.95) ? (1.0 - smoothstep(half_arc - 0.04, half_arc + 0.02, abs_a)) : 1.0;
            float edge_ray = (half_arc < 2.95)
                ? (exp(-pow((abs_a - half_arc) * max(r, 0.12) / 0.016, 2.0)) * smoothstep(inner_r, inner_r + 0.08, r) * (1.0 - smoothstep(0.95, 1.0, r)))
                : 0.0;
            float radial_m = smoothstep(inner_r, inner_r + 0.05, r) * (1.0 - smoothstep(0.97, 1.0, r));
            float dash = 0.45 + 0.55 * smoothstep(-0.15, 0.35, sin(ang * 24.0));
            float outer_rim = exp(-pow((r - 0.965) / 0.018, 2.0)) * dash;
            float mid_tick = exp(-pow((r - 0.62) / 0.010, 2.0)) * 0.32 * dash;
            float inner_rim = exp(-pow((r - inner_r) / 0.016, 2.0)) * 0.65;
            float sweep_a = frac((ang / 6.2831853) - t * 0.18);
            float sweep = pow(1.0 - sweep_a, 7.0) * 0.24;
            float fill_g = (0.08 + 0.12 * smoothstep(0.55, 0.97, r) + sweep) * radial_m;
            float shape = (outer_rim * 1.1 + mid_tick + fill_g) * in_arc + edge_ray * 0.85 + inner_rim * max(in_arc, 0.35);
            a = saturate(shape * inp.color.a);
            rgb = lerp(inp.color.rgb, float3(0.92, 0.98, 1.0), saturate(outer_rim * 0.45 + edge_ray * 0.35));
        } else {
            // Veteran Rank halo & chevrons
            float rank = clamp(floor(det_a * 4.0 + 0.5), 1.0, 4.0);
            float shim = 0.88 + 0.12 * sin(t * 2.6 + ang * 2.0);
            float base_r = exp(-pow((r - 0.78) / 0.032, 2.0)) * (0.44 + 0.12 * rank);
            float crown = (rank >= 3.5) ? (exp(-pow((r - 0.91) / 0.024, 2.0)) * (0.45 + 0.55 * smoothstep(0.35, 0.85, cos(ang * 12.0)))) : 0.0;
            float chevs = 0.0;
            float spread = 0.34;
            float start_a = -0.5 * (rank - 1.0) * spread;
            [unroll]
            for (int ci = 0; ci < 4; ++ci) {
                float fci = float(ci);
                if (fci < rank - 0.1) {
                    float ca = start_a + fci * spread;
                    float da = abs(atan2(sin(ang - ca), cos(ang - ca)));
                    float cd = r - 0.84 + da * 0.42;
                    float pip = exp(-pow(cd / 0.042, 2.0)) * (1.0 - smoothstep(0.02, 0.16, da));
                    chevs = max(chevs, pip);
                }
            }
            float lum = (base_r * 0.68 + crown * 0.62 + chevs * 1.45) * shim;
            a = saturate(lum * inp.color.a);
            rgb = lerp(inp.color.rgb, float3(1.0, 0.97, 0.86), saturate(chevs * 0.55));
        }
    } else if (proc_mode == 14u) {
        // L2: Hologram Projection (sub 0), Animated Waterfalls/Lavafalls (sub 1), Geothermal Steam (sub 2)
        if (sub_mode == 0u) {
            // Translucent glowing hologram (Landing Zones, Capture Point icons & holographic beams)
            float tex_lum = (inp.tex_id > 0u) ? max(tex.r, max(tex.g, tex.b)) : 1.0;
            float tex_a = (inp.tex_id > 0u) ? saturate(max(tex.a * tex_lum, tex_lum * 0.85)) : 1.0;
            if (tex_a < 0.03) discard;
            float scan = 0.62 + 0.38 * sin(inp.world_pos.y * 4.4 - t * 9.0);
            float flick = 0.94 + 0.06 * sin(t * 23.0 + inp.world_pos.x * 0.25);
            float3 dpx = ddx(inp.world_pos);
            float3 dpy = ddy(inp.world_pos);
            float3 nr = cross(dpx, dpy);
            float nl2 = dot(nr, nr);
            float3 N = (nl2 > 1e-10) ? (nr * rsqrt(nl2)) : float3(0.0, 1.0, 0.0);
            float3 V = normalize(scene.cam_pos.xyz - inp.world_pos);
            float rim = 0.42 + 0.90 * pow(saturate(1.0 - abs(dot(N, V))), 1.7);
            float3 holo_tint = inp.color.rgb * (inp.tex_id > 0u ? lerp(float3(1.0, 1.0, 1.0), tex.rgb, 0.30) : float3(1.0, 1.0, 1.0));
            rgb = lerp(holo_tint, float3(0.84, 0.98, 1.0), saturate(tex_lum * 0.38 + (rim - 0.42) * 0.25)) * (1.85 * scan * flick * rim);
            a = saturate(tex_a * inp.color.a * scan * (0.38 + 0.28 * saturate(rim - 0.42)));
        } else if (sub_mode == 1u) {
            // Animated cliff waterfall / lavafall
            float is_lava = step(inp.color.b * 1.45 + 0.1, inp.color.r);
            float spd = lerp(1.35, 0.55, is_lava);
            float2 fuv = float2(inp.uv.x * 3.5, inp.uv.y * 2.2 - t * spd);
            float n1 = alpha_fbm2(fuv);
            float n2 = alpha_fbm2(fuv * 2.1 + float2(3.7, -t * spd * 1.4));
            float streaks = smoothstep(0.26, 0.82, n1 * 0.58 + n2 * 0.42);
            float edge_x = 1.0 - smoothstep(0.32, 0.50, abs(inp.uv.x - 0.5));
            float end_y = smoothstep(0.0, 0.15, inp.uv.y) * (1.0 - smoothstep(0.84, 1.0, inp.uv.y));
            float m = streaks * edge_x * end_y;
            if (m < 0.01) discard;
            float3 water_c = lerp(inp.color.rgb * 0.78, float3(0.92, 0.97, 1.0), smoothstep(0.45, 0.85, n2));
            float3 lava_c = lerp(float3(0.95, 0.24, 0.04), float3(1.55, 0.92, 0.24), smoothstep(0.40, 0.82, n2));
            rgb = lerp(water_c, lava_c, is_lava);
            a = saturate(m * inp.color.a * lerp(0.75, 0.95, is_lava));
        } else {
            // Soft volumetric geothermal / shoreline steam & volcanic ash wisps
            float2 q = inp.uv * 2.0 - 1.0;
            float r2 = dot(q, q);
            if (r2 >= 1.0) discard;
            float env = pow(saturate(1.0 - r2), 1.85);
            float w = alpha_fbm2(inp.uv * 3.2 + float2(t * 0.08, -t * 0.22));
            float dens = env * smoothstep(0.24, 0.82, w) * inp.color.a;
            if (dens < 0.008) discard;
            rgb = inp.color.rgb * (0.82 + 0.36 * w);
            a = saturate(dens * 0.78);
        }
    } else if (proc_mode == 15u) {
        // AAA Glowing Cartography Ribbons & Enclave Rim Wash
        // tex_id packs: (dash_mode & 3u) | ((pulse_speed_q & 63u) << 2u) | ((glow_boost_q & 63u) << 8u)
        uint dash_mode = inp.tex_id & 3u;
        float pulse_speed = float((inp.tex_id >> 2u) & 63u) * 0.1;
        float glow_boost = 0.5 + float((inp.tex_id >> 8u) & 63u) * 0.05;

        if (sub_mode == 2u) {
            // Soft inward-fading holographic enclave/region rim wash
            float u = saturate(inp.uv.x);
            float rim = pow(max(1.0 - u, 0.0), 2.1) * smoothstep(0.0, 0.08, u);
            float scan = 0.86 + 0.14 * sin((inp.world_pos.x + inp.world_pos.z) * 0.35 - t * 0.9);
            rgb = inp.color.rgb * 1.15;
            a = saturate(rim * scan * inp.color.a);
        } else {
            float d = abs(inp.uv.x);
            if (d >= 1.0) discard;

            float dash_mask = 1.0;
            if (dash_mode > 0u) {
                float dash_freq = (dash_mode == 1u) ? 0.032 : ((dash_mode == 2u) ? 0.052 : 0.095);
                float duty = (dash_mode == 1u) ? 0.72 : ((dash_mode == 2u) ? 0.58 : 0.45);
                float ph = frac(inp.uv.y * dash_freq);
                dash_mask = smoothstep(0.0, 0.07, ph) * (1.0 - smoothstep(duty - 0.07, duty, ph));
                if (dash_mask < 0.005) discard;
            }

            if (sub_mode == 1u) {
                // Tactical Clean: razor-sharp anti-aliased thin core + dark-space contrast halo
                float core = smoothstep(0.44, 0.14, d);
                float back = exp(-d * d * 4.5) * 0.45 * (1.0 - core);
                float tot = saturate(core + back) * dash_mask;
                if (tot < 0.004) discard;
                rgb = lerp(float3(0.012, 0.018, 0.030), inp.color.rgb * 1.08, saturate(core / max(tot, 1e-4)));
                a = saturate(tot * inp.color.a);
            } else {
                // Holo Glow: luminous HDR core + wide soft bloom sheath + directional slipstream comet pulses
                float core = exp(-d * d * 26.0);
                float aura = exp(-d * d * 3.4) * (1.0 - smoothstep(0.55, 1.0, d));
                float wave = 1.0;
                float packet_hot = 0.0;
                if (pulse_speed > 0.01) {
                    float w1 = pow(0.5 + 0.5 * sin(inp.uv.y * 0.024 - t * pulse_speed), 3.0);
                    float cyc_a = frac(t * (pulse_speed * 0.14) - inp.uv.y * 0.0028);
                    float cyc_b = frac(t * (pulse_speed * 0.14) + 0.5 - inp.uv.y * 0.0028);
                    float comet_a = exp(-cyc_a * 16.0) * smoothstep(0.0, 0.014, cyc_a) + exp(-pow(min(cyc_a, 1.0 - cyc_a) / 0.014, 2.0)) * 1.15;
                    float comet_b = exp(-cyc_b * 16.0) * smoothstep(0.0, 0.014, cyc_b) + exp(-pow(min(cyc_b, 1.0 - cyc_b) / 0.014, 2.0)) * 1.15;
                    packet_hot = saturate(max(comet_a, comet_b));
                    wave = 0.78 + 0.24 * w1 + 0.62 * packet_hot;
                }
                float3 hot_core = inp.color.rgb * (glow_boost * 1.52) + float3(0.52, 0.56, 0.62) * (0.65 + 0.55 * packet_hot);
                rgb = lerp(inp.color.rgb * glow_boost, hot_core, saturate(core * 0.68 + packet_hot * core * 0.45));
                a = saturate((core * 0.95 + aura * 0.60) * inp.color.a * wave * dash_mask);
            }
        }
    }

    AlphaPsOut o;
    o.mv = float2(0.0, 0.0);
    o.gbuf_nrm = float4(0.0, 0.0, 0.0, 0.0);

    // W1: Apply Land atmospheric distance fog to world-space non-additive transparent meshes/particles
    // (smoke, valley mist, waterfalls, Cycles storm ring, debris) so they seat naturally inside night & storm fog!
    if ((scene.feature_flags & 128u) != 0u && (inp.flags & 1u) == 0u &&
        proc_mode != 10u && proc_mode != 11u && proc_mode != 12u && proc_mode != 13u &&
        !(proc_mode == 14u && sub_mode == 0u)) {
        float cdist = length(scene.cam_pos.xyz - inp.world_pos);
        float fog_a = 0.0;
        if (scene.wx_enabled != 0u && scene.wx_wind_fog.w > scene.wx_wind_fog.z + 20.0) {
            float fl = saturate((cdist - scene.wx_wind_fog.z) / max(scene.wx_wind_fog.w - scene.wx_wind_fog.z, 60.0));
            fog_a = fl * fl * (3.0 - 2.0 * fl) * 0.82;
        } else if (scene.fog_color_density.w > 1e-6) {
            fog_a = clamp(1.0 - exp(-cdist * scene.fog_color_density.w), 0.0, 0.82);
        }
        if (fog_a > 0.005) {
            rgb = lerp(rgb, scene.fog_color_density.xyz, fog_a);
        }
    }

    if ((inp.flags & 1u) != 0u) {
        float3 add_rgb = safe_hdr3(rgb * a, 24.0);
        if (max(add_rgb.r, max(add_rgb.g, add_rgb.b)) < 0.002) discard;
        o.hdr = float4(add_rgb, 1.0);
        o.reactive = saturate(max(add_rgb.r, max(add_rgb.g, add_rgb.b)) * 0.45);
    } else {
        if (a < 0.004) discard;
        o.hdr = float4(safe_hdr3(rgb, 16.0), saturate(a));
        o.reactive = saturate(a * 0.72);
    }
    return o;
}

struct LineOut {
    float4 clip_pos : SV_Position;
    float4 color    : TEXCOORD0;
};

LineOut vs_line(uint vid : SV_VertexID) {
    LineVertex v = line_verts[vid];
    LineOut o;
    o.clip_pos = mul_col(scene.view_proj, float4(v.pos, 1.0));
    o.color    = unpack_rgba8_unorm(v.color);
    return o;
}

AlphaPsOut fs_line(LineOut inp) {
    if (inp.color.a < 0.004) discard;
    AlphaPsOut o;
    // Decode sRGB line colors cleanly into linear HDR so cartography hairlines stay crisp & refined
    float3 lin_c = pow(max(inp.color.rgb, float3(0.01, 0.01, 0.01)), float3(1.85, 1.85, 1.85)) * 1.15;
    o.hdr = float4(safe_hdr3(lin_c, 12.0), saturate(inp.color.a));
    o.mv = float2(0.0, 0.0);
    o.reactive = saturate(inp.color.a * 0.78);
    o.gbuf_nrm = float4(0.0, 0.0, 0.0, 0.0);
    return o;
}
