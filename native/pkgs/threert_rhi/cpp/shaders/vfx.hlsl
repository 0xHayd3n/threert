// Pass 3b: Additive HDR Volumetric VFX (Beams, Glows, Shockwaves, Hex-Ripple Shields, Fireballs & Scorch Decals)
#include "common.hlsli"

cbuffer SceneCB : register(b0) {
    SceneParams scene;
};

StructuredBuffer<VfxInstance> vfx_items : register(t0);

struct VfxOut {
    float4 clip_pos  : SV_Position;
    float2 local_uv  : TEXCOORD0;
    float4 color_int : TEXCOORD1;
    float  kind_f    : TEXCOORD2;
    float  seed_f    : TEXCOORD3;
};

float vfx_h21(float2 p) {
    return frac(sin(dot(p, float2(127.1, 311.7))) * 43758.5453123);
}

float vfx_noise(float2 p) {
    float2 i = floor(p);
    float2 f = frac(p);
    float2 u = f * f * (3.0 - 2.0 * f);
    return lerp(
        lerp(vfx_h21(i), vfx_h21(i + float2(1.0, 0.0)), u.x),
        lerp(vfx_h21(i + float2(0.0, 1.0)), vfx_h21(i + float2(1.0, 1.0)), u.x),
        u.y
    );
}

float vfx_fbm(float2 p_in) {
    float v = 0.0;
    float a = 0.52;
    float2 p = p_in;
    [unroll]
    for (uint i = 0u; i < 4u; ++i) {
        v += a * vfx_noise(p);
        p = float2(p.x * 1.68 - p.y * 1.12 + 2.7, p.x * 1.12 + p.y * 1.68 + 1.9);
        a *= 0.48;
    }
    return v;
}

float hex_edge_dist(float2 p_in) {
    float2 r = float2(1.0, 1.7320508);
    float2 h = r * 0.5;
    float2 a = (p_in - r * floor(p_in / r)) - h;
    float2 pb = p_in - h;
    float2 b = (pb - r * floor(pb / r)) - h;
    float2 gv = (dot(a, a) < dot(b, b)) ? a : b;
    float2 ag = abs(gv);
    return max(dot(ag, normalize(r)), ag.x);
}

float vfx_h31(float3 p) {
    p = frac(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return frac((p.x + p.y) * p.z);
}

float vfx_noise3(float3 p) {
    float3 i = floor(p);
    float3 f = frac(p);
    float3 u = f * f * (3.0 - 2.0 * f);
    float n000 = vfx_h31(i);
    float n100 = vfx_h31(i + float3(1.0, 0.0, 0.0));
    float n010 = vfx_h31(i + float3(0.0, 1.0, 0.0));
    float n110 = vfx_h31(i + float3(1.0, 1.0, 0.0));
    float n001 = vfx_h31(i + float3(0.0, 0.0, 1.0));
    float n101 = vfx_h31(i + float3(1.0, 0.0, 1.0));
    float n011 = vfx_h31(i + float3(0.0, 1.0, 1.0));
    float n111 = vfx_h31(i + float3(1.0, 1.0, 1.0));
    float nx00 = lerp(n000, n100, u.x);
    float nx10 = lerp(n010, n110, u.x);
    float nx01 = lerp(n001, n101, u.x);
    float nx11 = lerp(n011, n111, u.x);
    return lerp(lerp(nx00, nx10, u.y), lerp(nx01, nx11, u.y), u.z);
}

float vfx_fbm3(float3 p) {
    float v = 0.62 * vfx_noise3(p);
    p = p * 2.09 + float3(7.3, -4.1, 3.7);
    v += 0.38 * vfx_noise3(p);
    return v;
}

float3 kelvin_fire_ramp(float temp, float ion_mix) {
    float3 f = lerp(float3(0.32, 0.025, 0.004), float3(1.12, 0.24, 0.022), smoothstep(0.04, 0.34, temp));
    f = lerp(f, float3(1.52, 0.78, 0.14), smoothstep(0.32, 0.66, temp));
    f = lerp(f, float3(2.20, 1.88, 1.32), smoothstep(0.64, 0.90, temp));
    f = lerp(f, float3(2.85, 2.75, 2.55), smoothstep(0.88, 1.15, temp));
    float3 ion_c = lerp(float3(0.08, 0.44, 1.25), float3(1.85, 2.35, 2.90), smoothstep(0.18, 0.92, temp));
    return lerp(f, ion_c, saturate(ion_mix));
}

VfxOut vs_vfx(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    static const float2 kCorners[6] = {
        float2(-1.0, -1.0), float2( 1.0, -1.0), float2( 1.0,  1.0),
        float2(-1.0, -1.0), float2( 1.0,  1.0), float2(-1.0,  1.0)
    };
    float2 c = kCorners[vid];
    VfxInstance item = vfx_items[iid];
    float3 p0 = item.p0_rad.xyz;
    float rad = max(item.p0_rad.w, 0.02);
    float3 p1 = item.p1_kind.xyz;
    uint kind = uint(item.p1_kind.w + 0.5);
    float3 world = p0;

    if (kind == 0u || kind == 6u || kind == 9u || kind == 10u) {
        float3 axis = p1 - p0;
        float alen = length(axis);
        float3 dir = (alen > 1e-4) ? (axis / max(alen, 1e-4)) : float3(0.0, 0.0, 1.0);
        float3 mid = (p0 + p1) * 0.5;
        float3 tc_raw = scene.cam_pos.xyz - mid;
        float tc_l2 = dot(tc_raw, tc_raw);
        float3 to_cam = (tc_l2 > 1e-6) ? (tc_raw * rsqrt(tc_l2)) : float3(0.0, 0.0, 1.0);
        float3 side = cross(to_cam, dir);
        if (dot(side, side) < 1e-5) side = cross(float3(0.0, 1.0, 0.0), dir);
        if (dot(side, side) < 1e-5) side = float3(1.0, 0.0, 0.0);
        side = normalize(side);
        float end_pad = (kind == 6u || kind == 9u || kind == 10u) ? 0.0 : (rad * 0.35);
        float3 end_p = (c.y > 0.0) ? (p1 + dir * end_pad) : (p0 - dir * end_pad);
        world = end_p + side * (c.x * rad);
    } else if (kind == 2u || kind == 5u) {
        float nlen = length(p1);
        float3 nrm = (nlen > 1e-4) ? (p1 / max(nlen, 1e-4)) : float3(0.0, 1.0, 0.0);
        float3 ref_u = (abs(nrm.y) < 0.9) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
        float3 t0 = normalize(cross(ref_u, nrm));
        float3 t1 = cross(nrm, t0);
        world = p0 + (t0 * c.x + t1 * c.y) * rad;
    } else if (kind == 3u) {
        // Phase 7.2: If p1 carries a unit 3D hit normal (0.5 < len <= 1.5), orient shockwave tangent to the exact 3D shield impact surface!
        float nlen = length(p1);
        if (nlen > 0.5 && nlen < 1.5) {
            float3 nrm = p1 / nlen;
            float3 ref_u = (abs(nrm.y) < 0.9) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
            float3 t0 = normalize(cross(ref_u, nrm));
            float3 t1 = cross(nrm, t0);
            // Slight spherical bowl curvature along impact normal so grazing hits read as 3D conformed ripples
            float bow = (1.0 - saturate(dot(c, c))) * rad * 0.22;
            world = p0 + (t0 * c.x + t1 * c.y) * rad + nrm * bow;
        } else {
            float3 tc_raw = scene.cam_pos.xyz - p0;
            float tc_l2 = dot(tc_raw, tc_raw);
            float3 to_cam = (tc_l2 > 1e-6) ? (tc_raw * rsqrt(tc_l2)) : float3(0.0, 0.0, 1.0);
            float3 ref_u = (abs(to_cam.y) < 0.95) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
            float3 right = normalize(cross(ref_u, to_cam));
            float3 up = cross(to_cam, right);
            world = p0 + (right * c.x + up * c.y) * rad;
        }
    } else {
        float3 tc_raw = scene.cam_pos.xyz - p0;
        float tc_l2 = dot(tc_raw, tc_raw);
        float3 to_cam = (tc_l2 > 1e-6) ? (tc_raw * rsqrt(tc_l2)) : float3(0.0, 0.0, 1.0);
        float3 ref_u = (abs(to_cam.y) < 0.95) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
        float3 right = normalize(cross(ref_u, to_cam));
        float3 up = cross(to_cam, right);
        world = p0 + (right * c.x + up * c.y) * rad;
    }

    VfxOut o;
    o.clip_pos = mul_col(scene.view_proj, float4(world, 1.0));
    o.local_uv = c;
    o.color_int = item.color_intensity;
    o.kind_f = item.p1_kind.w;
    o.seed_f = frac(dot(p0, float3(0.37, 0.71, 0.19)) + float(iid) * 0.137);
    return o;
}

struct VfxPsOut {
    float4 hdr      : SV_Target0;
    float2 mv       : SV_Target1; // Write-masked off in PSO so additive VFX never clobbers opaque ship/terrain MVs
    float  reactive : SV_Target2; // Reactive mask for DLSS/FSR/XeSS/TAAU (prevents projectile/shield ghosting!)
};

VfxPsOut make_vfx_out(float3 hdr) {
    VfxPsOut o;
    o.hdr = float4(hdr, 1.0);
    o.mv = float2(0.0, 0.0);
    float peak = max(hdr.r, max(hdr.g, hdr.b));
    o.reactive = saturate(peak * 0.45);
    return o;
}

VfxPsOut fs_vfx(VfxOut inp) {
    uint kind = uint(inp.kind_f + 0.5);
    float3 col = inp.color_int.xyz;
    float inten = inp.color_int.w;
    float t = scene.time_sec;

    if (kind == 0u) {
        // Optical plasma / energy bolt:
        // incandescent white-hot spine + saturated colored plasma sheath + hot leading bullet nose
        float across = abs(inp.local_uv.x);
        float along = inp.local_uv.y; // +1 = leading nose, -1 = trailing tail
        float nose_cap = smoothstep(1.0, 0.72, along);
        float tail_cap = smoothstep(-1.0, -0.32, along);
        float edge = nose_cap * tail_cap;
        if (edge < 0.004) discard;
        float nose_boost = 0.86 + 0.34 * smoothstep(-0.25, 0.85, along);
        float shimmer = 0.94 + 0.06 * sin(along * 18.0 - t * 34.0 + inp.seed_f * 12.0);
        float core = exp(-across * across * 32.0) * edge;
        float inner_p = exp(-across * across * 6.8) * edge * shimmer;
        float outer_p = (1.0 - smoothstep(0.14, 0.98, across)) * edge * 0.58;
        float3 sat_col = col;
        float cmax = max(sat_col.r, max(sat_col.g, sat_col.b));
        if (cmax > 0.001) sat_col /= cmax;
        float3 hdr_core = lerp(sat_col, float3(1.0, 0.99, 0.96), 0.86) * (core * 1.95 * nose_boost);
        float3 sheath = sat_col * (inner_p * 1.15 + outer_p * 0.78);
        float3 hdr = (hdr_core + sheath) * inten;
        return make_vfx_out(clamp(hdr, float3(0.0, 0.0, 0.0), float3(18.0, 18.0, 18.0)));
    } else if (kind == 2u) {
        float r = length(inp.local_uv);
        if (r > 1.0) discard;
        float d = (r - 0.88) * 22.0;
        float ring = exp(-d * d);
        float fill = smoothstep(1.0, 0.35, r) * 0.04;
        float3 hdr = (col * (ring * 1.15 + fill) + float3(1.0, 1.0, 1.0) * ring * 0.18) * inten;
        return make_vfx_out(clamp(hdr, float3(0.0, 0.0, 0.0), float3(32.0, 32.0, 32.0)));
    } else if (kind == 3u) {
        // Sleek translucent plasma deflector shield impact (zero hexagons, zero white fog orb):
        // thin concentric electric ripples, delicate wispy rim arc, and tight incandescent impact flash
        float r2 = dot(inp.local_uv, inp.local_uv);
        if (r2 >= 1.0) discard;
        float r = sqrt(r2);
        float z = sqrt(max(1.0 - r2, 0.0));
        float2 sph_uv = inp.local_uv / (0.64 + 0.46 * z);
        float2 flow_p = sph_uv * 3.1 + float2(inp.seed_f * 7.3, -inp.seed_f * 5.1);
        float wisp_a = vfx_fbm(flow_p + float2(t * 0.45, -t * 0.32));
        float wisp_b = vfx_fbm(flow_p * 2.1 + float2(-t * 0.58, t * 0.48) + float2(wisp_a * 1.1, -wisp_a * 0.8));
        float filament = smoothstep(0.42, 0.88, wisp_a * 0.50 + wisp_b * 0.62);
        float nd = r + (wisp_b - 0.5) * 0.085;
        float patch_m = pow(1.0 - smoothstep(0.18, 0.98, nd), 1.65);
        float front = frac(t * 1.15 + inp.seed_f);
        float lead_crest = exp(-pow((nd - front * 0.90) * 16.0, 2.0)) * (1.0 - front * 0.52);
        float concentric = pow(0.5 + 0.5 * cos((nd - front * 0.90) * 20.0), 3.0) * smoothstep(front + 0.08, front - 0.04, nd) * smoothstep(max(-0.1, front - 0.45), front - 0.04, nd);
        float ridge = 1.0 - abs(wisp_b * 2.0 - 1.0);
        float arcs = pow(clamp(ridge, 0.0001, 1.0), 8.0) * exp(-pow((nd - front * 0.86) * 7.0, 2.0)) * 1.35;
        float core_flash = exp(-r2 * 36.0) * (0.35 + 0.65 * (1.0 - front));
        float fres = pow(1.0 - z, 3.6) * smoothstep(1.0, 0.84, r) * (0.28 + 0.72 * filament);
        float energy = (lead_crest * (0.55 + 0.45 * filament) + concentric * 0.32 + filament * 0.10 + arcs * 0.55) * patch_m + fres * 0.58;
        float3 sat_c = col;
        float cmax = max(sat_c.r, max(sat_c.g, sat_c.b));
        if (cmax > 0.001) sat_c /= cmax;
        float3 hdr = (sat_c * (energy * 1.38) + float3(0.78, 0.95, 1.0) * (core_flash * 0.52 + arcs * 0.38 + lead_crest * 0.26)) * (inten * 0.68);
        VfxPsOut o3 = make_vfx_out(clamp(hdr, float3(0.0, 0.0, 0.0), float3(12.0, 12.0, 12.0)));
        // Drive screen-space plasma wave refraction in post.hlsl along the expanding ripple crest
        o3.reactive = max(o3.reactive, saturate((lead_crest * 0.95 + arcs * 0.65 + fres * 0.45) * patch_m) * 0.88);
        return o3;
    } else if (kind == 4u) {
        // 10-step spherical 3D volumetric raymarched zero-G plasma explosion + Kelvin blackbody fire ramp
        float r2 = dot(inp.local_uv, inp.local_uv);
        if (r2 >= 1.0) discard;
        float r = sqrt(r2);
        float z_half = sqrt(max(1.0 - r2, 0.0001));
        float ion_mix = smoothstep(0.15, 0.70, col.b - col.r);
        float3 acc_rgb = float3(0.0, 0.0, 0.0);
        float trans = 1.0;
        float dt = (2.0 * z_half) * 0.10;
        float3 flow_off = float3(inp.seed_f * 17.1 + t * 0.85, -inp.seed_f * 11.3 - t * 0.65, inp.seed_f * 9.7 + t * 0.55);
        [unroll]
        for (uint s = 0u; s < 10u; ++s) {
            float zc = -z_half + (float(s) + 0.5) * dt;
            float3 sp = float3(inp.local_uv, zc);
            float rad3 = length(sp);
            float billow = vfx_fbm3(sp * 2.55 + flow_off);
            float shell = saturate(1.0 - (rad3 + (billow - 0.5) * 0.52));
            if (shell > 0.02) {
                float dens = shell * shell * 2.8;
                float temp = saturate(shell * 1.18 + (billow - 0.36) * 0.58 - rad3 * 0.32);
                float3 em = kelvin_fire_ramp(temp, ion_mix);
                float step_a = 1.0 - exp(-dens * dt * 2.2);
                acc_rgb += trans * em * step_a * (0.72 + temp * 1.15);
                trans *= (1.0 - step_a * 0.85);
            }
        }
        float ang = atan2(inp.local_uv.y, inp.local_uv.x);
        float spark_ray = pow(max(vfx_noise(float2(ang * 10.5 + inp.seed_f * 23.0, r * 5.5 - t * 3.2)), 0.0), 5.5);
        float sparks = spark_ray * smoothstep(0.18, 0.68, r) * smoothstep(0.98, 0.72, r) * 1.55;
        float3 spark_col = lerp(float3(1.0, 0.76, 0.28), float3(0.45, 0.88, 1.0), ion_mix);
        float3 hdr = (acc_rgb + spark_col * sparks) * (inten * 0.92);
        VfxPsOut o4 = make_vfx_out(clamp(hdr, float3(0.0, 0.0, 0.0), float3(28.0, 28.0, 28.0)));
        o4.reactive = max(o4.reactive, smoothstep(0.96, 0.18, r) * 0.78);
        return o4;
    } else if (kind == 5u) {
        float r2 = dot(inp.local_uv, inp.local_uv);
        if (r2 >= 1.0) discard;
        float r = sqrt(r2);
        float ang = atan2(inp.local_uv.y, inp.local_uv.x);
        float n = vfx_fbm(inp.local_uv * 3.8 + float2(inp.seed_f * 17.3, inp.seed_f * 8.9));
        float cracks = 1.0 - smoothstep(0.0, 0.14, abs(n - 0.50));
        float rays = pow(max(0.5 + 0.5 * sin(ang * 11.0 + n * 5.2), 0.0), 3.0) * smoothstep(0.95, 0.20, r);
        float rim = exp(-pow((r - 0.68) * 7.5, 2.0)) * (0.45 + 0.55 * n);
        float pulse = 0.80 + 0.20 * sin(t * 3.6 + inp.seed_f * 12.0);
        float ember = (cracks * 0.95 + rays * 0.45 + rim * 0.75) * smoothstep(1.0, 0.18, r) * pulse;
        float3 hdr = lerp(col, float3(1.0, 0.72, 0.22), saturate(cracks * 0.85)) * ember * inten;
        return make_vfx_out(clamp(hdr, float3(0.0, 0.0, 0.0), float3(24.0, 24.0, 24.0)));
    } else if (kind == 6u) {
        // Phase 24: Volumetric 4-diamond supersonic Mach shock-cone ion thruster plume + throttle-reactive heat shimmer
        // local_uv.y: -1 = nozzle throat, +1 = tapered exhaust tail; local_uv.x: [-1..+1] cross-section
        float u = saturate(inp.local_uv.y * 0.5 + 0.5);
        float throttle_k = saturate((inten - 0.85) * 0.65);
        float taper = lerp(0.90, 0.09, pow(max(u, 0.0001), 0.84));
        float cross_n = abs(inp.local_uv.x) / max(taper, 0.05);
        if (cross_n > 1.38) discard;
        float cross_env = exp(-cross_n * cross_n * 3.1);
        float core_env = exp(-cross_n * cross_n * 15.5);
        float along = smoothstep(0.0, 0.065, u) * pow(max(1.0 - u, 0.0001), 1.24);
        // Authentic pinched diamond shock nodes (L1 diamond distance accentuates the classic Mach X-shock!)
        float dd1 = abs(u - 0.13) * 14.5 + cross_n * 2.4;
        float dd2 = abs(u - 0.29) * 13.5 + cross_n * 2.3;
        float dd3 = abs(u - 0.46) * 12.2 + cross_n * 2.2;
        float dd4 = abs(u - 0.64) * 10.8 + cross_n * 2.1;
        float d1 = exp(-dd1 * dd1 * 0.88);
        float d2 = exp(-dd2 * dd2 * 0.88) * 0.82;
        float d3 = exp(-dd3 * dd3 * 0.88) * 0.60;
        float d4 = exp(-dd4 * dd4 * 0.88) * 0.36;
        float mach_flick = 0.86 + 0.14 * sin(t * 28.0 + inp.seed_f * 6.283 + u * 8.0);
        float mach = (d1 + d2 + d3 + d4) * mach_flick * (0.92 + 0.34 * throttle_k);
        float throat = exp(-u * u * 40.0) * exp(-cross_n * cross_n * 5.2) * (1.05 + 0.30 * throttle_k);
        float shear = 0.82 + 0.18 * sin(u * 28.0 - t * 32.0 + inp.seed_f * 6.283) * cos(inp.local_uv.x * 5.5 + t * 16.0);
        float e = ((cross_env * 0.66 + core_env * 0.94) * along * shear + (mach * 1.12 + throat) * (1.0 - u * 0.52)) * inten;
        if (e < 0.006) discard;
        float heat_m = saturate((core_env * (1.0 - u * 0.56) + mach * 1.24 + throat) * 0.88);
        float3 hot = lerp(col, float3(0.98, 0.99, 1.0), heat_m);
        VfxPsOut o6 = make_vfx_out(clamp(hot * e, float3(0.0, 0.0, 0.0), float3(18.0, 18.0, 18.0)));
        // P15/P24: Throttle-reactive supersonic exhaust wake drives screen-space refractive heat-shimmer in post.hlsl
        o6.reactive = max(o6.reactive, saturate(cross_env * along * (0.86 + 0.28 * throttle_k)) * 0.92);
        return o6;
    } else if (kind == 7u) {
        // Expanding capital reactor plasma shockwave ring with turbulent inner edge + refractive heat wave
        float r2 = dot(inp.local_uv, inp.local_uv);
        if (r2 >= 1.0) discard;
        float r = sqrt(r2);
        float ang = atan2(inp.local_uv.y, inp.local_uv.x);
        float turb = vfx_noise(float2(ang * 4.5 + inp.seed_f * 11.0, r * 6.0 - t * 2.4));
        float ring_r = 0.78 + (turb - 0.5) * 0.09;
        float band = exp(-pow((r - ring_r) * 13.5, 2.0));
        float tail = smoothstep(ring_r, ring_r - 0.28, r) * smoothstep(ring_r + 0.06, ring_r - 0.04, r) * 0.42 * (0.6 + 0.4 * turb);
        float3 hdr = (col * (band * 1.15 + tail) + float3(1.0, 0.92, 0.78) * band * 0.55) * inten * smoothstep(1.0, 0.86, r);
        VfxPsOut o7 = make_vfx_out(clamp(hdr, float3(0.0, 0.0, 0.0), float3(22.0, 22.0, 22.0)));
        o7.reactive = max(o7.reactive, saturate((band + tail * 0.85) * 0.96) * 0.94);
        return o7;
    } else if (kind == 8u) {
        // P15: Pure screen-space refractive heat distortion shockwave / exhaust corona (minimal haze, high heat-warp signal)
        float r2 = dot(inp.local_uv, inp.local_uv);
        if (r2 >= 1.0) discard;
        float r = sqrt(r2);
        float band = exp(-pow((r - 0.76) * 8.5, 2.0)) * smoothstep(1.0, 0.84, r);
        if (band < 0.01) discard;
        VfxPsOut o8;
        o8.hdr = float4(col * (band * 0.045 * inten), 1.0);
        o8.mv = float2(0.0, 0.0);
        o8.reactive = saturate(band * 0.92);
        return o8;
    } else if (kind == 9u) {
        // D1: Stretched Cronau Hyperspace Arrival Doppler Starline Streak (local_uv.y: -1 aft .. +1 leading tip)
        float u = saturate(inp.local_uv.y * 0.5 + 0.5);
        float taper = lerp(0.18, 0.80, pow(max(u, 0.0001), 0.85)) * (1.0 - smoothstep(0.84, 1.0, u));
        float lat = abs(inp.local_uv.x) / max(taper, 0.06);
        if (lat > 1.35) discard;
        float core = exp(-lat * lat * 13.5) * smoothstep(0.0, 0.14, u) * (1.0 - smoothstep(0.89, 1.0, u));
        float halo = exp(-lat * lat * 2.6) * smoothstep(0.0, 0.24, u) * (1.0 - smoothstep(0.78, 1.0, u));
        float head = exp(-pow(u - 0.87, 2.0) * 68.0) * exp(-lat * lat * 4.2);
        float3 doppler = lerp(col * float3(0.68, 0.78, 1.28), float3(0.72, 0.95, 1.18), smoothstep(0.25, 0.92, u));
        float3 hdr = (doppler * (halo * 0.95 + core * 0.75) + float3(0.96, 0.99, 1.0) * (core * 1.32 + head * 1.55)) * inten;
        VfxPsOut o9 = make_vfx_out(clamp(hdr, float3(0.0, 0.0, 0.0), float3(22.0, 22.0, 22.0)));
        o9.reactive = max(o9.reactive, saturate((core + head) * 0.92));
        return o9;
    } else if (kind == 10u) {
        // D1: Ejecting Escape Pod (glinting rescue capsule nose + flickering retro-thruster tail + blinking distress strobe)
        float pod_y = (inp.local_uv.y - 0.46) * 3.6;
        float pod_x = inp.local_uv.x * 5.2;
        float pod_r = length(float2(pod_x, pod_y));
        float hull_m = 1.0 - smoothstep(0.65, 1.0, pod_r);
        float hull_s = 0.65 + 0.35 * saturate(-pod_x * 0.6 + 0.4);
        float3 hull_c = float3(0.82, 0.86, 0.92) * hull_s * hull_m * 1.25;
        float trail_u = saturate((0.36 - inp.local_uv.y) / 1.36);
        float in_trail = (1.0 - smoothstep(0.30, 0.42, inp.local_uv.y)) * smoothstep(-1.0, -0.78, inp.local_uv.y);
        float trail_lat = abs(inp.local_uv.x) / max(0.06, lerp(0.24, 0.07, trail_u));
        float flicker = 0.78 + 0.22 * sin(t * 42.0 + inp.seed_f * 19.0 + trail_u * 14.0);
        float thruster = exp(-trail_lat * trail_lat * 5.5) * pow(max(1.0 - trail_u, 0.0001), 1.35) * in_trail * flicker;
        float3 thrust_c = lerp(col, float3(1.0, 0.96, 0.88), exp(-trail_u * 4.5) * 0.75) * (thruster * 1.55);
        float strobe_on = smoothstep(0.65, 0.98, sin(t * 7.5 + inp.seed_f * 13.0));
        float strobe = exp(-pod_r * pod_r * 12.0) * strobe_on * 1.65;
        float3 hdr = (hull_c + thrust_c + float3(1.0, 0.82, 0.44) * strobe) * inten;
        if (max(hdr.r, max(hdr.g, hdr.b)) < 0.004) discard;
        return make_vfx_out(clamp(hdr, float3(0.0, 0.0, 0.0), float3(18.0, 18.0, 18.0)));
    } else {
        float r2 = dot(inp.local_uv, inp.local_uv);
        if (r2 >= 1.0) discard;
        float fall = pow(max(1.0 - r2, 0.0), 2.2);
        float core = exp(-r2 * 8.5);
        float3 hdr = (col * fall * 1.2 + float3(1.0, 0.96, 0.86) * core * 0.9) * inten;
        return make_vfx_out(safe_hdr3(hdr, 32.0));
    }
}
