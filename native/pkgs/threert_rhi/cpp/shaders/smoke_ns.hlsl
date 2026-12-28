// D4: Real-Time 3D Eulerian Navier-Stokes Volumetric Fluid Smoke Compute Solver (SM 6.6)
// Dual-compiled via DXC to DXIL (DX12) and Vulkan 1.3 SPIR-V.
// Grid: 32x32x32 incompressible velocity + vorticity confinement + 4-iter Jacobi pressure projection
//       + Beer-Lambert raymarched HDR composite lit by sun, Kelvin blackbody embers & combat lights.
// Supports both Land Buoyant Plumes (+Y updraft + wind shear) & Space Zero-G Swirling Breakup Clouds!
#include "common.hlsli"

static const uint SMOKE_DIM = 32u;
static const float SMOKE_INV_DIM = 1.0 / 32.0;

cbuffer SceneCB : register(b0) {
    SceneParams scene;
};

struct SmokePush {
    float4 domain_center_half; // xyz = world center of 3D grid, w = half-extent (world units)
    float4 emitter_pos_rad;    // xyz = active combustion/breakup world pos, w = emitter radius
    float4 sim_params;         // x = dt_sec, y = mode_zero_g (1=Space, 0=Land), z = emitter_power, w = reset_flag
    float4 shift_and_gain;     // xyz = UVW shift (prev_center - curr_center) / (2*half), w = composite_gain
};
#ifdef __spirv__
[[vk::push_constant]] SmokePush smoke_p;
#else
ConstantBuffer<SmokePush> smoke_p : register(b1);
#endif

Texture3D<float4>            vel_in           : register(t0);
Texture3D<float4>            den_in           : register(t1);
Texture3D<float>             div_in           : register(t2);
Texture3D<float>             pres_in          : register(t3);
Texture2D<float>             linear_depth_tex : register(t4);
StructuredBuffer<PointLight> lights_buf       : register(t5);
SamplerState                 lin_samp         : register(s0);

RWTexture3D<float4>          vel_out          : register(u0);
RWTexture3D<float4>          den_out          : register(u1);
RWTexture3D<float>           div_out          : register(u2);
RWTexture3D<float>           pres_out         : register(u3);
RWTexture2D<float4>          hdr_uav          : register(u4);

float ns_h31(float3 p) {
    p = frac(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return frac((p.x + p.y) * p.z);
}

float ns_noise3(float3 p) {
    float3 i = floor(p);
    float3 f = frac(p);
    f = f * f * (3.0 - 2.0 * f);
    float n00 = lerp(ns_h31(i), ns_h31(i + float3(1.0, 0.0, 0.0)), f.x);
    float n10 = lerp(ns_h31(i + float3(0.0, 1.0, 0.0)), ns_h31(i + float3(1.0, 1.0, 0.0)), f.x);
    float n01 = lerp(ns_h31(i + float3(0.0, 0.0, 1.0)), ns_h31(i + float3(1.0, 0.0, 1.0)), f.x);
    float n11 = lerp(ns_h31(i + float3(0.0, 1.0, 1.0)), ns_h31(i + float3(1.0, 1.0, 1.0)), f.x);
    return lerp(lerp(n00, n10, f.y), lerp(n01, n11, f.y), f.z);
}

float3 ns_curl_at(int3 c) {
    int3 cl = int3(max(c.x - 1, 0), c.y, c.z);
    int3 cr = int3(min(c.x + 1, int(SMOKE_DIM) - 1), c.y, c.z);
    int3 cd = int3(c.x, max(c.y - 1, 0), c.z);
    int3 cu = int3(c.x, min(c.y + 1, int(SMOKE_DIM) - 1), c.z);
    int3 cb = int3(c.x, c.y, max(c.z - 1, 0));
    int3 cf = int3(c.x, c.y, min(c.z + 1, int(SMOKE_DIM) - 1));
    float3 vL = vel_in.Load(int4(cl, 0)).xyz;
    float3 vR = vel_in.Load(int4(cr, 0)).xyz;
    float3 vD = vel_in.Load(int4(cd, 0)).xyz;
    float3 vU = vel_in.Load(int4(cu, 0)).xyz;
    float3 vB = vel_in.Load(int4(cb, 0)).xyz;
    float3 vF = vel_in.Load(int4(cf, 0)).xyz;
    return 0.5 * float3(
        (vU.z - vD.z) - (vF.y - vB.y),
        (vF.x - vB.x) - (vR.z - vL.z),
        (vR.y - vL.y) - (vU.x - vD.x)
    );
}

// ----------------------------------------------------------------------------
// Pass 1: Semi-Lagrangian Advection + Vorticity Confinement + Buoyancy / Zero-G Swirl + Injection
// ----------------------------------------------------------------------------
[numthreads(4, 4, 4)]
void cs_smoke_advect(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= SMOKE_DIM || gid.y >= SMOKE_DIM || gid.z >= SMOKE_DIM) return;
    if (smoke_p.sim_params.w > 0.5) {
        vel_out[gid] = float4(0.0, 0.0, 0.0, 0.0);
        den_out[gid] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    int3 ic = int3(gid);
    float3 uvw = (float3(gid) + 0.5) * SMOKE_INV_DIM;
    float dt = clamp(smoke_p.sim_params.x, 0.004, 0.05);
    float half_ext = max(smoke_p.domain_center_half.w, 8.0);
    float inv_span = 0.5 / half_ext;
    bool zero_g = (smoke_p.sim_params.y > 0.5);

    // Semi-Lagrangian back-trace in normalized [0..1] grid coordinates with smooth domain-tracking shift
    float3 cur_vel = vel_in.Load(int4(ic, 0)).xyz;
    float3 prev_uvw = uvw - cur_vel * (dt * inv_span) + smoke_p.shift_and_gain.xyz;
    float in_box = (all(prev_uvw > float3(0.02, 0.02, 0.02)) && all(prev_uvw < float3(0.98, 0.98, 0.98))) ? 1.0 : 0.0;

    float4 adv_vel = vel_in.SampleLevel(lin_samp, saturate(prev_uvw), 0.0) * in_box;
    float4 adv_den = den_in.SampleLevel(lin_samp, saturate(prev_uvw), 0.0) * in_box;

    // Vorticity confinement keeps swirling billows razor-sharp instead of washing out numerically!
    float3 curl_c = ns_curl_at(ic);
    float wL = length(ns_curl_at(int3(max(ic.x - 1, 0), ic.y, ic.z)));
    float wR = length(ns_curl_at(int3(min(ic.x + 1, int(SMOKE_DIM) - 1), ic.y, ic.z)));
    float wD = length(ns_curl_at(int3(ic.x, max(ic.y - 1, 0), ic.z)));
    float wU = length(ns_curl_at(int3(ic.x, min(ic.y + 1, int(SMOKE_DIM) - 1), ic.z)));
    float wB = length(ns_curl_at(int3(ic.x, ic.y, max(ic.z - 1, 0))));
    float wF = length(ns_curl_at(int3(ic.x, ic.y, min(ic.z + 1, int(SMOKE_DIM) - 1))));
    float3 grad_w = float3(wR - wL, wU - wD, wF - wB);
    float gl = length(grad_w);
    float3 vort_f = (gl > 1e-4) ? (cross(grad_w / gl, curl_c) * (zero_g ? 4.2 : 3.6)) : float3(0.0, 0.0, 0.0);

    float3 vel = adv_vel.xyz + vort_f * dt;
    float dens = adv_den.x;
    float heat = adv_den.y;

    float3 world_p = smoke_p.domain_center_half.xyz + (uvw * 2.0 - 1.0) * half_ext;
    float t = scene.time_sec;

    // Physical forcing: Buoyant thermal updraft + breeze on Land; Zero-G helical expansion in Space!
    if (zero_g) {
        float3 from_c = world_p - smoke_p.emitter_pos_rad.xyz;
        float dist_c = max(length(from_c), 1.0);
        float3 rad_dir = from_c / dist_c;
        float3 swirl_dir = normalize(cross(rad_dir, float3(0.24, 0.92, 0.30)) + float3(1e-4, 0.0, 0.0));
        vel += (rad_dir * (heat * 6.5) + swirl_dir * (dens * 3.8)) * dt;
    } else {
        float3 wind_f = float3(3.2 + 1.4 * sin(t * 0.45), heat * 18.5 + dens * 4.2, 1.8 * cos(t * 0.35));
        vel += wind_f * dt;
        // Soft ground containment near bottom boundary
        if (uvw.y < 0.10) {
            vel.y = max(vel.y, 0.0);
        }
    }

    // Continuous turbulent combustion + oily smoke injection around active fire/explosion/breakup emitter
    float em_pow = smoke_p.sim_params.z;
    if (em_pow > 0.02) {
        float3 d_em = world_p - smoke_p.emitter_pos_rad.xyz;
        float em_r = max(smoke_p.emitter_pos_rad.w, half_ext * 0.14);
        float dist_n = length(d_em) / em_r;
        if (dist_n < 1.35) {
            float turb = ns_noise3(world_p * (3.2 / max(em_r, 4.0)) + float3(t * 1.4, -t * 2.1, t * 1.1));
            float mask = smoothstep(1.32, 0.15, dist_n + (turb - 0.5) * 0.42);
            float inj = mask * saturate(em_pow) * dt * 4.8;
            dens = saturate(dens + inj * (0.75 + 0.50 * turb));
            heat = saturate(heat + inj * (1.10 * smoothstep(0.95, 0.05, dist_n)));
            float3 burst_dir = (length(d_em) > 0.1) ? normalize(d_em) : float3(0.0, 1.0, 0.0);
            float3 impulse = zero_g
                ? (burst_dir * (14.0 + 10.0 * turb))
                : float3((turb - 0.5) * 10.0, 14.0 + 12.0 * turb, (ns_h31(world_p) - 0.5) * 10.0);
            vel += impulse * (mask * saturate(em_pow) * dt * 2.4);
        }
    }

    // Smooth boundary damping & physical dissipation
    float3 border_d = min(uvw, 1.0 - uvw);
    float b_fade = smoothstep(0.0, 0.09, min(border_d.x, min(border_d.y, border_d.z)));
    vel = clamp(vel * exp(-dt * 0.55), float3(-64.0, -64.0, -64.0), float3(64.0, 64.0, 64.0)) * b_fade;
    dens *= exp(-dt * (zero_g ? 0.52 : 0.44)) * b_fade;
    heat *= exp(-dt * 1.85) * b_fade;

    vel_out[gid] = float4(vel, 0.0);
    den_out[gid] = float4(dens, heat, saturate(length(curl_c) * 0.25), 0.0);
}

// ----------------------------------------------------------------------------
// Pass 2: Velocity Divergence + Pressure Clear
// ----------------------------------------------------------------------------
[numthreads(4, 4, 4)]
void cs_smoke_divergence(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= SMOKE_DIM || gid.y >= SMOKE_DIM || gid.z >= SMOKE_DIM) return;
    int3 ic = int3(gid);
    float uL = vel_in.Load(int4(max(ic.x - 1, 0), ic.y, ic.z, 0)).x;
    float uR = vel_in.Load(int4(min(ic.x + 1, int(SMOKE_DIM) - 1), ic.y, ic.z, 0)).x;
    float vD = vel_in.Load(int4(ic.x, max(ic.y - 1, 0), ic.z, 0)).y;
    float vU = vel_in.Load(int4(ic.x, min(ic.y + 1, int(SMOKE_DIM) - 1), ic.z, 0)).y;
    float wB = vel_in.Load(int4(ic.x, ic.y, max(ic.z - 1, 0), 0)).z;
    float wF = vel_in.Load(int4(ic.x, ic.y, min(ic.z + 1, int(SMOKE_DIM) - 1), 0)).z;
    div_out[gid] = 0.5 * ((uR - uL) + (vU - vD) + (wF - wB));
    pres_out[gid] = 0.0;
}

// ----------------------------------------------------------------------------
// Pass 3: Jacobi Pressure Solver (Incompressible Poisson Relaxation)
// ----------------------------------------------------------------------------
[numthreads(4, 4, 4)]
void cs_smoke_jacobi(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= SMOKE_DIM || gid.y >= SMOKE_DIM || gid.z >= SMOKE_DIM) return;
    int3 ic = int3(gid);
    float pL = pres_in.Load(int4(max(ic.x - 1, 0), ic.y, ic.z, 0));
    float pR = pres_in.Load(int4(min(ic.x + 1, int(SMOKE_DIM) - 1), ic.y, ic.z, 0));
    float pD = pres_in.Load(int4(ic.x, max(ic.y - 1, 0), ic.z, 0));
    float pU = pres_in.Load(int4(ic.x, min(ic.y + 1, int(SMOKE_DIM) - 1), ic.z, 0));
    float pB = pres_in.Load(int4(ic.x, ic.y, max(ic.z - 1, 0), 0));
    float pF = pres_in.Load(int4(ic.x, ic.y, min(ic.z + 1, int(SMOKE_DIM) - 1), 0));
    float dv = div_in.Load(int4(ic, 0));
    pres_out[gid] = (pL + pR + pD + pU + pB + pF - dv) * (1.0 / 6.0);
}

// ----------------------------------------------------------------------------
// Pass 4: Divergence-Free Velocity Projection (u = u* - grad(p))
// ----------------------------------------------------------------------------
[numthreads(4, 4, 4)]
void cs_smoke_project(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= SMOKE_DIM || gid.y >= SMOKE_DIM || gid.z >= SMOKE_DIM) return;
    int3 ic = int3(gid);
    float pL = pres_in.Load(int4(max(ic.x - 1, 0), ic.y, ic.z, 0));
    float pR = pres_in.Load(int4(min(ic.x + 1, int(SMOKE_DIM) - 1), ic.y, ic.z, 0));
    float pD = pres_in.Load(int4(ic.x, max(ic.y - 1, 0), ic.z, 0));
    float pU = pres_in.Load(int4(ic.x, min(ic.y + 1, int(SMOKE_DIM) - 1), ic.z, 0));
    float pB = pres_in.Load(int4(ic.x, ic.y, max(ic.z - 1, 0), 0));
    float pF = pres_in.Load(int4(ic.x, ic.y, min(ic.z + 1, int(SMOKE_DIM) - 1), 0));
    float4 v = vel_in.Load(int4(ic, 0));
    v.xyz -= 0.5 * float3(pR - pL, pU - pD, pF - pB);
    vel_out[gid] = v;
}

// ----------------------------------------------------------------------------
// Pass 5: Depth-Aware Raymarched Volumetric Fluid Smoke Composite into HDR Target
// ----------------------------------------------------------------------------
float3 ns_kelvin_ember(float h) {
    float3 c = lerp(float3(0.45, 0.04, 0.005), float3(1.65, 0.36, 0.03), smoothstep(0.05, 0.42, h));
    c = lerp(c, float3(2.45, 1.35, 0.28), smoothstep(0.40, 0.80, h));
    return lerp(c, float3(3.10, 2.75, 2.15), smoothstep(0.78, 1.15, h));
}

[numthreads(8, 8, 1)]
void cs_smoke_composite(uint3 gid : SV_DispatchThreadID) {
    uint w, h;
    hdr_uav.GetDimensions(w, h);
    if (gid.x >= w || gid.y >= h) return;

    float gain = smoke_p.shift_and_gain.w;
    if (gain <= 0.01) return;

    float2 uv = (float2(gid.xy) + 0.5) / float2(float(w), float(h));
    float4 p_far4 = mul_col(scene.inv_view_proj, float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1.0, 1.0));
    float3 ro = scene.cam_pos.xyz;
    float3 rd = normalize(p_far4.xyz / max(abs(p_far4.w), 1e-6) - ro);

    float3 box_c = smoke_p.domain_center_half.xyz;
    float half_e = max(smoke_p.domain_center_half.w, 8.0);
    float3 bmin = box_c - float3(half_e, half_e, half_e);
    float3 bmax = box_c + float3(half_e, half_e, half_e);

    float3 safe_rd = float3(
        (abs(rd.x) > 1e-5) ? rd.x : 1e-5,
        (abs(rd.y) > 1e-5) ? rd.y : 1e-5,
        (abs(rd.z) > 1e-5) ? rd.z : 1e-5
    );
    float3 inv_rd = 1.0 / safe_rd;
    float3 t0 = (bmin - ro) * inv_rd;
    float3 t1 = (bmax - ro) * inv_rd;
    float3 tmin3 = min(t0, t1);
    float3 tmax3 = max(t0, t1);
    float t_enter = max(max(tmin3.x, tmin3.y), max(tmin3.z, 0.25));
    float t_exit = min(min(tmax3.x, tmax3.y), tmax3.z);
    if (t_exit <= t_enter) return;

    // Occlude fluid smoke cleanly behind opaque warships, terrain & AT-ATs!
    float4 pc_far4 = mul_col(scene.inv_view_proj, float4(0.0, 0.0, 1.0, 1.0));
    float3 cam_fwd = normalize(pc_far4.xyz / max(abs(pc_far4.w), 1e-6) - ro);
    float lin_d = linear_depth_tex.SampleLevel(lin_samp, uv, 0.0);
    float ray_depth = lin_d / max(dot(rd, cam_fwd), 0.12);
    t_exit = min(t_exit, ray_depth);
    if (t_exit <= t_enter) return;

    const uint STEPS = 20u;
    float march_len = t_exit - t_enter;
    float dt = march_len / float(STEPS);
    float ign = frac(52.9829189 * frac(dot(float2(gid.xy) + float2(scene.time_sec * 13.0, scene.time_sec * 29.0), float2(0.06711056, 0.00583715))));
    float3 sun_dir = normalize(scene.sun_dir_intensity.xyz);
    float sun_int = clamp(scene.sun_dir_intensity.w, 0.4, 3.2);
    bool zero_g = (smoke_p.sim_params.y > 0.5);
    float mu = dot(rd, sun_dir);
    float phase = lerp(0.32, 1.35, pow(saturate(mu * 0.5 + 0.5), 2.8));
    float inv_span = 0.5 / half_e;
    uint max_lgt = min(scene.light_count, 16u);

    float3 acc = float3(0.0, 0.0, 0.0);
    float trans = 1.0;

    for (uint s = 0u; s < STEPS; ++s) {
        float tc = t_enter + (float(s) + ign) * dt;
        float3 wp = ro + rd * tc;
        float3 uvw = (wp - bmin) * inv_span;
        float3 bd = min(uvw, 1.0 - uvw);
        float edge_m = smoothstep(0.0, 0.12, min(bd.x, min(bd.y, bd.z)));
        if (edge_m <= 0.01) continue;

        float4 sd = den_in.SampleLevel(lin_samp, uvw, 0.0);
        float d = sd.x * edge_m;
        float h_v = sd.y * edge_m;
        if (d > 0.008 || h_v > 0.015) {
            // Subtle high-frequency 3D detail billow modulation so close-up smoke looks ultra-crisp
            float detail = 0.72 + 0.48 * ns_noise3(wp * (4.8 * inv_span) + float3(scene.time_sec * 0.4, -scene.time_sec * 0.6, 0.0));
            float dens = d * detail * gain;
            float sh_d = den_in.SampleLevel(lin_samp, saturate(uvw + sun_dir * 0.14), 0.0).x;
            float sun_tr = exp(-sh_d * 2.8);

            // Base oily combat smoke albedo (darker charcoal soot on Land, ionized dusk grey in Space)
            float3 soot_col = zero_g ? float3(0.14, 0.15, 0.18) : float3(0.11, 0.105, 0.10);
            float3 amb_col = zero_g ? float3(0.05, 0.07, 0.11) : float3(0.16, 0.19, 0.23);
            float3 lit = soot_col * (amb_col + float3(1.0, 0.94, 0.84) * (sun_int * 0.55 * sun_tr * phase));

            // Dynamic combat illumination from nearby laser bolts & blasts!
            float3 dyn_l = float3(0.0, 0.0, 0.0);
            for (uint li = 0u; li < max_lgt; ++li) {
                PointLight L = lights_buf[li];
                if (L.color_intensity.w <= 0.05 || L.pos_radius.w <= 1.0) continue;
                float3 lv = L.pos_radius.xyz - wp;
                float d2 = dot(lv, lv);
                float r2 = L.pos_radius.w * L.pos_radius.w;
                if (d2 < r2) {
                    float att = (1.0 - d2 / r2);
                    dyn_l += L.color_intensity.xyz * (att * att * min(L.color_intensity.w, 12.0) * 0.06);
                }
            }
            lit += soot_col * dyn_l;
            // Internal incandescent Kelvin combustion glow illuminating smoke billows from inside
            float3 fire_em = ns_kelvin_ember(h_v * 1.15) * (h_v * 1.65 * (0.45 + 0.55 * detail));

            float sigma = dens * (dt * inv_span * 11.5);
            float step_a = 1.0 - exp(-sigma);
            acc += trans * (lit * step_a + fire_em * (dt * inv_span * 4.5));
            trans *= (1.0 - step_a);
            if (trans < 0.04) break;
        }
    }

    if (trans < 0.996 || max(acc.r, max(acc.g, acc.b)) > 0.002) {
        float4 dst = hdr_uav[gid.xy];
        hdr_uav[gid.xy] = float4(safe_hdr3(dst.rgb * trans + acc, 48.0), dst.a);
    }
}
