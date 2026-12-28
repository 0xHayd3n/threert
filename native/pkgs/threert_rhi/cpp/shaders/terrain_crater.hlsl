// Phase 7.3: GPU-Displaced Real-Time Deformable Battlefield Crater & Footfall Map (1024x1024 RGBA16F)
// Channels: R = delta_height (world Y), G = dH/dX slope, B = dH/dZ slope, A = blast scorch/char [0..1]
// Dual-compiled via DXC (-WX -O3) to DXIL and Vulkan 1.3 SPIR-V.
#include "common.hlsli"

struct TerrainCraterStamp {
    float world_x;
    float world_z;
    float radius;
    float depth;
    float lip_height;
    float scorch;
    uint  flags; // bit0=blast_crater, bit1=footfall_print
    uint  pad0;
};

struct CraterPush {
    float4 bounds; // x = world_min_x, y = world_min_z, z = world_span, w = tex_res (1024)
    uint4  meta;   // x = stamp_count, y = reset_flag, z = pad0, w = pad1
};

#ifdef __spirv__
[[vk::push_constant]] CraterPush push;
#else
ConstantBuffer<CraterPush> push : register(b0);
#endif

Texture2D<float4>                     prev_crater_tex : register(t0);
StructuredBuffer<TerrainCraterStamp>  crater_batch    : register(t1);
RWTexture2D<float4>                   out_crater_tex  : register(u0);

float crater_h21(float2 p) {
    return frac(sin(dot(p, float2(127.1, 311.7))) * 43758.5453123);
}

[numthreads(8, 8, 1)]
void cs_crater_stamp(uint3 dtid : SV_DispatchThreadID) {
    uint res = uint(max(push.bounds.w, 64.0) + 0.5);
    if (dtid.x >= res || dtid.y >= res) return;

    float4 cur = (push.meta.y != 0u) ? float4(0.0, 0.0, 0.0, 0.0) : prev_crater_tex.Load(int3(int2(dtid.xy), 0));
    uint count = min(push.meta.x, 64u);
    if (count == 0u) {
        out_crater_tex[dtid.xy] = cur;
        return;
    }

    float2 uv = (float2(dtid.xy) + 0.5) / float(res);
    float2 wp = push.bounds.xy + uv * push.bounds.z;

    float dh = cur.r;
    float gx = cur.g;
    float gz = cur.b;
    float sc = cur.a;

    for (uint i = 0u; i < count; ++i) {
        TerrainCraterStamp c = crater_batch[i];
        float r = max(c.radius, 0.25);
        float lip_outer = r * 1.36;
        float2 d = wp - float2(c.world_x, c.world_z);
        float dist2 = dot(d, d);
        if (dist2 >= lip_outer * lip_outer) continue;

        float dist = sqrt(max(dist2, 1e-6));
        float ang = atan2(d.y, d.x);
        // Subtle organic crater edge irregularity (kept small so gameplay height stays exact inside the bowl)
        float jagged = 1.0 + (sin(ang * 5.0 + c.world_x * 0.37) * 0.055 + cos(ang * 9.0 - c.world_z * 0.29) * 0.035);
        float r_eff = r * jagged;
        float lip_eff = lip_outer * jagged;

        if (dist < r_eff) {
            // Smooth parabolic excavation bowl matching Jolt HeightField & terrain-craters.js
            float t = dist / max(r_eff, 0.1);
            float bowl = 1.0 - t * t;
            float add_dh = -c.depth * bowl;
            // Diminishing returns on deeply overlapping craters prevent infinite pits
            float cap_scale = saturate(1.0 - max(-dh, 0.0) / 10.5);
            dh += add_dh * max(cap_scale, 0.18);

            // Analytic radial slope dH/dX, dH/dZ pointing outward up the crater wall
            float slope_mag = (2.0 * c.depth * t) / max(r_eff, 0.25);
            float2 dir = d / max(dist, 0.05);
            gx += dir.x * slope_mag * 0.65;
            gz += dir.y * slope_mag * 0.65;

            if (c.scorch > 0.005) {
                float s_w = smoothstep(1.08, 0.08, t) * c.scorch;
                float grit = 0.86 + 0.14 * crater_h21(floor(wp * 0.5));
                sc = max(sc, saturate(s_w * grit));
            }
        } else if (dist < lip_eff && c.lip_height > 0.005) {
            // Raised earthen crater rim lip
            float rt = saturate((dist - r_eff) / max(lip_eff - r_eff, 0.1));
            float lip = sin(rt * 3.14159265);
            float lip_dh = c.lip_height * lip;
            dh += lip_dh * saturate(1.0 - max(dh, 0.0) / 3.5);

            float d_lip = cos(rt * 3.14159265) * 3.14159265 * (c.lip_height / max(lip_eff - r_eff, 0.1));
            float2 dir = d / max(dist, 0.05);
            gx += dir.x * d_lip * 0.55;
            gz += dir.y * d_lip * 0.55;

            if (c.scorch > 0.005) {
                sc = max(sc, saturate(lip * c.scorch * 0.42));
            }
        }
    }

    dh = clamp(dh, -12.0, 4.0);
    gx = clamp(gx, -2.5, 2.5);
    gz = clamp(gz, -2.5, 2.5);
    sc = saturate(sc);
    out_crater_tex[dtid.xy] = float4(dh, gx, gz, sc);
}
