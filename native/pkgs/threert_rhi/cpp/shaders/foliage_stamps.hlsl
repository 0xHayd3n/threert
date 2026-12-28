// GPU-Driven Reactive Biome Foliage & Persistent Battlefield Stamp Map (512x512 RGBA16F)
// Channels:
//   R, G = springy horizontal bend vector (world XZ) from hovercraft wash, treads, & shockwaves
//   B    = persistent crush/trample depth [0..1] (decays slowly so heavy walkers leave flattened trails)
//   A    = permanent blast/crater scorch & char mask [0..1]
// Dual-compiled via DXC (-WX -O3) to DXIL (cs_6_6) and Vulkan 1.3 SPIR-V.
#include "common.hlsli"

struct FoliageStampRaw {
    float world_x;
    float world_z;
    float radius;
    uint  kind;     // 0=hover, 1=foot_tread, 2=blast, 3=crater_char
    float dir_x;
    float dir_z;
    float strength; // [0..2]
    float char_amt; // [0..1]
};

struct FoliageStampPush {
    float4 world_bounds; // x = min_x, y = min_z, z = span, w = dt_sec
    uint4  meta;         // x = stamp_count, y = reset_flag, z = map_res, w = pad
};

#ifdef __spirv__
[[vk::push_constant]] FoliageStampPush fs_push;
#else
ConstantBuffer<FoliageStampPush> fs_push : register(b0);
#endif

Texture2D<float4>                 prev_stamp_tex : register(t0);
StructuredBuffer<FoliageStampRaw> stamps_buf     : register(t1);
RWTexture2D<float4>               out_stamp_tex  : register(u0);

[numthreads(8, 8, 1)]
void cs_foliage_stamp_update(uint3 dtid : SV_DispatchThreadID) {
    uint res = max(fs_push.meta.z, 1u);
    if (dtid.x >= res || dtid.y >= res) return;

    float4 prev = (fs_push.meta.y != 0u)
        ? float4(0.0, 0.0, 0.0, 0.0)
        : prev_stamp_tex.Load(int3(int2(dtid.xy), 0));

    float dt = clamp(fs_push.world_bounds.w, 0.001, 0.10);
    // Elastic spring return for bend (RG), slow recovery for flattened trails (B), permanent scorch (A)
    float2 bend  = prev.xy * exp(-dt * 1.45);
    float  crush = prev.z  * exp(-dt * 0.14);
    float  char_m = prev.w;

    float2 uv = (float2(dtid.xy) + 0.5) / float(res);
    float2 world_xz = fs_push.world_bounds.xy + uv * max(fs_push.world_bounds.z, 1.0);

    uint count = min(fs_push.meta.x, 256u);
    for (uint i = 0u; i < count; ++i) {
        FoliageStampRaw s = stamps_buf[i];
        float r = max(s.radius, 0.5);
        float2 dv = world_xz - float2(s.world_x, s.world_z);
        float d2 = dot(dv, dv);
        if (d2 >= r * r) continue;

        float d = sqrt(max(d2, 0.01));
        float fall = saturate(1.0 - d / r);
        float str = clamp(s.strength, 0.05, 4.0);
        uint kind = s.kind;
        float ca = saturate(s.char_amt);

        float2 radial = dv / d;
        float2 sdir = float2(s.dir_x, s.dir_z);
        float dir_l2 = dot(sdir, sdir);
        float2 push_dir = (dir_l2 > 0.04) ? normalize(lerp(radial, sdir * rsqrt(dir_l2), 0.55)) : radial;

        if (kind == 0u) {
            // Hovercraft / repulsorlift downwash: strong outward radial bend + gentle temporary depression
            float w = pow(fall, 1.25) * str;
            bend += push_dir * (w * 1.45);
            crush = max(crush, fall * 0.35 * saturate(str));
        } else if (kind == 1u) {
            // Heavy walker footstep / tracked vehicle tread: directional bend + persistent trampled trail
            float w = pow(fall, 1.15) * str;
            bend += push_dir * (w * 1.15);
            crush = max(crush, smoothstep(0.05, 0.78, fall) * clamp(0.65 * str, 0.0, 0.96));
        } else if (kind == 2u) {
            // Concussive weapon blast / explosion shockwave: radial flatten + scorch tint
            float w = pow(fall, 1.05) * str;
            bend += radial * (w * 2.10);
            crush = max(crush, smoothstep(0.04, 0.65, fall) * 0.92);
            char_m = max(char_m, smoothstep(0.18, 0.85, fall) * max(ca, clamp(0.75 * str, 0.0, 1.0)));
        } else {
            // Permanent impact crater / burn scar: deep flatten + permanent dark charring
            float w = smoothstep(0.02, 0.72, fall) * str;
            bend += radial * (w * 1.65);
            crush = max(crush, saturate(w * 0.98));
            char_m = max(char_m, smoothstep(0.06, 0.68, fall) * max(ca, clamp(0.95 * str, 0.0, 1.0)));
        }
    }

    float bl = length(bend);
    if (bl > 2.5) {
        bend *= (2.5 / bl);
    }
    out_stamp_tex[dtid.xy] = float4(bend, saturate(crush), saturate(char_m));
}
