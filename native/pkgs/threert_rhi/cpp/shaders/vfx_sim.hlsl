// Phase 5.3: 1M-Particle GPU Compute VFX & Ribbon Simulator + Indirect Draw
// Simulates up to 1,048,576 GPU-resident particles with PCG32 spawning, drag, gravity,
// screen-space linear-depth + G-buffer normal collision bounce, frustum compaction,
// and zero-CPU-readback DrawInstancedIndirect additive HDR rendering.
#include "common.hlsli"

cbuffer SceneCB : register(b0) {
    SceneParams scene;
};

struct GpuVfxParams {
    uint  emitter_count;
    uint  max_particles;
    uint  active_sim_count;
    uint  frame_seed;
    float dt_sec;
    float time_sec;
    float gravity_y;
    uint  reset_flag;
};

cbuffer GpuVfxCB : register(b1) {
    GpuVfxParams vfx_p;
};

struct GpuVfxEmitter {
    float4 pos_rad;    // xyz = world pos, w = spawn radius
    float4 vel_spread; // xyz = base velocity, w = spread speed
    float4 color_int;  // rgb = linear color, w = HDR intensity
    float4 size_life;  // x = start_size, y = end_size, z = life_sec, w = drag
    uint   kind;       // 0=wake, 1=sparks, 2=embers, 3=weather, 4=dust, 5=ribbon
    uint   burst_count;
    uint   flags;      // bit0=depth_collide, bit1=gravity, bit2=velocity_stretch
    uint   seed;
};

struct GpuParticle {
    float4 pos_age;    // xyz = world pos, w = age_sec
    float4 vel_life;   // xyz = velocity, w = life_sec (<=0 = dead)
    float4 color_int;  // rgb = color, w = HDR intensity
    float4 size_misc;  // x = start_size, y = end_size, z = drag, w = asfloat(kind | (flags << 8))
};

struct GpuDrawArgs {
    uint vertex_count;
    uint instance_count;
    uint start_vertex;
    uint start_instance;
};

// Emit / Sim SRVs + UAVs
StructuredBuffer<GpuVfxEmitter>   emitters_buf   : register(t0);
Texture2D<float>                  linear_depth   : register(t1);
Texture2D<float4>                 gbuf_nrm       : register(t2);
StructuredBuffer<GpuParticle>     particles_srv  : register(t3);
StructuredBuffer<uint>            alive_idx_srv  : register(t4);

RWStructuredBuffer<GpuParticle>   particles_uav  : register(u0);
RWStructuredBuffer<uint>          alive_idx_uav  : register(u1);
RWStructuredBuffer<uint>          counters_uav   : register(u2); // [0] = ring cursor
RWStructuredBuffer<GpuDrawArgs>   draw_args_uav  : register(u3);

uint pcg_step(inout uint state) {
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float pcg_f01(inout uint state) {
    return float(pcg_step(state) & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

float3 pcg_sphere_dir(inout uint state) {
    float z = pcg_f01(state) * 2.0 - 1.0;
    float a = pcg_f01(state) * 6.2831853;
    float r = sqrt(max(1.0 - z * z, 0.0));
    return float3(r * cos(a), z, r * sin(a));
}

// ============================================================================
// Pass A: GPU Emitter Spawn (1 threadgroup of 64 threads per active emitter)
// ============================================================================
[numthreads(64, 1, 1)]
void cs_gpu_vfx_emit(uint3 gid : SV_GroupID, uint gtid : SV_GroupIndex) {
    uint ei = gid.x;
    if (ei >= vfx_p.emitter_count || vfx_p.max_particles == 0u) return;

    GpuVfxEmitter em = emitters_buf[ei];
    uint burst = min(em.burst_count, 256u);
    if (burst == 0u) return;

    for (uint k = gtid; k < burst; k += 64u) {
        uint rng = (em.seed ^ (vfx_p.frame_seed * 1664525u) ^ (ei * 374761393u) ^ (k * 668265263u)) | 1u;
        float3 dir_off = pcg_sphere_dir(rng);
        float rad_k = pow(pcg_f01(rng), 0.333333) * max(em.pos_rad.w, 0.0);
        float3 dir_vel = pcg_sphere_dir(rng);
        float spd_k = (0.35 + 0.65 * pcg_f01(rng)) * max(em.vel_spread.w, 0.0);

        float3 p0 = em.pos_rad.xyz + dir_off * rad_k;
        float3 v0 = em.vel_spread.xyz + dir_vel * spd_k;
        float life = max(em.size_life.z, 0.05) * (0.72 + 0.56 * pcg_f01(rng));
        float s0 = max(em.size_life.x, 0.01) * (0.78 + 0.44 * pcg_f01(rng));
        float s1 = max(em.size_life.y, 0.0);
        float drag = clamp(em.size_life.w, 0.0, 8.0);
        uint packed = (em.kind & 0xFFu) | ((em.flags & 0xFFu) << 8u);

        uint raw_slot = 0u;
        InterlockedAdd(counters_uav[0], 1u, raw_slot);
        uint slot = raw_slot % vfx_p.max_particles;

        GpuParticle pt;
        pt.pos_age   = float4(p0, 0.0);
        pt.vel_life  = float4(v0, life);
        pt.color_int = float4(em.color_int.xyz, em.color_int.w * (0.80 + 0.40 * pcg_f01(rng)));
        pt.size_misc = float4(s0, s1, drag, asfloat(packed));
        particles_uav[slot] = pt;
    }
}

// ============================================================================
// Pass B: GPU Particle Simulation + Depth/Normal Collision + Frustum Compaction
// ============================================================================
[numthreads(64, 1, 1)]
void cs_gpu_vfx_sim(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    if (idx >= vfx_p.active_sim_count || idx >= vfx_p.max_particles) return;

    GpuParticle pt = particles_uav[idx];
    if (vfx_p.reset_flag != 0u) {
        if (pt.vel_life.w > 0.0) {
            pt.vel_life.w = 0.0;
            particles_uav[idx] = pt;
        }
        return;
    }

    float life = pt.vel_life.w;
    if (life <= 0.0) return;

    float dt = clamp(vfx_p.dt_sec, 0.0005, 0.05);
    float age = pt.pos_age.w + dt;
    if (age >= life) {
        pt.vel_life.w = 0.0;
        particles_uav[idx] = pt;
        return;
    }

    uint packed = asuint(pt.size_misc.w);
    uint kind   = packed & 0xFFu;
    uint flags  = (packed >> 8u) & 0xFFu;

    float3 pos = pt.pos_age.xyz;
    float3 vel = pt.vel_life.xyz;

    if ((flags & 2u) != 0u) {
        vel.y += vfx_p.gravity_y * dt;
    }
    if (kind == 2u || kind == 4u) {
        float phase = vfx_p.time_sec * 1.4 + float(idx & 255u) * 0.13;
        float amp = (kind == 2u) ? 2.4 : 0.45;
        vel += float3(sin(phase + pos.z * 0.07), cos(phase * 0.8 + pos.x * 0.05) * 0.5, cos(phase + pos.y * 0.07)) * (amp * dt);
    }
    vel *= exp(-pt.size_misc.z * dt);
    float3 new_pos = pos + vel * dt;

    // Screen-space depth + G-buffer normal bounce (sparks & motes ricochet off terrain/hulls!)
    float4 clip = mul_col(scene.view_proj, float4(new_pos, 1.0));
    if ((flags & 1u) != 0u && clip.w > 0.25) {
        float2 ndc = clip.xy / clip.w;
        if (abs(ndc.x) < 0.99 && abs(ndc.y) < 0.99) {
            float2 suv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
            int2 vp_i = max(int2(scene.viewport_params.xy), int2(1, 1));
            int2 px = clamp(int2(suv * scene.viewport_params.xy), int2(0, 0), vp_i - int2(1, 1));
            float scene_z = linear_depth.Load(int3(px, 0));
            float thick = max(2.2, length(vel) * dt * 2.5);
            if (scene_z > 0.2 && clip.w > scene_z && clip.w < scene_z + thick) {
                float4 gn = gbuf_nrm.Load(int3(px, 0));
                float3 hit_n = oct_decode(gn.xy);
                if (dot(vel, hit_n) < 0.0) {
                    vel = reflect(vel, hit_n) * 0.48 + hit_n * 0.35;
                    new_pos = pos + hit_n * 0.08 + vel * (dt * 0.25);
                    clip = mul_col(scene.view_proj, float4(new_pos, 1.0));
                }
            }
        }
    }

    pt.pos_age  = float4(new_pos, age);
    pt.vel_life = float4(vel, life);
    particles_uav[idx] = pt;

    // Frustum culling & alive index compaction into indirect draw list
    if (clip.w > 0.15) {
        float2 ndc = clip.xy / clip.w;
        if (abs(ndc.x) <= 1.20 && abs(ndc.y) <= 1.20) {
            uint out_slot = 0u;
            InterlockedAdd(draw_args_uav[0].instance_count, 1u, out_slot);
            if (out_slot < vfx_p.max_particles) {
                alive_idx_uav[out_slot] = idx;
            }
        }
    }
}

// ============================================================================
// Pass C: Zero-Readback Indirect Draw (Velocity-Stretched Sparks, Ribbons & Motes)
// ============================================================================
struct GpuVfxOut {
    float4 clip_pos  : SV_Position;
    float2 local_uv  : TEXCOORD0;
    float4 color_int : TEXCOORD1;
    float2 kind_age  : TEXCOORD2;
};

GpuVfxOut vs_gpu_vfx_draw(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    static const float2 kCorners[6] = {
        float2(-1.0, -1.0), float2( 1.0, -1.0), float2( 1.0,  1.0),
        float2(-1.0, -1.0), float2( 1.0,  1.0), float2(-1.0,  1.0)
    };
    float2 c = kCorners[vid];
    uint pidx = alive_idx_srv[iid];
    GpuParticle pt = particles_srv[pidx];

    uint packed = asuint(pt.size_misc.w);
    uint kind   = packed & 0xFFu;
    uint flags  = (packed >> 8u) & 0xFFu;

    float life = max(pt.vel_life.w, 0.001);
    float age_t = saturate(pt.pos_age.w / life);
    float fade = smoothstep(0.0, 0.08, age_t) * (1.0 - smoothstep(0.62, 1.0, age_t));
    float sz = max(lerp(pt.size_misc.x, pt.size_misc.y, age_t), 0.015);

    float3 pos = pt.pos_age.xyz;
    float3 vel = pt.vel_life.xyz;
    float3 tc_raw = scene.cam_pos.xyz - pos;
    float tc_l2 = dot(tc_raw, tc_raw);
    float3 to_cam = (tc_l2 > 1e-6) ? (tc_raw * rsqrt(tc_l2)) : float3(0.0, 0.0, 1.0);

    float3 world = pos;
    float vlen = length(vel);
    if ((flags & 4u) != 0u && vlen > 0.25) {
        float3 dir = vel / vlen;
        float3 side = cross(to_cam, dir);
        if (dot(side, side) < 1e-5) side = cross(float3(0.0, 1.0, 0.0), dir);
        if (dot(side, side) < 1e-5) side = float3(1.0, 0.0, 0.0);
        side = normalize(side);
        float stretch_k = (kind == 5u || kind == 0u) ? 0.14 : ((kind == 3u) ? 0.045 : 0.075);
        float half_len = clamp(vlen * stretch_k, sz * 1.15, sz * 12.0);
        world = pos + side * (c.x * sz) + dir * (c.y * half_len);
    } else {
        float3 ref_u = (abs(to_cam.y) < 0.95) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
        float3 right = normalize(cross(ref_u, to_cam));
        float3 up = cross(to_cam, right);
        world = pos + (right * c.x + up * c.y) * sz;
    }

    GpuVfxOut o;
    o.clip_pos  = mul_col(scene.view_proj, float4(world, 1.0));
    o.local_uv  = c;
    o.color_int = float4(pt.color_int.xyz, pt.color_int.w * fade);
    o.kind_age  = float2(float(kind), age_t);
    return o;
}

struct GpuVfxPsOut {
    float4 hdr      : SV_Target0;
    float2 mv       : SV_Target1;
    float  reactive : SV_Target2;
};

GpuVfxPsOut fs_gpu_vfx_draw(GpuVfxOut inp) {
    uint kind = uint(inp.kind_age.x + 0.5);
    float age_t = inp.kind_age.y;
    float3 col = inp.color_int.xyz;
    float inten = inp.color_int.w;
    if (inten <= 0.002) discard;

    float e = 0.0;
    float hot = 0.0;
    if (kind == 0u || kind == 5u) {
        // Velocity-aligned thruster wake / ribbon streak
        float across = abs(inp.local_uv.x);
        float along  = inp.local_uv.y;
        float cap = smoothstep(1.0, 0.35, along) * smoothstep(-1.0, -0.15, along);
        if (cap < 0.004) discard;
        float core = exp(-across * across * 18.0) * cap;
        float halo = exp(-across * across * 3.8) * cap * 0.55;
        e = core + halo;
        hot = core * 0.72;
    } else if (kind == 1u || kind == 2u) {
        // Incandescent sparks & turbulent embers
        float r2 = dot(inp.local_uv, inp.local_uv);
        if (r2 >= 1.0) discard;
        float core = exp(-r2 * 14.0);
        float halo = exp(-r2 * 3.2) * 0.45;
        e = core + halo;
        hot = core * (1.0 - age_t * 0.65);
    } else if (kind == 3u) {
        // Sleek rain / snow / ash atmospheric streak
        float across = abs(inp.local_uv.x);
        float along  = abs(inp.local_uv.y);
        float m = exp(-across * across * 9.0) * (1.0 - smoothstep(0.4, 1.0, along));
        if (m < 0.01) discard;
        e = m * 0.55;
        hot = 0.08;
    } else {
        // Soft ambient suspended dust mote
        float r2 = dot(inp.local_uv, inp.local_uv);
        if (r2 >= 1.0) discard;
        e = exp(-r2 * 4.5) * (1.0 - r2);
        hot = 0.12;
    }

    float3 rgb = lerp(col, float3(1.0, 0.98, 0.94), saturate(hot)) * (e * inten);
    rgb = clamp(rgb, float3(0.0, 0.0, 0.0), float3(18.0, 18.0, 18.0));

    GpuVfxPsOut o;
    o.hdr = float4(rgb, 1.0);
    o.mv = float2(0.0, 0.0);
    float peak = max(rgb.r, max(rgb.g, rgb.b));
    o.reactive = saturate(peak * 0.35);
    return o;
}
