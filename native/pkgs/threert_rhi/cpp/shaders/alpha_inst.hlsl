// Pass 3b-alpha-instanced: GPU-Instanced Transparent & Additive Mega-Buffer Meshes
// Renders rigid alpha-blended and additive 3D meshes directly from mega_vb_rigid + mega_ib + instance_buf
// with zero CPU vertex transformation, full SM 6.6 bindless texturing, and HDR + Reactive MRT output.
#include "common.hlsli"

cbuffer SceneCB : register(b0) {
    SceneParams scene;
};

struct AlphaInstPush {
    uint draw_mesh_id;
};
#ifdef __spirv__
[[vk::push_constant]] AlphaInstPush draw_push;
#else
ConstantBuffer<AlphaInstPush> draw_push : register(b1);
#endif

StructuredBuffer<InstanceData> instances           : register(t0);
StructuredBuffer<DrawMeta>     draw_metas          : register(t1);
Texture2D<float4>              bindless_textures[] : register(t0, space1);
SamplerState                   alpha_sampler       : register(s0);

struct AlphaInstVertIn {
    float3 pos    : POSITION;
    float3 normal : NORMAL;
    float2 uv     : TEXCOORD0;
};

struct AlphaInstOut {
    float4 clip_pos  : SV_Position;
    float2 uv        : TEXCOORD0;
    float4 color     : TEXCOORD1;
    float3 world_pos : TEXCOORD2;
    nointerpolation uint mesh_id    : TEXCOORD3;
    nointerpolation uint inst_flags : TEXCOORD4;
};

struct AlphaInstPsOut {
    float4 hdr      : SV_Target0;
    float2 mv       : SV_Target1; // Write-masked off in PSO to preserve opaque MVs
    float  reactive : SV_Target2; // Reactive mask for DLSS/FSR/XeSS/TAAU
    float4 gbuf_nrm : SV_Target3; // Write-masked off in PSO
};

AlphaInstOut vs_alpha_inst(AlphaInstVertIn vin, uint iid : SV_InstanceID) {
    DrawMeta dm = draw_metas[draw_push.draw_mesh_id];
    InstanceData inst = instances[dm.mesh_offset + iid];

    Mat4Cols M;
    M.c0 = inst.m0;
    M.c1 = inst.m1;
    M.c2 = inst.m2;
    M.c3 = inst.m3;

    float3 wp = mul_col(M, float4(vin.pos, 1.0)).xyz;
    float uv_s = (dm.uv_scale > 0.0) ? dm.uv_scale : 1.0;

    AlphaInstOut o;
    float4 cp = mul_col(scene.view_proj, float4(wp, 1.0));
    uint iflags = uint(max(inst.mat_meta.w, 0.0) + 0.5);
    if ((iflags & 32u) != 0u) {
        cp.z = max(0.0, cp.z - 0.00012 * cp.w);
    }
    o.clip_pos   = cp;
    o.uv         = vin.uv * uv_s + inst.mat_meta.xy;
    o.color      = inst.color_emissive;
    o.world_pos  = wp;
    o.mesh_id    = draw_push.draw_mesh_id;
    o.inst_flags = iflags;
    return o;
}

AlphaInstPsOut fs_alpha_inst(AlphaInstOut inp) {
    DrawMeta dm = draw_metas[inp.mesh_id];
    uint tex_id = dm.pbr_albedo_slot;
    float4 tex = float4(1.0, 1.0, 1.0, 1.0);
    if (tex_id > 0u) {
        tex = bindless_textures[NonUniformResourceIndex(tex_id)].Sample(alpha_sampler, inp.uv);
    }

    float3 rgb = tex.rgb * inp.color.rgb;
    uint f = inp.inst_flags;
    float a = ((f & 32u) != 0u) ? inp.color.a : (tex.a * inp.color.a);
    if ((f & 4u) != 0u && tex_id > 0u) {
        float luma = max(tex.r, max(tex.g, tex.b));
        a = luma * inp.color.a;
    }
    if ((f & 2u) != 0u) {
        rgb *= 2.2;
    }

    bool is_add = (dm.pbr_flags & 2097152u) != 0u;
    if (!is_add && (scene.feature_flags & 128u) != 0u) {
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

    AlphaInstPsOut o;
    o.mv = float2(0.0, 0.0);
    o.gbuf_nrm = float4(0.0, 0.0, 0.0, 0.0);
    if (is_add) {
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
