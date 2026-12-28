// Pass 6b: Native 2D Screen-Space Textured Overlay Pass (Zero-Trail World-Anchored HUD)
// Composites cached planet badges, faction crests, fleet/ground cards, region titles, and
// tactical bars directly onto the final DX12/Vulkan swapchain backbuffer in the exact same
// command list as the 3D scene — mathematically 0.00 frames / 0.00 px trailing at any Hz!
#include "common.hlsli"

cbuffer SceneCB : register(b0) {
    SceneParams scene;
};

struct OverlayPush {
    uint output_mode; // 0 = SRGBA8 linear RT, 1 = RGBA8 sRGB RT, 2 = scRGB FP16 HDR, 3 = HDR10 PQ
};
#ifdef __spirv__
[[vk::push_constant]] OverlayPush ov_push;
#else
ConstantBuffer<OverlayPush> ov_push : register(b1);
#endif

struct OverlayVertex {
    float2 pos;    // Normalized viewport coordinates [0..1, 0..1], top-left origin
    float2 uv;     // Texture UV [0..1, 0..1]
    uint   color;  // Packed RGBA8 unorm straight-alpha tint/opacity multiplier
    uint   tex_id; // SM 6.6 bindless texture ID (0 = solid white, >= 3 = RGBA8 overlay atlas)
};

StructuredBuffer<OverlayVertex> overlay_verts : register(t0);
Texture2D<float4> bindless_textures[]         : register(t0, space1);
SamplerState      overlay_sampler             : register(s0);

struct OverlayOut {
    float4 clip_pos : SV_Position;
    float2 uv       : TEXCOORD0;
    float4 color    : TEXCOORD1;
    nointerpolation uint tex_id : TEXCOORD2;
};

float3 ov_srgb_to_linear(float3 c) {
    c = saturate(c);
    float3 lo = c / 12.92;
    float3 hi = pow((c + 0.055) / 1.055, 2.4);
    return lerp(hi, lo, step(c, 0.04045));
}

float3 ov_linear_to_pq(float3 nits_norm) {
    const float m1 = 0.1593017578125;
    const float m2 = 78.84375;
    const float c1 = 0.8359375;
    const float c2 = 18.8515625;
    const float c3 = 18.6875;
    float3 y = pow(max(nits_norm, 0.0), m1);
    return pow(saturate((c1 + c2 * y) / (1.0 + c3 * y)), m2);
}

OverlayOut vs_overlay(uint vid : SV_VertexID) {
    OverlayVertex v = overlay_verts[vid];
    OverlayOut o;
    o.clip_pos = float4(v.pos.x * 2.0 - 1.0, 1.0 - v.pos.y * 2.0, 0.0, 1.0);
    o.uv       = v.uv;
    o.color    = unpack_rgba8_unorm(v.color);
    o.tex_id   = v.tex_id;
    return o;
}

float4 fs_overlay(OverlayOut i) : SV_Target0 {
    float4 tex = (i.tex_id > 0u)
        ? bindless_textures[NonUniformResourceIndex(i.tex_id)].Sample(overlay_sampler, i.uv)
        : float4(1.0, 1.0, 1.0, 1.0);
    float4 col = tex * i.color;
    if (col.a <= 0.002) discard;

    if (ov_push.output_mode == 1u) {
        // Direct SDR RGBA8_UNORM swapchain (sRGB values directly, exact Canvas2D match)
        return col;
    }
    float3 lin = ov_srgb_to_linear(col.rgb);
    if (ov_push.output_mode == 0u) {
        // Offscreen SRGBA8_UNORM (hardware sRGB encode on RT write)
        return float4(lin, col.a);
    }
    float paper_white = max(scene.hdr_params.y, 80.0);
    if (ov_push.output_mode == 2u) {
        // scRGB FP16 linear (1.0 = 80 nits)
        return float4(lin * (paper_white / 80.0), col.a);
    }
    // HDR10 ST.2084 PQ (1.0 = 10,000 nits)
    return float4(ov_linear_to_pq(lin * (paper_white / 10000.0)), col.a);
}
