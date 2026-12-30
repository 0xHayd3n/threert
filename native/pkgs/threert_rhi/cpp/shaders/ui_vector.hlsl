// Pass 6c: Game-Agnostic Native 2D Analytic SDF Vector UI Primitive Overlay Pass
// Renders instanced anti-aliased rounded panels, chamfered bevel frames, gradient bars,
// crisp vector capsules/glyph strokes, and circle/ring markers directly onto the DX12/Vulkan
// swapchain backbuffer at full native refresh rate (SDR & HDR paper-white luminance aware).
#include "common.hlsli"

cbuffer SceneCB : register(b0) {
    SceneParams scene;
};

struct UiVectorPush {
    uint  output_mode;         // 0 = SRGBA8 linear RT, 1 = RGBA8 sRGB RT, 2 = scRGB FP16 HDR, 3 = HDR10 PQ
    float inv_vp_w;            // 1.0 / viewport_width_px
    float inv_vp_h;            // 1.0 / viewport_height_px
    float paper_white_override;// > 0 overrides scene.hdr_params.y paper-white nits
};
#ifdef __spirv__
[[vk::push_constant]] UiVectorPush ui_push;
#else
ConstantBuffer<UiVectorPush> ui_push : register(b1);
#endif

struct UiPrim {
    float x0;
    float y0;
    float x1;
    float y1;
    float radius;
    float border_px;
    uint  fill_rgba;
    uint  stroke_rgba;
    uint  kind;   // 0=rounded_rect, 1=bevel_rect, 2=capsule_line, 3=circle_ring, 4=gradient_rect, 5=sparkline_col
    uint  flags;  // bit0=top_highlight, bit1=soft_glow, bit2=glyph_stroke
    float param0; // AA softness multiplier (default 1.0)
    float param1; // extra bevel ratio / sparkline top-edge thickness (px)
};

StructuredBuffer<UiPrim> ui_prims : register(t0);

struct UiOut {
    float4 clip_pos : SV_Position;
    float2 px_pos   : TEXCOORD0;
    nointerpolation uint prim_idx : TEXCOORD1;
};

static const float2 kQuadCorners[6] = {
    float2(0.0, 0.0), float2(1.0, 0.0), float2(0.0, 1.0),
    float2(1.0, 0.0), float2(1.0, 1.0), float2(0.0, 1.0)
};

UiOut vs_ui_vector(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    UiPrim p = ui_prims[iid];
    float2 c = kQuadCorners[vid];
    float pad = max(2.5, abs(p.border_px) + 2.5);
    if ((p.flags & 2u) != 0u) pad += 6.0;

    float min_x, min_y, max_x, max_y;
    if (p.kind == 2u) {
        float hr = max(0.5, p.radius) + pad;
        min_x = min(p.x0, p.x1) - hr;
        max_x = max(p.x0, p.x1) + hr;
        min_y = min(p.y0, p.y1) - hr;
        max_y = max(p.y0, p.y1) + hr;
    } else {
        min_x = min(p.x0, p.x1) - pad;
        max_x = max(p.x0, p.x1) + pad;
        min_y = min(p.y0, p.y1) - pad;
        max_y = max(p.y0, p.y1) + pad;
    }

    float2 px = float2(lerp(min_x, max_x, c.x), lerp(min_y, max_y, c.y));
    float2 uv = float2(px.x * ui_push.inv_vp_w, px.y * ui_push.inv_vp_h);

    UiOut o;
    o.clip_pos = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    o.px_pos   = px;
    o.prim_idx = iid;
    return o;
}

float3 ui_srgb_to_linear(float3 c) {
    c = saturate(c);
    float3 lo = c / 12.92;
    float3 hi = pow((c + 0.055) / 1.055, 2.4);
    return lerp(hi, lo, step(c, 0.04045));
}

float3 ui_linear_to_pq(float3 nits_norm) {
    const float m1 = 0.1593017578125;
    const float m2 = 78.84375;
    const float c1 = 0.8359375;
    const float c2 = 18.8515625;
    const float c3 = 18.6875;
    float3 y = pow(max(nits_norm, 0.0), m1);
    return pow(saturate((c1 + c2 * y) / (1.0 + c3 * y)), m2);
}

float sd_rounded_box(float2 p, float2 half_ext, float r) {
    float cr = min(max(r, 0.0), min(half_ext.x, half_ext.y));
    float2 q = abs(p) - half_ext + float2(cr, cr);
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - cr;
}

float sd_chamfer_box(float2 p, float2 half_ext, float ch) {
    float c = min(max(ch, 0.0), min(half_ext.x, half_ext.y));
    float2 q = abs(p) - half_ext;
    float d_box = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0);
    float d_diag = (q.x + q.y + c) * 0.70710678;
    return max(d_box, d_diag);
}

float sd_capsule(float2 p, float2 a, float2 b, float r) {
    float2 pa = p - a;
    float2 ba = b - a;
    float denom = max(dot(ba, ba), 1e-6);
    float h = saturate(dot(pa, ba) / denom);
    return length(pa - ba * h) - max(r, 0.35);
}

float4 ui_encode_output(float4 col) {
    if (ui_push.output_mode == 1u) {
        return col;
    }
    float3 lin = ui_srgb_to_linear(col.rgb);
    if (ui_push.output_mode == 0u) {
        return float4(lin, col.a);
    }
    float paper_white = (ui_push.paper_white_override > 1.0)
        ? ui_push.paper_white_override
        : max(scene.hdr_params.y, 80.0);
    if (ui_push.output_mode == 2u) {
        return float4(lin * (paper_white / 80.0), col.a);
    }
    return float4(ui_linear_to_pq(lin * (paper_white / 10000.0)), col.a);
}

float4 fs_ui_vector(UiOut i) : SV_Target0 {
    UiPrim p = ui_prims[i.prim_idx];
    float aa = max(0.55, (p.param0 > 0.05 ? p.param0 : 1.0) * 0.75);
    float4 fill_c = unpack_rgba8_unorm(p.fill_rgba);
    float4 stroke_c = unpack_rgba8_unorm(p.stroke_rgba);

    float d = 0.0;
    float grad_t = 0.0;
    if (p.kind == 2u) {
        // Anti-aliased capsule / vector glyph stroke
        d = sd_capsule(i.px_pos, float2(p.x0, p.y0), float2(p.x1, p.y1), p.radius);
        float cov = smoothstep(aa, -aa, d);
        float4 col = float4(fill_c.rgb, fill_c.a * cov);
        if ((p.flags & 2u) != 0u && stroke_c.a > 0.001) {
            float glow = exp(-max(d, 0.0) * 0.45) * stroke_c.a * 0.45;
            col.rgb = lerp(stroke_c.rgb, fill_c.rgb, cov);
            col.a = max(col.a, glow);
        }
        if (col.a <= 0.002) discard;
        return ui_encode_output(col);
    }

    float2 p0 = float2(min(p.x0, p.x1), min(p.y0, p.y1));
    float2 p1 = float2(max(p.x0, p.x1), max(p.y0, p.y1));
    float2 center = 0.5 * (p0 + p1);
    float2 half_ext = max(0.5 * (p1 - p0), float2(0.5, 0.5));
    float2 local = i.px_pos - center;
    grad_t = saturate((i.px_pos.y - p0.y) / max(p1.y - p0.y, 1.0));

    if (p.kind == 5u) {
        // Sparkline vertical area column: crisp top trace line + soft downward gradient fade
        float d_box = sd_rounded_box(local, half_ext, p.radius);
        float cov = smoothstep(aa, -aa, d_box);
        float dy = i.px_pos.y - p0.y;
        float top_thick = max(p.param1, 1.5);
        float4 line_c = (stroke_c.a > 0.001) ? stroke_c : fill_c;
        float body_fade = pow(saturate(1.0 - grad_t), 1.45);
        float4 out_col = float4(fill_c.rgb, fill_c.a * body_fade * cov);
        float line_cov = smoothstep(aa, -aa, abs(dy - top_thick * 0.5) - top_thick * 0.5) * cov;
        if (line_cov > 0.001) {
            out_col.rgb = lerp(out_col.rgb, line_c.rgb, line_cov);
            out_col.a = max(out_col.a, line_c.a * line_cov);
        }
        if ((p.flags & 2u) != 0u) {
            float top_glow = exp(-abs(dy) * 0.42) * line_c.a * 0.32 *
                             smoothstep(aa + 1.0, -aa, abs(local.x) - half_ext.x);
            if (top_glow > out_col.a) {
                out_col.rgb = line_c.rgb;
                out_col.a = top_glow;
            }
        }
        if (out_col.a <= 0.002) discard;
        return ui_encode_output(out_col);
    }

    if (p.kind == 1u) {
        d = sd_chamfer_box(local, half_ext, p.radius);
    } else if (p.kind == 3u) {
        float rad = min(half_ext.x, half_ext.y);
        d = length(local) - rad;
    } else {
        d = sd_rounded_box(local, half_ext, p.radius);
    }

    float4 body = (p.kind == 4u) ? lerp(fill_c, stroke_c, grad_t) : fill_c;
    if ((p.flags & 1u) != 0u) {
        // Subtle machined top-edge specular rim inside the panel
        float top_rim = saturate(1.0 - (i.px_pos.y - p0.y) * 0.35);
        body.rgb = saturate(body.rgb + top_rim * 0.09);
    }

    float4 out_col = float4(0.0, 0.0, 0.0, 0.0);
    if (p.border_px < -0.01) {
        // Stroke-only outline ring / selection marquee
        float bw = abs(p.border_px);
        float ring_d = abs(d + bw * 0.5) - bw * 0.5;
        float cov = smoothstep(aa, -aa, ring_d);
        float4 rc = (stroke_c.a > 0.001) ? stroke_c : body;
        out_col = float4(rc.rgb, rc.a * cov);
    } else if (p.border_px > 0.01 && p.kind != 4u) {
        float outer_cov = smoothstep(aa, -aa, d);
        float inner_cov = smoothstep(aa, -aa, d + p.border_px);
        float border_cov = saturate(outer_cov - inner_cov);
        float3 blended_rgb = (outer_cov > 0.001)
            ? ((body.rgb * body.a * inner_cov + stroke_c.rgb * stroke_c.a * border_cov) /
               max(body.a * inner_cov + stroke_c.a * border_cov, 1e-4))
            : stroke_c.rgb;
        float blended_a = saturate(body.a * inner_cov + stroke_c.a * border_cov);
        out_col = float4(blended_rgb, blended_a);
    } else {
        float cov = smoothstep(aa, -aa, d);
        out_col = float4(body.rgb, body.a * cov);
    }

    if ((p.flags & 2u) != 0u && d > 0.0) {
        float glow = exp(-d * 0.35) * 0.28 * max(stroke_c.a, body.a);
        if (glow > out_col.a) {
            out_col.rgb = (stroke_c.a > 0.001) ? stroke_c.rgb : body.rgb;
            out_col.a = glow;
        }
    }

    if (out_col.a <= 0.002) discard;
    return ui_encode_output(out_col);
}
