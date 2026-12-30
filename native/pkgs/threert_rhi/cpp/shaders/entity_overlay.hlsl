// Phase 16: Game-Agnostic GPU-Driven Entity State Overlays (BAR / RecoilEngine Pattern)
//   1. Pass 3d: World-Space Soft Contact Ground AO Plates (`vs_entity_ground_ao` / `fs_entity_ground_ao`)
//   2. Pass 6c2: GPU-Projected Entity Health/Shield/Rank Bars, Selection Brackets & Strategic-Zoom
//      Analytic SDF Tactical Icons (`vs_entity_hud_gpu` / `fs_entity_hud_gpu`)
// Reads directly from persistent GPU `StructuredBuffer<EntityHudState>` synced on dirty spans only
// (`0.00 ms` per-frame CPU screen projection; free-run velocity extrapolation on GPU!).
#include "common.hlsli"

cbuffer SceneCB : register(b0) {
    SceneParams scene;
};

struct EntityOverlayPush {
    uint  output_mode;         // 0=SRGBA8 linear, 1=RGBA8 sRGB, 2=scRGB FP16, 3=HDR10 PQ
    float vp_w;                // Viewport width in pixels
    float vp_h;                // Viewport height in pixels
    float paper_white_override;// >0 overrides scene.hdr_params.y paper-white nits
    float icon_cutoff_px;      // >0: switch entities with flag bit5 to strategic icon below this px diameter
    float cur_time_sec;        // Current render time for smooth velocity extrapolation on free frames
    float safe_top_left_x;     // Exclusion rect max X for top-left benchmark card (0 = disabled)
    float safe_top_left_y;     // Exclusion rect max Y for top-left benchmark card
    float safe_bot_right_x;    // Exclusion rect min X for bottom-right radar (vp_w = disabled)
    float safe_bot_right_y;    // Exclusion rect min Y for bottom-right radar
    float ao_global_strength;  // Multiplier for ground AO plates [0..1]
    uint  flags;               // bit0 = draw_bars, bit1 = draw_icons, bit2 = draw_ao
};
#ifdef __spirv__
[[vk::push_constant]] EntityOverlayPush eo_push;
#else
ConstantBuffer<EntityOverlayPush> eo_push : register(b1);
#endif

// Exact 64-byte match with `TrRhiEntityHudState`
struct EntityHudState {
    float3 pos;
    float  radius;
    float3 vel;
    float  bar_height_off;
    float  hp_frac;
    float  shield_frac;
    uint   color_rgba;
    uint   flags;         // bit0=active, bit1=selected, bit2=show_bars, bit3=show_ring,
                          // bit4=show_ground_ao, bit5=allow_icon_cutoff, bit6=damaged,
                          // bits[8..11]=rank_pips (0..3), bits[12..15]=icon_shape (0..4)
    float  ao_alpha;
    float  icon_scale;
    float  sim_time_base;
    uint   entity_id;
};

StructuredBuffer<EntityHudState> entity_hud : register(t0);

static const float2 kUnitQuad[6] = {
    float2(-1.0, -1.0), float2( 1.0, -1.0), float2(-1.0,  1.0),
    float2( 1.0, -1.0), float2( 1.0,  1.0), float2(-1.0,  1.0)
};

// ============================================================================
// 1. World-Space Ground Contact AO Plates (Depth-Tested Alpha Blend in HDR)
// ============================================================================
struct AoOut {
    float4 clip_pos : SV_Position;
    float2 local_uv : TEXCOORD0;
    float  alpha    : TEXCOORD1;
};

AoOut vs_entity_ground_ao(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    AoOut o;
    o.clip_pos = float4(0.0, 0.0, -2.0, 1.0);
    o.local_uv = float2(0.0, 0.0);
    o.alpha = 0.0;

    EntityHudState e = entity_hud[iid];
    if ((e.flags & 1u) == 0u || (e.flags & 16u) == 0u || (eo_push.flags & 4u) == 0u) {
        return o;
    }
    float a = saturate(e.ao_alpha * eo_push.ao_global_strength);
    if (a <= 0.01) return o;

    float dt = clamp(eo_push.cur_time_sec - e.sim_time_base, 0.0, 0.12);
    float3 center = e.pos + e.vel * dt;
    float rad = max(e.radius * 1.18, 0.75);
    float2 c = kUnitQuad[vid];
    float3 wp = float3(center.x + c.x * rad, center.y + 0.08, center.z + c.y * rad);

    o.clip_pos = mul_col(scene.view_proj, float4(wp, 1.0));
    o.local_uv = c;
    o.alpha = a;
    return o;
}

struct AoPsOut {
    float4 hdr      : SV_Target0;
    float2 mv       : SV_Target1; // Write-masked off in PSO to preserve opaque MVs
    float  reactive : SV_Target2; // Write-masked off in PSO
    float4 gbuf_nrm : SV_Target3; // Write-masked off in PSO
};

AoPsOut fs_entity_ground_ao(AoOut i) {
    float r2 = dot(i.local_uv, i.local_uv);
    if (r2 >= 1.0) discard;
    float falloff = saturate(1.0 - r2);
    float ao = falloff * falloff * i.alpha * 0.58;
    if (ao <= 0.004) discard;
    // Soft neutral dark contact shadow modulated via standard SrcAlpha / InvSrcAlpha blending
    AoPsOut o;
    o.hdr      = float4(0.012, 0.015, 0.020, ao);
    o.mv       = float2(0.0, 0.0);
    o.reactive = 0.0;
    o.gbuf_nrm = float4(0.0, 0.0, 0.0, 0.0);
    return o;
}

// ============================================================================
// 2. GPU-Projected Entity HUD Bars + Strategic-Zoom Analytic SDF Tactical Icons
// ============================================================================
struct HudOut {
    float4 clip_pos  : SV_Position;
    float2 local_px  : TEXCOORD0; // Pixel offset from anchor center
    float2 half_ext  : TEXCOORD1; // Half-size of drawn quad (px)
    nointerpolation uint  entity_idx : TEXCOORD2;
    nointerpolation uint  mode_bits  : TEXCOORD3; // 0=bar, 1=strategic_icon
    nointerpolation float px_diam    : TEXCOORD4;
};

float3 eo_srgb_to_linear(float3 c) {
    c = saturate(c);
    float3 lo = c / 12.92;
    float3 hi = pow((c + 0.055) / 1.055, 2.4);
    return lerp(hi, lo, step(c, 0.04045));
}

float3 eo_linear_to_pq(float3 nits_norm) {
    const float m1 = 0.1593017578125;
    const float m2 = 78.84375;
    const float c1 = 0.8359375;
    const float c2 = 18.8515625;
    const float c3 = 18.6875;
    float3 y = pow(max(nits_norm, 0.0), m1);
    return pow(saturate((c1 + c2 * y) / (1.0 + c3 * y)), m2);
}

float4 eo_encode_output(float4 col) {
    if (eo_push.output_mode == 1u) {
        return col;
    }
    float3 lin = eo_srgb_to_linear(col.rgb);
    if (eo_push.output_mode == 0u) {
        return float4(lin, col.a);
    }
    float paper_white = (eo_push.paper_white_override > 1.0)
        ? eo_push.paper_white_override
        : max(scene.hdr_params.y, 80.0);
    if (eo_push.output_mode == 2u) {
        return float4(lin * (paper_white / 80.0), col.a);
    }
    return float4(eo_linear_to_pq(lin * (paper_white / 10000.0)), col.a);
}

float eo_sd_box(float2 p, float2 b) {
    float2 q = abs(p) - b;
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0);
}

float eo_sd_rounded_box(float2 p, float2 b, float r) {
    float cr = min(max(r, 0.0), min(b.x, b.y));
    float2 q = abs(p) - b + float2(cr, cr);
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - cr;
}

float eo_sd_chamfer_box(float2 p, float2 b, float ch) {
    float c = min(max(ch, 0.0), min(b.x, b.y));
    float2 q = abs(p) - b;
    float d_box = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0);
    float d_diag = (q.x + q.y + c) * 0.70710678;
    return max(d_box, d_diag);
}

float eo_sd_segment(float2 p, float2 a, float2 b) {
    float2 pa = p - a;
    float2 ba = b - a;
    float h = saturate(dot(pa, ba) / max(dot(ba, ba), 1e-6));
    return length(pa - ba * h);
}

// Crisp analytic SDF strategic icons (normalized to radius `r` px)
float eo_sd_tactical_icon(float2 p, float r, uint shape) {
    if (shape == 1u) {
        // Diamond (corvette / frigate / light armor)
        float2 q = abs(p);
        return (q.x + q.y - r) * 0.70710678;
    }
    if (shape == 2u) {
        // Chamfered square (capital / station / heavy walker)
        return eo_sd_chamfer_box(p, float2(r * 0.84, r * 0.84), r * 0.30);
    }
    if (shape == 3u) {
        // Upward tactical triangle (bomber / artillery / support)
        float2 q = float2(abs(p.x), p.y);
        float d1 = eo_sd_segment(q, float2(0.0, -r * 0.85), float2(r * 0.82, r * 0.65));
        float d2 = eo_sd_segment(q, float2(0.0, r * 0.65), float2(r * 0.82, r * 0.65));
        // Signed interior fill approximation
        bool inside = (q.y <= r * 0.65) && (q.y >= -r * 0.85) &&
                      (q.x <= r * 0.82 * saturate((q.y + r * 0.85) / max(r * 1.5, 0.01)));
        float d = min(d1, d2);
        return inside ? -d : d;
    }
    if (shape == 4u) {
        // Hexagon (hero / command unit)
        float2 q = abs(p);
        return max(dot(q, normalize(float2(1.0, 1.7320508))), q.x) - r * 0.84;
    }
    // Default shape 0: Tactical upward chevron (fighter / infantry squad)
    float d_l = eo_sd_segment(p, float2(-r * 0.78, r * 0.42), float2(0.0, -r * 0.62));
    float d_r = eo_sd_segment(p, float2(0.0, -r * 0.62), float2(r * 0.78, r * 0.42));
    return min(d_l, d_r) - max(r * 0.24, 1.35);
}

HudOut vs_entity_hud_gpu(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    HudOut o;
    o.clip_pos   = float4(0.0, 0.0, -2.0, 1.0);
    o.local_px   = float2(0.0, 0.0);
    o.half_ext   = float2(0.0, 0.0);
    o.entity_idx = iid;
    o.mode_bits  = 0u;
    o.px_diam    = 0.0;

    EntityHudState e = entity_hud[iid];
    if ((e.flags & 1u) == 0u) return o;

    const bool selected   = ((e.flags & 2u) != 0u);
    const bool show_bars  = ((e.flags & 4u) != 0u) && ((eo_push.flags & 1u) != 0u);
    const bool allow_icon = ((e.flags & 32u) != 0u) && ((eo_push.flags & 2u) != 0u);
    if (!show_bars && !allow_icon && !selected) return o;

    float dt = clamp(eo_push.cur_time_sec - e.sim_time_base, 0.0, 0.12);
    float3 world_center = e.pos + e.vel * dt;
    float3 anchor_world = world_center + float3(0.0, e.bar_height_off, 0.0);

    float4 clip_c = mul_col(scene.unjittered_vp, float4(world_center, 1.0));
    if (clip_c.w <= 0.15) return o;
    float4 clip_a = mul_col(scene.unjittered_vp, float4(anchor_world, 1.0));
    if (clip_a.w <= 0.15) return o;

    // Pitch-invariant projected pixel diameter of entity bounding sphere (row 1 norm of P*V == |P[1][1]|)
    float proj_y = max(length(float3(scene.unjittered_vp.c0.y, scene.unjittered_vp.c1.y, scene.unjittered_vp.c2.y)), 0.25);
    float px_diam = (e.radius * proj_y * eo_push.vp_h) / max(clip_c.w, 0.25);
    o.px_diam = px_diam;

    const bool use_icon = allow_icon && (eo_push.icon_cutoff_px > 0.5) && (px_diam < eo_push.icon_cutoff_px);
    if (!use_icon && !show_bars && !selected) return o;

    float4 anchor_clip = use_icon ? clip_c : clip_a;
    float3 ndc = anchor_clip.xyz / anchor_clip.w;
    if (ndc.z < 0.0 || ndc.z >= 1.0 || abs(ndc.x) > 1.05 || abs(ndc.y) > 1.05) return o;

    float sx = (ndc.x * 0.5 + 0.5) * eo_push.vp_w;
    float sy = (0.5 - ndc.y * 0.5) * eo_push.vp_h;

    // Respect top telemetry pill, F3 benchmark card, bottom command deck & tactical radar
    if (sx < 18.0 || sx > eo_push.vp_w - 18.0 || sy < 48.0 || sy > eo_push.vp_h - 96.0) return o;
    if (eo_push.safe_top_left_x > 1.0 && sx < eo_push.safe_top_left_x && sy < eo_push.safe_top_left_y) return o;
    if (sx > eo_push.safe_bot_right_x && sy > eo_push.safe_bot_right_y) return o;

    float2 half_ext;
    if (use_icon) {
        float ir = clamp(6.0 * max(e.icon_scale, 0.6), 4.5, 13.0) + (selected ? 4.0 : 2.5);
        half_ext = float2(ir + 3.0, ir + 4.5);
        o.mode_bits = 1u;
    } else {
        const bool is_big = (e.radius >= 36.0);
        const bool has_sh = (e.shield_frac >= 0.0);
        const uint vet = (e.flags >> 8u) & 3u;
        float bar_w = selected ? 46.0 : (is_big ? 38.0 : 28.0);
        float bar_h = has_sh ? 7.5 : 5.0;
        float extra_r = (vet > 0u) ? 11.0 : 3.5;
        half_ext = float2(bar_w * 0.5 + extra_r + (selected ? 6.0 : 3.0), bar_h * 0.5 + (selected ? 8.0 : 4.5));
        sy -= (bar_h * 0.5 + 8.0);
        o.mode_bits = 0u;
    }

    float2 c = kUnitQuad[vid];
    float2 local_px = c * half_ext;
    float2 px = float2(sx, sy) + local_px;
    float2 uv = float2(px.x / max(eo_push.vp_w, 1.0), px.y / max(eo_push.vp_h, 1.0));

    o.clip_pos = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    o.local_px = local_px;
    o.half_ext = half_ext;
    return o;
}

float4 fs_entity_hud_gpu(HudOut i) : SV_Target0 {
    EntityHudState e = entity_hud[i.entity_idx];
    float4 tint = unpack_rgba8_unorm(e.color_rgba);
    const bool selected = ((e.flags & 2u) != 0u);
    const float aa = 0.82;

    if (i.mode_bits == 1u) {
        // Strategic-Zoom Analytic SDF Tactical Icon + tiny under-bar HP pip
        uint shape = (e.flags >> 12u) & 7u;
        float r = clamp(5.5 * max(e.icon_scale, 0.6), 4.0, 11.0);
        float d = eo_sd_tactical_icon(i.local_px + float2(0.0, 1.5), r, shape);
        float fill_cov = smoothstep(aa, -aa, d);
        float border_cov = saturate(smoothstep(aa, -aa, d - 1.2) - fill_cov);

        float4 out_c = float4(0.0, 0.0, 0.0, 0.0);
        if (border_cov > 0.001) {
            float3 bc = selected ? float3(1.0, 0.84, 0.36) : float3(0.04, 0.07, 0.11);
            out_c = float4(bc, border_cov * 0.92);
        }
        if (fill_cov > 0.001) {
            float3 fc = lerp(tint.rgb, float3(1.0, 0.92, 0.55), selected ? 0.25 : 0.0);
            out_c.rgb = lerp(out_c.rgb, fc, fill_cov);
            out_c.a = max(out_c.a, fill_cov * 0.94);
        }
        // Compact health tick underneath icon when damaged or selected
        if (selected || e.hp_frac < 0.98) {
            float bw = r * 1.45;
            float2 bp = i.local_px - float2(0.0, r + 1.5);
            float d_bg = eo_sd_box(bp, float2(bw * 0.5 + 0.8, 1.6));
            float bg_cov = smoothstep(aa, -aa, d_bg);
            if (bg_cov > 0.001) {
                float fill_x = -bw * 0.5 + bw * saturate(e.hp_frac);
                bool in_fill = (bp.x <= fill_x) && (abs(bp.y) <= 1.0) && (bp.x >= -bw * 0.5);
                float3 hc = in_fill ? tint.rgb : float3(0.04, 0.06, 0.09);
                out_c.rgb = lerp(out_c.rgb, hc, bg_cov);
                out_c.a = max(out_c.a, bg_cov * 0.90);
            }
        }
        if (out_c.a <= 0.004) discard;
        return eo_encode_output(out_c);
    }

    // Overhead Health + Shield + Veterancy + Selection Brackets
    const bool is_big = (e.radius >= 36.0);
    const bool has_sh = (e.shield_frac >= 0.0);
    const uint vet = (e.flags >> 8u) & 3u;
    float bar_w = selected ? 46.0 : (is_big ? 38.0 : 28.0);
    float bar_h = has_sh ? 7.5 : 5.0;
    float2 p = i.local_px;

    float4 out_c = float4(0.0, 0.0, 0.0, 0.0);

    // 1. Chamfered backing frame
    float2 plate_half = float2(bar_w * 0.5 + 1.8, bar_h * 0.5 + 1.8);
    float d_plate = eo_sd_chamfer_box(p, plate_half, 2.0);
    float plate_cov = smoothstep(aa, -aa, d_plate);
    if (plate_cov > 0.001) {
        float border_w = selected ? 1.45 : 1.0;
        float inner_cov = smoothstep(aa, -aa, d_plate + border_w);
        float border_cov = saturate(plate_cov - inner_cov);
        float3 bg_rgb = float3(0.032, 0.048, 0.072);
        float3 brd_rgb = selected ? float3(1.0, 0.84, 0.38) : float3(0.47, 0.60, 0.72);
        float brd_a = selected ? 0.96 : 0.48;
        float3 rgb = lerp(bg_rgb, brd_rgb, saturate(border_cov * brd_a / max(plate_cov, 1e-4)));
        out_c = float4(rgb, plate_cov * 0.84);
    }

    // 2. Shield bar (top 2.0 px strip) + Hull bar
    float x_min = -bar_w * 0.5;
    float y_top = -bar_h * 0.5;
    if (has_sh && e.shield_frac > 0.004) {
        float sw = max(2.0, bar_w * saturate(e.shield_frac));
        float2 sc = float2(x_min + sw * 0.5, y_top + 1.0);
        float d_sh = eo_sd_rounded_box(p - sc, float2(sw * 0.5, 1.0), 0.65);
        float cov = smoothstep(aa, -aa, d_sh);
        if (cov > 0.001) {
            out_c.rgb = lerp(out_c.rgb, float3(0.31, 0.78, 1.0), cov);
            out_c.a = max(out_c.a, cov * 0.96);
        }
    }
    {
        float hp_y0 = has_sh ? (y_top + 3.0) : y_top;
        float hp_h = max(2.5, (y_top + bar_h) - hp_y0);
        float hw = max(2.0, bar_w * saturate(e.hp_frac));
        float2 hc = float2(x_min + hw * 0.5, hp_y0 + hp_h * 0.5);
        float d_hp = eo_sd_rounded_box(p - hc, float2(hw * 0.5, hp_h * 0.5), 0.75);
        float cov = smoothstep(aa, -aa, d_hp);
        if (cov > 0.001) {
            out_c.rgb = lerp(out_c.rgb, tint.rgb, cov);
            out_c.a = max(out_c.a, cov * 0.96);
        }
    }

    // 3. Veterancy golden chevrons on the right (1..3)
    if (vet > 0u) {
        float vx = bar_w * 0.5 + 5.0;
        for (uint vr = 0u; vr < vet; ++vr) {
            float vy = bar_h * 0.5 - 0.5 - float(vr) * 3.4;
            float dl = eo_sd_segment(p, float2(vx, vy), float2(vx + 2.8, vy - 2.0));
            float dr = eo_sd_segment(p, float2(vx + 2.8, vy - 2.0), float2(vx + 5.6, vy));
            float cov = smoothstep(aa, -aa, min(dl, dr) - 0.95);
            if (cov > 0.001) {
                out_c.rgb = lerp(out_c.rgb, float3(1.0, 0.84, 0.36), cov);
                out_c.a = max(out_c.a, cov * 0.97);
            }
        }
    }

    // 4. Selection corner brackets
    if (selected) {
        float bx = plate_half.x + 3.0;
        float by = plate_half.y + 3.0;
        float tick = 4.5;
        float2 q = abs(p);
        float dh = eo_sd_segment(q, float2(bx - tick, by), float2(bx, by));
        float dv = eo_sd_segment(q, float2(bx, by - tick), float2(bx, by));
        float cov = smoothstep(aa, -aa, min(dh, dv) - 0.9);
        if (cov > 0.001) {
            out_c.rgb = lerp(out_c.rgb, float3(1.0, 0.85, 0.38), cov);
            out_c.a = max(out_c.a, cov * 0.96);
        }
    }

    if (out_c.a <= 0.004) discard;
    return eo_encode_output(out_c);
}
