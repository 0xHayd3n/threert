// Pass 3c: Half-Res Horizon-Based Ground-Truth Ambient Occlusion (GTAO) Compute Shader
#include "common.hlsli"

cbuffer SceneCB : register(b0) {
    SceneParams scene;
};

Texture2D<float> depth_tex : register(t0);
RWTexture2D<float4> dst_ao : register(u0);

float4 gtao_world_px(int2 px, int2 full_dim) {
    int2 cpx = clamp(px, int2(0, 0), full_dim - int2(1, 1));
    float d = depth_tex.Load(int3(cpx, 0));
    float2 uv = (float2(cpx) + float2(0.5, 0.5)) / float2(full_dim);
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    float4 hp = mul_col(scene.inv_view_proj, float4(ndc, d, 1.0));
    float w_safe = (abs(hp.w) < 1e-6) ? 1.0 : hp.w;
    return float4(hp.xyz / w_safe, d);
}

[numthreads(8, 8, 1)]
void cs_gtao(uint3 gid : SV_DispatchThreadID) {
    uint out_w, out_h;
    dst_ao.GetDimensions(out_w, out_h);
    if (gid.x >= out_w || gid.y >= out_h) return;

    uint full_w, full_h;
    depth_tex.GetDimensions(full_w, full_h);
    int2 full_dim = int2(int(full_w), int(full_h));
    // Phase 11.4: Auto-adapt between full-res depth_tex (step_mul=2) and half-res Hi-Z mip 0 (step_mul=1, Async Compute)
    int step_mul = (full_w > out_w) ? 2 : 1;
    float px_scale = (step_mul == 2) ? 1.0 : 0.5;
    int2 fc = int2(int(gid.x) * step_mul, int(gid.y) * step_mul);

    float4 c = gtao_world_px(fc, full_dim);
    if (c.w >= 0.99985) {
        dst_ao[gid.xy] = float4(1.0, 1000.0, 0.0, 1.0);
        return;
    }

    float3 P = c.xyz;
    float3 cam_v = scene.cam_pos.xyz - P;
    float cam_d = max(length(cam_v), 0.15);
    float3 V = cam_v / cam_d;

    float4 pr = gtao_world_px(fc + int2( step_mul, 0), full_dim);
    float4 pl = gtao_world_px(fc + int2(-step_mul, 0), full_dim);
    float4 pd = gtao_world_px(fc + int2( 0, step_mul), full_dim);
    float4 pu = gtao_world_px(fc + int2( 0,-step_mul), full_dim);
    float3 dx = (abs(pr.w - c.w) < abs(pl.w - c.w)) ? (pr.xyz - P) : (P - pl.xyz);
    float3 dy = (abs(pd.w - c.w) < abs(pu.w - c.w)) ? (pd.xyz - P) : (P - pu.xyz);
    float3 cr = cross(dy, dx);
    float cr_l2 = dot(cr, cr);
    float3 N = (cr_l2 > 1e-10) ? (cr * rsqrt(cr_l2)) : V;
    if (dot(N, V) < 0.0) N = -N;

    bool is_space = (scene.feature_flags & 32u) != 0u;
    float world_rad = is_space ? clamp(cam_d * 0.13, 12.0, 115.0) : clamp(cam_d * 0.11, 1.15, 5.50);
    float px_rad = (is_space ? clamp(34.0 * (320.0 / max(cam_d, 80.0)), 10.0, 34.0) : clamp(32.0 * (22.0 / max(cam_d, 4.0)), 8.0, 38.0)) * px_scale;
    float ign = frac(52.9829189 * frac(dot(float2(gid.xy), float2(0.06711056, 0.00583715))));
    // Phase 25: Space uses 3x3 horizon slices + 6-step SSCS (cuts Space GTAO compute ~45% with identical 5x5-blurred look)
    uint n_slices = is_space ? 3u : 4u;
    uint n_steps = is_space ? 3u : 4u;
    float slice_step_ang = is_space ? 1.04719755 : 0.78539816;
    float base_ang = ign * slice_step_ang;
    float inv_steps = is_space ? 0.33333333 : 0.25;
    float vis_sum = 0.0;

    for (uint slice = 0u; slice < n_slices; ++slice) {
        float ang = base_ang + float(slice) * slice_step_ang;
        float2 dir2 = float2(cos(ang), sin(ang));
        float occ_p = 0.0;
        float occ_n = 0.0;
        for (uint st = 1u; st <= n_steps; ++st) {
            float frac_s = (float(st) - 0.35 + ign * 0.35) * inv_steps;
            int2 step_px = int2(round(dir2 * (px_rad * frac_s)));
            float4 qp = gtao_world_px(fc + step_px, full_dim);
            if (qp.w < 0.99985) {
                float3 dp = qp.xyz - P;
                float d2 = dot(dp, dp);
                if (d2 > 0.001 && d2 < world_rad * world_rad) {
                    float dd = sqrt(d2);
                    float fall = 1.0 - (dd / world_rad) * (dd / world_rad);
                    float elev = max(dot(N, dp / dd) - 0.10, 0.0);
                    occ_p = max(occ_p, elev * fall);
                }
            }
            float4 qn = gtao_world_px(fc - step_px, full_dim);
            if (qn.w < 0.99985) {
                float3 dn = qn.xyz - P;
                float d2 = dot(dn, dn);
                if (d2 > 0.001 && d2 < world_rad * world_rad) {
                    float dd = sqrt(d2);
                    float fall = 1.0 - (dd / world_rad) * (dd / world_rad);
                    float elev = max(dot(N, dn / dd) - 0.10, 0.0);
                    occ_n = max(occ_n, elev * fall);
                }
            }
        }
        float slice_occ = saturate((occ_p + occ_n) * 0.85);
        vis_sum += 1.0 - slice_occ;
    }
    float ao = pow(saturate(vis_sum * (is_space ? 0.33333333 : 0.25)), is_space ? 1.85 : 2.08);

    // P3/L2: 6/10-Step IGN-Jittered Screen-Space Sun Contact Micro-Shadows (SSCS)
    // Grounds armored hull terraces, turret rings, character boots, tank treads, boulders & bunker skirts
    float sun_contact = 1.0;
    float3 L = normalize(scene.sun_dir_intensity.xyz);
    if (scene.sun_dir_intensity.w > 0.05 && dot(N, L) > 0.04) {
        float reach = is_space ? clamp(cam_d * 0.055, 6.0, 52.0) : clamp(cam_d * 0.036, 0.75, 11.5);
        float3 tip_w = P + L * reach;
        float4 tip_c = mul_col(scene.view_proj, float4(tip_w, 1.0));
        if (tip_c.w > 0.05) {
            float2 tip_uv = float2(tip_c.x / tip_c.w * 0.5 + 0.5, 0.5 - tip_c.y / tip_c.w * 0.5);
            float2 tip_px = tip_uv * float2(full_dim);
            float2 ray_px = tip_px - float2(fc);
            float ray_len = length(ray_px);
            if (ray_len > (1.5 * px_scale)) {
                float max_px = (is_space ? 26.0 : 24.0) * px_scale;
                float clamped_len = min(ray_len, max_px);
                float clip_frac = clamped_len / ray_len;
                float2 dir_px = ray_px / ray_len;
                float hit = 0.0;
                uint sscs_steps = is_space ? 6u : 10u;
                float inv_sscs = is_space ? 0.16666667 : 0.10;
                for (uint k = 1u; k <= sscs_steps; ++k) {
                    float f = (float(k) - 0.15 - 0.70 * ign) * inv_sscs;
                    int2 sp = fc + int2(round(dir_px * (clamped_len * f)));
                    if (sp.x < 1 || sp.y < 1 || sp.x >= full_dim.x - 1 || sp.y >= full_dim.y - 1) break;
                    float4 qs = gtao_world_px(sp, full_dim);
                    if (qs.w >= 0.99985) continue;
                    float3 ray_p = P + L * (reach * f * clip_frac);
                    float ray_cam_d = length(ray_p - scene.cam_pos.xyz);
                    float surf_cam_d = length(qs.xyz - scene.cam_pos.xyz);
                    float diff = ray_cam_d - surf_cam_d;
                    float thick = max(reach * f * clip_frac * 0.45, is_space ? 1.8 : 0.30);
                    if (diff > (is_space ? 0.35 : 0.06) && diff < thick * 2.2) {
                        float h = smoothstep(is_space ? 0.35 : 0.06, is_space ? 1.15 : 0.24, diff)
                                * (1.0 - smoothstep(thick, thick * 2.2, diff));
                        hit = max(hit, h * (1.0 - 0.42 * f));
                    }
                }
                float dist_fade = is_space ? (1.0 - smoothstep(1400.0, 3200.0, cam_d)) : (1.0 - smoothstep(380.0, 1050.0, cam_d));
                sun_contact = 1.0 - hit * (is_space ? 0.44 : 0.54) * dist_fade;
            }
        }
    }
    dst_ao[gid.xy] = float4(ao, cam_d, sun_contact, 1.0);
}
