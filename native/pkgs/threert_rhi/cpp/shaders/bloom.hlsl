// Passes 4 & 5: Karis-Weighted HDR Bloom Downsample + 9-Tap Tent Upsample Pyramid (SM 6.6)
#include "common.hlsli"

cbuffer BloomCB : register(b0) {
    float inv_src_w;
    float inv_src_h;
    float threshold;
    float knee;
    uint  dst_w;
    uint  dst_h;
    uint  mode;
    uint  pad;
};

Texture2D<float4>   src_tex  : register(t0);
Texture2D<float4>   add_tex  : register(t1);
SamplerState        lin_samp : register(s0);
RWTexture2D<float4> dst_tex  : register(u0);

float3 soft_threshold(float3 c_in, float th, float kn) {
    float3 c = safe_hdr3(c_in, 64.0);
    float br = max(c.r, max(c.g, c.b));
    float rq = clamp(br - th + kn, 0.0, 2.0 * kn);
    float soft = (rq * rq) / max(4.0 * kn, 0.0001);
    float contrib = max(soft, br - th) / max(br, 0.0001);
    return c * max(contrib, 0.0);
}

float karis_weight(float3 c) {
    float l = dot(c, float3(0.2126, 0.7152, 0.0722));
    return 1.0 / (1.0 + l);
}

[numthreads(8, 8, 1)]
void cs_bloom(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= dst_w || gid.y >= dst_h) return;
    float2 uv = (float2(float(gid.x), float(gid.y)) + 0.5) / float2(float(dst_w), float(dst_h));
    float dx = inv_src_w;
    float dy = inv_src_h;
    float3 out_col = float3(0.0, 0.0, 0.0);

    if (mode == 0u) {
        float3 c0 = soft_threshold(src_tex.SampleLevel(lin_samp, uv, 0.0).rgb, threshold, knee);
        float3 c1 = soft_threshold(src_tex.SampleLevel(lin_samp, uv + float2(-dx, -dy), 0.0).rgb, threshold, knee);
        float3 c2 = soft_threshold(src_tex.SampleLevel(lin_samp, uv + float2( dx, -dy), 0.0).rgb, threshold, knee);
        float3 c3 = soft_threshold(src_tex.SampleLevel(lin_samp, uv + float2(-dx,  dy), 0.0).rgb, threshold, knee);
        float3 c4 = soft_threshold(src_tex.SampleLevel(lin_samp, uv + float2( dx,  dy), 0.0).rgb, threshold, knee);
        float w0 = karis_weight(c0) * 0.5;
        float w1 = karis_weight(c1) * 0.125;
        float w2 = karis_weight(c2) * 0.125;
        float w3 = karis_weight(c3) * 0.125;
        float w4 = karis_weight(c4) * 0.125;
        out_col = (c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3 + c4 * w4) / max(w0 + w1 + w2 + w3 + w4, 0.0001);
    } else if (mode == 1u) {
        float3 c0 = src_tex.SampleLevel(lin_samp, uv, 0.0).rgb;
        float3 c1 = src_tex.SampleLevel(lin_samp, uv + float2(-dx, -dy), 0.0).rgb;
        float3 c2 = src_tex.SampleLevel(lin_samp, uv + float2( dx, -dy), 0.0).rgb;
        float3 c3 = src_tex.SampleLevel(lin_samp, uv + float2(-dx,  dy), 0.0).rgb;
        float3 c4 = src_tex.SampleLevel(lin_samp, uv + float2( dx,  dy), 0.0).rgb;
        out_col = c0 * 0.36 + (c1 + c2 + c3 + c4) * 0.16;
    } else {
        float3 tent = float3(0.0, 0.0, 0.0);
        tent += src_tex.SampleLevel(lin_samp, uv + float2(-dx, -dy), 0.0).rgb * 1.0;
        tent += src_tex.SampleLevel(lin_samp, uv + float2(0.0, -dy), 0.0).rgb * 2.0;
        tent += src_tex.SampleLevel(lin_samp, uv + float2( dx, -dy), 0.0).rgb * 1.0;
        tent += src_tex.SampleLevel(lin_samp, uv + float2(-dx, 0.0), 0.0).rgb * 2.0;
        tent += src_tex.SampleLevel(lin_samp, uv,                    0.0).rgb * 4.0;
        tent += src_tex.SampleLevel(lin_samp, uv + float2( dx, 0.0), 0.0).rgb * 2.0;
        tent += src_tex.SampleLevel(lin_samp, uv + float2(-dx,  dy), 0.0).rgb * 1.0;
        tent += src_tex.SampleLevel(lin_samp, uv + float2(0.0,  dy), 0.0).rgb * 2.0;
        tent += src_tex.SampleLevel(lin_samp, uv + float2( dx,  dy), 0.0).rgb * 1.0;
        float3 base_c = add_tex.SampleLevel(lin_samp, uv, 0.0).rgb;
        out_col = base_c + tent * (1.0 / 16.0);
        // G6: Silky 12-tap horizontal anamorphic cinema lens streak on ultra-bright HDR emitters
        // (runs on the 1/8-res Karis-smoothed mip -> continuous bilinear overlap, zero blocky dots!)
        if (pad > 0u) {
            float streak_gain = float(pad) * 0.01;
            float3 s_sum = float3(0.0, 0.0, 0.0);
            [unroll]
            for (int si = 1; si <= 12; ++si) {
                float k = float(si) / 12.0;
                float du = k * 0.036;
                float3 cl = src_tex.SampleLevel(lin_samp, float2(saturate(uv.x - du), uv.y), 0.0).rgb;
                float3 cr = src_tex.SampleLevel(lin_samp, float2(saturate(uv.x + du), uv.y), 0.0).rgb;
                float pl = max(cl.r, max(cl.g, cl.b));
                float pr = max(cr.r, max(cr.g, cr.b));
                float3 wl = cl * smoothstep(0.32, 1.25, pl);
                float3 wr = cr * smoothstep(0.32, 1.25, pr);
                float3 wing_tint = lerp(float3(1.0, 1.0, 1.0), float3(0.68, 0.88, 1.22), k * 0.70);
                s_sum += (wl + wr) * wing_tint * (exp(-k * 2.45) * 0.072);
            }
            out_col += s_sum * streak_gain;
        }
    }

    dst_tex[gid.xy] = float4(out_col, 1.0);
}
