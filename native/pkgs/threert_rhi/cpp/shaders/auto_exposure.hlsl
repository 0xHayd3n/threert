// D5: 256-Bin Log-Luminance Histogram Auto-Exposure + Temporal Eye Adaptation (SM 6.6)
// Dual-compiled via DXC to DXIL (DX12) and Vulkan 1.3 SPIR-V.
#include "common.hlsli"

cbuffer SceneCB : register(b0) {
    SceneParams scene;
};

Texture2D<float4>         hdr_in       : register(t0);
RWStructuredBuffer<uint>  hist_buf     : register(u0);
RWStructuredBuffer<float> exposure_buf : register(u1);

static const float MIN_LOG2_LUMA = -9.0;
static const float MAX_LOG2_LUMA =  4.0;
static const float INV_LOG2_SPAN =  1.0 / (MAX_LOG2_LUMA - MIN_LOG2_LUMA);

groupshared uint s_hist[256];

[numthreads(16, 16, 1)]
void cs_luma_histogram(uint3 gid : SV_DispatchThreadID, uint gidx : SV_GroupIndex) {
    s_hist[gidx] = 0u;
    GroupMemoryBarrierWithGroupSync();

    uint w, h;
    hdr_in.GetDimensions(w, h);
    uint2 px = gid.xy * 2u;
    if (px.x < w && px.y < h) {
        float3 c = safe_hdr3(hdr_in.Load(int3(int2(px), 0)).rgb, 64.0);
        float luma = dot(c, float3(0.2126, 0.7152, 0.0722));
        uint bin = 0u;
        if (luma >= 0.0015) {
            float log_l = clamp((log2(luma) - MIN_LOG2_LUMA) * INV_LOG2_SPAN, 0.0, 1.0);
            bin = min(255u, 1u + uint(log_l * 254.0 + 0.5));
        }
        InterlockedAdd(s_hist[bin], 1u);
    }

    GroupMemoryBarrierWithGroupSync();
    uint local_cnt = s_hist[gidx];
    if (local_cnt > 0u) {
        InterlockedAdd(hist_buf[gidx], local_cnt);
    }
}

[numthreads(256, 1, 1)]
void cs_luma_adapt(uint gidx : SV_GroupIndex) {
    uint cnt = hist_buf[gidx];
    s_hist[gidx] = cnt;
    hist_buf[gidx] = 0u;
    GroupMemoryBarrierWithGroupSync();

    if (gidx != 0u) return;

    // Total non-void pixel count (exclude bin 0 deep-space void so space never washes to grey!)
    uint total_lit = 0u;
    for (uint i = 1u; i < 256u; ++i) {
        total_lit += s_hist[i];
    }

    float prev_exp = exposure_buf[0];
    if (isnan(prev_exp) || isinf(prev_exp) || prev_exp < 0.25 || prev_exp > 4.0 || scene.temporal_meta.w != 0u) {
        prev_exp = 1.0;
    }

    float target_exp = 1.0;
    if (total_lit >= 64u) {
        // Trimmed mean excluding bottom 10% shadow noise & top 5% blinding laser/reactor spikes
        uint lo_cut = (total_lit * 10u) / 100u;
        uint hi_cut = (total_lit * 95u) / 100u;
        uint seen = 0u;
        float sum_log = 0.0;
        float sum_w = 0.0;
        for (uint i = 1u; i < 256u; ++i) {
            uint c = s_hist[i];
            if (c == 0u) continue;
            uint s0 = seen;
            uint s1 = seen + c;
            seen = s1;
            uint k0 = max(s0, lo_cut);
            uint k1 = min(s1, hi_cut);
            if (k1 > k0) {
                float w = float(k1 - k0);
                float bin_log = MIN_LOG2_LUMA + (float(i - 1u) / 254.0) * (MAX_LOG2_LUMA - MIN_LOG2_LUMA);
                sum_log += bin_log * w;
                sum_w += w;
            }
        }
        if (sum_w > 1.0) {
            float avg_luma = exp2(sum_log / sum_w);
            bool is_space = ((scene.feature_flags & 32u) != 0u) || ((scene.feature_flags & 256u) != 0u);
            bool is_land  = ((scene.feature_flags & 128u) != 0u);
            float key_val = is_space ? 0.14 : (is_land ? 0.20 : 0.16);
            // Gentle cinematic eye-adaptation envelope preserving calibrated HDR exposure
            float raw_ratio = key_val / max(avg_luma, 0.025);
            target_exp = clamp(pow(max(raw_ratio, 0.01), 0.34), 0.78, 1.26);
        }
    }

    float dt = clamp(scene.camera_params.w * 0.001, 0.004, 0.08);
    float speed = (target_exp < prev_exp) ? 3.8 : 1.75;
    float alpha = 1.0 - exp(-dt * speed);
    exposure_buf[0] = clamp(lerp(prev_exp, target_exp, alpha), 0.78, 1.26);
}
