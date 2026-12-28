// Three-Rattle RHI Phase 0 HLSL Shader Model 6.6 Smoke Pipeline
// Compiled by DXC to BOTH DXIL (DX12) and SPIR-V (Vulkan 1.3 with standard NVRHI t0/s128/b256/u384 shifts).

struct SmokeParams {
    float4 viewport_time; // xy = width, height; z = time_sec; w = hdr_scale
};

ConstantBuffer<SmokeParams> g_Params : register(b0, space0);
RWStructuredBuffer<float4> g_ComputeOut : register(u0, space0);

struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

VSOut VSMain(uint vid : SV_VertexID) {
    // Fullscreen triangle covering [-1, 1] without vertex buffers
    float2 uv = float2((vid << 1) & 2, vid & 2);
    VSOut o;
    o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    o.uv = uv;
    return o;
}

float4 PSMain(VSOut i) : SV_Target0 {
    float t = g_Params.viewport_time.z;
    float2 uv = i.uv;

    // Deep orbital space backdrop + tactical horizon grid + glowing core reticle
    float3 topCol = float3(0.02, 0.05, 0.14);
    float3 botCol = float3(0.08, 0.22, 0.42);
    float3 col = lerp(topCol, botCol, saturate(uv.y * 1.15));

    float2 centered = (uv - 0.5) * float2(g_Params.viewport_time.x / max(g_Params.viewport_time.y, 1.0), 1.0);
    float r = length(centered);
    float ring = exp(-pow((r - 0.28) * 28.0, 2.0));
    float core = exp(-r * 6.5);

    float2 grid = abs(frac(uv * 16.0 - 0.5) - 0.5) / fwidth(uv * 16.0);
    float lineMask = 1.0 - saturate(min(grid.x, grid.y));

    float pulse = 0.75 + 0.25 * sin(t * 2.5);
    col += float3(0.10, 0.48, 0.85) * lineMask * 0.18;
    col += float3(0.18, 0.78, 1.00) * ring * 1.15 * pulse;
    col += float3(1.00, 0.62, 0.22) * core * 0.85;

    return float4(saturate(col * g_Params.viewport_time.w), 1.0);
}

[numthreads(64, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    if (tid.x < 64u) {
        float phase = g_Params.viewport_time.z + float(tid.x) * 0.125;
        g_ComputeOut[tid.x] = float4(sin(phase), cos(phase), float(tid.x) / 63.0, 1.0);
    }
}
