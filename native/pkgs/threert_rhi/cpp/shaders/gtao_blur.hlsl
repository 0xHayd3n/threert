// Pass 3d: 5x5 Depth-Aware Bilateral GTAO Denoise Compute Shader

Texture2D<float4>   src_ao : register(t0);
RWTexture2D<float4> dst_ao : register(u0);

[numthreads(8, 8, 1)]
void cs_gtao_blur(uint3 gid : SV_DispatchThreadID) {
    uint w, h;
    dst_ao.GetDimensions(w, h);
    int2 dim = int2(int(w), int(h));
    if (int(gid.x) >= dim.x || int(gid.y) >= dim.y) return;

    int2 cxy = int2(int(gid.x), int(gid.y));
    float4 center = src_ao.Load(int3(cxy, 0));
    if (center.y > 900.0) {
        dst_ao[gid.xy] = float4(1.0, center.y, 0.0, 1.0);
        return;
    }
    float inv_sig = 1.0 / max(center.y * 0.042, 0.22);
    float sum = 0.0;
    float wsum = 0.0;
    [unroll]
    for (int dy = -2; dy <= 2; ++dy) {
        [unroll]
        for (int dx = -2; dx <= 2; ++dx) {
            int2 p = clamp(cxy + int2(dx, dy), int2(0, 0), dim - int2(1, 1));
            float4 s = src_ao.Load(int3(p, 0));
            float sp_w = exp(-float(dx * dx + dy * dy) * 0.22);
            float dp_w = exp(-abs(s.y - center.y) * inv_sig);
            float wt = sp_w * dp_w;
            sum += s.x * wt;
            wsum += wt;
        }
    }
    float out_ao = sum / max(wsum, 1e-4);
    dst_ao[gid.xy] = float4(clamp(out_ao, 0.12, 1.0), center.y, 0.0, 1.0);
}
