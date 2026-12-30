// Three-Rattle Native RHI — Phase 20 GPU Compute Mipmap Generator & BC7 Block Encoder (SM 6.6 Dual DXIL + Vulkan 1.3 SPIR-V)
//
// BC7 Mode 6 (4D PCA + 1-Step LS Endpoint Refinement + 4 P-Bit Search) and Mode 5 (Separate RGB + Alpha Rotation)
// algorithms adapted from IanCadle/synth-6k (MIT License, Copyright (c) 2026 Ian Cadle).
// Zero workgroup shared memory; operates on linear RGBA8 uint pixel ping-pong buffers -> D3D12 placed footprint uint4 blocks.

struct Bc7EncodePush {
    uint src_w;
    uint src_h;
    uint dst_w;
    uint dst_h;
    uint is_srgb;
    uint dst_block_offset;
    uint dst_row_stride_blocks;
    uint try_mode5;
};
#ifdef __spirv__
[[vk::push_constant]] Bc7EncodePush bc7_push;
#else
ConstantBuffer<Bc7EncodePush> bc7_push : register(b0);
#endif

StructuredBuffer<uint>    srcPixels : register(t0);
RWStructuredBuffer<uint>  dstPixels : register(u0);
RWStructuredBuffer<uint4> dstBlocks : register(u1);

float4 unpack_rgba8_255(uint p) {
    return float4(
        float(p & 255u),
        float((p >> 8u) & 255u),
        float((p >> 16u) & 255u),
        float((p >> 24u) & 255u)
    );
}

uint pack_rgba8_255(float4 c) {
    uint4 q = uint4(clamp(floor(c + 0.5), float4(0.0, 0.0, 0.0, 0.0), float4(255.0, 255.0, 255.0, 255.0)));
    return q.x | (q.y << 8u) | (q.z << 16u) | (q.w << 24u);
}

float3 srgb_to_linear(float3 s_in) {
    float3 s = clamp(s_in, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    float3 hi = pow(max((s + 0.055) / 1.055, float3(1e-7, 1e-7, 1e-7)), float3(2.4, 2.4, 2.4));
    float3 lo = s / 12.92;
    return float3(s.x <= 0.04045 ? lo.x : hi.x, s.y <= 0.04045 ? lo.y : hi.y, s.z <= 0.04045 ? lo.z : hi.z);
}

float3 linear_to_srgb(float3 c_in) {
    float3 c = clamp(c_in, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    float3 hi = 1.055 * pow(max(c, float3(1e-7, 1e-7, 1e-7)), float3(1.0 / 2.4, 1.0 / 2.4, 1.0 / 2.4)) - 0.055;
    float3 lo = c * 12.92;
    return float3(c.x <= 0.0031308 ? lo.x : hi.x, c.y <= 0.0031308 ? lo.y : hi.y, c.z <= 0.0031308 ? lo.z : hi.z);
}

[numthreads(8, 8, 1)]
void cs_bc7_downsample(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= bc7_push.dst_w || tid.y >= bc7_push.dst_h) return;
    uint sw = bc7_push.src_w;
    uint sh = bc7_push.src_h;
    uint sx0 = min(tid.x * 2u, sw - 1u);
    uint sy0 = min(tid.y * 2u, sh - 1u);
    uint sx1 = min(tid.x * 2u + 1u, sw - 1u);
    uint sy1 = min(tid.y * 2u + 1u, sh - 1u);

    float4 c00 = unpack_rgba8_255(srcPixels[sy0 * sw + sx0]);
    float4 c10 = unpack_rgba8_255(srcPixels[sy0 * sw + sx1]);
    float4 c01 = unpack_rgba8_255(srcPixels[sy1 * sw + sx0]);
    float4 c11 = unpack_rgba8_255(srcPixels[sy1 * sw + sx1]);

    if (bc7_push.is_srgb != 0u) {
        c00.rgb = srgb_to_linear(c00.rgb * (1.0 / 255.0));
        c10.rgb = srgb_to_linear(c10.rgb * (1.0 / 255.0));
        c01.rgb = srgb_to_linear(c01.rgb * (1.0 / 255.0));
        c11.rgb = srgb_to_linear(c11.rgb * (1.0 / 255.0));
        float4 avg = 0.25 * (c00 + c10 + c01 + c11);
        avg.rgb = linear_to_srgb(avg.rgb) * 255.0;
        dstPixels[tid.y * bc7_push.dst_w + tid.x] = pack_rgba8_255(avg);
    } else {
        float4 avg = 0.25 * (c00 + c10 + c01 + c11);
        dstPixels[tid.y * bc7_push.dst_w + tid.x] = pack_rgba8_255(avg);
    }
}

static const float W4_F[16] = {
    0.0, 4.0, 9.0, 13.0, 17.0, 21.0, 26.0, 30.0,
    34.0, 38.0, 43.0, 47.0, 51.0, 55.0, 60.0, 64.0
};
static const float W2_F[4] = { 0.0, 21.0, 43.0, 64.0 };

void or_word(inout uint4 w, uint idx, uint val) {
    if (idx == 0u) w.x |= val;
    else if (idx == 1u) w.y |= val;
    else if (idx == 2u) w.z |= val;
    else w.w |= val;
}

void put_bits(inout uint4 w, inout uint pos, uint val, uint nbits) {
    uint wi = pos >> 5u;
    uint bo = pos & 31u;
    uint mask = (1u << nbits) - 1u;
    uint v = val & mask;
    or_word(w, wi, v << bo);
    if (bo + nbits > 32u) {
        or_word(w, wi + 1u, v >> (32u - bo));
    }
    pos += nbits;
}

struct Bc7Cand {
    uint4 bits;
    float err;
};

// BC7 Mode 6: 1 subset, 7-bit RGBA endpoints, 2 unique P-bits (effective 8-bit parity), 4-bit indices
Bc7Cand encode_bc7_mode6(float4 px[16], float4 chW) {
    float4 mu = float4(0.0, 0.0, 0.0, 0.0);
    [unroll]
    for (uint i = 0u; i < 16u; ++i) mu += px[i];
    mu *= 0.0625;

    float4 dSeed = float4(0.0, 0.0, 0.0, 0.0);
    float dSeedLen2 = 0.0;
    [unroll]
    for (uint i = 0u; i < 16u; ++i) {
        float4 d = (px[i] - mu) * chW;
        float dl2 = dot(d, d);
        if (dl2 > dSeedLen2) {
            dSeedLen2 = dl2;
            dSeed = d;
        }
    }
    float4 dir = (dSeedLen2 > 1e-6) ? (dSeed * rsqrt(dSeedLen2)) : float4(0.5, 0.5, 0.5, 0.5);
    float4 seedDir = dir;
    [unroll]
    for (uint it = 0u; it < 3u; ++it) {
        float4 acc = float4(0.0, 0.0, 0.0, 0.0);
        [unroll]
        for (uint i = 0u; i < 16u; ++i) {
            float4 d = (px[i] - mu) * chW;
            acc += d * dot(d, dir);
        }
        float l2 = dot(acc, acc);
        dir = (l2 > 1e-6) ? (acc * rsqrt(l2)) : seedDir;
    }

    float tMin = 1e9;
    float tMax = -1e9;
    [unroll]
    for (uint i = 0u; i < 16u; ++i) {
        float t = dot((px[i] - mu) * chW, dir);
        tMin = min(tMin, t);
        tMax = max(tMax, t);
    }
    float4 invW = float4(1.0, 1.0, 1.0, 1.0) / max(chW, float4(1e-4, 1e-4, 1e-4, 1e-4));
    float4 ep0 = clamp(mu + dir * tMin * invW, float4(0.0, 0.0, 0.0, 0.0), float4(255.0, 255.0, 255.0, 255.0));
    float4 ep1 = clamp(mu + dir * tMax * invW, float4(0.0, 0.0, 0.0, 0.0), float4(255.0, 255.0, 255.0, 255.0));

    // 1-step least-squares endpoint refinement
    float4 dSpan = (ep1 - ep0) * chW;
    float dLen2 = dot(dSpan, dSpan);
    if (dLen2 > 1e-4) {
        float a00 = 0.0, a01 = 0.0, a11 = 0.0;
        float4 b0 = float4(0.0, 0.0, 0.0, 0.0);
        float4 b1 = float4(0.0, 0.0, 0.0, 0.0);
        [unroll]
        for (uint i = 0u; i < 16u; ++i) {
            float u = clamp(dot((px[i] - ep0) * chW, dSpan) / dLen2, 0.0, 1.0);
            uint q = uint(round(u * 15.0));
            float w = W4_F[q] * (1.0 / 64.0);
            float omw = 1.0 - w;
            a00 += omw * omw;
            a01 += omw * w;
            a11 += w * w;
            b0 += omw * px[i];
            b1 += w * px[i];
        }
        float det = a00 * a11 - a01 * a01;
        if (det > 1e-4) {
            float invD = 1.0 / det;
            ep0 = clamp((a11 * b0 - a01 * b1) * invD, float4(0.0, 0.0, 0.0, 0.0), float4(255.0, 255.0, 255.0, 255.0));
            ep1 = clamp((a00 * b1 - a01 * b0) * invD, float4(0.0, 0.0, 0.0, 0.0), float4(255.0, 255.0, 255.0, 255.0));
        }
    }

    float bestErr = 1e30;
    uint4 bestE0 = uint4(0u, 0u, 0u, 0u);
    uint4 bestE1 = uint4(0u, 0u, 0u, 0u);
    uint bestP0 = 0u;
    uint bestP1 = 0u;
    uint bestIdx[16];
    [unroll]
    for (uint i = 0u; i < 16u; ++i) bestIdx[i] = 0u;

    [unroll]
    for (uint pBits = 0u; pBits < 4u; ++pBits) {
        uint p0 = pBits & 1u;
        uint p1 = (pBits >> 1u) & 1u;
        uint4 q0 = uint4(clamp(floor((ep0 - float(p0)) * 0.5 + 0.5), float4(0.0, 0.0, 0.0, 0.0), float4(127.0, 127.0, 127.0, 127.0)));
        uint4 q1 = uint4(clamp(floor((ep1 - float(p1)) * 0.5 + 0.5), float4(0.0, 0.0, 0.0, 0.0), float4(127.0, 127.0, 127.0, 127.0)));
        float4 f0 = float4((q0 << 1u) | p0);
        float4 f1 = float4((q1 << 1u) | p1);
        float4 span = (f1 - f0) * chW;
        float sl2 = dot(span, span);
        float totErr = 0.0;
        uint curIdx[16];
        [unroll]
        for (uint i = 0u; i < 16u; ++i) {
            float u = sl2 > 1e-4 ? clamp(dot((px[i] - f0) * chW, span) / sl2, 0.0, 1.0) : 0.0;
            uint q = min(uint(floor(u * 15.0 + 0.5)), 15u);
            uint qBest = q;
            float eBest = 1e30;
            uint qLo = q > 0u ? q - 1u : 0u;
            uint qHi = q < 15u ? q + 1u : 15u;
            for (uint qc = qLo; qc <= qHi; ++qc) {
                float w = W4_F[qc];
                float4 rec = floor(((64.0 - w) * f0 + w * f1 + 32.0) * (1.0 / 64.0));
                float4 diff = (px[i] - rec) * chW;
                float err = dot(diff, diff);
                if (err < eBest) { eBest = err; qBest = qc; }
            }
            curIdx[i] = qBest;
            totErr += eBest;
        }
        if (totErr < bestErr) {
            bestErr = totErr;
            bestE0 = q0;
            bestE1 = q1;
            bestP0 = p0;
            bestP1 = p1;
            [unroll]
            for (uint i = 0u; i < 16u; ++i) bestIdx[i] = curIdx[i];
        }
    }

    if (bestIdx[0] >= 8u) {
        uint4 tmpE = bestE0; bestE0 = bestE1; bestE1 = tmpE;
        uint tmpP = bestP0; bestP0 = bestP1; bestP1 = tmpP;
        [unroll]
        for (uint i = 0u; i < 16u; ++i) bestIdx[i] = 15u - bestIdx[i];
    }

    uint4 outBits = uint4(0u, 0u, 0u, 0u);
    uint pos = 0u;
    put_bits(outBits, pos, 0x40u, 7u);
    put_bits(outBits, pos, bestE0.x, 7u);
    put_bits(outBits, pos, bestE1.x, 7u);
    put_bits(outBits, pos, bestE0.y, 7u);
    put_bits(outBits, pos, bestE1.y, 7u);
    put_bits(outBits, pos, bestE0.z, 7u);
    put_bits(outBits, pos, bestE1.z, 7u);
    put_bits(outBits, pos, bestE0.w, 7u);
    put_bits(outBits, pos, bestE1.w, 7u);
    put_bits(outBits, pos, bestP0, 1u);
    put_bits(outBits, pos, bestP1, 1u);
    put_bits(outBits, pos, bestIdx[0], 3u);
    [unroll]
    for (uint i = 1u; i < 16u; ++i) put_bits(outBits, pos, bestIdx[i], 4u);

    Bc7Cand res;
    res.bits = outBits;
    res.err = bestErr;
    return res;
}

// BC7 Mode 5: Separate 7-bit RGB + 8-bit Alpha with 2-bit color & 2-bit alpha indices (rot=0..3)
Bc7Cand encode_bc7_mode5(float4 px[16], float4 chW, uint rot) {
    float3 rgb[16];
    float alp[16];
    float3 wRgb = chW.xyz;
    float wAlp = chW.w;
    if (rot == 1u) { wRgb = float3(chW.w, chW.y, chW.z); wAlp = chW.x; }
    else if (rot == 2u) { wRgb = float3(chW.x, chW.w, chW.z); wAlp = chW.y; }
    else if (rot == 3u) { wRgb = float3(chW.x, chW.y, chW.w); wAlp = chW.z; }

    float3 mu = float3(0.0, 0.0, 0.0);
    float aMin = 255.0;
    float aMax = 0.0;
    [unroll]
    for (uint i = 0u; i < 16u; ++i) {
        float4 p = px[i];
        float3 c = p.xyz;
        float a = p.w;
        if (rot == 1u) { c = float3(p.w, p.y, p.z); a = p.x; }
        else if (rot == 2u) { c = float3(p.x, p.w, p.z); a = p.y; }
        else if (rot == 3u) { c = float3(p.x, p.y, p.w); a = p.z; }
        rgb[i] = c;
        alp[i] = a;
        mu += c;
        aMin = min(aMin, a);
        aMax = max(aMax, a);
    }
    mu *= 0.0625;

    float3 dSeed = float3(0.0, 0.0, 0.0);
    float dSeedLen2 = 0.0;
    [unroll]
    for (uint i = 0u; i < 16u; ++i) {
        float3 d = (rgb[i] - mu) * wRgb;
        float dl2 = dot(d, d);
        if (dl2 > dSeedLen2) { dSeedLen2 = dl2; dSeed = d; }
    }
    float3 dir = (dSeedLen2 > 1e-6) ? (dSeed * rsqrt(dSeedLen2)) : float3(0.57735, 0.57735, 0.57735);
    float3 seedDir = dir;
    [unroll]
    for (uint it = 0u; it < 3u; ++it) {
        float3 acc = float3(0.0, 0.0, 0.0);
        [unroll]
        for (uint i = 0u; i < 16u; ++i) {
            float3 d = (rgb[i] - mu) * wRgb;
            acc += d * dot(d, dir);
        }
        float l2 = dot(acc, acc);
        dir = (l2 > 1e-6) ? (acc * rsqrt(l2)) : seedDir;
    }

    float tMin = 1e9, tMax = -1e9;
    [unroll]
    for (uint i = 0u; i < 16u; ++i) {
        float t = dot((rgb[i] - mu) * wRgb, dir);
        tMin = min(tMin, t);
        tMax = max(tMax, t);
    }
    float3 invW = float3(1.0, 1.0, 1.0) / max(wRgb, float3(1e-4, 1e-4, 1e-4));
    float3 ep0 = clamp(mu + dir * tMin * invW, float3(0.0, 0.0, 0.0), float3(255.0, 255.0, 255.0));
    float3 ep1 = clamp(mu + dir * tMax * invW, float3(0.0, 0.0, 0.0), float3(255.0, 255.0, 255.0));

    float3 dSpan = (ep1 - ep0) * wRgb;
    float dLen2 = dot(dSpan, dSpan);
    if (dLen2 > 1e-4) {
        float a00 = 0.0, a01 = 0.0, a11 = 0.0;
        float3 b0 = float3(0.0, 0.0, 0.0), b1 = float3(0.0, 0.0, 0.0);
        [unroll]
        for (uint i = 0u; i < 16u; ++i) {
            float u = clamp(dot((rgb[i] - ep0) * wRgb, dSpan) / dLen2, 0.0, 1.0);
            uint q = uint(round(u * 3.0));
            float w = W2_F[q] * (1.0 / 64.0);
            float omw = 1.0 - w;
            a00 += omw * omw; a01 += omw * w; a11 += w * w;
            b0 += omw * rgb[i]; b1 += w * rgb[i];
        }
        float det = a00 * a11 - a01 * a01;
        if (det > 1e-4) {
            float invD = 1.0 / det;
            ep0 = clamp((a11 * b0 - a01 * b1) * invD, float3(0.0, 0.0, 0.0), float3(255.0, 255.0, 255.0));
            ep1 = clamp((a00 * b1 - a01 * b0) * invD, float3(0.0, 0.0, 0.0), float3(255.0, 255.0, 255.0));
        }
    }

    float ea0 = aMin, ea1 = aMax;
    float aSpan = ea1 - ea0;
    if (aSpan > 1e-3) {
        float a00 = 0.0, a01 = 0.0, a11 = 0.0, b0 = 0.0, b1 = 0.0;
        float invA = 1.0 / aSpan;
        [unroll]
        for (uint i = 0u; i < 16u; ++i) {
            uint q = uint(round(clamp((alp[i] - ea0) * invA, 0.0, 1.0) * 3.0));
            float w = W2_F[q] * (1.0 / 64.0);
            float omw = 1.0 - w;
            a00 += omw * omw; a01 += omw * w; a11 += w * w;
            b0 += omw * alp[i]; b1 += w * alp[i];
        }
        float det = a00 * a11 - a01 * a01;
        if (det > 1e-4) {
            float invD = 1.0 / det;
            ea0 = clamp((a11 * b0 - a01 * b1) * invD, 0.0, 255.0);
            ea1 = clamp((a00 * b1 - a01 * b0) * invD, 0.0, 255.0);
        }
    }

    uint3 q0 = uint3(clamp(floor(ep0 * (127.0 / 255.0) + 0.5), float3(0.0, 0.0, 0.0), float3(127.0, 127.0, 127.0)));
    uint3 q1 = uint3(clamp(floor(ep1 * (127.0 / 255.0) + 0.5), float3(0.0, 0.0, 0.0), float3(127.0, 127.0, 127.0)));
    float3 f0 = float3((q0 << 1u) | (q0 >> 6u));
    float3 f1 = float3((q1 << 1u) | (q1 >> 6u));
    uint qa0 = uint(clamp(round(ea0), 0.0, 255.0));
    uint qa1 = uint(clamp(round(ea1), 0.0, 255.0));
    float fa0 = float(qa0);
    float fa1 = float(qa1);

    uint idxC[16];
    uint idxA[16];
    float totErr = 0.0;
    [unroll]
    for (uint i = 0u; i < 16u; ++i) {
        uint bestC = 0u; float eBestC = 1e30;
        [unroll]
        for (uint qc = 0u; qc < 4u; ++qc) {
            float w = W2_F[qc];
            float3 rec = floor(((64.0 - w) * f0 + w * f1 + 32.0) * (1.0 / 64.0));
            float3 diff = (rgb[i] - rec) * wRgb;
            float err = dot(diff, diff);
            if (err < eBestC) { eBestC = err; bestC = qc; }
        }
        idxC[i] = bestC;
        totErr += eBestC;

        uint bestA = 0u; float eBestA = 1e30;
        [unroll]
        for (uint qa = 0u; qa < 4u; ++qa) {
            float w = W2_F[qa];
            float rec = floor(((64.0 - w) * fa0 + w * fa1 + 32.0) * (1.0 / 64.0));
            float diff = (alp[i] - rec) * wAlp;
            float err = diff * diff;
            if (err < eBestA) { eBestA = err; bestA = qa; }
        }
        idxA[i] = bestA;
        totErr += eBestA;
    }

    if (idxC[0] >= 2u) {
        uint3 tmp = q0; q0 = q1; q1 = tmp;
        [unroll]
        for (uint i = 0u; i < 16u; ++i) idxC[i] = 3u - idxC[i];
    }
    if (idxA[0] >= 2u) {
        uint tmp = qa0; qa0 = qa1; qa1 = tmp;
        [unroll]
        for (uint i = 0u; i < 16u; ++i) idxA[i] = 3u - idxA[i];
    }

    uint4 outBits = uint4(0u, 0u, 0u, 0u);
    uint pos = 0u;
    put_bits(outBits, pos, 0x20u, 6u);
    put_bits(outBits, pos, rot, 2u);
    put_bits(outBits, pos, q0.x, 7u);
    put_bits(outBits, pos, q1.x, 7u);
    put_bits(outBits, pos, q0.y, 7u);
    put_bits(outBits, pos, q1.y, 7u);
    put_bits(outBits, pos, q0.z, 7u);
    put_bits(outBits, pos, q1.z, 7u);
    put_bits(outBits, pos, qa0, 8u);
    put_bits(outBits, pos, qa1, 8u);
    put_bits(outBits, pos, idxC[0], 1u);
    [unroll]
    for (uint i = 1u; i < 16u; ++i) put_bits(outBits, pos, idxC[i], 2u);
    put_bits(outBits, pos, idxA[0], 1u);
    [unroll]
    for (uint i = 1u; i < 16u; ++i) put_bits(outBits, pos, idxA[i], 2u);

    Bc7Cand res;
    res.bits = outBits;
    res.err = totErr;
    return res;
}

[numthreads(8, 8, 1)]
void cs_bc7_encode(uint3 tid : SV_DispatchThreadID) {
    uint sw = bc7_push.src_w;
    uint sh = bc7_push.src_h;
    uint bw = (sw + 3u) >> 2u;
    uint bh = (sh + 3u) >> 2u;
    if (tid.x >= bw || tid.y >= bh) return;

    float4 px[16];
    float aMin = 255.0;
    float aMax = 0.0;
    [unroll]
    for (uint ly = 0u; ly < 4u; ++ly) {
        uint sy = min(tid.y * 4u + ly, sh - 1u);
        [unroll]
        for (uint lx = 0u; lx < 4u; ++lx) {
            uint sx = min(tid.x * 4u + lx, sw - 1u);
            float4 c = unpack_rgba8_255(srcPixels[sy * sw + sx]);
            px[ly * 4u + lx] = c;
            aMin = min(aMin, c.w);
            aMax = max(aMax, c.w);
        }
    }

    // Perceptual RGB weights for sRGB color maps; uniform weights for linear normal/surface maps
    float4 chW = (bc7_push.is_srgb != 0u)
        ? float4(0.88, 1.15, 0.72, (aMax - aMin > 1.0) ? 1.0 : 0.25)
        : float4(1.0, 1.0, 1.0, 1.0);

    Bc7Cand best = encode_bc7_mode6(px, chW);
    // For uncorrelated alpha or linear packed PBR channels (Normal XY + Roughness + AO), test Mode 5 rotations
    if (bc7_push.try_mode5 != 0u && ((aMax - aMin > 12.0) || (bc7_push.is_srgb == 0u))) {
        Bc7Cand c0 = encode_bc7_mode5(px, chW, 0u);
        if (c0.err < best.err) best = c0;
        if (bc7_push.is_srgb == 0u) {
            Bc7Cand c1 = encode_bc7_mode5(px, chW, 1u);
            if (c1.err < best.err) best = c1;
            Bc7Cand c2 = encode_bc7_mode5(px, chW, 2u);
            if (c2.err < best.err) best = c2;
            Bc7Cand c3 = encode_bc7_mode5(px, chW, 3u);
            if (c3.err < best.err) best = c3;
        }
    }

    dstBlocks[bc7_push.dst_block_offset + tid.y * bc7_push.dst_row_stride_blocks + tid.x] = best.bits;
}
