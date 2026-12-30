// three.rt (3RT) Native DX12 / Vulkan 1.3 RHI Benchmark & Live Showcase Runner
// 100% procedural, zero external assets, strictly application-agnostic.
// Exercises Phases 1–24 of `threert_rhi`: DX12 Agility SDK + Vulkan 1.3 SPIR-V,
// 65,536-instance GPU pose interpolation + MDI, GPU Compute BC7 Mode 5/6 auto-transcoding,
// GPU Compute SDF + Surface Nets mesh extraction, GPU 2-bone skeletal IK,
// 2-level Virtual Terrain Clipmap, GPU Compute Flora scatter (32K), DXR 1.1 RT reflections/shadows,
// Four 4K virtual shadow clipmaps, Brixel GI, Volumetric 3D Clouds, Multi-Vendor Upscalers, and AgX HDR.

#include "rhi_api.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <string>
#include <vector>

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTau = 6.28318530717958647692f;

struct Vec3 {
    float x, y, z;
};

inline Vec3 v_sub(Vec3 a, Vec3 b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
inline Vec3 v_add(Vec3 a, Vec3 b) { return { a.x + b.x, a.y + b.y, a.z + b.z }; }
inline Vec3 v_mul(Vec3 a, float s) { return { a.x * s, a.y * s, a.z * s }; }
inline float v_dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 v_cross(Vec3 a, Vec3 b) {
    return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x };
}
inline Vec3 v_norm(Vec3 a) {
    float l = std::sqrt(v_dot(a, a));
    return (l > 1e-6f) ? v_mul(a, 1.0f / l) : Vec3{ 0.0f, 1.0f, 0.0f };
}

void mat4_identity(float m[16]) {
    std::memset(m, 0, sizeof(float) * 16);
    m[0] = m[5] = m[10] = m[15] = 1.0f;
}

void mat4_mul(const float a[16], const float b[16], float out[16]) {
    float r[16];
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            r[col * 4 + row] =
                a[0 * 4 + row] * b[col * 4 + 0] +
                a[1 * 4 + row] * b[col * 4 + 1] +
                a[2 * 4 + row] * b[col * 4 + 2] +
                a[3 * 4 + row] * b[col * 4 + 3];
        }
    }
    std::memcpy(out, r, sizeof(r));
}

bool mat4_invert(const float m[16], float invOut[16]) {
    double inv[16];
    inv[0] = (double)m[5]*m[10]*m[15] - (double)m[5]*m[11]*m[14] - (double)m[9]*m[6]*m[15]
           + (double)m[9]*m[7]*m[14] + (double)m[13]*m[6]*m[11] - (double)m[13]*m[7]*m[10];
    inv[4] = -(double)m[4]*m[10]*m[15] + (double)m[4]*m[11]*m[14] + (double)m[8]*m[6]*m[15]
           - (double)m[8]*m[7]*m[14] - (double)m[12]*m[6]*m[11] + (double)m[12]*m[7]*m[10];
    inv[8] = (double)m[4]*m[9]*m[15] - (double)m[4]*m[11]*m[13] - (double)m[8]*m[5]*m[15]
           + (double)m[8]*m[7]*m[13] + (double)m[12]*m[5]*m[11] - (double)m[12]*m[7]*m[9];
    inv[12] = -(double)m[4]*m[9]*m[14] + (double)m[4]*m[10]*m[13] + (double)m[8]*m[5]*m[14]
            - (double)m[8]*m[6]*m[13] - (double)m[12]*m[5]*m[10] + (double)m[12]*m[6]*m[9];
    inv[1] = -(double)m[1]*m[10]*m[15] + (double)m[1]*m[11]*m[14] + (double)m[9]*m[2]*m[15]
           - (double)m[9]*m[3]*m[14] - (double)m[13]*m[2]*m[11] + (double)m[13]*m[3]*m[10];
    inv[5] = (double)m[0]*m[10]*m[15] - (double)m[0]*m[11]*m[14] - (double)m[8]*m[2]*m[15]
           + (double)m[8]*m[3]*m[14] + (double)m[12]*m[2]*m[11] - (double)m[12]*m[3]*m[10];
    inv[9] = -(double)m[0]*m[9]*m[15] + (double)m[0]*m[11]*m[13] + (double)m[8]*m[1]*m[15]
           - (double)m[8]*m[3]*m[13] - (double)m[12]*m[1]*m[11] + (double)m[12]*m[3]*m[9];
    inv[13] = (double)m[0]*m[9]*m[14] - (double)m[0]*m[10]*m[13] - (double)m[8]*m[1]*m[14]
            + (double)m[8]*m[2]*m[13] + (double)m[12]*m[1]*m[10] - (double)m[12]*m[2]*m[9];
    inv[2] = (double)m[1]*m[6]*m[15] - (double)m[1]*m[7]*m[14] - (double)m[5]*m[2]*m[15]
           + (double)m[5]*m[3]*m[14] + (double)m[13]*m[2]*m[7] - (double)m[13]*m[3]*m[6];
    inv[6] = -(double)m[0]*m[6]*m[15] + (double)m[0]*m[7]*m[14] + (double)m[4]*m[2]*m[15]
           - (double)m[4]*m[3]*m[14] - (double)m[12]*m[2]*m[7] + (double)m[12]*m[3]*m[6];
    inv[10] = (double)m[0]*m[5]*m[15] - (double)m[0]*m[7]*m[13] - (double)m[4]*m[1]*m[15]
            + (double)m[4]*m[3]*m[13] + (double)m[12]*m[1]*m[7] - (double)m[12]*m[3]*m[5];
    inv[14] = -(double)m[0]*m[5]*m[14] + (double)m[0]*m[6]*m[13] + (double)m[4]*m[1]*m[14]
            - (double)m[4]*m[2]*m[13] - (double)m[12]*m[1]*m[6] + (double)m[12]*m[2]*m[5];
    inv[3] = -(double)m[1]*m[6]*m[11] + (double)m[1]*m[7]*m[10] + (double)m[5]*m[2]*m[11]
           - (double)m[5]*m[3]*m[10] - (double)m[9]*m[2]*m[7] + (double)m[9]*m[3]*m[6];
    inv[7] = (double)m[0]*m[6]*m[11] - (double)m[0]*m[7]*m[10] - (double)m[4]*m[2]*m[11]
           + (double)m[4]*m[3]*m[10] + (double)m[8]*m[2]*m[7] - (double)m[8]*m[3]*m[6];
    inv[11] = -(double)m[0]*m[5]*m[11] + (double)m[0]*m[7]*m[9] + (double)m[4]*m[1]*m[11]
            - (double)m[4]*m[3]*m[9] - (double)m[8]*m[1]*m[7] + (double)m[8]*m[3]*m[5];
    inv[15] = (double)m[0]*m[5]*m[10] - (double)m[0]*m[6]*m[9] - (double)m[4]*m[1]*m[10]
            + (double)m[4]*m[2]*m[9] + (double)m[8]*m[1]*m[6] - (double)m[8]*m[2]*m[5];
    double det = m[0]*inv[0] + m[1]*inv[4] + m[2]*inv[8] + m[3]*inv[12];
    if (std::fabs(det) < 1e-12) { mat4_identity(invOut); return false; }
    det = 1.0 / det;
    for (int i = 0; i < 16; ++i) invOut[i] = static_cast<float>(inv[i] * det);
    return true;
}

void mat4_look_at_rh(Vec3 eye, Vec3 target, Vec3 up, float out[16]) {
    Vec3 f = v_norm(v_sub(target, eye));
    Vec3 s = v_norm(v_cross(f, up));
    Vec3 u = v_cross(s, f);
    mat4_identity(out);
    out[0] = s.x;  out[4] = s.y;  out[8]  = s.z;  out[12] = -v_dot(s, eye);
    out[1] = u.x;  out[5] = u.y;  out[9]  = u.z;  out[13] = -v_dot(u, eye);
    out[2] = -f.x; out[6] = -f.y; out[10] = -f.z; out[14] = v_dot(f, eye);
}

void mat4_perspective_rh_zo(float fovy, float aspect, float zn, float zf, float out[16]) {
    std::memset(out, 0, sizeof(float) * 16);
    float f = 1.0f / std::tan(fovy * 0.5f);
    out[0]  = f / aspect;
    out[5]  = f;
    out[10] = zf / (zn - zf);
    out[11] = -1.0f;
    out[14] = (zf * zn) / (zn - zf);
}

void mat4_ortho_rh_zo(float l, float r, float b, float t, float zn, float zf, float out[16]) {
    std::memset(out, 0, sizeof(float) * 16);
    out[0]  = 2.0f / (r - l);
    out[5]  = 2.0f / (t - b);
    out[10] = 1.0f / (zn - zf);
    out[12] = -(r + l) / (r - l);
    out[13] = -(t + b) / (t - b);
    out[14] = zn / (zn - zf);
    out[15] = 1.0f;
}

void extract_frustum_planes(const float vp[16], float planes[24]) {
    auto row = [&](int r, float o[4]) {
        o[0] = vp[0 + r]; o[1] = vp[4 + r]; o[2] = vp[8 + r]; o[3] = vp[12 + r];
    };
    float r0[4], r1[4], r2[4], r3[4];
    row(0, r0); row(1, r1); row(2, r2); row(3, r3);
    auto set_p = [&](int idx, float a, float b, float c, float d) {
        float l = std::sqrt(a*a + b*b + c*c);
        float inv = (l > 1e-6f) ? (1.0f / l) : 1.0f;
        planes[idx*4 + 0] = a * inv;
        planes[idx*4 + 1] = b * inv;
        planes[idx*4 + 2] = c * inv;
        planes[idx*4 + 3] = d * inv;
    };
    set_p(0, r3[0]+r0[0], r3[1]+r0[1], r3[2]+r0[2], r3[3]+r0[3]);
    set_p(1, r3[0]-r0[0], r3[1]-r0[1], r3[2]-r0[2], r3[3]-r0[3]);
    set_p(2, r3[0]+r1[0], r3[1]+r1[1], r3[2]+r1[2], r3[3]+r1[3]);
    set_p(3, r3[0]-r1[0], r3[1]-r1[1], r3[2]-r1[2], r3[3]-r1[3]);
    set_p(4, r2[0],       r2[1],       r2[2],       r2[3]);
    set_p(5, r3[0]-r2[0], r3[1]-r2[1], r3[2]-r2[2], r3[3]-r2[3]);
}

void mat4_trs(float px, float py, float pz, float rx, float ry, float rz, float sx, float sy, float sz, float out[16]) {
    float cx = std::cos(rx), sxr = std::sin(rx);
    float cy = std::cos(ry), syr = std::sin(ry);
    float cz = std::cos(rz), szr = std::sin(rz);
    // R = Ry * Rx * Rz
    float r00 = cy*cz + syr*sxr*szr, r01 = -cy*szr + syr*sxr*cz, r02 = syr*cx;
    float r10 = cx*szr,              r11 = cx*cz,                r12 = -sxr;
    float r20 = -syr*cz + cy*sxr*szr,r21 = syr*szr + cy*sxr*cz,  r22 = cy*cx;
    out[0] = r00*sx; out[1] = r10*sx; out[2]  = r20*sx; out[3]  = 0.0f;
    out[4] = r01*sy; out[5] = r11*sy; out[6]  = r21*sy; out[7]  = 0.0f;
    out[8] = r02*sz; out[9] = r12*sz; out[10] = r22*sz; out[11] = 0.0f;
    out[12]= px;     out[13]= py;     out[14] = pz;     out[15] = 1.0f;
}

uint32_t pack_rgba8(uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    return (uint32_t)r | ((uint32_t)g << 8) | ((uint32_t)b << 16) | ((uint32_t)a << 24);
}

// ---- Procedural Geometry Builders ----
struct SimpleMesh {
    std::vector<TrRhiVertex> verts;
    std::vector<uint32_t> indices;
};

SimpleMesh make_sphere(int segU, int segV, float rad) {
    SimpleMesh m;
    for (int v = 0; v <= segV; ++v) {
        float fv = (float)v / (float)segV;
        float phi = fv * kPi;
        float sp = std::sin(phi), cp = std::cos(phi);
        for (int u = 0; u <= segU; ++u) {
            float fu = (float)u / (float)segU;
            float th = fu * kTau;
            float nx = sp * std::cos(th), ny = cp, nz = sp * std::sin(th);
            m.verts.push_back({ { nx*rad, ny*rad, nz*rad }, { nx, ny, nz }, { fu, fv } });
        }
    }
    int stride = segU + 1;
    for (int v = 0; v < segV; ++v) {
        for (int u = 0; u < segU; ++u) {
            uint32_t i0 = (uint32_t)(v * stride + u);
            uint32_t i1 = i0 + 1;
            uint32_t i2 = (uint32_t)((v + 1) * stride + u);
            uint32_t i3 = i2 + 1;
            m.indices.push_back(i0); m.indices.push_back(i2); m.indices.push_back(i1);
            m.indices.push_back(i1); m.indices.push_back(i2); m.indices.push_back(i3);
        }
    }
    return m;
}

SimpleMesh make_torus(int segU, int segV, float R, float r) {
    SimpleMesh m;
    for (int u = 0; u <= segU; ++u) {
        float fu = (float)u / (float)segU;
        float th = fu * kTau;
        float ct = std::cos(th), st = std::sin(th);
        for (int v = 0; v <= segV; ++v) {
            float fv = (float)v / (float)segV;
            float ph = fv * kTau;
            float cp = std::cos(ph), sp = std::sin(ph);
            float cx = (R + r * cp) * ct;
            float cy = r * sp;
            float cz = (R + r * cp) * st;
            float nx = cp * ct, ny = sp, nz = cp * st;
            m.verts.push_back({ { cx, cy, cz }, { nx, ny, nz }, { fu * 6.0f, fv * 2.0f } });
        }
    }
    int stride = segV + 1;
    for (int u = 0; u < segU; ++u) {
        for (int v = 0; v < segV; ++v) {
            uint32_t i0 = (uint32_t)(u * stride + v);
            uint32_t i1 = i0 + 1;
            uint32_t i2 = (uint32_t)((u + 1) * stride + v);
            uint32_t i3 = i2 + 1;
            m.indices.push_back(i0); m.indices.push_back(i1); m.indices.push_back(i2);
            m.indices.push_back(i1); m.indices.push_back(i3); m.indices.push_back(i2);
        }
    }
    return m;
}

SimpleMesh make_shard(float len, float wid, float thick) {
    SimpleMesh m;
    Vec3 pts[6] = {
        { 0.0f,  0.0f,  len },
        { 0.0f,  0.0f, -len * 0.55f },
        { wid,   0.0f,  0.0f },
        {-wid,   0.0f,  0.0f },
        { 0.0f,  thick, 0.0f },
        { 0.0f, -thick, 0.0f },
    };
    const int tris[8][3] = {
        {0,4,2}, {0,3,4}, {0,2,5}, {0,5,3},
        {1,2,4}, {1,4,3}, {1,5,2}, {1,3,5}
    };
    for (int t = 0; t < 8; ++t) {
        Vec3 a = pts[tris[t][0]], b = pts[tris[t][1]], c = pts[tris[t][2]];
        Vec3 n = v_norm(v_cross(v_sub(b, a), v_sub(c, a)));
        uint32_t base = (uint32_t)m.verts.size();
        m.verts.push_back({ {a.x,a.y,a.z}, {n.x,n.y,n.z}, {0.5f, 1.0f} });
        m.verts.push_back({ {b.x,b.y,b.z}, {n.x,n.y,n.z}, {0.0f, 0.0f} });
        m.verts.push_back({ {c.x,c.y,c.z}, {n.x,n.y,n.z}, {1.0f, 0.0f} });
        m.indices.push_back(base); m.indices.push_back(base+1); m.indices.push_back(base+2);
    }
    return m;
}

SimpleMesh make_tuft_mesh() {
    SimpleMesh m;
    // 5 crossed tapered botanical blades for crisp GPU-scattered flora
    for (int b = 0; b < 5; ++b) {
        float ang = (float)b * (kTau / 5.0f) + 0.17f * (float)b;
        float ca = std::cos(ang), sa = std::sin(ang);
        float tilt = 0.25f + 0.08f * (float)(b % 3);
        float h = 0.72f + 0.16f * (float)(b % 3);
        float w = 0.16f;
        Vec3 rx = { -sa * w, 0.0f, ca * w };
        Vec3 tip = { ca * tilt, h, sa * tilt };
        Vec3 n = v_norm({ ca * 0.4f, 0.9f, sa * 0.4f });
        uint32_t base = (uint32_t)m.verts.size();
        m.verts.push_back({ { -rx.x, 0.0f, -rx.z }, { n.x, n.y, n.z }, { 0.0f, 1.0f } });
        m.verts.push_back({ {  rx.x, 0.0f,  rx.z }, { n.x, n.y, n.z }, { 1.0f, 1.0f } });
        m.verts.push_back({ { tip.x, tip.y, tip.z }, { n.x, n.y, n.z }, { 0.5f, 0.0f } });
        m.indices.push_back(base); m.indices.push_back(base+1); m.indices.push_back(base+2);
        // Backface for two-sided foliage blades
        m.indices.push_back(base); m.indices.push_back(base+2); m.indices.push_back(base+1);
    }
    return m;
}

SimpleMesh make_cylinder_pillar(int segs, float radBot, float radTop, float height) {
    SimpleMesh m;
    for (int i = 0; i <= segs; ++i) {
        float fu = (float)i / (float)segs;
        float th = fu * kTau;
        float ct = std::cos(th), st = std::sin(th);
        m.verts.push_back({ { ct * radBot, 0.0f, st * radBot }, { ct, 0.1f, st }, { fu * 2.0f, 0.0f } });
        m.verts.push_back({ { ct * radTop, height, st * radTop }, { ct, 0.1f, st }, { fu * 2.0f, 3.0f } });
    }
    for (int i = 0; i < segs; ++i) {
        uint32_t b0 = (uint32_t)(i * 2), t0 = b0 + 1, b1 = b0 + 2, t1 = b0 + 3;
        m.indices.push_back(b0); m.indices.push_back(b1); m.indices.push_back(t0);
        m.indices.push_back(t0); m.indices.push_back(b1); m.indices.push_back(t1);
    }
    uint32_t topCenter = (uint32_t)m.verts.size();
    m.verts.push_back({ { 0.0f, height, 0.0f }, { 0.0f, 1.0f, 0.0f }, { 0.5f, 0.5f } });
    for (int i = 0; i < segs; ++i) {
        m.indices.push_back(topCenter);
        m.indices.push_back((uint32_t)(i * 2 + 3));
        m.indices.push_back((uint32_t)(i * 2 + 1));
    }
    return m;
}

// Coastal Volcanic-Sandstone Crater Basin heightfield for Virtual Terrain Clipmap + Water + GPU Flora
float basin_height(float x, float z) {
    float r = std::sqrt(x * x + z * z);
    // Central sanctuary island (r < 11.5), deep sapphire-teal lagoon (12..46, depth -8.0m), sculpted coastal headland with open sea channel toward sunset!
    float island = 2.6f * std::exp(-(r * r) / (8.8f * 8.8f));
    float lagoon = -8.0f * std::exp(-std::pow((r - 28.0f) / 14.0f, 2.0f));
    // Open coastal cove gap toward (-x, -z) sunset & (+x, +z) so sky, volumetric 3D clouds & planetary rings shine across the horizon
    float ang = std::atan2(z, x);
    float coveMask = 0.42f + 0.58f * (0.5f + 0.5f * std::cos(ang * 2.0f - 1.15f));
    float rim = (12.8f * coveMask + 1.8f) * (1.0f / (1.0f + std::exp(-(r - 54.0f) * 0.085f)));
    float ridge = std::sin(x * 0.055f + std::cos(z * 0.048f) * 1.4f) * 2.4f
                + std::cos(z * 0.072f - x * 0.031f) * 1.8f
                + std::sin((x + z) * 0.14f) * 0.50f;
    float shoreMod = std::clamp((r - 36.0f) / 28.0f, 0.0f, 1.0f);
    return island + lagoon + rim + ridge * (0.10f + 0.85f * shoreMod);
}

void build_basin_terrain_pbr(int grid, float span, std::vector<TrRhiPbrVertex> &verts, std::vector<uint32_t> &indices) {
    verts.clear();
    indices.clear();
    verts.reserve((size_t)(grid + 1) * (size_t)(grid + 1));
    float half = span * 0.5f;
    float step = span / (float)grid;
    for (int j = 0; j <= grid; ++j) {
        float z = -half + j * step;
        for (int i = 0; i <= grid; ++i) {
            float x = -half + i * step;
            float y = basin_height(x, z);
            float hx = basin_height(x + 0.8f, z) - basin_height(x - 0.8f, z);
            float hz = basin_height(x, z + 0.8f) - basin_height(x, z - 0.8f);
            Vec3 n = v_norm({ -hx, 1.6f, -hz });
            float slope = 1.0f - std::clamp(n.y, 0.0f, 1.0f);
            // Pack 4-layer terrain splat weights in vertex RGBA: R=sand/shore, G=moss/meadow, B=basalt cliff, A=dark volcanic scree
            float wSand = std::clamp(1.0f - std::fabs(y - 0.4f) * 0.35f, 0.0f, 1.0f);
            float wMoss = std::clamp((y - 0.6f) * 0.25f, 0.0f, 1.0f) * std::clamp(1.0f - slope * 4.5f, 0.0f, 1.0f);
            float wRock = std::clamp(slope * 3.8f + std::max(0.0f, y - 9.0f) * 0.12f, 0.0f, 1.0f);
            float wScree = std::clamp(0.15f + (y < -0.5f ? 0.6f : 0.0f), 0.0f, 1.0f);
            float sum = wSand + wMoss + wRock + wScree + 1e-4f;
            uint8_t cr = (uint8_t)std::clamp((wSand / sum) * 255.0f, 0.0f, 255.0f);
            uint8_t cg = (uint8_t)std::clamp((wMoss / sum) * 255.0f, 0.0f, 255.0f);
            uint8_t cb = (uint8_t)std::clamp((wRock / sum) * 255.0f, 0.0f, 255.0f);
            uint8_t ca = (uint8_t)std::clamp((wScree / sum) * 255.0f, 0.0f, 255.0f);
            TrRhiPbrVertex v{};
            v.pos[0] = x; v.pos[1] = y; v.pos[2] = z;
            v.normal[0] = n.x; v.normal[1] = n.y; v.normal[2] = n.z;
            v.uv[0] = (x + half) / span;
            v.uv[1] = (z + half) / span;
            v.uv2[0] = x * 0.06f;
            v.uv2[1] = z * 0.06f;
            v.color = pack_rgba8(cr, cg, cb, ca);
            verts.push_back(v);
        }
    }
    int stride = grid + 1;
    for (int j = 0; j < grid; ++j) {
        for (int i = 0; i < grid; ++i) {
            uint32_t i0 = (uint32_t)(j * stride + i);
            uint32_t i1 = i0 + 1;
            uint32_t i2 = (uint32_t)((j + 1) * stride + i);
            uint32_t i3 = i2 + 1;
            indices.push_back(i0); indices.push_back(i2); indices.push_back(i1);
            indices.push_back(i1); indices.push_back(i2); indices.push_back(i3);
        }
    }
}

void build_water_plane_pbr(int grid, float span, float waterY, std::vector<TrRhiPbrVertex> &verts, std::vector<uint32_t> &indices) {
    verts.clear();
    indices.clear();
    float half = span * 0.5f;
    float step = span / (float)grid;
    for (int j = 0; j <= grid; ++j) {
        float z = -half + j * step;
        for (int i = 0; i <= grid; ++i) {
            float x = -half + i * step;
            TrRhiPbrVertex v{};
            v.pos[0] = x; v.pos[1] = waterY; v.pos[2] = z;
            v.normal[0] = 0.0f; v.normal[1] = 1.0f; v.normal[2] = 0.0f;
            v.uv[0] = (float)i / (float)grid;
            v.uv[1] = (float)j / (float)grid;
            v.uv2[0] = x * 0.05f;
            v.uv2[1] = z * 0.05f;
            // Uniform high depth-channel byte so Phase 23 per-pixel depth refraction controls shoreline feathering smoothly without vertex faceting
            v.color = pack_rgba8(245, 210, 235, 255);
            verts.push_back(v);
        }
    }
    int stride = grid + 1;
    for (int j = 0; j < grid; ++j) {
        for (int i = 0; i < grid; ++i) {
            uint32_t i0 = (uint32_t)(j * stride + i);
            uint32_t i1 = i0 + 1;
            uint32_t i2 = (uint32_t)((j + 1) * stride + i);
            uint32_t i3 = i2 + 1;
            indices.push_back(i0); indices.push_back(i2); indices.push_back(i1);
            indices.push_back(i1); indices.push_back(i2); indices.push_back(i3);
        }
    }
}

// Procedural tileable PBR albedo + normal RGBA8 texture generator (compressed live to BC7 on GPU!)
void make_proc_surface_rgba(uint32_t dim, uint32_t seed, float r0, float g0, float b0, float r1, float g1, float b1, std::vector<uint8_t> &out) {
    out.resize((size_t)dim * (size_t)dim * 4u);
    for (uint32_t y = 0; y < dim; ++y) {
        float fy = (float)y / (float)dim;
        for (uint32_t x = 0; x < dim; ++x) {
            float fx = (float)x / (float)dim;
            float n1 = 0.5f + 0.5f * std::sin(fx * kTau * 4.0f + std::cos(fy * kTau * 3.0f + (float)seed) * 1.4f);
            float n2 = 0.5f + 0.5f * std::cos(fy * kTau * 9.0f - fx * kTau * 5.0f + (float)seed * 2.1f);
            float n3 = 0.5f + 0.5f * std::sin((fx * 19.0f + fy * 17.0f) * kTau + (float)seed * 0.7f);
            float t = std::clamp(n1 * 0.52f + n2 * 0.31f + n3 * 0.17f, 0.0f, 1.0f);
            size_t o = ((size_t)y * dim + x) * 4u;
            out[o + 0] = (uint8_t)std::clamp((r0 + (r1 - r0) * t) * 255.0f, 0.0f, 255.0f);
            out[o + 1] = (uint8_t)std::clamp((g0 + (g1 - g0) * t) * 255.0f, 0.0f, 255.0f);
            out[o + 2] = (uint8_t)std::clamp((b0 + (b1 - b0) * t) * 255.0f, 0.0f, 255.0f);
            out[o + 3] = 255u;
        }
    }
}

void write_ppm(const std::filesystem::path &path, uint32_t w, uint32_t h, const uint8_t *rgba) {
    std::ofstream f(path, std::ios::binary);
    std::string hdr = "P6\n" + std::to_string(w) + " " + std::to_string(h) + "\n255\n";
    f.write(hdr.data(), (std::streamsize)hdr.size());
    std::vector<uint8_t> rgb((size_t)w * (size_t)h * 3u);
    for (size_t i = 0, n = (size_t)w * (size_t)h; i < n; ++i) {
        rgb[i * 3 + 0] = rgba[i * 4 + 0];
        rgb[i * 3 + 1] = rgba[i * 4 + 1];
        rgb[i * 3 + 2] = rgba[i * 4 + 2];
    }
    f.write(reinterpret_cast<const char *>(rgb.data()), (std::streamsize)rgb.size());
}

void setup_scene_params(
    TrRhiSceneParams &sp,
    float frustum[24],
    Vec3 eye, Vec3 target, float aspect,
    Vec3 sunDir, float sunIntensity,
    uint32_t featFlags, uint32_t lightCount, uint32_t totalInst, float timeSec
) {
    std::memset(&sp, 0, sizeof(sp));
    float view[16], proj[16], vp[16], invVp[16];
    mat4_look_at_rh(eye, target, { 0.0f, 1.0f, 0.0f }, view);
    mat4_perspective_rh_zo(0.84f, aspect, 0.35f, 900.0f, proj);
    mat4_mul(proj, view, vp);
    mat4_invert(vp, invVp);
    std::memcpy(sp.view_proj, vp, sizeof(vp));
    std::memcpy(sp.inv_view_proj, invVp, sizeof(invVp));
    extract_frustum_planes(vp, frustum);

    Vec3 sd = v_norm(sunDir);
    auto build_csm = [&](float ext, float out[16]) {
        float lv[16], lp[16];
        mat4_look_at_rh(v_add(target, v_mul(sd, ext * 1.6f)), target, { 0.0f, 1.0f, 0.0f }, lv);
        mat4_ortho_rh_zo(-ext, ext, -ext, ext, 1.0f, ext * 4.0f, lp);
        mat4_mul(lp, lv, out);
    };
    build_csm(42.0f, sp.light_vp);
    build_csm(120.0f, sp.light_vp1);
    build_csm(300.0f, sp.light_vp2);
    sp.csm_splits[0] = 40.0f; sp.csm_splits[1] = 120.0f; sp.csm_splits[2] = 300.0f; sp.csm_splits[3] = 0.0f;

    sp.cam_pos[0] = eye.x; sp.cam_pos[1] = eye.y; sp.cam_pos[2] = eye.z; sp.cam_pos[3] = 1.0f;
    sp.sun_dir_intensity[0] = sd.x; sp.sun_dir_intensity[1] = sd.y; sp.sun_dir_intensity[2] = sd.z; sp.sun_dir_intensity[3] = sunIntensity;
    sp.fog_color_density[0] = 0.14f; sp.fog_color_density[1] = 0.17f; sp.fog_color_density[2] = 0.26f; sp.fog_color_density[3] = 0.0022f;
    sp.post_params[0] = 0.94f; // exposure
    sp.post_params[1] = 0.34f; // bloom strength
    sp.post_params[2] = 0.0f;  // AgX
    sp.post_params[3] = 1.15f; // bloom threshold
    sp.feature_flags = featFlags;
    sp.light_count = lightCount;
    sp.total_instances = totalInst;
    sp.time_sec = timeSec;
    sp.atmo_rayleigh[0] = 0.0058f; sp.atmo_rayleigh[1] = 0.0135f; sp.atmo_rayleigh[2] = 0.0331f; sp.atmo_rayleigh[3] = 1.0f;
    sp.atmo_mie_clouds[0] = 0.0035f; sp.atmo_mie_clouds[1] = 0.78f; sp.atmo_mie_clouds[2] = 0.46f; sp.atmo_mie_clouds[3] = 1.0f;
    sp.atmo_ground_tint[0] = 0.10f; sp.atmo_ground_tint[1] = 0.12f; sp.atmo_ground_tint[2] = 0.16f; sp.atmo_ground_tint[3] = 1.0f;
}

std::string json_escape(const std::string &s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back(c); }
        else if (c >= 32) o.push_back(c);
    }
    return o;
}

// ---- Benchmark Suite (--bench-json) ----
void require(bool ok, const char *what) {
    if (!ok) throw std::runtime_error(what);
}
#define RHI_OK(call) require((call) == 1u, #call)

struct SceneGuard {
    uint64_t handle;
    explicit SceneGuard(uint64_t h) : handle(h) { require(h != 0, "scene creation failed"); }
    SceneGuard(const SceneGuard &) = delete;
    ~SceneGuard() { tr_rhi_destroy(handle); }
};

struct FrameResult {
    double wallMs = 0, gpuMs = 0, cpuMs = 0;
    uint32_t frames = 0, draws = 0, gpuSamples = 0, lastGpuFrame = 0, boltLights = 0;
    double fps() const { return 1000.0 / wallMs; }
};

uint64_t frame_index(uint64_t h) {
    TrRhiTemporalStats t{};
    RHI_OK(tr_rhi_temporal_stats(h, &t));
    return t.frame_index;
}

void check_frame(const TrRhiFrameStats &s, uint32_t count, uint32_t backend) {
    require(!s.status && s.backend_id == backend && s.instance_count == count && s.draw_calls > 0 &&
            s.compute_render_us > 0 && s.total_us >= s.compute_render_us, "invalid frame statistics");
}

// The offscreen API submits one extra untimed priming frame, then drains the GPU
// after the measured batch. Its pass query is a sample, not a batch average.
FrameResult checked_batch(uint64_t h, uint32_t frames, const TrRhiSceneParams &params, const float *planes,
                          const TrRhiInstance *instances, uint32_t count, const uint32_t *offsets,
                          const uint32_t *counts, uint32_t meshes, const TrRhiPointLight *lights = nullptr,
                          uint32_t lightCount = 0, uint32_t backend = TR_RHI_BACKEND_D3D12) {
    const auto first = frame_index(h) + 1;
    TrRhiFrameStats s{};
    RHI_OK(tr_rhi_bench_scene_gpu(h, frames, &params, planes, 24u, instances, count, offsets, meshes,
                                  counts, meshes, lights, lightCount, &s));
    check_frame(s, count, backend);
    require(frame_index(h) == first + frames, "offscreen frame count mismatch");
    TrRhiPassTimings t{};
    RHI_OK(tr_rhi_query_pass_timings(h, &t));
    require(t.valid && t.total_gpu_us && t.cpu_encode_us && t.frame_index >= first && t.frame_index < first + frames,
            "missing or stale offscreen hardware timestamp");
    return {s.total_us / 1000.0, t.total_gpu_us / 1000.0, t.cpu_encode_us / 1000.0, frames, s.draw_calls, 1u, t.frame_index};
}

int run_benchmarks(const std::string &jsonOutPath, uint32_t validation) {
    std::ostringstream js;
    js << std::fixed << std::setprecision(3);

    // 0. Device probe (1440p DX12)
    const uint32_t W = 2560u, H = 1440u;
    SceneGuard probe(tr_rhi_create_scene(W, H, 65536u, validation));
    const auto hProbe = probe.handle;
    TrRhiCaps caps{};
    RHI_OK(tr_rhi_query_caps(hProbe, &caps));
    RHI_OK(tr_rhi_has_bc_compression(hProbe));
    uint8_t nameBuf[256] = {};
    uint64_t nLen = tr_rhi_adapter_info(hProbe, nameBuf, sizeof(nameBuf) - 1);
    require(nLen > 0 && nLen < sizeof(nameBuf), "invalid adapter name");
    std::string adapterName(reinterpret_cast<char *>(nameBuf), (size_t)nLen);
    uint32_t vkAvail = tr_rhi_vulkan_available();
    require(vkAvail == 1u, "Vulkan 1.3 unavailable");
    std::cout << "[probe] adapter=" << adapterName
              << " vram=" << caps.dedicated_vram_mb << "MB"
              << " agility=" << caps.agility_sdk_ver
              << " sm=0x" << std::hex << caps.shader_model << std::dec
              << " meshTier=" << caps.mesh_shader_tier
              << " rtTier=" << caps.raytracing_tier
              << " vkAvail=" << vkAvail << "\n";

    // Build shared meshes
    auto mSphere = make_sphere(20, 14, 0.9f);
    auto mTorus  = make_torus(28, 16, 1.4f, 0.38f);
    auto mShard  = make_shard(1.1f, 0.42f, 0.24f);
    auto mTuft   = make_tuft_mesh();
    auto mLowHull = make_sphere(6, 4, 0.72f);     // 36 tris (realistic instanced craft LOD)
    auto mLowRing = make_torus(8, 5, 0.92f, 0.24f); // 80 tris

    auto upload = [](uint64_t h, uint32_t slot, const auto &mesh) {
        RHI_OK(tr_rhi_upload_mesh(h, slot, mesh.verts.data(), mesh.verts.size(), mesh.indices.data(), mesh.indices.size()));
    };
    auto upload_std_meshes = [&](uint64_t h) {
        RHI_OK(tr_rhi_begin_upload_batch(h));
        upload(h, 0, mSphere); upload(h, 1, mTorus); upload(h, 2, mShard); upload(h, 3, mTuft);
        RHI_OK(tr_rhi_end_upload_batch(h));
    };

    // ---- Bench 1: GPU Compute BC7 Mode 5/6 Auto-Transcoder (8 x 1024x1024 RGBA8 -> BC7) ----
    TrRhiPhase20Config p20cfg{};
    p20cfg.auto_bc7_enabled = 1u;
    p20cfg.auto_bc7_min_dim = 128u;
    p20cfg.bc7_try_mode5 = 1u;
    p20cfg.bc7_gdeflate_readback = 0u;
    RHI_OK(tr_rhi_configure_phase20(hProbe, &p20cfg));

    std::vector<uint8_t> tex1k;
    make_proc_surface_rgba(1024u, 7u, 0.22f, 0.26f, 0.32f, 0.78f, 0.64f, 0.48f, tex1k);
    // Warmup 1 encode
    auto submit_bc7 = [&](uint64_t key) {
        require(tr_rhi_upload_rgba_as_bc7_bindless(hProbe, 1024u, 1024u, 1u, 1u, key, tex1k.data(), tex1k.size()) >= 3u,
                "BC7 texture upload failed");
    };
    submit_bc7(0x1001ull);
    TrRhiPhase20Stats p20Before{}, p20After{};
    RHI_OK(tr_rhi_phase20_stats(hProbe, &p20Before));
    constexpr uint32_t kBc7Count = 8u;
    const auto bc7T0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < kBc7Count; ++i) submit_bc7(0x2000ull + i);
    const double bc7PerTexMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - bc7T0).count() / kBc7Count;
    RHI_OK(tr_rhi_phase20_stats(hProbe, &p20After));
    require(p20After.bc7_gpu_encoded_count == p20Before.bc7_gpu_encoded_count + kBc7Count && bc7PerTexMs > 0,
            "BC7 fallback or invalid submission time");
    const auto savedBytes = p20After.bc7_vram_saved_bytes - p20Before.bc7_vram_saved_bytes;
    const double bc7MpixPerSec = 1048.576 / bc7PerTexMs;
    std::cout << "[bc7] CPU submit " << bc7PerTexMs << " ms/tex (" << bc7MpixPerSec << " MPix/s)\n";

    // ---- Bench 2: GPU Compute SDF + Surface Nets (64^3 and 128^3 with 4-bone capsule skin baking) ----
    TrRhiPhase21Config p21cfg{};
    p21cfg.gpu_ik_enabled = 1u;
    p21cfg.gpu_ik_crater_sample = 1u;
    p21cfg.sdf_enabled = 1u;
    p21cfg.triplanar_organic_enabled = 1u;
    RHI_OK(tr_rhi_configure_phase21(hProbe, &p21cfg));

    std::vector<TrRhiSdfPrim> sdfPrims;
    auto add_prim = [&](uint32_t kind, uint32_t op, float k, float x0, float y0, float z0, float w0,
                        float x1, float y1, float z1, float w1, float cr, float cg, float cb, float rough) {
        TrRhiSdfPrim p{};
        p.kind = kind; p.op = op; p.smooth_k = k;
        p.p0[0]=x0; p.p0[1]=y0; p.p0[2]=z0; p.p0[3]=w0;
        p.p1[0]=x1; p.p1[1]=y1; p.p1[2]=z1; p.p1[3]=w1;
        p.color[0]=cr; p.color[1]=cg; p.color[2]=cb; p.color[3]=rough;
        sdfPrims.push_back(p);
    };
    add_prim(TR_RHI_SDF_PRIM_SPHERE,    TR_RHI_SDF_OP_UNION,        0.0f, 0.0f, 0.0f, 0.0f, 2.2f, 0,0,0,0, 0.35f,0.38f,0.44f, 0.38f);
    add_prim(TR_RHI_SDF_PRIM_TORUS,     TR_RHI_SDF_OP_SMOOTH_UNION, 0.65f, 0.0f, 0.0f, 0.0f, 2.65f, 0,0,0,0.62f, 0.78f,0.62f,0.32f, 0.28f);
    add_prim(TR_RHI_SDF_PRIM_CAPSULE,   TR_RHI_SDF_OP_SMOOTH_UNION, 0.55f, 0.0f,-3.6f, 0.0f, 0.9f, 0.0f, 3.8f, 0.0f, 0.0f, 0.26f,0.30f,0.36f, 0.44f);
    add_prim(TR_RHI_SDF_PRIM_ELLIPSOID, TR_RHI_SDF_OP_SMOOTH_SUBTRACT, 0.35f, 0.0f, 0.4f, 2.8f, 0.0f, 1.1f,1.4f,1.1f,0.0f, 0.15f,0.18f,0.22f, 0.5f);

    std::vector<TrRhiSdfBoneCapsule> sdfBones(4);
    for (uint32_t bi = 0; bi < 4u; ++bi) {
        sdfBones[bi].a[0] = 0.0f; sdfBones[bi].a[1] = -3.2f + bi * 1.6f; sdfBones[bi].a[2] = 0.0f;
        sdfBones[bi].b[0] = 0.0f; sdfBones[bi].b[1] = -1.6f + bi * 1.6f; sdfBones[bi].b[2] = 0.0f;
        sdfBones[bi].bone_index = bi;
        sdfBones[bi].radius = 1.8f;
        sdfBones[bi].falloff = 2.0f;
    }

    auto run_sdf = [&](uint32_t dim, uint32_t dstSlot) -> TrRhiSdfGenResult {
        TrRhiSdfGenRequest req{};
        req.dst_mesh_slot = dstSlot;
        req.skin_slot = 0u;
        req.grid_dim = dim;
        req.prim_count = (uint32_t)sdfPrims.size();
        req.bone_count = (uint32_t)sdfBones.size();
        req.flags = TR_RHI_SDF_FLAG_SKINNED | TR_RHI_SDF_FLAG_TRIPLANAR | TR_RHI_SDF_FLAG_UPLOAD_MESH;
        // The capsule reaches y=4.7 before displacement; keep an exterior layer on both ends.
        req.bounds_min[0] = -4.5f; req.bounds_min[1] = -5.2f; req.bounds_min[2] = -4.5f;
        req.bounds_max[0] =  4.5f; req.bounds_max[1] =  5.2f; req.bounds_max[2] =  4.5f;
        // Keep the displaced CSG surface resolvable by the coarser 64³ dual grid.
        req.noise_amp = 0.04f;
        req.noise_freq = 1.4f;
        req.seed = 42u;
        req.metallic = 0.25f;
        TrRhiSdfGenResult res{};
        uint64_t gpuSum = 0, totSum = 0;
        constexpr int N = 5;
        for (int k = -1; k < N; ++k) {
            res = {};
            RHI_OK(tr_rhi_generate_sdf_mesh(hProbe, &req, sdfPrims.data(), sdfBones.data(), &res));
            if (k < 0) std::cout << "[sdf warmup] dim=" << dim << " vertices=" << res.vertex_count << " triangles=" << res.triangle_count
                                 << " closed=" << res.watertight_ok << " skinned=" << res.skinned << " GPU us=" << res.gpu_us << '\n';
            require(res.status == 1 && res.skinned && res.grid_dim == dim && res.triangle_count && res.vertex_count, "invalid SDF mesh");
            require(res.gpu_us && res.total_us, "missing SDF timing");
            require(res.watertight_ok == 1, "SDF mesh has unpaired or non-manifold edges");
            if (k < 0) continue;
            gpuSum += res.gpu_us;
            totSum += res.total_us;
        }
        res.gpu_us = (uint32_t)(gpuSum / N);
        res.total_us = (uint32_t)(totSum / N);
        return res;
    };
    auto sdf64  = run_sdf(64u, 20u);
    auto sdf128 = run_sdf(128u, 21u);
    std::cout << "[sdf] 64^3: gpu=" << (sdf64.gpu_us / 1000.0) << "ms verts=" << sdf64.vertex_count << " tris=" << sdf64.triangle_count
              << " | 128^3: gpu=" << (sdf128.gpu_us / 1000.0) << "ms verts=" << sdf128.vertex_count << " tris=" << sdf128.triangle_count << "\n";

    // ---- Bench 3: GPU Compute Skinning + 1,024 Analytic 2-Bone IK Chains ----
    TrRhiPhase12Config p12cfg{};
    p12cfg.gpu_skin_enabled = 1u;
    RHI_OK(tr_rhi_configure_phase12(hProbe, &p12cfg));
    TrRhiSkinRigBone rigBones[4] = {};
    for (int b = 0; b < 4; ++b) {
        rigBones[b].parent_index = b - 1;
        rigBones[b].rest_pos[1] = (b == 0) ? 1.8f : -0.6f;
        rigBones[b].rest_quat[3] = 1.0f;
        rigBones[b].rest_scale[0] = rigBones[b].rest_scale[1] = rigBones[b].rest_scale[2] = 1.0f;
        mat4_identity(rigBones[b].inv_bind_mat);
    }
    RHI_OK(tr_rhi_register_skin_rig(hProbe, 0u, rigBones, 4u, nullptr, 0u));
    TrRhiSkinKeyframe kfs[8] = {};
    for (int i = 0; i < 8; ++i) { kfs[i].vis = 1.0f; kfs[i].quat[3] = 1.0f; kfs[i].pos[1] = (i % 4 == 0) ? 1.8f : -0.6f; }
    RHI_OK(tr_rhi_register_skin_clip(hProbe, 0u, 4u, 2u, 30.0f, kfs, 8u));
    constexpr uint32_t kIkCount = 1024u;
    std::vector<TrRhiGpuSkinEvalReq> skinReqs(kIkCount);
    std::vector<TrRhiSkinIkChain> ikChains(kIkCount);
    for (uint32_t i = 0; i < kIkCount; ++i) {
        skinReqs[i].skin_slot = i;
        skinReqs[i].rig_id = 0u;
        skinReqs[i].clip_a = 0u;
        skinReqs[i].frame_a0 = 0u;
        skinReqs[i].frame_a1 = 1u;
        skinReqs[i].alpha_a = 0.5f;
        skinReqs[i].clip_b = 0xFFFFFFFFu;
        ikChains[i].skin_slot = i;
        ikChains[i].pelvis_bone = 0u;
        ikChains[i].hip_bone = 1u;
        ikChains[i].knee_bone = 2u;
        ikChains[i].ankle_bone = 3u;
        ikChains[i].flags = TR_RHI_SKIN_IK_FLAG_ACTIVE | TR_RHI_SKIN_IK_FLAG_ANKLE_SLOPE | TR_RHI_SKIN_IK_FLAG_Y_UP;
        ikChains[i].weight = 1.0f;
        ikChains[i].pelvis_drop = -0.15f;
        ikChains[i].target_model[0] = 0.2f; ikChains[i].target_model[1] = 0.05f; ikChains[i].target_model[2] = 0.1f;
        ikChains[i].max_reach_frac = 0.995f;
        ikChains[i].pole_model[2] = 1.0f;
    }
    upload_std_meshes(hProbe);
    RHI_OK(tr_rhi_set_gpu_skin_evals(hProbe, skinReqs.data(), kIkCount));
    RHI_OK(tr_rhi_set_gpu_skin_ik_chains(hProbe, ikChains.data(), kIkCount));
    // Skin and IK share one dispatch and one CPU recording interval.
    std::vector<TrRhiInstance> oneInst(1);
    mat4_identity(oneInst[0].model);
    oneInst[0].color_emissive[0] = oneInst[0].color_emissive[1] = oneInst[0].color_emissive[2] = 0.8f;
    oneInst[0].mat_meta[0] = 0.3f; oneInst[0].mat_meta[1] = 0.5f;
    uint32_t off1[1] = {0}, cnt1[1] = {1};
    TrRhiSceneParams sp{};
    float fr[24];
    setup_scene_params(sp, fr, {0,10,20}, {0,0,0}, (float)W/(float)H, {0.5f,0.7f,0.4f}, 3.0f, TR_RHI_FEAT_GPU_CULL | TR_RHI_FEAT_BLOOM, 0, 1, 1.0f);
    checked_batch(hProbe, 12u, sp, fr, oneInst.data(), 1u, off1, cnt1, 1u);
    TrRhiPhase12Stats p12st{};
    TrRhiPhase21Stats p21st{};
    RHI_OK(tr_rhi_phase12_stats(hProbe, &p12st));
    RHI_OK(tr_rhi_phase21_stats(hProbe, &p21st));
    require(p12st.gpu_skin_active && p12st.gpu_skin_slots_evaluated == kIkCount && p21st.gpu_ik_active &&
            p21st.gpu_ik_slots_solved == kIkCount && p12st.gpu_skin_pass_us, "skin/IK workload incomplete");
    std::cout << "[skin+ik] CPU record us=" << p12st.gpu_skin_pass_us << " slots=" << p21st.gpu_ik_slots_solved << "\n";
    RHI_OK(tr_rhi_set_gpu_skin_evals(hProbe, nullptr, 0u));
    RHI_OK(tr_rhi_set_gpu_skin_ik_chains(hProbe, nullptr, 0u));

    // ---- Bench 4: hidden HWND swapchain, GPU-resident pose snapshots ----
    auto run_megascale = [&](uint32_t rw, uint32_t rh, uint32_t N, bool singleOctaMesh) {
        struct Window {
            uint64_t hwnd;
            ~Window() { tr_rhi_destroy_test_hwnd(hwnd); }
        } window{tr_rhi_create_test_hwnd(rw, rh, 0u)};
        require(window.hwnd != 0, "hidden benchmark HWND creation failed");
        SceneGuard scene(tr_rhi_create_scene(rw, rh, N, validation));
        const auto h = scene.handle;
        RHI_OK(tr_rhi_attach_hwnd(h, window.hwnd, rw, rh, TR_RHI_HDR_OFF, 0u));
        RHI_OK(tr_rhi_begin_upload_batch(h));
        upload(h, 0, mShard);
        if (!singleOctaMesh) { upload(h, 1, mLowHull); upload(h, 2, mLowRing); }
        RHI_OK(tr_rhi_end_upload_batch(h));
        TrRhiPhase11Config p11{};
        p11.mdi_enabled = 1u; p11.vsm_static_split = 0u; p11.rt_checkerboard = 0u; p11.async_gtao_enabled = 0u;
        RHI_OK(tr_rhi_configure_phase11(h, &p11));
        TrRhiPhase14Config p14{};
        p14.free_run_enabled = 1u; p14.gpu_interp_enabled = 1u; p14.gpu_tlas_enabled = 0u;
        p14.gpu_bolt_lights_enabled = 1u; p14.direct_bridge_enabled = 1u; p14.max_bolt_lights = 256u; p14.tlas_refit_interval = 0u;
        RHI_OK(tr_rhi_configure_phase14(h, &p14));
        TrRhiLightingConfig lc{};
        lc.enable_vsm = 0u; lc.enable_clustered = 1u; lc.enable_gi = 0u; lc.enable_volumetrics = 0u;
        RHI_OK(tr_rhi_configure_lighting(h, &lc));

        std::vector<TrRhiPoseSample> prevP(N), currP(N);
        uint32_t meshSlots = singleOctaMesh ? 1u : 3u;
        uint32_t perMesh = singleOctaMesh ? N : (N / 3u);
        uint32_t mOff[3] = { 0u, perMesh, perMesh * 2u };
        uint32_t mCnt[3] = { perMesh, singleOctaMesh ? 0u : perMesh, singleOctaMesh ? 0u : (N - perMesh * 2u) };
        for (uint32_t i = 0; i < N; ++i) {
            uint32_t slot = singleOctaMesh ? 0u : ((i < perMesh) ? 0u : ((i < perMesh * 2u) ? 1u : 2u));
            float fi = (float)i;
            float ring = 14.0f + std::fmod(fi * 0.6180339f, 1.0f) * 190.0f;
            float ang  = fi * 2.3999632f;
            float y    = std::sin(fi * 0.13f) * 16.0f;
            float x0 = std::cos(ang) * ring, z0 = std::sin(ang) * ring;
            float x1 = std::cos(ang + 0.03f) * ring, z1 = std::sin(ang + 0.03f) * ring;
            float sc = 0.30f + 0.22f * std::fmod(fi * 0.31f, 1.0f);
            TrRhiPoseSample a{};
            a.pos[0]=x0; a.pos[1]=y; a.pos[2]=z0; a.mesh_slot=slot;
            a.quat[3]=1.0f; a.scale[0]=sc; a.scale[1]=sc; a.scale[2]=sc;
            a.color_rgba8 = pack_rgba8(140 + (i % 100), 175 + ((i * 3) % 75), 220, 255);
            a.emissive = (i % 16 == 0) ? 1.2f : 0.0f;
            a.metallic = 0.72f; a.roughness = 0.32f;
            prevP[i] = a;
            a.pos[0]=x1; a.pos[2]=z1;
            currP[i] = a;
        }
        // Add 256 bolt VFX emitting GPU clustered point lights
        std::vector<TrRhiVfxInstance> bolts(256);
        for (uint32_t i = 0; i < 256u; ++i) {
            float a = (float)i * (kTau / 256.0f);
            float r = 35.0f + (i % 5) * 18.0f;
            bolts[i].p0_rad[0]=std::cos(a)*r; bolts[i].p0_rad[1]=4.0f; bolts[i].p0_rad[2]=std::sin(a)*r; bolts[i].p0_rad[3]=0.22f;
            bolts[i].p1_kind[0]=std::cos(a+0.08f)*r; bolts[i].p1_kind[1]=4.5f; bolts[i].p1_kind[2]=std::sin(a+0.08f)*r; bolts[i].p1_kind[3]=(float)TR_RHI_VFX_BEAM;
            bolts[i].color_intensity[0]=0.25f; bolts[i].color_intensity[1]=0.88f; bolts[i].color_intensity[2]=1.0f; bolts[i].color_intensity[3]=3.5f;
        }
        RHI_OK(tr_rhi_set_vfx(h, bolts.data(), bolts.size()));

        uint32_t feats = TR_RHI_FEAT_GPU_CULL | TR_RHI_FEAT_BLOOM | TR_RHI_FEAT_CLUSTERED_LIGHTS | TR_RHI_FEAT_GPU_BOLT_LIGHTS | TR_RHI_FEAT_SPACE_SKY;
        TrRhiSceneParams p{};
        float fpl[24];
        setup_scene_params(p, fpl, {0.0f, 52.0f, 138.0f}, {0.0f, 0.0f, 0.0f}, (float)rw/(float)rh, {0.5f,0.65f,0.45f}, 3.2f, feats, 0u, N, 1.0f);
        // Poses append after CPU instances. Passing N CPU instances here would leave zero pose capacity.
        RHI_OK(tr_rhi_set_sim_pose_snapshots(h, prevP.data(), currP.data(), N, mOff, mCnt, meshSlots, 0.033f));
        TrRhiFrameStats prime{};
        RHI_OK(tr_rhi_render_scene_present(h, &p, fpl, 24u, nullptr, 0, nullptr, 0, nullptr, 0, nullptr, 0, &prime));
        check_frame(prime, N, TR_RHI_BACKEND_D3D12);
        require(frame_index(h) == 1, "present did not prime the scene");

        // Free frames sample hardware timers every 15th scene frame. End warmup and
        // measurement on a sampled frame, draining that timestamp at each boundary.
        constexpr uint32_t cadence = 15, warmup = cadence, measured = 60;
        FrameResult result;
        uint64_t cpuUs = 0, gpuUs = 0;
        auto collect = [&](uint32_t submitted, bool drain) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            for (;;) {
                TrRhiPassTimings t{};
                RHI_OK(tr_rhi_query_pass_timings(h, &t));
                if (t.valid && t.frame_index > result.lastGpuFrame) {
                    require(t.frame_index <= submitted && t.total_gpu_us > 0, "invalid GPU timestamp");
                    if (t.frame_index > warmup) {
                        require(t.frame_index == warmup + (result.gpuSamples + 1) * cadence, "missed GPU timer sample");
                        gpuUs += t.total_gpu_us;
                        ++result.gpuSamples;
                    }
                    result.lastGpuFrame = t.frame_index;
                }
                if (!drain || result.lastGpuFrame == submitted) break;
                require(std::chrono::steady_clock::now() < deadline, "timed out waiting for final GPU timestamp");
                std::this_thread::yield();
            }
        };
        auto render = [&](uint32_t f) {
            const float alpha = (f % 10) * 0.1f;
            TrRhiFrameStats s{};
            RHI_OK(tr_rhi_render_free_frame(h, alpha, 1.0f + f * 0.008f, nullptr, &s));
            check_frame(s, N, TR_RHI_BACKEND_D3D12);
            TrRhiPhase14Stats interp{};
            RHI_OK(tr_rhi_phase14_stats(h, &interp));
            require(frame_index(h) == f + 1 && interp.free_run_active && interp.free_run_frames == f &&
                    interp.gpu_interp_active && interp.gpu_interp_instances == N && interp.gpu_interp_alpha == alpha &&
                    interp.cpu_encode_us > 0, "free frame did not advance or interpolate all poses");
            if (f > warmup) {
                require(interp.gpu_bolt_lights_active && interp.gpu_bolt_lights_emitted == bolts.size(), "bolt light count mismatch");
                result.boltLights = interp.gpu_bolt_lights_emitted;
                result.draws = s.draw_calls;
                ++result.frames;
                cpuUs += interp.cpu_encode_us;
            }
            collect(f, f == warmup || f == warmup + measured);
        };
        for (uint32_t f = 1; f <= warmup; ++f) render(f);
        const auto start = std::chrono::steady_clock::now();
        for (uint32_t f = warmup + 1; f <= warmup + measured; ++f) render(f);
        result.wallMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / measured;
        require(result.frames == measured && result.gpuSamples == measured / cadence, "incomplete free-frame sample");
        result.gpuMs = gpuUs / (1000.0 * result.gpuSamples);
        result.cpuMs = cpuUs / (1000.0 * result.frames);
        std::cout << "[megascale " << N << " " << rw << "x" << rh << "] verified=" << result.frames << " samples=" << result.gpuSamples
                  << " wall=" << result.wallMs << "ms GPU=" << result.gpuMs << "ms FPS=" << result.fps() << " draws=" << result.draws << "\n";
        return result;
    };
    const auto ms1440 = run_megascale(2560u, 1440u, 65536u, false);
    const auto ms1080 = run_megascale(1920u, 1080u, 65536u, false);
    const auto ms25k = run_megascale(1280u, 720u, 25000u, true);

    // ---- Bench 5: DX12 (DXIL) vs Vulkan 1.3 (SPIR-V) 1440p Full-Scene Ultra RT ----
    auto run_ultra_rt = [&](bool useVulkan) {
        SceneGuard scene(useVulkan ? tr_rhi_create_scene_vulkan(W, H, 4096u, validation) : tr_rhi_create_scene(W, H, 4096u, validation));
        const auto h = scene.handle;
        upload_std_meshes(h);
        TrRhiLightingConfig lc{};
        lc.enable_vsm = 1u; lc.enable_clustered = 1u; lc.enable_gi = 1u; lc.enable_volumetrics = 1u;
        lc.vsm_bias = 1.0f; lc.vsm_softness = 1.0f; lc.gi_intensity = 1.0f; lc.gi_ao_strength = 0.65f;
        lc.vol_density = 1.0f; lc.vol_height_falloff = 0.045f; lc.vol_scattering_g = 0.65f;
        RHI_OK(tr_rhi_configure_lighting(h, &lc));
        TrRhiRayTracingConfig rtc{};
        rtc.enable_rt_reflections = 1u; rtc.enable_rt_shadows = 1u; rtc.enable_rt_gi = 0u;
        rtc.half_res = 1u; rtc.denoise_passes = 2u; rtc.reflection_intensity = 1.0f;
        rtc.roughness_cutoff = 0.72f; rtc.max_ray_distance = 180.0f; rtc.shadow_sun_radius = 0.018f;
        rtc.shadow_blend = 0.85f; rtc.temporal_alpha = 0.14f; rtc.normal_bias = 0.06f;
        RHI_OK(tr_rhi_configure_raytracing(h, &rtc));

        constexpr uint32_t N = 1024u;
        std::vector<TrRhiInstance> inst(N);
        uint32_t mOff[3] = { 0u, 340u, 680u };
        uint32_t mCnt[3] = { 340u, 340u, N - 680u };
        for (uint32_t i = 0; i < N; ++i) {
            uint32_t slot = (i < 340u) ? 0u : ((i < 680u) ? 1u : 2u);
            float a = (float)i * 2.3999632f;
            float r = 4.0f + std::sqrt((float)i) * 1.6f;
            float y = 1.2f + std::sin(a * 2.0f) * 3.5f;
            mat4_trs(std::cos(a)*r, y, std::sin(a)*r, 0.2f*i, a, 0.0f, 0.85f, 0.85f, 0.85f, inst[i].model);
            inst[i].color_emissive[0] = 0.75f; inst[i].color_emissive[1] = 0.80f; inst[i].color_emissive[2] = 0.88f;
            inst[i].color_emissive[3] = (i % 12 == 0) ? 1.5f : 0.0f;
            inst[i].mat_meta[0] = 0.65f; inst[i].mat_meta[1] = 0.28f; inst[i].mat_meta[2] = (float)slot;
        }
        std::vector<TrRhiPointLight> lights(64);
        for (uint32_t i = 0; i < 64u; ++i) {
            float a = (float)i * (kTau / 64.0f);
            lights[i].pos_radius[0] = std::cos(a)*26.0f; lights[i].pos_radius[1] = 5.0f;
            lights[i].pos_radius[2] = std::sin(a)*26.0f; lights[i].pos_radius[3] = 22.0f;
            lights[i].color_intensity[0] = 0.35f; lights[i].color_intensity[1] = 0.75f;
            lights[i].color_intensity[2] = 1.0f;  lights[i].color_intensity[3] = 5.0f;
        }
        uint32_t feats = TR_RHI_FEAT_SHADOWS | TR_RHI_FEAT_BLOOM | TR_RHI_FEAT_GPU_CULL | TR_RHI_FEAT_LIGHTS
                       | TR_RHI_FEAT_GTAO | TR_RHI_FEAT_HIZ_OCCLUSION | TR_RHI_FEAT_VSM | TR_RHI_FEAT_CLUSTERED_LIGHTS
                       | TR_RHI_FEAT_GI | TR_RHI_FEAT_VOLUMETRICS | TR_RHI_FEAT_RT_REFLECTIONS | TR_RHI_FEAT_RT_SHADOWS
                       | TR_RHI_FEAT_ATMO_SKY;
        TrRhiSceneParams p{};
        float fpl[24];
        setup_scene_params(p, fpl, {0.0f, 18.0f, 44.0f}, {0.0f, 2.0f, 0.0f}, (float)W/(float)H, {0.55f,0.42f,0.65f}, 3.6f, feats, 64u, N, 1.4f);
        const auto backend = useVulkan ? TR_RHI_BACKEND_VULKAN : TR_RHI_BACKEND_D3D12;
        checked_batch(h, 10, p, fpl, inst.data(), N, mOff, mCnt, 3, lights.data(), 64, backend);
        auto result = checked_batch(h, 40, p, fpl, inst.data(), N, mOff, mCnt, 3, lights.data(), 64, backend);
        TrRhiRayTracingStats rts{};
        RHI_OK(tr_rhi_raytracing_stats(h, &rts));
        require(rts.rt_reflections_active && rts.rt_shadows_active, "RT not active");
        std::cout << "[" << (useVulkan ? "vulkan13" : "dx12") << " 1440p ultra RT] verified=" << result.frames
                  << " wall=" << result.wallMs << "ms FPS=" << result.fps() << " draws=" << result.draws << "\n";
        return result;
    };
    const auto dx = run_ultra_rt(false);
    const auto vk = run_ultra_rt(true);

    // ---- Bench 6: 2-Level GPU Virtual Terrain Clipmap + 32,768-cap GPU Compute Flora (1440p DX12) ----
    TrRhiPhase23Stats p23st{};
    FrameResult vt;
    {
        SceneGuard scene(tr_rhi_create_scene(W, H, 8192u, validation));
        const auto h = scene.handle;
        // Upload 4 BC7 terrain layer textures
        std::vector<uint8_t> tSand, tMoss, tRock, tScree;
        make_proc_surface_rgba(512, 1, 0.68f,0.58f,0.44f, 0.82f,0.72f,0.56f, tSand);
        make_proc_surface_rgba(512, 2, 0.16f,0.28f,0.12f, 0.34f,0.48f,0.20f, tMoss);
        make_proc_surface_rgba(512, 3, 0.22f,0.20f,0.19f, 0.42f,0.38f,0.36f, tRock);
        make_proc_surface_rgba(512, 4, 0.12f,0.13f,0.14f, 0.24f,0.25f,0.27f, tScree);
        uint32_t idSand  = tr_rhi_upload_rgba_as_bc7_bindless(h, 512, 512, 1, 1, 0xA01, tSand.data(), tSand.size());
        uint32_t idMoss  = tr_rhi_upload_rgba_as_bc7_bindless(h, 512, 512, 1, 1, 0xA02, tMoss.data(), tMoss.size());
        uint32_t idRock  = tr_rhi_upload_rgba_as_bc7_bindless(h, 512, 512, 1, 1, 0xA03, tRock.data(), tRock.size());
        uint32_t idScree = tr_rhi_upload_rgba_as_bc7_bindless(h, 512, 512, 1, 1, 0xA04, tScree.data(), tScree.size());
        require(std::min({idSand, idMoss, idRock, idScree}) >= 3u, "terrain texture upload failed");
        uint32_t layers[4] = {
            idSand  | (TR_RHI_BINDLESS_FLAT_NORMAL << 16),
            idMoss  | (TR_RHI_BINDLESS_FLAT_NORMAL << 16),
            idRock  | (TR_RHI_BINDLESS_FLAT_NORMAL << 16),
            idScree | (TR_RHI_BINDLESS_FLAT_NORMAL << 16),
        };
        RHI_OK(tr_rhi_set_terrain_layers(h, layers, 4u));

        std::vector<TrRhiPbrVertex> tv; std::vector<uint32_t> ti;
        build_basin_terrain_pbr(128, 320.0f, tv, ti);
        RHI_OK(tr_rhi_upload_pbr_mesh(h, 0u, tv.data(), tv.size(), ti.data(), ti.size()));
        TrRhiMeshMaterial tmat{};
        tmat.pbr_albedo_slot = idSand; tmat.pbr_normal_slot = TR_RHI_BINDLESS_FLAT_NORMAL; tmat.pbr_orm_slot = TR_RHI_BINDLESS_NEUTRAL_ORM;
        tmat.pbr_flags = TR_RHI_PBR_FLAG_TERRAIN_SPLAT | TR_RHI_PBR_FLAG_BINDLESS | TR_RHI_PBR_FLAG_VCOLOR;
        tmat.uv_scale = 14.0f; tmat.roughness_override = 0.88f;
        tmat.base_color[0]=tmat.base_color[1]=tmat.base_color[2]=tmat.base_color[3]=1.0f;
        RHI_OK(tr_rhi_set_mesh_material(h, 0u, &tmat));

        // Upload foliage mesh on slot 1
        std::vector<TrRhiPbrVertex> fv;
        fv.reserve(mTuft.verts.size());
        for (const auto &v : mTuft.verts) {
            TrRhiPbrVertex pv{};
            std::memcpy(pv.pos, v.pos, 12); std::memcpy(pv.normal, v.normal, 12); std::memcpy(pv.uv, v.uv, 8);
            pv.color = pack_rgba8(180, 220, 140, 255);
            fv.push_back(pv);
        }
        RHI_OK(tr_rhi_upload_pbr_mesh(h, 1u, fv.data(), fv.size(), mTuft.indices.data(), mTuft.indices.size()));
        TrRhiMeshMaterial fmat{};
        fmat.pbr_albedo_slot = idMoss; fmat.pbr_normal_slot = TR_RHI_BINDLESS_FLAT_NORMAL; fmat.pbr_orm_slot = TR_RHI_BINDLESS_NEUTRAL_ORM;
        fmat.pbr_flags = TR_RHI_PBR_FLAG_FOLIAGE | TR_RHI_PBR_FLAG_BINDLESS;
        fmat.uv_scale = 1.0f; fmat.roughness_override = 0.68f;
        fmat.base_color[0]=0.52f; fmat.base_color[1]=0.74f; fmat.base_color[2]=0.34f; fmat.base_color[3]=1.0f;
        RHI_OK(tr_rhi_set_mesh_material(h, 1u, &fmat));

        TrRhiPhase23Config p23{};
        p23.vt_enabled = 1u; p23.water_refract_enabled = 1u; p23.gpu_flora_enabled = 1u; p23.skirt_blend_enabled = 1u;
        RHI_OK(tr_rhi_configure_phase23(h, &p23));

        // Suitability mask (256x256 full-allow)
        std::vector<uint8_t> mask(256u * 256u * 4u, 255u);
        RHI_OK(tr_rhi_upload_gpu_flora_mask(h, 256u, 256u, mask.data()));
        TrRhiGpuFloraConfig fcfg{};
        fcfg.enabled = 1u; fcfg.layer_count = 4u; fcfg.mask_w = 256u; fcfg.mask_h = 256u;
        fcfg.world_min_x = -160.0f; fcfg.world_min_z = -160.0f; fcfg.world_span = 320.0f;
        fcfg.global_density_scale = 1.25f; fcfg.water_level = 0.0f;
        TrRhiGpuFloraLayer fl[4] = {};
        for (int k = 0; k < 4; ++k) {
            fl[k].mesh_slot = 1u; fl[k].mask_channel = 3u; fl[k].seed = 101u + k * 37u;
            fl[k].flags = TR_RHI_FLORA_FLAG_ACTIVE | TR_RHI_FLORA_FLAG_IS_PLANT | TR_RHI_FLORA_FLAG_ALIGN_SLOPE;
            fl[k].spacing = 1.25f + k * 0.45f; fl[k].density = 0.88f;
            fl[k].min_grade = 0.0f; fl[k].max_grade = 0.75f;
            fl[k].scale_min = 0.7f + k * 0.25f; fl[k].scale_max = 1.35f + k * 0.35f;
            fl[k].width_gain = 1.15f; fl[k].max_dist = 145.0f;
            fl[k].base_rgb[0] = 0.30f + k * 0.06f; fl[k].base_rgb[1] = 0.46f + k * 0.05f; fl[k].base_rgb[2] = 0.18f + k * 0.03f;
            fl[k].tint_mix = 0.45f; fl[k].water_level = 0.0f; fl[k].water_margin = 0.35f;
        }
        RHI_OK(tr_rhi_set_gpu_flora(h, &fcfg, fl));

        TrRhiInstance tInst{};
        mat4_identity(tInst.model);
        tInst.color_emissive[0]=tInst.color_emissive[1]=tInst.color_emissive[2]=1.0f;
        tInst.mat_meta[0]=0.0f; tInst.mat_meta[1]=0.88f; tInst.mat_meta[2]=0.0f;
        uint32_t mOff[1] = {0u}, mCnt[1] = {1u};
        uint32_t feats = TR_RHI_FEAT_SHADOWS | TR_RHI_FEAT_BLOOM | TR_RHI_FEAT_GPU_CULL | TR_RHI_FEAT_ATMO_SKY | TR_RHI_FEAT_GTAO | TR_RHI_FEAT_VSM;
        TrRhiLightingConfig lc{}; lc.enable_vsm = 1u;
        RHI_OK(tr_rhi_configure_lighting(h, &lc));
        TrRhiSceneParams p{}; float fpl[24];
        setup_scene_params(p, fpl, {0.0f, 26.0f, 76.0f}, {0.0f, 2.0f, 0.0f}, (float)W/(float)H, {0.6f,0.45f,0.5f}, 3.6f, feats, 0u, 1u, 1.0f);
        checked_batch(h, 8, p, fpl, &tInst, 1, mOff, mCnt, 1);
        vt = checked_batch(h, 40, p, fpl, &tInst, 1, mOff, mCnt, 1);
        RHI_OK(tr_rhi_phase23_stats(h, &p23st));
        require(p23st.vt_active && p23st.gpu_flora_active && p23st.gpu_flora_instances && p23st.vt_last_bake_us, "VT/flora workload incomplete");
        std::cout << "[vt+flora 1440p] verified=" << vt.frames << " wall=" << vt.wallMs << "ms FPS=" << vt.fps()
                  << " floraInstances=" << p23st.gpu_flora_instances << "\n";
    }

    // Query Phase 16 Zero-Hitch Placed Texture Heap stats from hProbe
    TrRhiPhase16Stats p16st{};
    RHI_OK(tr_rhi_phase16_stats(hProbe, &p16st));
    require(p16st.placed_tex_pool_active && p16st.placed_tex_total_allocs, "placed texture pool inactive");

    // Emit clean JSON
    js << "{\n";
    js << "  \"environment\": {\n";
    js << "    \"adapter\": \"" << json_escape(adapterName) << "\",\n";
    js << "    \"vramMb\": " << caps.dedicated_vram_mb << ",\n";
    js << "    \"agilitySdk\": " << caps.agility_sdk_ver << ",\n";
    js << "    \"shaderModel\": \"6." << (caps.shader_model & 0xFu) << "\",\n";
    js << "    \"meshShaderTier\": " << caps.mesh_shader_tier << ",\n";
    js << "    \"raytracingTier\": " << caps.raytracing_tier << ",\n";
    js << "    \"enhancedBarriers\": " << caps.enhanced_barriers << ",\n";
    js << "    \"bindlessTier\": " << caps.bindless_tier << ",\n";
    js << "    \"validation\": " << (validation ? "true" : "false") << ",\n";
    js << "    \"vulkan13Available\": " << (vkAvail ? "true" : "false") << "\n";
    js << "  },\n";
    js << R"(  "timing": {
    "gpu_ms": "Hardware timestamps; mean of gpuSamples distinct measured frames or SDF dispatch groups",
    "cpu_submit_ms": "Host recording/submission, not GPU execution. Free-frame mean, offscreen timestamp-frame sample, BC7 mean per texture, or last combined skin/IK dispatch",
    "wall_ms": "Frame batch elapsed time per frame including GPU drain; no image readback. SDF includes mesh readback, validation and upload call",
    "fps": "1000 / wall_ms, not displayed refresh rate"
  },
  "benchmarks": {
)";
    auto frames_json = [&](const char *name, const char *resolution, const FrameResult &r) {
        js << "    \"" << name << "\": { \"resolution\": \"" << resolution << "\", \"verifiedFrames\": " << r.frames
           << ", \"wall_ms\": " << r.wallMs << ", \"fps\": " << r.fps() << ", \"draws\": " << r.draws
           << ", \"gpu_ms\": " << r.gpuMs << ", \"gpuSamples\": " << r.gpuSamples << ", \"lastGpuFrame\": " << r.lastGpuFrame
           << ", \"cpu_submit_ms\": " << r.cpuMs;
    };
    auto rt_json = [&](const char *name, const FrameResult &r) {
        frames_json(name, "2560x1440", r);
        js << ", \"instances\": 1024, \"lights\": 64, \"rtActive\": 1, \"path\": \"offscreen\" },\n";
    };
    rt_json("dx12_1440p_ultra_rt", dx);
    rt_json("vulkan_1440p_ultra_rt", vk);
    auto free_json = [&](const char *name, const char *resolution, uint32_t count, const FrameResult &r) {
        frames_json(name, resolution, r);
        js << ", \"instances\": " << count << ", \"boltLights\": " << r.boltLights
           << ", \"poseInterpActive\": 1, \"path\": \"hidden_hwnd_free_frame\" },\n";
    };
    free_json("megascale_65k_1440p", "2560x1440", 65536, ms1440);
    free_json("megascale_65k_1080p", "1920x1080", 65536, ms1080);
    free_json("instanced_25k_720p", "1280x720", 25000, ms25k);
    js << "    \"gpu_bc7_1k\": { \"textures\": " << kBc7Count << ", \"dim\": 1024, \"cpu_submit_ms\": " << bc7PerTexMs
       << ", \"submitMpixPerSec\": " << bc7MpixPerSec << ", \"vramSavedBytes\": " << savedBytes << " },\n";
    for (const auto &s : {sdf64, sdf128}) {
        js << "    \"gpu_sdf_" << s.grid_dim << "\": { \"gridDim\": " << s.grid_dim << ", \"gpuSamples\": 5, \"gpu_ms\": " << s.gpu_us / 1000.0
           << ", \"wall_ms\": " << s.total_us / 1000.0 << ", \"vertices\": " << s.vertex_count << ", \"triangles\": " << s.triangle_count
           << ", \"skinned\": " << s.skinned << ", \"watertight\": " << s.watertight_ok << " },\n";
    }
    js << "    \"gpu_skin_ik_1024\": { \"chains\": " << kIkCount << ", \"cpu_submit_ms\": " << p12st.gpu_skin_pass_us / 1000.0
       << ", \"slotsSolved\": " << p21st.gpu_ik_slots_solved << " },\n";
    frames_json("gpu_vt_flora_1440p", "2560x1440", vt);
    js << ", \"path\": \"offscreen\", \"vtActive\": " << p23st.vt_active << ", \"vtBake\": { \"cpu_submit_ms\": " << p23st.vt_last_bake_us / 1000.0
       << " }, \"floraInstances\": " << p23st.gpu_flora_instances << " },\n";
    js << "    \"placed_tex_pool\": { \"active\": " << p16st.placed_tex_pool_active << ", \"heaps\": " << p16st.placed_tex_heaps << ", \"totalAllocs\": " << p16st.placed_tex_total_allocs << ", \"fallbacks\": " << p16st.placed_tex_fallbacks << ", \"capMb\": " << p16st.placed_tex_cap_mb << " }\n";
    js << "  }\n";
    js << "}\n";

    std::ofstream out(jsonOutPath);
    out << js.str();
    out.close();
    require(out.good(), "could not write benchmark JSON");
    std::cout << "Wrote " << jsonOutPath << "\n";
    return 0;
}

// ---- Live Native DX12 Cinematic Showcase Capture (--capture-showcase <dir>) ----
int run_showcase_capture(const std::string &outDir, uint32_t W, uint32_t H, uint32_t frames) {
    std::filesystem::create_directories(outDir);
    uint64_t h = tr_rhi_create_scene(W, H, 8192u, 0u);
    if (!h) {
        std::cerr << "ERROR: tr_rhi_create_scene failed for showcase\n";
        return 1;
    }

    // 1. Configure BC7 GPU auto-transcoder + upload procedural PBR surface maps
    TrRhiPhase20Config p20{};
    p20.auto_bc7_enabled = 1u; p20.auto_bc7_min_dim = 128u; p20.bc7_try_mode5 = 1u;
    tr_rhi_configure_phase20(h, &p20);

    std::vector<uint8_t> tSand, tMoss, tRock, tBasalt, tGold;
    make_proc_surface_rgba(512, 11, 0.32f,0.28f,0.24f, 0.48f,0.41f,0.34f, tSand);
    make_proc_surface_rgba(512, 22, 0.09f,0.24f,0.12f, 0.22f,0.42f,0.17f, tMoss);
    make_proc_surface_rgba(512, 33, 0.12f,0.13f,0.16f, 0.24f,0.24f,0.28f, tRock);
    make_proc_surface_rgba(512, 44, 0.07f,0.09f,0.13f, 0.18f,0.21f,0.27f, tBasalt);
    make_proc_surface_rgba(512, 55, 0.86f,0.66f,0.26f, 1.00f,0.84f,0.44f, tGold);
    uint32_t idSand   = tr_rhi_upload_rgba_as_bc7_bindless(h, 512, 512, 1, 1, 0xB01, tSand.data(), tSand.size());
    uint32_t idMoss   = tr_rhi_upload_rgba_as_bc7_bindless(h, 512, 512, 1, 1, 0xB02, tMoss.data(), tMoss.size());
    uint32_t idRock   = tr_rhi_upload_rgba_as_bc7_bindless(h, 512, 512, 1, 1, 0xB03, tRock.data(), tRock.size());
    uint32_t idBasalt = tr_rhi_upload_rgba_as_bc7_bindless(h, 512, 512, 1, 1, 0xB04, tBasalt.data(), tBasalt.size());
    uint32_t idGold   = tr_rhi_upload_rgba_as_bc7_bindless(h, 512, 512, 1, 1, 0xB05, tGold.data(), tGold.size());

    uint32_t layers[4] = {
        idSand   | (TR_RHI_BINDLESS_FLAT_NORMAL << 16),
        idMoss   | (TR_RHI_BINDLESS_FLAT_NORMAL << 16),
        idRock   | (TR_RHI_BINDLESS_FLAT_NORMAL << 16),
        idBasalt | (TR_RHI_BINDLESS_FLAT_NORMAL << 16),
    };
    tr_rhi_set_terrain_layers(h, layers, 4u);

    // 2. Upload Terrain Basin (slot 0), RT Water Plane (slot 1), Gyroscope Ring (slot 2), Shard (slot 3), Pillar (slot 4), Flora Tuft (slot 5)
    std::vector<TrRhiPbrVertex> tv, wv, fv;
    std::vector<uint32_t> ti, wi;
    build_basin_terrain_pbr(160, 320.0f, tv, ti);
    build_water_plane_pbr(96, 260.0f, 0.0f, wv, wi);
    auto mRing   = make_torus(64, 24, 6.4f, 0.34f);
    auto mShard  = make_shard(0.85f, 0.32f, 0.20f);
    auto mPillar = make_cylinder_pillar(20, 1.15f, 0.72f, 9.5f);
    auto mTuft   = make_tuft_mesh();
    auto mCore   = make_sphere(32, 24, 1.30f);

    tr_rhi_upload_pbr_mesh(h, 0u, tv.data(), tv.size(), ti.data(), ti.size());
    {
        TrRhiMeshMaterial m{};
        m.pbr_albedo_slot = idSand; m.pbr_normal_slot = TR_RHI_BINDLESS_FLAT_NORMAL; m.pbr_orm_slot = TR_RHI_BINDLESS_NEUTRAL_ORM;
        m.pbr_flags = TR_RHI_PBR_FLAG_TERRAIN_SPLAT | TR_RHI_PBR_FLAG_BINDLESS | TR_RHI_PBR_FLAG_VCOLOR;
        m.uv_scale = 14.0f; m.roughness_override = 0.86f;
        m.base_color[0]=m.base_color[1]=m.base_color[2]=m.base_color[3]=1.0f;
        tr_rhi_set_mesh_material(h, 0u, &m);
    }

    tr_rhi_upload_pbr_mesh(h, 1u, wv.data(), wv.size(), wi.data(), wi.size());
    {
        TrRhiMeshMaterial m{};
        m.pbr_albedo_slot = TR_RHI_BINDLESS_WHITE; m.pbr_normal_slot = TR_RHI_BINDLESS_FLAT_NORMAL; m.pbr_orm_slot = TR_RHI_BINDLESS_NEUTRAL_ORM;
        m.pbr_flags = TR_RHI_PBR_FLAG_WATER | TR_RHI_PBR_FLAG_BINDLESS;
        m.uv_scale = 1.0f; m.metallic_override = 0.02f; m.roughness_override = 0.04f;
        m.base_color[0] = 0.03f; m.base_color[1] = 0.24f; m.base_color[2] = 0.36f; m.base_color[3] = 1.0f;
        tr_rhi_set_mesh_material(h, 1u, &m);
    }

    auto upload_pbr_from_simple = [&](uint32_t slot, const SimpleMesh &sm, uint32_t texId, uint32_t flags, float met, float rough, float r, float g, float b) {
        std::vector<TrRhiPbrVertex> pv; pv.reserve(sm.verts.size());
        for (const auto &v : sm.verts) {
            TrRhiPbrVertex o{};
            std::memcpy(o.pos, v.pos, 12); std::memcpy(o.normal, v.normal, 12); std::memcpy(o.uv, v.uv, 8);
            o.color = 0xFFFFFFFFu;
            pv.push_back(o);
        }
        tr_rhi_upload_pbr_mesh(h, slot, pv.data(), pv.size(), sm.indices.data(), sm.indices.size());
        TrRhiMeshMaterial m{};
        m.pbr_albedo_slot = texId; m.pbr_normal_slot = TR_RHI_BINDLESS_FLAT_NORMAL; m.pbr_orm_slot = TR_RHI_BINDLESS_NEUTRAL_ORM;
        m.pbr_flags = flags | TR_RHI_PBR_FLAG_BINDLESS;
        m.uv_scale = 1.0f; m.metallic_override = met; m.roughness_override = rough;
        m.base_color[0]=r; m.base_color[1]=g; m.base_color[2]=b; m.base_color[3]=1.0f;
        tr_rhi_set_mesh_material(h, slot, &m);
    };
    upload_pbr_from_simple(2u, mRing,   idGold,   TR_RHI_PBR_FLAG_BARE_METAL | TR_RHI_PBR_FLAG_HULL_DETAIL, 0.94f, 0.16f, 0.98f, 0.80f, 0.44f);
    upload_pbr_from_simple(3u, mShard,  idBasalt, TR_RHI_PBR_FLAG_BARE_METAL, 0.86f, 0.22f, 0.82f, 0.90f, 1.00f);
    upload_pbr_from_simple(4u, mPillar, idBasalt, TR_RHI_PBR_FLAG_TRIPLANAR_ORGANIC | TR_RHI_PBR_FLAG_HULL_DETAIL, 0.48f, 0.36f, 0.44f, 0.48f, 0.56f);
    upload_pbr_from_simple(5u, mTuft,   idMoss,   TR_RHI_PBR_FLAG_FOLIAGE, 0.0f, 0.66f, 0.38f, 0.64f, 0.24f);
    // Slot 6: Per-instance incandescent HDR plasma core & cyan/amber beacons (TR_RHI_PBR_FLAG_THRUSTER adds hot Fresnel core + bloom)
    upload_pbr_from_simple(6u, mCore,   TR_RHI_BINDLESS_WHITE, TR_RHI_PBR_FLAG_THRUSTER, 0.0f, 0.12f, 1.0f, 1.0f, 1.0f);

    // 3. Sculpt Sleek Obsidian-Titanium Helios Sanctuary Monument LIVE ON GPU via Phase 21 SDF + Surface Nets (slot 7)!
    TrRhiPhase21Config p21{};
    p21.gpu_ik_enabled = 1u; p21.sdf_enabled = 1u; p21.triplanar_organic_enabled = 1u;
    tr_rhi_configure_phase21(h, &p21);
    std::vector<TrRhiSdfPrim> heroPrims;
    auto hp = [&](uint32_t kind, uint32_t op, float k, float x0, float y0, float z0, float w0,
                  float x1, float y1, float z1, float w1, float cr, float cg, float cb, float rough) {
        TrRhiSdfPrim p{};
        p.kind = kind; p.op = op; p.smooth_k = k;
        p.p0[0]=x0; p.p0[1]=y0; p.p0[2]=z0; p.p0[3]=w0;
        p.p1[0]=x1; p.p1[1]=y1; p.p1[2]=z1; p.p1[3]=w1;
        p.color[0]=cr; p.color[1]=cg; p.color[2]=cb; p.color[3]=rough;
        heroPrims.push_back(p);
    };
    // Lower ceremonial anchor torus + elevated halo crown + 4 graceful swept cathedral ribs + carved central oculus
    hp(TR_RHI_SDF_PRIM_TORUS,     TR_RHI_SDF_OP_UNION,           0.0f,  0.0f,-2.7f, 0.0f, 3.6f, 0,0,0, 0.62f, 0.22f,0.26f,0.34f, 0.24f);
    hp(TR_RHI_SDF_PRIM_TORUS,     TR_RHI_SDF_OP_SMOOTH_UNION,    0.55f, 0.0f, 3.1f, 0.0f, 2.3f, 0,0,0, 0.44f, 0.34f,0.38f,0.46f, 0.20f);
    hp(TR_RHI_SDF_PRIM_CAPSULE,   TR_RHI_SDF_OP_SMOOTH_UNION,    0.65f,-3.4f,-2.9f, 0.0f, 0.56f,-1.9f, 3.5f, 0.0f, 0.0f, 0.18f,0.22f,0.28f, 0.26f);
    hp(TR_RHI_SDF_PRIM_CAPSULE,   TR_RHI_SDF_OP_SMOOTH_UNION,    0.65f, 3.4f,-2.9f, 0.0f, 0.56f, 1.9f, 3.5f, 0.0f, 0.0f, 0.18f,0.22f,0.28f, 0.26f);
    hp(TR_RHI_SDF_PRIM_CAPSULE,   TR_RHI_SDF_OP_SMOOTH_UNION,    0.65f, 0.0f,-2.9f,-3.4f, 0.56f, 0.0f, 3.5f,-1.9f, 0.0f, 0.18f,0.22f,0.28f, 0.26f);
    hp(TR_RHI_SDF_PRIM_CAPSULE,   TR_RHI_SDF_OP_SMOOTH_UNION,    0.65f, 0.0f,-2.9f, 3.4f, 0.56f, 0.0f, 3.5f, 1.9f, 0.0f, 0.18f,0.22f,0.28f, 0.26f);
    hp(TR_RHI_SDF_PRIM_ELLIPSOID, TR_RHI_SDF_OP_SMOOTH_UNION,    0.55f, 0.0f,-3.8f, 0.0f, 0.0f, 3.8f, 0.9f, 3.8f, 0.0f, 0.24f,0.26f,0.32f, 0.34f);
    hp(TR_RHI_SDF_PRIM_SPHERE,    TR_RHI_SDF_OP_SMOOTH_SUBTRACT, 0.40f, 0.0f, 0.4f, 0.0f, 2.55f,0,0,0,0, 0.12f,0.14f,0.18f, 0.18f);

    TrRhiSdfGenRequest sreq{};
    sreq.dst_mesh_slot = 7u; sreq.grid_dim = 96u; sreq.prim_count = (uint32_t)heroPrims.size();
    sreq.flags = TR_RHI_SDF_FLAG_TRIPLANAR | TR_RHI_SDF_FLAG_UPLOAD_MESH;
    sreq.bounds_min[0]=-5.2f; sreq.bounds_min[1]=-5.2f; sreq.bounds_min[2]=-5.2f;
    sreq.bounds_max[0]= 5.2f; sreq.bounds_max[1]= 5.2f; sreq.bounds_max[2]= 5.2f;
    sreq.noise_amp = 0.08f; sreq.noise_freq = 1.8f; sreq.seed = 77u; sreq.metallic = 0.72f;
    TrRhiSdfGenResult sres{};
    tr_rhi_generate_sdf_mesh(h, &sreq, heroPrims.data(), nullptr, &sres);
    {
        TrRhiMeshMaterial m{};
        m.pbr_albedo_slot = idBasalt; m.pbr_normal_slot = TR_RHI_BINDLESS_FLAT_NORMAL; m.pbr_orm_slot = TR_RHI_BINDLESS_NEUTRAL_ORM;
        m.pbr_flags = TR_RHI_PBR_FLAG_TRIPLANAR_ORGANIC | TR_RHI_PBR_FLAG_BARE_METAL | TR_RHI_PBR_FLAG_BINDLESS;
        m.uv_scale = 1.0f; m.metallic_override = 0.78f; m.roughness_override = 0.22f;
        m.base_color[0]=0.38f; m.base_color[1]=0.44f; m.base_color[2]=0.54f; m.base_color[3]=1.0f;
        tr_rhi_set_mesh_material(h, 7u, &m);
    }
    std::cout << "[showcase] GPU SDF monument (96^3): verts=" << sres.vertex_count << " tris=" << sres.triangle_count
              << " gpuUs=" << sres.gpu_us << "\n";

    // 4. Configure AAA DX12 Lighting, RT, Volumetric Clouds + Planetary Rings, Virtual Terrain Clipmap & GPU Compute Flora
    TrRhiLightingConfig lc{};
    lc.enable_vsm = 1u; lc.enable_clustered = 1u; lc.enable_gi = 1u; lc.enable_volumetrics = 1u;
    lc.vsm_bias = 1.0f; lc.vsm_softness = 1.0f; lc.gi_intensity = 1.15f; lc.gi_ao_strength = 0.68f;
    lc.vol_density = 0.72f; lc.vol_height_falloff = 0.055f; lc.vol_scattering_g = 0.72f;
    tr_rhi_configure_lighting(h, &lc);

    TrRhiRayTracingConfig rtc{};
    rtc.enable_rt_reflections = 1u; rtc.enable_rt_shadows = 1u; rtc.enable_rt_gi = 0u;
    rtc.half_res = 1u; rtc.denoise_passes = 2u; rtc.reflection_intensity = 1.15f;
    rtc.roughness_cutoff = 0.72f; rtc.max_ray_distance = 220.0f; rtc.shadow_sun_radius = 0.022f;
    rtc.shadow_blend = 0.85f; rtc.temporal_alpha = 0.16f; rtc.normal_bias = 0.06f;
    tr_rhi_configure_raytracing(h, &rtc);

    TrRhiNextGenConfig ng{};
    ng.rt_water_enabled = 1u; ng.foliage_stamps_enabled = 1u;
    tr_rhi_configure_nextgen(h, &ng);

    TrRhiPhase6Config p6{};
    p6.vol_clouds_enabled = 1u; p6.cloud_shadow_enabled = 1u;
    p6.cloud_coverage = 0.44f; p6.cloud_base_alt = 110.0f; p6.cloud_top_alt = 240.0f;
    p6.cloud_density = 1.05f; p6.cloud_shadow_strength = 0.48f;
    p6.ring_intensity = 0.72f; p6.ring_tilt_rad = 0.36f;
    p6.tonemap_mode = TR_RHI_TONEMAP_AGX;
    tr_rhi_configure_phase6(h, &p6);

    TrRhiWeatherConfig wx{};
    wx.enabled = 1u;
    wx.wx_zenith[0]  = 0.025f; wx.wx_zenith[1]  = 0.065f; wx.wx_zenith[2]  = 0.20f; wx.wx_zenith[3] = 0.55f;
    wx.wx_horizon[0] = 0.96f;  wx.wx_horizon[1] = 0.38f;  wx.wx_horizon[2] = 0.16f; wx.wx_horizon[3] = 0.55f;
    wx.wx_optics[0]  = 1.25f;  wx.wx_optics[1]  = 0.25f;  wx.wx_optics[2]  = 0.08f; wx.wx_optics[3] = 0.35f;
    wx.wx_formation[0]=0.68f;  wx.wx_formation[1]=0.58f;  wx.wx_formation[2]=0.38f; wx.wx_formation[3]=0.15f;
    wx.wx_sky_flow[0]=0.02f;   wx.wx_sky_flow[1]=0.01f;   wx.wx_sky_flow[2]=4.2f;  wx.wx_sky_flow[3]=0.85f;
    wx.wx_wind_fog[0]=4.5f;    wx.wx_wind_fog[1]=2.0f;    wx.wx_wind_fog[2]=110.0f;wx.wx_wind_fog[3]=380.0f;
    tr_rhi_configure_weather(h, &wx);

    TrRhiPhase23Config p23{};
    p23.vt_enabled = 1u; p23.water_refract_enabled = 1u; p23.gpu_flora_enabled = 1u; p23.skirt_blend_enabled = 1u;
    tr_rhi_configure_phase23(h, &p23);

    std::vector<uint8_t> mask(256u * 256u * 4u, 255u);
    tr_rhi_upload_gpu_flora_mask(h, 256u, 256u, mask.data());
    TrRhiGpuFloraConfig fcfg{};
    fcfg.enabled = 1u; fcfg.layer_count = 3u; fcfg.mask_w = 256u; fcfg.mask_h = 256u;
    fcfg.world_min_x = -160.0f; fcfg.world_min_z = -160.0f; fcfg.world_span = 320.0f;
    fcfg.global_density_scale = 1.15f; fcfg.water_level = 0.0f;
    TrRhiGpuFloraLayer fl[3] = {};
    for (int k = 0; k < 3; ++k) {
        fl[k].mesh_slot = 5u; fl[k].mask_channel = 3u; fl[k].seed = 73u + k * 59u;
        fl[k].flags = TR_RHI_FLORA_FLAG_ACTIVE | TR_RHI_FLORA_FLAG_IS_PLANT | TR_RHI_FLORA_FLAG_ALIGN_SLOPE;
        fl[k].spacing = 1.45f + k * 0.65f; fl[k].density = 0.84f;
        fl[k].min_grade = 0.0f; fl[k].max_grade = 0.62f;
        fl[k].scale_min = 0.75f + k * 0.35f; fl[k].scale_max = 1.45f + k * 0.45f;
        fl[k].width_gain = 1.25f; fl[k].max_dist = 135.0f;
        fl[k].base_rgb[0] = 0.24f + k * 0.08f; fl[k].base_rgb[1] = 0.44f + k * 0.06f; fl[k].base_rgb[2] = 0.16f + k * 0.02f;
        fl[k].tint_mix = 0.40f; fl[k].water_level = 0.0f; fl[k].water_margin = 0.40f;
    }
    tr_rhi_set_gpu_flora(h, &fcfg, fl);

    // 5. Render 16 warmup frames + `frames` seamless orbital frames
    constexpr uint32_t kShards = 640u;
    constexpr uint32_t kPillars = 8u;
    constexpr float kPillarRadius = 23.5f;
    std::vector<uint8_t> rgba((size_t)W * (size_t)H * 4u);
    std::vector<TrRhiInstance> insts;
    std::vector<TrRhiPointLight> lights(24);
    std::vector<TrRhiVfxInstance> vfx;

    const uint32_t feats = TR_RHI_FEAT_SHADOWS | TR_RHI_FEAT_BLOOM | TR_RHI_FEAT_GPU_CULL | TR_RHI_FEAT_LIGHTS
                         | TR_RHI_FEAT_ATMO_SKY | TR_RHI_FEAT_GTAO | TR_RHI_FEAT_HIZ_OCCLUSION
                         | TR_RHI_FEAT_VSM | TR_RHI_FEAT_CLUSTERED_LIGHTS | TR_RHI_FEAT_GI
                         | TR_RHI_FEAT_VOLUMETRICS | TR_RHI_FEAT_RT_REFLECTIONS | TR_RHI_FEAT_RT_SHADOWS
                         | TR_RHI_FEAT_VOL_CLOUDS;

    uint64_t gpuUsSum = 0; uint32_t gpuValid = 0;
    for (int f = -16; f < (int)frames; ++f) {
        float phase = (f < 0) ? 0.0f : ((float)f / (float)frames) * kTau;
        float tSec = 2.0f + phase * 1.4f;

        // Build instances grouped strictly by mesh slot [0..7]
        insts.clear();
        uint32_t mOff[8] = {}, mCnt[8] = {};
        auto push_i = [&](uint32_t slot, const TrRhiInstance &ins) {
            if (mCnt[slot] == 0) mOff[slot] = (uint32_t)insts.size();
            mCnt[slot]++;
            insts.push_back(ins);
        };

        // Slot 0: Terrain basin
        {
            TrRhiInstance ins{}; mat4_identity(ins.model);
            ins.color_emissive[0]=ins.color_emissive[1]=ins.color_emissive[2]=1.0f;
            ins.mat_meta[0]=0.0f; ins.mat_meta[1]=0.86f; ins.mat_meta[2]=0.0f;
            push_i(0u, ins);
        }
        // Slot 1: Mirror RT water basin
        {
            TrRhiInstance ins{}; mat4_identity(ins.model);
            ins.color_emissive[0]=0.05f; ins.color_emissive[1]=0.26f; ins.color_emissive[2]=0.38f;
            ins.mat_meta[0]=0.02f; ins.mat_meta[1]=0.04f; ins.mat_meta[2]=1.0f;
            push_i(1u, ins);
        }
        // Slot 2: Counter-rotating gold gyroscope rings
        for (int g = 0; g < 2; ++g) {
            TrRhiInstance ins{};
            float sc = (g == 0) ? 1.04f : 1.36f;
            float rx = (g == 0) ? (0.45f + phase) : (-0.35f - phase);
            float ry = (g == 0) ? (phase * 2.0f) : (-phase);
            float rz = (g == 0) ? 0.35f : -0.52f;
            mat4_trs(0.0f, 8.0f, 0.0f, rx, ry, rz, sc, sc, sc, ins.model);
            ins.color_emissive[0] = (g == 0) ? 0.98f : 0.78f;
            ins.color_emissive[1] = (g == 0) ? 0.80f : 0.86f;
            ins.color_emissive[2] = (g == 0) ? 0.44f : 0.95f;
            ins.color_emissive[3] = 0.08f;
            ins.mat_meta[0] = 0.94f; ins.mat_meta[1] = 0.16f; ins.mat_meta[2] = 2.0f;
            push_i(2u, ins);
        }
        // Slot 3: 640 sleek metallic orbital shards sweeping in twin harmonic ribbons around the sanctuary
        for (uint32_t i = 0; i < kShards; ++i) {
            float fi = (float)i;
            float arm = (i & 1u) ? kPi : 0.0f;
            float u = fi / (float)kShards;
            float ang = u * kTau * 5.0f + arm + phase * (1.0f + (i % 3 == 0 ? 1.0f : 0.0f));
            float rad = 9.5f + u * 10.5f + std::sin(u * kTau * 4.0f + phase) * 1.1f;
            float y   = 3.4f + std::sin(ang * 2.0f - phase) * 2.4f + u * 7.8f;
            float sc  = 0.18f + 0.16f * std::fmod(fi * 0.618f, 1.0f);
            TrRhiInstance ins{};
            mat4_trs(std::cos(ang)*rad, y, std::sin(ang)*rad, 0.25f, -ang, 0.20f, sc, sc, sc, ins.model);
            bool cyan = (i % 3 != 0);
            ins.color_emissive[0] = cyan ? 0.30f : 1.00f;
            ins.color_emissive[1] = cyan ? 0.90f : 0.62f;
            ins.color_emissive[2] = cyan ? 1.00f : 0.24f;
            ins.color_emissive[3] = (i % 8 == 0) ? 1.8f : 0.18f;
            ins.mat_meta[0] = 0.88f; ins.mat_meta[1] = 0.20f; ins.mat_meta[2] = 3.0f;
            push_i(3u, ins);
        }
        // Slot 4: 8 basalt sea-monolith pillars rising gracefully out of the deep lagoon
        for (uint32_t p = 0; p < kPillars; ++p) {
            float a = (float)p * (kTau / (float)kPillars) + 0.32f;
            float px = std::cos(a) * kPillarRadius, pz = std::sin(a) * kPillarRadius;
            float py = -8.2f; // anchored deep below lagoon floor
            float sy = 1.24f + 0.16f * (p % 3); // tops emerge 3.6..6.6m above water
            TrRhiInstance ins{};
            mat4_trs(px, py, pz, 0.0f, -a, 0.0f, 0.88f, sy, 0.88f, ins.model);
            ins.color_emissive[0]=0.42f; ins.color_emissive[1]=0.48f; ins.color_emissive[2]=0.58f;
            ins.mat_meta[0]=0.54f; ins.mat_meta[1]=0.32f; ins.mat_meta[2]=4.0f;
            push_i(4u, ins);
        }
        // Slot 5: keep slot 5 reserved for GPU Compute Flora (zero CPU instances!)
        // Slot 6: Glowing cyan plasma core + 8 incandescent cyan & golden amber pillar beacons
        {
            TrRhiInstance core{};
            float pulse = 1.02f + 0.07f * std::sin(phase * 2.0f);
            mat4_trs(0.0f, 8.0f, 0.0f, 0.0f, phase, 0.0f, pulse, pulse, pulse, core.model);
            core.color_emissive[0]=0.18f; core.color_emissive[1]=0.90f; core.color_emissive[2]=1.00f; core.color_emissive[3]=2.1f;
            core.mat_meta[0]=0.0f; core.mat_meta[1]=0.1f; core.mat_meta[2]=6.0f;
            push_i(6u, core);
            for (uint32_t p = 0; p < kPillars; ++p) {
                float a = (float)p * (kTau / (float)kPillars) + 0.32f;
                float px = std::cos(a) * kPillarRadius, pz = std::sin(a) * kPillarRadius;
                float sy = 1.24f + 0.16f * (p % 3);
                float ph = -8.2f + sy * 9.5f + 0.82f;
                TrRhiInstance b{};
                mat4_trs(px, ph, pz, 0.0f, 0.0f, 0.0f, 0.38f, 0.38f, 0.38f, b.model);
                bool warm = (p & 1u) != 0;
                b.color_emissive[0] = warm ? 1.00f : 0.18f;
                b.color_emissive[1] = warm ? 0.52f : 0.90f;
                b.color_emissive[2] = warm ? 0.12f : 1.00f;
                b.color_emissive[3] = 2.0f;
                b.mat_meta[0]=0.0f; b.mat_meta[1]=0.1f; b.mat_meta[2]=6.0f;
                push_i(6u, b);
            }
        }
        // Slot 7: GPU SDF + Surface Nets Hero Monument
        {
            TrRhiInstance mon{};
            mat4_trs(0.0f, 7.5f, 0.0f, 0.0f, phase * 0.5f, 0.0f, 1.38f, 1.38f, 1.38f, mon.model);
            mon.color_emissive[0]=0.38f; mon.color_emissive[1]=0.45f; mon.color_emissive[2]=0.56f; mon.color_emissive[3]=0.02f;
            mon.mat_meta[0]=0.82f; mon.mat_meta[1]=0.20f; mon.mat_meta[2]=7.0f;
            push_i(7u, mon);
        }

        // Dynamic clustered point lights (core + 8 beacons + 15 orbital sparks)
        lights[0] = { { 0.0f, 8.0f, 0.0f, 48.0f }, { 0.22f, 0.90f, 1.00f, 13.0f } };
        for (uint32_t p = 0; p < kPillars; ++p) {
            float a = (float)p * (kTau / (float)kPillars) + 0.32f;
            float px = std::cos(a) * kPillarRadius, pz = std::sin(a) * kPillarRadius;
            float sy = 1.24f + 0.16f * (p % 3);
            float ph = -8.2f + sy * 9.5f + 0.82f;
            bool warm = (p & 1u) != 0;
            lights[1 + p] = { { px, ph, pz, 28.0f }, { warm ? 1.0f : 0.20f, warm ? 0.54f : 0.90f, warm ? 0.14f : 1.0f, 8.5f } };
        }
        for (uint32_t k = 0; k < 15u; ++k) {
            float a = (float)k * (kTau / 15.0f) + phase;
            float r = 13.0f + (k % 3) * 5.5f;
            lights[9 + k] = { { std::cos(a)*r, 5.5f + std::sin(a*2.0f)*2.8f, std::sin(a)*r, 18.0f },
                              { (k%2)?1.0f:0.26f, (k%2)?0.56f:0.90f, (k%2)?0.18f:1.0f, 4.2f } };
        }

        // Additive HDR volumetric glow + energy rings around centerpiece
        vfx.clear();
        TrRhiVfxInstance glow{};
        glow.p0_rad[0]=0.0f; glow.p0_rad[1]=8.0f; glow.p0_rad[2]=0.0f; glow.p0_rad[3]=3.6f;
        glow.p1_kind[3]=(float)TR_RHI_VFX_GLOW;
        glow.color_intensity[0]=0.16f; glow.color_intensity[1]=0.88f; glow.color_intensity[2]=1.00f; glow.color_intensity[3]=1.45f;
        vfx.push_back(glow);
        TrRhiVfxInstance ring{};
        ring.p0_rad[0]=0.0f; ring.p0_rad[1]=1.2f; ring.p0_rad[2]=0.0f; ring.p0_rad[3]=11.4f + 1.1f * std::sin(phase * 2.0f);
        ring.p1_kind[3]=(float)TR_RHI_VFX_RING;
        ring.color_intensity[0]=0.22f; ring.color_intensity[1]=0.90f; ring.color_intensity[2]=1.00f; ring.color_intensity[3]=1.65f;
        vfx.push_back(ring);
        tr_rhi_set_vfx(h, vfx.data(), vfx.size());

        // Sweeping elevated cinematic orbital camera gliding over the mirror lagoon & coastal cliffs
        float camAng = 0.72f + phase;
        float camDist = 42.0f + std::sin(phase * 2.0f) * 2.5f;
        float camY = 10.6f + std::sin(phase) * 2.2f;
        Vec3 eye = { std::cos(camAng) * camDist, camY, std::sin(camAng) * camDist };
        Vec3 tgt = { 0.0f, 6.2f, 0.0f };
        Vec3 sunDir = { -0.76f, 0.20f, -0.62f }; // Low dramatic golden-hour sun through the cove opening!

        TrRhiSceneParams sp{};
        float fpl[24];
        setup_scene_params(sp, fpl, eye, tgt, (float)W/(float)H, sunDir, 4.2f, feats, (uint32_t)lights.size(), (uint32_t)insts.size(), tSec);

        TrRhiFrameStats fst{};
        if (!tr_rhi_render_scene_rgba8(
                h, &sp, fpl, 24u, insts.data(), insts.size(),
                mOff, 8u, mCnt, 8u, lights.data(), lights.size(),
                rgba.data(), rgba.size(), &fst)) {
            std::cerr << "ERROR: render_scene_rgba8 failed at frame " << f << "\n";
            tr_rhi_destroy(h);
            return 2;
        }
        if (f >= 0) {
            TrRhiPassTimings pt{};
            if (tr_rhi_query_pass_timings(h, &pt) && pt.valid && pt.total_gpu_us > 0) {
                gpuUsSum += pt.total_gpu_us;
                gpuValid++;
            }
            char fname[64];
            std::snprintf(fname, sizeof(fname), "f%03d.ppm", f);
            write_ppm(std::filesystem::path(outDir) / fname, W, H, rgba.data());
        }
    }
    TrRhiPhase23Stats p23st{};
    tr_rhi_phase23_stats(h, &p23st);
    double avgGpuMs = gpuValid ? ((double)gpuUsSum / gpuValid / 1000.0) : 0.0;
    std::cout << "[showcase] Captured " << frames << " frames (" << W << "x" << H
              << ") avgHwGpuMs=" << avgGpuMs << " (" << (avgGpuMs > 0.01 ? 1000.0 / avgGpuMs : 0.0)
              << " FPS) gpuFloraInstances=" << p23st.gpu_flora_instances << "\n";
    tr_rhi_destroy(h);
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    uint32_t validation = 0;
    std::string benchJson;
    std::string captureDir;
    uint32_t capW = 960u, capH = 540u, capFrames = 60u;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--bench-json" && i + 1 < argc) benchJson = argv[++i];
        else if (a == "--validation") validation = 1;
        else if (a == "--capture-showcase" && i + 1 < argc) captureDir = argv[++i];
        else if (a == "--width" && i + 1 < argc) capW = (uint32_t)std::atoi(argv[++i]);
        else if (a == "--height" && i + 1 < argc) capH = (uint32_t)std::atoi(argv[++i]);
        else if (a == "--frames" && i + 1 < argc) capFrames = (uint32_t)std::atoi(argv[++i]);
    }
    if (!benchJson.empty()) {
        try {
            int rc = run_benchmarks(benchJson, validation);
            if (rc != 0) return rc;
        } catch (const std::exception &e) {
            std::cerr << "ERROR: benchmark aborted: " << e.what() << '\n';
            return 1;
        }
    }
    if (!captureDir.empty()) {
        int rc = run_showcase_capture(captureDir, capW, capH, capFrames);
        if (rc != 0) return rc;
    }
    if (benchJson.empty() && captureDir.empty()) {
        std::cout << "Usage: threert_rhi_bench --bench-json <out.json> | --capture-showcase <dir> [--width 960 --height 540 --frames 60]\n";
    }
    return 0;
}
