// three.rt (3RT) / threert_rhi — Astrophysical 3D Volumetric Galaxy & Deep-3D Starfield (SM 6.6)
// Dual-compiled via DXC (-WX -O3) to DXIL (D3D12) and Vulkan 1.3 SPIR-V.
//
// Four GPU entry points:
//   1. cs_galaxy_volume : Bakes 512x512x64 RGBA16F 3D volumetric atlas (molecular dust,
//                         unresolved stellar continuum, H-II rose-pink knots, OB sapphire glow)
//                         once per campaign spiralFrame in ~6-10 ms.
//   2. cs_galaxy_stars  : Generates 114,688 sparse, crisp deep-3D multi-population stars
//                         (OB spiral associations, 3D thick disc, triaxial barred bulge,
//                         continuous deep-3D foreground/background parallax volume, companion
//                         dwarf galaxies, and clean celestial sphere).
//   3. vs_galaxy_vol / fs_galaxy_vol : 56-step blue-noise jittered front-to-back raymarch
//                         through the 512x512x64 3D dust/emission volume + analytic triaxial
//                         barred core + 8 sculpted procedural 3D nebulae + wavelength-dependent
//                         Beer-Lambert dust.
//   4. vs_galaxy_stars / fs_galaxy_stars : 114K razor-sharp HDR instanced 3D stars with 4-tap
//                         sightline dust extinction/reddening, energy-conserving pinpoint PSF,
//                         reactive mask protection for TAAU/DLSS, and camera-velocity streaks.
#include "common.hlsli"

static const uint  GAL_VOL_XY       = 512u;
static const uint  GAL_VOL_Z        = 64u;
static const uint  GAL_STAR_COUNT   = 425984u;
static const float GAL_XY_EXT       = 1.75;
static const float GAL_Z_EXT        = 0.28;
static const float GAL_TAU          = 6.28318530718;

struct GalaxyStar {
    float4 pos_size; // xyz = galaxy-normalized q (or deep-sphere pos), w = base radius (<0 => deep sphere)
    float4 col_meta; // rgb = linear HDR blackbody radiance, w = floor(pop) + frac(seed)
};

struct GalaxyBakeParams {
    float4 form;      // x = arms, y = pitch, z = phase, w = bar
    float4 arm_tint;  // rgb = sapphire/azure spiral-arm tint, w = seed
    uint4  dims;      // x = vol_x (512), y = vol_y (512), z = vol_z (64), w = star_count (114688)
};

// ============================================================================
// Deterministic Hash, 3D Value Noise, Ridged fBM & Cellular H-II Helpers
// ============================================================================
uint gal_pcg(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float gal_rand(inout uint state) {
    state = gal_pcg(state);
    return float(state & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

float gal_gauss(inout uint state) {
    float u1 = max(gal_rand(state), 1e-6);
    float u2 = gal_rand(state);
    return sqrt(-2.0 * log(u1)) * cos(GAL_TAU * u2);
}

float gal_h31(float3 p) {
    p = frac(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return frac((p.x + p.y) * p.z);
}

float3 gal_h33(float3 p) {
    p = frac(p * float3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return frac((p.xxy + p.yxx) * p.zyx);
}

float gal_noise3(float3 p) {
    float3 i = floor(p);
    float3 f = frac(p);
    float3 u = f * f * (3.0 - 2.0 * f);
    float n000 = gal_h31(i);
    float n100 = gal_h31(i + float3(1.0, 0.0, 0.0));
    float n010 = gal_h31(i + float3(0.0, 1.0, 0.0));
    float n110 = gal_h31(i + float3(1.0, 1.0, 0.0));
    float n001 = gal_h31(i + float3(0.0, 0.0, 1.0));
    float n101 = gal_h31(i + float3(1.0, 0.0, 1.0));
    float n011 = gal_h31(i + float3(0.0, 1.0, 1.0));
    float n111 = gal_h31(i + float3(1.0, 1.0, 1.0));
    float nx00 = lerp(n000, n100, u.x);
    float nx10 = lerp(n010, n110, u.x);
    float nx01 = lerp(n001, n101, u.x);
    float nx11 = lerp(n011, n111, u.x);
    return lerp(lerp(nx00, nx10, u.y), lerp(nx01, nx11, u.y), u.z);
}

float gal_fbm3(float3 p_in) {
    float v = 0.0;
    float a = 0.52;
    float3 p = p_in;
    [unroll]
    for (uint i = 0u; i < 4u; ++i) {
        v += a * gal_noise3(p);
        p = float3(
            p.x * 1.62 - p.y * 1.18 + 3.7,
            p.x * 1.18 + p.y * 1.62 - 2.3,
            p.z * 1.85 + 1.9
        );
        a *= 0.49;
    }
    return v;
}

float gal_ridged3(float3 p_in) {
    float v = 0.0;
    float a = 0.54;
    float w = 1.0;
    float3 p = p_in;
    [unroll]
    for (uint i = 0u; i < 4u; ++i) {
        float n = 1.0 - abs(gal_noise3(p) * 2.0 - 1.0);
        n = n * n * w;
        w = saturate(n * 1.75);
        v += n * a;
        p = float3(
            p.x * 1.76 - p.y * 1.06 + 5.1,
            p.x * 1.06 + p.y * 1.76 + 2.9,
            p.z * 1.92 - 3.4
        );
        a *= 0.48;
    }
    return v;
}

// Cellular Worley distance for compact, jewel-like H-II emission nurseries
float gal_worley3(float3 p) {
    float3 ip = floor(p);
    float3 fp = frac(p);
    float md = 4.0;
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                float3 o = float3(float(dx), float(dy), float(dz));
                float3 h = gal_h33(ip + o);
                float3 d = o + h * 0.82 + 0.09 - fp;
                md = min(md, dot(d, d));
            }
        }
    }
    return sqrt(md);
}

// Shared spiral arm density & warp model (used by volume bake, star generation, and contours)
struct SpiralEval {
    float r;
    float ang;
    float z_warp;
    float arm_primary;
    float arm_spur;
    float arm_total;
    float dust_ridge;
    float dust_spur;
    float bar_ring;
};

SpiralEval eval_spiral_structure(float3 q, float4 form, float3 warp_n) {
    SpiralEval s;
    s.r = length(q.xy);
    s.ang = atan2(q.y, q.x + 1e-6);
    float rot_sign = (form.y >= 0.0) ? 1.0 : -1.0;
    float wind_pitch = rot_sign * max(abs(form.y), 2.95);
    float arm_cnt = max(form.x, 3.0);

    // Subtle 3D outer galactic disc warp (matches real Milky Way / astrophysical spirals)
    s.z_warp = 0.015 * sin(2.0 * s.ang + 0.85) * smoothstep(0.35, 1.35, s.r);

    // Log-spiral phase with multi-scale organic turbulence distortion
    float log_r = log(s.r + 0.072);
    float phi = s.ang - wind_pitch * log_r - form.z
              - (warp_n.x - 0.5) * 1.42
              - (warp_n.y - 0.5) * 0.56;

    // Two dominant grand-design arms + crisp companion filaments (sharp, high-contrast spiral skeleton)
    float cos_main = cos(arm_cnt * phi);
    float cos_2arm = cos(2.0 * phi + 0.25);
    float arm_mod  = 0.58 + 0.42 * (0.5 + 0.5 * cos_2arm);
    float p_arm    = exp(-3.40 * (1.0 - cos_main)) * arm_mod;
    float c_arm    = 0.52 * exp(-4.80 * (1.0 - cos((arm_cnt + 1.0) * phi + 1.18 + 0.58 * s.r)))
                   * smoothstep(0.14, 0.52, s.r);

    // Feathery branching inter-arm spurs at steeper winding pitch
    float spur_phi = s.ang - wind_pitch * 1.46 * log_r - form.z * 1.35 + (warp_n.z - 0.5) * 2.05;
    float spur_a   = 0.48 * exp(-6.2 * (1.0 - cos((arm_cnt * 2.0) * spur_phi + 0.9))) * smoothstep(0.16, 0.54, s.r);
    float spur_b   = 0.40 * exp(-7.8 * (1.0 - cos((arm_cnt * 3.0) * phi - 1.55 * s.r + (warp_n.y - 0.5) * 2.3)))
                   * smoothstep(0.24, 0.72, s.r);

    // Inner star-forming pseudo-ring encircling the ends of the galactic bar
    float ring_d = (s.r - 0.24) / 0.072;
    s.bar_ring = exp(-ring_d * ring_d) * (0.62 + 0.38 * cos(2.0 * (s.ang - form.z - 0.35)));

    float inner_cut = smoothstep(0.06, 0.20, s.r);
    s.arm_primary = (p_arm + c_arm) * inner_cut;
    s.arm_spur    = (spur_a + spur_b) * inner_cut;
    s.arm_total   = saturate(s.arm_primary + s.arm_spur * 0.75 + s.bar_ring * 0.45);

    // Shock-compressed dark molecular dust lane tightly hugging the INNER (concave) side of each arm,
    // PLUS intricate concentric sepia-espresso dust spirals winding directly into the golden bulge!
    float dust_shift = rot_sign * 0.44;
    float inner_spiral_dust = exp(-3.4 * (1.0 - cos(arm_cnt * phi + dust_shift * 0.65 + 4.2 * s.r)))
                            * smoothstep(0.035, 0.095, s.r) * (1.0 - smoothstep(0.32, 0.56, s.r));
    s.dust_ridge = (exp(-4.2 * (1.0 - cos(arm_cnt * phi + dust_shift + (warp_n.y - 0.5) * 1.15)))
                 * (0.64 + 0.36 * (0.5 + 0.5 * cos_2arm))
                 * smoothstep(0.055, 0.18, s.r))
                 + inner_spiral_dust * 1.25;
    // Ragged branching dark dust spurs & feathery cross-arm absorption fingers
    s.dust_spur  = exp(-4.8 * (1.0 - cos((arm_cnt * 2.0) * spur_phi + 1.32 + (warp_n.x - 0.5) * 1.35)))
                 * smoothstep(0.09, 0.38, s.r)
                 + 0.72 * exp(-6.2 * (1.0 - cos((arm_cnt * 3.0) * spur_phi - 0.85 + (warp_n.z - 0.5) * 1.55)))
                 * smoothstep(0.16, 0.52, s.r);
    return s;
}

// ============================================================================
// Pass G1 (One-time Compute Bake): 320x320x48 3D Volumetric Galaxy Atlas
//   R = Dark molecular dust optical density (fibrous lanes + spurs + Bok knots)
//   G = Unresolved stellar continuum (rich glowing spiral disc + inner ring + thick disc)
//   B = H-II ionized hydrogen rose/magenta star-forming knots & Orion-like complexes
//   A = OB sapphire/celestial-azure reflection nebula & feathery outer streams
// ============================================================================
cbuffer GalaxyBakeCB : register(b0) {
    GalaxyBakeParams bake;
};

RWTexture3D<float4> galaxy_vol_out : register(u0);

[numthreads(8, 8, 4)]
void cs_galaxy_volume(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= bake.dims.x || dtid.y >= bake.dims.y || dtid.z >= bake.dims.z) return;

    float3 uvw = (float3(dtid) + 0.5) / float3(float(bake.dims.x), float(bake.dims.y), float(bake.dims.z));
    float3 q = float3(
        (uvw.x * 2.0 - 1.0) * GAL_XY_EXT,
        (uvw.y * 2.0 - 1.0) * GAL_XY_EXT,
        (uvw.z * 2.0 - 1.0) * GAL_Z_EXT
    );

    float seed_off = frac(bake.arm_tint.w * 0.1731) * 19.7;
    float3 p_base = float3(q.xy * 2.35, q.z * 7.2) + float3(seed_off, -seed_off * 0.63, 1.37);

    // Two-stage domain warp for realistic swirling interstellar gas & curling dust filaments
    float n_w0 = gal_fbm3(p_base * 0.85);
    float n_w1 = gal_fbm3(p_base * 1.95 + float3(n_w0 * 1.65, -n_w0 * 1.35, n_w0 * 0.85));
    float n_w2 = gal_fbm3(p_base * 3.85 + float3(-n_w1 * 1.25, n_w1 * 1.45, -n_w0 * 0.65));

    SpiralEval sp = eval_spiral_structure(q, bake.form, float3(n_w0, n_w1, n_w2));
    float r = sp.r;
    float dz = q.z - sp.z_warp;

    // Clean radial & vertical envelope vanishing strictly before texture boundary (zero clamp smears!)
    float edge_xy = 1.0 - smoothstep(1.38, GAL_XY_EXT - 0.04, r);
    float edge_z  = 1.0 - smoothstep(GAL_Z_EXT * 0.72, GAL_Z_EXT - 0.015, abs(q.z));
    float env = edge_xy * edge_z;
    if (env <= 1e-4) {
        galaxy_vol_out[dtid] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    // Outer galactic disc flare (thin in inner galaxy, gently thickening toward Outer Rim)
    float flare = 1.0 + 1.10 * smoothstep(0.45, 1.45, r);
    // Physically ordered scale heights:
    //   - Dust sheet is crisp, dense & centered in midplane so dark mahogany/black rifts bite sharply into arms & bulge!
    //   - Young OB spiral arms & stellar continuum are slightly taller, glowing cleanly around the dark dust lanes
    float z_dust  = exp(-(dz * dz) / (0.00095 * flare)); // Dense dark molecular dust midplane
    float z_young = exp(-(dz * dz) / (0.00220 * flare)); // Crisp thin spiral arm star-cloud sheet
    float z_thick = exp(-abs(dz) / (0.042 * flare));     // Subtle dark-space thick stellar halo
    float z_hii   = exp(-(dz * dz) / (0.00085 * flare)); // Compact pinpoint H-II emission knots

    // High-contrast fibrous ridged filaments + flocculent beaded grain (512x512x64 astrophotographic resolution!)
    float3 p_dust = float3(q.xy * 8.6 + float2(n_w0 - 0.5, n_w1 - 0.5) * 1.65, dz * 22.0) + float3(seed_off * 1.4, 4.2, -1.7);
    float r_fil  = gal_ridged3(p_dust);
    float r_fine = gal_ridged3(p_dust * 2.85 + float3(2.8, -5.3, 1.9));
    float r_micro = gal_ridged3(p_dust * 5.60 + float3(-6.4, 3.1, -2.2));
    float clumpy = gal_fbm3(p_dust * 2.25 + float3(-4.1, 2.7, 0.9));
    // Sharp, jagged lacy filament & Bok globule web
    float dust_fil = pow(smoothstep(0.18, 0.78, r_fil * 0.40 + r_fine * 0.42 + r_micro * 0.18), 1.32);
    float bok_knot = pow(smoothstep(0.38, 0.86, (r_fine * 0.60 + r_micro * 0.40) * (0.38 + 0.62 * n_w2)), 1.75);

    // R: Dark molecular dust optical density — deep velvety mahogany/espresso lanes, cross-spurs & bulge dust veins
    float radial_dust = exp(-0.52 * r) * (1.0 - smoothstep(1.02, 1.46, r));
    float bar_ang = bake.form.z + 0.35;
    float bco = cos(bar_ang), bsi = sin(bar_ang);
    float2 bq = float2(q.x * bco + q.y * bsi, -q.x * bsi + q.y * bco);
    float bar_dust = exp(-abs(bq.y - 0.028 * sign(bq.x)) * 36.0)
                   * smoothstep(0.032, 0.09, abs(bq.x)) * (1.0 - smoothstep(0.28, 0.44, abs(bq.x)));
    // Fine dark dust pockets also peppered inside the spiral arms themselves (photographic beaded look!)
    float arm_dust_web = sp.arm_total * pow(smoothstep(0.56, 0.90, r_fine), 2.1) * 0.85;
    float dust_lane_mask = saturate(1.75 * sp.dust_ridge + 1.25 * sp.dust_spur + 1.65 * bar_dust + arm_dust_web);
    float dust_raw = dust_lane_mask * (0.24 + 2.35 * dust_fil + 1.95 * bok_knot);
    float dust_rho = dust_raw * radial_dust * z_dust * env;

    // G: Unresolved stellar continuum — dark inter-arm voids + intricate flocculent beaded arm clouds!
    float radial_star = exp(-0.68 * r) * (1.0 - smoothstep(1.18, 1.62, r));
    float arm_clump = pow(smoothstep(0.20, 0.86, n_w1 * 0.34 + n_w2 * 0.34 + clumpy * 0.32), 1.25);
    float arm_beads = 0.28 + 1.25 * arm_clump + 0.72 * pow(smoothstep(0.44, 0.88, r_fine), 1.75);
    float thin_cont = (0.006 + 2.05 * sp.arm_primary + 1.22 * sp.arm_spur + 1.15 * sp.bar_ring)
                    * arm_beads * z_young;
    float thick_cont = (0.012 + 0.20 * sp.arm_total) * z_thick * exp(-1.05 * r);
    float star_cont = (thin_cont + thick_cont * 0.36) * radial_star * env;

    // B: H-II ionized hydrogen — SPARSE, CRISP, JEWEL-LIKE rose-magenta star nurseries (like Our Galaxy!)
    float3 p_hii = float3(q.xy * 17.5 + float2(n_w1 - 0.5, n_w0 - 0.5) * 1.10, dz * 24.0) + float3(-seed_off, 7.3, 2.1);
    float w_cell  = gal_worley3(p_hii);
    float w_cell2 = gal_worley3(p_hii * 1.60 + float3(6.1, -3.7, 2.4));
    // Compact jewel-bright star-forming cores (distinct ruby-rose pearls, zero cotton-candy carpets!)
    float knot_a = pow(saturate(1.0 - w_cell * 2.15), 3.6);
    float knot_b = pow(saturate(1.0 - w_cell2 * 2.35), 4.2) * 0.85;
    float sparse_gate = smoothstep(0.42, 0.76, n_w2 * 0.52 + clumpy * 0.48);
    float hii_arm_gate = smoothstep(0.20, 0.72, sp.arm_primary + sp.bar_ring * 0.60 + sp.arm_spur * 0.50);
    float hii_rad_gate = smoothstep(0.14, 0.28, r) * (1.0 - smoothstep(1.02, 1.40, r));
    float hii_rho = (knot_a + knot_b) * sparse_gate * hii_arm_gate * hii_rad_gate * z_hii * env * 5.2;

    // A: OB sapphire/celestial-azure reflection wisps along mid & outer spiral streams!
    float ob_wisp = pow(smoothstep(0.22, 0.86, n_w1 * 0.42 + r_fil * 0.26 + clumpy * 0.32), 1.30);
    float ob_rad = smoothstep(0.20, 0.48, r) * exp(-0.56 * max(r - 0.24, 0.0)) * (1.0 - smoothstep(1.22, 1.66, r));
    float ob_ref = (0.005 + 1.85 * sp.arm_primary + 1.38 * sp.arm_spur) * ob_wisp * ob_rad * z_young * env;

    galaxy_vol_out[dtid] = float4(dust_rho, star_cont, hii_rho, ob_ref);
}

// ============================================================================
// Pass G2 (One-time Compute Bake): 786,432 Multi-Population 3D GPU Stars
// ============================================================================
RWStructuredBuffer<GalaxyStar> galaxy_stars_out : register(u0);

float3 blackbody_star_color(float temp_u, float is_outer_hybrid, float3 arm_tint) {
    // Rich astrophysical blackbody spectral ramp (saturated enough to survive AgX without going flat grey!)
    float3 c;
    if (temp_u < 0.24) {
        c = lerp(float3(0.42, 0.72, 1.00), float3(0.68, 0.86, 1.00), temp_u / 0.24); // O/B intense sapphire-white
    } else if (temp_u < 0.50) {
        c = lerp(float3(0.68, 0.86, 1.00), float3(0.98, 0.96, 0.94), (temp_u - 0.24) / 0.26); // A/F crisp starlight
    } else if (temp_u < 0.78) {
        c = lerp(float3(0.98, 0.96, 0.94), float3(1.00, 0.78, 0.48), (temp_u - 0.50) / 0.28); // G/K honey-gold
    } else {
        c = lerp(float3(1.00, 0.78, 0.48), float3(1.00, 0.52, 0.26), (temp_u - 0.78) / 0.22); // K/M deep amber-orange
    }
    if (is_outer_hybrid > 0.01) {
        float3 hyb = normalize(max(arm_tint, float3(0.06, 0.22, 0.52)) + float3(0.14, 0.36, 0.62));
        c = lerp(c, hyb * 1.48, saturate(is_outer_hybrid * 0.46));
    }
    return c;
}

[numthreads(256, 1, 1)]
void cs_galaxy_stars(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    if (idx >= bake.dims.w) return;

    uint seed_base = uint(abs(bake.arm_tint.w) * 1000.0) * 1664525u + 0x7356B1AFu;
    uint rng = gal_pcg(idx ^ seed_base ^ (idx * 2654435761u));

    float arm_cnt = max(bake.form.x, 3.0);
    float rot_sign = (bake.form.y >= 0.0) ? 1.0 : -1.0;
    float wind_pitch = rot_sign * max(abs(bake.form.y), 2.95);
    float phase = bake.form.z;
    float bar_ang = phase + 0.35;
    float bco = cos(bar_ang), bsi = sin(bar_ang);

    float3 q = float3(0.0, 0.0, 0.0);
    float base_size = 0.00035;
    float3 rgb = float3(1.0, 1.0, 1.0);
    float pop_id = 0.0;

    if (idx < 131072u) {
        // Pop 0 (131,072 stars): ~900 compact OB spiral associations, rose H-II nurseries,
        // PLUS embedded newborn star clusters inside featured 3D nebulae!
        pop_id = 0.0;
        if (idx >= 114688u) {
            // 16,384 embedded newborn jewel stars inside featured nebula regions!
            uint n_idx = idx - 114688u;
            uint neb_id = n_idx % 5u;
            float3 nc;
            float n_rx, n_ry, n_rz;
            float3 n_tint;
            if (neb_id == 0u) {
                // Nebula 5: supernova cluster (radiant ice-cyan & white-gold)
                nc = float3(0.940, 0.690, 0.010);
                n_rx = 0.085; n_ry = 0.075; n_rz = 0.028;
                n_tint = float3(0.66, 0.94, 1.00);
            } else if (neb_id == 1u) {
                // Nebula 2: iridescent pearl-lavender cluster
                nc = float3(0.476, 0.321, 0.012);
                n_rx = 0.078; n_ry = 0.072; n_rz = 0.026;
                n_tint = float3(0.94, 0.78, 1.00);
            } else if (neb_id == 2u) {
                // Nebula 6: golden-teal star-forming pillars
                nc = float3(0.522, -0.715, 0.008);
                n_rx = 0.095; n_ry = 0.082; n_rz = 0.026;
                n_tint = (gal_rand(rng) < 0.52) ? float3(1.00, 0.84, 0.56) : float3(0.54, 0.96, 0.92);
            } else if (neb_id == 3u) {
                // Nebula 1: electric cobalt & amber storm stars
                nc = float3(1.155, 0.275, 0.010);
                n_rx = 0.115; n_ry = 0.105; n_rz = 0.030;
                n_tint = (gal_rand(rng) < 0.50) ? float3(0.52, 0.86, 1.00) : float3(1.00, 0.76, 0.44);
            } else {
                // Nebula 0: accretion rim sparks (kept outside the black-hole throats!)
                float ang_m = gal_rand(rng) * GAL_TAU;
                float r_m = 0.042 + 0.075 * sqrt(gal_rand(rng));
                nc = float3(1.108 + cos(ang_m) * r_m, 0.238 + sin(ang_m) * r_m, 0.004);
                n_rx = 0.014; n_ry = 0.014; n_rz = 0.018;
                n_tint = float3(1.00, 0.68, 0.34);
            }
            q = nc + float3(gal_gauss(rng) * n_rx, gal_gauss(rng) * n_ry, gal_gauss(rng) * n_rz);
            float mag = pow(gal_rand(rng), 3.1);
            float rare = pow(gal_rand(rng), 12.0);
            base_size = 0.00022 + 0.00058 * mag + 0.00125 * rare;
            float energy = 0.075 + 0.92 * mag + 4.20 * rare;
            rgb = n_tint * energy;
        } else {
            uint cl_id = idx % 900u;
            uint cl_rng = gal_pcg(cl_id * 9781u + seed_base + 1337u);
            float cl_r = 0.13 + 1.42 * pow(gal_rand(cl_rng), 0.84);
            uint tier = cl_id % 3u;
            float denom = (tier == 0u) ? arm_cnt : ((tier == 1u) ? (arm_cnt + 1.0) : (arm_cnt * 2.0));
            float off = (tier == 0u) ? 0.05 : ((tier == 1u) ? (0.38 + 0.18 * cl_r) : (0.70 - 0.22 * cl_r));
            float arm_i = float(cl_id % uint(denom));
            float cl_ang = (arm_i * GAL_TAU) / denom + wind_pitch * log(cl_r + 0.072) + phase + off + gal_gauss(cl_rng) * 0.092;
            float cl_spread = 0.011 + 0.030 * gal_rand(cl_rng);
            float cl_z_off  = gal_gauss(cl_rng) * (0.018 + 0.015 * cl_r);
            float is_hii_cl = (cl_r > 0.17 && cl_r < 1.18 && gal_rand(cl_rng) < 0.18) ? 1.0 : 0.0;

            float2 cxy = float2(cos(cl_ang), sin(cl_ang)) * cl_r;
            float2 dxy = float2(gal_gauss(rng), gal_gauss(rng)) * cl_spread;
            q.xy = cxy + dxy;
            float r = length(q.xy);
            float ang = atan2(q.y, q.x + 1e-6);
            float zw = 0.015 * sin(2.0 * ang + 0.85) * smoothstep(0.35, 1.35, r);
            q.z = zw + cl_z_off + gal_gauss(rng) * (0.017 + 0.015 * r);

            float mag  = pow(gal_rand(rng), 3.2);
            float rare = pow(gal_rand(rng), 13.0);
            base_size = 0.00020 + 0.00054 * mag + 0.00120 * rare;

            float temp = gal_rand(rng) * 0.48;
            float outer_hyb = smoothstep(0.30, 1.08, r);
            float3 col = blackbody_star_color(temp, outer_hyb, bake.arm_tint.rgb);
            if (is_hii_cl > 0.5 && gal_rand(rng) < 0.42) {
                col = lerp(col, float3(1.55, 0.24, 0.58), 0.78);
            }
            float energy = (0.090 + 1.14 * mag + 5.40 * rare) * (1.0 + 0.34 * outer_hyb);
            rgb = col * energy;
        }
    } else if (idx < 278528u) {
        // Pop 1 (147,456 stars): Razor-sharp spiral-arm & spur star-sand constructing the galaxy out of stars!
        pop_id = 1.0;
        float u_mode = gal_rand(rng);
        float r = 0.08 + 1.58 * pow(gal_rand(rng), 0.76);
        float ang;
        float z_sigma;
        if (u_mode < 0.78) {
            uint sub = ((idx & 3u) == 0u) ? uint(arm_cnt * 2.0) : (((idx & 3u) == 1u) ? uint(arm_cnt + 1.0) : uint(arm_cnt));
            float a_idx = float(idx % max(sub, 1u));
            float scatter = (0.068 + 0.095 / (r + 0.16)) * ((u_mode > 0.52) ? 1.80 : 1.0);
            ang = (a_idx * GAL_TAU) / float(max(sub, 1u)) + wind_pitch * log(r + 0.072) + phase + gal_gauss(rng) * scatter;
            z_sigma = 0.022 + 0.020 * smoothstep(0.35, 1.4, r);
        } else {
            ang = gal_rand(rng) * GAL_TAU;
            z_sigma = 0.055 + 0.045 * smoothstep(0.35, 1.4, r);
        }
        q.xy = float2(cos(ang), sin(ang)) * r;
        float zw = 0.015 * sin(2.0 * ang + 0.85) * smoothstep(0.35, 1.35, r);
        q.z = zw + gal_gauss(rng) * z_sigma;

        float mag  = pow(gal_rand(rng), 3.4);
        float rare = pow(gal_rand(rng), 14.0);
        base_size = 0.00018 + 0.00050 * mag + 0.00112 * rare;

        float outer = smoothstep(0.22, 1.05, r);
        float temp = lerp(0.46 + 0.50 * gal_rand(rng), gal_rand(rng) * 0.90, outer);
        float3 col = blackbody_star_color(temp, outer * 0.78, bake.arm_tint.rgb);
        float energy = (0.074 + 0.95 * mag + 4.75 * rare) * exp(-0.16 * r);
        rgb = col * energy;
    } else if (idx < 368640u) {
        // Pop 2 (90,112 stars): Dense Warm Golden-Amber Triaxial 3D Barred Nuclear Bulge & Bar
        pop_id = 2.0;
        uint b_i = idx - 278528u;
        bool is_nuc = (b_i < 16384u);
        bool is_bar = (!is_nuc && b_i < 53248u);
        float bx, by, bz;
        if (is_nuc) {
            bx = 0.046 * gal_gauss(rng);
            by = 0.040 * gal_gauss(rng);
            bz = 0.036 * gal_gauss(rng);
        } else if (is_bar) {
            bx = 0.205 * gal_gauss(rng);
            by = 0.066 * gal_gauss(rng);
            bz = 0.056 * gal_gauss(rng);
        } else {
            bx = 0.155 * gal_gauss(rng);
            by = 0.125 * gal_gauss(rng);
            bz = 0.105 * gal_gauss(rng);
        }
        q = float3(bx * bco - by * bsi, bx * bsi + by * bco, bz);
        float r3 = length(q);
        float mag  = pow(gal_rand(rng), 3.6);
        float rare = pow(gal_rand(rng), 14.5);
        base_size = 0.00017 + 0.00044 * mag + 0.00094 * rare;

        float temp = 0.56 + 0.42 * gal_rand(rng);
        float3 col = blackbody_star_color(temp, 0.0, bake.arm_tint.rgb);
        col = lerp(col, float3(1.0, 0.88, 0.64), exp(-r3 * 8.5) * 0.55);
        float energy = (0.038 + 0.48 * mag + 2.15 * rare) * (0.64 + 0.88 * exp(-r3 * 6.5));
        rgb = col * energy;
    } else if (idx < 409600u) {
        // Pop 3 (40,960 stars): True Continuous Deep-3D Volumetric Space Starfield (z in [-2.4, +2.4])!
        pop_id = 3.0;
        float r_xy = 4.20 * sqrt(gal_rand(rng));
        float ang = gal_rand(rng) * GAL_TAU;
        float z_u = gal_rand(rng) * 2.0 - 1.0;
        float z_val = sign(z_u) * (0.04 + 2.36 * pow(abs(z_u), 1.28));
        q = float3(cos(ang) * r_xy, sin(ang) * r_xy, z_val);

        float mag  = pow(gal_rand(rng), 3.5);
        float rare = pow(gal_rand(rng), 14.0);
        base_size = 0.00020 + 0.00050 * mag + 0.00110 * rare;
        float3 col = blackbody_star_color(gal_rand(rng), 0.16, bake.arm_tint.rgb);
        float energy = 0.032 + 0.44 * mag + 2.65 * rare;
        rgb = col * energy;
    } else {
        // Pop 4 (16,384 stars): Companion Dwarf Galaxies + Sparse Deep Celestial Sphere
        pop_id = 4.0;
        uint d_i = idx - 409600u;
        if (d_i < 6144u) {
            uint sat = d_i % 3u;
            // Companion dwarf positions: outer SE pair + faint distant NW spiral
            float3 sc_pos = (sat == 0u) ? float3(2.65, -1.65, -0.95)
                          : ((sat == 1u) ? float3(1.95, -2.55, -1.25)
                          : float3(-3.35, 2.65, -1.75));
            float s_rad = (sat == 0u) ? 0.34 : ((sat == 1u) ? 0.26 : 0.22);
            float s_tilt = (sat == 0u) ? 0.56 : ((sat == 1u) ? 0.44 : 0.32);
            float sr = pow(gal_rand(rng), 1.25) * s_rad;
            float sa = (sat < 2u)
                ? (float(d_i & 1u) * 3.14159265 + 2.65 * log(sr / s_rad + 0.14) + gal_gauss(rng) * 0.28)
                : (gal_rand(rng) * GAL_TAU);
            float sx = sr * cos(sa);
            float sy = sr * sin(sa) * s_tilt;
            float sz = gal_gauss(rng) * s_rad * 0.10;
            q = sc_pos + float3(sx, sy, sz);
            float mag = pow(gal_rand(rng), 3.3);
            base_size = 0.00036 + 0.00066 * mag;
            float3 st = (sat == 1u) ? float3(0.58, 0.84, 1.0) : float3(1.0, 0.84, 0.64);
            rgb = st * (0.056 + 0.58 * mag) * (0.55 + 0.85 * exp(-sr / max(s_rad * 0.4, 0.02)));
        } else {
            // Clean, sparse deep celestial background sphere (10,240 crisp jewel stars, velvety dark void!)
            float u = gal_rand(rng) * 2.0 - 1.0;
            float phi_s = gal_rand(rng) * GAL_TAU;
            float s_xy = sqrt(max(0.0, 1.0 - u * u));
            float3 dir_s = float3(s_xy * cos(phi_s), s_xy * sin(phi_s), u);
            q = dir_s * 12.0;
            float mag  = pow(gal_rand(rng), 3.6);
            float rare = pow(gal_rand(rng), 15.0);
            base_size = -(0.00028 + 0.00060 * mag + 0.00105 * rare);
            float3 col = blackbody_star_color(gal_rand(rng), 0.14, bake.arm_tint.rgb);
            rgb = col * (0.032 + 0.46 * mag + 2.40 * rare);
        }
    }

    float seed_frac = gal_rand(rng) * 0.999;
    GalaxyStar out_s;
    out_s.pos_size = float4(q, base_size);
    out_s.col_meta = float4(rgb, pop_id + seed_frac);
    galaxy_stars_out[idx] = out_s;
}

// ============================================================================
// Shared Runtime Helpers for Graphics Passes (Volumetric Raymarch + 768K Stars)
// ============================================================================
cbuffer SceneCB : register(b0) {
    SceneParams scene;
};

Texture3D<float4>            galaxy_vol   : register(t0);
StructuredBuffer<GalaxyStar> galaxy_stars : register(t1);
SamplerState                 gal_lin_samp : register(s0);

struct GalFrame {
    float3 center_yup;
    float  radius;
    float4 form;         // arms, pitch, phase, bar
    float  yaw;
    float  aspect;
    float  disk_light;
    float  distant_light;
    float  pull_ratio;
    float  contour_alpha;
    float  approach;
    float  cinematic;
    float3 arm_tint;
    float  drift_wave;
    uint   backdrop_style;   // 0=classic, 1=velvet, 2=astrogation, 3=spotlight
    float2 theater_center_q; // playable campaign corridor centroid in galaxy q-space
    float2 theater_radii_q;  // x=major half-axis, y=minor half-axis in q-space
    float2 theater_axis_q;   // unit vector along playable corridor major axis
};

GalFrame unpack_galaxy_frame() {
    GalFrame f;
    bool has_packed = (scene.atmo_rayleigh.w > 10.0);
    f.center_yup    = has_packed ? scene.atmo_rayleigh.xyz : float3(0.0, -22.0, 0.0);
    f.radius        = has_packed ? max(scene.atmo_rayleigh.w, 60.0) : 425.0;
    f.form          = has_packed ? scene.atmo_mie_clouds : float4(4.0, -3.15, 0.58, 0.92);
    f.yaw           = has_packed ? scene.atmo_ground_tint.x : 0.0;
    f.aspect        = has_packed ? max(scene.atmo_ground_tint.y, 0.25) : 1.0;
    f.disk_light    = has_packed ? saturate(scene.atmo_ground_tint.z) : 1.0;
    f.distant_light = has_packed ? saturate(scene.atmo_ground_tint.w) : 1.0;
    f.pull_ratio    = has_packed ? max(scene.csm_splits.x, 0.05) : 1.0;
    f.contour_alpha = has_packed ? saturate(scene.csm_splits.y) : 0.72;
    f.approach      = has_packed ? saturate(scene.csm_splits.z) : 0.0;
    f.cinematic     = has_packed ? scene.fog_color_density.w : 1.0;
    f.arm_tint      = (has_packed && dot(scene.fog_color_density.xyz, float3(1.0, 1.0, 1.0)) > 0.05)
                    ? scene.fog_color_density.xyz
                    : float3(0.14, 0.64, 1.18);
    f.drift_wave    = sin(scene.time_sec * 0.00523599) * 32.0;
    bool has_style = has_packed && (scene.light_vp1.c1.w > 0.5);
    f.backdrop_style   = has_style ? (uint)clamp(floor(scene.light_vp1.c0.x + 0.5), 0.0, 3.0) : 0u;
    f.theater_center_q = has_style ? scene.light_vp1.c0.yz : float2(0.0, 0.0);
    f.theater_radii_q  = has_style ? float2(max(scene.light_vp1.c0.w, 0.0), max(scene.light_vp1.c1.z, 0.0)) : float2(0.0, 0.0);
    float2 raw_ax      = has_style ? scene.light_vp1.c1.xy : float2(1.0, 0.0);
    float ax_len       = length(raw_ax);
    f.theater_axis_q   = (ax_len > 1e-4) ? (raw_ax / ax_len) : float2(1.0, 0.0);
    return f;
}

float eval_theater_calm(float2 q_xy, GalFrame f) {
    if (f.theater_radii_q.x <= 0.02 || f.theater_radii_q.y <= 0.02) return 0.0;
    float2 d = q_xy - f.theater_center_q;
    float along = dot(d, f.theater_axis_q);
    float perp  = dot(d, float2(-f.theater_axis_q.y, f.theater_axis_q.x));
    float2 e = float2(along / max(f.theater_radii_q.x, 0.14), perp / max(f.theater_radii_q.y, 0.12));
    float r = length(e);
    return 1.0 - smoothstep(0.62, 1.38, r);
}

float3 world_yup_to_gal_q(float3 wp, GalFrame f) {
    float3 rel = (wp - f.center_yup) / f.radius;
    float gx = rel.x;
    float gy = -rel.z;
    float gz = rel.y;
    float cy = cos(f.yaw), sy = sin(f.yaw);
    return float3(
        gx * cy + gy * sy,
        (-gx * sy + gy * cy) / f.aspect,
        gz
    );
}

float3 dir_yup_to_gal_q(float3 d, GalFrame f) {
    float gx = d.x;
    float gy = -d.z;
    float gz = d.y;
    float cy = cos(f.yaw), sy = sin(f.yaw);
    return float3(
        gx * cy + gy * sy,
        (-gx * sy + gy * cy) / f.aspect,
        gz
    );
}

float3 gal_q_to_world_yup(float3 q, GalFrame f) {
    float qy_s = q.y * f.aspect;
    float cy = cos(f.yaw), sy = sin(f.yaw);
    float gx = q.x * cy - qy_s * sy;
    float gy = q.x * sy + qy_s * cy;
    return f.center_yup + float3(gx, q.z, -gy) * f.radius;
}

float3 gal_q_to_uvw(float3 q) {
    return float3(
        q.x / (2.0 * GAL_XY_EXT) + 0.5,
        q.y / (2.0 * GAL_XY_EXT) + 0.5,
        q.z / (2.0 * GAL_Z_EXT)  + 0.5
    );
}

bool gal_in_volume(float3 q) {
    return abs(q.x) < GAL_XY_EXT && abs(q.y) < GAL_XY_EXT && abs(q.z) < GAL_Z_EXT;
}

// ============================================================================
// Pass G3: Full-Screen 3D Volumetric Galaxy Raymarch + Whisper-Subtle Contours
// ============================================================================
struct GalVolOut {
    float4 pos : SV_Position;
    float2 ndc : TEXCOORD0;
};

GalVolOut vs_galaxy_vol(uint vid : SV_VertexID) {
    static const float2 kPos[3] = {
        float2(-1.0, -1.0),
        float2( 3.0, -1.0),
        float2(-1.0,  3.0)
    };
    GalVolOut o;
    o.pos = float4(kPos[vid], 0.99999, 1.0);
    o.ndc = kPos[vid];
    return o;
}

struct GalVolPsOut {
    float4 hdr      : SV_Target0;
    float2 mv       : SV_Target1;
    float  reactive : SV_Target2;
    float4 gbuf_nrm : SV_Target3;
};

float interleaved_gradient_noise(float2 px, uint frame_idx) {
    float2 p = px + float2(float(frame_idx & 63u) * 5.588238, float((frame_idx >> 6u) & 63u) * 3.719231);
    return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
}

    // Analytic compact 3D barred galactic bulge & warm golden-peach nuclear core
    // Strictly localized to Deep Core / Inner Core (r < 0.50) so Mid/Outer Rim & close-ups stay crystal-clear dark space!
float3 eval_barred_bulge(float3 q, float4 form, out float out_dens) {
    float r_xy = length(q.xy);
    float outer_cut = 1.0 - smoothstep(0.22, 0.48, r_xy);
    if (outer_cut <= 1e-4) {
        out_dens = 0.0;
        return float3(0.0, 0.0, 0.0);
    }

    float bar_ang = form.z + 0.35;
    float bco = cos(bar_ang), bsi = sin(bar_ang);
    float2 bq = float2(q.x * bco + q.y * bsi, -q.x * bsi + q.y * bco);
    float bar_stretch = clamp(form.w, 0.5, 1.5);

    float q_bulge = length(float3(bq.x * 1.15, bq.y * (1.50 + 0.18 * bar_stretch), q.z * 3.10));
    float q_bar   = length(float3(bq.x * 0.85, bq.y * 3.10, q.z * 3.80));
    float q_nuc   = length(float3(bq.x * 1.45, bq.y * 1.50, q.z * 2.80));

    float d_nuc   = exp(-q_nuc * 34.0) * 6.20 + exp(-q_nuc * 16.5) * 1.45;
    float d_bulge = exp(-q_bulge * 11.5) * 0.92 * outer_cut;
    float d_bar   = exp(-q_bar * 9.5) * 0.54 * bar_stretch * outer_cut;
    out_dens = d_nuc + d_bulge + d_bar;

    // Warm antique honey-amber barred bulge -> luminous peach-ivory galactic heart (matches Our Galaxy reference!)
    float3 outer_amber = float3(1.15, 0.62, 0.30);
    float3 warm_gold   = float3(1.75, 1.18, 0.72);
    float3 hot_peach   = float3(3.40, 2.58, 2.04);
    float3 c_bulge = lerp(outer_amber, warm_gold, exp(-q_bulge * 7.5));
    return c_bulge * (d_bulge + d_bar) + hot_peach * d_nuc;
}

// ============================================================================
// Infinite-Resolution Zoom-Adaptive Continuous 2-Octave Procedural 3D LOD
// Samples ONLY the 2 octaves straddling pix_q (~3-4x faster than 5-octave loop!)
// Frequencies 16 -> 38 -> 92 -> 220 -> 520 smoothly blend per pixel.
// ============================================================================
void eval_zoom_adaptive_detail(
    float3 qr,
    float  pix_q,
    out float out_dust_fil,
    out float out_star_sand,
    out float out_hii_spark)
{
    // Smooth velvety filamentary LOD (Pass G4 renders 426K crisp 3D optical stars; keep volumetric continuum silky & grain-free!)
    static const float kFreqs[5] = { 10.0, 22.0, 48.0, 96.0, 170.0 };
    static const float kZMul[5]  = { 12.0, 22.0, 40.0, 72.0, 110.0 };

    float lod_f = clamp(log2(max(0.048 / max(pix_q, 1e-5), 1.0)), 0.0, 3.99);
    uint  oct0  = min((uint)floor(lod_f), 3u);
    uint  oct1  = oct0 + 1u;
    float w1    = frac(lod_f);
    float w0    = 1.0 - w1;

    float f0 = kFreqs[oct0];
    float f1 = kFreqs[oct1];
    float3 p0 = float3(qr.xy * f0 + float2(float(oct0) * 4.31, -float(oct0) * 2.77), qr.z * kZMul[oct0] + float(oct0) * 1.93);
    float3 p1 = float3(qr.xy * f1 + float2(float(oct1) * 4.31, -float(oct1) * 2.77), qr.z * kZMul[oct1] + float(oct1) * 1.93);

    float n0 = gal_noise3(p0);
    float n1 = gal_noise3(p1);
    float r0 = 1.0 - abs(n0 * 2.0 - 1.0);
    float r1 = 1.0 - abs(n1 * 2.0 - 1.0);
    float fil_norm = (r0 * r0) * w0 + (r1 * r1) * w1;

    float g0 = smoothstep(0.32, 0.88, n0);
    float g1 = smoothstep(0.32, 0.88, n1);
    float cloud_norm = g0 * w0 + g1 * w1;

    float sp0 = pow(saturate((n0 - 0.62) * 2.63), 1.8);
    float sp1 = pow(saturate((n1 - 0.62) * 2.63), 1.8);
    float knot = sp0 * w0 + sp1 * w1;

    out_dust_fil  = 0.56 + 0.96 * pow(saturate(fil_norm), 1.15);
    out_star_sand = 0.80 + 0.44 * cloud_norm;
    out_hii_spark = 0.84 + 0.48 * knot;
}

// ============================================================================
// 8 Organic, Domain-Warped, Lacy Filamentary 3D Nebulae:
//   0. SINGULARITY CLUSTER ( 1.108,  0.238,  0.004) r=0.115 — Dark singularity + companion + fiery spiral plumes
//   1. CYCLONE NEBULA      ( 1.155,  0.275,  0.010) r=0.155 — Swept ochre/copper cyclone + dark carbon rifts + cyan ion veins
//   2. PEARL VEIL          ( 0.476,  0.321,  0.012) r=0.110 — Gossamer crescent-sheared pearl-lavender veil
//   3. CRIMSON CALDERA     ( 0.828,  0.866, -0.008) r=0.150 — Jagged broken obsidian/crimson ring caldera (SW breach)
//   4. DUST CANYON RIFT    ( 0.080, -1.160, -0.014) r=0.240 — Slender S-curved canyon split by jagged dark dust spine
//   5. SUPERNOVA REMNANT   ( 0.940,  0.690,  0.010) r=0.125 — Shattered Veil-style icy-cyan supernova shock ribbons
//   6. IONIZATION PILLARS  ( 0.522, -0.715,  0.008) r=0.135 — Golden-amber & aquamarine ionization pillars
//   7. AURORA CURTAINS     (-0.370,  0.500,  0.006) r=0.140 — Sweeping diagonal glacial-cerulean aurora curtains
// ============================================================================
float eval_neb_cloud(float3 p, out float out_fil) {
    float n0 = gal_noise3(p);
    float n1 = gal_noise3(p * 2.18 + float3(n0 * 1.45, -n0 * 1.25, n0 * 0.90));
    float r1 = 1.0 - abs(n1 * 2.0 - 1.0);
    out_fil = saturate(r1 * r1);
    return saturate(n0 * 0.52 + n1 * 0.48);
}

bool ray_hits_sphere_span(float3 q_cam, float3 q_ray, float t_near, float t_far, float3 c, float r) {
    float3 oc = c - q_cam;
    float t_proj = clamp(dot(oc, q_ray), t_near, t_far);
    float3 closest = q_cam + q_ray * t_proj;
    float3 diff = closest - c;
    return dot(diff, diff) < (r * r);
}

uint compute_ray_nebula_mask(float3 q_cam, float3 q_ray, float t_near, float t_far) {
    uint mask = 0u;
    if (ray_hits_sphere_span(q_cam, q_ray, t_near, t_far, float3( 1.108,  0.238,  0.004), 0.115)) mask |= 1u;
    if (ray_hits_sphere_span(q_cam, q_ray, t_near, t_far, float3( 1.155,  0.275,  0.010), 0.155)) mask |= 2u;
    if (ray_hits_sphere_span(q_cam, q_ray, t_near, t_far, float3( 0.476,  0.321,  0.012), 0.110)) mask |= 4u;
    if (ray_hits_sphere_span(q_cam, q_ray, t_near, t_far, float3( 0.828,  0.866, -0.008), 0.150)) mask |= 8u;
    if (ray_hits_sphere_span(q_cam, q_ray, t_near, t_far, float3( 0.080, -1.160, -0.014), 0.240)) mask |= 16u;
    if (ray_hits_sphere_span(q_cam, q_ray, t_near, t_far, float3( 0.940,  0.690,  0.010), 0.125)) mask |= 32u;
    if (ray_hits_sphere_span(q_cam, q_ray, t_near, t_far, float3( 0.522, -0.715,  0.008), 0.135)) mask |= 64u;
    if (ray_hits_sphere_span(q_cam, q_ray, t_near, t_far, float3(-0.370,  0.500,  0.006), 0.140)) mask |= 128u;
    return mask;
}

// Asynchronous internal nebula ion-lightning / plasma-storm discharge envelope (illuminates 3D cloud pockets from within)
float eval_nebula_discharge(float3 d, float time_s, float seed_off, float radius_scale) {
    float glow = 0.0;
    [unroll]
    for (uint i = 0u; i < 3u; ++i) {
        float fi = float(i);
        float a = seed_off * 2.17 + fi * 2.0943951;
        float r = radius_scale * (0.28 + 0.24 * frac(sin(seed_off * 17.3 + fi * 31.7) * 43758.5453));
        float3 pc = float3(cos(a) * r, sin(a) * r, (fi - 1.0) * 0.008);
        float dist2 = dot(d.xy - pc.xy, d.xy - pc.xy) + (d.z - pc.z) * (d.z - pc.z) * 14.0;
        float period = 3.8 + fi * 1.45 + frac(seed_off * 3.7) * 1.2;
        float cyc = frac(time_s / period + frac(seed_off * 0.61 + fi * 0.37));
        // Double-tap organic lightning burst (main strike + subtle after-flicker, quiet 85% of the cycle)
        float f1 = exp(-pow((cyc - 0.12) / 0.018, 2.0));
        float f2 = exp(-pow((cyc - 0.165) / 0.012, 2.0)) * 0.68;
        float flash = f1 + f2;
        float spread = exp(-dist2 / max(radius_scale * radius_scale * 0.095, 1e-5));
        glow += flash * spread;
    }
    return saturate(glow);
}

float3 eval_canonical_sw_nebulae(float3 qp, uint neb_mask, float time_s, inout float out_dust) {
    float3 neb = float3(0.0, 0.0, 0.0);
    float t_slow = time_s * 0.0055;

    // 0. SINGULARITY CLUSTER (1.108, 0.238, 0.004) — Relativistic gravitational-lensing photon ring + Doppler-beamed accretion + companion
    if ((neb_mask & 1u) != 0u) {
        float3 d = qp - float3(1.108, 0.238, 0.004);
        float d2 = dot(d.xy, d.xy) + d.z * d.z * 8.0;
        if (d2 < 0.0135) {
            float3 pn = float3(d.xy * 26.0, d.z * 48.0) + float3(1.7, -2.3, t_slow * 0.6);
            float wx = gal_noise3(pn) - 0.5;
            float wy = gal_noise3(pn + float3(4.3, 1.9, -2.7)) - 0.5;
            float2 dp = d.xy + float2(wx, wy) * 0.046;
            float r_w = length(dp);
            float z_env = exp(-d.z * d.z * 320.0);

            // Anisotropic swirl distortion tearing outer plumes into jagged spiral arms (zero oval!)
            float r0 = max(length(d.xy), 1e-5);
            float ang = atan2(d.y, d.x + 1e-6);
            float sw = ang + 6.2 * log(r0 + 0.026) + t_slow * 1.65;
            float3 ps = float3(cos(sw) * r0, sin(sw) * r0, d.z * 1.6) * 32.0 + float3(3.1, -1.8, 0.6);
            float fil = 0.0;
            float cloud = eval_neb_cloud(ps, fil);
            float tear = pow(smoothstep(0.26, 0.84, cloud), 1.65);
            float arm_shear = pow(0.5 + 0.5 * cos(sw * 2.0 + wx * 2.6), 1.45);
            float plume_env = (1.0 - smoothstep(0.042, 0.112, r_w)) * smoothstep(0.009, 0.026, r0) * z_env;

            // Main black hole + relativistic Doppler-beamed Einstein photon ring + tiny asymmetric companion
            float hr_main = length(d.xy);
            float hr_comp = length(d.xy - float2(0.032, -0.022));
            float bh_void = max(1.0 - smoothstep(0.0068, 0.0102, hr_main),
                                1.0 - smoothstep(0.0028, 0.0054, hr_comp));
            float doppler = 0.48 + 1.05 * pow(0.5 + 0.5 * cos(ang + 0.85 - time_s * 0.35), 1.65);
            float photon_ring = exp(-pow((hr_main - 0.0112) / 0.00145, 2.0)) * doppler;
            float lensing_halo = exp(-pow((hr_main - 0.0155) / 0.0046, 2.0)) * (0.55 + 0.65 * pow(0.5 + 0.5 * sin(ang * 2.0 - time_s * 0.42), 1.6));
            float accr_comp = exp(-pow((hr_comp - 0.0060) / 0.0021, 2.0)) * (0.72 + 0.28 * sin(time_s * 1.3 + ang * 2.0));
            float z_ring = exp(-d.z * d.z * 420.0);

            out_dust += plume_env * (0.78 + 2.25 * (1.0 - fil) * (0.35 + 0.65 * arm_shear)) + bh_void * 20.0;
            float3 c_plume = lerp(float3(0.90, 0.16, 0.03), float3(2.65, 0.96, 0.22), fil) * tear * arm_shear * (0.30 + 1.28 * fil);
            float3 c_photon = float3(5.40, 3.85, 2.15) * photon_ring * z_ring;
            float3 c_accr  = float3(3.60, 1.85, 0.62) * (lensing_halo * (0.65 + 0.55 * fil) + accr_comp) * z_ring;
            neb += (c_plume * plume_env + c_accr + c_photon) * (1.0 - bh_void * 0.99) * 1.20;
        }
    }

    // 1. CYCLONE NEBULA (1.155, 0.275, 0.010) — Swept ochre/copper cyclone + dark carbon rifts + living ion-lightning discharges
    if ((neb_mask & 2u) != 0u) {
        float3 d = qp - float3(1.155, 0.275, 0.010);
        float d2 = dot(d.xy, d.xy) + d.z * d.z * 6.0;
        if (d2 < 0.0242) {
            // Shear anisotropically along eastern spiral (1.45:1)
            float2 dr = float2(d.x * 0.62 + d.y * 0.78, -d.x * 0.78 + d.y * 0.62);
            dr.x *= 0.72;
            dr.y *= 1.05;
            float3 pn = float3(dr * 22.0, d.z * 42.0) + float3(-3.8, 5.1, t_slow * 0.4);
            float wx = gal_noise3(pn) - 0.5;
            float wy = gal_noise3(pn + float3(2.9, -4.7, 1.8)) - 0.5;
            float2 dp = dr + float2(wx, wy) * 0.068;
            float r_w = length(dp);
            float ang = atan2(dp.y, dp.x + 1e-6);
            float spiral_t = ang - r_w * 20.0 + wx * 2.2 + t_slow * 0.7;
            float s_arms = pow(0.5 + 0.5 * sin(spiral_t * 2.0), 1.75);
            float z_env = exp(-d.z * d.z * 260.0);
            float env = (1.0 - smoothstep(0.068, 0.148, r_w)) * smoothstep(0.012, 0.048, r_w) * z_env;

            float3 ps = float3(cos(spiral_t) * r_w, sin(spiral_t) * r_w, d.z * 1.8) * 28.0 + float3(5.2, -3.1, 1.4);
            float fil = 0.0;
            float cloud = eval_neb_cloud(ps, fil);
            float tear = pow(smoothstep(0.28, 0.86, cloud), 1.70);
            float bolt_fil = 0.0;
            eval_neb_cloud(ps * 2.1 + float3(2.4, 7.1, -3.2 + time_s * 0.04), bolt_fil);
            float lightning = pow(saturate((bolt_fil - 0.56) * 2.27), 3.8);
            // Periodic living internal ion-lightning discharges lighting cyclone clouds from within!
            float ion_burst = eval_nebula_discharge(d, time_s, 1.37, 0.125);

            // Dark carbon storm rifts carve open between cyclone arms
            float rift = env * pow(saturate(1.0 - fil * 0.78), 1.55) * (0.45 + 0.55 * (1.0 - s_arms)) * 2.40;
            out_dust += rift;
            float3 c_storm = lerp(float3(0.68, 0.28, 0.08), float3(1.98, 1.04, 0.32), fil) * tear * (0.28 + 1.15 * s_arms) * (0.30 + 1.05 * fil);
            float3 c_ion   = float3(0.62, 2.35, 3.85) * lightning * (0.45 + 0.75 * s_arms) * (2.65 + ion_burst * 4.20);
            float3 c_flash = float3(0.42, 1.65, 2.85) * ion_burst * (0.35 + 0.85 * tear) * (0.40 + 0.60 * fil) * 1.45;
            neb += (c_storm + c_ion + c_flash) * env * 1.08;
        }
    }

    // 2. PEARL VEIL (0.476, 0.321, 0.012) — Gossamer crescent-sheared pearl-lavender & pale rose veil
    if ((neb_mask & 4u) != 0u) {
        float3 d = qp - float3(0.476, 0.321, 0.012);
        float d2 = dot(d.xy, d.xy) + d.z * d.z * 7.0;
        if (d2 < 0.0125) {
            float2 dr = float2(d.x * 0.86 - d.y * 0.51, d.x * 0.51 + d.y * 0.86);
            dr.y += dr.x * dr.x * 3.8; // Subtle crescent bend around Hapes
            float3 pn = float3(dr * 28.0, d.z * 52.0) + float3(-2.7, 4.9, t_slow * 0.35);
            float wx = gal_noise3(pn) - 0.5;
            float wy = gal_noise3(pn + float3(3.7, -2.1, 4.2)) - 0.5;
            float2 dp = dr + float2(wx, wy) * 0.048;
            float r_w = length(float2(dp.x * 0.78, dp.y * 1.28));
            float z_env = exp(-d.z * d.z * 310.0);
            float env = (1.0 - smoothstep(0.036, 0.105, r_w)) * z_env;
            float fil = 0.0;
            float cloud = eval_neb_cloud(pn * 1.15, fil);
            float tear = pow(smoothstep(0.30, 0.84, cloud), 1.65);
            out_dust += env * (1.0 - fil) * tear * 0.52;
            float3 c_veil = lerp(float3(0.62, 0.52, 1.18), float3(1.52, 1.16, 1.58), fil);
            float3 c_edge = float3(0.92, 1.32, 1.85) * pow(fil, 3.0) * 0.65;
            neb += (c_veil * tear * (0.28 + 0.92 * fil) + c_edge * tear) * env * 0.58;
        }
    }

    // 3. CRIMSON CALDERA (0.828, 0.866, -0.008) — Jagged broken asymmetric obsidian/crimson caldera ring w/ SW breach
    if ((neb_mask & 8u) != 0u) {
        float3 d = qp - float3(0.828, 0.866, -0.008);
        float d2 = dot(d.xy, d.xy) + d.z * d.z * 6.0;
        if (d2 < 0.0226) {
            float3 ps = d * float3(20.0, 20.0, 44.0) + float3(8.1, -4.4, 2.2);
            float wx = gal_noise3(ps * 0.85) - 0.5;
            float wy = gal_noise3(ps * 0.85 + float3(-3.2, 5.4, 1.7)) - 0.5;
            float2 dp = float2(d.x * 0.88 + d.y * 0.48, (-d.x * 0.48 + d.y * 0.88) * 1.18) + float2(wx, wy) * 0.056;
            float r_w = length(dp);
            float warp_r = (wx + wy) * 0.048;
            float rw = r_w + warp_r;
            // Directional breach opening on the SW flank (-2.25 rad) so it reads as a shattered volcanic caldera wall!
            float ang = atan2(d.y, d.x + 1e-6);
            float gap_d = abs(atan2(sin(ang + 2.25), cos(ang + 2.25)));
            float breach = smoothstep(0.28, 0.95, gap_d);
            float z_env = exp(-d.z * d.z * 260.0);

            float fil = 0.0;
            float cloud = eval_neb_cloud(ps * 1.45, fil);
            float tear = pow(smoothstep(0.26, 0.84, cloud), 1.65);
            float hot_edge = pow(fil, 2.8);
            float caldera_wall = exp(-pow((rw - 0.098) / 0.017, 2.0)) * breach * (1.0 - smoothstep(0.125, 0.150, r_w));
            float outer_wisp   = exp(-pow((rw - 0.118) / 0.028, 2.0)) * breach * tear * 0.42;
            float inner_void   = (1.0 - smoothstep(0.038, 0.084, rw)) * (0.55 + 0.45 * (1.0 - fil));

            out_dust += (inner_void * 2.15 + caldera_wall * (0.85 + 2.65 * (1.0 - fil))) * z_env;
            float sith_burst = eval_nebula_discharge(d, time_s, 4.91, 0.115);
            float3 c_wall = lerp(float3(1.12, 0.05, 0.08), float3(3.15, 0.42, 0.14), hot_edge);
            float3 c_wisp = float3(0.55, 0.05, 0.09) * fil * outer_wisp;
            float3 c_sith = float3(3.20, 0.32, 0.95) * sith_burst * (caldera_wall * 1.35 + outer_wisp * 0.8) * (0.35 + 1.45 * hot_edge);
            neb += (c_wall * caldera_wall * (0.28 + 1.55 * hot_edge) * (0.35 + 0.65 * tear) + c_wisp + c_sith) * z_env * 1.20;
        }
    }

    // 4. DUST CANYON RIFT (0.080, -1.160, -0.014) — Slender S-curved filamentary canyon split by dark dust spine
    if ((neb_mask & 16u) != 0u) {
        float3 d = qp - float3(0.080, -1.160, -0.014);
        if (abs(d.x) < 0.25 && abs(d.y) < 0.14 && abs(d.z) < 0.10) {
            float3 ps = d * float3(18.0, 26.0, 44.0) + float3(-5.3, 2.8, 3.7);
            float wn = gal_noise3(ps * 0.78) - 0.5;
            float spine_y = 0.038 * sin(d.x * 11.5 + 0.5) - d.x * 0.11 + wn * 0.044;
            float dy = d.y - spine_y;
            float along = pow(saturate(1.0 - smoothstep(0.065, 0.225, abs(d.x) + abs(wn) * 0.05)), 1.35);
            float z_env = exp(-d.z * d.z * 260.0);
            float fil = 0.0;
            float cloud = eval_neb_cloud(ps * 1.35, fil);
            float tear = pow(smoothstep(0.28, 0.85, cloud), 1.65);

            // Narrow canyon half-width (~0.042), tapering into delicate wispy tendrils at both ends
            float chasm  = exp(-pow(dy / 0.011, 2.0));
            float wall_n = exp(-pow((dy - 0.022) / 0.014, 2.0));
            float wall_s = exp(-pow((dy + 0.024) / 0.016, 2.0));
            out_dust += along * z_env * (chasm * 3.65 + (wall_n + wall_s) * (1.0 - fil) * 1.15);
            float3 c_north = lerp(float3(1.15, 0.10, 0.88), float3(2.85, 0.45, 1.80), fil);
            float3 c_south = lerp(float3(0.16, 0.34, 1.48), float3(1.02, 0.52, 2.30), fil);
            neb += (c_north * wall_n + c_south * wall_s) * tear * (0.28 + 1.38 * fil * fil) * along * z_env * (1.0 - chasm * 0.88) * 1.18;
        }
    }

    // 5. SUPERNOVA REMNANT (0.940, 0.690, 0.010) — Fractured Veil-style icy-cyan supernova shock ribbons around hollow cavity
    if ((neb_mask & 32u) != 0u) {
        float3 d = qp - float3(0.940, 0.690, 0.010);
        float d2 = dot(d.xy, d.xy) + d.z * d.z * 7.0;
        if (d2 < 0.0160) {
            float3 ps = d * float3(28.0, 28.0, 50.0) + float3(3.4, -7.2, 0.9);
            float wx = gal_noise3(ps * 0.72) - 0.5;
            float wy = gal_noise3(ps * 0.72 + float3(4.1, 2.3, -3.5)) - 0.5;
            float2 dp = d.xy + float2(wx, wy) * 0.036;
            float r = length(dp);
            float ang = atan2(dp.y, dp.x + 1e-6);
            float z_env = exp(-d.z * d.z * 290.0);
            float fil = 0.0;
            float cloud = eval_neb_cloud(ps * 1.25, fil);
            // Shattered ribbon breaks (distinct Veil arcs around a clear dark interior, zero cotton puff!)
            float arc_break = smoothstep(0.18, 0.78, sin(ang * 3.0 + wx * 3.2) * 0.5 + 0.5);
            float arc1 = exp(-pow((r - 0.056) / 0.0085, 2.0)) * arc_break;
            float arc2 = exp(-pow((r - 0.092) / 0.0105, 2.0)) * smoothstep(0.26, 0.80, cos(ang * 2.0 - wy * 3.6) * 0.5 + 0.5) * 0.85;
            float rib = pow(saturate(fil), 2.15) * pow(smoothstep(0.26, 0.84, cloud), 1.40);
            float env = 1.0 - smoothstep(0.095, 0.125, r);
            out_dust += env * (arc1 + arc2) * (1.0 - fil) * 0.55 * z_env;
            float cron_pulse = 1.0 + 0.38 * eval_nebula_discharge(d, time_s, 7.63, 0.100);
            float3 c_shell = lerp(float3(0.14, 1.22, 2.15), float3(2.45, 2.80, 3.15), pow(fil, 2.4));
            neb += c_shell * (arc1 + arc2) * rib * env * z_env * (2.20 * cron_pulse);
        }
    }

    // 6. IONIZATION PILLARS (0.522, -0.715, 0.008) — Golden-amber & aquamarine pillars w/ dark northern dust bays
    if ((neb_mask & 64u) != 0u) {
        float3 d = qp - float3(0.522, -0.715, 0.008);
        float d2 = dot(d.xy, d.xy) + d.z * d.z * 6.0;
        if (d2 < 0.0185) {
            float2 dr = float2(d.x * 0.80 - d.y * 0.60, d.x * 0.60 + d.y * 0.80);
            float3 ps = float3(dr.x * 26.0, dr.y * 15.0, d.z * 44.0) + float3(-1.9, 6.2, -2.5);
            float wx = gal_noise3(ps * 0.72) - 0.5;
            float wy = gal_noise3(ps * 0.72 + float3(3.1, -4.4, 2.2)) - 0.5;
            float2 dp = dr + float2(wx, wy) * 0.056;
            float r_w = length(float2(dp.x * 0.88, dp.y * 1.18));
            float z_env = exp(-d.z * d.z * 260.0);
            float env = (1.0 - smoothstep(0.052, 0.130, r_w)) * z_env;
            float fil = 0.0;
            float cloud = eval_neb_cloud(ps, fil);
            float tear = pow(smoothstep(0.26, 0.84, cloud), 1.65);

            // Swept finger-like ionization trunks + dark silhouette dust bay carving into northern flank
            float trunks = smoothstep(0.28, 0.72, sin(dp.x * 68.0 + fil * 3.1 + wy * 2.4) * 0.5 + 0.5);
            float bay = smoothstep(-0.025, 0.035, dp.y - abs(dp.x) * 0.45 + wx * 0.035);
            float rim_front = pow(saturate(fil * (0.35 + 0.65 * trunks)), 2.25);
            out_dust += env * ((1.0 - trunks) * 1.35 + bay * (1.0 - fil * 0.55) * 1.85);
            float3 c_teal = float3(0.14, 1.36, 1.24);
            float3 c_gold = float3(2.40, 1.46, 0.38);
            float3 c_kal = lerp(c_teal, c_gold, smoothstep(-0.032, 0.048, dp.y + (fil - 0.5) * 0.048));
            neb += c_kal * tear * (0.24 * fil + 1.55 * rim_front) * (1.0 - bay * 0.52) * env * 1.08;
        }
    }

    // 7. AURORA CURTAINS (-0.370, 0.500, 0.006) — Diagonal glacial-cerulean & sea-emerald aurora curtains (aniso 1.55:1)
    if ((neb_mask & 128u) != 0u) {
        float3 d = qp - float3(-0.370, 0.500, 0.006);
        float d2 = dot(d.xy, d.xy) + d.z * d.z * 6.0;
        if (d2 < 0.0200) {
            float2 dr = float2(d.x * 0.76 + d.y * 0.65, -d.x * 0.65 + d.y * 0.76);
            dr.x *= 0.68;
            dr.y *= 1.12;
            float3 ps = float3(dr.x * 16.0, dr.y * 34.0, d.z * 46.0) + float3(6.8, -1.5, 4.1 + t_slow * 0.3);
            float wx = gal_noise3(ps * 0.68) - 0.5;
            float wy = gal_noise3(ps * 0.68 + float3(-2.6, 4.8, 1.3)) - 0.5;
            float2 dp = dr + float2(wx, wy) * 0.062;
            float r_w = length(dp);
            float z_env = exp(-d.z * d.z * 260.0);
            float env = (1.0 - smoothstep(0.056, 0.135, r_w)) * z_env;
            float fil = 0.0;
            float cloud = eval_neb_cloud(ps, fil);
            float tear = pow(smoothstep(0.30, 0.86, cloud), 1.70);
            float curtain = pow(saturate(fil * (0.45 + 0.55 * abs(sin(dp.y * 54.0 + wx * 3.0)))), 1.95);
            out_dust += env * (1.0 - fil) * (0.45 + 0.55 * tear) * 1.45;
            float3 c_ute = lerp(float3(0.08, 0.56, 1.24), float3(0.38, 1.72, 1.56), curtain);
            neb += c_ute * tear * (0.20 * fil + 1.32 * curtain) * env * 0.96;
        }
    }

    return neb;
}

GalVolPsOut fs_galaxy_vol(GalVolOut inp) {
    float4 near_h = mul_col(scene.inv_view_proj, float4(inp.ndc, 0.0, 1.0));
    float4 far_h  = mul_col(scene.inv_view_proj, float4(inp.ndc, 1.0, 1.0));
    float3 dir    = normalize(far_h.xyz / far_h.w - near_h.xyz / near_h.w);

    float4 sky_curr = mul_col(scene.unjittered_vp,      float4(scene.cam_pos.xyz      + dir * 1000.0, 1.0));
    float4 sky_prev = mul_col(scene.prev_unjittered_vp, float4(scene.prev_cam_pos.xyz + dir * 1000.0, 1.0));
    float2 sky_mv   = compute_uv_motion(sky_curr, sky_prev);

    GalFrame f = unpack_galaxy_frame();

    // Style-aware deep-space vacuum substrate (0=classic, 1=velvet, 2=astrogation, 3=spotlight)
    float3 vac_base = float3(0.00018, 0.00038, 0.00105);
    float3 vac_band = float3(0.0032, 0.0058, 0.0125);
    if (f.backdrop_style == 1u) {
        vac_base = float3(0.00010, 0.00024, 0.00074);
        vac_band = float3(0.0016, 0.0034, 0.0086);
    } else if (f.backdrop_style == 2u) {
        vac_base = float3(0.0020, 0.0038, 0.0068);
        vac_band = float3(0.0036, 0.0060, 0.0090);
    } else if (f.backdrop_style == 3u) {
        vac_base = float3(0.00020, 0.00044, 0.00122);
        vac_band = float3(0.0024, 0.0046, 0.0102);
    }
    float3 bg_vac = vac_base;
    float gal_band = exp(-abs(dir.y * 0.88 + dir.x * 0.34 - dir.z * 0.32) * 4.8);
    float2 sky_uv = float2(atan2(dir.z, dir.x) * 1.4, dir.y * 3.8);
    float bg_n = fbm2_cloud(sky_uv * 1.5 + float2(2.3, -1.1));
    bg_vac += vac_band * gal_band * bg_n * f.distant_light;

    // Original mode (cinematic <= 0.5 or disk_light <= 0.002): clean deep-space backdrop behind mod plate
    if (f.cinematic < 0.5 || f.disk_light <= 0.002) {
        GalVolPsOut o0;
        o0.hdr = float4(bg_vac, 1.0);
        o0.mv = sky_mv;
        o0.reactive = 0.0;
        o0.gbuf_nrm = float4(0.0, 0.0, 1.0, 0.0);
        return o0;
    }

    // Transform camera ray into normalized galaxy coordinates q
    float3 q_cam = world_yup_to_gal_q(scene.cam_pos.xyz, f);
    float3 q_ray_raw = dir_yup_to_gal_q(dir, f);
    float q_ray_len = max(length(q_ray_raw), 1e-6);
    float3 q_ray = q_ray_raw / q_ray_len;

    // Focus ray-AABB onto the active luminous galactic disc + barred bulge slab (|q.z| <= 0.20)
    // for ~2x finer vertical sample density across thin spiral arms and dark dust lanes!
    float3 inv_r = 1.0 / (sign(q_ray + float3(1e-7, 1e-7, 1e-7)) * max(abs(q_ray), float3(1e-6, 1e-6, 1e-6)));
    float3 box_ext = float3(GAL_XY_EXT, GAL_XY_EXT, 0.20);
    float3 t0 = (-box_ext - q_cam) * inv_r;
    float3 t1 = ( box_ext - q_cam) * inv_r;
    float3 tmin_v = min(t0, t1);
    float3 tmax_v = max(t0, t1);
    float t_near = max(0.0, max(tmin_v.x, max(tmin_v.y, tmin_v.z)));
    float t_far  = min(tmax_v.x, min(tmax_v.y, tmax_v.z));

    float3 accum = float3(0.0, 0.0, 0.0);
    float3 trans = float3(1.0, 1.0, 1.0);

    if (t_far > t_near) {
        // 64 smooth front-to-back volumetric steps (deterministic midpoint when native/no-TAA so ZERO grain!)
        // + dedicated 14-step thin slab pass for the 8 sculpted 3D nebulae!
        const uint kSteps = 64u;
        float span = min(t_far - t_near, 4.2);
        float ds = span / float(kSteps);
        float ds_emit = ds * 1.98;
        float ds_dust = ds * 35.0;
        bool has_temporal = (scene.temporal_meta.x != 0u);
        float jitter = has_temporal
            ? interleaved_gradient_noise(inp.pos.xy, scene.temporal_meta.z)
            : (0.5 + (interleaved_gradient_noise(inp.pos.xy, 0u) - 0.5) * 0.35);

        // Smooth astrophysical resolution scale: as camera dives INSIDE the spiral arms (pullRatio 0.95 -> 0.16),
        // unresolved diffuse cloud brightness gently yields without abrupt dimming/brightening while scrolling!
        float close_vol_yield = lerp(0.42, 1.0, smoothstep(0.16, 0.95, f.pull_ratio));
        float zoom_mid = 1.0 - smoothstep(0.76, 1.48, f.pull_ratio);

        // Backdrop style optical grading parameters (0=classic, 1=velvet, 2=astrogation, 3=spotlight)
        float st_bulge_mul = 1.0;
        float st_cont_mul  = 1.0;
        float st_hii_mul   = 1.0;
        float st_ob_mul    = 1.0;
        float st_neb_mul   = 1.0;
        float st_dust_mul  = 1.0;
        float st_micro_mul = 1.0;
        if (f.backdrop_style == 1u) {
            st_bulge_mul = 0.44;
            st_cont_mul  = 0.56 * lerp(1.0, 0.78, zoom_mid);
            st_hii_mul   = 0.54;
            st_ob_mul    = 0.72;
            st_neb_mul   = 0.72;
            st_dust_mul  = 1.38;
            st_micro_mul = 0.50;
        } else if (f.backdrop_style == 2u) {
            st_bulge_mul = 0.34;
            st_cont_mul  = 0.50 * lerp(1.0, 0.82, zoom_mid);
            st_hii_mul   = 0.32;
            st_ob_mul    = 0.58;
            st_neb_mul   = 0.48;
            st_dust_mul  = 0.82;
            st_micro_mul = 0.45;
        } else if (f.backdrop_style == 3u) {
            st_bulge_mul = 0.58;
            st_cont_mul  = lerp(0.88, 0.56, zoom_mid);
            st_hii_mul   = lerp(0.92, 0.64, zoom_mid);
            st_ob_mul    = lerp(0.94, 0.68, zoom_mid);
            st_neb_mul   = lerp(0.94, 0.70, zoom_mid);
            st_dust_mul  = 1.20;
            st_micro_mul = 0.75;
        }

        // Elevated Astrophysical Palette (richer amber core -> cerulean mid disc -> sapphire outer rim + jewel H-II!)
        float3 col_inner_warm = float3(1.38, 0.88, 0.44);
        float3 col_arm_blue   = float3(0.46, 0.78, 1.38);
        float3 col_outer_sw   = lerp(float3(0.14, 0.60, 1.40), normalize(f.arm_tint + float3(0.04, 0.20, 0.48)) * 1.42, 0.55);
        float3 col_hii_rose   = float3(2.95, 0.22, 0.66);
        float3 col_hii_core   = float3(3.65, 0.86, 1.18);
        float3 col_ob_refl    = float3(0.20, 0.68, 1.48);
        // Wavelength-dependent Beer-Lambert extinction: crisp dark mahogany/obsidian dust lanes carving cleanly across arms!
        float3 beta_ext       = float3(0.95, 2.02, 3.45) * st_dust_mul;
        float3 dust_backglow  = float3(0.042, 0.012, 0.003);

        float rot_base = f.drift_wave * 0.011;
        // Per-ray bounding sphere bitmask so 85%+ of pixels skip ALL 8 nebula evaluators!
        uint neb_mask = compute_ray_nebula_mask(q_cam, q_ray, t_near, t_far);
        bool split_mid = (neb_mask != 0u) && (abs(q_cam.z) > 0.005);

        float3 accum_front = float3(0.0, 0.0, 0.0);
        float3 trans_front = float3(1.0, 1.0, 1.0);
        float3 accum_back  = float3(0.0, 0.0, 0.0);
        float3 trans_back  = float3(1.0, 1.0, 1.0);

        for (uint s = 0u; s < kSteps; ++s) {
            float t = t_near + (float(s) + jitter) * ds;
            float3 qp = q_cam + q_ray * t;
            float r_xy = length(qp.xy);
            if (r_xy > 1.68) continue;

            // Apply matching slow differential rotation before sampling baked 3D volume
            float d_ang = rot_base / (0.58 + r_xy);
            float cd = cos(d_ang), sd = sin(d_ang);
            float3 qr = float3(qp.x * cd - qp.y * sd, qp.x * sd + qp.y * cd, qp.z);

            float3 uvw = gal_q_to_uvw(qr);
            float4 vol = galaxy_vol.SampleLevel(gal_lin_samp, uvw, 0.0);

            float dust_rho  = vol.r;
            float star_cont = vol.g;
            float hii_rho   = vol.b;
            float ob_ref    = vol.a;

            // Smooth Z- and density-blended 2-octave velvety filament micro-detail (zero speckled grain!)
            float pix_q = max(t * 0.00145, 0.00016);
            float vol_sum = dust_rho + star_cont + ob_ref + hii_rho;
            float3 cur_tr = split_mid ? ((qp.z * q_cam.z > 0.0) ? trans_front : trans_back) : trans_front;
            float micro_w = (1.0 - smoothstep(0.048, 0.095, abs(qr.z))) * smoothstep(0.012, 0.042, vol_sum) * (1.0 - smoothstep(0.0042, 0.0068, pix_q)) * st_micro_mul;
            if (micro_w > 0.01 && max(cur_tr.r, max(cur_tr.g, cur_tr.b)) > 0.025) {
                float micro_dust = 1.0;
                float micro_star = 1.0;
                float micro_hii  = 1.0;
                eval_zoom_adaptive_detail(qr, pix_q, micro_dust, micro_star, micro_hii);
                dust_rho  *= lerp(1.0, micro_dust, micro_w);
                star_cont *= lerp(1.0, micro_star, micro_w);
                ob_ref    *= lerp(1.0, micro_star, micro_w);
                hii_rho   *= lerp(1.0, micro_hii,  micro_w);
            }

            // Analytic compact 3D barred bulge & warm golden-peach nuclear core (skip outside inner bulge radius)
            float bulge_dens = 0.0;
            float3 bulge_emit = (r_xy < 0.62) ? eval_barred_bulge(qr, f.form, bulge_dens) : float3(0.0, 0.0, 0.0);

            // Astrophysical radial color gradient for luminous beaded spiral arms
            float c_mid = smoothstep(0.16, 0.46, r_xy);
            float c_out = smoothstep(0.44, 1.04, r_xy);
            float3 star_col = lerp(lerp(col_inner_warm, col_arm_blue, c_mid), col_outer_sw, c_out);

            // Crisp jewel-like rose-magenta H-II star-forming knots
            float3 hii_emit = lerp(col_hii_rose, col_hii_core, saturate(hii_rho * 0.25)) * hii_rho * 2.45 * lerp(0.48, 1.0, close_vol_yield) * st_hii_mul;

            // Luminous sapphire OB reflection wisps + whisper-dark warm ember rim in dense inner dust lanes
            float3 ob_emit   = col_ob_refl * ob_ref * 0.80 * close_vol_yield * st_ob_mul;
            float3 dust_emit = dust_backglow * dust_rho * (0.14 + 1.15 * exp(-r_xy * 2.8)) * close_vol_yield * st_cont_mul;

            float3 emit = bulge_emit * (0.82 * lerp(0.55, 1.0, close_vol_yield) * st_bulge_mul)
                        + star_col * star_cont * (0.90 * close_vol_yield * st_cont_mul)
                        + hii_emit
                        + ob_emit
                        + dust_emit;

            // Exact Beer-Lambert slab integration: deep velvety dark mahogany-black dust lanes carving across luminous arms & core!
            float3 sigma_d = dust_rho * beta_ext;
            float3 step_tr = exp(-sigma_d * ds_dust);
            float3 ext_fac = (float3(1.0, 1.0, 1.0) - step_tr) / max(sigma_d * ds_dust, float3(1e-4, 1e-4, 1e-4));
            float3 avg_tr  = lerp(float3(1.0, 1.0, 1.0), ext_fac, step(1e-4, dust_rho));
            if (!split_mid || qp.z * q_cam.z > 0.0) {
                accum_front += trans_front * emit * avg_tr * ds_emit;
                trans_front *= step_tr;
                if (!split_mid && max(trans_front.r, max(trans_front.g, trans_front.b)) < 0.004) break;
            } else {
                accum_back += trans_back * emit * avg_tr * ds_emit;
                trans_back *= step_tr;
                if (max(trans_back.r, max(trans_back.g, trans_back.b)) < 0.004) break;
            }
        }

        // Dedicated 14-step silky thin midplane slab pass for the 8 sculpted 3D nebulae (zero noise, physically sandwiched!)
        if (neb_mask != 0u) {
            float nt0 = t_near;
            float nt1 = t_far;
            if (abs(q_ray.z) > 1e-4) {
                float tz0 = (-0.068 - q_cam.z) / q_ray.z;
                float tz1 = ( 0.068 - q_cam.z) / q_ray.z;
                nt0 = max(t_near, min(tz0, tz1));
                nt1 = min(t_far,  max(tz0, tz1));
            }
            float neb_span = min(max(nt1 - nt0, 0.0), 0.72);
            float3 neb_acc   = float3(0.0, 0.0, 0.0);
            float3 neb_trans = float3(1.0, 1.0, 1.0);
            if (neb_span > 1e-4) {
                const uint kNebSteps = 14u;
                float nds = neb_span / float(kNebSteps);
                float nds_emit = nds * 2.15;
                float nds_dust = nds * 28.0;
                float neb_scale = 1.28 * lerp(0.62, 1.0, close_vol_yield) * st_neb_mul;
                for (uint ns = 0u; ns < kNebSteps; ++ns) {
                    float nt = nt0 + (float(ns) + jitter) * nds;
                    float3 nqp = q_cam + q_ray * nt;
                    float ndust = 0.0;
                    float3 nemit = eval_canonical_sw_nebulae(nqp, neb_mask, scene.time_sec, ndust) * neb_scale;
                    float3 nsig = (ndust * 1.10) * beta_ext;
                    float3 nstep_tr = exp(-nsig * nds_dust);
                    float3 next_fac = (float3(1.0, 1.0, 1.0) - nstep_tr) / max(nsig * nds_dust, float3(1e-4, 1e-4, 1e-4));
                    float3 navg_tr = lerp(float3(1.0, 1.0, 1.0), next_fac, step(1e-4, ndust));
                    neb_acc += neb_trans * nemit * navg_tr * nds_emit;
                    neb_trans *= nstep_tr;
                }
            }
            accum = accum_front + trans_front * (neb_acc + neb_trans * accum_back);
            trans = trans_front * neb_trans * trans_back;
        } else {
            accum = accum_front;
            trans = trans_front;
        }
    }

    // Style-specific final atmospheric grading & active-theater spotlight calm corridor
    if (f.backdrop_style == 1u) {
        float luma1 = dot(accum, float3(0.299, 0.587, 0.114));
        accum = lerp(float3(luma1, luma1, luma1), accum, 0.88) * float3(0.84, 0.90, 1.06);
    } else if (f.backdrop_style == 2u) {
        float luma2 = dot(accum, float3(0.299, 0.587, 0.114));
        accum = lerp(accum, float3(luma2 * 0.74, luma2 * 0.92, luma2 * 1.16), 0.84);
    } else if (f.backdrop_style == 3u) {
        float t_mid = (abs(q_ray.z) > 1e-4) ? clamp(-q_cam.z / q_ray.z, 0.0, 8.0) : 0.0;
        float2 q_mid_xy = q_cam.xy + q_ray.xy * t_mid;
        float th_calm = eval_theater_calm(q_mid_xy, f);
        float z_mid = 1.0 - smoothstep(0.76, 1.48, f.pull_ratio);
        accum *= lerp(1.0, lerp(0.76, 0.56, z_mid), th_calm);
        bg_vac *= lerp(1.0, 0.78, th_calm * z_mid);
    }

    // Deep cosmic backdrop attenuated through foreground dark dust lanes
    float3 col = accum * f.disk_light + bg_vac * trans;

    GalVolPsOut o;
    o.hdr = float4(safe_hdr3(col, 16.0), 1.0);
    o.mv = sky_mv;
    o.reactive = 0.0;
    o.gbuf_nrm = float4(0.0, 0.0, 1.0, 0.0);
    return o;
}

// ============================================================================
// Pass G4: 786,432 Razor-Sharp HDR 3D Stars with Sightline Dust Extinction & Streaks
// ============================================================================
struct GalStarOut {
    float4 clip_pos  : SV_Position;
    float2 local_uv  : TEXCOORD0;
    float3 radiance  : TEXCOORD1;
    float  streak_k  : TEXCOORD2;
};

GalStarOut vs_galaxy_stars(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    static const float2 kCorners[6] = {
        float2(-1.0, -1.0), float2( 1.0, -1.0), float2( 1.0,  1.0),
        float2(-1.0, -1.0), float2( 1.0,  1.0), float2(-1.0,  1.0)
    };

    GalStarOut o;
    o.clip_pos = float4(2.0, 2.0, 2.0, 1.0);
    o.local_uv = float2(0.0, 0.0);
    o.radiance = float3(0.0, 0.0, 0.0);
    o.streak_k = 1.0;

    GalFrame f = unpack_galaxy_frame();
    GalaxyStar st = galaxy_stars[iid];

    bool is_deep_sphere = (st.pos_size.w < 0.0);
    float pop_id = floor(st.col_meta.w);
    float seed   = frac(st.col_meta.w);

    float vis_light = is_deep_sphere ? f.distant_light : (f.cinematic >= 0.5 ? f.disk_light : 0.0);
    if (vis_light <= 0.002) return o;

    float3 q_star = st.pos_size.xyz;
    float3 wp;
    if (is_deep_sphere) {
        float3 dir_s = normalize(q_star);
        wp = scene.cam_pos.xyz + float3(dir_s.x, dir_s.z, -dir_s.y) * (f.radius * 36.0);
    } else {
        if (pop_id < 2.5) {
            float r_xy = length(q_star.xy);
            float d_ang = -f.drift_wave * 0.011 / (0.58 + r_xy);
            float cd = cos(d_ang), sd = sin(d_ang);
            q_star.xy = float2(q_star.x * cd - q_star.y * sd, q_star.x * sd + q_star.y * cd);
        }
        wp = gal_q_to_world_yup(q_star, f);
    }

    float4 clip = mul_col(scene.view_proj, float4(wp, 1.0));
    if (clip.w <= 0.05) return o;
    float2 ndc = clip.xy / clip.w;
    float  nz  = clip.z / clip.w;
    if (abs(ndc.x) > 1.12 || abs(ndc.y) > 1.12 || nz <= 0.0 || nz >= 1.0) return o;

    // 4-Tap 3D Sightline Dust Extinction & Reddening matched 1:1 with the volumetric dust optical depth!
    // Stars sitting inside or behind dark molecular dust lanes physically dim and shift ember-amber!
    float3 ext_rgb = float3(1.0, 1.0, 1.0);
    if (!is_deep_sphere && pop_id < 3.5 && gal_in_volume(q_star)) {
        float3 q_cam = world_yup_to_gal_q(scene.cam_pos.xyz, f);
        float3 to_cam = q_cam - q_star;
        float dist_q = length(to_cam);
        float march_len = min(dist_q, 0.36);
        if (march_len > 0.004) {
            float3 step_v = (to_cam / max(dist_q, 1e-5)) * (march_len * 0.25);
            float tau_sum = 0.0;
            [unroll]
            for (uint t_i = 0u; t_i < 4u; ++t_i) {
                float3 qs = q_star + step_v * (float(t_i) + 0.5);
                if (gal_in_volume(qs)) {
                    tau_sum += galaxy_vol.SampleLevel(gal_lin_samp, gal_q_to_uvw(qs), 0.0).r;
                }
            }
            float tau = tau_sum * (march_len * 0.25) * 26.0;
            ext_rgb = exp(-tau * float3(0.88, 1.88, 3.25));
        }
    }

    float2 vp_wh = max(scene.viewport_params.xy, float2(640.0, 360.0));
    float base_sz = abs(st.pos_size.w) * f.radius;
    float cam_dist = max(length(wp - scene.cam_pos.xyz), 2.0);
    float fov_scale = max(scene.view_proj.c1.y, 0.5);
    float world_px_size = (base_sz / cam_dist) * (vp_wh.y * 0.5 * fov_scale);

    float3 rad_col = st.col_meta.rgb * ext_rgb * vis_light;
    float lum = max(rad_col.r, max(rad_col.g, rad_col.b));
    if (lum <= 0.0008) return o;

    // Backdrop style star density thinning, color grading, and active-theater calm corridor!
    if (f.backdrop_style != 0u) {
        float z_mid = 1.0 - smoothstep(0.76, 1.48, f.pull_ratio);
        if (f.backdrop_style == 1u) {
            // Direction 1 (Dark-Velvet Cosmos): sparse jewel field (~26% faint/mid stars, ~72% bright anchors)
            float keep_p = (lum > 0.65) ? 0.72 : 0.26;
            if (seed > keep_p) return o;
            float luma1 = dot(rad_col, float3(0.299, 0.587, 0.114));
            rad_col = lerp(float3(luma1, luma1, luma1), rad_col, 0.88) * (0.56 * lerp(1.0, 0.78, z_mid));
        } else if (f.backdrop_style == 2u) {
            // Direction 3 (Astrogation Table): ultra-quiet cool slate astrometric stars (~17% faint, ~44% anchors)
            float keep_p = (lum > 0.80) ? 0.44 : 0.17;
            if (seed > keep_p) return o;
            float luma2 = dot(rad_col, float3(0.299, 0.587, 0.114));
            rad_col = lerp(rad_col, float3(luma2 * 0.76, luma2 * 0.90, luma2 * 1.10), 0.85) * (0.36 * lerp(1.0, 0.82, z_mid));
        } else if (f.backdrop_style == 3u) {
            // Direction 5 (Theater Spotlight): sparkling peripheral galaxy (~55%), calm active corridor (~16%)
            float th_calm = is_deep_sphere ? 0.35 : eval_theater_calm(q_star.xy, f);
            float core_calm = (!is_deep_sphere && pop_id < 2.5) ? (1.0 - smoothstep(0.08, 0.24, length(q_star.xy))) : 0.0;
            float keep_p = lerp((lum > 0.65) ? 0.84 : 0.54, (lum > 0.85) ? 0.44 : 0.16, th_calm);
            keep_p *= lerp(1.0, 0.64, core_calm);
            if (seed > keep_p) return o;
            rad_col *= 0.80 * lerp(1.0, 0.76, z_mid) * lerp(1.0, 0.50, th_calm) * lerp(1.0, 0.70, core_calm);
        }
        lum = max(rad_col.r, max(rad_col.g, rad_col.b));
        if (lum <= 0.0008) return o;
    }

    // Subtle natural scintillation
    float tw_amp = clamp(0.09 - lum * 0.015, 0.012, 0.085);
    float twinkle = 1.0 + tw_amp * sin(scene.time_sec * (0.55 + 1.35 * seed) + seed * GAL_TAU);
    rad_col *= twinkle;

    // Smooth near-camera & wide-overview calming so dive-ins glide cleanly AND far zoom-outs stay crisp (no additive star wash!)
    float near_fade = is_deep_sphere ? 1.0 : smoothstep(26.0, 95.0, cam_dist);
    float close_thin = (pop_id < 2.5 && lum < 0.04) ? lerp(0.68, 1.0, smoothstep(0.22, 0.85, f.pull_ratio)) : 1.0;
    float wide_calm  = is_deep_sphere ? 1.0 : lerp(1.0, 0.76, smoothstep(1.18, 2.25, f.pull_ratio));
    rad_col *= near_fade * close_thin * wide_calm;
    if (near_fade <= 0.005) return o;

    // Razor-sharp optical pinpoint footprints (0.55 .. 1.60 px for 98% of stars, up to 2.65 px only for rare bright jewels)
    float min_r = (pop_id >= 3.5) ? 0.68 : 0.58;
    float max_r = (lum > 1.25) ? 2.65 : ((lum > 0.25) ? 1.60 : 1.12);
    float r_px = clamp(sqrt(world_px_size * world_px_size + min_r * min_r), min_r, max_r);
    // Distance-conserving flux lifted so 426K sparkling stars truly construct the spiral arms & golden core!
    float area_gain = clamp((world_px_size + 0.42) / max(r_px * 1.10, 0.52), 0.34, 1.28);

    // Keep all 426K stars razor-sharp pinpoints during normal map pan & scroll zoom (no radial star-streak swim/flash!).
    // Apply subtle flux-conserving micro-streaks ONLY during cinematic planet dive-in approaches (`f.approach > 0.06`).
    float2 streak_dir = float2(1.0, 0.0);
    float  streak_len = 0.0;
    if (!is_deep_sphere && f.approach > 0.06) {
        float4 cu = mul_col(scene.unjittered_vp,      float4(wp, 1.0));
        float4 pu = mul_col(scene.prev_unjittered_vp, float4(wp, 1.0));
        if (cu.w > 0.05 && pu.w > 0.05) {
            float2 c_ndc = cu.xy / cu.w;
            float2 p_ndc = pu.xy / pu.w;
            float2 vel_px = (c_ndc - p_ndc) * 0.5 * vp_wh;
            float vel_len = length(vel_px);
            float depth_w = smoothstep(f.radius * 3.8, f.radius * 0.30, cam_dist);
            float streak_amt = smoothstep(6.0, 28.0, vel_len) * (0.35 + 0.65 * depth_w) * smoothstep(0.06, 0.25, f.approach);
            streak_len = min(vel_len * 0.28 * streak_amt, 4.5);
            if (streak_len > 0.35 && vel_len > 1e-3) {
                streak_dir = vel_px / vel_len;
            } else {
                streak_len = 0.0;
            }
        }
    }

    float half_len = r_px + streak_len * 0.5;
    float streak_k = half_len / max(r_px, 0.45);
    // True optical flux conservation: stretching capsule length by streak_k spreads the SAME photon flux over
    // streak_k x area, so radiance MUST fall as 1 / streak_k (with slight 1.08 exponent to prevent bloom surges)!
    float streak_atten = pow(max(streak_k, 1.0), -1.08);

    float2 perp = float2(-streak_dir.y, streak_dir.x);
    float2 corner = kCorners[vid];
    float quad_pad = (lum > 1.2) ? 2.4 : 1.55;
    float2 offset_px = streak_dir * (corner.x * (r_px * quad_pad + streak_len * 0.5))
                     + perp       * (corner.y * (r_px * quad_pad));
    float2 offset_ndc = (offset_px * 2.0) / vp_wh;

    o.clip_pos = float4(clip.xy + offset_ndc * clip.w, min(clip.z, clip.w * 0.999985), clip.w);
    o.local_uv = float2(corner.x * (quad_pad + streak_len * 0.5 / max(r_px, 0.45)), corner.y * quad_pad);
    o.radiance = safe_hdr3(rad_col * area_gain * streak_atten * 3.15, 18.0);
    o.streak_k = streak_k;
    return o;
}

struct GalStarPsOut {
    float4 hdr      : SV_Target0;
    float2 mv       : SV_Target1; // Write-masked off in PSO
    float  reactive : SV_Target2; // Max-blended reactive mask so TAAU/DLSS preserves crisp pinpoint stars
};

GalStarPsOut fs_galaxy_stars(GalStarOut inp) {
    float seg_half = max(inp.streak_k - 1.0, 0.0);
    float dx = max(abs(inp.local_uv.x) - seg_half, 0.0);
    float dy = inp.local_uv.y;
    float r2 = dx * dx + dy * dy;
    float r  = sqrt(r2);

    // Razor-sharp optical pinpoint core + delicate airy halo (zero blurry cotton balls!)
    float core = exp(-14.5 * r2);
    float halo = 0.048 * exp(-2.95 * r);

    // Subtle 4-point optical diffraction glint on rare jewel-bright stationary supergiants
    float lum = max(inp.radiance.r, max(inp.radiance.g, inp.radiance.b));
    float still = 1.0 - smoothstep(1.05, 1.65, inp.streak_k);
    float spikes = smoothstep(1.25, 3.00, lum) * still * 0.14 * (
        exp(-abs(dy) * 18.0) * exp(-abs(dx) * 1.65) +
        exp(-abs(dx) * 18.0) * exp(-abs(dy) * 1.65)
    );

    float psf = max(0.0, core + halo + spikes - 0.005);
    if (psf <= 1e-4) discard;

    float3 out_rgb = inp.radiance * psf;
    // Preserve rich spectral star tint (only lightly kiss pure white at ultra-hot core peaks!)
    float peak = max(out_rgb.r, max(out_rgb.g, out_rgb.b));
    out_rgb = lerp(out_rgb, float3(peak, peak, peak), saturate((peak - 1.45) * 0.22));

    GalStarPsOut o;
    o.hdr = float4(safe_hdr3(out_rgb, 18.0), 1.0);
    o.mv = float2(0.0, 0.0);
    o.reactive = saturate(peak * 0.85);
    return o;
}
