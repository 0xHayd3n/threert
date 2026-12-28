// Engine-native Photorealistic Deep-Space Sky, Procedural Multi-Octave Pinpoint Starfield,
// Authentic Galactic Molecular Dust Band, and Optical Stellar Corona for three-rattle.
// Pure shader library (GLSL & WGSL) + CPU Planckian blackbody helper; zero runtime state.

// Deterministic Planckian blackbody star RGB for stellar temperature parameter t in [0..1]
// (0 = cool M-class amber-orange ~3200K, 0.55 = solar G/F white ~6000K, 1 = hot O/B sapphire ~22000K).
export function blackbodyStarRgb(t) {
  const x = Math.max(0, Math.min(1, Number(t) || 0));
  if (x < 0.35) {
    const k = x / 0.35;
    return [1.0, 0.64 + 0.24 * k, 0.38 + 0.34 * k];
  }
  if (x < 0.68) {
    const k = (x - 0.35) / 0.33;
    return [1.0 - 0.03 * k, 0.88 + 0.10 * k, 0.72 + 0.28 * k];
  }
  const k = (x - 0.68) / 0.32;
  return [0.97 - 0.30 * k, 0.98 - 0.16 * k, 1.0];
}

// Reusable GLSL deep-space photographic sky helpers (compatible with GLSL ES 3.00 / Three.js
// and three-rattle's orbital shader compiler `threert-orbit-program.js`).
export function spaceSkyHelpersGLSL() {
  return /* glsl */ `
vec3 rtSkyHash33(vec3 pIn) {
  vec3 p = fract(pIn * vec3(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yxz + 33.33);
  return fract((p.xxy + p.yxx) * p.zyx);
}

float rtSkyNoise3(vec3 x) {
  vec3 i = floor(x);
  vec3 f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  float n000 = fract(sin(dot(i + vec3(0.0,0.0,0.0), vec3(127.1,311.7, 74.7))) * 43758.5453);
  float n100 = fract(sin(dot(i + vec3(1.0,0.0,0.0), vec3(127.1,311.7, 74.7))) * 43758.5453);
  float n010 = fract(sin(dot(i + vec3(0.0,1.0,0.0), vec3(127.1,311.7, 74.7))) * 43758.5453);
  float n110 = fract(sin(dot(i + vec3(1.0,1.0,0.0), vec3(127.1,311.7, 74.7))) * 43758.5453);
  float n001 = fract(sin(dot(i + vec3(0.0,0.0,1.0), vec3(127.1,311.7, 74.7))) * 43758.5453);
  float n101 = fract(sin(dot(i + vec3(1.0,0.0,1.0), vec3(127.1,311.7, 74.7))) * 43758.5453);
  float n011 = fract(sin(dot(i + vec3(0.0,1.0,1.0), vec3(127.1,311.7, 74.7))) * 43758.5453);
  float n111 = fract(sin(dot(i + vec3(1.0,1.0,1.0), vec3(127.1,311.7, 74.7))) * 43758.5453);
  return mix(
    mix(mix(n000, n100, f.x), mix(n010, n110, f.x), f.y),
    mix(mix(n001, n101, f.x), mix(n011, n111, f.x), f.y),
    f.z
  );
}

vec3 rtStarBlackbody(float t) {
  vec3 warm = mix(vec3(1.0, 0.64, 0.38), vec3(1.0, 0.90, 0.74), smoothstep(0.0, 0.38, t));
  vec3 mid  = mix(warm, vec3(0.98, 0.99, 1.0), smoothstep(0.35, 0.70, t));
  return mix(mid, vec3(0.68, 0.82, 1.0), smoothstep(0.68, 1.0, t));
}

// Seam-free 2D cubemap-face tangent star layer: mathematically eliminates 3D voxel-cube
// corner slicing so every star stays a perfectly circular 1-2px photographic pinpoint at any FOV.
vec3 rtDeepStarLayer(vec3 dir, float gridN, float density, float pxAng, float gain, float seedOff) {
  vec3 ad = abs(dir);
  vec2 cuv = vec2(0.0);
  float fid = 0.0;
  if (ad.x >= ad.y && ad.x >= ad.z) {
    cuv = vec2(dir.z, dir.y) / max(ad.x, 1e-5);
    fid = mix(2.0, 1.0, step(0.0, dir.x));
  } else if (ad.y >= ad.x && ad.y >= ad.z) {
    cuv = vec2(dir.x, dir.z) / max(ad.y, 1e-5);
    fid = mix(4.0, 3.0, step(0.0, dir.y));
  } else {
    cuv = vec2(dir.x, dir.y) / max(ad.z, 1e-5);
    fid = mix(6.0, 5.0, step(0.0, dir.z));
  }
  float jac = sqrt(1.0 + dot(cuv, cuv));
  vec2 p = cuv * gridN + vec2(seedOff * 1.37, seedOff * 0.71);
  vec2 cell = floor(p);
  vec2 f = fract(p) - vec2(0.5);
  vec3 rnd = rtSkyHash33(vec3(cell, fid + seedOff));
  if (rnd.x > density) { return vec3(0.0); }
  vec3 rnd2 = rtSkyHash33(vec3(cell + vec2(19.37, 47.11), fid + 13.7));
  vec2 j = (rnd2.xy - vec2(0.5)) * 0.28;
  vec2 dVec = f - j;
  float dist = length(dVec);
  float win = 1.0 - smoothstep(0.14, 0.34, dist);
  if (win <= 0.0001) { return vec3(0.0); }
  float mag = pow(clamp(rnd.y, 0.0, 1.0), 2.75);
  float rCell = clamp(pxAng * gridN * jac * (0.68 + 0.45 * mag), 0.012, 0.105);
  float r = dist / rCell;
  float core = exp(-r * r * 3.4);
  float halo = 0.15 * exp(-dist / max(rCell * 2.5, 0.015)) * (1.0 - smoothstep(0.06, 0.30, dist)) * mag;
  float sx = abs(dVec.x) / rCell;
  float sy = abs(dVec.y) / rCell;
  float spike = smoothstep(0.32, 0.78, mag) * (exp(-sy * 4.8) * exp(-sx * 0.85) + exp(-sx * 4.8) * exp(-sy * 0.85)) * 0.20 * (1.0 - smoothstep(0.08, 0.32, dist));
  float lum = gain * (0.14 + 2.35 * mag) * (core + halo + spike) * win;
  return rtStarBlackbody(rnd.z) * lum;
}

// Photographic deep-space backdrop: true pitch-black vacuum, crisp 3-tier spectral pinpoint stars,
// and sculpted Hubble-style galactic dust clouds with dark cosmic absorption lanes.
vec3 rtEvalPhotorealSpaceSky(vec3 dir, float starGain, float milkyGain) {
  vec3 d = normalize(dir);
  float pxAng = clamp(max(length(dFdx(d)), length(dFdy(d))), 0.00035, 0.0042);

  // Tilted galactic coordinates (matches natural celestial inclination).
  float gLat = 0.781408 * d.x + 0.621119 * d.y + 0.060108 * d.z;
  float bandEnv = exp(-gLat * gLat * 10.5);
  float wideEnv = exp(-gLat * gLat * 2.6);
  float bulge = pow(max(0.0, 0.618277 * d.x - 0.708843 * d.y + 0.339523 * d.z), 4.5);

  // Multi-octave molecular dust absorption & subtle star-cloud luminescence.
  float n1 = rtSkyNoise3(d * 5.8);
  float n2 = rtSkyNoise3(d * 13.5 + vec3(n1 * 2.1));
  float n3 = rtSkyNoise3(d * 30.0 - vec3(n2 * 1.8));
  float cloud = clamp(0.45 * n1 + 0.35 * n2 + 0.20 * n3, 0.0, 1.0);
  float riftWarp = gLat + (n1 - 0.5) * 0.13 + (n2 - 0.5) * 0.065 + (n3 - 0.5) * 0.025;
  float darkRift = exp(-riftWarp * riftWarp * 360.0) * smoothstep(0.28, 0.72, cloud);

  // Pitch-black cosmic vacuum base (true astronomical #000001 linear floor, zero navy haze).
  vec3 col = vec3(0.00040, 0.00055, 0.00110);

  if (milkyGain > 0.001) {
    float density = (bandEnv * (0.48 + 1.15 * cloud) + 0.18 * wideEnv * cloud) * (1.0 - 0.80 * darkRift) * (1.0 + 0.78 * bulge);
    vec3 coolDust = vec3(0.022, 0.036, 0.068);
    vec3 warmCore = vec3(0.068, 0.042, 0.026);
    float warmK = smoothstep(0.18, 0.76, bulge * 0.85 + 0.38 * n1 - abs(gLat) * 0.85);
    col += mix(coolDust, warmCore, warmK) * density * milkyGain;
    float fineCloud = smoothstep(0.44, 0.86, n3) * bandEnv * (1.0 - 0.86 * darkRift);
    col += vec3(0.015, 0.022, 0.038) * fineCloud * milkyGain;
  }

  if (starGain > 0.001) {
    float bandBoost = 1.0 + 1.90 * bandEnv * (1.0 - 0.72 * darkRift);
    vec3 s1 = rtDeepStarLayer(d, 46.0, 0.044, pxAng, 2.35, 7.1);
    vec3 s2 = rtDeepStarLayer(d, 98.0, 0.088 * min(1.8, bandBoost), pxAng, 1.32, 19.3);
    vec3 s3 = rtDeepStarLayer(d, 192.0, 0.145 * min(2.4, bandBoost), pxAng, 0.62 * bandBoost, 41.7);
    col += (s1 + s2 + s3) * starGain;
  }
  return col;
}
`;
}

// WGSL mirror for direct WebGPU sky/backdrop pipelines in three-rattle.
export function spaceSkyHelpersWGSL() {
  return /* wgsl */ `
fn rtSkyHash33(pIn: vec3f) -> vec3f {
  var p = fract(pIn * vec3f(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yxz + 33.33);
  return fract((p.xxy + p.yxx) * p.zyx);
}

fn rtSkyNoise3(x: vec3f) -> f32 {
  let i = floor(x);
  var f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  let k = vec3f(127.1, 311.7, 74.7);
  let n000 = fract(sin(dot(i + vec3f(0.0,0.0,0.0), k)) * 43758.5453);
  let n100 = fract(sin(dot(i + vec3f(1.0,0.0,0.0), k)) * 43758.5453);
  let n010 = fract(sin(dot(i + vec3f(0.0,1.0,0.0), k)) * 43758.5453);
  let n110 = fract(sin(dot(i + vec3f(1.0,1.0,0.0), k)) * 43758.5453);
  let n001 = fract(sin(dot(i + vec3f(0.0,0.0,1.0), k)) * 43758.5453);
  let n101 = fract(sin(dot(i + vec3f(1.0,0.0,1.0), k)) * 43758.5453);
  let n011 = fract(sin(dot(i + vec3f(0.0,1.0,1.0), k)) * 43758.5453);
  let n111 = fract(sin(dot(i + vec3f(1.0,1.0,1.0), k)) * 43758.5453);
  return mix(
    mix(mix(n000, n100, f.x), mix(n010, n110, f.x), f.y),
    mix(mix(n001, n101, f.x), mix(n011, n111, f.x), f.y),
    f.z
  );
}

fn rtStarBlackbody(t: f32) -> vec3f {
  let warm = mix(vec3f(1.0, 0.64, 0.38), vec3f(1.0, 0.90, 0.74), smoothstep(0.0, 0.38, t));
  let mid  = mix(warm, vec3f(0.98, 0.99, 1.0), smoothstep(0.35, 0.70, t));
  return mix(mid, vec3f(0.68, 0.82, 1.0), smoothstep(0.68, 1.0, t));
}

fn rtDeepStarLayer(dir: vec3f, gridN: f32, density: f32, pxAng: f32, gain: f32, seedOff: f32) -> vec3f {
  let ad = abs(dir);
  var cuv: vec2f;
  var fid: f32;
  if (ad.x >= ad.y && ad.x >= ad.z) {
    cuv = vec2f(dir.z, dir.y) / max(ad.x, 1e-5);
    fid = select(2.0, 1.0, dir.x >= 0.0);
  } else if (ad.y >= ad.x && ad.y >= ad.z) {
    cuv = vec2f(dir.x, dir.z) / max(ad.y, 1e-5);
    fid = select(4.0, 3.0, dir.y >= 0.0);
  } else {
    cuv = vec2f(dir.x, dir.y) / max(ad.z, 1e-5);
    fid = select(6.0, 5.0, dir.z >= 0.0);
  }
  let jac = sqrt(1.0 + dot(cuv, cuv));
  let p = cuv * gridN + vec2f(seedOff * 1.37, seedOff * 0.71);
  let cell = floor(p);
  let f = fract(p) - vec2f(0.5);
  let rnd = rtSkyHash33(vec3f(cell, fid + seedOff));
  if (rnd.x > density) { return vec3f(0.0); }
  let rnd2 = rtSkyHash33(vec3f(cell + vec2f(19.37, 47.11), fid + 13.7));
  let j = (rnd2.xy - vec2f(0.5)) * 0.28;
  let dVec = f - j;
  let dist = length(dVec);
  let win = 1.0 - smoothstep(0.14, 0.34, dist);
  if (win <= 0.0001) { return vec3f(0.0); }
  let mag = pow(clamp(rnd.y, 0.0, 1.0), 2.75);
  let rCell = clamp(pxAng * gridN * jac * (0.68 + 0.45 * mag), 0.012, 0.105);
  let r = dist / rCell;
  let core = exp(-r * r * 3.4);
  let halo = 0.15 * exp(-dist / max(rCell * 2.5, 0.015)) * (1.0 - smoothstep(0.06, 0.30, dist)) * mag;
  let sx = abs(dVec.x) / rCell;
  let sy = abs(dVec.y) / rCell;
  let spike = smoothstep(0.32, 0.78, mag) * (exp(-sy * 4.8) * exp(-sx * 0.85) + exp(-sx * 4.8) * exp(-sy * 0.85)) * 0.20 * (1.0 - smoothstep(0.08, 0.32, dist));
  let lum = gain * (0.14 + 2.35 * mag) * (core + halo + spike) * win;
  return rtStarBlackbody(rnd.z) * lum;
}

fn rtEvalPhotorealSpaceSky(dir: vec3f, starGain: f32, milkyGain: f32) -> vec3f {
  let d = normalize(dir);
  let pxAng = clamp(max(length(dpdx(d)), length(dpdy(d))), 0.00035, 0.0042);
  let gLat = 0.781408 * d.x + 0.621119 * d.y + 0.060108 * d.z;
  let bandEnv = exp(-gLat * gLat * 10.5);
  let wideEnv = exp(-gLat * gLat * 2.6);
  let bulge = pow(max(0.0, 0.618277 * d.x - 0.708843 * d.y + 0.339523 * d.z), 4.5);

  let n1 = rtSkyNoise3(d * 5.8);
  let n2 = rtSkyNoise3(d * 13.5 + vec3f(n1 * 2.1));
  let n3 = rtSkyNoise3(d * 30.0 - vec3f(n2 * 1.8));
  let cloud = clamp(0.45 * n1 + 0.35 * n2 + 0.20 * n3, 0.0, 1.0);
  let riftWarp = gLat + (n1 - 0.5) * 0.13 + (n2 - 0.5) * 0.065 + (n3 - 0.5) * 0.025;
  let darkRift = exp(-riftWarp * riftWarp * 360.0) * smoothstep(0.28, 0.72, cloud);

  var col = vec3f(0.00040, 0.00055, 0.00110);
  if (milkyGain > 0.001) {
    let density = (bandEnv * (0.48 + 1.15 * cloud) + 0.18 * wideEnv * cloud) * (1.0 - 0.80 * darkRift) * (1.0 + 0.78 * bulge);
    let coolDust = vec3f(0.022, 0.036, 0.068);
    let warmCore = vec3f(0.068, 0.042, 0.026);
    let warmK = smoothstep(0.18, 0.76, bulge * 0.85 + 0.38 * n1 - abs(gLat) * 0.85);
    col += mix(coolDust, warmCore, warmK) * density * milkyGain;
    let fineCloud = smoothstep(0.44, 0.86, n3) * bandEnv * (1.0 - 0.86 * darkRift);
    col += vec3f(0.015, 0.022, 0.038) * fineCloud * milkyGain;
  }
  if (starGain > 0.001) {
    let bandBoost = 1.0 + 1.90 * bandEnv * (1.0 - 0.72 * darkRift);
    let s1 = rtDeepStarLayer(d, 46.0, 0.044, pxAng, 2.35, 7.1);
    let s2 = rtDeepStarLayer(d, 98.0, 0.088 * min(1.8, bandBoost), pxAng, 1.32, 19.3);
    let s3 = rtDeepStarLayer(d, 192.0, 0.145 * min(2.4, bandBoost), pxAng, 0.62 * bandBoost, 41.7);
    col += (s1 + s2 + s3) * starGain;
  }
  return col;
}
`;
}
