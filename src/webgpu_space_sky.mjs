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

// Screen-space footprint-clamped spherical star layer: every star stays a crisp sub-pixel
// photographic pinpoint at any FOV or zoom without grid clipping or bloated blobs.
vec3 rtDeepStarLayer(vec3 dir, float scale, float density, float pxAng, float gain) {
  vec3 p = dir * scale;
  vec3 cell = floor(p);
  vec3 rnd = rtSkyHash33(cell);
  if (rnd.x > density) { return vec3(0.0); }
  vec3 rnd2 = rtSkyHash33(cell + vec3(19.37, 47.11, 83.29));
  // Strict [0.30..0.70] interior padding guarantees zero cell-boundary clipping artifacts.
  vec3 center = normalize((cell + 0.30 + 0.40 * rnd2) / scale);
  vec3 diff = dir - center;
  float angDist = length(diff);
  // Astronomical power-law magnitude: serene pitch-black sky punctuated by delicate pinpoints.
  float mag = pow(clamp(rnd.y, 0.0, 1.0), 7.2);
  float radius = min(max(pxAng * (0.46 + 0.42 * mag), 0.14 / scale), 0.24 / scale);
  float r = angDist / radius;
  if (r > 3.0) { return vec3(0.0); }
  float core = exp(-r * r * 5.2);
  float halo = 0.08 * exp(-r * r * 1.05) * mag;
  // Subtle optical 4-point telescope diffraction cross on only the brightest first-magnitude stars
  vec3 upRef = mix(vec3(1.0, 0.0, 0.0), vec3(0.0, 0.0, 1.0), step(abs(center.z), 0.9));
  vec3 tX = normalize(cross(center, upRef));
  vec3 tY = cross(center, tX);
  float sx = abs(dot(diff, tX)) / radius;
  float sy = abs(dot(diff, tY)) / radius;
  float spike = smoothstep(0.28, 0.72, mag) * (exp(-sy * 5.2) * exp(-sx * 0.75) + exp(-sx * 5.2) * exp(-sy * 0.75)) * 0.16;
  float lum = gain * (0.024 + 1.52 * mag) * (core + halo + spike);
  return rtStarBlackbody(rnd.z) * lum;
}

// Photographic deep-space backdrop: true pitch-black vacuum, sparse ultra-crisp pinpoint stars,
// and subtle Hubble-style galactic dust clouds with dark cosmic absorption lanes.
vec3 rtEvalPhotorealSpaceSky(vec3 dir, float starGain, float milkyGain) {
  vec3 d = normalize(dir);
  float pxAng = clamp(length(fwidth(d)), 0.00042, 0.0032);

  // Tilted galactic coordinates (matches natural celestial inclination).
  float gLat = 0.781408 * d.x + 0.621119 * d.y + 0.060108 * d.z;
  float bandEnv = exp(-gLat * gLat * 14.0);
  float wideEnv = exp(-gLat * gLat * 3.2);
  float bulge = pow(max(0.0, 0.618277 * d.x - 0.708843 * d.y + 0.339523 * d.z), 6.0);

  // Multi-octave molecular dust absorption & subtle star-cloud luminescence.
  float n1 = rtSkyNoise3(d * 6.5);
  float n2 = rtSkyNoise3(d * 15.0 + vec3(n1 * 2.1));
  float n3 = rtSkyNoise3(d * 34.0 - vec3(n2 * 1.8));
  float cloud = clamp(0.45 * n1 + 0.35 * n2 + 0.20 * n3, 0.0, 1.0);
  float riftWarp = gLat + (n1 - 0.5) * 0.13 + (n2 - 0.5) * 0.065 + (n3 - 0.5) * 0.025;
  float darkRift = exp(-riftWarp * riftWarp * 420.0) * smoothstep(0.28, 0.72, cloud);

  // Pitch-black cosmic vacuum base (true astronomical #000001 linear floor, zero navy haze).
  vec3 col = vec3(0.00045, 0.00058, 0.00105);

  if (milkyGain > 0.001) {
    float density = (bandEnv * (0.42 + 0.95 * cloud) + 0.14 * wideEnv * cloud) * (1.0 - 0.85 * darkRift) * (1.0 + 0.65 * bulge);
    vec3 coolDust = vec3(0.010, 0.014, 0.024);
    vec3 warmCore = vec3(0.028, 0.022, 0.016);
    float warmK = smoothstep(0.18, 0.78, bulge * 0.85 + 0.35 * n1 - abs(gLat) * 0.9);
    col += mix(coolDust, warmCore, warmK) * density * milkyGain;
    float fineCloud = smoothstep(0.48, 0.88, n3) * bandEnv * (1.0 - 0.9 * darkRift);
    col += vec3(0.006, 0.008, 0.014) * fineCloud * milkyGain;
  }

  if (starGain > 0.001) {
    float bandBoost = 1.0 + 1.65 * bandEnv * (1.0 - 0.80 * darkRift);
    vec3 s1 = rtDeepStarLayer(d, 118.0, 0.026, pxAng, 0.72);
    vec3 s2 = rtDeepStarLayer(d, 236.0, 0.038 * min(1.8, bandBoost), pxAng, 0.38);
    vec3 s3 = rtDeepStarLayer(d, 412.0, 0.048 * min(2.4, bandBoost), pxAng, 0.18 * bandBoost);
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

fn rtDeepStarLayer(dir: vec3f, scale: f32, density: f32, pxAng: f32, gain: f32) -> vec3f {
  let p = dir * scale;
  let cell = floor(p);
  let rnd = rtSkyHash33(cell);
  if (rnd.x > density) { return vec3f(0.0); }
  let rnd2 = rtSkyHash33(cell + vec3f(19.37, 47.11, 83.29));
  let center = normalize((cell + 0.30 + 0.40 * rnd2) / scale);
  let angDist = length(dir - center);
  let mag = pow(clamp(rnd.y, 0.0, 1.0), 7.2);
  let radius = min(max(pxAng * (0.46 + 0.42 * mag), 0.14 / scale), 0.24 / scale);
  let r = angDist / radius;
  if (r > 3.0) { return vec3f(0.0); }
  let core = exp(-r * r * 5.2);
  let halo = 0.08 * exp(-r * r * 1.05) * mag;
  let upRef = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), abs(center.z) < 0.9);
  let tX = normalize(cross(center, upRef));
  let tY = cross(center, tX);
  let diff = dir - center;
  let sx = abs(dot(diff, tX)) / radius;
  let sy = abs(dot(diff, tY)) / radius;
  let spike = smoothstep(0.28, 0.72, mag) * (exp(-sy * 5.2) * exp(-sx * 0.75) + exp(-sx * 5.2) * exp(-sy * 0.75)) * 0.16;
  let lum = gain * (0.024 + 1.52 * mag) * (core + halo + spike);
  return rtStarBlackbody(rnd.z) * lum;
}

fn rtEvalPhotorealSpaceSky(dir: vec3f, starGain: f32, milkyGain: f32) -> vec3f {
  let d = normalize(dir);
  let pxAng = clamp(length(fwidth(d)), 0.00042, 0.0032);
  let gLat = 0.781408 * d.x + 0.621119 * d.y + 0.060108 * d.z;
  let bandEnv = exp(-gLat * gLat * 14.0);
  let wideEnv = exp(-gLat * gLat * 3.2);
  let bulge = pow(max(0.0, 0.618277 * d.x - 0.708843 * d.y + 0.339523 * d.z), 6.0);

  let n1 = rtSkyNoise3(d * 6.5);
  let n2 = rtSkyNoise3(d * 15.0 + vec3f(n1 * 2.1));
  let n3 = rtSkyNoise3(d * 34.0 - vec3f(n2 * 1.8));
  let cloud = clamp(0.45 * n1 + 0.35 * n2 + 0.20 * n3, 0.0, 1.0);
  let riftWarp = gLat + (n1 - 0.5) * 0.13 + (n2 - 0.5) * 0.065 + (n3 - 0.5) * 0.025;
  let darkRift = exp(-riftWarp * riftWarp * 420.0) * smoothstep(0.28, 0.72, cloud);

  var col = vec3f(0.00045, 0.00058, 0.00105);
  if (milkyGain > 0.001) {
    let density = (bandEnv * (0.42 + 0.95 * cloud) + 0.14 * wideEnv * cloud) * (1.0 - 0.85 * darkRift) * (1.0 + 0.65 * bulge);
    let coolDust = vec3f(0.010, 0.014, 0.024);
    let warmCore = vec3f(0.028, 0.022, 0.016);
    let warmK = smoothstep(0.18, 0.78, bulge * 0.85 + 0.35 * n1 - abs(gLat) * 0.9);
    col += mix(coolDust, warmCore, warmK) * density * milkyGain;
    let fineCloud = smoothstep(0.48, 0.88, n3) * bandEnv * (1.0 - 0.9 * darkRift);
    col += vec3f(0.006, 0.008, 0.014) * fineCloud * milkyGain;
  }
  if (starGain > 0.001) {
    let bandBoost = 1.0 + 1.65 * bandEnv * (1.0 - 0.80 * darkRift);
    let s1 = rtDeepStarLayer(d, 118.0, 0.026, pxAng, 0.72);
    let s2 = rtDeepStarLayer(d, 236.0, 0.038 * min(1.8, bandBoost), pxAng, 0.38);
    let s3 = rtDeepStarLayer(d, 412.0, 0.048 * min(2.4, bandBoost), pxAng, 0.18 * bandBoost);
    col += (s1 + s2 + s3) * starGain;
  }
  return col;
}
`;
}
