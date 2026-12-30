// Engine-native Optical Weather, Rain/Snow/Sand/Ash Shading, Cloud Shadows,
// Foliage Wind-Bend & Dynamic Wetness/Puddle Ripples for three-rattle (3RT).
// Pure WGSL + GLSL helpers; zero runtime allocations.

/**
 * Optical weather streak & particle dimensions + fragment shading helpers (WGSL or GLSL).
 * Used natively by WebGPU compute weather (`three-rattle/weather-gpu`) and instanced curtains.
 */
export function weatherOpticalHelpers(wg) {
  if (wg) {
    return /* wgsl */ `
fn rtRainWidth(camDist: f32, sz: f32) -> f32 {
  // Hair-thin optical rain streak clamped smoothly with distance so near drops never look like thick grey bars
  let distScale = clamp(camDist * 0.0018, 0.075, 0.19);
  return distScale * (0.72 + 0.48 * sz);
}
fn rtRainLength(camDist: f32, sz: f32) -> f32 {
  let baseL = 4.2 + 4.4 * sz;
  return baseL * clamp(0.68 + camDist * 0.0022, 0.68, 1.32);
}
fn rtRainNearFade(camDist: f32, isSheet: bool) -> f32 {
  return smoothstep(select(26.0, 44.0, isSheet), select(92.0, 145.0, isSheet), camDist);
}
fn rtEvalRainFragment(uv: vec2f, seed: f32) -> f32 {
  // Tapered physical raindrop head (uv.y near -1) trailing into a fine motion-blurred specular tail
  let yNorm = clamp(uv.y * 0.5 + 0.5, 0.0, 1.0);
  let taper = mix(1.0, 0.28, yNorm);
  let rx = uv.x / max(taper, 0.15);
  let core = exp(-rx * rx * 11.5);
  let headGlint = exp(-pow((yNorm - 0.16) * 4.8, 2.0)) * exp(-rx * rx * 6.5) * 0.72;
  let along = smoothstep(0.0, 0.14, yNorm) * pow(max(1.0 - yNorm, 0.0001), 1.25);
  let sparkle = 0.84 + 0.16 * sin(seed * 47.0 + yNorm * 14.0);
  return clamp((core * along + headGlint) * sparkle, 0.0, 1.0);
}
`;
  }
  return /* glsl */ `
float rtRainWidth(float camDist, float sz) {
  float distScale = clamp(camDist * 0.0018, 0.075, 0.19);
  return distScale * (0.72 + 0.48 * sz);
}
float rtRainLength(float camDist, float sz) {
  float baseL = 4.2 + 4.4 * sz;
  return baseL * clamp(0.68 + camDist * 0.0022, 0.68, 1.32);
}
float rtRainNearFade(float camDist, bool isSheet) {
  return smoothstep(isSheet ? 44.0 : 26.0, isSheet ? 145.0 : 92.0, camDist);
}
float rtEvalRainFragment(vec2 uv, float seed) {
  float yNorm = clamp(uv.y * 0.5 + 0.5, 0.0, 1.0);
  float taper = mix(1.0, 0.28, yNorm);
  float rx = uv.x / max(taper, 0.15);
  float core = exp(-rx * rx * 11.5);
  float headGlint = exp(-pow((yNorm - 0.16) * 4.8, 2.0)) * exp(-rx * rx * 6.5) * 0.72;
  float along = smoothstep(0.0, 0.14, yNorm) * pow(max(1.0 - yNorm, 0.0001), 1.25);
  float sparkle = 0.84 + 0.16 * sin(seed * 47.0 + yNorm * 14.0);
  return clamp((core * along + headGlint) * sparkle, 0.0, 1.0);
}
`;
}

/**
 * Animated dual-ring puddle raindrop ripples + glossy surface wetness sheen (WGSL or GLSL).
 * Returns perturbed 2D ripple normal gradient (xy) for mirror-smooth rain puddles and wet decks.
 */
export function weatherPuddleRippleShader(wg) {
  if (wg) {
    return /* wgsl */ `
fn rtPuddleHash2(p: vec2f) -> vec2f {
  let k = vec2f(dot(p, vec2f(127.1, 311.7)), dot(p, vec2f(269.5, 183.3)));
  return fract(sin(k) * 43758.5453);
}
fn rtEvalPuddleRipples(worldXY: vec2f, time: f32, rainAmt: f32) -> vec2f {
  if (rainAmt <= 0.02) { return vec2f(0.0); }
  var grad = vec2f(0.0);
  for (var layer: i32 = 0; layer < 2; layer = layer + 1) {
    let sc = select(0.11, 0.19, layer == 1);
    let q = worldXY * sc + vec2f(f32(layer) * 13.7, -f32(layer) * 9.3);
    let id = floor(q);
    let f = fract(q);
    let rnd = rtPuddleHash2(id);
    let phase = fract(time * (0.95 + 0.45 * rnd.x) + rnd.y * 6.28318);
    let center = vec2f(0.24, 0.24) + rnd * 0.52;
    let dVec = f - center;
    let dist = length(dVec);
    let front = phase * 0.46;
    let ring = sin((dist - front) * 42.0) * exp(-abs(dist - front) * 16.0) * (1.0 - phase) * smoothstep(0.48, 0.06, dist);
    grad += (dVec / max(dist, 0.001)) * ring;
  }
  return grad * (clamp(rainAmt, 0.0, 1.0) * 0.32);
}
`;
  }
  return /* glsl */ `
vec2 rtPuddleHash2(vec2 p) {
  vec2 k = vec2(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3)));
  return fract(sin(k) * 43758.5453);
}
vec2 rtEvalPuddleRipples(vec2 worldXY, float time, float rainAmt) {
  if (rainAmt <= 0.02) return vec2(0.0);
  vec2 grad = vec2(0.0);
  for (int layer = 0; layer < 2; layer++) {
    float sc = layer == 1 ? 0.19 : 0.11;
    vec2 q = worldXY * sc + vec2(float(layer) * 13.7, -float(layer) * 9.3);
    vec2 id = floor(q);
    vec2 f = fract(q);
    vec2 rnd = rtPuddleHash2(id);
    float phase = fract(time * (0.95 + 0.45 * rnd.x) + rnd.y * 6.28318);
    vec2 center = vec2(0.24) + rnd * 0.52;
    vec2 dVec = f - center;
    float dist = length(dVec);
    float front = phase * 0.46;
    float ring = sin((dist - front) * 42.0) * exp(-abs(dist - front) * 16.0) * (1.0 - phase) * smoothstep(0.48, 0.06, dist);
    grad += (dVec / max(dist, 0.001)) * ring;
  }
  return grad * (clamp(rainAmt, 0.0, 1.0) * 0.32);
}
`;
}

/**
 * Coupled moving storm-front & cumulus cloud shadow projection (WGSL or GLSL).
 * Returns sunlight transmittance in [0.28, 1.0] driven by cloudDrift & cloudCover.
 */
export function weatherCloudShadowHelper(wg) {
  if (wg) {
    return /* wgsl */ `
fn rtCloudShadowHash(p: vec2f) -> f32 {
  let k = dot(p, vec2f(127.1, 311.7));
  return fract(sin(k) * 43758.5453);
}
fn rtCloudShadowNoise(p: vec2f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(rtCloudShadowHash(i), rtCloudShadowHash(i + vec2f(1.0, 0.0)), u.x),
    mix(rtCloudShadowHash(i + vec2f(0.0, 1.0)), rtCloudShadowHash(i + vec2f(1.0, 1.0)), u.x),
    u.y
  );
}
fn rtEvalCloudShadow(worldXY: vec2f, cloudDrift: vec2f, stormFrontPhase: f32, cloudCover: f32) -> f32 {
  let c = clamp(cloudCover, 0.0, 1.0);
  if (c <= 0.02) { return 1.0; }
  let q = (worldXY - cloudDrift) * 0.0024;
  let n0 = rtCloudShadowNoise(q);
  let n1 = rtCloudShadowNoise(q * 2.15 + vec2f(stormFrontPhase * 0.12, -stormFrontPhase * 0.08));
  let frontBand = 0.5 + 0.5 * sin(q.x * 1.4 + q.y * 0.9 - stormFrontPhase * 0.35);
  let cloudField = clamp(n0 * 0.56 + n1 * 0.30 + frontBand * 0.14, 0.0, 1.0);
  let shadowMask = smoothstep(1.0 - c * 0.92, 1.0 - c * 0.18, cloudField);
  return mix(1.0, 0.28, shadowMask * clamp(c * 1.15, 0.0, 1.0));
}
`;
  }
  return /* glsl */ `
float rtCloudShadowHash(vec2 p) {
  float k = dot(p, vec2(127.1, 311.7));
  return fract(sin(k) * 43758.5453);
}
float rtCloudShadowNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(rtCloudShadowHash(i), rtCloudShadowHash(i + vec2(1.0, 0.0)), u.x),
    mix(rtCloudShadowHash(i + vec2(0.0, 1.0)), rtCloudShadowHash(i + vec2(1.0, 1.0)), u.x),
    u.y
  );
}
float rtEvalCloudShadow(vec2 worldXY, vec2 cloudDrift, float stormFrontPhase, float cloudCover) {
  float c = clamp(cloudCover, 0.0, 1.0);
  if (c <= 0.02) return 1.0;
  vec2 q = (worldXY - cloudDrift) * 0.0024;
  float n0 = rtCloudShadowNoise(q);
  float n1 = rtCloudShadowNoise(q * 2.15 + vec2(stormFrontPhase * 0.12, -stormFrontPhase * 0.08));
  float frontBand = 0.5 + 0.5 * sin(q.x * 1.4 + q.y * 0.9 - stormFrontPhase * 0.35);
  float cloudField = clamp(n0 * 0.56 + n1 * 0.30 + frontBand * 0.14, 0.0, 1.0);
  float shadowMask = smoothstep(1.0 - c * 0.92, 1.0 - c * 0.18, cloudField);
  return mix(1.0, 0.28, shadowMask * clamp(c * 1.15, 0.0, 1.0));
}
`;
}

/**
 * Gust-coupled harmonic foliage/grass wind-bend displacement (WGSL or GLSL).
 * Returns world XY sway displacement weighted by heightNorm^1.6 so roots stay anchored.
 */
export function weatherWindBendHelper(wg) {
  if (wg) {
    return /* wgsl */ `
fn rtEvalWindBend(worldPos: vec3f, heightNorm: f32, windXY: vec2f, gust: f32, time: f32) -> vec2f {
  let h = pow(clamp(heightNorm, 0.0, 1.0), 1.6);
  if (h <= 0.001) { return vec2f(0.0); }
  let wLen = length(windXY);
  let wDir = select(vec2f(0.86, 0.51), windXY / max(wLen, 0.0001), wLen > 0.05);
  let wPerp = vec2f(-wDir.y, wDir.x);
  let wavePhase = dot(worldPos.xy, wDir) * 0.085 - time * (1.85 + gust * 2.1);
  let trunkSway = sin(wavePhase) * 0.55 + sin(wavePhase * 2.17 + worldPos.z * 0.22) * 0.28;
  let flutter = sin(time * 6.4 + dot(worldPos.xy, wPerp) * 0.42) * (0.14 + 0.24 * gust);
  let amp = clamp(wLen * 0.032 + gust * 0.42, 0.0, 1.35) * h;
  return (wDir * (0.48 + 0.52 * trunkSway) + wPerp * flutter) * amp;
}
`;
  }
  return /* glsl */ `
vec2 rtEvalWindBend(vec3 worldPos, float heightNorm, vec2 windXY, float gust, float time) {
  float h = pow(clamp(heightNorm, 0.0, 1.0), 1.6);
  if (h <= 0.001) return vec2(0.0);
  float wLen = length(windXY);
  vec2 wDir = wLen > 0.05 ? windXY / max(wLen, 0.0001) : vec2(0.86, 0.51);
  vec2 wPerp = vec2(-wDir.y, wDir.x);
  float wavePhase = dot(worldPos.xy, wDir) * 0.085 - time * (1.85 + gust * 2.1);
  float trunkSway = sin(wavePhase) * 0.55 + sin(wavePhase * 2.17 + worldPos.z * 0.22) * 0.28;
  float flutter = sin(time * 6.4 + dot(worldPos.xy, wPerp) * 0.42) * (0.14 + 0.24 * gust);
  float amp = clamp(wLen * 0.032 + gust * 0.42, 0.0, 1.35) * h;
  return (wDir * (0.48 + 0.52 * trunkSway) + wPerp * flutter) * amp;
}
`;
}

/**
 * Physical per-material wetting & drying film response (WGSL or GLSL).
 * Returns vec4(albedo.rgb, roughness) with porosity darkening and smooth water-film gloss.
 */
export function weatherWetFilmHelper(wg) {
  if (wg) {
    return /* wgsl */ `
fn rtEvalWetSurface(baseAlbedo: vec3f, baseRough: f32, wetness: f32, porosity: f32, upCos: f32) -> vec4f {
  let w = clamp(wetness, 0.0, 1.0) * smoothstep(-0.15, 0.65, upCos);
  if (w <= 0.001) { return vec4f(baseAlbedo, baseRough); }
  let pore = clamp(porosity, 0.0, 1.0);
  let darkFactor = mix(1.0, mix(0.86, 0.52, pore), w);
  let wetAlbedo = pow(max(baseAlbedo, vec3f(0.0001)), vec3f(1.0 + 0.22 * pore * w)) * darkFactor;
  let filmRough = mix(baseRough, mix(0.26, 0.08, smoothstep(0.35, 0.95, w)), w * 0.88);
  return vec4f(wetAlbedo, clamp(filmRough, 0.06, 0.98));
}
`;
  }
  return /* glsl */ `
vec4 rtEvalWetSurface(vec3 baseAlbedo, float baseRough, float wetness, float porosity, float upCos) {
  float w = clamp(wetness, 0.0, 1.0) * smoothstep(-0.15, 0.65, upCos);
  if (w <= 0.001) return vec4(baseAlbedo, baseRough);
  float pore = clamp(porosity, 0.0, 1.0);
  float darkFactor = mix(1.0, mix(0.86, 0.52, pore), w);
  vec3 wetAlbedo = pow(max(baseAlbedo, vec3(0.0001)), vec3(1.0 + 0.22 * pore * w)) * darkFactor;
  float filmRough = mix(baseRough, mix(0.26, 0.08, smoothstep(0.35, 0.95, w)), w * 0.88);
  return vec4(wetAlbedo, clamp(filmRough, 0.06, 0.98));
}
`;
}
