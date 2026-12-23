// Engine-native Optical Weather, Rain/Snow/Sand/Ash Shading & Dynamic Wetness/Puddle Ripples
// for three-rattle (3RT). Pure WGSL + GLSL helpers; zero runtime allocations.
// Eliminates chunky 2006 grey rain stripes by computing perspective-clamped optical streaks,
// dual-lobe Mie sun/lightning specular glints, soft near-lens clearance, and live wet-surface
// concentric raindrop ripple normals across terrain, roads, and armor.

/**
 * Optical weather streak & particle dimensions + fragment shading helpers (WGSL or GLSL).
 * Used natively by both WebGPU compute weather (weather-gpu.js) and fallback instanced curtains.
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
