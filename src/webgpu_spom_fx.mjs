// Optional Silhouette Parallax Occlusion Mapping (SPOM):
// Horizon-safe silhouette parallax relief + directional micro-cavity self-shadowing
// for cliff walls, stone masonry, and ruin facades on Ultra & High quality tiers.
// Pure WGSL + GLSL helpers; zero extra texture bindings; zero runtime allocations.

export function spomConfigForTier(tier) {
  const id = typeof tier === 'string' ? tier.toLowerCase() : String(tier?.id || 'ultra').toLowerCase();
  if (id === 'ultra') return Object.freeze({ enabled: true, steps: 8, scale: 0.045, selfShadow: true });
  if (id === 'high') return Object.freeze({ enabled: true, steps: 4, scale: 0.028, selfShadow: true });
  return Object.freeze({ enabled: false, steps: 0, scale: 0.0, selfShadow: false });
}

export function spomSurfaceReliefShader(wg) {
  if (wg) {
    return /* wgsl */ `
fn rtSpomHeightField(uv: vec2f, tileAmp: f32) -> f32 {
  let strata = 0.5 + 0.5 * sin(uv.y * 14.0 + sin(uv.x * 3.2) * 1.45);
  let joints = 0.5 + 0.5 * cos(uv.x * 7.5 + floor(uv.y * 4.5) * 1.9);
  let chip = 0.5 + 0.5 * sin(uv.x * 23.0 - uv.y * 19.0) * cos(uv.y * 17.0 + uv.x * 11.0);
  let blockRelief = smoothstep(0.10, 0.28, strata) * smoothstep(0.08, 0.22, joints);
  return clamp(mix(0.5, blockRelief * 0.72 + chip * 0.28, clamp(tileAmp, 0.0, 1.0)), 0.0, 1.0);
}

fn rtSpomTrace(uv: vec2f, viewTS: vec3f, heightScale: f32, steps: i32, tileAmp: f32) -> vec3f {
  // Returns vec3f(displacedUV.xy, tracedHeight) with grazing-angle horizon clamping
  let clampedSteps = clamp(steps, 1, 12);
  let vz = max(abs(viewTS.z), 0.22);
  let grazeFade = smoothstep(0.18, 0.52, abs(viewTS.z));
  let maxOffset = (viewTS.xy / vz) * (clamp(heightScale, 0.0, 0.12) * grazeFade);
  let layerStep = 1.0 / f32(clampedSteps);
  let dUv = maxOffset * layerStep;
  var curUv = uv;
  var curDepth = 0.0;
  var curH = 1.0 - rtSpomHeightField(curUv, tileAmp);
  var prevUv = curUv;
  var prevH = curH;
  for (var i: i32 = 0; i < 12; i = i + 1) {
    if (i >= clampedSteps || curDepth >= curH) { break; }
    prevUv = curUv;
    prevH = curH;
    curUv -= dUv;
    curDepth += layerStep;
    curH = 1.0 - rtSpomHeightField(curUv, tileAmp);
  }
  let afterD = curH - curDepth;
  let beforeD = prevH - max(0.0, curDepth - layerStep);
  let w = clamp(afterD / max(afterD - beforeD, 0.0001), 0.0, 1.0);
  let finalUv = mix(curUv, prevUv, w);
  let finalH = 1.0 - clamp(mix(curDepth, max(0.0, curDepth - layerStep), w), 0.0, 1.0);
  return vec3f(finalUv, finalH);
}

fn rtSpomSelfShadow(uv: vec2f, height0: f32, sunTS: vec3f, heightScale: f32, tileAmp: f32) -> f32 {
  if (sunTS.z <= 0.06 || heightScale <= 0.001) { return 1.0; }
  let stepDir = (sunTS.xy / max(sunTS.z, 0.25)) * clamp(heightScale, 0.0, 0.12);
  let h1 = rtSpomHeightField(uv + stepDir * 0.45, tileAmp);
  let h2 = rtSpomHeightField(uv + stepDir * 0.90, tileAmp);
  let occ = max(max(h1 - height0 - 0.06, 0.0), max(h2 - height0 - 0.12, 0.0) * 0.75);
  return clamp(1.0 - occ * 2.1, 0.38, 1.0);
}

fn rtSpomFacadeRelief(worldPos: vec3f, normal: vec3f, viewDir: vec3f, sunDir: vec3f, strength: f32) -> vec3f {
  // Zero-bind cliff/masonry SPOM relief: returns vec3f(tangentPerturbXY, cavityShadow)
  let s = clamp(strength, 0.0, 1.0);
  if (s <= 0.01) { return vec3f(0.0, 0.0, 1.0); }
  let up = select(vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 0.0), abs(normal.z) > 0.92);
  let tAxis = normalize(cross(up, normal));
  let bAxis = normalize(cross(normal, tAxis));
  let viewTS = vec3f(dot(viewDir, tAxis), dot(viewDir, bAxis), dot(viewDir, normal));
  let sunTS = vec3f(dot(sunDir, tAxis), dot(sunDir, bAxis), dot(sunDir, normal));
  let uv = vec2f(dot(worldPos, tAxis), dot(worldPos, bAxis)) * 0.14;
  let traced = rtSpomTrace(uv, viewTS, 0.042 * s, 6, 0.85);
  let eps = 0.025;
  let hx = rtSpomHeightField(traced.xy + vec2f(eps, 0.0), 0.85);
  let hy = rtSpomHeightField(traced.xy + vec2f(0.0, eps), 0.85);
  let grad = vec2f(traced.z - hx, traced.z - hy) * (2.4 * s);
  let shadow = rtSpomSelfShadow(traced.xy, traced.z, sunTS, 0.042 * s, 0.85);
  return vec3f(grad, mix(1.0, shadow, s));
}
`;
  }
  return /* glsl */ `
float rtSpomHeightField(vec2 uv, float tileAmp) {
  float strata = 0.5 + 0.5 * sin(uv.y * 14.0 + sin(uv.x * 3.2) * 1.45);
  float joints = 0.5 + 0.5 * cos(uv.x * 7.5 + floor(uv.y * 4.5) * 1.9);
  float chip = 0.5 + 0.5 * sin(uv.x * 23.0 - uv.y * 19.0) * cos(uv.y * 17.0 + uv.x * 11.0);
  float blockRelief = smoothstep(0.10, 0.28, strata) * smoothstep(0.08, 0.22, joints);
  return clamp(mix(0.5, blockRelief * 0.72 + chip * 0.28, clamp(tileAmp, 0.0, 1.0)), 0.0, 1.0);
}

vec3 rtSpomTrace(vec2 uv, vec3 viewTS, float heightScale, int steps, float tileAmp) {
  int clampedSteps = clamp(steps, 1, 12);
  float vz = max(abs(viewTS.z), 0.22);
  float grazeFade = smoothstep(0.18, 0.52, abs(viewTS.z));
  vec2 maxOffset = (viewTS.xy / vz) * (clamp(heightScale, 0.0, 0.12) * grazeFade);
  float layerStep = 1.0 / float(clampedSteps);
  vec2 dUv = maxOffset * layerStep;
  vec2 curUv = uv;
  float curDepth = 0.0;
  float curH = 1.0 - rtSpomHeightField(curUv, tileAmp);
  vec2 prevUv = curUv;
  float prevH = curH;
  for (int i = 0; i < 12; i++) {
    if (i >= clampedSteps || curDepth >= curH) break;
    prevUv = curUv;
    prevH = curH;
    curUv -= dUv;
    curDepth += layerStep;
    curH = 1.0 - rtSpomHeightField(curUv, tileAmp);
  }
  float afterD = curH - curDepth;
  float beforeD = prevH - max(0.0, curDepth - layerStep);
  float w = clamp(afterD / max(afterD - beforeD, 0.0001), 0.0, 1.0);
  vec2 finalUv = mix(curUv, prevUv, w);
  float finalH = 1.0 - clamp(mix(curDepth, max(0.0, curDepth - layerStep), w), 0.0, 1.0);
  return vec3(finalUv, finalH);
}

float rtSpomSelfShadow(vec2 uv, float height0, vec3 sunTS, float heightScale, float tileAmp) {
  if (sunTS.z <= 0.06 || heightScale <= 0.001) return 1.0;
  vec2 stepDir = (sunTS.xy / max(sunTS.z, 0.25)) * clamp(heightScale, 0.0, 0.12);
  float h1 = rtSpomHeightField(uv + stepDir * 0.45, tileAmp);
  float h2 = rtSpomHeightField(uv + stepDir * 0.90, tileAmp);
  float occ = max(max(h1 - height0 - 0.06, 0.0), max(h2 - height0 - 0.12, 0.0) * 0.75);
  return clamp(1.0 - occ * 2.1, 0.38, 1.0);
}

vec3 rtSpomFacadeRelief(vec3 worldPos, vec3 normal, vec3 viewDir, vec3 sunDir, float strength) {
  float s = clamp(strength, 0.0, 1.0);
  if (s <= 0.01) return vec3(0.0, 0.0, 1.0);
  vec3 up = abs(normal.z) > 0.92 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 0.0, 1.0);
  vec3 tAxis = normalize(cross(up, normal));
  vec3 bAxis = normalize(cross(normal, tAxis));
  vec3 viewTS = vec3(dot(viewDir, tAxis), dot(viewDir, bAxis), dot(viewDir, normal));
  vec3 sunTS = vec3(dot(sunDir, tAxis), dot(sunDir, bAxis), dot(sunDir, normal));
  vec2 uv = vec2(dot(worldPos, tAxis), dot(worldPos, bAxis)) * 0.14;
  vec3 traced = rtSpomTrace(uv, viewTS, 0.042 * s, 6, 0.85);
  float eps = 0.025;
  float hx = rtSpomHeightField(traced.xy + vec2(eps, 0.0), 0.85);
  float hy = rtSpomHeightField(traced.xy + vec2(0.0, eps), 0.85);
  vec2 grad = vec2(traced.z - hx, traced.z - hy) * (2.4 * s);
  float shadow = rtSpomSelfShadow(traced.xy, traced.z, sunTS, 0.042 * s, 0.85);
  return vec3(grad, mix(1.0, shadow, s));
}
`;
}
