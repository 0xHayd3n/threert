// Engine-native Molten Rock, Pyroclastic Ash & Spreading Fire Optics:
// Thermal crust tearing over lava flows, pulsing fissure heat/cool cycles, AgX blackbody magma,
// pyroclastic valley ash curtains, and wind-driven spreading ground/canopy fire fronts
// for three-rattle (3RT). Pure WGSL + GLSL shader library; zero runtime allocations.

export function moltenLavaShader(wg) {
  if (wg) {
    return /* wgsl */ `
fn rtMoltenHash(p: vec2f) -> f32 {
  var q = fract(vec3f(p.x, p.y, p.x) * 0.1031);
  q += dot(q, q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
}

fn rtMoltenNoise(p: vec2f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(rtMoltenHash(i), rtMoltenHash(i + vec2f(1.0, 0.0)), u.x),
    mix(rtMoltenHash(i + vec2f(0.0, 1.0)), rtMoltenHash(i + vec2f(1.0, 1.0)), u.x),
    u.y
  );
}

fn rtMoltenBlackbody(temp: f32) -> vec3f {
  let x = clamp(temp, 0.0, 1.0);
  let c0 = vec3f(0.032, 0.002, 0.0005);
  let c1 = vec3f(0.76, 0.040, 0.002);
  let c2 = vec3f(1.68, 0.22, 0.007);
  let c3 = vec3f(2.75, 0.82, 0.042);
  let c4 = vec3f(4.15, 2.25, 0.36);
  let lo = mix(c0, c1, smoothstep(0.0, 0.36, x));
  let mid = mix(lo, c2, smoothstep(0.32, 0.72, x));
  let hi = mix(mid, c3, smoothstep(0.68, 0.92, x));
  return mix(hi, c4, smoothstep(0.90, 1.0, x));
}

fn rtMoltenCrustTear(worldXY: vec2f, flowDir: vec2f, shoreDist: f32, time: f32, slabMask: f32) -> vec2f {
  // Organic domain-warped thermal crust tearing (zero periodic sine stripes)
  // Returns vec2f(crustTearOpen, incandescentTearLip) where convection shear fractures cooling basalt
  let fLen = length(flowDir);
  let fDir = select(vec2f(1.0, 0.0), flowDir / fLen, fLen > 0.01);
  let drift = fDir * (time * 0.42);
  let q0 = worldXY * 0.018 - drift;
  let wA = rtMoltenNoise(q0 + vec2f(4.7, 9.2));
  let wB = rtMoltenNoise(q0 * 1.9 - drift * 0.6 + vec2f(13.1, 2.8));
  let qWarp = q0 * 1.45 + vec2f(wA - 0.5, wB - 0.5) * 2.35;
  let n1 = rtMoltenNoise(qWarp);
  let n2 = rtMoltenNoise(qWarp * 2.25 + vec2f(7.3, -5.1));
  let ridge = 1.0 - abs((n1 * 0.65 + n2 * 0.35) * 2.0 - 1.0);
  let strain = smoothstep(0.72, 0.96, ridge);
  let offshore = smoothstep(3.0, 16.0, shoreDist);
  let tear = clamp(strain * offshore * (0.28 + 0.72 * (1.0 - slabMask)), 0.0, 1.0);
  let lip = smoothstep(0.16, 0.46, tear) * (1.0 - smoothstep(0.56, 0.94, tear));
  return vec2f(tear, lip);
}

fn rtMoltenFissureCycle(worldXY: vec2f, vorEdge: f32, time: f32, bankWeld: f32) -> f32 {
  // Organic non-repeating thermal breathing cycle along Voronoi basalt plate seams
  let n = rtMoltenNoise(worldXY * 0.012 + vec2f(time * 0.05, -time * 0.04));
  let cycle = 0.5 + 0.5 * sin(time * 0.68 + n * 6.28318);
  let seam = 1.0 - smoothstep(0.008, 0.088, vorEdge);
  let surge = pow(clamp(cycle, 0.0, 1.0), 1.8);
  return clamp(seam * (0.24 + 0.76 * surge) * (1.0 - bankWeld * 0.78), 0.0, 1.0);
}

fn rtPyroclasticAshCurtain(worldXY: vec2f, worldZ: f32, lavaZ: f32, windXY: vec2f, time: f32) -> vec2f {
  // Returns vec2f(ashCurtainDensity, hotEmberGlint) drifting organically across volcanic valleys
  let alt = max(0.0, worldZ - lavaZ);
  let lowBand = exp(-alt * 0.024);
  let q = worldXY * 0.011 - windXY * (0.032 * time);
  let billow = rtMoltenNoise(q) * 0.62 + rtMoltenNoise(q * 2.1 + vec2f(5.4, -3.7)) * 0.38;
  let ash = clamp(smoothstep(0.32, 0.85, billow) * lowBand * 0.36, 0.0, 0.55);
  let sparkN = rtMoltenNoise(worldXY * 0.24 - windXY * (0.12 * time) + vec2f(time * 0.6, -time * 0.4));
  let spark = pow(smoothstep(0.68, 0.98, sparkN), 4.0) * lowBand;
  return vec2f(ash, spark);
}

fn rtSpreadingFireFront(worldXY: vec2f, windXY: vec2f, time: f32, frontOrigin: vec2f, spreadRadius: f32) -> vec2f {
  // Returns vec2f(flameFront, charWake) for wind-driven spreading brush, forest & volcanic fires
  let r = max(spreadRadius, 0.0);
  if (r <= 0.1) { return vec2f(0.0); }
  let rel = worldXY - frontOrigin;
  let wLen = length(windXY);
  let wDir = select(vec2f(1.0, 0.0), windXY / wLen, wLen > 0.05);
  let windBias = dot(rel, wDir) * clamp(wLen * 0.012, 0.0, 0.32);
  let noise = (rtMoltenNoise(worldXY * 0.045 + vec2f(time * 0.12, -time * 0.09)) - 0.5) * 9.0;
  let dist = length(rel) - windBias + noise;
  let front = exp(-pow((dist - r) / 5.5, 2.0));
  let wake = (1.0 - smoothstep(r - 4.0, r + 2.0, dist)) * smoothstep(max(0.0, r - 28.0), r, dist);
  return vec2f(clamp(front, 0.0, 1.0), clamp(wake, 0.0, 1.0));
}
`;
  }
  return /* glsl */ `
float rtMoltenHash(vec2 p) {
  vec3 q = fract(vec3(p.x, p.y, p.x) * 0.1031);
  q += dot(q, q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
}

float rtMoltenNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(rtMoltenHash(i), rtMoltenHash(i + vec2(1.0, 0.0)), u.x),
    mix(rtMoltenHash(i + vec2(0.0, 1.0)), rtMoltenHash(i + vec2(1.0, 1.0)), u.x),
    u.y
  );
}

vec3 rtMoltenBlackbody(float temp) {
  float x = clamp(temp, 0.0, 1.0);
  vec3 c0 = vec3(0.032, 0.002, 0.0005);
  vec3 c1 = vec3(0.76, 0.040, 0.002);
  vec3 c2 = vec3(1.68, 0.22, 0.007);
  vec3 c3 = vec3(2.75, 0.82, 0.042);
  vec3 c4 = vec3(4.15, 2.25, 0.36);
  vec3 lo = mix(c0, c1, smoothstep(0.0, 0.36, x));
  vec3 mid = mix(lo, c2, smoothstep(0.32, 0.72, x));
  vec3 hi = mix(mid, c3, smoothstep(0.68, 0.92, x));
  return mix(hi, c4, smoothstep(0.90, 1.0, x));
}

vec2 rtMoltenCrustTear(vec2 worldXY, vec2 flowDir, float shoreDist, float time, float slabMask) {
  float fLen = length(flowDir);
  vec2 fDir = fLen > 0.01 ? flowDir / fLen : vec2(1.0, 0.0);
  vec2 drift = fDir * (time * 0.42);
  vec2 q0 = worldXY * 0.018 - drift;
  float wA = rtMoltenNoise(q0 + vec2(4.7, 9.2));
  float wB = rtMoltenNoise(q0 * 1.9 - drift * 0.6 + vec2(13.1, 2.8));
  vec2 qWarp = q0 * 1.45 + vec2(wA - 0.5, wB - 0.5) * 2.35;
  float n1 = rtMoltenNoise(qWarp);
  float n2 = rtMoltenNoise(qWarp * 2.25 + vec2(7.3, -5.1));
  float ridge = 1.0 - abs((n1 * 0.65 + n2 * 0.35) * 2.0 - 1.0);
  float strain = smoothstep(0.72, 0.96, ridge);
  float offshore = smoothstep(3.0, 16.0, shoreDist);
  float tear = clamp(strain * offshore * (0.28 + 0.72 * (1.0 - slabMask)), 0.0, 1.0);
  float lip = smoothstep(0.16, 0.46, tear) * (1.0 - smoothstep(0.56, 0.94, tear));
  return vec2(tear, lip);
}

float rtMoltenFissureCycle(vec2 worldXY, float vorEdge, float time, float bankWeld) {
  float n = rtMoltenNoise(worldXY * 0.012 + vec2(time * 0.05, -time * 0.04));
  float cycle = 0.5 + 0.5 * sin(time * 0.68 + n * 6.28318);
  float seam = 1.0 - smoothstep(0.008, 0.088, vorEdge);
  float surge = pow(clamp(cycle, 0.0, 1.0), 1.8);
  return clamp(seam * (0.24 + 0.76 * surge) * (1.0 - bankWeld * 0.78), 0.0, 1.0);
}

vec2 rtPyroclasticAshCurtain(vec2 worldXY, float worldZ, float lavaZ, vec2 windXY, float time) {
  float alt = max(0.0, worldZ - lavaZ);
  float lowBand = exp(-alt * 0.024);
  vec2 q = worldXY * 0.011 - windXY * (0.032 * time);
  float billow = rtMoltenNoise(q) * 0.62 + rtMoltenNoise(q * 2.1 + vec2(5.4, -3.7)) * 0.38;
  float ash = clamp(smoothstep(0.32, 0.85, billow) * lowBand * 0.36, 0.0, 0.55);
  float sparkN = rtMoltenNoise(worldXY * 0.24 - windXY * (0.12 * time) + vec2(time * 0.6, -time * 0.4));
  float spark = pow(smoothstep(0.68, 0.98, sparkN), 4.0) * lowBand;
  return vec2(ash, spark);
}

vec2 rtSpreadingFireFront(vec2 worldXY, vec2 windXY, float time, vec2 frontOrigin, float spreadRadius) {
  float r = max(spreadRadius, 0.0);
  if (r <= 0.1) return vec2(0.0);
  vec2 rel = worldXY - frontOrigin;
  float wLen = length(windXY);
  vec2 wDir = wLen > 0.05 ? windXY / wLen : vec2(1.0, 0.0);
  float windBias = dot(rel, wDir) * clamp(wLen * 0.012, 0.0, 0.32);
  float noise = (rtMoltenNoise(worldXY * 0.045 + vec2(time * 0.12, -time * 0.09)) - 0.5) * 9.0;
  float dist = length(rel) - windBias + noise;
  float front = exp(-pow((dist - r) / 5.5, 2.0));
  float wake = (1.0 - smoothstep(r - 4.0, r + 2.0, dist)) * smoothstep(max(0.0, r - 28.0), r, dist);
  return vec2(clamp(front, 0.0, 1.0), clamp(wake, 0.0, 1.0));
}
`;
}
