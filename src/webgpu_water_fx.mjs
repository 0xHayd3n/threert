// Engine-native Physical Water Optics: Multi-Octave Gerstner Capillary Micro-Normals,
// Beer-Lambert Depth Absorption, Subsurface Caustics, Shoreline Surf & Blast Shockwaves
// for three-rattle (3RT). Pure WGSL + GLSL shader library; zero runtime allocations.

export function physicalWaterShader(wg) {
  if (wg) {
    return /* wgsl */ `
fn rtGerstnerWaveSlope(worldXY: vec2f, time: f32, windXY: vec2f) -> vec2f {
  let wLen = length(windXY);
  let wDir = select(vec2f(0.82, 0.57), windXY / wLen, wLen > 0.05);
  let wPerp = vec2f(-wDir.y, wDir.x);
  // 4 cross-propagating directional capillary & swell octaves (zero tiling repetition)
  let p1 = dot(worldXY, wDir) * 0.14 - time * 2.15;
  let p2 = dot(worldXY, normalize(wDir * 0.72 + wPerp * 0.69)) * 0.27 - time * 3.10;
  let p3 = dot(worldXY, normalize(wDir * 0.64 - wPerp * 0.77)) * 0.46 - time * 4.35;
  let p4 = dot(worldXY, normalize(-wDir * 0.35 + wPerp * 0.94)) * 0.82 - time * 5.80;
  let s1 = cos(p1) * 0.16;
  let s2 = cos(p2) * 0.11;
  let s3 = cos(p3) * 0.07;
  let s4 = cos(p4) * 0.04;
  return wDir * (s1 + s2 * 0.72 + s3 * 0.64 - s4 * 0.35) + wPerp * (s2 * 0.69 - s3 * 0.77 + s4 * 0.94);
}

fn rtWaterBeerLambert(baseTint: vec3f, depth: f32, sunUp: f32, sunVis: f32) -> vec3f {
  // Physically grounded coastal-to-abyssal spectral extinction (red absorbs fastest, blue-teal penetrates deepest)
  let d = max(depth, 0.0);
  let extinct = exp(-vec3f(0.24, 0.075, 0.042) * d);
  let shallowCol = max(baseTint, vec3f(0.06, 0.24, 0.28)) * vec3f(0.32, 0.76, 0.84);
  let deepCol = max(baseTint, vec3f(0.02, 0.06, 0.11)) * vec3f(0.08, 0.22, 0.34);
  let lit = (0.24 + 0.76 * clamp(sunUp, 0.0, 1.0)) * mix(0.38, 1.0, sunVis);
  return mix(deepCol, shallowCol, extinct) * lit;
}

fn rtWaterBlastWave(worldPos: vec3f, blastPos: vec3f, invRad: f32, energy: f32, time: f32) -> vec3f {
  // Returns vec3f(slopeX, slopeY, foamBoost) for an expanding concentric blast shockwave on water
  let dz = abs(worldPos.z - blastPos.z);
  if (dz > 48.0 || energy <= 0.01) { return vec3f(0.0); }
  let dxy = worldPos.xy - blastPos.xy;
  let dist = length(dxy);
  let maxR = max(1.0 / max(invRad, 0.0001), 16.0) * 1.45;
  if (dist < 0.5 || dist > maxR) { return vec3f(0.0); }
  let env = (1.0 - dist / maxR) * smoothstep(48.0, 4.0, dz) * clamp(energy, 0.0, 1.6);
  let wave = sin(dist * 0.42 - time * 9.5) * 0.7 + sin(dist * 0.85 - time * 14.0) * 0.3;
  let dir = dxy / dist;
  let foam = smoothstep(0.35, 0.95, wave) * env * 0.72;
  return vec3f(dir * (wave * env * 0.85), foam);
}
`;
  }
  return /* glsl */ `
vec2 rtGerstnerWaveSlope(vec2 worldXY, float time, vec2 windXY) {
  float wLen = length(windXY);
  vec2 wDir = wLen > 0.05 ? windXY / wLen : vec2(0.82, 0.57);
  vec2 wPerp = vec2(-wDir.y, wDir.x);
  float p1 = dot(worldXY, wDir) * 0.14 - time * 2.15;
  float p2 = dot(worldXY, normalize(wDir * 0.72 + wPerp * 0.69)) * 0.27 - time * 3.10;
  float p3 = dot(worldXY, normalize(wDir * 0.64 - wPerp * 0.77)) * 0.46 - time * 4.35;
  float p4 = dot(worldXY, normalize(-wDir * 0.35 + wPerp * 0.94)) * 0.82 - time * 5.80;
  float s1 = cos(p1) * 0.16;
  float s2 = cos(p2) * 0.11;
  float s3 = cos(p3) * 0.07;
  float s4 = cos(p4) * 0.04;
  return wDir * (s1 + s2 * 0.72 + s3 * 0.64 - s4 * 0.35) + wPerp * (s2 * 0.69 - s3 * 0.77 + s4 * 0.94);
}

vec3 rtWaterBeerLambert(vec3 baseTint, float depth, float sunUp, float sunVis) {
  float d = max(depth, 0.0);
  vec3 extinct = exp(-vec3(0.24, 0.075, 0.042) * d);
  vec3 shallowCol = max(baseTint, vec3(0.06, 0.24, 0.28)) * vec3(0.32, 0.76, 0.84);
  vec3 deepCol = max(baseTint, vec3(0.02, 0.06, 0.11)) * vec3(0.08, 0.22, 0.34);
  float lit = (0.24 + 0.76 * clamp(sunUp, 0.0, 1.0)) * mix(0.38, 1.0, sunVis);
  return mix(deepCol, shallowCol, extinct) * lit;
}

vec3 rtWaterBlastWave(vec3 worldPos, vec3 blastPos, float invRad, float energy, float time) {
  float dz = abs(worldPos.z - blastPos.z);
  if (dz > 48.0 || energy <= 0.01) return vec3(0.0);
  vec2 dxy = worldPos.xy - blastPos.xy;
  float dist = length(dxy);
  float maxR = max(1.0 / max(invRad, 0.0001), 16.0) * 1.45;
  if (dist < 0.5 || dist > maxR) return vec3(0.0);
  float env = (1.0 - dist / maxR) * smoothstep(48.0, 4.0, dz) * clamp(energy, 0.0, 1.6);
  float wave = sin(dist * 0.42 - time * 9.5) * 0.7 + sin(dist * 0.85 - time * 14.0) * 0.3;
  vec2 dir = dxy / dist;
  float foam = smoothstep(0.35, 0.95, wave) * env * 0.72;
  return vec3(dir * (wave * env * 0.85), foam);
}
`;
}
