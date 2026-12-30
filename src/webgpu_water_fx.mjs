// Engine-native Physical Water & Ice Optics:
// Multi-Band Wind-Spectrum Gerstner Waves, Shoreline Shoaling & Run-Up (16-bit Shore SDF),
// Rock-Obstacle Foam & Downstream Eddies, Snell's Window & Floor Caustics,
// Polar Seasonal Cracking Ice, Beer-Lambert Depth Absorption & Blast Shockwaves
// for three-rattle (3RT). Pure WGSL + GLSL shader library; zero runtime allocations.

export function physicalWaterShader(wg) {
  if (wg) {
    return /* wgsl */ `
fn rtGerstnerWaveSlope(worldXY: vec2f, time: f32, windXY: vec2f) -> vec2f {
  let wLen = length(windXY);
  let wDir = select(vec2f(0.82, 0.57), windXY / wLen, wLen > 0.05);
  let wPerp = vec2f(-wDir.y, wDir.x);
  // Wind-speed-coupled multi-band swell + capillary spectrum (calm glassy ripple -> choppy gale)
  let chop = clamp(0.68 + wLen * 0.042, 0.65, 1.55);
  let spd = clamp(0.88 + wLen * 0.025, 0.85, 1.45);
  let p1 = dot(worldXY, wDir) * 0.14 - time * 2.15 * spd;
  let p2 = dot(worldXY, normalize(wDir * 0.72 + wPerp * 0.69)) * 0.27 - time * 3.10 * spd;
  let p3 = dot(worldXY, normalize(wDir * 0.64 - wPerp * 0.77)) * 0.46 - time * 4.35 * spd;
  let p4 = dot(worldXY, normalize(-wDir * 0.35 + wPerp * 0.94)) * 0.82 - time * 5.80 * spd;
  let p5 = dot(worldXY, normalize(wDir * 0.48 + wPerp * 0.88)) * 1.48 - time * 7.45 * spd;
  let s1 = cos(p1) * 0.16;
  let s2 = cos(p2) * 0.11;
  let s3 = cos(p3) * 0.07;
  let s4 = cos(p4) * 0.04;
  let s5 = cos(p5) * 0.026 * clamp((chop - 0.65) * 1.4, 0.2, 1.0);
  let slope = wDir * (s1 + s2 * 0.72 + s3 * 0.64 - s4 * 0.35 + s5 * 0.48)
            + wPerp * (s2 * 0.69 - s3 * 0.77 + s4 * 0.94 + s5 * 0.88);
  return slope * chop;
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

fn rtWaterShoreShoaling(worldXY: vec2f, shoreDist: f32, depth: f32, time: f32, windXY: vec2f) -> vec2f {
  // Returns vec2f(runupFoam, shoalSteepness) from 16-bit hydrology shore SDF distance
  let wLen = length(windXY);
  let wDir = select(vec2f(0.82, 0.57), windXY / wLen, wLen > 0.05);
  let shallowMask = (1.0 - smoothstep(0.6, 8.5, shoreDist)) * (1.0 - smoothstep(0.5, 4.2, depth));
  if (shallowMask <= 0.004) { return vec2f(0.0); }
  let phase = shoreDist * 0.92 - time * (1.55 + clamp(wLen * 0.04, 0.0, 0.85)) + dot(worldXY, wDir) * 0.032;
  let surge = 0.5 + 0.5 * sin(phase);
  let crest = pow(surge, 3.2) * shallowMask;
  let lace = 0.55 + 0.45 * sin(worldXY.x * 0.31 - worldXY.y * 0.27 + time * 1.15);
  let runupFoam = clamp(crest * lace * (0.78 + 0.32 * clamp(wLen * 0.05, 0.0, 1.0)), 0.0, 1.0);
  let steep = clamp(cos(phase) * shallowMask * 0.45, -0.5, 0.5);
  return vec2f(runupFoam, steep);
}

fn rtWaterObstacleFoam(worldXY: vec2f, shoreDist: f32, depth: f32, time: f32, windXY: vec2f) -> f32 {
  // Rock-obstacle wake & swirling downstream eddies in shallow rivers/creeks and along boulder rims
  let edgeBand = smoothstep(0.15, 1.8, shoreDist) * (1.0 - smoothstep(1.8, 6.2, shoreDist)) * (1.0 - smoothstep(0.4, 3.6, depth));
  if (edgeBand <= 0.004) { return 0.0; }
  let wLen = length(windXY);
  let flowDir = select(vec2f(0.76, 0.65), windXY / wLen, wLen > 0.05);
  let flowPerp = vec2f(-flowDir.y, flowDir.x);
  let u = dot(worldXY, flowDir) * 0.28 - time * 1.45;
  let v = dot(worldXY, flowPerp) * 0.36;
  let eddy = sin(u + sin(v * 1.7 + time * 0.8) * 1.4) * cos(v - cos(u * 0.9) * 1.1);
  let wake = smoothstep(0.18, 0.82, eddy * 0.5 + 0.5);
  return clamp(edgeBand * wake * 0.65, 0.0, 0.85);
}

fn rtWaterSnellCaustics(worldXY: vec2f, depth: f32, sunDir: vec3f, ripple: vec2f, time: f32, viewCos: f32) -> vec2f {
  // Returns vec2f(snellTransmittance, floorCausticBoost)
  // Air->water critical cone (IOR 1.333 => cos(theta_c) ~ 0.661): bright Snell's window overhead, grazing mirror outside
  let cosV = clamp(abs(viewCos), 0.0, 1.0);
  let snell = smoothstep(0.28, 0.78, cosV);
  let depthFade = smoothstep(0.22, 1.35, depth) * (1.0 - smoothstep(4.5, 13.5, depth));
  if (depthFade <= 0.004 || sunDir.z <= 0.06) { return vec2f(snell, 0.0); }
  let bedXY = worldXY - sunDir.xy * (depth / max(0.35, sunDir.z)) + ripple * 3.8;
  let a = sin(bedXY.x * 0.24 + time * 1.25 + sin(bedXY.y * 0.19 - time * 0.92) * 1.5);
  let b = cos(bedXY.y * 0.27 - time * 1.08 + cos(bedXY.x * 0.21 + time * 0.78) * 1.4);
  let focus = pow(clamp(1.0 - abs(a * b), 0.0, 1.0), 5.0);
  let caustic = focus * depthFade * snell * exp(-depth * 0.12) * clamp(sunDir.z * 1.4, 0.0, 1.0);
  return vec2f(snell, clamp(caustic, 0.0, 1.0));
}

fn rtWaterPolarIceCrust(worldXY: vec2f, shoreDist: f32, frostAmt: f32, time: f32) -> vec3f {
  // Polar seasonal cracking ice overlay for glacial/frozen biomes: vec3f(iceMask, crackGlow, frostSheen)
  let frost = clamp(frostAmt, 0.0, 1.0);
  if (frost <= 0.15) { return vec3f(0.0); }
  let edgeBias = 1.0 - smoothstep(1.5, 22.0, shoreDist);
  let sheetNoise = 0.5 + 0.5 * sin(worldXY.x * 0.055 + sin(worldXY.y * 0.048) * 1.8) * cos(worldXY.y * 0.052 - worldXY.x * 0.031);
  let iceMask = clamp(smoothstep(0.24, 0.72, frost * 0.82 + edgeBias * 0.34 + (sheetNoise - 0.5) * 0.28), 0.0, 1.0);
  let c1 = abs(sin(worldXY.x * 0.17 + worldXY.y * 0.11 + sin(worldXY.y * 0.09) * 2.1));
  let c2 = abs(cos(worldXY.x * 0.13 - worldXY.y * 0.19 + cos(worldXY.x * 0.08) * 1.9));
  let crack = (1.0 - smoothstep(0.0, 0.065, min(c1, c2))) * iceMask;
  let sheen = iceMask * (0.45 + 0.55 * (0.5 + 0.5 * sin(worldXY.x * 0.8 + worldXY.y * 0.7 + time * 0.15)));
  return vec3f(iceMask, crack, sheen);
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
  float chop = clamp(0.68 + wLen * 0.042, 0.65, 1.55);
  float spd = clamp(0.88 + wLen * 0.025, 0.85, 1.45);
  float p1 = dot(worldXY, wDir) * 0.14 - time * 2.15 * spd;
  float p2 = dot(worldXY, normalize(wDir * 0.72 + wPerp * 0.69)) * 0.27 - time * 3.10 * spd;
  float p3 = dot(worldXY, normalize(wDir * 0.64 - wPerp * 0.77)) * 0.46 - time * 4.35 * spd;
  float p4 = dot(worldXY, normalize(-wDir * 0.35 + wPerp * 0.94)) * 0.82 - time * 5.80 * spd;
  float p5 = dot(worldXY, normalize(wDir * 0.48 + wPerp * 0.88)) * 1.48 - time * 7.45 * spd;
  float s1 = cos(p1) * 0.16;
  float s2 = cos(p2) * 0.11;
  float s3 = cos(p3) * 0.07;
  float s4 = cos(p4) * 0.04;
  float s5 = cos(p5) * 0.026 * clamp((chop - 0.65) * 1.4, 0.2, 1.0);
  vec2 slope = wDir * (s1 + s2 * 0.72 + s3 * 0.64 - s4 * 0.35 + s5 * 0.48)
             + wPerp * (s2 * 0.69 - s3 * 0.77 + s4 * 0.94 + s5 * 0.88);
  return slope * chop;
}

vec3 rtWaterBeerLambert(vec3 baseTint, float depth, float sunUp, float sunVis) {
  float d = max(depth, 0.0);
  vec3 extinct = exp(-vec3(0.24, 0.075, 0.042) * d);
  vec3 shallowCol = max(baseTint, vec3(0.06, 0.24, 0.28)) * vec3(0.32, 0.76, 0.84);
  vec3 deepCol = max(baseTint, vec3(0.02, 0.06, 0.11)) * vec3(0.08, 0.22, 0.34);
  float lit = (0.24 + 0.76 * clamp(sunUp, 0.0, 1.0)) * mix(0.38, 1.0, sunVis);
  return mix(deepCol, shallowCol, extinct) * lit;
}

vec2 rtWaterShoreShoaling(vec2 worldXY, float shoreDist, float depth, float time, vec2 windXY) {
  float wLen = length(windXY);
  vec2 wDir = wLen > 0.05 ? windXY / wLen : vec2(0.82, 0.57);
  float shallowMask = (1.0 - smoothstep(0.6, 8.5, shoreDist)) * (1.0 - smoothstep(0.5, 4.2, depth));
  if (shallowMask <= 0.004) return vec2(0.0);
  float phase = shoreDist * 0.92 - time * (1.55 + clamp(wLen * 0.04, 0.0, 0.85)) + dot(worldXY, wDir) * 0.032;
  float surge = 0.5 + 0.5 * sin(phase);
  float crest = pow(surge, 3.2) * shallowMask;
  float lace = 0.55 + 0.45 * sin(worldXY.x * 0.31 - worldXY.y * 0.27 + time * 1.15);
  float runupFoam = clamp(crest * lace * (0.78 + 0.32 * clamp(wLen * 0.05, 0.0, 1.0)), 0.0, 1.0);
  float steep = clamp(cos(phase) * shallowMask * 0.45, -0.5, 0.5);
  return vec2(runupFoam, steep);
}

float rtWaterObstacleFoam(vec2 worldXY, float shoreDist, float depth, float time, vec2 windXY) {
  float edgeBand = smoothstep(0.15, 1.8, shoreDist) * (1.0 - smoothstep(1.8, 6.2, shoreDist)) * (1.0 - smoothstep(0.4, 3.6, depth));
  if (edgeBand <= 0.004) return 0.0;
  float wLen = length(windXY);
  vec2 flowDir = wLen > 0.05 ? windXY / wLen : vec2(0.76, 0.65);
  vec2 flowPerp = vec2(-flowDir.y, flowDir.x);
  float u = dot(worldXY, flowDir) * 0.28 - time * 1.45;
  float v = dot(worldXY, flowPerp) * 0.36;
  float eddy = sin(u + sin(v * 1.7 + time * 0.8) * 1.4) * cos(v - cos(u * 0.9) * 1.1);
  float wake = smoothstep(0.18, 0.82, eddy * 0.5 + 0.5);
  return clamp(edgeBand * wake * 0.65, 0.0, 0.85);
}

vec2 rtWaterSnellCaustics(vec2 worldXY, float depth, vec3 sunDir, vec2 ripple, float time, float viewCos) {
  float cosV = clamp(abs(viewCos), 0.0, 1.0);
  float snell = smoothstep(0.28, 0.78, cosV);
  float depthFade = smoothstep(0.22, 1.35, depth) * (1.0 - smoothstep(4.5, 13.5, depth));
  if (depthFade <= 0.004 || sunDir.z <= 0.06) return vec2(snell, 0.0);
  vec2 bedXY = worldXY - sunDir.xy * (depth / max(0.35, sunDir.z)) + ripple * 3.8;
  float a = sin(bedXY.x * 0.24 + time * 1.25 + sin(bedXY.y * 0.19 - time * 0.92) * 1.5);
  float b = cos(bedXY.y * 0.27 - time * 1.08 + cos(bedXY.x * 0.21 + time * 0.78) * 1.4);
  float focus = pow(clamp(1.0 - abs(a * b), 0.0, 1.0), 5.0);
  float caustic = focus * depthFade * snell * exp(-depth * 0.12) * clamp(sunDir.z * 1.4, 0.0, 1.0);
  return vec2(snell, clamp(caustic, 0.0, 1.0));
}

vec3 rtWaterPolarIceCrust(vec2 worldXY, float shoreDist, float frostAmt, float time) {
  float frost = clamp(frostAmt, 0.0, 1.0);
  if (frost <= 0.15) return vec3(0.0);
  float edgeBias = 1.0 - smoothstep(1.5, 22.0, shoreDist);
  float sheetNoise = 0.5 + 0.5 * sin(worldXY.x * 0.055 + sin(worldXY.y * 0.048) * 1.8) * cos(worldXY.y * 0.052 - worldXY.x * 0.031);
  float iceMask = clamp(smoothstep(0.24, 0.72, frost * 0.82 + edgeBias * 0.34 + (sheetNoise - 0.5) * 0.28), 0.0, 1.0);
  float c1 = abs(sin(worldXY.x * 0.17 + worldXY.y * 0.11 + sin(worldXY.y * 0.09) * 2.1));
  float c2 = abs(cos(worldXY.x * 0.13 - worldXY.y * 0.19 + cos(worldXY.x * 0.08) * 1.9));
  float crack = (1.0 - smoothstep(0.0, 0.065, min(c1, c2))) * iceMask;
  float sheen = iceMask * (0.45 + 0.55 * (0.5 + 0.5 * sin(worldXY.x * 0.8 + worldXY.y * 0.7 + time * 0.15)));
  return vec3(iceMask, crack, sheen);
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
