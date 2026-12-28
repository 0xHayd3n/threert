// Engine-native 3D Volumetric Parallax Space Nebulas & Photoreal Orbital Planets
// for three-rattle (3RT). Pure WGSL + GLSL shader libraries; zero runtime allocations.
// Upgrades painted 2006 nebula cards into depth-layered 3D Curl-FBM + Worley clouds with
// dark molecular absorption dust lanes, embedded star-nursery knots, soft grazing-edge
// polygon dissolve, and live combat blast/bolt internal cloud illumination.

/**
 * 3D Volumetric Parallax Space Nebula shader library (WGSL or GLSL).
 * Evaluates 5 view-aligned parallax steps inside the nebula cloud slab using
 * 3D domain-warped FBM gas + dark molecular absorption lanes + internal hot filaments.
 */
export function volumetricNebulaShader(wg) {
  if (wg) {
    return /* wgsl */ `
fn rtNebHash3(pIn: vec3f) -> f32 {
  var p = fract(pIn * 0.1031);
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
}
fn rtNebNoise3(p: vec3f) -> f32 {
  let i = floor(p);
  var f = fract(p);
  f = f * f * (vec3f(3.0) - 2.0 * f);
  let n00 = mix(rtNebHash3(i), rtNebHash3(i + vec3f(1.0, 0.0, 0.0)), f.x);
  let n10 = mix(rtNebHash3(i + vec3f(0.0, 1.0, 0.0)), rtNebHash3(i + vec3f(1.0, 1.0, 0.0)), f.x);
  let n01 = mix(rtNebHash3(i + vec3f(0.0, 0.0, 1.0)), rtNebHash3(i + vec3f(1.0, 0.0, 1.0)), f.x);
  let n11 = mix(rtNebHash3(i + vec3f(0.0, 1.0, 1.0)), rtNebHash3(i + vec3f(1.0, 1.0, 1.0)), f.x);
  return mix(mix(n00, n10, f.y), mix(n01, n11, f.y), f.z);
}
fn rtNebFbm3(p0: vec3f) -> f32 {
  var p = p0;
  var s = 0.0;
  s += 0.54 * rtNebNoise3(p); p = p * 2.04 + vec3f(7.3, -4.1, 5.7);
  s += 0.29 * rtNebNoise3(p); p = p * 2.02 + vec3f(-5.1, 8.2, -3.4);
  s += 0.17 * rtNebNoise3(p);
  return s;
}
fn rtEvalVolumetricNebula(
  worldPos: vec3f,
  worldNormal: vec3f,
  camPos: vec3f,
  baseRgb: vec3f,
  shade: vec3f,
  time: f32,
  combatGlow: vec3f
) -> vec3f {
  let viewVec = worldPos - camPos;
  let camDist = max(length(viewVec), 1.0);
  let viewDir = viewVec / camDist;
  let nLen = length(worldNormal);
  let nrm = select(vec3f(0.0, 0.0, 1.0), worldNormal / nLen, nLen > 0.001);
  // Soft grazing-angle & close fly-through dissolve kills flat 2006 nebula sheet edges when ships fly inside!
  let edgeSoft = smoothstep(0.04, 0.34, abs(dot(nrm, -viewDir))) * smoothstep(26.0, 145.0, camDist);
  let srcPeak = max(baseRgb.r, max(baseRgb.g, baseRgb.b));
  let srcMask = smoothstep(0.0, 0.22, srcPeak);

  // P13: 7-slice self-shadowing 3D volumetric ray-parallax through curl-warped nebula gas clouds
  let drift = vec3f(time * 0.006, -time * 0.004, time * 0.003);
  let baseCoord = worldPos * 0.00115 + drift;
  let stepVec = viewDir * 0.135;
  let lightDir = normalize(vec3f(0.45, 0.32, 0.83));
  var accColor = vec3f(0.0);
  var trans = 1.0;
  for (var s: i32 = 0; s < 7; s = s + 1) {
    let k = (f32(s) - 3.0);
    let q = baseCoord + stepVec * k;
    let warp = vec3f(rtNebNoise3(q * 0.72 + vec3f(2.1, -1.7, 3.4)), rtNebNoise3(q * 0.72 + vec3f(-3.3, 4.1, 1.2)), rtNebNoise3(q * 0.72 + vec3f(1.5, 2.7, -4.3))) - vec3f(0.5);
    let gas = rtNebFbm3(q + warp * 0.96);
    let ridge = clamp(1.0 - abs(gas * 2.0 - 1.0), 0.0, 1.0);
    let filament = ridge * ridge * ridge * sqrt(max(ridge, 0.0001));
    // Directional self-shadowing tap along primary illumination axis for sculptural 3D pillar relief
    let shGas = rtNebFbm3(q + warp * 0.65 + lightDir * 0.24);
    let selfLit = mix(0.42, 1.28, clamp(1.0 - smoothstep(0.28, 0.84, shGas) * 0.78, 0.0, 1.0));
    // Dark foreground molecular dust lane absorbs light from rear gas slices
    let dustLane = smoothstep(0.49, 0.79, rtNebFbm3(q * 1.48 + vec3f(13.1, -9.4, 6.2))) * (0.45 + 0.55 * step(0.0, -k));
    let sliceDensity = clamp((smoothstep(0.22, 0.84, gas) * 0.62 + filament * 0.62) * (1.0 - 0.72 * dustLane), 0.0, 1.0);
    // Keep filament luminance strictly proportional to authored baseRgb/srcPeak so dark cloud holes never clip!
    let hotCore = mix(baseRgb, vec3f(1.0, 0.94, 0.86) * srcPeak, 0.46);
    let sliceTint = mix(baseRgb * (0.56 + 0.74 * gas), hotCore * 1.44, filament * 0.62) * selfLit;
    let depthWeight = 1.0 - abs(k) * 0.135;
    accColor += sliceTint * (sliceDensity * depthWeight * 0.30 * trans);
    trans *= clamp(1.0 - dustLane * 0.34 - sliceDensity * 0.13, 0.14, 1.0);
  }
  // Subtle embedded bright star-nursery pinpoints twinkling deep inside the gas pillars
  let cell = floor(worldPos * 0.0085);
  let rnd = rtNebHash3(cell);
  let knot = step(0.968, rnd) * exp(-dot(fract(worldPos * 0.0085) - vec3f(0.5), fract(worldPos * 0.0085) - vec3f(0.5)) * 42.0);
  let nursery = mix(baseRgb, vec3f(1.0, 0.96, 0.90) * srcPeak, 0.72) * knot * srcMask * 1.30;
  // Blend volumetric 3D structure with authored map palette and strong live combat/engine light scatter
  let litCloud = max(vec3f(0.0), (accColor * srcMask * 1.12 + baseRgb * (0.30 * trans) + nursery) * (vec3f(1.0) + combatGlow * 1.85));
  return max(vec3f(0.0), litCloud * shade * edgeSoft);
}
`;
  }
  return /* glsl */ `
float rtNebHash3(vec3 pIn) {
  vec3 p = fract(pIn * 0.1031);
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
}
float rtNebNoise3(vec3 p) {
  vec3 i = floor(p);
  vec3 f = fract(p);
  f = f * f * (vec3(3.0) - 2.0 * f);
  float n00 = mix(rtNebHash3(i), rtNebHash3(i + vec3(1.0, 0.0, 0.0)), f.x);
  float n10 = mix(rtNebHash3(i + vec3(0.0, 1.0, 0.0)), rtNebHash3(i + vec3(1.0, 1.0, 0.0)), f.x);
  float n01 = mix(rtNebHash3(i + vec3(0.0, 0.0, 1.0)), rtNebHash3(i + vec3(1.0, 0.0, 1.0)), f.x);
  float n11 = mix(rtNebHash3(i + vec3(0.0, 1.0, 1.0)), rtNebHash3(i + vec3(1.0, 1.0, 1.0)), f.x);
  return mix(mix(n00, n10, f.y), mix(n01, n11, f.y), f.z);
}
float rtNebFbm3(vec3 p0) {
  vec3 p = p0;
  float s = 0.0;
  s += 0.54 * rtNebNoise3(p); p = p * 2.04 + vec3(7.3, -4.1, 5.7);
  s += 0.29 * rtNebNoise3(p); p = p * 2.02 + vec3(-5.1, 8.2, -3.4);
  s += 0.17 * rtNebNoise3(p);
  return s;
}
vec3 rtEvalVolumetricNebula(
  vec3 worldPos,
  vec3 worldNormal,
  vec3 camPos,
  vec3 baseRgb,
  vec3 shade,
  float time,
  vec3 combatGlow
) {
  vec3 viewVec = worldPos - camPos;
  float camDist = max(length(viewVec), 1.0);
  vec3 viewDir = viewVec / camDist;
  float nLen = length(worldNormal);
  vec3 nrm = nLen > 0.001 ? worldNormal / nLen : vec3(0.0, 0.0, 1.0);
  float edgeSoft = smoothstep(0.04, 0.34, abs(dot(nrm, -viewDir))) * smoothstep(26.0, 145.0, camDist);
  float srcPeak = max(baseRgb.r, max(baseRgb.g, baseRgb.b));
  float srcMask = smoothstep(0.0, 0.22, srcPeak);

  vec3 drift = vec3(time * 0.006, -time * 0.004, time * 0.003);
  vec3 baseCoord = worldPos * 0.00115 + drift;
  vec3 stepVec = viewDir * 0.135;
  vec3 lightDir = normalize(vec3(0.45, 0.32, 0.83));
  vec3 accColor = vec3(0.0);
  float trans = 1.0;
  for (int s = 0; s < 7; s++) {
    float k = float(s) - 3.0;
    vec3 q = baseCoord + stepVec * k;
    vec3 warp = vec3(rtNebNoise3(q * 0.72 + vec3(2.1, -1.7, 3.4)), rtNebNoise3(q * 0.72 + vec3(-3.3, 4.1, 1.2)), rtNebNoise3(q * 0.72 + vec3(1.5, 2.7, -4.3))) - vec3(0.5);
    float gas = rtNebFbm3(q + warp * 0.96);
    float ridge = clamp(1.0 - abs(gas * 2.0 - 1.0), 0.0, 1.0);
    float filament = ridge * ridge * ridge * sqrt(max(ridge, 0.0001));
    float shGas = rtNebFbm3(q + warp * 0.65 + lightDir * 0.24);
    float selfLit = mix(0.42, 1.28, clamp(1.0 - smoothstep(0.28, 0.84, shGas) * 0.78, 0.0, 1.0));
    float dustLane = smoothstep(0.49, 0.79, rtNebFbm3(q * 1.48 + vec3(13.1, -9.4, 6.2))) * (0.45 + 0.55 * step(0.0, -k));
    float sliceDensity = clamp((smoothstep(0.22, 0.84, gas) * 0.62 + filament * 0.62) * (1.0 - 0.72 * dustLane), 0.0, 1.0);
    vec3 hotCore = mix(baseRgb, vec3(1.0, 0.94, 0.86) * srcPeak, 0.46);
    vec3 sliceTint = mix(baseRgb * (0.56 + 0.74 * gas), hotCore * 1.44, filament * 0.62) * selfLit;
    float depthWeight = 1.0 - abs(k) * 0.135;
    accColor += sliceTint * (sliceDensity * depthWeight * 0.30 * trans);
    trans *= clamp(1.0 - dustLane * 0.34 - sliceDensity * 0.13, 0.14, 1.0);
  }
  vec3 cell = floor(worldPos * 0.0085);
  float rnd = rtNebHash3(cell);
  vec3 fCell = fract(worldPos * 0.0085) - vec3(0.5);
  float knot = step(0.968, rnd) * exp(-dot(fCell, fCell) * 42.0);
  vec3 nursery = mix(baseRgb, vec3(1.0, 0.96, 0.90) * srcPeak, 0.72) * knot * srcMask * 1.30;
  vec3 litCloud = max(vec3(0.0), (accColor * srcMask * 1.12 + baseRgb * (0.30 * trans) + nursery) * (vec3(1.0) + combatGlow * 1.85));
  return max(vec3(0.0), litCloud * shade * edgeSoft);
}
`;
}

/**
 * Photoreal Orbital Planet Surface + Cloud Shadow + Ocean Specular + Night-Side City Lights
 * + Rayleigh/Mie Atmospheric Limb Scattering (GLSL helper for three-rattle orbital sky compiler).
 */
export function photorealPlanetGLSL() {
  return /* glsl */ `
float rtPlanetFbm(vec3 pIn) {
  vec3 p = pIn;
  float s = 0.0;
  s += 0.52 * rtSkyNoise3(p); p = p * 2.05 + vec3(4.1, -3.2, 6.7);
  s += 0.28 * rtSkyNoise3(p); p = p * 2.03 + vec3(-5.7, 7.1, -2.3);
  s += 0.14 * rtSkyNoise3(p); p = p * 2.04 + vec3(2.9, 5.4, 3.8);
  s += 0.06 * rtSkyNoise3(p);
  return s;
}

vec3 rtEvalPhotorealPlanet(vec3 n, vec3 viewDir, vec3 sunDir, float spin, float miss) {
  float cs = cos(spin);
  float sn = sin(spin);
  vec3 sp = vec3(n.x * cs - n.y * sn, n.x * sn + n.y * cs, n.z);
  float lat = abs(sp.z);

  // Multi-octave continental plate & mountain topography
  float warp = rtPlanetFbm(sp * 2.4 + vec3(1.7, -2.3, 0.8));
  float elev = rtPlanetFbm(sp * 3.8 + vec3(warp * 1.15));
  float detail = rtSkyNoise3(sp * 24.0);
  float landMask = smoothstep(0.47, 0.54, elev);
  float polarIce = smoothstep(0.76, 0.91, lat + (elev - 0.5) * 0.22);

  // Physically rich planetary biome palette (deep sapphire ocean, emerald/ochre continents, polar ice)
  vec3 deepOcean = vec3(0.018, 0.065, 0.145);
  vec3 shallowSea = vec3(0.045, 0.195, 0.265);
  vec3 oceanCol = mix(deepOcean, shallowSea, smoothstep(0.35, 0.49, elev));
  vec3 lowlands = mix(vec3(0.095, 0.185, 0.092), vec3(0.32, 0.27, 0.17), smoothstep(0.28, 0.68, warp));
  vec3 mountains = mix(vec3(0.26, 0.23, 0.20), vec3(0.74, 0.77, 0.80), smoothstep(0.70, 0.86, elev));
  vec3 landCol = mix(lowlands, mountains, smoothstep(0.60, 0.78, elev)) * (0.86 + 0.28 * detail);
  vec3 surfCol = mix(mix(oceanCol, landCol, landMask), vec3(0.84, 0.89, 0.94), polarIce);

  // Swirled atmospheric cloud deck + directional cloud shadow projected onto surface
  vec3 cCoord = sp * vec3(4.6, 4.6, 7.2) + vec3(warp * 1.45, -warp * 1.1, spin * 0.35);
  float c1 = rtPlanetFbm(cCoord);
  float c2 = rtPlanetFbm(cCoord * 2.15 + vec3(5.2, -3.8, 2.4));
  float clouds = smoothstep(0.46, 0.78, c1 * 0.66 + c2 * 0.34);
  vec3 sCoord = (sp + sunDir * 0.018) * vec3(4.6, 4.6, 7.2) + vec3(warp * 1.45, -warp * 1.1, spin * 0.35);
  float cloudShad = smoothstep(0.46, 0.78, rtPlanetFbm(sCoord) * 0.72 + c2 * 0.28);

  // Sun terminator, sunset Rayleigh amber shift, and specular ocean glint
  float ndl = dot(n, sunDir);
  float day = smoothstep(-0.12, 0.18, ndl);
  float directSun = max(0.0, ndl);
  float terminator = exp(-pow((ndl + 0.02) * 7.5, 2.0));
  vec3 sunTint = mix(vec3(1.0, 0.97, 0.92), vec3(1.0, 0.44, 0.16), terminator * 0.78);
  vec3 halfV = normalize(sunDir - viewDir);
  float oceanSpec = pow(max(0.0001, dot(n, halfV)), 56.0) * (1.0 - landMask) * (1.0 - polarIce) * (1.0 - clouds * 0.92) * directSun;

  vec3 surfaceLit = surfCol * (0.014 + 1.38 * directSun * sunTint * (1.0 - 0.58 * cloudShad)) + vec3(1.0, 0.92, 0.78) * (oceanSpec * 0.85);
  vec3 cloudLit = vec3(0.88, 0.92, 0.97) * (0.016 + 1.28 * pow(max(0.0001, ndl + 0.06), 0.92) * sunTint);
  vec3 col = mix(surfaceLit, cloudLit, clouds * 0.86);

  // Warm nocturnal city-light constellations glowing across dark continental lowlands
  float nightMask = (1.0 - day) * landMask * (1.0 - polarIce) * (1.0 - clouds * 0.78);
  if (nightMask > 0.01) {
    float cityCluster = smoothstep(0.56, 0.78, rtSkyNoise3(sp * 14.0 + vec3(2.3))) * smoothstep(0.48, 0.84, rtSkyNoise3(sp * 58.0));
    col += vec3(1.0, 0.74, 0.36) * (cityCluster * nightMask * 0.65);
  }

  // Physical Rayleigh/Mie blue-gold atmospheric limb halo
  float limb = pow(clamp(miss, 0.0001, 1.0), 6.2);
  float limbOuter = pow(clamp(miss, 0.0001, 1.0), 14.0);
  float sunWrap = smoothstep(-0.26, 0.36, ndl);
  vec3 atmoCol = mix(vec3(0.24, 0.52, 1.0), vec3(1.0, 0.58, 0.28), terminator * 0.55);
  col += atmoCol * (limb * 0.42 + limbOuter * 0.78) * sunWrap;
  return col;
}
`;
}
