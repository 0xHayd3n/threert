// Engine-native color science, true AgX filmic display transform, split-sum GGX IBL,
// and universal legacy-to-PBR material synthesis helpers for three-rattle (WGSL & GLSL).
// Pure shader-library + CPU reference math; zero runtime state or shim export overhead.

// Troy Sobotka's AgX Rec.709 inset/outset matrices + 6th-order sigmoid approximation
// (Benjamin Wrensch / Filament / Blender 4.0) with configurable Punchy look.
// Preserves hue integrity under extreme HDR blasts, laser bolts, explosions and bright
// sunlight while keeping desert ochre, lush foliage and deep space rich and crisp.
export function agxTonemapWGSL({ punchy = true } = {}) {
  return /* wgsl */ `
fn agxDefaultContrastApprox(x: vec3f) -> vec3f {
  let x2 = x * x;
  let x4 = x2 * x2;
  return 15.5 * x4 * x2
       - 40.14 * x4 * x
       + 31.96 * x4
       - 6.868 * x2 * x
       + 0.4298 * x2
       + 0.1191 * x
       - 0.00232;
}

fn agxTransform(val: vec3f) -> vec3f {
  // Rec.709 linear -> AgX compressed working primaries (column-major WGSL mat3x3f)
  let inset = mat3x3f(
    vec3f(0.842479062253094,  0.0423282422610123, 0.0423756549057051),
    vec3f(0.0784335999999992, 0.878468636469772,  0.0784336),
    vec3f(0.0792237451477643, 0.0791661274605434, 0.879142973793104)
  );
  let minEv = -12.47393;
  let maxEv = 4.026069;
  var v = max(inset * max(val, vec3f(0.0)), vec3f(1e-8));
  v = clamp(log2(v), vec3f(minEv), vec3f(maxEv));
  v = (v - minEv) / (maxEv - minEv);
  return agxDefaultContrastApprox(v);
}

fn agxEotf(val: vec3f) -> vec3f {
  // AgX working primaries -> Rec.709 display-referred linear
  let outset = mat3x3f(
    vec3f( 1.19687900512017,   -0.0528968517574562, -0.0529716355144438),
    vec3f(-0.0980208811401368,  1.15190312990417,   -0.0980434501171241),
    vec3f(-0.0990297440797205, -0.0989611768448433,  1.15107367264116)
  );
  let mapped = clamp(outset * val, vec3f(0.0), vec3f(1.0));
  return pow(mapped, vec3f(2.2));
}

fn agxLookPunchy(val: vec3f, punch: f32) -> vec3f {
  let luma = dot(val, vec3f(0.2126, 0.7152, 0.0722));
  // Filmic ASC-CDL Punchy look: velvety deep shadow contrast, rich midtone chroma,
  // and clean neutral highlight rolloff for bright explosions, lasers & snow.
  let power = mix(vec3f(1.0), vec3f(1.17), punch);
  let sat = mix(1.0, 1.15, punch);
  let graded = pow(max(val, vec3f(0.0)), power);
  let gLuma = dot(graded, vec3f(0.2126, 0.7152, 0.0722));
  let hiProtect = 1.0 - 0.58 * smoothstep(0.66, 0.98, luma);
  return clamp(mix(vec3f(gLuma), graded, mix(1.0, sat, hiProtect)), vec3f(0.0), vec3f(1.0));
}

fn agxTonemapLinear(linearRgb: vec3f, amount: f32) -> vec3f {
  let src = max(linearRgb, vec3f(0.0));
  let encoded = agxTransform(src);
  let looked = ${punchy ? 'agxLookPunchy(encoded, clamp(amount, 0.0, 1.0))' : 'encoded'};
  let mapped = agxEotf(looked);
  // Smooth blend when amount < 1 so legacy SDR calibration or partial grading stays seamless.
  let fallback = src / (vec3f(1.0) + max(src.r, max(src.g, src.b)) * 0.25);
  return max(mix(fallback, mapped, clamp(amount, 0.0, 1.0)), vec3f(0.0));
}
`;
}

export function agxTonemapGLSL({ punchy = true } = {}) {
  return /* glsl */ `
vec3 agxDefaultContrastApprox(vec3 x) {
  vec3 x2 = x * x;
  vec3 x4 = x2 * x2;
  return 15.5 * x4 * x2
       - 40.14 * x4 * x
       + 31.96 * x4
       - 6.868 * x2 * x
       + 0.4298 * x2
       + 0.1191 * x
       - 0.00232;
}

vec3 agxTransform(vec3 val) {
  mat3 inset = mat3(
    vec3(0.842479062253094,  0.0423282422610123, 0.0423756549057051),
    vec3(0.0784335999999992, 0.878468636469772,  0.0784336),
    vec3(0.0792237451477643, 0.0791661274605434, 0.879142973793104)
  );
  float minEv = -12.47393;
  float maxEv = 4.026069;
  vec3 v = max(inset * max(val, vec3(0.0)), vec3(1e-8));
  v = clamp(log2(v), vec3(minEv), vec3(maxEv));
  v = (v - minEv) / (maxEv - minEv);
  return agxDefaultContrastApprox(v);
}

vec3 agxEotf(vec3 val) {
  mat3 outset = mat3(
    vec3( 1.19687900512017,   -0.0528968517574562, -0.0529716355144438),
    vec3(-0.0980208811401368,  1.15190312990417,   -0.0980434501171241),
    vec3(-0.0990297440797205, -0.0989611768448433,  1.15107367264116)
  );
  vec3 mapped = clamp(outset * val, vec3(0.0), vec3(1.0));
  return pow(mapped, vec3(2.2));
}

vec3 agxLookPunchy(vec3 val, float punch) {
  float luma = dot(val, vec3(0.2126, 0.7152, 0.0722));
  vec3 power = mix(vec3(1.0), vec3(1.17), punch);
  float sat = mix(1.0, 1.15, punch);
  vec3 graded = pow(max(val, vec3(0.0)), power);
  float gLuma = dot(graded, vec3(0.2126, 0.7152, 0.0722));
  float hiProtect = 1.0 - 0.58 * smoothstep(0.66, 0.98, luma);
  return clamp(mix(vec3(gLuma), graded, mix(1.0, sat, hiProtect)), vec3(0.0), vec3(1.0));
}

vec3 agxTonemapLinear(vec3 linearRgb, float amount) {
  vec3 src = max(linearRgb, vec3(0.0));
  vec3 encoded = agxTransform(src);
  vec3 looked = ${punchy ? 'agxLookPunchy(encoded, clamp(amount, 0.0, 1.0))' : 'encoded'};
  vec3 mapped = agxEotf(looked);
  vec3 fallback = src / (vec3(1.0) + max(src.r, max(src.g, src.b)) * 0.25);
  return max(mix(fallback, mapped, clamp(amount, 0.0, 1.0)), vec3(0.0));
}
`;
}

// Split-sum GGX IBL with Fdez-Aguera multi-scatter energy compensation (WGSL).
// Expects prefiltered env radiance and a 2D BRDF LUT (r=scale, g=bias) sampled at (ndotv, roughness).
export const PBR_IBL_WGSL = /* wgsl */ `
fn evalSplitSumSpecularIbl(
  prefilteredEnv: vec3f,
  brdfLut: vec2f,
  f0: vec3f,
  roughness: f32
) -> vec3f {
  // Fdez-Aguera multi-scattering compensation recovers lost grazing/rough metallic energy
  // compared to naive single-scatter F0 * scale + bias.
  let fssEss = f0 * brdfLut.x + vec3f(brdfLut.y);
  let ess = brdfLut.x + brdfLut.y;
  let ems = max(0.0, 1.0 - ess);
  let fAvg = f0 + (vec3f(1.0) - f0) / 21.0;
  let fms = fssEss * fAvg / max(vec3f(1e-4), vec3f(1.0) - ems * fAvg);
  let energyGain = mix(vec3f(1.0), vec3f(1.0) + fms * ems, smoothstep(0.18, 0.85, roughness));
  return prefilteredEnv * fssEss * energyGain;
}

// Dual-lobe backlit foliage subsurface translucency (thin-leaf wrap + forward view-sun transmission).
fn evalFoliageTranslucency(
  normal: vec3f,
  viewDir: vec3f,
  sunDir: vec3f,
  sunColor: vec3f,
  albedo: vec3f,
  sunVis: f32,
  thickness: f32
) -> vec3f {
  let lt = normalize(sunDir + normal * 0.34);
  let fwd = clamp(dot(viewDir, -lt), 0.0, 1.0);
  let sharp = pow(fwd, 4.0) * 1.28;
  let broad = pow(fwd, 1.5) * 0.44;
  let wrap = max(0.0, dot(-normal, sunDir) * 0.65 + 0.35);
  let rim = pow(clamp(1.0 - abs(dot(normal, viewDir)), 0.0, 1.0), 2.4) * pow(max(0.0, dot(-viewDir, sunDir)), 1.6) * 0.52;
  // Chlorophyll shift biases transmitted light gently toward warm sunlit emerald-gold without neon clipping.
  let leafTransmit = albedo * vec3f(1.18, 1.28, 0.70);
  let scatter = (wrap * (0.24 + 0.76 * (sharp + broad)) + rim) * clamp(1.0 - thickness, 0.15, 1.0);
  return sunColor * leafTransmit * (scatter * sunVis * 0.56);
}

// Fast analytic micro-panel & surface-wear normal/roughness synthesis for legacy 2006 assets
// that lack dedicated roughness/metallic/cavity maps.
fn deriveLegacyPbrMicro(worldPos: vec3f, baseAlbedo: vec3f, legacyGloss: f32) -> vec3f {
  let luma = dot(baseAlbedo, vec3f(0.2126, 0.7152, 0.0722));
  let peak = max(baseAlbedo.r, max(baseAlbedo.g, baseAlbedo.b));
  let mn = min(baseAlbedo.r, min(baseAlbedo.g, baseAlbedo.b));
  let sat = (peak - mn) / max(peak, 0.001);
  // High-gloss low-saturation pixels on vehicles/hulls infer subtle bare/painted durasteel metallicness.
  let inferredMetal = clamp((1.0 - smoothstep(0.14, 0.36, sat)) * smoothstep(0.42, 0.84, legacyGloss) * smoothstep(0.08, 0.42, luma) * 0.64, 0.0, 0.68);
  let inferredRough = clamp(mix(0.82, 0.22, legacyGloss), 0.12, 0.96);
  let panelHash = fract(sin(dot(floor(worldPos * 0.65), vec3f(12.9898, 78.233, 37.719))) * 43758.5453);
  let microRough = clamp(inferredRough + (panelHash - 0.5) * 0.06, 0.10, 0.96);
  return vec3f(microRough, inferredMetal, 0.92 + 0.08 * panelHash);
}

// Physically distinguishes glossy molded ABS plastoid / painted composite armor (e.g., Stormtrooper
// helmets & breastplates) from matte cloth, leather, fur, and skin on skinned infantry meshes.
// Returns vec3f(roughness, f0Scalar, specIblBoost).
fn deriveArmoredInfantryPbr(baseAlbedo: vec3f, legacyGloss: f32) -> vec3f {
  let luma = dot(baseAlbedo, vec3f(0.2126, 0.7152, 0.0722));
  let peak = max(baseAlbedo.r, max(baseAlbedo.g, baseAlbedo.b));
  let mn = min(baseAlbedo.r, min(baseAlbedo.g, baseAlbedo.b));
  let sat = (peak - mn) / max(peak, 0.001);
  // Bright clean low-saturation surfaces (white/light plastoid) or high authored gloss read as
  // glossy molded ABS armor; darker/warmer cloth, leather, skin & fur remain naturally matte.
  let whiteArmor = smoothstep(0.24, 0.58, luma) * (1.0 - smoothstep(0.14, 0.38, sat));
  let glossArmor = smoothstep(0.48, 0.85, legacyGloss) * smoothstep(0.10, 0.32, luma);
  let armorMask = clamp(max(whiteArmor, glossArmor * 0.85), 0.0, 1.0);
  let clothRough = mix(0.92, 0.64, legacyGloss);
  let armorRough = mix(0.36, 0.20, clamp(legacyGloss * 0.65 + whiteArmor * 0.35, 0.0, 1.0));
  let rough = mix(clothRough, armorRough, armorMask);
  let f0s = mix(0.030, 0.052, armorMask);
  let iblBoost = mix(0.55, 1.28, armorMask);
  return vec3f(rough, f0s, iblBoost);
}

fn rtMicroHash21(pIn: vec2f) -> f32 {
  var p = fract(pIn * vec2f(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

fn rtMicroNoise2(p: vec2f) -> f32 {
  let i = floor(p);
  var f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(rtMicroHash21(i), rtMicroHash21(i + vec2f(1.0, 0.0)), f.x),
    mix(rtMicroHash21(i + vec2f(0.0, 1.0)), rtMicroHash21(i + vec2f(1.0, 1.0)), f.x),
    f.y
  );
}

// Evaluates 2D beveled durasteel armor plate height, seam AO, and per-plate tone.
// Returns vec3f(height, cavityAo, plateTone).
fn rtEvalPlatePlane(uv: vec2f, foot: vec2f) -> vec3f {
  let row = floor(uv.y);
  let staggered = vec2f(uv.x + fract(row * 0.37) * 1.35, uv.y);
  let id = floor(staggered);
  let f = fract(staggered);
  let tone = rtMicroHash21(id) - 0.5;

  // Smoothly anti-aliased beveled groove profile around each armor plate (zero shimmer).
  let fw = max(foot, vec2f(0.006));
  let wX = clamp(0.045 + fw.x * 1.35, 0.045, 0.28);
  let wY = clamp(0.045 + fw.y * 1.35, 0.045, 0.28);
  let gx = smoothstep(0.0, wX, f.x) * (1.0 - smoothstep(1.0 - wX, 1.0, f.x));
  let gy = smoothstep(0.0, wY, f.y) * (1.0 - smoothstep(1.0 - wY, 1.0, f.y));
  let plateH = min(gx, gy);
  let seam = 1.0 - plateH;

  // Secondary inset sub-panel groove + subtle chamfer bevel & corner fastener micro-pits (ILM hull greeble).
  let hasSub = step(0.38, rtMicroHash21(id + vec2f(17.1, 31.7)));
  let subDist = abs(f.x - 0.5);
  let subSeam = hasSub * (1.0 - smoothstep(0.010, 0.010 + wX * 0.85, subDist));
  let edgeWear = seam * smoothstep(0.08, 0.24, max(abs(f.x - 0.5), abs(f.y - 0.5)));
  let cornerDist = min(min(length(f - vec2f(0.10, 0.10)), length(f - vec2f(0.90, 0.10))), min(length(f - vec2f(0.10, 0.90)), length(f - vec2f(0.90, 0.90))));
  let rivet = (1.0 - smoothstep(0.025, 0.055, cornerDist)) * step(0.45, rtMicroHash21(id + vec2f(5.7, 11.3)));

  // Fine anisotropic brushed-durasteel grain + slight height step per plate.
  let grain = (rtMicroNoise2(staggered * vec2f(11.0, 3.0)) - 0.5) * 0.28 + (rtMicroNoise2(staggered * vec2f(24.0, 6.0)) - 0.5) * 0.12;
  let h = plateH * (0.76 + 0.14 * tone) - subSeam * 0.28 - rivet * 0.16 + grain * 0.09;
  let cavity = clamp(1.0 - seam * 0.30 - subSeam * 0.16 - rivet * 0.14, 0.62, 1.0);
  return vec3f(h, cavity, tone + grain * 0.18 + edgeWear * 0.12);
}

struct PhotorealMicroResult {
  normal: vec3f,
  cavityAo: f32,
  roughDelta: f32,
  albedoScale: f32,
}

// Rotation-invariant Mikkelsen screen-space height-gradient perturbation from precomputed derivatives.
fn rtPerturbFromGrad(nIn: vec3f, dPdx: vec3f, dPdy: vec3f, dHdx: f32, dHdy: f32, strength: f32) -> vec3f {
  let r1 = cross(dPdy, nIn);
  let r2 = cross(nIn, dPdx);
  let det = dot(dPdx, r1);
  if (abs(det) <= 1e-8 || strength <= 0.0001) { return nIn; }
  let surfGrad = sign(det) * (dHdx * r1 + dHdy * r2);
  let nPerturbed = normalize(abs(det) * nIn - clamp(strength, 0.0, 4.0) * surfGrad);
  // Guard against inverted normals on extreme grazing triangles.
  return select(nIn, nPerturbed, dot(nPerturbed, nIn) > 0.25);
}

// Rotation-invariant Mikkelsen screen-space height-gradient perturbation (uniform control flow).
fn rtPerturbFromHeight(nIn: vec3f, worldPos: vec3f, h: f32, strength: f32) -> vec3f {
  let dPdx = dpdx(worldPos);
  let dPdy = dpdy(worldPos);
  let dHdx = dpdx(h);
  let dHdy = dpdy(h);
  return rtPerturbFromGrad(nIn, dPdx, dPdy, dHdx, dHdy, strength);
}

// Object-space triplanar metal hull/armor micro-normal, seam cavity AO, and roughness tone.
// 100% locked to rotating/instanced meshes via object-space triplanar + Mikkelsen surfGrad.
// Derivative ops stay strictly in uniform control flow while distant & grazing planes skip ALU.
fn evalHullMicroDetail(objPos: vec3f, worldPos: vec3f, nIn: vec3f, panelScale: f32, strength: f32) -> PhotorealMicroResult {
  let p = objPos * panelScale;
  let fp = fwidth(p);
  let dPdx = dpdx(worldPos);
  let dPdy = dpdy(worldPos);
  let dOdx = dpdx(objPos);
  let dOdy = dpdy(objPos);
  let maxFp = max(fp.x, max(fp.y, fp.z));
  let fade = (1.0 - smoothstep(0.05, 0.24, maxFp)) * strength;
  var h = 0.0;
  var cavRaw = 1.0;
  var toneRaw = 0.0;
  if (fade > 0.005) {
    let objN = normalize(cross(dOdx, dOdy) + vec3f(1e-6, 1e-6, 1e-5));
    let wRaw = pow(max(abs(objN), vec3f(0.001)), vec3f(4.0));
    let w = wRaw / max(wRaw.x + wRaw.y + wRaw.z, 0.001);
    var acc = vec3f(0.0);
    var wSum = 0.0;
    if (w.x > 0.04) { acc += rtEvalPlatePlane(p.yz, fp.yz) * w.x; wSum += w.x; }
    if (w.y > 0.04) { acc += rtEvalPlatePlane(p.xz, fp.xz) * w.y; wSum += w.y; }
    if (w.z > 0.04) { acc += rtEvalPlatePlane(p.xy, fp.xy) * w.z; wSum += w.z; }
    let avg = acc / max(wSum, 0.001);
    h = avg.x * fade;
    cavRaw = avg.y;
    toneRaw = avg.z;
  }
  let dHdx = dpdx(h);
  let dHdy = dpdy(h);
  if (fade <= 0.005) { return PhotorealMicroResult(nIn, 1.0, 0.0, 1.0); }
  let nOut = rtPerturbFromGrad(nIn, dPdx, dPdy, dHdx, dHdy, 0.36 * fade);
  let cavity = mix(1.0, cavRaw, fade);
  let tone = toneRaw * fade;
  return PhotorealMicroResult(nOut, cavity, clamp(tone * 0.22 + (1.0 - cavity) * 0.28, -0.20, 0.28), clamp(1.0 + tone * 0.17, 0.82, 1.18));
}

fn rtRockHeight2(uv: vec2f) -> f32 {
  let a = rtMicroNoise2(uv);
  let b = rtMicroNoise2(uv * 2.35 + vec2f(7.3, -4.1));
  let c = rtMicroNoise2(uv * 5.60 + vec2f(-11.7, 9.2));
  let d = rtMicroNoise2(uv * 11.4 + vec2f(3.9, -8.3));
  let r1 = 1.0 - abs(a * 2.0 - 1.0);
  let r2 = 1.0 - abs(b * 2.0 - 1.0);
  // Stratified fracture cleavage + micro-crater pits
  let strata = 0.5 + 0.5 * sin(uv.y * 4.2 + a * 3.1 + b * 1.4);
  return r1 * r1 * 0.44 + r2 * r2 * 0.28 + strata * 0.14 + c * 0.09 + d * 0.05;
}

// Object-space triplanar fractured basalt/asteroid micro-relief (normal perturbation, crevice AO & mineral glint).
fn evalRockMicroDetail(objPos: vec3f, worldPos: vec3f, nIn: vec3f, rockScale: f32, strength: f32) -> PhotorealMicroResult {
  let p = objPos * rockScale;
  let fp = fwidth(p);
  let dPdx = dpdx(worldPos);
  let dPdy = dpdy(worldPos);
  let dOdx = dpdx(objPos);
  let dOdy = dpdy(objPos);
  let maxFp = max(fp.x, max(fp.y, fp.z));
  let fade = (1.0 - smoothstep(0.08, 0.42, maxFp)) * strength;
  var hAvg = 0.5;
  var hFade = 0.0;
  if (fade > 0.005) {
    let objN = normalize(cross(dOdx, dOdy) + vec3f(1e-6, 1e-6, 1e-5));
    let wRaw = pow(max(abs(objN), vec3f(0.001)), vec3f(4.0));
    let w = wRaw / max(wRaw.x + wRaw.y + wRaw.z, 0.001);
    var acc = 0.0;
    var wSum = 0.0;
    if (w.x > 0.04) { acc += rtRockHeight2(p.yz) * w.x; wSum += w.x; }
    if (w.y > 0.04) { acc += rtRockHeight2(p.xz) * w.y; wSum += w.y; }
    if (w.z > 0.04) { acc += rtRockHeight2(p.xy) * w.z; wSum += w.z; }
    hAvg = acc / max(wSum, 0.001);
    hFade = hAvg * fade;
  }
  let dHdx = dpdx(hFade);
  let dHdy = dpdy(hFade);
  if (fade <= 0.005) { return PhotorealMicroResult(nIn, 1.0, 0.0, 1.0); }
  let nOut = rtPerturbFromGrad(nIn, dPdx, dPdy, dHdx, dHdy, 0.72 * fade);
  let cavity = mix(1.0, clamp(0.46 + 0.68 * hAvg, 0.42, 1.10), fade);
  // Subtle silicate/ice mineral micro-specks lower roughness slightly on sharp rock crests
  let speck = step(0.84, rtMicroNoise2(p.xy * 7.5 + p.yz * 7.5)) * smoothstep(0.55, 0.85, hAvg);
  let roughShift = ((0.5 - hAvg) * 0.26 - speck * 0.24) * fade;
  return PhotorealMicroResult(nOut, cavity, roughShift, clamp(0.76 + 0.44 * hAvg, 0.70, 1.20));
}

// Single-ray 3D Fake-Interior Parallax Room Projection for lit architectural & capital ship windows.
// Gives real 3D recessed room depth, ceiling luminaires, and live camera-orbit parallax with 0 extra geometry.
fn evalInteriorParallaxWindow(worldPos: vec3f, viewDir: vec3f, normal: vec3f, baseRgb: vec3f, cellScale: f32) -> vec3f {
  let absN = abs(normal);
  let useX = absN.x > absN.y;
  let tU = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), useX);
  let tV = vec3f(0.0, 0.0, 1.0);
  let planePos = vec2f(dot(worldPos, tU), dot(worldPos, tV)) * cellScale;
  let roomId = floor(planePos);
  let uv = fract(planePos) * 2.0 - vec2f(1.0);
  // View ray projected into tangent room space (depth = -normal)
  let rU = dot(-viewDir, tU);
  let rV = dot(-viewDir, tV);
  let rD = max(0.18, abs(dot(-viewDir, normal)));
  let tBack = 1.15 / rD;
  let tSideU = (sign(rU) - uv.x) / select(sign(rU) * 0.0001, rU, abs(rU) > 0.0001);
  let tSideV = (sign(rV) - uv.y) / select(sign(rV) * 0.0001, rV, abs(rV) > 0.0001);
  let tHit = min(tBack, min(max(tSideU, 0.0), max(tSideV, 0.0)));
  let hitUV = clamp(uv + vec2f(rU, rV) * tHit, vec2f(-1.0), vec2f(1.0));
  let hitDepth = clamp(tHit * rD / 1.15, 0.0, 1.0);
  let isCeiling = step(0.92, hitUV.y);
  let isFloor = step(0.92, -hitUV.y);
  let roomSeed = rtMicroHash21(roomId);
  let occ = step(0.18, roomSeed);
  // Recessed ceiling light strip + softly shaded back/side interior walls
  let ceilLamp = isCeiling * smoothstep(0.72, 0.15, abs(hitUV.x)) * 1.45;
  let wallGrad = (1.0 - hitDepth * 0.52) * mix(0.62, 1.05, hitUV.y * 0.5 + 0.5) * (1.0 - isFloor * 0.45);
  let warmCool = mix(vec3f(1.0, 0.86, 0.64), vec3f(0.76, 0.90, 1.05), step(0.68, rtMicroHash21(roomId + vec2f(9.1, 4.7))));
  let mullion = smoothstep(0.06, 0.14, 1.0 - abs(uv.x)) * smoothstep(0.06, 0.14, 1.0 - abs(uv.y));
  return baseRgb * warmCool * (wallGrad + ceilLamp) * mullion * (0.35 + 0.65 * occ);
}

// World-space pebble/soil/sand micro-normal & crevice relief for Land terrain close-ups.
// Pure ALU (no fwidth/dpdx) so it is 100% WGSL uniformity-safe inside per-splat-layer branches.
fn evalTerrainMicroGrit(worldPos: vec3f, nIn: vec3f, camDist: f32) -> PhotorealMicroResult {
  let distFade = 1.0 - smoothstep(55.0, 290.0, camDist);
  let slopeFade = smoothstep(0.22, 0.72, abs(nIn.z));
  let fade = distFade * slopeFade;
  if (fade <= 0.005) {
    return PhotorealMicroResult(nIn, 1.0, 0.0, 1.0);
  }
  let uv = worldPos.xy * 0.46;
  let eps = 0.07;
  let h0 = rtRockHeight2(uv) * 0.64 + rtMicroNoise2(uv * 3.4 + vec2f(4.2, -2.7)) * 0.36;
  let hx = rtRockHeight2(uv + vec2f(eps, 0.0)) * 0.64 + rtMicroNoise2((uv + vec2f(eps, 0.0)) * 3.4 + vec2f(4.2, -2.7)) * 0.36;
  let hy = rtRockHeight2(uv + vec2f(0.0, eps)) * 0.64 + rtMicroNoise2((uv + vec2f(0.0, eps)) * 3.4 + vec2f(4.2, -2.7)) * 0.36;
  let grad = vec2f(h0 - hx, h0 - hy);
  let nOut = normalize(nIn + vec3f(grad.x, grad.y, 0.0) * (2.15 * fade));
  let cavity = mix(1.0, clamp(0.72 + 0.36 * h0, 0.68, 1.08), fade);
  return PhotorealMicroResult(nOut, cavity, (0.5 - h0) * 0.16 * fade, mix(1.0, 0.88 + 0.24 * h0, fade));
}
`;

// Deterministic CPU mirror of agxTonemapLinear for automated unit testing and offline LUT validation.
export function agxEvalCpu(r, g, b, punchy = 1.0) {
  const c0 = Math.max(0, r), c1 = Math.max(0, g), c2 = Math.max(0, b);
  const ir = 0.842479062253094 * c0 + 0.0784335999999992 * c1 + 0.0792237451477643 * c2;
  const ig = 0.0423282422610123 * c0 + 0.878468636469772 * c1 + 0.0791661274605434 * c2;
  const ib = 0.0423756549057051 * c0 + 0.0784336 * c1 + 0.879142973793104 * c2;
  const minEv = -12.47393, maxEv = 4.026069, invSpan = 1 / (maxEv - minEv);
  const curve = v => {
    const lv = Math.max(minEv, Math.min(maxEv, Math.log2(Math.max(1e-8, v))));
    const x = (lv - minEv) * invSpan;
    const x2 = x * x, x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
  };
  let er = curve(ir), eg = curve(ig), eb = curve(ib);
  if (punchy > 0) {
    const p = Math.max(0, Math.min(1, punchy));
    const luma = 0.2126 * er + 0.7152 * eg + 0.0722 * eb;
    const powK = 1 + 0.17 * p;
    const gr = Math.pow(Math.max(0, er), powK);
    const gg = Math.pow(Math.max(0, eg), powK);
    const gb = Math.pow(Math.max(0, eb), powK);
    const gLuma = 0.2126 * gr + 0.7152 * gg + 0.0722 * gb;
    const tHi = Math.max(0, Math.min(1, (luma - 0.66) / 0.32));
    const hiProtect = 1 - 0.58 * (tHi * tHi * (3 - 2 * tHi));
    const sat = 1 + 0.15 * p * hiProtect;
    er = Math.max(0, Math.min(1, gLuma + (gr - gLuma) * sat));
    eg = Math.max(0, Math.min(1, gLuma + (gg - gLuma) * sat));
    eb = Math.max(0, Math.min(1, gLuma + (gb - gLuma) * sat));
  }
  const or = Math.max(0, Math.min(1, 1.19687900512017 * er - 0.0980208811401368 * eg - 0.0990297440797205 * eb));
  const og = Math.max(0, Math.min(1, -0.0528968517574562 * er + 1.15190312990417 * eg - 0.0989611768448433 * eb));
  const ob = Math.max(0, Math.min(1, -0.0529716355144438 * er - 0.0980434501171241 * eg + 1.15107367264116 * eb));
  return [Math.pow(or, 2.2), Math.pow(og, 2.2), Math.pow(ob, 2.2)];
}
