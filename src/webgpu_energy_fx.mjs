// Engine-native AAA Energy, Plasma, Ion Drive, Deflector Shield & Anamorphic Cinema Optics
// for three-rattle (3RT). Pure WGSL + GLSL shader libraries & zero-alloc CPU light helpers.
// Zero runtime allocations, deterministic, strict GLSL ES 3.00 / WGSL parity.

/**
 * Pack a physically-attenuated dynamic energy point light (plasma bolt, beam emitter,
 * shield flare, thruster cluster, arc blade, or explosion) for ClusteredForwardSystem.
 */
export function buildEnergyLightSpec(x, y, z, radius, r, g, b, intensity = 1.0, out = null) {
  const rec = out || { x: 0, y: 0, z: 0, radius: 1, r: 1, g: 1, b: 1, intensity: 1 };
  rec.x = x;
  rec.y = y;
  rec.z = z;
  rec.radius = Math.max(1, radius);
  rec.r = Math.max(0, r);
  rec.g = Math.max(0, g);
  rec.b = Math.max(0, b);
  rec.intensity = Math.max(0, intensity);
  return rec;
}

/**
 * Evaluate optical plasma bolt luminance & blackbody color (WGSL or GLSL).
 * Produces an incandescent white-hot plasma spearhead core (driving HDR AgX bloom &
 * anamorphic streaks), high-frequency ionized skin turbulence, and a saturated
 * plasma jacket with zero rectangular quad edges.
 */
export function energyPlasmaBoltShader(wg) {
  const f = wg ? 'let' : 'float';
  const v2 = wg ? 'vec2f' : 'vec2';
  const v3 = wg ? 'vec3f' : 'vec3';
  const v4 = wg ? 'vec4f' : 'vec4';
  const fnHead = wg
    ? 'fn rtEvalPlasmaBolt(posAlong: f32, across: f32, tint: vec3f, landMode: f32, pixelW: f32) -> vec4f'
    : 'vec4 rtEvalPlasmaBolt(float posAlong, float across, vec3 tint, float landMode, float pixelW)';
  return `
${fnHead} {
  if (landMode > 0.5) {
    // Ground energy bolt / heavy cannon teardrop plasma spearhead with ionized wake shimmer
    ${f} headCap = 1.0 - smoothstep(0.70, 1.0, posAlong);
    ${f} tailFade = smoothstep(-1.0, 0.24, posAlong);
    ${f} taper = mix(0.22, 1.0, smoothstep(-1.0, 0.60, posAlong)) * (1.0 - smoothstep(0.75, 1.0, posAlong));
    ${f} rA = across / max(0.15, taper);
    ${f} crackle = 0.92 + 0.08 * sin(posAlong * 26.0 + across * 9.0);
    ${f} coreMask = smoothstep(-0.56, 0.34, posAlong) * headCap;
    ${f} core = exp(-rA * rA * 17.0) * coreMask;
    ${f} noseFlash = exp(-pow((posAlong - 0.52) * 3.4, 2.0)) * exp(-rA * rA * 9.5) * headCap;
    ${f} jacket = exp(-rA * rA * 3.3) * headCap * pow(max(tailFade, 0.0001), 0.78) * crackle;
    ${f} outerHalo = exp(-across * across * 1.80) * (1.0 - smoothstep(0.62, 1.0, posAlong)) * smoothstep(-1.0, -0.18, posAlong);
    ${f} coreHot = core * 1.72 + noseFlash * 0.65;
    ${wg ? 'let' : 'vec3'} hotCore = mix(tint, ${v3}(1.0, 0.99, 0.96), 0.90) * coreHot;
    ${wg ? 'let' : 'vec3'} plasmaBody = tint * (jacket * 1.24 + outerHalo * 0.62);
    return ${v4}(hotCore + plasmaBody, 1.0);
  }
  // Long-range optical plasma lance with intense HDR core & plasma corona
  ${f} along = abs(posAlong);
  ${f} edge = 1.0 - smoothstep(0.80, 1.0, along);
  ${f} noseBoost = 1.0 + 0.32 * smoothstep(0.10, 0.72, posAlong) * (1.0 - smoothstep(0.76, 1.0, posAlong));
  ${f} shimmer = 0.93 + 0.07 * sin(posAlong * 22.0);
  ${f} core = (1.0 - smoothstep(0.08, max(0.20, 0.08 + pixelW), across)) * edge;
  ${f} innerPlasma = exp(-across * across * 5.8) * edge * shimmer;
  ${f} outerGlow = (1.0 - smoothstep(0.12, 0.94, across)) * edge * 0.78;
  ${wg ? 'let' : 'vec3'} hdrCore = mix(tint, ${v3}(1.0, 0.99, 0.95), 0.89) * (core * 1.58 * noseBoost);
  ${wg ? 'let' : 'vec3'} sheath = tint * (innerPlasma * 0.56 + outerGlow);
  return ${v4}(hdrCore + sheath, 1.0);
}
`;
}

/**
 * Evaluate volumetric 3-diamond Mach shock-cone ion exhaust plume (WGSL or GLSL).
 * q.x in [-1..+1] (-1 = engine nozzle throat, +1 = tapered exhaust tail), q.y in [-1..+1].
 */
export function energyIonPlumeShader(wg) {
  const f = wg ? 'let' : 'float';
  const v3 = wg ? 'vec3f' : 'vec3';
  const v4 = wg ? 'vec4f' : 'vec4';
  const fnHead = wg
    ? 'fn rtEvalIonPlume(q: vec2f, col: vec4f, t: f32, ph: f32) -> vec4f'
    : 'vec4 rtEvalIonPlume(vec2 q, vec4 col, float t, float ph)';
  return `
${fnHead} {
  ${f} u = clamp(q.x * 0.5 + 0.5, 0.0, 1.0);
  ${f} taper = mix(0.86, 0.12, pow(max(u, 0.0001), 0.82));
  ${f} crossN = abs(q.y) / max(taper, 0.05);
  ${f} crossEnv = exp(-crossN * crossN * 3.1);
  ${f} coreEnv = exp(-crossN * crossN * 13.5);
  ${f} along = smoothstep(0.0, 0.09, u) * pow(max(1.0 - u, 0.0001), 1.28);
  // 3 standing supersonic Mach shock-compression diamonds pulsing along the jet axis
  ${f} d1 = exp(-pow((u - 0.17) * 14.5, 2.0)) * exp(-crossN * crossN * 12.0);
  ${f} d2 = exp(-pow((u - 0.37) * 13.0, 2.0)) * exp(-crossN * crossN * 10.5) * 0.78;
  ${f} d3 = exp(-pow((u - 0.57) * 11.5, 2.0)) * exp(-crossN * crossN * 9.0) * 0.52;
  ${f} machDiamonds = (d1 + d2 + d3) * (0.85 + 0.15 * sin(t * 26.0 + ph * 6.283));
  ${f} throat = exp(-u * u * 34.0) * exp(-crossN * crossN * 5.2) * 0.92;
  ${f} shear = 0.84 + 0.16 * sin(u * 26.0 - t * 28.0 + ph * 6.283) * cos(q.y * 5.0 + t * 14.0);
  ${f} e = ((crossEnv * 0.72 + coreEnv * 0.96) * along * shear + (machDiamonds * 0.95 + throat) * (1.0 - u * 0.6)) * col.a;
  if (e < 0.008) { return ${v4}(0.0); }
  ${f} heatMask = clamp((coreEnv * (1.0 - u * 0.62) + machDiamonds * 1.15 + throat) * 0.86, 0.0, 1.0);
  ${wg ? 'let' : 'vec3'} hot = mix(col.rgb, ${v3}(0.98, 0.99, 1.0), heatMask);
  return ${v4}(hot * e, 0.0);
}
`;
}

/**
 * Evaluate high-voltage shield overload filaments & thin-film spectral Fresnel iridescence
 * layered cleanly onto deflector shield ripples (WGSL or GLSL).
 */
export function energyShieldArcShader(wg) {
  const f = wg ? 'let' : 'float';
  const v3 = wg ? 'vec3f' : 'vec3';
  const fnHead = wg
    ? 'fn rtShieldArcDetail(wispA: f32, wispB: f32, nd: f32, front: f32, age: f32, t: f32) -> f32'
    : 'float rtShieldArcDetail(float wispA, float wispB, float nd, float front, float age, float t)';
  const iridHead = wg
    ? 'fn rtShieldIridescence(baseTint: vec3f, ndv: f32, plasma: f32) -> vec3f'
    : 'vec3 rtShieldIridescence(vec3 baseTint, float ndv, float plasma)';
  return `
${fnHead} {
  // Sharp jagged dielectric breakdown arcs crackling just behind the expanding shock front
  ${f} ridge = 1.0 - abs(wispB * 2.0 - 1.0);
  ${f} arc = pow(clamp(ridge, 0.0001, 1.0), 7.5);
  ${f} flicker = 0.45 + 0.55 * smoothstep(-0.2, 0.5, sin(t * 44.0 + wispA * 18.0 + nd * 12.0));
  ${f} band = exp(-pow((nd - front * 0.92) * 5.2, 2.0)) * (1.0 - smoothstep(0.18, 0.95, age));
  return arc * flicker * band * 1.35;
}
${iridHead} {
  // Subtle thin-film interference shift along the curved grazing rim of the plasma bubble
  ${f} phase = (1.0 - clamp(ndv, 0.0, 1.0)) * 3.8 + plasma * 1.4;
  ${wg ? 'let' : 'vec3'} spectral = ${v3}(
    0.5 + 0.5 * cos(phase),
    0.5 + 0.5 * cos(phase - 2.0944),
    0.5 + 0.5 * cos(phase - 4.1888)
  );
  return mix(baseTint, baseTint * (0.76 + 0.52 * spectral), 0.34 * pow(max(1.0 - clamp(ndv, 0.0, 1.0), 0.0001), 1.8));
}
`;
}

/**
 * Calibrated cinema anamorphic horizontal lens streak fragment body (WGSL or GLSL).
 * Triggers ONLY on ultra-bright HDR emitters (plasma beams, explosions, engines, suns)
 * with subtle cool-cyan chromatic wing dispersion and zero matte washout.
 */
export function anamorphicStreakFragment(wg) {
  if (wg) {
    return `
fn rtAnamorphicTap(uv: vec2f) -> vec3f {
  let c = textureSampleLevel(mapT, mapS, clamp(uv, vec2f(0.001), vec2f(0.999)), 0.0).rgb;
  let peak = max(c.r, max(c.g, c.b));
  return c * smoothstep(0.60, 1.05, peak);
}
@fragment fn fs(v: VOut) -> @location(0) vec4f {
  var sum = 0.12 * rtAnamorphicTap(v.vUv);
  for (var i: i32 = 1; i <= 12; i = i + 1) {
    let k = f32(i) / 12.0;
    let d = vec2f(k * 0.034, 0.0);
    let wings = rtAnamorphicTap(v.vUv - d) + rtAnamorphicTap(v.vUv + d);
    let wTap = exp(-k * 2.15) * 0.088;
    // Subtle optical anamorphic lens tinting on outer flare wings (crisp blue-cyan tint)
    let lensTint = mix(vec3f(1.0), vec3f(0.68, 0.88, 1.24), k * 0.65);
    sum += wings * lensTint * wTap;
  }
  return vec4f(sum, 1.0);
}`;
  }
  return `uniform sampler2D map; varying vec2 vUv;
vec3 rtAnamorphicTap(vec2 uv) {
  vec3 c = texture2D(map, clamp(uv, vec2(0.001), vec2(0.999))).rgb;
  float peak = max(c.r, max(c.g, c.b));
  return c * smoothstep(0.60, 1.05, peak);
}
void main() {
  vec3 sum = 0.12 * rtAnamorphicTap(vUv);
  for (int i = 1; i <= 12; i++) {
    float k = float(i) / 12.0;
    vec2 d = vec2(k * 0.034, 0.0);
    vec3 wings = rtAnamorphicTap(vUv - d) + rtAnamorphicTap(vUv + d);
    float wTap = exp(-k * 2.15) * 0.088;
    vec3 lensTint = mix(vec3(1.0), vec3(0.68, 0.88, 1.24), k * 0.65);
    sum += wings * lensTint * wTap;
  }
  gl_FragColor = vec4(sum, 1.0);
}`;
}
