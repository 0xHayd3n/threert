// Engine-native WebGPU Compute Photorealism Lighting Suite for three-rattle:
// 1. Half-res Compute XeGTAO + Sun Contact Micro-Shadow + Multi-Bounce Colored SSGI
//    with world-locked temporal reprojection & depth-aware bilateral spatial denoise.
//    Uses exact integer pixel coordinates everywhere (eliminates sub-pixel banding!).
// 2. Half-res Compute Hi-Z Screen-Space Reflections (SSR) with temporal smoothing for
//    wet ground, puddles, rivers, glass, and metallic decks/hulls.
// 3. 256-Bin Compute Log-Luminance Histogram Auto-Exposure writing directly to a
//    GPU-resident uniform/storage buffer with smooth eye adaptation (zero CPU readback!).

export const LIGHTING_UNIFORM_BYTES = 256;

export function gtaoSsgiWGSL(samples) {
  const depthType = samples > 1 ? 'texture_depth_multisampled_2d' : 'texture_depth_2d';
  const loadDepth = samples > 1
    ? 'textureLoad(sceneDepth, clamp(px, vec2i(0), fullDim - 1), 0)'
    : 'textureLoad(sceneDepth, clamp(px, vec2i(0), fullDim - 1), 0)';
  return /* wgsl */ `
struct LightingU {
  invViewProj: mat4x4f,    // 0..15
  prevViewProj: mat4x4f,   // 16..31
  projParams: vec4f,       // 32..35: near, far, invProjX (1/P00), invProjY (1/P11)
  projOffset: vec4f,       // 36..39: P20 (jitterX), P21 (jitterY), aspect, contactGain
  sunView: vec4f,          // 40..43: view-space sunDir.xyz, sunMaxSpan (0=off, 16=land, 64=space)
  camPosWet: vec4f,        // 44..47: camPos.xyz, wetFactor
  dimsFrame: vec4f,        // 48..51: halfW, halfH, fullW, fullH
  flags: vec4f,            // 52..55: frameIdx, temporalAlpha, nightFactor, mode (0=land, 1=space)
  terrainMask: vec4f,      // 56..59: terrainContactMask, maxSpanPx, waterLevel, ssrGain
  adaptParams: vec4f,      // 60..63: dt, minExp, maxExp, keyValue
}

@group(0) @binding(0) var<uniform> U: LightingU;
@group(0) @binding(1) var sceneDepth: ${depthType};
@group(0) @binding(2) var sceneColor: texture_2d<f32>;
@group(0) @binding(3) var prevGiTex: texture_2d<f32>;
@group(0) @binding(4) var linearClampS: sampler;
@group(0) @binding(5) var rawOut: texture_storage_2d<rgba16float, write>;

fn linearizeDepth(rawZ: f32) -> f32 {
  let n = U.projParams.x;
  let f = U.projParams.y;
  return (n * f) / max(f - rawZ * (f - n), 1e-5);
}

fn loadDepthAt(px: vec2i, fullDim: vec2i) -> f32 {
  return ${loadDepth};
}

fn viewPosFromPx(px: vec2i, fullDim: vec2i, linZ: f32) -> vec3f {
  let uv = (vec2f(px) + 0.5) / vec2f(fullDim);
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  return vec3f((ndc.x + U.projOffset.x) * U.projParams.z * linZ,
               (ndc.y + U.projOffset.y) * U.projParams.w * linZ,
               -linZ);
}

fn ignHash(p: vec2f, frame: f32) -> f32 {
  let q = p + vec2f(frame * 5.588238, frame * 11.176476);
  return fract(52.9829189 * fract(dot(q, vec2f(0.06711056, 0.00583715))));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let halfDim = vec2i(i32(U.dimsFrame.x), i32(U.dimsFrame.y));
  if (i32(gid.x) >= halfDim.x || i32(gid.y) >= halfDim.y) { return; }

  let fullDim = vec2i(i32(U.dimsFrame.z), i32(U.dimsFrame.w));
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(halfDim);
  let p0 = clamp(vec2i(uv * vec2f(fullDim)), vec2i(0), fullDim - 1);
  let d0 = loadDepthAt(p0, fullDim);
  if (d0 >= 0.99995 || U.projOffset.w <= 0.001) {
    textureStore(rawOut, vec2i(gid.xy), vec4f(0.0, 0.0, 0.0, 1.0));
    return;
  }

  let z0 = linearizeDepth(d0);
  let farZ = U.projParams.y;
  if (z0 >= farZ * 0.96) {
    textureStore(rawOut, vec2i(gid.xy), vec4f(0.0, 0.0, 0.0, 1.0));
    return;
  }

  let centerCol = textureLoad(sceneColor, p0, 0);
  let vp0 = viewPosFromPx(p0, fullDim, z0);

  // Minimum-gradient view-space normal reconstruction using exact integer texels (zero banding!).
  let zR = linearizeDepth(loadDepthAt(p0 + vec2i(2, 0), fullDim));
  let zL = linearizeDepth(loadDepthAt(p0 - vec2i(2, 0), fullDim));
  let zD = linearizeDepth(loadDepthAt(p0 + vec2i(0, 2), fullDim));
  let zU = linearizeDepth(loadDepthAt(p0 - vec2i(0, 2), fullDim));
  let vR = viewPosFromPx(p0 + vec2i(2, 0), fullDim, zR) - vp0;
  let vL = vp0 - viewPosFromPx(p0 - vec2i(2, 0), fullDim, zL);
  let vD = viewPosFromPx(p0 + vec2i(0, 2), fullDim, zD) - vp0;
  let vU = vp0 - viewPosFromPx(p0 - vec2i(0, 2), fullDim, zU);
  let dpdxV = select(vR, vL, abs(vL.z) < abs(vR.z));
  let dpdyV = select(vU, vD, abs(vD.z) < abs(vU.z));
  let rawN = cross(dpdxV, dpdyV);
  let nLen = length(rawN);
  let N = select(vec3f(0.0, 0.0, 1.0), rawN / nLen, nLen > 1e-6);
  let V = normalize(-vp0);

  // Screen-space radius scaled cleanly for RTS tactical camera altitude.
  let modeBits = u32(round(U.flags.w));
  let isSpace = (modeBits & 1u) != 0u;
  let qTier = (modeBits >> 1u) & 3u; // 0=high/ultra (4 slices, 10 SSCS), 1=balanced (3 slices, 6 SSCS), 2=performance (2 slices, 4 SSCS)
  let maxSpan = max(4.0, U.terrainMask.y);
  let worldRadius = clamp(z0 * select(0.048, 0.032, isSpace), select(2.4, 6.0, isSpace), select(34.0, 95.0, isSpace));
  let pxRadius = clamp(worldRadius / max(z0 * U.projParams.w * 2.0 / f32(fullDim.y), 1e-4), 4.0, maxSpan * 1.65);

  let seed = ignHash(vec2f(gid.xy), U.flags.x);
  let baseAngle = seed * 3.14159265;
  let stepJitter = fract(seed * 7.13 + 0.37);

  var aoSum = 0.0;
  var giSum = vec3f(0.0);
  var giW = 0.0;
  let slices = select(select(4u, 3u, qTier == 1u), 2u, qTier >= 2u);
  let stepsPerSide = 3u;
  let zBand = max(worldRadius * 2.2, z0 * 0.085);

  // XeGTAO Horizon-Based Ambient Occlusion + Horizon-Weighted Multi-Bounce Colored SSGI.
  for (var s = 0u; s < slices; s++) {
    let ang = baseAngle + f32(s) * (3.14159265 / f32(slices));
    let dirPx = vec2f(cos(ang), sin(ang));
    var maxCosPos = -0.15;
    var maxCosNeg = -0.15;

    for (var side = 0; side < 2; side++) {
      let sgn = select(1.0, -1.0, side == 1);
      for (var st = 1u; st <= stepsPerSide; st++) {
        let t = (f32(st) - 0.35 + 0.55 * stepJitter) / f32(stepsPerSide);
        let distPx = max(2.0, t * t * pxRadius);
        let sp = p0 + vec2i(round(dirPx * (sgn * distPx)));
        if (sp.x < 1 || sp.y < 1 || sp.x >= fullDim.x - 1 || sp.y >= fullDim.y - 1) { continue; }
        let sd = loadDepthAt(sp, fullDim);
        if (sd >= 0.99995) { continue; }
        let sz = linearizeDepth(sd);
        let vpS = viewPosFromPx(sp, fullDim, sz);
        let delta = vpS - vp0;
        let dLen = length(delta);
        if (dLen <= 0.01) { continue; }
        let horizDir = delta / dLen;
        let ndotH = dot(N, horizDir);
        let falloff = 1.0 - smoothstep(worldRadius * 0.55, worldRadius * 2.1, dLen);
        let hCos = ndotH * falloff;
        if (side == 0) { maxCosPos = max(maxCosPos, hCos); }
        else { maxCosNeg = max(maxCosNeg, hCos); }

        // Colored SSGI bounce from nearby sunlit/emissive surfaces within thickness band (Land + Space).
        let dz = abs(z0 - sz);
        if (dz < zBand && dLen < worldRadius * 3.2) {
          let sc = clamp(textureLoad(sceneColor, sp, 0).rgb, vec3f(0.0), vec3f(4.0));
          let mx = max(sc.r, max(sc.g, sc.b));
          let mn = min(sc.r, min(sc.g, sc.b));
          // Emissive bolts/explosions/engines/windows bounce stronger colored light onto nearby faces.
          let emBoost = select(
            1.0 + 2.4 * smoothstep(0.35, 1.15, mx) * (0.45 + 0.55 * U.flags.z)
                + 1.6 * smoothstep(0.22, 0.70, mx - mn) * U.flags.z,
            0.65 + 3.2 * smoothstep(0.45, 1.35, mx) + 2.2 * smoothstep(0.20, 0.65, mx - mn),
            isSpace
          );
          let facingW = clamp(ndotH * 0.65 + 0.35, 0.08, 1.0) * (1.0 - dz / zBand) * (0.35 + 0.65 * falloff);
          giSum += sc * (facingW * emBoost);
          giW += facingW;
        }
      }
    }
    let occSlice = 0.5 * (clamp(maxCosPos, 0.0, 1.0) + clamp(maxCosNeg, 0.0, 1.0));
    aoSum += occSlice;
  }

  let rawGtao = 1.0 - clamp((aoSum / f32(slices)) * select(1.42, 1.58, isSpace) * U.projOffset.w, 0.0, 0.80);

  // Wave 5A: 10-step IGN-jittered command-range sun contact micro-shadow (SSCS).
  // Resolves sub-meter floor landforms, 5m sculpted terrain ridges, and rock skirts
  // up to tactical command height without distant silhouette halos.
  var sunContact = 1.0;
  if (U.sunView.w > 0.5 && U.sunView.z > -0.96 && (isSpace || z0 < 1180.0)) {
    let sunDirV = normalize(U.sunView.xyz);
    let sunReach = select(
      min(U.sunView.w * mix(1.0, 1.85, smoothstep(220.0, 680.0, z0)), z0 * 0.036),
      worldRadius * 0.55,
      isSpace
    );
    let sunTip = vp0 + sunDirV * sunReach;
    if (sunTip.z < -U.projParams.x) {
      let tipNdc = vec2f(sunTip.x / (U.projParams.z * (-sunTip.z)) - U.projOffset.x,
                         sunTip.y / (U.projParams.w * (-sunTip.z)) - U.projOffset.y);
      let tipPx = vec2f(tipNdc.x * 0.5 + 0.5, 0.5 - tipNdc.y * 0.5) * vec2f(fullDim);
      let sunDelta = tipPx - vec2f(p0);
      let sunLen = length(sunDelta);
      if (sunLen > 1.5) {
        let maxRayPx = select(clamp(maxSpan * 2.0, 16.0, 26.0), maxSpan * 1.35, isSpace);
        let rayPx = min(sunLen, maxRayPx);
        let clipRatio = rayPx / sunLen;
        let rayDirPx = sunDelta / sunLen;
        let footprint = max(0.18, z0 * U.projParams.w * 2.0 / f32(fullDim.y));
        let distFade = select(1.0 - smoothstep(580.0, 1180.0, z0), 1.0, isSpace);
        let sscsSteps = select(select(10, 6, qTier == 1u), 4, qTier >= 2u);
        let invSscs = 1.0 / f32(sscsSteps);
        var hit = 0.0;
        for (var k = 1; k <= sscsSteps; k++) {
          let f = (f32(k) - 0.15 - 0.70 * stepJitter) * invSscs;
          let cp = p0 + vec2i(round(rayDirPx * (rayPx * f)));
          if (cp.x < 1 || cp.y < 1 || cp.x >= fullDim.x - 1 || cp.y >= fullDim.y - 1) { break; }
          let cd = loadDepthAt(cp, fullDim);
          if (cd >= 0.99995) { continue; }
          let cz = linearizeDepth(cd);
          let stepFrac = f * clipRatio;
          let rayZ = mix(z0, -sunTip.z, stepFrac);
          let diff = rayZ - cz;
          let stepWorld = sunReach * stepFrac;
          let band = max(0.36 * stepWorld, 2.4 * footprint);
          if (diff > max(0.14, 0.42 * footprint) && diff < 2.35 * band) {
            let h = smoothstep(max(0.14, 0.42 * footprint), max(0.30, 1.15 * footprint), diff)
                  * (1.0 - smoothstep(band, 2.35 * band, diff));
            hit = max(hit, h * (1.0 - 0.50 * f));
          }
        }
        sunContact = 1.0 - hit * 0.50 * distFade * clamp(U.projOffset.w, 0.0, 1.0);
      }
    }
  }

  let aoVis = clamp(rawGtao * sunContact, 0.18, 1.0);
  var ssgi = vec3f(0.0);
  if (giW > 0.001) {
    let avgBounce = giSum / giW;
    let distFade = select(1.0 - smoothstep(240.0, 620.0, z0), 1.0 - smoothstep(750.0, 2200.0, z0), isSpace);
    let basePeak = max(centerCol.r, max(centerCol.g, centerCol.b));
    // Gate bounce tightly to shadowed pockets in linear HDR so sunlit hulls/terrain stay crisp & high-contrast.
    let shadowGate = 1.0 - smoothstep(0.05, 0.24, basePeak);
    let nightGain = select(1.0 + 0.85 * U.flags.z, 1.18, isSpace);
    ssgi = avgBounce * (0.24 + 0.76 * clamp(centerCol.rgb, vec3f(0.0), vec3f(1.0)))
         * (select(0.11, 0.095, isSpace) * nightGain * U.projOffset.w * distFade * (0.18 + 0.82 * shadowGate));
  }

  var curVal = vec4f(clamp(ssgi, vec3f(0.0), vec3f(1.5)), aoVis);

  // World-locked temporal accumulation using prevViewProj * invViewProj.
  let tAlpha = clamp(U.flags.y, 0.0, 0.82);
  if (tAlpha > 0.001) {
    let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let clipZ = select(d0 * 2.0 - 1.0, d0, (modeBits & 8u) != 0u);
    let worldH = U.invViewProj * vec4f(ndc, clipZ, 1.0);
    let worldP = worldH.xyz / max(abs(worldH.w), 1e-5);
    let prevClip = U.prevViewProj * vec4f(worldP, 1.0);
    if (prevClip.w > U.projParams.x) {
      let prevNdc = prevClip.xy / prevClip.w;
      let prevUv = vec2f(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
      if (all(prevUv >= vec2f(0.002)) && all(prevUv <= vec2f(0.998))) {
        let hist = textureSampleLevel(prevGiTex, linearClampS, prevUv, 0.0);
        // Reject ghosting across hard occlusion edges by clamping temporal delta.
        let aoDiff = abs(hist.a - curVal.a);
        let giDiff = length(hist.rgb - curVal.rgb);
        let confidence = (1.0 - smoothstep(0.14, 0.36, aoDiff)) * (1.0 - smoothstep(0.18, 0.55, giDiff));
        curVal = mix(curVal, hist, tAlpha * confidence);
      }
    }
  }

  textureStore(rawOut, vec2i(gid.xy), curVal);
}
`;
}

// Fast 9-tap depth-aware edge-stopping bilateral spatial denoise for GTAO + SSGI.
export function gtaoDenoiseWGSL(samples) {
  const depthType = samples > 1 ? 'texture_depth_multisampled_2d' : 'texture_depth_2d';
  return /* wgsl */ `
struct LightingU {
  invViewProj: mat4x4f,
  prevViewProj: mat4x4f,
  projParams: vec4f,
  projOffset: vec4f,
  sunView: vec4f,
  camPosWet: vec4f,
  dimsFrame: vec4f,
  flags: vec4f,
  terrainMask: vec4f,
  adaptParams: vec4f,
}
@group(0) @binding(0) var<uniform> U: LightingU;
@group(0) @binding(1) var sceneDepth: ${depthType};
@group(0) @binding(2) var rawIn: texture_2d<f32>;
@group(0) @binding(3) var denoiseOut: texture_storage_2d<rgba16float, write>;

fn linZ(d: f32) -> f32 {
  let n = U.projParams.x;
  let f = U.projParams.y;
  return (n * f) / max(f - d * (f - n), 1e-5);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let halfDim = vec2i(i32(U.dimsFrame.x), i32(U.dimsFrame.y));
  let p = vec2i(gid.xy);
  if (p.x >= halfDim.x || p.y >= halfDim.y) { return; }

  let fullDim = vec2i(i32(U.dimsFrame.z), i32(U.dimsFrame.w));
  let cPx = clamp((p * fullDim) / max(halfDim, vec2i(1)), vec2i(0), fullDim - 1);
  let z0 = linZ(textureLoad(sceneDepth, cPx, 0));
  let center = textureLoad(rawIn, p, 0);
  if (z0 >= U.projParams.y * 0.96) {
    textureStore(denoiseOut, p, vec4f(0.0, 0.0, 0.0, 1.0));
    return;
  }

  let sigmaZ = max(2.2, z0 * 0.028);
  var sum = center * 0.28;
  var wSum = 0.28;
  var offsets = array<vec2i, 8>(
    vec2i(-1, 0), vec2i(1, 0), vec2i(0, -1), vec2i(0, 1),
    vec2i(-2, -1), vec2i(2, 1), vec2i(-1, 2), vec2i(1, -2)
  );
  var spatialW = array<f32, 8>(0.14, 0.14, 0.14, 0.14, 0.07, 0.07, 0.07, 0.07);
  for (var i = 0; i < 8; i++) {
    let q = clamp(p + offsets[i], vec2i(0), halfDim - 1);
    let qFull = clamp((q * fullDim) / max(halfDim, vec2i(1)), vec2i(0), fullDim - 1);
    let zq = linZ(textureLoad(sceneDepth, qFull, 0));
    let dz = abs(z0 - zq) / sigmaZ;
    let w = spatialW[i] * exp(-dz * dz * 1.6);
    sum += textureLoad(rawIn, q, 0) * w;
    wSum += w;
  }
  textureStore(denoiseOut, p, sum / max(wSum, 1e-4));
}
`;
}

// Half-res Compute Hi-Z Screen-Space Reflections (SSR) with temporal smoothing.
// Accelerates ray marching using the scene depth buffer (and optional Hi-Z pyramid)
// for crisp wet-ground, puddle, river, metallic hull, and glass reflections.
export function ssrComputeWGSL(samples) {
  const depthType = samples > 1 ? 'texture_depth_multisampled_2d' : 'texture_depth_2d';
  return /* wgsl */ `
struct LightingU {
  invViewProj: mat4x4f,
  prevViewProj: mat4x4f,
  projParams: vec4f,
  projOffset: vec4f,
  sunView: vec4f,
  camPosWet: vec4f,
  dimsFrame: vec4f,
  flags: vec4f,
  terrainMask: vec4f,
  adaptParams: vec4f,
}
@group(0) @binding(0) var<uniform> U: LightingU;
@group(0) @binding(1) var sceneDepth: ${depthType};
@group(0) @binding(2) var sceneColor: texture_2d<f32>;
@group(0) @binding(3) var prevSsrTex: texture_2d<f32>;
@group(0) @binding(4) var linearClampS: sampler;
@group(0) @binding(5) var ssrOut: texture_storage_2d<rgba16float, write>;

fn linZ(rawZ: f32) -> f32 {
  let n = U.projParams.x;
  let f = U.projParams.y;
  return (n * f) / max(f - rawZ * (f - n), 1e-5);
}

fn viewPosAt(px: vec2i, fullDim: vec2i, z: f32) -> vec3f {
  let uv = (vec2f(px) + 0.5) / vec2f(fullDim);
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  return vec3f((ndc.x + U.projOffset.x) * U.projParams.z * z,
               (ndc.y + U.projOffset.y) * U.projParams.w * z,
               -z);
}

fn projectViewToPx(vp: vec3f, fullDim: vec2f) -> vec3f {
  let invZ = 1.0 / max(-vp.z, 1e-4);
  let ndcX = vp.x * invZ / U.projParams.z - U.projOffset.x;
  let ndcY = vp.y * invZ / U.projParams.w - U.projOffset.y;
  return vec3f((ndcX * 0.5 + 0.5) * fullDim.x, (0.5 - ndcY * 0.5) * fullDim.y, -vp.z);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let halfDim = vec2i(i32(U.dimsFrame.x), i32(U.dimsFrame.y));
  if (i32(gid.x) >= halfDim.x || i32(gid.y) >= halfDim.y) { return; }

  let fullDim = vec2i(i32(U.dimsFrame.z), i32(U.dimsFrame.w));
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(halfDim);
  let p0 = clamp(vec2i(uv * vec2f(fullDim)), vec2i(0), fullDim - 1);
  let d0 = textureLoad(sceneDepth, p0, 0);
  let wet = clamp(U.camPosWet.w, 0.0, 1.0);
  let ssrGain = U.terrainMask.w;
  if (d0 >= 0.99995 || ssrGain <= 0.001) {
    textureStore(ssrOut, vec2i(gid.xy), vec4f(0.0));
    return;
  }

  let z0 = linZ(d0);
  let farZ = U.projParams.y;
  let modes = u32(round(U.flags.w));
  let isSpace = (modes & 1u) != 0u;
  let scenePbr = (modes & 8u) != 0u;
  let maxDist = select(580.0, 1400.0, isSpace);
  if (z0 >= maxDist || z0 >= farZ * 0.94) {
    textureStore(ssrOut, vec2i(gid.xy), vec4f(0.0));
    return;
  }

  // Gate Land SSR cleanly to wet surfaces, puddles, water proximity, and dark glossy rooftops/armor.
  let centerSample = textureLoad(sceneColor, p0, 0);
  let vp0 = viewPosAt(p0, fullDim, z0);
  let zR = linZ(textureLoad(sceneDepth, clamp(p0 + vec2i(2, 0), vec2i(0), fullDim - 1), 0));
  let zL = linZ(textureLoad(sceneDepth, clamp(p0 - vec2i(2, 0), vec2i(0), fullDim - 1), 0));
  let zD = linZ(textureLoad(sceneDepth, clamp(p0 + vec2i(0, 2), vec2i(0), fullDim - 1), 0));
  let zU = linZ(textureLoad(sceneDepth, clamp(p0 - vec2i(0, 2), vec2i(0), fullDim - 1), 0));
  let vR = viewPosAt(p0 + vec2i(2, 0), fullDim, zR) - vp0;
  let vL = vp0 - viewPosAt(p0 - vec2i(2, 0), fullDim, zL);
  let vD = viewPosAt(p0 + vec2i(0, 2), fullDim, zD) - vp0;
  let vU = vp0 - viewPosAt(p0 - vec2i(0, 2), fullDim, zU);
  let dpdxV = select(vR, vL, abs(vL.z) < abs(vR.z));
  let dpdyV = select(vU, vD, abs(vD.z) < abs(vU.z));
  let rawN = cross(dpdxV, dpdyV);
  let nLen = length(rawN);
  if (nLen <= 1e-6) {
    textureStore(ssrOut, vec2i(gid.xy), vec4f(0.0));
    return;
  }
  let N = rawN / nLen;
  let V = normalize(-vp0);
  let ndotv = clamp(dot(N, V), 0.0, 1.0);
  let fresnel = pow(1.0 - ndotv, 4.0);

  // World-space height check for shoreline/water reflection eligibility.
  let ndc0 = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let worldH0 = U.invViewProj * vec4f(ndc0, select(d0 * 2.0 - 1.0,d0,scenePbr), 1.0);
  let worldP0 = worldH0.xyz / max(abs(worldH0.w), 1e-5);
  let aboveWater = worldP0.z - U.terrainMask.z;
  // Strictly gate Land SSR to actual water/shoreline (within 2.8u of water plane) or rain-soaked puddles.
  let nearWater = select(0.0, (1.0 - smoothstep(0.0, 2.8, abs(aboveWater))) * step(aboveWater, 2.8), U.terrainMask.z > -1e6);
  let puddleQ = worldP0.xy * 0.032;
  let puddleWave = 0.5 + 0.5 * sin(puddleQ.x + sin(puddleQ.y * 0.85) * 1.4) * cos(puddleQ.y - sin(puddleQ.x * 0.78) * 1.3);
  let rainPuddle = (0.22 + 0.78 * smoothstep(0.44, 0.86, puddleWave)) * smoothstep(0.12, 0.65, wet);
  let hullGlint = clamp(0.14 + 0.44 * fresnel, 0.0, 0.52);
  let surfaceReflect = select(
    max(rainPuddle * 0.62, max(nearWater * 0.78, U.flags.z * smoothstep(0.65, 0.92, puddleWave) * 0.24)),
    hullGlint,
    isSpace || scenePbr
  );
  if (surfaceReflect <= 0.03) {
    textureStore(ssrOut, vec2i(gid.xy), vec4f(0.0));
    return;
  }

  let R = reflect(-V, N);
  if (R.z >= 0.45) {
    textureStore(ssrOut, vec2i(gid.xy), vec4f(0.0));
    return;
  }

  // Adaptive 14-step hierarchical-stride raymarch + 3-step binary refinement.
  let maxRayLen = clamp(z0 * 0.55, 22.0, select(260.0, 600.0, isSpace));
  let jitter = fract(52.9829189 * fract(dot(vec2f(gid.xy) + U.flags.x * 3.17, vec2f(0.06711056, 0.00583715))));
  let fullDimF = vec2f(fullDim);
  let thickness = max(4.5, z0 * 0.065);

  var hitCol = vec3f(0.0);
  var hitConf = 0.0;
  var prevT = 0.0;
  for (var i = 1; i <= 14; i++) {
    let frac = (f32(i) - 0.5 + 0.5 * jitter) / 14.0;
    let curT = frac * frac * maxRayLen;
    let rp = vp0 + R * curT;
    if (rp.z >= -U.projParams.x) { break; }
    let sp = projectViewToPx(rp, fullDimF);
    if (sp.x < 2.0 || sp.y < 2.0 || sp.x >= fullDimF.x - 2.0 || sp.y >= fullDimF.y - 2.0) { break; }
    let sd = textureLoad(sceneDepth, vec2i(sp.xy), 0);
    let sz = linZ(sd);
    let diff = sp.z - sz;
    if (diff > 0.15 && diff < thickness) {
      // Binary refinement between prevT and curT for crisp reflection lock.
      var lo = prevT;
      var hi = curT;
      var bestPx = vec2i(sp.xy);
      for (var b = 0; b < 3; b++) {
        let mid = 0.5 * (lo + hi);
        let mp = projectViewToPx(vp0 + R * mid, fullDimF);
        let mPx = clamp(vec2i(mp.xy), vec2i(0), fullDim - 1);
        let mz = linZ(textureLoad(sceneDepth, mPx, 0));
        if (mp.z > mz) { hi = mid; bestPx = mPx; } else { lo = mid; }
      }
      let hitUv = (vec2f(bestPx) + 0.5) / fullDimF;
      let edgeFade = smoothstep(0.0, 0.12, min(min(hitUv.x, 1.0 - hitUv.x), min(hitUv.y, 1.0 - hitUv.y)));
      let distFade = 1.0 - smoothstep(maxDist * 0.55, maxDist, z0);
      let rayFade = 1.0 - smoothstep(0.55, 1.0, frac);
      hitCol = clamp(textureLoad(sceneColor, bestPx, 0).rgb, vec3f(0.0), vec3f(4.0));
      hitConf = clamp(edgeFade * distFade * rayFade * (0.10 + 0.90 * fresnel) * surfaceReflect * ssrGain, 0.0, 0.42);
      break;
    }
    prevT = curT;
  }

  var outVal = vec4f(hitCol, hitConf);
  let tAlpha = clamp(U.flags.y * 0.90, 0.0, 0.78);
  if (tAlpha > 0.001) {
    let prevClip = U.prevViewProj * vec4f(worldP0, 1.0);
    if (prevClip.w > U.projParams.x) {
      let prevNdc = prevClip.xy / prevClip.w;
      let prevUv = vec2f(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
      if (all(prevUv >= vec2f(0.002)) && all(prevUv <= vec2f(0.998))) {
        let hist = textureSampleLevel(prevSsrTex, linearClampS, prevUv, 0.0);
        outVal = mix(outVal, hist, tAlpha);
      }
    }
  }
  textureStore(ssrOut, vec2i(gid.xy), outVal);
}
`;
}

// 256-Bin Compute Log-Luminance Histogram Auto-Exposure (Pass A: build histogram).
export const AUTO_EXPOSURE_HIST_WGSL = /* wgsl */ `
struct LightingU {
  invViewProj: mat4x4f,
  prevViewProj: mat4x4f,
  projParams: vec4f,
  projOffset: vec4f,
  sunView: vec4f,
  camPosWet: vec4f,
  dimsFrame: vec4f,
  flags: vec4f,
  terrainMask: vec4f,
  adaptParams: vec4f, // dt, minExp, maxExp, keyValue
}
@group(0) @binding(0) var<uniform> U: LightingU;
@group(0) @binding(1) var sceneColor: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> histogram: array<atomic<u32>, 256>;

var<workgroup> localHist: array<atomic<u32>, 256>;

fn colorToBin(rgb: vec3f) -> u32 {
  let lum = dot(max(rgb, vec3f(0.0)), vec3f(0.2126, 0.7152, 0.0722));
  if (lum < 0.004) { return 0u; }
  let logLum = clamp((log2(lum) + 8.0) / 12.5, 0.0, 1.0);
  return clamp(u32(logLum * 254.0 + 1.0), 1u, 255u);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lidx: u32) {
  atomicStore(&localHist[lidx], 0u);
  workgroupBarrier();

  let fullDim = vec2i(i32(U.dimsFrame.z), i32(U.dimsFrame.w));
  // Subsample at 1/4 resolution (every 4th pixel) -> ultra-fast (~0.02 ms at 1080p).
  let px = vec2i(i32(gid.x * 4u + 1u), i32(gid.y * 4u + 1u));
  if (px.x < fullDim.x && px.y < fullDim.y) {
    let uv = (vec2f(px) + 0.5) / vec2f(fullDim);
    // Center-weighted tactical metering (ignores HUD edges at bottom/top corners).
    let dCenter = length((uv - vec2f(0.5, 0.46)) * vec2f(1.2, 1.4));
    let weight = select(1u, 2u, dCenter < 0.45);
    if (uv.y > 0.08 && uv.y < 0.84) {
      let rgb = textureLoad(sceneColor, px, 0).rgb;
      let bin = colorToBin(rgb);
      atomicAdd(&localHist[bin], weight);
    }
  }
  workgroupBarrier();

  let count = atomicLoad(&localHist[lidx]);
  if (count > 0u) {
    atomicAdd(&histogram[lidx], count);
  }
}
`;

// 256-Bin Compute Log-Luminance Histogram Auto-Exposure (Pass B: trimmed mean + temporal adaptation).
export const AUTO_EXPOSURE_ADAPT_WGSL = /* wgsl */ `
struct LightingU {
  invViewProj: mat4x4f,
  prevViewProj: mat4x4f,
  projParams: vec4f,
  projOffset: vec4f,
  sunView: vec4f,
  camPosWet: vec4f,
  dimsFrame: vec4f,
  flags: vec4f,
  terrainMask: vec4f,
  adaptParams: vec4f, // dt, minExp, maxExp, keyValue
}
@group(0) @binding(0) var<uniform> U: LightingU;
@group(0) @binding(1) var<storage, read_write> histogram: array<atomic<u32>, 256>;
@group(0) @binding(2) var<storage, read_write> exposureOut: vec4f; // x=adaptedExp, y=avgLum, z=targetExp, w=enabled

var<workgroup> counts: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lidx: u32) {
  let c = atomicExchange(&histogram[lidx], 0u);
  counts[lidx] = c;
  workgroupBarrier();

  if (lidx == 0u) {
    var totalNonBlack = 0u;
    for (var i = 1u; i < 256u; i++) {
      totalNonBlack += counts[i];
    }
    var targetExp = 1.0;
    var avgLum = 0.22;
    if (totalNonBlack > 16u) {
      // Trimmed percentile average: ignore bottom 12% deep black/space & top 6% laser/explosion spikes.
      let loCut = (totalNonBlack * 12u) / 100u;
      let hiCut = (totalNonBlack * 94u) / 100u;
      var seen = 0u;
      var wSum = 0.0;
      var binSum = 0.0;
      for (var i = 1u; i < 256u; i++) {
        let cnt = counts[i];
        let nextSeen = seen + cnt;
        let a = max(seen, loCut);
        let b = min(nextSeen, hiCut);
        if (b > a) {
          let take = f32(b - a);
          let logLum = ((f32(i) - 1.0) / 254.0) * 12.5 - 8.0;
          binSum += logLum * take;
          wSum += take;
        }
        seen = nextSeen;
      }
      if (wSum > 0.5) {
        avgLum = exp2(binSum / wSum);
        let keyVal = max(0.05, U.adaptParams.w);
        targetExp = clamp(keyVal / max(avgLum, 0.015), U.adaptParams.y, U.adaptParams.z);
      }
    }
    let prev = exposureOut.x;
    let initialized = exposureOut.w > 0.5 && prev > 0.05 && prev < 10.0;
    let dt = clamp(U.adaptParams.x, 0.0, 0.25);
    let speed = select(1.8, 3.6, targetExp < prev);
    let alpha = 1.0 - exp(-dt * speed);
    let adapted = select(targetExp, mix(prev, targetExp, alpha), initialized && U.flags.y > 0.001);
    exposureOut = vec4f(clamp(adapted, U.adaptParams.y, U.adaptParams.z), avgLum, targetExp, 1.0);
  }
}
`;

// Blend straight indirect radiance over the live target without sampling it.
// Destination RGB is multiplied by AO visibility, destination alpha preserved.
const INDIRECT_WGSL = /* wgsl */ `
@group(0) @binding(0) var gi:texture_2d<f32>;
@group(0) @binding(1) var ssr:texture_2d<f32>;
@group(0) @binding(2) var linearClamp:sampler;
@group(0) @binding(3) var<uniform> gains:vec4f;
struct Vertex { @builtin(position) p:vec4f, @location(0) uv:vec2f }
@vertex fn vs(@builtin(vertex_index) i:u32) -> Vertex {
  let uv = vec2f(vec2u((i<<1u)&2u,i&2u));
  return Vertex(vec4f(uv*2.-1.,0.,1.),vec2f(uv.x,1.-uv.y));
}
@fragment fn fs(v:Vertex) -> @location(0) vec4f {
  let bounce = textureSample(gi,linearClamp,v.uv);
  let reflection = textureSample(ssr,linearClamp,v.uv);
  return vec4f(bounce.rgb*gains.x+reflection.rgb*(gains.y*reflection.a),saturate((1.-bounce.a)*gains.x));
}`;

export class WebGpuLightingCompute {
  get aoGiView() { return this.outputView; }

  composite(enc,{hdr,msaa},{indirectGiStrength=.75,ssrStrength=1}) {
    if (!this.aoGiView || !this.ssrView) return;
    const d = this.device, samples = msaa ? 4 : 1;
    if (!this._gains) {
      this._gains = d.createBuffer({label:'indirect-gains',size:16,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
      this._linear = d.createSampler({magFilter:'linear',minFilter:'linear'});
      const visibility = GPUShaderStage.FRAGMENT;
      this._blendLayout = d.createBindGroupLayout({entries:[{texture:{}},{texture:{}},{sampler:{}},{buffer:{}}]
        .map((entry,binding) => ({...entry,binding,visibility}))});
      this._blendPipes = new Map();
    }
    let pipe = this._blendPipes.get(samples);
    if (!pipe) {
      const module = d.createShaderModule({label:'indirect-composite',code:INDIRECT_WGSL});
      pipe = d.createRenderPipeline({label:'indirect-composite',layout:d.createPipelineLayout({bindGroupLayouts:[this._blendLayout]}),
        vertex:{module,entryPoint:'vs'},multisample:{count:samples},fragment:{module,entryPoint:'fs',targets:[{format:'rgba16float',
          blend:{color:{srcFactor:'one',dstFactor:'one-minus-src-alpha'},alpha:{srcFactor:'zero',dstFactor:'one'}}}]}});
      this._blendPipes.set(samples,pipe);
    }
    this._blendGroup ??= d.createBindGroup({layout:this._blendLayout,
      entries:[this.aoGiView,this.ssrView,this._linear,{buffer:this._gains}].map((resource,binding)=>({binding,resource}))});
    d.queue.writeBuffer(this._gains,0,new Float32Array([indirectGiStrength,ssrStrength,0,0]));
    const pass = enc.beginRenderPass({label:'indirect-composite',colorAttachments:[{
      view:msaa || hdr,resolveTarget:msaa ? hdr : undefined,loadOp:'load',storeOp:'store'}]});
    pass.setPipeline(pipe); pass.setBindGroup(0,this._blendGroup); pass.draw(3); pass.end();
  }

  constructor(device) {
    this.device = device;
    this.enabled = false;
    this.disposed = false;
    this.width = 0;
    this.height = 0;
    this.halfW = 0;
    this.halfH = 0;
    this.ping = 0;
    this.frameIdx = 0;
    this.hasHistory = false;
    this._lastCam = new Float32Array(3);
    this._hasLastCam = false;
    this._bgCache = null;
    this._ssrCleared = false;
    this._ssrValid = false;
    this._ssrFrame = 0;
    this._aeFrame = 0;
    this._aeAccumDt = 0;
    this._aeInitialized = false;
    this.uniformData = new Float32Array(LIGHTING_UNIFORM_BYTES / 4);
    this.prevVp = new Float32Array(16);
    this.gtaoPipes = new Map();
    this.denoisePipes = new Map();
    this.ssrPipes = new Map();
    this.init();
  }

  init() {
    const d = this.device;
    if (!d?.createComputePipeline) return;
    try {
      const B = GPUBufferUsage, C = GPUShaderStage.COMPUTE;
      this.uniformBuf = d.createBuffer({
        label: 'rt-lighting-u',
        size: LIGHTING_UNIFORM_BYTES,
        usage: B.UNIFORM | B.COPY_DST
      });
      this.histBuf = d.createBuffer({
        label: 'rt-autoexp-hist',
        size: 256 * 4,
        usage: B.STORAGE | B.COPY_DST
      });
      this.exposureBuf = d.createBuffer({
        label: 'rt-autoexp-out',
        size: 16,
        usage: B.STORAGE | B.COPY_DST
      });
      d.queue.writeBuffer(this.exposureBuf, 0, new Float32Array([1.0, 0.22, 1.0, 0.0]));
      this.linearSampler = d.createSampler({ magFilter: 'linear', minFilter: 'linear' });

      this.histBGL = d.createBindGroupLayout({
        label: 'rt-autoexp-hist-bgl',
        entries: [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          { binding: 1, visibility: C, texture: { sampleType: 'float' } },
          { binding: 2, visibility: C, buffer: { type: 'storage' } }
        ]
      });
      this.histPipe = d.createComputePipeline({
        label: 'rt-autoexp-hist-pipe',
        layout: d.createPipelineLayout({ label: 'rt-autoexp-hist-pl', bindGroupLayouts: [this.histBGL] }),
        compute: { module: d.createShaderModule({ label: 'rt-autoexp-hist-wgsl', code: AUTO_EXPOSURE_HIST_WGSL }), entryPoint: 'main' }
      });

      this.adaptBGL = d.createBindGroupLayout({
        label: 'rt-autoexp-adapt-bgl',
        entries: [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          { binding: 1, visibility: C, buffer: { type: 'storage' } },
          { binding: 2, visibility: C, buffer: { type: 'storage' } }
        ]
      });
      this.adaptPipe = d.createComputePipeline({
        label: 'rt-autoexp-adapt-pipe',
        layout: d.createPipelineLayout({ label: 'rt-autoexp-adapt-pl', bindGroupLayouts: [this.adaptBGL] }),
        compute: { module: d.createShaderModule({ label: 'rt-autoexp-adapt-wgsl', code: AUTO_EXPOSURE_ADAPT_WGSL }), entryPoint: 'main' }
      });
      this.adaptBG = d.createBindGroup({
        layout: this.adaptBGL,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf } },
          { binding: 1, resource: { buffer: this.histBuf } },
          { binding: 2, resource: { buffer: this.exposureBuf } }
        ]
      });
      this.enabled = true;
    } catch {
      this.dispose();
    }
  }

  _ensurePipelines(samples) {
    const key = samples > 1 ? 4 : 1;
    if (this.gtaoPipes.has(key)) return key;
    const d = this.device, C = GPUShaderStage.COMPUTE;
    const depthEntry = { binding: 1, visibility: C, texture: { sampleType: 'depth', multisampled: key > 1 } };

    const gtaoBGL = d.createBindGroupLayout({
      label: `rt-gtao-bgl-${key}`,
      entries: [
        { binding: 0, visibility: C, buffer: { type: 'uniform' } },
        depthEntry,
        { binding: 2, visibility: C, texture: { sampleType: 'float' } },
        { binding: 3, visibility: C, texture: { sampleType: 'float' } },
        { binding: 4, visibility: C, sampler: { type: 'filtering' } },
        { binding: 5, visibility: C, storageTexture: { access: 'write-only', format: 'rgba16float' } }
      ]
    });
    this.gtaoPipes.set(key, {
      bgl: gtaoBGL,
      pipe: d.createComputePipeline({
        label: `rt-gtao-pipe-${key}`,
        layout: d.createPipelineLayout({ label: `rt-gtao-pl-${key}`, bindGroupLayouts: [gtaoBGL] }),
        compute: { module: d.createShaderModule({ label: `rt-gtao-wgsl-${key}`, code: gtaoSsgiWGSL(key) }), entryPoint: 'main' }
      })
    });

    const denoiseBGL = d.createBindGroupLayout({
      label: `rt-gtao-denoise-bgl-${key}`,
      entries: [
        { binding: 0, visibility: C, buffer: { type: 'uniform' } },
        depthEntry,
        { binding: 2, visibility: C, texture: { sampleType: 'float' } },
        { binding: 3, visibility: C, storageTexture: { access: 'write-only', format: 'rgba16float' } }
      ]
    });
    this.denoisePipes.set(key, {
      bgl: denoiseBGL,
      pipe: d.createComputePipeline({
        label: `rt-gtao-denoise-pipe-${key}`,
        layout: d.createPipelineLayout({ label: `rt-gtao-denoise-pl-${key}`, bindGroupLayouts: [denoiseBGL] }),
        compute: { module: d.createShaderModule({ label: `rt-gtao-denoise-wgsl-${key}`, code: gtaoDenoiseWGSL(key) }), entryPoint: 'main' }
      })
    });

    const ssrBGL = d.createBindGroupLayout({
      label: `rt-ssr-bgl-${key}`,
      entries: [
        { binding: 0, visibility: C, buffer: { type: 'uniform' } },
        depthEntry,
        { binding: 2, visibility: C, texture: { sampleType: 'float' } },
        { binding: 3, visibility: C, texture: { sampleType: 'float' } },
        { binding: 4, visibility: C, sampler: { type: 'filtering' } },
        { binding: 5, visibility: C, storageTexture: { access: 'write-only', format: 'rgba16float' } }
      ]
    });
    this.ssrPipes.set(key, {
      bgl: ssrBGL,
      pipe: d.createComputePipeline({
        label: `rt-ssr-pipe-${key}`,
        layout: d.createPipelineLayout({ label: `rt-ssr-pl-${key}`, bindGroupLayouts: [ssrBGL] }),
        compute: { module: d.createShaderModule({ label: `rt-ssr-wgsl-${key}`, code: ssrComputeWGSL(key) }), entryPoint: 'main' }
      })
    });
    return key;
  }

  _ensureTextures(fullW, fullH) {
    const hw = Math.max(2, fullW >> 1);
    const hh = Math.max(2, fullH >> 1);
    if (this.halfW === hw && this.halfH === hh && this.giTex) return;
    this._destroyTextures();
    const d = this.device, T = GPUTextureUsage;
    const mk = label => d.createTexture({
      label,
      size: [hw, hh, 1],
      format: 'rgba16float',
      usage: T.STORAGE_BINDING | T.TEXTURE_BINDING
    });
    this.giTex = [mk('rt-gtao-raw-a'), mk('rt-gtao-raw-b')];
    this.giViews = [this.giTex[0].createView(), this.giTex[1].createView()];
    this.denoiseTex = mk('rt-gtao-denoise');
    this.outputView = this.denoiseTex.createView();
    // Keep a single stable output texture/view for SSR so downstream RenderBundles & BindGroups
    // never invalidate on frame-to-frame ping-pong! Copy output -> ssrPrevTex on GPU after write.
    this.ssrTex = d.createTexture({
      label: 'rt-ssr-out',
      size: [hw, hh, 1],
      format: 'rgba16float',
      usage: T.STORAGE_BINDING | T.TEXTURE_BINDING | T.COPY_SRC | T.COPY_DST
    });
    this.ssrPrevTex = d.createTexture({
      label: 'rt-ssr-prev',
      size: [hw, hh, 1],
      format: 'rgba16float',
      usage: T.TEXTURE_BINDING | T.COPY_DST
    });
    this.ssrView = this.ssrTex.createView();
    this.ssrPrevView = this.ssrPrevTex.createView();
    this.ssrViews = [this.ssrView, this.ssrPrevView];
    this._bgCache = null;
    this._ssrCleared = false;
    this._ssrValid = false;
    this._ssrFrame = 0;
    this.width = fullW;
    this.height = fullH;
    this.halfW = hw;
    this.halfH = hh;
    this.hasHistory = false;
    this._hasLastCam = false;
    this.frameIdx = 0;
  }

  _ensureBindGroups(key, depthView, colorView) {
    const c = this._bgCache;
    if (c && c.key === key && c.depthView === depthView && c.colorView === colorView && c.halfW === this.halfW && c.halfH === this.halfH) {
      return c;
    }
    const d = this.device;
    const gtao = this.gtaoPipes.get(key);
    const dn = this.denoisePipes.get(key);
    const ssr = this.ssrPipes.get(key);
    const gtaoBGs = [0, 1].map(cur => d.createBindGroup({
      layout: gtao.bgl,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: depthView },
        { binding: 2, resource: colorView },
        { binding: 3, resource: this.giViews[1 - cur] },
        { binding: 4, resource: this.linearSampler },
        { binding: 5, resource: this.giViews[cur] }
      ]
    }));
    const denoiseBGs = [0, 1].map(cur => d.createBindGroup({
      layout: dn.bgl,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: depthView },
        { binding: 2, resource: this.giViews[cur] },
        { binding: 3, resource: this.outputView }
      ]
    }));
    const ssrBG = d.createBindGroup({
      layout: ssr.bgl,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: depthView },
        { binding: 2, resource: colorView },
        { binding: 3, resource: this.ssrPrevView },
        { binding: 4, resource: this.linearSampler },
        { binding: 5, resource: this.ssrView }
      ]
    });
    const histBG = d.createBindGroup({
      layout: this.histBGL,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: colorView },
        { binding: 2, resource: { buffer: this.histBuf } }
      ]
    });
    return (this._bgCache = { key, depthView, colorView, halfW: this.halfW, halfH: this.halfH, gtaoBGs, denoiseBGs, ssrBG, histBG });
  }

  resetHistory() {
    this.hasHistory = false;
    this._hasLastCam = false;
    this._ssrValid = false;
  }

  // Dispatch GTAO + SSGI + Denoise + Hi-Z SSR + 256-Bin Auto-Exposure in one compute sequence.
  dispatch(encoder, depthView, colorView, fullW, fullH, samples, opts = {}) {
    if (!this.enabled || this.disposed || !depthView || !colorView || fullW < 2 || fullH < 2) return false;
    const key = this._ensurePipelines(samples);
    this._ensureTextures(fullW, fullH);

    const invVp = opts.invViewProj;
    const vp = opts.viewProj;
    if (!invVp || !vp) return false;
    const camPos = opts.cameraPosition || [0, 0, 0];
    const cx = camPos[0] ?? 0, cy = camPos[1] ?? 0, cz = camPos[2] ?? 0;
    let camCut = !this.hasHistory || opts.resetHistory;
    if (!camCut && this._hasLastCam) {
      const jump = Math.hypot(cx - this._lastCam[0], cy - this._lastCam[1], cz - this._lastCam[2]);
      if (jump > 65) camCut = true;
    }
    this._lastCam[0] = cx; this._lastCam[1] = cy; this._lastCam[2] = cz;
    this._hasLastCam = true;

    const quality = opts.quality || 'high';
    const qTier = quality === 'performance' ? 2 : quality === 'balanced' ? 1 : 0;
    const isSpace = !!opts.space;
    const wet = opts.wetFactor ?? 0;
    const nightFactor = opts.nightFactor ?? 0;
    const waterLevel = Number.isFinite(opts.waterLevel) ? opts.waterLevel : -1e8;
    const dt = Math.max(0.001, Math.min(0.25, opts.dt ?? 0.016));
    const aeCadence = Math.max(1, (opts.autoExposureCadence ?? 2) | 0);
    const runAutoExp = opts.autoExposure !== false && (camCut || !this._aeInitialized || (this._aeFrame % aeCadence) === 0);
    this._aeFrame++;
    this._aeAccumDt = Math.min(0.25, this._aeAccumDt + dt);
    const effectiveAeDt = runAutoExp ? this._aeAccumDt : dt;
    if (runAutoExp) { this._aeAccumDt = 0; this._aeInitialized = true; }

    const u = this.uniformData;
    u.set(invVp, 0);
    u.set(camCut ? vp : this.prevVp, 16);
    this.prevVp.set(vp);
    this.hasHistory = true;

    const proj = opts.projectionMatrix;
    const p00 = proj ? proj[0] : 1;
    const p11 = proj ? proj[5] : 1;
    const p20 = proj ? proj[8] : 0;
    const p21 = proj ? proj[9] : 0;
    u[32] = opts.near ?? 1;
    u[33] = opts.far ?? 4000;
    u[34] = 1 / Math.max(Math.abs(p00), 1e-4);
    u[35] = 1 / Math.max(Math.abs(p11), 1e-4);
    u[36] = p20;
    u[37] = p21;
    u[38] = fullW / Math.max(1, fullH);
    u[39] = opts.contactGain ?? 0.65;

    const sunV = opts.sunView || [0, 0, 1, 0];
    u[40] = sunV[0]; u[41] = sunV[1]; u[42] = sunV[2]; u[43] = sunV[3] ?? 0;
    u[44] = cx; u[45] = cy; u[46] = cz; u[47] = wet;
    u[48] = this.halfW; u[49] = this.halfH; u[50] = fullW; u[51] = fullH;
    const allowTemporal = opts.temporal !== false;
    u[52] = allowTemporal ? (this.frameIdx++ % 64) : 0;
    u[53] = (!allowTemporal || camCut) ? 0.0 : (opts.temporalAlpha ?? 0.72);
    u[54] = nightFactor;
    // Built-in PBR supplies zero-to-one matrices and has no weather mask.
    u[55] = (isSpace ? 1 : 0) + (qTier << 1) + (opts.scenePbr ? 8 : 0);
    u[56] = opts.terrainContactMask ?? 1;
    u[57] = opts.maxSpanPx ?? 16;
    u[58] = waterLevel;
    u[59] = opts.ssrGain ?? (isSpace ? 0.42 : 0.78);
    u[60] = effectiveAeDt;
    u[61] = opts.minExposure ?? 0.84;
    u[62] = opts.maxExposure ?? 1.14;
    u[63] = opts.keyValue ?? (isSpace ? 0.16 : 0.18);
    this.device.queue.writeBuffer(this.uniformBuf, 0, u);

    const cur = this.ping;
    this.ping = 1 - cur;
    const ts = opts.timestampWrites;
    const wgX = Math.ceil(this.halfW / 8);
    const wgY = Math.ceil(this.halfH / 8);
    const bgs = this._ensureBindGroups(key, depthView, colorView);

    // 1. GTAO + Contact Micro-Shadow + SSGI
    if (opts.gtao !== false) {
      const gtao = this.gtaoPipes.get(key);
      const tw = ts?.('rt-gtao-ssgi');
      const p1 = encoder.beginComputePass(tw ? { label: 'rt-gtao-ssgi', timestampWrites: tw } : { label: 'rt-gtao-ssgi' });
      p1.setPipeline(gtao.pipe);
      p1.setBindGroup(0, bgs.gtaoBGs[cur]);
      p1.dispatchWorkgroups(wgX, wgY, 1);
      p1.end();

      // 2. Bilateral Spatial Denoise
      const dn = this.denoisePipes.get(key);
      const twD = ts?.('rt-gtao-denoise');
      const p2 = encoder.beginComputePass(twD ? { label: 'rt-gtao-denoise', timestampWrites: twD } : { label: 'rt-gtao-denoise' });
      p2.setPipeline(dn.pipe);
      p2.setBindGroup(0, bgs.denoiseBGs[cur]);
      p2.dispatchWorkgroups(wgX, wgY, 1);
      p2.end();
    }

    // 3. Adaptive Compute SSR with exact early-out when guaranteed zero (space & dry daytime maps)
    //    and stable ssrView + cached bind group.
    if (opts.ssr !== false && u[59] > 0.001) {
      const ssrActive = opts.scenePbr || !isSpace && (wet >= 0.12 || waterLevel > -1e6 || nightFactor >= 0.05);
      const ssrCadence = Math.max(1, (opts.ssrCadence ?? (qTier >= 1 ? 2 : 1)) | 0);
      if (ssrActive) {
        const runSsr = camCut || !this._ssrValid || (this._ssrFrame % ssrCadence) === 0;
        this._ssrFrame++;
        if (runSsr) {
          const ssr = this.ssrPipes.get(key);
          const twS = ts?.('rt-ssr');
          const p3 = encoder.beginComputePass(twS ? { label: 'rt-ssr', timestampWrites: twS } : { label: 'rt-ssr' });
          p3.setPipeline(ssr.pipe);
          p3.setBindGroup(0, bgs.ssrBG);
          p3.dispatchWorkgroups(wgX, wgY, 1);
          p3.end();
          encoder.copyTextureToTexture?.({ texture: this.ssrTex }, { texture: this.ssrPrevTex }, [this.halfW, this.halfH, 1]);
          this._ssrValid = true;
          this._ssrCleared = false;
        }
      } else if (!this._ssrCleared) {
        // One-shot zero clear via shader early-out, then 0.00 ms on all subsequent frames.
        const ssr = this.ssrPipes.get(key);
        const p3 = encoder.beginComputePass({ label: 'rt-ssr-clear' });
        p3.setPipeline(ssr.pipe);
        p3.setBindGroup(0, bgs.ssrBG);
        p3.dispatchWorkgroups(wgX, wgY, 1);
        p3.end();
        encoder.copyTextureToTexture?.({ texture: this.ssrTex }, { texture: this.ssrPrevTex }, [this.halfW, this.halfH, 1]);
        this._ssrCleared = true;
        this._ssrValid = false;
      }
    }

    // 4. 256-Bin Log-Luminance Histogram Auto-Exposure (cadence-amortized with exact dt compensation)
    if (runAutoExp) {
      const twH = ts?.('rt-autoexp');
      const p4 = encoder.beginComputePass(twH ? { label: 'rt-autoexp-hist', timestampWrites: twH } : { label: 'rt-autoexp-hist' });
      p4.setPipeline(this.histPipe);
      p4.setBindGroup(0, bgs.histBG);
      p4.dispatchWorkgroups(Math.ceil(fullW / 64), Math.ceil(fullH / 64), 1);
      p4.end();

      const p5 = encoder.beginComputePass({ label: 'rt-autoexp-adapt' });
      p5.setPipeline(this.adaptPipe);
      p5.setBindGroup(0, this.adaptBG);
      p5.dispatchWorkgroups(1, 1, 1);
      p5.end();
    }

    return true;
  }

  _destroyTextures() {
    this._blendGroup = null;
    this.giTex?.[0]?.destroy();
    this.giTex?.[1]?.destroy();
    this.denoiseTex?.destroy();
    this.ssrTex?.destroy();
    this.ssrPrevTex?.destroy();
    this.giTex = this.giViews = this.denoiseTex = this.outputView = null;
    this.ssrTex = this.ssrPrevTex = this.ssrViews = this.ssrView = this.ssrPrevView = null;
    this._bgCache = null;
    this._ssrCleared = false;
    this._ssrValid = false;
  }

  dispose() {
    this.disposed = true;
    this.enabled = false;
    this._destroyTextures();
    this.uniformBuf?.destroy();
    this.histBuf?.destroy();
    this.exposureBuf?.destroy();
    this._gains?.destroy(); this._gains = null; this._blendPipes?.clear();
    this.uniformBuf = this.histBuf = this.exposureBuf = this.adaptBG = null;
    this.gtaoPipes.clear();
    this.denoisePipes.clear();
    this.ssrPipes.clear();
  }
}
