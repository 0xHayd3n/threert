// Real-Time 3D Incompressible Navier-Stokes Buoyant Smoke Solver & Volumetric Ray-Marcher (WebGPU).
// Ported from standard MacCormack + Jacobi 3D fluid solver and configured for Z-up world space:
//   1. Emitter/fire source injection + Boussinesq thermal buoyancy + ambient crosswind
//   2. 3D Vorticity (curl omega = grad x u) + Fedkiw Vorticity Confinement (Kelvin-Helmholtz curls)
//   3. 2nd-Order MacCormack Semi-Lagrangian Advection with min/max monotonicity clamping
//   4. Divergence + 12-iteration Jacobi Pressure Poisson Projection (Dirichlet open-air boundary)
//   5. Exact Velocity Projection (grad . u = 0)
//   6. Volumetric Ray-Marcher (SMOKE_RAYMARCH_WGSL) with Beer-Lambert sun self-shadowing,
//      dual-lobe Henyey-Greenstein scattering, and hot blackbody ember core at heat emitters.

export const SMOKE_NS_DEFAULTS = Object.freeze({
  nx: 48,
  ny: 48,
  nz: 64,
  jacobiIters: 12
});

// SimU uniform buffer: 6 * vec4f = 96 bytes
//   orgCell:  vec4f(ox, oy, oz, cellSize)
//   srcRad:   vec4f(sx, sy, sz, sourceRadius)
//   windDt:   vec4f(windX, windY, windZ, dt)
//   params:   vec4f(time, intensity, vorticityEps, buoyancy)
//   dimsPad:  vec4f(nx, ny, nz, dissipation)
//   colorTmp: vec4f(smokeR, smokeG, smokeB, heatRate)
export const SMOKE_SIM_UNIFORM_BYTES = 96;

const COMMON_NS = (nx, ny, nz) => `
struct SimU {
  orgCell: vec4f,
  srcRad: vec4f,
  windDt: vec4f,
  params: vec4f,
  dimsPad: vec4f,
  colorTmp: vec4f,
}
const DIM = vec3i(${nx}, ${ny}, ${nz});
const DIMF = vec3f(${nx}.0, ${ny}.0, ${nz}.0);

fn inBounds(c: vec3i) -> bool {
  return all(c >= vec3i(0)) && all(c < DIM);
}
fn clampC(c: vec3i) -> vec3i {
  return clamp(c, vec3i(0), DIM - vec3i(1));
}
fn cellPos(c: vec3i, org: vec3f, h: f32) -> vec3f {
  return org + (vec3f(c) + vec3f(0.5)) * h;
}
`;

export function buildSmokeShaders({ nx = SMOKE_NS_DEFAULTS.nx, ny = SMOKE_NS_DEFAULTS.ny, nz = SMOKE_NS_DEFAULTS.nz } = {}) {
  const C = COMMON_NS(nx, ny, nz);

  // Pass 1: Heat/smoke source injection + Boussinesq thermal buoyancy (+Z up) + ambient crosswind
  const inject = `
${C}
@group(0) @binding(0) var<uniform> u: SimU;
@group(0) @binding(1) var tVelIn: texture_3d<f32>;
@group(0) @binding(2) var tDenIn: texture_3d<f32>;
@group(0) @binding(3) var tVelOut: texture_storage_3d<rgba16float, write>;
@group(0) @binding(4) var tDenOut: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid);
  if (!inBounds(c)) { return; }
  let h = u.orgCell.w;
  let p = cellPos(c, u.orgCell.xyz, h);
  let dt = clamp(u.windDt.w, 0.0, 0.033);
  let t = u.params.x;

  var vel = textureLoad(tVelIn, c, 0).xyz;
  var den = textureLoad(tDenIn, c, 0); // x = smoke density, y = temperature, z = ember heat

  let gust = 0.85 + 0.22 * sin(t * 0.73 + p.y * 0.06) + 0.14 * cos(t * 1.41 - p.x * 0.05);
  let ambWind = u.windDt.xyz * gust;
  let rel = p - u.srcRad.xyz;
  let rDist = length(rel);
  let rSrc = max(u.srcRad.w, h * 1.5);
  let emitMask = exp(-(rDist * rDist) / max(rSrc * rSrc * 0.6, 0.01)) * u.params.y;

  // Inject hot rising plume (terrestrial) or radial zero-G helical swirling smoke (when abs(buoyancy) < 0.1)
  let zeroG = abs(u.params.w) < 0.1;
  if (emitMask > 0.002) {
    let dir3 = rel / max(rDist, 0.25);
    let swirl = vec3f(-rel.y, rel.x, 0.0) * (0.45 / max(rSrc, 1.0));
    if (zeroG) {
      let helix = vec3f(-dir3.y + dir3.z * 0.35, dir3.x - dir3.z * 0.25, sin(t * 2.7 + p.x * 0.08) * 0.45);
      let burst = (dir3 * 12.5 + helix * 8.5) * emitMask;
      vel += (burst + ambWind * 0.5) * dt * 2.6;
    } else {
      let jetZ = (14.0 + 4.5 * sin(t * 5.2 + p.x * 0.3)) * emitMask;
      vel += (vec3f(swirl.x, swirl.y, jetZ) + ambWind * 0.35) * dt * 3.0;
    }
    den.x = clamp(den.x + emitMask * 2.35 * dt, 0.0, 2.5);
    den.y = clamp(den.y + emitMask * 2.85 * dt, 0.0, 2.5);
    den.z = clamp(den.z + emitMask * u.colorTmp.w * 2.55 * dt, 0.0, 2.2);
  }

  // Boussinesq thermal buoyancy (+Z up on terrestrial scenes; radial curl dispersion in zero-G)
  if (!zeroG) {
    let buoy = u.params.w * (den.y * 1.35 - den.x * 0.14);
    vel.z += buoy * dt;
    let entrain = clamp(dt * 0.75 * (1.0 - clamp(den.x * 0.45, 0.0, 0.7)), 0.0, 0.35);
    vel = mix(vel, ambWind, entrain);
  } else {
    vel *= exp(-0.42 * dt);
    vel += ambWind * (0.35 * dt);
  }

  // Soft dissipation & ember cooling
  let damp = exp(-u.dimsPad.w * dt);
  den.x *= damp;
  den.y *= exp(-u.dimsPad.w * 1.35 * dt);
  den.z *= exp(-2.2 * dt);

  // Zero-out outer top/side sponge margin so plumes leave cleanly without reflection
  if (c.x == 0 || c.x == DIM.x - 1 || c.y == 0 || c.y == DIM.y - 1 || c.z == DIM.z - 1 || (zeroG && c.z == 0)) {
    den *= 0.25;
  }
  if (!zeroG && c.z == 0) {
    vel.z = max(vel.z, 0.0);
  }

  textureStore(tVelOut, c, vec4f(vel, 0.0));
  textureStore(tDenOut, c, den);
}
`;

  // Pass 2: 3D Vorticity (curl omega = grad x u)
  const curl = `
${C}
@group(0) @binding(0) var<uniform> u: SimU;
@group(0) @binding(1) var tVel: texture_3d<f32>;
@group(0) @binding(2) var tCurlOut: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid);
  if (!inBounds(c)) { return; }
  let inv2h = 0.5 / max(u.orgCell.w, 0.01);
  let vL = textureLoad(tVel, clampC(c - vec3i(1, 0, 0)), 0).xyz;
  let vR = textureLoad(tVel, clampC(c + vec3i(1, 0, 0)), 0).xyz;
  let vD = textureLoad(tVel, clampC(c - vec3i(0, 1, 0)), 0).xyz;
  let vU = textureLoad(tVel, clampC(c + vec3i(0, 1, 0)), 0).xyz;
  let vB = textureLoad(tVel, clampC(c - vec3i(0, 0, 1)), 0).xyz;
  let vF = textureLoad(tVel, clampC(c + vec3i(0, 0, 1)), 0).xyz;
  let w = vec3f(
    (vU.z - vD.z) - (vF.y - vB.y),
    (vF.x - vB.x) - (vR.z - vL.z),
    (vR.y - vL.y) - (vU.x - vD.x)
  ) * inv2h;
  textureStore(tCurlOut, c, vec4f(w, length(w)));
}
`;

  // Pass 3: Fedkiw Vorticity Confinement + 2nd-order MacCormack Semi-Lagrangian Advection with min/max clamping
  const advect = `
${C}
@group(0) @binding(0) var<uniform> u: SimU;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var tVelIn: texture_3d<f32>;
@group(0) @binding(3) var tDenIn: texture_3d<f32>;
@group(0) @binding(4) var tCurl: texture_3d<f32>;
@group(0) @binding(5) var tVelOut: texture_storage_3d<rgba16float, write>;
@group(0) @binding(6) var tDenOut: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid);
  if (!inBounds(c)) { return; }
  let h = max(u.orgCell.w, 0.01);
  let dt = clamp(u.windDt.w, 0.0, 0.033);
  let uvw = (vec3f(c) + 0.5) / DIMF;

  var v0 = textureLoad(tVelIn, c, 0).xyz;
  // Fedkiw vorticity confinement force restores sharp Kelvin-Helmholtz billows
  let cL = textureLoad(tCurl, clampC(c - vec3i(1, 0, 0)), 0).w;
  let cR = textureLoad(tCurl, clampC(c + vec3i(1, 0, 0)), 0).w;
  let cD = textureLoad(tCurl, clampC(c - vec3i(0, 1, 0)), 0).w;
  let cU = textureLoad(tCurl, clampC(c + vec3i(0, 1, 0)), 0).w;
  let cB = textureLoad(tCurl, clampC(c - vec3i(0, 0, 1)), 0).w;
  let cF = textureLoad(tCurl, clampC(c + vec3i(0, 0, 1)), 0).w;
  let gradW = vec3f(cR - cL, cU - cD, cF - cB) * (0.5 / h);
  let gLen = length(gradW);
  if (gLen > 1e-4) {
    let N = gradW / gLen;
    let omega = textureLoad(tCurl, c, 0).xyz;
    v0 += cross(N, omega) * (u.params.z * h * dt);
  }

  // MacCormack 2nd-order back-and-forth advection with monotonic clamping
  let stepBack = (v0 * dt) / (h * DIMF);
  let backUvw = clamp(uvw - stepBack, vec3f(0.002), vec3f(0.998));
  let vBack = textureSampleLevel(tVelIn, smp, backUvw, 0.0).xyz;
  let dBack = textureSampleLevel(tDenIn, smp, backUvw, 0.0);

  let fwdUvw = clamp(backUvw + (vBack * dt) / (h * DIMF), vec3f(0.002), vec3f(0.998));
  let vErr = textureLoad(tVelIn, c, 0).xyz - textureSampleLevel(tVelIn, smp, fwdUvw, 0.0).xyz;
  let dErr = textureLoad(tDenIn, c, 0) - textureSampleLevel(tDenIn, smp, fwdUvw, 0.0);

  // Clamp MacCormack correction against local 2x2x2 neighborhood min/max (prevents overshoot/ringing)
  let baseC = vec3i(floor(backUvw * DIMF - 0.5));
  var dMin = vec4f(1e9);
  var dMax = vec4f(-1e9);
  for (var dz = 0; dz <= 1; dz++) {
    for (var dy = 0; dy <= 1; dy++) {
      for (var dx = 0; dx <= 1; dx++) {
        let s = textureLoad(tDenIn, clampC(baseC + vec3i(dx, dy, dz)), 0);
        dMin = min(dMin, s);
        dMax = max(dMax, s);
      }
    }
  }
  let vAdv = vBack + 0.5 * vErr;
  let dAdv = clamp(dBack + 0.5 * dErr, dMin, dMax);

  textureStore(tVelOut, c, vec4f(vAdv, 0.0));
  textureStore(tDenOut, c, max(dAdv, vec4f(0.0)));
}
`;

  // Pass 4: Velocity divergence
  const divergence = `
${C}
@group(0) @binding(0) var<uniform> u: SimU;
@group(0) @binding(1) var tVel: texture_3d<f32>;
@group(0) @binding(2) var tDivOut: texture_storage_3d<r32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid);
  if (!inBounds(c)) { return; }
  let inv2h = 0.5 / max(u.orgCell.w, 0.01);
  let vL = textureLoad(tVel, clampC(c - vec3i(1, 0, 0)), 0).x;
  let vR = textureLoad(tVel, clampC(c + vec3i(1, 0, 0)), 0).x;
  let vD = textureLoad(tVel, clampC(c - vec3i(0, 1, 0)), 0).y;
  let vU = textureLoad(tVel, clampC(c + vec3i(0, 1, 0)), 0).y;
  let vB = textureLoad(tVel, clampC(c - vec3i(0, 0, 1)), 0).z;
  let vF = textureLoad(tVel, clampC(c + vec3i(0, 0, 1)), 0).z;
  let div = ((vR - vL) + (vU - vD) + (vF - vB)) * inv2h;
  textureStore(tDivOut, c, vec4f(div, 0.0, 0.0, 0.0));
}
`;

  // Pass 5: Jacobi Pressure Poisson Projection (incompressibility)
  const jacobi = `
${C}
@group(0) @binding(0) var<uniform> u: SimU;
@group(0) @binding(1) var tPIn: texture_3d<f32>;
@group(0) @binding(2) var tDiv: texture_3d<f32>;
@group(0) @binding(3) var tPOut: texture_storage_3d<r32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid);
  if (!inBounds(c)) { return; }
  if (c.x == 0 || c.x == DIM.x - 1 || c.y == 0 || c.y == DIM.y - 1 || c.z == DIM.z - 1) {
    textureStore(tPOut, c, vec4f(0.0));
    return;
  }
  let h = max(u.orgCell.w, 0.01);
  let pL = textureLoad(tPIn, clampC(c - vec3i(1, 0, 0)), 0).x;
  let pR = textureLoad(tPIn, clampC(c + vec3i(1, 0, 0)), 0).x;
  let pD = textureLoad(tPIn, clampC(c - vec3i(0, 1, 0)), 0).x;
  let pU = textureLoad(tPIn, clampC(c + vec3i(0, 1, 0)), 0).x;
  let pB = textureLoad(tPIn, clampC(c - vec3i(0, 0, 1)), 0).x;
  let pF = textureLoad(tPIn, clampC(c + vec3i(0, 0, 1)), 0).x;
  let div = textureLoad(tDiv, c, 0).x;
  let pNext = (pL + pR + pD + pU + pB + pF - div * h * h) * (1.0 / 6.0);
  textureStore(tPOut, c, vec4f(pNext, 0.0, 0.0, 0.0));
}
`;

  // Pass 6: Subtract pressure gradient -> divergence-free velocity field (grad . u = 0)
  const project = `
${C}
@group(0) @binding(0) var<uniform> u: SimU;
@group(0) @binding(1) var tVelIn: texture_3d<f32>;
@group(0) @binding(2) var tP: texture_3d<f32>;
@group(0) @binding(3) var tVelOut: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid);
  if (!inBounds(c)) { return; }
  let inv2h = 0.5 / max(u.orgCell.w, 0.01);
  let pL = textureLoad(tP, clampC(c - vec3i(1, 0, 0)), 0).x;
  let pR = textureLoad(tP, clampC(c + vec3i(1, 0, 0)), 0).x;
  let pD = textureLoad(tP, clampC(c - vec3i(0, 1, 0)), 0).x;
  let pU = textureLoad(tP, clampC(c + vec3i(0, 1, 0)), 0).x;
  let pB = textureLoad(tP, clampC(c - vec3i(0, 0, 1)), 0).x;
  let pF = textureLoad(tP, clampC(c + vec3i(0, 0, 1)), 0).x;
  let vel = textureLoad(tVelIn, c, 0).xyz - vec3f(pR - pL, pU - pD, pF - pB) * inv2h;
  textureStore(tVelOut, c, vec4f(vel, 0.0));
}
`;

  return { inject, curl, advect, divergence, jacobi, project };
}

// Volumetric Ray-Marcher WGSL for rendering the 3D Navier-Stokes smoke density + ember field
// with 6-step Beer-Lambert sun self-shadowing, dual-lobe Henyey-Greenstein scattering & blackbody glow.
export const SMOKE_RAYMARCH_WGSL = `
struct SmokeRenderU {
  invViewProj: mat4x4f,
  camPosFar: vec4f,
  boxMin: vec4f,
  boxMax: vec4f,
  sunDirG: vec4f,
  sunCol: vec4f,
  ambCol: vec4f,
  albedoSigma: vec4f,
  blastPosRad: vec4f,
  blastColInt: vec4f,
}

@group(0) @binding(0) var<uniform> R: SmokeRenderU;
@group(0) @binding(1) var tDen: texture_3d<f32>;
@group(0) @binding(2) var smp: sampler;

struct VOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f }

@vertex fn vs(@builtin(vertex_index) i: u32) -> VOut {
  let xy = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return VOut(vec4f(xy * 2.0 - 1.0, 0.0, 1.0), vec2f(xy.x, 1.0 - xy.y));
}

fn hg(c: f32, g: f32) -> f32 {
  let g2 = g * g;
  return (1.0 - g2) / (4.0 * 3.14159265 * pow(max(0.01, 1.0 + g2 - 2.0 * g * c), 1.5));
}

fn emberBlackbody(heat: f32) -> vec3f {
  let h = clamp(heat, 0.0, 2.0);
  return vec3f(1.8 * h, 0.55 * h * h, 0.08 * h * h * h);
}

@fragment fn fs(v: VOut) -> @location(0) vec4f {
  let ndc = vec2f(v.uv.x * 2.0 - 1.0, 1.0 - v.uv.y * 2.0);
  let farH = R.invViewProj * vec4f(ndc, 1.0, 1.0);
  let farW = farH.xyz / max(abs(farH.w), 1e-5);
  let ro = R.camPosFar.xyz;
  let rd = normalize(farW - ro);

  // Ray-AABB intersection with smoke domain
  let invRd = 1.0 / select(rd, vec3f(1e-5), abs(rd) < vec3f(1e-5));
  let t0 = (R.boxMin.xyz - ro) * invRd;
  let t1 = (R.boxMax.xyz - ro) * invRd;
  let tNear = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
  let tFar = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
  let tStart = max(tNear, 0.0);
  if (tStart >= tFar) { return vec4f(0.0); }

  let steps = 40;
  let dt = (tFar - tStart) / f32(steps);
  let boxExt = max(R.boxMax.xyz - R.boxMin.xyz, vec3f(0.01));
  let sunDir = normalize(R.sunDirG.xyz);
  let phase = 0.72 * hg(dot(rd, sunDir), R.sunDirG.w) + 0.28 * hg(dot(rd, sunDir), -0.30);

  var accum = vec3f(0.0);
  var trans = 1.0;
  let sigmaT = R.albedoSigma.w;

  for (var i = 0; i < steps; i++) {
    if (trans < 0.02) { break; }
    let t = tStart + (f32(i) + 0.5) * dt;
    let p = ro + rd * t;
    let uvw = (p - R.boxMin.xyz) / boxExt;
    let sampleVal = textureSampleLevel(tDen, smp, uvw, 0.0);
    let den = sampleVal.x;
    if (den > 0.005) {
      // 6-step Beer-Lambert overhead sun self-shadowing
      var tauSun = 0.0;
      let sunStep = length(boxExt) * 0.055;
      for (var s = 1; s <= 6; s++) {
        let suvw = (p + sunDir * (f32(s) * sunStep) - R.boxMin.xyz) / boxExt;
        if (any(suvw < vec3f(0.0)) || any(suvw > vec3f(1.0))) { break; }
        tauSun += textureSampleLevel(tDen, smp, suvw, 0.0).x * sigmaT * sunStep;
      }
      let sunTrans = exp(-tauSun);
      let multiScat = 0.35 + 0.65 * exp(-tauSun * 0.28);
      var localLight = vec3f(0.0);
      if (R.blastColInt.w > 0.005 && R.blastPosRad.w > 1.0) {
        let toB = R.blastPosRad.xyz - p;
        let bd = length(toB);
        if (bd < R.blastPosRad.w) {
          let att = 1.0 - bd / R.blastPosRad.w;
          let bPhase = 0.55 + 0.95 * hg(dot(rd, toB / max(bd, 0.01)), 0.42);
          localLight = R.blastColInt.rgb * (R.blastColInt.w * att * att * bPhase);
        }
      }
      let scatter = R.albedoSigma.rgb * (R.sunCol.rgb * sunTrans * (0.45 + 1.25 * phase) + R.ambCol.rgb * multiScat + localLight);
      let emit = emberBlackbody(sampleVal.z) * 1.65;
      let stepExt = den * sigmaT * dt;
      let stepT = exp(-stepExt);
      accum += trans * (scatter + emit) * (1.0 - stepT);
      trans *= stepT;
    }
  }
  return vec4f(accum, 1.0 - trans);
}
`;

export class NavierStokesSmokePlume {
  constructor(device, opts = {}) {
    this.device = device;
    this.nx = opts.nx ?? SMOKE_NS_DEFAULTS.nx;
    this.ny = opts.ny ?? SMOKE_NS_DEFAULTS.ny;
    this.nz = opts.nz ?? SMOKE_NS_DEFAULTS.nz;
    this.jacobiIters = opts.jacobiIters ?? SMOKE_NS_DEFAULTS.jacobiIters;
    this.uniformData = new Float32Array(SMOKE_SIM_UNIFORM_BYTES / 4);
    this.enabled = false;
    this.disposed = false;
    this.clock = 0;
    this.init();
  }

  init() {
    const d = this.device;
    if (!d?.createComputePipeline) return;
    try {
      this.uniformBuf = d.createBuffer({
        label: 'smoke-ns-uniforms',
        size: SMOKE_SIM_UNIFORM_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
      });
      const mk3d = (label, format) => d.createTexture({
        label,
        size: [this.nx, this.ny, this.nz],
        dimension: '3d',
        format,
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST
      });
      this.vel = [mk3d('smoke-vel-a', 'rgba16float'), mk3d('smoke-vel-b', 'rgba16float')];
      this.den = [mk3d('smoke-den-a', 'rgba16float'), mk3d('smoke-den-b', 'rgba16float')];
      this.curl = mk3d('smoke-curl', 'rgba16float');
      this.div = mk3d('smoke-div', 'r32float');
      this.pres = [mk3d('smoke-pres-a', 'r32float'), mk3d('smoke-pres-b', 'r32float')];

      this.velV = this.vel.map(t => t.createView());
      this.denV = this.den.map(t => t.createView());
      this.curlV = this.curl.createView();
      this.divV = this.div.createView();
      this.presV = this.pres.map(t => t.createView());
      this.sampler = d.createSampler({ magFilter: 'linear', minFilter: 'linear' });

      const S = buildSmokeShaders({ nx: this.nx, ny: this.ny, nz: this.nz });
      const C = GPUShaderStage.COMPUTE;
      const ubo = binding => ({ binding, visibility: C, buffer: { type: 'uniform' } });
      const t3f = binding => ({ binding, visibility: C, texture: { viewDimension: '3d', sampleType: 'float' } });
      const t3u = binding => ({ binding, visibility: C, texture: { viewDimension: '3d', sampleType: 'unfilterable-float' } });
      const s3 = (binding, format) => ({ binding, visibility: C, storageTexture: { access: 'write-only', format, viewDimension: '3d' } });
      const mkPipe = (label, code, entries) => {
        const bgl = d.createBindGroupLayout({ label: label + '-bgl', entries });
        const pipe = d.createComputePipeline({
          label,
          layout: d.createPipelineLayout({ label: label + '-pl', bindGroupLayouts: [bgl] }),
          compute: { module: d.createShaderModule({ label: label + '-wgsl', code }), entryPoint: 'main' }
        });
        return { bgl, pipe };
      };
      const inj = mkPipe('smoke-ns-inject', S.inject, [ubo(0), t3f(1), t3f(2), s3(3, 'rgba16float'), s3(4, 'rgba16float')]);
      const crl = mkPipe('smoke-ns-curl', S.curl, [ubo(0), t3f(1), s3(2, 'rgba16float')]);
      const adv = mkPipe('smoke-ns-advect', S.advect, [ubo(0), { binding: 1, visibility: C, sampler: { type: 'filtering' } }, t3f(2), t3f(3), t3f(4), s3(5, 'rgba16float'), s3(6, 'rgba16float')]);
      const div = mkPipe('smoke-ns-div', S.divergence, [ubo(0), t3f(1), s3(2, 'r32float')]);
      const jac = mkPipe('smoke-ns-jacobi', S.jacobi, [ubo(0), t3u(1), t3u(2), s3(3, 'r32float')]);
      const prj = mkPipe('smoke-ns-project', S.project, [ubo(0), t3f(1), t3u(2), s3(3, 'rgba16float')]);
      this.injectPipe = inj.pipe;
      this.curlPipe = crl.pipe;
      this.advectPipe = adv.pipe;
      this.divPipe = div.pipe;
      this.jacobiPipe = jac.pipe;
      this.projectPipe = prj.pipe;

      this.injectBG = d.createBindGroup({
        layout: inj.bgl,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf } },
          { binding: 1, resource: this.velV[0] },
          { binding: 2, resource: this.denV[0] },
          { binding: 3, resource: this.velV[1] },
          { binding: 4, resource: this.denV[1] }
        ]
      });
      this.curlBG = d.createBindGroup({
        layout: crl.bgl,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf } },
          { binding: 1, resource: this.velV[1] },
          { binding: 2, resource: this.curlV }
        ]
      });
      this.advectBG = d.createBindGroup({
        layout: adv.bgl,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf } },
          { binding: 1, resource: this.sampler },
          { binding: 2, resource: this.velV[1] },
          { binding: 3, resource: this.denV[1] },
          { binding: 4, resource: this.curlV },
          { binding: 5, resource: this.velV[0] },
          { binding: 6, resource: this.denV[0] }
        ]
      });
      this.divBG = d.createBindGroup({
        layout: div.bgl,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf } },
          { binding: 1, resource: this.velV[0] },
          { binding: 2, resource: this.divV }
        ]
      });
      this.jacobiBG = [0, 1].map(p =>
        d.createBindGroup({
          layout: jac.bgl,
          entries: [
            { binding: 0, resource: { buffer: this.uniformBuf } },
            { binding: 1, resource: this.presV[p] },
            { binding: 2, resource: this.divV },
            { binding: 3, resource: this.presV[1 - p] }
          ]
        })
      );
      this.projectBG = [0, 1].map(p =>
        d.createBindGroup({
          layout: prj.bgl,
          entries: [
            { binding: 0, resource: { buffer: this.uniformBuf } },
            { binding: 1, resource: this.velV[0] },
            { binding: 2, resource: this.presV[p] },
            { binding: 3, resource: this.velV[1] }
          ]
        })
      );
      this.densityView = this.denV[0];
      this.renderUniformBuf = d.createBuffer({ size: 256 * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.renderUniformData = new Float32Array(64);
      this.drawSlot = 0;
      this.renderSampler = d.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', addressModeW: 'clamp-to-edge' });
      this.renderMod = d.createShaderModule({ label: 'smoke-ns-raymarch', code: SMOKE_RAYMARCH_WGSL });
      this.renderBGL = d.createBindGroupLayout({
        label: 'smoke-ns-draw-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', hasDynamicOffset: true } },
          { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '3d' } },
          { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } }
        ]
      });
      this.renderPL = d.createPipelineLayout({ label: 'smoke-ns-draw-pl', bindGroupLayouts: [this.renderBGL] });
      this.renderBG = d.createBindGroup({
        layout: this.renderBGL,
        entries: [
          { binding: 0, resource: { buffer: this.renderUniformBuf, size: 256 } },
          { binding: 1, resource: this.densityView },
          { binding: 2, resource: this.renderSampler }
        ]
      });
      this.renderPipes = new Map();
      this.lastOrigin = [-36, -36, 0];
      this.lastCellSize = 1.5;
      this.enabled = true;
    } catch {
      this.dispose();
    }
  }

  step(encoder, {
    dt = 1 / 60,
    origin = [-36, -36, 0],
    cellSize = 1.5,
    source = [0, 0, 6],
    sourceRadius = 5.5,
    wind = [8, 2, 0],
    intensity = 1.0,
    vorticity = 2.4,
    buoyancy = 16.0,
    dissipation = 0.22,
    heatRate = 1.0,
    timestampWrites = null
  } = {}) {
    if (!this.enabled || this.disposed || !(dt > 0)) return false;
    const stepDt = Math.min(dt, 0.033);
    this.clock += stepDt;
    this.lastOrigin = origin;
    this.lastCellSize = cellSize;
    const u = this.uniformData;
    u[0] = origin[0]; u[1] = origin[1]; u[2] = origin[2]; u[3] = cellSize;
    u[4] = source[0]; u[5] = source[1]; u[6] = source[2]; u[7] = sourceRadius;
    u[8] = wind[0]; u[9] = wind[1]; u[10] = wind[2]; u[11] = stepDt;
    u[12] = this.clock; u[13] = intensity; u[14] = vorticity; u[15] = buoyancy;
    u[16] = this.nx; u[17] = this.ny; u[18] = this.nz; u[19] = dissipation;
    u[20] = 0.14; u[21] = 0.13; u[22] = 0.12; u[23] = heatRate;
    this.device.queue.writeBuffer(this.uniformBuf, 0, u);

    const gx = Math.ceil(this.nx / 4), gy = Math.ceil(this.ny / 4), gz = Math.ceil(this.nz / 4);
    const run = (label, pipe, bg) => {
      const tw = timestampWrites?.('smoke-ns');
      const p = encoder.beginComputePass(tw ? { label, timestampWrites: tw } : { label });
      p.setPipeline(pipe);
      p.setBindGroup(0, bg);
      p.dispatchWorkgroups(gx, gy, gz);
      p.end();
    };
    // vel0,den0 -> inject -> vel1,den1 -> curl -> advect -> vel0,den0 -> div -> jacobi -> project -> vel1 -> copy/project
    run('smoke-inject', this.injectPipe, this.injectBG);
    run('smoke-curl', this.curlPipe, this.curlBG);
    run('smoke-advect', this.advectPipe, this.advectBG);
    run('smoke-div', this.divPipe, this.divBG);
    let pCur = 0;
    for (let i = 0; i < this.jacobiIters; i++) {
      run('smoke-jacobi', this.jacobiPipe, this.jacobiBG[pCur]);
      pCur = 1 - pCur;
    }
    run('smoke-project', this.projectPipe, this.projectBG[pCur]);
    // Copy projected vel[1] -> vel[0] for next frame's inject pass
    encoder.copyTextureToTexture({ texture: this.vel[1] }, { texture: this.vel[0] }, [this.nx, this.ny, this.nz]);
    this.densityView = this.denV[0];
    return true;
  }

  draw(pass, camera, {
    format = 'bgra8unorm',
    colorFormats = null,
    depthFormat = null,
    sampleCount = 1,
    sunDir = [0.5, 0.3, 0.8],
    sunColor = [1.1, 0.96, 0.78],
    ambientColor = [0.22, 0.25, 0.30],
    albedo = [0.20, 0.19, 0.18],
    sigmaT = 0.055,
    g = 0.62,
    origin = null,
    cellSize = null,
    blastLight = null,
    flipY = true
  } = {}) {
    if (!this.enabled || this.disposed || !this.densityView || !camera) return false;
    const fmts = colorFormats?.length ? colorFormats : [format];
    const key = `${fmts.join(',')}:${depthFormat || 'none'}:${sampleCount}`;
    let pipe = this.renderPipes.get(key);
    if (!pipe) {
      const targets = fmts.map((fmt, i) => i === 0 ? {
        format: fmt,
        blend: {
          color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
          alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' }
        }
      } : { format: fmt, writeMask: 0 });
      pipe = this.device.createRenderPipeline({
        label: 'smoke-ns-draw-' + key,
        layout: this.renderPL,
        vertex: { module: this.renderMod, entryPoint: 'vs' },
        fragment: {
          module: this.renderMod,
          entryPoint: 'fs',
          targets
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        ...(depthFormat ? { depthStencil: { format: depthFormat, depthWriteEnabled: false, depthCompare: 'always' } } : {}),
        multisample: { count: sampleCount }
      });
      this.renderPipes.set(key, pipe);
    }
    const org = origin || this.lastOrigin || [-36, -36, 0];
    const cs = cellSize || this.lastCellSize || 1.5;
    // Build inv(proj * view) directly from camera matrices; match GPURenderer flipped-Y clip convention
    const m = camera.projectionMatrix.clone().multiply(camera.matrixWorldInverse).invert().elements;
    const u = this.renderUniformData;
    for (let i = 0; i < 16; i++) u[i] = (flipY && i >= 4 && i < 8) ? -m[i] : m[i];
    u[16] = camera.position.x; u[17] = camera.position.y; u[18] = camera.position.z; u[19] = camera.far || 4000;
    u[20] = org[0]; u[21] = org[1]; u[22] = org[2]; u[23] = 0;
    u[24] = org[0] + this.nx * cs; u[25] = org[1] + this.ny * cs; u[26] = org[2] + this.nz * cs; u[27] = 0;
    u[28] = sunDir[0]; u[29] = sunDir[1]; u[30] = sunDir[2]; u[31] = g;
    u[32] = sunColor[0]; u[33] = sunColor[1]; u[34] = sunColor[2]; u[35] = 1;
    u[36] = ambientColor[0]; u[37] = ambientColor[1]; u[38] = ambientColor[2]; u[39] = 1;
    u[40] = albedo[0]; u[41] = albedo[1]; u[42] = albedo[2]; u[43] = sigmaT;
    if (blastLight && blastLight.intensity > 0.005 && blastLight.radius > 1) {
      u[44] = blastLight.x || 0; u[45] = blastLight.y || 0; u[46] = blastLight.z || 0; u[47] = blastLight.radius;
      u[48] = blastLight.r ?? 1.0; u[49] = blastLight.g ?? 0.55; u[50] = blastLight.b ?? 0.18; u[51] = blastLight.intensity;
    } else {
      u[44] = 0; u[45] = 0; u[46] = 0; u[47] = 0;
      u[48] = 0; u[49] = 0; u[50] = 0; u[51] = 0;
    }
    const slot = ((this.drawSlot = (this.drawSlot || 0) + 1) & 3) * 256;
    this.device.queue.writeBuffer(this.renderUniformBuf, slot, u, 0, 52);
    pass.setPipeline(pipe);
    pass.setBindGroup(0, this.renderBG, [slot]);
    pass.draw(3);
    return true;
  }

  dispose() {
    this.disposed = true;
    this.enabled = false;
    this.uniformBuf?.destroy();
    this.renderUniformBuf?.destroy();
    this.vel?.[0]?.destroy(); this.vel?.[1]?.destroy();
    this.den?.[0]?.destroy(); this.den?.[1]?.destroy();
    this.curl?.destroy();
    this.div?.destroy();
    this.pres?.[0]?.destroy(); this.pres?.[1]?.destroy();
    this.uniformBuf = this.renderUniformBuf = this.vel = this.den = this.curl = this.div = this.pres = null;
    this.renderPipes?.clear();
  }
}
