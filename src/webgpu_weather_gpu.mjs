// GPU-Simulated & Workgroup-Compacted High-Density Weather Particle Engine (WebGPU).
// Ported from Lagrangian OU turbulence & optical streak math:
//   1. WEATHER_SIM_WGSL:   Lagrangian turbulent flight (mean wind + 1.5s Ornstein-Uhlenbeck
//                          turbulent velocity + size-dependent fall + camera-box toroidal wrap
//                          + optional 3D world-SDF ground/building impact respawn).
//   2. WEATHER_CULL_WGSL:  Workgroup shared-memory frustum compaction (64x fewer global atomics)
//                          emitting DrawIndirect arguments (6 verts x visibleCount) with zero CPU readback.
//   3. WEATHER_RENDER_WGSL: Clumped tumbling snow (4-lobe ice clumps + HG g=0.62 forward scatter)
//                          and optical area-conserving motion-smeared rain streaks.
import { extractFrustumPlanes } from './webgpu_cull.mjs';
import { weatherOpticalHelpers } from './webgpu_weather_fx.mjs';

export const WEATHER_GPU_DEFAULTS = Object.freeze({
  count: 24576,
  boxX: 520,
  boxY: 520,
  boxZ: 240
});

// Uniform layout (16 * vec4f = 256 B):
//   planes[6]:   array<vec4f, 6> (96 B)
//   centerDt:    vec4f(cx, cy, cz, dt)
//   boxSizeMode: vec4f(boxX, boxY, boxZ, mode)     // 1=rain, 2=snow, 3=sand, 4=ash
//   windGust:    vec4f(windX, windY, gustStrength, time)
//   countSdf:    vec4f(count, sdfEnabled, power, seedOffset)
//   sdfOrg:      vec4f(ox, oy, oz, sdfMin)
//   sdfExt:      vec4f(ex, ey, ez, sdfMax)
//   camPosPad:   vec4f(camX, camY, camZ, minDist)
export const WEATHER_SIM_UNIFORM_BYTES = 256;

// Particle struct: 2 * vec4f = 32 bytes/particle
//   posSize: vec4f(wx, wy, wz, sizeNorm)
//   velSeed: vec4f(vx, vy, vz, phaseSeed)

export const WEATHER_SIM_WGSL = `
struct WeatherU {
  planes: array<vec4f, 6>,
  centerDt: vec4f,
  boxSizeMode: vec4f,
  windGust: vec4f,
  countSdf: vec4f,
  sdfOrg: vec4f,
  sdfExt: vec4f,
  camPosPad: vec4f,
}

struct Particle {
  posSize: vec4f,
  velSeed: vec4f,
}

@group(0) @binding(0) var<uniform> U: WeatherU;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(2) var worldSdfT: texture_3d<f32>;
@group(0) @binding(3) var worldSdfS: sampler;

fn h11(n: f32) -> f32 { return fract(sin(n) * 43758.5453123); }

fn wrapAxis(val: f32, center: f32, span: f32) -> f32 {
  let half = span * 0.5;
  var d = val - center;
  d = d - span * floor((d + half) / span);
  return center + d;
}

fn sampleSdf(p: vec3f) -> f32 {
  let uvw = (p - U.sdfOrg.xyz) / max(U.sdfExt.xyz, vec3f(1.0));
  if (any(uvw < vec3f(0.005)) || any(uvw > vec3f(0.995))) { return 100.0; }
  return mix(U.sdfOrg.w, U.sdfExt.w, textureSampleLevel(worldSdfT, worldSdfS, uvw, 0.0).r);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let id = gid.x;
  let count = u32(U.countSdf.x);
  if (id >= count) { return; }

  let dt = clamp(U.centerDt.w, 0.0, 0.05);
  var p = particles[id];
  let mode = U.boxSizeMode.w;
  let sz = p.posSize.w;
  let seed = p.velSeed.w;

  if (dt > 0.0) {
    // Lagrangian Ornstein-Uhlenbeck turbulent velocity (1.5 s velocity correlation memory)
    let tau = 1.5;
    let decay = exp(-dt / tau);
    let tNow = U.windGust.w;
    let wRaw = U.windGust.xy;
    let wRawLen = max(length(wRaw), 0.01);
    let wDir = select(vec2f(0.86, 0.51), wRaw / wRawLen, wRawLen > 0.25);
    let along = dot(p.posSize.xy, wDir);
    let across = dot(p.posSize.xy, vec2f(-wDir.y, wDir.x));
    let frontWave = 0.5 + 0.5 * sin(along * 0.014 - tNow * 0.44 + sin(across * 0.008 + tNow * 0.17) * 1.1);
    let gustMul = 0.68 + 0.92 * frontWave * clamp(U.windGust.z, 0.2, 1.5);

    // Snow split: seed < 0.045 sweeping whiteout squall sheets, rest figure-eight fluttering clumps.
    // Sand split: seed < 0.045 billowing dust ribbons, rest fine fast sand grit.
    // Ash split: seed > 0.70 spiraling convective glowing embers, rest tumbling ash flakes.
    let isSnow = mode >= 1.5 && mode < 2.5;
    let isSand = mode >= 2.5 && mode < 3.5;
    let isAsh = mode >= 3.5;
    let isSnowSheet = isSnow && seed < 0.045;
    let isDustBillow = isSand && seed < 0.045;
    let isEmber = isAsh && seed > 0.70;
    let sigma = U.windGust.z * select(select(24.0, 14.0, mode < 2.5), 7.5, mode < 1.5) * (0.7 + 0.6 * frontWave);
    let tStep = floor(tNow * 20.0) + f32(id) * 0.137;
    let randV = vec3f(
      h11(tStep + seed * 31.7) - 0.5,
      h11(tStep + seed * 73.1 + 19.3) - 0.5,
      (h11(tStep + seed * 113.9 + 7.1) - 0.5) * select(0.55, 0.9, isSand || isAsh)
    ) * (sigma * sqrt(max(1.0 - decay * decay, 0.0)));

    var fall = select(select(12.0 + 10.0 * sz, 26.0 + 24.0 * sz, mode < 2.5), 255.0 + 105.0 * sz, mode < 1.5);
    if (isSnowSheet) { fall = 4.5 + 4.0 * sz; }
    if (isSand) { fall = select(0.9 + 0.8 * sz, 0.4 + 0.6 * sz, isDustBillow); }
    if (isEmber) { fall = -(15.0 + 18.0 * sz); } // Hot embers rise in helical convection updrafts
    var driftMul = select(select(4.2, 2.4, mode < 2.5), 2.8, mode < 1.5);
    if (isSnowSheet) { driftMul = 3.8 + 1.2 * sz; }
    if (isSand) { driftMul = select(4.8 + 1.8 * sz, 2.6 + 0.8 * sz, isDustBillow); }
    let baseWindXY = select(wRaw, wDir * max(wRawLen, 28.0), isSand || isSnowSheet);
    // Figure-eight flutter for snow flakes; helical thermal swirl for rising volcanic embers.
    let flutter = select(vec2f(0.0), vec2f(sin(tNow * 2.4 + seed * 37.0), cos(tNow * 4.8 + seed * 19.0) * 0.6) * 14.0, isSnow && !isSnowSheet);
    let helix = select(vec2f(0.0), vec2f(cos(tNow * 3.1 + seed * 41.0), sin(tNow * 3.1 + seed * 41.0)) * 18.0, isEmber);
    let meanVel = vec3f(baseWindXY.x * driftMul * gustMul + flutter.x + helix.x, baseWindXY.y * driftMul * gustMul + flutter.y + helix.y, -fall);

    let prevTurb = p.velSeed.xyz - meanVel;
    let nextTurb = prevTurb * decay + randV;
    let vel = meanVel + nextTurb;

    var pos = p.posSize.xyz + vel * dt;
    pos.x = wrapAxis(pos.x, U.centerDt.x, U.boxSizeMode.x);
    pos.y = wrapAxis(pos.y, U.centerDt.y, U.boxSizeMode.y);
    let zSpan = select(U.boxSizeMode.z, U.boxSizeMode.z * 0.62, isDustBillow);
    let zCenter = select(U.centerDt.z + U.boxSizeMode.z * 0.15, U.centerDt.z - U.boxSizeMode.z * 0.08, isDustBillow);
    pos.z = wrapAxis(pos.z, zCenter, zSpan);

    // Respawn near top of volume if particle impacts terrain or building in the 3D world SDF.
    if (U.countSdf.y > 0.5 && sampleSdf(pos) < 1.5) {
      pos.z = select(U.centerDt.z + U.boxSizeMode.z * 0.62, U.centerDt.z + U.boxSizeMode.z * 0.24, isSand);
    }

    p.posSize = vec4f(pos, sz);
    p.velSeed = vec4f(vel, seed);
    particles[id] = p;
  }
}
`;

export const WEATHER_CULL_WGSL = `
struct WeatherU {
  planes: array<vec4f, 6>,
  centerDt: vec4f,
  boxSizeMode: vec4f,
  windGust: vec4f,
  countSdf: vec4f,
  sdfOrg: vec4f,
  sdfExt: vec4f,
  camPosPad: vec4f,
}

struct Particle {
  posSize: vec4f,
  velSeed: vec4f,
}

struct DrawIndirectAtomic {
  vertexCount: u32,
  instanceCount: atomic<u32>,
  firstVertex: u32,
  firstInstance: u32,
}

@group(0) @binding(0) var<uniform> U: WeatherU;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var<storage, read_write> visibleIndices: array<u32>;
@group(0) @binding(3) var<storage, read_write> indirect: DrawIndirectAtomic;

var<workgroup> wgCount: atomic<u32>;
var<workgroup> wgBase: u32;

@compute @workgroup_size(64)
fn main(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_id) lid: vec3u
) {
  if (lid.x == 0u) {
    atomicStore(&wgCount, 0u);
    wgBase = 0u;
  }
  workgroupBarrier();

  let id = gid.x;
  let count = u32(U.countSdf.x);
  let activeCount = u32(f32(count) * clamp(U.countSdf.z, 0.0, 1.0));
  var visible = id < activeCount && U.boxSizeMode.w >= 0.5;
  if (visible) {
    let p = particles[id].posSize.xyz;
    let r = select(4.0, 12.0, U.boxSizeMode.w < 1.5);
    for (var i = 0u; i < 6u; i++) {
      let pl = U.planes[i];
      if (dot(pl.xyz, p) + pl.w < -r) {
        visible = false;
        break;
      }
    }
    if (visible && U.camPosPad.w > 0.0) {
      let d = length(p - U.camPosPad.xyz);
      if (d < U.camPosPad.w) { visible = false; }
    }
  }

  var localIdx = 0u;
  if (visible) {
    localIdx = atomicAdd(&wgCount, 1u);
  }
  workgroupBarrier();

  if (lid.x == 0u) {
    let wgTotal = atomicLoad(&wgCount);
    if (wgTotal > 0u) {
      wgBase = atomicAdd(&indirect.instanceCount, wgTotal);
    }
  }
  workgroupBarrier();

  if (visible) {
    visibleIndices[wgBase + localIdx] = id;
  }
}
`;

// Clumped tumbling snow + Henyey-Greenstein ice forward scatter + motion-smeared rain +
// dual-scale turbulent sandstorm (billowing dust sheets + high-velocity sand grit) + glowing ash embers.
export const WEATHER_RENDER_WGSL = `
struct RenderU {
  viewProj: mat4x4f,
  camRight: vec4f,
  camUp: vec4f,
  camPosMode: vec4f,
  sunDirPower: vec4f,
  sunColTime: vec4f,
  ambCol: vec4f,
  stormTintFlash: vec4f,
  flashCol: vec4f,
}

struct Particle {
  posSize: vec4f,
  velSeed: vec4f,
}

@group(0) @binding(0) var<uniform> R: RenderU;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var<storage, read> visibleIndices: array<u32>;

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
  @location(1) col: vec4f,
  @location(2) modePhase: vec4f,
}

const QUAD = array<vec2f, 6>(
  vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
  vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0)
);

fn hgIce(cosTheta: f32) -> f32 {
  let g = 0.62;
  let g2 = g * g;
  return (1.0 - g2) / (4.0 * 3.14159265 * pow(max(0.01, 1.0 + g2 - 2.0 * g * cosTheta), 1.5));
}

fn wHash2(p: vec2f) -> f32 {
  let h = dot(p, vec2f(127.1, 311.7));
  return fract(sin(h) * 43758.5453);
}

fn wNoise2(p: vec2f) -> f32 {
  let i = floor(p);
  var f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(wHash2(i), wHash2(i + vec2f(1.0, 0.0)), f.x),
    mix(wHash2(i + vec2f(0.0, 1.0)), wHash2(i + vec2f(1.0, 1.0)), f.x),
    f.y
  );
}
${weatherOpticalHelpers(true)}

@vertex fn vs(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VOut {
  let pid = visibleIndices[iid];
  let pt = particles[pid];
  let q = QUAD[vid];
  let mode = R.camPosMode.w;
  let sz = pt.posSize.w;
  let vel = pt.velSeed.xyz;
  let seed = pt.velSeed.w;

  let isSnow = mode >= 1.5 && mode < 2.5;
  let isSand = mode >= 2.5 && mode < 3.5;
  let isAsh = mode >= 3.5;
  let isSnowSheet = isSnow && seed < 0.045;
  let isDustBillow = isSand && seed < 0.045;
  let isEmber = isAsh && seed > 0.70;

  let toCamVec = R.camPosMode.xyz - pt.posSize.xyz;
  let camDist = max(length(toCamVec), 0.1);
  let toCam = toCamVec / camDist;
  var side: vec3f;
  var upAx: vec3f;
  if (isSand || isSnowSheet) {
    // Project wind onto camera screen plane and keep sand/whiteout sheets sweeping horizontally across terrain.
    var sx = dot(vel, R.camRight.xyz);
    let sy = dot(vel, R.camUp.xyz) * select(0.18, 0.28, isSnowSheet);
    if (abs(sx) < 18.0) { sx = select(-22.0, 22.0, sx >= 0.0); }
    let sNorm = normalize(vec2f(sx, sy));
    upAx = R.camRight.xyz * sNorm.x + R.camUp.xyz * sNorm.y;
    side = R.camRight.xyz * (-sNorm.y) + R.camUp.xyz * sNorm.x;
  } else {
    let vDir = select(vec3f(0.0, 0.0, -1.0), normalize(vel), length(vel) > 0.1);
    side = normalize(cross(vDir, toCam) + R.camRight.xyz * 0.001);
    upAx = normalize(cross(toCam, side));
  }

  var w = select(select(1.6 + 1.4 * sz, 0.36 + 0.36 * sz, mode < 2.5), rtRainWidth(camDist, sz), mode < 1.5);
  var l = select(select(w * 2.6, w * (1.10 + 0.35 * sz), mode < 2.5), rtRainLength(camDist, sz), mode < 1.5);
  if (isSnowSheet) {
    w = 5.2 + 7.2 * sz;
    l = 13.5 + 17.5 * sz;
  } else if (isSand) {
    // Subtype 0: sweeping soft turbulent dust sheets; Subtype 1: fast fine horizontal sand grit
    w = select(0.16 + 0.12 * sz, 5.5 + 7.5 * sz, isDustBillow);
    l = select(1.6 + 2.4 * sz, (14.0 + 18.0 * sz), isDustBillow);
  } else if (isEmber) {
    w = 0.55 + 0.55 * sz;
    l = w * (1.4 + 0.8 * sz);
  }
  let worldPos = pt.posSize.xyz + side * (q.x * w) + upAx * (q.y * l);

  let sunDir = normalize(R.sunDirPower.xyz);
  let fwd = hgIce(dot(-toCam, sunDir));
  let flashTerm = R.flashCol.rgb * (R.stormTintFlash.w * 1.65);
  let rawLit = R.ambCol.rgb * 0.78 + R.sunColTime.rgb * (0.44 + 0.92 * fwd) + flashTerm;
  // Snow scatters diffuse sky-dome light brightly (high ice albedo ~0.92), never appearing dark gray against overcast skies.
  let skyFloor = max(R.stormTintFlash.rgb * 1.12, vec3f(0.22, 0.26, 0.34));
  let lit = select(rawLit, max(rawLit, skyFloor), isSnow);

  let sandTint = mix(vec3f(0.86, 0.68, 0.46), max(R.stormTintFlash.rgb * 1.28, vec3f(0.28, 0.22, 0.16)), 0.72);
  let ashTint = select(vec3f(0.42, 0.38, 0.36), vec3f(2.4, 0.78, 0.16), isEmber);
  let baseTint = select(ashTint, select(sandTint, select(vec3f(0.94, 0.97, 1.0), vec3f(0.76, 0.85, 0.95), mode < 1.5), mode < 2.5), mode < 3.5);

  let isSheet = isDustBillow || isSnowSheet;
  let nearFade = rtRainNearFade(camDist, isSheet);
  let areaRatio = clamp((0.65 + 0.5 * sz) / max(w * l * 0.35, 0.6), 0.18, 1.0);
  let rainSpec = select(1.0, 0.85 + 0.55 * fwd + R.stormTintFlash.w * 0.9, mode < 1.5);
  var alpha = select(0.34, select(0.62, 0.24 * rainSpec, mode < 1.5), mode < 2.5) * R.sunDirPower.w * areaRatio * nearFade;
  if (isSnowSheet) {
    alpha = 0.13 * R.sunDirPower.w * nearFade;
  } else if (isSand) {
    alpha = select(0.24 * areaRatio, 0.11, isDustBillow) * R.sunDirPower.w * nearFade;
  } else if (isEmber) {
    alpha = 0.92 * R.sunDirPower.w * nearFade;
  }

  let subKind = select(select(select(0.0, 2.0, isEmber), select(1.0, 0.0, isDustBillow), isSand), select(0.0, 3.0, isSnowSheet), isSnow);
  var o: VOut;
  o.pos = R.viewProj * vec4f(worldPos, 1.0);
  o.uv = q;
  o.col = vec4f(select(baseTint * lit, baseTint * (0.85 + 0.45 * fwd), isEmber), alpha);
  o.modePhase = vec4f(mode, seed * 6.2831853 + R.sunColTime.w * (1.4 + 3.2 * sz), subKind, seed);
  return o;
}

@fragment fn fs(v: VOut) -> @location(0) vec4f {
  let mode = v.modePhase.x;
  let subKind = v.modePhase.z;
  let seed = v.modePhase.w;
  var a = 0.0;
  if (mode < 1.5) {
    a = rtEvalRainFragment(v.uv, seed);
  } else if (mode < 2.5) {
    if (subKind > 2.5) {
      // Sweeping FBM-eroded frosty whiteout snow squall sheet
      let p = v.uv * vec2f(2.2, 1.5) + vec2f(seed * 19.1, v.modePhase.y * 0.14);
      let body = wNoise2(p) * 0.62 + wNoise2(p * 2.3 + vec2f(4.3, -2.9)) * 0.38;
      let radial = max(0.0, 1.0 - dot(v.uv, v.uv));
      a = smoothstep(0.28, 0.82, body) * radial * radial;
    } else {
      // Soft sparkling ice-crystal snowflake (bright luminous core + tight crystal facets)
      let c = cos(v.modePhase.y);
      let s = sin(v.modePhase.y);
      let rq = vec2f(v.uv.x * c - v.uv.y * s, v.uv.x * s + v.uv.y * c);
      let core = exp(-dot(rq, rq) * 4.2);
      let l0 = 1.0 - smoothstep(0.08, 0.42, length(rq - vec2f(-0.11, 0.08)));
      let l1 = 1.0 - smoothstep(0.08, 0.40, length(rq - vec2f(0.12, -0.06)));
      let l2 = 1.0 - smoothstep(0.06, 0.36, length(rq - vec2f(0.02, 0.14)));
      a = clamp(max(core, max(l0, max(l1, l2)) * 0.78), 0.0, 1.0);
    }
  } else if (mode < 3.5) {
    if (subKind < 0.5) {
      // Turbulent FBM-eroded billowing dust sheet (no flat circular sprites!)
      let p = v.uv * vec2f(2.4, 1.6) + vec2f(seed * 17.3, v.modePhase.y * 0.12);
      let n1 = wNoise2(p);
      let n2 = wNoise2(p * 2.35 + vec2f(5.1, -3.7));
      let body = n1 * 0.62 + n2 * 0.38;
      let radial = max(0.0, 1.0 - dot(v.uv, v.uv));
      a = smoothstep(0.26, 0.80, body) * radial * radial;
    } else {
      // High-velocity wind-sheared fine sand grit streak
      a = exp(-v.uv.x * v.uv.x * 5.2) * max(0.0, 1.0 - v.uv.y * v.uv.y);
    }
  } else if (subKind > 1.5) {
    // Glowing volcanic ember spark
    let r2 = dot(v.uv, v.uv);
    a = exp(-r2 * 5.5) * (0.75 + 0.25 * sin(v.modePhase.y * 3.0));
  } else {
    let p = v.uv * 2.2 + vec2f(seed * 11.7, v.modePhase.y * 0.15);
    let n = wNoise2(p) * 0.65 + wNoise2(p * 2.4) * 0.35;
    let radial = max(0.0, 1.0 - dot(v.uv, v.uv));
    a = smoothstep(0.25, 0.82, n) * radial * 0.85;
  }
  let outA = a * v.col.a;
  if (outA < 0.004) { discard; }
  return vec4f(v.col.rgb, outA);
}
`;

export function createSeededWeatherParticles(count, boxX, boxY, boxZ, seedInit = 0x51a7c321) {
  const arr = new Float32Array(count * 8);
  let s = seedInit >>> 0;
  const rnd = () => {
    s = Math.imul(s ^ (s >>> 16), 0x21f0aaad);
    s = Math.imul(s ^ (s >>> 15), 0x735a2d97);
    return ((s ^ (s >>> 15)) >>> 0) / 4294967296;
  };
  for (let i = 0; i < count; i++) {
    const o = i * 8;
    arr[o + 0] = (rnd() - 0.5) * boxX;
    arr[o + 1] = (rnd() - 0.5) * boxY;
    arr[o + 2] = (rnd() - 0.5) * boxZ;
    arr[o + 3] = rnd(); // sizeNorm
    arr[o + 4] = 0;
    arr[o + 5] = 0;
    arr[o + 6] = -40;
    arr[o + 7] = rnd(); // phaseSeed
  }
  return arr;
}

const ZERO_U32 = new Uint32Array([0]);

export class GPUWeatherField {
  constructor(device, opts = {}) {
    this.device = device;
    this.count = Math.max(64, (opts.count ?? WEATHER_GPU_DEFAULTS.count) | 0);
    this.boxX = opts.boxX ?? WEATHER_GPU_DEFAULTS.boxX;
    this.boxY = opts.boxY ?? WEATHER_GPU_DEFAULTS.boxY;
    this.boxZ = opts.boxZ ?? WEATHER_GPU_DEFAULTS.boxZ;
    this.uniformData = new Float32Array(WEATHER_SIM_UNIFORM_BYTES / 4);
    this.enabled = false;
    this.disposed = false;
    this.clock = 0;
    this.sdfView = null;
    this.sdfMeta = null;
    this.init();
  }

  init() {
    const d = this.device;
    if (!d?.createComputePipeline) return;
    try {
      this.uniformBuf = d.createBuffer({
        label: 'gpu-weather-uniforms',
        size: WEATHER_SIM_UNIFORM_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
      });
      const initData = createSeededWeatherParticles(this.count, this.boxX, this.boxY, this.boxZ);
      this.particleBuf = d.createBuffer({
        label: 'gpu-weather-particles',
        size: initData.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
      });
      d.queue.writeBuffer(this.particleBuf, 0, initData);

      this.visibleBuf = d.createBuffer({
        label: 'gpu-weather-visible',
        size: this.count * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
      });
      this.indirectBuf = d.createBuffer({
        label: 'gpu-weather-indirect',
        size: 16,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
      });
      d.queue.writeBuffer(this.indirectBuf, 0, new Uint32Array([6, 0, 0, 0]));

      this.dummySdfTex = d.createTexture({
        label: 'gpu-weather-dummy-sdf',
        size: [1, 1, 1],
        dimension: '3d',
        format: 'r8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST
      });
      d.queue.writeTexture({ texture: this.dummySdfTex }, new Uint8Array([255]), { bytesPerRow: 1, rowsPerImage: 1 }, [1, 1, 1]);
      this.dummySdfView = this.dummySdfTex.createView();
      this.sdfSampler = d.createSampler({ magFilter: 'linear', minFilter: 'linear' });

      this.simBGL = d.createBindGroupLayout({
        label: 'gpu-weather-sim-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { viewDimension: '3d', sampleType: 'float' } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } }
        ]
      });
      this.simPipe = d.createComputePipeline({
        label: 'gpu-weather-sim',
        layout: d.createPipelineLayout({ label: 'gpu-weather-sim-pl', bindGroupLayouts: [this.simBGL] }),
        compute: { module: d.createShaderModule({ label: 'gpu-weather-sim-wgsl', code: WEATHER_SIM_WGSL }), entryPoint: 'main' }
      });
      this.cullBGL = d.createBindGroupLayout({
        label: 'gpu-weather-cull-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }
        ]
      });
      this.cullPipe = d.createComputePipeline({
        label: 'gpu-weather-cull',
        layout: d.createPipelineLayout({ label: 'gpu-weather-cull-pl', bindGroupLayouts: [this.cullBGL] }),
        compute: { module: d.createShaderModule({ label: 'gpu-weather-cull-wgsl', code: WEATHER_CULL_WGSL }), entryPoint: 'main' }
      });
      this.rebuildBindGroups();
      this.renderUniformBuf = d.createBuffer({ size: 256 * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.renderUniformData = new Float32Array(64);
      this.drawSlot = 0;
      this.renderMod = d.createShaderModule({ label: 'weather-gpu-render', code: WEATHER_RENDER_WGSL });
      this.renderBGL = d.createBindGroupLayout({
        label: 'weather-gpu-draw-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform', hasDynamicOffset: true } },
          { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } }
        ]
      });
      this.renderPL = d.createPipelineLayout({ label: 'weather-gpu-draw-pl', bindGroupLayouts: [this.renderBGL] });
      this.renderBG = d.createBindGroup({
        layout: this.renderBGL,
        entries: [
          { binding: 0, resource: { buffer: this.renderUniformBuf, size: 256 } },
          { binding: 1, resource: { buffer: this.particleBuf } },
          { binding: 2, resource: { buffer: this.visibleBuf } }
        ]
      });
      this.renderPipes = new Map();
      this.enabled = true;
    } catch {
      this.dispose();
    }
  }

  rebuildBindGroups() {
    const d = this.device;
    this.simBG = d.createBindGroup({
      layout: this.simBGL,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: { buffer: this.particleBuf } },
        { binding: 2, resource: this.sdfView || this.dummySdfView },
        { binding: 3, resource: this.sdfSampler }
      ]
    });
    this.cullBG = d.createBindGroup({
      layout: this.cullBGL,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: { buffer: this.particleBuf } },
        { binding: 2, resource: { buffer: this.visibleBuf } },
        { binding: 3, resource: { buffer: this.indirectBuf } }
      ]
    });
  }

  setWorldSdf(sdfView, sdfMeta = null) {
    this.sdfView = sdfView || null;
    this.sdfMeta = sdfMeta || null;
    if (this.enabled && !this.disposed) this.rebuildBindGroups();
  }

  dispatch(encoder, camera, { dt = 0, center = null, mode = 0, power = 0, windX = 0, windY = 0, gust = 0.65, minDist = 12, timestampWrites = null } = {}) {
    if (!this.enabled || this.disposed) return false;
    if (dt > 0) this.clock += Math.min(dt, 0.05);
    const u = this.uniformData;
    extractFrustumPlanes(camera, u);
    const isArr = Array.isArray(center);
    const cx = isArr ? center[0] : (center?.x ?? camera.position.x);
    const cy = isArr ? center[1] : (center?.y ?? camera.position.y);
    const cz = isArr ? center[2] : (center?.z ?? camera.position.z);
    u[24] = cx; u[25] = cy; u[26] = cz; u[27] = dt > 0 ? Math.min(dt, 0.05) : 0;
    u[28] = this.boxX; u[29] = this.boxY; u[30] = this.boxZ; u[31] = mode;
    u[32] = windX; u[33] = windY; u[34] = gust; u[35] = this.clock;
    u[36] = this.count; u[37] = this.sdfView && this.sdfMeta ? 1.0 : 0.0; u[38] = power; u[39] = 0;
    if (this.sdfMeta) {
      u[40] = this.sdfMeta.origin[0]; u[41] = this.sdfMeta.origin[1]; u[42] = this.sdfMeta.origin[2]; u[43] = this.sdfMeta.sdfMin;
      u[44] = this.sdfMeta.extent[0]; u[45] = this.sdfMeta.extent[1]; u[46] = this.sdfMeta.extent[2]; u[47] = this.sdfMeta.sdfMax;
    } else {
      u[40] = u[41] = u[42] = 0; u[43] = -40;
      u[44] = u[45] = u[46] = 1; u[47] = 160;
    }
    u[48] = camera.position.x; u[49] = camera.position.y; u[50] = camera.position.z; u[51] = minDist;

    this.device.queue.writeBuffer(this.uniformBuf, 0, u);
    this.device.queue.writeBuffer(this.indirectBuf, 4, ZERO_U32);

    const groups = Math.ceil(this.count / 64);
    const tw1 = timestampWrites?.('gpu-weather-sim');
    const pSim = encoder.beginComputePass(tw1 ? { label: 'gpu-weather-sim', timestampWrites: tw1 } : { label: 'gpu-weather-sim' });
    pSim.setPipeline(this.simPipe);
    pSim.setBindGroup(0, this.simBG);
    pSim.dispatchWorkgroups(groups);
    pSim.end();

    const tw2 = timestampWrites?.('gpu-weather-cull');
    const pCull = encoder.beginComputePass(tw2 ? { label: 'gpu-weather-cull', timestampWrites: tw2 } : { label: 'gpu-weather-cull' });
    pCull.setPipeline(this.cullPipe);
    pCull.setBindGroup(0, this.cullBG);
    pCull.dispatchWorkgroups(groups);
    pCull.end();
    return true;
  }

  draw(pass, camera, {
    format = 'bgra8unorm',
    colorFormats = null,
    depthFormat = null,
    sampleCount = 1,
    mode = 0,
    power = 0,
    sunDir = [0.5, 0.3, 0.8],
    sunColor = [1.0, 0.95, 0.85],
    ambientColor = [0.25, 0.30, 0.38],
    stormTint = [0.84, 0.68, 0.46],
    lightningFlash = 0,
    flashColor = [0.76, 0.88, 1.18],
    flipY = true
  } = {}) {
    if (!this.enabled || this.disposed || mode < 0.5 || !(power > 0.01) || !camera) return false;
    const fmts = colorFormats?.length ? colorFormats : [format];
    const key = `${fmts.join(',')}:${depthFormat || 'none'}:${sampleCount}`;
    let pipe = this.renderPipes.get(key);
    if (!pipe) {
      const targets = fmts.map((fmt, i) => i === 0 ? {
        format: fmt,
        blend: {
          color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
          alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' }
        }
      } : { format: fmt, writeMask: 0 });
      pipe = this.device.createRenderPipeline({
        label: 'weather-gpu-draw-' + key,
        layout: this.renderPL,
        vertex: { module: this.renderMod, entryPoint: 'vs' },
        fragment: {
          module: this.renderMod,
          entryPoint: 'fs',
          targets
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        ...(depthFormat ? { depthStencil: { format: depthFormat, depthWriteEnabled: false, depthCompare: 'less-equal' } } : {}),
        multisample: { count: sampleCount }
      });
      this.renderPipes.set(key, pipe);
    }
    const vp = camera.projectionMatrix.clone().multiply(camera.matrixWorldInverse).elements;
    const u = this.renderUniformData;
    // Remap OpenGL clip Z [-1,1] -> WebGPU [0,1] and match GPURenderer flipped-Y convention
    for (let col = 0; col < 4; col++) {
      const i = col * 4;
      const x = vp[i], y = vp[i + 1], z = vp[i + 2], w = vp[i + 3];
      u[i] = x;
      u[i + 1] = flipY ? -y : y;
      u[i + 2] = 0.5 * (z + w);
      u[i + 3] = w;
    }
    const mw = camera.matrixWorld.elements;
    u[16] = mw[0]; u[17] = mw[1]; u[18] = mw[2]; u[19] = 0;
    u[20] = mw[4]; u[21] = mw[5]; u[22] = mw[6]; u[23] = 0;
    u[24] = camera.position.x; u[25] = camera.position.y; u[26] = camera.position.z; u[27] = mode;
    u[28] = sunDir[0]; u[29] = sunDir[1]; u[30] = sunDir[2]; u[31] = power;
    u[32] = sunColor[0]; u[33] = sunColor[1]; u[34] = sunColor[2]; u[35] = this.clock;
    u[36] = ambientColor[0]; u[37] = ambientColor[1]; u[38] = ambientColor[2]; u[39] = 1;
    u[40] = stormTint[0]; u[41] = stormTint[1]; u[42] = stormTint[2]; u[43] = lightningFlash || 0;
    u[44] = flashColor[0]; u[45] = flashColor[1]; u[46] = flashColor[2]; u[47] = 1;
    const slot = ((this.drawSlot = (this.drawSlot || 0) + 1) & 3) * 256;
    this.device.queue.writeBuffer(this.renderUniformBuf, slot, u, 0, 48);
    pass.setPipeline(pipe);
    pass.setBindGroup(0, this.renderBG, [slot]);
    pass.drawIndirect(this.indirectBuf, 0);
    return true;
  }

  dispose() {
    this.disposed = true;
    this.enabled = false;
    this.uniformBuf?.destroy();
    this.renderUniformBuf?.destroy();
    this.particleBuf?.destroy();
    this.visibleBuf?.destroy();
    this.indirectBuf?.destroy();
    this.dummySdfTex?.destroy();
    this.uniformBuf = this.renderUniformBuf = this.particleBuf = this.visibleBuf = this.indirectBuf = this.dummySdfTex = null;
    this.renderPipes?.clear();
  }
}
