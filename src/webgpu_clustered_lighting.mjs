// WebGPU Compute Clustered Forward+ Lighting (up to 512 dynamic lights) &
// 3D Clustered Projected PBR Decals (up to 128 OBB surface decals).
// Shares one 16 x 9 x 24 frustum cluster grid assigned in a single compute pass
// with zero atomic contention and O(cluster-local) fragment shading cost.
import { Matrix4, Quaternion, Vector3 } from './scene.impl.mjs';
import { forwardBindings, forwardShader } from './webgpu_forward_pbr.mjs';

export const CLUSTER_X = 16;
export const CLUSTER_Y = 9;
export const CLUSTER_Z = 24;
export const CLUSTER_COUNT = CLUSTER_X * CLUSTER_Y * CLUSTER_Z; // 3,456
export const MAX_CLUSTERED_LIGHTS = 512;
export const MAX_CLUSTERED_DECALS = 128;
export const MAX_LIGHTS_PER_CLUSTER = 48;
export const MAX_DECALS_PER_CLUSTER = 16;
export const CLUSTER_SLOT_STRIDE = MAX_LIGHTS_PER_CLUSTER + MAX_DECALS_PER_CLUSTER; // 64 u32 / cluster

export const CLUSTER_LIGHT_BYTES = 32; // posRadius: vec4f, colorSpot: vec4f
export const CLUSTER_DECAL_BYTES = 112; // invMat: mat4x4f (64), bounds: vec4f (16), tintHeat: vec4f (16), params: vec4f (16)
export const CLUSTER_UNIFORM_BYTES = 160; // view: mat4x4f (64), invProj: mat4x4f (64), dims: vec4f (16), counts: vec4u (16)

export const CLUSTER_ASSIGN_WGSL = `
struct ClusterUniforms {
  view: mat4x4f,
  invProj: mat4x4f,
  zParams: vec4f, // near, far, logFarOverNear, 0
  counts: vec4u,  // lightCount, decalCount, gridX, gridY
}
struct ClusterLight {
  posRadius: vec4f, // world xyz, radius
  colorSpot: vec4f, // linear RGB, w: <0 downward spot strength, >=0 point
}
struct ClusterDecal {
  invMat: mat4x4f,  // world -> decal local box [-1, 1]^3
  bounds: vec4f,    // world center xyz, bounding sphere radius
  tintHeat: vec4f,  // soot/scorch rgb, molten ember heat (0..1)
  params: vec4f,    // opacity, roughnessDelta, kind (0=scorch,1=blast,2=ion), seed
}
@group(0) @binding(0) var<uniform> U: ClusterUniforms;
@group(0) @binding(1) var<storage, read> lights: array<ClusterLight>;
@group(0) @binding(2) var<storage, read> decals: array<ClusterDecal>;
@group(0) @binding(3) var<storage, read_write> clusterGrid: array<vec4u>;
@group(0) @binding(4) var<storage, read_write> clusterIndices: array<u32>;

fn unprojectAtDepth(nx: f32, ny: f32, depth: f32) -> vec3f {
  let clip = U.invProj * vec4f(nx, ny, -1.0, 1.0);
  let ray = clip.xyz / max(abs(clip.w), 1e-6) * sign(clip.w);
  if (U.invProj[2].w == 0.) { return vec3f(ray.xy,-depth); }
  let rz = min(ray.z, -1e-4);
  return ray * (depth / (-rz));
}

fn sphereIntersectsAABB(center: vec3f, radius: f32, bMin: vec3f, bMax: vec3f) -> bool {
  let closest = clamp(center, bMin, bMax);
  let d = center - closest;
  return dot(d, d) <= radius * radius;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let cid = gid.x;
  let totalClusters = ${CLUSTER_COUNT}u;
  if (cid >= totalClusters) { return; }

  let gx = ${CLUSTER_X}u;
  let gy = ${CLUSTER_Y}u;
  let gz = ${CLUSTER_Z}u;
  let cx = cid % gx;
  let cy = (cid / gx) % gy;
  let cz = cid / (gx * gy);

  // NDC X: left (-1) to right (+1).
  // NDC Y: WebGPU fragCoord.y=0 is top (NDC +1), fragCoord.y=H is bottom (NDC -1).
  let x0 = -1.0 + 2.0 * f32(cx) / f32(gx);
  let x1 = -1.0 + 2.0 * f32(cx + 1u) / f32(gx);
  let y1 =  1.0 - 2.0 * f32(cy) / f32(gy);
  let y0 =  1.0 - 2.0 * f32(cy + 1u) / f32(gy);

  let zNear = max(0.05, U.zParams.x);
  let ratio = max(1.01, U.zParams.y / zNear);
  let d0 = zNear * pow(ratio, f32(cz) / f32(gz));
  let d1 = zNear * pow(ratio, f32(cz + 1u) / f32(gz));

  let p000 = unprojectAtDepth(x0, y0, d0);
  let p100 = unprojectAtDepth(x1, y0, d0);
  let p010 = unprojectAtDepth(x0, y1, d0);
  let p110 = unprojectAtDepth(x1, y1, d0);
  let p001 = unprojectAtDepth(x0, y0, d1);
  let p101 = unprojectAtDepth(x1, y0, d1);
  let p011 = unprojectAtDepth(x0, y1, d1);
  let p111 = unprojectAtDepth(x1, y1, d1);

  let bMin = min(min(min(p000, p100), min(p010, p110)), min(min(p001, p101), min(p011, p111)));
  let bMax = max(max(max(p000, p100), max(p010, p110)), max(max(p001, p101), max(p011, p111)));

  let baseOff = cid * ${CLUSTER_SLOT_STRIDE}u;
  let lTotal = min(U.counts.x, ${MAX_CLUSTERED_LIGHTS}u);
  var lCount = 0u;
  for (var i = 0u; i < lTotal; i++) {
    let L = lights[i];
    if (L.posRadius.w <= 0.0) { continue; }
    let vp = (U.view * vec4f(L.posRadius.xyz, 1.0)).xyz;
    if (sphereIntersectsAABB(vp, L.posRadius.w, bMin, bMax)) {
      if (lCount < ${MAX_LIGHTS_PER_CLUSTER}u) {
        clusterIndices[baseOff + lCount] = i;
        lCount++;
      }
    }
  }

  let dOff = baseOff + ${MAX_LIGHTS_PER_CLUSTER}u;
  let dTotal = min(U.counts.y, ${MAX_CLUSTERED_DECALS}u);
  var dCount = 0u;
  for (var j = 0u; j < dTotal; j++) {
    let D = decals[j];
    if (D.bounds.w <= 0.0 || D.params.x <= 0.004) { continue; }
    let vp = (U.view * vec4f(D.bounds.xyz, 1.0)).xyz;
    if (sphereIntersectsAABB(vp, D.bounds.w, bMin, bMax)) {
      if (dCount < ${MAX_DECALS_PER_CLUSTER}u) {
        clusterIndices[dOff + dCount] = j;
        dCount++;
      }
    }
  }

  clusterGrid[cid] = vec4u(baseOff, lCount, dOff, dCount);
}
`;

// Fragment-stage WGSL structs & evaluation helpers injected into PASS_WGSL (Group 0 bindings 16..19).
export const CLUSTERED_PASS_WGSL = `
struct ClusterLight {
  posRadius: vec4f,
  colorSpot: vec4f,
}
struct ClusterDecal {
  invMat: mat4x4f,
  bounds: vec4f,
  tintHeat: vec4f,
  params: vec4f,
}
@group(0) @binding(16) var<storage, read> clusterLights: array<ClusterLight>;
@group(0) @binding(17) var<storage, read> clusterGrid: array<vec4u>;
@group(0) @binding(18) var<storage, read> clusterIndices: array<u32>;
@group(0) @binding(19) var<storage, read> clusterDecals: array<ClusterDecal>;

fn clusterIndexOf(fragXY: vec2f, worldPos: vec3f) -> u32 {
  let viewP = P.view * vec4f(worldPos, 1.0);
  let vz = max(P.clusterParams.x, -viewP.z);
  let cx = clamp(u32(fragXY.x * P.clusterParams.z * ${CLUSTER_X}.0), 0u, ${CLUSTER_X - 1}u);
  let cy = clamp(u32(fragXY.y * P.clusterParams.w * ${CLUSTER_Y}.0), 0u, ${CLUSTER_Y - 1}u);
  let sliceF = log(vz / max(P.clusterParams.x, 0.05)) * P.clusterParams.y * ${CLUSTER_Z}.0;
  let cz = clamp(u32(max(sliceF, 0.0)), 0u, ${CLUSTER_Z - 1}u);
  return cx + cy * ${CLUSTER_X}u + cz * ${CLUSTER_X * CLUSTER_Y}u;
}

fn evalClusteredLights(fragXY: vec2f, wp: vec3f, n: vec3f, vv: vec3f, paint: vec3f, mask: vec3f, gloss: f32, focus: f32) -> vec3f {
  if (P.clusterFlags.x < 0.5) { return vec3f(0.0); }
  let cid = clusterIndexOf(fragXY, wp);
  if (cid >= arrayLength(&clusterGrid)) { return vec3f(0.0); }
  let cell = clusterGrid[cid];
  let count = min(cell.y, ${MAX_LIGHTS_PER_CLUSTER}u);
  let idxLen = arrayLength(&clusterIndices);
  let lLen = arrayLength(&clusterLights);
  let rough = clamp(mix(0.84, 0.24, clamp(gloss, 0.0, 1.0)), 0.16, 1.0);
  let a2 = rough * rough * rough * rough;
  let nv = clamp(dot(n, vv), 0.001, 1.0);
  var accum = vec3f(0.0);
  for (var i = 0u; i < count; i++) {
    let slot = cell.x + i;
    if (slot >= idxLen) { break; }
    let li = clusterIndices[slot];
    if (li >= lLen) { continue; }
    let L = clusterLights[li];
    let delta = L.posRadius.xyz - wp;
    let rad = max(L.posRadius.w, 1.0);
    let distSq = dot(delta, delta);
    if (distSq >= rad * rad) { continue; }
    let dist = sqrt(max(distSq, 1e-4));
    let dir = delta / dist;
    let u = dist / rad;
    let win = max(0.0, 1.0 - u * u);
    let atten = (win * win) / (1.0 + u * u * 3.5);
    var spot = 1.0;
    if (L.colorSpot.w < -0.01) {
      let down = clamp(delta.z / dist, 0.0, 1.0);
      spot = mix(1.0, smoothstep(0.18, 0.84, down), clamp(-L.colorSpot.w, 0.0, 1.0));
    }
    let nl = max(0.0, dot(n, dir));
    let wrap = max(0.0, (dot(n, dir) + 0.22) / 1.22);
    let h = normalize(dir + vv);
    let nh = max(0.0, dot(n, h));
    let d = 1.0 + nh * nh * (a2 - 1.0);
    let ggx = (a2 / (3.14159265 * d * d)) * (0.25 / max(0.12, nv * nl + 0.25));
    let spec = mask * ggx * nl * mix(0.28, 0.72, clamp(focus, 0.0, 1.0));
    let diff = paint * (0.318309886 * mix(wrap * 0.55 + nl * 0.45, nl, 0.45));
    accum += L.colorSpot.rgb * (diff + spec) * (atten * spot);
  }
  return min(accum, vec3f(6.0));
}

struct DecalHit {
  albedo: vec3f,
  emissive: vec3f,
  alpha: f32,
  roughShift: f32,
}

fn evalClusteredDecals(fragXY: vec2f, wp: vec3f, n: vec3f) -> DecalHit {
  var out = DecalHit(vec3f(0.0), vec3f(0.0), 0.0, 0.0);
  if (P.clusterFlags.y < 0.5) { return out; }
  let cid = clusterIndexOf(fragXY, wp);
  if (cid >= arrayLength(&clusterGrid)) { return out; }
  let cell = clusterGrid[cid];
  let count = min(cell.w, ${MAX_DECALS_PER_CLUSTER}u);
  let idxLen = arrayLength(&clusterIndices);
  let dLen = arrayLength(&clusterDecals);
  for (var i = 0u; i < count; i++) {
    let slot = cell.z + i;
    if (slot >= idxLen) { break; }
    let di = clusterIndices[slot];
    if (di >= dLen) { continue; }
    let D = clusterDecals[di];
    let loc = (D.invMat * vec4f(wp, 1.0)).xyz;
    if (any(abs(loc) > vec3f(1.0))) { continue; }
    let r = length(loc.xy);
    if (r > 1.0) { continue; }
    let zFade = 1.0 - smoothstep(0.55, 1.0, abs(loc.z));
    let seed = D.params.w;
    let ang = atan2(loc.y, loc.x);
    let jitter = 0.06 * sin(ang * 5.0 + seed * 6.283) + 0.045 * cos(ang * 9.0 - seed * 9.42);
    let d = r * (1.0 + jitter * smoothstep(0.15, 0.9, r));
    let soot = pow(max(0.0, 1.0 - d * d), 2.1);
    let core = 1.0 - smoothstep(0.06, 0.36, d);
    let ring = smoothstep(0.20, 0.42, d) * (1.0 - smoothstep(0.42, 0.72, d));
    let kind = D.params.z;
    let mask = clamp((soot * 0.85 + core * 0.45 + select(0.0, ring * 0.4, kind > 0.5)) * zFade * D.params.x, 0.0, 0.94);
    if (mask < 0.01) { continue; }
    let heat = D.tintHeat.w;
    let emberCol = select(vec3f(1.35, 0.34, 0.04), vec3f(0.28, 0.72, 1.65), kind > 1.5);
    let ember = (core * 0.6 + ring * 0.45) * heat * heat * zFade;
    let blendA = mask * (1.0 - out.alpha * 0.65);
    out.albedo = mix(out.albedo, D.tintHeat.rgb * mix(1.0, 0.32, core), clamp(blendA / max(out.alpha + blendA, 0.001), 0.0, 1.0));
    out.alpha = clamp(out.alpha + blendA, 0.0, 0.94);
    out.emissive += emberCol * ember;
    out.roughShift = max(out.roughShift, D.params.y * mask);
  }
  return out;
}
`;

const _invProj = new Matrix4();
const _m = new Matrix4();
const _invM = new Matrix4();
const _q = new Quaternion();
const _up = new Vector3(0, 0, 1);
const _n = new Vector3();
const _pos = new Vector3();
const _scl = new Vector3();

// Helper to build a decal entry with world-to-local inverse matrix and bounding radius.
export function makeProjectedDecal({
  x, y, z, nx = 0, ny = 0, nz = 1, radius = 8, depth = 6,
  color = [0.07, 0.062, 0.058], heat = 0, opacity = 0.85,
  roughnessDelta = 0.35, kind = 0, seed = 0
}) {
  _n.set(nx, ny, nz);
  if (_n.lengthSq() < 1e-6) _n.set(0, 0, 1);
  else _n.normalize();
  _q.setFromUnitVectors(_up, _n);
  _pos.set(x, y, z);
  _scl.set(Math.max(0.5, radius), Math.max(0.5, radius), Math.max(0.5, depth));
  _m.compose(_pos, _q, _scl);
  _invM.copy(_m).invert();
  return {
    invMat: new Float32Array(_invM.elements),
    x, y, z,
    boundRadius: Math.hypot(radius, depth),
    r: color[0], g: color[1], b: color[2],
    heat, opacity, roughnessDelta, kind, seed
  };
}

export class ClusteredForwardSystem {
  _forwardBindings = forwardBindings;
  _forwardShader = forwardShader;
  constructor(device) {
    this.device = device;
    this.enabled = false;
    this.disposed = false;
    this.lightCount = 0;
    this.decalCount = 0;
    this.lightData = new Float32Array(MAX_CLUSTERED_LIGHTS * 8);
    this.decalData = new Float32Array(MAX_CLUSTERED_DECALS * 28);
    this.uniformData = new Float32Array(CLUSTER_UNIFORM_BYTES / 4);
    this.uniformU32 = new Uint32Array(this.uniformData.buffer);
    this.lastNear = 1;
    this.lastFar = 5000;
    this.lastLogInv = 1 / Math.log(5000);
    this._dataVersion = 0;
    this._lastDispatchedDataVer = -1;
    this._lastUniform = null;
    this.init();
  }

  init() {
    const d = this.device;
    if (!d?.createComputePipeline) return;
    try {
      const B = GPUBufferUsage, C = GPUShaderStage.COMPUTE;
      this.uniformBuf = d.createBuffer({
        label: 'clustered-fwd-uniforms',
        size: CLUSTER_UNIFORM_BYTES,
        usage: B.UNIFORM | B.COPY_DST
      });
      this.lightBuf = d.createBuffer({
        label: 'clustered-fwd-lights',
        size: MAX_CLUSTERED_LIGHTS * CLUSTER_LIGHT_BYTES,
        usage: B.STORAGE | B.COPY_DST
      });
      this.decalBuf = d.createBuffer({
        label: 'clustered-fwd-decals',
        size: MAX_CLUSTERED_DECALS * CLUSTER_DECAL_BYTES,
        usage: B.STORAGE | B.COPY_DST
      });
      this.gridBuf = d.createBuffer({
        label: 'clustered-fwd-grid',
        size: CLUSTER_COUNT * 16,
        usage: B.STORAGE | B.COPY_SRC
      });
      this.indexBuf = d.createBuffer({
        label: 'clustered-fwd-indices',
        size: CLUSTER_COUNT * CLUSTER_SLOT_STRIDE * 4,
        usage: B.STORAGE | B.COPY_SRC
      });

      this.bgl = d.createBindGroupLayout({
        label: 'clustered-fwd-bgl',
        entries: [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 3, visibility: C, buffer: { type: 'storage' } },
          { binding: 4, visibility: C, buffer: { type: 'storage' } }
        ]
      });
      this.pipe = d.createComputePipeline({
        label: 'clustered-fwd-assign',
        layout: d.createPipelineLayout({ label: 'clustered-fwd-pl', bindGroupLayouts: [this.bgl] }),
        compute: {
          module: d.createShaderModule({ label: 'clustered-fwd-wgsl', code: CLUSTER_ASSIGN_WGSL }),
          entryPoint: 'main'
        }
      });
      this.bg = d.createBindGroup({
        layout: this.bgl,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf } },
          { binding: 1, resource: { buffer: this.lightBuf } },
          { binding: 2, resource: { buffer: this.decalBuf } },
          { binding: 3, resource: { buffer: this.gridBuf } },
          { binding: 4, resource: { buffer: this.indexBuf } }
        ]
      });
      this.enabled = true;
    } catch {
      this.dispose();
    }
  }

  // Pack dynamic lights array: { x, y, z, radius, r, g, b, spot }
  setLights(list) {
    if (!this.enabled || this.disposed) return 0;
    const n = Math.min(list?.length || 0, MAX_CLUSTERED_LIGHTS);
    const f = this.lightData;
    let changed = n !== this.lightCount;
    for (let i = 0; i < n; i++) {
      const L = list[i], o = i * 8;
      const v0 = Math.fround(L.x), v1 = Math.fround(L.y), v2 = Math.fround(L.z), v3 = Math.fround(Math.max(0, L.radius || 0));
      const v4 = Math.fround(L.r), v5 = Math.fround(L.g), v6 = Math.fround(L.b), v7 = Math.fround(L.spot ?? 0);
      if (f[o] !== v0 || f[o + 1] !== v1 || f[o + 2] !== v2 || f[o + 3] !== v3 ||
          f[o + 4] !== v4 || f[o + 5] !== v5 || f[o + 6] !== v6 || f[o + 7] !== v7) {
        f[o] = v0; f[o + 1] = v1; f[o + 2] = v2; f[o + 3] = v3;
        f[o + 4] = v4; f[o + 5] = v5; f[o + 6] = v6; f[o + 7] = v7;
        changed = true;
      }
    }
    this.lightCount = n;
    if (changed) {
      this._dataVersion++;
      if (n > 0) this.device.queue.writeBuffer(this.lightBuf, 0, f, 0, n * 8);
    }
    return n;
  }

  // Pack 3D projected PBR decals array (built via makeProjectedDecal or matching struct)
  setDecals(list) {
    if (!this.enabled || this.disposed) return 0;
    const n = Math.min(list?.length || 0, MAX_CLUSTERED_DECALS);
    const f = this.decalData;
    let changed = n !== this.decalCount;
    for (let i = 0; i < n; i++) {
      const D = list[i], o = i * 28;
      const im = D.invMat;
      for (let j = 0; j < 16; j++) {
        const mv = Math.fround(im[j]);
        if (f[o + j] !== mv) { f[o + j] = mv; changed = true; }
      }
      const vals = [
        D.x, D.y, D.z, D.boundRadius,
        D.r, D.g, D.b, D.heat ?? 0,
        D.opacity ?? 0.85, D.roughnessDelta ?? 0.35, D.kind ?? 0, D.seed ?? 0
      ];
      for (let j = 0; j < 12; j++) {
        const mv = Math.fround(vals[j]);
        if (f[o + 16 + j] !== mv) { f[o + 16 + j] = mv; changed = true; }
      }
    }
    this.decalCount = n;
    if (changed) {
      this._dataVersion++;
      if (n > 0) this.device.queue.writeBuffer(this.decalBuf, 0, f, 0, n * 28);
    }
    return n;
  }

  dispatch(encoder, camera, { timestampWrites = null, forceDispatch = false } = {}) {
    if (!this.enabled || this.disposed || (!this.lightCount && !this.decalCount)) return false;
    camera.updateMatrixWorld();
    const near = Math.max(0.1, camera.near || 1);
    const far = Math.max(near * 4, Math.min(camera.far || 8000, 32000));
    this.lastNear = near;
    this.lastFar = far;
    this.lastLogInv = 1 / Math.log(far / near);

    _invProj.copy(camera.projectionMatrix).invert();
    const u = this.uniformData, u32 = this.uniformU32;
    u.set(camera.matrixWorldInverse.elements, 0);
    u.set(_invProj.elements, 16);
    u[32] = near;
    u[33] = far;
    u[34] = this.lastLogInv;
    u[35] = 0;
    u32[36] = this.lightCount >>> 0;
    u32[37] = this.decalCount >>> 0;
    u32[38] = CLUSTER_X;
    u32[39] = CLUSTER_Y;

    let unchanged = !forceDispatch && this._lastDispatchedDataVer === this._dataVersion && this._lastUniform;
    if (unchanged) {
      const prev = this._lastUniform;
      for (let i = 0; i < u.length; i++) if (prev[i] !== u[i]) { unchanged = false; break; }
    }
    if (unchanged) return true;
    (this._lastUniform ??= new Float32Array(u.length)).set(u);
    this._lastDispatchedDataVer = this._dataVersion;

    this.device.queue.writeBuffer(this.uniformBuf, 0, u);

    const tw = timestampWrites?.('clustered-fwd-assign');
    const pass = encoder.beginComputePass(tw ? { label: 'clustered-fwd-assign', timestampWrites: tw } : { label: 'clustered-fwd-assign' });
    pass.setPipeline(this.pipe);
    pass.setBindGroup(0, this.bg);
    pass.dispatchWorkgroups(Math.ceil(CLUSTER_COUNT / 64));
    pass.end();
    return true;
  }

  dispose() {
    this.disposed = true;
    this.enabled = false;
    this.lightCount = this.decalCount = 0;
    this._lastDispatchedDataVer = -1;
    this._lastUniform = null;
    for (const k of ['uniformBuf', 'lightBuf', 'decalBuf', 'gridBuf', 'indexBuf']) {
      this[k]?.destroy();
      this[k] = null;
    }
    this.bgl = this.pipe = this.bg = null;
  }
}
