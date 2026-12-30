import { Frustum } from './math_ext.mjs';

// GPU-driven frustum + distance-LOD culling and indirect draw compaction for WebGPU.
// Operates directly on the renderer's DrawIndexedIndirect buffer (5 u32 per slot)
// inside the same GPUCommandEncoder before the render pass — zero CPU readbacks.

export const CULL_FLAG_FRUSTUM = 1;
export const CULL_FLAG_DISTANCE = 2;

// 8 floats (32 bytes) per draw slot in the bounds buffer:
//   sphere: vec4f(worldX, worldY, worldZ, radius)
//   meta:   vec4f(baseInstances, minDistSq, maxDistSq, flags)
export const BOUNDS_STRIDE_FLOATS = 8;
export const BOUNDS_STRIDE_BYTES = BOUNDS_STRIDE_FLOATS * 4;

// Camera + frustum uniform block (8 * vec4f = 128 bytes):
//   planes[0..5]: normalized frustum planes (nx, ny, nz, d) where dot(n, p) + d >= -r is inside
//   cameraPos:    vec4f(cx, cy, cz, count)
//   lodParams:    vec4f(projScaleY, minPixelRadius, 0, 0)
export const CULL_UNIFORM_BYTES = 128;

export const CULL_WGSL = `
struct CullUniforms {
  planes: array<vec4f, 6>,
  cameraCount: vec4f,
  lodParams: vec4f,
}
struct DrawBounds {
  sphere: vec4f,
  info: vec4f,
}
struct DrawIndirect {
  indexCount: u32,
  instanceCount: u32,
  firstIndex: u32,
  baseVertex: i32,
  firstInstance: u32,
}

@group(0) @binding(0) var<uniform> U: CullUniforms;
@group(0) @binding(1) var<storage, read> bounds: array<DrawBounds>;
@group(0) @binding(2) var<storage, read_write> indirect: array<DrawIndirect>;

fn sphereInFrustum(c: vec3f, r: f32) -> bool {
  for (var i = 0u; i < 6u; i++) {
    let p = U.planes[i];
    if (dot(p.xyz, c) + p.w < -r) {
      return false;
    }
  }
  return true;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let id = gid.x;
  let count = u32(U.cameraCount.w);
  if (id >= count) { return; }

  let b = bounds[id];
  let flags = u32(b.info.w);
  let baseInstances = u32(b.info.x);
  if (baseInstances == 0u) {
    indirect[id].instanceCount = 0u;
    return;
  }

  var visible = true;
  let r = b.sphere.w;
  if ((flags & 1u) != 0u && r > 0.0) {
    visible = sphereInFrustum(b.sphere.xyz, r);
  }
  if (visible && (flags & 2u) != 0u) {
    let diff = b.sphere.xyz - U.cameraCount.xyz;
    let distSq = dot(diff, diff);
    if (distSq < b.info.y || (b.info.z > 0.0 && distSq > b.info.z)) {
      visible = false;
    }
    if (visible && U.lodParams.y > 0.0 && r > 0.0) {
      let projPx = (r * U.lodParams.x) / max(1.0, sqrt(distSq));
      if (projPx < U.lodParams.y) { visible = false; }
    }
  }

  indirect[id].instanceCount = select(0u, baseInstances, visible);
}
`;

// Per-instance GPU stream compaction for dense instanced scenery (trees, rocks, debris).
// Uses workgroup shared-memory compaction (64x fewer global atomic ops than per-thread atomics)
// and keeps uniform control flow across every workgroupBarrier() for strict WebGPU compliance.
// WGSL ballots have up to 128 bits. Unlike GLSL, WebGPU has no ballot count builtins.
const BALLOT_HELPERS = `enable subgroups;
fn subgroupBallotBitCount(mask: vec4u) -> u32 {
  return dot(countOneBits(mask), vec4u(1u));
}
fn subgroupBallotExclusiveBitCount(mask: vec4u, lane: u32) -> u32 {
  let word = lane >> 5u;
  let earlier = vec4u(0u, 1u, 2u, 3u) < vec4u(word);
  var prefix = select(vec4u(0u), vec4u(0xffffffffu), earlier);
  prefix[word] = (1u << (lane & 31u)) - 1u;
  return subgroupBallotBitCount(mask & prefix);
}`;

const SUBGROUP_RESERVE = `let ballot = subgroupBallot(visible);
  let total = subgroupBallotBitCount(ballot);
  var base = 0u;
  if (subgroupElect() && total != 0u) {
    base = atomicAdd(&wgCount, total);
  }
  let localIdx = subgroupBroadcastFirst(base) + subgroupBallotExclusiveBitCount(ballot, lane);`;

const LANE_RESERVE = `var localIdx = 0u;
  if (visible) {
    localIdx = atomicAdd(&wgCount, 1u);
  }`;

function compactShader(subgroups) {
  return `${subgroups ? BALLOT_HELPERS : ''}
struct CompactUniforms {
  planes: array<vec4f, 6>,
  cameraCount: vec4f,
  lodParams: vec4f,
}
struct DrawIndirectAtomic {
  indexCount: u32,
  instanceCount: atomic<u32>,
  firstIndex: u32,
  baseVertex: i32,
  firstInstance: u32,
}

@group(0) @binding(0) var<uniform> U: CompactUniforms;
@group(0) @binding(1) var<storage, read> spheres: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> outIndices: array<u32>;
@group(0) @binding(3) var<storage, read_write> indirect: DrawIndirectAtomic;

var<workgroup> wgCount: atomic<u32>;
var<workgroup> wgBase: u32;

@compute @workgroup_size(64)
fn main(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_id) lid: vec3u${subgroups ? ',\n  @builtin(subgroup_invocation_id) lane: u32' : ''}
) {
  if (lid.x == 0u) {
    atomicStore(&wgCount, 0u);
    wgBase = 0u;
  }
  workgroupBarrier();

  let id = gid.x;
  let count = u32(U.cameraCount.w);
  var visible = id < count;
  if (visible) {
    let s = spheres[id];
    if (s.w <= 0.0) {
      visible = false;
    } else {
      for (var i = 0u; i < 6u; i++) {
        let p = U.planes[i];
        if (dot(p.xyz, s.xyz) + p.w < -s.w) {
          visible = false;
          break;
        }
      }
      if (visible && U.lodParams.y > 0.0) {
        let d = length(s.xyz - U.cameraCount.xyz);
        if ((s.w * U.lodParams.x) / max(1.0, d) < U.lodParams.y) {
          visible = false;
        }
      }
    }
  }

  ${subgroups ? SUBGROUP_RESERVE : LANE_RESERVE}
  workgroupBarrier();

  if (lid.x == 0u) {
    let wgTotal = atomicLoad(&wgCount);
    if (wgTotal > 0u) {
      wgBase = atomicAdd(&indirect.instanceCount, wgTotal);
    }
  }
  workgroupBarrier();

  if (visible) {
    let dst = wgBase + localIdx;
    outIndices[dst] = id;
  }
}
`;
}

export const COMPACT_WGSL = compactShader(false);
export const COMPACT_SUBGROUPS_WGSL = compactShader(true);

// Two-tier GPU LOD stream compaction (near detail vs far proxy) in one workgroup-compacted pass.
// lodParams: (projScaleY, minPixelRadius, lodSplitDistSq, maxDistSq)
export const COMPACT_LOD_WGSL = `
struct CompactUniforms {
  planes: array<vec4f, 6>,
  cameraCount: vec4f,
  lodParams: vec4f,
}
struct DrawIndirectAtomic {
  indexCount: u32,
  instanceCount: atomic<u32>,
  firstIndex: u32,
  baseVertex: i32,
  firstInstance: u32,
}

@group(0) @binding(0) var<uniform> U: CompactUniforms;
@group(0) @binding(1) var<storage, read> spheres: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> nearIndices: array<u32>;
@group(0) @binding(3) var<storage, read_write> nearIndirect: DrawIndirectAtomic;
@group(0) @binding(4) var<storage, read_write> farIndices: array<u32>;
@group(0) @binding(5) var<storage, read_write> farIndirect: DrawIndirectAtomic;

var<workgroup> wgNearCount: atomic<u32>;
var<workgroup> wgFarCount: atomic<u32>;
var<workgroup> wgNearBase: u32;
var<workgroup> wgFarBase: u32;

@compute @workgroup_size(64)
fn main(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_id) lid: vec3u
) {
  if (lid.x == 0u) {
    atomicStore(&wgNearCount, 0u);
    atomicStore(&wgFarCount, 0u);
    wgNearBase = 0u;
    wgFarBase = 0u;
  }
  workgroupBarrier();

  let id = gid.x;
  let count = u32(U.cameraCount.w);
  var bucket = 0u; // 0 = culled, 1 = near detail, 2 = far proxy
  if (id < count) {
    let s = spheres[id];
    if (s.w > 0.0) {
      var vis = true;
      for (var i = 0u; i < 6u; i++) {
        let p = U.planes[i];
        if (dot(p.xyz, s.xyz) + p.w < -s.w) {
          vis = false;
          break;
        }
      }
      if (vis) {
        let diff = s.xyz - U.cameraCount.xyz;
        let distSq = dot(diff, diff);
        if (U.lodParams.w > 0.0 && distSq > U.lodParams.w) {
          vis = false;
        }
        if (vis && U.lodParams.y > 0.0) {
          if ((s.w * U.lodParams.x) / max(1.0, sqrt(distSq)) < U.lodParams.y) {
            vis = false;
          }
        }
        if (vis) {
          bucket = select(2u, 1u, distSq <= U.lodParams.z);
        }
      }
    }
  }

  var localIdx = 0u;
  if (bucket == 1u) {
    localIdx = atomicAdd(&wgNearCount, 1u);
  } else if (bucket == 2u) {
    localIdx = atomicAdd(&wgFarCount, 1u);
  }
  workgroupBarrier();

  if (lid.x == 0u) {
    let nTot = atomicLoad(&wgNearCount);
    if (nTot > 0u) { wgNearBase = atomicAdd(&nearIndirect.instanceCount, nTot); }
    let fTot = atomicLoad(&wgFarCount);
    if (fTot > 0u) { wgFarBase = atomicAdd(&farIndirect.instanceCount, fTot); }
  }
  workgroupBarrier();

  if (bucket == 1u) {
    nearIndices[wgNearBase + localIdx] = id;
  } else if (bucket == 2u) {
    farIndices[wgFarBase + localIdx] = id;
  }
}
`;

const _projScreen = { elements: new Float64Array(16) };
const _frustum = new Frustum();

// Extract 6 normalized frustum planes and optionally keep the same VP for Hi-Z.
// Accept matrix-like objects without pulling Matrix4 (and its scene graph) into gpu-cull.
export function extractFrustumPlanes(camera, out = new Float32Array(24), viewProjection = null) {
  const a = camera.projectionMatrix.elements, b = camera.matrixWorldInverse.elements;
  const vp = _projScreen.elements;
  for (let c = 0; c < 16; c += 4) {
    for (let r = 0; r < 4; r++) {
      vp[c + r] = a[r] * b[c] + a[4 + r] * b[c + 1] + a[8 + r] * b[c + 2] + a[12 + r] * b[c + 3];
    }
  }
  viewProjection?.set(vp);
  _frustum.setFromProjectionMatrix(_projScreen, camera?.depthClip);
  for (let i = 0; i < 6; i++) {
    const p = _frustum.planes[i];
    out[i * 4] = p.normal.x;
    out[i * 4 + 1] = p.normal.y;
    out[i * 4 + 2] = p.normal.z;
    out[i * 4 + 3] = p.constant;
  }
  return out;
}

// CPU reference parity test matching CULL_WGSL & COMPACT_WGSL bit-for-bit.
export function cullSphereCPU(planes, cx, cy, cz, r) {
  if (!(r > 0)) return true;
  for (let i = 0; i < 6; i++) {
    const o = i * 4;
    if (planes[o] * cx + planes[o + 1] * cy + planes[o + 2] * cz + planes[o + 3] < -r) return false;
  }
  return true;
}

// CPU reference parity for COMPACT_LOD_WGSL two-tier near/far LOD splitting.
export function cullSplitLodCPU(planes, camPos, spheres, { projScaleY = 0, minPixelRadius = 0, lodSplitDistSq = 0, maxDistSq = 0 } = {}) {
  const near = [], far = [];
  const count = (spheres.length / 4) | 0;
  for (let i = 0; i < count; i++) {
    const o = i * 4;
    const x = spheres[o], y = spheres[o + 1], z = spheres[o + 2], r = spheres[o + 3];
    if (!(r > 0) || !cullSphereCPU(planes, x, y, z, r)) continue;
    const dx = x - camPos.x, dy = y - camPos.y, dz = z - camPos.z;
    const distSq = dx * dx + dy * dy + dz * dz;
    if (maxDistSq > 0 && distSq > maxDistSq) continue;
    if (minPixelRadius > 0 && (r * projScaleY) / Math.max(1, Math.sqrt(distSq)) < minPixelRadius) continue;
    if (distSq <= lodSplitDistSq) near.push(i);
    else far.push(i);
  }
  return { near, far };
}

function getNestedMap(root, keys) {
  let m = root;
  for (let i = 0; i < keys.length - 1; i++) {
    let next = m.get(keys[i]);
    if (!next) {
      next = new WeakMap();
      m.set(keys[i], next);
    }
    m = next;
  }
  return m;
}

export class GPUCuller {
  constructor(device, capacity = 4096) {
    this.device = device;
    this.capacity = Math.max(64, capacity | 0);
    this.disposed = false;
    this.enabled = false;
    this.usesSubgroups = false;
    this.uniformData = new Float32Array(CULL_UNIFORM_BYTES / 4);
    this.compactUniformData = new Float32Array(CULL_UNIFORM_BYTES / 4);
    this.boundsData = new Float32Array(this.capacity * BOUNDS_STRIDE_FLOATS);
    this.dirtyLo = 0;
    this.dirtyHi = 0;
    this.uniformBuf = null;
    this.compactUniformBuf = null;
    this.boundsBuf = null;
    this.cullPipe = null;
    this.compactPipe = null;
    this.compactLodPipe = null;
    this.cullLayout = null;
    this.compactLayout = null;
    this.compactLodLayout = null;
    this.bindCache = new WeakMap();
    this.compactBindCache = new WeakMap();
    this.lodBindCache = new WeakMap();
    this.init();
  }

  init() {
    const d = this.device;
    if (!d?.createComputePipeline) return;
    try {
      this.uniformBuf = d.createBuffer({
        label: 'gpu-cull-uniforms',
        size: CULL_UNIFORM_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
      });
      this.compactUniformBuf = d.createBuffer({
        label: 'gpu-compact-uniforms',
        size: CULL_UNIFORM_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
      });
      this.boundsBuf = d.createBuffer({
        label: 'gpu-cull-bounds',
        size: this.capacity * BOUNDS_STRIDE_BYTES,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
      });
      this.cullLayout = d.createBindGroupLayout({
        label: 'gpu-cull-layout',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }
        ]
      });
      this.cullPipe = d.createComputePipeline({
        label: 'gpu-cull-pipe',
        layout: d.createPipelineLayout({ bindGroupLayouts: [this.cullLayout] }),
        compute: { module: d.createShaderModule({ label: 'gpu-cull-wgsl', code: CULL_WGSL }), entryPoint: 'main' }
      });
      this.compactLayout = d.createBindGroupLayout({
        label: 'gpu-compact-layout',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }
        ]
      });
      const compactLayout = d.createPipelineLayout({ bindGroupLayouts: [this.compactLayout] });
      const makeCompact = code => d.createComputePipeline({
        label: 'gpu-compact-pipe', layout: compactLayout,
        compute: { module: d.createShaderModule({ label: 'gpu-compact-wgsl', code }), entryPoint: 'main' }
      });
      const hasSubgroups = Boolean(this.device?.features?.has?.('subgroups'));
      const usePortable = () => {
        this.usesSubgroups = false;
        this.compactPipe = makeCompact(COMPACT_WGSL);
      };
      if (hasSubgroups) {
        // Browser WebGPU normally reports invalid shaders via validation scopes,
        // not exceptions. Handle both without changing the synchronous init API.
        const scoped = d.pushErrorScope && d.popErrorScope;
        if (scoped) d.pushErrorScope('validation');
        try {
          this.compactPipe = makeCompact(COMPACT_SUBGROUPS_WGSL);
          this.usesSubgroups = true;
        } catch {
          this.usesSubgroups = false;
        }
        if (scoped) d.popErrorScope().then(error => {
          if (error && this.usesSubgroups && !this.disposed) usePortable();
        }).catch(() => this.dispose());
      }
      if (!this.usesSubgroups) usePortable();
      this.compactLodLayout = d.createBindGroupLayout({
        label: 'gpu-compact-lod-layout',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }
        ]
      });
      this.compactLodPipe = d.createComputePipeline({
        label: 'gpu-compact-lod-pipe',
        layout: d.createPipelineLayout({ bindGroupLayouts: [this.compactLodLayout] }),
        compute: { module: d.createShaderModule({ label: 'gpu-compact-lod-wgsl', code: COMPACT_LOD_WGSL }), entryPoint: 'main' }
      });
      this.enabled = true;
    } catch {
      this.dispose();
    }
  }

  ensureCapacity(slotCount) {
    if (slotCount <= this.capacity || !this.enabled) return;
    const nextCap = Math.max(this.capacity * 2, slotCount);
    const nextData = new Float32Array(nextCap * BOUNDS_STRIDE_FLOATS);
    nextData.set(this.boundsData);
    this.boundsBuf?.destroy();
    this.boundsData = nextData;
    this.capacity = nextCap;
    this.boundsBuf = this.device.createBuffer({
      label: 'gpu-cull-bounds',
      size: nextCap * BOUNDS_STRIDE_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
    });
    this.dirtyLo = 0;
    this.dirtyHi = this.capacity;
    this.bindCache = new WeakMap();
  }

  setSlot(slot, cx, cy, cz, radius, baseInstances, flags = CULL_FLAG_FRUSTUM, minDistSq = 0, maxDistSq = 0) {
    if (slot >= this.capacity) this.ensureCapacity(slot + 1);
    const o = slot * BOUNDS_STRIDE_FLOATS;
    const b = this.boundsData;
    const fx = Math.fround(cx), fy = Math.fround(cy), fz = Math.fround(cz), fr = Math.fround(radius);
    const fMin = Math.fround(minDistSq), fMax = Math.fround(maxDistSq);
    if (
      b[o] === fx &&
      b[o + 1] === fy &&
      b[o + 2] === fz &&
      b[o + 3] === fr &&
      b[o + 4] === baseInstances &&
      b[o + 5] === fMin &&
      b[o + 6] === fMax &&
      b[o + 7] === flags
    ) {
      return;
    }
    b[o] = fx;
    b[o + 1] = fy;
    b[o + 2] = fz;
    b[o + 3] = fr;
    b[o + 4] = baseInstances;
    b[o + 5] = fMin;
    b[o + 6] = fMax;
    b[o + 7] = flags;
    if (this.dirtyHi <= this.dirtyLo) {
      this.dirtyLo = slot;
      this.dirtyHi = slot + 1;
    } else {
      if (slot < this.dirtyLo) this.dirtyLo = slot;
      if (slot + 1 > this.dirtyHi) this.dirtyHi = slot + 1;
    }
  }

  dispatchIndirectCull(encoder, camera, indirectBuffer, slotCount, { projScaleY = 0, minPixelRadius = 0, timestampWrites = null, forceDispatch = false } = {}) {
    if (!this.enabled || this.disposed || !(slotCount > 0) || !indirectBuffer) return false;
    const u = this.uniformData;
    extractFrustumPlanes(camera, u);
    u[24] = camera.position.x;
    u[25] = camera.position.y;
    u[26] = camera.position.z;
    u[27] = slotCount;
    u[28] = projScaleY;
    u[29] = minPixelRadius;
    u[30] = 0;
    u[31] = 0;
    const prevU = this._lastUniform;
    let uniformDirty = !prevU;
    if (prevU) {
      for (let i = 0; i < 32; i++) if (prevU[i] !== u[i]) { uniformDirty = true; break; }
    }
    if (uniformDirty) {
      const dst = prevU || (this._lastUniform = new Float32Array(32));
      dst.set(u);
      this.device.queue.writeBuffer(this.uniformBuf, 0, u);
    }
    const hi = Math.min(this.dirtyHi, slotCount);
    const boundsDirty = hi > this.dirtyLo;
    if (boundsDirty) {
      const startFloats = this.dirtyLo * BOUNDS_STRIDE_FLOATS;
      const countFloats = (hi - this.dirtyLo) * BOUNDS_STRIDE_FLOATS;
      this.device.queue.writeBuffer(this.boundsBuf, startFloats * 4, this.boundsData, startFloats, countFloats);
      this.dirtyLo = 0;
      this.dirtyHi = 0;
    }
    if (!uniformDirty && !boundsDirty && !forceDispatch &&
        this._lastIndirectBuf === indirectBuffer && this._lastSlotCount === slotCount) {
      return true;
    }
    this._lastIndirectBuf = indirectBuffer;
    this._lastSlotCount = slotCount;

    let bg = this.bindCache.get(indirectBuffer);
    if (!bg) {
      bg = this.device.createBindGroup({
        layout: this.cullLayout,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf } },
          { binding: 1, resource: { buffer: this.boundsBuf } },
          { binding: 2, resource: { buffer: indirectBuffer } }
        ]
      });
      this.bindCache.set(indirectBuffer, bg);
    }
    const tw = timestampWrites?.('gpu-indirect-cull');
    const pass = encoder.beginComputePass(tw ? { label: 'gpu-indirect-cull', timestampWrites: tw } : { label: 'gpu-indirect-cull' });
    pass.setPipeline(this.cullPipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(slotCount / 64));
    pass.end();
    return true;
  }

  dispatchInstanceCompaction(encoder, camera, spheresBuffer, outIndicesBuffer, indirectBuffer, instanceCount, { projScaleY = 0, minPixelRadius = 0, timestampWrites = null } = {}) {
    if (!this.enabled || this.disposed || !(instanceCount > 0)) return false;
    const u = this.compactUniformData;
    extractFrustumPlanes(camera, u);
    u[24] = camera.position.x;
    u[25] = camera.position.y;
    u[26] = camera.position.z;
    u[27] = instanceCount;
    u[28] = projScaleY;
    u[29] = minPixelRadius;
    u[30] = 0;
    u[31] = 0;
    this.device.queue.writeBuffer(this.compactUniformBuf, 0, u);
    // Reset atomic instanceCount at byte offset 4 before compaction.
    this.device.queue.writeBuffer(indirectBuffer, 4, ZERO_U32);
    const leaf = getNestedMap(this.compactBindCache, [spheresBuffer, outIndicesBuffer, indirectBuffer]);
    let bg = leaf.get(indirectBuffer);
    if (!bg) {
      bg = this.device.createBindGroup({
        layout: this.compactLayout,
        entries: [
          { binding: 0, resource: { buffer: this.compactUniformBuf } },
          { binding: 1, resource: { buffer: spheresBuffer } },
          { binding: 2, resource: { buffer: outIndicesBuffer } },
          { binding: 3, resource: { buffer: indirectBuffer } }
        ]
      });
      leaf.set(indirectBuffer, bg);
    }
    const tw = timestampWrites?.('gpu-instance-compact');
    const pass = encoder.beginComputePass(tw ? { label: 'gpu-instance-compact', timestampWrites: tw } : { label: 'gpu-instance-compact' });
    pass.setPipeline(this.compactPipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(instanceCount / 64));
    pass.end();
    return true;
  }

  dispatchLodCompaction(
    encoder,
    camera,
    spheresBuffer,
    nearIndicesBuffer,
    nearIndirectBuffer,
    farIndicesBuffer,
    farIndirectBuffer,
    instanceCount,
    { projScaleY = 0, minPixelRadius = 0, lodSplitDistSq = 0, maxDistSq = 0, timestampWrites = null } = {}
  ) {
    if (!this.enabled || this.disposed || !(instanceCount > 0)) return false;
    const u = this.compactUniformData;
    extractFrustumPlanes(camera, u);
    u[24] = camera.position.x;
    u[25] = camera.position.y;
    u[26] = camera.position.z;
    u[27] = instanceCount;
    u[28] = projScaleY;
    u[29] = minPixelRadius;
    u[30] = lodSplitDistSq;
    u[31] = maxDistSq;
    this.device.queue.writeBuffer(this.compactUniformBuf, 0, u);
    this.device.queue.writeBuffer(nearIndirectBuffer, 4, ZERO_U32);
    this.device.queue.writeBuffer(farIndirectBuffer, 4, ZERO_U32);
    const leaf = getNestedMap(this.lodBindCache, [spheresBuffer, nearIndicesBuffer, nearIndirectBuffer, farIndicesBuffer, farIndirectBuffer]);
    let bg = leaf.get(farIndirectBuffer);
    if (!bg) {
      bg = this.device.createBindGroup({
        layout: this.compactLodLayout,
        entries: [
          { binding: 0, resource: { buffer: this.compactUniformBuf } },
          { binding: 1, resource: { buffer: spheresBuffer } },
          { binding: 2, resource: { buffer: nearIndicesBuffer } },
          { binding: 3, resource: { buffer: nearIndirectBuffer } },
          { binding: 4, resource: { buffer: farIndicesBuffer } },
          { binding: 5, resource: { buffer: farIndirectBuffer } }
        ]
      });
      leaf.set(farIndirectBuffer, bg);
    }
    const tw = timestampWrites?.('gpu-lod-compact');
    const pass = encoder.beginComputePass(tw ? { label: 'gpu-lod-compact', timestampWrites: tw } : { label: 'gpu-lod-compact' });
    pass.setPipeline(this.compactLodPipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(instanceCount / 64));
    pass.end();
    return true;
  }

  dispose() {
    this.disposed = true;
    this.enabled = false;
    this.usesSubgroups = false;
    this.uniformBuf?.destroy();
    this.compactUniformBuf?.destroy();
    this.boundsBuf?.destroy();
    this.uniformBuf = this.compactUniformBuf = this.boundsBuf = null;
    this.cullPipe = this.compactPipe = this.compactLodPipe = null;
  }
}

const ZERO_U32 = new Uint32Array([0]);
