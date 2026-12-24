// 4x MSAA Virtualized Meshlet Cluster Engine (WebGPU 1.0 Core, VGM3-compatible cluster DAG).
// Inspired by open-scenes web/vgm_cluster_engine.js: omits 1-spp VisBuffer software rasterization
// so ultra-high-detail hero hulls (hero spacecraft, vehicles) and remastered biome props render
// natively inside renderer.js's 4x MSAA forward pass with per-cluster frustum + screen-space
// LOD error culling via workgroup shared-memory compaction into DrawIndexedIndirect.
import { extractFrustumPlanes } from './webgpu_cull.mjs';

export const VGM_MAGIC = 0x334d4756; // "VGM3"
export const MESHLET_MAX_VERTS = 64;
export const MESHLET_MAX_TRIS = 124;

// ClusterMeta struct: 16 floats = 64 bytes per cluster
//   sphere:     vec4f(cx, cy, cz, radius)          // local-space bounding sphere
//   lodBounds:  vec4f(parentError, selfError, minDist, maxDist)
//   drawInfo:   vec4u(indexCount, firstIndex, baseVertex, instanceId)
//   coneAxis:   vec4f(axisX, axisY, axisZ, coneCutoff) // backface normal cone culling
export const CLUSTER_META_BYTES = 64;

// Uniform layout: 10 * vec4f = 160 bytes (padded to 160 B)
//   planes[6]:  array<vec4f, 6> (96 B)
//   camError:   vec4f(camX, camY, camZ, projScaleY)
//   counts:     vec4f(clusterCount, errorThresholdPx, enableConeCull, 0)
//   modelRow0..3 (instance world matrix passed in separate storage buffer per instance)
export const MESHLET_CULL_UNIFORM_BYTES = 128;

export const MESHLET_CULL_WGSL = `
struct MeshletCullU {
  planes: array<vec4f, 6>,
  camError: vec4f,
  counts: vec4f,
}

struct ClusterMeta {
  sphere: vec4f,
  lodBounds: vec4f,
  drawInfo: vec4u,
  coneAxis: vec4f,
}

struct InstanceXform {
  model: mat4x4f,
}

struct DrawIndexedIndirect {
  indexCount: u32,
  instanceCount: u32,
  firstIndex: u32,
  baseVertex: i32,
  firstInstance: u32,
}

struct VisibleCounter {
  count: atomic<u32>,
}

@group(0) @binding(0) var<uniform> U: MeshletCullU;
@group(0) @binding(1) var<storage, read> clusters: array<ClusterMeta>;
@group(0) @binding(2) var<storage, read> instances: array<InstanceXform>;
@group(0) @binding(3) var<storage, read_write> outDraws: array<DrawIndexedIndirect>;
@group(0) @binding(4) var<storage, read_write> visibleClusters: array<u32>;
@group(0) @binding(5) var<storage, read_write> counter: VisibleCounter;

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
  let total = u32(U.counts.x);
  var visible = id < total;
  var c: ClusterMeta;

  if (visible) {
    c = clusters[id];
    let instId = c.drawInfo.w;
    let M = instances[instId].model;
    let wc = (M * vec4f(c.sphere.xyz, 1.0)).xyz;
    let sx = length(M[0].xyz);
    let sy = length(M[1].xyz);
    let sz = length(M[2].xyz);
    let maxS = max(sx, max(sy, sz));
    let wr = c.sphere.w * maxS;

    // 1. World-space frustum sphere cull
    for (var i = 0u; i < 6u; i++) {
      let pl = U.planes[i];
      if (dot(pl.xyz, wc) + pl.w < -wr) {
        visible = false;
        break;
      }
    }

    // 2. Projected screen-space geometric error LOD selection (DAG cut: selfError <= T < parentError)
    if (visible && U.camError.w > 0.0) {
      let dist = max(1.0, length(wc - U.camError.xyz) - wr);
      let selfPx = (c.lodBounds.y * maxS * U.camError.w) / dist;
      let parentPx = (c.lodBounds.x * maxS * U.camError.w) / dist;
      let thresh = U.counts.y;
      if (c.lodBounds.x > 0.0 && parentPx <= thresh) {
        visible = false; // Coarser parent cluster already meets screen-space error budget
      }
      if (c.lodBounds.y > 0.0 && selfPx > thresh) {
        visible = false; // Finer child clusters handle this close distance
      }
    }

    // 3. Backface normal-cone cluster culling (skips entire back-facing meshlets on hulls)
    if (visible && U.counts.z > 0.5 && c.coneAxis.w < 0.99) {
      let wAxis = normalize((M * vec4f(c.coneAxis.xyz, 0.0)).xyz);
      let toEye = normalize(U.camError.xyz - wc);
      if (dot(toEye, wAxis) < -c.coneAxis.w) {
        visible = false;
      }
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
      wgBase = atomicAdd(&counter.count, wgTotal);
    }
  }
  workgroupBarrier();

  if (visible) {
    let dst = wgBase + localIdx;
    visibleClusters[dst] = id;
    outDraws[dst] = DrawIndexedIndirect(
      c.drawInfo.x,
      1u,
      c.drawInfo.y,
      i32(c.drawInfo.z),
      c.drawInfo.w
    );
  }
}
`;

// Multi-asset fixed-slot meshlet culling: operates on up to N distinct hero meshes in ONE
// compute pass by writing each cluster's DrawIndexedIndirect command at its own fixed slot
// so each mesh can issue its contiguous indirect draw slice against its own vertex/index buffer.
export const MESHLET_MULTI_CULL_WGSL = `
struct MeshletCullU {
  planes: array<vec4f, 6>,
  camError: vec4f,
  counts: vec4f,
}
struct ClusterMeta {
  sphere: vec4f,
  lodBounds: vec4f,
  drawInfo: vec4u,
  coneAxis: vec4f,
}
struct InstanceXform {
  model: mat4x4f,
}
struct DrawIndexedIndirect {
  indexCount: u32,
  instanceCount: u32,
  firstIndex: u32,
  baseVertex: i32,
  firstInstance: u32,
}
@group(0) @binding(0) var<uniform> U: MeshletCullU;
@group(0) @binding(1) var<storage, read> clusters: array<ClusterMeta>;
@group(0) @binding(2) var<storage, read> instances: array<InstanceXform>;
@group(0) @binding(3) var<storage, read_write> outDraws: array<DrawIndexedIndirect>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let id = gid.x;
  let total = u32(U.counts.x);
  if (id >= total) { return; }
  let c = clusters[id];
  let instId = c.drawInfo.w;
  let M = instances[instId].model;
  let wc = (M * vec4f(c.sphere.xyz, 1.0)).xyz;
  let sx = length(M[0].xyz);
  let sy = length(M[1].xyz);
  let sz = length(M[2].xyz);
  let maxS = max(sx, max(sy, sz));
  let wr = c.sphere.w * maxS;
  var visible = true;

  for (var i = 0u; i < 6u; i++) {
    let pl = U.planes[i];
    if (dot(pl.xyz, wc) + pl.w < -wr) {
      visible = false;
      break;
    }
  }
  if (visible && U.camError.w > 0.0) {
    let dist = max(1.0, length(wc - U.camError.xyz) - wr);
    let selfPx = (c.lodBounds.y * maxS * U.camError.w) / dist;
    let parentPx = (c.lodBounds.x * maxS * U.camError.w) / dist;
    let thresh = U.counts.y;
    if (c.lodBounds.x > 0.0 && parentPx <= thresh) { visible = false; }
    if (c.lodBounds.y > 0.0 && selfPx > thresh) { visible = false; }
  }
  if (visible && U.counts.z > 0.5 && c.coneAxis.w < 0.85) {
    let wAxis = normalize((M * vec4f(c.coneAxis.xyz, 0.0)).xyz);
    let toEye = normalize(U.camError.xyz - wc);
    if (dot(toEye, wAxis) < -c.coneAxis.w) { visible = false; }
  }

  outDraws[id] = DrawIndexedIndirect(
    c.drawInfo.x,
    select(0u, 1u, visible),
    c.drawInfo.y,
    i32(c.drawInfo.z),
    0u
  );
}
`;

// Partition any Three.js BufferGeometry into contiguous meshlet clusters (up to maxTris per cluster)
// with tight bounding spheres and backface normal cones ready for VgmMeshletEngine.
export function buildMeshletClusters(geometry, { maxTris = MESHLET_MAX_TRIS, instanceId = 0, selfError = 0, parentError = 1e6 } = {}) {
  const posAttr = geometry?.attributes?.position;
  if (!posAttr || posAttr.count < 3) throw new Error('buildMeshletClusters requires a position attribute');
  const normAttr = geometry.attributes.normal || null;
  const idxAttr = geometry.index;
  const triCount = idxAttr ? Math.floor(idxAttr.count / 3) : Math.floor(posAttr.count / 3);
  const indices = new Uint32Array(triCount * 3);
  for (let i = 0; i < triCount * 3; i++) {
    indices[i] = idxAttr ? idxAttr.getX(i) : i;
  }

  const clusters = [];
  for (let t0 = 0; t0 < triCount; t0 += maxTris) {
    const tEnd = Math.min(triCount, t0 + maxTris);
    const count = tEnd - t0;
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    let nxSum = 0, nySum = 0, nzSum = 0;

    for (let t = t0; t < tEnd; t++) {
      const i0 = indices[t * 3], i1 = indices[t * 3 + 1], i2 = indices[t * 3 + 2];
      const ax = posAttr.getX(i0), ay = posAttr.getY(i0), az = posAttr.getZ(i0);
      const bx = posAttr.getX(i1), by = posAttr.getY(i1), bz = posAttr.getZ(i1);
      const cx = posAttr.getX(i2), cy = posAttr.getY(i2), cz = posAttr.getZ(i2);
      minX = Math.min(minX, ax, bx, cx); maxX = Math.max(maxX, ax, bx, cx);
      minY = Math.min(minY, ay, by, cy); maxY = Math.max(maxY, ay, by, cy);
      minZ = Math.min(minZ, az, bz, cz); maxZ = Math.max(maxZ, az, bz, cz);
      if (normAttr) {
        nxSum += normAttr.getX(i0) + normAttr.getX(i1) + normAttr.getX(i2);
        nySum += normAttr.getY(i0) + normAttr.getY(i1) + normAttr.getY(i2);
        nzSum += normAttr.getZ(i0) + normAttr.getZ(i1) + normAttr.getZ(i2);
      } else {
        const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
        const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
        nxSum += e1y * e2z - e1z * e2y;
        nySum += e1z * e2x - e1x * e2z;
        nzSum += e1x * e2y - e1y * e2x;
      }
    }

    const cx = 0.5 * (minX + maxX), cy = 0.5 * (minY + maxY), cz = 0.5 * (minZ + maxZ);
    let maxR2 = 0;
    for (let t = t0; t < tEnd; t++) {
      for (let k = 0; k < 3; k++) {
        const vi = indices[t * 3 + k];
        const dx = posAttr.getX(vi) - cx, dy = posAttr.getY(vi) - cy, dz = posAttr.getZ(vi) - cz;
        const r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > maxR2) maxR2 = r2;
      }
    }
    const nLen = Math.hypot(nxSum, nySum, nzSum);
    const axisX = nLen > 1e-5 ? nxSum / nLen : 0;
    const axisY = nLen > 1e-5 ? nySum / nLen : 0;
    const axisZ = nLen > 1e-5 ? nzSum / nLen : 1;

    // Conservative cone cutoff: sin(maxHalfAngle) across all triangles in this cluster
    let minDot = 1.0;
    for (let t = t0; t < tEnd; t++) {
      const i0 = indices[t * 3], i1 = indices[t * 3 + 1], i2 = indices[t * 3 + 2];
      const ax = posAttr.getX(i0), ay = posAttr.getY(i0), az = posAttr.getZ(i0);
      const bx = posAttr.getX(i1), by = posAttr.getY(i1), bz = posAttr.getZ(i1);
      const cx2 = posAttr.getX(i2), cy2 = posAttr.getY(i2), cz2 = posAttr.getZ(i2);
      const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
      const e2x = cx2 - ax, e2y = cy2 - ay, e2z = cz2 - az;
      const fx = e1y * e2z - e1z * e2y, fy = e1z * e2x - e1x * e2z, fz = e1x * e2y - e1y * e2x;
      const fl = Math.hypot(fx, fy, fz);
      if (fl > 1e-6) {
        const d = (fx * axisX + fy * axisY + fz * axisZ) / fl;
        if (d < minDot) minDot = d;
      }
    }
    const coneCutoff = minDot <= 0 ? 1.0 : Math.min(1.0, Math.sqrt(Math.max(0, 1 - minDot * minDot)) + 0.08);

    clusters.push({
      sphere: [cx, cy, cz, Math.sqrt(maxR2)],
      lodBounds: [parentError, selfError, 0, 0],
      indexCount: count * 3,
      firstIndex: t0 * 3,
      baseVertex: 0,
      instanceId,
      coneAxis: [axisX, axisY, axisZ, coneCutoff]
    });
  }

  return { clusters, indices, clusterCount: clusters.length, triangleCount: triCount };
}

// Pack cluster metadata array into the 64-byte/cluster GPU storage layout.
export function packClusterMetaBuffer(clusters) {
  const buf = new ArrayBuffer(clusters.length * CLUSTER_META_BYTES);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);
  for (let i = 0; i < clusters.length; i++) {
    const c = clusters[i];
    const o = i * 16;
    f32[o + 0] = c.sphere[0]; f32[o + 1] = c.sphere[1]; f32[o + 2] = c.sphere[2]; f32[o + 3] = c.sphere[3];
    f32[o + 4] = c.lodBounds[0]; f32[o + 5] = c.lodBounds[1]; f32[o + 6] = c.lodBounds[2]; f32[o + 7] = c.lodBounds[3];
    u32[o + 8] = c.indexCount; u32[o + 9] = c.firstIndex; u32[o + 10] = c.baseVertex; u32[o + 11] = c.instanceId;
    f32[o + 12] = c.coneAxis[0]; f32[o + 13] = c.coneAxis[1]; f32[o + 14] = c.coneAxis[2]; f32[o + 15] = c.coneAxis[3];
  }
  return buf;
}

const ZERO_U32 = new Uint32Array([0]);

export class VgmMeshletEngine {
  constructor(device, { maxClusters = 8192, maxInstances = 256, clearIndirect = false } = {}) {
    this.clearIndirect = clearIndirect;
    this.device = device;
    this.maxClusters = Math.max(64, maxClusters | 0);
    this.maxInstances = Math.max(1, maxInstances | 0);
    this.uniformData = new Float32Array(MESHLET_CULL_UNIFORM_BYTES / 4);
    this.enabled = false;
    this.disposed = false;
    this.clusterCount = 0;
    this.init();
  }

  init() {
    const d = this.device;
    if (!d?.createComputePipeline) return;
    try {
      this.uniformBuf = d.createBuffer({
        label: 'vgm-meshlet-uniforms',
        size: MESHLET_CULL_UNIFORM_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
      });
      this.clusterBuf = d.createBuffer({
        label: 'vgm-cluster-meta',
        size: this.maxClusters * CLUSTER_META_BYTES,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
      });
      this.instanceBuf = d.createBuffer({
        label: 'vgm-instance-xforms',
        size: this.maxInstances * 64,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
      });
      this.indirectBuf = d.createBuffer({
        label: 'vgm-draw-indirect',
        size: this.maxClusters * 20,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC | (this.clearIndirect ? GPUBufferUsage.COPY_DST : 0)
      });
      this.visibleBuf = d.createBuffer({
        label: 'vgm-visible-clusters',
        size: this.maxClusters * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
      });
      this.counterBuf = d.createBuffer({
        label: 'vgm-visible-counter',
        size: 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
      });

      this.cullBGL = d.createBindGroupLayout({
        label: 'vgm-meshlet-cull-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }
        ]
      });
      this.cullPipe = d.createComputePipeline({
        label: 'vgm-meshlet-cull-pipe',
        layout: d.createPipelineLayout({ label: 'vgm-meshlet-cull-pl', bindGroupLayouts: [this.cullBGL] }),
        compute: { module: d.createShaderModule({ label: 'vgm-meshlet-cull-wgsl', code: MESHLET_CULL_WGSL }), entryPoint: 'main' }
      });
      this.cullBG = d.createBindGroup({
        layout: this.cullBGL,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf } },
          { binding: 1, resource: { buffer: this.clusterBuf } },
          { binding: 2, resource: { buffer: this.instanceBuf } },
          { binding: 3, resource: { buffer: this.indirectBuf } },
          { binding: 4, resource: { buffer: this.visibleBuf } },
          { binding: 5, resource: { buffer: this.counterBuf } }
        ]
      });
      this.multiBGL = d.createBindGroupLayout({
        label: 'vgm-meshlet-multi-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }
        ]
      });
      this.multiPipe = d.createComputePipeline({
        label: 'vgm-meshlet-multi-pipe',
        layout: d.createPipelineLayout({ label: 'vgm-meshlet-multi-pl', bindGroupLayouts: [this.multiBGL] }),
        compute: { module: d.createShaderModule({ label: 'vgm-meshlet-multi-wgsl', code: MESHLET_MULTI_CULL_WGSL }), entryPoint: 'main' }
      });
      this.multiBG = d.createBindGroup({
        layout: this.multiBGL,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf } },
          { binding: 1, resource: { buffer: this.clusterBuf } },
          { binding: 2, resource: { buffer: this.instanceBuf } },
          { binding: 3, resource: { buffer: this.indirectBuf } }
        ]
      });
      this.clusterStage = new Float32Array(this.maxClusters * 16);
      this.clusterStageU32 = new Uint32Array(this.clusterStage.buffer);
      this.instanceStage = new Float32Array(this.maxInstances * 16);
      this.enabled = true;
    } catch {
      this.dispose();
    }
  }

  uploadClusters(clusters, instanceMatrices) {
    if (!this.enabled || this.disposed) return false;
    this._lastBatchClusters = null;
    this._lastSlices = null;
    this._hasInstanceData = false;
    const count = Math.min(clusters.length, this.maxClusters);
    const packed = packClusterMetaBuffer(clusters.slice(0, count));
    this.device.queue.writeBuffer(this.clusterBuf, 0, packed);
    this.clusterCount = count;
    if (instanceMatrices) {
      const m = instanceMatrices instanceof Float32Array ? instanceMatrices : new Float32Array(instanceMatrices);
      this.device.queue.writeBuffer(this.instanceBuf, 0, m.subarray(0, Math.min(m.length, this.maxInstances * 16)));
    }
    return true;
  }

  dispatchCull(encoder, camera, { projScaleY = 900, errorThresholdPx = 1.5, coneCull = true, timestampWrites = null } = {}) {
    if (!this.enabled || this.disposed || !(this.clusterCount > 0)) return false;
    const u = this.uniformData;
    extractFrustumPlanes(camera, u);
    u[24] = camera.position.x; u[25] = camera.position.y; u[26] = camera.position.z; u[27] = projScaleY;
    u[28] = this.clusterCount; u[29] = errorThresholdPx; u[30] = coneCull ? 1.0 : 0.0; u[31] = 0;
    this.device.queue.writeBuffer(this.uniformBuf, 0, u);
    this.device.queue.writeBuffer(this.counterBuf, 0, ZERO_U32);

    // Fixed-count indirect consumers need the compacted tail to be empty.
    if (this.clearIndirect) encoder.clearBuffer(this.indirectBuf);
    const tw = timestampWrites?.('vgm-meshlet-cull');
    const pass = encoder.beginComputePass(tw ? { label: 'vgm-meshlet-cull', timestampWrites: tw } : { label: 'vgm-meshlet-cull' });
    pass.setPipeline(this.cullPipe);
    pass.setBindGroup(0, this.cullBG);
    pass.dispatchWorkgroups(Math.ceil(this.clusterCount / 64));
    pass.end();
    return true;
  }

  // Upload and cull up to maxInstances distinct rigid meshes in one shared pass.
  // Returns array of { offset, count } slices in indirectBuf matching input batches.
  uploadMultiBatches(batches) {
    if (!this.enabled || this.disposed || !batches.length) return null;
    const f32 = this.clusterStage, u32 = this.clusterStageU32, inst = this.instanceStage;
    const prevClusters = this._lastBatchClusters;
    let sameClusters = !!(prevClusters && prevClusters.length === batches.length);
    if (sameClusters) {
      for (let b = 0; b < batches.length; b++) {
        if (prevClusters[b] !== batches[b].clusters) { sameClusters = false; break; }
      }
    }
    if (sameClusters && this._lastSlices) {
      let instIdx = 0, instDirty = !this._hasInstanceData;
      const slices = this._lastSlices;
      for (let b = 0; b < batches.length && instIdx < this.maxInstances; b++) {
        if (!slices[b]) continue;
        const m = batches[b].matrix, base = instIdx * 16;
        if (!instDirty) {
          for (let k = 0; k < 16; k++) {
            if (inst[base + k] !== Math.fround(m[k])) { instDirty = true; break; }
          }
        }
        if (instDirty) inst.set(m, base);
        instIdx++;
      }
      if (instDirty || instIdx !== this._lastInstCount) {
        this.device.queue.writeBuffer(this.instanceBuf, 0, inst, 0, instIdx * 16);
        this._hasInstanceData = true;
        this._lastInstCount = instIdx;
      }
      return slices;
    }
    let total = 0, instIdx = 0;
    const slices = [];
    const clusterRefs = new Array(batches.length);
    for (let b = 0; b < batches.length && instIdx < this.maxInstances; b++) {
      const { clusters, matrix } = batches[b];
      clusterRefs[b] = clusters;
      if (!clusters?.length || total + clusters.length > this.maxClusters) {
        slices.push(null);
        continue;
      }
      const start = total;
      inst.set(matrix, instIdx * 16);
      for (let i = 0; i < clusters.length; i++) {
        const c = clusters[i], o = total * 16;
        const s = c.sphere, lb = c.lodBounds, ca = c.coneAxis;
        f32[o] = s ? s[0] : c.cx; f32[o + 1] = s ? s[1] : c.cy; f32[o + 2] = s ? s[2] : c.cz; f32[o + 3] = s ? s[3] : c.radius;
        f32[o + 4] = lb ? lb[0] : (c.parentError ?? 1e6); f32[o + 5] = lb ? lb[1] : (c.selfError ?? 0);
        f32[o + 6] = lb ? lb[2] : 0; f32[o + 7] = lb ? lb[3] : 0;
        u32[o + 8] = c.indexCount >>> 0;
        u32[o + 9] = c.firstIndex >>> 0;
        u32[o + 10] = (c.baseVertex | 0) >>> 0;
        u32[o + 11] = instIdx >>> 0;
        f32[o + 12] = ca ? ca[0] : (c.coneAxisX ?? 0); f32[o + 13] = ca ? ca[1] : (c.coneAxisY ?? 0);
        f32[o + 14] = ca ? ca[2] : (c.coneAxisZ ?? 1); f32[o + 15] = ca ? ca[3] : (c.coneCutoff ?? 1);
        total++;
      }
      slices.push({ offset: start * 20, count: clusters.length });
      instIdx++;
    }
    if (!total) return null;
    this.device.queue.writeBuffer(this.clusterBuf, 0, f32, 0, total * 16);
    this.device.queue.writeBuffer(this.instanceBuf, 0, inst, 0, instIdx * 16);
    this.clusterCount = total;
    this._lastBatchClusters = clusterRefs;
    this._lastSlices = slices;
    this._hasInstanceData = true;
    this._lastInstCount = instIdx;
    return slices;
  }

  dispatchMultiCull(encoder, camera, { projScaleY = 900, errorThresholdPx = 1.5, coneCull = true, timestampWrites = null } = {}) {
    if (!this.enabled || this.disposed || !(this.clusterCount > 0)) return false;
    const u = this.uniformData;
    extractFrustumPlanes(camera, u);
    u[24] = camera.position.x; u[25] = camera.position.y; u[26] = camera.position.z; u[27] = projScaleY;
    u[28] = this.clusterCount; u[29] = errorThresholdPx; u[30] = coneCull ? 1.0 : 0.0; u[31] = 0;
    this.device.queue.writeBuffer(this.uniformBuf, 0, u);
    const tw = timestampWrites?.('vgm-meshlet-cull');
    const pass = encoder.beginComputePass(tw ? { label: 'vgm-meshlet-cull', timestampWrites: tw } : { label: 'vgm-meshlet-cull' });
    pass.setPipeline(this.multiPipe);
    pass.setBindGroup(0, this.multiBG);
    pass.dispatchWorkgroups(Math.ceil(this.clusterCount / 64));
    pass.end();
    return true;
  }

  dispose() {
    this.disposed = true;
    this.enabled = false;
    this._lastBatchClusters = null;
    this._lastSlices = null;
    this._hasInstanceData = false;
    this._lastInstCount = 0;
    this.uniformBuf?.destroy();
    this.clusterBuf?.destroy();
    this.instanceBuf?.destroy();
    this.indirectBuf?.destroy();
    this.visibleBuf?.destroy();
    this.counterBuf?.destroy();
    this.uniformBuf = this.clusterBuf = this.instanceBuf = this.indirectBuf = this.visibleBuf = this.counterBuf = null;
  }
}
