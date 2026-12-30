// GPU-resident multi-archetype instancing. Record pass 1, draw it, rebuild the
// borrowed Hi-Z pyramid, then record and draw pass 2 before submitting the frame.
import { extractFrustumPlanes } from './webgpu_cull.mjs';
import { Matrix4 } from './scene.impl.mjs';

export const GPU_INSTANCE_FLOATS = 20; // column-major mat4 + linear RGBA
export const GPU_SPHERE_FLOATS = 4;    // world center + signed radius
export const GPU_META_U32S = 4;        // archetype, flags, LOD mask, reserved
const INDIRECT_BYTES = 20;
const UNIFORM_FLOATS = 52;
const DEFAULT_MAX_STORAGE_BYTES = 128 * 1024 * 1024;
const WHITE = [1, 1, 1, 1];

const CULL_COMMON = `
struct Uniforms {
  planes: array<vec4f, 6>,
  cameraCount: vec4f,
  lod: vec4f, // projected scale Y, minimum pixel radius, use Hi-Z, reverse Z
  vp: mat4x4f, // projection of the camera that produced the bound pyramid
  hiz: vec4f, // depth bias, padding (mip 0 pixels), NDC-to-depth scale and offset
}
struct Draw {
  indexCount: u32,
  instanceCount: atomic<u32>,
  firstIndex: u32,
  baseVertex: i32,
  firstInstance: u32,
}
@group(0) @binding(0) var<uniform> U: Uniforms;
@group(0) @binding(1) var<storage, read> spheres: array<vec4f>;
@group(0) @binding(2) var<storage, read> metadata: array<vec4u>;
@group(0) @binding(3) var<storage, read> ranges: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> occludedFlags: array<u32>;
@group(0) @binding(5) var<storage, read_write> visibleIndices: array<u32>;
@group(0) @binding(6) var<storage, read_write> indirect: array<Draw>;
@group(0) @binding(7) var hizTex: texture_2d<f32>;

fn occluded(s: vec4f) -> bool {
  if (U.lod.z == 0.0) { return false; }
  // Project a conservative world-space box. Never reject a near-plane crossing.
  var lo = vec3f(1.0);
  var hi = vec2f(-1.0);
  for (var i = 0u; i < 8u; i++) {
    let corner = vec3f(vec3u(i, i >> 1u, i >> 2u) & vec3u(1u)) * 2.0 - 1.0;
    let p = U.vp * vec4f(s.xyz + corner * s.w, 1.0);
    if (p.w <= 0.0) { return false; }
    let z = p.z / p.w * U.hiz.z + U.hiz.w;
    if (z <= 0.0) { return false; }
    let xy = vec2f(p.x, -p.y) / p.w;
    lo = min(lo, vec3f(xy, z));
    hi = max(hi, xy);
  }
  if (any(lo.xy >= vec2f(1.0)) || any(hi <= vec2f(-1.0))) { return false; }

  // At the chosen mip the rectangle spans at most two texels on either axis.
  let size = vec2f(textureDimensions(hizTex));
  let pad = vec2f(U.hiz.y) / size;
  let uv0 = saturate(lo.xy * 0.5 + 0.5 - pad);
  let uv1 = saturate(hi * 0.5 + 0.5 + pad);
  let span = (uv1 - uv0) * size;
  let mip = min(u32(ceil(log2(max(1.0, max(span.x, span.y))))), textureNumLevels(hizTex) - 1u);
  let dims = vec2i(textureDimensions(hizTex, mip));
  let a = min(vec2i(uv0 * vec2f(dims)), dims - 1);
  let b = min(vec2i(uv1 * vec2f(dims)), dims - 1);
  if (any(b - a > vec2i(1))) { return false; } // incomplete mip chain
  let z00 = textureLoad(hizTex, a, mip).r;
  let z01 = textureLoad(hizTex, vec2i(a.x, b.y), mip).r;
  let z10 = textureLoad(hizTex, vec2i(b.x, a.y), mip).r;
  let z11 = textureLoad(hizTex, b, mip).r;
  if (U.lod.w != 0.0) {
    return 1.0 - lo.z < min(min(z00, z01), min(z10, z11)) - U.hiz.x;
  }
  return lo.z > max(max(z00, z01), max(z10, z11)) + U.hiz.x;
}

fn reserve(kind: u32, n: u32) -> u32 {
  let limit = ranges[kind].y;
  let slot = atomicAdd(&indirect[kind].instanceCount, n);
  // Also bound the *draw count* when a range is oversubscribed. No reservation
  // can then overlap the next archetype, even for a partial final subgroup.
  if (slot + n > limit) { atomicMin(&indirect[kind].instanceCount, limit); }
  return slot;
}
fn emit(kind: u32, slot: u32, id: u32) {
  let span = ranges[kind];
  if (slot < span.y) { visibleIndices[span.x + slot] = id; }
}
`;

const PASS1 = `
fn candidate(s: vec4f) -> bool {
  if (s.w <= 0.0) { return false; }
  for (var i = 0u; i < 6u; i++) {
    let p = U.planes[i];
    if (dot(p.xyz, s.xyz) + p.w < -s.w) { return false; }
  }
  if (U.lod.y > 0.0) {
    let d = max(1.0, distance(s.xyz, U.cameraCount.xyz));
    if (s.w * U.lod.x / d < U.lod.y) { return false; }
  }
  return true;
}
fn testInstance(id: u32) -> bool {
  let s = spheres[id];
  let keep = candidate(s);
  let retry = keep && occluded(s);
  occludedFlags[id] = select(0u, 1u, retry);
  return keep && !retry;
}`;

const PASS2 = `
fn testInstance(id: u32) -> bool {
  return occludedFlags[id] == 1u && !occluded(spheres[id]);
}`;

const SUBGROUP_APPEND = `
  // Coalesce a common archetype into one reservation. Mixed subgroups stay
  // correct without a divergent loop or assuming a particular subgroup width.
  let first = subgroupMin(select(0xffffffffu, kind, visible));
  let member = visible && kind == first;
  let inc = select(0u, 1u, member);
  let total = subgroupAdd(inc);
  let rank = subgroupExclusiveAdd(inc);
  var start = 0u;
  if (subgroupElect() && total > 0u) { start = reserve(first, total); }
  let base = subgroupBroadcastFirst(start);
  if (member) {
    emit(kind, base + rank, id);
  } else if (visible) {
    emit(kind, reserve(kind, 1u), id);
  }`;

function cullShader(test, subgroups) {
  return `${subgroups ? 'enable subgroups;' : ''}${CULL_COMMON}${test}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let id = gid.x;
  let visible = id < u32(U.cameraCount.w) && testInstance(id);
  var kind = 0u;
  if (visible) { kind = metadata[id].x; }
  ${subgroups ? SUBGROUP_APPEND : 'if (visible) { emit(kind, reserve(kind, 1u), id); }'}
}`;
}

export const GPU_DRIVEN_PASS1_WGSL = cullShader(PASS1, false);
export const GPU_DRIVEN_PASS2_WGSL = cullShader(PASS2, false);
export const GPU_DRIVEN_PASS1_SUBGROUPS_WGSL = cullShader(PASS1, true);
export const GPU_DRIVEN_PASS2_SUBGROUPS_WGSL = cullShader(PASS2, true);

function integer(name, value, min, max) {
  if (!Number.isInteger(value) || value < min || value > max) throw new RangeError(`${name} must be in [${min}, ${max}]`);
  return value;
}

function mark(stream, index) {
  stream.dirtyMin = Math.min(stream.dirtyMin, index);
  stream.dirtyMax = Math.max(stream.dirtyMax, index + 1);
}

function releaseGroup(pass) {
  // GPUBindGroup is GC-managed; some WebGPU wrappers additionally expose destroy().
  pass.group?.destroy?.();
  pass.group = pass.view = null;
}

export class GpuDrivenScene {
  constructor(device, { capacity = 65536, maxArchetypes = 64, useHiZ = true, reversedDepth = false } = {}) {
    this.device = device;
    const maxBytes = device.limits?.maxStorageBufferBindingSize ?? DEFAULT_MAX_STORAGE_BYTES;
    this.capacity = integer('capacity', capacity, 1, Math.floor(maxBytes / (GPU_INSTANCE_FLOATS * 4)));
    this.maxArchetypes = integer('maxArchetypes', maxArchetypes, 1, Math.floor(maxBytes / INDIRECT_BYTES));
    this.useHiZ = Boolean(useHiZ);
    this.reversedDepth = Boolean(reversedDepth);
    this.count = this.lastUploadedBytes = 0;
    this.disposed = this.usesSubgroups = false;
    this._archetypes = new Map();
    this._rangeEnd = 0;
    this._buffers = new Set();
    this._passes = [];
    this._vp = new Float64Array(16);
    this._uniform = new Float32Array(UNIFORM_FLOATS);
    this._retryCount = 0;
    const B = GPUBufferUsage;
    const stream = (name, Type, stride, extra = 0) => ({
      data: new Type(capacity * stride), stride, dirtyMin: capacity, dirtyMax: 0,
      buffer: this._buffer(`gpu-driven-${name}`, capacity * stride * 4, B.STORAGE | B.COPY_DST | extra)
    });
    try {
      this._instances = stream('instances', Float32Array, GPU_INSTANCE_FLOATS, B.VERTEX);
      this._spheres = stream('spheres', Float32Array, GPU_SPHERE_FLOATS);
      this._meta = stream('meta', Uint32Array, GPU_META_U32S);
      this._streams = [this._instances, this._spheres, this._meta];
      this._ranges = this._buffer('gpu-driven-ranges', maxArchetypes * 8, B.STORAGE | B.COPY_DST);
      this._flags = this._buffer('gpu-driven-occluded', capacity * 4, B.STORAGE);
      this._template = this._buffer('gpu-driven-template', maxArchetypes * INDIRECT_BYTES, B.COPY_SRC | B.COPY_DST);
      for (const label of ['gpu-driven-pass1', 'gpu-driven-pass2']) {
        this._passes.push({
          label,
          indirect: this._buffer(`${label}-indirect`, maxArchetypes * INDIRECT_BYTES, B.STORAGE | B.INDIRECT | B.COPY_DST | B.COPY_SRC),
          uniform: this._buffer(`${label}-uniform`, this._uniform.byteLength, B.UNIFORM | B.COPY_DST),
          lastUniform: new Float32Array(UNIFORM_FLOATS),
          indices: null, group: null, view: null
        });
      }
      this._initPipelines();
    } catch (error) {
      this.dispose();
      throw error;
    }
  }

  _buffer(label, size, usage) {
    const buffer = this.device.createBuffer({ label, size, usage });
    this._buffers.add(buffer);
    return buffer;
  }

  _initPipelines() {
    const d = this.device, visibility = GPUShaderStage.COMPUTE;
    const entries = ['uniform', 'read-only-storage', 'read-only-storage', 'read-only-storage', 'storage', 'storage', 'storage']
      .map((type, binding) => ({ binding, visibility, buffer: { type } }));
    entries.push({ binding: 7, visibility, texture: { sampleType: 'unfilterable-float' } });
    this._layout = d.createBindGroupLayout({ label: 'gpu-driven-layout', entries });
    const layout = d.createPipelineLayout({ bindGroupLayouts: [this._layout] });
    const compile = (pass, code) => d.createComputePipeline({
      layout, label: pass.label,
      compute: { module: d.createShaderModule({ label: `${pass.label}-wgsl`, code }), entryPoint: 'main' }
    });
    const [first, second] = this._passes;
    const usePortable = () => {
      this.usesSubgroups = false;
      first.pipe = compile(first, GPU_DRIVEN_PASS1_WGSL);
      second.pipe = compile(second, GPU_DRIVEN_PASS2_WGSL);
    };
    if (d.features?.has?.('subgroups')) {
      const scoped = d.pushErrorScope && d.popErrorScope;
      if (scoped) d.pushErrorScope('validation');
      try {
        first.pipe = compile(first, GPU_DRIVEN_PASS1_SUBGROUPS_WGSL);
        second.pipe = compile(second, GPU_DRIVEN_PASS2_SUBGROUPS_WGSL);
        this.usesSubgroups = true;
      } catch { /* Retry both passes with the portable variant. */ }
      if (scoped) d.popErrorScope().then(error => {
        if (error && this.usesSubgroups && !this.disposed) usePortable();
      }).catch(() => this.dispose());
    }
    if (!this.usesSubgroups) usePortable();
  }

  // Register before acquiring draw handles. Omitting maxInstances reserves room
  // for the entire scene; provide tighter per-type budgets to share that space.
  registerArchetype(archetypeId, { indexCount, firstIndex = 0, baseVertex = 0, maxInstances = this.capacity }) {
    if (this.disposed) throw new Error('GpuDrivenScene is disposed');
    integer('archetypeId', archetypeId, 0, this.maxArchetypes - 1);
    if (this._archetypes.has(archetypeId)) throw new Error(`Archetype ${archetypeId} already registered`);
    integer('indexCount', indexCount, 0, 0xffffffff);
    integer('firstIndex', firstIndex, 0, 0xffffffff);
    integer('baseVertex', baseVertex, -0x80000000, 0x7fffffff);
    integer('maxInstances', maxInstances, 1, this.capacity);
    const baseOffset = this._rangeEnd;
    if ((baseOffset + maxInstances) * 4 > (this.device.limits?.maxStorageBufferBindingSize ?? DEFAULT_MAX_STORAGE_BYTES)) {
      throw new RangeError('Visible index ranges exceed maxStorageBufferBindingSize');
    }
    const indirectOffset = archetypeId * INDIRECT_BYTES;
    const range = Object.freeze({ baseOffset, maxInstances, indirectOffset });
    const q = this.device.queue;
    q.writeBuffer(this._ranges, archetypeId * 8, new Uint32Array([baseOffset, maxInstances]));
    q.writeBuffer(this._template, indirectOffset, new Uint32Array([indexCount, 0, firstIndex, baseVertex, 0]));
    this._rangeEnd += maxInstances;
    this._archetypes.set(archetypeId, range);
    return range;
  }

  _range(id) {
    const range = this._archetypes.get(id);
    if (!range) throw new RangeError(`Unregistered archetype ${id}`);
    return range;
  }

  setInstance(index, matrix16, sphere4, rgba4 = WHITE, archetypeId = 0) {
    this._range(archetypeId);
    if (sphere4?.length !== 4 || rgba4?.length !== 4) throw new RangeError('Expected sphere4 and rgba4');
    this.setTransform(index, matrix16, sphere4);
    this._instances.data.set(rgba4, index * GPU_INSTANCE_FLOATS + 16);
    const offset = index * GPU_META_U32S;
    this._meta.data[offset] = archetypeId;
    this._meta.data[offset + 2] = 0xffffffff;
    mark(this._meta, index);
    this.count = Math.max(this.count, index + 1);
  }

  setTransform(index, matrix16, sphere4) {
    integer('index', index, 0, this.capacity - 1);
    const matrix = matrix16?.elements ?? matrix16;
    if (matrix?.length !== 16 || (sphere4 != null && sphere4.length !== 4)) throw new RangeError('Expected matrix16 and optional sphere4');
    this._instances.data.set(matrix, index * GPU_INSTANCE_FLOATS);
    mark(this._instances, index);
    if (sphere4 != null) {
      this._spheres.data.set(sphere4, index * GPU_SPHERE_FLOATS);
      mark(this._spheres, index);
    }
  }

  setColor(index, r, g, b, a = 1) {
    integer('index', index, 0, this.capacity - 1);
    const data = this._instances.data, offset = index * GPU_INSTANCE_FLOATS + 16;
    data[offset] = r; data[offset + 1] = g; data[offset + 2] = b; data[offset + 3] = a;
    mark(this._instances, index);
  }

  setVisible(index, visible) {
    integer('index', index, 0, this.capacity - 1);
    const data = this._spheres.data, offset = index * GPU_SPHERE_FLOATS + 3;
    const radius = (visible ? 1 : -1) * Math.abs(data[offset]);
    if (radius === data[offset]) return;
    data[offset] = radius;
    mark(this._spheres, index);
  }

  flushDirty() {
    let bytes = 0;
    for (const stream of this._streams) {
      if (stream.dirtyMax <= stream.dirtyMin) continue;
      const start = stream.dirtyMin * stream.stride;
      const span = stream.data.subarray(start, stream.dirtyMax * stream.stride);
      this.device.queue.writeBuffer(stream.buffer, start * 4, span);
      bytes += span.byteLength;
      stream.dirtyMin = this.capacity;
      stream.dirtyMax = 0;
    }
    this.lastUploadedBytes = bytes;
    return bytes;
  }

  _indices(pass) {
    // Allocate once after registration, not maxArchetypes * capacity up front.
    if (!pass.indices || pass.indices.size < this._rangeEnd * 4) {
      const B = GPUBufferUsage;
      const next = this._buffer(`${pass.label}-indices`, Math.max(this.capacity, this._rangeEnd) * 4, B.STORAGE | B.VERTEX | B.COPY_SRC);
      if (pass.indices) {
        releaseGroup(pass);
        this._buffers.delete(pass.indices);
        pass.indices.destroy();
      }
      pass.indices = next;
    }
    return pass.indices;
  }

  _bind(pass, view) {
    const indices = this._indices(pass);
    if (!view) {
      if (!this._dummy) {
        this._dummy = this.device.createTexture({
          label: 'gpu-driven-no-hiz', size: [1, 1], format: 'r32float', usage: GPUTextureUsage.TEXTURE_BINDING
        });
        this._dummyView = this._dummy.createView();
      }
      view = this._dummyView;
    }
    if (pass.group && pass.view === view) return pass.group;
    releaseGroup(pass);
    const buffers = [pass.uniform, this._spheres.buffer, this._meta.buffer, this._ranges, this._flags, indices, pass.indirect];
    const entries = buffers.map((buffer, binding) => ({ binding, resource: { buffer } }));
    entries.push({ binding: 7, resource: view });
    pass.group = this.device.createBindGroup({ label: pass.label, layout: this._layout, entries });
    pass.view = view;
    return pass.group;
  }

  _dispatch(encoder, camera, pass, count, view, opts) {
    const u = this._uniform;
    extractFrustumPlanes(camera, u, this._vp);
    const position = camera.matrixWorld?.elements;
    u[24] = position?.[12] ?? camera.position.x;
    u[25] = position?.[13] ?? camera.position.y;
    u[26] = position?.[14] ?? camera.position.z;
    u[27] = count;
    u[28] = opts.projScaleY ?? 0;
    u[29] = opts.minPixelRadius ?? 0;
    u[30] = view ? 1 : 0;
    // The renderer feeds forward-converted depth to HiZOcclusionSystem even for
    // reverse-Z targets. Raw reverse-Z views must instead contain a min pyramid.
    u[31] = this.reversedDepth && !opts.hiz ? 1 : 0;
    const prev = pass === this._passes[0] && view ? opts.prevVp ?? opts.hiz?.prevVp : null;
    u.set(prev?.elements ?? prev ?? this._vp, 32);
    u[48] = opts.depthBias ?? 0.00005;
    u[49] = opts.padPx ?? 1;
    const z01 = camera.depthClip === 'zero-to-one' || camera.depthClip === 2001;
    u[50] = z01 ? 1 : 0.5;
    u[51] = z01 ? 0 : 0.5;
    // Separate uniform buffers are essential: queue writes precede both encoded
    // passes, and pass 1 must keep the previous camera even after hiz.build().
    if (u.some((value, i) => value !== pass.lastUniform[i])) {
      this.device.queue.writeBuffer(pass.uniform, 0, u);
      pass.lastUniform.set(u);
    }
    const group = this._bind(pass, view);
    const compute = encoder.beginComputePass({ label: pass.label });
    try {
      compute.setPipeline(pass.pipe);
      compute.setBindGroup(0, group);
      compute.dispatchWorkgroups(Math.ceil(count / 64));
    } finally {
      compute.end();
    }
    return true;
  }

  dispatchPass1(encoder, camera, opts = {}) {
    if (this.disposed) return false;
    this.flushDirty();
    this._retryCount = 0;
    // Queue writes cannot reset counts between commands in an encoder. Always
    // reset BOTH streams here, including when the second dispatch will be skipped.
    for (const pass of this._passes) {
      encoder.copyBufferToBuffer(this._template, 0, pass.indirect, 0, this.maxArchetypes * INDIRECT_BYTES);
    }
    if (!this.count) return false;
    const hasPrevHiZ = opts.hasPrevHiZ ?? opts.hiz?.valid ?? true;
    const view = this.useHiZ && hasPrevHiZ ? opts.hizView ?? opts.hiz?.fullView : null;
    const result = this._dispatch(encoder, camera, this._passes[0], this.count, view, opts);
    if (view) this._retryCount = this.count;
    return result;
  }

  dispatchPass2(encoder, camera, opts = {}) {
    if (this.disposed || !this._retryCount) return false;
    // If rebuilding failed, conservatively emit all flagged instances rather than
    // sampling stale depth or losing newly disoccluded geometry.
    const view = opts.hizView ?? (opts.hiz?.valid === false ? null : opts.hiz?.fullView);
    const result = this._dispatch(encoder, camera, this._passes[1], this._retryCount, view, opts);
    this._retryCount = 0;
    return result;
  }

  getInstanceBuffer() { return this._instances.buffer; }
  get twoPassEnabled() { return this.useHiZ; }

  // Stable renderer draw records, not CPU copies of the instances. The two
  // passes borrow different visible/indirect streams but share the same fleet.
  _attach(renderer, archetypes, options = {}) {
    if (this.disposed || this.device !== renderer.device || (options.hiz?.device && options.hiz.device !== this.device)) {
      throw new Error('GPU scene and Hi-Z must use the live renderer device');
    }
    const entries = archetypes instanceof Map ? [...archetypes] : Array.isArray(archetypes)
      ? archetypes.map(({archetypeId,mesh}) => [archetypeId,mesh]) : Object.entries(archetypes);
    const sources = new Set(), first = [], second = [];
    for (const [key,value] of entries) {
      const id = Number(key), mesh = value.mesh ?? value;
      this._range(id);
      if (!mesh.geometry || !mesh.material || Array.isArray(mesh.material) || mesh.material.isShaderMaterial ||
          mesh.material.transparent || mesh.material.transmission > 0) throw new TypeError('GPU archetypes require a single opaque built-in material');
      sources.add(mesh);
      const base = { id, geometry:mesh.geometry, material:mesh.material, matrixWorld:mesh.matrixWorld ?? new Matrix4(),
        receiveShadow:mesh.receiveShadow ?? true };
      first.push({...base}); second.push({...base});
    }
    const commands = (list, getDraw) => {
      for (const draw of list) {
        const {indicesBuffer,indirectBuffer,indirectOffset,baseOffset} = getDraw.call(this,draw.id);
        draw.gpuDraw = {instances:this.getInstanceBuffer(),indices:indicesBuffer,indirect:indirectBuffer,
          indirectOffset,baseOffset,count:1};
      }
    };
    let hiz;
    return {
      sources,
      prepare: (enc,camera,f,defaultHiZ) => {
        hiz = this.twoPassEnabled ? options.hiz ?? defaultHiZ : null;
        // dispatchPass1 calls flushDirty exactly once, before resetting counters.
        if (!this.dispatchPass1(enc,camera,{...options,hiz})) return;
        commands(first,this.getPass1Draw);
        f.all.push(...first); f.opaque.push(...first);
        f.info.drawCalls += first.length;
        if (!hiz) return;
        commands(second,this.getPass2Draw);
        f.all.push(...second);
        return hiz;
      },
      retry: (enc,camera) => this.dispatchPass2(enc,camera,{...options,hiz}) ? second : null,
      release(draws) { for (const draw of [...first,...second]) draws.get(draw)?.dispose(); }
    };
  }
  _draw(pass, id) {
    const range = this._range(id);
    // firstInstance stays zero for devices without indirect-first-instance.
    // Bind the index stream as an instance vertex buffer at 4 * baseOffset, or
    // add baseOffset to instance_index when pulling from the whole storage buffer.
    return { ...range, indicesBuffer: this._indices(pass), indirectBuffer: pass.indirect };
  }
  getPass1Draw(id) { return this._draw(this._passes[0], id); }
  getPass2Draw(id) { return this._draw(this._passes[1], id); }
  getStats() {
    return {
      capacity: this.capacity, count: this.count, archetypes: this._archetypes.size,
      usesSubgroups: this.usesSubgroups, lastUploadedBytes: this.lastUploadedBytes, twoPassEnabled: this.useHiZ
    };
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    for (const pass of this._passes) releaseGroup(pass);
    for (const buffer of this._buffers) buffer.destroy();
    this._buffers.clear();
    this._dummy?.destroy();
    this._dummy = this._dummyView = this._layout = null;
    this._passes.length = 0;
    this._archetypes.clear();
    this._streams = [];
    this._instances = this._spheres = this._meta = null;
    this._ranges = this._flags = this._template = null;
  }
}
