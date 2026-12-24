// WebGPU Compute Skeletal Pose Blending (cross-fade + hierarchy + bindInverse on GPU)
// and GPU Compute Particle Pool (birth-only upload + compute integration + indirect compaction).
import { Matrix4 } from './threejs_shim.mjs';

const _drawVp = new Matrix4();

// ============================================================================
// 1. GPU Compute Skeletal Blending & Palette Generation
// ============================================================================
export const GPU_SKIN_MAX_BONES = 64;

export const GPU_SKIN_BLEND_WGSL = `
struct SkinUniforms {
  counts: vec4u, // instanceCount, boneCount, 0, 0
}
struct BoneTRS {
  quat: vec4f,     // (x, y, z, w) unit quaternion
  posScale: vec4f, // (tx, ty, tz, uniformScale)
}
struct SkinMeta {
  parentWeight: vec4f, // x=parentIdx (<0 root), y=blendWeight (unused per bone), z, w
}
@group(0) @binding(0) var<uniform> U: SkinUniforms;
@group(0) @binding(1) var<storage, read> poseA: array<BoneTRS>;
@group(0) @binding(2) var<storage, read> poseB: array<BoneTRS>;
@group(0) @binding(3) var<storage, read> parents: array<i32>;
@group(0) @binding(4) var<storage, read> bindInv: array<mat4x4f>;
@group(0) @binding(5) var<storage, read> weights: array<f32>;
@group(0) @binding(6) var<storage, read_write> worldOut: array<mat4x4f>;
@group(0) @binding(7) var<storage, read_write> paletteOut: array<mat4x4f>;

fn trsToMat(q: vec4f, ps: vec4f) -> mat4x4f {
  let x = q.x; let y = q.y; let z = q.z; let w = q.w;
  let x2 = x + x; let y2 = y + y; let z2 = z + z;
  let xx = x * x2; let xy = x * y2; let xz = x * z2;
  let yy = y * y2; let yz = y * z2; let zz = z * z2;
  let wx = w * x2; let wy = w * y2; let wz = w * z2;
  let s = ps.w;
  return mat4x4f(
    vec4f((1.0 - (yy + zz)) * s, (xy + wz) * s, (xz - wy) * s, 0.0),
    vec4f((xy - wz) * s, (1.0 - (xx + zz)) * s, (yz + wx) * s, 0.0),
    vec4f((xz + wy) * s, (yz - wx) * s, (1.0 - (xx + yy)) * s, 0.0),
    vec4f(ps.x, ps.y, ps.z, 1.0)
  );
}

fn nlerpQuat(a: vec4f, b: vec4f, t: f32) -> vec4f {
  let bAdj = select(b, -b, dot(a, b) < 0.0);
  let q = mix(a, bAdj, t);
  let len = max(length(q), 1e-6);
  return q / len;
}

// One thread per instance evaluates its topologically sorted bone chain (0..boneCount-1)
// in registers/L1 cache, avoiding inter-workgroup barriers and CPU matrix multiplies.
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let inst = gid.x;
  let nInst = U.counts.x;
  let nBones = min(U.counts.y, ${GPU_SKIN_MAX_BONES}u);
  if (inst >= nInst || nBones == 0u) { return; }

  let w = clamp(weights[inst], 0.0, 1.0);
  let base = inst * nBones;
  for (var b = 0u; b < nBones; b++) {
    let idx = base + b;
    let a = poseA[idx];
    let pB = poseB[idx];
    let q = nlerpQuat(a.quat, pB.quat, w);
    let ps = mix(a.posScale, pB.posScale, w);
    let localM = trsToMat(q, ps);
    let par = parents[b];
    var worldM = localM;
    if (par >= 0 && u32(par) < b) {
      worldM = worldOut[base + u32(par)] * localM;
    }
    worldOut[idx] = worldM;
    paletteOut[idx] = worldM * bindInv[b];
  }
}
`;

export class GpuSkinBlender {
  constructor(device, { maxInstances = 256, maxBones = 32 } = {}) {
    this.device = device;
    this.maxInstances = Math.max(1, maxInstances | 0);
    this.maxBones = Math.max(1, Math.min(GPU_SKIN_MAX_BONES, maxBones | 0));
    this.enabled = false;
    this.disposed = false;
    this.u32 = new Uint32Array(4);
    this.init();
  }

  init() {
    const d = this.device;
    if (!d?.createComputePipeline) return;
    try {
      const B = GPUBufferUsage, C = GPUShaderStage.COMPUTE;
      const totalBones = this.maxInstances * this.maxBones;
      this.uniformBuf = d.createBuffer({ label: 'gpu-skin-u', size: 16, usage: B.UNIFORM | B.COPY_DST });
      this.poseABuf = d.createBuffer({ label: 'gpu-skin-pose-a', size: totalBones * 32, usage: B.STORAGE | B.COPY_DST });
      this.poseBBuf = d.createBuffer({ label: 'gpu-skin-pose-b', size: totalBones * 32, usage: B.STORAGE | B.COPY_DST });
      this.parentBuf = d.createBuffer({ label: 'gpu-skin-parents', size: this.maxBones * 4, usage: B.STORAGE | B.COPY_DST });
      this.bindInvBuf = d.createBuffer({ label: 'gpu-skin-bindinv', size: this.maxBones * 64, usage: B.STORAGE | B.COPY_DST });
      this.weightBuf = d.createBuffer({ label: 'gpu-skin-weights', size: this.maxInstances * 4, usage: B.STORAGE | B.COPY_DST });
      this.worldBuf = d.createBuffer({ label: 'gpu-skin-world', size: totalBones * 64, usage: B.STORAGE | B.COPY_SRC });
      this.paletteBuf = d.createBuffer({ label: 'gpu-skin-palette', size: totalBones * 64, usage: B.STORAGE | B.COPY_SRC });

      this.bgl = d.createBindGroupLayout({
        label: 'gpu-skin-bgl',
        entries: [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 3, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 4, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 5, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 6, visibility: C, buffer: { type: 'storage' } },
          { binding: 7, visibility: C, buffer: { type: 'storage' } }
        ]
      });
      this.pipe = d.createComputePipeline({
        label: 'gpu-skin-blend-pipe',
        layout: d.createPipelineLayout({ label: 'gpu-skin-pl', bindGroupLayouts: [this.bgl] }),
        compute: { module: d.createShaderModule({ label: 'gpu-skin-wgsl', code: GPU_SKIN_BLEND_WGSL }), entryPoint: 'main' }
      });
      this.bg = d.createBindGroup({
        layout: this.bgl,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf } },
          { binding: 1, resource: { buffer: this.poseABuf } },
          { binding: 2, resource: { buffer: this.poseBBuf } },
          { binding: 3, resource: { buffer: this.parentBuf } },
          { binding: 4, resource: { buffer: this.bindInvBuf } },
          { binding: 5, resource: { buffer: this.weightBuf } },
          { binding: 6, resource: { buffer: this.worldBuf } },
          { binding: 7, resource: { buffer: this.paletteBuf } }
        ]
      });
      this.enabled = true;
    } catch {
      this.dispose();
    }
  }

  uploadSkeleton(parentsI32, bindInversesF32) {
    if (!this.enabled || this.disposed) return false;
    const boneCount = Math.min(parentsI32.length, this.maxBones);
    this.device.queue.writeBuffer(this.parentBuf, 0, parentsI32, 0, boneCount);
    this.device.queue.writeBuffer(this.bindInvBuf, 0, bindInversesF32, 0, boneCount * 16);
    return true;
  }

  dispatch(encoder, { instanceCount, boneCount, poseAF32, poseBF32, weightsF32, poseA, poseB, weights, timestampWrites = null }) {
    const aBuf = poseAF32 ?? poseA;
    const bBuf = poseBF32 ?? poseB;
    const wBuf = weightsF32 ?? weights;
    if (!this.enabled || this.disposed || !(instanceCount > 0) || !(boneCount > 0) || !aBuf || !bBuf || !wBuf) return false;
    const nInst = Math.min(instanceCount, this.maxInstances);
    const nBones = Math.min(boneCount, this.maxBones);
    const floats = nInst * nBones * 8;
    const q = this.device.queue;
    q.writeBuffer(this.poseABuf, 0, aBuf, 0, floats);
    q.writeBuffer(this.poseBBuf, 0, bBuf, 0, floats);
    q.writeBuffer(this.weightBuf, 0, wBuf, 0, nInst);
    this.u32[0] = nInst; this.u32[1] = nBones; this.u32[2] = 0; this.u32[3] = 0;
    q.writeBuffer(this.uniformBuf, 0, this.u32);

    const tw = timestampWrites?.('gpu-skin-blend');
    const pass = encoder.beginComputePass(tw ? { label: 'gpu-skin-blend', timestampWrites: tw } : { label: 'gpu-skin-blend' });
    pass.setPipeline(this.pipe);
    pass.setBindGroup(0, this.bg);
    pass.dispatchWorkgroups(Math.ceil(nInst / 64));
    pass.end();
    return true;
  }

  dispose() {
    this.disposed = true;
    this.enabled = false;
    for (const k of ['uniformBuf', 'poseABuf', 'poseBBuf', 'parentBuf', 'bindInvBuf', 'weightBuf', 'worldBuf', 'paletteBuf']) {
      this[k]?.destroy();
      this[k] = null;
    }
    this.bgl = this.pipe = this.bg = null;
  }
}

// ============================================================================
// 2. GPU Compute Particle Pool (Birth-Only Upload + Indirect Compaction + Draw)
// ============================================================================
export const GPU_PARTICLE_STRIDE_FLOATS = 16; // 64 bytes/particle

export const GPU_PARTICLE_SIM_WGSL = `
struct SimU {
  params: vec4f, // dt, time, capacity, turbulence
}
struct Particle {
  posAge: vec4f,   // xyz, age
  velLife: vec4f,  // vx, vy, vz, life (<=0 dead)
  color: vec4f,    // linear rgb, alpha
  style: vec4f,    // sizeStart, sizeEnd, drag, gravityZ
}
struct DrawIndirect {
  vertexCount: u32,
  instanceCount: atomic<u32>,
  firstVertex: u32,
  firstInstance: u32,
}
@group(0) @binding(0) var<uniform> U: SimU;
@group(0) @binding(1) var<storage, read_write> pool: array<Particle>;
@group(0) @binding(2) var<storage, read_write> aliveIds: array<u32>;
@group(0) @binding(3) var<storage, read_write> indirect: DrawIndirect;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let id = gid.x;
  let cap = u32(U.params.z);
  if (id >= cap) { return; }
  var p = pool[id];
  let life = p.velLife.w;
  if (life <= 0.0) { return; }
  let dt = U.params.x;
  let age = p.posAge.w + dt;
  if (age >= life) {
    pool[id].velLife.w = 0.0;
    return;
  }
  var v = p.velLife.xyz;
  v.z += p.style.w * dt;
  let turb = U.params.w;
  if (turb > 0.0) {
    let t = U.params.y;
    v += sin(p.posAge.yzx * 0.08 + vec3f(t * 2.1)) * (turb * dt);
  }
  v /= (1.0 + max(0.0, p.style.z) * dt);
  p.posAge = vec4f(p.posAge.xyz + v * dt, age);
  p.velLife = vec4f(v, life);
  pool[id] = p;

  let slot = atomicAdd(&indirect.instanceCount, 1u);
  if (slot < cap) {
    aliveIds[slot] = id;
  }
}
`;

export const GPU_PARTICLE_DRAW_WGSL = `
struct DrawU {
  vp: mat4x4f,
  camRight: vec4f, // xyz, 0
  camUp: vec4f,    // xyz, 0
}
struct Particle {
  posAge: vec4f,
  velLife: vec4f,
  color: vec4f,
  style: vec4f,
}
@group(0) @binding(0) var<uniform> U: DrawU;
@group(0) @binding(1) var<storage, read> pool: array<Particle>;
@group(0) @binding(2) var<storage, read> aliveIds: array<u32>;

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
  @location(1) col: vec4f,
}

@vertex fn vs(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VOut {
  let pid = aliveIds[iid];
  let p = pool[pid];
  let u = clamp(p.posAge.w / max(p.velLife.w, 1e-4), 0.0, 1.0);
  let size = mix(p.style.x, p.style.y, u);
  let corners = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
    vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0)
  );
  let c = corners[vid % 6u];
  let world = p.posAge.xyz + (U.camRight.xyz * c.x + U.camUp.xyz * c.y) * size;
  let clip = U.vp * vec4f(world, 1.0);
  var o: VOut;
  o.pos = vec4f(clip.x, clip.y, (clip.z + clip.w) * 0.5, clip.w);
  o.uv = c;
  let fade = (1.0 - u) * smoothstep(0.0, 0.08, u);
  o.col = vec4f(p.color.rgb, p.color.a * fade);
  return o;
}

@fragment fn fs(v: VOut) -> @location(0) vec4f {
  let r2 = dot(v.uv, v.uv);
  if (r2 > 1.0) { discard; }
  let glow = exp(-r2 * 3.8);
  let alpha = glow * v.col.a;
  if (alpha < 0.005) { discard; }
  return vec4f(v.col.rgb * glow, alpha);
}
`;

const INDIRECT_RESET = new Uint32Array([6, 0, 0, 0]);

export class GpuComputeParticles {
  constructor(device, { capacity = 4096 } = {}) {
    this.device = device;
    this.capacity = Math.max(64, capacity | 0);
    this.enabled = false;
    this.disposed = false;
    this.cursor = 0;
    this.time = 0;
    this.hasAlive = false;
    this.pendingBirths = [];
    this.simUniformData = new Float32Array(4);
    this.drawUniformData = new Float32Array(24);
    this.birthScratch = new Float32Array(GPU_PARTICLE_STRIDE_FLOATS);
    this.renderPipes = new Map();
    this.init();
  }

  init() {
    const d = this.device;
    if (!d?.createComputePipeline) return;
    try {
      const B = GPUBufferUsage, C = GPUShaderStage.COMPUTE, V = GPUShaderStage.VERTEX;
      this.simUniformBuf = d.createBuffer({ label: 'gpu-ptcl-sim-u', size: 16, usage: B.UNIFORM | B.COPY_DST });
      this.drawUniformBuf = d.createBuffer({ label: 'gpu-ptcl-draw-u', size: 96, usage: B.UNIFORM | B.COPY_DST });
      this.poolBuf = d.createBuffer({
        label: 'gpu-ptcl-pool',
        size: this.capacity * GPU_PARTICLE_STRIDE_FLOATS * 4,
        usage: B.STORAGE | B.COPY_DST | B.COPY_SRC
      });
      this.aliveBuf = d.createBuffer({
        label: 'gpu-ptcl-alive',
        size: this.capacity * 4,
        usage: B.STORAGE | B.COPY_SRC
      });
      this.indirectBuf = d.createBuffer({
        label: 'gpu-ptcl-indirect',
        size: 16,
        usage: B.STORAGE | B.INDIRECT | B.COPY_DST | B.COPY_SRC
      });

      this.simBGL = d.createBindGroupLayout({
        label: 'gpu-ptcl-sim-bgl',
        entries: [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          { binding: 1, visibility: C, buffer: { type: 'storage' } },
          { binding: 2, visibility: C, buffer: { type: 'storage' } },
          { binding: 3, visibility: C, buffer: { type: 'storage' } }
        ]
      });
      this.simPipe = d.createComputePipeline({
        label: 'gpu-ptcl-sim-pipe',
        layout: d.createPipelineLayout({ label: 'gpu-ptcl-sim-pl', bindGroupLayouts: [this.simBGL] }),
        compute: { module: d.createShaderModule({ label: 'gpu-ptcl-sim-wgsl', code: GPU_PARTICLE_SIM_WGSL }), entryPoint: 'main' }
      });
      this.simBG = d.createBindGroup({
        layout: this.simBGL,
        entries: [
          { binding: 0, resource: { buffer: this.simUniformBuf } },
          { binding: 1, resource: { buffer: this.poolBuf } },
          { binding: 2, resource: { buffer: this.aliveBuf } },
          { binding: 3, resource: { buffer: this.indirectBuf } }
        ]
      });

      this.drawBGL = d.createBindGroupLayout({
        label: 'gpu-ptcl-draw-bgl',
        entries: [
          { binding: 0, visibility: V, buffer: { type: 'uniform' } },
          { binding: 1, visibility: V, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: V, buffer: { type: 'read-only-storage' } }
        ]
      });
      this.drawPL = d.createPipelineLayout({ label: 'gpu-ptcl-draw-pl', bindGroupLayouts: [this.drawBGL] });
      this.drawMod = d.createShaderModule({ label: 'gpu-ptcl-draw-wgsl', code: GPU_PARTICLE_DRAW_WGSL });
      this.drawBG = d.createBindGroup({
        layout: this.drawBGL,
        entries: [
          { binding: 0, resource: { buffer: this.drawUniformBuf } },
          { binding: 1, resource: { buffer: this.poolBuf } },
          { binding: 2, resource: { buffer: this.aliveBuf } }
        ]
      });
      this.enabled = true;
    } catch {
      this.dispose();
    }
  }

  emit({
    x, y, z, vx = 0, vy = 0, vz = 0, life = 0.8,
    sizeStart = 2.0, sizeEnd = 0.4,
    r = 1.6, g = 0.85, b = 0.3, a = 1.0,
    drag = 0.6, gravityZ = -18.0
  }) {
    if (!this.enabled || this.disposed || !(life > 0)) return false;
    this.pendingBirths.push([x, y, z, 0, vx, vy, vz, life, r, g, b, a, sizeStart, sizeEnd, drag, gravityZ]);
    this.hasAlive = true;
    return true;
  }

  step(encoder, dt, { turbulence = 4.0, timestampWrites = null } = {}) {
    if (!this.enabled || this.disposed || (!this.hasAlive && !this.pendingBirths.length)) return false;
    const q = this.device.queue;
    if (this.pendingBirths.length) {
      for (let i = 0; i < this.pendingBirths.length; i++) {
        const slot = this.cursor;
        this.cursor = (this.cursor + 1) % this.capacity;
        this.birthScratch.set(this.pendingBirths[i]);
        q.writeBuffer(this.poolBuf, slot * GPU_PARTICLE_STRIDE_FLOATS * 4, this.birthScratch);
      }
      this.pendingBirths.length = 0;
    }
    this.time += Math.max(0, dt);
    this.simUniformData[0] = Math.min(0.1, Math.max(0, dt));
    this.simUniformData[1] = this.time;
    this.simUniformData[2] = this.capacity;
    this.simUniformData[3] = turbulence;
    q.writeBuffer(this.simUniformBuf, 0, this.simUniformData);
    q.writeBuffer(this.indirectBuf, 0, INDIRECT_RESET);

    const tw = timestampWrites?.('gpu-particles-sim');
    const pass = encoder.beginComputePass(tw ? { label: 'gpu-particles-sim', timestampWrites: tw } : { label: 'gpu-particles-sim' });
    pass.setPipeline(this.simPipe);
    pass.setBindGroup(0, this.simBG);
    pass.dispatchWorkgroups(Math.ceil(this.capacity / 64));
    pass.end();
    return true;
  }

  draw(pass, camera, { format = 'rgba16float', colorFormats = null, depthFormat = null, sampleCount = 1 } = {}) {
    if (!this.enabled || this.disposed || !this.hasAlive || !camera) return false;
    const fmts = colorFormats?.length ? colorFormats : [format];
    const key = `${fmts.join(',')}:${depthFormat || 'none'}:${sampleCount}`;
    let pipe = this.renderPipes.get(key);
    if (!pipe) {
      const targets = fmts.map((fmt, i) => i === 0 ? {
        format: fmt,
        blend: {
          color: { srcFactor: 'src-alpha', dstFactor: 'one', operation: 'add' },
          alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' }
        }
      } : { format: fmt, writeMask: 0 });
      pipe = this.device.createRenderPipeline({
        label: 'gpu-ptcl-draw-' + key,
        layout: this.drawPL,
        vertex: { module: this.drawMod, entryPoint: 'vs' },
        fragment: { module: this.drawMod, entryPoint: 'fs', targets },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        ...(depthFormat ? { depthStencil: { format: depthFormat, depthWriteEnabled: false, depthCompare: 'less-equal' } } : {}),
        multisample: { count: sampleCount }
      });
      this.renderPipes.set(key, pipe);
    }
    const vp = _drawVp.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).elements;
    const mw = camera.matrixWorld.elements;
    const u = this.drawUniformData;
    u.set(vp, 0);
    // Camera right & up columns from matrixWorld
    u[16] = mw[0]; u[17] = mw[1]; u[18] = mw[2]; u[19] = 0;
    u[20] = mw[4]; u[21] = mw[5]; u[22] = mw[6]; u[23] = 0;
    this.device.queue.writeBuffer(this.drawUniformBuf, 0, u);
    pass.setPipeline(pipe);
    pass.setBindGroup(0, this.drawBG);
    pass.drawIndirect(this.indirectBuf, 0);
    return true;
  }

  dispose() {
    this.disposed = true;
    this.enabled = false;
    this.hasAlive = false;
    this.pendingBirths.length = 0;
    this.renderPipes.clear();
    for (const k of ['simUniformBuf', 'drawUniformBuf', 'poolBuf', 'aliveBuf', 'indirectBuf']) {
      this[k]?.destroy();
      this[k] = null;
    }
    this.simBGL = this.simPipe = this.simBG = this.drawBGL = this.drawPL = this.drawMod = this.drawBG = null;
  }
}
