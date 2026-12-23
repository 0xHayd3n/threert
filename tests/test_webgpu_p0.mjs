import test from 'node:test';
import assert from 'node:assert/strict';
import * as T from '../src/scene.mjs';
import {
  NearestMipmapNearestFilter,
  NearestMipmapLinearFilter,
  LinearMipmapNearestFilter
} from '../src/three_constants.mjs';
import { RendererSettings, frameFor } from '../src/renderer_common.mjs';
import { webgpuProgrammable } from '../src/webgpu_programmable.mjs';

function makeRichMockWebGPU(featureList = []) {
  const prev = {
    GPUBufferUsage: globalThis.GPUBufferUsage,
    GPUTextureUsage: globalThis.GPUTextureUsage,
    GPUShaderStage: globalThis.GPUShaderStage,
    GPUMapMode: globalThis.GPUMapMode,
    GPUBuffer: globalThis.GPUBuffer,
  };
  const liveBuffers = new Set();
  const liveQuerySets = new Set();
  class MockGPUBuffer {
    constructor(desc) {
      this.label = desc.label || '';
      this.size = desc.size;
      this.usage = desc.usage;
      this.data = new Uint8Array(desc.size);
      this.destroyed = false;
      this.mapState = 'unmapped';
      liveBuffers.add(this);
    }
    getMappedRange(offset = 0, size = this.size - offset) {
      return this.data.buffer.slice(offset, offset + size);
    }
    async mapAsync() {
      if (this.destroyed) throw new Error('Buffer destroyed');
      this.mapState = 'mapped';
    }
    unmap() { this.mapState = 'unmapped'; }
    destroy() { this.destroyed = true; this.mapState = 'unmapped'; liveBuffers.delete(this); }
  }
  globalThis.GPUBufferUsage = {
    MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8,
    INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512
  };
  globalThis.GPUTextureUsage = { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, RENDER_ATTACHMENT: 16 };
  globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  globalThis.GPUMapMode = { READ: 1 };
  globalThis.GPUBuffer = MockGPUBuffer;

  const createdBuffers = [], createdSamplers = [], syncPipelines = [], asyncPipelineCalls = [];
  const asyncComputeCalls = [], copies = [], renderPasses = [], computePasses = [], queryResolves = [];
  let pendingRenderResolvers = [], pendingComputeResolvers = [], deferAsync = false;
  let timestampStepNs = 2_500_000n; // 2.5ms per pass

  const device = {
    features: new Set(featureList),
    limits: {
      minUniformBufferOffsetAlignment: 256,
      maxDynamicUniformBuffersPerPipelineLayout: 8,
      maxTextureDimension2D: 8192,
      maxTextureArrayLayers: 256
    },
    createShaderModule: d => ({ ...d }),
    createBindGroupLayout: d => ({ ...d }),
    createPipelineLayout: d => ({ ...d }),
    createBindGroup: d => ({ ...d }),
    createRenderPipeline: d => { const p = { ...d, async: false }; syncPipelines.push(p); return p; },
    createRenderPipelineAsync: d => {
      asyncPipelineCalls.push(d);
      const p = { ...d, async: true };
      if (!deferAsync) return Promise.resolve(p);
      return new Promise(resolve => pendingRenderResolvers.push(() => resolve(p)));
    },
    createComputePipeline: d => ({ ...d, async: false }),
    createComputePipelineAsync: d => {
      asyncComputeCalls.push(d);
      const p = { ...d, async: true };
      if (!deferAsync) return Promise.resolve(p);
      return new Promise(resolve => pendingComputeResolvers.push(() => resolve(p)));
    },
    createBuffer: d => { const b = new MockGPUBuffer(d); createdBuffers.push(b); return b; },
    createSampler: d => { const s = { ...d }; createdSamplers.push(s); return s; },
    createTexture: d => ({ ...d, createView: () => ({}), destroy() {} }),
    createQuerySet: d => {
      const qs = {
        ...d,
        destroyed: false,
        destroy() { this.destroyed = true; liveQuerySets.delete(qs); }
      };
      liveQuerySets.add(qs);
      return qs;
    },
    createCommandEncoder: () => {
      const ops = [];
      return {
        beginRenderPass(desc) {
          renderPasses.push(desc);
          return {
            setPipeline() {}, setVertexBuffer() {}, setIndexBuffer() {}, setBindGroup() {},
            executeBundles() {}, draw() {}, drawIndexed() {}, drawIndexedIndirect() {}, end() {}
          };
        },
        beginComputePass(desc) {
          computePasses.push(desc);
          return {
            setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {}
          };
        },
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          ops.push({ type: 'copy', src, srcOff, dst, dstOff, size });
          copies.push({ src, srcOff, dst, dstOff, size });
        },
        resolveQuerySet(qs, first, count, dst, dstOff) {
          ops.push({ type: 'resolve', qs, first, count, dst, dstOff });
          queryResolves.push({ qs, first, count, dst, dstOff });
        },
        finish() { return { ops }; }
      };
    },
    createRenderBundleEncoder: desc => ({
      desc,
      setPipeline() {}, setVertexBuffer() {}, setIndexBuffer() {}, setBindGroup() {},
      draw() {}, drawIndirect() {}, drawIndexed() {}, drawIndexedIndirect() {},
      finish() { return { desc }; }
    }),
    queue: {
      submit(cmdBuffers) {
        for (const cb of cmdBuffers) {
          for (const op of cb.ops || []) {
            if (op.type === 'resolve') {
              const view = new BigUint64Array(op.dst.data.buffer, op.dstOff, op.count);
              let t = 1_000_000n;
              for (let i = 0; i < op.count; i += 2) {
                view[i] = t;
                t += timestampStepNs;
                view[i + 1] = t;
              }
            } else if (op.type === 'copy') {
              op.dst.data.set(op.src.data.subarray(op.srcOff, op.srcOff + op.size), op.dstOff);
            }
          }
        }
      },
      writeTexture() {},
      writeBuffer(buf, at, src, offset = 0, length) {
        const bpe = src.BYTES_PER_ELEMENT || 1;
        const count = length ?? (src.length - offset);
        buf.data.set(new Uint8Array(src.buffer, src.byteOffset + offset * bpe, count * bpe), at);
      }
    }
  };
  const ctx = { getCurrentTexture: () => ({ createView: () => ({}) }) };
  const renderer = Object.assign(new RendererSettings({ width: 64, height: 64 }), {
    backend: 'webgpu', device, domElement: { width: 64, height: 64 }
  });
  const prog = webgpuProgrammable(renderer, ctx, 'bgra8unorm');
  return {
    device, renderer, prog, liveBuffers, liveQuerySets,
    createdBuffers, createdSamplers, syncPipelines, asyncPipelineCalls, asyncComputeCalls,
    copies, renderPasses, computePasses, queryResolves,
    setDeferAsync(v) { deferAsync = v; },
    flushAsyncRender() { const list = pendingRenderResolvers.splice(0); for (const fn of list) fn(); },
    flushAsyncCompute() { const list = pendingComputeResolvers.splice(0); for (const fn of list) fn(); },
    restore() {
      prog.dispose();
      Object.assign(globalThis, prev);
    }
  };
}

test('sampler honours trilinear mipmapFilter, maxAnisotropy and WebGPU spec guards', () => {
  const env = makeRichMockWebGPU(['texture-compression-bc']);
  try {
    const { targets } = env.prog;

    // 1. Default trilinear texture with 16x anisotropy
    const tex = new T.DataTexture(new Uint8Array(16), 2, 2);
    tex.minFilter = T.LinearMipmapLinearFilter;
    tex.magFilter = T.LinearFilter;
    tex.anisotropy = 16;
    const s16 = targets.sampler(tex, 'sampler', false);
    const d16 = env.createdSamplers.at(-1);
    assert.equal(d16.minFilter, 'linear');
    assert.equal(d16.magFilter, 'linear');
    assert.equal(d16.mipmapFilter, 'linear');
    assert.equal(d16.maxAnisotropy, 16);

    // 2. Clamping above capability (maxAnisotropy = 16)
    tex.anisotropy = 64;
    const sClamped = targets.sampler(tex, 'sampler', false);
    assert.equal(sClamped, s16); // hits same clamped cache entry

    // 3. Changing anisotropy creates distinct sampler
    tex.anisotropy = 4;
    const s4 = targets.sampler(tex, 'sampler', false);
    assert.notEqual(s4, s16);
    assert.equal(env.createdSamplers.at(-1).maxAnisotropy, 4);

    // 4. WebGPU spec guard: LinearMipmapNearestFilter -> mipmapFilter:'nearest', maxAnisotropy omitted (1)
    tex.anisotropy = 16;
    tex.minFilter = LinearMipmapNearestFilter;
    targets.sampler(tex, 'sampler', false);
    const dLmn = env.createdSamplers.at(-1);
    assert.equal(dLmn.minFilter, 'linear');
    assert.equal(dLmn.mipmapFilter, 'nearest');
    assert.equal(dLmn.maxAnisotropy, undefined);

    // 5. WebGPU spec guard: NearestFilter -> nearest, no anisotropy
    tex.minFilter = T.NearestFilter;
    tex.magFilter = T.NearestFilter;
    targets.sampler(tex, 'sampler', false);
    const dNear = env.createdSamplers.at(-1);
    assert.equal(dNear.minFilter, 'nearest');
    assert.equal(dNear.magFilter, 'nearest');
    assert.equal(dNear.mipmapFilter, 'nearest');
    assert.equal(dNear.maxAnisotropy, undefined);

    // 6. NearestMipmapLinearFilter -> min:'nearest', mip:'linear', no anisotropy
    tex.minFilter = NearestMipmapLinearFilter;
    tex.magFilter = T.LinearFilter;
    targets.sampler(tex, 'sampler', false);
    const dNml = env.createdSamplers.at(-1);
    assert.equal(dNml.minFilter, 'nearest');
    assert.equal(dNml.mipmapFilter, 'linear');
    assert.equal(dNml.maxAnisotropy, undefined);

    // 7. NearestMipmapNearestFilter -> min:'nearest', mip:'nearest'
    tex.minFilter = NearestMipmapNearestFilter;
    targets.sampler(tex, 'sampler', false);
    assert.equal(env.createdSamplers.at(-1).mipmapFilter, 'nearest');

    // 8. Comparison sampler and nonFiltering sampler always disable anisotropy
    tex.minFilter = T.LinearMipmapLinearFilter;
    tex.magFilter = T.LinearFilter;
    tex.anisotropy = 16;
    targets.sampler(tex, 'sampler_comparison', false);
    const dCmp = env.createdSamplers.at(-1);
    assert.equal(dCmp.compare, 'less-equal');
    assert.equal(dCmp.maxAnisotropy, undefined);

    targets.sampler(tex, 'sampler', true);
    const dNonFilt = env.createdSamplers.at(-1);
    assert.equal(dNonFilt.minFilter, 'nearest');
    assert.equal(dNonFilt.maxAnisotropy, 1);
  } finally {
    env.restore();
  }
});

test('render bundle invalidates cleanly when texture anisotropy mutates at runtime', () => {
  const env = makeRichMockWebGPU();
  try {
    const { renderer, prog } = env;
    const wgsl = `
      @group(0) @binding(0) var map: texture_2d<f32>;
      @group(0) @binding(1) var samp: sampler;
      @vertex fn vs(@location(0) position: vec3f) -> @builtin(position) vec4f { return vec4f(position, 1.); }
      @fragment fn fs() -> @location(0) vec4f { return textureSample(map, samp, vec2f(0.5)); }
    `;
    const tex = new T.DataTexture(new Uint8Array(16), 2, 2);
    tex.minFilter = T.LinearMipmapLinearFilter;
    tex.magFilter = T.LinearFilter;
    tex.anisotropy = 1;
    const geo = new T.BufferGeometry();
    geo.setAttribute('position', new T.BufferAttribute(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), 3));
    const matA = new T.ShaderMaterial({ wgsl, bindings: { map: tex, samp: tex } });
    const matB = new T.ShaderMaterial({ wgsl, bindings: { map: tex, samp: tex } });
    const scene = new T.Scene();
    scene.add(new T.Mesh(geo, matA), new T.Mesh(geo, matB));
    const cam = new T.PerspectiveCamera();
    const t = { format: 'bgra8unorm', depthFormat: 'depth24plus', samples: 1, depth: {} };
    const pass = {
      setPipeline() {}, setVertexBuffer() {}, setIndexBuffer() {}, setBindGroup() {},
      executeBundles() {}, draw() {}, drawIndexed() {}, drawIndexedIndirect() {}
    };
    const drawFrame = () => {
      renderer._startFrame();
      const f = frameFor(scene, cam, false, -1, renderer, true);
      prog.draw(pass, t, f, renderer, scene, cam);
    };
    drawFrame(); // miss (warmup)
    drawFrame(); // record bundle
    drawFrame(); // hit
    assert.equal(prog.bundleStats.hits, 1);
    const missesBefore = prog.bundleStats.phaseBMisses;
    tex.anisotropy = 16;
    drawFrame(); // must detect anisotropy change and invalidate bundle!
    assert.equal(prog.bundleStats.phaseBMisses, missesBefore + 1);
  } finally {
    env.restore();
  }
});

test('mid-frame renderer.writeBuffer reuses persistent staging ring without per-call buffer churn', () => {
  const env = makeRichMockWebGPU();
  try {
    const { renderer, device, createdBuffers, liveBuffers } = env;
    const dstA = device.createBuffer({ label: 'dstA', size: 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const dstB = device.createBuffer({ label: 'dstB', size: 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const baseBuffers = createdBuffers.length;

    // Frame 1: allocates ONE 256KB persistent staging slab for multiple mid-frame writes.
    renderer.beginFrame();
    renderer.writeBuffer(dstA, new Uint32Array([11, 22, 33, 44]));
    renderer.writeBuffer(dstB, new Uint32Array([55, 66, 77, 88]), 16);
    renderer.endFrame();
    assert.equal(createdBuffers.length - baseBuffers, 1, 'Expected exactly one persistent staging slab');
    assert.deepEqual(Array.from(new Uint32Array(dstA.data.buffer, 0, 4)), [11, 22, 33, 44]);
    assert.deepEqual(Array.from(new Uint32Array(dstB.data.buffer, 16, 4)), [55, 66, 77, 88]);

    // Frames 2..5: ZERO new GPU buffers created!
    const afterWarmup = createdBuffers.length;
    for (let f = 0; f < 4; f++) {
      renderer.beginFrame();
      renderer.writeBuffer(dstA, new Uint32Array([f, f + 1, f + 2, f + 3]));
      renderer.writeBuffer(dstB, new Uint32Array([100 + f, 200 + f, 300 + f, 400 + f]));
      renderer.endFrame();
    }
    assert.equal(createdBuffers.length, afterWarmup, 'Steady-state frames must allocate zero staging buffers');
    assert.deepEqual(Array.from(new Uint32Array(dstA.data.buffer, 0, 4)), [3, 4, 5, 6]);
    assert.deepEqual(Array.from(new Uint32Array(dstB.data.buffer, 0, 4)), [103, 203, 303, 403]);

    // Alignment guard preserved
    renderer.beginFrame();
    assert.throws(() => renderer.writeBuffer(dstA, new Uint8Array(3)), RangeError);
    renderer.endFrame();

    // Clean disposal destroys the persistent staging slab too
    dstA.destroy();
    dstB.destroy();
    env.prog.dispose();
    assert.equal(liveBuffers.size, 0, 'All staging buffers must be destroyed on dispose');
  } finally {
    env.restore();
  }
});

test('precompileAsync compiles pipelines asynchronously without render passes and tracks pendingPipelines', async () => {
  const env = makeRichMockWebGPU();
  try {
    env.setDeferAsync(true);
    const { renderer, prog } = env;
    const wgsl = `
      @vertex fn vs(@location(0) position: vec3f) -> @builtin(position) vec4f { return vec4f(position, 1.); }
      @fragment fn fs() -> @location(0) vec4f { return vec4f(1.); }
    `;
    const geo = new T.BufferGeometry();
    geo.setAttribute('position', new T.BufferAttribute(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), 3));
    const mat = new T.ShaderMaterial({ wgsl });
    mat.name = 'land-atmosphere';
    const scene = new T.Scene();
    scene.add(new T.Mesh(geo, mat));
    const cam = new T.PerspectiveCamera();
    const targetDesc = { format: 'rgba16float', depthFormat: 'depth24plus', samples: 4 };
    const f = frameFor(scene, cam, false, -1, renderer, true);

    const p1 = prog.precompileAsync(targetDesc, f, renderer, scene, cam);
    const p2 = prog.precompileAsync(targetDesc, f, renderer, scene, cam); // deduplicated!
    assert.equal(env.renderPasses.length, 0, 'precompileAsync must never begin a render pass');
    assert.equal(env.syncPipelines.length, 0, 'precompileAsync must not call synchronous createRenderPipeline');
    assert.equal(env.asyncPipelineCalls.length, 1, 'Duplicate async compile calls must be deduplicated');
    assert.deepEqual(prog.pendingPipelines(), ['land-atmosphere']);

    // Compute precompileAsync deduplication & tracking
    const cwgsl = `@compute @workgroup_size(1) fn main() {}`;
    const c1 = prog.precompileComputeAsync({ wgsl: cwgsl, label: 'cull-pass' });
    const c2 = prog.precompileComputeAsync({ wgsl: cwgsl, label: 'cull-pass' });
    assert.equal(env.asyncComputeCalls.length, 1);
    assert.deepEqual(prog.pendingPipelines().sort(), ['cull-pass', 'land-atmosphere']);

    env.flushAsyncRender();
    env.flushAsyncCompute();
    await Promise.all([p1, p2, c1, c2]);
    assert.deepEqual(prog.pendingPipelines(), []);

    // Subsequent draw uses cached async pipeline with zero synchronous pipeline compilation!
    const pass = {
      setPipeline() {}, setVertexBuffer() {}, setIndexBuffer() {}, setBindGroup() {},
      executeBundles() {}, draw() {}, drawIndexed() {}, drawIndexedIndirect() {}
    };
    renderer._startFrame();
    prog.draw(pass, { ...targetDesc, depth: {} }, frameFor(scene, cam, false, -1, renderer, true), renderer, scene, cam);
    assert.equal(env.syncPipelines.length, 0, 'Draw after precompileAsync must hit cached pipeline');
  } finally {
    env.restore();
  }
});

test('capabilities expose modern WebGPU features and multi-pass timestamp profiler resolves without leaks', async () => {
  const env = makeRichMockWebGPU([
    'indirect-first-instance',
    'timestamp-query',
    'texture-compression-bc',
    'shader-f16',
    'rg11b10ufloat-renderable',
    'depth32float-stencil8',
    'subgroups'
  ]);
  try {
    const { renderer, prog, liveBuffers, liveQuerySets } = env;
    assert.equal(renderer.capabilities.timestampQuery, true);
    assert.equal(renderer.capabilities.indirectFirstInstance, true);
    assert.equal(renderer.capabilities.shaderF16, true);
    assert.equal(renderer.capabilities.rg11b10ufloatRenderable, true);
    assert.equal(renderer.capabilities.depth32FloatStencil8, true);
    assert.equal(renderer.capabilities.subgroups, true);
    assert.equal(prog.profiler.supported, true);

    // Run a multi-pass frame (clear + compute) and verify timestampWrites + resolve + async readback
    renderer.beginFrame();
    renderer.clear(true, true, true);
    renderer.dispatchCompute({ wgsl: '@compute @workgroup_size(1) fn main() {}', label: 'sim' });
    renderer.endFrame();

    assert.equal(env.renderPasses.length, 1);
    assert.ok(env.renderPasses[0].timestampWrites, 'Render pass should attach timestampWrites');
    assert.equal(env.computePasses.length, 1);
    assert.ok(env.computePasses[0].timestampWrites, 'Compute pass should attach timestampWrites');
    assert.equal(env.queryResolves.length, 1, 'Submission should resolve timestamp query set once');
    assert.equal(env.queryResolves[0].count, 4, 'Two passes = 4 timestamps');

    await new Promise(r => setTimeout(r, 0));
    assert.equal(renderer.stats.gpuTimingSupported, true);
    assert.equal(prog.profiler.ms, 5); // 2 passes * 2.5ms
    assert.equal(renderer.stats.gpuMs, 5);
    assert.equal(renderer.stats.gpuPasses.clear, 2.5);
    assert.equal(renderer.stats.gpuPasses.sim, 2.5);

    // Clean disposal destroys querySet and all resolve/ring buffers
    prog.dispose();
    assert.equal(liveQuerySets.size, 0, 'QuerySet must be destroyed on dispose');
    assert.equal(liveBuffers.size, 0, 'All profiler buffers must be destroyed on dispose');
  } finally {
    env.restore();
  }
});

test('heterogeneous MRT formats (rgba16float + rg16float), depth-only count:0, and arrayed depth 2d-array work cleanly', () => {
  const env = makeRichMockWebGPU();
  try {
    const { renderer, prog } = env;
    // 1. Heterogeneous MRT target: HDR color + rg16float motion vectors
    const mrt = new T.RenderTarget(64, 64, {
      count: 2,
      format: 'rgba16float',
      formats: ['rgba16float', 'rg16float'],
      samples: 4,
      depthBuffer: true
    });
    assert.equal(mrt.textures.length, 2);
    assert.equal(mrt.textures[0].format, 'rgba16float');
    assert.equal(mrt.textures[1].format, 'rg16float');
    const subMrt = prog.targets.target(mrt);
    assert.equal(subMrt.colors.length, 2);
    assert.equal(subMrt.colors[0].format, 'rgba16float');
    assert.equal(subMrt.colors[1].format, 'rg16float');
    assert.equal(subMrt.formatKey, 'rgba16float,rg16float');

    // Verify pipeline descriptor creates matching [rgba16float, rg16float] targets with writeMask:0 on unused slot 1
    const wgsl0 = `
      @vertex fn vs(@location(0) position: vec3f) -> @builtin(position) vec4f { return vec4f(position, 1.); }
      @fragment fn fs() -> @location(0) vec4f { return vec4f(1.); }
    `;
    const wgslMrt = `
      struct Out { @location(0) col: vec4f, @location(1) vel: vec2f }
      @vertex fn vs(@location(0) position: vec3f) -> @builtin(position) vec4f { return vec4f(position, 1.); }
      @fragment fn fs() -> Out { return Out(vec4f(1.), vec2f(0.1, -0.1)); }
    `;
    const geo = new T.BufferGeometry();
    geo.setAttribute('position', new T.BufferAttribute(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), 3));
    const s = new T.Scene();
    s.add(new T.Mesh(geo, new T.ShaderMaterial({ wgsl: wgsl0 })), new T.Mesh(geo, new T.ShaderMaterial({ wgsl: wgslMrt })));
    const cam = new T.PerspectiveCamera();
    const pass = {
      setPipeline() {}, setVertexBuffer() {}, setIndexBuffer() {}, setBindGroup() {},
      executeBundles() {}, draw() {}, drawIndexed() {}, drawIndexedIndirect() {}
    };
    renderer._startFrame();
    prog.draw(pass, subMrt, frameFor(s, cam, false, -1, renderer, true), renderer, s, cam);
    assert.equal(env.syncPipelines.length, 2);
    assert.equal(env.syncPipelines[0].fragment.targets[0].format, 'rgba16float');
    assert.equal(env.syncPipelines[0].fragment.targets[0].writeMask, 15);
    assert.equal(env.syncPipelines[0].fragment.targets[1].format, 'rg16float');
    assert.equal(env.syncPipelines[0].fragment.targets[1].writeMask, 0);
    assert.equal(env.syncPipelines[1].fragment.targets[1].format, 'rg16float');
    assert.equal(env.syncPipelines[1].fragment.targets[1].writeMask, 15);

    // 2. Depth-only arrayed CSM render target (count: 0, depth: 3 -> texture_depth_2d_array)
    const csmDepth = new T.DepthTexture(256, 256);
    const csmRt = new T.WebGLArrayRenderTarget(256, 256, 3, { count: 0, depthTexture: csmDepth, depthBuffer: true });
    assert.equal(csmRt.textures.length, 0);
    assert.equal(csmDepth.depth, 3);
    const layer0 = prog.targets.target(csmRt, 0, 0);
    const layer1 = prog.targets.target(csmRt, 1, 0);
    const layer2 = prog.targets.target(csmRt, 2, 0);
    assert.equal(layer0.colors.length, 0);
    assert.ok(layer0.depth && layer1.depth && layer2.depth);
    assert.notEqual(layer0.depth, layer1.depth);
    assert.ok(prog.targets.image(csmDepth));

    mrt.dispose();
    csmRt.dispose();
  } finally {
    env.restore();
  }
});
