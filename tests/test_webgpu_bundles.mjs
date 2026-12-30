import test from 'node:test';
import assert from 'node:assert/strict';
import * as T from '../src/scene.mjs';
import { RendererSettings, frameFor, flatProgrammableFrame, createFlatFramePool } from '../src/renderer_common.mjs';
import { webgpuProgrammable } from '../src/webgpu_programmable.mjs';
import { webgpuTargets } from '../src/webgpu_targets.mjs';
import { createWebGPU } from '../src/three_rattle_webgpu.impl.mjs';
import { MeshStandardNodeMaterial } from '../src/three_tsl.mjs';

function makeMockWebGPU() {
  const prev = {
    GPUBufferUsage: globalThis.GPUBufferUsage,
    GPUTextureUsage: globalThis.GPUTextureUsage,
    GPUShaderStage: globalThis.GPUShaderStage,
    GPUMapMode: globalThis.GPUMapMode,
    GPUBuffer: globalThis.GPUBuffer,
  };
  class MockGPUBuffer {
    constructor(desc) {
      this.label = desc.label || '';
      this.size = desc.size;
      this.usage = desc.usage;
      this.data = new Uint8Array(desc.size);
      this.destroyed = false;
    }
    getMappedRange() { return this.data.buffer; }
    unmap() {}
    destroy() { this.destroyed = true; }
  }
  globalThis.GPUBufferUsage = { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256 };
  globalThis.GPUTextureUsage = { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, RENDER_ATTACHMENT: 16 };
  globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  globalThis.GPUMapMode = { READ: 1 };
  globalThis.GPUBuffer = MockGPUBuffer;

  const buffers = [], bundles = [], bindGroups = [], pipelines = [];
  const log = [];
  const device = {
    features: new Set(),
    limits: { minUniformBufferOffsetAlignment: 256, maxDynamicUniformBuffersPerPipelineLayout: 8, maxTextureDimension2D: 8192, maxTextureArrayLayers: 256 },
    createShaderModule: d => d,
    createBindGroupLayout: d => ({ ...d }),
    createPipelineLayout: d => ({ ...d }),
    createBindGroup: d => { const bg = { ...d }; bindGroups.push(bg); return bg; },
    createRenderPipeline: d => { const p = { ...d }; pipelines.push(p); return p; },
    createBuffer: d => { const b = new MockGPUBuffer(d); buffers.push(b); return b; },
    createSampler: d => ({ ...d }),
    createTexture: d => {
      const s = d.size;
      const width = Array.isArray(s) ? s[0] : s?.width ?? 1;
      const height = Array.isArray(s) ? (s[1] ?? 1) : s?.height ?? 1;
      const depthOrArrayLayers = Array.isArray(s) ? (s[2] ?? 1) : s?.depthOrArrayLayers ?? 1;
      return { ...d, width, height, depthOrArrayLayers, mipLevelCount: d.mipLevelCount ?? 1, dimension: d.dimension ?? '2d', createView: () => ({}), destroy() {} };
    },
    createCommandEncoder: () => ({ finish: () => ({}) }),
    createRenderBundleEncoder: desc => {
      const cmds = [];
      const enc = {
        desc,
        cmds,
        setPipeline(p) { cmds.push(['setPipeline', p]); },
        setVertexBuffer(i, b) { cmds.push(['setVertexBuffer', i, b]); },
        setIndexBuffer(b, f) { cmds.push(['setIndexBuffer', b, f]); },
        setBindGroup(i, g, offs, s, l) { cmds.push(['setBindGroup', i, g, l ? Array.from(offs.subarray(s, s + l)) : null]); },
        draw(vc, ic, fv) { cmds.push(['draw', vc, ic, fv]); },
        drawIndirect(b, off) { cmds.push(['drawIndirect', b, off]); },
        drawIndexed(ic, inst, fi) { cmds.push(['drawIndexed', ic, inst, fi]); },
        drawIndexedIndirect(b, off) { cmds.push(['drawIndexedIndirect', b, off]); },
        finish() { const bundle = { desc, cmds }; bundles.push(bundle); return bundle; },
      };
      return enc;
    },
    queue: {
      submit() {},
      writeTexture() {},
      writeBuffer(buf, at, src, offset = 0, length) {
        const bpe = src.BYTES_PER_ELEMENT || 1;
        const count = length ?? (src.length - offset);
        buf.data.set(new Uint8Array(src.buffer, src.byteOffset + offset * bpe, count * bpe), at);
      },
    },
  };
  const makePass = () => {
    const calls = { setPipeline: 0, setVertexBuffer: 0, setIndexBuffer: 0, setBindGroup: 0, setStencilReference: 0, draw: 0, drawIndexed: 0, drawIndexedIndirect: 0, executeBundles: 0, bundles: [] };
    const pass = {
      calls,
      setPipeline() { calls.setPipeline++; },
      setVertexBuffer() { calls.setVertexBuffer++; },
      setIndexBuffer() { calls.setIndexBuffer++; },
      setBindGroup() { calls.setBindGroup++; },
      setStencilReference() { calls.setStencilReference++; },
      draw() { calls.draw++; },
      drawIndexed() { calls.drawIndexed++; },
      drawIndexedIndirect() { calls.drawIndexedIndirect++; },
      executeBundles(list) { calls.executeBundles++; calls.bundles.push(...list); },
    };
    return pass;
  };
  const restore = () => {
    for (const [k, v] of Object.entries(prev)) {
      if (v === undefined) delete globalThis[k];
      else globalThis[k] = v;
    }
  };
  return { device, buffers, bundles, bindGroups, pipelines, log, makePass, restore, MockGPUBuffer };
}

async function mockFixedRenderer(t) {
  const gpu = makeMockWebGPU(), { device } = gpu, textures = [], passes = [], writes = [];
  const prev = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  const { createTexture } = device, { writeBuffer } = device.queue;
  Object.assign(device, {
    features: new Set(['indirect-first-instance']), lost: new Promise(() => {}),
    addEventListener() {}, removeEventListener() {}, destroy() {},
    createShaderModule: d => ({ ...d, async getCompilationInfo() { return { messages: [] }; } }),
    createTexture(d) {
      const tex = createTexture(d);
      tex.createView = () => ({ texture: tex });
      tex.destroy = () => { tex.destroyed = true; };
      textures.push(tex);
      return tex;
    },
    createCommandEncoder: () => ({
      beginRenderPass(desc) {
        const pass = Object.assign(gpu.makePass(), { desc, setViewport() {}, end() {} });
        passes.push(pass); return pass;
      },
      finish: () => ({}),
    }),
  });
  device.queue.writeBuffer = (buffer, at, data, ...rest) => {
    writes.push({ buffer, data }); writeBuffer(buffer, at, data, ...rest);
  };
  const ctx = { configure() {}, unconfigure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) };
  const canvas = { width: 320, height: 200, getContext: () => ctx };
  Object.defineProperty(globalThis, 'navigator', { configurable: true, value: { gpu: {
    getPreferredCanvasFormat: () => 'bgra8unorm',
    requestAdapter: async () => ({ features: device.features, requestDevice: async () => device }),
  } } });
  t.after(() => {
    gpu.restore();
    if (prev) Object.defineProperty(globalThis, 'navigator', prev); else delete globalThis.navigator;
  });
  const renderer = await createWebGPU({ canvas, antialias: false, shadows: false, ssao: false, bloom: false, fxaa: false });
  t.after(() => renderer.dispose());
  return { ...gpu, renderer, textures, passes, writes };
}

test('WebGPU directly uploads both packet strides and disposes instance and indirect buffers independently of shared inputs', async t => {
  const { renderer, pipelines, writes, bindGroups, passes } = await mockFixedRenderer(t);
  const geo = new T.BoxGeometry(), mat = new T.MeshStandardMaterial();
  const mesh = new T.InstancedMesh(geo, mat, 2), other = new T.InstancedMesh(geo, mat, 1);
  const scene = new T.Scene().add(mesh, other), camera = new T.PerspectiveCamera();
  const cmd = new Uint32Array([36, 1, 0, 0, 1]);
  let stream;
  for (const stride of [96, 80]) {
    const bytes = new Uint8Array(2 * stride);
    mesh.setIndirect(bytes, cmd, stride);
    renderer.render(scene, camera);
    assert.equal(passes.at(-2).calls.drawIndexedIndirect, 1);
    const upload = writes.find(w => w.data === bytes);
    assert.ok(upload, 'native stream passed unchanged to queue.writeBuffer');
    stream = upload.buffer;
    const group = bindGroups.find(g => g.entries[1]?.resource.buffer === stream);
    const slab = new Float32Array(group.entries[0].resource.buffer.data.buffer);
    assert.equal(slab[51], stride / 16, 'instance stride is stored in fx[3].w');
  }
  assert.equal(pipelines.filter(p => p.vertex.entryPoint === 'surface_instance').length, 1);
  const commands = writes.find(w => w.data === cmd).buffer;
  const before = renderer.info.memory.buffers;
  scene.remove(mesh); mesh.dispose(); mesh.dispose();
  assert.ok(stream.destroyed && commands.destroyed);
  assert.equal(renderer.info.memory.buffers, before - 2);
  assert.equal(renderer.render(scene, camera).drawCalls, 1);
});

test('WebGPU bloom allocates only for positive enabled strength, reuses targets, and releases them on resize/dispose', async t => {
  const { renderer, textures, passes, bindGroups } = await mockFixedRenderer(t);
  const scene = new T.Scene().add(new T.Mesh(new T.BoxGeometry(), new T.MeshStandardMaterial()));
  const camera = new T.PerspectiveCamera();
  const half = () => textures.filter(tex => tex.format === 'rgba16float' && tex.width === renderer.domElement.width / 2 && tex.height === renderer.domElement.height / 2);
  renderer.render(scene, camera);
  assert.equal(half().length, 0);
  const plain = bindGroups.find(g => g.entries.length === 6 && g.entries[0].resource.texture?.format === 'rgba16float');
  assert.equal(plain.entries[2].resource.texture.width, 1);
  renderer.bloom = true; renderer.bloomStrength = 0;
  assert.equal(renderer.render(scene, camera).bloom, false);
  assert.equal(half().length, 0);
  assert.ok(!passes.some(p => p.desc.label === 'bright'));
  renderer.bloomStrength = 0.5;
  assert.equal(renderer.render(scene, camera).bloom, true);
  renderer.render(scene, camera);
  const allocated = half();
  assert.equal(allocated.length, 2);
  renderer.setSize(400, 240, false);
  assert.ok(allocated.every(tex => tex.destroyed));
  renderer.render(scene, camera);
  assert.equal(half().length, 2);
  renderer.dispose();
  assert.ok(half().every(tex => tex.destroyed));
});

test('WebGPU lit TSL draws collect lights once per scene/camera/frame, including shared materials', async t => {
  const { renderer } = await mockFixedRenderer(t);
  const light = new T.AmbientLight(0xffffff, 1), scene = new T.Scene().add(light), camera = new T.PerspectiveCamera();
  const box = new T.BoxGeometry(), mats = [new MeshStandardNodeMaterial(), new MeshStandardNodeMaterial()];
  for (let i = 0; i < 100; i++) scene.add(new T.Mesh(box, mats[i % 2]));
  let walks = 0;
  const traverse = scene.traverseVisible;
  scene.traverseVisible = function(fn) { walks++; return traverse.call(this, fn); };
  const draws = renderer.render(scene, camera).drawCalls;
  t.diagnostic(`100 lit boxes, ${draws} draws: light walks = ${walks}`);
  assert.equal(draws, 100 * box.groups.length);
  assert.equal(walks, 1);
  const pack = camera => mats[0].packUniforms(null, { entry: { name: 'frame' }, renderer, scene, camera });
  assert.equal(pack(camera)[0], 1);
  light.intensity = 2;
  renderer.render(scene, camera);
  assert.equal(pack(camera)[0], 2);
  assert.equal(walks, 2);
  const second = new T.PerspectiveCamera(); second.layers.set(1);
  assert.equal(pack(second)[0], 0);
  assert.equal(pack(camera)[0], 2);
  assert.equal(walks, 3);
});

test('webgpuProgrammable GPURenderBundle caches, replays dynamic uniforms, survives in-place VB edits, and handles Phase-B aborts & disposal', () => {
  const gpu = makeMockWebGPU();
  try {
    const engine = Object.assign(new RendererSettings(), { backend: 'webgpu', device: gpu.device, domElement: { width: 128, height: 128 } });
    const pipeline = webgpuProgrammable(engine, {}, 'rgba8unorm');

    const wgsl = `
      struct Pass { v: vec4f }
      struct Draw { tint: vec4f }
      @group(0) @binding(0) var<uniform> P: Pass;
      @group(1) @binding(0) var<uniform> D: Draw;
      @vertex fn vs(@location(0) position: vec3f) -> @builtin(position) vec4f {
        return vec4f(position, 1.0) + P.v + D.tint;
      }
      @fragment fn fs() -> @location(0) vec4f { return D.tint; }
    `;
    const passBuf = gpu.device.createBuffer({ label: 'rt-pass', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const sharedDrawBytes = new Float32Array(4);
    const mat = new T.ShaderMaterial({ wgsl });
    mat.bindings = { P: passBuf, D: sharedDrawBytes };

    const g1 = new T.BufferGeometry().setAttribute('position', new T.BufferAttribute(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), 3)).setIndex([0, 1, 2]);
    const g2 = new T.BufferGeometry().setAttribute('position', new T.BufferAttribute(new Float32Array([0, 0, 0, 0, 1, 0, 1, 1, 0]), 3)).setIndex([0, 1, 2]);
    const m1 = new T.Mesh(g1, mat);
    const m2 = new T.Mesh(g2, mat);
    let hookCount1 = 0, hookCount2 = 0, frameVal = 1;
    m1.onBeforeRender = () => { hookCount1++; sharedDrawBytes.set([frameVal, 10, 0, 1]); };
    m2.onBeforeRender = () => { hookCount2++; sharedDrawBytes.set([frameVal * 2, 20, 0, 1]); };

    const scene = new T.Scene();
    scene.add(m1, m2);
    const camera = new T.PerspectiveCamera();
    const rt = new T.RenderTarget(128, 128);
    const target = { format: 'rgba8unorm', samples: 1, depth: true, depthFormat: 'depth24plus', rt };

    const runFrame = () => {
      engine.beginFrame();
      const f = frameFor(scene, camera, false, -1, engine, true, true);
      const pass = gpu.makePass();
      pipeline.draw(pass, target, f, engine, scene, camera);
      engine.endFrame();
      return { pass, f };
    };

    // Frame 1: Warmup (direct encode)
    frameVal = 1;
    const r1 = runFrame();
    assert.equal(r1.pass.calls.executeBundles, 0);
    assert.equal(r1.pass.calls.drawIndexed, 2);
    assert.equal(pipeline.bundleStats.misses, 1);
    assert.equal(hookCount1, 1); assert.equal(hookCount2, 1);

    // Frame 2: Stable fingerprint -> records bundle and replays via executeBundles!
    frameVal = 2;
    const r2 = runFrame();
    assert.equal(r2.pass.calls.executeBundles, 1);
    assert.equal(r2.pass.calls.setPipeline, 0);
    assert.equal(r2.pass.calls.setVertexBuffer, 0);
    assert.equal(r2.pass.calls.setBindGroup, 0);
    assert.equal(r2.pass.calls.drawIndexed, 0);
    assert.equal(pipeline.bundleStats.records, 1);
    assert.equal(r2.f.info.drawCalls, 2);
    assert.equal(hookCount1, 2); assert.equal(hookCount2, 2);

    // Frame 3: Pure replay hit with updated per-frame uniform bytes for BOTH meshes sharing `mat`!
    frameVal = 7;
    const r3 = runFrame();
    assert.equal(r3.pass.calls.executeBundles, 1);
    assert.equal(r3.pass.calls.setPipeline, 0);
    assert.equal(r3.pass.calls.setVertexBuffer, 0);
    assert.equal(r3.pass.calls.drawIndexed, 0);
    assert.equal(pipeline.bundleStats.hits, 1);
    assert.equal(r3.f.info.drawCalls, 2);
    assert.equal(hookCount1, 3); assert.equal(hookCount2, 3);
    const bundleUniformBuf = gpu.buffers.find(b => b.label === 'rt-bundle-uniforms');
    assert.ok(bundleUniformBuf, 'bundle uniform slab allocated');
    const f32 = new Float32Array(bundleUniformBuf.data.buffer);
    assert.deepEqual([...f32.slice(0, 4)], [7, 10, 0, 1], 'mesh 1 updated uniform at offset 0');
    assert.deepEqual([...f32.slice(64, 68)], [14, 20, 0, 1], 'mesh 2 updated uniform at aligned offset 256');

    // Frame 4: In-place dynamic vertex buffer update stays a BUNDLE HIT!
    frameVal = 9;
    g1.attributes.position.array[0] = 0.5;
    g1.attributes.position.needsUpdate = true;
    const r4 = runFrame();
    assert.equal(r4.pass.calls.executeBundles, 1);
    assert.equal(pipeline.bundleStats.hits, 2);
    assert.equal(pipeline.bundleStats.phaseBMisses, 0);

    // Frame 5: Phase-B miss mid-chunk (mesh 2 swaps P buffer inside onBeforeRender) -> exact 1x hooks, fallback replay!
    const passBuf2 = gpu.device.createBuffer({ label: 'rt-pass-2', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    m2.onBeforeRender = () => { hookCount2++; mat.bindings.P = passBuf2; sharedDrawBytes.set([99, 20, 0, 1]); };
    frameVal = 11;
    const r5 = runFrame();
    assert.equal(pipeline.bundleStats.phaseBMisses, 1);
    assert.equal(hookCount1, 5, 'mesh 1 hook must run exactly once on Phase-B abort');
    assert.equal(hookCount2, 5, 'mesh 2 hook must run exactly once on Phase-B abort');
    assert.equal(r5.pass.calls.drawIndexed, 2, 'both draws emitted via fallback + direct');
    assert.equal(r5.f.info.drawCalls, 2);

    // Stencil-write draw on stencil target never uses render bundles.
    const stencilMat = new T.ShaderMaterial({ wgsl, stencilWrite: true, stencilRef: 5 });
    stencilMat.bindings = { P: passBuf, D: sharedDrawBytes };
    const mStencil = new T.Mesh(g1, stencilMat);
    const stencilScene = new T.Scene();
    stencilScene.add(mStencil);
    const stencilTarget = { format: 'rgba8unorm', samples: 1, depth: true, depthFormat: 'depth24plus-stencil8', rt: new T.RenderTarget(64, 64) };
    for (let k = 0; k < 3; k++) {
      engine.beginFrame();
      const f = frameFor(stencilScene, camera, false, -1, engine, true, true);
      const pass = gpu.makePass();
      pipeline.draw(pass, stencilTarget, f, engine, stencilScene, camera);
      engine.endFrame();
      assert.equal(pass.calls.executeBundles, 0);
      assert.equal(pass.calls.setStencilReference, 1);
    }

    // Disposing the RenderTarget releases its bundle uniform buffer.
    rt.dispose();
    assert.equal(bundleUniformBuf.destroyed, true, 'bundle uniform buffer destroyed on RenderTarget.dispose()');

    // Inherited texture sampler (bindings[samp] = undefined -> inherits texture) stays a bundle hit & detects wrap changes.
    const texWgsl = `
      @group(0) @binding(0) var mapT: texture_2d<f32>;
      @group(0) @binding(1) var mapS: sampler;
      @vertex fn vs(@location(0) position: vec3f) -> @builtin(position) vec4f { return vec4f(position, 1.0); }
      @fragment fn fs() -> @location(0) vec4f { return textureSample(mapT, mapS, vec2f(0.5)); }
    `;
    const tex = new T.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
    const texMat = new T.ShaderMaterial({ wgsl: texWgsl });
    texMat.bindings = { mapT: tex, mapS: undefined };
    const tm1 = new T.Mesh(g1, texMat), tm2 = new T.Mesh(g2, texMat);
    const texScene = new T.Scene();
    texScene.add(tm1, tm2);
    const texRt = new T.RenderTarget(64, 64);
    const texTarget = { format: 'rgba8unorm', samples: 1, depth: false, rt: texRt };
    const runTex = () => {
      engine.beginFrame();
      const f = frameFor(texScene, camera, false, -1, engine, true, true);
      const pass = gpu.makePass();
      pipeline.draw(pass, texTarget, f, engine, texScene, camera);
      engine.endFrame();
      return pass;
    };
    const prevHits = pipeline.bundleStats.hits, prevPhaseB = pipeline.bundleStats.phaseBMisses;
    assert.equal(runTex().calls.executeBundles, 0); // Frame 1 warmup
    assert.equal(runTex().calls.executeBundles, 1); // Frame 2 record
    assert.equal(runTex().calls.executeBundles, 1); // Frame 3 hit!
    assert.equal(pipeline.bundleStats.hits, prevHits + 1);
    assert.equal(pipeline.bundleStats.phaseBMisses, prevPhaseB);
    tex.wrapS = T.RepeatWrapping; // Mutate sampler state without bumping version -> must invalidate cleanly!
    const pWrap = runTex();
    assert.equal(pipeline.bundleStats.phaseBMisses, prevPhaseB + 1);
    assert.equal(pWrap.calls.drawIndexed, 2);
    texRt.dispose();

    pipeline.dispose();
  } finally {
    gpu.restore();
  }
});

test('webgpuProgrammable GPURenderBundle keeps InstancedMesh and drawRange count changes as hits via indirect args', () => {
  const gpu = makeMockWebGPU();
  let indirectWrites = 0;
  const origWB = gpu.device.queue.writeBuffer;
  gpu.device.queue.writeBuffer = (buf, at, src, off, len) => {
    if (buf.label === 'rt-bundle-indirect') indirectWrites++;
    return origWB(buf, at, src, off, len);
  };
  try {
    const engine = Object.assign(new RendererSettings(), { backend: 'webgpu', device: gpu.device, domElement: { width: 128, height: 128 } });
    const pipeline = webgpuProgrammable(engine, {}, 'rgba8unorm');
    const wgsl = `
      struct Draw { tint: vec4f }
      @group(0) @binding(0) var<uniform> D: Draw;
      @vertex fn vs(@location(0) position: vec3f) -> @builtin(position) vec4f { return vec4f(position, 1.0) + D.tint; }
      @fragment fn fs() -> @location(0) vec4f { return D.tint; }
    `;
    const mat = new T.ShaderMaterial({ wgsl });
    const drawU = new Float32Array([1, 0, 0, 1]);
    mat.bindings = { D: drawU };

    const gIdx = new T.BufferGeometry()
      .setAttribute('position', new T.BufferAttribute(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), 3))
      .setIndex([0, 1, 2]);
    const gNonIdx = new T.BufferGeometry()
      .setAttribute('position', new T.BufferAttribute(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0]), 3));
    gNonIdx.setDrawRange(0, 3);

    const inst = new T.InstancedMesh(gIdx, mat, 8);
    inst.count = 2;
    const dynMesh = new T.Mesh(gNonIdx, mat);
    const scene = new T.Scene();
    scene.add(inst, dynMesh);
    const camera = new T.PerspectiveCamera();
    const rt = new T.RenderTarget(64, 64);
    const target = { format: 'rgba8unorm', samples: 1, depth: false, rt };

    const run = () => {
      engine.beginFrame();
      const f = frameFor(scene, camera, false, -1, engine, true, true);
      const pass = gpu.makePass();
      pipeline.draw(pass, target, f, engine, scene, camera);
      engine.endFrame();
      return { pass, f };
    };

    // Frame 1: Warmup
    assert.equal(run().pass.calls.executeBundles, 0);
    // Frame 2: Count changes ALREADY during warmup -> still records bundle with drawIndexedIndirect & drawIndirect!
    inst.count = 5;
    gNonIdx.setDrawRange(0, 6);
    const r2 = run();
    assert.equal(r2.pass.calls.executeBundles, 1);
    assert.equal(pipeline.bundleStats.records, 1);
    const indBuf = gpu.buffers.find(b => b.label === 'rt-bundle-indirect');
    assert.ok(indBuf, 'indirect args buffer allocated');
    const u32 = new Uint32Array(indBuf.data.buffer);
    assert.deepEqual([...u32.slice(0, 5)], [3, 5, 0, 0, 0], 'indexed indirect args recorded');
    assert.deepEqual([...u32.slice(5, 9)], [6, 1, 0, 0], 'non-indexed indirect args recorded');

    // Frame 3: Count changes again -> PURE BUNDLE HIT (no re-record!), updates indirect buffer in place!
    const writesAfterRec = indirectWrites;
    inst.count = 7;
    gNonIdx.setDrawRange(3, 3);
    const r3 = run();
    assert.equal(r3.pass.calls.executeBundles, 1);
    assert.equal(pipeline.bundleStats.hits, 1);
    assert.equal(pipeline.bundleStats.records, 1);
    assert.equal(indirectWrites, writesAfterRec + 1);
    assert.deepEqual([...u32.slice(0, 5)], [3, 7, 0, 0, 0], 'indexed indirect args updated');
    assert.deepEqual([...u32.slice(5, 9)], [3, 1, 3, 0], 'non-indexed indirect args updated');

    // Frame 4: Counts unchanged -> PURE BUNDLE HIT with ZERO indirect writeBuffer!
    const writesAfterUpdate = indirectWrites;
    const r4 = run();
    assert.equal(r4.pass.calls.executeBundles, 1);
    assert.equal(pipeline.bundleStats.hits, 2);
    assert.equal(indirectWrites, writesAfterUpdate, 'no indirect writeBuffer when counts unchanged');

    // Disposing RenderTarget destroys the indirect buffer too.
    rt.dispose();
    assert.equal(indBuf.destroyed, true, 'indirect buffer destroyed on RenderTarget.dispose()');

    pipeline.dispose();
  } finally {
    gpu.restore();
  }
});

test('T1+T3: bundleLane isolates static vs dynamic bundles, coalesced uniform slab flushes in 1 writeBuffer, and profiler samples 1-in-16', async () => {
  const gpu = makeMockWebGPU();
  // Enable timestamp-query feature on mock device to test sampled profiler cadence.
  gpu.device.features = new Set(['timestamp-query']);
  let resolveQueries = 0;
  let uniformWrites = 0;
  const origWB = gpu.device.queue.writeBuffer;
  gpu.device.queue.writeBuffer = (buf, at, src, off, len) => {
    if (buf.label === 'rt-bundle-uniforms') uniformWrites++;
    return origWB(buf, at, src, off, len);
  };
  gpu.device.createQuerySet = desc => ({ ...desc, destroyed: false, destroy() { this.destroyed = true; } });
  const origCB = gpu.device.createBuffer;
  gpu.device.createBuffer = desc => {
    const b = origCB(desc);
    b.mapState = 'unmapped';
    b.mapAsync = async () => { b.mapState = 'mapped'; };
    b.getMappedRange = (off = 0, len = b.size) => b.data.buffer.slice(off, off + len);
    b.unmap = () => { b.mapState = 'unmapped'; };
    return b;
  };
  const origEnc = gpu.device.createCommandEncoder;
  gpu.device.createCommandEncoder = () => {
    const enc = origEnc();
    enc.resolveQuerySet = () => { resolveQueries++; };
    enc.copyBufferToBuffer = () => {};
    return enc;
  };
  try {
    const engine = Object.assign(new RendererSettings(), { backend: 'webgpu', device: gpu.device, domElement: { width: 128, height: 128 } });
    const pipeline = webgpuProgrammable(engine, {}, 'rgba8unorm');
    const wgsl = `
      struct Draw { tint: vec4f }
      @group(0) @binding(0) var<uniform> D: Draw;
      @vertex fn vs(@location(0) position: vec3f) -> @builtin(position) vec4f { return vec4f(position, 1.0) + D.tint; }
      @fragment fn fs() -> @location(0) vec4f { return D.tint; }
    `;
    const makeGeo = () => new T.BufferGeometry()
      .setAttribute('position', new T.BufferAttribute(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), 3))
      .setIndex([0, 1, 2]);
    const matA = new T.ShaderMaterial({ wgsl });
    const matB = new T.ShaderMaterial({ wgsl });
    const uA = new Float32Array([1, 2, 3, 4]);
    const uB = new Float32Array([5, 6, 7, 8]);
    matA.bindings = { D: uA };
    matB.bindings = { D: uB };

    // 2 static lane-0 meshes + 2 dynamic lane-1 meshes -> MUST split into 2 separate bundle chunks!
    const s1 = new T.Mesh(makeGeo(), matA); s1.bundleLane = 0;
    const s2 = new T.Mesh(makeGeo(), matA); s2.bundleLane = 0;
    const d1 = new T.Mesh(makeGeo(), matB); d1.bundleLane = 1;
    const d2 = new T.Mesh(makeGeo(), matB); d2.bundleLane = 1;
    const d3 = new T.Mesh(makeGeo(), matB); d3.bundleLane = 1;
    const scene = new T.Scene();
    scene.add(s1, s2, d1, d2);
    const camera = new T.PerspectiveCamera();
    const rt = new T.RenderTarget(64, 64);
    const target = { format: 'rgba8unorm', samples: 1, depth: false, rt };

    const run = async () => {
      engine.beginFrame();
      pipeline.commands.timestampWrites('scene');
      const f = frameFor(scene, camera, false, -1, engine, true, true);
      const pass = gpu.makePass();
      pipeline.draw(pass, target, f, engine, scene, camera);
      engine.endFrame();
      await Promise.resolve();
      return pass;
    };

    // Frame 1 warmup -> Frame 2 record both chunks -> Frame 3 pure hit on both chunks!
    await run();
    const pRec = await run();
    assert.equal(pRec.calls.executeBundles, 1, 'both chunks executed via single executeBundles batch');
    assert.equal(pipeline.bundleStats.records, 2, 'lane 0 and lane 1 recorded as 2 distinct bundles');

    uniformWrites = 0;
    uA[0] = 42; uB[0] = 99;
    const pHit = await run();
    assert.equal(pHit.calls.executeBundles, 1);
    assert.equal(pipeline.bundleStats.hits, 2, 'both lane bundles hit');
    assert.equal(uniformWrites, 1, 'multiple bundle chunks coalesce into EXACTLY 1 queue.writeBuffer per submit');

    // Now spawn a new dynamic object d3 in lane 1: lane 0 (static) MUST stay a pure bundle HIT!
    scene.add(d3);
    const hitsBefore = pipeline.bundleStats.hits;
    const missesBefore = pipeline.bundleStats.misses;
    await run();
    assert.equal(pipeline.bundleStats.hits, hitsBefore + 1, 'static lane-0 bundle stays a HIT when lane-1 changes');
    assert.equal(pipeline.bundleStats.misses, missesBefore + 1, 'only dynamic lane-1 bundle misses');

    // Verify sampled profiler cadence over 32 more frames:
    // frames 0..4 (5 warmup) + frames 16, 32 = only 7 resolves out of 36 total frames!
    for (let i = 0; i < 32; i++) await run();
    assert.equal(resolveQueries, 7, 'timestamp profiler captures 5 warmup frames then 1-in-16 (5 + 2 = 7 over 36 frames)');

    // Verify sampleInterval = 1 override restores every-frame sampling.
    pipeline.profiler.sampleInterval = 1;
    const prevResolves = resolveQueries;
    await run(); await run();
    assert.equal(resolveQueries, prevResolves + 2, 'sampleInterval = 1 profiles every frame');

    rt.dispose();
    pipeline.dispose();
    assert.equal(gpu.buffers.filter(b => b.label === 'rt-bundle-uniforms' && !b.destroyed).length, 0, 'zero leaked bundle slab buffers');
  } finally {
    gpu.restore();
  }
});

test('Phase 2: MIN_BUNDLE_LEN=1, multi-pass ping-pong, t.face separation, staticTex/Geo/Sampler fast paths & mid-frame snapshot safety', () => {
  const gpu = makeMockWebGPU();
  let createdTex = 0;
  const origCT = gpu.device.createTexture;
  gpu.device.createTexture = d => { createdTex++; return origCT(d); };
  try {
    const engine = Object.assign(new RendererSettings(), { backend: 'webgpu', device: gpu.device, domElement: { width: 128, height: 128 } });
    const pipeline = webgpuProgrammable(engine, {}, 'rgba8unorm');
    const wgsl = `
      struct Draw { tint: vec4f }
      @group(0) @binding(0) var<uniform> D: Draw;
      @group(0) @binding(1) var mapT: texture_2d<f32>;
      @group(0) @binding(2) var mapS: sampler;
      @vertex fn vs(@location(0) position: vec3f) -> @builtin(position) vec4f { return vec4f(position, 1.0) + D.tint; }
      @fragment fn fs() -> @location(0) vec4f { return textureSample(mapT, mapS, vec2f(0.5)) * D.tint; }
    `;
    const geo = new T.BufferGeometry()
      .setAttribute('position', new T.BufferAttribute(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), 3))
      .setIndex([0, 1, 2]);
    const tex = new T.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
    const drawU = new Float32Array([1, 1, 1, 1]);
    const mat = new T.ShaderMaterial({ wgsl });
    mat.bindings = { D: drawU, mapT: tex, mapS: tex };
    mat.stateVersion = 1;
    mat.bindingRevision = 1;
    const mesh = new T.Mesh(geo, mat);
    const scene = new T.Scene();
    scene.add(mesh);
    const camera = new T.PerspectiveCamera();

    // 1. MIN_BUNDLE_LEN = 1: single-draw pass bundles cleanly on frame 2 and hits on frame 3!
    const rt = new T.RenderTarget(64, 64);
    const targetFace0 = { format: 'rgba8unorm', samples: 1, depth: false, face: 0, rt };
    const targetFace1 = { format: 'rgba8unorm', samples: 1, depth: false, face: 1, rt };
    const runSingle = (tgt = targetFace0, beginEnd = true) => {
      if (beginEnd) { engine.info.render.frame++; engine.beginFrame(); }
      const f = frameFor(scene, camera, false, -1, engine, true, true);
      const pass = gpu.makePass();
      pipeline.draw(pass, tgt, f, engine, scene, camera);
      if (beginEnd) engine.endFrame();
      return pass;
    };

    assert.equal(runSingle().calls.executeBundles, 0, 'single-draw frame 1 warmup');
    assert.equal(runSingle().calls.executeBundles, 1, 'single-draw frame 2 records bundle (MIN_BUNDLE_LEN=1)');
    assert.equal(pipeline.bundleStats.records, 1);
    assert.equal(runSingle().calls.executeBundles, 1, 'single-draw frame 3 hits via staticTexRev/staticGeoRev fast path');
    assert.equal(pipeline.bundleStats.hits, 1);

    // 2. Cross-frame DataTexture update reuses same GPUTexture & stays a bundle HIT!
    const texBefore = createdTex;
    tex.image.data[0] = 128;
    tex.needsUpdate = true;
    assert.equal(runSingle().calls.executeBundles, 1, 'cross-frame texture update stays a bundle hit');
    assert.equal(createdTex, texBefore, 'cross-frame update reuses existing GPUTexture');
    assert.equal(pipeline.bundleStats.hits, 2);

    // 3. Mid-frame mutation AFTER a static-fast-path bundle ran in the same frame allocates fresh GPUTexture!
    engine.beginFrame();
    const pFirst = runSingle(targetFace0, false); // runs staticTexRev fast path -> stamps staticBundleFrame
    assert.equal(pFirst.calls.executeBundles, 1);
    const texMidBefore = createdTex;
    tex.image.data[0] = 64;
    tex.needsUpdate = true;
    const pSecond = runSingle(targetFace0, false); // blockedEpoch forces direct + uploadImage allocates new GPUTexture
    engine.endFrame();
    assert.equal(pSecond.calls.executeBundles, 0, 'second draw to same target in one frame uses blockedEpoch direct path');
    assert.equal(createdTex, texMidBefore + 1, 'mid-frame mutation preserves earlier bundle snapshot with new GPUTexture');

    // 4. Texture sampler mutation invalidates via Texture._anySamplerVersion even with constant bindingRevision!
    const prevPB = pipeline.bundleStats.phaseBMisses;
    runSingle(); runSingle(); // re-establish bundle
    tex.wrapS = T.RepeatWrapping;
    const pWrap = runSingle();
    assert.equal(pipeline.bundleStats.phaseBMisses, prevPB + 1, 'wrapS mutation invalidates bundle via _anySamplerVersion');
    assert.equal(pWrap.calls.drawIndexed, 1);

    // 5. t.face separation: arrayed/cube faces maintain independent bundle slots!
    const recsBeforeFace = pipeline.bundleStats.records;
    assert.equal(runSingle(targetFace1).calls.executeBundles, 0, 'face 1 starts independent warmup');
    assert.equal(runSingle(targetFace1).calls.executeBundles, 1, 'face 1 records its own bundle');
    assert.equal(pipeline.bundleStats.records, recsBeforeFace + 1);

    // 6. stateVersion fast path invalidates when state mutates and stateVersion increments!
    const prevHitsState = pipeline.bundleStats.hits;
    assert.equal(runSingle(targetFace1).calls.executeBundles, 1);
    assert.equal(pipeline.bundleStats.hits, prevHitsState + 1);
    mat.side = T.DoubleSide;
    mat.stateVersion++;
    const pSide = runSingle(targetFace1);
    assert.equal(pSide.calls.executeBundles, 0, 'stateVersion bump invalidates cached pipeline state');

    // 7. BufferAttribute._staticRev invalidation when static geometry edits!
    const gStatic = new T.BufferGeometry()
      .setAttribute('position', new T.BufferAttribute(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), 3))
      .setIndex([0, 1, 2]);
    const revBefore = T.BufferAttribute._staticRev;
    gStatic.attributes.position.needsUpdate = true;
    assert.equal(T.BufferAttribute._staticRev, revBefore + 1, 'static BufferAttribute.needsUpdate bumps _staticRev');

    // 8. Texture.dispose() bumps _staticTexRev and invalidates cleanly!
    const texRevBefore = T.Texture._staticTexRev;
    tex.dispose();
    assert.equal(T.Texture._staticTexRev, texRevBefore + 1, 'Texture.dispose() bumps _staticTexRev');

    rt.dispose();
    pipeline.dispose();
  } finally {
    gpu.restore();
  }
});

test('Phase 2: resolveDepthBuffer:false skips depth-resolve pass, flatProgrammableFrame drawRange parity, and Object3D TRS cache', () => {
  const gpu = makeMockWebGPU();
  let renderPasses = 0;
  const mockEnc = {
    beginRenderPass() {
      renderPasses++;
      return { setPipeline() {}, setBindGroup() {}, draw() {}, end() {} };
    },
    copyTextureToTexture() {}
  };
  try {
    // 1. resolveDepthBuffer: false skips MSAA depth-resolve render pass!
    const engine = Object.assign(new RendererSettings(), { backend: 'webgpu', device: gpu.device, domElement: { width: 64, height: 64 } });
    const cmds = {
      encoder: () => mockEnc,
      submit() {},
      destroy() {},
      invalidateResource() {},
      timestampWrites: () => undefined
    };
    const targets = webgpuTargets(engine, { getCurrentTexture: () => ({ createView: () => ({}) }) }, 'bgra8unorm', cmds);
    const rtResolve = new T.RenderTarget(64, 64, { samples: 4, depthBuffer: true });
    rtResolve.depthTexture = new T.DepthTexture(64, 64);
    const subResolve = targets.target(rtResolve);
    renderPasses = 0;
    targets.finish(mockEnc, subResolve);
    assert.equal(renderPasses, 1, 'default resolveDepthBuffer:true runs depth-resolve pass on MSAA depth target');

    rtResolve.resolveDepthBuffer = false;
    renderPasses = 0;
    targets.finish(mockEnc, subResolve);
    assert.equal(renderPasses, 0, 'resolveDepthBuffer:false skips unnecessary MSAA depth-resolve pass');
    rtResolve.dispose();
    targets.dispose();

    // 2. flatProgrammableFrame + createFlatFramePool parity with frameFor including drawRange!
    const scene = new T.Scene();
    const cam = new T.PerspectiveCamera();
    const mat = new T.ShaderMaterial({ wgsl: '@vertex fn vs(@location(0) p:vec3f)->@builtin(position) vec4f{return vec4f(p,1.);}@fragment fn fs()->@location(0) vec4f{return vec4f(1.);}' });
    const g1 = new T.BufferGeometry().setAttribute('position', new T.BufferAttribute(new Float32Array(18), 3)).setIndex([0, 1, 2, 3, 4, 5]);
    g1.setDrawRange(3, 3);
    const m1 = new T.Mesh(g1, mat);
    const g2 = new T.BufferGeometry().setAttribute('position', new T.BufferAttribute(new Float32Array(9), 3));
    const m2 = new T.InstancedMesh(g2, mat, 4);
    m2.count = 3;
    scene.add(m1, m2);

    const pool = createFlatFramePool();
    const fFlat = flatProgrammableFrame(scene, cam, pool);
    const fRef = frameFor(scene, cam, false, -1, engine, true, true);
    assert.equal(fFlat.shaderDraws.length, fRef.shaderDraws.length);
    assert.equal(fFlat.shaderDraws[0].start, 3);
    assert.equal(fFlat.shaderDraws[0].count, 3);
    assert.equal(fFlat.shaderDraws[1].instanceCount, 3);
    const recycledRef = fFlat.shaderDraws[0];
    const fFlat2 = flatProgrammableFrame(scene, cam, pool);
    assert.equal(fFlat2.shaderDraws[0], recycledRef, 'flatProgrammableFrame reuses drawPool slots with zero allocation');

    // 3. Object3D TRS cache skips redundant work yet invalidates on position, rotation, scale, and reparenting!
    const parent = new T.Group(), child = new T.Object3D();
    parent.add(child);
    parent.position.set(10, 0, 0);
    child.position.set(2, 3, 4);
    parent.updateMatrixWorld();
    assert.deepEqual([child.matrixWorld.elements[12], child.matrixWorld.elements[13], child.matrixWorld.elements[14]], [12, 3, 4]);
    // Steady second call hits TRS cache identically
    parent.updateMatrixWorld();
    assert.deepEqual([child.matrixWorld.elements[12], child.matrixWorld.elements[13], child.matrixWorld.elements[14]], [12, 3, 4]);
    // Mutating parent position propagates to cached child!
    parent.position.set(20, 0, 0);
    parent.updateMatrixWorld();
    assert.deepEqual([child.matrixWorld.elements[12], child.matrixWorld.elements[13], child.matrixWorld.elements[14]], [22, 3, 4]);
    // Mutating child rotation (via Euler -> quaternion) invalidates cache!
    child.rotation.z = Math.PI / 2;
    parent.updateMatrixWorld();
    assert.ok(Math.abs(child.matrixWorld.elements[0]) < 1e-5 && Math.abs(child.matrixWorld.elements[1] - 1) < 1e-5, 'Euler rotation invalidates TRS cache');
    // Reparenting invalidates cache!
    const parent2 = new T.Group();
    parent2.position.set(-5, 1, 0);
    parent2.updateMatrixWorld();
    parent2.add(child);
    parent2.updateMatrixWorld();
    assert.deepEqual([child.matrixWorld.elements[12], child.matrixWorld.elements[13], child.matrixWorld.elements[14]], [-3, 4, 4]);
  } finally {
    gpu.restore();
  }
});

test('GPURenderBundle replay skips GPU writeBuffer uploads when uniform bytes are unchanged and detects partial/sign-bit edits', () => {
  const gpu = makeMockWebGPU();
  const uWrites = [];
  const origWrite = gpu.device.queue.writeBuffer;
  gpu.device.queue.writeBuffer = (buf, at, src, offset = 0, length) => {
    if (buf.label === 'rt-bundle-uniforms') uWrites.push({ at, length: length ?? (src.length - offset) });
    return origWrite(buf, at, src, offset, length);
  };
  try {
    const engine = Object.assign(new RendererSettings(), { backend: 'webgpu', device: gpu.device, domElement: { width: 128, height: 128 } });
    const pipeline = webgpuProgrammable(engine, {}, 'rgba8unorm');
    const wgsl = `
      struct Draw { tint: vec4f }
      @group(0) @binding(0) var<uniform> D: Draw;
      @vertex fn vs(@location(0) position: vec3f) -> @builtin(position) vec4f { return vec4f(position, 1.0) + D.tint; }
      @fragment fn fs() -> @location(0) vec4f { return D.tint; }
    `;
    const u1 = new Float32Array([1, 2, 3, 4]);
    const u2 = new Float32Array([5, 6, 7, 8]);
    const mat1 = new T.ShaderMaterial({ wgsl }); mat1.bindings = { D: u1 };
    const mat2 = new T.ShaderMaterial({ wgsl }); mat2.bindings = { D: u2 };
    const g = new T.BufferGeometry().setAttribute('position', new T.BufferAttribute(new Float32Array([0,0,0, 1,0,0, 0,1,0]), 3)).setIndex([0,1,2]);
    const scene = new T.Scene();
    scene.add(new T.Mesh(g, mat1), new T.Mesh(g, mat2));
    const camera = new T.PerspectiveCamera();
    const rt = new T.RenderTarget(64, 64);
    const target = { format: 'rgba8unorm', samples: 1, depth: false, rt };
    const run = () => {
      uWrites.length = 0;
      engine.beginFrame();
      const f = frameFor(scene, camera, false, -1, engine, true, true);
      pipeline.draw(gpu.makePass(), target, f, engine, scene, camera);
      engine.endFrame();
    };
    run(); // warmup
    run(); // record bundle (uploads both)
    assert.equal(uWrites.length, 1);
    assert.equal(pipeline.bundleStats.uniformUploadSkips, 0);

    // Steady frame: exact same uniforms -> ZERO writeBuffer uploads to rt-bundle-uniforms!
    run();
    assert.equal(uWrites.length, 0, 'unchanged bundle skips GPU uniform upload');
    assert.equal(pipeline.bundleStats.uniformUploadSkips, 1);

    // Partial update: only mesh 2 changes -> uploads ONLY mesh 2's 16-byte slice at offset 256!
    u2[0] = 42;
    run();
    assert.equal(uWrites.length, 1);
    assert.equal(uWrites[0].at, 256);
    assert.equal(uWrites[0].length, 16);
    const slab = gpu.buffers.find(b => b.label === 'rt-bundle-uniforms');
    assert.equal(new Float32Array(slab.data.buffer)[64], 42);

    // Signed zero (-0.0 vs +0.0) on mesh 1 is detected via Uint32 comparison!
    u1[0] = 0;
    run(); // +0.0 differs from 1
    assert.equal(uWrites.length, 1);
    u1[0] = -0;
    run(); // -0.0 differs bit-for-bit from +0.0
    assert.equal(uWrites.length, 1);
    assert.equal(new Uint32Array(slab.data.buffer)[0], 0x80000000);

    rt.dispose();
    pipeline.dispose();
  } finally {
    gpu.restore();
  }
});

test('GPURenderBundle ping-pong single-draw companion converges to 100% hits and recovers when a secondary texture swaps', () => {
  const gpu = makeMockWebGPU();
  try {
    const engine = Object.assign(new RendererSettings(), { backend: 'webgpu', device: gpu.device, domElement: { width: 128, height: 128 } });
    const pipeline = webgpuProgrammable(engine, {}, 'rgba8unorm');
    const wgsl = `
      @group(0) @binding(0) var srcT: texture_2d<f32>;
      @group(0) @binding(1) var srcS: sampler;
      @group(0) @binding(2) var auxT: texture_2d<f32>;
      @vertex fn vs(@location(0) position: vec3f) -> @builtin(position) vec4f { return vec4f(position, 1.0); }
      @fragment fn fs() -> @location(0) vec4f { return textureSample(srcT, srcS, vec2f(0.5)) + textureSample(auxT, srcS, vec2f(0.5)); }
    `;
    const texA = new T.DataTexture(new Uint8Array([255, 0, 0, 255]), 1, 1);
    const texB = new T.DataTexture(new Uint8Array([0, 255, 0, 255]), 1, 1);
    const aux1 = new T.DataTexture(new Uint8Array([0, 0, 255, 255]), 1, 1);
    const aux2 = new T.DataTexture(new Uint8Array([255, 255, 0, 255]), 1, 1);
    let curAux = aux1;
    const mat = new T.ShaderMaterial({ wgsl });
    mat.bindings = { srcT: texA, srcS: undefined, auxT: curAux };
    const g = new T.BufferGeometry().setAttribute('position', new T.BufferAttribute(new Float32Array([0,0,0, 1,0,0, 0,1,0]), 3)).setIndex([0,1,2]);
    const quad = new T.Mesh(g, mat);
    let phase = 0, hookCalls = 0;
    quad.onBeforeRender = () => {
      hookCalls++;
      mat.bindings.srcT = (phase & 1) === 0 ? texA : texB;
      mat.bindings.auxT = curAux;
      mat.bindingRevision++;
    };
    const scene = new T.Scene();
    scene.add(quad);
    const camera = new T.PerspectiveCamera();
    const rt = new T.RenderTarget(64, 64);
    const target = { format: 'rgba8unorm', samples: 1, depth: false, rt };
    const runQuad = () => {
      engine.beginFrame();
      const f = frameFor(scene, camera, false, -1, engine, true, true);
      const pass = gpu.makePass();
      pipeline.draw(pass, target, f, engine, scene, camera);
      engine.endFrame();
      phase++;
      return pass;
    };
    for (let i = 0; i < 6; i++) runQuad();
    const rec6 = pipeline.bundleStats.records, pb6 = pipeline.bundleStats.phaseBMisses, hit6 = pipeline.bundleStats.hits;
    for (let i = 0; i < 8; i++) {
      const p = runQuad();
      assert.equal(p.calls.executeBundles, 1, `ping-pong steady frame ${i} must execute cached bundle`);
    }
    assert.equal(pipeline.bundleStats.records, rec6, 'ping-pong companion eliminates further bundle re-records');
    assert.equal(pipeline.bundleStats.phaseBMisses, pb6, 'ping-pong companion eliminates further Phase-B misses');
    assert.equal(pipeline.bundleStats.hits, hit6 + 8, 'every ping-pong steady frame hits');
    assert.equal(hookCalls, 14, 'onBeforeRender runs exactly once per frame across primary and alt slots');

    // Swap secondary texture (e.g. occluded-glow mask turning on after warmup): stale alt is replaced and re-converges to 100% hits!
    curAux = aux2;
    for (let i = 0; i < 6; i++) runQuad();
    const rec2 = pipeline.bundleStats.records, pb2 = pipeline.bundleStats.phaseBMisses, hit2 = pipeline.bundleStats.hits;
    for (let i = 0; i < 8; i++) {
      const p = runQuad();
      assert.equal(p.calls.executeBundles, 1, `post-swap ping-pong frame ${i} must execute cached bundle`);
    }
    assert.equal(pipeline.bundleStats.records, rec2, 'post-swap companion re-converges with zero extra records');
    assert.equal(pipeline.bundleStats.phaseBMisses, pb2, 'post-swap companion re-converges with zero extra Phase-B misses');
    assert.equal(pipeline.bundleStats.hits, hit2 + 8, 'every post-swap steady frame hits');
    assert.equal(hookCalls, 28, 'onBeforeRender stays strictly once per frame');

    rt.dispose();
    pipeline.dispose();
  } finally {
    gpu.restore();
  }
});
