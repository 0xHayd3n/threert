import assert from 'node:assert/strict';
import test from 'node:test';
import { execFileSync } from 'node:child_process';
import { RendererSettings, frameFor, finishFrame } from '../src/renderer_common.mjs';
import { prepareGroups } from '../src/programmable_common.mjs';
import { webgpuProgrammable } from '../src/webgpu_programmable.mjs';
import * as RT from 'three-rattle';
import { GPUCuller, CULL_FLAG_FRUSTUM, extractFrustumPlanes, cullSphereCPU, cullSplitLodCPU } from 'three-rattle/gpu-cull';
import { HiZOcclusionSystem, computeHiZMipDims, hizMip0WGSL, hizMip0QuadWGSL } from 'three-rattle/hiz';
import { ClusteredForwardSystem, makeProjectedDecal, CLUSTER_COUNT, CLUSTER_ASSIGN_WGSL, CLUSTERED_PASS_WGSL } from 'three-rattle/clustered-lighting';
import { WorldSdfLighting, bakeWorldSdf, patchWorldSdfCrater, sampleWorldSdfCPU, SDF_COMMON_WGSL } from 'three-rattle/world-sdf';
import { NavierStokesSmokePlume, buildSmokeShaders, SMOKE_RAYMARCH_WGSL } from 'three-rattle/smoke-ns';
import { VgmMeshletEngine, buildMeshletClusters, packClusterMetaBuffer, CLUSTER_META_BYTES } from 'three-rattle/meshlet-gpu';
import { GpuHdrProbeSystem, GPU_PMREM_WGSL, GPU_IRRADIANCE_WGSL } from 'three-rattle/gpu-pmrem';
import { GpuSkinBlender, GpuComputeParticles, GPU_SKIN_BLEND_WGSL, GPU_PARTICLE_SIM_WGSL } from 'three-rattle/gpu-skin-particles';
import { GPUWeatherField, createSeededWeatherParticles, WEATHER_SIM_WGSL, WEATHER_CULL_WGSL } from 'three-rattle/weather-gpu';
import { spatialShader, spatialFragment } from 'three-rattle/spatial-upscale';

globalThis.GPUBufferUsage ??= {
  MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32,
  UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512,
};
globalThis.GPUTextureUsage ??= {
  COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16,
};
globalThis.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
globalThis.GPUMapMode ??= { READ: 1 };
globalThis.GPUBuffer ??= class GPUBuffer {};

function makeMockGpu() {
  const buffers = [], textures = [], dispatches = [], writes = [];
  const device = {
    features: new Set(),
    limits: { minUniformBufferOffsetAlignment: 256, maxTextureDimension2D: 8192, maxTextureArrayLayers: 256 },
    createBuffer(desc) {
      const buf = Object.assign(Object.create(GPUBuffer.prototype), desc, {
        destroyed: false, destroy() { this.destroyed = true; },
        async mapAsync() {}, unmap() {}, getMappedRange() { return this.data ??= new ArrayBuffer(this.size); },
      });
      buffers.push(buf);
      return buf;
    },
    createTexture(desc) {
      const tex = {
        ...desc,
        destroyed: false,
        createView(v) { return { texture: this, viewDesc: v || null }; },
        destroy() { this.destroyed = true; },
      };
      textures.push(tex);
      return tex;
    },
    createSampler(desc) { return { desc }; },
    createShaderModule(desc) { return { ...desc, async getCompilationInfo() { return { messages: [] }; } }; },
    createCommandEncoder() { return encoder; },
    createBindGroupLayout(desc) { return { label: desc.label, entries: desc.entries }; },
    createPipelineLayout(desc) { return { label: desc.label, bindGroupLayouts: desc.bindGroupLayouts }; },
    createBindGroup(desc) { return { layout: desc.layout, entries: desc.entries }; },
    createComputePipeline(desc) { return { label: desc.label, desc }; },
    createRenderPipeline(desc) { return { label: desc.label, desc }; },
    queue: {
      writeBuffer(buf, off, data) { writes.push({ buf, off, byteLength: data?.byteLength || 0 }); },
      writeTexture() {},
      submit() {},
    },
  };
  const encoder = {
    beginComputePass(desc) {
      const rec = { label: desc?.label || '', pipe: null, x: 0, y: 0, z: 0 };
      return {
        setPipeline(p) { rec.pipe = p; },
        setBindGroup() {},
        dispatchWorkgroups(x, y = 1, z = 1) { rec.x = x; rec.y = y; rec.z = z; dispatches.push(rec); },
        end() {},
      };
    },
    copyBufferToBuffer() {},
    copyTextureToTexture() {},
    clearBuffer() {}, finish() { return {}; },
  };
  return { device, encoder, buffers, textures, dispatches, writes };
}

// Exercise the public wrapper and real backend, stubbing only browser/GPU APIs.
async function mockRenderer(t, features = []) {
  const gpu = makeMockGpu(), { device, encoder } = gpu;
  const passes = [], pipelines = [], requests = [];
  Object.assign(device, {
    features: new Set(features), lost: new Promise(() => {}),
    addEventListener() {}, removeEventListener() {}, destroy() {},
    createRenderPipeline(desc) { pipelines.push(desc); return { desc }; },
    async createRenderPipelineAsync(desc) { return this.createRenderPipeline(desc); },
  });
  encoder.beginRenderPass = desc => {
    const pass = {
      desc, indexed: [], indirect: [],
      setViewport(...args) { this.viewport = args; }, setScissorRect(...args) { this.scissor = args; },
      setPipeline() {}, setBindGroup() {}, setVertexBuffer() {}, setIndexBuffer() {}, draw() {}, end() {},
      drawIndexed(...args) { this.indexed.push(args); }, drawIndexedIndirect(...args) { this.indirect.push(args); },
    };
    passes.push(pass);
    return pass;
  };
  const ctx = { configure() {}, unconfigure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) };
  const canvas = { width: 160, height: 100, getContext: type => type === 'webgpu' ? ctx : null };
  const prev = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  Object.defineProperty(globalThis, 'navigator', { configurable: true, value: { gpu: {
    getPreferredCanvasFormat: () => 'bgra8unorm',
    requestAdapter: async () => ({ features: device.features, requestDevice: async d => { requests.push(d); return device; } }),
  } } });
  t.after(() => { if (prev) Object.defineProperty(globalThis, 'navigator', prev); else delete globalThis.navigator; });
  const renderer = await new RT.WebGPURenderer({ canvas, dpr: 2 }).init();
  t.after(() => renderer.dispose());
  return { ...gpu, renderer, passes, pipelines, requests };
}

test('HDR filter and irradiance use the wrapper/backend target cache and release temporary resources', async t => {
  const { renderer, device, textures, buffers, dispatches } = await mockRenderer(t, ['indirect-first-instance']);
  const probe = new GpuHdrProbeSystem(device);
  const src = new RT.WebGLRenderTarget(24, 4, { format: 'rgba16float' });
  for (const owner of [renderer, renderer.impl]) {
    const atlas = probe.filterHdrAtlas(owner, src, 4);
    assert.deepEqual([atlas.width, atlas.height, atlas.format], [24, 12, 'rgba16float']);
    assert.ok(renderer.impl.targets.image(atlas.texture));
    assert.equal((await probe.measureHdrFaces(owner, src, 4)).length, 24);
    atlas.dispose();
  }
  assert.deepEqual(dispatches.map(d => d.label), ['gpu-pmrem-filter', 'gpu-irrad-reduce', 'gpu-pmrem-filter', 'gpu-irrad-reduce']);
  const raw = device.createTexture({ size: [24, 4], format: 'rgba16float' });
  const atlas = probe.filterHdrAtlas(device, raw, 4);
  assert.equal((await probe.measureHdrFaces(device, raw, 4)).length, 24);
  atlas.dispose(); raw.destroy();
  assert.throws(() => probe.filterHdrAtlas({}, src, 4), /WebGPU/);
  assert.throws(() => probe.filterHdrAtlas({ device: {} }, src, 4), /same live WebGPU device/);
  device.queue.submit = () => { throw new Error('submission failed'); };
  assert.throws(() => probe.filterHdrAtlas(renderer, src, 4), /submission failed/);
  await assert.rejects(probe.measureHdrFaces(renderer, src, 4), /submission failed/);
  src.dispose(); probe.dispose(); renderer.dispose();
  assert.ok(textures.every(item => item.destroyed));
  assert.ok(buffers.every(item => item.destroyed));
});

test('failed compute preserves the error, ends its pass and releases standalone submissions', () => {
  const { device, encoder } = makeMockGpu();
  const renderer = Object.assign(new RendererSettings(), { device });
  const prog = webgpuProgrammable(renderer, {}, 'rgba8unorm');
  const job = { wgsl: '@compute @workgroup_size(1) fn main() {}', bindings: {} };
  const error = new Error('dispatch failed'), begin = encoder.beginComputePass;
  let ended = 0;
  encoder.beginComputePass = () => ({ setPipeline() {}, dispatchWorkgroups() { throw error; }, end() { ended++; } });
  assert.throws(() => renderer.dispatchCompute(job), e => e === error);
  assert.equal(ended, 1);
  assert.equal(prog.commands.inSubmission, false);
  encoder.beginComputePass = () => { throw error; };
  assert.throws(() => renderer.dispatchCompute(job), e => e === error);
  assert.equal(prog.commands.inSubmission, false);
  encoder.beginComputePass = begin;
  renderer.dispatchCompute(job);
  assert.equal(prog.commands.inSubmission, false);
  renderer.beginFrame();
  renderer.dispatchCompute(job);
  encoder.beginComputePass = () => ({ setPipeline() { throw error; }, end() { throw new Error('cleanup failed'); } });
  assert.throws(() => renderer.dispatchCompute(job), e => e === error);
  assert.equal(prog.commands.inSubmission, true, 'the caller still owns the explicit frame');
  renderer.endFrame();
  assert.equal(prog.commands.inSubmission, false);
  prog.dispose();
});

for (const supported of [false, true]) test(`WebGPU indirect-first-instance ${supported ? 'supported' : 'unavailable'}: render packet offsets`, async t => {
  const features = supported ? ['indirect-first-instance'] : [];
  const { renderer, requests, passes } = await mockRenderer(t, features);
  assert.deepEqual(requests[0].requiredFeatures, features);
  assert.equal(renderer.capabilities.indirectFirstInstance, supported);
  const mesh = new RT.InstancedMesh(new RT.BoxGeometry(), new RT.MeshStandardMaterial(), 3);
  const words = new Uint32Array([0, 3, 2, 6, -1, 1]);
  mesh.setIndirect(new Float32Array(3 * 24), words.subarray(1));
  const scene = new RT.Scene().add(mesh), camera = makeCamera();
  renderer.render(scene, camera);
  if (supported) assert.equal(passes[0].indirect.length, 1);
  else {
    assert.deepEqual(passes[0].indexed, [[3, 2, 6, -1, 1]]);
    assert.equal(passes[0].indirect.length, 0);
  }
});

test('compileAsync warms WebGPU fixed, shadow and programmable pipelines before the first draw', async t => {
  const { renderer, pipelines, passes } = await mockRenderer(t, ['indirect-first-instance']);
  const mesh = new RT.Mesh(new RT.BoxGeometry(), new RT.MeshStandardMaterial());
  const light = new RT.DirectionalLight();
  mesh.castShadow = light.castShadow = true;
  const scene = new RT.Scene().add(mesh, light), camera = makeCamera();
  const shader = new RT.ShaderMaterial({ vertexEntryPoint: 'vs', fragmentEntryPoint: 'fs', wgsl: `
    @vertex fn vs(@location(0) position: vec3f) -> @builtin(position) vec4f { return vec4f(position,1.); }
    @fragment fn fs() -> @location(0) vec4f { return vec4f(1.); }` });
  scene.add(new RT.Mesh(new RT.BoxGeometry(), shader));
  const warmup = renderer.compileAsync(scene, camera);
  assert.ok(renderer.impl.pendingPipelines().length > 0);
  const [result] = await Promise.all([warmup, renderer.compileAsync(scene, camera)]);
  assert.ok(result instanceof Set);
  assert.deepEqual(renderer.impl.pendingPipelines(), []);
  const geometry = pipelines.filter(p => p.depthStencil), post = pipelines.filter(p => !p.depthStencil);
  assert.deepEqual(geometry.map(p => p.vertex.entryPoint).sort(), ['depth_mesh', 'surface_mesh', 'vs']);
  for (const p of geometry.filter(p => p.fragment.targets.length)) {
    assert.equal(p.multisample.count, 4);
    assert.deepEqual(p.fragment.targets.map(t => t.format), ['rgba16float', 'rgba16float']);
  }
  assert.deepEqual(post.map(p => p.fragment.entryPoint).sort(),
    ['aoHorizontal', 'aoVertical', 'bright', 'composite', 'horizontal', 'occlusion', 'vertical']);
  assert.equal(passes.length, 0);
  renderer.render(scene, camera);
  assert.equal(pipelines.length, geometry.length + post.length, 'the first draw reuses all warmed variants');
  scene.remove(scene.children[2]);
  await renderer.compileAsync(scene, camera);
  const postCount = pipelines.length;
  assert.ok(pipelines.some(p => p.fragment.entryPoint === 'fsAO'));
  renderer.render(scene, camera);
  assert.equal(pipelines.length, postCount, 'fixed-only HDR and post variants are also warmed');
});

test('LOD selection is visible on the first frame and on both distance transitions', () => {
  const near = new RT.Mesh(new RT.BoxGeometry(), new RT.MeshBasicMaterial());
  const far = new RT.Mesh(near.geometry, near.material);
  const scene = new RT.Scene().add(new RT.LOD().addLevel(near, 0).addLevel(far, 10));
  const camera = new RT.PerspectiveCamera();
  for (const [z, expected] of [[2, near], [20, far], [2, near]]) {
    camera.position.z = z;
    const { opaque } = frameFor(scene, camera, false);
    assert.equal(opaque.length, 1);
    assert.equal(opaque[0], expected);
  }
});

test('grouped transparent draws sort with regular draws without losing offscreen shadow casters', () => {
  const renderer = new RendererSettings({ frustumCulling: true }), camera = new RT.PerspectiveCamera();
  const alpha = new RT.MeshBasicMaterial({ transparent: true });
  const geo = new RT.BoxGeometry(); geo.clearGroups(); geo.addGroup(0, 3, 0);
  const far = new RT.Mesh(geo, [alpha]), near = new RT.Mesh(new RT.BoxGeometry(), alpha);
  const caster = new RT.Mesh(near.geometry, new RT.MeshStandardMaterial()), light = new RT.DirectionalLight();
  far.position.z = -15; near.position.z = -3; caster.position.x = 100;
  caster.castShadow = light.castShadow = far.castShadow = true;
  const scene = new RT.Scene().add(near, far, caster, light);
  const f = frameFor(scene, camera, true, -1, renderer, true);
  prepareGroups(f, renderer, scene, camera); finishFrame(f, renderer);
  assert.equal(f.transparent[0].sourceObject?.id, far.id);
  assert.equal(f.transparent[1], near);
  assert.equal(f.casters.length, 2);
  assert.ok(f.casters.includes(caster) && f.casters.includes(f.transparent[0]));
  assert.ok(!f.all.includes(caster));
});

test('WebGPU main passes apply DPR, lower-left viewport/scissor and target mip dimensions', async t => {
  const { renderer, passes } = await mockRenderer(t, ['indirect-first-instance']);
  const scene = new RT.Scene().add(new RT.Mesh(new RT.BoxGeometry(), new RT.MeshBasicMaterial({ transparent: true })));
  const camera = makeCamera();
  renderer.setSize(100, 60, false);
  assert.deepEqual(renderer.getViewport().toArray(), [0, 0, 100, 60]);
  renderer.setViewport(2, 3, 20, 15).setScissor(5, 4, 10, 9).setScissorTest(true);
  renderer.render(scene, camera);
  for (const pass of passes.slice(0, 2)) {
    assert.deepEqual(pass.viewport, [4, 84, 40, 30, 0, 1]);
    assert.deepEqual(pass.scissor, [10, 94, 20, 18]);
  }
  const rt = new RT.WebGLRenderTarget(64, 64);
  renderer.setRenderTarget(rt, 0, 1);
  renderer.render(scene, camera);
  assert.deepEqual(passes.at(-1).viewport, [2, 14, 20, 15, 0, 1]);
  assert.deepEqual(passes.at(-1).scissor, [5, 19, 10, 9]);
  renderer.setScissorTest(false);
  renderer.render(scene, camera);
  assert.equal(passes.at(-1).scissor, undefined);
  rt.dispose();
});

function mockWebGLCanvas() {
  const calls = { programs: 0, scissorTest: false };
  const gl = new Proxy({
    getExtension: () => null, getParameter: () => 1, isContextLost: () => false,
    getShaderParameter: () => true, getProgramParameter: (_, key) => key === gl.LINK_STATUS ? true : 0,
    createProgram() { calls.programs++; return {}; },
    checkFramebufferStatus: () => gl.FRAMEBUFFER_COMPLETE,
    viewport(...rect) { calls.viewport = rect; }, scissor(...rect) { calls.scissor = rect; },
    enable(key) { if (key === gl.SCISSOR_TEST) calls.scissorTest = true; },
    disable(key) { if (key === gl.SCISSOR_TEST) calls.scissorTest = false; },
    readPixels(_x, _y, _w, _h, _format, _type, data) { data.set([1, -2, 0.5, 0]); },
  }, {
    get(target, key) {
      if (key in target) return target[key];
      if (/^[A-Z_0-9]+$/.test(key)) return key;
      return key.startsWith('create') ? () => ({}) : () => {};
    },
  });
  const canvas = { width: 160, height: 100, getContext: () => gl, addEventListener() {}, removeEventListener() {} };
  return { canvas, calls };
}

test('WebGL2 fallback compiles material programs and honors wrapper and target viewport/scissor state', async t => {
  const { canvas, calls } = mockWebGLCanvas();
  const renderer = new RT.WebGPURenderer({ canvas, backend: 'webgl2', dpr: 2 });
  t.after(() => renderer.dispose());
  const camera = makeCamera(), material = new RT.ShaderMaterial({
    vertexShader: 'void main(){ gl_Position=vec4(position,1.); }', fragmentShader: 'void main(){ gl_FragColor=vec4(1.); }',
  });
  const scene = new RT.Scene().add(new RT.Mesh(new RT.BoxGeometry(), material));
  await renderer.compileAsync(scene, camera);
  assert.equal(calls.programs, 3, 'fixed, shadow and shader program linked');
  renderer.setViewport(1, 2, 30, 20).setScissor(2, 3, 20, 15).setScissorTest(true);
  renderer.render(scene, camera);
  assert.equal(calls.programs, 3);
  assert.deepEqual(calls.viewport, [2, 4, 60, 40]);
  assert.deepEqual(calls.scissor, [4, 6, 40, 30]);
  assert.equal(calls.scissorTest, true);
  const rt = new RT.WebGLRenderTarget(64, 64);
  rt.viewport.set(4, 6, 20, 18); rt.scissor.set(8, 10, 16, 14); rt.scissorTest = true;
  renderer.setScissorTest(false).setRenderTarget(rt, 0, 1);
  renderer.render(scene, camera);
  assert.deepEqual(calls.viewport, [2, 3, 10, 9]);
  assert.deepEqual(calls.scissor, [4, 5, 8, 7]);
  assert.equal(calls.scissorTest, true);
  renderer.setRenderTarget(null); renderer.render(scene, camera);
  assert.equal(calls.scissorTest, false);
  rt.dispose();
});

test('half float readback without Float16Array preserves binary16 words on GL and decodes them on WebGPU', async t => {
  const prev = Object.getOwnPropertyDescriptor(globalThis, 'Float16Array');
  Object.defineProperty(globalThis, 'Float16Array', { configurable: true, value: undefined });
  t.after(() => { if (prev) Object.defineProperty(globalThis, 'Float16Array', prev); else delete globalThis.Float16Array; });
  const { renderer, encoder } = await mockRenderer(t);
  const gl = new RT.WebGL2Renderer(mockWebGLCanvas());
  t.after(() => gl.dispose());
  const rt = new RT.WebGLRenderTarget(1, 1, { format: 'rgba16float' });
  const half = gl.readRenderTargetPixels(rt, 0, 0, 1, 1);
  assert.deepEqual(half, new Uint16Array([0x3c00, 0xc000, 0x3800, 0]));
  encoder.copyTextureToBuffer = (_, { buffer }) => new Uint16Array(buffer.getMappedRange()).set(half);
  const out = await renderer.readRenderTargetPixelsAsync(rt, 0, 0, 1, 1, new Float32Array(4));
  assert.deepEqual(out, new Float32Array([1, -2, 0.5, 0]));
  rt.dispose();
});

test('WebGPU zero-to-one near plane rejects objects between the eye and near plane', () => {
  const camera = new RT.PerspectiveCamera(60, 1, 1, 100);
  for (const clip of ['zero-to-one', 'negative-one-to-one']) {
    camera.depthClip = clip; camera.updateProjectionMatrix();
    const planes = extractFrustumPlanes(camera);
    assert.equal(cullSphereCPU(planes, 0, 0, -0.75, 0.01), false);
    assert.equal(cullSphereCPU(planes, 0, 0, -1.25, 0.01), true);
  }
});

// Fresh module graphs: importing the root in this test file must not mask missing initialization.
for (const [name, file, check] of [
  ['AnimationClip', 'scene.impl', `const clip = AnimationClip.parse({ name:'clip', fps:2,
    tracks:[{ name:'.amount', type:'number', times:[0, 4], values:[0, 1] }] });
    assert.equal(clip.duration, 2); assert.ok(clip.clone().validate()); assert.equal(clip.toJSON().name, 'clip');`],
  ['Texture', 'render_targets', `const texture = new Texture({src:'photo'});
    assert.ok(texture.source instanceof Texture.Source); assert.equal(texture.source.toJSON().url, 'photo');`],
  ['MaterialLoader', 'three_loaders', `const ctor = MaterialLoader.MaterialRegistry.MeshPhongMaterial;
    assert.equal(typeof ctor, 'function'); assert.ok(new MaterialLoader().parse({type:'MeshPhongMaterial'}) instanceof ctor);`],
  ['CubeCamera', 'render_targets', `const rig = new CubeCamera(.1, 10, {});
    assert.equal(rig.children.length, 6); assert.ok(rig.children.every(c => c.isPerspectiveCamera && c.parent === rig));`],
]) test(`${name} works when imported directly without shim side effects`, () => {
  execFileSync(process.execPath, ['--input-type=module', '-e', `import assert from 'node:assert/strict';
    import { ${name} } from './src/${file}.mjs'; ${check}`], { cwd: new URL('../', import.meta.url), stdio: 'pipe' });
});

function makeCamera() {
  const cam = new RT.PerspectiveCamera(60, 16 / 9, 0.5, 500);
  cam.position.set(0, 10, 40);
  cam.lookAt(0, 0, 0);
  cam.updateMatrixWorld(true);
  cam.updateProjectionMatrix();
  return cam;
}

test('three-rattle/gpu-cull: frustum extraction, CPU/LOD parity, and GPUCuller dispatch + zero-leak dispose', () => {
  const cam = makeCamera();
  const planes = extractFrustumPlanes(cam);
  assert.equal(planes.length, 24);
  assert.equal(cullSphereCPU(planes, 0, 0, 0, 2), true);
  assert.equal(cullSphereCPU(planes, 0, 0, 100, 2), false);

  const spheres = new Float32Array([0, 0, 0, 2, 0, 0, -200, 2, 0, 0, 200, 2]);
  const split = cullSplitLodCPU(planes, cam.position, spheres, { lodSplitDistSq: 5000, maxDistSq: 100000 });
  assert.deepEqual(split.near, [0]);
  assert.deepEqual(split.far, [1]);

  const { device, encoder, buffers, dispatches } = makeMockGpu();
  const culler = new GPUCuller(device, 64);
  assert.equal(culler.enabled, true);
  culler.setSlot(0, 0, 0, 0, 2, 1, CULL_FLAG_FRUSTUM);
  const indirectBuf = device.createBuffer({ size: 20 * 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT });
  assert.equal(culler.dispatchIndirectCull(encoder, cam, indirectBuf, 1), true);
  assert.ok(dispatches.length >= 1);
  culler.dispose();
  indirectBuf.destroy();
  assert.ok(buffers.every(b => b.destroyed));
});

test('three-rattle/hiz: mip dimensions, WGSL generators, and HiZOcclusionSystem pyramid build + cull', () => {
  const dims = computeHiZMipDims(1920, 1080);
  assert.equal(dims.width, 512);
  assert.equal(dims.height, 256);
  assert.equal(dims.mipCount, 10);
  assert.match(hizMip0WGSL(4), /texture_depth_multisampled_2d/);
  assert.match(hizMip0QuadWGSL(1), /texture_depth_2d/);

  const { device, encoder, buffers, textures, dispatches } = makeMockGpu();
  const hiz = new HiZOcclusionSystem(device);
  assert.equal(hiz.enabled, true);
  const cam = makeCamera();
  const depthView = { fake: 'depth' };
  assert.equal(hiz.build(encoder, depthView, 1280, 720, 1, cam), true);
  assert.ok(dispatches.length >= 2);
  const boundsBuf = device.createBuffer({ size: 32 * 8, usage: GPUBufferUsage.STORAGE });
  const indirectBuf = device.createBuffer({ size: 20 * 8, usage: GPUBufferUsage.STORAGE });
  assert.equal(hiz.dispatchCull(encoder, cam, boundsBuf, indirectBuf, 4), true);
  hiz.dispose();
  boundsBuf.destroy();
  indirectBuf.destroy();
  assert.ok(buffers.every(b => b.destroyed));
  assert.ok(textures.every(t => t.destroyed));
});

test('three-rattle/clustered-lighting: 3456-cluster Forward+ lights & projected OBB decals', () => {
  assert.equal(CLUSTER_COUNT, 3456);
  assert.match(CLUSTER_ASSIGN_WGSL, /@compute/);
  assert.match(CLUSTERED_PASS_WGSL, /evalClusteredLights|clusterLights/);

  const decal = makeProjectedDecal({ x: 5, y: 2, z: -3, radius: 4, depth: 2, heat: 0.8 });
  assert.equal(decal.invMat.length, 16);
  assert.ok(decal.boundRadius >= 4);

  const { device, encoder, buffers, dispatches } = makeMockGpu();
  const sys = new ClusteredForwardSystem(device);
  assert.equal(sys.enabled, true);
  assert.equal(sys.setLights([{ x: 0, y: 2, z: 0, radius: 12, r: 1, g: 0.5, b: 0.2, intensity: 3 }]), 1);
  assert.equal(sys.setDecals([decal]), 1);
  assert.equal(sys.dispatch(encoder, makeCamera()), true);
  assert.equal(dispatches.length, 1);
  sys.dispose();
  assert.ok(buffers.every(b => b.destroyed));
});

test('three-rattle/world-sdf: heightfield + obstacle SDF bake, crater carving, CPU sample, and GPU GI bounce dispatch', () => {
  assert.match(SDF_COMMON_WGSL, /worldSdfSample/);
  const heights = new Float32Array(16 * 16);
  const sdf = bakeWorldSdf(
    { width: 16, height: 16, heights },
    [{ kind: 'sphere', x: 80, y: 80, z: 10, r: 12 }],
    { nx: 16, ny: 16, nz: 8, cellSize: 10 },
  );
  assert.equal(sdf.data.length, 16 * 16 * 8);
  const insideSphere = sampleWorldSdfCPU(sdf, 80, 80, 10);
  const highAbove = sampleWorldSdfCPU(sdf, 80, 80, 120);
  assert.ok(insideSphere < 0, `Expected negative SDF inside obstacle, got ${insideSphere}`);
  assert.ok(highAbove > 50, `Expected positive SDF high above terrain, got ${highAbove}`);

  const beforeCarve = sampleWorldSdfCPU(sdf, 40, 40, 0);
  patchWorldSdfCrater(sdf, 40, 40, 0, 15);
  const afterCarve = sampleWorldSdfCPU(sdf, 40, 40, 0);
  assert.ok(afterCarve > beforeCarve, 'Crater CSG carve should increase distance at crater center');

  const { device, encoder, buffers, textures, dispatches } = makeMockGpu();
  const sys = new WorldSdfLighting(device, { nx: 16, ny: 16, nz: 8, giNx: 8, giNy: 8, giNz: 4 });
  assert.equal(sys.enabled, true);
  sys.setSdf(sdf);
  assert.equal(sys.dispatch(encoder, { sunDir: [0.3, 0.4, 0.85] }), true);
  assert.equal(dispatches.length, 1);
  sys.dispose();
  assert.ok(buffers.every(b => b.destroyed));
  assert.ok(textures.every(t => t.destroyed));
});

test('three-rattle/smoke-ns: 3D Navier-Stokes solver shaders, zero-G helical mode, blast light & zero-leak dispose', () => {
  const shaders = buildSmokeShaders({ nx: 16, ny: 16, nz: 16 });
  assert.ok(shaders.inject && shaders.curl && shaders.advect && shaders.divergence && shaders.jacobi && shaders.project);
  assert.match(shaders.inject, /zeroG/);
  assert.match(SMOKE_RAYMARCH_WGSL, /@fragment/);
  assert.match(SMOKE_RAYMARCH_WGSL, /blastPosRad/);

  const { device, encoder, buffers, textures, dispatches } = makeMockGpu();
  const plume = new NavierStokesSmokePlume(device, { nx: 16, ny: 16, nz: 16, jacobiIters: 4 });
  assert.equal(plume.enabled, true);
  assert.equal(plume.step(encoder, { dt: 0.016, source: [0, 0, 0], intensity: 1.0, buoyancy: 0.0 }), true);
  // inject + curl + advect + div + 4 jacobi + project = 9 compute passes
  assert.equal(dispatches.length, 9);
  const drawPass = { setPipeline() {}, setBindGroup() {}, draw() {} };
  assert.equal(plume.draw(drawPass, makeCamera(), {
    blastLight: { x: 4, y: 2, z: 6, radius: 30, r: 1, g: 0.5, b: 0.1, intensity: 2.0 },
  }), true);
  plume.dispose();
  assert.ok(buffers.every(b => b.destroyed));
  assert.ok(textures.every(t => t.destroyed));
});

test('three-rattle/meshlet-gpu, gpu-pmrem, gpu-skin-particles, weather-gpu, and spatial-upscale', () => {
  // 1. Meshlet GPU cluster builder & engine
  const geo = new RT.SphereGeometry(5, 24, 16);
  const { clusters } = buildMeshletClusters(geo, { maxTris: 64 });
  assert.ok(clusters.length >= 2);
  const packed = packClusterMetaBuffer(clusters);
  assert.equal(packed.byteLength, clusters.length * CLUSTER_META_BYTES);

  const { device, encoder, buffers, textures, dispatches } = makeMockGpu();
  const cam = makeCamera();
  const meshletGpu = new VgmMeshletEngine(device, { maxClusters: 128, maxInstances: 4 });
  assert.equal(meshletGpu.enabled, true);
  const idMat = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
  assert.equal(meshletGpu.uploadClusters(clusters, idMat), true);
  assert.equal(meshletGpu.dispatchCull(encoder, cam), true);
  meshletGpu.dispose();

  // 2. GPU HDR Probe System
  assert.match(GPU_PMREM_WGSL, /@compute/);
  assert.match(GPU_IRRADIANCE_WGSL, /@compute/);
  const hdrProbe = new GpuHdrProbeSystem(device);
  assert.equal(hdrProbe.enabled, true);
  hdrProbe.dispose();

  // 3. GPU Skin Blender & Compute Particles
  assert.match(GPU_SKIN_BLEND_WGSL, /nlerpQuat/);
  assert.match(GPU_PARTICLE_SIM_WGSL, /@compute/);
  const skin = new GpuSkinBlender(device, { maxInstances: 8, maxBones: 8 });
  skin.uploadSkeleton(new Int32Array([-1, 0]), new Float32Array(32));
  assert.equal(skin.dispatch(encoder, {
    instanceCount: 1, boneCount: 2,
    poseA: new Float32Array(16), poseB: new Float32Array(16), weights: new Float32Array([0.5]),
  }), true);
  skin.dispose();

  const parts = new GpuComputeParticles(device, { capacity: 128 });
  parts.emit({ x: 0, y: 1, z: 0, vx: 1, vy: 2, vz: 3, life: 2 });
  assert.equal(parts.step(encoder, 0.016), true);
  parts.dispose();

  // 4. GPU Weather Field
  assert.match(WEATHER_SIM_WGSL, /@compute/);
  assert.match(WEATHER_CULL_WGSL, /@compute/);
  const pts = createSeededWeatherParticles(64, 100, 100, 50);
  assert.equal(pts.length, 64 * 8);
  const weather = new GPUWeatherField(device, { count: 64 });
  assert.equal(weather.dispatch(encoder, cam, { dt: 0.016, mode: 1, power: 0.8 }), true);
  weather.dispose();

  // 5. Spatial Upscaler (WGSL + GLSL: EASU, RCAS, Lanczos-3)
  for (const pass of ['easu', 'rcas', 'lanczos']) {
    assert.match(spatialShader('wgsl', pass), /fn filterPixel/);
    assert.match(spatialShader('glsl', pass), /vec3 filterPixel/);
    assert.match(spatialFragment(pass), /gl_FragColor/);
  }

  assert.ok(dispatches.length >= 4);
  assert.ok(buffers.every(b => b.destroyed), 'All GPU buffers must be destroyed');
  assert.ok(textures.every(t => t.destroyed), 'All GPU textures must be destroyed');
});
