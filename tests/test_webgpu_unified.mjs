import test from 'node:test';
import assert from 'node:assert/strict';
import * as T from 'three-rattle';
import { MeshStandardNodeMaterial } from '../src/three_tsl.mjs';
import { GPUCuller } from 'three-rattle/gpu-cull';
import { HiZOcclusionSystem } from 'three-rattle/hiz';
import { ClusteredForwardSystem } from 'three-rattle/clustered-lighting';
import { WebGpuLightingCompute } from '../src/webgpu_lighting_compute.mjs';
import { WebGpuVolumetricFog } from '../src/webgpu_volumetrics.mjs';

// Keep the real renderer, shaders, resource caches and composer. Substitute only the device.
async function webgpu(t, options = {}) {
  const passes = [], textures = [], buffers = [], pipelines = [], submits = [];
  class Buffer {
    constructor(desc) { Object.assign(this, desc); this.bytes = new Uint8Array(desc.size); buffers.push(this); }
    destroy() { assert.ok(!this.destroyed); this.destroyed = true; }
    getMappedRange() { return this.bytes.buffer; }
    unmap() {}
  }
  const device = {
    features: new Set(), limits: { minUniformBufferOffsetAlignment: 256, maxDynamicUniformBuffersPerPipelineLayout: 8 },
    lost: new Promise(() => {}), addEventListener() {}, removeEventListener() {}, destroy() {},
    createShaderModule: desc => ({ ...desc, async getCompilationInfo() { return { messages: [] }; } }),
    createSampler: d => ({ ...d }), createBindGroupLayout: d => d, createPipelineLayout: d => d,
    createBindGroup: d => ({ ...d, entries: d.entries.map(({binding, resource}) => ({binding, resource:resource?.buffer ? {...resource} : resource})) }),
    createBuffer: d => new Buffer(d), createComputePipeline: d => d,
    createRenderPipeline(d) { pipelines.push(d); return d; },
    async createRenderPipelineAsync(d) { return this.createRenderPipeline(d); },
    createTexture(desc) {
      const texture = { ...desc, createView: () => ({ texture }), destroy() { assert.ok(!this.destroyed); this.destroyed = true; } };
      textures.push(texture); return texture;
    },
    createCommandEncoder() {
      let open = false;
      function begin(desc) {
        assert.equal(open, false, 'passes cannot overlap'); open = true;
        const pass = { desc, encoder, pipes: [], groups: [], draws: [],
          setViewport() {}, setScissorRect() {}, setVertexBuffer() {}, setIndexBuffer() {},
          setPipeline(pipe) {
            pass.pipes.push(pipe);
            if (!desc.colorAttachments) return;
            assert.deepEqual(pipe.fragment.targets.map(t => t.format), desc.colorAttachments.map(a => a.view.texture.format));
            for (const a of desc.colorAttachments) assert.equal(pipe.multisample?.count ?? 1, a.view.texture.sampleCount ?? 1);
            assert.equal(pipe.depthStencil?.format, desc.depthStencilAttachment?.view.texture.format);
          },
          setBindGroup(i, group, offsets) { pass.groups.push({ i, group, offsets:offsets?.slice(), pipeline:pass.pipes.at(-1) }); },
          draw(...args) { pass.draws.push(args); }, drawIndexed(...args) { pass.draws.push(args); },
          drawIndexedIndirect(...args) { pass.draws.push(args); }, dispatchWorkgroups(...args) { pass.draws.push(args); },
          end() { assert.ok(open); open = false; },
        };
        passes.push(pass); return pass;
      }
      const encoder = { beginRenderPass: begin, beginComputePass: begin, copyBufferToBuffer() {}, copyTextureToTexture() {},
        finish() { assert.equal(open, false); return encoder; } };
      return encoder;
    },
    queue: { submit(list) { submits.push(...list); }, writeTexture() {},
      writeBuffer(buf, at, src, offset = 0, count = src.length - offset) {
        const size = src.BYTES_PER_ELEMENT;
        buf.bytes.set(new Uint8Array(src.buffer, src.byteOffset + offset * size, count * size), at);
      } },
  };
  const swap = { format: 'bgra8unorm', createView: () => ({ texture: swap }) };
  const ctx = { configure() {}, unconfigure() {}, getCurrentTexture: () => swap };
  const canvas = { width: 320, height: 200, getContext: () => ctx };
  const gpu = { getPreferredCanvasFormat: () => swap.format,
    requestAdapter: async () => ({ features: device.features, requestDevice: async () => device }) };
  for (const [key, value] of Object.entries({ navigator: { gpu }, GPUBuffer: Buffer,
    GPUBufferUsage: { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256 },
    GPUTextureUsage: { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 },
    GPUShaderStage: { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 }, GPUMapMode: { READ: 1 } })) {
    const prev = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, { configurable: true, value });
    t.after(() => { if (prev) Object.defineProperty(globalThis, key, prev); else delete globalThis[key]; });
  }
  const renderer = await new T.WebGPURenderer({ canvas, shadows: false, ...options }).init();
  t.after(() => renderer.dispose());
  return { renderer, device, passes, textures, buffers, pipelines, submits };
}

test('FrameGraph orders resource producers first and aliases only disjoint transient lifetimes across frames', () => {
  const graph = new T.FrameGraph(), renderer = { current:null, setRenderTarget(v) { this.current = v; } };
  const desc = { width:64, height:32, format:'rgba16float', samples:4, depth:true };
  const seen = new Set();
  for (let frame = 0; frame < 2; frame++) {
    const sequence = [], bound = {};
    graph.beginFrame(renderer);
    for (const name of ['scene','blur','composite','flat']) graph.declareTarget(name, name === 'flat' ? {...desc, depth:false} : desc);
    const add = (name, inputs) => graph.addPass({ name, inputs, outputs:[name], target:name, execute(r) {
      sequence.push(name); bound[name] = graph.getTarget(name); seen.add(bound[name]);
      assert.equal(r.current, bound[name]); assert.ok(bound[name].isRenderTarget);
      for (const input of inputs) assert.notEqual(graph.getTarget(input), r.current);
    } });
    add('flat',['composite']); add('composite',['blur']); add('blur',['scene']); add('scene',[]);
    graph.run().endFrame();
    assert.deepEqual(sequence, ['scene','blur','composite','flat']);
    assert.equal(bound.scene, bound.composite); assert.notEqual(bound.flat, bound.blur);
    assert.equal(bound.flat.depthBuffer, false); assert.equal(bound.flat.depth, 1);
    assert.equal(seen.size, 3, 'physical targets survive endFrame');
  }
  graph.dispose(); graph.dispose();
  assert.ok([...seen].every(rt => rt.isDisposed && rt.texture.isDisposed));
});

test('FrameGraph rejects cyclic, missing or ambiguous dependencies before executing any work', () => {
  const graph = new T.FrameGraph(), renderer = { autoClear:true };
  for (const [edges, message] of [ [[['a','b'],['b','a']], /cycl/i], [[['missing','a']], /missing/i],
    [[[null,'a'],[null,'a']], /multiple|duplicate/i] ]) {
    graph.beginFrame(renderer);
    for (const [input, output] of edges) graph.addPass({ inputs:input ? [input] : [], outputs:[output], execute() { assert.fail(); } });
    assert.throws(() => graph.run(), message); assert.equal(renderer.autoClear, true);
    graph.endFrame();
  }
  assert.throws(() => graph.getTarget('missing'), /missing/);
  graph.dispose();
});

test('FrameGraph preserves repeated legacy passes and releases obsolete descriptors on resize', () => {
  const renderer = { setRenderTarget() {} }, graph = new T.FrameGraph();
  let calls = 0;
  const pass = { target:'tmp', execute() { calls++; } };
  graph.beginFrame(renderer).declareTarget('tmp',{ width:16, height:16 }).addPass(pass).addPass(pass).run();
  const original = graph.getTarget('tmp'); graph.endFrame();
  assert.equal(calls, 2);
  graph.beginFrame(renderer).declareTarget('tmp',{ width:32, height:16 }).addPass(pass).run();
  assert.equal(graph.getTarget('tmp').width, 32); graph.endFrame(); assert.equal(original.isDisposed, true);
  graph.dispose();
});

function mixedScene() {
  const geometry = new T.PlaneGeometry(), scene = new T.Scene();
  scene.add(new T.Mesh(geometry, new T.MeshStandardMaterial()), new T.Mesh(geometry, new MeshStandardNodeMaterial()),
    new T.Mesh(geometry, new T.ShaderMaterial({ name: 'custom',
      vertexShader: 'void main(){ gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }',
      fragmentShader: 'void main(){ gl_FragColor=vec4(1.); }',
      wgsl: `@group(0) @binding(0) var<uniform> mvp:mat4x4f;
        @vertex fn vs(@location(0) position:vec3f)->@builtin(position) vec4f {return mvp*vec4f(position,1.);}
        @fragment fn fs()->@location(0) vec4f {return vec4f(1.);}` })),
    new T.Line(geometry, new T.LineBasicMaterial()), new T.Points(geometry, new T.PointsMaterial()),
    new T.Sprite(new T.SpriteMaterial()));
  return scene;
}

test('mixed WebGPU draws share HDR, MSAA and depth; precompilation and direct passes use matching pipelines', async t => {
  const { renderer, passes, pipelines } = await webgpu(t, { fxaa: true, toneMapping: 'agx' });
  const scene = mixedScene(), camera = new T.PerspectiveCamera();
  renderer.setClearColor(0x123456);
  await renderer.compileAsync(scene, camera);
  const compiled = pipelines.length;
  const stats = renderer.render(scene, camera);
  assert.equal(stats.drawCalls, 6); assert.ok(stats.bloom && stats.ssao && stats.fxaa);
  assert.equal(pipelines.length, compiled, 'no pipeline misses after warmup');
  const first = passes[0], depth = first.desc.depthStencilAttachment.view;
  assert.equal(first.desc.label, 'Opaque | HDR');
  assert.equal(first.desc.colorAttachments.length, 2);
  const geometry = passes.filter(p => p.desc.depthStencilAttachment);
  assert.equal(geometry.flatMap(p => p.draws).length, 6);
  for (const pass of geometry) {
    assert.equal(pass.desc.depthStencilAttachment.view, depth);
    assert.equal(pass.desc.colorAttachments[0].view, first.desc.colorAttachments[0].view);
    assert.equal(pass.desc.colorAttachments[0].view.texture.format, 'rgba16float');
    assert.equal(pass.desc.colorAttachments[0].view.texture.sampleCount, 4);
  }
  assert.ok(geometry.at(-1).desc.colorAttachments[0].resolveTarget);
  assert.deepEqual(passes.slice(-8).map(p => p.desc.label), ['occlusion','aoHorizontal','aoVertical','bright','horizontal','vertical','composite','fxaa']);
  assert.equal(pipelines.find(p => p.label === 'custom').fragment.targets[1].writeMask, 0);
  const target = new T.RenderTarget(32, 32);
  renderer.setRenderTarget(target); passes.length = 0;
  assert.equal(renderer.render(scene, camera).bloom, false);
  assert.equal(passes.length, 1); assert.equal(passes[0].draws.length, 6);
  assert.equal(passes[0].desc.colorAttachments[0].view.texture.format, 'rgba8unorm');
  renderer.setRenderTarget(null).beginFrame(); passes.length = 0;
  renderer.render(scene, camera); renderer.endFrame();
  assert.equal(passes.length, 1); assert.equal(passes[0].desc.colorAttachments[0].view.texture.format, 'bgra8unorm');
  assert.equal(pipelines.filter(p => p.label === 'custom').length, 3);
  target.dispose();
});

for (const reversedDepthBuffer of [false, true]) test(`WebGPU reversedDepthBuffer=${reversedDepthBuffer}: fixed and programmable clip-space, depth and SSAO agree`, async t => {
  const { renderer, passes } = await webgpu(t, reversedDepthBuffer ? { reversedDepthBuffer } : {});
  const scene = mixedScene(), near = reversedDepthBuffer ? 1 : 0, far = 1 - near;
  for (const camera of [new T.PerspectiveCamera(55, 1, .125, 1e9), new T.PerspectiveCamera(55, 1, .125, Infinity),
    new T.OrthographicCamera(-1, 1, 1, -1, .125, 100)]) {
    camera.depthClip = camera.far === Infinity ? 'zero-to-one' : 'negative-one-to-one'; camera.updateProjectionMatrix();
    const original = camera.projectionMatrix.clone();
    passes.length = 0; renderer.render(scene, camera);
    const pass = passes[0], depth = pass.desc.depthStencilAttachment;
    assert.equal(depth.depthClearValue, far);
    if (reversedDepthBuffer) assert.equal(depth.view.texture.format, 'depth32float');
    for (const p of pass.pipes) assert.equal(p.depthStencil.depthCompare, reversedDepthBuffer ? 'greater-equal' : 'less-equal');
    const firstMatrix = ({ group, offsets }) => {
      const { buffer, offset = 0 } = group.entries[0].resource;
      return new Float32Array(buffer.bytes.buffer, offset + (offsets?.[0] ?? 0), 16);
    };
    const globals = pass.groups.filter(g => g.i === 0);
    // The custom shader has only one binding: the renderer-provided MVP matrix.
    const custom = globals.find(g => g.pipeline?.label === 'custom');
    for (const m of [firstMatrix(globals[0]), firstMatrix(custom)]) {
      const z = d => (m[14] - d * m[10]) / (m[15] - d * m[11]);
      assert.ok(Math.abs(z(camera.near) - near) < 1e-6);
      assert.ok(Math.abs(z(Number.isFinite(camera.far) ? camera.far : 1e20) - far) < 1e-6);
    }
    const ao = passes.find(p => p.desc.label === 'occlusion');
    assert.equal(ao.groups[0].group.entries[0].resource, depth.view);
    const params = new Float32Array(ao.groups[0].group.entries[1].resource.buffer.bytes.buffer);
    const matrix = firstMatrix(globals[0]);
    assert.deepEqual(Array.from(params.slice(4)), [matrix[10],matrix[11],matrix[14],matrix[15]]);
    assert.deepEqual(camera.projectionMatrix.elements, original.elements, 'camera untouched');
  }
  const target = new T.RenderTarget(32, 32, { samples: 4, depthTexture: new T.DepthTexture(32, 32) });
  renderer.setRenderTarget(target); passes.length = 0; renderer.render(scene, new T.PerspectiveCamera());
  assert.ok(passes.every(p => p.desc.depthStencilAttachment.depthClearValue === far));
  assert.match(passes.at(-1).pipes[0].fragment.module.code, reversedDepthBuffer ? /return max\(/ : /return min\(/);
  target.dispose();
});

test('composer compute bloom dispatches on the scene encoder, feeds composite, reuses and retires its allocation', async t => {
  const { renderer, passes, textures, buffers, submits } = await webgpu(t);
  const composer = new T.EffectComposer(renderer, { computeBloom:true });
  const camera = new T.PerspectiveCamera(), scene = mixedScene();
  const pyramid = () => textures.filter(tex => tex.label?.startsWith('rt-bloom-') && !tex.destroyed);
  composer.render(scene, camera);
  assert.deepEqual(passes.slice(-7).map(p => p.desc.label),
    ['rt-bloom-bright','rt-bloom-d1','rt-bloom-d2','rt-bloom-u1','rt-bloom-u2','rt-bloom-u3','composite']);
  assert.equal(submits.length, 1); assert.ok(passes.every(p => p.encoder === submits[0]));
  assert.equal(passes.at(-1).groups[0].group.entries[2].resource.texture.label, 'rt-bloom-a1');
  const allocated = pyramid(); assert.equal(allocated.length, 5);
  composer.computeBloom = { streak:true }; composer.render(scene, camera);
  assert.ok(passes.some(p => p.desc.label === 'rt-bloom-streak'));
  assert.ok(passes.at(-1).groups[0].group.entries.some(b => b.resource?.texture?.label === 'rt-bloom-streak'));
  assert.deepEqual(pyramid(), allocated);
  composer.setSize(640, 360); assert.ok(allocated.every(tex => tex.destroyed));
  composer.render(scene, camera); assert.equal(pyramid().length, 5);
  composer.dispose(); assert.ok(textures.every(tex => tex.destroyed)); assert.ok(buffers.every(buf => buf.destroyed));
});

test('compute bloom falls back to the fragment blur when compute is unavailable', async t => {
  const { renderer, device, passes } = await webgpu(t, { computeBloom:true });
  delete device.createComputePipeline;
  assert.ok(renderer.render(mixedScene(), new T.PerspectiveCamera()).bloom);
  assert.deepEqual(passes.slice(-4).map(p => p.desc.label), ['bright','horizontal','vertical','composite']);
});

test('compute plugins share the renderer encoder, receive resolved opaque color + live depth, and can be removed', async t => {
  const { renderer, device, passes, submits, textures, buffers } = await webgpu(t, { ssao:false, fxaa:true });
  const scene = mixedScene(), camera = new T.PerspectiveCamera(), order = [];
  assert.throws(() => renderer.addComputeHook('invalid', () => {}), /stage/i);
  const hooks = ['preOpaque','postOpaque','postComposite'].map(stage => {
    const hook = context => {
      const { encoder, width, height, frame, depthView, colorView } = context;
      assert.equal(context.device, device); assert.equal(context.camera, camera); assert.equal(context.scene, scene);
      assert.equal(frame, 1); assert.deepEqual([width,height], [320,200]);
      assert.equal(colorView.texture.format, stage === 'postComposite' ? 'bgra8unorm' : 'rgba16float');
      assert.equal(depthView.texture.sampleCount, 4);
      order.push(context); encoder.beginComputePass({ label:stage }).end();
    };
    renderer.addComputeHook(stage, hook); return hook;
  });
  const cluster = renderer.clusteredLighting = new ClusteredForwardSystem(device);
  cluster.setLights([{ x:0, y:2, z:0, radius:12, r:1, g:1, b:1, intensity:1 }]);
  const hiz = renderer.hiz = new HiZOcclusionSystem(device);
  const lighting = renderer.lightingCompute = new WebGpuLightingCompute(device);
  const fog = renderer.volumetricFog = new WebGpuVolumetricFog(device);
  renderer.render(scene, camera);
  assert.equal(order.length, 3); assert.equal(submits.length, 1); assert.ok(passes.every(p => p.encoder === submits[0]));
  const labels = passes.map(p => p.desc.label), opaque = passes.find(p => p.desc.label === 'Opaque | HDR');
  assert.equal(opaque.desc.colorAttachments[0].resolveTarget, order[1].colorView);
  assert.equal(opaque.desc.depthStencilAttachment.view, order[1].depthView);
  assert.equal(opaque.desc.depthStencilAttachment.depthStoreOp, 'store');
  for (const name of ['preOpaque','clustered-fwd-assign','postOpaque','hiz-build','rt-gtao-ssgi','froxel-inject','postComposite']) assert.ok(labels.includes(name), name);
  assert.ok(labels.indexOf('preOpaque') < labels.indexOf('Opaque | HDR'));
  assert.ok(labels.indexOf('postOpaque') > labels.indexOf('Opaque | HDR'));
  assert.ok(labels.indexOf('postOpaque') < labels.indexOf('Transparent | back to front'));
  assert.ok(labels.indexOf('postComposite') > labels.indexOf('fxaa'));
  for (const hook of hooks) renderer.removeComputeHook(hook);
  renderer.render(scene, camera); assert.equal(order.length, 3);
  for (const system of [cluster,hiz,lighting,fog]) system.dispose();
  renderer.dispose(); assert.ok(textures.every(tex => tex.destroyed)); assert.ok(buffers.every(buf => buf.destroyed));
});

test('forward-only lighting and Hi-Z receive conventional depth while reverse-Z custom hooks see the original attachment', async t => {
  const { renderer, passes, textures } = await webgpu(t, { reversedDepthBuffer:true, ssao:false });
  const scene = mixedScene(), camera = new T.PerspectiveCamera();
  let hierarchyDepth, lightingDepth, hookDepth;
  renderer.hiz = { build(encoder, depth) { hierarchyDepth = depth; } };
  renderer.lightingCompute = { dispatch(encoder, depth, color, width, height, samples, uniforms) {
    lightingDepth = depth; assert.ok(uniforms.viewProj[10] <= -1); assert.equal(samples, 4);
  } };
  renderer.addComputeHook('postOpaque', context => { hookDepth = context.depthView; });
  renderer.render(scene, camera);
  assert.equal(hookDepth, passes[0].desc.depthStencilAttachment.view);
  assert.equal(hierarchyDepth, lightingDepth); assert.notEqual(hookDepth, hierarchyDepth);
  const convert = passes.find(p => p.desc.depthStencilAttachment?.view === hierarchyDepth);
  assert.equal(convert.groups[0].group.entries[0].resource, hookDepth);
  renderer.setSize(420,320,false); assert.ok(hierarchyDepth.texture.destroyed);
  renderer.dispose(); assert.ok(textures.every(t => t.destroyed));
});

test('GPUCuller compacts into the exact indirect command and index stream used by the instanced draw', async t => {
  const { renderer, device, buffers, passes, submits } = await webgpu(t);
  const mesh = new T.InstancedMesh(new T.BoxGeometry(), new T.MeshStandardMaterial(), 10);
  const scene = new T.Scene().add(mesh), camera = new T.PerspectiveCamera(), culler = new GPUCuller(device);
  const detach = renderer.attachGpuCuller(culler, mesh);
  assert.equal(renderer.render(scene, camera).indirectDraws, 1);
  const compact = passes.find(p => p.desc.label === 'gpu-instance-compact'), opaque = passes.find(p => p.desc.label === 'Opaque | HDR');
  assert.equal(compact.encoder, submits[0]); assert.equal(opaque.encoder, submits[0]); assert.ok(passes.indexOf(compact) < passes.indexOf(opaque));
  const entries = compact.groups[0].group.entries, command = entries[3].resource.buffer, indices = entries[2].resource.buffer;
  assert.ok(command.usage & GPUBufferUsage.STORAGE); assert.ok(command.usage & GPUBufferUsage.INDIRECT);
  assert.deepEqual([...new Uint32Array(command.bytes.buffer)], [36,0,0,0,0]);
  assert.equal(opaque.draws[0][0], command); assert.equal(opaque.draws[0][1], 0);
  assert.ok(opaque.groups.find(g => g.i === 1).group.entries.some(b => b.resource.buffer === indices));
  assert.ok(new Float32Array(entries[1].resource.buffer.bytes.buffer)[3] > 0, 'world spheres generated automatically');
  mesh.count = 5; passes.length = 0; renderer.render(scene, camera);
  assert.equal(passes.find(p => p.desc.label === 'Opaque | HDR').draws[0][0], command);
  detach(); assert.ok(command.destroyed && indices.destroyed && !culler.disposed);
  passes.length = 0; assert.equal(renderer.render(scene, camera).indirectDraws, 0);
  assert.deepEqual(passes[0].draws[0], [36,5,0]);
  culler.dispose(); renderer.dispose(); assert.ok(buffers.every(buf => buf.destroyed));
});

test('GPU cull packet path borrows external buffers, detaches with the mesh and shares manual frame submission', async t => {
  const { renderer, device, passes, submits } = await webgpu(t);
  const mesh = new T.InstancedMesh(new T.BoxGeometry(), new T.MeshStandardMaterial(), 4);
  const scene = new T.Scene().add(mesh), camera = new T.PerspectiveCamera(), culler = new GPUCuller(device);
  const indirectBuffer = device.createBuffer({ size:20, usage:GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(indirectBuffer, 0, new Uint32Array([36,4,0,0,0]));
  culler.setSlot(0, 0, 0, -1, 4, 4);
  renderer.attachGpuCuller(culler, mesh, { indirectBuffer, slotCount:1 });
  renderer.beginFrame(); renderer.render(scene, camera);
  assert.equal(submits.length, 0); renderer.endFrame(); assert.equal(submits.length, 1);
  assert.equal(passes[0].desc.label, 'gpu-indirect-cull'); assert.equal(passes[1].draws[0][0], indirectBuffer);
  assert.ok(passes.every(p => p.encoder === submits[0]));
  mesh.dispose(); passes.length = 0; renderer.render(scene, camera);
  assert.equal(passes[0].desc.label, 'Opaque | HDR');
  renderer.dispose(); assert.ok(!indirectBuffer.destroyed && !culler.disposed); indirectBuffer.destroy(); culler.dispose();
});

test('WebGL2 sends PBR, TSL, shader, line, points and sprite draws to the HDR FBO before resolving and composing', t => {
  const draws = [], post = [], resolves = [], hdr = [];
  let framebuffer;
  const gl = new Proxy({ TEXTURE0: 33984, isContextLost: () => false,
    getExtension: key => key === 'EXT_color_buffer_float' ? {} : null,
    getParameter: key => key === gl.SAMPLES ? 4 : 256, getInternalformatParameter: () => [4],
    getShaderParameter: () => true, getProgramParameter: (_, key) => key === gl.LINK_STATUS,
    checkFramebufferStatus: () => gl.FRAMEBUFFER_COMPLETE,
    bindFramebuffer(_, fb) { framebuffer = fb; }, blitFramebuffer(...args) { resolves.push(args); },
    renderbufferStorageMultisample(_, count, format) { if (count === 4 && format === gl.RGBA16F) hdr.push(framebuffer); },
    drawElementsInstanced() { draws.push(framebuffer); }, drawArraysInstanced() { draws.push(framebuffer); },
    drawArrays() { post.push(framebuffer); },
  }, { get(obj, key) { return key in obj ? obj[key] : /^[A-Z_0-9]+$/.test(key) ? key : key.startsWith('create') ? () => ({}) : () => {}; } });
  const canvas = { width: 320, height: 200, getContext: () => gl, addEventListener() {}, removeEventListener() {} };
  const renderer = new T.WebGL2Renderer({ canvas, shadows: false, fxaa: true });
  t.after(() => renderer.dispose());
  const stats = renderer.render(mixedScene(), new T.PerspectiveCamera());
  assert.ok(stats.bloom && stats.fxaa && stats.ssao); assert.equal(hdr.length, 1);
  assert.equal(draws.length, 6); assert.ok(draws.every(fb => fb === hdr[0]));
  assert.equal(resolves.length, 1); assert.equal(post.length, 4); assert.equal(post.at(-1), null);
});
