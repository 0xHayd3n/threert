import assert from 'node:assert/strict';
import test from 'node:test';
import {
  BufferAttribute, BufferGeometry, InterleavedBuffer, InterleavedBufferAttribute,
  Mesh, PerspectiveCamera, Scene, ShaderMaterial
} from '../src/threejs_shim.mjs';
import { webgpuProgrammable } from '../src/webgpu_programmable.mjs';
import { frameFor, RendererSettings } from '../src/renderer_common.mjs';

globalThis.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
globalThis.GPUTextureUsage ??= { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 };
globalThis.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
globalThis.GPUColorWrite ??= { ALL: 15 };

function makeWebGpuMock() {
  const createdBuffers = [], pipelines = [], setVBCalls = [];
  const device = {
    features: new Set(['indirect-first-instance']),
    limits: { maxTextureDimension2D: 8192, maxTextureArrayLayers: 256, minUniformBufferOffsetAlignment: 256 },
    createBuffer(desc) {
      const data = new ArrayBuffer(desc.size);
      const buf = {
        ...desc, _data: data, destroyed: false,
        getMappedRange() { return data; },
        unmap() {},
        destroy() { this.destroyed = true; }
      };
      createdBuffers.push(buf);
      return buf;
    },
    createTexture(desc) {
      return { ...desc, createView() { return { texture: this }; }, destroy() {} };
    },
    createSampler(desc) { return { desc }; },
    createShaderModule(desc) { return { code: desc.code }; },
    createBindGroupLayout(desc) { return { entries: desc.entries }; },
    createPipelineLayout(desc) { return { bindGroupLayouts: desc.bindGroupLayouts }; },
    createBindGroup(desc) { return { layout: desc.layout, entries: desc.entries }; },
    createRenderPipeline(desc) {
      const p = { desc, getBindGroupLayout() { return {}; } };
      pipelines.push(p);
      return p;
    },
    createCommandEncoder() {
      return {
        beginRenderPass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            setVertexBuffer(slot, buf) { setVBCalls.push({ slot, buf }); },
            setIndexBuffer() {},
            draw() {},
            drawIndexed() {},
            end() {}
          };
        },
        finish() { return {}; }
      };
    },
    queue: { writeBuffer() {}, submit() {} }
  };
  const canvas = { width: 64, height: 64 };
  const ctx = { getCurrentTexture() { return { createView() { return {}; } }; } };
  const renderer = new RendererSettings({ canvas });
  renderer.domElement = canvas;
  renderer.device = device;
  const prog = webgpuProgrammable(renderer, ctx, 'bgra8unorm');
  return { renderer, prog, device, createdBuffers, pipelines, setVBCalls };
}

const WGSL_5ATTR = `
struct VIn {
  @location(0) position: vec3f,
  @location(1) normal: vec3f,
  @location(2) uv: vec2f,
  @location(3) tangent: vec3f,
  @location(4) binormal: vec3f,
}
@vertex fn vs(i: VIn) -> @builtin(position) vec4f {
  return vec4f(i.position + i.normal * 0.0 + vec3f(i.uv, 0.0) * 0.0 + i.tangent * 0.0 + i.binormal * 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4f { return vec4f(1.0); }`;

test('P2: automatic static mesh interleaving packs 5 Float32 streams into 1 GPU vertex buffer & 1 setVertexBuffer call', () => {
  const { renderer, prog, createdBuffers, pipelines, setVBCalls } = makeWebGpuMock();
  const geo = new BufferGeometry();
  const N = 4;
  geo.setAttribute('position', new BufferAttribute(new Float32Array([1,2,3, 4,5,6, 7,8,9, 10,11,12]), 3));
  geo.setAttribute('normal', new BufferAttribute(new Float32Array([0,0,1, 0,0,1, 0,1,0, 1,0,0]), 3));
  geo.setAttribute('uv', new BufferAttribute(new Float32Array([0,0, 1,0, 0,1, 1,1]), 2));
  geo.setAttribute('tangent', new BufferAttribute(new Float32Array([1,0,0, 1,0,0, 1,0,0, 1,0,0]), 3));
  geo.setAttribute('binormal', new BufferAttribute(new Float32Array([0,1,0, 0,1,0, 0,1,0, 0,1,0]), 3));
  const mat = new ShaderMaterial({ wgsl: WGSL_5ATTR });
  const scene = new Scene(), cam = new PerspectiveCamera();
  scene.add(new Mesh(geo, mat));

  const f = frameFor(scene, cam, false, -1, renderer, true, true);
  const enc = prog.commands.encoder();
  const t = prog.targets.target(null);
  const pass = prog.targets.begin(enc, t, true, true, false);
  prog.draw(pass, t, f, renderer, scene, cam);
  pass.end();
  prog.commands.submit(enc);

  const vertexBufs = createdBuffers.filter(b => (b.usage & GPUBufferUsage.VERTEX) !== 0);
  assert.equal(vertexBufs.length, 1, 'Expected 5 static Float32 attributes to pack into 1 vertex GPUBuffer');
  assert.equal(vertexBufs[0].size, N * 14 * 4, 'Packed stride should be (3+3+2+3+3)*4 = 56 bytes/vertex');
  assert.equal(setVBCalls.length, 1, 'Expected a single setVertexBuffer(0, buf) call');
  assert.equal(pipelines[0].desc.vertex.buffers.length, 1);
  assert.equal(pipelines[0].desc.vertex.buffers[0].arrayStride, 56);
  assert.equal(pipelines[0].desc.vertex.buffers[0].attributes.length, 5);

  // Verify exact packed vertex data for vertex 0 and vertex 2
  const packed = new Float32Array(vertexBufs[0]._data);
  assert.deepEqual([...packed.slice(0, 14)], [1,2,3, 0,0,1, 0,0, 1,0,0, 0,1,0]);
  assert.deepEqual([...packed.slice(28, 42)], [7,8,9, 0,1,0, 0,1, 1,0,0, 0,1,0]);

  geo.dispose(); mat.dispose(); prog.dispose();
  assert.equal(vertexBufs[0].destroyed, true, 'Packed vertex buffer must be destroyed on geometry dispose');
});

test('P2: native InterleavedBufferAttribute shares 1 GPU vertex buffer with exact byte offsets and stride', () => {
  const { renderer, prog, createdBuffers, pipelines, setVBCalls } = makeWebGpuMock();
  const raw = new Float32Array([
    1,2,3, 0,0,1, 0.25,0.5,
    4,5,6, 0,1,0, 0.75,1.0,
    7,8,9, 1,0,0, 0.5,0.25
  ]);
  const ib = new InterleavedBuffer(raw, 8);
  const geo = new BufferGeometry();
  geo.setAttribute('position', new InterleavedBufferAttribute(ib, 3, 0));
  geo.setAttribute('normal', new InterleavedBufferAttribute(ib, 3, 3));
  geo.setAttribute('uv', new InterleavedBufferAttribute(ib, 2, 6));
  const mat = new ShaderMaterial({
    wgsl: `
      struct V { @location(0) position: vec3f, @location(1) normal: vec3f, @location(2) uv: vec2f }
      @vertex fn vs(i: V) -> @builtin(position) vec4f { return vec4f(i.position + i.normal * 0.0 + vec3f(i.uv, 0.0) * 0.0, 1.0); }
      @fragment fn fs() -> @location(0) vec4f { return vec4f(1.0); }`
  });
  const scene = new Scene(), cam = new PerspectiveCamera();
  scene.add(new Mesh(geo, mat));

  const f = frameFor(scene, cam, false, -1, renderer, true, true);
  const enc = prog.commands.encoder();
  const t = prog.targets.target(null);
  const pass = prog.targets.begin(enc, t, true, true, false);
  prog.draw(pass, t, f, renderer, scene, cam);
  pass.end();
  prog.commands.submit(enc);

  const vertexBufs = createdBuffers.filter(b => (b.usage & GPUBufferUsage.VERTEX) !== 0);
  assert.equal(vertexBufs.length, 1, 'Expected native InterleavedBufferAttribute attributes to share 1 GPUBuffer');
  assert.equal(setVBCalls.length, 1);
  assert.equal(pipelines[0].desc.vertex.buffers.length, 1);
  assert.equal(pipelines[0].desc.vertex.buffers[0].arrayStride, 32);
  assert.deepEqual(
    pipelines[0].desc.vertex.buffers[0].attributes.map(a => [a.shaderLocation, a.offset, a.format]),
    [[0, 0, 'float32x3'], [1, 12, 'float32x3'], [2, 24, 'float32x2']]
  );

  geo.dispose(); mat.dispose(); prog.dispose();
  assert.equal(vertexBufs[0].destroyed, true);
});
