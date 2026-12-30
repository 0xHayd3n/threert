import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import * as taa from '../src/webgpu_taa.mjs';

const { halton, haltonJitter, applyProjectionJitter, WebGpuTaaSystem } = taa;
const B = globalThis.GPUBufferUsage ??= { COPY_DST: 8, UNIFORM: 64 };
const T = globalThis.GPUTextureUsage ??= { COPY_SRC: 1, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 };
globalThis.GPUShaderStage ??= { COMPUTE: 4 };

function matrix(x = 0) {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, 0, 0, 1]);
}

function mockGpu() {
  const buffers = [], textures = [], samplers = [], pipelines = [], writes = [], groups = [], passes = [];
  function resource(desc, list) {
    const item = { ...desc, destroyed: false, destroy() {
      assert.equal(this.destroyed, false, `double destroy: ${this.label}`);
      this.destroyed = true;
    } };
    list.push(item);
    return item;
  }
  const device = {
    createTexture(desc) {
      const tex = resource(desc, textures);
      tex.createView = () => ({ texture: tex });
      return tex;
    },
    createBuffer(desc) { return resource(desc, buffers); },
    createSampler(desc) { samplers.push(desc); return desc; },
    createShaderModule(desc) { return desc; },
    createBindGroupLayout(desc) { return desc; },
    createPipelineLayout(desc) { return desc; },
    createComputePipeline(desc) { pipelines.push(desc); return desc; },
    createBindGroup({ layout, entries }) {
      assert.equal(layout, pipelines[0].layout.bindGroupLayouts[0]);
      const group = Object.fromEntries(entries.map(({ binding, resource }) => [binding, resource]));
      assert.deepEqual(Object.keys(group), layout.entries.map(e => String(e.binding)));
      groups.push(group);
      return group;
    },
    queue: { writeBuffer(buffer, offset, data) {
      assert.equal(buffer, buffers[0]);
      assert.equal(offset, 0);
      assert.equal(data.byteLength, 64);
      writes.push(new Float32Array(data));
    } },
  };
  const encoder = { beginComputePass() {
    const pass = {
      setPipeline(p) { assert.equal(p, pipelines[0]); },
      setBindGroup(index, group) { assert.equal(index, 0); this.group = group; },
      dispatchWorkgroups(...dims) { this.dims = dims; },
      end() { this.ended = true; },
    };
    passes.push(pass);
    return pass;
  } };
  function assertReleased() {
    assert.deepEqual([...buffers, ...textures].filter(r => !r.destroyed).map(r => r.label), []);
  }
  return { device, encoder, buffers, textures, samplers, pipelines, groups, passes, writes, assertReleased };
}

test('Halton radical inverse handles zero, non-binary bases and frame indices beyond 32 bits', () => {
  assert.deepEqual([0, 1, 2, 3, 4].map(i => halton(i, 2)), [0, 0.5, 0.25, 0.75, 0.125]);
  assert.deepEqual([1, 2, 3].map(i => halton(i, 3)), [1 / 3, 2 / 3, 1 / 9]);
  assert.equal(halton(2 ** 32, 2), 2 ** -33);
  for (const args of [[0, 1], [0, 0], [Infinity, 3], [-1, 2]]) assert.throws(() => halton(...args), RangeError);
});

test('16-phase jitter covers all quadrants, scales to WebGPU NDC and repeats exactly', () => {
  const quadrants = [0, 0, 0, 0], bins = new Set();
  for (let frame = 0; frame < 16; frame++) {
    const j = haltonJitter(frame, 1279, 721);
    assert.ok(Object.values(j).every(Number.isFinite));
    assert.ok(Math.abs(j.x) <= 0.5 && Math.abs(j.y) <= 0.5);
    assert.equal(j.ndcX, 2 * j.x / 1279);
    assert.equal(j.ndcY, -2 * j.y / 721);
    assert.deepEqual(j, haltonJitter(frame + 16, 1279, 721));
    quadrants[+(j.x >= 0) + 2 * +(j.y >= 0)]++;
    bins.add(Math.floor(16 * (j.x + 0.5)));
  }
  assert.equal(bins.size, 16);
  assert.ok(quadrants.every(count => count >= 3 && count <= 5));
  assert.deepEqual(haltonJitter(5, 0, 0, 5), haltonJitter(0, 1, 1));
  assert.throws(() => haltonJitter(0, 1, 1, 0), RangeError);
});

test('projection jitter adds to column 2 only and leaves the source intact', () => {
  const input = Float64Array.from({ length: 16 }, (_, i) => i + 0.123456789);
  const snapshot = input.slice(), expected = input.slice(), out = new Float64Array(16);
  expected[8] += 0.125;
  expected[9] -= 0.25;
  assert.equal(applyProjectionJitter(input, 0.125, -0.25, out), out);
  assert.deepEqual(out, expected);
  assert.deepEqual(applyProjectionJitter(input, 0.125, -0.25), expected);
  assert.deepEqual(input, snapshot);
  assert.deepEqual(applyProjectionJitter(input, 0.125, -0.25, input), expected);
});

test('TAA and TAAU allocate the correct formats and retain targets until dimensions change', () => {
  const gpu = mockGpu(), sys = new WebGpuTaaSystem(gpu.device);
  sys.init();
  sys.init();
  assert.equal(gpu.buffers.length, 1);
  assert.equal(gpu.buffers[0].size, 64);
  assert.equal(gpu.buffers[0].usage, B.UNIFORM | B.COPY_DST);
  assert.equal(gpu.pipelines.length, 1);
  assert.equal(gpu.pipelines[0].compute.module.code, taa.TAA_RESOLVE_WGSL);
  assert.equal(gpu.samplers[0].magFilter, 'linear');
  assert.equal(gpu.samplers[0].addressModeU, 'clamp-to-edge');
  assert.equal(sys.ensureTargets(1920, 1080), true);
  assert.deepEqual([sys.renderWidth, sys.renderHeight], [1920, 1080]);
  assert.equal(sys.velocityTex.format, 'rg16float');
  assert.equal(sys.velocityTex.usage, T.RENDER_ATTACHMENT | T.TEXTURE_BINDING);
  assert.equal(sys.velocityView.texture, sys.velocityTex);
  sys.resolve(gpu.encoder, {}, {});
  assert.equal(sys.ensureTargets(1920, 1080), false);
  assert.equal(sys.needsReset, false);
  assert.equal(gpu.textures.length, 3);
  const old = gpu.textures.slice();
  assert.equal(sys.ensureTargets(1920, 1080, 0.67), true);
  assert.ok(old.every(t => t.destroyed));
  assert.equal(sys.needsReset, true);
  assert.deepEqual([sys.renderWidth, sys.renderHeight], [1286, 724]);
  assert.deepEqual(sys.velocityTex.size, [1286, 724]);
  assert.equal(sys.historyTex.length, 2);
  for (const tex of sys.historyTex) {
    assert.deepEqual(tex.size, [1920, 1080]);
    assert.equal(tex.format, 'rgba16float');
    assert.equal(tex.usage, T.TEXTURE_BINDING | T.STORAGE_BINDING | T.COPY_SRC);
  }
  assert.equal(sys.ensureTargets(1920, 1080), false);
  assert.equal(sys.ensureTargets(1, 2, 0.1), true);
  assert.deepEqual(sys.velocityTex.size, [1, 1]);
  sys.dispose();
  sys.dispose();
  assert.equal(sys.velocityView, null);
  assert.equal(sys.historyTex.length, 0);
  assert.throws(() => sys.init(), /disposed/);
  gpu.assertReleased();
});

test('beginFrame snapshots camera matrices, uses render-sized jitter and resets on world-space teleports', () => {
  const gpu = mockGpu(), sys = new WebGpuTaaSystem(gpu.device, { renderScale: 0.5, jitterPeriod: 2 });
  sys.ensureTargets(800, 600);
  const vp = matrix(1), camera = { position: { x: 1, y: 0, z: 0 } };
  const first = sys.beginFrame(camera, vp);
  assert.deepEqual(first, haltonJitter(0, 400, 300));
  assert.deepEqual(sys.currViewProj, vp);
  assert.deepEqual(sys.prevViewProj, vp);
  vp[12] = 5;
  assert.equal(sys.currViewProj[12], 1);
  sys.resolve(gpu.encoder, {}, {});
  camera.position.x += 2;
  assert.deepEqual(sys.beginFrame(camera, vp), haltonJitter(1, 400, 300));
  assert.equal(sys.needsReset, false, 'threshold equality is not a teleport');
  assert.deepEqual(sys.prevViewProj, matrix(1));
  assert.deepEqual(sys.currViewProj, matrix(5));
  camera.getWorldPosition = target => target.set(3, 1.5, 1.5);
  assert.deepEqual(sys.beginFrame(camera, vp), first);
  assert.equal(sys.needsReset, true);
  sys.resolve(gpu.encoder, {}, {});
  assert.equal(gpu.writes.at(-1)[12], 1);
  assert.equal(sys.needsReset, false);
  sys.dispose();
  gpu.assertReleased();
});

test('getPrevModel tracks independent objects across frames, not repeated draws or skipped frames', () => {
  const gpu = mockGpu(), sys = new WebGpuTaaSystem(gpu.device);
  const a = {}, b = {}, m = matrix(3);
  sys.ensureTargets(64, 64);
  sys.beginFrame(null, matrix());
  assert.deepEqual(sys.getPrevModel(a, m), matrix(3));
  assert.deepEqual(sys.getPrevModel(b, matrix(7)), matrix(7));
  m[12] = 4;
  sys.beginFrame(null, matrix());
  assert.deepEqual(sys.getPrevModel(a, m), matrix(3));
  assert.deepEqual(sys.getPrevModel(a, m), matrix(3));
  assert.deepEqual(sys.getPrevModel(b, matrix(8)), matrix(7));
  sys.beginFrame(null, matrix());
  assert.deepEqual(sys.getPrevModel(a, matrix(6)), matrix(4));
  sys.beginFrame(null, matrix());
  assert.deepEqual(sys.getPrevModel(b, matrix(19)), matrix(19));
  sys.dispose();
  gpu.assertReleased();
});

test('resolve alternates display history, caches only matching inputs, and uploads one-shot resets and reverse Z', () => {
  const gpu = mockGpu(), sys = new WebGpuTaaSystem(gpu.device);
  const color = {}, depth = {};
  sys.ensureTargets(101, 65, 0.67);
  let previous;
  for (let frame = 0; frame < 4; frame++) {
    const jitter = sys.beginFrame(null, matrix());
    if (frame === 2) sys.resetHistory();
    const opts = frame === 1 ? { reversedDepth: true, sharpen: 0, historyWeight: 0.75, varianceGamma: 2 } : {};
    const result = sys.resolve(gpu.encoder, color, depth, opts);
    const { group, dims, ended } = gpu.passes[frame];
    assert.ok(ended);
    assert.deepEqual(dims, [13, 9, 1]);
    assert.equal(group[0].buffer, gpu.buffers[0]);
    assert.equal(group[1], color);
    assert.equal(group[2], depth);
    assert.equal(group[3], sys.velocityView);
    assert.equal(group[5], gpu.samplers[0]);
    assert.notEqual(group[4], group[6]);
    if (previous) assert.equal(group[4], previous.view);
    assert.equal(group[6], result.view);
    assert.equal(result.view.texture, result.texture);
    assert.equal(result.texture, sys.historyTex[sys.historyIndex]);
    assert.deepEqual([result.width, result.height], [101, 65]);
    previous = result;
    const u = gpu.writes[frame];
    assert.deepEqual([...u.slice(0, 4)], [68, 44, 101, 65]);
    assert.deepEqual(u.slice(6, 8), Float32Array.of(jitter.x, jitter.y));
    assert.deepEqual(u.slice(8, 12), frame === 1 ? Float32Array.of(0.75, 2, 0, 1) : Float32Array.of(0.9, 1.25, 0.15, 0));
    assert.equal(u[12], frame === 0 || frame === 2 ? 1 : 0);
    assert.equal(sys.needsReset, false);
  }
  assert.equal(gpu.groups.length, 2);
  const nextColor = {}, nextDepth = {};
  sys.resolve(gpu.encoder, nextColor, depth);
  sys.resolve(gpu.encoder, color, nextDepth);
  assert.equal(gpu.groups.length, 4);
  assert.equal(gpu.groups[2][1], nextColor);
  assert.equal(gpu.groups[3][2], nextDepth);
  sys.ensureTargets(104, 65);
  sys.resolve(gpu.encoder, nextColor, depth);
  assert.equal(gpu.groups.at(-1)[3], sys.velocityView);
  assert.equal(gpu.writes.at(-1)[12], 1);
  sys.dispose();
  gpu.assertReleased();
});

test('partial allocations and failed dispatches release resources without publishing stale history', () => {
  const gpu = mockGpu(), sys = new WebGpuTaaSystem(gpu.device);
  const create = gpu.device.createTexture;
  gpu.device.createTexture = desc => {
    if (gpu.textures.length === 2) throw Error('allocation failed');
    return create(desc);
  };
  assert.throws(() => sys.ensureTargets(32, 32), /allocation failed/);
  assert.ok(gpu.textures.every(t => t.destroyed));
  gpu.device.createTexture = create;
  sys.ensureTargets(32, 32);
  const read = sys.historyIndex, pass = gpu.encoder.beginComputePass();
  pass.dispatchWorkgroups = () => { throw Error('dispatch failed'); };
  assert.throws(() => sys.resolve({ beginComputePass: () => pass }, {}, {}), /dispatch failed/);
  assert.ok(pass.ended);
  assert.equal(sys.historyIndex, read);
  assert.equal(sys.needsReset, true);
  sys.dispose();
  gpu.assertReleased();
});

test('velocity and resolve WGSL agree on UV direction and the five-tap storage pass', () => {
  assert.match(taa.TAA_VELOCITY_WGSL, /return currUV - prevUV;/);
  assert.match(taa.TAA_RESOLVE_WGSL, /let prevUV = uv - velocity;/);
  assert.match(taa.TAA_RESOLVE_WGSL, /@compute @workgroup_size\(8, 8, 1\)/);
  assert.equal(taa.TAA_RESOLVE_WGSL.match(/textureSampleLevel\(historyTex,/g).length, 5);
  assert.match(taa.TAA_RESOLVE_WGSL, /texture_storage_2d<rgba16float, write>/);
});

test('standalone TAA JS and TS modules export exactly the same six runtime values', async () => {
  const declarations = await readFile(new URL('../types/webgpu_taa.d.ts', import.meta.url), 'utf8');
  const declared = new Set(Array.from(declarations.matchAll(/^export\s+(?:declare\s+)?(?:class|function|const|var|let|enum)\s+(\w+)/gm), m => m[1]));
  assert.deepEqual([...declared].sort(), Object.keys(taa).sort());
  assert.deepEqual(Object.keys(taa).sort(), [
    'TAA_RESOLVE_WGSL', 'TAA_VELOCITY_WGSL', 'WebGpuTaaSystem', 'applyProjectionJitter', 'halton', 'haltonJitter',
  ]);
});
