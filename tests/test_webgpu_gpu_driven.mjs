import assert from 'node:assert/strict';
import test from 'node:test';
import { Matrix4, PerspectiveCamera } from '../src/scene.impl.mjs';
import { GPUCuller, COMPACT_WGSL, COMPACT_SUBGROUPS_WGSL, extractFrustumPlanes } from '../src/webgpu_cull.mjs';
import { HiZOcclusionSystem } from '../src/webgpu_hiz.mjs';
import {
  GpuDrivenScene, GPU_INSTANCE_FLOATS, GPU_SPHERE_FLOATS, GPU_META_U32S,
  GPU_DRIVEN_PASS1_WGSL, GPU_DRIVEN_PASS2_WGSL,
  GPU_DRIVEN_PASS1_SUBGROUPS_WGSL, GPU_DRIVEN_PASS2_SUBGROUPS_WGSL,
} from '../src/webgpu_gpu_driven.mjs';

globalThis.GPUBufferUsage ??= { COPY_SRC: 4, COPY_DST: 8, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256 };
globalThis.GPUTextureUsage ??= { TEXTURE_BINDING: 4, STORAGE_BINDING: 8 };
globalThis.GPUShaderStage ??= { COMPUTE: 4 };
const B = GPUBufferUsage;
const matrix = new Matrix4().makeTranslation(1, 2, -10);
const sphere = [1, 2, -10, 3];

function camera() {
  const cam = new PerspectiveCamera(60, 16 / 9, 0.1, 500);
  cam.position.set(2, 3, 4);
  cam.updateMatrixWorld(true);
  return cam;
}

function mockGpu({ subgroups = false, reject } = {}) {
  const writes = [], events = [], shaders = [], resources = [], groups = [];
  function owned(desc) {
    const item = { ...desc, destroyed: false, destroy() {
      assert.equal(this.destroyed, false, `double destroy: ${desc.label}`);
      this.destroyed = true;
    } };
    resources.push(item);
    return item;
  }
  const device = {
    features: new Set(subgroups ? ['subgroups'] : []),
    createBuffer(desc) { return owned({ ...desc, bytes: new Uint8Array(desc.size) }); },
    createTexture(desc) { return owned({ ...desc, createView: options => ({ options }) }); },
    createShaderModule(desc) {
      shaders.push(desc.code);
      if (reject?.(desc)) throw new Error('subgroups rejected');
      return desc;
    },
    createComputePipeline: desc => desc,
    createBindGroupLayout: desc => desc,
    createPipelineLayout: desc => desc,
    createBindGroup(desc) {
      groups.push(desc);
      return desc.label?.startsWith('gpu-driven-') ? owned(desc) : desc;
    },
    queue: {
      writeBuffer(buffer, offset, data) {
        assert.ok(buffer.usage & B.COPY_DST);
        buffer.bytes.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength), offset);
        writes.push({ buffer, offset, size: data.byteLength });
      },
    },
  };
  const encoder = {
    copyBufferToBuffer(src, from, dst, to, size) {
      assert.ok(src.usage & B.COPY_SRC);
      assert.ok(dst.usage & B.COPY_DST);
      dst.bytes.set(src.bytes.subarray(from, from + size), to);
      events.push({ label: 'copy', src, dst, from, to, size });
    },
    beginComputePass({ label }) {
      const event = { label };
      return {
        setPipeline(pipe) { event.pipe = pipe; },
        setBindGroup(slot, group) { assert.equal(slot, 0); event.group = group; },
        dispatchWorkgroups(x) { events.push({ ...event, x }); },
        end() {},
      };
    },
  };
  function checkReleased() {
    assert.deepEqual(resources.filter(r => !r.destroyed).map(r => r.label), []);
  }
  return { device, encoder, writes, events, shaders, resources, groups, checkReleased };
}

for (const mode of ['unsupported', 'supported', 'rejected']) {
  test(`GPUCuller: ${mode} subgroup compaction selects a working pipeline`, () => {
    const { device, encoder, events, shaders, checkReleased } = mockGpu({
      subgroups: mode !== 'unsupported', reject: ({ code }) => mode === 'rejected' && code.includes('enable subgroups;'),
    });
    const culler = new GPUCuller(device);
    assert.equal(culler.enabled, true);
    assert.equal(culler.usesSubgroups, mode === 'supported');
    assert.equal(shaders.includes(COMPACT_SUBGROUPS_WGSL), mode !== 'unsupported');
    assert.match(COMPACT_SUBGROUPS_WGSL, /enable subgroups;/);
    assert.match(COMPACT_SUBGROUPS_WGSL, /subgroupBallot\(visible\)/);
    assert.match(COMPACT_SUBGROUPS_WGSL, /subgroupBallotExclusiveBitCount\(ballot, lane\)/);
    assert.doesNotMatch(COMPACT_SUBGROUPS_WGSL, /atomicAdd\(&wgCount, 1u\)/);
    const indirect = device.createBuffer({ size: 20, usage: B.COPY_DST | B.STORAGE | B.INDIRECT });
    assert.equal(culler.dispatchInstanceCompaction(encoder, camera(), {}, {}, indirect, 129), true);
    assert.equal(events[0].pipe.compute.module.code, mode === 'supported' ? COMPACT_SUBGROUPS_WGSL : COMPACT_WGSL);
    assert.equal(events[0].x, 3);
    culler.dispose(); indirect.destroy(); checkReleased();
  });
}

test('browser validation scopes can reject subgroup pipelines without throwing', async () => {
  const { device, encoder, events, checkReleased } = mockGpu({ subgroups: true });
  let scopes = 0;
  device.pushErrorScope = filter => { assert.equal(filter, 'validation'); scopes++; };
  device.popErrorScope = async () => { scopes--; return { message: 'invalid subgroup module' }; };
  const culler = new GPUCuller(device), scene = new GpuDrivenScene(device);
  await Promise.resolve();
  assert.equal(scopes, 0);
  assert.equal(culler.enabled, true);
  assert.equal(culler.usesSubgroups, false);
  assert.equal(culler.compactPipe.compute.module.code, COMPACT_WGSL);
  assert.equal(scene.usesSubgroups, false);
  scene.registerArchetype(0, { indexCount: 3 });
  scene.setInstance(0, matrix, sphere);
  scene.dispatchPass1(encoder, camera(), { hizView: {} });
  scene.dispatchPass2(encoder, camera(), { hizView: {} });
  assert.equal(events[2].pipe.compute.module.code, GPU_DRIVEN_PASS1_WGSL);
  assert.equal(events[3].pipe.compute.module.code, GPU_DRIVEN_PASS2_WGSL);
  culler.dispose(); scene.dispose(); checkReleased();
});

test('100,000 instances: native stream layout, sparse archetype offsets and minimal per-stream dirty spans', () => {
  const { device, writes, checkReleased } = mockGpu();
  const scene = new GpuDrivenScene(device, { capacity: 100000, maxArchetypes: 8 });
  assert.deepEqual([GPU_INSTANCE_FLOATS, GPU_SPHERE_FLOATS, GPU_META_U32S], [20, 4, 4]);
  scene.registerArchetype(0, { indexCount: 36, maxInstances: 50000 });
  scene.registerArchetype(7, { indexCount: 9, firstIndex: 4, baseVertex: -8, maxInstances: 50000 });
  const draw = scene.getPass1Draw(7), second = scene.getPass2Draw(7);
  assert.equal(draw.baseOffset, 50000);
  assert.equal(draw.indirectOffset, 7 * 20);
  assert.equal(second.indirectOffset, draw.indirectOffset);
  assert.equal(scene.getPass1Draw(0).indicesBuffer, draw.indicesBuffer);
  assert.notEqual(draw.indicesBuffer, second.indicesBuffer);
  assert.notEqual(draw.indirectBuffer, second.indirectBuffer);
  assert.equal(draw.indicesBuffer.size, 100000 * 4);
  assert.ok(draw.indicesBuffer.usage & B.VERTEX);
  assert.ok(draw.indirectBuffer.usage & B.INDIRECT);
  assert.ok(scene.getInstanceBuffer().usage & B.STORAGE);
  assert.equal(scene.getInstanceBuffer().size, 100000 * 80);
  writes.length = 0;
  for (let i = 0; i < 100000; i++) scene.setInstance(i, matrix.elements, sphere, undefined, i % 2 ? 7 : 0);
  assert.equal(scene.flushDirty(), 100000 * 112);
  const [instances, spheres, meta] = writes.map(w => w.buffer);
  assert.equal(scene.getInstanceBuffer(), instances);
  assert.deepEqual([...new Float32Array(instances.bytes.buffer, 80, 20)], [...matrix.elements, 1, 1, 1, 1]);
  assert.deepEqual([...new Float32Array(spheres.bytes.buffer, 16, 4)], sphere);
  assert.deepEqual([...new Uint32Array(meta.bytes.buffer, 16, 4)], [7, 0, 0xffffffff, 0]);
  assert.deepEqual(scene.getStats(), {
    capacity: 100000, count: 100000, archetypes: 2, usesSubgroups: false, lastUploadedBytes: 11200000, twoPassEnabled: true,
  });
  writes.length = 0;
  assert.equal(scene.flushDirty(), 0);
  assert.equal(scene.getStats().lastUploadedBytes, 0);
  assert.equal(writes.length, 0);
  for (let i = 90009; i >= 90000; i--) scene.setTransform(i, matrix, [i, 0, 0, 5]);
  scene.setColor(90004, 0.5, 0, 1);
  assert.equal(scene.flushDirty(), 960);
  assert.deepEqual(writes.map(w => [w.offset, w.size]), [[90000 * 80, 800], [90000 * 16, 160]]);
  assert.deepEqual([...new Float32Array(instances.bytes.buffer, 90004 * 80 + 64, 4)], [0.5, 0, 1, 1]);
  assert.deepEqual([...new Float32Array(spheres.bytes.buffer, 90009 * 16, 4)], [90009, 0, 0, 5]);
  scene.setVisible(90004, false);
  assert.equal(scene.flushDirty(), 16);
  const radius = new Float32Array(spheres.bytes.buffer, 90004 * 16 + 12, 1);
  assert.equal(radius[0], -5);
  scene.setVisible(90004, false);
  assert.equal(scene.flushDirty(), 0);
  scene.setVisible(90004, true);
  assert.equal(scene.flushDirty(), 16);
  assert.equal(radius[0], 5);
  scene.setColor(1, 0, 1, 0, 0.25);
  assert.equal(scene.flushDirty(), 80);
  scene.dispose(); scene.dispose(); checkReleased();
});

test('cold frame resets both templates before culling; unchanged frames need no queue writes or new groups', () => {
  const { device, encoder, events, writes, groups, checkReleased } = mockGpu();
  const scene = new GpuDrivenScene(device, { capacity: 500000, maxArchetypes: 8 });
  const cam = camera();
  scene.registerArchetype(5, { indexCount: 18, firstIndex: 3, baseVertex: -17 });
  scene.setInstance(499999, matrix, sphere, [1, 0, 0, 1], 5);
  const a = scene.getPass1Draw(5), b = scene.getPass2Draw(5);
  const opts = { hasPrevHiZ: false, hizView: {}, projScaleY: 650, minPixelRadius: 2 };
  assert.equal(scene.dispatchPass1(encoder, cam, opts), true);
  assert.equal(scene.dispatchPass2(encoder, cam, opts), false);
  assert.equal(scene.getStats().lastUploadedBytes, 112);
  assert.deepEqual(events.map(e => e.label), ['copy', 'copy', 'gpu-driven-pass1']);
  assert.equal(events[0].src, events[1].src);
  for (const [i, draw] of [a, b].entries()) {
    assert.equal(events[i].dst, draw.indirectBuffer);
    assert.equal(events[i].size, 8 * 20);
    assert.deepEqual([...new Int32Array(draw.indirectBuffer.bytes.buffer, 5 * 20, 5)], [18, 0, 3, -17, 0]);
    assert.equal(writes.some(w => w.buffer === draw.indirectBuffer), false);
    new Int32Array(draw.indirectBuffer.bytes.buffer)[5 * 5 + 1] = 999;
  }
  const dispatch = events[2];
  assert.equal(dispatch.x, Math.ceil(500000 / 64));
  assert.equal(dispatch.pipe.compute.module.code, GPU_DRIVEN_PASS1_WGSL);
  const u = new Float32Array(dispatch.group.entries[0].resource.buffer.bytes.buffer);
  assert.deepEqual(u.slice(0, 24), extractFrustumPlanes(cam));
  assert.deepEqual([...u.slice(24, 32)], [2, 3, 4, 500000, 650, 2, 0, 0]);
  assert.deepEqual(u.slice(32, 48), Float32Array.from(new Matrix4().multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse).elements));
  writes.length = 0;
  scene.dispatchPass1(encoder, cam, opts);
  assert.equal(groups.length, 1);
  assert.equal(writes.length, 0);
  for (const draw of [a, b]) assert.equal(new Int32Array(draw.indirectBuffer.bytes.buffer)[26], 0);
  scene.dispose();
  assert.equal(scene.dispatchPass1(encoder, cam), false);
  checkReleased();
});

test('two-pass Hi-Z uses the previous VP, then the freshly built pyramid and current VP without resetting between draws', () => {
  const { device, encoder, events, checkReleased } = mockGpu({ subgroups: true });
  const scene = new GpuDrivenScene(device, { capacity: 100001, reversedDepth: true });
  const cam = camera(), hiz = new HiZOcclusionSystem(device);
  scene.registerArchetype(0, { indexCount: 3 });
  scene.setInstance(100000, matrix, sphere);
  hiz.build(encoder, {}, 1024, 768, 1, cam);
  const prevVp = Float32Array.from(hiz.prevVp.elements);
  events.length = 0;
  cam.position.x += 1;
  cam.updateMatrixWorld(true);
  assert.equal(scene.getStats().usesSubgroups, true);
  assert.equal(scene.dispatchPass1(encoder, cam, { hiz, depthBias: 0.125, padPx: 2 }), true);
  hiz.build(encoder, {}, 1024, 768, 1, cam);
  assert.equal(scene.dispatchPass2(encoder, cam, { hiz }), true);
  assert.equal(scene.dispatchPass2(encoder, cam, { hiz }), false);
  const first = events[2], second = events.at(-1);
  assert.ok(events.slice(3, -1).every(e => e.label === 'hiz-build'));
  assert.ok(events.length > 4);
  assert.deepEqual([first.x, second.x], [1563, 1563]);
  assert.equal(first.pipe.compute.module.code, GPU_DRIVEN_PASS1_SUBGROUPS_WGSL);
  assert.equal(second.pipe.compute.module.code, GPU_DRIVEN_PASS2_SUBGROUPS_WGSL);
  assert.equal(first.group.entries[4].resource.buffer, second.group.entries[4].resource.buffer);
  assert.equal(first.group.entries[7].resource, hiz.fullView);
  assert.equal(second.group.entries[7].resource, hiz.fullView);
  const u1 = new Float32Array(first.group.entries[0].resource.buffer.bytes.buffer);
  const u2 = new Float32Array(second.group.entries[0].resource.buffer.bytes.buffer);
  assert.deepEqual(u1.slice(32, 48), prevVp);
  assert.notDeepEqual(u1.slice(32, 48), u2.slice(32, 48));
  assert.deepEqual(u2.slice(32, 48), Float32Array.from(hiz.prevVp.elements));
  assert.deepEqual([...u1.slice(48)], [0.125, 2, 0.5, 0.5]);
  assert.deepEqual([...u1.slice(30, 32)], [1, 0], 'renderer builds forward depth even for reversed targets');
  scene.dispose();
  assert.equal(hiz.hizTex.destroyed, false, 'the scene borrows, never owns, Hi-Z');
  hiz.dispose(); checkReleased();
});

test('raw reverse-Z pyramid, changing views, and portable fallback if only the second subgroup shader fails', () => {
  const { device, encoder, events, checkReleased } = mockGpu({
    subgroups: true, reject: ({ code }) => code === GPU_DRIVEN_PASS2_SUBGROUPS_WGSL,
  });
  const scene = new GpuDrivenScene(device, { reversedDepth: true });
  assert.equal(scene.usesSubgroups, false);
  const cam = camera(); cam.depthClip = 'zero-to-one'; cam.updateProjectionMatrix();
  scene.registerArchetype(0, { indexCount: 9 });
  scene.setInstance(0, matrix, sphere);
  const previous = {}, current = {};
  scene.dispatchPass1(encoder, cam, { hasPrevHiZ: true, hizView: previous });
  scene.dispatchPass2(encoder, cam, { hizView: current });
  assert.deepEqual(events.map(e => e.label), ['copy', 'copy', 'gpu-driven-pass1', 'gpu-driven-pass2']);
  assert.equal(events[2].pipe.compute.module.code, GPU_DRIVEN_PASS1_WGSL);
  assert.equal(events[3].pipe.compute.module.code, GPU_DRIVEN_PASS2_WGSL);
  for (const [i, view] of [previous, current].entries()) {
    const entries = events[2 + i].group.entries;
    assert.equal(entries[7].resource, view);
    const u = new Float32Array(entries[0].resource.buffer.bytes.buffer);
    assert.deepEqual([u[30], u[31], u[50], u[51]], [1, 1, 1, 0]);
  }
  scene.dispatchPass1(encoder, cam, { hizView: current });
  scene.dispatchPass2(encoder, cam);
  assert.equal(new Float32Array(events.at(-1).group.entries[0].resource.buffer.bytes.buffer)[30], 0, 'failed build replays all flags');
  scene.dispose(); checkReleased();
});

test('invalid indices, disabled Hi-Z and partial initialization cannot corrupt ranges or leak resources', () => {
  const { device, encoder, events, checkReleased } = mockGpu();
  const scene = new GpuDrivenScene(device, { capacity: 2, maxArchetypes: 2, useHiZ: false });
  const cam = camera();
  assert.equal(scene.dispatchPass1(encoder, cam), false);
  assert.throws(() => scene.registerArchetype(2, { indexCount: 3 }), RangeError);
  assert.throws(() => scene.registerArchetype(0, { indexCount: 3, maxInstances: 3 }), RangeError);
  scene.registerArchetype(0, { indexCount: 3 });
  assert.throws(() => scene.registerArchetype(0, { indexCount: 3 }), /already registered/);
  assert.throws(() => scene.setInstance(2, matrix, sphere), RangeError);
  assert.throws(() => scene.setInstance(0, matrix, sphere, undefined, 1), /Unregistered/);
  assert.throws(() => scene.setTransform(0, new Float32Array(20)), RangeError);
  assert.equal(scene.flushDirty(), 0);
  scene.setInstance(1, matrix, sphere);
  assert.equal(scene.dispatchPass1(encoder, cam, { hizView: {} }), true);
  assert.equal(scene.dispatchPass2(encoder, cam, { hizView: {} }), false);
  assert.equal(scene.getStats().twoPassEnabled, false);
  assert.equal(events.filter(e => e.pipe).length, 1);
  scene.dispose(); checkReleased();
  const bad = mockGpu({ reject: () => true });
  assert.throws(() => new GpuDrivenScene(bad.device), /rejected/);
  bad.checkReleased();
});
