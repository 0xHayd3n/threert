import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { Matrix4, OrthographicCamera, PerspectiveCamera, Vector3 } from '../src/scene.impl.mjs';
import * as csm from '../src/webgpu_csm.mjs';

const { CascadedShadowSystem, computeCascadeSplits, computeStabilizedCascadeMatrix } = csm;
const sun = new Vector3(0.4, -0.5, 0.75);
globalThis.GPUTextureUsage ??= { TEXTURE_BINDING: 4, RENDER_ATTACHMENT: 16 };
globalThis.GPUBufferUsage ??= { COPY_DST: 8, UNIFORM: 64 };

test('CSM declaration and runtime exports agree exactly', () => {
  const types = readFileSync(new URL('../types/webgpu_csm.d.ts', import.meta.url), 'utf8');
  assert.match(types, /^export \{\};/m, 'ambient helper declarations must stay private');
  const names = new Set([...types.matchAll(/^export (?:declare )?(?:const|function|class|type|interface) (\w+)/gm)].map(m => m[1]));
  assert.deepEqual([...names].sort(), Object.keys(csm).sort());
  assert.equal(csm.CSM_MAX_CASCADES, 4);
  assert.equal(csm.CSM_UNIFORM_FLOATS, 80);
});

test('CSM practical splits interpolate between linear and logarithmic distances', () => {
  const linear = computeCascadeSplits(1, 256, 4, 0, 256);
  const log = computeCascadeSplits(1, 256, 4, 1, 256);
  assert.deepEqual(linear, new Float32Array([64.75, 128.5, 192.25, 256]));
  assert.deepEqual(log, new Float32Array([4, 16, 64, 256]));
  const mixed = computeCascadeSplits(1, 256, 4, 0.75, 256);
  for (let i = 0; i < 4; i++) {
    assert.equal(mixed[i], 0.25 * linear[i] + 0.75 * log[i]);
    assert.ok(mixed[i] >= log[i] && mixed[i] <= linear[i]);
    assert.ok(mixed[i] > (mixed[i - 1] ?? 1));
  }
});

test('CSM splits respect active count, near zero, finite shadow distance and camera far', () => {
  for (let count = 1; count <= 4; count++) {
    const splits = computeCascadeSplits(0.1, Infinity, count);
    assert.equal(splits.length, 4);
    for (let i = 0; i < count; i++) assert.ok(splits[i] > (splits[i - 1] ?? 0.1));
    for (let i = count - 1; i < 4; i++) assert.equal(splits[i], 200);
  }
  assert.deepEqual([...computeCascadeSplits(0, 60, 3)], [20, 40, 60, 60]);
  assert.throws(() => computeCascadeSplits(1, 20, 5), RangeError);
  assert.throws(() => computeCascadeSplits(10, 5), RangeError);
});

// Solve X/Y at a fixed view-space Z, independently of the inverse projection
// and NDC-Z calculation used by the production fitter.
function checkCorners(camera, near, far, matrix) {
  const p = camera.projectionMatrix.elements;
  for (const depth of [near, far]) {
    const w = p[15] - depth * p[11];
    for (const sx of [-1, 1]) for (const sy of [-1, 1]) {
      const corner = new Vector3(
        (sx * w + depth * p[8] - p[12]) / p[0],
        (sy * w + depth * p[9] - p[13]) / p[5],
        -depth
      ).applyMatrix4(camera.matrixWorld).applyMatrix4({ elements: matrix });
      assert.ok(Math.abs(corner.x) <= 1 && Math.abs(corner.y) <= 1, `clipped XY at ${corner.toArray()}`);
      assert.ok(corner.z >= 0 && corner.z <= 1, `clipped WebGPU depth at ${corner.toArray()}`);
    }
  }
}

test('CSM projects all eight corners for off-axis perspective and orthographic cameras in either clip space', () => {
  for (const camera of [new PerspectiveCamera(75, 1.85, 0.15, Infinity), new OrthographicCamera(-7, 12, 5, -6, 0, 200)]) {
    camera.position.set(21, -5, 33);
    camera.lookAt(4, 1, -2);
    camera.updateMatrixWorld(true);
    for (const clip of ['negative-one-to-one', 'zero-to-one']) {
      camera.depthClip = clip;
      camera.setViewOffset(1920, 1080, 381, 20, 1024, 768);
      for (const direction of [sun, [0, 1, 0], [0, -2, 0]]) {
        const out = new Matrix4();
        assert.equal(computeStabilizedCascadeMatrix(camera, direction, 2, 35, 1024, out), out);
        checkCorners(camera, 2, 35, out.elements);
      }
    }
  }
});

test('CSM camera translations move the shadow grid only in integer texels', () => {
  const camera = new PerspectiveCamera(60, 1.5, 0.1, 300);
  const size = 1024;
  const fit = () => {
    camera.updateMatrixWorld(true);
    return computeStabilizedCascadeMatrix(camera, [0, 0, 1], 1, 36, size);
  };
  const base = fit();
  const texel = 2 / (size * base[0]);
  for (const offset of [0.1, -0.25, 0.49, -0.49, 0.51, -1.23, 2.7]) {
    camera.position.set(offset * texel, -offset * texel, 0);
    const next = fit();
    if (Math.abs(offset) < 0.5) assert.deepEqual(next, base);
    assert.equal((next[12] - base[12]) * size / 2, 0 - Math.round(offset));
    assert.equal((next[13] - base[13]) * size / 2, 0 - Math.round(-offset));
  }
  assert.ok(base[10] < 0, 'a point closer to the sun must have smaller depth');
});

test('CSM rotation does not change shadow scale or the light basis', () => {
  const camera = new PerspectiveCamera(48, 16 / 9, 0.25, 500);
  const out = new Float32Array(16);
  const first = computeStabilizedCascadeMatrix(camera, sun, 4, 40, 2048);
  for (const angle of [0.24, 1.5, Math.PI, 5.74]) {
    camera.rotation.set(angle / 3, angle, angle / 7);
    camera.updateMatrixWorld(true);
    assert.equal(computeStabilizedCascadeMatrix(camera, sun, 4, 40, 2048, out), out);
    assert.deepEqual(out.slice(0, 12), first.slice(0, 12));
    checkCorners(camera, 4, 40, out);
  }
});

test('CSM CPU update packs the 320-byte layout and fits both sides of each blend zone', () => {
  const camera = new PerspectiveCamera(53, 1.2, 0.25, 400);
  const system = new CascadedShadowSystem(null);
  system.init();
  const tiles = system.update(camera, sun);
  const u = system.uniformData;
  assert.equal(system.atlasTex, null);
  assert.equal(u.byteLength, 320);
  assert.deepEqual(u.slice(64, 68), computeCascadeSplits(0.25, 400));
  assert.deepEqual(u.slice(72), new Float32Array([4, 1024, 0.0008, 0.025, 1, 0.04, 0.12, 1]));
  assert.deepEqual(tiles.map(t => [t.x, t.y]), [[0, 0], [1024, 0], [0, 1024], [1024, 1024]]);
  for (const [i, tile] of tiles.entries()) {
    assert.equal(tile.width, 1024);
    assert.equal(tile.height, 1024);
    const m = tile.viewProj;
    assert.deepEqual(m, u.slice(16 * i, 16 * i + 16));
    assert.ok(Math.abs(u[68 + i] * Math.hypot(m[0], m[4], m[8]) * 1024 - 2) < 1e-6);
    const prev = i ? u[64 + i - 1] : 0;
    const prior = i > 1 ? u[64 + i - 2] : 0;
    const overlapStart = Math.max(camera.near, prev - (prev - prior) * 0.12);
    checkCorners(camera, overlapStart, u[64 + i], m);
    assert.deepEqual(m, computeStabilizedCascadeMatrix(camera, sun, overlapStart, u[64 + i], 1024));
  }
  assert.equal(system.update(camera, sun), tiles);
  system.dispose();
});

function mockDevice() {
  const allocations = [], writes = [];
  function allocate(descriptor) {
    const resource = { ...descriptor, destroyed: 0, destroy() { this.destroyed++; } };
    allocations.push(resource);
    return resource;
  }
  return {
    allocations, writes,
    createTexture(desc) {
      const texture = allocate(desc);
      texture.createView = () => ({ texture });
      return texture;
    },
    createBuffer: allocate,
    createSampler: desc => desc,
    queue: { writeBuffer(buffer, offset, data) { writes.push({ buffer, offset, data: data.slice() }); } }
  };
}

test('CSM lazy GPU init, upload, reuse and repeated disposal own exactly one buffer and one atlas', () => {
  const device = mockDevice();
  const system = new CascadedShadowSystem(device, { cascades: 2, tileSize: 2048, pcss: false, strength: 0.5 });
  assert.equal(device.allocations.length, 0);
  const camera = new PerspectiveCamera();
  assert.equal(system.update(camera, sun).length, 2);
  system.init();
  assert.deepEqual(system.atlasTex.size, [4096, 4096]);
  assert.equal(system.atlasTex.format, 'depth32float');
  assert.equal(system.atlasTex.usage, GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING);
  assert.equal(system.atlasView.texture, system.atlasTex);
  assert.equal(system.sampler.compare, 'less-equal');
  assert.equal(system.sampler.minFilter, 'nearest');
  assert.equal(system.uniformBuffer.size, 320);
  assert.equal(system.uniformBuffer.usage, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
  assert.deepEqual(device.writes[0], { buffer: system.uniformBuffer, offset: 0, data: system.uniformData });
  assert.deepEqual(system.uniformData.slice(72), new Float32Array([2, 2048, 0.0008, 0.025, 0, 0.04, 0.12, 0.5]));
  system.update(camera, [0, 1, 0]);
  assert.equal(device.writes.length, 2);
  assert.notDeepEqual(device.writes[0].data, device.writes[1].data);
  assert.equal(device.allocations.length, 2);
  system.dispose();
  system.dispose();
  assert.ok(device.allocations.every(resource => resource.destroyed === 1));
  for (const key of ['atlasView', 'atlasTex', 'uniformBuffer', 'sampler']) assert.equal(system[key], null);
});

test('CSM releases both allocations if initialization cannot finish', () => {
  const device = mockDevice();
  device.createSampler = () => { throw new Error('sampler failed'); };
  const system = new CascadedShadowSystem(device);
  assert.throws(() => system.init(), /sampler failed/);
  assert.deepEqual(device.allocations.map(r => r.destroyed), [1, 1]);
});

test('CSM WGSL matches the CPU layout, rotates the PCSS and PCF disks and bounds every atlas tap', () => {
  const code = csm.CSM_SHADOW_WGSL;
  assert.match(code, /struct CsmUniforms\s*\{\s*lightVP: array<mat4x4f, 4>,\s*splits: vec4f,\s*texelSizes: vec4f,\s*params: vec4f,[^\n]*\s*pcssParams: vec4f,/);
  assert.match(code, /fn sampleCsmShadow\([\s\S]*csmTex: texture_depth_2d, csmSampler: sampler_comparison\) -> f32/);
  assert.match(code, /ignNoise\(pixelPos\)/);
  assert.match(code, /CSM_VOGEL = array<vec2f, 16>/);
  assert.match(code, /tileMin \+ halfTexel/);
  assert.match(code, /tileMax - halfTexel/);
  assert.equal((code.match(/clamp\(uv \+ csmVogelDisk\(i, rotation\).*?, lo, hi\)/g) || []).length, 2);
  assert.match(code, /i < 8u/);
  assert.match(code, /textureLoad\(csmTex/);
  assert.match(code, /receiver - averageBlocker/);
  assert.match(code, /taps = 16u/);
  assert.match(code, /taps = 9u/);
  assert.match(code, /textureSampleCompareLevel\(csmTex, csmSampler, sampleUv, receiver\)/);
  assert.match(code, /mix\(visibility, nextVisibility, smoothstep\(/);
});
