import test from 'node:test';
import assert from 'node:assert/strict';
import { WebGpuBloomCompute } from '../src/webgpu_bloom_compute.mjs';

test('WebGpuBloomCompute dispatches Karis Kawase pyramid + streak with zero leaks and clean resize/dispose', () => {
  const prevStage = globalThis.GPUShaderStage;
  const prevBuf = globalThis.GPUBufferUsage;
  const prevTex = globalThis.GPUTextureUsage;
  const flags = new Proxy({}, { get: () => 1 });
  Object.assign(globalThis, { GPUShaderStage: flags, GPUBufferUsage: flags, GPUTextureUsage: flags });

  const live = new Set();
  const dispatches = [];
  const written = [];
  const mkRes = desc => {
    const r = { ...desc, createView: () => ({ label: desc.label }), destroy() { assert.ok(live.delete(r)); } };
    live.add(r);
    return r;
  };
  let bgCreated = 0;
  const device = {
    createBindGroupLayout: d => d,
    createPipelineLayout: d => d,
    createShaderModule: d => d,
    createComputePipeline: d => ({ label: d.label }),
    createSampler: d => d,
    createBuffer: mkRes,
    createTexture: mkRes,
    createBindGroup: d => { bgCreated++; return d; },
    queue: { writeBuffer: (_buf, _off, data) => written.push(data.byteLength) }
  };
  const encoder = {
    beginComputePass({ label }) {
      return {
        setPipeline() {},
        setBindGroup() {},
        dispatchWorkgroups(x, y) { assert.ok(x > 0 && y > 0); dispatches.push([label, x, y]); },
        end() {}
      };
    }
  };

  try {
    const bloom = new WebGpuBloomCompute(device);
    assert.equal(bloom.enabled, true);
    const srcView = { id: 'src' };
    assert.equal(bloom.dispatch(encoder, srcView, 1920, 1080, { bloom: true, streak: true, cutoff: 0.9, mode: 2 }), true);
    assert.equal(dispatches.length, 7);
    assert.equal(written.length, 1);
    assert.equal(bgCreated, 7);
    assert.ok(bloom.bloomView && bloom.streakView);

    // Steady frame reuses all cached bind groups and textures.
    dispatches.length = 0;
    assert.equal(bloom.dispatch(encoder, srcView, 1920, 1080, { bloom: true, streak: false }), true);
    assert.equal(dispatches.length, 6);
    assert.equal(bgCreated, 7);

    // Resize releases old textures cleanly and recreates at new dimensions.
    assert.equal(bloom.dispatch(encoder, srcView, 1280, 720, { bloom: true, streak: false }), true);
    assert.equal(bloom.w, 1280);
    assert.equal(bloom.h, 720);
    assert.equal(bgCreated, 14);

    bloom.dispose();
    assert.equal(live.size, 0);
    assert.equal(bloom.dispatch(encoder, srcView, 1280, 720), false);
  } finally {
    globalThis.GPUShaderStage = prevStage;
    globalThis.GPUBufferUsage = prevBuf;
    globalThis.GPUTextureUsage = prevTex;
  }
});
