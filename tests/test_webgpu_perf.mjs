import assert from 'node:assert/strict';
import test from 'node:test';
import * as T from 'three-rattle';
import { frameFor, objectData } from '../src/renderer_common.mjs';
import { WebGpuLightingCompute } from '../src/webgpu_lighting_compute.mjs';
import { WebGpuVolumetricFog } from '../src/webgpu_volumetrics.mjs';
import { WorldSdfLighting, bakeWorldSdf } from 'three-rattle/world-sdf';
import { ClusteredForwardSystem } from 'three-rattle/clustered-lighting';

globalThis.GPUBufferUsage ??= {
  MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32,
  UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512,
};
globalThis.GPUTextureUsage ??= {
  COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16,
};
globalThis.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };

function makeTrackedGpu() {
  let bindGroups = 0, writes = 0;
  const dispatches = [];
  const device = {
    createBuffer(desc) { return { ...desc, destroyed: false, destroy() { this.destroyed = true; } }; },
    createTexture(desc) {
      return {
        ...desc,
        destroyed: false,
        createView(v) { return { texture: this, viewDesc: v || null }; },
        destroy() { this.destroyed = true; },
      };
    },
    createSampler(desc) { return { desc }; },
    createShaderModule(desc) { return { label: desc.label, code: desc.code }; },
    createBindGroupLayout(desc) { return { label: desc.label, entries: desc.entries }; },
    createPipelineLayout(desc) { return { label: desc.label, bindGroupLayouts: desc.bindGroupLayouts }; },
    createBindGroup(desc) { bindGroups++; return { layout: desc.layout, entries: desc.entries }; },
    createComputePipeline(desc) { return { label: desc.label, desc }; },
    queue: {
      writeBuffer() { writes++; },
      writeTexture() {},
      submit() {},
    },
  };
  const encoder = {
    beginComputePass(desc) {
      const rec = { label: desc?.label || '', x: 0, y: 0, z: 0 };
      return {
        setPipeline() {},
        setBindGroup() {},
        dispatchWorkgroups(x, y = 1, z = 1) { rec.x = x; rec.y = y; rec.z = z; dispatches.push(rec); },
        end() {},
      };
    },
    copyTextureToTexture() {},
    copyBufferToBuffer() {},
  };
  return {
    device,
    encoder,
    dispatches,
    get bindGroups() { return bindGroups; },
    get writes() { return writes; },
    resetCounters() { bindGroups = 0; writes = 0; dispatches.length = 0; },
  };
}

test('WebGpuLightingCompute: caches bind groups (0/frame steady), stabilizes ssrView, skips dry/space SSR, and amortizes auto-exposure', () => {
  const gpu = makeTrackedGpu();
  const sys = new WebGpuLightingCompute(gpu.device);
  const depthView = { tag: 'depth' }, colorView = { tag: 'color' };
  const cam = new T.PerspectiveCamera(45, 16 / 9, 1, 2000);
  cam.position.set(0, 40, 80); cam.lookAt(0, 0, 0); cam.updateMatrixWorld(true);
  const vp = new T.Matrix4().multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse);
  const invVp = vp.clone().invert();
  const baseOpts = {
    viewProj: vp.elements, invViewProj: invVp.elements,
    projectionMatrix: cam.projectionMatrix.elements,
    near: 1, far: 2000, cameraPosition: [0, 40, 80],
    sunView: [0.4, 0.5, 0.7, 22], wetFactor: 0.8, waterLevel: 0, space: false, dt: 0.016,
  };

  // Frame 0 allocates cached bind groups once
  assert.equal(sys.dispatch(gpu.encoder, depthView, colorView, 1280, 720, 1, baseOpts), true);
  const stableSsrView = sys.ssrView;
  assert.ok(stableSsrView);

  // Frame 1 (steady wet land): 0 bind groups allocated, ssrView identity unchanged, auto-exposure skipped (cadence=2)
  gpu.resetCounters();
  assert.equal(sys.dispatch(gpu.encoder, depthView, colorView, 1280, 720, 1, baseOpts), true);
  assert.equal(gpu.bindGroups, 0, 'steady frame must allocate zero GPUBindGroups');
  assert.equal(sys.ssrView, stableSsrView, 'ssrView handle must stay stable across frames');
  assert.ok(!gpu.dispatches.some(d => d.label === 'rt-autoexp-hist'), 'auto-exposure should run every 2nd frame by default');

  // Dry daytime land / space: clears once, then skips SSR pass completely (0 SSR dispatches)
  assert.equal(sys.dispatch(gpu.encoder, depthView, colorView, 1280, 720, 1, { ...baseOpts, wetFactor: 0, waterLevel: -1e8 }), true);
  gpu.resetCounters();
  assert.equal(sys.dispatch(gpu.encoder, depthView, colorView, 1280, 720, 1, { ...baseOpts, wetFactor: 0, waterLevel: -1e8 }), true);
  assert.equal(gpu.bindGroups, 0);
  assert.ok(!gpu.dispatches.some(d => d.label.startsWith('rt-ssr')), 'dry daytime land must skip SSR dispatch');

  // Quality tiers pack into uniform without error
  assert.equal(sys.dispatch(gpu.encoder, depthView, colorView, 1280, 720, 1, { ...baseOpts, quality: 'performance' }), true);
  assert.equal(sys.uniformData[55], 4, 'performance land tier should pack qTier=2 (bits 1..2)');
  sys.dispose();
});

test('WebGpuVolumetricFog: enables temporal checkerboard froxel injection on steady frames', () => {
  const gpu = makeTrackedGpu();
  const fog = new WebGpuVolumetricFog(gpu.device, { width: 32, height: 18, depth: 16 });
  const cam = new T.PerspectiveCamera(45, 16 / 9, 1, 1500);
  cam.position.set(0, 30, 60); cam.lookAt(0, 0, 0); cam.updateMatrixWorld(true);
  const vp = new T.Matrix4().multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse);
  const invVp = vp.clone().invert();

  // Frame 0 (camera cut): checkerboard bit (2) is off
  assert.equal(fog.dispatch(gpu.encoder, invVp.elements, vp.elements, [0, 30, 60], { time: 0 }), true);
  assert.equal(fog.uniformData[184] & 2, 0);

  // Frame 1 (steady): checkerboard bit (2) is enabled
  assert.equal(fog.dispatch(gpu.encoder, invVp.elements, vp.elements, [0, 30, 60], { time: 0.016 }), true);
  assert.equal(fog.uniformData[184] & 2, 2);
  fog.dispose();
});

test('WorldSdfLighting & ClusteredForwardSystem skip redundant steady-state GPU dispatches', () => {
  const gpu = makeTrackedGpu();
  const sdf = bakeWorldSdf({ width: 16, height: 16, heights: new Float32Array(256) }, [], { nx: 16, ny: 16, nz: 8, cellSize: 10 });
  const worldSdf = new WorldSdfLighting(gpu.device, { nx: 16, ny: 16, nz: 8, giNx: 8, giNy: 8, giNz: 4 });
  worldSdf.setSdf(sdf);

  gpu.resetCounters();
  assert.equal(worldSdf.dispatch(gpu.encoder, { sunDir: [0.3, 0.4, 0.85] }), true);
  assert.equal(gpu.dispatches.length, 1);

  // Second steady call with identical lighting & clean SDF skips dispatch & writeBuffer
  gpu.resetCounters();
  assert.equal(worldSdf.dispatch(gpu.encoder, { sunDir: [0.3, 0.4, 0.85] }), true);
  assert.equal(gpu.dispatches.length, 0);
  assert.equal(gpu.writes, 0);

  // Changing sunDir re-dispatches
  assert.equal(worldSdf.dispatch(gpu.encoder, { sunDir: [0.5, 0.2, 0.84] }), true);
  assert.equal(gpu.dispatches.length, 1);
  worldSdf.dispose();

  const clustered = new ClusteredForwardSystem(gpu.device);
  const cam = new T.PerspectiveCamera(45, 16 / 9, 1, 1000);
  cam.position.set(0, 10, 40); cam.lookAt(0, 0, 0); cam.updateMatrixWorld(true);
  const lights = [{ x: 0, y: 2, z: 0, radius: 15, r: 1, g: 0.5, b: 0.2 }];
  clustered.setLights(lights);
  gpu.resetCounters();
  assert.equal(clustered.dispatch(gpu.encoder, cam), true);
  assert.equal(gpu.dispatches.length, 1);

  // Re-setting identical lights and dispatching with same camera skips GPU upload + dispatch
  gpu.resetCounters();
  clustered.setLights(lights);
  assert.equal(clustered.dispatch(gpu.encoder, cam), true);
  assert.equal(gpu.writes, 0);
  assert.equal(gpu.dispatches.length, 0);

  // Moving camera triggers dispatch
  cam.position.x += 5; cam.updateMatrixWorld(true);
  assert.equal(clustered.dispatch(gpu.encoder, cam), true);
  assert.equal(gpu.dispatches.length, 1);
  clustered.dispose();
});

test('renderer_common: normalMap repeat/offset packing and opt-in frustumCulling preserve off-screen shadow casters', () => {
  const normalTex = new T.DataTexture(new Uint8Array([128, 128, 255, 255]), 1, 1);
  normalTex.repeat.set(16, 24);
  normalTex.offset.set(0.25, -0.5);
  const mat = new T.MeshStandardMaterial({ normalMap: normalTex });
  const m = new T.Mesh(new T.BoxGeometry(2, 2, 2), mat);
  const packed = objectData(m);
  assert.equal(packed[32], 16);
  assert.equal(packed[33], 24);
  assert.equal(packed[114], 0.25);
  assert.equal(packed[115], -0.5);

  const scene = new T.Scene();
  const cam = new T.PerspectiveCamera(50, 16 / 9, 0.5, 100);
  cam.position.set(0, 0, 20); cam.lookAt(0, 0, 0); cam.updateMatrixWorld(true);
  const inView = new T.Mesh(new T.BoxGeometry(2, 2, 2), mat);
  inView.position.set(0, 0, 0); inView.castShadow = true;
  const behindCam = new T.Mesh(new T.BoxGeometry(2, 2, 2), mat);
  behindCam.position.set(0, 0, 60); behindCam.castShadow = true;
  const sun = new T.DirectionalLight(0xffffff, 2);
  sun.position.set(10, 20, 10); sun.castShadow = true;
  scene.add(inView, behindCam, sun);

  const fCulled = frameFor(scene, cam, true, -1, { backend: 'webgpu', frustumCulling: true });
  assert.deepEqual(fCulled.opaque, [inView], 'off-screen mesh should be culled from main opaque pass');
  assert.equal(fCulled.casters.length, 2, 'off-screen shadow caster must still be kept in shadow casters');
  assert.deepEqual(fCulled.offscreenCasters, [behindCam]);
});
