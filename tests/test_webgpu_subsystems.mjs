import assert from 'node:assert/strict';
import test from 'node:test';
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

function makeMockGpu() {
  const buffers = [], textures = [], dispatches = [], writes = [];
  const device = {
    createBuffer(desc) {
      const buf = { ...desc, destroyed: false, destroy() { this.destroyed = true; } };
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
    createShaderModule(desc) { return { label: desc.label, code: desc.code }; },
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
    clearBuffer() {},
  };
  return { device, encoder, buffers, textures, dispatches, writes };
}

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
