import assert from 'node:assert/strict';
import test from 'node:test';
import * as SHIM from '../src/threejs_shim.mjs';
import { agxTonemapWGSL, agxTonemapGLSL, PBR_IBL_WGSL, agxEvalCpu } from '../src/webgpu_color_science.mjs';
import { spaceSkyHelpersGLSL, spaceSkyHelpersWGSL, blackbodyStarRgb } from '../src/webgpu_space_sky.mjs';
import { WebGpuIblSystem, IBL_BRDF_LUT_SIZE } from '../src/webgpu_ibl.mjs';
import { WebGpuLightingCompute } from '../src/webgpu_lighting_compute.mjs';
import { WebGpuVolumetricFog, VOLUMETRIC_UNIFORM_BYTES } from '../src/webgpu_volumetrics.mjs';

globalThis.GPUBufferUsage ??= {
  MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32,
  UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512
};
globalThis.GPUTextureUsage ??= {
  COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16
};
globalThis.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };

function makeComputeMockDevice() {
  const buffers = [], textures = [], pipelines = [], dispatches = [], writes = [];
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
        destroy() { this.destroyed = true; }
      };
      textures.push(tex);
      return tex;
    },
    createSampler(desc) { return { desc }; },
    createShaderModule(desc) { return { label: desc.label, code: desc.code }; },
    createBindGroupLayout(desc) { return { label: desc.label, entries: desc.entries }; },
    createPipelineLayout(desc) { return { label: desc.label, bindGroupLayouts: desc.bindGroupLayouts }; },
    createBindGroup(desc) { return { layout: desc.layout, entries: desc.entries }; },
    createComputePipeline(desc) {
      const p = { label: desc.label, desc };
      pipelines.push(p);
      return p;
    },
    queue: {
      writeBuffer(buf, off, data) { writes.push({ buf, off, byteLength: data?.byteLength || 0 }); },
      writeTexture() {}
    }
  };
  const encoder = {
    beginComputePass(desc) {
      const rec = { label: desc?.label || '', pipe: null, x: 0, y: 0, z: 0 };
      return {
        setPipeline(p) { rec.pipe = p; },
        setBindGroup() {},
        dispatchWorkgroups(x, y = 1, z = 1) { rec.x = x; rec.y = y; rec.z = z; dispatches.push(rec); },
        end() {}
      };
    }
  };
  return { device, encoder, buffers, textures, pipelines, dispatches, writes };
}

test('Photoreal Color Science: AgX WGSL/GLSL + CPU monotonicity & highlight hue compression', () => {
  const wgsl = agxTonemapWGSL({ punchy: true });
  const glsl = agxTonemapGLSL({ punchy: true });
  assert.match(wgsl, /fn agxTonemapLinear/);
  assert.match(glsl, /vec3 agxTonemapLinear/);
  assert.match(PBR_IBL_WGSL, /fn evalSplitSumSpecularIbl/);
  assert.match(PBR_IBL_WGSL, /fn evalFoliageTranslucency/);
  assert.match(PBR_IBL_WGSL, /fn evalHullMicroDetail/);
  assert.match(PBR_IBL_WGSL, /fn evalRockMicroDetail/);
  assert.match(PBR_IBL_WGSL, /fn deriveArmoredInfantryPbr/);
  assert.match(PBR_IBL_WGSL, /fn evalTerrainMicroGrit/);

  const skyGlsl = spaceSkyHelpersGLSL();
  const skyWgsl = spaceSkyHelpersWGSL();
  // Verify no reversed smoothstep(hi, lo, dist) undefined behavior in GLSL or WGSL.
  assert.ok(!/smoothstep\(\s*0\.3[024]\s*,\s*0\.0?[6814]/.test(skyGlsl), 'GLSL space sky must not use reversed smoothstep');
  assert.ok(!/smoothstep\(\s*0\.3[024]\s*,\s*0\.0?[6814]/.test(skyWgsl), 'WGSL space sky must not use reversed smoothstep');
  assert.match(skyGlsl, /vec3 rtEvalPhotorealSpaceSky/);
  assert.match(skyWgsl, /fn rtEvalPhotorealSpaceSky/);
  const hotStar = blackbodyStarRgb(1.0);
  const coolStar = blackbodyStarRgb(0.0);
  assert.ok(hotStar[2] > hotStar[0], 'O/B hot star should be blue-white');
  assert.ok(coolStar[0] > coolStar[2], 'M cool star should be warm amber');

  // Black stays near zero, monotonic grey ramp stays strictly increasing & bounded in [0, 1].
  const black = agxEvalCpu(0, 0, 0, 1);
  assert.ok(black[0] < 0.001 && black[1] < 0.001 && black[2] < 0.001);
  let prev = -1;
  for (const v of [0.02, 0.18, 0.5, 1.0, 2.5, 8.0, 20.0]) {
    const out = agxEvalCpu(v, v, v, 1);
    assert.ok(out[0] > prev && out[0] <= 1.0, `Expected monotonic AgX at ${v}, got ${out[0]} vs ${prev}`);
    prev = out[0];
  }
  // Intense saturated HDR red laser/blast desaturates cleanly toward incandescent core (no clipping hue twist).
  const hotRed = agxEvalCpu(12.0, 0.3, 0.1, 1);
  assert.ok(hotRed[0] > hotRed[1] && hotRed[1] > 0.25, `Expected AgX highlight rolloff on hot red, got ${hotRed}`);
  // Shim export count invariant remains strictly 626.
  assert.equal(Object.keys(SHIM).length, 626);
});

test('Photoreal WebGpuIblSystem: generates BRDF LUT once, caches procedural sky PMREM, and disposes cleanly', () => {
  const { device, encoder, buffers, textures, dispatches } = makeComputeMockDevice();
  const ibl = new WebGpuIblSystem(device, { skyFaceSize: 32 });
  assert.equal(ibl.enabled, true);
  assert.equal(ibl.lutSize, IBL_BRDF_LUT_SIZE);

  // First update runs BRDF LUT + procedural sky PMREM.
  assert.equal(ibl.updateProceduralSky(encoder, { sunDir: [0.4, -0.5, 0.75] }), true);
  assert.equal(dispatches.length, 2);
  assert.equal(dispatches[0].label, 'rt-ibl-brdf');
  assert.equal(dispatches[1].label, 'rt-ibl-sky');

  // Unchanged sky inputs skip redundant compute dispatch (0 ms steady-state cost!).
  assert.equal(ibl.updateProceduralSky(encoder, { sunDir: [0.4, -0.5, 0.75] }), true);
  assert.equal(dispatches.length, 2);

  // Changed sky inputs re-dispatch procedural sky PMREM without regenerating BRDF LUT.
  assert.equal(ibl.updateProceduralSky(encoder, { sunDir: [-0.3, 0.4, 0.85], nightFactor: 0.9 }), true);
  assert.equal(dispatches.length, 3);
  assert.equal(dispatches[2].label, 'rt-ibl-sky');

  // Weather-aware cloud cover / lightning / volcanic glow changes trigger PMREM refresh cleanly.
  assert.equal(ibl.updateProceduralSky(encoder, {
    sunDir: [-0.3, 0.4, 0.85], nightFactor: 0.9, cloudCover: 0.85, lightningFlash: 1.1, volcanicGlow: 0.4, flashDir: [0.3, 0.4, 0.8],
  }), true);
  assert.equal(dispatches.length, 4);
  assert.equal(dispatches[3].label, 'rt-ibl-sky');

  ibl.dispose();
  assert.ok(buffers.every(b => b.destroyed), 'All IBL GPUBuffers must be destroyed on dispose');
  assert.ok(textures.every(t => t.destroyed), 'All IBL GPUTextures must be destroyed on dispose');
});

test('Photoreal WebGpuLightingCompute: dispatches GTAO+SSGI, denoise, SSR, and auto-exposure with zero leaks', () => {
  const { device, encoder, buffers, textures, dispatches } = makeComputeMockDevice();
  const lc = new WebGpuLightingCompute(device);
  assert.equal(lc.enabled, true);

  const id16 = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
  const depthView = { fake: 'depth' }, colorView = { fake: 'color' };
  const ok = lc.dispatch(encoder, depthView, colorView, 1280, 720, 4, {
    invViewProj: id16,
    viewProj: id16,
    projectionMatrix: id16,
    cameraPosition: [10, 20, 80],
    wetFactor: 0.5
  });
  assert.equal(ok, true);
  assert.deepEqual(
    dispatches.map(d => d.label),
    ['rt-gtao-ssgi', 'rt-gtao-denoise', 'rt-ssr', 'rt-autoexp-hist', 'rt-autoexp-adapt']
  );
  assert.equal(lc.halfW, 640);
  assert.equal(lc.halfH, 360);
  assert.ok(lc.outputView && lc.ssrView && lc.exposureBuf);

  // Resize replaces half-res textures cleanly without leaking old ones.
  const prevCount = textures.length;
  lc.dispatch(encoder, depthView, colorView, 1920, 1080, 4, {
    invViewProj: id16, viewProj: id16, projectionMatrix: id16
  });
  assert.equal(lc.halfW, 960);
  assert.equal(lc.halfH, 540);
  for (let i = 0; i < prevCount; i++) assert.equal(textures[i].destroyed, true);

  lc.dispose();
  assert.ok(buffers.every(b => b.destroyed), 'All lighting compute buffers must be destroyed');
  assert.ok(textures.every(t => t.destroyed), 'All lighting compute textures must be destroyed');
});

test('Photoreal WebGpuVolumetricFog: dispatches CSM shadow-mapped froxel inject + integrate and disposes cleanly', () => {
  const { device, encoder, buffers, textures, dispatches, writes } = makeComputeMockDevice();
  const vol = new WebGpuVolumetricFog(device);
  assert.equal(vol.enabled, true);

  const id16 = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
  vol.setCsmView({ fake: 'csm-array' });
  const ok = vol.dispatch(encoder, id16, id16, [0, 0, 120], {
    csmEnabled: true,
    csmMatrices: [id16, id16, id16],
    sunDir: [0.4, -0.5, 0.75],
    blasts: [{ x: 10, y: 20, z: 5, radius: 40, r: 1, g: 0.6, b: 0.2, intensity: 1.8 }],
    wakes: [{ x: 4, y: 8, z: 2, radius: 18 }],
    boltColumn: { x: -20, y: 15, z: 10, flash: 0.9 },
    cloudCover: 0.6,
    volcanicGlow: 0.25,
  });
  assert.equal(ok, true);
  assert.deepEqual(dispatches.map(d => d.label), ['froxel-inject', 'froxel-integrate']);
  assert.equal(writes[writes.length - 1].byteLength, VOLUMETRIC_UNIFORM_BYTES);

  vol.dispose();
  assert.ok(buffers.every(b => b.destroyed), 'All volumetric buffers must be destroyed');
  assert.ok(textures.every(t => t.destroyed), 'All volumetric textures must be destroyed');
});
