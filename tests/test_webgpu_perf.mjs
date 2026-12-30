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

function mockGL(t, ranges = true) {
  const calls = { active: 0, binds: 0, vaos: 0, culls: 0, images: 0, uploads: [], ranges: [], attributes: [], deleted: [] };
  const gl = new Proxy({
    TEXTURE0: 33984,
    isContextLost: () => false, getExtension: () => null,
    getParameter: key => key === gl.UNIFORM_BUFFER_OFFSET_ALIGNMENT ? 512 : 1,
    getShaderParameter: () => true, getProgramParameter: (_, key) => key === gl.LINK_STATUS,
    checkFramebufferStatus: () => gl.FRAMEBUFFER_COMPLETE,
    activeTexture() { calls.active++; }, bindTexture() { calls.binds++; }, texImage2D() { calls.images++; },
    bindVertexArray() { calls.vaos++; }, cullFace() { calls.culls++; },
    bindBufferRange: ranges ? (target, index, buffer, offset, size) => calls.ranges.push({ index, buffer, offset, size }) : undefined,
    bufferSubData(target, offset, data) { calls.uploads.push({ target, offset, data }); },
    vertexAttribPointer(index, n, type, normalized, stride, offset) { calls.attributes.push({ index, stride, offset }); },
    deleteBuffer(b) { calls.deleted.push(b); },
  }, { get(obj, key) {
    if (key in obj) return obj[key];
    if (/^[A-Z_0-9]+$/.test(key)) return key;
    return key.startsWith('create') ? () => ({}) : () => {};
  } });
  const events = {};
  const canvas = { width: 160, height: 100, getContext: () => gl,
    addEventListener(name, fn) { events[name] = fn; }, removeEventListener(name) { delete events[name]; } };
  const renderer = new T.WebGL2Renderer({ canvas, shadows: false, ssao: false, bloom: false, fxaa: false });
  t.after(() => renderer.dispose());
  function reset() {
    calls.active = calls.binds = calls.vaos = calls.culls = calls.images = 0;
    calls.uploads.length = calls.ranges.length = calls.attributes.length = calls.deleted.length = 0;
  }
  reset();
  return { renderer, calls, reset, events };
}

test('WebGL2 fixed draws cache textures, VAO and cull state and batch aligned object ranges', t => {
  const { renderer, calls, reset } = mockGL(t);
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(), box = new T.BoxGeometry();
  const palette = Array.from({ length: 6 }, (_, i) => new T.MeshStandardMaterial({ color: i + 1 }));
  for (let i = 0; i < 2500; i++) {
    const mesh = new T.Mesh(box, palette[i % 6]);
    mesh.position.x = i;
    scene.add(mesh);
  }
  // Two animated foreground objects, as in the GPU benchmark.
  const a = new T.Mesh(box, palette[0]), b = new T.Mesh(box, palette[1]);
  scene.add(a, b);
  renderer.render(scene, camera);
  reset();
  a.position.x = 4; b.position.x = 9;
  assert.equal(renderer.render(scene, camera).drawCalls, 2502);
  t.diagnostic(`2502 draws: ${calls.active} activeTexture, ${calls.binds} bindTexture, ${calls.vaos} VAO binds, ${calls.culls} cullFace, ${calls.uploads.length} bufferSubData`);
  assert.equal(calls.active, 0); assert.equal(calls.binds, 0);
  assert.equal(calls.vaos, 0); assert.equal(calls.culls, 0);
  assert.equal(calls.ranges.length, 2502);
  assert.ok(calls.ranges.every(({ index, buffer, offset, size }, i) => index === 1 && buffer === calls.ranges[0].buffer && offset === i * 1024 && size === 528));
  assert.equal(calls.uploads.length, 2, 'one Frame and one dirty ObjectData upload');
  const dirty = calls.uploads[1];
  assert.equal(dirty.offset, 2500 * 1024);
  assert.equal(dirty.data.byteLength, 1024 + 528);
  assert.equal(dirty.data[12], 4); assert.equal(dirty.data[256 + 12], 9);
  reset(); renderer.render(scene, camera);
  assert.equal(calls.uploads.length, 1, 'unchanged object slab must not upload');
});

test('WebGL2 updates a still-bound map, forgets disposed images and retains minimal GL fallback', t => {
  const { renderer, calls, reset } = mockGL(t, false);
  const map = new T.DataTexture(new Uint8Array([10, 20, 30, 255]), 1, 1);
  const mesh = new T.Mesh(new T.BoxGeometry(), new T.MeshStandardMaterial({ map }));
  const scene = new T.Scene().add(mesh), camera = new T.PerspectiveCamera();
  mesh.normalMatrix.getNormalMatrix = () => assert.fail('ordinary fixed mesh computed a CPU normal matrix');
  renderer.render(scene, camera);
  reset(); map.needsUpdate = true; renderer.render(scene, camera);
  assert.equal(calls.images, 1); assert.equal(calls.binds, 0);
  assert.equal(calls.uploads[1].data.byteLength, 528);
  reset(); map.dispose(); renderer.render(scene, camera);
  assert.ok(calls.binds > 0, 'fallback image must replace disposed map');
  let updates = 0;
  mesh.normalMatrix.getNormalMatrix = () => updates++;
  mesh.onBeforeRender = () => assert.equal(updates, 1);
  renderer.render(scene, camera);
});

test('WebGL2 restores fixed state after target switches, programmable passes and context restoration', t => {
  const { renderer, calls, reset, events } = mockGL(t);
  const geo = new T.BoxGeometry(), mesh = new T.Mesh(geo, new T.MeshBasicMaterial());
  const scene = new T.Scene().add(mesh), camera = new T.PerspectiveCamera();
  function checkRebind() {
    reset(); renderer.render(scene, camera);
    assert.ok(calls.binds > 0 && calls.vaos > 0 && calls.culls > 0);
    reset(); renderer.render(scene, camera);
    assert.equal(calls.binds + calls.vaos + calls.culls, 0);
  }
  renderer.render(scene, camera);
  const target = new T.WebGLRenderTarget(16, 16);
  renderer.setRenderTarget(target); renderer.setRenderTarget(null); target.dispose();
  checkRebind();
  const shader = new T.Mesh(geo, new T.ShaderMaterial({
    vertexShader: 'void main(){ gl_Position=vec4(position,1.); }', fragmentShader: 'void main(){ gl_FragColor=vec4(1.); }',
  }));
  scene.add(shader); renderer.render(scene, camera); scene.remove(shader);
  checkRebind();
  events.webglcontextlost({ preventDefault() {} }); events.webglcontextrestored({});
  checkRebind();
});

test('WebGL2 shares the object slab across shadow faces and includes shadow-only casters', t => {
  const { renderer, calls } = mockGL(t);
  renderer.shadows = renderer.frustumCulling = true;
  const light = new T.PointLight(), geo = new T.BoxGeometry(), mat = new T.MeshStandardMaterial();
  const front = new T.Mesh(geo, mat), behind = new T.Mesh(geo, mat);
  front.position.z = -4; behind.position.z = 4;
  light.castShadow = front.castShadow = behind.castShadow = true;
  const scene = new T.Scene().add(front, behind, light);
  const stats = renderer.render(scene, new T.PerspectiveCamera());
  assert.equal(stats.shadowDraws, 12); assert.equal(stats.drawCalls, 1);
  assert.equal(calls.uploads.length, 2);
  assert.deepEqual(calls.ranges.map(r => r.offset), [0, 1024, 0, 1024, 0, 1024, 0, 1024, 0, 1024, 0, 1024, 0]);
});

test('WebGL2 reads 80/96-byte packets in place, offsets firstInstance and releases only mesh-owned streams', t => {
  const { renderer, calls, reset } = mockGL(t);
  const geo = new T.BoxGeometry(), mat = new T.MeshBasicMaterial();
  const mesh = new T.InstancedMesh(geo, mat, 2), other = new T.InstancedMesh(geo, mat, 1);
  const scene = new T.Scene().add(other, mesh), camera = new T.PerspectiveCamera();
  const cmd = new Uint32Array([36, 1, 0, 0, 1]);
  renderer.render(scene, camera);
  assert.ok(mesh._packedView);
  assert.throws(() => mesh.setIndirect(new Uint8Array(72), cmd, 72), /Invalid Rattle/);
  assert.throws(() => mesh.setIndirect(new Uint8Array(96), cmd, 80), /Invalid Rattle/);
  for (const stride of [80, 96]) {
    const bytes = new Uint8Array(2 * stride + 16).subarray(16);
    const data = new Float32Array(bytes.buffer, bytes.byteOffset);
    data[stride / 4 + 12] = 17; data[stride / 4 + 17] = 0.5;
    mesh.setIndirect(bytes, cmd, stride);
    assert.equal(mesh.count, 2);
    assert.equal(mesh.getMatrixAt(1, new T.Matrix4()).elements[12], 17);
    assert.equal(mesh.getColorAt(1, new T.Color()).g, 0.5);
    reset(); renderer.render(scene, camera);
    assert.ok(calls.uploads.some(u => u.data === bytes));
    assert.deepEqual(calls.attributes.slice(-5), Array.from({ length: 5 }, (_, i) => ({ index: 5 + i, stride, offset: stride + 16 * i })));
  }
  const before = renderer.info.memory.buffers;
  scene.remove(mesh); mesh.dispose(); mesh.dispose();
  assert.equal(mesh._packed, null); assert.equal(mesh._packedView, null); assert.equal(mesh.indirect, null);
  assert.equal(calls.deleted.length, 3);
  assert.equal(renderer.info.memory.buffers, before - 3);
  assert.equal(renderer.render(scene, camera).drawCalls, 1);
});
