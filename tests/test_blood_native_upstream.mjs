import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import * as RT from '../src/threejs_shim.mjs';
import { engine, bloodEngine, initRattleEngine, initBloodEngine, getCompiledBloodModule } from '../src/engine_abi.mjs';

const BLOOD_WASM_PATH = new URL('../wasm/threert_blood.wasm', import.meta.url);
const bloodBytes = fs.readFileSync(BLOOD_WASM_PATH);
const compiledBlood = new WebAssembly.Module(bloodBytes);
const compiledCompat = new WebAssembly.Module(fs.readFileSync(new URL('../wasm/threert_engine.wasm', import.meta.url)));

async function attachBlood(t) {
  t.after(() => RT.initRattleEngine(null));
  return initBloodEngine(compiledBlood, { required: true });
}

test('strict Blood failures never request the compatibility WASM, even when optional', async t => {
  await initBloodEngine(null);
  t.after(() => RT.initRattleEngine(null));
  const requests = [];
  t.mock.method(globalThis, 'fetch', async url => {
    requests.push(String(url));
    return new Response(null, { status: 404 });
  });
  for (const opts of [{ bloodOnly: true }, { mode: 'blood' }]) {
    await assert.rejects(RT.initRattleEngine(undefined, { ...opts, required: true }), /Blood.*404/i);
    assert.equal(await RT.initRattleEngine(undefined, opts), null);
    assert.equal(engine, null);
    assert.equal(bloodEngine, null);
  }
  assert.equal(requests.length, 4);
  for (const url of requests) assert.match(url, /threert_blood\.wasm$/);
  const compat = new WebAssembly.Instance(compiledCompat).exports;
  assert.equal(await RT.initRattleEngine(compat, { bloodOnly: true, blood: false }), null);
  await assert.rejects(RT.initRattleEngine(compat, { mode: 'blood', blood: false, required: true }), /Blood.*disabled/);
  assert.equal(engine, null);
  const bw = await RT.initRattleEngine(undefined, { mode: 'blood', blood: compiledBlood, required: true });
  assert.equal(bw, bloodEngine);
  assert.equal(engine, null);
  assert.equal(await RT.initRattleEngine(compat, { mode: 'compat', required: true }), compat);
  assert.equal(bloodEngine, null);
  assert.equal(await RT.initRattleEngine(compat, { mode: 'auto', blood: compiledBlood, required: true }), compat);
  assert.ok(bloodEngine?.blood_alloc);
  assert.equal(requests.length, 4);
});

test('fast half conversion matches Blood words for small, offset and full random bit arrays', async t => {
  const { float32ToFloat16Fast } = await import('three-rattle/blood');
  const bw = await attachBlood(t);
  assert.equal(typeof bw.blood_f32_to_f16, 'function');
  const words = new Uint32Array(514);
  let seed = 0x87654321;
  for (let i = 0; i < words.length; i++) words[i] = seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
  words.set([0, 0x80000000, 1, 0x337fffff, 0x33800000, 0x387fffff, 0x38800000,
    0x3f801fff, 0x477fe000, 0x47800000, 0xff7fffff, 0x7f800000, 0xff800000,
    0x7fc00000, 0xffa34567, 0x7f800001, 0x80000001], 1);
  const src = new Float32Array(words.buffer, 4, 512);
  const expected = float32ToFloat16Fast(src);
  assert.deepEqual([...expected.slice(0, 13)], [0, 32768, 0, 0, 1, 1023, 1024, 0x3c00, 0x7bff, 0x7bff, 0xfbff, 0x7c00, 0xfc00]);
  for (const n of [1, 17, 31]) {
    const start = n === 1 ? 7 : 0;
    assert.deepEqual(float32ToFloat16Fast(src.subarray(start, start + n)), expected.slice(start, start + n));
  }
  await initBloodEngine(null);
  for (const n of [17, 512]) {
    const input = src.subarray(0, n);
    assert.deepEqual(float32ToFloat16Fast(input), expected.slice(0, n));
  }
  assert.deepEqual(float32ToFloat16Fast(src.subarray(32, 49)), expected.slice(32, 49));
});

test('Lazy Theta* repairs blocked parents before closing nodes, including the goal', async t => {
  const { GridNavMap } = await import('three-rattle/grid-nav');
  const map = new GridNavMap(128);
  for (let y = 10; y < 118; y++) {
    if (y % 24 >= 3) map.setBlocked(42, y, true);
    if ((y + 12) % 28 >= 3) map.setBlocked(86, y, true);
  }
  const route = () => {
    const path = map.findPath(4, 64, 122, 64, { mode: 'theta', maxExpansions: 4096 });
    assert.deepEqual(path?.[0], { x: 4, y: 64 });
    assert.deepEqual(path.at(-1), { x: 122, y: 64 });
    for (let i = 1; i < path.length; i++) {
      const a = path[i - 1], b = path[i];
      assert.ok(map.hasLineOfSight(a.x, a.y, b.x, b.y), `blocked segment ${i}`);
    }
    return path;
  };
  const bw = await attachBlood(t);
  assert.equal(typeof bw.blood_lazy_theta_find_path, 'function');
  const expected = route();
  await initBloodEngine(null);
  assert.deepEqual(route(), expected);
  const corner = new GridNavMap(5);
  corner.setBlocked(1, 0, true);
  corner.setBlocked(0, 1, true);
  assert.equal(corner.findPath(0, 0, 4, 4, { mode: 'theta' }), null);
});

test('64-agent fused crowd matches Blood for the benchmark ring and mixed classes, teams and steering flags', async t => {
  const { Crowd2D } = await import('three-rattle/crowd2d');
  const crowd = new Crowd2D();
  const ring = Array.from({ length: 64 }, (_, i) => {
    const a = i * Math.PI / 32, x = Math.cos(a), y = Math.sin(a);
    return { id: i + 1, x: 45 * x, y: 45 * y, vx: -14 * x, vy: -14 * y,
      prefVx: -14 * x, prefVy: -14 * y, radius: 3.5, maxSpeed: 16, cls: 5, team: i & 1 };
  });
  const mixed = ring.map((a, i) => ({ ...a, x: (i % 8) * 4, y: (i >> 3) * 4,
    cls: i % 5 ? 5 : 8, team: i % 7 ? i & 1 : -1, moving: i % 4 !== 0, wantSteer: i % 11 !== 0,
    radius: i % 5 ? 3.5 : 18, heading: 0.4, vx: i % 4 ? a.vx : 0, vy: i % 4 ? a.vy : 0 }));
  const hazards = [{ x: 0, y: 0, radius: 14 }, { x: 18, y: -12, radius: 10 }];
  for (const agents of [ring, mixed]) {
    const opts = agents === ring ? {} : { horizonInf: 0.85, horizonVeh: 1.8, maxForce: 4 };
    const bw = await attachBlood(t);
    assert.equal(typeof bw.blood_land_crowd_step, 'function');
    const expected = crowd.stepFused(agents, hazards, opts).slice();
    await initBloodEngine(null);
    const actual = crowd.stepFused(agents, hazards, opts);
    assert.equal(actual.length, 64 * 6);
    for (let i = 0; i < actual.length; i += 6) {
      assert.equal(actual[i + 5], expected[i + 5], `agent ${i / 6} flags`);
      assert.equal(actual[i + 2], expected[i + 2], `agent ${i / 6} ORCA lines`);
      for (const k of [0, 1, 3, 4]) assert.ok(Math.abs(actual[i + k] - expected[i + k]) < 1e-4,
        `agent ${i / 6} field ${k}: ${actual[i + k]} vs ${expected[i + k]}`);
    }
  }
});

test('SoA resolves reversed parent chains, rejects cycles and detaches recycled parents', async t => {
  const scene = new RT.RattleSoaScene({ engine: await attachBlood(t) });
  t.after(() => scene.dispose());
  const child = scene.spawn(), mid = scene.spawn(), root = scene.spawn();
  assert.ok(scene.setParent(child, mid));
  assert.ok(scene.setParent(mid, root));
  scene.setTransform(root, 10, 0, 0, 0, 0, 0, 1, 2, 3, 4);
  scene.setTransform(mid, 0, 3, 0);
  scene.setTransform(child, 1, 0, 2);
  scene.updateAndCull(new Float32Array(24));
  assert.deepEqual([...scene.worldMatricesView().slice(12, 15)], [12, 9, 8]);
  assert.equal(scene.setParent(root, child), false);
  assert.equal(scene.setParent(root, root), false);
  scene.despawn(mid);
  assert.equal(scene.spawn(), mid);
  scene.setTransform(mid, 20, 20, 20);
  scene.updateAndCull(new Float32Array(24));
  assert.deepEqual([...scene.worldMatricesView().slice(12, 15)], [1, 0, 2]);
});

test('despawned SoA slots never hit ray, ray batch or box queries (SIMD and scalar tail)', async t => {
  const scene = new RT.RattleSoaScene({ engine: await attachBlood(t) });
  t.after(() => scene.dispose());
  for (let i = 0; i < 5; i++) scene.setTransform(scene.spawn(), i * 10, 0, 0);
  const planes = new Float32Array(24);
  scene.updateAndCull(planes);
  scene.buildQbvh();
  for (const i of [0, 4]) assert.ok(scene.despawn(i));
  for (let pass = 0; pass < 2; pass++) {
    if (pass) scene.updateAndCull(planes);
    assert.equal(scene.buildQbvh(), 3);
    assert.equal(scene.raycast([0, 0, 5], [0, 0, -1]), null);
    assert.deepEqual([...scene.raycastBatch([40, 0, 5, 0, 0, -1, 20, 0, 5, 0, 0, -1]).ids], [-1, 2]);
    assert.deepEqual([...scene.queryBox([-1e31, -1e31, -1e31], [1e31, 1e31, 1e31])], [1, 2, 3]);
  }
});

test('Blood rig derives omitted inverse binds from rest-world matrices and retains them across poses', async t => {
  const bw = await attachBlood(t), compat = new WebAssembly.Instance(compiledCompat).exports;
  for (const parents of [[-1, 0, 1], [1, 2, -1]]) {
    const localMatrices = [new RT.Matrix4().makeTranslation(3, -1, 0),
      new RT.Matrix4().makeScale(2, 4, 1), new RT.Matrix4().makeTranslation(-6, 3, 5)];
    const rigs = [bw, compat].map(engine => new RT.RattleRig(parents, { engine, localMatrices }));
    t.after(() => rigs.forEach(r => r.dispose()));
    for (const rig of rigs) rig.update();
    const check = () => {
      for (const view of ['worldMatricesView', 'paletteView']) {
        const a = rigs[0][view](), b = rigs[1][view]();
        assert.equal(a.length, 48);
        for (let i = 0; i < a.length; i++) assert.ok(Math.abs(a[i] - b[i]) < 1e-5, `${view}[${i}]: ${a[i]} vs ${b[i]}`);
      }
    };
    check();
    for (const rig of rigs) rig.setLocals([new RT.Matrix4().makeTranslation(1, 2, 3)], 1).update();
    check();
  }
});

test('matrix batches preserve writes across memory.grow between unit, job and run calls', async t => {
  const bw = await attachBlood(t);
  const batch = new RT.RattleMatrixBatch();
  t.after(() => batch.dispose());
  const slot = batch.slot();
  batch.setLocal(slot, new RT.Matrix4().makeTranslation(0, 7, 0).elements);
  batch.begin();
  batch.add(batch.addUnit(new RT.Matrix4().elements), -1, 0);
  bw.memory.grow(1);
  const second = batch.addUnit(new RT.Matrix4().makeTranslation(5, 0, 0).elements);
  bw.memory.grow(1);
  batch.add(second, slot, 1);
  bw.memory.grow(1);
  assert.deepEqual([...batch.run().slice(28, 31)], [5, 7, 0]);
  // A backend change after growth also requires fresh views when migrating jobs.
  bw.memory.grow(1);
  await initBloodEngine(null);
  assert.deepEqual([...batch.run().slice(28, 31)], [5, 7, 0]);
  await initBloodEngine(bw, { required: true });
  assert.deepEqual([...batch.run().slice(28, 31)], [5, 7, 0]);
});

test('resident sphere replacement can grow beyond the previous WASM memory size', async t => {
  const bw = await attachBlood(t);
  const culler = new RT.RattleSphereCuller(bw);
  t.after(() => culler.dispose());
  culler.setSpheres([1, 0, 0, 1]);
  bw.memory.grow(1);
  const count = bw.memory.buffer.byteLength / 16 + 1;
  const spheres = new Float32Array(count * 4);
  spheres[(count - 1) * 4] = -5;
  culler.setSpheres(spheres);
  const planes = new Float32Array(24);
  planes[0] = 1;
  const { visibleCount, mask } = culler.cullResident(planes);
  assert.equal(visibleCount, count - 1);
  assert.equal(mask.at(-1), 0);
});

test('soft body frees each slab and Rattle handle via its owner exactly once on switches', async t => {
  const compat = new WebAssembly.Instance(compiledCompat).exports;
  const bw = await attachBlood(t);
  const releases = [];
  function track(w, names) {
    const wrapped = { ...w };
    for (const name of names) wrapped[name] = (...args) => { releases.push(name); return w[name](...args); };
    return wrapped;
  }
  const blood = track(bw, ['blood_free']);
  const rattle = track(compat, ['rattle_free', 'rattle_softbody_destroy']);
  await initRattleEngine(rattle, { blood, required: true });
  const lattice = RT.SoftBodyLattice.buildTetBox(2, 2, 2, 1, { origin: new RT.Vector3(0, 2, 0) });
  t.after(() => lattice.dispose());
  lattice.step(1 / 60);
  await initBloodEngine(null);
  lattice.step(1 / 60);
  assert.deepEqual(releases, ['blood_free']);
  await initBloodEngine(blood, { required: true });
  lattice.step(1 / 60);
  assert.ok(lattice.positions[0].y < 2);
  lattice.dispose();
  assert.deepEqual(releases, ['blood_free', 'rattle_free', 'rattle_softbody_destroy', 'blood_free']);
});

test('three-rattle 100% Blood-native upstream mode: zero threert_engine.wasm across SoaScene, Rig, IBL, RGBE, SoftBody, Nav, Easing/Oklab', async t => {
  const mod = new WebAssembly.Module(bloodBytes);
  t.after(async () => {
    await RT.initRattleEngine(null);
  });

  // 1. Compile-once WebAssembly.Module instantiation with engine === null
  await RT.initRattleEngine(null);
  const bw = await initBloodEngine(mod, { required: true });
  assert.equal(engine, null, 'Rust engine must be null in 100% Blood-native mode');
  assert.equal(bloodEngine, bw);
  assert.equal(getCompiledBloodModule(), mod);

  // 2. Easing & Oklab ColorRamp parity (Blood vs JS)
  for (let k = 0; k <= 6; k++) {
    for (const v of [0, 0.25, 0.5, 0.75, 1]) {
      const bVal = RT.Easing.evaluate(k, v);
      await initBloodEngine(null);
      const jVal = RT.Easing.evaluate(k, v);
      await initBloodEngine(mod, { required: true });
      assert.ok(Math.abs(bVal - jVal) < 1e-5, `Easing[${k}](${v}): Blood=${bVal} vs JS=${jVal}`);
    }
  }
  const cBlood = RT.ColorRamp.lerp(new RT.Color(0.9, 0.1, 0.2), new RT.Color(0.1, 0.3, 0.95), 0.4);
  await initBloodEngine(null);
  const cJs = RT.ColorRamp.lerp(new RT.Color(0.9, 0.1, 0.2), new RT.Color(0.1, 0.3, 0.95), 0.4);
  await initBloodEngine(mod, { required: true });
  assert.ok(Math.abs(cBlood.r - cJs.r) < 1e-4 && Math.abs(cBlood.g - cJs.g) < 1e-4 && Math.abs(cBlood.b - cJs.b) < 1e-4);

  // 3. PMREM + BRDF LUT (IBL) parity
  const pmrem = new RT.PMREMGenerator();
  const iblBlood = pmrem.generate(16);
  await initBloodEngine(null);
  const iblJs = pmrem.generate(16);
  await initBloodEngine(mod, { required: true });
  assert.equal(iblBlood.lut.length, iblJs.lut.length);
  let maxLutDiff = 0;
  for (let i = 0; i < iblJs.lut.length; i++) maxLutDiff = Math.max(maxLutDiff, Math.abs(iblBlood.lut[i] - iblJs.lut[i]));
  assert.ok(maxLutDiff <= 1, `BRDF LUT max byte diff ${maxLutDiff}`);
  let maxPmremDiff = 0;
  for (let m = 0; m < iblJs.levels.length; m++) {
    for (let f = 0; f < 6; f++) {
      const a = iblBlood.levels[m].faces[f], b = iblJs.levels[m].faces[f];
      for (let i = 0; i < a.length; i++) maxPmremDiff = Math.max(maxPmremDiff, Math.abs(a[i] - b[i]));
    }
  }
  assert.ok(maxPmremDiff <= 1, `PMREM max byte diff ${maxPmremDiff}`);

  // 4. Radiance RGBE .hdr decoder parity
  const hdrHeader = new TextEncoder().encode('#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 4\n');
  const hdrPixels = new Uint8Array([
    128, 64, 32, 129,  200, 100, 50, 128,  10, 20, 30, 130,  0, 0, 0, 0,
    255, 128, 64, 128, 64, 128, 255, 129,  32, 32, 32, 128,  128, 128, 128, 131,
  ]);
  const hdrBuf = new Uint8Array(hdrHeader.length + hdrPixels.length);
  hdrBuf.set(hdrHeader, 0); hdrBuf.set(hdrPixels, hdrHeader.length);
  const loader = new RT.RGBELoader().setDataType(RT.FloatType);
  const hdrBlood = loader.parse(hdrBuf);
  await initBloodEngine(null);
  const hdrJs = loader.parse(hdrBuf);
  await initBloodEngine(mod, { required: true });
  assert.deepEqual(hdrBlood.data, hdrJs.data, 'RGBE HDR Blood decode must match JS bit-for-bit');

  // 5. RattleRig (100% Blood-native with engine === null)
  const rig = new RT.RattleRig([-1, 0, 1]);
  rig.setTRS(new Float32Array([
    1, 2, 3, 0, 0, 0, 1, 1, 1, 1,
    0, 5, 0, 0, 0, 0, 1, 1, 1, 1,
    0, 0, 4, 0, 0, 0, 1, 2, 2, 2,
  ]));
  assert.equal(rig.update(), 3);
  const worlds = rig.worldMatricesView();
  assert.ok(Math.abs(worlds[32 + 12] - 1) < 1e-5 && Math.abs(worlds[32 + 13] - 7) < 1e-5 && Math.abs(worlds[32 + 14] - 7) < 1e-5);
  const pal = rig.packPalette([2, 0]);
  assert.equal(pal.length, 32);
  assert.ok(Math.abs(pal[0] - 2) < 1e-5 && Math.abs(pal[16 + 12] - 1) < 1e-5);
  rig.dispose();

  // 6. RattleSoaScene + QBVH Raycast & BoxQuery (100% Blood-native with engine === null)
  const soa = new RT.RattleSoaScene({ capacity: 8 });
  soa.setMeshes([{ indexCount: 36, firstIndex: 0, baseVertex: 0 }]);
  const parent = soa.spawn({ meshId: 0, radius: 1 });
  const child = soa.spawn({ parent, meshId: 0, radius: 1 });
  const far = soa.spawn({ meshId: 0, radius: 1 });
  soa.setTransform(parent, 10, 0, 0);
  soa.setTransform(child, 0, 5, 0);
  soa.setTransform(far, 0, 0, -500);
  const cam = new RT.PerspectiveCamera(60, 1, 0.1, 100);
  cam.position.set(10, 0, 20);
  cam.lookAt(10, 0, 0);
  cam.updateMatrixWorld(true);
  const frustum = new RT.Frustum().setFromProjectionMatrix(new RT.Matrix4().multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse));
  const vis = soa.updateAndCull(frustum);
  assert.equal(vis, 2, 'Parent + child inside frustum, far culled');
  assert.equal(soa.commandsBytesView().byteLength, 20);
  assert.equal(soa.instancesBytesView().byteLength, 160);
  const indirectMesh = new RT.InstancedMesh(new RT.BoxGeometry(), new RT.MeshStandardMaterial(), 8);
  soa.bindIndirectMesh(indirectMesh);
  assert.equal(indirectMesh.count, 2);
  assert.equal(indirectMesh.indirect.instances.byteLength, 192);
  assert.equal(soa.buildQbvh(), 3);
  const hit = soa.raycast([10, 5, 10], [0, 0, -1]);
  assert.equal(hit?.index, child);
  const boxHits = soa.queryBox([8, 3, -2], [12, 7, 2]);
  assert.deepEqual([...boxHits], [child]);
  soa.dispose();

  // 7. SoftBodyLattice XPBD (Blood vs JS parity)
  const sbBlood = RT.SoftBodyLattice.buildTetBox(2, 2, 2, 1, { origin: new RT.Vector3(0, 2, 0), substeps: 4, iterations: 4 });
  sbBlood.step(1 / 60);
  const bloodPos0 = sbBlood.positions[0].clone();
  sbBlood.dispose();
  await initBloodEngine(null);
  const sbJs = RT.SoftBodyLattice.buildTetBox(2, 2, 2, 1, { origin: new RT.Vector3(0, 2, 0), substeps: 4, iterations: 4 });
  sbJs.step(1 / 60);
  const jsPos0 = sbJs.positions[0].clone();
  sbJs.dispose();
  await initBloodEngine(mod, { required: true });
  assert.ok(bloodPos0.distanceTo(jsPos0) < 1e-4, `SoftBody Blood vs JS diff: ${bloodPos0.distanceTo(jsPos0)}`);

  // 8. NavMesh + NavCrowd (Blood-native with engine === null)
  const plane = new RT.PlaneGeometry(10, 10, 2, 2);
  plane.rotateX(-Math.PI / 2);
  const nav = RT.NavMeshBuilder.fromGeometry(plane);
  const nearest = nav.findNearestPoly([0, 3, 0]);
  assert.ok(nearest >= 0 && nearest < nav.polys.length);
  const crowd = new RT.NavCrowd(nav);
  const a1 = crowd.addAgent([-3, 0, 0], { radius: 0.4, maxSpeed: 2 });
  const a2 = crowd.addAgent([3, 0, 0], { radius: 0.4, maxSpeed: 2 });
  assert.equal(crowd.setAgentTarget(a1, [3, 0, 0]), true);
  assert.equal(crowd.setAgentTarget(a2, [-3, 0, 0]), true);
  for (let i = 0; i < 30; i++) crowd.update(0.05);
  assert.ok(crowd.getAgent(a1).position.x > -2.5 && crowd.getAgent(a2).position.x < 2.5);
  nav.dispose();
});

test('three-rattle modular Blood addons: blood, grid-nav, crowd2d, and bpack parity + fallbacks', async t => {
  const bloodRuntime = await import('three-rattle/blood');
  const gridNav = await import('three-rattle/grid-nav');
  const crowd2d = await import('three-rattle/crowd2d');
  const bpack = await import('three-rattle/bpack');

  const mod = new WebAssembly.Module(fs.readFileSync(BLOOD_WASM_PATH));
  t.after(async () => { await RT.initRattleEngine(null); });
  await bloodRuntime.initBloodEngine(mod, { required: true });

  // 1. three-rattle/blood runtime helpers
  assert.equal(bloodRuntime.isBloodReady(), true);
  assert.equal(await bloodRuntime.ensureCompiledBloodModule(), mod);
  const f32 = Float32Array.from({ length: 64 }, (_, i) => (i - 32) * 0.25);
  const f16Blood = bloodRuntime.float32ToFloat16Fast(f32);
  await bloodRuntime.initBloodEngine(null);
  const f16Js = bloodRuntime.float32ToFloat16Fast(f32);
  assert.deepEqual([...f16Blood], [...f16Js]);
  await bloodRuntime.initBloodEngine(mod, { required: true });
  const trs = new Float32Array([3, 4, 5, 0, 0, 0, 1, 2, 2, 2]);
  const mats = bloodRuntime.packTrsMatrices(trs, 1);
  assert.equal(mats[0], 2);
  assert.equal(mats[12], 3);
  assert.equal(mats[13], 4);
  assert.equal(mats[14], 5);

  // Radix sort, Mat4 batch, and SoA particles (Blood vs JS exact parity)
  const keys = new Uint32Array([42, 7, 1000, 7, 0, 999999, 13, 42]);
  const ordBlood = bloodRuntime.radixSortU32(keys).slice();
  const mA = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 2,3,4,1,  2,0,0,0, 0,2,0,0, 0,0,2,0, 0,0,0,1]);
  const mB = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 5,6,7,1,  1,0,0,0, 0,1,0,0, 0,0,1,0, 1,2,3,1]);
  const mulBlood = bloodRuntime.mulMat4Batch(mA, mB, 2).slice();
  const pxB = new Float32Array([0, 1, 2, 3, 4]), pyB = new Float32Array([0, 0, 0, 0, 0]), pzB = new Float32Array([10, 10, 10, 10, 10]);
  const vxB = new Float32Array([1, 2, 3, 4, 5]), vyB = new Float32Array([0, 0, 0, 0, 0]), vzB = new Float32Array([0, 0, 0, 0, 0]);
  const ageB = new Float32Array([0, 0.9, 0.2, 1.5, 0.4]), lifeB = new Float32Array([1, 1, 1, 1, 1]);
  const stepBlood = bloodRuntime.stepParticlesSoA(pxB, pyB, pzB, vxB, vyB, vzB, ageB, lifeB, 5, 0.2, 0.95, 0, 0, -9.8);
  await bloodRuntime.initBloodEngine(null);
  const ordJs = bloodRuntime.radixSortU32(keys);
  const mulJs = bloodRuntime.mulMat4Batch(mA, mB, 2);
  const pxJ = new Float32Array([0, 1, 2, 3, 4]), pyJ = new Float32Array([0, 0, 0, 0, 0]), pzJ = new Float32Array([10, 10, 10, 10, 10]);
  const vxJ = new Float32Array([1, 2, 3, 4, 5]), vyJ = new Float32Array([0, 0, 0, 0, 0]), vzJ = new Float32Array([0, 0, 0, 0, 0]);
  const ageJ = new Float32Array([0, 0.9, 0.2, 1.5, 0.4]), lifeJ = new Float32Array([1, 1, 1, 1, 1]);
  const stepJs = bloodRuntime.stepParticlesSoA(pxJ, pyJ, pzJ, vxJ, vyJ, vzJ, ageJ, lifeJ, 5, 0.2, 0.95, 0, 0, -9.8);
  await bloodRuntime.initBloodEngine(mod, { required: true });
  assert.deepEqual([...ordBlood], [...ordJs]);
  for (let i = 0; i < mulBlood.length; i++) assert.ok(Math.abs(mulBlood[i] - mulJs[i]) < 1e-5);
  assert.equal(stepBlood.aliveCount, stepJs.aliveCount);
  assert.deepEqual([...stepBlood.aliveIndices.subarray(0, stepBlood.aliveCount)], [...stepJs.aliveIndices.subarray(0, stepJs.aliveCount)]);
  for (let i = 0; i < 5; i++) assert.ok(Math.abs(pxB[i] - pxJ[i]) < 1e-5 && Math.abs(pzB[i] - pzJ[i]) < 1e-5);

  // 2. three-rattle/grid-nav (JPS, Lazy Theta*, 2D EDT clearance, GridNavMap)
  const map = new gridNav.GridNavMap(16, { cellSize: 2 });
  for (let y = 2; y <= 13; y++) map.setBlocked(8, y, true);
  assert.equal(map.hasLineOfSight(1, 7, 14, 7), false);
  assert.equal(map.hasLineOfSight(1, 1, 14, 1), true);
  const pJps = map.findPath(2, 7, 13, 7, { mode: 'jps' });
  const pTheta = map.findPath(2, 7, 13, 7, { mode: 'theta' });
  assert.ok(pJps && pJps.length >= 2 && pJps[0].x === 2 && pJps.at(-1).x === 13);
  assert.ok(pTheta && pTheta.length >= 2 && pTheta[0].x === 2 && pTheta.at(-1).x === 13);
  const edtBlood = map.updateClearance().slice();
  assert.equal(map.clearanceAt(8, 7), 0);
  assert.ok(Math.abs(map.clearanceAt(6, 7) - 4) < 1e-4);
  await bloodRuntime.initBloodEngine(null);
  const edtJs = gridNav.computeDistanceField2D(map.blocked, 16, 2);
  for (let i = 0; i < edtBlood.length; i++) {
    assert.ok(Math.abs(edtBlood[i] - edtJs[i]) < 1e-4, `EDT diff at ${i}`);
  }
  await bloodRuntime.initBloodEngine(mod, { required: true });

  // 3. three-rattle/crowd2d (ORCA, Social Force, Fused Crowd, PIBT)
  const crowd = new crowd2d.Crowd2D();
  const agents = [
    { id: 1, x: 0, y: 0, vx: 20, vy: 0, prefVx: 20, prefVy: 0, radius: 5, maxSpeed: 20, cls: 5, team: 0 },
    { id: 2, x: 14, y: 0, vx: -20, vy: 0, prefVx: -20, prefVy: 0, radius: 5, maxSpeed: 20, cls: 5, team: 0 },
    { id: 3, x: 7, y: 12, vx: 0, vy: -10, prefVx: 0, prefVy: -10, radius: 18, maxSpeed: 10, cls: 8, team: 0 },
  ];
  const orcaBlood = crowd.stepOrca(agents).slice();
  const sfBlood = crowd.stepSocialForce(agents, [{ x: 2, y: 2, radius: 24 }]).slice();
  const fused = crowd.stepFused(agents, [{ x: 2, y: 2, radius: 24 }]).slice();
  assert.ok(orcaBlood[2] >= 1 && Math.abs(orcaBlood[1]) > 0.1, 'Head-on ORCA must deflect laterally');
  assert.ok((sfBlood[2] & 2) !== 0, 'Hazard scatter bit expected');
  assert.ok((fused[5] & 1) !== 0 && (fused[5] & 16) !== 0, 'Fused crowd flags expected');
  const pass = new Uint8Array(64).fill(1);
  const pibtOut = crowd.stepPibt(pass, 8, [
    { cx: 2, cy: 3, gx: 5, gy: 3 },
    { cx: 3, cy: 3, gx: 1, gy: 3 },
  ]);
  assert.ok(pibtOut[0] !== pibtOut[3] || pibtOut[1] !== pibtOut[4], 'PIBT agents must not collide into same cell');

  // 4. three-rattle/bpack (encode + Blood WASM validate + O(log N) lookup + corruption rejection)
  const packed = bpack.encodeBpack([
    ['data/config.json', JSON.stringify({ ok: true, engine: 'blood' })],
    ['Data/Notes/ReadMe.txt', 'hello three-rattle'],
    ['empty/marker.bin', null],
  ]);
  const arc = bpack.BpackArchive.fromBytes(packed.bytes);
  assert.equal(arc.validatedBy, 'blood-wasm');
  assert.equal(arc.entryCount, 3);
  assert.equal(arc.has('DATA\\CONFIG.JSON'), true);
  assert.equal(arc.has('missing/file.txt'), false);
  assert.deepEqual(arc.readJson('data/config.json'), { ok: true, engine: 'blood' });
  assert.equal(arc.readText('data\\notes\\readme.txt'), 'hello three-rattle');
  assert.equal(arc.readBytes('empty/marker.bin'), null);
  arc.dispose();
  const corrupt = packed.bytes.slice();
  corrupt[12] ^= 0xff;
  assert.throws(() => bpack.BpackArchive.fromBytes(corrupt), /Invalid BPK1/);
});
