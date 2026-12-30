import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import {
  BodyKind,
  ClothPinMode,
  CollisionWorld2D,
  CollisionWorld3D,
  DofLock,
  HitKind,
  PhysicsWorld2D,
  PhysicsWorld3D,
  SweepShapeKind,
  ensureCompiledPhysicsModule,
  getCompiledPhysicsModule,
  initPhysicsEngine,
  isPhysicsReady,
} from 'three-rattle/physics';

const wasmUrl = new URL(import.meta.resolve('three-rattle/physics-wasm'));

function makeFlatSubdividedFloorMesh(cols = 6, rows = 6, size = 24) {
  const verts = [];
  const indices = [];
  const half = size * 0.5;
  for (let r = 0; r <= rows; r++) {
    for (let c = 0; c <= cols; c++) {
      verts.push(-half + (c / cols) * size, 0, -half + (r / rows) * size);
    }
  }
  const stride = cols + 1;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const i0 = r * stride + c;
      const i1 = i0 + 1;
      const i2 = i0 + stride;
      const i3 = i2 + 1;
      // CCW winding facing +Y
      indices.push(i0, i2, i1, i1, i2, i3);
    }
  }
  return { verts: new Float32Array(verts), indices: new Uint32Array(indices) };
}

function makeBoxHullPoints(h = 0.5) {
  return new Float32Array([
    -h, -h, -h,  -h, -h,  h,  -h,  h, -h,  -h,  h,  h,
     h, -h, -h,   h, -h,  h,   h,  h, -h,   h,  h,  h,
  ]);
}

function makeOctahedronPoints(radius = 0.6) {
  return new Float32Array([
    radius, 0, 0,
    -radius, 0, 0,
    0, radius, 0,
    0, -radius, 0,
    0, 0, radius,
    0, 0, -radius,
  ]);
}

test('physics WASM has 0 host imports, coalesces concurrent init, and caches module for workers', async () => {
  const bytes = await readFile(wasmUrl);
  const compiled = await WebAssembly.compile(bytes);
  assert.deepEqual(WebAssembly.Module.imports(compiled), [], 'threert_physics.wasm must have zero host imports');

  const [e1, e2] = await Promise.all([initPhysicsEngine(), initPhysicsEngine()]);
  assert.ok(e1 && e1 === e2);
  assert.equal(isPhysicsReady(), true);
  assert.ok(getCompiledPhysicsModule() instanceof WebAssembly.Module);
  assert.equal(await ensureCompiledPhysicsModule(), getCompiledPhysicsModule());
});

test('3D rigid-body stacking, sleep islands, bulk transform sync, and wake impulse', async () => {
  await initPhysicsEngine();
  const world = new PhysicsWorld3D({ gravity: [0, -9.81, 0], maxBodies: 64, maxContacts: 512, sleepEnabled: true });
  try {
    const floor = world.addBox({ position: [0, -0.5, 0], halfExtents: [10, 0.5, 10], kind: BodyKind.STATIC, friction: 0.7 });
    assert.ok(floor !== 0n);

    const boxes = [];
    for (let i = 0; i < 3; i++) {
      const id = world.addBox({
        position: [0, 0.51 + i * 1.02, 0],
        halfExtents: [0.5, 0.5, 0.5],
        mass: 1.0,
        friction: 0.7,
        restitution: 0.0,
      });
      assert.ok(id !== 0n);
      boxes.push(id);
    }
    assert.equal(world.bodyCount, 4);

    let lastStats;
    for (let i = 0; i < 240; i++) {
      lastStats = world.step(1 / 60, 8);
    }
    assert.equal(lastStats.bodies, 4);

    const states = boxes.map(id => world.getBodyState(id));
    for (const s of states) {
      assert.ok(s && Number.isFinite(s.position[1]));
      assert.ok(Math.abs(s.position[0]) < 0.25 && Math.abs(s.position[2]) < 0.25, 'stack should remain aligned');
    }
    assert.ok(states[0].position[1] > 0.35 && states[0].position[1] < 0.65);
    assert.ok(states[1].position[1] > states[0].position[1] + 0.8);
    assert.ok(states[2].position[1] > states[1].position[1] + 0.8);

    // At least one body in the settled stack should have entered sleep
    assert.ok(boxes.some(id => world.isSleeping(id)), 'settled stack should enter sleep');

    // Bulk readTransforms & Three.js-style Object3D sync
    const fakeObjs = boxes.map(() => ({
      pos: [0, 0, 0],
      quat: [0, 0, 0, 1],
      position: { set(x, y, z) { this._p = [x, y, z]; } },
      quaternion: { set(x, y, z, w) { this._q = [x, y, z, w]; } },
    }));
    const synced = world.syncObject3Ds(boxes, fakeObjs);
    assert.equal(synced, 3);
    assert.ok(Math.abs(fakeObjs[2].position._p[1] - states[2].position[1]) < 1e-5);

    // Impulse wakes the top crate and moves it
    world.wakeBody(boxes[2]);
    assert.equal(world.isSleeping(boxes[2]), false);
    world.applyImpulse(boxes[2], [6, 0, 0]);
    world.step(1 / 60, 8);
    assert.ok(world.getBodyState(boxes[2]).velocity[0] > 1.0);
  } finally {
    world.dispose();
  }
});

test('3D supersonic bullet CCD stops at a thin wall without tunneling', async () => {
  await initPhysicsEngine();
  const world = new PhysicsWorld3D({ gravity: [0, 0, 0], maxBodies: 16, maxContacts: 64 });
  try {
    // Thin wall at x = 0, total thickness = 0.08 m
    world.addBox({ position: [0, 0, 0], halfExtents: [0.04, 4, 4], kind: BodyKind.STATIC, restitution: 0.0 });
    // Supersonic bullet sphere (r = 0.12 m) traveling +240 m/s (+4.0 m per 1/60s step!)
    const bullet = world.addSphere({
      position: [-1.0, 0, 0],
      radius: 0.12,
      mass: 0.5,
      bullet: true,
      velocity: [240, 0, 0],
      restitution: 0.0,
    });
    for (let i = 0; i < 20; i++) {
      world.step(1 / 60, 8);
    }
    const st = world.getBodyState(bullet);
    assert.ok(st.position[0] < 0.0, `bullet tunneled through thin wall: x=${st.position[0]}`);
  } finally {
    world.dispose();
  }
});

test('3D anti-ghost TriMesh sliding glides across internal seams without upward bounce', async () => {
  await initPhysicsEngine();
  const world = new PhysicsWorld3D({ gravity: [0, -9.81, 0], maxBodies: 16, maxContacts: 128 });
  try {
    const { verts, indices } = makeFlatSubdividedFloorMesh(8, 8, 32);
    const meshId = world.addTriMesh(verts, indices);
    assert.ok(meshId !== 0n);

    // Drop a box on the flat subdivided mesh, settle briefly, then slide across multiple triangle seams
    const slider = world.addBox({
      position: [-8, 0.505, 0],
      halfExtents: [0.5, 0.5, 0.5],
      mass: 1.0,
      friction: 0.0,
      restitution: 0.0,
      angularDofLock: DofLock.ALL,
    });
    for (let i = 0; i < 15; i++) world.step(1 / 60, 6);
    world.setVelocity(slider, [12, 0, 0]);

    let maxVy = -Infinity;
    for (let i = 0; i < 75; i++) {
      world.step(1 / 60, 6);
      const st = world.getBodyState(slider);
      if (st.velocity[1] > maxVy) maxVy = st.velocity[1];
    }
    const end = world.getBodyState(slider);
    assert.ok(end.position[0] > 0.0, `slider should cross multiple internal seams: x=${end.position[0]}`);
    assert.ok(Math.abs(end.position[1] - 0.5) < 0.12, `slider should stay on floor: y=${end.position[1]}`);
    assert.ok(maxVy < 0.35, `ghost-edge kick detected: maxVy=${maxVy}`);
  } finally {
    world.dispose();
  }
});

test('3D convex hull GJK/EPA, heightfield, joints, raycast/sphereCast/AABB queries, and standalone CollisionWorld3D', async () => {
  await initPhysicsEngine();
  const world = new PhysicsWorld3D({ gravity: [0, -9.81, 0], maxBodies: 64, maxContacts: 256 });
  try {
    // 5x5 flat heightfield at y = 0
    const hf = world.addHeightfield(5, 5, 4.0, new Float32Array(25).fill(0), [-8, 0, -8]);
    assert.ok(hf !== 0n);

    const hullSlot = world.registerConvexHull(makeBoxHullPoints(0.5));
    assert.ok(hullSlot >= 1);

    const hullA = world.addConvexHull(hullSlot, { position: [0, 0.55, 0], mass: 1.5 });
    const hullB = world.addConvexHull(hullSlot, { position: [0, 1.60, 0], mass: 1.5 });
    const anchor = world.addBox({ position: [4, 4, 0], halfExtents: [0.3, 0.3, 0.3], kind: BodyKind.STATIC });
    const pend = world.addSphere({ position: [4, 2, 0], radius: 0.3, mass: 1.0, velocity: [3, 0, 0] });
    const jDist = world.addDistanceJoint(anchor, pend, [0, 0, 0], [0, 0, 0], 2.0);
    assert.ok(jDist !== 0n);
    assert.equal(world.jointCount, 1);

    for (let i = 0; i < 60; i++) world.step(1 / 60, 8);

    const stA = world.getBodyState(hullA);
    const stB = world.getBodyState(hullB);
    assert.ok(stA.position[1] > 0.3 && stA.position[1] < 1.2, `hullA rested on heightfield: y=${stA.position[1]}`);
    assert.ok(stB.position[1] > stA.position[1] + 0.4, 'hullB stacked on hullA');

    // Pendulum distance constrained near 2.0 m
    const stP = world.getBodyState(pend);
    const dist = Math.hypot(stP.position[0] - 4, stP.position[1] - 4, stP.position[2]);
    assert.ok(Math.abs(dist - 2.0) < 0.25, `distance joint drifted: dist=${dist}`);

    // Raycast down onto hull stack and heightfield
    const rayHit = world.raycast([0, 6, 0], [0, -1, 0], 20);
    assert.ok(rayHit && rayHit.distance > 0 && rayHit.distance < 6);
    assert.equal(rayHit.kind, HitKind.BODY);

    const groundRay = world.raycast([-4, 5, -4], [0, -1, 0], 20);
    assert.ok(groundRay && Math.abs(groundRay.point[1]) < 0.05);
    assert.equal(groundRay.kind, HitKind.COLLIDER);

    const sphereHit = world.sphereCast([0, 6, 0], 0.25, [0, -1, 0], 20);
    assert.ok(sphereHit && sphereHit.distance < rayHit.distance);

    const aabbHits = world.queryAabb([-1, 0, -1], [1, 4, 1], 16);
    assert.ok(aabbHits.length >= 2);
    assert.ok(world.removeJoint(jDist));
  } finally {
    world.dispose();
  }

  // Standalone CollisionWorld3D (hulls, trimesh, ray, sweep, pointProject, overlapAabb)
  const col = new CollisionWorld3D({ maxColliders: 32 });
  try {
    const hullAsset = col.registerHull(makeOctahedronPoints(1.0));
    const meshData = makeFlatSubdividedFloorMesh(2, 2, 10);
    const triAsset = col.registerTriMesh(meshData.verts, meshData.indices);
    assert.ok(hullAsset !== 0n && triAsset !== 0n);

    const cHull = col.addHull(hullAsset, { position: [0, 2, 0] });
    const cTri = col.addTriMesh(triAsset);
    col.sync();
    assert.equal(col.colliderCount, 2);

    const hit = col.traceRay([0, 6, 0], [0, -1, 0], 20);
    assert.ok(hit && hit.id === cHull && Math.abs(hit.point[1] - 3.0) < 0.05);

    const sweep = col.traceHull({ kind: SweepShapeKind.SPHERE, radius: 0.5 }, [0, 6, 0], [0, -6, 0]);
    assert.ok(sweep && sweep.id === cHull && sweep.distance < hit.distance);

    const proj = col.pointProject([0, 0.5, 4]);
    assert.ok(proj && proj.id === cTri && Math.abs(proj.point[1]) < 0.05);

    const overlap = col.overlapAabb([-2, -1, -2], [2, 4, 2]);
    assert.equal(overlap.length, 2);
  } finally {
    col.dispose();
  }
});

test('3D CharacterState3D, Ragdoll3D, and Cloth3D simulate cleanly', async () => {
  await initPhysicsEngine();
  const world = new PhysicsWorld3D({ gravity: [0, -9.81, 0], maxBodies: 128, maxContacts: 1024 });
  try {
    // Ground collider for character, ragdoll, and cloth
    const { verts, indices } = makeFlatSubdividedFloorMesh(4, 4, 40);
    world.addTriMesh(verts, indices);

    // CharacterState3D
    const character = world.createCharacter({ position: [-4, 0.2, 0], radius: 0.35, height: 1.8, moveSpeed: 6.0, jumpSpeed: 7.0 });
    for (let i = 0; i < 20; i++) character.step({ moveX: 0, moveZ: 0 }, 1 / 60);
    const grounded = character.getState();
    assert.ok(grounded && grounded.grounded, 'character should land on floor');
    const walked = character.step({ moveX: 1, moveZ: 0, jump: true }, 1 / 60);
    assert.ok(walked.velocity[1] > 1.0, 'jump should impart upward velocity');
    for (let i = 0; i < 10; i++) character.step({ moveX: 1, moveZ: 0 }, 1 / 60);
    assert.ok(character.getState().position[0] > -3.5, 'character should move in +X');
    character.dispose();

    // Ragdoll3D
    const ragdoll = world.spawnHumanoidRagdoll({ position: [0, 3.0, 0], scale: 1.0 });
    assert.ok(ragdoll.limbCount >= 8, `expected humanoid limbs, got ${ragdoll.limbCount}`);
    assert.ok(ragdoll.jointCount >= 7, `expected humanoid joints, got ${ragdoll.jointCount}`);
    assert.equal(ragdoll.isAlive(), true);
    const beforeRag = ragdoll.readLimbTransforms();
    ragdoll.applyLimbImpulse(0, [25, 0, 0]);
    for (let i = 0; i < 45; i++) world.step(1 / 60, 8);
    const afterRag = ragdoll.readLimbTransforms();
    assert.equal(afterRag.length, ragdoll.limbCount * 7);
    assert.ok(afterRag.every(Number.isFinite), 'all ragdoll transforms must stay finite');
    assert.ok(afterRag[1] < beforeRag[1], 'ragdoll should fall under gravity');
    ragdoll.dispose();

    // Cloth3D
    const cloth = world.createClothGrid({ origin: [5, 4, 0], cols: 5, rows: 5, spacing: 0.25, totalMass: 1.5, pinMode: ClothPinMode.TOP_ROW });
    assert.equal(cloth.particleCount, 25);
    const initPos = cloth.readPositions();
    for (let i = 0; i < 40; i++) {
      cloth.step(1 / 60, { gravity: [0, -9.81, 0], wind: [0, 0, 4.0], substeps: 4, collideWorld: true });
    }
    const endPos = cloth.readPositions();
    assert.ok(endPos.every(Number.isFinite));
    // Top-left pinned vertex stays fixed; bottom row blows in +Z wind
    assert.ok(Math.abs(endPos[0] - initPos[0]) < 1e-4 && Math.abs(endPos[1] - initPos[1]) < 1e-4);
    const bottomIdx = 20 * 3;
    assert.ok(endPos[bottomIdx + 2] > initPos[bottomIdx + 2] + 0.05, 'wind should displace free bottom cloth row');
    cloth.dispose();
  } finally {
    world.dispose();
  }
});

test('3D deterministic "FPS3" rollback snapshot roundtrip and stateChecksum bit-exactness', async () => {
  await initPhysicsEngine();
  const world = new PhysicsWorld3D({ gravity: [0, -9.81, 0], maxBodies: 64, maxContacts: 512 });
  try {
    world.addBox({ position: [0, -0.5, 0], halfExtents: [12, 0.5, 12], kind: BodyKind.STATIC });
    const ids = [];
    for (let i = 0; i < 6; i++) {
      ids.push(world.addBox({
        position: [(i % 3) * 0.9 - 0.9, 1.0 + Math.floor(i / 3) * 1.1, 0],
        halfExtents: [0.4, 0.4, 0.4],
        mass: 1.2,
      }));
    }
    const striker = world.addSphere({ position: [-4, 1.4, 0], radius: 0.4, mass: 2.5, velocity: [9, 0.5, 0.2] });
    ids.push(striker);

    for (let i = 0; i < 25; i++) world.step(1 / 60, 8);
    const snapBytes = world.captureSnapshot();
    const sum25 = world.stateChecksum();
    assert.ok(snapBytes.length > 16);
    assert.equal(String.fromCharCode(snapBytes[0], snapBytes[1], snapBytes[2], snapBytes[3]), 'FPS3');

    for (let i = 0; i < 60; i++) world.step(1 / 60, 8);
    const sum85First = world.stateChecksum();
    const xformsFirst = world.readTransforms(ids);
    assert.notEqual(sum85First, sum25);

    // Corrupt snapshot must cleanly return false
    assert.equal(world.restoreSnapshot(new Uint8Array([0, 1, 2, 3, 4])), false);

    // Restore to tick 25 and replay 60 ticks: must match bit-for-bit!
    assert.equal(world.restoreSnapshot(snapBytes), true);
    assert.equal(world.stateChecksum(), sum25);
    for (let i = 0; i < 60; i++) world.step(1 / 60, 8);

    assert.equal(world.stateChecksum(), sum85First, 'replayed 3D checksum must match bit-for-bit');
    const xformsReplay = world.readTransforms(ids);
    assert.deepEqual(Array.from(xformsReplay), Array.from(xformsFirst), 'replayed 3D transforms must be bit-exact');
  } finally {
    world.dispose();
  }
});

test('2D rigid bodies, convex poly, anti-ghost Chain2D, CharacterState2D, CollisionWorld2D, and "FPS2" rollback', async () => {
  await initPhysicsEngine();
  const world = new PhysicsWorld2D({ gravity: [0, -9.81], maxBodies: 64, maxContacts: 256, maxJoints: 32 });
  try {
    // Anti-ghost floor chain at y = 0
    const chainId = world.addChain(new Float32Array([-15, 0, -5, 0, 5, 0, 15, 0]), { closed: false, oneSided: false });
    assert.ok(chainId !== 0n);

    const polySlot = world.registerPoly(new Float32Array([-0.4, -0.4, 0.4, -0.4, 0.3, 0.4, -0.3, 0.4]), 0.02);
    assert.ok(polySlot >= 1);

    const box = world.addBox({ position: [-4, 0.55, 0], halfExtents: [0.5, 0.5], mass: 1.0, friction: 0.0, velocity: [8, 0] });
    const poly = world.addPoly(polySlot, { position: [2, 2.5], mass: 1.2 });
    const circ = world.addCircle({ position: [2, 4.0], radius: 0.4, mass: 1.0 });
    const joint = world.addDistanceJoint(poly, circ, 1.5);
    assert.ok(joint !== 0n);

    // CharacterState2D on chain floor
    const char2d = world.createCharacter({ position: [8, 1.2], radius: 0.35, height: 1.4, moveSpeed: 6.0, jumpSpeed: 7.0, gravity: 20.0 });
    for (let i = 0; i < 30; i++) {
      world.step(1 / 60);
      char2d.step({ moveX: 0 }, 1 / 60);
    }
    const cGround = char2d.getState();
    assert.ok(cGround && cGround.grounded, '2D character should ground on Chain2D floor');
    const cMoved = char2d.step({ moveX: 1, jump: true }, 1 / 60);
    assert.ok(cMoved.velocity[1] > 1.0);
    char2d.dispose();

    // Verify box slid smoothly across internal chain vertex at x = -5..+5
    assert.ok(world.getBodyState(box).position[0] > -2.0);

    // Queries
    const hit2d = world.raycast([2, 8], [0, -1], 20);
    assert.ok(hit2d && hit2d.distance > 0 && hit2d.distance < 8);
    assert.ok(world.queryAabb([-6, -1], [6, 6]).length >= 3);

    // Deterministic "FPS2" snapshot rollback
    const ids = [box, poly, circ];
    const snap = world.captureSnapshot();
    const sum0 = world.stateChecksum();
    assert.equal(String.fromCharCode(snap[0], snap[1], snap[2], snap[3]), 'FPS2');

    for (let i = 0; i < 50; i++) world.step(1 / 60);
    const sum1 = world.stateChecksum();
    const t1 = world.readTransforms(ids);

    assert.equal(world.restoreSnapshot(snap), true);
    assert.equal(world.stateChecksum(), sum0);
    for (let i = 0; i < 50; i++) world.step(1 / 60);
    assert.equal(world.stateChecksum(), sum1, 'replayed 2D checksum must match bit-for-bit');
    assert.deepEqual(Array.from(world.readTransforms(ids)), Array.from(t1), 'replayed 2D transforms must be bit-exact');
  } finally {
    world.dispose();
  }

  // Standalone CollisionWorld2D
  const col2 = new CollisionWorld2D({ maxColliders: 32 });
  try {
    const cBox = col2.addBox({ position: [0, 0], halfExtents: [2, 1] });
    const chainAsset = col2.registerChain(new Float32Array([-5, -2, 0, -2, 5, -2]));
    col2.addChain(chainAsset);
    col2.sync();
    assert.equal(col2.colliderCount, 2);

    const ray = col2.traceRay([0, 5], [0, -1], 20);
    assert.ok(ray && ray.id === cBox && Math.abs(ray.point[1] - 1.0) < 0.05);
    const sweep = col2.traceHull({ kind: SweepShapeKind.CIRCLE, radius: 0.5 }, [0, 5], [0, -5]);
    assert.ok(sweep && sweep.id === cBox && sweep.distance < ray.distance);
    const proj = col2.pointProject([0, 2.5]);
    assert.ok(proj && proj.id === cBox);
    assert.equal(col2.overlapAabb([-3, -3], [3, 3]).length, 2);
  } finally {
    col2.dispose();
  }
});
