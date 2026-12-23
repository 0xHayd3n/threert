import test from 'node:test';
import assert from 'node:assert/strict';
import {
  SecondOrderDynamics,
  SecondOrderVec3,
  PoseInertializer,
  computePoseVelocity,
  solveTwoBoneIKAnalytic,
  WalkerDynamicsRig,
  VehicleSuspensionRig,
  SpaceShipKinematics,
  WebGpuAnimCompute,
  WEBGPU_ANIM_COMPUTE_WGSL
} from '../src/webgpu_anim_rig.mjs';

test('SecondOrderDynamics converges accurately, supports impulses, and remains unconditionally stable at low FPS', () => {
  const s = new SecondOrderDynamics(3.0, 0.65, 0.2, 0);
  // Large frame hitch (dt = 0.25s clamped to 0.1s) must never blow up to NaN/Infinity
  for (let i = 0; i < 40; i++) {
    const v = s.step(0.25, 1.0);
    assert.ok(Number.isFinite(v) && Math.abs(v) < 4.0, `unstable value ${v}`);
  }
  assert.ok(Math.abs(s.y - 1.0) < 0.02, `expected convergence near 1.0, got ${s.y}`);

  // Underdamped impulse overshoots and settles cleanly
  const imp = new SecondOrderDynamics(4.0, 0.5, 0.0, 0);
  imp.impulse(10);
  let peak = 0;
  for (let i = 0; i < 120; i++) {
    const v = imp.step(1 / 60, 0);
    if (v > peak) peak = v;
  }
  assert.ok(peak > 0.15, `impulse peak too small: ${peak}`);
  assert.ok(Math.abs(imp.y) < 0.01, `impulse failed to settle: ${imp.y}`);

  // Vec3 wrapper
  const v3 = new SecondOrderVec3(3.5, 0.8, 0.1, 0, 0, 0);
  const out = { x: 0, y: 0, z: 0 };
  for (let i = 0; i < 90; i++) v3.step(1 / 60, 2, -3, 4, out);
  assert.ok(Math.abs(out.x - 2) < 0.02 && Math.abs(out.y + 3) < 0.02 && Math.abs(out.z - 4) < 0.02);
});

test('PoseInertializer performs C2 velocity-preserving transitions to exact destination pose', () => {
  const prev = new Float32Array([0, 0, 0, 0, 0, 0, 1]);
  const curr = new Float32Array([0.5, 0, 0, 0, 0, 0, 1]);
  const vel = computePoseVelocity(prev, curr, 0.05);
  assert.ok(Math.abs(vel[0] - 10) < 1e-4);

  const qTarget = [0, 0, Math.sin(Math.PI / 4), Math.cos(Math.PI / 4)];
  const next = new Float32Array([10, 0, 0, ...qTarget]);
  const inert = new PoseInertializer(1);
  assert.equal(inert.transition(prev, vel, next, 0.2), true);

  const sample = new Float32Array(next);
  inert.advance(0.1);
  inert.applyToPoseArray(sample);
  assert.ok(sample[0] > 3 && sample[0] < 8.5, `expected smooth mid-transition x, got ${sample[0]}`);
  // Unit quaternion preserved
  const qLen = Math.hypot(sample[3], sample[4], sample[5], sample[6]);
  assert.ok(Math.abs(qLen - 1) < 1e-4, `non-unit quat ${qLen}`);

  inert.advance(0.15);
  assert.equal(inert.active, false);
});

test('solveTwoBoneIKAnalytic preserves rigid thigh and shin lengths accurately', () => {
  const out = {};
  const ok = solveTwoBoneIKAnalytic(
    0, 0, 10,   // hip
    0, -1, 5,   // knee (L1 = sqrt(26))
    0, 0, 0,    // ankle (L2 = sqrt(26))
    0, -2, 2.5, // target (raised ground)
    0, -6, 6,   // forward knee pole
    out
  );
  assert.equal(ok, true);
  assert.equal(out.reached, true);
  const l1Orig = Math.hypot(0, -1, -5);
  const l2Orig = Math.hypot(0, 1, -5);
  const l1New = Math.hypot(out.kneeX - 0, out.kneeY - 0, out.kneeZ - 10);
  const l2New = Math.hypot(out.ankleX - out.kneeX, out.ankleY - out.kneeY, out.ankleZ - out.kneeZ);
  assert.ok(Math.abs(l1New - l1Orig) < 1e-4, `thigh length drifted: ${l1New} vs ${l1Orig}`);
  assert.ok(Math.abs(l2New - l2Orig) < 1e-4, `shin length drifted: ${l2New} vs ${l2Orig}`);
  assert.ok(Math.hypot(out.ankleX - 0, out.ankleY + 2, out.ankleZ - 2.5) < 1e-4);
});

test('WalkerDynamicsRig detects footstep strikes, drives chassis compression, and alternates twin barrels', () => {
  const rig = new WalkerDynamicsRig({ heavy: true, legCount: 2 });
  // Step 1: left foot lifted, right planted
  rig.step(1 / 30, [
    { height: 1.2, side: 1, x: 1, y: 0, z: 1.2 },
    { height: 0.05, side: -1, x: -1, y: 0, z: 0 }
  ], { speedFrac: 1 });
  // Step 2: left foot slams onto ground
  const res = rig.step(1 / 30, [
    { height: 0.08, side: 1, x: 1, y: 0, z: 0 },
    { height: 0.05, side: -1, x: -1, y: 0, z: 0 }
  ], { speedFrac: 1 });
  assert.equal(res.events.length, 1, 'should emit footstep strike event');
  assert.equal(res.events[0].index, 0);
  assert.ok(res.events[0].impact > 0.5);
  // Next tick should show chassis downward heave compression
  const res2 = rig.step(1 / 30, [
    { height: 0.05, side: 1, x: 1, y: 0, z: 0 },
    { height: 0.6, side: -1, x: -1, y: 0, z: 0.6 }
  ], { speedFrac: 1 });
  assert.ok(res2.heave < -0.02, `expected downward chassis compression heave, got ${res2.heave}`);

  const b0 = rig.onShot(1.2);
  const b1 = rig.onShot(1.2);
  assert.equal(b0, 0);
  assert.equal(b1, 1);
  const afterShot = rig.step(1 / 60, [
    { height: 0.05, side: 1, x: 1, y: 0, z: 0 },
    { height: 0.05, side: -1, x: -1, y: 0, z: 0 }
  ], { speedFrac: 0 });
  assert.ok(afterShot.barrel0 > 0 && afterShot.barrel1 > 0);
});

test('VehicleSuspensionRig produces directional hit recoil and springy braking rebound', () => {
  const susp = new VehicleSuspensionRig('heavyTracked');
  susp.onHit(Math.PI / 2, 1.5, true);
  const s1 = susp.step(1 / 60, { targetPitch: 0, targetRoll: 0, targetHeave: 0 });
  const s2 = susp.step(1 / 60, { targetPitch: 0, targetRoll: 0, targetHeave: 0 });
  assert.ok(Math.abs(s2.roll) > 0.005, `expected lateral hit roll response, got ${s2.roll}`);
  assert.ok(s2.heave < -0.002, `expected suspension hit heave compression, got ${s2.heave}`);
  assert.ok(Number.isFinite(s1.pitch));
});

test('SpaceShipKinematics handles hyperspace exit deceleration snap, hit shudder, and damaged hull listing', () => {
  const isd = new SpaceShipKinematics('CAPITAL', 42);
  isd.onHyperExit(180);
  const t1 = isd.step(1 / 60, { turnRate: 0, accelLoad: 0, speedFrac: 0.5, fade: 1, hpFrac: 1, time: 1.0 });
  assert.ok(t1.surge > 5, `expected strong hyperspace exit surge, got ${t1.surge}`);
  for (let i = 0; i < 120; i++) {
    isd.step(1 / 60, { turnRate: 0, accelLoad: 0, speedFrac: 0.5, fade: 1, hpFrac: 0.2, time: 1.0 + i / 60 });
  }
  const dmgState = isd.step(1 / 60, { turnRate: 0, accelLoad: 0, speedFrac: 0.5, fade: 1, hpFrac: 0.15, time: 3.5 });
  assert.ok(Math.abs(dmgState.bank) > 0.02, `expected damaged capital ship listing roll, got ${dmgState.bank}`);
  assert.ok(Math.abs(dmgState.surge) < 0.25, `expected hyperspace surge to settle, got ${dmgState.surge}`);
});

test('WebGpuAnimCompute exports valid WGSL and degrades gracefully without WebGPU device', () => {
  assert.ok(WEBGPU_ANIM_COMPUTE_WGSL.includes('@compute @workgroup_size(64)'));
  assert.ok(WEBGPU_ANIM_COMPUTE_WGSL.includes('paletteOut[idx] = worldM * bindInv[b]'));
  const comp = new WebGpuAnimCompute(null, { maxInstances: 64, maxBones: 32 });
  assert.equal(comp.enabled, false);
  assert.equal(comp.uploadSkeleton(new Int32Array(4), new Float32Array(64)), false);
  comp.dispose();
});
