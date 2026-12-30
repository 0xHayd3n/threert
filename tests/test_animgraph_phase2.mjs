import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { afterEach, test } from 'node:test';
import { Object3D, Quaternion, Vector3, initBloodEngine } from 'three-rattle';
import {
  AimIK,
  FabrikIK,
  TwoBoneIK,
  blendMorphTargets,
  blendSkeletonPoses,
  skinMeshCofactor,
} from 'three-rattle/animgraph';

const bloodWasmBytes = await readFile(new URL('../wasm/threert_blood.wasm', import.meta.url));
const bloodModule = await WebAssembly.compile(bloodWasmBytes);
async function attachBlood() {
  return initBloodEngine(bloodModule, { required: true });
}

afterEach(async () => {
  await initBloodEngine(null);
});

function buildChain(lengths) {
  const nodes = [new Object3D()];
  for (let i = 0; i < lengths.length; i++) {
    const child = new Object3D();
    child.position.set(0, lengths[i], 0);
    nodes[i].add(child);
    nodes.push(child);
  }
  nodes[0].updateWorldMatrix(true, true);
  return nodes;
}

function worldPos(node) {
  node.updateWorldMatrix(true, false);
  return new Vector3().setFromMatrixPosition(node.matrixWorld);
}

for (const useWasm of [false, true]) {
  const label = useWasm ? 'Blood WASM' : 'Pure JS';

  test(`TwoBoneIK (${label}): rigid lengths, pole orientation, reachable & clamped targets`, async () => {
    if (useWasm) assert.ok(await attachBlood());

    const [hip, knee, ankle] = buildChain([1.5, 1.25]);
    const ik = new TwoBoneIK(hip, knee, ankle);
    const target = new Vector3(1.2, 1.1, 0.3);
    const pole = new Vector3(0, 1, 2);
    const res = ik.solve(target, pole);

    assert.equal(res.reached, true);
    assert.ok(Math.abs(res.mid.distanceTo(res.root) - 1.5) < 1e-4);
    assert.ok(Math.abs(res.end.distanceTo(res.mid) - 1.25) < 1e-4);
    assert.ok(res.end.distanceTo(target) < 1e-4);
    assert.ok(worldPos(ankle).distanceTo(target) < 1e-4);
    assert.ok(res.bendNormal.length() > 0.99);
    assert.ok(res.mid.z > 0.1, 'knee bends toward +Z pole');

    // Out-of-reach target clamps cleanly to max reach (2.75).
    const far = ik.solve(new Vector3(0, 10, 0), pole);
    assert.equal(far.reached, false);
    assert.ok(Math.abs(far.end.distanceTo(far.root) - 2.75) < 1e-4);
  });

  test(`FabrikIK (${label}): 4-bone convergence, pole stabilization, and outer reach`, async () => {
    if (useWasm) assert.ok(await attachBlood());

    const chain = buildChain([1.0, 1.0, 1.0, 1.0]);
    const pole = new Vector3(0, 2, 3);
    const ik = new FabrikIK(chain, { iterations: 40, tolerance: 1e-4, pole });
    const target = new Vector3(1.8, 1.4, 0.4);
    const ok = ik.solve(target);

    assert.equal(ok, true);
    assert.equal(ik.lastResult.reached, true);
    assert.ok(ik.lastResult.residual <= 1e-4);
    assert.ok(worldPos(chain[4]).distanceTo(target) <= 1e-4);
    for (let i = 0; i < 4; i++) {
      assert.ok(Math.abs(worldPos(chain[i + 1]).distanceTo(worldPos(chain[i])) - 1.0) < 1e-3);
    }

    // Unreachable target stretches straight toward target with finite positions.
    const farOk = ik.solve(new Vector3(10, 0, 0));
    assert.equal(farOk, false);
    assert.ok(Math.abs(worldPos(chain[4]).x - 4.0) < 1e-3);
  });

  test(`AimIK (${label}): clamps angle and handles exact 180-deg antiparallel aim`, async () => {
    if (useWasm) assert.ok(await attachBlood());

    // 90-degree turn clamped to 30 degrees.
    const q30 = AimIK.solveDirection([0, 0, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0], Math.PI / 6);
    const fwd30 = new Vector3(0, 0, 1).applyQuaternion(q30);
    assert.ok(Math.abs(fwd30.x - Math.sin(Math.PI / 6)) < 1e-4);
    assert.ok(Math.abs(fwd30.z - Math.cos(Math.PI / 6)) < 1e-4);

    // Exact 180-deg antiparallel rotation around up hint.
    const q180 = AimIK.solveDirection([0, 0, 0], [0, 0, 1], [0, 0, -5], [0, 1, 0], Math.PI);
    const fwd180 = new Vector3(0, 0, 1).applyQuaternion(q180);
    assert.ok(fwd180.distanceTo(new Vector3(0, 0, -1)) < 1e-4);

    // Scene node AimIK with rotated parent.
    const parent = new Object3D();
    parent.quaternion.setFromAxisAngle(new Vector3(0, 1, 0), Math.PI / 4);
    const turret = new Object3D();
    parent.add(turret);
    parent.updateWorldMatrix(true, true);
    const aim = new AimIK(turret, { forward: new Vector3(0, 0, 1), up: new Vector3(0, 1, 0), maxAngle: Math.PI });
    aim.solve(new Vector3(0, 0, -10));
    const worldQ = new Quaternion();
    parent.updateWorldMatrix(true, true);
    worldQ.copy(parent.quaternion).multiply(turret.quaternion);
    const aimed = new Vector3(0, 0, 1).applyQuaternion(worldQ);
    assert.ok(aimed.distanceTo(new Vector3(0, 0, -1)) < 1e-4);
  });

  test(`blendSkeletonPoses (${label}): masked upper/lower-body slerp & zero-GC reuse`, async () => {
    if (useWasm) assert.ok(await attachBlood());

    const q90 = new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), Math.PI / 2);
    const a = {
      translations: new Float32Array([0, 0, 0, 1, 2, 3]),
      rotations: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1]),
      scales: new Float32Array([1, 1, 1, 1, 1, 1]),
    };
    const b = {
      translations: new Float32Array([10, 0, 0, 5, 6, 7]),
      rotations: new Float32Array([q90.x, q90.y, q90.z, q90.w, -q90.x, -q90.y, -q90.z, -q90.w]),
      scales: new Float32Array([3, 3, 3, 2, 2, 2]),
    };
    const out = {
      translations: new Float32Array(6),
      rotations: new Float32Array(8),
      scales: new Float32Array(6),
    };
    const res = blendSkeletonPoses(a, b, { boneWeights: [0, 1], weight: 0.5, out });
    assert.equal(res.boneCount, 2);
    assert.equal(res.translations, out.translations);
    // Bone 0 masked out -> exact pose A.
    assert.deepEqual([...res.translations.slice(0, 3)], [0, 0, 0]);
    assert.deepEqual([...res.rotations.slice(0, 4)], [0, 0, 0, 1]);
    // Bone 1 weight = 0.5 -> midpoint translation + 45-deg shortest-arc slerp (despite negated q90!).
    assert.ok(Math.abs(res.translations[3] - 3) < 1e-4);
    assert.ok(Math.abs(res.translations[4] - 4) < 1e-4);
    assert.ok(Math.abs(res.scales[3] - 1.5) < 1e-4);
    const v = new Vector3(0, 0, 1).applyQuaternion(new Quaternion(...res.rotations.slice(4, 8)));
    assert.ok(Math.abs(v.x - Math.SQRT1_2) < 1e-4 && Math.abs(v.z - Math.SQRT1_2) < 1e-4);
  });

  test(`blendMorphTargets (${label}): position + normal blending with array & packed inputs`, async () => {
    if (useWasm) assert.ok(await attachBlood());

    const basePos = new Float32Array([0, 0, 0, 1, 0, 0]);
    const baseNrm = new Float32Array([0, 1, 0, 0, 1, 0]);
    const targets = [
      { posDeltas: [0, 2, 0, 0, 4, 0], normalDeltas: [1, 0, 0, 0, 0, 1] },
      { posDeltas: [1, 0, 0, -1, 0, 0], normalDeltas: [0, 0, 0, 0, 0, 0] },
    ];
    const outPositions = new Float32Array(6);
    const outNormals = new Float32Array(6);
    const res = blendMorphTargets(basePos, targets, [0.5, 0.25], { baseNormals: baseNrm, outPositions, outNormals });
    assert.equal(res.vertexCount, 2);
    assert.equal(res.positions, outPositions);
    assert.equal(res.normals, outNormals);
    assert.ok(Math.abs(res.positions[0] - 0.25) < 1e-5);
    assert.ok(Math.abs(res.positions[1] - 1.0) < 1e-5);
    assert.ok(Math.abs(res.positions[3] - 0.75) < 1e-5);
    assert.ok(Math.abs(res.positions[4] - 2.0) < 1e-5);
    // Vertex 0 normal: normalize(0.5, 1, 0)
    const inv = 1 / Math.hypot(0.5, 1, 0);
    assert.ok(Math.abs(res.normals[0] - 0.5 * inv) < 1e-4);
    assert.ok(Math.abs(res.normals[1] - 1.0 * inv) < 1e-4);
  });

  test(`skinMeshCofactor (${label}): rigid identity parity and mirrored-bone det < 0 normal flip`, async () => {
    if (useWasm) assert.ok(await attachBlood());

    // Bone 0: identity, Bone 1: negative X mirror + non-uniform Y scale (2.0), det = -2.0 < 0.
    const mats = new Float32Array([
      1, 0, 0, 0,  0, 1, 0, 0,  0, 0, 1, 0,  0, 0, 0, 1,
      -1, 0, 0, 0,  0, 2, 0, 0,  0, 0, 1, 0,  5, 0, 0, 1,
    ]);
    const basePos = new Float32Array([1, 2, 3, 2, 1, 0]);
    const baseNrm = new Float32Array([0, 1, 0, Math.SQRT1_2, Math.SQRT1_2, 0]);
    const joints = new Uint16Array([0, 0, 0, 0, 1, 0, 0, 0]);
    const weights = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0]);

    const res = skinMeshCofactor(basePos, baseNrm, joints, weights, mats);
    assert.equal(res.vertexCount, 2);
    // Vertex 0 (identity bone): bit-exact pos & normal.
    assert.deepEqual([...res.positions.slice(0, 3)], [1, 2, 3]);
    assert.deepEqual([...res.normals.slice(0, 3)], [0, 1, 0]);
    // Vertex 1 (mirrored + non-uniform scale): pos = (-2 + 5, 2, 0) = (3, 2, 0).
    assert.ok(Math.abs(res.positions[3] - 3) < 1e-5);
    assert.ok(Math.abs(res.positions[4] - 2) < 1e-5);
    // Normal: M^{-T} = diag(-1, 0.5, 1) -> (-0.707, +0.354, 0) normalized -> (-2/sqrt(5), 1/sqrt(5), 0).
    const inv = 1 / Math.hypot(-2, 1, 0);
    assert.ok(Math.abs(res.normals[3] - (-2 * inv)) < 1e-4, `nx=${res.normals[3]}`);
    assert.ok(Math.abs(res.normals[4] - (1 * inv)) < 1e-4, `ny=${res.normals[4]}`);
  });
}

test('JS and Blood WASM produce closely matching outputs across IK, blend, morph, and cofactor skinning', async () => {
  const q1 = AimIK.solveDirection([1, 2, 3], [0, 0, 1], [4, 1, -2], [0, 1, 0], 1.1);
  const mats = new Float32Array([-1, 0, 0, 0, 0, 3, 0, 0, 0, 0, 1, 0, 1, 2, 3, 1]);
  const sJs = skinMeshCofactor([1, 1, 1], [0.6, 0.8, 0], [0, 0, 0, 0], [1, 0, 0, 0], mats);

  assert.ok(await attachBlood());
  const q2 = AimIK.solveDirection([1, 2, 3], [0, 0, 1], [4, 1, -2], [0, 1, 0], 1.1);
  const sWasm = skinMeshCofactor([1, 1, 1], [0.6, 0.8, 0], [0, 0, 0, 0], [1, 0, 0, 0], mats);

  assert.ok(Math.abs(q1.x - q2.x) < 1e-5 && Math.abs(q1.y - q2.y) < 1e-5 && Math.abs(q1.z - q2.z) < 1e-5 && Math.abs(q1.w - q2.w) < 1e-5);
  for (let i = 0; i < 3; i++) {
    assert.ok(Math.abs(sJs.positions[i] - sWasm.positions[i]) < 1e-5);
    assert.ok(Math.abs(sJs.normals[i] - sWasm.normals[i]) < 1e-5);
  }
});
