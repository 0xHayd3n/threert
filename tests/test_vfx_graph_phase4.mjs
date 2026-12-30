import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { afterEach, test } from 'node:test';
import {
  Frustum,
  Matrix4,
  PerspectiveCamera,
  RattleSoaScene,
  Vector3,
  initBloodEngine,
  initRattleEngine,
} from 'three-rattle';
import {
  RibbonTrail3D,
  TerrainDecalPool,
  buildRibbon3DMesh,
  buildTerrainDecalsMesh,
} from 'three-rattle/vfx';

const bloodBytes = await readFile(new URL('../wasm/threert_blood.wasm', import.meta.url));
const bloodModule = await WebAssembly.compile(bloodBytes);

afterEach(async () => {
  await initRattleEngine(null);
});

async function attachBlood() {
  return initBloodEngine(bloodModule, { required: true });
}

function makeSlopedHeightfield(cols = 9, rows = 9, cellSize = 1, slopeX = 0.25, hillAmp = 0.6) {
  const heights = new Float32Array(cols * rows);
  for (let z = 0; z < rows; z++) {
    for (let x = 0; x < cols; x++) {
      heights[z * cols + x] = x * slopeX + Math.sin(x * 0.5) * Math.cos(z * 0.4) * hillAmp;
    }
  }
  return { heights, cols, rows, originX: -4, originZ: -4, cellSize };
}

test('TerrainDecalPool & buildTerrainDecalsMesh: exact Blood WASM vs Pure-JS parity, lift, fade, and slope clipping', async () => {
  await attachBlood();
  const hf = makeSlopedHeightfield();

  const pool = new TerrainDecalPool(4);
  assert.equal(pool.spawnOnHeightfield(hf, 0, 0, { size: 2.0, yaw: 0.4, lifetime: 2.0, color: [0.9, 0.3, 0.1, 0.8] }), true);
  assert.equal(pool.spawnOnHeightfield(hf, 1.5, -1.0, { size: 1.5, yaw: -0.7, lifetime: 1.0, color: [0.2, 0.8, 0.5, 1.0] }), true);
  assert.equal(pool.count, 2);

  // Advance age so fade is active and verify pool ring compaction
  pool.update(0.5);
  assert.equal(pool.count, 2);

  const wasmRes = pool.buildMesh(hf, { yBias: 0.03 });
  const jsRes = pool.buildMesh(hf, { yBias: 0.03, engine: null });

  assert.equal(wasmRes.decalsEmitted, 2);
  assert.equal(wasmRes.vertexCount, 18);
  assert.equal(wasmRes.indexCount, 48);
  assert.equal(jsRes.decalsEmitted, 2);
  assert.equal(jsRes.vertexCount, 18);
  assert.equal(jsRes.indexCount, 48);

  for (let i = 0; i < wasmRes.indexCount; i++) {
    assert.equal(wasmRes.indices[i], jsRes.indices[i], `decal index mismatch at ${i}`);
    assert.ok(wasmRes.indices[i] < wasmRes.vertexCount);
  }
  for (let i = 0; i < wasmRes.vertexCount * 12; i++) {
    const a = wasmRes.vertices[i], b = jsRes.vertices[i];
    assert.ok(Number.isFinite(a) && Number.isFinite(b));
    assert.ok(Math.abs(a - b) < 1e-4, `decal vertex float mismatch at ${i}: wasm=${a} js=${b}`);
  }

  // Steep wall heightfield clips when maxSlopeCos is strict
  const steep = makeSlopedHeightfield(5, 5, 1, 4.0, 0);
  const clipWasm = buildTerrainDecalsMesh([{ position: [0, 0, 0], size: 1, lifetime: 1 }], steep, { maxSlopeCos: 0.9 });
  const clipJs = buildTerrainDecalsMesh([{ position: [0, 0, 0], size: 1, lifetime: 1 }], steep, { maxSlopeCos: 0.9, engine: null });
  assert.equal(clipWasm.decalsEmitted, 0);
  assert.equal(clipJs.decalsEmitted, 0);

  // BufferGeometry conversion
  const geo = pool.toBufferGeometry(hf);
  assert.equal(geo.attributes.position.count, 18);
  assert.equal(geo.attributes.normal.count, 18);
  assert.equal(geo.attributes.uv.count, 18);
  assert.equal(geo.attributes.color.count, 18);
  assert.equal(geo.index.count, 48);
  geo.dispose();

  // Ring wrap + expiry compaction
  pool.spawn({ position: [0, 0, 0], size: 1, lifetime: 0.4 });
  pool.spawn({ position: [0, 0, 0], size: 1, lifetime: 3.0 });
  pool.spawn({ position: [0, 0, 0], size: 1, lifetime: 3.0 }); // wraps oldest
  assert.equal(pool.count, 4);
  pool.update(0.6); // expires two entries
  assert.equal(pool.count, 2);
});

test('RibbonTrail3D & buildRibbon3DMesh: exact Blood WASM vs Pure-JS parity, taper, UV scroll, and collinear camera safety', async () => {
  await attachBlood();

  const trail = new RibbonTrail3D({
    capacity: 6,
    lifetime: 2.0,
    minDistance: 0.1,
    endWidthScale: 0.2,
    uvScroll: 0.25,
    fadeAlpha: true,
  });

  // Push > capacity points so the ring wraps (head > 0) and ages step forward
  for (let i = 0; i < 9; i++) {
    trail.update(0.12);
    assert.equal(trail.pushPoint([i * 0.6, Math.sin(i * 0.5) * 0.4, -i * 0.2], {
      width: 0.5,
      color: [0.3, 0.7, 1.0, 0.9],
    }), true);
  }
  assert.equal(trail.count, 6);
  assert.ok(trail.head > 0, 'ring wrapped');

  // Test regular camera AND exact collinear camera (looking straight down trail axis)
  for (const cam of [[2, 3, 6], [10, 0, -3.3333333]]) {
    const wasmRes = trail.buildMesh(cam);
    const jsRes = trail.buildMesh(cam, { engine: null });

    assert.equal(wasmRes.ok, true);
    assert.equal(jsRes.ok, true);
    assert.equal(wasmRes.vertexCount, 12);
    assert.equal(wasmRes.indexCount, 30);
    assert.equal(jsRes.vertexCount, 12);
    assert.equal(jsRes.indexCount, 30);

    for (let i = 0; i < wasmRes.indexCount; i++) {
      assert.equal(wasmRes.indices[i], jsRes.indices[i], `ribbon index mismatch at ${i}`);
      assert.ok(wasmRes.indices[i] < wasmRes.vertexCount);
    }
    for (let i = 0; i < wasmRes.vertexCount * 12; i++) {
      const a = wasmRes.vertices[i], b = jsRes.vertices[i];
      assert.ok(Number.isFinite(a) && Number.isFinite(b));
      assert.ok(Math.abs(a - b) < 1e-4, `ribbon vertex float mismatch at ${i}: wasm=${a} js=${b}`);
    }
  }

  // Verify UV scroll and alpha fade on object-array API
  const built = buildRibbon3DMesh([
    { position: [0, 0, 0], age: 0, width: 1.0, color: [1, 1, 1, 1] },
    { position: [1, 0, 0], age: 0.5, width: 1.0, color: [1, 1, 1, 1] },
    { position: [2, 0, 0], age: 1.0, width: 1.0, color: [1, 1, 1, 1] },
  ], [1, 0, 5], { lifetime: 1.0, uvScroll: 0.5, endWidthScale: 0.0, fadeAlpha: true });
  assert.equal(built.ok, true);
  assert.equal(built.vertexCount, 6);
  // First vertex u = 0 + 0.5 = 0.5, alpha = 1; last vertex u = 1 + 0.5 = 1.5, alpha = 0
  assert.ok(Math.abs(built.vertices[6] - 0.5) < 1e-6);
  assert.ok(Math.abs(built.vertices[11] - 1.0) < 1e-6);
  assert.ok(Math.abs(built.vertices[4 * 12 + 6] - 1.5) < 1e-6);
  assert.ok(Math.abs(built.vertices[4 * 12 + 11] - 0.0) < 1e-6);

  const geo = trail.toBufferGeometry([2, 3, 6]);
  assert.equal(geo.attributes.position.count, 12);
  assert.equal(geo.index.count, 30);
  geo.dispose();
});

test('RattleSoaScene sparse dirty-pruned hierarchy matches full rebuild bit-for-bit', async () => {
  const bw = await attachBlood();
  const camera = new PerspectiveCamera(60, 1, 0.1, 500);
  camera.position.set(0, 0, 50);
  camera.updateMatrixWorld();
  const frustum = new Frustum().setFromProjectionMatrix(
    new Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse),
    camera.depthClip,
  );

  // Build two identical 256-node hierarchical scenes: one sparse, one forced full rebuild
  const N = 256;
  const sparse = new RattleSoaScene({ capacity: N, engine: bw });
  const full = new RattleSoaScene({ capacity: N, engine: bw });
  sparse.setMeshes([{ indexCount: 36, firstIndex: 0, baseVertex: 0 }]);
  full.setMeshes([{ indexCount: 36, firstIndex: 0, baseVertex: 0 }]);

  try {
    for (let i = 0; i < N; i++) {
      const parent = i === 0 ? -1 : ((i - 1) >> 1);
      sparse.spawn({ parent, meshId: 0, radius: 1 });
      full.spawn({ parent, meshId: 0, radius: 1 });
      const px = (i % 16) - 8, py = Math.floor(i / 16) - 8, pz = -5;
      sparse.setTransform(i, px, py, pz, 0, 0, 0, 1, 1, 1, 1);
      full.setTransform(i, px, py, pz, 0, 0, 0, 1, 1, 1, 1);
    }

    // Initial full pass
    const vis0S = sparse.updateAndCull(frustum, 1);
    const vis0F = full.updateAndCull(frustum, 1);
    assert.equal(vis0S, vis0F);
    assert.equal(sparse.lastUpdatedNodes, N);

    // Clean frame: 0 nodes updated (cached path)
    assert.equal(sparse.updateAndCull(frustum, 1), vis0S);
    assert.equal(sparse.lastUpdatedNodes, 0);

    // Dirty a small subtree (node 15 and its descendants in a 256-node binary tree -> 15, 31..32, 63..66, 127..134, 255 = 16 nodes)
    const dirtyRoot = 15;
    sparse.setTransform(dirtyRoot, 3.5, -2.25, 1.0, 0, 0.38268343, 0, 0.92387953, 1.2, 1.2, 1.2);
    full.setTransform(dirtyRoot, 3.5, -2.25, 1.0, 0, 0.38268343, 0, 0.92387953, 1.2, 1.2, 1.2);
    // Force full rebuild on reference scene
    full._invalidateTransforms();

    const vis1S = sparse.updateAndCull(frustum, 1);
    const vis1F = full.updateAndCull(frustum, 1);
    assert.equal(vis1S, vis1F);
    assert.equal(sparse.lastUpdatedNodes, 16, 'only dirty subtree nodes recomputed');
    assert.equal(full.lastUpdatedNodes, N);

    // Bit-exact world matrix parity across all 256 nodes (4096 floats)
    const wmS = sparse.worldMatricesView();
    const wmF = full.worldMatricesView();
    assert.equal(wmS.length, wmF.length);
    for (let i = 0; i < wmS.length; i++) {
      assert.equal(wmS[i], wmF[i], `world matrix float mismatch at ${i}`);
    }

    // Reparenting + despawn + updateDirtyTransforms() standalone
    assert.equal(sparse.setParent(200, 15), true);
    assert.equal(full.setParent(200, 15), true);
    assert.equal(sparse.despawn(250), true);
    assert.equal(full.despawn(250), true);
    full._invalidateTransforms();

    const updatedOnly = sparse.updateDirtyTransforms();
    assert.equal(updatedOnly, 2, 'only reparented node 200 and despawned node 250 updated');
    full.updateAndCull(frustum, 1);
    const wmS2 = sparse.worldMatricesView();
    const wmF2 = full.worldMatricesView();
    for (let i = 0; i < wmS2.length; i++) {
      assert.equal(wmS2[i], wmF2[i], `post-reparent world matrix mismatch at ${i}`);
    }
  } finally {
    sparse.dispose();
    full.dispose();
  }
});
