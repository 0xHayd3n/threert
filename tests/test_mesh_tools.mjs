import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { afterEach, test } from 'node:test';
import { GLTFLoader, SphereGeometry } from 'three-rattle';
import {
  Ktx2Format,
  MeshoptFilter,
  MeshoptMode,
  createMeshoptDecoder,
  decodeBc3Rgba,
  decodeBc7Rgba,
  decodeMeshoptBufferView,
  decodeMeshoptFilter,
  decodeMeshoptIndexBuffer,
  decodeMeshoptVertexBuffer,
  encodeKtx2,
  encodeMeshoptIndexBuffer,
  encodeMeshoptVertexBuffer,
  generateLodChain,
  initMeshTools,
  isMeshToolsReady,
  lodProjectedFraction,
  parseKtx2,
  selectLodLevel,
  simplifyGeometry,
  simplifyMesh,
  validateKtx2,
} from 'three-rattle/mesh-tools';

const meshWasmBytes = await readFile(new URL('../wasm/threert_mesh.wasm', import.meta.url));
const meshModule = await WebAssembly.compile(meshWasmBytes);

afterEach(async () => {
  await initMeshTools(null);
});

async function attachMeshTools() {
  return initMeshTools(meshModule, { required: true });
}

function buildMeshoptGlb(positionsF32, indicesU32) {
  const vertBytes = new Uint8Array(positionsF32.buffer, positionsF32.byteOffset, positionsF32.byteLength);
  const encVerts = encodeMeshoptVertexBuffer(positionsF32.length / 3, 12, vertBytes);
  const encIdx = encodeMeshoptIndexBuffer(indicesU32);
  const pad4 = n => (n + 3) & ~3;
  const vOff = 0;
  const iOff = pad4(encVerts.length);
  const binLen = pad4(iOff + encIdx.length);
  const bin = new Uint8Array(binLen);
  bin.set(encVerts, vOff);
  bin.set(encIdx, iOff);

  const jsonObj = {
    asset: { version: '2.0' },
    extensionsUsed: ['EXT_meshopt_compression'],
    extensionsRequired: ['EXT_meshopt_compression'],
    buffers: [
      { byteLength: binLen },
      { byteLength: vertBytes.length + indicesU32.length * 2, extensions: { EXT_meshopt_compression: { fallback: true } } },
    ],
    bufferViews: [
      {
        buffer: 1,
        byteOffset: 0,
        byteLength: vertBytes.length,
        byteStride: 12,
        extensions: {
          EXT_meshopt_compression: {
            buffer: 0,
            byteOffset: vOff,
            byteLength: encVerts.length,
            byteStride: 12,
            count: positionsF32.length / 3,
            mode: 'ATTRIBUTES',
            filter: 'NONE',
          },
        },
      },
      {
        buffer: 1,
        byteOffset: vertBytes.length,
        byteLength: indicesU32.length * 2,
        extensions: {
          EXT_meshopt_compression: {
            buffer: 0,
            byteOffset: iOff,
            byteLength: encIdx.length,
            byteStride: 2,
            count: indicesU32.length,
            mode: 'TRIANGLES',
          },
        },
      },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: positionsF32.length / 3, type: 'VEC3', min: [-1, -1, -1], max: [1, 1, 1] },
      { bufferView: 1, componentType: 5123, count: indicesU32.length, type: 'SCALAR' },
    ],
    meshes: [{ name: 'meshopt_tri', primitives: [{ attributes: { POSITION: 0 }, indices: 1 }] }],
    nodes: [{ mesh: 0 }],
    scenes: [{ nodes: [0] }],
    scene: 0,
  };
  const jsonText = JSON.stringify(jsonObj);
  const jsonPad = pad4(jsonText.length);
  const totalLen = 12 + 8 + jsonPad + 8 + binLen;
  const out = new Uint8Array(totalLen);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, 0x46546c67, true);
  dv.setUint32(4, 2, true);
  dv.setUint32(8, totalLen, true);
  dv.setUint32(12, jsonPad, true);
  dv.setUint32(16, 0x4e4f534a, true);
  for (let i = 0; i < jsonPad; i++) out[20 + i] = i < jsonText.length ? jsonText.charCodeAt(i) : 0x20;
  const binChunkOff = 20 + jsonPad;
  dv.setUint32(binChunkOff, binLen, true);
  dv.setUint32(binChunkOff + 4, 0x004e4942, true);
  out.set(bin, binChunkOff + 8);
  return out.buffer;
}

test('threert_mesh.wasm has zero host imports and initializes cleanly', async () => {
  assert.deepEqual(WebAssembly.Module.imports(meshModule), []);
  assert.equal(isMeshToolsReady(), false);
  await attachMeshTools();
  assert.equal(isMeshToolsReady(), true);
});

test('QEM simplifyMesh, simplifyGeometry, and generateLodChain with hysteresis selection', async () => {
  await attachMeshTools();
  const sphere = new SphereGeometry(2, 16, 12);
  const rawPos = sphere.attributes.position.array;
  const rawNrm = sphere.attributes.normal.array;
  const rawUv = sphere.attributes.uv.array;
  const rawIdx = sphere.index.array;
  const rawTris = rawIdx.length / 3;
  assert.ok(rawTris >= 200);

  const simplified = simplifyMesh(rawPos, rawIdx, { normals: rawNrm, uvs: rawUv, targetTriangles: 64 });
  assert.ok(simplified.triangleCount > 0 && simplified.triangleCount <= 64, `got ${simplified.triangleCount}`);
  assert.equal(simplified.positions.length, simplified.vertexCount * 3);
  assert.equal(simplified.normals.length, simplified.vertexCount * 3);
  assert.equal(simplified.uvs.length, simplified.vertexCount * 2);
  assert.equal(simplified.indices.length, simplified.indexCount);
  for (let i = 0; i < simplified.positions.length; i++) assert.ok(Number.isFinite(simplified.positions[i]));
  for (let i = 0; i < simplified.vertexCount; i++) {
    const nx = simplified.normals[i * 3], ny = simplified.normals[i * 3 + 1], nz = simplified.normals[i * 3 + 2];
    const len = Math.hypot(nx, ny, nz);
    assert.ok(Math.abs(len - 1) < 1e-3, `unit normal expected, got ${len}`);
  }
  for (let i = 0; i < simplified.indexCount; i++) {
    assert.ok(simplified.indices[i] < simplified.vertexCount);
  }

  // Convenience BufferGeometry wrapper preserves class & attributes.
  const lodGeo = simplifyGeometry(sphere, { ratio: 0.25 });
  assert.ok(lodGeo instanceof SphereGeometry);
  assert.ok(lodGeo.index.count / 3 <= Math.ceil(rawTris * 0.25));
  assert.ok(lodGeo.attributes.uv.count === lodGeo.attributes.position.count);

  // Progressive LOD chain + hysteresis prevents boundary popping.
  const chain = generateLodChain(rawPos, rawIdx, { normals: rawNrm, uvs: rawUv, ratios: [0.5, 0.2], hysteresis: 0.1 });
  assert.equal(chain.levels.length, 3);
  assert.ok(chain.radius > 1.8 && chain.radius < 2.2);
  assert.ok(chain.levels[0].triangleCount > chain.levels[1].triangleCount);
  assert.ok(chain.levels[1].triangleCount > chain.levels[2].triangleCount);
  assert.equal(chain.selectLod([0, 0, 5], [0, 0, 0], 45), 0);
  assert.equal(chain.selectLod([0, 0, 500], [0, 0, 0], 45), 2);
  const fClose = lodProjectedFraction([0, 0, 10], [0, 0, 0], 2, 45);
  assert.ok(fClose > 0.3 && fClose < 1.0);
  // Staying right below 0.30 with hysteresis 0.10 keeps LOD 0 when prevLod=0 (0.30 * 0.9 = 0.27).
  const thr = [0.3, 0.1, 0];
  const stayDist = 1 / (0.285 * Math.tan((45 * Math.PI) / 360));
  assert.equal(selectLodLevel(thr, 1, 0.1, [0, 0, stayDist], [0, 0, 0], 45, 0), 0);
  assert.equal(selectLodLevel(thr, 1, 0.1, [0, 0, stayDist], [0, 0, 0], 45, 0xffffffff), 1);
});

test('EXT_meshopt_compression encode/decode, filters, and end-to-end GLTFLoader integration', async () => {
  await attachMeshTools();

  const positions = new Float32Array([
    0, 0, 0,
    1, 0, 0,
    0, 1, 0,
    1, 1, 0,
  ]);
  const indices = new Uint32Array([0, 1, 2, 2, 1, 3]);
  const vertBytes = new Uint8Array(positions.buffer);

  const encV = encodeMeshoptVertexBuffer(4, 12, vertBytes);
  const decV = decodeMeshoptVertexBuffer(4, 12, encV);
  assert.deepEqual(decV, vertBytes);

  const encI = encodeMeshoptIndexBuffer(indices);
  const decI16 = decodeMeshoptIndexBuffer(6, 2, encI);
  assert.deepEqual([...new Uint16Array(decI16.buffer)], [...indices]);

  const decBv = decodeMeshoptBufferView(MeshoptMode.ATTRIBUTES, MeshoptFilter.NONE, 4, 12, encV);
  assert.deepEqual(decBv, vertBytes);

  // Filter decoders: octahedral i8 normal (0, 0, 127) -> (0, 0, 127) and exponential 1.0f.
  const octBuf = new Uint8Array([0, 0, 127, 0]);
  decodeMeshoptFilter(octBuf, 1, 4, 'OCTAHEDRAL');
  assert.equal(octBuf[2], 127);

  const expBuf = new Uint8Array(4);
  new DataView(expBuf.buffer).setUint32(0, (0 << 24) | 1, true); // 1 * 2^0 = 1.0
  decodeMeshoptFilter(expBuf, 1, 4, 'EXPONENTIAL');
  assert.equal(new Float32Array(expBuf.buffer)[0], 1.0);

  // End-to-end GLTFLoader parsing an EXT_meshopt_compression GLB with our pure-Blood decoder!
  const glb = buildMeshoptGlb(positions, indices);
  const loader = new GLTFLoader().setMeshoptDecoder(createMeshoptDecoder());
  const gltf = await loader.parseAsync(glb);
  let foundMesh = null;
  gltf.scene.traverse(obj => { if (obj.isMesh) foundMesh = obj; });
  assert.ok(foundMesh, 'GLTFLoader decoded EXT_meshopt_compression mesh');
  const gotPos = foundMesh.geometry.attributes.position.array;
  assert.deepEqual([...gotPos], [...positions]);
  assert.deepEqual([...foundMesh.geometry.index.array], [...indices]);
});

test('KTX2 v2 NONE + ZSTD encode/parse, orientation Y-flip, and pure-Blood BC3/BC7 RGBA decode', async () => {
  await attachMeshTools();

  // 4x2 RGBA8 sRGB with row 0 red, row 1 blue, KTXorientation=ru (y-up) + Zstd supercompression.
  const pixels = new Uint8Array(4 * 2 * 4);
  for (let x = 0; x < 4; x++) {
    pixels.set([255, 10, 20, 255], x * 4);
    pixels.set([30, 40, 250, 255], (4 + x) * 4);
  }
  const ktxZstd = encodeKtx2(4, 2, Ktx2Format.RGBA8_SRGB, pixels, { zstd: true, orientationYUp: true });
  assert.equal(validateKtx2(ktxZstd).ok, true);

  const parsedRaw = parseKtx2(ktxZstd, { flipY: false, decodeRgba: true });
  assert.equal(parsedRaw.width, 4);
  assert.equal(parsedRaw.height, 2);
  assert.equal(parsedRaw.format, Ktx2Format.RGBA8_SRGB);
  assert.equal(parsedRaw.vkFormat, 43);
  assert.equal(parsedRaw.isSrgb, true);
  assert.equal(parsedRaw.orientationYUp, true);
  assert.equal(parsedRaw.flippedY, false);
  assert.deepEqual(parsedRaw.rgba, pixels);

  // Safe Y-flip swaps rows and toggles orientationYUp.
  const parsedFlipped = parseKtx2(ktxZstd, { flipY: true, decodeRgba: true });
  assert.equal(parsedFlipped.flippedY, true);
  assert.equal(parsedFlipped.orientationYUp, false);
  assert.deepEqual([...parsedFlipped.rgba.slice(0, 4)], [30, 40, 250, 255]);
  assert.deepEqual([...parsedFlipped.rgba.slice(16, 20)], [255, 10, 20, 255]);

  // BC3 single 4x4 block (alpha=200, pure red RGB565=0xF800) encodes + decodes to RGBA8.
  const bc3Block = new Uint8Array(16);
  bc3Block[0] = 200; bc3Block[1] = 200;
  bc3Block[8] = 0x00; bc3Block[9] = 0xf8;
  bc3Block[10] = 0x00; bc3Block[11] = 0xf8;
  const bc3Rgba = decodeBc3Rgba(4, 4, bc3Block);
  assert.equal(bc3Rgba.length, 64);
  assert.deepEqual([...bc3Rgba.slice(0, 4)], [255, 0, 0, 200]);

  // BC7 container parses cleanly, flipY returns false without mutating, and CPU decode succeeds.
  const bc7Block = new Uint8Array(16);
  bc7Block[0] = 0x40; // Mode 6 (1 subset, 7-bit RGBA + p-bit)
  const ktxBc7 = encodeKtx2(4, 4, 'bc7-rgba-unorm-srgb', bc7Block, { zstd: false, orientationYUp: true });
  const parsedBc7 = parseKtx2(ktxBc7, { flipY: true, decodeRgba: true });
  assert.equal(parsedBc7.format, Ktx2Format.BC7_SRGB);
  assert.equal(parsedBc7.vkFormat, 146);
  assert.equal(parsedBc7.flippedY, false);
  assert.equal(parsedBc7.orientationYUp, true);
  assert.equal(parsedBc7.rgba.length, 64);
  assert.deepEqual(decodeBc7Rgba(4, 4, bc7Block), parsedBc7.rgba);

  // Invalid bytes fail gracefully with structured validation result.
  const bad = validateKtx2(new Uint8Array([1, 2, 3, 4]));
  assert.equal(bad.ok, false);
  assert.equal(bad.error, 'Truncated');
});
