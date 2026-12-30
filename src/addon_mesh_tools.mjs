// Pure-Blood QEM Mesh Simplification/LOD, EXT_meshopt_compression, and KTX2 v2 Runtime
// (`three-rattle/mesh-tools`), backed by standalone zero-import `wasm/threert_mesh.wasm`
// (adapted from Fletch v0.1.0-beta.18, MIT). Completely decoupled from `three-rattle/core`.

export let meshToolsEngine = null;
let compiledMeshModule = null;
let initMeshPromise = null;

export const Ktx2Format = Object.freeze({
  RGBA8_UNORM: 0,
  RGBA8_SRGB: 1,
  BC3_UNORM: 2,
  BC3_SRGB: 3,
  BC7_UNORM: 4,
  BC7_SRGB: 5,
  ASTC4X4_UNORM: 6,
  ASTC4X4_SRGB: 7,
});

export const Ktx2FormatName = Object.freeze([
  'rgba8unorm',
  'rgba8unorm-srgb',
  'bc3-rgba-unorm',
  'bc3-rgba-unorm-srgb',
  'bc7-rgba-unorm',
  'bc7-rgba-unorm-srgb',
  'astc-4x4-unorm',
  'astc-4x4-unorm-srgb',
]);

export const MeshoptMode = Object.freeze({
  ATTRIBUTES: 0,
  TRIANGLES: 1,
  INDICES: 2,
});

export const MeshoptFilter = Object.freeze({
  NONE: 0,
  OCTAHEDRAL: 1,
  QUATERNION: 2,
  EXPONENTIAL: 3,
});

const MESHOPT_ERRORS = Object.freeze({
  [-1]: 'InvalidHeader',
  [-2]: 'UnsupportedVersion',
  [-3]: 'InvalidParams',
  [-4]: 'Truncated',
  [-5]: 'TrailingData',
  [-6]: 'OutputLimitExceeded',
});

const KTX2_ERRORS = Object.freeze({
  [-1]: 'InvalidMagic',
  [-2]: 'UnsupportedFormat',
  [-3]: 'UnsupportedSupercompression',
  [-4]: 'InvalidDimensions',
  [-5]: 'Truncated',
  [-6]: 'OutOfBounds',
  [-7]: 'DecompressFailed',
  [-8]: 'OutputLimitExceeded',
  [-9]: 'InvalidHandle',
});

function defaultMeshWasmUrl() {
  return new URL('../wasm/threert_mesh.wasm', import.meta.url);
}

function isMeshWasmExports(v) {
  return !!(v && typeof v === 'object' && v.memory instanceof WebAssembly.Memory && typeof v.mesh_simplify_begin === 'function');
}

function requireEngine(engine) {
  const w = engine ?? meshToolsEngine;
  if (!isMeshWasmExports(w)) {
    throw new Error('Mesh tools WASM engine is not initialized. Call `await initMeshTools()` first.');
  }
  return w;
}

function allocSlab(w, bytes) {
  const size = Math.max(16, (bytes + 15) & ~15);
  const ptr = w.blood_alloc(size, 16) >>> 0;
  if (!ptr) throw new Error(`Failed to allocate ${size} bytes in mesh tools WASM`);
  return { ptr, size };
}

function freeSlab(w, slab) {
  if (slab && slab.ptr) {
    w.blood_free(slab.ptr, slab.size);
    slab.ptr = 0;
  }
}

function withSlabs(w, byteSizes, fn) {
  const slabs = [];
  try {
    for (const sz of byteSizes) slabs.push(sz > 0 ? allocSlab(w, sz) : { ptr: 0, size: 0 });
    return fn(slabs);
  } finally {
    for (let i = slabs.length - 1; i >= 0; i--) freeSlab(w, slabs[i]);
  }
}

function toF32(src) {
  if (!src) return null;
  return src instanceof Float32Array ? src : Float32Array.from(src);
}

function toU32(src) {
  if (!src) return null;
  return src instanceof Uint32Array ? src : Uint32Array.from(src);
}

function toU8(src) {
  if (src instanceof Uint8Array) return src;
  if (ArrayBuffer.isView(src)) return new Uint8Array(src.buffer, src.byteOffset, src.byteLength);
  if (src instanceof ArrayBuffer) return new Uint8Array(src);
  return Uint8Array.from(src);
}

function vec3XYZ(v, dx = 0, dy = 0, dz = 0) {
  if (!v) return [dx, dy, dz];
  return Array.isArray(v) || ArrayBuffer.isView(v) ? [v[0] ?? dx, v[1] ?? dy, v[2] ?? dz] : [v.x ?? dx, v.y ?? dy, v.z ?? dz];
}

function parseMode(mode) {
  if (typeof mode === 'number') return mode | 0;
  const s = String(mode ?? '').toUpperCase();
  if (s === 'ATTRIBUTES') return MeshoptMode.ATTRIBUTES;
  if (s === 'TRIANGLES') return MeshoptMode.TRIANGLES;
  if (s === 'INDICES') return MeshoptMode.INDICES;
  return -1;
}

function parseFilter(filter) {
  if (filter == null) return MeshoptFilter.NONE;
  if (typeof filter === 'number') return filter | 0;
  const s = String(filter).toUpperCase();
  if (!s || s === 'NONE') return MeshoptFilter.NONE;
  if (s === 'OCTAHEDRAL') return MeshoptFilter.OCTAHEDRAL;
  if (s === 'QUATERNION') return MeshoptFilter.QUATERNION;
  if (s === 'EXPONENTIAL') return MeshoptFilter.EXPONENTIAL;
  return -1;
}

function parseKtx2Format(format) {
  if (typeof format === 'number') return format | 0;
  const s = String(format ?? '').toLowerCase();
  const idx = Ktx2FormatName.indexOf(s);
  if (idx >= 0) return idx;
  const upper = s.toUpperCase();
  if (upper in Ktx2Format) return Ktx2Format[upper];
  throw new RangeError(`Unsupported KTX2 format: ${format}`);
}

function normalizeHandle(h) {
  return BigInt.asUintN(64, typeof h === 'bigint' ? h : BigInt(h ?? 0));
}

function readBytesHandle(w, handle) {
  const h = normalizeHandle(handle);
  if (!h) return null;
  try {
    const len = w.bytes_len(h) >>> 0;
    if (len === 0) return new Uint8Array(0);
    return withSlabs(w, [len], ([out]) => {
      if (w.bytes_read(h, out.ptr, len) !== 1) throw new Error('Failed to read mesh tools WASM byte handle');
      return new Uint8Array(w.memory.buffer, out.ptr, len).slice();
    });
  } finally {
    w.bytes_destroy(h);
  }
}

export function isMeshToolsReady() {
  return isMeshWasmExports(meshToolsEngine);
}

export function getCompiledMeshToolsModule() {
  return compiledMeshModule;
}

async function loadMeshSource(source) {
  if (isMeshWasmExports(source)) {
    source.__wasm_call_ctors?.();
    return { exports: source, module: null };
  }
  let mod = null;
  if (source instanceof WebAssembly.Module) {
    mod = source;
  } else if (source instanceof ArrayBuffer || ArrayBuffer.isView(source)) {
    mod = await WebAssembly.compile(toU8(source));
  } else {
    const url = source ?? defaultMeshWasmUrl();
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Failed to fetch mesh tools WASM (${res.status}): ${url}`);
    mod = await WebAssembly.compile(await res.arrayBuffer());
  }
  const inst = await WebAssembly.instantiate(mod, {});
  const exports = inst.exports;
  if (!isMeshWasmExports(exports)) {
    throw new Error('WASM module does not export the three-rattle/mesh-tools ABI');
  }
  exports.__wasm_call_ctors?.();
  return { exports, module: mod };
}

/**
 * Loads and initializes the standalone zero-import pure-Blood mesh/LOD/meshopt/KTX2 WASM engine.
 * Pass `null` to detach.
 */
export async function initMeshTools(source = undefined, { required = false } = {}) {
  if (source === null) {
    meshToolsEngine = null;
    compiledMeshModule = null;
    initMeshPromise = null;
    return null;
  }
  if (source === undefined && meshToolsEngine) return meshToolsEngine;
  if (source === undefined && initMeshPromise) return initMeshPromise;
  const task = (async () => {
    try {
      const { exports, module } = await loadMeshSource(source);
      meshToolsEngine = exports;
      if (module) compiledMeshModule = module;
      return exports;
    } catch (error) {
      if (required) throw error;
      return null;
    } finally {
      if (source === undefined) initMeshPromise = null;
    }
  })();
  if (source === undefined) initMeshPromise = task;
  return task;
}

export async function ensureCompiledMeshToolsModule(wasmUrl = undefined) {
  if (compiledMeshModule) return compiledMeshModule;
  await initMeshTools(wasmUrl, { required: false });
  return compiledMeshModule;
}

// ---------------------------------------------------------------------------
// Garland-Heckbert QEM Mesh Simplification & Hysteresis LOD Selection
// ---------------------------------------------------------------------------

/**
 * Simplifies an indexed triangle mesh via Garland-Heckbert QEM edge collapse while preserving
 * UV seams, boundaries, silhouettes, and sharp creases.
 */
export function simplifyMesh(positions, indices, { normals = null, uvs = null, targetTriangles, maxError = -1, engine = null } = {}) {
  const w = requireEngine(engine);
  const pos = toF32(positions);
  const idx = toU32(indices);
  const nrm = toF32(normals);
  const uv = toF32(uvs);
  const rawTris = (idx.length / 3) | 0;
  const tgt = targetTriangles == null ? Math.max(1, rawTris >> 1) : Math.max(0, targetTriangles | 0);
  const err = Number.isNaN(maxError) ? NaN : Number(maxError);

  const handle = withSlabs(w, [pos.byteLength, nrm?.byteLength ?? 0, uv?.byteLength ?? 0, idx.byteLength], ([pS, nS, uS, iS]) => {
    if (pos.length) new Float32Array(w.memory.buffer, pS.ptr, pos.length).set(pos);
    if (nrm?.length) new Float32Array(w.memory.buffer, nS.ptr, nrm.length).set(nrm);
    if (uv?.length) new Float32Array(w.memory.buffer, uS.ptr, uv.length).set(uv);
    if (idx.length) new Uint32Array(w.memory.buffer, iS.ptr, idx.length).set(idx);
    return normalizeHandle(w.mesh_simplify_begin(
      pS.ptr, pos.length,
      nS.ptr, nrm?.length ?? 0,
      uS.ptr, uv?.length ?? 0,
      iS.ptr, idx.length,
      tgt >>> 0, err,
    ));
  });

  if (!handle) {
    return {
      positions: new Float32Array(0),
      normals: new Float32Array(0),
      uvs: new Float32Array(0),
      indices: new Uint32Array(0),
      vertexCount: 0,
      indexCount: 0,
      triangleCount: 0,
    };
  }

  try {
    const vCount = w.mesh_result_vertex_count(handle) >>> 0;
    const iCount = w.mesh_result_index_count(handle) >>> 0;
    if (vCount === 0 || iCount === 0) {
      return {
        positions: new Float32Array(0),
        normals: new Float32Array(0),
        uvs: new Float32Array(0),
        indices: new Uint32Array(0),
        vertexCount: 0,
        indexCount: 0,
        triangleCount: 0,
      };
    }
    return withSlabs(w, [vCount * 12, vCount * 12, vCount * 8, iCount * 4], ([pS, nS, uS, iS]) => {
      const ok = w.mesh_result_read(handle, pS.ptr, vCount * 3, nS.ptr, vCount * 3, uS.ptr, vCount * 2, iS.ptr, iCount);
      if (ok !== 1) throw new Error('Failed to read simplified mesh from WASM');
      return {
        positions: new Float32Array(w.memory.buffer, pS.ptr, vCount * 3).slice(),
        normals: new Float32Array(w.memory.buffer, nS.ptr, vCount * 3).slice(),
        uvs: new Float32Array(w.memory.buffer, uS.ptr, vCount * 2).slice(),
        indices: new Uint32Array(w.memory.buffer, iS.ptr, iCount).slice(),
        vertexCount: vCount,
        indexCount: iCount,
        triangleCount: (iCount / 3) | 0,
      };
    });
  } finally {
    w.mesh_result_destroy(handle);
  }
}

/**
 * Convenience helper that simplifies any Three.js / three.rt `BufferGeometry` and returns a new
 * geometry instance of the same class with updated `position`, `normal`, `uv`, and `index`.
 */
export function simplifyGeometry(geometry, { targetTriangles = null, ratio = 0.5, maxError = -1, engine = null } = {}) {
  const posAttr = geometry?.attributes?.position;
  if (!posAttr) throw new TypeError('simplifyGeometry requires geometry.attributes.position');
  const pos = toF32(posAttr.array);
  const vCount = (pos.length / 3) | 0;
  let idx;
  if (geometry.index?.array) {
    idx = toU32(geometry.index.array);
  } else {
    idx = new Uint32Array(vCount);
    for (let i = 0; i < vCount; i++) idx[i] = i;
  }
  const rawTris = (idx.length / 3) | 0;
  const tgt = targetTriangles != null ? targetTriangles : Math.max(1, Math.floor(rawTris * ratio));
  const res = simplifyMesh(pos, idx, {
    normals: geometry.attributes.normal?.array ?? null,
    uvs: geometry.attributes.uv?.array ?? null,
    targetTriangles: tgt,
    maxError,
    engine,
  });
  const GeoCtor = geometry.constructor;
  const AttrCtor = posAttr.constructor;
  const out = new GeoCtor();
  out.setAttribute('position', new AttrCtor(res.positions, 3));
  out.setAttribute('normal', new AttrCtor(res.normals, 3));
  if (geometry.attributes.uv) out.setAttribute('uv', new AttrCtor(res.uvs, 2));
  out.setIndex(new AttrCtor(res.indices, 1));
  out.computeBoundingSphere?.();
  out.computeBoundingBox?.();
  return out;
}

/** Computes an object's projected diameter as a fraction of viewport height (`[0, 100]`). */
export function lodProjectedFraction(camPos, objPos, radius, fovyDeg = 45, engine = null) {
  const w = requireEngine(engine);
  const [cx, cy, cz] = vec3XYZ(camPos);
  const [ox, oy, oz] = vec3XYZ(objPos);
  return w.mesh_lod_projected_fraction(cx, cy, cz, ox, oy, oz, radius, fovyDeg);
}

/** Selects the active LOD level index using screen-space projected radius and per-level hysteresis. */
export function selectLodLevel(thresholds, radius, hysteresis, camPos, objPos, fovyDeg = 45, prevLod = 0xffffffff, engine = null) {
  const w = requireEngine(engine);
  const thr = toF32(thresholds);
  const [cx, cy, cz] = vec3XYZ(camPos);
  const [ox, oy, oz] = vec3XYZ(objPos);
  return withSlabs(w, [thr.byteLength], ([tS]) => {
    if (thr.length) new Float32Array(w.memory.buffer, tS.ptr, thr.length).set(thr);
    return w.mesh_lod_select(tS.ptr, thr.length, radius, hysteresis, cx, cy, cz, ox, oy, oz, fovyDeg, prevLod >>> 0) >>> 0;
  });
}

/** Builds a progressive screen-space LOD chain (LOD0 + simplified ratios) with hysteresis selector. */
export function generateLodChain(positions, indices, { normals = null, uvs = null, ratios = [0.5, 0.25], maxError = -1, hysteresis = 0.08, engine = null } = {}) {
  const w = requireEngine(engine);
  const pos = toF32(positions);
  const idx = toU32(indices);
  const nrm = toF32(normals);
  const uv = toF32(uvs);
  const rat = toF32(ratios);

  const handle = withSlabs(w, [pos.byteLength, nrm?.byteLength ?? 0, uv?.byteLength ?? 0, idx.byteLength, rat.byteLength], ([pS, nS, uS, iS, rS]) => {
    if (pos.length) new Float32Array(w.memory.buffer, pS.ptr, pos.length).set(pos);
    if (nrm?.length) new Float32Array(w.memory.buffer, nS.ptr, nrm.length).set(nrm);
    if (uv?.length) new Float32Array(w.memory.buffer, uS.ptr, uv.length).set(uv);
    if (idx.length) new Uint32Array(w.memory.buffer, iS.ptr, idx.length).set(idx);
    if (rat.length) new Float32Array(w.memory.buffer, rS.ptr, rat.length).set(rat);
    return normalizeHandle(w.mesh_lod_chain_begin(
      pS.ptr, pos.length,
      nS.ptr, nrm?.length ?? 0,
      uS.ptr, uv?.length ?? 0,
      iS.ptr, idx.length,
      rS.ptr, rat.length,
      Number.isNaN(maxError) ? NaN : Number(maxError),
    ));
  });

  if (!handle) {
    return {
      radius: 0.5,
      hysteresis,
      thresholds: new Float32Array(0),
      levels: [],
      selectLod: () => 0,
    };
  }

  try {
    const count = w.mesh_lod_chain_count(handle) >>> 0;
    const radius = w.mesh_lod_chain_radius(handle);
    const levels = [];
    const thresholds = new Float32Array(count);
    withSlabs(w, [16], ([cS]) => {
      for (let lv = 0; lv < count; lv++) {
        const thr = w.mesh_lod_chain_threshold(handle, lv);
        thresholds[lv] = thr;
        if (w.mesh_lod_chain_level_counts(handle, lv, cS.ptr, 2) !== 1) {
          throw new Error(`Failed to query LOD level ${lv} counts`);
        }
        const counts = new Uint32Array(w.memory.buffer, cS.ptr, 2);
        const vCount = counts[0], iCount = counts[1];
        if (vCount === 0 || iCount === 0) {
          levels.push({
            minScreenFraction: thr,
            positions: new Float32Array(0),
            normals: new Float32Array(0),
            uvs: new Float32Array(0),
            indices: new Uint32Array(0),
            vertexCount: 0,
            indexCount: 0,
            triangleCount: 0,
          });
          continue;
        }
        const mesh = withSlabs(w, [vCount * 12, vCount * 12, vCount * 8, iCount * 4], ([pS, nS, uS, iS]) => {
          const ok = w.mesh_lod_chain_read_level(handle, lv, pS.ptr, vCount * 3, nS.ptr, vCount * 3, uS.ptr, vCount * 2, iS.ptr, iCount);
          if (ok !== 1) throw new Error(`Failed to read LOD level ${lv}`);
          return {
            minScreenFraction: thr,
            positions: new Float32Array(w.memory.buffer, pS.ptr, vCount * 3).slice(),
            normals: new Float32Array(w.memory.buffer, nS.ptr, vCount * 3).slice(),
            uvs: new Float32Array(w.memory.buffer, uS.ptr, vCount * 2).slice(),
            indices: new Uint32Array(w.memory.buffer, iS.ptr, iCount).slice(),
            vertexCount: vCount,
            indexCount: iCount,
            triangleCount: (iCount / 3) | 0,
          };
        });
        levels.push(mesh);
      }
    });
    return {
      radius,
      hysteresis,
      thresholds,
      levels,
      selectLod(camPos, objPos, fovyDeg = 45, prevLod = 0xffffffff) {
        return selectLodLevel(thresholds, radius, hysteresis, camPos, objPos, fovyDeg, prevLod, w);
      },
    };
  } finally {
    w.mesh_lod_chain_destroy(handle);
  }
}

// ---------------------------------------------------------------------------
// EXT_meshopt_compression Decoder & Drop-In GLTFLoader MeshoptDecoder
// ---------------------------------------------------------------------------

function throwMeshoptError(op, code) {
  const name = MESHOPT_ERRORS[code] ?? `Error(${code})`;
  throw new Error(`${op} failed: ${name}`);
}

export function decodeMeshoptVertexBuffer(vertexCount, vertexSize, encoded, out = null, engine = null) {
  const w = requireEngine(engine);
  const src = toU8(encoded);
  const outBytes = (vertexCount >>> 0) * (vertexSize >>> 0);
  const target = out ?? new Uint8Array(outBytes);
  if (target.byteLength < outBytes) throw new RangeError('Output buffer is smaller than vertexCount * vertexSize');
  withSlabs(w, [src.byteLength, outBytes], ([inS, outS]) => {
    if (src.length) new Uint8Array(w.memory.buffer, inS.ptr, src.length).set(src);
    const rc = w.meshopt_decode_vertex(vertexCount >>> 0, vertexSize >>> 0, inS.ptr, src.length, outS.ptr, outBytes);
    if (rc !== 1) throwMeshoptError('decodeMeshoptVertexBuffer', rc);
    if (outBytes) target.set(new Uint8Array(w.memory.buffer, outS.ptr, outBytes));
  });
  return target;
}

export function decodeMeshoptIndexBuffer(indexCount, indexSize, encoded, out = null, engine = null) {
  const w = requireEngine(engine);
  const src = toU8(encoded);
  const outBytes = (indexCount >>> 0) * (indexSize >>> 0);
  const target = out ?? new Uint8Array(outBytes);
  if (target.byteLength < outBytes) throw new RangeError('Output buffer is smaller than indexCount * indexSize');
  withSlabs(w, [src.byteLength, outBytes], ([inS, outS]) => {
    if (src.length) new Uint8Array(w.memory.buffer, inS.ptr, src.length).set(src);
    const rc = w.meshopt_decode_index(indexCount >>> 0, indexSize >>> 0, inS.ptr, src.length, outS.ptr, outBytes);
    if (rc !== 1) throwMeshoptError('decodeMeshoptIndexBuffer', rc);
    if (outBytes) target.set(new Uint8Array(w.memory.buffer, outS.ptr, outBytes));
  });
  return target;
}

export function decodeMeshoptIndexSequence(indexCount, indexSize, encoded, out = null, engine = null) {
  const w = requireEngine(engine);
  const src = toU8(encoded);
  const outBytes = (indexCount >>> 0) * (indexSize >>> 0);
  const target = out ?? new Uint8Array(outBytes);
  if (target.byteLength < outBytes) throw new RangeError('Output buffer is smaller than indexCount * indexSize');
  withSlabs(w, [src.byteLength, outBytes], ([inS, outS]) => {
    if (src.length) new Uint8Array(w.memory.buffer, inS.ptr, src.length).set(src);
    const rc = w.meshopt_decode_sequence(indexCount >>> 0, indexSize >>> 0, inS.ptr, src.length, outS.ptr, outBytes);
    if (rc !== 1) throwMeshoptError('decodeMeshoptIndexSequence', rc);
    if (outBytes) target.set(new Uint8Array(w.memory.buffer, outS.ptr, outBytes));
  });
  return target;
}

export function decodeMeshoptFilter(buffer, count, stride, filter, engine = null) {
  const w = requireEngine(engine);
  const filterId = parseFilter(filter);
  if (filterId < 0) throw new RangeError(`Unsupported meshopt filter: ${filter}`);
  const data = toU8(buffer);
  const out = buffer instanceof Uint8Array ? buffer : new Uint8Array(data);
  withSlabs(w, [data.byteLength], ([bufS]) => {
    if (data.length) new Uint8Array(w.memory.buffer, bufS.ptr, data.length).set(data);
    const rc = w.meshopt_decode_filter(filterId, count >>> 0, stride >>> 0, bufS.ptr, data.length);
    if (rc !== 1) throwMeshoptError('decodeMeshoptFilter', rc);
    if (data.length) out.set(new Uint8Array(w.memory.buffer, bufS.ptr, data.length));
  });
  return out;
}

export function decodeMeshoptBufferView(mode, filter, count, stride, encoded, out = null, engine = null) {
  const w = requireEngine(engine);
  const modeId = parseMode(mode);
  const filterId = parseFilter(filter);
  if (modeId < 0) throw new RangeError(`Unsupported meshopt mode: ${mode}`);
  if (filterId < 0) throw new RangeError(`Unsupported meshopt filter: ${filter}`);
  const src = toU8(encoded);
  const outBytes = (count >>> 0) * (stride >>> 0);
  const target = out ?? new Uint8Array(outBytes);
  if (target.byteLength < outBytes) throw new RangeError('Output buffer is smaller than count * stride');
  withSlabs(w, [src.byteLength, outBytes], ([inS, outS]) => {
    if (src.length) new Uint8Array(w.memory.buffer, inS.ptr, src.length).set(src);
    const rc = w.meshopt_decode_buffer_view(modeId, filterId, count >>> 0, stride >>> 0, inS.ptr, src.length, outS.ptr, outBytes);
    if (rc !== 1) throwMeshoptError('decodeMeshoptBufferView', rc);
    if (outBytes) target.set(new Uint8Array(w.memory.buffer, outS.ptr, outBytes));
  });
  return target;
}

export function encodeMeshoptVertexBuffer(vertexCount, vertexSize, vertices, engine = null) {
  const w = requireEngine(engine);
  const src = toU8(vertices);
  const handle = withSlabs(w, [src.byteLength], ([inS]) => {
    if (src.length) new Uint8Array(w.memory.buffer, inS.ptr, src.length).set(src);
    return normalizeHandle(w.meshopt_encode_vertex_begin(vertexCount >>> 0, vertexSize >>> 0, inS.ptr, src.length));
  });
  const encoded = readBytesHandle(w, handle);
  if (!encoded) throw new Error('encodeMeshoptVertexBuffer failed');
  return encoded;
}

export function encodeMeshoptIndexBuffer(indices, engine = null) {
  const w = requireEngine(engine);
  const src = toU32(indices);
  const handle = withSlabs(w, [src.byteLength], ([inS]) => {
    if (src.length) new Uint32Array(w.memory.buffer, inS.ptr, src.length).set(src);
    return normalizeHandle(w.meshopt_encode_index_begin(inS.ptr, src.length));
  });
  const encoded = readBytesHandle(w, handle);
  if (!encoded) throw new Error('encodeMeshoptIndexBuffer failed');
  return encoded;
}

/**
 * Returns a pure-Blood `MeshoptDecoder` object drop-in compatible with
 * `GLTFLoader.setMeshoptDecoder(createMeshoptDecoder())` (supports both sync and async hooks).
 */
export function createMeshoptDecoder(engine = null) {
  const resolveEngine = () => (engine ? Promise.resolve(engine) : initMeshTools(undefined, { required: true }));
  return {
    get ready() {
      return isMeshWasmExports(engine ?? meshToolsEngine) ? Promise.resolve() : resolveEngine().then(() => {});
    },
    decodeGltfBuffer(target, count, size, source, mode, filter = 'NONE') {
      decodeMeshoptBufferView(mode, filter, count, size, source, target, engine);
    },
    async decodeGltfBufferAsync(count, size, source, mode, filter = 'NONE') {
      const w = isMeshWasmExports(engine ?? meshToolsEngine) ? (engine ?? meshToolsEngine) : await resolveEngine();
      return decodeMeshoptBufferView(mode, filter, count, size, source, null, w);
    },
  };
}

// ---------------------------------------------------------------------------
// KTX2 v2 Container Parser, Encoder, Safe Y-Flip, & BC3/BC7 CPU Decoders
// ---------------------------------------------------------------------------

function throwKtx2Error(op, code) {
  const name = KTX2_ERRORS[code] ?? `Error(${code})`;
  throw new Error(`${op} failed: ${name}`);
}

export function validateKtx2(bytes, engine = null) {
  const w = requireEngine(engine);
  const src = toU8(bytes);
  const code = withSlabs(w, [src.byteLength], ([inS]) => {
    if (src.length) new Uint8Array(w.memory.buffer, inS.ptr, src.length).set(src);
    return w.ktx2_validate(inS.ptr, src.length);
  });
  return { ok: code === 0, code, error: code === 0 ? null : (KTX2_ERRORS[code] ?? `Error(${code})`) };
}

/**
 * Parses a KTX2 v2 2D container (`NONE` and `ZSTD` supercompression; `Rgba8*`, `Bc3*`, `Bc7*`,
 * `Astc4x4*`; `"KTXorientation"` detection). Optionally applies safe Y-flip (`flipY`) and/or CPU
 * RGBA8 decode (`decodeRgba`) for mip 0.
 */
export function parseKtx2(bytes, { flipY = false, decodeRgba = false, engine = null } = {}) {
  const w = requireEngine(engine);
  const src = toU8(bytes);
  const handle = withSlabs(w, [src.byteLength], ([inS]) => {
    if (src.length) new Uint8Array(w.memory.buffer, inS.ptr, src.length).set(src);
    return normalizeHandle(w.ktx2_parse_begin(inS.ptr, src.length));
  });
  if (!handle) {
    const check = validateKtx2(src, w);
    throw new Error(`parseKtx2 failed: ${check.error ?? 'InvalidKtx2'}`);
  }

  try {
    let flippedY = false;
    if (flipY) flippedY = w.ktx2_flip_y(handle) === 1;
    const info = withSlabs(w, [32], ([iS]) => {
      if (w.ktx2_info(handle, iS.ptr, 7) !== 1) throw new Error('Failed to read KTX2 header metadata');
      return new Uint32Array(w.memory.buffer, iS.ptr, 7).slice();
    });
    const [width, height, format, vkFormat, isSrgbU32, yUpU32, levelCount] = info;
    const levels = [];
    withSlabs(w, [16], ([lS]) => {
      for (let lv = 0; lv < levelCount; lv++) {
        if (w.ktx2_level_info(handle, lv, lS.ptr, 3) !== 1) throw new Error(`Failed to read KTX2 mip ${lv} info`);
        const [mw, mh, byteLen] = new Uint32Array(w.memory.buffer, lS.ptr, 3);
        const data = withSlabs(w, [byteLen], ([dS]) => {
          if (byteLen && w.ktx2_level_read(handle, lv, dS.ptr, byteLen) !== 1) {
            throw new Error(`Failed to read KTX2 mip ${lv} bytes`);
          }
          return byteLen ? new Uint8Array(w.memory.buffer, dS.ptr, byteLen).slice() : new Uint8Array(0);
        });
        levels.push({ width: mw, height: mh, data });
      }
    });
    let rgba = null;
    if (decodeRgba) {
      const outBytes = width * height * 4;
      rgba = withSlabs(w, [outBytes], ([rS]) => {
        const rc = w.ktx2_decode_rgba(handle, rS.ptr, outBytes);
        if (rc !== 1) throwKtx2Error('ktx2_decode_rgba', rc);
        return new Uint8Array(w.memory.buffer, rS.ptr, outBytes).slice();
      });
    }
    return {
      width,
      height,
      format,
      formatName: Ktx2FormatName[format] ?? `unknown(${format})`,
      vkFormat,
      isSrgb: isSrgbU32 === 1,
      orientationYUp: yUpU32 === 1,
      flippedY,
      levels,
      rgba,
    };
  } finally {
    w.ktx2_destroy(handle);
  }
}

export function encodeKtx2(width, height, format, mip0, { zstd = false, orientationYUp = false, engine = null } = {}) {
  const w = requireEngine(engine);
  const formatId = parseKtx2Format(format);
  const src = toU8(mip0);
  const handle = withSlabs(w, [src.byteLength], ([inS]) => {
    if (src.length) new Uint8Array(w.memory.buffer, inS.ptr, src.length).set(src);
    return normalizeHandle(w.ktx2_encode_begin(width >>> 0, height >>> 0, formatId >>> 0, inS.ptr, src.length, zstd ? 1 : 0, orientationYUp ? 1 : 0));
  });
  const bytes = readBytesHandle(w, handle);
  if (!bytes) throw new Error('encodeKtx2 failed: invalid dimensions, format, or mip0 byte length');
  return bytes;
}

export function decodeBc3Rgba(width, height, blocks, out = null, engine = null) {
  const w = requireEngine(engine);
  const src = toU8(blocks);
  const outBytes = (width >>> 0) * (height >>> 0) * 4;
  const target = out ?? new Uint8Array(outBytes);
  if (target.byteLength < outBytes) throw new RangeError('Output buffer is smaller than width * height * 4');
  withSlabs(w, [src.byteLength, outBytes], ([inS, outS]) => {
    if (src.length) new Uint8Array(w.memory.buffer, inS.ptr, src.length).set(src);
    const rc = w.ktx2_decode_bc3_rgba(width >>> 0, height >>> 0, inS.ptr, src.length, outS.ptr, outBytes);
    if (rc !== 1) throwKtx2Error('decodeBc3Rgba', rc);
    if (outBytes) target.set(new Uint8Array(w.memory.buffer, outS.ptr, outBytes));
  });
  return target;
}

export function decodeBc7Rgba(width, height, blocks, out = null, engine = null) {
  const w = requireEngine(engine);
  const src = toU8(blocks);
  const outBytes = (width >>> 0) * (height >>> 0) * 4;
  const target = out ?? new Uint8Array(outBytes);
  if (target.byteLength < outBytes) throw new RangeError('Output buffer is smaller than width * height * 4');
  withSlabs(w, [src.byteLength, outBytes], ([inS, outS]) => {
    if (src.length) new Uint8Array(w.memory.buffer, inS.ptr, src.length).set(src);
    const rc = w.ktx2_decode_bc7_rgba(width >>> 0, height >>> 0, inS.ptr, src.length, outS.ptr, outBytes);
    if (rc !== 1) throwKtx2Error('decodeBc7Rgba', rc);
    if (outBytes) target.set(new Uint8Array(w.memory.buffer, outS.ptr, outBytes));
  });
  return target;
}
