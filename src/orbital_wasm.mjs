// Section 11 generators are synchronous. Never expose a view of a borrowed slot:
// the next allocation may grow memory and the next call can reuse its storage.
import { bloodEngine, bloodScratch, scratch, wasm } from './engine_abi.mjs';
import {
  ClampToEdgeWrapping, Data3DTexture, DataTexture, HalfFloatType, LinearFilter,
  RepeatWrapping, RGBA16FFormat, RGBAFormat, UnsignedByteType,
} from './scene.impl.mjs';

function withBuffers(clear, fn) {
  const w = wasm();
  if (typeof w[clear] !== 'function') throw new Error('This generator requires Section 11 of the Rattle WASM ABI');
  try { return fn(w); } finally { w[clear](); }
}

// Reject truncation and wraparound before WebAssembly converts JS numbers to i32.
function uint(value, name, min = 0, max = 0xffffffff) {
  if (!Number.isInteger(value) || value < min || value > max) throw new RangeError(`Invalid ${name}: expected ${min}..${max}`);
}
function copy(w, name, Type, count, expected) {
  if (!count || count !== expected) throw new RangeError(`Invalid ${name} result length`);
  const ptr = w[`${name}_ptr`]() >>> 0;
  if (!ptr) throw new Error(`Missing ${name} buffer`);
  return new Type(w.memory.buffer, ptr, count).slice();
}
function texture(data, width, height, depth, half) {
  const format = half ? RGBA16FFormat : RGBAFormat, type = half ? HalfFloatType : UnsignedByteType;
  const map = depth ? new Data3DTexture(data,width,height,depth,format,type) : new DataTexture(data,width,height,format,type);
  map.wrapS = map.wrapT = half ? ClampToEdgeWrapping : RepeatWrapping;
  if (depth) map.wrapR = map.wrapS;
  map.generateMipmaps = false;
  map.minFilter = map.magFilter = LinearFilter;
  map.needsUpdate = true;
  return map;
}

// Each backend owns a separate LRU. Only the private binary16 copies are cached;
// neither texture disposal nor writes to a returned image can affect another call.
const atmosphereCaches = new WeakMap();

export function generateAtmosphereLuts(options) {
  return requestAtmosphereLuts(options);
}

// Internal entry shared with three-rattle/blood. The optional worker receives
// validated, structured-cloneable inputs and returns just the three tables.
export function requestAtmosphereLuts({
  planetId = 0, params, transW = 256, transH = 64, irrW = 64, irrH = 16,
  rSlices = 16, muH = 64, muSW = 32, nuSlices = 8, cache = true,
} = {}, worker) {
  const dims = {transW,transH,irrW,irrH,rSlices,muH,muSW,nuSlices};
  for (const [name,value] of Object.entries(dims)) uint(value,name,1,2048);
  const width = muSW * nuSlices;
  uint(width, 'packed scattering width', 1, 2048);
  // Section 11: 4,194,304 texels per table. Both 2D tables are bounded by
  // their individual axes; the packed volume needs a separate product check.
  uint(width * muH * rSlices, 'scattering texel count', 1, 4_194_304);
  if (params === undefined) {
    uint(planetId,'planetId',0,5);
  } else {
    if (!(Array.isArray(params) || params instanceof Float32Array) || params.length !== 25 || !params.every(Number.isFinite)) {
      throw new RangeError('Expected 25 finite atmosphere parameters');
    }
    // Snapshot before any WASM allocation or async work. Key the actual f32 bits.
    params = Float32Array.from(params);
    if (!params.every(Number.isFinite)) throw new RangeError('Expected 25 finite atmosphere parameters');
    planetId = 0;
  }
  const blood = bloodEngine?.blood_atmo_generate_luts ? bloodEngine : null;
  const owner = blood ?? wasm();
  let entries, pending, key;
  function finish(tables) {
    const raw = entries ? {
      transmittance: tables.transmittance.slice(), irradiance: tables.irradiance.slice(),
      scattering: tables.scattering.slice(),
    } : tables;
    if (entries) {
      entries.delete(key);
      entries.set(key, tables);
      if (entries.size > 4) entries.delete(entries.keys().next().value);
    }
    return {
      transmittance: texture(raw.transmittance, transW, transH, 0, true),
      irradiance: texture(raw.irradiance, irrW, irrH, 0, true),
      scattering: texture(raw.scattering, width, muH, rSlices, true), dims, raw,
    };
  }
  if (cache) {
    if (!atmosphereCaches.has(owner)) {
      atmosphereCaches.set(owner, { entries: new Map(), pending: new Map() });
    }
    ({ entries, pending } = atmosphereCaches.get(owner));
    key = `${Object.values(dims)}:${params ? new Uint32Array(params.buffer) : planetId}`;
    if (entries.has(key)) return finish(entries.get(key));
  }
  if (blood && worker) {
    // Concurrent requests share the computation, never the caller's views.
    if (pending?.has(key)) return pending.get(key).then(finish);
    const work = worker({ ...dims, params, planetId, cache: false });
    if (pending) pending.set(key, work.finally(() => pending.delete(key)));
    return (pending?.get(key) ?? work).then(finish);
  }
  return finish(generateTables(dims, planetId, params));
}

function generateTables({transW, transH, irrW, irrH, rSlices, muH, muSW, nuSlices}, planetId, packed) {
  const width = muSW * nuSlices;
  if (bloodEngine?.blood_atmo_generate_luts) {
    const transLen = 4 * transW * transH;
    const irrLen = 4 * irrW * irrH;
    const scatLen = 4 * width * muH * rSlices;
    const paramsBytes = packed ? packed.byteLength : 0;
    const dimsOff = (paramsBytes + 15) & ~15;
    const transOff = dimsOff + 32;
    const irrOff = transOff + ((transLen * 2 + 15) & ~15);
    const scatOff = irrOff + ((irrLen * 2 + 15) & ~15);
    const totalBytes = scatOff + scatLen * 2;
    return bloodScratch(totalBytes, (ptr, bw) => {
      if (packed) new Float32Array(bw.memory.buffer, ptr, 25).set(packed);
      const dimsPtr = ptr + dimsOff;
      new Uint32Array(bw.memory.buffer, dimsPtr, 8).set([transW, transH, irrW, irrH, rSlices, muH, muSW, nuSlices]);
      const transPtr = ptr + transOff;
      const irrPtr = ptr + irrOff;
      const scatPtr = ptr + scatOff;
      const ok = bw.blood_atmo_generate_luts(
        planetId,
        packed ? ptr : dimsPtr, packed ? 25 : 0,
        dimsPtr, 8,
        transPtr, transLen,
        irrPtr, irrLen,
        scatPtr, scatLen,
      );
      if (ok !== 1) {
        throw new RangeError(packed ? 'Invalid atmosphere parameters' : 'Invalid atmosphere LUT dimensions or values');
      }
      return {
        transmittance: new Uint16Array(bw.memory.buffer, transPtr, transLen).slice(),
        irradiance: new Uint16Array(bw.memory.buffer, irrPtr, irrLen).slice(),
        scattering: new Uint16Array(bw.memory.buffer, scatPtr, scatLen).slice(),
      };
    });
  }
  return withBuffers('atmo_clear', w => {
    if (!packed) {
      if (!w.atmo_set_planet_preset(planetId)) throw new RangeError('Invalid atmosphere preset');
    } else {
      scratch(packed.byteLength, ptr => {
        new Float32Array(w.memory.buffer,ptr,packed.length).set(packed);
        if (!w.atmo_set_custom_params(ptr,packed.length)) throw new RangeError('Invalid atmosphere parameters');
      });
    }
    if (!w.atmo_generate_luts(transW,transH,irrW,irrH,rSlices,muH,muSW,nuSlices)) {
      throw new RangeError('Invalid atmosphere LUT dimensions or values');
    }
    return {
      transmittance:copy(w,'atmo_transmittance',Uint16Array,w.atmo_transmittance_len(),4*transW*transH),
      irradiance:copy(w,'atmo_irradiance',Uint16Array,w.atmo_irradiance_len(),4*irrW*irrH),
      scattering:copy(w,'atmo_scattering',Uint16Array,w.atmo_scattering_len(),4*width*muH*rSlices),
    };
  });
}

export function generateCloudVolumes({
  shapeSize = 64, detailSize = 32, curlSize = 128, weatherSize = 256,
  seed = 0, coverageBias = 0, anvilBias = 0,
} = {}) {
  uint(seed,'seed');
  uint(shapeSize,'shapeSize',8,128); uint(detailSize,'detailSize',8,128);
  uint(curlSize,'curlSize',8,4096); uint(weatherSize,'weatherSize',8,4096);
  if (![coverageBias,anvilBias].every(Number.isFinite)) throw new RangeError('Expected finite weather biases');
  if (bloodEngine?.blood_clouds_generate_shape_3d && bloodEngine.blood_clouds_generate_detail_3d &&
      bloodEngine.blood_clouds_generate_curl_2d && bloodEngine.blood_clouds_generate_weather_2d) {
    const genBytes = (bytes, fn) => bloodScratch(bytes, (ptr, bw) => {
      const got = fn(bw, ptr, bytes);
      if (got !== bytes) throw new RangeError('Invalid Blood cloud volume result length');
      return new Uint8Array(bw.memory.buffer, ptr, bytes).slice();
    });
    const shapeBytes = 4 * shapeSize * shapeSize * shapeSize;
    const detailBytes = 4 * detailSize * detailSize * detailSize;
    const curlBytes = 4 * curlSize * curlSize;
    const weatherBytes = 4 * weatherSize * weatherSize;
    return {
      shape: texture(genBytes(shapeBytes, (bw, p, n) => bw.blood_clouds_generate_shape_3d(shapeSize, seed, p, n)), shapeSize, shapeSize, shapeSize, false),
      detail: texture(genBytes(detailBytes, (bw, p, n) => bw.blood_clouds_generate_detail_3d(detailSize, seed, p, n)), detailSize, detailSize, detailSize, false),
      curl: texture(genBytes(curlBytes, (bw, p, n) => bw.blood_clouds_generate_curl_2d(curlSize, seed, p, n)), curlSize, curlSize, 0, false),
      weather: texture(genBytes(weatherBytes, (bw, p, n) => bw.blood_clouds_generate_weather_2d(weatherSize, seed, coverageBias, anvilBias, p, n)), weatherSize, weatherSize, 0, false),
    };
  }
  return withBuffers('clouds_clear', w => {
    function map(name, size, depth, bytes) {
      const data = copy(w,name,Uint8Array,bytes,4*size*size*(depth || 1));
      return texture(data,size,size,depth,false);
    }
    return {
      shape:map('clouds_shape',shapeSize,shapeSize,w.clouds_generate_shape_3d(shapeSize,seed)),
      detail:map('clouds_detail',detailSize,detailSize,w.clouds_generate_detail_3d(detailSize,seed)),
      curl:map('clouds_curl',curlSize,0,w.clouds_generate_curl_2d(curlSize,seed)),
      weather:map('clouds_weather',weatherSize,0,w.clouds_generate_weather_2d(weatherSize,seed,coverageBias,anvilBias)),
    };
  });
}

export function generateStarCatalog(count = 9096, seed = 0) {
  uint(count,'count',1,4194304); uint(seed,'seed');
  if (bloodEngine?.blood_sky_generate_stars) {
    const floats = count * 8;
    return bloodScratch(floats * 4, (ptr, bw) => {
      const got = bw.blood_sky_generate_stars(count, seed, ptr, floats);
      if (got !== floats) throw new RangeError('Invalid Blood sky_stars result length');
      return new Float32Array(bw.memory.buffer, ptr, floats).slice();
    });
  }
  return withBuffers('sky_terrain_clear', w =>
    copy(w,'sky_stars',Float32Array,w.sky_generate_stars(count,seed),count*8));
}

export function buildCurvedTerrainGrid(gridRes, outerRadius, planetRadius, altitude) {
  uint(gridRes,'gridRes',2,340);
  if (![outerRadius,planetRadius,altitude].every(Number.isFinite)) throw new RangeError('Expected finite terrain lengths');
  if (bloodEngine?.blood_terrain_build_curved_grid) {
    const vertexCount = gridRes * gridRes;
    const vFloats = vertexCount * 8;
    const iCount = 6 * (gridRes - 1) * (gridRes - 1);
    const vBytes = vFloats * 4;
    return bloodScratch(vBytes + iCount * 4, (ptr, bw) => {
      const idxPtr = ptr + vBytes;
      const got = bw.blood_terrain_build_curved_grid(gridRes, outerRadius, planetRadius, altitude, ptr, vFloats, idxPtr, iCount);
      if (got !== vertexCount) throw new RangeError('Invalid terrain grid parameters');
      const vertices = new Float32Array(bw.memory.buffer, ptr, vFloats).slice();
      const indices = new Uint32Array(bw.memory.buffer, idxPtr, iCount).slice();
      return { vertices, indices, vertexCount, indexCount: indices.length };
    });
  }
  return withBuffers('sky_terrain_clear', w => {
    const vertexCount = w.terrain_build_curved_grid(gridRes,outerRadius,planetRadius,altitude);
    if (vertexCount !== gridRes*gridRes) throw new RangeError('Invalid terrain grid parameters');
    const vertices = copy(w,'terrain_vertices',Float32Array,w.terrain_vertices_len(),vertexCount*8);
    const indices = copy(w,'terrain_indices',Uint32Array,w.terrain_indices_len(),6*(gridRes-1)**2);
    return {vertices,indices,vertexCount,indexCount:indices.length};
  });
}
