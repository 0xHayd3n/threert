// Section 11 generators are synchronous. Never expose a view of a borrowed slot:
// the next allocation may grow memory and the next call can reuse its storage.
import { scratch, wasm } from './engine_abi.mjs';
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

export function generateAtmosphereLuts({
  planetId = 0, params, transW = 256, transH = 64, irrW = 64, irrH = 16,
  rSlices = 16, muH = 64, muSW = 32, nuSlices = 8,
} = {}) {
  const dims = {transW,transH,irrW,irrH,rSlices,muH,muSW,nuSlices};
  for (const [name,value] of Object.entries(dims)) uint(value,name,1,2048);
  return withBuffers('atmo_clear', w => {
    if (params === undefined) {
      uint(planetId,'planetId',0,5);
      if (!w.atmo_set_planet_preset(planetId)) throw new RangeError('Invalid atmosphere preset');
    } else {
      if (!(Array.isArray(params) || params instanceof Float32Array) || params.length !== 25 || !params.every(Number.isFinite)) {
        throw new RangeError('Expected 25 finite atmosphere parameters');
      }
      // Snapshot before allocating: the input itself may be a WASM view.
      const packed = Float32Array.from(params);
      scratch(packed.byteLength, ptr => {
        new Float32Array(w.memory.buffer,ptr,packed.length).set(packed);
        if (!w.atmo_set_custom_params(ptr,packed.length)) throw new RangeError('Invalid atmosphere parameters');
      });
    }
    if (!w.atmo_generate_luts(transW,transH,irrW,irrH,rSlices,muH,muSW,nuSlices)) {
      throw new RangeError('Invalid atmosphere LUT dimensions or values');
    }
    const width = muSW*nuSlices;
    const raw = {
      transmittance:copy(w,'atmo_transmittance',Uint16Array,w.atmo_transmittance_len(),4*transW*transH),
      irradiance:copy(w,'atmo_irradiance',Uint16Array,w.atmo_irradiance_len(),4*irrW*irrH),
      scattering:copy(w,'atmo_scattering',Uint16Array,w.atmo_scattering_len(),4*width*muH*rSlices),
    };
    return {
      transmittance:texture(raw.transmittance,transW,transH,0,true),
      irradiance:texture(raw.irradiance,irrW,irrH,0,true),
      scattering:texture(raw.scattering,width,muH,rSlices,true), dims, raw,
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
  return withBuffers('sky_terrain_clear', w =>
    copy(w,'sky_stars',Float32Array,w.sky_generate_stars(count,seed),count*8));
}

export function buildCurvedTerrainGrid(gridRes, outerRadius, planetRadius, altitude) {
  uint(gridRes,'gridRes',2,340);
  if (![outerRadius,planetRadius,altitude].every(Number.isFinite)) throw new RangeError('Expected finite terrain lengths');
  return withBuffers('sky_terrain_clear', w => {
    const vertexCount = w.terrain_build_curved_grid(gridRes,outerRadius,planetRadius,altitude);
    if (vertexCount !== gridRes*gridRes) throw new RangeError('Invalid terrain grid parameters');
    const vertices = copy(w,'terrain_vertices',Float32Array,w.terrain_vertices_len(),vertexCount*8);
    const indices = copy(w,'terrain_indices',Uint32Array,w.terrain_indices_len(),6*(gridRes-1)**2);
    return {vertices,indices,vertexCount,indexCount:indices.length};
  });
}
