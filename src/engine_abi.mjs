// A live binding lets renderers and helpers share the module without importing the shim.
export let engine = null;
export let bloodEngine = null;
export let bloodModule = null;
let bloodPending = null;
let bcPoolEngine = null, bcPoolPtr = 0, bcPoolBytes = 0;
let bloodBcEngine = null, bloodBcInPtr = 0, bloodBcInBytes = 0, bloodBcOutPtr = 0, bloodBcOutBytes = 0;

export function getCompiledBloodModule() {
  return bloodModule;
}

function resetBcPool() {
  if (bcPoolEngine && bcPoolPtr) {
    try { bcPoolEngine.rattle_free?.(bcPoolPtr, bcPoolBytes); } catch {}
  }
  bcPoolEngine = null; bcPoolPtr = 0; bcPoolBytes = 0;
}
function resetBloodBcPool() {
  if (bloodBcEngine) {
    if (bloodBcInPtr) try { bloodBcEngine.blood_free?.(bloodBcInPtr, bloodBcInBytes); } catch {}
    if (bloodBcOutPtr) try { bloodBcEngine.blood_free?.(bloodBcOutPtr, bloodBcOutBytes); } catch {}
  }
  bloodBcEngine = null; bloodBcInPtr = 0; bloodBcInBytes = 0; bloodBcOutPtr = 0; bloodBcOutBytes = 0;
}
function ensureBcInput(w, needed) {
  if (bcPoolEngine !== w) {
    resetBcPool();
    bcPoolEngine = w;
  }
  if (bcPoolPtr && needed <= bcPoolBytes) return bcPoolPtr;
  if (bcPoolPtr) { w.rattle_free(bcPoolPtr, bcPoolBytes); bcPoolPtr = 0; bcPoolBytes = 0; }
  const alloc = Math.ceil(needed / 64) * 64 || 64;
  const ptr = w.rattle_alloc(alloc);
  if (!ptr) throw new Error(`Cannot allocate ${alloc} WASM bytes`);
  bcPoolPtr = ptr; bcPoolBytes = alloc;
  return ptr;
}
function ensureBloodBcBuffers(w, inNeed, outNeed) {
  if (bloodBcEngine !== w) {
    resetBloodBcPool();
    bloodBcEngine = w;
  }
  if (!bloodBcInPtr || inNeed > bloodBcInBytes) {
    if (bloodBcInPtr) { w.blood_free(bloodBcInPtr, bloodBcInBytes); bloodBcInPtr = 0; bloodBcInBytes = 0; }
    const alloc = Math.ceil(inNeed / 64) * 64 || 64;
    const ptr = w.blood_alloc(alloc, 16) >>> 0;
    if (!ptr) throw new Error(`Cannot allocate ${alloc} Blood WASM bytes`);
    bloodBcInPtr = ptr; bloodBcInBytes = alloc;
  }
  if (!bloodBcOutPtr || outNeed > bloodBcOutBytes) {
    if (bloodBcOutPtr) { w.blood_free(bloodBcOutPtr, bloodBcOutBytes); bloodBcOutPtr = 0; bloodBcOutBytes = 0; }
    const alloc = Math.ceil(outNeed / 64) * 64 || 64;
    const ptr = w.blood_alloc(alloc, 16) >>> 0;
    if (!ptr) throw new Error(`Cannot allocate ${alloc} Blood WASM bytes`);
    bloodBcOutPtr = ptr; bloodBcOutBytes = alloc;
  }
  return { inPtr: bloodBcInPtr, outPtr: bloodBcOutPtr };
}
function bloodAutoDisabled() {
  if (globalThis.__THREERT_BLOOD__ === false) return true;
  try {
    const search = globalThis.location?.search;
    if (search && /(?:^|[?&])blood=(?:0|false|off)(?:&|$)/i.test(search)) return true;
  } catch {}
  return false;
}
async function instantiateWasmUrl(wasmUrl, captureModule = false) {
  const response = await fetch(wasmUrl);
  if (!response.ok) throw new Error(`${wasmUrl}: HTTP ${response.status}`);
  if (captureModule && typeof WebAssembly.compileStreaming === 'function') {
    const mod = response.headers.get('content-type')?.startsWith('application/wasm')
      ? await WebAssembly.compileStreaming(response)
      : await WebAssembly.compile(await response.arrayBuffer());
    const instance = await WebAssembly.instantiate(mod, {});
    return { exports: instance.exports, module: mod };
  }
  const result = response.headers.get('content-type')?.startsWith('application/wasm')
    ? await WebAssembly.instantiateStreaming(response, {}) : await WebAssembly.instantiate(await response.arrayBuffer(), {});
  return captureModule ? { exports: result.instance.exports, module: result.module } : result.instance.exports;
}
export async function initBloodEngine(wasmUrl = undefined, { required = false } = {}) {
  const isDefault = wasmUrl === undefined;
  if (isDefault) {
    if (bloodEngine) return bloodEngine;
    if (bloodPending) {
      const bw = await bloodPending;
      if (!bw && required) throw new Error('Blood WASM initialization failed');
      return bw;
    }
  }
  if (!isDefault && !wasmUrl) {
    resetBloodBcPool();
    bloodEngine = null;
    bloodModule = null;
    bloodPending = null;
    return null;
  }
  let run = null;
  run = (async () => {
    resetBloodBcPool();
    try {
      const target = isDefault ? new URL('../wasm/threert_blood.wasm', import.meta.url) : wasmUrl;
      if (target instanceof WebAssembly.Module) {
        const inst = await WebAssembly.instantiate(target, {});
        bloodEngine = inst.exports;
        bloodModule = target;
      } else if (target && target.memory) {
        // Injected exports need not belong to the previously compiled module.
        bloodEngine = target;
        bloodModule = null;
      } else if (isDefault && bloodModule) {
        const inst = await WebAssembly.instantiate(bloodModule, {});
        bloodEngine = inst.exports;
      } else {
        const res = await instantiateWasmUrl(target, true);
        bloodEngine = res.exports;
        bloodModule = res.module || null;
      }
      if (!bloodEngine.memory || !bloodEngine.blood_alloc || !bloodEngine.blood_free) {
        throw new Error('Missing Blood allocator or memory');
      }
      if (typeof bloodEngine.__wasm_call_ctors === 'function') bloodEngine.__wasm_call_ctors();
      return bloodEngine;
    } catch (error) {
      bloodEngine = null;
      bloodModule = null;
      if (required) throw error;
      return null;
    } finally {
      if (isDefault && bloodPending === run) bloodPending = null;
    }
  })();
  if (isDefault) bloodPending = run;
  return run;
}
// auto retains the compatibility ABI plus optional Blood acceleration. The two
// explicit modes never load the other backend, even on initialization failure.
export async function initRattleEngine(wasmUrl = new URL('../wasm/threert_engine.wasm', import.meta.url), {
  required = false, blood, bloodOnly = false, mode = 'auto',
} = {}) {
  if (bloodOnly) mode = 'blood';
  if (mode !== 'auto' && mode !== 'blood' && mode !== 'compat') throw new RangeError(`Invalid engine mode: ${mode}`);
  resetBcPool();
  if (!wasmUrl) {
    engine = null;
    return initBloodEngine(null);
  }
  const bloodTarget = blood === true ? undefined : blood;
  if (mode === 'blood') {
    engine = null;
    if (bloodTarget === false || bloodTarget === null) {
      await initBloodEngine(null);
      if (required) throw new Error('Blood WASM is required but disabled');
      return null;
    }
    try {
      return await initBloodEngine(bloodTarget ?? (wasmUrl.blood_alloc ? wasmUrl : undefined), { required });
    } catch (error) {
      if (required) throw new Error(`Blood WASM initialization failed: ${error.message}`, { cause: error });
      return null;
    }
  }
  try {
    const isFixture = !!wasmUrl.memory;
    const wantBlood = mode === 'auto' && (bloodTarget === undefined ? !isFixture && !bloodAutoDisabled() : !!bloodTarget);
    const bloodPromise = initBloodEngine(wantBlood ? bloodTarget : null);
    if (isFixture) engine = wasmUrl; // injectable ABI fixture
    else engine = await instantiateWasmUrl(wasmUrl);
    if (!engine.memory || !engine.rattle_alloc || !engine.rattle_free) throw new Error('Missing Rattle allocator or memory');
    await bloodPromise;
    return engine;
  } catch (error) {
    engine = null;
    if (required) throw error;
    console.warn('Rattle WASM unavailable; using standalone JS features.', error); return null;
  }
}
export function wasm() {
  if (!engine) throw new Error('This operation requires await initRattleEngine(url, { required: true })');
  return engine;
}
export function scratch(bytes, fn) {
  const w = wasm(), p = w.rattle_alloc(bytes);
  if (!p) throw new Error(`Cannot allocate ${bytes} WASM bytes`);
  try { return fn(p, w); } finally { w.rattle_free(p, bytes); }
}
export function bloodScratch(bytes, fn) {
  const w = bloodEngine;
  if (!w) throw new Error('Blood WASM engine is not attached');
  const alloc = Math.ceil(bytes / 16) * 16 || 16;
  const p = w.blood_alloc(alloc, 16) >>> 0;
  if (!p) throw new Error(`Cannot allocate ${alloc} Blood WASM bytes`);
  try { return fn(p, w); } finally { w.blood_free(p, alloc); }
}
export function asBytes(data) {
  if (typeof data === 'string') return new TextEncoder().encode(data);
  if (!data?.byteLength) throw new Error('Empty asset');
  return data instanceof ArrayBuffer ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
}
// The decoder returns tightly packed RGBA8, R8 or RG8. Never retain its transient slot.
// Prefers zero-allocation Blood WASM (`blood_decode_bc`) when active, falling back to `rattle_decode_bc`.
export function decodeCompressedBlock(format,data,width,height,out) {
  const fmt = typeof format === 'number' ? format : Number(/^bc([1345])(?:-|$)/i.exec(format)?.[1]);
  const channels = {1:4,3:4,4:1,5:2}[fmt];
  if (!channels) throw new Error(`No WASM decoder for ${format}`);
  const bytes = asBytes(data);
  if (![width,height].every(n => Number.isSafeInteger(n) && n > 0) ||
      bytes.byteLength !== Math.ceil(width/4)*Math.ceil(height/4)*([1,4].includes(fmt) ? 8 : 16)) {
    throw new RangeError('Invalid compressed image dimensions or byte length');
  }
  const outBytes = width * height * channels;
  if (out !== undefined) {
    if (!(out instanceof Uint8Array) || out.length < outBytes) {
      throw new RangeError(`Output buffer too small: need ${outBytes} bytes`);
    }
  }
  if (bloodEngine?.blood_decode_bc) {
    const bw = bloodEngine;
    const { inPtr, outPtr } = ensureBloodBcBuffers(bw, bytes.byteLength, outBytes);
    new Uint8Array(bw.memory.buffer, inPtr, bytes.byteLength).set(bytes);
    const size = bw.blood_decode_bc(fmt, inPtr, bytes.byteLength, width, height, outPtr, outBytes) >>> 0;
    if (size !== outBytes) throw new Error(`BC${fmt} decoding failed`);
    const src = new Uint8Array(bw.memory.buffer, outPtr, size);
    if (out !== undefined) {
      out.set(src, 0);
      return out.length === size ? out : out.subarray(0, size);
    }
    return src.slice();
  }
  const w = wasm();
  const ptr = ensureBcInput(w, bytes.byteLength);
  new Uint8Array(w.memory.buffer, ptr, bytes.byteLength).set(bytes);
  const size = w.rattle_decode_bc?.(fmt, ptr, bytes.byteLength, width, height);
  if (!size || size !== w.rattle_bc_out_len() || size !== outBytes) throw new Error(`BC${fmt} decoding failed`);
  const src = new Uint8Array(w.memory.buffer, w.rattle_bc_out_ptr(), size);
  if (out !== undefined) {
    out.set(src, 0);
    return out.length === size ? out : out.subarray(0, size);
  }
  return src.slice();
}
export function parse(data, exportName, fallback) {
  const bytes = asBytes(data);
  return scratch(bytes.byteLength, (p, w) => {
    new Uint8Array(w.memory.buffer, p, bytes.byteLength).set(bytes);
    const count = w[exportName]?.(p, bytes.byteLength);
    if (count) return { count, full: true };
    const legacy = fallback && w[fallback]?.(p, bytes.byteLength);
    if (!legacy) throw new Error(`${exportName} rejected asset`);
    return { count: legacy, full: false };
  });
}
