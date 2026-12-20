// A live binding lets renderers and helpers share the module without importing the shim.
export let engine = null;
export async function initRattleEngine(wasmUrl = new URL('../wasm/threert_engine.wasm', import.meta.url), { required = false } = {}) {
  try {
    if (!wasmUrl) { engine = null; return null; }
    if (wasmUrl.memory) engine = wasmUrl; // injectable ABI fixture
    else {
      const response = await fetch(wasmUrl);
      if (!response.ok) throw new Error(`${wasmUrl}: HTTP ${response.status}`);
      const result = response.headers.get('content-type')?.startsWith('application/wasm')
        ? await WebAssembly.instantiateStreaming(response, {}) : await WebAssembly.instantiate(await response.arrayBuffer(), {});
      engine = result.instance.exports;
    }
    if (!engine.memory || !engine.rattle_alloc || !engine.rattle_free) throw new Error('Missing Rattle allocator or memory');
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
export function asBytes(data) {
  if (typeof data === 'string') return new TextEncoder().encode(data);
  if (!data?.byteLength) throw new Error('Empty asset');
  return data instanceof ArrayBuffer ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
}
// The decoder returns tightly packed RGBA8, R8 or RG8. Never retain its transient slot.
export function decodeCompressedBlock(format,data,width,height) {
  const fmt = typeof format === 'number' ? format : Number(/^bc([1345])(?:-|$)/i.exec(format)?.[1]);
  const channels = {1:4,3:4,4:1,5:2}[fmt];
  if (!channels) throw new Error(`No WASM decoder for ${format}`);
  const bytes = asBytes(data);
  if (![width,height].every(n => Number.isSafeInteger(n) && n > 0) ||
      bytes.byteLength !== Math.ceil(width/4)*Math.ceil(height/4)*([1,4].includes(fmt) ? 8 : 16)) {
    throw new RangeError('Invalid compressed image dimensions or byte length');
  }
  return scratch(bytes.byteLength,(ptr,w) => {
    new Uint8Array(w.memory.buffer,ptr,bytes.byteLength).set(bytes);
    const size = w.rattle_decode_bc?.(fmt,ptr,bytes.byteLength,width,height);
    if (!size || size !== w.rattle_bc_out_len() || size !== width*height*channels) throw new Error(`BC${fmt} decoding failed`);
    return new Uint8Array(w.memory.buffer,w.rattle_bc_out_ptr(),size).slice();
  });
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
