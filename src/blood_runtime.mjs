// Blood WASM primary runtime helpers, compile-once WebAssembly.Module worker sharing,
// and high-throughput SIMD128 data packers (`three-rattle/blood`).
import { bloodEngine, initBloodEngine, getCompiledBloodModule, bloodScratch } from './engine_abi.mjs';
import { DataUtils } from './three_core_utils.mjs';

export { bloodEngine, initBloodEngine, getCompiledBloodModule, bloodScratch };

/** Returns `true` when the zero-import Blood WASM engine is attached and ready. */
export function isBloodReady() {
  return !!(bloodEngine && bloodEngine.memory && bloodEngine.blood_alloc);
}

/**
 * Ensures `threert_blood.wasm` is compiled once on the calling thread and returns
 * the structured-cloneable `WebAssembly.Module` for zero-fetch `postMessage` worker sharing.
 */
export async function ensureCompiledBloodModule(wasmUrl = undefined) {
  const existing = getCompiledBloodModule();
  if (existing) return existing;
  await initBloodEngine(wasmUrl, { required: false });
  return getCompiledBloodModule();
}

/**
 * Converts a `Float32Array` to IEEE-754 binary16 `Uint16Array` words using Blood WASM
 * `blood_f32_to_f16` when attached, with exact JS fallback.
 */
export function float32ToFloat16Fast(src, out = null) {
  const n = src?.length || 0;
  const dst = out && out.length >= n ? out : new Uint16Array(n);
  if (!n) return dst;
  const bw = bloodEngine;
  if (bw?.blood_f32_to_f16 && n >= 32) {
    const inBytes = ((n * 4 + 15) & ~15);
    const outBytes = n * 2;
    const ok = bloodScratch(inBytes + outBytes, (ptr, w) => {
      new Float32Array(w.memory.buffer, ptr, n).set(src.subarray ? src.subarray(0, n) : src);
      const written = w.blood_f32_to_f16(ptr, n, ptr + inBytes, n);
      if (written !== n) return false;
      dst.set(new Uint16Array(w.memory.buffer, ptr + inBytes, n), 0);
      return true;
    });
    if (ok) return dst;
  }
  for (let i = 0; i < n; i++) dst[i] = DataUtils.toHalfFloat(src[i]);
  return dst;
}

/**
 * Converts `count` 10-float TRS tuples `[px,py,pz, qx,qy,qz,qw, sx,sy,sz]` into
 * column-major 4x4 matrices (`16 * count` floats) using Blood WASM `blood_trs_to_mat4_batch`.
 */
export function packTrsMatrices(trs, count = Math.floor((trs?.length || 0) / 10), out = null) {
  const n = Math.max(0, count | 0);
  const dst = out && out.length >= n * 16 ? out : new Float32Array(n * 16);
  if (!n) return dst;
  const bw = bloodEngine;
  if (bw?.blood_trs_to_mat4_batch) {
    const inBytes = ((n * 40 + 15) & ~15);
    const outBytes = n * 64;
    const ok = bloodScratch(inBytes + outBytes, (ptr, w) => {
      new Float32Array(w.memory.buffer, ptr, n * 10).set(trs.subarray ? trs.subarray(0, n * 10) : trs.slice(0, n * 10));
      const rc = w.blood_trs_to_mat4_batch(ptr, n * 10, n >>> 0, ptr + inBytes, n * 16);
      if (rc !== n) return false;
      dst.set(new Float32Array(w.memory.buffer, ptr + inBytes, n * 16), 0);
      return true;
    });
    if (ok) return dst;
  }
  for (let i = 0; i < n; i++) {
    const t = i * 10, m = i * 16;
    const px = trs[t], py = trs[t + 1], pz = trs[t + 2];
    const qx = trs[t + 3], qy = trs[t + 4], qz = trs[t + 5], qw = trs[t + 6];
    const sx = trs[t + 7], sy = trs[t + 8], sz = trs[t + 9];
    const x2 = qx + qx, y2 = qy + qy, z2 = qz + qz;
    const xx = qx * x2, xy = qx * y2, xz = qx * z2;
    const yy = qy * y2, yz = qy * z2, zz = qz * z2;
    const wx = qw * x2, wy = qw * y2, wz = qw * z2;
    dst[m] = (1 - (yy + zz)) * sx; dst[m + 1] = (xy + wz) * sx; dst[m + 2] = (xz - wy) * sx; dst[m + 3] = 0;
    dst[m + 4] = (xy - wz) * sy; dst[m + 5] = (1 - (xx + zz)) * sy; dst[m + 6] = (yz + wx) * sy; dst[m + 7] = 0;
    dst[m + 8] = (xz + wy) * sz; dst[m + 9] = (yz - wx) * sz; dst[m + 10] = (1 - (xx + yy)) * sz; dst[m + 11] = 0;
    dst[m + 12] = px; dst[m + 13] = py; dst[m + 14] = pz; dst[m + 15] = 1;
  }
  return dst;
}
