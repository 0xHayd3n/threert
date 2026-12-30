// Blood WASM primary runtime helpers, compile-once WebAssembly.Module worker sharing,
// and high-throughput SIMD128 data packers (`three-rattle/blood`).
import { bloodEngine, initBloodEngine, getCompiledBloodModule, bloodScratch } from './engine_abi.mjs';
import { requestAtmosphereLuts } from './orbital_wasm.mjs';

export { bloodEngine, initBloodEngine, getCompiledBloodModule, bloodScratch };

/** Generate owned textures, sharing the compiled Blood module with a short-lived worker. */
export async function generateAtmosphereLutsAsync(options) {
  const module = getCompiledBloodModule();
  if (!module || typeof Worker !== 'function') return requestAtmosphereLuts(options);
  const owner = bloodEngine;
  return requestAtmosphereLuts(options, async inputs => {
    let worker, result;
    try {
      worker = new Worker(new URL('./atmosphere_worker.mjs', import.meta.url), { type: 'module' });
      result = await new Promise((resolve, reject) => {
        worker.onmessage = event => resolve(event.data);
        worker.onerror = event => { event.preventDefault?.(); reject(new Error(event.message)); };
        worker.onmessageerror = () => reject(new Error('Cannot deserialize atmosphere tables'));
        worker.postMessage({ module, inputs });
      });
    } catch (error) {
      // A browser may expose Worker but block module scripts or module cloning.
      if (bloodEngine !== owner) throw error;
      return requestAtmosphereLuts(inputs).raw;
    } finally {
      worker?.terminate();
    }
    // A kernel failure is not a worker transport problem. Don't run it twice.
    if (result.error) throw result.error;
    return result.raw;
  });
}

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

// A resident slab belongs to the instance that allocated it, even if a later
// initBloodEngine call switches backends. Reacquire borrowed views after growth.
class ResidentSlab {
  constructor(engine, kernel, capacity, width, columns) {
    if (!engine?.[kernel] || !engine.memory || !engine.blood_alloc || !engine.blood_free) {
      throw new Error(`Blood WASM ${kernel} is unavailable`);
    }
    const stride = Math.max(16, Math.ceil(capacity * width / 4) * 16);
    const bytes = stride * columns;
    if (!Number.isSafeInteger(capacity) || capacity < 0 || bytes > 0x7fffffff) {
      throw new RangeError('Invalid Blood workspace capacity');
    }
    const ptr = engine.blood_alloc(bytes, 16) >>> 0;
    if (!ptr) throw new Error(`Cannot allocate ${bytes} Blood workspace bytes`);
    this._engine = engine;
    this._ptr = ptr;
    this._bytes = bytes;
    this._stride = stride;
    this._length = capacity * width;
    this._views = [];
    this._capacity = capacity;
    new Uint8Array(engine.memory.buffer, ptr, bytes).fill(0);
  }
  get capacity() { return this._capacity; }
  get isDisposed() { return !this._ptr; }
  _column(i, Type = Float32Array) {
    if (!this._ptr) throw new Error('Blood workspace is disposed');
    const buffer = this._engine.memory.buffer;
    if (this._views[i]?.buffer !== buffer) {
      this._views[i] = new Type(buffer, this._ptr + i * this._stride, this._length);
    }
    return this._views[i];
  }
  _check(count) {
    if (!this._ptr) throw new Error('Blood workspace is disposed');
    if (!Number.isInteger(count) || count < 0 || count > this.capacity) throw new RangeError('Invalid Blood workspace count');
  }
  dispose() {
    if (!this._ptr) return;
    this._engine.blood_free(this._ptr, this._bytes);
    this._ptr = 0;
    this._views.length = 0;
    this._engine = null;
  }
}

/** Persistent particle columns. step returns the number of valid entries in alive. */
export class BloodParticleBuffer extends ResidentSlab {
  constructor(capacity, engine = bloodEngine) {
    super(engine, 'blood_particle_step_soa', capacity, 1, 9);
  }
  get px() { return this._column(0); }
  get py() { return this._column(1); }
  get pz() { return this._column(2); }
  get vx() { return this._column(3); }
  get vy() { return this._column(4); }
  get vz() { return this._column(5); }
  get age() { return this._column(6); }
  get life() { return this._column(7); }
  get alive() { return this._column(8, Uint32Array); }
  step(count, dt, dragMul, gx, gy, gz) {
    this._check(count);
    const p = this._ptr, s = this._stride;
    const alive = this._engine.blood_particle_step_soa(
      p, count, p + s, count, p + 2 * s, count, p + 3 * s, count,
      p + 4 * s, count, p + 5 * s, count, p + 6 * s, count, p + 7 * s, count,
      count, dt, dragMul, gx, gy, gz, p + 8 * s, count);
    if (alive < 0) throw new Error('Blood particle step failed');
    return alive;
  }
}

/** Persistent column-major matrix arrays. mul returns a borrowed output view. */
export class BloodMatrixBatch extends ResidentSlab {
  constructor(capacity, engine = bloodEngine) {
    super(engine, 'blood_mat4_mul_contig', capacity, 16, 3);
  }
  get a() { return this._column(0); }
  get b() { return this._column(1); }
  get out() { return this._column(2); }
  mul(count = this.capacity) {
    this._check(count);
    const p = this._ptr, s = this._stride, len = count * 16;
    if (this._engine.blood_mat4_mul_contig(p, len, p + s, len, count, p + 2 * s, len) !== count) {
      throw new Error('Blood matrix multiplication failed');
    }
    return count === this.capacity ? this.out : this.out.subarray(0, len);
  }
}

// Match particles.blood's f32_bits_to_f16_clamped, not DataUtils' ties-to-even
// conversion. Reading raw words also preserves NaN sign and payload bits.
function f32BitsToF16Clamped(bits) {
  const sign = (bits >>> 16) & 0x8000;
  const mag = bits & 0x7fffffff;
  const exp = (mag >>> 23) - 127;
  if (exp >= -14 && exp <= 15) return sign | ((mag - 0x38000000) >>> 13);
  if (exp < -24) return sign;
  const mant = mag & 0x7fffff;
  if (exp < -14) return sign | ((0x800000 | mant) >>> (-exp - 1));
  return sign | (exp === 128 ? 0x7c00 | (mant >>> 13) : 0x7bff);
}

/** Convert to binary16 words with truncation and finite overflow clamping. */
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
  const floats = src instanceof Float32Array ? src : Float32Array.from(src);
  let bits = new Uint32Array(floats.buffer, floats.byteOffset, n);
  if (dst.buffer === bits.buffer && dst.byteOffset > bits.byteOffset) bits = bits.slice();
  for (let i = 0; i < n; i++) dst[i] = f32BitsToF16Clamped(bits[i]);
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

/**
 * Stable 8-bit 4-pass LSD radix sort returning sorted index permutation for `u32` keys.
 * Uses Blood WASM `blood_radix_sort_u32` when attached, with exact stable JS fallback.
 */
export function radixSortU32(keys, count = keys?.length || 0, outOrder = null) {
  const n = Math.max(0, Math.min(count | 0, keys?.length || 0));
  const dst = outOrder && outOrder.length >= n ? outOrder : new Uint32Array(n);
  if (!n) return dst;
  const bw = bloodEngine;
  if (bw?.blood_radix_sort_u32) {
    const keysBytes = (n * 4 + 15) & ~15;
    const outBytes = (n * 4 + 15) & ~15;
    const scratchU32 = n * 2 + 512;
    const scratchBytes = (scratchU32 * 4 + 15) & ~15;
    const ok = bloodScratch(keysBytes + outBytes + scratchBytes, (ptr, w) => {
      const kPtr = ptr, oPtr = ptr + keysBytes, sPtr = oPtr + outBytes;
      new Uint32Array(w.memory.buffer, kPtr, n).set(keys.subarray ? keys.subarray(0, n) : keys.slice(0, n));
      const rc = w.blood_radix_sort_u32(kPtr, n, n >>> 0, oPtr, n, sPtr, scratchU32);
      if (rc < 0) return false;
      dst.set(new Uint32Array(w.memory.buffer, oPtr, n), 0);
      return true;
    });
    if (ok) return dst;
  }
  const idx = new Uint32Array(n);
  for (let i = 0; i < n; i++) idx[i] = i;
  idx.sort((a, b) => (keys[a] >>> 0) - (keys[b] >>> 0) || a - b);
  dst.set(idx, 0);
  return dst;
}

/**
 * Batch SIMD128 column-major 4x4 matrix multiplication (`out[i] = a[i] * b[i]`).
 * Uses Blood WASM `blood_mat4_mul_contig` (zero indirect job table) when available,
 * falling back to `blood_mat4_mul_batch` or exact JS.
 */
export function mulMat4Batch(a, b, count = Math.min((a?.length || 0) >> 4, (b?.length || 0) >> 4), out = null) {
  const n = Math.max(0, count | 0);
  const dst = out && out.length >= n * 16 ? out : new Float32Array(n * 16);
  if (!n) return dst;
  const bw = bloodEngine;
  if (bw?.blood_mat4_mul_contig) {
    const matBytes = (n * 64 + 63) & ~63;
    const ok = bloodScratch(matBytes * 3, (ptr, w) => {
      const aPtr = ptr, bPtr = ptr + matBytes, oPtr = bPtr + matBytes;
      new Float32Array(w.memory.buffer, aPtr, n * 16).set(a.subarray ? a.subarray(0, n * 16) : a.slice(0, n * 16));
      new Float32Array(w.memory.buffer, bPtr, n * 16).set(b.subarray ? b.subarray(0, n * 16) : b.slice(0, n * 16));
      const rc = w.blood_mat4_mul_contig(aPtr, n * 16, bPtr, n * 16, n >>> 0, oPtr, n * 16);
      if (rc !== n) return false;
      dst.set(new Float32Array(w.memory.buffer, oPtr, n * 16), 0);
      return true;
    });
    if (ok) return dst;
  } else if (bw?.blood_mat4_mul_batch) {
    const matBytes = (n * 64 + 15) & ~15;
    const jobBytes = (n * 12 + 15) & ~15;
    const ok = bloodScratch(matBytes * 3 + jobBytes, (ptr, w) => {
      const aPtr = ptr, bPtr = ptr + matBytes, oPtr = bPtr + matBytes, jPtr = oPtr + matBytes;
      new Float32Array(w.memory.buffer, aPtr, n * 16).set(a.subarray ? a.subarray(0, n * 16) : a.slice(0, n * 16));
      new Float32Array(w.memory.buffer, bPtr, n * 16).set(b.subarray ? b.subarray(0, n * 16) : b.slice(0, n * 16));
      const jobs = new Uint32Array(w.memory.buffer, jPtr, n * 3);
      for (let i = 0; i < n; i++) {
        const j = i * 3;
        jobs[j] = i; jobs[j + 1] = i; jobs[j + 2] = i;
      }
      const rc = w.blood_mat4_mul_batch(aPtr, n * 16, bPtr, n * 16, jPtr, n * 3, oPtr, n * 16);
      if (rc !== n) return false;
      dst.set(new Float32Array(w.memory.buffer, oPtr, n * 16), 0);
      return true;
    });
    if (ok) return dst;
  }
  for (let i = 0; i < n; i++) {
    const o = i * 16;
    const a00 = a[o], a10 = a[o + 1], a20 = a[o + 2], a30 = a[o + 3];
    const a01 = a[o + 4], a11 = a[o + 5], a21 = a[o + 6], a31 = a[o + 7];
    const a02 = a[o + 8], a12 = a[o + 9], a22 = a[o + 10], a32 = a[o + 11];
    const a03 = a[o + 12], a13 = a[o + 13], a23 = a[o + 14], a33 = a[o + 15];
    for (let c = 0; c < 16; c += 4) {
      const b0 = b[o + c], b1 = b[o + c + 1], b2 = b[o + c + 2], b3 = b[o + c + 3];
      dst[o + c] = a00 * b0 + a01 * b1 + a02 * b2 + a03 * b3;
      dst[o + c + 1] = a10 * b0 + a11 * b1 + a12 * b2 + a13 * b3;
      dst[o + c + 2] = a20 * b0 + a21 * b1 + a22 * b2 + a23 * b3;
      dst[o + c + 3] = a30 * b0 + a31 * b1 + a32 * b2 + a33 * b3;
    }
  }
  return dst;
}

/**
 * SIMD128 SoA particle kinematics step (`v = (v + g * dt) * dragMul`, `p += v * dt`, `age += dt`)
 * with alive-index compaction (`age < life`). Returns alive particle count.
 */
export function stepParticlesSoA(
  px, py, pz, vx, vy, vz, age, life, count, dt, dragMul, gx, gy, gz, outAlive = null,
) {
  const n = Math.max(0, count | 0);
  const aliveOut = outAlive && outAlive.length >= n ? outAlive : new Uint32Array(n);
  if (!n) return { aliveCount: 0, aliveIndices: aliveOut };
  const bw = bloodEngine;
  if (bw?.blood_particle_step_soa) {
    const arrBytes = (n * 4 + 15) & ~15;
    const aliveCount = bloodScratch(arrBytes * 9, (ptr, w) => {
      const p0 = ptr, p1 = p0 + arrBytes, p2 = p1 + arrBytes;
      const v0 = p2 + arrBytes, v1 = v0 + arrBytes, v2 = v1 + arrBytes;
      const a0 = v2 + arrBytes, l0 = a0 + arrBytes, o0 = l0 + arrBytes;
      new Float32Array(w.memory.buffer, p0, n).set(px.subarray(0, n));
      new Float32Array(w.memory.buffer, p1, n).set(py.subarray(0, n));
      new Float32Array(w.memory.buffer, p2, n).set(pz.subarray(0, n));
      new Float32Array(w.memory.buffer, v0, n).set(vx.subarray(0, n));
      new Float32Array(w.memory.buffer, v1, n).set(vy.subarray(0, n));
      new Float32Array(w.memory.buffer, v2, n).set(vz.subarray(0, n));
      new Float32Array(w.memory.buffer, a0, n).set(age.subarray(0, n));
      new Float32Array(w.memory.buffer, l0, n).set(life.subarray(0, n));
      const rc = w.blood_particle_step_soa(
        p0, n, p1, n, p2, n, v0, n, v1, n, v2, n, a0, n, l0, n,
        n >>> 0, dt, dragMul, gx, gy, gz, o0, n,
      );
      if (rc < 0) return -1;
      px.set(new Float32Array(w.memory.buffer, p0, n), 0);
      py.set(new Float32Array(w.memory.buffer, p1, n), 0);
      pz.set(new Float32Array(w.memory.buffer, p2, n), 0);
      vx.set(new Float32Array(w.memory.buffer, v0, n), 0);
      vy.set(new Float32Array(w.memory.buffer, v1, n), 0);
      vz.set(new Float32Array(w.memory.buffer, v2, n), 0);
      age.set(new Float32Array(w.memory.buffer, a0, n), 0);
      aliveOut.set(new Uint32Array(w.memory.buffer, o0, rc), 0);
      return rc;
    });
    if (aliveCount >= 0) return { aliveCount, aliveIndices: aliveOut };
  }
  const gxd = gx * dt, gyd = gy * dt, gzd = gz * dt;
  let aliveCount = 0;
  for (let i = 0; i < n; i++) {
    const nvx = (vx[i] + gxd) * dragMul;
    const nvy = (vy[i] + gyd) * dragMul;
    const nvz = (vz[i] + gzd) * dragMul;
    vx[i] = nvx; vy[i] = nvy; vz[i] = nvz;
    px[i] += nvx * dt; py[i] += nvy * dt; pz[i] += nvz * dt;
    const na = age[i] + dt;
    age[i] = na;
    if (na < life[i]) aliveOut[aliveCount++] = i;
  }
  return { aliveCount, aliveIndices: aliveOut };
}
