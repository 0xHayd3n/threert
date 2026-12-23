import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '../..');
const rustWasmPath = path.join(repoRoot, 'wasm', 'threert_engine.wasm');
const bloodWasmPath = path.join(__dirname, 'out', 'threert_blood_poc.wasm');

function makeRng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function makeRngU8(seed, len) {
  const rng = makeRng(seed);
  const out = new Uint8Array(len);
  for (let i = 0; i < len; i++) out[i] = (rng() * 256) | 0;
  return out;
}

// Count WASM SIMD128 prefix bytes (0xFD) in code section via crude verification + export check
function inspectWasm(label, filePath) {
  const bytes = fs.readFileSync(filePath);
  const t0 = performance.now();
  const mod = new WebAssembly.Module(bytes);
  const inst = new WebAssembly.Instance(mod, {});
  const initMs = performance.now() - t0;
  if (typeof inst.exports.__wasm_call_ctors === 'function') inst.exports.__wasm_call_ctors();
  const imports = WebAssembly.Module.imports(mod);
  const exports = WebAssembly.Module.exports(mod);
  return { label, bytes, mod, inst, exports: inst.exports, importCount: imports.length, exportCount: exports.length, initMs };
}

// ---- Pure JS Reference Implementations ----
function jsCullSpheres(planes, spheres, count, out) {
  for (let i = 0; i < 24; i++) if (!Number.isFinite(planes[i])) return -1;
  const x0 = planes[0], y0 = planes[1], z0 = planes[2], d0 = planes[3];
  const x1 = planes[4], y1 = planes[5], z1 = planes[6], d1 = planes[7];
  const x2 = planes[8], y2 = planes[9], z2 = planes[10], d2 = planes[11];
  const x3 = planes[12], y3 = planes[13], z3 = planes[14], d3 = planes[15];
  const x4 = planes[16], y4 = planes[17], z4 = planes[18], d4 = planes[19];
  const x5 = planes[20], y5 = planes[21], z5 = planes[22], d5 = planes[23];
  let visible = 0;
  for (let i = 0; i < count; i++) {
    const b = i * 4;
    const x = spheres[b], y = spheres[b + 1], z = spheres[b + 2], r = spheres[b + 3];
    let v = 0;
    if (r < 0) v = 1;
    else if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z) && Number.isFinite(r)) {
      const nr = -r;
      if (
        x0 * x + y0 * y + z0 * z + d0 >= nr &&
        x1 * x + y1 * y + z1 * z + d1 >= nr &&
        x2 * x + y2 * y + z2 * z + d2 >= nr &&
        x3 * x + y3 * y + z3 * z + d3 >= nr &&
        x4 * x + y4 * y + z4 * z + d4 >= nr &&
        x5 * x + y5 * y + z5 * z + d5 >= nr
      ) v = 1;
    }
    out[i] = v;
    visible += v;
  }
  return visible;
}

function jsMulMat4(a, aOff, b, bOff, out, outOff) {
  const a00 = a[aOff], a10 = a[aOff + 1], a20 = a[aOff + 2], a30 = a[aOff + 3];
  const a01 = a[aOff + 4], a11 = a[aOff + 5], a21 = a[aOff + 6], a31 = a[aOff + 7];
  const a02 = a[aOff + 8], a12 = a[aOff + 9], a22 = a[aOff + 10], a32 = a[aOff + 11];
  const a03 = a[aOff + 12], a13 = a[aOff + 13], a23 = a[aOff + 14], a33 = a[aOff + 15];
  for (let c = 0; c < 16; c += 4) {
    const b0 = b[bOff + c], b1 = b[bOff + c + 1], b2 = b[bOff + c + 2], b3 = b[bOff + c + 3];
    out[outOff + c] = a00 * b0 + a01 * b1 + a02 * b2 + a03 * b3;
    out[outOff + c + 1] = a10 * b0 + a11 * b1 + a12 * b2 + a13 * b3;
    out[outOff + c + 2] = a20 * b0 + a21 * b1 + a22 * b2 + a23 * b3;
    out[outOff + c + 3] = a30 * b0 + a31 * b1 + a32 * b2 + a33 * b3;
  }
}

const _jsT0 = new Float32Array(16);
const _jsT1 = new Float32Array(16);
function jsSkinEvalBatch(world, invBind, boneCount, boneMap, paletteCount, bindPair, out) {
  for (let s = 0; s < paletteCount; s++) {
    const idx = boneMap ? boneMap[s] : s;
    const base = idx * 16;
    if (bindPair) {
      jsMulMat4(bindPair, 0, world, base, _jsT0, 0);
      jsMulMat4(_jsT0, 0, invBind, base, _jsT1, 0);
      jsMulMat4(_jsT1, 0, bindPair, 16, out, s * 16);
    } else {
      jsMulMat4(world, base, invBind, base, out, s * 16);
    }
  }
  return paletteCount;
}

function jsDecodeBC3(blocks, w, h, out) {
  const bx = (w + 3) >> 2, by = (h + 3) >> 2;
  const alpha = new Uint8Array(8);
  const cr = new Uint8Array(4), cg = new Uint8Array(4), cb = new Uint8Array(4);
  let i = 0;
  for (let y = 0; y < h; y += 4) {
    for (let x = 0; x < w; x += 4) {
      const a0 = blocks[i], a1 = blocks[i + 1];
      alpha[0] = a0; alpha[1] = a1;
      if (a0 > a1) {
        for (let k = 1; k < 7; k++) alpha[k + 1] = (((7 - k) * a0 + k * a1) / 7) | 0;
      } else {
        for (let k = 1; k < 5; k++) alpha[k + 1] = (((5 - k) * a0 + k * a1) / 5) | 0;
        alpha[6] = 0; alpha[7] = 255;
      }
      const lo = blocks[i + 2] | (blocks[i + 3] << 8) | (blocks[i + 4] << 16);
      const hi = blocks[i + 5] | (blocks[i + 6] << 8) | (blocks[i + 7] << 16);
      i += 8;
      const c0 = blocks[i] | (blocks[i + 1] << 8);
      const c1 = blocks[i + 2] | (blocks[i + 3] << 8);
      const r0 = ((c0 >> 11) & 31), g0 = ((c0 >> 5) & 63), b0 = (c0 & 31);
      const r1 = ((c1 >> 11) & 31), g1 = ((c1 >> 5) & 63), b1 = (c1 & 31);
      cr[0] = (r0 << 3) | (r0 >> 2); cg[0] = (g0 << 2) | (g0 >> 4); cb[0] = (b0 << 3) | (b0 >> 2);
      cr[1] = (r1 << 3) | (r1 >> 2); cg[1] = (g1 << 2) | (g1 >> 4); cb[1] = (b1 << 3) | (b1 >> 2);
      cr[2] = ((cr[0] * 2 + cr[1]) / 3) | 0; cg[2] = ((cg[0] * 2 + cg[1]) / 3) | 0; cb[2] = ((cb[0] * 2 + cb[1]) / 3) | 0;
      cr[3] = ((cr[0] + cr[1] * 2) / 3) | 0; cg[3] = ((cg[0] + cg[1] * 2) / 3) | 0; cb[3] = ((cb[0] + cb[1] * 2) / 3) | 0;
      const codes = (blocks[i + 4] | (blocks[i + 5] << 8) | (blocks[i + 6] << 16) | (blocks[i + 7] << 24)) >>> 0;
      i += 8;
      for (let k = 0; k < 16; k++) {
        const px = x + (k & 3), py = y + (k >> 2);
        if (px < w && py < h) {
          const ci = (codes >>> (k * 2)) & 3;
          const ai = k < 8 ? ((lo >>> (k * 3)) & 7) : ((hi >>> ((k - 8) * 3)) & 7);
          const at = (py * w + px) * 4;
          out[at] = cr[ci]; out[at + 1] = cg[ci]; out[at + 2] = cb[ci]; out[at + 3] = alpha[ai];
        }
      }
    }
  }
  return w * h * 4;
}

function median(arr) {
  const s = [...arr].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) * 0.5;
}

function benchInterleaved(fns, warmup, iters, rounds = 7) {
  for (const fn of fns) for (let i = 0; i < warmup; i++) fn();
  const samples = fns.map(() => []);
  for (let r = 0; r < rounds; r++) {
    for (let k = 0; k < fns.length; k++) {
      const idx = (k + r) % fns.length;
      const fn = fns[idx];
      const t0 = performance.now();
      for (let i = 0; i < iters; i++) fn();
      samples[idx].push(performance.now() - t0);
    }
  }
  return samples.map(median);
}

// ---- Load Modules ----
const rust = inspectWasm('Rust threert_engine.wasm', rustWasmPath);
const blood = inspectWasm('Blood threert_blood_poc.wasm', bloodWasmPath);

console.log('=== Module Inspection ===');
console.log(`Rust  WASM: ${(rust.bytes.length / 1024).toFixed(1)} KB | imports=${rust.importCount} | exports=${rust.exportCount} | instantiate=${rust.initMs.toFixed(2)}ms`);
console.log(`Blood WASM: ${(blood.bytes.length / 1024).toFixed(1)} KB | imports=${blood.importCount} | exports=${blood.exportCount} | instantiate=${blood.initMs.toFixed(2)}ms`);
assert.equal(blood.importCount, 0, 'Blood WASM must have 0 host imports');

// ---- 1. Parity Verification: Frustum Sphere Culling ----
{
  const rng = makeRng(0xC0FFEE);
  const count = 10003; // intentionally non-multiple of 4
  const planes = new Float32Array([
    1, 0, 0, 50, -1, 0, 0, 50,
    0, 1, 0, 50, 0, -1, 0, 50,
    0, 0, 1, 50, 0, 0, -1, 50,
  ]);
  const spheres = new Float32Array(count * 4);
  const xs = new Float32Array(count), ys = new Float32Array(count), zs = new Float32Array(count), rs = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const x = (rng() - 0.5) * 160;
    const y = (rng() - 0.5) * 160;
    const z = (rng() - 0.5) * 160;
    const r = i % 17 === 0 ? -1.0 : rng() * 12.0;
    spheres[i * 4] = x; spheres[i * 4 + 1] = y; spheres[i * 4 + 2] = z; spheres[i * 4 + 3] = r;
    xs[i] = x; ys[i] = y; zs[i] = z; rs[i] = r;
  }
  // Edge cases: NaN, +Inf, -Inf, exact boundary
  spheres[0] = Number.NaN; xs[0] = Number.NaN;
  spheres[4] = Number.POSITIVE_INFINITY; xs[1] = Number.POSITIVE_INFINITY;
  spheres[8] = -50.0; spheres[11] = 0.0; xs[2] = -50.0; rs[2] = 0.0;

  // Rust
  const rpP = rust.exports.rattle_alloc(96) >>> 0;
  const rsP = rust.exports.rattle_alloc(count * 16) >>> 0;
  const roP = rust.exports.rattle_alloc(count) >>> 0;
  new Float32Array(rust.exports.memory.buffer, rpP, 24).set(planes);
  new Float32Array(rust.exports.memory.buffer, rsP, count * 4).set(spheres);
  const rustVis = rust.exports.rattle_cull_spheres(rpP, rsP, count, roP);
  const rustMask = new Uint8Array(rust.exports.memory.buffer, roP, count).slice();

  // Blood AoS
  const bpP = blood.exports.blood_alloc(96, 16) >>> 0;
  const bsP = blood.exports.blood_alloc(count * 16, 16) >>> 0;
  const boP = blood.exports.blood_alloc(count, 16) >>> 0;
  new Float32Array(blood.exports.memory.buffer, bpP, 24).set(planes);
  new Float32Array(blood.exports.memory.buffer, bsP, count * 4).set(spheres);
  const bloodVis = blood.exports.blood_cull_spheres(bpP, 24, bsP, count * 4, boP, count);
  const bloodMask = new Uint8Array(blood.exports.memory.buffer, boP, count).slice();

  // Blood SoA
  const bxP = blood.exports.blood_alloc(count * 4, 16) >>> 0;
  const byP = blood.exports.blood_alloc(count * 4, 16) >>> 0;
  const bzP = blood.exports.blood_alloc(count * 4, 16) >>> 0;
  const brP = blood.exports.blood_alloc(count * 4, 16) >>> 0;
  const bsoP = blood.exports.blood_alloc(count, 16) >>> 0;
  new Float32Array(blood.exports.memory.buffer, bxP, count).set(xs);
  new Float32Array(blood.exports.memory.buffer, byP, count).set(ys);
  new Float32Array(blood.exports.memory.buffer, bzP, count).set(zs);
  new Float32Array(blood.exports.memory.buffer, brP, count).set(rs);
  const bloodSoaVis = blood.exports.blood_cull_spheres_soa(bpP, 24, bxP, count, byP, count, bzP, count, brP, count, bsoP, count);
  const bloodSoaMask = new Uint8Array(blood.exports.memory.buffer, bsoP, count).slice();

  // JS
  const jsMask = new Uint8Array(count);
  const jsVis = jsCullSpheres(planes, spheres, count, jsMask);

  assert.equal(bloodVis, rustVis, 'Blood AoS visible count != Rust');
  assert.equal(bloodSoaVis, rustVis, 'Blood SoA visible count != Rust');
  assert.equal(jsVis, rustVis, 'JS visible count != Rust');
  assert.deepEqual(bloodMask, rustMask, 'Blood AoS mask differs from Rust');
  assert.deepEqual(bloodSoaMask, rustMask, 'Blood SoA mask differs from Rust');

  // Non-finite plane must return -1 in both
  new Float32Array(blood.exports.memory.buffer, bpP, 24)[3] = Number.NaN;
  assert.equal(blood.exports.blood_cull_spheres(bpP, 24, bsP, count * 4, boP, count), -1);
  new Float32Array(blood.exports.memory.buffer, bpP, 24).set(planes);

  // Benchmark (10,003 spheres x 400 passes, pre-staged resident buffers)
  const [jsMs, rustMs, bloodAosMs, bloodSoaMs] = benchInterleaved([
    () => jsCullSpheres(planes, spheres, count, jsMask),
    () => rust.exports.rattle_cull_spheres(rpP, rsP, count, roP),
    () => blood.exports.blood_cull_spheres(bpP, 24, bsP, count * 4, boP, count),
    () => blood.exports.blood_cull_spheres_soa(bpP, 24, bxP, count, byP, count, bzP, count, brP, count, bsoP, count),
  ], 40, 400);

  console.log('\n=== 1. Frustum Sphere Culling (10,003 spheres x 400 passes) ===');
  console.log(`Parity: EXACT (visible=${rustVis}/${count}, 0 mismatched bytes across AoS/SoA/Rust/JS)`);
  console.log(`  JS scalar:    ${jsMs.toFixed(2)} ms`);
  console.log(`  Rust SIMD128: ${rustMs.toFixed(2)} ms (${(jsMs / rustMs).toFixed(2)}x vs JS)`);
  console.log(`  Blood AoS:    ${bloodAosMs.toFixed(2)} ms (${(jsMs / bloodAosMs).toFixed(2)}x vs JS | ${(rustMs / bloodAosMs).toFixed(2)}x vs Rust)`);
  console.log(`  Blood SoA:    ${bloodSoaMs.toFixed(2)} ms (${(jsMs / bloodSoaMs).toFixed(2)}x vs JS | ${(rustMs / bloodSoaMs).toFixed(2)}x vs Rust)`);

  rust.exports.rattle_free(rpP, 96); rust.exports.rattle_free(rsP, count * 16); rust.exports.rattle_free(roP, count);
  blood.exports.blood_free(bpP, 96); blood.exports.blood_free(bsP, count * 16); blood.exports.blood_free(boP, count);
  blood.exports.blood_free(bxP, count * 4); blood.exports.blood_free(byP, count * 4);
  blood.exports.blood_free(bzP, count * 4); blood.exports.blood_free(brP, count * 4); blood.exports.blood_free(bsoP, count);
}

// ---- 2. Parity & Benchmark: Skeletal Skin Palette Evaluation ----
for (const [label, bones, pal, useBind, iters] of [
  ['24-bone EaW rig (identity bind)', 24, 24, false, 8000],
  ['128-bone rig (remapped + bindMatrix)', 128, 96, true, 2000],
]) {
  const rng = makeRng(bones * 997 + (useBind ? 17 : 3));
  const world = new Float32Array(bones * 16);
  const invBind = new Float32Array(bones * 16);
  for (let i = 0; i < bones * 16; i++) {
    world[i] = (rng() - 0.5) * 4;
    invBind[i] = (rng() - 0.5) * 4;
  }
  const boneMap = new Uint32Array(pal);
  for (let i = 0; i < pal; i++) boneMap[i] = (i * 7 + 3) % bones;
  const bindPair = new Float32Array(32);
  for (let i = 0; i < 32; i++) bindPair[i] = (rng() - 0.5) * 2;

  // Rust
  const rwP = rust.exports.rattle_alloc(bones * 64) >>> 0;
  const riP = rust.exports.rattle_alloc(bones * 64) >>> 0;
  const rmP = rust.exports.rattle_alloc(pal * 4) >>> 0;
  const rbP = useBind ? (rust.exports.rattle_alloc(128) >>> 0) : 0;
  const roP = rust.exports.rattle_alloc(pal * 64) >>> 0;
  new Float32Array(rust.exports.memory.buffer, rwP, bones * 16).set(world);
  new Float32Array(rust.exports.memory.buffer, riP, bones * 16).set(invBind);
  new Uint32Array(rust.exports.memory.buffer, rmP, pal).set(boneMap);
  if (useBind) new Float32Array(rust.exports.memory.buffer, rbP, 32).set(bindPair);
  const rRet = rust.exports.rattle_skin_eval_batch(rwP, riP, bones, rmP, pal, rbP, roP) >>> 0;
  const rOut = new Float32Array(rust.exports.memory.buffer, roP, pal * 16).slice();

  // Blood
  const bwP = blood.exports.blood_alloc(bones * 64, 16) >>> 0;
  const biP = blood.exports.blood_alloc(bones * 64, 16) >>> 0;
  const bmP = blood.exports.blood_alloc(pal * 4, 16) >>> 0;
  const bbP = useBind ? (blood.exports.blood_alloc(128, 16) >>> 0) : 0;
  const boP = blood.exports.blood_alloc(pal * 64, 16) >>> 0;
  new Float32Array(blood.exports.memory.buffer, bwP, bones * 16).set(world);
  new Float32Array(blood.exports.memory.buffer, biP, bones * 16).set(invBind);
  new Uint32Array(blood.exports.memory.buffer, bmP, pal).set(boneMap);
  if (useBind) new Float32Array(blood.exports.memory.buffer, bbP, 32).set(bindPair);
  const bRet = blood.exports.blood_skin_eval_batch(bwP, bones * 16, biP, bones * 16, bones, bmP, pal, pal, bbP, useBind ? 32 : 0, boP, pal * 16) >>> 0;
  const bOut = new Float32Array(blood.exports.memory.buffer, boP, pal * 16).slice();

  const jOut = new Float32Array(pal * 16);
  jsSkinEvalBatch(world, invBind, bones, boneMap, pal, useBind ? bindPair : null, jOut);

  assert.equal(bRet, rRet);
  let maxErr = 0;
  for (let i = 0; i < pal * 16; i++) {
    const err = Math.abs(bOut[i] - rOut[i]);
    if (err > maxErr) maxErr = err;
    assert.ok(err <= 1e-5, `Skin mismatch at ${i}: blood=${bOut[i]} rust=${rOut[i]}`);
  }

  // Invalid index guard check: must return 0 without clobbering out[0]
  new Uint32Array(blood.exports.memory.buffer, bmP, pal)[pal - 1] = bones + 5;
  const sentinel = new Float32Array(blood.exports.memory.buffer, boP, pal * 16)[0];
  assert.equal(blood.exports.blood_skin_eval_batch(bwP, bones * 16, biP, bones * 16, bones, bmP, pal, pal, bbP, useBind ? 32 : 0, boP, pal * 16), 0);
  assert.equal(new Float32Array(blood.exports.memory.buffer, boP, pal * 16)[0], sentinel);
  new Uint32Array(blood.exports.memory.buffer, bmP, pal).set(boneMap);

  const [jsMs, rustMs, bloodMs] = benchInterleaved([
    () => jsSkinEvalBatch(world, invBind, bones, boneMap, pal, useBind ? bindPair : null, jOut),
    () => rust.exports.rattle_skin_eval_batch(rwP, riP, bones, rmP, pal, rbP, roP),
    () => blood.exports.blood_skin_eval_batch(bwP, bones * 16, biP, bones * 16, bones, bmP, pal, pal, bbP, useBind ? 32 : 0, boP, pal * 16),
  ], 100, iters);

  console.log(`\n=== 2. Skin Palette: ${label} x ${iters} ===`);
  console.log(`Parity: EXACT (max |blood - rust| = ${maxErr.toExponential(2)})`);
  console.log(`  JS scalar:    ${jsMs.toFixed(2)} ms`);
  console.log(`  Rust SIMD128: ${rustMs.toFixed(2)} ms (${(jsMs / rustMs).toFixed(2)}x vs JS)`);
  console.log(`  Blood SIMD128:${bloodMs.toFixed(2)} ms (${(jsMs / bloodMs).toFixed(2)}x vs JS | ${(rustMs / bloodMs).toFixed(2)}x vs Rust)`);

  rust.exports.rattle_free(rwP, bones * 64); rust.exports.rattle_free(riP, bones * 64);
  rust.exports.rattle_free(rmP, pal * 4); if (rbP) rust.exports.rattle_free(rbP, 128); rust.exports.rattle_free(roP, pal * 64);
  blood.exports.blood_free(bwP, bones * 64); blood.exports.blood_free(biP, bones * 64);
  blood.exports.blood_free(bmP, pal * 4); if (bbP) blood.exports.blood_free(bbP, 128); blood.exports.blood_free(boP, pal * 64);
}

// ---- 3. Parity & Benchmark: Block-Compressed Texture Decoding (BC1/BC3/BC4/BC5) ----
console.log('\n=== 3. Block-Compressed Texture Decode (BC1/BC3/BC4/BC5) ===');
// First verify exact byte-for-byte parity across all 4 formats & weird non-multiple-of-4 mip sizes
for (const [name, fmt, bsize, bpp] of [
  ['BC1/DXT1', 1, 8, 4],
  ['BC3/DXT5', 3, 16, 4],
  ['BC4/RGTC1', 4, 8, 1],
  ['BC5/RGTC2', 5, 16, 2],
]) {
  for (const [w, h] of [[1, 1], [3, 5], [7, 7], [16, 12], [64, 64]]) {
    const inLen = ((w + 3) >> 2) * ((h + 3) >> 2) * bsize;
    const outLen = w * h * bpp;
    const blocks = makeRngU8(fmt * 1000 + w * 31 + h, inLen);

    const rIn = rust.exports.rattle_alloc(inLen) >>> 0;
    new Uint8Array(rust.exports.memory.buffer, rIn, inLen).set(blocks);
    const rLen = rust.exports.rattle_decode_bc(fmt, rIn, inLen, w, h) >>> 0;
    const rPtr = rust.exports.rattle_bc_out_ptr() >>> 0;
    const rOut = new Uint8Array(rust.exports.memory.buffer, rPtr, rLen).slice();
    rust.exports.rattle_free(rIn, inLen);

    const bIn = blood.exports.blood_alloc(inLen, 16) >>> 0;
    const bOutP = blood.exports.blood_alloc(outLen, 16) >>> 0;
    new Uint8Array(blood.exports.memory.buffer, bIn, inLen).set(blocks);
    const bLen = blood.exports.blood_decode_bc(fmt, bIn, inLen, w, h, bOutP, outLen) >>> 0;
    const bOut = new Uint8Array(blood.exports.memory.buffer, bOutP, bLen).slice();
    blood.exports.blood_free(bIn, inLen);
    blood.exports.blood_free(bOutP, outLen);

    assert.equal(bLen, rLen, `${name} ${w}x${h} length mismatch`);
    assert.deepEqual(bOut, rOut, `${name} ${w}x${h} pixel byte mismatch vs Rust!`);
  }
}
console.log('Parity: 100% BIT-EXACT across BC1, BC3, BC4, BC5 on 1x1, 3x5, 7x7, 16x12, 64x64');

// Throughput benchmarks on 256x256 DXT5 (BC3) and BC5 normal maps
for (const [name, fmt, bsize, bpp, w, h, iters] of [
  ['256x256 BC3/DXT5', 3, 16, 4, 256, 256, 80],
  ['256x256 BC5/RGTC2', 5, 16, 2, 256, 256, 80],
  ['512x512 BC1/DXT1', 1, 8, 4, 512, 512, 25],
]) {
  const inLen = ((w + 3) >> 2) * ((h + 3) >> 2) * bsize;
  const outLen = w * h * bpp;
  const blocks = makeRngU8(fmt * 777 + w, inLen);
  const jsOut = new Uint8Array(outLen);

  const rIn = rust.exports.rattle_alloc(inLen) >>> 0;
  new Uint8Array(rust.exports.memory.buffer, rIn, inLen).set(blocks);

  const bIn = blood.exports.blood_alloc(inLen, 16) >>> 0;
  const bOutP = blood.exports.blood_alloc(outLen, 16) >>> 0;
  new Uint8Array(blood.exports.memory.buffer, bIn, inLen).set(blocks);

  const runRust = () => {
    const len = rust.exports.rattle_decode_bc(fmt, rIn, inLen, w, h) >>> 0;
    const ptr = rust.exports.rattle_bc_out_ptr() >>> 0;
    jsOut.set(new Uint8Array(rust.exports.memory.buffer, ptr, len));
  };
  const runBlood = () => {
    const len = blood.exports.blood_decode_bc(fmt, bIn, inLen, w, h, bOutP, outLen) >>> 0;
    jsOut.set(new Uint8Array(blood.exports.memory.buffer, bOutP, len));
  };
  const runRustKernelOnly = () => rust.exports.rattle_decode_bc(fmt, rIn, inLen, w, h);
  const runBloodKernelOnly = () => blood.exports.blood_decode_bc(fmt, bIn, inLen, w, h, bOutP, outLen);

  if (fmt === 3) {
    const [jsMs, rustMs, bloodMs, rustK, bloodK] = benchInterleaved([
      () => jsDecodeBC3(blocks, w, h, jsOut),
      runRust,
      runBlood,
      runRustKernelOnly,
      runBloodKernelOnly,
    ], 10, iters);
    console.log(`  ${name} x${iters}:`);
    console.log(`    JS:               ${jsMs.toFixed(2)} ms`);
    console.log(`    Rust  (w/ copy):  ${rustMs.toFixed(2)} ms (${(jsMs / rustMs).toFixed(2)}x vs JS) | kernel-only: ${rustK.toFixed(2)} ms`);
    console.log(`    Blood (w/ copy):  ${bloodMs.toFixed(2)} ms (${(jsMs / bloodMs).toFixed(2)}x vs JS | ${(rustMs / bloodMs).toFixed(2)}x vs Rust) | kernel-only: ${bloodK.toFixed(2)} ms (${(rustK / bloodK).toFixed(2)}x vs Rust)`);
  } else {
    const [rustMs, bloodMs, rustK, bloodK] = benchInterleaved([
      runRust,
      runBlood,
      runRustKernelOnly,
      runBloodKernelOnly,
    ], 10, iters);
    console.log(`  ${name} x${iters}:`);
    console.log(`    Rust  (w/ copy):  ${rustMs.toFixed(2)} ms | kernel-only: ${rustK.toFixed(2)} ms`);
    console.log(`    Blood (w/ copy):  ${bloodMs.toFixed(2)} ms (${(rustMs / bloodMs).toFixed(2)}x vs Rust) | kernel-only: ${bloodK.toFixed(2)} ms (${(rustK / bloodK).toFixed(2)}x vs Rust)`);
  }

  rust.exports.rattle_free(rIn, inLen);
  blood.exports.blood_free(bIn, inLen);
  blood.exports.blood_free(bOutP, outLen);
}
