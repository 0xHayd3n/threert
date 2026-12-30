import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { GridNavMap, computeDistanceField2D } from '../src/addon_grid_nav.mjs';
import { Crowd2D } from '../src/addon_crowd2d.mjs';
import { initBloodEngine } from '../src/engine_abi.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..');
const scratchDir = process.env.THREERT_BENCH_OUT || fs.mkdtempSync(path.join(os.tmpdir(), 'threert-bench-'));
fs.mkdirSync(scratchDir, { recursive: true });

function makeRng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}
function makeRngU32(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s;
  };
}

function median(arr) {
  const s = [...arr].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) * 0.5;
}

function benchInterleaved(fns, warmup, iters, rounds = 9) {
  for (const fn of fns) {
    if (!fn) continue;
    for (let i = 0; i < warmup; i++) fn();
  }
  const samples = fns.map(() => []);
  for (let r = 0; r < rounds; r++) {
    for (let k = 0; k < fns.length; k++) {
      const idx = (k + r) % fns.length;
      const fn = fns[idx];
      if (!fn) continue;
      const t0 = performance.now();
      for (let i = 0; i < iters; i++) fn();
      samples[idx].push(performance.now() - t0);
    }
  }
  return samples.map(s => (s.length ? +median(s).toFixed(3) : null));
}

function inspectWasm(label, filePath) {
  const bytes = fs.readFileSync(filePath);
  // Repeated compile + instantiate in one process; V8 may reuse compiled code.
  const coldSamples = [];
  let mod, inst;
  for (let i = 0; i < 5; i++) {
    const t0 = performance.now();
    mod = new WebAssembly.Module(bytes);
    const imp = WebAssembly.Module.imports(mod).length ? { env: { abort() {} } } : {};
    inst = new WebAssembly.Instance(mod, imp);
    coldSamples.push(performance.now() - t0);
  }
  if (typeof inst.exports.__wasm_call_ctors === 'function') inst.exports.__wasm_call_ctors();
  return {
    label,
    bytes: bytes.length,
    kb: +(bytes.length / 1024).toFixed(1),
    imports: WebAssembly.Module.imports(mod).length,
    exports: WebAssembly.Module.exports(mod).length,
    coldInitMs: +median(coldSamples).toFixed(2),
    mod,
    inst,
    w: inst.exports,
  };
}

// ---- Optional Competitors Compilation / Loading ----
let rustWasm = null;
let rustNative = null;
let asWasm = null;
let THREE = null;
let threeVersion = null;
let rustVersion = null;
let asVersion = null;

try {
  rustVersion = execFileSync('rustc', ['--version'], { encoding: 'utf8' }).trim();
  const rsWasmOut = path.join(scratchDir, 'rust_kernels.wasm');
  execFileSync('rustc', [
    '--crate-type', 'cdylib',
    '--target', 'wasm32-unknown-unknown',
    '-C', 'opt-level=3',
    '-C', 'lto=fat',
    '-C', 'panic=abort',
    '-C', 'target-feature=+simd128',
    path.join(__dirname, 'competitors', 'rust_kernels.rs'),
    '-o', rsWasmOut,
  ], { stdio: 'pipe' });
  rustWasm = inspectWasm('Rust WASM SIMD128', rsWasmOut);

  const rsBinOut = path.join(scratchDir, process.platform === 'win32' ? 'rust_native.exe' : 'rust_native');
  execFileSync('rustc', [
    '-C', 'opt-level=3',
    '-C', 'target-cpu=native',
    '-F', 'unsafe_code',
    path.join(__dirname, 'competitors', 'rust_native.rs'),
    '-o', rsBinOut,
  ], { stdio: 'pipe' });
  rustNative = JSON.parse(execFileSync(rsBinOut, [scratchDir], { encoding: 'utf8' }).trim());
} catch (err) {
  console.warn('[bench] Rust competitor skipped:', err.message);
}

try {
  const ascPath = process.env.THREERT_BENCH_ASC;
  const asOut = path.join(scratchDir, 'as_kernels.wasm');
  if (ascPath && fs.existsSync(ascPath)) {
    const ascBin = path.join(ascPath, 'bin', 'asc.js');
    const ascPkg = JSON.parse(fs.readFileSync(path.join(ascPath, 'package.json'), 'utf8'));
    asVersion = ascPkg.version;
    execFileSync(process.execPath, [
      ascBin,
      path.join(__dirname, 'competitors', 'as_kernels.ts'),
      '--outFile', asOut,
      '--optimizeLevel', '3',
      '--shrinkLevel', '0',
      '--converge',
      '--noAssert',
      '--enable', 'simd',
      '--runtime', 'stub',
      '--initialMemory', '512',
    ], { stdio: 'pipe' });
    asWasm = inspectWasm('AssemblyScript WASM SIMD128', asOut);
  }
} catch (err) {
  console.warn('[bench] AssemblyScript competitor skipped:', err.message);
}

try {
  const threeSpec = process.env.THREERT_BENCH_THREE
    ? pathToFileURL(path.join(process.env.THREERT_BENCH_THREE, 'build', 'three.module.js')).href
    : 'three';
  THREE = await import(threeSpec);
  threeVersion = `r${THREE.REVISION}`;
} catch (err) {
  console.warn('[bench] Three.js competitor skipped:', err.message);
}

const blood = inspectWasm('three.rt Blood WASM', path.join(repoRoot, 'wasm', 'threert_blood.wasm'));
const rattle = inspectWasm('three.rt Rattle WASM', path.join(repoRoot, 'wasm', 'threert_engine.wasm'));

function nativeOutput(name, Type) {
  const bytes = fs.readFileSync(path.join(scratchDir, name));
  return new Type(bytes.buffer, bytes.byteOffset, bytes.byteLength / Type.BYTES_PER_ELEMENT);
}

function verifyFloats(label, actual, reference) {
  assert.equal(actual.length, reference.length, `${label} length`);
  for (let i = 0; i < reference.length; i++) {
    if (!(Math.abs(actual[i] - reference[i]) < 1e-4)) {
      assert.fail(`${label}[${i}]: ${actual[i]} vs ${reference[i]}`);
    }
  }
}

// ---- Pure JS Reference Implementations (zero-alloc hot loops) ----
function jsCullSpheresSoA(planes, xs, ys, zs, rs, count, out) {
  const x0 = planes[0], y0 = planes[1], z0 = planes[2], d0 = planes[3];
  const x1 = planes[4], y1 = planes[5], z1 = planes[6], d1 = planes[7];
  const x2 = planes[8], y2 = planes[9], z2 = planes[10], d2 = planes[11];
  const x3 = planes[12], y3 = planes[13], z3 = planes[14], d3 = planes[15];
  const x4 = planes[16], y4 = planes[17], z4 = planes[18], d4 = planes[19];
  const x5 = planes[20], y5 = planes[21], z5 = planes[22], d5 = planes[23];
  let vis = 0;
  for (let i = 0; i < count; i++) {
    const x = xs[i], y = ys[i], z = zs[i], r = rs[i];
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
    vis += v;
  }
  return vis;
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

function jsDecodeBC3(blocks, w, h, out) {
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
        const ci = (codes >>> (k * 2)) & 3;
        const ai = k < 8 ? ((lo >>> (k * 3)) & 7) : ((hi >>> ((k - 8) * 3)) & 7);
        const at = (py * w + px) * 4;
        out[at] = cr[ci]; out[at + 1] = cg[ci]; out[at + 2] = cb[ci]; out[at + 3] = alpha[ai];
      }
    }
  }
  return w * h * 4;
}

const _f32View = new Float32Array(1);
const _u32View = new Uint32Array(_f32View.buffer);
function jsF32ToF16(src, dst, n) {
  for (let i = 0; i < n; i++) {
    _f32View[0] = src[i];
    const bits = _u32View[0];
    const sign = (bits >>> 16) & 0x8000;
    const exp = (bits >>> 23) & 0xff;
    const mant = bits & 0x007fffff;
    const e = exp - 127;
    let base = 0, shift = 13;
    if (e < -24) { base = 0; shift = 24; }
    else if (e < -14) { base = 0x0400 >>> (-e - 14); shift = -e - 1; }
    else if (e <= 15) { base = (e + 15) << 10; shift = 13; }
    else if (e < 128) { base = 0x7bff; shift = 24; }
    else { base = 0x7c00; shift = 13; }
    const shifted = shift >= 24 ? 0 : mant >>> shift;
    dst[i] = (sign | base) + shifted;
  }
}

const results = {
  environment: {
    node: process.version,
    platform: `${process.platform}/${process.arch}`,
    cpu: os.cpus()[0]?.model?.trim() || 'unknown',
    logicalCores: os.cpus().length,
    rustc: rustVersion,
    assemblyscript: asVersion,
    three: threeVersion,
  },
  binaries: {
    bloodWasm: { kb: blood.kb, imports: blood.imports, exports: blood.exports, coldInitMs: blood.coldInitMs },
    rattleWasm: { kb: rattle.kb, imports: rattle.imports, exports: rattle.exports, coldInitMs: rattle.coldInitMs },
    rustWasm: rustWasm ? { kb: rustWasm.kb, imports: rustWasm.imports, exports: rustWasm.exports, coldInitMs: rustWasm.coldInitMs } : null,
    asWasm: asWasm ? { kb: asWasm.kb, imports: asWasm.imports, exports: asWasm.exports, coldInitMs: asWasm.coldInitMs } : null,
  },
  workloads: [],
  diagnostics: {},
};

// ============================================================================
// 1. Frustum Sphere Culling (10,000 spheres x 400 passes = 4.0M tests)
// ============================================================================
{
  const count = 10_000, iters = 400;
  const rng = makeRng(0xC0FFEE);
  const planes = new Float32Array([
    1, 0, 0, 50, -1, 0, 0, 50,
    0, 1, 0, 50, 0, -1, 0, 50,
    0, 0, 1, 50, 0, 0, -1, 50,
  ]);
  const spheres = new Float32Array(count * 4);
  const xs = new Float32Array(count), ys = new Float32Array(count), zs = new Float32Array(count), rs = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const x = (rng() - 0.5) * 160, y = (rng() - 0.5) * 160, z = (rng() - 0.5) * 160, r = rng() * 12;
    spheres[i * 4] = x; spheres[i * 4 + 1] = y; spheres[i * 4 + 2] = z; spheres[i * 4 + 3] = r;
    xs[i] = x; ys[i] = y; zs[i] = z; rs[i] = r;
  }

  // Blood SoA & AoS
  const bp = blood.w.blood_alloc(96, 16) >>> 0;
  const bs = blood.w.blood_alloc(count * 16, 16) >>> 0;
  const bx = blood.w.blood_alloc(count * 4, 16) >>> 0;
  const by = blood.w.blood_alloc(count * 4, 16) >>> 0;
  const bz = blood.w.blood_alloc(count * 4, 16) >>> 0;
  const br = blood.w.blood_alloc(count * 4, 16) >>> 0;
  const bo = blood.w.blood_alloc(count, 16) >>> 0;
  new Float32Array(blood.w.memory.buffer, bp, 24).set(planes);
  new Float32Array(blood.w.memory.buffer, bs, count * 4).set(spheres);
  new Float32Array(blood.w.memory.buffer, bx, count).set(xs);
  new Float32Array(blood.w.memory.buffer, by, count).set(ys);
  new Float32Array(blood.w.memory.buffer, bz, count).set(zs);
  new Float32Array(blood.w.memory.buffer, br, count).set(rs);

  // Rattle WASM
  const rp = rattle.w.rattle_alloc(96) >>> 0;
  const rsP = rattle.w.rattle_alloc(count * 16) >>> 0;
  const ro = rattle.w.rattle_alloc(count) >>> 0;
  new Float32Array(rattle.w.memory.buffer, rp, 24).set(planes);
  new Float32Array(rattle.w.memory.buffer, rsP, count * 4).set(spheres);

  // Hand-tuned Rust WASM
  let rwP, rwX, rwY, rwZ, rwR, rwO;
  if (rustWasm) {
    rustWasm.w.rs_reset();
    rwP = rustWasm.w.rs_alloc(96) >>> 0;
    rwX = rustWasm.w.rs_alloc(count * 4) >>> 0;
    rwY = rustWasm.w.rs_alloc(count * 4) >>> 0;
    rwZ = rustWasm.w.rs_alloc(count * 4) >>> 0;
    rwR = rustWasm.w.rs_alloc(count * 4) >>> 0;
    rwO = rustWasm.w.rs_alloc(count) >>> 0;
    new Float32Array(rustWasm.w.memory.buffer, rwP, 24).set(planes);
    new Float32Array(rustWasm.w.memory.buffer, rwX, count).set(xs);
    new Float32Array(rustWasm.w.memory.buffer, rwY, count).set(ys);
    new Float32Array(rustWasm.w.memory.buffer, rwZ, count).set(zs);
    new Float32Array(rustWasm.w.memory.buffer, rwR, count).set(rs);
  }

  // AssemblyScript WASM
  let asP, asX, asY, asZ, asR, asO;
  if (asWasm) {
    asWasm.w.as_reset();
    asP = asWasm.w.as_alloc(96) >>> 0;
    asX = asWasm.w.as_alloc(count * 4) >>> 0;
    asY = asWasm.w.as_alloc(count * 4) >>> 0;
    asZ = asWasm.w.as_alloc(count * 4) >>> 0;
    asR = asWasm.w.as_alloc(count * 4) >>> 0;
    asO = asWasm.w.as_alloc(count) >>> 0;
    new Float32Array(asWasm.w.memory.buffer, asP, 24).set(planes);
    new Float32Array(asWasm.w.memory.buffer, asX, count).set(xs);
    new Float32Array(asWasm.w.memory.buffer, asY, count).set(ys);
    new Float32Array(asWasm.w.memory.buffer, asZ, count).set(zs);
    new Float32Array(asWasm.w.memory.buffer, asR, count).set(rs);
  }

  // Three.js Frustum.intersectsSphere
  let threeFn = null;
  const jsOut = new Uint8Array(count);
  const visRef = jsCullSpheresSoA(planes, xs, ys, zs, rs, count, jsOut);
  function checkMask(target, ptr, run) {
    new Uint8Array(target.w.memory.buffer, ptr, count).fill(255);
    assert.equal(run(), visRef, target.label);
    assert.deepEqual(new Uint8Array(target.w.memory.buffer, ptr, count), jsOut, `${target.label} mask`);
  }
  checkMask(blood, bo, () => blood.w.blood_cull_spheres_soa(bp, 24, bx, count, by, count, bz, count, br, count, bo, count));
  checkMask(blood, bo, () => blood.w.blood_cull_spheres(bp, 24, bs, count * 4, bo, count));
  checkMask(rattle, ro, () => rattle.w.rattle_cull_spheres(rp, rsP, count, ro));
  if (rustWasm) checkMask(rustWasm, rwO, () => rustWasm.w.rs_cull_spheres_soa(rwP, rwX, rwY, rwZ, rwR, count, rwO));
  if (asWasm) checkMask(asWasm, asO, () => asWasm.w.as_cull_spheres_soa(asP, asX, asY, asZ, asR, count, asO));
  if (rustNative) assert.deepEqual(nativeOutput('cull.u8', Uint8Array), jsOut, 'Native Rust mask');

  if (THREE) {
    const frustum = new THREE.Frustum(
      new THREE.Plane(new THREE.Vector3(1, 0, 0), 50),
      new THREE.Plane(new THREE.Vector3(-1, 0, 0), 50),
      new THREE.Plane(new THREE.Vector3(0, 1, 0), 50),
      new THREE.Plane(new THREE.Vector3(0, -1, 0), 50),
      new THREE.Plane(new THREE.Vector3(0, 0, 1), 50),
      new THREE.Plane(new THREE.Vector3(0, 0, -1), 50),
    );
    const sphObjs = Array.from({ length: count }, (_, i) => new THREE.Sphere(new THREE.Vector3(xs[i], ys[i], zs[i]), rs[i]));
    const threeOut = new Uint8Array(count);
    threeFn = () => {
      let v = 0;
      for (let i = 0; i < count; i++) {
        const hit = frustum.intersectsSphere(sphObjs[i]) ? 1 : 0;
        threeOut[i] = hit;
        v += hit;
      }
      return v;
    };
    assert.equal(threeFn(), visRef);
    assert.deepEqual(threeOut, jsOut, 'Three.js mask');
  }

  const [bloodSoaMs, bloodAosMs, rustWasmMs, rattleMs, asMs, jsMs, threeMs] = benchInterleaved([
    () => blood.w.blood_cull_spheres_soa(bp, 24, bx, count, by, count, bz, count, br, count, bo, count),
    () => blood.w.blood_cull_spheres(bp, 24, bs, count * 4, bo, count),
    rustWasm ? () => rustWasm.w.rs_cull_spheres_soa(rwP, rwX, rwY, rwZ, rwR, count, rwO) : null,
    () => rattle.w.rattle_cull_spheres(rp, rsP, count, ro),
    asWasm ? () => asWasm.w.as_cull_spheres_soa(asP, asX, asY, asZ, asR, count, asO) : null,
    () => jsCullSpheresSoA(planes, xs, ys, zs, rs, count, jsOut),
    threeFn,
  ], 30, iters);

  results.workloads.push({
    id: 'frustum_cull',
    name: 'Frustum Sphere Culling (10k × 400)',
    unit: 'ms',
    ops: count * iters,
    parity: `EXACT masks (${visRef}/${count} visible)`,
    timings: {
      bloodWasm: bloodSoaMs,
      bloodAosWasm: bloodAosMs,
      rustWasm: rustWasmMs,
      rattleWasm: rattleMs,
      assemblyScript: asMs,
      pureJs: jsMs,
      threeJs: threeMs,
      rustNative: rustNative ? +rustNative.cull_ms.toFixed(3) : null,
    },
  });

  blood.w.blood_free(bp, 96); blood.w.blood_free(bs, count * 16);
  blood.w.blood_free(bx, count * 4); blood.w.blood_free(by, count * 4);
  blood.w.blood_free(bz, count * 4); blood.w.blood_free(br, count * 4); blood.w.blood_free(bo, count);
  rattle.w.rattle_free(rp, 96); rattle.w.rattle_free(rsP, count * 16); rattle.w.rattle_free(ro, count);
}

// ============================================================================
// 2. Batched 4x4 Matrix Multiply (8,192 x 100 = 819,200 mat4 muls)
// ============================================================================
{
  const count = 8192, iters = 100;
  const rng = makeRng(0x123456);
  const a = new Float32Array(count * 16), b = new Float32Array(count * 16), jsOut = new Float32Array(count * 16);
  for (let i = 0; i < count * 16; i++) { a[i] = (rng() - 0.5) * 4; b[i] = (rng() - 0.5) * 4; }
  const jobs = new Uint32Array(count * 3);
  for (let i = 0; i < count; i++) { jobs[i * 3] = i; jobs[i * 3 + 1] = i; jobs[i * 3 + 2] = i; }

  const ba = blood.w.blood_alloc(count * 64, 64) >>> 0;
  const bb = blood.w.blood_alloc(count * 64, 64) >>> 0;
  const bj = blood.w.blood_alloc(count * 12, 64) >>> 0;
  const bo = blood.w.blood_alloc(count * 64, 64) >>> 0;
  new Float32Array(blood.w.memory.buffer, ba, count * 16).set(a);
  new Float32Array(blood.w.memory.buffer, bb, count * 16).set(b);
  new Uint32Array(blood.w.memory.buffer, bj, count * 3).set(jobs);

  const ra = rattle.w.rattle_alloc(count * 64) >>> 0;
  const rb = rattle.w.rattle_alloc(count * 64) >>> 0;
  const rj = rattle.w.rattle_alloc(count * 12) >>> 0;
  const ro = rattle.w.rattle_alloc(count * 64) >>> 0;
  new Float32Array(rattle.w.memory.buffer, ra, count * 16).set(a);
  new Float32Array(rattle.w.memory.buffer, rb, count * 16).set(b);
  new Uint32Array(rattle.w.memory.buffer, rj, count * 3).set(jobs);

  let rwa, rwb, rwo, asa, asb, aso;
  if (rustWasm) {
    rustWasm.w.rs_reset();
    rwa = rustWasm.w.rs_alloc(count * 64) >>> 0;
    rwb = rustWasm.w.rs_alloc(count * 64) >>> 0;
    rwo = rustWasm.w.rs_alloc(count * 64) >>> 0;
    new Float32Array(rustWasm.w.memory.buffer, rwa, count * 16).set(a);
    new Float32Array(rustWasm.w.memory.buffer, rwb, count * 16).set(b);
  }
  if (asWasm) {
    asWasm.w.as_reset();
    asa = asWasm.w.as_alloc(count * 64) >>> 0;
    asb = asWasm.w.as_alloc(count * 64) >>> 0;
    aso = asWasm.w.as_alloc(count * 64) >>> 0;
    new Float32Array(asWasm.w.memory.buffer, asa, count * 16).set(a);
    new Float32Array(asWasm.w.memory.buffer, asb, count * 16).set(b);
  }

  for (let i = 0; i < count; i++) jsMulMat4(a, i * 16, b, i * 16, jsOut, i * 16);
  const runBloodMat4 = typeof blood.w.blood_mat4_mul_contig === 'function'
    ? () => blood.w.blood_mat4_mul_contig(ba, count * 16, bb, count * 16, count, bo, count * 16)
    : () => blood.w.blood_mat4_mul_batch(ba, count * 16, bb, count * 16, bj, count * 3, bo, count * 16);
  assert.equal(runBloodMat4(), count);
  assert.equal(rattle.w.rattle_mat4_mul_batch_simd(ra, count, rb, count, rj, count, ro, count), count);
  verifyFloats('Blood mat4', new Float32Array(blood.w.memory.buffer, bo, jsOut.length), jsOut);
  verifyFloats('Rattle mat4', new Float32Array(rattle.w.memory.buffer, ro, jsOut.length), jsOut);
  if (rustWasm) {
    assert.equal(rustWasm.w.rs_mat4_mul_batch(rwa, rwb, count, rwo), count);
    verifyFloats('Rust WASM mat4', new Float32Array(rustWasm.w.memory.buffer, rwo, jsOut.length), jsOut);
  }
  if (asWasm) {
    assert.equal(asWasm.w.as_mat4_mul_batch(asa, asb, count, aso), count);
    verifyFloats('AssemblyScript mat4', new Float32Array(asWasm.w.memory.buffer, aso, jsOut.length), jsOut);
  }
  if (rustNative) verifyFloats('Native Rust mat4', nativeOutput('mat4.f32', Float32Array), jsOut);

  let threeFn = null;
  if (THREE) {
    const mA = Array.from({ length: count }, (_, i) => new THREE.Matrix4().fromArray(a, i * 16));
    const mB = Array.from({ length: count }, (_, i) => new THREE.Matrix4().fromArray(b, i * 16));
    const mO = Array.from({ length: count }, () => new THREE.Matrix4());
    threeFn = () => {
      for (let i = 0; i < count; i++) mO[i].multiplyMatrices(mA[i], mB[i]);
    };
    threeFn();
    for (let i = 0; i < count; i++) verifyFloats(`Three.js mat4 ${i}`, mO[i].elements, jsOut.subarray(i * 16, i * 16 + 16));
  }

  const [bloodMs, rustWasmMs, rattleMs, asMs, jsMs, threeMs] = benchInterleaved([
    runBloodMat4,
    rustWasm ? () => rustWasm.w.rs_mat4_mul_batch(rwa, rwb, count, rwo) : null,
    () => rattle.w.rattle_mat4_mul_batch_simd(ra, count, rb, count, rj, count, ro, count),
    asWasm ? () => asWasm.w.as_mat4_mul_batch(asa, asb, count, aso) : null,
    () => { for (let i = 0; i < count; i++) jsMulMat4(a, i * 16, b, i * 16, jsOut, i * 16); },
    threeFn,
  ], 15, iters);

  results.workloads.push({
    id: 'mat4_batch',
    name: 'Batched 4×4 Matrix Multiply (8k × 100)',
    unit: 'ms',
    ops: count * iters,
    parity: '< 1e-4 float parity',
    timings: {
      bloodWasm: bloodMs,
      rustWasm: rustWasmMs,
      rattleWasm: rattleMs,
      assemblyScript: asMs,
      pureJs: jsMs,
      threeJs: threeMs,
      rustNative: rustNative ? +rustNative.mat4_ms.toFixed(3) : null,
    },
  });

  blood.w.blood_free(ba, count * 64); blood.w.blood_free(bb, count * 64);
  blood.w.blood_free(bj, count * 12); blood.w.blood_free(bo, count * 64);
  rattle.w.rattle_free(ra, count * 64); rattle.w.rattle_free(rb, count * 64);
  rattle.w.rattle_free(rj, count * 12); rattle.w.rattle_free(ro, count * 64);
}

// ============================================================================
// 3. Skeletal Skin Palette Evaluation (64 bones x 4,000 rigs)
// ============================================================================
{
  const bones = 64, pal = 64, iters = 4000;
  const rng = makeRng(0x646464);
  const world = new Float32Array(bones * 16), inv = new Float32Array(bones * 16), jsOut = new Float32Array(pal * 16);
  for (let i = 0; i < bones * 16; i++) { world[i] = (rng() - 0.5) * 4; inv[i] = (rng() - 0.5) * 4; }
  const bmap = new Uint32Array(pal);
  for (let i = 0; i < pal; i++) bmap[i] = (i * 7 + 3) % bones;

  const bw = blood.w.blood_alloc(bones * 64, 64) >>> 0;
  const bi = blood.w.blood_alloc(bones * 64, 64) >>> 0;
  const bm = blood.w.blood_alloc(pal * 4, 64) >>> 0;
  const bo = blood.w.blood_alloc(pal * 64, 64) >>> 0;
  new Float32Array(blood.w.memory.buffer, bw, bones * 16).set(world);
  new Float32Array(blood.w.memory.buffer, bi, bones * 16).set(inv);
  new Uint32Array(blood.w.memory.buffer, bm, pal).set(bmap);

  const rw = rattle.w.rattle_alloc(bones * 64) >>> 0;
  const ri = rattle.w.rattle_alloc(bones * 64) >>> 0;
  const rm = rattle.w.rattle_alloc(pal * 4) >>> 0;
  const ro = rattle.w.rattle_alloc(pal * 64) >>> 0;
  new Float32Array(rattle.w.memory.buffer, rw, bones * 16).set(world);
  new Float32Array(rattle.w.memory.buffer, ri, bones * 16).set(inv);
  new Uint32Array(rattle.w.memory.buffer, rm, pal).set(bmap);

  let rww, rwi, rwm, rwo, asw, asi, asm, aso;
  if (rustWasm) {
    rustWasm.w.rs_reset();
    rww = rustWasm.w.rs_alloc(bones * 64) >>> 0;
    rwi = rustWasm.w.rs_alloc(bones * 64) >>> 0;
    rwm = rustWasm.w.rs_alloc(pal * 4) >>> 0;
    rwo = rustWasm.w.rs_alloc(pal * 64) >>> 0;
    new Float32Array(rustWasm.w.memory.buffer, rww, bones * 16).set(world);
    new Float32Array(rustWasm.w.memory.buffer, rwi, bones * 16).set(inv);
    new Uint32Array(rustWasm.w.memory.buffer, rwm, pal).set(bmap);
  }
  if (asWasm) {
    asWasm.w.as_reset();
    asw = asWasm.w.as_alloc(bones * 64) >>> 0;
    asi = asWasm.w.as_alloc(bones * 64) >>> 0;
    asm = asWasm.w.as_alloc(pal * 4) >>> 0;
    aso = asWasm.w.as_alloc(pal * 64) >>> 0;
    new Float32Array(asWasm.w.memory.buffer, asw, bones * 16).set(world);
    new Float32Array(asWasm.w.memory.buffer, asi, bones * 16).set(inv);
    new Uint32Array(asWasm.w.memory.buffer, asm, pal).set(bmap);
  }

  function benchSkin(mapped) {
    // The Rust and AS skin exports require a map. For consecutive bones their existing
    // SIMD mat4 entry points compute exactly world[i] * inv[i], with no lookup on either side.
    const runBlood = mapped
      ? () => blood.w.blood_skin_eval_batch(bw, bones * 16, bi, bones * 16, bones, bm, pal, pal, 0, 0, bo, pal * 16)
      : () => blood.w.blood_skin_eval_contig(bw, bones * 16, bi, bones * 16, bones, bo, pal * 16);
    const runRust = !rustWasm ? null : mapped
      ? () => rustWasm.w.rs_skin_eval_batch(rww, rwi, bones, rwm, pal, rwo)
      : () => rustWasm.w.rs_mat4_mul_batch(rww, rwi, bones, rwo);
    const runAs = !asWasm ? null : mapped
      ? () => asWasm.w.as_skin_eval_batch(asw, asi, bones, asm, pal, aso)
      : () => asWasm.w.as_mat4_mul_batch(asw, asi, bones, aso);
    const rattleMap = mapped ? rm : 0;
    const runRattle = () => rattle.w.rattle_skin_eval_batch(rw, ri, bones, rattleMap, pal, 0, ro);
    const runJs = () => {
      for (let s = 0; s < pal; s++) {
        const base = (mapped ? bmap[s] : s) * 16;
        jsMulMat4(world, base, inv, base, jsOut, s * 16);
      }
    };
    runJs();
    assert.equal(runBlood(), pal);
    const bloodWords = new Uint32Array(blood.w.memory.buffer, bo, jsOut.length);
    verifyFloats('Blood skin', new Float32Array(blood.w.memory.buffer, bo, jsOut.length), jsOut);
    assert.equal(runRattle(), pal);
    verifyFloats('Rattle skin', new Float32Array(rattle.w.memory.buffer, ro, jsOut.length), jsOut);
    for (const [run, backend, ptr] of [[runRust, rustWasm, rwo], [runAs, asWasm, aso]]) {
      if (!run) continue;
      assert.equal(run(), pal);
      assert.deepEqual(new Uint32Array(backend.w.memory.buffer, ptr, jsOut.length), bloodWords, `${backend.label} skin bits`);
    }
    if (rustNative) verifyFloats('Native Rust skin', nativeOutput(mapped ? 'skin_mapped.f32' : 'skin.f32', Float32Array), jsOut);

    let threeFn = null;
    if (THREE) {
      const boneObjs = Array.from({ length: bones }, (_, i) => {
        const bn = new THREE.Bone();
        bn.matrixWorld.fromArray(world, (mapped ? bmap[i] : i) * 16);
        return bn;
      });
      const invObjs = Array.from({ length: bones }, (_, i) => new THREE.Matrix4().fromArray(inv, (mapped ? bmap[i] : i) * 16));
      const skel = new THREE.Skeleton(boneObjs, invObjs);
      skel.update();
      verifyFloats('Three.js skin', skel.boneMatrices, jsOut);
      threeFn = () => skel.update();
    }

    const [bloodWasm, rustMs, rattleWasm, assemblyScript, pureJs, threeJs] = benchInterleaved([
      runBlood, runRust, runRattle, runAs, runJs, threeFn,
    ], 100, iters);
    const nativeMs = mapped ? rustNative?.skin_mapped_ms : rustNative?.skin_ms;
    return { bloodWasm, rustWasm: rustMs, rattleWasm, assemblyScript, pureJs, threeJs,
      rustNative: nativeMs == null ? null : +nativeMs.toFixed(3) };
  }

  const parity = 'Bit-exact Blood/Rust WASM/AS where available; < 1e-4 vs JS';
  results.workloads.push({
    id: 'skin_palette',
    name: '64-Bone Contiguous Skin Palette (×4,000)',
    unit: 'ms',
    ops: bones * iters,
    parity,
    timings: benchSkin(false),
  });
  // Keep the original shuffled workload directly comparable with earlier runs.
  results.diagnostics.skinMapped = { bones, iters, parity, timings: benchSkin(true) };

  blood.w.blood_free(bw, bones * 64); blood.w.blood_free(bi, bones * 64);
  blood.w.blood_free(bm, pal * 4); blood.w.blood_free(bo, pal * 64);
  rattle.w.rattle_free(rw, bones * 64); rattle.w.rattle_free(ri, bones * 64);
  rattle.w.rattle_free(rm, pal * 4); rattle.w.rattle_free(ro, pal * 64);
}

// ============================================================================
// 4. BC3 / DXT5 Block Texture Decode (256x256 x 80 frames)
// ============================================================================
{
  const w = 256, h = 256, iters = 80;
  const inLen = (w >> 2) * (h >> 2) * 16, outLen = w * h * 4;
  const rng = makeRngU32(0xBC3BC3);
  const blocks = new Uint8Array(inLen);
  for (let i = 0; i < inLen; i++) blocks[i] = (rng() >>> 24) & 0xff;
  const jsOut = new Uint8Array(outLen);

  const bIn = blood.w.blood_alloc(inLen, 16) >>> 0;
  const bOut = blood.w.blood_alloc(outLen, 16) >>> 0;
  new Uint8Array(blood.w.memory.buffer, bIn, inLen).set(blocks);

  const rIn = rattle.w.rattle_alloc(inLen) >>> 0;
  new Uint8Array(rattle.w.memory.buffer, rIn, inLen).set(blocks);

  let rwIn, rwOut, asIn, asOut;
  if (rustWasm) {
    rustWasm.w.rs_reset();
    rwIn = rustWasm.w.rs_alloc(inLen) >>> 0;
    rwOut = rustWasm.w.rs_alloc(outLen) >>> 0;
    new Uint8Array(rustWasm.w.memory.buffer, rwIn, inLen).set(blocks);
  }
  if (asWasm) {
    asWasm.w.as_reset();
    asIn = asWasm.w.as_alloc(inLen) >>> 0;
    asOut = asWasm.w.as_alloc(outLen) >>> 0;
    new Uint8Array(asWasm.w.memory.buffer, asIn, inLen).set(blocks);
  }

  jsDecodeBC3(blocks, w, h, jsOut);
  if (rustNative) assert.deepEqual(nativeOutput('bc3.u8', Uint8Array), jsOut, 'Native Rust BC3');
  assert.equal(blood.w.blood_decode_bc(3, bIn, inLen, w, h, bOut, outLen), outLen);
  assert.deepEqual(new Uint8Array(blood.w.memory.buffer, bOut, outLen), jsOut);
  assert.equal(rattle.w.rattle_decode_bc(3, rIn, inLen, w, h), outLen);
  assert.deepEqual(new Uint8Array(rattle.w.memory.buffer, rattle.w.rattle_bc_out_ptr() >>> 0, outLen), jsOut);
  if (rustWasm) {
    assert.equal(rustWasm.w.rs_decode_bc3(rwIn, w, h, rwOut), outLen);
    assert.deepEqual(new Uint8Array(rustWasm.w.memory.buffer, rwOut, outLen), jsOut);
  }
  if (asWasm) {
    assert.equal(asWasm.w.as_decode_bc3(asIn, w, h, asOut), outLen);
    assert.deepEqual(new Uint8Array(asWasm.w.memory.buffer, asOut, outLen), jsOut);
  }

  const [bloodMs, rustWasmMs, rattleMs, asMs, jsMs] = benchInterleaved([
    () => blood.w.blood_decode_bc(3, bIn, inLen, w, h, bOut, outLen),
    rustWasm ? () => rustWasm.w.rs_decode_bc3(rwIn, w, h, rwOut) : null,
    () => rattle.w.rattle_decode_bc(3, rIn, inLen, w, h),
    asWasm ? () => asWasm.w.as_decode_bc3(asIn, w, h, asOut) : null,
    () => jsDecodeBC3(blocks, w, h, jsOut),
  ], 10, iters);

  results.workloads.push({
    id: 'bc3_decode',
    name: 'BC3/DXT5 Texture Decode (256² × 80)',
    unit: 'ms',
    ops: w * h * iters,
    parity: '100% bit-exact RGBA8',
    timings: {
      bloodWasm: bloodMs,
      rustWasm: rustWasmMs,
      rattleWasm: rattleMs,
      assemblyScript: asMs,
      pureJs: jsMs,
      threeJs: null,
      rustNative: rustNative ? +rustNative.bc3_ms.toFixed(3) : null,
    },
  });

  blood.w.blood_free(bIn, inLen); blood.w.blood_free(bOut, outLen);
  rattle.w.rattle_free(rIn, inLen);
}

// ============================================================================
// 5. Float32 -> IEEE-754 Float16 Packing (262,144 floats x 80)
// ============================================================================
{
  const n = 262_144, iters = 80;
  const rng = makeRng(0xF16F16);
  const src = new Float32Array(n), jsOut = new Uint16Array(n);
  for (let i = 0; i < n; i++) src[i] = (rng() - 0.5) * 1000;

  const bIn = blood.w.blood_alloc(n * 4, 16) >>> 0;
  const bOut = blood.w.blood_alloc(n * 2, 16) >>> 0;
  new Float32Array(blood.w.memory.buffer, bIn, n).set(src);

  let rwIn, rwOut, asIn, asOut;
  if (rustWasm) {
    rustWasm.w.rs_reset();
    rwIn = rustWasm.w.rs_alloc(n * 4) >>> 0;
    rwOut = rustWasm.w.rs_alloc(n * 2) >>> 0;
    new Float32Array(rustWasm.w.memory.buffer, rwIn, n).set(src);
  }
  if (asWasm) {
    asWasm.w.as_reset();
    asIn = asWasm.w.as_alloc(n * 4) >>> 0;
    asOut = asWasm.w.as_alloc(n * 2) >>> 0;
    new Float32Array(asWasm.w.memory.buffer, asIn, n).set(src);
  }

  jsF32ToF16(src, jsOut, n);
  if (rustNative) assert.deepEqual(nativeOutput('half.u16', Uint16Array), jsOut, 'Native Rust FP16');
  assert.equal(blood.w.blood_f32_to_f16(bIn, n, bOut, n), n);
  assert.deepEqual(new Uint16Array(blood.w.memory.buffer, bOut, n), jsOut);
  if (rustWasm) {
    assert.equal(rustWasm.w.rs_f32_to_f16(rwIn, rwOut, n), n);
    assert.deepEqual(new Uint16Array(rustWasm.w.memory.buffer, rwOut, n), jsOut);
  }
  if (asWasm) {
    assert.equal(asWasm.w.as_f32_to_f16(asIn, asOut, n), n);
    assert.deepEqual(new Uint16Array(asWasm.w.memory.buffer, asOut, n), jsOut);
  }

  let threeFn = null;
  if (THREE?.DataUtils?.toHalfFloat) {
    const toHalf = THREE.DataUtils.toHalfFloat;
    const threeOut = new Uint16Array(n);
    threeFn = () => {
      for (let i = 0; i < n; i++) threeOut[i] = toHalf(src[i]);
    };
    threeFn();
    assert.deepEqual(threeOut, jsOut, 'Three.js FP16 fixture');
  }

  const [bloodMs, rustWasmMs, asMs, jsMs, threeMs] = benchInterleaved([
    () => blood.w.blood_f32_to_f16(bIn, n, bOut, n),
    rustWasm ? () => rustWasm.w.rs_f32_to_f16(rwIn, rwOut, n) : null,
    asWasm ? () => asWasm.w.as_f32_to_f16(asIn, asOut, n) : null,
    () => jsF32ToF16(src, jsOut, n),
    threeFn,
  ], 10, iters);

  results.workloads.push({
    id: 'f32_to_f16',
    name: 'Float32 → FP16 Texture Pack (262k × 80)',
    unit: 'ms',
    ops: n * iters,
    parity: '100% bit-exact uint16',
    timings: {
      bloodWasm: bloodMs,
      rustWasm: rustWasmMs,
      rattleWasm: null,
      assemblyScript: asMs,
      pureJs: jsMs,
      threeJs: threeMs,
      rustNative: rustNative ? +rustNative.f16_ms.toFixed(3) : null,
    },
  });

  blood.w.blood_free(bIn, n * 4); blood.w.blood_free(bOut, n * 2);
}

// ============================================================================
// 6. LSD Radix Sort (100,000 u32 keys x 20 passes — draw/splat depth ordering)
// ============================================================================
{
  const n = 100_000, iters = 20;
  const rng = makeRngU32(0x505050);
  const keys = new Uint32Array(n);
  for (let i = 0; i < n; i++) keys[i] = rng();
  const jsIdx = new Uint32Array(n);

  const bK = blood.w.blood_alloc(n * 4, 16) >>> 0;
  const bO = blood.w.blood_alloc(n * 4, 16) >>> 0;
  const bS = blood.w.blood_alloc((n * 2 + 512) * 4, 16) >>> 0;
  new Uint32Array(blood.w.memory.buffer, bK, n).set(keys);

  let rwK, rwO, rwS, asK, asO, asS;
  if (rustWasm) {
    rustWasm.w.rs_reset();
    rwK = rustWasm.w.rs_alloc(n * 4) >>> 0;
    rwO = rustWasm.w.rs_alloc(n * 4) >>> 0;
    rwS = rustWasm.w.rs_alloc((n + 256) * 4) >>> 0;
    new Uint32Array(rustWasm.w.memory.buffer, rwK, n).set(keys);
  }
  if (asWasm) {
    asWasm.w.as_reset();
    asK = asWasm.w.as_alloc(n * 4) >>> 0;
    asO = asWasm.w.as_alloc(n * 4) >>> 0;
    asS = asWasm.w.as_alloc((n + 256) * 4) >>> 0;
    new Uint32Array(asWasm.w.memory.buffer, asK, n).set(keys);
  }

  assert.ok(blood.w.blood_radix_sort_u32(bK, n, n, bO, n, bS, n * 2 + 512) >= 0);
  const bOrder = new Uint32Array(blood.w.memory.buffer, bO, n).slice();
  for (let i = 1; i < n; i++) assert.ok(keys[bOrder[i - 1]] <= keys[bOrder[i]]);
  if (rustWasm) {
    assert.equal(rustWasm.w.rs_radix_sort_u32(rwK, n, rwO, rwS), n);
    assert.deepEqual(new Uint32Array(rustWasm.w.memory.buffer, rwO, n), bOrder);
  }
  if (asWasm) {
    assert.equal(asWasm.w.as_radix_sort_u32(asK, n, asO, asS), n);
    assert.deepEqual(new Uint32Array(asWasm.w.memory.buffer, asO, n), bOrder);
  }

  // Also test JS radix sort vs JS built-in sort (show pure JS radix vs Array/TypedArray.sort)
  const jsTmp = new Uint32Array(n), jsHist = new Uint32Array(256);
  const jsRadixSort = () => {
    for (let i = 0; i < n; i++) jsIdx[i] = i;
    let src = jsIdx, dst = jsTmp;
    for (let pass = 0; pass < 4; pass++) {
      const sh = pass * 8;
      jsHist.fill(0);
      for (let i = 0; i < n; i++) jsHist[(keys[src[i]] >>> sh) & 0xff]++;
      let sum = 0;
      for (let b = 0; b < 256; b++) { const c = jsHist[b]; jsHist[b] = sum; sum += c; }
      for (let i = 0; i < n; i++) {
        const idx = src[i];
        dst[jsHist[(keys[idx] >>> sh) & 0xff]++] = idx;
      }
      const sw = src; src = dst; dst = sw;
    }
  };
  const jsBuiltinSort = () => {
    for (let i = 0; i < n; i++) jsIdx[i] = i;
    jsIdx.sort((a, b) => keys[a] - keys[b]);
  };

  jsRadixSort();
  assert.deepEqual(jsIdx, bOrder, 'JS radix order');
  jsBuiltinSort();
  assert.deepEqual(jsIdx, bOrder, 'JS built-in order');
  if (rustNative) assert.deepEqual(nativeOutput('order.u32', Uint32Array), bOrder, 'Native Rust order');
  const [bloodMs, rustWasmMs, asMs, jsRadixMs, jsSortMs] = benchInterleaved([
    () => blood.w.blood_radix_sort_u32(bK, n, n, bO, n, bS, n * 2 + 512),
    rustWasm ? () => rustWasm.w.rs_radix_sort_u32(rwK, n, rwO, rwS) : null,
    asWasm ? () => asWasm.w.as_radix_sort_u32(asK, n, asO, asS) : null,
    jsRadixSort,
    jsBuiltinSort,
  ], 4, iters);

  results.workloads.push({
    id: 'radix_sort',
    name: 'LSD Radix Sort (100k u32 keys × 20)',
    unit: 'ms',
    ops: n * iters,
    parity: '100% exact stable permutation',
    timings: {
      bloodWasm: bloodMs,
      rustWasm: rustWasmMs,
      rattleWasm: null,
      assemblyScript: asMs,
      pureJs: jsRadixMs,
      jsBuiltinSort: jsSortMs,
      threeJs: null,
      rustNative: rustNative ? +rustNative.radix_ms.toFixed(3) : null,
    },
  });

  blood.w.blood_free(bK, n * 4); blood.w.blood_free(bO, n * 4); blood.w.blood_free(bS, (n * 2 + 512) * 4);
}

// ============================================================================
// 7. SoA Particle Physics Step + Alive Compaction (50,000 x 200 = 10M steps)
// ============================================================================
{
  const n = 50_000, iters = 200;
  const rng = makeRng(0x998877);
  const mk = (fn) => Float32Array.from({ length: n }, fn);
  const px = mk(() => (rng() - 0.5) * 100), py = mk(() => (rng() - 0.5) * 100), pz = mk(() => rng() * 50);
  const vx = mk(() => (rng() - 0.5) * 10), vy = mk(() => (rng() - 0.5) * 10), vz = mk(() => rng() * 8);
  const age = new Float32Array(n), life = mk(() => 2 + rng() * 6);
  const outAlive = new Uint32Array(n);
  const dt = 0.016, drag = 0.995, gx = 0, gy = 0, gz = -9.81;

  const bPtrs = Array.from({ length: 9 }, () => blood.w.blood_alloc(n * 4, 16) >>> 0);
  [px, py, pz, vx, vy, vz, age, life].forEach((arr, idx) => new Float32Array(blood.w.memory.buffer, bPtrs[idx], n).set(arr));

  let rwPtrs = null, asPtrs = null;
  if (rustWasm) {
    rustWasm.w.rs_reset();
    rwPtrs = Array.from({ length: 9 }, () => rustWasm.w.rs_alloc(n * 4) >>> 0);
    [px, py, pz, vx, vy, vz, age, life].forEach((arr, idx) => new Float32Array(rustWasm.w.memory.buffer, rwPtrs[idx], n).set(arr));
  }
  if (asWasm) {
    asWasm.w.as_reset();
    asPtrs = Array.from({ length: 9 }, () => asWasm.w.as_alloc(n * 4) >>> 0);
    [px, py, pz, vx, vy, vz, age, life].forEach((arr, idx) => new Float32Array(asWasm.w.memory.buffer, asPtrs[idx], n).set(arr));
  }

  const runJs = () => {
    age.fill(0);
    let alive = 0;
    const gxd = gx * dt, gyd = gy * dt, gzd = gz * dt;
    for (let i = 0; i < n; i++) {
      const nvx = (vx[i] + gxd) * drag, nvy = (vy[i] + gyd) * drag, nvz = (vz[i] + gzd) * drag;
      vx[i] = nvx; vy[i] = nvy; vz[i] = nvz;
      px[i] += nvx * dt; py[i] += nvy * dt; pz[i] += nvz * dt;
      const na = age[i] + dt; age[i] = na;
      if (na < life[i]) outAlive[alive++] = i;
    }
    return alive;
  };
  const runBlood = () => {
    new Float32Array(blood.w.memory.buffer, bPtrs[6], n).fill(0);
    return blood.w.blood_particle_step_soa(
      bPtrs[0], n, bPtrs[1], n, bPtrs[2], n,
      bPtrs[3], n, bPtrs[4], n, bPtrs[5], n,
      bPtrs[6], n, bPtrs[7], n, n, dt, drag, gx, gy, gz, bPtrs[8], n,
    );
  };
  const runRust = rustWasm ? () => {
    new Float32Array(rustWasm.w.memory.buffer, rwPtrs[6], n).fill(0);
    return rustWasm.w.rs_particle_step_soa(
      rwPtrs[0], rwPtrs[1], rwPtrs[2], rwPtrs[3], rwPtrs[4], rwPtrs[5],
      rwPtrs[6], rwPtrs[7], n, dt, drag, gx, gy, gz, rwPtrs[8],
    );
  } : null;
  const runAs = asWasm ? () => {
    new Float32Array(asWasm.w.memory.buffer, asPtrs[6], n).fill(0);
    return asWasm.w.as_particle_step_soa(
      asPtrs[0], asPtrs[1], asPtrs[2], asPtrs[3], asPtrs[4], asPtrs[5],
      asPtrs[6], asPtrs[7], n, dt, drag, gx, gy, gz, asPtrs[8],
    );
  } : null;

  const columns = [px, py, pz, vx, vy, vz, age, life];
  const initial = columns.map(col => col.slice());
  const backends = [[blood, bPtrs, runBlood], [rustWasm, rwPtrs, runRust], [asWasm, asPtrs, runAs]].filter(([target]) => target);
  function checkParticles(expected, nativeFile) {
    assert.equal(runJs(), expected);
    const order = outAlive.subarray(0, expected);
    for (const [target, ptrs, run] of backends) {
      assert.equal(run(), expected, target.label);
      const buffer = target.w.memory.buffer;
      assert.deepEqual(new Uint32Array(buffer, ptrs[8], expected), order, `${target.label} alive order`);
      for (let i = 0; i < 7; i++) verifyFloats(`${target.label} column ${i}`, new Float32Array(buffer, ptrs[i], n), columns[i]);
    }
    if (rustNative) assert.deepEqual(nativeOutput(nativeFile, Uint32Array), order, 'Native Rust alive order');
  }
  checkParticles(n, 'alive.u32');

  const [bloodMs, rustWasmMs, asMs, jsMs] = benchInterleaved([runBlood, runRust, runAs, runJs], 15, iters);
  results.workloads.push({
    id: 'particles_soa',
    name: 'SoA Particle Physics Step (50k × 200)',
    unit: 'ms',
    ops: n * iters,
    parity: '100% survival; exact alive order, WASM state < 1e-4 after one step',
    timings: {
      bloodWasm: bloodMs,
      rustWasm: rustWasmMs,
      rattleWasm: null,
      assemblyScript: asMs,
      pureJs: jsMs,
      threeJs: null,
      rustNative: rustNative ? +rustNative.particle_ms.toFixed(3) : null,
    },
  });

  // Keep the all-alive workload comparable. Separately exercise mixed lanes
  // with exactly half the lifetimes expired in a deterministic shuffled order.
  columns.forEach((col, i) => col.set(initial[i]));
  life.fill(0, 0, n / 2);
  const shuffle = makeRngU32(0x5050);
  for (let i = n - 1; i > 0; i--) {
    const j = shuffle() % (i + 1);
    [life[i], life[j]] = [life[j], life[i]];
  }
  for (const [target, ptrs] of backends) {
    columns.forEach((col, i) => new Float32Array(target.w.memory.buffer, ptrs[i], n).set(col));
  }
  checkParticles(n / 2, 'half.u32');
  const [bloodWasm, rustWasmMs50, assemblyScript, pureJs] = benchInterleaved([runBlood, runRust, runAs, runJs], 15, iters);
  results.diagnostics.particles50 = {
    count: n, alive: n / 2, iters,
    timings: { bloodWasm, rustWasm: rustWasmMs50, assemblyScript, pureJs, rustNative: rustNative ? +rustNative.half_ms.toFixed(3) : null },
  };
  for (const p of bPtrs) blood.w.blood_free(p, n * 4);
}

// ============================================================================
// 8. 2D Navigation: Lazy Theta* (128x128 maze x 80) & Exact 2D EDT (256x256 x 20)
// ============================================================================
{
  const map = new GridNavMap(128, { cellSize: 1 });
  // Deterministic procedural obstacle rooms/pillars
  for (let y = 10; y < 118; y++) {
    if (y % 24 !== 0 && y % 24 !== 1 && y % 24 !== 2) map.setBlocked(42, y, true);
    if ((y + 12) % 28 !== 0 && (y + 12) % 28 !== 1 && (y + 12) % 28 !== 2) map.setBlocked(86, y, true);
  }
  const checkRoute = backend => {
    const path = map.findPath(4, 64, 122, 64, { mode: 'theta' });
    assert.ok(path?.length >= 2, `${backend} Lazy Theta* returned no route`);
    assert.deepEqual(path[0], { x: 4, y: 64 });
    assert.deepEqual(path.at(-1), { x: 122, y: 64 });
    for (let i = 1; i < path.length; i++) {
      const a = path[i - 1], b = path[i];
      assert.ok(map.hasLineOfSight(a.x, a.y, b.x, b.y), `${backend} blocked segment ${i}: (${a.x},${a.y}) → (${b.x},${b.y})`);
    }
    return path.length;
  };
  await initBloodEngine(blood.mod, { required: true });
  assert.equal(typeof blood.w.blood_lazy_theta_find_path, 'function');
  assert.equal(typeof blood.w.blood_grid_los, 'function');
  const bloodPoints = checkRoute('Blood');
  await initBloodEngine(null);
  const jsPoints = checkRoute('JS');

  await initBloodEngine(blood.mod, { required: true });
  const [navBloodMs] = benchInterleaved([() => map.findPath(4, 64, 122, 64, { mode: 'theta' })], 10, 80);
  await initBloodEngine(null);
  const [navJsMs] = benchInterleaved([() => map.findPath(4, 64, 122, 64, { mode: 'theta' })], 10, 80);

  results.workloads.push({
    id: 'nav_lazy_theta',
    name: '2D Any-Angle Lazy Theta* (128² maze × 80)',
    unit: 'ms',
    ops: 80,
    parity: `EXACT endpoints + all segments LOS-valid (${bloodPoints} Blood / ${jsPoints} JS waypoints)`,
    timings: { bloodWasm: navBloodMs, pureJs: navJsMs },
  });

  // Exact 2D Euclidean Distance Transform (256x256 x 20)
  const blocked256 = new Uint8Array(256 * 256);
  const rng = makeRng(0xED7256);
  for (let i = 0; i < blocked256.length; i++) if (rng() < 0.08) blocked256[i] = 1;
  const edtOut = new Float32Array(256 * 256);
  await initBloodEngine(blood.mod, { required: true });
  const [edtBloodMs] = benchInterleaved([() => computeDistanceField2D(blocked256, 256, 1, edtOut)], 5, 20);
  const edtRef = edtOut.slice();
  await initBloodEngine(null);
  const [edtJsMs] = benchInterleaved([() => computeDistanceField2D(blocked256, 256, 1, edtOut)], 5, 20);
  let maxEdtDiff = 0;
  for (let i = 0; i < edtRef.length; i++) maxEdtDiff = Math.max(maxEdtDiff, Math.abs(edtRef[i] - edtOut[i]));
  assert.ok(maxEdtDiff < 1e-3);

  results.workloads.push({
    id: 'edt_2d',
    name: 'Exact 2D Distance Field EDT (256² × 20)',
    unit: 'ms',
    ops: 256 * 256 * 20,
    parity: `max diff ${maxEdtDiff.toExponential(1)}`,
    timings: { bloodWasm: edtBloodMs, pureJs: edtJsMs },
  });
}

// ============================================================================
// 9. 2D Cooperative Crowd Steering (64-agent ORCA + Social Force x 100)
// ============================================================================
{
  const crowd = new Crowd2D();
  const agents = Array.from({ length: 64 }, (_, i) => {
    const a = (i / 64) * Math.PI * 2;
    const r = 45;
    const x = Math.cos(a) * r, y = Math.sin(a) * r;
    return {
      id: i + 1,
      x, y,
      vx: -Math.cos(a) * 14, vy: -Math.sin(a) * 14,
      prefVx: -Math.cos(a) * 14, prefVy: -Math.sin(a) * 14,
      radius: 3.5, maxSpeed: 16, cls: 5, team: i & 1,
    };
  });
  const hazards = [{ x: 0, y: 0, radius: 14 }, { x: 18, y: -12, radius: 10 }];

  await initBloodEngine(blood.mod, { required: true });
  assert.equal(typeof blood.w.blood_land_crowd_step, 'function');
  // Crowd2D reuses its output array. Snapshot it before switching backends.
  const fusedBlood = crowd.stepFused(agents, hazards).slice();
  const [crowdBloodMs] = benchInterleaved([() => crowd.stepFused(agents, hazards)], 15, 100);
  await initBloodEngine(null);
  const fusedJs = crowd.stepFused(agents, hazards);
  assert.equal(fusedBlood.length, agents.length * 6);
  assert.equal(fusedJs.length, fusedBlood.length);
  for (let i = 0; i < agents.length; i++) {
    const o = i * 6;
    assert.equal(fusedJs[o + 5], fusedBlood[o + 5], `fused flags for agent ${i}`);
    assert.equal(fusedJs[o + 2], fusedBlood[o + 2], `ORCA line count for agent ${i}`);
    for (const k of [0, 1, 3, 4]) {
      assert.ok(Math.abs(fusedJs[o + k] - fusedBlood[o + k]) < 1e-4,
        `fused agent ${i} field ${k}: JS ${fusedJs[o + k]} vs Blood ${fusedBlood[o + k]}`);
    }
  }
  const [crowdJsMs] = benchInterleaved([() => crowd.stepFused(agents, hazards)], 15, 100);

  results.workloads.push({
    id: 'crowd_fused',
    name: '64-Agent Fused ORCA + Social Force (×100)',
    unit: 'ms',
    ops: 64 * 100,
    parity: 'EXACT flags and line counts, < 1e-4 velocities and forces (64 agents)',
    timings: { bloodWasm: crowdBloodMs, pureJs: crowdJsMs },
  });
}

// ---- Output ----
const outFlagIdx = process.argv.indexOf('--out');
if (outFlagIdx >= 0 && process.argv[outFlagIdx + 1]) {
  fs.writeFileSync(process.argv[outFlagIdx + 1], JSON.stringify(results, null, 2) + '\n');
}

console.log('\n=== three.rt Head-to-Head Compute & WASM Benchmarks ===');
console.log(`CPU: ${results.environment.cpu} (${results.environment.logicalCores} threads) · Node ${results.environment.node}`);
console.log(`Competitors: ${rustVersion || 'no rustc'} | AssemblyScript ${asVersion || 'n/a'} | Three.js ${threeVersion || 'n/a'}\n`);
console.log('Binaries:');
for (const [k, v] of Object.entries(results.binaries)) {
  if (!v) continue;
  console.log(`  ${k.padEnd(14)} ${String(v.kb).padStart(6)} KB | imports=${v.imports} | exports=${String(v.exports).padStart(3)} | coldInit=${v.coldInitMs} ms`);
}
console.log('\nWorkloads (median ms, lower is faster):');
console.log('| Workload | Blood WASM | Rust WASM | Rattle WASM | AssemblyScript | Pure JS (V8) | Three.js | Native Rust x64 | Blood vs JS |');
console.log('|---|---:|---:|---:|---:|---:|---:|---:|---:|');
const fmt = v => (v == null ? '—' : `${v.toFixed(2)}`);
for (const w of results.workloads) {
  const t = w.timings;
  const vsJs = t.pureJs && t.bloodWasm ? `${(t.pureJs / t.bloodWasm).toFixed(2)}×` : '—';
  console.log(`| ${w.name} | **${fmt(t.bloodWasm)}** | ${fmt(t.rustWasm)} | ${fmt(t.rattleWasm)} | ${fmt(t.assemblyScript)} | ${fmt(t.pureJs)} | ${fmt(t.threeJs)} | ${fmt(t.rustNative)} | **${vsJs}** |`);
}
const mapped = results.diagnostics.skinMapped;
console.log(`\nShuffled skin palette diagnostic (${mapped.bones} bones × ${mapped.iters}, median ms)`);
console.log(Object.entries(mapped.timings).map(([name, ms]) => `${name}: ${fmt(ms)}`).join(' | '));
const half = results.diagnostics.particles50;
console.log(`\nParticle compaction diagnostic: 50% survival (${half.alive}/${half.count} × ${half.iters}, median ms)`);
console.log(Object.entries(half.timings).map(([name, ms]) => `${name}: ${fmt(ms)}`).join(' | '));
if (!process.env.THREERT_BENCH_OUT) {
  fs.rmSync(scratchDir, { recursive: true, force: true });
}
