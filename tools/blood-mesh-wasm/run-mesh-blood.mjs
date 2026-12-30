// Node 22. No npm packages, browser, WASI, or host callbacks.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { gzipSync, zstdDecompressSync } from 'node:zlib';

const here = name => fileURLToPath(new URL(name, import.meta.url));
const installed = here('../../wasm/threert_mesh.wasm');
const [action = 'bench', ...paths] = process.argv.slice(2);
const variants = ['--opt 3', '--opt s --lto thin', '--opt z --lto thin'];
function run(command, args) {
  const child = spawnSync(command, args, { stdio: 'inherit' });
  if (child.error) throw child.error;
  process.exit(child.status ?? 1);
}
if (['check', 'test', 'prove', 'build', 'compare', 'verify'].includes(action)) {
  run('powershell.exe', ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', here('build.ps1'), action]);
}
if (!['bench', 'smoke', 'measure'].includes(action)) throw new Error('Expected check, test, prove, build, bench, compare, verify or smoke');
if (!process.execArgv.includes('--experimental-wasm-type-reflection')) {
  run(process.execPath, ['--experimental-wasm-type-reflection', ...process.argv.slice(1)]);
}
const docs = readFileSync(here('README.md'), 'utf8');
const signatures = [...docs.matchAll(/^(\w+)\(([^)]*)\) -> (\w+)\r?$/gm)];
const wasmType = type => type.replace(/^u/, 'i');
async function load(path, label) {
  const bytes = readFileSync(path);
  const { module, instance } = await WebAssembly.instantiate(bytes, {});
  assert.deepEqual(WebAssembly.Module.imports(module), []);
  const exports = WebAssembly.Module.exports(module);
  const w = instance.exports;
  assert(w.memory instanceof WebAssembly.Memory);
  assert.deepEqual(Object.keys(w).sort(), ['memory', ...signatures.map(m => m[1])].sort(), 'README export drift');
  for (const [, name, params, result] of signatures) {
    const args = !params ? [] : params.split(', ').flatMap(p => p.includes('[') ? ['i32', 'i32'] : [wasmType(p.split(': ')[1])]);
    const { type } = exports.find(e => e.name === name);
    assert(type, `Missing Wasm reflection for ${name}`);
    assert.deepEqual(type.parameters, args, name);
    assert.deepEqual(type.results, result === 'void' ? [] : [wasmType(result)], name);
  }
  w.__wasm_call_ctors();
  const row = { flags: label, raw: bytes.length, gzip: gzipSync(bytes, { level: 9 }).length, imports: 0, exports: exports.length };
  return { w, row, samples: [] };
}

// Store only offsets across calls. Blood can grow memory and detach old views.
function arena(w) {
  const buffers = [];
  function alloc(n, T = Uint8Array) {
    const size = n * T.BYTES_PER_ELEMENT;
    const p = w.blood_alloc(size, 16) >>> 0;
    assert(p && p % 16 === 0);
    buffers.push([p, size]);
    return { slice: [p, n], view: () => new T(w.memory.buffer, p, n) };
  }
  function put(data, T = Uint8Array) {
    const buf = alloc(data.length, T);
    buf.view().set(data);
    return buf;
  }
  function take(h) {
    assert(h);
    const n = w.bytes_len(h) >>> 0;
    assert(n);
    const buf = alloc(n);
    assert.equal(w.bytes_read(h, buf.slice[0], n - 1), 0);
    assert.equal(w.bytes_read(h, ...buf.slice), 1);
    assert.equal(w.bytes_destroy(h), 1);
    assert.equal(w.bytes_len(h), 0);
    assert.equal(w.bytes_destroy(h), 0);
    return buf;
  }
  return { alloc, put, take, dispose() { for (const [p, n] of buffers.reverse()) w.blood_free(p, n); } };
}

function grid(side) {
  const points = [], indices = [];
  for (let z = 0; z <= side; ++z) {
    for (let x = 0; x <= side; ++x) {
      points.push(x, 0.25 * Math.sin(x) * Math.cos(z), z);
      if (x === side || z === side) continue;
      const i = z * (side + 1) + x, j = i + side + 1;
      indices.push(i, j, i + 1, i + 1, j, j + 1);
    }
  }
  return { points, indices };
}

function smoke(w) {
  const { put, alloc, take, dispose } = arena(w);
  const none = [0, 0];
  const { points, indices } = grid(5);
  const p = put(points, Float32Array), idx = put(indices, Uint32Array);
  const base = [...p.slice, ...none, ...none, ...idx.slice];
  const out = alloc(points.length, Float32Array), normals = alloc(points.length, Float32Array);
  const uvs = alloc(2 * points.length / 3, Float32Array), outIdx = alloc(indices.length, Uint32Array);
  const h = w.mesh_simplify_begin(...base, 20, -1);
  assert(h && !w.ktx2_destroy(h) && !w.mesh_lod_chain_destroy(h));
  const nv = w.mesh_result_vertex_count(h), ni = w.mesh_result_index_count(h);
  assert(nv > 0 && nv <= points.length / 3 && ni > 0 && ni <= 60 && ni % 3 === 0);
  assert.equal(w.mesh_result_read(h, out.slice[0], 3 * nv - 1, ...none, ...none, ...outIdx.slice), 0);
  assert.equal(w.mesh_result_read(h, ...out.slice, ...normals.slice, ...uvs.slice, ...outIdx.slice), 1);
  assert(outIdx.view().subarray(0, ni).every(i => i < nv));
  assert(normals.view().subarray(0, 3 * nv).every(Number.isFinite));
  assert.equal(w.mesh_result_destroy(h), 1);
  assert.equal(w.mesh_result_destroy(h), 0);
  assert.equal(w.mesh_simplify_begin(...p.slice, ...none, ...none, idx.slice[0], 2, 1, -1), 0n);
  const ratios = put([0.25, 0.5, 0.25, NaN, 2], Float32Array);
  const chain = w.mesh_lod_chain_begin(...base, ...ratios.slice, -1);
  assert(chain && !w.bytes_destroy(chain));
  assert.equal(w.mesh_lod_chain_count(chain), 3);
  assert(w.mesh_lod_chain_radius(chain) > 3.5);
  const info = alloc(7, Uint32Array);
  for (let i = 0; i < 3; ++i) {
    assert.equal(w.mesh_lod_chain_threshold(chain, i), Math.fround([0.3, 0.15, 0][i]));
    assert.equal(w.mesh_lod_chain_level_counts(chain, i, ...info.slice), 1);
    const [v, n] = info.view();
    assert(v > 0 && n > 0 && n <= indices.length / (2 ** i));
    assert.equal(w.mesh_lod_chain_read_level(chain, i, ...out.slice, ...none, ...none, ...outIdx.slice), 1);
    assert(outIdx.view().subarray(0, n).every(k => k < v));
  }
  assert.equal(w.mesh_lod_chain_read_level(chain, 3, ...out.slice, ...none, ...none, ...outIdx.slice), 0);
  assert.equal(w.mesh_lod_chain_destroy(chain), 1);
  assert.equal(w.mesh_lod_chain_count(chain), 0);
  const thresholds = put([0.3, 0.15, 0], Float32Array);
  assert(Math.abs(w.mesh_lod_projected_fraction(0, 0, 5, 0, 0, 0, 1, 90) - 0.2) < 1e-6);
  for (const prev of [0, 1]) assert.equal(w.mesh_lod_select(...thresholds.slice, 1, 0.1, 0, 0, 3.4, 0, 0, 0, 90, prev), prev);

  const raw = put(Uint8Array.from({ length: 257 * 12 }, (_, i) => i % 19));
  const decoded = alloc(raw.slice[1]);
  const encoded = take(w.meshopt_encode_vertex_begin(257, 12, ...raw.slice));
  assert.equal(w.meshopt_decode_vertex(257, 12, ...encoded.slice, ...decoded.slice), 1);
  assert.deepEqual(decoded.view(), raw.view());
  assert.equal(w.meshopt_decode_buffer_view(0, 0, 257, 12, ...encoded.slice, ...decoded.slice), 1);
  assert.deepEqual(decoded.view(), raw.view());
  const tris = put([0, 1, 2, 2, 1, 3], Uint32Array);
  const tri = take(w.meshopt_encode_index_begin(...tris.slice));
  assert.equal(w.meshopt_decode_index(6, 4, ...tri.slice, ...decoded.slice), 1);
  assert.deepEqual([...new Uint32Array(w.memory.buffer, decoded.slice[0], 6)], [...tris.view()]);
  const seq = put([0xd1, 0, 4, 4, 0, 0, 0, 0]);
  assert.equal(w.meshopt_decode_sequence(3, 2, ...seq.slice, ...decoded.slice), 1);
  assert.deepEqual([...decoded.view().subarray(0, 6)], [0, 0, 1, 0, 2, 0]);
  assert.equal(w.meshopt_decode_buffer_view(2, 3, 3, 2, ...seq.slice, ...decoded.slice), -3);
  const ex = put([3, 0, 0, 255]);
  assert.equal(w.meshopt_decode_filter(3, 1, 4, ...ex.slice), 1);
  assert.equal(new Float32Array(w.memory.buffer, ex.slice[0], 1)[0], 1.5);

  const pixels = put(Uint8Array.from({ length: 64 }, (_, i) => i));
  const bc3 = put([255, 0, 0, 0, 0, 0, 0, 0, 0, 248, 31, 0, 0, 85, 170, 255]);
  const bc7 = put([192, ...Array(15).fill(255)]);
  const rgba = alloc(64);
  assert.equal(w.ktx2_decode_bc3_rgba(4, 4, ...bc3.slice, ...rgba.slice), 1);
  assert.deepEqual([...rgba.view().subarray(0, 4)], [255, 0, 0, 255]);
  assert.equal(w.ktx2_decode_bc7_rgba(4, 4, ...bc7.slice, ...rgba.slice), 1);
  assert(rgba.view().every(b => b === 255));
  assert.equal(w.ktx2_validate(...none), -5);
  for (const [id, vk] of [37, 43, 137, 138, 145, 146, 157, 158].entries()) {
    for (const zstd of [0, 1]) {
      const mip = id < 2 ? pixels : id < 4 ? bc3 : bc7;
      const file = take(w.ktx2_encode_begin(4, 4, id, ...mip.slice, zstd, 1));
      const header = new DataView(w.memory.buffer, ...file.slice);
      assert.equal(header.getUint32(44, true), zstd * 2);
      const start = Number(header.getBigUint64(80, true));
      const payload = file.view().subarray(start);
      assert.deepEqual([...(zstd ? zstdDecompressSync(payload) : payload)], [...mip.view()]);
      assert.equal(w.ktx2_validate(...file.slice), 0);
      const t = w.ktx2_parse_begin(...file.slice);
      assert(t && !w.mesh_result_destroy(t));
      assert.equal(w.ktx2_info(t, ...info.slice), 1);
      assert.deepEqual([...info.view()], [4, 4, id, vk, id & 1, 1, 1]);
      assert.equal(w.ktx2_level_info(t, 0, ...info.slice), 1);
      assert.deepEqual([...info.view().subarray(0, 3)], [4, 4, mip.slice[1]]);
      assert.equal(w.ktx2_level_read(t, 1, ...rgba.slice), 0);
      assert.equal(w.ktx2_decode_rgba(t, ...rgba.slice), id < 6 ? 1 : -2);
      assert.equal(w.ktx2_flip_y(t), Number(id < 4));
      assert.equal(w.ktx2_info(t, ...info.slice), 1);
      assert.equal(info.view()[5], Number(id >= 4));
      if (id < 4) assert.equal(w.ktx2_flip_y(t), 1);
      assert.equal(w.ktx2_level_read(t, 0, ...rgba.slice), 1);
      assert.deepEqual(rgba.view().subarray(0, mip.slice[1]), mip.view());
      assert.equal(w.ktx2_destroy(t), 1);
      assert.equal(w.ktx2_decode_rgba(t, ...rgba.slice), -9);
    }
  }
  dispose();
}

function workload(w) {
  const { alloc, put, take, dispose } = arena(w);
  const { points, indices } = grid(32);
  const p = put(points, Float32Array), idx = put(indices, Uint32Array);
  const vertices = put(Uint8Array.from({ length: 16384 * 16 }, (_, i) => (i >> 4) * (1 + (i & 3))));
  const vbuf = take(w.meshopt_encode_vertex_begin(16384, 16, ...vertices.slice));
  const texels = put(Uint8Array.from({ length: 256 * 256 * 4 }, (_, i) => (i >> 8) ^ (i & 255)));
  const file = take(w.ktx2_encode_begin(256, 256, 0, ...texels.slice, 1, 0));
  const blocks = put(Uint8Array.from({ length: 256 * 256 }, (_, i) => i % 16 ? i * 43 : 1 << ((i >> 4) & 7)));
  const out = alloc(256 * 256 * 4), rgba = alloc(256 * 256 * 4);
  const info = alloc(7, Uint32Array);
  return { dispose, sample() {
    const start = performance.now();
    const mesh = w.mesh_simplify_begin(...p.slice, 0, 0, 0, 0, ...idx.slice, 1024, -1);
    const v = w.meshopt_decode_vertex(16384, 16, ...vbuf.slice, ...out.slice);
    const t = w.ktx2_parse_begin(...file.slice);
    const b = w.ktx2_decode_bc7_rgba(256, 256, ...blocks.slice, ...rgba.slice);
    const ms = performance.now() - start;
    assert(mesh && t && b === 1 && v === 1);
    const count = w.mesh_result_index_count(mesh);
    assert(count > 0 && count <= 3072);
    assert.equal(w.ktx2_info(t, ...info.slice), 1);
    assert.equal(info.view()[0], 256);
    assert.deepEqual(out.view(), vertices.view());
    assert.equal(w.ktx2_level_read(t, 0, ...out.slice), 1);
    assert.deepEqual(out.view(), texels.view());
    let sum = 0;
    for (const byte of rgba.view()) sum = (Math.imul(sum, 31) + byte) >>> 0;
    assert.equal(w.ktx2_destroy(t), 1);
    assert.equal(w.mesh_result_destroy(mesh), 1);
    return { ms, sums: [count, sum] };
  } };
}

if (action === 'measure') assert.equal(paths.length, 3);
const runs = await Promise.all((paths.length ? paths : [installed]).map((path, i) => load(path, action === 'measure' ? variants[i] : path)));
for (const { w } of runs) smoke(w);
console.log(`Node ${process.version}: ${signatures.length} signatures reflected, no imports, smoke passed (${runs.length} module(s)).`);
if (action !== 'smoke') {
  const warmup = 8, count = 21;
  let expected;
  const jobs = runs.map(({ w }) => workload(w));
  for (let round = 0; round < warmup + count; ++round) {
    for (let i = 0; i < runs.length; ++i) {
      const j = (round + i) % runs.length;
      const { ms, sums } = jobs[j].sample();
      expected ??= sums;
      assert.deepEqual(sums, expected, 'non-deterministic result or optimizer mismatch');
      if (round >= warmup) runs[j].samples.push(ms);
    }
  }
  for (const job of jobs) job.dispose();
  for (const { samples, row } of runs) row.median_ms = +samples.sort((a, b) => a - b)[count >> 1].toFixed(3);
  console.log(`${warmup} warmups, median of ${count}; QEM index count, BC7 checksum: ${expected.join(', ')}`);
}
console.table(runs.map(run => run.row));
