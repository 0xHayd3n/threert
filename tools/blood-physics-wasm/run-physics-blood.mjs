// Node 22. No third-party packages or host imports. See README.md for the full ABI.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { gzipSync } from 'node:zlib';

const here = name => fileURLToPath(new URL(name, import.meta.url));
const installed = here('../../wasm/threert_physics.wasm');
const [action = 'bench', ...paths] = process.argv.slice(2);
const modes = ['--opt 3', '--opt s --lto thin', '--opt z --lto thin'];

// Keep the release flags in one place: the build entry point used by both CLIs.
if (['build', 'prove', 'check', 'test', 'compare', 'verify'].includes(action)) {
  const ps = spawnSync('powershell.exe', ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', here('build.ps1'), action], { stdio: 'inherit' });
  if (ps.error) throw ps.error;
  process.exit(ps.status ?? 1);
}
if (!['bench', 'smoke', 'measure'].includes(action)) {
  throw new Error('Expected build, check, test, prove, compare, verify, bench or smoke');
}

const docs = readFileSync(here('README.md'), 'utf8');
const signatures = [...docs.matchAll(/^(\w+)\(([^)]*)\) -> (\w+)\r?$/gm)];
const wasmType = t => t.replace(/^u/, 'i');
function load(path, label) {
  const bytes = readFileSync(path);
  const mod = new WebAssembly.Module(bytes);
  const imports = WebAssembly.Module.imports(mod);
  const exports = WebAssembly.Module.exports(mod);
  assert.deepEqual(imports, [], 'module must instantiate without host functions');
  const w = new WebAssembly.Instance(mod, {}).exports;
  assert(w.memory instanceof WebAssembly.Memory);
  assert.deepEqual(Object.keys(w).sort(), ['memory', ...signatures.map(m => m[1])].sort(), 'ABI documentation drift');
  for (const [, name, params, ret] of signatures) {
    const args = !params ? [] : params.split(', ').flatMap(p => p.includes('[') ? ['i32', 'i32'] : [wasmType(p.split(': ')[1])]);
    assert.equal(w[name].length, args.length, name);
    // Full type check when using Node 22 --experimental-wasm-type-reflection (build.ps1).
    const { type } = exports.find(e => e.name === name);
    if (type) {
      assert.deepEqual(type.parameters, args, name);
      assert.deepEqual(type.results, ret === 'void' ? [] : [wasmType(ret)], name);
    }
  }
  w.__wasm_call_ctors();
  const row = { flags: label, raw: bytes.length, gzip: gzipSync(bytes, { level: 9 }).length, imports: imports.length, exports: exports.length };
  return { w, row, samples: [] };
}

const dynamic = [1, 0, 0, 0.5, 0];
const static3 = [1, 1, 0, 0.5, 0];
const dynamic2 = [1, 0, 0, 0, 0, 0.5, 0];
const static2 = [1, 1, 0, 0, 0, 0.5, 0];
const dt = 1 / 60;
function smoke(w) {
  const p = w.blood_alloc(512, 16) >>> 0;
  assert(p && !(p % 16));
  const out = p + 192;
  const floats = () => new Float32Array(w.memory.buffer, out, 16);
  const put = (ptr, a, T = Float32Array) => {
    new T(w.memory.buffer, ptr, a.length).set(a);
    return [ptr, a.length];
  };
  const snapshot = (d, h, advance) => {
    const fn = op => w[`phys${d}d_${op}`];
    const sum = fn('state_checksum')(h);
    const n = fn('capture_snapshot')(h) >>> 0;
    const buf = w.blood_alloc(n, 16) >>> 0;
    assert(n > 16 && buf);
    assert.equal(fn('read_snapshot_bytes')(h, buf, n - 1), 0);
    assert.equal(fn('read_snapshot_bytes')(h, buf, n), n);
    assert.equal(String.fromCharCode(...new Uint8Array(w.memory.buffer, buf, 4)), `FPS${d}`);
    advance();
    const future = fn('state_checksum')(h);
    assert.notEqual(future, sum);
    assert.equal(fn('restore_snapshot_bytes')(h, buf, n), 1);
    assert.equal(fn('state_checksum')(h), sum);
    advance();
    assert.equal(fn('state_checksum')(h), future);
    new Uint8Array(w.memory.buffer, buf, n)[18] ^= 1;
    assert.equal(fn('restore_snapshot_bytes')(h, buf, n), 0);
    assert.equal(fn('state_checksum')(h), future);
    w.blood_free(buf, n);
  };

  const h = w.phys3d_create(0, -9.81, 0, 32, 128);
  assert(h && !w.col3d_destroy(h));
  const verts = put(p, [-10, 0, -10, -10, 0, 10, 10, 0, 10, 10, 0, -10]);
  const triangles = put(p + 64, [0, 1, 2, 0, 2, 3], Uint32Array);
  const mesh = w.phys3d_add_trimesh(h, ...verts, ...triangles, 0, 0, 0, 0, 0, 0, 1);
  const ball = w.phys3d_spawn_sphere(h, 0, 4, 0, 0.15, ...dynamic);
  assert(mesh && ball);
  const advance3 = () => assert.equal(w.phys3d_step(h, dt, 8, p + 128, 4), 1);
  snapshot(3, h, advance3);
  assert.equal(w.phys3d_set_bullet(h, ball, 1), 1);
  assert.equal(w.phys3d_set_velocity(h, ball, 0, -900, 0), 1);
  advance3();
  const ids = put(p + 96, [ball, 0n], BigUint64Array);
  assert.equal(w.phys3d_read_transforms(h, ...ids, out, 13), 0);
  assert.equal(w.phys3d_read_transforms(h, ...ids, out, 14), 2);
  assert(floats()[1] > 0.14 && floats()[1] < 0.2 && floats()[6] === 1 && floats()[13] === 0);
  assert.equal(w.phys3d_raycast(h, 3, 4, 0, 0, -1, 0, 10, out, 9), mesh);
  assert.equal(floats()[8], 2);
  assert.equal(w.phys3d_raycast(h, 0, 4, 0, 0, -1, 0, 10, out, 9), ball);
  assert.equal(floats()[8], 1);
  const rag = w.phys3d_ragdoll_spawn_humanoid(h, 1, 3, 1, 1);
  assert.equal(w.phys3d_ragdoll_read_limb_transforms(h, rag, out, 70), 10);
  assert.equal(w.phys3d_ragdoll_despawn(h, rag), 10);
  const grid = w.phys3d_cloth_create_grid(h, 1, 2, 3, 4, 4, 0.25, 1, 2);
  assert.equal(w.phys3d_cloth_step(h, grid, dt, 0, -10, 0, 0, 0, 1, 4, 1), 1);
  assert.equal(w.phys3d_cloth_read_positions(h, grid, out, 48), 16);
  assert.deepEqual([...floats().slice(0, 3)], [1, 2, 3]);
  assert.equal(w.phys3d_destroy(h), 1);
  assert.equal(w.phys3d_destroy(h), 0);

  const c = w.col3d_create(16);
  const asset = w.col3d_register_trimesh(c, ...verts, ...triangles);
  const floor = w.col3d_spawn_trimesh(c, asset, 0, 1, 0, 0, 0, 0, 1);
  assert(asset && floor);
  assert.equal(w.col3d_trace_ray(c, 0, 3, 0, 0, -1, 0, 8, out, 9), floor);
  assert.equal(floats()[1], 2);
  assert.equal(w.col3d_destroy(c), 1);

  const k = w.phys2d_create(0, 10, 32, 128, 16);
  const points = put(p, [-10, 3, 0, 3, 10, 3]);
  const chain = w.phys2d_add_chain(k, ...points, 0, 0);
  const body = w.phys2d_spawn_circle(k, 1, 0, 0.5, ...dynamic2);
  assert(chain && body);
  const advance2 = () => assert.equal(w.phys2d_step(k, dt, p + 128, 4), 1);
  snapshot(2, k, advance2);
  for (let i = 0; i < 120; ++i) advance2();
  assert.equal(w.phys2d_read_transforms(k, ...put(p + 96, [body], BigUint64Array), out, 3), 1);
  assert(floats()[1] > 2.4 && floats()[1] < 2.6);
  const actor = w.phys2d_char_create(k, -3, 0, 0.35, 1.8, 45, 0.25, 8, 3, 24);
  for (let i = 0; i < 90; ++i) assert.equal(w.phys2d_char_step(k, actor, 0, 0, 0, dt, out, 7), 1);
  assert.equal(floats()[4], 1);
  assert.equal(w.phys2d_destroy(k), 1);
  const c2 = w.col2d_create(16);
  const line = w.col2d_spawn_chain(c2, w.col2d_register_chain(c2, ...points, 0, 0));
  assert(line);
  assert.equal(w.col2d_trace_ray(c2, 0, 0, 0, 1, 10, out, 7), line);
  assert.equal(w.col2d_overlap_aabb(c2, -1, 2, 1, 4, out, 4), 1);
  assert.equal(new BigUint64Array(w.memory.buffer, out, 1)[0], line);
  assert.equal(w.col2d_destroy(c2), 1);
  w.blood_free(p, 512);
}

function sample(w) {
  // Same initial conditions each run. Exclude compilation, scene setup, checksums and cleanup.
  const p = w.blood_alloc(64, 16) >>> 0;
  const h = w.phys3d_create(0, -9.81, 0, 40, 256);
  const k = w.phys2d_create(0, -9.81, 40, 256, 16);
  assert(p && h && k);
  assert(w.phys3d_spawn_box(h, 0, -0.5, 0, 20, 0.5, 20, ...static3));
  assert(w.phys2d_spawn_box(k, 0, -0.5, 20, 0.5, ...static2));
  for (let i = 0; i < 31; ++i) {
    const x = (i % 8 - 3.5) * 1.05;
    const y = 0.65 + (i >> 3) * 1.15;
    assert(w.phys3d_spawn_box(h, x, y, 0, 0.45, 0.45, 0.45, ...dynamic));
    assert(w.phys2d_spawn_box(k, x, y, 0.45, 0.45, ...dynamic2));
  }
  assert.equal(w.phys3d_body_count(h), 32);
  assert.equal(w.phys2d_body_count(k), 32);
  let steps = 0, hits = 0;
  const start = performance.now();
  for (let i = 0; i < 200; ++i) steps += w.phys3d_step(h, dt, 8, p, 4);
  for (let i = 0; i < 200; ++i) steps += w.phys2d_step(k, dt, p, 4);
  for (let i = 0; i < 100; ++i) hits += Number(w.phys3d_raycast(h, i / 10 - 5, 10, 0, 0, -1, 0, 20, p, 9) !== 0n);
  const ms = performance.now() - start;
  assert.equal(steps, 400);
  assert.equal(hits, 100);
  const sums = [w.phys3d_state_checksum(h), w.phys2d_state_checksum(k)];
  assert.equal(w.phys3d_destroy(h), 1);
  assert.equal(w.phys2d_destroy(k), 1);
  w.blood_free(p, 64);
  return { ms, sums };
}

if (action === 'measure') assert.equal(paths.length, 3);
const runs = (paths.length ? paths : [installed]).map((path, i) => load(path, action === 'measure' ? modes[i] : path));
for (const { w } of runs) smoke(w);
console.log(`Node ${process.version}: ABI and simulation smoke checks passed (${runs.length} module(s)).`);
if (action !== 'smoke') {
  let expected;
  const warmup = 8, count = 21;
  for (let round = 0; round < warmup + count; ++round) {
    for (let i = 0; i < runs.length; ++i) {
      const run = runs[(round + i) % runs.length];
      const { ms, sums } = sample(run.w);
      expected ??= sums;
      assert.deepEqual(sums, expected, 'non-deterministic simulation or optimization mismatch');
      if (round >= warmup) run.samples.push(ms);
    }
  }
  for (const { samples, row } of runs) row.median_ms = +samples.sort((a, b) => a - b)[count >> 1].toFixed(3);
  console.log(`${warmup} warmups, median of ${count}; checksums: ${expected.join(', ')}`);
}
console.table(runs.map(run => run.row));
