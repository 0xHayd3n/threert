// Node 22. No npm packages, WASI, audio device or host callbacks.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { gzipSync } from 'node:zlib';

const here = name => fileURLToPath(new URL(name, import.meta.url));
const installed = here('../../wasm/threert_audio.wasm');
const [action = 'bench', ...paths] = process.argv.slice(2);
const variants = ['--opt 3', '--opt s --lto thin', '--opt z --lto thin'];
function run(command, args) {
  const child = spawnSync(command, args, { stdio: 'inherit' });
  if (child.error) throw child.error;
  process.exit(child.status ?? 1);
}
if (['check', 'test', 'prove', 'build', 'compare', 'verify'].includes(action)) {
  run('powershell.exe', ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', here('build.ps1'), action, ...paths]);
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

// Reuse the native test vectors. Recreate views after calls that can grow memory.
const fixtures = Object.fromEntries([...readFileSync(here('fixtures_tests.blood'), 'utf8')
  .matchAll(/priv const (\w+)_HEX: str = "([0-9a-f]+)"/g)].map(([, key, hex]) => [key.toLowerCase(), Buffer.from(hex, 'hex')]));
function arena(w) {
  const buffers = [];
  function alloc(n, T = Uint8Array) {
    const bytes = n * T.BYTES_PER_ELEMENT;
    const p = w.blood_alloc(bytes, 16) >>> 0;
    assert(p && p % 16 === 0);
    buffers.push([p, bytes]);
    return { p, n, slice: [p, n], view: () => new T(w.memory.buffer, p, n) };
  }
  function put(data, T) {
    const buf = alloc(data.length, T);
    buf.view().set(data);
    return buf;
  }
  return { alloc, put, dispose() { for (const [p, n] of buffers.reverse()) w.blood_free(p, n); } };
}

function effects(w, h) {
  assert.equal(w.audio_set_master_effect(h, 0, 5, 0.7, 0.45, 0.25), 1);
  assert.equal(w.audio_set_master_effect(h, 1, 6, 1.3, 4, 0.2), 1);
  assert.equal(w.audio_set_master_effect(h, 2, 7, 1.1, 0, 0), 1);
}
function smoke(w) {
  const { alloc, put, dispose } = arena(w);
  assert.deepEqual([w.audio_max_voices(), w.audio_max_music_streams(), w.audio_max_effect_slots()], [32, 16, 4]);
  const h = w.audio_mixer_create(48000);
  assert(h && !w.audio_bytes_destroy(h));
  assert.equal(w.audio_mixer_sample_rate(h), 48000);
  const info = alloc(2, Uint32Array), stats = alloc(4, Float32Array);
  const scratch = alloc(256, Float32Array), l = alloc(128, Float32Array), r = alloc(128, Float32Array);
  for (const [format, frames] of Object.entries({ wav: 64, flac: 88, ogg: 8820, mp3: 4410 })) {
    const data = put(fixtures[format]);
    for (const music of [false, true]) {
      const load = w[`audio_load_${music ? 'music_' : ''}${format}`];
      const kind = music ? 'music' : 'sound';
      assert.equal(load(h, data.p, data.n - 1), 0, `truncated ${format}`);
      const id = load(h, ...data.slice);
      assert(id);
      assert.equal(w[`audio_${kind}_info`](h, id, info.p, 1), 0);
      assert.equal(w[`audio_${kind}_info`](h, id, ...info.slice), 1);
      assert.deepEqual([...info.view()], [44100, frames]);
      if (music) assert.equal(w.audio_play_music(h, id), 1);
      else assert.equal(w.audio_play_sound(h, id, 0, 1, 0, 1, 0, 1) >= 0, true);
      assert.equal(w.audio_render_interleaved(h, ...scratch.slice), 128);
      assert(scratch.view().every(Number.isFinite) && scratch.view().some(x => Math.abs(x) > 0.001), format);
      assert.equal(w[`audio_unload_${kind}`](h, id), 1);
      assert.equal(w[`audio_${kind}_is_valid`](h, id), 0);
      assert.equal(w.audio_render_interleaved(h, ...scratch.slice), 128);
    }
  }
  const s = w.audio_load_sine(h, 48000, 440, 0.04, 0.6);
  assert(s && w.audio_load_sfx_preset(h, 48000, 7));
  assert(w.audio_load_sfx_custom(h, 48000, 4, 600, 100, 0.1, 0.01, 0.02, 0.4, 0.03, 0.5, 4, 0.1, 0.3, 9n));
  assert.equal(w.audio_play_sound(h, 0, 0, 1, 0, 1, 0, 0), -1);
  assert.equal(w.audio_set_listener_3d(h, 0, 0, 0, 0, 0, -1, 0, 1, 0, 0, 0, 0, 343), 1);
  const v = w.audio_play_sound_3d(h, s, 0, 1, 1, 1, 4, 1, 0, -1, 0, 0, 0, 1, 20, 1, 1, 0.2, 2);
  assert(v >= 0 && w.audio_is_voice_playing(h, v));
  assert.equal(w.audio_update_voice_3d(h, v, 2, 0, -1, 2, 0, 0, 1, 20, 1, 1, 0.1, 1), 1);
  assert.equal(w.audio_set_bus_ducking(h, 1, 2, 0.25, 0.001, 0.1), 1);
  effects(w, h);
  assert.equal(w.audio_set_bus_effect(h, 0, 0, 8, 3000, 0.7, 0), 1);
  assert.equal(w.audio_render_planar(h, ...l.slice, ...r.slice, scratch.p, 255), 0);
  assert.equal(w.audio_render_planar(h, ...l.slice, ...r.slice, ...scratch.slice), 128);
  assert(w.audio_get_bus_duck_gain(h) < 1);
  assert.equal(w.audio_measure_peak_rms(...scratch.slice, ...stats.slice), 1);
  const [pl, pr, rl, rr] = stats.view();
  assert(pr > pl && pl >= rl && pr >= rr && rl > 0 && rr > 0);
  assert.deepEqual(l.view(), scratch.view().filter((_, i) => !(i & 1)));
  assert.deepEqual(r.view(), scratch.view().filter((_, i) => i & 1));
  assert.equal(w.audio_stop_all(h), 1);
  const handle = w.audio_qoa_encode_stereo_begin(48000, ...scratch.slice);
  assert(handle && !w.audio_mixer_destroy(handle));
  const qoa = alloc(w.audio_bytes_len(handle));
  assert.equal(w.audio_bytes_read(handle, qoa.p, qoa.n - 1), 0);
  assert.equal(w.audio_bytes_read(handle, ...qoa.slice), 1);
  assert.equal(w.audio_bytes_destroy(handle), 1);
  assert.equal(w.audio_bytes_destroy(handle), 0);
  assert.equal(w.audio_load_qoa(h, qoa.p, qoa.n - 1), 0);
  assert(w.audio_load_qoa(h, ...qoa.slice));
  const a = w.audio_load_music_qoa(h, ...qoa.slice), b = w.audio_load_music_qoa(h, ...qoa.slice);
  assert.equal(w.audio_play_music_sync(h, ...put([a, a, 0, b], Uint32Array).slice), 2);
  assert.equal(w.audio_get_music_time_played(h, a), 0);
  assert.equal(w.audio_fade_music(h, b, 0, 0), 1);
  assert.equal(w.audio_crossfade_music(h, a, b, 0.001), 1);
  assert.equal(w.audio_render_interleaved(h, ...scratch.slice), 128);
  assert.equal(w.audio_is_music_playing(h, a), 0);
  assert.equal(w.audio_mixer_destroy(h), 1);
  assert.equal(w.audio_mixer_destroy(h), 0);
  assert.equal(w.audio_render_interleaved(h, ...scratch.slice), 0);
  dispose();
}

function checksum(values) {
  let sum = 0;
  for (const v of values) sum = (Math.imul(sum, 31) + v) >>> 0;
  return sum;
}

function workload(w) {
  const { alloc, put, dispose } = arena(w);
  const pcm = put(Float32Array.from({ length: 12288 }, (_, i) => 0.4 * Math.sin((i >> 1) * (i & 1 ? 0.03 : 0.04))), Float32Array);
  const encoded = alloc(8192), ogg = put(fixtures.ogg), mp3 = put(fixtures.mp3);
  const out = alloc(128 * 256, Float32Array);
  return { dispose, sample() {
    const h = w.audio_mixer_create(48000);
    effects(w, h);
    const start = performance.now();
    const data = w.audio_qoa_encode_stereo_begin(48000, ...pcm.slice);
    const n = w.audio_bytes_len(data);
    const ok = w.audio_bytes_read(data, ...encoded.slice);
    const s = w.audio_load_qoa(h, encoded.p, n);
    const vorbis = w.audio_load_ogg(h, ...ogg.slice), lame = w.audio_load_mp3(h, ...mp3.slice);
    for (let i = 0; i < 8; ++i) {
      const id = i === 7 ? vorbis : i === 6 ? lame : s;
      w.audio_play_sound_3d(h, id, i % 3, 0.55, 0.75 + i * 0.05, 1, i, i - 3.5, 0, -2, 0, 0, i, 1, 20, 1, 1, 0.05 * i, 2);
    }
    let frames = 0;
    for (let block = 0; block < 128; ++block) {
      w.audio_update_voice_3d(h, block % 8, block / 16 - 4, 0, -2, 3, 0, 0, 1, 20, 1, 1, 0.2, 2);
      frames += w.audio_render_interleaved(h, out.p + block * 1024, 256);
    }
    const ms = performance.now() - start;
    assert(ok && n && s && vorbis && lame);
    assert.equal(frames, 16384);
    assert.equal(w.audio_mixer_active_voice_count(h), 8);
    assert(out.view().every(x => Number.isFinite(x) && Math.abs(x) <= 1));
    const sums = [checksum(encoded.view().subarray(0, n)), checksum(new Uint32Array(w.memory.buffer, out.p, out.n))];
    assert(sums.every(Boolean));
    assert.equal(w.audio_bytes_destroy(data), 1);
    assert.equal(w.audio_mixer_destroy(h), 1);
    return { ms, sums };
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
  for (const { samples, row } of runs) {
    row.checksums = expected.join('/');
    row.median_ms = +samples.sort((a, b) => a - b)[count >> 1].toFixed(3);
  }
  console.log(`${warmup} warmups, median of ${count}; QOA / rendered PCM checksums agree across all samples.`);
}
console.table(runs.map(run => run.row));
