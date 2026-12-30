import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { checkBloodSync } from '../tools/check-blood-sync.mjs';

const root = new URL('../', import.meta.url);
const read = file => readFileSync(new URL(file, root), 'utf8').replaceAll('\r\n', '\n');
const run = (file, ...args) => execFileSync(process.execPath, [fileURLToPath(new URL(file, root)), ...args], {
  encoding: 'utf8', cwd: root,
});

test('RHI: every exported C function and MAX/FEAT macro has a current typed binding', () => {
  const generator = 'native/tools/gen-rhi-bindings.mjs';
  const header = read('native/pkgs/threert_rhi/cpp/rhi_api.h').replace(/\/\*[\s\S]*?\*\/|\/\/[^\n]*/g, '');
  const blood = read('native/pkgs/threert_rhi/rhi.blood');
  const report = run(generator, '--check');
  assert.equal(run(generator, '--print'), blood);
  assert.match(report, /\b0 drifted constants\b/);

  // Count names independently so a parser omission cannot produce a false 100%.
  const symbols = header.match(/\btr_rhi_\w+(?=\s*\()/g).sort();
  const service = blood.match(/pub extern service RhiHost \{([^}]*)\}/)[1];
  const bindings = [...service.matchAll(/=\s*"(tr_rhi_\w+)"/g)].map(m => m[1]).sort();
  assert.deepEqual(bindings, symbols);
  assert.ok(report.includes(`${symbols.length}/${symbols.length} tr_rhi_* bindings (100.00%)`), report);
  const macros = [...header.matchAll(/^#define\s+TR_RHI_((?:MAX|FEAT)_\w+)\s+(.+)$/gm)];
  const constants = new Map([...blood.matchAll(/^pub const ((?:MAX|FEAT)_\w+): u32 = (\d+)u32$/gm)]
    .map(([, name, value]) => [name, Number(value)]));
  assert.ok(macros.length > 0);
  assert.equal(constants.size, macros.length);
  for (const [, name, expression] of macros) {
    const [value, shift = 0] = expression.replace(/[uU()]/g, '').split('<<').map(Number);
    assert.equal(constants.get(name), value * 2 ** shift, name);
  }
  // These C pointers are NOT ordinary (pointer, size_t) Blood slices.
  assert.match(service, /@ptr quads: \[AlphaQuad\],\s*blend_count: u64,\s*additive_count: u64/);
  assert.match(service, /@ptr packed_layers: \[u32\], count: u32/);
  assert.match(service, /set_pso_cache_dir\(dir_utf8: std\.ffi\.CStr\)/);
});

const localPath = /(?<![a-z])[a-z]:[\\/]|file:\/\/|\\\\|(?:~|[\\/](?:Users|home|tmp|mnt|private|opt|var|\.t3|SteamLibrary))[\\/]|%(?:USERPROFILE|LOCALAPPDATA|APPDATA)%/i;
function relativePath(path) {
  assert.match(path, /^[\w.-]+(?:\/[\w.-]+)*$/);
  assert.ok(!path.split('/').some(part => part === '.' || part === '..'), path);
}

const patch = 'patches/nvrhi-648f745.patch';
test('native dependency pins, SDK locations and NVRHI patch reference are portable', () => {
  const text = read('native/deps.json');
  assert.doesNotMatch(text, localPath);
  const { sources, manualSdks } = JSON.parse(text);
  assert.ok(Array.isArray(sources) && sources.length);
  assert.ok(Array.isArray(manualSdks) && manualSdks.length);
  assert.equal(new Set(sources.map(s => s.directory)).size, sources.length);
  for (const dep of [...sources, ...manualSdks]) {
    assert.match(dep.name, /\S/);
    assert.equal(new URL(dep.url).protocol, 'https:');
  }
  for (const source of sources) {
    relativePath(source.directory);
    assert.match(source.commit, /^[0-9a-f]{40}$/);
    if (source.patch) relativePath(source.patch);
  }
  for (const sdk of manualSdks) {
    assert.match(sdk.version, /\S/);
    for (const [key, value] of Object.entries(sdk)) {
      if (key.endsWith('Headers')) { assert.ok(Array.isArray(value)); value.forEach(relativePath); }
      if (key === 'compiler' || key === 'runtime') relativePath(value);
    }
  }
  const nvrhi = sources.find(s => s.name === 'NVRHI');
  assert.equal(nvrhi.patch, patch);
  assert.equal(patch, `patches/nvrhi-${nvrhi.commit.slice(0, 7)}.patch`);
});

test('NVRHI patch has relative file headers and complete unified diff hunks without local paths', () => {
  const text = read(`native/${patch}`);
  assert.doesNotMatch(text, localPath);
  const lines = text.replace(/\n$/, '').split('\n');
  let i = 0;
  while (i < lines.length) {
    const file = lines[i++].match(/^diff --git a\/(\S+) b\/\1$/);
    assert.ok(file, `invalid diff header on line ${i}`);
    relativePath(file[1]);
    assert.match(lines[i++], /^index [a-f0-9]+\.\.[a-f0-9]+ 100644$/);
    assert.equal(lines[i++], `--- a/${file[1]}`);
    assert.equal(lines[i++], `+++ b/${file[1]}`);
    let hunks = 0;
    while (lines[i]?.startsWith('@@')) {
      const range = lines[i++].match(/^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@/);
      assert.ok(range, `invalid hunk on line ${i}`);
      let before = 0, after = 0;
      while (/^[ +\-]/.test(lines[i])) {
        const prefix = lines[i++][0];
        if (prefix !== '+') before++;
        if (prefix !== '-') after++;
      }
      assert.equal(before, Number(range[1] ?? 1), file[1]);
      assert.equal(after, Number(range[2] ?? 1), file[1]);
      hunks++;
    }
    assert.ok(hunks > 0, file[1]);
  }
});

test('shared Blood: all five native ↔ WASM pairs report exact matches or reviewed differences', () => {
  const report = run('tools/check-blood-sync.mjs');
  assert.match(report, /5 pairs checked; 0 with unexpected drift/);
  for (const [native, wasm] of [['atmosphere', 'atmosphere'], ['orbital', 'orbital'], ['space_path', 'space_path'],
    ['jps_theta', 'pathfind'], ['crowd_solver', 'land_crowd']]) {
    assert.ok(report.includes(`/${native}.blood ↔ tools/blood-wasm-poc/${wasm}.blood:`), report);
  }
  assert.equal(report.match(/\d+\.\d{2}%/g)?.length, 5);
});

test('shared Blood: a changed specialization fails even if its line match percentage stays the same', () => {
  const reports = checkBloodSync(file => {
    const text = read(file);
    return file.endsWith('/pathfind.blood') ? text.replace('let far: f64 = 1.0e6f64', 'let far: f64 = 1.0e4f64') : text;
  });
  const failures = reports.filter(r => r.drift.length);
  assert.equal(failures.length, 1);
  assert.match(failures[0].drift[0], /^edt_2d_impl /);
  const original = checkBloodSync().find(r => r.wasm === failures[0].wasm);
  assert.equal(failures[0].percent, original.percent);
});

test('native c_shared shims: canonical headers exist and every package mirror matches by SHA-256', () => {
  const report = run('tools/sync-shims.mjs', '--check');
  assert.match(report, /headers present; \d+ mirror\(s\) in sync \(SHA-256\)/);
});
