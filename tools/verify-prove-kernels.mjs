#!/usr/bin/env node
/**
 * Repeatable `blood profile --prove` static bounds-check elimination CI gate.
 *
 * Verifies every kernel listed in:
 *   - tools/blood-wasm-poc/prove_kernels.txt     (--target wasm32-unknown-unknown)
 *   - tools/blood-physics-wasm/prove_kernels.txt (--target wasm32-unknown-unknown)
 *   - tools/blood-mesh-wasm/prove_kernels.txt    (--target wasm32-unknown-unknown)
 *   - tools/blood-audio-wasm/prove_kernels.txt   (--target wasm32-unknown-unknown)
 *   - native/prove_kernels.txt                   (native host target)
 *
 * Fails if any listed kernel is missing, has `proved === 0`, has `checked > 0`,
 * or if its source file contains an `unsafe` block/token.
 */
import { existsSync, readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const args = new Set(process.argv.slice(2));
const wasmOnly = args.has('--wasm-only');
const physicsOnly = args.has('--physics-only');
const meshOnly = args.has('--mesh-only');
const audioOnly = args.has('--audio-only');
const nativeOnly = args.has('--native-only');
const filterSelected = wasmOnly || physicsOnly || meshOnly || audioOnly || nativeOnly;
const jsonOut = args.has('--json');
const verbose = args.has('--verbose');

function findBloodBinary() {
  if (process.env.BLOOD_BIN && existsSync(process.env.BLOOD_BIN)) {
    return process.env.BLOOD_BIN;
  }
  const home = process.env.USERPROFILE || process.env.HOME || '';
  const candidates = process.platform === 'win32'
    ? [
        join(home, '.blood', 'bin', 'blood.exe'),
        join(process.env.ProgramFiles || 'C:\\Program Files', 'Blood', 'bin', 'blood.exe'),
        'blood.exe',
        'blood',
      ]
    : [
        join(home, '.blood', 'bin', 'blood'),
        join(home, '.local', 'blood', 'blood'),
        'blood',
      ];
  for (const c of candidates) {
    if (c.includes('/') || c.includes('\\')) {
      if (existsSync(c)) return c;
    } else {
      const probe = spawnSync(c, ['--version'], { encoding: 'utf8' });
      if (!probe.error && probe.status === 0) return c;
    }
  }
  return null;
}

function loadManifest(manifestPath) {
  if (!existsSync(manifestPath)) {
    throw new Error(`Missing prove manifest: ${manifestPath}`);
  }
  const seen = new Set();
  const targets = [];
  const lines = readFileSync(manifestPath, 'utf8').split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].replace(/#.*$/, '').trim();
    if (!line) continue;
    if (seen.has(line)) {
      throw new Error(`Duplicate target "${line}" in ${manifestPath}:${i + 1}`);
    }
    seen.add(line);
    targets.push(line);
  }
  if (targets.length === 0) {
    throw new Error(`Prove manifest is empty: ${manifestPath}`);
  }
  return targets;
}

function checkUnsafeTokens(cwd, files) {
  const leaks = [];
  for (const rel of new Set(files)) {
    const full = join(cwd, rel);
    if (!existsSync(full)) continue;
    const lines = readFileSync(full, 'utf8').split(/\r?\n/);
    for (let i = 0; i < lines.length; i++) {
      const code = lines[i].replace(/\/\/.*$/, '');
      if (/\bunsafe\b/.test(code)) {
        leaks.push(`${rel}:${i + 1}: ${lines[i].trim()}`);
      }
    }
  }
  return leaks;
}

function verifySuite(blood, { name, cwd, manifestPath, extraArgs }) {
  const targets = loadManifest(manifestPath);
  const env = { ...process.env };
  const home = process.env.USERPROFILE || process.env.HOME || '';
  const llvmBin = join(home, '.llvm', 'bin');
  if (existsSync(llvmBin)) {
    const sep = process.platform === 'win32' ? ';' : ':';
    env.PATH = `${llvmBin}${sep}${env.PATH || ''}`;
  }

  const res = spawnSync(blood, ['profile', ...targets, '--prove', '--json', ...extraArgs], {
    cwd,
    env,
    encoding: 'utf8',
    maxBuffer: 64 * 1024 * 1024,
  });

  if (res.error) {
    throw new Error(`[${name}] Failed to spawn ${blood}: ${res.error.message}`);
  }
  if (res.status !== 0) {
    const detail = (res.stderr || res.stdout || '').trim();
    throw new Error(`[${name}] blood profile --prove exited ${res.status}:\n${detail}`);
  }

  const data = JSON.parse(res.stdout);
  const byName = new Map(data.defs.map((d) => [d.name, d]));
  const failures = [];
  const sourceFiles = [];
  let totalProved = 0;
  let totalChecked = 0;
  let totalLoopProved = 0;
  let totalLoopChecked = 0;

  for (const target of targets) {
    const def = byName.get(target);
    if (!def) {
      failures.push({ target, reason: 'missing from blood profile output' });
      continue;
    }
    sourceFiles.push(def.file);
    totalProved += def.proved;
    totalChecked += def.checked;
    const lp = def.sites.filter((s) => s.looped && s.proved).length;
    const lc = def.sites.filter((s) => s.looped && !s.proved).length;
    totalLoopProved += lp;
    totalLoopChecked += lc;

    if (def.proved < 1) {
      failures.push({ target, file: def.file, reason: `0 proved (expected >= 1 proved, 0 checked)` });
    } else if (def.checked !== 0) {
      const sites = def.sites
        .filter((s) => !s.proved)
        .map((s) => `${s.file}:${s.line}:${s.col} ${s.what}${s.looped ? ' [LOOP]' : ''}`);
      failures.push({
        target,
        file: def.file,
        reason: `${def.proved} proved, ${def.checked} checked (${lp}p/${lc}c in loops)`,
        sites,
      });
    } else if (verbose && !jsonOut) {
      console.log(`  OK  ${target.padEnd(50)} ${String(def.proved).padStart(3)} proved, 0 checked (${lp} loop)`);
    }
  }

  const unsafeLeaks = checkUnsafeTokens(cwd, sourceFiles);
  for (const leak of unsafeLeaks) {
    failures.push({ target: '<unsafe-scan>', reason: `unsafe token in ${leak}` });
  }

  return {
    name,
    kernels: targets.length,
    proved: totalProved,
    checked: totalChecked,
    loopProved: totalLoopProved,
    loopChecked: totalLoopChecked,
    ok: failures.length === 0,
    failures,
  };
}

const blood = findBloodBinary();
if (!blood) {
  console.error('Error: Blood compiler (`blood` / `~/.blood/bin/blood.exe`) not found.');
  process.exit(1);
}

const suites = [];
if (!filterSelected || wasmOnly) {
  suites.push({
    name: 'wasm32',
    cwd: join(ROOT, 'tools', 'blood-wasm-poc'),
    manifestPath: join(ROOT, 'tools', 'blood-wasm-poc', 'prove_kernels.txt'),
    extraArgs: ['--target', 'wasm32-unknown-unknown'],
  });
}
if (!filterSelected || physicsOnly) {
  suites.push({
    name: 'physics-wasm32',
    cwd: join(ROOT, 'tools', 'blood-physics-wasm'),
    manifestPath: join(ROOT, 'tools', 'blood-physics-wasm', 'prove_kernels.txt'),
    extraArgs: ['--target', 'wasm32-unknown-unknown'],
  });
}
if (!filterSelected || meshOnly) {
  suites.push({
    name: 'mesh-wasm32',
    cwd: join(ROOT, 'tools', 'blood-mesh-wasm'),
    manifestPath: join(ROOT, 'tools', 'blood-mesh-wasm', 'prove_kernels.txt'),
    extraArgs: ['--target', 'wasm32-unknown-unknown'],
  });
}
if (!filterSelected || audioOnly) {
  suites.push({
    name: 'audio-wasm32',
    cwd: join(ROOT, 'tools', 'blood-audio-wasm'),
    manifestPath: join(ROOT, 'tools', 'blood-audio-wasm', 'prove_kernels.txt'),
    extraArgs: ['--target', 'wasm32-unknown-unknown'],
  });
}
if (!filterSelected || nativeOnly) {
  suites.push({
    name: 'native',
    cwd: join(ROOT, 'native'),
    manifestPath: join(ROOT, 'native', 'prove_kernels.txt'),
    extraArgs: [],
  });
}

const results = [];
let allOk = true;
for (const suite of suites) {
  const report = verifySuite(blood, suite);
  results.push(report);
  if (!report.ok) allOk = false;
  if (!jsonOut) {
    const status = report.ok ? 'PASS' : 'FAIL';
    console.log(
      `[prove:${report.name}] ${status} — ${report.kernels} kernels, ${report.proved} proved, ${report.checked} checked (${report.loopProved} loop-proved, ${report.loopChecked} loop-checked)`
    );
    for (const f of report.failures) {
      console.error(`  FAIL ${f.target}: ${f.reason}`);
      if (f.sites) {
        for (const s of f.sites.slice(0, 12)) console.error(`       ${s}`);
        if (f.sites.length > 12) console.error(`       ... and ${f.sites.length - 12} more`);
      }
    }
  }
}

if (jsonOut) {
  console.log(JSON.stringify({ ok: allOk, suites: results }, null, 2));
}

if (!allOk) process.exit(1);
