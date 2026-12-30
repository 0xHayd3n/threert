#!/usr/bin/env node
/**
 * Repeatable `blood test --seeds 0:64 -k property:` shrinking property-fuzz runner
 * across all five Blood roots in three.rt:
 *   - tools/blood-wasm-poc
 *   - tools/blood-physics-wasm
 *   - tools/blood-mesh-wasm
 *   - tools/blood-audio-wasm
 *   - native
 *
 * Flags:
 *   --seeds START:COUNT   Seed sweep (default: 0:64)
 *   --wasm-only           Run only tools/blood-wasm-poc
 *   --physics-only        Run only tools/blood-physics-wasm
 *   --mesh-only           Run only tools/blood-mesh-wasm
 *   --audio-only          Run only tools/blood-audio-wasm
 *   --native-only         Run only native workspace
 *   --guard               Also run `blood test --guard` (pure + physics suites)
 *   --asan                Also run `blood test --asan` (auto-adds LLVM Windows ASan DLL dir)
 *   --uncached            Set BLOOD_NO_VERDICT_CACHE=1
 */
import { existsSync, readdirSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const argv = process.argv.slice(2);

let seeds = '0:64';
let wasmOnly = false;
let physicsOnly = false;
let meshOnly = false;
let audioOnly = false;
let nativeOnly = false;
let runGuard = false;
let runAsan = false;
let uncached = false;

for (let i = 0; i < argv.length; i++) {
  const a = argv[i];
  if (a === '--wasm-only') wasmOnly = true;
  else if (a === '--physics-only') physicsOnly = true;
  else if (a === '--mesh-only') meshOnly = true;
  else if (a === '--audio-only') audioOnly = true;
  else if (a === '--native-only') nativeOnly = true;
  else if (a === '--guard') runGuard = true;
  else if (a === '--asan') runAsan = true;
  else if (a === '--uncached') uncached = true;
  else if (a === '--seeds' && argv[i + 1]) seeds = argv[++i];
  else if (a.startsWith('--seeds=')) seeds = a.slice('--seeds='.length);
}

const filterSelected = wasmOnly || physicsOnly || meshOnly || audioOnly || nativeOnly;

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

function newestSubdir(parent) {
  if (!existsSync(parent)) return null;
  const dirs = readdirSync(parent, { withFileTypes: true })
    .filter((d) => d.isDirectory())
    .map((d) => d.name)
    .sort()
    .reverse();
  return dirs.length ? join(parent, dirs[0]) : null;
}

function buildToolchainEnv(forNative) {
  const env = { ...process.env };
  const sep = process.platform === 'win32' ? ';' : ':';
  const home = process.env.USERPROFILE || process.env.HOME || '';
  const extraPath = [];

  const bloodBin = join(home, '.blood', 'bin');
  if (existsSync(bloodBin)) extraPath.push(bloodBin);
  const llvmBin = join(home, '.llvm', 'bin');
  if (existsSync(llvmBin)) extraPath.push(llvmBin);
  if (process.platform === 'win32') {
    const clangLibRoot = join(home, '.llvm', 'lib', 'clang');
    const clangVerDir = newestSubdir(clangLibRoot);
    if (clangVerDir) {
      const asanWinDir = join(clangVerDir, 'lib', 'windows');
      if (existsSync(asanWinDir)) extraPath.push(asanWinDir);
    }
  }

  if (forNative && process.platform === 'win32') {
    const pf = process.env.ProgramFiles || 'C:\\Program Files';
    const pf86 = process.env['ProgramFiles(x86)'] || 'C:\\Program Files (x86)';
    const vsRoots = [
      join(pf, 'Microsoft Visual Studio', '2022', 'Community', 'VC', 'Tools', 'MSVC'),
      join(pf86, 'Microsoft Visual Studio', '2022', 'BuildTools', 'VC', 'Tools', 'MSVC'),
    ];
    let msvc = null;
    for (const r of vsRoots) {
      msvc = newestSubdir(r);
      if (msvc) break;
    }
    const kits = join(pf86, 'Windows Kits', '10');
    const kitIncDir = newestSubdir(join(kits, 'Include'));
    const kver = kitIncDir ? kitIncDir.split(/[\\/]/).pop() : null;
    const wgpuLib = join(ROOT, 'native', 'pkgs', 'threert_wgpu', 'vendor', 'wgpu-native', 'lib');

    if (msvc) extraPath.push(join(msvc, 'bin', 'Hostx64', 'x64'));
    if (kver) extraPath.push(join(kits, 'bin', kver, 'x64'));
    if (existsSync(wgpuLib)) extraPath.push(wgpuLib);

    if (msvc && kver) {
      env.INCLUDE = [
        join(msvc, 'include'),
        join(kits, 'Include', kver, 'ucrt'),
        join(kits, 'Include', kver, 'shared'),
        join(kits, 'Include', kver, 'um'),
        join(kits, 'Include', kver, 'winrt'),
        env.INCLUDE || '',
      ].filter(Boolean).join(';');
      env.LIB = [
        join(msvc, 'lib', 'x64'),
        join(kits, 'Lib', kver, 'ucrt', 'x64'),
        join(kits, 'Lib', kver, 'um', 'x64'),
        env.LIB || '',
      ].filter(Boolean).join(';');
    }
  }

  if (extraPath.length) {
    env.PATH = `${extraPath.join(sep)}${sep}${env.PATH || ''}`;
  }
  if (uncached) env.BLOOD_NO_VERDICT_CACHE = '1';
  return env;
}

const blood = findBloodBinary();
if (!blood) {
  console.error('Error: Blood compiler (`blood` / `~/.blood/bin/blood.exe`) not found.');
  process.exit(1);
}

const suites = [];
if (!filterSelected || wasmOnly) {
  suites.push({ name: 'wasm32', cwd: join(ROOT, 'tools', 'blood-wasm-poc'), native: false });
}
if (!filterSelected || physicsOnly) {
  suites.push({ name: 'physics-wasm32', cwd: join(ROOT, 'tools', 'blood-physics-wasm'), native: false });
}
if (!filterSelected || meshOnly) {
  suites.push({ name: 'mesh-wasm32', cwd: join(ROOT, 'tools', 'blood-mesh-wasm'), native: false });
}
if (!filterSelected || audioOnly) {
  suites.push({ name: 'audio-wasm32', cwd: join(ROOT, 'tools', 'blood-audio-wasm'), native: false });
}
if (!filterSelected || nativeOnly) {
  suites.push({ name: 'native', cwd: join(ROOT, 'native'), native: true });
}

let allOk = true;
for (const suite of suites) {
  const env = buildToolchainEnv(suite.native);
  console.log(`[fuzz:${suite.name}] blood test --seeds ${seeds} -k property:`);
  const res = spawnSync(blood, ['test', '--seeds', seeds, '-k', 'property:'], {
    cwd: suite.cwd,
    env,
    stdio: 'inherit',
  });
  if (res.error || res.status !== 0) {
    console.error(`[fuzz:${suite.name}] FAIL (${res.error?.message ?? `exit ${res.status}`})`);
    allOk = false;
    continue;
  }
  console.log(`[fuzz:${suite.name}] PASS`);

  if (runGuard) {
    const guardArgs = ['test', '--guard'];
    if (suite.name === 'wasm32') guardArgs.push('--skip-tag', 'tape');
    if (suite.name === 'native') {
      guardArgs.push('--skip-tag', 'property', '-k', 'threert_cull', '-k', 'threert_math', '-k', 'threert_rig', '-k', 'threert_scene', '-k', 'threert_nav', '-k', 'threert_assets', '-k', 'threert_atmosphere', '-k', 'threert_audio', '-k', 'abi:');
    }
    console.log(`[guard:${suite.name}] blood ${guardArgs.join(' ')}`);
    const g = spawnSync(blood, guardArgs, { cwd: suite.cwd, env, stdio: 'inherit' });
    if (g.error || g.status !== 0) {
      console.error(`[guard:${suite.name}] FAIL (${g.error?.message ?? `exit ${g.status}`})`);
      allOk = false;
    } else {
      console.log(`[guard:${suite.name}] PASS`);
    }
  }

  if (runAsan) {
    console.log(`[asan:${suite.name}] blood test --asan`);
    const a = spawnSync(blood, ['test', '--asan'], { cwd: suite.cwd, env, stdio: 'inherit' });
    if (a.error || a.status !== 0) {
      console.error(`[asan:${suite.name}] FAIL (${a.error?.message ?? `exit ${a.status}`})`);
      allOk = false;
    } else {
      console.log(`[asan:${suite.name}] PASS`);
    }
  }
}

if (!allOk) process.exit(1);
