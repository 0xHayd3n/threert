import { spawnSync } from 'node:child_process';
import { copyFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';

const mode = process.argv[2];
if (!['test', 'build'].includes(mode)) {
  console.error('Usage: node run-blood.mjs <test|build>');
  process.exit(2);
}

const cwd = import.meta.dirname;
function run(command, args) {
  const { error, status } = spawnSync(command, args, { cwd, stdio: 'inherit' });
  if (error) throw error;
  if (status !== 0) process.exit(status ?? 1);
}

if (process.platform === 'win32') {
  run('powershell', ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', join(cwd, 'build-wsl.ps1'), mode]);
} else if (mode === 'test') {
  run('blood', ['test']);
} else {
  const output = join(cwd, 'out', 'threert_blood_poc.wasm');
  mkdirSync(join(cwd, 'out'), { recursive: true });
  run('blood', ['build', 'threert_blood_poc', '--target', 'wasm32-unknown-unknown', '--emit', 'cdylib',
    '--release', '--opt', '3', '-o', output]);
  copyFileSync(output, join(cwd, '..', '..', 'wasm', 'threert_blood.wasm'));
}
