#!/usr/bin/env node
// Shared shim layout inspired by Jonathan Peris's Fletch v0.1.0-beta.18
// scripts/sync_shims.sh (MIT). Always sync from canonical source to package.
import { createHash } from 'node:crypto';
import { copyFileSync, mkdirSync, readFileSync, statSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../', import.meta.url));
const pairs = [
  ['native/c_shared/tr_spsc_audio.h', 'native/pkgs/threert_audio/c/tr_spsc_audio.h'],
];
const contracts = [
  'tr_platform_shim.h', 'tr_linux_platform.h', 'tr_macos_platform.h',
  'tr_android_platform.h', 'tr_spsc_audio.hpp',
].map(name => `native/c_shared/${name}`);

function digest(path) {
  return createHash('sha256').update(readFileSync(resolve(root, path))).digest('hex');
}

function sync(check) {
  const headers = new Set([...contracts, ...pairs.map(([source]) => source)]);
  const errors = [];
  for (const header of headers) {
    const info = statSync(resolve(root, header), { throwIfNoEntry: false });
    if (!info?.isFile() || !info.size) errors.push(`Missing or empty header: ${header}`);
  }

  let updated = 0;
  let unchanged = 0;
  for (const [source, mirror] of pairs) {
    const target = resolve(root, mirror);
    const exists = statSync(target, { throwIfNoEntry: false })?.isFile();
    if (!statSync(resolve(root, source), { throwIfNoEntry: false })?.isFile()) {
      if (!exists) errors.push(`Missing mirror: ${mirror}`);
      continue;
    }
    if (exists && digest(source) === digest(mirror)) {
      unchanged++;
    } else if (check) {
      errors.push(`${exists ? 'SHA-256 drift' : 'Missing mirror'}: ${mirror} (source: ${source})`);
    } else if (!errors.length) {
      mkdirSync(dirname(target), { recursive: true });
      copyFileSync(resolve(root, source), target);
      console.log(`Updated ${mirror}`);
      updated++;
    }
  }
  if (errors.length) {
    for (const error of errors) console.error(error);
    process.exitCode = 1;
    return;
  }
  console.log(`Shims: ${headers.size} headers present; ${check ? `${unchanged} mirror(s) in sync (SHA-256)` : `${updated} updated, ${unchanged} unchanged`}.`);
}

const args = process.argv.slice(2);
if (args.length > 1 || (args.length && args[0] !== '--check')) {
  console.error('Usage: node tools/sync-shims.mjs [--check]');
  process.exitCode = 1;
} else {
  sync(args[0] === '--check');
}
