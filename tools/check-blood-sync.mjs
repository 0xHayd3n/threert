#!/usr/bin/env node
// Compare the duplicated algorithms, not platform namespaces or WASM forwarding shims.
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

// Fingerprint only the normalized edits, not either file. Shared changes are fine;
// even a one-line change within a platform specialization needs a fresh review.
const pairs = [
  ['atmosphere/atmosphere', 'atmosphere'],
  ['atmosphere/orbital', 'orbital'],
  ['nav/space_path', 'space_path'],
  ['nav/jps_theta', 'pathfind', {
    edt_2d_impl: ['b3420a022fa0df71', 'WASM uses vertical distance sweeps and a zero-copy row EDT'],
  }],
  ['nav/crowd_solver', 'land_crowd', {
    sim_cos_f32: ['b01ce5c1fa6947ec', 'native math helper'],
    sim_sin_f32: ['85401399e5dc565e', 'native math helper'],
    sim_exp_f32: ['ad6e4548434c4a7e', 'native math helper'],
    lc_add_orca_line: ['805838e654879562', 'WASM passes precomputed neighbor speed'],
    orca_batch_impl: ['3adc449e1f2c07c2', 'WASM computes speed at the call site'],
    lc_bin: ['66b6e770f0c2c850', 'WASM spatial bin helper'],
    land_crowd_step_impl: ['c219e6f3b104a2af', 'WASM caches speeds and filters neighbors with grid bitsets'],
  }],
];

function normalize(text) {
  const code = text.split('\n').map(line => line.replace(/\/\/.*/, '').trim().replace(/\s+/g, ' '))
    .filter(line => line && !/^namespace \w+;?$/.test(line)).join('\n');
  // Strip only a direct forwarding wrapper, including its *matching* symbol,
  // implementation and argument order. Never discard everything after @export.
  const forwarder = /^@export\("blood_(\w+)"\)\npub fn blood_\1\(([^()]*)\) -> i32 \{\n\1_impl\(([^()]*)\)\n\}$/gm;
  const args = s => s.split(',').map(p => p.split(':')[0].trim()).filter(Boolean).join(',');
  return code.replace(forwarder, (all, name, params, call) => args(params) === args(call) ? '' : all)
    .split('\n').filter(Boolean);
}

// Exact line LCS preserves order and multiplicity (unlike a Set intersection).
// Trace back the unmatched lines for review without hashing absolute offsets.
function compare(a, b) {
  const rows = Array.from({ length: a.length + 1 }, () => new Uint32Array(b.length + 1));
  for (let i = a.length - 1; i >= 0; --i) {
    for (let j = b.length - 1; j >= 0; --j) {
      rows[i][j] = a[i] === b[j] ? 1 + rows[i + 1][j + 1] : Math.max(rows[i + 1][j], rows[i][j + 1]);
    }
  }
  const edits = new Map();
  let owner = '<module>';
  function visit(lines, index, sign) {
    let k = index;
    while (lines[k]?.startsWith('@')) ++k;
    owner = lines[k]?.match(/^(?:pub |priv )?fn (\w+)/)?.[1] ?? owner;
    if (!sign) return;
    if (!edits.has(owner)) edits.set(owner, []);
    edits.get(owner).push(sign + lines[index]);
  }
  let i = 0, j = 0;
  while (i < a.length || j < b.length) {
    if (a[i] === b[j]) { visit(a, i++); ++j; }
    else if (j === b.length || (i < a.length && rows[i + 1][j] >= rows[i][j + 1])) visit(a, i++, '-');
    else visit(b, j++, '+');
  }
  return { matched: rows[0][0], edits };
}

export function checkBloodSync(read = file => readFileSync(new URL(`../${file}`, import.meta.url), 'utf8')) {
  const reports = [];
  for (const [pkg, module, approved = {}] of pairs) {
    const native = `native/pkgs/threert_${pkg}.blood`;
    const wasm = `tools/blood-wasm-poc/${module}.blood`;
    const a = normalize(read(native)), b = normalize(read(wasm));
    if (!a.length || !b.length) throw new Error(`Empty algorithm: ${native} or ${wasm}`);
    const { matched, edits } = compare(a, b);
    const percent = (200 * matched / (a.length + b.length)).toFixed(2);
    const intentional = [], drift = [];
    for (const [name, changes] of edits) {
      const digest = createHash('sha256').update(changes.join('\n')).digest('hex').slice(0, 16);
      const [expected, note] = approved[name] ?? [];
      if (digest === expected) intentional.push(`${name}: ${note}`);
      else drift.push(`${name} [${digest}] ${changes.length} edits: ${changes.slice(0, 3).join(' | ')}`);
    }
    reports.push({ native, wasm, percent, matched, nativeLines: a.length, wasmLines: b.length, intentional, drift });
  }
  return reports;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const results = checkBloodSync();
  console.log('Normalized line match = 2 × LCS / (native + WASM); excludes comments, blank lines, namespaces and export shims.');
  for (const r of results) {
    console.log(`${r.native} ↔ ${r.wasm}: ${r.percent}% (2 × ${r.matched} / (${r.nativeLines} + ${r.wasmLines}))`);
    for (const item of r.intentional) console.log(`  intentional: ${item}`);
    for (const item of r.drift) console.error(`  unexpected drift: ${item}`);
  }
  const failures = results.filter(r => r.drift.length).length;
  console.log(`${results.length} pairs checked; ${failures} with unexpected drift.`);
  if (failures) process.exitCode = 1;
}
