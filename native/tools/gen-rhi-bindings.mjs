#!/usr/bin/env node
// node native/tools/gen-rhi-bindings.mjs --check | --print | --write
// Generate the two marked regions and abi_tests.blood. Keep wrapper APIs and record defaults by hand.
import { existsSync, readFileSync, writeFileSync } from 'node:fs';

const root = new URL('../pkgs/threert_rhi/', import.meta.url);
const bloodFile = new URL('rhi.blood', root);
const testFile = new URL('abi_tests.blood', root);
const read = file => readFileSync(new URL(file, root), 'utf8').replaceAll('\r\n', '\n');
const uncomment = text => text.replace(/\/\*[\s\S]*?\*\/|\/\/[^\n]*/g, '');
const header = uncomment(read('cpp/rhi_api.h'));
const source = read('rhi.blood');
const mode = process.argv[2] ?? '--check';
if (process.argv.length > 3 || !['--check', '--print', '--write'].includes(mode)) {
  throw new Error('Usage: gen-rhi-bindings.mjs [--check | --print | --write]');
}

// Restrict parsing to the public header's C subset. Refuse new forms rather than
// silently omitting an export, guessing a pointer layout, or evaluating C as JS.
function insert(map, name, value) {
  if (map.has(name)) throw new Error(`Duplicate declaration: ${name}`);
  map.set(name, value);
}

const constants = new Map();
for (const [, name, expr] of header.matchAll(/^[ \t]*#\s*define\s+TR_RHI_(\w+)[ \t]+(.*)$/gm)) {
  const match = expr.trim().match(/^\(?(0x[\da-f]+|\d+)u?(?:\s*<<\s*(\d+)u?)?\)?$/i);
  if (!match) throw new Error(`Unsupported TR_RHI_${name} value: ${expr}`);
  const value = Number(match[1]) * 2 ** Number(match[2] ?? 0);
  if (!Number.isInteger(value) || value > 0xffff_ffff) throw new Error(`Not u32: ${name}`);
  // VFX kind is consumed directly by the float p1_kind lane in existing callers.
  const literal = name.startsWith('VFX_') ? `f32 = ${value}.0f32` : `u32 = ${value}u32`;
  insert(constants, name, `pub const ${name}: ${literal}`);
}

const aliases = {
  uint8_t: 'u8', uint32_t: 'u32', int32_t: 'i32', uint64_t: 'u64', float: 'f32',
  size_t: 'u64', // native RHI is 64-bit; preserve the existing mut out_len: u64
  TrRhiCaps: 'RhiCaps', TrRhiVertex: 'VertexGpu', TrRhiSkinnedVertex: 'SkinnedVertexGpu',
  TrRhiPbrVertex: 'PbrVertexGpu', TrRhiMeshMaterial: 'MeshMaterialGpu',
  TrRhiVfxInstance: 'VfxInstanceGpu', TrRhiSceneParams: 'SceneParamsGpu',
  TrRhiInstance: 'threert_scene.InstanceGpu', TrRhiPointLight: 'threert_scene.PointLightGpu',
};
const records = new Map();
for (const [, name, body] of header.matchAll(/typedef\s+struct\s+(TrRhi\w+)\s*\{([^{}]*)\}\s*\1\s*;/g)) {
  insert(records, name, body.trim());
}
function typeOf(c) {
  if (Object.hasOwn(aliases, c)) return aliases[c];
  if (records.has(c)) return c.slice('TrRhi'.length);
  throw new Error(`Unknown ABI type: ${c}`);
}

// Keep existing records (including public defaults and derives), but verify the
// ordered field types, names and array lengths against the very same schema.
const manual = uncomment(source.split('// BEGIN generated RHI bindings')[0]);
const scene = uncomment(read('../threert_scene/scene.blood'));
const structs = [];
// Take sizes from the header assertions, not from the Blood declarations.
// On x64 each scalar aligns to its width; arrays inherit element alignment.
const sizes = new Map();
for (const [, c, n] of header.matchAll(/TR_RHI_STATIC_ASSERT\(sizeof\((TrRhi\w+)\)\s*==\s*(\d+)u/g)) {
  insert(sizes, c, n);
}
const alignments = new Map([['float', 4], ['uint32_t', 4], ['int32_t', 4], ['uint64_t', 8], ['uint8_t', 1]]);
const checks = [];
for (const [c, body] of records) {
  const name = typeOf(c).split('.').at(-1);
  const alignment = body.match(/^TR_RHI_ALIGNAS\((\d+)\)\s*/);
  let align = Number(alignment?.[1] ?? 1);
  const fields = body.slice(alignment?.[0].length ?? 0).split(';').filter(s => s.trim()).map(field => {
    const match = field.trim().match(/^(\w+)\s+(\w+)(?:\[(\d+)\])?$/);
    if (!match) throw new Error(`Unsupported field in ${c}: ${field}`);
    const [, type, key, size] = match;
    if (!alignments.has(type)) throw new Error(`Unknown alignment for ${type} in ${c}`);
    align = Math.max(align, alignments.get(type));
    return `    pub ${key}: ${size ? `[${typeOf(type)}; ${size}]` : typeOf(type)}`;
  });
  alignments.set(c, align);
  if (!sizes.has(c)) throw new Error(`Missing sizeof assertion for ${c}`);
  checks.push(`    check_record<${typeOf(c)}>("${name}", ${sizes.get(c)}, ${align})`);
  const external = typeOf(c).startsWith('threert_scene.');
  const existing = (external ? scene : manual).match(new RegExp(`((?:@[^\\n]+\\n)*)pub struct ${name} \\{([^}]*)\\}`));
  if (external && !existing) throw new Error(`Missing scene record: ${name}`);
  if (existing) {
    const actual = existing[2].trim().replace(/\s*=.*$/gm, '').replace(/\s/g, '');
    if (alignment || !existing[1].includes('@repr(C, nopad)') || !/\babi\.C\b/.test(existing[1]) || !/\babi\.Hlsl\b/.test(existing[1])
        || actual !== fields.join('').replace(/\s/g, '')) {
      throw new Error(`Handwritten record ${name} no longer matches ${c}`);
    }
  } else {
    const attr = alignment ? `@align(${alignment[1]}) ` : '';
    structs.push(`${attr}@repr(C, nopad) @derive(Copy, abi.C, abi.Hlsl)\npub struct ${name} {\n${fields.join('\n')}\n}`);
  }
}

const isLength = arg => arg?.type === 'size_t' && !arg.pointer;
function parameters(symbol, list) {
  if (!list.trim() || list.trim() === 'void') return [];
  const args = list.split(',').map(part => {
    const match = part.trim().match(/^(const\s+)?(\w+)(?:\s*(\*)\s*|\s+)(\w+)(\[\d+\])?$/);
    if (!match) throw new Error(`Unsupported parameter in ${symbol}: ${part}`);
    const [, constant, type, pointer, key, array] = match;
    const name = ({ override_in: 'ov', override_out: 'ov_out' })[key] ?? key;
    return { constant, type, pointer: pointer || array, name };
  });
  const params = [];
  for (let i = 0; i < args.length; i++) {
    const { constant, type, pointer, name } = args[i];
    const next = args[i + 1];
    if (type === 'char' && pointer && constant) {
      params.push(`${name}: std.ffi.CStr`);
      continue;
    }
    const t = typeOf(type);
    if (!pointer) {
      params.push(`${name}: ${t}`);
    } else if (isLength(next) && !isLength(args[i + 2])) {
      // Blood [T] lowers to (T*, size_t). Two consecutive counts are the
      // blend/additive split, NOT the slice length: keep both explicit below.
      params.push(`${constant ? '' : 'mut '}${name}: [${t}]`);
      i++;
    } else if (!constant) {
      params.push(`mut ${name}: ${t}`);
    } else if (!records.has(type) || isLength(next) || (next?.type === 'uint32_t' && next.name.endsWith('count'))
               || ['prev_poses', 'prims', 'bones', 'layers'].includes(name)) {
      // @ptr suppresses the implicit size_t for C arrays with a u32 count,
      // a shared count, a fixed extent, or a count supplied in another record.
      params.push(`@ptr ${name}: [${t}]`);
    } else {
      params.push(`${name}: ${t}`); // borrowed C record -> const T*
    }
  }
  return params;
}

const functions = new Map();
for (const [, result, symbol, args] of header.matchAll(/^(\w+)\s+(tr_rhi_\w+)\s*\(([^();]*)\)\s*;/gm)) {
  const params = parameters(symbol, args);
  const start = `    fn ${symbol.slice('tr_rhi_'.length)}(`;
  const end = `)${result === 'void' ? '' : ` -> ${typeOf(result)}`} = "${symbol}"`;
  const line = start + params.join(', ') + end;
  insert(functions, symbol, line.length <= 120 ? line : `${start}\n        ${params.join(',\n        ')},\n    ${end}`);
}
for (const [name] of header.matchAll(/\btr_rhi_\w+(?=\s*\()/g)) {
  if (!functions.has(name)) throw new Error(`Unparsed export: ${name}`);
}
if (!functions.size || !constants.size || !records.size) throw new Error('Incomplete RHI header');

const notice = '// Generated from cpp/rhi_api.h by native/tools/gen-rhi-bindings.mjs --write.';
function replaceRegion(text, label, contents) {
  const start = `// BEGIN generated RHI ${label}`;
  const end = `// END generated RHI ${label}`;
  const a = text.indexOf(start), b = text.indexOf(end);
  if (a < 0 || b <= a || text.lastIndexOf(start) !== a || text.lastIndexOf(end) !== b) {
    throw new Error(`Missing or ambiguous generation markers for ${label}`);
  }
  return `${text.slice(0, a)}${start}\n${notice}\n${contents}\n${text.slice(b)}`;
}
const service = `/// Raw C ABI. Keep *_ref buffers live through the next render_scene_* call.
/// For @ptr arrays the caller must supply valid extents for all explicit/shared counts.
pub extern service RhiHost {
${[...functions.values()].join('\n')}
}`;
let output = replaceRegion(source, 'constants', [...constants.values()].join('\n'));
output = replaceRegion(output, 'bindings', [...structs, service].join('\n\n'));

const tests = `${notice}
namespace threert_rhi

priv fn check_record<T: abi.C + abi.Hlsl>(name: str, size: u64, align: u64) needs { std.test.Asserts } {
    assert std.mem.size_of<T>() == size
    assert std.mem.align_of<T>() == align
    let decl = abi.C.c_decl(Option<T>.None)
    assert decl.contains("sizeof(\${name}) == \${size},")
    assert decl.contains("_Alignof(\${name}) == \${align},")
    assert abi.Hlsl.hlsl_decl(Option<T>.None).contains("size=\${size} align=\${align}\\nstruct \${name} {")
}

test "abi: C and HLSL record layouts match rhi_api.h" {
${checks.join('\n')}
}
`;
if (mode === '--print') {
  process.stdout.write(output);
} else {
  if (mode === '--write' && output !== source) writeFileSync(bloodFile, output);
  const staleTests = !existsSync(testFile) || read('abi_tests.blood') !== tests;
  if (mode === '--write' && staleTests) writeFileSync(testFile, tests);
  const current = mode === '--write' ? output : source;
  const code = uncomment(current);
  const liveConstants = new Map();
  for (const [line, name] of code.matchAll(/^pub const (\w+):.*$/gm)) insert(liveConstants, name, line.trim());
  const liveFunctions = new Map();
  for (const [line, name] of code.matchAll(/\bfn\s+\w+\s*\([^()]*\)\s*(?:->\s*\w+\s*)?=\s*"(tr_rhi_\w+)"/g)) {
    insert(liveFunctions, name, line);
  }
  const normalize = text => text?.replace(/\s/g, '').replace(',)', ')');
  const drift = (expected, actual) => [...expected].filter(([key, text]) =>
    normalize(text) !== normalize(actual.get(key))).map(([key]) => key);
  const badConstants = drift(constants, liveConstants);
  const badFunctions = drift(functions, liveFunctions);
  const covered = functions.size - badFunctions.length;
  console.log(`RHI: ${covered}/${functions.size} tr_rhi_* bindings (${(covered * 100 / functions.size).toFixed(2)}%); ` +
    `${constants.size} constants, ${badConstants.length} drifted constants; ${records.size} ABI records.`);
  if (current !== output || (mode === '--check' && staleTests) || badConstants.length || badFunctions.length || liveFunctions.size !== functions.size) {
    if (badConstants.length) console.error('Missing or changed constants:', badConstants.join(', '));
    if (badFunctions.length) console.error('Missing or changed signatures:', badFunctions.join(', '));
    console.error('RHI bindings are stale. Run: node native/tools/gen-rhi-bindings.mjs --write');
    process.exitCode = 1;
  }
}
