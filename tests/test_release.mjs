import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { readFile, readdir } from 'node:fs/promises';
import { join, relative } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import * as T from 'three-rattle';

const root = new URL('../', import.meta.url);
const manifest = JSON.parse(await readFile(new URL('package.json', root), 'utf8'));
const declarations = await readFile(new URL('types/index.d.ts', root), 'utf8');
const modules = {
  tsl: ['NodeMaterial', 84], splats: ['SplatSorter', 3], meshlet: ['MeshletBuilder', 3],
  nav: ['NavMesh', 3], animgraph: ['AnimStateMachine', 13], vfx: ['VfxGraph', 13], softbody: ['XpbdSolver', 2],
};

test('seven modular entry points expose the original implementations', async () => {
  for (const [path, [name, count]] of Object.entries(modules)) {
    const api = await import(`three-rattle/${path}`);
    assert.equal(Object.keys(api).length, count, path);
    for (const [key, value] of Object.entries(api)) assert.equal(value, T[key], `${path}.${key}`);
    const example = new api[name]();
    assert.ok(example instanceof T[name], path);
    example.dispose?.();
  }
  const material = T.compileNodeMaterial(new T.MeshBasicNodeMaterial({ colorNode: T.vec3(T.uv(), 1) }));
  assert.match(material.fragmentShader, /void main/);
  assert.match(material.wgsl, /@fragment/);
  material.dispose();
});

// The declarations use named values and explicit (re-)export lists. Types erase.
function declaredValues(source) {
  const names = new Set();
  for (const [, name] of source.matchAll(/^export\s+(?:declare\s+)?(?:class|function|const|let|var|enum)\s+(\w+)/gm)) {
    names.add(name);
  }
  for (const [, list] of source.matchAll(/^export\s*\{([^}]+)\}/gm)) {
    for (const spec of list.split(',')) {
      const entry = spec.trim();
      if (entry && !entry.startsWith('type ')) names.add(entry.split(/\s+as\s+/).at(-1));
    }
  }
  return [...names].sort();
}

test('every JS entry declares exactly its runtime values', async () => {
  const entries = Object.entries(manifest.exports).filter(([, entry]) => entry.import);
  assert.equal(entries.length, 48);
  for (const [path, entry] of entries) {
    const specifier = manifest.name + path.slice(1);
    assert.match(entry.types, /\.d\.ts$/, specifier);
    const source = await readFile(new URL(entry.types, root), 'utf8');
    assert.deepEqual(declaredValues(source), Object.keys(await import(specifier)).sort(), specifier);
  }
});

test('TypeScript value exports match all four ES module entry points in both directions', async () => {
  const expected = declaredValues(declarations);
  assert.equal(expected.length, 634);
  const literals = [...declarations.matchAll(/^export const (\w+): ('[^']*'|-?\d+);$/gm)];
  assert.equal(literals.length, 218);
  for (const [, name, literal] of literals) {
    assert.equal(T[name], literal.startsWith("'") ? literal.slice(1, -1) : Number(literal), name);
  }
  // Baseline: sorted Object.keys(three@0.169.0) joined with LF, no trailing LF.
  // Exclude only explicit additions so neither an omission nor a rename passes.
  const additions = new Set(`ALOLoader ASTC4x4Format BC1Format BC2Format BC3Format BC4Format BC5Format BC7Format
    BufferGeometryUtils ColorRamp CompactSkinPalette Depth24PlusFormat Depth24PlusStencil8Format Depth32FloatFormat
    Disposable DragControls ETC2Format EXRLoader Easing EffectComposer EqualStencilOp FlyControls FrameGraph GLTFLoader
    GLTFLoaderV2 InstancedSkinAtlas MapControls NotEqualStencilOp OBJLoader OrbitControls PLYLoader PingPongTarget
    PointerLockControls R16FFormat RG16FFormat RGBA16FFormat RGBA32FFormat RGBELoader RattleFramePrep RattleMatrixBatch RattleRig RattleSkinEvaluator RattleSoaScene
    RattleSpatialQuery RattleSphereCuller Reflector STLLoader ShaderFamilyRegistry TrackballControls TransformControls WebGL2Renderer
    WebGPURenderer WebXRManager attachAnimationClipHelpers buildCurvedTerrainGrid buildExtrudeGeometry cloneUniforms
    cloneUniformsGroups computeMorphedAttributes createAutoRenderer createWalker cullSpheresBatch decodeCompressedBlock
    encodePNG estimateBytesUsed evalSkinBatch float32ToFloat16Array generateAtmosphereLuts generateCloudVolumes
    generateStarCatalog geometryToJSON hullTextures initBloodEngine initRattleEngine interleaveAttributes mergeAttributes
    mergeGeometries mergeUniforms mergeVertices releaseSharedResources simple toCreasedNormals toTrianglesDrawMode`.split(/\s+/));
  const jsm = await import('../src/three_jsm_extras.mjs');
  assert.equal(Object.keys(jsm).length, 11);
  for (const source of [jsm, ...await Promise.all(Object.keys(modules).map(path => import(`three-rattle/${path}`)))]) {
    for (const name of Object.keys(source)) additions.add(name);
  }
  const core = expected.filter(name => !additions.has(name));
  assert.equal(T.REVISION, '169');
  assert.equal(core.length, 419);
  assert.equal(createHash('sha256').update(core.join('\n')).digest('hex'),
    '399cf26fe375d5a0c95c88e8752fe7bedd02513fa6e52e6ed8c18f637c88b1a1');
  for (const path of ['three-rattle', 'three-rattle/webgpu', 'three-rattle/webgl2', 'three-rattle/scene']) {
    const api = await import(path);
    assert.deepEqual(Object.keys(api).sort(), expected, `${path}: declaration mismatch`);
    for (const name of expected) assert.equal(api[name], T[name], `${path}: ${name}`);
  }
  // A shared omission from the facade and declarations must not hide a missing engine export.
  const scene = await import('../src/scene.impl.mjs');
  const shim = await import('../src/threejs_shim.impl.mjs');
  assert.deepEqual(Object.keys(shim).sort(), expected);
  for (const source of [scene, shim]) {
    for (const [name, value] of Object.entries(source)) assert.equal(T[name], value, `lost live binding: ${name}`);
  }
  assert.equal(T.DataTexture.length, 4, 'legacy constructor arity');
  const pixel = Uint8Array.of(1, 2, 3, 4);
  const legacy = new T.DataTexture(pixel, 1, 1, T.RGBAFormat);
  assert.equal(legacy.image.data, pixel);
  assert.equal(legacy.type, T.UnsignedByteType);
  assert.equal(T.WebGLRenderer, T.WebGL2Renderer);
  assert.ok(new T.WebGLRenderTarget(1, 1) instanceof T.RenderTarget);
  console.log(`419/419 r169 names, ${expected.length}/${expected.length} declared JS values, 4 matching imports`);
});

test('default module-relative WASM, exact ABI and real geometry / OBJ / PNG operations', async t => {
  const url = new URL(import.meta.resolve('three-rattle/wasm'));
  const bytes = await readFile(url);
  const module = await WebAssembly.compile(bytes);
  assert.deepEqual(WebAssembly.Module.imports(module), []);
  const abi = new Set(['memory']);
  for (const [, name] of declarations.matchAll(/\b((?:rattle|eaw|atmo|clouds|sky|terrain|test)_\w+)\(/g)) abi.add(name);
  assert.deepEqual(WebAssembly.Module.exports(module).map(e => e.name).sort(), [...abi].sort());
  const contract = await readFile(new URL('../src/ENGINE_WASM_ABI.md', import.meta.url), 'utf8');
  const [beforeRuntime, runtime] = contract.split('## 14.');
  assert.ok(runtime, 'missing Section 14');
  const [sec14, after14] = runtime.split('## 15.');
  assert.ok(after14, 'missing Section 15');
  const [sec15, after15] = after14.split('## 16.');
  assert.ok(after15, 'missing Section 16');
  const [sec16, after16] = after15.split('## 17.');
  assert.ok(after16, 'missing Section 17');
  const [sec17, sec18] = after16.split('## 18.');
  assert.ok(sec18, 'missing Section 18');
  const [beforeCrates, crates] = beforeRuntime.split('## 13.');
  assert.ok(crates, 'missing Section 13');
  for (const name of ['rattle_sort_splats', 'test_crates_a', 'test_crates_b']) assert.ok(crates.includes(name + '('), name);
  const [beforeHDR, hdr] = beforeCrates.split('## 12.');
  const [earlier, orbital] = beforeHDR.split('## 11.');
  const section = earlier.split('## 10.')[1];
  assert.ok(section, 'missing Section 10');
  assert.ok(orbital, 'missing Section 11');
  assert.ok(hdr, 'missing Section 12');
  const added = [...abi].filter(name => /^(?:atmo_|clouds_|sky_|terrain_|test_atmosphere)/.test(name));
  const rgbe = [...abi].filter(name => /^(?:rattle_(?:parse_)?rgbe_|test_v04_)/.test(name));
  const soa = [...abi].filter(name => /^(?:rattle_soa_|rattle_cull_spheres|rattle_mat4_mul_batch_simd)/.test(name));
  const rig = [...abi].filter(name => /^(?:rattle_rig_|rattle_skin_eval_batch)/.test(name));
  const meshlet = [...abi].filter(name => /^rattle_meshlet_/.test(name));
  const softbody = [...abi].filter(name => /^rattle_softbody_/.test(name));
  const nav = [...abi].filter(name => /^rattle_nav_/.test(name));
  assert.equal(added.length, 28);
  assert.equal(rgbe.length, 7);
  assert.equal(soa.length, 26);
  assert.equal(rig.length, 11);
  assert.equal(meshlet.length, 13);
  assert.equal(softbody.length, 16);
  assert.equal(nav.length, 10);
  assert.equal(WebAssembly.Module.exports(module).filter(e => e.kind === 'function').length, 207);
  for (const name of added) assert.ok(orbital.includes(name + '('), name);
  for (const name of rgbe) assert.ok(hdr.includes(name + '('), name);
  for (const name of soa) assert.ok(sec14.includes(name + '('), name);
  for (const name of rig) assert.ok(sec15.includes(name + '('), name);
  for (const name of meshlet) assert.ok(sec16.includes(name + '('), name);
  for (const name of softbody) assert.ok(sec17.includes(name + '('), name);
  for (const name of nav) assert.ok(sec18.includes(name + '('), name);
  for (const name of abi) {
    if (/^rattle_(?:alo_|parse_alo|decode_bc|bc_out_)/.test(name)) assert.ok(section.includes(name + '('), name);
  }
  console.log(`${bytes.length} bytes, 207 WASM function exports + memory, 0 imports`);
  // Node fetch has no file: support. Exercise the actual URL and streaming decoder without a server.
  t.mock.method(globalThis, 'fetch', async input => {
    assert.equal(String(input), url.href);
    return new Response(bytes, { headers: { 'Content-Type': 'application/wasm' } });
  });
  t.after(() => T.initRattleEngine(null));
  const engine = await T.initRattleEngine(undefined, { required: true });
  assert.ok(engine.memory instanceof WebAssembly.Memory);
  assert.equal(new T.BoxGeometry().index.count, 36);
  const group = new T.OBJLoader().parse('v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n');
  assert.equal(group.children[0].geometry.attributes.position.count, 3);
  const png = await T.encodePNG(Uint8Array.of(1, 2, 3, 255), 1, 1);
  assert.deepEqual([...png.slice(0, 8)], [137, 80, 78, 71, 13, 10, 26, 10]);
});

test('Section 13: Rattle crate self-tests and clipped, stable splat sorting', async () => {
  const { instance } = await WebAssembly.instantiate(await readFile(new URL(import.meta.resolve('three-rattle/wasm'))));
  const w = instance.exports;
  assert.equal(w.test_crates_a(), 1);
  assert.equal(w.test_crates_b(), 1);
  const xyz = Float32Array.of(0,0,-1, 0,0,-5, 0,0,1, 0,0,-5, 0,0,-6, 0,0,-2);
  const count = xyz.length / 3;
  const input = w.rattle_alloc(xyz.byteLength), output = w.rattle_alloc(count * 4);
  try {
    assert.ok(input && output);
    new Float32Array(w.memory.buffer, input, xyz.length).set(xyz);
    new Uint32Array(w.memory.buffer, output, count).fill(99);
    assert.equal(w.rattle_sort_splats(input, count, 0, 0, 1, 0, 1, 5, output), 4);
    assert.deepEqual([...new Uint32Array(w.memory.buffer, output, count)], [1, 3, 5, 0, 99, 99]);
    assert.equal(w.rattle_sort_splats(0, count, 0, 0, 1, 0, 1, 5, output), 0);
  } finally {
    if (input) w.rattle_free(input, xyz.byteLength);
    if (output) w.rattle_free(output, count * 4);
  }
});

test('Section 12: real RGBE decode, failure preserves the slot and owned output survives clear', async t => {
  const { instance } = await WebAssembly.instantiate(await readFile(new URL(import.meta.resolve('three-rattle/wasm'))));
  const w = await T.initRattleEngine(instance.exports, { required: true });
  t.after(() => T.initRattleEngine(null));
  assert.equal(w.test_v04_parity(), 1);
  const bytes = Buffer.concat([Buffer.from('#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 2\n'),
    Buffer.from([128, 64, 32, 130, 0, 0, 0, 0])]);
  const ptr = w.rattle_alloc(bytes.length);
  assert.ok(ptr);
  try {
    new Uint8Array(w.memory.buffer, ptr, bytes.length).set(bytes);
    assert.equal(w.rattle_parse_rgbe_hdr(ptr, bytes.length), 1);
    assert.equal(w.rattle_parse_rgbe_hdr(ptr, bytes.length - 1), 0);
  } finally { w.rattle_free(ptr, bytes.length); }
  assert.deepEqual([w.rattle_rgbe_width(), w.rattle_rgbe_height(), w.rattle_rgbe_data_len()], [2, 1, 8]);
  const pixels = new Float32Array(w.memory.buffer, w.rattle_rgbe_data_ptr(), 8).slice();
  assert.deepEqual([...pixels], [2, 1, .5, 1, 0, 0, 0, 1]);
  const result = new T.RGBELoader().setDataType(T.FloatType).parse(bytes);
  assert.equal(w.rattle_rgbe_clear(), 1);
  assert.deepEqual([w.rattle_rgbe_width(), w.rattle_rgbe_height(), w.rattle_rgbe_data_ptr(), w.rattle_rgbe_data_len()], [0,0,0,0]);
  w.memory.grow(1);
  assert.deepEqual(result.data, pixels);
});

test('public loaders, mixer, reflector, Web Audio and XR objects use shared scene classes', async t => {
  const glass = new T.MaterialLoader().parse({ type: 'MeshPhysicalMaterial', transmission: .7, ior: 1.4 });
  assert.ok(glass instanceof T.MeshPhysicalMaterial);
  assert.equal(glass.ior, 1.4);
  const scene = new T.ObjectLoader().parse({ object: { type: 'Scene', children: [{ type: 'Group', name: 'arm' }] } });
  assert.ok(scene instanceof T.Scene);
  const mixer = new T.AnimationMixer(scene);
  const clip = new T.AnimationClip('lift', 1, [new T.NumberKeyframeTrack('arm.position[y]', [0, 1], [0, 8])]);
  mixer.clipAction(clip).setLoop(T.LoopOnce, 1).play();
  mixer.update(.25);
  assert.equal(scene.children[0].position.y, 2);
  const model = await new T.GLTFLoader().parseAsync({ asset: { version: '2.0' }, nodes: [{ name: 'root' }] });
  assert.equal(model.scene.children[0].name, 'root');
  const mirror = new T.Reflector(new T.BufferGeometry(), { textureWidth: 8, textureHeight: 4 });
  assert.equal(mirror.getRenderTarget().width, 8);
  mirror.dispose();
  const gain = () => ({ gain: { value: 1 }, connect() {}, disconnect() {} });
  t.mock.method(T.AudioContext, 'getContext', () => ({ createGain: gain, destination: {}, currentTime: 0 }));
  assert.equal(new T.Audio(new T.AudioListener()).setVolume(.25).getVolume(), .25);
  const renderer = new T.WebGPURenderer({ canvas: { width: 2, height: 2 } });
  assert.ok(renderer.xr instanceof T.WebXRManager);
  assert.ok(renderer.xr.getController(0) instanceof T.Group);
  renderer.dispose();
});

test('release files including binary contain no local path markers', async () => {
  // Include the native bootstrap inputs even though npm doesn't ship the workspace.
  const files = ['package.json', 'native/deps.json', 'native/bootstrap-deps.ps1', 'native/build-rhi.ps1',
    'native/README.md', 'benchmarks/native-rhi-results.json'];
  for (const entry of [...manifest.files, 'native/patches/', 'benchmarks/native/']) {
    if (entry.startsWith('!')) continue;
    if (!entry.endsWith('/')) { files.push(entry); continue; }
    const contents = await readdir(new URL(entry, root), { recursive: true, withFileTypes: true });
    for (const file of contents) {
      if (file.isFile()) files.push(relative(fileURLToPath(root), join(file.parentPath, file.name)).replaceAll('\\', '/'));
    }
  }
  const paths = /(?<![a-z])[a-z]:[\\/]|[\\/](?:Users|home|tmp|mnt|\.t3|SteamLibrary)[\\/]|file:\/\//i;
  for (const file of files) {
    if (manifest.files.includes('!' + file)) continue;
    const bytes = await readFile(new URL(file, root));
    assert.equal(paths.test(bytes.toString('latin1')), false, file);
  }
});

test('native telemetry records verified frames and distinguishes GPU, submit and wall time', async () => {
  const { benchmarks: b } = JSON.parse(await readFile(new URL('benchmarks/native-rhi-results.json', root), 'utf8'));
  for (const name of ['instanced_25k_720p', 'megascale_65k_1080p', 'megascale_65k_1440p']) {
    const r = b[name];
    assert.equal(r.path, 'hidden_hwnd_free_frame');
    assert.equal(r.verifiedFrames, 60);
    assert.equal(r.gpuSamples, 4);
    assert.equal(r.lastGpuFrame, 75);
    assert.equal(r.poseInterpActive, 1);
    assert.ok(r.draws > 0 && r.gpu_ms > 0 && r.cpu_submit_ms > 0 && r.wall_ms > 0);
    assert.ok(Math.abs(1000 / r.fps - r.wall_ms) < 0.001);
  }
  for (const name of ['dx12_1440p_ultra_rt', 'vulkan_1440p_ultra_rt']) {
    assert.equal(b[name].rtActive, 1);
    assert.equal(b[name].verifiedFrames, 40);
    assert.ok(b[name].gpu_ms > 0 && b[name].wall_ms > 0);
  }
  for (const r of [b.gpu_sdf_64, b.gpu_sdf_128]) {
    assert.equal(r.watertight, 1);
    assert.equal(r.skinned, 1);
    assert.ok(r.vertices > 0 && r.triangles > 0 && r.wall_ms >= r.gpu_ms && r.gpu_ms > 0);
  }
  for (const r of [b.gpu_bc7_1k, b.gpu_skin_ik_1024, b.gpu_vt_flora_1440p.vtBake]) {
    assert.ok(r.cpu_submit_ms > 0 && !('gpu_ms' in r));
  }
});

test('Section 11 package helpers use the same engine, own their results and release all slots', async t => {
  const bytes = await readFile(new URL(import.meta.resolve('three-rattle/wasm')));
  const { instance } = await WebAssembly.instantiate(bytes);
  const w = await T.initRattleEngine(instance.exports, { required: true });
  t.after(() => T.initRattleEngine(null));
  assert.equal(w.test_atmosphere_clouds_sky(), 1);
  const sky = T.generateAtmosphereLuts({ planetId: 3, transW: 32, transH: 8, irrW: 9, irrH: 4,
    rSlices: 4, muH: 8, muSW: 8, nuSlices: 3 });
  const clouds = T.generateCloudVolumes({ shapeSize: 8, detailSize: 8, curlSize: 16, weatherSize: 16 });
  const stars = T.generateStarCatalog(32, 42);
  const terrain = T.buildCurvedTerrainGrid(3, 600, 1000, 20);
  assert.deepEqual([w.atmo_scattering_ptr(), w.clouds_shape_ptr(), w.sky_stars_ptr(), w.terrain_indices_len()], [0,0,0,0]);
  w.memory.grow(1);
  assert.ok(sky.scattering instanceof T.Data3DTexture);
  assert.equal(sky.scattering.type, T.HalfFloatType);
  assert.equal(sky.raw.scattering.length, 24 * 8 * 4 * 4);
  assert.equal(clouds.shape.type, T.UnsignedByteType);
  assert.equal(clouds.shape.data.length, 2048);
  assert.equal(stars.length, 256);
  assert.equal(terrain.vertices[4 * 8 + 1], -20);
  assert.equal(terrain.indices.length, 24);
});

// Synthetic, little-endian ALO chunks: a single rigidly skinned triangle and no external assets.
function triangleALO() {
  function words(...values) {
    const bytes = Buffer.alloc(4 * values.length);
    values.forEach((v, i) => bytes.writeUInt32LE(v, 4 * i));
    return bytes;
  }
  function chunk(id, ...parts) {
    const body = Buffer.concat(parts);
    return Buffer.concat([words(id, body.length), body]);
  }
  const vertices = Buffer.alloc(3 * 128);
  vertices.writeFloatLE(1, 128);
  vertices.writeFloatLE(1, 256 + 4);
  for (let i = 0; i < 3; i++) vertices.writeFloatLE(1, i * 128 + 20);
  const mesh = [chunk(0x401, Buffer.from('triangle\0')), chunk(0x402, Buffer.alloc(40))];
  const shader = chunk(0x10100, chunk(0x10101, Buffer.from('Skin.FXO\0')));
  const geometry = chunk(0x10000, chunk(0x10001, words(3, 1)), chunk(0x10002, Buffer.from('RSkin\0')),
    chunk(0x10005, vertices), chunk(0x10004, Buffer.from([0, 0, 1, 0, 2, 0])), chunk(0x10006, words(0)));
  return { triangle: chunk(0x400, ...mesh, shader, geometry), empty: chunk(0x400, ...mesh) };
}

test('Section 10: real ALO views, zero-submesh success and owned BC/RGTC pixels', async t => {
  const bytes = await readFile(new URL(import.meta.resolve('three-rattle/wasm')));
  const { instance } = await WebAssembly.instantiate(bytes);
  const w = await T.initRattleEngine(instance.exports, { required: true });
  t.after(() => T.initRattleEngine(null));
  const loader = new T.ALOLoader(), { triangle, empty } = triangleALO();
  const model = loader.parse(triangle), [sub] = model.submeshes;
  assert.deepEqual([model.boneCount, model.meshCount, model.proxyCount, model.submeshes.length], [0, 1, 0, 1]);
  assert.equal(sub.shaderName, 'skin.fx');
  assert.equal(sub.boneIndex, -1);
  assert.equal(w.rattle_alo_submesh_bone_index(1), -1);
  assert.equal(w.rattle_alo_sub_positions_len(1), 0);
  assert.throws(() => loader.parse(triangle.subarray(0, -1)), /rejected asset/);
  assert.equal(w.rattle_alo_submesh_count(), 1);
  const red = [0, 248, 0, 0, 0, 0, 0, 0], channel = n => [n, 0, 0, 0, 0, 0, 0, 0];
  const first = T.decodeCompressedBlock(T.BC1Format, Uint8Array.from(red), 1, 1);
  assert.deepEqual([...T.decodeCompressedBlock(3, Uint8Array.from([...channel(97), ...red]), 1, 1)], [255, 0, 0, 97]);
  assert.deepEqual([...T.decodeCompressedBlock('BC4', Uint8Array.from(channel(73)), 3, 1)], [73, 73, 73]);
  assert.deepEqual([...T.decodeCompressedBlock(T.BC5Format, Uint8Array.from([...channel(8), ...channel(9)]), 1, 2)], [8, 9, 8, 9]);
  assert.throws(() => T.decodeCompressedBlock(1, new Uint8Array(7), 4, 4), RangeError);
  assert.throws(() => T.decodeCompressedBlock(T.BC7Format, new Uint8Array(16), 4, 4), /No WASM decoder/);
  assert.equal(w.rattle_alo_sub_positions_len(0), 9);
  assert.equal(loader.parse(empty).submeshes.length, 0);
  assert.equal(w.rattle_bc_out_len(), 4);
  w.memory.grow(1);
  assert.deepEqual([...first], [255, 0, 0, 255]);
  assert.deepEqual([...sub.geometry.attributes.position.array], [0,0,0, 1,0,0, 0,1,0]);
  assert.deepEqual([...sub.geometry.index.array], [0, 1, 2]);
  assert.equal(sub.geometry.attributes.normal.count, 3);
  assert.equal(sub.geometry.attributes.uv.count, 3);
  assert.deepEqual(sub.skinIndices, new Uint16Array(12));
  assert.deepEqual(sub.skinWeights, Float32Array.of(1,0,0,0, 1,0,0,0, 1,0,0,0));
  assert.deepEqual(sub.boneMap, Uint32Array.of(0));
});

test('package geometry adapters: winding, subdivision, boundary and crease extraction', () => {
  const disk = new T.CircleGeometry(2, 8);
  assert.equal(disk.index.count, 24);
  assert.equal(disk.attributes.normal.array[2], 1);
  for (const [Shape, faces] of [[T.TetrahedronGeometry, 4], [T.OctahedronGeometry, 8]]) {
    for (const detail of [0, 1, 2]) {
      const {position, normal} = new Shape(2, detail).attributes;
      assert.equal(position.count, 3 * faces * (detail + 1) ** 2);
      for (let i = 0; i < position.count; ++i) {
        const p = new T.Vector3().fromArray(position.array, i * 3);
        assert.ok(Math.abs(p.length() - 2) < 1e-6);
        assert.ok(p.dot(new T.Vector3().fromArray(normal.array, i * 3)) > 0);
      }
    }
  }
  assert.equal(new T.EdgesGeometry(new T.BoxGeometry()).attributes.position.count, 24);
  assert.equal(new T.EdgesGeometry(new T.PlaneGeometry()).attributes.position.count, 8);
  assert.equal(new T.EdgesGeometry(new T.BoxGeometry(), 100).attributes.position.count, 0);
});

test('mixer repeats and reverses a bound clip, then stops sampling', () => {
  const group = new T.Group(), mixer = new T.AnimationMixer(group);
  const clip = new T.AnimationClip('rise', -1, [new T.NumberKeyframeTrack('.position[y]', [0, 1], [0, 1])]);
  const action = mixer.clipAction(clip).play();
  assert.equal(action, mixer.clipAction(clip));
  mixer.update(1.25);
  assert.equal(group.position.y, 0.25);
  action.timeScale = -1;
  mixer.update(0.5);
  assert.equal(group.position.y, 0.75);
  mixer.stopAllAction().update(1);
  assert.equal(group.position.y, 0, 'stopping restores the original binding');
  assert.equal(action.isRunning(), false);
});

test('auto factory initializes the renderer and resize/dispose respect the canvas', async t => {
  const canvas = { width: 64, height: 64, style: {} };
  // No GPU in Node. Only substitute device acquisition, not the factory or lifecycle methods.
  const init = t.mock.method(T.WebGPURenderer.prototype, 'init', async function () { return this; });
  const renderer = await T.createAutoRenderer({ canvas, alpha: true });
  assert.equal(init.mock.callCount(), 1);
  assert.equal(renderer.alpha, true);
  assert.equal(renderer.info.render.frame, 0);
  const family = T.simple({ name: 'flat', vert: 'v', frag: 'f' });
  renderer.registerShaderFamily(family).registerShaderFamily('other', { wgsl: 'module' });
  const shader = new T.ShaderMaterial({ vertexShader: 'v', fragmentShader: 'f' });
  assert.equal(renderer.shaderFamilies.match(shader).name, 'flat');
  assert.deepEqual(renderer.shaderFamilies.list(), ['flat', 'other']);
  const target = new T.WebGLRenderTarget(8, 8);
  renderer.setRenderTarget(target).setClearColor(0, 0);
  assert.equal(renderer.getRenderTarget(), target);
  renderer.setRenderTarget(null);
  target.dispose(); shader.dispose();
  renderer.setPixelRatio(2);
  renderer.setSize(20, 30);
  assert.deepEqual([canvas.width, canvas.height], [40, 60]);
  const unsubscribe = renderer.onContextLost(() => assert.fail('unexpected context loss'));
  unsubscribe();
  renderer.dispose(); renderer.dispose();
  assert.equal(renderer.isDisposed, true);
});

const serverURL = new URL('../examples/standalone/serve.mjs', import.meta.url);
test('packaged demo serves only its example, runtime and import-free WASM', { skip: !existsSync(serverURL) }, async t => {
  const { startServer } = await import(serverURL);
  const { server, url } = await startServer();
  t.after(() => new Promise(resolve => server.close(resolve)));
  const page = await fetch(url);
  assert.ok(page.ok);
  const html = await page.text();
  assert.match(html, /standalone_demo\.mjs/);
  assert.ok(html.includes(`v${manifest.version}`));
  const script = await fetch(new URL('standalone_demo.mjs', url));
  assert.match(await script.text(), /\.\.\/\.\.\/src\/threejs_shim\.mjs/);
  for (const file of await readdir(new URL('../src/', import.meta.url))) {
    if (!file.endsWith('.mjs')) continue;
    const res = await fetch(new URL(`src/${file}`, url), { method: 'HEAD' });
    assert.equal(res.status, 200, file);
    assert.match(res.headers.get('content-type'), /javascript/);
  }
  const wasm = await fetch(new URL('wasm/threert_engine.wasm', url));
  assert.deepEqual(WebAssembly.Module.imports(await WebAssembly.compileStreaming(wasm)), []);
  assert.equal((await fetch(new URL('package.json', url))).status, 404);
});
