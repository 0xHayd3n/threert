// Node 22+. Optional argument: alternate rattle_engine.wasm path. All fixtures are synthetic.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const bytes = readFileSync(process.argv[2] ?? new URL('../wasm/threert_engine.wasm', import.meta.url));
const { module, instance } = await WebAssembly.instantiate(bytes);
assert.deepEqual(WebAssembly.Module.imports(module), []);
const w = instance.exports;
assert.ok(w.memory instanceof WebAssembly.Memory);
assert.equal(w.rattle_alloc(0), 0);
assert.equal(w.rattle_obj_positions_ptr(), 0);
assert.equal(w.rattle_glb_prim_indices_len(0), 0);
console.log(`Node ${process.version}: ${bytes.length} WASM bytes, zero imports`);

// Reacquire memory.buffer after calls that may grow memory. Inputs can be freed
// before reading any output. Include unaligned subranges and exact length checks.
function parse(loader, data, offset = 0) {
  const size = offset + data.length, p = w.rattle_alloc(size);
  assert.ok(p && p % 4 === 0);
  new Uint8Array(w.memory.buffer, p + offset, data.length).set(data);
  assert.equal(loader(p + offset, data.length + 1), 0);
  const result = loader(p + offset, data.length);
  w.rattle_free(p, size);
  assert.equal(loader(p + offset, data.length), 0, 'released input');
  return result;
}

function array(prefix, Type, ...args) {
  const n = w[`${prefix}_len`](...args), ptr = w[`${prefix}_ptr`](...args);
  assert.ok(n > 0 && ptr > 0, `${prefix} missing`);
  const data = new Type(w.memory.buffer, ptr, n);
  if (Type === Float32Array) assert.ok(data.every(Number.isFinite), prefix);
  return data;
}

function geometry(...prim) {
  const prefix = prim.length ? 'rattle_glb_prim_' : 'rattle_obj_';
  const positions = array(prefix + 'positions', Float32Array, ...prim);
  const normals = array(prefix + 'normals', Float32Array, ...prim);
  const uvs = array(prefix + 'uvs', Float32Array, ...prim);
  const indices = array(prefix + 'indices', Uint32Array, ...prim);
  const vertices = positions.length / 3;
  assert.ok(Number.isInteger(vertices) && vertices > 0 && positions.some(x => x !== 0));
  assert.equal(normals.length, vertices * 3);
  assert.equal(uvs.length, vertices * 2);
  assert.equal(indices.length % 3, 0);
  assert.ok(indices.every(i => i < vertices));
  for (let i = 0; i < normals.length; i += 3) {
    assert.ok(Math.abs(Math.hypot(normals[i], normals[i+1], normals[i+2]) - 1) < 1e-4);
  }
  return { vertices, positions, uvs, indices };
}

// Keep multi-primitive, parent transform, material and indexed geometry coverage
// without relying on a game installation or a private asset cache.
function makeGlb(document, bin) {
  const json = JSON.stringify({asset:{version:'2.0'}, buffers:[{byteLength:bin.length}], ...document});
  const n = Math.ceil(json.length / 4) * 4;
  const header = new Uint32Array([0x46546c67, 2, 28 + n + bin.length, n, 0x4e4f534a]);
  const chunk = new Uint32Array([bin.length, 0x004e4942]);
  return Buffer.concat([Buffer.from(header.buffer), Buffer.from(json.padEnd(n)), Buffer.from(chunk.buffer), bin]);
}
const positions = Buffer.from(Float32Array.of(0,0,0, 1,0,0, 0,1,0).buffer);
const meshes = Array.from({length:17}, (_,i) => ({primitives:[{attributes:{POSITION:0}, indices:1, material:i}]}));
const nodes = meshes.map((_,mesh) => ({mesh}));
const glb = makeGlb({
  bufferViews:[{buffer:0,byteLength:36},{buffer:0,byteOffset:36,byteLength:12}],
  accessors:[{bufferView:0,componentType:5126,type:'VEC3',count:3},{bufferView:1,componentType:5125,type:'SCALAR',count:3}],
  meshes, nodes:[...nodes,{children:[9,10,11,12,13,14,15,16], translation:[.26,.94,0],
    rotation:[0,0,Math.sin(Math.PI/20),Math.cos(Math.PI/20)]}],
  materials:meshes.map((_,i) => ({pbrMetallicRoughness:{baseColorFactor:[i/16,.5,.75,1],roughnessFactor:.6,metallicFactor:.2},
    emissiveFactor:[.1,0,0]})),
}, Buffer.concat([positions, Buffer.from(Uint32Array.of(0,1,2).buffer)]));
const meta = JSON.parse(glb.toString('utf8', 20, 20 + glb.readUInt32LE(12)));
const count = parse(w.rattle_parse_glb, glb);
assert.equal(count, 17);
const out = w.rattle_alloc(64);
assert.ok(out);
let triangles = 0;
for (let i = 0; i < count; i++) {
  const { vertices, indices } = geometry(i);
  const p = meta.meshes[i].primitives[0];
  assert.equal(vertices, meta.accessors[p.attributes.POSITION].count);
  assert.equal(indices.length, meta.accessors[p.indices].count);
  triangles += indices.length / 3;
  const material = meta.materials[p.material], pbr = material.pbrMetallicRoughness;
  assert.equal(w.rattle_glb_prim_material_out(i, out), 1);
  const expected = [...pbr.baseColorFactor, pbr.roughnessFactor ?? 1, pbr.metallicFactor ?? 1,
    ...(material.emissiveFactor ?? [0, 0, 0]), 0, 0, 1];
  assert.deepEqual([...new Float32Array(w.memory.buffer, out, 12)], expected.map(Math.fround));
  assert.equal(w.rattle_glb_prim_matrix_out(i, out), 1);
  // The last eight mesh nodes inherit the pitch group's Z rotation and translation.
  const angle = i < 9 ? 0 : Math.PI / 10, c = Math.cos(angle), s = Math.sin(angle);
  const world = [c,s,0,0, -s,c,0,0, 0,0,1,0, i < 9 ? 0 : 0.26, i < 9 ? 0 : 0.94,0,1];
  assert.ok(new Float32Array(w.memory.buffer, out, 16).every((v, j) => Math.abs(v - world[j]) < 1e-6));
}
assert.equal(w.rattle_glb_prim_positions_ptr(count), 0);
assert.equal(w.rattle_glb_prim_matrix_out(count, out), 0);
assert.equal(w.rattle_glb_prim_material_out(0, out + 1), 0);
assert.equal(w.rattle_glb_prim_matrix_out(0, out + 4), 0);
assert.equal(w.rattle_glb_prim_matrix_out(0, w.rattle_glb_prim_positions_ptr(0)), 0);
console.log(`GLB: ${count} primitives, ${triangles} triangles, materials and world matrices OK`);

const obj = Buffer.from(Array.from({length:866}, (_,i) => {
  const a = i*4+1;
  return `v ${i} 0 0\nv ${i+1} 0 0\nv ${i+1} 1 0\nv ${i} 1 0\nf ${a} ${a+1} ${a+2} ${a+3}\n`;
}).join(''));
assert.equal(parse(w.rattle_parse_obj, obj, 1), 1);
assert.equal(geometry().indices.length, 1732 * 3);
assert.ok(w.rattle_glb_prim_positions_len(16) > 0, 'independent GLB slot');
assert.equal(parse(w.rattle_parse_obj, Buffer.from('f 1 2 3\n')), 0);
assert.equal(parse(w.rattle_parse_glb, glb.subarray(0, 64)), 0);
console.log('OBJ: 866 quads, 1732 triangles OK');

// This triangle has no indices, UVs, normals or material.
const triangleGlb = makeGlb({
  bufferViews: [{ buffer: 0, byteLength: 36 }],
  accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: 'VEC3' }],
  meshes: [{ primitives: [{ attributes: { POSITION: 0 } }] }],
}, positions);
assert.equal(parse(w.rattle_parse_glb, triangleGlb), 1);
const tri = geometry(0);
assert.deepEqual([...tri.indices], [0, 1, 2]);
assert.deepEqual([...tri.positions], [0,0,0, 1,0,0, 0,1,0]);
assert.ok(tri.uvs.every(x => x === 0));
assert.equal(w.rattle_glb_prim_material_out(0, out), 1);
assert.deepEqual([...new Float32Array(w.memory.buffer, out, 12)], [1,1,1,1,1,1,0,0,0,0,0,1]);
w.eaw_free(out, 64);
assert.equal(w.rattle_glb_prim_material_out(0, out), 0, 'released output');
console.log('Non-indexed GLB: generated indices, normals, UVs and default material OK');

assert.equal(w.rattle_gen_hull_textures(0), 0);
const length = w.rattle_gen_hull_textures(128);
assert.equal(length, 65536);
const maps = ['albedo', 'normal', 'orm'].map(name => {
  const ptr = w[`rattle_tex_${name}_ptr`]();
  assert.ok(ptr);
  const data = new Uint8Array(w.memory.buffer, ptr, length);
  let lo = 255, hi = 0;
  for (let i = 0; i < length; i += 4) {
    lo = Math.min(lo, data[i]); hi = Math.max(hi, data[i]);
    assert.equal(data[i + 3], 255);
  }
  assert.ok(hi - lo > 80, `${name} lacks pixel variation`);
  return ptr;
});
assert.equal(new Set(maps).size, 3);
console.log(`Hull: ${length} bytes per RGBA8 albedo/normal/ORM map, pixel variation OK`);

// p0..p3 followed by the expected vertex count in ABI kind order.
const shapes = [
  [1,2,3,0,24], [1,16,8,0,153], [2,2,3,2,12], [0.5,1,2,12,76], [1,2,12,1,51],
  [1,0.2,8,24,225], [0.5,2,4,12,130], [1,0.12,96,8,873], [1,2,0,0,540],
  [1,12,0,0,14], [0.4,1,12,2,39],
];
for (const [kind, [a,b,c,d,expected]] of shapes.entries()) {
  assert.equal(w.rattle_build_geometry(kind, a,b,c,d), expected, `kind ${kind}`);
  assert.equal(geometry().vertices, expected);
}
assert.equal(w.rattle_build_geometry(11, 1,1,1,1), 0);
console.log('Geometry: 11/11 kinds, vertex counts and indexed buffers OK');

assert.equal(w.rattle_build_skinned_walker_mesh(), 480);
const walker = geometry();
assert.equal(walker.indices.length, 240 * 3);
const joints = array('rattle_skin_indices', Uint16Array);
const weights = array('rattle_skin_weights', Float32Array);
assert.equal(joints.length, 4 * walker.vertices);
assert.equal(weights.length, joints.length);
assert.ok(joints.every(j => j < 6) && weights.every(v => v >= 0));
const bones = new Set();
for (let i = 0; i < weights.length; i += 4) {
  let sum = 0;
  for (let j = i; j < i + 4; j++) {
    sum += weights[j];
    if (weights[j]) bones.add(joints[j]);
  }
  assert.equal(sum, 1);
}
assert.equal(bones.size, 6);
function palette(time) {
  assert.equal(w.rattle_eval_walker_skeleton(time), 6);
  assert.equal(w.rattle_bone_palette_byte_len(), 384);
  const ptr = w.rattle_bone_palette_ptr();
  assert.ok(ptr);
  const data = new Float32Array(w.memory.buffer, ptr, 96).slice();
  assert.ok(data.every(Number.isFinite));
  for (let i = 15; i < data.length; i += 16) assert.equal(data[i], 1);
  return data;
}
const initial = palette(0), moved = palette(1.5);
assert.ok(initial.some((v, i) => Math.abs(v - moved[i]) > 0.1));
assert.deepEqual(palette(0), initial);
assert.equal(w.rattle_build_geometry(0, 1,1,1,0), 24);
assert.equal(w.rattle_skin_indices_len(), 0);
assert.equal(w.rattle_skin_weights_ptr(), 0);
console.log('Walker: 480 vertices, 4 u16 joints + 4 f32 weights/vertex, 6 animated bones, 384 bytes OK');

// One packed host allocation: 6 descriptors per column, 6 RGBA colors, 36 camera floats.
const p = w.eaw_alloc(336);
assert.ok(p);
new Uint32Array(w.memory.buffer, p, 18).set([3,6,9,12,15,18, 0,3,9,18,30,45, 0,3,9,18,30,45]);
new Float32Array(w.memory.buffer, p + 72, 30).fill(1);
assert.equal(w.eaw_init(240, 0, p, p+24, p+48, p+72, p+96, 6), 240);
assert.equal(w.eaw_total_ships(), 240);
const visible = w.eaw_step_frame(1.5, 16/9, 0.85, 0.5, 1600, p+192);
const draws = w.eaw_commands_count();
assert.ok(visible > 0 && visible <= 240 && draws > 0 && draws <= 6);
assert.equal(new Float32Array(w.memory.buffer, p+192, 36)[35], 1.5);
assert.equal(w.eaw_instances_byte_len(), visible * 96);
assert.equal(new Float32Array(w.memory.buffer, w.eaw_instances_ptr(), 24)[15], 1);
const commands = new Uint32Array(w.memory.buffer, w.eaw_commands_ptr(), draws * 5);
let instances = 0, total = 0;
for (let i = 0; i < commands.length; i += 5) {
  assert.equal(commands[i+4], instances);
  instances += commands[i+1];
  total += commands[i] / 3 * commands[i+1];
}
assert.equal(instances, visible);
assert.equal(w.eaw_visible_triangles(), total);
w.rattle_free(p, 336);
assert.equal(w.eaw_step_frame(1.5, 16/9, 0.85, 0.5, 1600, p+192), 0);
console.log(`Fleet: ${visible}/240 visible, ${draws} indirect draws, ${total} triangles OK`);

// Section 7: PMREM IBL & split-sum BRDF LUT.
const mips = w.rattle_gen_pmrem_ibl(32);
assert.ok(mips >= 4, `expected >= 4 PMREM mips, got ${mips}`);
for (let m = 0; m < mips; m++) {
  const sz = w.rattle_pmrem_mip_size(m);
  assert.ok(sz >= 4 && sz <= 32);
  for (let f = 0; f < 6; f++) {
    const ptr = w.rattle_pmrem_face_ptr(m, f);
    const len = w.rattle_pmrem_face_byte_len(m, f);
    assert.ok(ptr > 0 && len === sz * sz * 4);
  }
}
const lutBytes = w.rattle_gen_brdf_lut(32);
assert.equal(lutBytes, 32 * 32 * 4);
assert.ok(w.rattle_brdf_lut_ptr() > 0 && w.rattle_brdf_lut_byte_len() === lutBytes);
console.log(`PMREM: ${mips} mips + 32x32 BRDF LUT (${lutBytes} B) OK`);

// Section 8: STL, PLY, PNG encode, and full GLB loader.
const stlAscii = Buffer.from(
  'solid t\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid t\n'
);
assert.equal(parse(w.rattle_parse_stl, stlAscii), 1);
assert.equal(geometry().indices.length, 3);
const plyAscii = Buffer.from(
  'ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\n' +
  'element face 1\nproperty list uchar int vertex_indices\nend_header\n' +
  '0 0 0\n1 0 0\n1 1 0\n0 1 0\n4 0 1 2 3\n'
);
assert.equal(parse(w.rattle_parse_ply, plyAscii), 1);
assert.equal(geometry().indices.length, 6);
const fullCount = parse(w.rattle_parse_glb_full, glb);
assert.equal(fullCount, 17);
assert.equal(w.rattle_glb_image_count(), 0);
assert.equal(w.rattle_glb_prim_base_tex(0), -1);
assert.equal(w.rattle_glb_skin_count(), 0);
assert.equal(w.rattle_glb_anim_count(), 0);
const rgbaPtr = w.rattle_alloc(16);
new Uint8Array(w.memory.buffer, rgbaPtr, 16).set([255,0,0,255, 0,255,0,255, 0,0,255,255, 255,255,255,255]);
const pngLen = w.rattle_encode_png_rgba(rgbaPtr, 2, 2);
assert.ok(pngLen > 40 && w.rattle_png_out_len() === pngLen);
const pngSig = [...new Uint8Array(w.memory.buffer, w.rattle_png_out_ptr(), 8)];
assert.deepEqual(pngSig, [137, 80, 78, 71, 13, 10, 26, 10]);
w.rattle_free(rgbaPtr, 16);
console.log(`Formats: STL + PLY + full GLB (${fullCount} prims) + PNG encode (${pngLen} B) OK`);

// Section 9: Easing & OkLab lerp.
assert.equal(w.rattle_eval_easing(0, 0.5), 0.5);
assert.ok(Math.abs(w.rattle_eval_easing(6, 0.5) - 0.5) < 1e-6);
const rgbOut = w.rattle_alloc(12);
assert.equal(w.rattle_oklab_lerp_rgb(1, 0, 0, 0, 0, 1, 0.5, rgbOut), 1);
const rgb = [...new Float32Array(w.memory.buffer, rgbOut, 3)];
assert.ok(rgb.every(v => Number.isFinite(v) && v >= -0.05 && v <= 1.05));
w.rattle_free(rgbOut, 12);
console.log('Helpers: Easing + OkLab lerp OK');

// Section 11. Empty getters, atomic replacement, distinct slots and idempotent clear.
const atmo = ['atmo_transmittance','atmo_irradiance','atmo_scattering'];
const cloudMaps = ['shape','detail','curl','weather'];
const terrain = ['terrain_vertices','terrain_indices'];
function emptyOrbitalSlots() {
  for (const key of [...atmo,...terrain]) assert.equal(w[key+'_len'](),0,key);
  for (const key of [...atmo,...terrain,'sky_stars',...cloudMaps.map(n=>'clouds_'+n)]) assert.equal(w[key+'_ptr'](),0,key);
}
emptyOrbitalSlots();
assert.equal(w.test_atmosphere_clouds_sky(),1);
const dims = [32,8,9,4,4,8,8,3];
function bake() {
  assert.equal(w.atmo_generate_luts(...dims),1);
  return atmo.map((key,i) => {
    const halves = array(key,Uint16Array);
    assert.equal(halves.length,[32*8,9*4,4*8*8*3][i]*4);
    assert.ok(halves.every(v => v < 0x7c00) && halves.some(v => v > 0));
    if (i !== 2) assert.ok(halves.every((v,j) => j%4 !== 3 || v === 0x3c00));
    return halves.slice();
  });
}
const earth = bake(), signatures = new Set();
for (let id=0; id<6; id++) {
  assert.equal(w.atmo_set_planet_preset(id),1);
  const luts = bake();
  if (id === 0) assert.deepEqual(luts,earth);
  signatures.add(Buffer.from(luts[0].buffer).toString('base64'));
}
assert.equal(signatures.size,6);
assert.equal(w.atmo_set_planet_preset(6),0);
const oldTrans = w.atmo_transmittance_ptr();
for (let i=0; i<dims.length; i++) for (const bad of [0,0xffffffff]) {
  assert.equal(w.atmo_generate_luts(...dims.with(i,bad)),0);
}
assert.equal(w.atmo_generate_luts(16,4,8,4,512,512,512,512),0);
assert.equal(w.atmo_transmittance_ptr(),oldTrans);
const params = Float32Array.of(6360,6420,.005802,.013558,.0331,8,.003996,.003996,.003996,.00444,.00444,.00444,
  1.2,.8,.00065,.001881,.000085,25,15,.12,.14,.18,1.474,1.8504,1.91198);
const input = w.rattle_alloc(params.byteLength);
const upload = values => new Float32Array(w.memory.buffer,input,25).set(values);
upload(params);
assert.equal(w.atmo_set_custom_params(input,24),0);
assert.equal(w.atmo_set_custom_params(input,100),0,'input length is a float count');
assert.equal(w.atmo_set_custom_params(input+4,25),0);
assert.equal(w.atmo_set_custom_params(oldTrans,25),0);
assert.equal(w.atmo_set_custom_params(input,25),1);
for (const [index,bad] of [[0,0],[1,6300],[2,-1],[5,0],[12,0],[13,1],[14,NaN],[18,0],[20,1.1],[24,Infinity]]) {
  upload(params.with(index,bad));
  assert.equal(w.atmo_set_custom_params(input,25),0,`invalid parameter ${index}`);
}
w.rattle_free(input,params.byteLength);
assert.equal(w.atmo_set_custom_params(input,25),0);
assert.deepEqual(bake(),earth,'copied custom parameters survive release and failed setters');
const packed = w.rattle_alloc(101);
new Uint8Array(w.memory.buffer,packed+1,100).set(new Uint8Array(params.with(13,-.25).buffer));
assert.equal(w.atmo_set_custom_params(packed+1,25),1,'packed subrange');
w.rattle_free(packed,101);
const backward = bake();
assert.notDeepEqual(backward[1],earth[1]);
assert.equal(w.atmo_clear(),1);
assert.deepEqual(bake(),backward,'clear frees results but preserves parameters');

for (const name of cloudMaps) {
  const volume = name === 'shape' || name === 'detail', size = volume ? 8 : 16;
  const generate = w[`clouds_generate_${name}_${volume ? 3 : 2}d`], ptr = w[`clouds_${name}_ptr`];
  const n = 4*size**(volume ? 3 : 2);
  function sample(seed) {
    assert.equal(generate(size,seed,0,0),n);
    assert.ok(ptr());
    const bytes = new Uint8Array(w.memory.buffer,ptr(),n).slice();
    assert.ok(bytes.some((v,i) => i%4 === 0 && v !== bytes[0]));
    return bytes;
  }
  const first = sample(42);
  assert.deepEqual(sample(42),first);
  assert.notDeepEqual(sample(43),first);
  const previous = ptr();
  assert.equal(generate(7,0,0,0),0); assert.equal(generate(volume ? 129 : 4097,0,0,0),0);
  assert.equal(ptr(),previous);
}
assert.equal(w.clouds_generate_weather_2d(8,1,NaN,0),0);
assert.equal(w.clouds_generate_weather_2d(8,1,0,Infinity),0);
assert.equal(w.clouds_generate_weather_2d(8,1,2,-2),256);
assert.ok(new Uint8Array(w.memory.buffer,w.clouds_weather_ptr(),256).every((v,i) => i%4===0 ? v===255 : i%4!==1 || v===0));
assert.equal(w.sky_generate_stars(32,42),256);
const starPtr = w.sky_stars_ptr();
assert.ok(starPtr);
const stars = new Float32Array(w.memory.buffer,starPtr,256);
assert.ok(Math.abs(Math.hypot(...stars.slice(0,3))-1)<1e-5);
assert.equal(w.sky_generate_stars(0,0),0); assert.equal(w.sky_generate_stars(0xffffffff,0),0);
assert.equal(w.terrain_build_curved_grid(17,600,1000,20),289);
const grid = array('terrain_vertices',Float32Array), indices = array('terrain_indices',Uint32Array);
assert.equal(grid.length,289*8); assert.equal(grid[1],-220); assert.equal(grid[144*8+1],-20);
assert.equal(indices.length,16*16*6); assert.ok(indices.every(i => i<289));
for (const args of [[1,1,1,0],[341,1,1,0],[17,-1,1,0],[17,1,Infinity,0],[17,1,1,NaN]]) {
  assert.equal(w.terrain_build_curved_grid(...args),0);
}
assert.equal(w.atmo_clear(),1);
assert.ok(cloudMaps.every(n => w[`clouds_${n}_ptr`]()));
assert.equal(w.clouds_clear(),1);
assert.equal(w.sky_stars_ptr(),starPtr); assert.equal(w.terrain_vertices_len(),grid.length);
assert.equal(w.sky_terrain_clear(),1);
emptyOrbitalSlots();
assert.equal(w.atmo_clear(),1); assert.equal(w.clouds_clear(),1); assert.equal(w.sky_terrain_clear(),1);
console.log('Section 11: self-test, 6 presets + custom LUTs, 4 cloud maps, stars, terrain and ownership OK');

// Section 14: General-purpose SoA scene, SIMD frustum culling, and indirect draw packing.
{
  const sceneId = w.rattle_soa_create(16);
  assert.ok(sceneId >= 1);
  assert.equal(w.rattle_soa_create(2_000_000), 0);
  const root = w.rattle_soa_spawn(sceneId, 0xffffffff, 0, 0, 1.0);
  const child = w.rattle_soa_spawn(sceneId, root, 0, 0, 1.0);
  const far = w.rattle_soa_spawn(sceneId, 0xffffffff, 1, 0, 1.0);
  assert.deepEqual([root, child, far], [0, 1, 2]);
  assert.equal(w.rattle_soa_spawn(sceneId, 99, 0, 0, 1.0), -1, 'dead parent');
  assert.equal(w.rattle_soa_spawn(sceneId, 0xffffffff, 0, 0, -1.0), -1, 'negative radius');
  assert.equal(w.rattle_soa_set_parent(sceneId, root, child), 0, 'reject cycle');
  assert.equal(w.rattle_soa_set_transform(sceneId, root, 2, 0, -5, 0, 0, 0, 1, 1, 1, 1), 1);
  assert.equal(w.rattle_soa_set_transform(sceneId, child, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1), 1);
  assert.equal(w.rattle_soa_set_transform(sceneId, far, 0, 0, 50, 0, 0, 0, 1, 1, 1, 1), 1);
  assert.equal(w.rattle_soa_set_meta(sceneId, child, 1, 0, 0, 1.0, 0.25, 0.5, 0.75, 1.0), 1);
  const meshBuf = w.rattle_alloc(24);
  new Uint32Array(w.memory.buffer, meshBuf, 6).set([36, 0, 0, 12, 36, 24]);
  assert.equal(w.rattle_soa_set_meshes(sceneId, meshBuf, 2), 1);
  w.rattle_free(meshBuf, 24);
  // Box frustum: x in [-10,10], y in [-10,10], z in [-20,0].
  const planesBuf = w.rattle_alloc(96);
  new Float32Array(w.memory.buffer, planesBuf, 24).set([
    1,0,0,10, -1,0,0,10, 0,1,0,10, 0,-1,0,10, 0,0,1,20, 0,0,-1,0,
  ]);
  assert.equal(w.rattle_soa_update_and_cull(sceneId, planesBuf, 1), 2);
  assert.deepEqual([...new Uint32Array(w.memory.buffer, w.rattle_soa_visible_ptr(sceneId), w.rattle_soa_visible_len(sceneId))], [0, 1]);
  const worlds = new Float32Array(w.memory.buffer, w.rattle_soa_world_matrices_ptr(sceneId), w.rattle_soa_world_matrices_len(sceneId));
  assert.deepEqual([...worlds.subarray(16 + 12, 16 + 15)], [3, 0, -5], 'child inherits parent translation');
  assert.equal(w.rattle_soa_instances_byte_len(sceneId), 2 * 96);
  assert.equal(w.rattle_soa_commands_count(sceneId), 1);
  const cmd = new Uint32Array(w.memory.buffer, w.rattle_soa_commands_ptr(sceneId), 5);
  assert.deepEqual([...cmd], [36, 2, 0, 0, 0]);
  // Batch delta updates position + hides root; NaN delta is rejected atomically.
  const deltaBuf = w.rattle_alloc(72);
  const du = new Uint32Array(w.memory.buffer, deltaBuf, 18);
  const df = new Float32Array(w.memory.buffer, deltaBuf, 18);
  du[0] = root; df[1] = 2; df[2] = 1; df[3] = -5; du[8] = 2; // hide root (flags = has_vis=1, vis=0)
  du[9] = far; df[10] = 0; df[11] = 0; df[12] = -4; du[17] = 0; // move far into frustum
  assert.equal(w.rattle_soa_apply_deltas(sceneId, deltaBuf, 2), 3);
  df[1] = NaN;
  assert.equal(w.rattle_soa_apply_deltas(sceneId, deltaBuf, 1), -1);
  w.rattle_free(deltaBuf, 72);
  assert.equal(w.rattle_soa_update_and_cull(sceneId, planesBuf, 1), 2);
  assert.deepEqual([...new Uint32Array(w.memory.buffer, w.rattle_soa_visible_ptr(sceneId), w.rattle_soa_visible_len(sceneId))], [1, 2]);
  assert.equal(w.rattle_soa_commands_count(sceneId), 2);
  assert.equal(w.rattle_soa_despawn(sceneId, root), 1);
  assert.equal(w.rattle_soa_despawn(sceneId, root), 0);
  // Stateless SIMD sphere culling (7 spheres: 4-wide + 3 tail lanes, negative radius, NaN, overlap check).
  const cullBlock = w.rattle_alloc(96 + 7 * 16 + 7);
  const sphPtr = cullBlock + 96, maskPtr = sphPtr + 7 * 16;
  new Float32Array(w.memory.buffer, cullBlock, 24).set(new Float32Array(w.memory.buffer, planesBuf, 24));
  new Float32Array(w.memory.buffer, sphPtr, 28).set([
    0,0,-5,1,  0,0,50,1,  0,0,50,-1,  11.5,0,-5,2,  15,0,-5,1,  NaN,0,-5,1,  0,0,-19.5,1,
  ]);
  assert.equal(w.rattle_cull_spheres(cullBlock, sphPtr, 7, maskPtr), 4);
  assert.deepEqual([...new Uint8Array(w.memory.buffer, maskPtr, 7)], [1, 0, 1, 1, 0, 0, 1]);
  assert.equal(w.rattle_cull_spheres(cullBlock, sphPtr, 7, sphPtr), -1, 'overlapping input/output rejected');
  w.rattle_free(cullBlock, 96 + 7 * 16 + 7);
  w.rattle_free(planesBuf, 96);
  assert.equal(w.rattle_soa_destroy(sceneId), 1);
  assert.equal(w.rattle_soa_destroy(sceneId), 0);
  console.log('Section 14: SoA scene, indirect packing, deltas and SIMD sphere culling OK');
}

// Section 15: Batched skeletal hierarchy and compact skin palette evaluation.
{
  const initBuf = w.rattle_alloc(3 * 4 + 3 * 64);
  const parentsPtr = initBuf, localsPtr = initBuf + 12;
  // Reversed parent order (0 -> 1 -> 2 -> -1) to exercise out-of-order HierarchyRig resolution.
  new Int32Array(w.memory.buffer, parentsPtr, 3).set([1, 2, -1]);
  const locals = new Float32Array(w.memory.buffer, localsPtr, 48);
  for (let b = 0; b < 3; b++) {
    const o = b * 16;
    locals[o] = locals[o + 5] = locals[o + 10] = locals[o + 15] = 1;
    locals[o + 12] = b + 1;
  }
  const rigId = w.rattle_rig_create(parentsPtr, localsPtr, 0, 3);
  w.rattle_free(initBuf, 3 * 4 + 3 * 64);
  assert.ok(rigId >= 1);
  // At bind pose, skin matrices = identity; world translations = [6, 5, 3].
  let rw = new Float32Array(w.memory.buffer, w.rattle_rig_world_ptr(rigId), w.rattle_rig_world_len(rigId));
  assert.deepEqual([rw[12], rw[16 + 12], rw[32 + 12]], [6, 5, 3]);
  // Move root bone (index 2) by +4 in Y via TRS; all 3 bones shift by +4 in Y in skin space.
  const trsBuf = w.rattle_alloc(40);
  new Float32Array(w.memory.buffer, trsBuf, 10).set([3, 4, 0, 0, 0, 0, 1, 1, 1, 1]);
  assert.equal(w.rattle_rig_set_trs(rigId, trsBuf, 2, 1), 1);
  w.rattle_free(trsBuf, 40);
  assert.equal(w.rattle_rig_update(rigId), 3);
  const mapBuf = w.rattle_alloc(8 + 128);
  new Uint32Array(w.memory.buffer, mapBuf, 2).set([0, 2]);
  assert.equal(w.rattle_rig_pack_palette(rigId, mapBuf, 2, mapBuf + 8), 2);
  const packed = new Float32Array(w.memory.buffer, mapBuf + 8, 32);
  assert.deepEqual([packed[13], packed[16 + 13]], [4, 4]);
  assert.equal(w.rattle_rig_pack_palette(rigId, mapBuf, 2, 0), 2);
  const internal = new Float32Array(w.memory.buffer, w.rattle_rig_palette_ptr(rigId), w.rattle_rig_palette_len(rigId));
  assert.deepEqual([...internal], [...packed]);
  new Uint32Array(w.memory.buffer, mapBuf, 2).set([0, 99]);
  assert.equal(w.rattle_rig_pack_palette(rigId, mapBuf, 2, 0), 0, 'out-of-range bone rejected');
  w.rattle_free(mapBuf, 8 + 128);
  // Stateless batch skinning with explicit bindMatrix/bindMatrixInverse.
  const batchBuf = w.rattle_alloc(2 * 64 + 2 * 64 + 8 + 128 + 2 * 64);
  const wPtr = batchBuf, ibPtr = wPtr + 128, bmPtr = ibPtr + 128, bpPtr = bmPtr + 8, outPtr = bpPtr + 128;
  const f = new Float32Array(w.memory.buffer, wPtr, 64);
  for (let i = 0; i < 4; i++) f[i * 16] = f[i * 16 + 5] = f[i * 16 + 10] = f[i * 16 + 15] = 1;
  f[12] = 10; f[16 + 13] = 5; // world[0] = T(10,0,0), world[1] = T(0,5,0)
  f[32 + 12] = -2; f[48 + 13] = -1; // invBind[0] = T(-2,0,0), invBind[1] = T(0,-1,0)
  new Uint32Array(w.memory.buffer, bmPtr, 2).set([1, 0]);
  const bp = new Float32Array(w.memory.buffer, bpPtr, 32);
  bp[0] = bp[5] = bp[10] = bp[15] = bp[16] = bp[21] = bp[26] = bp[31] = 1;
  bp[12] = -1; bp[16 + 12] = 1; // bindInv = T(-1,0,0), bind = T(1,0,0)
  assert.equal(w.rattle_skin_eval_batch(wPtr, ibPtr, 2, bmPtr, 2, bpPtr, outPtr), 2);
  const out = new Float32Array(w.memory.buffer, outPtr, 32);
  assert.deepEqual([out[12], out[13], out[16 + 12], out[16 + 13]], [0, 4, 8, 0]);
  assert.equal(w.rattle_skin_eval_batch(wPtr, ibPtr, 2, bmPtr, 2, bpPtr, wPtr), 0, 'overlap rejected');
  w.rattle_free(batchBuf, 2 * 64 + 2 * 64 + 8 + 128 + 2 * 64);
  assert.equal(w.rattle_rig_destroy(rigId), 1);
  assert.equal(w.rattle_rig_destroy(rigId), 0);
  console.log('Section 15: Managed HierarchyRig, TRS updates and batched skinning OK');
}

// Section 14 (QBVH): 4-wide BVH raycast, batch raycast and box marquee overlap.
{
  const sceneId = w.rattle_soa_create(16);
  const a = w.rattle_soa_spawn(sceneId, 0xffffffff, 0, 0, 1.0);
  const b = w.rattle_soa_spawn(sceneId, 0xffffffff, 0, 0, 1.0);
  const hidden = w.rattle_soa_spawn(sceneId, 0xffffffff, 0, 0, 1.0);
  w.rattle_soa_set_transform(sceneId, a, 0, 0, -5, 0, 0, 0, 1, 1, 1, 1);
  w.rattle_soa_set_transform(sceneId, b, 0, 0, -12, 0, 0, 0, 1, 1, 1, 1);
  w.rattle_soa_set_transform(sceneId, hidden, 0, 0, -2, 0, 0, 0, 1, 1, 1, 1);
  w.rattle_soa_set_meta(sceneId, hidden, 0, 0, 0, 1.0, 1, 1, 1, 1);
  assert.equal(w.rattle_soa_qbvh_build(sceneId), 2);
  const tPtr = w.rattle_alloc(4);
  assert.equal(w.rattle_soa_qbvh_raycast(sceneId, 0, 0, 0, 0, 0, -1, tPtr), a);
  assert.ok(Math.abs(new Float32Array(w.memory.buffer, tPtr, 1)[0] - 4.0) < 1e-5);
  assert.equal(w.rattle_soa_qbvh_raycast(sceneId, 10, 0, 0, 0, 0, -1, tPtr), -1);
  assert.equal(new Float32Array(w.memory.buffer, tPtr, 1)[0], Infinity);
  assert.equal(w.rattle_soa_qbvh_raycast(sceneId, 0, 0, 0, 0, 0, 0, tPtr), -1, 'zero direction rejected');
  w.rattle_free(tPtr, 4);
  const batchPtr = w.rattle_alloc(3 * 24 + 3 * 4 + 3 * 4);
  const idsPtr = batchPtr + 72, distPtr = idsPtr + 12;
  new Float32Array(w.memory.buffer, batchPtr, 18).set([
    0,0,0, 0,0,-1,  0,0,-8, 0,0,-1,  5,5,0, 0,0,-1,
  ]);
  assert.equal(w.rattle_soa_qbvh_raycast_batch(sceneId, batchPtr, 3, idsPtr, distPtr), 2);
  assert.deepEqual([...new Int32Array(w.memory.buffer, idsPtr, 3)], [a, b, -1]);
  assert.deepEqual([...new Float32Array(w.memory.buffer, distPtr, 3)], [4, 3, Infinity]);
  assert.equal(w.rattle_soa_qbvh_raycast_batch(sceneId, batchPtr, 3, batchPtr, distPtr), -1, 'overlap rejected');
  w.rattle_free(batchPtr, 3 * 24 + 3 * 4 + 3 * 4);
  assert.equal(w.rattle_soa_qbvh_query_box(sceneId, -2, -2, -15, 2, 2, -3), 2);
  assert.deepEqual([...new Uint32Array(w.memory.buffer, w.rattle_soa_qbvh_hits_ptr(sceneId), w.rattle_soa_qbvh_hits_len(sceneId))].sort(), [a, b]);
  assert.equal(w.rattle_soa_qbvh_query_box(sceneId, -2, -2, -7, 2, 2, -3), 1);
  assert.deepEqual([...new Uint32Array(w.memory.buffer, w.rattle_soa_qbvh_hits_ptr(sceneId), 1)], [a]);
  assert.equal(w.rattle_soa_destroy(sceneId), 1);
  console.log('Section 14 (QBVH): build, raycast, batch raycast and box marquee OK');
}

// Section 16: Meshlet cluster + LOD builder & cut selector.
{
  const side = 17, verts = side * side;
  const pos = new Float32Array(verts * 3);
  const idx = [];
  for (let z = 0; z < side; z++) for (let x = 0; x < side; x++) {
    const i = z * side + x;
    pos[i * 3] = x; pos[i * 3 + 1] = 0; pos[i * 3 + 2] = z;
    if (x < side - 1 && z < side - 1) idx.push(i, i + side, i + 1, i + 1, i + side, i + side + 1);
  }
  const idxArr = Uint32Array.from(idx);
  const buf = w.rattle_alloc(pos.byteLength + idxArr.byteLength);
  new Float32Array(w.memory.buffer, buf, pos.length).set(pos);
  new Uint32Array(w.memory.buffer, buf + pos.byteLength, idxArr.length).set(idxArr);
  const count = w.rattle_meshlet_build(buf, pos.length, buf + pos.byteLength, idxArr.length, 32, 48);
  w.rattle_free(buf, pos.byteLength + idxArr.byteLength);
  assert.ok(count > 0 && w.rattle_meshlet_count() === count && w.rattle_meshlet_lod_count() >= 2);
  assert.equal(w.rattle_meshlet_headers_len(), count * 15);
  assert.ok(w.rattle_meshlet_vertices_len() > 0 && w.rattle_meshlet_triangles_len() > 0);
  const near = w.rattle_meshlet_select_cut(8, 5, 8, 500, 1, 1);
  const far = w.rattle_meshlet_select_cut(8, 10000, 8, 500, 1, 1);
  const back = w.rattle_meshlet_select_cut(8, -100, 8, 500, 1, 1);
  assert.ok(near > 0 && far > 0 && far < near && back === 0);
  assert.equal(w.rattle_meshlet_cut_len(), 0);
  assert.equal(w.rattle_meshlet_clear(), 1);
  assert.deepEqual([w.rattle_meshlet_count(), w.rattle_meshlet_headers_ptr(), w.rattle_meshlet_cut_ptr()], [0, 0, 0]);
  console.log(`Section 16 (Meshlets): ${count} meshlets, ${near}->${far} LOD cut, backface cull OK`);
}

// Section 17: XPBD tetrahedral soft-body solver.
{
  const sb = w.rattle_softbody_create_box(2, 1, 1, 1.0, 0, 0, 0, 1e-6, 0, 2.0);
  assert.ok(sb >= 1);
  assert.equal(w.rattle_softbody_positions_len(sb), 12 * 3);
  assert.equal(w.rattle_softbody_torn_tets_len(sb), 10);
  assert.ok(Math.abs(w.rattle_softbody_volume(sb) - 2.0) < 1e-4);
  assert.equal(w.rattle_softbody_set_params(sb, 0, -9.81, 0, 0, 0.35, 0.1, 4, 5), 1);
  // Pin vertex 0 and stretch vertex 11 past maxStretch to trigger tearing.
  const stateBuf = w.rattle_alloc(12 * 12 + 12 * 4);
  const pOut = new Float32Array(w.memory.buffer, w.rattle_softbody_positions_ptr(sb), 36).slice();
  pOut[11 * 3] += 5.0;
  new Float32Array(w.memory.buffer, stateBuf, 36).set(pOut);
  const masses = new Float32Array(12).fill(1);
  masses[0] = 0;
  new Float32Array(w.memory.buffer, stateBuf + 144, 12).set(masses);
  assert.equal(w.rattle_softbody_set_state(sb, stateBuf, 0, stateBuf + 144, 12), 1);
  w.rattle_free(stateBuf, 12 * 12 + 12 * 4);
  assert.equal(w.rattle_softbody_step(sb, 0.016), 1);
  const posAfter = new Float32Array(w.memory.buffer, w.rattle_softbody_positions_ptr(sb), 36);
  assert.deepEqual([...posAfter.subarray(0, 3)], [0, 0, 0], 'pinned vertex stays fixed');
  const tornTets = new Uint8Array(w.memory.buffer, w.rattle_softbody_torn_tets_ptr(sb), 10);
  assert.ok(tornTets.some(v => v === 1), 'stretched soft body tears');
  assert.equal(w.rattle_softbody_regrow(sb), 1);
  assert.ok(new Uint8Array(w.memory.buffer, w.rattle_softbody_torn_tets_ptr(sb), 10).every(v => v === 0));
  assert.equal(w.rattle_softbody_destroy(sb), 1);
  assert.equal(w.rattle_softbody_destroy(sb), 0);
  console.log('Section 17 (SoftBody): XPBD box, pinning, tearing and regrow OK');
}

// Section 18: NavMesh builder, A* + funnel pathfinding, and crowd steering.
{
  // L-shaped navmesh with duplicate seam vertex and disconnected island (matches navmesh.rt).
  const pos = Float32Array.of(
    0,0,0, 0,0,1, 2,0,0, 2,0,1, 3,0,0, 3,0,1, 2,0,3, 3,0,3,
    2,-0,1, 6,0,0, 6,0,1, 7,0,0,
  );
  const idx = Uint32Array.of(0,1,2, 2,1,3, 2,3,4, 4,3,5, 8,6,5, 5,6,7, 0,2,1, 9,10,11);
  const buf = w.rattle_alloc(pos.byteLength + idx.byteLength);
  new Float32Array(w.memory.buffer, buf, pos.length).set(pos);
  new Uint32Array(w.memory.buffer, buf + pos.byteLength, idx.length).set(idx);
  const navId = w.rattle_nav_build(buf, pos.length, buf + pos.byteLength, idx.length, 0.7);
  w.rattle_free(buf, pos.byteLength + idx.byteLength);
  assert.ok(navId >= 1 && w.rattle_nav_poly_count(navId) === 7);
  assert.equal(w.rattle_nav_find_nearest(navId, 0.25, 0, 0.5), 0);
  assert.equal(w.rattle_nav_find_path(navId, 0.25, 0, 0.5, 2.5, 0, 2.75), 3);
  const wp = new Float32Array(w.memory.buffer, w.rattle_nav_path_ptr(navId), w.rattle_nav_path_len(navId));
  assert.deepEqual([...wp.subarray(3, 6)], [2, 0, 1], 'funnel bends at L inner corner');
  assert.equal(w.rattle_nav_find_path(navId, 0.25, 0, 0.5, 6.1, 0, 0.2), 0, 'unreachable island');
  // Two head-on crowd agents pass without overlapping.
  const crowdBuf = w.rattle_alloc(2 * 44);
  new Float32Array(w.memory.buffer, crowdBuf, 22).set([
    -1,0,0, 0,0,0, 2,0,0, 0.25, 1.0,
     1,0,0, 0,0,0, -2,0,0, 0.25, 1.0,
  ]);
  for (let s = 0; s < 60; s++) {
    assert.equal(w.rattle_nav_step_crowd(0, crowdBuf, 2, 0.05), 2);
  }
  const agents = new Float32Array(w.memory.buffer, crowdBuf, 22);
  assert.ok(agents[0] > agents[11], 'head-on agents passed each other');
  w.rattle_free(crowdBuf, 2 * 44);
  assert.equal(w.rattle_nav_destroy(navId), 1);
  assert.equal(w.rattle_nav_destroy(navId), 0);
  console.log('Section 18 (NavMesh): weld, A* + funnel, and crowd avoidance OK');
}
