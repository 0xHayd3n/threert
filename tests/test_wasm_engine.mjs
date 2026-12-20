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
