// Use fixtures for legacy builds and the compiled engine for Section 11.
import { readFile } from 'node:fs/promises';
import { test, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import * as T from '../src/threejs_shim.mjs';

afterEach(() => T.initRattleEngine(null));
const triangle = [0,0,0,1,0,0,0,1,0];
function fixture() {
  const memory = new WebAssembly.Memory({initial:1});
  const w = {memory,rattle_alloc:() => 16384,rattle_free:() => {},rattle_glb_prim_material_out(i,p) {
    new Float32Array(memory.buffer,p,12).set([1,1,1,1,.5,.2,0,0,0,0,0,0]);
  }};
  new Float32Array(memory.buffer,64,9).set(triangle);
  for (const name of ['positions','indices','uvs','normals']) for (const prefix of ['rattle_glb_prim_','rattle_obj_']) {
    w[`${prefix}${name}_len`] = () => name === 'positions' ? 9 : 0;
    w[`${prefix}${name}_ptr`] = () => 64;
  }
  return w;
}

test('standalone PMREM, BRDF, easing and perceptual color interpolation',() => {
  const data = new T.PMREMGenerator().generate();
  assert.deepEqual(data.levels.map(l => l.size),[32,16,8,4,2,1]);
  for (const l of data.levels) assert.ok(l.faces.length === 6 && l.faces.every(face => face.length === l.size*l.size*4));
  assert.ok(data.lut[0] !== data.lut[31*4]); assert.ok(data.lut[1] > 0);
  assert.equal(T.Easing.quadInOut(.25),.125);
  const c = new T.ColorRamp([0xff0000,0x0000ff]).sample(.5);
  assert.ok(Math.abs(c.r-.263734) < .00001 && Math.abs(c.g-.086572) < .00001 && Math.abs(c.b-.362824) < .00001);
});

test('sections 7 and 9 use attached exports, preserving bytes across growth',async () => {
  const w = fixture(); let faces = 0;
  await T.initRattleEngine(Object.assign(w,{
    rattle_gen_pmrem_ibl:size => { assert.equal(size,32); return 6; },rattle_pmrem_mip_size:m => 32>>m,
    rattle_pmrem_face_ptr(m,i) { new Uint8Array(w.memory.buffer,256,4*(32>>m)**2).fill(10*m+i); faces++; return 256; },
    rattle_pmrem_face_byte_len:m => 4*(32>>m)**2,
    rattle_gen_brdf_lut() { w.memory.grow(1); new Uint8Array(w.memory.buffer,256,4096).fill(29); return 4096; },
    rattle_brdf_lut_ptr:() => 256,rattle_brdf_lut_byte_len:() => 4096,
    rattle_eval_easing:(kind,t) => kind+t,
    rattle_oklab_lerp_rgb(r,g,b,r1,g1,b1,t,p) { new Float32Array(w.memory.buffer,p,3).set([r,b1,t]); return 1; }
  }));
  const data = new T.PMREMGenerator().generate();
  assert.ok(faces >= 36); assert.equal(data.levels[3].faces[2][0],32); assert.equal(data.lut[0],29);
  assert.equal(T.Easing.sineInOut(.5),3.5); assert.deepEqual(T.ColorRamp.lerp(0xff0000,0x0000ff,.5).toArray(),[1,1,.5]);
});

test('STL/PLY binary and ASCII fallbacks; attached parsers take priority',async () => {
  const w = await T.initRattleEngine(fixture()), stl = new T.STLLoader(), ply = new T.PLYLoader();
  const binary = new ArrayBuffer(134); new DataView(binary).setUint32(80,1,true);
  new Float32Array(binary,96,9).set(triangle);
  const header = format => `ply\nformat ${format} 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n`;
  const binaryPly = Buffer.concat([Buffer.from(header('binary_little_endian')),Buffer.from(new Float32Array(triangle).buffer),Buffer.from([3]),Buffer.from(new Int32Array([0,1,2]).buffer)]);
  for (const g of [stl.parse(binary),stl.parse('solid a\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendsolid'),
    ply.parse(header('ascii')+triangle.join(' ')+' 3 0 1 2'),ply.parse(binaryPly)]) {
    assert.deepEqual([...g.attributes.position.array],triangle); assert.equal(g.attributes.normal.array[2],1);
  }
  w.rattle_parse_stl = w.rattle_parse_ply = (p,len) => +(len === 1 && new Uint8Array(w.memory.buffer)[p] === 9);
  for (const loader of [stl,ply]) assert.deepEqual([...loader.parse(Uint8Array.of(9)).attributes.position.array],triangle);
});

function animatedGlb() {
  const json = {asset:{version:'2.0'},nodes:[{mesh:0,skin:0},{name:'root'}],scenes:[{nodes:[0,1]}],
    meshes:[{primitives:[{attributes:{POSITION:0,JOINTS_0:1,WEIGHTS_0:2}}]}],skins:[{joints:[1]}],
    animations:[{name:'rise',channels:[{sampler:0,target:{node:1,path:'translation'}}],samplers:[{input:3,output:4}]}],
    buffers:[{byteLength:92}],accessors:[],bufferViews:[]};
  for (const [byteOffset,byteLength,count,type,componentType] of [[0,36,3,'VEC3',5126],[36,12,3,'VEC4',5121],[48,12,3,'VEC4',5121],[60,8,2,'SCALAR',5126],[68,24,2,'VEC3',5126]]) {
    json.accessors.push({count,type,componentType,normalized:byteOffset===48,bufferView:json.bufferViews.length});
    json.bufferViews.push({buffer:0,byteOffset,byteLength});
  }
  const text = JSON.stringify(json), len = Math.ceil(text.length/4)*4;
  const buf = Buffer.alloc(28+len+92);
  buf.write('glTF'); buf.writeUInt32LE(2,4); buf.writeUInt32LE(buf.length,8); buf.writeUInt32LE(len,12);
  buf.write('JSON',16); buf.write(text.padEnd(len),20); buf.writeUInt32LE(92,20+len); buf.write('BIN',24+len);
  const start = 28+len;
  new Float32Array(buf.buffer,start,9).set(triangle);
  for (let i=0;i<3;i++) buf[start+48+i*4] = 255;
  new Float32Array(buf.buffer,start+60,8).set([0,1,0,0,0,0,2,0]);
  return buf;
}

test('full GLB: texture, joint palette and sampled clip; no stale slots on legacy retry',async () => {
  const w = fixture(), loader = new T.GLTFLoader(); let legacy = 0;
  new Uint8Array(w.memory.buffer,256,4).set([111,222,33,255]);
  await T.initRattleEngine(Object.assign(w,{
    rattle_parse_glb_full:() => 1,rattle_parse_glb:() => ++legacy,
    rattle_glb_image_count:() => 1,rattle_glb_image_width:() => 1,rattle_glb_image_height:() => 1,
    rattle_glb_image_rgba_len:() => 4,rattle_glb_image_rgba_ptr:() => 256,rattle_glb_prim_base_tex:() => 0,
    rattle_glb_skin_count:() => 1,rattle_glb_anim_count:() => 1,
  }));
  const result = loader.parse(animatedGlb()), mesh = result.scene.children[0].children[0];
  w.memory.grow(1); new Uint8Array(w.memory.buffer).fill(0,256,260);
  assert.equal(legacy,0); assert.ok(mesh instanceof T.SkinnedMesh); assert.ok(mesh.skeleton instanceof T.Skeleton);
  assert.equal(mesh.geometry.attributes.skinWeight.array[0],1); assert.equal(mesh.material.map.image.data[0],111);
  assert.ok(result.animations[0] instanceof T.AnimationClip); result.animations[0].sample(.25); result.scene.updateMatrixWorld();
  assert.equal(mesh.getPalette()[13],.5);
  w.rattle_parse_glb_full = () => 0;
  const fallback = loader.parse(Uint8Array.of(1));
  assert.equal(legacy,1); assert.equal(fallback.textures.length,0); assert.ok(fallback.scene.children[0] instanceof T.Mesh);
});

const engineURL = new URL('../wasm/threert_engine.wasm',import.meta.url);
async function orbitalEngine() {
  const {instance} = await WebAssembly.instantiate(await readFile(engineURL));
  return T.initRattleEngine(instance.exports,{required:true});
}
const dims = {transW:32,transH:8,irrW:9,irrH:4,rSlices:4,muH:8,muSW:8,nuSlices:3};

test('Section 11: preset and custom LUTs are owned binary16 textures, not WASM views',async () => {
  const w = await orbitalEngine();
  assert.equal(w.test_atmosphere_clouds_sky(),1);
  const earth = T.generateAtmosphereLuts(dims);
  assert.deepEqual(earth.dims,dims);
  for (const [name,width,height,depth] of [['transmittance',32,8],['irradiance',9,4],['scattering',24,8,4]]) {
    const map = earth[name];
    assert.ok(map instanceof (depth ? T.Data3DTexture : T.DataTexture));
    assert.deepEqual([map.width,map.height,map.depth],[width,height,depth]);
    assert.equal(map.format,T.RGBA16FFormat); assert.equal(map.type,T.HalfFloatType);
    assert.equal(map.minFilter,T.LinearFilter); assert.equal(map.generateMipmaps,false);
    assert.equal(map.wrapS,T.ClampToEdgeWrapping); assert.equal(map.wrapT,T.ClampToEdgeWrapping);
    if (depth) assert.equal(map.wrapR,T.ClampToEdgeWrapping);
    assert.equal(map.image.data,earth.raw[name]); assert.ok(map.image.data instanceof Uint16Array);
    assert.equal(map.image.data.length,width*height*(depth ?? 1)*4);
    assert.notEqual(map.image.data.buffer,w.memory.buffer);
    assert.equal(w[`atmo_${name}_ptr`](),0); assert.equal(w[`atmo_${name}_len`](),0);
  }
  const params = Float32Array.of(6360,6420,.005802,.013558,.0331,8,.003996,.003996,.003996,.00444,.00444,.00444,
    1.2,.8,.00065,.001881,.000085,25,15,.12,.14,.18,1.474,1.8504,1.91198);
  const custom = T.generateAtmosphereLuts({...dims,params});
  assert.deepEqual(custom.raw,earth.raw);
  const noRed = T.generateAtmosphereLuts({...dims,params:Array.from(params.with(22,0))});
  assert.deepEqual(noRed.raw.transmittance,earth.raw.transmittance);
  assert.ok(noRed.raw.irradiance.every((v,i) => i%4 === 0 ? v === 0 : v === earth.raw.irradiance[i]));
  assert.ok(noRed.raw.scattering.every((v,i) => i%4 === 0 || i%4 === 3 ? v === 0 : v === earth.raw.scattering[i]));
  const desert = T.generateAtmosphereLuts({...dims,planetId:4});
  w.memory.grow(1);
  assert.notDeepEqual(desert.raw.irradiance,earth.raw.irradiance);
  assert.equal(earth.raw.transmittance[3],0x3c00);
  assert.ok(earth.raw.scattering.some(x => x>0));
  assert.throws(() => T.generateAtmosphereLuts({...dims,params:params.with(18,0)}),RangeError);
  assert.throws(() => T.generateAtmosphereLuts({...dims,params:[1]}),RangeError);
  assert.throws(() => T.generateAtmosphereLuts({...dims,planetId:6}),RangeError);
  assert.throws(() => T.generateAtmosphereLuts({...dims,transW:2**32+32}),RangeError);
  assert.equal(w.atmo_transmittance_len(),0);
});

test('Section 11: tileable RGBA8 volumes and weather survive regeneration and growth',async () => {
  const w = await orbitalEngine();
  const options = {shapeSize:9,detailSize:8,curlSize:16,weatherSize:18,seed:42};
  const clouds = T.generateCloudVolumes(options);
  const other = T.generateCloudVolumes({...options,coverageBias:1,anvilBias:-1});
  w.memory.grow(1);
  for (const [key,size,volume] of [['shape',9,true],['detail',8,true],['curl',16,false],['weather',18,false]]) {
    const map = clouds[key];
    assert.ok(map instanceof (volume ? T.Data3DTexture : T.DataTexture));
    assert.deepEqual([map.width,map.height,map.depth],[size,size,volume ? size : undefined]);
    assert.equal(map.format,T.RGBAFormat); assert.equal(map.type,T.UnsignedByteType);
    assert.equal(map.wrapS,T.RepeatWrapping); assert.equal(map.wrapT,T.RepeatWrapping);
    if (volume) assert.equal(map.wrapR,T.RepeatWrapping);
    assert.ok(map.image.data instanceof Uint8Array); assert.equal(map.image.data.length,4*size**(volume ? 3 : 2));
    assert.equal(w[`clouds_${key}_ptr`](),0);
    if (key === 'weather') assert.notDeepEqual(map.image.data,other[key].image.data);
    else assert.deepEqual(map.image.data,other[key].image.data);
  }
  assert.throws(() => T.generateCloudVolumes({...options,seed:-1}),RangeError);
  assert.throws(() => T.generateCloudVolumes({...options,detailSize:129}),RangeError);
  assert.throws(() => T.generateCloudVolumes({...options,anvilBias:NaN}),RangeError);
  assert.equal(w.clouds_shape_ptr(),0);
});

test('Section 11: deterministic synthetic stars and indexed Y-up curved terrain',async () => {
  const w = await orbitalEngine();
  const stars = T.generateStarCatalog(64,19);
  assert.ok(stars instanceof Float32Array); assert.equal(stars.length,512); assert.equal(w.sky_stars_ptr(),0);
  assert.deepEqual(stars,T.generateStarCatalog(64,19)); assert.notDeepEqual(stars,T.generateStarCatalog(64,20));
  const grid = T.buildCurvedTerrainGrid(17,600,1000,20);
  assert.equal(w.terrain_vertices_ptr(),0); assert.equal(w.terrain_vertices_len(),0);
  assert.equal(w.terrain_indices_ptr(),0); assert.equal(w.terrain_indices_len(),0);
  w.memory.grow(1);
  assert.ok(Math.abs(Math.hypot(...stars.slice(0,3))-1)<1e-5);
  assert.ok(grid.vertices instanceof Float32Array && grid.indices instanceof Uint32Array);
  assert.equal(grid.vertexCount,289); assert.equal(grid.indexCount,1536);
  assert.equal(grid.vertices.length,8*grid.vertexCount); assert.equal(grid.indices.length,grid.indexCount);
  assert.equal(grid.vertices[1],-220); assert.equal(grid.vertices[144*8+1],-20);
  assert.deepEqual([...grid.indices.slice(0,6)],[0,17,1,1,17,18]);
  assert.throws(() => T.generateStarCatalog(0,0),RangeError);
  assert.throws(() => T.generateStarCatalog(2.5,0),RangeError);
  assert.throws(() => T.buildCurvedTerrainGrid(341,1,1,0),RangeError);
  assert.throws(() => T.buildCurvedTerrainGrid(5,1,1,Infinity),RangeError);
});

test('Section 11: scratch ownership on failures and legacy engine diagnostics',async () => {
  const w = await T.initRattleEngine(fixture());
  assert.throws(() => T.generateStarCatalog(2,3),/Section 11/);
  const frees = [], clears = [];
  Object.assign(w,{
    rattle_free:(p,n) => frees.push([p,n]),
    atmo_set_custom_params() { throw new Error('parameter failure'); }, atmo_clear:() => clears.push('atmo'),
    clouds_generate_shape_3d:() => 2048, clouds_shape_ptr:() => 64,
    clouds_generate_detail_3d:() => 0, clouds_clear:() => clears.push('clouds'),
    sky_generate_stars:() => 16, sky_stars_ptr:() => 0, sky_terrain_clear:() => clears.push('sky'),
  });
  assert.throws(() => T.generateAtmosphereLuts({params:new Float32Array(25)}),/parameter failure/);
  assert.throws(() => T.generateCloudVolumes({shapeSize:8}),/detail/);
  assert.throws(() => T.generateStarCatalog(2,3),/stars/);
  assert.deepEqual(frees,[[16384,100]]); assert.deepEqual(clears,['atmo','clouds','sky']);
});
