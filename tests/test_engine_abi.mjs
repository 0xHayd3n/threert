// Use fixtures for legacy builds and the compiled engine for Section 11.
import { readFile } from 'node:fs/promises';
import { test, afterEach } from 'node:test';
import { Worker as NodeWorker } from 'node:worker_threads';
import { generateAtmosphereLutsAsync, initBloodEngine } from 'three-rattle/blood';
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

test('both WASM binaries match every declared method name and arity, including inherited allocators', async () => {
  const source = await readFile(new URL('../types/index.d.ts', import.meta.url), 'utf8');
  function methods(name) {
    const match = source.match(new RegExp(`export interface ${name}\\b(?: extends (\\w+))?\\s*\\{([^}]*)\\}`));
    assert.ok(match, `missing interface ${name}`);
    const [, parent, body] = match;
    const result = parent ? methods(parent) : {};
    // ABI parameters are scalars. Allow multiline lists and a trailing comma.
    for (const [, key, params] of body.matchAll(/(\w+)\??\s*\(([^)]*)\)\s*:/g)) {
      assert.ok(!Object.hasOwn(result, key), `duplicate ${name}.${key}`);
      result[key] = params.split(',').filter(param => param.trim()).length;
    }
    return result;
  }
  for (const [path, name, count] of [['blood-wasm', 'BloodEngineExports', 101], ['wasm', 'EngineExports', 207]]) {
    const bytes = await readFile(new URL(import.meta.resolve(`three-rattle/${path}`)));
    const { instance, module } = await WebAssembly.instantiate(bytes);
    if (path === 'blood-wasm') assert.deepEqual(WebAssembly.Module.imports(module), []);
    const functions = Object.entries(instance.exports).filter(([, value]) => typeof value === 'function');
    assert.equal(functions.length, count, path);
    assert.deepEqual(methods(name), Object.fromEntries(functions.map(([key, fn]) => [key, fn.length])), name);
  }
});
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

async function compiledBlood() {
  return WebAssembly.compile(await readFile(new URL(import.meta.resolve('three-rattle/blood-wasm'))));
}

test('LUT limits precede allocation; LRU is keyed by f32 inputs, backend and dimensions', async () => {
  const w = await initBloodEngine(await compiledBlood(), {required:true});
  let allocations = 0;
  await initBloodEngine({...w, blood_alloc(...args) { allocations++; return w.blood_alloc(...args); }});
  assert.throws(() => T.generateAtmosphereLuts({...dims,muSW:1025,nuSlices:2}), /packed scattering width/);
  await assert.rejects(generateAtmosphereLutsAsync({...dims,muH:2048,rSlices:2048}), /texel count/);
  assert.equal(allocations, 0);
  const first = T.generateAtmosphereLuts(dims);
  const expected = first.raw.scattering.slice();
  first.scattering.dispose(); first.raw.scattering.fill(0); first.dims.muH = 1;
  const next = await generateAtmosphereLutsAsync({...dims,planetId:0});
  assert.notEqual(next.scattering, first.scattering);
  assert.deepEqual(next.raw.scattering, expected);
  assert.equal(next.scattering.image.data, next.raw.scattering);
  assert.deepEqual(next.dims, dims);
  assert.equal(allocations, 1);
  T.generateAtmosphereLuts({...dims, cache:false});
  for (const planetId of [1,2,3,0,4,0,1]) T.generateAtmosphereLuts({...dims, planetId});
  assert.equal(allocations, 7); // 0 was promoted; 1 was evicted.
  const params = [6360,6420,.005802,.013558,.0331,8,.003996,.003996,.003996,.00444,.00444,.00444,
    1.2,.8,.00065,.001881,.000085,25,15,.12,.14,.18,1.474,1.8504,1.91198];
  T.generateAtmosphereLuts({...dims,params});
  T.generateAtmosphereLuts({...dims,params:Float32Array.from(params)});
  params[22] = 0;
  T.generateAtmosphereLuts({...dims,params});
  T.generateAtmosphereLuts({...dims,params,transH:9});
  assert.equal(allocations, 10);
  await initBloodEngine({...w, blood_alloc() { throw new Error('different backend'); }});
  assert.throws(() => T.generateAtmosphereLuts(dims), /different backend/);
});

test('async LUTs share a compiled module, transfer owned data, terminate and populate the sync cache', async t => {
  const module = await compiledBlood();
  await initBloodEngine(module, {required:true});
  const expected = T.generateAtmosphereLuts({...dims,cache:false});
  const previous = globalThis.Worker;
  t.after(() => { if (previous) globalThis.Worker = previous; else delete globalThis.Worker; });
  let workers = 0, terminated = 0, transferred = false;
  // Bridge browser-style callbacks to a real isolated Node worker, not a mocked kernel.
  globalThis.Worker = class {
    constructor(url) {
      workers++;
      const source = `import { parentPort } from 'node:worker_threads';
        globalThis.self = { postMessage: (data, transfer) => parentPort.postMessage(data, transfer) };
        await import(${JSON.stringify(url.href)});
        parentPort.on('message', data => self.onmessage({data}));`;
      this.worker = new NodeWorker(new URL('data:text/javascript,' + encodeURIComponent(source)));
      this.worker.on('message', data => { transferred = !!data.raw; this.onmessage({data}); });
      this.worker.on('error', error => this.onmessage({data:{error}}));
    }
    postMessage(data) { assert.equal(data.module, module); this.worker.postMessage(data); }
    terminate() { terminated++; this.worker.terminate(); }
  };
  const [actual, simultaneous] = await Promise.all([generateAtmosphereLutsAsync(dims), generateAtmosphereLutsAsync(dims)]);
  assert.ok(transferred);
  assert.notEqual(actual.raw.scattering.buffer, simultaneous.raw.scattering.buffer);
  assert.deepEqual(simultaneous.raw, expected.raw);
  assert.ok(actual.scattering instanceof T.Data3DTexture);
  assert.deepEqual(actual.raw, expected.raw);
  actual.raw.irradiance.fill(0);
  assert.deepEqual(T.generateAtmosphereLuts(dims).raw, expected.raw);
  await generateAtmosphereLutsAsync(dims);
  assert.deepEqual([workers,terminated], [1,1]);
  await assert.rejects(generateAtmosphereLutsAsync({...dims,params:new Float32Array(25)}), RangeError);
  assert.deepEqual([workers,terminated], [2,2]);
  globalThis.Worker = class { constructor() { throw new Error('Worker blocked'); } };
  assert.deepEqual((await generateAtmosphereLutsAsync({...dims,cache:false})).raw, expected.raw);
});

test('Blood splat scratch grows on demand, refreshes views and frees through its owner', async () => {
  const w = await initBloodEngine(await compiledBlood(), {required:true});
  const allocated = [], freed = [];
  await initBloodEngine({...w,
    blood_alloc(bytes, align) { allocated.push(bytes); return w.blood_alloc(bytes, align); },
    blood_free(ptr, bytes) { freed.push(bytes); w.blood_free(ptr, bytes); },
    blood_sort_splats(...args) { const n = w.blood_sort_splats(...args); w.memory.grow(1); return n; },
  });
  const sorter = new T.SplatSorter(), row = [0,0,1,0];
  const xyz = Float32Array.of(0,0,-1, 0,0,-4, 0,0,-6);
  assert.deepEqual([...sorter.sort(xyz,row)], [2,1,0]);
  w.memory.grow(1);
  assert.deepEqual([...sorter.sort(xyz.subarray(0,6),row)], [1,0]);
  assert.deepEqual([...sorter.sort(xyz,row,2)], [2,1]);
  assert.deepEqual(allocated, [72]); assert.deepEqual(freed, []);
  sorter.sort([...xyz,0,0,-9],row);
  await initBloodEngine(null);
  sorter.dispose(); sorter.dispose();
  assert.deepEqual(allocated, [72,96]); assert.deepEqual(freed, allocated);
  assert.deepEqual([...sorter.sort(xyz,row)], [2,1,0]);
});

test('Blood soft bodies pack static rest data once per topology and keep mutable masses live', async () => {
  const w = await initBloodEngine(await compiledBlood(), {required:true});
  const body = new T.SoftBodyLattice({ origin:new T.Vector3(0,2,0) });
  const edge = body.edges[0], rest = edge.restLen;
  let reads = 0;
  Object.defineProperty(edge, 'restLen', { get() { reads++; return rest; } });
  try {
    body.step(.01);
    const y = body.positions[0].y;
    w.memory.grow(1);
    body.pin(0).step(.01);
    assert.equal(body.positions[0].y, y);
    body.invMass[0] = 1;
    body.step(.01);
    assert.ok(body.positions[0].y < y);
    assert.equal(reads, 1);
    body.markTopologyDirty().syncGeometry().step(.01);
    assert.equal(reads, 2);
    for (let i = 0; i < 300; i++) body.addSphere(new T.Vector3(100,0,0),1);
    body.step(.01);
    assert.equal(reads, 3);
  } finally { body.dispose(); }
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

test('Section 14: RattleSoaScene & RattleSphereCuller match JS parity across memory growth',async () => {
  const w = await orbitalEngine();
  const camera = new T.PerspectiveCamera(60, 16 / 9, 0.5, 100);
  camera.position.set(0, 0, 10);
  camera.lookAt(0, 0, 0);
  camera.updateMatrixWorld();
  const vp = new T.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
  const frustum = new T.Frustum().setFromProjectionMatrix(vp, camera.depthClip);
  const soa = new T.RattleSoaScene({ capacity: 8 });
  const root = soa.spawn({ meshId: 0, materialId: 0, radius: 1 });
  const child = soa.spawn({ parent: root, meshId: 0, materialId: 0, radius: 1 });
  const behind = soa.spawn({ meshId: 1, materialId: 0, radius: 1 });
  soa.setMeshes([{ indexCount: 36 }, { indexCount: 12, firstIndex: 36, baseVertex: 24 }]);
  soa.setTransform(root, 1, 0, 0).setTransform(child, 2, 0, 0).setTransform(behind, 0, 0, 50);
  assert.equal(soa.updateAndCull(frustum, 1), 2);
  assert.deepEqual([...soa.visibleIndicesView()], [root, child]);
  assert.deepEqual([...soa.worldMatricesView().subarray(child * 16 + 12, child * 16 + 15)], [3, 0, 0]);
  const mesh = new T.InstancedMesh(new T.BoxGeometry(), new T.MeshBasicMaterial(), 2);
  soa.bindIndirectMesh(mesh);
  assert.equal(mesh.count, 2);
  assert.equal(mesh.indirect.commands.byteLength, 20);
  // Grow WASM memory and verify applyDeltas + refreshed views remain valid.
  w.memory.grow(1);
  assert.equal(soa.applyDeltas([{ index: behind, px: 0, py: 0, pz: 0 }, { index: root, px: 1, py: 0, pz: 0, visible: false }]), 2);
  assert.equal(soa.updateAndCull(frustum, 1), 2);
  assert.deepEqual([...soa.visibleIndicesView()], [child, behind]);
  // Verify WASM SIMD sphere culler matches JS fallback bit-for-bit across 77 spheres.
  const spheres = new Float32Array(77 * 4);
  for (let i = 0; i < 77; i++) {
    spheres[i * 4] = ((i * 7) % 40) - 20;
    spheres[i * 4 + 1] = ((i * 11) % 30) - 15;
    spheres[i * 4 + 2] = 20 - i * 1.5;
    spheres[i * 4 + 3] = i === 13 ? -1 : i === 29 ? NaN : 1.5;
  }
  const culler = new T.RattleSphereCuller();
  const wasmRes = culler.cull(frustum, spheres);
  const jsRes = T.cullSpheresBatch(frustum, spheres, undefined, null);
  assert.equal(wasmRes.visibleCount, jsRes.visibleCount);
  assert.deepEqual([...wasmRes.mask], [...jsRes.mask]);
  culler.dispose(); soa.dispose();
  assert.throws(() => soa.spawn(), /disposed/);
});

test('Blood skinning dispatch respects map order, bind transforms and older modules', async () => {
  const w = new WebAssembly.Instance(await compiledBlood()).exports;
  const calls = [];
  const engine = { ...w,
    blood_skin_eval_contig(...args) { calls.push('contig'); return w.blood_skin_eval_contig(...args); },
    blood_skin_eval_batch(...args) { calls.push('batch'); return w.blood_skin_eval_batch(...args); },
  };
  const world = [new T.Matrix4().makeTranslation(2, 0, 0), new T.Matrix4().makeScale(2, 3, 4)];
  const inv = [new T.Matrix4().makeScale(2, 1, 1), new T.Matrix4().makeTranslation(3, -1, 0)];
  const check = (options, expected) => {
    const result = T.evalSkinBatch(world, inv, { engine, ...options });
    assert.deepEqual(result, T.evalSkinBatch(world, inv, { engine: null, ...options }));
    assert.deepEqual(calls.splice(0), [expected]);
  };
  check({}, 'contig');
  check({ boneMap: [0], bindMatrix: new T.Matrix4(), bindMatrixInverse: new T.Matrix4() }, 'contig');
  check({ boneMap: [1, 0] }, 'batch');
  check({ boneMap: [0, 0, 1] }, 'batch');
  check({ bindMatrix: new T.Matrix4().makeTranslation(1, 0, 4) }, 'batch');
  const pooled = new T.RattleSkinEvaluator(engine);
  try {
    const options = { boneMap: [1, 0] };
    assert.deepEqual(pooled.eval(world, inv, options), T.evalSkinBatch(world, inv, { engine: null, ...options }));
    assert.deepEqual(calls.splice(0), ['contig']); // Pooled inputs are already in palette order.
  } finally {
    pooled.dispose();
  }
  delete engine.blood_skin_eval_contig;
  check({}, 'batch');
});

test('Section 15: RattleRig & evalSkinBatch match JS Skeleton.update and fill InstancedSkinAtlas',async () => {
  await orbitalEngine();
  const rig = new T.RattleRig(new Int32Array([-1, 0, 1]));
  rig.setTRS(Float32Array.of(
    0, 2, 0, 0, 0, 0, 1, 1, 1, 1,
    1, 0, 0, 0, 0, 0, 1, 1, 1, 1,
    0, 0, 3, 0, 0, 0, 1, 1, 1, 1,
  ), 0, 3);
  assert.equal(rig.update(), 3);
  const world = rig.worldMatricesView();
  assert.deepEqual([...world.subarray(32 + 12, 32 + 15)], [1, 2, 3]);
  const atlas = new T.InstancedSkinAtlas(2);
  rig.writeAtlasRow(atlas, 1, [2, 0]);
  assert.equal(atlas.data[384 + 12], 1);
  assert.equal(atlas.data[384 + 13], 2);
  assert.equal(atlas.data[384 + 14], 3);
  assert.equal(atlas.data[384 + 16 + 13], 2);
  assert.equal(atlas.data[384 + 2 * 16 + 15], 1, 'unused atlas slot padded with identity');
  // Parity check: WASM evalSkinBatch vs JS fallback vs Skeleton.update with bindMatrix pair.
  const b0 = new T.Bone(), b1 = new T.Bone();
  b0.position.set(1, 2, 3); b0.rotation.set(0.2, 0.4, -0.3);
  b1.position.set(-2, 0.5, 4); b1.scale.set(1, 2, 0.5);
  b0.add(b1); b0.updateMatrixWorld(true);
  const inv0 = b0.matrixWorld.clone().invert(), inv1 = b1.matrixWorld.clone().invert();
  b0.position.x += 2.5; b1.rotation.y += 0.6; b0.updateMatrixWorld(true);
  const bind = new T.Matrix4().makeTranslation(0.5, -1, 2);
  const bindInv = bind.clone().invert();
  const skel = new T.Skeleton([b0, b1], [inv0, inv1]);
  skel.update(bind, bindInv);
  const wasmOut = T.evalSkinBatch([b0, b1], [inv0, inv1], { bindMatrix: bind, bindMatrixInverse: bindInv });
  const jsOut = T.evalSkinBatch([b0, b1], [inv0, inv1], { bindMatrix: bind, bindMatrixInverse: bindInv, engine: null });
  for (let i = 0; i < 32; i++) {
    assert.ok(Math.abs(wasmOut[i] - skel.boneMatrices[i]) < 1e-5, `wasm vs Skeleton at ${i}`);
    assert.ok(Math.abs(jsOut[i] - skel.boneMatrices[i]) < 1e-5, `js vs Skeleton at ${i}`);
  }
  const mapped = T.evalSkinBatch([b0, b1], [inv0, inv1], { boneMap: [1], bindMatrix: bind, bindMatrixInverse: bindInv });
  for (let i = 0; i < 16; i++) assert.ok(Math.abs(mapped[i] - wasmOut[16 + i]) < 1e-6);
  rig.dispose(); atlas.dispose();
});

test('Zero-alloc math and InstancedMesh packing cache invalidation',async () => {
  const { instancesFor } = await import('../src/renderer_common.mjs');
  const m = new T.Matrix4().compose(new T.Vector3(3, -4, 5),
    new T.Quaternion().setFromEuler(new T.Euler(0.3, -0.7, 0.5)), new T.Vector3(2, 0.5, 3));
  assert.ok(Math.abs(m.getMaxScaleOnAxis() - 3) < 1e-12);
  assert.ok(Math.abs(m.determinant() - 3) < 1e-12);
  const n3 = new T.Matrix3().getNormalMatrix(m);
  const ref = new T.Matrix3().setFromMatrix4(m).invert().transpose();
  for (let i = 0; i < 9; i++) assert.ok(Math.abs(n3.elements[i] - ref.elements[i]) < 1e-6);
  const inst = new T.InstancedMesh(new T.BoxGeometry(), new T.MeshBasicMaterial(), 2);
  inst.setMatrixAt(0, m);
  inst.setColorAt(1, new T.Color(0.25, 0.5, 0.75));
  const first = instancesFor(inst);
  assert.equal(instancesFor(inst), first, 'unchanged InstancedMesh reuses cached packed view');
  assert.equal(first[12], 3);
  assert.equal(first[24 + 16], 0.25);
  inst.setMatrixAt(0, new T.Matrix4().makeTranslation(9, 8, 7));
  const updated = instancesFor(inst);
  assert.equal(updated[12], 9);
  assert.equal(updated[13], 8);
});

test('Phase B: QBVH, Meshlets, SoftBody and NavMesh/NavCrowd WASM parity with JS fallbacks', async () => {
  const w = await orbitalEngine();
  // 1. RattleSoaScene QBVH raycast, batch raycast, and box query.
  const soa = new T.RattleSoaScene({ capacity: 8 });
  const u0 = soa.spawn({ radius: 1 });
  const u1 = soa.spawn({ radius: 1 });
  const u2 = soa.spawn({ radius: 1 });
  soa.setTransform(u0, 0, 0, -4).setTransform(u1, 0, 0, -10).setTransform(u2, 8, 0, -4);
  assert.equal(soa.buildQbvh(), 3);
  const hit = soa.raycast(new T.Vector3(0, 0, 0), new T.Vector3(0, 0, -1));
  assert.equal(hit.index, u0);
  assert.ok(Math.abs(hit.distance - 3) < 1e-5);
  const batch = soa.raycastBatch(Float32Array.of(0,0,0, 0,0,-1, 8,0,0, 0,0,-1, 0,10,0, 0,0,-1));
  assert.equal(batch.hitCount, 2);
  assert.deepEqual([...batch.ids], [u0, u2, -1]);
  const marquee = soa.queryBox(new T.Box3(new T.Vector3(-2, -2, -12), new T.Vector3(2, 2, -2)));
  assert.deepEqual([...marquee].sort(), [u0, u1]);
  soa.dispose();

  // 2. MeshletBuilder WASM vs JS fallback + MeshletMesh cut.
  const gridGeo = new T.PlaneGeometry(32, 32, 24, 24);
  gridGeo.rotateX(-Math.PI / 2);
  const wasmHier = T.MeshletBuilder.build(gridGeo, { maxVertices: 32, maxTriangles: 48 });
  const jsHier = T.MeshletBuilder.build(gridGeo, { maxVertices: 32, maxTriangles: 48, engine: null });
  assert.equal(w.rattle_meshlet_count(), 0, 'MeshletBuilder clears borrowed WASM slot');
  assert.equal(wasmHier.indexCount, jsHier.indexCount);
  assert.equal(wasmHier.lodCount, jsHier.lodCount);
  assert.equal(wasmHier.patches.length, jsHier.patches.length);
  assert.equal(wasmHier.meshlets.length, jsHier.meshlets.length);
  const cam = new T.PerspectiveCamera(60, 16 / 9, 0.1, 500);
  cam.position.set(0, 10, 0); cam.lookAt(0, 0, 0); cam.updateMatrixWorld();
  const mWasm = new T.MeshletMesh(wasmHier).update(cam, 720, 1);
  const mJs = new T.MeshletMesh(jsHier).update(cam, 720, 1);
  assert.equal(mWasm.stats.visibleMeshlets, mJs.stats.visibleMeshlets);
  assert.equal(mWasm.stats.visibleTriangles, mJs.stats.visibleTriangles);
  mWasm.dispose(); mJs.dispose();

  // 3. SoftBodyLattice WASM vs JS fallback parity (gravity, bounce, pin, tear, regrow).
  const sbWasm = T.SoftBodyLattice.buildTetBox(2, 2, 2, 0.5, { origin: new T.Vector3(0, 0.2, 0) });
  const sbJs = T.SoftBodyLattice.buildTetBox(2, 2, 2, 0.5, { origin: new T.Vector3(0, 0.2, 0), engine: null });
  sbWasm.pin(0); sbJs.pin(0);
  sbWasm.addSphere(new T.Vector3(0.5, -0.2, 0.5), 0.35);
  sbJs.addSphere(new T.Vector3(0.5, -0.2, 0.5), 0.35);
  for (let i = 0; i < 8; i++) { sbWasm.step(0.016); sbJs.step(0.016); }
  for (let i = 0; i < sbWasm.positions.length; i++) {
    assert.ok(sbWasm.positions[i].distanceTo(sbJs.positions[i]) < 1e-4, `softbody pos parity at ${i}`);
  }
  const last = sbWasm.positions.length - 1;
  sbWasm.positions[last].x += 5; sbJs.positions[last].x += 5;
  sbWasm.step(0.01); sbJs.step(0.01);
  assert.equal(sbWasm.tets.filter(t => t.torn).length, sbJs.tets.filter(t => t.torn).length);
  assert.ok(sbWasm.tets.some(t => t.torn));
  sbWasm.regrowTornConstraints(); sbJs.regrowTornConstraints();
  assert.equal(sbWasm.tets.filter(t => t.torn).length, 0);
  sbWasm.dispose(); sbJs.dispose();

  // 4. NavMeshBuilder, NavMesh pathfinding, and NavCrowd WASM vs JS fallback parity.
  const navGeo = new T.BufferGeometry();
  navGeo.setAttribute('position', new T.BufferAttribute(Float32Array.of(
    0,0,0, 0,0,1, 2,0,0, 2,0,1, 3,0,0, 3,0,1, 2,0,3, 3,0,3, 2,-0,1,
  ), 3));
  navGeo.setIndex([0,1,2, 2,1,3, 2,3,4, 4,3,5, 8,6,5, 5,6,7]);
  const navWasm = T.NavMeshBuilder.fromGeometry(navGeo);
  const navJs = T.NavMeshBuilder.fromGeometry(navGeo, { engine: null });
  assert.equal(navWasm.polys.length, navJs.polys.length);
  const pathW = navWasm.findPath([0.25, 0, 0.5], [2.5, 0, 2.75]);
  const pathJ = navJs.findPath([0.25, 0, 0.5], [2.5, 0, 2.75]);
  assert.equal(pathW.length, pathJ.length);
  for (let i = 0; i < pathW.length; i++) {
    assert.ok(pathW[i].distanceTo(pathJ[i]) < 1e-5, `nav waypoint ${i}`);
  }
  const crowdW = new T.NavCrowd(navWasm), crowdJ = new T.NavCrowd(navJs);
  const a0W = crowdW.addAgent([0.25, 0, 0.5], { radius: 0.2, maxSpeed: 1.5 });
  const a1W = crowdW.addAgent([2.5, 0, 2.75], { radius: 0.2, maxSpeed: 1.5 });
  const a0J = crowdJ.addAgent([0.25, 0, 0.5], { radius: 0.2, maxSpeed: 1.5 });
  const a1J = crowdJ.addAgent([2.5, 0, 2.75], { radius: 0.2, maxSpeed: 1.5 });
  crowdW.setAgentTarget(a0W, [2.5, 0, 2.75]); crowdW.setAgentTarget(a1W, [0.25, 0, 0.5]);
  crowdJ.setAgentTarget(a0J, [2.5, 0, 2.75]); crowdJ.setAgentTarget(a1J, [0.25, 0, 0.5]);
  for (let i = 0; i < 15; i++) { crowdW.update(0.05); crowdJ.update(0.05); }
  assert.ok(crowdW.getAgent(a0W).position.distanceTo(crowdJ.getAgent(a0J).position) < 1e-3);
  assert.ok(crowdW.getAgent(a1W).position.distanceTo(crowdJ.getAgent(a1J).position) < 1e-3);
  navWasm.dispose(); navJs.dispose();
});

test('SIMD128 RattleSphereCuller resident mode, RattleMatrixBatch parity, and lazy Object3D Euler sync', async () => {
  await orbitalEngine();
  // 1. Resident sphere culling parity (SIMD 4-wide + tail + unbounded + non-finite).
  const cam = new T.PerspectiveCamera(60, 16 / 9, 1, 100);
  cam.position.set(0, 0, 10); cam.lookAt(0, 0, 0); cam.updateMatrixWorld();
  const frustum = new T.Frustum().setFromProjectionMatrix(
    new T.Matrix4().multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse)
  );
  const spheres = Float32Array.of(
    0, 0, 0, 1,           // visible
    500, 0, 0, 1,         // culled
    0, 0, -50, 2,         // visible
    0, 0, 50, 1,          // behind camera
    NaN, 0, 0, 1,         // non-finite -> 0
    NaN, 0, 0, -1,        // negative radius -> always visible
    0, Infinity, 0, 1,    // non-finite -> 0
    1, 1, -5, 0.5,        // visible
    0, 0, -2, 1           // tail (index 8, non-multiple of 4)
  );
  const cullerWasm = new T.RattleSphereCuller();
  const cullerJs = new T.RattleSphereCuller(null);
  cullerWasm.setSpheres(spheres);
  cullerJs.setSpheres(spheres);
  const resW = cullerWasm.cullResident(frustum);
  const resJ = cullerJs.cullResident(frustum);
  assert.equal(resW.visibleCount, resJ.visibleCount);
  assert.deepEqual([...resW.mask], [...resJ.mask]);
  assert.deepEqual([...resW.mask], [1, 0, 1, 0, 0, 1, 0, 1, 1]);
  // Update single resident sphere in-place and re-cull without re-uploading full array.
  cullerWasm.updateSphere(1, 0, 0, -3, 1);
  cullerJs.updateSphere(1, 0, 0, -3, 1);
  assert.deepEqual([...cullerWasm.cullResident(frustum).mask], [...cullerJs.cullResident(frustum).mask]);
  assert.equal(cullerWasm.cullResident(frustum).mask[1], 1);
  cullerWasm.dispose(); cullerJs.dispose();

  // 2. RattleMatrixBatch SIMD128 vs JS fallback parity (identity copy + full 4x4 products + growth).
  const batchW = new T.RattleMatrixBatch();
  const batchJ = new T.RattleMatrixBatch(null);
  const mA = new T.Matrix4().compose(new T.Vector3(10, -4, 7), new T.Quaternion().setFromAxisAngle(new T.Vector3(0, 1, 0), 0.7), new T.Vector3(2, 1.5, 0.5));
  const mB = new T.Matrix4().compose(new T.Vector3(-3, 2, 5), new T.Quaternion().setFromAxisAngle(new T.Vector3(1, 0, 0), -0.4), new T.Vector3(1, 2, 3));
  const expected = new T.Matrix4().multiplyMatrices(mA, mB);
  const sW = batchW.slot(), sJ = batchJ.slot();
  batchW.setLocal(sW, mB.elements); batchJ.setLocal(sJ, mB.elements);
  batchW.begin(); batchJ.begin();
  const uW = batchW.addUnit(mA.elements), uJ = batchJ.addUnit(mA.elements);
  batchW.add(uW, sW, 0); batchJ.add(uJ, sJ, 0);
  batchW.add(uW, -1, 1); batchJ.add(uJ, -1, 1);
  const outW = batchW.run(2), outJ = batchJ.run(2);
  for (let i = 0; i < 16; i++) {
    assert.ok(Math.abs(outW[i] - expected.elements[i]) < 1e-5, `mul[${i}]`);
    assert.ok(Math.abs(outW[i] - outJ[i]) < 1e-5, `parity[${i}]`);
    assert.ok(Math.abs(outW[16 + i] - mA.elements[i]) < 1e-5, `id[${i}]`);
  }
  batchW.dispose(); batchJ.dispose();

  // 3. Lazy Euler <-> Quaternion sync on Object3D.
  const node = new T.Object3D();
  const qTarget = new T.Quaternion().setFromEuler(new T.Euler(0.3, -0.5, 0.8, 'XYZ'));
  node.quaternion.copy(qTarget);
  assert.equal(node.rotation._dirty, true);
  assert.ok(Math.abs(node.rotation.x - 0.3) < 1e-6);
  assert.equal(node.rotation._dirty, false);
  assert.ok(Math.abs(node.rotation.y + 0.5) < 1e-6);
  assert.ok(Math.abs(node.rotation.z - 0.8) < 1e-6);
  // Mutate quaternion, then edit a single Euler axis: must refresh first so untouched axes stay intact.
  node.quaternion.setFromEuler(new T.Euler(0.2, 0.4, -0.6, 'XYZ'));
  assert.equal(node.rotation._dirty, true);
  node.rotation.z = 0.1;
  const roundTrip = new T.Euler().setFromQuaternion(node.quaternion, 'XYZ');
  assert.ok(Math.abs(roundTrip.x - 0.2) < 1e-6);
  assert.ok(Math.abs(roundTrip.y - 0.4) < 1e-6);
  assert.ok(Math.abs(roundTrip.z - 0.1) < 1e-6);
  // Custom _onChange on quaternion still fires.
  let fired = 0;
  node.quaternion._onChange(() => fired++);
  node.quaternion.set(0, 0, 0, 1);
  assert.equal(fired, 1);
});

test('RattleSkinEvaluator pooled SIMD128 skinning and zero-alloc decodeCompressedBlock(..., out)', async () => {
  const w = await orbitalEngine();
  // 1. Pooled RattleSkinEvaluator: parity with Skeleton.update across mapped bones, static invBind cache, identity bind fast path & growth.
  const bones = [];
  for (let i = 0; i < 6; i++) {
    const b = new T.Bone();
    b.position.set(i * 0.5 - 1, i * 0.25, -i * 0.3);
    b.rotation.set(0.1 * i, -0.2 * i, 0.15 * i);
    if (i > 0) bones[i - 1].add(b);
    bones.push(b);
  }
  bones[0].updateMatrixWorld(true);
  const invs = bones.map(b => b.matrixWorld.clone().invert());
  bones[0].position.x += 1.75;
  bones[3].rotation.y += 0.55;
  bones[0].updateMatrixWorld(true);

  const boneMap = new Uint32Array([5, 2, 0, 4]);
  const bind = new T.Matrix4().makeTranslation(0.25, -0.5, 1.5);
  const bindInv = bind.clone().invert();
  const skel = new T.Skeleton(bones, invs);
  skel.update(bind, bindInv);

  const evalWasm = new T.RattleSkinEvaluator(w);
  const evalAuto = new T.RattleSkinEvaluator();
  const evalJs = new T.RattleSkinEvaluator(null);
  const outW = new Float32Array(boneMap.length * 16);
  const outA = new Float32Array(boneMap.length * 16);
  const outJ = new Float32Array(boneMap.length * 16);

  // Mapped + non-identity bind + staticInverseBind cache warm & reuse.
  const rW1 = evalWasm.eval(bones, invs, { boneMap, bindMatrix: bind, bindMatrixInverse: bindInv, out: outW, staticInverseBind: true });
  const rA1 = evalAuto.eval(bones, invs, { boneMap, bindMatrix: bind, bindMatrixInverse: bindInv, out: outA, staticInverseBind: true });
  const rJ1 = evalJs.eval(bones, invs, { boneMap, bindMatrix: bind, bindMatrixInverse: bindInv, out: outJ, staticInverseBind: true });
  assert.equal(rW1, outW, 'reuses caller output buffer');
  assert.equal(rA1, outA, 'auto fast-path reuses caller output buffer');
  assert.equal(rJ1, outJ, 'JS fallback reuses caller output buffer');
  for (let s = 0; s < boneMap.length; s++) {
    const bi = boneMap[s];
    for (let k = 0; k < 16; k++) {
      assert.ok(Math.abs(outW[s * 16 + k] - skel.boneMatrices[bi * 16 + k]) < 1e-5, `wasm mapped[${s}][${k}]`);
      assert.ok(Math.abs(outA[s * 16 + k] - skel.boneMatrices[bi * 16 + k]) < 1e-5, `auto mapped[${s}][${k}]`);
      assert.ok(Math.abs(outJ[s * 16 + k] - skel.boneMatrices[bi * 16 + k]) < 1e-5, `js mapped[${s}][${k}]`);
    }
  }
  // Mutate bone pose + grow WASM memory, reuse cached inverseBindMatrices.
  bones[2].rotation.x -= 0.4;
  bones[0].updateMatrixWorld(true);
  skel.update(bind, bindInv);
  w.memory.grow(1);
  evalWasm.eval(bones, invs, { boneMap, bindMatrix: bind, bindMatrixInverse: bindInv, out: outW, staticInverseBind: true });
  evalAuto.eval(bones, invs, { boneMap, bindMatrix: bind, bindMatrixInverse: bindInv, out: outA, staticInverseBind: true });
  for (let s = 0; s < boneMap.length; s++) {
    const bi = boneMap[s];
    for (let k = 0; k < 16; k++) {
      assert.ok(Math.abs(outW[s * 16 + k] - skel.boneMatrices[bi * 16 + k]) < 1e-5, `post-grow[${s}][${k}]`);
      assert.ok(Math.abs(outA[s * 16 + k] - skel.boneMatrices[bi * 16 + k]) < 1e-5, `auto post-grow[${s}][${k}]`);
    }
  }
  // Identity bindMatrix fast path (skips 2 extra 4x4 multiplies).
  const idMat = new T.Matrix4();
  skel.update(idMat, idMat);
  const idW = evalWasm.eval(bones, invs, { bindMatrix: idMat, bindMatrixInverse: idMat });
  const idA = evalAuto.eval(bones, invs, { bindMatrix: idMat, bindMatrixInverse: idMat });
  const idJ = evalJs.eval(bones, invs, { bindMatrix: idMat, bindMatrixInverse: idMat });
  for (let i = 0; i < bones.length * 16; i++) {
    assert.ok(Math.abs(idW[i] - skel.boneMatrices[i]) < 1e-5, `identity wasm[${i}]`);
    assert.ok(Math.abs(idA[i] - skel.boneMatrices[i]) < 1e-5, `identity auto[${i}]`);
    assert.ok(Math.abs(idJ[i] - skel.boneMatrices[i]) < 1e-5, `identity js[${i}]`);
  }
  evalWasm.dispose(); evalAuto.dispose(); evalJs.dispose();
  assert.throws(() => evalWasm.eval(bones, invs), /disposed/);

  // 2. Pooled decodeCompressedBlock(..., out) writes directly into caller buffer across repeated calls & formats.
  const bc1Red = Uint8Array.from([0x00, 0xf8, 0x00, 0xf8, 0, 0, 0, 0]);
  const bc3Alpha = Uint8Array.from([180, 180, 0, 0, 0, 0, 0, 0, ...bc1Red]);
  const dst16 = new Uint8Array(64);
  const res1 = T.decodeCompressedBlock(T.BC1Format, bc1Red, 4, 4, dst16);
  assert.equal(res1, dst16);
  assert.deepEqual([...dst16.subarray(0, 4)], [255, 0, 0, 255]);
  const res3 = T.decodeCompressedBlock(T.BC3Format, bc3Alpha, 4, 4, dst16);
  assert.equal(res3, dst16);
  assert.deepEqual([...dst16.subarray(0, 4)], [255, 0, 0, 180]);
  const sub = new Uint8Array(32);
  const resSub = T.decodeCompressedBlock('BC4', Uint8Array.from([91, 91, 0, 0, 0, 0, 0, 0]), 4, 4, sub);
  assert.equal(resSub.length, 16);
  assert.equal(resSub.buffer, sub.buffer);
  assert.ok(resSub.every(v => v === 91));
  assert.throws(() => T.decodeCompressedBlock(T.BC1Format, bc1Red, 4, 4, new Uint8Array(8)), RangeError);
});

test('Blood WASM primary backend accelerates culling, matrix batch, skinning and BC decode with exact parity', async t => {
  const bloodBytes = await readFile(new URL('../wasm/threert_blood.wasm', import.meta.url));
  const bloodMod = await WebAssembly.compile(bloodBytes);
  assert.deepEqual(WebAssembly.Module.imports(bloodMod), [], 'threert_blood.wasm must have zero imports');
  const bloodInst = await WebAssembly.instantiate(bloodMod, {});
  const bw = await T.initBloodEngine(bloodInst.exports, { required: true });
  t.after(async () => { await T.initBloodEngine(null); });
  assert.equal(bw, bloodInst.exports);

  // 1. RattleSphereCuller (non-resident + resident) on Blood SIMD128 vs JS parity
  const planes = new Float32Array([
    1, 0, 0, 10, -1, 0, 0, 10,
    0, 1, 0, 10, 0, -1, 0, 10,
    0, 0, 1, 10, 0, 0, -1, 10,
  ]);
  const spheres = new Float32Array([
    0, 0, 0, 1, 25, 0, 0, 1, 999, 0, 0, -1, Number.NaN, 0, 0, 1, -9.5, 0, 0, 1,
  ]);
  const cBlood = new T.RattleSphereCuller();
  const cJs = new T.RattleSphereCuller(null);
  const rBlood = cBlood.cull(planes, spheres);
  const rJs = cJs.cull(planes, spheres);
  assert.equal(rBlood.visibleCount, rJs.visibleCount);
  assert.deepEqual(rBlood.mask, rJs.mask);
  cBlood.setSpheres(spheres);
  bw.memory.grow(1);
  const rRes = cBlood.cullResident(planes);
  assert.equal(rRes.visibleCount, rJs.visibleCount);
  assert.deepEqual(rRes.mask, rJs.mask);
  cBlood.dispose(); cJs.dispose();

  // 2. RattleMatrixBatch on Blood SIMD128 vs JS parity
  const mBlood = new T.RattleMatrixBatch();
  const mJs = new T.RattleMatrixBatch(null);
  const uMat = new T.Matrix4().makeTranslation(3, -4, 5).elements;
  const lMat = new T.Matrix4().makeScale(2, 3, 4).elements;
  const sB = mBlood.slot(), sJ = mJs.slot();
  mBlood.setLocal(sB, lMat); mJs.setLocal(sJ, lMat);
  mBlood.begin(); mJs.begin();
  const uB = mBlood.addUnit(uMat), uJ = mJs.addUnit(uMat);
  mBlood.add(uB, -1, 0); mBlood.add(uB, sB, 1);
  mJs.add(uJ, -1, 0); mJs.add(uJ, sJ, 1);
  const outMB = mBlood.run(2), outMJ = mJs.run(2);
  for (let i = 0; i < 32; i++) assert.ok(Math.abs(outMB[i] - outMJ[i]) < 1e-5, `mat4[${i}]`);
  mBlood.dispose(); mJs.dispose();

  // 3. RattleSkinEvaluator + evalSkinBatch on Blood SIMD128 vs JS parity
  const b0 = new T.Bone(), b1 = new T.Bone();
  b0.add(b1); b0.position.set(1, 2, -3); b0.rotation.y = 0.5; b1.position.set(0, 4, 1);
  b0.updateMatrixWorld(true);
  const invs = [new T.Matrix4().copy(b0.matrixWorld).invert(), new T.Matrix4().copy(b1.matrixWorld).invert()];
  b0.rotation.y = 1.1; b1.rotation.z = -0.3; b0.updateMatrixWorld(true);
  const evBlood = new T.RattleSkinEvaluator();
  const evJs = new T.RattleSkinEvaluator(null);
  const palB = evBlood.eval([b0, b1], invs, { staticInverseBind: true });
  const palJ = evJs.eval([b0, b1], invs, { staticInverseBind: true });
  const batchB = T.evalSkinBatch([b0, b1], invs);
  for (let i = 0; i < 32; i++) {
    assert.ok(Math.abs(palB[i] - palJ[i]) < 1e-5, `skin eval[${i}]`);
    assert.ok(Math.abs(batchB[i] - palJ[i]) < 1e-5, `skin batch[${i}]`);
  }
  evBlood.dispose(); evJs.dispose();

  // 4. decodeCompressedBlock works with Blood alone (even when Rust engine is detached)
  await T.initRattleEngine(null);
  await T.initBloodEngine(bloodInst.exports, { required: true });
  const bc1Red = Uint8Array.from([0x00, 0xf8, 0x00, 0xf8, 0, 0, 0, 0]);
  const outRgba = new Uint8Array(64);
  const dec = T.decodeCompressedBlock(T.BC1Format, bc1Red, 4, 4, outRgba);
  assert.equal(dec, outRgba);
  assert.deepEqual([...outRgba.subarray(0, 4)], [255, 0, 0, 255]);
});
