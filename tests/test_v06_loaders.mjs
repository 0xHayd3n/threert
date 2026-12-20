import test from 'node:test';
import assert from 'node:assert/strict';
import { deflateSync } from 'node:zlib';
import * as T from '../src/scene.mjs';
import * as L from '../src/three_loaders.mjs';
import * as E from '../src/three_extras.mjs';
import { VectorKeyframeTrack, QuaternionKeyframeTrack, NumberKeyframeTrack, AnimationMixer } from '../src/three_animation.mjs';
import { MeshPhongMaterial } from '../src/three_materials_ext.mjs';
import { Float32BufferAttribute } from '../src/three_geometry_ext.mjs';
import { DataUtils, Fog } from '../src/three_core_utils.mjs';
import { initRattleEngine } from '../src/engine_abi.mjs';
import { previewGeometry } from '../src/fallback_geometry.mjs';

const close = (a,b,epsilon = 1e-6) => assert.ok(Math.abs(a-b) <= epsilon,`${a} != ${b}`);
const binary = a => Buffer.from(a.buffer,a.byteOffset,a.byteLength);
const identity = new T.Matrix4().toArray();
const plain = value => JSON.parse(JSON.stringify(value));
function mockGlobal(t,key,value) {
  const before = Object.getOwnPropertyDescriptor(globalThis,key);
  Object.defineProperty(globalThis,key,{value,writable:true,configurable:true});
  t.after(() => { if (before) Object.defineProperty(globalThis,key,before); else delete globalThis[key]; });
}
function cache(t) {
  L.Cache.enabled = true;
  t.after(() => { L.Cache.clear(); L.Cache.enabled = false; });
}

test('Loader surface, cache opt-in, fluent settings, URL and manager accounting',t => {
  assert.equal(Object.keys(L).length,25);
  L.Cache.add('x',1); assert.equal(L.Cache.get('x'),undefined); cache(t);
  L.Cache.add('x',1); assert.equal(L.Cache.get('x'),1); L.Cache.remove('x'); assert.equal(L.Cache.get('x'),undefined);
  L.Cache.add('__proto__',42); assert.equal(L.Cache.get('__proto__'),42); L.Cache.clear(); assert.deepEqual(L.Cache.files,{});
  const events = [], manager = new L.LoadingManager(() => events.push('done'),(...v) => events.push(v),url => events.push('error:'+url));
  manager.onStart = (...v) => events.push(v);
  manager.itemStart('a'); manager.itemStart('b'); manager.itemError('b'); manager.itemEnd('b'); manager.itemEnd('a');
  assert.deepEqual(events,[['a',0,1],'error:b',['b',1,2],['a',2,2],'done']);
  const re = /\.json$/g, loader = new L.Loader();
  assert.equal(loader.manager,L.DefaultLoadingManager); assert.equal(L.Loader.DEFAULT_MATERIAL_NAME,'__DEFAULT');
  assert.equal(loader.setPath('a/').setResourcePath('b/').setRequestHeader({foo:'bar'}).setWithCredentials(true).setCrossOrigin('use-credentials'),loader);
  assert.equal(manager.addHandler(re,loader).getHandler('a.json'),loader); assert.equal(manager.getHandler('a.json'),loader);
  assert.equal(manager.removeHandler(re).getHandler('a.json'),null);
  assert.equal(L.LoaderUtils.extractUrlBase('abc'),'./'); assert.equal(L.LoaderUtils.extractUrlBase('abc/def'),'abc/');
  assert.equal(L.LoaderUtils.resolveURL('/tex','https://example.org/path/'),'https://example.org/tex');
  assert.equal(L.LoaderUtils.resolveURL('file','root/'),'root/file'); assert.equal(L.LoaderUtils.resolveURL('data:xyz','root/'),'data:xyz');
  assert.equal(L.LoaderUtils.decodeText(new TextEncoder().encode('λ')),'λ');
});

test('FileLoader deduplicates fetch, forwards options, progress, cache, and HTTP failures',async t => {
  cache(t);
  let calls = 0, ends = 0;
  const errors = [], progress = [];
  const m = new L.LoadingManager(() => ends++,undefined,url => errors.push(url)).setURLModifier(url => 'cdn/'+url);
  mockGlobal(t,'fetch',async (url,options) => {
    calls++; assert.equal(options.credentials,'include'); assert.equal(options.headers.a,'b');
    return url.endsWith('fail') ? new Response('missing',{status:404}) : new Response('{"n":2}',{headers:{'content-length':'7'}});
  });
  const f = new L.FileLoader(m).setPath('assets/').setWithCredentials(true).setRequestHeader({a:'b'}).setResponseType('json');
  const [a,b] = await Promise.all([f.loadAsync('x',e => progress.push([e.loaded,e.total])),f.loadAsync('x')]);
  assert.deepEqual(a,{n:2}); assert.equal(a,b); assert.deepEqual(progress,[[7,7]]); assert.equal(calls,1); assert.equal(ends,1);
  assert.equal(L.Cache.get('cdn/assets/x'),a); assert.equal(await f.loadAsync('x'),a); assert.equal(calls,1);
  await Promise.all([assert.rejects(f.loadAsync('fail'),/HTTP 404/),assert.rejects(f.loadAsync('fail'),/HTTP 404/)]);
  assert.deepEqual(errors,['cdn/assets/fail']); assert.equal(ends,3);
  assert.equal(await f.setResponseType('text').setMimeType('text/plain;charset=utf-8').loadAsync('t'),'{"n":2}');
  assert.equal((await f.setResponseType('blob').loadAsync('b')).size,7);
  assert.equal((await f.setResponseType('arraybuffer').loadAsync('a')).byteLength,7);
  const first = f.setResponseType('json').loadAsync('one');
  const second = f.setResponseType('arraybuffer').loadAsync('two');
  assert.deepEqual(await first,{n:2}); assert.equal((await second).byteLength,7);
});

test('ImageLoader, TextureLoader, CubeTextureLoader and ImageBitmapLoader work with injected browser APIs',async t => {
  cache(t);
  await assert.rejects(new L.ImageLoader().loadAsync('none'),/DOM/);
  class Image {
    set src(value) { this.url = value; queueMicrotask(() => this.onload()); }
  }
  mockGlobal(t,'document',{createElement:tag => tag === 'img' ? new Image() : {style:{},tag}});
  assert.equal(L.createCanvasElement().tag,'canvas');
  const image = await new L.ImageLoader().loadAsync('pic');
  assert.equal(image.crossOrigin,'anonymous'); assert.equal(await new L.ImageLoader().loadAsync('pic'),image);
  let immediate;
  const texture = await new Promise((resolve,reject) => {
    immediate = new L.TextureLoader().load('pic',resolve,undefined,reject);
    assert.equal(immediate.image,null);
  });
  assert.equal(texture,immediate); assert.equal(texture.image,image); assert.equal(texture.needsUpdate,true);
  const faces = ['a','b','c','d','e','f'], cube = await new L.CubeTextureLoader().loadAsync(faces);
  assert.ok(cube instanceof T.CubeTexture); assert.deepEqual(cube.images.map(i => i.url),faces); assert.equal(cube.version,1);
  mockGlobal(t,'fetch',async () => new Response('abc'));
  mockGlobal(t,'createImageBitmap',async (blob,options) => ({size:blob.size,...options}));
  const bitmap = await new L.ImageBitmapLoader().setOptions({imageOrientation:'flipY'}).loadAsync('bitmap');
  assert.deepEqual(bitmap,{size:3,imageOrientation:'flipY',colorSpaceConversion:'none'});
});

test('Binary loader subclasses support async parsing, mipmaps, cube faces and audio decode',async t => {
  mockGlobal(t,'fetch',async () => new Response(new Uint8Array([1,2,3,4])));
  class Data extends L.DataTextureLoader {
    async parse(buf) { return {width:1,height:1,data:new Uint8Array(buf),flipY:true}; }
  }
  class Compressed extends L.CompressedTextureLoader {
    parse(buf,mips) { assert.equal(mips,true); return {width:4,height:4,mipmaps:[{data:new Uint8Array(buf)}],format:T.BC3Format}; }
  }
  const data = await new Data().loadAsync('a');
  assert.ok(data instanceof T.DataTexture); assert.equal(data.flipY,true); assert.ok(data.needsUpdate); assert.equal(data.image.data[3],4);
  const single = await new Compressed().loadAsync('b');
  assert.ok(single.isCompressedTexture); assert.equal(single.format,T.BC3Format); assert.equal(single.mipmaps.length,1);
  const cube = await new Compressed().loadAsync(Array(6).fill('c'));
  assert.ok(cube instanceof L.CompressedCubeTexture); assert.ok(cube.isCubeTexture && cube.isCompressedCubeTexture); assert.equal(cube.images.length,6);
  assert.equal(await new L.AudioLoader(undefined,{decodeAudioData:(buf,done) => done(buf.byteLength)}).loadAsync('audio'),4);
  const loader = new L.DataTextureLoader();
  await assert.rejects(loader.loadAsync('d'),/Abstract/);
});

function triangle(indexed = true) {
  const geo = new T.BufferGeometry().setAttribute('position',new Float32BufferAttribute([0,0,0,1,0,0,0,1,0],3));
  if (indexed) geo.setIndex(new T.BufferAttribute(new Uint16Array([0,1,2]),1));
  return geo;
}
function geometryJSON() {
  const g = triangle().addGroup(0,3,2);
  Object.assign(g,{uuid:'geom',name:'tri',userData:{level:3},boundingSphere:new T.Sphere(new T.Vector3(1,2,3),5),morphTargetsRelative:true,
    morphAttributes:{position:[Object.assign(new Float32BufferAttribute([0,0,1,0,0,1,0,0,1],3),{name:'lift'})]}});
  return plain(L.geometryToJSON(g));
}
test('BufferGeometryLoader round-trips v4 metadata, typed attributes, indices, groups, bounds and morphs',() => {
  const desc = geometryJSON(), g = new L.BufferGeometryLoader().parse(desc);
  assert.ok(g.index.array instanceof Uint16Array); assert.equal(g.name,'tri'); assert.deepEqual(g.userData,{level:3});
  assert.deepEqual(g.groups,[{start:0,count:3,materialIndex:2}]); assert.deepEqual(g.boundingSphere.center.toArray(),[1,2,3]);
  assert.equal(g.morphAttributes.position[0].name,'lift'); assert.equal(g.morphTargetsRelative,true);
  assert.deepEqual(plain(L.geometryToJSON(g)),desc);
});

test('MaterialLoader reconstructs all material families and typed shader uniforms; registry overrides are local',() => {
  const tex = new T.Texture(), loader = new L.MaterialLoader().setTextures({t:tex});
  for (const prefix of ['MeshBasic','MeshLambert','MeshStandard','MeshPhysical','MeshPhong','MeshToon','MeshNormal','MeshDepth','MeshDistance',
    'MeshMatcap','Shadow','Points','LineBasic','LineDashed','Sprite','Shader','RawShader']) {
    const type = prefix+'Material';
    const m = loader.parse({type,color:0xff0000,map:'t',normalScale:[.5,1],transparent:true});
    assert.ok(m['is'+type],type); assert.equal(m.color.r,1); assert.equal(m.map,tex); assert.equal(m.normalScale.x,.5);
    if (type === 'MeshPhongMaterial') assert.ok(m instanceof MeshPhongMaterial);
  }
  class Custom extends T.Material {}
  const custom = new L.MaterialLoader(undefined,{MeshBasicMaterial:Custom});
  assert.ok(custom.parse({type:'MeshBasicMaterial'}) instanceof Custom);
  const m = loader.parse({type:'ShaderMaterial',uniforms:{u:{type:'v3',value:[1,2,3]},color:{type:'c',value:0xff00},tex:{type:'t',value:'t'}}});
  assert.deepEqual(m.uniforms.u.value.toArray(),[1,2,3]); assert.equal(m.uniforms.tex.value,tex); assert.equal(m.uniforms.color.value.g,1);
});
const clipJSON = {uuid:'clip',name:'move',duration:-1,tracks:[{type:'vector',name:'tri.position',times:[0,1],values:[0,0,0,2,0,0]}]};
test('AnimationLoader and ObjectLoader rebuild shared JSON resources and delayed links',async () => {
  const [clip] = new L.AnimationLoader().parse([clipJSON]);
  assert.ok(clip instanceof T.AnimationClip); assert.ok(clip.tracks[0] instanceof VectorKeyframeTrack);
  assert.equal(clip.duration,1); assert.equal(clip.tracks[0].sample(.5)[0],1);
  const common = {geometry:'geom',material:'mat'};
  const desc = plain({metadata:{type:'Object',version:4.6},geometries:[geometryJSON()],animations:[clip.toJSON()],
    images:[{uuid:'img',url:{type:'Uint8Array',width:1,height:1,data:[1,2,3,4]}}],textures:[{uuid:'tex',image:'img',repeat:[2,3]}],
    materials:[{uuid:'mat',type:'MeshPhysicalMaterial',map:'tex',clearcoat:.9}],skeletons:[{uuid:'s',bones:['joint'],boneInverses:[identity]}],
    object:{uuid:'scene',type:'Scene',fog:new Fog(0xff0000,2,7).toJSON(),background:0x0000ff,animations:['clip'],children:[
      {type:'Group',matrix:new T.Matrix4().makeTranslation(1,2,3).toArray(),children:[{...common,type:'Mesh',name:'tri',layers:4,userData:{n:3}}]},
      {type:'DirectionalLight',color:0xffffff,intensity:3,target:'joint'}, {type:'PerspectiveCamera',fov:63,aspect:2,zoom:2},
      {...common,type:'SkinnedMesh',skeleton:'s',bindMatrix:identity}, {type:'Bone',uuid:'joint'},
      {...common,type:'InstancedMesh',count:2,instanceMatrix:{type:'Float32Array',itemSize:16,array:[...identity,...new T.Matrix4().makeTranslation(5,0,0).toArray()]}},
      {type:'LOD',levels:[{object:'low',distance:2}],children:[{type:'LineLoop',uuid:'low',...common}]}
    ]}});
  const loader = new L.ObjectLoader(); let callback;
  assert.equal(loader.parse(desc,o => { callback = o; }),callback);
  const root = await loader.parseAsync(desc), [group,light,camera,skin,bone,inst,lod] = root.children, mesh = group.children[0];
  assert.ok(root.isScene && group.isGroup && mesh.isMesh && light.isDirectionalLight && camera.isPerspectiveCamera);
  assert.equal(root.fog.near,2); assert.equal(root.background.b,1); assert.equal(root.animations[0].name,'move');
  assert.equal(mesh.layers.mask,4); assert.deepEqual(mesh.userData,{n:3}); assert.deepEqual(group.position.toArray(),[1,2,3]);
  assert.equal(mesh.material.map.image.data[2],3); assert.deepEqual(mesh.material.map.repeat.toArray(),[2,3]);
  assert.equal(skin.geometry,mesh.geometry); assert.equal(skin.material,mesh.material); assert.equal(skin.skeleton.bones[0],bone);
  assert.equal(light.target,bone); assert.equal(camera.zoom,2); assert.equal(inst.getMatrixAt(1,new T.Matrix4()).elements[12],5);
  assert.ok(lod.getObjectForDistance(1).isLineLoop); assert.equal(mesh.morphTargetDictionary.lift,0);
});

test('ObjectLoader waits for external images, resolves resource paths, and preserves hierarchy transforms',async t => {
  mockGlobal(t,'Image',class {
    set src(url) { queueMicrotask(() => { this.loadedURL = url; this.onload(); }); }
  });
  const desc = {images:[{uuid:'source',url:'textures/env.jpg'}],textures:[{uuid:'map',image:'source'}],object:{
    type:'Scene',environment:'map',fog:{type:'FogExp2',density:.4,color:0},children:[
      {type:'OrthographicCamera',left:-2,right:2,top:1,bottom:-1,near:.1,far:7},
      {type:'Group',position:[1,2,3],rotation:[0,Math.PI/2,0,'XYZ'],scale:[2,2,2],children:[{type:'Sprite',center:[0,1]}]},
      {type:'SpotLight',angle:1,penumbra:.25},{type:'HemisphereLight',groundColor:0xff0000},{type:'RectAreaLight',width:4,height:5}
    ]}};
  const result = await new L.ObjectLoader().setResourcePath('root/').parseAsync(desc);
  const [camera,group,spot,sky,area] = result.children;
  assert.equal(result.environment.image.loadedURL,'root/textures/env.jpg'); assert.equal(result.fog.density,.4);
  assert.equal(camera.far,7); assert.equal(group.scale.y,2); close(group.quaternion.y,Math.SQRT1_2);
  assert.deepEqual(group.children[0].center.toArray(),[0,1]); assert.equal(spot.penumbra,.25); assert.equal(sky.groundColor.r,1); assert.equal(area.height,5);
});

test('Texture lifecycle, image conversion, UV fitting, compressed sizes and GL enum conversion',t => {
  const video = {readyState:1}, texture = new L.VideoTexture(video);
  texture.update(); assert.equal(texture.version,0); video.readyState = 2; texture.update(); assert.equal(texture.version,1);
  assert.equal(texture.clone().image,video); assert.equal(texture.minFilter,T.LinearFilter); assert.equal(texture.generateMipmaps,false);
  const frame = new L.FramebufferTexture(8,4);
  assert.equal(frame.width,8); assert.equal(frame.magFilter,T.NearestFilter); assert.ok(frame.isFramebufferTexture && !frame.generateMipmaps);
  const image = {width:1,height:1,data:new Uint8ClampedArray([128,255,0,128])};
  assert.deepEqual([...L.ImageUtils.sRGBToLinear(image).data],[55,255,0,128]); assert.equal(image.data[0],128);
  assert.equal(L.ImageUtils.getDataURL({src:'data:image/png,foo'}),'data:image/png,foo');
  mockGlobal(t,'ImageData',class { constructor(data,width,height) { Object.assign(this,{data,width,height}); } });
  const converted = L.ImageUtils.sRGBToLinear(new ImageData(image.data,1,1));
  assert.ok(converted instanceof ImageData); assert.deepEqual([...converted.data],[55,255,0,128]);
  const u = L.TextureUtils;
  assert.deepEqual(u.contain(frame,1).repeat.toArray(),[1,2]); assert.deepEqual(frame.offset.toArray(),[0,-.5]);
  assert.deepEqual(u.cover(frame,1).repeat.toArray(),[.5,1]); assert.deepEqual(frame.offset.toArray(),[.25,0]);
  assert.deepEqual(u.fill(frame).repeat.toArray(),[1,1]); assert.deepEqual(frame.offset.toArray(),[0,0]);
  for (const [f,type,size] of [[T.RGBAFormat,T.FloatType,400],[T.RedFormat,T.ByteType,25],[T.RGFormat,T.HalfFloatType,100],[T.RGBFormat,T.UnsignedByteType,75],
    [T.BC1Format,null,32],[T.BC4Format,null,32],[T.BC7Format,null,64],[T.RGB_BPTC_SIGNED_Format,null,64],[T.RGB_ETC2_Format,null,32],
    [T.RGBA_ETC2_EAC_Format,null,64],[T.RGBA_ASTC_5x4_Format,null,32]]) assert.equal(u.getByteLength(5,5,f,type),size);
  const gl = {RGBA:6408,RGB:6407,RED:6403,HALF_FLOAT:5131,UNSIGNED_BYTE:5121,COMPRESSED_RGB8_ETC2:37492};
  const utils = new L.WebGLUtils(gl,{get:name => name === 'WEBGL_compressed_texture_s3tc_srgb' && {COMPRESSED_SRGB_ALPHA_S3TC_DXT5_EXT:35919}});
  assert.equal(utils.convert(T.HalfFloatType),5131); assert.equal(utils.convert(T.RGBAFormat),6408); assert.equal(utils.convert(T.RedFormat),6403);
  assert.equal(utils.convert(T.RGB_ETC2_Format),37492); assert.equal(utils.convert(T.BC3Format,T.SRGBColorSpace),35919); assert.equal(utils.convert(-1),null);
});

function hdr(res,pixels,magic = 'RADIANCE') {
  return Buffer.concat([Buffer.from(`#?${magic}\nFORMAT=32-bit_rle_rgbe\nEXPOSURE=2\n\n${res}\n`),Buffer.from(pixels)]);
}
test('RGBE: raw, axis reversal, old RLE, adaptive RLE, both precisions, texture settings and malformed input',async t => {
  const raw = hdr('-Y 1 +X 1',[128,64,32,130]), loader = new E.RGBELoader();
  const half = loader.parse(raw); assert.equal(half.type,T.HalfFloatType); assert.equal(half.exposure,2);
  assert.deepEqual([...half.data].map(DataUtils.fromHalfFloat),[2,1,.5,1]);
  loader.setDataType(T.FloatType);
  const old = loader.parse(hdr('+Y 1 -X 3',[128,0,0,130,1,1,1,1,32,0,0,130],'RGBE'));
  assert.deepEqual([...old.data],[.5,0,0,1,2,0,0,1,2,0,0,1]);
  const rle = loader.parse(hdr('-Y 1 +X 8',[2,2,0,8,136,128,136,64,8,0,1,2,3,4,5,6,7,136,131]));
  assert.deepEqual([...rle.data.slice(-4)],[4,2,7/32,1]);
  assert.throws(() => loader.parse(raw.subarray(0,-1)),/Truncated/);
  assert.throws(() => loader.parse(hdr('-Y 1 +X 8',[2,2,0,8,0,128])),/RLE/);
  assert.throws(() => loader.parse(Buffer.from('bad\n')),/signature/);
  mockGlobal(t,'fetch',async () => new Response(raw));
  const texture = await loader.loadAsync('image.hdr');
  assert.equal(texture.mapping,T.EquirectangularReflectionMapping); assert.equal(texture.image.data[0],2); assert.ok(texture.flipY);
});
test('RGBE: optional WASM output is detached from transient storage',async t => {
  const memory = new WebAssembly.Memory({initial:1}); let count = 0;
  await initRattleEngine({memory,rattle_alloc:() => 8,rattle_free:() => {},rattle_rgbe_data_ptr:() => 4096,rattle_rgbe_data_len:() => 4,
    rattle_parse_rgbe_hdr() { count++; new Float32Array(memory.buffer,4096,4).set([2,1,.5,1]); return 1; }});
  t.after(() => initRattleEngine(null));
  const image = new E.RGBELoader().setDataType(T.FloatType).parse(hdr('-Y 1 +X 1',[128,64,32,130]));
  new Float32Array(memory.buffer).fill(0);
  assert.equal(count,1); assert.deepEqual([...image.data],[2,1,.5,1]);
});

const i32 = value => { const b = Buffer.alloc(4); b.writeInt32LE(value); return b; };
const z = s => Buffer.from(s+'\0');
function exrFilter(raw) {
  const bytes = Buffer.concat([raw.filter((_,i) => !(i%2)),raw.filter((_,i) => i%2)]);
  for (let i=bytes.length-1;i>=1;i--) bytes[i] = bytes[i]-bytes[i-1]+128;
  return bytes;
}
function exrRLE(bytes) {
  const out = [];
  for (let i=0;i<bytes.length;) {
    let n = 1;
    while (i+n < bytes.length && n < 128 && bytes[i+n] === bytes[i]) n++;
    if (n > 1) out.push(n-1,bytes[i]);
    else {
      while (i+n < bytes.length && n < 127 && bytes[i+n] !== bytes[i+n+1]) n++;
      out.push(256-n,...bytes.subarray(i,i+n));
    }
    i += n;
  }
  return Buffer.from(out);
}
function exr(compression,pixelType,names = ['A','B','G','R']) {
  const width = 32, height = 2;
  const attr = (name,type,data) => Buffer.concat([z(name),z(type),i32(data.length),data]);
  const chlist = Buffer.concat([...names.flatMap(name => [z(name),i32(pixelType),i32(0),i32(1),i32(1)]),z('')]);
  const header = Buffer.concat([i32(0x01312f76),i32(2),attr('channels','chlist',chlist),attr('compression','compression',Buffer.from([compression])),
    attr('dataWindow','box2i',Buffer.concat([i32(2),i32(-3),i32(width+1),i32(-2)])),attr('lineOrder','lineOrder',Buffer.from([1])),z('')]);
  const values = {A:.5,B:.25,G:-1,R:4,Y:2};
  const rows = [0,1].map(y => Buffer.concat(names.map(name => {
    const x = values[name]*(y+1);
    const row = pixelType === 1 ? new Uint16Array(width).fill(DataUtils.toHalfFloat(x)) : new Float32Array(width).fill(x);
    // Leave a flat region so even the float32 fixture benefits from RLE.
    row.fill(0,8,24); return binary(row);
  })));
  const chunks = (compression === 3 ? [Buffer.concat(rows)] : rows).map((raw,i) => {
    const encoded = compression === 0 ? raw : compression === 1 ? exrRLE(exrFilter(raw)) : deflateSync(exrFilter(raw));
    if (compression) assert.ok(encoded.length < raw.length);
    return Buffer.concat([i32(i-3),i32(encoded.length),encoded]);
  });
  const table = Buffer.alloc(chunks.length*8);
  let offset = header.length+table.length;
  for (let i=chunks.length-1;i>=0;i--) { table.writeBigUInt64LE(BigInt(offset),i*8); offset += chunks[i].length; }
  return Buffer.concat([header,table,...chunks.reverse()]);
}
for (const [compression,label] of ['raw','RLE','ZIPS','ZIP'].entries()) test(`EXR: ${label} scanlines, reversed physical order, HALF/FLOAT and alpha`,async () => {
  for (const type of [1,2]) {
    const input = exr(compression,type), loader = new E.EXRLoader().setDataType(T.FloatType);
    const {width,height,data} = await loader.parse(input);
    assert.equal(width,32); assert.equal(height,2); assert.deepEqual([...data.slice(0,4)],[4,-1,.25,.5]);
    assert.deepEqual([...data.slice(-4)],[8,-2,.5,1]);
    const half = await loader.setDataType(T.HalfFloatType).parse(input);
    assert.deepEqual([...half.data.slice(0,4)].map(DataUtils.fromHalfFloat),[4,-1,.25,.5]);
  }
});
test('EXR luminance replicates to RGB and malformed files fail',() => {
  const loader = new E.EXRLoader().setDataType(T.FloatType);
  assert.deepEqual([...loader.parse(exr(0,1,['Y'])).data.slice(0,4)],[2,2,2,1]);
  assert.throws(() => loader.parse(new Uint8Array(10)),/magic/);
  assert.throws(() => loader.parse(exr(1,1).subarray(0,-4)),/scanline/);
});

test('Geometry merge supports indexed/nonindexed groups, typed data and mismatch detection',() => {
  for (const indexed of [true,false]) {
    const a = triangle(indexed), b = triangle(indexed), result = E.BufferGeometryUtils.mergeGeometries([a,b],true);
    assert.equal(result.attributes.position.count,6); assert.equal(result.groups.length,2);
    assert.deepEqual(result.groups[1],{start:3,count:3,materialIndex:1});
    if (indexed) assert.deepEqual([...result.index.array],[0,1,2,3,4,5]); else assert.equal(result.index,null);
    assert.equal(E.estimateBytesUsed(a),indexed ? 42 : 36);
    b.computeVertexNormals(); assert.equal(E.mergeGeometries([a,b]),null);
  }
  assert.equal(E.mergeGeometries([triangle(),triangle(false)]),null);
  assert.equal(E.mergeAttributes([triangle().attributes.position,triangle().index]),null);
});
test('Geometry welding, crease threshold, strip/fan conversion, interleaving and morphed values',() => {
  const cube = new T.BufferGeometry(); previewGeometry(cube,0,1,1,1);
  const welded = E.mergeVertices(cube);
  assert.equal(cube.attributes.position.count,24); assert.equal(welded.attributes.position.count,8); assert.equal(welded.index.count,36);
  const hard = E.toCreasedNormals(welded), smooth = E.toCreasedNormals(welded,Math.PI);
  assert.equal(hard.index,null); assert.equal(hard.attributes.normal.count,36);
  assert.equal([...hard.attributes.normal.array.slice(0,3)].filter(Boolean).length,1);
  assert.equal([...smooth.attributes.normal.array.slice(0,3)].filter(Boolean).length,3);
  const quad = new T.BufferGeometry().setAttribute('position',new Float32BufferAttribute([0,0,0,1,0,0,0,1,0,1,1,0],3));
  assert.deepEqual([...E.toTrianglesDrawMode(quad,T.TriangleStripDrawMode).index.array],[0,1,2,3,2,1]);
  assert.deepEqual([...E.toTrianglesDrawMode(quad,T.TriangleFanDrawMode).index.array],[0,1,2,0,2,3]);
  const [p,uv] = E.interleaveAttributes([quad.attributes.position,new Float32BufferAttribute([0,0,1,0,0,1,1,1],2)]);
  assert.equal(p.data,uv.data); assert.equal(p.data.stride,5); assert.equal(uv.getY(2),1); assert.equal(p.getX(1),1);
  quad.setAttribute('position',p).setAttribute('uv',uv); assert.equal(E.estimateBytesUsed(quad),80);
  const mesh = new T.Mesh(new L.BufferGeometryLoader().parse(geometryJSON())); mesh.morphTargetInfluences = [.75];
  assert.equal(E.computeMorphedAttributes(mesh).morphedPositionAttribute.getZ(1),.75);
});
test('Reflector projects across a translated plane, clips it and restores renderer state even on errors',() => {
  const mirror = new E.Reflector(triangle(),{textureWidth:64,textureHeight:32}); mirror.position.z = 1;
  const camera = new T.PerspectiveCamera(60,1,.1,100); camera.position.set(2,3,6); camera.lookAt(0,0,1);
  const scene = new T.Scene().add(mirror), original = {}, renderer = {target:original,xr:{enabled:true},shadowMap:{autoUpdate:true},
    getRenderTarget() { return this.target; },setRenderTarget(t) { this.target = t; },render(s,c) {
      assert.equal(s,scene); assert.equal(mirror.visible,false); assert.equal(this.target,mirror.getRenderTarget());
      assert.equal(c,mirror.virtualCamera); assert.deepEqual(c.position.toArray(),[2,3,-4]);
      const point = new T.Vector3(0,0,1).applyMatrix4(c.matrixWorldInverse).applyMatrix4(c.projectionMatrix);
      close(point.z,c.depthClip === 'zero-to-one' ? 0 : -1);
    }};
  mirror.onBeforeRender(renderer,scene,camera);
  assert.equal(renderer.target,original); assert.equal(mirror.visible,true); assert.equal(mirror.getRenderTarget().width,64);
  const uv = new T.Vector3().applyMatrix4(mirror.textureMatrix); close(uv.x,.5); close(uv.y,.5);
  renderer.render = () => { throw new Error('render failed'); };
  assert.throws(() => mirror.onBeforeRender(renderer,scene,camera),/render failed/);
  assert.equal(renderer.target,original); assert.equal(renderer.xr.enabled,true); assert.equal(renderer.shadowMap.autoUpdate,true);
  mirror.dispose(); assert.ok(mirror.material.isDisposed); assert.ok(mirror.getRenderTarget().texture.isDisposed);
});

function glbFixture() {
  const json = {asset:{version:'2.0'},buffers:[],bufferViews:[],accessors:[]}, parts = [];
  let length = 0;
  const add = (array,type,componentType = 5126,normalized = false) => {
    const bytes = binary(array), size = {SCALAR:1,VEC3:3,VEC4:4,MAT4:16}[type];
    const bufferView = json.bufferViews.push({buffer:0,byteOffset:length,byteLength:bytes.length})-1;
    const pad = (4-bytes.length%4)%4;
    parts.push(bytes,Buffer.alloc(pad)); length += bytes.length+pad;
    return json.accessors.push({type,componentType,normalized,count:array.length/size,bufferView})-1;
  };
  const vec = a => add(new Float32Array(a),'VEC3');
  const position = vec([0,0,0,1,0,0,0,1,0]), delta = vec([0,0,1,0,0,1,0,0,1]);
  const attributes = {POSITION:position,JOINTS_0:add(new Uint8Array(12),'VEC4',5121),WEIGHTS_0:add(new Uint8Array([255,0,0,0,255,0,0,0,255,0,0,0]),'VEC4',5121,true)};
  const indices = add(new Uint16Array([0,1,2]),'SCALAR',5123);
  json.meshes = [{name:'Body',primitives:[{attributes,indices,material:0,targets:[{POSITION:delta}]}],weights:[.25],extras:{targetNames:['Lift']}},
    {primitives:[{attributes:{POSITION:position},material:1}]}];
  json.skins = [{joints:[1],inverseBindMatrices:add(new Float32Array(identity),'MAT4')}];
  json.images = [{uri:'data:image/png;base64,AA=='}]; json.textures = [{source:0}];
  json.materials = [{pbrMetallicRoughness:{metallicFactor:.3,roughnessFactor:.4,baseColorFactor:[.5,.2,.3,1],baseColorTexture:{index:0,
    extensions:{KHR_texture_transform:{offset:[.1,.2],scale:[2,3],rotation:.25,texCoord:1}}}},extensions:{
    KHR_materials_clearcoat:{clearcoatFactor:.7},KHR_materials_transmission:{transmissionFactor:.6},KHR_materials_ior:{ior:1.4},
    KHR_materials_sheen:{sheenColorFactor:[.1,.2,.3]},KHR_materials_iridescence:{iridescenceFactor:.8},
    KHR_materials_anisotropy:{anisotropyStrength:.55},KHR_materials_dispersion:{dispersion:.05},KHR_materials_specular:{specularFactor:.65},
    KHR_materials_emissive_strength:{emissiveStrength:3}}},{extensions:{KHR_materials_unlit:{}}}];
  json.extensions = {KHR_lights_punctual:{lights:[{type:'point',intensity:4},{type:'directional'},{type:'spot',spot:{innerConeAngle:.2,outerConeAngle:.4}}]}};
  json.cameras = [{type:'perspective',perspective:{yfov:Math.PI/3,znear:.1}},{type:'orthographic',orthographic:{xmag:2,ymag:3,znear:.1,zfar:50}}];
  json.nodes = [{mesh:0,skin:0},{name:'joint'},{mesh:1},...[0,1,2].map(light => ({extensions:{KHR_lights_punctual:{light}}})),{camera:0},{camera:1}];
  json.scenes = [{nodes:json.nodes.map((_,i) => i)}];
  const input = add(new Float32Array([0,1]),'SCALAR');
  json.animations = [{name:'test',samplers:[{input,output:vec([0,0,0,2,4,6])},
    {input,output:add(new Float32Array([0,0,0,1,0,0,1,0]),'VEC4'),interpolation:'STEP'},
    {input,output:add(new Float32Array([0,0,2,0,1,0]),'SCALAR'),interpolation:'CUBICSPLINE'}],
    channels:['translation','rotation','weights'].map((path,sampler) => ({sampler,target:{path,node:0}}))}];
  json.buffers = [{byteLength:length}];
  const text = Buffer.from(JSON.stringify(json)), header = Buffer.concat([text,Buffer.alloc((4-text.length%4)%4,32)]);
  return Buffer.concat([Buffer.from('glTF'),i32(2),i32(28+header.length+length),i32(header.length),i32(0x4e4f534a),header,i32(length),i32(0x004e4942),...parts]);
}
test('GLB: physical and unlit materials, texture transforms, punctual lights, cameras, morphs and skinning',async () => {
  const result = await new E.GLTFLoaderV2().parseAsync(glbFixture());
  const [mesh,joint,unlit,point,sun,spot,perspective,ortho] = result.scene.children, m = mesh.material;
  assert.equal(result.scenes[0],result.scene); assert.equal(result.asset.version,'2.0'); assert.equal(result.cameras[0],perspective);
  assert.ok(mesh.isSkinnedMesh); assert.equal(mesh.skeleton.bones[0],joint); assert.ok(joint.isBone);
  assert.deepEqual(mesh.skeleton.boneInverses[0].toArray(),identity); assert.equal(mesh.geometry.attributes.skinWeight.array[0],1);
  assert.deepEqual(mesh.morphTargetInfluences,[.25]); assert.equal(mesh.morphTargetDictionary.Lift,0);
  assert.equal(mesh.geometry.morphAttributes.position[0].getZ(2),1); assert.ok(mesh.geometry.morphTargetsRelative);
  assert.ok(m.isMeshPhysicalMaterial && unlit.material.isMeshBasicMaterial); assert.equal(m.metalness,.3); assert.equal(m.roughness,.4);
  assert.equal(m.clearcoat,.7); assert.equal(m.transmission,.6); assert.equal(m.ior,1.4); assert.equal(m.sheenColor.g,.2);
  assert.equal(m.iridescence,.8); assert.equal(m.emissiveIntensity,3); assert.equal(m.anisotropy,.55); assert.equal(m.specularIntensity,.65); assert.equal(m.dispersion,.05);
  assert.equal(m.map.colorSpace,T.SRGBColorSpace); assert.equal(m.map.channel,1); assert.equal(m.map.rotation,.25);
  assert.deepEqual(m.map.offset.toArray(),[.1,.2]); assert.deepEqual(m.map.repeat.toArray(),[2,3]);
  assert.ok(point.isPointLight && sun.isDirectionalLight && spot.isSpotLight); assert.equal(spot.penumbra,.5); assert.equal(sun.target.position.z,-1);
  close(perspective.fov,60); assert.equal(ortho.top,3);
});
test('GLB tracks interpolate LINEAR, STEP and glTF CUBICSPLINE and bind through the mixer',async () => {
  const {scene,animations:[clip]} = await new E.GLTFLoaderV2().parseAsync(glbFixture());
  const [v,q,w] = clip.tracks;
  assert.ok(clip instanceof T.AnimationClip && v instanceof VectorKeyframeTrack && q instanceof QuaternionKeyframeTrack && w instanceof NumberKeyframeTrack);
  assert.deepEqual([...v.sample(.5)],[1,2,3]); assert.deepEqual([...q.sample(.9)],[0,0,0,1]);
  assert.equal(w.sample(.5)[0],.75); assert.equal(w.sample(1)[0],1); assert.ok(w.createInterpolant.isInterpolantFactoryMethodGLTFCubicSpline);
  const mixer = new AnimationMixer(scene); mixer.clipAction(clip).play(); mixer.update(.5);
  assert.deepEqual(scene.children[0].position.toArray(),[1,2,3]); close(scene.children[0].morphTargetInfluences[0],.75);
});
function sparseGLTF() {
  const bytes = Buffer.concat([binary(new Int16Array([0,0,0,7,32767,0,0,7,0,0,0,7])),Buffer.from([2,0]),binary(new Int16Array([0,32767,-32768]))]);
  return {asset:{version:'2.0'},extensionsRequired:['KHR_mesh_quantization'],buffers:[{uri:`data:application/octet-stream;base64,${bytes.toString('base64')}`,byteLength:32}],
    bufferViews:[{buffer:0,byteLength:24,byteStride:8},{buffer:0,byteOffset:24,byteLength:1},{buffer:0,byteOffset:26,byteLength:6}],
    accessors:[{bufferView:0,count:3,type:'VEC3',componentType:5122,normalized:true,sparse:{count:1,indices:{bufferView:1,componentType:5121},values:{bufferView:2}}}],
    meshes:[{primitives:[{attributes:{POSITION:0}}]}],nodes:[{mesh:0}],scenes:[{nodes:[0]}]};
}
test('glTF JSON: sparse strided signed-normalized positions, base64 URIs and plugin lifecycle',async () => {
  const calls = [], loader = new E.GLTFLoaderV2();
  const plugin = parser => ({name:'TEST',beforeRoot() { calls.push(parser.json.asset.version); },afterRoot(result) { result.userData.test = true; }});
  loader.register(plugin).register(plugin);
  const model = await new Promise((resolve,reject) => loader.parse(JSON.stringify(sparseGLTF()),'',resolve,reject));
  assert.deepEqual(calls,['2.0']); assert.equal(model.userData.test,true);
  const a = await model.parser.getDependency('accessor',0); assert.ok(a.normalized && a.array instanceof Int16Array); assert.equal(a.getZ(2),-1);
  assert.deepEqual([...model.scene.children[0].geometry.attributes.position.array],[0,0,0,1,0,0,0,1,-1]);
  loader.unregister(plugin); assert.equal((await loader.parseAsync(sparseGLTF())).userData.test,undefined);
  const bad = sparseGLTF(); bad.accessors[0].count = 8;
  await assert.rejects(loader.parseAsync(bad),/outside buffer/);
  await assert.rejects(loader.parseAsync({asset:{version:'1.0'}}),/2.0/);
});
test('glTF accessors retain all component widths and respect matrix column padding',async () => {
  const types = [Int8Array,Uint8Array,Int16Array,Uint16Array,Int32Array,Uint32Array,Float32Array];
  const doc = {asset:{version:'2.0'},buffers:[],bufferViews:[],accessors:[]};
  function add(a,type,componentType) {
    const index = doc.buffers.length;
    doc.buffers.push({uri:'data:application/octet-stream;base64,'+binary(a).toString('base64'),byteLength:a.byteLength});
    doc.bufferViews.push({buffer:index,byteLength:a.byteLength});
    doc.accessors.push({type,componentType,bufferView:index,count:1});
  }
  types.forEach((C,i) => add(new C([1,2,3,4]),'VEC4',5120+i));
  add(new Uint8Array([1,2,3,0,4,5,6,0,7,8,9,0]),'MAT3',5121);
  const {parser} = await new E.GLTFLoaderV2().parseAsync(doc);
  const attrs = await parser.getDependencies('accessor');
  types.forEach((C,i) => { assert.ok(attrs[i].array instanceof C); assert.equal(attrs[i].getW(0),4); });
  assert.deepEqual([...attrs.at(-1).array],[1,2,3,4,5,6,7,8,9]);
});

test('glTF loadAsync resolves external binary and image resources through the configured file loader',async t => {
  const doc = sparseGLTF(), bytes = Buffer.from(doc.buffers[0].uri.split(',')[1],'base64');
  doc.buffers[0].uri = 'mesh.bin'; doc.images = [{uri:'image.png'}]; doc.textures = [{source:0}];
  doc.materials = [{pbrMetallicRoughness:{baseColorTexture:{index:0}}}]; doc.meshes[0].primitives[0].material = 0;
  const calls = [];
  mockGlobal(t,'fetch',async (url,options) => {
    calls.push(url); assert.equal(options.headers.test,'yes');
    return new Response(url.endsWith('.gltf') ? JSON.stringify(doc) : bytes);
  });
  const model = await new E.GLTFLoaderV2().setPath('assets/').setRequestHeader({test:'yes'}).loadAsync('models/m.gltf');
  assert.deepEqual(calls,['assets/models/m.gltf','assets/models/mesh.bin','assets/models/image.png']);
  assert.equal(model.scene.children[0].material.map.image.data.length,32);
});
test('glTF multi-scene nodes are independent while geometry is shared, with point/line material variants',async () => {
  const doc = sparseGLTF();
  doc.materials = [{}];
  doc.meshes[0].primitives = [0,1,2,3,4].map(mode => ({mode,material:0,attributes:{POSITION:0}}));
  doc.scenes.push({nodes:[0]}); doc.scene = 1;
  const model = await new E.GLTFLoaderV2().parseAsync(doc);
  const [a,b] = model.scenes.map(s => s.children[0]);
  assert.equal(model.scene,model.scenes[1]); assert.notEqual(a,b); assert.equal(a.children[0].geometry,b.children[0].geometry);
  const [points,segments,loop,line,mesh] = b.children;
  assert.ok(points.isPoints && points.material.isPointsMaterial && segments.isLineSegments && segments.material.isLineBasicMaterial);
  assert.ok(loop.isLineLoop && line.isLine && mesh.isMesh && mesh.material.isMeshStandardMaterial);
});

test('Compression hooks decode Draco, Meshopt and KTX2 rather than silently accepting unsupported payloads',async () => {
  const doc = sparseGLTF(), p = doc.meshes[0].primitives[0], calls = [];
  p.extensions = {KHR_draco_mesh_compression:{bufferView:0,attributes:{POSITION:7}}}; p.material = 0;
  doc.extensionsRequired.push('KHR_draco_mesh_compression','KHR_texture_basisu','EXT_meshopt_compression');
  doc.images = [{uri:'data:image/ktx2;base64,AAAA'}]; doc.textures = [{extensions:{KHR_texture_basisu:{source:0}}}];
  doc.materials = [{pbrMetallicRoughness:{baseColorTexture:{index:0}}}];
  doc.bufferViews[0].extensions = {EXT_meshopt_compression:{buffer:0,byteLength:24,count:3,byteStride:8,mode:'ATTRIBUTES'}};
  const loader = new E.GLTFLoaderV2();
  await assert.rejects(loader.parseAsync(doc),/DRACO/);
  loader.setMeshoptDecoder({decodeGltfBuffer(out,n,stride,src) { calls.push('meshopt'); assert.equal(n*stride,24); out.set(src); }})
    .setDRACOLoader({decodeDracoFile(buf,done,ids) { calls.push('draco'); assert.equal(ids.position,7); assert.equal(buf.byteLength,24); done(triangle()); }})
    .setKTX2Loader({parse(buf,done) { calls.push('ktx2'); assert.equal(buf.byteLength,3); done(new T.CompressedTexture([],4,4,T.BC7Format)); }});
  const result = await loader.parseAsync(doc);
  assert.deepEqual(calls,['meshopt','draco','ktx2']); assert.equal(result.scene.children[0].material.map.format,T.BC7Format);
});
