import test from 'node:test';
import assert from 'node:assert/strict';
import * as T from '../src/scene.impl.mjs';
import { GLTFLoaderV2 } from '../src/three_extras.mjs';
import { GLTFLoader } from '../src/threejs_shim.impl.mjs';

// Assemble an actual little-endian GLB. Buffer views do not include alignment padding.
function fixture() {
  const doc = {asset:{version:'2.0'},scene:0,scenes:[{nodes:[0]}],nodes:[{mesh:0}],
    meshes:[{primitives:[]}],accessors:[],bufferViews:[],buffers:[{byteLength:0}]};
  const parts = [];
  function append(array) {
    const bytes = Buffer.from(array.buffer,array.byteOffset,array.byteLength), pad = Buffer.alloc((-bytes.length)&3);
    const byteOffset = doc.buffers[0].byteLength;
    parts.push(bytes,pad); doc.buffers[0].byteLength += bytes.length+pad.length;
    return {buffer:0,byteOffset,byteLength:bytes.length};
  }
  function view(array,fields = {}) { return doc.bufferViews.push({...append(array),...fields})-1; }
  function attribute(array,type,componentType,fields = {},byteStride) {
    const bufferView = view(array,{target:34962,byteStride});
    return doc.accessors.push({bufferView,count:3,type,componentType,...fields})-1;
  }
  function build() {
    const text = Buffer.from(JSON.stringify(doc)), json = Buffer.concat([text,Buffer.alloc((-text.length)&3,32)]);
    const header = Buffer.alloc(20), bin = Buffer.alloc(8);
    [0x46546c67,2,28+json.length+doc.buffers[0].byteLength,json.length,0x4e4f534a].forEach((v,i) => header.writeUInt32LE(v,i*4));
    bin.writeUInt32LE(doc.buffers[0].byteLength); bin.writeUInt32LE(0x004e4942,4);
    return Buffer.concat([header,json,bin,...parts]);
  }
  return {doc,append,view,attribute,build};
}
const triangle = new Float32Array([0,0,0,1,0,0,0,1,0]);
const bounds = {min:[0,0,0],max:[1,1,0]};
function close(actual,expected) {
  assert.equal(actual.length,expected.length);
  expected.forEach((n,i) => assert.ok(Math.abs(actual[i]-n)<1e-6,`[${i}]: ${actual[i]} != ${n}`));
}
function materialsGLB(materials,vertexColors = false) {
  const {doc,view,attribute,build} = fixture();
  const uv = new Float32Array([0,0,1,0,0,1]);
  const attributes = {POSITION:attribute(triangle,'VEC3',5126,bounds),
    NORMAL:attribute(new Float32Array([0,0,1,0,0,1,0,0,1]),'VEC3',5126),
    TEXCOORD_0:attribute(uv,'VEC2',5126),TEXCOORD_1:attribute(uv,'VEC2',5126)};
  if (vertexColors) attributes.COLOR_0 = attribute(new Uint8Array(12).fill(255),'VEC4',5121,{normalized:true});
  doc.materials = materials;
  doc.meshes[0].primitives = materials.map((_,material) => ({attributes,material}));
  const png = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=','base64');
  doc.images = [{bufferView:view(png),mimeType:'image/png'}]; doc.textures = [{source:0}];
  doc.extensionsUsed = [...new Set(materials.flatMap(m => Object.keys(m.extensions ?? {})))];
  if (JSON.stringify(materials).includes('KHR_texture_transform')) doc.extensionsUsed.push('KHR_texture_transform');
  return build();
}
const texture = (transform = {}) => ({index:0,extensions:{KHR_texture_transform:transform}});

test('physical GLB maps all PBR factors, color spaces and texture uses, including extension maps',async () => {
  const tex = texture({offset:[.125,.25],scale:[.5,2],texCoord:1});
  const extensions = {
    KHR_materials_ior:{ior:1.46},
    KHR_materials_specular:{specularFactor:.7,specularColorFactor:[.2,.3,.4],specularTexture:tex,specularColorTexture:tex},
    KHR_materials_clearcoat:{clearcoatFactor:.9,clearcoatRoughnessFactor:.08,clearcoatTexture:tex,
      clearcoatRoughnessTexture:tex,clearcoatNormalTexture:{...tex,scale:.3}},
    KHR_materials_sheen:{sheenColorFactor:[.4,.6,.8],sheenRoughnessFactor:.42,sheenColorTexture:tex,sheenRoughnessTexture:tex},
    KHR_materials_transmission:{transmissionFactor:.85,transmissionTexture:tex},
    KHR_materials_volume:{thicknessFactor:.125,thicknessTexture:tex,attenuationDistance:4,attenuationColor:[.9,.8,.6]},
    KHR_materials_iridescence:{iridescenceFactor:.72,iridescenceIor:1.38,iridescenceThicknessMinimum:120,
      iridescenceThicknessMaximum:320,iridescenceTexture:tex,iridescenceThicknessTexture:tex},
    KHR_materials_anisotropy:{anisotropyStrength:.4,anisotropyRotation:-.2,anisotropyTexture:tex},
    KHR_materials_dispersion:{dispersion:.15},KHR_materials_emissive_strength:{emissiveStrength:5}
  };
  const glb = materialsGLB([{extensions,pbrMetallicRoughness:{baseColorTexture:tex,metallicRoughnessTexture:tex},
    normalTexture:{...tex,scale:.6},emissiveFactor:[.1,.2,.3],emissiveTexture:tex,occlusionTexture:{...tex,strength:.45}}]);
  const {scene} = await new GLTFLoaderV2().parseAsync(glb);
  const m = scene.children[0].material;
  assert.ok(m instanceof T.MeshPhysicalMaterial);
  for (const [name,value] of Object.entries({ior:1.46,specularIntensity:.7,clearcoat:.9,clearcoatRoughness:.08,sheen:1,
    sheenRoughness:.42,transmission:.85,thickness:.125,attenuationDistance:4,iridescence:.72,iridescenceIOR:1.38,
    anisotropy:.4,anisotropyRotation:-.2,dispersion:.15,emissiveIntensity:5,aoMapIntensity:.45})) assert.equal(m[name],value,name);
  assert.deepEqual(m.iridescenceThicknessRange,[120,320]);
  assert.deepEqual(m.clearcoatNormalScale.toArray(),[.3,.3]); assert.deepEqual(m.normalScale.toArray(),[.6,.6]);
  assert.deepEqual(m.specularColor.toArray(),[.2,.3,.4]); assert.deepEqual(m.sheenColor.toArray(),[.4,.6,.8]);
  assert.deepEqual(m.attenuationColor.toArray(),[.9,.8,.6]); assert.deepEqual(m.emissive.toArray(),[.1,.2,.3]);
  const srgb = ['map','emissiveMap','sheenColorMap','specularColorMap'];
  for (const key of [...srgb,'metalnessMap','roughnessMap','normalMap','aoMap','specularIntensityMap','clearcoatMap',
    'clearcoatRoughnessMap','clearcoatNormalMap','sheenRoughnessMap','transmissionMap','thicknessMap','iridescenceMap',
    'iridescenceThicknessMap','anisotropyMap']) {
    const map = m[key];
    assert.ok(map?.isTexture,key); assert.equal(map.channel,1,key); assert.equal(map.flipY,false,key);
    assert.equal(map.colorSpace,srgb.includes(key) ? T.SRGBColorSpace : T.NoColorSpace,key);
    close(map.matrix.elements,[.5,0,0,0,2,0,.125,.25,1]);
  }
  assert.equal(m.metalnessMap,m.roughnessMap);
});

test('physical extensions promote independently; ordinary PBR, emissive strength and defaults remain distinct',async () => {
  const names = ['ior','specular','clearcoat','sheen','transmission','volume','iridescence','anisotropy','dispersion'];
  const materials = names.map(name => ({extensions:{['KHR_materials_'+name]:{}}}));
  materials.push({},{extensions:{KHR_materials_emissive_strength:{emissiveStrength:0}}},
    {extensions:{KHR_materials_sheen:{sheenColorTexture:{index:0}}}});
  const {scene} = await new GLTFLoader().parseAsync(materialsGLB(materials));
  const list = scene.children[0].children.map(mesh => mesh.material);
  names.forEach((name,i) => assert.ok(list[i].isMeshPhysicalMaterial,name));
  const [ior,spec,coat,sheen,trans,volume,irid,aniso,dispersion,standard,dark,velvet] = list;
  assert.equal(ior.ior,1.5); assert.equal(spec.specularIntensity,1); assert.deepEqual(spec.specularColor.toArray(),[1,1,1]);
  assert.equal(coat.clearcoatRoughness,0); assert.equal(sheen.sheenRoughness,0); assert.equal(velvet.sheen,1);
  assert.equal(trans.transmission,0); assert.equal(volume.attenuationDistance,Infinity); assert.deepEqual(volume.attenuationColor.toArray(),[1,1,1]);
  assert.equal(irid.iridescenceIOR,1.3); assert.deepEqual(irid.iridescenceThicknessRange,[100,400]);
  assert.equal(aniso.anisotropy,0); assert.equal(dispersion.dispersion,0);
  assert.ok(standard.isMeshStandardMaterial && !standard.isMeshPhysicalMaterial); assert.equal(standard.emissiveIntensity,1);
  assert.equal(dark.emissiveIntensity,0);
});

test('unlit GLB preserves base color, texture, vertex colors, masking and blending',async () => {
  const common = {extensions:{KHR_materials_unlit:{}},doubleSided:true,
    pbrMetallicRoughness:{baseColorFactor:[.5,.75,.25,.6],baseColorTexture:{index:0}}};
  const {scene} = await new GLTFLoaderV2().parseAsync(materialsGLB([
    {...common,alphaMode:'MASK',alphaCutoff:.35},{...common,alphaMode:'BLEND'}],true));
  const [mask,blend] = scene.children[0].children.map(mesh => mesh.material);
  for (const m of [mask,blend]) {
    assert.ok(m instanceof T.MeshBasicMaterial); assert.equal(m.vertexColors,true);
    assert.equal(m.map.colorSpace,T.SRGBColorSpace); assert.deepEqual(m.color.toArray(),[.5,.75,.25]);
    assert.equal(m.opacity,.6); assert.equal(m.side,T.DoubleSide);
  }
  assert.equal(mask.transparent,false); assert.equal(mask.alphaTest,.35);
  assert.equal(blend.transparent,true); assert.equal(blend.alphaTest,0); assert.equal(blend.depthWrite,false);
});

test('shared GLB image has independent texture transforms and initialized matrices before rendering',async () => {
  const glb = materialsGLB([{pbrMetallicRoughness:{baseColorTexture:texture({offset:[.1,.2],scale:[2,3],rotation:Math.PI/2})},
    extensions:{KHR_materials_clearcoat:{clearcoatTexture:texture({offset:[.7,.8],scale:[4,5],rotation:-Math.PI/2,texCoord:1})}},
    normalTexture:{index:0}}]);
  const {scene,parser} = await new GLTFLoaderV2().parseAsync(glb);
  const {map:a,clearcoatMap:b,normalMap:c} = scene.children[0].material;
  assert.notEqual(a,b); assert.equal(a.image,b.image); assert.equal(a.image,c.image);
  assert.deepEqual(a.offset.toArray(),[.1,.2]); assert.deepEqual(b.offset.toArray(),[.7,.8]);
  assert.deepEqual(a.repeat.toArray(),[2,3]); assert.deepEqual(b.repeat.toArray(),[4,5]);
  assert.equal(a.rotation,Math.PI/2); assert.equal(b.rotation,-Math.PI/2); assert.equal(b.channel,1);
  close(a.matrix.elements,[0,-3,0,2,0,0,.1,.2,1]); close(b.matrix.elements,[0,5,0,-4,0,0,.7,.8,1]);
  b.offset.x = .25; b.updateMatrix(); assert.equal(a.offset.x,.1);
  for (const t of [c,await parser.getDependency('texture',0)]) close(t.matrix.elements,[1,0,0,0,1,0,0,0,1]);
});

test('punctual lights inherit node transforms, including local -Z, and coexist with meshes',async () => {
  const {doc,attribute,build} = fixture();
  doc.meshes[0].primitives.push({attributes:{POSITION:attribute(triangle,'VEC3',5126,bounds)}});
  doc.extensionsUsed = ['KHR_lights_punctual'];
  doc.extensions = {KHR_lights_punctual:{lights:[{type:'directional',intensity:2,color:[.2,.6,.8]},
    {type:'point',range:12,intensity:7},{type:'spot',range:6,spot:{innerConeAngle:.1,outerConeAngle:.4}}]}};
  const light = light => ({extensions:{KHR_lights_punctual:{light}}});
  const q = Math.SQRT1_2;
  doc.nodes = [{translation:[1,2,3],children:[1,2,3]},{...light(0),rotation:[0,q,0,q]},
    {...light(1),mesh:0,translation:[4,5,6]},{...light(2),translation:[0,3,0],rotation:[q,0,0,q]}];
  const {scene} = await new GLTFLoaderV2().parseAsync(build());
  const [sun,group,spot] = scene.children[0].children, point = group.children.find(c => c.isPointLight);
  assert.ok(sun instanceof T.DirectionalLight && point instanceof T.PointLight && spot instanceof T.SpotLight);
  assert.ok(group.children.some(c => c.isMesh)); assert.deepEqual(sun.color.toArray(),[.2,.6,.8]); assert.equal(sun.intensity,2);
  assert.equal(point.distance,12); assert.equal(point.intensity,7); assert.equal(point.decay,2);
  assert.equal(spot.distance,6); assert.equal(spot.angle,.4); assert.equal(spot.penumbra,.75); assert.equal(spot.intensity,1);
  close(sun.getWorldPosition().toArray(),[1,2,3]); close(sun.target.getWorldPosition().toArray(),[0,2,3]);
  close(point.getWorldPosition().toArray(),[5,7,9]); close(spot.target.getWorldPosition().toArray(),[1,6,3]);
});

test('quantized attributes unpack signed extrema, normalized colors and raw integer UVs without changing accessors',async () => {
  const {doc,attribute,build} = fixture();
  doc.extensionsUsed = doc.extensionsRequired = ['KHR_mesh_quantization'];
  const normalized = {normalized:true};
  const attributes = {
    POSITION:attribute(new Int16Array([-32768,0,0,0,32767,0,0,0,0,16384,0,0]),'VEC3',5122,
      {...normalized,min:[-32768,0,0],max:[32767,16384,0]},8),
    NORMAL:attribute(new Int8Array([0,0,-128,0,0,0,127,0,0,0,127,0]),'VEC3',5120,normalized,4),
    TANGENT:attribute(new Int8Array([127,0,0,-127,127,0,0,127,127,0,0,127]),'VEC4',5120,normalized),
    TEXCOORD_0:attribute(new Uint16Array([0,65535,32768,1,2,3]),'VEC2',5123,normalized),
    TEXCOORD_1:attribute(new Int8Array([-128,127,0,0,-4,1,0,0,2,3,0,0]),'VEC2',5120,{},4),
    COLOR_0:attribute(new Uint8Array([255,0,128,255,0,255,0,255,0,0,255,255]),'VEC4',5121,normalized)
  };
  doc.meshes[0].primitives = [{attributes}];
  const {scene,parser} = await new GLTFLoaderV2().parseAsync(build());
  const attrs = scene.children[0].geometry.attributes;
  for (const [key,a] of Object.entries(attrs)) {
    assert.ok(a.array instanceof Float32Array,key); assert.equal(a.normalized,false,key);
  }
  close(attrs.position.array,[-1,0,0,1,0,0,0,16384/32767,0]); close(attrs.normal.array,[0,0,-1,0,0,1,0,0,1]);
  close(attrs.tangent.array,[1,0,0,-1,1,0,0,1,1,0,0,1]); close(attrs.uv1.array,[-128,127,-4,1,2,3]);
  close(attrs.uv.array,[0,1,32768/65535,1/65535,2/65535,3/65535]); close(attrs.color.array.slice(0,4),[1,0,128/255,1]);
  const raw = await parser.getDependency('accessor',attributes.POSITION);
  assert.ok(raw.array instanceof Int16Array && raw.normalized); assert.equal(raw.array[0],-32768);
});

test('all four unnormalized quantized position widths retain integer values and node dequantization transform',async () => {
  const {doc,attribute,build} = fixture();
  doc.extensionsUsed = doc.extensionsRequired = ['KHR_mesh_quantization']; doc.nodes[0].scale = [.01,.01,.01];
  const variants = [[Int8Array,5120,-120,127],[Uint8Array,5121,0,254],[Int16Array,5122,-30000,32767],[Uint16Array,5123,0,65534]];
  for (const [ArrayType,ct,lo,hi] of variants) {
    const data = new ArrayType([lo,0,0,0,hi,0,0,0,0,hi,0,0]);
    const POSITION = attribute(data,'VEC3',ct,{min:[lo,0,0],max:[hi,hi,0]},4*ArrayType.BYTES_PER_ELEMENT);
    doc.meshes[0].primitives.push({attributes:{POSITION}});
  }
  const {scene} = await new GLTFLoaderV2().parseAsync(build());
  const node = scene.children[0]; assert.deepEqual(node.scale.toArray(),[.01,.01,.01]);
  variants.forEach(([,,lo,hi],i) => {
    const {array} = node.children[i].geometry.attributes.position;
    assert.ok(array instanceof Float32Array); close(array,[lo,0,0,hi,0,0,0,hi,0]);
  });
});

// MeshoptEncoder.encodeGltfBuffer(triangleBytes,3,12,'ATTRIBUTES'), no runtime dependency.
const compressed = Buffer.from('oAAAATwAAAD//wE8AAAAfn0AAAEMAAAA/wEMAAAAfgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA==','base64');
function meshoptGLB(required = true,overrides = {}) {
  const {doc,attribute,build,append} = fixture();
  doc.extensionsUsed = ['EXT_meshopt_compression'];
  const POSITION = attribute(triangle,'VEC3',5126,bounds,12);
  doc.meshes[0].primitives.push({attributes:{POSITION}});
  if (required) {
    doc.extensionsRequired = doc.extensionsUsed;
    doc.buffers.push({byteLength:triangle.byteLength,extensions:{EXT_meshopt_compression:{fallback:true}}});
    doc.bufferViews[0].buffer = 1;
  }
  doc.bufferViews[0].extensions = {EXT_meshopt_compression:{...append(compressed),
    count:3,byteStride:12,mode:'ATTRIBUTES',...overrides}};
  return build();
}
test('required meshopt reports the registration API; optional meshopt falls back to uncompressed data',async () => {
  const loader = new GLTFLoaderV2();
  await assert.rejects(loader.parseAsync(meshoptGLB()),/EXT_meshopt_compression.*setMeshoptDecoder/);
  const {scene} = await loader.setMeshoptDecoder({supported:false}).parseAsync(meshoptGLB(false));
  close(scene.children[0].geometry.attributes.position.array,triangle);
});
test('meshopt hooks await readiness, decode the correct byte range once and accept async decoder views',async () => {
  for (const [Loader,asyncDecoder] of [[GLTFLoaderV2,false],[GLTFLoader,true]]) {
    let calls = 0, ready = false;
    const decode = (count,stride,source,mode,filter) => {
      assert.ok(ready); calls++;
      assert.deepEqual([count,stride,mode,filter],[3,12,'ATTRIBUTES','NONE']);
      assert.deepEqual(Buffer.from(source),compressed);
      const bytes = new Uint8Array(triangle.byteLength+8); bytes.set(new Uint8Array(triangle.buffer),4);
      return bytes.subarray(4,-4);
    };
    const decoder = asyncDecoder ? {async decodeGltfBufferAsync(...args) { return decode(...args); }} :
      {decodeGltfBuffer(out,...args) { out.set(decode(...args)); }};
    Object.defineProperty(decoder,'ready',{get:() => Promise.resolve().then(() => { ready = true; })});
    const loader = new Loader(); assert.equal(loader.setMeshoptDecoder(decoder),loader);
    const {scene,parser} = await loader.parseAsync(meshoptGLB());
    close(scene.children[0].geometry.attributes.position.array,triangle);
    assert.equal((await parser.getDependency('bufferView',0)).byteLength,36); assert.equal(calls,1);
  }
});
test('meshopt rejects invalid ranges, strides and short decompressed output',async () => {
  let calls = 0;
  const loader = new GLTFLoaderV2().setMeshoptDecoder({async decodeGltfBufferAsync() { calls++; return new Uint8Array(4); }});
  for (const bad of [{byteOffset:999},{byteStride:8}]) {
    await assert.rejects(loader.parseAsync(meshoptGLB(true,bad)),/Invalid EXT_meshopt_compression buffer view/);
  }
  assert.equal(calls,0);
  await assert.rejects(loader.parseAsync(meshoptGLB()),/EXT_meshopt_compression decoded length/);
  assert.equal(calls,1);
});
