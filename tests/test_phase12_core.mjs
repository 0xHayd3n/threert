// CPU contracts: no DOM, GPU, WASM or application assets required.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as T from '../src/scene.mjs';
import * as R from '../src/renderer_common.mjs';
import * as shim from '../src/threejs_shim.mjs';
import {pixelBytes, textureLevels} from '../src/programmable_common.mjs';
import {bindingPlan, reflectBindings} from '../src/webgpu_bindings.mjs';

const v = (x,y,z) => new T.Vector3(x,y,z);
const near = (actual, expected) => assert.ok(Math.abs(actual-expected) < 1e-5, `${actual} != ${expected}`);
const geometry = values => new T.BufferGeometry().setAttribute('position',new T.BufferAttribute(Float32Array.from(values),3));
const triangle = () => geometry([-1,-1,0, 1,-1,0, 0,1,0]);

test('homogeneous vectors, inverse-transpose normals and transformed bounds', () => {
  const m = new T.Matrix4().compose(v(1,2,3),new T.Quaternion(),v(2,3,4));
  const a = new T.Vector4(1,1,1,1);
  assert.deepEqual(a.clone().applyMatrix4(m).toArray(),[3,5,7,1]);
  assert.deepEqual([...a.set(1,1,1,0).applyMatrix4(m).toArray(new Float64Array(4))],[2,3,4,0]);
  near(a.normalize().length(),1);
  const shear = new T.Matrix3().getNormalMatrix({elements:new Float64Array([1,0,0,0, 2,1,0,0, 0,0,1,0, 0,0,0,1])});
  assert.equal(shear.elements[1],-2); assert.equal(shear.elements[3],0);
  const n = new T.Matrix3().getNormalMatrix(m);
  near(n.elements[4],1/3);
  assert.deepEqual([...n.clone().invert().elements],[2,0,0,0,3,0,0,0,4]);
  const b = new T.Box3().setFromPoints([v(-1,-1,-1),v(1,1,1)]);
  const transformed = b.clone().applyMatrix4(m);
  assert.deepEqual(transformed.getSize().toArray(),[4,6,8]);
  assert.deepEqual(transformed.getCenter().toArray(),[1,2,3]);
  assert.ok(b.intersectsBox(transformed) && transformed.containsPoint(v(-1,-1,-1)));
  assert.ok(new T.Box3().union(b).makeEmpty().isEmpty());
  const sphere = new T.Sphere(v(),1).applyMatrix4(m);
  assert.equal(sphere.radius,4);
  assert.ok(sphere.containsPoint(v(5,2,3)) && !sphere.intersectsSphere(new T.Sphere(v(7,2,3),1)));
  const plane = new T.Plane().setComponents(0,2,0,-6).normalize();
  assert.equal(plane.clone().distanceToPoint(v(5,7,3)),4);
});

test('both clip conventions, off-axis inverse projection and Z-up camera rays', () => {
  for (const camera of [new T.PerspectiveCamera(90,1,1,10),new T.OrthographicCamera(-1,1,1,-1,1,10)]) {
    for (const clip of ['zero-to-one','negative-one-to-one']) {
      camera.depthClip = clip; camera.updateProjectionMatrix();
      near(v(0,0,-1).applyMatrix4(camera.projectionMatrix).z,clip === 'zero-to-one' ? 0 : -1);
      near(v(0,0,-10).applyMatrix4(camera.projectionMatrix).z,1);
      const f = new T.Frustum().setFromProjectionMatrix(camera.projectionMatrix,clip);
      assert.equal(f.planes.length,6);
      for (const z of [-.8,-1.5,-11]) assert.equal(f.intersectsSphere(new T.Sphere(v(0,0,z),.05)),z === -1.5);
      assert.ok(f.intersectsBox(new T.Box3().setFromCenterAndSize(v(0,0,-2),v(1,1,1))));
      const mesh = new T.Mesh(triangle()); mesh.position.z = -2; mesh.updateMatrixWorld();
      assert.ok(f.intersectsObject(mesh)); mesh.position.x = 10; mesh.updateMatrixWorld(); assert.ok(!f.intersectsObject(mesh));
      camera.setViewOffset(100,100,50,0,50,50);
      const center = v(.5,.5,-1).applyMatrix4(camera.projectionMatrix);
      near(center.x,0); near(center.y,0); near(center.applyMatrix4(camera.projectionMatrixInverse).x,.5);
      const caster = new T.Raycaster().setFromCamera({x:0,y:0},camera);
      near(caster.ray.at(1/-caster.ray.direction.z).x,.5);
      camera.clearViewOffset(); assert.equal(camera.view,null);
    }
    camera.up.set(0,0,1); camera.position.set(0,-5,0); camera.lookAt(0,0,0);
    const caster = new T.Raycaster().setFromCamera({x:0,y:0},camera);
    near(caster.ray.direction.y,1); near(v(0,0,1).applyMatrix4(camera.matrixWorldInverse).y,1);
  }
});

test('ray intersections handle parallel slabs, inside origins and back faces', () => {
  const r = new T.Ray(v(1,0,3),v(0,0,-1)), b = new T.Box3(v(-1,-1,-1),v(1,1,1));
  assert.deepEqual(r.intersectBox(b).toArray(),[1,0,1]);
  r.origin.x = 2; assert.equal(r.intersectBox(b),null);
  r.origin.set(0,0,0); assert.equal(r.intersectBox(b).z,-1);
  assert.equal(r.intersectSphere(new T.Sphere(v(),2)).z,-2);
  assert.equal(r.intersectSphere(new T.Sphere(v(0,0,3),1)),null);
  const points = [v(-1,-1,-2),v(0,1,-2),v(1,-1,-2)];
  assert.equal(r.intersectTriangle(...points,true),null);
  const target = v(); assert.equal(r.intersectTriangle(...points,false,target),target); near(target.z,-2);
});

test('picking clips indexed material groups, respects sides/layers and reports instance IDs', () => {
  const g = triangle().setIndex([0,1,2, 0,2,1]);
  g.addGroup(0,3,0).addGroup(3,3,1);
  const materials = [new T.MeshBasicMaterial(),new T.MeshBasicMaterial({side:T.BackSide})];
  const mesh = new T.InstancedMesh(g,materials,2), parent = new T.Group().add(mesh);
  parent.position.z = -4; mesh.setMatrixAt(0,new T.Matrix4().makeTranslation(4,0,0));
  const r = new T.Raycaster(v(),v(0,0,-1));
  assert.deepEqual(r.intersectObject(parent).map(h => [h.distance,h.instanceId,h.face.materialIndex]),[[4,1,0],[4,1,1]]);
  assert.deepEqual(new T.Box3().setFromObject(parent).getSize().toArray(),[6,2,0]);
  g.setDrawRange(3,3); materials[1].side = T.FrontSide; assert.equal(r.intersectObject(parent).length,0);
  materials[1].side = T.DoubleSide; assert.equal(r.intersectObject(parent)[0].faceIndex,1);
  mesh.layers.set(7); assert.equal(r.intersectObject(parent).length,0);
  r.layers.enable(7); assert.equal(r.intersectObject(parent,false).length,0);
  assert.equal(r.intersectObject(parent).length,1); r.layers.toggle(7); assert.equal(r.intersectObject(parent).length,0);
  r.layers.enableAll().disable(0); r.far = 3; assert.equal(r.intersectObject(parent).length,0);
  r.far = 6; r.near = 5; assert.equal(r.intersectObject(parent).length,0);
  r.layers.disableAll(); assert.ok(!r.layers.test(mesh.layers));
});

test('picking combines ordinary meshes, points, line strips/segments and camera-facing sprites in distance order', () => {
  const r = new T.Raycaster().set(v(),v(0,0,-2));
  r.params.Line.threshold = r.params.Points.threshold = .1;
  const mesh = new T.Mesh(triangle()); mesh.position.z = -8;
  const points = new T.Points(geometry([0,.05,-6, 0,.5,-6]));
  const strip = geometry([-1,1,-3, -1,0,-3, 1,0,-3, 1,1,-3]);
  const line = new T.Line(strip), segments = new T.LineSegments(strip);
  assert.equal(r.intersectObject(segments).length,0);
  segments.geometry = geometry([-1,.05,-4, 1,.05,-4]);
  const sprite = new T.Sprite(); sprite.position.z = -2;
  const hits = []; assert.equal(r.intersectObjects([mesh,line,sprite,points,segments],true,hits),hits);
  assert.deepEqual(hits.map(h => h.object),[sprite,line,segments,points,mesh]);
  assert.deepEqual(hits.map(h => h.distance),[2,3,4,6,8]);
  near(hits[3].distanceToRay,.05); sprite.position.x = .6; assert.equal(r.intersectObject(sprite).length,0);
});

test('texture sources retain mips, layers, update ranges and upload versions', () => {
  const pixels = new Uint8Array(128), mips = [{data:pixels,width:8,height:8}], canvas = {width:8,height:8};
  const bc = new T.CompressedTexture(mips,8,8,T.BC1Format);
  const layers = new T.CompressedArrayTexture(mips,8,8,2,T.BC3Format);
  const data = new T.DataArrayTexture(pixels,4,4,2), dynamic = new T.CanvasTexture(canvas);
  assert.ok(bc.isCompressedTexture && layers.isCompressedArrayTexture && data.isDataArrayTexture && dynamic.isCanvasTexture);
  assert.equal(bc.mipmaps,mips); assert.equal(layers.image.depth,2); assert.equal(data.data,pixels);
  assert.equal(dynamic.image,canvas); assert.equal(dynamic.version,1);
  layers.addLayerUpdate(1).addLayerUpdate(1); assert.deepEqual([...layers.layerUpdates],[1]);
  layers.clearLayerUpdates(); assert.equal(layers.layerUpdates.size,0);
  for (const t of [bc,layers,data,dynamic,new T.Texture(),new T.DataTexture(pixels,4,8),new T.CubeTexture()]) {
    assert.ok(t.isTexture && t instanceof T.Texture);
    const prev = t.version; t.addUpdateRange(3,7); t.needsUpdate = true; t.needsUpdate = false;
    assert.equal(t.version,prev+1); assert.deepEqual(t.updateRanges,[{start:3,count:7}]);
    t.clearUpdateRanges(); assert.equal(t.updateRanges.length,0);
    t.dispose(); t.dispose(); assert.ok(t.isDisposed);
  }
});

test('Data3DTexture defaults, independent clones and shim exports', () => {
  for (const name of ['Data3DTexture','UnsignedByteType','HalfFloatType','FloatType','R16FFormat','RGBA32FFormat','float32ToFloat16Array']) {
    assert.ok(T[name]); assert.equal(shim[name],T[name]);
  }
  assert.deepEqual([T.UnsignedByteType,T.HalfFloatType,T.FloatType,T.R16FFormat,T.RGBA32FFormat],[1009,1016,1015,'r16float','rgba32float']);
  const volume = new T.Data3DTexture();
  assert.ok(volume.isData3DTexture && volume instanceof T.Texture && !volume.isDataArrayTexture);
  assert.deepEqual(volume.image,{data:null,width:1,height:1,depth:1});
  assert.deepEqual([volume.generateMipmaps,volume.unpackAlignment,volume.type,volume.minFilter,volume.magFilter],
    [false,1,T.UnsignedByteType,T.LinearFilter,T.LinearFilter]);
  assert.deepEqual([volume.wrapS,volume.wrapT,volume.wrapR],Array(3).fill(T.RepeatWrapping));
  volume.wrapR = T.MirroredRepeatWrapping; volume.type = T.HalfFloatType; volume.data = Uint16Array.of(1,2,3,4);
  volume.needsUpdate = true;
  const copy = volume.clone();
  assert.deepEqual(copy.image,volume.image); assert.equal(copy.wrapR,volume.wrapR); assert.equal(copy.type,T.HalfFloatType);
  assert.equal(volume.version,1); assert.equal(copy.version,0);
  copy.data[0] = 7; copy.dispose(); assert.equal(volume.data[0],1); assert.ok(!volume.isDisposed);
});

test('binary16 conversion rounds ties to even and handles subnormals, overflow and special values', () => {
  const input = Float32Array.of(99,0,-0,1,-2,.5,.25,2**-14,2**-24,2**-25,3*2**-25,1+2**-11,1+3*2**-11,65504,65520,Infinity,-Infinity,NaN);
  const half = T.float32ToFloat16Array(input.subarray(1));
  assert.ok(half instanceof Uint16Array);
  assert.deepEqual([...half.slice(0,-1)],[0,0x8000,0x3c00,0xc000,0x3800,0x3400,0x0400,1,0,2,0x3c00,0x3c02,0x7bff,0x7c00,0x7c00,0xfc00]);
  assert.ok((half.at(-1)&0x7fff)>0x7c00);
});

test('2D, array and volume upload layouts pack float sources once and retain WASM half views', () => {
  for (const [format,n] of [[T.R16FFormat,1],[T.RG16FFormat,2],[T.RGBA16FFormat,4]]) {
    assert.equal(pixelBytes[format],2*n);
    for (const Type of [T.DataTexture,T.DataArrayTexture,T.Data3DTexture]) {
      const dims = Type===T.DataTexture ? [3,2] : [3,2,2], length = dims.reduce((a,b) => a*b,n);
      const floats = new Float32Array(length).fill(2), bits = new Uint16Array(length+1).subarray(1).fill(0x4000);
      const a = new Type(floats,...dims,format), b = new Type(bits,...dims,format);
      assert.equal(a.type,T.HalfFloatType); assert.equal(b.type,T.HalfFloatType);
      assert.deepEqual(textureLevels(a,[]).levels[0].data,bits); assert.equal(a.image.data,floats);
      assert.equal(textureLevels(b,[]).levels[0].data,bits);
    }
  }
  const floats = Float32Array.of(2,1,.25,1), tex = new T.DataTexture(floats,1,1,T.RGBAFormat,T.FloatType);
  assert.equal(textureLevels(tex,[]).format,T.RGBA32FFormat); assert.equal(textureLevels(tex,[]).levels[0].data,floats);
  tex.type = T.HalfFloatType; assert.equal(textureLevels(tex,[]).format,T.RGBA16FFormat);
  assert.equal(new T.Texture({data:floats}).type,T.FloatType);
  assert.equal(new T.DataTexture(new Uint8Array(4),1,1).type,T.UnsignedByteType);
  assert.throws(() => textureLevels(new T.Data3DTexture(new Uint8Array(3),1,1,1),[]),RangeError);
});

test('WGSL reflection distinguishes sampled 3D textures from array layers', () => {
  const entries = reflectBindings(`@group(0) @binding(0) var vol: texture_3d < f32 >;
    @group(0) @binding(1) var layers: texture_2d_array<f32>;
    fn dims()->u32 {return textureDimensions(vol).z+textureNumLayers(layers);}`);
  assert.deepEqual(entries.map(e => e.texture),[{viewDimension:'3d',sampleType:'float'},{viewDimension:'2d-array',sampleType:'float'}]);
});

test('float32 volume sampling only forces nearest on its own sampler when filtering is unavailable', () => {
  const entries = reflectBindings(`@group(0) @binding(0) var volume:texture_3d<f32>;
    @group(0) @binding(1) var lut:texture_2d<f32>;
    @group(0) @binding(2) var a:sampler; @group(0) @binding(3) var b:sampler;
    @fragment fn fs()->@location(0) vec4f{return textureSample(volume,a,vec3f(.5))+textureSample(lut,b,vec2f(.5));}`);
  const device = {features:new Set()}, values = {volume:new T.Data3DTexture(null,1,1,1,T.RGBA32FFormat),
    lut:new T.DataTexture(null,1,1,T.RGBA16FFormat)};
  const plan = bindingPlan(device,entries,values);
  assert.deepEqual([...plan.nearest],[entries[2]]); assert.equal(plan.resolved.get(entries[2]),values.volume);
  assert.equal(plan.resolved.get(entries[3]),values.lut);
  device.features.add('float32-filterable');
  const filterable = bindingPlan(device,entries,values);
  assert.equal(filterable.nearest.size,0); assert.notEqual(filterable.key,plan.key);
  const empty = bindingPlan(device,entries,{lut:values.lut}).resolved.get(entries[0]);
  assert.ok(empty.isData3DTexture); assert.deepEqual(empty.image,{data:new Uint8Array(4),width:1,height:1,depth:1});
});

test('render targets clone independently, resize and swap history without aliasing depth', () => {
  const depth = new T.DepthTexture(16,8,T.Depth32FloatFormat);
  const a = new T.RenderTarget(16,8,{format:T.RGBA16FFormat,samples:4,depthTexture:depth,stencilBuffer:true});
  assert.ok(a.isRenderTarget && depth.isDepthTexture && a instanceof T.RenderTarget);
  const sharedDepth = new T.DepthTexture(16,8,T.Depth32FloatFormat);
  const borrowed = new T.WebGLRenderTarget(16,8,{depthTexture:sharedDepth});
  borrowed.dispose(); assert.ok(borrowed.isDisposed && !sharedDepth.isDisposed); sharedDepth.dispose();
  const pair = new T.PingPongTarget(a), b = pair.write;
  assert.equal(a,pair.read); assert.notEqual(b.texture,a.texture); assert.notEqual(depth,b.depthTexture);
  assert.equal(b.texture.format,T.RGBA16FFormat); assert.equal(b.samples,4); assert.ok(b.stencilBuffer);
  pair.swap(); assert.equal(pair.read,b); assert.equal(pair.write,a);
  pair.setSize(32,16); assert.equal(depth.width,32); assert.equal(b.texture.image.height,16);
  const version = depth.version; assert.ok(version > 0); a.setSize(32,16); assert.equal(depth.version,version);
  pair.dispose(); assert.ok(depth.isDisposed && a.texture.isDisposed && b.isDisposed && b.depthTexture.isDisposed);
});

test('frame graph orders passes, clears selected attachments and restores target after failure', () => {
  const log = [], renderer = {
    beginFrame() { log.push('begin'); }, endFrame() { log.push('end'); },
    getRenderTarget:() => 'previous', setRenderTarget(t) { log.push(t); }, clear(...flags) { log.push(flags); }
  };
  const graph = new T.FrameGraph();
  graph.beginFrame(renderer).addPass({name:'depth',target:'shadow',clearDepth:true,execute(r,pass) {
    assert.equal(r,renderer); log.push(pass.name);
  }}).addPass({name:'scene',target:null,clearColor:true,clearStencil:true,execute:() => log.push('scene')});
  graph.run(); graph.endFrame();
  assert.deepEqual(log,['begin','shadow',[false,true,false],'depth',null,[true,false,true],'scene','previous','end']);
  graph.beginFrame(renderer).addPass({target:'tmp',execute() { throw new Error('aborted'); }});
  assert.throws(() => graph.run(),/aborted/); assert.equal(log.at(-1),'previous'); graph.endFrame();
});

test('programmable material clones preserve FXO state but isolate uniforms, layouts and extra passes', () => {
  const map = new T.Texture(), pass = new T.ShaderMaterial({stencilWrite:true,stencilZPass:T.ReplaceStencilOp});
  const source = new T.RawShaderMaterial({vertexShader:'VERT',fragmentShader:'FRAG',wgsl:{vertex:'vs',fragment:'fs'},
    uniforms:{p:{value:v(1,2,3)},tex:{value:map},bones:{value:new Float32Array([1,2])}},defines:{SKIN:1},
    vertexLayout:[{name:'joints',location:2,format:'uint16x4',offset:32,stepMode:'vertex'}],extraPasses:[pass],
    blending:T.AdditiveBlending,depthFunc:T.GreaterEqualDepth,polygonOffset:true,side:T.DoubleSide});
  source.needsUpdate = true; source.needsUpdate = false; assert.equal(source.version,1);
  const copy = source.clone();
  assert.ok(copy.isShaderMaterial && copy.isRawShaderMaterial && !pass.isRawShaderMaterial);
  assert.equal(copy.blending,T.AdditiveBlending); assert.equal(copy.depthFunc,T.GreaterEqualDepth);
  assert.equal(copy.extraPasses[0].stencilZPass,T.ReplaceStencilOp);
  assert.notEqual(copy.uniforms.tex.value,map); assert.equal(copy.uniforms.tex.value.source,map.source);
  copy.wgsl.vertex = 'other'; copy.uniforms.bones.value[0] = 9; copy.uniforms.p.value.x = 9;
  copy.defines.SKIN = 2; copy.vertexLayout[0].offset = 0; copy.extraPasses[0].stencilWrite = false;
  assert.deepEqual([source.wgsl.vertex,source.uniforms.bones.value[0],source.uniforms.p.value.x,source.defines.SKIN,
    source.vertexLayout[0].offset,pass.stencilWrite],['vs',1,1,1,32,true]);
  copy.dispose(); copy.dispose(); assert.ok(copy.isDisposed && !source.isDisposed && !map.isDisposed);
});

test('shader families prefer explicit names, then predicates and exact GLSL identities', () => {
  const registry = new T.ShaderFamilyRegistry();
  registry.register('stock',T.simple({vert:'A',frag:'B',wgsl:'stock-code'}))
    .register('effect',{match:m => !!m.defines.FXO}).register('named',{wgsl:'named-code'});
  assert.deepEqual(registry.list(),['stock','effect','named']);
  const mat = new T.ShaderMaterial({vertexShader:'A',fragmentShader:'B'});
  assert.equal(registry.match(mat).name,'stock');
  mat.fragmentShader += ' '; assert.equal(registry.match(mat),null);
  mat.defines.FXO = 1; assert.equal(registry.match(mat).name,'effect');
  mat.userData.shaderFamily = 'named'; assert.equal(registry.match(mat).name,'named');
  mat.wgsl = 'stock'; assert.equal(registry.match(mat).wgsl,'stock-code');
  assert.ok(registry.unregister('stock')); assert.equal(registry.match(mat).name,'named');
  const spec = T.ShaderFamilyRegistry.simple({name:'other',glsl:{vertex:'C',fragment:'D'}});
  assert.ok(spec.match({vertexShader:'C',fragmentShader:'D'}));
});

test('5,123 CPU nodes resolve to 24 draw-local matrices independent of hierarchy size', () => {
  const nodes = Array.from({length:5123},() => new T.Bone());
  nodes.forEach((node,i) => {
    node.position.x = 1;
    if (i) nodes[(i-1)>>1].add(node);
  });
  nodes[5122].position.y = 42; nodes[0].updateMatrixWorld();
  const world = new Float64Array(16*nodes.length);
  nodes.forEach((node,i) => node.matrixWorld.toArray(world,16*i));
  const map = Uint32Array.from({length:24},(_,i) => i ? i-1 : 5122), palette = new T.CompactSkinPalette(map);
  const gpu = palette.update(world);
  assert.ok(gpu instanceof Float32Array); assert.equal(gpu.length,384);
  assert.deepEqual([...gpu.slice(12,16)],[13,42,0,1]); assert.equal(gpu[28],1);
  nodes[5122].matrixWorld.elements[13] = 7;
  assert.equal(palette.update(nodes.map(b => b.matrixWorld)),gpu); assert.equal(gpu[13],7);
  assert.equal(new T.CompactSkinPalette(map,56).update(world).length,896);
  assert.throws(() => new T.CompactSkinPalette(new Uint32Array(25)),RangeError);
  assert.throws(() => new T.CompactSkinPalette(map,57),RangeError);
  assert.throws(() => palette.update(world.subarray(0,16)),RangeError);
});

test('96-texel skin atlas tracks adjacent rows once and retains disjoint spans', () => {
  const atlas = new T.InstancedSkinAtlas(8), row = new Float32Array(384);
  assert.deepEqual([atlas.width,atlas.height,atlas.data.length],[96,8,3072]);
  for (const i of [4,6,3,3,1,2]) atlas.updateRow(i,row.fill(i));
  assert.deepEqual(atlas.consumeDirtyRanges(),[{start:1,count:4},{start:6,count:1}]);
  assert.deepEqual(atlas.consumeDirtyRanges(),[]);
  assert.equal(atlas.data[5*384-1],4); assert.equal(atlas.data[5*384],0);
  assert.throws(() => atlas.updateRow(8,row),RangeError);
  assert.throws(() => atlas.updateRow(0,row.subarray(1)),RangeError);
});

test('scene clones retain shared assets; opt-out detaches, legacy and explicit recursive cleanup dispose once', () => {
  const map = new T.Texture(), fx = new T.ShaderMaterial({uniforms:{map:{value:map}}});
  const g = triangle(), m = new T.ShaderMaterial({extraPasses:[fx]});
  const scene = new T.Scene(), mesh = new T.InstancedMesh(g,m,2);
  mesh.layers.set(2); mesh.userData.id = 42; mesh.position.x = 3; mesh.frustumCulled = false;
  scene.add(mesh,new T.Mesh(g,m));
  const clone = scene.clone(), other = clone.children[0];
  assert.equal(scene.clone(false).children.length,0);
  assert.ok(other.isInstancedMesh && other.parent === clone && other.layers.test(mesh.layers));
  assert.equal(other.geometry,g); assert.equal(other.material,m); assert.equal(other.userData.id,42);
  other.position.x = 7; other.instanceMatrix.array[0] = 5; assert.equal(mesh.position.x,3); assert.equal(mesh.instanceMatrix.array[0],1);
  scene.dispose({shared:true}); assert.equal(mesh.parent,null); assert.equal(scene.children.length,0);
  new T.Scene().add(mesh).dispose({recursive:false});
  assert.ok(!g.isDisposed && !m.isDisposed && !map.isDisposed);
  const a = {}, b = {}, released = [];
  g.onDispose(a,() => released.push('a')); g.onDispose(b,() => released.push('b')); map.onDispose(a,() => released.push('map'));
  T.releaseSharedResources(a,[g,m,g]); T.releaseSharedResources(a,[g,m]);
  assert.deepEqual(released,['a','map']); assert.ok(!g.isDisposed && !map.isDisposed);
  clone.dispose({recursive:true}); clone.dispose();
  assert.ok(g.isDisposed && m.isDisposed && fx.isDisposed && map.isDisposed);
  assert.deepEqual(released,['a','map','b']);
  const legacy = new T.Mesh(); new T.Scene().add(legacy).dispose();
  assert.ok(legacy.geometry.isDisposed && legacy.material.isDisposed && !legacy.parent);
});

test('renderer telemetry reset, capability overrides and worker canvas options', () => {
  const info = R.createRendererInfo();
  assert.deepEqual(info.render,{frame:0,calls:0,triangles:0,points:0,lines:0});
  assert.deepEqual(info.memory,{geometries:0,textures:0,buffers:0}); assert.ok(info.autoReset);
  Object.assign(info.render,{frame:7,calls:8,triangles:2,points:4,lines:2});
  info.memory.textures = 5; info.programs.push('program'); info.reset();
  assert.deepEqual(info.render,{frame:7,calls:0,triangles:0,points:0,lines:0});
  assert.equal(info.memory.textures,5); assert.equal(info.programs.length,1);
  const caps = R.createCapabilities('webgpu',{maxArrayLayers:2048,compressedTextures:[T.BC7Format],timestampQuery:true});
  assert.ok(caps.isWebGPU && !caps.isWebGL2 && caps.timestampQuery);
  assert.equal(caps.maxArrayLayers,2048); assert.deepEqual(caps.compressedTextures,[T.BC7Format]);
  assert.ok(R.createCapabilities('webgl2').isWebGL2);
  const defaults = R.normalizeCanvasOptions();
  assert.deepEqual([defaults.alpha,defaults.premultipliedAlpha,defaults.preserveDrawingBuffer,defaults.offscreenCanvas],[false,true,false,false]);
  const original = globalThis.OffscreenCanvas;
  try {
    globalThis.OffscreenCanvas = class {};
    const canvas = new OffscreenCanvas(), opts = R.normalizeCanvasOptions({canvas,alpha:true,premultipliedAlpha:false,preserveDrawingBuffer:true});
    assert.ok(opts.offscreenCanvas && opts.alpha && !opts.premultipliedAlpha && opts.preserveDrawingBuffer);
    assert.equal(opts.canvas,canvas); assert.ok(R.createCapabilities('webgl2').offscreenCanvas);
  } finally {
    if (original === undefined) delete globalThis.OffscreenCanvas;
    else globalThis.OffscreenCanvas = original;
  }
});

test('collector clips grouped shader draws, invokes hooks, filters layers and isolates the legacy draw list', () => {
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(), renderer = {};
  const geometry = new T.InstancedBufferGeometry().setAttribute('position',triangle().getAttribute('position'));
  const attr = new T.InstancedBufferAttribute(new Float32Array(8),4,false,2);
  assert.equal(geometry.instanceCount,Infinity); assert.equal(attr.meshPerAttribute,2);
  geometry.setAttribute('tint',attr).setIndex([0,1,2,0,2,1,0,1,2]); geometry.instanceCount = 3;
  geometry.addGroup(0,6,0).addGroup(6,3,1).setDrawRange(3,6);
  const mesh = new T.Mesh(geometry,[new T.ShaderMaterial(),new T.RawShaderMaterial()]);
  const hooks = [];
  mesh.onBeforeRender = function(r,s,c,g,m,group) {
    assert.equal(this,mesh); assert.equal(r,renderer); assert.equal(s,scene); assert.equal(c,camera); assert.equal(g,geometry);
    hooks.push([m,group]);
  };
  const p = new T.Points(triangle()), line = new T.LineSegments(triangle()), sprite = new T.Sprite();
  const regular = new T.Mesh(triangle()), hidden = new T.Group().add(mesh,p,line,sprite);
  hidden.layers.set(5); regular.layers.set(2); scene.add(hidden,regular);
  const f = R.collectScene(scene,camera,renderer);
  assert.deepEqual(f.shaderDraws.map(d => [d.start,d.count,d.instanceCount,d.materialIndex]),[[3,3,3,0],[6,3,3,1]]);
  assert.deepEqual(hooks,[[mesh.material[0],geometry.groups[0]],[mesh.material[1],geometry.groups[1]]]);
  assert.deepEqual(f.all,[]); assert.deepEqual(f.points,[p]); assert.deepEqual(f.lines,[line]); assert.deepEqual(f.sprites,[sprite]);
  geometry.clearGroups().deleteAttribute('tint'); assert.equal(geometry.getAttribute('tint'),undefined);
  camera.layers.set(2);
  const legacy = R.frameFor(scene,camera,false);
  assert.deepEqual(legacy.all,[regular]); assert.equal(legacy.info.drawCalls,1); assert.equal(legacy.info.triangles,1);
  assert.equal(legacy.points.length+legacy.lines.length+legacy.sprites.length+legacy.shaderDraws.length,0);
  assert.equal(hooks.length,2);
});

test('custom vertex layouts can omit the position attribute and mix shader and built-in groups', () => {
  const g = new T.BufferGeometry().setAttribute('clipXY',new T.BufferAttribute(new Float32Array(12),2));
  const m = new T.RawShaderMaterial({vertexLayout:[{name:'clipXY',location:0,format:'float32x2',offset:0,stepMode:'vertex'}]});
  const mesh = new T.Mesh(g,m), scene = new T.Scene().add(mesh), camera = new T.OrthographicCamera();
  assert.equal(R.collectScene(scene,camera).shaderDraws[0].count,6);
  g.addGroup(0,3,0).addGroup(3,3,1);
  mesh.material = [m,new T.MeshBasicMaterial()];
  const frame = R.collectScene(scene,camera);
  assert.equal(frame.shaderDraws[0].count,3); assert.equal(frame.groupedDraws[0].start,3);
});
