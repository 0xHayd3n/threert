import test from 'node:test';
import assert from 'node:assert/strict';
import * as C from '../src/three_constants.mjs';
import * as U from '../src/three_core_utils.mjs';
import * as P from '../src/three_curves.mjs';
import * as G from '../src/three_geometry_ext.mjs';
import * as H from '../src/three_helpers.mjs';
import * as S from '../src/scene.mjs';
import { previewGeometry } from '../src/fallback_geometry.mjs';

const v2 = (x,y) => new S.Vector2(x,y), v3 = (x,y,z) => new S.Vector3(x,y,z);
const close = (a,b,eps = 1e-6) => assert.ok(Math.abs(a-b) <= eps,`${a} != ${b} ± ${eps}`);
function near(actual,expected,eps) {
  const values = actual.toArray?.() ?? actual;
  assert.equal(values.length,expected.length); values.forEach((x,i) => close(x,expected[i],eps));
}
const cube = () => previewGeometry(new S.BufferGeometry(),0,2,2,2);

test('r169 constants: complete public value table, including spelling aliases',() => {
  const expected = {
    REVISION:'169',MOUSE:{LEFT:0,MIDDLE:1,RIGHT:2,ROTATE:0,DOLLY:1,PAN:2},TOUCH:{ROTATE:0,PAN:1,DOLLY_PAN:2,DOLLY_ROTATE:3},
    EqualDepth:4,GreaterDepth:6,NotEqualDepth:7,InvertStencilOp:5386,
    NoColorSpace:'',SRGBColorSpace:'srgb',LinearSRGBColorSpace:'srgb-linear',DisplayP3ColorSpace:'display-p3',
    LinearDisplayP3ColorSpace:'display-p3-linear',LinearTransfer:'linear',SRGBTransfer:'srgb',Rec709Primaries:'rec709',P3Primaries:'p3',
    CubeUVReflectionMapping:306,CustomToneMapping:5,NeutralToneMapping:7,UnsignedInt248Type:1020,UnsignedInt5999Type:35902,
    RGB_ETC1_Format:36196,RGB_ETC2_Format:37492,RGBA_ETC2_EAC_Format:37496,RGBA_BPTC_Format:36492,
    GLSL1:'100',GLSL3:'300 es',AttachedBindMode:'attached',DetachedBindMode:'detached'
  };
  function sequence(start,names) { names.split(/\s+/).forEach((name,i) => { expected[name] = start+i; }); }
  sequence(100,'AddEquation SubtractEquation ReverseSubtractEquation MinEquation MaxEquation');
  sequence(200,`ZeroFactor OneFactor SrcColorFactor OneMinusSrcColorFactor SrcAlphaFactor OneMinusSrcAlphaFactor
    DstAlphaFactor OneMinusDstAlphaFactor DstColorFactor OneMinusDstColorFactor SrcAlphaSaturateFactor
    ConstantColorFactor OneMinusConstantColorFactor ConstantAlphaFactor OneMinusConstantAlphaFactor`);
  sequence(0,'CullFaceNone CullFaceBack CullFaceFront CullFaceFrontBack');
  sequence(512,'NeverCompare LessCompare EqualCompare LessEqualCompare GreaterCompare NotEqualCompare GreaterEqualCompare AlwaysCompare');
  sequence(512,'NeverStencilFunc LessStencilFunc EqualStencilFunc LessEqualStencilFunc GreaterStencilFunc NotEqualStencilFunc GreaterEqualStencilFunc');
  sequence(7682,'IncrementStencilOp DecrementStencilOp'); sequence(34055,'IncrementWrapStencilOp DecrementWrapStencilOp');
  sequence(300,'UVMapping CubeReflectionMapping CubeRefractionMapping EquirectangularReflectionMapping EquirectangularRefractionMapping');
  sequence(1004,'NearestMipmapNearestFilter NearestMipmapLinearFilter'); sequence(1004,'NearestMipMapNearestFilter NearestMipMapLinearFilter');
  sequence(1007,'LinearMipMapNearestFilter LinearMipMapLinearFilter'); sequence(1007,'LinearMipmapNearestFilter');
  sequence(0,'MultiplyOperation MixOperation AddOperation'); sequence(3200,'BasicDepthPacking RGBADepthPacking RGBDepthPacking RGDepthPacking');
  sequence(0,'TangentSpaceNormalMap ObjectSpaceNormalMap'); sequence(0,'BasicShadowMap PCFShadowMap PCFSoftShadowMap VSMShadowMap');
  sequence(1010,'ByteType ShortType UnsignedShortType IntType UnsignedIntType'); sequence(1017,'UnsignedShort4444Type UnsignedShort5551Type');
  sequence(1021,'AlphaFormat RGBFormat'); sequence(1024,'LuminanceFormat LuminanceAlphaFormat');
  sequence(1029,'RedIntegerFormat RGFormat RGIntegerFormat RGBIntegerFormat RGBAIntegerFormat');
  sequence(33776,'RGB_S3TC_DXT1_Format RGBA_S3TC_DXT1_Format RGBA_S3TC_DXT3_Format RGBA_S3TC_DXT5_Format');
  sequence(35840,'RGB_PVRTC_4BPPV1_Format RGB_PVRTC_2BPPV1_Format RGBA_PVRTC_4BPPV1_Format RGBA_PVRTC_2BPPV1_Format');
  '4x4 5x4 5x5 6x5 6x6 8x5 8x6 8x8 10x5 10x6 10x8 10x10 12x10 12x12'.split(' ').forEach((size,i) => {
    expected[`RGBA_ASTC_${size}_Format`] = 37808+i;
  });
  sequence(36494,'RGB_BPTC_SIGNED_Format RGB_BPTC_UNSIGNED_Format');
  sequence(36283,'RED_RGTC1_Format SIGNED_RED_RGTC1_Format RED_GREEN_RGTC2_Format SIGNED_RED_GREEN_RGTC2_Format');
  for (const [i,prefix] of ['Stream','Static','Dynamic'].entries()) sequence(35040+4*i,`${prefix}DrawUsage ${prefix}ReadUsage ${prefix}CopyUsage`);
  sequence(0,'TrianglesDrawMode TriangleStripDrawMode TriangleFanDrawMode'); sequence(2000,'WebGLCoordinateSystem WebGPUCoordinateSystem');
  sequence(2200,'LoopOnce LoopRepeat LoopPingPong'); sequence(2300,'InterpolateDiscrete InterpolateLinear InterpolateSmooth');
  sequence(2400,'ZeroCurvatureEnding ZeroSlopeEnding WrapAroundEnding'); sequence(2500,'NormalAnimationBlendMode AdditiveAnimationBlendMode');
  assert.equal(Object.keys(expected).length,166);
  assert.deepEqual({...C},expected);
  for (const [name,value] of Object.entries(expected)) if (name in S) assert.deepEqual(S[name],value,name);
});

test('EventDispatcher snapshots listeners and resets event.target on error',() => {
  const emitter = new U.EventDispatcher(), seen = [], event = {type:'change'};
  function a(e) {
    assert.equal(this,emitter); assert.equal(e.target,this); seen.push('a');
    this.removeEventListener('change',b); this.addEventListener('change',c);
  }
  const b = () => seen.push('b'), c = () => seen.push('c');
  for (const fn of [a,a,b]) emitter.addEventListener('change',fn);
  assert.ok(emitter.hasEventListener('change',b)); emitter.dispatchEvent(event); emitter.dispatchEvent(event);
  assert.deepEqual(seen,['a','b','a','c']); assert.equal(event.target,null); assert.ok(!emitter.hasEventListener('change',b));
  emitter.addEventListener('change',() => { throw Error('stop'); });
  assert.throws(() => emitter.dispatchEvent(event),/stop/); assert.equal(event.target,null);
});
test('Clock: delta seconds, stop freezes and start resets',t => {
  let now = 1000; t.mock.method(performance,'now',() => now);
  const clock = new U.Clock(); assert.equal(clock.getDelta(),0); assert.equal(clock.startTime,1000);
  now += 125; close(clock.getDelta(),.125); now += 375; clock.stop(); now += 500;
  close(clock.getElapsedTime(),.5); assert.equal(clock.autoStart,false); assert.equal(clock.running,false);
  clock.start(); assert.equal(clock.getElapsedTime(),0); assert.equal(new U.Clock(false).getDelta(),0);
});
test('MathUtils: interpolation, normalization, seeded stream and all proper Euler orders',() => {
  const m = U.MathUtils;
  assert.match(m.generateUUID(),/^[\da-f]{8}-[\da-f]{4}-4[\da-f]{3}-[89ab][\da-f]{3}-[\da-f]{12}$/);
  assert.equal(m.clamp(-2,0,1),0); assert.equal(m.euclideanModulo(-1,7),6); close(m.mapLinear(1,0,4,2,6),3);
  close(m.inverseLerp(1,2,1.25),.25); close(m.inverseLerp(1,1,4),0); close(m.lerp(-1,3,.25),0);
  close(m.damp(0,1,Math.LN2,1),.5); close(m.pingpong(-1.25),.75); close(m.smoothstep(.25,0,1),.15625);
  close(m.smootherstep(.25,0,1),.103515625); close(m.degToRad(180),Math.PI); close(m.radToDeg(Math.PI/2),90);
  close(m.seededRandom(42),.6011037519201636); const next = m.seededRandom(); m.seededRandom(42); close(m.seededRandom(),next);
  assert.equal(m.randInt(3,3),3); close(m.randFloat(4,4),4); assert.ok(Math.abs(m.randFloatSpread(10)) <= 5);
  assert.ok(m.isPowerOfTwo(256) && !m.isPowerOfTwo(0)); assert.equal(m.ceilPowerOfTwo(9),16); assert.equal(m.floorPowerOfTwo(9),8);
  assert.equal(m.normalize(1,new Uint32Array()),4294967295); assert.equal(m.denormalize(-128,new Int8Array()),-1);
  const axes = {X:v3(1,0,0),Y:v3(0,1,0),Z:v3(0,0,1)};
  for (const order of ['XYX','XZX','YXY','YZY','ZXZ','ZYZ']) {
    const ref = new S.Quaternion(), q = new S.Quaternion(), angles = [.9,.7,-.4];
    angles.forEach((a,i) => ref.multiply(new S.Quaternion().setFromAxisAngle(axes[order[i]],a)));
    m.setQuaternionFromProperEuler(q,...angles,order);
    for (const k of 'xyzw') close(q[k],ref[k]);
  }
});
test('ColorManagement converts linear/sRGB and Display P3, including custom definitions',() => {
  const m = U.ColorManagement, color = new S.Color(.5,.5,.5);
  m.toWorkingColorSpace(color,C.SRGBColorSpace); close(color.r,.21404114); m.fromWorkingColorSpace(color,C.SRGBColorSpace); close(color.g,.5);
  color.setRGB(1,0,0); m.convert(color,C.LinearSRGBColorSpace,C.LinearDisplayP3ColorSpace);
  near(color,[.8224621,.0331941,.0170827]); m.convert(color,C.LinearDisplayP3ColorSpace,C.LinearSRGBColorSpace); near(color,[1,0,0]);
  m.convert(color,C.NoColorSpace,C.SRGBColorSpace); near(color,[1,0,0]);
  assert.equal(m.getPrimaries(C.DisplayP3ColorSpace),'p3'); assert.equal(m.getTransfer(C.NoColorSpace),'linear');
  near(m.getLuminanceCoefficients(v3()),[.2126,.7152,.0722]); assert.throws(() => { m.workingColorSpace = C.SRGBColorSpace; });
  try {
    m.workingColorSpace = C.LinearDisplayP3ColorSpace;
    near(m.getLuminanceCoefficients(v3()),[.2289,.6917,.0793]);
    m.define({custom:{...m.spaces[C.LinearSRGBColorSpace],toReference:c => c.multiplyScalar(.5)}});
    m.convert(color,'custom',C.LinearSRGBColorSpace); close(color.r,.5);
    m.enabled = false; m.convert(color,'custom',C.LinearSRGBColorSpace); close(color.r,.5);
  } finally { m.enabled = true; m.workingColorSpace = C.LinearSRGBColorSpace; delete m.spaces.custom; }
});
test('DataUtils round trips every binary16 value, preserving signed zero and infinities',() => {
  const {toHalfFloat:pack,fromHalfFloat:unpack} = U.DataUtils;
  for (let i=0;i<65536;i++) {
    const x = unpack(i);
    if ((i&0x7fff)>0x7c00) assert.ok(Number.isNaN(x)); else assert.equal(pack(x),i);
  }
  assert.equal(pack(1),0x3c00); assert.equal(pack(65504),0x7bff); assert.equal(pack(2**-24),1);
  assert.equal(pack(1+2**-11),0x3c00); assert.equal(pack(1+3*2**-11),0x3c02); assert.ok(Object.is(unpack(0x8000),-0));
});
test('Source serializes typed and cube data, caches in meta and versions writes',() => {
  const src = new U.Source({width:1,height:1,data:new Uint8Array([7,8,9,10])}), meta = {};
  assert.ok(src.isSource && src.dataReady); src.needsUpdate = false; src.needsUpdate = true; assert.equal(src.version,1);
  const json = src.toJSON(meta); assert.equal(src.toJSON(meta),json); assert.equal(json.uuid,src.uuid);
  assert.deepEqual(json.url,{width:1,height:1,type:'Uint8Array',data:[7,8,9,10]});
  assert.deepEqual(new U.Source([{src:'left'},{src:'right'}]).toJSON().url,['left','right']);
});
test('Fog and FogExp2 clone color independently and serialize encoded hex values',() => {
  const fog = new U.Fog(0x234567,3,8), exp = new U.FogExp2(0xfd1221,.35);
  assert.ok(fog.isFog && exp.isFogExp2); fog.name = 'haze';
  assert.deepEqual(fog.toJSON(),{type:'Fog',name:'haze',color:0x234567,near:3,far:8});
  assert.deepEqual(exp.toJSON(),{type:'FogExp2',name:'',color:0xfd1221,density:.35});
  for (const f of [fog,exp]) { const g = f.clone(); g.color.set(0); assert.notEqual(g.toJSON().color,f.toJSON().color); }
});
test('Uniforms and groups: deep clones, disposal event and merge precedence',() => {
  const u = new U.Uniform(v3(1,2,3)), group = new U.UniformsGroup().setName('view').setUsage(C.StreamDrawUsage).add(u).add([u]);
  const [copy] = U.UniformsUtils.cloneUniformsGroups([group]);
  assert.notEqual(copy.id,group.id); assert.equal(copy.name,'view'); assert.equal(copy.usage,35040);
  copy.uniforms[0].value.x = 9; copy.uniforms[1][0].value.z = 0; near(u.value,[1,2,3]);
  group.remove(u); assert.equal(group.uniforms.length,1);
  let calls = 0; group.addEventListener('dispose',() => calls++); group.dispose(); assert.equal(calls,1);
  const merged = U.UniformsUtils.merge([U.UniformsLib.fog,U.UniformsLib.common,{opacity:{value:.2}}]);
  assert.equal(merged.opacity.value,.2); const cloned = U.UniformsUtils.clone(merged);
  cloned.fogColor.value.set(0); near(merged.fogColor.value,[1,1,1]);
  assert.notEqual(merged.mapTransform.value,U.UniformsLib.common.mapTransform.value);
});
test('ShaderLib provides concrete shader pairs and independent standard uniform blocks',() => {
  for (const key of 'common fog lights points bumpmap normalmap roughnessmap metalnessmap emissivemap aomap lightmap envmap'.split(' ')) {
    assert.ok(Object.keys(U.UniformsLib[key]).length); for (const entry of Object.values(U.UniformsLib[key])) assert.ok('value' in entry);
  }
  for (const key of 'basic lambert phong standard physical toon matcap points dashed depth normal sprite background backgroundCube equirect'.split(' ')) {
    const shader = U.ShaderLib[key]; assert.ok(Object.keys(shader.uniforms).length);
    assert.match(shader.vertexShader,/gl_Position\s*=/); assert.match(shader.fragmentShader,/gl_FragColor\s*=/);
    assert.equal(shader.vertexShader,U.ShaderChunk[key+'_vert']); assert.equal(shader.fragmentShader,U.ShaderChunk[key+'_frag']);
  }
  const material = new S.ShaderMaterial(U.ShaderLib.standard);
  assert.equal(material.uniforms.roughness.value,1); assert.ok('direction' in material.uniforms.directionalLights.properties);
  assert.equal(U.ShaderLib.physical.uniforms.transmission.value,0); assert.equal(U.ShaderLib.physical.uniforms.transmissionSamplerMap.value,null);
  assert.notEqual(U.ShaderLib.phong.uniforms.diffuse.value,U.ShaderLib.basic.uniforms.diffuse.value);
});

test('Box2: empty, bounds, projection, expansion and set operations',() => {
  const b = new U.Box2(); assert.ok(b.isEmpty()); near(b.getCenter(),[0,0]);
  b.setFromPoints([v2(2,3),v2(-2,0),v2(1,-3)]); near(b.getSize(),[4,6]); near(b.getParameter(v2(1,0)),[.75,.5]);
  assert.ok(b.equals(new U.Box2().setFromCenterAndSize(v2(),v2(4,6)))); near(b.clampPoint(v2(5,9)),[2,3]);
  close(b.distanceToPoint(v2(-5,7)),5); assert.ok(b.clone().expandByScalar(2).containsBox(b));
  assert.ok(b.clone().expandByVector(v2(1,1)).containsPoint(v2(3,4)));
  const other = b.clone().translate(v2(4,1)); assert.ok(b.intersectsBox(other)); near(b.clone().intersect(other).getSize(),[0,5]);
  near(b.clone().union(other).getSize(),[8,7]); assert.ok(b.intersect(other.translate(v2(1,0))).isEmpty());
});
test('Matrix2 column-major storage, inverse, transpose and singular matrix',() => {
  const m = new U.Matrix2(1,2,3,4); assert.ok(m.isMatrix2); near(m,[1,3,2,4]); close(m.determinant(),-2);
  near(m.clone().multiply(m.clone().invert()),[1,0,0,1]); near(m.clone().transpose().multiplyScalar(2),[2,4,6,8]);
  near(new U.Matrix2().fromArray(m.toArray([7],1),1),[1,3,2,4]); near(m.set(2,4,1,2).invert(),[0,0,0,0]); near(m.identity(),[1,0,0,1]);
});
test('Line3 closest point and transforms',() => {
  const line = new U.Line3(v3(),v3(3,4,0)); close(line.distance(),5); close(line.distanceSq(),25);
  near(line.delta(),[3,4,0]); near(line.getCenter(),[1.5,2,0]); close(line.closestPointToPointParameter(v3(6,8,2),false),2);
  near(line.closestPointToPoint(v3(6,8,2),true),[3,4,0]); assert.ok(line.clone().equals(line));
  near(line.applyMatrix4(new S.Matrix4().makeTranslation(1,0,2)).at(.5),[2.5,2,2]);
});
test('Triangle barycentrics, interpolation, plane, edge projection and SAT intersection',() => {
  const tri = new U.Triangle(v3(),v3(2,0,0),v3(0,2,0)), p = v3(.5,1,0);
  close(tri.getArea(),2); near(tri.getMidpoint(),[2/3,2/3,0]); near(tri.getNormal(),[0,0,1]); near(tri.getBarycoord(p),[.25,.25,.5]);
  near(tri.getInterpolation(p,v2(),v2(4,0),v2(0,4)),[1,2]); assert.ok(tri.containsPoint(p)); assert.ok(tri.isFrontFacing(v3(0,0,-1)));
  close(tri.getPlane().distanceToPoint(v3(1,1,2)),2); near(tri.closestPointToPoint(v3(2,2,4)),[1,1,0]);
  near(tri.closestPointToPoint(v3(.5,1,5)),[.5,1,0]);
  assert.ok(tri.intersectsBox(new S.Box3(v3(.2,.2,-1),v3(.5,.5,1))));
  assert.ok(!tri.intersectsBox(new S.Box3(v3(1.2,1.2,-1),v3(2,2,1))));
  const attr = new S.BufferAttribute(Float32Array.of(0,0,0,2,0,0,0,2,0),3);
  assert.ok(new U.Triangle().setFromAttributeAndIndices(attr,0,1,2).equals(tri));
  assert.ok(tri.clone().setFromPointsAndIndices([tri.c,tri.a,tri.b],1,2,0).equals(tri));
  assert.equal(new U.Triangle().getBarycoord(p),null); near(new U.Triangle().closestPointToPoint(p),[0,0,0]);
});
test('Spherical, Cylindrical and spherical harmonic radiance / irradiance',() => {
  const s = new U.Spherical().setFromVector3(v3(3,4,0)); close(s.radius,5); close(s.phi,Math.acos(.8)); close(s.theta,Math.PI/2);
  close(s.clone().setFromCartesianCoords(0,0,0).makeSafe().phi,1e-6);
  const cyl = new U.Cylindrical().setFromCartesianCoords(3,7,4).clone(); close(cyl.radius,5); close(cyl.theta,Math.atan2(3,4)); close(cyl.y,7);
  const sh = new U.SphericalHarmonics3(), z = v3(0,0,1); sh.coefficients[0].set(1,0,0); sh.coefficients[2].set(0,2,0);
  near(sh.getAt(z),[.282095,.977206,0]); near(sh.getIrradianceAt(z),[.886227,2.046656,0]);
  near(U.SphericalHarmonics3.getBasisAt(z),[.282095,0,.488603,0,0,0,.630784,0,0]);
  const copy = new U.SphericalHarmonics3().fromArray(sh.toArray([],3),3); assert.ok(copy.equals(sh));
  assert.ok(sh.clone().zero().addScaledSH(sh,2).scale(.5).equals(sh)); assert.ok(copy.add(sh).lerp(new U.SphericalHarmonics3(),.5).equals(sh));
});

test('Curve caches, distance mapping, tangent and spaced samples on non-uniform parameterization',() => {
  class SquareTime extends P.Curve { getPoint(t,out = v2()) { return out.set(t*t,0); } }
  const curve = new SquareTime(), lengths = curve.getLengths(); assert.equal(curve.getLengths(),lengths);
  close(curve.getLength(),1); close(curve.getUtoTmapping(0,.25),.5); near(curve.getPointAt(.25),[.25,0]);
  near(curve.getSpacedPoints(4).map(p => p.x),[0,.25,.5,.75,1],1e-5); near(curve.getTangentAt(.2),[1,0]);
  curve.updateArcLengths(); assert.notEqual(curve.getLengths(),lengths);
});
test('Line and Bezier families: endpoints, exact midpoint, targets, clone and JSON round trip',() => {
  const pairs = [
    [new P.LineCurve(v2(),v2(2,4)),[1,2]], [new P.LineCurve3(v3(),v3(2,4,6)),[1,2,3]],
    [new P.QuadraticBezierCurve(v2(),v2(1,2),v2(2,0)),[1,1]],
    [new P.QuadraticBezierCurve3(v3(),v3(1,2,3),v3(2,0,0)),[1,1,1.5]],
    [new P.CubicBezierCurve(v2(),v2(0,4),v2(4,4),v2(4,0)),[2,3]],
    [new P.CubicBezierCurve3(v3(),v3(0,4,2),v3(4,4,2),v3(4,0,0)),[2,3,1.5]]
  ];
  for (const [curve,expected] of pairs) {
    const target = expected.length === 3 ? v3() : v2(); assert.equal(curve.getPoint(.5,target),target); near(target,expected);
    near(curve.getPoint(0),expected.map(() => 0)); assert.ok(curve.getLength()>0); assert.equal(curve.getPoints(7).length,8);
    const copy = curve.clone(); assert.notEqual(copy.v1,curve.v1); near(copy.getPoint(.5),expected);
    near(new curve.constructor().fromJSON(curve.toJSON()).getPoint(.5),expected);
  }
});
test('CurvePath joins unequal segments by length, closes and serializes 2D and 3D paths',() => {
  const path = new P.CurvePath().add(new P.LineCurve(v2(),v2(3,0))).add(new P.LineCurve(v2(3,0),v2(3,1)));
  assert.deepEqual(path.getCurveLengths(),[3,4]); near(path.getPoint(.5),[2,0]); assert.equal(path.getPoints().length,3);
  path.closePath(); near(path.getPoint(1),[0,0]); close(path.clone().getLength(),4+Math.sqrt(10));
  const flat = new P.CurvePath().fromJSON(path.toJSON()); near(flat.getSpacedPoints(4).at(-1),[0,0]);
  const p3 = new P.CurvePath().add(new P.LineCurve3(v3(),v3(0,0,2))).closePath(); assert.ok(p3.curves[1].isLineCurve3);
});
test('Spline and Catmull-Rom variants: knots, repeated points, closed transport frames and tension',() => {
  const spline = new P.SplineCurve([v2(),v2(1,2),v2(4,0)]); near(spline.getPoint(.5),[1,2]); near(spline.clone().getPoint(1),[4,0]);
  const points = [v3(1,0,0),v3(0,2,0),v3(-1,0,1),v3(0,-1,0)];
  const samples = [];
  for (const type of ['centripetal','chordal','catmullrom']) {
    const curve = new P.CatmullRomCurve3(points,true,type,.25); near(curve.getPoint(1),[1,0,0]); near(curve.getPoint(.25),[0,2,0]);
    samples.push(curve.getPoint(.4).x); near(new P.CatmullRomCurve3().fromJSON(curve.toJSON()).getPoint(.4),curve.getPoint(.4).toArray());
    const {tangents,normals,binormals} = curve.computeFrenetFrames(50,true);
    for (let i=0;i<=50;i++) {
      close(tangents[i].dot(normals[i]),0,1e-5); close(normals[i].length(),1); close(binormals[i].length(),1);
      near(tangents[i].clone().cross(normals[i]),binormals[i].toArray());
    }
    near(normals[50],normals[0].toArray(),.004);
  }
  assert.equal(new Set(samples).size,3);
  const repeated = new P.CatmullRomCurve3([points[0],points[0],points[1]]);
  assert.ok(repeated.getPoints(12).every(p => Number.isFinite(p.length())));
  const line = new P.CatmullRomCurve3([v3(),v3(3,2,1)]); near(line.getPoint(.5),[1.5,1,.5]);
});
test('Ellipse, arc and Path relative commands preserve current point and orientation',() => {
  const arc = new P.ArcCurve(1,2,2,0,Math.PI,true); near(arc.getPoint(.5),[1,0]); close(arc.getLength(),2*Math.PI,1e-4);
  const ellipse = new P.EllipseCurve(2,3,3,1,0,2*Math.PI,false,Math.PI/2); near(ellipse.getPoint(0),[2,6]);
  near(ellipse.clone().getPoint(.25),[1,3]); near(new P.EllipseCurve(1,0,1,1,0,0,true).getPoint(.5),[2,0]);
  const p = new P.Path().moveTo(1,1).lineTo(2,1).quadraticCurveTo(3,1,3,2).bezierCurveTo(3,3,2,3,2,4).splineThru([v2(3,5),v2(4,4)]);
  p.arc(1,0,1,Math.PI,2*Math.PI); near(p.currentPoint,[6,4]); p.ellipse(0,0,1,2,0,Math.PI/2,false,0); near(p.currentPoint,[6,6]);
  p.absarc(0,0,1,0,Math.PI); p.absellipse(1,0,2,3,0,Math.PI,false,0); near(p.currentPoint,[-1,0]);
  const restored = new P.Path().fromJSON(p.toJSON()); near(restored.currentPoint,[-1,0]); close(restored.getLength(),p.getLength());
});
function shapeWithHole() {
  const shape = new P.Shape([v2(),v2(6,0),v2(6,6),v2(3,6),v2(3,3),v2(0,3),v2()]);
  shape.holes.push(new P.Path([v2(1,1),v2(2,1),v2(2,2),v2(1,2),v2(1,1)])); return shape;
}
function triangleArea(vertices,faces) {
  return faces.reduce((sum,face) => {
    const area = P.ShapeUtils.area(face.map(i => vertices[i])); assert.ok(area>0); return sum+area;
  },0);
}
test('ShapeUtils: concavity, winding reversal, closed endpoints and multiple holes',() => {
  const shape = shapeWithHole(), copy = new P.Shape().fromJSON(shape.toJSON());
  assert.equal(copy.uuid,shape.uuid); assert.notEqual(shape.clone().holes[0],shape.holes[0]); assert.equal(copy.getPointsHoles().length,1);
  for (const reverse of [true,false]) {
    const {shape:outer,holes} = copy.extractPoints(); if (reverse) outer.reverse();
    assert.equal(P.ShapeUtils.isClockWise(outer),reverse);
    const faces = P.ShapeUtils.triangulateShape(outer,holes); close(triangleArea(outer.concat(...holes),faces),26);
    holes.push([v2(4,4),v2(4,5),v2(5,5),v2(5,4)]);
    close(triangleArea(outer.concat(...holes),P.ShapeUtils.triangulateShape(outer,holes)),25);
  }
});
test('ShapePath assigns holes by containment even when contours are out of order',() => {
  const path = new P.ShapePath().moveTo(1,1).lineTo(2,1).lineTo(2,2).lineTo(1,2)
    .moveTo(10,0).lineTo(10,4).lineTo(14,4).lineTo(14,0)
    .moveTo(0,0).lineTo(0,4).lineTo(4,4).lineTo(4,0);
  const shapes = path.toShapes(); assert.equal(shapes.length,2); assert.deepEqual(shapes.map(s => s.holes.length),[0,1]);
  assert.equal(path.toShapes(false,true).length,3);
  const curved = new P.ShapePath().moveTo(0,0).quadraticCurveTo(0,1,1,1).bezierCurveTo(2,1,2,0,1,0).splineThru([v2()]);
  assert.ok(curved.toShapes()[0].getPoints().length>12);
});

test('typed attributes: integer normalization, half-float storage, mutation, clone and instancing',() => {
  const kinds = [Int8Array,Int16Array,Int32Array,Uint8Array,Uint8ClampedArray,Uint16Array,Uint32Array,Float32Array];
  for (const T of kinds) {
    const Type = G[T.name.replace('Array','BufferAttribute')], attr = new Type(8,4,true);
    assert.ok(attr instanceof S.BufferAttribute && attr.array instanceof T); assert.equal(attr.count,2);
    attr.setXYZW(1,1,.5,.25,0); close(attr.getX(1),1); close(attr.getY(1),.5,.005); close(attr.getZ(1),.25,.005);
    attr.copyAt(0,attr,1).setW(0,1); close(attr.getW(0),1); attr.needsUpdate = true; assert.equal(attr.version,1);
    const clone = attr.setUsage(C.DynamicDrawUsage).clone(); assert.equal(clone.usage,35048); assert.notEqual(clone.array,attr.array);
    if (T.name.startsWith('Int')) { attr.setX(0,-1); close(attr.getX(0),-1); }
  }
  const half = new G.Float16BufferAttribute([0x3c00,0,0,0],4); assert.equal(half.getX(0),1); half.setXYZW(0,1.5,-2,.25,.5);
  near([half.getX(0),half.getY(0),half.getZ(0),half.getW(0)],[1.5,-2,.25,.5]); assert.equal(half.array[1],0xc000);
  const instance = new S.InstancedBufferAttribute(new Float32Array(6),3,false,4); assert.equal(instance.meshPerAttribute,4);
});
test('interleaved attributes share version, honor stride, transform vectors and clone with or without context',() => {
  const data = new G.InterleavedBuffer(Float32Array.of(7,1,0,0,8,0,1,0),4);
  const pos = new G.InterleavedBufferAttribute(data,3,1), id = new G.InterleavedBufferAttribute(data,1,0);
  pos.applyMatrix4(new S.Matrix4().makeTranslation(2,3,4)); near(data.array,[7,3,3,4,8,2,4,4]);
  pos.setXYZ(0,0,3,4).applyNormalMatrix(new S.Matrix3()); close(pos.getY(0),.6);
  pos.transformDirection(new S.Matrix4().makeTranslation(3,4,5)); close(pos.getZ(0),.8);
  pos.needsUpdate = true; assert.equal(id.version,1); const context = {}, cloned = pos.clone(context);
  assert.equal(id.clone(context).data,cloned.data); assert.notEqual(cloned.array,data.array); assert.equal(pos.clone().array.length,6);
  const inst = new G.InstancedInterleavedBuffer(new Uint8Array(8),4,3); assert.equal(inst.clone().meshPerAttribute,3);
  const colors = new G.InterleavedBufferAttribute(inst,4,0,true); colors.setXYZW(0,1,.5,0,1).setXY(1,.25,1).setW(1,.5);
  assert.equal(inst.array[1],128); close(colors.getW(1),.5,.002); assert.equal(colors.getZ(0),0);
  inst.addUpdateRange(0,4); assert.equal(inst.updateRanges.length,1); inst.clearUpdateRanges(); assert.equal(inst.updateRanges.length,0);
  const buffer = {}, gl = new G.GLBufferAttribute(null,0,0,0,0).setBuffer(buffer).setType(5126,4).setItemSize(3).setCount(7);
  gl.needsUpdate = true; assert.equal(gl.buffer,buffer); assert.equal(gl.count,7); assert.equal(gl.version,1); assert.equal(gl.elementSize,4);
});
function meshData(g) {
  const {position,normal,uv} = g.attributes;
  assert.ok(g instanceof S.BufferGeometry && position.count>0); assert.equal(normal.count,position.count); assert.equal(uv.count,position.count);
  for (const attr of [position,normal,uv]) assert.ok(attr.array.every(Number.isFinite));
  if (g.index) assert.ok(g.index.array.every(i => i<position.count));
  return Array.from({length:position.count},(_,i) => v3().fromArray(position.array,i*3));
}
test('Polyhedra tessellate each face, project to radius and preserve outward normals',() => {
  const custom = new G.PolyhedronGeometry([1,0,0,0,1,0,0,0,1],[0,1,2],2,2);
  assert.equal(meshData(custom).length,27);
  for (const [T,faces,edges] of [[G.TetrahedronGeometry,4,6],[G.OctahedronGeometry,8,12],[G.DodecahedronGeometry,36,30]]) {
    for (const detail of [0,1,2]) {
      const g = new T(2,detail), points = meshData(g); assert.equal(points.length,3*faces*(detail+1)**2);
      points.forEach((p,i) => {
        const n = v3().fromArray(g.attributes.normal.array,i*3); close(p.length(),2); close(n.length(),1); assert.ok(n.dot(p)>0);
      });
      if (!detail) assert.equal(new G.EdgesGeometry(g).attributes.position.count,2*edges);
    }
  }
});
test('CircleGeometry: partial arc, center UV and triangle indices',() => {
  const g = new G.CircleGeometry(2,8,Math.PI/2,Math.PI), points = meshData(g); assert.equal(points.length,10);
  near(points[1],[0,2,0]); near(points.at(-1),[0,-2,0]); near(g.attributes.uv.array.slice(0,2),[.5,.5]); assert.equal(g.index.count,24);
});
test('EdgesGeometry and WireframeGeometry weld seams, reject diagonals and threshold dihedral angles',() => {
  const box = cube(); assert.equal(new G.EdgesGeometry(box).attributes.position.count,24);
  assert.equal(new G.WireframeGeometry(box).attributes.position.count,36); assert.equal(new G.EdgesGeometry(box,91).attributes.position.count,0);
  const fold = new S.BufferGeometry().setAttribute('position',new G.Float32BufferAttribute([0,0,0,1,0,0,0,1,0,0,-1,1],3)).setIndex([0,1,2,1,0,3]);
  assert.equal(new G.EdgesGeometry(fold,44).attributes.position.count,10);
  assert.equal(new G.EdgesGeometry(fold,46).attributes.position.count,8); assert.equal(new G.WireframeGeometry(fold).attributes.position.count,10);
});
test('ShapeGeometry supports holes, indexed triangles and groups for multiple shapes',() => {
  const shape = shapeWithHole(), single = new G.ShapeGeometry(shape), points = meshData(single), faces = [];
  for (let i=0;i<single.index.count;i+=3) faces.push(Array.from(single.index.array.slice(i,i+3)));
  close(triangleArea(points,faces),26);
  const pair = new G.ShapeGeometry([shape,shape.clone()]); assert.equal(meshData(pair).length,2*points.length);
  assert.equal(pair.groups.length,2); assert.equal(pair.groups[1].start,single.index.count); assert.equal(pair.groups[1].materialIndex,1);
});
test('ShapeGeometry default triangle and curved annulus converge with increasing curve segments',() => {
  assert.equal(meshData(new G.ShapeGeometry()).length,3);
  const ring = new P.Shape().absarc(0,0,3,0,Math.PI*2);
  ring.holes.push(new P.Path().absarc(0,0,1,0,Math.PI*2));
  for (const n of [4,16,32]) {
    const geometry = new G.ShapeGeometry(ring,n), points = meshData(geometry), triangles = [];
    for (let i=0;i<geometry.index.count;i+=3) triangles.push(Array.from(geometry.index.array.slice(i,i+3)));
    assert.equal(points.length,4*n); close(triangleArea(points,triangles),8*n*Math.sin(Math.PI/n),2e-6);
  }
});
test('Extrusion: signed volume, hole wall winding, steps, bevel extent and group offsets',() => {
  const shape = shapeWithHole(), g = G.buildExtrudeGeometry(shape,{depth:3,steps:2,bevelEnabled:false}), points = meshData(g);
  let volume = 0;
  for (let i=0;i<points.length;i+=3) volume += points[i].dot(points[i+1].clone().cross(points[i+2]))/6;
  close(volume,78); assert.equal(g.groups[1].count,10*2*6); assert.ok(points.some(p => p.z===1.5));
  const beveled = G.buildExtrudeGeometry([shape,shape.clone()],{depth:2,bevelThickness:.1,bevelSize:.05,bevelSegments:2});
  const box = new S.Box3().setFromPoints(meshData(beveled)); near(box.min,[-.05,-.05,-.1]); near(box.max,[6.05,6.05,2.1]);
  assert.equal(beveled.groups.length,4); assert.equal(beveled.groups[3].count,10*5*6);
});

test('Camera inverse and direction, ArrayCamera and stereo off-axis projection',() => {
  const camera = new H.Camera(); camera.position.set(1,2,3); camera.lookAt(2,2,3); camera.add(new S.Group()); camera.updateMatrixWorld();
  near(camera.getWorldDirection(),[1,0,0]); near(camera.matrixWorldInverse.clone().multiply(camera.matrixWorld),new S.Matrix4().toArray());
  assert.equal(camera.coordinateSystem,C.WebGLCoordinateSystem); assert.equal(camera.clone().children.length,1);
  assert.notEqual(camera.clone(false).projectionMatrix,camera.projectionMatrix);
  const main = new S.PerspectiveCamera(60,2,.1,100), stereo = new H.StereoCamera();
  main.position.set(0,1,5); main.focus = 5; stereo.aspect = .5; stereo.update(main);
  const array = new H.ArrayCamera([stereo.cameraL,stereo.cameraR]); assert.ok(array.isArrayCamera && array.isPerspectiveCamera);
  close(stereo.cameraR.matrixWorld.elements[12]-stereo.cameraL.matrixWorld.elements[12],stereo.eyeSep);
  assert.ok(stereo.cameraL.projectionMatrix.elements[8]>0); assert.ok(stereo.cameraR.projectionMatrix.elements[8]<0);
  for (const eye of array.cameras) near(v3(0,1,0).applyMatrix4(eye.matrixWorldInverse).applyMatrix4(eye.projectionMatrix).toArray().slice(0,2),[0,0]);
});
test('LOD sorted selection, zoom, hysteresis, removal, copy and raycast forwarding',() => {
  const lod = new H.LOD(), a = new S.Group(), b = new S.Group(), c = new S.Group(), camera = new S.PerspectiveCamera();
  lod.addLevel(c,20).addLevel(a,0).addLevel(b,-10,.2); assert.equal(lod.getObjectForDistance(1),a);
  for (const [distance,level] of [[0,0],[9,0],[10,1],[9,1],[7,0],[25,2]]) {
    camera.position.z = distance; lod.update(camera); assert.equal(lod.getCurrentLevel(),level);
    assert.deepEqual([a,b,c].map(o => o.visible),[0,1,2].map(i => i===level));
  }
  camera.zoom = 2; lod.update(camera); assert.equal(lod.getCurrentLevel(),1);
  b.raycast = (_,out) => out.push(b); const hits = []; lod.raycast(new S.Raycaster(v3(0,0,12)),hits); assert.equal(hits[0],b);
  const copy = lod.clone(); assert.equal(copy.levels.length,3); assert.notEqual(copy.levels[0].object,a);
  assert.ok(lod.removeLevel(10)); assert.equal(b.parent,null); assert.ok(!lod.removeLevel(10));
});
test('LineLoop and dashed material keep base flags and override scale and gap',() => {
  const m = new H.LineDashedMaterial({dashSize:4,scale:2,gapSize:.5,color:0xff0000}), line = new H.LineLoop(cube(),m);
  assert.ok(line.isLineLoop && line.isLine && m.isLineBasicMaterial && m.isLineDashedMaterial);
  near([m.dashSize,m.scale,m.gapSize],[4,2,.5]); near(m.color,[1,0,0]); assert.equal(new H.LineDashedMaterial().dashSize,3);
});
function checkHelper(helper) {
  helper.update(); helper.updateMatrixWorld();
  const meshes = [];
  helper.traverse(node => {
    if (!node.geometry) return;
    const {position,color} = node.geometry.attributes;
    assert.ok(position.count>0 && position.array.every(Number.isFinite),helper.type);
    if (color) assert.equal(color.count,position.count);
    assert.ok(node.geometry.boundingSphere.radius>0,helper.type); meshes.push(node);
  });
  assert.ok(meshes.length,helper.type);
  const box = new S.Box3().setFromObject(helper); assert.ok(!box.isEmpty() && box.getSize().length()>0,helper.type);
  helper.dispose(); helper.dispose();
  for (const node of meshes) assert.ok(node.geometry.isDisposed && node.material.isDisposed);
  return box;
}
test('AxesHelper, GridHelper, PolarGridHelper and ArrowHelper produce bounded, disposable geometry',() => {
  const axes = new H.AxesHelper(3).setColors(0xff0000,0xff00,0xff); near(checkHelper(axes).max,[3,3,3]);
  const grid = new H.GridHelper(8,4); assert.equal(grid.geometry.attributes.position.count,20); near(checkHelper(grid).min,[-4,0,-4]);
  const polar = new H.PolarGridHelper(2,8,4,16); assert.equal(polar.geometry.attributes.position.count,144); near(checkHelper(polar).max,[2,0,2]);
  const arrow = new H.ArrowHelper(v3(0,-1,0),v3(1,0,0),3); arrow.setLength(4,1,.5).setDirection(v3(1,0,0)).setColor(0x00ff00);
  near(arrow.cone.material.color,[0,1,0]); close(arrow.line.scale.y,3); close(checkHelper(arrow).max.x,5);
});
test('BoxHelper, Box3Helper and PlaneHelper track moved targets without disposing them',() => {
  const mesh = new S.Mesh(cube()), helper = new H.BoxHelper(mesh); mesh.position.set(2,4,6);
  near(checkHelper(helper).min,[1,3,5]); assert.ok(!mesh.geometry.isDisposed);
  const box = new S.Box3(v3(-1,-1,-1),v3(2,3,4)), h = new H.Box3Helper(box); box.max.set(5,5,5); near(checkHelper(h).max,[5,5,5]);
  const plane = new S.Plane(v3(0,1,0),-2), ph = new H.PlaneHelper(plane,6); plane.constant = -4; checkHelper(ph); near(ph.position,[0,4,0]);
});
test('CameraHelper unprojects near and far corners for perspective and orthographic cameras',() => {
  for (const camera of [new S.PerspectiveCamera(90,1,1,8),new S.OrthographicCamera(-2,2,2,-2,1,8)]) {
    const h = new H.CameraHelper(camera); camera.far = 10; camera.updateProjectionMatrix(); camera.position.z = 3;
    const box = checkHelper(h); close(box.min.z,-7,2e-5); close(box.max.z,3); close(box.max.x,camera.isPerspectiveCamera ? 10 : 2,2e-5);
  }
});
test('Directional, point, spot and hemisphere helpers refresh transforms, distances and light colors',() => {
  const directional = new S.DirectionalLight(0xff0000), dh = new H.DirectionalLightHelper(directional,2);
  directional.target.position.set(0,1,3); directional.color.set(0x00ff00); checkHelper(dh);
  close(dh.targetLine.scale.z,3); near(dh.lightPlane.material.color,[0,1,0]);
  const point = new S.PointLight(0x0000ff), ph = new H.PointLightHelper(point,2); point.position.set(4,3,2);
  near(checkHelper(ph).getCenter(),[4,3,2]); near(ph.material.color,[0,0,1]);
  const spot = new S.SpotLight(0xffff00,1,10,Math.PI/4), sh = new H.SpotLightHelper(spot); spot.distance = 5;
  checkHelper(sh); near(sh.cone.scale,[5,5,5]);
  const hemi = new S.HemisphereLight(0xff0000,0x0000ff), hh = new H.HemisphereLightHelper(hemi,2);
  hemi.position.y = 3; near(checkHelper(hh).getCenter(),[0,3,0]); const colors = hh.children[0].geometry.attributes.color.array;
  assert.ok(colors.some((v,i) => i%3===0 && v===1) && colors.some((v,i) => i%3===2 && v===1));
});
test('SkeletonHelper tracks animated bone endpoints in root-local coordinates',() => {
  const root = new S.Group(), a = new S.Bone(), b = new S.Bone(), c = new S.Bone(); root.add(a); a.add(b); b.add(c);
  root.position.set(10,2,1); b.position.y = 2; c.position.x = 1;
  const helper = new H.SkeletonHelper(root).setColors(0xff0000,0x00ff00); b.position.y = 4;
  near(checkHelper(helper).max,[11,6,1]); near(helper.geometry.attributes.position.array,[0,4,0,0,0,0,1,4,0,0,4,0]);
  assert.equal(root.children.length,1);
});
