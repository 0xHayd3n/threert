// All fixtures are synthetic and run without dependencies. For a direct
// differential run, set THREE_R169_MODULE to the r169 module specifier.
import test from 'node:test';
import assert from 'node:assert/strict';
import * as T from '../src/threejs_shim.mjs';
import { collectScene } from '../src/renderer_common.mjs';

const reference = process.env.THREE_R169_MODULE && await import(process.env.THREE_R169_MODULE);
if (reference) {
  assert.equal(reference.REVISION,'169');
  console.log('Differential reference: Three.js r169');
}
function near(actual,expected,eps = 2e-5,path = 'result') {
  if (typeof expected==='number') {
    assert.ok(Number.isFinite(actual) && Math.abs(actual-expected)<=eps*Math.max(1,Math.abs(expected)),`${path}: ${actual} != ${expected}`);
  } else if (expected && typeof expected==='object') {
    assert.deepEqual(Object.keys(actual),Object.keys(expected),path);
    for (const key of Object.keys(expected)) near(actual[key],expected[key],eps,`${path}.${key}`);
  } else assert.equal(actual,expected,path);
}
function fixture(name,run) {
  test(name,() => {
    const actual = run(T);
    if (reference) near(actual,run(reference));
  });
}
const v = (...args) => new T.Vector3(...args);
const pi = Math.PI;

test('identification flags and fresh identities',() => {
  for (const key of ['Vector2','Vector3','Vector4','Matrix3','Matrix4','Quaternion','Euler','Box3','Sphere','Plane','Ray',
    'Color','Object3D','BufferGeometry','Material','Texture']) assert.equal(new T[key]()['is'+key],true,key);
  for (const key of ['Object3D','BufferGeometry','Texture','Material']) {
    const a = new T[key](), b = a.clone();
    assert.ok(Number.isInteger(a.id) && b.id>a.id); assert.notEqual(a.uuid,b.uuid);
    assert.match(a.uuid,/^[0-9a-f-]{36}$/i); assert.equal(a.name,''); assert.deepEqual(a.userData,{});
  }
});
fixture('Vector2 components, packed reads, distances and interpolation',R => {
  const a = new R.Vector2().fromArray([0,3,4],1), b = new R.Vector2().fromBufferAttribute(new R.BufferAttribute(new Float32Array([2,-1]),2),0);
  assert.ok(a.equals(a.clone().setX(3).setY(4)));
  near([a.length(),a.lengthSq(),a.dot(b),a.cross(b),a.distanceToSquared(b),a.distanceTo(b)],[5,25,2,-11,26,Math.sqrt(26)]);
  near(a.clone().normalize().toArray(),[.6,.8]);
  const r = a.clone().multiply(b).divide(b).divideScalar(2).negate().addScaledVector(b,2);
  near(r.toArray(),[2.5,-4]);
  const mix = new R.Vector2().lerpVectors(a,b,.25); assert.ok(mix.equals(a.clone().lerp(b,.25)));
  return [r.toArray(),mix.toArray(),a.clone().min(b).toArray(),a.clone().max(b).toArray()];
});
fixture('Vector3 components, distances, direction and homogeneous transforms',R => {
  const V = (...a) => new R.Vector3(...a), a = V().setX(2).setY(3).setZ(6), b = V().setComponent(0,1).setComponent(1,-1).setComponent(2,1);
  assert.equal(a.lengthSq(),49); assert.equal(a.distanceToSquared(b),42); assert.equal(b.getComponent(1),-1);
  assert.throws(() => a.getComponent(3)); assert.throws(() => a.setComponent(-1,0));
  assert.ok(a.equals(V().fromBufferAttribute(new R.BufferAttribute(new Float32Array([2,3,6]),3),0)));
  near(V().angleTo(a),pi/2); near(a.clone().clampLength(1,2).length(),2); near(a.clone().setLength(14).toArray(),[4,6,12]);
  near(a.clone().multiply(b).divide(b).divideScalar(2).negate().addScaledVector(b,2).toArray(),[1,-3.5,-1]);
  assert.ok(V().lerpVectors(a,b,.5).equals(a.clone().lerp(b,.5)));
  const axis = V(0,1,0), q = new R.Quaternion().setFromAxisAngle(axis,pi/2), e = new R.Euler(0,pi/2,0);
  for (const r of [a.clone().applyAxisAngle(axis,pi/2),a.clone().applyEuler(e),a.clone().applyQuaternion(q)]) near(r.toArray(),[6,3,-2]);
  const m = new R.Matrix4().makeScale(2,3,4).setPosition(2,-1,3), n = new R.Matrix3().getNormalMatrix(m);
  near(V().setFromMatrixScale(m).toArray(),[2,3,4]); near(V().setFromMatrixColumn(m,3).toArray(),[2,-1,3]);
  near(a.clone().applyMatrix3(n).toArray(),[1,1,1.5]); near(a.clone().applyNormalMatrix(n).length(),1);
  near(a.clone().reflect(axis).toArray(),[2,-3,6]); near(a.clone().transformDirection(m).toArray(),V(4,9,24).normalize().toArray());
  const camera = new R.PerspectiveCamera(60,1.5,.2,100); camera.depthClip = 'minus-one-to-one'; camera.updateProjectionMatrix();
  camera.position.z = 12; camera.updateMatrixWorld(); const projected = a.clone().project(camera);
  near(projected.clone().unproject(camera).toArray(),a.toArray());
  return [projected.toArray(),a.clone().min(b).toArray(),a.clone().max(b).toArray(),a.angleTo(b),a.clone().applyNormalMatrix(n).toArray()];
});
fixture('Vector4 and Matrix3 storage, multiplication, normal and UV transforms',R => {
  const m = new R.Matrix3().set(2,3,4,0,3,5,0,0,4); near(m.determinant(),24);
  near(m.toArray(),[2,0,0,3,3,0,4,5,4]);
  const n = new R.Matrix3().fromArray(m.toArray([0],1),1).invert();
  const identity = m.clone().identity().toArray();
  near(m.clone().multiply(n).toArray(),identity); near(n.clone().premultiply(m).toArray(),identity);
  const transposed = new R.Matrix3().copy(m).transpose().multiplyScalar(2); near(transposed.toArray(),[4,6,8,0,6,10,0,0,8]);
  const uv = new R.Matrix3().setUvTransform(.3,-.4,2,.5,.7,.1,.3);
  const a = new R.Vector4().fromArray([1,2,3,4]);
  const b = new R.Vector4().setFromMatrixPosition(new R.Matrix4().makeTranslation(2,4,6));
  near(b.toArray(),[2,4,6,1]); assert.ok(a.equals(a.clone().multiplyScalar(3).divideScalar(3)));
  near([a.dot(b),a.lengthSq(),a.length(),a.clone().normalize().length()],[32,30,Math.sqrt(30),1]);
  return [uv.toArray(),a.lerp(b,.3).toArray(),m.toArray(),n.toArray()];
});
fixture('Box3, Sphere and Plane bounds, distances, projections and intersections',R => {
  const V = (...a) => new R.Vector3(...a), box = new R.Box3().setFromBufferAttribute(new R.BufferAttribute(new Float32Array([-1,-2,-3,1,2,3]),3));
  const clone = new R.Box3().copy(box); assert.ok(clone.equals(new R.Box3().set(V(-1,-2,-3),V(1,2,3))));
  assert.ok(clone.expandByScalar(1).containsBox(box)); near(box.distanceToPoint(V(4,6,1)),5);
  near(box.clampPoint(V(-3,4,1),V()).toArray(),[-1,2,1]);
  const sphere = box.getBoundingSphere(new R.Sphere()); near(sphere.radius,Math.sqrt(14));
  const p = new R.Plane().setFromNormalAndCoplanarPoint(V(0,1,0),V(1,2,3));
  assert.ok(p.clone().negate().negate().equals(p)); assert.ok(p.intersectsBox(box) && p.intersectsSphere(sphere));
  near(p.coplanarPoint(V()).toArray(),[0,2,0]); near(p.projectPoint(V(1,3,4),V()).toArray(),[1,2,4]);
  near(p.intersectLine(new R.Line3(V(),V(6,3,0)),V()).toArray(),[4,2,0]);
  assert.equal(p.intersectLine(new R.Line3(V(),V(1,0,0)),V()),null);
  p.translate(V(0,1,0)).applyMatrix4(new R.Matrix4().makeRotationZ(pi/2));
  near(p.coplanarPoint(V()).toArray(),[-3,0,0]); return [p.normal.toArray(),p.constant,sphere.center.toArray(),sphere.radius];
});
fixture('Ray copying, recast, closest half-line point, plane and affine transforms',R => {
  const V = (...a) => new R.Vector3(...a), ray = new R.Ray().set(V(1,0,2),V(0,0,-1)), copy = ray.clone();
  assert.ok(new R.Ray().copy(copy).equals(ray)); near(ray.distanceSqToPoint(V(1,0,5)),9); near(ray.distanceToPoint(V(5,3,0)),5);
  const plane = new R.Plane(V(0,0,1),0); near(ray.intersectPlane(plane,V()).toArray(),[1,0,0]);
  assert.equal(copy.recast(3).intersectPlane(plane,V()),null); near(ray.origin.toArray(),[1,0,2]);
  copy.lookAt(V(3,0,-1)).applyMatrix4(new R.Matrix4().makeRotationZ(pi/2)); near(copy.direction.toArray(),[0,1,0]);
  return [copy.origin.toArray(),copy.direction.toArray()];
});
test('Frustum coordinate systems and sprite radius; custom picking honors object and subclass overrides',() => {
  const f = new T.Frustum(), m = new T.Matrix4(), sprite = new T.Sprite();
  for (const clip of [2000,'minus-one-to-one','negative-one-to-one',2001,'zero-to-one']) {
    f.setFromProjectionMatrix(m,clip); assert.equal(f.containsPoint(v(0,0,-.5)),clip!==2001 && clip!=='zero-to-one');
    for (const x of [1.5,2]) { sprite.position.x = x; sprite.updateMatrixWorld(); assert.equal(f.intersectsSprite(sprite),x===1.5); }
  }
  const r = new T.Raycaster(v(0,0,3)), mesh = new T.Mesh(new T.BoxGeometry());
  assert.ok(r.intersectObject(mesh).length); mesh.raycast = () => {}; assert.equal(r.intersectObject(mesh).length,0);
  class Custom extends T.Mesh { raycast(caster,hits) { assert.equal(caster,r); hits.push({object:this,distance:1}); } }
  const child = new Custom(); mesh.add(child); assert.equal(r.intersectObject(mesh)[0].object,child);
  mesh.raycast = () => false; assert.equal(r.intersectObject(mesh).length,0);
});
for (const order of ['XYZ','YXZ','ZXY','ZYX','YZX','XZY']) fixture(`Euler ${order}: composition, extraction and singularities`,R => {
  const e = new R.Euler(.3,.5,.8,order), q = new R.Quaternion().setFromEuler(e), m = new R.Matrix4().makeRotationFromEuler(e);
  if (order==='ZYX') near(q.x,.038100885267147847,1e-14);
  const fromQ = new R.Euler().setFromQuaternion(q,order), fromM = new R.Euler().setFromRotationMatrix(m,order);
  near(fromQ.toArray(),e.toArray()); near(fromM.toArray(),e.toArray());
  const obj = new R.Object3D(); obj.rotation.set(.3,.5,.8,order); near(obj.quaternion.toArray(),q.toArray());
  obj.rotation.set(.1,.2,.3); assert.equal(obj.rotation.order,order); obj.quaternion.copy(q); near(obj.rotation.toArray(),e.toArray());
  const singular = [];
  for (const sign of [-1,1]) {
    const lock = e.clone(); lock[order[1].toLowerCase()] = sign*pi/2;
    const target = new R.Quaternion().setFromEuler(lock), recovered = new R.Euler().setFromQuaternion(target,order);
    near(Math.abs(new R.Quaternion().setFromEuler(recovered).dot(target)),1); singular.push(recovered.toArray());
  }
  return [q.toArray(),m.toArray(),fromQ.toArray(),fromM.toArray(),singular];
});
fixture('Quaternion identity, premultiplication, slerp, antipodal vectors, arrays and change hook',R => {
  const V = (...a) => new R.Vector3(...a), q = new R.Quaternion(), a = V(1,0,0), b = V(0,1,0);
  let changes = 0; q._onChange(() => changes++); q.setFromUnitVectors(a,b); assert.ok(changes>0);
  near(a.clone().applyQuaternion(q).toArray(),b.toArray()); near([q.length(),q.lengthSq(),q.angleTo(new R.Quaternion())],[1,1,pi/2]);
  const opp = new R.Quaternion().setFromUnitVectors(a,a.clone().negate()); near(a.clone().applyQuaternion(opp).toArray(),[-1,0,0]);
  const id = new R.Quaternion().identity(); near(q.clone().invert().premultiply(q).toArray(),id.toArray());
  assert.ok(q.clone().invert().equals(q.clone().conjugate())); assert.ok(q.equals(new R.Quaternion().fromArray(q.toArray([0],1),1)));
  const half = id.clone().slerp(q,.5); near(half.angleTo(q),pi/4);
  const mixed = new R.Quaternion().slerpQuaternions(q,opp,.3); near(mixed.length(),1);
  return [half.toArray(),mixed.toArray(),q.clone().premultiply(opp).toArray(),opp.toArray()];
});
fixture('Matrix4 row-major input, basis, negative scales, axis rotation, determinant and decomposition',R => {
  const V = (...a) => new R.Vector3(...a), x = V(), y = V(), z = V();
  const a = new R.Matrix4().set(1,2,3,4,0,5,6,7,0,0,8,9,0,0,0,1);
  near(a.toArray(),[1,0,0,0,2,5,0,0,3,6,8,0,4,7,9,1]); near(a.determinant(),40);
  assert.ok(a.equals(a.clone().transpose().transpose())); near(a.clone().multiplyScalar(2).determinant(),640);
  const m = new R.Matrix4().makeRotationX(.25).multiply(new R.Matrix4().makeRotationY(.3)).premultiply(new R.Matrix4().makeRotationZ(.7));
  m.extractBasis(x,y,z); near(new R.Matrix4().makeBasis(x,y,z).toArray(),m.toArray());
  const scaled = m.clone().scale(V(2,3,4)); near(scaled.getMaxScaleOnAxis(),4);
  near(new R.Matrix4().extractRotation(scaled).toArray(),m.toArray());
  const composed = m.clone().multiply(new R.Matrix4().makeScale(-2,3,4)).copyPosition(a);
  const p = V(), q = new R.Quaternion(), s = V(); composed.decompose(p,q,s);
  near(p.toArray(),[4,7,9]); near(s.toArray(),[-2,3,4]); near(new R.Matrix4().compose(p,q,s).toArray(),composed.toArray());
  near(new R.Matrix4().makeRotationFromQuaternion(q).toArray(),m.toArray());
  return [new R.Matrix4().makeRotationAxis(V(1,2,3).normalize(),.6).toArray(),q.toArray(),composed.toArray(),composed.determinant()];
});
fixture('Color sRGB transfer, hex encoding, HSL and linear operations',R => {
  const c = new R.Color().setRGB(.5,.25,.01,R.SRGBColorSpace); near(c.toArray(),[.21404114047,.05087608816,.000773993808],1e-8);
  const rgb = c.clone().convertLinearToSRGB(); near(rgb.toArray(),[.5,.25,.01]); near(rgb.clone().convertSRGBToLinear().toArray(),c.toArray());
  const hex = new R.Color().setHex(0x0123ab); assert.equal(hex.getHexString(),'0123ab'); assert.equal(hex.getHex(),0x0123ab);
  assert.ok(new R.Color().fromArray(hex.toArray([0],1),1).equals(hex));
  const h = new R.Color().setHSL(.6,.5,.25); near(h.getHSL({}),{h:.6,s:.5,l:.25}); h.offsetHSL(.2,.1,.2);
  const x = new R.Color().setScalar(.25), y = new R.Color(.1,.5,.25);
  near(x.clone().add(y).sub(y).addScalar(.25).multiply(y).multiplyScalar(2).toArray(),y.toArray());
  near(x.clone().sub(y).toArray(),[.15,0,0]); assert.ok(x.clone().lerp(y,.3).equals(c.clone().lerpColors(x,y,.3)));
  return [c.toArray(),rgb.toArray(),hex.toArray(),h.toArray(),h.getHSL({}),x.lerp(y,.6).toArray()];
});
fixture('Object3D parent transforms, rotations, translations, lookups and recursive copies',R => {
  const V = (...a) => new R.Vector3(...a), root = new R.Object3D(), child = new R.Object3D();
  assert.equal(root.type,'Object3D'); assert.ok(root.modelViewMatrix.isMatrix4 && root.normalMatrix.isMatrix3);
  assert.ok(R.Object3D.DEFAULT_MATRIX_AUTO_UPDATE && R.Object3D.DEFAULT_MATRIX_WORLD_AUTO_UPDATE);
  assert.equal(root.matrixWorldNeedsUpdate,false); assert.deepEqual(root.animations,[]);
  root.onBeforeRender(); root.onAfterRender(); root.translateX(2).translateY(-1).translateZ(3).rotateY(.2); root.scale.setScalar(2);
  child.name = 'p'; child.userData = {nested:{a:1}}; root.add(child);
  child.rotateX(.2).rotateZ(.3).rotateOnAxis(V(0,1,0),-.9).rotateOnWorldAxis(V(0,0,1),.8).translateOnAxis(V(0,0,1),4);
  child.applyMatrix4(new R.Matrix4().makeTranslation(1,2,3));
  const world = child.localToWorld(V(2,3,4)); near(child.worldToLocal(world.clone()).toArray(),[2,3,4]);
  assert.equal(root.getObjectById(child.id),child); assert.equal(root.getObjectByName('p'),child); assert.equal(root.getObjectByProperty('uuid',child.uuid),child);
  const copy = new R.Object3D().copy(root); assert.notEqual(copy.children[0].userData.nested,child.userData.nested);
  assert.equal(new R.Object3D().copy(root,false).children.length,0); copy.clear(); assert.equal(copy.children.length,0);
  const state = [world.toArray(),child.getWorldPosition(V()).toArray(),child.getWorldDirection(V()).toArray(),
    child.getWorldQuaternion(new R.Quaternion()).toArray(),child.getWorldScale(V()).toArray()];
  child.removeFromParent(); assert.equal(root.children.length,0); return state;
});
fixture('manual matrixWorld updates obey force, dirty propagation and automatic-update switches',R => {
  const parent = new R.Object3D(), child = new R.Object3D(); parent.add(child);
  parent.matrixAutoUpdate = child.matrixAutoUpdate = false;
  parent.matrix.makeTranslation(2,0,0); child.matrix.makeTranslation(3,0,0);
  const values = [];
  function update(force) { parent.updateMatrixWorld(force); values.push(child.matrixWorld.elements[12]); }
  update(false); parent.matrixWorldNeedsUpdate = true; update(false); assert.equal(parent.matrixWorldNeedsUpdate,false);
  parent.matrix.makeTranslation(4,0,0); update(false); update(true); child.matrixWorldAutoUpdate = false;
  parent.matrix.makeTranslation(6,0,0); update(true); near(values,[0,5,5,7,7]); return values;
});
test('camera copy keeps projections independent and retains clip convention and view offsets',() => {
  for (const cam of [new T.Camera(),new T.PerspectiveCamera(77,2,.2,33),new T.OrthographicCamera(-2,4,5,-3,.5,40)]) {
    assert.equal(cam.depthClip,'negative-one-to-one'); cam.coordinateSystem = 2001; assert.equal(cam.depthClip,'zero-to-one');
    cam.zoom = 2; cam.depthClip = 'negative-one-to-one'; assert.equal(cam.coordinateSystem,2000);
    if (cam.updateProjectionMatrix) cam.setViewOffset(120,100,3,5,80,80);
    cam.position.z = 2; cam.updateMatrixWorld(); cam.add(new T.Group());
    const copy = new cam.constructor().copy(cam);
    for (const key of ['fov','aspect','near','far','zoom','left','right','top','bottom','view','depthClip','coordinateSystem']) assert.deepEqual(copy[key],cam[key]);
    if (cam.view) assert.notEqual(copy.view,cam.view);
    for (const key of ['projectionMatrix','projectionMatrixInverse','matrixWorldInverse']) { assert.notEqual(copy[key],cam[key]); assert.ok(copy[key].equals(cam[key])); }
    assert.equal(copy.children.length,1); assert.equal(cam.clone(false).children.length,0);
  }
  assert.equal(new T.Scene().background,null);
  for (const Light of [T.DirectionalLight,T.SpotLight,T.PointLight]) {
    const s = new Light().shadow; assert.ok(s.camera.isCamera && s.matrix.isMatrix4); near(s.mapSize.toArray(),[2048,2048]);
    assert.deepEqual([s.bias,s.normalBias,s.radius,s.map],[0,0,1,null]);
  }
});
fixture('normalized integer buffer attributes, update ranges, cloning and direction transforms',R => {
  const observed = [];
  for (const Type of [R.BufferAttribute,R.InstancedBufferAttribute]) {
    const a = new Type(new Int16Array(8),4,true,2);
    // The runtime stores the requested GL_FLOAT enum; upstream uses its FloatType constant.
    assert.ok(a.isBufferAttribute); assert.equal(a.usage,35044); assert.equal(a.gpuType,R===T ? 5126 : R.FloatType); assert.deepEqual(a.updateRanges,[]);
    a.setXYZW(0,.25,-.5,.75,1).setXY(1,.5,.5).setZ(1,1).setW(1,0);
    a.setX(1,-1).setY(1,1); near([a.getX(1),a.getY(1),a.getZ(1),a.getW(1)],[-1,1,1,0]);
    assert.equal(a.getComponent(0,1),a.getY(0)); observed.push([...a.array]);
    const b = a.clone(); assert.notEqual(b.array,a.array); b.copyAt(1,a,0); near(b.getY(1),-.5,4e-5);
    a.copy(b); assert.notEqual(a.array,b.array); if (a.isInstancedBufferAttribute) assert.equal(b.meshPerAttribute,2);
    a.addUpdateRange(1,3); assert.deepEqual(a.updateRanges,[{start:1,count:3}]); a.clearUpdateRanges(); assert.deepEqual(a.updateRanges,[]);
    const c = new Type(new Float32Array([1,0,0]),3); c.applyMatrix4(new R.Matrix4().makeTranslation(0,1,0));
    c.applyNormalMatrix(new R.Matrix3().getNormalMatrix(new R.Matrix4().makeScale(2,1,1))).transformDirection(new R.Matrix4().makeRotationZ(pi/2));
    near([...c.array],[-2/Math.sqrt(5),1/Math.sqrt(5),0]); observed.push([...c.array]);
  }
  return observed;
});
function triangle(R) {
  const g = new R.BufferGeometry().setFromPoints([new R.Vector2(),new R.Vector2(2,0),new R.Vector2(0,2)]);
  g.setAttribute('uv',new R.BufferAttribute(new Float32Array([0,0,1,0,0,1]),2));
  g.setIndex([0,1,2]); g.computeVertexNormals(); return g;
}
fixture('geometry cloning, attributes, bounds, tangent frames, centering and non-indexed expansion',R => {
  const g = triangle(R); assert.equal(g.boundingBox,null); assert.equal(g.boundingSphere,null); assert.deepEqual(g.morphAttributes,{});
  assert.equal(g.morphTargetsRelative,false); assert.equal(g.type,'BufferGeometry'); assert.equal(g.getIndex().count,3);
  g.computeBoundingBox(); g.computeBoundingSphere(); g.computeTangents(); near([...g.attributes.tangent.array],[1,0,0,1,1,0,0,1,1,0,0,1]);
  near(g.boundingSphere.center.toArray(),[1,1,0]); near(g.boundingSphere.radius,Math.sqrt(2));
  const copy = new R.BufferGeometry().copy(g.clone()); assert.notEqual(copy.index.array,g.index.array);
  copy.rotateX(.5).rotateY(-.3).rotateZ(.1).scale(2,3,4).translate(5,6,7).applyMatrix4(new R.Matrix4().makeRotationY(.4)).center();
  near(copy.boundingBox.getCenter(new R.Vector3()).toArray(),[0,0,0]); near(g.boundingBox.min.toArray(),[0,0,0]);
  const flat = copy.toNonIndexed(); assert.equal(flat.getIndex(),null); assert.equal(flat.attributes.position.count,3);
  return [copy.boundingBox.min.toArray(),copy.boundingSphere.radius,...['position','normal','uv','tangent'].map(k => [...flat.attributes[k].array])];
});
fixture('instance bounds and colors, disposal events and inverse skin binding',R => {
  const obj = new R.InstancedMesh(triangle(R),new R.MeshBasicMaterial(),2); assert.ok(obj.instanceMatrix.isInstancedBufferAttribute);
  assert.equal(obj.boundingBox,null); assert.equal(obj.boundingSphere,null); obj.setMatrixAt(1,new R.Matrix4().makeTranslation(6,0,0));
  obj.setColorAt(1,new R.Color(.2,.3,.4)); const color = new R.Color(); obj.getColorAt(1,color); near(color.toArray(),[.2,.3,.4]);
  obj.computeBoundingBox(); obj.computeBoundingSphere(); near(obj.boundingBox.max.toArray(),[8,2,0]); near(obj.boundingSphere.radius,3+Math.sqrt(2));
  let calls = 0; obj.addEventListener('dispose',() => calls++); obj.dispose(); assert.equal(calls,1);
  const skin = new R.SkinnedMesh(); skin.bind(new R.Skeleton([]),new R.Matrix4().makeTranslation(4,5,6));
  near(skin.bindMatrixInverse.toArray(),new R.Matrix4().makeTranslation(-4,-5,-6).toArray());
  return [obj.boundingSphere.center.toArray(),obj.boundingSphere.radius,color.toArray(),skin.bindMatrixInverse.toArray()];
});
fixture('materials, shader inheritance, uniform/define deep copies and version descriptors',R => {
  assert.equal(typeof Object.getOwnPropertyDescriptor(R.Material.prototype,'needsUpdate')?.set,'function');
  const m = new R.MeshStandardMaterial({color:0x8899aa}); assert.equal(m.version,0); m.needsUpdate = false; m.needsUpdate = true; assert.equal(m.version,1);
  m.userData = {a:[3]}; const copy = new R.MeshStandardMaterial().copy(m); assert.notEqual(copy.userData.a,m.userData.a);
  assert.notEqual(copy.color,m.color); assert.ok(copy.color.equals(m.color));
  const shader = new R.ShaderMaterial({uniforms:{a:{value:new R.Vector3(1,2,3)}},defines:{ACTIVE:1}}), other = shader.clone();
  assert.ok(shader instanceof R.Material); other.uniforms.a.value.x = 9; other.defines.ACTIVE = 2;
  assert.equal(shader.uniforms.a.value.x,1); assert.equal(shader.defines.ACTIVE,1); assert.equal(shader.glslVersion,null); assert.equal(shader.uniformsNeedUpdate,false);
  return [copy.color.toArray(),m.type,m.name,m.visible,m.depthTest,m.depthWrite,m.colorWrite,m.alphaTest,m.polygonOffset,
    m.polygonOffsetFactor,m.polygonOffsetUnits,m.vertexColors,m.premultipliedAlpha,m.fog,m.toneMapped,m.forceSinglePass,
    m.envMapIntensity,m.lightMapIntensity,m.bumpScale,m.wireframe,shader.uniforms.a.value.toArray()];
});
test('base material defaults, renderer hooks and shader extensions',() => {
  const m = new T.Material(); m.onBeforeRender(); m.onBeforeCompile(); assert.equal(m.customProgramCacheKey(),'');
  for (const key of ['visible','depthTest','depthWrite','colorWrite','fog','toneMapped']) assert.equal(m[key],true,key);
  for (const key of ['polygonOffset','vertexColors','premultipliedAlpha','forceSinglePass','wireframe']) assert.equal(m[key],false,key);
  for (const key of ['map','normalMap','roughnessMap','metalnessMap','aoMap','emissiveMap','alphaMap','bumpMap','displacementMap','lightMap','envMap']) assert.equal(m[key],null,key);
  assert.deepEqual(new T.ShaderMaterial().extensions,{});
});
fixture('dispose uses listener snapshots and emits on repeat without mutating the active dispatch',R => {
  const events = [];
  for (const Type of [R.BufferGeometry,R.Material,R.Texture]) {
    const obj = new Type(), b = e => events.push(e.target===obj ? 'b' : 'bad');
    const a = function(e) { assert.equal(this,e.target); events.push('a'); obj.removeEventListener('dispose',b); };
    obj.addEventListener('dispose',a); obj.addEventListener('dispose',a); obj.addEventListener('dispose',b);
    assert.ok(obj.hasEventListener('dispose',a)); assert.deepEqual(obj._listeners.dispose.slice(),[a,b]); obj.dispose(); obj.dispose();
    assert.equal(obj.hasEventListener('dispose',b),false);
  }
  assert.deepEqual(events,['a','b','a','a','b','a','a','b','a']); return events;
});
test('renderer cleanup callbacks run once per upload and assets can be uploaded again',() => {
  const renderer = {}, g = triangle(T), m = new T.MeshBasicMaterial(), tex = m.map = new T.Texture();
  const scene = new T.Scene().add(new T.Mesh(g,m)), cam = new T.PerspectiveCamera();
  for (const obj of [tex,g,m]) {
    let releases = 0; const release = () => releases++;
    obj.onDispose(renderer,release); obj.dispose(); obj.dispose(); assert.equal(releases,1); assert.equal(obj._cleanup.size,0);
    obj.needsUpdate = true; assert.equal(obj.isDisposed,false); obj.onDispose(renderer,release); assert.equal(releases,1);
    obj.dispose(); assert.equal(releases,2); obj.needsUpdate = true;
  }
  assert.equal(collectScene(scene,cam).opaque.length,1);
});
fixture('Texture source and clone sharing, independent UV matrices and color metadata',R => {
  const tex = new R.Texture(); assert.ok(tex.source instanceof R.Source); assert.equal(tex.source.data,tex.image); assert.equal(tex.source.version,0);
  tex.image = {width:4,height:3}; assert.equal(tex.image,tex.source.data); tex.source.data = {width:8}; assert.equal(tex.image.width,8);
  tex.needsUpdate = true; assert.equal(tex.source.version,1); tex.offset.set(.1,.2); tex.repeat.set(2,3); tex.center.set(.25,.75); tex.rotation = .5; tex.updateMatrix();
  const copy = tex.clone(); assert.equal(copy.source,tex.source); assert.notEqual(copy.matrix,tex.matrix); assert.notEqual(copy.offset,tex.offset);
  const c = new R.Texture().copy(tex); near(c.matrix.toArray(),tex.matrix.toArray());
  return [copy.matrix.toArray(),copy.source.version,copy.mipmaps,copy.mapping,copy.channel,copy.matrixAutoUpdate,copy.colorSpace,
    copy.flipY,copy.anisotropy,copy.unpackAlignment,copy.premultiplyAlpha,copy.onUpdate];
});
test('DepthTexture overloads and target attachment identity, viewport, scissor and samples',() => {
  for (const format of [T.DepthFormat,T.DepthStencilFormat,T.Depth32FloatFormat]) assert.equal(new T.DepthTexture(2,3,format).format,format);
  for (const type of [1012,1014,1015,1020]) {
    const format = type===1020 ? T.DepthStencilFormat : T.DepthFormat;
    const d = new T.DepthTexture(4,8,type,301,1000,1002,1006,1003,4,format);
    assert.deepEqual([d.width,d.height,d.type,d.mapping,d.wrapS,d.wrapT,d.magFilter,d.minFilter,d.anisotropy,d.format],[4,8,type,301,1000,1002,1006,1003,4,format]);
  }
  const rt = new T.WebGLRenderTarget(4,8,{samples:0,count:2}); assert.equal(rt.samples,1); assert.equal(rt.texture,rt.textures[0]);
  rt.texture = new T.Texture({width:4,height:8}); assert.equal(rt.texture,rt.textures[0]);
  assert.ok(rt.resolveDepthBuffer && rt.resolveStencilBuffer && !rt.scissorTest);
  near(rt.scissor.toArray(),[0,0,4,8]); rt.setSize(7,9); near(rt.viewport.toArray(),[0,0,7,9]); near(rt.scissor.toArray(),[0,0,7,9]);
  rt.dispose(); assert.ok(rt.texture.isDisposed); rt.needsUpdate = true; assert.ok(!rt.isDisposed && !rt.texture.isDisposed);
});
for (const [key,args,vertices,indices] of [
  ['BoxGeometry',[1,2,3,2,2,2],54,144],['SphereGeometry',[1,12,6,0,2*pi,0,pi/2],91,396],
  ['CylinderGeometry',[1,2,3,12,1,true],26,72],['ConeGeometry',[1,2,8,1,true],18,24],
  ['CylinderGeometry',[1,2,3,12,3,false,.3,5],102,288],['ConeGeometry',[1,3,7,2,false,.1,3],39,63],
  ['SphereGeometry',[2,9,4,.3,3,.2,2],50,216],['BoxGeometry',[3,2,1,1,2,3],52,132],
]) fixture(`${key}(${args}): all positions, UVs, normals, faces and material groups`,R => {
  const g = new R[key](...args); assert.equal(g.attributes.position.count,vertices); assert.equal(g.index.count,indices);
  assert.ok(g.index.array.every(i => i<vertices)); assert.ok(g.attributes.normal.array.every(Number.isFinite));
  return [g.parameters,g.groups,[...g.index.array],...['position','normal','uv'].map(k => [...g.attributes[k].array])];
});
test('PMREMGenerator accepts panoramas and scenes without taking ownership of caller resources',() => {
  const pmrem = new T.PMREMGenerator(), data = new Uint8Array(8*4*4);
  for (let i=0;i<data.length;i+=4) data.set([25,50,75,255],i);
  const src = new T.DataTexture(data,8,4); pmrem.compileEquirectangularShader();
  const rt = pmrem.fromEquirectangular(src); assert.ok(rt.isRenderTarget && rt.texture.isCubeTexture && !rt.texture.isRenderTargetTexture);
  for (const face of rt.texture.image) near([...face.data.slice(0,4)],[25,50,75,255]);
  const scene = new T.Scene(); scene.background = new T.Color(1,0,0);
  const env = pmrem.fromScene(scene); near([...env.texture.image[0].data.slice(0,4)],[255,0,0,255]);
  const captures = [], renderer = {getRenderTarget:() => null,setRenderTarget() {},render(s,c) { captures.push([s===scene,c.near,c.far]); }};
  const live = new T.PMREMGenerator(renderer).fromScene(scene,0,.2,88); assert.deepEqual(captures,Array(6).fill([true,.2,88]));
  assert.equal(pmrem.generate(4).levels.length,3); pmrem.dispose(); assert.ok(!rt.isDisposed && !src.isDisposed);
  rt.dispose(); env.dispose(); live.dispose(); assert.ok(!src.isDisposed);
});
for (const binary of [false,true]) test(`GLTFExporter → GLTFLoaderV2: ${binary ? 'GLB' : 'JSON'} hierarchy, geometry, PBR and keyframes`,async () => {
  const material = new T.MeshStandardMaterial({name:'clay',color:0xc86044,metalness:.3,roughness:.65,side:T.DoubleSide,transparent:true,opacity:.6});
  const mesh = new T.Mesh(new T.BoxGeometry(1,2,3,2,2,2),material), group = new T.Group().add(mesh), scene = new T.Scene().add(group);
  group.name = 'pivot'; group.position.set(1,2,3); mesh.name = 'part'; mesh.position.x = 2; mesh.rotation.set(.1,.2,.3,'ZYX');
  const invisible = new T.Mesh(); invisible.visible = false; group.add(invisible);
  const tracks = [new T.VectorKeyframeTrack('part.position',[0,1],[2,0,0,4,2,0]),
    new T.QuaternionKeyframeTrack('part.quaternion',[0,1],[0,0,0,1,0,1,0,0]),
    new T.VectorKeyframeTrack('pivot.scale',[0,1],[1,1,1,2,2,2],T.InterpolateDiscrete)];
  const exporter = new T.GLTFExporter(), options = {binary,animations:[new T.AnimationClip('motion',1,tracks)]};
  const data = binary ? await exporter.parseAsync(scene,options) : await new Promise((ok,bad) => exporter.parse(scene,ok,bad,options));
  if (binary) {
    assert.ok(data instanceof ArrayBuffer); const header = new DataView(data);
    assert.equal(header.getUint32(0,true),0x46546c67); assert.equal(header.getUint32(8,true),data.byteLength);
  } else {
    assert.equal(data.asset.version,'2.0'); assert.match(data.buffers[0].uri,/^data:application\/octet-stream;base64,/);
    assert.ok(data.bufferViews.every(v => v.byteOffset%4===0)); assert.ok(data.accessors[0].min && data.accessors[0].max);
  }
  const result = await new T.GLTFLoaderV2().parseAsync(data), out = result.scene.getObjectByName('part');
  assert.equal(out.parent.name,'pivot'); assert.equal(out.parent.children.length,1); near(out.getWorldPosition().toArray(),[3,2,3]);
  near(out.quaternion.toArray(),mesh.quaternion.toArray()); assert.deepEqual([...out.geometry.index.array],[...mesh.geometry.index.array]);
  for (const key of ['position','normal','uv']) near([...out.geometry.attributes[key].array],[...mesh.geometry.attributes[key].array]);
  assert.equal(out.material.name,'clay'); near(out.material.color.toArray(),mesh.material.color.toArray());
  near([out.material.metalness,out.material.roughness,out.material.opacity,out.material.side],[.3,.65,.6,T.DoubleSide]);
  const clip = result.animations[0]; assert.equal(clip.name,'motion'); assert.equal(clip.tracks.length,3);
  clip.tracks.forEach((track,i) => { assert.equal(track.name,tracks[i].name); near([...track.values],[...tracks[i].values]); });
  assert.equal(clip.tracks[2].interpolation,'STEP'); const mixer = new T.AnimationMixer(result.scene); mixer.clipAction(clip).play(); mixer.update(.5);
  near(out.position.toArray(),[3,1,0]); near(out.quaternion.toArray(),[0,Math.SQRT1_2,0,Math.SQRT1_2]);
  assert.equal(mesh.parent,group); assert.equal(group.parent,scene);
});
test('exporter supports grouped parts and reports errors through callbacks',async () => {
  const g = new T.BoxGeometry(1,1,1,2,2,2), materials = g.groups.map((_,i) => new T.MeshBasicMaterial({name:`side${i}`}));
  const exporter = new T.GLTFExporter(), result = await new T.GLTFLoaderV2().parseAsync(await exporter.parseAsync(new T.Mesh(g,materials)));
  assert.equal(result.scene.children[0].children.length,6);
  for (const [i,child] of result.scene.children[0].children.entries()) {
    assert.equal(child.material.name,`side${i}`); assert.equal(child.geometry.index.count,24);
  }
  await exporter.parse(null,assert.fail,error => assert.match(error.message,/Object3D/));
});
test('all JSM, TSL and six addon exports resolve without ambiguity',async () => {
  const owners = new Map();
  for (const mod of ['scene.impl','three_core_utils','three_curves','three_geometry_ext','three_materials_ext','three_animation',
    'three_loaders','three_extras','three_audio','three_controls_ext','three_xr','three_jsm_extras','three_tsl',
    'addon_splats','addon_meshlet','addon_nav','addon_animgraph','addon_vfx','addon_softbody']) {
    const api = await import(`../src/${mod}.mjs`);
    for (const [key,value] of Object.entries(api)) {
      assert.equal(T[key],value,`${mod}.${key}`); assert.ok(!owners.has(key),`${key}: ${mod} and ${owners.get(key)}`); owners.set(key,mod);
    }
  }
  assert.ok(new T.MeshStandardNodeMaterial() instanceof T.Material);
  console.log(`Shim exports: ${Object.keys(T).length}`);
});
