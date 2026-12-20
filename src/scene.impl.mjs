import { engine, scratch } from './engine_abi.mjs';
import { Box3, Layers, Matrix3, Quaternion, Sphere, Vector2, Vector3 } from './math_ext.mjs';
import { Color, Material } from './shader_materials.mjs';
import { CubeCamera, Disposable, Texture } from './render_targets.mjs';
export * from './math_ext.mjs';
export * from './render_targets.mjs';
export * from './shader_materials.mjs';
export * from './three_constants.mjs';

// Right-handed, column-major. Keep CPU transforms in double precision;
// renderers pack float32 at the upload boundary.
const orders = {XYZ:[0,1,2,1],YXZ:[1,0,2,-1],ZXY:[2,0,1,1],ZYX:[2,1,0,-1],YZX:[1,2,0,1],XZY:[0,2,1,-1]};
export class Euler {
  static DEFAULT_ORDER = 'XYZ';
  isEuler = true;
  constructor(x = 0,y = 0,z = 0,order = Euler.DEFAULT_ORDER) { this.set(x,y,z,order); }
  get x() { return this._x; } set x(x) { this._x = x; this.changed?.(); }
  get y() { return this._y; } set y(y) { this._y = y; this.changed?.(); }
  get z() { return this._z; } set z(z) { this._z = z; this.changed?.(); }
  get order() { return this._order; } set order(value) { this._order = value; this.changed?.(); }
  _onChange(fn) { this.changed = fn; return this; }
  _setNoNotify(x,y,z,order) { this._x = x; this._y = y; this._z = z; this._order = order; return this; }
  set(x,y,z,order = this._order) { this._setNoNotify(x,y,z,order); this.changed?.(); return this; }
  copy(v) { return this.set(v.x,v.y,v.z,v.order); }
  clone() { return new Euler().copy(this); }
  fromArray(a) { return this.set(a[0],a[1],a[2],a[3]); }
  toArray(a = [],i = 0) { a[i] = this.x; a[i+1] = this.y; a[i+2] = this.z; a[i+3] = this.order; return a; }
  setFromRotationMatrix(m,order = this._order,update = true) {
    // Permute the XYZ extraction; odd permutations reverse the handedness.
    const [i,j,k,sign] = orders[order], e = m.elements, angles = [0,0,0];
    const sine = sign*e[4*k+i];
    angles[j] = Math.asin(Math.max(-1,Math.min(1,sine)));
    if (Math.abs(sine)<.9999999) {
      angles[i] = Math.atan2(-sign*e[4*k+j],e[5*k]);
      angles[k] = Math.atan2(-sign*e[4*j+i],e[5*i]);
    } else angles[i] = Math.atan2(sign*e[4*j+k],e[5*j]);
    this._setNoNotify(...angles,order);
    if (update) this.changed?.(); return this;
  }
  setFromQuaternion(q,order = this._order,update = true) {
    return this.setFromRotationMatrix(rotationMatrix.makeRotationFromQuaternion(q),order,update);
  }
}
const identity = [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1];
const origin = new Vector3(), one = new Vector3(1,1,1);
const xAxis = new Vector3(1,0,0), yAxis = new Vector3(0,1,0), zAxis = new Vector3(0,0,1);
export class Matrix4 {
  isMatrix4 = true;
  constructor(...args) { this.elements = new Float64Array(identity); if (args.length) this.set(...args); }
  set(a,b,c,d,e,f,g,h,i,j,k,l,m,n,o,p) {
    this.elements.set([a,e,i,m,b,f,j,n,c,g,k,o,d,h,l,p]); return this;
  }
  copyPosition(m) { for (let i=12;i<15;i++) this.elements[i] = m.elements[i]; return this; }
  equals(m) { return this.elements.every((v,i) => v===m.elements[i]); }
  determinant() {
    const [a,b,c,d,e,f,g,h,i,j,k,l,m,n,o,p] = this.elements;
    return (a*f-b*e)*(k*p-l*o)-(a*g-c*e)*(j*p-l*n)+(a*h-d*e)*(j*o-k*n)
      +(b*g-c*f)*(i*p-l*m)-(b*h-d*f)*(i*o-k*m)+(c*h-d*g)*(i*n-j*m);
  }
  transpose() {
    const e = this.elements;
    for (let i=0;i<4;i++) for (let j=0;j<i;j++) {
      const a = 4*i+j, b = 4*j+i; [e[a],e[b]] = [e[b],e[a]];
    }
    return this;
  }
  multiplyScalar(s) { for (let i=0;i<16;i++) this.elements[i]*=s; return this; }
  scale(s) {
    const e = this.elements;
    for (let i=0;i<4;i++) { e[i]*=s.x; e[i+4]*=s.y; e[i+8]*=s.z; }
    return this;
  }
  makeScale(x,y,z) { return this.set(x,0,0,0,0,y,0,0,0,0,z,0,0,0,0,1); }
  makeRotationX(t) { return this.makeRotationAxis(xAxis,t); }
  makeRotationY(t) { return this.makeRotationAxis(yAxis,t); }
  makeRotationZ(t) { return this.makeRotationAxis(zAxis,t); }
  makeRotationAxis({x,y,z},angle) {
    const c = Math.cos(angle), s = Math.sin(angle), d = 1-c;
    return this.set(c+d*x*x,d*x*y-s*z,d*x*z+s*y,0, d*x*y+s*z,c+d*y*y,d*y*z-s*x,0,
      d*x*z-s*y,d*y*z+s*x,c+d*z*z,0, 0,0,0,1);
  }
  makeRotationFromEuler(e) { return this.makeRotationFromQuaternion(new Quaternion().setFromEuler(e)); }
  makeRotationFromQuaternion(q) { return this.compose(origin,q,one); }
  makeBasis(x,y,z) { return this.set(x.x,y.x,z.x,0,x.y,y.y,z.y,0,x.z,y.z,z.z,0,0,0,0,1); }
  extractBasis(x,y,z) { x.setFromMatrixColumn(this,0); y.setFromMatrixColumn(this,1); z.setFromMatrixColumn(this,2); return this; }
  extractRotation(m) {
    const x = new Vector3(), y = new Vector3(), z = new Vector3();
    m.extractBasis(x,y,z); return this.makeBasis(x.normalize(),y.normalize(),z.normalize());
  }
  getMaxScaleOnAxis() { const {x,y,z} = new Vector3().setFromMatrixScale(this); return Math.max(x,y,z); }
  decompose(position,quaternion,scale) {
    position.setFromMatrixPosition(this); scale.setFromMatrixScale(this);
    if (this.determinant()<0) scale.x *= -1;
    const rotation = this.clone().scale(new Vector3(1/scale.x,1/scale.y,1/scale.z));
    quaternion.setFromRotationMatrix(rotation); return this;
  }
  identity() { return this.fromArray(identity); }
  copy(m) { return this.fromArray(m.elements); }
  clone() { return new Matrix4().copy(this); }
  fromArray(a, i = 0) { for (let k = 0; k < 16; k++) this.elements[k] = a[i+k]; return this; }
  toArray(a = [], i = 0) { for (let k = 0; k < 16; k++) a[i+k] = this.elements[k]; return a; }
  multiply(m) { return this.multiplyMatrices(this, m); }
  premultiply(m) { return this.multiplyMatrices(m, this); }
  multiplyMatrices(a, b) {
    const x = a === this ? a.elements.slice() : a.elements, y = b.elements, e = this.elements;
    for (let i = 0; i < 16; i += 4) {
      const u = y[i], v = y[i+1], w = y[i+2], h = y[i+3];
      for (let j = 0; j < 4; j++) e[i+j] = x[j]*u + x[4+j]*v + x[8+j]*w + x[12+j]*h;
    }
    return this;
  }
  makeTranslation(x, y, z) { return this.identity().setPosition(x, y, z); }
  setPosition(x, y, z) {
    this.elements.set(typeof x === 'object' ? x.toArray() : [x, y, z], 12);
    return this;
  }
  compose(p, q, s) {
    const { x, y, z, w } = q, e = this.elements;
    e[0] = (1-2*(y*y+z*z))*s.x; e[1] = 2*(x*y+w*z)*s.x; e[2] = 2*(x*z-w*y)*s.x; e[3] = 0;
    e[4] = 2*(x*y-w*z)*s.y; e[5] = (1-2*(x*x+z*z))*s.y; e[6] = 2*(y*z+w*x)*s.y; e[7] = 0;
    e[8] = 2*(x*z+w*y)*s.z; e[9] = 2*(y*z-w*x)*s.z; e[10] = (1-2*(x*x+y*y))*s.z; e[11] = 0;
    e[12] = p.x; e[13] = p.y; e[14] = p.z; e[15] = 1; return this;
  }
  invert() {
    // Cofactors of a column-major 4x4, including non-affine projections.
    const a = this.elements.slice(), e = this.elements;
    for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) {
      const i = (r+1)%4, j = (r+2)%4, k = (r+3)%4;
      const u = (c+1)%4*4, v = (c+2)%4*4, w = (c+3)%4*4;
      const det = a[u+i]*(a[v+j]*a[w+k]-a[v+k]*a[w+j]) - a[v+i]*(a[u+j]*a[w+k]-a[u+k]*a[w+j])
        + a[w+i]*(a[u+j]*a[v+k]-a[u+k]*a[v+j]);
      e[4*r+c] = ((r+c)&1) ? -det : det;
    }
    const d = a[0]*e[0] + a[1]*e[4] + a[2]*e[8] + a[3]*e[12];
    if (!d) { e.fill(0); return this; }
    for (let i = 0; i < 16; i++) e[i] /= d;
    return this;
  }
  lookAt(eye, target, up) {
    const z = new Vector3().subVectors(eye, target).normalize();
    if (!z.length()) z.z = 1;
    const x = new Vector3().crossVectors(up, z);
    if (!x.length()) x.crossVectors(Math.abs(z.y) > .9 ? new Vector3(0,0,1) : new Vector3(0,1,0), z);
    x.normalize().toArray(this.elements); new Vector3().crossVectors(z, x).toArray(this.elements, 4);
    z.toArray(this.elements, 8); return this;
  }
}
// Preserve double precision when deriving Euler angles near the singularities.
const rotationMatrix = new Matrix4();
const curves = [
  t => t,
  t => t < .5 ? 2*t*t : 1-2*(1-t)**2,
  t => t < .5 ? 4*t**3 : 1-4*(1-t)**3,
  t => .5-.5*Math.cos(t*Math.PI),
  t => t === 1 ? 1 : 1-2**(-10*t),
  t => 1+2.70158*(t-1)**3+1.70158*(t-1)**2,
  t => t*t*(3-2*t),
];
function ease(kind,t) {
  t = Math.min(1,Math.max(0,t));
  return engine?.rattle_eval_easing?.(kind,t) ?? (curves[kind] ?? curves[0])(t);
}
export const Easing = Object.freeze({evaluate:ease,eval:ease,
  linear:t => ease(0,t),quadInOut:t => ease(1,t),cubicInOut:t => ease(2,t),sineInOut:t => ease(3,t),
  expoOut:t => ease(4,t),backOut:t => ease(5,t),smoothstep:t => ease(6,t)});

// OkLab's LMS coordinates are linear in Lab after taking cube roots, so the
// intermediate Lab matrix and its inverse cancel for a straight interpolation.
function lms({r,g,b}) {
  return [Math.cbrt(.4122214708*r+.5363325363*g+.0514459929*b),
    Math.cbrt(.2119034982*r+.6806995451*g+.1073969566*b),
    Math.cbrt(.0883024619*r+.2817188376*g+.6299787005*b)];
}
export class ColorRamp {
  stops = [];
  constructor(colors = []) {
    colors.forEach((c,i) => Array.isArray(c) ? this.addColorStop(...c) : this.addColorStop(i/Math.max(1,colors.length-1),c));
  }
  addColorStop(offset,color) {
    if (!(offset >= 0 && offset <= 1)) throw new RangeError('Color stop outside [0,1]');
    const stop = {offset,color:new Color(color)}, i = this.stops.findIndex(s => s.offset === offset);
    if (i !== -1) this.stops[i] = stop;
    else { this.stops.push(stop); this.stops.sort((a,b) => a.offset-b.offset); }
    return this;
  }
  static lerp(a,b,t,out = new Color()) {
    if (!(a instanceof Color)) a = new Color(a);
    if (!(b instanceof Color)) b = new Color(b);
    if (engine?.rattle_oklab_lerp_rgb) return scratch(12,(p,w) => {
      w.rattle_oklab_lerp_rgb(a.r,a.g,a.b,b.r,b.g,b.b,t,p);
      return out.setRGB(...new Float32Array(w.memory.buffer,p,3));
    });
    const end = lms(b), [l,m,s] = lms(a).map((v,i) => (v+(end[i]-v)*t)**3);
    return out.setRGB(4.0767416621*l-3.3077115913*m+.2309699292*s,
      -1.2684380046*l+2.6097574011*m-.3413193965*s,-.0041960863*l-.7034186147*m+1.707614701*s);
  }
  sample(t,out = new Color()) {
    const stops = this.stops, i = stops.findIndex(s => t <= s.offset);
    if (!stops.length) return out.setRGB(0,0,0);
    if (i <= 0) return out.copy(stops.at(i).color);
    const a = stops[i-1], b = stops[i];
    return ColorRamp.lerp(a.color,b.color,(t-a.offset)/(b.offset-a.offset),out);
  }
}

export class Object3D extends Disposable.EventSource {
  static DEFAULT_MATRIX_AUTO_UPDATE = true;
  static DEFAULT_MATRIX_WORLD_AUTO_UPDATE = true;
  isObject3D = true; animations = [];
  modelViewMatrix = new Matrix4(); normalMatrix = new Matrix3();
  matrixWorldNeedsUpdate = false; matrixWorldAutoUpdate = Object3D.DEFAULT_MATRIX_WORLD_AUTO_UPDATE;
  constructor() {
    super(); this.type = new.target.name;
    this.name = ''; this.parent = null; this.children = []; this.visible = true; this.userData = {};
    this.position = new Vector3(); this.rotation = new Euler(); this.quaternion = new Quaternion();
    this.rotation.changed = () => this.quaternion.setFromEuler(this.rotation, false);
    this.quaternion.changed = () => this.rotation.setFromQuaternion(this.quaternion,this.rotation.order,false);
    this.scale = new Vector3(1,1,1); this.up = new Vector3(0,1,0);
    this.matrix = new Matrix4(); this.matrixWorld = new Matrix4(); this.matrixAutoUpdate = Object3D.DEFAULT_MATRIX_AUTO_UPDATE;
    this.castShadow = false; this.receiveShadow = false; this.renderOrder = 0;
    this.layers = new Layers(); this.frustumCulled = true;
  }
  onBeforeRender() {}
  onAfterRender() {}
  applyMatrix4(m) {
    if (this.matrixAutoUpdate) this.updateMatrix();
    this.matrix.premultiply(m).decompose(this.position,this.quaternion,this.scale); return this;
  }
  rotateOnAxis(axis,angle) { this.quaternion.multiply(new Quaternion().setFromAxisAngle(axis,angle)); return this; }
  rotateOnWorldAxis(axis,angle) { this.quaternion.premultiply(new Quaternion().setFromAxisAngle(axis,angle)); return this; }
  rotateX(angle) { return this.rotateOnAxis(xAxis,angle); }
  rotateY(angle) { return this.rotateOnAxis(yAxis,angle); }
  rotateZ(angle) { return this.rotateOnAxis(zAxis,angle); }
  translateOnAxis(axis,distance) { this.position.addScaledVector(axis.clone().applyQuaternion(this.quaternion),distance); return this; }
  translateX(distance) { return this.translateOnAxis(xAxis,distance); }
  translateY(distance) { return this.translateOnAxis(yAxis,distance); }
  translateZ(distance) { return this.translateOnAxis(zAxis,distance); }
  localToWorld(v) { this.updateWorldMatrix(true,false); return v.applyMatrix4(this.matrixWorld); }
  worldToLocal(v) { this.updateWorldMatrix(true,false); return v.applyMatrix4(this.matrixWorld.clone().invert()); }
  removeFromParent() { this.parent?.remove(this); return this; }
  clear() { return this.remove(...this.children); }
  getObjectById(id) { return this.getObjectByProperty('id',id); }
  getObjectByName(name) { return this.getObjectByProperty('name',name); }
  getObjectByProperty(key,value) {
    if (this[key]===value) return this;
    for (const child of this.children) { const found = child.getObjectByProperty(key,value); if (found) return found; }
  }
  getWorldPosition(out = new Vector3()) { this.updateWorldMatrix(true,false); return out.setFromMatrixPosition(this.matrixWorld); }
  getWorldQuaternion(out = new Quaternion()) {
    this.updateWorldMatrix(true,false); this.matrixWorld.decompose(new Vector3(),out,new Vector3()); return out;
  }
  getWorldScale(out = new Vector3()) {
    this.updateWorldMatrix(true,false); this.matrixWorld.decompose(new Vector3(),new Quaternion(),out); return out;
  }
  getWorldDirection(out = new Vector3()) { this.updateWorldMatrix(true,false); return out.setFromMatrixColumn(this.matrixWorld,2).normalize(); }
  clone(recursive = true) {
    const out = this.isInstancedMesh ? new this.constructor(this.geometry,this.material,this.instanceMatrix.count) : new this.constructor();
    return out.copy(this,recursive);
  }
  copy(src,recursive = true) {
    if (src===this) return this;
    for (const key of ['name','visible','matrixAutoUpdate','matrixWorldAutoUpdate','matrixWorldNeedsUpdate','castShadow',
      'receiveShadow','renderOrder','frustumCulled','geometry','skeleton','bindMode','environment','intensity','distance','decay',
      'angle','penumbra','width','height','count']) if (key in src) this[key] = src[key];
    this.rotation.order = src.rotation.order;
    for (const key of ['position','quaternion','up','scale','matrix','matrixWorld','bindMatrix','bindMatrixInverse',
      'center','color','groundColor']) if (src[key] && this[key]) this[key].copy(src[key]);
    this.layers.mask = src.layers.mask; this.userData = JSON.parse(JSON.stringify(src.userData));
    this.animations = src.animations.slice();
    if (src.material) this.material = Array.isArray(src.material) ? src.material.slice() : src.material;
    if (src.isScene) this.background = src.background?.clone?.() ?? src.background;
    if (src.target) this.target = src.target.clone();
    if (src.shadow) this.shadow = {...src.shadow,camera:src.shadow.camera.clone(),mapSize:src.shadow.mapSize?.clone(),matrix:src.shadow.matrix?.clone()};
    if (src.isInstancedMesh) {
      this.instanceMatrix = src.instanceMatrix.clone(); this.instanceColor = src.instanceColor?.clone() ?? null;
      this.boundingBox = src.boundingBox?.clone() ?? null; this.boundingSphere = src.boundingSphere?.clone() ?? null;
      this.indirect = src.indirect;
    }
    if (src.bonePalette) this.bonePalette = src.bonePalette.slice();
    if (recursive) for (const child of src.children) this.add(child.clone());
    return this;
  }
  add(...nodes) {
    for (const node of nodes) {
      for (let p = this; p; p = p.parent) if (node === p) throw new Error('Cyclic scene graph');
      node.parent?.remove(node); node.parent = this; this.children.push(node);
      node.dispatchEvent?.({type:'added'}); this.dispatchEvent({type:'childadded',child:node});
    }
    return this;
  }
  remove(...nodes) {
    for (const node of nodes) if (node.parent === this) {
      this.children.splice(this.children.indexOf(node),1); node.parent = null;
      node.dispatchEvent?.({type:'removed'}); this.dispatchEvent({type:'childremoved',child:node});
    }
    return this;
  }
  traverse(fn) { fn(this); for (const child of this.children) child.traverse(fn); }
  traverseVisible(fn) { if (this.visible) { fn(this); for (const child of this.children) child.traverseVisible(fn); } }
  updateMatrix() { this.matrix.compose(this.position,this.quaternion,this.scale); this.matrixWorldNeedsUpdate = true; }
  updateWorldMatrix(updateParents,updateChildren) {
    if (updateParents) this.parent?.updateWorldMatrix(true,false);
    if (this.matrixAutoUpdate) this.updateMatrix();
    if (this.matrixWorldAutoUpdate) {
      if (this.parent) this.matrixWorld.multiplyMatrices(this.parent.matrixWorld,this.matrix);
      else this.matrixWorld.copy(this.matrix);
    }
    if (updateChildren) for (const child of this.children) child.updateWorldMatrix(false,true);
  }
  updateMatrixWorld(force = false) {
    if (this.matrixAutoUpdate || this.matrixWorldNeedsUpdate || force) {
      this.updateWorldMatrix(false,false); this.matrixWorldNeedsUpdate = false; force = true;
    }
    for (const child of this.children) child.updateMatrixWorld(force);
  }
  lookAt(x, y, z) {
    const target = typeof x === 'object' ? x : new Vector3(x,y,z);
    this.updateWorldMatrix(true,false);
    const eye = new Vector3().setFromMatrixPosition(this.matrixWorld), m = new Matrix4();
    if (this.isCamera || this.isLight) m.lookAt(eye, target, this.up);
    else m.lookAt(target, eye, this.up);
    if (this.parent) {
      m.premultiply(this.parent.matrixWorld.clone().invert());
      for (const i of [0,4,8]) eye.fromArray(m.elements,i).normalize().toArray(m.elements,i);
    }
    this.quaternion.setFromRotationMatrix(m); return this;
  }
}
export class Group extends Object3D { isGroup = true; }
function resourcesFor(assets) {
  const resources = new Set();
  function add(asset) {
    if (!asset || resources.has(asset)) return;
    if (Array.isArray(asset) || asset instanceof Set) { for (const item of asset) add(item); return; }
    if (asset instanceof Object3D) {
      asset.traverse(node => {
        add(node.geometry); add(node.material);
        if (node.background?.isTexture) add(node.background);
        if (node.environment?.isTexture) add(node.environment);
      });
      return;
    }
    resources.add(asset);
    if (asset.isRenderTarget) {
      add(asset.texture);
      if (asset.ownsDepthTexture) add(asset.depthTexture);
    }
    if (asset.isMaterial) {
      for (const value of Object.values(asset)) if (value?.isTexture) add(value);
      for (const uniform of Object.values(asset.uniforms ?? {})) {
        const value = uniform?.value ?? uniform;
        if (value?.isTexture || value?.isRenderTarget) add(value);
        if (Array.isArray(value)) for (const item of value) if (item?.isTexture || item?.isRenderTarget) add(item);
      }
      add(asset.extraPasses);
    }
  }
  add(assets); return resources;
}
// Release only entries tagged by Disposable.onDispose for this renderer. Never invoke an
// unowned cleanup callback: it may belong to another context sharing the same asset.
export function releaseSharedResources(renderer,assets) {
  if (!renderer) throw new TypeError('Expected a renderer');
  for (const resource of resourcesFor(assets)) {
    for (const release of resource._cleanup ?? []) {
      if (release.renderer === renderer || (renderer.impl && release.renderer === renderer.impl)) {
        resource._cleanup.delete(release); release();
      }
    }
  }
}
export class Scene extends Object3D {
  isScene = true; isDisposed = false; background = null;
  // v0.1 lifecycle contract: no arguments owns the assets. Shared views opt out with
  // dispose({shared:true}) or dispose({recursive:false}); neither invalidates another view.
  dispose(options = {}) {
    if (this.isDisposed) return;
    this.isDisposed = true;
    if (options.recursive ?? !options.shared) for (const resource of resourcesFor(this)) resource.dispose?.();
    this.clear();
    this.background = this.environment = null;
  }
}
export class Camera extends Object3D {
  type = 'Camera'; isCamera = true; coordinateSystem = 2000; projectionMatrix = new Matrix4(); projectionMatrixInverse = new Matrix4();
  matrixWorldInverse = new Matrix4(); zoom = 1; view = null;
  get depthClip() { return this.coordinateSystem === 2001 ? 'zero-to-one' : 'negative-one-to-one'; }
  set depthClip(value) { this.coordinateSystem = value === 'zero-to-one' ? 2001 : 2000; }
  getWorldDirection(out = new Vector3()) {
    this.updateWorldMatrix(true,false);
    return out.fromArray(this.matrixWorld.elements,8).multiplyScalar(-1).normalize();
  }
  copy(src,recursive = true) {
    super.copy(src,recursive);
    for (const key of ['zoom','near','far','aspect','fov','left','right','top','bottom','focus','filmGauge','filmOffset',
      'depthClip','coordinateSystem']) if (key in src) this[key] = src[key];
    this.view = src.view ? {...src.view} : null;
    for (const key of ['matrixWorldInverse','projectionMatrix','projectionMatrixInverse']) this[key].copy(src[key]);
    return this;
  }
  updateMatrixWorld(force) {
    // Stereo rigs supply their eye matrices directly rather than composing TRS.
    super.updateMatrixWorld(force || !this.matrixAutoUpdate);
  }
  updateWorldMatrix(parents,children) { super.updateWorldMatrix(parents,children); this.matrixWorldInverse.copy(this.matrixWorld).invert(); }
  setViewOffset(fullWidth,fullHeight,offsetX,offsetY,width,height) {
    if (this.isPerspectiveCamera) this.aspect = fullWidth/fullHeight;
    this.view = {enabled:true,fullWidth,fullHeight,offsetX,offsetY,width,height};
    this.updateProjectionMatrix(); return this;
  }
  clearViewOffset() { this.view = null; this.updateProjectionMatrix(); return this; }
  _project(elements) {
    const v = this.view;
    if (v?.enabled) {
      // Crop in clip space. View offsets are measured from the upper left.
      for (let i = 0; i < 16; i += 4) {
        elements[i] = (elements[i]*v.fullWidth + elements[i+3]*(v.fullWidth-2*v.offsetX-v.width))/v.width;
        elements[i+1] = (elements[i+1]*v.fullHeight + elements[i+3]*(2*v.offsetY+v.height-v.fullHeight))/v.height;
      }
    }
    if (this.depthClip !== 'zero-to-one') for (let i = 2; i < 16; i += 4) elements[i] = 2*elements[i]-elements[i+1];
    this.projectionMatrix.fromArray(elements);
    this.projectionMatrixInverse.copy(this.projectionMatrix).invert();
  }
}
export class PerspectiveCamera extends Camera {
  type = 'PerspectiveCamera'; isPerspectiveCamera = true;
  constructor(fov = 50, aspect = 1, near = .1, far = 2000) {
    super(); Object.assign(this, { fov, aspect, near, far }); this.updateProjectionMatrix();
  }
  updateProjectionMatrix() {
    const { near, far } = this, f = this.zoom / Math.tan(this.fov*Math.PI/360), z = far === Infinity ? -1 : far/(near-far);
    this._project([f/this.aspect,0,0,0, 0,f,0,0, 0,0,z,-1, 0,0,near*z,0]);
  }
}
export class OrthographicCamera extends Camera {
  type = 'OrthographicCamera'; isOrthographicCamera = true;
  constructor(left = -1, right = 1, top = 1, bottom = -1, near = .1, far = 2000) {
    super(); Object.assign(this, { left, right, top, bottom, near, far }); this.updateProjectionMatrix();
  }
  updateProjectionMatrix() {
    const { left, right, top, bottom, near, far, zoom } = this;
    const x = zoom/(right-left), y = zoom/(top-bottom), z = 1/(near-far);
    this._project([2*x,0,0,0, 0,2*y,0,0, 0,0,z,0, -(right+left)*x,-(top+bottom)*y,near*z,1]);
  }
}

function componentScale(a) {
  if (a instanceof Float32Array || a instanceof Float64Array) return 0;
  const signed = a instanceof Int8Array || a instanceof Int16Array || a instanceof Int32Array;
  return 2**(8*a.BYTES_PER_ELEMENT-Number(signed))-1;
}
export class BufferAttribute {
  name = ''; isBufferAttribute = true; usage = 35044; gpuType = 5126; updateRanges = [];
  constructor(array, itemSize, normalized = false) {
    if (array!==undefined && (!ArrayBuffer.isView(array) || !Number.isInteger(itemSize) || itemSize<1 || array.length%itemSize)) {
      throw new Error('Expected a typed array of whole items');
    }
    Object.assign(this,{array,itemSize,normalized,count:array===undefined ? 0 : array.length/itemSize,version:0});
  }
  set needsUpdate(value) { if (value) this.version++; }
  getComponent(i,k) {
    const v = this.array[i*this.itemSize+k], s = this.normalized && componentScale(this.array);
    return s ? Math.max(-1,v/s) : v;
  }
  setComponent(i,k,v) {
    const s = this.normalized && componentScale(this.array);
    this.array[i*this.itemSize+k] = s ? Math.round(v*s) : v; return this;
  }
  getX(i) { return this.getComponent(i,0); }
  getY(i) { return this.getComponent(i,1); }
  getZ(i) { return this.getComponent(i,2); }
  getW(i) { return this.getComponent(i,3); }
  setX(i,x) { return this.setComponent(i,0,x); }
  setY(i,y) { return this.setComponent(i,1,y); }
  setZ(i,z) { return this.setComponent(i,2,z); }
  setW(i,w) { return this.setComponent(i,3,w); }
  setXY(i,x,y) { return this.setX(i,x).setY(i,y); }
  setXYZ(i,x,y,z) { return this.setXY(i,x,y).setZ(i,z); }
  setXYZW(i,x,y,z,w) { return this.setXYZ(i,x,y,z).setW(i,w); }
  set(array,offset = 0) { this.array.set(array,offset); return this; }
  copyAt(i,src,j) {
    for (let k=0;k<this.itemSize;k++) this.setComponent(i,k,src.getComponent(j,k));
    return this;
  }
  clone() { return new this.constructor(this.array,this.itemSize).copy(this); }
  copy(src) {
    this.array = src.array.slice();
    for (const key of ['name','itemSize','count','normalized','usage','gpuType','meshPerAttribute']) if (key in src) this[key] = src[key];
    return this;
  }
  _transform(fn) {
    const v = new Vector3();
    for (let i=0;i<this.count;i++) { fn(v.fromBufferAttribute(this,i)); this.setXYZ(i,v.x,v.y,v.z); }
    return this;
  }
  applyMatrix4(m) { return this._transform(v => v.applyMatrix4(m)); }
  applyNormalMatrix(m) { return this._transform(v => v.applyNormalMatrix(m)); }
  transformDirection(m) { return this._transform(v => v.transformDirection(m)); }
  setUsage(usage) { this.usage = usage; return this; }
  addUpdateRange(start,count) { this.updateRanges.push({start,count}); }
  clearUpdateRanges() { this.updateRanges.length = 0; }
}
export class InstancedBufferAttribute extends BufferAttribute {
  isInstancedBufferAttribute = true;
  constructor(array,itemSize,normalized = false,meshPerAttribute = 1) {
    super(array,itemSize,normalized); this.meshPerAttribute = meshPerAttribute;
  }
}
export class BufferGeometry extends Disposable {
  isBufferGeometry = true; name = ''; type = 'BufferGeometry'; userData = {};
  boundingBox = null; boundingSphere = null; morphAttributes = {}; morphTargetsRelative = false;
  attributes = {}; index = null; version = 0; groups = []; drawRange = {start:0,count:Infinity};
  set needsUpdate(v) { if (v) { this.isDisposed = false; this.version++; } }
  setAttribute(name,attr) { this.attributes[name] = attr; this.needsUpdate = true; return this; }
  getIndex() { return this.index; }
  clone() { return new this.constructor().copy(this); }
  copy(src) {
    const shared = {};
    this.name = src.name; this.userData = src.userData;
    this.index = src.index?.clone(shared) ?? null;
    this.attributes = Object.fromEntries(Object.entries(src.attributes).map(([k,a]) => [k,a.clone(shared)]));
    this.morphAttributes = Object.fromEntries(Object.entries(src.morphAttributes).map(([k,attrs]) => [k,attrs.map(a => a.clone(shared))]));
    this.morphTargetsRelative = src.morphTargetsRelative;
    this.groups = src.groups.map(g => ({...g})); this.drawRange = {...src.drawRange};
    this.boundingBox = src.boundingBox?.clone() ?? null; this.boundingSphere = src.boundingSphere?.clone() ?? null;
    if (src.parameters) this.parameters = {...src.parameters};
    if (src.isInstancedBufferGeometry) this.instanceCount = src.instanceCount;
    this.needsUpdate = true; return this;
  }
  setFromPoints(points) {
    const a = new Float32Array(points.length*3);
    points.forEach(({x,y,z},i) => { a[3*i] = x; a[3*i+1] = y; a[3*i+2] = z ?? 0; });
    return this.setAttribute('position',new BufferAttribute(a,3));
  }
  _positionBounds(box) {
    const p = this.attributes.position;
    if (!p) return box.makeEmpty();
    box.setFromBufferAttribute(p);
    const morph = new Box3();
    for (const attr of this.morphAttributes.position ?? []) {
      morph.setFromBufferAttribute(attr);
      if (this.morphTargetsRelative) { morph.min.add(box.min); morph.max.add(box.max); }
      box.union(morph);
    }
    return box;
  }
  computeBoundingBox() { this._positionBounds(this.boundingBox ??= new Box3()); }
  computeBoundingSphere() {
    const sphere = this.boundingSphere ??= new Sphere(), p = this.attributes.position;
    if (!p) return;
    this._positionBounds(new Box3()).getCenter(sphere.center);
    const v = new Vector3(), base = new Vector3(); let max = 0;
    for (const a of [p,...(this.morphAttributes.position ?? [])]) for (let i=0;i<a.count;i++) {
      v.fromBufferAttribute(a,i);
      if (a!==p && this.morphTargetsRelative) v.add(base.fromBufferAttribute(p,i));
      max = Math.max(max,v.distanceToSquared(sphere.center));
    }
    sphere.radius = Math.sqrt(max);
  }
  applyMatrix4(m) {
    const {position,normal,tangent} = this.attributes;
    if (position) position.applyMatrix4(m).needsUpdate = true;
    if (normal) normal.applyNormalMatrix(new Matrix3().getNormalMatrix(m)).needsUpdate = true;
    if (tangent) tangent.transformDirection(m).needsUpdate = true;
    if (this.boundingBox) this.computeBoundingBox();
    if (this.boundingSphere) this.computeBoundingSphere();
    return this;
  }
  rotateX(a) { return this.applyMatrix4(new Matrix4().makeRotationX(a)); }
  rotateY(a) { return this.applyMatrix4(new Matrix4().makeRotationY(a)); }
  rotateZ(a) { return this.applyMatrix4(new Matrix4().makeRotationZ(a)); }
  scale(x,y,z) { return this.applyMatrix4(new Matrix4().makeScale(x,y,z)); }
  translate(x,y,z) { return this.applyMatrix4(new Matrix4().makeTranslation(x,y,z)); }
  center() {
    this.computeBoundingBox(); const c = this.boundingBox.getCenter(); return this.translate(-c.x,-c.y,-c.z);
  }
  toNonIndexed() {
    if (!this.index) return this;
    const g = new BufferGeometry(), indices = this.index.array;
    function expand(a) {
      const size = a.itemSize, data = new a.array.constructor(indices.length*size);
      for (let i=0;i<indices.length;i++) {
        const start = a.isInterleavedBufferAttribute ? indices[i]*a.data.stride+a.offset : indices[i]*size;
        data.set(a.array.subarray(start,start+size),i*size);
      }
      return new BufferAttribute(data,size,a.normalized);
    }
    for (const [k,a] of Object.entries(this.attributes)) g.setAttribute(k,expand(a));
    for (const [k,attrs] of Object.entries(this.morphAttributes)) g.morphAttributes[k] = attrs.map(expand);
    g.morphTargetsRelative = this.morphTargetsRelative; g.groups = this.groups.map(group => ({...group})); return g;
  }
  computeTangents() {
    const {position:p,normal,uv} = this.attributes;
    if (!this.index || !p || !normal || !uv) return;
    if (!this.attributes.tangent) this.setAttribute('tangent',new BufferAttribute(new Float32Array(p.count*4),4));
    const tangent = this.attributes.tangent, indices = this.index.array;
    const u = Array.from({length:p.count},() => new Vector3()), v = u.map(() => new Vector3());
    const a = new Vector3(), ab = new Vector3(), ac = new Vector3(), du = new Vector3(), dv = new Vector3();
    for (const {start,count} of this.groups.length ? this.groups : [{start:0,count:indices.length}]) {
      for (let i=start;i+2<start+count;i+=3) {
        const x = indices[i], y = indices[i+1], z = indices[i+2];
        a.fromBufferAttribute(p,x); ab.fromBufferAttribute(p,y).sub(a); ac.fromBufferAttribute(p,z).sub(a);
        const s = uv.getX(y)-uv.getX(x), t = uv.getY(y)-uv.getY(x);
        const h = uv.getX(z)-uv.getX(x), k = uv.getY(z)-uv.getY(x), inv = 1/(s*k-h*t);
        if (!Number.isFinite(inv)) continue;
        du.copy(ab).multiplyScalar(k).addScaledVector(ac,-t).multiplyScalar(inv);
        dv.copy(ac).multiplyScalar(s).addScaledVector(ab,-h).multiplyScalar(inv);
        for (const id of [x,y,z]) { u[id].add(du); v[id].add(dv); }
      }
    }
    for (const id of indices) {
      const n = a.fromBufferAttribute(normal,id), t = du.copy(u[id]).addScaledVector(n,-n.dot(u[id])).normalize();
      const w = dv.crossVectors(n,u[id]).dot(v[id])<0 ? -1 : 1;
      tangent.setXYZW(id,t.x,t.y,t.z,w);
    }
    tangent.needsUpdate = true;
  }
  getAttribute(name) { return this.attributes[name]; }
  deleteAttribute(name) { delete this.attributes[name]; this.version++; return this; }
  addGroup(start,count,materialIndex = 0) { this.groups.push({start,count,materialIndex}); return this; }
  clearGroups() { this.groups.length = 0; return this; }
  setDrawRange(start,count) { Object.assign(this.drawRange,{start,count}); return this; }
  // Picking and programmable rendering must interpret index/vertex offsets identically.
  *drawGroups(materials) {
    const range = this.drawRange;
    let limit = this.index?.count ?? this.attributes.position?.count;
    if (limit === undefined) {
      // Programmable draws can rename position or generate vertices entirely from vertex ID.
      limit = Infinity;
      for (const attr of Object.values(this.attributes)) if (!attr.isInstancedBufferAttribute) limit = Math.min(limit,attr.count);
    }
    for (const group of this.groups.length ? this.groups : [null]) {
      const materialIndex = group?.materialIndex ?? 0;
      const material = Array.isArray(materials) ? materials[materialIndex] : materials;
      if (!material || material.isDisposed || material.visible === false) continue;
      const start = Math.max(0,range.start,group?.start ?? 0);
      const end = Math.min(limit,range.start+range.count,group ? group.start+group.count : Infinity);
      if (end > start && Number.isFinite(end)) yield {group,material,materialIndex,start,count:end-start};
    }
  }
  setIndex(index) {
    this.index = !index || index.isBufferAttribute ? index : new BufferAttribute(Uint32Array.from(index),1);
    this.needsUpdate = true; return this;
  }
  computeVertexNormals() {
    const p = this.attributes.position, indices = this.index?.array, data = new Float32Array(p.count*3);
    const a = new Vector3(), b = new Vector3(), c = new Vector3();
    for (let i = 0; i+2 < (indices?.length ?? p.count); i += 3) {
      const x = 3*(indices?.[i] ?? i), y = 3*(indices?.[i+1] ?? i+1), z = 3*(indices?.[i+2] ?? i+2);
      a.fromArray(p.array,x); b.fromArray(p.array,y).sub(a); c.fromArray(p.array,z).sub(a); b.cross(c);
      for (const j of [x,y,z]) { data[j] += b.x; data[j+1] += b.y; data[j+2] += b.z; }
    }
    for (let i = 0; i < data.length; i += 3) a.fromArray(data,i).normalize().toArray(data,i);
    return this.setAttribute('normal', new BufferAttribute(data,3));
  }
}
export class InstancedBufferGeometry extends BufferGeometry {
  isInstancedBufferGeometry = true; instanceCount = Infinity;
}
export class DataTexture extends Texture {
  isDataTexture = true; flipY = false; unpackAlignment = 1;
  // Keep the four-argument 0.2 constructor arity when adding an optional upload type.
  constructor(data,width,height,format,type = undefined) {
    super({data:data ?? null,width:width ?? 1,height:height ?? 1},format,type);
  }
}
export class CubeTexture extends Texture {
  isCubeTexture = true; flipY = false; mapping = 301;
  constructor(images = []) { super(images); }
  get images() { return this.image; }
  set images(images) { this.image = images; }
}
export class MeshBasicMaterial extends Material { isMeshBasicMaterial = true; }
export class MeshLambertMaterial extends Material { isMeshLambertMaterial = true; }
export class MeshStandardMaterial extends Material { isMeshStandardMaterial = true; }
export class MeshPhysicalMaterial extends MeshStandardMaterial { isMeshPhysicalMaterial = true; }
export class PointsMaterial extends Material {
  isPointsMaterial = true;
  constructor(params) { super({size:1,sizeAttenuation:true,...params}); }
}
export class LineBasicMaterial extends Material {
  isLineBasicMaterial = true;
  constructor(params) { super({linewidth:1,...params}); }
}
export class SpriteMaterial extends Material {
  isSpriteMaterial = true;
  constructor(params) { super({rotation:0,sizeAttenuation:true,transparent:true,...params}); }
}
export class Points extends Object3D {
  isPoints = true;
  constructor(geometry = new BufferGeometry(),material = new PointsMaterial()) { super(); Object.assign(this,{geometry,material}); }
}
export class Line extends Object3D {
  isLine = true;
  constructor(geometry = new BufferGeometry(),material = new LineBasicMaterial()) { super(); Object.assign(this,{geometry,material}); }
  computeLineDistances() {
    const pos = this.geometry?.attributes?.position;
    if (!pos) return this;
    const dist = new Float32Array(pos.count);
    const a = new Vector3(), b = new Vector3();
    if (this.isLineSegments) {
      for (let i = 0; i + 1 < pos.count; i += 2) {
        a.fromArray(pos.array, i * 3); b.fromArray(pos.array, (i + 1) * 3);
        dist[i] = i ? dist[i - 1] : 0; dist[i + 1] = dist[i] + a.distanceTo(b);
      }
    } else {
      for (let i = 1; i < pos.count; i++) {
        a.fromArray(pos.array, (i - 1) * 3); b.fromArray(pos.array, i * 3);
        dist[i] = dist[i - 1] + a.distanceTo(b);
      }
    }
    this.geometry.setAttribute('lineDistance', new BufferAttribute(dist, 1));
    return this;
  }
}
export class LineSegments extends Line { isLineSegments = true; }
export class Sprite extends Object3D {
  isSprite = true; center = new Vector2(.5,.5);
  constructor(material = new SpriteMaterial()) { super(); this.material = material; }
}
export class Light extends Object3D {
  isLight = true;
  constructor(color, intensity = 1) { super(); this.color = new Color(color); this.intensity = intensity; }
}
function shadow(camera) { return {camera,mapSize:new Vector2(2048,2048),bias:0,normalBias:0,radius:1,map:null,matrix:new Matrix4()}; }
export class DirectionalLight extends Light {
  isDirectionalLight = true; target = new Object3D(); shadow = shadow(new OrthographicCamera(-20,20,20,-20,.1,150));
  constructor(...args) { super(...args); this.position.set(0,1,0); }
}
export class PointLight extends Light {
  isPointLight = true;
  constructor(color,intensity,distance = 0,decay = 2) {
    super(color,intensity); Object.assign(this,{distance,decay});
    this.shadow = shadow(new PerspectiveCamera(90,1,.1,distance || 500));
  }
}
export class SpotLight extends PointLight {
  isSpotLight = true; target = new Object3D();
  constructor(color, intensity, distance, angle = Math.PI/3, penumbra = 0, decay) {
    super(color, intensity, distance, decay); Object.assign(this, { angle, penumbra }); this.position.set(0,1,0);
  }
}
export class AmbientLight extends Light { isAmbientLight = true; }
export class HemisphereLight extends Light {
  isHemisphereLight = true;
  constructor(sky, ground, intensity) { super(sky, intensity); this.groundColor = new Color(ground); }
}
export class RectAreaLight extends Light {
  isRectAreaLight = true;
  constructor(color, intensity, width = 10, height = 10) { super(color, intensity); Object.assign(this, { width, height }); }
}
export class Mesh extends Object3D {
  isMesh = true;
  constructor(geometry = new BufferGeometry(), material = new MeshBasicMaterial()) { super(); Object.assign(this, { geometry, material }); }
}
export class InstancedMesh extends Mesh {
  isInstancedMesh = true; boundingBox = null; boundingSphere = null;
  constructor(geometry, material, count = 0) {
    super(geometry, material); this.count = count;
    this.instanceMatrix = new InstancedBufferAttribute(new Float32Array(16*count),16);
    this.instanceColor = new InstancedBufferAttribute(new Float32Array(3*count).fill(1),3);
    for (let i = 0; i < count; i++) this.instanceMatrix.array.set(identity, 16*i);
  }
  setMatrixAt(i, m) { m.toArray(this.instanceMatrix.array, 16*i); this.instanceMatrix.needsUpdate = true; }
  setColorAt(i, c) { c.toArray(this.instanceColor.array, 3*i); this.instanceColor.needsUpdate = true; }
  getMatrixAt(i,m) {
    const data = this.indirect?.instances;
    if (data) return m.fromArray(new Float32Array(data.buffer,data.byteOffset+96*i,16));
    return m.fromArray(this.instanceMatrix.array,16*i);
  }
  getColorAt(i,c) { return c.fromArray(this.instanceColor.array,3*i); }
  _bounds(key) {
    const result = this[key].makeEmpty(), m = new Matrix4(), local = this.geometry[key], transformed = local.clone();
    for (let i=0;i<this.count;i++) result.union(transformed.copy(local).applyMatrix4(this.getMatrixAt(i,m)));
  }
  computeBoundingBox() {
    if (!this.geometry.boundingBox) this.geometry.computeBoundingBox();
    this.boundingBox ??= new Box3(); this._bounds('boundingBox');
  }
  computeBoundingSphere() {
    if (!this.geometry.boundingSphere) this.geometry.computeBoundingSphere();
    this.boundingSphere ??= new Sphere(); this._bounds('boundingSphere');
  }
  dispose() { this._packed = null; this.dispatchEvent({type:'dispose'}); }
  // Zero-copy frame packet: the caller refreshes these views after any WASM memory growth.
  setIndirect(instances, commands) {
    if (instances.byteLength % 96 || commands.byteLength % 20) throw new Error('Invalid Rattle indirect packet');
    this.count = instances.byteLength / 96; this.indirect = { instances, commands }; return this;
  }
}
export class AnimationClip {
  constructor(name = '',duration = -1,tracks = []) {
    this.name = name; this.tracks = tracks;
    this.duration = duration < 0 ? tracks.reduce((d,t) => Math.max(d,t.times.at(-1) ?? 0),0) : duration;
  }
  sample(time) { for (const track of this.tracks) track.sample(time); return this; }
}
export class Bone extends Object3D { isBone = true; }
export class Skeleton {
  constructor(bones = [], inverses) {
    this.bones = bones; this.boneInverses = inverses ?? bones.map(b => b.matrixWorld.clone().invert());
    this.boneMatrices = new Float32Array(16*bones.length);
  }
  update(bind = new Matrix4(), inverse = new Matrix4()) {
    const m = new Matrix4();
    this.bones.forEach((bone, i) => m.multiplyMatrices(inverse, bone.matrixWorld).multiply(this.boneInverses[i])
      .multiply(bind).toArray(this.boneMatrices, 16*i));
  }
}
export class SkinnedMesh extends Mesh {
  isSkinnedMesh = true; bindMode = 'attached'; bindMatrix = new Matrix4(); bindMatrixInverse = new Matrix4();
  updateWorldMatrix(parents,children) {
    super.updateWorldMatrix(parents,children);
    this.bindMatrixInverse.copy(this.bindMode==='detached' ? this.bindMatrix : this.matrixWorld).invert();
  }
  bind(skeleton, bindMatrix) {
    this.skeleton = skeleton;
    if (!bindMatrix) {
      this.updateMatrixWorld(); bindMatrix = this.matrixWorld;
      skeleton.boneInverses = skeleton.bones.map(b => b.matrixWorld.clone().invert());
    }
    this.bindMatrix.copy(bindMatrix); this.bindMatrixInverse.copy(bindMatrix).invert(); return this;
  }
  getPalette() {
    if (this.bonePalette) return this.bonePalette;
    this.skeleton.update(this.bindMatrix, this.bindMatrixInverse); return this.skeleton.boneMatrices;
  }
}
CubeCamera.register({ Object3D, PerspectiveCamera, Scene, CubeTexture });
