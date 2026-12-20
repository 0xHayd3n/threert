// Column-major matrices. Accept both Float32 and Float64 element arrays; no DOM or engine dependency.
const clamp = (v,min,max) => Math.max(min,Math.min(max,v));
const lerp = (a,b,t) => a+(b-a)*t;
export class Vector2 {
  isVector2 = true;
  constructor(x = 0, y = 0) { this.set(x, y); }
  get width() { return this.x; } set width(v) { this.x = v; }
  get height() { return this.y; } set height(v) { this.y = v; }
  setX(x) { this.x = x; return this; }
  setY(y) { this.y = y; return this; }
  setScalar(s) { return this.set(s,s); }
  equals(v) { return this.x===v.x && this.y===v.y; }
  fromArray(a,i = 0) { return this.set(a[i],a[i+1]); }
  fromBufferAttribute(a,i) { return this.set(a.getX(i),a.getY(i)); }
  add(v) { return this.addScaledVector(v,1); }
  sub(v) { return this.addScaledVector(v,-1); }
  addScaledVector(v,s) { return this.set(this.x+v.x*s,this.y+v.y*s); }
  lerp(v,t) { return this.lerpVectors(this,v,t); }
  lerpVectors(a,b,t) { return this.set(lerp(a.x,b.x,t),lerp(a.y,b.y,t)); }
  min(v) { return this.set(Math.min(this.x,v.x),Math.min(this.y,v.y)); }
  max(v) { return this.set(Math.max(this.x,v.x),Math.max(this.y,v.y)); }
  negate() { return this.multiplyScalar(-1); }
  multiply(v) { return this.set(this.x*v.x,this.y*v.y); }
  multiplyScalar(s) { return this.set(this.x*s,this.y*s); }
  divide(v) { return this.set(this.x/v.x,this.y/v.y); }
  divideScalar(s) { return this.multiplyScalar(1/s); }
  distanceTo(v) { return Math.sqrt(this.distanceToSquared(v)); }
  distanceToSquared(v) { return (this.x-v.x)**2+(this.y-v.y)**2; }
  lengthSq() { return this.dot(this); }
  length() { return Math.sqrt(this.lengthSq()); }
  normalize() { return this.divideScalar(this.length() || 1); }
  dot(v) { return this.x*v.x+this.y*v.y; }
  cross(v) { return this.x*v.y-this.y*v.x; }
  set(x, y) { this.x = x; this.y = y; return this; }
  copy(v) { return this.set(v.x, v.y); }
  clone() { return new Vector2().copy(this); }
  toArray(a = [], i = 0) { a[i] = this.x; a[i + 1] = this.y; return a; }
}
export class Vector3 {
  isVector3 = true;
  constructor(x = 0, y = 0, z = 0) { this.set(x, y, z); }
  set(x, y, z = this.z) { this.x = x; this.y = y; this.z = z; return this; }
  setX(x) { this.x = x; return this; }
  setY(y) { this.y = y; return this; }
  setZ(z) { this.z = z; return this; }
  getComponent(i) { if (!axes[i]) throw new RangeError(`Invalid component ${i}`); return this[axes[i]]; }
  setComponent(i,v) { if (!axes[i]) throw new RangeError(`Invalid component ${i}`); this[axes[i]] = v; return this; }
  equals(v) { return this.x===v.x && this.y===v.y && this.z===v.z; }
  fromBufferAttribute(a,i) { return this.set(a.getX(i),a.getY(i),a.getZ(i)); }
  addScaledVector(v,s) { return this.set(this.x+v.x*s,this.y+v.y*s,this.z+v.z*s); }
  lerp(v,t) { return this.lerpVectors(this,v,t); }
  lerpVectors(a,b,t) { return this.set(lerp(a.x,b.x,t),lerp(a.y,b.y,t),lerp(a.z,b.z,t)); }
  min(v) { return this.set(Math.min(this.x,v.x),Math.min(this.y,v.y),Math.min(this.z,v.z)); }
  max(v) { return this.set(Math.max(this.x,v.x),Math.max(this.y,v.y),Math.max(this.z,v.z)); }
  negate() { return this.multiplyScalar(-1); }
  multiply(v) { return this.set(this.x*v.x,this.y*v.y,this.z*v.z); }
  divide(v) { return this.set(this.x/v.x,this.y/v.y,this.z/v.z); }
  divideScalar(s) { return this.multiplyScalar(1/s); }
  distanceToSquared(v) { return (this.x-v.x)**2+(this.y-v.y)**2+(this.z-v.z)**2; }
  lengthSq() { return this.dot(this); }
  setLength(length) { return this.normalize().multiplyScalar(length); }
  clampLength(min,max) { return this.setLength(clamp(this.length(),min,max)); }
  angleTo(v) {
    const d = Math.sqrt(this.lengthSq()*v.lengthSq());
    return d===0 ? Math.PI/2 : Math.acos(clamp(this.dot(v)/d,-1,1));
  }
  reflect(n) { return this.addScaledVector(n,-2*this.dot(n)); }
  setFromMatrixColumn(m,i) { return this.fromArray(m.elements,4*i); }
  setFromMatrixScale(m) { return this.set(axisScale(m,0),axisScale(m,4),axisScale(m,8)); }
  project(camera) { return this.applyMatrix4(camera.matrixWorldInverse).applyMatrix4(camera.projectionMatrix); }
  unproject(camera) { return this.applyMatrix4(camera.projectionMatrixInverse).applyMatrix4(camera.matrixWorld); }
  transformDirection(m) {
    const e = m.elements, {x,y,z} = this;
    return this.set(x*e[0]+y*e[4]+z*e[8],x*e[1]+y*e[5]+z*e[9],x*e[2]+y*e[6]+z*e[10]).normalize();
  }
  applyMatrix3(m) {
    const e = m.elements, {x,y,z} = this;
    return this.set(x*e[0]+y*e[3]+z*e[6],x*e[1]+y*e[4]+z*e[7],x*e[2]+y*e[5]+z*e[8]);
  }
  applyNormalMatrix(m) { return this.applyMatrix3(m).normalize(); }
  applyEuler(e) { return this.applyQuaternion(rotation.setFromEuler(e)); }
  applyAxisAngle(axis,angle) { return this.applyQuaternion(rotation.setFromAxisAngle(axis,angle)); }
  applyQuaternion(q) {
    const {x,y,z} = this, a = 2*(q.y*z-q.z*y), b = 2*(q.z*x-q.x*z), c = 2*(q.x*y-q.y*x);
    return this.set(x+q.w*a+q.y*c-q.z*b,y+q.w*b+q.z*a-q.x*c,z+q.w*c+q.x*b-q.y*a);
  }
  setScalar(s) { return this.set(s, s, s); }
  copy(v) { return this.set(v.x, v.y, v.z); }
  clone() { return new Vector3().copy(this); }
  fromArray(a, i = 0) { return this.set(a[i], a[i + 1], a[i + 2]); }
  toArray(a = [], i = 0) { a[i] = this.x; a[i + 1] = this.y; a[i + 2] = this.z; return a; }
  add(v) { return this.set(this.x + v.x, this.y + v.y, this.z + v.z); }
  sub(v) { return this.set(this.x - v.x, this.y - v.y, this.z - v.z); }
  subVectors(a, b) { return this.set(a.x - b.x, a.y - b.y, a.z - b.z); }
  multiplyScalar(s) { return this.set(this.x * s, this.y * s, this.z * s); }
  dot(v) { return this.x * v.x + this.y * v.y + this.z * v.z; }
  cross(v) { return this.crossVectors(this, v); }
  crossVectors(a, b) { return this.set(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x); }
  length() { return Math.sqrt(this.dot(this)); }
  normalize() { return this.multiplyScalar(1 / (this.length() || 1)); }
  distanceTo(v) { return Math.hypot(this.x - v.x, this.y - v.y, this.z - v.z); }
  setFromMatrixPosition(m) { return this.fromArray(m.elements, 12); }
  applyMatrix4(m) {
    const e = m.elements, { x, y, z } = this;
    const w = 1 / (e[3]*x + e[7]*y + e[11]*z + e[15]);
    return this.set(e[0]*x + e[4]*y + e[8]*z + e[12], e[1]*x + e[5]*y + e[9]*z + e[13],
      e[2]*x + e[6]*y + e[10]*z + e[14]).multiplyScalar(w);
  }
}
export class Vector4 {
  isVector4 = true;
  get width() { return this.z; } set width(v) { this.z = v; }
  get height() { return this.w; } set height(v) { this.w = v; }
  fromArray(a,i = 0) { return this.set(a[i],a[i+1],a[i+2],a[i+3]); }
  setFromMatrixPosition(m) { return this.fromArray(m.elements,12); }
  equals(v) { return this.x===v.x && this.y===v.y && this.z===v.z && this.w===v.w; }
  multiplyScalar(s) { return this.set(this.x*s,this.y*s,this.z*s,this.w*s); }
  divideScalar(s) { return this.multiplyScalar(1/s); }
  lengthSq() { return this.dot(this); }
  lerp(v,t) { return this.set(lerp(this.x,v.x,t),lerp(this.y,v.y,t),lerp(this.z,v.z,t),lerp(this.w,v.w,t)); }
  constructor(x = 0, y = 0, z = 0, w = 1) { this.set(x,y,z,w); }
  set(x,y,z,w) { this.x = x; this.y = y; this.z = z; this.w = w; return this; }
  copy(v) { return this.set(v.x,v.y,v.z,v.w); }
  clone() { return new Vector4().copy(this); }
  dot(v) { return this.x*v.x + this.y*v.y + this.z*v.z + this.w*v.w; }
  length() { return Math.sqrt(this.dot(this)); }
  normalize() { const s = this.length() || 1; return this.set(this.x/s,this.y/s,this.z/s,this.w/s); }
  applyMatrix4(m) {
    const {x,y,z,w} = this, e = m.elements;
    return this.set(e[0]*x+e[4]*y+e[8]*z+e[12]*w, e[1]*x+e[5]*y+e[9]*z+e[13]*w,
      e[2]*x+e[6]*y+e[10]*z+e[14]*w, e[3]*x+e[7]*y+e[11]*z+e[15]*w);
  }
  toArray(a = [], i = 0) { a[i] = this.x; a[i+1] = this.y; a[i+2] = this.z; a[i+3] = this.w; return a; }
}

// Signs of the mixed sine products for intrinsic axis rotations (x, y, z, w).
const mixed = {XYZ:[1,-1,1,-1], YXZ:[1,-1,-1,1], ZXY:[-1,1,1,-1],
  ZYX:[-1,1,-1,1], YZX:[1,1,-1,-1], XZY:[-1,-1,1,1]};
export class Quaternion {
  isQuaternion = true;
  constructor(x = 0,y = 0,z = 0,w = 1) { this.set(x,y,z,w); }
  get x() { return this._x; } set x(x) { this._x = x; this.changed?.(); }
  get y() { return this._y; } set y(y) { this._y = y; this.changed?.(); }
  get z() { return this._z; } set z(z) { this._z = z; this.changed?.(); }
  get w() { return this._w; } set w(w) { this._w = w; this.changed?.(); }
  _onChange(fn) { this.changed = fn; return this; }
  set(x,y,z,w,notify = true) {
    this._x = x; this._y = y; this._z = z; this._w = w;
    if (notify) this.changed?.(); return this;
  }
  copy(q) { return this.set(q.x,q.y,q.z,q.w); }
  clone() { return new Quaternion().copy(this); }
  fromArray(a,i = 0) { return this.set(a[i],a[i+1],a[i+2],a[i+3]); }
  toArray(a = [],i = 0) { a[i] = this.x; a[i+1] = this.y; a[i+2] = this.z; a[i+3] = this.w; return a; }
  identity() { return this.set(0,0,0,1); }
  equals(q) { return this.x===q.x && this.y===q.y && this.z===q.z && this.w===q.w; }
  conjugate() { return this.set(-this.x,-this.y,-this.z,this.w); }
  invert() { return this.conjugate(); }
  lengthSq() { return this.dot(this); }
  length() { return Math.sqrt(this.lengthSq()); }
  dot(q) { return this.x*q.x+this.y*q.y+this.z*q.z+this.w*q.w; }
  angleTo(q) { return 2*Math.acos(Math.min(1,Math.abs(this.dot(q)))); }
  normalize() {
    const s = this.length();
    return s===0 ? this.identity() : this.set(this.x/s,this.y/s,this.z/s,this.w/s);
  }
  multiply(q) { return this.multiplyQuaternions(this,q); }
  premultiply(q) { return this.multiplyQuaternions(q,this); }
  multiplyQuaternions({x,y,z,w},q) {
    return this.set(w*q.x+x*q.w+y*q.z-z*q.y,w*q.y-x*q.z+y*q.w+z*q.x,
      w*q.z+x*q.y-y*q.x+z*q.w,w*q.w-x*q.x-y*q.y-z*q.z);
  }
  setFromAxisAngle(axis,a) { const s = Math.sin(a/2); return this.set(axis.x*s,axis.y*s,axis.z*s,Math.cos(a/2)); }
  setFromEuler({x,y,z,order = 'XYZ'},notify = true) {
    const a = Math.cos(x/2), b = Math.cos(y/2), c = Math.cos(z/2);
    const u = Math.sin(x/2), v = Math.sin(y/2), w = Math.sin(z/2), signs = mixed[order];
    if (!signs) throw new RangeError('Invalid Euler order');
    return this.set(u*b*c+signs[0]*a*v*w,a*v*c+signs[1]*u*b*w,a*b*w+signs[2]*u*v*c,a*b*c+signs[3]*u*v*w,notify);
  }
  setFromUnitVectors(a,b) {
    const w = a.dot(b)+1;
    if (w<Number.EPSILON) {
      if (Math.abs(a.x)>Math.abs(a.z)) this.set(-a.y,a.x,0,0,false);
      else this.set(0,-a.z,a.y,0,false);
    } else this.set(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x,w,false);
    return this.normalize();
  }
  slerp(q,t) { return this.slerpQuaternions(this,q,t); }
  slerpQuaternions(a,b,t) {
    if (t===0) return this===a ? this : this.copy(a);
    if (t===1) return this.copy(b);
    const dot = a.dot(b), cos = Math.abs(dot), sinSq = 1-cos*cos;
    if (cos>=1) return this===a ? this : this.copy(a);
    const linear = sinSq<=Number.EPSILON, sin = Math.sqrt(sinSq), angle = Math.atan2(sin,cos);
    const u = linear ? 1-t : Math.sin((1-t)*angle)/sin;
    const v = (dot<0 ? -1 : 1)*(linear ? t : Math.sin(t*angle)/sin);
    this.set(u*a.x+v*b.x,u*a.y+v*b.y,u*a.z+v*b.z,u*a.w+v*b.w,!linear);
    return linear ? this.normalize() : this;
  }
  setFromRotationMatrix(m) {
    const e = m.elements, t = e[0]+e[5]+e[10];
    if (t>0) {
      const s = 2*Math.sqrt(t+1);
      return this.set((e[6]-e[9])/s,(e[8]-e[2])/s,(e[1]-e[4])/s,s/4);
    }
    const i = e[0]>e[5] && e[0]>e[10] ? 0 : e[5]>e[10] ? 1 : 2;
    const j = (i+1)%3, k = (i+2)%3, s = 2*Math.sqrt(1+e[5*i]-e[5*j]-e[5*k]);
    const q = [];
    q[i] = s/4; q[j] = (e[4*i+j]+e[4*j+i])/s; q[k] = (e[4*i+k]+e[4*k+i])/s;
    return this.set(...q,(e[4*j+k]-e[4*k+j])/s);
  }
}
const rotation = new Quaternion();

export class Matrix3 {
  isMatrix3 = true;
  elements = new Float32Array(9);
  constructor(...args) { if (args.length) this.set(...args); else this.identity(); }
  set(a,b,c,d,e,f,g,h,i) { this.elements.set([a,d,g,b,e,h,c,f,i]); return this; }
  copy(m) { this.elements.set(m.elements); return this; }
  determinant() {
    const [a,b,c,d,e,f,g,h,i] = this.elements;
    return a*(e*i-f*h)-d*(b*i-c*h)+g*(b*f-c*e);
  }
  multiplyScalar(s) { for (let i=0;i<9;i++) this.elements[i]*=s; return this; }
  fromArray(a,i = 0) { for (let k=0;k<9;k++) this.elements[k] = a[i+k]; return this; }
  toArray(a = [],i = 0) { for (let k=0;k<9;k++) a[i+k] = this.elements[k]; return a; }
  setUvTransform(tx,ty,sx,sy,angle,cx,cy) {
    const c = Math.cos(angle), s = Math.sin(angle);
    return this.set(sx*c,sx*s,tx+cx-sx*(c*cx+s*cy), -sy*s,sy*c,ty+cy-sy*(c*cy-s*cx), 0,0,1);
  }
  multiply(m) { return this.multiplyMatrices(this,m); }
  premultiply(m) { return this.multiplyMatrices(m,this); }
  multiplyMatrices(a,b) {
    const x = a===this ? a.elements.slice() : a.elements, y = b.elements;
    for (let j=0;j<9;j+=3) {
      const u = y[j], v = y[j+1], w = y[j+2];
      for (let i=0;i<3;i++) this.elements[j+i] = u*x[i]+v*x[i+3]+w*x[i+6];
    }
    return this;
  }
  identity() { this.elements.set([1,0,0, 0,1,0, 0,0,1]); return this; }
  setFromMatrix4(m) {
    const e = m.elements;
    this.elements.set([e[0],e[1],e[2], e[4],e[5],e[6], e[8],e[9],e[10]]); return this;
  }
  getNormalMatrix(m) { return this.setFromMatrix4(m).invert().transpose(); }
  invert() {
    const [a,b,c,d,e,f,g,h,i] = this.elements;
    const A = e*i-f*h, B = c*h-b*i, C = b*f-c*e, det = a*A+d*B+g*C;
    if (!det) this.elements.fill(0);
    else this.elements.set([A/det,B/det,C/det, (g*f-d*i)/det,(a*i-g*c)/det,(d*c-a*f)/det,
      (d*h-g*e)/det,(g*b-a*h)/det,(a*e-d*b)/det]);
    return this;
  }
  transpose() {
    const e = this.elements;
    [e[1],e[3],e[2],e[6],e[5],e[7]] = [e[3],e[1],e[6],e[2],e[7],e[5]]; return this;
  }
  clone() { const m = new Matrix3(); m.elements.set(this.elements); return m; }
}

export class Layers {
  mask = 1;
  set(ch) { this.mask = (1 << ch) >>> 0; return this; }
  enable(ch) { this.mask |= 1 << ch; return this; }
  disable(ch) { this.mask &= ~(1 << ch); return this; }
  toggle(ch) { this.mask ^= 1 << ch; return this; }
  enableAll() { this.mask = -1; return this; }
  disableAll() { this.mask = 0; return this; }
  test(other) { return !!(this.mask & other.mask); }
}

const axes = ['x','y','z'];
function eachWorldMatrix(object, visit) {
  if (!object.isInstancedMesh) return visit(object.matrixWorld);
  const matrix = object.matrixWorld.clone(), bytes = object.indirect?.instances;
  const packed = bytes && new Float32Array(bytes.buffer,bytes.byteOffset,bytes.byteLength/4);
  for (let i = 0; i < object.count; i++) {
    if (packed) matrix.fromArray(packed,24*i);
    else object.getMatrixAt(i,matrix);
    visit(matrix.premultiply(object.matrixWorld),i);
  }
}
function vertex(position,i,out) {
  if (position.getX) return out.set(position.getX(i),position.getY(i),position.itemSize>2 ? position.getZ(i) : 0);
  const k = position.itemSize*i, a = position.array;
  return out.set(a[k],a[k+1],position.itemSize > 2 ? a[k+2] : 0);
}
export class Box3 {
  isBox3 = true;
  set(min,max) { this.min.copy(min); this.max.copy(max); return this; }
  copy(b) { return this.set(b.min,b.max); }
  setFromBufferAttribute(a) {
    this.makeEmpty(); const v = new Vector3();
    for (let i=0;i<a.count;i++) this.expandByPoint(v.fromBufferAttribute(a,i));
    return this;
  }
  expandByScalar(s) { for (const k of axes) { this.min[k]-=s; this.max[k]+=s; } return this; }
  containsBox(b) { return axes.every(k => this.min[k]<=b.min[k] && this.max[k]>=b.max[k]); }
  clampPoint(p,out = new Vector3()) { return out.copy(p).max(this.min).min(this.max); }
  distanceToPoint(p) { return this.clampPoint(p).distanceTo(p); }
  getBoundingSphere(out = new Sphere()) {
    if (this.isEmpty()) return out.makeEmpty();
    this.getCenter(out.center); out.radius = this.getSize().length()/2; return out;
  }
  equals(b) { return this.min.equals(b.min) && this.max.equals(b.max); }
  constructor(min = new Vector3().setScalar(Infinity), max = new Vector3().setScalar(-Infinity)) {
    this.min = min; this.max = max;
  }
  makeEmpty() { this.min.setScalar(Infinity); this.max.setScalar(-Infinity); return this; }
  isEmpty() { return axes.some(k => this.min[k] > this.max[k]); }
  setFromPoints(points) { this.makeEmpty(); for (const p of points) this.expandByPoint(p); return this; }
  setFromCenterAndSize(center,size) {
    const half = size.clone().multiplyScalar(.5);
    this.min.copy(center).sub(half); this.max.copy(center).add(half); return this;
  }
  setFromObject(obj) {
    this.makeEmpty(); obj.updateWorldMatrix(true,true);
    const p = new Vector3();
    obj.traverse(node => {
      const g = node.geometry, pos = g?.attributes.position;
      if (!pos && !g?.boundingBox) return;
      eachWorldMatrix(node, world => {
        if (g.boundingBox) this.union(g.boundingBox.clone().applyMatrix4(world));
        else for (let i = 0; i < pos.count; i++) this.expandByPoint(vertex(pos,i,p).applyMatrix4(world));
      });
    });
    return this;
  }
  expandByPoint(p) {
    for (const k of axes) { this.min[k] = Math.min(this.min[k],p[k]); this.max[k] = Math.max(this.max[k],p[k]); }
    return this;
  }
  expandByVector(v) { this.min.sub(v); this.max.add(v); return this; }
  union(b) { if (!b.isEmpty()) this.expandByPoint(b.min).expandByPoint(b.max); return this; }
  intersectsBox(b) { return !this.isEmpty() && !b.isEmpty() && axes.every(k => this.min[k] <= b.max[k] && this.max[k] >= b.min[k]); }
  containsPoint(p) { return axes.every(k => p[k] >= this.min[k] && p[k] <= this.max[k]); }
  getCenter(out = new Vector3()) { return this.isEmpty() ? out.setScalar(0) : out.copy(this.min).add(this.max).multiplyScalar(.5); }
  getSize(out = new Vector3()) { return this.isEmpty() ? out.setScalar(0) : out.subVectors(this.max,this.min); }
  applyMatrix4(m) {
    if (this.isEmpty()) return this;
    const a = this.min.clone(), b = this.max.clone(), p = new Vector3();
    this.makeEmpty();
    for (let i = 0; i < 8; i++) this.expandByPoint(p.set(i&1 ? b.x : a.x,i&2 ? b.y : a.y,i&4 ? b.z : a.z).applyMatrix4(m));
    return this;
  }
  clone() { return new Box3(this.min.clone(),this.max.clone()); }
}
function axisScale(m,i) { const e = m.elements; return Math.hypot(e[i],e[i+1],e[i+2]); }
export class Sphere {
  isSphere = true;
  makeEmpty() { this.center.setScalar(0); this.radius = -1; return this; }
  isEmpty() { return this.radius<0; }
  union(s) {
    if (s.isEmpty()) return this;
    if (this.isEmpty()) return this.copy(s);
    const d = this.center.distanceTo(s.center);
    if (d+s.radius<=this.radius) return this;
    if (d+this.radius<=s.radius) return this.copy(s);
    const r = (d+this.radius+s.radius)/2;
    this.center.lerp(s.center,(r-this.radius)/d); this.radius = r; return this;
  }
  constructor(center = new Vector3(), radius = -1) { this.center = center; this.radius = radius; }
  set(center,radius) { this.center.copy(center); this.radius = radius; return this; }
  copy(s) { return this.set(s.center,s.radius); }
  clone() { return new Sphere().copy(this); }
  applyMatrix4(m) {
    this.center.applyMatrix4(m); this.radius *= Math.max(axisScale(m,0),axisScale(m,4),axisScale(m,8)); return this;
  }
  intersectsSphere(s) { return this.radius >= 0 && s.radius >= 0 && this.center.distanceTo(s.center) <= this.radius+s.radius; }
  containsPoint(p) { return this.center.distanceTo(p) <= this.radius; }
}
export class Plane {
  isPlane = true;
  setFromNormalAndCoplanarPoint(n,p) { this.normal.copy(n); this.constant = -p.dot(n); return this; }
  applyMatrix4(m,normalMatrix = new Matrix3().getNormalMatrix(m)) {
    const p = this.coplanarPoint().applyMatrix4(m);
    return this.setFromNormalAndCoplanarPoint(this.normal.applyNormalMatrix(normalMatrix),p);
  }
  equals(p) { return this.normal.equals(p.normal) && this.constant===p.constant; }
  negate() { this.normal.negate(); this.constant *= -1; return this; }
  translate(offset) { this.constant -= this.normal.dot(offset); return this; }
  coplanarPoint(out = new Vector3()) { return out.copy(this.normal).multiplyScalar(-this.constant); }
  projectPoint(p,out = new Vector3()) { return out.copy(p).addScaledVector(this.normal,-this.distanceToPoint(p)); }
  intersectLine({start,end},out = new Vector3()) {
    const a = this.distanceToPoint(start), b = this.distanceToPoint(end);
    if (a===b) return a===0 ? out.copy(start) : null;
    const t = a/(a-b);
    return t>=0 && t<=1 ? out.lerpVectors(start,end,t) : null;
  }
  intersectsBox(b) {
    const half = b.getSize().multiplyScalar(.5), n = this.normal;
    return !b.isEmpty() && Math.abs(this.distanceToPoint(b.getCenter())) <= Math.abs(n.x)*half.x+Math.abs(n.y)*half.y+Math.abs(n.z)*half.z;
  }
  intersectsSphere(s) { return Math.abs(this.distanceToPoint(s.center))<=s.radius; }
  constructor(normal = new Vector3(1,0,0), constant = 0) { this.normal = normal; this.constant = constant; }
  setComponents(x,y,z,w) { this.normal.set(x,y,z); this.constant = w; return this; }
  normalize() { const s = 1/(this.normal.length() || 1); this.normal.multiplyScalar(s); this.constant *= s; return this; }
  distanceToPoint(p) { return this.normal.dot(p)+this.constant; }
  clone() { return new Plane(this.normal.clone(),this.constant); }
}
export class Frustum {
  planes = Array.from({length:6},() => new Plane());
  setFromProjectionMatrix(m,depthClip = 'negative-one-to-one') {
    const e = m.elements;
    // The near half-space is z >= 0 on WebGPU and w + z >= 0 on GL.
    const plane = (i,row,sign,w = 1) => this.planes[i].setComponents(w*e[3]+sign*e[row],w*e[7]+sign*e[4+row],
      w*e[11]+sign*e[8+row],w*e[15]+sign*e[12+row]).normalize();
    plane(0,0,-1); plane(1,0,1); plane(2,1,1); plane(3,1,-1); plane(4,2,-1);
    if (![2000,2001,'zero-to-one','minus-one-to-one','negative-one-to-one'].includes(depthClip)) throw new RangeError('Invalid coordinate system');
    plane(5,2,1,depthClip===2001 || depthClip==='zero-to-one' ? 0 : 1); return this;
  }
  containsPoint(point) { return this.planes.every(p => p.distanceToPoint(point)>=0); }
  intersectsSprite(sprite) { return this.intersectsSphere(new Sphere(new Vector3(),Math.SQRT1_2).applyMatrix4(sprite.matrixWorld)); }
  intersectsSphere(s) { return s.radius >= 0 && this.planes.every(p => p.distanceToPoint(s.center) >= -s.radius); }
  intersectsBox(b) {
    if (b.isEmpty()) return false;
    const point = new Vector3();
    for (const p of this.planes) {
      for (const k of axes) point[k] = p.normal[k] >= 0 ? b.max[k] : b.min[k];
      if (p.distanceToPoint(point) < 0) return false;
    }
    return true;
  }
  intersectsObject(obj) {
    const owner = obj.boundingSphere === undefined ? obj.geometry : obj;
    if (owner?.boundingSphere === null) owner.computeBoundingSphere?.();
    if (owner?.boundingSphere) return this.intersectsSphere(owner.boundingSphere.clone().applyMatrix4(obj.matrixWorld));
    return this.intersectsBox(new Box3().setFromObject(obj));
  }
}

// Reuse temporaries in the triangle loop. Never return these to the caller.
const edge1 = new Vector3(), edge2 = new Vector3(), cross = new Vector3(), offset = new Vector3();
export class Ray {
  isRay = true;
  set(origin,direction) { this.origin.copy(origin); this.direction.copy(direction); return this; }
  copy(ray) { return this.set(ray.origin,ray.direction); }
  clone() { return new Ray().copy(this); }
  applyMatrix4(m) { this.origin.applyMatrix4(m); this.direction.transformDirection(m); return this; }
  intersectPlane(p,out = new Vector3()) {
    const d = p.distanceToPoint(this.origin), dot = p.normal.dot(this.direction);
    if (dot===0) return d===0 ? out.copy(this.origin) : null;
    const t = -d/dot; return t<0 ? null : this.at(t,out);
  }
  distanceToPoint(p) { return Math.sqrt(this.distanceSqToPoint(p)); }
  distanceSqToPoint(p) {
    const t = offset.subVectors(p,this.origin).dot(this.direction);
    return t<0 ? offset.lengthSq() : this.at(t,offset).distanceToSquared(p);
  }
  equals(r) { return this.origin.equals(r.origin) && this.direction.equals(r.direction); }
  lookAt(p) { this.direction.subVectors(p,this.origin).normalize(); return this; }
  recast(t) { this.at(t,this.origin); return this; }
  constructor(origin = new Vector3(), direction = new Vector3(0,0,-1)) { this.origin = origin; this.direction = direction; }
  at(t,target = new Vector3()) {
    const a = this.origin, d = this.direction;
    return target.set(a.x+t*d.x,a.y+t*d.y,a.z+t*d.z);
  }
  intersectBox(box,target = new Vector3()) {
    if (box.isEmpty()) return null;
    let near = -Infinity, far = Infinity;
    for (const k of axes) {
      const d = this.direction[k], o = this.origin[k];
      if (!d) { if (o < box.min[k] || o > box.max[k]) return null; continue; }
      const a = (box.min[k]-o)/d, b = (box.max[k]-o)/d;
      near = Math.max(near,Math.min(a,b)); far = Math.min(far,Math.max(a,b));
      if (near > far || far < 0) return null;
    }
    return Number.isFinite(far) ? this.at(near >= 0 ? near : far,target) : null;
  }
  intersectSphere(s,target = new Vector3()) {
    offset.subVectors(s.center,this.origin);
    const a = this.direction.dot(this.direction), b = offset.dot(this.direction);
    const det = b*b-a*(offset.dot(offset)-s.radius*s.radius);
    if (det < 0 || !a || s.radius < 0) return null;
    const root = Math.sqrt(det), t = b >= root ? b-root : b+root;
    return t < 0 ? null : this.at(t/a,target);
  }
  intersectTriangle(a,b,c,backfaceCulling = false,target = new Vector3()) {
    edge1.subVectors(b,a); edge2.subVectors(c,a); cross.crossVectors(this.direction,edge2);
    const det = edge1.dot(cross);
    if (det === 0 || (backfaceCulling && det < 0)) return null;
    offset.subVectors(this.origin,a);
    const u = offset.dot(cross)/det;
    if (u < 0 || u > 1) return null;
    cross.crossVectors(offset,edge1);
    const v = this.direction.dot(cross)/det;
    if (v < 0 || u+v > 1) return null;
    const t = edge2.dot(cross)/det;
    return t < 0 ? null : this.at(t,target);
  }
}

export const FrontSide = 0, BackSide = 1, DoubleSide = 2;
const byDistance = (a,b) => a.distance-b.distance;
export class Raycaster {
  layers = new Layers(); camera = null;
  params = { Mesh:{}, Line:{threshold:1}, Points:{threshold:1}, Sprite:{} };
  constructor(origin = new Vector3(),direction = new Vector3(0,0,-1),near = 0,far = Infinity) {
    this.ray = new Ray(); this.set(origin,direction); this.near = near; this.far = far;
  }
  set(origin,dir) { this.ray.origin.copy(origin); this.ray.direction.copy(dir).normalize(); return this; }
  setFromCamera({x,y},camera) {
    camera.updateWorldMatrix(true,false); this.camera = camera;
    const {origin,direction} = this.ray, world = camera.matrixWorld, inverse = camera.projectionMatrixInverse;
    if (camera.isOrthographicCamera) {
      // Pick from the camera plane, not the near plane, for correct near/far distances.
      origin.set(x,y,camera.projectionMatrix.elements[14]).applyMatrix4(inverse).applyMatrix4(world);
      direction.fromArray(world.elements,8).normalize().multiplyScalar(-1);
    } else {
      origin.setFromMatrixPosition(world);
      direction.set(x,y,.5).applyMatrix4(inverse).applyMatrix4(world).sub(origin).normalize();
    }
    return this;
  }
  intersectObject(obj,recursive = true,out = []) { return this.intersectObjects([obj],recursive,out); }
  intersectObjects(list,recursive = true,out = []) {
    const visit = obj => {
      if (!obj.visible) return;
      if (obj.layers.test(this.layers)) {
        if (typeof obj.raycast==='function') {
          if (obj.raycast(this,out)===false) return;
        } else if (obj.isSprite && obj.material?.visible !== false && !obj.material?.isDisposed) this._sprite(obj,out);
        else if (obj.geometry?.attributes.position && !obj.geometry.isDisposed) {
          if (obj.isMesh) eachWorldMatrix(obj,(world,id) => this._mesh(obj,world,id,out));
          else if (obj.isLine || obj.isPoints) this._primitives(obj,out);
        }
      }
      // A parent's layer mask does not mask its children.
      if (recursive) for (const child of obj.children) visit(child);
    };
    for (const obj of list) { obj.updateWorldMatrix(true,recursive); visit(obj); }
    return out.sort(byDistance);
  }
  _mesh(object,world,instanceId,out) {
    const g = object.geometry, pos = g.attributes.position, index = g.index?.array;
    const inverse = world.clone().invert();
    if (!inverse.elements[15]) return; // Singular affine transform.
    const ray = new Ray(); ray.origin.copy(this.ray.origin).applyMatrix4(inverse);
    this.ray.at(1,ray.direction).applyMatrix4(inverse).sub(ray.origin).normalize();
    const a = new Vector3(), b = new Vector3(), c = new Vector3(), hit = new Vector3();
    if (g.boundingBox && !ray.intersectBox(g.boundingBox,hit)) return;
    for (const {start,count,material,materialIndex} of g.drawGroups(object.material)) {
      const back = material.side === BackSide, cull = material.side !== DoubleSide;
      for (let i = start; i+2 < start+count; i += 3) {
        const ia = index?.[i] ?? i, ib = index?.[i+1] ?? i+1, ic = index?.[i+2] ?? i+2;
        vertex(pos,ia,a); vertex(pos,ib,b); vertex(pos,ic,c);
        if (!ray.intersectTriangle(back ? c : a,b,back ? a : c,cull,hit)) continue;
        const distance = hit.applyMatrix4(world).distanceTo(this.ray.origin);
        if (distance < this.near || distance > this.far) continue;
        const normal = b.sub(a).cross(c.sub(a)).normalize();
        const result = {distance,point:hit.clone(),object,faceIndex:Math.floor(i/3),face:{a:ia,b:ib,c:ic,normal:normal.clone(),materialIndex}};
        if (instanceId !== undefined) result.instanceId = instanceId;
        out.push(result);
      }
    }
  }
  _primitives(object,out) {
    const g = object.geometry, pos = g.attributes.position, indices = g.index?.array;
    const points = object.isPoints, step = object.isLineSegments ? 2 : 1;
    const {threshold} = points ? this.params.Points : this.params.Line;
    const {origin,direction} = this.ray, point = new Vector3(), segment = new Vector3(), nearest = new Vector3();
    for (const {start,count} of g.drawGroups(object.material)) {
      const end = start+count-(points ? 0 : 1);
      for (let i = start; i < end; i += step) {
        const index = indices?.[i] ?? i;
        vertex(pos,index,point).applyMatrix4(object.matrixWorld);
        if (!points) {
          vertex(pos,indices?.[i+1] ?? i+1,segment).applyMatrix4(object.matrixWorld).sub(point);
          // Minimize distance between the half-ray and a finite segment, including both endpoints.
          const rel = nearest.subVectors(origin,point), len2 = segment.dot(segment), d = segment.dot(direction);
          const denom = len2-d*d, along = rel.dot(direction);
          let u = denom > 0 ? (segment.dot(rel)-d*along)/denom : 0;
          u = Math.max(0,Math.min(1,u));
          if (u*d < along && len2) u = Math.max(0,Math.min(1,segment.dot(rel)/len2));
          point.add(segment.multiplyScalar(u));
        }
        const distance = Math.max(0,nearest.subVectors(point,origin).dot(direction));
        if (distance < this.near || distance > this.far) continue;
        const distanceToRay = this.ray.at(distance,nearest).distanceTo(point);
        if (distanceToRay <= threshold) out.push({object,distance,distanceToRay,index:points ? index : i,point:(points ? nearest : point).clone()});
      }
    }
  }
  _sprite(object,out) {
    const camera = this.camera, basis = camera?.matrixWorld.elements, m = object.matrixWorld;
    const axis = (k,fallback) => basis ? fallback.fromArray(basis,k).normalize() : fallback;
    const normal = axis(8,new Vector3(0,0,1)), origin = new Vector3().setFromMatrixPosition(m);
    const denom = this.ray.direction.dot(normal);
    if (!denom) return;
    const distance = origin.clone().sub(this.ray.origin).dot(normal)/denom;
    if (distance < 0 || distance < this.near || distance > this.far) return;
    const point = this.ray.at(distance), delta = point.clone().sub(origin);
    const x = delta.dot(axis(0,new Vector3(1,0,0))), y = delta.dot(axis(4,new Vector3(0,1,0)));
    const rotation = object.material.rotation ?? 0, c = Math.cos(rotation), s = Math.sin(rotation);
    const size = camera?.isPerspectiveCamera && object.material.sizeAttenuation === false ? -origin.applyMatrix4(camera.matrixWorldInverse).z : 1;
    const u = (x*c+y*s)/(axisScale(m,0)*size)+object.center.x, v = (y*c-x*s)/(axisScale(m,4)*size)+object.center.y;
    if (u >= 0 && u <= 1 && v >= 0 && v <= 1) out.push({object,distance,point,uv:new Vector2(u,v)});
  }
}
