import { engine, bloodEngine, scratch, bloodScratch } from './engine_abi.mjs';
import { Box3, Layers, Matrix3, Quaternion, Sphere, Vector2, Vector3 } from './math_ext.mjs';
import { Color, Material } from './shader_materials.mjs';
import { Disposable, RenderTarget, Texture } from './render_resources.mjs';
import { attachAnimationClipHelpers } from './three_animation.mjs';
export * from './math_ext.mjs';
export * from './render_resources.mjs';
export * from './shader_materials.mjs';
export * from './three_constants.mjs';

// Right-handed, column-major. Keep CPU transforms in double precision;
// renderers pack float32 at the upload boundary.
const orders = {XYZ:[0,1,2,1],YXZ:[1,0,2,-1],ZXY:[2,0,1,1],ZYX:[2,1,0,-1],YZX:[1,2,0,1],XZY:[0,2,1,-1]};
export class Euler {
  static DEFAULT_ORDER = 'XYZ';
  isEuler = true;
  constructor(x = 0,y = 0,z = 0,order = Euler.DEFAULT_ORDER) {
    this._x = x; this._y = y; this._z = z; this._order = order;
    this._dirty = false; this._source = null; this.changed = null;
  }
  _refresh() {
    this._dirty = false;
    if (this._source !== null) this.setFromQuaternion(this._source,this._order,false);
  }
  get x() { if (this._dirty) this._refresh(); return this._x; }
  set x(x) { if (this._dirty) this._refresh(); if (this._x === x && this.changed === null && this._source !== null) return; this._x = x; if (this.changed !== null) this.changed(); else if (this._source !== null) this._source.setFromEuler(this, false); }
  get y() { if (this._dirty) this._refresh(); return this._y; }
  set y(y) { if (this._dirty) this._refresh(); if (this._y === y && this.changed === null && this._source !== null) return; this._y = y; if (this.changed !== null) this.changed(); else if (this._source !== null) this._source.setFromEuler(this, false); }
  get z() { if (this._dirty) this._refresh(); return this._z; }
  set z(z) { if (this._dirty) this._refresh(); if (this._z === z && this.changed === null && this._source !== null) return; this._z = z; if (this.changed !== null) this.changed(); else if (this._source !== null) this._source.setFromEuler(this, false); }
  get order() { return this._order; }
  set order(value) { if (this._dirty) this._refresh(); if (this._order === value && this.changed === null && this._source !== null) return; this._order = value; if (this.changed !== null) this.changed(); else if (this._source !== null) this._source.setFromEuler(this, false); }
  _onChange(fn) { this.changed = fn; return this; }
  _setNoNotify(x,y,z,order) { this._dirty = false; this._x = x; this._y = y; this._z = z; this._order = order; return this; }
  set(x,y,z,order = this._order) { this._setNoNotify(x,y,z,order); if (this.changed !== null) this.changed(); else if (this._source !== null) this._source.setFromEuler(this, false); return this; }
  copy(v) { return this.set(v.x,v.y,v.z,v.order); }
  clone() { return new Euler().copy(this); }
  fromArray(a) { return this.set(a[0],a[1],a[2],a[3]); }
  toArray(a = [],i = 0) { if (this._dirty) this._refresh(); a[i] = this._x; a[i+1] = this._y; a[i+2] = this._z; a[i+3] = this._order; return a; }
  setFromRotationMatrix(m,order = this._order,update = true) {
    // Permute the XYZ extraction; odd permutations reverse the handedness.
    const [i,j,k,sign] = orders[order], e = m.elements;
    const sine = sign*e[4*k+i];
    const aj = Math.asin(Math.max(-1,Math.min(1,sine)));
    let ai, ak = 0;
    if (Math.abs(sine)<.9999999) {
      ai = Math.atan2(-sign*e[4*k+j],e[5*k]);
      ak = Math.atan2(-sign*e[4*j+i],e[5*i]);
    } else ai = Math.atan2(sign*e[4*j+k],e[5*j]);
    this._setNoNotify(
      i===0 ? ai : j===0 ? aj : ak,
      i===1 ? ai : j===1 ? aj : ak,
      i===2 ? ai : j===2 ? aj : ak,
      order
    );
    if (update) { if (this.changed !== null) this.changed(); else if (this._source !== null) this._source.setFromEuler(this, false); }
    return this;
  }
  setFromQuaternion(q,order = this._order,update = true) {
    return this.setFromRotationMatrix(rotationMatrix.makeRotationFromQuaternion(q),order,update);
  }
}
const origin = new Vector3(), one = new Vector3(1,1,1);
const xAxis = new Vector3(1,0,0), yAxis = new Vector3(0,1,0), zAxis = new Vector3(0,0,1);
function multiplyProjective(te, x, y) {
  const a11=x[0], a12=x[4], a13=x[8], a14=x[12], b11=y[0], b12=y[4], b13=y[8], b14=y[12];
  const a21=x[1], a22=x[5], a23=x[9], a24=x[13], b21=y[1], b22=y[5], b23=y[9], b24=y[13];
  const a31=x[2], a32=x[6], a33=x[10], a34=x[14], b31=y[2], b32=y[6], b33=y[10], b34=y[14];
  const a41=x[3], a42=x[7], a43=x[11], a44=x[15], b41=y[3], b42=y[7], b43=y[11], b44=y[15];
  te[0]=a11*b11+a12*b21+a13*b31+a14*b41; te[1]=a21*b11+a22*b21+a23*b31+a24*b41;
  te[2]=a31*b11+a32*b21+a33*b31+a34*b41; te[3]=a41*b11+a42*b21+a43*b31+a44*b41;
  te[4]=a11*b12+a12*b22+a13*b32+a14*b42; te[5]=a21*b12+a22*b22+a23*b32+a24*b42;
  te[6]=a31*b12+a32*b22+a33*b32+a34*b42; te[7]=a41*b12+a42*b22+a43*b32+a44*b42;
  te[8]=a11*b13+a12*b23+a13*b33+a14*b43; te[9]=a21*b13+a22*b23+a23*b33+a24*b43;
  te[10]=a31*b13+a32*b23+a33*b33+a34*b43; te[11]=a41*b13+a42*b23+a43*b33+a44*b43;
  te[12]=a11*b14+a12*b24+a13*b34+a14*b44; te[13]=a21*b14+a22*b24+a23*b34+a24*b44;
  te[14]=a31*b14+a32*b24+a33*b34+a34*b44; te[15]=a41*b14+a42*b24+a43*b34+a44*b44;
}
export class Matrix4 {
  isMatrix4 = true;
  constructor(a,b,c,d,e,f,g,h,i,j,k,l,m,n,o,p) {
    const t = this.elements = new Float64Array(16);
    if (arguments.length) this.set(a,b,c,d,e,f,g,h,i,j,k,l,m,n,o,p);
    else t[0] = t[5] = t[10] = t[15] = 1;
  }
  set(a,b,c,d,e,f,g,h,i,j,k,l,m,n,o,p) {
    const t = this.elements;
    t[0]=a; t[1]=e; t[2]=i; t[3]=m;
    t[4]=b; t[5]=f; t[6]=j; t[7]=n;
    t[8]=c; t[9]=g; t[10]=k; t[11]=o;
    t[12]=d; t[13]=h; t[14]=l; t[15]=p;
    return this;
  }
  copyPosition(m) {
    const t = this.elements, a = m.elements;
    t[12]=a[12]; t[13]=a[13]; t[14]=a[14]; return this;
  }
  equals(m) {
    const a = this.elements, b = m.elements;
    for (let i=0;i<16;i++) if (a[i]!==b[i]) return false;
    return true;
  }
  determinant() {
    const t = this.elements;
    const a=t[0], b=t[1], c=t[2], d=t[3], e=t[4], f=t[5], g=t[6], h=t[7];
    const i=t[8], j=t[9], k=t[10], l=t[11], m=t[12], n=t[13], o=t[14], p=t[15];
    return (a*f-b*e)*(k*p-l*o)-(a*g-c*e)*(j*p-l*n)+(a*h-d*e)*(j*o-k*n)
      +(b*g-c*f)*(i*p-l*m)-(b*h-d*f)*(i*o-k*m)+(c*h-d*g)*(i*n-j*m);
  }
  transpose() {
    const e = this.elements;
    let t = e[1]; e[1] = e[4]; e[4] = t;
    t = e[2]; e[2] = e[8]; e[8] = t;
    t = e[3]; e[3] = e[12]; e[12] = t;
    t = e[6]; e[6] = e[9]; e[9] = t;
    t = e[7]; e[7] = e[13]; e[13] = t;
    t = e[11]; e[11] = e[14]; e[14] = t;
    return this;
  }
  multiplyScalar(s) {
    const e = this.elements;
    e[0]*=s; e[1]*=s; e[2]*=s; e[3]*=s;
    e[4]*=s; e[5]*=s; e[6]*=s; e[7]*=s;
    e[8]*=s; e[9]*=s; e[10]*=s; e[11]*=s;
    e[12]*=s; e[13]*=s; e[14]*=s; e[15]*=s;
    return this;
  }
  scale({x,y,z}) {
    const e = this.elements;
    e[0]*=x; e[1]*=x; e[2]*=x; e[3]*=x;
    e[4]*=y; e[5]*=y; e[6]*=y; e[7]*=y;
    e[8]*=z; e[9]*=z; e[10]*=z; e[11]*=z;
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
  makeRotationFromEuler(e) {
    const {q} = transformScratch();
    try { return this.makeRotationFromQuaternion(q.setFromEuler(e)); }
    finally { transformDepth--; }
  }
  makeRotationFromQuaternion(q) { return this.compose(origin,q,one); }
  makeBasis(x,y,z) { return this.set(x.x,y.x,z.x,0,x.y,y.y,z.y,0,x.z,y.z,z.z,0,0,0,0,1); }
  extractBasis(x,y,z) { x.setFromMatrixColumn(this,0); y.setFromMatrixColumn(this,1); z.setFromMatrixColumn(this,2); return this; }
  extractRotation(m) {
    const {x,y,z} = transformScratch();
    try {
      m.extractBasis(x,y,z); return this.makeBasis(x.normalize(),y.normalize(),z.normalize());
    } finally { transformDepth--; }
  }
  getMaxScaleOnAxis() {
    const e = this.elements;
    const x = e[0]*e[0]+e[1]*e[1]+e[2]*e[2];
    const y = e[4]*e[4]+e[5]*e[5]+e[6]*e[6];
    const z = e[8]*e[8]+e[9]*e[9]+e[10]*e[10];
    const m = Math.max(x, y, z);
    return m >= Number.MIN_VALUE / Number.EPSILON && m < Infinity
      ? Math.sqrt(m)
      : Math.max(Math.hypot(e[0],e[1],e[2]),Math.hypot(e[4],e[5],e[6]),Math.hypot(e[8],e[9],e[10]));
  }
  decompose(position,quaternion,scale) {
    position.setFromMatrixPosition(this); scale.setFromMatrixScale(this);
    if (this.determinant()<0) scale.x *= -1;
    const {m,x} = transformScratch();
    try {
      m.copy(this).scale(x.set(1/scale.x,1/scale.y,1/scale.z));
      quaternion.setFromRotationMatrix(m); return this;
    } finally { transformDepth--; }
  }
  identity() { return this.set(1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1); }
  copy(m) {
    const t = this.elements, a = m.elements;
    t[0]=a[0]; t[1]=a[1]; t[2]=a[2]; t[3]=a[3];
    t[4]=a[4]; t[5]=a[5]; t[6]=a[6]; t[7]=a[7];
    t[8]=a[8]; t[9]=a[9]; t[10]=a[10]; t[11]=a[11];
    t[12]=a[12]; t[13]=a[13]; t[14]=a[14]; t[15]=a[15];
    return this;
  }
  clone() { return new Matrix4().copy(this); }
  fromArray(a, i = 0) {
    const e = this.elements;
    e[0]=a[i]; e[1]=a[i+1]; e[2]=a[i+2]; e[3]=a[i+3];
    e[4]=a[i+4]; e[5]=a[i+5]; e[6]=a[i+6]; e[7]=a[i+7];
    e[8]=a[i+8]; e[9]=a[i+9]; e[10]=a[i+10]; e[11]=a[i+11];
    e[12]=a[i+12]; e[13]=a[i+13]; e[14]=a[i+14]; e[15]=a[i+15];
    return this;
  }
  toArray(a = [], i = 0) {
    const e = this.elements;
    a[i]=e[0]; a[i+1]=e[1]; a[i+2]=e[2]; a[i+3]=e[3];
    a[i+4]=e[4]; a[i+5]=e[5]; a[i+6]=e[6]; a[i+7]=e[7];
    a[i+8]=e[8]; a[i+9]=e[9]; a[i+10]=e[10]; a[i+11]=e[11];
    a[i+12]=e[12]; a[i+13]=e[13]; a[i+14]=e[14]; a[i+15]=e[15];
    return a;
  }
  multiply(m) { return this.multiplyMatrices(this, m); }
  premultiply(m) { return this.multiplyMatrices(m, this); }
  multiplyMatrices(a, b) {
    // Read both operands before writing: either (or both) can be this matrix.
    const x = a.elements, y = b.elements, te = this.elements;
    if (x[15]!==1 || y[15]!==1 || x[3]!==0 || x[7]!==0 || x[11]!==0 || y[3]!==0 || y[7]!==0 || y[11]!==0) {
      multiplyProjective(te, x, y);
      return this;
    }
    const a11=x[0], a12=x[4], a13=x[8], a14=x[12], b11=y[0], b12=y[4], b13=y[8], b14=y[12];
    const a21=x[1], a22=x[5], a23=x[9], a24=x[13], b21=y[1], b22=y[5], b23=y[9], b24=y[13];
    const a31=x[2], a32=x[6], a33=x[10], a34=x[14], b31=y[2], b32=y[6], b33=y[10], b34=y[14];
    te[0]=a11*b11+a12*b21+a13*b31; te[1]=a21*b11+a22*b21+a23*b31; te[2]=a31*b11+a32*b21+a33*b31; te[3]=0;
    te[4]=a11*b12+a12*b22+a13*b32; te[5]=a21*b12+a22*b22+a23*b32; te[6]=a31*b12+a32*b22+a33*b32; te[7]=0;
    te[8]=a11*b13+a12*b23+a13*b33; te[9]=a21*b13+a22*b23+a23*b33; te[10]=a31*b13+a32*b23+a33*b33; te[11]=0;
    te[12]=a11*b14+a12*b24+a13*b34+a14; te[13]=a21*b14+a22*b24+a23*b34+a24; te[14]=a31*b14+a32*b24+a33*b34+a34; te[15]=1;
    return this;
  }
  makeTranslation(x, y, z) { return this.identity().setPosition(x, y, z); }
  setPosition(x, y, z) {
    if (x?.isVector3) x.toArray(this.elements,12);
    else if (typeof x === 'object') this.elements.set(x.toArray(),12);
    else { this.elements[12] = x; this.elements[13] = y; this.elements[14] = z; }
    return this;
  }
  compose(p, q, s) {
    let x, y, z, w;
    if (q.isQuaternion) { x = q._x; y = q._y; z = q._z; w = q._w; }
    else { x = q.x; y = q.y; z = q.z; w = q.w; }
    const e = this.elements, sx = s.x, sy = s.y, sz = s.z;
    const x2 = x+x, y2 = y+y, z2 = z+z;
    const xx = x*x2, xy = x*y2, xz = x*z2, yy = y*y2, yz = y*z2, zz = z*z2;
    const wx = w*x2, wy = w*y2, wz = w*z2;
    e[0] = (1-(yy+zz))*sx; e[1] = (xy+wz)*sx; e[2] = (xz-wy)*sx; e[3] = 0;
    e[4] = (xy-wz)*sy; e[5] = (1-(xx+zz))*sy; e[6] = (yz+wx)*sy; e[7] = 0;
    e[8] = (xz+wy)*sz; e[9] = (yz-wx)*sz; e[10] = (1-(xx+yy))*sz; e[11] = 0;
    e[12] = p.x; e[13] = p.y; e[14] = p.z; e[15] = 1; return this;
  }
  invert() {
    // Reuse the 2x2 minors of each column pair across the determinant and
    // adjugate. Read all columns first, including the projective bottom row.
    const t = this.elements;
    const a=t[0], b=t[1], c=t[2], d=t[3], e=t[4], f=t[5], g=t[6], h=t[7];
    const i=t[8], j=t[9], k=t[10], l=t[11], m=t[12], n=t[13], o=t[14], p=t[15];
    const A=a*f-b*e, B=a*g-c*e, C=a*h-d*e, D=b*g-c*f, E=b*h-d*f, F=c*h-d*g;
    const G=i*n-j*m, H=i*o-k*m, I=i*p-l*m, J=j*o-k*n, K=j*p-l*n, L=k*p-l*o;
    const det = A*L-B*K+C*J+D*I-E*H+F*G;
    if (!det) { t.fill(0); return this; }
    // For a subnormal determinant the reciprocal can overflow even when
    // each cofactor divided by the determinant is finite.
    const reciprocal = 1/det, inv = Number.isFinite(reciprocal) ? reciprocal : 1;
    t[0]=(f*L-g*K+h*J)*inv;   t[1]=(c*K-b*L-d*J)*inv;
    t[2]=(n*F-o*E+p*D)*inv;   t[3]=(k*E-j*F-l*D)*inv;
    t[4]=(g*I-e*L-h*H)*inv;   t[5]=(a*L-c*I+d*H)*inv;
    t[6]=(o*C-m*F-p*B)*inv;   t[7]=(i*F-k*C+l*B)*inv;
    t[8]=(e*K-f*I+h*G)*inv;   t[9]=(b*I-a*K-d*G)*inv;
    t[10]=(m*E-n*C+p*A)*inv;  t[11]=(j*C-i*E-l*A)*inv;
    t[12]=(f*H-e*J-g*G)*inv;  t[13]=(a*J-b*H+c*G)*inv;
    t[14]=(n*B-m*D-o*A)*inv;  t[15]=(i*D-j*B+k*A)*inv;
    if (!Number.isFinite(reciprocal)) for (let r=0;r<16;r++) t[r] /= det;
    return this;
  }
  lookAt(eye, target, up) {
    const {x,y,z} = transformScratch();
    try {
      z.subVectors(eye,target).normalize();
      if (!z.lengthSq()) z.z = 1;
      x.crossVectors(up,z);
      if (!x.lengthSq()) x.crossVectors(Math.abs(z.y) > .9 ? zAxis : yAxis,z);
      x.normalize().toArray(this.elements); y.crossVectors(z,x).toArray(this.elements,4);
      z.toArray(this.elements,8); return this;
    } finally { transformDepth--; }
  }
}
// Quaternion callbacks and overridden methods may start another transform
// before the outer call has consumed its temporaries. Reuse one set per depth.
const transforms = [];
let transformDepth = 0;
function transformScratch() {
  return transforms[transformDepth++] ??= {x:new Vector3(),y:new Vector3(),z:new Vector3(),
    q:new Quaternion(),m:new Matrix4(),inverse:new Matrix4()};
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
  return bloodEngine?.blood_eval_easing?.(kind,t) ?? engine?.rattle_eval_easing?.(kind,t) ?? (curves[kind] ?? curves[0])(t);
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
    if (bloodEngine?.blood_oklab_lerp_rgb) return bloodScratch(16,(p,w) => {
      w.blood_oklab_lerp_rgb(a.r,a.g,a.b,b.r,b.g,b.b,t,p,3);
      return out.setRGB(...new Float32Array(w.memory.buffer,p,3));
    });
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
    this.position = new Vector3();
    const rot = this.rotation = new Euler(), quat = this.quaternion = new Quaternion();
    rot._source = quat;
    quat._euler = rot;
    this.scale = new Vector3(1,1,1); this.up = new Vector3(0,1,0);
    this.matrix = new Matrix4(); this.matrixWorld = new Matrix4(); this.matrixAutoUpdate = Object3D.DEFAULT_MATRIX_AUTO_UPDATE;
    this.castShadow = false; this.receiveShadow = false; this.renderOrder = 0;
    this.layers = new Layers(); this.frustumCulled = true;
    this._mpx = NaN; this._mpy = 0; this._mpz = 0;
    this._mqx = 0; this._mqy = 0; this._mqz = 0; this._mqw = 1;
    this._msx = 1; this._msy = 1; this._msz = 1; this._mParent = null; this._mIdent = false; this._mwIdent = true;
    this._mwVer = 0; this._mParentVer = -1;
  }
  onBeforeRender() {}
  onAfterRender() {}
  applyMatrix4(m) {
    if (this.matrixAutoUpdate) this.updateMatrix();
    this.matrix.premultiply(m).decompose(this.position,this.quaternion,this.scale); this._mpx = NaN; return this;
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
  worldToLocal(v) {
    this.updateWorldMatrix(true,false);
    const {m} = transformScratch();
    try { return v.applyMatrix4(m.copy(this.matrixWorld).invert()); }
    finally { transformDepth--; }
  }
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
    this.updateWorldMatrix(true,false);
    const e = this.matrixWorld.elements;
    if (e[15]!==1 || e[3]!==0 || e[7]!==0 || e[11]!==0) {
      const {x,y} = transformScratch();
      try { this.matrixWorld.decompose(x,out,y); return out; }
      finally { transformDepth--; }
    }
    const e0=e[0], e1=e[1], e2=e[2], e4=e[4], e5=e[5], e6=e[6], e8=e[8], e9=e[9], e10=e[10];
    const sx2 = e0*e0+e1*e1+e2*e2, sy2 = e4*e4+e5*e5+e6*e6, sz2 = e8*e8+e9*e9+e10*e10;
    const lo = Number.MIN_VALUE/Number.EPSILON;
    let sx = sx2>=lo && sx2<Infinity ? Math.sqrt(sx2) : Math.hypot(e0,e1,e2);
    const sy = sy2>=lo && sy2<Infinity ? Math.sqrt(sy2) : Math.hypot(e4,e5,e6);
    const sz = sz2>=lo && sz2<Infinity ? Math.sqrt(sz2) : Math.hypot(e8,e9,e10);
    if (e0*(e5*e10-e6*e9)-e4*(e1*e10-e2*e9)+e8*(e1*e6-e2*e5) < 0) sx = -sx;
    const ix = 1/sx, iy = 1/sy, iz = 1/sz;
    const m11 = e0*ix, m21 = e1*ix, m31 = e2*ix;
    const m12 = e4*iy, m22 = e5*iy, m32 = e6*iy;
    const m13 = e8*iz, m23 = e9*iz, m33 = e10*iz;
    const t = m11+m22+m33;
    if (t>0) {
      const s = 0.5/Math.sqrt(t+1);
      return out.set((m32-m23)*s,(m13-m31)*s,(m21-m12)*s,0.25/s);
    }
    if (m11>m22 && m11>m33) {
      const s = 2*Math.sqrt(1+m11-m22-m33);
      return out.set(0.25*s,(m21+m12)/s,(m31+m13)/s,(m32-m23)/s);
    }
    if (m22>m33) {
      const s = 2*Math.sqrt(1+m22-m11-m33);
      return out.set((m12+m21)/s,0.25*s,(m32+m23)/s,(m13-m31)/s);
    }
    const s = 2*Math.sqrt(1+m33-m11-m22);
    return out.set((m13+m31)/s,(m23+m32)/s,0.25*s,(m21-m12)/s);
  }
  getWorldScale(out = new Vector3()) {
    this.updateWorldMatrix(true,false);
    const {x,q} = transformScratch();
    try { this.matrixWorld.decompose(x,q,out); return out; }
    finally { transformDepth--; }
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
    this._mpx = NaN; this._mwIdent = false;
    return this;
  }
  add(...nodes) {
    for (const node of nodes) {
      for (let p = this; p; p = p.parent) if (node === p) throw new Error('Cyclic scene graph');
      node.parent?.remove(node); node.parent = this; this.children.push(node);
      node._mpx = NaN; node._mwIdent = false;
      node.dispatchEvent?.({type:'added'}); this.dispatchEvent({type:'childadded',child:node});
    }
    return this;
  }
  remove(...nodes) {
    for (const node of nodes) if (node.parent === this) {
      this.children.splice(this.children.indexOf(node),1); node.parent = null;
      node._mpx = NaN; node._mwIdent = false;
      node.dispatchEvent?.({type:'removed'}); this.dispatchEvent({type:'childremoved',child:node});
    }
    return this;
  }
  traverse(fn) {
    fn(this);
    const children = this.children;
    for (let i=0;i<children.length;i++) children[i].traverse(fn);
  }
  traverseVisible(fn) {
    if (!this.visible) return;
    fn(this);
    const children = this.children;
    for (let i=0;i<children.length;i++) {
      const child = children[i];
      if (child.visible) child.traverseVisible(fn);
    }
  }
  updateMatrix() {
    const p = this.position, q = this.quaternion, s = this.scale;
    this.matrix.compose(p,q,s);
    this._mpx = p.x; this._mpy = p.y; this._mpz = p.z;
    this._mqx = q._x; this._mqy = q._y; this._mqz = q._z; this._mqw = q._w;
    this._msx = s.x; this._msy = s.y; this._msz = s.z;
    this._mIdent = p.x===0 && p.y===0 && p.z===0 && q._x===0 && q._y===0 && q._z===0 && q._w===1 && s.x===1 && s.y===1 && s.z===1;
    this.matrixWorldNeedsUpdate = true;
  }
  updateWorldMatrix(updateParents,updateChildren) {
    if (updateParents) {
      const parent = this.parent;
      if (parent && !(parent.updateWorldMatrix===baseUpdateWorld && parent.isScene && !parent.parent &&
          parent.matrixAutoUpdate && parent._mwIdent && !parent.matrixWorldNeedsUpdate &&
          parent.position.x===0 && parent.position.y===0 && parent.position.z===0 &&
          parent.quaternion._x===0 && parent.quaternion._y===0 && parent.quaternion._z===0 && parent.quaternion._w===1 &&
          parent.scale.x===1 && parent.scale.y===1 && parent.scale.z===1)) {
        parent.updateWorldMatrix(true,false);
      }
    }
    updateTransform(this,false);
    if (updateChildren) {
      const children = this.children;
      for (let i=0;i<children.length;i++) children[i].updateWorldMatrix(false,true);
    }
  }
  updateMatrixWorld(force = false) {
    if (force) {
      if (this.updateMatrixWorld===baseUpdateMatrixWorld && this.updateWorldMatrix===baseUpdateWorld &&
          this.updateMatrix===baseUpdateMatrix && this.matrixAutoUpdate && this.matrixWorldAutoUpdate) {
        forceUpdateSubtree(this);
        return;
      }
      if (this.updateWorldMatrix===baseUpdateWorld) updateTransform(this,true);
      else this.updateWorldMatrix(false,false);
      this.matrixWorldNeedsUpdate = false;
      const children = this.children;
      for (let i=0;i<children.length;i++) {
        const child = children[i];
        if (child.updateMatrixWorld===baseUpdateMatrixWorld && child.updateWorldMatrix===baseUpdateWorld &&
            child.updateMatrix===baseUpdateMatrix && child.matrixAutoUpdate && child.matrixWorldAutoUpdate) {
          forceUpdateSubtree(child);
        } else {
          child.updateMatrixWorld(true);
        }
      }
      return;
    }
    let need = this.matrixWorldNeedsUpdate;
    if (!need && this.matrixAutoUpdate) {
      if ((this.updateWorldMatrix===baseUpdateWorld || this.updateWorldMatrix===baseCameraUpdateWorld) && this.updateMatrix===baseUpdateMatrix && this.matrixWorldAutoUpdate) {
        const p = this.position, q = this.quaternion, s = this.scale;
        const parent = this.parent;
        if (p.x!==this._mpx || p.y!==this._mpy || p.z!==this._mpz ||
            q._x!==this._mqx || q._y!==this._mqy || q._z!==this._mqz || q._w!==this._mqw ||
            s.x!==this._msx || s.y!==this._msy || s.z!==this._msz || this._mParent!==parent ||
            (parent && this._mParentVer!==parent._mwVer)) {
          need = true;
        }
      } else {
        need = true;
      }
    }
    if (need) {
      // An unmoved identity root Scene must not force=true every static subtree beneath it.
      if (!this.parent && this.isScene && this.matrixAutoUpdate && !this.matrixWorldNeedsUpdate &&
          this.updateWorldMatrix===baseUpdateWorld && isIdentityScene(this)) {
        // Cache identity TRS so subsequent frames skip isIdentityScene's 32-float scan.
        this._mpx = 0; this._mpy = 0; this._mpz = 0;
        this._mqx = 0; this._mqy = 0; this._mqz = 0; this._mqw = 1;
        this._msx = 1; this._msy = 1; this._msz = 1;
        this._mParent = null; this._mParentVer = 0; this._mIdent = true; this._mwIdent = true;
      } else {
        // Cameras, skinned meshes and user overrides also update derived state.
        if (this.updateWorldMatrix===baseUpdateWorld) updateTransform(this,false);
        else this.updateWorldMatrix(false,false);
        this.matrixWorldNeedsUpdate = false; force = true;
      }
    }
    const children = this.children;
    const n = children.length;
    if (n===0) return;
    if (force) {
      for (let i=0;i<n;i++) {
        const child = children[i];
        if (child.updateMatrixWorld===baseUpdateMatrixWorld && child.updateWorldMatrix===baseUpdateWorld &&
            child.updateMatrix===baseUpdateMatrix && child.matrixAutoUpdate && child.matrixWorldAutoUpdate) {
          forceUpdateSubtree(child);
        } else {
          child.updateMatrixWorld(true);
        }
      }
    } else {
      for (let i=0;i<n;i++) {
        const child = children[i];
        if (child.matrixWorldAutoUpdate===true) child.updateMatrixWorld(false);
      }
    }
  }
  lookAt(x, y, z) {
    this.updateWorldMatrix(true,false);
    const {x:eye,y:point,m,inverse} = transformScratch();
    try {
      const target = typeof x === 'object' ? x : point.set(x ?? 0,y ?? 0,z ?? 0);
      eye.setFromMatrixPosition(this.matrixWorld); m.identity();
      if (this.isCamera || this.isLight) m.lookAt(eye,target,this.up);
      else m.lookAt(target,eye,this.up);
      if (this.parent) {
        m.premultiply(inverse.copy(this.parent.matrixWorld).invert());
        for (let i=0;i<12;i+=4) eye.fromArray(m.elements,i).normalize().toArray(m.elements,i);
      }
      this.quaternion.setFromRotationMatrix(m); return this;
    } finally { transformDepth--; }
  }
}
const baseUpdateWorld = Object3D.prototype.updateWorldMatrix;
const baseUpdateMatrix = Object3D.prototype.updateMatrix;
const baseUpdateMatrixWorld = Object3D.prototype.updateMatrixWorld;
function isIdentityMatrix(e) {
  return e[0]===1 && e[5]===1 && e[10]===1 && e[15]===1 &&
    e[1]===0 && e[2]===0 && e[3]===0 && e[4]===0 && e[6]===0 && e[7]===0 &&
    e[8]===0 && e[9]===0 && e[11]===0 && e[12]===0 && e[13]===0 && e[14]===0;
}
function isIdentityScene(node) {
  const p = node.position, q = node.quaternion, s = node.scale;
  return p.x===0 && p.y===0 && p.z===0 &&
    q._x===0 && q._y===0 && q._z===0 && q._w===1 &&
    s.x===1 && s.y===1 && s.z===1 &&
    isIdentityMatrix(node.matrix.elements) && isIdentityMatrix(node.matrixWorld.elements);
}
let mwSeq = 0;
function copyMat4Elements(t, a) {
  t[0]=a[0]; t[1]=a[1]; t[2]=a[2]; t[3]=a[3];
  t[4]=a[4]; t[5]=a[5]; t[6]=a[6]; t[7]=a[7];
  t[8]=a[8]; t[9]=a[9]; t[10]=a[10]; t[11]=a[11];
  t[12]=a[12]; t[13]=a[13]; t[14]=a[14]; t[15]=a[15];
}
function mulMat4Elements(te, x, y) {
  if (x[15]!==1 || y[15]!==1 || x[3]!==0 || x[7]!==0 || x[11]!==0 || y[3]!==0 || y[7]!==0 || y[11]!==0) {
    multiplyProjective(te, x, y);
    return;
  }
  const a11=x[0], a12=x[4], a13=x[8], a14=x[12], b11=y[0], b12=y[4], b13=y[8], b14=y[12];
  const a21=x[1], a22=x[5], a23=x[9], a24=x[13], b21=y[1], b22=y[5], b23=y[9], b24=y[13];
  const a31=x[2], a32=x[6], a33=x[10], a34=x[14], b31=y[2], b32=y[6], b33=y[10], b34=y[14];
  te[0]=a11*b11+a12*b21+a13*b31; te[1]=a21*b11+a22*b21+a23*b31; te[2]=a31*b11+a32*b21+a33*b31; te[3]=0;
  te[4]=a11*b12+a12*b22+a13*b32; te[5]=a21*b12+a22*b22+a23*b32; te[6]=a31*b12+a32*b22+a33*b32; te[7]=0;
  te[8]=a11*b13+a12*b23+a13*b33; te[9]=a21*b13+a22*b23+a23*b33; te[10]=a31*b13+a32*b23+a33*b33; te[11]=0;
  te[12]=a11*b14+a12*b24+a13*b34+a14; te[13]=a21*b14+a22*b24+a23*b34+a24; te[14]=a31*b14+a32*b24+a33*b34+a34; te[15]=1;
}
function forceUpdateSubtree(node) {
  const p = node.position, q = node.quaternion, s = node.scale;
  let isIdent = false;
  if (p.x===node._mpx && p.y===node._mpy && p.z===node._mpz &&
      q._x===node._mqx && q._y===node._mqy && q._z===node._mqz && q._w===node._mqw &&
      s.x===node._msx && s.y===node._msy && s.z===node._msz) {
    isIdent = node._mIdent;
  } else {
    if (p.x===0 && p.y===0 && p.z===0 && q._x===0 && q._y===0 && q._z===0 && q._w===1 && s.x===1 && s.y===1 && s.z===1) {
      isIdent = true;
      if (!isIdentityMatrix(node.matrix.elements)) node.matrix.identity();
    } else {
      node.matrix.compose(p,q,s);
    }
    node._mpx = p.x; node._mpy = p.y; node._mpz = p.z;
    node._mqx = q._x; node._mqy = q._y; node._mqz = q._z; node._mqw = q._w;
    node._msx = s.x; node._msy = s.y; node._msz = s.z;
    node._mIdent = isIdent;
  }
  const parent = node.parent;
  const parentVer = parent ? parent._mwVer : 0;
  const skipParent = !parent || (parent.isScene && !parent.parent &&
    (parent._mwIdent && parent.matrixAutoUpdate ? true : isIdentityMatrix(parent.matrixWorld.elements)));
  if (!skipParent) {
    if (isIdent) {
      copyMat4Elements(node.matrixWorld.elements, parent.matrixWorld.elements);
      node._mwIdent = !!parent._mwIdent;
    } else {
      mulMat4Elements(node.matrixWorld.elements, parent.matrixWorld.elements, node.matrix.elements);
      node._mwIdent = false;
    }
  } else {
    copyMat4Elements(node.matrixWorld.elements, node.matrix.elements);
    node._mwIdent = isIdent;
  }
  node.matrixWorldNeedsUpdate = false;
  node._mParent = parent;
  node._mParentVer = parentVer;
  node._mwVer = ++mwSeq;
  const children = node.children;
  for (let i=0,n=children.length;i<n;i++) {
    const child = children[i];
    if (child.updateMatrixWorld===baseUpdateMatrixWorld && child.updateWorldMatrix===baseUpdateWorld &&
        child.updateMatrix===baseUpdateMatrix && child.matrixAutoUpdate && child.matrixWorldAutoUpdate) {
      forceUpdateSubtree(child);
    } else {
      child.updateMatrixWorld(true);
    }
  }
}
function updateTransform(node, force = false) {
  let isIdent = false;
  let localDirty = force;
  if (node.matrixAutoUpdate) {
    if (node.updateMatrix===baseUpdateMatrix) {
      const p = node.position, q = node.quaternion, s = node.scale;
      if (p.x===node._mpx && p.y===node._mpy && p.z===node._mpz &&
          q._x===node._mqx && q._y===node._mqy && q._z===node._mqz && q._w===node._mqw &&
          s.x===node._msx && s.y===node._msy && s.z===node._msz) {
        isIdent = node._mIdent;
      } else {
        if (p.x===0 && p.y===0 && p.z===0 && q._x===0 && q._y===0 && q._z===0 && q._w===1 && s.x===1 && s.y===1 && s.z===1) {
          isIdent = true;
          if (!isIdentityMatrix(node.matrix.elements)) node.matrix.identity();
        } else {
          node.matrix.compose(p,q,s);
        }
        node._mpx = p.x; node._mpy = p.y; node._mpz = p.z;
        node._mqx = q._x; node._mqy = q._y; node._mqz = q._z; node._mqw = q._w;
        node._msx = s.x; node._msy = s.y; node._msz = s.z;
        node._mIdent = isIdent;
        localDirty = true;
      }
    } else {
      node.updateMatrix();
      localDirty = true;
    }
  } else {
    localDirty = true;
  }
  if (node.matrixWorldAutoUpdate) {
    const parent = node.parent;
    const parentVer = parent ? parent._mwVer : 0;
    if (!localDirty && !node.matrixWorldNeedsUpdate && node._mParent===parent &&
        node._mParentVer===parentVer && (!parent || parent.matrixWorldAutoUpdate)) {
      return;
    }
    const skipParent = !parent || (parent.isScene && !parent.parent &&
      (parent._mwIdent && parent.matrixAutoUpdate ? true : isIdentityMatrix(parent.matrixWorld.elements)));
    if (!skipParent) {
      if (isIdent) {
        copyMat4Elements(node.matrixWorld.elements, parent.matrixWorld.elements);
        node._mwIdent = !!parent._mwIdent;
      } else {
        mulMat4Elements(node.matrixWorld.elements, parent.matrixWorld.elements, node.matrix.elements);
        node._mwIdent = false;
      }
    } else {
      copyMat4Elements(node.matrixWorld.elements, node.matrix.elements);
      node._mwIdent = isIdent;
    }
    node.matrixWorldNeedsUpdate = false;
    node._mParent = parent;
    node._mParentVer = parentVer;
    node._mwVer = ++mwSeq;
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
const baseCameraUpdateWorld = Camera.prototype.updateWorldMatrix;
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
  if (a instanceof Uint8Array || a instanceof Uint8ClampedArray) return 255;
  if (a instanceof Int8Array) return 127;
  if (a instanceof Uint16Array) return 65535;
  if (a instanceof Int16Array) return 32767;
  if (a instanceof Uint32Array) return 4294967295;
  if (a instanceof Int32Array) return 2147483647;
  return a instanceof Float32Array || a instanceof Float64Array ? 0 : 2**(8*a.BYTES_PER_ELEMENT)-1;
}
export class BufferAttribute {
  static _staticRev = 1;
  name = ''; isBufferAttribute = true; usage = 35044; gpuType = 5126; updateRanges = []; _isDynamic = false;
  constructor(array, itemSize, normalized = false) {
    if (array!==undefined && (!ArrayBuffer.isView(array) || !Number.isInteger(itemSize) || itemSize<1 || array.length%itemSize)) {
      throw new Error('Expected a typed array of whole items');
    }
    Object.assign(this,{array,itemSize,normalized,count:array===undefined ? 0 : array.length/itemSize,version:0});
  }
  set needsUpdate(value) {
    if (value) {
      this.version++;
      if (!this._isDynamic) {
        if (this.usage === 35048 || this.version >= 3) this._isDynamic = true;
        BufferAttribute._staticRev++;
      }
    }
  }
  getComponent(i,k) {
    const a = this.array, v = a[i*this.itemSize+k];
    if (!this.normalized) return v;
    const scale = componentScale(a);
    return scale ? Math.max(-1,v/scale) : v;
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
  setUsage(usage) {
    this.usage = usage;
    if (usage === 35048 && !this._isDynamic) { this._isDynamic = true; BufferAttribute._staticRev++; }
    return this;
  }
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
    const a = this.instanceMatrix.array;
    for (let i=0;i<a.length;i+=16) a[i] = a[i+5] = a[i+10] = a[i+15] = 1;
  }
  setMatrixAt(i, m) { m.toArray(this.instanceMatrix.array, 16*i); this.instanceMatrix.needsUpdate = true; }
  setColorAt(i, c) { c.toArray(this.instanceColor.array, 3*i); this.instanceColor.needsUpdate = true; }
  getMatrixAt(i,m) {
    const data = this.indirect?.instances;
    if (data) return m.fromArray(new Float32Array(data.buffer,data.byteOffset+this.indirect.stride*i,16));
    return m.fromArray(this.instanceMatrix.array,16*i);
  }
  getColorAt(i,c) {
    const data = this.indirect?.instances;
    if (data) return c.fromArray(new Float32Array(data.buffer,data.byteOffset+this.indirect.stride*i+64,3));
    return c.fromArray(this.instanceColor.array,3*i);
  }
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
  dispose() {
    this._packed = this._packedView = this._packedMat = this._packedCol = this.indirect = null;
    this.dispatchEvent({type:'dispose'});
  }
  // Zero-copy matrix + RGBA, optionally followed by 16 bytes of metadata.
  // The caller refreshes these views after any WASM memory growth.
  setIndirect(instances, commands, stride = 96) {
    if ((stride !== 80 && stride !== 96) || instances.byteLength % stride || commands.byteLength % 20) throw new Error('Invalid Rattle indirect packet');
    this.count = instances.byteLength / stride; this.indirect = { instances, commands, stride }; return this;
  }
}
// Only the newly created class is modified. Non-animation clients can drop the entire hierarchy.
export const AnimationClip = /* @__PURE__ */ attachAnimationClipHelpers(class AnimationClip {
  constructor(name = '',duration = -1,tracks = []) {
    this.name = name; this.tracks = tracks;
    this.duration = duration < 0 ? tracks.reduce((d,t) => Math.max(d,t.times.at(-1) ?? 0),0) : duration;
  }
  sample(time) { for (const track of this.tracks) track.sample(time); return this; }
});
export class Bone extends Object3D { isBone = true; }
const identityBind = new Matrix4();
export class Skeleton {
  constructor(bones = [], inverses) {
    this.bones = bones; this.boneInverses = inverses ?? bones.map(b => b.matrixWorld.clone().invert());
    this.boneMatrices = new Float32Array(16*bones.length);
  }
  update(bind = identityBind, inverse = identityBind) {
    const {m} = transformScratch(), bones = this.bones;
    try {
      for (let i=0,n=bones.length;i<n;i++) {
        if (!(i in bones)) continue;
        m.multiplyMatrices(inverse,bones[i].matrixWorld).multiply(this.boneInverses[i])
          .multiply(bind).toArray(this.boneMatrices,16*i);
      }
    } finally { transformDepth--; }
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

function withTargetRestored(r,fn) {
  const target = r.getRenderTarget(), face = r.getActiveCubeFace?.() ?? 0, level = r.getActiveMipmapLevel?.() ?? 0;
  try { fn(); } finally { r.setRenderTarget(target,face,level); }
}
export class WebGLCubeRenderTarget extends RenderTarget {
  isWebGLCubeRenderTarget = true;
  constructor(size = 1,options = {}) { super(size,size,{...options,kind:'cube',count:1}); }
  setSize(size) { return super.setSize(size,size); }
  clear(renderer,color = true,depth = true,stencil = true) {
    withTargetRestored(renderer,() => {
      for (let i=0;i<6;i++) { renderer.setRenderTarget(this,i); renderer.clear(color,depth,stencil); }
    });
    return this;
  }
  fromEquirectangularTexture(renderer,texture) {
    const scene = new Scene(), mapping = texture.mapping;
    scene.background = texture;
    try {
      texture.mapping = 303;
      new CubeCamera(.1,10,this).update(renderer,scene);
    } finally { texture.mapping = mapping; scene.background = null; }
    return this;
  }
}

const directions = [[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]];
export class CubeCamera extends Object3D {
  constructor(near,far,renderTarget) {
    super();
    Object.assign(this,{isCubeCamera:true,near,far,renderTarget,coordinateSystem:null,activeMipmapLevel:0});
    for (let i=0;i<6;i++) {
      const camera = new PerspectiveCamera(-90,1,near,far);
      camera.layers = this.layers; this.add(camera);
    }
    this.updateCoordinateSystem();
  }
  updateCoordinateSystem() {
    // Native cube layers always use +X,-X,+Y,-Y,+Z,-Z. WebGPU starts at
    // the top row, so invert the up axes and compensate horizontal winding.
    const gpu = this.coordinateSystem===2001, sign = gpu ? -1 : 1;
    for (const [i,dir] of directions.entries()) {
      const c = this.children[i];
      c.up.set(0,dir[1] ? 0 : sign,-dir[1]*sign);
      c.aspect = sign; c.updateProjectionMatrix(); c.flipWinding = gpu;
      // Orient in the rig's local frame, even when its parent is transformed.
      const axis = c.position.clone().set(...dir);
      c.quaternion.setFromRotationMatrix(c.matrix.clone().lookAt(c.position,axis,c.up));
    }
  }
  update(renderer,scene) {
    const system = renderer.coordinateSystem ?? (renderer.backend==='webgpu' ? 2001 : 2000);
    if (system!==this.coordinateSystem) { this.coordinateSystem = system; this.updateCoordinateSystem(); }
    this.updateWorldMatrix(true,true);
    withTargetRestored(renderer,() => {
      for (let i=0;i<6;i++) {
        renderer.setRenderTarget(this.renderTarget,i,this.activeMipmapLevel);
        renderer.render(scene,this.children[i]);
      }
    });
    this.renderTarget.texture.needsPMREMUpdate = true;
  }
}
