import { BufferAttribute, BufferGeometry, FloatType, Vector2, Vector3 } from './scene.impl.mjs';
import { StaticDrawUsage } from './three_constants.mjs';
import { MathUtils, DataUtils } from './three_core_utils.mjs';
import { Shape, ShapeUtils } from './three_curves.mjs';

// Both packed and strided views expose components in shader units, not integer storage units.
const components = Base => class extends Base {
  getComponent(i,k) {
    const v = this.array[this._index(i,k)];
    if (this.isFloat16BufferAttribute) return DataUtils.fromHalfFloat(v);
    return this.normalized ? MathUtils.denormalize(v,this.array) : v;
  }
  setComponent(i,k,v) {
    this.array[this._index(i,k)] = this.isFloat16BufferAttribute ? DataUtils.toHalfFloat(v) :
      this.normalized ? MathUtils.normalize(v,this.array) : v;
    return this;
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
  _transform(fn) {
    const v = new Vector3();
    for (let i=0;i<this.count;i++) {
      fn(v.set(this.getX(i),this.getY(i),this.getZ(i)));
      this.setXYZ(i,v.x,v.y,v.z);
    }
    return this;
  }
  applyMatrix4(m) { return this._transform(v => v.applyMatrix4(m)); }
  applyNormalMatrix(m) { return this._direction(m.elements,3); }
  transformDirection(m) { return this._direction(m.elements,4); }
  _direction(e,stride) {
    return this._transform(v => {
      const {x,y,z} = v;
      const row = j => x*e[j]+y*e[j+stride]+z*e[j+2*stride];
      v.set(row(0),row(1),row(2)).normalize();
    });
  }
  copyAt(i,src,j) {
    for (let k=0;k<this.itemSize;k++) this.setComponent(i,k,src.getComponent ? src.getComponent(j,k) : src.array[j*src.itemSize+k]);
    return this;
  }
};
class TypedAttribute extends components(BufferAttribute) {
  name = ''; isBufferAttribute = true; usage = StaticDrawUsage; gpuType = FloatType; updateRanges = [];
  constructor(array,itemSize,normalized = false) { super(new (new.target.ArrayType)(array),itemSize,normalized); }
  _index(i,k) { return i*this.itemSize+k; }
  set(array,offset = 0) { this.array.set(array,offset); return this; }
  copyArray(array) { return this.set(array); }
  addUpdateRange(start,count) { this.updateRanges.push({start,count}); }
  clearUpdateRanges() { this.updateRanges.length = 0; }
  onUpload(callback) { this.onUploadCallback = callback; return this; }
  copy(src) {
    this.array = new this.constructor.ArrayType(src.array);
    for (const key of ['name','itemSize','count','normalized','usage','gpuType']) this[key] = src[key];
    return this;
  }
  clone() { return new this.constructor(0,this.itemSize).copy(this); }
  toJSON() {
    const json = {itemSize:this.itemSize,type:this.array.constructor.name,array:Array.from(this.array),normalized:this.normalized};
    if (this.name) json.name = this.name;
    if (this.usage !== StaticDrawUsage) json.usage = this.usage;
    return json;
  }
}
export class Float32BufferAttribute extends TypedAttribute { static ArrayType = Float32Array; }
// As in Three.js, constructor inputs are binary16 words; component setters accept numbers.
export class Float16BufferAttribute extends TypedAttribute { static ArrayType = Uint16Array; isFloat16BufferAttribute = true; }
export class Int8BufferAttribute extends TypedAttribute { static ArrayType = Int8Array; }
export class Int16BufferAttribute extends TypedAttribute { static ArrayType = Int16Array; }
export class Int32BufferAttribute extends TypedAttribute { static ArrayType = Int32Array; }
export class Uint8BufferAttribute extends TypedAttribute { static ArrayType = Uint8Array; }
export class Uint8ClampedBufferAttribute extends TypedAttribute { static ArrayType = Uint8ClampedArray; }
export class Uint16BufferAttribute extends TypedAttribute { static ArrayType = Uint16Array; }
export class Uint32BufferAttribute extends TypedAttribute { static ArrayType = Uint32Array; }

export class InterleavedBuffer {
  isInterleavedBuffer = true; uuid = MathUtils.generateUUID(); usage = StaticDrawUsage; updateRanges = []; version = 0; _isDynamic = false;
  constructor(array,stride) {
    if (!ArrayBuffer.isView(array) || !Number.isInteger(stride) || stride < 1 || array.length%stride) throw new RangeError('Invalid interleaved stride');
    this.array = array; this.stride = stride; this.count = array.length/stride;
  }
  set needsUpdate(v) {
    if (v) {
      this.version++;
      if (!this._isDynamic) {
        if (this.usage === 35048 || this.version >= 3) this._isDynamic = true;
        BufferAttribute._staticRev++;
      }
    }
  }
  setUsage(usage) {
    this.usage = usage;
    if (usage === 35048 && !this._isDynamic) { this._isDynamic = true; BufferAttribute._staticRev++; }
    return this;
  }
  set(array,offset = 0) { this.array.set(array,offset); return this; }
  copy(src) { this.array = src.array.slice(); this.stride = src.stride; this.count = src.count; this.usage = src.usage; return this; }
  copyAt(i,src,j) { return this.set(src.array.subarray(j*src.stride,j*src.stride+this.stride),i*this.stride); }
  addUpdateRange(start,count) { this.updateRanges.push({start,count}); }
  clearUpdateRanges() { this.updateRanges.length = 0; }
  onUpload(callback) { this.onUploadCallback = callback; return this; }
  clone(data = {}) {
    // Use a separate identity map so the caller's JSON arrayBuffers dictionary stays serializable.
    const buffers = data.clonedArrayBuffers ??= new WeakMap();
    const {buffer,byteOffset,length} = this.array;
    if (!buffers.has(buffer)) buffers.set(buffer,buffer.slice(0));
    const array = new this.array.constructor(buffers.get(buffer),byteOffset,length);
    return new this.constructor(array,this.stride,this.meshPerAttribute).setUsage(this.usage);
  }
}
export class InstancedInterleavedBuffer extends InterleavedBuffer {
  isInstancedInterleavedBuffer = true;
  constructor(array,stride,meshPerAttribute = 1) { super(array,stride); this.meshPerAttribute = meshPerAttribute; }
  copy(src) { super.copy(src); this.meshPerAttribute = src.meshPerAttribute; return this; }
}
export class InterleavedBufferAttribute extends components(class {}) {
  isInterleavedBufferAttribute = true; name = '';
  constructor(data,itemSize,offset,normalized = false) {
    super();
    if (offset < 0 || itemSize < 1 || offset+itemSize > data.stride) throw new RangeError('Attribute exceeds stride');
    Object.assign(this,{data,itemSize,offset,normalized});
  }
  get array() { return this.data.array; }
  get count() { return this.data.count; }
  get version() { return this.data.version; }
  set needsUpdate(v) { this.data.needsUpdate = v; }
  _index(i,k) { return i*this.data.stride+this.offset+k; }
  clone(data) {
    let out;
    if (data) {
      const buffers = data.interleavedBuffers ??= {};
      const copy = buffers[this.data.uuid] ??= this.data.clone(data);
      out = new this.constructor(copy,this.itemSize,this.offset,this.normalized);
    } else {
      const packed = new this.array.constructor(this.count*this.itemSize);
      for (let i=0;i<this.count;i++) packed.set(this.array.subarray(this._index(i,0),this._index(i,this.itemSize)),i*this.itemSize);
      const Type = [Float32BufferAttribute,Int8BufferAttribute,Int16BufferAttribute,Int32BufferAttribute,Uint8BufferAttribute,
        Uint8ClampedBufferAttribute,Uint16BufferAttribute,Uint32BufferAttribute].find(T => T.ArrayType === packed.constructor) ?? BufferAttribute;
      out = new Type(packed,this.itemSize,this.normalized);
    }
    out.name = this.name; return out;
  }
}
export class GLBufferAttribute {
  isGLBufferAttribute = true; name = ''; version = 0;
  constructor(buffer,type,itemSize,elementSize,count) { Object.assign(this,{buffer,type,itemSize,elementSize,count}); }
  set needsUpdate(v) { if (v) this.version++; }
  setBuffer(buffer) { this.buffer = buffer; return this; }
  setType(type,elementSize) { this.type = type; this.elementSize = elementSize; return this; }
  setItemSize(itemSize) { this.itemSize = itemSize; return this; }
  setCount(count) { this.count = count; return this; }
}

const tau = Math.PI*2;
function finish(geometry,positions,uv,normals,indices) {
  geometry.setAttribute('position',new Float32BufferAttribute(positions,3));
  if (uv) geometry.setAttribute('uv',new Float32BufferAttribute(uv,2));
  if (indices) geometry.setIndex(new Uint32BufferAttribute(indices,1));
  if (normals) geometry.setAttribute('normal',new Float32BufferAttribute(normals,3));
  else if (uv) geometry.computeVertexNormals();
  return geometry;
}
function azimuth(p) { return .5+Math.atan2(p.z,-p.x)/tau; }
export class PolyhedronGeometry extends BufferGeometry {
  type = 'PolyhedronGeometry';
  constructor(vertices = [],indices = [],radius = 1,detail = 0) {
    super(); this.parameters = {vertices,indices,radius,detail};
    const positions = [], uv = [], normals = [], n = Math.max(1,Math.floor(detail)+1);
    function triangle(a,b,c) {
      const points = [a,b,c], normal = b.clone().sub(a).cross(c.clone().sub(a)).normalize();
      const center = a.clone().add(b).add(c);
      const us = points.map(p => p.x === 0 && p.z === 0 ? azimuth(center) : azimuth(p));
      const seam = Math.max(...us)-Math.min(...us) > .5;
      points.forEach((p,i) => {
        positions.push(p.x*radius,p.y*radius,p.z*radius);
        normals.push(...(detail ? p : normal).toArray());
        uv.push(us[i]+(seam && us[i] < .5 ? 1 : 0),.5+Math.atan2(p.y,Math.hypot(p.x,p.z))/Math.PI);
      });
    }
    // Split in the plane first; projecting intermediate midpoints changes the tessellation.
    for (let face=0;face+2<indices.length;face+=3) {
      const [a,b,c] = [0,1,2].map(k => new Vector3().fromArray(vertices,3*indices[face+k]));
      const point = (i,j) => a.clone().multiplyScalar(n-i-j).add(b.clone().multiplyScalar(i)).add(c.clone().multiplyScalar(j)).normalize();
      for (let i=0;i<n;i++) for (let j=0;i+j<n;j++) {
        const p = point(i,j), q = point(i+1,j), r = point(i,j+1);
        triangle(p,q,r);
        if (i+j+1 < n) triangle(q,point(i+1,j+1),r);
      }
    }
    finish(this,positions,uv,normals);
  }
}
export class TetrahedronGeometry extends PolyhedronGeometry {
  type = 'TetrahedronGeometry';
  constructor(radius = 1,detail = 0) {
    super([1,1,1,-1,-1,1,-1,1,-1,1,-1,-1],[2,1,0,0,3,2,1,3,0,2,3,1],radius,detail);
    this.parameters = {radius,detail};
  }
}
export class OctahedronGeometry extends PolyhedronGeometry {
  type = 'OctahedronGeometry';
  constructor(radius = 1,detail = 0) {
    super([1,0,0,-1,0,0,0,1,0,0,-1,0,0,0,1,0,0,-1],
      [0,2,4,0,4,3,0,3,5,0,5,2,1,2,5,1,5,3,1,3,4,1,4,2],radius,detail);
    this.parameters = {radius,detail};
  }
}
const phi = (1+Math.sqrt(5))/2, inv = 1/phi;
const dodecaVertices = [-1,-1,-1,-1,-1,1,-1,1,-1,-1,1,1,1,-1,-1,1,-1,1,1,1,-1,1,1,1,
  0,-inv,-phi,0,-inv,phi,0,inv,-phi,0,inv,phi,-inv,-phi,0,-inv,phi,0,inv,-phi,0,inv,phi,0,
  -phi,0,-inv,phi,0,-inv,-phi,0,inv,phi,0,inv];
const dodecaFaces = [[3,11,7,15,13],[7,19,17,6,15],[17,4,8,10,6],[8,0,16,2,10],
  [0,12,1,18,16],[6,10,2,13,15],[2,16,18,3,13],[18,1,9,11,3],
  [4,14,12,0,8],[11,9,5,19,7],[19,5,14,4,17],[1,12,14,5,9]];
export class DodecahedronGeometry extends PolyhedronGeometry {
  type = 'DodecahedronGeometry';
  constructor(radius = 1,detail = 0) {
    super(dodecaVertices,dodecaFaces.flatMap(([a,b,c,d,e]) => [a,b,c,a,c,d,a,d,e]),radius,detail);
    this.parameters = {radius,detail};
  }
}
export class CircleGeometry extends BufferGeometry {
  type = 'CircleGeometry';
  constructor(radius = 1,segments = 32,thetaStart = 0,thetaLength = tau) {
    super(); this.parameters = {radius,segments,thetaStart,thetaLength};
    const n = Math.max(3,Math.floor(segments)), positions = [0,0,0], uv = [.5,.5], normals = [0,0,1], indices = [];
    for (let i=0;i<=n;i++) {
      const t = thetaStart+thetaLength*i/n, x = Math.cos(t), y = Math.sin(t);
      positions.push(radius*x,radius*y,0); normals.push(0,0,1); uv.push(.5+x/2,.5+y/2);
      if (i) indices.push(i,i+1,0);
    }
    finish(this,positions,uv,normals,indices);
  }
}

function extractEdges(geometry,thresholdAngle) {
  const attr = geometry?.attributes?.position;
  if (!attr) return [];
  const index = geometry.index?.array, edges = new Map(), wire = thresholdAngle === undefined;
  const threshold = Math.cos((thresholdAngle ?? 0)*Math.PI/180);
  function vertex(i) {
    const j = index?.[i] ?? i;
    const p = attr.getX ? new Vector3(attr.getX(j),attr.getY(j),attr.getZ(j)) : new Vector3().fromArray(attr.array,j*attr.itemSize);
    // Weld repeated positions at UV and normal seams before comparing face normals.
    const key = p.toArray().map(x => wire ? x : Math.round(x*1e4)).join(',');
    return {key,p};
  }
  for (let i=0;i+2<(index?.length ?? attr.count);i+=3) {
    const tri = [vertex(i),vertex(i+1),vertex(i+2)];
    if (new Set(tri.map(v => v.key)).size < 3) continue;
    const [a,b,c] = tri.map(v => v.p), normal = b.clone().sub(a).cross(c.clone().sub(a)).normalize();
    for (let j=0;j<3;j++) {
      const v = tri[j], w = tri[(j+1)%3];
      const key = v.key < w.key ? v.key+'|'+w.key : w.key+'|'+v.key;
      const edge = edges.get(key);
      if (!edge) edges.set(key,{a:v.p,b:w.p,normals:[normal],sharp:wire});
      else if (!wire) {
        edge.sharp ||= edge.normals.some(n => n.dot(normal) <= threshold);
        edge.normals.push(normal);
      }
    }
  }
  const positions = [];
  for (const {a,b,normals,sharp} of edges.values()) if (sharp || normals.length === 1) positions.push(a.x,a.y,a.z,b.x,b.y,b.z);
  return positions;
}
export class EdgesGeometry extends BufferGeometry {
  type = 'EdgesGeometry';
  constructor(geometry,thresholdAngle = 1) {
    super(); this.parameters = {geometry,thresholdAngle}; finish(this,extractEdges(geometry,thresholdAngle));
  }
}
export class WireframeGeometry extends BufferGeometry {
  type = 'WireframeGeometry';
  constructor(geometry) { super(); this.parameters = {geometry}; finish(this,extractEdges(geometry)); }
}

function profile(shape,segments) {
  const {shape:outer,holes} = shape.extractPoints(segments);
  const rings = [outer,...holes].map((ring,i) => {
    const r = ring.filter((p,j) => !j || p.x !== ring[j-1].x || p.y !== ring[j-1].y);
    if (r.length > 1 && Math.hypot(r[0].x-r.at(-1).x,r[0].y-r.at(-1).y) < 1e-12) r.pop();
    // Keep material to the left along every boundary, including holes.
    if (ShapeUtils.isClockWise(r) === (i === 0)) r.reverse();
    return r;
  });
  const faces = ShapeUtils.triangulateShape(rings[0],rings.slice(1));
  return {rings,points:rings.flat(),faces};
}
export class ShapeGeometry extends BufferGeometry {
  type = 'ShapeGeometry';
  constructor(shapes = new Shape([new Vector2(0,.5),new Vector2(-.5,-.5),new Vector2(.5,-.5)]),curveSegments = 12) {
    super(); this.parameters = {shapes,curveSegments};
    const pos = [],uv = [],normals = [],indices = [];
    (Array.isArray(shapes) ? shapes : [shapes]).forEach((shape,i) => {
      const {points,faces} = profile(shape,curveSegments), offset = pos.length/3, start = indices.length;
      for (const {x,y} of points) { pos.push(x,y,0); uv.push(x,y); normals.push(0,0,1); }
      for (const [a,b,c] of faces) indices.push(a+offset,b+offset,c+offset);
      if (Array.isArray(shapes)) this.addGroup(start,indices.length-start,i);
    });
    finish(this,pos,uv,normals,indices);
  }
}

// Intersect the two unit-offset edges at a corner, limiting the miter at acute turns.
function bevelVector(p,i,ring) {
  const a = ring[(i+ring.length-1)%ring.length], b = ring[(i+1)%ring.length];
  const lenA = Math.hypot(p.x-a.x,p.y-a.y) || 1, lenB = Math.hypot(b.x-p.x,b.y-p.y) || 1;
  const x = (p.y-a.y)/lenA+(b.y-p.y)/lenB, y = (a.x-p.x)/lenA+(p.x-b.x)/lenB;
  const length = Math.hypot(x,y), scale = length ? Math.min(2/length,Math.SQRT2)/length : 0;
  return new Vector2(x*scale,y*scale);
}
export function buildExtrudeGeometry(shapes,options = {}) {
  const {depth = 1,bevelEnabled = true,bevelThickness = .2,bevelSize = bevelThickness-.1,bevelOffset = 0,curveSegments = 12} = options;
  const steps = Math.max(1,Math.floor(options.steps ?? 1));
  const bevels = bevelEnabled ? Math.max(0,Math.floor(options.bevelSegments ?? 3)) : 0;
  const geometry = new BufferGeometry(), positions = [], uv = [];
  geometry.type = 'ExtrudeGeometry'; geometry.parameters = {shapes,options};
  const layers = [];
  for (let i=0;i<bevels;i++) {
    const t = i*Math.PI/(2*bevels);
    layers.push({z:-bevelThickness*Math.cos(t),offset:bevelOffset+bevelSize*Math.sin(t)});
  }
  for (let i=0;i<=steps;i++) layers.push({z:depth*i/steps,offset:bevelEnabled ? bevelSize+bevelOffset : 0});
  for (let i=bevels-1;i>=0;i--) layers.push({z:depth-layers[i].z,offset:layers[i].offset});
  for (const shape of Array.isArray(shapes) ? shapes : [shapes]) {
    const {rings,points,faces} = profile(shape,curveSegments);
    const offsets = rings.flatMap(ring => ring.map(bevelVector));
    const rows = layers.map(({z,offset}) => points.map((p,i) => new Vector3(p.x+offsets[i].x*offset,p.y+offsets[i].y*offset,z)));
    let start = positions.length/3;
    for (const [a,b,c] of faces) {
      for (const p of [rows[0][c],rows[0][b],rows[0][a],rows.at(-1)[a],rows.at(-1)[b],rows.at(-1)[c]]) {
        positions.push(p.x,p.y,p.z); uv.push(p.x,p.y);
      }
    }
    geometry.addGroup(start,positions.length/3-start,0);
    start = positions.length/3;
    let base = 0;
    for (const ring of rings) {
      for (let k=0;k<ring.length;k++) {
        const i = base+k, j = base+(k+1)%ring.length;
        const horizontal = Math.abs(points[i].x-points[j].x) > Math.abs(points[i].y-points[j].y);
        for (let l=1;l<rows.length;l++) {
          const lo = rows[l-1], hi = rows[l];
          for (const p of [lo[i],lo[j],hi[j],lo[i],hi[j],hi[i]]) {
            positions.push(p.x,p.y,p.z); uv.push(horizontal ? p.x : p.y,1-p.z);
          }
        }
      }
      base += ring.length;
    }
    geometry.addGroup(start,positions.length/3-start,1);
  }
  return finish(geometry,positions,uv);
}
