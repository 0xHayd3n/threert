import {BufferAttribute, CustomBlending, InstancedBufferAttribute, InstancedBufferGeometry,
  Matrix4, Mesh, OneFactor, OneMinusSrcAlphaFactor, ShaderMaterial, Vector2} from './scene.impl.mjs';
import {asBytes, bloodEngine, engine} from './engine_abi.mjs';

const f = Math.fround;

function freeWorkspace({ owner, ptr, bytes, blood }) {
  if (blood) owner.blood_free(ptr, bytes);
  else owner.rattle_free(ptr, bytes);
}
const cleanup = typeof FinalizationRegistry === 'function' ? new FinalizationRegistry(freeWorkspace) : null;

// Same view-Z row and f32 evaluation order as splat_sort.rt. The returned
// Uint32Array is a view into reusable scratch, valid until the next sort.
export class SplatSorter {
  constructor(wasm) {
    this.wasm = wasm;
    this.histogram = new Uint32Array(4*256);
    this.order = new Uint32Array(0);
    this.visibleCount = 0;
  }
  attachWasm(wasm) {
    if (this.wasm !== wasm) this.dispose();
    this.wasm = wasm;
    return this;
  }
  dispose() {
    if (!this._workspace) return;
    cleanup?.unregister(this._workspace);
    freeWorkspace(this._workspace);
    this._workspace = null;
  }
  _reserve(owner, blood, n) {
    let ws = this._workspace;
    if (ws && (ws.owner !== owner || ws.blood !== blood || ws.capacity < n)) {
      this.dispose();
      ws = null;
    }
    if (!ws) {
      // Blood: xyz, radix keys, temp, order. Rattle manages its own keys/temp.
      const bytes = n * (blood ? 24 : 16);
      const ptr = (blood ? owner.blood_alloc(bytes, 16) : owner.rattle_alloc(bytes)) >>> 0;
      if (!ptr) throw new Error('Cannot allocate splat sort scratch');
      ws = this._workspace = { owner, blood, capacity: n, ptr, bytes, out: ptr + bytes - n * 4 };
      cleanup?.register(this, ws, ws);
    }
    const buffer = owner.memory.buffer;
    if (ws.xyz?.buffer !== buffer) {
      ws.xyz = new Float32Array(buffer, ws.ptr, ws.capacity * 3);
      ws.indices = new Uint32Array(buffer, ws.out, ws.capacity);
    }
    return ws;
  }
  sort(centers, viewCol2, nearClip = 0, farClip = Infinity) {
    const n = centers.length/3;
    if (!Number.isInteger(n) || viewCol2.length !== 4) throw new RangeError('Expected xyz centres and a view-Z row');
    if (n > Math.floor(0x7fffffff / 24)) throw new RangeError('Invalid splat workspace capacity');
    if (n > this.order.length) this.order = new Uint32Array(n);
    const bw = this.wasm === undefined ? bloodEngine : null;
    const w = this.wasm === undefined ? engine : this.wasm;
    const x = f(viewCol2[0]), y = f(viewCol2[1]), z = f(viewCol2[2]), bias = f(viewCol2[3]);
    const near = f(nearClip), far = f(farClip);
    let count = 0;
    const blood = !!bw?.blood_sort_splats;
    const owner = blood ? bw : w?.rattle_sort_splats ? w : null;
    if (this._workspace && this._workspace.owner !== owner) this.dispose();
    if (n && owner) {
      // An input borrowed from this heap may detach during the initial allocation.
      if (centers.buffer === owner.memory.buffer && (!this._workspace || this._workspace.capacity < n)) {
        centers = centers.slice();
      }
      const ws = this._reserve(owner, blood, n);
      ws.xyz.set(centers);
      const { ptr, capacity, out } = ws;
      count = blood
        ? bw.blood_sort_splats(ptr, 3*n, n, x, y, z, bias, near, far, ptr + 12*capacity, n, ptr + 16*capacity, n, out, n)
        : w.rattle_sort_splats(ptr, n, x, y, z, bias, near, far, out);
      if (!Number.isInteger(count) || count < 0 || count > n) throw new RangeError('Invalid WASM splat count');
      // Keep returned indices valid even if another kernel grows memory later.
      if (ws.indices.buffer !== owner.memory.buffer) this._reserve(owner, blood, n);
      if (ws.visible?.buffer !== ws.indices.buffer || ws.visible.length !== count) ws.visible = ws.indices.subarray(0, count);
      this.order.set(ws.visible);
    } else if (n) {
      if (!this.temp || this.temp.length < n) {
        this.temp = new Uint32Array(n);
        this.depth = new Float32Array(n); this.keys = new Uint32Array(this.depth.buffer);
      }
      const {depth,keys,histogram:h} = this;
      let src = this.order, dst = this.temp;
      h.fill(0);
      for (let i=0,j=0;i<n;i++,j+=3) {
        const xy = f(f(f(centers[j])*x) + f(f(centers[j+1])*y));
        const d = -f(f(xy+f(f(centers[j+2])*z))+bias);
        if (!(d >= near && d <= far && Number.isFinite(d))) continue;
        depth[i] = d;
        const bits = keys[i], key = bits >>> 31 ? bits : bits ^ 0x7fffffff;
        keys[i] = key; src[count++] = i;
        h[key&255]++; h[256+((key>>>8)&255)]++; h[512+((key>>>16)&255)]++; h[768+(key>>>24)]++;
      }
      for (let pass=0;pass<4;pass++) {
        const offset = 256*pass, shift = 8*pass;
        for (let j=offset,sum=0;j<offset+256;j++) { const size=h[j]; h[j]=sum; sum+=size; }
        for (let i=0;i<count;i++) {
          const id = src[i]; dst[h[offset+((keys[id]>>>shift)&255)]++] = id;
        }
        const swap = src; src = dst; dst = swap;
      }
    }
    this.visibleCount = count;
    if (this.sortedIndices?.buffer !== this.order.buffer || this.sortedIndices.length !== count) {
      this.sortedIndices = this.order.subarray(0,count);
    }
    return this.sortedIndices;
  }
}

const types = {
  char:['getInt8',1], uchar:['getUint8',1], short:['getInt16',2], ushort:['getUint16',2],
  int:['getInt32',4], uint:['getUint32',4], float:['getFloat32',4], double:['getFloat64',8]
};
const aliases = {int8:'char',uint8:'uchar',int16:'short',uint16:'ushort',int32:'int',uint32:'uint',float32:'float',float64:'double'};
const fields = ['x','y','z','f_dc_0','f_dc_1','f_dc_2','opacity','scale_0','scale_1','scale_2','rot_0','rot_1','rot_2','rot_3'];

// Standard 3DGS vertex-first binary PLY. Extra scalar properties (e.g. higher
// SH bands) contribute to stride but don't require decoding or a second copy.
// Output: packed xyz, linear RGBA, positive xyz standard deviations, xyzw.
export function parseSplatPLY(buffer) {
  const bytes = asBytes(buffer), decoder = new TextDecoder();
  const props = new Map();
  let count, stride=0, offset=0, vertex=false, ended=false, format=false;
  const limit = Math.min(bytes.length,1024*1024);
  while (offset < limit) {
    const begin = offset;
    while (offset < limit && bytes[offset] !== 10) offset++;
    if (offset === limit) break;
    const line = decoder.decode(bytes.subarray(begin,offset++)).trim();
    if (!begin && line !== 'ply') throw new Error('Missing PLY signature');
    const [kind,type,name] = line.split(/\s+/);
    if (kind === 'format') format = type === 'binary_little_endian' && name === '1.0';
    if (kind === 'element') {
      vertex = type === 'vertex';
      if (vertex) {
        if (count !== undefined) throw new Error('Duplicate PLY vertex element');
        count = Number(name);
      } else if (count === undefined && Number(name) !== 0) throw new Error('Expected vertices before other PLY data');
    }
    if (kind === 'property' && vertex) {
      const info = types[aliases[type] ?? type];
      if (!Array.isArray(info) || props.has(name)) throw new Error(`Invalid PLY vertex property ${line}`);
      props.set(name,{read:info[0],offset:stride}); stride += info[1];
    }
    if (line === 'end_header') { ended=true; break; }
  }
  if (!format || !ended || !Number.isSafeInteger(count) || count < 0) throw new Error('Expected binary_little_endian 3DGS PLY');
  const layout = fields.map(name => {
    if (!props.has(name)) throw new Error(`Missing PLY property ${name}`);
    return props.get(name);
  });
  if (count > Math.floor((bytes.length-offset)/stride)) throw new RangeError('Truncated PLY vertices');
  const view = new DataView(bytes.buffer,bytes.byteOffset+offset,bytes.length-offset);
  const centers = new Float32Array(3*count), scales = new Float32Array(3*count);
  const colors = new Float32Array(4*count), rotations = new Float32Array(4*count);
  const row = new Float64Array(fields.length);
  for (let i=0;i<count;i++) {
    for (let j=0;j<layout.length;j++) {
      const prop = layout[j];
      row[j] = view[prop.read](i*stride+prop.offset,true);
      if (!Number.isFinite(row[j])) throw new Error(`Non-finite PLY property ${fields[j]}`);
    }
    for (let k=0;k<3;k++) {
      centers[3*i+k] = row[k];
      colors[4*i+k] = Math.max(0,0.5+0.28209479177387814*row[3+k]);
      scales[3*i+k] = Math.exp(row[7+k]);
      if (!Number.isFinite(centers[3*i+k]+scales[3*i+k]+colors[4*i+k])) throw new RangeError('PLY splat out of range');
    }
    colors[4*i+3] = 1/(1+Math.exp(-row[6]));
    const len = Math.hypot(row[10],row[11],row[12],row[13]);
    if (len) {
      for (let k=0;k<4;k++) rotations[4*i+k] = row[10+((k+1)%4)]/len;
    } else rotations[4*i+3] = 1;
  }
  return {count,centers,colors,scales,rotations};
}

// Differentiate perspective division in homogeneous coordinates. Applying the
// inverse rotation and local scales to both Jacobian rows factors J Σ Jᵀ into
// three dot products. Cholesky maps a circular Gaussian to that ellipse, with
// a subpixel low-pass term in both axes. Works for orthographic projections too.
const wgsl = `
struct Params { mvp:mat4x4f, pixelSize:vec2f }
@group(0) @binding(0) var<uniform> u:Params;
struct Billboard { @builtin(position) clip:vec4f, @location(0) d:vec2f, @location(1) rgba:vec4f }
fn inverseRotate(q:vec4f, v:vec3f) -> vec3f {
  return v + 2.0*cross(q.xyz,cross(q.xyz,v)-q.w*v);
}
@vertex fn vs(@location(0) position:vec3f, @location(1) center:vec3f, @location(2) sigma:vec3f,
              @location(3) quat:vec4f, @location(4) rgba:vec4f) -> Billboard {
  let m = u.mvp;
  let c = m*vec4f(center,1);
  let t = transpose(m);
  let jx = sigma*inverseRotate(quat,t[0].xyz-t[3].xyz*(c.x/c.w));
  let jy = sigma*inverseRotate(quat,t[1].xyz-t[3].xyz*(c.y/c.w));
  let pixel = c.w*u.pixelSize;
  let xx = sqrt(max(1e-16,dot(jx,jx)+0.3*pixel.x*pixel.x));
  let yx = dot(jx,jy)/xx;
  let yy = sqrt(max(1e-16,dot(jy,jy)+0.3*pixel.y*pixel.y-yx*yx));
  let d = position.xy*3.5;
  return Billboard(c+vec4f(xx*d.x,yx*d.x+yy*d.y,0,0),d,rgba);
}
@fragment fn fs(i:Billboard) -> @location(0) vec4f {
  let r2 = dot(i.d,i.d);
  if (r2 > 12.25) { discard; }
  let alpha = i.rgba.a*exp(-0.5*r2);
  return vec4f(i.rgba.rgb*alpha,alpha);
}`;
const vertexShader = `#version 300 es
uniform mat4 mvp;
uniform vec2 pixelSize;
in vec3 position, center, sigma;
in vec4 quat, rgba;
out vec2 d;
out vec4 color;
vec3 inverseRotate(vec4 q, vec3 v) { return v+2.0*cross(q.xyz,cross(q.xyz,v)-q.w*v); }
void main() {
  vec4 c = mvp*vec4(center,1.0);
  mat4 t = transpose(mvp);
  vec3 jx = sigma*inverseRotate(quat,t[0].xyz-t[3].xyz*(c.x/c.w));
  vec3 jy = sigma*inverseRotate(quat,t[1].xyz-t[3].xyz*(c.y/c.w));
  vec2 pixel = c.w*pixelSize;
  float xx = sqrt(max(1e-16,dot(jx,jx)+0.3*pixel.x*pixel.x));
  float yx = dot(jx,jy)/xx;
  float yy = sqrt(max(1e-16,dot(jy,jy)+0.3*pixel.y*pixel.y-yx*yx));
  d = position.xy*3.5; color = rgba;
  gl_Position = c+vec4(xx*d.x,yx*d.x+yy*d.y,0.0,0.0);
}`;
const fragmentShader = `#version 300 es
in vec2 d;
in vec4 color;
out vec4 result;
void main() {
  float r2 = dot(d,d);
  if (r2 > 12.25) discard;
  float alpha = color.a*exp(-0.5*r2);
  result = vec4(color.rgb*alpha,alpha);
}`;

export class GaussianSplatCloud extends Mesh {
  constructor(data, {sorter} = {}) {
    const {centers,colors,scales,rotations} = data;
    const count = centers.length/3;
    if (!Number.isInteger(count) || colors.length!==count*4 || scales.length!==count*3 || rotations.length!==count*4) {
      throw new RangeError('Expected xyz centres, RGBA colours, xyz scales and xyzw rotations');
    }
    const geometry = new InstancedBufferGeometry().setIndex([0,1,2,0,2,3]);
    geometry.setAttribute('position',new BufferAttribute(Float32Array.of(-1,-1,0, 1,-1,0, 1,1,0, -1,1,0),3));
    const streams = [['center',centers,3],['sigma',scales,3],['quat',rotations,4],['rgba',colors,4]];
    for (const [name,source,size] of streams) geometry.setAttribute(name,new InstancedBufferAttribute(new Float32Array(source),size));
    geometry.instanceCount = count;
    const pixelSize = new Vector2();
    const material = new ShaderMaterial({wgsl,vertexShader,fragmentShader,uniforms:{pixelSize:{value:pixelSize}},
      transparent:true,depthWrite:false,premultipliedAlpha:true,blending:CustomBlending,blendSrc:OneFactor,blendDst:OneMinusSrcAlphaFactor});
    super(geometry,material);
    this._ownedSorter = sorter ? null : new SplatSorter();
    this.sorter = sorter ?? this._ownedSorter; this.data = data; this._streams = streams;
    this.visibleCount = count; this.frustumCulled = false;
    this._matrix = new Matrix4(); this._row = new Float32Array(4);
    this.onBeforeRender = renderer => {
      const target = renderer.getRenderTarget?.() ?? renderer.domElement;
      pixelSize.set(2/(target?.width || 1),2/(target?.height || 1));
    };
  }
  // Call before render: the renderer resolves instanceCount before draw hooks.
  sort(camera) {
    camera.updateWorldMatrix(true,false); this.updateWorldMatrix(true,false);
    const m = this._matrix.multiplyMatrices(camera.matrixWorldInverse,this.matrixWorld).elements;
    for (let i=0;i<4;i++) this._row[i] = m[4*i+2];
    const order = this.sorter.sort(this.data.centers,this._row,camera.near,camera.far);
    this.visibleCount = this.geometry.instanceCount = order.length;
    for (const [name,source,size] of this._streams) {
      const attr = this.geometry.attributes[name];
      for (let i=0;i<order.length;i++) {
        const base = size*order[i];
        for (let j=0;j<size;j++) attr.array[i*size+j] = source[base+j];
      }
      attr.needsUpdate = true;
    }
    return this;
  }
  dispose() {
    this.parent?.remove(this);
    this._ownedSorter?.dispose();
    this.geometry.dispose(); this.material.dispose();
  }
}
