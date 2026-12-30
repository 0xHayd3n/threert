import * as T from './scene.impl.mjs';
import * as G from './three_geometry_ext.mjs';
import { MathUtils, DataUtils } from './three_core_utils.mjs';
import { LineLoop } from './three_helpers.mjs';
import { engine, bloodEngine, scratch, asBytes } from './engine_abi.mjs';
import { Loader, LoaderUtils, DataTextureLoader, ObjectLoader, ImageLoader } from './three_loaders.mjs';
import { Interpolant, VectorKeyframeTrack, QuaternionKeyframeTrack, NumberKeyframeTrack, PropertyBinding } from './three_animation.mjs';

const utf8 = new TextDecoder();
const viewOf = bytes => new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
function requireData(ok,reason) { if (!ok) throw new Error(reason); }
function validSize(width,height) {
  requireData(width > 0 && height > 0 && width*height <= 67108864,'Invalid image dimensions');
}
class HDRTextureLoader extends DataTextureLoader {
  type = T.HalfFloatType;
  setDataType(type) {
    requireData(type === T.HalfFloatType || type === T.FloatType,'Expected FloatType or HalfFloatType');
    this.type = type; return this;
  }
  _result(header,width,height,data) {
    return {header,width,height,data,type:this.type,format:T.RGBAFormat,colorSpace:T.LinearSRGBColorSpace,
      minFilter:T.LinearFilter,magFilter:T.LinearFilter,generateMipmaps:false,flipY:true};
  }
}

function bloodRGBE(bytes, p, rows, span, major, minor, width, height) {
  const bw = bloodEngine;
  if (!bw?.blood_parse_rgbe_hdr) return;
  const inLen = bytes.length, rowLen = span * 4, outLen = width * height * 4;
  const rowOff = (inLen + 15) & ~15;
  const outOff = (rowOff + rowLen + 15) & ~15;
  const total = outOff + outLen * 4;
  const ptr = bw.blood_alloc(total, 16) >>> 0;
  if (!ptr) return;
  try {
    new Uint8Array(bw.memory.buffer, ptr, inLen).set(bytes);
    const revMaj = (major === '+Y' || major === '-X') ? 1 : 0;
    const revMin = (minor === '+Y' || minor === '-X') ? 1 : 0;
    const majX = major[1] === 'X' ? 1 : 0;
    const rc = bw.blood_parse_rgbe_hdr(
      ptr, inLen, p, rows, span, revMaj, revMin, majX, width, height,
      ptr + rowOff, rowLen, ptr + outOff, outLen
    );
    if (rc !== outLen) return;
    return new Float32Array(bw.memory.buffer, ptr + outOff, outLen).slice();
  } finally {
    bw.blood_free(ptr, total);
  }
}
function wasmRGBE(bytes,width,height) {
  if (!engine?.rattle_parse_rgbe_hdr) return;
  const ptr = engine.rattle_rgbe_data_ptr ?? engine.rattle_rgbe_ptr;
  const len = engine.rattle_rgbe_data_len ?? engine.rattle_rgbe_len;
  if (!ptr || !len) return;
  return scratch(bytes.length,(p,w) => {
    new Uint8Array(w.memory.buffer,p,bytes.length).set(bytes);
    if (!w.rattle_parse_rgbe_hdr(p,bytes.length)) return;
    try {
      if (len() !== width*height*4 || (w.rattle_rgbe_width && w.rattle_rgbe_width() !== width) ||
          (w.rattle_rgbe_height && w.rattle_rgbe_height() !== height)) return;
      return new Float32Array(w.memory.buffer,ptr(),len()).slice();
    } finally { w.rattle_rgbe_clear?.(); }
  });
}
function readRGBE(bytes,p,rows,span,major,minor,width,height) {
  const pixels = new Float32Array(width*height*4), row = new Uint8Array(span*4);
  const reverse = axis => axis === '+Y' || axis === '-X';
  for (let i=0;i<rows;i++) {
    requireData(p+4 <= bytes.length,'Truncated RGBE scanline');
    const n = bytes[p+2]*256+bytes[p+3];
    if (span <= 32767 && (span >= 8 || n === span) && bytes[p] === 2 && bytes[p+1] === 2 && n < 32768) {
      requireData(n === span,'Invalid RGBE scanline width'); p += 4;
      for (let c=0;c<4;c++) {
        for (let x=0;x<span;) {
          const code = bytes[p++], run = code > 128, count = run ? code-128 : code;
          requireData(count && x+count <= span && p+(run ? 1 : count) <= bytes.length,'Invalid RGBE RLE packet');
          const v = run ? bytes[p++] : 0;
          for (let j=0;j<count;j++,x++) row[4*x+c] = run ? v : bytes[p++];
        }
      }
    } else {
      let shift = 0;
      for (let x=0;x<span;) {
        requireData(p+4 <= bytes.length,'Truncated RGBE pixel');
        if (bytes[p] === 1 && bytes[p+1] === 1 && bytes[p+2] === 1) {
          const count = bytes[p+3]*2**shift;
          requireData(x > 0 && shift < 32 && count <= span-x,'Invalid legacy RGBE run');
          for (let k=0;k<count;k++,x++) row.copyWithin(4*x,4*x-4,4*x);
          shift += 8;
        } else { row.set(bytes.subarray(p,p+4),4*x++); shift = 0; }
        p += 4;
      }
    }
    const a = reverse(major) ? rows-i-1 : i;
    for (let j=0;j<span;j++) {
      const b = reverse(minor) ? span-j-1 : j, offset = 4*(major[1] === 'X' ? b*width+a : a*width+b);
      const e = row[4*j+3], scale = e ? 2**(e-136) : 0;
      for (let c=0;c<3;c++) pixels[offset+c] = row[4*j+c]*scale;
      pixels[offset+3] = 1;
    }
  }
  return pixels;
}
export class RGBELoader extends HDRTextureLoader {
  parse(input) {
    const bytes = asBytes(input);
    let p = 0, format, gamma = 1, exposure = 1;
    function line() {
      const end = bytes.indexOf(10,p);
      requireData(end >= 0 && end-p < 65536,'Invalid Radiance header');
      const s = utf8.decode(bytes.subarray(p,end)).trim(); p = end+1; return s;
    }
    requireData(/^#\?(?:RADIANCE|RGBE)$/.test(line()),'Invalid Radiance signature');
    for (let s=line();s;s=line()) {
      if (s.startsWith('FORMAT=')) format = s.slice(7);
      if (s.startsWith('GAMMA=')) gamma = Number(s.slice(6));
      if (s.startsWith('EXPOSURE=')) exposure *= Number(s.slice(9));
    }
    requireData(format === '32-bit_rle_rgbe','Unsupported Radiance format');
    const match = /^([+-][XY])\s+(\d+)\s+([+-][XY])\s+(\d+)$/.exec(line());
    requireData(match && match[1][1] !== match[3][1],'Invalid RGBE resolution');
    const rows = Number(match[2]), span = Number(match[4]);
    const [width,height] = match[1][1] === 'Y' ? [span,rows] : [rows,span];
    validSize(width,height);
    requireData(bytes.length-p >= 4*rows,'Truncated RGBE image');
    const pixels = bloodRGBE(bytes,p,rows,span,match[1],match[3],width,height) ?? wasmRGBE(bytes,width,height) ?? readRGBE(bytes,p,rows,span,match[1],match[3],width,height);
    const data = this.type === T.FloatType ? pixels : Uint16Array.from(pixels,v => DataUtils.toHalfFloat(Math.min(v,65504)));
    return {...this._result(utf8.decode(bytes.subarray(0,p)),width,height,data),gamma,exposure,mapping:T.EquirectangularReflectionMapping};
  }
}

// EXR stores even bytes followed by odd bytes, then a biased first difference.
// Both ZIP and RLE operate on that same intermediate representation.
function unfilterEXR(bytes,size) {
  requireData(bytes.length === size,'Wrong decoded EXR block size');
  for (let i=1;i<size;i++) bytes[i] += bytes[i-1]-128;
  const out = new Uint8Array(size), half = Math.ceil(size/2);
  for (let i=0;i<size;i++) out[i] = bytes[(i>>1)+(i%2)*half];
  return out;
}
function decodeRLE(src,size) {
  const out = new Uint8Array(size);
  let p = 0, i = 0;
  while (p < src.length) {
    const code = src[p++] << 24 >> 24, n = code < 0 ? -code : code+1;
    requireData(i+n <= size && p+(code < 0 ? n : 1) <= src.length,'Invalid EXR RLE packet');
    if (code < 0) { out.set(src.subarray(p,p+n),i); p += n; }
    else out.fill(src[p++],i,i+n);
    i += n;
  }
  requireData(i === size,'Short EXR RLE block');
  return unfilterEXR(out,size);
}
async function decodeZIP(src,size) {
  if (!globalThis.DecompressionStream) throw new Error('ZIP EXR requires DecompressionStream');
  const stream = new Blob([src]).stream().pipeThrough(new DecompressionStream('deflate'));
  const reader = stream.getReader(), out = new Uint8Array(size);
  let offset = 0;
  while (true) {
    const {done,value} = await reader.read();
    if (done) break;
    if (offset+value.length > size) { await reader.cancel(); throw new Error('Oversized EXR ZIP block'); }
    out.set(value,offset); offset += value.length;
  }
  return unfilterEXR(out.subarray(0,offset),size);
}
function exrHeader(bytes) {
  const view = viewOf(bytes), header = Object.create(null);
  requireData(bytes.length >= 9 && view.getUint32(0,true) === 0x01312f76,'Invalid EXR magic');
  const flags = view.getUint32(4,true);
  requireData((flags&255) === 2 && !(flags&~0x4ff),'Only single-part scanline EXR v2 is supported');
  let p = 8;
  function string() {
    const end = bytes.indexOf(0,p);
    requireData(end >= p && end-p <= 255,'Invalid EXR string');
    const s = utf8.decode(bytes.subarray(p,end)); p = end+1; return s;
  }
  for (let key=string();key;key=string()) {
    const type = string(), size = view.getUint32(p,true); p += 4;
    const end = p+size;
    requireData(end <= bytes.length,'Truncated EXR attribute');
    if (type === 'chlist') {
      const channels = [];
      for (let name=string();name;name=string()) {
        requireData(p+16 <= end,'Invalid EXR channel');
        const pixelType = view.getInt32(p,true), xSampling = view.getInt32(p+8,true), ySampling = view.getInt32(p+12,true);
        requireData((pixelType === 1 || pixelType === 2) && xSampling === 1 && ySampling === 1,'Unsupported EXR channel format');
        channels.push({name,pixelType,pLinear:bytes[p+4],xSampling,ySampling}); p += 16;
      }
      requireData(p === end,'Invalid EXR channel list'); header[key] = channels;
    } else if (type === 'box2i' && size === 16) {
      header[key] = {xMin:view.getInt32(p,true),yMin:view.getInt32(p+4,true),xMax:view.getInt32(p+8,true),yMax:view.getInt32(p+12,true)};
    } else if (type === 'compression' || type === 'lineOrder') header[key] = bytes[p];
    else if (type === 'float' && size === 4) header[key] = view.getFloat32(p,true);
    else if (type === 'string') header[key] = utf8.decode(bytes.subarray(p,end));
    p = end;
  }
  requireData(header.dataWindow && header.channels?.length && header.compression <= 3 && (header.lineOrder ?? 0) <= 2,'Invalid or unsupported EXR header');
  return {header,p,view};
}
export class EXRLoader extends HDRTextureLoader {
  parse(input) {
    const bytes = asBytes(input), {header,p,view} = exrHeader(bytes);
    const {channels,compression,dataWindow:{xMin,xMax,yMin,yMax}} = header;
    const width = xMax-xMin+1, height = yMax-yMin+1, lines = compression === 3 ? 16 : 1;
    validSize(width,height);
    const blocks = Math.ceil(height/lines), tableEnd = p+blocks*8;
    requireData(tableEnd <= bytes.length,'Truncated EXR offset table');
    const have = name => channels.some(c => c.name === name), luminance = !have('R') && have('Y');
    requireData(luminance || (have('R') && have('G') && have('B')),'EXR requires RGB or Y');
    const rowBytes = width*channels.reduce((sum,c) => sum+(c.pixelType === 1 ? 2 : 4),0);
    const half = this.type === T.HalfFloatType;
    const data = half ? new Uint16Array(width*height*4) : new Float32Array(width*height*4);
    if (!have('A')) for (let i=3;i<data.length;i+=4) data[i] = half ? 0x3c00 : 1;
    function unpack(raw,y,count) {
      const src = viewOf(raw);
      let at = 0;
      for (let row=y;row<y+count;row++) for (const {name,pixelType} of channels) {
        const c = 'RGBA'.indexOf(name), isY = luminance && name === 'Y';
        const size = pixelType === 1 ? 2 : 4;
        if (c < 0 && !isY) { at += size*width; continue; }
        for (let x=0;x<width;x++,at+=size) {
          let v = size === 2 ? src.getUint16(at,true) : src.getFloat32(at,true);
          if (size === 2 && !half) v = DataUtils.fromHalfFloat(v);
          if (size === 4 && half) v = DataUtils.toHalfFloat(v);
          const dst = (row*width+x)*4;
          if (isY) data[dst] = data[dst+1] = data[dst+2] = v;
          else data[dst+c] = v;
        }
      }
    }
    const rows = new Set(), zipped = [];
    for (let i=0;i<blocks;i++) {
      const offset = Number(view.getBigUint64(p+i*8,true));
      requireData(offset >= tableEnd && offset+8 <= bytes.length,'Invalid EXR scanline offset');
      const y = view.getInt32(offset,true)-yMin, n = view.getUint32(offset+4,true);
      requireData(y >= 0 && y < height && y%lines === 0 && !rows.has(y) && offset+8+n <= bytes.length,'Invalid EXR scanline');
      rows.add(y);
      const count = Math.min(lines,height-y), size = rowBytes*count, src = bytes.subarray(offset+8,offset+8+n);
      // An encoder stores the original unfiltered block when compression does not save space.
      if (n === size) unpack(src,y,count);
      else if (compression === 1) unpack(decodeRLE(src,size),y,count);
      else if (compression >= 2) zipped.push({src,size,y,count});
      else throw new Error('Invalid raw EXR scanline size');
    }
    const result = this._result(header,width,height,data);
    if (!zipped.length) return result;
    return (async () => {
      for (const {src,size,y,count} of zipped) unpack(await decodeZIP(src,size),y,count);
      return result;
    })();
  }
}

// Geometry operations use raw storage when copying; conversions to shader
// units are only needed for geometric computations and animation.
const packed = a => a.isInterleavedBufferAttribute ? a.clone() : a;
const read = (a,i,k) => {
  if (a.getComponent) return a.getComponent(i,k);
  const x = a.array[i*a.itemSize+k];
  return a.normalized ? MathUtils.denormalize(x,a.array) : x;
};
const vector = (a,i) => new T.Vector3(read(a,i,0),read(a,i,1),read(a,i,2));
function makeAttribute(source,array) {
  const out = new source.constructor(array,source.itemSize,source.normalized,source.meshPerAttribute);
  for (const k of ['usage','name','gpuType']) if (source[k] !== undefined) out[k] = source[k];
  return out;
}
export function mergeAttributes(attributes) {
  if (!attributes.length || attributes.some(a => !a)) return null;
  const list = attributes.map(packed), first = list[0];
  if (list.some(a => a.array.constructor !== first.array.constructor || a.itemSize !== first.itemSize ||
      !!a.normalized !== !!first.normalized || (a.gpuType ?? T.FloatType) !== (first.gpuType ?? T.FloatType) ||
      !!a.isFloat16BufferAttribute !== !!first.isFloat16BufferAttribute)) return null;
  const data = new first.array.constructor(list.reduce((n,a) => n+a.array.length,0));
  let offset = 0;
  for (const a of list) { data.set(a.array,offset); offset += a.array.length; }
  return makeAttribute(first,data);
}
export function mergeGeometries(geometries,useGroups = false) {
  const first = geometries[0];
  if (!first?.attributes.position) return null;
  const attrs = Object.keys(first.attributes), morph = Object.keys(first.morphAttributes ?? {}), result = new T.BufferGeometry();
  const index = [];
  let base = 0, offset = 0;
  for (const [i,g] of geometries.entries()) {
    const count = g.attributes.position?.count;
    if (count == null || !!g.index !== !!first.index || Object.keys(g.attributes).length !== attrs.length || attrs.some(k => g.attributes[k]?.count !== count) ||
        !!g.morphTargetsRelative !== !!first.morphTargetsRelative || Object.keys(g.morphAttributes ?? {}).length !== morph.length ||
        morph.some(k => g.morphAttributes[k]?.length !== first.morphAttributes[k].length)) return null;
    if (g.index) for (const value of g.index.array) index.push(base+value);
    const n = g.index?.count ?? count;
    if (useGroups) result.addGroup(offset,n,i);
    else for (const group of g.groups) result.addGroup(offset+group.start,group.count,group.materialIndex);
    base += count; offset += n;
  }
  if (first.index) result.setIndex(index);
  for (const k of attrs) {
    const a = mergeAttributes(geometries.map(g => g.attributes[k]));
    if (!a) return null;
    result.setAttribute(k,a);
  }
  result.morphAttributes = {}; result.morphTargetsRelative = !!first.morphTargetsRelative;
  for (const k of morph) {
    const list = first.morphAttributes[k].map((_,i) => mergeAttributes(geometries.map(g => g.morphAttributes[k][i])));
    if (list.includes(null)) return null;
    result.morphAttributes[k] = list;
  }
  return result;
}
function remap(geometry,indices) {
  const out = new T.BufferGeometry();
  function subset(attr) {
    const a = packed(attr), data = new a.array.constructor(indices.length*a.itemSize);
    indices.forEach((id,i) => data.set(a.array.subarray(id*a.itemSize,(id+1)*a.itemSize),i*a.itemSize));
    return makeAttribute(a,data);
  }
  for (const [name,a] of Object.entries(geometry.attributes)) out.setAttribute(name,subset(a));
  out.morphAttributes = {};
  for (const [name,list] of Object.entries(geometry.morphAttributes ?? {})) out.morphAttributes[name] = list.map(subset);
  out.morphTargetsRelative = !!geometry.morphTargetsRelative;
  out.groups = geometry.groups.map(g => ({...g})); out.drawRange = {...geometry.drawRange};
  out.name = geometry.name; out.userData = {...geometry.userData};
  return out;
}
const indicesOf = g => g.index?.array ?? Uint32Array.from({length:g.attributes.position.count},(_,i) => i);
const positionKey = (p,t) => `${Math.round(p.x/t)},${Math.round(p.y/t)},${Math.round(p.z/t)}`;
export function mergeVertices(geometry,tolerance = 1e-4) {
  tolerance = Math.max(tolerance,Number.EPSILON);
  const unique = [], index = [], cells = new Map(), a = geometry.attributes.position;
  // Positional weld: retain the first representative's UV/normal at seams.
  for (const id of indicesOf(geometry)) {
    const key = positionKey(vector(a,id),tolerance);
    if (!cells.has(key)) { cells.set(key,unique.length); unique.push(id); }
    index.push(cells.get(key));
  }
  return remap(geometry,unique).setIndex(index);
}
export function toCreasedNormals(geometry,creaseAngle = Math.PI/3) {
  const out = remap(geometry,indicesOf(geometry)), p = out.attributes.position;
  const threshold = Math.cos(creaseAngle), faces = [], adjacent = new Map(), keys = [];
  const normals = new Float32Array(3*p.count);
  for (let i=0;i+2<p.count;i+=3) {
    const a = vector(p,i), b = vector(p,i+1), c = vector(p,i+2);
    const normal = b.clone().sub(a).cross(c.clone().sub(a)).normalize(); faces.push(normal);
    for (const v of [a,b,c]) {
      const key = positionKey(v,1e-5); keys.push(key);
      if (!adjacent.has(key)) adjacent.set(key,[]);
      adjacent.get(key).push(normal);
    }
  }
  keys.forEach((key,i) => {
    const sum = new T.Vector3(), face = faces[Math.floor(i/3)];
    for (const other of adjacent.get(key)) if (face.dot(other) >= threshold-1e-7) sum.add(other);
    sum.normalize().toArray(normals,3*i);
  });
  return out.setAttribute('normal',new G.Float32BufferAttribute(normals,3));
}
export function toTrianglesDrawMode(geometry,drawMode) {
  if (drawMode !== T.TriangleStripDrawMode && drawMode !== T.TriangleFanDrawMode) return geometry;
  const ids = indicesOf(geometry), triangles = [];
  for (let i=0;i+2<ids.length;i++) {
    if (drawMode === T.TriangleFanDrawMode) triangles.push(ids[0],ids[i+1],ids[i+2]);
    else if (i%2) triangles.push(ids[i+2],ids[i+1],ids[i]);
    else triangles.push(ids[i],ids[i+1],ids[i+2]);
  }
  const result = remap(geometry,Uint32Array.from({length:geometry.attributes.position.count},(_,i) => i));
  return result.clearGroups().setIndex(triangles);
}
export function interleaveAttributes(attributes) {
  if (!attributes.length) return [];
  const list = attributes.map(packed), {array,count} = list[0];
  if (list.some(a => a.array.constructor !== array.constructor || a.count !== count)) return null;
  const stride = list.reduce((n,a) => n+a.itemSize,0), buffer = new G.InterleavedBuffer(new array.constructor(count*stride),stride);
  let offset = 0;
  return list.map(a => {
    const view = new G.InterleavedBufferAttribute(buffer,a.itemSize,offset,a.normalized);
    view.name = a.name ?? '';
    for (let i=0;i<count;i++) buffer.array.set(a.array.subarray(i*a.itemSize,(i+1)*a.itemSize),i*stride+offset);
    offset += a.itemSize; return view;
  });
}
export function estimateBytesUsed(geometry) {
  const buffers = new Set(Object.values(geometry.attributes).map(a => a.array));
  if (geometry.index) buffers.add(geometry.index.array);
  let size = 0;
  for (const a of buffers) size += a.byteLength;
  return size;
}
export function computeMorphedAttributes(object) {
  const {geometry,morphTargetInfluences = []} = object, {position,normal,skinWeight,skinIndex} = geometry.attributes;
  const palette = object.isSkinnedMesh && skinWeight && skinIndex ? object.getPalette() : null;
  function compute(key,source) {
    if (!source) return undefined;
    const result = new Float32Array(source.count*3), targets = geometry.morphAttributes?.[key] ?? [];
    for (let i=0;i<source.count;i++) {
      const base = vector(source,i), value = base.clone();
      targets.forEach((a,j) => {
        if (!morphTargetInfluences[j]) return;
        const v = vector(a,i);
        if (!geometry.morphTargetsRelative) v.sub(base);
        value.add(v.multiplyScalar(morphTargetInfluences[j]));
      });
      if (palette) {
        const v = new T.Vector4(value.x,value.y,value.z,key === 'position' ? 1 : 0);
        value.setScalar(0);
        for (let k=0;k<skinWeight.itemSize;k++) {
          const weight = read(skinWeight,i,k);
          if (!weight) continue;
          const t = v.clone().applyMatrix4(new T.Matrix4().fromArray(palette,16*read(skinIndex,i,k)));
          value.add(new T.Vector3(t.x,t.y,t.z).multiplyScalar(weight));
        }
      }
      value.toArray(result,i*3);
    }
    return new G.Float32BufferAttribute(result,3);
  }
  return {positionAttribute:position,normalAttribute:normal,morphedPositionAttribute:compute('position',position),morphedNormalAttribute:compute('normal',normal)};
}
export const BufferGeometryUtils = {mergeGeometries,mergeAttributes,mergeVertices,toCreasedNormals,toTrianglesDrawMode,
  computeMorphedAttributes,estimateBytesUsed,interleaveAttributes};

const mirrorShader = {
  name:'ReflectorShader',
  vertexShader:`uniform mat4 textureMatrix; varying vec4 mirrorUV;
    void main() { mirrorUV = textureMatrix * vec4(position,1.0); gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }`,
  fragmentShader:`uniform sampler2D tDiffuse; uniform vec3 color; varying vec4 mirrorUV;
    void main() { vec3 c = texture2D(tDiffuse,mirrorUV.xy/mirrorUV.w).rgb;
      gl_FragColor = vec4(mix(2.0*c*color,1.0-2.0*(1.0-c)*(1.0-color),step(vec3(0.5),c)),1.0); }`,
  wgsl:`struct Params { projectionMatrix:mat4x4f, modelViewMatrix:mat4x4f, textureMatrix:mat4x4f, color:vec3f }
    @group(0) @binding(0) var<uniform> u:Params;
    @group(0) @binding(1) var tDiffuse:texture_2d<f32>;
    @group(0) @binding(2) var samp:sampler;
    struct V { @builtin(position) pos:vec4f, @location(0) coord:vec4f }
    @vertex fn vs(@location(0) position:vec3f) -> V {
      let p = vec4f(position,1); return V(u.projectionMatrix*u.modelViewMatrix*p,u.textureMatrix*p);
    }
    @fragment fn fs(v:V) -> @location(0) vec4f {
      let uv = v.coord.xy/v.coord.w;
      let c = textureSample(tDiffuse,samp,vec2f(uv.x,1.0-uv.y)).rgb;
      let one = vec3f(1.0);
      return vec4f(mix(2.0*c*u.color,one-2.0*(one-c)*(one-u.color),step(vec3f(0.5),c)),1.0);
    }`
};
export class Reflector extends T.Mesh {
  static ReflectorShader = mirrorShader;
  type = 'Reflector'; isReflector = true; forceUpdate = false;
  constructor(geometry,options = {}) {
    const {textureWidth = 512,textureHeight = 512,multisample = 4,color = 0x7f7f7f,shader = mirrorShader} = options;
    const target = new T.RenderTarget(textureWidth,textureHeight,{type:T.HalfFloatType,format:T.RGBA16FFormat,samples:multisample});
    const textureMatrix = new T.Matrix4();
    const material = new T.ShaderMaterial({...shader,uniforms:{...shader.uniforms,color:{value:new T.Color(color)},
      tDiffuse:{value:target.texture},textureMatrix:{value:textureMatrix}}});
    super(geometry,material);
    this.renderTarget = target; this.textureMatrix = textureMatrix; this.clipBias = options.clipBias ?? 0;
    this.camera = this.virtualCamera = new T.PerspectiveCamera();
    this.onBeforeRender = (renderer,scene,camera) => this._reflect(renderer,scene,camera);
  }
  getRenderTarget() { return this.renderTarget; }
  dispose() { this.renderTarget.dispose(); this.material.dispose(); }
  _reflect(renderer,scene,camera) {
    if (this._rendering || this.renderTarget.isDisposed) return;
    this.updateWorldMatrix(true,false); camera.updateWorldMatrix(true,false);
    const origin = new T.Vector3().setFromMatrixPosition(this.matrixWorld), eye = new T.Vector3().setFromMatrixPosition(camera.matrixWorld);
    const normal = new T.Vector3().fromArray(new T.Matrix3().getNormalMatrix(this.matrixWorld).elements,6).normalize();
    const distance = eye.clone().sub(origin).dot(normal);
    if (distance <= 0 && !this.forceUpdate) return;
    const reflect = v => v.sub(normal.clone().multiplyScalar(2*normal.dot(v)));
    const virtual = this.camera;
    virtual.position.copy(eye).sub(normal.clone().multiplyScalar(2*distance));
    virtual.up.copy(reflect(new T.Vector3().fromArray(camera.matrixWorld.elements,4))).normalize();
    virtual.lookAt(virtual.position.clone().add(reflect(camera.getWorldDirection(new T.Vector3()))));
    virtual.near = camera.near; virtual.far = camera.far; virtual.depthClip = camera.depthClip;
    virtual.layers.mask = camera.layers.mask; virtual.updateMatrixWorld();
    const projection = virtual.projectionMatrix.copy(camera.projectionMatrix);
    this.textureMatrix.fromArray([.5,0,0,0, 0,.5,0,0, 0,0,.5,0, .5,.5,.5,1])
      .multiply(projection).multiply(virtual.matrixWorldInverse).multiply(this.matrixWorld);
    // Transform the world plane into camera space, then scale it to meet
    // the opposite frustum corner. Account for both clip-depth conventions.
    const plane = new T.Vector4(normal.x,normal.y,normal.z,-normal.dot(origin));
    const col = i => plane.dot(new T.Vector4(...virtual.matrixWorld.elements.subarray(i,i+4)));
    const clip = new T.Vector4(col(0),col(4),col(8),col(12));
    const q = new T.Vector4(Math.sign(clip.x),Math.sign(clip.y),1,1).applyMatrix4(projection.clone().invert());
    const lower = camera.depthClip === 'zero-to-one' ? 0 : -1, scale = (1-lower)/clip.dot(q), e = projection.elements;
    if (!Number.isFinite(scale)) return;
    clip.toArray().forEach((v,i) => { e[4*i+2] = scale*v+lower*e[4*i+3]; });
    e[10] -= this.clipBias;
    virtual.projectionMatrixInverse.copy(projection).invert();
    const previous = renderer.getRenderTarget?.() ?? null, visible = this.visible, xr = renderer.xr?.enabled, shadows = renderer.shadowMap?.autoUpdate;
    this.visible = false; this._rendering = true;
    try {
      if (renderer.xr) renderer.xr.enabled = false;
      if (renderer.shadowMap) renderer.shadowMap.autoUpdate = false;
      renderer.setRenderTarget(this.renderTarget);
      renderer.state?.buffers?.depth?.setMask?.(true);
      if (renderer.autoClear === false) renderer.clear?.();
      renderer.render(scene,virtual);
    } finally {
      this.visible = visible; this.forceUpdate = false; this._rendering = false;
      if (renderer.xr) renderer.xr.enabled = xr;
      if (renderer.shadowMap) renderer.shadowMap.autoUpdate = shadows;
      renderer.setRenderTarget(previous);
      if (camera.viewport) renderer.state?.viewport?.(camera.viewport);
    }
  }
}

// glTF 2.0 ---------------------------------------------------------------
function gltfDocument(data) {
  if (typeof data === 'string') return {json:JSON.parse(data)};
  if (!ArrayBuffer.isView(data) && !(data instanceof ArrayBuffer)) return {json:data};
  const bytes = asBytes(data), view = viewOf(bytes);
  if (view.getUint32(0,true) !== 0x46546c67) return {json:JSON.parse(utf8.decode(bytes))};
  requireData(view.getUint32(4,true) === 2 && view.getUint32(8,true) === bytes.length,'Invalid GLB version or length');
  let json,bin;
  for (let p=12;p<bytes.length;) {
    const length = view.getUint32(p,true), type = view.getUint32(p+4,true); p += 8;
    requireData(length%4 === 0 && p+length <= bytes.length,'Invalid GLB chunk');
    if (type === 0x4e4f534a) json = JSON.parse(utf8.decode(bytes.subarray(p,p+length)).replace(/\0+$/,''));
    if (type === 0x004e4942) bin = bytes.slice(p,p+length).buffer;
    p += length;
  }
  return {json,bin};
}
function uriBuffer(uri) {
  const comma = uri.indexOf(',');
  requireData(comma > 0,'Invalid data URI');
  const payload = uri.slice(comma+1);
  if (/;base64$/i.test(uri.slice(0,comma))) return Uint8Array.from(atob(decodeURIComponent(payload)),s => s.charCodeAt(0)).buffer;
  const bytes = [];
  for (let i=0;i<payload.length;i++) {
    if (payload[i] === '%') { bytes.push(parseInt(payload.slice(i+1,i+3),16)); i += 2; }
    else bytes.push(payload.charCodeAt(i));
  }
  return Uint8Array.from(bytes).buffer;
}
const components = {
  5120:G.Int8BufferAttribute,5121:G.Uint8BufferAttribute,5122:G.Int16BufferAttribute,5123:G.Uint16BufferAttribute,
  5124:G.Int32BufferAttribute,5125:G.Uint32BufferAttribute,5126:G.Float32BufferAttribute
};
const itemSizes = {SCALAR:1,VEC2:2,VEC3:3,VEC4:4,MAT2:4,MAT3:9,MAT4:16};
const semantics = {POSITION:'position',NORMAL:'normal',TANGENT:'tangent',TEXCOORD_0:'uv',TEXCOORD_1:'uv1',TEXCOORD_2:'uv2',
  TEXCOORD_3:'uv3',COLOR_0:'color',JOINTS_0:'skinIndex',WEIGHTS_0:'skinWeight'};
const attributeName = key => semantics[key] ?? key.toLowerCase();
const wrap = {33071:T.ClampToEdgeWrapping,33648:T.MirroredRepeatWrapping,10497:T.RepeatWrapping};
const filters = {9728:T.NearestFilter,9729:T.LinearFilter,9984:T.NearestMipmapNearestFilter,9985:T.LinearMipmapNearestFilter,
  9986:T.NearestMipmapLinearFilter,9987:T.LinearMipmapLinearFilter};
const physical = ['clearcoat','transmission','ior','sheen','iridescence','anisotropy','specular','dispersion','volume'].map(s => 'KHR_materials_'+s);
const supported = new Set([...physical,'KHR_materials_unlit','KHR_materials_emissive_strength','KHR_texture_transform','KHR_lights_punctual',
  'KHR_mesh_quantization','KHR_draco_mesh_compression','KHR_texture_basisu','EXT_meshopt_compression','EXT_texture_webp','EXT_texture_avif']);
const dependencyKeys = {buffer:'buffers',bufferView:'bufferViews',accessor:'accessors',material:'materials',texture:'textures',image:'images',
  camera:'cameras',mesh:'meshes',node:'nodes',skin:'skins',animation:'animations',scene:'scenes'};
const extras = def => {
  const userData = {...def.extras};
  for (const [name,value] of Object.entries(def.extensions ?? {})) if (!supported.has(name)) (userData.gltfExtensions ??= {})[name] = value;
  return userData;
};
function floatData(a) {
  if (!a.normalized && a.array instanceof Float32Array) return a.array;
  return Float32Array.from({length:a.count*a.itemSize},(_,i) => read(a,Math.floor(i/a.itemSize),i%a.itemSize));
}
const quantizedAttributes = new Set(['position','normal','tangent','uv','uv1','uv2','uv3','color']);
function rendererAttribute(a,name) {
  // KHR_mesh_quantization uses the accessor's normalized flag, not its min/max.
  // Raw integers retain their values: the node or texture transform supplies the scale.
  const quantized = quantizedAttributes.has(name) && a.array.BYTES_PER_ELEMENT <= 2;
  if (name === 'skinIndex' || (!a.normalized && !quantized)) return a;
  const raw = !a.normalized && !a.isInterleavedBufferAttribute && !a.isFloat16BufferAttribute;
  return new G.Float32BufferAttribute(raw ? a.array : floatData(a),a.itemSize);
}
function accessorArray(buffer,offset,byteStride,type,componentType,count) {
  const ArrayType = components[componentType].ArrayType, bytes = ArrayType.BYTES_PER_ELEMENT, size = itemSizes[type];
  const columns = type.startsWith('MAT') ? Number(type[3]) : 1, rows = size/columns;
  const pitch = columns === 1 ? bytes*rows : Math.ceil(bytes*rows/4)*4;
  const stride = byteStride ?? columns*pitch, extent = pitch*(columns-1)+rows*bytes;
  requireData(Number.isInteger(offset) && offset >= 0 && offset%bytes === 0 && stride >= extent && stride%bytes === 0 &&
    offset+(count-1)*stride+extent <= buffer.byteLength,'glTF accessor outside buffer view');
  if (stride === size*bytes && extent === stride) return new ArrayType(buffer,offset,count*size);
  const src = new ArrayType(buffer,0,Math.floor(buffer.byteLength/bytes)), out = new ArrayType(count*size);
  for (let i=0;i<count;i++) for (let c=0;c<columns;c++) {
    const start = (offset+i*stride+c*pitch)/bytes;
    out.set(src.subarray(start,start+rows),i*size+c*rows);
  }
  return out;
}
class GLTFSpline extends Interpolant {
  copySampleValue_(i) {
    const start = (3*i+1)*this.valueSize;
    for (let j=0;j<this.valueSize;j++) this.resultBuffer[j] = this.sampleValues[start+j];
    return this.resultBuffer;
  }
  interpolate_(i,t0,time,t1) {
    // glTF packs [incoming derivative, value, outgoing derivative] per key.
    const n = this.valueSize, dt = t1-t0, s = (time-t0)/dt, a = (1-s)**2, b = s*s;
    const v = this.sampleValues, left = (3*i-2)*n, right = left+3*n, out = this.resultBuffer;
    for (let k=0;k<n;k++) out[k] = a*((1+2*s)*v[left+k]+s*dt*v[left+n+k]) + b*((3-2*s)*v[right+k]+(s-1)*dt*v[right-n+k]);
    if (this.quaternion) {
      const length = Math.hypot(out[0],out[1],out[2],out[3]) || 1;
      for (let k=0;k<4;k++) out[k] /= length;
    }
    return out;
  }
}
function cubicFactory(result) {
  const curve = new GLTFSpline(this.times,this.values,this.getValueSize()/3,result);
  curve.quaternion = this.ValueTypeName === 'quaternion'; return curve;
}
cubicFactory.isInterpolantFactoryMethodGLTFCubicSpline = true;

class GLTFParser {
  cache = new Map(); associations = new Map(); plugins = {}; names = new Set();
  constructor(loader,{json,bin},path) {
    requireData(json?.asset?.version?.split('.')[0] === '2','Expected glTF 2.0');
    this.loader = loader; this.json = json; this.bin = bin;
    this.options = {path,manager:loader.manager,crossOrigin:loader.crossOrigin,requestHeader:loader.requestHeader,
      ktx2Loader:loader.ktx2Loader,meshoptDecoder:loader.meshoptDecoder};
    this.fileLoader = loader._file('arraybuffer','');
    this.joints = new Set(json.skins?.flatMap(s => s.joints));
    this.nodeNames = (json.nodes ?? []).map((n,i) => this.createUniqueName(n.name || json.meshes?.[n.mesh]?.name || `node_${i}`));
    this.callbacks = loader.pluginCallbacks.map(cb => cb(this)).filter(Boolean);
    for (const plugin of this.callbacks) if (plugin.name) this.plugins[plugin.name] = plugin;
    for (const name of json.extensionsRequired ?? []) {
      requireData(supported.has(name) || Object.hasOwn(this.plugins,name),`Unsupported required glTF extension: ${name}`);
    }
  }
  createUniqueName(name) {
    const base = PropertyBinding.sanitizeNodeName(name);
    let unique = base, i = 0;
    while (this.names.has(unique)) unique = base+'_'+(++i);
    this.names.add(unique); return unique;
  }
  async hook(method,...args) {
    for (const plugin of this.callbacks) {
      const value = await plugin[method]?.(...args);
      if (value != null) return value;
    }
  }
  getDependency(type,index) {
    const key = `${type}:${index}`;
    if (!this.cache.has(key)) {
      const method = 'load'+type[0].toUpperCase()+type.slice(1);
      this.cache.set(key,Promise.resolve().then(async () => {
        const override = await this.hook(method,index);
        if (override != null) return override;
        if (!Object.hasOwn(dependencyKeys,type) || !this.json[dependencyKeys[type]]?.[index]) throw new Error(`Unknown glTF dependency ${key}`);
        const result = await this[method](index);
        if (result && !this.associations.has(result)) this.associations.set(result,{[dependencyKeys[type]]:index});
        return result;
      }));
    }
    return this.cache.get(key);
  }
  getDependencies(type) { return Promise.all((this.json[dependencyKeys[type]] ?? []).map((_,i) => this.getDependency(type,i))); }
  async parse() {
    for (const plugin of this.callbacks) await plugin.beforeRoot?.();
    const {json} = this;
    if (!json.scenes?.length) {
      const child = new Set(json.nodes?.flatMap(node => node.children ?? []));
      this.json = {...json,scenes:[{nodes:(json.nodes ?? []).map((_,i) => i).filter(i => !child.has(i))}]};
    }
    // Build the default hierarchy first, so its nodes own the canonical bindings.
    const scene = await this.getDependency('scene',json.scene ?? 0);
    const [scenes,cameras,animations] = await Promise.all(['scene','camera','animation'].map(type => this.getDependencies(type)));
    const result = {scene,scenes,animations,cameras,asset:json.asset,parser:this,userData:extras(json)};
    for (const plugin of this.callbacks) await plugin.afterRoot?.(result);
    for (const root of scenes) root.updateMatrixWorld();
    return result;
  }
  resource(uri) {
    return /^data:/i.test(uri) ? uriBuffer(uri) : this.fileLoader.loadAsync(LoaderUtils.resolveURL(uri,this.options.path));
  }
  async loadBuffer(i) {
    const def = this.json.buffers[i], data = def.uri == null && i === 0 ? this.bin : await this.resource(def.uri);
    requireData(data && data.byteLength >= def.byteLength,`Missing or short glTF buffer ${i}`);
    return data;
  }
  async loadBufferView(i) {
    const def = this.json.bufferViews[i], ext = def.extensions?.EXT_meshopt_compression, decoder = this.options.meshoptDecoder;
    if (ext && decoder && decoder.supported !== false) {
      const {count,byteStride,byteOffset = 0,byteLength,mode,filter = 'NONE'} = ext;
      const bytes = await this.getDependency('buffer',ext.buffer);
      requireData(Number.isSafeInteger(byteOffset) && byteOffset >= 0 && Number.isSafeInteger(byteLength) && byteLength > 0 &&
        byteOffset+byteLength <= bytes.byteLength && Number.isSafeInteger(count) && count > 0 &&
        Number.isInteger(byteStride) && byteStride > 0 && byteStride <= 256 && count*byteStride === def.byteLength &&
        (def.byteStride == null || def.byteStride === byteStride),`Invalid EXT_meshopt_compression buffer view ${i}`);
      const source = new Uint8Array(bytes,byteOffset,byteLength);
      await decoder.ready;
      if (decoder.decodeGltfBufferAsync) {
        const result = await decoder.decodeGltfBufferAsync(count,byteStride,source,mode,filter);
        requireData(result?.byteLength === def.byteLength,`Invalid EXT_meshopt_compression decoded length for buffer view ${i}`);
        return asBytes(result).slice().buffer;
      }
      if (decoder.decodeGltfBuffer) {
        const out = new Uint8Array(def.byteLength);
        await decoder.decodeGltfBuffer(out,count,byteStride,source,mode,filter);
        return out.buffer;
      }
    }
    if (ext && this.json.extensionsRequired?.includes('EXT_meshopt_compression')) {
      throw new Error('EXT_meshopt_compression requires a supported decoder. Call loader.setMeshoptDecoder(MeshoptDecoder) before loading.');
    }
    const buffer = await this.getDependency('buffer',def.buffer), offset = def.byteOffset ?? 0;
    requireData(offset >= 0 && def.byteLength >= 0 && offset+def.byteLength <= buffer.byteLength,'Invalid glTF buffer view');
    return buffer.slice(offset,offset+def.byteLength);
  }
  async loadAccessor(i) {
    const def = this.json.accessors[i], {type,componentType,count,sparse,bufferView,normalized = false} = def;
    const Attribute = components[componentType], size = itemSizes[type];
    requireData(Attribute && size && Number.isSafeInteger(count) && count > 0 && count*size <= 268435456,'Invalid glTF accessor');
    let array;
    if (bufferView != null) array = accessorArray(await this.getDependency('bufferView',bufferView),def.byteOffset ?? 0,
      this.json.bufferViews[bufferView].byteStride,type,componentType,count);
    else array = new Attribute.ArrayType(count*size);
    if (sparse) {
      const {indices,values,count:n} = sparse;
      requireData(n > 0 && n <= count && [5121,5123,5125].includes(indices.componentType),'Invalid sparse accessor');
      const ids = accessorArray(await this.getDependency('bufferView',indices.bufferView),indices.byteOffset ?? 0,null,'SCALAR',indices.componentType,n);
      const patches = accessorArray(await this.getDependency('bufferView',values.bufferView),values.byteOffset ?? 0,null,type,componentType,n);
      array = array.slice();
      for (let k=0;k<n;k++) {
        requireData(ids[k] < count && (!k || ids[k] > ids[k-1]),'Sparse index outside accessor or not ordered');
        array.set(patches.subarray(k*size,(k+1)*size),ids[k]*size);
      }
    }
    return new Attribute(array,size,normalized);
  }
  async loadImage(i) {
    const desc = this.json.images[i], {uri} = desc;
    const buffer = uri != null ? await this.resource(uri) : await this.getDependency('bufferView',desc.bufferView);
    const mimeType = desc.mimeType ?? /^data:([^;,]+)/.exec(uri)?.[1] ?? (/\.jpe?g$/i.test(uri) ? 'image/jpeg' : 'image/png');
    return {buffer,mimeType,uri};
  }
  async loadTexture(i) {
    const def = this.json.textures[i], ext = def.extensions ?? {}, ktx = ext.KHR_texture_basisu;
    const compressed = ktx && this.loader.ktx2Loader;
    if (ktx && !compressed && (def.source == null || this.json.extensionsRequired?.includes('KHR_texture_basisu'))) throw new Error('Set a KTX2 loader first');
    const source = compressed ? ktx.source : ext.EXT_texture_avif?.source ?? ext.EXT_texture_webp?.source ?? def.source;
    const image = this.json.images[source];
    const handler = compressed || (image.uri && this.loader.manager.getHandler(image.uri));
    let texture;
    if (handler && !handler.parse && image.uri) {
      const uri = LoaderUtils.resolveURL(image.uri,this.options.path);
      texture = handler.loadAsync ? await handler.loadAsync(uri) : await new Promise((resolve,reject) => handler.load(uri,resolve,undefined,reject));
    } else {
      const {buffer,mimeType,uri} = await this.getDependency('image',source);
      if (handler) {
        texture = await new Promise((resolve,reject) => {
          const result = handler.parse(buffer.slice(0),resolve,reject);
          if (result?.then) result.then(resolve,reject);
          else if (result?.isTexture) resolve(result);
        });
      } else {
        const blob = new Blob([buffer],{type:mimeType});
        let pixels;
        if (globalThis.createImageBitmap) pixels = await createImageBitmap(blob,{colorSpaceConversion:'none',premultiplyAlpha:'none'});
        else if (globalThis.document || globalThis.Image) {
          const url = URL.createObjectURL(blob);
          try { pixels = await new ImageLoader(this.loader.manager).setCrossOrigin(this.options.crossOrigin).loadAsync(url); }
          finally { URL.revokeObjectURL(url); }
        } else pixels = {src:uri,mimeType,encoded:true,data:new Uint8Array(buffer)};
        texture = new T.Texture(pixels);
      }
    }
    const sampler = this.json.samplers?.[def.sampler] ?? {};
    Object.assign(texture,{flipY:false,name:def.name ?? image.name ?? '',userData:{...extras(def),mimeType:image.mimeType},
      wrapS:wrap[sampler.wrapS] ?? T.RepeatWrapping,wrapT:wrap[sampler.wrapT] ?? T.RepeatWrapping,
      minFilter:filters[sampler.minFilter] ?? T.LinearMipmapLinearFilter,magFilter:filters[sampler.magFilter] ?? T.LinearFilter});
    texture.needsUpdate = true; return texture;
  }
  async assignTexture(params,key,info,colorSpace = T.NoColorSpace) {
    if (!info) return;
    const base = await this.getDependency('texture',info.index), transform = info.extensions?.KHR_texture_transform;
    // UV transforms belong to the texture *use*, not the shared source.
    const texture = base.clone();
    texture.channel = transform?.texCoord ?? info.texCoord ?? 0;
    texture.offset.set(...(transform?.offset ?? [0,0]));
    texture.repeat.set(...(transform?.scale ?? [1,1])); texture.rotation = transform?.rotation ?? 0;
    texture.updateMatrix();
    texture.colorSpace = colorSpace; params[key] = texture;
    this.associations.set(texture,{textures:info.index}); return texture;
  }
  async loadMaterial(index) {
    const def = this.json.materials[index], ext = def.extensions ?? {}, pbr = def.pbrMetallicRoughness ?? {};
    const unlit = !!ext.KHR_materials_unlit, isPhysical = physical.some(k => ext[k]);
    const Type = await this.hook('getMaterialType',index) ?? (unlit ? T.MeshBasicMaterial : isPhysical ? T.MeshPhysicalMaterial : T.MeshStandardMaterial);
    const [r,g,b,a] = pbr.baseColorFactor ?? [1,1,1,1], alpha = def.alphaMode ?? 'OPAQUE';
    const params = {name:def.name ?? '',color:new T.Color(r,g,b),opacity:a,transparent:alpha === 'BLEND',depthWrite:alpha !== 'BLEND',
      alphaTest:alpha === 'MASK' ? def.alphaCutoff ?? .5 : 0,side:def.doubleSided ? T.DoubleSide : T.FrontSide,userData:extras(def)};
    const tasks = [];
    const map = (key,desc,srgb = false) => { if (desc) tasks.push(this.assignTexture(params,key,desc,srgb ? T.SRGBColorSpace : T.NoColorSpace)); };
    map('map',pbr.baseColorTexture,true);
    if (!unlit) {
      Object.assign(params,{metalness:pbr.metallicFactor ?? 1,roughness:pbr.roughnessFactor ?? 1,
        emissive:new T.Color(...(def.emissiveFactor ?? [0,0,0])),emissiveIntensity:ext.KHR_materials_emissive_strength?.emissiveStrength ?? 1,
        normalScale:new T.Vector2(def.normalTexture?.scale ?? 1,def.normalTexture?.scale ?? 1),aoMapIntensity:def.occlusionTexture?.strength ?? 1});
      map('metalnessMap',pbr.metallicRoughnessTexture); map('normalMap',def.normalTexture); map('aoMap',def.occlusionTexture); map('emissiveMap',def.emissiveTexture,true);
      const {KHR_materials_clearcoat:coat,KHR_materials_transmission:trans,KHR_materials_sheen:sheen,KHR_materials_iridescence:irid,
        KHR_materials_anisotropy:aniso,KHR_materials_specular:spec,KHR_materials_volume:volume} = ext;
      if (isPhysical) Object.assign(params,{ior:ext.KHR_materials_ior?.ior ?? 1.5,dispersion:ext.KHR_materials_dispersion?.dispersion ?? 0});
      if (coat) {
        const scale = coat.clearcoatNormalTexture?.scale ?? 1;
        Object.assign(params,{clearcoat:coat.clearcoatFactor ?? 0,clearcoatRoughness:coat.clearcoatRoughnessFactor ?? 0,clearcoatNormalScale:new T.Vector2(scale,scale)});
        map('clearcoatMap',coat.clearcoatTexture); map('clearcoatRoughnessMap',coat.clearcoatRoughnessTexture); map('clearcoatNormalMap',coat.clearcoatNormalTexture);
      }
      if (trans) { params.transmission = trans.transmissionFactor ?? 0; map('transmissionMap',trans.transmissionTexture); }
      if (sheen) {
        Object.assign(params,{sheen:1,sheenColor:new T.Color(...(sheen.sheenColorFactor ?? [0,0,0])),sheenRoughness:sheen.sheenRoughnessFactor ?? 0});
        map('sheenColorMap',sheen.sheenColorTexture,true); map('sheenRoughnessMap',sheen.sheenRoughnessTexture);
      }
      if (irid) {
        Object.assign(params,{iridescence:irid.iridescenceFactor ?? 0,iridescenceIOR:irid.iridescenceIor ?? 1.3,
          iridescenceThicknessRange:[irid.iridescenceThicknessMinimum ?? 100,irid.iridescenceThicknessMaximum ?? 400]});
        map('iridescenceMap',irid.iridescenceTexture); map('iridescenceThicknessMap',irid.iridescenceThicknessTexture);
      }
      if (aniso) {
        params.anisotropy = aniso.anisotropyStrength ?? 0; params.anisotropyRotation = aniso.anisotropyRotation ?? 0;
        map('anisotropyMap',aniso.anisotropyTexture);
      }
      if (spec) {
        params.specularIntensity = spec.specularFactor ?? 1; params.specularColor = new T.Color(...(spec.specularColorFactor ?? [1,1,1]));
        map('specularIntensityMap',spec.specularTexture); map('specularColorMap',spec.specularColorTexture,true);
      }
      if (volume) {
        Object.assign(params,{thickness:volume.thicknessFactor ?? 0,attenuationDistance:volume.attenuationDistance ?? Infinity,
          attenuationColor:new T.Color(...(volume.attenuationColor ?? [1,1,1]))});
        map('thicknessMap',volume.thicknessTexture);
      }
    }
    await Promise.all(tasks);
    if (params.metalnessMap) params.roughnessMap = params.metalnessMap;
    for (const plugin of this.callbacks) await plugin.extendMaterialParams?.(index,params);
    return new Type(params);
  }
  async dracoGeometry(p,ext) {
    const decoder = this.loader.dracoLoader;
    if (!decoder) {
      requireData(!this.json.extensionsRequired?.includes('KHR_draco_mesh_compression') && Object.keys(ext.attributes).every(k =>
        this.json.accessors[p.attributes[k]]?.bufferView != null),'Set a DRACO loader first');
      return new T.BufferGeometry();
    }
    const buffer = await this.getDependency('bufferView',ext.bufferView), ids = {}, types = {};
    for (const [key,id] of Object.entries(ext.attributes)) {
      const name = attributeName(key); ids[name] = id;
      types[name] = components[this.json.accessors[p.attributes[key]].componentType].ArrayType.name;
    }
    if (decoder.decodeDracoFile) return new Promise((ok,bad) => {
      const result = decoder.decodeDracoFile(buffer.slice(0),ok,ids,types,T.LinearSRGBColorSpace,bad);
      if (result?.then) result.then(v => { if (v) ok(v); },bad);
    });
    return decoder.decodeGeometry(buffer.slice(0),{attributeIDs:ids,attributeTypes:types,useUniqueIDs:true});
  }
  async primitive(p,def) {
    const draco = p.extensions?.KHR_draco_mesh_compression;
    let geometry = draco ? await this.dracoGeometry(p,draco) : new T.BufferGeometry();
    for (const [key,id] of Object.entries(p.attributes)) {
      const name = attributeName(key);
      if (name === '__proto__') continue;
      const a = geometry.attributes[name] ?? await this.getDependency('accessor',id);
      if (draco && this.json.accessors[id].normalized) a.normalized = true;
      geometry.setAttribute(name,rendererAttribute(a,name));
    }
    if (p.indices != null && !geometry.index) geometry.setIndex(await this.getDependency('accessor',p.indices));
    geometry.userData = extras(p);
    geometry.morphAttributes = {}; geometry.morphTargetsRelative = true;
    if (p.targets) for (const semantic of new Set(p.targets.flatMap(target => Object.keys(target)))) {
      const key = attributeName(semantic), base = geometry.attributes[key];
      if (!base) continue;
      const n = key === 'tangent' ? 3 : base.itemSize;
      geometry.morphAttributes[key] = await Promise.all(p.targets.map(async (t,i) => {
        const a = t[semantic] != null ? await this.getDependency('accessor',t[semantic]) : null;
        const delta = new G.Float32BufferAttribute(a ? floatData(a) : base.count*n,n);
        delta.name = def.extras?.targetNames?.[i] ?? String(i); return delta;
      }));
    }
    const mode = p.mode ?? 4;
    if (mode === 5 || mode === 6) geometry = toTrianglesDrawMode(geometry,mode === 5 ? T.TriangleStripDrawMode : T.TriangleFanDrawMode);
    let material = p.material != null ? await this.getDependency('material',p.material) : new T.MeshStandardMaterial({metalness:1,roughness:1});
    const vertexColors = !!geometry.attributes.color;
    if (mode < 4 || vertexColors) {
      // A glTF material can be shared by primitives of different draw modes.
      // Derive a variant rather than mutating the cached material for all uses.
      const Type = mode === 0 ? T.PointsMaterial : mode < 4 ? T.LineBasicMaterial : material.constructor;
      const params = Object.fromEntries(Object.entries(material).filter(([key]) => !key.startsWith('_') && !key.startsWith('is')));
      material = new Type({...params,vertexColors});
      if (p.material != null) this.associations.set(material,{materials:p.material});
    }
    return {geometry,material,mode};
  }
  async loadMesh(i) {
    const mesh = this.json.meshes[i];
    const parts = await Promise.all(mesh.primitives.map(p => this.primitive(p,mesh)));
    const make = (skinned,weights) => {
      const items = parts.map(({geometry,material,mode},j) => {
        const Type = [T.Points,T.LineSegments,LineLoop,T.Line][mode] ?? (skinned ? T.SkinnedMesh : T.Mesh);
        const obj = new Type(geometry,material);
        obj.name = mesh.name ?? `mesh_${i}`; obj.userData = extras(mesh);
        const targets = Object.values(geometry.morphAttributes)[0];
        if (targets) {
          obj.morphTargetInfluences = Array.from(weights ?? mesh.weights ?? targets.map(() => 0));
          obj.morphTargetDictionary = Object.fromEntries(targets.map((a,k) => [a.name || String(k),k]));
        }
        this.associations.set(obj,{meshes:i,primitives:j}); return obj;
      });
      return items.length === 1 ? items[0] : new T.Group().add(...items);
    };
    const result = make(false);
    this.meshInstances ??= new Map(); this.meshInstances.set(i,make); return result;
  }
  loadCamera(i) {
    const def = this.json.cameras[i], p = def.perspective, o = def.orthographic;
    const camera = p ? new T.PerspectiveCamera(p.yfov*180/Math.PI,p.aspectRatio ?? 1,p.znear,p.zfar ?? Infinity) :
      new T.OrthographicCamera(-o.xmag,o.xmag,o.ymag,-o.ymag,o.znear,o.zfar);
    camera.name = def.name ?? ''; camera.userData = extras(def); return camera;
  }
  light(i) {
    const def = this.json.extensions.KHR_lights_punctual.lights[i], color = new T.Color(...(def.color ?? [1,1,1]));
    const {intensity = 1,range = 0,spot = {}} = def;
    let light;
    if (def.type === 'directional') light = new T.DirectionalLight(color,intensity);
    else if (def.type === 'point') light = new T.PointLight(color,intensity,range,2);
    else {
      const outer = spot.outerConeAngle ?? Math.PI/4;
      light = new T.SpotLight(color,intensity,range,outer,1-(spot.innerConeAngle ?? 0)/outer,2);
    }
    light.position.setScalar(0); light.name = def.name ?? ''; light.userData = extras(def);
    if (light.target) { light.target.position.set(0,0,-1); light.add(light.target); }
    return light;
  }
  async loadNode(i) {
    const def = this.json.nodes[i], parts = [], light = def.extensions?.KHR_lights_punctual;
    if (def.mesh != null) {
      let obj = await this.hook('createNodeMesh',i);
      if (!obj) {
        const template = await this.getDependency('mesh',def.mesh);
        obj = this.meshInstances?.get(def.mesh)?.(def.skin != null,def.weights) ?? template.clone();
      }
      parts.push(obj);
    }
    if (def.camera != null) {
      const camera = await this.getDependency('camera',def.camera);
      parts.push(camera._attached ? camera.clone() : camera); camera._attached = true;
    }
    if (light) parts.push(this.light(light.light));
    for (const plugin of this.callbacks) {
      const attachment = await plugin.createNodeAttachment?.(i);
      if (attachment) parts.push(attachment);
    }
    const obj = this.joints.has(i) ? new T.Bone().add(...parts) : parts.length === 1 ? parts[0] : new T.Group().add(...parts);
    obj.name = this.nodeNames[i]; obj.uuid ??= MathUtils.generateUUID();
    obj.userData = {...obj.userData,...extras(def)};
    if (def.name) obj.userData.name = def.name;
    ObjectLoader.applyTransform(obj,{matrix:def.matrix,position:def.translation,quaternion:def.rotation,scale:def.scale});
    let k = 0;
    obj.traverse(child => { if (child !== obj && child.isMesh) child.name = this.createUniqueName(`${obj.name}_${k++}`); });
    this.associations.set(obj,{...this.associations.get(obj),nodes:i});
    return obj;
  }
  async loadSkin(i,nodes) {
    const skin = this.json.skins[i], acc = skin.inverseBindMatrices == null ? null : await this.getDependency('accessor',skin.inverseBindMatrices);
    requireData(!acc || (acc.itemSize === 16 && acc.count >= skin.joints.length),'Invalid inverse bind matrices');
    const bones = await Promise.all(skin.joints.map(j => nodes?.get(j) ?? this.getDependency('node',j)));
    const inverses = bones.map((_,j) => acc ? new T.Matrix4().fromArray(acc.array,j*16) : new T.Matrix4());
    return new T.Skeleton(bones,inverses);
  }
  async loadScene(i) {
    const def = this.json.scenes[i], scene = new T.Group(), nodes = new Map(), binds = [];
    scene.name = def.name ?? ''; scene.userData = extras(def);
    const visit = async id => {
      requireData(!nodes.has(id),'Cyclic or multiply parented glTF node');
      const d = this.json.nodes[id], template = await this.getDependency('node',id);
      const obj = template.parent ? await this.loadNode(id) : template;
      nodes.set(id,obj);
      if (d.skin != null) obj.traverse(child => { if (child.isSkinnedMesh) binds.push([child,d.skin]); });
      for (const child of d.children ?? []) obj.add(await visit(child));
      return obj;
    };
    for (const id of def.nodes ?? []) scene.add(await visit(id));
    scene.updateMatrixWorld();
    const skins = new Map();
    for (const [mesh,id] of binds) {
      if (!skins.has(id)) skins.set(id,await this.loadSkin(id,nodes));
      mesh.bind(skins.get(id),new T.Matrix4());
    }
    return scene;
  }
  async loadAnimation(i) {
    const def = this.json.animations[i], tracks = [];
    for (const {target,sampler} of def.channels) {
      if (target.node == null) continue;
      const {input,output,interpolation = 'LINEAR'} = def.samplers[sampler];
      const [node,times,values] = await Promise.all([this.getDependency('node',target.node),this.getDependency('accessor',input),this.getDependency('accessor',output)]);
      const property = {translation:'position',rotation:'quaternion',scale:'scale',weights:'morphTargetInfluences'}[target.path];
      requireData(property && ['STEP','LINEAR','CUBICSPLINE'].includes(interpolation),'Unsupported glTF animation channel');
      const weights = target.path === 'weights';
      const Type = weights ? NumberKeyframeTrack : target.path === 'rotation' ? QuaternionKeyframeTrack : VectorKeyframeTrack;
      const objects = [];
      if (weights) node.traverse(child => { if (child.morphTargetInfluences) objects.push(child); });
      else objects.push(node);
      for (const obj of objects) {
        const track = new Type(`${obj.name}.${property}`,floatData(times),floatData(values),interpolation === 'STEP' ? T.InterpolateDiscrete : T.InterpolateLinear);
        track.interpolation = interpolation;
        if (interpolation === 'CUBICSPLINE') track.createInterpolant = cubicFactory;
        tracks.push(track);
      }
    }
    return new T.AnimationClip(def.name ?? `animation_${i}`,-1,tracks);
  }
}
export class GLTFLoaderV2 extends Loader {
  dracoLoader = null; ktx2Loader = null; meshoptDecoder = null; pluginCallbacks = [];
  setDRACOLoader(loader) { this.dracoLoader = loader; return this; }
  setKTX2Loader(loader) { this.ktx2Loader = loader; return this; }
  setMeshoptDecoder(decoder) { this.meshoptDecoder = decoder; return this; }
  register(callback) { if (!this.pluginCallbacks.includes(callback)) this.pluginCallbacks.push(callback); return this; }
  unregister(callback) { this.pluginCallbacks = this.pluginCallbacks.filter(cb => cb !== callback); return this; }
  load(url,onLoad,onProgress,onError) {
    const path = this.resourcePath || LoaderUtils.extractUrlBase(this.path+url);
    this._file().load(url,async data => { const gltf = await this.parseAsync(data,path); onLoad?.(gltf); },onProgress,onError);
  }
  parse(data,path,onLoad,onError) {
    return this.parseAsync(data,path).then(onLoad,onError);
  }
  async parseAsync(data,path = this.resourcePath || this.path) {
    return new GLTFParser(this,gltfDocument(data),path).parse();
  }
}
