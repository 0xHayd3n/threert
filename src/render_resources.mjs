import { Matrix3, Vector2, Vector4 } from './math_ext.mjs';
import { webgpuOffscreen } from './webgpu_offscreen.mjs';
import { UnsignedShortType, UnsignedIntType, UnsignedInt248Type } from './three_constants.mjs';

// Concrete formats use GPUTextureFormat spellings; generic depth requests leave precision to the backend.
export const RGBAFormat = 'rgba8unorm', RGBA16FFormat = 'rgba16float', RG16FFormat = 'rg16float', RedFormat = 'r8unorm',
  R16FFormat = 'r16float', RGBA32FFormat = 'rgba32float';
export const UnsignedByteType = 1009, HalfFloatType = 1016, FloatType = 1015;
export const DepthFormat = 'depth', DepthStencilFormat = 'depth-stencil', Depth24PlusFormat = 'depth24plus',
  Depth24PlusStencil8Format = 'depth24plus-stencil8', Depth32FloatFormat = 'depth32float';
export const BC1Format = 'bc1-rgba-unorm', BC2Format = 'bc2-rgba-unorm', BC3Format = 'bc3-rgba-unorm',
  BC4Format = 'bc4-r-unorm', BC5Format = 'bc5-rg-unorm', BC7Format = 'bc7-rgba-unorm',
  ETC2Format = 'etc2-rgba8unorm', ASTC4x4Format = 'astc-4x4-unorm';
export const RepeatWrapping = 1000, ClampToEdgeWrapping = 1001, MirroredRepeatWrapping = 1002,
  NearestFilter = 1003, LinearFilter = 1006, LinearMipmapLinearFilter = 1008;

// Return IEEE-754 binary16 words, not integer casts. Older Node versions lack Float16Array.
export function float32ToFloat16Array(f32) {
  if (!(f32 instanceof Float32Array)) throw new TypeError('Expected Float32Array');
  if (typeof Float16Array !== 'undefined') return new Uint16Array(new Float16Array(f32).buffer);
  const bits = new Uint32Array(f32.buffer,f32.byteOffset,f32.length), out = new Uint16Array(f32.length);
  for (let i=0;i<bits.length;i++) {
    const word = bits[i], sign = (word>>>16)&0x8000, exp = (word>>>23)&255, fraction = word&0x7fffff;
    if (exp>=143) out[i] = sign | (exp===255 && fraction ? 0x7e00 : 0x7c00);
    else if (exp<102) out[i] = sign;
    else {
      // Restore the implicit leading bit for subnormals. Round to nearest, ties to even.
      const shift = 13+Math.max(0,113-exp), mantissa = exp<113 ? fraction|0x800000 : fraction;
      const bias = (1<<(shift-1))-1+((mantissa>>>shift)&1);
      out[i] = sign | ((Math.max(0,exp-112)<<10)+((mantissa+bias)>>>shift));
    }
  }
  return out;
}

let nextId = 0;
function uuid() {
  return globalThis.crypto?.randomUUID?.() ?? 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g,key => {
    const n = Math.floor(Math.random()*16);
    return (key==='x' ? n : (n&3)|8).toString(16);
  });
}
// Object identities and events are shared by scene nodes and GPU resources.
class EventSource {
  constructor() {
    Object.defineProperty(this,'id',{value:nextId++});
  }
  get uuid() {
    const value = uuid();
    Object.defineProperty(this,'uuid',{value,writable:true,enumerable:true,configurable:true});
    return value;
  }
  set uuid(value) {
    Object.defineProperty(this,'uuid',{value,writable:true,enumerable:true,configurable:true});
  }
  addEventListener(type,listener) {
    this._listeners ??= Object.create(null);
    const list = this._listeners[type] ??= [];
    if (!list.includes(listener)) list.push(listener);
  }
  hasEventListener(type,listener) { return this._listeners?.[type]?.includes(listener) ?? false; }
  removeEventListener(type,listener) {
    const list = this._listeners?.[type], i = list?.indexOf(listener);
    if (i>=0) list.splice(i,1);
  }
  dispatchEvent(event) {
    const list = this._listeners?.[event.type];
    if (!list) return;
    event.target = this;
    try { for (const listener of list.slice()) listener.call(this,event); }
    finally { event.target = null; }
  }
}
export class Disposable extends EventSource {
  static EventSource = EventSource;
  isDisposed = false;
  _cleanup = new Set();
  // Register one callback per cache entry. Untagged legacy callbacks still run on full disposal.
  onDispose(renderer,release) {
    if (!renderer || typeof release !== 'function') throw new TypeError('Expected a renderer and cleanup callback');
    if (this.isDisposed) release();
    else { release.renderer = renderer; this._cleanup.add(release); }
    return this;
  }
  dispose() {
    this.isDisposed = true;
    const releases = [...this._cleanup];
    this._cleanup.clear();
    try { for (const release of releases) release(); }
    finally { this.dispatchEvent({type:'dispose'}); }
  }
}
function imageJSON(image) {
  if (image?.isDataTexture) image = image.image;
  if (image?.data && ArrayBuffer.isView(image.data)) return {
    data:Array.from(image.data), width:image.width, height:image.height, type:image.data.constructor.name
  };
  return image?.toDataURL?.() ?? image?.src ?? image ?? '';
}
class Source {
  isSource = true; dataReady = true; version = 0;
  constructor(data = null) { this.data = data; }
  get uuid() {
    const value = uuid();
    Object.defineProperty(this,'uuid',{value,writable:true,enumerable:true,configurable:true});
    return value;
  }
  set uuid(value) {
    Object.defineProperty(this,'uuid',{value,writable:true,enumerable:true,configurable:true});
  }
  set needsUpdate(v) { if (v) this.version++; }
  toJSON(meta) {
    const images = meta && typeof meta === 'object' ? (meta.images ??= {}) : null;
    if (images?.[this.uuid]) return images[this.uuid];
    const result = {uuid:this.uuid,url:Array.isArray(this.data) ? this.data.map(imageJSON) : imageJSON(this.data)};
    if (images) images[this.uuid] = result;
    return result;
  }
}
export class Texture extends Disposable {
  static Source = Source;
  static _staticTexRev = 1;
  static _anySamplerVersion = 1;
  isTexture = true; version = 0; _needsUpdate = false; _isDynamicTex = false; updateRanges = [];
  name = ''; userData = {}; mipmaps = []; mapping = 300; channel = 0; onUpdate = null;
  offset = new Vector2(); center = new Vector2(); rotation = 0; matrix = new Matrix3(); matrixAutoUpdate = true;
  colorSpace = ''; flipY = true; unpackAlignment = 4; premultiplyAlpha = false;
  repeat = new Vector2(1,1);
  _samplerVersion = 0; _anisotropy = 1; _generateMipmaps = true;
  _wrapS = ClampToEdgeWrapping; _wrapT = ClampToEdgeWrapping; _wrapR = undefined;
  _magFilter = LinearFilter; _minFilter = LinearMipmapLinearFilter;
  constructor(image = null,format = RGBAFormat,type) { super(); this.source = new Texture.Source(image); this.format = format; this.type = type; }
  get anisotropy() { return this._anisotropy; }
  set anisotropy(v) { if (this._anisotropy !== v) { this._anisotropy = v; this._samplerVersion++; Texture._anySamplerVersion++; } }
  get generateMipmaps() { return this._generateMipmaps; }
  set generateMipmaps(v) { if (this._generateMipmaps !== v) { this._generateMipmaps = v; this._samplerVersion++; Texture._anySamplerVersion++; } }
  get wrapS() { return this._wrapS; }
  set wrapS(v) { if (this._wrapS !== v) { this._wrapS = v; this._samplerVersion++; Texture._anySamplerVersion++; } }
  get wrapT() { return this._wrapT; }
  set wrapT(v) { if (this._wrapT !== v) { this._wrapT = v; this._samplerVersion++; Texture._anySamplerVersion++; } }
  get wrapR() { return this._wrapR; }
  set wrapR(v) { if (this._wrapR !== v) { this._wrapR = v; this._samplerVersion++; Texture._anySamplerVersion++; } }
  get magFilter() { return this._magFilter; }
  set magFilter(v) { if (this._magFilter !== v) { this._magFilter = v; this._samplerVersion++; Texture._anySamplerVersion++; } }
  get minFilter() { return this._minFilter; }
  set minFilter(v) { if (this._minFilter !== v) { this._minFilter = v; this._samplerVersion++; Texture._anySamplerVersion++; } }
  get image() { return this.source.data; }
  set image(image) {
    if (this.source.data !== image && !this._isDynamicTex) Texture._staticTexRev++;
    this.source.data = image;
  }
  updateMatrix() {
    this.matrix.setUvTransform(this.offset.x,this.offset.y,this.repeat.x,this.repeat.y,this.rotation,this.center.x,this.center.y);
  }
  copy(src) {
    for (const key of ['name','source','mapping','channel','wrapS','wrapT','wrapR','magFilter','minFilter','anisotropy',
      'format','internalFormat','_type','rotation','matrixAutoUpdate','generateMipmaps','premultiplyAlpha','flipY',
      'unpackAlignment','colorSpace','compareFunction']) this[key] = src[key];
    for (const key of ['offset','repeat','center','matrix']) this[key].copy(src[key]);
    this.mipmaps = src.mipmaps.slice(); this.userData = JSON.parse(JSON.stringify(src.userData));
    this.needsUpdate = true; return this;
  }
  clone() { return new this.constructor().copy(this); }
  // Infer at upload time too: callers often assign format and image after construction.
  get type() {
    if (this._type != null) return this._type;
    if (this.format===RGBA16FFormat || this.format===RG16FFormat || this.format===R16FFormat) return HalfFloatType;
    if (this.format===RGBA32FFormat || this.image?.data instanceof Float32Array) return FloatType;
    return this.image?.data instanceof Uint16Array ? HalfFloatType : UnsignedByteType;
  }
  set type(value) { this._type = value; }
  get width() { return this.image?.width; }
  get height() { return this.image?.height; }
  get depth() { return this.image?.depth; }
  get needsUpdate() { return this._needsUpdate; }
  set needsUpdate(v) {
    this._needsUpdate = !!v;
    if (v) {
      this.isDisposed = false; this.version++; this.source.needsUpdate = true;
      if (!this._isDynamicTex) {
        if (this.version >= 3) this._isDynamicTex = true;
        Texture._staticTexRev++;
      }
    }
  }
  dispose() { super.dispose(); Texture._staticTexRev++; }
  addUpdateRange(start,count) { this.updateRanges.push({start,count}); return this; }
  clearUpdateRanges() { this.updateRanges.length = 0; return this; }
}
export class DepthTexture extends Texture {
  isDepthTexture = true;
  constructor(width = 1,height = 1,type,mapping = 300,wrapS = ClampToEdgeWrapping,wrapT = ClampToEdgeWrapping,
    magFilter = NearestFilter,minFilter = NearestFilter,anisotropy = 1,format = DepthFormat) {
    const types = [UnsignedShortType,UnsignedIntType,UnsignedInt248Type,FloatType];
    if (type!=null && !types.includes(type)) { format = type; type = undefined; }
    if (format===1026) format = DepthFormat;
    if (format===1027) format = DepthStencilFormat;
    type ??= format===DepthStencilFormat || format===Depth24PlusStencil8Format ? UnsignedInt248Type :
      format===Depth32FloatFormat ? FloatType : UnsignedIntType;
    super({width,height},format,type);
    this.generateMipmaps = false;
    Object.assign(this,{mapping,wrapS,wrapT,magFilter,minFilter,anisotropy,flipY:false,compareFunction:null});
  }
  copy(src) {
    super.copy(src);
    // Depth attachments resize independently even when their parent targets were cloned.
    this.source = new Texture.Source({...src.image}); return this;
  }
}
export class CompressedTexture extends Texture {
  isCompressedTexture = true;
  constructor(mipmaps = [],width = 1,height = 1,format = BC1Format) {
    super({width,height}); this.mipmaps = mipmaps; this.format = format;
    this.generateMipmaps = false;
    if (mipmaps.length < 2) this.minFilter = LinearFilter;
  }
}
const withLayers = Base => class extends Base {
  layerUpdates = new Set();
  addLayerUpdate(layer) {
    if (!Number.isInteger(layer) || layer < 0 || layer >= this.depth) throw new RangeError('Invalid array texture layer');
    this.layerUpdates.add(layer);
    if (!this._isDynamicTex) Texture._staticTexRev++;
    return this;
  }
  clearLayerUpdates() { this.layerUpdates.clear(); return this; }
};
const LayeredCompressedTexture = /* @__PURE__ */ withLayers(CompressedTexture);
const LayeredTexture = /* @__PURE__ */ withLayers(Texture);
export class CompressedArrayTexture extends LayeredCompressedTexture {
  isCompressedArrayTexture = true;
  constructor(mipmaps,width,height,depth = 1,format) { super(mipmaps,width,height,format); this.image.depth = depth; }
}
export class DataArrayTexture extends LayeredTexture {
  isDataArrayTexture = true;
  constructor(data = null,width = 1,height = 1,depth = 1,format = RGBAFormat,type) {
    super({data,width,height,depth},format,type);
    this.generateMipmaps = false; this.minFilter = NearestFilter; this.magFilter = NearestFilter;
  }
  get data() { return this.image.data; }
  set data(data) { this.image.data = data; }
}
export class Data3DTexture extends Texture {
  isData3DTexture = true; unpackAlignment = 1;
  constructor(data = null,width = 1,height = 1,depth = 1,format = RGBAFormat,type) {
    super({data,width,height,depth},format,type);
    this.generateMipmaps = false; this.minFilter = LinearFilter; this.magFilter = LinearFilter;
    this.wrapS = RepeatWrapping; this.wrapT = RepeatWrapping; this.wrapR = RepeatWrapping;
  }
  get data() { return this.image.data; }
  set data(data) { this.image.data = data; }
  clone() {
    const copy = new Data3DTexture(this.data?.slice() ?? null,this.width,this.height,this.depth,this.format,this._type);
    copy.repeat.copy(this.repeat);
    for (const key of ['wrapS','wrapT','wrapR','minFilter','magFilter','generateMipmaps','unpackAlignment']) copy[key] = this[key];
    return copy;
  }
}
export class CanvasTexture extends Texture {
  isCanvasTexture = true;
  constructor(image) { super(image); this.needsUpdate = true; }
}

function resize(texture,width,height,depth) {
  if (!texture) return;
  if (texture.isCubeTexture) {
    for (const face of texture.image) Object.assign(face,{width,height});
  } else {
    if (texture.width===width && texture.height===height && texture.depth===depth) return;
    Object.assign(texture.image,{width,height});
    if (depth!==undefined) texture.image.depth = depth;
  }
  texture.needsUpdate = true;
}
export class CubeTexture extends Texture {
  isCubeTexture = true; flipY = false; mapping = 301;
  constructor(images = []) { super(images); }
  get images() { return this.image; }
  set images(images) { this.image = images; }
}
function targetTexture(kind,width,height,depth) {
  if (kind==='3d') return new Data3DTexture(null,width,height,depth);
  if (kind==='array') return new DataArrayTexture(null,width,height,depth);
  if (kind==='cube') {
    const faces = Array.from({length:6},() => ({width,height}));
    return new CubeTexture(faces);
  }
  return new Texture({width,height});
}
export class RenderTarget extends Disposable {
  _webgpuOffscreen(context) { return webgpuOffscreen(context); }
  isRenderTarget = true; version = 0;
  get texture() { return this.textures[0]; }
  set texture(value) { this.textures[0] = value; }
  get samples() { return this._samples; }
  set samples(value) { this._samples = value===0 ? 1 : value; }
  set needsUpdate(v) {
    if (!v) return;
    this.isDisposed = false; this.version++;
    for (const t of this.textures) t.needsUpdate = true;
    if (this.ownsDepthTexture && this.depthTexture) this.depthTexture.needsUpdate = true;
  }
  constructor(width = 1,height = 1,options = {}) {
    super();
    if (typeof width === 'object') { options = width; ({width = 1,height = 1} = options); }
    const {format = RGBAFormat,formats = null,samples = 1,depthBuffer = true,stencilBuffer = false,depthTexture = null,
      mipmaps = options.generateMipmaps ?? false,ownsDepthTexture = true,count = 1,depth = 1,kind} = options;
    if (!Number.isInteger(count) || count<0 || count>4 || (count===0 && !depthBuffer && !stencilBuffer && !depthTexture)) {
      throw new RangeError('Expected 1–4 color attachments (or 0 for depth-only targets)');
    }
    Object.assign(this,{width,height,depth,count,format,formats:formats ? [...formats] : null,samples,depthBuffer,stencilBuffer,depthTexture,mipmaps,ownsDepthTexture});
    this.viewport = new Vector4(0,0,width,height); this.scissor = this.viewport.clone(); this.scissorTest = false;
    this.resolveDepthBuffer = options.resolveDepthBuffer ?? true; this.resolveStencilBuffer = options.resolveStencilBuffer ?? true;
    this.textures = Array.from({length:count},(_,i) => Object.assign(targetTexture(kind,width,height,depth),{
      format:formats?.[i] ?? format,type:options.type,isRenderTargetTexture:true,generateMipmaps:mipmaps,flipY:false,colorSpace:options.colorSpace ?? '',
      minFilter:options.minFilter ?? (mipmaps ? LinearMipmapLinearFilter : LinearFilter),magFilter:options.magFilter ?? LinearFilter}));
    this.isWebGLMultipleRenderTargets = count>1 || !!options.multiple;
    resize(depthTexture,width,height,kind==='array' ? depth : undefined);
  }
  setSize(width,height,depth = this.depth) {
    this.viewport.set(0,0,width,height); this.scissor.copy(this.viewport);
    if (this.isDisposed) this.needsUpdate = true;
    if (this.width===width && this.height===height && this.depth===depth) return this;
    Object.assign(this,{width,height,depth}); this.version++;
    for (const t of this.textures) resize(t,width,height,t.isDataArrayTexture || t.isData3DTexture ? depth : undefined);
    resize(this.depthTexture,width,height,this.isWebGLArrayRenderTarget ? depth : undefined); return this;
  }
  clone() {
    const {width,height,depth,count,format,formats,samples,depthBuffer,stencilBuffer,depthTexture,mipmaps,textures:[t]} = this;
    const options = {count,format,formats,samples,depthBuffer,stencilBuffer,mipmaps,type:t?.type,colorSpace:t?.colorSpace,
      resolveDepthBuffer:this.resolveDepthBuffer,resolveStencilBuffer:this.resolveStencilBuffer,
      minFilter:t?.minFilter,magFilter:t?.magFilter,depthTexture:depthTexture?.clone()};
    const copy = this.isWebGLCubeRenderTarget ? new this.constructor(width,options) :
      this.isWebGL3DRenderTarget || this.isWebGLArrayRenderTarget ? new this.constructor(width,height,depth,options) :
      this instanceof WebGLMultipleRenderTargets ? new WebGLMultipleRenderTargets(width,height,count,options) :
      new this.constructor(width,height,options);
    copy.viewport.copy(this.viewport); copy.scissor.copy(this.scissor); copy.scissorTest = this.scissorTest;
    return copy;
  }
  dispose() {
    super.dispose(); for (const t of this.textures) t.dispose();
    // A pass borrowing another pass's depth attachment sets ownsDepthTexture:false.
    if (this.ownsDepthTexture) this.depthTexture?.dispose();
  }
}
// Three-compatible targets borrow depth attachments supplied by the caller.
export class WebGLRenderTarget extends RenderTarget {
  isWebGLRenderTarget = true;
  constructor(width,height,options = {}) {
    super(width,height,options);
    this.ownsDepthTexture = (typeof width === 'object' ? width : options).ownsDepthTexture ?? false;
  }
}

export class WebGLMultipleRenderTargets extends RenderTarget {
  // Only the legacy MRT constructor exposes an array via .texture.
  get texture() { return this.textures; }
  set texture(value) { this.textures = value; }
  constructor(width,height,count = 1,options = {}) { super(width,height,{...options,count,multiple:true}); }
}
export class WebGL3DRenderTarget extends RenderTarget {
  isWebGL3DRenderTarget = true;
  constructor(width,height,depth,options = {}) { super(width,height,{...options,depth,kind:'3d'}); }
}
export class WebGLArrayRenderTarget extends RenderTarget {
  isWebGLArrayRenderTarget = true;
  constructor(width,height,depth,options = {}) { super(width,height,{...options,depth,kind:'array'}); }
}

export class PingPongTarget extends Disposable {
  constructor(width,height,options) {
    super();
    this.read = width?.isRenderTarget ? width : new RenderTarget(width,height,options);
    this.write = this.read.clone();
  }
  swap() { [this.read,this.write] = [this.write,this.read]; return this; }
  setSize(w,h) { this.read.setSize(w,h); this.write.setSize(w,h); return this; }
  dispose() { super.dispose(); this.read.dispose(); this.write.dispose(); }
}

// Explicit inputs/outputs are resource names (one producer per output). Passes
// without dependencies retain declaration order. A string target is resolved
// only if declared here, preserving opaque target handles used by custom renderers.
export class FrameGraph {
  renderer = null; passes = [];
  #descriptors = new Map();
  #pool = new Map();
  #targets = new Map();
  declareTarget(name, descriptor = {}) {
    if (typeof name !== 'string' || !name) throw new TypeError('Expected a target name');
    const {width = 1,height = 1,format = RGBAFormat,samples = 1,depth = true,depthBuffer = depth} = descriptor;
    if (![width,height].every(n => Number.isInteger(n) && n > 0) || ![0,1,4].includes(samples) || typeof depthBuffer !== 'boolean') {
      throw new RangeError(`Invalid target descriptor: ${name}`);
    }
    // Here depth means a depth attachment, not RenderTarget's array layer count.
    const options = {width,height,format,samples:samples || 1,depthBuffer};
    const key = JSON.stringify(options);
    if (this.#targets.has(name) && this.#descriptors.get(name)?.key !== key) throw new Error(`Target already in use: ${name}`);
    this.#descriptors.set(name,{options,key}); return this;
  }
  #acquire(name,first,last) {
    const desc = this.#descriptors.get(name);
    if (!desc) throw new Error(`Undeclared target: ${name}`);
    let bucket = this.#pool.get(desc.key);
    if (!bucket) this.#pool.set(desc.key,bucket = []);
    let slot = bucket.find(s => s.last < first && !s.target.isDisposed);
    if (!slot) {
      slot = {target:new RenderTarget(desc.options)}; bucket.push(slot);
    }
    slot.last = last;
    this.#targets.set(name,slot.target); return slot.target;
  }
  getTarget(name) {
    // An early lookup can escape into a pass closure. Pin it until endFrame
    // rather than guessing the lifetime of an untracked reference.
    return this.#targets.get(name) ?? this.#acquire(name,0,Infinity);
  }
  #schedule() {
    const writers = new Map(), passes = this.passes;
    if (!this.#descriptors.size && !passes.some(p => p.inputs || p.outputs)) return passes;
    for (const [index,pass] of passes.entries()) {
      for (const list of [pass.inputs,pass.outputs]) if (list != null && (!Array.isArray(list) || list.some(n => typeof n !== 'string' || !n))) {
        throw new TypeError('Expected inputs/outputs to be arrays of resource names');
      }
      for (const name of pass.outputs ?? []) {
        if (writers.has(name)) throw new Error(`Multiple producers for ${name}`);
        writers.set(name,index);
      }
    }
    // Track pass occurrences, not identities: a legacy pass can be reused.
    const state = new Uint8Array(passes.length), order = [];
    const visit = index => {
      if (state[index] === 2) return;
      if (state[index] === 1) throw new Error('FrameGraph dependency cycle');
      state[index] = 1;
      for (const name of passes[index].inputs ?? []) {
        const producer = writers.get(name);
        if (producer !== undefined) visit(producer);
        else if (!this.#descriptors.has(name)) throw new Error(`Missing producer for ${name}`);
      }
      state[index] = 2; order.push(passes[index]);
    };
    for (let i=0;i<passes.length;i++) visit(i);
    // Interval endpoints are inclusive: a pass must never sample its own
    // output through an alias. Map iteration visits resources by first use.
    const ranges = new Map();
    order.forEach((pass,index) => {
      for (const name of [pass.target,...(pass.inputs ?? []),...(pass.outputs ?? [])]) {
        if (!this.#descriptors.has(name) || this.#targets.has(name)) continue;
        const range = ranges.get(name);
        if (range) range.last = index; else ranges.set(name,{first:index,last:index});
      }
    });
    for (const [name,{first,last}] of ranges) this.#acquire(name,first,last);
    return order;
  }
  beginFrame(renderer) {
    if (this.renderer) throw new Error('Frame already active');
    renderer.beginFrame?.(); this.renderer = renderer; return this;
  }
  addPass(pass) {
    if (!this.renderer) throw new Error('Call beginFrame first');
    if (typeof pass.execute !== 'function') throw new TypeError('Expected pass.execute');
    this.passes.push(pass); return this;
  }
  run() {
    const r = this.renderer;
    if (!r) throw new Error('Call beginFrame first');
    const previous = r.getRenderTarget?.() ?? null, autoClear = r.autoClear;
    const face = r.getActiveCubeFace?.() ?? 0, level = r.getActiveMipmapLevel?.() ?? 0;
    try {
      if (autoClear !== undefined) r.autoClear = false;
      for (const pass of this.#schedule()) {
        const {clearColor = false,clearDepth = false,clearStencil = false} = pass;
        const target = this.#targets.get(pass.target) ?? pass.target ?? null;
        if (target && !r.setRenderTarget) throw new Error('Renderer does not support render targets');
        r.setRenderTarget?.(target);
        if (clearColor !== false || clearDepth !== false || clearStencil !== false) {
          if (typeof clearColor !== 'boolean') r.setClearColor?.(clearColor);
          if (typeof clearDepth === 'number') r.setClearDepth?.(clearDepth);
          if (typeof clearStencil === 'number') r.setClearStencil?.(clearStencil);
          r.clear(clearColor !== false,clearDepth !== false,clearStencil !== false);
        }
        pass.execute(r,pass);
      }
    } finally {
      if (autoClear !== undefined) r.autoClear = autoClear;
      r.setRenderTarget?.(previous,face,level);
    }
    return this;
  }
  endFrame() {
    const r = this.renderer; this.renderer = null; this.passes.length = 0;
    try { r?.endFrame?.(); }
    finally {
      this.#targets.clear();
      // Retire stale sizes and excess capacity only after submission.
      for (const [key,bucket] of this.#pool) {
        let count = 0;
        for (const slot of bucket) {
          if (slot.last < 0 || slot.target.isDisposed) { slot.target.dispose(); continue; }
          slot.last = -1; bucket[count++] = slot;
        }
        bucket.length = count;
        if (!count) this.#pool.delete(key);
      }
    }
    return this;
  }
  dispose() {
    try { if (this.renderer) this.endFrame(); }
    finally {
      for (const bucket of this.#pool.values()) for (const slot of bucket) slot.target.dispose();
      this.#pool.clear(); this.#targets.clear(); this.#descriptors.clear();
    }
  }
}
