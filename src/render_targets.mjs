import { Matrix3, Vector2, Vector4 } from './math_ext.mjs';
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
class TextureSource {
  isSource = true; dataReady = true; version = 0;
  constructor(data) { this.data = data; }
  get uuid() {
    const value = uuid();
    Object.defineProperty(this,'uuid',{value,writable:true,enumerable:true,configurable:true});
    return value;
  }
  set uuid(value) {
    Object.defineProperty(this,'uuid',{value,writable:true,enumerable:true,configurable:true});
  }
  set needsUpdate(v) { if (v) this.version++; }
}
export class Texture extends Disposable {
  // The full entry point supplies the serializable Source class after scene initialization.
  static Source = TextureSource;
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
export class CompressedArrayTexture extends withLayers(CompressedTexture) {
  isCompressedArrayTexture = true;
  constructor(mipmaps,width,height,depth = 1,format) { super(mipmaps,width,height,format); this.image.depth = depth; }
}
export class DataArrayTexture extends withLayers(Texture) {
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
// Scene owns the camera and cube texture constructors and re-exports this module.
// Register them after scene initialization rather than importing it back here.
let sceneTypes;
function targetTexture(kind,width,height,depth) {
  if (kind==='3d') return new Data3DTexture(null,width,height,depth);
  if (kind==='array') return new DataArrayTexture(null,width,height,depth);
  if (kind==='cube') {
    const faces = Array.from({length:6},() => ({width,height}));
    return sceneTypes ? new sceneTypes.CubeTexture(faces) : Object.assign(new Texture(faces),{isCubeTexture:true,images:faces});
  }
  return new Texture({width,height});
}
export class RenderTarget extends Disposable {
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
    const copy = this.isWebGLCubeRenderTarget ? new WebGLCubeRenderTarget(width,options) :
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
    const scene = new sceneTypes.Scene(), mapping = texture.mapping;
    scene.background = texture;
    try {
      texture.mapping = 303;
      new CubeCamera(.1,10,this).update(renderer,scene);
    } finally { texture.mapping = mapping; scene.background = null; }
    return this;
  }
}

const directions = [[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]];
export class CubeCamera {
  static register(types) {
    if (sceneTypes) return;
    sceneTypes = types;
    Object.setPrototypeOf(CubeCamera.prototype,types.Object3D.prototype);
  }
  constructor(near,far,renderTarget) {
    if (!sceneTypes) throw new Error('Initialize the scene module before constructing a CubeCamera');
    const node = Reflect.construct(sceneTypes.Object3D,[],new.target);
    Object.assign(node,{isCubeCamera:true,isObject3D:true,near,far,renderTarget,coordinateSystem:null,activeMipmapLevel:0});
    for (let i=0;i<6;i++) {
      const camera = new sceneTypes.PerspectiveCamera(-90,1,near,far);
      camera.layers = node.layers; node.add(camera);
    }
    node.updateCoordinateSystem(); return node;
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

// Passes run synchronously in declaration order, inside one optional renderer frame.
// Omitted clear flags preserve attachments. execute(renderer, pass) owns the draw calls.
export class FrameGraph {
  renderer = null; passes = [];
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
      for (const pass of this.passes) {
        const {target = null,clearColor = false,clearDepth = false,clearStencil = false} = pass;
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
    r?.endFrame?.(); return this;
  }
}
