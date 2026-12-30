import { FrontSide, Vector2 } from './math_ext.mjs';
import { Disposable, Texture, NearestFilter } from './render_resources.mjs';
export { FrontSide, BackSide, DoubleSide } from './math_ext.mjs';

export const NoBlending = 0, NormalBlending = 1, AdditiveBlending = 2, SubtractiveBlending = 3,
  MultiplyBlending = 4, CustomBlending = 5;
export const NeverDepth = 0, AlwaysDepth = 1, LessDepth = 2, LessEqualDepth = 3, GreaterEqualDepth = 5;
export const KeepStencilOp = 7680, ReplaceStencilOp = 7681, ZeroStencilOp = 0,
  EqualStencilOp = 514, NotEqualStencilOp = 517, AlwaysStencilFunc = 519;

// Uniform values are mutable per draw; assets and callbacks remain shared.
function cloneValue(value,uniform = false) {
  if (!value || typeof value !== 'object' || value.isRenderTarget) return value;
  if (value.isTexture) return !uniform ? value : value.isRenderTargetTexture ? null : value.clone();
  if (Array.isArray(value)) return value.map(item => cloneValue(item,uniform));
  if (ArrayBuffer.isView(value)) return value.slice();
  if (value.clone) return value.clone();
  if (Object.getPrototypeOf(value) !== Object.prototype) return value;
  return Object.fromEntries(Object.entries(value).map(([key,item]) => [key,cloneValue(item,uniform)]));
}
const unit = v => Math.max(0,Math.min(1,v));
const linear = v => v<.04045 ? v*.0773993808 : (v*.9478672986+.0521327014)**2.4;
const srgb = v => v<.0031308 ? v*12.92 : 1.055*v**.41666-.055;
export class Color {
  isColor = true;
  constructor(r = 0xffffff,g,b) { this.set(r,g,b); }
  set(r,g,b) {
    if (g!==undefined) return this.setRGB(r,g,b);
    if (r?.isColor) return this.copy(r);
    if (typeof r==='string') {
      const hex = r.replace(/^#/,'');
      r = parseInt(hex.length===3 ? hex.replace(/./g,c => c+c) : hex,16);
    }
    return this.setHex(r);
  }
  setRGB(r,g,b,space) {
    this.r = r; this.g = g; this.b = b;
    return space==='srgb' ? this.convertSRGBToLinear() : this;
  }
  setScalar(s) { return this.setRGB(s,s,s); }
  setHex(hex,space = 'srgb') {
    hex = Math.floor(hex); return this.setRGB(((hex>>16)&255)/255,((hex>>8)&255)/255,(hex&255)/255,space);
  }
  getHex(space = 'srgb') {
    const byte = v => Math.round(unit(space==='srgb' ? srgb(v) : v)*255);
    return (byte(this.r)<<16) | (byte(this.g)<<8) | byte(this.b);
  }
  getHexString(space) { return this.getHex(space).toString(16).padStart(6,'0'); }
  setHSL(h,s,l,space) {
    h = (h%1+1)%1; s = unit(s); l = unit(l);
    const a = s*Math.min(l,1-l);
    const channel = shift => {
      const k = (shift+12*h)%12;
      return l-a*Math.max(-1,Math.min(k-3,9-k,1));
    };
    return this.setRGB(channel(0),channel(8),channel(4),space);
  }
  getHSL(out = {},space) {
    const {r,g,b} = space==='srgb' ? this.clone().convertLinearToSRGB() : this;
    const high = Math.max(r,g,b), low = Math.min(r,g,b), d = high-low, l = (high+low)/2;
    let h = 0;
    if (d) h = high===r ? (g-b)/d+(g<b ? 6 : 0) : high===g ? (b-r)/d+2 : (r-g)/d+4;
    out.h = h/6; out.s = d ? d/(l<=.5 ? high+low : 2-high-low) : 0; out.l = l; return out;
  }
  offsetHSL(h,s,l) { const c = this.getHSL(); return this.setHSL(c.h+h,c.s+s,c.l+l); }
  copy(c) { return this.setRGB(c.r,c.g,c.b); }
  clone() { return new Color(this); }
  equals(c) { return this.r===c.r && this.g===c.g && this.b===c.b; }
  convertLinearToSRGB() { return this.setRGB(srgb(this.r),srgb(this.g),srgb(this.b)); }
  convertSRGBToLinear() { return this.setRGB(linear(this.r),linear(this.g),linear(this.b)); }
  add(c) { return this.setRGB(this.r+c.r,this.g+c.g,this.b+c.b); }
  addScalar(s) { return this.setRGB(this.r+s,this.g+s,this.b+s); }
  sub(c) { return this.setRGB(Math.max(0,this.r-c.r),Math.max(0,this.g-c.g),Math.max(0,this.b-c.b)); }
  multiply(c) { return this.setRGB(this.r*c.r,this.g*c.g,this.b*c.b); }
  multiplyScalar(s) { return this.setRGB(this.r*s,this.g*s,this.b*s); }
  lerp(c,t) { return this.lerpColors(this,c,t); }
  lerpColors(a,b,t) { return this.setRGB(a.r+(b.r-a.r)*t,a.g+(b.g-a.g)*t,a.b+(b.b-a.b)*t); }
  fromArray(a,i = 0) { return this.setRGB(a[i],a[i+1],a[i+2]); }
  toArray(a = [],i = 0) { a[i] = this.r; a[i+1] = this.g; a[i+2] = this.b; return a; }
}

// Both fixed and programmable materials share the same version and lifetime contract.
export class Material extends Disposable {
  isMaterial = true; name = ''; userData = {}; version = 0; stateVersion = -1; bindingRevision = -1; _needsUpdate = false;
  visible = true; depthTest = true; depthWrite = true; colorWrite = true; alphaTest = 0;
  polygonOffset = false; polygonOffsetFactor = 0; polygonOffsetUnits = 0;
  vertexColors = false; premultipliedAlpha = false; fog = true; toneMapped = true; forceSinglePass = false;
  envMapIntensity = 1; lightMapIntensity = 1; bumpScale = 1; wireframe = false;
  map = null; normalMap = null; roughnessMap = null; metalnessMap = null; aoMap = null; emissiveMap = null;
  alphaMap = null; bumpMap = null; displacementMap = null; lightMap = null; envMap = null;
  opacity = 1; transparent = false; side = FrontSide; roughness = 1; metalness = 0; emissiveIntensity = 1;
  clearcoat = 0; clearcoatRoughness = .1; sheen = 0; transmission = 0; rim = 0; normalScale = new Vector2(1,1);
  constructor(params = {}) {
    super(); this.type = new.target.name;
    for (const [key,value] of Object.entries(params)) {
      if (!['uuid','id','version','_listeners','_cleanup','isDisposed'].includes(key)) this[key] = value;
    }
    this.color = new Color(params.color ?? 0xffffff); this.emissive = new Color(params.emissive ?? 0);
  }
  get needsUpdate() { return this._needsUpdate; }
  set needsUpdate(value) { this._needsUpdate = !!value; if (value) { this.isDisposed = false; this.version++; } }
  onBeforeRender() {}
  onBeforeCompile() {}
  customProgramCacheKey() { return ''; }
  clone() { return new this.constructor().copy(this); }
  copy(src) {
    for (const [key,value] of Object.entries(src)) {
      if (!key.startsWith('_') && !['uuid','id','version','isDisposed'].includes(key)) this[key] = cloneValue(value,key==='uniforms');
    }
    return this;
  }
}
export class ShaderMaterial extends Material {
  isShaderMaterial = true; isRawShaderMaterial = false;
  vertexShader = ''; fragmentShader = ''; wgsl = null; uniforms = {}; defines = {}; vertexLayout = null;
  blending = NormalBlending; blendSrc = 204; blendDst = 205; blendEquation = 100;
  depthTest = true; depthWrite = true; depthFunc = LessEqualDepth;
  stencilWrite = false; stencilFunc = AlwaysStencilFunc; stencilRef = 0; stencilMask = 0xff;
  stencilZPass = KeepStencilOp; stencilFail = KeepStencilOp; stencilZFail = KeepStencilOp;
  extraPasses = []; extensions = {}; glslVersion = null; uniformsNeedUpdate = false;
  constructor(params = {}) { super(); Object.assign(this,params); }
}
export class RawShaderMaterial extends ShaderMaterial { isRawShaderMaterial = true; }

function matchesSource(spec,material) {
  const vert = spec.vertexShader ?? spec.vert ?? spec.glsl?.vertex ?? spec.glsl?.[0];
  const frag = spec.fragmentShader ?? spec.frag ?? spec.glsl?.fragment ?? spec.glsl?.[1];
  return (vert !== undefined || frag !== undefined) && (vert === undefined || material.vertexShader === vert) &&
    (frag === undefined || material.fragmentShader === frag);
}
// Preserve all family-specific layout, packing and WGSL generators; never infer a translation from GLSL.
export function simple(spec) {
  return {...spec,match:spec.match ?? (material => matchesSource(spec,material))};
}
export class ShaderFamilyRegistry {
  _families = new Map(); _version = 0;
  static simple = simple;
  simple(spec) { return simple(spec); }
  register(name,spec) {
    if (typeof name === 'object') { spec = name; name = spec.name; }
    if (!name || !spec) throw new TypeError('Expected a named shader family');
    this._families.set(name,{...spec,name}); this._version++; return this;
  }
  unregister(name) {
    if (!this._families.delete(name)) return false;
    this._version++; return true;
  }
  list() { return [...this._families.keys()]; }
  match(material) {
    const named = this._families.get(material.wgsl) ?? this._families.get(material.userData?.shaderFamily);
    if (named) return named;
    for (const spec of this._families.values()) {
      if (material.wgsl && material.wgsl === spec.wgsl) return spec;
      if (spec.match ? spec.match(material) : matchesSource(spec,material)) return spec;
    }
    return null;
  }
}

// The CPU skeleton has no 24/56-node limit. Only this per-draw map and the GPU payload do.
export class CompactSkinPalette {
  constructor(boneMap = new Uint32Array(),maxBones = 24) {
    if (typeof boneMap === 'number') { maxBones = boneMap; boneMap = new Uint32Array(); }
    if (!Number.isInteger(maxBones) || maxBones < 1 || maxBones > 56 || boneMap.length > maxBones) {
      throw new RangeError('Expected a compact palette of at most 56 bones');
    }
    this.maxBones = maxBones;
    this.boneMap = boneMap instanceof Uint32Array ? boneMap : Uint32Array.from(boneMap);
    this.data = new Float32Array(16*maxBones);
  }
  // Accept a contiguous world transform buffer, Matrix4[], or the node array itself.
  update(worldMatrices,boneMap = this.boneMap) {
    if (boneMap.length > this.maxBones) throw new RangeError('Bone map exceeds palette capacity');
    const flat = ArrayBuffer.isView(worldMatrices) || typeof worldMatrices[0] === 'number';
    const length = flat ? Math.floor(worldMatrices.length/16) : worldMatrices.length;
    for (let i = 0; i < boneMap.length; i++) {
      const index = boneMap[i];
      if (!Number.isInteger(index) || index < 0 || index >= length) throw new RangeError(`Missing CPU bone ${index}`);
      const matrix = worldMatrices[index];
      const src = flat ? worldMatrices : (matrix.matrixWorld ?? matrix).elements ?? matrix;
      const start = flat ? 16*index : 0;
      if (src.length < start+16) throw new RangeError(`Incomplete CPU matrix ${index}`);
      for (let k = 0; k < 16; k++) this.data[16*i+k] = src[start+k];
    }
    this.data.fill(0,16*boneMap.length); return this.data;
  }
}

export class InstancedSkinAtlas extends Texture {
  isInstancedSkinAtlas = true; format = 'rgba32float'; _dirty = new Set();
  constructor(maxInstances) {
    if (!Number.isInteger(maxInstances) || maxInstances < 1) throw new RangeError('Expected a positive instance capacity');
    super({width:24*4,height:maxInstances});
    this.generateMipmaps = false; this.minFilter = NearestFilter; this.magFilter = NearestFilter;
    this.data = this.image.data = new Float32Array(this.width*4*maxInstances);
    this._rowVersions = new Float64Array(maxInstances);
  }
  updateRow(instanceIndex,paletteFloats) {
    if (!Number.isInteger(instanceIndex) || instanceIndex < 0 || instanceIndex >= this.height) throw new RangeError('Invalid skin atlas row');
    if (paletteFloats.length !== this.width*4) throw new RangeError('Expected 24 packed skin matrices');
    this.data.set(paletteFloats,instanceIndex*this.width*4); this._dirty.add(instanceIndex);
    this._rowVersions[instanceIndex] = ++this.version; return this;
  }
  // Ranges are in rows, not bytes, floats or texels.
  consumeDirtyRanges(since) {
    // A second renderer may need rows already consumed by the first one.
    if (since !== undefined) {
      this._dirty.clear();
      for (let i=0;i<this.height;i++) if (this._rowVersions[i] > since) this._dirty.add(i);
    }
    const spans = [];
    for (const row of [...this._dirty].sort((a,b) => a-b)) {
      const prev = spans.at(-1);
      if (prev && prev.start+prev.count === row) prev.count++;
      else spans.push({start:row,count:1});
    }
    this._dirty.clear(); return spans;
  }
}
