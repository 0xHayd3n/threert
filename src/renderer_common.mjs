import { DataTexture, Vector2, Vector3, Vector4, Matrix4, Color, ShaderFamilyRegistry, CubeCamera, Object3D, PerspectiveCamera, Scene, CubeTexture } from './scene.impl.mjs';
import { WebXRManager } from './three_xr.mjs';

CubeCamera.register({Object3D,PerspectiveCamera,Scene,CubeTexture});

export function createRendererInfo() {
  const render = {frame:0,calls:0,triangles:0,points:0,lines:0};
  return {render,memory:{geometries:0,textures:0,buffers:0},programs:[],autoReset:true,
    // The backend advances frame once per presentation, not once per scene/pass.
    reset() { render.calls = render.triangles = render.points = render.lines = 0; }};
}
export function createCapabilities(backend,overrides = {}) {
  const isWebGPU = backend === 'webgpu', isWebGL2 = backend === 'webgl2';
  // Conservative baseline; the device/context supplies its limits and enabled extensions.
  return {backend,isWebGPU,isWebGL2,compressedTextures:[],floatTextures:isWebGPU || isWebGL2,
    maxTextureSize:isWebGPU ? 8192 : 2048,maxArrayLayers:256,maxAnisotropy:1,timestampQuery:false,
    offscreenCanvas:typeof OffscreenCanvas !== 'undefined',...overrides};
}
export function normalizeCanvasOptions(opts = {}) {
  const {canvas,alpha = false,premultipliedAlpha = true,preserveDrawingBuffer = false} = opts;
  const offscreenCanvas = typeof OffscreenCanvas !== 'undefined' && canvas instanceof OffscreenCanvas;
  return {...opts,alpha,premultipliedAlpha,preserveDrawingBuffer,offscreenCanvas};
}

export const MAX_LIGHTS = 8, MAX_FACES = 6*MAX_LIGHTS, SHADOW_SIZE = 2048;
const LIGHT_FLOATS = 28, PROBE = 44+LIGHT_FLOATS*MAX_LIGHTS, ATLAS = PROBE+36, MATRICES = ATLAS+4;
export const FRAME_FLOATS = MATRICES+16*MAX_FACES, OBJECT_FLOATS = 132;
// 12 fragment maps + shadow, prefiltered or custom cube, BRDF LUT and scene copy
// fit the 16-texture baseline. Displacement and morphs are vertex-stage only.
export const mapNames = ['map','normalMap','ormMap','emissiveMap','roughnessMap','metalnessMap','aoMap',
  'alphaMap','bumpMap','lightMap','envMap','aux','displacementMap'];
const live = texture => texture && !texture.isDisposed;
const auxiliary = m => m.isMeshToonMaterial ? m.gradientMap : m.isMeshMatcapMaterial ? m.matcap : m.specularMap;
const white = new DataTexture(new Uint8Array([255,255,255,255]),1,1);
const flat = new DataTexture(new Uint8Array([128,128,255,255]),1,1);
export function mapsFor(m) {
  return mapNames.map((key,i) => {
    const texture = key==='aux' ? auxiliary(m) : m[key];
    return live(texture) && !texture.isCubeTexture ? texture : i===1 ? flat : white;
  });
}
export function toneIndex(tone) { return { linear: 0, aces: 1, agx: 2, reinhard: 3, cineon: 4, none: 5 }[tone] ?? 1; }

// Precompute a nine-point equal-area Vogel disk once. Both shaders use the same kernel.
export const vogelDisk = Array.from({length:9},(_,i) => {
  const angle = i*Math.PI*(3-Math.sqrt(5)), r = 2.1*Math.sqrt((i+.5)/9);
  return [(r*Math.cos(angle)).toFixed(6),(r*Math.sin(angle)).toFixed(6)];
});
export class GpuMedian {
  samples = [];
  ms = null;
  push(ns) {
    if (!(ns > 0)) return;
    this.samples.push(ns/1e6);
    if (this.samples.length > 31) this.samples.shift();
    const sorted = this.samples.slice().sort((a,b) => a-b), i = sorted.length >> 1;
    this.ms = (sorted[i]+sorted[(sorted.length-1)>>1])*.5;
  }
}
export const composerKeys = ['shadows','pmrem','ssao','bloom','fxaa','bloomStrength','bloomThreshold','toneMapping','exposure'];
export class RendererSettings {
  isDisposed = false;
  isContextLost = false;
  _lost = new Set();
  _restored = new Set();
  constructor(options = {}) {
    this.pixelRatio = options.dpr ?? 1;
    const opts = normalizeCanvasOptions(options);
    this.alpha = opts.alpha; this.isOffscreen = opts.offscreenCanvas;
    this.autoClear = options.autoClear ?? true;
    this.outputColorSpace = options.outputColorSpace ?? 'srgb';
    this.clippingPlanes = options.clippingPlanes ?? [];
    this.localClippingEnabled = options.localClippingEnabled ?? false;
    this._clear = {color:null,alpha:this.alpha ? 0 : 1,depth:1,stencil:0};
    this._viewport = new Vector4(0,0,options.width ?? 300,options.height ?? 150);
    this._scissor = new Vector4(0,0,options.width ?? 300,options.height ?? 150);
    this._scissorTest = false;
    this.shaderFamilies = new ShaderFamilyRegistry();
    this.xr = new WebXRManager(this);
    const query = new URLSearchParams(globalThis.location?.search);
    const toggle = (key,defaultValue) => options[key] ?? (query.has(key) ? query.get(key) !== '0' : defaultValue);
    this.shadowMap = {enabled:toggle('shadows',true),type:options.shadowMapType ?? 1,autoUpdate:true,needsUpdate:false,...options.shadowMap};
    this.pmrem = toggle('pmrem',true); this.ssao = toggle('ssao',true); this.bloom = toggle('bloom',true);
    this.fxaa = toggle('fxaa',options.antialias === false);
    this.bloomStrength = options.bloomStrength ?? .45; this.bloomThreshold = options.bloomThreshold ?? 1;
    this.toneMapping = options.toneMapping ?? query.get('tonemap') ?? 'aces';
    this.toneMappingExposure = options.exposure ?? 1;
    this.stats = { gpuTimingSupported:false, gpuMs:null };
    this.info = createRendererInfo();
    this.composer = {};
    for (const key of composerKeys) Object.defineProperty(this.composer,key,{
      enumerable:true, get:() => this[key], set:value => { this[key] = value; }
    });
    this.setComposerOptions(options.composer ?? {});
  }
  _subscribe(list,cb) {
    if (typeof cb !== 'function') throw new TypeError('Expected a context callback');
    if (!this.isDisposed) list.add(cb);
    return () => list.delete(cb);
  }
  onContextLost(cb) { return this._subscribe(this._lost,cb); }
  onContextRestored(cb) { return this._subscribe(this._restored,cb); }
  _contextChanged(lost,event) {
    if (this.isDisposed || this.isContextLost === lost) return;
    this.isContextLost = lost;
    for (const cb of lost ? this._lost : this._restored) {
      try { cb(event); } catch (error) { console.error(error); }
    }
  }
  setPixelRatio(ratio) {
    if (this.isDisposed) return;
    if (!(Number.isFinite(ratio) && ratio > 0)) throw new RangeError('Expected a positive pixel ratio');
    const w = this.width ?? this.domElement.width/this.pixelRatio, h = this.height ?? this.domElement.height/this.pixelRatio;
    this.pixelRatio = ratio;
    this.setSize(w,h,false);
  }
  setSize(width,height,style = true) {
    if (this.isDisposed) return;
    if (![width,height].every(n => Number.isFinite(n) && n >= 0)) throw new RangeError('Invalid renderer dimensions');
    this.width = width; this.height = height;
    const c = this.domElement, w = Math.max(1,Math.floor(width*this.pixelRatio)), h = Math.max(1,Math.floor(height*this.pixelRatio));
    if (c.width !== w || c.height !== h) {
      this._releaseTargets?.();
      c.width = w; c.height = h;
    }
    if (style && !this.isOffscreen && c.style) Object.assign(c.style,{width:width+'px',height:height+'px'});
  }
  _startFrame() {
    if (this.info.autoReset) this.info.reset();
    this.info.render.frame++;
  }
  beginFrame() {
    if (this._inFrame) throw new Error('Frame already active');
    this._startFrame(); this._inFrame = true; return this;
  }
  endFrame() {
    if (!this._inFrame) throw new Error('No active frame');
    this._inFrame = false; return this;
  }
  _record(stats) {
    const r = this.info.render;
    r.calls += stats.drawCalls; r.triangles += stats.triangles;
    r.lines += stats.lines || 0; r.points += stats.points || 0;
    return this.stats = stats;
  }
  get coordinateSystem() { return this.backend==='webgpu' ? 2001 : 2000; }
  setRenderTarget(target = null,activeCubeFace = 0,activeMipmapLevel = 0) {
    if (target) {
      if (!target.isRenderTarget || target.isDisposed || ![1,4].includes(target.samples)) throw new Error('Invalid render target');
      checkLayer(target,activeCubeFace,activeMipmapLevel);
    }
    this._target = target; this._face = activeCubeFace; this._mip = activeMipmapLevel; return this;
  }
  getActiveCubeFace() { return this._face ?? 0; }
  getActiveMipmapLevel() { return this._mip ?? 0; }
  getRenderTarget() { return this._target ?? null; }
  setClearColor(color,alpha = 1) {
    const rgba = Array.isArray(color) || ArrayBuffer.isView(color) ? Array.from(color) : new Color(color).toArray();
    this._clear.color = rgba.slice(0,3); this._clear.alpha = rgba[3] ?? alpha; return this;
  }
  getClearColor(target = new Color()) {
    const c = this._clear.color ?? [0,0,0]; return target.setRGB(c[0],c[1],c[2]);
  }
  getClearAlpha() { return this._clear.alpha; }
  setClearAlpha(alpha) { this._clear.alpha = alpha; return this; }
  setClearDepth(value) { this._clear.depth = value; return this; }
  setClearStencil(value) { this._clear.stencil = value; return this; }
  clearColor() { return this.clear(true,false,false); }
  clearDepth() { return this.clear(false,true,false); }
  clearStencil() { return this.clear(false,false,true); }
  getPixelRatio() { return this.pixelRatio; }
  getSize(target = new Vector2()) {
    const c = this.domElement;
    return target.set(this.width ?? (c ? c.width/this.pixelRatio : 0), this.height ?? (c ? c.height/this.pixelRatio : 0));
  }
  getDrawingBufferSize(target = new Vector2()) {
    const c = this.domElement; return target.set(c?.width ?? 0, c?.height ?? 0);
  }
  setViewport(x,y,width,height) {
    if (x && typeof x === 'object') this._viewport.copy(x);
    else this._viewport.set(x,y,width,height);
    return this;
  }
  getViewport(target = new Vector4()) { return target.copy(this._viewport); }
  setScissor(x,y,width,height) {
    if (x && typeof x === 'object') this._scissor.copy(x);
    else this._scissor.set(x,y,width,height);
    return this;
  }
  getScissor(target = new Vector4()) { return target.copy(this._scissor); }
  setScissorTest(enable) { this._scissorTest = !!enable; return this; }
  getScissorTest() { return this._scissorTest; }
  setAnimationLoop(callback) { this.xr.setAnimationLoop(callback); return this; }
  registerShaderFamily(...args) { this.shaderFamilies.register(...args); return this; }
  compile(scene,camera) {
    scene?.updateMatrixWorld?.(); camera?.updateMatrixWorld?.();
    if (scene && camera) collectScene(scene,camera,this);
    return new Set();
  }
  async compileAsync(scene,camera) { return this.compile(scene,camera); }
  _rgba(background) { return [...(background ?? this._clear.color ?? [0,0,0]),this._clear.alpha]; }
  _requiresDirect(f,settings) {
    return this._target || this.alpha || !settings.autoClear || this._clear.color || this._inFrame ||
      f.backdrop || f.shaderDraws.length || f.groupedDraws.length || f.points.length || f.lines.length || f.sprites.length;
  }
  dispose() {
    this.isDisposed = true;
    this.xr?.dispose?.();
    this._lost.clear(); this._restored.clear();
  }
  get shadowMapType() { return this.shadowMap.type; }
  set shadowMapType(type) { this.shadowMap.type = type; }
  get shadows() { return this.shadowMap.enabled; }
  set shadows(value) { this.shadowMap.enabled = value; }
  get exposure() { return this.toneMappingExposure; }
  set exposure(value) { this.toneMappingExposure = value; }
  setComposerOptions(options) {
    for (const key of composerKeys) if (options[key] !== undefined) this[key] = options[key];
    if (options.toneMappingExposure !== undefined) this.toneMappingExposure = options.toneMappingExposure;
    return this;
  }
}
export function checkLayer(rt,face,mip = 0) {
  const max = Math.floor(Math.log2(Math.max(rt.width,rt.height,rt.isWebGL3DRenderTarget ? rt.depth : 1)));
  const layers = rt.isWebGLCubeRenderTarget ? 6 : rt.isWebGL3DRenderTarget ? Math.max(1,rt.depth>>mip) : rt.depth ?? 1;
  if (!Number.isInteger(mip) || mip<0 || mip>max || !Number.isInteger(face) || face<0 || face>=layers) {
    throw new RangeError('Invalid render target layer or mip level');
  }
}
const morphIds = new WeakMap();
let morphId = 0;
export function geometryVersion(g) {
  const version = g.version + (g.index?.version || 0) + Object.values(g.attributes).reduce((v,a) => v+a.version, 0);
  const morph = g.morphAttributes;
  if (!morph?.position?.length) return version;
  const key = a => {
    if (!a) return '-';
    if (!morphIds.has(a)) morphIds.set(a,++morphId);
    return `${morphIds.get(a)}:${a.version}`;
  };
  return `${version}/${!!g.morphTargetsRelative}/${morph.position.map(key)}/${morph.normal?.map(key)}`;
}
// Two adjacent RGBA32F texels per vertex/target. Absolute targets are converted
// once, not blended on the CPU; animated weights only change object uniforms.
function morphData(g) {
  const targets = g.morphAttributes?.position;
  if (!targets?.length) return null;
  const count = g.attributes.position.count, texels = count*2*targets.length;
  const width = Math.min(texels,4096), height = Math.ceil(texels/width);
  const data = new Float32Array(width*height*4);
  for (let i=0;i<targets.length;i++) for (const key of ['position','normal']) {
    const attr = g.morphAttributes[key]?.[i]; if (!attr) continue;
    if (attr.count!==count || attr.itemSize!==3) throw new Error('Invalid morph target attribute');
    const base = g.attributes[key].array;
    for (let j=0;j<count;j++) for (let c=0;c<3;c++) {
      data[(i*count+j)*8+(key==='normal' ? 4 : 0)+c] = attr.array[j*3+c]-(g.morphTargetsRelative ? 0 : base[j*3+c]);
    }
  }
  return {data,width,height};
}
export function geometryData(g) {
  if (!g.attributes.normal) g.computeVertexNormals();
  const { position, normal, uv, skinIndex, skinWeight, color } = g.attributes;
  const stride = (skinIndex ? 14 : 8) + (color ? 4 : 0), vertices = new Float32Array(position.count*stride);
  const signed = color?.array.constructor.name.startsWith('Int');
  const divisor = color?.normalized && !(color.array instanceof Float32Array) ? 2**(color.array.BYTES_PER_ELEMENT*8-Number(signed))-1 : 1;
  const joints = skinIndex && new Uint16Array(vertices.buffer);
  if (skinIndex && (!skinWeight || skinIndex.count !== position.count || skinWeight.count !== position.count)) throw new Error('Incomplete skin attributes');
  for (let i = 0; i < position.count; i++) {
    const o = i*stride;
    for (let j = 0; j < 3; j++) {
      vertices[o+j] = position.array[3*i+j]; vertices[o+3+j] = normal.array[3*i+j];
    }
    if (uv) { vertices[o+6] = uv.array[2*i]; vertices[o+7] = uv.array[2*i+1]; }
    if (color) for (let j=0;j<4;j++) vertices[o+stride-4+j] = j<color.itemSize ? Math.max(-1,color.array[i*color.itemSize+j]/divisor) : 1;
    if (joints) for (let j = 0; j < 4; j++) {
      joints[2*o+16+j] = skinIndex.array[4*i+j]; vertices[o+10+j] = skinWeight.array[4*i+j];
    }
  }
  const indices = g.index ? new Uint32Array(g.index.array) : Uint32Array.from({ length: position.count }, (_,i) => i);
  return { vertices, indices, stride: stride*4, version: geometryVersion(g), morph:morphData(g) };
}
// Group visible instances by geometry, retaining one stream and one draw per slice.
function collectBatch(mesh) {
  const groups = new Map();
  for (const v of mesh._instanceInfo) if (v?.visible) {
    if (!groups.has(v.geometryId)) groups.set(v.geometryId,[]);
    groups.get(v.geometryId).push(v);
  }
  const data = mesh._packed ??= new Float32Array(mesh.maxInstanceCount*24);
  const ranges = mesh.batchRanges = [];
  let i = 0;
  for (const [id,entries] of groups) {
    const {start,count} = mesh.getGeometryRangeAt(id);
    ranges.push({start,count,firstInstance:i,instanceCount:entries.length});
    for (const v of entries) {
      v.matrix.toArray(data,24*i); v.color.toArray(data,24*i+16); data[24*i+19] = 1; i++;
    }
  }
  mesh.batchData = data.subarray(0,i*24); return i;
}
export function instancesFor(mesh) {
  if (mesh.isBatchedMesh) return mesh.batchData;
  if (mesh.indirect) return mesh.indirect.instances;
  const a = mesh.instanceMatrix.array, rgb = mesh.instanceColor.array;
  if (mesh.count > a.length/16) throw new Error('InstancedMesh exceeds capacity');
  if (!mesh._packed || mesh._packed.length < mesh.count*24) mesh._packed = new Float32Array(24*(a.length/16));
  const data = mesh._packed;
  for (let i = 0; i < mesh.count; i++) {
    data.set(a.subarray(i*16,i*16+16),i*24);
    data.set(rgb.subarray(i*3,i*3+3),i*24+16); data[i*24+19] = 1;
  }
  return data.subarray(0,mesh.count*24);
}
// Common std140 / WGSL tail for fixed meshes and the built-in primitive shaders.
// The negative view Z row gives eye depth for both perspective and orthographic cameras.
export function effectData(m,renderer,scene,camera,data = new Float32Array(40),offset = 0) {
  const fog = m.fog!==false && scene?.fog, color = fog?.color;
  const e = camera?.matrixWorldInverse.elements;
  data.set([color?.r ?? 0,color?.g ?? 0,color?.b ?? 0,fog?.isFogExp2 ? 2 : fog?.isFog ? 1 : 0,
    fog?.near ?? 1,fog?.far ?? 1000,fog?.density ?? .00025,+(m.vertexColors===true)],offset);
  if (e) data.set([-e[2],-e[6],-e[10],-e[14]],offset+8);
  let count = 0;
  function append(planes) {
    if (!planes) return;
    for (const {normal,constant} of planes) {
      if (count===6) break;
      data.set([normal.x,normal.y,normal.z,constant],offset+16+4*count++);
    }
  }
  append(renderer?.clippingPlanes);
  if (renderer?.localClippingEnabled) append(m.clippingPlanes);
  data.set([count,+(m.clipIntersection===true),0,0],offset+12);
  return data;
}
export function objectData(mesh, data = new Float32Array(OBJECT_FLOATS), renderer, scene, camera) {
  const m = mesh.material;
  mesh.matrixWorld.toArray(data); m.color.toArray(data,16); data[19] = m.opacity;
  m.emissive.toArray(data,20); for (let i = 20; i < 23; i++) data[i] *= m.emissiveIntensity;
  data[23] = m.roughness;
  data.set([m.metalness,m.clearcoat,m.clearcoatRoughness,m.sheen],24);
  const kind = m.isMeshBasicMaterial ? 1 : m.isMeshLambertMaterial ? 2 : m.isMeshPhongMaterial ? 3 :
    m.isMeshToonMaterial ? 4 : m.isMeshNormalMaterial ? 5 : m.isMeshDepthMaterial ? 6 :
    m.isMeshDistanceMaterial ? 7 : m.isMeshMatcapMaterial ? 8 : m.isShadowMaterial ? 9 : 0;
  data.set([m.transmission,m.rim,+mesh.receiveShadow,kind],28);
  data.set([m.map?.repeat.x ?? 1,m.map?.repeat.y ?? 1,live(m.normalMap) ? m.normalScale.x : 0,live(m.normalMap) ? m.normalScale.y : 0],32);
  effectData(m,renderer,scene,camera,data,36);
  // Each row is one vec4, in ObjectData order on both backends.
  function rgb(value,w,offset) {
    if (value==null) data.fill(1,offset,offset+3);
    else (value instanceof Color ? value : new Color(value)).toArray(data,offset);
    data[offset+3] = w;
  }
  const disp = live(m.displacementMap), env = live(m.envMap) && m.envMap;
  rgb(kind===3 ? m.specular : m.specularColor,kind===3 ? m.shininess : m.specularIntensity ?? 1,76);
  data.set([m.aoMapIntensity ?? 1,live(m.lightMap) ? m.lightMapIntensity ?? 1 : 0,live(m.bumpMap) ? m.bumpScale ?? 1 : 0,m.alphaTest ?? 0],80);
  data.set([+!!m.flatShading,disp ? m.displacementScale ?? 1 : 0,disp ? m.displacementBias ?? 0 : 0,+!!live(auxiliary(m))],84);
  data.set([m.referencePosition?.x ?? 0,m.referencePosition?.y ?? 0,m.referencePosition?.z ?? 0,m.nearDistance ?? 1],88);
  data.set([m.farDistance ?? 1000,m.depthPacking ?? 3200,env ? env.isCubeTexture ? 2 : 1 : 0,m.envMapIntensity ?? m.reflectivity ?? 1],92);
  data.set([m.ior ?? 1.5,m.thickness ?? 0,m.dispersion ?? 0,Number.isFinite(m.attenuationDistance) ? m.attenuationDistance : 0],96);
  rgb(m.attenuationColor,m.sheenRoughness ?? 1,100); rgb(m.sheenColor ?? m.color,m.anisotropy ?? 0,104);
  data.set([m.iridescence ?? 0,m.iridescenceIOR ?? 1.3,m.iridescenceThicknessRange?.[0] ?? 100,m.iridescenceThicknessRange?.[1] ?? 400],108);
  data.set([m.anisotropyRotation ?? 0,0,0,0],112);
  const influences = mesh.morphTargetInfluences, targets = mesh.geometry?.morphAttributes?.position;
  if (targets?.length && influences) {
    const active = targets.map((_,i) => i).filter(i => influences[i]).sort((a,b) => Math.abs(influences[b])-Math.abs(influences[a])).slice(0,8);
    data[113] = active.length;
    active.forEach((index,i) => { data[116+i] = influences[index]; data[124+i] = index*mesh.geometry.attributes.position.count; });
  }
  return data;
}
const positionOf = node => new Vector3().setFromMatrixPosition(node.matrixWorld);
function targetOf(light) { return light.target.parent ? positionOf(light.target) : light.target.position; }
function addColor(data, i, c, intensity) {
  data[i] += c.r*intensity; data[i+1] += c.g*intensity; data[i+2] += c.b*intensity;
}
export function instanceCount(object) {
  if (object.isInstancedMesh) return object.count;
  const g = object.geometry;
  if (!g?.isInstancedBufferGeometry) return 1;
  let count = g.instanceCount;
  for (const attr of Object.values(g.attributes)) {
    if (attr.isInstancedBufferAttribute) count = Math.min(count,attr.count*attr.meshPerAttribute);
  }
  return Number.isFinite(count) ? count : 1;
}
export function collectScene(scene,camera,renderer = null) {
  return frameFor(scene,camera,renderer?.shadowMap?.enabled ?? true,-1,renderer);
}
// Shadow matrices use the camera's [0,1] depth convention on both APIs. Point
// faces are ordered +X,-X,+Y,-Y,+Z,-Z; the fragment shader chooses the dominant axis.
// Built-in PBR and shadow passes use [0,1] clip depth on both APIs; GL converts
// [0,1] -> [-1,1] in its vertex shader. Map [-1,1] cameras cleanly at the boundary.
export function projectionZeroToOne(camera) {
  if (camera.depthClip === 'zero-to-one') return camera.projectionMatrix;
  const m = camera.projectionMatrix.clone(), e = m.elements;
  for (let i = 2; i < 16; i += 4) e[i] = .5*(e[i]+e[i+1]);
  return m;
}
const axes = [[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]];
function shadowFaces(light,kind,position,index,faces,data,offset) {
  const shadow = light.shadow ??= {};
  const camera = shadow.camera ??= new PerspectiveCamera(90,1,.1,light.distance || 500);
  const point = kind===1, near = camera.near, far = kind!==0 && light.distance || camera.far;
  if (kind!==0) {
    camera.fov = point ? 90 : Math.min(179.9,light.angle*360/Math.PI);
    camera.far = far; camera.aspect = 1;
  }
  camera.position.copy(position); camera.updateProjectionMatrix();
  data.set([faces.length+1,shadow.bias ?? -.00008],offset+14);
  data.set([near,far,shadow.normalBias ?? .009,shadow.intensity ?? 1],offset+24);
  for (let face=0;face<(point ? 6 : 1);face++) {
    if (point) camera.up.set(0,Math.abs(axes[face][1]) ? 0 : 1,Math.abs(axes[face][1]));
    camera.lookAt(point ? new Vector3(...axes[face]).add(position) : targetOf(light)); camera.updateMatrixWorld();
    const matrix = new Matrix4().multiplyMatrices(projectionZeroToOne(camera),camera.matrixWorldInverse);
    shadow.matrix?.copy(matrix);
    matrix.toArray(data,MATRICES+faces.length*16); faces.push({index:faces.length,light:index});
  }
}
// Called after prepareGroups so ranged and mixed-material meshes participate too.
export function finishFrame(f,settings) {
  const {shadowMap} = settings;
  f.casters = f.faces.length ? f.all.filter(o => o.castShadow) : [];
  f.info.shadows = !!f.casters.length; f.data[35] = +f.info.shadows;
  f.updateShadows = f.info.shadows && (shadowMap.autoUpdate!==false || shadowMap.needsUpdate);
  if (f.updateShadows) shadowMap.needsUpdate = false;
  f.hasTransmission = f.all.some(o => o.material.transmission>0);
  if (f.hasTransmission) {
    f.transmission = f.opaque.filter(o => o.material.transmission>0);
    f.opaque = f.opaque.filter(o => !(o.material.transmission>0));
    // Transparent glass still belongs to the back-to-front alpha pass. Only
    // opaque programmable draws should appear in the refraction source.
    f.opaquePrograms = {info:f.info}; f.transparentPrograms = {info:f.info};
    for (const key of ['shaderDraws','points','lines','sprites']) {
      f.opaquePrograms[key] = f[key].filter(o => !o.material.transparent);
      f.transparentPrograms[key] = f[key].filter(o => o.material.transparent);
    }
  }
}
export function frameFor(scene, camera, shadows, maxMip = -1, renderer = null, deferHooks = false) {
  scene.updateMatrixWorld();
  if (!camera.parent) camera.updateMatrixWorld();
  else if (camera.parent !== scene) camera.updateWorldMatrix(true,false);
  const data = new Float32Array(FRAME_FLOATS), direct = [], opaque = [], transparent = [];
  const shaderDraws = [], groupedDraws = [], points = [], lines = [], sprites = [];
  data[43] = maxMip; // ground.w: negative disables specular IBL in both backends.
  new Matrix4().multiplyMatrices(projectionZeroToOne(camera), camera.matrixWorldInverse).toArray(data);
  camera.matrixWorldInverse.toArray(data,16); positionOf(camera).toArray(data,32);
  scene.traverseVisible(o => {
    if (o.isLOD && o.autoUpdate!==false && typeof o.update==='function') o.update(camera);
    if (o.layers && !o.layers.test(camera.layers)) return;
    if (o.isMesh || o.isPoints || o.isLine || o.isLineLoop || o.isSprite) {
      const {material,geometry} = o;
      if (!material || material.isDisposed || material.visible === false || geometry?.isDisposed) return;
      const instances = o.isBatchedMesh ? collectBatch(o) : instanceCount(o);
      if (instances <= 0 || geometry?.drawRange?.count === 0) return;
      o.modelViewMatrix.multiplyMatrices(camera.matrixWorldInverse,o.matrixWorld);
      o.normalMatrix.getNormalMatrix(o.modelViewMatrix);
      if (o.isMesh && (material.isShaderMaterial || Array.isArray(material) ||
          geometry.drawRange.start || geometry.drawRange.count !== Infinity)) {
        // Keep these out of the fixed PBR lists: objectData cannot pack arbitrary uniforms
        // or an array of materials. Both programmable and mixed groups retain exact ranges.
        for (const draw of geometry.drawGroups(material)) {
          if (!deferHooks) o.onBeforeRender?.(renderer,scene,camera,geometry,draw.material,draw.group);
          const list = draw.material.isShaderMaterial ? shaderDraws : groupedDraws;
          list.push({object:o,mesh:o,geometry,...draw,instanceCount:instances});
        }
      } else {
        if (!deferHooks || o.isMesh) o.onBeforeRender?.(renderer,scene,camera,geometry,material,null);
        if (o.isPoints) points.push(o);
        else if (o.isLine || o.isLineLoop) lines.push(o);
        else if (o.isSprite) sprites.push(o);
        else if (material.transparent) {
          o._depth = -positionOf(o).applyMatrix4(camera.matrixWorldInverse).z; transparent.push(o);
        } else opaque.push(o);
      }
      return;
    }
    if (!o.isLight) return;
    if (o.isLightProbe) {
      o.sh.coefficients.forEach(({x,y,z},i) => {
        const j = PROBE+4*i; data[j] += x*o.intensity; data[j+1] += y*o.intensity; data[j+2] += z*o.intensity;
      });
    } else if (o.isHemisphereLight || o.isAmbientLight) {
      addColor(data,36,o.color,o.intensity); addColor(data,40,o.groundColor || o.color,o.intensity);
    } else direct.push(o);
  });
  transparent.sort((a,b) => a.renderOrder-b.renderOrder || b._depth-a._depth);
  const byOrder = (a,b) => a.renderOrder-b.renderOrder;
  for (const list of [opaque,points,lines,sprites]) list.sort(byOrder);
  for (const list of [shaderDraws,groupedDraws]) list.sort((a,b) => byOrder(a.object,b.object));
  const faces = [];
  data[39] = Math.min(MAX_LIGHTS,direct.length);
  for (let i = 0; i < data[39]; i++) {
    const l = direct[i], p = positionOf(l), offset = 44+i*LIGHT_FLOATS;
    const kind = l.isDirectionalLight ? 0 : l.isSpotLight ? 2 : l.isRectAreaLight ? 3 : 1;
    const axis = l.target ? p.clone().sub(targetOf(l)).normalize() : new Vector3().fromArray(l.matrixWorld.elements,8).normalize();
    (kind === 0 ? axis : p).toArray(data,offset); data[offset+3] = kind;
    addColor(data,offset+4,l.color,l.intensity); data[offset+7] = l.distance || 0;
    axis.toArray(data,offset+8); data[offset+11] = Math.cos(l.angle ?? 0);
    data[offset+12] = l.isSpotLight ? Math.cos(l.angle*(1-l.penumbra)) : 0;
    data[offset+13] = l.decay ?? 2;
    if (kind===3) {
      for (const [j,size] of [l.width,l.height].entries()) {
        new Vector3().fromArray(l.matrixWorld.elements,4*j).normalize().multiplyScalar(size*.5).toArray(data,offset+16+4*j);
      }
    } else if (shadows && l.castShadow) shadowFaces(l,kind,p,i,faces,data,offset);
  }
  const grid = Math.ceil(Math.sqrt(faces.length)) || 1, tile = Math.floor(SHADOW_SIZE/grid);
  data.set([renderer?.shadowMapType ?? renderer?.shadowMap?.type ?? 1,grid,tile,+!!camera.isOrthographicCamera],ATLAS);
  for (const face of faces) {
    face.x = face.index%grid*tile; face.y = Math.floor(face.index/grid)*tile; face.size = tile;
  }
  const all = opaque.concat(transparent), casters = faces.length ? all.filter(o => o.castShadow) : [];
  const info = { drawCalls: 0, triangles: 0, shadowDraws: 0, indirectDraws: 0, skinnedDraws: 0,
    transparency: !!transparent.length, skinning: all.some(o => o.isSkinnedMesh), shadows: !!casters.length, bloom: false };
  for (const o of all) {
    if (o.isSkinnedMesh) info.skinnedDraws++;
    if (o.isBatchedMesh) {
      for (const range of o.batchRanges) {
        info.triangles += range.count*range.instanceCount/3; info.drawCalls++;
      }
    } else if (o.indirect) {
      const cmd = o.indirect.commands, view = new DataView(cmd.buffer,cmd.byteOffset,cmd.byteLength);
      for (let i = 0; i < cmd.byteLength; i += 20) info.triangles += view.getUint32(i,true)*view.getUint32(i+4,true)/3;
      info.drawCalls += cmd.byteLength/20;
    } else {
      info.triangles += (o.geometry.index?.count ?? o.geometry.attributes.position.count)*(o.count ?? 1)/3;
      info.drawCalls++;
    }
  }
  data[35] = +!!casters.length;
  const bg = scene.background, backdrop = bg?.isTexture || bg?.isCubeTexture ? bg : null;
  const background = bg?.r!==undefined ? [bg.r,bg.g,bg.b] : bg?.toArray?.() ?? null;
  return { data, opaque, transparent, all, casters, faces, info, background, backdrop,
    shaderDraws, groupedDraws, points, lines, sprites };
}
