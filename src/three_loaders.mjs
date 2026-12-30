import * as T from './scene.impl.mjs';
import * as G from './three_geometry_ext.mjs';
import { Fog, FogExp2, MathUtils, Source, SphericalHarmonics3 } from './three_core_utils.mjs';
import { LOD, LineLoop, LineDashedMaterial } from './three_helpers.mjs';
import { previewGeometry } from './fallback_geometry.mjs';
import * as Materials from './three_materials_ext.mjs';
import { AudioContext } from './three_audio.mjs';

export const Cache = {
  enabled:false, files:{},
  add(key,file) {
    if (this.enabled) Object.defineProperty(this.files,key,{value:file,writable:true,configurable:true,enumerable:true});
  },
  get(key) { if (this.enabled && Object.hasOwn(this.files,key)) return this.files[key]; },
  remove(key) { delete this.files[key]; },
  clear() { this.files = {}; }
};

export class LoadingManager {
  #loaded = 0; #total = 0; #handlers = new Map(); #modifier;
  constructor(onLoad,onProgress,onError) { Object.assign(this,{onStart:undefined,onLoad,onProgress,onError}); }
  itemStart(url) {
    if (++this.#total === this.#loaded+1) this.onStart?.(url,this.#loaded,this.#total);
  }
  itemEnd(url) {
    this.#loaded++;
    this.onProgress?.(url,this.#loaded,this.#total);
    if (this.#loaded === this.#total) this.onLoad?.();
  }
  itemError(url) { this.onError?.(url); }
  resolveURL(url) { return this.#modifier ? this.#modifier(url) : url; }
  setURLModifier(cb) { this.#modifier = cb; return this; }
  addHandler(regex,loader) { this.#handlers.set(regex,loader); return this; }
  removeHandler(regex) { this.#handlers.delete(regex); return this; }
  getHandler(file) {
    for (const [re,loader] of this.#handlers) {
      re.lastIndex = 0;
      if (re.test(file)) return loader;
    }
    return null;
  }
}
export const DefaultLoadingManager = new LoadingManager();

export class Loader {
  static DEFAULT_MATERIAL_NAME = '__DEFAULT';
  crossOrigin = 'anonymous'; withCredentials = false; path = ''; resourcePath = ''; requestHeader = {};
  constructor(manager = DefaultLoadingManager) { this.manager = manager; }
  load() { throw new Error('Abstract Loader.load'); }
  parse() { throw new Error('Abstract Loader.parse'); }
  loadAsync(url,onProgress) { return new Promise((resolve,reject) => this.load(url,resolve,onProgress,reject)); }
  setCrossOrigin(value) { this.crossOrigin = value; return this; }
  setWithCredentials(value) { this.withCredentials = value; return this; }
  setPath(value) { this.path = value; return this; }
  setResourcePath(value) { this.resourcePath = value; return this; }
  setRequestHeader(value) { this.requestHeader = value; return this; }
  _file(type = 'arraybuffer',path = this.path) {
    return new FileLoader(this.manager).setPath(path).setResponseType(type)
      .setWithCredentials(this.withCredentials).setRequestHeader(this.requestHeader);
  }
}
export class LoaderUtils {
  static decodeText(array) { return new TextDecoder().decode(array); }
  static extractUrlBase(url) { return url.slice(0,url.lastIndexOf('/')+1) || './'; }
  static resolveURL(url,path = '') {
    if (!url || typeof url !== 'string') return '';
    if (/^(?:[\w+.-]+:|\/\/)/i.test(url)) return url;
    if (url.startsWith('/')) return (path.match(/^https?:\/\/[^/]+/i)?.[0] ?? '')+url;
    return path+url;
  }
}

const pending = new Map();
const requestOptions = loader => ({headers:loader.requestHeader,credentials:loader.withCredentials ? 'include' : 'same-origin'});
async function fetchFile(loader,url,progress) {
  const {responseType,mimeType} = loader;
  let response = await fetch(url,requestOptions(loader));
  if (response.ok === false || response.status >= 400) throw Object.assign(new Error(`${url}: HTTP ${response.status} ${response.statusText ?? ''}`),{response});
  if (progress?.length && response.body?.getReader) {
    const total = Number(response.headers?.get('content-length') || response.headers?.get('x-file-size')) || 0;
    const reader = response.body.getReader(), chunks = [];
    let loaded = 0;
    while (true) {
      const {done,value} = await reader.read();
      if (done) break;
      chunks.push(value); loaded += value.byteLength;
      const event = {lengthComputable:total > 0,loaded,total};
      const update = typeof ProgressEvent === 'function' ? new ProgressEvent('progress',event) : {type:'progress',...event};
      for (const fn of progress) fn(update);
    }
    response = new Response(new Blob(chunks),{headers:response.headers});
  }
  switch (responseType) {
    case 'arraybuffer': return response.arrayBuffer();
    case 'blob': return response.blob();
    case 'json': return response.json ? response.json() : JSON.parse(await response.text());
    default: {
      const charset = mimeType?.match(/charset\s*=\s*([^;\s]+)/i)?.[1];
      return charset ? new TextDecoder(charset).decode(await response.arrayBuffer()) : response.text();
    }
  }
}
function fail(onError,error) { if (onError) onError(error); else console.error(error); }
// Keep the manager item open for asynchronous decoders, but never retain a
// settled request: callbacks are allowed to load the same URL again.
export class FileLoader extends Loader {
  responseType = 'text'; mimeType = undefined;
  setResponseType(type) { this.responseType = type; return this; }
  setMimeType(type) { this.mimeType = type; return this; }
  load(url = '',onLoad,onProgress,onError) {
    const {manager} = this;
    url = manager.resolveURL(this.path+url);
    const cached = Cache.get(url), key = JSON.stringify([url,this.responseType,this.mimeType,this.withCredentials,this.requestHeader]);
    let entry = pending.get(key);
    if (!entry) {
      entry = {progress:[],managers:new Map()};
      pending.set(key,entry);
      entry.promise = (cached !== undefined ? Promise.resolve(cached) : fetchFile(this,url,entry.progress))
        .then(result => { Cache.add(url,result); return result; }).finally(() => pending.delete(key));
    }
    if (onProgress) entry.progress.push(onProgress);
    if (!entry.managers.has(manager)) { entry.managers.set(manager,{count:0}); manager.itemStart(url); }
    const group = entry.managers.get(manager);
    group.count++;
    const finish = () => { if (--group.count === 0) manager.itemEnd(url); };
    const reject = error => {
      if (!group.failed) { group.failed = true; manager.itemError(url); }
      try { fail(onError,error); } finally { finish(); }
    };
    entry.promise.then(value => {
      let result;
      try { result = onLoad?.(value); } catch (error) { reject(error); return; }
      if (result?.then) result.then(finish,reject);
      else finish();
    },reject);
    return cached;
  }
}

export class ImageLoader extends Loader {
  load(url,onLoad,_onProgress,onError) {
    const {manager} = this;
    url = manager.resolveURL(this.path+url);
    manager.itemStart(url);
    let image = Cache.get(url);
    const success = () => {
      cleanup(); Cache.add(url,image);
      try { onLoad?.(image); } finally { manager.itemEnd(url); }
    };
    const failure = error => {
      cleanup(); manager.itemError(url);
      try { fail(onError,error); } finally { manager.itemEnd(url); }
    };
    let cleanup = () => {};
    if (image) { queueMicrotask(success); return image; }
    try {
      image = globalThis.document?.createElement('img') ?? (globalThis.Image && new Image());
      if (!image) throw new Error('ImageLoader requires a DOM or an Image implementation');
      if (image.addEventListener) {
        image.addEventListener('load',success); image.addEventListener('error',failure);
        cleanup = () => { image.removeEventListener('load',success); image.removeEventListener('error',failure); };
      } else {
        image.onload = success; image.onerror = failure;
        cleanup = () => { image.onload = image.onerror = null; };
      }
      if (!/^data:/i.test(url) && this.crossOrigin !== undefined) image.crossOrigin = this.crossOrigin;
      image.src = url;
    } catch (error) { queueMicrotask(() => failure(error)); }
    return image;
  }
}
export class ImageBitmapLoader extends Loader {
  isImageBitmapLoader = true; options = {premultiplyAlpha:'none'};
  setOptions(options) { this.options = options; return this; }
  load(url,onLoad,_onProgress,onError) {
    const {manager} = this;
    url = manager.resolveURL(this.path+url);
    manager.itemStart(url);
    const cached = Cache.get(url);
    const task = cached ?? fetchFile({...this,responseType:'blob'},url).then(blob => {
      if (!globalThis.createImageBitmap) throw new Error('ImageBitmapLoader requires createImageBitmap');
      return createImageBitmap(blob,{...this.options,colorSpaceConversion:'none'});
    });
    Cache.add(url,task);
    Promise.resolve(task).then(onLoad).catch(error => {
      Cache.remove(url); manager.itemError(url); fail(onError,error);
    }).finally(() => manager.itemEnd(url));
    return cached;
  }
}
export class TextureLoader extends Loader {
  load(url,onLoad,onProgress,onError) {
    const texture = new T.Texture();
    new ImageLoader(this.manager).setPath(this.path).setCrossOrigin(this.crossOrigin).load(url,image => {
      texture.image = image; texture.needsUpdate = true; onLoad?.(texture);
    },onProgress,onError);
    return texture;
  }
}
export class CubeTextureLoader extends Loader {
  load(urls,onLoad,onProgress,onError) {
    if (urls.length !== 6) throw new Error('Expected six cube face URLs');
    const texture = new T.CubeTexture(), loader = new ImageLoader(this.manager).setPath(this.path).setCrossOrigin(this.crossOrigin);
    let count = 0;
    urls.forEach((url,i) => loader.load(url,image => {
      texture.images[i] = image;
      if (++count === 6) { texture.needsUpdate = true; onLoad?.(texture); }
    },onProgress,onError));
    return texture;
  }
}
const copyFields = (out,src,fields) => {
  for (const key of fields.split(' ')) if (src[key] !== undefined) out[key] = src[key];
  return out;
};
export class DataTextureLoader extends Loader {
  load(url,onLoad,onProgress,onError) {
    const texture = new T.DataTexture();
    this._file().load(url,async bytes => {
      const result = await this.parse(bytes);
      if (!result) throw new Error('Invalid texture data');
      const {width,height,data} = result;
      texture.image = result.image ?? {width,height,data};
      texture.generateMipmaps = false;
      texture.magFilter = T.LinearFilter;
      texture.minFilter = result.mipmaps?.length > 1 ? T.LinearMipmapLinearFilter : T.LinearFilter;
      copyFields(texture,result,'wrapS wrapT magFilter minFilter anisotropy colorSpace flipY mapping format type mipmaps generateMipmaps unpackAlignment');
      texture.needsUpdate = true;
      onLoad?.(texture,result);
    },onProgress,onError);
    return texture;
  }
}
export class CompressedTextureLoader extends Loader {
  load(url,onLoad,onProgress,onError) {
    const cube = Array.isArray(url), urls = cube ? url : [url];
    if (cube && urls.length !== 6) throw new Error('Expected six compressed cube faces');
    const texture = cube ? new CompressedCubeTexture([]) : new T.CompressedTexture();
    let completed = 0;
    urls.forEach((uri,i) => this._file().load(uri,async bytes => {
      const face = await this.parse(bytes,true);
      const {width,height,mipmaps} = face, n = face.mipmapCount ?? mipmaps.length/(face.isCubemap ? 6 : 1);
      if (cube) texture.image[i] = {width,height,mipmaps,format:face.format};
      else if (face.isCubemap) {
        texture.isCubeTexture = texture.isCompressedCubeTexture = true;
        texture.image = Array.from({length:6},(_,j) => ({width,height,mipmaps:mipmaps.slice(n*j,n*(j+1)),format:face.format}));
      } else { texture.image = {width,height}; texture.mipmaps = mipmaps; }
      if (++completed === urls.length) {
        texture.minFilter = n > 1 ? T.LinearMipmapLinearFilter : T.LinearFilter;
        copyFields(texture,face,'format type colorSpace');
        texture.needsUpdate = true; onLoad?.(texture);
      }
    },onProgress,onError));
    return texture;
  }
}
export class AudioLoader extends Loader {
  constructor(manager,context) { super(manager); this.context = context; }
  load(url,onLoad,onProgress,onError) {
    this._file().load(url,async bytes => {
      const context = this.context ?? AudioContext.getContext();
      const data = await new Promise((resolve,reject) => {
        context.decodeAudioData(bytes.slice(0),resolve,reject)?.then(resolve,reject);
      });
      onLoad?.(data);
    },onProgress,onError);
  }
}

class JSONLoader extends Loader {
  load(url,onLoad,onProgress,onError) {
    this._file('json').load(url,json => onLoad?.(this.parse(json)),onProgress,onError);
  }
}
const arrays = {Float32Array,Float64Array,Int8Array,Int16Array,Int32Array,Uint8Array,Uint8ClampedArray,Uint16Array,Uint32Array};
function typed(type,values) {
  if (!Object.hasOwn(arrays,type)) throw new TypeError(`Unsupported array type ${type}`);
  return new arrays[type](values);
}
function attributeJSON(attr) {
  if (attr.isInterleavedBufferAttribute) attr = attr.clone();
  const {array,itemSize,normalized} = attr;
  const json = {type:array.constructor.name,array:Array.from(array),itemSize,normalized};
  if (attr.name) json.name = attr.name;
  if (attr.usage !== T.StaticDrawUsage && attr.usage != null) json.usage = attr.usage;
  if (attr.gpuType !== T.FloatType && attr.gpuType != null) json.gpuType = attr.gpuType;
  return copyFields(json,attr,'isInstancedBufferAttribute meshPerAttribute isFloat16BufferAttribute');
}
const mapValues = (object,fn) => Object.fromEntries(Object.entries(object ?? {}).map(([key,value]) => [key,fn(value)]));
export function geometryToJSON(geometry) {
  const {index,groups,boundingSphere,morphAttributes,morphTargetsRelative} = geometry;
  const data = {attributes:mapValues(geometry.attributes,attributeJSON)};
  if (index) data.index = attributeJSON(index);
  if (groups.length) data.groups = groups.map(g => ({...g}));
  if (boundingSphere) data.boundingSphere = {center:boundingSphere.center.toArray(),radius:boundingSphere.radius};
  if (morphAttributes) data.morphAttributes = mapValues(morphAttributes,list => list.map(attributeJSON));
  if (morphTargetsRelative !== undefined) data.morphTargetsRelative = morphTargetsRelative;
  return copyFields({metadata:{version:4.6,type:'BufferGeometry',generator:'BufferGeometry.toJSON'},
    type:geometry.isInstancedBufferGeometry ? 'InstancedBufferGeometry' : 'BufferGeometry',
    uuid:geometry.uuid ?? MathUtils.generateUUID(),data},geometry,'name userData instanceCount isInstancedBufferGeometry');
}
export class BufferGeometryLoader extends JSONLoader {
  parse(json) {
    const {data} = json, buffers = new Map(), instanced = json.isInstancedBufferGeometry || json.type === 'InstancedBufferGeometry';
    const geometry = instanced ? new T.InstancedBufferGeometry() : new T.BufferGeometry();
    function read(desc) {
      const {type,array,itemSize = 1,normalized = false} = desc;
      let attribute;
      if (desc.isInterleavedBufferAttribute) {
        const key = desc.data;
        if (!buffers.has(key)) {
          const b = data.interleavedBuffers[key];
          const raw = new Uint32Array(data.arrayBuffers[b.buffer]).buffer;
          buffers.set(key,new G.InterleavedBuffer(typed(b.type,raw),b.stride));
        }
        attribute = new G.InterleavedBufferAttribute(buffers.get(key),itemSize,desc.offset,normalized);
      } else {
        if (!Object.hasOwn(arrays,type)) throw new TypeError(`Unsupported array type ${type}`);
        const Ctor = desc.isInstancedBufferAttribute ? T.InstancedBufferAttribute : desc.isFloat16BufferAttribute ? G.Float16BufferAttribute :
          G[type.replace(/Array$/,'BufferAttribute')] ?? T.BufferAttribute;
        attribute = new Ctor(Ctor.ArrayType ? array : typed(type,array),itemSize,normalized,desc.meshPerAttribute);
      }
      return copyFields(attribute,desc,'name usage gpuType updateRange');
    }
    if (data.index) geometry.setIndex(read(data.index));
    for (const [key,value] of Object.entries(data.attributes)) {
      if (key !== '__proto__') geometry.setAttribute(key,read(value));
    }
    for (const g of data.groups ?? data.drawcalls ?? data.offsets ?? []) geometry.addGroup(g.start,g.count,g.materialIndex);
    geometry.morphAttributes = mapValues(data.morphAttributes,list => list.map(read));
    geometry.morphTargetsRelative = !!data.morphTargetsRelative;
    const sphere = data.boundingSphere;
    if (sphere) geometry.boundingSphere = new T.Sphere(new T.Vector3(...(sphere.center ?? [])),sphere.radius);
    return copyFields(geometry,json,'uuid name userData instanceCount type');
  }
}

const fallbacks = {...Materials,LineDashedMaterial};
const colorFields = new Set(['color','emissive','specular','sheenColor','specularColor','attenuationColor','blendColor']);
function uniform({type,value},textures) {
  switch (type) {
    case 't': return textures[value];
    case 'c': return new T.Color(value);
    case 'v2': return new T.Vector2(...value);
    case 'v3': return new T.Vector3(...value);
    case 'v4': return new T.Vector4(...value);
    case 'm3': { const m = new T.Matrix3(); m.elements.set(value); return m; }
    case 'm4': return new T.Matrix4().fromArray(value);
    default: return value;
  }
}
export class MaterialLoader extends JSONLoader {
  static MaterialRegistry = {
    MeshPhongMaterial:Materials.MeshPhongMaterial, MeshToonMaterial:Materials.MeshToonMaterial,
    MeshNormalMaterial:Materials.MeshNormalMaterial, MeshDepthMaterial:Materials.MeshDepthMaterial,
    MeshDistanceMaterial:Materials.MeshDistanceMaterial, MeshMatcapMaterial:Materials.MeshMatcapMaterial,
    ShadowMaterial:Materials.ShadowMaterial,
  };
  textures = {};
  constructor(manager,registry = MaterialLoader.MaterialRegistry) { super(manager); this.registry = registry; }
  setTextures(textures) { this.textures = textures; return this; }
  setMaterialRegistry(registry) { this.registry = registry; return this; }
  static createMaterialFromType(type,registry = this.MaterialRegistry) {
    const custom = registry instanceof Map ? registry.get(type) : Object.hasOwn(registry,type) && registry[type];
    const Ctor = custom || (/Material$/.test(type) && (T[type] || fallbacks[type]));
    if (!Ctor) throw new Error(`Unknown material ${type}`);
    return new Ctor();
  }
  parse(json) {
    const m = MaterialLoader.createMaterialFromType(json.type,this.registry);
    for (const [key,value] of Object.entries(json)) {
      if (['metadata','__proto__','constructor','prototype'].includes(key) || key.startsWith('_') || typeof m[key] === 'function') continue;
      if (colorFields.has(key)) m[key] = Array.isArray(value) ? new T.Color(...value) : new T.Color(value);
      else if (/Map$/.test(key) || key === 'map' || key === 'matcap') m[key] = this.textures[value];
      else if (key === 'normalScale' || key === 'clearcoatNormalScale') m[key] = new T.Vector2(...(Array.isArray(value) ? value : [value,value]));
      else if (key === 'uniforms') m.uniforms = mapValues(value,v => ({value:uniform(v,this.textures)}));
      else if (key === 'envMapRotation') m.envMapRotation = new T.Euler(...value);
      else if (key === 'vertexColors' && typeof value === 'number') m.vertexColors = value > 0;
      else m[key] = value;
    }
    return m;
  }
}

export class AnimationLoader extends JSONLoader {
  parse(json) {
    return json.map(clip => T.AnimationClip.parse(clip));
  }
}

const primitives = {
  BoxGeometry:[0,'width height depth',1,1,1], SphereGeometry:[1,'radius widthSegments heightSegments',1,32,16],
  PlaneGeometry:[2,'width height widthSegments heightSegments',1,1,1,1], CylinderGeometry:[3,'radiusTop radiusBottom height radialSegments',1,1,1,32],
  ConeGeometry:[4,'radius height radialSegments',1,1,32], TorusGeometry:[5,'radius tube radialSegments tubularSegments',1,.4,12,48],
  CapsuleGeometry:[6,'radius length capSegments radialSegments',1,1,4,8], TorusKnotGeometry:[7,'radius tube tubularSegments radialSegments',1,.4,96,12],
  IcosahedronGeometry:[8,'radius detail',1,0]
};
function objectGeometry(desc) {
  if (desc.data) return new BufferGeometryLoader().parse(desc);
  let geo;
  if (Object.hasOwn(primitives,desc.type)) {
    const [kind,keys,...defaults] = primitives[desc.type];
    geo = new T.BufferGeometry();
    previewGeometry(geo,kind,...keys.split(' ').map((k,i) => desc[k] ?? defaults[i]));
  } else if (desc.type === 'CircleGeometry') geo = new G.CircleGeometry(desc.radius,desc.segments,desc.thetaStart,desc.thetaLength);
  else if (/^(Tetrahedron|Octahedron|Dodecahedron)Geometry$/.test(desc.type)) geo = new G[desc.type](desc.radius,desc.detail);
  else throw new Error(`Unsupported geometry ${desc.type}`);
  return copyFields(geo,desc,'type uuid name userData');
}
function textureFromJSON(desc,sources) {
  const source = sources[desc.image], image = source?.data;
  const texture = Array.isArray(image) ? new T.CubeTexture(image) : image?.data ? new T.DataTexture() : new T.Texture();
  if (source) { texture.source = source; texture.image = image; }
  if (texture.isDataTexture) { texture.generateMipmaps = false; texture.flipY = false; }
  texture.offset = new T.Vector2(); texture.center = new T.Vector2(); texture.rotation = 0;
  copyFields(texture,desc,'name uuid mapping channel rotation format internalFormat type colorSpace minFilter magFilter anisotropy flipY generateMipmaps premultiplyAlpha unpackAlignment userData');
  if (desc.wrap) [texture.wrapS,texture.wrapT] = desc.wrap;
  for (const key of ['offset','repeat','center']) if (desc[key]) texture[key] = new T.Vector2(...desc[key]);
  if (texture.format === 1023) texture.format = T.RGBAFormat;
  if (texture.format === 1028) texture.format = T.RedFormat;
  texture.needsUpdate = !!image;
  return texture;
}
// Preserve the sign of the determinant when extracting a reflected transform.
function applyTransform(obj,d) {
  if (d.matrix) {
    obj.matrix.fromArray(d.matrix);
    const m = obj.matrix.clone(), columns = [0,4,8].map(i => new T.Vector3().fromArray(m.elements,i));
    const sizes = columns.map(v => v.length());
    if (columns[0].clone().cross(columns[1]).dot(columns[2]) < 0) sizes[0] *= -1;
    columns.forEach((v,i) => v.multiplyScalar(1/(sizes[i] || 1)).toArray(m.elements,4*i));
    obj.position.setFromMatrixPosition(obj.matrix); obj.scale.set(...sizes); obj.quaternion.setFromRotationMatrix(m);
  } else {
    if (d.position) obj.position.fromArray(d.position);
    if (d.rotation) obj.rotation.set(...d.rotation);
    if (d.quaternion) obj.quaternion.set(...d.quaternion);
    if (d.scale) obj.scale.fromArray(d.scale);
    obj.updateMatrix();
  }
  if (d.up) obj.up.fromArray(d.up);
  if (d.layers != null) obj.layers.mask = d.layers;
  return copyFields(obj,d,'uuid type name userData visible castShadow receiveShadow frustumCulled renderOrder matrixAutoUpdate matrixWorldAutoUpdate');
}
const byUUID = (items,make) => Object.fromEntries((items ?? []).map(d => [d.uuid,make(d)]));
export class ObjectLoader extends Loader {
  constructor(manager,registry) { super(manager); this.registry = registry; }
  static applyTransform = applyTransform;
  load(url,onLoad,onProgress,onError) {
    const base = this.resourcePath || LoaderUtils.extractUrlBase(this.path+url);
    this._file('json').load(url,async data => {
      const {root,ready} = this._parse(data,base);
      await ready; onLoad?.(root);
    },onProgress,onError);
  }
  parse(json,onLoad) {
    const {root,ready} = this._parse(json,this.resourcePath || this.path);
    if (ready) ready.then(() => onLoad?.(root),error => fail(null,error));
    else onLoad?.(root);
    return root;
  }
  async parseAsync(json) {
    const {root,ready} = this._parse(json,this.resourcePath || this.path);
    await ready; return root;
  }
  _parse(json,base) {
    const jobs = [], imageLoader = new ImageLoader(this.manager).setCrossOrigin(this.crossOrigin);
    function image(value) {
      if (typeof value === 'string') {
        let result;
        jobs.push(new Promise((ok,bad) => { result = imageLoader.load(LoaderUtils.resolveURL(value,base),ok,undefined,bad); }));
        return result;
      }
      if (value?.data) return {...value,data:typed(value.type ?? 'Uint8Array',value.data)};
      return value;
    }
    const geometries = byUUID(json.geometries,objectGeometry);
    const images = byUUID(json.images,d => Object.assign(new Source(Array.isArray(d.url) ? d.url.map(image) : image(d.url)),{uuid:d.uuid}));
    const textures = byUUID(json.textures,d => textureFromJSON(d,images));
    const loader = new MaterialLoader(this.manager,this.registry).setTextures(textures);
    const materials = byUUID(json.materials,d => loader.parse(d));
    const clips = new AnimationLoader().parse(json.animations ?? []);
    const animations = byUUID(clips,c => c), nodes = new Map(), links = [];
    function build(d) {
      const g = geometries[d.geometry], m = Array.isArray(d.material) ? d.material.map(id => materials[id]) : materials[d.material];
      const {color,intensity,distance,decay,near,far,fog} = d;
      let o;
      switch (d.type) {
        case 'Scene':
          o = new T.Scene();
          if (d.background !== undefined) o.background = typeof d.background === 'number' ? new T.Color(d.background) : textures[d.background] ?? null;
          if (d.environment) o.environment = textures[d.environment];
          if (fog) o.fog = Object.assign(fog.type === 'FogExp2' ? new FogExp2(fog.color,fog.density) : new Fog(fog.color,fog.near,fog.far),{name:fog.name ?? ''});
          copyFields(o,d,'backgroundBlurriness backgroundIntensity environmentIntensity');
          for (const key of ['backgroundRotation','environmentRotation']) if (d[key]) o[key] = new T.Euler(...d[key]);
          break;
        case 'Group': case 'Bone': case 'Camera': o = new T[d.type](); break;
        case 'PerspectiveCamera': o = new T.PerspectiveCamera(d.fov,d.aspect,near,far); break;
        case 'OrthographicCamera': o = new T.OrthographicCamera(d.left,d.right,d.top,d.bottom,near,far); break;
        case 'Light': case 'DirectionalLight': case 'AmbientLight': o = new T[d.type](color,intensity); break;
        case 'HemisphereLight': o = new T.HemisphereLight(color,d.groundColor,intensity); break;
        case 'RectAreaLight': o = new T.RectAreaLight(color,intensity,d.width,d.height); break;
        case 'SpotLight': o = new T.SpotLight(color,intensity,distance,d.angle,d.penumbra,decay); break;
        case 'PointLight': o = new T.PointLight(color,intensity,distance,decay); break;
        case 'LightProbe': o = new Materials.LightProbe(new SphericalHarmonics3().fromArray(d.sh),intensity); break;
        case 'Mesh': case 'SkinnedMesh': case 'Points': case 'Line': case 'LineSegments': o = new T[d.type](g,m); break;
        case 'LineLoop': o = new LineLoop(g,m); break;
        case 'InstancedMesh':
          o = new T.InstancedMesh(g,m,d.count);
          for (const key of ['instanceMatrix','instanceColor']) if (d[key]) o[key] = new T.InstancedBufferAttribute(
            typed(d[key].type ?? 'Float32Array',d[key].array),d[key].itemSize ?? (key === 'instanceMatrix' ? 16 : 3),d[key].normalized);
          break;
        case 'Sprite': o = new T.Sprite(m); if (d.center) o.center.set(...d.center); break;
        case 'LOD': o = new LOD(); copyFields(o,d,'autoUpdate'); break;
        default: o = new T.Object3D();
      }
      if (o.isCamera) { copyFields(o,d,'zoom view focus filmGauge filmOffset'); o.updateProjectionMatrix?.(); }
      if (d.shadow) {
        o.shadow ??= {};
        copyFields(o.shadow,d.shadow,'bias normalBias radius intensity');
        if (d.shadow.mapSize) o.shadow.mapSize = new T.Vector2(...d.shadow.mapSize);
        if (d.shadow.camera) o.shadow.camera = build(d.shadow.camera);
      }
      applyTransform(o,d);
      if (d.uuid) nodes.set(d.uuid,o);
      if (d.animations) o.animations = d.animations.map(id => animations[id]);
      if (g?.morphAttributes) {
        const list = Object.values(g.morphAttributes)[0];
        if (list) {
          o.morphTargetInfluences = d.morphTargetInfluences ?? list.map(() => 0);
          o.morphTargetDictionary = Object.fromEntries(list.map((a,i) => [a.name || String(i),i]));
        }
      }
      for (const child of d.children ?? []) o.add(build(child));
      if (d.skeleton || d.target || d.levels) links.push([o,d]);
      return o;
    }
    const root = build(json.object);
    root.updateMatrixWorld();
    const skeletons = byUUID(json.skeletons,d => Object.assign(new T.Skeleton(d.bones.map(id => nodes.get(id)),
      d.boneInverses?.map(v => new T.Matrix4().fromArray(v))),{uuid:d.uuid}));
    for (const [o,d] of links) {
      if (d.target && nodes.has(d.target)) o.target = nodes.get(d.target);
      if (d.skeleton) {
        copyFields(o,d,'bindMode');
        o.bind(skeletons[d.skeleton],d.bindMatrix ? new T.Matrix4().fromArray(d.bindMatrix) : new T.Matrix4());
      }
      for (const level of d.levels ?? []) o.addLevel(nodes.get(level.object),level.distance,level.hysteresis);
    }
    root.animations ??= clips;
    return {root,ready:jobs.length ? Promise.all(jobs) : null};
  }
}

export function createCanvasElement() {
  if (!globalThis.document) throw new Error('Canvas requires a DOM');
  const canvas = document.createElement('canvas');
  if (canvas.style) canvas.style.display = 'block';
  return canvas;
}
function drawImage(image) {
  const canvas = createCanvasElement();
  canvas.width = image.width; canvas.height = image.height;
  const ctx = canvas.getContext('2d');
  if (image.data) {
    const data = ctx.createImageData(image.width,image.height); data.data.set(image.data); ctx.putImageData(data,0,0);
  } else ctx.drawImage(image,0,0);
  return canvas;
}
export class ImageUtils {
  static getDataURL(image) {
    if (/^data:/i.test(image.src) || (!globalThis.document && !image.toDataURL)) return image.src;
    const canvas = image.toDataURL ? image : drawImage(image);
    return canvas.width > 2048 || canvas.height > 2048 ? canvas.toDataURL('image/jpeg',.6) : canvas.toDataURL('image/png');
  }
  static sRGBToLinear(image) {
    const {width,height} = image;
    if (!image.data) {
      const canvas = drawImage(image), ctx = canvas.getContext('2d');
      ctx.putImageData(this.sRGBToLinear(ctx.getImageData(0,0,width,height)),0,0);
      return canvas;
    }
    const data = image.data.slice(), scale = data instanceof Uint8Array || data instanceof Uint8ClampedArray ? 255 : 1;
    const channels = data.length/(width*height);
    for (let i=0;i<data.length;i++) {
      if (channels === 4 && i%4 === 3) continue;
      const v = data[i]/scale, x = v <= .04045 ? v/12.92 : ((v+.055)/1.055)**2.4;
      data[i] = scale === 1 ? x : Math.round(x*scale);
    }
    return globalThis.ImageData && image instanceof ImageData ? new ImageData(data,width,height) : {...image,data,width,height};
  }
}
function fit(texture,aspect,choose) {
  const image = texture.image, r = aspect/(image?.width ? image.width/image.height : 1);
  const x = choose(1,r), y = choose(1,1/r);
  (texture.repeat ??= new T.Vector2()).set(x,y); (texture.offset ??= new T.Vector2()).set((1-x)/2,(1-y)/2);
  return texture;
}
const compressed = new Map([[T.BC1Format,33777],[T.BC2Format,33778],[T.BC3Format,33779],[T.BC4Format,36283],[T.BC5Format,36285],
  ['bc6h-rgb-float',36494],['bc6h-rgb-ufloat',36495],[T.BC7Format,36492],[T.ETC2Format,37496],[T.ASTC4x4Format,37808]]);
const astc = ['4x4','5x4','5x5','6x5','6x6','8x5','8x6','8x8','10x5','10x6','10x8','10x10','12x10','12x12'];
const channels = new Map([[T.RGBAFormat,4],[1023,4],[T.RGBAIntegerFormat,4],[T.RGBFormat,3],[T.RGBIntegerFormat,3],
  [T.RGFormat,2],[T.RGIntegerFormat,2],[T.LuminanceAlphaFormat,2],[T.RedFormat,1],[1028,1],[T.RedIntegerFormat,1],
  [T.LuminanceFormat,1],[T.AlphaFormat,1],[T.DepthFormat,1],[T.DepthStencilFormat,1]]);
export const TextureUtils = {
  contain:(texture,aspect) => fit(texture,aspect,Math.max),
  cover:(texture,aspect) => fit(texture,aspect,Math.min),
  fill:texture => fit(texture,1,() => 1),
  getByteLength(width,height,format,type = T.UnsignedByteType) {
    const pixels = width*height, f = compressed.get(format) ?? format;
    if (channels.has(f)) {
      if ([1017,1018].includes(type)) return 2*pixels;
      if ([1020,35902].includes(type)) return 4*pixels;
      const size = ({1009:1,1010:1,1011:2,1012:2,1013:4,1014:4,1015:4,1016:2})[type];
      if (!size) throw new Error(`Unknown texture type ${type}`);
      return pixels*channels.get(f)*size;
    }
    if ([T.RGBA16FFormat,T.RGBA32FFormat,T.RG16FFormat,T.R16FFormat].includes(f)) return pixels*({rgba16float:8,rgba32float:16,rg16float:4,r16float:2})[f];
    if (f >= 35840 && f <= 35843) return Math.max(width,f%2 ? 16 : 8)*Math.max(height,8)/(f%2 ? 4 : 2);
    const block = astc[f-37808] ?? /^astc-([0-9]+x[0-9]+)-/.exec(f)?.[1];
    if (block) { const [x,y] = block.split('x'); return Math.ceil(width/x)*Math.ceil(height/y)*16; }
    const count = Math.ceil(width/4)*Math.ceil(height/4);
    if ([33776,33777,36196,37492,36283,36284].includes(f)) return 8*count;
    if ([33778,33779,37496,36492,36494,36495,36285,36286].includes(f)) return 16*count;
    throw new Error(`Unknown texture format ${format}`);
  }
};
export class VideoTexture extends T.Texture {
  isVideoTexture = true;
  constructor(video,mapping = T.UVMapping,wrapS = T.ClampToEdgeWrapping,wrapT = T.ClampToEdgeWrapping,magFilter = T.LinearFilter,
    minFilter = T.LinearFilter,format = T.RGBAFormat,type = T.UnsignedByteType,anisotropy = 1) {
    super(video,format,type); this.generateMipmaps = false; Object.assign(this,{mapping,wrapS,wrapT,magFilter,minFilter,anisotropy});
    if (video?.requestVideoFrameCallback) {
      const update = () => { if (!this.isDisposed) { this.needsUpdate = true; this._frame = video.requestVideoFrameCallback(update); } };
      this._frame = video.requestVideoFrameCallback(update);
    }
  }
  update() { if (!this.isDisposed && this.image?.readyState >= 2) this.needsUpdate = true; }
  clone() {
    const t = new this.constructor(this.image,this.mapping,this.wrapS,this.wrapT,this.magFilter,this.minFilter,this.format,this.type,this.anisotropy);
    for (const key of ['offset','repeat','center']) if (this[key]) t[key] = this[key].clone();
    return copyFields(t,this,'rotation colorSpace flipY generateMipmaps name');
  }
  dispose() { if (!this.isDisposed && this._frame !== undefined) this.image.cancelVideoFrameCallback?.(this._frame); super.dispose(); }
}
export class CompressedCubeTexture extends T.CompressedTexture {
  isCompressedCubeTexture = true; isCubeTexture = true;
  constructor(images = [],format,type) { super([],images[0]?.width,images[0]?.height,format); this.image = images; this.type = type; this.mapping = T.CubeReflectionMapping; }
  get images() { return this.image; }
  set images(images) { this.image = images; }
}
export class FramebufferTexture extends T.Texture {
  isFramebufferTexture = true;
  constructor(width,height) {
    super({width,height}); this.generateMipmaps = false; this.minFilter = T.NearestFilter; this.magFilter = T.NearestFilter; this.needsUpdate = true;
  }
}
const glEnums = new Map([
  [T.RGBAFormat,'RGBA'],[T.RedFormat,'RED'],[T.RGBA16FFormat,'RGBA'],[T.RGBA32FFormat,'RGBA'],[T.RG16FFormat,'RG'],[T.R16FFormat,'RED'],
  [T.DepthFormat,'DEPTH_COMPONENT'],[T.DepthStencilFormat,'DEPTH_STENCIL'],[35902,'UNSIGNED_INT_5_9_9_9_REV'],
  ...['REPEAT','CLAMP_TO_EDGE','MIRRORED_REPEAT','NEAREST','NEAREST_MIPMAP_NEAREST','NEAREST_MIPMAP_LINEAR','LINEAR','LINEAR_MIPMAP_NEAREST',
    'LINEAR_MIPMAP_LINEAR','UNSIGNED_BYTE','BYTE','SHORT','UNSIGNED_SHORT','INT','UNSIGNED_INT','FLOAT','HALF_FLOAT','UNSIGNED_SHORT_4_4_4_4',
    'UNSIGNED_SHORT_5_5_5_1',null,'UNSIGNED_INT_24_8','ALPHA','RGB','RGBA','LUMINANCE','LUMINANCE_ALPHA','DEPTH_COMPONENT','DEPTH_STENCIL',
    'RED','RED_INTEGER','RG','RG_INTEGER','RGB_INTEGER','RGBA_INTEGER'].map((key,i) => [1000+i,key])
]);
export function WebGLUtils(gl,extensions) {
  function convert(p,colorSpace) {
    const f = compressed.get(p) ?? p, srgb = colorSpace === T.SRGBColorSpace || colorSpace === T.DisplayP3ColorSpace;
    if (glEnums.get(f)) return gl[glEnums.get(f)] ?? null;
    if (f >= 512 && f <= 519) return f;
    const ext = (name,key) => (extensions?.get?.(name) ?? gl.getExtension?.(name))?.[key] ?? null;
    if (f >= 33776 && f <= 33779) {
      const rgb = srgb ? (f === 33776 ? 'SRGB' : 'SRGB_ALPHA') : f === 33776 ? 'RGB' : 'RGBA';
      return ext('WEBGL_compressed_texture_s3tc'+(srgb ? '_srgb' : ''),`COMPRESSED_${rgb}_S3TC_DXT${[1,1,3,5][f-33776]}_EXT`);
    }
    if (f >= 35840 && f <= 35843) return ext('WEBGL_compressed_texture_pvrtc',`COMPRESSED_${f >= 35842 ? 'RGBA' : 'RGB'}_PVRTC_${f%2 ? 2 : 4}BPPV1_IMG`);
    if (f === 36196) return ext('WEBGL_compressed_texture_etc1','COMPRESSED_RGB_ETC1_WEBGL');
    if (f === 37492 || f === 37496) {
      const key = 'COMPRESSED_'+(f === 37492 ? (srgb ? 'SRGB8' : 'RGB8')+'_ETC2' : (srgb ? 'SRGB8_ALPHA8' : 'RGBA8')+'_ETC2_EAC');
      return gl[key] ?? ext('WEBGL_compressed_texture_etc',key);
    }
    if (astc[f-37808]) return ext('WEBGL_compressed_texture_astc',`COMPRESSED_${srgb ? 'SRGB8_ALPHA8' : 'RGBA'}_ASTC_${astc[f-37808]}_KHR`);
    if (f >= 36283 && f <= 36286) return ext('EXT_texture_compression_rgtc',`COMPRESSED_${f%2 ? '' : 'SIGNED_'}RED_${f < 36285 ? 'RGTC1' : 'GREEN_RGTC2'}_EXT`);
    if (f === 36492 || f === 36494 || f === 36495) {
      const key = f === 36492 ? (srgb ? 'SRGB_ALPHA' : 'RGBA')+'_BPTC_UNORM' : `RGB_BPTC_${f === 36494 ? 'SIGNED' : 'UNSIGNED'}_FLOAT`;
      return ext('EXT_texture_compression_bptc',`COMPRESSED_${key}_EXT`);
    }
    return null;
  }
  return {convert};
}
