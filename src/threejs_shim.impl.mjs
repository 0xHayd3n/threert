export * from './scene.impl.mjs';
export * from './three_core_utils.mjs';
export * from './three_curves.mjs';
export * from './three_geometry_ext.mjs';
export * from './three_materials_ext.mjs';
export * from './three_animation.mjs';
export * from './three_loaders.mjs';
export * from './three_extras.mjs';
export * from './three_audio.mjs';
export * from './three_controls_ext.mjs';
export * from './three_xr.mjs';
export * from './three_jsm_extras.mjs';
export * from './three_tsl.mjs';
export * from './addon_splats.mjs';
export * from './addon_meshlet.mjs';
export * from './addon_nav.mjs';
export * from './addon_animgraph.mjs';
export * from './addon_vfx.mjs';
export * from './addon_softbody.mjs';
export { ArrayCamera, StereoCamera, LOD, LineLoop, LineDashedMaterial, AxesHelper, GridHelper, PolarGridHelper, ArrowHelper, BoxHelper, Box3Helper, PlaneHelper, CameraHelper, DirectionalLightHelper, PointLightHelper, SpotLightHelper, HemisphereLightHelper, SkeletonHelper } from './three_helpers.mjs';
export { decodeCompressedBlock, initBloodEngine } from './engine_abi.mjs';
export { generateAtmosphereLuts, generateCloudVolumes, generateStarCatalog, buildCurvedTerrainGrid } from './orbital_wasm.mjs';
export { RattleSoaScene, RattleSphereCuller, cullSpheresBatch, RattleMatrixBatch, RattleRig, RattleSkinEvaluator, evalSkinBatch, RattleFramePrep, RattleSpatialQuery } from './rattle_runtime.mjs';
import { AnimationClip, BufferAttribute, BufferGeometry, Group, Mesh, MeshPhysicalMaterial, DoubleSide, Color, DataTexture, SkinnedMesh, Texture } from './scene.impl.mjs';
import { Source } from './three_core_utils.mjs';
import { MeshPhongMaterial, MeshToonMaterial, MeshNormalMaterial, MeshDepthMaterial, MeshDistanceMaterial, MeshMatcapMaterial, ShadowMaterial } from './three_materials_ext.mjs';
import { attachAnimationClipHelpers } from './three_animation.mjs';
import { Loader, MaterialLoader } from './three_loaders.mjs';
import { GLTFLoaderV2 } from './three_extras.mjs';

Texture.Source = Source;
attachAnimationClipHelpers(AnimationClip);
Object.assign(MaterialLoader.MaterialRegistry, {
  MeshPhongMaterial, MeshToonMaterial, MeshNormalMaterial, MeshDepthMaterial,
  MeshDistanceMaterial, MeshMatcapMaterial, ShadowMaterial,
});
import { previewGeometry } from './fallback_geometry.mjs';
import { engine, wasm, parse, scratch, initRattleEngine as loadEngine } from './engine_abi.mjs';
import { parsePLY, parseSTL } from './mesh_formats.mjs';
import { glbRig } from './gltf_rig.mjs';
import { environmentData } from './ibl.mjs';
import { RendererSettings, composerKeys } from './renderer_common.mjs';
export { PMREMGenerator } from './ibl.mjs';
export { OrbitControls, FlyControls, TrackballControls } from './controls.mjs';
export { RingGeometry, LatheGeometry, TubeGeometry, ExtrudeGeometry } from './sweep_geometry.mjs';
import { WebGL2Renderer } from './three_rattle_webgl2.impl.mjs';
import { createWebGPU } from './three_rattle_webgpu.impl.mjs';
export { WebGL2Renderer, WebGL2Renderer as WebGLRenderer };
export const ACESFilmicToneMapping = 'aces', AgXToneMapping = 'agx', ReinhardToneMapping = 'reinhard', LinearToneMapping = 'linear';

export const CineonToneMapping = 'cineon', NoToneMapping = 'none';
export async function initRattleEngine(url,options) {
  const w = await loadEngine(url,options);
  // Finish possible memory.grow calls before a client takes zero-copy fleet views.
  if (w?.rattle_gen_pmrem_ibl || w?.rattle_gen_brdf_lut) environmentData();
  return w;
}
// All parser/geometry getters share transient slots. Copy before another call or memory.grow.
function readSlot(g, prim) {
  const w = wasm(), prefix = prim === undefined ? 'rattle_obj_' : 'rattle_glb_prim_';
  function read(name, Type = Float32Array) {
    const n = w[prefix+name+'_len'](prim), ptr = w[prefix+name+'_ptr'](prim);
    return new Type(w.memory.buffer, ptr, n).slice();
  }
  const p = read('positions'), n = read('normals'), uv = read('uvs'), indices = read('indices', Uint32Array);
  if (!p.length || p.length % 3 || indices.length % 3) throw new Error(`Malformed ${prefix} geometry`);
  g.setAttribute('position', new BufferAttribute(p, 3));
  if (indices.length) g.setIndex(new BufferAttribute(indices, 1));
  if (n.length === p.length && n.some(x => x !== 0)) g.setAttribute('normal', new BufferAttribute(n, 3));
  else g.computeVertexNormals();
  if (uv.length === p.length/3*2) g.setAttribute('uv', new BufferAttribute(uv, 2));
  return g;
}
class ProceduralGeometry extends BufferGeometry {
  constructor(kind,...args) {
    super(); this.type = new.target.name;
    // The fixed ABI has no slots for angle ranges or extra subdivisions.
    const slots = [3,3,4,4,3][kind] ?? 4;
    if (!engine?.rattle_build_geometry || args.length>slots) { previewGeometry(this,kind,...args); return; }
    const [a=0,b=0,c=0,d=0] = args;
    if (!engine.rattle_build_geometry(kind, a,b,c,d)) throw new Error(`Rattle geometry ${kind} failed`);
    readSlot(this);
  }
}
export class BoxGeometry extends ProceduralGeometry {
  constructor(width=1,height=1,depth=1,widthSegments=1,heightSegments=1,depthSegments=1) {
    const extra = [widthSegments,heightSegments,depthSegments];
    super(0,width,height,depth,...(extra.some(n => n!==1) ? extra : []));
    this.parameters = {width,height,depth,widthSegments,heightSegments,depthSegments};
  }
}
export class SphereGeometry extends ProceduralGeometry {
  constructor(radius=1,widthSegments=32,heightSegments=16,phiStart=0,phiLength=2*Math.PI,thetaStart=0,thetaLength=Math.PI) {
    const extra = phiStart || phiLength!==2*Math.PI || thetaStart || thetaLength!==Math.PI;
    super(1,radius,widthSegments,heightSegments,...(extra ? [phiStart,phiLength,thetaStart,thetaLength] : []));
    this.parameters = {radius,widthSegments,heightSegments,phiStart,phiLength,thetaStart,thetaLength};
  }
}
export class PlaneGeometry extends ProceduralGeometry { constructor(w=1,h=1,x=1,y=1) { super(2,w,h,x,y); } }
function cylinderOptions(heightSegments,openEnded,thetaStart,thetaLength) {
  return heightSegments!==1 || openEnded || thetaStart || thetaLength!==Math.PI*2 ? [heightSegments,openEnded,thetaStart,thetaLength] : [];
}
export class CylinderGeometry extends ProceduralGeometry {
  constructor(radiusTop=1,radiusBottom=1,height=1,radialSegments=32,heightSegments=1,openEnded=false,thetaStart=0,thetaLength=2*Math.PI) {
    super(3,radiusTop,radiusBottom,height,radialSegments,...cylinderOptions(heightSegments,openEnded,thetaStart,thetaLength));
    this.parameters = {radiusTop,radiusBottom,height,radialSegments,heightSegments,openEnded,thetaStart,thetaLength};
  }
}
export class ConeGeometry extends ProceduralGeometry {
  constructor(radius=1,height=1,radialSegments=32,heightSegments=1,openEnded=false,thetaStart=0,thetaLength=2*Math.PI) {
    super(4,radius,height,radialSegments,...cylinderOptions(heightSegments,openEnded,thetaStart,thetaLength));
    this.parameters = {radius,height,radialSegments,heightSegments,openEnded,thetaStart,thetaLength};
  }
}
export class TorusGeometry extends ProceduralGeometry { constructor(r=1,t=.4,n=12,m=48) { super(5,r,t,n,m); } }
export class CapsuleGeometry extends ProceduralGeometry { constructor(r=1,h=1,caps=8,n=24) { super(6,r,h,caps,n); } }
export class TorusKnotGeometry extends ProceduralGeometry { constructor(r=1,t=.4,n=96,m=12) { super(7,r,t,n,m); } }
export class IcosahedronGeometry extends ProceduralGeometry { constructor(r=1,detail=0) { super(8,r,detail); } }

class BinaryAssetLoader extends Loader {
  async loadAsync(url) {
    const resolved = this.manager.resolveURL((this.path || '') + url);
    this.manager.itemStart(resolved);
    try {
      const response = await fetch(resolved, this.requestHeader ? { headers: this.requestHeader } : undefined);
      if (!response.ok) throw new Error(`${resolved}: HTTP ${response.status}`);
      return await this.parse(await response.arrayBuffer(), resolved.slice(0, resolved.lastIndexOf('/') + 1));
    } catch (error) {
      this.manager.itemError(resolved);
      throw error;
    } finally {
      this.manager.itemEnd(resolved);
    }
  }
  load(url, onLoad, _progress, onError) { return this.loadAsync(url).then(onLoad, onError); }
}
// Copy every submesh before the next parse can replace the model or grow WASM memory.
export class ALOLoader extends BinaryAssetLoader {
  parse(bytes) {
    parse(bytes,'rattle_parse_alo');
    const w = wasm(), decoder = new TextDecoder();
    const submeshes = Array.from({length:w.rattle_alo_submesh_count()},(_,i) => {
      function read(name,Type = Float32Array) {
        const key = 'rattle_alo_sub_'+name, n = w[key+'_len'](i);
        return n ? new Type(w.memory.buffer,w[key+'_ptr'](i),n).slice() : new Type();
      }
      const geometry = new BufferGeometry(), indices = read('indices',Uint32Array);
      const skinIndices = read('skin_indices',Uint16Array), skinWeights = read('skin_weights');
      for (const [name,data,size] of [['position',read('positions'),3],['normal',read('normals'),3],['uv',read('uvs'),2],
        ['skinIndex',skinIndices,4],['skinWeight',skinWeights,4]]) {
        if (data.length) geometry.setAttribute(name,new BufferAttribute(data,size));
      }
      if (indices.length) geometry.setIndex(new BufferAttribute(indices,1));
      return {geometry,shaderName:decoder.decode(read('shader',Uint8Array)),boneIndex:w.rattle_alo_submesh_bone_index(i),
        skinIndices,skinWeights,boneMap:read('bone_map',Uint32Array)};
    });
    return {boneCount:w.rattle_alo_bone_count(),meshCount:w.rattle_alo_mesh_count(),proxyCount:w.rattle_alo_proxy_count(),submeshes};
  }
}
export class OBJLoader extends BinaryAssetLoader {
  parse(bytes) {
    parse(bytes, 'rattle_parse_obj');
    return new Group().add(new Mesh(readSlot(new BufferGeometry()), new MeshPhysicalMaterial()));
  }
}
export class STLLoader extends BinaryAssetLoader {
  parse(bytes) {
    if (!engine?.rattle_parse_stl) return parseSTL(bytes);
    parse(bytes,'rattle_parse_stl'); return readSlot(new BufferGeometry());
  }
}
export class PLYLoader extends BinaryAssetLoader {
  parse(bytes) {
    if (!engine?.rattle_parse_ply) return parsePLY(bytes);
    parse(bytes,'rattle_parse_ply'); return readSlot(new BufferGeometry());
  }
}
function glbImages(w) {
  return Array.from({length:w.rattle_glb_image_count?.() ?? 0},(_,i) => {
    const width = w.rattle_glb_image_width(i), height = w.rattle_glb_image_height(i);
    const len = w.rattle_glb_image_rgba_len(i), ptr = w.rattle_glb_image_rgba_ptr(i);
    if (!width || !height || !ptr || len !== width*height*4) return null;
    return new DataTexture(new Uint8Array(w.memory.buffer,ptr,len).slice(),width,height);
  });
}
export class GLTFLoader extends BinaryAssetLoader {
  constructor(manager) { super(manager); this._v2 = new GLTFLoaderV2(manager); }
  setDRACOLoader(loader) { this._v2.setDRACOLoader(loader); this._forceV2 = true; return this; }
  setKTX2Loader(loader) { this._v2.setKTX2Loader(loader); this._forceV2 = true; return this; }
  setMeshoptDecoder(decoder) { this._v2.setMeshoptDecoder(decoder); this._forceV2 = true; return this; }
  register(callback) { this._v2.register(callback); this._forceV2 = true; return this; }
  unregister(callback) { this._v2.unregister(callback); return this; }
  parseAsync(data, path = '') { return this._v2.parseAsync(data, path); }
  parse(bytes, path = '', onLoad, onError) {
    const useV2 = this._forceV2 || typeof bytes === 'string' ||
      (bytes && !(bytes instanceof ArrayBuffer) && !ArrayBuffer.isView(bytes)) ||
      (!engine?.rattle_parse_glb_full && !engine?.rattle_parse_glb);
    if (useV2) return this._v2.parse(bytes, path, onLoad, onError);
    try {
      const {count,full} = parse(bytes,'rattle_parse_glb_full','rattle_parse_glb'), scene = new Group();
      const textures = full ? glbImages(engine) : [];
      const skinCount = full && engine.rattle_glb_skin_count?.(), animCount = full && engine.rattle_glb_anim_count?.();
      const rig = !full || skinCount || animCount ? glbRig(bytes,scene,count) : null;
      scratch(64, (ptr, w) => {
        for (let i = 0; i < count; i++) {
          const geometry = readSlot(new BufferGeometry(), i);
          w.rattle_glb_prim_material_out(i, ptr);
          const m = new Float32Array(w.memory.buffer, ptr, 12);
          const material = new MeshPhysicalMaterial({ color: new Color(m[0],m[1],m[2]), opacity: m[3], transparent: m[3] < 1,
            roughness: m[4], metalness: m[5], emissive: new Color(m[6],m[7],m[8]), clearcoat: m[9], clearcoatRoughness: m[10], side: DoubleSide });
          if (full) material.map = textures[w.rattle_glb_prim_base_tex?.(i)] ?? null;
          if (rig) { rig.add(i,geometry,material); continue; }
          const mesh = new Mesh(geometry, material);
          if (m[11]) {
            w.rattle_glb_prim_matrix_out(i,ptr);
            mesh.matrix.fromArray(new Float32Array(w.memory.buffer, ptr,16)); mesh.matrixAutoUpdate = false;
          }
          scene.add(mesh);
        }
      });
      const result = { scene, scenes:[scene], primitiveCount:count, textures, animations:rig?.animations ?? [], skeletons:rig?.skeletons ?? [] };
      onLoad?.(result); return result;
    } catch (error) { if (onError) return onError(error); throw error; }
  }
}
// Section 8 image export. Always return owned bytes, never a transient WASM view.
export async function encodePNG(rgba,width,height) {
  if (!ArrayBuffer.isView(rgba) || !Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1 ||
      rgba.byteLength !== width*height*4) throw new Error('Expected width × height RGBA8 pixels');
  if (engine?.rattle_encode_png_rgba) return scratch(rgba.byteLength,(ptr,w) => {
    new Uint8Array(w.memory.buffer,ptr,rgba.byteLength).set(new Uint8Array(rgba.buffer,rgba.byteOffset,rgba.byteLength));
    const size = w.rattle_encode_png_rgba(ptr,width,height);
    if (!size || size !== w.rattle_png_out_len()) throw new Error('PNG encoding failed');
    return new Uint8Array(w.memory.buffer,w.rattle_png_out_ptr(),size).slice();
  });
  const canvas = new OffscreenCanvas(width,height);
  const pixels = new Uint8ClampedArray(rgba.buffer,rgba.byteOffset,rgba.byteLength);
  canvas.getContext('2d').putImageData(new ImageData(pixels,width,height),0,0);
  return new Uint8Array(await (await canvas.convertToBlob({type:'image/png'})).arrayBuffer());
}
export function hullTextures(size = 512) {
  const w = wasm(), bytes = w.rattle_gen_hull_textures(size);
  if (bytes !== size*size*4 || !bytes) throw new Error('Rattle hull texture generation failed');
  const texture = ptr => new DataTexture(new Uint8Array(w.memory.buffer,ptr,bytes).slice(),size,size);
  return { map: texture(w.rattle_tex_albedo_ptr()), normalMap: texture(w.rattle_tex_normal_ptr()), ormMap: texture(w.rattle_tex_orm_ptr()) };
}
export function createWalker(material) {
  const w = wasm();
  if (!w.rattle_build_skinned_walker_mesh()) throw new Error('Rattle walker mesh failed');
  const g = readSlot(new BufferGeometry()), n = 4*g.attributes.position.count;
  if (![n,n/2].includes(w.rattle_skin_indices_len()) || w.rattle_skin_weights_len() !== n) throw new Error('Bad walker skin layout');
  const indices = new Uint16Array(w.memory.buffer,w.rattle_skin_indices_ptr(),n).slice();
  const weights = new Float32Array(w.memory.buffer,w.rattle_skin_weights_ptr(),n).slice();
  g.setAttribute('skinIndex', new BufferAttribute(indices,4)).setAttribute('skinWeight',new BufferAttribute(weights,4));
  const mesh = new SkinnedMesh(g, material);
  mesh.bonePalette = new Float32Array(6*16);
  mesh.animate = time => {
    if (w.rattle_eval_walker_skeleton(time) !== 6 || w.rattle_bone_palette_byte_len() !== 384) throw new Error('Invalid walker palette');
    mesh.bonePalette.set(new Float32Array(w.memory.buffer,w.rattle_bone_palette_ptr(),96));
  };
  mesh.animate(0); return mesh;
}

export class WebGPURenderer extends RendererSettings {
  constructor(options = {}) {
    super(options);
    this.domElement = options.canvas ?? document.createElement('canvas');
    const params = new URLSearchParams(globalThis.location?.search);
    this.options = { ...options, canvas: this.domElement, backend: options.backend ?? params.get('backend') };
  }
  init() {
    if (this.isDisposed) return Promise.resolve(this);
    return this.initializing ??= this._initialize(false);
  }
  async _initialize(restoring) {
    const gpu = this.options.backend !== 'webgl2' && await createWebGPU(this.options);
    if (this.isDisposed) { gpu?.dispose(); return this; }
    // A canvas configured for WebGPU cannot be reused as a WebGL canvas.
    if (restoring && !gpu) throw new Error('Could not reacquire WebGPU device');
    const impl = this.impl = gpu || new WebGL2Renderer(this.options);
    this.backend = impl.backend; this.gpu = impl.gpu; this.sampleCount = impl.sampleCount;
    this.stats = impl.stats;
    this.info = impl.info; this.device = impl.device; this.capabilities = impl.capabilities;
    impl.shaderFamilies = this.shaderFamilies;
    impl._clear = this._clear; impl.setRenderTarget(this.getRenderTarget(), this.getActiveCubeFace?.() ?? 0, this.getActiveMipmapLevel?.() ?? 0);
    impl.onContextLost(event => {
      this._contextChanged(true,event);
      if (gpu && !this.isDisposed) {
        impl.dispose();
        this.initializing = this._initialize(true);
        this.initializing.catch(this.options.onError ?? console.error);
      }
    });
    impl.onContextRestored(event => {
      this.capabilities = impl.capabilities; this._contextChanged(false,event);
    });
    if (restoring) this._contextChanged(false,{device:impl.device});
    return this;
  }
  _releaseTargets() { this.impl?._releaseTargets?.(); }
  render(scene,camera) {
    if (this.isDisposed || this.isContextLost) return this.stats;
    if (!this.impl) throw new Error('Call await renderer.init() before rendering');
    return this.stats = this.impl.render(scene,camera,this);
  }
  async renderAsync(scene,camera) { await this.init(); return this.render(scene,camera); }
  beginFrame() { this.impl.beginFrame(); return this; }
  endFrame() { this.impl.endFrame(); return this; }
  setRenderTarget(target, face = 0, mip = 0) { super.setRenderTarget(target, face, mip); this.impl?.setRenderTarget(target, face, mip); return this; }
  clear(...args) { this.impl.clear(...args); return this; }
  readRenderTargetPixels(...args) { return this.impl.readRenderTargetPixels(...args); }
  readRenderTargetPixelsAsync(...args) { return this.impl.readRenderTargetPixelsAsync(...args); }
  createStorageBuffer(...args) { return this.impl.createStorageBuffer(...args); }
  writeBuffer(...args) { return this.impl.writeBuffer(...args); }
  dispatchCompute(...args) { return this.impl.dispatchCompute(...args); }
  dispose() {
    if (this.isDisposed) return;
    super.dispose(); this.impl?.dispose();
  }
}
export function createAutoRenderer(options = {}) { return new WebGPURenderer(options).init(); }
export class EffectComposer {
  passes = [];
  isDisposed = false;
  constructor(renderer, options = {}) {
    this.renderer = renderer;
    for (const key of [...composerKeys,'toneMappingExposure']) Object.defineProperty(this,key,{
      enumerable:true, get:() => renderer[key], set:value => renderer.setComposerOptions({[key]:value})
    });
    this.setComposerOptions(options);
  }
  setComposerOptions(options) { this.renderer.setComposerOptions(options); return this; }
  setSize(w,h) { this.renderer.setSize(w,h); for (const pass of this.passes) pass.setSize?.(w,h); }
  addPass(pass) { return this.insertPass(pass,this.passes.length); }
  insertPass(pass,index) {
    if (typeof pass === 'string') pass = {name:pass,enabled:true};
    this.passes.splice(index,0,pass); return this;
  }
  removePass(pass) {
    const i = this.passes.findIndex(p => p === pass || p.name === pass);
    if (i !== -1) {
      const [removed] = this.passes.splice(i,1);
      if (composerKeys.includes(removed.name)) this.setComposerOptions({[removed.name]:false});
    }
    return this;
  }
  render(scene,camera) {
    if (this.isDisposed) return;
    for (const pass of this.passes) {
      if (pass.scene && pass.camera && pass.enabled !== false) { scene = pass.scene; camera = pass.camera; }
      if (composerKeys.includes(pass.name)) this.setComposerOptions({[pass.name]:pass.enabled !== false && (pass.value ?? true)});
    }
    return this.renderer.render(scene,camera);
  }
  dispose() {
    if (this.isDisposed) return;
    this.isDisposed = true;
    for (const pass of new Set(this.passes)) pass.dispose?.();
    this.passes.length = 0; this.renderer.dispose();
  }
}
