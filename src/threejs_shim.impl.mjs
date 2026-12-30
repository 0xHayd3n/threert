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
import { BufferAttribute, BufferGeometry, Group, Mesh, MeshPhysicalMaterial, DoubleSide, Color, DataTexture, SkinnedMesh } from './scene.impl.mjs';
import { Loader } from './three_loaders.mjs';
import { GLTFLoaderV2 } from './three_extras.mjs';
import { ProceduralGeometry, readSlot } from './fallback_geometry.mjs';
import { engine, wasm, parse, scratch } from './engine_abi.mjs';
import { parsePLY, parseSTL } from './mesh_formats.mjs';
import { glbRig } from './gltf_rig.mjs';
import { WebGPURenderer as CoreRenderer } from './core_entry.mjs';
import { WebXRManager } from './three_xr.mjs';
export { BoxGeometry, SphereGeometry, PlaneGeometry, ACESFilmicToneMapping, AgXToneMapping,
  LinearToneMapping, NoToneMapping, initRattleEngine, EffectComposer } from './core_entry.mjs';
export { PMREMGenerator } from './ibl.mjs';
export { OrbitControls, FlyControls, TrackballControls } from './controls.mjs';
export { RingGeometry, LatheGeometry, TubeGeometry, ExtrudeGeometry } from './sweep_geometry.mjs';
import { WebGL2Renderer } from './three_rattle_webgl2.impl.mjs';
export { WebGL2Renderer, WebGL2Renderer as WebGLRenderer };
export const ReinhardToneMapping = 'reinhard', CineonToneMapping = 'cineon';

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

// CoreRenderer forwards attachGpuDrivenScene and passes this facade as the
// live settings object, including caller-owned csm/oit/taa and lighting systems.
export class WebGPURenderer extends CoreRenderer {
  constructor(options = {}) {
    super(options);
    this.xr = this._animation = new WebXRManager(this);
    this.options.backend = options.backend ?? new URLSearchParams(globalThis.location?.search).get('backend');
  }
  async _createBackend(restoring) {
    const gpu = this.options.backend !== 'webgl2' && await super._createBackend();
    if (gpu) {
      gpu.xr = gpu._animation = new WebXRManager(gpu);
      return gpu;
    }
    // A canvas configured for WebGPU cannot be reused as a WebGL canvas.
    if (restoring || this.isDisposed) return null;
    const gl = new WebGL2Renderer(this.options);
    if (this.reversedDepthBuffer) {
      this.reversedDepthBuffer = false; this._clear.depth = 1;
    }
    return gl;
  }
}
export function createAutoRenderer(options = {}) { return new WebGPURenderer(options).init(); }
