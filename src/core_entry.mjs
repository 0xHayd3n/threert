// The full facade builds on this entry. Keep its optional backends out of this graph.
import { initRattleEngine as loadEngine } from './engine_abi.mjs';
import { environmentData } from './ibl.mjs';
import { RendererSettings, composerKeys } from './renderer_common.mjs';
import { createWebGPU } from './three_rattle_webgpu.impl.mjs';

export { Vector2, Vector3, Vector4, Matrix3, Quaternion, Box3, Sphere, Frustum, Plane, Ray,
  FrontSide, BackSide, DoubleSide } from './math_ext.mjs';
export { MathUtils } from './three_core_utils.mjs';
export { Matrix4, Euler, Object3D, Group, Scene, Mesh, InstancedMesh, PerspectiveCamera, OrthographicCamera,
  BufferAttribute, BufferGeometry, MeshBasicMaterial, MeshStandardMaterial, MeshPhysicalMaterial, DataTexture,
  Light, AmbientLight, HemisphereLight, DirectionalLight, PointLight, SpotLight } from './scene.impl.mjs';
export { LOD } from './three_helpers.mjs';
export { BoxGeometry, SphereGeometry, PlaneGeometry } from './fallback_geometry.mjs';
export { Color, Material, ShaderMaterial } from './shader_materials.mjs';
export { Texture, RenderTarget, DepthTexture, FrameGraph } from './render_resources.mjs';
export { SRGBColorSpace, LinearSRGBColorSpace } from './three_constants.mjs';
export { initBloodEngine } from './engine_abi.mjs';
export { RattleSoaScene, RattleSphereCuller } from './rattle_runtime.mjs';
export { BloodParticleBuffer, BloodMatrixBatch } from './blood_runtime.mjs';
export const ACESFilmicToneMapping = 'aces', AgXToneMapping = 'agx', LinearToneMapping = 'linear', NoToneMapping = 'none';

export async function initRattleEngine(url,options) {
  const w = await loadEngine(url,options);
  // Finish possible memory.grow calls before a client takes zero-copy fleet views.
  if (w?.rattle_gen_pmrem_ibl || w?.rattle_gen_brdf_lut) environmentData();
  return w;
}

export class WebGPURenderer extends RendererSettings {
  constructor(options = {}) {
    super(options);
    this.domElement = options.canvas ?? document.createElement('canvas');
    this.options = { ...options, canvas: this.domElement, backend: 'webgpu' };
  }
  init() {
    if (this.isDisposed) return Promise.resolve(this);
    return this.initializing ??= this._initialize(false);
  }
  _createBackend() { return createWebGPU(this.options); }
  async _initialize(restoring) {
    const impl = await this._createBackend(restoring);
    if (this.isDisposed) { impl?.dispose(); return this; }
    if (!impl) throw new Error(restoring ? 'Could not reacquire WebGPU device' : 'WebGPU is unavailable');
    this.impl = impl;
    this.backend = impl.backend; this.gpu = impl.gpu; this.sampleCount = impl.sampleCount;
    this.stats = impl.stats;
    this.info = impl.info; this.device = impl.device; this.capabilities = impl.capabilities;
    impl.shaderFamilies = this.shaderFamilies;
    impl._clear = this._clear; impl.setRenderTarget(this.getRenderTarget(), this.getActiveCubeFace(), this.getActiveMipmapLevel());
    impl.onContextLost(event => {
      this._contextChanged(true,event);
      if (impl.backend === 'webgpu' && !this.isDisposed) {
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
  async compileAsync(scene,camera) {
    if (!scene || !camera) return new Set();
    if (!this.impl) await this.init();
    if (this.isDisposed || this.isContextLost) return new Set();
    return this.impl.compileAsync(scene,camera,this);
  }
  beginFrame() { this.impl.beginFrame(); return this; }
  endFrame() { this.impl.endFrame(); return this; }
  setRenderTarget(target, face = 0, mip = 0) { super.setRenderTarget(target, face, mip); this.impl?.setRenderTarget(target, face, mip); return this; }
  clear(...args) { this.impl.clear(...args); return this; }
  readRenderTargetPixels(...args) { return this.impl.readRenderTargetPixels(...args); }
  readRenderTargetPixelsAsync(...args) { return this.impl.readRenderTargetPixelsAsync(...args); }
  createStorageBuffer(...args) { return this.impl.createStorageBuffer(...args); }
  writeBuffer(...args) { return this.impl.writeBuffer(...args); }
  dispatchCompute(...args) { return this.impl.dispatchCompute(...args); }
  attachGpuDrivenScene(scene,meshes,options) {
    if (!this.impl?.attachGpuDrivenScene || this.isDisposed) throw new Error('GPU scenes require an initialized WebGPU renderer');
    return this.impl.attachGpuDrivenScene(scene,meshes,options);
  }
  attachGpuCuller(culler,mesh,options) {
    if (!this.impl?.attachGpuCuller || this.isDisposed) throw new Error('GPU culling requires an initialized WebGPU renderer');
    return this.impl.attachGpuCuller(culler,mesh,options);
  }
  dispose() {
    if (this.isDisposed) return;
    super.dispose(); this.impl?.dispose();
  }
}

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
