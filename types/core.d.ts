import type {
  RendererCanvas, RendererCapabilities, RendererOptions as BaseOptions, WebGPUBackendBase,
  WebGPUDevice, WebGPURendererBase,
} from './index.js';

export {
  Vector2, Vector3, Vector4, Matrix3, Matrix4, Quaternion, Euler, Color, Box3, Sphere, Frustum, Plane, Ray, MathUtils,
  Object3D, Group, Scene, Mesh, InstancedMesh, PerspectiveCamera, OrthographicCamera, LOD,
  BufferAttribute, BufferGeometry, BoxGeometry, SphereGeometry, PlaneGeometry,
  Material, MeshBasicMaterial, MeshStandardMaterial, MeshPhysicalMaterial, ShaderMaterial,
  Texture, DataTexture, RenderTarget, DepthTexture, FrameGraph,
  Light, AmbientLight, HemisphereLight, DirectionalLight, PointLight, SpotLight,
  ACESFilmicToneMapping, AgXToneMapping, LinearToneMapping, NoToneMapping,
  FrontSide, BackSide, DoubleSide, SRGBColorSpace, LinearSRGBColorSpace,
  EffectComposer, initRattleEngine, initBloodEngine, RattleSoaScene, RattleSphereCuller,
} from './index.js';
export { BloodParticleBuffer, BloodMatrixBatch } from './blood.js';
export type {
  BloodEngineExports, ComposerOptions, ComposerPass, ComputeHook, ComputeHookContext, ComputeHookStage, ComputePass,
  EngineExports, EngineOptions, FrameGraphPass, FrameGraphTargetDescriptor, FramePass, GpuCullerAttachOptions,
  RendererCanvas, RenderStats, RenderTargetOptions, StorageBuffer, ToneMapping, WebGPUDevice, WebGPUSubsystems,
} from './index.js';

export type RendererOptions<C extends RendererCanvas = RendererCanvas> = Omit<BaseOptions<C>, 'backend'> & {
  backend?: 'webgpu' | 'auto';
};
export type WebGPUBackend<C extends RendererCanvas = RendererCanvas> = WebGPUBackendBase<C>;
export interface WebGPURenderer<C extends RendererCanvas = RendererCanvas> extends WebGPURendererBase<C, 'webgpu'> {}
/** WebGPU only: init rejects when a device cannot be acquired. No fallback context or XR manager. */
export class WebGPURenderer<C extends RendererCanvas = RendererCanvas> {
  constructor(options?: RendererOptions<C>);
  readonly options: RendererOptions<C> & { canvas: C; backend: 'webgpu' };
  readonly impl?: WebGPUBackend<C>;
  init(): Promise<this & {
    readonly backend: 'webgpu'; readonly impl: WebGPUBackend<C>;
    readonly device: WebGPUDevice; readonly capabilities: RendererCapabilities<'webgpu'>;
  }>;
}
