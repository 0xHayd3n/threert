import type { Camera, Matrix4, StorageBuffer, Vector3Like, WebGPUDevice } from './index.js';
export {}; // Keep ambient helper types private to this declaration module.

type GpuObject<Name extends string> = typeof globalThis extends Record<Name, { prototype: infer T }> ? T : unknown;
type LightDirection = Vector3Like | ArrayLike<number>;
type CascadeCamera = Pick<Camera, 'projectionMatrix' | 'projectionMatrixInverse' | 'matrixWorld'>;
type CascadeMatrix = Matrix4 | Float32Array | Float64Array;
interface CascadeViewport {
  x: number;
  y: number;
  width: number;
  height: number;
  /** Column-major light VP backed by the system's uniformData. */
  viewProj: Float32Array;
}
interface CsmOptions {
  cascades?: number;
  tileSize?: number;
  maxDistance?: number;
  lambda?: number;
  pcss?: boolean;
  lightSize?: number;
  bias?: number;
  normalBias?: number;
  blendFraction?: number;
  strength?: number;
}

export declare const CSM_MAX_CASCADES: 4;
export declare const CSM_UNIFORM_FLOATS: 80;
export declare const CSM_SHADOW_WGSL: string;
export declare function computeCascadeSplits(near: number, far: number, cascadeCount?: number, lambda?: number, maxDistance?: number): Float32Array;
/** Supply current camera matrices and a world direction pointing toward the sun. */
export declare function computeStabilizedCascadeMatrix(camera: CascadeCamera, sunDir: LightDirection, nearSplit: number, farSplit: number, tileSize: number): Float32Array;
export declare function computeStabilizedCascadeMatrix<T extends CascadeMatrix>(camera: CascadeCamera, sunDir: LightDirection, nearSplit: number, farSplit: number, tileSize: number, outMat: T): T;

export declare class CascadedShadowSystem {
  static enable(renderer: { device: WebGPUDevice; csm?: CascadedShadowSystem | null }, opts?: CsmOptions): CascadedShadowSystem;
  constructor(device: WebGPUDevice | null, opts?: CsmOptions);
  readonly device: WebGPUDevice | null;
  readonly cascades: number;
  readonly tileSize: number;
  maxDistance: number;
  lambda: number;
  pcss: boolean;
  lightSize: number;
  bias: number;
  normalBias: number;
  blendFraction: number;
  strength: number;
  readonly atlasTex: GpuObject<'GPUTexture'> | null;
  readonly atlasView: GpuObject<'GPUTextureView'> | null;
  readonly sampler: GpuObject<'GPUSampler'> | null;
  readonly uniformBuffer: StorageBuffer | null;
  readonly uniformData: Float32Array;
  readonly viewports: CascadeViewport[];
  init(): void;
  /** Returned viewports are reused on subsequent updates. */
  update(camera: CascadeCamera & { near: number; far: number }, lightDirection: LightDirection): CascadeViewport[];
  dispose(): void;
}
