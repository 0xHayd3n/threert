import type { Camera, ComputeHookContext, WebGPUDevice } from './index.js';

export interface TaaJitter {
  /** Pixel offsets at the internal rendering resolution, positive y down. */
  x: number;
  y: number;
  ndcX: number;
  ndcY: number;
}

export declare function halton(index: number, base: number): number;
/** Zero-based frame index, default period 16. Pass internal render dimensions. */
export declare function haltonJitter(frameIndex: number, width: number, height: number, period?: number): TaaJitter;

type MatrixElements = number[] | Float32Array | Float64Array;
/** Copies a column-major perspective projection; pass the input as out for in-place operation. */
export declare function applyProjectionJitter<T extends MatrixElements>(projElements: T, ndcX: number, ndcY: number): T;
export declare function applyProjectionJitter<T extends MatrixElements>(projElements: ArrayLike<number>, ndcX: number, ndcY: number, out: T): T;

/** Fragment helper computeMotionVector(currentClip, previousClip) returns currentUV - previousUV. */
export declare const TAA_VELOCITY_WGSL: string;
/** Compute entry point main, workgroup size 8 x 8 x 1. */
export declare const TAA_RESOLVE_WGSL: string;

export interface TaaResolveOptions {
  /** Temporal history contribution before Karis weighting, default 0.9. */
  historyWeight?: number;
  /** Neighborhood standard deviations for YCoCg clipping, default 1.25. */
  varianceGamma?: number;
  /** Contrast-adaptive sharpening in [0, 1], default 0.15. */
  sharpen?: number;
  /** Select the largest depth for velocity dilation instead of the smallest. */
  reversedDepth?: boolean;
  /** Discard history for this resolve. */
  reset?: boolean;
}

export interface WebGpuTaaOptions extends Omit<TaaResolveOptions, 'reset'> {
  /** Internal / display resolution ratio, default 1. */
  renderScale?: number;
  jitterPeriod?: number;
  /** Reset above this world-space camera displacement, default 2. */
  teleportThreshold?: number;
}

type TextureView = NonNullable<ComputeHookContext['colorView']>;
type Texture = typeof globalThis extends { GPUTexture: { prototype: infer T } } ? T : {
  readonly label: string; readonly width: number; readonly height: number; readonly format: string;
  createView(): TextureView;
  destroy(): void;
};
type TaaCamera = Pick<Camera, 'getWorldPosition'> | { matrixWorld: { elements: ArrayLike<number> } }
  | { position: { x: number; y: number; z: number } };

/** System-owned ping-pong result. Do not destroy it or keep it across resizes. */
export interface TaaOutput {
  view: TextureView;
  texture: Texture;
  width: number;
  height: number;
}

export declare class WebGpuTaaSystem {
  static enable(renderer: { device: WebGPUDevice; taa?: WebGpuTaaSystem | null }, opts?: WebGpuTaaOptions): WebGpuTaaSystem;
  constructor(device: WebGPUDevice, opts?: WebGpuTaaOptions);
  readonly device: WebGPUDevice;
  readonly disposed: boolean;
  renderScale: number;
  historyWeight: number;
  varianceGamma: number;
  sharpen: number;
  jitterPeriod: number;
  teleportThreshold: number;
  reversedDepth: boolean;
  readonly outWidth: number;
  readonly outHeight: number;
  readonly renderWidth: number;
  readonly renderHeight: number;
  readonly velocityTex: Texture | null;
  /** Clear this rg16float opaque-pass attachment to zero every frame. */
  readonly velocityView: TextureView | null;
  readonly historyTex: readonly Texture[];
  readonly historyViews: readonly TextureView[];
  readonly historyIndex: number;
  readonly needsReset: boolean;
  readonly frameIndex: number;
  readonly jitter: TaaJitter;
  readonly prevViewProj: Float32Array;
  readonly currViewProj: Float32Array;

  /** Idempotent. Also invoked by ensureTargets. */
  init(): void;
  /** Returns true if targets were allocated or resized. */
  ensureTargets(outWidth: number, outHeight: number, renderScale?: number): boolean;
  /** Call after ensureTargets, before jittering the projection for rasterization. */
  beginFrame(camera: TaaCamera | null, unjitteredViewProjElements: ArrayLike<number>): TaaJitter;
  /** Borrowed previous transform, stable across draws within the current frame. */
  getPrevModel(object: object, currModel16: ArrayLike<number>): Float32Array;
  /** Single-sample render-resolution HDR and depth views. Record once per queue submission. */
  resolve(encoder: ComputeHookContext['encoder'], colorView: TextureView, depthView: TextureView, opts?: TaaResolveOptions): TaaOutput;
  resetHistory(): void;
  dispose(): void;
}
