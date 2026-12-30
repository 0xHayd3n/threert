import type { Camera, ComputeHookContext, Matrix4Like, StorageBuffer, WebGPUDevice } from './index.js';
import type { HiZOcclusionSystem } from './webgpu_hiz.js';

export declare const GPU_INSTANCE_FLOATS: 20;
export declare const GPU_SPHERE_FLOATS: 4;
export declare const GPU_META_U32S: 4;
export declare const GPU_DRIVEN_PASS1_WGSL: string;
export declare const GPU_DRIVEN_PASS2_WGSL: string;
export declare const GPU_DRIVEN_PASS1_SUBGROUPS_WGSL: string;
export declare const GPU_DRIVEN_PASS2_SUBGROUPS_WGSL: string;

export interface GpuDrivenSceneOptions {
  capacity?: number;
  maxArchetypes?: number;
  useHiZ?: boolean;
  /** Raw hizView is a reverse-Z min pyramid. The renderer's hiz system always supplies forward depth. */
  reversedDepth?: boolean;
}
export interface GpuDrivenArchetype {
  indexCount: number;
  firstIndex?: number;
  baseVertex?: number;
  /** Per-pass visible index budget. Defaults to scene capacity; excess instances are dropped. */
  maxInstances?: number;
}
export interface GpuDrivenRange {
  /** In u32 elements. Bind the index stream at byte offset 4 * baseOffset. */
  readonly baseOffset: number;
  readonly maxInstances: number;
  /** Byte offset for drawIndexedIndirect. */
  readonly indirectOffset: number;
}
export interface GpuDrivenDraw extends GpuDrivenRange {
  readonly indicesBuffer: StorageBuffer;
  readonly indirectBuffer: StorageBuffer;
}
export interface GpuDrivenPassOptions {
  /** Borrowed pyramid built by HiZOcclusionSystem.build(encoder, ..., camera). */
  hiz?: HiZOcclusionSystem;
  /** Alternatively, a full r32float mip-chain view, previous in pass 1 or fresh in pass 2. */
  hizView?: ComputeHookContext['depthView'];
  depthBias?: number;
  padPx?: number;
}
export interface GpuDrivenPass1Options extends GpuDrivenPassOptions {
  /** Set false after a camera cut. Defaults to hiz.valid or the presence of a raw view. */
  hasPrevHiZ?: boolean;
  /** Previous camera projection * view in the camera's depthClip convention. */
  prevVp?: Matrix4Like | ArrayLike<number>;
  projScaleY?: number;
  minPixelRadius?: number;
}
export interface GpuDrivenStats {
  capacity: number;
  /** High-water instance index + 1, including hidden slots. */
  count: number;
  archetypes: number;
  usesSubgroups: boolean;
  lastUploadedBytes: number;
  twoPassEnabled: boolean;
}
export declare class GpuDrivenScene {
  constructor(device: WebGPUDevice, options?: GpuDrivenSceneOptions);
  readonly device: WebGPUDevice;
  readonly capacity: number;
  readonly maxArchetypes: number;
  readonly count: number;
  readonly useHiZ: boolean;
  readonly reversedDepth: boolean;
  readonly usesSubgroups: boolean;
  readonly disposed: boolean;
  readonly lastUploadedBytes: number;
  /** Register all types before acquiring draw handles. */
  registerArchetype(archetypeId: number, options: GpuDrivenArchetype): GpuDrivenRange;
  setInstance(index: number, matrix16: Matrix4Like | ArrayLike<number>, sphere4: ArrayLike<number>, rgba4?: ArrayLike<number>, archetypeId?: number): void;
  setTransform(index: number, matrix16: Matrix4Like | ArrayLike<number>, sphere4?: ArrayLike<number>): void;
  setColor(index: number, r: number, g: number, b: number, a?: number): void;
  setVisible(index: number, visible: boolean): void;
  /** Upload dirty instance, sphere and metadata spans, returning the total byte count. */
  flushDirty(): number;
  /** Flush changes, reset both command buffers and cull against the previous pyramid. */
  dispatchPass1(encoder: ComputeHookContext['encoder'], camera: Camera, options?: GpuDrivenPass1Options): boolean;
  /** After drawing pass 1 and rebuilding Hi-Z, retest only previously occluded instances. */
  dispatchPass2(encoder: ComputeHookContext['encoder'], camera: Camera, options?: GpuDrivenPassOptions): boolean;
  readonly twoPassEnabled: boolean;
  getInstanceBuffer(): StorageBuffer;
  getPass1Draw(archetypeId: number): GpuDrivenDraw;
  getPass2Draw(archetypeId: number): GpuDrivenDraw;
  getStats(): GpuDrivenStats;
  dispose(): void;
}
