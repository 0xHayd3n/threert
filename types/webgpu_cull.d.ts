import type { Camera } from './index.d.ts';

export declare const CULL_FLAG_FRUSTUM: 1;
export declare const CULL_FLAG_DISTANCE: 2;
export declare const BOUNDS_STRIDE_FLOATS: 8;
export declare const BOUNDS_STRIDE_BYTES: 32;
export declare const CULL_UNIFORM_BYTES: 128;
export declare const CULL_WGSL: string;
export declare const COMPACT_WGSL: string;
export declare const COMPACT_SUBGROUPS_WGSL: string;
export declare const COMPACT_LOD_WGSL: string;

export declare function extractFrustumPlanes(camera: Camera, out?: Float32Array, viewProjection?: Float32Array | Float64Array | null): Float32Array;
export declare function cullSphereCPU(planes: Float32Array, cx: number, cy: number, cz: number, r: number): boolean;
export interface SplitLodResult {
  near: number[];
  far: number[];
}
export declare function cullSplitLodCPU(
  planes: Float32Array,
  camPos: { x: number; y: number; z: number },
  spheres: Float32Array,
  options?: { projScaleY?: number; minPixelRadius?: number; lodSplitDistSq?: number; maxDistSq?: number },
): SplitLodResult;

export declare class GPUCuller {
  device: unknown;
  capacity: number;
  enabled: boolean;
  readonly usesSubgroups: boolean;
  disposed: boolean;
  boundsBuf: unknown;
  boundsData: Float32Array;
  constructor(device: unknown, capacity?: number);
  init(): void;
  ensureCapacity(slotCount: number): void;
  setSlot(
    slot: number,
    cx: number,
    cy: number,
    cz: number,
    radius: number,
    baseInstances: number,
    flags?: number,
    minDistSq?: number,
    maxDistSq?: number,
  ): void;
  dispatchIndirectCull(
    encoder: unknown,
    camera: Camera,
    indirectBuffer: unknown,
    slotCount: number,
    options?: { projScaleY?: number; minPixelRadius?: number; timestampWrites?: unknown; forceDispatch?: boolean },
  ): boolean;
  dispatchInstanceCompaction(
    encoder: unknown,
    camera: Camera,
    spheresBuffer: unknown,
    outIndicesBuffer: unknown,
    indirectBuffer: unknown,
    instanceCount: number,
    options?: { projScaleY?: number; minPixelRadius?: number; timestampWrites?: unknown },
  ): boolean;
  dispose(): void;
}
