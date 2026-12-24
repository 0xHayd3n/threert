import type { Camera, Matrix4 } from './index.d.ts';

export declare const HIZ_MAX_WIDTH: 512;
export declare const HIZ_MAX_HEIGHT: 256;
export interface HiZMipDims {
  width: number;
  height: number;
  mipCount: number;
}
export declare function computeHiZMipDims(srcW: number, srcH: number): HiZMipDims;
export declare function hizMip0WGSL(samples: number): string;
export declare function hizMip0QuadWGSL(samples: number): string;
export declare const HIZ_REDUCE4_WGSL: string;
export declare const HIZ_REDUCE_WGSL: string;
export declare const HIZ_CULL_WGSL: string;

export declare class HiZOcclusionSystem {
  device: unknown;
  enabled: boolean;
  disposed: boolean;
  width: number;
  height: number;
  mipCount: number;
  constructor(device: unknown);
  init(): void;
  ensurePyramid(srcW: number, srcH: number): boolean;
  canReusePreviousFrame(camera: Camera | null, target?: unknown): boolean;
  invalidate(): void;
  build(
    encoder: unknown,
    depthView: unknown,
    srcW: number,
    srcH: number,
    samples: number,
    camera?: Camera | null,
    timestampWrites?: unknown,
  ): boolean;
  dispatchCull(
    encoder: unknown,
    cameraOrVp: Camera | Matrix4 | Float32Array,
    boundsBuf: unknown,
    indirectBuf: unknown,
    slotCount: number,
    options?: { occlusionFlag?: number; depthBias?: number; padPx?: number; timestampWrites?: unknown },
  ): boolean;
  dispose(): void;
}
