import type { Camera } from './index.d.ts';

export declare const GPU_SKIN_MAX_BONES: 64;
export declare const GPU_SKIN_BLEND_WGSL: string;
export declare const GPU_PARTICLE_STRIDE_FLOATS: 16;
export declare const GPU_PARTICLE_SIM_WGSL: string;
export declare const GPU_PARTICLE_DRAW_WGSL: string;

export declare class GpuSkinBlender {
  device: unknown;
  maxInstances: number;
  maxBones: number;
  enabled: boolean;
  disposed: boolean;
  worldBuf: unknown;
  paletteBuf: unknown;
  constructor(device: unknown, options?: { maxInstances?: number; maxBones?: number });
  init(): void;
  uploadSkeleton(parentsI32: Int32Array, bindInversesF32: Float32Array): void;
  dispatch(
    encoder: unknown,
    options: {
      instanceCount: number;
      boneCount: number;
      poseAF32?: Float32Array;
      poseBF32?: Float32Array;
      weightsF32?: Float32Array;
      poseA?: Float32Array;
      poseB?: Float32Array;
      weights?: Float32Array;
      timestampWrites?: unknown;
    },
  ): boolean;
  dispose(): void;
}

export interface GpuParticleEmitSpec {
  x?: number;
  y?: number;
  z?: number;
  vx?: number;
  vy?: number;
  vz?: number;
  life?: number;
  r?: number;
  g?: number;
  b?: number;
  a?: number;
  sizeStart?: number;
  sizeEnd?: number;
  drag?: number;
  gravityZ?: number;
}
export declare class GpuComputeParticles {
  device: unknown;
  capacity: number;
  enabled: boolean;
  disposed: boolean;
  constructor(device: unknown, options?: { capacity?: number });
  init(): void;
  emit(spec: GpuParticleEmitSpec): void;
  step(encoder: unknown, dt: number, options?: { turbulence?: number; timestampWrites?: unknown }): boolean;
  draw(
    pass: unknown,
    camera: Camera,
    options?: { format?: string; colorFormats?: readonly string[] | null; depthFormat?: string | null; sampleCount?: number },
  ): boolean;
  dispose(): void;
}
