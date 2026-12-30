import type { WebGPUDevice } from './index.js';
export {}; // Keep ambient helper types private to this declaration module.

type GpuObject<Name extends string> = typeof globalThis extends Record<Name, { prototype: infer T }> ? T : unknown;
type Target<Format, Src, Dst> = {
  format: Format;
  blend: Record<'color' | 'alpha', { operation: 'add'; srcFactor: Src; dstFactor: Dst }>;
};

/** Defines oitWeight(depthZ, alpha, reversedDepth) and oitOutput(rgb, alpha, depthZ, reversedDepth). */
export declare const OIT_WEIGHT_WGSL: string;
export declare const OIT_BLEND_STATES: [
  Target<'rgba16float', 'one', 'one'>,
  Target<'r8unorm', 'zero', 'one-minus-src'>
];
export declare const OIT_COMPOSITE_WGSL: string;

export declare class WebGpuOitSystem {
  static enable(renderer: { device: WebGPUDevice; oit?: WebGpuOitSystem | null }, opts?: { format?: string }): WebGpuOitSystem;
  constructor(device: WebGPUDevice, opts?: { format?: string });
  readonly device: WebGPUDevice;
  readonly format: string;
  readonly width: number;
  readonly height: number;
  readonly accumTex: GpuObject<'GPUTexture'> | null;
  readonly revealTex: GpuObject<'GPUTexture'> | null;
  readonly accumView: GpuObject<'GPUTextureView'> | null;
  readonly revealView: GpuObject<'GPUTextureView'> | null;
  readonly compositePipeline: GpuObject<'GPURenderPipeline'> | null;
  readonly compositeBindGroup: GpuObject<'GPUBindGroup'> | null;
  /** Depth comparison for the caller's transparent draw pipeline, set by beginTransparentPass. */
  readonly depthCompare: 'less-equal' | 'greater-equal';
  ensureTargets(width: number, height: number): void;
  /** The caller draws with depth writes disabled and must end the returned pass. */
  beginTransparentPass(encoder: GpuObject<'GPUCommandEncoder'>, depthView: GpuObject<'GPUTextureView'>, reversedDepth?: boolean): GpuObject<'GPURenderPassEncoder'>;
  composite(encoder: GpuObject<'GPUCommandEncoder'>, hdrView: GpuObject<'GPUTextureView'>): void;
  dispose(): void;
}
