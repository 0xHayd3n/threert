import type { RenderTarget, WebGPURenderer } from './index.d.ts';

export declare const PMREM_SAMPLES: 64;
export declare const GPU_PMREM_WGSL: string;
export declare const GPU_IRRADIANCE_WGSL: string;

export declare class GpuHdrProbeSystem {
  device: unknown;
  enabled: boolean;
  disposed: boolean;
  constructor(device: unknown);
  init(): void;
  filterHdrAtlas(renderer: WebGPURenderer, srcTarget: RenderTarget, size: number, samples?: number): RenderTarget | null;
  measureHdrFaces(renderer: WebGPURenderer, srcTarget: RenderTarget, size: number): Promise<Float32Array | null>;
  dispose(): void;
}
