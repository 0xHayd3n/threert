import type { StorageBuffer, WebGPUDevice } from './index.js';

export const LIGHTING_UNIFORM_BYTES: 256;
export function gtaoSsgiWGSL(samples: number): string;
export function gtaoDenoiseWGSL(samples: number): string;
export function ssrComputeWGSL(samples: number): string;
export const AUTO_EXPOSURE_HIST_WGSL: string;
export const AUTO_EXPOSURE_ADAPT_WGSL: string;

export interface LightingComputeOptions {
  /** Both view-projection matrices are needed for dispatch to succeed. */
  invViewProj?: ArrayLike<number>;
  viewProj?: ArrayLike<number>;
  cameraPosition?: ArrayLike<number>;
  projectionMatrix?: ArrayLike<number>;
  sunView?: ArrayLike<number>;
  resetHistory?: boolean;
  quality?: 'high' | 'balanced' | 'performance';
  space?: boolean;
  /** Built-in zero-to-one scene projection and SSR without a weather mask. */
  scenePbr?: boolean;
  wetFactor?: number;
  nightFactor?: number;
  waterLevel?: number;
  dt?: number;
  near?: number;
  far?: number;
  contactGain?: number;
  temporal?: boolean;
  temporalAlpha?: number;
  terrainContactMask?: number;
  maxSpanPx?: number;
  gtao?: boolean;
  ssr?: boolean;
  ssrGain?: number;
  ssrCadence?: number;
  autoExposure?: boolean;
  autoExposureCadence?: number;
  minExposure?: number;
  maxExposure?: number;
  keyValue?: number;
  timestampWrites?: ((label: string) => unknown) | null;
}

type PipelineCache = Map<number, { bgl: unknown; pipe: unknown }>;
export class WebGpuLightingCompute {
  constructor(device: WebGPUDevice | null);
  device: WebGPUDevice | null;
  enabled: boolean;
  disposed: boolean;
  width: number; height: number;
  halfW: number; halfH: number;
  ping: number;
  frameIdx: number;
  hasHistory: boolean;
  uniformData: Float32Array;
  prevVp: Float32Array;
  uniformBuf?: StorageBuffer | null;
  histBuf?: StorageBuffer | null;
  exposureBuf?: StorageBuffer | null;
  linearSampler: unknown;
  gtaoPipes: PipelineCache;
  denoisePipes: PipelineCache;
  ssrPipes: PipelineCache;
  histBGL: unknown; histPipe: unknown;
  adaptBGL: unknown; adaptPipe: unknown; adaptBG: unknown;
  giTex?: unknown[] | null;
  giViews?: unknown[] | null;
  denoiseTex: unknown;
  outputView: unknown;
  readonly aoGiView: unknown;
  composite(encoder: unknown, target: { hdr: unknown; msaa?: unknown }, settings: { indirectGiStrength?: number; ssrStrength?: number }): void;
  ssrTex: unknown; ssrPrevTex: unknown;
  ssrViews?: unknown[] | null;
  ssrView: unknown; ssrPrevView: unknown;
  init(): void;
  resetHistory(): void;
  dispatch(encoder: unknown, depthView: unknown, colorView: unknown, fullW: number, fullH: number,
    samples: number, options?: LightingComputeOptions): boolean;
  dispose(): void;
}
