import type { Camera } from './index.d.ts';

export declare const WEATHER_GPU_DEFAULTS: Readonly<{
  count: number;
  boxX: number;
  boxY: number;
  boxZ: number;
}>;
export declare const WEATHER_SIM_UNIFORM_BYTES: 256;
export declare const WEATHER_SIM_WGSL: string;
export declare const WEATHER_CULL_WGSL: string;
export declare const WEATHER_RENDER_WGSL: string;

export declare function createSeededWeatherParticles(
  count: number,
  boxX: number,
  boxY: number,
  boxZ: number,
  seedInit?: number,
): Float32Array;

export declare class GPUWeatherField {
  device: unknown;
  enabled: boolean;
  disposed: boolean;
  count: number;
  constructor(device: unknown, opts?: Partial<typeof WEATHER_GPU_DEFAULTS>);
  init(): void;
  rebuildBindGroups(): void;
  setWorldSdf(sdfView: unknown, sdfMeta?: { origin: readonly number[]; extent: readonly number[]; sdfMin: number; sdfMax: number } | null): void;
  dispatch(
    encoder: unknown,
    camera: Camera,
    opts?: {
      dt?: number;
      center?: readonly number[] | null;
      mode?: number;
      power?: number;
      windX?: number;
      windY?: number;
      gust?: number;
      minDist?: number;
      timestampWrites?: unknown;
    },
  ): boolean;
  draw(pass: unknown, camera: Camera, opts?: Record<string, unknown>): boolean;
  dispose(): void;
}
