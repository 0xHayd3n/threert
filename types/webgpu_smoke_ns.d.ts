import type { Camera } from './index.d.ts';

export declare const SMOKE_NS_DEFAULTS: Readonly<{
  nx: number;
  ny: number;
  nz: number;
  jacobiIters: number;
}>;
export declare const SMOKE_SIM_UNIFORM_BYTES: 96;
export declare const SMOKE_RAYMARCH_WGSL: string;
export interface SmokeShaderSet {
  inject: string;
  curl: string;
  advect: string;
  divergence: string;
  jacobi: string;
  project: string;
}
export declare function buildSmokeShaders(opts?: { nx?: number; ny?: number; nz?: number }): SmokeShaderSet;

export interface SmokeBlastLight {
  x?: number;
  y?: number;
  z?: number;
  radius: number;
  r?: number;
  g?: number;
  b?: number;
  intensity: number;
}

export interface SmokeDrawOptions {
  format?: string;
  colorFormats?: string[] | null;
  depthFormat?: string | null;
  sampleCount?: number;
  sunDir?: readonly [number, number, number];
  sunColor?: readonly [number, number, number];
  ambientColor?: readonly [number, number, number];
  albedo?: readonly [number, number, number];
  sigmaT?: number;
  g?: number;
  origin?: readonly [number, number, number] | null;
  cellSize?: number | null;
  blastLight?: SmokeBlastLight | null;
  flipY?: boolean;
}

export declare class NavierStokesSmokePlume {
  device: unknown;
  enabled: boolean;
  disposed: boolean;
  nx: number;
  ny: number;
  nz: number;
  constructor(device: unknown, opts?: { nx?: number; ny?: number; nz?: number; jacobiIters?: number });
  init(): void;
  step(encoder: unknown, opts?: Record<string, unknown>): boolean;
  draw(pass: unknown, camera: Camera, opts?: SmokeDrawOptions): boolean;
  dispose(): void;
}
