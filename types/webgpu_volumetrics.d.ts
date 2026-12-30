import type { StorageBuffer, WebGPUDevice } from './index.js';

export const VOLUMETRIC_DEFAULTS: Readonly<{ width: 96; height: 54; depth: 40; near: 6; far: 1600 }>;
export const VOLUMETRIC_UNIFORM_BYTES: 848;
export const VOLUMETRIC_INJECT_WGSL: string;
export const VOLUMETRIC_INTEGRATE_WGSL: string;

export interface VolumetricFogOptions {
  width?: number; height?: number; depth?: number; near?: number; far?: number;
}
export interface VolumetricSdfMeta {
  origin: ArrayLike<number>;
  extent: ArrayLike<number>;
  sdfMin: number;
  sdfMax: number;
}
interface Position { x: number; y: number; z: number }
export interface VolumetricWake extends Position { radius?: number }
export interface VolumetricBlast extends VolumetricWake { r: number; g: number; b: number; intensity?: number }
export interface VolumetricDispatchOptions {
  temporalAlpha?: number;
  checkerboard?: boolean;
  csmMatrices?: readonly (ArrayLike<number> | { elements: ArrayLike<number> })[];
  csmEnabled?: boolean;
  sunDir?: ArrayLike<number>;
  sunColor?: ArrayLike<number>;
  mieG?: number;
  density?: number;
  heightFalloff?: number;
  baseHeight?: number;
  time?: number;
  fogTint?: ArrayLike<number>;
  windX?: number;
  windY?: number;
  blasts?: readonly VolumetricBlast[];
  stormPower?: number;
  gustWave?: number;
  lightningFlash?: number;
  stormMode?: number;
  shaftGain?: number;
  ambientWeight?: number;
  sunWeight?: number;
  boltColumn?: (Position & { flash: number }) | null;
  wakes?: readonly VolumetricWake[];
  cloudCover?: number;
  volcanicGlow?: number;
  timestampWrites?: ((label: string) => unknown) | null;
}

export class WebGpuVolumetricFog {
  constructor(device: WebGPUDevice | null, options?: VolumetricFogOptions);
  device: WebGPUDevice | null;
  width: number; height: number; depth: number; near: number; far: number;
  uniformData: Float32Array;
  enabled: boolean;
  disposed: boolean;
  ping: number;
  frameIdx: number;
  lastCamPos: Float32Array;
  hasLastCam: boolean;
  sdfMeta: VolumetricSdfMeta | null;
  sdfView: unknown;
  csmView: unknown;
  prevVp: Float32Array;
  hasPrevVp: boolean;
  uniformBuf?: StorageBuffer | null;
  scatterTex?: unknown[] | null;
  scatterViews?: unknown[];
  integratedTex: unknown; integratedView: unknown;
  dummySdfTex: unknown; dummySdfView: unknown;
  dummyCsmTex: unknown; dummyCsmView: unknown;
  linearSampler: unknown; csmCmpSampler: unknown;
  injectBGL: unknown; injectPipe: unknown; injectBG?: unknown[] | null;
  integrateBGL: unknown; integratePipe: unknown; integrateBG?: unknown[] | null;
  init(): void;
  rebuildBindGroups(): void;
  setWorldSdf(sdfView: unknown, sdfMeta?: VolumetricSdfMeta | null): void;
  setCsmView(csmView: unknown): void;
  dispatch(encoder: unknown, invViewProj: ArrayLike<number>, viewProj: ArrayLike<number>,
    camPos: ArrayLike<number>, options?: VolumetricDispatchOptions): boolean;
  dispose(): void;
}
