import type { StorageBuffer, WebGPUDevice } from './index.js';

export const IBL_BRDF_LUT_SIZE: 128;
export const IBL_PMREM_SAMPLES: 64;
export const BRDF_LUT_WGSL: string;
export const PROCEDURAL_SKY_PMREM_WGSL: string;
export const PMREM_PREFILTER_WGSL: string;

export interface IblOptions { lutSize?: number; skyFaceSize?: number }
type TimestampWrites = ((label: string) => unknown) | null;
export interface ProceduralSkyOptions {
  sunDir?: ArrayLike<number>;
  sunColor?: ArrayLike<number>;
  zenithColor?: ArrayLike<number>;
  horizonColor?: ArrayLike<number>;
  groundColor?: ArrayLike<number>;
  flashDir?: ArrayLike<number>;
  space?: boolean;
  nightFactor?: number;
  sunGain?: number;
  wetFactor?: number;
  cloudCover?: number;
  lightningFlash?: number;
  stormMode?: number;
  volcanicGlow?: number;
  haze?: number;
  timestampWrites?: TimestampWrites;
}

export class WebGpuIblSystem {
  constructor(device: WebGPUDevice | null, options?: IblOptions);
  device: WebGPUDevice | null;
  lutSize: number;
  skyFaceSize: number;
  enabled: boolean;
  disposed: boolean;
  brdfGenerated: boolean;
  skyDirty: boolean;
  brdfTex: unknown;
  brdfLutView: unknown;
  skyAtlasTex: unknown;
  skyAtlasView: unknown;
  skyUniform?: StorageBuffer | null;
  pmremUniform?: StorageBuffer | null;
  brdfBGL: unknown; brdfPipe: unknown; brdfBG: unknown;
  skyBGL: unknown; skyPipe: unknown; skyBG: unknown;
  pmremBGL: unknown; pmremPipe: unknown;
  init(): void;
  ensureBrdfLut(encoder: unknown, timestampWrites?: TimestampWrites): boolean;
  updateProceduralSky(encoder: unknown, options?: ProceduralSkyOptions): boolean;
  prefilterStrip(encoder: unknown, srcView: unknown, dstView: unknown, faceSize: number,
    samples?: number, timestampWrites?: TimestampWrites): boolean;
  dispose(): void;
}
