import type { BloodEngineExports } from './index.d.ts';

export interface BloodEngineInitOptions {
  required?: boolean;
}

export declare let bloodEngine: BloodEngineExports | null;
export declare function initBloodEngine(
  wasmUrl?: URL | string | WebAssembly.Module | BloodEngineExports | null,
  options?: BloodEngineInitOptions,
): Promise<BloodEngineExports | null>;
export declare function getCompiledBloodModule(): WebAssembly.Module | null;
export declare function bloodScratch<T>(
  bytes: number,
  fn: (ptr: number, w: BloodEngineExports) => T,
): T;
export declare function isBloodReady(): boolean;
export declare function ensureCompiledBloodModule(
  wasmUrl?: URL | string | WebAssembly.Module,
): Promise<WebAssembly.Module | null>;
export declare function float32ToFloat16Fast(
  src: Float32Array | ArrayLike<number>,
  out?: Uint16Array | null,
): Uint16Array;
export declare function packTrsMatrices(
  trs: Float32Array | ArrayLike<number>,
  count?: number,
  out?: Float32Array | null,
): Float32Array;
