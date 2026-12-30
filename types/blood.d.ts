import type { AtmosphereLuts, AtmosphereOptions, BloodEngineExports } from './index.js';
export type { BloodEngineExports, WasmMemoryExports } from './index.js';
export { initBloodEngine } from './index.js';

export interface BloodEngineInitOptions {
  required?: boolean;
}

export declare let bloodEngine: BloodEngineExports | null;
export declare function getCompiledBloodModule(): WebAssembly.Module | null;
export declare function bloodScratch<T>(
  bytes: number,
  fn: (ptr: number, w: BloodEngineExports) => T,
): T;
export declare function isBloodReady(): boolean;
/** Uses a module worker when a compiled Blood module and Worker are available; otherwise runs locally. */
export declare function generateAtmosphereLutsAsync(options?: AtmosphereOptions): Promise<AtmosphereLuts>;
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
export declare function radixSortU32(
  keys: Uint32Array | ArrayLike<number>,
  count?: number,
  outOrder?: Uint32Array | null,
): Uint32Array;
export declare function mulMat4Batch(
  a: Float32Array | ArrayLike<number>,
  b: Float32Array | ArrayLike<number>,
  count?: number,
  out?: Float32Array | null,
): Float32Array;
/** Resident WASM columns. Reacquire borrowed views after memory growth. */
export declare class BloodParticleBuffer {
  constructor(capacity: number, engine?: BloodEngineExports);
  readonly capacity: number;
  readonly isDisposed: boolean;
  readonly px: Float32Array;
  readonly py: Float32Array;
  readonly pz: Float32Array;
  readonly vx: Float32Array;
  readonly vy: Float32Array;
  readonly vz: Float32Array;
  readonly age: Float32Array;
  readonly life: Float32Array;
  readonly alive: Uint32Array;
  /** Returns the number of valid indices in alive. */
  step(count: number, dt: number, dragMul: number, gx: number, gy: number, gz: number): number;
  dispose(): void;
}
/** Resident column-major 4x4 matrices. Reacquire views after memory growth. */
export declare class BloodMatrixBatch {
  constructor(capacity: number, engine?: BloodEngineExports);
  readonly capacity: number;
  readonly isDisposed: boolean;
  readonly a: Float32Array;
  readonly b: Float32Array;
  readonly out: Float32Array;
  /** Multiplies a by b and returns a borrowed view of the written matrices. */
  mul(count?: number): Float32Array;
  dispose(): void;
}
export interface ParticleSoaStepResult {
  aliveCount: number;
  aliveIndices: Uint32Array;
}
export declare function stepParticlesSoA(
  px: Float32Array,
  py: Float32Array,
  pz: Float32Array,
  vx: Float32Array,
  vy: Float32Array,
  vz: Float32Array,
  age: Float32Array,
  life: Float32Array,
  count: number,
  dt: number,
  dragMul: number,
  gx: number,
  gy: number,
  gz: number,
  outAlive?: Uint32Array | null,
): ParticleSoaStepResult;
