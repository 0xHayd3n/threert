export declare const WORLD_SDF_DEFAULTS: Readonly<{
  nx: number;
  ny: number;
  nz: number;
  sdfMin: number;
  sdfMax: number;
  cellSize: number;
  giNx: number;
  giNy: number;
  giNz: number;
}>;
export declare const WORLD_SDF_GI_UNIFORM_BYTES: 368;
export declare const SDF_COMMON_WGSL: string;
export declare const SDF_GI_BOUNCE_WGSL: string;

export interface WorldSdfHeightfield {
  width?: number;
  height?: number;
  size?: number;
  heights: Float32Array | ArrayLike<number>;
}
export type WorldSdfObstacle =
  | { kind: 'box'; x: number; y: number; z: number; hx: number; hy: number; hz: number }
  | { kind: 'sphere'; x: number; y: number; z: number; r: number }
  | { kind: 'capsule'; x: number; y: number; z0: number; z1: number; r: number };

export interface WorldSdfVolume {
  nx: number;
  ny: number;
  nz: number;
  sdfMin: number;
  sdfMax: number;
  origin: [number, number, number];
  extent: [number, number, number];
  data: Uint8Array;
  dirty: boolean;
}
export declare function bakeWorldSdf(
  heightfield: WorldSdfHeightfield | null | undefined,
  obstacles?: readonly WorldSdfObstacle[],
  opts?: Partial<typeof WORLD_SDF_DEFAULTS> & { zPadLo?: number; zPadHi?: number },
): WorldSdfVolume;
export declare function patchWorldSdfCrater(
  sdf: WorldSdfVolume,
  cx: number,
  cy: number,
  cz: number,
  radius: number,
): boolean;
export declare function sampleWorldSdfCPU(sdf: WorldSdfVolume, x: number, y: number, z: number): number;

export declare class WorldSdfLighting {
  device: unknown;
  enabled: boolean;
  disposed: boolean;
  sdf: WorldSdfVolume | null;
  sdfView: unknown;
  giView: unknown;
  constructor(device: unknown, opts?: Partial<typeof WORLD_SDF_DEFAULTS>);
  init(): void;
  setSdf(sdf: WorldSdfVolume | null): void;
  uploadDirty(): boolean;
  dispatch(encoder: unknown, opts?: Record<string, unknown>, soilView?: unknown): boolean;
  dispose(): void;
}
