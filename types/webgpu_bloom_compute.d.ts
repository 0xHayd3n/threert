export interface BloomComputeOptions {
  cutoff?: number;
  mode?: number;
  bloom?: boolean;
  streak?: boolean;
  timestampWrites?: ((label: string) => unknown) | null;
}

export class WebGpuBloomCompute {
  device: unknown;
  enabled: boolean;
  disposed: boolean;
  w: number;
  h: number;
  bloomView: unknown;
  streakView: unknown;

  constructor(device: unknown);
  dispatch(
    encoder: unknown,
    srcView: unknown,
    fullW: number,
    fullH: number,
    options?: BloomComputeOptions
  ): boolean;
  dispose(): void;
}
