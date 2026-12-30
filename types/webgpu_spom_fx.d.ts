export interface SpomConfig {
  readonly enabled: boolean;
  readonly steps: number;
  readonly scale: number;
  readonly selfShadow: boolean;
}

export declare function spomConfigForTier(tier?: string | { id?: string }): SpomConfig;
export declare function spomSurfaceReliefShader(wg: boolean): string;
