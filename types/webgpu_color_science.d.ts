export interface AgxOptions { punchy?: boolean }
export function agxTonemapWGSL(options?: AgxOptions): string;
export function agxTonemapGLSL(options?: AgxOptions): string;
export const PBR_IBL_WGSL: string;
export function agxEvalCpu(r: number, g: number, b: number, punchy?: number): [number, number, number];
