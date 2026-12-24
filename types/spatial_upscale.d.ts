export type SpatialUpscaleLang = 'wgsl' | 'glsl';
export type SpatialUpscalePass = 'easu' | 'rcas' | 'lanczos';

export declare function spatialShader(lang: SpatialUpscaleLang, pass: SpatialUpscalePass): string;
export declare function spatialFragment(pass: SpatialUpscalePass): string;
