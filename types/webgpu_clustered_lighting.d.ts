import type { Camera } from './index.d.ts';

export declare const CLUSTER_X: 16;
export declare const CLUSTER_Y: 9;
export declare const CLUSTER_Z: 24;
export declare const CLUSTER_COUNT: number;
export declare const MAX_CLUSTERED_LIGHTS: 512;
export declare const MAX_CLUSTERED_DECALS: 128;
export declare const MAX_LIGHTS_PER_CLUSTER: 48;
export declare const MAX_DECALS_PER_CLUSTER: 16;
export declare const CLUSTER_SLOT_STRIDE: number;
export declare const CLUSTER_LIGHT_BYTES: 32;
export declare const CLUSTER_DECAL_BYTES: 112;
export declare const CLUSTER_UNIFORM_BYTES: 160;
export declare const CLUSTER_ASSIGN_WGSL: string;
export declare const CLUSTERED_PASS_WGSL: string;

export interface ClusteredLightSpec {
  x: number;
  y: number;
  z: number;
  radius: number;
  r: number;
  g: number;
  b: number;
  intensity?: number;
  spot?: number;
}
export interface ProjectedDecalInput {
  x: number;
  y: number;
  z: number;
  nx?: number;
  ny?: number;
  nz?: number;
  radius?: number;
  depth?: number;
  yaw?: number;
  r?: number;
  g?: number;
  b?: number;
  heat?: number;
  opacity?: number;
  roughness?: number;
  kind?: number;
  softness?: number;
}
export interface ProjectedDecal {
  invMat: Float32Array;
  x: number;
  y: number;
  z: number;
  boundRadius: number;
  r: number;
  g: number;
  b: number;
  heat: number;
  opacity: number;
  roughnessDelta: number;
  kind: number;
  seed: number;
}
export declare function makeProjectedDecal(spec: ProjectedDecalInput): ProjectedDecal;

export declare class ClusteredForwardSystem {
  device: unknown;
  enabled: boolean;
  disposed: boolean;
  lightCount: number;
  decalCount: number;
  constructor(device: unknown);
  init(): void;
  setLights(list: readonly ClusteredLightSpec[]): number;
  setDecals(list: readonly ProjectedDecal[]): number;
  dispatch(encoder: unknown, camera: Camera, options?: { timestampWrites?: unknown; forceDispatch?: boolean }): boolean;
  dispose(): void;
}
