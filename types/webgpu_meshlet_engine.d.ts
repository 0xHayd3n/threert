import type { BufferGeometry, Camera } from './index.d.ts';

export declare const VGM_MAGIC: number;
export declare const MESHLET_MAX_VERTS: 64;
export declare const MESHLET_MAX_TRIS: 124;
export declare const CLUSTER_META_BYTES: 64;
export declare const MESHLET_CULL_UNIFORM_BYTES: 128;
export declare const MESHLET_CULL_WGSL: string;
export declare const MESHLET_MULTI_CULL_WGSL: string;

export interface MeshletCluster {
  cx: number;
  cy: number;
  cz: number;
  radius: number;
  coneX: number;
  coneY: number;
  coneZ: number;
  coneCutoff: number;
  firstIndex: number;
  indexCount: number;
  baseVertex: number;
  instanceId: number;
  selfError: number;
  parentError: number;
}
export interface MeshletBuildResult {
  clusters: MeshletCluster[];
  indices: Uint32Array;
  clusterCount: number;
  triangleCount: number;
}
export declare function buildMeshletClusters(
  geometry: BufferGeometry,
  options?: { maxTris?: number; instanceId?: number; selfError?: number; parentError?: number },
): MeshletBuildResult;
export declare function packClusterMetaBuffer(clusters: readonly MeshletCluster[]): Float32Array;

export declare class VgmMeshletEngine {
  device: unknown;
  enabled: boolean;
  disposed: boolean;
  constructor(device: unknown, options?: { maxClusters?: number; maxInstances?: number; clearIndirect?: boolean });
  init(): void;
  uploadClusters(clusters: readonly MeshletCluster[], instanceMatrices: Float32Array): boolean;
  dispatchCull(
    encoder: unknown,
    camera: Camera,
    options?: { projScaleY?: number; errorThresholdPx?: number; coneCull?: boolean; timestampWrites?: unknown },
  ): boolean;
  uploadMultiBatches(batches: readonly { clusters: readonly MeshletCluster[]; matrix?: Float32Array }[]): {
    totalClusters: number;
    slices: { offset: number; count: number }[];
  };
  dispatchMultiCull(
    encoder: unknown,
    camera: Camera,
    options?: { projScaleY?: number; errorThresholdPx?: number; coneCull?: boolean; timestampWrites?: unknown },
  ): boolean;
  dispose(): void;
}
