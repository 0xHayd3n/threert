export interface MeshToolsWasmExports {
  memory: WebAssembly.Memory;
  blood_alloc(bytes: number, align: number): number;
  blood_free(ptr: number, bytes: number): void;
  __wasm_call_ctors?: () => void;
  __blood_last_trap_ptr?: () => number;
  mesh_simplify_begin(posPtr: number, posLen: number, nrmPtr: number, nrmLen: number, uvPtr: number, uvLen: number, idxPtr: number, idxLen: number, targetTris: number, maxError: number): bigint;
  mesh_result_vertex_count(handle: bigint): number;
  mesh_result_index_count(handle: bigint): number;
  mesh_result_read(handle: bigint, posPtr: number, posLen: number, nrmPtr: number, nrmLen: number, uvPtr: number, uvLen: number, idxPtr: number, idxLen: number): number;
  mesh_result_destroy(handle: bigint): number;
  mesh_lod_projected_fraction(cx: number, cy: number, cz: number, ox: number, oy: number, oz: number, radius: number, fovyDeg: number): number;
  mesh_lod_select(thrPtr: number, thrLen: number, radius: number, hysteresis: number, cx: number, cy: number, cz: number, ox: number, oy: number, oz: number, fovyDeg: number, prevLod: number): number;
  mesh_lod_chain_begin(posPtr: number, posLen: number, nrmPtr: number, nrmLen: number, uvPtr: number, uvLen: number, idxPtr: number, idxLen: number, ratiosPtr: number, ratiosLen: number, maxError: number): bigint;
  mesh_lod_chain_count(handle: bigint): number;
  mesh_lod_chain_radius(handle: bigint): number;
  mesh_lod_chain_threshold(handle: bigint, level: number): number;
  mesh_lod_chain_level_counts(handle: bigint, level: number, outPtr: number, outLen: number): number;
  mesh_lod_chain_read_level(handle: bigint, level: number, posPtr: number, posLen: number, nrmPtr: number, nrmLen: number, uvPtr: number, uvLen: number, idxPtr: number, idxLen: number): number;
  mesh_lod_chain_destroy(handle: bigint): number;
  meshopt_decode_vertex(vertexCount: number, vertexSize: number, encPtr: number, encLen: number, outPtr: number, outLen: number): number;
  meshopt_decode_index(indexCount: number, indexSize: number, encPtr: number, encLen: number, outPtr: number, outLen: number): number;
  meshopt_decode_sequence(indexCount: number, indexSize: number, encPtr: number, encLen: number, outPtr: number, outLen: number): number;
  meshopt_decode_filter(filterId: number, count: number, stride: number, dataPtr: number, dataLen: number): number;
  meshopt_decode_buffer_view(modeId: number, filterId: number, count: number, stride: number, encPtr: number, encLen: number, outPtr: number, outLen: number): number;
  meshopt_encode_vertex_begin(vertexCount: number, vertexSize: number, vPtr: number, vLen: number): bigint;
  meshopt_encode_index_begin(idxPtr: number, idxLen: number): bigint;
  ktx2_validate(bytesPtr: number, bytesLen: number): number;
  ktx2_parse_begin(bytesPtr: number, bytesLen: number): bigint;
  ktx2_info(handle: bigint, outPtr: number, outLen: number): number;
  ktx2_level_info(handle: bigint, level: number, outPtr: number, outLen: number): number;
  ktx2_level_read(handle: bigint, level: number, outPtr: number, outLen: number): number;
  ktx2_flip_y(handle: bigint): number;
  ktx2_decode_rgba(handle: bigint, outPtr: number, outLen: number): number;
  ktx2_destroy(handle: bigint): number;
  ktx2_decode_bc3_rgba(width: number, height: number, blkPtr: number, blkLen: number, outPtr: number, outLen: number): number;
  ktx2_decode_bc7_rgba(width: number, height: number, blkPtr: number, blkLen: number, outPtr: number, outLen: number): number;
  ktx2_encode_begin(width: number, height: number, formatId: number, mipPtr: number, mipLen: number, useZstd: number, yUp: number): bigint;
  bytes_len(handle: bigint): number;
  bytes_read(handle: bigint, outPtr: number, outLen: number): number;
  bytes_destroy(handle: bigint): number;
  [symbol: string]: WebAssembly.ExportValue | undefined;
}

export type MeshToolsWasmSource = RequestInfo | URL | WebAssembly.Module | ArrayBuffer | ArrayBufferView | MeshToolsWasmExports;
export type Vec3Like = { x: number; y: number; z: number } | ArrayLike<number>;
export type MeshoptModeInput = number | 'ATTRIBUTES' | 'TRIANGLES' | 'INDICES';
export type MeshoptFilterInput = number | 'NONE' | 'OCTAHEDRAL' | 'QUATERNION' | 'EXPONENTIAL' | null | undefined;
export type Ktx2FormatInput = number | 'rgba8unorm' | 'rgba8unorm-srgb' | 'bc3-rgba-unorm' | 'bc3-rgba-unorm-srgb' | 'bc7-rgba-unorm' | 'bc7-rgba-unorm-srgb' | 'astc-4x4-unorm' | 'astc-4x4-unorm-srgb' | keyof typeof Ktx2Format;

export declare let meshToolsEngine: MeshToolsWasmExports | null;

export declare const Ktx2Format: Readonly<{
  RGBA8_UNORM: 0;
  RGBA8_SRGB: 1;
  BC3_UNORM: 2;
  BC3_SRGB: 3;
  BC7_UNORM: 4;
  BC7_SRGB: 5;
  ASTC4X4_UNORM: 6;
  ASTC4X4_SRGB: 7;
}>;

export declare const Ktx2FormatName: readonly string[];

export declare const MeshoptMode: Readonly<{
  ATTRIBUTES: 0;
  TRIANGLES: 1;
  INDICES: 2;
}>;

export declare const MeshoptFilter: Readonly<{
  NONE: 0;
  OCTAHEDRAL: 1;
  QUATERNION: 2;
  EXPONENTIAL: 3;
}>;

export interface SimplifiedMesh {
  positions: Float32Array;
  normals: Float32Array;
  uvs: Float32Array;
  indices: Uint32Array;
  vertexCount: number;
  indexCount: number;
  triangleCount: number;
}

export interface SimplifyMeshOptions {
  normals?: Float32Array | ArrayLike<number> | null;
  uvs?: Float32Array | ArrayLike<number> | null;
  targetTriangles?: number;
  maxError?: number;
  engine?: MeshToolsWasmExports | null;
}

export interface SimplifyGeometryOptions {
  targetTriangles?: number | null;
  ratio?: number;
  maxError?: number;
  engine?: MeshToolsWasmExports | null;
}

export interface LodChainLevel extends SimplifiedMesh {
  minScreenFraction: number;
}

export interface LodChainOptions {
  normals?: Float32Array | ArrayLike<number> | null;
  uvs?: Float32Array | ArrayLike<number> | null;
  ratios?: Float32Array | ArrayLike<number>;
  maxError?: number;
  hysteresis?: number;
  engine?: MeshToolsWasmExports | null;
}

export interface LodChainResult {
  radius: number;
  hysteresis: number;
  thresholds: Float32Array;
  levels: LodChainLevel[];
  selectLod(camPos: Vec3Like, objPos: Vec3Like, fovyDeg?: number, prevLod?: number): number;
}

export interface BloodMeshoptDecoder {
  readonly ready: Promise<void>;
  decodeGltfBuffer(target: Uint8Array, count: number, size: number, source: Uint8Array, mode: MeshoptModeInput, filter?: MeshoptFilterInput): void;
  decodeGltfBufferAsync(count: number, size: number, source: Uint8Array, mode: MeshoptModeInput, filter?: MeshoptFilterInput): Promise<Uint8Array>;
}

export interface Ktx2ValidationResult {
  ok: boolean;
  code: number;
  error: string | null;
}

export interface Ktx2MipLevel {
  width: number;
  height: number;
  data: Uint8Array;
}

export interface ParsedKtx2 {
  width: number;
  height: number;
  format: number;
  formatName: string;
  vkFormat: number;
  isSrgb: boolean;
  orientationYUp: boolean;
  flippedY: boolean;
  levels: Ktx2MipLevel[];
  rgba: Uint8Array | null;
}

export interface ParseKtx2Options {
  flipY?: boolean;
  decodeRgba?: boolean;
  engine?: MeshToolsWasmExports | null;
}

export interface EncodeKtx2Options {
  zstd?: boolean;
  orientationYUp?: boolean;
  engine?: MeshToolsWasmExports | null;
}

export declare function isMeshToolsReady(): boolean;
export declare function getCompiledMeshToolsModule(): WebAssembly.Module | null;
export declare function initMeshTools(source: null, options?: { required?: boolean }): Promise<null>;
export declare function initMeshTools(source: MeshToolsWasmSource | undefined, options: { required: true }): Promise<MeshToolsWasmExports>;
export declare function initMeshTools(source?: MeshToolsWasmSource | null, options?: { required?: boolean }): Promise<MeshToolsWasmExports | null>;
export declare function ensureCompiledMeshToolsModule(wasmUrl?: URL | string | WebAssembly.Module): Promise<WebAssembly.Module | null>;

export interface GeometryLike {
  attributes: Record<string, { array: ArrayLike<number> } | undefined>;
  index?: { array: ArrayLike<number> } | null;
}
export declare function simplifyMesh(positions: Float32Array | ArrayLike<number>, indices: Uint32Array | ArrayLike<number>, options?: SimplifyMeshOptions): SimplifiedMesh;
export declare function simplifyGeometry<G extends GeometryLike>(geometry: G, options?: SimplifyGeometryOptions): G;
export declare function lodProjectedFraction(camPos: Vec3Like, objPos: Vec3Like, radius: number, fovyDeg?: number, engine?: MeshToolsWasmExports | null): number;
export declare function selectLodLevel(thresholds: Float32Array | ArrayLike<number>, radius: number, hysteresis: number, camPos: Vec3Like, objPos: Vec3Like, fovyDeg?: number, prevLod?: number, engine?: MeshToolsWasmExports | null): number;
export declare function generateLodChain(positions: Float32Array | ArrayLike<number>, indices: Uint32Array | ArrayLike<number>, options?: LodChainOptions): LodChainResult;

export declare function decodeMeshoptVertexBuffer(vertexCount: number, vertexSize: number, encoded: ArrayBufferView | ArrayBuffer | ArrayLike<number>, out?: Uint8Array | null, engine?: MeshToolsWasmExports | null): Uint8Array;
export declare function decodeMeshoptIndexBuffer(indexCount: number, indexSize: number, encoded: ArrayBufferView | ArrayBuffer | ArrayLike<number>, out?: Uint8Array | null, engine?: MeshToolsWasmExports | null): Uint8Array;
export declare function decodeMeshoptIndexSequence(indexCount: number, indexSize: number, encoded: ArrayBufferView | ArrayBuffer | ArrayLike<number>, out?: Uint8Array | null, engine?: MeshToolsWasmExports | null): Uint8Array;
export declare function decodeMeshoptFilter(buffer: ArrayBufferView | ArrayBuffer | ArrayLike<number>, count: number, stride: number, filter: MeshoptFilterInput, engine?: MeshToolsWasmExports | null): Uint8Array;
export declare function decodeMeshoptBufferView(mode: MeshoptModeInput, filter: MeshoptFilterInput, count: number, stride: number, encoded: ArrayBufferView | ArrayBuffer | ArrayLike<number>, out?: Uint8Array | null, engine?: MeshToolsWasmExports | null): Uint8Array;
export declare function encodeMeshoptVertexBuffer(vertexCount: number, vertexSize: number, vertices: ArrayBufferView | ArrayBuffer | ArrayLike<number>, engine?: MeshToolsWasmExports | null): Uint8Array;
export declare function encodeMeshoptIndexBuffer(indices: Uint32Array | ArrayLike<number>, engine?: MeshToolsWasmExports | null): Uint8Array;
export declare function createMeshoptDecoder(engine?: MeshToolsWasmExports | null): BloodMeshoptDecoder;

export declare function validateKtx2(bytes: ArrayBufferView | ArrayBuffer | ArrayLike<number>, engine?: MeshToolsWasmExports | null): Ktx2ValidationResult;
export declare function parseKtx2(bytes: ArrayBufferView | ArrayBuffer | ArrayLike<number>, options?: ParseKtx2Options): ParsedKtx2;
export declare function encodeKtx2(width: number, height: number, format: Ktx2FormatInput, mip0: ArrayBufferView | ArrayBuffer | ArrayLike<number>, options?: EncodeKtx2Options): Uint8Array;
export declare function decodeBc3Rgba(width: number, height: number, blocks: ArrayBufferView | ArrayBuffer | ArrayLike<number>, out?: Uint8Array | null, engine?: MeshToolsWasmExports | null): Uint8Array;
export declare function decodeBc7Rgba(width: number, height: number, blocks: ArrayBufferView | ArrayBuffer | ArrayLike<number>, out?: Uint8Array | null, engine?: MeshToolsWasmExports | null): Uint8Array;
