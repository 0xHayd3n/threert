import type { ComposerOptions, Renderer } from './index.js';

type Vector = [number, number, number];
type VectorLike = { x?: number; y?: number; z?: number };
type ComposerKey = 'toneMapping' | 'exposure' | 'bloom' | 'bloomStrength' | 'ssao' | 'shadows' | 'fxaa';
type Composer = ComposerOptions & { setComposerOptions?(values: ComposerOptions): unknown };
type Timings = Record<string, number> | ReadonlyMap<string, number> |
  readonly ({ name: string; ms: number } | { label: string; ms: number })[];

/** Structural inputs also accept partial renderer and scene data in headless applications. */
type RendererInput = Renderer | (Composer & {
  backend?: string;
  isWebGPURenderer?: boolean;
  isWebGL2Renderer?: boolean;
  capabilities?: { backend?: string; isWebGPU?: boolean; isWebGL2?: boolean };
  info?: { render?: { calls?: number; triangles?: number; frame?: number } };
  stats?: { gpuMs?: number | null; gpuPasses?: Timings | null; drawCalls?: number; triangles?: number };
  getPassTimings?(): Timings | null | undefined;
  lastGpuMs?: number | null;
  composer?: ComposerOptions;
  render?(...args: never[]): unknown;
}) | null | undefined;
interface NodeInput {
  readonly id?: string | number;
  uuid?: string;
  name?: string;
  type?: string;
  visible?: boolean;
  isMesh?: boolean;
  isInstancedMesh?: boolean;
  isLight?: boolean;
  isCamera?: boolean;
  position?: VectorLike;
  rotation?: VectorLike;
  scale?: VectorLike;
  material?: { type?: string } | readonly ({ type?: string } | null)[] | null;
  children?: readonly (NodeInput | null | undefined)[];
}
type SceneInput = NodeInput | null | undefined;
type CameraInput = (NodeInput & { fov?: number; zoom?: number; updateProjectionMatrix?(): void }) | null | undefined;

export interface InspectorOptions {
  /** Defaults to document.body. No DOM or scheduler is required in Node. */
  container?: HTMLElement;
  /** Disable the HUD and automatic sampling even when a DOM is present. */
  headless?: boolean;
  /** KeyboardEvent.code or key; defaults to Backquote. Set false to disable. */
  hotkey?: string | false;
  visible?: boolean;
  /** Takes precedence over the renderer; accepts EffectComposer or a mutable options object. */
  composer?: Composer;
  /** Supply these hooks for simulation loops managed outside renderer.setAnimationLoop. */
  onPauseChange?(paused: boolean): void;
  onStep?(): void;
}

export interface InspectorNodeInfo {
  id: number | string;
  name: string;
  type: string;
  /** Local visibility; hidden ancestors are accounted for by visibleMeshes. */
  visible: boolean;
  depth: number;
  childCount: number;
  position: Vector;
  materialType: string | null;
}

export interface InspectorStats {
  /** FPS from mean frame duration over at most 120 valid samples. Zero before sampling. */
  fps: number;
  frameMs: number;
  p95Ms: number;
  /** Reciprocal of the 99th percentile frame duration, in frames per second. */
  low1Fps: number;
  backend: 'webgpu' | 'webgl2' | 'unknown';
  draws: number;
  triangles: number;
  gpuMs: number | null;
  /** Milliseconds by label, { frame: ms } for total-only timers, or {} if unavailable. */
  gpuPassMs: Record<string, number>;
  bloodReady: boolean;
  bloodMemoryMB: number;
  sceneNodes: number;
  visibleMeshes: number;
  lights: number;
  cameras: number;
}

export interface InspectorSnapshot extends InspectorStats {
  tree: InspectorNodeInfo[];
  camera: {
    type: string;
    position: Vector;
    rotation: Vector;
    scale: Vector;
    fov: number | null;
    zoom: number;
  } | null;
}

/** Flat pre-order rows. Defaults: depth 6 (root is depth 0), 256 nodes. */
export declare function collectSceneTree(scene: SceneInput, maxDepth?: number, maxNodes?: number): InspectorNodeInfo[];
/** A synchronous, detached snapshot. For rolling frame statistics use SceneInspector.getSnapshot(). */
export declare function collectInspectorSnapshot(renderer: RendererInput, scene: SceneInput, camera: CameraInput): InspectorSnapshot;
export declare function mountInspector(renderer: RendererInput, scene: SceneInput, camera: CameraInput, options?: InspectorOptions): SceneInspector;

export declare class SceneInspector {
  constructor(renderer: RendererInput, scene: SceneInput, camera: CameraInput, options?: InspectorOptions);
  readonly root: HTMLElement | null;
  readonly visible: boolean;
  readonly disposed: boolean;
  readonly paused: boolean;
  readonly wireframe: boolean;
  /** The first positive finite sample replaces automatic RAF sampling for this inspector. */
  recordFrame(ms: number): void;
  getSnapshot(): InspectorSnapshot;
  toggle(visible?: boolean): boolean;
  setComposerOption<K extends ComposerKey>(key: K, value: Required<ComposerOptions>[K]): void;
  toggleNodeVisibility(nodeOrId: NodeInput | number | string): boolean | undefined;
  resetCamera(): void;
  /** Show line overlays on static meshes without replacing source materials. */
  setWireframe(enabled: boolean): void;
  /** Pauses the engine loop, or only render submissions for external loops without hooks. */
  setPaused(paused: boolean): void;
  step(): void;
  dispose(): void;
}
