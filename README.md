# three.rt

**`three-rattle` · 1.0.0 · MIT · Node.js 22+ for tools and demo**

A standalone 3D engine with a Three.js-style API, WebGPU + WebGL2 renderers, and an import-free WASM SIMD128 compute layer powered by a **Blood-native primary backend** (`wasm/threert_blood.wasm`, **82 exports · 282 KB · 0 host imports · zero `unsafe`**) alongside the full **Rattle (`.rt`) core** (`wasm/threert_engine.wasm`, **207 exports · 0 host imports**).

No Three.js dependency. The root, `webgpu`, `webgl2` and `scene` entries share **626 runtime exports** with strict TypeScript declarations: **419/419 Three.js r169 core names**, 83 additional loaders, controls, utilities and WebGPU/Rattle/Blood/orbital bindings, 11 JSM extras, 84 TSL shader exports and 29 values from six portable 3D engine crates — plus **14 focused modular subpath packages** covering Blood runtime helpers, 2D grid navigation, 2D crowd steering, binary asset packs (`BPK1`), and modern WebGPU rendering effects. Export coverage does not imply complete method, extension, rendering or behavioral compatibility. This is not a drop-in replacement for Three.js.

## Quickstart

```sh
npm install three-rattle
```

To try the included **Relay 07** scene without building anything, use Node.js 22 or newer:

```sh
npm --prefix node_modules/three-rattle run demo
# Or, from the root of the source release:
npm run demo
```

Open <http://127.0.0.1:8080/>. Switch the backend, tone map and camera controls in the on-screen panel. Use localhost or HTTPS for WebGPU.

### Blood-Native Single-WASM Mode (Recommended)

Pass `{ required: true, bloodOnly: true }` to `initRattleEngine()` to boot exclusively on the compact, zero-import `threert_blood.wasm` binary (`282 KB`, `-50%` smaller than `threert_engine.wasm`), covering scene culling, SoA scene graphs & QBVH raycasting, hierarchical rigs & skinning, BC1–BC5 decompression, PMREM + BRDF LUT, Radiance RGBE, Oklab color & easing, Bruneton atmosphere LUTs, 3D cloud volumes, curved terrain, splat sorting, XPBD soft bodies, 3D NavMesh/NavCrowd, 2D JPS/Lazy Theta*/EDT, 2D ORCA/Social Force/PIBT crowds, and `BPK1` binary packs:

```ts
import {
  Scene, PerspectiveCamera, HemisphereLight, GLTFLoader, PMREMGenerator,
  AgXToneMapping, EffectComposer, createAutoRenderer, initRattleEngine,
} from 'three-rattle';

export async function show(canvas: HTMLCanvasElement, model: URL) {
  // Single-WASM Blood-native boot (zero threert_engine.wasm fetch)
  await initRattleEngine(undefined, { required: true, bloodOnly: true });
  const asset = await new GLTFLoader().loadAsync(model);
  const scene = new Scene().add(asset.scene, new HemisphereLight(0xffffff, 0x445566, 1));
  const camera = new PerspectiveCamera(50, 16 / 9, 0.1, 100);
  camera.position.set(0, 1, 5);
  camera.lookAt(0, 0, 0);

  // Blood-accelerated PMREM specular mip chain + split-sum BRDF LUT
  const { levels, lut } = new PMREMGenerator().generate(32);
  console.log(levels.length, 'reflection mips;', lut.byteLength, 'BRDF lookup bytes');

  const renderer = await createAutoRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  const composer = new EffectComposer(renderer, {
    pmrem: true, ssao: true, bloom: true, toneMapping: AgXToneMapping,
  });
  composer.setSize(960, 540);
  const draw = () => { composer.render(scene, camera); };
  const unsubscribe = renderer.onContextRestored(draw);
  draw();
  return () => {
    unsubscribe();
    composer.dispose(); // also disposes the renderer
    scene.dispose();    // releases geometry, materials and their textures
  };
}
```

### Compile-Once `WebAssembly.Module` Worker Sharing

`initBloodEngine()` compiles `threert_blood.wasm` once via `WebAssembly.compileStreaming`, coalesces concurrent calls, and caches the structured-cloneable `WebAssembly.Module`. Pass it across `Worker.postMessage` so background workers instantiate immediately with **zero extra HTTP fetches**:

```ts
// Main thread
import { ensureCompiledBloodModule } from 'three-rattle/blood';
const bloodModule = await ensureCompiledBloodModule();
worker.postMessage({ type: 'init', bloodModule });

// Worker thread
import { initBloodEngine } from 'three-rattle/blood';
self.onmessage = async ({ data }) => {
  if (data.bloodModule) await initBloodEngine(data.bloodModule);
};
```

`initRattleEngine()` resolves `../wasm/threert_engine.wasm` (and `../wasm/threert_blood.wasm` for Blood) relative to the engine module. The npm asset exports are `three-rattle/blood-wasm` and `three-rattle/wasm`; serve them as `application/wasm`. Pass `{ blood: false }` to force the legacy Rattle WASM backend, or `{ bloodOnly: true }` to load only `threert_blood.wasm`.

See [the typed consumer](types/typecheck_consumer.ts), [declarations](types/index.d.ts) and [memory and loader ABI](src/ENGINE_WASM_ABI.md). The `three-rattle/scene`, `three-rattle/webgpu` and `three-rattle/webgl2` entries share the same class identities. `WebGLRenderer` aliases `WebGL2Renderer`. Use `await createAutoRenderer({ canvas })` or `await new WebGPURenderer({ canvas }).init()`; check `renderer.backend` before using WebGPU-only features.

## Modular Imports

### Core 3D & Shader Subpaths

| Import | Purpose |
| --- | --- |
| `three-rattle/tsl` | 84 shader graph operators, inputs and node materials compiling to GLSL and WGSL |
| `three-rattle/splats` | Binary Gaussian PLY, Blood/Rattle depth sorting and instanced splat clouds |
| `three-rattle/meshlet` | Meshlet construction, culling and screen-space LOD |
| `three-rattle/nav` | 3D navigation meshes, A* + funnel pathfinding and crowd steering |
| `three-rattle/animgraph` | State transitions, blend spaces, tweens, springs, camera rigs and IK |
| `three-rattle/vfx` | Particle graphs, emitters and CPU or WebGPU compute simulation |
| `three-rattle/softbody` | XPBD tetrahedral soft-body solver and lattices |

### Blood-Accelerated Simulation & Asset Addons

| Import | Purpose |
| --- | --- |
| `three-rattle/blood` | `initBloodEngine`, `ensureCompiledBloodModule`, `bloodScratch`, `float32ToFloat16Fast`, `packTrsMatrices` |
| `three-rattle/grid-nav` | `GridNavMap`, Jump Point Search (`findPathJPS`), any-angle `findPathLazyTheta`, exact 2D EDT (`computeDistanceField2D`), supercover LOS |
| `three-rattle/crowd2d` | `Crowd2D`, RVO2 2D ORCA LP (`stepOrcaBatch`), Helbing Social Force (`stepSocialForceBatch`), fused single-pass crowd steering, PIBT grid unjamming |
| `three-rattle/bpack` | `BpackArchive` & `encodeBpack` — `BPK1` binary asset pack encoder with zero-alloc Blood WASM validation & `O(log N)` FNV-1a-64 lookup |

### Modern WebGPU Rendering & Procedural FX Modules

| Import | Purpose |
| --- | --- |
| `three-rattle/color-science` | AgX / ACES color transforms, hull/terrain micro-PBR and parallax interiors |
| `three-rattle/ibl` | WebGPU procedural sky PMREM & split-sum BRDF LUT system |
| `three-rattle/lighting` | WebGPU compute GTAO + SSGI, spatial denoise, SSR and auto-exposure |
| `three-rattle/volumetrics` | Froxel volumetric fog with CSM shadow injection & integration |
| `three-rattle/space-sky` | Procedural starfields, diffraction spikes and deep-space backdrops |
| `three-rattle/anim-rig` | Second-order dynamics, pose inertialization, analytic 2-bone IK, walker/suspension/ship kinematics & WebGPU skin compute |
| `three-rattle/energy-fx` | Optical plasma bolts, saber swing trails, fractal lightning & dynamic lights (WGSL/GLSL) |
| `three-rattle/nebula-fx` | Volumetric nebulae and planetary atmosphere shaders |
| `three-rattle/weather-fx` | Optical rain, puddle ripples and atmospheric weather curtains |
| `three-rattle/water-fx` | Gerstner wave displacement and Beer-Lambert optical water |

```ts
import { initBloodEngine } from 'three-rattle/blood';
import { GridNavMap } from 'three-rattle/grid-nav';
import { Crowd2D } from 'three-rattle/crowd2d';
import { encodeBpack, BpackArchive } from 'three-rattle/bpack';

await initBloodEngine(undefined, { required: true });

// 2D Tactical Navigation (Blood JPS / Lazy Theta* + Exact 2D EDT Clearance)
const nav = new GridNavMap(64, { cellSize: 2 }).setBlocked(32, 32, true);
const path = nav.findPath(4, 32, 60, 32, { mode: 'theta' });
const clearance = nav.clearanceAt(30, 32); // 4.0 world units

// 2D Cooperative Crowd Steering (Blood ORCA + Helbing Social Force + Scatter)
const crowd = new Crowd2D();
const steer = crowd.stepFused([
  { id: 1, x: 0, y: 0, vx: 20, vy: 0, prefVx: 20, prefVy: 0, radius: 5, maxSpeed: 20 },
  { id: 2, x: 14, y: 0, vx: -20, vy: 0, prefVx: -20, prefVy: 0, radius: 5, maxSpeed: 20 },
]);

// Single-File Binary Asset Pack (Blood WASM validated + O(log N) lookup)
const { bytes } = encodeBpack([['data/units.json', '{"ready":true}']]);
const pack = BpackArchive.fromBytes(bytes);
const cfg = pack.readJson('DATA\\UNITS.JSON');
pack.dispose();
```

### Playing a clip

A `NumberKeyframeTrack` names the property it drives. Pass elapsed **seconds**, not a frame timestamp, to `update`.

```ts
import { AnimationClip, AnimationMixer, Group, LoopPingPong, NumberKeyframeTrack } from 'three-rattle';

const model = new Group();
const track = new NumberKeyframeTrack('.position[y]', [0, 1], [0, 2]);
const clip = new AnimationClip('lift', -1, [track]); // infer duration from keys
const mixer = new AnimationMixer(model);
mixer.clipAction(clip).setLoop(LoopPingPong, Infinity).play();
mixer.update(0.25); // model.position.y is now 0.5
mixer.stopAllAction(); // restore the initial pose
```

### Reading HDR pixels

`new RGBELoader().setDataType(FloatType).parse(bytes)` returns owned linear RGBA data as a `Float32Array`. The default output uses half-float `Uint16Array` words. RGBE uses Blood WASM (`blood_parse_rgbe_hdr`) when attached, falling back to Rattle WASM or JavaScript. For EXR, `await new EXRLoader().parse(bytes)` works for both synchronous raw/RLE and asynchronous ZIP/ZIPS scanlines.

## Atmosphere, clouds and orbital terrain

These synchronous generators run on Blood WASM (`blood_atmo_generate_luts`, `blood_clouds_generate_*`, `blood_sky_generate_stars`, `blood_terrain_build_curved_grid`) when attached and prepare owned GPU-ready data for your own shaders:

```ts
import {
  initRattleEngine, generateAtmosphereLuts, generateCloudVolumes,
  generateStarCatalog, buildCurvedTerrainGrid,
} from 'three-rattle';

await initRattleEngine(undefined, { required: true, bloodOnly: true });
const sky = generateAtmosphereLuts({ planetId: 2 });
const clouds = generateCloudVolumes({ seed: 42, coverageBias: 0.1 });
const stars = generateStarCatalog(9096, 42);
const grid = buildCurvedTerrainGrid(129, 600, 6360, 20);
console.log(sky.scattering.width, clouds.shape.depth, stars.length / 8, grid.vertexCount);
```

- `generateAtmosphereLuts` defaults to Earth (`planetId` 0–5 or 25 custom floats; see [Section 11](src/ENGINE_WASM_ABI.md)). Produces clamp-to-edge RGBA16F `transmittance`, `irradiance` and 3D `scattering` maps with Bruneton-style packing.
- `generateCloudVolumes` returns repeat-wrapped linear RGBA8 `shape` and `detail` volumes plus `curl` and `weather` maps.
- `generateStarCatalog(count = 9096, seed = 0)` returns eight floats per synthetic star (direction XYZ, linear RGB, magnitude, phase). `buildCurvedTerrainGrid(gridRes, outerRadius, planetRadius, altitude)` returns `vertices`, `indices`, `vertexCount` and `indexCount` for 2–340 vertices per side.

## Programmable rendering

`ShaderMaterial` and `RawShaderMaterial` support custom attributes, grouped draws, render hooks, uniforms and extra passes on both backends. Supply GLSL for WebGL2 and WGSL for WebGPU. Group the sources with `simple({ name, vert, frag, wgsl })` and `renderer.registerShaderFamily(...)`, or use `renderer.shaderFamilies` (`ShaderFamilyRegistry`) directly.

Use `RenderTarget` (`WebGLRenderTarget` alias), `DepthTexture`, `PingPongTarget`, and `FrameGraph` for explicit offscreen passes, plus `GPURenderBundle` replay, persistent staging rings, automatic static mesh interleaving, and `precompileAsync` on WebGPU:

```ts
import { FrameGraph, RenderTarget, type Camera, type Renderer, type Scene } from 'three-rattle';

export async function sample(renderer: Renderer, scene: Scene, camera: Camera) {
  const target = new RenderTarget(64, 64, { samples: 4 });
  const graph = new FrameGraph();
  try {
    graph.beginFrame(renderer);
    try {
      graph.addPass({ target, clearColor: true, clearDepth: 1,
        execute(r) { r.render(scene, camera); } }).run();
    } finally { graph.endFrame(); }
    return await renderer.readRenderTargetPixelsAsync(target, 0, 0, 1, 1, new Uint8Array(4));
  } finally { target.dispose(); }
}
```

## Measured performance

### Blood WASM SIMD128 Kernel Speedups (Zero `unsafe`, Zero Imports)

Measured in Node.js 22 on **Windows 11 · Core i7-12700KF**, bit-exact / 1-ULP parity verified against JavaScript and legacy Rust/Rattle WASM:

| Workload | JS | Legacy Rattle WASM | Blood WASM | Speedup |
| --- | ---: | ---: | ---: | ---: |
| 10,000-sphere frustum cull (×200) | 35.68 ms | 4.30 ms | **3.65 ms** | **9.76×** vs JS (`1.18×` vs Rust) |
| 64-bone skin palette batch (×4,000) | 11.39 ms | 36.53 ms | **6.80 ms** | **1.67×** vs JS (**5.37×** vs Rust) |
| 256×256 DXT5 decode (×40) | 21.61 ms | 10.21 ms | **6.20 ms** | **3.48×** vs JS (`1.65×` vs Rust) |
| 64-unit Helbing Social Force (×150) | 26.00 ms | — | **5.50 ms** | **4.73×** vs JS |
| 64-unit 2D ORCA LP batch (×60) | 8.12 ms | — | **2.79 ms** | **2.91×** vs JS |
| 24px 3-band Cubemap Filter | 42.52 ms | — | **8.99 ms** | **4.73×** vs JS (`0/255` diff) |
| 256² Multi-Layer Terrain Bake | 39.17 ms | — | **9.22 ms** | **4.25×** vs JS (`≤1/255` diff) |
| Binary size (`0` host imports) | — | 574.6 KB | **282.1 KB** | **−50.9%** |

### Fleet WebGPU / WebGL2 GPU Benchmark

**Windows 11 · Brave · GeForce RTX 3070 · Core i7-12700KF · 1440×810 · DPR 1 · 4× MSAA · 180 Hz**:

| Instances (visible) | Backend | Presented FPS | 1% low | CPU submit p50 | GPU pass |
| --- | --- | ---: | ---: | ---: | ---: |
| 6,000 (4,935) | WebGPU | 180.0 | 178.6 | 0.605 ms | 0.948 ms |
| 6,000 (4,935) | WebGL2 | 180.0 | 178.4 | 0.505 ms | 0.922 ms |
| 10,000 (8,245) | WebGPU | 180.0 | 178.4 | 0.900 ms | 1.420 ms |
| 10,000 (8,245) | WebGL2 | 180.0 | 178.6 | 0.750 ms | 1.445 ms |

## Verification & Trust Boundaries

- **Package & Blood-native checks:** **272/272 tests** across staged Node suites exercising both `threert_blood.wasm` (zero-Rust `bloodOnly` mode) and `threert_engine.wasm`, all **626/626 JS↔TS value exports** on each of the four main entries, all modular subpaths, WebGPU render bundles/interleaving/photoreal passes, and strict TypeScript consumer compilation (`tsc --noEmit`).
- **Blood WASM compiler checks:** `24/24` Blood unit/property/budget tests pass (`@budget(max_heap_allocs: 0)` on hot kernels, zero `unsafe`, zero host imports).
- **Live GPU matrix:** Windows 11 · GeForce RTX 3070 · Brave, Chrome, Edge and Firefox on WebGPU and WebGL2 (**544/544 pixel assertions**, 0 console/page/GPU errors, 0 leaked GPU resources). Safari, macOS/Metal, Linux browsers, mobile devices and AMD/Intel GPUs remain untested.
- **Abstract AnTT proofs:** [verify-antt/](verify-antt/) contains **22 modules** (168 admitted declarations, 5,845 proved-kernel items, 98/98 theorem reports with `axioms: none`). These are abstract `Nat` models, not proofs of compiled WASM or GPU shaders.

### Rebuild and check a source release

```sh
npm run build:blood   # Rebuild wasm/threert_blood.wasm via Blood in WSL
npm run test:blood    # Run Blood WASM unit & zero-alloc budget tests
npm run build:wasm    # Rebuild legacy wasm/threert_engine.wasm via Rust/rt2rs
npm run typecheck     # Strict TypeScript consumer & declaration check
npm test              # Full Node test suite
npm pack --dry-run
```

## License and attribution

[MIT](LICENSE). Derived from the MIT-licensed core of [Eugene Hauptmann's `threers` v0.1.4](https://github.com/eugenehp/threers/tree/93657367499209cfab5c48750894cac27f996175). The upstream CMAA2 shader is not included. [Anthropic Rattle and AnTT](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56) and [Blood](https://github.com/anomalyco/blood) are external toolchain references, not redistributed here. See [NOTICE](NOTICE).
