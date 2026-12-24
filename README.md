<div align="center">

# three.rt

**A standalone 3D WebGPU & WebGL2 engine with a Three.js-style API, zero Three.js dependency, and a zero-import WASM SIMD128 compute layer.**

[![Package](https://img.shields.io/badge/npm-three--rattle%201.0.0-38f5d7?style=flat-square&labelColor=0d1117)](package.json)
[![License: MIT](https://img.shields.io/badge/license-MIT-58a6ff?style=flat-square&labelColor=0d1117)](LICENSE)
[![WASM Imports](https://img.shields.io/badge/WASM%20host%20imports-0-38f5d7?style=flat-square&labelColor=0d1117)](src/ENGINE_WASM_ABI.md)
[![Blood WASM](https://img.shields.io/badge/Blood%20WASM-282%20KB%20·%200%20unsafe-ff8a4c?style=flat-square&labelColor=0d1117)](tools/blood-wasm-poc/README.md)
[![Subpaths](https://img.shields.io/badge/modular%20subpaths-31-a882ff?style=flat-square&labelColor=0d1117)](package.json)
[![Node](https://img.shields.io/badge/node-%3E%3D22-3fb950?style=flat-square&labelColor=0d1117)](package.json)

<br>

![Relay 07 rendered live in WebGPU by three.rt](docs/media/relay07-webgpu.gif)

<sub><b>Relay 07</b> — live WebGPU capture on RTX 3070 with AgX tone mapping, PCF shadows, SSAO, HDR bloom, instanced squadrons, and a skeletal walker rig. Run locally with <code>npm run demo</code>.</sub>

</div>

---

## What is `three.rt`?

`three.rt` (`three-rattle`) is a self-contained browser/WASM 3D rendering and real-time simulation engine built from scratch around two ideas:

1. **Familiar Three.js-style ergonomics, zero Three.js dependency.** The root, `webgpu`, `webgl2`, and `scene` entries expose **626 strictly typed runtime exports** — covering **419/419 Three.js r169 core names**, loaders, controls, TSL node shaders (compiling to both WGSL and GLSL), WebGPU/WebGL2 renderers, `FrameGraph`, `GPURenderBundle` replay, and **31 modular subpath packages** spanning Clustered Forward+ lighting, Hi-Z occlusion culling, 3D World SDF GI, Navier-Stokes smoke, GPU meshlets, spatial upscaling (FSR1 EASU/RCAS + Lanczos-3), 2D grid navigation, and cooperative crowd steering.
2. **Import-free WASM SIMD128 compute underneath.** Hot CPU loops — frustum culling, SoA scene-graph traversal, skeletal skinning, BC1–BC5 texture decoding, radix sorting, particle kinematics, PMREM/BRDF LUT generation, 2D pathfinding, and crowd steering — run inside a compact **Blood-native WASM SIMD128 backend** (`wasm/threert_blood.wasm`: **282.1 KB raw / 100.6 KB gzip · 82 exports · 0 host imports · zero `unsafe` · 0.20 ms cold init**), backed by the full **Rattle (`.rt`) core** (`wasm/threert_engine.wasm`: **207 exports · 0 host imports**) and automatic pure-JS fallbacks.

> **Compatibility note:** Name coverage does not imply drop-in behavioral or pixel parity with Three.js. `three.rt` is an independent engine with its own WebGPU/WebGL2 backends, WASM SoA runtime, and WebGPU compute subsystems.

---

## Head-to-Head Performance

All benchmarks below are **completely application-agnostic**, verify bit-exact or `< 1e-4` parity before timing, and are reproducible from the [benchmarks/](benchmarks/) directory (`npm run bench`).

### 1. Live WebGPU & WebGL2 GPU Head-to-Head (`three.rt` vs Three.js r182)

<div align="center">

![Side-by-side live WebGPU comparison: three.rt vs Three.js r182 on 25,000 PBR instances](docs/media/webgpu-head-to-head.gif)

<sub><b>Live RTX 3070 WebGPU capture</b> — identical 25,000-instance 3D metallic PBR world at 1280×720. Left: <b>three.rt WebGPU</b> (<code>RattleSoaScene</code> + Blood WASM SIMD128 + <code>drawIndexedIndirect</code>) at <b>622 FPS / 1.3 ms CPU</b>. Right: <b>Three.js r182 WebGPU</b> (<code>Frustum</code> + <code>Matrix4.compose</code> + <code>InstancedMesh</code>) at <b>485 FPS / 1.8 ms CPU</b>.</sub>

</div>

Measured solo per engine on **Windows 11 · Intel Core i7-12700KF · NVIDIA GeForce RTX 3070 · Chrome 159 · 1280×720 · DPR 1 · vsync disabled** (`100` frames after `25` warmup frames, `0` console/GPU errors, verified non-black framebuffer output; raw data in [benchmarks/gpu-results.json](benchmarks/gpu-results.json)):

| Scene (`1280×720`, uncapped) | `three.rt` WebGPU | `Three.js r182` WebGPU | WebGPU Delta | `three.rt` WebGL2 | `Three.js r182` WebGL2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **3D Orbital World Cull+Pack (25k inst)** | **621.9 FPS** (`1.3 ms` CPU · `455` 1% low) | 485.4 FPS (`1.8 ms` · `333` 1% low) | **+28% FPS · −28% CPU** | 753.6 FPS (`1.1 ms`) | 967.1 FPS (`0.8 ms`) |
| **3D Orbital World Cull+Pack (50k inst)** | **307.9 FPS** (`2.8 ms` CPU · `233` 1% low) | 221.9 FPS (`3.9 ms` · `139` 1% low) | **+39% FPS · +67% 1% low** | 390.3 FPS (`2.2 ms`) | 391.1 FPS (`2.1 ms`) |
| **Dynamic PBR Swarm (5k moving inst)** | **975.6 FPS** (`0.7 ms` CPU · `625` 1% low) | 791.1 FPS (`0.9 ms` · `238` 1% low) | **+23% FPS · 2.6× 1% low** | 945.2 FPS (`0.7 ms`) | 1273.9 FPS (`0.6 ms`) |
| **Dynamic PBR Swarm (15k moving inst)** | **382.8 FPS** (`2.1 ms` CPU · `227` 1% low) | 307.9 FPS (`2.6 ms` · `54` 1% low) | **+24% FPS · 4.2× 1% low** | 435.9 FPS (`1.8 ms`) | 414.3 FPS (`1.8 ms`) |
| **Un-instanced Scene Graph (1,000 meshes)** | 155.4 FPS (`5.2 ms` CPU) | **269.3 FPS** (`3.1 ms` CPU) | −42% vs Three WebGPU | 346.6 FPS (`2.3 ms`) | **740.7 FPS** (`0.9 ms`) |
| **Un-instanced Scene Graph (2,500 meshes)** | 82.8 FPS (`10.8 ms` CPU) | **126.1 FPS** (`7.7 ms` CPU) | −34% vs Three WebGPU | 162.5 FPS (`5.8 ms`) | **322.4 FPS** (`2.6 ms`) |

**What this shows honestly:**
- **On WebGPU instanced workloads**, `three.rt` outperforms Three.js r182 WebGPU by **+23% to +39% average FPS** and delivers **1.4× to 4.2× higher 1% low frametime stability** (no mid-run pipeline/bind-group stutters), while scaling cleanly via `RattleSoaScene` + `drawIndexedIndirect`.
- **On WebGL2 at 15k–50k instances**, `three.rt` matches or slightly edges Three.js r182 WebGL2 (`436` vs `414` FPS at 15k moving; `390` vs `391` FPS at 50k world).
- **On thousands of un-instanced individual `Mesh` draw calls**, Three.js (especially WebGL2 at `322` FPS on 2,500 draws) is faster than per-draw submission in `three.rt`. For high-object-count scenes in `three.rt`, prefer `InstancedMesh`, `RattleSoaScene`, `GPURenderBundle`, `three-rattle/gpu-cull`, or `three-rattle/meshlet-gpu`.

---

### 2. Compute & WASM Head-to-Head (`three.rt` vs Rust, AssemblyScript, V8 JS & Three.js r182)

<div align="center">

![Animated head-to-head compute benchmark race across Blood WASM, Rust WASM, AssemblyScript, Rattle WASM, Pure JS, and Three.js r182](docs/media/compute-benchmark-race.gif)

<sub>Measured median wall time (lower is faster; bars scaled by throughput relative to Pure JS) across 9 interleaved round-robin runs in Node.js 22.17 on Core i7-12700KF.</sub>

</div>

Every competitor executes the **exact same deterministic dataset and algorithm** with bit-exact or `< 1e-4` parity asserted prior to timing ([benchmarks/run-compute-bench.mjs](benchmarks/run-compute-bench.mjs), [benchmarks/compute-results.json](benchmarks/compute-results.json)):
- **`three.rt` Blood WASM**: `wasm/threert_blood.wasm` (SIMD128, **0 `unsafe`**, bounds-checked slices, **0 host imports**).
- **Rust WASM SIMD128**: [benchmarks/competitors/rust_kernels.rs](benchmarks/competitors/rust_kernels.rs) compiled via `rustc 1.97.1 --target wasm32-unknown-unknown -C opt-level=3 -C lto=fat -C target-feature=+simd128` using explicit `core::arch::wasm32` `unsafe` raw-pointer SIMD128 intrinsics (strongest un-handicapped Rust WASM baseline).
- **AssemblyScript SIMD128**: [benchmarks/competitors/as_kernels.ts](benchmarks/competitors/as_kernels.ts) compiled via `asc 0.28.20 --optimizeLevel 3 --converge --noAssert --enable simd --runtime stub` (0 host imports).
- **`three.rt` Rattle WASM**: `wasm/threert_engine.wasm` (legacy `rt2rs` Rust-lowered WASM).
- **Pure JS (V8)**: Zero-allocation typed-array JavaScript in Node.js 22.17 (V8 TurboFan JIT).
- **Three.js r182 CPU**: `three@0.182.0` standard CPU APIs (`Frustum.intersectsSphere`, `Matrix4.multiplyMatrices`, `Skeleton.update`, `DataUtils.toHalfFloat`).
- **Native Rust x86-64**: [benchmarks/competitors/rust_native.rs](benchmarks/competitors/rust_native.rs) compiled via `rustc 1.97.1 -C opt-level=3 -C target-cpu=native` (safe idiomatic native x86-64 ceiling reference).

| Workload (median ms · lower is faster) | Blood WASM (`0 unsafe`) | Rust WASM (`unsafe` SIMD) | AssemblyScript (`noAssert` SIMD) | Rattle WASM | Pure JS (V8) | Three.js r182 | Native Rust x64 | Blood vs JS / Three |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Frustum Sphere Cull** (`10k × 400`) | **5.83 ms** | 4.91 ms | 7.72 ms | 8.29 ms | 25.23 ms | 53.38 ms | 16.29 ms\* | **4.33× JS · 9.16× Three** |
| **Batched 4×4 Matrix Mul** (`8k × 100`) | **7.37 ms** | 3.03 ms | 3.84 ms | 10.93 ms | 21.83 ms | 15.48 ms | 2.45 ms | **2.96× JS · 2.10× Three** |
| **64-Bone Skin Palette** (`×4,000`) | **2.67 ms** | 0.83 ms | 1.16 ms | 31.82 ms | 5.39 ms | 6.45 ms | 0.63 ms | **2.02× JS · 2.42× Three** |
| **BC3/DXT5 Decode** (`256² × 80`) | **11.46 ms** | 13.40 ms | 12.35 ms | 18.43 ms | 26.02 ms | — | 12.10 ms | **2.27× JS · 1.17× Rust** |
| **Float32 → FP16 Pack** (`262k × 80`) | **54.56 ms** | 31.55 ms | 24.21 ms | — | 77.11 ms | 67.64 ms | 7.74 ms | **1.41× JS · 1.24× Three** |
| **LSD Radix Sort** (`100k u32 × 20`) | **15.77 ms** | 13.89 ms | 15.56 ms | — | 30.23 ms\*\* | — | 14.40 ms | **1.92× JS · 20.9× `sort()`** |
| **SoA Particle Physics** (`50k × 200`) | **13.12 ms** | 11.47 ms | 9.64 ms | — | 45.84 ms | — | 58.44 ms\* | **3.49× JS** |
| **2D Lazy Theta\*** (`128² maze × 80`) | **24.48 ms** | — | — | — | 247.77 ms | — | — | **10.12× JS** |
| **Exact 2D EDT Field** (`256² × 20`) | **31.01 ms** | — | — | — | 50.57 ms | — | — | **1.63× JS** |
| **64-Agent ORCA + Social Force** (`×100`) | **4.55 ms** | — | — | — | 10.34 ms | — | — | **2.27× JS** |

<sub>\* Safe scalar loops in Native Rust x64 did not auto-vectorize across NaN-preserving frustum comparisons or branchy alive-index compaction, whereas Blood, Rust WASM, and AssemblyScript use explicit 4-wide SIMD128.<br>
\*\* Pure JS `30.23 ms` is a hand-written typed-array LSD radix sort; standard `Uint32Array.prototype.sort()` took <b>329.02 ms</b> (<b>20.9× slower</b> than Blood WASM).</sub>

**Honest takeaways from the compute numbers:**
- **Blood WASM beats Pure JS on 10/10 workloads (`1.41×` to `10.12×`) and beats Three.js r182 CPU on 4/4 shared workloads (`1.24×` to `9.16×`)** — all with **zero `unsafe`**, bounds-checked slices, `@budget(max_heap_allocs: 0)` verification, and **0 host imports**.
- **Blood WASM matches or beats hand-tuned `unsafe` Rust WASM and AssemblyScript on BC3 decoding (`11.46 ms` vs `13.40 ms` / `12.35 ms`) and stays within `1.14×–1.19×` on culling, radix sort, and SoA particle physics.**
- **Where raw-pointer `unsafe` Rust WASM / AssemblyScript pull ahead (`2.4×–3.2×` on mat4/skinning)**: `blood_mat4_mul_batch` and `blood_skin_eval_batch` perform two-pass safe index-table validation (`jobs` / `boneMap` pre-validation before any writes) and slice bounds checks with zero `unsafe`, whereas the standalone Rust/AS micro-kernels use unchecked raw pointers on contiguous arrays.

---

### 3. Binary Footprint & Cold-Start Comparison

| Artifact / Runtime | Raw Size | Gzip Size | Host Imports | Exports | Cold Compile + Init |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`three.rt` Blood WASM (`threert_blood.wasm`)** | **282.1 KB** | **100.6 KB** | **0** | 82 | **0.20 ms** |
| **`three.rt` Rattle WASM (`threert_engine.wasm`)** | 561.2 KB | 189.8 KB | **0** | 208 | 0.52 ms |
| **`three.rt` Core WebGPU + Shim JS** (39 ES modules, unminified) | 981.1 KB | 285.3 KB | — | 626 | — |
| **Three.js r182 WebGL** (`core.min` + `module.min`) | 718.8 KB | 181.3 KB | — | 419+ | — |
| **Three.js r182 WebGPU** (`core.min` + `webgpu.min`) | 973.9 KB | 265.9 KB | — | 419+ | — |

---

## Live Blood WASM Navigation & Crowd Steering

<div align="center">

![Live Blood WASM Grid-Nav and Crowd2D visualization](docs/media/blood-nav-crowd.gif)

<sub>Left: <b><code>three-rattle/grid-nav</code></b> computing an exact 2D Euclidean Distance Transform heatmap alongside live Jump Point Search (orange) vs. any-angle Lazy Theta* (cyan) at <b>0.30 ms/pair</b>. Right: <b><code>three-rattle/crowd2d</code></b> running fused 2D RVO2 ORCA + Helbing Social Force around a moving hazard at <b>0.10 ms/step</b>.</sub>

</div>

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
const steer = crowd.stepFused(
  [
    { id: 1, x: 0, y: 0, vx: 20, vy: 0, prefVx: 20, prefVy: 0, radius: 5, maxSpeed: 20 },
    { id: 2, x: 14, y: 0, vx: -20, vy: 0, prefVx: -20, prefVy: 0, radius: 5, maxSpeed: 20 },
  ],
  [{ x: 7, y: 0, radius: 6 }],
);

// Single-File Binary Asset Pack (Blood WASM validated + O(log N) FNV-1a-64 lookup)
const { bytes } = encodeBpack([['data/config.json', '{"ready":true}']]);
const pack = BpackArchive.fromBytes(bytes);
const cfg = pack.readJson('DATA\\CONFIG.JSON');
pack.dispose();
```

---

## Quickstart

```sh
npm install three-rattle
```

Launch the included **Relay 07** standalone WebGPU/WebGL2 scene (Node.js 22+, zero build step):

```sh
npm --prefix node_modules/three-rattle run demo
# Or from a source checkout:
npm run demo
```

Open <http://127.0.0.1:8080/> (use `localhost` or HTTPS for WebGPU).

### Blood-Native Single-WASM Boot (Recommended)

Pass `{ required: true, bloodOnly: true }` to `initRattleEngine()` to boot exclusively on `threert_blood.wasm` (**282 KB**, zero `threert_engine.wasm` fetch):

```ts
import {
  Scene, PerspectiveCamera, HemisphereLight, GLTFLoader, PMREMGenerator,
  AgXToneMapping, EffectComposer, createAutoRenderer, initRattleEngine,
} from 'three-rattle';

export async function mountScene(canvas: HTMLCanvasElement, modelUrl: URL) {
  await initRattleEngine(undefined, { required: true, bloodOnly: true });
  const asset = await new GLTFLoader().loadAsync(modelUrl);
  const scene = new Scene().add(asset.scene, new HemisphereLight(0xffffff, 0x445566, 1));
  const camera = new PerspectiveCamera(50, 16 / 9, 0.1, 200);
  camera.position.set(0, 1.5, 6);
  camera.lookAt(0, 0, 0);

  // Blood-accelerated PMREM specular mip chain + split-sum BRDF LUT
  const { levels, lut } = new PMREMGenerator().generate(32);

  const renderer = await createAutoRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  const composer = new EffectComposer(renderer, {
    pmrem: true, ssao: true, bloom: true, toneMapping: AgXToneMapping,
  });
  composer.setSize(1280, 720);

  const draw = () => composer.render(scene, camera);
  const unsub = renderer.onContextRestored(draw);
  draw();

  return () => {
    unsub();
    composer.dispose();
    scene.dispose();
  };
}
```

### Zero-Copy Indirect Instancing (`RattleSoaScene` + `drawIndexedIndirect`)

```ts
import {
  InstancedMesh, OctahedronGeometry, MeshStandardMaterial, Frustum, Matrix4,
  RattleSoaScene, initRattleEngine,
} from 'three-rattle';

await initRattleEngine(undefined, { required: true, bloodOnly: true });
const soa = new RattleSoaScene({ capacity: 25000 });
const geo = new OctahedronGeometry(0.6, 0);
soa.setMeshes([{ indexCount: geo.index.count, firstIndex: 0, baseVertex: 0 }]);

const inst = new InstancedMesh(geo, new MeshStandardMaterial({ roughness: 0.3, metalness: 0.8 }), 25000);
// ...spawn entities with soa.spawn() / soa.setTransform() / soa.setMeta()...

// Per frame: Blood WASM SIMD128 updates transforms, frustum-culls, and emits DrawIndexedIndirect
const frustum = new Frustum().setFromProjectionMatrix(
  new Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse),
);
const visible = soa.updateAndCull(frustum);
soa.bindIndirectMesh(inst); // feeds pass.drawIndexedIndirect() on WebGPU & drawElementsInstanced() on WebGL2
```

### Compile-Once `WebAssembly.Module` Worker Sharing

```ts
// Main thread
import { ensureCompiledBloodModule } from 'three-rattle/blood';
const bloodModule = await ensureCompiledBloodModule();
worker.postMessage({ type: 'init', bloodModule });

// Worker thread (instant instantiation, zero extra HTTP fetch)
import { initBloodEngine } from 'three-rattle/blood';
self.onmessage = async ({ data }) => {
  if (data.bloodModule) await initBloodEngine(data.bloodModule);
};
```

---

## Modular Package Architecture (31 Subpaths)

Every subsystem ships with strict TypeScript declarations (`.d.ts`) and zero Three.js dependencies.

### Core 3D, Shaders & Portable Crates

| Subpath | Capabilities |
| --- | --- |
| `three-rattle` / `webgpu` / `webgl2` / `scene` | 626 shared exports: 419 r169 core APIs, `WebGPURenderer`, `WebGL2Renderer`, `EffectComposer`, `FrameGraph`, `GPURenderBundle`, `RattleSoaScene`, `RattleRig`, glTF/GLB/OBJ/STL/PLY/HDR/EXR/ALO loaders, Web Audio, WebXR |
| `three-rattle/tsl` | 84 TSL shader graph operators, inputs, and `NodeMaterial` compiling to both WGSL and GLSL |
| `three-rattle/splats` | Binary Gaussian PLY loader, Blood/Rattle depth sorting, and instanced splat clouds |
| `three-rattle/meshlet` | CPU meshlet construction, culling, and screen-space LOD |
| `three-rattle/nav` | 3D navigation meshes, A* + funnel pathfinding, and 3D crowd steering |
| `three-rattle/animgraph` | State machines, 2D blend spaces, tweens, springs, camera rigs, Two-Bone & FABRIK IK |
| `three-rattle/vfx` | Particle graphs, emitters, and CPU or WebGPU compute simulation |
| `three-rattle/softbody` | XPBD signed-volume tetrahedral soft-body solver and lattices |

### Blood WASM SIMD128 Compute & Asset Addons

| Subpath | Capabilities |
| --- | --- |
| `three-rattle/blood` | `initBloodEngine`, `ensureCompiledBloodModule`, `bloodScratch`, `float32ToFloat16Fast`, `packTrsMatrices`, `radixSortU32`, `mulMat4Batch`, `stepParticlesSoA` |
| `three-rattle/grid-nav` | `GridNavMap`, Jump Point Search (`findPathJPS`), any-angle `findPathLazyTheta`, exact 2D EDT (`computeDistanceField2D`), supercover LOS |
| `three-rattle/crowd2d` | `Crowd2D`, RVO2 2D ORCA (`stepOrcaBatch`), Helbing Social Force (`stepSocialForceBatch`), fused steering, PIBT cooperative grid unjamming |
| `three-rattle/bpack` | `BpackArchive` & `encodeBpack` — `BPK1` binary asset archive with zero-alloc Blood WASM validation & `O(log N)` FNV-1a-64 lookup |

### WebGPU Compute Subsystems

| Subpath | Capabilities |
| --- | --- |
| `three-rattle/gpu-cull` | `GPUCuller` — WebGPU compute frustum + distance-LOD culling & workgroup-compacted `DrawIndexedIndirect` |
| `three-rattle/hiz` | `HiZOcclusionSystem` — single-pass / two-phase Hierarchical-Z max-Z depth pyramid & `O(1)` 4-tap occlusion culling |
| `three-rattle/clustered-lighting` | `ClusteredForwardSystem` — `16×9×24` (3,456-cluster) Clustered Forward+ lighting (512 dynamic lights) & 128 3D OBB projected PBR decals |
| `three-rattle/world-sdf` | `WorldSdfLighting`, `bakeWorldSdf`, `patchWorldSdfCrater` — 3D world-space SDF, Fast-SDF-AO, analytical penumbra soft shadows, `32×32×12` bounce GI probe volume & CSG carving |
| `three-rattle/smoke-ns` | `NavierStokesSmokePlume` — real-time 3D incompressible Navier-Stokes buoyant smoke (MacCormack advection, Fedkiw vorticity confinement, Jacobi Poisson projection) & Beer-Lambert ray-marcher |
| `three-rattle/meshlet-gpu` | `VgmMeshletEngine`, `buildMeshletClusters` — GPU-driven meshlet cluster cone/frustum culling & DAG screen-space geometric-error LOD |
| `three-rattle/gpu-pmrem` | `GpuHdrProbeSystem` — GPU compute linear-HDR GGX importance-sampled PMREM prefilter & 6-face solid-angle irradiance reducer |
| `three-rattle/gpu-skin-particles` | `GpuSkinBlender` (GPU compute skeletal pose cross-fade & hierarchy skinning) + `GpuComputeParticles` (birth-only compute particle pool) |
| `three-rattle/weather-gpu` | `GPUWeatherField` — GPU-simulated Ornstein-Uhlenbeck turbulent rain/snow/sand/ash field with optional 3D SDF impact respawn & workgroup frustum compaction |
| `three-rattle/spatial-upscale` | `spatialShader` & `spatialFragment` — dual WGSL/GLSL AMD FidelityFX FSR1 EASU/RCAS (MIT) + Lanczos-3 spatial upscaler with HDR SRTM shoulder |

### Photoreal Rendering, Color Science & Procedural FX

| Subpath | Capabilities |
| --- | --- |
| `three-rattle/color-science` | AgX / ACES tone mapping (WGSL/GLSL/CPU parity), micro-PBR detail, and 3D parallax interiors |
| `three-rattle/ibl` | WebGPU procedural sky PMREM & split-sum BRDF LUT generator |
| `three-rattle/lighting` | WebGPU compute GTAO + SSGI, 10-step IGN-jittered sun contact shadows (SSCS), spatial denoise, SSR & auto-exposure |
| `three-rattle/volumetrics` | Froxel volumetric fog with CSM shadow injection & ray integration |
| `three-rattle/space-sky` | Procedural starfields, blackbody color ramps, and diffraction spikes |
| `three-rattle/anim-rig` | Second-order dynamics, C2 pose inertialization, analytic 2-bone IK, walker/suspension/craft kinematics & WebGPU skin compute |
| `three-rattle/energy-fx` | Optical plasma bolts, Mach-diamond ion plumes, Fresnel shield arcs & anamorphic lens streaks (WGSL/GLSL) |
| `three-rattle/nebula-fx` | Volumetric nebulae and planetary atmosphere shaders |
| `three-rattle/weather-fx` | Optical motion-smeared rain streaks and puddle ripples |
| `three-rattle/water-fx` | Gerstner wave displacement and Beer-Lambert optical water |

---

## Atmosphere, Clouds & Orbital Terrain

Synchronous Blood/Rattle WASM generators produce owned GPU-ready `DataTexture` / `Data3DTexture` / indexed mesh buffers with zero external assets:

```ts
import {
  initRattleEngine, generateAtmosphereLuts, generateCloudVolumes,
  generateStarCatalog, buildCurvedTerrainGrid,
} from 'three-rattle';

await initRattleEngine(undefined, { required: true, bloodOnly: true });
const sky = generateAtmosphereLuts({ planetId: 0 });           // RGBA16F Bruneton transmittance, irradiance & 3D scattering
const clouds = generateCloudVolumes({ seed: 42 });             // Tileable RGBA8 3D shape/detail + 2D curl & weather
const stars = generateStarCatalog(9096, 42);                   // 8 floats/star: dir XYZ, linear RGB, magnitude, phase
const grid = buildCurvedTerrainGrid(129, 600, 6360, 20);       // Indexed spherical-curvature terrain patch
```

---

## Verification, Trust Boundaries & Reproducibility

- **Automated Node & TypeScript Suite:** **278/278 tests** passing across all core, Blood-native, WebGPU render-bundle, photoreal, and WebGPU compute subsystem suites, `626/626` JS↔TS root export parity across all four main entries, and strict `tsc --noEmit` consumer compilation across all 31 subpaths.
- **Blood WASM Guarantees:** `24/24` Blood unit, randomized property, and `@budget(max_heap_allocs: 0)` verification checks — **zero `unsafe`**, **zero host imports**.
- **Renderer Hardening:** WebGPU `<= 16 MiB` chunked `writeTexture` slicing for large texture arrays, ref-counted WebGL2 GLSL program deduplication with automatic depth-comparison shadow sampler sync, and zero-leak GPU resource disposal verified across all subsystems.
- **Live GPU Coverage & Limits:** Verified on Windows 11 · NVIDIA GeForce RTX 3070 (Chrome 159, Brave 159, Edge 159, Firefox 162 on WebGPU & WebGL2, `0` console/GPU errors, `0` leaked resources). Safari, macOS/Metal, Linux browsers, mobile GPUs, and AMD/Intel GPUs remain untested.
- **Abstract AnTT Proofs:** [verify-antt/](verify-antt/) contains **22 modules** (`168` admitted declarations, `5,845` kernel-checked items, `98/98` theorem reports with `axioms: none`). These prove abstract `Nat` models only — not compiled WASM bytecode or GPU shaders.

### Build, Test & Benchmark Locally

```sh
npm test              # Full Node test suite (278 tests + release/ABI/hygiene checks)
npm run typecheck     # Strict TypeScript check across all 31 modular subpaths
npm run bench         # Reproduce CPU & WASM head-to-head benchmarks
npm run build:blood   # Rebuild wasm/threert_blood.wasm via Blood in WSL
npm run test:blood    # Run Blood unit, property & zero-alloc budget checks
npm run build:wasm    # Rebuild wasm/threert_engine.wasm via Rust/rt2rs
npm pack --dry-run    # Verify lean npm package contents
```

See [src/ENGINE_WASM_ABI.md](src/ENGINE_WASM_ABI.md), [types/index.d.ts](types/index.d.ts), and [types/typecheck_consumer.ts](types/typecheck_consumer.ts) for full ABI and typing documentation.

---

## License & Attribution

[MIT](LICENSE). Derived from the MIT-licensed core of [Eugene Hauptmann's `threers` v0.1.4](https://github.com/eugenehp/threers/tree/93657367499209cfab5c48750894cac27f996175). `src/spatial_upscale.mjs` includes an MIT-licensed port of AMD FidelityFX Super Resolution 1 (EASU/RCAS). [Anthropic Rattle & AnTT](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56) and [Blood](https://github.com/anomalyco/blood) are external toolchain references, not redistributed here. See [NOTICE](NOTICE).
