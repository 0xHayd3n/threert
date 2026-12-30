<div align="center">

# Plasma Engine

**A multi-backend 3D rendering & real-time simulation engine uniting the `three-rattle` (`three.rt`) WebGPU & WebGL2 browser runtime, a zero-import Blood & Rattle WASM SIMD128 compute layer, and a native DirectX 12 / Vulkan 1.3 RHI.**

[![Package](https://img.shields.io/badge/npm-three--rattle%201.0.0-38f5d7?style=flat-square&labelColor=0d1117)](package.json)
[![License: MIT](https://img.shields.io/badge/license-MIT-58a6ff?style=flat-square&labelColor=0d1117)](LICENSE)
[![WASM Imports](https://img.shields.io/badge/WASM%20host%20imports-0-38f5d7?style=flat-square&labelColor=0d1117)](src/ENGINE_WASM_ABI.md)
[![Blood WASM](https://img.shields.io/badge/Blood%20WASM-282%20KB%20·%200%20unsafe-ff8a4c?style=flat-square&labelColor=0d1117)](tools/blood-wasm-poc/README.md)
[![Subpaths](https://img.shields.io/badge/modular%20subpaths-34-a882ff?style=flat-square&labelColor=0d1117)](package.json)
[![Native RHI](https://img.shields.io/badge/native%20RHI-DX12%20%2B%20Vulkan%201.3%20·%2049%20SM6.6%20shaders-f97583?style=flat-square&labelColor=0d1117)](native/README.md)
[![Node](https://img.shields.io/badge/node-%3E%3D22-3fb950?style=flat-square&labelColor=0d1117)](package.json)

<br>

[Why Plasma?](#why-plasma-engine-three-rattle) · [Head-to-Head Benchmarks](#head-to-head-performance) · [Native DX12 / Vulkan RHI](#native-desktop-engine-native--plasma-rhi--blood-workspace) · [Quickstart](#quickstart) · [34 JS Subpaths](#modular-package-architecture-34-js-subpaths) · [Verification](#verification-trust-boundaries--reproducibility)

<br>

![Heliostat 07 rendered live in WebGPU by Plasma Engine / three-rattle](docs/media/relay07-webgpu.gif)

<sub><b>Heliostat 07</b> — live WebGPU capture on RTX 3070 with AgX tone mapping, refractive glass transmission, PCF shadows, half-res SSAO, HDR bloom, rippling twilight ocean, counter-rotating gyroscope gimbals, and 2,048 Blood WASM SIMD128 indirect orbital shards. Launch locally in seconds with <code>npm run demo</code>.</sub>

</div>

---

## Why Plasma Engine (`three-rattle`)?

**Plasma Engine** brings browser WebGPU/WebGL2 rendering, zero-import WebAssembly SIMD128 compute, and a full native DirectX 12 / Vulkan 1.3 RHI under one cohesive, MIT-licensed architecture. The browser/WASM npm package keeps the **`three-rattle`** (`three.rt`) package name for drop-in stability across existing projects, while the full web + native stack carries the **Plasma Engine** brand.

```mermaid
flowchart LR
  App["App / Game / Simulation"] --> Web["three-rattle (34 JS Subpaths)\nWebGPU + WebGL2 + TSL WGSL/GLSL"]
  App --> Native["Plasma Native Workspace (14 Blood Pkgs)\nC-ABI + Pure-Blood ECS, Nav, Assets"]
  Web --> Wasm["Blood WASM SIMD128 (282 KB · 0 unsafe · 0 imports)\n+ Rattle Core WASM + Pure JS Fallbacks"]
  Native --> RHI["Plasma RHI (threert_rhi)\nDX12 Agility SDK + DXR 1.1 + Vulkan 1.3 SPIR-V\n49 Dual-Compiled HLSL SM 6.6 Shaders"]
  Native --> PhysAud["Jolt Physics v5.3.0\nSteam Audio v4.8.1 + miniaudio"]
```

1. **WebGPU-First Browser Runtime (`three-rattle`) — familiar ergonomics, zero Three.js dependency.**
   Exposes **626 strictly typed exports** across root, `webgpu`, `webgl2`, and `scene` entries (covering **419/419 Three.js r169 core names**), TSL node shaders compiling to both WGSL and GLSL, `FrameGraph`, `GPURenderBundle` replay, dynamic-offset uniform slabs, and **34 modular JS subpath packages** — spanning Clustered Forward+ lighting, Hi-Z occlusion culling, 3D World SDF GI, Navier-Stokes buoyant & zero-G smoke, GPU meshlets, Karis-Kawase compute bloom, FSR1/Lanczos spatial upscaling, physical water/ice/molten/SPOM optics, weather FX, 2D grid navigation, and cooperative crowd steering.
2. **Import-Free Blood & Rattle WASM SIMD128 Compute Layer.**
   Hot CPU loops — frustum culling, SoA scene-graph traversal, QBVH raycasting, skeletal skinning, BC1–BC5 texture decoding, radix sorting, particle kinematics, PMREM/BRDF LUT generation, 2D pathfinding, and crowd steering — run inside **`wasm/threert_blood.wasm`** (**282.1 KB raw / 100.6 KB gzip · 82 exports · 0 host imports · zero `unsafe` · 0.20 ms cold init**), backed by **`wasm/threert_engine.wasm`** (207 exports, 0 host imports) and automatic pure-JS fallbacks.
3. **Native Desktop Engine ([native/](native/README.md) — Plasma RHI + 14-Package Blood Workspace).**
   A 100% game-agnostic desktop engine featuring **DirectX 12 (Agility SDK, DXR 1.1) & Vulkan 1.3 SPIR-V** via NVIDIA NVRHI (`threert_rhi`, **49 dual-compiled HLSL SM 6.6 shaders**), **65,536-instance GPU-driven rendering**, **zero-hitch 64 MiB placed texture heaps & `<= 1 ms` deferred graveyard**, **multi-vendor upscaling & Frame Generation** (DLSS-G/MFG, FSR 3.1/4 FI, XeSS-FG/XeLL, Reflex, HUD-less UI split), **GPU compute BC7 auto-transcoding**, **GPU compute 2-bone IK & SDF Surface Nets mesh generation**, **2-level Virtual Terrain Clipmaps & 32,768-instance GPU Compute Flora**, **V-Buffer, 16K VSM, Brixel GI, ReSTIR DI/GI**, **Jolt Physics v5.3.0**, **Valve Steam Audio v4.8.1 + miniaudio**, and a **pure-Blood multi-agent tactical navigation suite** (A\*, JPS, Lazy Theta\*, QTPFS, 2D EDT, ORCA, HRVO, PIBT, WHCA\*, LaCAM & 3D Space A\*).

> **Compatibility note:** Name coverage does not imply drop-in behavioral or pixel parity with Three.js. Plasma Engine (`three-rattle`) is an independent engine with its own WebGPU/WebGL2 backends, WASM SoA runtime, WebGPU compute subsystems, and native DX12/Vulkan 1.3 RHI.

---

## Head-to-Head Performance

All benchmarks below are **completely application-agnostic**, verify bit-exact or `< 1e-4` parity before timing, and are reproducible from [benchmarks/](benchmarks/) (`npm run bench`).

### 1. Live WebGPU & WebGL2 GPU Head-to-Head (`three.rt` vs Three.js r182)

<div align="center">

![Side-by-side live WebGPU comparison: three.rt vs Three.js r182 on 25,000 PBR instances](docs/media/webgpu-head-to-head.gif)

<sub><b>Live RTX 3070 WebGPU capture</b> — identical 25,000-instance 3D metallic PBR world at 1280×720. Left: <b>three.rt WebGPU</b> (<code>RattleSoaScene</code> + Blood WASM SIMD128 + <code>drawIndexedIndirect</code>). Right: <b>Three.js r182 WebGPU</b> (<code>Frustum</code> + <code>Matrix4.compose</code> + <code>InstancedMesh</code>).</sub>

</div>

Measured solo per engine on **Windows 11 · Intel Core i7-12700KF · NVIDIA GeForce RTX 3070 · Chrome 159 · 1280×720 · DPR 1 · vsync disabled** (`100` frames after `25` warmup frames, `0` console/GPU errors, verified non-black framebuffer output; raw data in [benchmarks/gpu-results.json](benchmarks/gpu-results.json)):

| Scene (`1280×720`, uncapped) | `three.rt` WebGPU | `Three.js r182` WebGPU | WebGPU Delta | `three.rt` WebGL2 | `Three.js r182` WebGL2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **3D Orbital World Cull+Pack (25k inst)** | **590.3 FPS** (`1.4 ms` CPU · `400` 1% low) | 549.8 FPS (`1.7 ms` · `455` 1% low) | **+7% FPS · −18% CPU** | 693.0 FPS (`1.1 ms`) | 997.0 FPS (`0.8 ms`) |
| **3D Orbital World Cull+Pack (50k inst)** | **347.1 FPS** (`2.5 ms` CPU · `303` 1% low) | 255.8 FPS (`3.6 ms` · `204` 1% low) | **+36% FPS · 1.48× 1% low** | **351.1 FPS** (`2.5 ms`) | 187.9 FPS\* (`2.2 ms`) |
| **Dynamic PBR Swarm (5k moving inst)** | **1,081.1 FPS** (`0.7 ms` CPU · `769` 1% low) | 845.3 FPS (`0.9 ms` · `435` 1% low) | **+28% FPS · 1.77× 1% low** | 1,145.5 FPS (`0.6 ms`) | 1,210.7 FPS (`0.6 ms`) |
| **Dynamic PBR Swarm (15k moving inst)** | **453.1 FPS** (`1.9 ms` CPU · `357` 1% low) | 447.0 FPS (`1.9 ms` · `57` 1% low) | **+1% FPS · 6.25× 1% low** | 506.6 FPS (`1.7 ms`) | 599.5 FPS (`1.4 ms`) |
| **Un-instanced Scene Graph (1,000 meshes)** | **1,680.7 FPS** (`0.4 ms` CPU · `1,000` 1% low) | 542.0 FPS (`1.5 ms` · `313` 1% low) | **3.10× FPS · 3.75× lower CPU** | 431.2 FPS (`1.9 ms`) | 982.3 FPS (`0.8 ms`) |
| **Un-instanced Scene Graph (2,500 meshes)** | **801.9 FPS** (`1.0 ms` CPU · `625` 1% low) | 162.5 FPS (`5.6 ms` · `116` 1% low) | **4.93× FPS · 5.60× lower CPU** | 206.2 FPS (`4.5 ms`) | 367.5 FPS (`2.4 ms`) |

<sub>\* Three.js r182 WebGL2 hit a mid-run stall (`1% low = 3.8 FPS`) during the 50k world run; its steady-state median frame time was `2.7 ms` vs `2.8 ms` for `three.rt` WebGL2 (`263` 1% low).</sub>

**Key architectural takeaways:**
- **6-for-6 WebGPU sweep:** `three.rt` WebGPU outperforms Three.js r182 WebGPU across **every** tested instanced and multi-mesh scene — up to **+36% FPS** on 50k instanced worlds and **3.10× to 4.93× FPS** on 1,000–2,500 un-instanced PBR meshes, with **1.48×–6.25× higher 1% low stability** on the heavy workloads.
- **Single-slab uniform uploads + `GPURenderBundle` replay:** `WebGPURenderer` packs object uniforms into one dynamic-offset slab with dirty-word uploads, deduplicates material texture bind groups per frame, caches opaque and shadow `GPURenderBundle`s, runs half-res SSAO with sky early-outs, and uniform-gates PBR/Basic shader paths — hitting **1,680.7 FPS (`0.4 ms` CPU)** on 1,000 individual meshes and **801.9 FPS (`1.0 ms` CPU)** on 2,500 individual meshes (**1.71×–2.18× faster than even Three.js r182 WebGL2**). At full **1920×1080** with PCF shadows, half-res SSAO, HDR bloom, AgX tone mapping, and FXAA across 1,600 animated PBR meshes, hardware GPU timestamps measure **413.3 FPS** (`0.85 ms` CPU · `1.48 ms` GPU).
- **Zero-churn AAA WebGPU compute stack:** `WebGpuLightingCompute` caches all ping-pong bind groups (`0` `createBindGroup` calls/frame steady-state), keeps `ssrView` handle-stable, skips dry/space SSR cleanly, amortizes auto-exposure, and exposes `'ultra' | 'high' | 'balanced' | 'performance'` tiers; `WebGpuVolumetricFog` runs 3D checkerboard temporal froxel injection; `WorldSdfLighting` and `ClusteredForwardSystem` skip redundant dispatches on unchanged scenes — bringing the full 1080p lighting + volumetric + SDF GI + clustered forward stack down to **`0.383 ms` GPU** (1.87× faster than baseline).
- **Where Three.js WebGL2 still leads:** On legacy WebGL2 without WebGPU, Three.js WebGL2 stays ahead on 25k static instances, dynamic swarms, and un-instanced draws (`368` vs `206` FPS on 2,500 draws). When targeting WebGPU — `three.rt`'s primary backend — `three.rt` wins across the board.

---

### 2. Compute & WASM Head-to-Head (`three.rt` vs Rust, AssemblyScript, V8 JS & Three.js r182)

<div align="center">

![Animated head-to-head compute benchmark race across Blood WASM, Rust WASM, AssemblyScript, Rattle WASM, Pure JS, and Three.js r182](docs/media/compute-benchmark-race.gif)

<sub>Measured median wall time (lower is faster; bars scaled by throughput relative to Pure JS) across 9 interleaved round-robin runs in Node.js 22.17 on Core i7-12700KF.</sub>

</div>

Every competitor executes the **exact same deterministic dataset and algorithm** with bit-exact or `< 1e-4` parity asserted prior to timing ([benchmarks/run-compute-bench.mjs](benchmarks/run-compute-bench.mjs), [benchmarks/compute-results.json](benchmarks/compute-results.json)):
- **`three.rt` Blood WASM**: `wasm/threert_blood.wasm` (SIMD128, **0 `unsafe`**, bounds-checked slices, **0 host imports**).
- **Rust WASM SIMD128**: [benchmarks/competitors/rust_kernels.rs](benchmarks/competitors/rust_kernels.rs) (`rustc 1.97.1 --target wasm32-unknown-unknown -C opt-level=3 -C lto=fat -C target-feature=+simd128` using explicit `unsafe` raw-pointer SIMD128 intrinsics).
- **AssemblyScript SIMD128**: [benchmarks/competitors/as_kernels.ts](benchmarks/competitors/as_kernels.ts) (`asc 0.28.20 --optimizeLevel 3 --converge --noAssert --enable simd --runtime stub`, 0 host imports).
- **`three.rt` Rattle WASM**: `wasm/threert_engine.wasm` (`rt2rs` Rust-lowered WASM).
- **Pure JS (V8)**: Zero-allocation typed-array JavaScript in Node.js 22.17 (V8 TurboFan JIT).
- **Three.js r182 CPU**: `three@0.182.0` standard CPU APIs (`Frustum.intersectsSphere`, `Matrix4.multiplyMatrices`, `Skeleton.update`, `DataUtils.toHalfFloat`).
- **Native Rust x86-64**: [benchmarks/competitors/rust_native.rs](benchmarks/competitors/rust_native.rs) (`rustc 1.97.1 -C opt-level=3 -C target-cpu=native` idiomatic safe x86-64 reference).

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
- **Blood WASM beats hand-tuned `unsafe` Rust WASM and AssemblyScript on BC3 decoding (`11.46 ms` vs `13.40 ms` / `12.35 ms`) and stays within `1.14×–1.19×` on culling, radix sort, and SoA particle physics.**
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

## Native Desktop Engine (`native/` — Plasma RHI & Blood Workspace)

When targeting native Windows (`x86_64-pc-windows-msvc`) or Linux (`Vulkan 1.3`), [native/](native/README.md) ships a **100% game-agnostic 14-package Blood + C++/HLSL engine workspace** (keeping `threert_*` package and C-ABI identifiers for stable native linkage).

### Plasma RHI (`threert_rhi`) — DirectX 12 & Vulkan 1.3 Highlights

Built on NVIDIA NVRHI with **18 C++20 modules, 6 zero-dependency core headers, and 49 HLSL Shader Model 6.6 shaders** dual-compiled via DXC (`-WX -O3`) to both DXIL (DirectX 12 Agility SDK + DXR 1.1) and Vulkan 1.3 SPIR-V:

| Subsystem | Native RHI Capabilities |
| --- | --- |
| **65,536-Instance GPU-Driven Pipeline** | Bindless SM 6.6 descriptor heaps (16,384 meshes / textures), `ExecuteIndirect` MDI, GPU TRS pose snapshot interpolation (`interp_instances.hlsl`) for free-running async presentation, GPU-instanced alpha/additive mega-buffers (`alpha_inst.hlsl`), 16,384 GPU VFX, and up to 512 GPU-emitted clustered bolt point lights straight from the VFX buffer |
| **Zero-Hitch DX12 Core & Telemetry** | **64 MiB `ID3D12Heap` Placed Texture Heap Pool** with `O(log N)` address-sorted coalescing (eliminates `CreateCommittedResource` kernel stalls), time-budgeted **`<= 1.0 ms/frame` Deferred Release Graveyard**, **`~7 ns/scope` `rdtsc` exclusive hitch-bucket profiler** (`rhi_hitch.h`), dirty-span ring SSBO updater (`0 B/frame` when idle), and **multi-threaded parallel PSO compilation** (`rhi_pso_parallel.h`) |
| **Multi-Vendor Upscaling & Frame Generation** | Native **NVIDIA DLSS / DLSS-G / Multi-Frame Generation (MFG) / Reflex**, **AMD FSR 3.1/4 Frame Interpolation**, **Intel XeSS / XeSS-FG / XeLL**, TAAU, OptiScaler & MFG-Unlocker interop detection, dynamic HWND/DComp swapchain switching, and **HUD-less color + isolated UI overlay split** (`ui_composite.hlsl`, zero HUD ghosting on generated frames) |
| **GPU Compute World, Material & Rig Generators** | **GPU Compute Mipmap + BC7 Mode 5/6 Auto-Transcoder** (`bc7_encode.hlsl`, 4× VRAM reduction + async fence-polled DirectStorage GDeflate cache readback), **GPU Compute Two-Bone Skeletal IK** (2,048 chains with crater-map height lookup & ankle slope alignment in `skin_pose.hlsl`), **`< 2 ms` GPU Compute SDF + Surface Nets** organic mesh extractor (`sdf_surfacenets.hlsl`, CSG primitives + 3D FBM + automatic 4-bone capsule skin baking), **2-Level GPU Virtual Terrain Clipmap** (`terrain_vt_bake.hlsl`, cutting ~27 splat fetches to 2 coherent bilinear fetches + ground-skirt contact blend), and **`< 0.1 ms` GPU Compute Flora** (`flora_scatter.hlsl`, up to 32,768 GPU-scattered indirect instances) |
| **Lighting, Ray Tracing & Photoreal Surfaces** | Visibility Buffer (V-Buffer), 16K Virtual Shadow Maps (VSM), Clustered Forward+ (4,096 lights + projected battle-scar decals), 2-cascade Brixel GI, ReSTIR DI/GI, DXR 1.1 GPU TLAS build/refit & mega-scale distance pruning (`tlas_build.hlsl`), RT reflections/shadows/pathtracing, DirectStorage 1.4.0 GPU GDeflate streaming, volumetric clouds, 3D galaxy raymarching, depth-refractive water, triplanar organic micro-relief, 3D ray-box interior parallax rooms, and GPU-projected entity HUD + soft contact ground AO plates (`entity_overlay.hlsl`) |

### 14-Package Native Workspace

| Layer | Packages | Highlights |
| --- | --- | --- |
| **Plasma Native RHI** | `threert_rhi`, `threert_wgpu`, `threert_gpu` | Primary DX12 + Vulkan 1.3 NVRHI renderer (`threert_rhi`), typed `wgpu-native` fallback (`threert_wgpu`), and high-level `RhiEngineRenderer` + procedural meshes (`threert_gpu`) |
| **Core Blood Simulation & Navigation** | `threert_math`, `threert_cull`, `threert_scene`, `threert_rig`, `threert_atmosphere`, `threert_nav` | Pure-Blood SIMD math, sphere culling, SoA scene graph, skeletal rigging, Bruneton atmospheres, and a full **multi-agent tactical navigation suite**: A\*, JPS, Lazy Theta\*, **QTPFS adaptive quad-tree with `O(dirty_rect)` incremental crater/obstacle repair**, exact 2D EDT, RVO2 ORCA, **HRVO asymmetric passing**, Social Force, PIBT, **WHCA\* space-time A\***, **LaCAM bottleneck solver**, and 3D kinematic space A\* |
| **Assets, Physics & Audio** | `threert_assets`, `threert_assets_cabi`, `threert_physics`, `threert_audio` | Pure-Blood DDS (BC1–BC5/DX10), TGA, HDR RGBE, GLB, ALO, ALA, TED, TRM, MEG, BPK1, XML codecs + C ABI; **Jolt Physics v5.3.0** multithreaded rigid bodies/craters/ragdolls; **miniaudio + Valve Steam Audio v4.8.1** KEMAR HRTF & raytraced acoustic occlusion |
| **Showcase & Harness** | `threert_app` | Standalone native DX12/Vulkan + `pkg/ui` showcase and automated benchmark/smoke runner |

See [native/README.md](native/README.md) for Windows & Linux build instructions.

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

Launch the included **Heliostat 07** standalone WebGPU/WebGL2 showcase (Node.js 22+, zero build step):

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

### Procedural Atmosphere, Clouds, Stars & Orbital Terrain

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

## Modular Package Architecture (34 JS Subpaths)

Every web/WASM subsystem ships under `three-rattle/*` with strict TypeScript declarations (`.d.ts`) and zero Three.js dependencies.

### Core 3D, Shaders & Portable Crates

| Subpath | Capabilities |
| --- | --- |
| `three-rattle` / `webgpu` / `webgl2` / `scene` | 626 shared exports: 419 r169 core APIs, `WebGPURenderer`, `WebGL2Renderer`, `EffectComposer`, `FrameGraph`, `GPURenderBundle`, `RattleSoaScene`, `RattleRig`, subdivided `IcosahedronGeometry` with spherical UVs, glTF/GLB/OBJ/STL/PLY/HDR/EXR/ALO loaders, Web Audio, WebXR |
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
| `three-rattle/smoke-ns` | `NavierStokesSmokePlume` — real-time 3D incompressible Navier-Stokes smoke (terrestrial buoyancy + zero-G radial helical swirl, MacCormack advection, Fedkiw vorticity confinement, Jacobi Poisson projection) & Beer-Lambert ray-marcher with dynamic point/blast light scattering |
| `three-rattle/meshlet-gpu` | `VgmMeshletEngine`, `buildMeshletClusters` — GPU-driven meshlet cluster cone/frustum culling & DAG screen-space geometric-error LOD |
| `three-rattle/gpu-pmrem` | `GpuHdrProbeSystem` — GPU compute linear-HDR GGX importance-sampled PMREM prefilter & 6-face solid-angle irradiance reducer |
| `three-rattle/gpu-skin-particles` | `GpuSkinBlender` (GPU compute skeletal pose cross-fade & hierarchy skinning) + `GpuComputeParticles` (birth-only compute particle pool) |
| `three-rattle/weather-gpu` | `GPUWeatherField` — GPU-simulated Ornstein-Uhlenbeck turbulent rain/snow/sand/ash field with optional 3D SDF impact respawn & workgroup frustum compaction |
| `three-rattle/spatial-upscale` | `spatialShader` & `spatialFragment` — dual WGSL/GLSL AMD FidelityFX FSR1 EASU/RCAS (MIT) + Lanczos-3 spatial upscaler with HDR SRTM shoulder |

### Photoreal Rendering, Color Science & Procedural FX

| Subpath | Capabilities |
| --- | --- |
| `three-rattle/color-science` | AgX / ACES tone mapping (WGSL/GLSL/CPU parity), micro-PBR detail, and 3D parallax interiors |
| `three-rattle/ibl` | WebGPU procedural sky PMREM (with overcast cloud deck, volcanic glow & lightning flash modulation) & split-sum BRDF LUT generator |
| `three-rattle/lighting` | WebGPU compute GTAO + SSGI, 10-step IGN-jittered sun contact shadows (SSCS), spatial denoise, SSR & auto-exposure |
| `three-rattle/bloom` | `WebGpuBloomCompute` — Karis-weighted Kawase HDR bloom pyramid + optional horizontal anamorphic lens streak |
| `three-rattle/volumetrics` | Froxel volumetric fog with CSM shadow injection, 3D checkerboard temporal amortization, cloud-break god rays, dynamic wake carving & bolt-column glow |
| `three-rattle/space-sky` | Procedural starfields, blackbody color ramps, and diffraction spikes |
| `three-rattle/anim-rig` | Second-order dynamics, C2 pose inertialization, analytic 2-bone IK, walker/suspension/craft kinematics & WebGPU skin compute |
| `three-rattle/energy-fx` | Optical plasma bolts, Mach-diamond ion plumes, Fresnel shield arcs & anamorphic lens streaks (WGSL/GLSL) |
| `three-rattle/nebula-fx` | Volumetric nebulae and planetary atmosphere shaders (WGSL/GLSL) |
| `three-rattle/weather-fx` | Optical motion-smeared rain streaks, dual-ring puddle ripples, coupled storm-front cloud shadows, gust-coupled harmonic foliage wind-bend & porosity-aware wet surface film (WGSL/GLSL) |
| `three-rattle/water-fx` | 5-band wind-spectrum Gerstner slopes, shoreline shoaling & run-up foam, rock-obstacle eddies, Snell's window & floor caustics, polar seasonal cracking ice, Beer-Lambert absorption & expanding blast shockwaves (WGSL/GLSL) |
| `three-rattle/molten-fx` | Domain-warped thermal lava crust tearing, Voronoi fissure heat breathing, AgX blackbody magma ramp, pyroclastic valley ash curtains & wind-driven spreading fire fronts (WGSL/GLSL) |
| `three-rattle/spom-fx` | Horizon-safe Silhouette Parallax Occlusion Mapping (SPOM), directional micro-cavity self-shadowing, zero-bind cliff/masonry facade relief & quality-tier presets (WGSL/GLSL) |

---

## Verification, Trust Boundaries & Reproducibility

- **Automated Node & TypeScript Suite:** **286/286 tests** passing across all core, Blood-native, WebGPU render-bundle, bloom compute, performance, photoreal, optics, and WebGPU compute subsystem suites, `626/626` JS↔TS root export parity across all four main entries, and strict `tsc --noEmit` consumer compilation across all **34 JS subpaths**.
- **Blood WASM Guarantees:** `24/24` Blood unit, randomized property, and `@budget(max_heap_allocs: 0)` verification checks — **zero `unsafe`**, **zero host imports**.
- **Native RHI & Blood Workspace:** All **49 HLSL SM 6.6 shaders** dual-compile cleanly via DXC (`-WX -O3`) to DXIL and Vulkan 1.3 SPIR-V alongside MSVC C++20 (`threert_rhi.lib` + `threert_jolt.lib`), all **14 native Blood packages** pass `blood check`, and automated release hygiene tests verify zero local machine path leaks.
- **Renderer Hardening:** WebGPU `<= 16 MiB` chunked `writeTexture` slicing for large texture arrays, ref-counted WebGL2 GLSL program deduplication with automatic depth-comparison shadow sampler sync, and zero-leak GPU resource disposal verified across all subsystems.
- **Live GPU Coverage & Limits:** Verified on Windows 11 · NVIDIA GeForce RTX 3070 (Chrome 159, Brave 159, Edge 159, Firefox 162 on WebGPU & WebGL2, plus native DX12 & Vulkan 1.3 via `threert_rhi`, `0` console/GPU errors, `0` leaked resources). Safari, macOS/Metal, Linux browsers, mobile GPUs, and AMD/Intel GPUs remain untested.
- **Abstract AnTT Proofs:** [verify-antt/](verify-antt/) contains **22 modules** (`168` admitted declarations, `5,845` kernel-checked items, `98/98` theorem reports with `axioms: none`). These prove abstract `Nat` models only — not compiled WASM bytecode or GPU shaders.

### Build, Test & Benchmark Locally

```sh
npm test              # Full Node test suite (286 tests + release/ABI/hygiene checks)
npm run typecheck     # Strict TypeScript check across all 34 modular JS subpaths
npm run bench         # Reproduce CPU & WASM head-to-head benchmarks
npm run demo          # Launch Heliostat 07 live WebGPU/WebGL2 showcase at http://127.0.0.1:8080/
npm run build:blood   # Rebuild wasm/threert_blood.wasm via Blood in WSL
npm run test:blood    # Run Blood unit, property & zero-alloc budget checks
npm run build:wasm    # Rebuild wasm/threert_engine.wasm via Rust/rt2rs
npm pack --dry-run    # Verify lean npm package contents
```

See [src/ENGINE_WASM_ABI.md](src/ENGINE_WASM_ABI.md), [native/README.md](native/README.md), [types/index.d.ts](types/index.d.ts), and [types/typecheck_consumer.ts](types/typecheck_consumer.ts) for full ABI and typing documentation.

---

## License & Attribution

[MIT](LICENSE). Derived from the MIT-licensed core of [Eugene Hauptmann's `threers` v0.1.4](https://github.com/eugenehp/threers/tree/93657367499209cfab5c48750894cac27f996175). `src/spatial_upscale.mjs` includes an MIT-licensed port of AMD FidelityFX Super Resolution 1 (EASU/RCAS). `native/pkgs/threert_rhi/cpp/shaders/bc7_encode.hlsl` adapts MIT-licensed GPU compute BC7 Mode 5/6 block-encoding algorithms from [Ian Cadle's `synth-6k`](https://github.com/IanCadle/synth-6k). [Anthropic Rattle & AnTT](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56) and [Blood](https://github.com/anomalyco/blood) are external toolchain references, not redistributed here. See [NOTICE](NOTICE).
