<div align="center">

# three.rt (`3RT`)

**A multi-backend 3D rendering & real-time simulation engine uniting a native DirectX 12 / Vulkan 1.3 RHI (`threert_rhi`), a zero-import Blood & Rattle WASM SIMD128 compute layer, and the `three-rattle` WebGPU & WebGL2 browser runtime.**

[![Package](https://img.shields.io/badge/npm-three--rattle%201.0.0-38f5d7?style=flat-square&labelColor=0d1117)](package.json)
[![License: MIT](https://img.shields.io/badge/license-MIT-58a6ff?style=flat-square&labelColor=0d1117)](LICENSE)
[![Native RHI](https://img.shields.io/badge/native%20RHI-DX12%20%2B%20Vulkan%201.3%20·%2049%20SM6.6%20shaders-f97583?style=flat-square&labelColor=0d1117)](native/README.md)
[![Blood WASM](https://img.shields.io/badge/Blood%20WASM-295.4%20KB%20·%200%20unsafe%20·%207%2F7%20vs%20Rust-ff8a4c?style=flat-square&labelColor=0d1117)](src/ENGINE_WASM_ABI.md)
[![Subpaths](https://img.shields.io/badge/modular%20JS%20subpaths-34-a882ff?style=flat-square&labelColor=0d1117)](package.json)
[![Node](https://img.shields.io/badge/node-%3E%3D22-3fb950?style=flat-square&labelColor=0d1117)](package.json)

<br>

[Why three.rt?](#why-threert-3rt) · [Native DX12 / Vulkan Benchmarks](#1-native-dx12--vulkan-13-rhi-benchmarks-threert_rhi) · [WebGPU vs Three.js](#2-live-webgpu--webgl2-head-to-head-threert-vs-threejs-r182) · [WASM Compute Race](#3-compute--wasm-head-to-head-threert-vs-rust-assemblyscript-v8--threejs-r182) · [Native Engine](#native-desktop-engine-native--dx12--vulkan-13-rhi--blood-workspace) · [Quickstart](#quickstart) · [34 JS Subpaths](#modular-package-architecture-34-js-subpaths)

<br>

<table>
<tr>
<td align="center" width="50%">
<img src="docs/media/native-rhi-dx12.gif" alt="Helios Basin rendered live in Native DirectX 12 by three.rt (3RT) RHI" /><br>
<sub><b>Helios Basin — Native DX12 RHI (<code>threert_rhi</code>)</b><br>Live RTX 3070 capture at <b>3.4 ms GPU (291 FPS)</b>: DXR 1.1 RT water &amp; shadows, live <code>96³</code> GPU SDF sculpted monument, 16K VSM, Brixel GI, 11,220 GPU-scattered 3D flora, volumetric clouds &amp; AgX HDR. Zero external assets.</sub>
</td>
<td align="center" width="50%">
<img src="docs/media/relay07-webgpu.gif" alt="Heliostat 07 rendered live in WebGPU by three.rt / three-rattle" /><br>
<sub><b>Heliostat 07 — Browser WebGPU (<code>three-rattle</code>)</b><br>Live RTX 3070 WebGPU capture with AgX tone mapping, refractive glass transmission, PCF shadows, half-res SSAO, HDR bloom, rippling twilight ocean &amp; 2,048 Blood WASM SIMD128 indirect shards. Launch with <code>npm run demo</code>.</sub>
</td>
</tr>
</table>

</div>

---

## Why `three.rt` (`3RT`)?

**`three.rt` (`3RT`)** brings native DirectX 12 / Vulkan 1.3 GPU rendering, zero-import WebAssembly SIMD128 compute, and a WebGPU-first browser runtime (`three-rattle` on npm) under one cohesive, MIT-licensed, 100% game-agnostic architecture.

```mermaid
flowchart LR
  App["App / Game / Simulation"] --> Web["three-rattle (34 JS Subpaths)\nWebGPU + WebGL2 + TSL WGSL/GLSL"]
  App --> Native["3RT Native Workspace (14 Blood Pkgs)\nC-ABI + Pure-Blood ECS, Nav, Assets"]
  Web --> Wasm["Blood WASM SIMD128 (295.4 KB · 0 unsafe · 0 imports)\n+ Rattle Core WASM + Pure JS Fallbacks"]
  Native --> RHI["3RT Native RHI (threert_rhi)\nDX12 Agility SDK + DXR 1.1 + Vulkan 1.3 SPIR-V\n49 Dual-Compiled HLSL SM 6.6 Shaders"]
  Native --> PhysAud["Jolt Physics v5.3.0\nSteam Audio v4.8.1 + miniaudio"]
```

1. **Native DX12 & Vulkan 1.3 RHI ([native/](native/README.md) — `threert_rhi` + 14-Package Blood Workspace).**
   A desktop GPU graphics API built on NVIDIA NVRHI with **18 C++20 modules, 6 core headers, and 49 HLSL SM 6.6 shaders** dual-compiled to DXIL (DirectX 12 Agility SDK + DXR 1.1) and Vulkan 1.3 SPIR-V. Ships **SM 6.6 Mesh Shaders + 2-Pass Hi-Z**, **65,536-instance GPU-driven MDI**, **zero-hitch 64 MiB placed texture heaps & `<= 1 ms` deferred graveyard**, **multi-vendor upscaling & native Frame Generation** (DLSS / DLSS-G MFG, FSR 3.1/4 FI, XeSS / XeSS-FG / XeLL, TAAU, Reflex, HUD-less UI split), **GPU Compute BC7 Mode 5/6 auto-transcoding (`960 MPix/s`)**, **sub-millisecond GPU SDF + Surface Nets mesh generation & 2-bone skeletal IK**, **2-level Virtual Terrain Clipmaps + 32K GPU Compute Flora**, **16K VSM, Brixel GI, ReSTIR DI/GI, DirectStorage 1.4.0 GDeflate**, **Jolt Physics v5.3.0**, **Valve Steam Audio v4.8.1**, and a **pure-Blood multi-agent tactical navigation suite** (A\*, JPS, Lazy Theta\*, QTPFS, 2D EDT, ORCA, HRVO, PIBT, WHCA\*, LaCAM & 3D Space A\*).
2. **WebGPU-First Browser Runtime (`three-rattle`) — familiar ergonomics, zero Three.js dependency.**
   Exposes **626 strictly typed exports** across root, `webgpu`, `webgl2`, and `scene` entries (covering **419/419 Three.js r169 core names**), TSL node shaders compiling to both WGSL and GLSL, `FrameGraph`, `GPURenderBundle` replay, dynamic-offset uniform slabs, and **34 modular JS subpath packages** — spanning Clustered Forward+ lighting, Hi-Z occlusion culling, 3D World SDF GI, Navier-Stokes buoyant & zero-G smoke, GPU meshlets, Karis-Kawase compute bloom, FSR1/Lanczos spatial upscaling, physical water/ice/molten/SPOM optics, weather FX, 2D grid navigation, and cooperative crowd steering.
3. **Import-Free Blood & Rattle WASM SIMD128 Compute Layer (Sweeps 7/7 vs `unsafe` Rust WASM).**
   Hot CPU loops — frustum culling, SoA scene-graph traversal, QBVH raycasting, skeletal skinning, BC1–BC5 texture decoding, FP16 packing, radix sorting, particle kinematics, PMREM/BRDF LUT generation, 2D pathfinding, and crowd steering — run inside **`wasm/threert_blood.wasm`** (**295.4 KB raw / 104.9 KB gzip · 83 exports · 0 host imports · zero `unsafe` · 0.39 ms cold init**), beating hand-tuned `unsafe` Rust WASM SIMD128 on **7/7** shared compute kernels (`1.09×–3.84×`) and Pure JS on **10/10** (`1.55×–10.15×`), backed by **`wasm/threert_engine.wasm`** (208 exports, 0 host imports) and automatic pure-JS fallbacks.

> **Compatibility note:** Name coverage does not imply drop-in behavioral or pixel parity with Three.js. `three.rt` (`3RT` / `three-rattle`) is an independent engine with its own native DX12/Vulkan 1.3 RHI, WebGPU/WebGL2 backends, WASM SoA runtime, and compute subsystems.

---

## Head-to-Head Performance

All benchmarks below are **100% procedural & application-agnostic**, run solo on **Windows 11 · Intel Core i7-12700KF · NVIDIA GeForce RTX 3070 (8 GB)**, verify exact/bit-accurate parity before timing, and are fully reproducible from [benchmarks/](benchmarks/).

### 1. Native DX12 & Vulkan 1.3 RHI Benchmarks (`threert_rhi`)

<div align="center">

![Animated Native DX12 and Vulkan 1.3 RHI RTX 3070 Benchmark Dashboard](docs/media/native-rhi-benchmark.gif)

<sub>Measured solo on <b>NVIDIA GeForce RTX 3070 (8,018 MB) · DX12 Agility SDK 621 · Shader Model 6.8 · Mesh Shader Tier 10 · DXR 1.1 · Vulkan 1.3 SPIR-V</b>. Raw telemetry in <a href="benchmarks/native-rhi-results.json">benchmarks/native-rhi-results.json</a>; reproduce via <code>benchmarks/native/build-bench.ps1</code> + <code>threert_rhi_bench.exe --bench-json</code>.</sub>

</div>

#### Native GPU-Driven Pipeline, Ray Tracing & GPU Compute Kernels (`threert_rhi_bench.exe`)

| Workload (`threert_rhi`, RTX 3070 solo) | Resolution / Size | Measured Performance | Hardware GPU / Key Telemetry |
| --- | --- | ---: | --- |
| **WebGPU-Parity 25,000 Instanced (DX12 MDI)** | `1280×720` | **843.2 FPS** (`1.19 ms`) | `0.91 ms` HW GPU · `377 µs` CPU encode · `4` draws (**2.17× vs WebGPU · 2.69× vs Three.js WebGPU**) |
| **2-Level Virtual Terrain Clipmap + 16K GPU Flora** | `2560×1440` | **211.6 FPS** (`4.73 ms`) | VT clipmap bake **`0.50 ms`** · **16,384 GPU-scattered 3D flora** (`0` CPU flora) |
| **65,536 Instanced + 256 GPU Bolt Lights (DX12)** | `1920×1080` | **199.9 FPS** (`5.00 ms`) | `4.45 ms` HW GPU · GPU TRS pose interp · `6` draws |
| **65,536 Instanced + 256 GPU Bolt Lights (DX12)** | `2560×1440` | **150.4 FPS** (`6.65 ms`) | `6.40 ms` HW GPU · `922 µs` CPU encode · `6` draws |
| **1440p Full-Scene Ultra RT — DX12 (DXIL)** | `2560×1440` | **183.4 FPS** (`5.45 ms`) | 1,024 inst · 64 clustered lights · 16K VSM + Brixel GI + Volumetrics + DXR 1.1 RT · `9` draws |
| **1440p Full-Scene Ultra RT — Vulkan 1.3 (SPIR-V)** | `2560×1440` | **160.7 FPS** (`6.22 ms`) | Identical scene over Vulkan 1.3 SPIR-V + VK RayQuery RT · `11` draws (`88%` of DX12 speed) |
| **GPU Compute BC7 Mode 5/6 Auto-Transcoder** | `8 × 1024² + mips` | **959.6 MPix/s** (`1.09 ms/tex`) | **4.0× VRAM reduction** (`36.0 MB` saved) into 64 MiB Placed Texture Heap Pool |
| **GPU Compute Skinning + 1,024 2-Bone IK Chains** | `1,024` rigs / IK | **0.19 ms** (`194 µs`) | `1,024 / 1,024` analytic 2-bone IK chains solved on GPU (`skin_pose.hlsl`) |
| **GPU Compute SDF + Surface Nets (`64³` / `128³`)** | `64³` · `128³` grid | **0.29 ms** · **4.13 ms** GPU | `10,575` verts / `21,066` tris (`64³`) · `43,214` verts / `86,204` tris (`128³`), watertight + 4-bone skin |

#### Native Multi-Stage Showcase Suite (`threert_app.exe`, RTX 3070 solo)

| Pipeline Stage (`threert_app.exe`) | Configuration | Measured Throughput | Highlights |
| --- | --- | ---: | --- |
| **SM 6.6 Mesh Shaders + 2-Pass Hi-Z** (`--bench-phase2`) | `2560×1440` · 5,451 entities · 320 bindless tex | **320 FPS** (`3.12 ms`) | **2.03× faster** than VS+Indirect (`158 FPS` / `6.32 ms`); geometry-only `1.84 ms` (**541 FPS**) |
| **4K Multi-Vendor Upscalers** (`--bench-phase3`) | `3840×2160` 4K · 5,451 entities | **144 FPS** Native · **199 FPS** TAAU Perf | TAAU Q **171 FPS** · FSR Perf **172 FPS** · XeSS Perf **143 FPS** · DLSS Perf **138 FPS** |
| **16K VSM + Brixel GI + Volumetrics + 1,024 Lights** (`--bench-phase4`) | `2560×1440` · 5,451 entities · 921K froxels | **277 FPS** Native (`3.59 ms`) | **1.82× faster** than Legacy CSM+128L (`152 FPS`); 407/407 VSM pages cached; TAAU Q **327 FPS** · FSR Q **278 FPS** |
| **DXR 1.1 Ultra RT + DirectStorage 1.4.0 GDeflate** (`--bench-phase5`) | `2560×1440` · RT Reflections & Shadows + 16 streams | **279 FPS** TAAU Q Half-RT (`3.57 ms`) | Full-RT **231 FPS** · FSR Q **242 FPS** · XeSS Q **214 FPS** · DLSS Q **209 FPS** · GDeflate **`113 µs`** peak submit |
| **Jolt Physics v5.3.0 & Steam Audio v4.8.1** (`--bench-phase6`) | 500 rigid bodies, 120 debris, 80 joints · 201 rays | **0.19 ms/step** (`197 µs`) | 8-worker Jolt crater & ragdoll step; Steam Audio KEMAR HRTF acoustic occlusion `100%` clear / `0%` blocked |
| **DX12 Flip-Model / DirectComposition HDR16F** (`--rhi-probe`) | Zero-copy swapchain presentation | **4,807 FPS** / **6,756 FPS** | `0.20 ms` Flip-Model / `0.14 ms` DComp HDR16F present overhead |

---

### 2. Live WebGPU & WebGL2 Head-to-Head (`three.rt` vs Three.js r182)

<div align="center">

![Side-by-side live WebGPU comparison: three.rt vs Three.js r182 on 25,000 PBR instances](docs/media/webgpu-head-to-head.gif)

<sub><b>Live RTX 3070 WebGPU capture</b> — identical 25,000-instance 3D metallic PBR world at 1280×720. Left: <b>three.rt WebGPU</b> (<code>RattleSoaScene</code> + Blood WASM SIMD128 + <code>drawIndexedIndirect</code>). Right: <b>Three.js r182 WebGPU</b> (<code>Frustum</code> + <code>Matrix4.compose</code> + <code>InstancedMesh</code>). For direct reference, the native <code>three.rt</code> DX12 RHI renders this same 25k 720p scene at <b>843.2 FPS</b> (<b>2.17×</b> faster than WebGPU).</sub>

</div>

Measured solo per engine on **Windows 11 · Intel Core i7-12700KF · NVIDIA GeForce RTX 3070 · Chrome 159 · 1280×720 · DPR 1 · vsync disabled** (`100` frames after `25` warmup frames, `0` console/GPU errors, verified non-black framebuffer output; raw data in [benchmarks/gpu-results.json](benchmarks/gpu-results.json)):

| Scene (`1280×720`, uncapped) | `three.rt` WebGPU | `Three.js r182` WebGPU | WebGPU Delta | `three.rt` WebGL2 | `Three.js r182` WebGL2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **3D Orbital World Cull+Pack (25k inst)** | **389.1 FPS** (`2.0 ms` CPU · `270` 1% low) | 313.2 FPS (`2.8 ms` · `208` 1% low) | **+24% FPS · −29% CPU** | 385.1 FPS (`2.0 ms`) | 584.5 FPS (`1.1 ms`) |
| **3D Orbital World Cull+Pack (50k inst)** | 192.9 FPS (`4.5 ms` CPU · **`159` 1% low**) | **204.7 FPS** (`4.4 ms` · `147` 1% low) | **−6% avg · +8% 1% low** | 199.4 FPS (`4.2 ms` · **`111` 1% low**) | 321.2 FPS\* (`2.3 ms` · `28` 1% low) |
| **Dynamic PBR Swarm (5k moving inst)** | **896.9 FPS** (`0.8 ms` CPU · `625` 1% low) | 644.7 FPS (`1.1 ms` · `370` 1% low) | **+39% FPS · 1.69× 1% low** | 897.7 FPS (`0.7 ms`) | 1,129.9 FPS (`0.6 ms`) |
| **Dynamic PBR Swarm (15k moving inst)** | **421.8 FPS** (`1.9 ms` CPU · `303` 1% low) | 362.5 FPS (`2.3 ms` · `59` 1% low) | **+16% FPS · 5.12× 1% low** | 429.4 FPS (`1.9 ms`) | 470.6 FPS (`1.7 ms`) |
| **Un-instanced Scene Graph (1,000 meshes)** | **1,201.9 FPS** (`0.5 ms` CPU · `714` 1% low) | 262.1 FPS (`3.3 ms` · `213` 1% low) | **4.59× FPS · 6.60× lower CPU** | 430.5 FPS (`1.8 ms`) | 724.1 FPS (`0.9 ms`) |
| **Un-instanced Scene Graph (2,500 meshes)** | **534.5 FPS** (`1.4 ms` CPU · `333` 1% low) | 82.5 FPS (`10.9 ms` · `29` 1% low) | **6.48× FPS · 7.79× lower CPU** | 170.8 FPS (`5.5 ms`) | 380.5 FPS (`2.2 ms`) |

<sub>\* Three.js r182 WebGL2 hit frame-time spikes (`1% low = 28.3 FPS`) during the 50k world run vs `111.1 FPS` 1% low on `three.rt` WebGL2 and `158.7 FPS` 1% low on `three.rt` WebGPU.</sub>

**Key architectural takeaways:**
- **Single-slab uniform uploads + `GPURenderBundle` replay:** `WebGPURenderer` packs object uniforms into one dynamic-offset slab with dirty-word uploads, deduplicates material texture bind groups per frame, caches opaque and shadow `GPURenderBundle`s, runs half-res SSAO with sky early-outs, and uniform-gates PBR/Basic shader paths — hitting **1,201.9 FPS (`0.5 ms` CPU)** on 1,000 individual meshes (**4.59×** Three.js WebGPU, **1.66×** Three.js WebGL2) and **534.5 FPS (`1.4 ms` CPU)** on 2,500 individual meshes (**6.48×** Three.js WebGPU, **1.40×** Three.js WebGL2, **11.6×** higher 1% low).
- **Consistent WebGPU frame pacing:** `three.rt` WebGPU wins **5 of 6** WebGPU scenes in average FPS and **6 of 6** in 1% low frame-time stability (`1.08×` to `11.6×` higher 1% lows across every workload).
- **Zero-churn WebGPU compute stack:** `WebGpuLightingCompute` caches all ping-pong bind groups (`0` `createBindGroup` calls/frame steady-state), keeps `ssrView` handle-stable, skips dry/space SSR cleanly, amortizes auto-exposure, and exposes `'ultra' | 'high' | 'balanced' | 'performance'` tiers; `WebGpuVolumetricFog` runs 3D checkerboard temporal froxel injection; `WorldSdfLighting` and `ClusteredForwardSystem` skip redundant dispatches on unchanged scenes.
- **Where Three.js WebGL2 still leads:** On legacy WebGL2 without WebGPU, Three.js WebGL2 stays ahead on instanced worlds, dynamic swarms, and multi-draw average FPS (`380.5` vs `170.8` FPS on 2,500 draws). On WebGPU — `three.rt`'s primary browser backend — and on native DX12/Vulkan, `three.rt` pulls decisively ahead.

---

### 3. Compute & WASM Head-to-Head (`three.rt` vs Rust, AssemblyScript, V8 & Three.js r182)

<div align="center">

![Animated head-to-head compute benchmark race across Blood WASM, Rust WASM, AssemblyScript, Rattle WASM, Pure JS, and Three.js r182](docs/media/compute-benchmark-race.gif)

<sub>Measured median wall time (lower is faster; bars scaled by throughput relative to Pure JS) across 9 interleaved round-robin runs in Node.js 22.17 on Core i7-12700KF.</sub>

</div>

Every competitor executes the **exact same deterministic dataset and algorithm** with bit-exact or `< 1e-4` parity asserted prior to timing ([benchmarks/run-compute-bench.mjs](benchmarks/run-compute-bench.mjs), [benchmarks/compute-results.json](benchmarks/compute-results.json)):
- **`three.rt` Blood WASM**: `wasm/threert_blood.wasm` (Blood `0.0.22` + LLVM `23.1.7`, SIMD128, **0 `unsafe`**, bounds-checked slices, **0 host imports**).
- **Rust WASM SIMD128**: [benchmarks/competitors/rust_kernels.rs](benchmarks/competitors/rust_kernels.rs) (`rustc 1.97.1 --target wasm32-unknown-unknown -C opt-level=3 -C lto=fat -C target-feature=+simd128` using explicit `unsafe` raw-pointer SIMD128 intrinsics).
- **AssemblyScript SIMD128**: [benchmarks/competitors/as_kernels.ts](benchmarks/competitors/as_kernels.ts) (`asc 0.28.20 --optimizeLevel 3 --converge --noAssert --enable simd --runtime stub`, 0 host imports).
- **`three.rt` Rattle WASM**: `wasm/threert_engine.wasm` (`rt2rs` Rust-lowered WASM).
- **Pure JS (V8)**: Zero-allocation typed-array JavaScript in Node.js 22.17 (V8 TurboFan JIT).
- **Three.js r182 CPU**: `three@0.182.0` standard CPU APIs (`Frustum.intersectsSphere`, `Matrix4.multiplyMatrices`, `Skeleton.update`, `DataUtils.toHalfFloat`).
- **Native Rust x86-64**: [benchmarks/competitors/rust_native.rs](benchmarks/competitors/rust_native.rs) (`rustc 1.97.1 -C opt-level=3 -C target-cpu=native` idiomatic safe x86-64 reference).

| Workload (median ms · lower is faster) | Blood WASM (`0 unsafe`) | Rust WASM (`unsafe` SIMD) | AssemblyScript (`noAssert` SIMD) | Rattle WASM | Pure JS (V8) | Three.js r182 | Native Rust x64 | Blood Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Frustum Sphere Cull** (`10k × 400`) | **4.82 ms** | 6.02 ms | 10.10 ms | 9.93 ms | 31.77 ms | 64.81 ms | 18.10 ms\* | **1.25× Rust · 6.60× JS · 13.46× Three** |
| **Batched 4×4 Matrix Mul** (`8k × 100`) | **3.27 ms** | 3.75 ms | 4.13 ms | 11.98 ms | 25.73 ms | 19.18 ms | 2.53 ms | **1.15× Rust · 7.86× JS · 5.86× Three** |
| **64-Bone Skin Palette** (`×4,000`) | **0.91 ms** | 1.00 ms | 1.28 ms | 34.12 ms | 5.76 ms | 6.90 ms | 0.65 ms | **1.09× Rust · 6.32× JS · 7.57× Three** |
| **BC3/DXT5 Decode** (`256² × 80`) | **7.33 ms** | 17.16 ms | 13.89 ms | 21.27 ms | 28.50 ms | — | 13.28 ms | **2.34× Rust · 3.89× JS · 1.81× Native** |
| **Float32 → FP16 Pack** (`262k × 80`) | **8.93 ms** | 34.26 ms | 28.69 ms | — | 90.61 ms | 80.56 ms | 8.10 ms | **3.84× Rust · 10.15× JS · 9.03× Three** |
| **LSD Radix Sort** (`100k u32 × 20`) | **12.71 ms** | 15.66 ms | 20.15 ms | — | 36.20 ms\*\* | — | 16.35 ms | **1.23× Rust · 2.85× JS · 29.9× `sort()`** |
| **SoA Particle Physics** (`50k × 200`) | **9.87 ms** | 13.38 ms | 10.99 ms | — | 65.83 ms | — | 63.09 ms\* | **1.36× Rust · 6.67× JS · 6.40× Native** |
| **2D Lazy Theta\*** (`128² maze × 80`) | **28.55 ms** | — | — | — | 287.84 ms | — | — | **10.08× JS** |
| **Exact 2D EDT Field** (`256² × 20`) | **33.19 ms** | — | — | — | 54.31 ms | — | — | **1.64× JS** |
| **64-Agent ORCA + Social Force** (`×100`) | **7.10 ms** | — | — | — | 11.02 ms | — | — | **1.55× JS** |

<sub>\* Safe scalar loops in Native Rust x64 did not auto-vectorize across NaN-preserving frustum comparisons or branchy alive-index compaction, whereas Blood, Rust WASM, and AssemblyScript use explicit SIMD128.<br>
\*\* Pure JS `36.20 ms` is a hand-written typed-array LSD radix sort; standard `Uint32Array.prototype.sort()` took <b>379.35 ms</b> (<b>29.9× slower</b> than Blood WASM).</sub>

**Honest takeaways from the compute numbers:**
- **Clean 7/7 sweep over `unsafe` Rust WASM SIMD128 (`1.09×–3.84×`) and `--noAssert` AssemblyScript SIMD128 (`1.11×–3.21×`) — with zero `unsafe`, bounds-checked slices, `@budget(max_heap_allocs: 0)` verification, and zero host imports.** Blood WASM also beats Pure JS on **10/10** workloads (`1.55×` to `10.15×`), beats Three.js r182 CPU on **4/4** (`5.86×` to `13.46×`), and even beats safe Native Rust x64 on **4/7** shared workloads (`1.29×–6.40×`) while landing within `10%` of native x64 on FP16 packing (`8.93 ms` vs `8.10 ms`).
- **Why safe Blood WASM beats hand-tuned `unsafe` Rust WASM here:**
  - **16-wide branchless SIMD128 FP16 packing** (`blood_f32_to_f16`: **3.84×** vs Rust WASM) using pure bit-arithmetic `u32x4` lane-narrowing (`i16x8.narrow_i32x4_s` + `u16x16.store_slice`) instead of scalar per-float conversion.
  - **1× `v128.load` + 4× `v128.store` BC3/DXT5 decoder** (`blood_decode_bc`: **2.34×** vs Rust WASM, **1.81×** vs Native Rust) with pure 32-bit alpha selector unpacking and pre-packed `u32` RGBA palettes.
  - **Hybrid MSD-8 + L1D-local packed-`u64` 3-byte LSD radix sort** (`blood_radix_sort_u32`: **1.23×** vs Rust WASM, **1.29×** vs Native Rust) cutting random L2 gathers from `8×N` to `1×N` with 4× MLP-unrolled packing and a SIMD already-sorted fast path.
  - **Zero-spill SIMD128 matrix/skinning & compact DSB-friendly loops** (`blood_mat4_mul_contig`, `blood_skin_eval_batch`, `blood_cull_spheres_soa`, `blood_particle_step_soa`): immediate per-column stores keep live `v128` locals to 4 (zero XMM spills), single-pass bounds validation eliminates inner-loop checks, closed-frustum detection lowers sphere finiteness to a single `f32x4.le` instruction, and 8-wide branchless LUT swizzle compacts alive particles without branches.
- **Where Native Rust x64 still leads:** On pure FMA-heavy mat4 multiply (`2.53 ms` vs `3.27 ms`) and 64-bone skinning (`0.65 ms` vs `0.91 ms`), native x86-64 AVX2/FMA (`-C target-cpu=native`) keeps a `1.30×–1.40×` edge over 128-bit WASM SIMD.

---

### 4. Binary Footprint & Cold-Start Comparison

| Artifact / Runtime | Raw Size | Gzip Size | Host Imports | Exports | Cold Compile + Init |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`three.rt` Blood WASM (`threert_blood.wasm`)** | **295.4 KB** | **104.9 KB** | **0** | 83 | **0.39 ms** |
| **`three.rt` Rattle WASM (`threert_engine.wasm`)** | 561.2 KB | 189.8 KB | **0** | 208 | 0.95 ms |
| **`three.rt` root JS** (47 static ES modules, unminified) | 1,180.5 KB | 347.4 KB | — | 626 | — |
| **Three.js r182 WebGL** (`core.min` + `module.min`) | 718.8 KB | 181.3 KB | — | 419+ | — |
| **Three.js r182 WebGPU** (`core.min` + `webgpu.min`) | 973.9 KB | 265.9 KB | — | 419+ | — |

For three.rt, KB = 1,024 bytes. The JS total counts each static import or re-export reachable from `src/threejs_shim.mjs` once, excluding dynamic imports. Gzip sizes use Node `gzipSync` at level 9 per file. Blood WASM is 302,520 bytes raw and 107,405 bytes compressed.

---

## Native Desktop Engine (`native/` — DX12 / Vulkan 1.3 RHI & Blood Workspace)

When targeting native Windows (`x86_64-pc-windows-msvc`) or Linux (`Vulkan 1.3`), [native/](native/README.md) ships a **100% game-agnostic 14-package Blood + C++20/HLSL engine workspace** (`threert_*` packages and C-ABI).

### 3RT Native RHI (`threert_rhi`) — DirectX 12 & Vulkan 1.3 Capabilities

Built on NVIDIA NVRHI with **18 C++20 modules, 6 zero-dependency core headers, and 49 HLSL Shader Model 6.6 shaders** dual-compiled via DXC (`-WX -O3`) to both DXIL (DirectX 12 Agility SDK + DXR 1.1) and Vulkan 1.3 SPIR-V:

| Subsystem | Native RHI Capabilities |
| --- | --- |
| **65,536-Instance GPU-Driven Pipeline** | Bindless SM 6.6 descriptor heaps (16,384 meshes / textures), SM 6.6 Mesh Shaders + 2-Pass Hi-Z, `ExecuteIndirect` MDI, GPU TRS pose snapshot interpolation (`interp_instances.hlsl`) for free-running async presentation, GPU-instanced alpha/additive mega-buffers (`alpha_inst.hlsl`), 16,384 GPU VFX, and up to 512 GPU-emitted clustered bolt point lights straight from the VFX buffer |
| **Zero-Hitch DX12 Core & Telemetry** | **64 MiB `ID3D12Heap` Placed Texture Heap Pool** with `O(log N)` address-sorted coalescing (eliminates `CreateCommittedResource` kernel stalls), time-budgeted **`<= 1.0 ms/frame` Deferred Release Graveyard**, **`~7 ns/scope` `rdtsc` exclusive hitch-bucket profiler** (`rhi_hitch.h`), dirty-span ring SSBO updater (`0 B/frame` when idle), and **multi-threaded parallel PSO compilation** (`rhi_pso_parallel.h`) |
| **Multi-Vendor Upscaling & Frame Generation** | Native **NVIDIA DLSS / DLSS-G / Multi-Frame Generation (MFG) / Reflex**, **AMD FSR 3.1/4 Frame Interpolation**, **Intel XeSS / XeSS-FG / XeLL**, TAAU, OptiScaler & MFG-Unlocker interop detection, dynamic HWND/DComp swapchain switching, and **HUD-less color + isolated UI overlay split** (`ui_composite.hlsl`, zero HUD ghosting on generated frames) |
| **GPU Compute World, Material & Rig Generators** | **GPU Compute Mipmap + BC7 Mode 5/6 Auto-Transcoder** (`bc7_encode.hlsl`, **960 MPix/s**, 4× VRAM reduction + async fence-polled DirectStorage GDeflate cache readback), **GPU Compute Two-Bone Skeletal IK** (`0.19 ms` for 1,024 chains; 2,048 cap with crater-map height lookup & ankle slope alignment in `skin_pose.hlsl`), **sub-millisecond GPU Compute SDF + Surface Nets** organic mesh extractor (`sdf_surfacenets.hlsl`, `0.29 ms` at `64³`, CSG primitives + 3D FBM + automatic 4-bone capsule skin baking), **2-Level GPU Virtual Terrain Clipmap** (`terrain_vt_bake.hlsl`, `0.50 ms` bake, cutting ~27 splat fetches to 2 coherent bilinear fetches + ground-skirt contact blend), and **GPU Compute Flora** (`flora_scatter.hlsl`, up to 32,768 GPU-scattered indirect instances, 0 CPU flora) |
| **Lighting, Ray Tracing & Photoreal Surfaces** | Visibility Buffer (V-Buffer), 16K Virtual Shadow Maps (VSM), Clustered Forward+ (4,096 lights + projected battle-scar decals), 2-cascade Brixel GI, ReSTIR DI/GI, DXR 1.1 GPU TLAS build/refit & mega-scale distance pruning (`tlas_build.hlsl`), RT reflections/shadows/pathtracing, DirectStorage 1.4.0 GPU GDeflate streaming, volumetric clouds, 3D galaxy raymarching, depth-refractive water, triplanar organic micro-relief, 3D ray-box interior parallax rooms, and GPU-projected entity HUD + soft contact ground AO plates (`entity_overlay.hlsl`) |

### 14-Package Native Workspace

| Layer | Packages | Highlights |
| --- | --- | --- |
| **3RT Native RHI** | `threert_rhi`, `threert_wgpu`, `threert_gpu` | Primary DX12 + Vulkan 1.3 NVRHI renderer (`threert_rhi`), typed `wgpu-native` fallback (`threert_wgpu`), and high-level `RhiEngineRenderer` + procedural meshes (`threert_gpu`) |
| **Core Blood Simulation & Navigation** | `threert_math`, `threert_cull`, `threert_scene`, `threert_rig`, `threert_atmosphere`, `threert_nav` | Pure-Blood SIMD math, sphere culling, SoA scene graph, skeletal rigging, Bruneton atmospheres, and a full **multi-agent tactical navigation suite**: A\*, JPS, Lazy Theta\*, **QTPFS adaptive quad-tree with `O(dirty_rect)` incremental crater/obstacle repair**, exact 2D EDT, RVO2 ORCA, **HRVO asymmetric passing**, Social Force, PIBT, **WHCA\* space-time A\***, **LaCAM bottleneck solver**, and 3D kinematic space A\* |
| **Assets, Physics & Audio** | `threert_assets`, `threert_assets_cabi`, `threert_physics`, `threert_audio` | Pure-Blood DDS (BC1–BC5/DX10), TGA, HDR RGBE, GLB, ALO, ALA, TED, TRM, MEG, BPK1, XML codecs + C ABI; **Jolt Physics v5.3.0** multithreaded rigid bodies/craters/ragdolls (`0.19 ms/step`); **miniaudio + Valve Steam Audio v4.8.1** KEMAR HRTF & raytraced acoustic occlusion |
| **Showcase & Harness** | `threert_app` | Standalone native DX12/Vulkan + `pkg/ui` showcase and automated benchmark/smoke runner (`--rhi-probe`, `--bench-phase2..6`) |

See [native/README.md](native/README.md) for Windows & Linux build instructions and [benchmarks/native/](benchmarks/native/) to reproduce the native DX12/Vulkan benchmarks and live showcase capture.

---

## Live Blood WASM Navigation & Crowd Steering

<div align="center">

![Live Blood WASM Grid-Nav and Crowd2D visualization](docs/media/blood-nav-crowd.gif)

<sub>Left: <b><code>three-rattle/grid-nav</code></b> computing an exact 2D Euclidean Distance Transform heatmap alongside live Jump Point Search (orange) vs. any-angle Lazy Theta* (cyan) at <b>0.30 ms/pair</b> (<b>10.08×</b> faster than JS). Right: <b><code>three-rattle/crowd2d</code></b> running fused 2D RVO2 ORCA + Helbing Social Force around a moving hazard at <b>0.10 ms/step</b>.</sub>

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

> **Version note:** Blood WASM and the new subpaths shown below are on `main`, staged for **1.1.0**. The **1.0.0** release on npm predates them. To try these examples now, install from a local checkout of `main`.

```sh
npm install three-rattle       # Published 1.0.0
# Or, from your app, with a sibling checkout of main:
npm install ../threert
```

Launch the included **Heliostat 07** standalone WebGPU/WebGL2 showcase (Node.js 22+, zero build step):

```sh
npm --prefix node_modules/three-rattle run demo
# Or from a source checkout:
npm run demo
```

Open <http://127.0.0.1:8080/> (use `localhost` or HTTPS for WebGPU).

### Blood-Native Single-WASM Boot (Recommended)

Pass `{ required: true, bloodOnly: true }` to `initRattleEngine()` to boot exclusively on `threert_blood.wasm` (**295.4 KB**, zero `threert_engine.wasm` fetch):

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

### Indirect Instancing (`RattleSoaScene` + `drawIndexedIndirect`)

```ts
import {
  BoxGeometry, InstancedMesh, MeshStandardMaterial, Frustum, Matrix4,
  PerspectiveCamera, RattleSoaScene, initRattleEngine,
} from 'three-rattle';

await initRattleEngine(undefined, { required: true, bloodOnly: true });
const soa = new RattleSoaScene({ capacity: 25000 });
const geo = new BoxGeometry(0.8, 0.8, 0.8);
if (!geo.index) throw new Error('drawIndexedIndirect requires indexed geometry');
soa.setMeshes([{ indexCount: geo.index.count, firstIndex: 0, baseVertex: 0 }]);

const inst = new InstancedMesh(geo, new MeshStandardMaterial({ roughness: 0.3, metalness: 0.8 }), 25000);
const id = soa.spawn({ meshId: 0, materialId: 0, radius: 0.7 });
soa.setTransform(id, 0, 0, 0);
const camera = new PerspectiveCamera(50, 16 / 9, 0.1, 200);
camera.position.z = 6;

// Per frame: update the camera, cull instances and emit indexed draw commands.
camera.updateMatrixWorld();
const frustum = new Frustum().setFromProjectionMatrix(
  new Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse), camera.depthClip,
);
const visible = soa.updateAndCull(frustum);
soa.bindIndirectMesh(inst); // feeds pass.drawIndexedIndirect() on WebGPU & drawElementsInstanced() on WebGL2
```

### Compile-Once `WebAssembly.Module` Worker Sharing

Build these as two separate ES modules. On the main thread, pass your module worker to `initWorker`:

```ts
import { ensureCompiledBloodModule } from 'three-rattle/blood';

export async function initWorker(worker: Worker) {
  const bloodModule = await ensureCompiledBloodModule();
  if (bloodModule) worker.postMessage({ type: 'init', bloodModule });
}
// Example: await initWorker(new Worker(new URL('./blood-worker.js', import.meta.url), { type: 'module' }));
```

In `blood-worker.js`, instantiate the shared module without another fetch:

```js
import { initBloodEngine } from 'three-rattle/blood';
self.onmessage = async ({ data }) => {
  if (data.type === 'init' && data.bloodModule) await initBloodEngine(data.bloodModule, { required: true });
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

- **Automated Node & TypeScript Suite:** **313/313 tests** passing across all core, Blood-native, WebGPU render-bundle, bloom compute, performance, photoreal, optics, and WebGPU compute subsystem suites, exact JS↔TS value-export parity and strict consumer compilation across **38 JS entries** (four main entries with 626 values each, plus 34 modular subpaths). The ABI tests compare all 82 Blood and 207 Rattle function arities with the bundled WASM.
- **Blood WASM Guarantees:** `26/26` Blood unit, randomized property, and `@budget(max_heap_allocs: 0)` verification checks — **zero `unsafe`**, **zero host imports**.
- **Native RHI & Blood Workspace:** All **49 HLSL SM 6.6 shaders** dual-compile cleanly via DXC (`-WX -O3`) to DXIL and Vulkan 1.3 SPIR-V alongside MSVC C++20 (`threert_rhi.lib` + `threert_jolt.lib`, `0` NVRHI validation warnings), all **14 native Blood packages** pass `blood check`, and automated release hygiene tests verify zero local machine path leaks.
- **Renderer Hardening:** WebGPU `<= 16 MiB` chunked `writeTexture` slicing for large texture arrays, ref-counted WebGL2 GLSL program deduplication with automatic depth-comparison shadow sampler sync, and zero-leak GPU resource disposal verified across all subsystems.
- **Live GPU Coverage & Limits:** Verified on Windows 11 · NVIDIA GeForce RTX 3070 (Chrome 159, Brave 159, Edge 159, Firefox 162 on WebGPU & WebGL2, plus native DX12 & Vulkan 1.3 via `threert_rhi`, `0` console/GPU errors, `0` leaked resources). Safari, macOS/Metal, Linux browsers, mobile GPUs, and AMD/Intel GPUs remain untested.
- **Abstract AnTT Proofs:** [verify-antt/](verify-antt/) contains **22 modules** (`168` admitted declarations, `5,845` kernel-checked items, `98/98` theorem reports with `axioms: none`). These prove abstract `Nat` models only — not compiled WASM bytecode or GPU shaders.

### Build, Test & Benchmark Locally

```sh
npm test              # Full Node test suite, including release/ABI/hygiene checks
npm run typecheck     # Strict TypeScript check across all 34 modular JS subpaths
npm run bench         # Reproduce CPU & WASM head-to-head benchmarks
npm run demo          # Launch Heliostat 07 live WebGPU/WebGL2 showcase at http://127.0.0.1:8080/
npm run build:blood   # Rebuild wasm/threert_blood.wasm via native Blood or Windows/WSL
npm run test:blood    # Run Blood unit, property & zero-alloc budget checks
npm run build:wasm    # Rebuild wasm/threert_engine.wasm via Rust/rt2rs
npm pack --dry-run    # Verify lean npm package contents
```

```powershell
# Reproduce Native DX12 / Vulkan 1.3 RHI benchmarks & live showcase capture on Windows
.\native\build-rhi.ps1
.\benchmarks\native\build-bench.ps1
Push-Location .\native\out
.\threert_rhi_bench.exe --bench-json ..\..\benchmarks\native-rhi-results.json
Pop-Location
python .\benchmarks\render-native-gif.py
```

See [src/ENGINE_WASM_ABI.md](src/ENGINE_WASM_ABI.md), [native/README.md](native/README.md), [types/index.d.ts](types/index.d.ts), and [types/typecheck_consumer.ts](types/typecheck_consumer.ts) for full ABI and typing documentation.

---

## License & Attribution

[MIT](LICENSE). Derived from the MIT-licensed core of [Eugene Hauptmann's `threers` v0.1.4](https://github.com/eugenehp/threers/tree/93657367499209cfab5c48750894cac27f996175). `src/spatial_upscale.mjs` includes an MIT-licensed port of AMD FidelityFX Super Resolution 1 (EASU/RCAS). `native/pkgs/threert_rhi/cpp/shaders/bc7_encode.hlsl` adapts MIT-licensed GPU compute BC7 Mode 5/6 block-encoding algorithms from [Ian Cadle's `synth-6k`](https://github.com/IanCadle/synth-6k). [Anthropic Rattle & AnTT](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56) and [Blood](https://github.com/anomalyco/blood) are external toolchain references, not redistributed here. See [NOTICE](NOTICE).
