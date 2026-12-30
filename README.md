<div align="center">

# three.rt (`3RT`)

**A multi-backend 3D rendering & real-time simulation engine uniting a native DirectX 12 / Vulkan 1.3 RHI (`threert_rhi`), a zero-import Blood & Rattle WASM SIMD128 compute layer, and the `three-rattle` WebGPU & WebGL2 browser runtime.**

[![Package](https://img.shields.io/badge/npm-three--rattle%201.1.0-38f5d7?style=flat-square&labelColor=0d1117)](package.json)
[![License: MIT](https://img.shields.io/badge/license-MIT-58a6ff?style=flat-square&labelColor=0d1117)](LICENSE)
[![Native RHI](https://img.shields.io/badge/native%20RHI-DX12%20%2B%20Vulkan%201.3%20·%20128%20SM6.6%20entries-f97583?style=flat-square&labelColor=0d1117)](native/README.md)
[![Blood WASM: 7/7 vs Rust WASM](https://img.shields.io/badge/Blood%20WASM-7%2F7%20vs%20Rust%20WASM%20·%20102%20exports%20·%200%20unsafe-ff8a4c?style=flat-square&labelColor=0d1117)](benchmarks/compute-results.json)
[![Subpaths](https://img.shields.io/badge/modular%20JS%20subpaths-44%20·%20core%2099.1KB%20gz-a882ff?style=flat-square&labelColor=0d1117)](package.json)
[![Node](https://img.shields.io/badge/node-%3E%3D22-3fb950?style=flat-square&labelColor=0d1117)](package.json)

<br>

[Why three.rt?](#why-threert-3rt) · [Interactive Playground](docs/playground/) · [Native DX12 / Vulkan Benchmarks](#1-native-dx12--vulkan-13-rhi-benchmarks-threert_rhi) · [WebGPU vs Three.js](#2-live-webgpu--webgl2-head-to-head-threert-vs-threejs-r182) · [WASM Compute Race](#3-compute--wasm-head-to-head-threert-vs-rust-assemblyscript-v8--threejs-r182) · [Native Engine](#native-desktop-engine-native--dx12--vulkan-13-rhi--blood-workspace) · [Platform Matrix](#platform-support-matrix) · [Quickstart](#quickstart) · [44 JS Subpaths](#modular-package-architecture-44-js-subpaths)

<br>

<table>
<tr>
<td align="center" width="50%">
<img src="docs/media/native-rhi-dx12.gif" alt="Helios Basin rendered live in Native DirectX 12 by three.rt (3RT) RHI" /><br>
<sub><b>Helios Basin — Native DX12 RHI (<code>threert_rhi</code>)</b><br>Live RTX 3070 capture at <b>3.4 ms GPU (291 FPS)</b>: DXR 1.1 RT water &amp; shadows, live <code>96³</code> GPU SDF sculpted monument, 4 × 4K virtual shadow clipmaps, Brixel GI, 11,220 GPU-scattered 3D flora, volumetric clouds &amp; AgX HDR. Zero external assets.</sub>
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
  App["App / Game / Simulation"] --> Web["three-rattle (44 JS Subpaths · Core 99.1 KB gz)\nUnified HDR/MSAA WebGPU + CSM/OIT/TAAU/GPU-Driven + Physics/Mesh/Audio/Replay"]
  App --> Native["3RT Native Workspace (14 Blood Pkgs + native/c_shared)\nC-ABI + Pure-Blood ECS, Nav, Assets, FRPL Replays"]
  Web --> Wasm["Blood WASM SIMD128 (345.1 KB) + Physics/Mesh/Audio WASM (0 imports · 0 unsafe)\n+ Rattle Core WASM + Pure JS Fallbacks"]
  Native --> RHI["3RT Native RHI (threert_rhi)\nWindows DX12 Agility SDK + DXR 1.1 · Cross-Platform Vulkan 1.3 SPIR-V\n128 Dual-Compiled HLSL SM 6.6 Entry Points"]
  Native --> PhysAud["Jolt Physics v5.3.0\nSteam Audio v4.8.1 + miniaudio Lock-Free SPSC"]
```

1. **Native DX12 & Vulkan 1.3 RHI ([native/](native/README.md) — `threert_rhi` + 14-Package Blood Workspace).**
   A desktop GPU graphics API built on NVIDIA NVRHI with **18 C++20 modules, 6 core headers, and 128 HLSL SM 6.6 entry points** dual-compiled to DXIL (DirectX 12 Agility SDK + DXR 1.1) and Vulkan 1.3 SPIR-V. Ships **SM 6.6 Mesh Shaders + 2-Pass Hi-Z**, **65,536-instance GPU-driven MDI**, **zero-hitch 64 MiB placed texture heaps & `<= 1 ms` deferred graveyard**, **multi-vendor upscaling & native Frame Generation** (DLSS / DLSS-G MFG, FSR 3.1/4 FI, XeSS / XeSS-FG / XeLL, TAAU, Reflex, HUD-less UI split), **GPU Compute BC7 Mode 5/6 auto-transcoding**, **GPU SDF + Surface Nets mesh generation & 2-bone skeletal IK**, **2-level Virtual Terrain Clipmaps + 32K GPU Compute Flora**, **4 × 4K virtual shadow clipmaps, Brixel GI, ReSTIR DI/GI, DirectStorage 1.4.0 GDeflate**, **Jolt Physics v5.3.0**, **Valve Steam Audio v4.8.1**, and a **pure-Blood multi-agent tactical navigation suite** (A\*, JPS, Lazy Theta\*, QTPFS, 2D EDT, ORCA, HRVO, PIBT, WHCA\*, LaCAM & 3D Space A\*).
2. **WebGPU-First Browser Runtime (`three-rattle`) — familiar ergonomics, zero Three.js dependency.**
   Exposes **634 strictly typed exports** across root, `webgpu`, `webgl2`, and `scene` entries (covering **419/419 Three.js r169 core names**), a decoupled slim **`three-rattle/core`** entry (**`99.1 KB` gzip** decimal / `96.8 KiB` for a full minified WebGPU PBR app), unified HDR+MSAA rendering across PBR + TSL `NodeMaterial` + `ShaderMaterial` + lines/sprites, opt-in **Reverse-Z**, direct built-in `WebGPURenderer` pipelines for **4-cascade stabilized CSM + IGN-jittered PCSS** (`three-rattle/csm`), **Weighted Blended OIT** (`three-rattle/oit`), **Motion Vectors (`rg16float` MRT) + Halton TAA / TAAU temporal upscaling** (`three-rattle/taa`), **512-light Clustered Forward+ & 128 projected 3D OBB decals** + indirect GI/SSR directly inside the built-in PBR shader, and a **100% GPU-resident 2-pass Hi-Z `GpuDrivenScene`** (`three-rattle/gpu-driven`) with WebGPU **`subgroups`** compaction (`0 B/frame` steady-state CPU instance upload). Also ships full **Khronos glTF 2.0 PBR extensions** (`KHR_materials_*`, `KHR_texture_transform`, `KHR_lights_punctual`, `KHR_mesh_quantization`, `EXT_meshopt_compression`), pure-Blood WASM-accelerated **2-Bone / FABRIK / Aim IK, masked pose slerp, morph blending, and mirrored-bone cofactor skinning** (`three-rattle/animgraph`), **zero-alloc terrain-conforming decals (`TerrainDecalPool`) & camera-facing 3D ribbons (`RibbonTrail3D`)** (`three-rattle/vfx`), **sparse dirty-pruned `RattleSoaScene` hierarchies** (`17.7×–19.2×` faster sparse transform updates at 5% dirty), transient **`FrameGraph`** target pooling, a drop-in **`three-rattle/inspector`** live profiler HUD, opt-in zero-import Pure-Blood 3D/2D deterministic physics (**`three-rattle/physics`**, Fletch `v0.1.0-beta.18`), **Garland-Heckbert QEM LOD + `EXT_meshopt_compression` + `KTX2 v2` + BC3/BC7 decoding** (**`three-rattle/mesh-tools`**, drop-in `GLTFLoader` `createMeshoptDecoder()`), **5-codec pure-Blood audio mixing, 3D spatialization, adaptive music stems, master/bus DSP & 1024-frame `AudioWorklet` streaming** (**`three-rattle/audio`**), and **deterministic `"FRPL"` v1 binary input replays & RGBA8 golden-frame `imageDiff`** (**`three-rattle/replay`** — `0` bytes added to `core`), across **44 modular JS subpath packages** spanning Hi-Z occlusion culling, 3D World SDF GI, Navier-Stokes smoke, GPU meshlets, Karis-Kawase compute bloom, FSR1/Lanczos upscaling, physical water/ice/molten/SPOM optics, weather FX, 2D grid navigation, and cooperative crowd steering.
3. **Import-Free, Statically Proved Blood & Rattle WASM SIMD128 Compute Layer.**
   Hot CPU loops — frustum culling, sparse dirty-pruned SoA scene-graph traversal, QBVH raycasting, skeletal skinning, IK/pose/morph blending, terrain-conforming decals, 3D ribbons, `"FRPL"` v1 replay codecs & RGBA8 golden-frame `imageDiff`, BC1–BC5 texture decoding, FP16 packing, radix sorting, particle kinematics, PMREM/BRDF LUT generation, 2D/3D pathfinding, and crowd steering — run inside **`wasm/threert_blood.wasm`** (**345.1 KB raw / 123.5 KB gzip · 102 exports · 0 host imports · zero `unsafe`**), alongside standalone opt-in **`wasm/threert_physics.wasm`** (`170` exports, `0` host imports, `0` `unsafe`), **`wasm/threert_mesh.wasm`** (`309.3 KB` raw / `110.8 KB` gzip, `40` exports, `0` host imports, `0` `unsafe`), and **`wasm/threert_audio.wasm`** (`408.0 KB` raw / `151.0 KB` gzip, `85` exports, `0` host imports, `0` `unsafe`), backed by a repeatable `blood profile --prove` gate (`npm run test:prove`) enforcing **380 proved kernels (`110` WASM32 + `32` physics WASM32 + `39` mesh WASM32 + `18` audio WASM32 + `181` native x64 · `8,982` proved / `0` checked · `6,240` loop-proved)**. In [this run](benchmarks/compute-results.json), Blood was faster than both Rust WASM and AssemblyScript on **7/7** shared workloads and Pure JS on **10/10** (`2.13×–9.82×`). The compatibility backend **`wasm/threert_engine.wasm`** has 208 exports and 0 host imports; some APIs also have JS fallbacks.

> **Compatibility note:** Name coverage does not imply drop-in behavioral or pixel parity with Three.js. `three.rt` (`3RT` / `three-rattle`) is an independent engine with its own native DX12/Vulkan 1.3 RHI, WebGPU/WebGL2 backends, WASM SoA runtime, and compute subsystems.

---

## Head-to-Head Performance

The [benchmarks](benchmarks/) use procedural workloads on **Windows 11 · Intel Core i7-12700KF · NVIDIA GeForce RTX 3070 (8 GB)**. Each section describes its own validation and timing method.

### 1. Native DX12 & Vulkan 1.3 RHI Benchmarks (`threert_rhi`)

<div align="center">

![Animated Native DX12 and Vulkan 1.3 RHI RTX 3070 Benchmark Dashboard](docs/media/native-rhi-benchmark.gif)

<sub>Measured on <b>NVIDIA GeForce RTX 3070 (8,018 MB) · DX12 Agility SDK 621 · Shader Model 6.8 · Mesh Shader Tier 10 · DXR 1.1 · Vulkan 1.3 SPIR-V</b>. Raw telemetry in <a href="benchmarks/native-rhi-results.json">benchmarks/native-rhi-results.json</a>; reproduce via <code>benchmarks/native/build-bench.ps1</code> + <code>threert_rhi_bench.exe --bench-json</code>.</sub>

</div>

#### Native GPU-Driven Pipeline, Ray Tracing & GPU Compute Kernels (`threert_rhi_bench.exe`)

| Workload | Resolution | FPS | Wall ms/frame | GPU ms | CPU encode ms | Draws |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DX12 · 25,000 interpolated instances + 256 bolt lights | `1280×720` | **973.904** | 1.027 | 0.558 | 0.250 | 4 |
| DX12 · 65,536 interpolated instances + 256 bolt lights | `1920×1080` | **222.930** | 4.486 | 4.621 | 0.613 | 6 |
| DX12 · 65,536 interpolated instances + 256 bolt lights | `2560×1440` | **162.137** | 6.168 | 6.464 | 0.643 | 6 |
| DX12 · Ultra RT (DXIL) | `2560×1440` | **196.696** | 5.084 | 4.898 | 4.180 | 9 |
| Vulkan 1.3 · Ultra RT (SPIR-V) | `2560×1440` | **154.083** | 6.490 | 6.491 | 0.828 | 11 |
| DX12 · 2-level virtual terrain + 16,384 GPU flora | `2560×1440` | **192.678** | 5.190 | 5.167 | 1.010 | 7 |

**FPS is render throughput**, calculated from unrounded wall time including GPU drain, not display refresh. The instancing runs use a hidden Win32 swapchain, a present to prime the scene, 15 warmup frames and 60 measured free frames. Every frame must advance, draw and interpolate the requested poses. GPU time averages four distinct hardware timestamps (every 15th frame); CPU encode averages all 60. The offscreen RT and terrain runs average 40 frames of wall time, with GPU and CPU columns from one resolved in-batch sample. Samples can exceed the batch mean. Neither path reads back images.

Ultra RT uses 1,024 instances, 64 clustered lights, reflections, shadows, Brixel GI and volumetrics. VSM uses **4 × 4K virtual clipmaps** (32 × 32 pages of 128² per level), not one 16K² shadow map.

| Kernel / operation | Hardware GPU | Wall including readback | CPU recording / submission only |
| --- | ---: | ---: | ---: |
| BC7 Mode 5/6 · 8 × 1024² + mips | — | — | 1.917 ms/texture · 547.059 MPix/s submitted |
| Skinning + 1,024 two-bone IK chains | — | — | 0.136 ms combined |
| Virtual terrain clipmap bake | — | — | 0.617 ms last bake |
| SDF + Surface Nets · 64³ · 7,584 vertices / 15,164 triangles | 0.076 ms | 6.051 ms | — |
| SDF + Surface Nets · 128³ · 31,066 vertices / 62,128 triangles | 0.396 ms | 23.848 ms | — |

SDF timings average five runs per grid. GPU timestamps bracket the three compute passes. Wall time also includes mesh readback, index and triangle checks, closed edge pairing and the upload call. The revised fixture keeps the displaced capsule inside the grid, avoids ambiguous CSG intersections and actually bakes four-bone skin weights. Earlier SDF and instancing results are not comparable.

#### Native Multi-Stage Showcase Suite (`threert_app.exe`, RTX 3070 solo)

| Pipeline Stage (`threert_app.exe`) | Configuration | Measured Throughput | Highlights |
| --- | --- | ---: | --- |
| **SM 6.6 Mesh Shaders + 2-Pass Hi-Z** (`--bench-phase2`) | `2560×1440` · 5,451 entities · 320 bindless tex | **320 FPS** (`3.12 ms`) | **2.03× faster** than VS+Indirect (`158 FPS` / `6.32 ms`); geometry-only `1.84 ms` (**541 FPS**) |
| **4K Multi-Vendor Upscalers** (`--bench-phase3`) | `3840×2160` 4K · 5,451 entities | **144 FPS** Native · **199 FPS** TAAU Perf | TAAU Q **171 FPS** · FSR Perf **172 FPS** · XeSS Perf **143 FPS** · DLSS Perf **138 FPS** |
| **4 × 4K virtual shadow clipmaps + Brixel GI + Volumetrics + 1,024 Lights** (`--bench-phase4`) | `2560×1440` · 5,451 entities · 921K froxels | **277 FPS** Native (`3.59 ms`) | **1.82× faster** than Legacy CSM+128L (`152 FPS`); 407/407 VSM pages cached; TAAU Q **327 FPS** · FSR Q **278 FPS** |
| **DXR 1.1 Ultra RT + DirectStorage 1.4.0 GDeflate** (`--bench-phase5`) | `2560×1440` · RT Reflections & Shadows + 16 streams | **279 FPS** TAAU Q Half-RT (`3.57 ms`) | Full-RT **231 FPS** · FSR Q **242 FPS** · XeSS Q **214 FPS** · DLSS Q **209 FPS** · GDeflate **`113 µs`** peak submit |
| **Jolt Physics v5.3.0 & Steam Audio v4.8.1** (`--bench-phase6`) | 500 rigid bodies, 120 debris, 80 joints · 201 rays | **0.19 ms/step** (`197 µs`) | 8-worker Jolt crater & ragdoll step; Steam Audio KEMAR HRTF acoustic occlusion `100%` clear / `0%` blocked |
| **DX12 Flip-Model / DirectComposition HDR16F** (`--rhi-probe`) | Zero-copy swapchain presentation | **4,807 FPS** / **6,756 FPS** | `0.20 ms` Flip-Model / `0.14 ms` DComp HDR16F present overhead |

---

### 2. Live WebGPU & WebGL2 Head-to-Head (`three.rt` vs Three.js r182)

<div align="center">

![Side-by-side live WebGPU comparison: three.rt vs Three.js r182 on 25,000 PBR instances](docs/media/webgpu-head-to-head.gif)

<sub><b>Live RTX 3070 WebGPU capture</b> — identical 25,000-instance 3D metallic PBR world at 1280×720. Left: <b>three.rt WebGPU</b> (<code>RattleSoaScene</code> + Blood WASM SIMD128 + <code>drawIndexedIndirect</code>). Right: <b>Three.js r182 WebGPU</b> (<code>Frustum</code> + <code>Matrix4.compose</code> + <code>InstancedMesh</code>). The native 25k run uses a different workload and hidden swapchain, so its FPS is not a direct browser comparison.</sub>

</div>

Measured solo per engine on **Windows 11 · Intel Core i7-12700KF · NVIDIA GeForce RTX 3070 · Chrome · 1280×720 · DPR 1 · vsync disabled** (`100` frames after `25` warmup frames, exact identical visible instance counts, `0` console/GPU errors, verified non-black framebuffer output; raw data in [benchmarks/gpu-results.json](benchmarks/gpu-results.json)):

| Scene (`1280×720`, uncapped) | `three.rt` WebGPU | `Three.js r182` WebGPU | WebGPU Delta | `three.rt` WebGL2 | `Three.js r182` WebGL2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **3D Orbital World (25k inst · 11,522 vis)** | **839.6 FPS** (`0.9 ms` CPU · `588` 1% low) | 357.3 FPS (`2.4 ms` · `286` 1% low) | **2.35× FPS · 2.67× lower CPU** | **1,222.5 FPS** (`0.6 ms` · `833` 1% low) | 758.2 FPS\* (`1.0 ms` · `57` 1% low) |
| **3D Orbital World (50k inst · 22,937 vis)** | **534.2 FPS** (`1.5 ms` CPU · `400` 1% low) | 225.0 FPS (`4.0 ms` · `109` 1% low) | **2.37× FPS · 3.68× 1% low** | **525.2 FPS** (`1.5 ms` · `417` 1% low) | 381.1 FPS (`2.2 ms` · `303` 1% low) |
| **Dynamic PBR Swarm (5k · 2,461 vis)** | **831.3 FPS** (`0.8 ms` CPU · `455` 1% low) | 774.6 FPS (`1.0 ms` · `385` 1% low) | **+7% FPS · +18% 1% low** | **1,157.4 FPS** (`0.7 ms` · `667` 1% low) | 929.4 FPS (`0.7 ms` · `417` 1% low) |
| **Dynamic PBR Swarm (15k · 7,350 vis)** | **386.4 FPS** (`2.1 ms` CPU · `270` 1% low) | 363.0 FPS (`2.3 ms` · `58` 1% low) | **+6% FPS · 4.65× 1% low** | 481.2 FPS (`1.8 ms` · `370` 1% low) | **530.5 FPS** (`1.6 ms` · `385` 1% low) |
| **Un-instanced Scene Graph (1,000 meshes)** | **1,234.6 FPS** (`0.5 ms` CPU · `769` 1% low) | 533.6 FPS (`1.6 ms` · `357` 1% low) | **2.31× FPS · 3.20× lower CPU** | 865.8 FPS (`0.8 ms` · `370` 1% low) | **943.4 FPS** (`0.8 ms` · `625` 1% low) |
| **Un-instanced Scene Graph (2,500 meshes)** | **511.8 FPS** (`1.5 ms` CPU · `400` 1% low) | 141.7 FPS (`6.7 ms` · `74` 1% low) | **3.61× FPS · 5.40× 1% low** | 403.1 FPS (`2.2 ms` · `200` 1% low) | **441.9 FPS** (`2.0 ms` · `333` 1% low) |

<sub>\* Three.js r182 WebGL2 hit frame-time spikes (`1% low = 56.5 FPS`) during the 25k world run vs `833.3 FPS` 1% low on `three.rt` WebGL2 and `588.2 FPS` 1% low on `three.rt` WebGPU.</sub>

**Key architectural takeaways:**
- **Clean 6/6 WebGPU sweep over Three.js r182 (average FPS AND 1% lows):** Native **80-byte Blood instance streams** (`0` JS repack, `-16.7%` PCIe upload), cached static SoA transforms (`blood_soa_cull_cached`), single-slab dynamic-offset uniforms, and cached `GPURenderBundle` replay deliver **839.6 FPS (`2.35×`)** on 25k instanced worlds, **534.2 FPS (`2.37×`, `3.68×` 1% low)** on 50k worlds, **1,234.6 FPS (`2.31×`)** on 1,000 meshes, and **511.8 FPS (`3.61×`, `5.40×` 1% low)** on 2,500 meshes.
- **2.3×–3.2× WebGL2 leap:** Eliminating redundant per-draw texture binds (**37,536 → 0**), batching dynamic-offset UBO slab uploads (**2,503 → 2**), skipping unused CPU normal matrices, and reading 80-byte Blood streams directly pushed `three.rt` WebGL2 past Three.js WebGL2 on **25k world (`1,222.5` vs `758.2 FPS`, `1.61×`)**, **50k world (`525.2` vs `381.1 FPS`, `1.38×`)**, and **5k swarm (`1,157.4` vs `929.4 FPS`, `1.25×`)**, while cutting the 2,500-mesh gap from `2.2×` down to `< 9%` (`403.1` vs `441.9 FPS`).
- **Unified HDR+MSAA mixed scenes & frontier WebGPU pipeline (RTX 3070 live verified):** Mixing built-in PBR with TSL `NodeMaterial`, `ShaderMaterial`, sprites, and lines stays in the unified HDR + 4× MSAA + post pipeline, with 1-line opt-in **Reverse-Z**, **4-cascade CSM + PCSS**, **WBOIT**, **Motion Vectors + Halton TAA/TAAU**, **512-light Clustered Forward+ & 128 OBB decals + Indirect GI/SSR**, and **100% GPU-resident 2-pass Hi-Z `GpuDrivenScene`** (`enable subgroups;` with portable fallback). Measured live on RTX 3070 WebGPU (`1280×720`, Reverse-Z, 120 frames, `0` WGSL/validation errors):
  - **100,000 GPU-driven 2-Pass Hi-Z instances** (4× MSAA, `0 B/frame` CPU upload, `4` indirect draws, exact `100,000`-instance Pass-2 disocclusion recovery): **124.52 FPS** (`8.03 ms/frame`)
  - **512 Clustered Forward+ lights + 128 projected 3D OBB decals** (4× MSAA, animated camera): **286.74 FPS** (`3.49 ms/frame`)
  - **Full Combined Stack** (100k GPU-driven 2-Pass Hi-Z + 4-cascade CSM/PCSS + 512 lights + 128 decals + WBOIT + Halton TAAU `0.67×` + Indirect GI/SSR + Compute Bloom w/ streak + SSAO): **97.64 FPS** (`10.24 ms/frame`, `0 B/frame` instance upload)

---

### 3. Compute & WASM Head-to-Head (`three.rt` vs Rust, AssemblyScript, V8 & Three.js r182)

<div align="center">

![Six compute workloads comparing Blood WASM, Rust WASM, AssemblyScript, Rattle WASM, Pure JS, Three.js r182 and Native Rust x64](docs/media/compute-benchmark-race.gif)

<sub>Median wall time over nine rounds on a Core i7-12700KF. Longer bars mean higher throughput within each workload. Native Rust runs in a separate process.</sub>

</div>

The [benchmark harness](benchmarks/run-compute-bench.mjs) uses seeded inputs and records [raw medians and parity checks](benchmarks/compute-results.json). For the first seven workloads it interleaves the available JS/WASM competitors after warmup. Native Rust runs separately, as do the Blood and JS navigation/crowd backends. A dash means no equivalent was timed; the numbers cover the stated batch, not a single operation or a rendered frame.

The harness compares every culling mask byte, all 131,072 matrix floats and all 1,024 skinning floats (absolute error `< 1e-4`), including native outputs. It also checks BC3 pixels, FP16 fixture words, sorted indices and live particle order. For Lazy Theta\* it checks endpoints and line of sight, not identical paths or optimality. EDT matched exactly on this grid; crowd flags and line counts matched exactly and velocities/forces within `1e-4`.

- **`three.rt` Blood WASM**: `wasm/threert_blood.wasm` (Blood `0.0.22` + LLVM `23.1.7`, SIMD128, **0 `unsafe`**, bounds-checked slices, **0 host imports**).
- **Rust WASM SIMD128**: [benchmarks/competitors/rust_kernels.rs](benchmarks/competitors/rust_kernels.rs) (`rustc 1.97.1 --target wasm32-unknown-unknown -C opt-level=3 -C lto=fat -C target-feature=+simd128` using explicit `unsafe` raw-pointer SIMD128 intrinsics).
- **AssemblyScript SIMD128**: [benchmarks/competitors/as_kernels.ts](benchmarks/competitors/as_kernels.ts) (`asc 0.28.20 --optimizeLevel 3 --converge --noAssert --enable simd --runtime stub`, 0 host imports).
- **`three.rt` Rattle WASM**: `wasm/threert_engine.wasm` (`rt2rs` Rust-lowered WASM).
- **Pure JS (V8)**: Typed-array reference kernels and JS navigation/crowd implementations in Node.js 22.17.
- **Three.js r182 CPU**: `three@0.182.0` standard CPU APIs (`Frustum.intersectsSphere`, `Matrix4.multiplyMatrices`, `Skeleton.update`, `DataUtils.toHalfFloat`).
- **Native Rust x86-64**: [benchmarks/competitors/rust_native.rs](benchmarks/competitors/rust_native.rs) (`rustc 1.97.1 -C opt-level=3 -C target-cpu=native` idiomatic safe x86-64 reference).

| Workload (median ms · lower is faster) | Blood WASM | Rust WASM | AssemblyScript | Rattle WASM | Pure JS | Three.js r182 | Native Rust x64 | Blood vs JS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frustum sphere cull (`10k × 400`) | 4.644 | 5.110 | 8.030 | 8.463 | 26.976 | 54.233 | 16.849 | **5.81×** |
| Batched 4×4 multiply (`8,192 × 100`) | 2.791 | 2.848 | 3.851 | 11.054 | 21.940 | 15.230 | 2.492 | **7.86×** |
| 64-bone contiguous skin palette (`×4,000`) | 0.736 | 0.793 | 1.040 | 31.984 | 5.044 | 6.382 | 0.639 | **6.85×** |
| BC3/DXT5 decode (`256² × 80`) | 6.530 | 13.651 | 12.745 | 18.810 | 26.461 | — | 12.413 | **4.05×** |
| Float32 → FP16 (`262,144 × 80`) | 8.021 | 32.002 | 24.530 | — | 78.754 | 58.298 | 7.996 | **9.82×** |
| Radix sort (`100k u32 × 20`) | 10.443 | 13.601 | 15.674 | — | 30.106 | — | 14.327 | **2.88×** |
| SoA particles (`50k × 200`, all alive) | 9.061 | 11.603 | 9.533 | — | 45.289 | — | 33.032 | **5.00×** |
| Lazy Theta\* (`128² maze × 80`) | 23.529 | — | — | — | 50.193 | — | — | **2.13×** |
| Exact 2D EDT (`256² × 20`) | 18.872 | — | — | — | 51.418 | — | — | **2.72×** |
| 64-agent ORCA + social force (`×100`) | 4.553 | — | — | — | 13.521 | — | — | **2.97×** |

**Skinning.** The table times consecutive bones with identity bind transforms: `out[i] = world[i] × inv_bind[i]`. Blood uses `blood_skin_eval_contig`; Rust WASM and AssemblyScript use their contiguous SIMD matrix kernels. The original shuffled map is still timed separately (`diagnostics.skinMapped`): **0.780 ms** in Blood, **0.851** in Rust WASM and **1.180** in AssemblyScript. All 1,024 output floats matched bit for bit across these three backends in both cases.

**Particle compaction diagnostic (50% survival).** The regular test resets ages every step, so every particle survives. With 25,000 of 50,000 lifetimes expired in a seeded shuffle, the same 200 steps took **9.258 ms** in Blood, **30.457** in Rust WASM, **30.159** in AssemblyScript, **87.021** in JS and **64.710** in native Rust. Neither diagnostic counts toward the workload totals.

**Results:** Blood had lower medians on 7/7 shared workloads against Rust WASM, 7/7 against AssemblyScript, 10/10 against JS, 4/4 against Three.js and 4/7 against native Rust. Native Rust led on matrix multiplication, skinning and FP16 (by `0.025 ms`). These are measurements of these kernels on this machine, not language rankings. Blood culling uses SoA (AoS: 6.517 ms). The JS radix baseline is hand-written; `Uint32Array.sort` with a key comparator took 334.529 ms.

To reproduce all columns with Rust's `wasm32-unknown-unknown` target installed (POSIX shell, Node 22; GIF generation additionally needs Pillow and FFmpeg):

```sh
(
  set -e
  deps=$(mktemp -d)
  trap 'rm -rf "$deps"' EXIT
  npm install --prefix "$deps" --no-save --ignore-scripts three@0.182.0 assemblyscript@0.28.20
  THREERT_BENCH_ASC="$deps/node_modules/assemblyscript" THREERT_BENCH_THREE="$deps/node_modules/three" \
    npm run bench -- --out benchmarks/compute-results.json
)
python benchmarks/render-compute-gif.py
```

---

### 4. Binary Footprint & Initialization

| Artifact / Runtime | Raw Size | Gzip Size | Host Imports | Exports | Compile + Init |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`three.rt` Blood WASM (`threert_blood.wasm`)** | **341.8 KB** | **121.6 KB** | **0** | 98 | **0.24 ms** |
| **`three.rt` Mesh/LOD/KTX2 WASM (`threert_mesh.wasm`, opt-in)** | **309.3 KB** | **110.8 KB** | **0** | 40 | — |
| **`three.rt` Audio WASM (`threert_audio.wasm`, opt-in)** | **408.0 KB** | **151.0 KB** | **0** | 85 | — |
| **`three.rt` Physics WASM (`threert_physics.wasm`, opt-in)** | 2,189.0 KB | 649.7 KB | **0** | 170 | — |
| **`three.rt` Rattle WASM (`threert_engine.wasm`)** | 561.2 KB | 189.8 KB | **0** | 208 | 0.45 ms |
| **`three.rt` core PBR bundle (`three-rattle/core`, esbuild min)** | **275.6 KB** | **96.8 KB** (`99.1 KB` dec) | — | 60 | — |
| **`three.rt` root JS** (51 static ES modules, unminified) | 1,257.3 KB | 371.5 KB | — | 630 | — |
| **Three.js r182 WebGL** (`core.min` + `module.min`) | 718.8 KB | 181.3 KB | — | 419+ | — |
| **Three.js r182 WebGPU** (`core.min` + `webgpu.min`) | 973.9 KB | 265.9 KB | — | 419+ | — |

For three.rt, KB = 1,024 bytes. The JS total counts each static import or re-export reachable from `src/threejs_shim.mjs` once, excluding dynamic imports. Gzip sizes use Node `gzipSync` at level 9 per file. Blood WASM is 349,978 bytes raw and 124,525 bytes compressed (97 functions + memory); opt-in Mesh/LOD/KTX2 WASM is 316,694 bytes raw and 113,502 bytes compressed (39 functions + memory); opt-in Audio WASM is 417,802 bytes raw and 154,622 bytes compressed (84 functions + memory). Initialization is the median of five compile-and-instantiate calls in one Node process, excluding I/O; V8 may cache compiled code. This is not a fresh-process cold start.

---

## Native Desktop Engine (`native/` — DX12 / Vulkan 1.3 RHI & Blood Workspace)

For Windows (`x86_64-pc-windows-msvc`; Linux support is experimental and incomplete), [native/](native/README.md) ships a **100% game-agnostic 14-package Blood + C++20/HLSL engine workspace** (`threert_*` packages and C-ABI).

### 3RT Native RHI (`threert_rhi`) — DirectX 12 & Vulkan 1.3 Capabilities

Built on NVIDIA NVRHI with **18 C++20 modules, 6 core headers, and 128 HLSL Shader Model 6.6 entry points** dual-compiled via DXC (`-WX -O3`) to both DXIL (DirectX 12 Agility SDK + DXR 1.1) and Vulkan 1.3 SPIR-V:

| Subsystem | Native RHI Capabilities |
| --- | --- |
| **65,536-Instance GPU-Driven Pipeline** | Bindless SM 6.6 descriptor heaps (16,384 meshes / textures), SM 6.6 Mesh Shaders + 2-Pass Hi-Z, `ExecuteIndirect` MDI, GPU TRS pose snapshot interpolation (`interp_instances.hlsl`) for free-running async presentation, GPU-instanced alpha/additive mega-buffers (`alpha_inst.hlsl`), 16,384 GPU VFX, and up to 512 GPU-emitted clustered bolt point lights straight from the VFX buffer |
| **Zero-Hitch DX12 Core & Telemetry** | **64 MiB `ID3D12Heap` Placed Texture Heap Pool** with `O(log N)` address-sorted coalescing (eliminates `CreateCommittedResource` kernel stalls), time-budgeted **`<= 1.0 ms/frame` Deferred Release Graveyard**, **`~7 ns/scope` `rdtsc` exclusive hitch-bucket profiler** (`rhi_hitch.h`), dirty-span ring SSBO updater (`0 B/frame` when idle), and **multi-threaded parallel PSO compilation** (`rhi_pso_parallel.h`) |
| **Multi-Vendor Upscaling & Frame Generation** | Native **NVIDIA DLSS / DLSS-G / Multi-Frame Generation (MFG) / Reflex**, **AMD FSR 3.1/4 Frame Interpolation**, **Intel XeSS / XeSS-FG / XeLL**, TAAU, OptiScaler & MFG-Unlocker interop detection, dynamic HWND/DComp swapchain switching, and **HUD-less color + isolated UI overlay split** (`ui_composite.hlsl`, zero HUD ghosting on generated frames) |
| **GPU Compute World, Material & Rig Generators** | **GPU Compute Mipmap + BC7 Mode 5/6 Auto-Transcoder** (`bc7_encode.hlsl`, 4× VRAM reduction + async fence-polled DirectStorage GDeflate cache readback), **GPU Compute Two-Bone Skeletal IK** (2,048-chain cap with crater-map height lookup & ankle slope alignment in `skin_pose.hlsl`), **GPU Compute SDF + Surface Nets** organic mesh extractor (`sdf_surfacenets.hlsl`, CSG primitives + 3D FBM + automatic 4-bone capsule skin baking), **2-Level GPU Virtual Terrain Clipmap** (`terrain_vt_bake.hlsl`, cutting ~27 splat fetches to 2 coherent bilinear fetches + ground-skirt contact blend), and **GPU Compute Flora** (`flora_scatter.hlsl`, up to 32,768 GPU-scattered indirect instances, 0 CPU flora) |
| **Lighting, Ray Tracing & Photoreal Surfaces** | Visibility Buffer (V-Buffer), Virtual Shadow Maps (4 × 4K virtual clipmaps), Clustered Forward+ (4,096 lights + projected battle-scar decals), 2-cascade Brixel GI, ReSTIR DI/GI, DXR 1.1 GPU TLAS build/refit & mega-scale distance pruning (`tlas_build.hlsl`), RT reflections/shadows/pathtracing, DirectStorage 1.4.0 GPU GDeflate streaming, volumetric clouds, 3D galaxy raymarching, depth-refractive water, triplanar organic micro-relief, 3D ray-box interior parallax rooms, and GPU-projected entity HUD + soft contact ground AO plates (`entity_overlay.hlsl`) |

### 14-Package Native Workspace

| Layer | Packages | Highlights |
| --- | --- | --- |
| **3RT Native RHI** | `threert_rhi`, `threert_wgpu`, `threert_gpu` | Primary DX12 + Vulkan 1.3 NVRHI renderer (`threert_rhi`), typed `wgpu-native` fallback (`threert_wgpu`), and high-level `RhiEngineRenderer` + procedural meshes (`threert_gpu`) |
| **Core Blood Simulation & Navigation** | `threert_math`, `threert_cull`, `threert_scene`, `threert_rig`, `threert_atmosphere`, `threert_nav` | Pure-Blood SIMD math, sphere culling, sparse dirty-pruned `TransformGraph3D` & `SoaScene`, terrain-conforming decals & camera-facing 3D ribbons, deterministic `"FRPL"` v1 binary replays & RGBA8 golden-frame `image_diff_rgba8`, IK/skeletal rigging, Bruneton atmospheres, and a full **multi-agent tactical navigation suite**: A\*, JPS, Lazy Theta\*, **QTPFS adaptive quad-tree with `O(dirty_rect)` incremental crater/obstacle repair**, exact 2D EDT, RVO2 ORCA, **HRVO asymmetric passing**, Social Force, PIBT, **WHCA\* space-time A\***, **LaCAM bottleneck solver**, and 3D kinematic space A\* |
| **Assets, Physics & Audio** | `threert_assets`, `threert_assets_cabi`, `threert_physics`, `threert_audio` | Pure-Blood DDS (BC1–BC5/DX10), TGA, HDR RGBE, GLB, ALO, ALA, TED, TRM, MEG, BPK1, XML, QEM LOD, meshopt, KTX2 codecs + C ABI; **Jolt Physics v5.3.0** multithreaded rigid bodies/craters/ragdolls (`0.19 ms/step`); **miniaudio lock-free 8,192-frame SPSC pull ring + Windows `IMMNotificationClient` hot-plug recovery + Valve Steam Audio v4.8.1** KEMAR HRTF, raytraced acoustic occlusion, canyon/bridge reverb & Phase 7 Doppler/reflections |
| **Showcase, Shims & Harness** | `threert_app`, `native/c_shared/` | Standalone native DX12/Vulkan + `pkg/ui` showcase, headless Mesa Lavapipe smoke harness ([native/tools/lavapipe_smoke.cpp](native/tools/lavapipe_smoke.cpp)), and canonical cross-platform shim contracts ([native/c_shared/README.md](native/c_shared/README.md)) guarded by `npm run check:shims` |

### Platform Support Matrix

| Platform / Target | Tier | Graphics / Compute Backend | Verification Status (Honest Scope) |
| --- | --- | --- | --- |
| **Web Browsers (Desktop)** | **Tier 1** | WebGPU + WebGL2 + 5 zero-import WASM SIMD128 binaries | Live-verified on Windows 11 · RTX 3070 across Chrome 159, Brave 159, Edge 159, Firefox 162 + Node 22 CI (`ubuntu-latest` + `windows-latest`, `461/461` tests). Safari and mobile browsers untested. |
| **Windows x64 Native** | **Tier 1** | DX12 Agility SDK (DXR 1.1) + Vulkan 1.3 SPIR-V (`threert_rhi`), Jolt v5.3.0, miniaudio SPSC + Steam Audio v4.8.1 | Locally built & verified on RTX 3070 (MSVC C++20, 18 modules, 128 DXIL/SPIR-V shader pairs, `0` NVRHI validation warnings, Blood `0.0.22` tests + `npm run test:prove` / `test:fuzz`). |
| **Linux / SteamOS x64 Native** | **Tier 1 (Headless / CI)** | Vulkan 1.3 SPIR-V (`threert_rhi`, zero Win32/D3D12/vendor SDK deps), Jolt v5.3.0, `native/c_shared/tr_linux_platform.h` | All 18 RHI C++20 modules compiled cleanly with GCC 13 & Clang 18 (`0` warnings, `153/153` `tr_rhi_*` exports), Jolt built, and headless 64×64 compute/draw/readback/scene/bindless/X11 verified on WSL Mesa Lavapipe (`llvmpipe`); automated in [.github/workflows/native-linux-vulkan.yml](.github/workflows/native-linux-vulkan.yml). Wayland presentation and physical Linux/Steam Deck GPU hardware remain untested locally. |
| **macOS (Metal / AppKit)** | **Tier 2 (Experimental Blueprint)** | `native/c_shared/tr_macos_platform.h` shim contract | C11/C23/C++20 header compile-checked only; no Metal RHI backend implemented; untested on Apple Silicon hardware. |
| **Android NDK (Vulkan / AAudio)** | **Tier 2 (Experimental Blueprint)** | `native/c_shared/tr_android_platform.h` shim contract | C11/C23/C++20 header compile-checked only; no Android runtime wiring implemented; untested on Android devices. |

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

**[Getting started](docs/GETTING_STARTED.md)** · **[Vite + TypeScript starter](examples/vite-ts/)** · [Migrating from Three.js r169/r182](docs/THREEJS_MIGRATION.md) · [What AnTT proves](docs/VERIFY_ANTT.md)

The **1.1.0** package is prepared for `npm publish`. To try the checkout now, run the starter with Node 22.12+:

```sh
cd examples/vite-ts
npm install
npm run dev
```

In a separate application, use `npm install ../threert` with a sibling checkout or `npm install three-rattle@1.1.0` once published. [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md) also covers vanilla ESM, Vite's `?url` assets, React cleanup and the three initialization modes.

Launch the included **Heliostat 07** standalone WebGPU/WebGL2 showcase (Node.js 22+, zero build step):

```sh
npm --prefix node_modules/three-rattle run demo
# Or from a source checkout:
npm run demo
```

Open <http://127.0.0.1:8080/> (use `localhost` or HTTPS for WebGPU).

### Blood-Native Single-WASM Boot (Recommended)

Pass `{ required: true, bloodOnly: true }` to `initRattleEngine()` to boot exclusively on `threert_blood.wasm` (**345.1 KB raw / 123.5 KB gzip**, zero `threert_engine.wasm` fetch):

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

For large tables, use `await generateAtmosphereLutsAsync(options)` from `three-rattle/blood` after initialization. It shares the compiled Blood module with a browser worker when possible and runs locally otherwise. Both APIs share a four-entry LUT cache and return fresh owned texture data. Pass `{ cache: false }` to bypass it. The synchronous generators also produce cloud textures, star catalogs and indexed terrain without external assets:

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

## Modular Package Architecture (44 JS Subpaths)

Every web/WASM subsystem ships under `three-rattle/*` with strict TypeScript declarations (`.d.ts`) and zero Three.js dependencies. Try the 4-demo interactive playground in [docs/playground/](docs/playground/).

### Core 3D, Shaders, Tooling & Portable Crates

| Subpath | Capabilities |
| --- | --- |
| `three-rattle` / `webgpu` / `webgl2` / `scene` | 634 shared exports: 419 r169 core APIs, unified HDR/MSAA `WebGPURenderer` (Reverse-Z, `csm`, `oit`, `taa`, `clusteredLighting`, `lightingCompute`, `attachGpuDrivenScene`, `computeBloom`, `addComputeHook`, `attachGpuCuller`), `WebGL2Renderer`, `EffectComposer`, transient-pooled `FrameGraph`, `GPURenderBundle`, sparse dirty-pruned `RattleSoaScene`, `RattleRig`, full Khronos glTF 2.0 PBR (`KHR_materials_*`, `KHR_texture_transform`, `KHR_lights_punctual`, `KHR_mesh_quantization`, `EXT_meshopt_compression`), OBJ/STL/PLY/HDR/EXR/ALO loaders, Web Audio, WebXR |
| `three-rattle/core` | Decoupled slim WebGPU PBR entry (`99.1 KB` gzip decimal / `96.8 KiB` minified app, `18` shipped library modules — zero WebGL2, FBX/SVG/OBJ/STL/PLY, TSL, Audio, or WebXR bloat) |
| `three-rattle/inspector` | Drop-in zero-dep live Scene Inspector & GPU/WASM Profiler HUD (`mountInspector`, `SceneInspector`, `collectInspectorSnapshot`, `collectSceneTree`) with FPS sparkline, live post/tone sliders & scene hierarchy |
| `three-rattle/tsl` | 84 TSL shader graph operators, inputs, and `NodeMaterial` compiling to both WGSL and GLSL |
| `three-rattle/splats` | Binary Gaussian PLY loader, Blood/Rattle depth sorting, and instanced splat clouds |
| `three-rattle/meshlet` | CPU meshlet construction, culling, and screen-space LOD |
| `three-rattle/nav` | 3D navigation meshes, A* + funnel pathfinding, and 3D crowd steering |
| `three-rattle/animgraph` | State machines, 2D blend spaces, tweens, springs, camera rigs, Blood WASM-accelerated Two-Bone, FABRIK & Aim IK, masked pose slerp, morph blending, and mirrored-bone cofactor normal skinning |
| `three-rattle/vfx` | Particle graphs, emitters, CPU/WebGPU compute simulation, plus Blood WASM-accelerated terrain-conforming decals (`TerrainDecalPool`, `buildTerrainDecalsMesh`) and camera-facing 3D ribbons (`RibbonTrail3D`, `buildRibbon3DMesh`) |
| `three-rattle/softbody` | XPBD signed-volume tetrahedral soft-body solver and lattices |
| `three-rattle/physics` | Opt-in deterministic Pure-Blood 3D & 2D physics + collision runtime (`PhysicsWorld3D`, `CollisionWorld3D`, `CharacterState3D`, `Ragdoll3D`, `Cloth3D`, `PhysicsWorld2D`, `CollisionWorld2D`, `CharacterState2D`) via standalone zero-import `threert_physics.wasm` (Fletch `v0.1.0-beta.18`: 12-color SIMD TGS, bullet CCD, anti-ghost `TriMesh`/`Chain2D`, convex hull GJK/EPA, heightfields, joints, sleep islands, `"FPS3"`/`"FPS2"` rollback snapshots — `0` bytes added to `core`) |
| `three-rattle/mesh-tools` | Opt-in Pure-Blood QEM mesh simplification (`simplifyMesh`, `simplifyGeometry`, `generateLodChain`), `EXT_meshopt_compression` (`createMeshoptDecoder()` drop-in for `GLTFLoader`), and `KTX2 v2` (`parseKtx2`, `encodeKtx2`, Zstd, BC3/BC7 RGBA8 fallback) via standalone zero-import `threert_mesh.wasm` (`0` bytes added to `core`) |
| `three-rattle/audio` | Opt-in Pure-Blood 5-codec audio mixer (`WAV`, `FLAC`, `QOA`, streaming `Ogg Vorbis I`, streaming `MP3` + procedural SFX), 32-voice priority stealing, `Sfx`/`Music`/`Ambience` sub-buses, auto-ducking, frame-0 `playMusicSync` adaptive stems & equal-power crossfades, 3D spatialization/Doppler/occlusion, 10 master/bus DSP effects (`Reverb`, `Chorus`, `Delay`, `LowPassQ`, `HighShelf`, `SoftClip`, etc.), and 1024-frame `AudioWorklet` streamer w/ Node fallback via standalone zero-import `threert_audio.wasm` (Fletch `v0.1.0-beta.18` — `0` bytes added to `core`) |
| `three-rattle/replay` | Opt-in deterministic `"FRPL"` v1 binary input replay codec (`InputRecorder`, `InputReplay`, `ReplayFrame`, `encodeReplay`, `decodeReplay`, `tryDecodeReplay`, `replayChecksum64`) + RGBA8 golden-frame `imageDiff` (PSNR dB, max channel delta, mismatch ratio, visual diff RGBA) with Blood WASM acceleration and exact pure-JS fallback (Fletch `v0.1.0-beta.18` — `0` bytes added to `core`) |

### Blood WASM SIMD128 Compute & Asset Addons

| Subpath | Capabilities |
| --- | --- |
| `three-rattle/blood` | `initBloodEngine`, `ensureCompiledBloodModule`, `generateAtmosphereLutsAsync`, `BloodParticleBuffer`, `BloodMatrixBatch`, `bloodScratch`, `float32ToFloat16Fast`, `packTrsMatrices`, `radixSortU32`, `mulMat4Batch`, `stepParticlesSoA` |
| `three-rattle/grid-nav` | `GridNavMap`, Jump Point Search (`findPathJPS`), any-angle `findPathLazyTheta`, exact 2D EDT (`computeDistanceField2D`), supercover LOS |
| `three-rattle/crowd2d` | `Crowd2D`, RVO2 2D ORCA (`stepOrcaBatch`), Helbing Social Force (`stepSocialForceBatch`), fused steering, PIBT cooperative grid unjamming |
| `three-rattle/bpack` | `BpackArchive` & `encodeBpack` — `BPK1` binary asset archive with zero-alloc Blood WASM validation & `O(log N)` FNV-1a-64 lookup |

### WebGPU Compute & Frontier Rendering Subsystems

| Subpath | Capabilities |
| --- | --- |
| `three-rattle/csm` | `CascadedShadowSystem` — 4-cascade texel-snapped stabilized Cascaded Shadow Maps (`2×2` atlas) + IGN-jittered PCSS contact-hardening penumbra, wired directly into `WebGPURenderer` (`CascadedShadowSystem.enable(r, opts)`) |
| `three-rattle/oit` | `WebGpuOitSystem` — Weighted Blended Order-Independent Transparency (`rgba16float` accum + `r8unorm` revealage, forward & reverse-Z read-only depth), wired directly into `WebGPURenderer` (`WebGpuOitSystem.enable(r)`) |
| `three-rattle/taa` | `WebGpuTaaSystem` — per-object motion-vector (`rg16float` MRT) + Halton-jittered Temporal Anti-Aliasing & Temporal Upscaler (TAAU, configurable `renderScale`, YCoCg variance clamp, Catmull-Rom bicubic history, velocity dilation), wired directly into `WebGPURenderer` (`WebGpuTaaSystem.enable(r, opts)`) |
| `three-rattle/gpu-driven` | `GpuDrivenScene` — 100% GPU-resident multi-archetype 2-pass Hi-Z culling & indirect draw compaction (`0 B/frame` steady-state upload, optional WebGPU `subgroups` ballot/prefix-sum with portable fallback), wired via `renderer.attachGpuDrivenScene(gpuScene, archetypes, { hiz })` |
| `three-rattle/gpu-cull` | `GPUCuller` — WebGPU compute frustum + distance-LOD culling & workgroup-compacted `DrawIndexedIndirect` (with WebGPU `subgroups` fast path + portable fallback) |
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

- **Automated Node & TypeScript Suite:** **461/461 tests** passing across all core, Blood-native, Phase 2 IK/animation (`three-rattle/animgraph`), Pure-Blood QEM LOD / `EXT_meshopt_compression` / `KTX2 v2` (`three-rattle/mesh-tools`), Pure-Blood 5-codec audio / DSP / AudioWorklet (`three-rattle/audio`), Pure-Blood terrain decals, 3D ribbons & sparse dirty-pruned `RattleSoaScene` (`three-rattle/vfx`), deterministic `"FRPL"` v1 replays & golden-frame `imageDiff` (`three-rattle/replay`), Pure-Blood 3D/2D physics (`three-rattle/physics`), native RHI ABI/sync (`153/153` `tr_rhi_*` bindings, `5/5` shared Blood pairs, `native/c_shared/` SHA-256 shim guard), WebGPU unified HDR/MSAA & Reverse-Z, Moonshot A (CSM+PCSS, WBOIT, TAA/TAAU, 512-light Clustered Forward+ & decals, 2-pass Hi-Z `GpuDrivenScene` & `subgroups`), glTF 2.0 extension, inspector, slim core, render-bundle, bloom compute, performance, photoreal, optics, and WebGPU compute subsystem suites, exact JS↔TS value-export parity and strict consumer compilation across **48 JS entries** (four main entries with 634 values each, plus 44 modular subpaths). The ABI tests compare all 101 Blood and 207 Rattle function arities with the bundled WASM.
- **Blood WASM & Native Proof, Fuzz & ABI Guarantees (`npm run test:prove`, `npm run test:fuzz`):**
  - Static BIR bounds/overflow elimination verified via `blood profile --prove` across **380 canonical kernels** ([tools/blood-wasm-poc/prove_kernels.txt](tools/blood-wasm-poc/prove_kernels.txt): `110` WASM32 kernels, `3,932` proved / `0` checked; [tools/blood-physics-wasm/prove_kernels.txt](tools/blood-physics-wasm/prove_kernels.txt): `32` physics WASM32 kernels, `211` proved / `0` checked; [tools/blood-mesh-wasm/prove_kernels.txt](tools/blood-mesh-wasm/prove_kernels.txt): `39` mesh WASM32 kernels, `813` proved / `0` checked; [tools/blood-audio-wasm/prove_kernels.txt](tools/blood-audio-wasm/prove_kernels.txt): `18` audio WASM32 kernels, `151` proved / `0` checked; [native/prove_kernels.txt](native/prove_kernels.txt): `181` native x64 kernels, `3,875` proved / `0` checked; **`8,982` proved / `0` checked total**, `6,240` loop-proved, **zero `unsafe`**, **zero host imports**).
  - **86 `std.Tape` shrinking property tests** (`5,504` seeded cases via `npm run test:fuzz` across WASM parsers/IK/anim/VFX/sparse-graph/FRPL-replay kernels, Physics WASM ABI/rollback, Mesh/LOD/Meshopt/KTX2 WASM, 5-codec Audio WASM, and native `threert_assets`/`threert_nav`/`threert_cull`/`threert_math`/`threert_scene`/`threert_rig`), steady-state **`@budget(max_heap_allocs: 0)`** zero-allocation hot-loop gates + **`223/223`** `--guard` checks (including native `threert_audio` SPSC ring, hot-plug recovery & Steam Audio v4.8.1 tests), explicit **`caps: []`** purity locks on pure engine packages, and compile-time **`@derive(abi.C)`** (`93` structs; `85` `abi.Hlsl`, `10` `abi.Wgsl`, `77` verified `rhi_api.h` layouts + `VfxVertex3D`/`ReplayFrame`/`ImageDiffMetrics`/`AcousticsStats`/`RingStats`/`Phase7Stats`).
- **Native RHI, Linux Vulkan 1.3 & Blood Workspace:** All **128 HLSL SM 6.6 entry points** dual-compile cleanly via DXC (`-WX -O3`) to DXIL and Vulkan 1.3 SPIR-V alongside MSVC C++20 on Windows (`threert_rhi.lib` + `threert_jolt.lib`, `0` NVRHI validation warnings) and compile SPIR-V-only with zero Win32/D3D12 dependencies under Linux GCC 13 & Clang 18 (`libthreert_rhi.a` + `libthreert_jolt.a`, headless + X11 smoke verified on WSL Mesa Lavapipe `llvmpipe`, automated in [.github/workflows/native-linux-vulkan.yml](.github/workflows/native-linux-vulkan.yml)). `153/153` typed Blood RHI bindings and `native/c_shared/` shims stay automatically synced (`tests/test_native_abi_sync.mjs`, `npm run check:shims`), all **14 native Blood packages** pass `blood check`, and automated release hygiene tests verify zero local machine path leaks.
- **Renderer Hardening:** WebGPU `<= 16 MiB` chunked `writeTexture` slicing for large texture arrays, ref-counted WebGL2 GLSL program deduplication with automatic depth-comparison shadow sampler sync, and zero-leak GPU resource disposal verified across all subsystems.
- **Live GPU Coverage & Limits:** Verified on Windows 11 · NVIDIA GeForce RTX 3070 (Chrome 159, Brave 159, Edge 159, Firefox 162 on WebGPU & WebGL2, plus native DX12 & Vulkan 1.3 via `threert_rhi`, `0` console/GPU errors, `0` leaked resources) and WSL Ubuntu Mesa Lavapipe (`llvmpipe`, headless Vulkan 1.3 RHI). Safari, macOS/Metal, Wayland presentation, physical Linux/Steam Deck GPUs, Android/mobile GPUs, and AMD/Intel GPUs remain untested.
- **Abstract AnTT Proofs:** See [reproduction steps, trust limits and the 21-module proof map](docs/VERIFY_ANTT.md). [verify-antt/](verify-antt/) contains **22 modules** (`168` admitted declarations, `5,845` kernel-checked items, `98/98` theorem reports with `axioms: none`). These prove abstract `Nat` models only — not compiled WASM bytecode or GPU shaders.

### Build, Test & Benchmark Locally

```sh
npm test              # Full Node test suite, including release/ABI/hygiene checks
npm run typecheck     # Strict TypeScript check across all 44 modular JS subpaths
npm run check:shims   # Verify native/c_shared/ headers & SHA-256 package mirrors
npm run check:sync    # Verify native <-> WASM shared Blood module sync
npm run bench         # Reproduce CPU & WASM head-to-head benchmarks
npm run demo          # Launch Heliostat 07 live WebGPU/WebGL2 showcase at http://127.0.0.1:8080/
npm run build:blood   # Rebuild wasm/threert_blood.wasm via native Blood or Windows/WSL
npm run test:blood    # Run Blood unit, property & zero-alloc budget checks
npm run build:physics # Rebuild standalone wasm/threert_physics.wasm (Fletch v0.1.0-beta.18)
npm run test:physics  # Run Blood physics WASM unit tests
npm run build:mesh    # Rebuild standalone wasm/threert_mesh.wasm (QEM LOD + meshopt + KTX2)
npm run test:mesh     # Run Blood mesh/LOD/meshopt/KTX2 WASM unit, guard & ASan tests
npm run build:audio   # Rebuild standalone wasm/threert_audio.wasm (Fletch 5-codec mixer & DSP)
npm run test:audio    # Run Blood audio WASM unit, property, guard & ASan tests
npm run test:prove    # Verify 0 checked bounds/overflow sites across 380 Blood kernels
npm run test:fuzz     # Run 86 std.Tape shrinking property tests (64 seeds = 5,504 cases)
npm run build:wasm    # Rebuild wasm/threert_engine.wasm via Rust/rt2rs
npm pack --dry-run    # Verify lean npm package contents
```

For a slim production Rattle binary, run `python tools/rt2rs/rt2rs.py --engine --no-tests --out-dir tools/rt2rs/out/slim`. This writes `tools/rt2rs/out/slim/rattle_engine.wasm` without four `test_*` exports (493,238 vs 574,634 bytes here). Pass its deployed URL to `initRattleEngine`. Keep the default `npm run build:wasm` binary for ABI tests and packaging.

```powershell
# Windows: see native/README.md for the separately staged SDK headers and DXC.
.\native\bootstrap-deps.ps1
.\benchmarks\native\build-bench.ps1
Push-Location .\native\out
.\threert_rhi_bench.exe --bench-json ..\..\benchmarks\native-rhi-results.json
Pop-Location
python .\benchmarks\render-native-gif.py
```

See [src/ENGINE_WASM_ABI.md](src/ENGINE_WASM_ABI.md), [native/README.md](native/README.md), [types/index.d.ts](types/index.d.ts), and [types/typecheck_consumer.ts](types/typecheck_consumer.ts) for full ABI and typing documentation.

---

## License & Attribution

[MIT](LICENSE). Derived from the MIT-licensed core of [Eugene Hauptmann's `threers` v0.1.4](https://github.com/eugenehp/threers/tree/93657367499209cfab5c48750894cac27f996175). `src/spatial_upscale.mjs` includes an MIT-licensed port of AMD FidelityFX Super Resolution 1 (EASU/RCAS). `native/pkgs/threert_rhi/cpp/shaders/bc7_encode.hlsl` adapts MIT-licensed GPU compute BC7 Mode 5/6 block-encoding algorithms from [Ian Cadle's `synth-6k`](https://github.com/IanCadle/synth-6k). `tools/blood-physics-wasm/` & `wasm/threert_physics.wasm` and `tools/blood-audio-wasm/` & `wasm/threert_audio.wasm` build on MIT-licensed `caps: []` packages (`fletch_physics3d`, `fletch_physics2d`, `fletch_core`, `fletch_3d`, `fletch_audio`) from [Jonathan Peris's `fletch` `v0.1.0-beta.18`](https://github.com/jonathanperis/fletch), and the pure-Blood IK/animation, QEM LOD, `EXT_meshopt_compression`, `KTX2 v2`, World VFX (terrain decals & 3D ribbons), sparse `TransformGraph3D`, `"FRPL"` v1 binary input replays, `AudioWorklet` stereo ring, canonical `native/c_shared/` shim layout, and native lock-free SPSC ring / Windows `IMMNotificationClient` modules in `native/pkgs/{threert_rig,threert_assets,threert_scene,threert_audio}/`, `native/c_shared/`, `tools/blood-wasm-poc/{ik_anim,vfx_graph,replay}.blood`, `tools/blood-mesh-wasm/`, `tools/sync-shims.mjs`, `src/addon_vfx.mjs`, `src/addon_audio.mjs`, and `src/addon_replay.mjs` cleanly adapt MIT algorithms from Fletch `v0.1.0-beta.18`. [Anthropic Rattle & AnTT](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56) and [Blood](https://github.com/anomalyco/blood) are external toolchain references, not redistributed here. See [NOTICE](NOTICE).
