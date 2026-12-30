# Changelog

All notable changes to `three.rt` (`3RT` / `three-rattle`) are documented here, following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [1.1.0] - 2026-12-30

### Added

- **Frontier WebGPU Rendering Stack — CSM + PCSS, WBOIT, Motion Vectors + TAA/TAAU, Built-In Clustered PBR & 2-Pass Hi-Z `GpuDrivenScene`:**
  - Added **`three-rattle/csm`** (`src/webgpu_csm.mjs`, `types/webgpu_csm.d.ts`) — 4-cascade texel-snapped stabilized Cascaded Shadow Maps (`2×2` atlas) with IGN-jittered PCSS soft shadows (`CascadedShadowSystem.enable(renderer, opts)`).
  - Added **`three-rattle/oit`** (`src/webgpu_oit.mjs`, `types/webgpu_oit.d.ts`) — Weighted Blended Order-Independent Transparency (`rgba16float` accumulation + `r8unorm` revealage, forward & reverse-Z read-only depth, `WebGpuOitSystem.enable(renderer)`).
  - Added **`three-rattle/taa`** (`src/webgpu_taa.mjs`, `types/webgpu_taa.d.ts`) — per-object motion-vector (`rg16float` MRT) + Halton-jittered Temporal Anti-Aliasing & Temporal Upscaler (TAAU, configurable `renderScale`, YCoCg variance clamp, Catmull-Rom bicubic history, velocity dilation, `WebGpuTaaSystem.enable(renderer, opts)`).
  - Added **`three-rattle/gpu-driven`** (`src/webgpu_gpu_driven.mjs`, `types/webgpu_gpu_driven.d.ts`) and upgraded `three-rattle/gpu-cull` (`src/webgpu_cull.mjs`) — 100% GPU-resident multi-archetype 2-pass Hi-Z occlusion culling + indirect draw compaction (`0 B/frame` steady-state upload, optional WebGPU `enable subgroups;` ballot/prefix-sum with portable fallback), integrated via `renderer.attachGpuDrivenScene(gpuScene, archetypes, { hiz })`.
  - Deeply integrated CSM, 512-light Clustered Forward+ + 128 projected 3D OBB decals (`@group(3)` with `0` additional sampled textures, strictly `<= 16` textures / `<= 8` storage buffers / `<= 16` samplers), post-opaque Indirect GI/SSR (`WebGpuLightingCompute`), WBOIT, and TAA/TAAU directly into `WebGPURenderer` (`src/webgpu_forward_pbr.mjs`, `src/webgpu_offscreen.mjs`) while trimming `three-rattle/core` to **99.1 KB gzip** (`96.8 KiB` / `282,166 B` minified, `18` library modules).
  - Live-verified on RTX 3070 WebGPU (`1280×720`, forward & reverse-Z, `0` WGSL/validation/uncaptured errors): **124.52 FPS** for 100,000 GPU-driven 2-Pass Hi-Z instances (`0 B/frame` upload, exact `100,000` disocclusion recovery), **286.74 FPS** for 512 Clustered Forward+ lights + 128 OBB decals, and **97.64 FPS** with the full combined stack active (100k GPU-driven + CSM/PCSS + 512 lights + 128 decals + WBOIT + TAAU `0.67×` + GI/SSR + Compute Bloom + SSAO).
- **Unified HDR/MSAA WebGPU Pipeline, Reverse-Z, Transient `FrameGraph` & 1-Line Compute Wiring:**
  - Eliminated the `_requiresDirect` HDR/MSAA cliff on both WebGPU and WebGL2: mixed scenes combining built-in PBR with TSL `NodeMaterial`, `ShaderMaterial`, sprites, points, and lines now render inside the unified HDR + 4× MSAA + post-processing pipeline.
  - Added opt-in **Reverse-Z** (`new WebGPURenderer({ reversedDepthBuffer: true })`), transient `FrameGraph` target pooling (`declareTarget` / `getTarget` / `inputs` / `outputs` / `dispose`), `computeBloom: true` (`WebGpuBloomCompute` integration), shared-encoder `addComputeHook` / `removeComputeHook`, and `attachGpuCuller` GPU-driven indirect culling bridge.
- **Full Khronos glTF 2.0 PBR Extension Parity (Web & Native Blood):**
  - Completed `KHR_materials_unlit`, `ior`, `specular`, `clearcoat`, `sheen`, `transmission`, `volume`, `iridescence`, `anisotropy`, `emissive_strength`, `dispersion`, `KHR_texture_transform` (with `updateMatrix()`), `KHR_lights_punctual`, `KHR_mesh_quantization` (normalized & unnormalized), and `EXT_meshopt_compression` (`setMeshoptDecoder`) in `GLTFLoaderV2` (`src/three_extras.mjs`), plus `GlbMaterial` + `parse_glb_materials()` in `native/pkgs/threert_assets/glb.blood`.
- **Decoupled Slim Core (`three-rattle/core`), Live Inspector (`three-rattle/inspector`) & Interactive Playground (`docs/playground/`):**
  - Added `three-rattle/core` (`src/core_entry.mjs`, `types/core.d.ts`) — decoupled WebGPU PBR entry bundling to **99.7 KB gzip** (`18` library modules, zero WebGL2/JSM/TSL/Audio/XR bloat).
  - Added `three-rattle/inspector` (`src/addon_inspector.mjs`, `types/inspector.d.ts`) — zero-dep drop-in live Scene Tree, Post/Tone sliders & GPU/WASM Profiler HUD (`mountInspector`, `SceneInspector`).
  - Added 4-demo zero-build interactive browser playground (`docs/playground/`) + GitHub Pages deployment workflow (`.github/workflows/pages.yml`), live-verified on WebGPU, WebGL2, and JS fallback.
- **Blood WASM Contiguous Skinning (`blood_skin_eval_contig` — 7/7 Clean Sweep vs `unsafe` Rust WASM) & Live RTX 3070 GPU Re-Benchmark:**
  - Added zero-`unsafe` `blood_skin_eval_contig` (`0.775 ms` vs `0.849 ms` Rust WASM) and sped up mapped skinning (`0.984 → 0.821 ms` vs `0.881 ms` Rust WASM), reclaiming **7/7** wins over `unsafe` Rust WASM and **7/7** over AssemblyScript (`312.5 KB` raw / `111.1 KB` gzip, `88` exports, `31/31` Blood tests).
  - Refreshed solo RTX 3070 Chrome WebGPU/WebGL2 head-to-head benchmarks (`benchmarks/gpu-results.json`): `three.rt` WebGPU swept Three.js r182 WebGPU **6/6** in average FPS and 1% lows (**839.6 FPS** 25k `2.35×`, **534.2 FPS** 50k `2.37×`, **1,234.6 FPS** 1k meshes `2.31×`, **511.8 FPS** 2.5k meshes `3.61×`), while `three.rt` WebGL2 hit **1,222.5 FPS** (`1.61×` Three.js WebGL2) on 25k world and **525.2 FPS** (`1.38×`) on 50k world.

### Changed

- Validate packed atmosphere dimensions before allocation and cache the four most recently used parameter sets per engine. Returned texture data stays caller-owned; `cache: false` bypasses the cache. The new `three-rattle/blood` helper `generateAtmosphereLutsAsync` shares a compiled module with a browser worker when available.
- Reuse packed Blood soft-body topology and splat sort scratch across frames and WASM memory growth. Call `SplatSorter.dispose()` to release its workspace and `SoftBodyLattice.markTopologyDirty()` after in-place rest or connectivity edits.
- Corrected native Rust input ordering and removed unchecked compaction writes. The compute benchmark compares full culling masks, matrices, palettes and alive indices and reports 50% survival separately from its ten workloads. See [results](benchmarks/compute-results.json) for this build.
- Added a source-only [Vite + TypeScript starter](examples/vite-ts/), [getting started](docs/GETTING_STARTED.md), [Three.js migration](docs/THREEJS_MIGRATION.md) and [AnTT verification](docs/VERIFY_ANTT.md) guides. Only the standalone demo ships in the npm package.
- Added `rt2rs.py --engine --no-tests` for production builds without four self-test exports. Default builds retain the full ABI.

- **WebGL2, WebGPU, TSL & Blood WASM Performance Overhaul (Sprint 3):**
  - **WebGL2 state-storm elimination (`src/three_rattle_webgl2.impl.mjs`, `src/renderer_common.mjs`):** Cached bound GL texture units, VAOs, and cullFace state (cutting **37,536 → 0** redundant `activeTexture`/`bindTexture` calls and **2,502 → 0** redundant `cullFace` calls per steady-state 2,500-mesh frame), batched dynamic-offset UBO slab uploads (**2,503 → 2** `bufferSubData` calls/frame), skipped unused CPU `modelViewMatrix`/`normalMatrix` calculations for fixed GL draws, and gated GLSL map fetches before sampling.
  - **True zero-copy 80-byte Blood instance streams & GPU polish (`src/scene.impl.mjs`, `src/three_rattle_webgpu.impl.mjs`, `src/webgl_stream.mjs`, `src/three_tsl.mjs`):** Added native 80-byte instance stride support alongside 96-byte on both WebGPU and WebGL2 (eliminating JS 80→96-byte expansion and 16.7% PCIe upload overhead), fixed `InstancedMesh.dispose()` buffer ownership leaks, lazily allocated half-res bloom textures only when bloom is enabled, cached TSL scene lights once per frame (**600 → 1** scene walk for 100 boxes), and fixed double-scaled radius & color compaction parity in `benchmarks/gpu-bench-page.html`.
  - **Blood WASM spatial, scene & workspace acceleration (`wasm/threert_blood.wasm`, `tools/blood-wasm-poc/`, `src/rattle_runtime.mjs`, `src/blood_runtime.mjs`):** Added `blood_soa_cull_cached` static-transform split + linear `O(visible + meshes)` histogram indirect bucketing, real 4-wide SIMD128 Blood QBVH (`blood_qbvh_build`, `blood_qbvh_raycast_batch`, `blood_qbvh_query_box` — 25k rays against 25k entities in `6.43 ms`), persistent zero-copy resident workspaces (`BloodParticleBuffer` `0.056 ms` / 50k particles, `BloodMatrixBatch` `0.073 ms` / 10k mat4s), row-major vertical-propagation EDT (`1.13 ms` per `256²`), and deterministic uniform-grid Crowd2D broad-phase (`0.72 ms` for 1,024 agents, exact parity through 4,099 agents; **328/328** Node tests + **30/30** Blood tests).

### Fixed

- **Native Reproducibility, Verified RTX 3070 Benchmarks & Workspace Sync (Sprints 2 & 4B):**
  - Published the exact NVRHI patch series (`native/patches/nvrhi-648f745.patch`), pinned source/SDK manifest (`native/deps.json`), and clean-checkout dependency bootstrapper (`native/bootstrap-deps.ps1`); fixed `native/build-rhi.ps1` and `benchmarks/native/build-bench.ps1` stale-binary skipping; updated `.gitignore` for Linux static libraries and `native/README.md` with honest experimental Linux status.
  - Fixed `benchmarks/native/rhi_bench.cpp` so the 25k/65k instancing workloads run 60 verified advancing hidden-HWND swapchain frames with active pose interpolation, 256 bolt lights, and 4 fresh hardware timestamps (re-verified RTX 3070: **973.9 FPS** 25k 720p / `0.558 ms` GPU, **222.9 FPS** 65k 1080p, **162.1 FPS** 65k 1440p, **196.7 FPS** DX12 Ultra RT, **154.1 FPS** Vulkan 1.3 Ultra RT, **0.076 ms / 0.396 ms** hardware GPU SDF `64³`/`128³` with closed-edge + 4-bone skin validation) and refreshed `docs/media/native-rhi-benchmark.gif` + `README.md`.
  - Fixed Jolt `PhysicsSystem::Update()` error propagation (`jolt_shim.cpp`), Steam Audio acoustic mesh index bounds validation (`audio_shim.c`), `threert_scene` 16,384-bucket consistency (`scene.blood`), and `threert_gpu` explicit `open_with_backend_strict()` / `actual_backend()` reporting (`gpu.blood`); added automated `rhi_api.h` → `rhi.blood` binding checker (`native/tools/gen-rhi-bindings.mjs`) and native↔WASM shared-Blood drift verifier (`tools/check-blood-sync.mjs`).
- **Runtime, Parity, TypeScript, Bundler & CI Hardening (Sprint 1):**
  - Fixed `GpuHdrProbeSystem` (`filterHdrAtlas` / `measureHdrFaces` renderer hookup), `webgpu_programmable.mjs` compute error cleanup (`uDirty` `ReferenceError` & `inSubmission` reset), WebGPU optional `indirect-first-instance` feature gating, `WebGPURenderer.compileAsync` forwarding, `Float16Array` readback fallback, `LOD` 1-frame-late update, grouped transparent sorting, active `viewport`/`scissor` application, and `GPUCuller` `camera.depthClip` frustum extraction.
  - Eliminated `"sideEffects": false` bundler regressions (`AnimationClip.parse`, `Texture.Source`, `MaterialLoader.MaterialRegistry`, `CubeCamera`) with zero static import cycles (`src/render_resources.mjs`), verified with isolated single-symbol `esbuild` bundles.
  - Fixed strict `bloodOnly: true` / `mode: 'blood' | 'auto' | 'compat'` initialization (never fetches `threert_engine.wasm` on Blood failure), bit-exact `float32ToFloat16Fast` Blood↔JS parity, JS Lazy Theta\* min-heap & lazy LOS repair, JS `stepFused` Crowd2D parity, Blood `RattleSoaScene` arbitrary `parent > child` ordering & despawn no-ghost-hit AABB rejection, Blood `RattleRig` omitted inverse-bind matrix inversion, `RattleMatrixBatch` / `RattleSphereCuller` `memory.grow` safety, and `SoftBodyLattice` backend-switch cleanup.
  - Fixed all **15 broken subpath `.d.ts` mappings** (added dedicated declarations for `tsl`, `splats`, `meshlet`, `nav`, `animgraph`, `vfx`, `softbody`, `color-science`, `ibl`, `lighting`, `volumetrics`, `space-sky`, `anim-rig`, `energy-fx`, `nebula-fx`) and all **18 Blood WASM ABI arity signatures** in `types/index.d.ts`, backed by automated `38/38` JS subpath & `82/82` Blood + `207/207` Rattle WASM arity checks (`313/313` Node tests + `26/26` Blood tests).
  - Slimmed npm runtime package `files` by **36.8%** unpacked (`4.74 MB → 2.99 MB`, `252 → 123` files), added cross-platform `tools/blood-wasm-poc/run-blood.mjs`, fixed `.github/workflows/ci.yml` (`626` exports, dynamic tarball, all 38 subpaths, `esbuild` tree-shaking & Windows+Ubuntu matrix), and fixed Quickstart/ABI documentation defects.

### Added

- **Blood WASM SIMD128 overhaul (`wasm/threert_blood.wasm`, `tools/blood-wasm-poc/`):**
  - The release binary is **309.9 KB raw / 110.7 KB gzip**, with **86 function exports + `memory`** and **0 host imports**. The refreshed benchmark recorded lower Blood medians on 6/7 shared kernels vs Rust WASM, 7/7 vs AssemblyScript, 10/10 vs Pure JS, 4/4 vs Three.js r182 and 4/7 vs safe native Rust x64.
  - Added contiguous `blood_mat4_mul_contig` export (wired into `mulMat4Batch` in `src/blood_runtime.mjs` and typed in `types/index.d.ts`) and immediate-per-column-store SIMD128 `mat4_batch.blood` & `skin.blood` kernels (4 live `v128` locals, zero XMM register spills, single-pass bounds validation).
  - Upgraded `particles.blood` with 16-wide branchless SIMD128 `blood_f32_to_f16` and 8-wide branchless LUT-swizzle `blood_particle_step_soa`.
  - Upgraded `bc_decode.blood` with specialized `decode_bc3_into` / `decode_bc1_into` using `1× v128.load`, 32-bit alpha selector unpacking, pre-packed `u32` RGBA palettes, and `4× v128.store` per 4×4 block.
  - Upgraded `frame_prep.blood` with a hybrid MSD-8 + L1D-local packed-`u64` 3-byte LSD radix sort with 4× MLP-unrolled gather and SIMD already-sorted fast path.
  - Upgraded `cull.blood` with compact 4-wide zero-bounds-check frustum culling, closed-frustum detection lowering finiteness to a single `f32x4.le` instruction, and exact fallback for degenerate open frusta.
  - Updated `tools/blood-wasm-poc/build-wsl.ps1` to prefer native Windows `blood.exe` + LLVM `wasm-ld` with automatic WSL fallback, and regenerated `benchmarks/compute-results.json` & `docs/media/compute-benchmark-race.gif`.
- **Unified `three.rt` (`3RT`) Brand & Reproducible Native DX12 / Vulkan 1.3 Benchmark + Showcase Suite (`benchmarks/native/`, `benchmarks/render-native-gif.py`):**
  - Unified the web (`three-rattle`) and native DX12 / Vulkan 1.3 desktop runtime under the single **`three.rt` (`3RT`)** identity (retaining `three-rattle` on npm and `threert_*` native packages/ABI).
  - Added `benchmarks/native/rhi_bench.cpp` & `benchmarks/native/build-bench.ps1` exercising Phases 1–24 of `threert_rhi` (DX12 vs Vulkan 1.3 1440p Ultra RT, 65,536-instance GPU-driven MDI + 256 GPU bolt lights, 25,000-instance 720p WebGPU-parity benchmark, GPU Compute BC7 Mode 5/6 throughput, GPU Compute SDF + Surface Nets `64³`/`128³`, GPU Compute Skinning + 1,024 2-bone IK chains, 2-level Virtual Terrain Clipmap + 16K GPU Compute Flora, and the 100% procedural **Helios Basin** DX12 showcase capture).
  - Added `docs/media/native-rhi-dx12.gif` and `docs/media/native-rhi-benchmark.gif`, and refreshed all live RTX 3070 WebGPU/WebGL2, Blood WASM compute benchmarks, and README GIFs.
  - Enabled NVRHI automatic state tracking on `Phase23_GpuFloraCB` (`native/pkgs/threert_rhi/cpp/rhi_flora_gpu.cpp`) for zero-warning validated DX12/Vulkan execution.
- **Native 3RT RHI Phases 14–24 (`native/pkgs/threert_rhi` — 18 C++20 modules, 6 headers, 49 dual-compiled HLSL SM 6.6 DXIL/SPIR-V shaders):**
  - **65,536-Instance Mega-Scale & Async Free-Running Presentation:** Lifted capacities to `65,536` instances / pose snapshots, `16,384` GPU VFX, `16,384` scene + `4,096` host-owned analytic SDF vector UI primitives (`TR_RHI_UI_PRIM_SPARKLINE_COL`), added GPU TRS pose snapshot interpolation (`interp_instances.hlsl`), GPU-instanced transparent/additive mega-buffer passes (`alpha_inst.hlsl`), GPU TLAS instance builder/refit with mega-scale distance pruning (`tlas_build.hlsl`), and GPU-emitted clustered bolt point lights (`TR_RHI_FEAT_GPU_BOLT_LIGHTS`, up to 512 lights).
  - **Zero-Hitch DX12 Core & Persistent GPU Entity Overlay SSBO:** Added a 64 MiB `ID3D12Heap` Placed Texture Heap Pool with `O(log N)` coalescing and `<= 1.0 ms/frame` Deferred Release Graveyard (`rhi_placed_heap.h`), `~7 ns/scope` `rdtsc` exclusive hitch-bucket profiler (`rhi_hitch.h`), dirty-span ring SSBO updater (`rhi_update_list.h`), multi-threaded parallel PSO initialization (`rhi_pso_parallel.h`), and GPU-projected entity HUD + soft contact ground AO plates (`entity_overlay.hlsl`, `16,384` entities).
  - **Native Multi-Vendor Frame Generation & HUD-Less UI Split:** Added native **DLSS-G / Multi-Frame Generation (MFG)**, **AMD FSR 3.1/4 Frame Interpolation**, **Intel XeSS-FG & XeLL** low-latency markers, **NVIDIA Reflex**, OptiScaler / MFG-Unlocker interop detection, dynamic HWND/DComp swapchain switching, and separate HUD-less color + isolated UI overlay compositing (`ui_composite.hlsl`, zero HUD ghosting).
  - **GPU Compute BC7 Auto-Transcoder (`rhi_bc7.cpp`, `bc7_encode.hlsl`):** Added SM 6.6 GPU compute mipmap generation + BC7 Mode 6 (4D PCA + 1-step LS refinement + 4 p-bit search) & Mode 5 channel-rotation auto-encoding (adapted from IanCadle/synth-6k, MIT) into Placed Texture Heap Pool bindless slots (4× VRAM reduction) with async fence-polled DirectStorage GDeflate readback.
  - **GPU Compute 2-Bone Skeletal IK & GPU SDF Surface Nets (`rhi_skin_gpu.cpp`, `skin_pose.hlsl`, `rhi_sdf.cpp`, `sdf_surfacenets.hlsl`):** Added 2,048-chain GPU analytic 2-bone skeletal IK with live crater displacement lookup and ankle slope alignment, `< 2 ms` 3-pass GPU compute SDF + Surface Nets organic mesh extraction with automatic 4-bone capsule skin-weight baking, and triplanar world-scale organic micro-relief shading.
  - **2-Level GPU Virtual Terrain Clipmap, Depth-Refractive Water, GPU Compute Flora & Photoreal Surface Detail (`rhi_terrain_vt.cpp`, `terrain_vt_bake.hlsl`, `rhi_flora_gpu.cpp`, `flora_scatter.hlsl`, `pbr_shading.hlsli`):** Added camera-centered 2-level Virtual Terrain Clipmap surface cache (`512u` near + `2560u` wide) with ground-skirt contact blending, `< 0.1 ms` GPU Compute procedural flora/clutter scatter (up to 32,768 indirect instances), true depth-refractive water, 3D ray-box interior parallax rooms, beveled hull plating micro-detail, and weather-reactive surface response.
- **Pure-Blood Multi-Agent Tactical Navigation & Adaptive Quad-Tree Solvers (`native/pkgs/threert_nav`):** Ported `hrvo_avoidance.blood` (HRVO asymmetric passing), `whca_coop.blood` (WHCA\* windowed space-time A\*), `lacam_solver.blood` (LaCAM multi-step bottleneck solver), and `qtpfs.blood` (adaptive quad-tree pathfinding with `O(dirty_rect)` incremental crater/obstacle repair and selective route invalidation) with full Blood unit tests. Added `@overflow(wrap)` hardening across `threert_assets` (`ala_ted.blood`, `alo.blood`, `glb.blood`, `meg.blood`).
- **New & Upgraded WebGPU / WGSL+GLSL Shader Subpaths (34 JS Subpaths Total):**
  - Added **`three-rattle/molten-fx`** (`src/webgpu_molten_fx.mjs`, `types/webgpu_molten_fx.d.ts`) — domain-warped thermal lava crust tearing, Voronoi fissure breathing, AgX blackbody magma, pyroclastic valley ash curtains, and wind-driven spreading fire fronts.
  - Added **`three-rattle/spom-fx`** (`src/webgpu_spom_fx.mjs`, `types/webgpu_spom_fx.d.ts`) — horizon-safe Silhouette Parallax Occlusion Mapping (SPOM), directional micro-cavity self-shadowing, zero-bind facade relief, and quality-tier presets.
  - Upgraded **`three-rattle/water-fx`** (`src/webgpu_water_fx.mjs`, `types/webgpu_water_fx.d.ts`) with 5-band wind-spectrum Gerstner slopes, shoreline shoaling & run-up foam, rock-obstacle eddies, Snell's window & floor caustics, and polar seasonal cracking ice.
  - Upgraded **`three-rattle/weather-fx`** (`src/webgpu_weather_fx.mjs`, `types/webgpu_weather_fx.d.ts`) with coupled moving storm-front cloud shadow projection, gust-coupled harmonic foliage wind-bend displacement, and porosity-aware wet surface film response.
  - Upgraded **`three-rattle/smoke-ns`** (`src/webgpu_smoke_ns.mjs`, `types/webgpu_smoke_ns.d.ts`) with zero-G radial helical swirling mode (`abs(buoyancy) < 0.1`) and dynamic point/blast light volumetric scattering (`blastLight`).
  - Upgraded `IcosahedronGeometry` fallback (`src/fallback_geometry.mjs`) with multi-level midpoint subdivision (`detail` 0–5) and spherical UV coordinates.
- **Native DX12 / Vulkan 1.3 Workspace (`native/`):** Added the 14-package game-agnostic native Blood + C++20/HLSL workspace (`native/`): `threert_rhi` (NVIDIA NVRHI DirectX 12 Agility SDK + Vulkan 1.3 SPIR-V, DXR 1.1, ReSTIR DI/GI, Brixel GI, V-Buffer, VSM, GPU meshlets with `.trmesh` cache, GPU skinning + BLAS refit, DLSS/FSR/XeSS/TAAU/Reflex, DirectStorage 1.4.0 GPU GDeflate streaming), `threert_physics` (Jolt Physics v5.3.0), `threert_audio` (miniaudio + Valve Steam Audio v4.8.1 KEMAR HRTF & raytraced occlusion), `threert_wgpu`, `threert_assets`, `threert_assets_cabi`, `threert_atmosphere`, `threert_math`, `threert_cull`, `threert_scene`, `threert_rig`, `threert_nav`, `threert_gpu`, and `threert_app`.
- **Karis-Weighted Kawase Compute Bloom Subpath (`three-rattle/bloom`):** Added `WebGpuBloomCompute` (`src/webgpu_bloom_compute.mjs`, `types/webgpu_bloom_compute.d.ts`, `tests/test_bloom_compute.mjs`) with optional horizontal anamorphic streak pass and zero-leak disposal.
- **Weather-Aware Sky PMREM & Enhanced Froxel Volumetrics:** Added overcast cloud-deck modulation, sun-disk attenuation, volcanic horizon glow, and directional lightning flash to `WebGpuIblSystem` (`src/webgpu_ibl.mjs`); added dynamic wake carving (`wakes`), cloud-break god rays (`cloudCover`), thermal horizon glow (`volcanicGlow`), and localized strike columns (`boltColumn`) to `WebGpuVolumetricFog` (`src/webgpu_volumetrics.mjs`).
- **Space Sky Shader Portability Fix (`src/webgpu_space_sky.mjs`):** Replaced reversed `smoothstep(hi, lo, dist)` calls in GLSL and WGSL `rtDeepStarLayer` with spec-defined `1.0 - smoothstep(lo, hi, dist)`.

- **Blood-Native WASM SIMD128 Primary Backend (`wasm/threert_blood.wasm`):** 86 zero-`unsafe`, zero-import functions (309.9 KB including exported memory metadata) with `bloodOnly: true` single-WASM boot covering `RattleSoaScene` + QBVH raycast/box query, `RattleRig`, `RattleSphereCuller`, `RattleMatrixBatch`, `RattleFramePrep`, `RattleSpatialQuery`, `PMREMGenerator` + BRDF LUT, `RGBELoader`, `Easing` + Oklab `ColorRamp`, Bruneton atmosphere LUTs, 3D cloud volumes, stars, curved terrain, `SplatSorter`, `SoftBodyLattice` XPBD, `NavMesh`/`NavCrowd`, and BC1–BC5 decompression.
- **Compile-Once `WebAssembly.Module` Worker Sharing:** `initBloodEngine()` caches the compiled `WebAssembly.Module` (`getCompiledBloodModule()` / `ensureCompiledBloodModule()`) and coalesces concurrent startup calls so Web Workers instantiate with zero redundant HTTP fetches.
- **New Modular Blood-Accelerated Addon Subpaths:**
  - `three-rattle/blood` (`src/blood_runtime.mjs`, `types/blood.d.ts`) — Blood runtime helpers, worker module sharing, SIMD128 `float32ToFloat16Fast`, and `packTrsMatrices`.
  - `three-rattle/grid-nav` (`src/addon_grid_nav.mjs`, `types/grid_nav.d.ts`) — `GridNavMap`, Jump Point Search (`findPathJPS`), any-angle `findPathLazyTheta`, exact Felzenszwalb-Huttenlocher 2D EDT (`computeDistanceField2D`), and supercover line-of-sight.
  - `three-rattle/crowd2d` (`src/addon_crowd2d.mjs`, `types/crowd2d.d.ts`) — `Crowd2D`, RVO2 2D ORCA (`stepOrcaBatch`), Helbing Social Force (`stepSocialForceBatch`), fused single-pass crowd steering (`stepFusedCrowdBatch`), and PIBT cooperative grid unjamming (`stepPibtBatch`).
  - `three-rattle/bpack` (`src/addon_bpack.mjs`, `types/bpack.d.ts`) — `BpackArchive` & `encodeBpack` (`BPK1` binary asset packs with zero-alloc Blood WASM validation and `O(log N)` FNV-1a-64 lookup).
- **WebGPU Photoreal, Compute & Modern Rendering Subsystems:**
  - `three-rattle/color-science`, `ibl`, `lighting` (with 10-step IGN-jittered SSCS contact shadows), `volumetrics`, `space-sky`, `anim-rig`, `energy-fx`, `nebula-fx`, `weather-fx`, and `water-fx`.
  - Newly added AAA WebGPU compute & shader subpaths: `three-rattle/gpu-cull` (`GPUCuller`), `three-rattle/hiz` (`HiZOcclusionSystem`), `three-rattle/clustered-lighting` (`ClusteredForwardSystem` 512 lights + 128 OBB decals), `three-rattle/world-sdf` (`WorldSdfLighting` + 3D SDF AO/GI/crater CSG), `three-rattle/smoke-ns` (`NavierStokesSmokePlume`), `three-rattle/meshlet-gpu` (`VgmMeshletEngine`), `three-rattle/gpu-pmrem` (`GpuHdrProbeSystem`), `three-rattle/gpu-skin-particles` (`GpuSkinBlender` + `GpuComputeParticles`), `three-rattle/weather-gpu` (`GPUWeatherField`), and `three-rattle/spatial-upscale` (WGSL/GLSL FSR1 EASU/RCAS + Lanczos-3).
  - Renderer upgrades: `GPURenderBundle` replay (both programmable and built-in PBR opaque/shadow passes), dynamic-offset packed object uniform slab with dirty-word upload, per-frame material texture bind-group sharing, half-res SSAO with sky early-out, uniform-gated PBR/Basic WGSL fast paths, native `normalMap.repeat` / `Texture.offset` UV scrolling, opt-in zero-alloc 6-plane `frustumCulling`, persistent writeBuffer staging ring, automatic static mesh interleaving, `precompileAsync`, heterogeneous MRT support, `<= 16 MiB` chunked WebGPU `writeTexture` slicing, ref-counted WebGL2 GLSL program deduplication with depth-compare shadow sampler sync, and fixed 96-byte `RattleSoaScene.bindIndirectMesh()` stride expansion in Blood-native mode.
  - Compute-pass performance optimizations: zero-allocation cached bind groups, stable `ssrView` handle, exact dry/space SSR early-out, cadence-amortized auto-exposure, and quality tiers in `WebGpuLightingCompute`; 3D checkerboard temporal froxel injection in `WebGpuVolumetricFog`; and steady-state dirty-check dispatch skipping in `WorldSdfLighting` and `ClusteredForwardSystem`.
  - Upgraded standalone WebGPU/WebGL2 showcase to **Heliostat 07** (rippling sunset ocean, twilight dome, refractive crystal singularity, precision gyroscope gimbals, and 2,048 Blood WASM SIMD128 indirect orbital shards).
- **Blood Runtime Expansion & Head-to-Head Benchmark Suite:**
  - Added `radixSortU32`, `mulMat4Batch`, and `stepParticlesSoA` to `three-rattle/blood` (with automatic JS fallbacks).
  - Added reproducible, application-agnostic head-to-head CPU/WASM and live WebGPU/WebGL2 benchmarks (`benchmarks/`) comparing `three.rt` against Rust WASM SIMD128, Native Rust x86-64, AssemblyScript SIMD128, Pure JS (V8), and Three.js r182, plus animated showcase and comparison GIFs in `docs/media/`.
- **Runtime & ABI Expansion:** 626/626 JS↔TS value exports across all four main entries; ABI Section 14–18 (`threert_engine.wasm` 207 functions + memory) and Section 19 (`threert_blood.wasm` 86 functions + memory).

## [1.0.0] - 2026-12-21

### Added

- 616/616 runtime values with strict TypeScript declarations on each of four main entries: 419/419 Three.js r169 core names, 73 loader, control, utility and WebGPU/Rattle/orbital additions, 11 JSM extras, 84 TSL shader exports and 29 exports from six portable 3D engine crates. Name coverage does not imply behavioral or pixel parity.
- Modular `three-rattle/tsl`, `three-rattle/splats`, `three-rattle/meshlet`, `three-rattle/nav`, `three-rattle/animgraph`, `three-rattle/vfx` and `three-rattle/softbody` imports. New extras cover font and text geometry, SVG, FBX, glTF export and CSS2D/3D objects and renderers.
- Expanded math and scene APIs, six Euler orders, geometry segment and angular ranges, attribute and instance transforms, resource events, material cloning and PMREM scene and panorama inputs.
- Curves and shapes, typed attributes, polyhedra, helper objects, additional material families, batched meshes, cube/array/3D/multiple targets, reflector and geometry utilities.
- Keyframe tracks, interpolants, property bindings, weighted mixer actions, loaders for textures, materials, objects, animation, HDR/EXR and glTF, Web Audio, additional controls and WebXR session management.
- ABI Section 12: six Radiance RGBE functions and `test_v04_parity`. Section 13: `rattle_sort_splats`, `test_crates_a` and `test_crates_b`. The development `rattle_engine.wasm` ships as `wasm/threert_engine.wasm` with 131 function exports, 0 imports and one exported memory.

### Changed

- Node.js 22+ for tooling. The public entries now share the shim's geometry and animation classes instead of release-only adapters. Replace `createWebGPU` with `createAutoRenderer` and check the selected backend. Use named tracks for mixer playback.
- Draco and KTX2 use external decoder hooks (`setDRACOLoader`, `setKTX2Loader`). The native desktop `wgpu` host is not included in this browser/WASM package.

### Verification and limits

- 76 pure-Rattle `.rt` files (27 math, 45 core, 4 binaries). Native Linux `rt2rs`: 24/24 groups in each of `exact-soft-math` and `hw-math`. `rt2rs` lowers Rattle to Rust; `stage0 --unproved` was last checked on 20 groups in 0.2.0.
- 22 AnTT modules (21 proof modules + `Lib.antt`), 168 declarations admitted, 5,845 items checked by the proved kernel including dependencies, 98/98 theorem reports with `axioms: none`. Abstract `Nat` models only, not compiled `.rt` MIR, WASM or GPU shaders. The native `nat` extension is enabled.
- Live Windows 11 / GeForce RTX 3070 matrix: Brave 159, Chrome 159, Edge 159 and Firefox 162, each on WebGPU and WebGL2. All eight combinations passed 544/544 pixel assertions in total, with 0 errors and 0 resource leaks. Safari, macOS/Metal, Linux browsers, mobile and AMD/Intel GPUs remain untested.
- Separate GPU checks: 29/29 byte-identical TSL pixel pairs, Gaussian splats, meshlets, WebGPU compute VFX, XPBD soft bodies and the v0.4 (178/178) and v0.5 (228/228) suites.
- Ten staged Node files (234/234 tests), strict consumer type checks, package export parity and isolated tarball verification.

## [0.3.0] - 2026-12-20

### Added

- Pure-Rattle atmosphere LUTs (six presets or a packed custom model), tileable cloud volumes and weather maps, synthetic star catalogs and indexed spherical terrain grids.
- Section 11: 28 additional import-free WASM exports. The four synchronous JS helpers copy results into owned arrays and release the borrowed buffers.
- `Data3DTexture`, byte/half/float types, `R16FFormat`, `RGBA32FFormat`, `float32ToFloat16Array` and strict TypeScript declarations across the four public entries.
- Native verification group 21 and standalone, asset-free Node tests for WASM generation, ownership, failure paths and export parity.

## [0.2.0] - 2026-12-20

### Added

- Programmable WebGPU and WebGL2 pipelines: `ShaderMaterial`, `RawShaderMaterial`, `ShaderFamilyRegistry`, instanced attributes, material groups, draw hooks and extra passes.
- Explicit `RenderTarget` and `DepthTexture` attachments, `PingPongTarget`, ordered `FrameGraph` passes and pixel readback. WebGPU adds storage buffers and `dispatchCompute`.
- BC1–BC7 family support varies by device: native BC1/3/4/5/7 uploads, BC2 constant only, no BC6. Added compressed and data array textures, canvas textures and pure-Rattle BC1/3 and RGTC (BC4/5) decoders.
- Pure-Rattle ALO parsing with `ALOLoader`, owned submesh results and Section 10 of the WASM ABI. `CompactSkinPalette` and `InstancedSkinAtlas` pack 24 bones per instance and track dirty rows.
- Points, lines, sprites, layers, bounds, frusta, ray picking, camera view offsets, `OffscreenCanvas`, alpha output, renderer capabilities and `info.render` counters.
- Shared-resource release per renderer and opt-out scene disposal. No-argument `scene.dispose()` retains recursive ownership.

### Verification

- Strict TypeScript declarations and consumer checks for all four public entries; Node release, ABI and Phase 1–2 core tests.
- 63 `.rt` files; recorded `stage0` and native `rt2rs` results: 20/20 groups. Separate abstract AnTT checks: 14 proof modules, 122 declarations, 5,741 slow-kernel items, `axioms: none`.

## [0.1.0] - 2026-12-20

### Added

- First standalone `threert` release: browser ES modules, strict TypeScript declarations, an import-free WASM SIMD128 engine and a local demo.
- Scene graph, cameras, controls, instancing, geometry generators, skinned animation, materials, lights and asset loaders.
- WebGPU renderer with PMREM lighting, PCF shadows, depth-based SSAO, HDR bloom, FXAA and selectable tone mapping; WebGL2 fallback with a smaller effects pipeline.
- Renderer resize, context-loss and restoration hooks, plus explicit resource disposal.
- Rattle source, native Linux verification harness, `rt2rs` build tools, ABI tests and separate abstract AnTT proof models.
