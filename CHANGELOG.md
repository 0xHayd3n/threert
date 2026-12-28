# Changelog

All notable changes to Plasma Engine (`three-rattle` / `three.rt`) are documented here, following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- **Plasma Engine Split-Brand Identity & Native DX12 / Vulkan 1.3 Workspace (`native/`):** Branded the unified multi-backend web + native engine as **Plasma Engine** while preserving `three-rattle` (`three.rt`) as the browser/WASM npm package and `threert_*` native ABI identifiers. Added the 14-package game-agnostic native Blood + C++/HLSL workspace (`native/`): `threert_rhi` (NVIDIA NVRHI DirectX 12 Agility SDK + Vulkan 1.3 SPIR-V, DXR 1.1, ReSTIR DI/GI, Brixel GI, V-Buffer, VSM, GPU meshlets with `.trmesh` cache, GPU skinning + BLAS refit, DLSS/FSR/XeSS/TAAU/Reflex, DirectStorage 1.4.0 GPU GDeflate streaming), `threert_physics` (Jolt Physics v5.3.0), `threert_audio` (miniaudio + Valve Steam Audio v4.8.1 KEMAR HRTF & raytraced occlusion), `threert_wgpu`, `threert_assets`, `threert_assets_cabi`, `threert_atmosphere`, `threert_math`, `threert_cull`, `threert_scene`, `threert_rig`, `threert_nav`, `threert_gpu`, and `threert_app`.
- **Karis-Weighted Kawase Compute Bloom Subpath (`three-rattle/bloom`):** Added `WebGpuBloomCompute` (`src/webgpu_bloom_compute.mjs`, `types/webgpu_bloom_compute.d.ts`, `tests/test_bloom_compute.mjs`) with optional horizontal anamorphic streak pass and zero-leak disposal.
- **Weather-Aware Sky PMREM & Enhanced Froxel Volumetrics:** Added overcast cloud-deck modulation, sun-disk attenuation, volcanic horizon glow, and directional lightning flash to `WebGpuIblSystem` (`src/webgpu_ibl.mjs`); added dynamic wake carving (`wakes`), cloud-break god rays (`cloudCover`), thermal horizon glow (`volcanicGlow`), and localized strike columns (`boltColumn`) to `WebGpuVolumetricFog` (`src/webgpu_volumetrics.mjs`).
- **Space Sky Shader Portability Fix (`src/webgpu_space_sky.mjs`):** Replaced reversed `smoothstep(hi, lo, dist)` calls in GLSL and WGSL `rtDeepStarLayer` with spec-defined `1.0 - smoothstep(lo, hi, dist)`.

- **Blood-Native WASM SIMD128 Primary Backend (`wasm/threert_blood.wasm`):** 82 zero-`unsafe`, zero-import exports (282 KB, `-50.9%` vs `threert_engine.wasm`) with `bloodOnly: true` single-WASM boot covering `RattleSoaScene` + QBVH raycast/box query, `RattleRig`, `RattleSphereCuller`, `RattleMatrixBatch`, `RattleFramePrep`, `RattleSpatialQuery`, `PMREMGenerator` + BRDF LUT, `RGBELoader`, `Easing` + Oklab `ColorRamp`, Bruneton atmosphere LUTs, 3D cloud volumes, stars, curved terrain, `SplatSorter`, `SoftBodyLattice` XPBD, `NavMesh`/`NavCrowd`, and BC1–BC5 decompression.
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
- **Runtime & ABI Expansion:** 626/626 JS↔TS value exports across all four main entries; ABI Section 14–18 (`threert_engine.wasm` 207 exports) and Section 19 (`threert_blood.wasm` 82 exports).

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
