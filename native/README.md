# three.rt (`3RT`) — Native Blood & DX12 / Vulkan 1.3 RHI Workspace

Pure-Blood + C++20/HLSL native 3D engine workspace (`x86_64-pc-windows-msvc` and Linux Vulkan 1.3) forming the desktop runtime of **`three.rt` (`3RT`)** (paired with the `three-rattle` web/WASM package). Workspace packages use the `threert_*` prefix for clean Blood module and C-ABI linkage.

> **100% Game-Agnostic:** Every package under `native/pkgs/` is strictly reusable engine infrastructure with zero game-specific logic, assets, or hardcoded local paths.

---

## Workspace Packages (14 Members)

| Package | Responsibility |
| --- | --- |
| `threert_rhi` | Primary native **3RT RHI** over NVIDIA NVRHI (**18 C++20 modules, 6 core headers, 49 dual-compiled HLSL SM 6.6 DXIL + Vulkan 1.3 SPIR-V shaders**): DirectX 12 Agility SDK + DXR 1.1 & Vulkan 1.3; bindless descriptor heaps (16,384 meshes/textures); **65,536-instance** GPU-driven MDI pipeline with GPU TRS pose interpolation (`interp_instances.hlsl`), GPU-instanced alpha/additive mega-buffers (`alpha_inst.hlsl`), 16,384 GPU VFX & 512 GPU-emitted bolt point lights; **zero-hitch DX12 core** (64 MiB `ID3D12Heap` Placed Texture Heap Pool, `<= 1.0 ms/frame` Deferred Release Graveyard, `~7 ns` `rdtsc` hitch-bucket profiler, dirty-span ring SSBO updater, parallel PSO compilation); Visibility Buffer (V-Buffer), 16K Virtual Shadow Maps (VSM), Clustered Forward+ (4,096 lights + projected decals), 2-cascade Brixel GI, ReSTIR DI/GI, GPU TLAS build/refit & mega-scale distance pruning (`tlas_build.hlsl`), RT reflections/shadows/pathtracing, VRS; **multi-vendor upscaling & native Frame Generation** (DLSS / DLSS-G MFG, FSR 3.1/4 FI, XeSS / XeSS-FG / XeLL, TAAU, NVIDIA Reflex, OptiScaler/MFG-Unlocker interop, HUD-less color + isolated UI overlay split via `ui_composite.hlsl`); **GPU Compute BC7 Mode 5/6 auto-transcoder** (`bc7_encode.hlsl`, `960 MPix/s`, 4× VRAM reduction + async DirectStorage GDeflate cache readback); **GPU Compute 2-bone skeletal IK** (2,048 chains with crater-map lookup) & **sub-millisecond GPU SDF + Surface Nets** organic mesh generator with 4-bone capsule skin baking (`sdf_surfacenets.hlsl`); **2-level GPU Virtual Terrain Clipmap** (`terrain_vt_bake.hlsl`) + **32,768-instance GPU Compute Flora** (`flora_scatter.hlsl`); GPU-projected entity HUD SSBO & soft ground AO plates (`entity_overlay.hlsl`); DirectStorage 1.4.0 GPU GDeflate streaming; volumetric clouds & 3D galaxy raymarching |
| `threert_wgpu` | Typed Blood bindings over `wgpu-native` (fallback DX12/Vulkan renderer with PBR texture arrays, procedural skyboxes, volumetric VFX, compute bloom, and AgX/ACES tonemapping) |
| `threert_gpu` | High-level `RhiEngineRenderer` / `EngineRenderer`, procedural geometry generators (`mesh_uv_sphere`, `mesh_wedge_hull`, `mesh_torus_ring`, `mesh_terrain_pad`), and frame benchmarking |
| `threert_math` | SIMD-friendly `Vec3`, `Quat`, `Mat4`, `Aabb`, `Frustum`, deterministic RNG & transforms |
| `threert_cull` | Batch frustum culling & bounding-sphere visibility compaction |
| `threert_scene` | Structure-of-Arrays (`SoaScene`) hierarchy, dynamic instance packing, orbit/free `Camera`, and point lights |
| `threert_rig` | Hierarchical skeletal skinning & posed vertex evaluation |
| `threert_atmosphere` | Pure-Blood Bruneton atmospheric scattering LUTs and orbital horizon helpers |
| `threert_assets` | Pure-Blood decoders & VFS: DDS (BC1–BC5/DX10/uncompressed), TGA, HDR RGBE, archive `pread` VFS, skeletal model/clip parsers (GLB, ALO, ALA), heightfield terrain meshes (TED, TRM), BPK1, MEG, and XML |
| `threert_assets_cabi` | C ABI exports over `threert_assets` for external native hosts |
| `threert_audio` | Statically linked `miniaudio` WASAPI backend + dynamically loaded **Valve Steam Audio v4.8.1** (`phonon.dll`): KEMAR binaural HRTF, raytraced acoustic occlusion, parametric canyon/forest/bridge reverb, stereo music bus, 2D voiceover channel, and headless test mode |
| `threert_physics` | Deterministic pure-Blood 3D heightfield collider/broadphase (`raycast`, `sweep_segment`, `query_sphere`) + **Jolt Physics v5.3.0** (`threert_jolt.lib`) multithreaded rigid bodies, dynamic walkable blast craters, multi-part hull breakage, and articulated ragdolls |
| `threert_nav` | Pure-Blood tactical navigation & multi-agent crowd suite: binary min-heap 8-way octile A\* `NavGrid`, Jump Point Search (JPS), Lazy Theta\*, **QTPFS adaptive quad-tree** with `O(dirty_rect)` incremental obstacle/crater repair & selective route invalidation, exact 2D EDT, Bresenham/supercover LOS, RVO2 ORCA, **HRVO asymmetric passing**, Social Force, PIBT, **WHCA\* space-time A\***, **LaCAM bottleneck solver**, and 3D kinematic space A\* |
| `threert_app` | Standalone native DX12/Vulkan + `pkg/ui` engine showcase & automated benchmark/smoke harness |

---

## Building & Testing

### Windows (`x86_64-pc-windows-msvc`)

Requires Visual Studio 2022 MSVC + CMake + Ninja + Windows 10/11 SDK, Windows LLVM (`clang.exe` + `lld-link.exe`), Blood (`blood.exe`), and third-party SDK headers/binaries staged in `native/third_party/` (untracked).

```powershell
# Build native static libraries individually
.\build-rhi.ps1                  # Build threert_rhi.lib (NVRHI DX12 + Vulkan 1.3 + 49 DXC SM 6.6 shaders)
.\build-jolt.ps1                 # Build threert_jolt.lib (Jolt Physics v5.3.0)
.\build-assets.ps1               # Build threert_assets_native.dll/.lib

# Typecheck + run all native Blood unit & GPU tests
.\build-win.ps1 -Action check    # Fast typecheck across all 14 Blood packages
.\build-win.ps1 -Action test     # Full native Blood unit + DX12 GPU test suite

# Build release showcase executable (native\out\threert_app.exe)
.\build-win.ps1 -Action build

# Run headless DX12 smoke render & pipeline benchmarks
.\build-win.ps1 -Action smoke
.\out\threert_app.exe --rhi-probe
.\out\threert_app.exe --bench-phase2   # Also --bench-phase3, --bench-phase4, --bench-phase5, --bench-phase6

# Build & run the standalone C++20 DX12/Vulkan RHI benchmark & showcase runner
..\benchmarks\native\build-bench.ps1
Push-Location .\out
.\threert_rhi_bench.exe --bench-json ..\..\benchmarks\native-rhi-results.json
Pop-Location
```

### Linux (`Vulkan 1.3`)

```sh
./build-linux.sh
```

From the repository root, `npm test` runs all **286** JavaScript/WebGPU/release hygiene tests, including automated checks ensuring both the `three-rattle` web package and the `native/` workspace stay free of local machine paths.
