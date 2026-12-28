# Plasma Engine — Native Blood & DX12 / Vulkan 1.3 RHI Workspace

Pure-Blood + C++/HLSL native 3D engine workspace (`x86_64-pc-windows-msvc` and Linux Vulkan 1.3) forming the desktop runtime of **Plasma Engine** (the unified web + native architecture paired with the `three-rattle` web/WASM package). Workspace packages retain the `threert_*` prefix for stable Blood module and C-ABI linkage.

> **100% Game-Agnostic:** Every package under `native/pkgs/` is strictly reusable engine infrastructure with zero game-specific logic, assets, or hardcoded local paths.

---

## Workspace Packages (14 Members)

| Package | Responsibility |
| --- | --- |
| `threert_rhi` | Primary native **Plasma RHI** over NVIDIA NVRHI: DirectX 12 (Agility SDK, DXR 1.1) & Vulkan 1.3 SPIR-V dual-compiled HLSL SM 6.6 shaders, bindless descriptor heaps, Visibility Buffer (V-Buffer), 16K Virtual Shadow Maps (VSM), Clustered Forward+ lighting, 2-cascade Brixel GI, ReSTIR DI/GI, RT reflections/shadows/pathtracing, GPU meshlets (`meshoptimizer` + persistent `.trmesh` disk cache), GPU compute skeletal skinning + dynamic BLAS refit, Variable Rate Shading (VRS), multi-vendor upscaling (DLSS / FSR / XeSS / TAAU + NVIDIA Reflex), DirectStorage 1.4.0 GPU GDeflate streaming, volumetric clouds, and 3D astrophysical galaxy raymarching |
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
| `threert_nav` | Binary min-heap 8-way octile A* `NavGrid`, Jump Point Search / Lazy Theta*, Bresenham LOS string-pulling, 2D crowd steering, and 3D space pathfinding |
| `threert_app` | Standalone native DX12/Vulkan + `pkg/ui` engine showcase & automated benchmark/smoke harness |

---

## Building & Testing

### Windows (`x86_64-pc-windows-msvc`)

Requires Visual Studio 2022 MSVC + CMake + Ninja + Windows 10/11 SDK, Windows LLVM (`clang.exe` + `lld-link.exe`), Blood (`blood.exe`), and third-party SDK headers/binaries staged in `native/third_party/` (untracked).

```powershell
# Build native static libraries individually
.\build-rhi.ps1                  # Build threert_rhi.lib (NVRHI DX12 + Vulkan 1.3 + DXC SM 6.6)
.\build-jolt.ps1                 # Build threert_jolt.lib (Jolt Physics v5.3.0)
.\build-assets.ps1               # Build threert_assets_native.dll/.lib

# Typecheck + run all native Blood unit & GPU tests
.\build-win.ps1 -Action test

# Build release showcase executable (native\out\threert_app.exe)
.\build-win.ps1 -Action build

# Run headless DX12 smoke render
.\build-win.ps1 -Action smoke
```

### Linux (`Vulkan 1.3`)

```sh
./build-linux.sh
```

From the repository root, `npm test` runs all 284 JavaScript/WebGPU/release hygiene tests, including automated checks ensuring both the `three-rattle` web package and the `native/` workspace stay free of local machine paths.
