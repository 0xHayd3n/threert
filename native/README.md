# three.rt (`3RT`) — Native Blood & DX12 / Vulkan 1.3 RHI Workspace

Pure-Blood + C++20/HLSL native 3D engine workspace (`x86_64-pc-windows-msvc` DX12/Vulkan 1.3 + `x86_64-unknown-linux-gnu` Vulkan 1.3 SPIR-V RHI & Jolt) forming the desktop runtime of **`three.rt` (`3RT`)** (paired with the `three-rattle` web/WASM package). Workspace packages use the `threert_*` prefix for clean Blood module and C-ABI linkage.

> **100% Game-Agnostic:** Every package under `native/pkgs/` is strictly reusable engine infrastructure with zero game-specific logic, assets, or hardcoded local paths.

---

## Workspace Packages (14 Members)

| Package | Responsibility |
| --- | --- |
| `threert_rhi` | Primary native **3RT RHI** over NVIDIA NVRHI (**18 C++20 modules, 7 headers incl. `rhi_linux.h`, 128 HLSL SM 6.6 entry points dual-compiled to DXIL + Vulkan 1.3 SPIR-V on Windows and SPIR-V-only on Linux**): DirectX 12 Agility SDK + DXR 1.1 & cross-platform Vulkan 1.3; bindless descriptor heaps (16,384 meshes/textures); **65,536-instance** GPU-driven MDI pipeline with GPU TRS pose interpolation (`interp_instances.hlsl`), GPU-instanced alpha/additive mega-buffers (`alpha_inst.hlsl`), 16,384 GPU VFX & 512 GPU-emitted bolt point lights; **zero-hitch DX12 core** (64 MiB `ID3D12Heap` Placed Texture Heap Pool, `<= 1.0 ms/frame` Deferred Release Graveyard, `~7 ns` `rdtsc` hitch-bucket profiler, dirty-span ring SSBO updater, parallel PSO compilation); Visibility Buffer (V-Buffer), Virtual Shadow Maps (4 × 4K virtual clipmaps), Clustered Forward+ (4,096 lights + projected decals), 2-cascade Brixel GI, ReSTIR DI/GI, GPU TLAS build/refit & mega-scale distance pruning (`tlas_build.hlsl`), RT reflections/shadows/pathtracing, VRS; **multi-vendor upscaling & native Frame Generation** (DLSS / DLSS-G MFG, FSR 3.1/4 FI, XeSS / XeSS-FG / XeLL, TAAU, NVIDIA Reflex, OptiScaler/MFG-Unlocker interop, HUD-less color + isolated UI overlay split via `ui_composite.hlsl`); **GPU Compute BC7 Mode 5/6 auto-transcoder** (`bc7_encode.hlsl`, 4× VRAM reduction + async DirectStorage GDeflate cache readback); **GPU Compute 2-bone skeletal IK** (2,048 chains with crater-map lookup) & **GPU SDF + Surface Nets** organic mesh generator with 4-bone capsule skin baking (`sdf_surfacenets.hlsl`); **2-level GPU Virtual Terrain Clipmap** (`terrain_vt_bake.hlsl`) + **32,768-instance GPU Compute Flora** (`flora_scatter.hlsl`); GPU-projected entity HUD SSBO & soft ground AO plates (`entity_overlay.hlsl`); DirectStorage 1.4.0 GPU GDeflate streaming; volumetric clouds & 3D galaxy raymarching |
| `threert_wgpu` | Typed Blood bindings over `wgpu-native` (fallback DX12/Vulkan renderer with PBR texture arrays, procedural skyboxes, volumetric VFX, compute bloom, and AgX/ACES tonemapping) |
| `threert_gpu` | High-level `RhiEngineRenderer` / `EngineRenderer`, procedural geometry generators (`mesh_uv_sphere`, `mesh_wedge_hull`, `mesh_torus_ring`, `mesh_terrain_pad`), and frame benchmarking |
| `threert_math` | SIMD-friendly `Vec3`, `Quat`, `Mat4`, `Aabb`, `Frustum`, deterministic RNG & transforms |
| `threert_cull` | Batch frustum culling & bounding-sphere visibility compaction |
| `threert_scene` | Structure-of-Arrays (`SoaScene`) hierarchy with sparse dirty-pruned `TransformGraph3D`, terrain-conforming decals (`decal.blood`), camera-facing 3D ribbons (`ribbon.blood`), deterministic `"FRPL"` v1 binary replays & RGBA8 golden-frame `image_diff_rgba8` (`replay.blood`), dynamic instance packing, orbit/free `Camera`, and point lights |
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

Run these commands from `native/`. The RHI and C++ benchmark require Git, Visual Studio 2022 MSVC with CMake + Ninja, a Windows 10/11 SDK and SPIR-V-capable DXC. The full Blood workspace also needs Windows LLVM (`clang.exe` + `lld-link.exe`) and Blood (`blood.exe`).

1. Run `.\bootstrap-deps.ps1`. It reads [deps.json](deps.json), fetches exact Git commits for DirectX-Headers, Vulkan-Headers, NVRHI, meshoptimizer and JoltPhysics into ignored `third_party/`, then applies [patches/nvrhi-648f745.patch](patches/nvrhi-648f745.patch) for the custom D3D12 indirect-draw and pipeline-library interfaces. Rerunning verifies the patched tree without applying it twice. Move conflicting checkouts aside rather than resetting local edits.
2. Stage the manual SDKs listed in `deps.json` (`manualSdks` contains versions, links and paths relative to `native/`). Put DXC and its DLLs in `third_party/dxc/bin/x64/`. The Windows RHI **requires** the Streamline, FidelityFX, XeSS and DirectStorage include trees even if their runtime DLLs are absent. Their binaries are optional for the core build. For the recorded Agility SDK 621 configuration, put the x64 `D3D12Core.dll` in `out/D3D12/` beside the benchmark executable's directory. Audio needs the miniaudio and Steam Audio headers under `pkgs/threert_audio/vendor/`; `phonon.dll` enables the optional Steam Audio runtime. The bootstrap does not download these SDKs.
3. Build below. The RHI contains 47 `.hlsl` sources and two shared `.hlsli` includes. DXC compiles 123 entry points twice: 123 DXIL headers and 123 Vulkan 1.3 SPIR-V modules. `build-bench.ps1` always runs the incremental RHI build; CMake refreshes configuration and DXC inputs before Ninja checks outputs.

```powershell
# Build native static libraries individually
.\build-rhi.ps1                  # Build threert_rhi.lib (NVRHI DX12 + Vulkan 1.3 + 123 DXC SM 6.6 entries)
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
# Optional separate NVRHI validation run; keep validation overhead out of published timings.
.\threert_rhi_bench.exe --validation --bench-json validation.json
if ($LASTEXITCODE) { throw 'Native validation run failed' }
.\threert_rhi_bench.exe --bench-json ..\..\benchmarks\native-rhi-results.json
if ($LASTEXITCODE) { throw 'Native benchmark failed' }
Pop-Location
python ..\benchmarks\render-native-gif.py  # Pillow + FFmpeg on PATH
```

The benchmark requires a Windows desktop session and hardware supporting both DX12 and Vulkan 1.3 ray queries. The 25k/65k tests render to a hidden HWND swapchain and verify 60 free frames, active GPU interpolation and four distinct hardware timer samples per workload. The RT and terrain tests render offscreen. `gpu_ms` is hardware timestamp time, `cpu_submit_ms` is host recording/submission and `wall_ms` includes GPU completion (plus readback, validation and the upload call for SDF). CPU-only timings are not GPU kernel latencies.

### Linux / SteamOS (`x86_64-unknown-linux-gnu` · Vulkan 1.3 SPIR-V)

All 18 `threert_rhi` C++20 modules are isolated from Win32/D3D12/Windows vendor SDK headers via `#ifdef _WIN32` guards, default to SPIR-V-only compilation (`-DTHREERT_BUILD_DXIL=OFF`, optionally accepting `-DTHREERT_PREBUILT_SHADERS_DIR=<dir>`), dynamically load `libvulkan.so.1` (`dlopen`), and bundle into a relocatable `pkgs/threert_rhi/lib/libthreert_rhi.a` preserving all `153/153` `tr_rhi_*` C ABI exports and `77` struct layouts.

```bash
# Build relocatable Vulkan 1.3 RHI archive & Jolt Physics archive (Ubuntu 24.04 / SteamOS)
bash native/build-linux.sh rhi Release -DDXC_EXECUTABLE=<dxc-bin>
bash native/build-linux.sh jolt Release

# Run headless Mesa Lavapipe Vulkan 1.3 determinism smoke test
g++ -std=c++20 -O2 -Wall -Wextra -I native/pkgs/threert_rhi/cpp \
  native/tools/lavapipe_smoke.cpp native/pkgs/threert_rhi/lib/libthreert_rhi.a \
  -ldl -lpthread -o native/out/lavapipe_smoke
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json native/out/lavapipe_smoke --size 64
```

**Verification boundary (honest scope):**
- **Verified locally (WSL Ubuntu GCC 13 & Clang 18 + Mesa Lavapipe `llvmpipe`, Vulkan 1.3 backend):** All 18 RHI C++20 modules compile with `0` warnings; relocatable `libthreert_rhi.a` and `libthreert_jolt.a` build cleanly; headless 64×64 compute, draw, readback, scene rendering, bindless upload, meshlet probe, X11 presentation, and shutdown pass. Automated CI runs on `ubuntu-24.04` in [../.github/workflows/native-linux-vulkan.yml](../.github/workflows/native-linux-vulkan.yml).
- **Untested locally:** Wayland presentation, physical Linux / Steam Deck GPU hardware, and full Blood Linux `threert_app` linking.
- **Tier 2 Experimental Shim Contracts (`native/c_shared/`):** See [c_shared/README.md](c_shared/README.md). `tr_spsc_audio.h` is mirrored byte-for-byte into `pkgs/threert_audio/c/tr_spsc_audio.h` (`npm run check:shims`); `tr_macos_platform.h` and `tr_android_platform.h` are compile-only ABI contracts untested on Apple Silicon or Android hardware.

From the repository root, `npm test` checks the JavaScript/WebGPU suite, native ABI & Blood sync, `native/c_shared/` SHA-256 shim parity, native benchmark telemetry, and local path hygiene for the npm release and native bootstrap files, including `patches/`.
