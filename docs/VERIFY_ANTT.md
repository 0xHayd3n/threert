# What the AnTT proofs cover

[Lib.antt](../verify-antt/src/Lib.antt) imports **21 proof modules**. Each states and checks a property of a small model, typically over unbounded natural numbers, lists or predicates. For example, `IndirectBatch` shows that prefix-sum buckets are disjoint when each local index is within its bucket. It does not show that a particular shader or JS caller supplied those counts.

## Trust boundary

- The elaborator produces artifacts. `antt-core --kernel proved` independently rechecks those artifacts with the native `nat` extension explicitly enabled, as configured in [antt-project.json](../verify-antt/antt-project.json). The checker, enabled extension and execution environment remain trusted. The earlier recorded run reported 168 declarations admitted, 5,845 checked items including dependencies and 98/98 theorem reports with `axioms: none`. These counts describe that run, not coverage percentages or a guarantee about a new toolchain.
- There is **no extracted or mechanically checked correspondence** from these models to `.rt`, Blood, JS, Rust lowering, machine code, WASM or GPU shaders. For instance, a successor in `Arena` cannot overflow, whereas real `u32` generations can wrap. `Skinning` does not prove floating-point stability, and `AtmosphereLut` does not certify the physical model.
- Node and Blood tests exercise concrete implementations and examples. Property tests, ABI checks and allocation budgets are complementary evidence, not proof of all inputs. Stage0's `--unproved` execution does not discharge contracts.

## Reproduce

Use a trusted Linux checkout and the matching [Rattle/AnTT revision](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56). Install `antt` and `antt-core` from that checkout on `PATH`. `RATTLE_ROOT` must point at the checkout containing `antt/lib` and `rattle/reference/stage0`. The package mounts resolve through a repository-root `rattle` link. From the **three.rt repository root** in a clean workspace:

```sh
set -eu
: "${RATTLE_ROOT:?Set RATTLE_ROOT to the absolute Rattle checkout path}"
test -d "$RATTLE_ROOT/antt/lib/native"
command -v antt
command -v antt-core
# If already present, verify the existing mount instead of replacing it.
if [ ! -e rattle ]; then ln -s "$RATTLE_ROOT" rattle; fi
test "$(realpath rattle)" = "$(realpath "$RATTLE_ROOT")"
(
  cd verify-antt
  export ANTT_CACHE_DIR="$(mktemp -d)"
  trap 'rm -rf "$ANTT_CACHE_DIR"' EXIT
  antt check src
  antt-core --allow-native-ext nat --kernel proved "$ANTT_CACHE_DIR"
)
```

Both commands must exit successfully. Check the module list and theorem/axiom reports, not just the elaborator's exit status. A fresh cache prevents an earlier build from hiding a missing input. The [manual CI job](../.github/workflows/ci.yml) also runs the separate stage0 executable and checks for stubbed or uncompiled code. Do not run untrusted changes on that self-hosted runner.

For implementation checks (Node 22+, and the [Blood toolchain](../tools/blood-wasm-poc/README.md) for the last command):

```sh
npm test
npm run test:abi
npm run test:blood
```

## Proof-to-code map

Paths below are relative to [crates/core/src](../crates/core/src/) for `.rt` files, [crates/math/src](../crates/math/src/) for `math/`, [src](../src/) for JS, and [tools/blood-wasm-poc](../tools/blood-wasm-poc/) for Blood. Node filenames omit `tests/test_` and `.mjs` (e.g. `engine_abi` means [tests/test_engine_abi.mjs](../tests/test_engine_abi.mjs)). Blood test names refer to [poc_tests.blood](../tools/blood-wasm-poc/poc_tests.blood). Where there is no direct Blood test, the closest concrete Node exercise is listed rather than claiming equivalent coverage.

| Proof module | Model | Corresponding implementation | Automated checks / limits |
| --- | --- | --- | --- |
| [Animation](../verify-antt/src/Animation.antt) | Clamped key indices, hit lookup, interval union | `animation.rt`, `raycaster.rt`, `math/box3.rt`, `instanced_mesh.rt`, `three_animation.mjs` | `v06_animation` interpolant endpoints; `phase12_core` picking; `v04_parity` box bounds |
| [Arena](../verify-antt/src/Arena.antt) | Stale generation and out-of-range rejection | `arena.rt`, `soa_scene.rt`, `rattle_runtime.mjs` | `wasm_engine` invalid parents/double despawn; `blood_native_upstream` recycled parents (related handles); [verify_runner](../crates/verify_runner/src/main.rt) `test_arena_and_hierarchy` directly checks reuse |
| [AtmosphereLut](../verify-antt/src/AtmosphereLut.antt) | 2D/packed 3D indices, monotone optical depth | `atmosphere.rt`, `atmosphere.blood`, `orbital_wasm.mjs` | `engine_abi` Section 11 LUT lengths, limits and custom presets; Blood `improvement3_atmo_luts_and_ai_threat_zero_alloc` |
| [CloudVolume](../verify-antt/src/CloudVolume.antt) | Periodic wrapping, voxel and RGBA8 write bounds | `volumetric_clouds.rt`, `orbital.blood`, `orbital_wasm.mjs` | `engine_abi` tileable volumes; Blood `phase_d_orbital_generators_and_simd_spatial_queries` |
| [CompactPalette](../verify-antt/src/CompactPalette.antt) | Palette clamps, atlas texels, dirty spans | `alo_rig.rt`, `shader_materials.mjs`, `skin.blood` | `phase12_core` 5,123 nodes to 24 matrices; `engine_abi` Section 15 atlas; `wasm_engine` invalid bone |
| [CurveArcLen](../verify-antt/src/CurveArcLen.antt) | Prefix monotonicity and search indices | `math/curves.rt`, `three_curves.mjs` | `v04_parity` curve caches, nonuniform spacing and endpoints |
| [DepthFunc](../verify-antt/src/DepthFunc.antt) | Reverse-depth involution, enum and Euler codes | `materials.rt`, `math/euler.rt`, `three_constants.mjs`, `scene.impl.mjs` | `v04_parity` constants/Euler orders; `phase12_core` material depth-function cloning (not exhaustive reversal) |
| [DrawRange](../verify-antt/src/DrawRange.antt) | Clamped ranges and ordered intersections | `draw_range.rt`, `renderer_common.mjs`, `scene.impl.mjs` | `phase12_core` grouped clipping and picking; `webgpu_bundles` draw-range changes |
| [DrawSort](../verify-antt/src/DrawSort.antt) | Draw ordering and custom-column row bounds | `gpu_abi.rt`, `instanced_mesh.rt`, `renderer_common.mjs` | `webgpu_subsystems` grouped transparent sorting; `engine_abi` instancing/packing cache |
| [GeometryBounds](../verify-antt/src/GeometryBounds.antt) | Grid corners and default box/sphere counts | `geometries.rt`, `scene.impl.mjs` | `release` default box indices and geometry adapters; `wasm_engine` geometry exports |
| [IndirectBatch](../verify-antt/src/IndirectBatch.antt) | Prefix offsets, disjoint scatter and conservation | `indirect_gpu.rt`, `rattle_upstream.blood`, `rattle_runtime.mjs` | `blood_native_upstream` stable 80-byte packets; Blood `cached_soa_stable_scatter_128_meshes_zero_alloc` |
| [Layers](../verify-antt/src/Layers.antt) | Channel enabling, toggling and symmetric overlap | `layers.rt`, `math_ext.mjs` | `phase12_core` raycaster layer filtering, enable/disable and toggle |
| [MeshletCut](../verify-antt/src/MeshletCut.antt) | Cluster budgets, stream separation and parent error | `meshlet.rt`, `addon_meshlet.mjs` | `wasm_engine` near/far cuts and stream lengths; `engine_abi` JS/WASM meshlet parity |
| [MorphBlend](../verify-antt/src/MorphBlend.antt) | Target count, packed rows and component offsets | `skinning.rt`, `renderer_common.mjs`, `three_extras.mjs` | `v06_loaders` morphed values and GLB targets; `v06_animation` morph binding (not shader address verification) |
| [MrtAttachments](../verify-antt/src/MrtAttachments.antt) | Attachment slot and pixel byte bounds | `render_resources.mjs`, `webgpu_targets.mjs`, `render_targets.mjs` | `webgpu_p0` heterogeneous MRT and depth-only targets; `phase12_core` attachment clears |
| [PmremMip](../verify-antt/src/PmremMip.antt) | Face bytes, roughness ladder and BRDF indices | `camera_controls.rt`, `ibl.mjs`, `rattle_upstream.blood` | `wasm_engine` PMREM faces/BRDF; `engine_abi` growth; Blood `upgrade5_land_crowd_bakes_and_rattle_upstream_zero_alloc` |
| [PngFormat](../verify-antt/src/PngFormat.antt) | Filter byte, row and RGBA source offsets | `mesh_formats.rt`, `threejs_shim.impl.mjs` | `wasm_engine` Section 8 PNG encode; `release` PNG signature |
| [Skinning](../verify-antt/src/Skinning.antt) | Bone clamps, parent order and discrete blend bounds | `skinning.rt`, `skin.blood`, `rattle_runtime.mjs` | `engine_abi` rig/skin vs skeleton; Blood `prop_skin_simd_matches_scalar_reference` |
| [TextureMip](../verify-antt/src/TextureMip.antt) | Positive, decreasing dimensions down to 1 | `texture.rt`, `render_resources.mjs` | `phase12_core` retained texture mips; `engine_abi` PMREM chain (related ladder, not a general termination test) |
| [Triangulate](../verify-antt/src/Triangulate.antt) | Ear-clipping triangle/index counts for simple polygons | `math/triangulate.rt`, `three_curves.mjs` | `v04_parity` ShapeUtils concavity, winding, closed endpoints and holes (holes are outside this model) |
| [XpbdLattice](../verify-antt/src/XpbdLattice.antt) | X-fastest indexing and five-tet cell bounds | `softbody.rt`, `addon_softbody.mjs`, `rattle_upstream.blood` | `wasm_engine` tet counts/tearing; `engine_abi` topology reuse; `blood_native_upstream` Blood/JS XPBD parity |
