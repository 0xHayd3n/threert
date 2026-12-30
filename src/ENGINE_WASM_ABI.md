# `threert_engine.wasm` Shared C-ABI Contract (`src/` ↔ `tools/rt2rs/`)

`threert_engine.wasm` is compiled from our real Rattle `.rt` crates (`threers_math` + `threers_core`) via `rt2rs` (`rustc --target wasm32-unknown-unknown --crate-type cdylib -C opt-level=3 -C target-feature=+simd128 -C lto=fat`) to `wasm/threert_engine.wasm` (served at `/wasm/threert_engine.wasm`).

The module has **207 function exports, 0 imports**. The exported linear `memory` is separate (208 exports in total). The release package names the binary `threert_engine.wasm`.

## 1. Memory Management
- `memory`: `WebAssembly.Memory`
- `rattle_alloc(bytes: u32) -> u32` (also aliased as `eaw_alloc`)
- `rattle_free(ptr: u32, bytes: u32)` (also aliased as `eaw_free`)

## 2. All Existing `eaw_*` Fleet SoA + Indirect Exports
See `tools/rt2rs/wasm_fleet.rs` for the fleet layout. Instances use 96 bytes; indirect commands use 20 bytes.
- `eaw_init(...) -> u32`
- `eaw_step_frame(time_s, aspect, fov_rad, near, far, cam_out_ptr) -> u32`
- `eaw_instances_ptr() -> u32`, `eaw_instances_byte_len() -> u32`
- `eaw_commands_ptr() -> u32`, `eaw_commands_count() -> u32`
- `eaw_visible_triangles() -> u32`, `eaw_total_ships() -> u32`

## 3. Runtime Asset Loaders Inside Rattle WASM (`loaders.rt`)
### `rattle_parse_obj(ptr: u32, len: u32) -> u32`
- Parses Wavefront `.OBJ` bytes inside Rattle `threers_core::loaders::parse_obj` into an internal result slot.
- Returns `1` on success, `0` on parse error.
- Readout getters for the last parsed OBJ geometry:
  - `rattle_obj_positions_ptr() -> u32`, `rattle_obj_positions_len() -> u32` (number of `f32`s = `vertexCount * 3`)
  - `rattle_obj_normals_ptr() -> u32`, `rattle_obj_normals_len() -> u32` (number of `f32`s = `vertexCount * 3`)
  - `rattle_obj_uvs_ptr() -> u32`, `rattle_obj_uvs_len() -> u32` (number of `f32`s = `vertexCount * 2`)
  - `rattle_obj_indices_ptr() -> u32`, `rattle_obj_indices_len() -> u32` (number of `u32`s)

### `rattle_parse_glb(ptr: u32, len: u32) -> u32`
- Parses binary glTF 2.0 `.GLB` bytes inside Rattle `threers_core::loaders::parse_glb` into an internal `GltfAsset` slot.
- Returns number of parsed mesh primitives (`> 0`) on success, `0` on parse error.
- Per-primitive readout getters (`prim_idx: u32` in `0..prim_count`):
  - `rattle_glb_prim_positions_ptr(prim_idx: u32) -> u32`, `rattle_glb_prim_positions_len(prim_idx: u32) -> u32` (number of `f32`s)
  - `rattle_glb_prim_normals_ptr(prim_idx: u32) -> u32`, `rattle_glb_prim_normals_len(prim_idx: u32) -> u32` (number of `f32`s)
  - `rattle_glb_prim_uvs_ptr(prim_idx: u32) -> u32`, `rattle_glb_prim_uvs_len(prim_idx: u32) -> u32` (number of `f32`s)
  - `rattle_glb_prim_indices_ptr(prim_idx: u32) -> u32`, `rattle_glb_prim_indices_len(prim_idx: u32) -> u32` (number of `u32`s)
  - `rattle_glb_prim_material_out(prim_idx: u32, out_f32_ptr: u32) -> u32`: writes `12 × f32` to `out_f32_ptr`:
    `[base_r, base_g, base_b, opacity, roughness, metalness, emissive_r, emissive_g, emissive_b, clearcoat, clearcoat_roughness, world_mat_valid]`
  - `rattle_glb_prim_matrix_out(prim_idx: u32, out_f32_ptr: u32) -> u32`: writes `16 × f32` column-major world node matrix for this primitive.

## 4. Procedural PBR Textures & Mipmaps (`texture.rt`)
### `rattle_gen_hull_textures(size: u32) -> u32`
- Generates procedural hull-plating PBR maps (`size × size`, RGBA8) inside Rattle `texture.rt`: albedo, tangent-space normal map, and roughness/metalness/AO map.
- Returns `size * size * 4` byte length on success.
- Getters: `rattle_tex_albedo_ptr() -> u32`, `rattle_tex_normal_ptr() -> u32`, `rattle_tex_orm_ptr() -> u32`.

## 5. Procedural Extra Geometries (`extra_geometries.rt`)
### `rattle_build_geometry(kind: u32, p0: f32, p1: f32, p2: f32, p3: f32) -> u32`
- `kind`: `0=Box`, `1=Sphere`, `2=Plane`, `3=Cylinder`, `4=Cone`, `5=Torus`, `6=Capsule`, `7=TorusKnot`, `8=Icosahedron`, `9=Circle`, `10=Ring`.
- Stores result into the same readout slot as `rattle_obj_*` (`rattle_obj_positions_ptr/len`, `normals`, `uvs`, `indices`). Returns vertex count (`> 0`) on success.

## 6. Skeletal Animation & GPU Bone Palette (`skinning.rt`)
### `rattle_eval_walker_skeleton(time_s: f32) -> u32`
- Updates our pure-Rattle articulated 6-bone walker/turret `Skeleton` at `time_s`, computes `bone_palette` (`6 × 16` `f32`s = `384` bytes), returns bone count (`6`).
- `rattle_bone_palette_ptr() -> u32`, `rattle_bone_palette_byte_len() -> u32`.
- `rattle_build_skinned_walker_mesh() -> u32`: builds the corresponding rigged walker geometry (positions, normals, uvs, indices in `rattle_obj_*` plus `rattle_skin_indices_ptr/len` (flat `u16` array, `4` elements/vertex) and `rattle_skin_weights_ptr/len` (`f32` array, `4` floats/vertex)).

## 7. PMREM Prefiltered Specular IBL & Split-Sum BRDF LUT (`camera_controls.rt`)
- `rattle_gen_pmrem_ibl(base_size: u32) -> u32`: generates a prefiltered GGX roughness mip chain (6 cube faces per mip level, RGBA8) from `CubeTexture::procedural_space_ibl(base_size)`. Returns number of mip levels (`>= 1`).
  - `rattle_pmrem_mip_size(mip: u32) -> u32`: face width/height in pixels for mip level `mip`.
  - `rattle_pmrem_face_ptr(mip: u32, face: u32) -> u32`: pointer to RGBA8 bytes (`size * size * 4`) for cube face `face` in `0..6` (`+X,-X,+Y,-Y,+Z,-Z`).
  - `rattle_pmrem_face_byte_len(mip: u32, face: u32) -> u32`.
- `rattle_gen_brdf_lut(size: u32) -> u32`: generates a `size × size` RGBA8 split-sum GGX BRDF integration LUT (`R = scale`, `G = bias`, `B = 0`, `A = 255`). Returns byte length (`size * size * 4`).
  - `rattle_brdf_lut_ptr() -> u32`, `rattle_brdf_lut_byte_len() -> u32`.

## 8. Additional Mesh & Image Formats (`mesh_formats.rt` & `gltf_full.rt`)
- `rattle_parse_stl(ptr: u32, len: u32) -> u32`: parses binary or ASCII `.STL` into the `rattle_obj_*` readout slot. Returns `1` on success, `0` on failure.
- `rattle_parse_ply(ptr: u32, len: u32) -> u32`: parses ASCII or binary little-endian `.PLY` into the `rattle_obj_*` readout slot. Returns `1` on success, `0` on failure.
- `rattle_parse_glb_full(ptr: u32, len: u32) -> u32`: parses full glTF 2.0 `.GLB` (including embedded PNG images decoded to RGBA8, `JOINTS_0`/`WEIGHTS_0`, `skins`, and `animations`). Populates the existing `rattle_glb_prim_*` getters plus:
  - `rattle_glb_image_count() -> u32`
  - `rattle_glb_image_width(idx: u32) -> u32`, `rattle_glb_image_height(idx: u32) -> u32`
  - `rattle_glb_image_rgba_ptr(idx: u32) -> u32`, `rattle_glb_image_rgba_len(idx: u32) -> u32`
  - `rattle_glb_prim_base_tex(prim_idx: u32) -> i32` (`-1` if none, else image index)
  - `rattle_glb_skin_count() -> u32`, `rattle_glb_anim_count() -> u32`
- `rattle_encode_png_rgba(rgba_ptr: u32, width: u32, height: u32) -> u32`: encodes RGBA8 pixels into a valid PNG byte stream inside Rattle. Returns encoded byte length (`> 0`) on success.
  - `rattle_png_out_ptr() -> u32`, `rattle_png_out_len() -> u32`.

## 9. Optional Perceptual Color & Easing Helpers (`color_extra.rt`, `easing.rt`)
- `rattle_eval_easing(kind: u32, t: f32) -> f32`: evaluates standard easing curve (`0=Linear, 1=QuadInOut, 2=CubicInOut, 3=SineInOut, 4=ExpoOut, 5=BackOut, 6=Smoothstep`).
- `rattle_oklab_lerp_rgb(r0: f32, g0: f32, b0: f32, r1: f32, g1: f32, b1: f32, t: f32, out_f32_ptr: u32) -> u32`: writes perceptual OkLab-interpolated linear RGB `[r, g, b]` to `out_f32_ptr`.

## 10. ALO models and block-compressed images (`alo_rig.rt`, `mesh_formats.rt`)

For both calls, `ptr` and `len` describe a nonempty byte range inside a live `rattle_alloc` allocation. Free the input with its original pointer and size after the call. ALO and decoded pixels have **separate borrowed result slots**. A successful call replaces its own slot; failure returns `0` and leaves the last success intact. Check the return value before reading getters. Never free a getter pointer. Copy results before replacing a slot and reacquire `memory.buffer` after any potential memory growth. The JS helpers return owned copies.

### `rattle_parse_alo(ptr: u32, len: u32) -> u32`

Parses a binary ALO model. Success returns `max(1, submesh_count)`, so use the count getter to distinguish a model with no submeshes from one with a single submesh.

- `rattle_alo_submesh_count() -> u32`: submeshes flattened in mesh order, then in file order within each mesh.
- `rattle_alo_bone_count() -> u32`, `rattle_alo_mesh_count() -> u32`, `rattle_alo_proxy_count() -> u32`: hierarchy bones, meshes and proxies, respectively. All counts are zero before a successful parse.
- `rattle_alo_submesh_bone_index(i: u32) -> i32`: owning mesh's attachment bone, or `-1` for an unattached mesh or invalid submesh.

Each getter below takes a zero-based `i: u32` less than `rattle_alo_submesh_count()` and returns `u32`. Pointers are byte offsets; lengths count **scalar elements**, not vertices or bytes (except for `u8`). Invalid indices return zero. Test length before constructing a view: an empty array need not have a null pointer.

| Pointer | Length | Layout |
| --- | --- | --- |
| `rattle_alo_sub_positions_ptr(i)` | `rattle_alo_sub_positions_len(i)` | `f32`, XYZ per vertex |
| `rattle_alo_sub_normals_ptr(i)` | `rattle_alo_sub_normals_len(i)` | `f32`, XYZ per vertex when present |
| `rattle_alo_sub_uvs_ptr(i)` | `rattle_alo_sub_uvs_len(i)` | `f32`, UV per vertex |
| `rattle_alo_sub_indices_ptr(i)` | `rattle_alo_sub_indices_len(i)` | `u32`, triangle indices |
| `rattle_alo_sub_skin_indices_ptr(i)` | `rattle_alo_sub_skin_indices_len(i)` | `u16`, four palette indices per skinned vertex |
| `rattle_alo_sub_skin_weights_ptr(i)` | `rattle_alo_sub_skin_weights_len(i)` | `f32`, four matching weights per skinned vertex |
| `rattle_alo_sub_bone_map_ptr(i)` | `rattle_alo_sub_bone_map_len(i)` | `u32`, local palette slot to hierarchy bone, up to 24 entries |
| `rattle_alo_sub_shader_ptr(i)` | `rattle_alo_sub_shader_len(i)` | `u8`, shader label without terminator; ASCII lowercased, `.fxo` normalized to `.fx` |

### `rattle_decode_bc(fmt: u32, ptr: u32, len: u32, width: u32, height: u32) -> u32`

Decode one positive-sized mip of one layer. Supply `ceil(width/4) * ceil(height/4)` row-major 4×4 blocks; edge blocks are cropped to the requested extent. `decodeCompressedBlock` checks the exact input byte count. The return value is the output **byte length** or `0` on failure (including unsupported formats). Read `rattle_bc_out_ptr() -> u32` and `rattle_bc_out_len() -> u32` for tightly packed row-major pixels, without row padding.

| `fmt` | Input bytes/block | Output | Bytes/pixel |
| --- | ---: | --- | ---: |
| 1 (BC1) | 8 | RGBA8 | 4 |
| 3 (BC3) | 16 | RGBA8 | 4 |
| 4 (unsigned BC4 / RGTC1) | 8 | R8 | 1 |
| 5 (unsigned BC5 / RGTC2) | 16 | RG8, R then G | 2 |

BC7 is a device upload format, not a WASM decoder.

## 11. Atmosphere, volumetric clouds, synthetic stars and curved terrain

All Section 11 functions return `u32`. **Pointers are byte offsets. Lengths count scalar elements** of the indicated type; only RGBA8 counts are also byte lengths. Values are little-endian. Empty slots return zero for both pointer and length. Generators return zero on failure and preserve the last successful result. Check success before reading a slot. A successful generation replaces only the indicated slot(s). Never pass a getter pointer to `rattle_free`.

Use the current `memory.buffer` after any allocating call. Copy borrowed data before replacement or clear. The three clear functions are idempotent: each returns `1`, drops its group's allocations and resets its getters to zero. This releases storage for reuse, not necessarily back to the OS; WASM memory cannot shrink. The synchronous JS helpers in `orbital_wasm.mjs` copy the data, then clear their group even on readout failure. Do not retain raw ABI views across helpers using the same group.

### Atmosphere (`atmosphere.rt`)

- `atmo_set_planet_preset(planet_id: u32) -> u32`: `0` Earth/Abregado Rae (initial), `1` Coruscant, `2` Endor, `3` Mustafar, `4` Tatooine, `5` Hoth. Returns `1` if selected, `0` for other IDs.
- `atmo_set_custom_params(ptr: u32, len: u32) -> u32`: `len` must be **25 f32 elements**, not bytes. Allocate **100 bytes** with `rattle_alloc(100)`, write the values in the order below, call the setter with `(ptr, 25)`, then `rattle_free(ptr, 100)`. A packed subrange of a live allocation also works. The setter copies the parameters and returns `1`; invalid inputs return `0` without changing the selection. Neither setter modifies existing LUTs.

| Float indices | Field, in order | Constraint (all values finite) |
| --- | --- | --- |
| 0, 1 | bottom and top radii (km) | `0 < bottom < top` |
| 2–4, 5 | Rayleigh scattering RGB (km⁻¹), scale height (km) | nonnegative RGB, positive height |
| 6–8, 9–11 | Mie scattering RGB, extinction RGB (km⁻¹) | `0 ≤ scattering ≤ extinction` per channel |
| 12, 13 | Mie scale height (km), phase g | positive height, `-1 < g < 1` |
| 14–16, 17, 18 | ozone absorption RGB (km⁻¹), center and width (km) | nonnegative RGB and center, positive width |
| 19–21, 22–24 | ground albedo RGB, solar irradiance RGB | albedo in `[0,1]`, nonnegative irradiance |

`atmo_generate_luts(trans_w: u32, trans_h: u32, irr_w: u32, irr_h: u32, r_slices: u32, mu_h: u32, mu_s_w: u32, nu_slices: u32) -> u32` computes all three tables with the selected parameters. Returns `1` on success or `0` for invalid dimensions or nonfinite half-float output. Dimensions and packed scattering width must be 1–2048, with at most 4,194,304 texels per table. JS defaults, in argument order: `256, 64, 64, 16, 16, 64, 32, 8`.

LUTs are x-fastest linear **RGBA16F**. Read `new Uint16Array(memory.buffer, ptr, len)`; each element is one IEEE binary16 bit pattern (four per texel). Use linear filtering, clamp-to-edge, no mipmaps.

| Borrowed pointer | Length (u16 words) | Dimensions and contents |
| --- | --- | --- |
| `atmo_transmittance_ptr()` | `atmo_transmittance_len()` | `trans_w × trans_h`, transmittance RGB, A=1 |
| `atmo_irradiance_ptr()` | `atmo_irradiance_len()` | `irr_w × irr_h`, direct + sky irradiance RGB, A=1 |
| `atmo_scattering_ptr()` | `atmo_scattering_len()` | `(mu_s_w × nu_slices) × mu_h × r_slices`, packed scattering |

Scattering uses `x = nu_index * mu_s_w + sun_index`, `y = mu_index`, `z = rho/H` slice. Interpolate adjacent ν blocks manually at `(ν + 1) / 2 * (nu_slices - 1)` using texel-center insets within each block. RGB contains phase-free Rayleigh single scattering plus multiple radiance divided by Rayleigh phase; A is phase-free single Mie red. Apply phases when shading. See `compute_scattering_lut_f16` for the angular warp. This is Bruneton-style packing with a local isotropic higher-order approximation, not an order-by-order solve.

`atmo_clear() -> u32` releases all three LUTs **without** changing the selected parameters.

### Cloud volumes and weather (`volumetric_clouds.rt`)

Every generator returns its own RGBA8 **byte length** (`4 * size³` or `4 * size²`). Each named pointer getter takes no arguments. The four slots are independent. Use linear (non-sRGB) samples, repeat on every axis, x fastest, then y, then z. A seed is any `u32`; biases are finite signed offsets, neutral at zero.

| Generator | Borrowed pointer | Size | Channels |
| --- | --- | --- | --- |
| `clouds_generate_shape_3d(size: u32, seed: u32)` | `clouds_shape_ptr()` | 8–128 | Perlin-Worley shape R, finer Worley bands GBA |
| `clouds_generate_detail_3d(size: u32, seed: u32)` | `clouds_detail_ptr()` | 8–128 | erosion octaves RGB, A=255 |
| `clouds_generate_curl_2d(size: u32, seed: u32)` | `clouds_curl_ptr()` | 8–4096 | signed curl encoded in RG, potential B, A=255 |
| `clouds_generate_weather_2d(size: u32, seed: u32, coverage_bias: f32, anvil_bias: f32)` | `clouds_weather_ptr()` | 8–4096 | coverage, vertical profile, cirrus, precipitation |

`clouds_clear() -> u32` releases all four maps.

### Sky and terrain (`orbital_sky.rt`)

- `sky_generate_stars(count: u32, seed: u32) -> u32`: for 1–4,194,304 synthetic stars, returns `count * 8` **f32 elements** at `sky_stars_ptr() -> u32`. Each record is unit direction XYZ (+Y declination), linear RGB, apparent visual magnitude, phase seed in `[0,1)`. This is not a measured catalog.
- `terrain_build_curved_grid(grid_res: u32, outer_radius: f32, planet_radius: f32, altitude: f32) -> u32`: returns **vertex count** `grid_res²` and replaces both terrain arrays, not the star catalog. Resolution is 2–340 vertices per side. All distances must be finite in the same units, both radii positive. Disk radius is capped at planet radius. The surface is spherical, observer at the origin, +Y up, nadir at `y = -altitude`.
- `terrain_vertices_ptr() -> u32`, `terrain_vertices_len() -> u32`: `8 * grid_res²` **f32 elements**: XYZ, inner UV (8×), outer UV, radial fraction.
- `terrain_indices_ptr() -> u32`, `terrain_indices_len() -> u32`: `6 * (grid_res - 1)²` **u32 elements**, two counterclockwise triangles per cell viewed from above.
- `sky_terrain_clear() -> u32` releases both terrain arrays and the star catalog.
- `test_atmosphere_clouds_sky() -> u32`: `1` if the pure-Rattle atmosphere, cloud, star and terrain verification group passes, otherwise `0`. Does not replace any result slot.

## 12. Radiance RGBE HDR and parity self-test (`parity_geometries.rt`)

`rattle_parse_rgbe_hdr(ptr: u32, len: u32) -> u32` reads `len` **bytes** from a live input allocation (Section 1). Free the input after the call. `1` replaces the RGBE result slot; `0` rejects the input without replacing the previous image. Check the return value before using the slot.

The decoder accepts `#?RADIANCE` or `#?RGBE`, `FORMAT=32-bit_rle_rgbe`, a blank line, and two signed resolution axes. It handles raw/legacy and adaptive scanlines, normalizes axis order and direction, and caps the image at 67,108,864 pixels. Output runs top to bottom, left to right, in linear RGBA: each RGB byte is multiplied by `2^(E-136)` (black for E=0), alpha is 1.

- `rattle_rgbe_width() -> u32`, `rattle_rgbe_height() -> u32`: pixel dimensions.
- `rattle_rgbe_data_ptr() -> u32`: borrowed byte offset into `memory`; do not free it.
- `rattle_rgbe_data_len() -> u32`: `4 * width * height` **f32 elements**, not bytes. Copy with `new Float32Array(w.memory.buffer, w.rattle_rgbe_data_ptr(), w.rattle_rgbe_data_len()).slice()` before another successful parse, clear, or memory growth.
- `rattle_rgbe_clear() -> u32`: releases the slot and returns `1`, even if empty. All four accessors return zero when empty.
- `test_v04_parity() -> u32`: `1` if the pure-Rattle parity group (math, curves, geometry, shapes and RGBE) passes, otherwise `0`. Does not replace the RGBE slot.

## 13. Pure-Rattle engine crates

### `rattle_sort_splats(xyz_ptr: u32, count: u32, vx: f32, vy: f32, vz: f32, vw: f32, near: f32, far: f32, out_ptr: u32) -> u32`

Reserve **two non-overlapping regions** with `rattle_alloc` (Section 1). The input is `count` packed XYZ triples (`12 * count` bytes of `f32`); the output must hold `count` zero-based indices (`4 * count` bytes of `u32`). Both pointers are byte offsets. The caller must supply aligned, live allocations of sufficient size; arbitrary nonzero pointers are not validated.

`splat_sort.rt` computes `depth = -(vx*x + vy*y + vz*z + vw)` using the view matrix's Z row (column-major elements 2, 6, 10, 14). It keeps finite depths in the **inclusive** interval `[near, far]` and performs a stable back-to-front radix sort. The return value is the visible count. Only that prefix of the output is written. Zero also results from an empty input, a null pointer or overflow of `3 * count`.

Reacquire `memory.buffer` after allocating and after sorting: either may grow memory. Copy the valid prefix with `new Uint32Array(w.memory.buffer, out_ptr, visible).slice()` before freeing each allocation with its original byte size. When using one `16 * count` byte block, set `out_ptr = xyz_ptr + 12 * count` and free only the base pointer. There is no result slot to clear.

### Self-tests

- `test_crates_a() -> u32` checks splat sorting, meshlets, navigation paths and crowd simulation.
- `test_crates_b() -> u32` checks animation graphs, blending, IK, particle effects and XPBD soft bodies.

Both return `1` on success and `0` on failure. These are tests of the Rattle implementations, not renderer or browser tests.

## 14. General-purpose SoA scene, SIMD frustum culling, QBVH queries and indirect draw packing (`soa_scene.rt`, `indirect_gpu.rt`, `qbvh.rt`)

All host pointers are validated against live `rattle_alloc` buffers; arbitrary, stale or overlapping input/output pointers are rejected without modifying state. Scene handles are 1-based (`0` is invalid).

### Managed SoA scenes

- `rattle_soa_create(capacity: u32) -> u32`: allocates a persistent `SoaScene` + `IndirectFrameBuilder` (capacity capped at `1,000,000`). Returns a 1-based scene handle, or `0` on failure.
- `rattle_soa_destroy(scene_id: u32) -> u32`: releases the scene handle (`1` if live, `0` otherwise).
- `rattle_soa_spawn(scene_id: u32, parent: u32, mesh_id: u32, material_id: u32, local_radius: f32) -> i32`: spawns an entity (`parent = 0xFFFFFFFF` for a root) and returns its dense slot index (`>= 0`), or `-1` on failure.
- `rattle_soa_despawn(scene_id: u32, index: u32) -> u32`: detaches immediate children and recycles `index` (`1` on success, `0` if dead/invalid).
- `rattle_soa_set_parent(scene_id: u32, index: u32, parent: u32) -> u32`: reparents `index` (`0xFFFFFFFF` for root), rejecting cycles (`1` on success, `0` otherwise).
- `rattle_soa_set_transform(scene_id: u32, index: u32, px: f32, py: f32, pz: f32, qx: f32, qy: f32, qz: f32, qw: f32, sx: f32, sy: f32, sz: f32) -> u32`: writes finite TRS values and marks the slot dirty.
- `rattle_soa_set_meta(scene_id: u32, index: u32, visible: u32, mesh_id: u32, material_id: u32, local_radius: f32, r: f32, g: f32, b: f32, a: f32) -> u32`: updates visibility, mesh/material IDs, nonnegative finite bounding radius and linear RGBA tint.
- `rattle_soa_apply_deltas(scene_id: u32, ptr: u32, count: u32) -> i32`: applies `count` packed 36-byte records (`[index: u32, px, py, pz, qx, qy, qz, qw: f32, flags: u32]`, where bit 0 = update rotation, bit 1 = update visibility, bit 2 = visibility value). Returns changed count (`>= 0`) or `-1` on invalid input.
- `rattle_soa_set_meshes(scene_id: u32, ptr: u32, count: u32) -> u32`: registers `count` 12-byte `MeshArchetype` records (`[index_count: u32, first_index: u32, base_vertex: i32]`, `index_count > 0`). Pass `count = 0` to clear.
- `rattle_soa_update_and_cull(scene_id: u32, planes_ptr: u32, num_materials: u32) -> i32`: reads 6 frustum planes (`24 × f32` = `96` bytes, `[nx, ny, nz, d]` per plane), runs `SoaScene::update_world_matrices()` and `cull_frustum_4wide()`, and when `num_materials > 0` and meshes are registered also runs `IndirectFrameBuilder::build()`. Returns visible count (`>= 0`) or `-1` on error.

Borrowed views (reacquire `memory.buffer` after any allocating call; never pass to `rattle_free`):

- `rattle_soa_visible_ptr(scene_id: u32) -> u32`, `rattle_soa_visible_len(scene_id: u32) -> u32`: `u32` visible entity indices.
- `rattle_soa_world_matrices_ptr(scene_id: u32) -> u32`, `rattle_soa_world_matrices_len(scene_id: u32) -> u32`: `f32` elements (`16 * slot_count`).
- `rattle_soa_instances_ptr(scene_id: u32) -> u32`, `rattle_soa_instances_byte_len(scene_id: u32) -> u32`: 96-byte `GpuInstanceTransform` records (byte length).
- `rattle_soa_commands_ptr(scene_id: u32) -> u32`, `rattle_soa_commands_count(scene_id: u32) -> u32`: 20-byte `DrawIndexedIndirectCmd` records (command count).

### 4-wide QBVH spatial queries (`qbvh.rt`)

- `rattle_soa_qbvh_build(scene_id: u32) -> i32`: updates world matrices and builds a 4-wide QBVH over all alive, visible entities in `scene_id`. Returns primitive count (`>= 0`) or `-1` on invalid handle.
- `rattle_soa_qbvh_raycast(scene_id: u32, ox: f32, oy: f32, oz: f32, dx: f32, dy: f32, dz: f32, out_t_ptr: u32) -> i32`: returns the closest hit entity index (`>= 0`) or `-1` on miss/invalid ray. When `out_t_ptr != 0` (live 4-byte allocation), writes the hit `f32` distance (`+Infinity` on miss).
- `rattle_soa_qbvh_raycast_batch(scene_id: u32, rays_ptr: u32, count: u32, out_ids_ptr: u32, out_t_ptr: u32) -> i32`: casts `count` packed 24-byte rays (`[ox, oy, oz, dx, dy, dz]`) against the QBVH, writing `i32` entity indices (`-1` on miss) to `out_ids_ptr` and optional `f32` hit distances to `out_t_ptr` (`0` skips distances). All input and output ranges must be live and disjoint. Returns hit count (`>= 0`) or `-1` on error.
- `rattle_soa_qbvh_query_box(scene_id: u32, min_x: f32, min_y: f32, min_z: f32, max_x: f32, max_y: f32, max_z: f32) -> i32`: collects all visible entity indices whose world AABB overlaps the closed box `[min, max]`. Returns hit count (`>= 0`) or `-1` on error.
- `rattle_soa_qbvh_hits_ptr(scene_id: u32) -> u32`, `rattle_soa_qbvh_hits_len(scene_id: u32) -> u32`: borrowed `u32` entity indices from the last box query.

### Stateless SIMD sphere culling

- `rattle_cull_spheres(planes_ptr: u32, spheres_ptr: u32, count: u32, out_mask_ptr: u32) -> i32`: tests `count` packed `[cx, cy, cz, r]` `f32` spheres (`16 * count` bytes) against 6 `[nx, ny, nz, d]` planes (`96` bytes) using 4-wide WASM SIMD128, writing `count` bytes (`1` visible, `0` culled) to a strictly disjoint live output range `out_mask_ptr`. Negative radii are always marked visible (`1`); non-finite spheres are marked `0`. Returns visible count (`>= 0`) or `-1` on invalid/overlapping ranges.
- `rattle_mat4_mul_batch_simd(units_ptr: u32, unit_count: u32, locals_ptr: u32, local_count: u32, jobs_ptr: u32, job_count: u32, out_ptr: u32, out_count: u32) -> i32`: evaluates `job_count` indexed 4×4 column-major `f32` matrix products via WASM SIMD128 (`f32x4`). Each job is 3 `u32`s `[unit_idx, local_idx, out_idx]`; `local_idx == 0xffffffff` copies `units[unit_idx]` directly into `out[out_idx]`. Validates all index bounds before writing; returns `job_count` on success or `-1` on invalid ranges/indices.

## 15. Batched skeletal hierarchy and skin palette evaluation (`alo_rig.rt`, `skinning.rt`)

Rig handles are 1-based (`0` is invalid). All input/output ranges are validated against live `rattle_alloc` buffers and failed calls do not partially mutate output.

- `rattle_rig_create(parents_ptr: u32, local_mats_ptr: u32, inv_bind_ptr: u32, bone_count: u32) -> u32`: builds a `HierarchyRig` (`1..=65,536` bones). `parents_ptr` holds `bone_count` `i32` parent indices (`-1` = root). `local_mats_ptr` (`0` = identity) and `inv_bind_ptr` (`0` = auto-invert initial world matrices) hold `bone_count * 16` column-major `f32`s. Returns a 1-based rig handle, or `0` on failure.
- `rattle_rig_destroy(rig_id: u32) -> u32`: frees the rig (`1` if live, `0` otherwise).
- `rattle_rig_set_locals(rig_id: u32, mats_ptr: u32, start_bone: u32, count: u32) -> u32`: updates `count` local 4×4 matrices (`64 * count` bytes) starting at `start_bone`.
- `rattle_rig_set_trs(rig_id: u32, trs_ptr: u32, start_bone: u32, count: u32) -> u32`: updates `count` local bone transforms from packed 40-byte TRS records (`[px, py, pz, qx, qy, qz, qw, sx, sy, sz]`).
- `rattle_rig_update(rig_id: u32) -> u32`: runs `HierarchyRig::update_world_matrices()`, computes `world[i] * inv_bind[i]` for every bone, and updates both borrowed buffers. Returns `bone_count`, or `0` on failure.
- `rattle_rig_pack_palette(rig_id: u32, map_ptr: u32, map_len: u32, out_ptr: u32) -> u32`: gathers `map_len` `u32` bone indices from the latest skin matrices into a disjoint `out_ptr` (`map_len * 64` bytes), or into the rig's internal palette slot when `out_ptr == 0`. Returns `map_len`, or `0` on failure.
- `rattle_rig_world_ptr(rig_id: u32) -> u32`, `rattle_rig_world_len(rig_id: u32) -> u32`: borrowed `f32` world matrices (`16 * bone_count`).
- `rattle_rig_palette_ptr(rig_id: u32) -> u32`, `rattle_rig_palette_len(rig_id: u32) -> u32`: borrowed `f32` skin matrices (`16 * palette_count`).
- `rattle_skin_eval_batch(world_ptr: u32, inv_bind_ptr: u32, bone_count: u32, bone_map_ptr: u32, palette_count: u32, bind_pair_ptr: u32, out_ptr: u32) -> u32`: stateless batch skinning computing `bind_inv * world[idx] * inv_bind[idx] * bind` into a disjoint `out_ptr` (`palette_count * 64` bytes). `bone_map_ptr == 0` uses `0..palette_count`; `bind_pair_ptr == 0` omits the bind-matrix pair (`128` bytes = `bind_inv[16]` followed by `bind[16]`). Returns `palette_count`, or `0` on failure.

## 16. Meshlet cluster / LOD hierarchy builder and cut selector (`meshlet.rt`)

Single borrowed result slot. `MeshletBuilder.build()` copies results into owned JS arrays and clears the slot in `finally`.

- `rattle_meshlet_build(pos_ptr: u32, pos_floats: u32, idx_ptr: u32, idx_count: u32, max_verts: u32, max_tris: u32) -> i32`: builds a crack-free spatial patch + multi-LOD meshlet hierarchy from packed XYZ `f32` positions (`pos_floats = 3 * vertex_count`) and optional `u32` triangle indices (`idx_ptr == 0 && idx_count == 0` uses sequential `0..vertex_count`). Zero `max_verts`/`max_tris` selects portable defaults (`64`, `124`). Returns total meshlet count (`>= 0`) or `-1` on invalid input/buffers without replacing the previous slot.
- `rattle_meshlet_count() -> u32`, `rattle_meshlet_lod_count() -> u32`: meshlet count and LOD level count.
- `rattle_meshlet_headers_ptr() -> u32`, `rattle_meshlet_headers_len() -> u32`: borrowed `15 * meshlet_count` 32-bit words per meshlet: `[vertex_offset: u32, vertex_count: u32, triangle_offset: u32, triangle_count: u32, bound_cx: f32, bound_cy: f32, bound_cz: f32, bound_r: f32, cone_ax: f32, cone_ay: f32, cone_az: f32, cone_cutoff: f32, lod_level: u32, parent_error: f32, cluster_error: f32]`.
- `rattle_meshlet_vertices_ptr() -> u32`, `rattle_meshlet_vertices_len() -> u32`: borrowed `u32` meshlet vertex remapping table.
- `rattle_meshlet_triangles_ptr() -> u32`, `rattle_meshlet_triangles_len() -> u32`: borrowed `u8` local triangle indices.
- `rattle_meshlet_select_cut(cx: f32, cy: f32, cz: f32, proj_scale: f32, error_px: f32, backface_cull: u32) -> i32`: runs `select_meshlet_cut` for an object-space camera position. Returns selected meshlet count (`>= 0`) or `-1` on error/empty slot.
- `rattle_meshlet_cut_ptr() -> u32`, `rattle_meshlet_cut_len() -> u32`: borrowed `u32` selected meshlet indices.
- `rattle_meshlet_clear() -> u32`: idempotent clear returning `1`.

## 17. XPBD tetrahedral soft-body solver (`softbody.rt`)

Soft-body handles are 1-based (`0` is invalid). All getters return borrowed slices refreshed on creation, state sync, regrow, and step.

- `rattle_softbody_create_box(nx: u32, ny: u32, nz: u32, spacing: f32, ox: f32, oy: f32, oz: f32, edge_comp: f32, vol_comp: f32, max_stretch: f32) -> u32`: builds a 5-tetrahedra-per-cell conforming box (`0..=64` per axis) shifted by `(ox, oy, oz)`. Returns a 1-based handle, or `0` on failure.
- `rattle_softbody_destroy(id: u32) -> u32`: releases the handle (`1` if live, `0` otherwise).
- `rattle_softbody_set_params(id: u32, gx: f32, gy: f32, gz: f32, floor_y: f32, restitution: f32, damping: f32, substeps: u32, iterations: u32) -> u32`: updates gravity, floor plane, bounce restitution, damping, substeps (`1..=256`), and solver iterations (`1..=256`).
- `rattle_softbody_set_state(id: u32, pos_ptr: u32, vel_ptr: u32, inv_mass_ptr: u32, vert_count: u32) -> u32`: updates finite vertex positions (`12 * vert_count` bytes), velocities (`12 * vert_count` bytes), and nonnegative inverse masses (`4 * vert_count` bytes). Any `0` pointer skips that stream.
- `rattle_softbody_set_spheres(id: u32, ptr: u32, count: u32) -> u32`: replaces collision spheres with `count` 16-byte `[cx, cy, cz, radius]` records (`count = 0` clears).
- `rattle_softbody_regrow(id: u32) -> u32`: clears torn flags on all edges and tetrahedra.
- `rattle_softbody_step(id: u32, dt: f32) -> u32`: advances the XPBD simulation by `dt >= 0` and refreshes all readout buffers (`1` on success, `0` on failure).
- `rattle_softbody_volume(id: u32) -> f32`: returns total signed volume of untorn tetrahedra (`0.0` if invalid).
- `rattle_softbody_positions_ptr(id: u32) -> u32`, `rattle_softbody_positions_len(id: u32) -> u32`: borrowed `3 * vert_count` `f32` positions.
- `rattle_softbody_velocities_ptr(id: u32) -> u32`, `rattle_softbody_velocities_len(id: u32) -> u32`: borrowed `3 * vert_count` `f32` velocities.
- `rattle_softbody_torn_edges_ptr(id: u32) -> u32`, `rattle_softbody_torn_edges_len(id: u32) -> u32`: borrowed `u8` (`0`/`1`) edge tear flags.
- `rattle_softbody_torn_tets_ptr(id: u32) -> u32`, `rattle_softbody_torn_tets_len(id: u32) -> u32`: borrowed `u8` (`0`/`1`) tetrahedron tear flags.

## 18. NavMesh builder, A* + funnel pathfinding and crowd steering (`navmesh.rt`)

NavMesh handles are 1-based (`0` is invalid).

- `rattle_nav_build(pos_ptr: u32, pos_floats: u32, idx_ptr: u32, idx_count: u32, max_slope_cos: f32) -> u32`: welds exact XYZ vertices, filters triangles with `normal.y >= max_slope_cos * |normal|`, builds half-edge polygon adjacency, and returns a 1-based handle (`0` on failure). Pass `idx_ptr == 0 && idx_count == 0` for non-indexed triangles.
- `rattle_nav_destroy(id: u32) -> u32`: releases the navmesh handle (`1` if live, `0` otherwise).
- `rattle_nav_poly_count(id: u32) -> u32`: number of walkable triangles.
- `rattle_nav_poly_verts_ptr(id: u32) -> u32`: borrowed `3 * poly_count` `u32` welded vertex indices into the input vertex buffer.
- `rattle_nav_poly_neighbors_ptr(id: u32) -> u32`: borrowed `3 * poly_count` `i32` neighbor polygon indices (`-1` = boundary wall).
- `rattle_nav_find_nearest(id: u32, x: f32, y: f32, z: f32) -> i32`: returns nearest polygon index (`>= 0`) or `-1`.
- `rattle_nav_find_path(id: u32, sx: f32, sy: f32, sz: f32, gx: f32, gy: f32, gz: f32) -> i32`: runs A* + string-pulling funnel + visibility shortcut, populating the path buffer and returning waypoint count (`>= 0`, `0` if unreachable) or `-1` on invalid input.
- `rattle_nav_path_ptr(id: u32) -> u32`, `rattle_nav_path_len(id: u32) -> u32`: borrowed `3 * waypoint_count` `f32` XYZ waypoints.
- `rattle_nav_step_crowd(nav_id: u32, agents_ptr: u32, count: u32, dt: f32) -> i32`: steps `count` packed 44-byte agents (`[px, py, pz, vx, vy, vz, dvx, dvy, dvz, radius, max_speed]` `f32`) in-place using reciprocal velocity avoidance (`step_crowd_agents`). When `nav_id > 0`, moved agents are also projected back onto the nearest triangle of `nav_id`. Returns `count` (`>= 0`) or `-1` on invalid handle/input.

## 19. Blood-native WASM SIMD128 primary backend (`wasm/threert_blood.wasm`)

`wasm/threert_blood.wasm` is a standalone, zero-`unsafe`, import-free (`WebAssembly.Module.imports === []`) Blood WASM SIMD128 binary (**87 function exports + `memory`, 88 exports total, 312.5 KB**) that enables full `bloodOnly: true` operation without fetching `threert_engine.wasm`. Every hot kernel is verified `@budget(max_heap_allocs: 0)` and operates on caller-managed slabs allocated via `blood_alloc(bytes, align) -> ptr` and released via `blood_free(ptr, bytes)`.

- **Compile-once module sharing:** `initBloodEngine()` compiles `threert_blood.wasm` via `WebAssembly.compileStreaming`, coalesces concurrent calls, and caches the `WebAssembly.Module` retrievable via `getCompiledBloodModule()` (or `ensureCompiledBloodModule()` from `three-rattle/blood`). Passing that `WebAssembly.Module` into `initBloodEngine(mod)` inside Web Workers instantiates with zero HTTP fetches.
- **Slice ABI convention:** Blood slice parameters cross the WASM boundary as `(ptr: u32, len: u32)` element-count pairs (matching Blood's `wasm32` FFI).
- **Scene, culling, skinning & math:** `blood_cull_spheres`, `blood_cull_spheres_soa`, `blood_cull_spheres_f64`, `blood_mat4_mul_batch`, `blood_mat4_mul_contig`, `blood_trs_to_mat4_batch`, `blood_pack_instances_trs`, `blood_radix_sort_u32`, `blood_pack_mat4_masked`, `blood_skin_eval_batch`, `blood_skin_eval_contig`, `blood_rig_update`, `blood_rig_pack_palette`, `blood_soa_update_and_cull`, `blood_soa_cull_cached`, `blood_eval_easing`, `blood_oklab_lerp_rgb`, `blood_f32_to_f16`, `blood_f32_to_f16_cell`.
- **Contiguous skinning:** `blood_skin_eval_contig(worldPtr, worldLen, invPtr, invLen, count, outPtr, outLen) -> u32` writes `out[i] = world[i] × inv_bind[i]` for `0 ≤ i < count`. Each slice must span at least `16 × count` floats (column-major 4×4 matrices); output must not overlap either input. Returns `count`, or `0` for an empty palette or a short slice. Use `blood_skin_eval_batch` for reordered bones or non-identity bind transforms.
- **Textures, IBL, HDR & bakes:** `blood_decode_bc` (BC1/3/4/5), `blood_gen_brdf_lut`, `blood_gen_pmrem_face`, `blood_parse_rgbe_hdr`, `blood_finish_atlas_filter`, `blood_surface_relief_sun`, `blood_surface_relief_raster`.
- **Orbital atmosphere, clouds, stars & terrain:** `blood_atmo_generate_luts`, `blood_clouds_generate_shape_3d`, `blood_clouds_generate_detail_3d`, `blood_clouds_generate_curl_2d`, `blood_clouds_generate_weather_2d`, `blood_sky_generate_stars`, `blood_terrain_build_curved_grid`.
- **Spatial, splats, softbody & 3D navigation:** `blood_sort_splats`, `blood_aabb_raycast_batch`, `blood_aabb_query_box`, `blood_qbvh_build`, `blood_qbvh_raycast_batch`, `blood_qbvh_query_box`, `blood_softbody_step_xpbd`, `blood_nav_find_nearest`, `blood_nav_step_crowd`.
- **2D Grid Nav, Crowd Steering & Binary Packs (`three-rattle/grid-nav`, `crowd2d`, `bpack`):** `blood_grid_los`, `blood_jps_find_path`, `blood_lazy_theta_find_path`, `blood_edt_2d`, `blood_pibt_step`, `blood_orca_batch`, `blood_social_force_batch`, `blood_land_crowd_step`, `blood_bpack_validate`, `blood_bpack_lookup_path`, `blood_bpack_batch_exists`.
- **Animation, particles & tactical simulation:** `blood_pose_live`, `blood_pose_blend`, `blood_pose_gather`, `blood_pose_frame`, `blood_ala_pose_frame`, `blood_sync_skins_batch`, `blood_batch_modelview_and_motion`, `blood_particle_step_soa`, `blood_particle_step_emitter_soa`, `blood_bolt_build_strand`, `blood_space_path_search`, `blood_stamp_land_fog`, `blood_pack_fog_u8`, `blood_terrain_height_batch`, `blood_terrain_strike_batch`, `blood_ai_bake_threat_grid`, `blood_ai_score_targets`, `blood_state_hash`, `blood_lockstep_step`, `blood_supplied_worlds`, `blood_orbit_step`, `blood_conquest_hyperlane_route`, `blood_conquest_production_step`, `blood_conquest_autoresolve`, `blood_alo_inspect`, `blood_alo_deinterleave`, `blood_alo_strip_positions`, `blood_ala_inspect`, `blood_ted_inspect`, `blood_meg_inspect`.
