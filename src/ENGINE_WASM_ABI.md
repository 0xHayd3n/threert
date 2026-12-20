# `threert_engine.wasm` Shared C-ABI Contract (`src/` ↔ `tools/rt2rs/`)

`threert_engine.wasm` is compiled from our real Rattle `.rt` crates (`threers_math` + `threers_core`) via `rt2rs` (`rustc --target wasm32-unknown-unknown --crate-type cdylib -C opt-level=3 -C target-feature=+simd128 -C lto=fat`) to `wasm/threert_engine.wasm` (served at `/wasm/threert_engine.wasm`).

The module has **131 function exports, 0 imports**. The exported linear `memory` is separate (132 exports in total). The release package names the binary `threert_engine.wasm`.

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
