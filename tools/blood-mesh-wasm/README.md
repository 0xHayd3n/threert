# ThreeRT mesh tools · standalone Wasm32

Optional asset-processing module; no host imports, runtime package dependencies or rendering backend. Blood 0.0.22, target `wasm32-unknown-unknown`, `--emit cdylib`. Geometry, meshopt and KTX2 code adapted from [Fletch v0.1.0-beta.18](https://github.com/jonathanperis/fletch/tree/v0.1.0-beta.18), copyright (c) 2026 Jonathan Peris, [MIT](LICENSE-FLETCH). Zstandard is Blood's built-in `std.compress.zstd`. The frozen lockfile contains only the Blood `verify` test dependency.

## Build and verify

Run from `tools/blood-mesh-wasm` on Windows with `%USERPROFILE%\.blood\bin\blood.exe`, LLVM including `lld.exe` and the ASan runtime in `%USERPROFILE%\.llvm`, and Node 22.17+ (Node 22 with Wasm type reflection and `node:zlib` Zstd).

```powershell
node run-mesh-blood.mjs verify   # check, test, prove, build, ABI + smoke, install
node run-mesh-blood.mjs compare  # measure three release builds; do not change the installation
node run-mesh-blood.mjs smoke    # only the installed file and Node are required
node run-mesh-blood.mjs bench    # smoke + benchmark the installed file
```

Both `./build.ps1` and `node run-mesh-blood.mjs` also accept `check`, `test`, `prove` and `build`. `build` and `verify` install `../../wasm/threert_mesh.wasm` only after smoke checks. The runner enables `--experimental-wasm-type-reflection`, checks the entire export list and every parameter/result against the declarations below, and instantiates with `{}`. Each compilation uses its own disposable `.build-*` folder; no `out/` is needed. `.blood/` is Blood's local dependency and compilation cache.

`test` bypasses the verdict cache, runs all 25 tests in development, release, guard and ASan modes, then replays the eight native shrinking properties with `--seeds 0:64` in each mode (512 cases per mode). The script adds LLVM's `lib/clang/<version>/lib/windows` to the process PATH for ASan. For a focused run with Blood on PATH:

```powershell
$env:BLOOD_NO_VERDICT_CACHE = '1'
blood test --seeds 0:64 -k property:
blood test --guard
```

The wasm32 proof gate checks every name in `prove_kernels.txt` for a nonempty proof with no remaining checked sites. It covers 39 kernels (813 sites), not the entire program. Budget tests exercise QEM accumulation, projection and selection, vertex-plane reconstruction, all three filters, BC3 row flips and BC7 blocks with zero heap allocations.

## Measurements

Node 22.17.0, `--release`. Median of 21 interleaved samples after eight warmups per binary. One sample simplifies a 32×32 wavy grid (2,048 → 1,024 target triangles), decodes 16,384 16-byte meshopt vertices, parses a 256×256 Zstd RGBA8 KTX2 and decodes a 256×256 BC7 image covering all modes. Fixture creation, output checks, handle destruction and compilation are outside the timed interval. The runner verifies the decoded buffers and compares the QEM index count and BC7 checksum across runs. Times are machine-dependent.

| Flags | Raw bytes | gzip -9 bytes | Imports | Exports | Median ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`--opt 3`** | 316,694 | 113,502 | 0 | 40 | **3.305** |
| `--opt s --lto thin` | 252,040 | 95,992 | 0 | 40 | 3.977 |
| `--opt z --lto thin` | 248,404 | 94,925 | 0 | 40 | 4.609 |

Installed `--opt 3` for repeated asset processing: it was the fastest. The size-oriented builds saved 17,510 and 18,577 compressed bytes but took 20% and 39% longer respectively. The module is opt-in; these bytes are not part of the default engine load.

## Calling convention

- Instantiate with `await WebAssembly.instantiate(bytes, {})`, then call `instance.exports.__wasm_call_ctors()` once. `u64` is Wasm `i64`, a JS BigInt that may look signed. Keep all bits. Each nonzero `*_begin` result owns a typed box in that instance. Release it with the matching `*_destroy`, including after a failed read. `0n` means invalid input or failure. Stale, foreign-family and zero handles are rejected. No handle stores a borrowed caller range.
- `u32`/`i32` map to Wasm `i32`, `f32` to Wasm `f32`. **Every `[T]` expands in place to two `i32`s: byte pointer, element count** (not byte count except for `[u8]`). Supply disjoint aligned valid ranges from `blood_alloc(bytes, 16)` and free with `blood_free(ptr, bytes)`. Use `(0, 0)` for an omitted plane. Recreate JS typed arrays from `memory.buffer` after calls that can grow it. `mut` marks caller-owned output or in-place data. All multibyte elements are little-endian.
- All `u32` read, info, flip and destroy functions return **1 for success, 0 otherwise**. Counts, thresholds and radii return zero on an invalid handle or level. Read functions accept capacity at least as large as requested, writing only the used prefix; geometric normals and UVs may be omitted. All signed decoder functions return **1 for success**, negative for an error. `ktx2_validate` alone returns **0 for success**. Discard decode output on failure: stream errors may be detected after a partial write.

## Complete ABI

```text
memory : WebAssembly.Memory (wasm32, unshared)
__wasm_call_ctors() -> void
__blood_last_trap_ptr() -> i32
blood_alloc(bytes: i32, alignment: i32) -> i32
blood_free(ptr: i32, bytes: i32) -> void
```

### Geometry and LOD (14)

Positions and normals: `[x,y,z]` per vertex; UVs: `[u,v]`. Supply a nonempty complete XYZ plane, optional complete normals and UV planes, and nonempty zero-based `u32` triangle triples. Invalid plane lengths or indices reject the call. Missing attributes default to +Y and `(0,0)`. Nonfinite or degenerate faces are discarded; vertices are compacted. Output counts are vertices and **indices**, not floats and triangles. `mesh_lod_chain_level_counts` writes `[vertex_count,index_count]`. The same layouts apply to each level and the standalone result.

`target_tris` is a goal: topology constraints can stop early. `max_error` is area-weighted squared plane distance; negative disables the cap, NaN requests sanitation only. The decimator welds coincident positions for topology while retaining per-corner seam attributes. Boundary quadrics constrain silhouettes. Collapses reject link violations, duplicate faces and winding flips; rebuilt normals blend across seam splits when original normals have dot product above 0.85.

Level 0 is the sanitized source. Each distinct finite ratio in `(0,1)` generates an independent level from level 0, in descending order. The last threshold is zero. `radius` is measured from the AABB center. Pass camera XYZ, object-center XYZ and vertical FOV in degrees. Projection returns a fraction of viewport height clamped to `[0,100]`. `thresholds` are descending minimum fractions, one per level. `prev_lod` outside the array (e.g. `0xffffffff`) disables hysteresis; otherwise hysteresis is a relative margin clamped to `[0,0.5]` (suggested `0.08`). All level indices are zero-based.

```text
mesh_simplify_begin(positions: [f32], normals: [f32], uvs: [f32], indices: [u32], target_tris: u32, max_error: f32) -> u64
mesh_result_vertex_count(handle: u64) -> u32
mesh_result_index_count(handle: u64) -> u32
mesh_result_read(handle: u64, mut out_pos: [f32], mut out_nrm: [f32], mut out_uv: [f32], mut out_idx: [u32]) -> u32
mesh_lod_projected_fraction(cx: f32, cy: f32, cz: f32, ox: f32, oy: f32, oz: f32, radius: f32, fovy_deg: f32) -> f32
mesh_lod_select(thresholds: [f32], radius: f32, hysteresis: f32, cx: f32, cy: f32, cz: f32, ox: f32, oy: f32, oz: f32, fovy_deg: f32, prev_lod: u32) -> u32
mesh_lod_chain_begin(positions: [f32], normals: [f32], uvs: [f32], indices: [u32], ratios: [f32], max_error: f32) -> u64
mesh_lod_chain_count(handle: u64) -> u32
mesh_lod_chain_radius(handle: u64) -> f32
mesh_lod_chain_threshold(handle: u64, level: u32) -> f32
mesh_lod_chain_level_counts(handle: u64, level: u32, mut out_counts: [u32]) -> u32
mesh_lod_chain_read_level(handle: u64, level: u32, mut out_pos: [f32], mut out_nrm: [f32], mut out_uv: [f32], mut out_idx: [u32]) -> u32
mesh_result_destroy(handle: u64) -> u32
mesh_lod_chain_destroy(handle: u64) -> u32
```

### Meshopt (7)

EXT/KHR meshopt streams, versions 0 and 1. `mode_id`: 0 Attributes, 1 Triangles, 2 Indices (sequence). `filter_id`: 0 None, 1 Octahedral (stride 4 or 8), 2 Quaternion (8), 3 Exponential (positive multiple of 4). Only Attributes permit a nonzero filter. `meshopt_decode_filter` mutates decoded data in place; `meshopt_decode_buffer_view` decodes then applies the filter. All strides and vertex/index sizes are **bytes**. Vertex stride is 4–256, multiple of 4. Index stride is 2 or 4; triangle count parameter counts indices and must be divisible by 3. Output is `count * stride` bytes, capped at 64 MiB, 4,194,304 vertices or 16,777,216 indices. Choose a 4-byte index stride unless all indices fit in 16 bits.

The Wasm encoders return `bytes_*` handles. Vertex input is interleaved bytes and produces v0. Triangle input is a `u32` index array and produces v1; each triangle can be cyclically rotated without changing its winding. The native encoders also accept a wire version and support general index sequences.

| Code | Meshopt error |
| ---: | --- |
| -1 | InvalidHeader (including invalid channel) |
| -2 | UnsupportedVersion |
| -3 | InvalidParams (mode, filter, stride or count) |
| -4 | Truncated (including insufficient output) |
| -5 | TrailingData |
| -6 | OutputLimitExceeded |

```text
meshopt_decode_vertex(vertex_count: u32, vertex_size: u32, encoded: [u8], mut out: [u8]) -> i32
meshopt_decode_index(index_count: u32, index_size: u32, encoded: [u8], mut out: [u8]) -> i32
meshopt_decode_sequence(index_count: u32, index_size: u32, encoded: [u8], mut out: [u8]) -> i32
meshopt_decode_filter(filter_id: u32, count: u32, stride: u32, mut data: [u8]) -> i32
meshopt_decode_buffer_view(mode_id: u32, filter_id: u32, count: u32, stride: u32, encoded: [u8], mut out: [u8]) -> i32
meshopt_encode_vertex_begin(vertex_count: u32, vertex_size: u32, vertices: [u8]) -> u64
meshopt_encode_index_begin(indices: [u32]) -> u64
```

### KTX2 (11)

2D, one face, no volume or multi-layer arrays. Supports NONE (0) and per-mip ZSTD (2). At most 16,384 per dimension, 16 levels subject to the mip pyramid, and 128 MiB cumulative decompressed data or RGBA output. `ktx2_validate` runs the parser, including decompression; use `ktx2_parse_begin` alone when detailed failures are not needed. `ktx2_info` writes `[width,height,format_id,vk_format,is_srgb,orientation_y_up,level_count]`; `ktx2_level_info` writes `[width,height,byte_len]`. Read each level in its native format, supercompression removed. `ktx2_encode_begin` takes exactly one native-format mip; nonzero `use_zstd` and `y_up` enable compression and upward orientation respectively. It writes an explicit `KTXorientation` key and a data format descriptor, without reordering input pixels.

| ID | Format | Vulkan `vkFormat` | Native layout |
| ---: | --- | ---: | --- |
| 0 | Rgba8Unorm | 37 | RGBA8 |
| 1 | Rgba8Srgb | 43 | RGBA8 |
| 2 | Bc3Unorm | 137 | BC3 |
| 3 | Bc3Srgb | 138 | BC3 |
| 4 | Bc7Unorm | 145 | BC7 |
| 5 | Bc7Srgb | 146 | BC7 |
| 6 | Astc4x4Unorm | 157 | ASTC 4×4 |
| 7 | Astc4x4Srgb | 158 | ASTC 4×4 |

RGBA8 is tightly packed row-major `[R,G,B,A]` (`4 * width * height` bytes). Block layouts are row-major 4×4 blocks (`16 * ceil(width/4) * ceil(height/4)` bytes). `ktx2_decode_rgba` reads mip 0, without color-space conversion or implicit orientation correction. Both direct block decoders clip partial edges to the supplied dimensions. Reserved BC7 mode gives transparent black. ASTC is container-only. `ktx2_flip_y` toggles the orientation and flips all mips in place, or leaves every byte and flag unchanged on failure. BC7 and ASTC cannot be flipped; BC3 permits height ≤4 or a multiple of 4 **at every level**. The KVD key `KTXorientation` plus a NUL byte and `ru`/`rd` value identifies row direction; absent metadata defaults to down.

| Code | KTX2 error |
| ---: | --- |
| -1 | InvalidMagic |
| -2 | UnsupportedFormat (including ASTC CPU decode) |
| -3 | UnsupportedSupercompression |
| -4 | InvalidDimensions (including invalid orientation) |
| -5 | Truncated (including insufficient output) |
| -6 | OutOfBounds (offset, size or mip extent mismatch) |
| -7 | DecompressFailed |
| -8 | OutputLimitExceeded |
| -9 | InvalidHandle (`ktx2_decode_rgba`) |

```text
ktx2_validate(bytes: [u8]) -> i32
ktx2_parse_begin(bytes: [u8]) -> u64
ktx2_info(handle: u64, mut out_info: [u32]) -> u32
ktx2_level_info(handle: u64, level: u32, mut out_info: [u32]) -> u32
ktx2_level_read(handle: u64, level: u32, mut out: [u8]) -> u32
ktx2_flip_y(handle: u64) -> u32
ktx2_decode_rgba(handle: u64, mut out_rgba: [u8]) -> i32
ktx2_decode_bc3_rgba(width: u32, height: u32, blocks: [u8], mut out_rgba: [u8]) -> i32
ktx2_decode_bc7_rgba(width: u32, height: u32, blocks: [u8], mut out_rgba: [u8]) -> i32
ktx2_encode_begin(width: u32, height: u32, format_id: u32, mip0: [u8], use_zstd: u32, y_up: u32) -> u64
ktx2_destroy(handle: u64) -> u32
```

### Encoded bytes (3)

For any successful `*_encode_*begin`, allocate `bytes_len` bytes, read the exact payload with `bytes_read`, then call `bytes_destroy` once. Reading does not consume the box.

```text
bytes_len(handle: u64) -> u32
bytes_read(handle: u64, mut out: [u8]) -> u32
bytes_destroy(handle: u64) -> u32
```
