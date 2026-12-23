# `three-rattle` Blood WASM SIMD128 Proof of Concept (`tools/blood-wasm-poc/`)

An isolated [Blood `v0.0.19`](https://github.com/anomalyco/blood) → `wasm32-unknown-unknown --emit cdylib` (SIMD128) proof of concept implementing three hot `three-rattle` engine kernels with **zero `unsafe`** and **`@budget(max_heap_allocs: 0)`** verification:

- [cull.blood](cull.blood): `blood_cull_spheres` (AoS 4-wide SIMD128) + `blood_cull_spheres_soa` (contiguous SoA `v128.load`).
- [skin.blood](skin.blood): `blood_skin_eval_batch` (SIMD128 4×4 column-major skinning with SIMD finiteness pre-validation and identity-bind fast path).
- [bc_decode.blood](bc_decode.blood): `blood_decode_bc` (zero-allocation BC1/DXT1, BC3/DXT5, BC4/RGTC1, BC5/RGTC2 decoder into caller-owned output slice).
- [poc_tests.blood](poc_tests.blood): `@budget(max_heap_allocs: 0)` wrappers + 390 `verify.property` randomized parity trials.
- [bench-vs-rust.mjs](bench-vs-rust.mjs): Head-to-head bit-exact parity + interleaved throughput benchmark against pure JS and `wasm/threert_engine.wasm`.

## Build & Benchmark (Windows + WSL2 `Ubuntu-24.04` with `clang-20`/`lld-20`)

```powershell
.\tools\blood-wasm-poc\build-wsl.ps1 test
.\tools\blood-wasm-poc\build-wsl.ps1 build
.\tools\blood-wasm-poc\build-wsl.ps1 bench
```
