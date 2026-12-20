# rt2rs

Build from the package root with Python 3 and Rust 2021 tooling on PATH.
No Cargo dependencies are required. For WASM, install the `wasm32-unknown-unknown`
Rust target. See [the shared ABI](../../src/ENGINE_WASM_ABI.md).

```sh
python3 tools/rt2rs/rt2rs.py --engine  # wasm/threert_engine.wasm
python3 tools/rt2rs/rt2rs.py --math-mode exact-soft-math
tools/rt2rs/out/verify_runner_rt2rs_soft
python3 tools/rt2rs/rt2rs.py --math-mode hw-math
tools/rt2rs/out/verify_runner_rt2rs_hw
```

## What is lowered

The driver recursively mirrors `.rt` modules in `math`, `core`, `verify_runner` and `demo_scene`. The crate roots still select linked modules. It removes Rattle attributes, balanced contract clauses and stage0 allocator declarations, translates the move-on-hit/insert-on-miss loop to a labelled block, and adapts the binary entry point and byte streams. It is not an AnTT verifier or a general Rattle frontend.

- `exact-soft-math` (default): the native scalar source is byte-identical apart from removing `#![dialect(Rust)]`.
- `hw-math`: substitutes only the selected primitive bodies in `scalar.rt`. Rust `as` supplies saturating casts; native math uses the system math ABI because the float methods require `std`. LLVM can lower square roots to hardware; transcendental functions are library calls, **not** single CPU instructions. This models optimized lowering, not an actual self-hosted Rattle compiler run.

## WASM ownership

- `rattle_alloc/free` and `eaw_alloc/free` share a registry. Free host inputs after parsing, but never free a getter's borrowed pointer. Reacquire `memory.buffer` after calls that can grow memory.
- Section 11 LUT lengths count binary16 words. Cloud generators return byte counts, star generation returns a float count and terrain generation returns a vertex count. Copy the arrays, then call `atmo_clear`, `clouds_clear` or `sky_terrain_clear` for the corresponding group.
- OBJ, procedural geometry and walker mesh share a slot; GLB, hull maps and the bone palette are independent. Copy views before replacing their slot. Mesh indices are `Uint32Array`. Walker skin indices are **four `Uint16Array` elements per vertex**; weights are four `Float32Array` elements. Both lengths are element counts.
- GLB material and matrix writes return `1` on success, `0` for an invalid primitive or output buffer. They need 48 and 64 aligned bytes respectively. Hull maps accept sizes 1–4096. Segment counts are capped at 1024, icosahedron detail at 128.

