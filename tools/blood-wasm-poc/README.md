# three-rattle Blood WASM SIMD128 backend

This package builds [Blood 0.0.22](https://github.com/anomalyco/blood) sources into the import-free [`wasm/threert_blood.wasm`](../../wasm/threert_blood.wasm) used by `three-rattle/blood`. The binary has **87 exported functions** (engine kernels in [package.blood](package.blood) and runtime helpers) and one exported memory, **88 exports** in total.

The kernels cover culling, transforms, skinning, texture decoding, particle simulation, spatial queries, pathfinding, crowds, asset parsing, atmosphere and lighting. They use caller-owned slices; each slice becomes a byte pointer and an element count in the [TypeScript ABI](../../types/index.d.ts). [poc_tests.blood](poc_tests.blood) includes randomized property checks and `@budget(max_heap_allocs: 0)` checks, and [prove_kernels.txt](prove_kernels.txt) tracks the statically proved zero-checked kernels verified by `blood profile --prove`.

## Test and build from a source checkout

Run these commands at the repository root with Node.js 22+:

```sh
npm run test:blood    # Blood unit, property and allocation-budget tests
npm run test:prove    # Verify 0 checked bounds/overflow sites across WASM32 + native manifests
npm run build:blood   # Replace wasm/threert_blood.wasm with a release build
npm run test:abi      # Check both WASM binaries against their declarations
node tools/blood-wasm-poc/bench-vs-rust.mjs
```

- **Linux/macOS:** Put `blood` on `PATH` and provide the WebAssembly linker (`wasm-ld`) for `wasm32-unknown-unknown` builds. The [Node launcher](run-blood.mjs) invokes Blood directly.
- **Windows:** The launcher uses [build-wsl.ps1](build-wsl.ps1), which prefers native Blood and LLVM (tested toolchain: Blood 0.0.22 and LLVM 23) and falls back to WSL2 `Ubuntu-24.04` with Blood installed.

The npm package includes the compiled binary, not these compiler inputs or development tools.
