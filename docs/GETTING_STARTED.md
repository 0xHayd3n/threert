# Getting started with three.rt

For a working project, start with [the Vite + TypeScript example](../examples/vite-ts/). For an existing Three.js app, see [migration notes](THREEJS_MIGRATION.md). No Rust or Blood compiler is needed to use the bundled WASM.

## Run the starter

From the repository root, with Node 22.12+ and npm:

```sh
cd examples/vite-ts
npm install
npm run dev
```

Open the local URL Vite prints. Expect a rotating teal cube and the selected renderer in the corner. `npm run build` checks the types and writes `dist/`; `npm run preview` serves that build. The starter uses `file:../..` to test your checkout. When copying it elsewhere, replace that dependency with a local tarball or `three-rattle@1.1.0` once published. The starter itself is not in the npm package.

## Vanilla JS (ES modules)

From a checkout, save the following as `index.html` beside `src/` and `wasm/`, then run `python -m http.server 8080 --bind 127.0.0.1`. Visit `http://127.0.0.1:8080/`. For a static deployment, copy both directories from the package, retaining their relative layout. Serve `.mjs` as JavaScript and `.wasm` as `application/wasm`. Use localhost or HTTPS for WebGPU, not a file URL.

```html
<!doctype html>
<canvas width="640" height="360"></canvas>
<script type="module">
  import { BoxGeometry, Mesh, MeshBasicMaterial, PerspectiveCamera, Scene,
           createAutoRenderer, initRattleEngine } from './src/threejs_shim.mjs';

  await initRattleEngine(undefined, { mode: 'blood', required: true });
  const renderer = await createAutoRenderer({ canvas: document.querySelector('canvas') });
  renderer.setSize(640, 360);
  const scene = new Scene();
  const camera = new PerspectiveCamera(50, 640 / 360, 0.1, 100);
  camera.position.z = 4;
  const cube = new Mesh(new BoxGeometry(), new MeshBasicMaterial({ color: 0x38f5d7 }));
  scene.add(cube);
  renderer.setAnimationLoop(ms => {
    cube.rotation.set(ms * 0.0004, ms * 0.0007, 0);
    renderer.render(scene, camera);
  });
</script>
```

The renderer chooses WebGPU or WebGL2 independently of the CPU engine. Stop continuous rendering with `renderer.setAnimationLoop(null)` before disposing the scene and renderer.

## Vite + TypeScript: load WASM as a URL

`?url` returns a deployable asset URL, **not** a module or its exports. Include `vite/client` in `compilerOptions.types` and exclude `three-rattle` from `optimizeDeps` as in [vite.config.ts](../examples/vite-ts/vite.config.ts) to keep relative asset and worker paths intact.

```ts
import { initRattleEngine } from 'three-rattle';
import bloodUrl from 'three-rattle/blood-wasm?url';
import rattleUrl from 'three-rattle/wasm?url';

// Pick ONE initialization for the application, before constructing WASM objects.
await initRattleEngine(undefined, { mode: 'blood', blood: bloodUrl, required: true });
// await initRattleEngine(rattleUrl, { mode: 'auto', blood: bloodUrl, required: true });
// await initRattleEngine(rattleUrl, { mode: 'compat', required: true });
```

| Mode | What it does | Use it for |
| --- | --- | --- |
| `blood` (also `bloodOnly: true`) | Fetches only Blood; returns Blood exports. Pass the URL as **`blood`**, not the first argument. | Fast compute, resident buffers and scenes that don't need Rattle-only operations. |
| `auto` (default) | Loads Rattle at the first argument and tries Blood in parallel. Returns Rattle exports; `required` applies to Rattle. | Mixed workloads, including the compatibility ABI and optional acceleration. |
| `compat` | Loads only Rattle and detaches Blood, even if a Blood URL was supplied. | Rattle ABI consumers, e.g. the bundled self-tests, or comparing backends. |

With no explicit URLs the runtime resolves binaries relative to its modules. Vite may emit both assets even when only one is fetched. With `required: false`, check the result for `null`; only APIs with JS implementations can fall back. The attachment is shared by all modules. Dispose resident objects before switching; `await initRattleEngine(null)` detaches both. In Node, use `initBloodEngine(await WebAssembly.compile(bytes), { required: true })` from `three-rattle/blood` rather than fetching a local file URL.

## React: mount once and clean up

This client-side Vite example initializes WASM once per application. It handles unmount during async initialization, including React development-mode remounts. The static scene redraws on context restoration; recreate any raw device resources you allocated yourself there too.

```tsx
import { useEffect, useRef } from 'react';
import { BoxGeometry, Mesh, MeshBasicMaterial, PerspectiveCamera, Scene,
         createAutoRenderer, initRattleEngine } from 'three-rattle';
import bloodUrl from 'three-rattle/blood-wasm?url';

let ready: Promise<unknown> | undefined;
export function View() {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current!;
    let cancelled = false;
    let cleanup: (() => void) | undefined;
    async function mount() {
      ready ??= initRattleEngine(undefined, { mode: 'blood', blood: bloodUrl, required: true });
      await ready;
      if (cancelled) return;
      const renderer = await createAutoRenderer({ canvas });
      if (cancelled) { renderer.dispose(); return; }
      const scene = new Scene();
      const camera = new PerspectiveCamera(50, 16 / 9, 0.1, 100);
      camera.position.z = 4;
      const cube = new Mesh(new BoxGeometry(), new MeshBasicMaterial({ color: 0x38f5d7 }));
      cube.rotation.set(0.3, 0.6, 0);
      scene.add(cube);
      const draw = () => { renderer.setSize(640, 360); renderer.render(scene, camera); };
      const unsubscribe = renderer.onContextRestored(draw);
      cleanup = () => {
        unsubscribe();
        renderer.setAnimationLoop(null);
        scene.dispose();
        renderer.dispose();
      };
      draw();
    }
    mount().catch(error => { if (!cancelled) console.error(error); });
    return () => { cancelled = true; cleanup?.(); };
  }, []);
  return <canvas ref={ref} />;
}
```

`scene.dispose()` owns its assets by default. Use `scene.dispose({ shared: true })` and arrange a final owner for resources shared across views. Do not detach the global WASM engine in a component's cleanup.

## Reuse Blood memory

Run after Blood initialization. Allocate once, write directly into the resident columns, and call the kernels repeatedly. Views are borrowed: reacquire them after `memory.grow`, and use `.slice()` for data you need to keep after another frame or disposal.

```ts
import { BloodParticleBuffer, BloodMatrixBatch } from 'three-rattle/blood';

const particles = new BloodParticleBuffer(1024);
const matrices = new BloodMatrixBatch(1);
try {
  particles.life.fill(2); // seconds; other columns start at zero
  particles.vx.fill(1);
  for (const i of [0, 5, 10, 15]) matrices.a[i] = matrices.b[i] = 1;
  matrices.b[12] = 3; // column-major X translation
  for (let frame = 0; frame < 60; frame++) {
    const count = particles.step(1024, 1 / 60, 0.995, 0, -9.81, 0);
    if (count) matrices.a[12] = particles.px[particles.alive[0]];
    matrices.mul(); // writes matrices.out
  }
  console.log(matrices.out.slice());
} finally {
  matrices.dispose();
  particles.dispose();
}
```

Only the first `count` entries of `alive` are valid. A `SplatSorter` also owns reusable scratch: call `dispose()` when done. `SoftBodyLattice` keeps rest topology resident; call `markTopologyDirty()` after manual edits to connectivity or rest values. Pinning, unpinning and mass edits are detected automatically.

### Atmosphere tables without repeated work

```ts
import { generateAtmosphereLutsAsync } from 'three-rattle/blood';
const sky = await generateAtmosphereLutsAsync({ planetId: 0 });
// Once no longer used by your materials:
sky.transmittance.dispose(); sky.irradiance.dispose(); sky.scattering.dispose();
```

The synchronous root `generateAtmosphereLuts` and this helper share a four-entry cache per engine; each result owns fresh texture data. Set `cache: false` to bypass it. A browser worker receives the compiled Blood module without a second WASM fetch. Without a usable module worker (including ordinary Node or injected exports), the promise runs the computation locally and **can block that thread**. Use a smaller volume for previews. Packed width `muSW × nuSlices` cannot exceed 2,048; each table is limited to 4,194,304 texels.

## Naming & architecture glossary

| Term | Meaning |
| --- | --- |
| **three.rt** / **3RT** | Full project name and shorthand, covering browser and desktop components. |
| **`three-rattle`** | npm package: the JS/TS scene and renderer APIs, modular subpaths and two WASM assets. |
| **Blood** | Language and SIMD128 compute backend; `three-rattle/blood` exposes worker helpers and resident workspaces. |
| **Rattle** | Compatibility engine written in `.rt`, lowered through Rust to WASM by `rt2rs`. A `Rattle`-prefixed JS class may still dispatch to Blood. |
| **`threert_rhi`** | Separate native desktop rendering interface for DX12/Vulkan. It is not the WebGPU renderer or part of the npm tarball. |
