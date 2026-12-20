# three.rt

**`three-rattle` · 1.0.0 · MIT · Node.js 22+ for tools and demo**

A standalone 3D engine with a Three.js-style API. Rattle (`.rt`) handles geometry, asset parsing, math and scene processing. Browser ES modules connect an import-free WASM SIMD128 build to WebGPU or WebGL2. The same source also builds a native x86-64 Linux verification runner and software renderer.

No Three.js dependency. The root, `webgpu`, `webgl2` and `scene` entries share **616 runtime exports** with strict TypeScript declarations: **419/419 Three.js r169 core names**, 73 additional loaders, controls, utilities and WebGPU/Rattle/orbital bindings, 11 JSM extras, 84 TSL shader exports and 29 values from six portable 3D engine crates. Export coverage does not imply complete method, extension, rendering or behavioral compatibility. This is not a drop-in replacement for Three.js.

## Quickstart

```sh
npm install three-rattle
```

To try the included **Relay 07** scene without building anything, use Node.js 22 or newer:

```sh
npm --prefix node_modules/three-rattle run demo
# Or, from the root of the source release:
npm run demo
```

Open <http://127.0.0.1:8080/>. Switch the backend, tone map and camera controls in the on-screen panel. Use localhost or HTTPS for WebGPU.

### Browser ES modules + TypeScript

Use a bundler that resolves npm imports and `new URL(..., import.meta.url)` assets. Otherwise, serve the `src/` and `wasm/` directories as siblings and import from `./src/threejs_shim.mjs`. The example takes a canvas and **your own** binary glTF model URL; it returns a cleanup function.

```ts
import {
  Scene, PerspectiveCamera, HemisphereLight, GLTFLoader, PMREMGenerator,
  AgXToneMapping, EffectComposer, createAutoRenderer, initRattleEngine,
} from 'three-rattle';

export async function show(canvas: HTMLCanvasElement, model: URL) {
  await initRattleEngine(undefined, { required: true });
  const asset = await new GLTFLoader().loadAsync(model);
  const scene = new Scene().add(asset.scene, new HemisphereLight(0xffffff, 0x445566, 1));
  const camera = new PerspectiveCamera(50, 16 / 9, 0.1, 100);
  camera.position.set(0, 1, 5);
  camera.lookAt(0, 0, 0);

  // Both backends use a built-in procedural environment. Generate a CPU copy for inspection.
  const { levels, lut } = new PMREMGenerator().generate(32);
  console.log(levels.length, 'reflection mips;', lut.byteLength, 'BRDF lookup bytes');

  const renderer = await createAutoRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  const composer = new EffectComposer(renderer, {
    pmrem: true, ssao: true, bloom: true, toneMapping: AgXToneMapping,
  });
  composer.setSize(960, 540);
  const draw = () => { composer.render(scene, camera); };
  const unsubscribe = renderer.onContextRestored(draw);
  draw();
  return () => {
    unsubscribe();
    composer.dispose(); // also disposes the renderer
    scene.dispose();    // releases geometry, materials and their textures
  };
}
```

`initRattleEngine()` resolves `../wasm/threert_engine.wasm` relative to the engine module. To host it elsewhere, pass an explicit URL as the first argument. The npm asset export is `three-rattle/wasm`; serve it as `application/wasm`. Use `{ required: true }` to fail immediately instead of falling back to the smaller JavaScript feature set. Initialize before loading OBJ/GLB/ALO files, using the BC fallback decoders or taking borrowed WASM views.

See [the typed consumer](types/typecheck_consumer.ts), [declarations](types/index.d.ts) and [memory and loader ABI](src/ENGINE_WASM_ABI.md). The `three-rattle/scene`, `three-rattle/webgpu` and `three-rattle/webgl2` entries share the same class identities. `WebGLRenderer` aliases `WebGL2Renderer`. Use `await createAutoRenderer({ canvas })` or `await new WebGPURenderer({ canvas }).init()`; check `renderer.backend` before using WebGPU-only features. The old package-only `createWebGPU` export is no longer public.

### Modular imports

The seven focused entries expose subsets of the root module, not separate copies of its classes. They share `types/index.d.ts`, so editor suggestions may include root-only names. Import unrelated values from `three-rattle`.

| Import | Runtime exports | Purpose |
| --- | ---: | --- |
| `three-rattle/tsl` | 84 | Shader graphs, operators, inputs and node materials for GLSL and WGSL |
| `three-rattle/splats` | 3 | Binary Gaussian PLY, depth sorting and instanced splat clouds |
| `three-rattle/meshlet` | 3 | Meshlet construction, culling and screen-space LOD |
| `three-rattle/nav` | 3 | Navigation meshes, pathfinding and crowd steering |
| `three-rattle/animgraph` | 9 | State transitions, blend spaces, tweens, springs, camera rigs and IK |
| `three-rattle/vfx` | 9 | Particle graphs, emitters and CPU or WebGPU compute simulation |
| `three-rattle/softbody` | 2 | XPBD solver and tetrahedral lattices |

```ts
import { MeshBasicNodeMaterial, compileNodeMaterial, normalLocal } from 'three-rattle/tsl';
import { SoftBodyLattice } from 'three-rattle/softbody';
import { Mesh } from 'three-rattle';

const material = compileNodeMaterial(new MeshBasicNodeMaterial({ colorNode: normalLocal.abs() }));
const body = SoftBodyLattice.buildTetBox(2, 2, 2, .25);
const mesh = new Mesh(body.geometry, material);
body.step(1 / 60); // updates the mesh's geometry in place
// After the last draw: body.dispose(); material.dispose();
```

For `GaussianSplatCloud`, call `cloud.sort(camera)` before each draw. `SplatSorter` uses the attached WASM engine when available; pass `null` to force JavaScript. Its index view is reused on the next sort. WebGPU compute particles require a WebGPU renderer; CPU simulation is the default.

### Playing a clip

A `NumberKeyframeTrack` names the property it drives. Here the leading dot binds to the mixer's root, and `[y]` selects just one component of its position. Pass elapsed **seconds**, not a frame timestamp, to `update`.

```ts
import { AnimationClip, AnimationMixer, Group, LoopPingPong, NumberKeyframeTrack } from 'three-rattle';

const model = new Group();
const track = new NumberKeyframeTrack('.position[y]', [0, 1], [0, 2]);
const clip = new AnimationClip('lift', -1, [track]); // infer duration from keys
const mixer = new AnimationMixer(model);
mixer.clipAction(clip).setLoop(LoopPingPong, Infinity).play();
mixer.update(0.25); // model.position.y is now 0.5
mixer.stopAllAction(); // restore the initial pose
```

### Reading HDR pixels

`new RGBELoader().setDataType(FloatType).parse(bytes)` returns owned linear RGBA data as a `Float32Array`. The default output uses half-float `Uint16Array` words. RGBE uses the WASM decoder when attached and a JavaScript fallback otherwise. For EXR, `await new EXRLoader().parse(bytes)` works for both synchronous raw/RLE and asynchronous ZIP/ZIPS scanlines. These APIs return decoded image data; `loadAsync(url)` returns a texture instead.

## Atmosphere, clouds and orbital terrain

These synchronous generators prepare data for your own shaders. They don't add a sky renderer or a cloud ray marcher. Initialize WASM once, then bake outside the frame loop. For large tables consider a worker.

```ts
import {
  initRattleEngine, generateAtmosphereLuts, generateCloudVolumes,
  generateStarCatalog, buildCurvedTerrainGrid,
} from 'three-rattle';

await initRattleEngine(undefined, { required: true });
const sky = generateAtmosphereLuts({ planetId: 2 });
const clouds = generateCloudVolumes({ seed: 42, coverageBias: 0.1 });
const stars = generateStarCatalog(9096, 42);
const grid = buildCurvedTerrainGrid(129, 600, 6360, 20);
// Example: use sky.scattering and clouds.shape as 3D texture uniforms.
console.log(sky.scattering.width, clouds.shape.depth, stars.length / 8, grid.vertexCount);
```

- `generateAtmosphereLuts` defaults to Earth. Set `planetId` to 0–5 or supply `params` (25 floats, overrides the preset; see [Section 11](src/ENGINE_WASM_ABI.md)). `transW/transH` default to 256/64, `irrW/irrH` to 64/16 and `rSlices/muH/muSW/nuSlices` to 16/64/32/8. The `transmittance` and `irradiance` maps are 2D and `scattering` is `muSW * nuSlices` × `muH` × `rSlices`. All use clamp-to-edge RGBA16F. `dims` holds the eight dimensions; `raw` holds the same `Uint16Array` binary16 words as the texture images. The scattering model uses Bruneton-style packing with approximate higher orders.
- `generateCloudVolumes` returns repeat-wrapped linear RGBA8 `shape` and `detail` volumes plus `curl` and `weather` maps. `shapeSize`, `detailSize`, `curlSize` and `weatherSize` default to 64, 32, 128 and 256. `seed`, `coverageBias` and `anvilBias` default to zero. Volume edges accept 8–128, maps 8–4096.
- `generateStarCatalog(count = 9096, seed = 0)` returns eight floats per synthetic star: direction XYZ, linear RGB, magnitude and phase. `buildCurvedTerrainGrid(gridRes, outerRadius, planetRadius, altitude)` returns `vertices`, `indices`, `vertexCount` and `indexCount`. Use 2–340 vertices per side and consistent length units. The Y-up spherical surface packs XYZ, two UV pairs and a radial fraction per vertex.

Each helper returns owned JavaScript data and clears its WASM scratch group. Dispose textures after their last GPU use. For manual uploads use `Data3DTexture(data, width, height, depth, format, type)` with `UnsignedByteType`, `HalfFloatType` or `FloatType`. `float32ToFloat16Array` packs float data into binary16 words; `R16FFormat`, `RGBA16FFormat` and `RGBA32FFormat` specify channel layouts. Hardware support for float filtering varies.

## Programmable rendering

`ShaderMaterial` and `RawShaderMaterial` support custom attributes, grouped draws, render hooks, uniforms and extra passes on both backends. Supply GLSL for WebGL2 and WGSL for WebGPU. Group the sources with `simple({ name, vert, frag, wgsl })` and `renderer.registerShaderFamily(...)`, or use `renderer.shaderFamilies` (a `ShaderFamilyRegistry`) directly. The registry matches names, predicates or exact GLSL sources; it does not translate GLSL to WGSL.

Use an explicit `RenderTarget` (`WebGLRenderTarget` is an alias) for an offscreen pass, `DepthTexture` for sampled depth, and `PingPongTarget` to alternate history buffers. `FrameGraph` runs passes synchronously in order, with per-attachment clears. It restores the previous target and `autoClear` after `run()`. End the frame before awaiting WebGPU readback:

```ts
import { FrameGraph, RenderTarget, type Camera, type Renderer, type Scene } from 'three-rattle';

export async function sample(renderer: Renderer, scene: Scene, camera: Camera) {
  const target = new RenderTarget(64, 64, { samples: 4 });
  const graph = new FrameGraph();
  try {
    graph.beginFrame(renderer);
    try {
      graph.addPass({ target, clearColor: true, clearDepth: 1,
        execute(r) { r.render(scene, camera); } }).run();
    } finally { graph.endFrame(); }
    return await renderer.readRenderTargetPixelsAsync(target, 0, 0, 1, 1, new Uint8Array(4));
  } finally { target.dispose(); }
}
```

- **Compute and telemetry:** On `renderer.backend === 'webgpu'`, use `createStorageBuffer`, `writeBuffer` and `dispatchCompute` between `beginFrame()` and `endFrame()` to order compute and drawing in one submission. WebGL2 has no compute fallback. Inspect `renderer.capabilities` after initialization and `renderer.info.render` for per-frame calls, triangles, points and lines.
- **Textures:** `CompressedTexture`, `CompressedArrayTexture`, `DataArrayTexture` and `CanvasTexture` support mip, layer or canvas inputs. In the BC1–BC7 family, check `capabilities.compressedTextures` for device uploads (BC1/3/4/5/7). `decodeCompressedBlock` uses pure Rattle for BC1/3 → RGBA8 and unsigned RGTC (BC4 → R8, BC5 → RG8). BC7 needs hardware. BC2 has a format constant only; BC6 is not implemented.
- **Models and skinning:** `ALOLoader` uses the pure-Rattle ALO parser and returns owned submesh geometry, shader names, skin arrays, bone maps and model counts. `CompactSkinPalette` selects draw-local transforms from a larger hierarchy. `InstancedSkinAtlas` packs 24 bones per row (96 RGBA32F texels) and tracks dirty row ranges.
- **Views and ownership:** Pass `canvas: offscreenCanvas` from a worker or a DOM canvas on the main thread. Use `alpha: true` for transparent output; `preserveDrawingBuffer` is a WebGL2 context option. Explicit frames, programmable draws and transparent canvases use the direct path rather than automatic HDR post-processing. For shared assets, call `releaseSharedResources(renderer, scene)` before `scene.dispose({ shared: true })`. The default `scene.dispose()` recursively disposes owned resources; `recursive` overrides `shared`.
- **Primitives and picking:** `Points`, `Line`, `LineSegments` and `Sprite` join mesh draws. `Box3`, `Sphere`, `Plane`, `Frustum`, `Ray`, `Raycaster` and `Layers` support bounds checks and picking. Both camera types support view offsets and selectable clip depth.

## What's included

- **76 pure-Rattle `.rt` files**: 27 math modules, 45 core modules and 4 binary entry points. `wasm/threert_engine.wasm` has **131 function exports, 0 imports**, plus exported `memory`. [ABI Sections 12–13](src/ENGINE_WASM_ABI.md) cover Radiance RGBE decoding, splat sorting and the parity and engine-crate self-tests.
- **JSM extras:** `Font`, `FontLoader`, `TextGeometry`, `SVGLoader`, `FBXLoader`, `GLTFExporter`, `CSS2DObject`, `CSS2DRenderer`, `CSS3DObject`, `CSS3DSprite` and `CSS3DRenderer`. These support selected formats and features, not every upstream option.
- **Browser geometry:** paths, curves, shape triangulation, bevelled extrusions, polyhedra, typed and interleaved attributes, geometry utilities and scene helpers. Some generators run in JavaScript rather than crossing the WASM ABI. `EdgesGeometry` produces pairs of endpoints for `LineSegments`, not a triangle mesh.
- **Lighting and effects:** metallic/roughness PBR and physical materials, clearcoat, sheen, PMREM specular image-based lighting and split-sum BRDF LUT, 2048² directional shadows with nine-tap PCF, depth SSAO, HDR bloom, FXAA, ACES and AgX. WebGL2 post-processing requires float color buffers; the fallback does not guarantee pixel parity with WebGPU.
- **Assets:** OBJ, STL, PLY, RGBE HDR, scanline EXR, object/material JSON and glTF 2.0. The WASM GLB path reads embedded PNGs, skins and animation; JavaScript decodes joint and keyframe accessors. Use `GLTFLoader.parseAsync` or `GLTFLoaderV2` for the asynchronous JSON/GLB path. Draco and KTX2 require pluggable decoders via `setDRACOLoader` and `setKTX2Loader`; Meshopt uses `setMeshoptDecoder`. No third-party decoders are bundled. DDS parsing in Rattle is not a public browser loader.
- **Animation and scale:** GPU skinning with four bone influences per vertex (WebGL2: up to 56 bones), instancing, structure-of-arrays fleet culling, and WebGPU indexed indirect draws. WebGL2 translates command records to instanced draws. `AnimationMixer` supports property bindings, weighted actions, fades, time warping and additive tracks. Use named keyframe tracks with the mixer, not bare `sample` callbacks.
- **Host features:** Web Audio listeners, positional audio and analysis; map, drag, pointer-lock, transform, orbit, fly and trackball controls; WebXR session and tracked-space management. Browser permissions, devices, GPU features and secure-context requirements still apply.

## Measured performance

Historical fleet benchmark, **Windows 11 · Brave 159.0.8154.113 · GeForce RTX 3070 · Core i7-12700KF · 1440×810 · DPR 1 · 4× MSAA · 180 Hz**. Each run used 60 warm-up frames, 400 presented frames and a separate 120-frame synchronized burst. The two backend synchronization mechanisms differ; the table uses presented FPS and hardware GPU pass times.

| Instances (visible) | Backend | Presented FPS | 1% low | CPU submit p50 | GPU pass |
| --- | --- | ---: | ---: | ---: | ---: |
| 6,000 (4,935) | WebGPU | 180.0 | 178.6 | 0.605 ms | 0.948 ms |
| 6,000 (4,935) | WebGL2 | 180.0 | 178.4 | 0.505 ms | 0.922 ms |
| 10,000 (8,245) | WebGPU | 180.0 | 178.4 | 0.900 ms | 1.420 ms |
| 10,000 (8,245) | WebGL2 | 180.0 | 178.6 | 0.750 ms | 1.445 ms |

The largest scene drew 9,127,923 triangles in six batches. The measured WebGPU runtime payload was **94.2 KB gzipped** (WebGL2: 93.4 KB). This was the benchmark host's HTTP payload, **not** the size of the npm archive, all source files, or a guarantee for the current demo. WebGL2 rows reflect the v0.1.0 triple-buffered streaming + non-`flat` varying path (`649.4` / `386.8` synced FPS at 6k / 10k); the benchmark assets are not distributed here. A separate 360,120-triangle showcase recorded 180.0 FPS on WebGPU (`0.92 ms` GPU with PMREM IBL, 9-tap PCF shadows, SSAO, and Bloom) with no reported errors. Performance on other GPUs, OSes and mobile devices has not been established.

## Verification & Trust Boundaries

- **Package checks:** 234/234 tests across ten staged Node files. They exercise the real WASM ABI, synthetic assets, animation, simulated audio/XR, JSM extras, method fixtures, all seven modular imports and **616/616 JS↔TS value exports** on each of the four main entries. A separate consumer imports the unpacked npm archive and compiles under strict TypeScript.
- **Live GPU matrix:** Windows 11 · GeForce RTX 3070 · Brave 159.1.101.67, Chrome 159.0.8154.108, Edge 159.0.4402.72 and Firefox 162.0.1. **544/544 pixel assertions** across all eight WebGPU and WebGL2 combinations (68/68 each), 0 console/page/GPU errors and 0 leaked GPU resources after disposal. Safari, macOS/Metal, Linux browsers, mobile devices and AMD/Intel GPUs remain untested.
- **Separate GPU suites:** TSL produced **29/29 byte-identical RGBA pairs** across the backends. Other checks covered Gaussian splats, meshlets, WebGPU compute VFX and XPBD soft bodies. The Brave v0.4 suite passed **178/178** fog/skybox/LOD/lines/clipping/MRT/CubeCamera assertions and v0.5 passed **228/228** material/physical/map/shadow/morph/BatchedMesh assertions. These suites are not part of the eight-way count.
- **Native Linux:** `rt2rs` passed **24/24** test groups in each of `exact-soft-math` and `hw-math`. The native desktop `wgpu` host is not part of this browser/WASM package.
- **Abstract AnTT proofs:** [verify-antt/](verify-antt/) contains **22 modules** (21 proof modules + `Lib.antt`). AnTT admitted **168 declarations**. `antt-core --kernel proved` checked **5,845 kernel items** including dependencies with the native `nat` extension enabled; **98/98** inspected theorem reports say `axioms: none`. These are abstract `Nat` models, not proofs of executable `.rt` code, compiled MIR, WASM or GPU shaders.
- **Compiler trust:** `rt2rs` lowers a subset of Rattle to Rust and removes proof clauses. The build trusts that translation and `rustc`/LLVM. The last `stage0` check was **20 groups in 0.2.0** with `--unproved`, not the 1.0.0 suite. It did not discharge the source contracts.

### Rebuild and check a source release

Use Python 3, a recent stable Rust compiler with `wasm32-unknown-unknown` installed, Node.js 22+, npm and TypeScript (`tsc` on PATH). The shipped binary needs none of the build tools in the browser. Tests and CI are part of the source release, not the npm tarball.

```sh
npm run build:wasm
npm run typecheck
npm test
npm pack --dry-run
```

[Native build instructions](tools/rt2rs/README.md) cover both math modes. The optional self-hosted CI job uses the reviewed Rattle checkout symlinked as `rattle/`, with `antt` and `antt-core` on PATH and `RATTLE_ROOT` pointing at the checkout. It runs the unproved stage0 binary separately from the abstract proof checks.

## License and attribution

[MIT](LICENSE). Derived from the MIT-licensed core of [Eugene Hauptmann's `threers` v0.1.4](https://github.com/eugenehp/threers/tree/93657367499209cfab5c48750894cac27f996175). The upstream CMAA2 shader is not included. [Anthropic Rattle and AnTT](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56) are external Apache-2.0 toolchain references, not redistributed here. See [NOTICE](NOTICE).
