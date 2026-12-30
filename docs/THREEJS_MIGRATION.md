# Migrating a Three.js scene (r169 / r182)

Start with one representative scene. Keep its camera pose, assets, lights, canvas size, DPR and output settings fixed; record a reference image and frame time **before** changing imports. Run the [starter](../examples/vite-ts/) separately to check that the target browser can initialize a renderer.

The root has 626 runtime exports, including the 419 r169 core **names** tracked by this project. That is not a guarantee of behavior, pixel equivalence or support for every r182 addition. r182 is also a benchmark peer, not a dependency. Check [the declarations](../types/index.d.ts) and [package exports](../package.json) for the APIs you actually use.

## 1. Replace imports and boot explicitly

```diff
- import * as THREE from 'three';
- import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
- import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
- const renderer = new THREE.WebGLRenderer({ canvas });
+ import * as THREE from 'three-rattle';
+ import { GLTFLoader, OrbitControls } from 'three-rattle';
+ await THREE.initRattleEngine(undefined, { mode: 'auto', required: true });
+ const renderer = await THREE.createAutoRenderer({ canvas, antialias: true });
```

For Vite use [explicit WASM asset URLs](GETTING_STARTED.md#vite--typescript-load-wasm-as-a-url). Use `new THREE.WebGL2Renderer({ canvas })` when isolating a WebGL2 regression, or `await new THREE.WebGPURenderer({ canvas }).init()` for the async wrapper. Check `renderer.backend` before using WebGPU-only APIs. A renderer import path alone does not force a backend.

| Area | Usually carries over | What to verify |
| --- | --- | --- |
| Scene and math | `Object3D`, `Group`, `Scene`, cameras, vectors, matrices, `Raycaster`, layers | Camera clip convention (`camera.depthClip`), matrix updates, picking and grouped draw ranges. |
| Geometry and materials | `BufferGeometry`, typed attributes, standard primitives, `MeshBasicMaterial`, standard/physical materials, `InstancedMesh` | Mark modified attributes `needsUpdate`; compare shadow filters, material maps, environment, color space and exposure. |
| Assets and animation | `GLTFLoader`, OBJ/STL/PLY/HDR, keyframe tracks, `AnimationMixer`, skeletons | Test extensions, compression, texture transforms, morph targets and bone palettes with real assets. Do not mix class instances from two engines. |
| Shaders and helpers | `ShaderMaterial`, TSL subset, controls, `EffectComposer` | r182 `three/webgpu`, `three/tsl` and `three/addons/*` paths do not map wholesale. Raw GLSL is not WGSL. Check each pass and shader explicitly. |

Run the first port with ordinary meshes and `renderer.render(scene, camera)`. Resize both the renderer and `camera.aspect`/`camera.updateProjectionMatrix()`. Register `renderer.onContextRestored` for one-shot redraws or recreation of your own device buffers; keep the unsubscribe callback.

## 2. Move a large repeated mesh to an indirect stream

Keep `InstancedMesh.setMatrixAt` for modest counts. If CPU culling and packing dominate, `RattleSoaScene` stores transforms, mesh IDs and bounds in structure-of-arrays form. This example assumes an initialized engine, an existing `scene`, `camera` and `renderer`, and the namespace import above.

```ts
const count = 1024;
const soa = new THREE.RattleSoaScene({ capacity: count });
const box = new THREE.BoxGeometry(0.8, 0.8, 0.8);
if (!box.index) throw new Error('Expected indexed geometry');
soa.setMeshes([{ indexCount: box.index.count, firstIndex: 0, baseVertex: 0 }]);
const mesh = new THREE.InstancedMesh(box, new THREE.MeshStandardMaterial(), count);
mesh.frustumCulled = false; // the SoA cull handles each instance
scene.add(mesh);
for (let i = 0; i < count; ++i) {
  const id = soa.spawn({ meshId: 0, materialId: 0, radius: 0.7 });
  soa.setTransform(id, (i % 32) - 15.5, Math.floor(i / 32) - 15.5, 0);
}
const vp = new THREE.Matrix4();
const frustum = new THREE.Frustum();
function draw() {
  camera.updateMatrixWorld();
  vp.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
  frustum.setFromProjectionMatrix(vp, camera.depthClip);
  soa.updateAndCull(frustum);
  soa.bindIndirectMesh(mesh);
  renderer.render(scene, camera);
}
draw();
```

The renderer consumes the packed instances and indexed commands. WebGPU uses `drawIndexedIndirect` where supported and can issue direct indexed draws for nonzero `firstInstance` without the optional feature. WebGL2 uses instanced indexed draws. Do not submit these commands twice or overwrite the stream with `setMatrixAt`. Rebind after culling, and reacquire borrowed WASM views after allocating calls. Dispose `soa` and the mesh when removing the batch; independently dispose geometry and material if you own them.

## 3. Replace post-processing intentionally

This `EffectComposer` is a facade over renderer settings. It does **not** run arbitrary `three/addons` pass shaders or use upstream's `composer.render(delta)` signature.

```ts
const composer = new THREE.EffectComposer(renderer, {
  ssao: true, bloom: true, toneMapping: THREE.AgXToneMapping,
});
composer.setSize(1280, 720);
composer.render(scene, camera); // instead of renderer.render for this frame
```

For custom render-target sequences, use `FrameGraph` instead. Passes execute synchronously in insertion order. Provide your own sampling/composite material for an offscreen target; the graph does not infer a dependency or present it automatically.

```ts
const graph = new THREE.FrameGraph();
const target = new THREE.RenderTarget(512, 512);
graph.beginFrame(renderer);
try {
  graph.addPass({ name: 'capture', target, clearColor: true, clearDepth: true,
    execute: r => { r.render(scene, camera); } });
  graph.addPass({ name: 'screen', target: null, clearColor: true, clearDepth: true,
    execute: r => { r.render(scene, camera); } });
  graph.run();
} finally {
  graph.endFrame();
}
// Later, at teardown: target.dispose();
```

## 4. Port node materials one graph at a time

Use the [TSL subpath](../types/tsl.d.ts) rather than relying on private node builders. Start with a UV diagnostic; geometry must have UVs.

```ts
import { MeshBasicNodeMaterial, compileNodeMaterial, uv, vec3 } from 'three-rattle/tsl';
const diagnostic = compileNodeMaterial(new MeshBasicNodeMaterial({ colorNode: vec3(uv(), 1) }));
const preview = new THREE.Mesh(new THREE.BoxGeometry(), diagnostic);
scene.add(preview);
```

Compilation produces GLSL and WGSL for the supported graph. For an unsupported node or a GLSL `onBeforeCompile` patch, either express it with exported nodes or supply backend-specific shader code. Test both backends before comparing performance.

**Teardown:** stop animation, unsubscribe from context/DOM events, dispose controls and owned targets/workspaces, then dispose the scene and renderer. `composer.dispose()` also disposes its renderer. `scene.dispose()` recursively releases owned resources; choose `scene.dispose({ shared: true })` if another view still owns the assets. See [React lifecycle example](GETTING_STARTED.md#react-mount-once-and-clean-up).
