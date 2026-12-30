import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { test } from 'node:test';
import { gzipSync } from 'node:zlib';
import * as Core from 'three-rattle/core';

// Use Node's module parser, not a line regexp: include side-effect imports and
// re-exports, but not comments, template strings or dynamic import expressions.
test('core static dependencies are acyclic and exclude the full backends and extensions', () => {
  execFileSync(process.execPath, ['--experimental-vm-modules', '--input-type=module', '-e', `
    import assert from 'node:assert/strict';
    import { readFileSync } from 'node:fs';
    import { SourceTextModule } from 'node:vm';
    const forbidden = /^(?:three_rattle_webgl2|webgl_|threejs_shim|three_jsm_extras|three_tsl|three_audio|three_xr|three_loaders|three_extras|addon_)/;
    const visited = new Set();
    function visit(url, path = []) {
      const name = url.pathname.split('/').at(-1);
      const chain = [...path, name];
      assert.doesNotMatch(name, forbidden, chain.join(' -> '));
      assert.ok(!path.includes(name), 'Cycle: ' + chain.join(' -> '));
      if (visited.has(name)) return;
      visited.add(name);
      const mod = new SourceTextModule(readFileSync(url, 'utf8'));
      const imports = mod.moduleRequests?.map(request => request.specifier) ?? mod.dependencySpecifiers;
      for (const specifier of imports) visit(new URL(specifier, url), chain);
    }
    visit(new URL(import.meta.resolve('three-rattle/core')));
    assert.ok(visited.has('three_rattle_webgpu.impl.mjs'));
  `], { cwd: new URL('../', import.meta.url), stdio: 'pipe' });
});

test('core constructs a PBR scene and composer without a GPU, XR or fallback context', async t => {
  const canvas = { width: 32, height: 32, getContext(type) { assert.equal(type, 'webgpu'); return null; } };
  const scene = new Core.Scene(), camera = new Core.PerspectiveCamera(50, 2, .1, 100);
  camera.position.z = 4;
  const box = new Core.Mesh(new Core.BoxGeometry(), new Core.MeshStandardMaterial({ metalness: .4, roughness: .25 }));
  scene.add(box, new Core.DirectionalLight(0xffffff, 3));
  const renderer = new Core.WebGPURenderer({ canvas, reversedDepthBuffer: true });
  const composer = new Core.EffectComposer(renderer, { toneMapping: Core.AgXToneMapping, computeBloom: { streak: true } });
  t.after(() => { composer.dispose(); scene.dispose(); });
  assert.equal(renderer.xr, undefined);
  assert.equal(renderer.reversedDepthBuffer, true);
  assert.equal(renderer.toneMapping, 'agx');
  assert.equal(renderer.computeBloom.streak, true);
  assert.equal(box.geometry.index.count, 36);
  assert.ok(new Core.SphereGeometry().attributes.normal.count > 0);
  assert.equal(new Core.PlaneGeometry().index.count, 6);
  composer.setSize(160, 80);
  assert.deepEqual(renderer.getSize().toArray(), [160, 80]);
  assert.ok(renderer.compile(scene, camera) instanceof Set);
  assert.throws(() => composer.render(scene, camera), /init/);
  const hook = () => {};
  assert.equal(renderer.addComputeHook('preOpaque', hook).removeComputeHook(hook), renderer);
  assert.throws(() => renderer.attachGpuCuller({}, box), /initialized WebGPU/);
  if (!globalThis.navigator?.gpu) await assert.rejects(renderer.init(), /WebGPU/);
  composer.dispose(); composer.dispose();
  assert.ok(renderer.isDisposed);
});

test('core animation loop can stop inside a frame and is cancelled on dispose', t => {
  const callbacks = new Map();
  let id = 0;
  for (const [key, value] of Object.entries({
    requestAnimationFrame(fn) { callbacks.set(++id, fn); return id; },
    cancelAnimationFrame(id) { callbacks.delete(id); },
  })) {
    const previous = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, { value, configurable: true });
    t.after(() => { if (previous) Object.defineProperty(globalThis, key, previous); else delete globalThis[key]; });
  }
  const renderer = new Core.WebGPURenderer({ canvas: { width: 8, height: 8 } });
  renderer.setAnimationLoop(time => { assert.equal(time, 42); renderer.setAnimationLoop(null); });
  const callback = callbacks.get(id);
  callbacks.delete(id); callback(42);
  assert.equal(callbacks.size, 0);
  renderer.setAnimationLoop(() => {});
  assert.equal(callbacks.size, 1);
  renderer.dispose();
  assert.equal(callbacks.size, 0);
});

test('core shares primitives, composer, WASM and scene identities without enabling XR', async () => {
  const root = await import('three-rattle'), blood = await import('three-rattle/blood');
  assert.equal(Object.keys(Core).length, 60);
  for (const [name, value] of Object.entries(Core)) {
    if (name !== 'WebGPURenderer') assert.equal(value, root[name] ?? blood[name], name);
  }
  const renderer = new Core.WebGPURenderer({ canvas: { width: 2, height: 2 } });
  assert.equal(renderer.xr, undefined);
  renderer.dispose();
});

// Optional release check with esbuild available: THREERT_TEST_BUNDLE=1 node --test tests/test_core_entry.mjs
// No dependency or network access required by the default suite.
if (process.env.THREERT_TEST_BUNDLE === '1') test('minified WebGPU PBR application stays below 100 KB gzip', t => {
  const esbuild = createRequire(import.meta.url)('esbuild');
  const measure = specifier => {
    const contents = `import { WebGPURenderer, EffectComposer, Scene, PerspectiveCamera, Mesh, BoxGeometry,
      MeshStandardMaterial, DirectionalLight, AgXToneMapping, initRattleEngine } from '${specifier}';
      await initRattleEngine();
      const renderer = await new WebGPURenderer({ canvas: document.querySelector('canvas'), antialias: true }).init();
      const composer = new EffectComposer(renderer, { toneMapping: AgXToneMapping, bloom: true, ssao: true });
      const scene = new Scene();
      const camera = new PerspectiveCamera(50, innerWidth / innerHeight, 0.1, 100);
      camera.position.z = 4;
      const box = new Mesh(new BoxGeometry(), new MeshStandardMaterial({ color: 0x5599ff, metalness: 0.4, roughness: 0.25 }));
      const sun = new DirectionalLight(0xffffff, 3);
      sun.position.set(2, 3, 4);
      scene.add(box, sun);
      composer.setSize(innerWidth, innerHeight);
      renderer.setAnimationLoop(time => { box.rotation.y = time * 0.001; composer.render(scene, camera); });`;
    const { metafile, outputFiles } = esbuild.buildSync({
      stdin: { contents, resolveDir: import.meta.dirname, sourcefile: 'app.mjs' },
      bundle: true, write: false, minify: true, metafile: true, platform: 'browser', format: 'esm', target: 'es2022',
    });
    assert.equal(outputFiles.length, 1);
    const bytes = outputFiles[0].contents;
    const modules = Object.keys(Object.values(metafile.outputs)[0].inputs).filter(path => path.endsWith('.mjs') && !path.endsWith('app.mjs'));
    const gzip = gzipSync(bytes).length;
    t.diagnostic(`${specifier}, esbuild ${esbuild.version}: ${bytes.length} bytes, ${gzip} gzip, ${modules.length} library modules`);
    return { gzip, modules };
  };
  const core = measure('three-rattle/core'), full = measure('three-rattle');
  assert.ok(core.gzip < 100_000);
  assert.ok(core.gzip < full.gzip);
  assert.doesNotMatch(core.modules.join(' '), /three_rattle_webgl2|webgl_|threejs_shim|three_jsm_extras|three_tsl|three_audio|three_xr|three_loaders|three_extras|addon_/);
});
