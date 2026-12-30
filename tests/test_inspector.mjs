import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import {
  Scene, Group, Mesh, InstancedMesh, DirectionalLight, PerspectiveCamera,
  BufferGeometry, BufferAttribute, MeshBasicMaterial, MeshStandardMaterial, EffectComposer, WebGPURenderer,
} from 'three-rattle';
import { initBloodEngine } from '../src/blood_runtime.mjs';
import * as api from '../src/addon_inspector.mjs';

const { collectInspectorSnapshot, collectSceneTree, SceneInspector, mountInspector } = api;
function fixture() {
  const scene = new Scene(), group = new Group(), camera = new PerspectiveCamera(60);
  const geometry = new BufferGeometry().setAttribute('position', new BufferAttribute(new Float32Array([
    0, 0, 0, 1, 0, 0, 0, 1, 0,
  ]), 3)).setIndex([0, 1, 2]);
  const mesh = new Mesh(geometry, new MeshStandardMaterial());
  mesh.name = 'Beacon'; mesh.position.set(1, 2, -3);
  const instances = new InstancedMesh(geometry, new MeshBasicMaterial(), 12);
  group.add(mesh, instances);
  scene.add(group, new DirectionalLight(), camera);
  return { scene, group, camera, mesh, instances };
}

test('snapshot reports full scene, effective visibility, detached node data and actual renderer counters', () => {
  const { scene, group, mesh, camera } = fixture();
  const renderer = { backend: 'webgpu', info: { render: { calls: 8, triangles: 512 } },
    stats: { gpuMs: 5.1, gpuPasses: { main: 4.5, bloom: 0.5 } } };
  const s = collectInspectorSnapshot(renderer, scene, camera);
  assert.deepEqual([s.sceneNodes, s.visibleMeshes, s.lights, s.cameras], [6, 2, 1, 1]);
  assert.deepEqual([s.backend, s.draws, s.triangles, s.gpuMs], ['webgpu', 8, 512, 5.1]);
  assert.deepEqual(s.gpuPassMs, { main: 4.5, bloom: 0.5 });
  assert.equal(s.camera.fov, 60);
  assert.deepEqual(s.tree.map(n => n.type), ['Scene', 'Group', 'Mesh', 'InstancedMesh', 'DirectionalLight', 'PerspectiveCamera']);
  assert.deepEqual(s.tree[2], { id: mesh.id, type: 'Mesh', name: 'Beacon', depth: 2, visible: true,
    childCount: 0, position: [1, 2, -3], materialType: 'MeshStandardMaterial' });
  assert.deepEqual(s.tree, collectSceneTree(scene));
  assert.deepEqual(JSON.parse(JSON.stringify(s)), s);
  group.visible = false;
  mesh.position.x = 10;
  renderer.stats.gpuPasses.main = 99;
  assert.equal(s.tree[2].position[0], 1);
  assert.equal(s.gpuPassMs.main, 4.5);
  assert.equal(collectInspectorSnapshot(renderer, scene, camera).visibleMeshes, 0);
  assert.equal(mesh.visible, true, 'hidden parent does not rewrite local visibility');
});

test('bounded pre-order traversal tolerates missing values, holes, cycles and very deep scenes', () => {
  const { scene } = fixture();
  assert.deepEqual(collectSceneTree(scene, 1).map(n => n.depth), [0, 1, 1, 1]);
  assert.equal(collectSceneTree(scene, 0).length, 1);
  assert.equal(collectSceneTree(scene, 6, 3).at(-1).name, 'Beacon');
  assert.deepEqual(collectSceneTree(scene, 6, 0), []);
  assert.deepEqual(collectSceneTree(null), []);
  const root = { children: [null, , 123, { type: 'Mesh', position: { x: 4, y: NaN },
    material: [null, { type: 'Paint' }], children: {} }] };
  root.children.push(root);
  const sparse = collectInspectorSnapshot({}, root, null);
  assert.equal(sparse.backend, 'unknown');
  assert.deepEqual([sparse.sceneNodes, sparse.visibleMeshes, sparse.draws, sparse.fps], [2, 1, 0, 0]);
  assert.deepEqual(sparse.tree[1].position, [4, 0, 0]);
  assert.equal(sparse.tree[1].materialType, 'Paint');
  assert.equal(sparse.camera, null);
  let deep = { isLight: true };
  for (let i = 0; i < 15000; i++) deep = { children: [deep] };
  const full = collectInspectorSnapshot(null, deep, null);
  assert.deepEqual([full.sceneNodes, full.lights, full.tree.length], [15001, 1, 7]);
  assert.equal(collectSceneTree({ children: Array.from({ length: 300 }, () => ({})) }).length, 256);
  const sibling = {}, clipped = { children: [deep, sibling] };
  const inspector = mountInspector(null, clipped, null);
  const tree = collectSceneTree(clipped);
  assert.deepEqual(inspector.getSnapshot().tree, tree);
  inspector.toggleNodeVisibility(tree.at(-1).id);
  assert.equal(sibling.visible, false, 'anonymous IDs must not depend on how many descendants were pruned');
  inspector.dispose();
});

test('timing sources normalize without retaining live objects and unavailable queries do not break collection', () => {
  const snap = r => collectInspectorSnapshot(r, null, null);
  const passes = { depth: 0.25, main: 1.5, invalid: NaN };
  const s = snap({ backend: 'webgl2', getPassTimings: () => passes });
  assert.equal(s.backend, 'webgl2');
  assert.deepEqual(s.gpuPassMs, { depth: 0.25, main: 1.5 });
  assert.equal(s.gpuMs, 1.75);
  assert.equal(snap({ getPassTimings() { throw Error('query not ready'); }, lastGpuMs: 3 }).gpuPassMs.frame, 3);
  assert.deepEqual(snap({ getPassTimings: () => [{ name: 'sky', ms: 0.5 }] }).gpuPassMs, { sky: 0.5 });
  assert.equal(snap({}).gpuMs, null);
  assert.equal(snap({ capabilities: { isWebGL2: true }, lastGpuMs: -1 }).backend, 'webgl2');
  assert.equal(snap({ lastGpuMs: -1 }).gpuMs, null);
});

test('Blood readiness and memory follow the live WASM binding, including memory growth', async t => {
  const memory = new WebAssembly.Memory({ initial: 16 });
  t.after(() => initBloodEngine(null));
  const inspector = new SceneInspector({}, {}, null);
  t.after(() => inspector.dispose());
  assert.equal(inspector.getSnapshot().bloodReady, false);
  await initBloodEngine({ memory, blood_alloc() {}, blood_free() {} }, { required: true });
  assert.equal(inspector.getSnapshot().bloodReady, true);
  assert.equal(inspector.getSnapshot().bloodMemoryMB, 1);
  memory.grow(8);
  assert.equal(inspector.getSnapshot().bloodMemoryMB, 1.5);
});

test('headless frame history keeps exactly 120 valid samples per inspector and derives percentiles', () => {
  const inspector = mountInspector({}, {}, null);
  assert.ok(inspector instanceof SceneInspector);
  assert.equal(inspector.root, null);
  for (const ms of [NaN, Infinity, 0, -1, 500, 500]) inspector.recordFrame(ms);
  for (let ms = 1; ms <= 120; ms++) inspector.recordFrame(ms);
  const { fps, frameMs, p95Ms, low1Fps } = inspector.getSnapshot();
  assert.equal(frameMs, 60.5);
  assert.equal(fps, 1000 / 60.5);
  assert.equal(p95Ms, 114);
  assert.equal(low1Fps, 1000 / 119);
  for (let i = 0; i < 120; i++) inspector.recordFrame(10);
  for (const bad of [0, -2, NaN, Infinity]) inspector.recordFrame(bad);
  assert.equal(inspector.getSnapshot().fps, 100);
  assert.equal(collectInspectorSnapshot({}, {}, null).fps, 0);
  inspector.dispose(); inspector.dispose();
  assert.equal(inspector.disposed, true);
});

test('composer and visibility actions reach native renderer, explicit composer and sparse nodes', () => {
  const { scene, camera, mesh, instances } = fixture();
  const renderer = new WebGPURenderer({ canvas: { width: 1, height: 1 } });
  const inspector = mountInspector(renderer, scene, camera);
  inspector.setComposerOption('toneMapping', 'agx');
  inspector.setComposerOption('exposure', 1.6);
  inspector.setComposerOption('shadows', false);
  assert.deepEqual([renderer.toneMapping, renderer.toneMappingExposure, renderer.shadowMap.enabled], ['agx', 1.6, false]);
  assert.equal(inspector.toggleNodeVisibility(mesh.id), false);
  assert.equal(inspector.toggleNodeVisibility(instances), false);
  assert.equal(inspector.getSnapshot().visibleMeshes, 0);
  assert.equal(inspector.toggleNodeVisibility(mesh.id), true);
  assert.equal(inspector.toggleNodeVisibility(-1), undefined);
  inspector.dispose();
  const composer = new EffectComposer(renderer);
  const other = mountInspector({}, scene, camera, { composer });
  other.setComposerOption('bloomStrength', 0.8);
  assert.equal(renderer.bloomStrength, 0.8);
  other.dispose();
  assert.equal(renderer.isDisposed, false);
  composer.dispose();
  const node = {}, options = {};
  const mock = mountInspector(null, node, null, { composer: options });
  mock.setComposerOption('fxaa', true);
  assert.equal(options.fxaa, true);
  mock.toggleNodeVisibility(collectSceneTree(node)[0].id);
  assert.equal(node.visible, false);
  mock.dispose();
});

test('diagnostic overlays share line geometry, preserve source assets and restore the application loop', () => {
  const { scene, camera, mesh } = fixture();
  const sibling = new Mesh(mesh.geometry, mesh.material);
  scene.add(sibling);
  let frames = 0;
  const loop = () => frames++;
  const renderer = { xr: { _loop: loop }, setAnimationLoop(fn) { this.xr._loop = fn; } };
  const inspector = mountInspector(renderer, scene, camera);
  const original = inspector.getSnapshot().tree;
  inspector.setWireframe(true);
  assert.deepEqual(inspector.getSnapshot().tree, original, 'diagnostic lines are not part of the scene report');
  const line = mesh.children[0];
  assert.ok(line.isLineSegments);
  assert.equal(line.geometry.index.count, 6);
  assert.equal(line.geometry, sibling.children[0].geometry);
  inspector.setPaused(true);
  assert.equal(renderer.xr._loop, null);
  inspector.step();
  assert.equal(frames, 1);
  inspector.dispose();
  assert.equal(renderer.xr._loop, loop);
  assert.equal(mesh.children.length + sibling.children.length, 0);
  assert.ok(line.geometry.isDisposed && line.material.isDisposed);
  assert.ok(!mesh.geometry.isDisposed && !mesh.material.isDisposed);
});

// Small DOM with a controllable frame clock. A pending request ID of zero is valid.
function fakeDOM(t) {
  const listeners = new Map(), frames = new Map(), labels = [], lines = [], copies = [];
  const context = { beginPath() {}, clearRect() {}, moveTo() {}, stroke() {},
    fillText(value) { labels.push(value); }, lineTo(x, y) { lines.push([x, y]); } };
  class Element {
    children = []; style = {}; attributes = {}; textContent = '';
    constructor(tag) { this.tagName = tag.toUpperCase(); }
    setAttribute(name, value) { this.attributes[name] = value; }
    appendChild(child) { child.parentNode = this; this.children.push(child); return child; }
    attachShadow() { return this.shadowRoot = new Element('shadow'); }
    replaceChildren() { this.children.length = 0; }
    getContext(type) { assert.equal(type, '2d'); return context; }
    remove() {
      const siblings = this.parentNode.children;
      siblings.splice(siblings.indexOf(this), 1); this.parentNode = null;
    }
    click() { assert.ok(!this.disabled); return this.onclick(); }
  }
  let nextFrame = 0;
  const win = {
    addEventListener(name, handler) {
      if (!listeners.has(name)) listeners.set(name, new Set());
      listeners.get(name).add(handler);
    },
    removeEventListener(name, handler) { assert.ok(listeners.get(name).delete(handler)); },
    requestAnimationFrame(callback) { frames.set(nextFrame, callback); return nextFrame++; },
    cancelAnimationFrame(id) { assert.ok(frames.delete(id)); },
  };
  const body = new Element('body');
  function global(name, value) {
    const original = Object.getOwnPropertyDescriptor(globalThis, name);
    Object.defineProperty(globalThis, name, { value, configurable: true });
    t.after(() => { if (original) Object.defineProperty(globalThis, name, original); else delete globalThis[name]; });
  }
  global('document', { body, createElement: name => new Element(name), defaultView: win });
  global('navigator', { clipboard: { writeText: async value => copies.push(value) } });
  function all(el = body) {
    return [el, ...(el.shadowRoot ? all(el.shadowRoot) : el.children.flatMap(all))];
  }
  const byLabel = label => all().filter(el => el.attributes['aria-label'] === label);
  function find(label) {
    const node = byLabel(label)[0]; assert.ok(node, `Missing ${label}`); return node;
  }
  function advance(ms) {
    const callbacks = [...frames.values()]; frames.clear();
    for (const callback of callbacks) callback(ms);
  }
  function key(event) { for (const listener of listeners.get('keydown') ?? []) listener(event); }
  return { body, listeners, frames, all, find, byLabel, advance, key, labels, lines, copies };
}

test('DOM hotkey, collapse, auto frame sampling, 60-sample chart and complete cleanup', t => {
  const dom = fakeDOM(t), { scene, camera } = fixture();
  const renderer = { backend: 'webgpu', info: { render: { frame: 0 } }, stats: { gpuPasses: { main: 3, post: 1 } } };
  const inspector = mountInspector(renderer, scene, camera);
  const root = inspector.root;
  assert.equal(root, dom.body.children[0]);
  assert.equal(dom.listeners.get('keydown').size, 1);
  assert.equal(dom.frames.size, 1);
  assert.equal(dom.all().find(el => el.tagName === 'I').style.width, '75%');
  assert.deepEqual(dom.labels, ['16.6 ms', '8.3 ms']);
  dom.advance(0); dom.advance(10);
  renderer.info.render.frame++;
  dom.advance(20);
  assert.equal(inspector.getSnapshot().fps, 50, 'only count new presentations');
  for (let i = 0; i < 80; i++) inspector.recordFrame(10);
  dom.lines.length = 0;
  renderer.info.render.frame++; dom.advance(220);
  assert.equal(inspector.getSnapshot().fps, 100, 'manual measurements replace RAF');
  assert.equal(dom.lines.length, 2 + 59, 'budget lines plus 60 samples');
  dom.key({ code: 'Backquote', target: { tagName: 'INPUT' } });
  dom.key({ code: 'Backquote', repeat: true });
  assert.equal(root.hidden, false);
  dom.key({ code: 'Backquote' }); assert.equal(root.hidden, true);
  dom.key({ key: '`' }); assert.equal(root.hidden, false);
  const collapse = dom.find('Toggle inspector panels');
  collapse.click(); assert.equal(collapse.attributes['aria-expanded'], 'false');
  collapse.click(); assert.equal(collapse.attributes['aria-expanded'], 'true');
  inspector.dispose(); inspector.dispose();
  assert.equal(dom.body.children.length, 0); assert.equal(root.parentNode, null);
  assert.equal(root.shadowRoot.children.length, 0);
  assert.equal(inspector.root, null);
  assert.equal(dom.listeners.get('keydown').size, 0); assert.equal(dom.frames.size, 0);
});

test('custom and disabled hotkeys, initially hidden HUD and cancellation before the first tick', t => {
  const dom = fakeDOM(t);
  const inspector = mountInspector(null, null, null, { visible: false, hotkey: 'KeyI' });
  assert.ok(dom.frames.has(0));
  dom.key({ code: 'Backquote' }); assert.equal(inspector.visible, false);
  dom.key({ code: 'KeyI' }); assert.equal(inspector.visible, true);
  inspector.dispose();
  assert.equal(dom.frames.size, 0);
  const noKeys = mountInspector(null, null, null, { hotkey: false });
  assert.equal(dom.listeners.get('keydown').size, 0);
  noKeys.dispose();
  const headless = mountInspector(null, null, null, { headless: true });
  headless.recordFrame(16);
  assert.equal(headless.getSnapshot().fps, 62.5);
  assert.equal(dom.frames.size, 0);
  assert.equal(dom.body.children.length, 0);
  headless.dispose();
});

test('live post controls, expandable tree, selection details, camera copy/reset, pause and JSON dump', async t => {
  const dom = fakeDOM(t), { scene, camera, mesh } = fixture();
  const events = [], changes = [];
  const renderer = { toneMapping: 'aces', exposure: 1, setComposerOptions(patch) { changes.push(patch); Object.assign(this, patch); } };
  camera.position.set(1, 2, 3); camera.rotation.set(.1, .2, .3);
  const inspector = mountInspector(renderer, scene, camera, { onPauseChange: paused => events.push(paused), onStep: () => events.push('step') });
  dom.find('Post & Tone').click();
  const control = key => dom.all().find(el => el.name === key);
  const tone = control('toneMapping');
  assert.equal(tone.value, 'aces'); tone.value = 'agx'; tone.onchange();
  for (const key of ['exposure', 'bloomStrength']) {
    const input = control(key); input.value = '1.75'; input.oninput();
  }
  for (const key of ['bloom', 'ssao', 'shadows', 'fxaa']) {
    const input = control(key); input.checked = true; input.onchange();
  }
  assert.deepEqual(changes, [{ toneMapping: 'agx' }, { exposure: 1.75 }, { bloomStrength: 1.75 },
    { bloom: true }, { ssao: true }, { shadows: true }, { fxaa: true }]);
  dom.find('Scene Tree').click();
  dom.find('Inspect Beacon').click();
  const values = () => dom.all().map(el => el.textContent);
  assert.ok(values().includes('MeshStandardMaterial'));
  mesh.position.x = 42;
  dom.advance(100);
  assert.ok(values().includes('42.00  2.00  -3.00'));
  dom.find('Toggle Beacon visibility').click(); assert.equal(mesh.visible, false);
  const groupToggle = dom.byLabel('Toggle children')[1];
  groupToggle.click(); assert.equal(dom.byLabel('Inspect Beacon').length, 0);
  groupToggle.click(); assert.ok(dom.find('Inspect Beacon'));
  mesh.name = '<img onerror=boom>';
  dom.advance(350);
  assert.equal(dom.find('Inspect <img onerror=boom>').textContent, mesh.name);
  dom.find('Camera').click();
  camera.position.set(9, 8, 7); camera.rotation.set(0, 0, 0); camera.fov = 45;
  await dom.find('Copy camera JSON').click();
  assert.deepEqual(JSON.parse(dom.copies[0]).position, [9, 8, 7]);
  dom.find('Reset camera').click();
  assert.deepEqual(camera.position.toArray(), [1, 2, 3]);
  assert.deepEqual(camera.rotation.toArray().slice(0, 3), [.1, .2, .3]);
  assert.equal(camera.fov, 60);
  dom.find('Pause').click(); dom.find('Step').click(); dom.find('Resume').click();
  assert.deepEqual(events, [true, 'step', false]);
  dom.find('Dump snapshot JSON').click();
  assert.deepEqual(JSON.parse(dom.find('JSON export').value), inspector.getSnapshot());
  inspector.dispose();
  assert.equal(dom.frames.size, 0);
});

test('render-only pause restores prototype dispatch but never overwrites an application replacement', () => {
  const { scene, camera } = fixture();
  class Renderer { renders = 0; render(s, c) { assert.equal(s, scene); assert.equal(c, camera); this.renders++; } }
  const renderer = new Renderer(), inspector = mountInspector(renderer, scene, camera);
  inspector.setPaused(true); renderer.render(scene, camera); assert.equal(renderer.renders, 0);
  inspector.step(); assert.equal(renderer.renders, 1);
  inspector.setPaused(false); assert.equal(Object.hasOwn(renderer, 'render'), false);
  inspector.setPaused(true);
  const replacement = () => {};
  renderer.render = replacement;
  inspector.dispose(); assert.equal(renderer.render, replacement);
});

test('runtime and TypeScript export exactly the inspector entry points', async () => {
  const declarations = await readFile(new URL('../types/inspector.d.ts', import.meta.url), 'utf8');
  const values = [...declarations.matchAll(/^export (?:declare )?(?:function|class|const|let|var|enum) (\w+)/gm)].map(m => m[1]);
  for (const [, list] of declarations.matchAll(/^export\s*\{([^}]+)\}/gm)) {
    for (const name of list.split(',').map(n => n.trim()).filter(n => n && !n.startsWith('type '))) values.push(name.split(/\s+as\s+/).at(-1));
  }
  assert.deepEqual(values.sort(), ['SceneInspector', 'collectInspectorSnapshot', 'collectSceneTree', 'mountInspector']);
  assert.deepEqual(Object.keys(api).sort(), values);
  for (const name of ['InspectorOptions', 'InspectorSnapshot', 'InspectorNodeInfo', 'InspectorStats']) {
    assert.match(declarations, new RegExp(`export interface ${name}\\b`));
  }
});
