// three-rattle/inspector — no DOM access, scheduling or engine initialization at import time.
import { bloodEngine, isBloodReady } from './blood_runtime.mjs';
import { BufferAttribute, BufferGeometry, LineBasicMaterial, LineSegments } from './scene.impl.mjs';

const finite = (n, fallback = 0) => Number.isFinite(n) ? n : fallback;
const xyz = (v, fallback = 0) => [finite(v?.x, fallback), finite(v?.y, fallback), finite(v?.z, fallback)];
// Paths keep anonymous nodes addressable even when a preceding branch is depth-clipped.
const nodeId = (o, path) => o.id ?? o.uuid ?? `node:${path.map(level => level.next - 1).join('.')}`;
const nodeType = o => o.type || (o.constructor?.name !== 'Object' && o.constructor?.name) || 'Object3D';
const childrenOf = o => Array.isArray(o.children) ? o.children : [];
const diagnostic = Symbol('inspector wireframe'), found = Symbol('found');
function childCount(o) {
  const children = childrenOf(o);
  return o.isMesh ? children.reduce((n, child) => n + !child?.[diagnostic], 0) : children.length;
}

// Keep only the current path on the stack: a 256-row tree shouldn't enqueue a million siblings.
// Returning false from visit prunes that branch without changing the live scene.
function walk(scene, visit, maxDepth = Infinity, maxNodes = Infinity) {
  if (!(maxDepth >= 0)) return;
  const seen = new Set(), stack = [{ children: [scene], next: 0, visible: true }];
  while (stack.length && seen.size < maxNodes) {
    const depth = stack.length - 1, parent = stack[depth];
    if (parent.next >= parent.children.length) { stack.pop(); continue; }
    const o = parent.children[parent.next++];
    if (!o || typeof o !== 'object' || o[diagnostic] || seen.has(o)) continue;
    seen.add(o);
    const visible = parent.visible && o.visible !== false;
    const action = visit(o, depth, visible, stack);
    if (action === found) return o;
    if (action === false || depth >= maxDepth) continue;
    const children = childrenOf(o);
    if (children.length) stack.push({ children, next: 0, visible });
  }
}

function materialType(material) {
  if (Array.isArray(material)) return material.map(materialType).filter(Boolean).join(', ') || null;
  return material?.type || (material?.constructor?.name !== 'Object' && material?.constructor?.name) || null;
}
function nodeInfo(o, depth, path) {
  return { id: nodeId(o, path), name: o.name || '', type: nodeType(o), visible: o.visible !== false, depth,
    childCount: childCount(o), position: xyz(o.position), materialType: materialType(o.material) };
}

/** Detached, pre-order rows. The scene itself is at depth zero. */
export function collectSceneTree(scene, maxDepth = 6, maxNodes = 256) {
  const rows = [];
  walk(scene, (o, depth, _, path) => rows.push(nodeInfo(o, depth, path)), maxDepth, maxNodes);
  return rows;
}

function cameraInfo(camera) {
  if (!camera) return null;
  return { type: nodeType(camera), position: xyz(camera.position), rotation: xyz(camera.rotation),
    scale: xyz(camera.scale, 1), fov: finite(camera.fov, null), zoom: finite(camera.zoom, 1) };
}

class FrameHistory {
  buffer = new Float64Array(120);
  count = 0;
  manual = false;
  add(ms, manual) {
    if (!Number.isFinite(ms) || ms <= 0 || (this.manual && !manual)) return;
    // Explicit frame measurements take over from RAF; never mix two clocks.
    if (manual && !this.manual) { this.count = 0; this.manual = true; }
    this.buffer[this.count++ % this.buffer.length] = ms;
  }
  values() {
    const n = Math.min(this.count, this.buffer.length);
    return Array.from({ length: n }, (_, i) => this.buffer[(this.count - n + i) % this.buffer.length]);
  }
}
function frameStats(samples) {
  if (!samples.length) return { fps: 0, frameMs: 0, p95Ms: 0, low1Fps: 0 };
  const sorted = samples.slice().sort((a, b) => a - b);
  const percentile = p => sorted[Math.ceil(sorted.length * p) - 1];
  const frameMs = sorted.reduce((sum, ms) => sum + ms, 0) / sorted.length;
  return { fps: 1000 / frameMs, frameMs, p95Ms: percentile(.95), low1Fps: 1000 / percentile(.99) };
}

function backendOf(renderer) {
  const backend = renderer?.backend ?? renderer?.capabilities?.backend;
  if (backend === 'webgpu' || backend === 'webgl2') return backend;
  if (renderer?.isWebGPURenderer || renderer?.capabilities?.isWebGPU) return 'webgpu';
  if (renderer?.isWebGL2Renderer || renderer?.capabilities?.isWebGL2) return 'webgl2';
  return 'unknown';
}
function telemetry(renderer, samples = []) {
  const render = renderer?.info?.render, stats = renderer?.stats;
  let timings;
  try { timings = renderer?.getPassTimings?.(); } catch { /* Query unavailable during device loss. */ }
  timings ??= stats?.gpuPasses;
  const entries = Array.isArray(timings) ? timings.map(p => [p?.name ?? p?.label, p?.ms])
    : timings instanceof Map ? [...timings] : Object.entries(timings ?? {});
  const gpuPassMs = Object.fromEntries(entries.filter(([name, ms]) => name && Number.isFinite(ms) && ms >= 0));
  const values = Object.values(gpuPassMs);
  let gpuMs = finite(renderer?.lastGpuMs, finite(stats?.gpuMs, null));
  if (gpuMs < 0) gpuMs = null;
  if (!values.length && gpuMs !== null) gpuPassMs.frame = gpuMs;
  if (values.length && gpuMs === null) gpuMs = values.reduce((a, b) => a + b, 0);
  return { ...frameStats(samples), backend: backendOf(renderer),
    draws: finite(render?.calls, finite(stats?.drawCalls)), triangles: finite(render?.triangles, finite(stats?.triangles)),
    gpuMs, gpuPassMs, bloodReady: isBloodReady(), bloodMemoryMB: (bloodEngine?.memory?.buffer?.byteLength ?? 0) / 1048576 };
}

function snapshot(renderer, scene, camera, samples) {
  const result = { ...telemetry(renderer, samples), sceneNodes: 0, visibleMeshes: 0, lights: 0, cameras: 0,
    camera: cameraInfo(camera), tree: [] };
  // Counts cover the entire scene, even when the serialized tree is clipped.
  walk(scene, (o, depth, visible, path) => {
    result.sceneNodes++;
    if (visible && (o.isMesh || o.isInstancedMesh || /Mesh$/.test(o.type))) result.visibleMeshes++;
    if (o.isLight || /Light$/.test(o.type)) result.lights++;
    if (o.isCamera || /Camera$/.test(o.type)) result.cameras++;
    if (depth <= 6 && result.tree.length < 256) result.tree.push(nodeInfo(o, depth, path));
  });
  return result;
}

/** Reads counters synchronously; a single observation has no frame-time history. */
export function collectInspectorSnapshot(renderer, scene, camera) {
  return snapshot(renderer, scene, camera);
}

// The fixed 3RT backends don't interpret material.wireframe. Draw real line lists instead,
// sharing vertex data and one edge buffer per geometry without touching user materials.
function wireframeOverlay(scene) {
  const lines = [], geometries = new Map();
  const material = new LineBasicMaterial({ color: 0x38f5d7, depthWrite: false, toneMapped: false });
  walk(scene, o => {
    const g = o.geometry, position = g?.attributes?.position;
    if (!o.isMesh || o.isInstancedMesh || o.isSkinnedMesh || o.isBatchedMesh || !position || !o.add) return;
    if (!geometries.has(g)) {
      const indices = g.index?.array, start = g.drawRange?.start ?? 0;
      const count = Math.min((indices?.length ?? position.count) - start, g.drawRange?.count ?? Infinity);
      if (!(count >= 3)) return;
      const edges = new Uint32Array(6 * Math.floor(count / 3));
      for (let i = start, j = 0; i + 2 < start + count; i += 3) {
        const a = indices?.[i] ?? i, b = indices?.[i + 1] ?? i + 1, c = indices?.[i + 2] ?? i + 2;
        edges[j++] = a; edges[j++] = b; edges[j++] = b; edges[j++] = c; edges[j++] = c; edges[j++] = a;
      }
      geometries.set(g, new BufferGeometry().setAttribute('position', position).setIndex(new BufferAttribute(edges, 1)));
    }
    const line = new LineSegments(geometries.get(g), material);
    line[diagnostic] = true;
    line.layers.mask = o.layers?.mask ?? 1;
    o.add(line); lines.push(line);
  });
  return () => {
    for (const line of lines) line.removeFromParent();
    for (const geometry of geometries.values()) geometry.dispose();
    material.dispose();
  };
}

const controls = [
  ['toneMapping', 'Tone mapping', ['agx', 'aces', 'linear', 'reinhard', 'cineon', 'none']],
  ['exposure', 'Exposure', 4], ['bloom', 'Bloom'], ['bloomStrength', 'Bloom strength', 3],
  ['ssao', 'SSAO'], ['shadows', 'Shadows'], ['fxaa', 'FXAA'],
];

export class SceneInspector {
  #renderer; #scene; #camera; #initial; #options; #hud;
  #history = new FrameHistory();
  #visible; #disposed = false;
  #clearWireframe; #resume; #step;

  constructor(renderer, scene, camera, options = {}) {
    this.#renderer = renderer; this.#scene = scene; this.#camera = camera;
    this.#initial = cameraInfo(camera); this.#options = options;
    this.#visible = options.visible !== false;
    if (!options.headless && typeof document !== 'undefined' && (options.container || document.body)) {
      this.#hud = createHud(this, renderer, scene, camera, this.#history, options);
    }
  }
  get root() { return this.#hud?.root ?? null; }
  get visible() { return this.#visible; }
  get disposed() { return this.#disposed; }
  get paused() { return !!this.#resume; }
  get wireframe() { return !!this.#clearWireframe; }
  recordFrame(ms) { if (!this.#disposed) this.#history.add(ms, true); }
  getSnapshot() { return snapshot(this.#renderer, this.#scene, this.#camera, this.#history.values()); }
  toggle(visible = !this.#visible) {
    if (this.#disposed) return false;
    this.#visible = !!visible;
    if (this.root) this.root.hidden = !this.#visible;
    if (this.#visible) this.#hud?.refresh();
    return this.#visible;
  }
  setComposerOption(key, value) {
    if (this.#disposed || !controls.some(([name]) => name === key)) return;
    const target = this.#options.composer ?? this.#renderer;
    if (target?.setComposerOptions) target.setComposerOptions({ [key]: value });
    else if (target) (target.composer ?? target)[key] = value;
  }
  toggleNodeVisibility(nodeOrId) {
    if (this.#disposed) return;
    let node = typeof nodeOrId === 'object' ? nodeOrId : null;
    if (!node) {
      const pathDepth = String(nodeOrId).startsWith('node:') ? nodeOrId.split('.').length - 1 : -1;
      node = walk(this.#scene, (o, depth, _, path) => {
        const id = o.id ?? o.uuid ?? (depth === pathDepth ? nodeId(o, path) : null);
        if (id === nodeOrId) return found;
      });
    }
    if (!node) return;
    node.visible = node.visible === false;
    this.#hud?.refresh();
    return node.visible;
  }
  resetCamera() {
    const camera = this.#camera, initial = this.#initial;
    if (!camera) return;
    for (const key of ['position', 'rotation', 'scale']) {
      const v = camera[key], [x, y, z] = initial[key];
      if (v?.set) v.set(x, y, z);
      else if (v) Object.assign(v, { x, y, z });
    }
    if (initial.fov !== null) camera.fov = initial.fov;
    if ('zoom' in camera) camera.zoom = initial.zoom;
    camera.updateProjectionMatrix?.(); camera.updateMatrixWorld?.(true);
    this.#hud?.refresh();
  }
  setWireframe(enabled) {
    if (this.#disposed || this.wireframe === enabled) return;
    this.#clearWireframe?.();
    this.#clearWireframe = enabled ? wireframeOverlay(this.#scene) : null;
    this.#hud?.refresh();
  }
  setPaused(paused) {
    if (this.#disposed || this.paused === paused) return;
    const r = this.#renderer, { onPauseChange, onStep } = this.#options;
    if (!paused) {
      const resume = this.#resume;
      this.#resume = this.#step = null;
      resume();
    } else if (onPauseChange) {
      onPauseChange(true);
      this.#resume = () => onPauseChange(false);
      this.#step = onStep ?? (() => r?.render?.(this.#scene, this.#camera));
    } else if (typeof r?.xr?._loop === 'function' && r.setAnimationLoop) {
      const loop = r.xr._loop;
      r.setAnimationLoop(null);
      this.#resume = () => { if (!r.isDisposed && r.xr._loop === null) r.setAnimationLoop(loop); };
      this.#step = onStep ?? (() => loop.call(r.xr, performance.now()));
    } else if (typeof r?.render === 'function') {
      // External RAF: gate only rendering, not application simulation. Restore the exact
      // previous method (including prototype inheritance) unless the app replaced it.
      const descriptor = Object.getOwnPropertyDescriptor(r, 'render'), render = r.render;
      const gate = () => r.stats;
      r.render = gate;
      this.#resume = () => {
        if (r.render !== gate) return;
        if (descriptor) Object.defineProperty(r, 'render', descriptor);
        else delete r.render;
      };
      this.#step = onStep ?? (() => render.call(r, this.#scene, this.#camera));
    }
    this.#hud?.refresh();
  }
  step() {
    if (!this.paused) this.setPaused(true);
    this.#step?.();
    this.#hud?.refresh();
  }
  dispose() {
    if (this.#disposed) return;
    this.#disposed = true; this.#visible = false;
    this.#hud?.dispose(); this.#hud = null;
    this.#clearWireframe?.(); this.#clearWireframe = null;
    const resume = this.#resume;
    this.#resume = this.#step = null;
    this.#renderer = this.#scene = this.#camera = this.#options = this.#initial = null;
    resume?.();
  }
}

export function mountInspector(renderer, scene, camera, options) {
  return new SceneInspector(renderer, scene, camera, options);
}

const styles = `
:host { all:initial; color-scheme:dark }
.rt-hud { --mint:#38f5d7; --muted:#9aaebe; --edge:#ffffff16; position:fixed; top:12px; right:12px;
  z-index:2147483646; width:min(350px, calc(100vw - 24px)); max-height:calc(100vh - 24px); overflow:auto;
  border:1px solid #51727c85; border-radius:14px; box-shadow:0 12px 48px #0007; background:#0d1117f5;
  backdrop-filter:blur(16px); color:#e6f0f6; font:12px/1.5 system-ui,sans-serif; font-variant-numeric:tabular-nums;
  scrollbar-width:thin; scrollbar-color:#354952 transparent; overscroll-behavior:contain; color-scheme:dark }
.rt-hud * { box-sizing:border-box }
.rt-hud [hidden], :host([hidden]) { display:none !important }
.rt-hud button,.rt-hud select,.rt-hud textarea { font:inherit; color:inherit; background:#ffffff08; border:1px solid var(--edge);
  border-radius:6px; cursor:pointer; min-height:28px; padding:3px 8px }
.rt-hud button:hover,.rt-hud button[aria-pressed=true] { color:var(--mint); background:#38f5d712 }
.rt-hud :focus-visible { outline:2px solid var(--mint); outline-offset:-2px }
.rt-hud :disabled { opacity:.45; cursor:default }
.rt-hud header,.rt-hud .row,.rt-hud .actions,.rt-hud .metrics,.rt-hud .branch { display:flex; align-items:center; gap:7px }
.rt-hud header { padding:10px 12px; font-weight:600; letter-spacing:.03em }
.rt-hud header strong { color:var(--mint); font-size:15px; letter-spacing:-.04em }
.rt-hud .badge { margin-left:auto; font:10px ui-monospace,monospace; border:1px solid #38f5d738; color:var(--mint);
  padding:4px 6px; border-radius:5px; max-width:42%; overflow:hidden; text-overflow:ellipsis; white-space:nowrap }
.rt-hud nav { display:grid; grid-template-columns:repeat(4,1fr); border-block:1px solid var(--edge); padding:4px }
.rt-hud nav button { border:none; background:none; color:var(--muted); font-weight:600; white-space:nowrap; padding:5px 1px }
.rt-hud section { padding:12px }
.rt-hud .row { justify-content:space-between; min-height:29px; color:var(--muted) }
.rt-hud output,.rt-hud code { font:12px ui-monospace,monospace; color:#e2eff8; overflow-wrap:anywhere }
.rt-hud .metrics { justify-content:space-between; color:var(--muted); font-size:10px; letter-spacing:.07em }
.rt-hud .metrics output { display:block; margin-top:2px; color:var(--mint); font-size:20px; font-weight:600 }
.rt-hud canvas { display:block; width:100%; height:76px; margin:10px 0; border-radius:6px; background:#080d13 }
.rt-hud .pass { display:grid; grid-template-columns:32% 1fr 63px; gap:6px; align-items:center; padding-top:6px }
.rt-hud .pass span,.rt-hud .name { overflow:hidden; text-overflow:ellipsis; white-space:nowrap }
.rt-hud .pass i { height:4px; border-radius:2px; background:var(--mint) }
.rt-hud .pass output { text-align:right }
.rt-hud label.row { padding:7px 0; border-bottom:1px solid var(--edge) }
.rt-hud select { color:#e2eff8; background:#19242e; width:48% }
.rt-hud input { accent-color:var(--mint); cursor:pointer; margin-left:auto; max-width:40% }
.rt-hud input[type=checkbox] { width:16px; height:16px }
.rt-hud .tree { overflow:auto; max-height:min(40vh,340px); scrollbar-width:thin }
.rt-hud .branch { gap:2px; margin:2px 0 }
.rt-hud .branch button { background:none; border:none; padding:3px 5px; min-width:23px }
.rt-hud .branch .name { text-align:left; flex:1 }
.rt-hud .branch .badge { color:var(--muted); border-color:var(--edge) }
.rt-hud .eye::before { content:''; display:inline-block; width:12px; height:8px; border:1px solid; border-radius:80% 0; transform:rotate(45deg);
  background:radial-gradient(circle,currentColor 2px,transparent 2.5px) }
.rt-hud .eye[aria-pressed=false] { opacity:.45; text-decoration:line-through }
.rt-hud .actions { flex-wrap:wrap; margin:9px 0 }
.rt-hud .actions button { flex:1; white-space:nowrap }
.rt-hud .detail { border-top:1px solid var(--edge); margin-top:8px; padding-top:6px; overflow-wrap:anywhere }
.rt-hud textarea { width:100%; height:110px; font:11px ui-monospace,monospace; cursor:text }
.rt-hud small { color:var(--muted); font-size:11px }
`;

function sparkline(canvas, samples) {
  const ctx = canvas.getContext?.('2d');
  if (!ctx) return;
  const w = canvas.width, h = canvas.height, recent = samples.slice(-60);
  const max = Math.max(20, ...recent) * 1.08, y = ms => h - h * ms / max;
  ctx.clearRect(0, 0, w, h);
  ctx.font = '19px monospace'; ctx.lineWidth = 2;
  for (const [ms, color] of [[1000 / 60, '#e9b967'], [1000 / 120, '#83a5c0']]) {
    ctx.strokeStyle = color + '65'; ctx.fillStyle = color;
    ctx.beginPath(); ctx.moveTo(0, y(ms)); ctx.lineTo(w - 96, y(ms)); ctx.stroke();
    ctx.fillText(`${ms === 1000 / 60 ? '16.6' : '8.3'} ms`, w - 91, y(ms) + 6);
  }
  ctx.beginPath(); ctx.lineWidth = 3; ctx.strokeStyle = '#38f5d7';
  recent.forEach((ms, i) => {
    const x = (60 - recent.length + i) * (w - 96) / 59;
    if (i) ctx.lineTo(x, y(ms)); else ctx.moveTo(x, y(ms));
  });
  ctx.stroke();
}

const formatVector = v => v.map(n => n.toFixed(2)).join('  ');
const text = (el, value) => { if (el.textContent !== value) el.textContent = value; };
function element(parent, tag, className = '', content = '') {
  const el = document.createElement(tag);
  el.className = className;
  if (content) el.textContent = content;
  parent.appendChild(el);
  return el;
}
function button(parent, label, click, title = label) {
  const el = element(parent, 'button', '', label);
  el.type = 'button'; el.title = title; el.setAttribute('aria-label', title);
  el.onclick = click;
  return el;
}
function readout(parent, name) {
  const row = element(parent, 'div', 'row');
  element(row, 'span', '', name);
  return element(row, 'output');
}

function perfPanel(panel, renderer, history) {
  const metrics = element(panel, 'div', 'metrics');
  const outputs = ['FPS', '1% LOW', 'AVG MS', 'P95 MS'].map(name => element(element(metrics, 'div', '', name), 'output'));
  const chart = element(panel, 'canvas');
  chart.width = 648; chart.height = 152;
  chart.setAttribute('aria-label', 'Last 60 frames, 16.6 and 8.3 ms budgets');
  const draws = readout(panel, 'Draw calls'), tris = readout(panel, 'Triangles');
  const blood = readout(panel, 'Blood WASM'), gpu = readout(panel, 'GPU time');
  const passes = element(panel, 'div'), rows = [];
  return () => {
    const samples = history.values(), s = telemetry(renderer, samples);
    [s.fps, s.low1Fps, s.frameMs, s.p95Ms].forEach((n, i) => text(outputs[i], samples.length ? n.toFixed(1) : '—'));
    sparkline(chart, samples);
    text(draws, s.draws.toLocaleString()); text(tris, s.triangles.toLocaleString());
    text(blood, s.bloodReady ? `Ready · ${s.bloodMemoryMB.toFixed(1)} MB` : 'Not loaded');
    text(gpu, s.gpuMs === null ? 'Unavailable' : `${s.gpuMs.toFixed(2)} ms`);
    const entries = Object.entries(s.gpuPassMs), total = entries.reduce((sum, [, ms]) => sum + ms, 0);
    entries.forEach(([name, ms], i) => {
      if (!rows[i]) {
        const row = element(passes, 'div', 'pass');
        rows.push({ row, label: element(row, 'span'), bar: element(row, 'i'), time: element(row, 'output') });
      }
      const { label, bar, time } = rows[i];
      text(label, name); label.title = name;
      bar.style.width = `${total ? 100 * ms / total : 0}%`;
      text(time, `${ms.toFixed(2)} ms`);
    });
    while (rows.length > entries.length) rows.pop().row.remove();
  };
}

function postPanel(panel, inspector, renderer, composer) {
  const target = composer ?? renderer;
  const sync = controls.map(([key, label, spec]) => {
    const row = element(panel, 'label', 'row', label), select = Array.isArray(spec);
    const input = element(row, select ? 'select' : 'input');
    input.name = key;
    let output;
    if (select) {
      const labels = ['AgX', 'ACES', 'Linear', 'Reinhard', 'Cineon', 'None'];
      spec.forEach((value, i) => { element(input, 'option', '', labels[i]).value = value; });
    } else if (spec) {
      input.type = 'range'; input.min = '0'; input.max = `${spec}`; input.step = '0.01';
      output = element(row, 'output');
    } else input.type = 'checkbox';
    input.disabled = !target;
    const update = () => {
      const value = !spec ? input.checked : select ? input.value : Number(input.value);
      if (output) text(output, value.toFixed(2));
      inspector.setComposerOption(key, value);
    };
    if (output) input.oninput = update; else input.onchange = update;
    return () => {
      const value = target?.[key] ?? target?.composer?.[key] ?? renderer?.[key];
      if (value === undefined) return;
      if (!spec) input.checked = !!value;
      else if (input.value !== String(value)) input.value = String(value);
      if (output) text(output, Number(value).toFixed(2));
    };
  });
  return () => sync.forEach(update => update());
}

function treePanel(panel, inspector, scene) {
  const list = element(panel, 'div', 'tree'), note = element(panel, 'small');
  const details = element(panel, 'div', 'detail');
  const fields = ['Position', 'Rotation (rad)', 'Scale', 'Material'].map(name => readout(details, name));
  const collapsed = new WeakSet(), rows = [];
  let selected = null;
  function makeRow() {
    const row = { el: element(list, 'div', 'branch') };
    row.fold = button(row.el, '', () => {
      if (collapsed.has(row.node)) collapsed.delete(row.node); else collapsed.add(row.node);
      refresh();
    }, 'Toggle children');
    row.name = button(row.el, '', () => { selected = row.node; refresh(); });
    row.name.className = 'name'; row.type = element(row.el, 'span', 'badge');
    row.eye = button(row.el, '', () => inspector.toggleNodeVisibility(row.node));
    row.eye.className = 'eye';
    return row;
  }
  function refresh() {
    let count = 0;
    walk(scene, (o, depth) => {
      const row = rows[count] ??= makeRow();
      count++;
      row.node = o; row.el.style.paddingLeft = `${depth * 12}px`;
      const type = nodeType(o), name = o.name || type, open = !collapsed.has(o);
      row.fold.disabled = !childCount(o) || depth === 6;
      text(row.fold, row.fold.disabled ? '·' : open ? '▾' : '▸');
      row.fold.setAttribute('aria-expanded', String(open));
      text(row.name, name); row.name.title = name; row.name.setAttribute('aria-label', `Inspect ${name}`);
      row.name.setAttribute('aria-pressed', String(selected === o));
      text(row.type, type); row.type.title = type;
      row.eye.setAttribute('aria-label', `Toggle ${name} visibility`);
      row.eye.setAttribute('aria-pressed', String(o.visible !== false));
      row.eye.title = o.visible === false ? 'Show' : 'Hide';
      return open;
    }, 6, 256);
    while (rows.length > count) rows.pop().el.remove();
    if (!rows.some(row => row.node === selected)) selected = null;
    text(note, count === 256 ? 'Showing first 256 nodes' : count ? 'Select a node for local transforms' : 'No scene nodes');
    details.hidden = !selected;
    if (selected) {
      text(fields[0], formatVector(xyz(selected.position)));
      text(fields[1], formatVector(xyz(selected.rotation)));
      text(fields[2], formatVector(xyz(selected.scale, 1)));
      text(fields[3], materialType(selected.material) || '—');
    }
  }
  return refresh;
}

function cameraPanel(panel, inspector, renderer, camera, options) {
  const position = readout(panel, 'Position'), fov = readout(panel, 'Field of view');
  const actions = element(panel, 'div', 'actions');
  const reset = button(actions, 'Reset camera', () => inspector.resetCamera());
  const copy = button(actions, 'Copy camera JSON', async () => {
    const json = JSON.stringify(cameraInfo(camera), null, 2);
    try { await navigator.clipboard.writeText(json); text(status, 'Camera copied'); }
    catch { showJSON(json); }
  });
  reset.disabled = copy.disabled = !camera;
  const wire = element(element(panel, 'label', 'row', 'Static mesh wireframe'), 'input');
  wire.type = 'checkbox'; wire.onchange = () => inspector.setWireframe(wire.checked);
  const actions2 = element(panel, 'div', 'actions');
  const pause = button(actions2, 'Pause', () => inspector.setPaused(!inspector.paused));
  const step = button(actions2, 'Step', () => inspector.step());
  pause.disabled = step.disabled = !(options.onPauseChange || renderer?.render || renderer?.xr?._loop);
  button(actions2, 'Dump snapshot JSON', () => showJSON(JSON.stringify(inspector.getSnapshot(), null, 2)));
  const status = element(panel, 'small'), json = element(panel, 'textarea');
  status.setAttribute('role', 'status'); json.setAttribute('aria-label', 'JSON export');
  json.hidden = true; json.readOnly = true;
  function showJSON(value) {
    json.value = value; json.hidden = false; json.select?.(); text(status, 'JSON ready to copy');
  }
  return () => {
    text(position, camera ? formatVector(xyz(camera.position)) : '—');
    text(fov, Number.isFinite(camera?.fov) ? `${camera.fov.toFixed(1)}°` : '—');
    wire.checked = inspector.wireframe;
    text(pause, inspector.paused ? 'Resume' : 'Pause'); pause.setAttribute('aria-label', pause.textContent);
  };
}

function createHud(inspector, renderer, scene, camera, history, options) {
  const root = document.createElement('div');
  root.className = 'three-rt-inspector'; root.hidden = !inspector.visible;
  const shadow = root.attachShadow?.({ mode: 'open' }) ?? root;
  element(shadow, 'style', '', styles);
  const hud = element(shadow, 'aside', 'rt-hud');
  hud.setAttribute('aria-label', 'three.rt inspector');
  const header = element(hud, 'header');
  element(header, 'strong', '', 'three.rt'); element(header, 'span', '', 'Inspector');
  const badge = element(header, 'span', 'badge');
  const collapse = button(header, '−', () => {
    body.hidden = !body.hidden; text(collapse, body.hidden ? '+' : '−');
    collapse.setAttribute('aria-expanded', String(!body.hidden)); refresh();
  }, 'Toggle inspector panels');
  collapse.setAttribute('aria-expanded', 'true');
  const body = element(hud, 'div'), nav = element(body, 'nav');
  let active = 0;
  const tabs = ['Perf & GPU', 'Post & Tone', 'Scene Tree', 'Camera'].map((name, index) => {
    const tab = button(nav, name, () => { active = index; selectTab(); });
    const panel = element(body, 'section');
    panel.setAttribute('aria-label', index === 3 ? 'Camera & Wireframe' : name);
    return { tab, panel };
  });
  const updates = [perfPanel(tabs[0].panel, renderer, history), postPanel(tabs[1].panel, inspector, renderer, options.composer),
    treePanel(tabs[2].panel, inspector, scene), cameraPanel(tabs[3].panel, inspector, renderer, camera, options)];
  function refresh() {
    if (!inspector.visible) return;
    text(badge, inspector.paused ? 'PAUSED' : backendOf(renderer).toUpperCase());
    if (!body.hidden) updates[active]();
  }
  function selectTab() {
    tabs.forEach(({ tab, panel }, i) => { panel.hidden = i !== active; tab.setAttribute('aria-pressed', String(i === active)); });
    refresh();
  }
  selectTab();
  (options.container ?? document.body).appendChild(root);
  const win = document.defaultView ?? globalThis.window ?? globalThis;
  const keys = win.addEventListener ? win : document;
  const hotkey = options.hotkey ?? 'Backquote';
  function keydown(event) {
    const target = event.composedPath?.()[0] ?? event.target;
    if (event.repeat || event.ctrlKey || event.metaKey || event.altKey || event.isComposing || target?.isContentEditable ||
        /^(INPUT|SELECT|TEXTAREA)$/i.test(target?.tagName)) return;
    if (event.code === hotkey || event.key === hotkey || (hotkey === 'Backquote' && event.key === '`')) {
      event.preventDefault?.(); inspector.toggle();
    }
  }
  if (hotkey) keys.addEventListener?.('keydown', keydown);
  const clock = win.requestAnimationFrame ? win : globalThis;
  let raf, lastTime, lastFrame, lastPaint = -Infinity;
  function tick(time) {
    if (inspector.disposed) return;
    const frame = renderer?.info?.render?.frame;
    if (inspector.paused || document.hidden) lastTime = undefined;
    else if (!history.manual && (frame === undefined || frame !== lastFrame)) {
      if (lastTime !== undefined) history.add(time - lastTime, false);
      lastTime = time; lastFrame = frame;
    }
    if (time - lastPaint >= 200) { lastPaint = time; refresh(); }
    if (!inspector.disposed) raf = clock.requestAnimationFrame(tick);
  }
  raf = clock.requestAnimationFrame?.(tick);
  return { root, refresh, dispose() {
    if (raf !== undefined) clock.cancelAnimationFrame?.(raf);
    if (hotkey) keys.removeEventListener?.('keydown', keydown);
    if (root.remove) root.remove(); else root.parentNode?.removeChild(root);
    // Release per-control closures even if an embedding application kept the host.
    shadow.replaceChildren?.();
  } };
}
