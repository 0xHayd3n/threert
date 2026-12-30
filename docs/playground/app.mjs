import * as T from '../../src/threejs_shim.mjs';
import { mountInspector } from '../../src/addon_inspector.mjs';
import { GridNavMap, computeDistanceField2D } from '../../src/addon_grid_nav.mjs';
import { Crowd2D } from '../../src/addon_crowd2d.mjs';
import {
  BloodParticleBuffer, float32ToFloat16Fast, getCompiledBloodModule, initBloodEngine,
  isBloodReady, mulMat4Batch, radixSortU32, stepParticlesSoA,
} from '../../src/blood_runtime.mjs';

const $ = id => document.getElementById(id);
const tau = 2 * Math.PI;
const clamp = (x, min, max) => Math.max(min, Math.min(max, x));
function randomStream(seed) {
  return () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296);
}

// Each visit owns its listeners, scheduled frames and resources, including late GPU initialization.
function animate(signal, frame) {
  let last, handle;
  function tick(now) {
    if (signal.aborted) return;
    const delta = (now - (last ?? now)) / 1000;
    last = now;
    frame(Math.min(delta, .05), now);
    handle = requestAnimationFrame(tick);
  }
  handle = requestAnimationFrame(tick);
  signal.addEventListener('abort', () => cancelAnimationFrame(handle));
}

async function boot() {
  await T.initRattleEngine(new URL('../../wasm/threert_blood.wasm', import.meta.url), { required: false, mode: 'blood' });
  for (const label of document.querySelectorAll('.engine')) {
    label.textContent = isBloodReady() ? 'Blood WASM · SIMD128' : 'Pure JS fallback';
  }
  const buttons = document.querySelectorAll('[data-demo]');
  let visit;
  function select(id) {
    visit?.abort();
    visit = new AbortController();
    const { signal } = visit;
    for (const button of buttons) button.setAttribute('aria-pressed', button.dataset.demo === id);
    for (const control of ['inspect', 'pause', 'reset']) $(control).disabled = true;
    $('inspect').setAttribute('aria-pressed', 'false');
    $('inspect').title = 'Inspect a live 3D scene';
    $('studio').hidden = id === 'lab' || id === 'benchmark';
    $('lab').hidden = id !== 'lab';
    $('benchmark').hidden = id !== 'benchmark';
    document.querySelector('main').scrollTop = 0;
    if (id === 'lab') return startLab(signal);
    if (id === 'benchmark') return startBenchmarks(signal);
    startStudio(id === 'stress', signal).catch(error => {
      if (signal.aborted) return;
      visit.abort();
      $('backend').textContent = '3D unavailable';
      $('status').hidden = false;
      $('status').textContent = `WebGPU or WebGL2 is needed for this scene. ${error.message} Try Grid-Nav or Benchmark instead.`;
    });
  }
  for (const button of buttons) button.onclick = () => {
    if (button.getAttribute('aria-pressed') !== 'true') select(button.dataset.demo);
  };
  window.addEventListener('pagehide', event => { if (!event.persisted) visit.abort(); });
  select('foundry');
}

async function startStudio(stress, signal) {
  const count = stress ? 25000 : 2048;
  $('title').textContent = stress ? '25,000 Instances' : 'Orbital Foundry';
  $('details').textContent = stress ? 'Metallic octahedra · Frustum culling & packing every frame' : 'PBR metal · Transmissive glass · 2,048 orbiting shards';
  $('pipeline').textContent = '';
  $('visible').textContent = $('fps').textContent = '—';
  $('pause').textContent = 'Pause';
  $('backend').textContent = 'Starting';
  $('status').textContent = 'Preparing renderer…';
  $('status').hidden = false;
  const chart = $('spark').getContext('2d');
  chart.clearRect(0, 0, 162, 54);
  const options = {
    antialias: false, fxaa: true, toneMapping: T.AgXToneMapping, exposure: 1.16,
    ssao: !stress, shadows: !stress, bloom: !stress, bloomStrength: .48, bloomThreshold: 1.15,
    onError(error) {
      if (!signal.aborted) {
        $('status').hidden = false;
        $('status').textContent = error.message;
      }
    },
  };
  let renderer;
  try {
    renderer = await T.createAutoRenderer(options);
  } catch (error) {
    if (signal.aborted) return;
    // A WebGPU canvas cannot change context type after configuration. Retry on a fresh one.
    if (!navigator.gpu) throw error;
    renderer = await T.createAutoRenderer({ ...options, backend: 'webgl2' });
  }
  const canvas = renderer.domElement;
  function releaseRenderer() {
    renderer.dispose(); canvas.remove();
    // Release the browser's finite context slot as well as the renderer-owned GL objects.
    if (renderer.backend === 'webgl2') canvas.getContext('webgl2')?.getExtension('WEBGL_lose_context')?.loseContext();
  }
  if (signal.aborted) return releaseRenderer();
  $('viewport').replaceChildren(canvas);
  const scene = new T.Scene();
  scene.name = $('title').textContent;
  const camera = new T.PerspectiveCamera(stress ? 52 : 40, 1, .08, 180);
  camera.position.set(...(stress ? [18, 8.2, 23] : [0, 1.6, 9.4]));
  camera.lookAt(0, 0, 0);
  const controls = new T.OrbitControls(camera, canvas);
  controls.minDistance = stress ? 4 : 3.6;
  controls.maxDistance = stress ? 74 : 18;
  controls.maxPolarAngle = Math.PI * .53;
  controls.noPan = true;
  let orbit = stress, time = 0, inspector, resize, observer, soa;
  controls.addEventListener('start', () => { orbit = false; }, { signal });
  signal.addEventListener('abort', () => {
    resize?.disconnect(); observer?.disconnect(); inspector?.dispose(); controls.dispose();
    scene.traverse(node => { if (node.isInstancedMesh) node.dispose(); });
    scene.dispose(); soa?.dispose(); releaseRenderer();
  });

  if (isBloodReady()) soa = new T.RattleSoaScene({ capacity: count });
  const lighting = createLights(scene, stress);
  const updateMachine = stress ? null : createFoundry(scene);
  const instances = createInstances(scene, camera, soa, stress, count);
  const axis = new T.Vector3(0, 1, 0);
  function render(dt) {
    time += dt;
    if (orbit) camera.position.applyAxisAngle(axis, dt * .1);
    controls.update();
    lighting(time);
    if (!stress) {
      scene.fog.near = camera.position.length() + 1.5;
      scene.fog.far = scene.fog.near + 12;
      updateMachine(time);
    }
    const visible = instances(time);
    renderer.render(scene, camera);
    return visible;
  }
  function fit() {
    const w = Math.max(1, canvas.clientWidth), h = Math.max(1, canvas.clientHeight);
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2, Math.sqrt(1800000 / (w * h))));
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    // Maintain framing when a phone has much less horizontal than vertical space.
    camera.fov = stress ? 52 : Math.atan(Math.tan(20 * Math.PI / 180) / Math.min(1, camera.aspect * 1.2)) * 360 / Math.PI;
    camera.updateProjectionMatrix();
    if (inspector?.paused) render(0);
  }
  fit();
  resize = new ResizeObserver(fit);
  resize.observe($('viewport'));
  inspector = mountInspector(renderer, scene, camera, {
    hotkey: 'Backquote', container: $('inspector'), visible: false,
    onPauseChange(paused) {
      $('pause').textContent = paused ? 'Resume' : 'Pause';
      if (paused) $('fps').textContent = '—';
    },
    onStep: () => render(1 / 60),
  });
  observer = new MutationObserver(() => $('inspect').setAttribute('aria-pressed', String(inspector.visible)));
  observer.observe(inspector.root, { attributes: true, attributeFilter: ['hidden'] });
  $('inspect').addEventListener('click', () => inspector.toggle(), { signal });
  $('pause').addEventListener('click', () => inspector.setPaused(!inspector.paused), { signal });
  $('reset').addEventListener('click', () => { controls.reset(); orbit = stress; render(0); }, { signal });
  for (const control of ['inspect', 'pause', 'reset']) $(control).disabled = false;
  $('backend').textContent = renderer.backend === 'webgpu' ? 'WebGPU' : 'WebGL2';
  const indirect = soa && renderer.capabilities.indirectFirstInstance;
  function describePipeline() {
    $('pipeline').textContent = stress
      ? `${soa ? '80-byte SoA' : 'CPU frustum'} / ${indirect ? 'drawIndexedIndirect' : 'Instanced draw'}`
      : `Studio 01 / ${renderer.toneMapping}${renderer.bloom ? ' + HDR bloom' : ''}`;
  }
  describePipeline();
  $('visible').textContent = render(0).toLocaleString('en-US');
  $('status').hidden = true;
  let frames = 0, start;
  const samples = [];
  animate(signal, (dt, now) => {
    if (inspector.paused) { start = undefined; frames = 0; return; }
    const visible = render(dt);
    start ??= now;
    if (now - start >= 300) {
      const fps = frames * 1000 / (now - start);
      describePipeline();
      $('fps').textContent = fps.toFixed(0);
      $('visible').textContent = visible.toLocaleString('en-US');
      samples.push(fps);
      if (samples.length > 28) samples.shift();
      chart.clearRect(0, 0, 162, 54);
      chart.strokeStyle = '#67f4d1'; chart.lineWidth = 3; chart.beginPath();
      const high = Math.max(60, ...samples);
      samples.forEach((n, i) => chart.lineTo(162 - (samples.length - 1 - i) * 6, 51 - n * 45 / high));
      chart.stroke();
      frames = 0; start = now;
    }
    frames++;
  });
}

function add(parent, object, name, x = 0, y = 0, z = 0) {
  object.name = name;
  object.position.set(x, y, z);
  parent.add(object);
  return object;
}
const metal = (color, roughness = .24, metalness = .83) => new T.MeshPhysicalMaterial({
  color, roughness, metalness, clearcoat: .28, clearcoatRoughness: .16,
});
const glow = (r, g, b) => new T.MeshBasicMaterial({ color: new T.Color(r, g, b) });

function createLights(scene, stress) {
  scene.background = new T.Color(0x081221);
  scene.fog = stress ? new T.FogExp2(0x081221, .025) : new T.Fog(0x081221, 11, 23);
  const key = add(scene, new T.DirectionalLight(0xffeed6, 4.2), 'Softbox', -5, 9, 4);
  key.castShadow = true;
  key.shadow.normalBias = .01;
  add(scene, new T.DirectionalLight(0x77ceff, 3.6), 'Rim', 6, 3, -5);
  add(scene, new T.HemisphereLight(0xadceff, 0x493033, .84), 'Skylight');
  const ice = add(scene, new T.PointLight(0x36dfff, 24, stress ? 26 : 10), 'Ion light');
  const fire = add(scene, new T.PointLight(0xff7624, 34, stress ? 25 : 10), 'Amber light');
  const r = stress ? 12 : 2.7;
  return t => {
    const a = t * .64;
    ice.position.set(r * Math.sin(a), stress ? 4 : 1.2, r * Math.cos(a));
    fire.position.set(-r * Math.cos(a), stress ? 3 : -.7, r * Math.sin(a));
    ice.intensity = (stress ? 350 : 15) * (1 + .26 * Math.sin(3 * t));
    fire.intensity = (stress ? 460 : 28) * (1 + .32 * Math.cos(2 * t));
  };
}

function createFoundry(scene) {
  const gold = metal(0xf1a956), silver = metal(0xb0cedf), steel = metal(0x21364a, .42, .64);
  const cyan = glow(.12, 4, 5.5), ember = glow(7, 2.4, .35);
  function part(parent, geometry, material, name, y = 0) {
    const mesh = add(parent, new T.Mesh(geometry, material), name, 0, y);
    mesh.castShadow = mesh.receiveShadow = !material.isMeshBasicMaterial;
    return mesh;
  }
  function hoop(parent, radius, width, material) {
    return part(parent, new T.TorusGeometry(radius, width, 12, 144), material, 'Orbit rail');
  }
  // Radial graduations and light traps share a draw rather than hundreds of scene nodes.
  function dial(parent, radius, count, material) {
    const ticks = add(parent, new T.InstancedMesh(new T.BoxGeometry(.025, .076, .036), material, count), 'Scale');
    const pose = new T.Group();
    for (let i = 0; i < count; i++) {
      const a = tau * i / count;
      pose.position.set(radius * Math.cos(a), radius * Math.sin(a), 0);
      pose.rotation.z = a - Math.PI / 2;
      pose.scale.y = i % 6 === 0 ? 2.1 : .7;
      pose.updateMatrix(); ticks.setMatrixAt(i, pose.matrix);
    }
  }
  const rings = [2.25, 1.78, 1.32].map((radius, i) => {
    const ring = add(scene, new T.Group(), `Gimbal ${i + 1}`);
    hoop(ring, radius, .082, i === 1 ? silver : gold);
    hoop(ring, radius - .115, .022, silver);
    hoop(ring, radius + .082, .012, i === 1 ? cyan : ember);
    dial(ring, radius - .18, 72, i === 1 ? gold : silver);
    for (const sign of [-1, 1]) {
      part(ring, new T.CylinderGeometry(.14, .14, .27, 24), steel, 'Bearing', radius * sign);
      part(ring, new T.SphereGeometry(.091, 16, 10), i === 1 ? cyan : ember, 'Beacon', (radius + .124) * sign);
    }
    return ring;
  });
  const glass = new T.MeshPhysicalMaterial({
    color: 0x59eaff, transmission: .89, roughness: .065, metalness: .04, clearcoat: 1,
    transparent: true, opacity: .92, depthWrite: false, side: T.DoubleSide, rim: 1.6,
    ior: 1.7, thickness: .35, dispersion: .24,
  });
  const core = part(scene, new T.OctahedronGeometry(.91), glass, 'Crystal shell');
  core.scale.y = 1.26;
  const heart = part(core, new T.OctahedronGeometry(.6), new T.MeshPhysicalMaterial({
    color: 0x04b9ee, emissive: 0x0078a4, emissiveIntensity: 1.6, roughness: .14, metalness: .55, rim: 2.4,
  }), 'Refractor');
  heart.scale.y = 1.23;
  const base = add(scene, new T.Group(), 'Turntable', 0, -2.68, 0);
  const deck = new T.MeshStandardMaterial({ color: 0x0f2132, roughness: .62, metalness: .9 });
  part(base, new T.CylinderGeometry(30, 30, .1, 96), deck, 'Deck', -.24);
  part(base, new T.CylinderGeometry(3.75, 3.86, .18, 128), steel, 'Plinth', -.1);
  base.rotation.y = .2;
  const face = add(base, new T.Group(), 'Calibration');
  face.rotation.x = -Math.PI / 2;
  for (const radius of [1, 1.12, 2.51, 3.56, 3.68]) hoop(face, radius, .017, radius === 1 || radius === 3.56 ? cyan : gold);
  dial(face, 3.34, 144, gold);
  return t => {
    rings[0].rotation.set(.48 + .24 * Math.sin(.42 * t), .4 * t - .4, .65);
    rings[1].rotation.set(.5 * t + .68, -.52 * t + .55, -.65);
    rings[2].rotation.set(-.71 * t - .7, .75 * t, .45 * t);
    core.rotation.set(.13 * Math.cos(t), t * .7 + .55, .15 * Math.sin(t));
    heart.rotation.y = -t;
    heart.material.emissiveIntensity = 1.8 + .7 * Math.sin(t * 2.8);
    base.rotation.y = -.12 * t;
  };
}

function createInstances(scene, camera, soa, stress, count) {
  const geometry = new T.OctahedronGeometry();
  // Preserve the polyhedron's split normals but supply indices for drawIndexedIndirect.
  geometry.setIndex(Array.from({ length: geometry.attributes.position.count }, (_, i) => i));
  const material = metal(0xffffff, .26, .74);
  const mesh = add(scene, new T.InstancedMesh(geometry, material, soa ? 0 : count), stress ? 'Wave field' : 'Orbital shards');
  mesh.frustumCulled = false;
  mesh.castShadow = mesh.receiveShadow = stress;
  soa?.setMeshes([{ indexCount: geometry.index.count }]);
  const rng = randomStream(14);
  const colors = [0x345d86, 0x4cb3ce, 0x96fbd5, 0xe5f5ff, 0xff9841].map(c => new T.Color(c));
  const items = Array.from({ length: count }, (_, i) => {
    const x = (i % 200 - 99.5) * .36, z = (Math.floor(i / 200) - 62) * .36;
    const wave = Math.sin(.44 * x + .22 * z) + Math.cos(.63 * z - .12 * x) + Math.sin(.7 * Math.hypot(x, z));
    const s = stress ? .14 + rng() * .045 : .014 + rng() ** 3 * .062;
    const color = stress ? colors[clamp(Math.floor(2.25 + wave * .88), 0, 4)] : colors[rng() < .53 ? 4 : i % 4];
    if (soa) soa.setMeta(soa.spawn(), { color });
    return {
      x, y: wave * .92, z, color, angle: rng() * tau, radius: 3.1 + rng() ** 2 * 2.75,
      tilt: i % 3 ? .23 : -.26, lift: (rng() - .5) * .46, speed: .17 + rng() * .2,
      sx: stress ? s : .38 * s, sy: stress ? s * (1.5 + rng() * 1.4) : .4 * s, sz: s,
    };
  });
  const frustum = new T.Frustum(), vp = new T.Matrix4();
  const sphere = new T.Sphere(), pose = new T.Group();
  function pack(t) {
    let visible = 0;
    for (let i = 0; i < count; i++) {
      const item = items[i];
      const { sx, sy, sz } = item;
      let { x, y, z, angle } = item;
      if (!stress) {
        angle += t * item.speed;
        x = Math.cos(angle) * item.radius;
        z = Math.sin(angle) * item.radius;
        y = x * item.tilt + item.lift + .16 * Math.sin(3 * angle);
      }
      if (soa) {
        soa.setTransform(i, x, y, z, 0, -Math.sin(angle / 2), 0, Math.cos(angle / 2), sx, sy, sz);
      } else {
        sphere.center.set(x, y, z); sphere.radius = Math.max(sy, sz);
        if (!frustum.intersectsSphere(sphere)) continue;
        pose.position.copy(sphere.center); pose.rotation.y = -angle; pose.scale.set(sx, sy, sz);
        pose.updateMatrix(); mesh.setMatrixAt(visible, pose.matrix); mesh.setColorAt(visible++, item.color);
      }
    }
    if (!soa) mesh.count = visible;
  }
  // Static wave transforms stay resident. Blood still culls and repacks the 80-byte stream every frame.
  if (soa && stress) pack(0);
  return t => {
    camera.updateMatrixWorld(true);
    frustum.setFromProjectionMatrix(vp.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse));
    if (!soa || !stress) pack(t);
    if (soa) {
      soa.updateAndCull(frustum);
      soa.bindIndirectMesh(mesh);
    }
    return mesh.count;
  };
}

function pointer(event) {
  const { left, top, width, height } = event.currentTarget.getBoundingClientRect();
  return [clamp((event.clientX - left) / width, 0, .99999), clamp((event.clientY - top) / height, 0, .99999)];
}

function startLab(signal) {
  const grid = $('grid'), ctx = grid.getContext('2d');
  const n = 64, cell = grid.width / n, endpoints = [3, 5, 60, 58];
  let map, previous, paint;
  function redraw() {
    const distances = map.updateClearance();
    ctx.fillStyle = '#08131e'; ctx.fillRect(0, 0, grid.width, grid.height);
    for (let i = 0; i < distances.length; i++) {
      const light = Math.min(1, distances[i] / 9);
      ctx.fillStyle = map.blocked[i] ? '#9bb2c9' : `hsl(${220 - light * 37} 62% ${10 + light * 25}%)`;
      ctx.fillRect((i % n) * cell, Math.floor(i / n) * cell, cell - .6, cell - .6);
    }
    ctx.lineJoin = 'round';
    for (const mode of ['theta', 'jps']) {
      const theta = mode === 'theta';
      const label = theta ? 'Lazy Theta*' : isBloodReady() ? 'JPS' : 'A* (JS)';
      const path = map.findPath(...endpoints, { mode });
      let length = 0;
      ctx.strokeStyle = theta ? '#67f4d1' : '#ffb263';
      ctx.lineWidth = theta ? 5 : 3.5;
      ctx.setLineDash(theta ? [] : [8, 4]);
      ctx.beginPath();
      path?.forEach(({ x, y }, i) => {
        if (i) length += Math.hypot(x - path[i - 1].x, y - path[i - 1].y);
        ctx.lineTo((x + .5) * cell, (y + .5) * cell);
      });
      ctx.stroke();
      $(mode).textContent = `${label} · ${path ? `${length.toFixed(1)} cells` : 'no route'}`;
    }
    for (const i of [0, 2]) {
      ctx.fillStyle = '#fff'; ctx.beginPath();
      ctx.arc((endpoints[i] + .5) * cell, (endpoints[i + 1] + .5) * cell, 8, 0, tau); ctx.fill();
    }
  }
  function resetMaze() {
    map = new GridNavMap(n);
    for (let i = 1; i <= 7; i++) {
      const gap = [0, 20, 43, 29, 12, 42, 32, 50][i];
      for (let y = 0; y < n; y++) if (Math.abs(y - gap) > 3) map.setBlocked(i * 8, y);
      for (let x = 1; x <= 5; x++) map.setBlocked(i * 8 - x, gap + (i % 2 ? 10 : -9));
    }
    redraw();
  }
  resetMaze();
  $('restore').addEventListener('click', resetMaze, { signal });
  function stroke(event) {
    if (!grid.hasPointerCapture(event.pointerId)) return;
    const [x, y] = pointer(event).map(v => Math.floor(v * n));
    if (!previous) paint = !map.blocked[y * n + x];
    const [px, py] = previous ?? [x, y];
    const steps = Math.max(1, Math.abs(x - px), Math.abs(y - py));
    for (let i = 1; i <= steps; i++) {
      const u = Math.round(px + (x - px) * i / steps), v = Math.round(py + (y - py) * i / steps);
      if ((u === endpoints[0] && v === endpoints[1]) || (u === endpoints[2] && v === endpoints[3])) continue;
      map.setBlocked(u, v, paint);
    }
    previous = [x, y]; redraw();
  }
  grid.addEventListener('pointerdown', event => {
    previous = null; grid.setPointerCapture(event.pointerId); stroke(event);
  }, { signal });
  grid.addEventListener('pointermove', stroke, { signal });
  startCrowd(signal);
}

function startCrowd(signal) {
  const canvas = $('crowd'), ctx = canvas.getContext('2d'), size = canvas.width, mid = size / 2;
  const crowd = new Crowd2D({ horizonInf: 1, socialRange: 12, maxForce: 4 });
  let agents, hazard;
  function restart() {
    agents = Array.from({ length: 48 }, (_, id) => {
      const a = id * tau / 48, r = 190 + 25 * (id % 4);
      const x = mid + r * Math.cos(a), y = mid + r * Math.sin(a);
      return { id, x, y, r, goal: a + 2.3, vx: 0, vy: 0, radius: 7, maxSpeed: 95, trail: [] };
    });
  }
  restart();
  $('restart').addEventListener('click', restart, { signal });
  for (const type of ['pointermove', 'pointerdown']) canvas.addEventListener(type, event => {
    const [x, y] = pointer(event);
    hazard = { x: x * size, y: y * size, radius: 78 };
  }, { signal });
  canvas.addEventListener('pointerleave', () => { hazard = null; }, { signal });
  function circle(x, y, radius, color, fill = false) {
    ctx.beginPath(); ctx.arc(x, y, radius, 0, tau);
    if (fill) { ctx.fillStyle = color; ctx.fill(); }
    else { ctx.strokeStyle = color; ctx.stroke(); }
  }
  animate(signal, dt => {
    ctx.clearRect(0, 0, size, size);
    ctx.lineWidth = 1.5;
    for (let r = 50; r <= 300; r += 50) circle(mid, mid, r, '#1a3348');
    if (hazard) {
      circle(hazard.x, hazard.y, hazard.radius, '#ff756522', true);
      circle(hazard.x, hazard.y, hazard.radius, '#ff7565');
    }
    for (const a of agents) {
      // Offset successive crossings so the entire crowd doesn't deadlock at the origin.
      const dx = mid + a.r * Math.cos(a.goal) - a.x, dy = mid + a.r * Math.sin(a.goal) - a.y;
      const distance = Math.hypot(dx, dy);
      if (distance < 14) a.goal += 2.2 + (a.id % 5) * .08;
      const speed = 84 / Math.max(1, distance);
      a.prefVx = dx * speed; a.prefVy = dy * speed;
    }
    const result = crowd.stepFused(agents, hazard ? [hazard] : []);
    for (const a of agents) {
      const i = a.id * 6;
      a.vx = result[i] + 33 * result[i + 3]; a.vy = result[i + 1] + 33 * result[i + 4];
      a.x = clamp(a.x + dt * a.vx, 8, size - 8); a.y = clamp(a.y + dt * a.vy, 8, size - 8);
      const color = a.id % 2 ? '#67f4d1' : '#ffb263';
      a.trail.push([a.x, a.y]);
      if (a.trail.length > 32) a.trail.shift();
      ctx.beginPath(); ctx.strokeStyle = color + '88'; ctx.lineWidth = 2.5;
      for (const [x, y] of a.trail) ctx.lineTo(x, y);
      ctx.stroke(); circle(a.x, a.y, a.radius, color, true);
    }
  });
}

const kernels = [
  ['float32ToFloat16Fast', '65,536 floats'], ['mulMat4Batch', '4,096 pairs'],
  ['radixSortU32', '32,768 keys'], ['stepParticlesSoA', '32,768 particles'],
  ['computeDistanceField2D', '128 × 128 cells'],
];

function startBenchmarks(signal) {
  const button = $('run'), status = $('progress');
  let worker;
  const rows = kernels.map(([name, size]) => {
    const row = document.createElement('div');
    row.className = 'result';
    row.innerHTML = `<span>${name}<small>${size}</small></span><span class="amber"></span><span class="mint"></span><span></span>`;
    return row;
  });
  $('rows').replaceChildren(...rows);
  function reset() {
    button.disabled = false;
    status.textContent = isBloodReady() ? 'Ready · 5 samples per kernel' : 'WASM unavailable · Pure JS timings only';
    for (const row of rows) for (const cell of Array.from(row.children).slice(1)) cell.textContent = '—';
  }
  reset();
  function finish(message) {
    worker?.terminate(); worker = null;
    button.disabled = false; status.textContent = message;
  }
  signal.addEventListener('abort', () => worker?.terminate());
  button.addEventListener('click', () => {
    reset(); button.disabled = true;
    status.textContent = 'Warming up…';
    try {
      worker = new Worker(import.meta.url, { type: 'module' });
      worker.onerror = event => { event.preventDefault(); finish('Worker unavailable. Check your browser settings.'); };
      worker.onmessage = ({ data }) => {
        if (data.done) return finish(data.done);
        const { index, js, wasm } = data, cells = rows[index].children;
        const longest = Math.max(js, wasm || 0);
        for (const [column, ms] of [[1, js], [2, wasm]]) {
          if (!ms) continue;
          cells[column].textContent = `${ms.toFixed(3)} ms`;
          const bar = document.createElement('i'); bar.className = 'bar';
          bar.style.setProperty('--value', `${ms / longest * 100}%`); cells[column].append(bar);
        }
        if (wasm) cells[3].textContent = `${(js / wasm).toFixed(2)}×`;
        status.textContent = `${wasm ? 'Blood WASM' : 'Pure JS'} · ${index + 1} of ${kernels.length}`;
      };
      worker.postMessage(getCompiledBloodModule());
    } catch { finish('Unable to start the benchmark worker.'); }
  }, { signal });
}

function medianMs(run) {
  // Amortize coarse browser timers. Calibration, allocation and worker startup are not timed.
  let reps = 1;
  function sample() {
    const start = performance.now();
    for (let i = 0; i < reps; i++) run();
    return performance.now() - start;
  }
  run(); run();
  while (sample() < 8 && reps < 4096) reps *= 2;
  return Array.from({ length: 5 }, sample).sort((a, b) => a - b)[2] / reps;
}

function runSuite(report) {
  const rand = randomStream(2026), n = 32768;
  const a = Float32Array.from({ length: n * 2 }, rand), b = Float32Array.from(a, rand);
  const half = new Uint16Array(a.length), matrices = new Float32Array(a.length);
  const keys = Uint32Array.from({ length: n }, () => rand() * 2 ** 32), order = new Uint32Array(n);
  const obstacles = Uint8Array.from({ length: 128 ** 2 }, () => rand() < .075), edt = new Float32Array(obstacles.length);
  const particles = isBloodReady() ? new BloodParticleBuffer(n) : null;
  const columns = particles ?? {}, names = ['px', 'py', 'pz', 'vx', 'vy', 'vz', 'age', 'life'];
  try {
    for (const key of names) {
      if (!particles) columns[key] = new Float32Array(n);
      columns[key].set(Float32Array.from({ length: n }, rand));
    }
    columns.life.fill(1e6);
    const args = [n, 1 / 60, .998, 0, -9.81, 0];
    const jsArgs = particles ? null : [...names.map(key => columns[key]), ...args, new Uint32Array(n)];
    const jobs = [
      () => float32ToFloat16Fast(a, half),
      () => mulMat4Batch(a, b, 4096, matrices),
      () => radixSortU32(keys, n, order),
      () => particles ? particles.step(...args) : stepParticlesSoA(...jsArgs),
      () => computeDistanceField2D(obstacles, 128, 1, edt),
    ];
    jobs.forEach((run, index) => report(index, medianMs(run)));
  } finally { particles?.dispose(); }
}

if (typeof document !== 'undefined') {
  boot();
} else {
  // A fresh worker has no attached engine, so the first pass uses the actual library JS fallbacks.
  // Attach the already compiled Blood module only for pass two, never changing the page's engine.
  self.onmessage = async ({ data: module }) => {
    try {
      const times = [];
      runSuite((index, js) => { times[index] = js; postMessage({ index, js }); });
      if (module) {
        await initBloodEngine(module, { required: true });
        runSuite((index, wasm) => postMessage({ index, js: times[index], wasm }));
      }
      postMessage({ done: module ? 'Complete · 5 kernels compared' : 'Complete · Pure JS only (WASM unavailable)' });
    } catch (error) { postMessage({ done: `Benchmark stopped: ${error.message}` }); }
  };
}
