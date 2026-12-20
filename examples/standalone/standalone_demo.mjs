import * as T from '../../src/threejs_shim.mjs';

const $ = id => document.getElementById(id), canvas = $('view');
const query = new URLSearchParams(location.search), events = new AbortController();
const on = (target,type,handler) => target.addEventListener(type,handler,{signal:events.signal});
const raf = () => new Promise(requestAnimationFrame), tau = 2*Math.PI;
const errors = [], keys = ['ssao','bloom','shadows','fxaa'];
const targets = {Orbit:T.OrbitControls,Fly:T.FlyControls,Trackball:T.TrackballControls};
const scene = new T.Scene(), camera = new T.PerspectiveCamera(42,1,.12,240);
const renderer = new T.WebGPURenderer({canvas,onError:report,exposure:.95,bloomStrength:.65,bloomThreshold:.92});
const composer = new T.EffectComposer(renderer);
let controls, animate, animation, busy = false, last = 0, snapshot = {};
$('hud').hidden = query.get('hud') === '0';
function report(error) {
  const message = String(error?.message ?? error);
  if (errors.includes(message)) return;
  errors.push(message); console.error(error);
  $('status').textContent = message; $('status').hidden = false;
}
function mesh(parent,geometry,material,x=0,y=0,z=0) {
  const item = new T.Mesh(geometry,material);
  item.position.set(x,y,z); item.castShadow = !material.transparent && !material.isMeshBasicMaterial;
  item.receiveShadow = !material.isMeshBasicMaterial;
  parent.add(item); return item;
}
function batch(geometry,material,rows) {
  const items = new T.InstancedMesh(geometry,material,rows.length), pose = new T.Group();
  rows.forEach(([x,y,z,w,h,d,yaw=0],i) => {
    pose.position.set(x,y,z); pose.scale.set(w,h,d); pose.rotation.y = yaw; pose.updateMatrix(); items.setMatrixAt(i,pose.matrix);
  });
  items.castShadow = items.receiveShadow = !material.isMeshBasicMaterial;
  scene.add(items); return items;
}
const metal = (color,roughness=.42,metalness=.72) => new T.MeshPhysicalMaterial({color,roughness,metalness,clearcoat:.3,side:T.DoubleSide});
const light = (r,g,b) => new T.MeshBasicMaterial({color:new T.Color(r,g,b),side:T.DoubleSide});
const profile = points => points.map(([x,y]) => new T.Vector2(x,y));

function sky() {
  scene.background = new T.Color(0x060b1d);
  // Deterministic, entirely local sky texture: star field, limb glow and ringed moon.
  const image = document.createElement('canvas'); image.width = 3072; image.height = 1536;
  const c = image.getContext('2d');
  let seed = 2307;
  const rand = () => ((seed = (Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
  function gradient(g,stops) { for (const [position,color] of stops) g.addColorStop(position,color); c.fillStyle = g; }
  gradient(c.createLinearGradient(0,0,0,1536),[[0,'#020312'],[.32,'#090c22'],[.54,'#193354'],[.63,'#5b4955'],[.73,'#dd7c4f'],[1,'#170d25']]);
  c.fillRect(0,0,3072,1536);
  for (let i=0;i<14500;i++) {
    const v = rand()**10;
    c.fillStyle = `rgba(212,230,255,${.25+.72*v})`;
    c.fillRect(rand()*3072,rand()*1200,.65+2.2*v,.7+2*v);
  }
  function disc(r,stops) {
    gradient(c.createRadialGradient(0,0,0,0,0,r),stops);
    c.beginPath(); c.arc(0,0,r,0,tau); c.fill();
  }
  c.translate(1060,600); c.rotate(-.29);
  disc(490,[[0,'#73cdf599'],[.48,'#5eabff6a'],[1,'#5889e300']]);
  const rings = front => {
    for (let i=0;i<130;i++) {
      const r = 320+i*.91;
      c.strokeStyle = `rgba(235,201,176,${(.05+.35*rand())*(i>86 && i<100 ? .1 : 1)})`;
      c.beginPath(); c.ellipse(0,0,r,r*.168,0,front ? 0 : Math.PI,front ? Math.PI : tau); c.stroke();
    }
  };
  rings(false);
  disc(222,[[0,'#182044'],[.91,'#376294'],[.98,'#83bef4'],[1,'#e6fbff']]);
  c.save(); c.clip();
  for (let i=-224;i<224;i++) {
    c.fillStyle = `rgba(172,210,252,${(.08+.06*Math.sin(i*.14))*rand()})`;
    c.fillRect(-230,i,460,2);
  }
  c.translate(-49,55); disc(290,[[0,'#040719'],[.7,'#070e25f5'],[.95,'#091d4110'],[1,'#badbff00']]);
  c.restore(); rings(true);
  const plane = new T.BufferGeometry().setIndex([0,1,2,0,2,3]);
  plane.setAttribute('position',new T.BufferAttribute(new Float32Array([-108,-54,0,108,-54,0,108,54,0,-108,54,0]),3));
  plane.setAttribute('uv',new T.BufferAttribute(new Float32Array([0,1,1,1,1,0,0,0]),2));
  mesh(scene,plane,new T.MeshBasicMaterial({map:new T.Texture(image)}),0,-10,-94);
}

function outpost({iron,silver,gold,ice,amber}) {
  const maps = T.hullTextures(512); maps.map.repeat.set(8,7);
  const hull = new T.MeshPhysicalMaterial({...maps,color:0x9bacbd,roughness:1,metalness:.66,clearcoat:.12,
    clearcoatRoughness:.65,normalScale:new T.Vector2(.8,.8),side:T.DoubleSide});
  mesh(scene,new T.BoxGeometry(28,.72,21),hull,0,-.36,0);
  const unit = new T.BoxGeometry(), structure = [[0,-.47,-10.6,29,1.5,.32],[0,-1.24,-15,44,.5,2.1]], panels = [], lamps = [], stripes = [];
  for (const sign of [-1,1]) {
    structure.push([sign*12,.22,0,.48,.44,21],[sign*7,.05,0,.48,.1,21]);
    stripes.push([sign*6.5,.012,0,.06,.02,20],[sign*6.32,.012,0,.03,.02,20]);
    for (let i=-5;i<=5;i++) lamps.push([sign*7,.115,i*1.9,.13,.03,1.24]);
    for (let i=0;i<9;i++) stripes.push([sign*(3.5+i*.36),.026,6,.15,.04,.64,-.42]);
    for (let i=0;i<4;i++) {
      const x = sign*(8.1+i*1.72), z = -3-i*1.85, h = [2.8,5.6,3.85,6.2][i];
      structure.push([x,h/2,z,1.54,h,2.35],[x,h+.26,z,1.1,.52,1.8],[x,h+1.08,z,.08,1.65,.08]);
      panels.push([x,h*.5,z+1.2,.95,h*.84,.16],[x,h-.7,z,1.7,.95,2.56]);
      lamps.push([x,h+1.94,z,.12,.14,.12]);
      for (let j=0;j<4;j++) lamps.push([x,h-.4-j*.19,z+1.29,1.32,.052,.04]);
      for (let j=0;j<5;j++) structure.push([x,h-1.37-j*.13,z+1.31,.64,.05,.06]);
      for (const side of [-1,1]) {
        panels.push([x+side*.69,h*.44,z+1.24,.055,h*.81,.12]);
        lamps.push([x+side*.33,.24,z+1.31,.085,.17,.06]);
      }
    }
    for (let i=0;i<12;i++) {
      const x = sign*(4.8+i*1.45), h = 1.4+2.35*(.5+.5*Math.sin(i*4.2+sign));
      structure.push([x,h/2-1,-15,1.21,h,2]); lamps.push([x,h-.78,-14.1,.8,.08,.1]);
    }
  }
  batch(unit,iron,structure); batch(unit,silver,panels); batch(unit,amber,lamps); batch(unit,gold,stripes);
  const center = new T.Group(); scene.add(center);
  const part = (geometry,finish,y=0) => mesh(center,geometry,finish,0,y,0);
  const ring = (inner,outer,finish,y) => {
    const item = part(new T.RingGeometry(inner,outer,128),finish,y); item.rotation.x = -Math.PI/2; return item;
  };
  ring(3.82,4.04,gold,.018); ring(4.16,4.19,ice,.019); ring(4.52,4.58,iron,.02);
  part(new T.CylinderGeometry(3.36,3.76,.38,96),iron,.19);
  part(new T.LatheGeometry(profile([[3.31,.39],[3.12,.53],[2.78,.53],[2.67,.64],[2.12,.64],[1.59,1.1],[1.59,1.28],[1.38,1.39]]),96),silver);
  ring(3.1,3.18,ice,.54); ring(2.62,2.68,amber,.65);
  part(new T.CylinderGeometry(1.4,1.64,.32,64),iron,1.28);
  part(new T.ConeGeometry(1.28,.6,64),gold,1.59);
  const fin = new T.ExtrudeGeometry(profile([[0,0],[.85,0],[.72,1.4],[.32,2.28],[0,1.68]]),{depth:.21});
  const vial = new T.CapsuleGeometry(.066,1.48,6,14);
  for (let i=0;i<8;i++) {
    const holder = new T.Group(); holder.rotation.y = i*tau/8+tau/16; center.add(holder);
    mesh(holder,fin,i%2 ? gold : iron,2.02,.62,-.105);
    mesh(holder,vial,ice,2.83,1.43,0).rotation.z = .13;
  }
  for (const direction of [-1,1]) {
    const path = {getPoint(t) {
      const a = t*tau*1.3+direction*Math.PI/2;
      return new T.Vector3(Math.cos(a)*1.64,1.18+t*.69,Math.sin(a)*1.64);
    }};
    part(new T.TubeGeometry(path,96,.033,8),ice);
  }
  const knot = part(new T.TorusKnotGeometry(1.24,.205,212,24),gold,3.68);
  const core = part(new T.IcosahedronGeometry(.69,1),ice,3.68);
  const emitter = new T.PointLight(0x37cfff,45,8); emitter.position.y = 3.68; center.add(emitter);
  const shell = new T.MeshPhysicalMaterial({color:0x52dfff,transparent:true,opacity:.18,transmission:.75,roughness:.15,
    clearcoat:1,clearcoatRoughness:.09,emissive:new T.Color(.04,.31,.64),rim:2.35,side:T.DoubleSide});
  const arc = Array.from({length:49},(_,i) => [3.8*Math.cos(i*Math.PI/96),5.96*Math.sin(i*Math.PI/96)]);
  part(new T.LatheGeometry(profile(arc),112),shell,.08);
  return t => {
    knot.rotation.set(.32*Math.sin(.72*t),.47*t,.28*t);
    core.rotation.set(.81*t,.23*t,.18); core.scale.setScalar(1+.08*Math.sin(t*3));
    shell.rim = 2.25+.27*Math.sin(1.5*t); emitter.intensity = 45+7*Math.sin(3*t);
  };
}

function squadron({iron,silver,ice,gold}) {
  const count = 12, parts = [], pose = new T.Group(), transform = new T.Matrix4();
  function part(geometry,material,x,y,z) {
    const ships = new T.InstancedMesh(geometry,material,count);
    scene.add(ships); ships.castShadow = !material.isMeshBasicMaterial;
    parts.push({ships,offset:new T.Matrix4().makeTranslation(x,y,z)});
  }
  const wing = new T.ExtrudeGeometry(profile([[-1,-.38],[-.16,.68],[.16,.68],[1,-.38]]),{depth:.085});
  part(wing,silver,0,0,0); part(new T.ConeGeometry(.27,2.06,6),iron,0,.49,.11);
  part(new T.CapsuleGeometry(.115,.28,4,8),gold,0,.39,.26);
  for (const side of [-1,1]) {
    part(new T.CylinderGeometry(.04,.13,.84,8),iron,side*.44,-.14,.1);
    part(new T.CylinderGeometry(.105,.068,.24,8),ice,side*.44,-.68,.1);
  }
  return t => {
    for (let i=0;i<count;i++) {
      const squad = Math.floor(i/3), slot = i%3, a = t*.21+squad*tau/4;
      const x = (a*8+21+50)%50-25;
      pose.position.set(x-(slot ? 2.38 : 0),8.76+Math.sin(a)*.75+slot*.58,-13-squad*1.2+(slot===1 ? 1.4 : slot===2 ? -1.4 : 0));
      pose.rotation.set(-1.16,.21,-Math.PI/2+.13*Math.cos(a)); pose.updateMatrix();
      for (const {ships,offset} of parts) ships.setMatrixAt(i,transform.multiplyMatrices(pose.matrix,offset));
    }
  };
}
function buildScene() {
  sky();
  const palette = {iron:metal(0x253149),silver:metal(0xb2c4d6,.31),gold:metal(0xf49b48,.25,.74),
    ice:light(.17,2.65,5.75),amber:light(4.42,1.1,.14)};
  const monument = outpost(palette), fly = squadron(palette);
  const sun = new T.DirectionalLight(0xffe1ba,4.65); sun.position.set(-14,22,11); sun.castShadow = true;
  const rim = new T.DirectionalLight(0x78afff,2.75); rim.position.set(1,1.55,-2);
  const fill = new T.HemisphereLight(0xcce6ff,0x997063,1.24);
  const lamp = new T.PointLight(0xff8738,16,9); lamp.position.set(-4,3,6);
  const scout = T.createWalker(metal(0xcf8b48,.47,.53)); scout.scale.setScalar(1.15);
  scout.castShadow = scout.receiveShadow = true;
  // Attach the optics to joint 1 of the six-matrix palette, not to the root.
  const cockpit = new T.Group(); cockpit.matrixAutoUpdate = false; scout.add(cockpit);
  mesh(cockpit,new T.BoxGeometry(1.07,.24,.13),palette.iron,0,2.56,.62);
  mesh(cockpit,new T.BoxGeometry(.91,.066,.025),palette.ice,0,2.56,.694);
  for (const sign of [-1,1]) {
    mesh(cockpit,new T.BoxGeometry(.075,.41,.49),palette.iron,sign*.66,2.49,-.2);
    mesh(cockpit,new T.BoxGeometry(.034,.46,.034),palette.iron,sign*.48,3,-.37);
    mesh(cockpit,new T.BoxGeometry(.05,.08,.05),palette.amber,sign*.48,3.24,-.37);
  }
  scene.add(sun,rim,fill,lamp,scout);
  return t => {
    monument(t); fly(t); scout.animate(t);
    cockpit.matrix.fromArray(scout.bonePalette,16);
    scout.position.set(-4.95+.85*Math.sin(t*.52),.05,3.45+.34*Math.cos(t*.52)); scout.rotation.y = .68*Math.cos(.52*t);
  };
}

function setControls() {
  controls?.dispose();
  const mode = $('camera').value;
  controls = new targets[mode](camera,canvas);
  if (mode === 'Fly') {
    controls.dragToLook = true; controls.movementSpeed = 7; controls.rollSpeed = 1.3;
    $('help').textContent = 'Drag to aim   ·   WASD to fly   ·   R / F to climb or descend';
  } else {
    if (mode === 'Orbit') { camera.up.set(0,1,0); controls.maxPolarAngle = Math.PI*.54; }
    controls.target.set(0,2.72,0); controls.minDistance = 5; controls.maxDistance = 42;
    controls.saveState(); controls.update();
    $('help').textContent = `Drag to ${mode==='Orbit' ? 'orbit' : 'rotate'}   ·   Scroll to zoom   ·   Right drag to pan`;
  }
}
function bindUI() {
  $('backend').value = renderer.backend; $('toneMapping').value = renderer.toneMapping;
  if (innerWidth<740 || innerHeight<520) $('settings').open = false;
  if (Object.hasOwn(targets,query.get('camera'))) $('camera').value = query.get('camera');
  setControls();
  on($('camera'),'change',setControls);
  for (const key of keys) {
    $(key).checked = renderer[key];
    on($(key),'change',() => { renderer[key] = $(key).checked; });
  }
  on($('toneMapping'),'change',() => { renderer.toneMapping = $('toneMapping').value; });
  on($('backend'),'change',() => {
    // A canvas's context type cannot be changed. Preserve controls across a clean restart.
    query.set('backend',$('backend').value); query.set('tonemap',renderer.toneMapping); query.set('camera',$('camera').value);
    for (const key of keys) query.set(key,+renderer[key]);
    dispose(); location.search = query.toString();
  });
  const toggle = () => { $('hud').hidden = !$('hud').hidden; };
  on($('hide'),'click',toggle); on(canvas,'dblclick',toggle);
  on(window,'keydown',e => { if (e.code==='KeyH' && !e.repeat && !e.ctrlKey && !e.metaKey && !e.altKey) toggle(); });
  on(window,'resize',() => resize(innerWidth,innerHeight));
  on(window,'pagehide',e => { if (!e.persisted) dispose(); });
  renderer.onContextLost(() => { $('status').hidden = false; $('status').textContent = 'Restoring graphics context…'; });
  renderer.onContextRestored(() => { $('status').hidden = true; });
}
function getStats() {
  return {...renderer.stats,...snapshot,backend:renderer.backend,gpu:renderer.gpu,sampleCount:renderer.sampleCount,
    width:canvas.width,height:canvas.height,isDisposed:renderer.isDisposed,isContextLost:renderer.isContextLost,errors:[...errors]};
}
function resize(w,h) {
  if (!renderer.isDisposed) {
    renderer.setSize(w,h,false); camera.aspect = canvas.width/canvas.height; camera.updateProjectionMatrix();
  }
  return getStats();
}
function draw(t,delta=0) {
  if (renderer.isDisposed || renderer.isContextLost) return;
  const start = performance.now();
  controls.update(delta); animate(t); composer.render(scene,camera);
  snapshot.cpuMs = performance.now()-start; snapshot.timeS = t;
}
function updateHUD(fps,cpu) {
  const {gpuMs,drawCalls,triangles} = renderer.stats;
  if ($('hud').hidden || !drawCalls) return;
  $('fps').textContent = fps?.toFixed(0) ?? '—'; $('gpu').textContent = gpuMs?.toFixed(2) ?? '—';
  $('cpu').textContent = cpu.toFixed(2); $('draws').textContent = drawCalls; $('tris').textContent = triangles.toLocaleString('en-US');
}
function play() {
  if (renderer.isDisposed) return;
  let count = 0, work = 0, stamp = last = performance.now(), offset = last-(snapshot.timeS ?? 0)*1000;
  function frame(now) {
    if (renderer.isDisposed) return;
    if (!renderer.isContextLost) {
      draw((now-offset)*.001,Math.max(0,Math.min(.1,(now-last)*.001)));
      work += snapshot.cpuMs; count++;
      if (now-stamp > 320) {
        snapshot.fps = 1000*count/(now-stamp); updateHUD(snapshot.fps,work/count);
        stamp = now; work = count = 0;
      }
    }
    last = now; animation = requestAnimationFrame(frame);
  }
  animation = requestAnimationFrame(frame);
}
async function capture(t) {
  if (renderer.isDisposed || renderer.isContextLost) return getStats();
  draw(t);
  // Read before yielding: neither backend preserves the default framebuffer.
  const {width,height} = canvas, copy = document.createElement('canvas');
  copy.width = width; copy.height = height;
  const ctx = copy.getContext('2d',{willReadFrequently:true}); ctx.drawImage(canvas,0,0);
  const pixels = ctx.getImageData(0,0,width,height).data;
  let lit = 0;
  for (let i=0;i<pixels.length;i+=4) if (Math.max(pixels[i],pixels[i+1],pixels[i+2])>32) lit++;
  snapshot.nonBlackPixelRatio = lit/(width*height);
  const gl = renderer.impl.gl, code = gl?.getError();
  if (code && code!==gl.CONTEXT_LOST_WEBGL) report(`GL error 0x${code.toString(16)}`);
  await renderer.impl.device?.queue.onSubmittedWorkDone(); await raf();
  updateHUD(snapshot.fps,snapshot.cpuMs);
  return getStats();
}
async function renderAt(timeS=2) {
  await readyPromise;
  if (busy || !Number.isFinite(timeS)) throw new Error('Expected finite time and idle renderer');
  busy = true; cancelAnimationFrame(animation);
  try { return await capture(timeS); } finally { busy = false; }
}
async function measure(warmup=40,samples=120) {
  await readyPromise;
  if (busy || !Number.isSafeInteger(warmup) || warmup<0 || !Number.isSafeInteger(samples) || samples<1) throw new Error('Invalid or overlapping measurement');
  busy = true; cancelAnimationFrame(animation);
  try {
    let stamp = await raf(), cpu = 0, elapsed = 0;
    for (let i=-warmup;i<samples;i++) {
      if (renderer.isDisposed || renderer.isContextLost) return getStats();
      draw(i/60); const now = await raf();
      if (i>=0) { cpu += snapshot.cpuMs; elapsed += now-stamp; }
      stamp = now;
    }
    snapshot.fps = 1000*samples/elapsed;
    return {...await capture(2),warmup,samples,cpuMs:cpu/samples,frameMs:elapsed/samples};
  } finally { busy = false; play(); }
}
function dispose() {
  if (renderer.isDisposed) return;
  cancelAnimationFrame(animation); events.abort(); controls?.dispose(); scene.dispose(); composer.dispose();
  animate = controls = null;
}
async function boot() {
  let wasm;
  const custom = query.get('wasm');
  try { wasm = await T.initRattleEngine(custom || './wasm/threert_engine.wasm',{required:true}); }
  catch (error) {
    if (custom) throw error;
    wasm = await T.initRattleEngine('../../wasm/threert_engine.wasm',{required:true});
  }
  if (!wasm.rattle_gen_pmrem_ibl || !wasm.rattle_gen_brdf_lut) throw new Error('Expected a three.rt WASM build with PMREM and BRDF LUT');
  await renderer.init();
  if (renderer.isDisposed) return getStats();
  camera.position.set(0,5.72,17.9); camera.lookAt(0,2.72,0);
  resize(innerWidth,innerHeight); animate = buildScene(); bindUI();
  const first = await capture(0); $('status').hidden = !errors.length;
  play(); return first;
}
on(window,'error',event => report(event.error ?? event.message));
on(window,'unhandledrejection',event => report(event.reason));
const readyPromise = boot(); readyPromise.catch(error => { report(error); dispose(); });
window.__threertDemo = {readyPromise,measure,renderAt,resize,dispose,getStats,renderer};
