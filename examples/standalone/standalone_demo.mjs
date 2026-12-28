import * as T from '../../src/threejs_shim.mjs';

const $ = id => document.getElementById(id), canvas = $('view');
const query = new URLSearchParams(location.search), events = new AbortController();
const on = (target,type,handler) => target.addEventListener(type,handler,{signal:events.signal});
const raf = () => new Promise(requestAnimationFrame), tau = 2*Math.PI;
const errors = [], keys = ['ssao','bloom','shadows','fxaa'];
const targets = {Orbit:T.OrbitControls,Fly:T.FlyControls,Trackball:T.TrackballControls};
const scene = new T.Scene(), camera = new T.PerspectiveCamera(40,1,.18,460);
const wantBackend = query.get('backend');
const wantTone = query.get('tonemap') || T.AgXToneMapping;
const rendererOpts = {
  canvas, onError:report, exposure:1.06, bloomStrength:.62, bloomThreshold:.84,
  toneMapping:wantTone, frustumCulling:true,
};
const renderer = wantBackend === 'webgl2'
  ? new T.WebGL2Renderer(rendererOpts)
  : new T.WebGPURenderer(rendererOpts);
const composer = new T.EffectComposer(renderer);
let controls, animate, animation, busy = false, last = 0, snapshot = {}, soaSwarm = null;
const cinemaMode = query.get('cinema') !== '0';
let userInteracted = false;

$('hud').hidden = query.get('hud') === '0';
function report(error) {
  const message = String(error?.message ?? error);
  if (errors.includes(message)) return;
  errors.push(message); console.error(error);
  $('status').textContent = message; $('status').hidden = false;
}
function mesh(parent,geometry,material,x=0,y=0,z=0,shadow=true) {
  const item = new T.Mesh(geometry,material);
  item.position.set(x,y,z);
  item.castShadow = shadow && !material.transparent && !material.isMeshBasicMaterial;
  item.receiveShadow = !material.isMeshBasicMaterial;
  parent.add(item); return item;
}
function batch(parent,geometry,material,rows,shadow=true) {
  const items = new T.InstancedMesh(geometry,material,rows.length), pose = new T.Group();
  rows.forEach(([x,y,z,w,h,d,rx=0,ry=0,rz=0],i) => {
    pose.position.set(x,y,z); pose.scale.set(w,h,d); pose.rotation.set(rx,ry,rz);
    pose.updateMatrix(); items.setMatrixAt(i,pose.matrix);
  });
  items.castShadow = shadow && !material.isMeshBasicMaterial;
  items.receiveShadow = !material.isMeshBasicMaterial;
  parent.add(items); return items;
}
const pbr = (color,roughness=.32,metalness=.82,extra={}) => new T.MeshPhysicalMaterial({
  color, roughness, metalness, clearcoat:.25, clearcoatRoughness:.28, side:T.DoubleSide, ...extra,
});
const glow = (r,g,b) => new T.MeshBasicMaterial({color:new T.Color(r,g,b),side:T.DoubleSide});
const profile = points => points.map(([x,y]) => new T.Vector2(x,y));

function makeRng(seed) {
  let s = seed >>> 0;
  return () => ((s = (Math.imul(s,1664525)+1013904223) >>> 0) / 4294967296);
}

// High-resolution procedural architectural stone/titanium deck textures (albedo, normal, roughness, emissive)
function createSanctumDeckTextures(size = 1024) {
  const albedoC = document.createElement('canvas'); albedoC.width = albedoC.height = size;
  const normC = document.createElement('canvas'); normC.width = normC.height = size;
  const roughC = document.createElement('canvas'); roughC.width = roughC.height = size;
  const emisC = document.createElement('canvas'); emisC.width = emisC.height = size;

  const ac = albedoC.getContext('2d'), nc = normC.getContext('2d');
  const rc = roughC.getContext('2d'), ec = emisC.getContext('2d');
  const cx = size/2, cy = size/2;

  // Base dark wet basalt + brushed slate gradient
  const bg = ac.createRadialGradient(cx,cy,size*.04,cx,cy,size*.5);
  bg.addColorStop(0,'#1c2738'); bg.addColorStop(.38,'#162030'); bg.addColorStop(.78,'#111927'); bg.addColorStop(1,'#0b111c');
  ac.fillStyle = bg; ac.fillRect(0,0,size,size);

  nc.fillStyle = 'rgb(128,128,255)'; nc.fillRect(0,0,size,size);
  rc.fillStyle = 'rgb(88,88,88)'; rc.fillRect(0,0,size,size);
  ec.fillStyle = '#000000'; ec.fillRect(0,0,size,size);

  // Fine brushed stone grain & wet gloss puddles
  const rand = makeRng(7011);
  for (let i = 0; i < 6500; i++) {
    const x = rand()*size, y = rand()*size, w = 2+rand()*20, h = 1+rand()*4;
    const v = 16 + Math.floor(rand()*26);
    ac.fillStyle = `rgba(${v},${v+7},${v+18},0.16)`; ac.fillRect(x,y,w,h);
    const rv = 42 + Math.floor(rand()*90);
    rc.fillStyle = `rgba(${rv},${rv},${rv},0.18)`; rc.fillRect(x,y,w*1.6,h*2.2);
  }
  // Glossy wet patches near center for crisp reflection puddles
  for (let i = 0; i < 42; i++) {
    const a = rand()*tau, rad = size*(.10 + rand()*.34), r = 18 + rand()*64;
    const px = cx + Math.cos(a)*rad, py = cy + Math.sin(a)*rad;
    const g = rc.createRadialGradient(px,py,2,px,py,r);
    g.addColorStop(0,'rgba(22,22,22,0.55)'); g.addColorStop(1,'rgba(90,90,90,0)');
    rc.fillStyle = g; rc.beginPath(); rc.arc(px,py,r,0,tau); rc.fill();
  }

  // Architectural concentric titanium panel grooves + recessed radial seams
  const rings = [.14,.21,.29,.37,.44,.485];
  for (const frac of rings) {
    const rad = frac*size;
    ac.strokeStyle = '#2c3d55'; ac.lineWidth = 4;
    ac.beginPath(); ac.arc(cx,cy,rad,0,tau); ac.stroke();
    ac.strokeStyle = '#060a12'; ac.lineWidth = 2;
    ac.beginPath(); ac.arc(cx,cy,rad+2.5,0,tau); ac.stroke();
    nc.strokeStyle = 'rgb(128,85,220)'; nc.lineWidth = 4;
    nc.beginPath(); nc.arc(cx,cy,rad,0,tau); nc.stroke();
    rc.strokeStyle = 'rgb(185,185,185)'; rc.lineWidth = 4;
    rc.beginPath(); rc.arc(cx,cy,rad,0,tau); rc.stroke();
  }
  // 24 radial architectural joints
  for (let i = 0; i < 24; i++) {
    const a = (i/24)*tau;
    const x0 = cx + Math.cos(a)*size*.14, y0 = cy + Math.sin(a)*size*.14;
    const x1 = cx + Math.cos(a)*size*.49, y1 = cy + Math.sin(a)*size*.49;
    ac.strokeStyle = i%4===0 ? '#3a4f6b' : '#0b121e';
    ac.lineWidth = i%4===0 ? 3.5 : 1.6;
    ac.beginPath(); ac.moveTo(x0,y0); ac.lineTo(x1,y1); ac.stroke();
    nc.strokeStyle = 'rgb(98,128,230)'; nc.lineWidth = 2.5;
    nc.beginPath(); nc.moveTo(x0,y0); nc.lineTo(x1,y1); nc.stroke();
  }
  // Recessed emissive cyan & warm gold inlays
  ec.strokeStyle = '#18b8d6'; ec.lineWidth = 2.6;
  ec.beginPath(); ec.arc(cx,cy,size*.21,0,tau); ec.stroke();
  ec.strokeStyle = '#ff9438'; ec.lineWidth = 2.2;
  ec.beginPath(); ec.arc(cx,cy,size*.37,0,tau); ec.stroke();
  for (let i = 0; i < 6; i++) {
    const a = (i/6)*tau;
    ec.strokeStyle = '#2be8ff'; ec.lineWidth = 3;
    ec.beginPath();
    ec.moveTo(cx + Math.cos(a)*size*.145, cy + Math.sin(a)*size*.145);
    ec.lineTo(cx + Math.cos(a)*size*.435, cy + Math.sin(a)*size*.435);
    ec.stroke();
  }

  const wrap = c => {
    const t = new T.Texture(c);
    t.wrapS = t.wrapT = T.RepeatWrapping;
    t.anisotropy = 8;
    return t;
  };
  return { map:wrap(albedoC), normalMap:wrap(normC), roughnessMap:wrap(roughC), emissiveMap:wrap(emisC) };
}

// Tileable multi-octave Gerstner-style ocean capillary normal map
function createOceanNormalTexture(size = 512) {
  const c = document.createElement('canvas'); c.width = c.height = size;
  const ctx = c.getContext('2d'), img = ctx.createImageData(size,size), d = img.data;
  const waves = [
    [2, 3, .38, 0.4], [-4, 2, .26, 1.7], [5, -6, .18, 2.9],
    [-8, -5, .14, 0.8], [11, 7, .10, 4.1], [-13, 12, .07, 5.2],
  ];
  for (let y = 0; y < size; y++) {
    const v = (y/size)*tau;
    for (let x = 0; x < size; x++) {
      const u = (x/size)*tau;
      let gx = 0, gy = 0;
      for (const [fx,fy,amp,ph] of waves) {
        const cval = Math.cos(fx*u + fy*v + ph) * amp;
        gx += cval * fx * 0.22;
        gy += cval * fy * 0.22;
      }
      const inv = 1 / Math.hypot(gx,gy,1);
      const nx = -gx*inv, ny = -gy*inv, nz = inv;
      const idx = (y*size+x)*4;
      d[idx]   = Math.round((nx*.5+.5)*255);
      d[idx+1] = Math.round((ny*.5+.5)*255);
      d[idx+2] = Math.round((nz*.5+.5)*255);
      d[idx+3] = 255;
    }
  }
  ctx.putImageData(img,0,0);
  const tex = new T.Texture(c);
  tex.wrapS = tex.wrapT = T.RepeatWrapping;
  tex.repeat.set(36,36);
  tex.anisotropy = 8;
  return tex;
}

// Rich 360-degree twilight atmospheric panorama + sunlit cloud deck + ringed exoplanet + crisp stars
function buildSkyDome() {
  scene.background = new T.Color(0x070d1e);
  scene.fog = new T.FogExp2(0x282038, 0.0068);
  const W = 3072, H = 1536;
  const img = document.createElement('canvas'); img.width = W; img.height = H;
  const c = img.getContext('2d');
  const rand = makeRng(90421);

  const grad = (g,stops) => { for (const [p,col] of stops) g.addColorStop(p,col); return g; };

  // Rayleigh + Mie golden-hour twilight atmospheric gradient
  c.fillStyle = grad(c.createLinearGradient(0,0,0,H), [
    [0.00,'#02040d'], [0.22,'#060d24'], [0.36,'#0e2046'], [0.45,'#263b64'],
    [0.495,'#86515c'], [0.525,'#ea8a48'], [0.548,'#ffc47a'], [0.565,'#6b3b4c'],
    [0.64,'#141e38'], [0.80,'#060b18'], [1.00,'#030610'],
  ]);
  c.fillRect(0,0,W,H);

  // Subtle galactic nebula dust ribbon sweeping across the upper dome
  c.save();
  c.translate(W*.52,H*.24); c.rotate(-0.22);
  for (let i = 0; i < 65; i++) {
    const bx = (rand()-0.5)*W*0.85, by = (rand()-0.5)*160;
    const br = 70 + rand()*180;
    const ng = c.createRadialGradient(bx,by,0,bx,by,br);
    const col = i%3===0 ? '70,150,255' : i%3===1 ? '145,95,210' : '45,210,220';
    ng.addColorStop(0,`rgba(${col},${0.025+rand()*0.03})`);
    ng.addColorStop(1,`rgba(${col},0)`);
    c.fillStyle = ng; c.beginPath(); c.arc(bx,by,br,0,tau); c.fill();
  }
  c.restore();

  // Sharp multi-temperature star catalog in upper hemisphere
  for (let i = 0; i < 16000; i++) {
    const y = Math.pow(rand(),1.35) * H * 0.49;
    const x = rand() * W;
    const b = Math.pow(rand(),8);
    const tint = rand();
    const rgb = tint < .25 ? '255,214,170' : tint < .65 ? '216,236,255' : '168,218,255';
    const alpha = (0.18 + 0.82*b) * Math.min(1, Math.max(0, (H*0.49 - y)/(H*0.14)));
    const sz = 0.6 + 2.3*b;
    c.fillStyle = `rgba(${rgb},${alpha.toFixed(3)})`;
    c.fillRect(x,y,sz,sz);
  }

  // Intense twilight solar corona near the horizon directly behind the sanctuary arches (-Z => u ~ 0.75)
  const sunX = W * 0.77, sunY = H * 0.505;
  const corona = (r,stops) => {
    c.fillStyle = grad(c.createRadialGradient(sunX,sunY,0,sunX,sunY,r), stops);
    c.beginPath(); c.arc(sunX,sunY,r,0,tau); c.fill();
  };
  corona(760, [[0,'rgba(255,198,124,0.52)'],[.32,'rgba(245,134,76,0.26)'],[.68,'rgba(115,62,92,0.08)'],[1,'rgba(20,30,60,0)']]);
  corona(210, [[0,'rgba(255,250,232,0.96)'],[.28,'rgba(255,214,148,0.74)'],[.65,'rgba(255,140,70,0.22)'],[1,'rgba(255,120,60,0)']]);
  corona(46,  [[0,'#ffffff'],[.6,'#fff4d8'],[1,'rgba(255,210,140,0)']]);

  // Giant atmospheric ringed exoplanet rising dramatically behind the sanctuary arches
  c.save();
  c.translate(W * 0.68, H * 0.345);
  c.rotate(-0.22);
  const disc = (r,stops) => {
    c.fillStyle = grad(c.createRadialGradient(0,0,0,0,0,r), stops);
    c.beginPath(); c.arc(0,0,r,0,tau); c.fill();
  };
  disc(370, [[0,'rgba(92,190,255,0.26)'],[.55,'rgba(68,145,235,0.12)'],[1,'rgba(40,90,190,0)']]);
  const drawRings = front => {
    for (let i = 0; i < 120; i++) {
      const r = 215 + i*1.12;
      const gap = (i > 70 && i < 82) ? 0.08 : 1;
      c.strokeStyle = `rgba(240,206,178,${((0.04 + 0.28*rand())*gap).toFixed(3)})`;
      c.lineWidth = 1.4;
      c.beginPath(); c.ellipse(0,0,r,r*0.18,0,front ? 0 : Math.PI,front ? Math.PI : tau); c.stroke();
    }
  };
  drawRings(false);
  disc(158, [[0,'#13203f'],[.86,'#2f5d94'],[.96,'#8fd4ff'],[1,'#eefbff']]);
  c.save(); c.clip();
  for (let i = -160; i < 160; i += 2) {
    c.fillStyle = `rgba(175,218,255,${(0.06+0.05*Math.sin(i*.16))*rand()})`;
    c.fillRect(-170,i,340,2);
  }
  c.translate(-46,42);
  disc(215, [[0,'#040814'],[.74,'rgba(6,12,26,0.94)'],[.94,'rgba(12,28,58,0.12)'],[1,'rgba(120,190,255,0)']]);
  c.restore();
  drawRings(true);
  c.restore();

  // Layered backlit twilight cloud banks hugging the horizon
  for (let layer = 0; layer < 3; layer++) {
    const yBase = H * (0.485 + layer * 0.018);
    for (let i = 0; i < 95; i++) {
      const x = rand() * W;
      const y = yBase + (rand()-0.5) * 44;
      const rw = 80 + rand()*240, rh = 10 + rand()*26;
      const nearSun = Math.exp(-Math.pow((x - sunX)/620, 2));
      const rCol = Math.round(48 + 205*nearSun), gCol = Math.round(58 + 112*nearSun), bCol = Math.round(88 + 38*nearSun);
      const cg = c.createRadialGradient(x,y,2,x,y,rw);
      cg.addColorStop(0,`rgba(${rCol},${gCol},${bCol},${(0.16 + 0.24*nearSun).toFixed(3)})`);
      cg.addColorStop(1,`rgba(${rCol},${gCol},${bCol},0)`);
      c.save(); c.translate(x,y); c.scale(1,rh/rw); c.translate(-x,-y);
      c.fillStyle = cg; c.beginPath(); c.arc(x,y,rw,0,tau); c.fill();
      c.restore();
    }
  }

  const skyTex = new T.Texture(img);
  skyTex.wrapS = T.RepeatWrapping;
  const dome = new T.Mesh(
    new T.SphereGeometry(220, 64, 32),
    new T.MeshBasicMaterial({ map: skyTex, side: T.BackSide, depthWrite: false, fog: false }),
  );
  dome.renderOrder = -10;
  dome.frustumCulled = false;
  scene.add(dome);
  return dome;
}

// Build a custom PMREM CubeTexture matching our golden-hour twilight sky for rich mirror reflections
function buildTwilightEnvMap() {
  const pmrem = new T.PMREMGenerator();
  const { levels, size } = pmrem.generate(32);
  const faces = levels[0].faces.map(data => ({ data, width: size, height: size }));
  return new T.CubeTexture(faces);
}

function buildSanctuary() {
  const skyDome = buildSkyDome();
  const envMap = buildTwilightEnvMap();
  const deckMaps = createSanctumDeckTextures(1024);
  const waterNormal = createOceanNormalTexture(512);

  // Material palette: architectural basalt, anodized titanium, brushed gold, optical glass, HDR emitters
  const mat = {
    deck: new T.MeshPhysicalMaterial({
      ...deckMaps,
      color: 0xd0e2f5, roughness: 0.72, metalness: 0.62,
      clearcoat: 0.55, clearcoatRoughness: 0.16,
      emissive: new T.Color(0.25, 0.85, 1.15),
      normalScale: new T.Vector2(0.85, 0.85),
      envMap, side: T.DoubleSide,
    }),
    titanium: pbr(0x1f2b3d, 0.26, 0.90, { clearcoat: 0.45, clearcoatRoughness: 0.18, envMap }),
    obsidian: pbr(0x101724, 0.14, 0.86, { clearcoat: 0.95, clearcoatRoughness: 0.08, envMap }),
    silver:   pbr(0xb9cce0, 0.20, 0.94, { clearcoat: 0.4, clearcoatRoughness: 0.15, envMap }),
    gold:     pbr(0xf2a649, 0.18, 0.96, { clearcoat: 0.65, clearcoatRoughness: 0.12, envMap }),
    copper:   pbr(0xd87c4a, 0.24, 0.92, { clearcoat: 0.4, envMap }),
    cyanGlow: glow(0.24, 3.1, 6.2),
    goldGlow: glow(5.4, 1.85, 0.26),
    iceCore:  glow(1.8, 4.6, 7.2),
    glass: new T.MeshPhysicalMaterial({
      color: 0x74e8ff, transparent: true, opacity: 0.16,
      transmission: 0.86, ior: 1.48, roughness: 0.06, metalness: 0.04,
      clearcoat: 1.0, clearcoatRoughness: 0.05,
      emissive: new T.Color(0.03, 0.24, 0.52), rim: 2.65,
      envMap, side: T.DoubleSide,
    }),
  };

  // 1. Vast Reflective Sunset Ocean surrounding the sanctuary (with animated tiled capillary normal map)
  const waterMat = new T.MeshPhysicalMaterial({
    color: 0x0a1c30,
    roughness: 0.18,
    metalness: 0.88,
    clearcoat: 0.85,
    clearcoatRoughness: 0.16,
    normalMap: waterNormal,
    normalScale: new T.Vector2(0.46, 0.46),
    envMap,
    side: T.DoubleSide,
  });
  const ocean = new T.Mesh(new T.PlaneGeometry(460, 460, 48, 48), waterMat);
  ocean.rotation.x = -Math.PI / 2;
  ocean.position.y = -0.82;
  ocean.receiveShadow = true;
  ocean.frustumCulled = false;
  scene.add(ocean);

  // Subtle submerged glowing energy halo under the water surface around the sanctuary
  const subRing = new T.Mesh(new T.RingGeometry(13.8, 14.25, 128), mat.cyanGlow);
  subRing.rotation.x = -Math.PI / 2;
  subRing.position.y = -0.76;
  scene.add(subRing);

  // 2. Sculpted Stepped Circular Basalt & Titanium Sanctum Platform
  const sanctum = new T.Group();
  scene.add(sanctum);

  // Main textured circular deck disc (top face UV-mapped radially)
  const deckDisc = mesh(sanctum, new T.CylinderGeometry(12.2, 13.4, 0.85, 128), mat.deck, 0, -0.42, 0);
  deckDisc.receiveShadow = true;

  // Bevelled titanium outer seawall skirt + concentric brass/obsidian architectural rings
  const plinth = profile([
    [13.6, -0.86], [13.2, -0.42], [12.35, -0.02], [11.8, 0.02],
    [11.4, 0.14], [10.6, 0.14], [10.35, 0.02],
  ]);
  mesh(sanctum, new T.LatheGeometry(plinth, 128), mat.titanium, 0, 0, 0);

  // Concentric glowing architectural rings & raised inner dais
  const dais = profile([
    [5.8, 0.0], [5.4, 0.24], [4.65, 0.28], [4.35, 0.52],
    [3.55, 0.58], [3.15, 0.96], [2.45, 1.04], [2.15, 1.38], [1.6, 1.48], [0.01, 1.48],
  ]);
  mesh(sanctum, new T.LatheGeometry(dais, 128), mat.obsidian, 0, 0, 0);

  const flatRing = (r0, r1, m, y) => {
    const it = mesh(sanctum, new T.RingGeometry(r0, r1, 128), m, 0, y, 0, false);
    it.rotation.x = -Math.PI / 2;
    return it;
  };
  flatRing(11.95, 12.14, mat.gold, 0.035);
  flatRing(10.85, 10.94, mat.cyanGlow, 0.155);
  flatRing(6.15, 6.26, mat.goldGlow, 0.028);
  flatRing(4.52, 4.62, mat.cyanGlow, 0.295);
  flatRing(3.38, 3.46, mat.gold, 0.60);
  flatRing(2.26, 2.34, mat.cyanGlow, 1.06);

  // 3. Sweeping Foreground Approach Causeway Bridge over the water
  const causeway = new T.Group();
  scene.add(causeway);
  mesh(causeway, new T.BoxGeometry(3.8, 0.44, 24), mat.obsidian, 0, -0.24, 23.5);
  const railRows = [], bollardRows = [], lampRows = [];
  for (const side of [-1, 1]) {
    railRows.push([side * 1.98, 0.06, 23.5, 0.16, 0.32, 24]);
    lampRows.push([side * 1.66, 0.01, 23.5, 0.06, 0.02, 23.2]);
    for (let i = 0; i < 8; i++) {
      const z = 13.8 + i * 2.8;
      bollardRows.push([side * 2.02, 0.48, z, 0.22, 0.92, 0.34, 0, 0, side * -0.14]);
      lampRows.push([side * 1.88, 0.84, z, 0.08, 0.22, 0.14, 0, 0, side * -0.14]);
    }
  }
  batch(causeway, new T.BoxGeometry(), mat.titanium, railRows);
  batch(causeway, new T.BoxGeometry(), mat.silver, bollardRows);
  batch(causeway, new T.BoxGeometry(), mat.goldGlow, lampRows, false);

  // 4. Six Monumental Swept-Wing Architectural Buttress Arches (clean non-overlapping beveled trim)
  const archShape = profile([
    [0.0, 0.0], [1.45, 0.0], [1.12, 2.7], [0.42, 5.6],
    [-0.85, 8.4], [-2.25, 10.3], [-2.85, 10.65], [-3.02, 10.12],
    [-1.92, 8.15], [-0.88, 5.5], [-0.24, 2.6], [0.0, 0.0],
  ]);
  const archGeo = new T.ExtrudeGeometry(archShape, { depth: 0.44 });
  const ribShape = profile([
    [1.50, 0.06], [1.74, 0.06], [1.38, 2.72], [0.68, 5.62],
    [-0.60, 8.42], [-2.01, 10.34], [-2.20, 10.22], [-0.86, 8.28], [0.42, 5.52], [1.14, 2.66],
  ]);
  const ribGeo = new T.ExtrudeGeometry(ribShape, { depth: 0.48 });
  const conduitPath = {
    getPoint(t) {
      const x = 0.25 * (1 - t) * (1 - t) - 0.85 * 2 * (1 - t) * t - 2.98 * t * t;
      const y = 0.55 + 9.6 * t;
      return new T.Vector3(x, y, 0);
    },
  };
  const conduitGeo = new T.TubeGeometry(conduitPath, 36, 0.055, 8);
  const spireFinGeo = new T.ConeGeometry(0.16, 2.6, 6);

  const pylonTips = [];
  for (let i = 0; i < 6; i++) {
    const holder = new T.Group();
    holder.rotation.y = (i / 6) * tau;
    sanctum.add(holder);
    mesh(holder, archGeo, mat.titanium, 10.25, -0.05, -0.22);
    mesh(holder, ribGeo, mat.gold, 10.25, -0.05, -0.24);
    mesh(holder, conduitGeo, mat.cyanGlow, 10.25, 0.0, 0.0, false);
    const tip = mesh(holder, spireFinGeo, mat.silver, 11.5, 2.2, 0.0);
    tip.rotation.z = -0.26;
    const beacon = mesh(holder, new T.OctahedronGeometry(0.18, 0), mat.goldGlow, 7.32, 10.32, 0, false);
    pylonTips.push(beacon);
  }

  // 5. Three Precision Counter-Rotating Gyroscope Gimbal Rings around the Singularity Core
  const reactorCenterY = 5.45;
  const gyroRoot = new T.Group();
  gyroRoot.position.y = reactorCenterY;
  sanctum.add(gyroRoot);

  function makeGimbal(radius, tube, bodyMat, accentMat, emitterMat) {
    const g = new T.Group();
    mesh(g, new T.TorusGeometry(radius, tube, 28, 128), bodyMat, 0, 0, 0);
    mesh(g, new T.TorusGeometry(radius + tube * 0.85, tube * 0.24, 14, 128), accentMat, 0, 0, 0);
    mesh(g, new T.TorusGeometry(radius - tube * 0.82, tube * 0.16, 12, 128), emitterMat, 0, 0, 0, false);
    // Machined node clamps around the ring
    const clampGeo = new T.BoxGeometry(tube * 2.5, tube * 2.6, tube * 2.5);
    for (let k = 0; k < 8; k++) {
      const a = (k / 8) * tau;
      const cl = mesh(g, clampGeo, k % 2 ? accentMat : mat.obsidian, Math.cos(a) * radius, Math.sin(a) * radius, 0);
      cl.rotation.z = a;
    }
    gyroRoot.add(g);
    return g;
  }

  const ringOuter = makeGimbal(4.15, 0.18, mat.titanium, mat.gold, mat.cyanGlow);
  const ringMid   = makeGimbal(3.25, 0.15, mat.silver, mat.copper, mat.goldGlow);
  const ringInner = makeGimbal(2.35, 0.12, mat.gold, mat.titanium, mat.cyanGlow);

  // Braided helical plasma filaments wrapping the singularity core
  const filaments = new T.Group();
  gyroRoot.add(filaments);
  for (let s = 0; s < 3; s++) {
    const phase = (s / 3) * tau;
    const hPath = {
      getPoint(t) {
        const a = t * tau * 2.0 + phase;
        const r = 1.45 * Math.sin(t * Math.PI);
        return new T.Vector3(Math.cos(a) * r, (t - 0.5) * 3.0, Math.sin(a) * r);
      },
    };
    mesh(filaments, new T.TubeGeometry(hPath, 96, 0.032, 8), s === 0 ? mat.goldGlow : mat.cyanGlow, 0, 0, 0, false);
  }

  // Sculpted Torus-Knot + Incandescent Singularity Core inside Refractive Crystal Sphere
  const knot = mesh(gyroRoot, new T.TorusKnotGeometry(1.12, 0.19, 220, 28), mat.gold, 0, 0, 0);
  const core = mesh(gyroRoot, new T.IcosahedronGeometry(0.62, 2), mat.iceCore, 0, 0, 0, false);
  const glassOrb = mesh(gyroRoot, new T.SphereGeometry(1.88, 64, 48), mat.glass, 0, 0, 0, false);

  // Vertical plasma collector column connecting dais to singularity
  mesh(sanctum, new T.CylinderGeometry(0.14, 0.55, 3.8, 32), mat.cyanGlow, 0, 2.75, 0, false);

  // 6. Blood WASM SIMD128 Orbital Swarm (2,048 Delicate Luminous Shards in Tilted Planetary Rings)
  const swarmCount = 2048;
  const swarmGeo = new T.OctahedronGeometry(0.085, 0);
  const swarmMat = new T.MeshPhysicalMaterial({
    color: 0xffffff, roughness: 0.16, metalness: 0.94, clearcoat: 0.7,
    emissive: new T.Color(0.28, 0.52, 0.72), emissiveIntensity: 0.9, envMap,
  });
  const swarmInst = new T.InstancedMesh(swarmGeo, swarmMat, swarmCount);
  swarmInst.frustumCulled = false;
  scene.add(swarmInst);

  const swarmRand = makeRng(0xB100D07);
  const swarmParams = new Float32Array(swarmCount * 7); // rad, ang0, speed, y0, tiltX, tiltZ, scale
  const tmpCol = new T.Color();
  const useSoa = typeof T.RattleSoaScene === 'function';
  if (useSoa) {
    try {
      soaSwarm = new T.RattleSoaScene({ capacity: swarmCount });
      soaSwarm.setMeshes([{ indexCount: swarmGeo.index ? swarmGeo.index.count : swarmGeo.attributes.position.count, firstIndex: 0, baseVertex: 0 }]);
    } catch { soaSwarm = null; }
  }
  for (let i = 0; i < swarmCount; i++) {
    const stream = i % 3;
    const rad = stream === 0 ? (4.9 + swarmRand() * 3.1) : stream === 1 ? (10.6 + swarmRand() * 5.2) : (16.5 + swarmRand() * 14.0);
    const ang0 = swarmRand() * tau;
    const spd = (stream === 0 ? 0.58 : stream === 1 ? -0.30 : 0.16) * (0.72 + swarmRand() * 0.56);
    const y0 = stream === 0 ? (reactorCenterY + (swarmRand() - 0.5) * 0.9) : stream === 1 ? (reactorCenterY + 1.1 + (swarmRand() - 0.5) * 1.4) : (7.8 + swarmRand() * 8.5);
    const tiltX = stream === 0 ? 0.24 : stream === 1 ? -0.22 : 0.08;
    const tiltZ = stream === 0 ? -0.14 : stream === 1 ? 0.18 : -0.06;
    const sc = stream === 0 ? (0.42 + swarmRand() * 0.52) : stream === 1 ? (0.48 + swarmRand() * 0.65) : (0.55 + swarmRand() * 0.80);
    const b = i * 7;
    swarmParams[b] = rad; swarmParams[b + 1] = ang0; swarmParams[b + 2] = spd;
    swarmParams[b + 3] = y0; swarmParams[b + 4] = tiltX; swarmParams[b + 5] = tiltZ; swarmParams[b + 6] = sc;
    if (stream === 0) tmpCol.setRGB(0.42, 0.96, 1.0);
    else if (stream === 1) tmpCol.setRGB(1.0, 0.78, 0.36);
    else tmpCol.setRGB(0.84, 0.93, 1.0);
    if (soaSwarm) {
      const id = soaSwarm.spawn({ meshId: 0, radius: sc * 0.22 });
      soaSwarm.setMeta(id, { visible: true, meshId: 0, radius: sc * 0.22, color: [tmpCol.r, tmpCol.g, tmpCol.b, 1] });
    } else {
      swarmInst.setColorAt(i, tmpCol);
    }
  }
  if (!soaSwarm && swarmInst.instanceColor) swarmInst.instanceColor.needsUpdate = true;

  // 7. Dramatic Golden-Hour + Cool-Cyan 3-Point Lighting + Dynamic Orbiting Point Lights
  const sun = new T.DirectionalLight(0xffb468, 5.8);
  sun.position.set(16, 11, -30);
  sun.castShadow = true;
  const skyRim = new T.DirectionalLight(0x4cb8ff, 3.0);
  skyRim.position.set(-22, 16, 18);
  const hemi = new T.HemisphereLight(0x94ccff, 0x2c1b1a, 1.15);
  const coreLight = new T.PointLight(0x38e8ff, 68, 20);
  coreLight.position.set(0, reactorCenterY, 0);
  const warmOrbLight = new T.PointLight(0xff9238, 40, 16);
  warmOrbLight.position.set(4, 3.2, 4);
  const deckBounce = new T.PointLight(0x28d6ff, 26, 15);
  deckBounce.position.set(0, 1.6, 0);
  scene.add(sun, skyRim, hemi, coreLight, warmOrbLight, deckBounce);

  const frustum = new T.Frustum();
  const vp = new T.Matrix4();
  const tmpMat = new T.Matrix4(), tmpPos = new T.Vector3(), tmpQ = new T.Quaternion(), tmpS = new T.Vector3();

  return t => {
    // Smooth tiled ocean capillary drift (powered by native normalMap UV offset)
    waterNormal.offset.set(t * 0.036, t * 0.024);
    skyDome.rotation.y = 0.08 + t * 0.005;

    // Precision multi-axis gyroscope choreography
    ringOuter.rotation.set(0.38 * Math.sin(t * 0.45), t * 0.36, 0.22 * Math.cos(t * 0.32));
    ringMid.rotation.set(t * 0.54, -t * 0.42, 0.65);
    ringInner.rotation.set(-t * 0.78, t * 0.66, t * 0.44);
    filaments.rotation.y = -t * 0.92;
    knot.rotation.set(0.45 * Math.sin(t * 0.8), t * 0.72, t * 0.34);
    core.rotation.set(t * 0.9, t * 0.5, t * 0.3);
    const pulse = 1 + 0.09 * Math.sin(t * 3.4);
    core.scale.setScalar(pulse);
    mat.glass.rim = 2.45 + 0.35 * Math.sin(t * 2.1);

    // Sweeping dynamic accent lights
    coreLight.intensity = 66 + 14 * Math.sin(t * 3.4);
    warmOrbLight.position.set(Math.cos(t * 0.7) * 5.2, 3.4 + Math.sin(t * 1.1) * 1.2, Math.sin(t * 0.7) * 5.2);
    for (let i = 0; i < pylonTips.length; i++) {
      pylonTips[i].rotation.y = t * 1.6 + i;
      pylonTips[i].scale.setScalar(0.88 + 0.22 * Math.sin(t * 3.0 + i * 1.05));
    }

    // Update 2,048 Blood WASM SIMD128 tilted orbital ring instances
    if (soaSwarm) {
      for (let i = 0; i < swarmCount; i++) {
        const b = i * 7;
        const rad = swarmParams[b], a = swarmParams[b + 1] + t * swarmParams[b + 2];
        const ca = Math.cos(a), sa = Math.sin(a);
        const x = ca * rad, z = sa * rad;
        const y = swarmParams[b + 3] + x * swarmParams[b + 4] + z * swarmParams[b + 5] + Math.sin(a * 3.0 + i * 0.3) * 0.16;
        const sc = swarmParams[b + 6];
        const half = -a * 0.5;
        soaSwarm.setTransform(i, x, y, z, 0, Math.sin(half), 0, Math.cos(half), sc * 0.45, sc * 0.26, sc * 1.35);
      }
      camera.updateMatrixWorld(true);
      vp.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
      frustum.setFromProjectionMatrix(vp);
      soaSwarm.updateAndCull(frustum);
      soaSwarm.bindIndirectMesh(swarmInst);
    } else {
      for (let i = 0; i < swarmCount; i++) {
        const b = i * 7;
        const rad = swarmParams[b], a = swarmParams[b + 1] + t * swarmParams[b + 2];
        const ca = Math.cos(a), sa = Math.sin(a);
        const x = ca * rad, z = sa * rad;
        const y = swarmParams[b + 3] + x * swarmParams[b + 4] + z * swarmParams[b + 5] + Math.sin(a * 3.0 + i * 0.3) * 0.16;
        const sc = swarmParams[b + 6];
        tmpPos.set(x, y, z);
        tmpQ.set(0, Math.sin(-a * 0.5), 0, Math.cos(-a * 0.5));
        tmpS.set(sc * 0.45, sc * 0.26, sc * 1.35);
        tmpMat.compose(tmpPos, tmpQ, tmpS);
        swarmInst.setMatrixAt(i, tmpMat);
      }
      swarmInst.instanceMatrix.needsUpdate = true;
    }
  };
}

function applyCinemaCamera(t) {
  // Smooth seamless 8-second hero crane sweep cleanly framed between the flanking cathedral arches
  const phase = t * (tau / 8.0);
  const angle = Math.sin(phase) * 0.28;
  const radius = 23.4 - Math.cos(phase) * 1.8;
  const height = 4.7 + Math.sin(phase * 2.0 + 0.35) * 1.35;
  camera.position.set(Math.sin(angle) * radius, height, Math.cos(angle) * radius);
  camera.lookAt(0, 4.95, 0);
  camera.updateMatrixWorld(true);
}

function setControls() {
  controls?.dispose();
  const mode = $('camera').value;
  controls = new targets[mode](camera,canvas);
  if (mode === 'Fly') {
    controls.dragToLook = true; controls.movementSpeed = 8; controls.rollSpeed = 1.3;
    $('help').textContent = 'Drag to aim   ·   WASD to fly   ·   R / F to climb or descend';
  } else {
    if (mode === 'Orbit') { camera.up.set(0,1,0); controls.maxPolarAngle = Math.PI*.51; }
    controls.target.set(0,4.35,0); controls.minDistance = 7; controls.maxDistance = 68;
    controls.saveState(); controls.update();
    $('help').textContent = `Drag to ${mode==='Orbit' ? 'orbit' : 'rotate'}   ·   Scroll to zoom   ·   Right drag to pan`;
  }
}
function bindUI() {
  $('backend').value = renderer.backend; $('toneMapping').value = renderer.toneMapping;
  if (innerWidth<740 || innerHeight<520) $('settings').open = false;
  if (Object.hasOwn(targets,query.get('camera'))) $('camera').value = query.get('camera');
  setControls();
  on(canvas,'pointerdown',() => { userInteracted = true; });
  on(canvas,'wheel',() => { userInteracted = true; },{passive:true});
  on($('camera'),'change',() => { userInteracted = true; setControls(); });
  for (const key of keys) {
    $(key).checked = renderer[key];
    on($(key),'change',() => { renderer[key] = $(key).checked; });
  }
  on($('toneMapping'),'change',() => { renderer.toneMapping = $('toneMapping').value; });
  on($('backend'),'change',() => {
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
  if (cinemaMode && !userInteracted) applyCinemaCamera(t);
  else controls.update(delta);
  animate(t); composer.render(scene,camera);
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
  const {width,height} = canvas, copy = document.createElement('canvas');
  copy.width = width; copy.height = height;
  const ctx = copy.getContext('2d',{willReadFrequently:true}); ctx.drawImage(canvas,0,0);
  const pixels = ctx.getImageData(0,0,width,height).data;
  let lit = 0;
  for (let i=0;i<pixels.length;i+=4) if (Math.max(pixels[i],pixels[i+1],pixels[i+2])>28) lit++;
  snapshot.nonBlackPixelRatio = lit/(width*height);
  const gl = renderer.impl?.gl ?? renderer.gl, code = gl?.getError();
  if (code && code!==gl.CONTEXT_LOST_WEBGL) report(`GL error 0x${code.toString(16)}`);
  await renderer.impl?.device?.queue.onSubmittedWorkDone(); await raf();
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
  cancelAnimationFrame(animation); events.abort(); controls?.dispose();
  soaSwarm?.dispose(); soaSwarm = null;
  scene.dispose(); composer.dispose();
  animate = controls = null;
}
async function boot() {
  const custom = query.get('wasm');
  try {
    await T.initRattleEngine(custom || undefined, { required: true, bloodOnly: !custom });
  } catch (error) {
    if (custom) throw error;
    await T.initRattleEngine('../../wasm/threert_engine.wasm', { required: true });
  }
  await renderer.init?.();
  if (renderer.isDisposed) return getStats();
  applyCinemaCamera(0);
  resize(innerWidth,innerHeight); animate = buildSanctuary(); bindUI();
  const first = await capture(0); $('status').hidden = !errors.length;
  play(); return first;
}
on(window,'error',event => report(event.error ?? event.message));
on(window,'unhandledrejection',event => report(event.reason));
const readyPromise = boot(); readyPromise.catch(error => { report(error); dispose(); });
window.__threertDemo = {readyPromise,measure,renderAt,resize,dispose,getStats,renderer};
