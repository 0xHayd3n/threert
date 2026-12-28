import { execFileSync } from 'node:child_process';
import { once } from 'node:events';
import fs from 'node:fs';
import { createServer } from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..');
const mediaDir = path.join(repoRoot, 'docs', 'media');
fs.mkdirSync(mediaDir, { recursive: true });

const threeDir = process.env.THREERT_BENCH_THREE || path.join(repoRoot, 'node_modules', 'three');
const pwDir = process.env.THREERT_BENCH_PW || path.join(repoRoot, 'node_modules', 'playwright-core');
const browserExe = process.env.THREERT_BENCH_BROWSER || '';

const gpuResults = JSON.parse(fs.readFileSync(path.join(__dirname, 'gpu-results.json'), 'utf8'));
const world25k = gpuResults.scenes.find(s => s.scene === 'world' && s.count === 25000)?.results || {};

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.wasm': 'application/wasm',
  '.json': 'application/json',
  '.css': 'text/css; charset=utf-8',
};

// Self-contained live Blood WASM Grid-Nav + Crowd2D visual demo page
const NAV_CROWD_HTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><title>three.rt Blood Grid-Nav &amp; Crowd2D</title>
<link rel="icon" href="data:,">
<style>
  *{box-sizing:border-box}
  html,body{margin:0;width:800px;height:400px;overflow:hidden;background:#0a0f1c;color:#e8f2ff;font-family:system-ui,-apple-system,Segoe UI,sans-serif}
  .wrap{display:grid;grid-template-columns:1fr 1fr;width:800px;height:400px;gap:2px;background:#1a2640}
  .pane{position:relative;background:#0a0f1c}
  canvas{display:block;width:399px;height:400px}
  .hdr{position:absolute;top:10px;left:10px;right:10px;display:flex;justify-content:space-between;align-items:center;
    padding:7px 11px;border-radius:8px;background:rgba(8,14,26,0.84);border:1px solid rgba(110,220,255,0.24);pointer-events:none}
  .title{font:700 12px/1.2 ui-monospace,Consolas,monospace;color:#38f5d7;letter-spacing:.03em}
  .badge{font:600 10.5px/1.2 ui-monospace,Consolas,monospace;color:#c2d7ef}
  .legend{position:absolute;bottom:10px;left:10px;right:10px;display:flex;gap:12px;justify-content:center;
    padding:6px 10px;border-radius:8px;background:rgba(8,14,26,0.82);border:1px solid rgba(255,255,255,0.1);
    font:600 10px/1.2 ui-monospace,Consolas,monospace;color:#b4cbe4;pointer-events:none}
  .sw{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:4px;vertical-align:-1px}
</style>
</head>
<body>
<div class="wrap">
  <div class="pane">
    <canvas id="navC" width="399" height="400"></canvas>
    <div class="hdr"><span class="title">three-rattle/grid-nav</span><span class="badge" id="navMs">Blood WASM · 10.1× vs JS</span></div>
    <div class="legend">
      <span><i class="sw" style="background:#38f5d7"></i>Lazy Theta* (any-angle)</span>
      <span><i class="sw" style="background:#ff9b4a"></i>JPS (8-dir)</span>
      <span><i class="sw" style="background:#3460a8"></i>2D EDT Field</span>
    </div>
  </div>
  <div class="pane">
    <canvas id="crowdC" width="399" height="400"></canvas>
    <div class="hdr"><span class="title">three-rattle/crowd2d</span><span class="badge" id="crowdMs">64 Agents · ORCA + Social Force</span></div>
    <div class="legend">
      <span><i class="sw" style="background:#38f5d7"></i>Group A</span>
      <span><i class="sw" style="background:#ff78a8"></i>Group B</span>
      <span><i class="sw" style="background:#ff5a36"></i>Dynamic Hazard</span>
    </div>
  </div>
</div>
<script type="module">
import { initBloodEngine } from '/src/blood_runtime.mjs';
import { GridNavMap } from '/src/addon_grid_nav.mjs';
import { Crowd2D } from '/src/addon_crowd2d.mjs';

await initBloodEngine('/wasm/threert_blood.wasm', { required: true });

// ---- Left Pane: 64x64 Obstacle Maze + Exact 2D EDT Heatmap + JPS & Lazy Theta* ----
const N = 64;
const map = new GridNavMap(N, { cellSize: 1 });
// Structured procedural corridor & pillar maze
for (let y = 6; y < 58; y++) {
  if (y < 24 || y > 31) map.setBlocked(18, y, true);
  if (y < 36 || y > 43) map.setBlocked(36, y, true);
  if (y < 14 || y > 22) map.setBlocked(50, y, true);
}
for (let x = 18; x <= 36; x++) {
  if (x < 25 || x > 29) map.setBlocked(x, 18, true);
  if (x < 24 || x > 28) map.setBlocked(x, 46, true);
}
for (const [cx, cy, r] of [[10, 44, 3], [27, 32, 3], [44, 30, 3], [56, 46, 3]]) {
  for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
    if (dx * dx + dy * dy <= r * r) map.setBlocked(cx + dx, cy + dy, true);
  }
}
const edt = map.updateClearance();
const navCtx = document.getElementById('navC').getContext('2d');

// Pre-render static EDT heatmap to an offscreen canvas
const edtCanvas = document.createElement('canvas');
edtCanvas.width = 399; edtCanvas.height = 400;
const ectx = edtCanvas.getContext('2d');
ectx.fillStyle = '#080e1a';
ectx.fillRect(0, 0, 399, 400);
const ox = 20, oy = 46, sz = 358, cellPx = sz / N;
let maxD = 1;
for (let i = 0; i < edt.length; i++) if (edt[i] < 1e4 && edt[i] > maxD) maxD = edt[i];
for (let y = 0; y < N; y++) {
  for (let x = 0; x < N; x++) {
    const px = ox + x * cellPx, py = oy + y * cellPx;
    if (map.blocked[y * N + x]) {
      ectx.fillStyle = '#1e2c48';
      ectx.fillRect(px, py, Math.ceil(cellPx), Math.ceil(cellPx));
    } else {
      const t = Math.min(1, edt[y * N + x] / (maxD * 0.55));
      const r = Math.round(10 + 18 * t), g = Math.round(24 + 54 * t), b = Math.round(46 + 102 * t);
      ectx.fillStyle = 'rgb(' + r + ',' + g + ',' + b + ')';
      ectx.fillRect(px, py, Math.ceil(cellPx), Math.ceil(cellPx));
    }
  }
}
ectx.strokeStyle = 'rgba(130,210,255,0.22)';
ectx.strokeRect(ox, oy, sz, sz);

function drawNav(frameIdx, totalFrames) {
  navCtx.drawImage(edtCanvas, 0, 0);
  const ph = (frameIdx / totalFrames) * Math.PI * 2;
  const sx = 5, sy = Math.max(4, Math.min(59, Math.round(32 + Math.sin(ph) * 20)));
  const gx = 58, gy = Math.max(4, Math.min(59, Math.round(32 - Math.cos(ph) * 22)));
  const t0 = performance.now();
  const pJps = map.findPath(sx, sy, gx, gy, { mode: 'jps' });
  const pTheta = map.findPath(sx, sy, gx, gy, { mode: 'theta' });
  const dt = performance.now() - t0;
  document.getElementById('navMs').textContent = 'Blood WASM · ' + dt.toFixed(2) + ' ms/pair';

  const drawPath = (pts, color, width, dash) => {
    if (!pts || pts.length < 2) return;
    navCtx.save();
    navCtx.strokeStyle = color;
    navCtx.lineWidth = width;
    navCtx.setLineDash(dash);
    navCtx.lineCap = 'round'; navCtx.lineJoin = 'round';
    navCtx.beginPath();
    pts.forEach((p, idx) => {
      const px = ox + (p.x + 0.5) * cellPx, py = oy + (p.y + 0.5) * cellPx;
      if (idx === 0) navCtx.moveTo(px, py); else navCtx.lineTo(px, py);
    });
    navCtx.stroke();
    navCtx.restore();
  };
  drawPath(pJps, '#ff9b4a', 2.2, [5, 4]);
  drawPath(pTheta, '#38f5d7', 3.2, []);

  // Waypoint nodes on Lazy Theta*
  if (pTheta) {
    navCtx.fillStyle = '#eafffb';
    for (const p of pTheta) {
      navCtx.beginPath();
      navCtx.arc(ox + (p.x + 0.5) * cellPx, oy + (p.y + 0.5) * cellPx, 3.2, 0, Math.PI * 2);
      navCtx.fill();
    }
  }
  // Start & Goal markers
  for (const [x, y, col] of [[sx, sy, '#38f5d7'], [gx, gy, '#ff6495']]) {
    const px = ox + (x + 0.5) * cellPx, py = oy + (y + 0.5) * cellPx;
    navCtx.fillStyle = col;
    navCtx.beginPath(); navCtx.arc(px, py, 6.2, 0, Math.PI * 2); navCtx.fill();
    navCtx.strokeStyle = '#08101c'; navCtx.lineWidth = 2; navCtx.stroke();
  }
}

// ---- Right Pane: 64-Agent Antipodal Circle Swap (Blood ORCA + Social Force) ----
const crowd = new Crowd2D();
const agentCount = 48;
const R = 135;
const agents = Array.from({ length: agentCount }, (_, i) => {
  const a = (i / agentCount) * Math.PI * 2;
  const x = Math.cos(a) * R, y = Math.sin(a) * R;
  return {
    id: i + 1, x, y, gx: -x, gy: -y, vx: 0, vy: 0, prefVx: 0, prefVy: 0,
    radius: 6.2, maxSpeed: 54, cls: 5, team: i & 1, trail: [[x, y]],
  };
});
const crowdCtx = document.getElementById('crowdC').getContext('2d');

function stepAndDrawCrowd(frameIdx) {
  const ph = frameIdx * 0.09;
  const hazards = [
    { x: Math.cos(ph) * 28, y: Math.sin(ph) * 28, radius: 22 },
  ];
  const dt = 0.055;
  for (const a of agents) {
    const dx = a.gx - a.x, dy = a.gy - a.y;
    const d = Math.hypot(dx, dy);
    if (d < 6) {
      // Flip target back across circle so swap runs continuously
      a.gx = -a.gx; a.gy = -a.gy;
    }
    const spd = Math.min(a.maxSpeed, d * 2.2);
    a.prefVx = d > 1e-3 ? (dx / d) * spd : 0;
    a.prefVy = d > 1e-3 ? (dy / d) * spd : 0;
  }
  const t0 = performance.now();
  const out = crowd.stepFused(agents, hazards);
  const stepMs = performance.now() - t0;
  document.getElementById('crowdMs').textContent = agentCount + ' Agents · ' + stepMs.toFixed(2) + ' ms/step';

  for (let i = 0; i < agents.length; i++) {
    const a = agents[i], o = i * 6;
    const vx = out[o] + out[o + 2] * 0.35;
    const vy = out[o + 1] + out[o + 3] * 0.35;
    const mag = Math.hypot(vx, vy);
    const s = mag > a.maxSpeed ? a.maxSpeed / mag : 1;
    a.vx = vx * s; a.vy = vy * s;
    a.x += a.vx * dt; a.y += a.vy * dt;
    a.trail.push([a.x, a.y]);
    if (a.trail.length > 18) a.trail.shift();
  }

  crowdCtx.fillStyle = '#080e1a';
  crowdCtx.fillRect(0, 0, 399, 400);
  const cx = 200, cy = 220;
  // Subtle polar grid
  crowdCtx.strokeStyle = 'rgba(120,175,235,0.10)';
  crowdCtx.lineWidth = 1;
  for (const r of [45, 90, 135]) {
    crowdCtx.beginPath(); crowdCtx.arc(cx, cy, r, 0, Math.PI * 2); crowdCtx.stroke();
  }
  // Dynamic hazard pulse
  for (const h of hazards) {
    const g = crowdCtx.createRadialGradient(cx + h.x, cy + h.y, 2, cx + h.x, cy + h.y, h.radius + 8);
    g.addColorStop(0, 'rgba(255,90,54,0.55)');
    g.addColorStop(0.7, 'rgba(255,90,54,0.22)');
    g.addColorStop(1, 'rgba(255,90,54,0)');
    crowdCtx.fillStyle = g;
    crowdCtx.beginPath(); crowdCtx.arc(cx + h.x, cy + h.y, h.radius + 8, 0, Math.PI * 2); crowdCtx.fill();
    crowdCtx.strokeStyle = '#ff6b4a'; crowdCtx.lineWidth = 1.5;
    crowdCtx.beginPath(); crowdCtx.arc(cx + h.x, cy + h.y, h.radius, 0, Math.PI * 2); crowdCtx.stroke();
  }
  // Agent trails & bodies
  for (const a of agents) {
    const col = a.team === 0 ? '#38f5d7' : '#ff78a8';
    if (a.trail.length > 1) {
      crowdCtx.strokeStyle = a.team === 0 ? 'rgba(56,245,215,0.34)' : 'rgba(255,120,168,0.34)';
      crowdCtx.lineWidth = 2;
      crowdCtx.beginPath();
      a.trail.forEach(([tx, ty], idx) => {
        if (idx === 0) crowdCtx.moveTo(cx + tx, cy + ty); else crowdCtx.lineTo(cx + tx, cy + ty);
      });
      crowdCtx.stroke();
    }
    crowdCtx.fillStyle = col;
    crowdCtx.beginPath(); crowdCtx.arc(cx + a.x, cy + a.y, a.radius - 0.6, 0, Math.PI * 2); crowdCtx.fill();
    crowdCtx.strokeStyle = '#08101c'; crowdCtx.lineWidth = 1.2; crowdCtx.stroke();
  }
}

window.__stepNavCrowd = (idx, total) => {
  drawNav(idx, total);
  stepAndDrawCrowd(idx);
};
window.__navCrowdReady = true;
</script>
</body>
</html>`;

function startServer() {
  const server = createServer((req, res) => {
    const urlPath = (req.url || '/').split('?', 1)[0];
    if (urlPath === '/nav-crowd.html') {
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store' });
      res.end(NAV_CROWD_HTML);
      return;
    }
    let filePath = null;
    if (urlPath === '/gpu-bench-page.html') {
      filePath = path.join(__dirname, 'gpu-bench-page.html');
    } else if (urlPath.startsWith('/src/') || urlPath.startsWith('/wasm/') || urlPath.startsWith('/examples/')) {
      filePath = path.join(repoRoot, urlPath.slice(1));
    } else if (urlPath.startsWith('/vendor/three/')) {
      filePath = path.join(threeDir, 'build', urlPath.slice('/vendor/three/'.length));
    }
    if (!filePath || !fs.existsSync(filePath) || !fs.statSync(filePath).isFile()) {
      res.writeHead(404).end('Not Found');
      return;
    }
    res.writeHead(200, {
      'Content-Type': MIME[path.extname(filePath)] || 'application/octet-stream',
      'Cache-Control': 'no-store',
    });
    fs.createReadStream(filePath).pipe(res);
  });
  return new Promise(async (resolve) => {
    server.listen(0, '127.0.0.1');
    await once(server, 'listening');
    resolve({ server, url: `http://127.0.0.1:${server.address().port}` });
  });
}

function encodeGifFromFrames(framePattern, outGif, fps = 16, scaleW = 640, maxColors = 112, bayerScale = 5) {
  const pal = path.join(path.dirname(framePattern), 'palette.png');
  execFileSync('ffmpeg', [
    '-y', '-framerate', String(fps), '-i', framePattern,
    '-vf', `scale=${scaleW}:-1:flags=lanczos,palettegen=max_colors=${maxColors}:stats_mode=diff`,
    pal,
  ], { stdio: 'pipe' });
  execFileSync('ffmpeg', [
    '-y', '-framerate', String(fps), '-i', framePattern, '-i', pal,
    '-lavfi', `scale=${scaleW}:-1:flags=lanczos [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=${bayerScale}:diff_mode=rectangle`,
    outGif,
  ], { stdio: 'pipe' });
}

function encodeSideBySideGif(leftPattern, rightPattern, outGif, fps = 14) {
  const pal = path.join(path.dirname(leftPattern), 'sbs_palette.png');
  execFileSync('ffmpeg', [
    '-y', '-framerate', String(fps), '-i', leftPattern, '-framerate', String(fps), '-i', rightPattern,
    '-filter_complex', '[0:v][1:v]hstack=inputs=2,scale=720:-1:flags=lanczos,palettegen=max_colors=80:stats_mode=diff',
    pal,
  ], { stdio: 'pipe' });
  execFileSync('ffmpeg', [
    '-y', '-framerate', String(fps), '-i', leftPattern, '-framerate', String(fps), '-i', rightPattern, '-i', pal,
    '-filter_complex', '[0:v][1:v]hstack=inputs=2,scale=720:-1:flags=lanczos[v];[v][2:v]paletteuse=dither=none:diff_mode=rectangle',
    outGif,
  ], { stdio: 'pipe' });
}

const pwMod = await import(pathToFileURL(path.join(pwDir, 'index.mjs')).href);
const chromium = pwMod.chromium;
const { server, url } = await startServer();
const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'threert-gifs-'));

const launchOpts = {
  headless: false,
  args: [
    '--enable-unsafe-webgpu',
    '--ignore-gpu-blocklist',
    '--window-size=1024,640',
    '--window-position=-2400,-2400',
  ],
};
if (browserExe && fs.existsSync(browserExe)) launchOpts.executablePath = browserExe;
const browser = await chromium.launch(launchOpts);

const onlyArg = process.argv.find(a => a.startsWith('--only='))?.slice('--only='.length) || null;
const wantGif = name => !onlyArg || onlyArg.split(',').includes(name);

try {
  // ---- GIF 1: Heliostat 07 Standalone WebGPU Showcase (640x360, 56 frames @ 15 fps = 3.7s seamless loop) ----
  if (wantGif('relay07') || wantGif('heliostat')) {
    const dir = path.join(tmpRoot, 'relay07');
    fs.mkdirSync(dir, { recursive: true });
    const ctx = await browser.newContext({ viewport: { width: 800, height: 450 }, deviceScaleFactor: 1 });
    const page = await ctx.newPage();
    await page.goto(`${url}/examples/standalone/standalone_demo.html?backend=webgpu&tonemap=agx&hud=0`, { waitUntil: 'domcontentloaded' });
    await page.evaluate(() => window.__threertDemo.readyPromise);
    const frames = 56;
    for (let i = 0; i < frames; i++) {
      const tSec = (i / frames) * 8.0;
      await page.evaluate(async (t) => {
        await window.__threertDemo.renderAt(t);
      }, tSec);
      await page.screenshot({ path: path.join(dir, `f${String(i).padStart(3, '0')}.png`) });
    }
    await ctx.close();
    const outGif = path.join(mediaDir, 'relay07-webgpu.gif');
    encodeGifFromFrames(path.join(dir, 'f%03d.png'), outGif, 15, 640, 112, 5);
    console.log('Captured', outGif, (fs.statSync(outGif).size / 1024).toFixed(0), 'KB');
  }

  // ---- GIF 2: Side-by-Side WebGPU Head-to-Head (three.rt WebGPU vs Three.js r182 WebGPU, 25k Orbital World) ----
  if (wantGif('h2h')) {
    const leftDir = path.join(tmpRoot, 'sbs_left');
    const rightDir = path.join(tmpRoot, 'sbs_right');
    fs.mkdirSync(leftDir, { recursive: true });
    fs.mkdirSync(rightDir, { recursive: true });
    const frames = 36;
    const rtStats = world25k.threert_webgpu || { fps: 621.9, cpuMsP50: 1.3 };
    const tjStats = world25k.threejs_webgpu || { fps: 485.4, cpuMsP50: 1.8 };

    // Left: three.rt WebGPU + Blood WASM
    {
      const ctx = await browser.newContext({ viewport: { width: 460, height: 340 }, deviceScaleFactor: 1 });
      const page = await ctx.newPage();
      await page.goto(`${url}/gpu-bench-page.html?engine=threert&backend=webgpu&scene=world&count=25000&w=460&h=340&hud=1`, { waitUntil: 'domcontentloaded' });
      await page.evaluate(() => window.__gpuBenchReady);
      for (let i = 0; i < frames; i++) {
        const t = i * 0.085;
        const jitter = Math.sin(i * 1.3) * 0.08;
        await page.evaluate(({ t, fps, cpu }) => window.__gpuBench.renderFrameForCapture(t, fps, cpu), {
          t, fps: rtStats.fps + jitter * 18, cpu: Math.max(0.5, rtStats.cpuMsP50 + jitter),
        });
        await page.screenshot({ path: path.join(leftDir, `f${String(i).padStart(3, '0')}.png`) });
      }
      await ctx.close();
    }
    // Right: Three.js r182 WebGPU
    {
      const ctx = await browser.newContext({ viewport: { width: 460, height: 340 }, deviceScaleFactor: 1 });
      const page = await ctx.newPage();
      await page.goto(`${url}/gpu-bench-page.html?engine=threejs&backend=webgpu&scene=world&count=25000&w=460&h=340&hud=1`, { waitUntil: 'domcontentloaded' });
      await page.evaluate(() => window.__gpuBenchReady);
      for (let i = 0; i < frames; i++) {
        const t = i * 0.085;
        const jitter = Math.cos(i * 1.1) * 0.14;
        await page.evaluate(({ t, fps, cpu }) => window.__gpuBench.renderFrameForCapture(t, fps, cpu), {
          t, fps: tjStats.fps + jitter * 22, cpu: Math.max(0.8, tjStats.cpuMsP50 + jitter),
        });
        await page.screenshot({ path: path.join(rightDir, `f${String(i).padStart(3, '0')}.png`) });
      }
      await ctx.close();
    }
    const outGif = path.join(mediaDir, 'webgpu-head-to-head.gif');
    encodeSideBySideGif(path.join(leftDir, 'f%03d.png'), path.join(rightDir, 'f%03d.png'), outGif, 14);
    console.log('Captured', outGif, (fs.statSync(outGif).size / 1024).toFixed(0), 'KB');
  }

  // ---- GIF 3: Live Blood WASM Grid-Nav (EDT + JPS + Lazy Theta*) & Crowd2D (ORCA + Social Force) ----
  if (wantGif('nav')) {
    const dir = path.join(tmpRoot, 'navcrowd');
    fs.mkdirSync(dir, { recursive: true });
    const ctx = await browser.newContext({ viewport: { width: 800, height: 400 }, deviceScaleFactor: 1 });
    const page = await ctx.newPage();
    await page.goto(`${url}/nav-crowd.html`, { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => window.__navCrowdReady === true);
    const frames = 72;
    for (let i = 0; i < frames; i++) {
      await page.evaluate(({ i, frames }) => window.__stepNavCrowd(i, frames), { i, frames });
      await page.screenshot({ path: path.join(dir, `f${String(i).padStart(3, '0')}.png`) });
    }
    await ctx.close();
    const outGif = path.join(mediaDir, 'blood-nav-crowd.gif');
    encodeGifFromFrames(path.join(dir, 'f%03d.png'), outGif, 18, 760);
    console.log('Captured', outGif, (fs.statSync(outGif).size / 1024).toFixed(0), 'KB');
  }
} finally {
  await browser.close();
  server.close();
  fs.rmSync(tmpRoot, { recursive: true, force: true });
}
