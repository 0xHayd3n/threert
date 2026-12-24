import { once } from 'node:events';
import fs from 'node:fs';
import { createServer } from 'node:http';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..');

const threeDir = process.env.THREERT_BENCH_THREE || path.join(repoRoot, 'node_modules', 'three');
const pwDir = process.env.THREERT_BENCH_PW || path.join(repoRoot, 'node_modules', 'playwright-core');
const browserExe = process.env.THREERT_BENCH_BROWSER || '';

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.wasm': 'application/wasm',
  '.json': 'application/json',
  '.css': 'text/css; charset=utf-8',
};

function startBenchServer() {
  const server = createServer((req, res) => {
    const urlPath = (req.url || '/').split('?', 1)[0];
    let filePath = null;
    if (urlPath === '/' || urlPath === '/gpu-bench-page.html') {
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
    const ext = path.extname(filePath);
    res.writeHead(200, {
      'Content-Type': MIME[ext] || 'application/octet-stream',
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

const pwMod = await import(pathToFileURL(path.join(pwDir, 'index.mjs')).href);
const chromium = pwMod.chromium;
const { server, url } = await startBenchServer();

const launchOpts = {
  headless: false,
  args: [
    '--enable-unsafe-webgpu',
    '--ignore-gpu-blocklist',
    '--disable-frame-rate-limit',
    '--disable-gpu-vsync',
    '--window-size=1320,820',
    '--window-position=-2400,-2400',
  ],
};
if (browserExe && fs.existsSync(browserExe)) launchOpts.executablePath = browserExe;

const browser = await chromium.launch(launchOpts);

const matrix = [
  // Scene A: Large 3D World (RattleSoaScene + Blood SIMD + DrawIndexedIndirect vs Three.js Frustum + Matrix4 + InstancedMesh)
  { scene: 'world', count: 25000, label: '3D Orbital World Cull+Pack (25,000 instances)' },
  { scene: 'world', count: 50000, label: '3D Orbital World Cull+Pack (50,000 instances)' },
  // Scene B: Dynamic Animated PBR Swarm (per-frame motion + frustum cull + GPU instancing)
  { scene: 'swarm', count: 5000,  label: 'Dynamic PBR Swarm (5,000 instances)' },
  { scene: 'swarm', count: 15000, label: 'Dynamic PBR Swarm (15,000 instances)' },
  // Scene C: High-draw-call un-instanced scene graph (individual Mesh nodes)
  { scene: 'meshes', count: 1000, label: 'Multi-Draw Scene Graph (1,000 meshes)' },
  { scene: 'meshes', count: 2500, label: 'Multi-Draw Scene Graph (2,500 meshes)' },
];

const engines = [
  { engine: 'threert', backend: 'webgpu', label: 'three.rt WebGPU' },
  { engine: 'threert', backend: 'webgl2', label: 'three.rt WebGL2' },
  { engine: 'threejs', backend: 'webgpu', label: 'Three.js r182 WebGPU' },
  { engine: 'threejs', backend: 'webgl2', label: 'Three.js r182 WebGL2' },
];

const gpuInfo = {};
const rows = [];

try {
  for (const sc of matrix) {
    const entry = { ...sc, results: {} };
    for (const eng of engines) {
      const ctx = await browser.newContext({ viewport: { width: 1280, height: 720 }, deviceScaleFactor: 1 });
      const page = await ctx.newPage();
      const consoleErrors = [];
      page.on('console', msg => { if (msg.type() === 'error') consoleErrors.push(msg.text()); });
      page.on('pageerror', err => consoleErrors.push(String(err)));

      const target = `${url}/gpu-bench-page.html?engine=${eng.engine}&backend=${eng.backend}&scene=${sc.scene}&count=${sc.count}&w=1280&h=720`;
      try {
        await page.goto(target, { waitUntil: 'domcontentloaded', timeout: 25000 });
        await page.evaluate(() => window.__gpuBenchReady);
        if (!gpuInfo.browser) {
          const info = await page.evaluate(async () => {
            let adapterDesc = '';
            try {
              const ad = await navigator.gpu?.requestAdapter();
              const i = ad?.info;
              adapterDesc = [i?.vendor, i?.architecture, i?.description].filter(Boolean).join(' / ');
            } catch {}
            return { ua: navigator.userAgent, adapterDesc };
          });
          gpuInfo.browser = info.ua;
          gpuInfo.adapter = info.adapterDesc;
        }
        const res = await page.evaluate(() => window.__gpuBench.runBenchmark({ warmup: 25, samples: 100 }));
        res.consoleErrors = consoleErrors;
        entry.results[`${eng.engine}_${eng.backend}`] = res;
        console.log(
          `[${sc.scene}:${sc.count}] ${eng.label.padEnd(22)} | FPS=${String(res.fps).padStart(6)} | 1%low=${String(res.low1Fps).padStart(6)} | CPU p50=${String(res.cpuMsP50).padStart(6)}ms | frame=${String(res.frameMsP50).padStart(6)}ms | vis=${res.visible} | lit=${res.nonBlackRatio} | errs=${res.errors.length + consoleErrors.length}`,
        );
      } catch (err) {
        entry.results[`${eng.engine}_${eng.backend}`] = { error: String(err.message || err) };
        console.warn(`[${sc.scene}:${sc.count}] ${eng.label} FAILED:`, err.message);
      } finally {
        await ctx.close();
      }
    }
    rows.push(entry);
  }
} finally {
  await browser.close();
  server.close();
}

const output = { resolution: '1280x720', gpuInfo, scenes: rows };
const outIdx = process.argv.indexOf('--out');
if (outIdx >= 0 && process.argv[outIdx + 1]) {
  fs.writeFileSync(process.argv[outIdx + 1], JSON.stringify(output, null, 2) + '\n');
}
console.log('\nGPU benchmark complete.');
