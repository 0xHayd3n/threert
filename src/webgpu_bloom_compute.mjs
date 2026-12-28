// Pure WebGPU compute Dual-Filter Kawase bloom pyramid + optional anamorphic lens streak.
// Runs bright-pass extraction, optional horizontal anamorphic streak, Karis-weighted 5-tap
// downsamples (1/4 -> 1/8 -> 1/16) and 8-tap circular tent upsamples (1/16 -> 1/8 -> 1/4)
// inside a single GPUCommandEncoder with zero render passes or vertex/rasterizer overhead.

const BLOOM_COMPUTE_WGSL = /* wgsl */ `
struct BloomParams {
  dstSize: vec2f,
  invDstSize: vec2f,
  offset: vec2f,
  cutoff: f32,
  mode: f32,
};

@group(0) @binding(0) var<uniform> P: BloomParams;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var srcSamp: sampler;
@group(0) @binding(3) var dstTex: texture_storage_2d<rgba16float, write>;

fn tap(uv: vec2f) -> vec3f {
  return textureSampleLevel(srcTex, srcSamp, clamp(uv, vec2f(0.001), vec2f(0.999)), 0.0).rgb;
}

fn karisWeight(c: vec3f) -> f32 {
  return 1.0 / (1.0 + max(c.r, max(c.g, c.b)));
}

@compute @workgroup_size(8, 8, 1)
fn bright(@builtin(global_invocation_id) gid: vec3u) {
  let w = u32(P.dstSize.x);
  let h = u32(P.dstSize.y);
  if (gid.x >= w || gid.y >= h) { return; }
  let uv = (vec2f(gid.xy) + vec2f(0.5)) * P.invDstSize;
  let signal = textureSampleLevel(srcTex, srcSamp, uv, 0.0).rgb;
  var outCol: vec3f;
  if (P.mode > 1.5) {
    let peak = max(signal.r, max(signal.g, signal.b));
    outCol = signal * max(0.0, peak - 0.72) / max(peak, 0.001);
  } else {
    let c = clamp(signal, vec3f(0.0), vec3f(1.0));
    let peak = max(c.r, max(c.g, c.b));
    if (P.mode > 0.5) {
      outCol = c * smoothstep(0.74, 0.99, peak);
    } else {
      let lo = max(0.0, P.cutoff - 0.07);
      let knee = smoothstep(lo, min(1.0, P.cutoff + 0.10), peak);
      let excess = max(0.0, peak - lo) / max(1.0 - lo, 0.08);
      outCol = c * (knee * excess);
    }
  }
  textureStore(dstTex, vec2i(gid.xy), vec4f(outCol, 1.0));
}

fn streakTap(uv: vec2f) -> vec3f {
  let c = tap(uv);
  let peak = max(c.r, max(c.g, c.b));
  return c * smoothstep(0.60, 1.05, peak);
}

@compute @workgroup_size(8, 8, 1)
fn streak(@builtin(global_invocation_id) gid: vec3u) {
  let w = u32(P.dstSize.x);
  let h = u32(P.dstSize.y);
  if (gid.x >= w || gid.y >= h) { return; }
  let uv = (vec2f(gid.xy) + vec2f(0.5)) * P.invDstSize;
  // 12-tap silky overlapping linear anamorphic streak sampling Karis-filtered 1/8-res mip
  var sum = 0.12 * streakTap(uv);
  for (var i: i32 = 1; i <= 12; i = i + 1) {
    let k = f32(i) / 12.0;
    let d = vec2f(k * 0.034, 0.0);
    let wings = streakTap(uv - d) + streakTap(uv + d);
    let wTap = exp(-k * 2.15) * 0.088;
    let lensTint = mix(vec3f(1.0), vec3f(0.68, 0.88, 1.24), k * 0.65);
    sum += wings * lensTint * wTap;
  }
  textureStore(dstTex, vec2i(gid.xy), vec4f(sum, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn kawaseDown(@builtin(global_invocation_id) gid: vec3u) {
  let w = u32(P.dstSize.x);
  let h = u32(P.dstSize.y);
  if (gid.x >= w || gid.y >= h) { return; }
  let uv = (vec2f(gid.xy) + vec2f(0.5)) * P.invDstSize;
  let o = P.offset;
  let p = vec2f(o.x, -o.y);
  let c0 = tap(uv);
  let c1 = tap(uv + o);
  let c2 = tap(uv - o);
  let c3 = tap(uv + p);
  let c4 = tap(uv - p);
  let w0 = 4.0 * karisWeight(c0);
  let w1 = karisWeight(c1);
  let w2 = karisWeight(c2);
  let w3 = karisWeight(c3);
  let w4 = karisWeight(c4);
  let res = (c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3 + c4 * w4) / max(w0 + w1 + w2 + w3 + w4, 0.0001);
  textureStore(dstTex, vec2i(gid.xy), vec4f(res, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn kawaseUp(@builtin(global_invocation_id) gid: vec3u) {
  let w = u32(P.dstSize.x);
  let h = u32(P.dstSize.y);
  if (gid.x >= w || gid.y >= h) { return; }
  let uv = (vec2f(gid.xy) + vec2f(0.5)) * P.invDstSize;
  let o = P.offset;
  let hOff = o * 0.5;
  var sum = (tap(uv + vec2f(-o.x, 0.0)) + tap(uv + vec2f(o.x, 0.0)) +
             tap(uv + vec2f(0.0, -o.y)) + tap(uv + vec2f(0.0, o.y))) * 2.0;
  sum += tap(uv + vec2f(-hOff.x, -hOff.y)) + tap(uv + vec2f(hOff.x, -hOff.y)) +
         tap(uv + vec2f(-hOff.x, hOff.y)) + tap(uv + vec2f(hOff.x, hOff.y));
  textureStore(dstTex, vec2i(gid.xy), vec4f(sum * (1.0 / 12.0), 1.0));
}
`;

const SLOT_STRIDE = 256;
const SLOT_FLOATS = SLOT_STRIDE / 4;
const SLOT_COUNT = 7;

export class WebGpuBloomCompute {
  constructor(device) {
    this.device = device;
    this.enabled = false;
    this.disposed = false;
    this.w = 0;
    this.h = 0;
    this.bloomView = null;
    this.streakView = null;
    this._tex = null;
    this._views = null;
    this._bgCache = null;
    this._uniformData = new Float32Array(SLOT_COUNT * SLOT_FLOATS);
    if (!device || typeof device.createComputePipeline !== 'function' || typeof GPUShaderStage === 'undefined') return;
    try {
      const C = GPUShaderStage.COMPUTE;
      this.bgl = device.createBindGroupLayout({
        label: 'rt-bloom-compute-bgl',
        entries: [
          { binding: 0, visibility: C, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 32 } },
          { binding: 1, visibility: C, texture: { sampleType: 'float' } },
          { binding: 2, visibility: C, sampler: { type: 'filtering' } },
          { binding: 3, visibility: C, storageTexture: { access: 'write-only', format: 'rgba16float' } }
        ]
      });
      const pl = device.createPipelineLayout({ label: 'rt-bloom-compute-pl', bindGroupLayouts: [this.bgl] });
      const mod = device.createShaderModule({ label: 'rt-bloom-compute-wgsl', code: BLOOM_COMPUTE_WGSL });
      const mkPipe = entryPoint => device.createComputePipeline({
        label: `rt-bloom-${entryPoint}-pipe`,
        layout: pl,
        compute: { module: mod, entryPoint }
      });
      this.pBright = mkPipe('bright');
      this.pStreak = mkPipe('streak');
      this.pDown = mkPipe('kawaseDown');
      this.pUp = mkPipe('kawaseUp');
      this.sampler = device.createSampler({
        label: 'rt-bloom-linear-clamp',
        magFilter: 'linear',
        minFilter: 'linear',
        addressModeU: 'clamp-to-edge',
        addressModeV: 'clamp-to-edge'
      });
      this.uniformBuf = device.createBuffer({
        label: 'rt-bloom-compute-ubo',
        size: SLOT_COUNT * SLOT_STRIDE,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
      });
      this.enabled = true;
    } catch {
      this.dispose();
    }
  }

  _destroyTextures() {
    if (this._tex) {
      for (const tex of Object.values(this._tex)) tex?.destroy?.();
    }
    this._tex = null;
    this._views = null;
    this._bgCache = null;
    this.bloomView = null;
    this.streakView = null;
    this.w = 0;
    this.h = 0;
  }

  _ensureTextures(fullW, fullH) {
    const qW = Math.max(2, fullW >> 2), qH = Math.max(2, fullH >> 2);
    const eW = Math.max(2, fullW >> 3), eH = Math.max(2, fullH >> 3);
    const sW = Math.max(2, fullW >> 4), sH = Math.max(2, fullH >> 4);
    if (this._tex && this.w === fullW && this.h === fullH) return;
    this._destroyTextures();
    const d = this.device, U = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING;
    const mk = (label, w, h) => d.createTexture({ label, size: [w, h, 1], format: 'rgba16float', usage: U });
    const a1 = mk('rt-bloom-a1', qW, qH);
    const a2 = mk('rt-bloom-a2', qW, qH);
    const a3 = mk('rt-bloom-a3', eW, eH);
    const a4 = mk('rt-bloom-a4', sW, sH);
    const streak = mk('rt-bloom-streak', qW, qH);
    this._tex = { a1, a2, a3, a4, streak };
    this._views = {
      a1: a1.createView(),
      a2: a2.createView(),
      a3: a3.createView(),
      a4: a4.createView(),
      streak: streak.createView()
    };
    this._dims = { qW, qH, eW, eH, sW, sH };
    this.bloomView = this._views.a1;
    this.streakView = this._views.streak;
    this.w = fullW;
    this.h = fullH;
  }

  _ensureBindGroups(srcView) {
    const c = this._bgCache;
    if (c && c.srcView === srcView && c.w === this.w && c.h === this.h) return c;
    const d = this.device, v = this._views;
    const mkBG = (src, dst) => d.createBindGroup({
      layout: this.bgl,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf, offset: 0, size: 32 } },
        { binding: 1, resource: src },
        { binding: 2, resource: this.sampler },
        { binding: 3, resource: dst }
      ]
    });
    return (this._bgCache = {
      srcView,
      w: this.w,
      h: this.h,
      bright: mkBG(srcView, v.a1),
      streak: mkBG(v.a3, v.streak),
      d1: mkBG(v.a1, v.a3),
      d2: mkBG(v.a3, v.a4),
      u1: mkBG(v.a4, v.a3),
      u2: mkBG(v.a3, v.a2),
      u3: mkBG(v.a2, v.a1)
    });
  }

  _writeSlot(slot, dstW, dstH, offX, offY, cutoff, mode) {
    const u = this._uniformData, o = slot * SLOT_FLOATS;
    u[o] = dstW;
    u[o + 1] = dstH;
    u[o + 2] = 1 / dstW;
    u[o + 3] = 1 / dstH;
    u[o + 4] = offX;
    u[o + 5] = offY;
    u[o + 6] = cutoff;
    u[o + 7] = mode;
  }

  dispatch(encoder, srcView, fullW, fullH, { cutoff = 0.93, mode = 0, bloom = true, streak = false, timestampWrites = null } = {}) {
    if (!this.enabled || this.disposed || !srcView || fullW < 2 || fullH < 2 || (!bloom && !streak)) return false;
    this._ensureTextures(fullW, fullH);
    const bg = this._ensureBindGroups(srcView);
    const { qW, qH, eW, eH, sW, sH } = this._dims;

    this._writeSlot(0, qW, qH, 0, 0, cutoff, mode);
    this._writeSlot(1, qW, qH, 0, 0, 0, 0);
    this._writeSlot(2, eW, eH, 1 / qW, 1 / qH, 0, 0);
    this._writeSlot(3, sW, sH, 1 / eW, 1 / eH, 0, 0);
    this._writeSlot(4, eW, eH, 1 / sW, 1 / sH, 0, 0);
    this._writeSlot(5, qW, qH, 1 / eW, 1 / eH, 0, 0);
    this._writeSlot(6, qW, qH, 0.65 / qW, 0.65 / qH, 0, 0);
    this.device.queue.writeBuffer(this.uniformBuf, 0, this._uniformData);

    const ts = label => (typeof timestampWrites === 'function' ? timestampWrites(label) : undefined);
    const runPass = (label, pipe, bindGroup, slot, w, h) => {
      const tw = ts(label);
      const pass = encoder.beginComputePass(tw ? { label, timestampWrites: tw } : { label });
      pass.setPipeline(pipe);
      pass.setBindGroup(0, bindGroup, [slot * SLOT_STRIDE]);
      pass.dispatchWorkgroups((w + 7) >> 3, (h + 7) >> 3, 1);
      pass.end();
    };

    runPass('rt-bloom-bright', this.pBright, bg.bright, 0, qW, qH);

    if (streak || bloom) {
      runPass('rt-bloom-d1', this.pDown, bg.d1, 2, eW, eH);
    }
    if (streak) {
      runPass('rt-bloom-streak', this.pStreak, bg.streak, 1, qW, qH);
    }

    if (bloom) {
      runPass('rt-bloom-d2', this.pDown, bg.d2, 3, sW, sH);
      runPass('rt-bloom-u1', this.pUp, bg.u1, 4, eW, eH);
      runPass('rt-bloom-u2', this.pUp, bg.u2, 5, qW, qH);
      runPass('rt-bloom-u3', this.pUp, bg.u3, 6, qW, qH);
    }
    return true;
  }

  dispose() {
    this.disposed = true;
    this.enabled = false;
    this._destroyTextures();
    this.uniformBuf?.destroy?.();
    this.uniformBuf = null;
  }
}
