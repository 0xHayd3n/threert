// Temporal AA / temporal upscaling for single-sample, linear HDR scene color.
import { Vector3 } from './math_ext.mjs';

export function halton(index, base) {
  if (!Number.isSafeInteger(index) || index < 0 || !Number.isSafeInteger(base) || base < 2) {
    throw new RangeError('Halton requires a non-negative integer index and an integer base >= 2');
  }
  let value = 0, place = 1;
  while (index > 0) {
    place /= base;
    value += place * (index % base);
    index = Math.floor(index / base);
  }
  return value;
}

export function haltonJitter(frameIndex, width, height, period = 16) {
  if (!Number.isSafeInteger(frameIndex) || frameIndex < 0 || !Number.isSafeInteger(period) || period < 1) {
    throw new RangeError('Expected a non-negative frame index and a positive integer jitter period');
  }
  // Skip the corner sample at index zero. Pixel offsets are in render, not display, pixels.
  const i = frameIndex % period + 1;
  const x = halton(i, 2) - 0.5, y = halton(i, 3) - 0.5;
  return { x, y, ndcX: 2 * x / Math.max(1, width), ndcY: -2 * y / Math.max(1, height) };
}

export function applyProjectionJitter(projElements, ndcX, ndcY, out) {
  if (out === undefined) out = projElements.slice();
  else if (out !== projElements) {
    for (let i = 0; i < 16; i++) out[i] = projElements[i];
  }
  out[8] += ndcX;
  out[9] += ndcY;
  return out;
}

// Pass both *homogeneous*, unjittered positions through perspective-correct varyings.
// Call in the opaque fragment shader and write the result to the rg16float attachment.
export const TAA_VELOCITY_WGSL = `
fn computeMotionVector(currClipUnjittered: vec4f, prevClipUnjittered: vec4f) -> vec2f {
  // A point behind the previous eye has no valid history. Force an out-of-bounds UV.
  if (prevClipUnjittered.w <= 0.0 || currClipUnjittered.w <= 0.0) { return vec2f(2.0); }
  let currUV = (currClipUnjittered.xy / currClipUnjittered.w) * vec2f(0.5, -0.5) + 0.5;
  let prevUV = (prevClipUnjittered.xy / prevClipUnjittered.w) * vec2f(0.5, -0.5) + 0.5;
  return currUV - prevUV;
}`;

export const TAA_RESOLVE_WGSL = `
struct TaaParams {
  renderSize: vec2f,
  outputSize: vec2f,
  invOutputSize: vec2f,
  jitter: vec2f,
  historyWeight: f32,
  varianceGamma: f32,
  sharpen: f32,
  reversedDepth: f32,
  reset: f32,
}
@group(0) @binding(0) var<uniform> params: TaaParams;
@group(0) @binding(1) var colorTex: texture_2d<f32>;
@group(0) @binding(2) var depthTex: texture_depth_2d;
@group(0) @binding(3) var velocityTex: texture_2d<f32>;
@group(0) @binding(4) var historyTex: texture_2d<f32>;
@group(0) @binding(5) var linearClamp: sampler;
@group(0) @binding(6) var nextHistory: texture_storage_2d<rgba16float, write>;

fn toYCoCg(c: vec3f) -> vec3f {
  return vec3f(dot(c, vec3f(0.25, 0.5, 0.25)), (c.r - c.b) * 0.5, (2.0 * c.g - c.r - c.b) * 0.25);
}
fn fromYCoCg(c: vec3f) -> vec3f {
  return vec3f(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

// Fold the two positive cubic weights into one linear sample on each axis.
// Drop the four small corner products, then renormalize to preserve constant colors.
fn sampleCatmullRom5(uv: vec2f) -> vec3f {
  let p = uv * params.outputSize - 0.5;
  let f = fract(p);
  let w0 = -0.5 * f * (1.0 - f) * (1.0 - f);
  let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
  let w3 = -0.5 * f * f * (1.0 - f);
  let w12 = 1.0 - w0 - w3;
  let base = floor(p) + 0.5;
  let a = (base - 1.0) * params.invOutputSize;
  let b = (base + w2 / w12) * params.invOutputSize;
  let c = (base + 2.0) * params.invOutputSize;
  let center = w12.x * w12.y;
  let sides = vec4f(w0.x * w12.y, w3.x * w12.y, w12.x * w0.y, w12.x * w3.y);
  var sum = textureSampleLevel(historyTex, linearClamp, b, 0.0).rgb * center;
  sum += textureSampleLevel(historyTex, linearClamp, vec2f(a.x, b.y), 0.0).rgb * sides.x;
  sum += textureSampleLevel(historyTex, linearClamp, vec2f(c.x, b.y), 0.0).rgb * sides.y;
  sum += textureSampleLevel(historyTex, linearClamp, vec2f(b.x, a.y), 0.0).rgb * sides.z;
  sum += textureSampleLevel(historyTex, linearClamp, vec2f(b.x, c.y), 0.0).rgb * sides.w;
  return sum / (center + dot(sides, vec4f(1.0)));
}

// RCAS negative-lobe bounds for the four axial neighbors, in local HDR exposure.
// Return only the detail so previously sharpened history is not sharpened again.
fn rcasDetail(c: vec3f, lo: vec3f, hi: vec3f, ring: vec3f) -> vec3f {
  let peak = max(hi, c);
  let ceiling = max(1.0, 1.25 * max(peak.r, max(peak.g, peak.b)));
  let darkLimit = min(lo, c) / max(hi, vec3f(0.00001));
  let lightLimit = (ceiling - peak) / max(ceiling - lo, vec3f(0.00001));
  let bound = min(darkLimit, lightLimit);
  let strength = clamp(0.25 * min(bound.r, min(bound.g, bound.b)), 0.0, 0.1875) * params.sharpen;
  return (4.0 * c - ring) * (strength / (1.0 - 4.0 * strength));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (any(gid.xy >= vec2u(params.outputSize))) { return; }
  let uv = (vec2f(gid.xy) + 0.5) * params.invOutputSize;
  // For the right-handed projection w = -viewZ. Adding to columns [8,9]
  // moves rasterized geometry by -jitter pixels. History stays unjittered.
  let src = uv * params.renderSize - params.jitter;
  let last = vec2i(params.renderSize) - 1;
  let center = clamp(vec2i(floor(src)), vec2i(0), last);
  let subpixel = src - (vec2f(center) + 0.5);
  let reverse = params.reversedDepth > 0.5;
  var closest = center;
  var closestZ = select(1.0, 0.0, reverse);
  var moment1 = vec3f(0.0);
  var moment2 = vec3f(0.0);
  var colorSum = vec4f(0.0);
  var weightSum = 0.0;
  var ring = vec3f(0.0);
  var ringMin = vec3f(65504.0);
  var ringMax = vec3f(0.0);
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let offset = vec2i(x, y);
      let tap = clamp(center + offset, vec2i(0), last);
      let z = textureLoad(depthTex, tap, 0);
      // Prefer the center on flat surfaces (including the depth clear value).
      if (select((z < closestZ), (z > closestZ), reverse) || (z == closestZ && x == 0 && y == 0)) {
        closestZ = z;
        closest = tap;
      }
      let color = textureLoad(colorTex, tap, 0);
      let yc = toYCoCg(color.rgb);
      moment1 += yc;
      moment2 += yc * yc;
      // Compact reconstruction kernel centered on the display sample, not
      // the nearest low-resolution texel. Use unclamped offsets at borders.
      let delta = vec2f(offset) - subpixel;
      let kernel = max(vec2f(0.0), 1.0 - delta * delta);
      let w = kernel.x * kernel.y;
      colorSum += color * (w * w);
      weightSum += w * w;
      if (abs(x) + abs(y) == 1) {
        ring += color.rgb;
        ringMin = min(ringMin, color.rgb);
        ringMax = max(ringMax, color.rgb);
      }
    }
  }
  let current = colorSum / weightSum;
  let velocity = textureLoad(velocityTex, closest, 0).xy;
  let prevUV = uv - velocity;
  var resolved = current.rgb;
  var historyMix = 0.0;
  if (params.reset < 0.5 && params.historyWeight > 0.0 &&
      all(prevUV >= vec2f(0.0)) && all(prevUV <= vec2f(1.0))) {
    let mean = moment1 / 9.0;
    let sigma = sqrt(max(moment2 / 9.0 - mean * mean, vec3f(0.0)));
    let extent = params.varianceGamma * sigma;
    let yc = clamp(toYCoCg(sampleCatmullRom5(prevUV)), mean - extent, mean + extent);
    let history = max(fromYCoCg(yc), vec3f(0.0));
    // Karis inverse-luma weights, normalized after applying temporal confidence.
    let wc = (1.0 - params.historyWeight) / (1.0 + max(0.0, toYCoCg(current.rgb).x));
    let wh = params.historyWeight / (1.0 + max(0.0, yc.x));
    historyMix = wh / (wc + wh);
    resolved = mix(current.rgb, history, historyMix);
  }
  if (params.sharpen > 0.0) {
    resolved += (1.0 - historyMix) * rcasDetail(current.rgb, ringMin, ringMax, ring);
  }
  textureStore(nextHistory, vec2i(gid.xy), vec4f(clamp(resolved, vec3f(0.0), vec3f(65504.0)), current.a));
}`;

const saturate = value => Math.max(0, Math.min(value, 1));

export class WebGpuTaaSystem {
  static enable(renderer, options) { return renderer.taa = new this(renderer.device, options); }

  // Binding 1 is the face selector for the separate shadow entry points. The
  // color pass instead binds the two unjittered camera matrices there.
  _motion = {
    object: ', prevModel: mat4x4f',
    surface: '@location(4) current:vec4f, @location(5) previous:vec4f,',
    vertex: transform => `,motion.currVP*world,motion.prevVP*obj.prevModel${transform}*vec4f(pos,1.)`,
    fragment: /* wgsl */ `
struct Motion { currVP:mat4x4f, prevVP:mat4x4f }
@group(0) @binding(1) var<uniform> motion: Motion;
${TAA_VELOCITY_WGSL}
struct TemporalColor { @location(0) hdr:vec4f, @location(1) velocity:vec2f }
struct TemporalAO { @location(0) hdr:vec4f, @location(1) ambient:vec4f, @location(2) velocity:vec2f }
@fragment fn fsMotion(i:Surface,@builtin(front_facing) front:bool) -> TemporalColor {
  return TemporalColor(shade(i,front).hdr,computeMotionVector(i.current,i.previous));
}
@fragment fn fsMotionAO(i:Surface,@builtin(front_facing) front:bool) -> TemporalAO {
  let shaded = shade(i,front);
  return TemporalAO(shaded.hdr,shaded.ambient,computeMotionVector(i.current,i.previous));
}`
  };

  _jitterProjection(camera,projection) {
    const {ndcX,ndcY} = this.jitter, p = projection.elements;
    if (camera.isOrthographicCamera) { p[12] -= ndcX; p[13] -= ndcY; }
    else applyProjectionJitter(p,ndcX,ndcY,p);
  }

  _beginScene(camera,frame,projection) {
    this.beginFrame(camera,frame.subarray(0,16));
    this._jitterProjection(camera,projection);
    projection.multiply(camera.matrixWorldInverse).toArray(frame);
    this.taaMotionBuf ??= this.device.createBuffer({label:'taa-motion',size:128,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
    const matrices = this._matrices ??= new Float32Array(32);
    matrices.set(this.currViewProj); matrices.set(this.prevViewProj,16);
    this.device.queue.writeBuffer(this.taaMotionBuf,0,matrices);
    return this.taaMotionBuf;
  }

  constructor(device, opts = {}) {
    this.device = device;
    this.renderScale = opts.renderScale ?? 1;
    this.historyWeight = opts.historyWeight ?? 0.9;
    this.varianceGamma = opts.varianceGamma ?? 1.25;
    this.sharpen = opts.sharpen ?? 0.15;
    this.jitterPeriod = opts.jitterPeriod ?? 16;
    this.teleportThreshold = opts.teleportThreshold ?? 2;
    this.reversedDepth = opts.reversedDepth ?? false;
    this.disposed = false;
    this.needsReset = true;
    this.frameIndex = 0;
    this.jitter = { x: 0, y: 0, ndcX: 0, ndcY: 0 };
    this.currViewProj = new Float32Array(16);
    this.prevViewProj = new Float32Array(16);
    this._cameraPosition = new Vector3();
    this._lastPosition = new Vector3();
    this._hasPosition = false;
    this._models = new WeakMap();
    this._params = new Float32Array(16);
    this._releaseTargets();
  }

  init() {
    if (this.disposed) throw new Error('WebGpuTaaSystem is disposed');
    if (this._uniform) return;
    const d = this.device, visibility = GPUShaderStage.COMPUTE;
    this._layout = d.createBindGroupLayout({
      label: 'taa-resolve-layout',
      entries: [
        { binding: 0, visibility, buffer: { type: 'uniform' } },
        { binding: 1, visibility, texture: { sampleType: 'unfilterable-float' } },
        { binding: 2, visibility, texture: { sampleType: 'depth' } },
        { binding: 3, visibility, texture: { sampleType: 'unfilterable-float' } },
        { binding: 4, visibility, texture: { sampleType: 'float' } },
        { binding: 5, visibility, sampler: { type: 'filtering' } },
        { binding: 6, visibility, storageTexture: { format: 'rgba16float', access: 'write-only' } },
      ],
    });
    this._pipeline = d.createComputePipeline({
      label: 'taa-resolve',
      layout: d.createPipelineLayout({ bindGroupLayouts: [this._layout] }),
      compute: { module: d.createShaderModule({ label: 'taa-resolve-wgsl', code: TAA_RESOLVE_WGSL }), entryPoint: 'main' },
    });
    this._sampler = d.createSampler({
      label: 'taa-linear-clamp', minFilter: 'linear', magFilter: 'linear',
      addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge',
    });
    this._uniform = d.createBuffer({
      label: 'taa-params', size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
  }

  _releaseTargets() {
    this.velocityTex?.destroy();
    for (const texture of this.historyTex ?? []) texture.destroy();
    this.velocityTex = this.velocityView = null;
    this.historyTex = [];
    this.historyViews = [];
    this.historyIndex = 0;
    this._groups = [];
    this.renderWidth = this.renderHeight = this.outWidth = this.outHeight = 0;
    this.needsReset = true;
  }

  ensureTargets(outWidth, outHeight, renderScale = this.renderScale) {
    if (!Number.isFinite(renderScale) || renderScale <= 0 || !Number.isFinite(outWidth) || !Number.isFinite(outHeight)) {
      throw new RangeError('Expected finite TAA dimensions and a positive render scale');
    }
    this.init();
    outWidth = Math.max(1, Math.round(outWidth));
    outHeight = Math.max(1, Math.round(outHeight));
    const renderWidth = Math.max(1, Math.round(outWidth * renderScale));
    const renderHeight = Math.max(1, Math.round(outHeight * renderScale));
    this.renderScale = renderScale;
    if (this.outWidth === outWidth && this.outHeight === outHeight &&
        this.renderWidth === renderWidth && this.renderHeight === renderHeight) return false;

    this._releaseTargets();
    const T = GPUTextureUsage;
    try {
      this.velocityTex = this.device.createTexture({
        label: 'taa-velocity', format: 'rg16float', size: [renderWidth, renderHeight],
        usage: T.TEXTURE_BINDING | T.RENDER_ATTACHMENT,
      });
      this.velocityView = this.velocityTex.createView();
      for (let i = 0; i < 2; i++) {
        const texture = this.device.createTexture({
          label: `taa-history-${i}`, format: 'rgba16float', size: [outWidth, outHeight],
          usage: T.TEXTURE_BINDING | T.STORAGE_BINDING | T.COPY_SRC,
        });
        this.historyTex.push(texture);
        this.historyViews.push(texture.createView());
      }
    } catch (error) {
      this._releaseTargets();
      throw error;
    }
    this.outWidth = outWidth;
    this.outHeight = outHeight;
    this.renderWidth = renderWidth;
    this.renderHeight = renderHeight;
    return true;
  }

  beginFrame(camera, unjitteredViewProjElements) {
    if (!this.velocityView) throw new Error('Call ensureTargets before beginFrame');
    const pos = this._cameraPosition;
    if (camera?.getWorldPosition) camera.getWorldPosition(pos);
    else if (camera?.matrixWorld?.elements) pos.setFromMatrixPosition(camera.matrixWorld);
    else if (camera) pos.copy(camera.position);
    if (camera && this._hasPosition && pos.distanceToSquared(this._lastPosition) > this.teleportThreshold ** 2) {
      this.resetHistory();
    }
    this._hasPosition = !!camera;
    this._lastPosition.copy(pos);
    this.prevViewProj.set(this.frameIndex ? this.currViewProj : unjitteredViewProjElements);
    this.currViewProj.set(unjitteredViewProjElements);
    this.jitter = haltonJitter(this.frameIndex, this.renderWidth, this.renderHeight, this.jitterPeriod);
    this.frameIndex++;
    return this.jitter;
  }

  getPrevModel(object, currModel16) {
    let record = this._models.get(object);
    if (!record) {
      record = { frame: this.frameIndex, prev: new Float32Array(currModel16), curr: new Float32Array(16) };
      this._models.set(object, record);
    } else if (record.frame !== this.frameIndex) {
      // A newly visible object has no motion sample from the immediately preceding frame.
      record.prev.set(record.frame === this.frameIndex - 1 ? record.curr : currModel16);
      record.frame = this.frameIndex;
    }
    // Repeated draws in a frame must see the same previous transform.
    record.curr.set(currModel16);
    return record.prev;
  }

  // Record once per submission: the caller owns the encoder and submits it.
  resolve(encoder, colorView, depthView, opts = {}) {
    if (!this.velocityView) throw new Error('Call ensureTargets before resolve');
    const read = this.historyIndex, write = 1 - read;
    let cached = this._groups[read];
    if (!cached || cached.colorView !== colorView || cached.depthView !== depthView) {
      const group = this.device.createBindGroup({
        label: `taa-resolve-${read}`, layout: this._layout,
        entries: [
          { binding: 0, resource: { buffer: this._uniform } },
          { binding: 1, resource: colorView },
          { binding: 2, resource: depthView },
          { binding: 3, resource: this.velocityView },
          { binding: 4, resource: this.historyViews[read] },
          { binding: 5, resource: this._sampler },
          { binding: 6, resource: this.historyViews[write] },
        ],
      });
      this._groups[read] = cached = { colorView, depthView, group };
    }
    const { outWidth: width, outHeight: height } = this;
    this._params.set([
      this.renderWidth, this.renderHeight, width, height,
      1 / width, 1 / height, this.jitter.x, this.jitter.y,
      saturate(opts.historyWeight ?? this.historyWeight), Math.max(0, opts.varianceGamma ?? this.varianceGamma),
      saturate(opts.sharpen ?? this.sharpen), +(opts.reversedDepth ?? this.reversedDepth),
      +(this.needsReset || !!opts.reset),
    ]);
    this.device.queue.writeBuffer(this._uniform, 0, this._params);
    const pass = encoder.beginComputePass({ label: 'taa-resolve' });
    try {
      pass.setPipeline(this._pipeline);
      pass.setBindGroup(0, cached.group);
      pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8), 1);
    } finally {
      pass.end();
    }
    this.historyIndex = write;
    this.needsReset = false;
    return { view: this.historyViews[write], texture: this.historyTex[write], width, height };
  }

  resetHistory() { this.needsReset = true; }

  dispose() {
    if (this.disposed) return;
    this._releaseTargets();
    this._uniform?.destroy();
    this.taaMotionBuf?.destroy(); this.taaMotionBuf = null;
    this._uniform = this._pipeline = this._sampler = this._layout = null;
    this._models = new WeakMap();
    this.disposed = true;
  }
}
