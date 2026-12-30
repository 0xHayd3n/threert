// GPU Compute HDR PMREM Prefilter (GGX importance sampling across cube-face seams)
// and GPU Compute HDR 6-Face Solid-Angle Irradiance + Brightest-Tile Reduction.
// Eliminates LDR rgba8unorm clamping and CPU pixel-readback stalls on WebGPU probes.
import { WebGLRenderTarget, HalfFloatType, LinearFilter } from './render_resources.mjs';

export const PMREM_SAMPLES = 64;

// GGX importance-sampled PMREM filter in linear HDR (rgba16float -> rgba16float).
// Preserves the exact 6*SIZE x 3*SIZE 3-band strip layout consumed by 3-band reflection atlases.
export const GPU_PMREM_WGSL = `
struct PmremU {
  dims: vec4u, // faceSize, samples, 0, 0
}
@group(0) @binding(0) var<uniform> U: PmremU;
@group(0) @binding(1) var srcStrip: texture_2d<f32>;
@group(0) @binding(2) var dstAtlas: texture_storage_2d<rgba16float, write>;

fn faceBasis(face: u32) -> mat3x3f {
  // Forward, Right, Up matching standard Z-up cubemap strip order exactly
  switch face {
    case 0u: { return mat3x3f(vec3f( 1.0,  0.0,  0.0), vec3f( 0.0, -1.0, 0.0), vec3f(0.0, 0.0, 1.0)); }
    case 1u: { return mat3x3f(vec3f(-1.0,  0.0,  0.0), vec3f( 0.0,  1.0, 0.0), vec3f(0.0, 0.0, 1.0)); }
    case 2u: { return mat3x3f(vec3f( 0.0,  1.0,  0.0), vec3f( 1.0,  0.0, 0.0), vec3f(0.0, 0.0, 1.0)); }
    case 3u: { return mat3x3f(vec3f( 0.0, -1.0,  0.0), vec3f(-1.0,  0.0, 0.0), vec3f(0.0, 0.0, 1.0)); }
    case 4u: { return mat3x3f(vec3f( 0.0,  0.0,  1.0), vec3f(-1.0,  0.0, 0.0), vec3f(0.0, 1.0, 0.0)); }
    default: { return mat3x3f(vec3f( 0.0,  0.0, -1.0), vec3f( 1.0,  0.0, 0.0), vec3f(0.0, 1.0, 0.0)); }
  }
}

fn sampleCubeStrip(dir: vec3f, size: i32) -> vec3f {
  let a = abs(dir);
  var face = 5u;
  if (a.x >= a.y && a.x >= a.z) { face = select(1u, 0u, dir.x > 0.0); }
  else if (a.y >= a.z) { face = select(3u, 2u, dir.y > 0.0); }
  else { face = select(5u, 4u, dir.z > 0.0); }
  let b = faceBasis(face);
  let d = max(max(a.x, a.y), max(a.z, 1e-5));
  let u = dot(dir, b[1]) / d;
  let v = dot(dir, b[2]) / d;
  let ix = clamp(i32(floor((0.5 + 0.5 * u) * f32(size))), 0, size - 1);
  // Source strip rendered with WebGPU upright clip space: v=+1 is row 0 (top), v=-1 is row size-1.
  let iy = clamp(i32(floor((0.5 - 0.5 * v) * f32(size))), 0, size - 1);
  return max(textureLoad(srcStrip, vec2i(i32(face) * size + ix, iy), 0).rgb, vec3f(0.0));
}

fn radicalInverse(bitsIn: u32) -> f32 {
  var b = (bitsIn << 16u) | (bitsIn >> 16u);
  b = ((b & 0x55555555u) << 1u) | ((b & 0xAAAAAAAAu) >> 1u);
  b = ((b & 0x33333333u) << 2u) | ((b & 0xCCCCCCCCu) >> 2u);
  b = ((b & 0x0F0F0F0Fu) << 4u) | ((b & 0xF0F0F0F0u) >> 4u);
  b = ((b & 0x00FF00FFu) << 8u) | ((b & 0xFF00FF00u) >> 8u);
  return f32(b) * 2.3283064365386963e-10;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let size = U.dims.x;
  let totalW = size * 6u;
  let totalH = size * 3u;
  if (gid.x >= totalW || gid.y >= totalH) { return; }

  let face = gid.x / size;
  let lx = gid.x % size;
  let band = gid.y / size;
  let ly = gid.y % size;

  if (band == 0u) {
    let px = textureLoad(srcStrip, vec2i(i32(gid.x), i32(ly)), 0);
    textureStore(dstAtlas, vec2i(gid.xy), vec4f(max(px.rgb, vec3f(0.0)), 1.0));
    return;
  }

  // Reconstruct normal for texel (lx, ly) with WebGPU top-down row order matching band 0.
  let b = faceBasis(face);
  let u = (2.0 * f32(lx) + 1.0) / f32(size) - 1.0;
  let v = 1.0 - (2.0 * f32(ly) + 1.0) / f32(size);
  let N = normalize(b[0] + b[1] * u + b[2] * v);
  let up = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), abs(N.z) < 0.999);
  let T = normalize(cross(up, N));
  let B = cross(N, T);

  let rough = select(0.62, 0.26, band == 1u);
  let a2 = rough * rough * rough * rough;
  let sampleCount = max(16u, U.dims.y);
  var sum = vec3f(0.0);
  var weightSum = 0.0;
  for (var i = 0u; i < sampleCount; i++) {
    let xi1 = (f32(i) + 0.5) / f32(sampleCount);
    let xi2 = radicalInverse(i);
    let phi = 6.2831853 * xi1;
    let cosTheta = sqrt(max(0.0, (1.0 - xi2) / max(1e-5, 1.0 + (a2 - 1.0) * xi2)));
    let sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    let H = normalize(T * (cos(phi) * sinTheta) + B * (sin(phi) * sinTheta) + N * cosTheta);
    let L = normalize(2.0 * dot(N, H) * H - N);
    let nl = max(dot(N, L), 0.0);
    if (nl > 0.0) {
      sum += sampleCubeStrip(L, i32(size)) * nl;
      weightSum += nl;
    }
  }
  let outRgb = sum / max(weightSum, 1e-4);
  textureStore(dstAtlas, vec2i(gid.xy), vec4f(min(outRgb, vec3f(64.0)), 1.0));
}
`;

// GPU Compute 6-Face Solid-Angle HDR Irradiance + Brightest-Tile Reduction.
// Reduces a 6*SIZE x SIZE rgba16float cube strip directly into 24 floats (96 bytes),
// avoiding full-image CPU readbacks while retaining true HDR radiance (> 1.0).
export const GPU_IRRADIANCE_WGSL = `
struct IrradU {
  dims: vec4u, // faceSize, tileSize, 0, 0
}
@group(0) @binding(0) var<uniform> U: IrradU;
@group(0) @binding(1) var srcStrip: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> outFaces: array<f32, 24>;

fn faceDir(face: u32, u: f32, v: f32) -> vec3f {
  switch face {
    case 0u: { return normalize(vec3f( 1.0, -u,  v)); }
    case 1u: { return normalize(vec3f(-1.0,  u,  v)); }
    case 2u: { return normalize(vec3f(  u,  1.0, v)); }
    case 3u: { return normalize(vec3f( -u, -1.0, v)); }
    case 4u: { return normalize(vec3f( -u,   v,  1.0)); }
    default: { return normalize(vec3f(  u,   v, -1.0)); }
  }
}

@compute @workgroup_size(1)
fn main() {
  let size = i32(U.dims.x);
  let tile = max(1, i32(U.dims.y));
  var brightest = 0.0;
  var bestDir = vec3f(0.0, 0.0, 1.0);
  var bestRgb = vec3f(0.0);

  for (var f = 0u; f < 6u; f++) {
    var acc = vec3f(0.0);
    var wSum = 0.0;
    for (var y = 0; y < size; y++) {
      let t = 1.0 - (f32(y) + 0.5) * 2.0 / f32(size);
      for (var x = 0; x < size; x++) {
        let s = (f32(x) + 0.5) * 2.0 / f32(size) - 1.0;
        let w = pow(1.0 + s * s + t * t, -1.5);
        let c = max(textureLoad(srcStrip, vec2i(i32(f) * size + x, y), 0).rgb, vec3f(0.0));
        acc += c * w;
        wSum += w;
      }
    }
    let avg = acc / max(wSum, 1e-5);
    outFaces[f * 3u + 0u] = avg.r;
    outFaces[f * 3u + 1u] = avg.g;
    outFaces[f * 3u + 2u] = avg.b;

    for (var ty = 0; ty + tile <= size; ty += tile) {
      for (var tx = 0; tx + tile <= size; tx += tile) {
        var rgb = vec3f(0.0);
        for (var j = ty; j < ty + tile; j++) {
          for (var i = tx; i < tx + tile; i++) {
            rgb += max(textureLoad(srcStrip, vec2i(i32(f) * size + i, j), 0).rgb, vec3f(0.0));
          }
        }
        rgb /= f32(tile * tile);
        let lum = dot(rgb, vec3f(0.2126, 0.7152, 0.0722));
        if (lum > brightest) {
          brightest = lum;
          let u = (2.0 * f32(tx) + f32(tile)) / f32(size) - 1.0;
          let v = 1.0 - (2.0 * f32(ty) + f32(tile)) / f32(size);
          bestDir = faceDir(f, u, v);
          bestRgb = rgb;
        }
      }
    }
  }

  var mean = vec3f(0.0);
  for (var f = 0u; f < 6u; f++) {
    mean += vec3f(outFaces[f * 3u], outFaces[f * 3u + 1u], outFaces[f * 3u + 2u]) / 6.0;
  }
  let peak = max(bestRgb - mean, vec3f(0.0));
  outFaces[18] = bestDir.x;
  outFaces[19] = bestDir.y;
  outFaces[20] = bestDir.z;
  outFaces[21] = peak.r;
  outFaces[22] = peak.g;
  outFaces[23] = peak.b;
}
`;

function probeBackend(renderer) {
  return renderer?.impl ?? renderer?._backend ?? (typeof renderer?.backend === 'object' ? renderer.backend : renderer);
}

function probeSource(device, renderer, srcTarget, size) {
  if (!Number.isSafeInteger(size) || size < 1) throw new RangeError('Expected a positive HDR face size');
  const backend = probeBackend(renderer);
  const owner = backend?.device ?? (backend?.createTexture ? backend : null);
  const targets = backend?.targets;
  if (backend?.isDisposed || backend?.isContextLost || (owner && owner !== device)) {
    throw new Error('HDR probe requires the same live WebGPU device as the renderer');
  }
  if (!srcTarget || srcTarget.isDisposed) throw new Error('Missing or disposed WebGPU HDR source');
  // A raw device can consume a native texture, but cannot resolve a renderer's
  // logical target. Never allocate a second, empty copy of a captured strip.
  const raw = srcTarget.colors?.[0]?.texture ?? srcTarget.texture?.gpuTexture ?? srcTarget.gpuTexture ?? srcTarget.texture ?? srcTarget;
  const texture = raw.createView ? raw : targets?.target?.(srcTarget, 0, 0)?.colors?.[0]?.texture;
  if (typeof texture?.createView !== 'function' || (!targets?.target && !owner)) {
    throw new Error('HDR probe requires an initialized WebGPU renderer or a GPUDevice and source GPUTexture');
  }
  return { targets, srcView: texture.createView({ dimension: '2d', mipLevelCount: 1, arrayLayerCount: 1 }) };
}

export class GpuHdrProbeSystem {
  constructor(device) {
    const backend = probeBackend(device);
    this.device = backend?.device ?? backend;
    this.enabled = false;
    this.disposed = false;
    this.init();
  }

  init() {
    const d = this.device;
    if (!d?.createComputePipeline) return;
    try {
      const B = GPUBufferUsage, C = GPUShaderStage.COMPUTE;
      this.pmremUniform = d.createBuffer({ label: 'gpu-pmrem-u', size: 16, usage: B.UNIFORM | B.COPY_DST });
      this.irradUniform = d.createBuffer({ label: 'gpu-irrad-u', size: 16, usage: B.UNIFORM | B.COPY_DST });
      this.irradOut = d.createBuffer({ label: 'gpu-irrad-out', size: 96, usage: B.STORAGE | B.COPY_SRC });

      this.pmremBGL = d.createBindGroupLayout({
        label: 'gpu-pmrem-bgl',
        entries: [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          { binding: 1, visibility: C, texture: { sampleType: 'float' } },
          { binding: 2, visibility: C, storageTexture: { access: 'write-only', format: 'rgba16float' } }
        ]
      });
      this.pmremPipe = d.createComputePipeline({
        label: 'gpu-pmrem-pipe',
        layout: d.createPipelineLayout({ label: 'gpu-pmrem-pl', bindGroupLayouts: [this.pmremBGL] }),
        compute: { module: d.createShaderModule({ label: 'gpu-pmrem-wgsl', code: GPU_PMREM_WGSL }), entryPoint: 'main' }
      });

      this.irradBGL = d.createBindGroupLayout({
        label: 'gpu-irrad-bgl',
        entries: [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          { binding: 1, visibility: C, texture: { sampleType: 'float' } },
          { binding: 2, visibility: C, buffer: { type: 'storage' } }
        ]
      });
      this.irradPipe = d.createComputePipeline({
        label: 'gpu-irrad-pipe',
        layout: d.createPipelineLayout({ label: 'gpu-irrad-pl', bindGroupLayouts: [this.irradBGL] }),
        compute: { module: d.createShaderModule({ label: 'gpu-irrad-wgsl', code: GPU_IRRADIANCE_WGSL }), entryPoint: 'main' }
      });

      this.u32 = new Uint32Array(4);
      this.enabled = true;
    } catch {
      this.dispose();
    }
  }

  // Filter a captured 6*size x size HDR RenderTarget directly on the GPU into a
  // 6*size x 3*size rgba16float RenderTarget texture (zero CPU pixel readback!).
  filterHdrAtlas(renderer, srcTarget, size, samples = PMREM_SAMPLES) {
    if (!this.enabled || this.disposed) return null;
    const d = this.device;
    const atlasW = size * 6, atlasH = size * 3;
    if (!Number.isInteger(samples) || samples < 1 || samples > 0xffffffff) throw new RangeError('Invalid HDR sample count');
    const { targets, srcView } = probeSource(d, renderer, srcTarget, size);
    const outTarget = new WebGLRenderTarget(atlasW, atlasH, {
      depthBuffer: false, generateMipmaps: false, format: 'rgba16float',
      type: HalfFloatType, minFilter: LinearFilter, magFilter: LinearFilter
    });
    let scratch;
    try {
      // Resolving through the backend also registers the sampled view for later draws.
      const dst = targets?.target?.(outTarget, 0, 0)?.colors?.[0]?.texture;
      if (targets && !dst) throw new Error('WebGPU HDR target has no color attachment');
      scratch = d.createTexture({
        label: 'gpu-pmrem-scratch', size: [atlasW, atlasH, 1], format: 'rgba16float',
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC | (dst ? 0 : GPUTextureUsage.TEXTURE_BINDING)
      });
      this.u32[0] = size; this.u32[1] = samples; this.u32[2] = 0; this.u32[3] = 0;
      d.queue.writeBuffer(this.pmremUniform, 0, this.u32);
      const bg = d.createBindGroup({
        layout: this.pmremBGL,
        entries: [
          { binding: 0, resource: { buffer: this.pmremUniform } },
          { binding: 1, resource: srcView },
          { binding: 2, resource: scratch.createView() }
        ]
      });
      const enc = d.createCommandEncoder({ label: 'gpu-pmrem-enc' });
      const pass = enc.beginComputePass({ label: 'gpu-pmrem-filter' });
      pass.setPipeline(this.pmremPipe);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(atlasW / 8), Math.ceil(atlasH / 8));
      pass.end();
      if (dst) enc.copyTextureToTexture({ texture: scratch }, { texture: dst }, [atlasW, atlasH, 1]);
      d.queue.submit([enc.finish()]);
      if (!dst) {
        // With a raw device there is no renderer cache. Transfer ownership to the result.
        const texture = outTarget.texture.gpuTexture = scratch;
        outTarget.texture.onDispose(d, () => texture.destroy());
        scratch = null;
      }
      return outTarget;
    } catch (error) {
      outTarget.dispose();
      throw error;
    } finally { scratch?.destroy(); }
  }

  // Compute 24-float linear HDR irradiance + brightest-tile probe directly on the GPU
  // and read back only 96 bytes instead of full-resolution pixels.
  async measureHdrFaces(renderer, srcTarget, size) {
    if (!this.enabled || this.disposed) return null;
    const d = this.device;
    const { srcView } = probeSource(d, renderer, srcTarget, size);
    this.u32[0] = size; this.u32[1] = Math.max(1, Math.floor(size / 4)); this.u32[2] = 0; this.u32[3] = 0;
    d.queue.writeBuffer(this.irradUniform, 0, this.u32);
    const bg = d.createBindGroup({
      layout: this.irradBGL,
      entries: [
        { binding: 0, resource: { buffer: this.irradUniform } },
        { binding: 1, resource: srcView },
        { binding: 2, resource: { buffer: this.irradOut } }
      ]
    });
    const readback = d.createBuffer({ label: 'gpu-irrad-read', size: 96, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    try {
      const enc = d.createCommandEncoder({ label: 'gpu-irrad-enc' });
      const pass = enc.beginComputePass({ label: 'gpu-irrad-reduce' });
      pass.setPipeline(this.irradPipe);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(1);
      pass.end();
      enc.copyBufferToBuffer(this.irradOut, 0, readback, 0, 96);
      d.queue.submit([enc.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const out = new Float32Array(readback.getMappedRange()).slice();
      readback.unmap();
      return out;
    } finally {
      readback.destroy();
    }
  }

  dispose() {
    this.disposed = true;
    this.enabled = false;
    this.pmremUniform?.destroy();
    this.irradUniform?.destroy();
    this.irradOut?.destroy();
    this.pmremUniform = this.irradUniform = this.irradOut = null;
    this.pmremBGL = this.pmremPipe = this.irradBGL = this.irradPipe = null;
  }
}
