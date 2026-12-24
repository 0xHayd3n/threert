// Single-Pass / Two-Phase Hierarchical-Z (Hi-Z) Depth Pyramid & O(1) Occlusion Culling (WebGPU).
// Replaces the scalar 24x24x4 depth loop and eliminates mid-pass render-pass splits on steady frames
// by building a conservative max-Z r32float mip pyramid from scene depth and testing any object
// footprint (2px to 1000px+) in exactly 4 textureLoad taps at its matching mip level.
import { Matrix4, Vector3 } from './threejs_shim.mjs';

export const HIZ_MAX_WIDTH = 512;
export const HIZ_MAX_HEIGHT = 256;

export function computeHiZMipDims(srcW, srcH) {
  const floorPow2 = n => {
    let p = 1;
    while ((p << 1) <= n) p <<= 1;
    return p;
  };
  const width = Math.max(1, Math.min(HIZ_MAX_WIDTH, floorPow2(Math.max(1, srcW | 0))));
  const height = Math.max(1, Math.min(HIZ_MAX_HEIGHT, floorPow2(Math.max(1, srcH | 0))));
  const mipCount = 1 + Math.floor(Math.log2(Math.max(width, height)));
  return { width, height, mipCount };
}

export function hizMip0WGSL(samples) {
  const depthType = samples > 1 ? 'texture_depth_multisampled_2d' : 'texture_depth_2d';
  const loadSample = samples > 1
    ? `for (var s = 0; s < ${samples}; s++) { maxZ = max(maxZ, textureLoad(srcDepth, vec2i(i32(sx), i32(sy)), s)); }`
    : `maxZ = max(maxZ, textureLoad(srcDepth, vec2i(i32(sx), i32(sy)), 0));`;
  return `
struct Mip0U {
  dims: vec4u, // srcW, srcH, dstW, dstH
}
@group(0) @binding(0) var<uniform> U: Mip0U;
@group(0) @binding(1) var srcDepth: ${depthType};
@group(0) @binding(2) var dstMip: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= U.dims.z || gid.y >= U.dims.w) { return; }
  let x0 = (gid.x * U.dims.x) / U.dims.z;
  let y0 = (gid.y * U.dims.y) / U.dims.w;
  let x1 = min(U.dims.x, max(x0 + 1u, ((gid.x + 1u) * U.dims.x + U.dims.z - 1u) / U.dims.z));
  let y1 = min(U.dims.y, max(y0 + 1u, ((gid.y + 1u) * U.dims.y + U.dims.w - 1u) / U.dims.w));
  var maxZ = 0.0;
  for (var sy = y0; sy < y1; sy++) {
    for (var sx = x0; sx < x1; sx++) {
      ${loadSample}
    }
  }
  textureStore(dstMip, vec2i(gid.xy), vec4f(maxZ, 0.0, 0.0, 0.0));
}`;
}

export function hizMip0QuadWGSL(samples) {
  const depthType = samples > 1 ? 'texture_depth_multisampled_2d' : 'texture_depth_2d';
  const loadDepth = samples > 1
    ? `let z = max(max(textureLoad(srcDepth, p, 0), textureLoad(srcDepth, p, 1)), max(textureLoad(srcDepth, p, 2), textureLoad(srcDepth, p, 3)));`
    : `let z = textureLoad(srcDepth, p, 0);`;
  return `
struct Mip0U {
  dims: vec4u, // srcW, srcH, dstW, dstH
}
@group(0) @binding(0) var<uniform> U: Mip0U;
@group(0) @binding(1) var srcDepth: ${depthType};
@group(0) @binding(2) var dstMip0: texture_storage_2d<r32float, write>;
@group(0) @binding(3) var dstMip1: texture_storage_2d<r32float, write>;
@group(0) @binding(4) var dstMip2: texture_storage_2d<r32float, write>;
@group(0) @binding(5) var dstMip3: texture_storage_2d<r32float, write>;

var<workgroup> tileU: array<atomic<u32>, 64>;
var<workgroup> sm0: array<f32, 64>;
var<workgroup> sm1: array<f32, 16>;
var<workgroup> sm2: array<f32, 4>;

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let lidx = lid.y * 16u + lid.x;
  if (lidx < 64u) { atomicStore(&tileU[lidx], 0u); }
  workgroupBarrier();

  let gx0 = wid.x * 8u;
  let gy0 = wid.y * 8u;
  let srcW = U.dims.x;
  let srcH = U.dims.y;
  let dstW = U.dims.z;
  let dstH = U.dims.w;
  let tx0 = (gx0 * srcW) / dstW;
  let ty0 = (gy0 * srcH) / dstH;
  let tx1 = min(srcW, ((gx0 + 8u) * srcW + dstW - 1u) / dstW);
  let ty1 = min(srcH, ((gy0 + 8u) * srcH + dstH - 1u) / dstH);

  for (var sy = ty0 + lid.y; sy < ty1; sy += 16u) {
    let dyLo = max(gy0, (sy * dstH) / srcH);
    let dyHi = min(gy0 + 7u, ((sy + 1u) * dstH - 1u) / srcH);
    for (var sx = tx0 + lid.x; sx < tx1; sx += 16u) {
      let p = vec2i(i32(sx), i32(sy));
      ${loadDepth}
      let zu = bitcast<u32>(max(z, 0.0));
      let dxLo = max(gx0, (sx * dstW) / srcW);
      let dxHi = min(gx0 + 7u, ((sx + 1u) * dstW - 1u) / srcW);
      for (var dy = dyLo; dy <= dyHi; dy++) {
        let row = (dy - gy0) * 8u;
        for (var dx = dxLo; dx <= dxHi; dx++) {
          atomicMax(&tileU[row + (dx - gx0)], zu);
        }
      }
    }
  }
  workgroupBarrier();

  if (lidx < 64u) {
    let lx = lidx & 7u;
    let ly = lidx >> 3u;
    let v = bitcast<f32>(atomicLoad(&tileU[lidx]));
    sm0[lidx] = v;
    textureStore(dstMip0, vec2i(i32(gx0 + lx), i32(gy0 + ly)), vec4f(v, 0.0, 0.0, 0.0));
  }
  workgroupBarrier();

  if (lidx < 16u) {
    let lx = lidx & 3u;
    let ly = lidx >> 2u;
    let r0 = (ly * 2u) * 8u + lx * 2u;
    let v = max(max(sm0[r0], sm0[r0 + 1u]), max(sm0[r0 + 8u], sm0[r0 + 9u]));
    sm1[lidx] = v;
    textureStore(dstMip1, vec2i(i32(wid.x * 4u + lx), i32(wid.y * 4u + ly)), vec4f(v, 0.0, 0.0, 0.0));
  }
  workgroupBarrier();

  if (lidx < 4u) {
    let lx = lidx & 1u;
    let ly = lidx >> 1u;
    let r0 = (ly * 2u) * 4u + lx * 2u;
    let v = max(max(sm1[r0], sm1[r0 + 1u]), max(sm1[r0 + 4u], sm1[r0 + 5u]));
    sm2[lidx] = v;
    textureStore(dstMip2, vec2i(i32(wid.x * 2u + lx), i32(wid.y * 2u + ly)), vec4f(v, 0.0, 0.0, 0.0));
  }
  workgroupBarrier();

  if (lidx == 0u) {
    let v = max(max(sm2[0], sm2[1]), max(sm2[2], sm2[3]));
    textureStore(dstMip3, vec2i(i32(wid.x), i32(wid.y)), vec4f(v, 0.0, 0.0, 0.0));
  }
}`;
}

export const HIZ_REDUCE4_WGSL = `
@group(0) @binding(0) var srcMip: texture_2d<f32>;
@group(0) @binding(1) var dstMip0: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var dstMip1: texture_storage_2d<r32float, write>;
@group(0) @binding(3) var dstMip2: texture_storage_2d<r32float, write>;
@group(0) @binding(4) var dstMip3: texture_storage_2d<r32float, write>;

var<workgroup> sm0: array<f32, 64>;
var<workgroup> sm1: array<f32, 16>;
var<workgroup> sm2: array<f32, 4>;

@compute @workgroup_size(8, 8)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let lidx = lid.y * 8u + lid.x;
  let gx = wid.x * 8u + lid.x;
  let gy = wid.y * 8u + lid.y;
  let base = vec2i(i32(gx * 2u), i32(gy * 2u));
  let z00 = textureLoad(srcMip, base, 0).r;
  let z10 = textureLoad(srcMip, base + vec2i(1, 0), 0).r;
  let z01 = textureLoad(srcMip, base + vec2i(0, 1), 0).r;
  let z11 = textureLoad(srcMip, base + vec2i(1, 1), 0).r;
  let v0 = max(max(z00, z10), max(z01, z11));
  sm0[lidx] = v0;
  textureStore(dstMip0, vec2i(i32(gx), i32(gy)), vec4f(v0, 0.0, 0.0, 0.0));
  workgroupBarrier();

  if (lidx < 16u) {
    let lx = lidx & 3u;
    let ly = lidx >> 2u;
    let r0 = (ly * 2u) * 8u + lx * 2u;
    let v1 = max(max(sm0[r0], sm0[r0 + 1u]), max(sm0[r0 + 8u], sm0[r0 + 9u]));
    sm1[lidx] = v1;
    textureStore(dstMip1, vec2i(i32(wid.x * 4u + lx), i32(wid.y * 4u + ly)), vec4f(v1, 0.0, 0.0, 0.0));
  }
  workgroupBarrier();

  if (lidx < 4u) {
    let lx = lidx & 1u;
    let ly = lidx >> 1u;
    let r0 = (ly * 2u) * 4u + lx * 2u;
    let v2 = max(max(sm1[r0], sm1[r0 + 1u]), max(sm1[r0 + 4u], sm1[r0 + 5u]));
    sm2[lidx] = v2;
    textureStore(dstMip2, vec2i(i32(wid.x * 2u + lx), i32(wid.y * 2u + ly)), vec4f(v2, 0.0, 0.0, 0.0));
  }
  workgroupBarrier();

  if (lidx == 0u) {
    let v3 = max(max(sm2[0], sm2[1]), max(sm2[2], sm2[3]));
    textureStore(dstMip3, vec2i(i32(wid.x), i32(wid.y)), vec4f(v3, 0.0, 0.0, 0.0));
  }
}`;

export const HIZ_REDUCE_WGSL = `
struct ReduceU {
  dims: vec4u, // srcW, srcH, dstW, dstH
}
@group(0) @binding(0) var<uniform> U: ReduceU;
@group(0) @binding(1) var srcMip: texture_2d<f32>;
@group(0) @binding(2) var dstMip: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= U.dims.z || gid.y >= U.dims.w) { return; }
  let srcMax = vec2i(i32(U.dims.x) - 1, i32(U.dims.y) - 1);
  let base = vec2i(gid.xy * 2u);
  let z00 = textureLoad(srcMip, min(base, srcMax), 0).r;
  let z10 = textureLoad(srcMip, min(base + vec2i(1, 0), srcMax), 0).r;
  let z01 = textureLoad(srcMip, min(base + vec2i(0, 1), srcMax), 0).r;
  let z11 = textureLoad(srcMip, min(base + vec2i(1, 1), srcMax), 0).r;
  var maxZ = max(max(z00, z10), max(z01, z11));
  if ((U.dims.x & 1u) == 1u && gid.x + 1u == U.dims.z) {
    maxZ = max(maxZ, max(
      textureLoad(srcMip, min(base + vec2i(2, 0), srcMax), 0).r,
      textureLoad(srcMip, min(base + vec2i(2, 1), srcMax), 0).r
    ));
  }
  if ((U.dims.y & 1u) == 1u && gid.y + 1u == U.dims.w) {
    maxZ = max(maxZ, max(
      textureLoad(srcMip, min(base + vec2i(0, 2), srcMax), 0).r,
      textureLoad(srcMip, min(base + vec2i(1, 2), srcMax), 0).r
    ));
  }
  textureStore(dstMip, vec2i(gid.xy), vec4f(maxZ, 0.0, 0.0, 0.0));
}`;

export const HIZ_CULL_WGSL = `
struct HiZCullU {
  vp: mat4x4f,
  params: vec4f, // hizW, hizH, maxMip, count
  extra: vec4f,  // depthBias, occlFlag, padPx, 0
}
struct Bounds {
  sphere: vec4f,
  info: vec4f,
}
@group(0) @binding(0) var<uniform> U: HiZCullU;
@group(0) @binding(1) var<storage, read> bounds: array<Bounds>;
@group(0) @binding(2) var<storage, read_write> draws: array<u32>;
@group(0) @binding(3) var hizTex: texture_2d<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let slot = id.x;
  let count = u32(U.params.w);
  let occlFlag = u32(U.extra.y);
  let n = slot * 5u + 1u;
  if (slot >= count || draws[n] == 0u || (u32(bounds[slot].info.w) & occlFlag) == 0u) { return; }
  let b = bounds[slot].sphere;
  if (b.w <= 0.0) { return; }

  var lo = vec3f(1.0);
  var hi = vec2f(-1.0);
  for (var i = 0u; i < 8u; i++) {
    let corner = vec3f(vec3u(i, i >> 1u, i >> 2u) & vec3u(1u)) * 2.0 - 1.0;
    let p = U.vp * vec4f(b.xyz + corner * b.w, 1.0);
    if (p.w <= 0.0 || p.z <= -p.w) { return; }
    let ndc = vec3f(p.x, -p.y, p.z) / p.w;
    lo = min(lo, ndc);
    hi = max(hi, ndc.xy);
  }
  if (any(lo.xy >= vec2f(1.0)) || any(hi.xy <= vec2f(-1.0))) { return; }

  let hizSize = U.params.xy;
  let pad = U.extra.z;
  let loPx = clamp(floor((lo.xy * 0.5 + 0.5) * hizSize) - pad, vec2f(0.0), hizSize - 1.0);
  let hiPx = clamp(ceil((hi.xy * 0.5 + 0.5) * hizSize) + pad, vec2f(0.0), hizSize - 1.0);
  let span = max(hiPx.x - loPx.x, hiPx.y - loPx.y);
  let maxMip = i32(U.params.z);
  // Select the tightest mip where the projected box spans <= 4x4 texels (O(1), max 16 taps),
  // preventing coarse-mip texels from spilling outside occluders into background sky depth.
  let mip = clamp(i32(ceil(log2(max(span * 0.34, 1.0)))), 0, maxMip);
  let mipDim = vec2i(textureDimensions(hizTex, mip));
  let p0 = clamp(vec2i(loPx) >> vec2u(u32(mip)), vec2i(0), mipDim - 1);
  let p1 = clamp(vec2i(hiPx) >> vec2u(u32(mip)), vec2i(0), mipDim - 1);

  var maxOcclZ = 0.0;
  for (var y = p0.y; y <= p1.y; y++) {
    for (var x = p0.x; x <= p1.x; x++) {
      maxOcclZ = max(maxOcclZ, textureLoad(hizTex, vec2i(x, y), mip).r);
    }
  }

  let objMinZ = lo.z * 0.5 + 0.5;
  if (objMinZ > maxOcclZ + U.extra.x) {
    draws[n] = 0u;
  }
}`;

const _curDir = new Vector3();

export class HiZOcclusionSystem {
  constructor(device) {
    this.device = device;
    this.enabled = false;
    this.disposed = false;
    this.valid = false;
    this.width = 0;
    this.height = 0;
    this.mipCount = 0;
    this.srcW = 0;
    this.srcH = 0;
    this.srcSamples = 0;
    this.hizTex = null;
    this.fullView = null;
    this.mipViews = [];
    this.reduceBGs = [];
    this.reduce4Plans = [];
    this.mip0Pipes = new Map();
    this.mip0BGLs = new Map();
    this.mip0QuadPipes = new Map();
    this.mip0QuadBGLs = new Map();
    this.mip0Group = null;
    this.mip0QuadGroup = null;
    this.cullGroup = null;
    this.prevVp = new Matrix4();
    this.prevPos = new Vector3();
    this.prevDir = new Vector3();
    this._vp = new Matrix4();
    this._cullData = new Float32Array(24);
    this._dimsU32 = new Uint32Array(4);
    this.init();
  }

  init() {
    const d = this.device;
    if (!d?.createComputePipeline) return;
    try {
      const C = GPUShaderStage.COMPUTE;
      this.reduceBGL = d.createBindGroupLayout({
        label: 'hiz-reduce-bgl',
        entries: [
          { binding: 0, visibility: C, buffer: { type: 'uniform', hasDynamicOffset: true } },
          { binding: 1, visibility: C, texture: { sampleType: 'unfilterable-float' } },
          { binding: 2, visibility: C, storageTexture: { access: 'write-only', format: 'r32float' } }
        ]
      });
      this.reducePipe = d.createComputePipeline({
        label: 'hiz-reduce-pipe',
        layout: d.createPipelineLayout({ label: 'hiz-reduce-pl', bindGroupLayouts: [this.reduceBGL] }),
        compute: { module: d.createShaderModule({ label: 'hiz-reduce-wgsl', code: HIZ_REDUCE_WGSL }), entryPoint: 'main' }
      });

      this.reduce4BGL = d.createBindGroupLayout({
        label: 'hiz-reduce4-bgl',
        entries: [
          { binding: 0, visibility: C, texture: { sampleType: 'unfilterable-float' } },
          { binding: 1, visibility: C, storageTexture: { access: 'write-only', format: 'r32float' } },
          { binding: 2, visibility: C, storageTexture: { access: 'write-only', format: 'r32float' } },
          { binding: 3, visibility: C, storageTexture: { access: 'write-only', format: 'r32float' } },
          { binding: 4, visibility: C, storageTexture: { access: 'write-only', format: 'r32float' } }
        ]
      });
      this.reduce4Pipe = d.createComputePipeline({
        label: 'hiz-reduce4-pipe',
        layout: d.createPipelineLayout({ label: 'hiz-reduce4-pl', bindGroupLayouts: [this.reduce4BGL] }),
        compute: { module: d.createShaderModule({ label: 'hiz-reduce4-wgsl', code: HIZ_REDUCE4_WGSL }), entryPoint: 'main' }
      });

      this.cullBGL = d.createBindGroupLayout({
        label: 'hiz-cull-bgl',
        entries: [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: C, buffer: { type: 'storage' } },
          { binding: 3, visibility: C, texture: { sampleType: 'unfilterable-float' } }
        ]
      });
      this.cullPipe = d.createComputePipeline({
        label: 'hiz-cull-pipe',
        layout: d.createPipelineLayout({ label: 'hiz-cull-pl', bindGroupLayouts: [this.cullBGL] }),
        compute: { module: d.createShaderModule({ label: 'hiz-cull-wgsl', code: HIZ_CULL_WGSL }), entryPoint: 'main' }
      });

      this.mip0UniformBuf = d.createBuffer({
        label: 'hiz-mip0-uniform',
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
      });
      // Up to 12 mip reduction steps * 256-byte dynamic alignment = 3072 bytes
      this.reduceUniformBuf = d.createBuffer({
        label: 'hiz-reduce-uniforms',
        size: 12 * 256,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
      });
      this.reduceUniformScratch = new Uint32Array(12 * 64);
      this.cullUniformBuf = d.createBuffer({
        label: 'hiz-cull-uniform',
        size: 96,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
      });
      this.enabled = true;
    } catch {
      this.dispose();
    }
  }

  ensurePyramid(srcW, srcH) {
    const { width, height, mipCount } = computeHiZMipDims(srcW, srcH);
    if (this.hizTex && this.width === width && this.height === height && this.mipCount === mipCount) return;
    this.hizTex?.destroy();
    this.width = width;
    this.height = height;
    this.mipCount = mipCount;
    this.valid = false;
    this.mip0Group = null;
    this.mip0QuadGroup = null;
    this.cullGroup = null;
    this.hizTex = this.device.createTexture({
      label: 'hiz-depth-pyramid',
      size: [width, height],
      format: 'r32float',
      mipLevelCount: mipCount,
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING
    });
    this.fullView = this.hizTex.createView({ baseMipLevel: 0, mipLevelCount: mipCount });
    this.mipViews = Array.from({ length: mipCount }, (_, m) =>
      this.hizTex.createView({ baseMipLevel: m, mipLevelCount: 1 })
    );
    this.reduceBGs = [];
    for (let m = 1; m < mipCount; m++) {
      this.reduceBGs.push(
        this.device.createBindGroup({
          layout: this.reduceBGL,
          entries: [
            { binding: 0, resource: { buffer: this.reduceUniformBuf, size: 16 } },
            { binding: 1, resource: this.mipViews[m - 1] },
            { binding: 2, resource: this.mipViews[m] }
          ]
        })
      );
    }
    this.useQuadMip0 = width >= 8 && height >= 8 && mipCount >= 4;
    this.reduce4Plans = [];
    let curM = this.useQuadMip0 ? 3 : 0;
    let cw = Math.max(1, width >> curM), ch = Math.max(1, height >> curM);
    while (curM + 4 < mipCount && cw >= 16 && ch >= 16) {
      this.reduce4Plans.push({
        bg: this.device.createBindGroup({
          layout: this.reduce4BGL,
          entries: [
            { binding: 0, resource: this.mipViews[curM] },
            { binding: 1, resource: this.mipViews[curM + 1] },
            { binding: 2, resource: this.mipViews[curM + 2] },
            { binding: 3, resource: this.mipViews[curM + 3] },
            { binding: 4, resource: this.mipViews[curM + 4] }
          ]
        }),
        gx: cw >> 4,
        gy: ch >> 4
      });
      curM += 4;
      cw = Math.max(1, cw >> 4);
      ch = Math.max(1, ch >> 4);
    }
    this.tailStartMip = curM;
  }

  getMip0QuadPipeline(samples) {
    const key = samples > 1 ? 4 : 1;
    let pipe = this.mip0QuadPipes.get(key);
    if (!pipe) {
      const d = this.device, C = GPUShaderStage.COMPUTE;
      const bgl = d.createBindGroupLayout({
        label: `hiz-mip0-quad-bgl-${key}`,
        entries: [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          { binding: 1, visibility: C, texture: { sampleType: 'depth', multisampled: key > 1 } },
          { binding: 2, visibility: C, storageTexture: { access: 'write-only', format: 'r32float' } },
          { binding: 3, visibility: C, storageTexture: { access: 'write-only', format: 'r32float' } },
          { binding: 4, visibility: C, storageTexture: { access: 'write-only', format: 'r32float' } },
          { binding: 5, visibility: C, storageTexture: { access: 'write-only', format: 'r32float' } }
        ]
      });
      pipe = d.createComputePipeline({
        label: `hiz-mip0-quad-pipe-${key}`,
        layout: d.createPipelineLayout({ label: `hiz-mip0-quad-pl-${key}`, bindGroupLayouts: [bgl] }),
        compute: { module: d.createShaderModule({ label: `hiz-mip0-quad-wgsl-${key}`, code: hizMip0QuadWGSL(key) }), entryPoint: 'main' }
      });
      this.mip0QuadBGLs.set(key, bgl);
      this.mip0QuadPipes.set(key, pipe);
    }
    return { pipe, bgl: this.mip0QuadBGLs.get(key) };
  }

  getMip0Pipeline(samples) {
    const key = samples > 1 ? 4 : 1;
    let pipe = this.mip0Pipes.get(key);
    if (!pipe) {
      const d = this.device, C = GPUShaderStage.COMPUTE;
      const bgl = d.createBindGroupLayout({
        label: `hiz-mip0-bgl-${key}`,
        entries: [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          { binding: 1, visibility: C, texture: { sampleType: 'depth', multisampled: key > 1 } },
          { binding: 2, visibility: C, storageTexture: { access: 'write-only', format: 'r32float' } }
        ]
      });
      pipe = d.createComputePipeline({
        label: `hiz-mip0-pipe-${key}`,
        layout: d.createPipelineLayout({ label: `hiz-mip0-pl-${key}`, bindGroupLayouts: [bgl] }),
        compute: { module: d.createShaderModule({ label: `hiz-mip0-wgsl-${key}`, code: hizMip0WGSL(key) }), entryPoint: 'main' }
      });
      this.mip0BGLs.set(key, bgl);
      this.mip0Pipes.set(key, pipe);
    }
    return { pipe, bgl: this.mip0BGLs.get(key) };
  }

  canReusePreviousFrame(camera, target) {
    if (!this.enabled || this.disposed || !this.valid || !target) return false;
    if (this.srcW !== target.width || this.srcH !== target.height || this.srcSamples !== target.samples) return false;
    camera.getWorldDirection(_curDir);
    const move = camera.position.distanceTo(this.prevPos);
    const rot = _curDir.dot(this.prevDir);
    // Conservative reuse gate: reuse previous frame's Hi-Z pyramid on stationary
    // or smooth RTS motion; fall back to current-frame split Hi-Z on rapid cuts/spins.
    return move < 18 && rot > 0.992;
  }

  invalidate() {
    this.valid = false;
  }

  build(encoder, depthView, srcW, srcH, samples, camera = null, timestampWrites = null) {
    if (!this.enabled || this.disposed || !depthView || !(srcW > 0 && srcH > 0)) return false;
    this.ensurePyramid(srcW, srcH);
    this.srcW = srcW;
    this.srcH = srcH;
    this.srcSamples = samples;
    const mip0Key = `${srcW}:${srcH}:${this.width}:${this.height}`;
    if (this._mip0Key !== mip0Key) {
      this._dimsU32[0] = srcW;
      this._dimsU32[1] = srcH;
      this._dimsU32[2] = this.width;
      this._dimsU32[3] = this.height;
      this.device.queue.writeBuffer(this.mip0UniformBuf, 0, this._dimsU32);
      this._mip0Key = mip0Key;
    }

    let mip0Pipe, mip0Bind;
    if (this.useQuadMip0) {
      const { pipe, bgl } = this.getMip0QuadPipeline(samples);
      if (!this.mip0QuadGroup || this.mip0QuadGroup.depthView !== depthView || this.mip0QuadGroup.pipe !== pipe || this.mip0QuadGroup.dst !== this.mipViews[0]) {
        this.mip0QuadGroup = {
          depthView, pipe, dst: this.mipViews[0],
          bind: this.device.createBindGroup({
            layout: bgl,
            entries: [
              { binding: 0, resource: { buffer: this.mip0UniformBuf } },
              { binding: 1, resource: depthView },
              { binding: 2, resource: this.mipViews[0] },
              { binding: 3, resource: this.mipViews[1] },
              { binding: 4, resource: this.mipViews[2] },
              { binding: 5, resource: this.mipViews[3] }
            ]
          })
        };
      }
      mip0Pipe = pipe;
      mip0Bind = this.mip0QuadGroup.bind;
    } else {
      const { pipe, bgl } = this.getMip0Pipeline(samples);
      if (!this.mip0Group || this.mip0Group.depthView !== depthView || this.mip0Group.pipe !== pipe || this.mip0Group.dst !== this.mipViews[0]) {
        this.mip0Group = {
          depthView, pipe, dst: this.mipViews[0],
          bind: this.device.createBindGroup({
            layout: bgl,
            entries: [
              { binding: 0, resource: { buffer: this.mip0UniformBuf } },
              { binding: 1, resource: depthView },
              { binding: 2, resource: this.mipViews[0] }
            ]
          })
        };
      }
      mip0Pipe = pipe;
      mip0Bind = this.mip0Group.bind;
    }

    // Populate tail reduction level uniform blocks only when pyramid dimensions change.
    const steps = this.mipCount - 1;
    const hasTail = this.tailStartMip < steps;
    const reduceKey = `${this.width}:${this.height}:${this.mipCount}`;
    if (hasTail && this._reduceKey !== reduceKey) {
      let pw = this.width, ph = this.height;
      for (let m = 0; m < steps; m++) {
        const nw = Math.max(1, pw >> 1), nh = Math.max(1, ph >> 1);
        const o = m * 64;
        this.reduceUniformScratch[o] = pw;
        this.reduceUniformScratch[o + 1] = ph;
        this.reduceUniformScratch[o + 2] = nw;
        this.reduceUniformScratch[o + 3] = nh;
        pw = nw; ph = nh;
      }
      this.device.queue.writeBuffer(this.reduceUniformBuf, 0, this.reduceUniformScratch, 0, steps * 64);
      this._reduceKey = reduceKey;
    }

    const tw = timestampWrites?.('hiz-build');
    const pass = encoder.beginComputePass(tw ? { label: 'hiz-build', timestampWrites: tw } : { label: 'hiz-build' });
    pass.setPipeline(mip0Pipe);
    pass.setBindGroup(0, mip0Bind);
    pass.dispatchWorkgroups(Math.ceil(this.width / 8), Math.ceil(this.height / 8));
    if (this.reduce4Plans.length > 0) {
      pass.setPipeline(this.reduce4Pipe);
      for (let i = 0; i < this.reduce4Plans.length; i++) {
        const plan = this.reduce4Plans[i];
        pass.setBindGroup(0, plan.bg);
        pass.dispatchWorkgroups(plan.gx, plan.gy);
      }
    }
    if (hasTail) {
      pass.setPipeline(this.reducePipe);
      let mw = Math.max(1, this.width >> this.tailStartMip);
      let mh = Math.max(1, this.height >> this.tailStartMip);
      for (let m = this.tailStartMip; m < steps; m++) {
        mw = Math.max(1, mw >> 1);
        mh = Math.max(1, mh >> 1);
        pass.setBindGroup(0, this.reduceBGs[m], [m * 256]);
        pass.dispatchWorkgroups(Math.ceil(mw / 8), Math.ceil(mh / 8));
      }
    }
    pass.end();

    if (camera) {
      this.prevVp.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
      this.prevPos.copy(camera.position);
      camera.getWorldDirection(this.prevDir);
      this.valid = true;
    }
    return true;
  }

  dispatchCull(encoder, cameraOrVp, boundsBuf, indirectBuf, slotCount, { occlusionFlag = 4, depthBias = 0.00005, padPx = 1.0, timestampWrites = null } = {}) {
    if (!this.enabled || this.disposed || !this.fullView || !(slotCount > 0)) return false;
    const vp = cameraOrVp.isMatrix4 ? cameraOrVp : this._vp.multiplyMatrices(cameraOrVp.projectionMatrix, cameraOrVp.matrixWorldInverse);
    vp.toArray(this._cullData, 0);
    this._cullData[16] = this.width;
    this._cullData[17] = this.height;
    this._cullData[18] = Math.max(0, this.mipCount - 1);
    this._cullData[19] = slotCount;
    this._cullData[20] = depthBias;
    this._cullData[21] = occlusionFlag;
    this._cullData[22] = padPx;
    this._cullData[23] = 0;
    this.device.queue.writeBuffer(this.cullUniformBuf, 0, this._cullData);

    if (!this.cullGroup || this.cullGroup.boundsBuf !== boundsBuf || this.cullGroup.indirectBuf !== indirectBuf || this.cullGroup.view !== this.fullView) {
      this.cullGroup = {
        boundsBuf, indirectBuf, view: this.fullView,
        bind: this.device.createBindGroup({
          layout: this.cullBGL,
          entries: [
            { binding: 0, resource: { buffer: this.cullUniformBuf } },
            { binding: 1, resource: { buffer: boundsBuf } },
            { binding: 2, resource: { buffer: indirectBuf } },
            { binding: 3, resource: this.fullView }
          ]
        })
      };
    }

    const tw = timestampWrites?.('hiz-cull');
    const pass = encoder.beginComputePass(tw ? { label: 'hiz-cull', timestampWrites: tw } : { label: 'hiz-cull' });
    pass.setPipeline(this.cullPipe);
    pass.setBindGroup(0, this.cullGroup.bind);
    pass.dispatchWorkgroups(Math.ceil(slotCount / 64));
    pass.end();
    return true;
  }

  dispose() {
    this.disposed = true;
    this.enabled = false;
    this.valid = false;
    this._mip0Key = '';
    this._reduceKey = '';
    this.hizTex?.destroy();
    this.mip0UniformBuf?.destroy();
    this.reduceUniformBuf?.destroy();
    this.cullUniformBuf?.destroy();
    this.hizTex = this.fullView = this.mip0UniformBuf = this.reduceUniformBuf = this.cullUniformBuf = null;
    this.mipViews.length = 0;
    this.reduceBGs.length = 0;
    this.reduce4Plans.length = 0;
    this.mip0Pipes.clear();
    this.mip0BGLs.clear();
    this.mip0QuadPipes.clear();
    this.mip0QuadBGLs.clear();
    this.mip0Group = this.mip0QuadGroup = this.cullGroup = null;
  }
}
