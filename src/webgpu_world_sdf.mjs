// Map-baked World-Space 3D Signed Distance Field (SDF) for Free-Camera Real-Time Lighting:
//   - Fast-SDF-AO (5-step exponential cone occlusion grounding props, structures, foliage & rocks)
//   - Inigo Quilez analytical soft penumbra sphere tracing for dynamic BLAST_SLOTS & searchlights
//   - Real-time 32x32x12 3D colored local bounce GI probe volume (zero hardware RT required)
//   - Incremental crater CSG carving when explosions deform terrain.

export const WORLD_SDF_DEFAULTS = Object.freeze({
  nx: 64,
  ny: 64,
  nz: 24,
  sdfMin: -40,
  sdfMax: 160,
  cellSize: 20,
  giNx: 32,
  giNy: 32,
  giNz: 12
});

// Uniform layout for SDF_GI_BOUNCE_WGSL:
//   sdfOrg:     vec4f(ox, oy, oz, sdfMin)
//   sdfExt:     vec4f(ex, ey, ez, sdfMax)
//   giDims:     vec4f(giNx, giNy, giNz, blastCount)
//   sunDirGain: vec4f(sx, sy, sz, sunBounceGain)
//   sunColSoil: vec4f(sr, sg, sb, giDecay)
//   soilTint:   vec4f(gr, gg, gb, soilGridWorldScale or 0)
//   blastPos[8]: array<vec4f, 8> (xyz, radius)
//   blastCol[8]: array<vec4f, 8> (rgb, intensity)
export const WORLD_SDF_GI_UNIFORM_BYTES = 368; // 92 floats = 368 B (16-byte aligned)

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

function sdBox(px, py, pz, cx, cy, cz, hx, hy, hz) {
  const qx = Math.abs(px - cx) - hx;
  const qy = Math.abs(py - cy) - hy;
  const qz = Math.abs(pz - cz) - hz;
  const ox = Math.max(qx, 0), oy = Math.max(qy, 0), oz = Math.max(qz, 0);
  return Math.hypot(ox, oy, oz) + Math.min(Math.max(qx, qy, qz), 0);
}

function sdCapsuleZ(px, py, pz, cx, cy, z0, z1, r) {
  const cz = clamp(pz, z0, z1);
  return Math.hypot(px - cx, py - cy, pz - cz) - r;
}

// Bake a compact 3D world-space SDF (Uint8Array r8unorm) from a heightfield + static obstacles.
// Obstacles support: { kind: 'box', x, y, z, hx, hy, hz }, { kind: 'sphere', x, y, z, r },
//                    { kind: 'capsule', x, y, z0, z1, r }.
export function bakeWorldSdf(ted, obstacles = [], opts = {}) {
  const nx = opts.nx ?? WORLD_SDF_DEFAULTS.nx;
  const ny = opts.ny ?? WORLD_SDF_DEFAULTS.ny;
  const nz = opts.nz ?? WORLD_SDF_DEFAULTS.nz;
  const sdfMin = opts.sdfMin ?? WORLD_SDF_DEFAULTS.sdfMin;
  const sdfMax = opts.sdfMax ?? WORLD_SDF_DEFAULTS.sdfMax;
  const cell = opts.cellSize ?? WORLD_SDF_DEFAULTS.cellSize;

  const tw = ted?.width ?? ted?.size ?? 16;
  const th = ted?.height ?? ted?.size ?? 16;
  const stride = ted?.size ?? tw;
  const heights = ted?.heights || new Float32Array(tw * th);

  let minZ = Infinity;
  let maxZ = -Infinity;
  for (let i = 0; i < heights.length; i++) {
    const z = heights[i];
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }
  if (!Number.isFinite(minZ)) { minZ = 0; maxZ = 0; }

  const worldW = Math.max(cell, (tw - 1) * cell);
  const worldH = Math.max(cell, (th - 1) * cell);
  const zPadLo = opts.zPadLo ?? 24;
  const zPadHi = opts.zPadHi ?? 180;
  const origin = [0, 0, minZ - zPadLo];
  const extent = [worldW, worldH, Math.max(40, maxZ - minZ + zPadLo + zPadHi)];

  const sampleH = (wx, wy) => {
    const fx = clamp(wx / cell, 0, tw - 1.001);
    const fy = clamp(wy / cell, 0, th - 1.001);
    const ix = fx | 0, iy = fy | 0;
    const u = fx - ix, v = fy - iy;
    const k = iy * stride + ix;
    const a = heights[k], b = heights[k + 1], c = heights[k + stride], d = heights[k + stride + 1];
    return (a * (1 - u) + b * u) * (1 - v) + (c * (1 - u) + d * u) * v;
  };

  // Precompute terrain height & conservative slope scale per (x, y) SDF column for Euclidean-accurate terrain distance.
  const colH = new Float32Array(nx * ny);
  const colSlopeInv = new Float32Array(nx * ny);
  const dxStep = extent[0] / nx;
  const dyStep = extent[1] / ny;
  for (let iy = 0; iy < ny; iy++) {
    const wy = origin[1] + (iy + 0.5) * dyStep;
    for (let ix = 0; ix < nx; ix++) {
      const wx = origin[0] + (ix + 0.5) * dxStep;
      const h0 = sampleH(wx, wy);
      const gx = (sampleH(wx + cell, wy) - sampleH(wx - cell, wy)) / (2 * cell);
      const gy = (sampleH(wx, wy + cell) - sampleH(wx, wy - cell)) / (2 * cell);
      colH[iy * nx + ix] = h0;
      colSlopeInv[iy * nx + ix] = 1 / Math.sqrt(1 + gx * gx + gy * gy);
    }
  }

  const dist = new Float32Array(nx * ny * nz);
  const invSpan = 255 / Math.max(1e-4, sdfMax - sdfMin);
  const dzStep = extent[2] / nz;

  for (let iz = 0; iz < nz; iz++) {
    const wz = origin[2] + (iz + 0.5) * dzStep;
    const zBase = iz * nx * ny;
    for (let iy = 0; iy < ny; iy++) {
      const yBase = zBase + iy * nx;
      const cRow = iy * nx;
      for (let ix = 0; ix < nx; ix++) {
        dist[yBase + ix] = (wz - colH[cRow + ix]) * colSlopeInv[cRow + ix];
      }
    }
  }
  const pad = Math.max(0, sdfMax);
  for (let oi = 0; oi < obstacles.length; oi++) {
    const ob = obstacles[oi];
    let minX, maxX, minY, maxY, minZ, maxZ;
    if (ob.kind === 'box') {
      minX = ob.x - ob.hx - pad; maxX = ob.x + ob.hx + pad;
      minY = ob.y - ob.hy - pad; maxY = ob.y + ob.hy + pad;
      minZ = ob.z - ob.hz - pad; maxZ = ob.z + ob.hz + pad;
    } else if (ob.kind === 'capsule') {
      minX = ob.x - ob.r - pad; maxX = ob.x + ob.r + pad;
      minY = ob.y - ob.r - pad; maxY = ob.y + ob.r + pad;
      minZ = Math.min(ob.z0, ob.z1) - ob.r - pad; maxZ = Math.max(ob.z0, ob.z1) + ob.r + pad;
    } else if (ob.kind === 'sphere') {
      minX = ob.x - ob.r - pad; maxX = ob.x + ob.r + pad;
      minY = ob.y - ob.r - pad; maxY = ob.y + ob.r + pad;
      minZ = ob.z - ob.r - pad; maxZ = ob.z + ob.r + pad;
    } else continue;
    const ix0 = clamp(Math.floor((minX - origin[0]) / dxStep), 0, nx - 1);
    const ix1 = clamp(Math.ceil((maxX - origin[0]) / dxStep), 0, nx - 1);
    const iy0 = clamp(Math.floor((minY - origin[1]) / dyStep), 0, ny - 1);
    const iy1 = clamp(Math.ceil((maxY - origin[1]) / dyStep), 0, ny - 1);
    const iz0 = clamp(Math.floor((minZ - origin[2]) / dzStep), 0, nz - 1);
    const iz1 = clamp(Math.ceil((maxZ - origin[2]) / dzStep), 0, nz - 1);
    for (let iz = iz0; iz <= iz1; iz++) {
      const wz = origin[2] + (iz + 0.5) * dzStep;
      const zBase = iz * nx * ny;
      for (let iy = iy0; iy <= iy1; iy++) {
        const wy = origin[1] + (iy + 0.5) * dyStep;
        const yBase = zBase + iy * nx;
        for (let ix = ix0; ix <= ix1; ix++) {
          const wx = origin[0] + (ix + 0.5) * dxStep;
          const idx = yBase + ix;
          let od;
          if (ob.kind === 'box') od = sdBox(wx, wy, wz, ob.x, ob.y, ob.z, ob.hx, ob.hy, ob.hz);
          else if (ob.kind === 'capsule') od = sdCapsuleZ(wx, wy, wz, ob.x, ob.y, ob.z0, ob.z1, ob.r);
          else od = Math.hypot(wx - ob.x, wy - ob.y, wz - ob.z) - ob.r;
          if (od < dist[idx]) dist[idx] = od;
        }
      }
    }
  }
  const data = new Uint8Array(nx * ny * nz);
  for (let i = 0; i < data.length; i++) {
    data[i] = Math.round(clamp((dist[i] - sdfMin) * invSpan, 0, 255));
  }

  return {
    nx,
    ny,
    nz,
    origin,
    extent,
    sdfMin,
    sdfMax,
    data,
    dirtyZMin: 0,
    dirtyZMax: nz - 1
  };
}

// Carve a spherical crater into the baked SDF (CSG subtraction) and mark dirty Z slices.
export function patchWorldSdfCrater(sdf, cx, cy, cz, radius) {
  if (!sdf || !(radius > 0)) return false;
  const { nx, ny, nz, origin, extent, sdfMin, sdfMax, data } = sdf;
  const dx = extent[0] / nx, dy = extent[1] / ny, dz = extent[2] / nz;
  const margin = radius + Math.max(dx, dy, dz) * 1.5;
  const ix0 = clamp(Math.floor((cx - margin - origin[0]) / dx), 0, nx - 1);
  const ix1 = clamp(Math.ceil((cx + margin - origin[0]) / dx), 0, nx - 1);
  const iy0 = clamp(Math.floor((cy - margin - origin[1]) / dy), 0, ny - 1);
  const iy1 = clamp(Math.ceil((cy + margin - origin[1]) / dy), 0, ny - 1);
  const iz0 = clamp(Math.floor((cz - margin - origin[2]) / dz), 0, nz - 1);
  const iz1 = clamp(Math.ceil((cz + margin - origin[2]) / dz), 0, nz - 1);
  const span = sdfMax - sdfMin;
  const invSpan = 255 / Math.max(1e-4, span);

  for (let iz = iz0; iz <= iz1; iz++) {
    const wz = origin[2] + (iz + 0.5) * dz;
    const zBase = iz * nx * ny;
    for (let iy = iy0; iy <= iy1; iy++) {
      const wy = origin[1] + (iy + 0.5) * dy;
      const yBase = zBase + iy * nx;
      for (let ix = ix0; ix <= ix1; ix++) {
        const wx = origin[0] + (ix + 0.5) * dx;
        const idx = yBase + ix;
        const cur = sdfMin + (data[idx] / 255) * span;
        const carve = radius - Math.hypot(wx - cx, wy - cy, wz - cz);
        if (carve > cur) {
          data[idx] = Math.round(clamp((carve - sdfMin) * invSpan, 0, 255));
        }
      }
    }
  }
  sdf.dirtyZMin = sdf.dirtyZMin < 0 ? iz0 : Math.min(sdf.dirtyZMin, iz0);
  sdf.dirtyZMax = sdf.dirtyZMax < 0 ? iz1 : Math.max(sdf.dirtyZMax, iz1);
  return true;
}

// Trilinear CPU reference query matching WGSL textureSampleLevel(worldSdfT, smp, uvw, 0.0).
export function sampleWorldSdfCPU(sdf, x, y, z) {
  const { nx, ny, nz, origin, extent, sdfMin, sdfMax, data } = sdf;
  const u = (x - origin[0]) / extent[0];
  const v = (y - origin[1]) / extent[1];
  const w = (z - origin[2]) / extent[2];
  const fx = clamp(u * nx - 0.5, 0, nx - 1.001);
  const fy = clamp(v * ny - 0.5, 0, ny - 1.001);
  const fz = clamp(w * nz - 0.5, 0, nz - 1.001);
  const x0 = fx | 0, y0 = fy | 0, z0 = fz | 0;
  const x1 = Math.min(x0 + 1, nx - 1), y1 = Math.min(y0 + 1, ny - 1), z1 = Math.min(z0 + 1, nz - 1);
  const tx = fx - x0, ty = fy - y0, tz = fz - z0;
  const at = (ix, iy, iz) => data[(iz * ny + iy) * nx + ix] / 255;
  const c00 = at(x0, y0, z0) * (1 - tx) + at(x1, y0, z0) * tx;
  const c10 = at(x0, y1, z0) * (1 - tx) + at(x1, y1, z0) * tx;
  const c01 = at(x0, y0, z1) * (1 - tx) + at(x1, y0, z1) * tx;
  const c11 = at(x0, y1, z1) * (1 - tx) + at(x1, y1, z1) * tx;
  const c0 = c00 * (1 - ty) + c10 * ty;
  const c1 = c01 * (1 - ty) + c11 * ty;
  const val = c0 * (1 - tz) + c1 * tz;
  return sdfMin + val * (sdfMax - sdfMin);
}

// Shared WGSL SDF helpers: Fast-SDF-AO cone march + Inigo Quilez analytical penumbra soft shadows.
export const SDF_COMMON_WGSL = `
fn worldSdfSample(p: vec3f, sdfOrg: vec4f, sdfExt: vec4f) -> f32 {
  let uvw = (p - sdfOrg.xyz) / max(sdfExt.xyz, vec3f(1.0));
  if (any(uvw < vec3f(0.004)) || any(uvw > vec3f(0.996))) {
    let q = max(max(sdfOrg.xyz - p, p - (sdfOrg.xyz + sdfExt.xyz)), vec3f(0.0));
    return length(q) + 12.0;
  }
  let v = textureSampleLevel(worldSdfT, worldSdfS, uvw, 0.0).r;
  return mix(sdfOrg.w, sdfExt.w, v);
}

// 5-step exponential Fast-SDF-AO cone march (grounds props, structures, foliage & rocks).
fn sdfConeAO(p: vec3f, n: vec3f, sdfOrg: vec4f, sdfExt: vec4f) -> f32 {
  var occ = 0.0;
  var weight = 0.55;
  var dist = 3.5;
  for (var i = 0; i < 5; i++) {
    let h = worldSdfSample(p + n * dist, sdfOrg, sdfExt);
    occ += clamp((dist - h) / max(dist, 0.5), 0.0, 1.0) * weight;
    dist *= 2.05;
    weight *= 0.55;
  }
  return clamp(1.0 - occ * 0.85, 0.14, 1.0);
}

// Inigo Quilez analytical penumbra soft-shadow sphere tracer (ported from IQ soft-shadow sphere tracing).
fn sdfSoftShadow(pSurf: vec3f, nSurf: vec3f, pLight: vec3f, radius: f32, sdfOrg: vec4f, sdfExt: vec4f) -> f32 {
  let dRaw = pLight - pSurf;
  let distRaw = length(dRaw);
  if (distRaw < 2.0) { return 1.0; }
  let rd = dRaw / distRaw;
  let ndl = max(dot(nSurf, rd), 0.0);
  let p0 = pSurf + nSurf * mix(4.5, 2.2, ndl) + rd * 2.0;
  let dVec = pLight - p0;
  let dist = length(dVec);
  if (dist < 2.0) { return 1.0; }
  let k = clamp(12.0 / max(radius, 1.5), 1.4, 9.0);
  var t = 2.0;
  let tEnd = dist - 3.0;
  var res = 1.0;
  for (var i = 0; i < 18; i++) {
    if (t >= tEnd) { break; }
    let h = worldSdfSample(p0 + rd * t, sdfOrg, sdfExt) + 0.85;
    if (h < 0.0) { return 0.0; }
    let endFade = smoothstep(0.0, 12.0, tEnd - t);
    let pen = mix(1.0, clamp(k * h / max(2.0, t), 0.0, 1.0), endFade);
    res = min(res, pen);
    t += clamp(h, 2.5, 28.0);
  }
  return clamp(res * res * (3.0 - 2.0 * res), 0.0, 1.0);
}
`;

// Real-time 32x32x12 3D Colored Bounce GI Probe Volume compute shader (WebGPU).
// Traces SDF-shadowed dynamic blast lights + sky/sun terrain bounce into a 3D irradiance texture
// (rgb = indirect bounce radiance, a = Fast-SDF-AO openness) for zero-RT colored local GI.
export const SDF_GI_BOUNCE_WGSL = `
struct WorldSdfGiU {
  sdfOrg: vec4f,
  sdfExt: vec4f,
  giDims: vec4f,
  sunDirGain: vec4f,
  sunColSoil: vec4f,
  soilTint: vec4f,
  blastPos: array<vec4f, 8>,
  blastCol: array<vec4f, 8>,
}

@group(0) @binding(0) var<uniform> U: WorldSdfGiU;
@group(0) @binding(1) var worldSdfT: texture_3d<f32>;
@group(0) @binding(2) var worldSdfS: sampler;
@group(0) @binding(3) var giVolumeOut: texture_storage_3d<rgba16float, write>;
@group(0) @binding(4) var paintedSoil: texture_2d<f32>;

${SDF_COMMON_WGSL}

fn estimateSdfNormal(p: vec3f) -> vec3f {
  let e = 3.5;
  let gx = worldSdfSample(p + vec3f(e, 0.0, 0.0), U.sdfOrg, U.sdfExt) - worldSdfSample(p - vec3f(e, 0.0, 0.0), U.sdfOrg, U.sdfExt);
  let gy = worldSdfSample(p + vec3f(0.0, e, 0.0), U.sdfOrg, U.sdfExt) - worldSdfSample(p - vec3f(0.0, e, 0.0), U.sdfOrg, U.sdfExt);
  let gz = worldSdfSample(p + vec3f(0.0, 0.0, e), U.sdfOrg, U.sdfExt) - worldSdfSample(p - vec3f(0.0, 0.0, e), U.sdfOrg, U.sdfExt);
  let g = vec3f(gx, gy, gz);
  let l = length(g);
  return select(vec3f(0.0, 0.0, 1.0), g / l, l > 1e-4);
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dims = vec3u(u32(U.giDims.x), u32(U.giDims.y), u32(U.giDims.z));
  if (gid.x >= dims.x || gid.y >= dims.y || gid.z >= dims.z) { return; }

  let uvw = (vec3f(gid) + 0.5) / vec3f(dims);
  let p = U.sdfOrg.xyz + uvw * U.sdfExt.xyz;
  let dHere = worldSdfSample(p, U.sdfOrg, U.sdfExt);
  let nHere = estimateSdfNormal(p);
  let ao = sdfConeAO(p, nHere, U.sdfOrg, U.sdfExt);

  // 1st-bounce sun-on-soil indirect lift (strongest near ground, shadowed behind cliffs/structures).
  let sunDir = normalize(U.sunDirGain.xyz);
  let sunVis = sdfSoftShadow(p, nHere, p + sunDir * 220.0, 14.0, U.sdfOrg, U.sdfExt);
  let groundProx = 1.0 - smoothstep(0.0, 68.0, max(dHere, 0.0));
  // Replace the existing reflector, never add a second soil light. The grid uses
  // world XY (including padding), not normalized SDF extents. Its canopy alpha
  // already affects surface lighting, so leave the probe AO alone.
  var reflector = U.soilTint.rgb;
  if (U.soilTint.w > 0.0) {
    reflector = textureSampleLevel(paintedSoil, worldSdfS, p.xy * U.soilTint.w, 0.0).rgb;
  }
  var bounce = U.sunColSoil.rgb * reflector * (U.sunDirGain.w * sunVis * groundProx * ao);

  // Colored SDF-shadowed dynamic blast / weapon flash bounce (up to 8 emitters).
  let bCount = u32(U.giDims.w);
  for (var i = 0u; i < 8u; i++) {
    if (i >= bCount) { break; }
    let bp = U.blastPos[i];
    let toL = bp.xyz - p;
    let dist = length(toL);
    let rad = max(bp.w, 1.0);
    if (dist < rad) {
      let q = dist / rad;
      let atten = (1.0 - q) * (1.0 - q) / (1.0 + 3.0 * q * q);
      let vis = sdfSoftShadow(p, nHere, bp.xyz, rad * 0.12, U.sdfOrg, U.sdfExt);
      // 1st bounce off nearby ground/walls enriches local shadow color with soil tint.
      let surfBoost = mix(vec3f(1.0), reflector * 1.45, groundProx * 0.65);
      bounce += U.blastCol[i].rgb * surfBoost * (U.blastCol[i].w * atten * vis);
    }
  }

  textureStore(giVolumeOut, vec3i(gid), vec4f(bounce, ao));
}
`;

export class WorldSdfLighting {
  constructor(device, opts = {}) {
    this.device = device;
    this.giNx = opts.giNx ?? WORLD_SDF_DEFAULTS.giNx;
    this.giNy = opts.giNy ?? WORLD_SDF_DEFAULTS.giNy;
    this.giNz = opts.giNz ?? WORLD_SDF_DEFAULTS.giNz;
    this.uniformData = new Float32Array(WORLD_SDF_GI_UNIFORM_BYTES / 4);
    this.enabled = false;
    this.disposed = false;
    this.sdf = null;
    this.sdfTex = null;
    this.sdfView = null;
    this.giTex = null;
    this.giView = null;
    this.giBG = null;
    this.fallbackSoil = opts.fallbackSoil;
    this.init();
  }

  init() {
    const d = this.device;
    if (!d?.createComputePipeline) return;
    try {
      this.uniformBuf = d.createBuffer({
        label: 'world-sdf-gi-uniforms',
        size: WORLD_SDF_GI_UNIFORM_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
      });
      this.sdfSampler = d.createSampler({ magFilter: 'linear', minFilter: 'linear' });
      this.giTex = d.createTexture({
        label: 'world-sdf-gi-volume',
        size: [this.giNx, this.giNy, this.giNz],
        dimension: '3d',
        format: 'rgba16float',
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC
      });
      this.giView = this.giTex.createView();
      this.giBGL = d.createBindGroupLayout({
        label: 'world-sdf-gi-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { viewDimension: '3d', sampleType: 'float' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '3d' } },
          { binding: 4, visibility: GPUShaderStage.COMPUTE, texture: { viewDimension: '2d', sampleType: 'float' } }
        ]
      });
      this.giPipe = d.createComputePipeline({
        label: 'world-sdf-gi-pipe',
        layout: d.createPipelineLayout({ label: 'world-sdf-gi-pl', bindGroupLayouts: [this.giBGL] }),
        compute: { module: d.createShaderModule({ label: 'world-sdf-gi-wgsl', code: SDF_GI_BOUNCE_WGSL }), entryPoint: 'main' }
      });
      this.enabled = true;
    } catch {
      this.dispose();
    }
  }

  setSdf(sdf) {
    if (!this.enabled || this.disposed || !sdf) return false;
    const d = this.device;
    const recreate = !this.sdfTex || !this.sdf || this.sdf.nx !== sdf.nx || this.sdf.ny !== sdf.ny || this.sdf.nz !== sdf.nz;
    this.sdf = sdf;
    if (recreate) {
      this.sdfTex?.destroy();
      this.sdfTex = d.createTexture({
        label: 'world-sdf-3d',
        size: [sdf.nx, sdf.ny, sdf.nz],
        dimension: '3d',
        format: 'r8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST
      });
      this.sdfView = this.sdfTex.createView();
      this.giBG = null;
    }
    this.sdf.dirtyZMin = 0;
    this.sdf.dirtyZMax = sdf.nz - 1;
    this._hasDispatched = false;
    this.uploadDirty();
    return true;
  }

  uploadDirty() {
    if (!this.sdf || !this.sdfTex || this.sdf.dirtyZMin < 0 || this.sdf.dirtyZMax < this.sdf.dirtyZMin) return false;
    const { nx, ny, nz, data, dirtyZMin, dirtyZMax } = this.sdf;
    const z0 = clamp(dirtyZMin, 0, nz - 1);
    const z1 = clamp(dirtyZMax, z0, nz - 1);
    const sliceCount = z1 - z0 + 1;
    const sliceBytes = nx * ny;
    const sub = data.subarray(z0 * sliceBytes, (z1 + 1) * sliceBytes);
    this.device.queue.writeTexture(
      { texture: this.sdfTex, origin: [0, 0, z0] },
      sub,
      { bytesPerRow: nx, rowsPerImage: ny },
      [nx, ny, sliceCount]
    );
    this.sdf.dirtyZMin = -1;
    this.sdf.dirtyZMax = -1;
    return true;
  }

  dispatch(encoder, opts = {}, soilView = null) {
    if (!this.enabled || this.disposed || !this.sdf) return false;
    const scale = opts.soilGrid?.scale;
    const local = !!soilView && Number.isFinite(scale) && scale > 0;
    // The renderer lends its white texture. Standalone probe callers also need
    // a valid 2D binding even though the uniform fallback never samples it.
    if (!local && !this.fallbackSoil) {
      this.emptySoil = this.device.createTexture({ size: [1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING });
      this.fallbackSoil = this.emptySoil.createView();
    }
    const view = local ? soilView : this.fallbackSoil;
    if (!this.giBG || view !== this.soilView) {
      this.giBG = this.device.createBindGroup({
        layout: this.giBGL,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf } },
          { binding: 1, resource: this.sdfView },
          { binding: 2, resource: this.sdfSampler },
          { binding: 3, resource: this.giView },
          { binding: 4, resource: view }
        ]
      });
      this.soilView = view;
    }
    const hadDirty = this.uploadDirty();
    const u = this.uniformData;
    const s = this.sdf;
    u[0] = s.origin[0]; u[1] = s.origin[1]; u[2] = s.origin[2]; u[3] = s.sdfMin;
    u[4] = s.extent[0]; u[5] = s.extent[1]; u[6] = s.extent[2]; u[7] = s.sdfMax;
    const blasts = opts.blasts || [];
    u[8] = this.giNx; u[9] = this.giNy; u[10] = this.giNz; u[11] = Math.min(8, blasts.length);
    const sunDir = opts.sunDir || [0.4, -0.5, 0.75];
    u[12] = sunDir[0]; u[13] = sunDir[1]; u[14] = sunDir[2]; u[15] = opts.sunBounceGain ?? 0.42;
    const sunCol = opts.sunColor || [1.2, 1.12, 0.96];
    u[16] = sunCol[0]; u[17] = sunCol[1]; u[18] = sunCol[2]; u[19] = 0.0;
    const soil = opts.soilTint || opts.soilColor || [0.42, 0.36, 0.28];
    u[20] = Number(soil[0]) || 0.42; u[21] = Number(soil[1]) || 0.36; u[22] = Number(soil[2]) || 0.28; u[23] = local ? scale : 0;
    for (let i = 0; i < 8; i++) {
      const b = blasts[i];
      const pOff = 24 + i * 4;
      const cOff = 56 + i * 4;
      if (b) {
        const rad = Number.isFinite(b.radius) ? b.radius : (Number.isFinite(b.r) && Array.isArray(b.rgb) ? b.r : 90);
        const br = Array.isArray(b.rgb) ? (Number(b.rgb[0]) || 0) : (Number(b.r) || 0);
        const bg = Array.isArray(b.rgb) ? (Number(b.rgb[1]) || 0) : (Number(b.g) || 0);
        const bb = Array.isArray(b.rgb) ? (Number(b.rgb[2]) || 0) : (Number(b.b) || 0);
        const bp = Number.isFinite(b.intensity) ? b.intensity : (Number.isFinite(b.power) ? b.power : 1.8);
        u[pOff] = Number(b.x) || 0; u[pOff + 1] = Number(b.y) || 0; u[pOff + 2] = Number(b.z) || 0; u[pOff + 3] = Math.max(1, rad);
        u[cOff] = br; u[cOff + 1] = bg; u[cOff + 2] = bb; u[cOff + 3] = Math.max(0, bp);
      } else {
        u[pOff] = u[pOff + 1] = u[pOff + 2] = u[pOff + 3] = 0;
        u[cOff] = u[cOff + 1] = u[cOff + 2] = u[cOff + 3] = 0;
      }
    }
    let unchanged = !hadDirty && this._hasDispatched && !opts.forceDispatch && this._lastSoilView === view && this._lastUniform;
    if (unchanged) {
      const prev = this._lastUniform;
      for (let i = 0; i < u.length; i++) if (prev[i] !== u[i]) { unchanged = false; break; }
    }
    if (unchanged) {
      this.localSoil = local;
      return true;
    }
    (this._lastUniform ??= new Float32Array(u.length)).set(u);
    this._lastSoilView = view;
    this._hasDispatched = true;
    this.device.queue.writeBuffer(this.uniformBuf, 0, u);
    const tw = opts.timestampWrites?.('world-sdf-gi');
    const pass = encoder.beginComputePass(tw ? { label: 'world-sdf-gi', timestampWrites: tw } : { label: 'world-sdf-gi' });
    pass.setPipeline(this.giPipe);
    pass.setBindGroup(0, this.giBG);
    pass.dispatchWorkgroups(Math.ceil(this.giNx / 4), Math.ceil(this.giNy / 4), Math.ceil(this.giNz / 4));
    pass.end();
    this.localSoil = local;
    return true;
  }

  dispose() {
    this.disposed = true;
    this.enabled = false;
    this._hasDispatched = false;
    this._lastSoilView = null;
    this._lastUniform = null;
    this.uniformBuf?.destroy();
    this.sdfTex?.destroy();
    this.giTex?.destroy();
    this.emptySoil?.destroy();
    this.emptySoil = this.soilView = this.fallbackSoil = null;
    this.uniformBuf = this.sdfTex = this.giTex = this.sdfView = this.giView = this.giBG = null;
  }
}
