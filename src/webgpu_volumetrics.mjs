// Engine-native WebGPU Shadow-Mapped 3D Froxel Volumetric Lighting for three-rattle.
// Combines live 3-cascade shadow map (CSM) visibility, optional 3D world-SDF occlusion,
// dual-lobe Henyey-Greenstein Mie solar phase, wind-advected 3D mist/dust banks,
// up to 8 local combat/explosion lights, temporal world-locked reprojection, and
// front-to-back Beer-Lambert integration in a frustum-aligned 3D rgba16float grid.
// Produces crisp 3D volumetric god-rays through trees, walkers, canyons & structures
// on both clear golden-hour days and full atmospheric storms (~0.25 ms on RTX 3070).

export const VOLUMETRIC_DEFAULTS = Object.freeze({
  width: 96,
  height: 54,
  depth: 40,
  near: 6,
  far: 1600
});

// Uniform layout (212 floats = 848 bytes, 16-byte aligned):
//   0..15   invViewProj: mat4x4f
//   16..31  prevViewProj: mat4x4f
//   32..79  csmMatrices[3]: array<mat4x4f, 3>
//   80..83  cameraNear: vec4f(camX, camY, camZ, near)
//   84..87  sunFar: vec4f(sunX, sunY, sunZ, far)
//   88..91  sunColorG: vec4f(sunR, sunG, sunB, mieG)
//   92..95  fogParams: vec4f(baseDensity, heightFalloff, baseHeight, time)
//   96..99  fogTintWind: vec4f(tintR, tintG, tintB, windX)
//   100..103 dimsCount: vec4f(W, H, D, blastCount)
//   104..107 windExtra: vec4f(windY, temporalAlpha, sdfEnabled, frameIdx)
//   108..111 sdfOrg: vec4f(ox, oy, oz, sdfMin)
//   112..115 sdfExt: vec4f(ex, ey, ez, sdfMax)
//   116..147 blastPos[8]: array<vec4f, 8>
//   148..179 blastCol[8]: array<vec4f, 8>
//   180..183 stormExtra: vec4f(stormPower, gustWave, lightningFlash, stormMode)
//   184..187 csmFlags: vec4f(csmEnabled, shaftGain, ambientWeight, sunWeight)
//   188..191 boltColumn: vec4f(strikeX, strikeY, strikeZ, strikeFlash)
//   192..207 wakes[4]: array<vec4f, 4> (x, y, z, radius) — dynamic motion fog-carving wakes
//   208..211 wakeMeta: vec4f(wakeCount, cloudCover, volcanicGlow, 0)
export const VOLUMETRIC_UNIFORM_BYTES = 848;

const UNIFORM_STRUCT_WGSL = /* wgsl */ `
struct VolUniforms {
  invViewProj: mat4x4f,
  prevViewProj: mat4x4f,
  csmMatrices: array<mat4x4f, 3>,
  cameraNear: vec4f,
  sunFar: vec4f,
  sunColorG: vec4f,
  fogParams: vec4f,
  fogTintWind: vec4f,
  dimsCount: vec4f,
  windExtra: vec4f,
  sdfOrg: vec4f,
  sdfExt: vec4f,
  blastPos: array<vec4f, 8>,
  blastCol: array<vec4f, 8>,
  stormExtra: vec4f,
  csmFlags: vec4f,
  boltColumn: vec4f,
  wakes: array<vec4f, 4>,
  wakeMeta: vec4f,
}
`;

export const VOLUMETRIC_INJECT_WGSL = /* wgsl */ `
${UNIFORM_STRUCT_WGSL}

@group(0) @binding(0) var<uniform> U: VolUniforms;
@group(0) @binding(1) var scatterOut: texture_storage_3d<rgba16float, write>;
@group(0) @binding(2) var scatterPrev: texture_3d<f32>;
@group(0) @binding(3) var worldSdfT: texture_3d<f32>;
@group(0) @binding(4) var linearS: sampler;
@group(0) @binding(5) var csmMap: texture_depth_2d_array;
@group(0) @binding(6) var csmCmpS: sampler_comparison;

fn henyeyGreenstein(cosTheta: f32, g: f32) -> f32 {
  let g2 = g * g;
  let denom = max(0.004, 1.0 + g2 - 2.0 * g * cosTheta);
  return (1.0 - g2) / (12.5663706 * pow(denom, 1.5));
}

fn dualLobeMie(cosTheta: f32, gFwd: f32) -> f32 {
  return 0.78 * henyeyGreenstein(cosTheta, gFwd) + 0.22 * henyeyGreenstein(cosTheta, -0.32);
}

fn h31(p: vec3f) -> f32 {
  var q = fract(p * vec3f(0.1031, 0.1030, 0.0973));
  q += dot(q, q.yxz + 33.33);
  return fract((q.x + q.y) * q.z);
}

fn vnoise3(p: vec3f) -> f32 {
  let i = floor(p);
  var f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(
      mix(h31(i + vec3f(0.0, 0.0, 0.0)), h31(i + vec3f(1.0, 0.0, 0.0)), f.x),
      mix(h31(i + vec3f(0.0, 1.0, 0.0)), h31(i + vec3f(1.0, 1.0, 0.0)), f.x),
      f.y
    ),
    mix(
      mix(h31(i + vec3f(0.0, 0.0, 1.0)), h31(i + vec3f(1.0, 0.0, 1.0)), f.x),
      mix(h31(i + vec3f(0.0, 1.0, 1.0)), h31(i + vec3f(1.0, 1.0, 1.0)), f.x),
      f.y
    ),
    f.z
  );
}

fn mistBanks(worldPos: vec3f, windXY: vec2f, t: f32, stormPower: f32) -> f32 {
  let wLen = max(length(windXY), 0.01);
  let wDir = windXY / wLen;
  let adv = vec3f(windXY * t * 0.45, t * 0.035);
  let warp = vnoise3(worldPos * 0.0028 - adv * 0.65) - 0.5;
  let pWarped = worldPos + vec3f(-wDir.y, wDir.x, 0.35) * (warp * mix(14.0, 64.0, stormPower));
  let large = vnoise3(pWarped * 0.0046 - adv);
  let wisp = vnoise3(pWarped * 0.0145 - adv * 1.95 + vec3f(11.3, 5.7, 2.9));
  let along = dot(worldPos.xy, wDir);
  let frontWave = 0.5 + 0.5 * sin(along * 0.013 - t * 0.44 + warp * 2.4);
  let baseBillow = clamp(0.46 + 0.62 * large + 0.26 * (wisp - 0.5), 0.22, 1.55);
  let stormBillow = mix(1.0, 0.52 + 0.96 * frontWave * (0.65 + 0.55 * large), stormPower);
  return clamp(baseBillow * stormBillow, 0.16, 2.15);
}

fn sampleWorldSdf(p: vec3f) -> f32 {
  let uvw = (p - U.sdfOrg.xyz) / max(U.sdfExt.xyz, vec3f(1.0));
  if (any(uvw < vec3f(0.005)) || any(uvw > vec3f(0.995))) { return 100.0; }
  let raw = textureSampleLevel(worldSdfT, linearS, uvw, 0.0).r;
  return mix(U.sdfOrg.w, U.sdfExt.w, raw);
}

fn sampleCsmVisibility(wp: vec3f) -> f32 {
  if ((u32(round(U.csmFlags.x)) & 1u) == 0u) { return 1.0; }
  for (var c = 0; c < 3; c++) {
    let p = (U.csmMatrices[c] * vec4f(wp, 1.0)).xyz;
    if (p.x > 0.01 && p.x < 0.99 && p.y > 0.01 && p.y < 0.99 && p.z > 0.0 && p.z < 1.0) {
      return textureSampleCompareLevel(csmMap, csmCmpS, p.xy, c, p.z - 0.0015);
    }
  }
  return 1.0;
}

fn sdfSunTransmittance(p: vec3f, sunDir: vec3f) -> f32 {
  if (U.windExtra.z < 0.5) { return 1.0; }
  var vis = 1.0;
  var dist = 12.0;
  for (var i = 0; i < 3; i++) {
    let h = sampleWorldSdf(p + sunDir * dist);
    vis = min(vis, smoothstep(-5.0, 12.0, h));
    dist *= 1.9;
  }
  return vis;
}

fn sliceDepth(slice: f32, slices: f32, nearZ: f32, farZ: f32) -> f32 {
  return nearZ * pow(farZ / max(nearZ, 0.1), slice / max(slices, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let W = u32(U.dimsCount.x);
  let H = u32(U.dimsCount.y);
  let D = u32(U.dimsCount.z);
  if (gid.x >= W || gid.y >= H || gid.z >= D) { return; }

  let uv = (vec2f(f32(gid.x), f32(gid.y)) + 0.5) / vec2f(f32(W), f32(H));
  // WebGPU clip space Y: top row gid.y=0 -> ndc.y=+1; bottom row -> ndc.y=-1.
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let farH = U.invViewProj * vec4f(ndc, 1.0, 1.0);
  let farW = farH.xyz / max(abs(farH.w), 1e-5);
  let rayDir = normalize(farW - U.cameraNear.xyz);

  // Temporal jitter inside slice to eliminate slice-staircasing in sharp god-ray shafts.
  let jitter = fract(52.9829189 * fract(dot(vec2f(gid.xy) + U.windExtra.w * 7.13, vec2f(0.06711056, 0.00583715))) + f32(gid.z) * 0.381966);
  let z0 = sliceDepth(f32(gid.z), f32(D), U.cameraNear.w, U.sunFar.w);
  let z1 = sliceDepth(f32(gid.z + 1u), f32(D), U.cameraNear.w, U.sunFar.w);
  let dist = mix(z0, z1, 0.25 + 0.50 * jitter);
  let worldPos = U.cameraNear.xyz + rayDir * dist;

  // World-locked temporal reprojection + 3D checkerboard temporal amortization:
  // On steady frames, alternate 50% of froxels reproject history directly (1 trilinear tap),
  // cutting 3D noise + CSM + SDF raymarch cost in half while preserving full temporal stability.
  let csmBits = u32(round(U.csmFlags.x));
  let checkerSkip = ((csmBits & 2u) != 0u) && (((gid.x + gid.y + gid.z + u32(U.windExtra.w)) & 1u) == 1u);
  let alpha = clamp(U.windExtra.y, 0.0, 0.90);
  var hasHist = false;
  var prevVal = vec4f(0.0);
  if (alpha > 0.001) {
    let prevClip = U.prevViewProj * vec4f(worldPos, 1.0);
    if (prevClip.w > U.cameraNear.w && prevClip.w < U.sunFar.w) {
      let prevNdc = prevClip.xy / prevClip.w;
      let prevUv = vec2f(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
      let nearZ = max(U.cameraNear.w, 0.1);
      let farZ = max(U.sunFar.w, nearZ + 1.0);
      let prevSlice = log(clamp(prevClip.w, nearZ, farZ) / nearZ) / log(farZ / nearZ);
      if (all(prevUv >= vec2f(0.0)) && all(prevUv <= vec2f(1.0)) && prevSlice >= 0.0 && prevSlice <= 1.0) {
        prevVal = textureSampleLevel(scatterPrev, linearS, vec3f(prevUv, prevSlice), 0.0);
        hasHist = true;
      }
    }
  }
  if (checkerSkip && hasHist) {
    textureStore(scatterOut, vec3i(gid), prevVal);
    return;
  }

  var airOpen = 1.0;
  if (U.windExtra.z > 0.5) {
    airOpen = smoothstep(-3.5, 5.5, sampleWorldSdf(worldPos));
  }

  let hAbove = max(0.0, worldPos.z - U.fogParams.z);
  let windXY = vec2f(U.fogTintWind.w, U.windExtra.x);
  let stormPower = clamp(U.stormExtra.x, 0.0, 1.0);
  let sMode = U.stormExtra.w;
  let billow = mistBanks(worldPos, windXY, U.fogParams.w, stormPower);
  let skirtScale = select(0.65, 1.18, sMode > 4.5);
  let skirtFall = select(0.045, 0.068, sMode > 4.5);
  let groundSkirt = 1.0 + stormPower * skirtScale * exp(-hAbove * skirtFall);
  var density = U.fogParams.x * exp(-hAbove * U.fogParams.y) * billow * groundSkirt * airOpen;

  // Dynamic motion wakes carve localized channels through low-lying mist & spindrift.
  let wakeN = u32(U.wakeMeta.x);
  var wakeCarve = 1.0;
  for (var wi = 0u; wi < 4u; wi++) {
    if (wi >= wakeN) { break; }
    let wk = U.wakes[wi];
    let dxy = length(worldPos.xy - wk.xy);
    let dz = abs(worldPos.z - wk.z);
    if (dxy < wk.w && dz < 26.0) {
      let radial = 1.0 - dxy / max(wk.w, 1.0);
      let vert = 1.0 - dz / 26.0;
      wakeCarve *= (1.0 - 0.58 * radial * radial * vert);
    }
  }
  density *= clamp(wakeCarve, 0.25, 1.0);

  let sunDir = normalize(U.sunFar.xyz);
  let phase = dualLobeMie(dot(rayDir, sunDir), U.sunColorG.w);
  // Real 3D shadow-mapped god rays: combine live 3-cascade CSM visibility, SDF shadow, and cloud breaks.
  let csmVis = sampleCsmVisibility(worldPos);
  let sdfVis = sdfSunTransmittance(worldPos, sunDir);
  let cloudCover = clamp(U.wakeMeta.y, 0.0, 1.0);
  let cloudBreak = mix(1.0, smoothstep(0.28, 0.78, vnoise3(vec3f((worldPos.xy + windXY * U.fogParams.w * 28.0) * 0.0012, 0.5))), cloudCover * 0.65);
  let sunVis = csmVis * mix(1.0, sdfVis, 0.65) * cloudBreak;

  let volcGlow = clamp(U.wakeMeta.z, 0.0, 1.0);
  let flashTint = mix(vec3f(0.74, 0.90, 1.32), vec3f(1.26, 0.62, 0.94), volcGlow);
  let flashBoost = flashTint * (U.stormExtra.z * (0.45 + 0.62 * billow));
  var boltColGlow = vec3f(0.0);
  if (U.boltColumn.w > 0.01) {
    let bdx = worldPos.xy - U.boltColumn.xy;
    let bRad = length(bdx);
    let bVert = smoothstep(U.boltColumn.z - 25.0, U.boltColumn.z + 15.0, worldPos.z);
    let bFall = exp(-bRad * 0.0095) * bVert;
    boltColGlow = flashTint * (U.boltColumn.w * bFall * 2.8);
  }
  let ashGlow = select(vec3f(0.0), vec3f(1.05, 0.24, 0.04) * (exp(-hAbove * 0.026) * max(stormPower, volcGlow * 0.65) * (0.55 + 0.55 * billow)), (sMode > 3.5 && sMode < 4.5) || volcGlow > 0.35);
  let ambWeight = U.csmFlags.z;
  let sunWeight = U.csmFlags.w * U.csmFlags.y;
  var scatter = U.fogTintWind.rgb * ambWeight + U.sunColorG.rgb * (phase * sunWeight * sunVis) + flashBoost + boltColGlow + ashGlow;

  let bCount = u32(U.dimsCount.w);
  var blastCarve = 1.0;
  for (var i = 0u; i < 8u; i++) {
    if (i >= bCount) { break; }
    let bp = U.blastPos[i];
    let toBlast = bp.xyz - worldPos;
    let bDist = length(toBlast);
    let fall = max(0.0, 1.0 - bDist * bp.w);
    if (fall > 0.0) {
      let bCos = dot(rayDir, toBlast / max(bDist, 0.001));
      let bPhase = 0.65 + 0.55 * dualLobeMie(bCos, 0.55);
      scatter += U.blastCol[i].rgb * (U.blastCol[i].w * fall * fall * bPhase);
      blastCarve *= (1.0 - 0.52 * fall * fall * fall);
    }
  }
  density *= clamp(blastCarve, 0.28, 1.0);

  let curVal = vec4f(scatter * density, density);
  let blended = select(curVal, mix(curVal, prevVal, alpha), hasHist);
  textureStore(scatterOut, vec3i(gid), blended);
}
`;

export const VOLUMETRIC_INTEGRATE_WGSL = /* wgsl */ `
${UNIFORM_STRUCT_WGSL}

@group(0) @binding(0) var<uniform> U: VolUniforms;
@group(0) @binding(1) var scatterIn: texture_3d<f32>;
@group(0) @binding(2) var integratedOut: texture_storage_3d<rgba16float, write>;

fn sliceDepth(slice: f32, slices: f32, nearZ: f32, farZ: f32) -> f32 {
  return nearZ * pow(farZ / max(nearZ, 0.1), slice / max(slices, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let W = u32(U.dimsCount.x);
  let H = u32(U.dimsCount.y);
  let D = u32(U.dimsCount.z);
  if (gid.x >= W || gid.y >= H) { return; }

  var accumLight = vec3f(0.0);
  var transmittance = 1.0;

  for (var z = 0u; z < D; z++) {
    let z0 = sliceDepth(f32(z), f32(D), U.cameraNear.w, U.sunFar.w);
    let z1 = sliceDepth(f32(z + 1u), f32(D), U.cameraNear.w, U.sunFar.w);
    let ds = max(0.01, z1 - z0);
    let sampleVal = textureLoad(scatterIn, vec3i(i32(gid.x), i32(gid.y), i32(z)), 0);
    let sigma = max(sampleVal.a, 0.000001);
    let sliceTrans = exp(-sigma * ds);
    let sliceLight = (sampleVal.rgb - sampleVal.rgb * sliceTrans) / sigma;
    accumLight += transmittance * sliceLight;
    transmittance *= sliceTrans;
    textureStore(integratedOut, vec3i(i32(gid.x), i32(gid.y), i32(z)), vec4f(accumLight, transmittance));
  }
}
`;

const IDENTITY_16 = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);

export class WebGpuVolumetricFog {
  constructor(device, opts = {}) {
    this.device = device;
    this.width = opts.width ?? VOLUMETRIC_DEFAULTS.width;
    this.height = opts.height ?? VOLUMETRIC_DEFAULTS.height;
    this.depth = opts.depth ?? VOLUMETRIC_DEFAULTS.depth;
    this.near = opts.near ?? VOLUMETRIC_DEFAULTS.near;
    this.far = opts.far ?? VOLUMETRIC_DEFAULTS.far;
    this.uniformData = new Float32Array(VOLUMETRIC_UNIFORM_BYTES / 4);
    this.enabled = false;
    this.disposed = false;
    this.ping = 0;
    this.frameIdx = 0;
    this.lastCamPos = new Float32Array(3);
    this.hasLastCam = false;
    this.sdfMeta = null;
    this.sdfView = null;
    this.csmView = null;
    this.prevVp = new Float32Array(16);
    this.hasPrevVp = false;
    this.init();
  }

  init() {
    const d = this.device;
    if (!d?.createComputePipeline) return;
    try {
      const B = GPUBufferUsage, T = GPUTextureUsage, C = GPUShaderStage.COMPUTE;
      this.uniformBuf = d.createBuffer({
        label: 'rt-vol-uniforms',
        size: VOLUMETRIC_UNIFORM_BYTES,
        usage: B.UNIFORM | B.COPY_DST
      });
      const texDesc = label => ({
        label,
        size: [this.width, this.height, this.depth],
        dimension: '3d',
        format: 'rgba16float',
        usage: T.STORAGE_BINDING | T.TEXTURE_BINDING | T.COPY_SRC
      });
      this.scatterTex = [d.createTexture(texDesc('rt-vol-scatter-a')), d.createTexture(texDesc('rt-vol-scatter-b'))];
      this.scatterViews = [this.scatterTex[0].createView(), this.scatterTex[1].createView()];
      this.integratedTex = d.createTexture(texDesc('rt-vol-integrated'));
      this.integratedView = this.integratedTex.createView();

      this.dummySdfTex = d.createTexture({
        label: 'rt-vol-dummy-sdf',
        size: [1, 1, 1],
        dimension: '3d',
        format: 'r8unorm',
        usage: T.TEXTURE_BINDING | T.COPY_DST
      });
      d.queue.writeTexture({ texture: this.dummySdfTex }, new Uint8Array([255]), { bytesPerRow: 1, rowsPerImage: 1 }, [1, 1, 1]);
      this.dummySdfView = this.dummySdfTex.createView();

      this.dummyCsmTex = d.createTexture({
        label: 'rt-vol-dummy-csm',
        size: [1, 1, 3],
        dimension: '2d',
        format: 'depth32float',
        usage: T.TEXTURE_BINDING | T.RENDER_ATTACHMENT
      });
      this.dummyCsmView = this.dummyCsmTex.createView({ dimension: '2d-array', arrayLayerCount: 3 });

      this.linearSampler = d.createSampler({ magFilter: 'linear', minFilter: 'linear' });
      this.csmCmpSampler = d.createSampler({ compare: 'less-equal', magFilter: 'linear', minFilter: 'linear' });

      this.injectBGL = d.createBindGroupLayout({
        label: 'rt-vol-inject-bgl',
        entries: [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          { binding: 1, visibility: C, storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '3d' } },
          { binding: 2, visibility: C, texture: { viewDimension: '3d', sampleType: 'float' } },
          { binding: 3, visibility: C, texture: { viewDimension: '3d', sampleType: 'float' } },
          { binding: 4, visibility: C, sampler: { type: 'filtering' } },
          { binding: 5, visibility: C, texture: { viewDimension: '2d-array', sampleType: 'depth' } },
          { binding: 6, visibility: C, sampler: { type: 'comparison' } }
        ]
      });
      this.injectPipe = d.createComputePipeline({
        label: 'rt-vol-inject',
        layout: d.createPipelineLayout({ label: 'rt-vol-inject-pl', bindGroupLayouts: [this.injectBGL] }),
        compute: { module: d.createShaderModule({ label: 'rt-vol-inject-wgsl', code: VOLUMETRIC_INJECT_WGSL }), entryPoint: 'main' }
      });

      this.integrateBGL = d.createBindGroupLayout({
        label: 'rt-vol-integrate-bgl',
        entries: [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          { binding: 1, visibility: C, texture: { viewDimension: '3d', sampleType: 'float' } },
          { binding: 2, visibility: C, storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '3d' } }
        ]
      });
      this.integratePipe = d.createComputePipeline({
        label: 'rt-vol-integrate',
        layout: d.createPipelineLayout({ label: 'rt-vol-integrate-pl', bindGroupLayouts: [this.integrateBGL] }),
        compute: { module: d.createShaderModule({ label: 'rt-vol-integrate-wgsl', code: VOLUMETRIC_INTEGRATE_WGSL }), entryPoint: 'main' }
      });

      this.rebuildBindGroups();
      this.enabled = true;
    } catch {
      this.dispose();
    }
  }

  rebuildBindGroups() {
    const d = this.device;
    const sdfView = this.sdfView || this.dummySdfView;
    const csmView = this.csmView || this.dummyCsmView;
    this.injectBG = [0, 1].map(cur =>
      d.createBindGroup({
        layout: this.injectBGL,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf } },
          { binding: 1, resource: this.scatterViews[cur] },
          { binding: 2, resource: this.scatterViews[1 - cur] },
          { binding: 3, resource: sdfView },
          { binding: 4, resource: this.linearSampler },
          { binding: 5, resource: csmView },
          { binding: 6, resource: this.csmCmpSampler }
        ]
      })
    );
    this.integrateBG = [0, 1].map(cur =>
      d.createBindGroup({
        layout: this.integrateBGL,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf } },
          { binding: 1, resource: this.scatterViews[cur] },
          { binding: 2, resource: this.integratedView }
        ]
      })
    );
  }

  setWorldSdf(sdfView, sdfMeta = null) {
    if (this.sdfView === (sdfView || null) && this.sdfMeta === (sdfMeta || null)) return;
    this.sdfView = sdfView || null;
    this.sdfMeta = sdfMeta || null;
    this.frameIdx = 0;
    this.hasPrevVp = false;
    if (this.enabled && !this.disposed) this.rebuildBindGroups();
  }

  setCsmView(csmView) {
    const next = csmView || null;
    if (this.csmView === next) return;
    this.csmView = next;
    if (this.enabled && !this.disposed) this.rebuildBindGroups();
  }

  dispatch(encoder, invViewProj, viewProj, camPos, opts = {}) {
    if (!this.enabled || this.disposed || !invViewProj || !viewProj) return false;
    const cx = camPos[0] ?? 0, cy = camPos[1] ?? 0, cz = camPos[2] ?? 0;
    let camCut = this.frameIdx === 0 || !this.hasLastCam || !this.hasPrevVp;
    if (!camCut) {
      const jump = Math.hypot(cx - this.lastCamPos[0], cy - this.lastCamPos[1], cz - this.lastCamPos[2]);
      if (jump > 65) camCut = true;
    }
    this.lastCamPos[0] = cx; this.lastCamPos[1] = cy; this.lastCamPos[2] = cz;
    this.hasLastCam = true;
    const temporalAlpha = camCut ? 0.0 : (opts.temporalAlpha ?? 0.72);
    const checkerOn = !camCut && temporalAlpha > 0.05 && opts.checkerboard !== false;

    const u = this.uniformData;
    u.set(invViewProj, 0);
    u.set(camCut ? viewProj : this.prevVp, 16);
    this.prevVp.set(viewProj);
    this.hasPrevVp = true;

    const csmMats = opts.csmMatrices;
    const csmActive = !!(opts.csmEnabled && this.csmView && csmMats && csmMats.length === 3);
    for (let i = 0; i < 3; i++) {
      const m = csmActive ? (csmMats[i]?.elements || csmMats[i]) : IDENTITY_16;
      u.set(m, 32 + i * 16);
    }

    u[80] = cx; u[81] = cy; u[82] = cz; u[83] = this.near;
    const sun = opts.sunDir || [0.4, -0.5, 0.75];
    u[84] = sun[0]; u[85] = sun[1]; u[86] = sun[2]; u[87] = this.far;
    const sc = opts.sunColor || [1.15, 1.05, 0.90];
    u[88] = sc[0]; u[89] = sc[1]; u[90] = sc[2]; u[91] = opts.mieG ?? 0.72;
    u[92] = opts.density ?? 0.00028;
    u[93] = opts.heightFalloff ?? 0.0095;
    u[94] = opts.baseHeight ?? 0;
    u[95] = opts.time ?? 0;
    const tint = opts.fogTint || [0.55, 0.66, 0.78];
    u[96] = tint[0]; u[97] = tint[1]; u[98] = tint[2]; u[99] = opts.windX ?? 0.25;
    const blasts = opts.blasts || [];
    u[100] = this.width; u[101] = this.height; u[102] = this.depth; u[103] = Math.min(8, blasts.length);
    u[104] = opts.windY ?? 0.10;
    u[105] = temporalAlpha;
    u[106] = this.sdfView && this.sdfMeta ? 1.0 : 0.0;
    u[107] = this.frameIdx++;

    if (this.sdfMeta) {
      u[108] = this.sdfMeta.origin[0]; u[109] = this.sdfMeta.origin[1]; u[110] = this.sdfMeta.origin[2]; u[111] = this.sdfMeta.sdfMin;
      u[112] = this.sdfMeta.extent[0]; u[113] = this.sdfMeta.extent[1]; u[114] = this.sdfMeta.extent[2]; u[115] = this.sdfMeta.sdfMax;
    } else {
      u[108] = u[109] = u[110] = 0; u[111] = -50;
      u[112] = u[113] = u[114] = 1; u[115] = 50;
    }

    for (let i = 0; i < 8; i++) {
      const b = blasts[i];
      const pOff = 116 + i * 4;
      const cOff = 148 + i * 4;
      if (b) {
        u[pOff] = b.x; u[pOff + 1] = b.y; u[pOff + 2] = b.z; u[pOff + 3] = 1 / Math.max(1, b.radius || 80);
        u[cOff] = b.r; u[cOff + 1] = b.g; u[cOff + 2] = b.b; u[cOff + 3] = b.intensity ?? 1.5;
      } else {
        u[pOff] = u[pOff + 1] = u[pOff + 2] = u[pOff + 3] = 0;
        u[cOff] = u[cOff + 1] = u[cOff + 2] = u[cOff + 3] = 0;
      }
    }

    const stormPower = Math.max(0, Math.min(1, opts.stormPower ?? 0));
    u[180] = stormPower;
    u[181] = opts.gustWave ?? 0.5;
    u[182] = opts.lightningFlash ?? 0;
    u[183] = opts.stormMode ?? 0;
    u[184] = (csmActive ? 1.0 : 0.0) + (checkerOn ? 2.0 : 0.0);
    u[185] = opts.shaftGain ?? (csmActive ? 1.55 : 1.0);
    u[186] = opts.ambientWeight ?? (0.28 + 0.28 * stormPower);
    u[187] = opts.sunWeight ?? (0.95 - 0.50 * stormPower);
    const bc = opts.boltColumn;
    if (bc && bc.flash > 0.01) {
      u[188] = bc.x; u[189] = bc.y; u[190] = bc.z; u[191] = bc.flash;
    } else {
      u[188] = u[189] = u[190] = u[191] = 0;
    }
    const wakes = opts.wakes || [];
    const wakeN = Math.min(4, wakes.length);
    for (let i = 0; i < 4; i++) {
      const wOff = 192 + i * 4;
      const wk = i < wakeN ? wakes[i] : null;
      if (wk) {
        u[wOff] = wk.x; u[wOff + 1] = wk.y; u[wOff + 2] = wk.z; u[wOff + 3] = Math.max(8, wk.radius || 22);
      } else {
        u[wOff] = u[wOff + 1] = u[wOff + 2] = u[wOff + 3] = 0;
      }
    }
    u[208] = wakeN;
    u[209] = Math.max(0, Math.min(1, opts.cloudCover ?? 0));
    u[210] = Math.max(0, Math.min(1, opts.volcanicGlow ?? 0));
    u[211] = 0;
    this.device.queue.writeBuffer(this.uniformBuf, 0, u);

    const cur = this.ping;
    this.ping = 1 - cur;
    const ts = opts.timestampWrites;

    const tw1 = ts?.('froxel-inject');
    const p1 = encoder.beginComputePass(tw1 ? { label: 'froxel-inject', timestampWrites: tw1 } : { label: 'froxel-inject' });
    p1.setPipeline(this.injectPipe);
    p1.setBindGroup(0, this.injectBG[cur]);
    p1.dispatchWorkgroups(Math.ceil(this.width / 8), Math.ceil(this.height / 8), this.depth);
    p1.end();

    const tw2 = ts?.('froxel-integrate');
    const p2 = encoder.beginComputePass(tw2 ? { label: 'froxel-integrate', timestampWrites: tw2 } : { label: 'froxel-integrate' });
    p2.setPipeline(this.integratePipe);
    p2.setBindGroup(0, this.integrateBG[cur]);
    p2.dispatchWorkgroups(Math.ceil(this.width / 8), Math.ceil(this.height / 8), 1);
    p2.end();
    return true;
  }

  dispose() {
    this.disposed = true;
    this.enabled = false;
    this.uniformBuf?.destroy();
    this.scatterTex?.[0]?.destroy();
    this.scatterTex?.[1]?.destroy();
    this.integratedTex?.destroy();
    this.dummySdfTex?.destroy();
    this.dummyCsmTex?.destroy();
    this.uniformBuf = this.scatterTex = this.integratedTex = this.dummySdfTex = this.dummyCsmTex = null;
    this.injectBG = this.integrateBG = null;
  }
}
