// Directional shadows in a single 2x2 atlas. Like the sky and fog systems,
// sunDir points from the receiver toward the sun (not along the light rays).
import { Vector3 } from './math_ext.mjs';
import { LIGHT_FLOATS, MATRICES } from './renderer_common.mjs';
import { forwardBindings, forwardShader } from './webgpu_forward_pbr.mjs';

export const CSM_MAX_CASCADES = 4;
export const CSM_UNIFORM_FLOATS = 80;

function checkCount(count) {
  if (!Number.isInteger(count) || count < 1 || count > CSM_MAX_CASCADES) {
    throw new RangeError('CSM requires 1 to 4 cascades');
  }
}

function checkTileSize(size) {
  if (!Number.isInteger(size) || size < 2) throw new RangeError('Invalid CSM tile size');
}

function writeSplits(out, near, far, count, lambda, maxDistance) {
  const end = Math.min(far, maxDistance);
  if (!(near >= 0 && near < end && Number.isFinite(end) && lambda >= 0 && lambda <= 1)) {
    throw new RangeError('Invalid CSM depth range or split weight');
  }
  // Logarithmic spacing is undefined for an orthographic near plane at zero.
  if (near === 0) lambda = 0;
  for (let i = 1; i < count; i++) {
    const t = i / count;
    const linear = near + (end - near) * t;
    const logarithmic = near > 0 ? near * Math.pow(end / near, t) : linear;
    out[i - 1] = linear + (logarithmic - linear) * lambda;
  }
  return out.fill(end, count - 1);
}

/** Positive view-space end depths. Unused lanes repeat the last split. */
export function computeCascadeSplits(near, far, cascadeCount = 4, lambda = 0.75, maxDistance = 200) {
  checkCount(cascadeCount);
  return writeSplits(new Float32Array(4), near, far, cascadeCount, lambda, maxDistance);
}

// Synchronous scratch only; no returned matrix aliases this working set.
const corners = Array.from({ length: 8 }, () => new Vector3());
const center = new Vector3(), sun = new Vector3(), right = new Vector3(), up = new Vector3();

function fitCascade(camera, sunDir, near, far, size, m) {
  if (sunDir.x !== undefined) sun.copy(sunDir);
  else sun.fromArray(sunDir);
  const length = sun.length();
  if (!(length > 0 && Number.isFinite(length))) throw new RangeError('Invalid CSM light direction');
  sun.divideScalar(length);
  if (Math.abs(sun.y) > 0.999) up.set(0, 0, 1);
  else up.set(0, 1, 0);
  right.crossVectors(up, sun).normalize();
  up.crossVectors(sun, right);

  // Project the two *view depths*, not the camera's clip endpoints. This also
  // handles off-axis lenses, orthographic cameras and either clip convention.
  const p = camera.projectionMatrix.elements;
  center.set(0, 0, 0);
  for (let i = 0; i < 8; i++) {
    const d = i < 4 ? near : far;
    const z = (p[14] - d * p[10]) / (p[15] - d * p[11]);
    corners[i].set(i & 1 ? 1 : -1, i & 2 ? 1 : -1, z).unproject(camera);
    center.add(corners[i]);
  }
  center.multiplyScalar(1 / 8);
  let radiusSq = 0;
  for (const corner of corners) radiusSq = Math.max(radiusSq, center.distanceToSquared(corner));

  // A sphere, unlike a light-space AABB, doesn't breathe as the camera turns.
  // Add a texel of padding to keep the extreme corners inside after rounding.
  const radius = Math.fround(Math.sqrt(radiusSq)) * (1 + 2 / size);
  const texelSize = 2 * radius / size;
  const scale = 1 / radius;
  const x = Math.round(center.dot(right) / texelSize);
  const y = Math.round(center.dot(up) / texelSize);
  const z = Math.round(center.dot(sun) / texelSize);

  // Fold the snapped view translation into a column-major orthographic VP.
  // Z spans 4R to admit casters beyond the receiver sphere, nearer sun = 0.
  m[0] = right.x * scale; m[4] = right.y * scale; m[8] = right.z * scale; m[12] = (0 - 2 * x) / size;
  m[1] = up.x * scale;    m[5] = up.y * scale;    m[9] = up.z * scale;    m[13] = (0 - 2 * y) / size;
  m[2] = -sun.x * scale / 4; m[6] = -sun.y * scale / 4; m[10] = -sun.z * scale / 4; m[14] = 0.5 + z / (2 * size);
  m[3] = m[7] = m[11] = 0; m[15] = 1;
  return texelSize;
}

/** Use current camera matrices. Returns the supplied Matrix4 or typed array. */
export function computeStabilizedCascadeMatrix(camera, sunDir, nearSplit, farSplit, tileSize, outMat = new Float32Array(16)) {
  checkTileSize(tileSize);
  if (!(nearSplit >= 0 && nearSplit < farSplit && Number.isFinite(farSplit))) {
    throw new RangeError('Invalid CSM split interval');
  }
  const elements = outMat.elements ?? outMat;
  if (elements.length < 16) throw new RangeError('CSM matrix needs 16 elements');
  fitCascade(camera, sunDir, nearSplit, farSplit, tileSize, elements);
  return outMat;
}

// Precompute the golden-angle spiral. Rotating this basis once per pixel avoids
// evaluating sin/cos for every tap. Scale the first N points by 1/sqrt(N).
const vogelDisk = Array.from({ length: 16 }, (_, i) => {
  const angle = i * Math.PI * (3 - Math.sqrt(5));
  const radius = Math.sqrt(i + 0.5);
  return `vec2f(${(Math.cos(angle) * radius).toFixed(9)}, ${(Math.sin(angle) * radius).toFixed(9)})`;
});

export const CSM_SHADOW_WGSL = /* wgsl */ `
struct CsmUniforms {
  lightVP: array<mat4x4f, 4>,
  splits: vec4f,
  texelSizes: vec4f,
  params: vec4f,     // count, tile size, depth bias, world normal bias
  pcssParams: vec4f, // PCSS enabled, angular light size, blend fraction, strength
}

fn ignNoise(pixelPos: vec2f) -> f32 {
  return fract(52.9829189 * fract(dot(floor(pixelPos), vec2f(0.06711056, 0.00583715))));
}

const CSM_VOGEL = array<vec2f, 16>(${vogelDisk.join(',\n  ')});
fn csmVogelDisk(i: u32, rotation: vec2f) -> vec2f {
  let p = CSM_VOGEL[i];
  return p.x * rotation + p.y * vec2f(-rotation.y, rotation.x);
}

fn csmVisibility(index: u32, pos: vec3f, rotation: vec2f, csm: CsmUniforms,
                 csmTex: texture_depth_2d, csmSampler: sampler_comparison) -> f32 {
  let q = csm.lightVP[index] * vec4f(pos, 1.0);
  if (any(abs(q.xy) > vec2f(1.0)) || q.z <= 0.0 || q.z >= 1.0) { return 1.0; }
  let receiver = q.z - csm.params.z;
  let atlasSize = 2.0 * csm.params.y;
  let tileMin = 0.5 * vec2f(vec2u(index & 1u, index >> 1u));
  let tileMax = tileMin + vec2f(0.5);
  let halfTexel = vec2f(0.5 / atlasSize);
  let lo = tileMin + halfTexel;
  let hi = tileMax - halfTexel;
  let uv = tileMin + (q.xy * vec2f(0.25, -0.25) + vec2f(0.25));
  var radius = 1.5;
  var taps = 9u;
  if (csm.pcssParams.x > 0.5) {
    // The orthographic depth span is 4R. A directional light's penumbra
    // grows with the world-space gap, not with distance from a point light.
    let texelSize = csm.texelSizes[index];
    let depthSpan = atlasSize * texelSize;
    let lightSize = csm.pcssParams.y;
    let searchRadius = clamp(receiver * depthSpan * lightSize / texelSize, 1.0, 12.0);
    let searchScale = searchRadius * inverseSqrt(8.0) / atlasSize;
    var blockerSum = 0.0;
    var blockers = 0u;
    for (var i = 0u; i < 8u; i++) {
      let sampleUv = clamp(uv + csmVogelDisk(i, rotation) * searchScale, lo, hi);
      let depth = textureLoad(csmTex, vec2i(sampleUv * atlasSize), 0);
      if (depth < receiver) { blockerSum += depth; blockers++; }
    }
    if (blockers == 0u) { return 1.0; }
    let averageBlocker = blockerSum / f32(blockers);
    let penumbra = (receiver - averageBlocker) * depthSpan * lightSize;
    radius = clamp(penumbra / texelSize, 1.0, 32.0);
    taps = 16u;
  }
  let filterScale = radius * inverseSqrt(f32(taps)) / atlasSize;
  var visibility = 0.0;
  for (var i = 0u; i < taps; i++) {
    let sampleUv = clamp(uv + csmVogelDisk(i, rotation) * filterScale, lo, hi);
    visibility += textureSampleCompareLevel(csmTex, csmSampler, sampleUv, receiver);
  }
  return visibility / f32(taps);
}

fn sampleCsmShadow(worldPos: vec3f, worldNormal: vec3f, viewDepth: f32, pixelPos: vec2f,
                   csm: CsmUniforms, csmTex: texture_depth_2d, csmSampler: sampler_comparison) -> f32 {
  let count = u32(csm.params.x);
  if (viewDepth < 0.0 || viewDepth > csm.splits[count - 1u] || csm.pcssParams.w <= 0.0) { return 1.0; }
  var index = 0u;
  var start = 0.0;
  while (index + 1u < count && viewDepth > csm.splits[index]) {
    start = csm.splits[index];
    index++;
  }
  let angle = 6.283185307 * ignNoise(pixelPos);
  let rotation = vec2f(cos(angle), sin(angle));
  let pos = worldPos + worldNormal * csm.params.w;
  var visibility = csmVisibility(index, pos, rotation, csm, csmTex, csmSampler);
  let end = csm.splits[index];
  let blendStart = end - (end - start) * csm.pcssParams.z;
  if (viewDepth > blendStart && blendStart < end) {
    // Fade the final cascade to fully lit instead of popping at maxDistance.
    var nextVisibility = 1.0;
    if (index + 1u < count) {
      nextVisibility = csmVisibility(index + 1u, pos, rotation, csm, csmTex, csmSampler);
    }
    visibility = mix(visibility, nextVisibility, smoothstep(blendStart, end, viewDepth));
  }
  return mix(1.0, visibility, csm.pcssParams.w);
}`;

export class CascadedShadowSystem {
  static enable(renderer, options) {
    const system = new this(renderer.device, options);
    system.init();
    return renderer.csm = system;
  }
  _forwardBindings = forwardBindings;
  _forwardShader = forwardShader;
  _shadowWGSL = CSM_SHADOW_WGSL;

  // Reuse the renderer's depth pipeline, including morphs, skinning and alpha
  // tests. The atlas replaces the legacy map, so only the primary sun is marked.
  _fit({data,faces},camera) {
    if (!this.device) return;
    for (let light=0;light<data[39];light++) {
      const offset = 44+light*LIGHT_FLOATS;
      if (data[offset+3]!==0) continue;
      const direction = data.subarray(offset,offset+3);
      if (!direction.some(Boolean)) continue;
      const tiles = this.update(camera,direction);
      faces.length = 0;
      for (let j=0;j<data[39];j++) data[44+j*LIGHT_FLOATS+14] = +(j===light);
      for (const {x,y,width,viewProj} of tiles) {
        const index = faces.length;
        data.set(viewProj,MATRICES+index*16);
        faces.push({index,light,x,y,size:width});
      }
      return this;
    }
  }

  constructor(device, {
    cascades = 4, tileSize = 1024, maxDistance = 200, lambda = 0.75, pcss = true,
    lightSize = 0.04, bias = 0.0008, normalBias = 0.025, blendFraction = 0.12, strength = 1
  } = {}) {
    checkCount(cascades);
    checkTileSize(tileSize);
    Object.assign(this, { device, cascades, tileSize, maxDistance, lambda, pcss, lightSize,
      bias, normalBias, blendFraction, strength });
    this.atlasTex = this.atlasView = this.sampler = this.uniformBuffer = null;
    this.uniformData = new Float32Array(CSM_UNIFORM_FLOATS);
    this._splits = this.uniformData.subarray(64, 68);
    this.viewports = Array.from({ length: cascades }, (_, i) => ({
      x: (i & 1) * tileSize, y: (i >> 1) * tileSize, width: tileSize, height: tileSize,
      viewProj: this.uniformData.subarray(i * 16, i * 16 + 16)
    }));
  }

  init() {
    if (!this.device || this.atlasTex) return;
    const size = 2 * this.tileSize;
    try {
      this.atlasTex = this.device.createTexture({
        label: 'csm-atlas', size: [size, size], format: 'depth32float',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING
      });
      this.atlasView = this.atlasTex.createView();
      this.uniformBuffer = this.device.createBuffer({
        label: 'csm-uniforms', size: this.uniformData.byteLength,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
      });
      this.sampler = this.device.createSampler({
        label: 'csm-compare', compare: 'less-equal', minFilter: 'nearest', magFilter: 'nearest'
      });
    } catch (error) {
      this.dispose();
      throw error;
    }
  }

  /** Viewports and their matrix views are reused and updated in place each frame. */
  update(camera, lightDirection) {
    const u = this.uniformData;
    const splits = writeSplits(this._splits, camera.near, camera.far, this.cascades, this.lambda, this.maxDistance);
    const blend = Math.max(0, Math.min(1, this.blendFraction));
    for (let i = 0; i < this.cascades; i++) {
      // Fit the next map across the full transition sampled by the shader.
      const end = i ? splits[i - 1] : camera.near;
      const start = i > 1 ? splits[i - 2] : 0;
      const near = Math.max(camera.near, end - (end - start) * blend);
      u[68 + i] = fitCascade(camera, lightDirection, near, splits[i], this.tileSize, this.viewports[i].viewProj);
    }
    u[72] = this.cascades; u[73] = this.tileSize; u[74] = this.bias; u[75] = this.normalBias;
    u[76] = this.pcss ? 1 : 0; u[77] = this.lightSize; u[78] = blend; u[79] = Math.max(0, Math.min(1, this.strength));
    this.init();
    if (this.device) this.device.queue.writeBuffer(this.uniformBuffer, 0, u);
    return this.viewports;
  }

  dispose() {
    this.atlasTex?.destroy();
    this.uniformBuffer?.destroy();
    this.atlasTex = this.atlasView = this.sampler = this.uniformBuffer = null;
  }
}
