// Local-space emitters, ordered update modules and camera-facing unit quads.
// Compute mode uploads births only; the vertex shader consumes the same GPU
// records as the integration pass. No particle positions are read back.
import {BufferAttribute, BufferGeometry, Color, DoubleSide, InstancedBufferAttribute, InstancedBufferGeometry,
  Mesh, ShaderMaterial, Vector3} from './scene.impl.mjs';
import {bloodEngine as attachedBlood} from './engine_abi.mjs';

const mix = (a,b,t) => a+(b-a)*t;
const rgba = c => Array.isArray(c) || ArrayBuffer.isView(c) ? [c[0],c[1],c[2],c[3] ?? 1] : [...new Color(c).toArray(),1];
const range = (v,rng) => typeof v==='number' ? v : mix(v[0],v[1],rng());

export class ConeEmitter {
  constructor({origin=new Vector3(),angle=.25,speed=1,lifetime=1,size=.1,color=0xffffff}={}) {
    Object.assign(this,{origin,angle,speed,lifetime,size,color:rgba(color)});
  }
  emit(p,rng) {
    const phi = rng()*2*Math.PI, y = mix(1,Math.cos(this.angle),rng()), r = Math.sqrt(Math.max(0,1-y*y));
    p.velocity.set(r*Math.cos(phi),y,r*Math.sin(phi)); p.position.copy(this.origin);
    if (this.radius) p.position.add(p.velocity.clone().multiplyScalar(this.radius*Math.cbrt(rng())));
    p.velocity.multiplyScalar(range(this.speed,rng));
    p.age = 0; p.lifetime = range(this.lifetime,rng); p.size = range(this.size,rng);
    p.color.set(this.color);
  }
}
export class SphereEmitter extends ConeEmitter {
  constructor({radius=1,...opts}={}) { super({...opts,angle:Math.PI}); this.radius = radius; }
}

// Modules provide both a CPU operation and a WGSL expression. 'param' adds
// one aligned vec4 to the per-dispatch uniform block, not a shader variant.
export class GravityModule {
  constructor(gravity=new Vector3(0,-9.81,0)) { this.gravity = gravity; }
  update(p,dt) { for (const k of ['x','y','z']) p.velocity[k] += dt*this.gravity[k]; }
  wgsl(param) { return `v += ${param(...this.gravity.toArray())}.xyz * dt;`; }
}
export class DragModule {
  constructor(drag=.1) { this.drag = drag; }
  update(p,dt) { p.velocity.multiplyScalar(1/(1+dt*this.drag)); }
  wgsl(param) { return `v /= 1.0 + dt * ${param(this.drag)}.x;`; }
}
export class TurbulenceModule {
  constructor(strength=1) { this.strength = strength; }
  update(p,dt,time) {
    const {x,y,z} = p.position, f = this.strength*dt;
    p.velocity.x -= f*Math.sin(y+time); p.velocity.y -= f*Math.sin(z+time); p.velocity.z -= f*Math.sin(x+time);
  }
  wgsl(param) { return `v -= sin(pos.yzx + vec3f(time)) * (dt * ${param(this.strength)}.x);`; }
}
export class ColorOverLifeModule {
  constructor(start=[1,1,1,1],end=[1,1,1,0]) { this.start = rgba(start); this.end = rgba(end); }
  update(p) { for (let i=0;i<4;i++) p.color[i] = mix(this.start[i],this.end[i],p.age/p.lifetime); }
  wgsl(param) { return `p.tint = mix(${param(...this.start)}, ${param(...this.end)}, u);`; }
}
export class SizeOverLifeModule {
  constructor(start=.1,end=0) { this.start = start; this.end = end; }
  update(p) { p.size = mix(this.start,this.end,p.age/p.lifetime); }
  wgsl(param) { const data = param(this.start,this.end); return `p.style.x = mix(${data}.x, ${data}.y, u);`; }
}

export class VfxGraph {
  constructor({emitter=new ConeEmitter(),modules=[],emissionRate=10,burstCount=0}={}) {
    Object.assign(this,{emitter,modules:[...modules],emissionRate,burstCount});
  }
  add(module) { this.modules.push(module); return this; }
}

const record = 'struct Particle { posAge:vec4f, velLife:vec4f, tint:vec4f, style:vec4f }';
function kernel(modules,dt,time) {
  const params = [dt,time,0,0];
  const param = (x=0,y=0,z=0,w=0) => {
    const index = params.length/4; params.push(x,y,z,w); return `params[${index}]`;
  };
  const body = modules.map(m => m.wgsl(param)).join('\n');
  const wgsl = `${record}
    @group(0) @binding(0) var<storage,read_write> pool:array<Particle>;
    @group(0) @binding(1) var<uniform> params:array<vec4f,${params.length/4}>;
    @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u) {
      if (id.x >= arrayLength(&pool)) { return; }
      var p = pool[id.x];
      if (p.velLife.w <= 0.0) { return; }
      let dt = params[0].x; let time = params[0].y;
      let age = p.posAge.w + dt;
      if (age >= p.velLife.w) {
        pool[id.x].style.x = 0.0; pool[id.x].velLife.w = 0.0; return;
      }
      let u = age / p.velLife.w;
      let pos = p.posAge.xyz; var v = p.velLife.xyz;
      ${body}
      p.posAge = vec4f(pos + v * dt, age);
      p.velLife = vec4f(v, p.velLife.w);
      pool[id.x] = p;
    }`;
  return {wgsl,data:Float32Array.from(params)};
}

function billboard(compute) {
  return new ShaderMaterial({transparent:true,depthWrite:false,side:DoubleSide,
    uniforms:compute ? {pool:{value:null}} : {},
    vertexShader:`attribute vec4 centerSize; attribute vec4 tint; varying vec4 ink;
      void main(){vec4 eye=modelViewMatrix*vec4(centerSize.xyz,1.);
        eye.xy+=position.xy*centerSize.w; gl_Position=projectionMatrix*eye; ink=tint;}`,
    fragmentShader:'varying vec4 ink; void main(){gl_FragColor=ink;}',
    wgsl:`struct Camera { projectionMatrix:mat4x4f, modelViewMatrix:mat4x4f }
      @group(0) @binding(0) var<uniform> camera:Camera;
      ${compute ? record+' @group(0) @binding(1) var<storage,read> pool:array<Particle>;' : ''}
      struct Out { @builtin(position) p:vec4f, @location(0) ink:vec4f }
      @vertex fn vs(@location(0) position:vec3f, ${compute ? '@builtin(instance_index) id:u32' :
        '@location(1) centerSize:vec4f, @location(2) tint:vec4f'}) -> Out {
        ${compute ? 'let p = pool[id]; let centerSize = vec4f(p.posAge.xyz,p.style.x); let tint = p.tint;' : ''}
        let eye = camera.modelViewMatrix * vec4f(centerSize.xyz,1);
        return Out(camera.projectionMatrix * (eye + vec4f(position.xy*centerSize.w,0,0)), tint);
      }
      @fragment fn fs(i:Out) -> @location(0) vec4f { return i.ink; }`});
}

function quad(capacity,compute) {
  const g = new InstancedBufferGeometry().setAttribute('position',new BufferAttribute(
    Float32Array.of(-.5,-.5,0, .5,-.5,0, .5,.5,0, -.5,.5,0),3)).setIndex([0,1,2,0,2,3]);
  if (!compute) for (const name of ['centerSize','tint']) {
    g.setAttribute(name,new InstancedBufferAttribute(new Float32Array(4*capacity),4));
  }
  g.instanceCount = 0; return g;
}
const particle = () => ({position:new Vector3(),velocity:new Vector3(),color:new Float32Array(4)});

export class ParticleSystem extends Mesh {
  constructor({capacity=1024,useCompute=false,renderer=null,seed=1,graph,...opts}={}) {
    if (!Number.isSafeInteger(capacity) || capacity<1) throw new RangeError('Invalid particle capacity');
    super(quad(capacity,useCompute),billboard(useCompute));
    this.graph = graph ?? new VfxGraph(opts);
    Object.assign(this,{capacity,useCompute,renderer,seed});
    this.frustumCulled = false; this.time = this.carry = 0;
    this.pending = this.graph.burstCount; this.particles = []; this.free = [];
    this.random = () => {
      this.seed = (Math.imul(this.seed,1664525)+1013904223)>>>0;
      return (this.seed>>>8)/16777216;
    };
    if (useCompute) {
      this.ages = new Float32Array(capacity); this.life = new Float32Array(capacity);
      this.births = new Float32Array(capacity*16); this.scratch = particle(); this.highWater = 0;
    }
  }
  // Queued bursts join continuous births at the beginning of the next update.
  burst(count=1) { this.pending += Math.max(0,Math.floor(count)); return this; }
  update(dt,renderer=this.renderer) {
    if (!(dt>=0 && Number.isFinite(dt))) throw new RangeError('Invalid particle delta');
    if (this.useCompute && !renderer?.device) throw new Error('Compute particles require a WebGPU renderer');
    this.time += dt;
    this.carry += Math.max(0,this.graph.emissionRate)*dt;
    const whole = Math.floor(this.carry), births = Math.min(this.capacity,this.pending+whole);
    this.carry -= whole; this.pending = 0;
    if (this.useCompute) this._dispatch(renderer,births,Math.fround(dt));
    else this._cpu(births,dt);
    return this;
  }
  step(dt,renderer) { return this.update(dt,renderer); }
  _cpu(births,dt) {
    const {particles,geometry,graph} = this;
    for (let i=0;i<births && particles.length<this.capacity;i++) {
      const p = this.free.pop() ?? particle(); graph.emitter.emit(p,this.random); particles.push(p);
    }
    const {centerSize,tint} = geometry.attributes;
    for (let i=0;i<particles.length;) {
      const p = particles[i]; p.age += dt;
      if (p.age>=p.lifetime) {
        this.free.push(p); const last = particles.pop();
        if (i<particles.length) particles[i] = last;
        continue;
      }
      for (const m of graph.modules) m.update(p,dt,this.time);
      p.position.x += p.velocity.x*dt; p.position.y += p.velocity.y*dt; p.position.z += p.velocity.z*dt;
      p.position.toArray(centerSize.array,4*i); centerSize.array[4*i+3] = p.size;
      tint.array.set(p.color,4*i); i++;
    }
    geometry.instanceCount = particles.length;
    if (particles.length) for (const attr of [centerSize,tint]) {
      attr.updateRanges = [{start:0,count:4*particles.length}]; attr.needsUpdate = true;
    }
  }
  _dispatch(renderer,births,dt) {
    const impl = renderer.impl ?? renderer;
    if (this.owner && this.owner!==impl) throw new Error('Compute storage belongs to another renderer');
    const ownFrame = !impl._inFrame;
    if (ownFrame) renderer.beginFrame();
    try {
      if (!this.buffer) {
        this.owner = impl;
        const buffer = this.buffer = renderer.createStorageBuffer(this.births.byteLength);
        this.material.uniforms.pool.value = buffer;
        this.material.onDispose(impl,() => buffer.destroy());
      }
      // Mirror age only, using the same f32 rounding as WGSL. Dead slots
      // draw degenerate quads until reused. Upload contiguous runs of births.
      let start = -1;
      for (let i=0;i<this.capacity;i++) {
        if (births && !this.life[i]) {
          if (start<0) start = i;
          const p = this.scratch, offset = i*16;
          this.graph.emitter.emit(p,this.random);
          p.position.toArray(this.births,offset); p.velocity.toArray(this.births,offset+4);
          this.births[offset+7] = this.life[i] = Math.max(0,p.lifetime);
          this.births.set(p.color,offset+8); this.births[offset+12] = this.life[i] ? p.size : 0;
          this.ages[i] = 0; this.highWater = Math.max(this.highWater,i+1); births--;
        } else if (start>=0) {
          renderer.writeBuffer(this.buffer,this.births.subarray(start*16,i*16),start*64); start = -1;
        }
        if (!births && start<0) break;
      }
      if (start>=0) renderer.writeBuffer(this.buffer,this.births.subarray(start*16),start*64);
      if (!this.highWater) return;
      const {wgsl,data} = kernel(this.graph.modules,dt,this.time);
      renderer.dispatchCompute({wgsl,bindings:[{binding:0,resource:{buffer:this.buffer}},{binding:1,resource:data}],
        workgroups:[Math.ceil(this.highWater/64),1,1]});
      for (let i=0;i<this.highWater;i++) if (this.life[i]) {
        this.ages[i] += dt;
        if (this.ages[i]>=this.life[i]) this.life[i] = 0;
      }
      while (this.highWater && !this.life[this.highWater-1]) this.highWater--;
      this.geometry.instanceCount = this.highWater;
    } finally { if (ownFrame) renderer.endFrame(); }
  }
  dispose() { this.geometry.dispose(); this.material.dispose(); }
}

// ============================================================================
// Phase 4: Pure-Blood World VFX — Terrain-Conforming Decals & Camera-Facing 3D Ribbons
// Cleanly adapted from MIT jonathanperis/fletch@v0.1.0-beta.18 (decal.blood, trails3d.blood).
// Uses Blood WASM SIMD (`blood_decal_build_terrain_mesh`, `blood_ribbon3d_build_mesh`)
// when initialized, with exact bit-faithful pure-JS fallback.
// ============================================================================

const MAX_DECALS_CAP = 512;
const MAX_TRAIL_POINTS = 1024;
const DECAL_STRIDE = 14;
const RIBBON_STRIDE = 9;
const VFX_VERTEX_STRIDE = 12;

function resolveVfxBlood(custom, exportName) {
  if (custom === null) return null;
  const w = custom !== undefined ? custom : attachedBlood;
  return w && typeof w[exportName] === 'function' && typeof w.blood_alloc === 'function' ? w : null;
}

function readVfxVec3(v, dx = 0, dy = 0, dz = 0) {
  if (!v) return [dx, dy, dz];
  return Array.isArray(v) || ArrayBuffer.isView(v)
    ? [v[0] ?? dx, v[1] ?? dy, v[2] ?? dz]
    : [v.x ?? dx, v.y ?? dy, v.z ?? dz];
}

function withBloodSlabs(w, byteSizes, fn) {
  const slabs = [];
  try {
    for (const raw of byteSizes) {
      const size = Math.max(16, (raw + 15) & ~15);
      const ptr = w.blood_alloc(size, 16) >>> 0;
      if (!ptr) throw new Error(`Failed to allocate ${size} bytes in Blood WASM`);
      slabs.push({ ptr, size });
    }
    return fn(slabs);
  } finally {
    for (let i = slabs.length - 1; i >= 0; i--) {
      w.blood_free(slabs[i].ptr, slabs[i].size);
    }
  }
}

function avDot(ax, ay, az, bx, by, bz) { return ax * bx + ay * by + az * bz; }
function avFits(x, y, z) { return Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z); }
function avUnit(x, y, z, fx, fy, fz) {
  const l2 = x * x + y * y + z * z;
  if (!(l2 > 1e-24) || !Number.isFinite(l2)) return [fx, fy, fz];
  const inv = 1 / Math.sqrt(l2);
  return [x * inv, y * inv, z * inv];
}

function jsHeightfieldVertexNormal(h, k, x, cols, end, cell) {
  const left = x > 0 && k > 0;
  const right = x + 1 < cols && k + 1 < end;
  const down = k >= cols;
  const up = k < end - cols;
  const l = left ? h[k - 1] : h[k];
  const r = right ? h[k + 1] : h[k];
  const d = down ? h[k - cols] : h[k];
  const u = up ? h[k + cols] : h[k];
  const dx = (l - r) / (left && right ? 2 * cell : cell);
  const dz = (d - u) / (down && up ? 2 * cell : cell);
  const inv = 1 / Math.sqrt(dx * dx + 1 + dz * dz);
  return [dx * inv, inv, dz * inv];
}

function jsHeightfieldSample(h, cols, rows, gx, gz, cell) {
  const x = Math.min(Math.max(gx, 0), cols - 1);
  const z = Math.min(Math.max(gz, 0), rows - 1);
  const ix = x >= cols - 1 ? cols - 2 : Math.floor(x);
  const iz = z >= rows - 1 ? rows - 2 : Math.floor(z);
  const fx = x - ix, fz = z - iz;
  const a = iz * cols + ix, d = a + cols, end = rows * cols;
  const top = h[a] * (1 - fx) + h[a + 1] * fx;
  const bot = h[d] * (1 - fx) + h[d + 1] * fx;
  const na = jsHeightfieldVertexNormal(h, a, ix, cols, end, cell);
  const nb = jsHeightfieldVertexNormal(h, a + 1, ix + 1, cols, end, cell);
  const nd = jsHeightfieldVertexNormal(h, d, ix, cols, end, cell);
  const ne = jsHeightfieldVertexNormal(h, d + 1, ix + 1, cols, end, cell);
  const ntx = na[0] + (nb[0] - na[0]) * fx;
  const nty = na[1] + (nb[1] - na[1]) * fx;
  const ntz = na[2] + (nb[2] - na[2]) * fx;
  const nsx = nd[0] + (ne[0] - nd[0]) * fx;
  const nsy = nd[1] + (ne[1] - nd[1]) * fx;
  const nsz = nd[2] + (ne[2] - nd[2]) * fx;
  const bx = ntx + (nsx - ntx) * fz;
  const by = nty + (nsy - nty) * fz;
  const bz = ntz + (nsz - ntz) * fz;
  const [nx, ny, nz] = avUnit(bx, by, bz, bx, by, bz);
  return { height: top * (1 - fz) + bot * fz, nx, ny, nz };
}

function writeVfxVertex(dst, at, px, py, pz, nx, ny, nz, u, v, r, g, b, a) {
  dst[at] = Math.fround(px); dst[at + 1] = Math.fround(py); dst[at + 2] = Math.fround(pz);
  dst[at + 3] = Math.fround(nx); dst[at + 4] = Math.fround(ny); dst[at + 5] = Math.fround(nz);
  dst[at + 6] = Math.fround(u); dst[at + 7] = Math.fround(v);
  dst[at + 8] = Math.fround(r); dst[at + 9] = Math.fround(g); dst[at + 10] = Math.fround(b); dst[at + 11] = Math.fround(a);
}

function jsBuildTerrainDecals(decals, n, heights, cols, rows, originX, originZ, cellSize, yBias, maxSlopeCos, outVerts, outIndices) {
  if (cols < 2 || rows < 2 || heights.length < cols * rows || !Number.isFinite(cellSize) || cellSize <= 0 ||
      !Number.isFinite(originX) || !Number.isFinite(originZ) || !Number.isFinite(maxSlopeCos) ||
      decals.length < n * DECAL_STRIDE || outVerts.length < n * 108 || outIndices.length < n * 24) {
    return { decalsEmitted: 0, vertexCount: 0, indexCount: 0 };
  }
  const base = Number.isFinite(yBias) && yBias > 0 ? Math.min(Math.max(Math.fround(yBias), 0.002), 0.5) : 0.025;
  const step = n > 1 ? Math.min(0.0005, Math.fround(0.048 / (n - 1))) : 0;
  const ox = Math.fround(originX), oz = Math.fround(originZ), cell = Math.fround(cellSize);
  const maxX = ox + (cols - 1) * cell, maxZ = oz + (rows - 1) * cell;
  let emitted = 0;

  for (let di = 0; di < n; di++) {
    const at = di * DECAL_STRIDE;
    const px = decals[at], py = decals[at + 1], pz = decals[at + 2];
    const dnx = decals[at + 3], dny = decals[at + 4], dnz = decals[at + 5];
    const size = decals[at + 6], angle = decals[at + 7];
    const age = decals[at + 8], life = decals[at + 9];
    const r = decals[at + 10], g = decals[at + 11], b = decals[at + 12];
    if (!avFits(px, py, pz) || !Number.isFinite(size) || size <= 1e-4 || !Number.isFinite(life) || life <= 1e-4 ||
        !Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) continue;
    const t = Number.isFinite(age) && age > 0 ? age : 0;
    const clampedLife = Math.min(Math.max(life, 0.001), 3600);
    const fade = Math.fround(1 - Math.min(Math.max(Math.fround(t / clampedLife), 0), 1));
    const alpha = Math.fround(decals[at + 13] * fade);
    if (!Number.isFinite(alpha) || alpha <= 0) continue;
    const half = Math.min(Math.max(size, 0.001), 64) * 0.5;
    if (px < ox - half || px > maxX + half || pz < oz - half || pz > maxZ + half) continue;
    if (maxSlopeCos > 0) {
      const center = jsHeightfieldSample(heights, cols, rows, (px - ox) / cell, (pz - oz) / cell, cell);
      if (Math.fround(center.ny) < Math.fround(maxSlopeCos)) continue;
    }
    const yaw = Number.isFinite(angle) ? Math.fround(angle) : 0;
    const dnLen2 = dnx * dnx + dny * dny + dnz * dnz;
    const [nx, ny, nz] = avFits(dnx, dny, dnz) && dnLen2 > 1e-6 ? avUnit(dnx, dny, dnz, 0, 1, 0) : [0, 1, 0];
    const rawX = Math.fround(Math.cos(yaw)), rawY = 0, rawZ = Math.fround(-Math.sin(yaw));
    const rd = avDot(rawX, rawY, rawZ, nx, ny, nz);
    let rx = rawX - nx * rd, ry = rawY - ny * rd, rz = rawZ - nz * rd;
    if (rx * rx + ry * ry + rz * rz <= 1e-5) {
      const ax = Math.abs(nx) > 0.9 ? 0 : 1, ay = 0, az = Math.abs(nx) > 0.9 ? 1 : 0;
      const ad = avDot(ax, ay, az, nx, ny, nz);
      rx = ax - nx * ad; ry = ay - ny * ad; rz = az - nz * ad;
    }
    [rx, ry, rz] = avUnit(rx, ry, rz, 1, 0, 0);
    const fxRaw = ry * nz - rz * ny, fyRaw = rz * nx - rx * nz, fzRaw = rx * ny - ry * nx;
    const [fx, fy, fz] = avUnit(fxRaw, fyRaw, fzRaw, 0, 0, 1);
    const lift = Math.fround(base + Math.min(0.048, Math.fround(di * step)));

    for (let gz = 0; gz < 3; gz++) {
      const vz = (gz - 1) * half;
      for (let gx = 0; gx < 3; gx++) {
        const vx = (gx - 1) * half;
        const wx = Math.min(Math.max(px + (rx * vx + fx * vz), ox), maxX);
        const wz = Math.min(Math.max(pz + (rz * vx + fz * vz), oz), maxZ);
        const s = jsHeightfieldSample(heights, cols, rows, (wx - ox) / cell, (wz - oz) / cell, cell);
        const vpx = wx + s.nx * lift, vpy = s.height + s.ny * lift, vpz = wz + s.nz * lift;
        if (!avFits(vpx, vpy, vpz) || !avFits(s.nx, s.ny, s.nz)) {
          return { decalsEmitted: 0, vertexCount: 0, indexCount: 0 };
        }
        const vi = emitted * 108 + (gz * 3 + gx) * VFX_VERTEX_STRIDE;
        writeVfxVertex(outVerts, vi, vpx, vpy, vpz, s.nx, s.ny, s.nz, gx * 0.5, gz * 0.5, r, g, b, alpha);
      }
    }
    for (let row = 0; row < 2; row++) {
      for (let col = 0; col < 2; col++) {
        const a = emitted * 9 + row * 3 + col;
        const ii = emitted * 24 + (row * 2 + col) * 6;
        const c = ny < 0 ? a + 1 : a + 3;
        const d = ny < 0 ? a + 3 : a + 1;
        outIndices[ii] = a; outIndices[ii + 1] = c; outIndices[ii + 2] = d;
        outIndices[ii + 3] = d; outIndices[ii + 4] = c; outIndices[ii + 5] = a + 4;
      }
    }
    emitted++;
  }
  return { decalsEmitted: emitted, vertexCount: emitted * 9, indexCount: emitted * 24 };
}

function packDecalInput(decals, count) {
  if (decals instanceof Float32Array) {
    const n = count ?? Math.floor(decals.length / DECAL_STRIDE);
    return { packed: decals, n };
  }
  const n = count ?? decals.length;
  const packed = new Float32Array(n * DECAL_STRIDE);
  for (let i = 0; i < n; i++) {
    const d = decals[i];
    const at = i * DECAL_STRIDE;
    const [px, py, pz] = readVfxVec3(d.position ?? d.pos, 0, 0, 0);
    const [nx, ny, nz] = readVfxVec3(d.normal, 0, 1, 0);
    const col = d.color !== undefined ? rgba(d.color) : [1, 1, 1, 1];
    packed[at] = px; packed[at + 1] = py; packed[at + 2] = pz;
    packed[at + 3] = nx; packed[at + 4] = ny; packed[at + 5] = nz;
    packed[at + 6] = d.size ?? 1; packed[at + 7] = d.yaw ?? 0;
    packed[at + 8] = d.age ?? 0; packed[at + 9] = d.lifetime ?? 1;
    packed[at + 10] = col[0]; packed[at + 11] = col[1]; packed[at + 12] = col[2]; packed[at + 13] = col[3];
  }
  return { packed, n };
}

function buildVfxGeometry(vertices, vertexCount, indices, indexCount) {
  const pos = new Float32Array(vertexCount * 3);
  const nrm = new Float32Array(vertexCount * 3);
  const uv = new Float32Array(vertexCount * 2);
  const col = new Float32Array(vertexCount * 4);
  for (let i = 0; i < vertexCount; i++) {
    const s = i * VFX_VERTEX_STRIDE;
    const p3 = i * 3, p2 = i * 2, p4 = i * 4;
    pos[p3] = vertices[s]; pos[p3 + 1] = vertices[s + 1]; pos[p3 + 2] = vertices[s + 2];
    nrm[p3] = vertices[s + 3]; nrm[p3 + 1] = vertices[s + 4]; nrm[p3 + 2] = vertices[s + 5];
    uv[p2] = vertices[s + 6]; uv[p2 + 1] = vertices[s + 7];
    col[p4] = vertices[s + 8]; col[p4 + 1] = vertices[s + 9]; col[p4 + 2] = vertices[s + 10]; col[p4 + 3] = vertices[s + 11];
  }
  const g = new BufferGeometry();
  g.setAttribute('position', new BufferAttribute(pos, 3));
  g.setAttribute('normal', new BufferAttribute(nrm, 3));
  g.setAttribute('uv', new BufferAttribute(uv, 2));
  g.setAttribute('color', new BufferAttribute(col, 4));
  g.setIndex(new BufferAttribute(indices.slice(0, indexCount), 1));
  return g;
}

export function buildTerrainDecalsMesh(decals, heightfield, {
  count = undefined,
  yBias = 0.025,
  maxSlopeCos = 0,
  outVertices = null,
  outIndices = null,
  engine = undefined,
} = {}) {
  const { packed, n } = packDecalInput(decals ?? [], count);
  const heights = heightfield.heights instanceof Float32Array ? heightfield.heights : Float32Array.from(heightfield.heights ?? []);
  const cols = heightfield.cols >>> 0;
  const rows = heightfield.rows >>> 0;
  const originX = heightfield.originX ?? 0;
  const originZ = heightfield.originZ ?? 0;
  const cellSize = heightfield.cellSize ?? 1;
  const verts = outVertices instanceof Float32Array && outVertices.length >= n * 108 ? outVertices : new Float32Array(n * 108);
  const idx = outIndices instanceof Uint32Array && outIndices.length >= n * 24 ? outIndices : new Uint32Array(n * 24);
  if (n <= 0) return { decalsEmitted: 0, vertexCount: 0, indexCount: 0, vertices: verts, indices: idx };

  const bw = resolveVfxBlood(engine, 'blood_decal_build_terrain_mesh');
  if (bw) {
    const res = withBloodSlabs(bw, [n * DECAL_STRIDE * 4, heights.byteLength, n * 108 * 4, n * 24 * 4, 8],
      ([dS, hS, vS, iS, cS]) => {
        new Float32Array(bw.memory.buffer, dS.ptr, n * DECAL_STRIDE).set(packed.subarray(0, n * DECAL_STRIDE));
        new Float32Array(bw.memory.buffer, hS.ptr, heights.length).set(heights);
        const emitted = bw.blood_decal_build_terrain_mesh(
          dS.ptr, n * DECAL_STRIDE, n >>> 0,
          hS.ptr, heights.length, cols, rows,
          originX, originZ, cellSize, yBias, maxSlopeCos,
          vS.ptr, n * 108, iS.ptr, n * 24, cS.ptr, 2,
        ) >>> 0;
        const counts = new Uint32Array(bw.memory.buffer, cS.ptr, 2);
        const vertexCount = counts[0], indexCount = counts[1];
        if (vertexCount > 0) verts.set(new Float32Array(bw.memory.buffer, vS.ptr, vertexCount * VFX_VERTEX_STRIDE));
        if (indexCount > 0) idx.set(new Uint32Array(bw.memory.buffer, iS.ptr, indexCount));
        return { decalsEmitted: emitted, vertexCount, indexCount };
      });
    return { ...res, vertices: verts, indices: idx };
  }

  const res = jsBuildTerrainDecals(packed, n, heights, cols, rows, originX, originZ, cellSize, yBias, maxSlopeCos, verts, idx);
  return { ...res, vertices: verts, indices: idx };
}

export class TerrainDecalPool {
  constructor(capacity = 128) {
    this.capacity = Math.min(Math.max(1, capacity | 0), MAX_DECALS_CAP);
    this.data = new Float32Array(this.capacity * DECAL_STRIDE);
    this._ordered = new Float32Array(this.capacity * DECAL_STRIDE);
    this._verts = new Float32Array(this.capacity * 108);
    this._indices = new Uint32Array(this.capacity * 24);
    this.head = 0;
    this.count = 0;
  }

  clear() {
    this.head = 0;
    this.count = 0;
    return this;
  }

  spawn({ position, pos, normal, size = 1, yaw = 0, age = 0, lifetime = 1, color = [1, 1, 1, 1] } = {}) {
    const [px, py, pz] = readVfxVec3(position ?? pos, NaN, NaN, NaN);
    if (!avFits(px, py, pz) || !Number.isFinite(size) || size <= 1e-4 || !Number.isFinite(lifetime) || lifetime <= 1e-4) {
      return false;
    }
    const safeLife = Math.min(Math.max(lifetime, 0.001), 3600);
    const safeAge = Number.isFinite(age) && age >= 0 ? age : 0;
    if (safeAge >= safeLife) return false;
    const [nx0, ny0, nz0] = readVfxVec3(normal, 0, 1, 0);
    const [nx, ny, nz] = avFits(nx0, ny0, nz0) && nx0 * nx0 + ny0 * ny0 + nz0 * nz0 > 1e-6 ? avUnit(nx0, ny0, nz0, 0, 1, 0) : [0, 1, 0];
    const col = rgba(color);
    let slot;
    if (this.count < this.capacity) {
      slot = (this.head + this.count) % this.capacity;
      this.count++;
    } else {
      slot = this.head;
      this.head = (this.head + 1) % this.capacity;
    }
    const at = slot * DECAL_STRIDE;
    const d = this.data;
    d[at] = px; d[at + 1] = py; d[at + 2] = pz;
    d[at + 3] = nx; d[at + 4] = ny; d[at + 5] = nz;
    d[at + 6] = Math.min(Math.max(size, 0.001), 64);
    d[at + 7] = Number.isFinite(yaw) ? yaw : 0;
    d[at + 8] = safeAge; d[at + 9] = safeLife;
    d[at + 10] = col[0]; d[at + 11] = col[1]; d[at + 12] = col[2]; d[at + 13] = col[3];
    return true;
  }

  spawnOnHeightfield(heightfield, wx, wz, opts = {}) {
    const cols = heightfield.cols >>> 0, rows = heightfield.rows >>> 0;
    const cell = heightfield.cellSize ?? 1;
    const ox = heightfield.originX ?? 0, oz = heightfield.originZ ?? 0;
    if (cols < 2 || rows < 2 || !(cell > 0) || !Number.isFinite(wx) || !Number.isFinite(wz)) return false;
    const gx = (wx - ox) / cell, gz = (wz - oz) / cell;
    if (gx < 0 || gz < 0 || gx > cols - 1 || gz > rows - 1) return false;
    const s = jsHeightfieldSample(heightfield.heights, cols, rows, gx, gz, cell);
    return this.spawn({ ...opts, position: [wx, s.height, wz], normal: [s.nx, s.ny, s.nz] });
  }

  update(dt) {
    if (!Number.isFinite(dt) || dt <= 0 || this.count === 0) return this;
    const step = Math.min(dt, 10);
    const d = this.data, cap = this.capacity, head = this.head;
    let dst = 0;
    for (let src = 0; src < this.count; src++) {
      const sSlot = (head + src) % cap;
      const sa = sSlot * DECAL_STRIDE;
      const nextAge = d[sa + 8] + step;
      if (Number.isFinite(nextAge) && nextAge < d[sa + 9]) {
        const dSlot = (head + dst) % cap;
        const da = dSlot * DECAL_STRIDE;
        if (da !== sa) d.copyWithin(da, sa, sa + DECAL_STRIDE);
        d[da + 8] = nextAge;
        dst++;
      }
    }
    this.head = dst === 0 ? 0 : head;
    this.count = dst;
    return this;
  }

  buildMesh(heightfield, opts = {}) {
    const n = this.count;
    if (n === 0) {
      return { decalsEmitted: 0, vertexCount: 0, indexCount: 0, vertices: this._verts, indices: this._indices };
    }
    const cap = this.capacity, head = this.head;
    if (head === 0) {
      return buildTerrainDecalsMesh(this.data, heightfield, {
        ...opts, count: n, outVertices: this._verts, outIndices: this._indices,
      });
    }
    const first = Math.min(n, cap - head);
    this._ordered.set(this.data.subarray(head * DECAL_STRIDE, (head + first) * DECAL_STRIDE), 0);
    const rem = n - first;
    if (rem > 0) this._ordered.set(this.data.subarray(0, rem * DECAL_STRIDE), first * DECAL_STRIDE);
    return buildTerrainDecalsMesh(this._ordered, heightfield, {
      ...opts, count: n, outVertices: this._verts, outIndices: this._indices,
    });
  }

  toBufferGeometry(heightfield, opts = {}) {
    const built = this.buildMesh(heightfield, opts);
    return buildVfxGeometry(built.vertices, built.vertexCount, built.indices, built.indexCount);
  }
}

function jsRibbonSideAndNormal(points, next, px, py, pz, cx, cy, cz, ex, ey, ez, lsx, lsy, lsz, first) {
  let tx = points[next] - px, ty = points[next + 1] - py, tz = points[next + 2] - pz;
  if (tx * tx + ty * ty + tz * tz <= 1e-12) { tx = cx - px; ty = cy - py; tz = cz - pz; }
  let tnx = 0, tny = 0, tnz = 1;
  let sx = lsx, sy = lsy, sz = lsz;
  if (tx * tx + ty * ty + tz * tz > 1e-12) {
    [tnx, tny, tnz] = avUnit(tx, ty, tz, 0, 0, 1);
    let crx = 0, cry = 0, crz = 0;
    if (ex * ex + ey * ey + ez * ez > 1e-12) {
      const [vnx, vny, vnz] = avUnit(ex, ey, ez, 0, 1, 0);
      crx = tny * vnz - tnz * vny;
      cry = tnz * vnx - tnx * vnz;
      crz = tnx * vny - tny * vnx;
    }
    if (crx * crx + cry * cry + crz * crz <= 1e-8) {
      const dl = lsx * tnx + lsy * tny + lsz * tnz;
      crx = lsx - tnx * dl; cry = lsy - tny * dl; crz = lsz - tnz * dl;
      if (crx * crx + cry * cry + crz * crz <= 1e-12) {
        crx = -tnz; cry = 0; crz = tnx; // cross(t, (0, 1, 0))
        if (crx * crx + cry * cry + crz * crz <= 1e-12) {
          crx = 0; cry = tnz; crz = -tny; // cross(t, (1, 0, 0))
        }
      }
    }
    [sx, sy, sz] = avUnit(crx, cry, crz, lsx, lsy, lsz);
    if (!first && sx * lsx + sy * lsy + sz * lsz < 0) { sx = -sx; sy = -sy; sz = -sz; }
  }
  let nx = sy * tnz - sz * tny, ny = sz * tnx - sx * tnz, nz = sx * tny - sy * tnx;
  if (nx * nx + ny * ny + nz * nz > 1e-12) [nx, ny, nz] = avUnit(nx, ny, nz, 0, 1, 0);
  else { nx = 0; ny = 1; nz = 0; }
  if (ex * ex + ey * ey + ez * ez > 1e-12 && nx * ex + ny * ey + nz * ez < 0) {
    nx = -nx; ny = -ny; nz = -nz;
  }
  return [sx, sy, sz, nx, ny, nz];
}

function jsBuildRibbon3D(points, head, n, lifetime, endWidthScale, uvScroll, fadeAlpha, camX, camY, camZ, outVerts, outIndices) {
  const cap = Math.floor(points.length / RIBBON_STRIDE);
  if (n < 2 || n > cap || n > MAX_TRAIL_POINTS || head < 0 || head >= cap ||
      !Number.isFinite(lifetime) || lifetime <= 1e-4 || !avFits(camX, camY, camZ) ||
      outVerts.length < n * 24 || outIndices.length < (n - 1) * 6) {
    return { ok: false, vertexCount: 0, indexCount: 0 };
  }
  const end = cap * RIBBON_STRIDE;
  for (let i = 0; i < n; i++) {
    const raw = head + i;
    const at = (raw >= cap ? raw - cap : raw) * RIBBON_STRIDE;
    if (at + 8 >= points.length || points[at + 4] < 0) return { ok: false, vertexCount: 0, indexCount: 0 };
    for (let k = 0; k < 9; k++) if (!Number.isFinite(points[at + k])) return { ok: false, vertexCount: 0, indexCount: 0 };
  }
  const scale = Number.isFinite(endWidthScale) ? Math.min(Math.max(Math.fround(endWidthScale), 0), 4) : 0;
  const scroll = Number.isFinite(uvScroll) ? Math.fround(uvScroll) : 0;
  const cpx = Math.fround(camX), cpy = Math.fround(camY), cpz = Math.fround(camZ);
  let at = head * RIBBON_STRIDE;
  let lsx = 1, lsy = 0, lsz = 0, prevX = 0, prevY = 0, prevZ = 0;

  for (let i = 0; i < n; i++) {
    const open = at + RIBBON_STRIDE === end ? 0 : at + RIBBON_STRIDE;
    const next = i + 1 === n ? at : open;
    const curX = points[at], curY = points[at + 1], curZ = points[at + 2];
    const ex = cpx - curX, ey = cpy - curY, ez = cpz - curZ;
    if (i === 0) { prevX = curX; prevY = curY; prevZ = curZ; }
    const [sx, sy, sz, nx, ny, nz] = jsRibbonSideAndNormal(points, next, prevX, prevY, prevZ, curX, curY, curZ, ex, ey, ez, lsx, lsy, lsz, i === 0);
    const age = Math.min(Math.max(Math.fround(points[at + 3] / Math.fround(lifetime)), 0), 1);
    const half = Math.max(0, points[at + 4] * 0.5 * (1 + (scale - 1) * age));
    const p0x = curX + sx * half, p0y = curY + sy * half, p0z = curZ + sz * half;
    const p1x = curX - sx * half, p1y = curY - sy * half, p1z = curZ - sz * half;
    if (!avFits(p0x, p0y, p0z) || !avFits(p1x, p1y, p1z)) return { ok: false, vertexCount: 0, indexCount: 0 };
    const u = Math.fround(Math.fround(i / (n - 1)) + scroll);
    const r = points[at + 5], g = points[at + 6], b = points[at + 7];
    const a = Math.fround(points[at + 8] * (fadeAlpha ? Math.fround(1 - age) : 1));
    writeVfxVertex(outVerts, i * 24, p0x, p0y, p0z, nx, ny, nz, u, 1, r, g, b, a);
    writeVfxVertex(outVerts, i * 24 + 12, p1x, p1y, p1z, nx, ny, nz, u, 0, r, g, b, a);
    if (i > 0) {
      const base = (i - 1) * 2, ii = (i - 1) * 6;
      const ax = lsx + sx, ay = lsy + sy, az = lsz + sz;
      const dx = curX - prevX, dy = curY - prevY, dz = curZ - prevZ;
      const flip = (ay * dz - az * dy) * ex + (az * dx - ax * dz) * ey + (ax * dy - ay * dx) * ez < 0;
      outIndices[ii] = base;
      outIndices[ii + 1] = flip ? base + 3 : base + 2;
      outIndices[ii + 2] = flip ? base + 2 : base + 3;
      outIndices[ii + 3] = base;
      outIndices[ii + 4] = flip ? base + 1 : base + 3;
      outIndices[ii + 5] = flip ? base + 3 : base + 1;
    }
    lsx = sx; lsy = sy; lsz = sz; prevX = curX; prevY = curY; prevZ = curZ; at = open;
  }
  return { ok: true, vertexCount: n * 2, indexCount: (n - 1) * 6 };
}

function packRibbonInput(points, head, count) {
  if (points instanceof Float32Array) {
    const cap = Math.floor(points.length / RIBBON_STRIDE);
    return { packed: points, head: head >>> 0, n: (count ?? cap) >>> 0 };
  }
  const n = (count ?? points.length) >>> 0;
  const packed = new Float32Array(n * RIBBON_STRIDE);
  for (let i = 0; i < n; i++) {
    const p = points[i], at = i * RIBBON_STRIDE;
    const [px, py, pz] = readVfxVec3(p.position ?? p.pos, 0, 0, 0);
    const col = p.color !== undefined ? rgba(p.color) : [1, 1, 1, 1];
    packed[at] = px; packed[at + 1] = py; packed[at + 2] = pz;
    packed[at + 3] = p.age ?? 0; packed[at + 4] = p.width ?? 0.25;
    packed[at + 5] = col[0]; packed[at + 6] = col[1]; packed[at + 7] = col[2]; packed[at + 8] = col[3];
  }
  return { packed, head: 0, n };
}

export function buildRibbon3DMesh(points, cameraPos, {
  head = 0,
  count = undefined,
  lifetime = 1,
  endWidthScale = 0,
  uvScroll = 0,
  fadeAlpha = true,
  outVertices = null,
  outIndices = null,
  engine = undefined,
} = {}) {
  const { packed, head: start, n } = packRibbonInput(points ?? [], head, count);
  const [camX, camY, camZ] = readVfxVec3(cameraPos, 0, 0, 1);
  const needV = Math.max(0, n * 24), needI = Math.max(0, (n > 1 ? n - 1 : 0) * 6);
  const verts = outVertices instanceof Float32Array && outVertices.length >= needV ? outVertices : new Float32Array(needV);
  const idx = outIndices instanceof Uint32Array && outIndices.length >= needI ? outIndices : new Uint32Array(needI);
  if (n < 2) return { ok: false, vertexCount: 0, indexCount: 0, vertices: verts, indices: idx };

  const bw = resolveVfxBlood(engine, 'blood_ribbon3d_build_mesh');
  if (bw) {
    const res = withBloodSlabs(bw, [packed.byteLength, needV * 4, needI * 4, 8], ([pS, vS, iS, cS]) => {
      new Float32Array(bw.memory.buffer, pS.ptr, packed.length).set(packed);
      const ok = (bw.blood_ribbon3d_build_mesh(
        pS.ptr, packed.length, start, n,
        lifetime, endWidthScale, uvScroll, fadeAlpha ? 1 : 0,
        camX, camY, camZ,
        vS.ptr, needV, iS.ptr, needI, cS.ptr, 2,
      ) >>> 0) === 1;
      const counts = new Uint32Array(bw.memory.buffer, cS.ptr, 2);
      const vertexCount = counts[0], indexCount = counts[1];
      if (ok && vertexCount > 0) verts.set(new Float32Array(bw.memory.buffer, vS.ptr, vertexCount * VFX_VERTEX_STRIDE));
      if (ok && indexCount > 0) idx.set(new Uint32Array(bw.memory.buffer, iS.ptr, indexCount));
      return { ok, vertexCount, indexCount };
    });
    return { ...res, vertices: verts, indices: idx };
  }

  const res = jsBuildRibbon3D(packed, start, n, lifetime, endWidthScale, uvScroll, fadeAlpha, camX, camY, camZ, verts, idx);
  return { ...res, vertices: verts, indices: idx };
}

export class RibbonTrail3D {
  constructor({
    capacity = 64,
    lifetime = 1,
    minDistance = 0.05,
    endWidthScale = 0,
    uvScroll = 0,
    fadeAlpha = true,
  } = {}) {
    this.capacity = Math.min(Math.max(2, capacity | 0), MAX_TRAIL_POINTS);
    this.lifetime = Number.isFinite(lifetime) && lifetime > 1e-4 ? lifetime : 1;
    this.minDistance = Number.isFinite(minDistance) && minDistance >= 0 ? minDistance : 0.05;
    this.endWidthScale = endWidthScale;
    this.uvScroll = uvScroll;
    this.fadeAlpha = !!fadeAlpha;
    this.data = new Float32Array(this.capacity * RIBBON_STRIDE);
    this._verts = new Float32Array(this.capacity * 24);
    this._indices = new Uint32Array((this.capacity - 1) * 6);
    this.head = 0;
    this.count = 0;
  }

  clear() {
    this.head = 0;
    this.count = 0;
    return this;
  }

  pushPoint(position, { width = 0.25, color = [1, 1, 1, 1] } = {}) {
    const [px, py, pz] = readVfxVec3(position, NaN, NaN, NaN);
    if (!avFits(px, py, pz) || !Number.isFinite(width) || width < 0) return false;
    const d = this.data, cap = this.capacity;
    if (this.count > 0 && this.minDistance > 0) {
      const lastSlot = (this.head + this.count - 1) % cap;
      const la = lastSlot * RIBBON_STRIDE;
      const dx = px - d[la], dy = py - d[la + 1], dz = pz - d[la + 2];
      if (dx * dx + dy * dy + dz * dz < this.minDistance * this.minDistance) return false;
    }
    const col = rgba(color);
    let slot;
    if (this.count < cap) {
      slot = (this.head + this.count) % cap;
      this.count++;
    } else {
      slot = this.head;
      this.head = (this.head + 1) % cap;
    }
    const at = slot * RIBBON_STRIDE;
    d[at] = px; d[at + 1] = py; d[at + 2] = pz;
    d[at + 3] = 0; d[at + 4] = width;
    d[at + 5] = col[0]; d[at + 6] = col[1]; d[at + 7] = col[2]; d[at + 8] = col[3];
    return true;
  }

  update(dt) {
    if (!Number.isFinite(dt) || dt <= 0 || this.count === 0) return this;
    const step = Math.min(dt, 10), d = this.data, cap = this.capacity;
    for (let i = 0; i < this.count; i++) {
      const at = ((this.head + i) % cap) * RIBBON_STRIDE;
      const next = d[at + 3] + step;
      d[at + 3] = Number.isFinite(next) ? next : this.lifetime;
    }
    while (this.count > 0 && d[this.head * RIBBON_STRIDE + 3] >= this.lifetime) {
      this.head = (this.head + 1) % cap;
      this.count--;
    }
    return this;
  }

  buildMesh(cameraPos, opts = {}) {
    return buildRibbon3DMesh(this.data, cameraPos, {
      head: this.head,
      count: this.count,
      lifetime: this.lifetime,
      endWidthScale: opts.endWidthScale ?? this.endWidthScale,
      uvScroll: opts.uvScroll ?? this.uvScroll,
      fadeAlpha: opts.fadeAlpha ?? this.fadeAlpha,
      outVertices: this._verts,
      outIndices: this._indices,
      engine: opts.engine,
    });
  }

  toBufferGeometry(cameraPos, opts = {}) {
    const built = this.buildMesh(cameraPos, opts);
    return buildVfxGeometry(built.vertices, built.vertexCount, built.indices, built.indexCount);
  }
}
