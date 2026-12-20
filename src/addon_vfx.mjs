// Local-space emitters, ordered update modules and camera-facing unit quads.
// Compute mode uploads births only; the vertex shader consumes the same GPU
// records as the integration pass. No particle positions are read back.
import {BufferAttribute, Color, DoubleSide, InstancedBufferAttribute, InstancedBufferGeometry,
  Mesh, ShaderMaterial, Vector3} from './scene.impl.mjs';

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
