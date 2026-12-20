// All durations and deltas are in seconds. IK goals and poles are world-space.
import {Easing, Vector3, Quaternion} from './scene.impl.mjs';

const clamp = (x, lo=0, hi=1) => Math.max(lo, Math.min(hi,x));
const mix = (a,b,t) => a+(b-a)*t;
const delta = dt => Math.max(0,dt);

export class Tween {
  constructor(object) {
    this.object = object; this.duration = 1; this.wait = 0; this.curve = Easing.linear;
    this.playing = false; this.end = {};
  }
  to(values,duration=1) { this.end = {...values}; this.duration = delta(duration); return this; }
  easing(curve) { this.curve = typeof curve==='function' ? curve : Easing[curve]; return this; }
  delay(seconds) { this.wait = delta(seconds); return this; }
  onUpdate(fn) { this.changed = fn; return this; }
  onComplete(fn) { this.finished = fn; return this; }
  start() {
    this.elapsed = 0; this.playing = true; this.from = {};
    for (const key of Object.keys(this.end)) this.from[key] = this.object[key];
    return this;
  }
  update(dt) {
    if (!this.playing) return this;
    this.elapsed += delta(dt);
    if (this.elapsed < this.wait) return this;
    const t = this.duration ? clamp((this.elapsed-this.wait)/this.duration) : 1;
    const f = this.curve(t);
    for (const key of Object.keys(this.end)) this.object[key] = t===1 ? this.end[key] : mix(this.from[key],this.end[key],f);
    this.changed?.(this.object,t);
    if (t===1) { this.playing = false; this.finished?.(this.object); }
    return this;
  }
}

export class Timeline {
  entries = []; duration = 0; playing = false;
  // Omit the offset to append. Capture each tween's starting values at its
  // scheduled instant, even when one update spans several overlapping clips.
  add(tween,at=this.duration) {
    this.entries.push({tween,at:delta(at)}); this.entries.sort((a,b) => a.at-b.at);
    this.duration = Math.max(this.duration,delta(at)+tween.wait+tween.duration);
    return this;
  }
  start() { this.time = this.next = 0; this.playing = true; return this; }
  update(dt) {
    if (!this.playing) return this;
    const end = this.time+delta(dt);
    const advance = time => {
      if (time>this.time) for (let i=0;i<this.next;i++) this.entries[i].tween.update(time-this.time);
      this.time = time;
    };
    while (this.next<this.entries.length && this.entries[this.next].at<=end) {
      const {at,tween} = this.entries[this.next];
      advance(at); this.next++; tween.start();
      if (!tween.duration && !tween.wait) tween.update(0);
    }
    advance(end);
    this.playing = this.next<this.entries.length || this.entries.some(e => e.tween.playing);
    return this;
  }
}

export class Spring {
  constructor(value=0,{stiffness=100,damping=16,mass=1}={}) {
    Object.assign(this,{value,stiffness,damping,mass});
    this.velocity = typeof value==='number' ? 0 : new Vector3();
  }
  step(target,dt) {
    if (!(dt>0 && this.mass>0)) return this.value;
    const k = this.stiffness*dt, denom = this.mass+dt*(this.damping+k);
    if (typeof this.value==='number') {
      this.velocity = (this.mass*this.velocity+k*(target-this.value))/denom;
      this.value += dt*this.velocity;
    } else for (const a of ['x','y','z']) {
      this.velocity[a] = (this.mass*this.velocity[a]+k*(target[a]-this.value[a]))/denom;
      this.value[a] += dt*this.velocity[a];
    }
    return this.value;
  }
  update(target,dt) { return this.step(target,dt); }
}

export class CameraRig {
  constructor(camera,{target=new Vector3(),damping=8,decay=1.5,frequency=32,translation=.2,rotation=.06}={}) {
    Object.assign(this,{camera,target,damping,decay,frequency,translation,rotation});
    this.position = camera.position.clone(); this.focus = target.clone(); this.time = this.trauma = 0;
  }
  shake(amount=1) { this.trauma = clamp(this.trauma+amount); return this; }
  followPath(path,duration=1,loop=false) {
    this.path = path; this.pathTime = 0; this.duration = duration; this.loop = loop; return this;
  }
  update(dt) {
    dt = delta(dt); this.time += dt;
    const {camera,path,position,target,focus} = this;
    if (path) {
      this.pathTime += dt;
      const t = this.duration>0 ? this.pathTime/this.duration : 1;
      const u = this.loop ? t%1 : clamp(t);
      position.copy(typeof path==='function' ? path(u) : path.getPointAt?.(u) ?? path.getPoint(u));
    }
    const f = this.damping>0 ? 1-Math.exp(-this.damping*dt) : 1;
    for (const k of ['x','y','z']) focus[k] = mix(focus[k],target[k],f);
    this.trauma = clamp(this.trauma-dt*this.decay);
    const t = this.time*this.frequency, a = this.trauma**2, r = this.rotation*a;
    camera.position.set(Math.sin(t),Math.sin(1.31*t+2),Math.sin(.71*t)).multiplyScalar(a*this.translation).add(position);
    camera.lookAt(focus);
    if (a) camera.quaternion.multiply(new Quaternion().setFromEuler({x:r*Math.sin(1.7*t),y:r*Math.sin(.87*t),z:r*Math.sin(1.13*t+1)}));
    camera.updateWorldMatrix(true,true);
    return this;
  }
}

export class BlendSpace1D {
  samples = [];
  constructor(thresholds=[]) { for (const x of thresholds) this.addSample(x); }
  addSample(x) { if (!this.samples.includes(x)) this.samples.push(x); this.samples.sort((a,b) => a-b); return this; }
  weights(x) {
    const s = this.samples, w = s.map(() => 0);
    if (!s.length) return w;
    const i = s.findIndex(t => t>=x);
    if (i<=0) w[i<0 ? s.length-1 : 0] = 1;
    else { w[i] = (x-s[i-1])/(s[i]-s[i-1]); w[i-1] = 1-w[i]; }
    return w;
  }
}
export class BlendSpace2D {
  samples = [];
  constructor(samples=[]) { for (const [x,y] of samples) this.addSample(x,y); }
  addSample(x,y) { this.samples.push([x,y]); return this; }
  weights(x,y) {
    const w = this.samples.map(([a,b]) => 1/Math.hypot(x-a,y-b)), exact = w.indexOf(Infinity);
    if (exact>=0) { w.fill(0); w[exact] = 1; return w; }
    const total = w.reduce((a,b) => a+b,0);
    let sum = 0;
    return w.map((value,i) => {
      const a = i===w.length-1 ? 1-sum : Math.min(1-sum,value/total);
      sum += a; return a;
    });
  }
}

export class AnimStateMachine {
  states = new Map(); transitions = []; params = Object.create(null); triggers = new Set();
  active = null; target = null; blend = 0; listeners = new Map();
  on(event,listener) {
    if (!this.listeners.has(event)) this.listeners.set(event,new Set());
    this.listeners.get(event).add(listener); return this;
  }
  off(event,listener) { this.listeners.get(event)?.delete(listener); return this; }
  _emit(event,name) { for (const fn of this.listeners.get(event) ?? []) fn(name,this); }
  addState(name,action=null) {
    this.states.set(name,action);
    if (this.active===null) { this.active = name; action?.play?.(); this._emit('enter',name); }
    return this;
  }
  setFloat(key,value) { this.params[key] = Number(value); return this; }
  setBool(key,value) { this.params[key] = !!value; return this; }
  setTrigger(key) { this.triggers.add(key); return this; }
  // Predicate receives the parameter table. Only the winning transition's
  // trigger is consumed. Equal priorities retain registration order.
  addTransition(from,to,{condition=() => true,trigger,duration=0,priority=0}={}) {
    this.transitions.push({from,to,condition,trigger,duration,priority});
    this.transitions.sort((a,b) => b.priority-a.priority); return this;
  }
  weight(name) { return name===this.active ? 1-this.blend : name===this.target ? this.blend : 0; }
  update(dt) {
    if (this.target===null) {
      const win = this.transitions.find(t => t.from===this.active && t.to!==t.from && this.states.has(t.to) &&
        (t.trigger===undefined || this.triggers.has(t.trigger)) && t.condition(this.params));
      if (win) {
        if (win.trigger!==undefined) this.triggers.delete(win.trigger);
        this.target = win.to; this.elapsed = 0; this.duration = win.duration;
        this.states.get(win.to)?.play?.(); this._emit('enter',win.to);
      }
    }
    if (this.target!==null) {
      this.elapsed += delta(dt); this.blend = this.duration>0 ? clamp(this.elapsed/this.duration) : 1;
      if (this.blend===1) {
        const old = this.active;
        this.active = this.target; this.target = null; this.blend = 0;
        this.states.get(old)?.stop?.(); this._emit('exit',old);
      }
    }
    for (const [name,action] of this.states) action?.setEffectiveWeight?.(this.weight(name));
    return this;
  }
}

function world(node) {
  node.updateWorldMatrix(true,false); return new Vector3().setFromMatrixPosition(node.matrixWorld);
}
function perpendicular(axis) {
  const p = Math.abs(axis.y)<.9 ? new Vector3(0,1,0) : new Vector3(1,0,0);
  return p.sub(axis.clone().multiplyScalar(p.dot(axis))).normalize();
}
function direction(v,fallback) { return v.length()>1e-9 ? v.normalize() : fallback.clone(); }
// Rotate the parent toward the desired world point in its current local
// frame. Bind translations stay unchanged. Assumes rigid or uniform scales.
function pose(nodes,points) {
  for (let i=0;i+1<nodes.length;i++) {
    const joint = nodes[i], child = nodes[i+1];
    if (child.parent!==joint) throw new TypeError('IK requires a parent-to-child chain');
    joint.updateWorldMatrix(false,false);
    const from = child.position.clone().normalize();
    const to = points[i+1].clone().applyMatrix4(joint.matrixWorld.clone().invert()).normalize();
    if (!from.length() || !to.length()) continue;
    const w = 1+clamp(from.dot(to),-1,1);
    const v = w<1e-10 ? perpendicular(from) : from.cross(to);
    joint.quaternion.multiply(new Quaternion(v.x,v.y,v.z,w).normalize()).normalize();
    joint.updateWorldMatrix(false,false); // next child's inverse must see this rotation
  }
  nodes[0].updateWorldMatrix(true,true);
}

export class TwoBoneIK {
  constructor(root,mid,end) { this.joints = [root,mid,end]; }
  solve(target,pole=new Vector3(0,1,0)) {
    const [root,mid,end] = this.joints.map(world);
    const a = mid.distanceTo(root), b = end.distanceTo(mid);
    const axis = direction(target.clone().sub(root),direction(end.clone().sub(root),new Vector3(1,0,0)));
    const d = clamp(target.distanceTo(root),Math.abs(a-b),a+b), hint = pole.clone().sub(root);
    const bend = direction(hint.sub(axis.clone().multiplyScalar(hint.dot(axis))),perpendicular(axis));
    const along = d ? (d*d+(a-b)*(a+b))/(2*d) : 0;
    mid.copy(root).add(axis.clone().multiplyScalar(along)).add(bend.multiplyScalar(Math.sqrt(Math.max(0,a*a-along*along))));
    end.copy(root).add(axis.multiplyScalar(d));
    pose(this.joints,[root,mid,end]);
    this.hingeAngle = a*b ? Math.acos(clamp((a*a+b*b-d*d)/(2*a*b),-1,1)) : 0;
    return {root,mid,end,hingeAngle:this.hingeAngle};
  }
}

export class FabrikIK {
  constructor(joints,{iterations=32,tolerance=1e-5}={}) {
    if (joints.length<2) throw new RangeError('IK requires at least two joints');
    Object.assign(this,{joints,iterations,tolerance});
  }
  solve(target,iterations=this.iterations,tolerance=this.tolerance) {
    const p = this.joints.map(world), root = p[0].clone(), n = p.length-1;
    const lengths = p.slice(1).map((v,i) => v.distanceTo(p[i]));
    const reach = lengths.reduce((a,b) => a+b,0), axis = direction(target.clone().sub(root),new Vector3(1,0,0));
    const project = (i,j,len) => {
      const dir = direction(p[i].sub(p[j]),i<j ? axis.clone().multiplyScalar(-1) : axis);
      p[i].copy(dir).multiplyScalar(len).add(p[j]);
    };
    if (target.distanceTo(root)>=reach) {
      for (let i=0;i<n;i++) p[i+1].copy(axis).multiplyScalar(lengths[i]).add(p[i]);
    } else for (let k=0;k<iterations && p[n].distanceTo(target)>tolerance;k++) {
      if (n>1 && p.slice(1,n).every(v => v.clone().sub(root).cross(axis).length()<1e-8)) {
        // Begin from a bowed chain instead of folding a straight chain back on itself.
        const bend = perpendicular(axis), distance = root.distanceTo(target);
        const height = .5*Math.sqrt(Math.max(0,reach*reach-distance*distance));
        for (let i=1;i<n;i++) {
          const t = i/n;
          p[i].copy(axis).multiplyScalar(distance*t).add(root).add(bend.clone().multiplyScalar(4*height*t*(1-t)));
        }
      }
      p[n].copy(target);
      for (let i=n-1;i>=0;i--) project(i,i+1,lengths[i]);
      p[0].copy(root);
      for (let i=0;i<n;i++) project(i+1,i,lengths[i]);
    }
    pose(this.joints,p);
    return world(this.joints[n]).distanceTo(target)<=tolerance;
  }
}
