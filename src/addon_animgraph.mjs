// All durations and deltas are in seconds. IK goals and poles are world-space.
import {Easing, Vector3, Quaternion} from './scene.impl.mjs';
import {bloodEngine, bloodScratch} from './engine_abi.mjs';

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

function toF32(src) {
  return src instanceof Float32Array ? src : Float32Array.from(src);
}
function toU16(src) {
  return src instanceof Uint16Array ? src : Uint16Array.from(src);
}
function align16(n) { return (n + 15) & ~15; }
function vec3XYZ(v, dx = 0, dy = 0, dz = 0) {
  if (!v) return [dx, dy, dz];
  return Array.isArray(v) || ArrayBuffer.isView(v) ? [v[0] ?? dx, v[1] ?? dy, v[2] ?? dz] : [v.x ?? dx, v.y ?? dy, v.z ?? dz];
}
function norm3d(x, y, z, fx = 0, fy = 1, fz = 0) {
  const len = Math.hypot(x, y, z);
  return Number.isFinite(len) && len > 0 ? [x / len, y / len, z / len, len] : [fx, fy, fz, 0];
}
function bendAxis3d(ax, ay, az, hx, hy, hz) {
  const sx = ay * hz - az * hy, sy = az * hx - ax * hz, sz = ax * hy - ay * hx;
  const s2 = sx * sx + sy * sy + sz * sz, h2 = hx * hx + hy * hy + hz * hz;
  if (!(s2 > 1e-24 * h2)) {
    const ox = Math.abs(ay) < 0.9 ? 0 : 1, oy = Math.abs(ay) < 0.9 ? 1 : 0;
    const cx = ay * 0 - az * oy, cy = az * ox - ax * 0, cz = ax * oy - ay * ox;
    const [bx, by, bz] = norm3d(cx, cy, cz, 0, 1, 0);
    return [bx, by, bz];
  }
  const cx = sy * az - sz * ay, cy = sz * ax - sx * az, cz = sx * ay - sy * ax;
  const [bx, by, bz] = norm3d(cx, cy, cz, 0, 1, 0);
  return [bx, by, bz];
}
function elbow3d(rx, ry, rz, ax, ay, az, bx, by, bz, a, b, d) {
  if (d === 0) return [rx + bx * a, ry + by * a, rz + bz * a];
  const sum = a + b, diff = a - b, denom = 2 * a * d;
  const cosA = clamp((diff * sum + d * d) / denom, -1, 1);
  const area16 = (sum + d) * (sum - d) * (d + diff) * (d - diff);
  const sinA = Math.min(1, Math.sqrt(Math.max(0, area16)) / denom);
  return [
    rx + ax * (a * cosA) + bx * (a * sinA),
    ry + ay * (a * cosA) + by * (a * sinA),
    rz + az * (a * cosA) + bz * (a * sinA),
  ];
}
function solveTwoBoneRaw(rx, ry, rz, lenA, lenB, tx, ty, tz, px, py, pz) {
  if (bloodEngine?.blood_solve_two_bone_ik_3d) {
    return bloodScratch(64, (ptr, w) => {
      const ok = w.blood_solve_two_bone_ik_3d(rx, ry, rz, lenA, lenB, tx, ty, tz, px, py, pz, ptr, 12);
      const out = new Float32Array(w.memory.buffer, ptr, 12);
      return {
        root: new Vector3(out[0], out[1], out[2]),
        mid: new Vector3(out[3], out[4], out[5]),
        end: new Vector3(out[6], out[7], out[8]),
        bendNormal: new Vector3(out[9], out[10], out[11]),
        reached: ok === 1,
      };
    });
  }
  const base = Number.isFinite(rx) && Number.isFinite(ry) && Number.isFinite(rz) ? [rx, ry, rz] : [0, 0, 0];
  let mid = base, end = base, bendNormal = [0, 1, 0], reached = false;
  if (Number.isFinite(rx) && Number.isFinite(ry) && Number.isFinite(rz) &&
      Number.isFinite(tx) && Number.isFinite(ty) && Number.isFinite(tz) &&
      Number.isFinite(px) && Number.isFinite(py) && Number.isFinite(pz) &&
      Number.isFinite(lenA) && Number.isFinite(lenB) && lenA > 1e-6 && lenB > 1e-6) {
    const [ax, ay, az, dist] = norm3d(tx - rx, ty - ry, tz - rz, 0, 1, 0);
    const [bx, by, bz] = bendAxis3d(ax, ay, az, px - rx, py - ry, pz - rz);
    const d = clamp(dist, Math.abs(lenA - lenB), lenA + lenB);
    mid = elbow3d(rx, ry, rz, ax, ay, az, bx, by, bz, lenA, lenB, d);
    end = dist === d ? [tx, ty, tz] : [rx + ax * d, ry + ay * d, rz + az * d];
    bendNormal = [ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx];
    reached = dist === d;
  }
  return {
    root: new Vector3(base[0], base[1], base[2]),
    mid: new Vector3(mid[0], mid[1], mid[2]),
    end: new Vector3(end[0], end[1], end[2]),
    bendNormal: new Vector3(bendNormal[0], bendNormal[1], bendNormal[2]),
    reached,
  };
}

export class TwoBoneIK {
  constructor(root,mid,end) { this.joints = [root,mid,end]; }
  solve(target,pole=new Vector3(0,1,0)) {
    const [rootW,midW,endW] = this.joints.map(world);
    const a = midW.distanceTo(rootW), b = endW.distanceTo(midW);
    const [tx, ty, tz] = vec3XYZ(target);
    const [px, py, pz] = vec3XYZ(pole, 0, 1, 0);
    const solved = solveTwoBoneRaw(rootW.x, rootW.y, rootW.z, a, b, tx, ty, tz, px, py, pz);
    pose(this.joints,[solved.root,solved.mid,solved.end]);
    const d = solved.end.distanceTo(solved.root);
    this.hingeAngle = a*b ? Math.acos(clamp((a*a+b*b-d*d)/(2*a*b),-1,1)) : 0;
    return {root:solved.root,mid:solved.mid,end:solved.end,bendNormal:solved.bendNormal,reached:solved.reached,hingeAngle:this.hingeAngle};
  }
}

export class FabrikIK {
  constructor(joints,{iterations=32,tolerance=1e-5,pole=null}={}) {
    if (joints.length<2) throw new RangeError('IK requires at least two joints');
    Object.assign(this,{joints,iterations,tolerance,pole});
    this.lastResult = {iterations:0,residual:0,reached:false};
  }
  solve(target,iterations=this.iterations,tolerance=this.tolerance,pole=this.pole) {
    const p = this.joints.map(world), n = p.length-1;
    const lengths = new Float32Array(n);
    for (let i=0;i<n;i++) lengths[i] = p[i+1].distanceTo(p[i]);
    const [tx, ty, tz] = vec3XYZ(target);
    const poleV = pole ?? new Vector3(p[0].x, p[0].y + 1, p[0].z);
    const [px, py, pz] = vec3XYZ(poleV, p[0].x, p[0].y + 1, p[0].z);
    if (bloodEngine?.blood_solve_fabrik_3d && p.length <= 128) {
      const jointBytes = align16(p.length * 12), lenBytes = align16(n * 4);
      const {outPos, iters, residual, reached} = bloodScratch(jointBytes + lenBytes + 16, (ptr, w) => {
        const jPtr = ptr, lPtr = jPtr + jointBytes, sPtr = lPtr + lenBytes;
        const jView = new Float32Array(w.memory.buffer, jPtr, p.length * 3);
        for (let i=0;i<p.length;i++) { jView[i*3] = p[i].x; jView[i*3+1] = p[i].y; jView[i*3+2] = p[i].z; }
        new Float32Array(w.memory.buffer, lPtr, n).set(lengths);
        const ok = w.blood_solve_fabrik_3d(jPtr, p.length * 3, lPtr, n, p.length, tx, ty, tz, px, py, pz, tolerance, Math.max(0, iterations | 0), sPtr, 3);
        const stats = new Float32Array(w.memory.buffer, sPtr, 3);
        return {
          outPos: new Float32Array(w.memory.buffer, jPtr, p.length * 3).slice(),
          iters: Math.round(stats[0]), residual: stats[1], reached: ok === 1,
        };
      });
      for (let i=0;i<p.length;i++) p[i].set(outPos[i*3], outPos[i*3+1], outPos[i*3+2]);
      pose(this.joints, p);
      this.lastResult = {iterations: iters, residual, reached};
      return world(this.joints[n]).distanceTo(new Vector3(tx, ty, tz)) <= tolerance;
    }
    const root = p[0].clone();
    let reach = 0, longest = 0, longestIdx = 0;
    for (let i=0;i<n;i++) { reach += lengths[i]; if (lengths[i] > longest) { longest = lengths[i]; longestIdx = i; } }
    const targetV = new Vector3(tx, ty, tz);
    const axis = direction(targetV.clone().sub(root), new Vector3(0, 1, 0));
    const [bx, by, bz] = bendAxis3d(axis.x, axis.y, axis.z, px - root.x, py - root.y, pz - root.z);
    const bend = new Vector3(bx, by, bz);
    const project = (i,j,len) => {
      const dir = direction(p[i].sub(p[j]),i<j ? axis.clone().multiplyScalar(-1) : axis);
      p[i].copy(dir).multiplyScalar(len).add(p[j]);
    };
    let it = 0;
    const dist = targetV.distanceTo(root), inner = 2 * longest - reach;
    if (iterations > 0) {
      if (n === 2) {
        it = 1;
        const solved = solveTwoBoneRaw(root.x, root.y, root.z, lengths[0], lengths[1], tx, ty, tz, px, py, pz);
        p[1].copy(solved.mid); p[2].copy(solved.end);
      } else if (n === 1 || dist >= reach || dist <= inner) {
        it = 1;
        let along = 0;
        for (let i=0;i<n;i++) {
          along += (dist >= reach || i === longestIdx ? 1 : -1) * lengths[i];
          p[i+1].copy(axis).multiplyScalar(along).add(root);
        }
      } else {
        let maxOff = 0;
        for (let i=1;i<n;i++) maxOff = Math.max(maxOff, p[i].clone().sub(root).cross(axis).length());
        if (maxOff < reach * 1e-3) {
          const height = Math.max(0.15 * reach, 0.5 * (reach - dist));
          for (let i=1;i<n;i++) {
            const t = i / n;
            p[i].add(bend.clone().multiplyScalar(4 * height * t * (1 - t)));
          }
        }
        for (; it < iterations && p[n].distanceTo(targetV) > tolerance; it++) {
          p[n].copy(targetV);
          for (let i=n-1;i>=1;i--) project(i,i+1,lengths[i]);
          p[0].copy(root);
          for (let i=0;i<n;i++) project(i+1,i,lengths[i]);
        }
      }
    }
    pose(this.joints,p);
    const residual = world(this.joints[n]).distanceTo(targetV);
    this.lastResult = {iterations: it, residual, reached: residual <= tolerance};
    return residual <= tolerance;
  }
}

/** Antiparallel-safe clamped 3D Aim IK solver (turrets, heads, weapons). */
export class AimIK {
  constructor(node, {forward = new Vector3(0, 0, 1), up = new Vector3(0, 1, 0), maxAngle = Math.PI} = {}) {
    this.node = node;
    this.forward = forward.clone();
    this.up = up.clone();
    this.maxAngle = maxAngle;
  }
  static solveDirection(origin, currentForward, target, upHint = new Vector3(0, 1, 0), maxAngle = Math.PI) {
    const [ox, oy, oz] = vec3XYZ(origin);
    const [fx, fy, fz] = vec3XYZ(currentForward, 0, 0, 1);
    const [tx, ty, tz] = vec3XYZ(target);
    const [ux, uy, uz] = vec3XYZ(upHint, 0, 1, 0);
    if (bloodEngine?.blood_solve_aim_ik_3d) {
      return bloodScratch(16, (ptr, w) => {
        w.blood_solve_aim_ik_3d(ox, oy, oz, fx, fy, fz, tx, ty, tz, ux, uy, uz, maxAngle, ptr, 4);
        const q = new Float32Array(w.memory.buffer, ptr, 4);
        return new Quaternion(q[0], q[1], q[2], q[3]);
      });
    }
    const [fux, fuy, fuz, fl] = norm3d(fx, fy, fz, 0, 0, 0);
    const [tux, tuy, tuz, tl] = norm3d(tx - ox, ty - oy, tz - oz, 0, 0, 0);
    if (!(maxAngle > 0) || !fl || !tl) return new Quaternion();
    const cx = fuy * tuz - fuz * tuy, cy = fuz * tux - fux * tuz, cz = fux * tuy - fuy * tux;
    const sinA = Math.hypot(cx, cy, cz), dot = fux * tux + fuy * tuy + fuz * tuz;
    if (!(sinA > 1e-12 || dot < 0)) return new Quaternion();
    const [ax, ay, az] = sinA > 1e-12 ? [cx / sinA, cy / sinA, cz / sinA] : bendAxis3d(fux, fuy, fuz, ux, uy, uz);
    const half = 0.5 * Math.min(Math.atan2(sinA, dot), maxAngle);
    const s = Math.sin(half);
    return new Quaternion(ax * s, ay * s, az * s, Math.cos(half)).normalize();
  }
  solve(target, maxAngle = this.maxAngle, up = this.up) {
    const node = this.node;
    node.updateWorldMatrix(true, false);
    const origin = new Vector3().setFromMatrixPosition(node.matrixWorld);
    const worldQ = new Quaternion();
    if (node.getWorldQuaternion) node.getWorldQuaternion(worldQ);
    else {
      let cur = node;
      const chain = [];
      while (cur) { chain.push(cur.quaternion); cur = cur.parent; }
      for (let i = chain.length - 1; i >= 0; i--) worldQ.multiply(chain[i]);
    }
    const curFwd = this.forward.clone().applyQuaternion(worldQ);
    const delta = AimIK.solveDirection(origin, curFwd, target, up, maxAngle);
    const nextWorldQ = delta.clone().multiply(worldQ).normalize();
    if (node.parent) {
      const parentQ = new Quaternion();
      if (node.parent.getWorldQuaternion) node.parent.getWorldQuaternion(parentQ);
      else {
        let cur = node.parent;
        const chain = [];
        while (cur) { chain.push(cur.quaternion); cur = cur.parent; }
        for (let i = chain.length - 1; i >= 0; i--) parentQ.multiply(chain[i]);
      }
      node.quaternion.copy(parentQ.invert().multiply(nextWorldQ)).normalize();
    } else {
      node.quaternion.copy(nextWorldQ);
    }
    node.updateWorldMatrix(true, true);
    return delta;
  }
}

/** Per-bone masked shortest-arc slerp skeletal pose blend (WASM-accelerated when Blood is loaded). */
export function blendSkeletonPoses(a, b, {boneWeights = null, weight = 0.5, boneCount = null, out = null} = {}) {
  const aT = toF32(a.translations), aR = toF32(a.rotations), aS = toF32(a.scales);
  const bT = toF32(b.translations), bR = toF32(b.rotations), bS = toF32(b.scales);
  const maxBones = Math.min(
    (aT.length / 3) | 0, (aR.length / 4) | 0, (aS.length / 3) | 0,
    (bT.length / 3) | 0, (bR.length / 4) | 0, (bS.length / 3) | 0,
  );
  const n = boneCount == null ? maxBones : Math.max(0, Math.min(maxBones, boneCount | 0));
  const outT = out?.translations ?? new Float32Array(n * 3);
  const outR = out?.rotations ?? new Float32Array(n * 4);
  const outS = out?.scales ?? new Float32Array(n * 3);
  if (n === 0) return {translations: outT, rotations: outR, scales: outS, boneCount: 0};
  const bw = boneWeights ? toF32(boneWeights) : null;
  const bwLen = bw ? bw.length : 0;
  if (bloodEngine?.blood_blend_skeleton_poses) {
    const tBytes = align16(n * 12), rBytes = align16(n * 16), bwBytes = align16(bwLen * 4);
    const total = tBytes * 6 + rBytes * 3 + bwBytes;
    const count = bloodScratch(total, (ptr, w) => {
      let off = ptr;
      const take = bytes => { const p = off; off += bytes; return p; };
      const pAT = take(tBytes), pAR = take(rBytes), pAS = take(tBytes);
      const pBT = take(tBytes), pBR = take(rBytes), pBS = take(tBytes);
      const pBW = take(bwBytes);
      const pOT = take(tBytes), pOR = take(rBytes), pOS = take(tBytes);
      new Float32Array(w.memory.buffer, pAT, n * 3).set(aT.subarray(0, n * 3));
      new Float32Array(w.memory.buffer, pAR, n * 4).set(aR.subarray(0, n * 4));
      new Float32Array(w.memory.buffer, pAS, n * 3).set(aS.subarray(0, n * 3));
      new Float32Array(w.memory.buffer, pBT, n * 3).set(bT.subarray(0, n * 3));
      new Float32Array(w.memory.buffer, pBR, n * 4).set(bR.subarray(0, n * 4));
      new Float32Array(w.memory.buffer, pBS, n * 3).set(bS.subarray(0, n * 3));
      if (bwLen) new Float32Array(w.memory.buffer, pBW, bwLen).set(bw);
      const written = w.blood_blend_skeleton_poses(
        pAT, n * 3, pAR, n * 4, pAS, n * 3,
        pBT, n * 3, pBR, n * 4, pBS, n * 3,
        pBW, bwLen, n, weight,
        pOT, n * 3, pOR, n * 4, pOS, n * 3,
      );
      outT.set(new Float32Array(w.memory.buffer, pOT, written * 3));
      outR.set(new Float32Array(w.memory.buffer, pOR, written * 4));
      outS.set(new Float32Array(w.memory.buffer, pOS, written * 3));
      return written;
    });
    return {translations: outT, rotations: outR, scales: outS, boneCount: count};
  }
  const gw = Number.isFinite(weight) ? clamp(weight, 0, 1) : 0;
  for (let i = 0; i < n; i++) {
    const mw = i < bwLen ? (Number.isFinite(bw[i]) ? clamp(bw[i], 0, 1) : 0) : 1;
    const t = gw * mw, u = 1 - t;
    const p = i * 3, q = i * 4;
    const ax = Number.isFinite(aT[p]) ? aT[p] : 0, ay = Number.isFinite(aT[p+1]) ? aT[p+1] : 0, az = Number.isFinite(aT[p+2]) ? aT[p+2] : 0;
    const bx = Number.isFinite(bT[p]) ? bT[p] : 0, by = Number.isFinite(bT[p+1]) ? bT[p+1] : 0, bz = Number.isFinite(bT[p+2]) ? bT[p+2] : 0;
    outT[p] = t === 0 ? ax : t === 1 ? bx : ax * u + bx * t;
    outT[p+1] = t === 0 ? ay : t === 1 ? by : ay * u + by * t;
    outT[p+2] = t === 0 ? az : t === 1 ? bz : az * u + bz * t;
    const sax = Number.isFinite(aS[p]) ? aS[p] : 1, say = Number.isFinite(aS[p+1]) ? aS[p+1] : 1, saz = Number.isFinite(aS[p+2]) ? aS[p+2] : 1;
    const sbx = Number.isFinite(bS[p]) ? bS[p] : 1, sby = Number.isFinite(bS[p+1]) ? bS[p+1] : 1, sbz = Number.isFinite(bS[p+2]) ? bS[p+2] : 1;
    outS[p] = t === 0 ? sax : t === 1 ? sbx : sax * u + sbx * t;
    outS[p+1] = t === 0 ? say : t === 1 ? sby : say * u + sby * t;
    outS[p+2] = t === 0 ? saz : t === 1 ? sbz : saz * u + sbz * t;
    let qax = aR[q], qay = aR[q+1], qaz = aR[q+2], qaw = aR[q+3];
    let la2 = qax*qax + qay*qay + qaz*qaz + qaw*qaw;
    if (!Number.isFinite(la2) || la2 <= 0) { qax = 0; qay = 0; qaz = 0; qaw = 1; }
    else if (Math.abs(la2 - 1) > 1e-7) { const inv = 1 / Math.sqrt(la2); qax *= inv; qay *= inv; qaz *= inv; qaw *= inv; }
    let qbx = bR[q], qby = bR[q+1], qbz = bR[q+2], qbw = bR[q+3];
    let lb2 = qbx*qbx + qby*qby + qbz*qbz + qbw*qbw;
    if (!Number.isFinite(lb2) || lb2 <= 0) { qbx = 0; qby = 0; qbz = 0; qbw = 1; }
    else if (Math.abs(lb2 - 1) > 1e-7) { const inv = 1 / Math.sqrt(lb2); qbx *= inv; qby *= inv; qbz *= inv; qbw *= inv; }
    if (t === 0) { outR[q] = qax; outR[q+1] = qay; outR[q+2] = qaz; outR[q+3] = qaw; }
    else if (t === 1) { outR[q] = qbx; outR[q+1] = qby; outR[q+2] = qbz; outR[q+3] = qbw; }
    else {
      const dot = qax*qbx + qay*qby + qaz*qbz + qaw*qbw;
      const cosT = Math.abs(dot);
      let s0 = u, s1 = t;
      if (cosT < 0.9995) {
        const sinT = Math.sqrt(1 - cosT * cosT), theta = Math.atan2(sinT, cosT);
        s0 = Math.sin(u * theta) / sinT; s1 = Math.sin(t * theta) / sinT;
      }
      if (dot < 0) s1 = -s1;
      let rx = qax * s0 + qbx * s1, ry = qay * s0 + qby * s1, rz = qaz * s0 + qbz * s1, rw = qaw * s0 + qbw * s1;
      const lr = Math.hypot(rx, ry, rz, rw);
      if (lr > 0 && Number.isFinite(lr)) { rx /= lr; ry /= lr; rz /= lr; rw /= lr; } else { rx = 0; ry = 0; rz = 0; rw = 1; }
      outR[q] = rx; outR[q+1] = ry; outR[q+2] = rz; outR[q+3] = rw;
    }
  }
  return {translations: outT, rotations: outR, scales: outS, boneCount: n};
}

/** Zero-alloc morph-target position & normal blender (WASM-accelerated when Blood is loaded). */
export function blendMorphTargets(basePositions, targets, weights, {baseNormals = null, outPositions = null, outNormals = null} = {}) {
  const bPos = toF32(basePositions);
  const vCount = (bPos.length / 3) | 0;
  const wArr = toF32(weights);
  const stride = vCount * 3;
  let tCount = 0, posDeltas = null, nrmDeltas = null;
  if (Array.isArray(targets)) {
    tCount = Math.min(targets.length, wArr.length);
    posDeltas = new Float32Array(tCount * stride);
    let anyNrm = false;
    for (let t = 0; t < tCount; t++) if (targets[t]?.normalDeltas || targets[t]?.normals) { anyNrm = true; break; }
    if (anyNrm) nrmDeltas = new Float32Array(tCount * stride);
    for (let t = 0; t < tCount; t++) {
      const pd = targets[t]?.posDeltas ?? targets[t]?.positions;
      if (pd) posDeltas.set(toF32(pd).subarray(0, stride), t * stride);
      const nd = targets[t]?.normalDeltas ?? targets[t]?.normals;
      if (anyNrm && nd) nrmDeltas.set(toF32(nd).subarray(0, stride), t * stride);
    }
  } else if (targets) {
    posDeltas = toF32(targets.posDeltas ?? targets.positions ?? []);
    nrmDeltas = targets.normalDeltas || targets.normals ? toF32(targets.normalDeltas ?? targets.normals) : null;
    tCount = targets.targetCount != null ? Math.min(targets.targetCount | 0, wArr.length) : (stride ? Math.min((posDeltas.length / stride) | 0, wArr.length) : 0);
  }
  const hasNrm = !!(baseNormals && baseNormals.length >= stride);
  const bNrm = hasNrm ? toF32(baseNormals) : null;
  const oPos = outPositions ?? new Float32Array(stride);
  const oNrm = hasNrm ? (outNormals ?? new Float32Array(stride)) : null;
  if (vCount === 0) return {positions: oPos, normals: oNrm, vertexCount: 0};
  if (bloodEngine?.blood_blend_morph_targets) {
    const vBytes = align16(stride * 4), nBytes = hasNrm ? vBytes : 0;
    const dBytes = align16(tCount * stride * 4), ndBytes = hasNrm && nrmDeltas && nrmDeltas.length >= tCount * stride ? dBytes : 0;
    const wBytes = align16(tCount * 4);
    const written = bloodScratch(vBytes * 2 + nBytes * 2 + dBytes + ndBytes + wBytes + 16, (ptr, w) => {
      let off = ptr;
      const take = bytes => { const p = off; off += bytes; return p; };
      const pBP = take(vBytes), pBN = take(nBytes), pPD = take(dBytes), pND = take(ndBytes), pW = take(wBytes), pOP = take(vBytes), pON = take(nBytes);
      new Float32Array(w.memory.buffer, pBP, stride).set(bPos.subarray(0, stride));
      if (hasNrm) new Float32Array(w.memory.buffer, pBN, stride).set(bNrm.subarray(0, stride));
      if (tCount) {
        new Float32Array(w.memory.buffer, pPD, tCount * stride).set(posDeltas.subarray(0, tCount * stride));
        if (ndBytes) new Float32Array(w.memory.buffer, pND, tCount * stride).set(nrmDeltas.subarray(0, tCount * stride));
        new Float32Array(w.memory.buffer, pW, tCount).set(wArr.subarray(0, tCount));
      }
      const count = w.blood_blend_morph_targets(
        pBP, stride, pBN, hasNrm ? stride : 0,
        pPD, tCount * stride, pND, ndBytes ? tCount * stride : 0,
        vCount, tCount, pW, tCount, pOP, stride, pON, hasNrm ? stride : 0,
      );
      oPos.set(new Float32Array(w.memory.buffer, pOP, count * 3));
      if (hasNrm) oNrm.set(new Float32Array(w.memory.buffer, pON, count * 3));
      return count;
    });
    return {positions: oPos, normals: oNrm, vertexCount: written};
  }
  const blendNrm = !!(hasNrm && nrmDeltas && nrmDeltas.length >= tCount * stride);
  for (let i = 0; i < vCount; i++) {
    const p = i * 3;
    const bx = Number.isFinite(bPos[p]) ? bPos[p] : 0, by = Number.isFinite(bPos[p+1]) ? bPos[p+1] : 0, bz = Number.isFinite(bPos[p+2]) ? bPos[p+2] : 0;
    let px = bx, py = by, pz = bz;
    let bnx = 0, bny = 0, bnz = 0, nx = 0, ny = 0, nz = 0;
    if (hasNrm) {
      bnx = Number.isFinite(bNrm[p]) ? bNrm[p] : 0; bny = Number.isFinite(bNrm[p+1]) ? bNrm[p+1] : 0; bnz = Number.isFinite(bNrm[p+2]) ? bNrm[p+2] : 0;
      nx = bnx; ny = bny; nz = bnz;
    }
    for (let t = 0; t < tCount; t++) {
      const wt = wArr[t];
      if (!Number.isFinite(wt) || wt === 0) continue;
      const d = t * stride + p;
      const dpx = posDeltas[d], dpy = posDeltas[d+1], dpz = posDeltas[d+2];
      if (Number.isFinite(dpx) && Number.isFinite(dpy) && Number.isFinite(dpz)) { px += dpx * wt; py += dpy * wt; pz += dpz * wt; }
      if (blendNrm) {
        const dnx = nrmDeltas[d], dny = nrmDeltas[d+1], dnz = nrmDeltas[d+2];
        if (Number.isFinite(dnx) && Number.isFinite(dny) && Number.isFinite(dnz)) { nx += dnx * wt; ny += dny * wt; nz += dnz * wt; }
      }
    }
    oPos[p] = Number.isFinite(px) ? px : bx; oPos[p+1] = Number.isFinite(py) ? py : by; oPos[p+2] = Number.isFinite(pz) ? pz : bz;
    if (hasNrm) {
      const sx = nx*nx + ny*ny + nz*nz === 0 ? bnx : nx, sy = nx*nx + ny*ny + nz*nz === 0 ? bny : ny, sz = nx*nx + ny*ny + nz*nz === 0 ? bnz : nz;
      const [ux, uy, uz] = norm3d(sx, sy, sz, 0, 0, 0);
      oNrm[p] = ux; oNrm[p+1] = uy; oNrm[p+2] = uz;
    }
  }
  return {positions: oPos, normals: oNrm, vertexCount: vCount};
}

/** Linear-blend skinning with blended upper-3x3 cofactor normals (`det < 0` mirrored-bone safe). */
export function skinMeshCofactor(basePositions, baseNormals, joints, weights, skinMatrices, {vertexCount = null, boneCount = null, outPositions = null, outNormals = null} = {}) {
  const bPos = toF32(basePositions), bNrm = toF32(baseNormals);
  const jArr = toU16(joints), wArr = toF32(weights), mArr = toF32(skinMatrices);
  const maxVerts = Math.min((bPos.length / 3) | 0, (bNrm.length / 3) | 0, (jArr.length / 4) | 0, (wArr.length / 4) | 0);
  const vCount = vertexCount == null ? maxVerts : Math.max(0, Math.min(maxVerts, vertexCount | 0));
  const bCount = boneCount == null ? ((mArr.length / 16) | 0) : Math.max(0, Math.min((mArr.length / 16) | 0, boneCount | 0));
  const stride = vCount * 3;
  const oPos = outPositions ?? new Float32Array(stride);
  const oNrm = outNormals ?? new Float32Array(stride);
  if (vCount === 0) return {positions: oPos, normals: oNrm, vertexCount: 0};
  if (bloodEngine?.blood_skin_mesh_cofactor) {
    const vBytes = align16(stride * 4), jBytes = align16(vCount * 8), wBytes = align16(vCount * 16), mBytes = align16(bCount * 64);
    const written = bloodScratch(vBytes * 4 + jBytes + wBytes + mBytes + 16, (ptr, w) => {
      let off = ptr;
      const take = bytes => { const p = off; off += bytes; return p; };
      const pBP = take(vBytes), pBN = take(vBytes), pJ = take(jBytes), pW = take(wBytes), pM = take(mBytes), pOP = take(vBytes), pON = take(vBytes);
      new Float32Array(w.memory.buffer, pBP, stride).set(bPos.subarray(0, stride));
      new Float32Array(w.memory.buffer, pBN, stride).set(bNrm.subarray(0, stride));
      new Uint16Array(w.memory.buffer, pJ, vCount * 4).set(jArr.subarray(0, vCount * 4));
      new Float32Array(w.memory.buffer, pW, vCount * 4).set(wArr.subarray(0, vCount * 4));
      if (bCount) new Float32Array(w.memory.buffer, pM, bCount * 16).set(mArr.subarray(0, bCount * 16));
      const count = w.blood_skin_mesh_cofactor(
        pBP, stride, pBN, stride, pJ, vCount * 4, pW, vCount * 4, pM, bCount * 16,
        vCount, bCount, pOP, stride, pON, stride,
      );
      oPos.set(new Float32Array(w.memory.buffer, pOP, count * 3));
      oNrm.set(new Float32Array(w.memory.buffer, pON, count * 3));
      return count;
    });
    return {positions: oPos, normals: oNrm, vertexCount: written};
  }
  for (let i = 0; i < vCount; i++) {
    const p = i * 3;
    const bx = Number.isFinite(bPos[p]) ? bPos[p] : 0, by = Number.isFinite(bPos[p+1]) ? bPos[p+1] : 0, bz = Number.isFinite(bPos[p+2]) ? bPos[p+2] : 0;
    const bnx = Number.isFinite(bNrm[p]) ? bNrm[p] : 0, bny = Number.isFinite(bNrm[p+1]) ? bNrm[p+1] : 0, bnz = Number.isFinite(bNrm[p+2]) ? bNrm[p+2] : 0;
    let a0 = 0, a1 = 0, a2 = 0, c0 = 0, c1 = 0, c2 = 0, d0 = 0, d1 = 0, d2 = 0, t0 = 0, t1 = 0, t2 = 0, sum = 0;
    for (let k = 0; k < 4; k++) {
      const slot = i * 4 + k, j = jArr[slot], wt = wArr[slot];
      if (j >= bCount || !Number.isFinite(wt) || wt <= 0) continue;
      const m = j * 16;
      a0 += mArr[m] * wt; a1 += mArr[m+1] * wt; a2 += mArr[m+2] * wt;
      c0 += mArr[m+4] * wt; c1 += mArr[m+5] * wt; c2 += mArr[m+6] * wt;
      d0 += mArr[m+8] * wt; d1 += mArr[m+9] * wt; d2 += mArr[m+10] * wt;
      t0 += mArr[m+12] * wt; t1 += mArr[m+13] * wt; t2 += mArr[m+14] * wt;
      sum += wt;
    }
    let px = bx, py = by, pz = bz, nx = bnx, ny = bny, nz = bnz;
    if (sum > 0) {
      const inv = 1 / sum;
      a0 *= inv; a1 *= inv; a2 *= inv; c0 *= inv; c1 *= inv; c2 *= inv;
      d0 *= inv; d1 *= inv; d2 *= inv; t0 *= inv; t1 *= inv; t2 *= inv;
      const spx = t0 + a0 * bx + c0 * by + d0 * bz;
      const spy = t1 + a1 * bx + c1 * by + d1 * bz;
      const spz = t2 + a2 * bx + c2 * by + d2 * bz;
      if (Number.isFinite(spx) && Number.isFinite(spy) && Number.isFinite(spz)) { px = spx; py = spy; pz = spz; }
      const ca0 = c1 * d2 - c2 * d1, ca1 = c2 * d0 - c0 * d2, ca2 = c0 * d1 - c1 * d0;
      const cb0 = d1 * a2 - d2 * a1, cb1 = d2 * a0 - d0 * a2, cb2 = d0 * a1 - d1 * a0;
      const cc0 = a1 * c2 - a2 * c1, cc1 = a2 * c0 - a0 * c2, cc2 = a0 * c1 - a1 * c0;
      const det = a0 * ca0 + a1 * ca1 + a2 * ca2;
      const sgn = det < 0 ? -1 : 1;
      const rx = (ca0 * bnx + cb0 * bny + cc0 * bnz) * sgn;
      const ry = (ca1 * bnx + cb1 * bny + cc1 * bnz) * sgn;
      const rz = (ca2 * bnx + cb2 * bny + cc2 * bnz) * sgn;
      const [ux, uy, uz] = norm3d(rx, ry, rz, bnx, bny, bnz);
      nx = ux; ny = uy; nz = uz;
    }
    oPos[p] = px; oPos[p+1] = py; oPos[p+2] = pz;
    oNrm[p] = nx; oNrm[p+1] = ny; oNrm[p+2] = nz;
  }
  return {positions: oPos, normals: oNrm, vertexCount: vCount};
}
