import {BufferAttribute, BufferGeometry, LineBasicMaterial, LineSegments, Vector3} from './scene.impl.mjs';
import {engine as attachedEngine, bloodEngine as attachedBlood} from './engine_abi.mjs';

const navCleanup = typeof FinalizationRegistry === 'function'
  ? new FinalizationRegistry(ref => {
      if (ref.handle && ref.w) { ref.w.rattle_nav_destroy?.(ref.handle); ref.handle = 0; }
      ref.w = null;
    })
  : null;

const asPoint = point => point?.x === undefined ? new Vector3().fromArray(point) : new Vector3().copy(point);
const side = (a,b,c) => (b.x-a.x)*(c.z-a.z)-(b.z-a.z)*(c.x-a.x);
const sameXZ = (a,b) => a.x===b.x && a.z===b.z;
const clamp = (v,a,b) => Math.max(a,Math.min(b,v));
const distanceSq = (a,b) => (a.x-b.x)**2+(a.y-b.y)**2+(a.z-b.z)**2;

function buildWasmNavMesh(w, attr, index, maxSlopeAngle) {
  const vertCount = attr.count;
  const posFloats = vertCount * 3;
  for (let i = 0; i < posFloats; i++) {
    if (!Number.isFinite(attr.array[i])) throw new RangeError('Non-finite navigation vertex');
  }
  const idxLen = index?.length ?? vertCount;
  if (index) {
    for (let i = 0; i + 2 < idxLen; i += 3) {
      const a = index[i], b = index[i + 1], c = index[i + 2];
      if (!(a >= 0 && a < vertCount && b >= 0 && b < vertCount && c >= 0 && c < vertCount)) {
        throw new RangeError('Invalid navigation triangle');
      }
    }
  }
  if (vertCount === 0 || idxLen < 3) return new NavMesh([], []);
  const posBytes = posFloats * 4;
  const idxCount = index ? index.length : 0;
  const idxBytes = idxCount * 4;
  const total = posBytes + idxBytes;
  const base = w.rattle_alloc(total);
  if (!base) throw new Error(`Cannot allocate ${total} WASM bytes for navmesh`);
  let handle = 0;
  try {
    const posDst = new Float32Array(w.memory.buffer, base, posFloats);
    if (attr.array instanceof Float32Array && attr.array.length >= posFloats) {
      posDst.set(attr.array.length === posFloats ? attr.array : attr.array.subarray(0, posFloats));
    } else {
      for (let i = 0; i < posFloats; i++) posDst[i] = attr.array[i];
    }
    let idxPtr = 0;
    if (idxCount) {
      idxPtr = base + posBytes;
      new Uint32Array(w.memory.buffer, idxPtr, idxCount).set(index);
    }
    handle = w.rattle_nav_build(base, posFloats, idxPtr, idxCount, Math.cos(maxSlopeAngle));
  } finally {
    w.rattle_free(base, total);
  }
  if (!handle) throw new Error('WASM navmesh build failed');
  const polyCount = w.rattle_nav_poly_count(handle);
  const vertices = [], polys = [];
  if (polyCount > 0) {
    const pv = new Uint32Array(w.memory.buffer, w.rattle_nav_poly_verts_ptr(handle), polyCount * 3);
    const pn = new Int32Array(w.memory.buffer, w.rattle_nav_poly_neighbors_ptr(handle), polyCount * 3);
    const remap = new Int32Array(vertCount).fill(-1);
    for (let i = 0; i < polyCount * 3; i++) {
      const rep = pv[i];
      if (remap[rep] < 0) {
        remap[rep] = vertices.length;
        vertices.push(new Vector3().fromArray(attr.array, rep * 3));
      }
    }
    for (let p = 0; p < polyCount; p++) {
      const o = p * 3;
      const corners = [remap[pv[o]], remap[pv[o + 1]], remap[pv[o + 2]]];
      const a = vertices[corners[0]], b = vertices[corners[1]], c = vertices[corners[2]];
      const normal = new Vector3().subVectors(b, a).cross(new Vector3().subVectors(c, a));
      const len = normal.length();
      polys.push({
        vertices: corners,
        neighbors: [pn[o], pn[o + 1], pn[o + 2]],
        center: a.clone().add(b).add(c).multiplyScalar(1 / 3),
        area: len * 0.5,
        normal: normal.multiplyScalar(1 / len),
      });
    }
  }
  const nav = new NavMesh(vertices, polys);
  nav._attachWasm(w, handle);
  return nav;
}

// Walkable polygons wind clockwise in XZ (positive Y normals). Neighbour j
// lies across vertices j and (j+1)%3. Exact xyz welding joins attribute seams.
export class NavMeshBuilder {
  static fromGeometry(geometry,{maxSlopeAngle=Math.PI/4,engine:customEngine}={}) {
    const attr=geometry.attributes.position, index=geometry.index?.array;
    if (attr?.itemSize!==3 || !(maxSlopeAngle>=0 && maxSlopeAngle<=Math.PI/2)) {
      throw new RangeError('Expected xyz vertices and a slope angle between 0 and π/2');
    }
    const w = customEngine === null ? null : (customEngine ?? attachedEngine);
    if (w && typeof w.rattle_nav_build === 'function') {
      return buildWasmNavMesh(w, attr, index, maxSlopeAngle);
    }
    const vertices=[], polys=[], ids=new Uint32Array(attr.count), weld=new Map(), edges=new Map();
    for (let i=0;i<attr.count;i++) {
      const v=new Vector3().fromArray(attr.array,3*i);
      if (!Number.isFinite(v.x+v.y+v.z)) throw new RangeError('Non-finite navigation vertex');
      const key=`${v.x},${v.y},${v.z}`;
      if (!weld.has(key)) { weld.set(key,vertices.length); vertices.push(v); }
      ids[i]=weld.get(key);
    }
    const cos=Math.cos(maxSlopeAngle);
    for (let i=0;i+2<(index?.length ?? ids.length);i+=3) {
      const corners=[ids[index?.[i] ?? i],ids[index?.[i+1] ?? i+1],ids[index?.[i+2] ?? i+2]];
      const a=vertices[corners[0]], b=vertices[corners[1]], c=vertices[corners[2]];
      if (!a || !b || !c) throw new RangeError('Invalid navigation triangle');
      const normal=new Vector3().subVectors(b,a).cross(new Vector3().subVectors(c,a));
      const length=normal.length();
      if (!length || normal.y<cos*length) continue;
      const id=polys.length, neighbors=[-1,-1,-1];
      const poly={vertices:corners,neighbors,center:a.clone().add(b).add(c).multiplyScalar(1/3),
        area:length*.5,normal:normal.multiplyScalar(1/length)};
      polys.push(poly);
      for (let j=0;j<3;j++) {
        const u=corners[j], v=corners[(j+1)%3], opposite=`${v}:${u}`, other=edges.get(opposite);
        if (other) {
          neighbors[j]=other.id; polys[other.id].neighbors[other.j]=id;
          edges.delete(opposite);
        } else edges.set(`${u}:${v}`,{id,j});
      }
    }
    return new NavMesh(vertices,polys);
  }
}

// True 3D closest point, not nearest centroid. A point in the plane projection
// outside a face must be closest to one of its three closed edge segments.
function project(vertices,poly,p,out) {
  const ids=poly.vertices, a=vertices[ids[0]], b=vertices[ids[1]], c=vertices[ids[2]], n=poly.normal;
  const h=(p.x-a.x)*n.x+(p.y-a.y)*n.y+(p.z-a.z)*n.z;
  out.set(p.x-n.x*h,p.y-n.y*h,p.z-n.z*h);
  if (side(a,b,out)<=0 && side(b,c,out)<=0 && side(c,a,out)<=0) return h*h;
  let best=Infinity;
  for (let j=0;j<3;j++) {
    const u=vertices[ids[j]], v=vertices[ids[(j+1)%3]];
    const dx=v.x-u.x, dy=v.y-u.y, dz=v.z-u.z;
    const t=clamp(((p.x-u.x)*dx+(p.y-u.y)*dy+(p.z-u.z)*dz)/(dx*dx+dy*dy+dz*dz),0,1);
    const x=u.x+dx*t, y=u.y+dy*t, z=u.z+dz*t;
    const d=(p.x-x)**2+(p.y-y)**2+(p.z-z)**2;
    if (d<best) { best=d; out.set(x,y,z); }
  }
  return best;
}

function enqueue(heap,id,score) {
  let i=heap.length;
  while (i) {
    const parent=(i-1)>>1;
    if (heap[parent].score<=score) break;
    heap[i]=heap[parent]; i=parent;
  }
  heap[i]={id,score};
}
function dequeue(heap) {
  const id=heap[0].id, last=heap.pop();
  if (!heap.length) return id;
  let i=0;
  while (2*i+1<heap.length) {
    let j=i*2+1;
    if (j+1<heap.length && heap[j+1].score<heap[j].score) j++;
    if (last.score<=heap[j].score) break;
    heap[i]=heap[j]; i=j;
  }
  heap[i]=last;
  return id;
}

// A* ties on a grid can leave the best straight line just outside its chosen
// corridor. Test connectivity *on the segment*, including tied vertex exits.
function clearSegment(nav,source,dest,p,q,visited) {
  const stack=[source]; visited.fill(0); visited[source]=1;
  while (stack.length) {
    const id=stack.pop();
    if (id===dest) return true;
    const poly=nav.polys[id];
    for (let j=0;j<3;j++) {
      const other=poly.neighbors[j];
      if (other<0 || visited[other]) continue;
      const a=nav.vertices[poly.vertices[j]], b=nav.vertices[poly.vertices[(j+1)%3]];
      if (Math.min(a.x,b.x)<=Math.max(p.x,q.x) && Math.min(p.x,q.x)<=Math.max(a.x,b.x) &&
          Math.min(a.z,b.z)<=Math.max(p.z,q.z) && Math.min(p.z,q.z)<=Math.max(a.z,b.z) &&
          side(p,q,a)*side(p,q,b)<=0 && side(a,b,p)*side(a,b,q)<=0) {
        visited[other]=1; stack.push(other);
      }
    }
  }
  return false;
}

// Narrow the portal wedge until a new edge crosses the opposite leg. Commit
// that corner and retry from its portal, preserving the corner's elevation.
function funnel(portals) {
  let apex=portals[0][0], left=apex, right=apex, li=0, ri=0;
  const path=[apex.clone()];
  for (let i=1;i<portals.length;i++) {
    const [l,r]=portals[i];
    // A start on a shared edge is already through that portal.
    if (side(l,r,apex)===0 && (l.x-apex.x)*(r.x-apex.x)+(l.z-apex.z)*(r.z-apex.z)<=0) continue;
    if (side(apex,right,r)>=0) {
      if (sameXZ(apex,right) || sameXZ(apex,left) || side(apex,left,r)<0) { right=r; ri=i; }
      else {
        apex=left; path.push(apex.clone());
        right=apex; ri=li; i=li; continue;
      }
    }
    if (side(apex,left,l)<=0) {
      if (sameXZ(apex,left) || sameXZ(apex,right) || side(apex,right,l)>0) { left=l; li=i; }
      else {
        apex=right; path.push(apex.clone());
        left=apex; li=ri; i=ri;
      }
    }
  }
  const goal=portals[portals.length-1][0];
  if (distanceSq(apex,goal)>0) path.push(goal.clone());
  return path;
}

export class NavMesh {
  constructor(vertices=[],polys=[]) {
    this.vertices=vertices; this.polys=polys;
    this._wasmRef = { w: null, handle: 0 };
    this._bloodPack = null;
  }
  _ensureBloodPack(bw) {
    if (!bw?.blood_nav_find_nearest || !this.polys.length) return null;
    if (this._bloodPack && this._bloodPack.bw === bw && this._bloodPack.pc === this.polys.length) return this._bloodPack;
    this._releaseBloodPack();
    const nv = this.vertices.length, pc = this.polys.length;
    const vBytes = nv * 12, pvBytes = pc * 12, pnBytes = pc * 12;
    const pvOff = (vBytes + 15) & ~15;
    const pnOff = (pvOff + pvBytes + 15) & ~15;
    const ptOff = (pnOff + pnBytes + 15) & ~15;
    const total = ptOff + 16;
    const ptr = bw.blood_alloc(total, 16) >>> 0;
    if (!ptr) return null;
    const buf = bw.memory.buffer;
    const vArr = new Float32Array(buf, ptr, nv * 3);
    for (let i = 0; i < nv; i++) { const v = this.vertices[i]; vArr[i * 3] = v.x; vArr[i * 3 + 1] = v.y; vArr[i * 3 + 2] = v.z; }
    const pvArr = new Uint32Array(buf, ptr + pvOff, pc * 3);
    const pnArr = new Float32Array(buf, ptr + pnOff, pc * 3);
    for (let i = 0; i < pc; i++) {
      const p = this.polys[i];
      pvArr[i * 3] = p.vertices[0]; pvArr[i * 3 + 1] = p.vertices[1]; pvArr[i * 3 + 2] = p.vertices[2];
      pnArr[i * 3] = p.normal.x; pnArr[i * 3 + 1] = p.normal.y; pnArr[i * 3 + 2] = p.normal.z;
    }
    this._bloodPack = { bw, ptr, bytes: total, nv, pc, pvOff, pnOff, ptOff };
    return this._bloodPack;
  }
  _releaseBloodPack() {
    const bp = this._bloodPack;
    if (bp && bp.ptr) { try { bp.bw.blood_free(bp.ptr, bp.bytes); } catch {} }
    this._bloodPack = null;
  }
  _attachWasm(w, handle) {
    this.dispose();
    this._wasmRef.w = w;
    this._wasmRef.handle = handle;
    navCleanup?.register(this, this._wasmRef, this._wasmRef);
  }
  dispose() {
    this._releaseBloodPack();
    const ref = this._wasmRef;
    if (!ref || !ref.handle) return;
    navCleanup?.unregister(ref);
    ref.w?.rattle_nav_destroy?.(ref.handle);
    ref.handle = 0;
    ref.w = null;
  }
  findNearestPoly(point) {
    const ref = this._wasmRef;
    const x = point?.x !== undefined ? point.x : point[0];
    const y = point?.y !== undefined ? point.y : point[1];
    const z = point?.z !== undefined ? point.z : point[2];
    if (attachedBlood?.blood_nav_find_nearest && !ref.handle && Number.isFinite(x + y + z)) {
      const bp = this._ensureBloodPack(attachedBlood);
      if (bp) {
        return bp.bw.blood_nav_find_nearest(
          bp.ptr, bp.nv * 3, bp.ptr + bp.pvOff, bp.pc * 3, bp.ptr + bp.pnOff, bp.pc * 3,
          bp.pc, x, y, z, bp.ptr + bp.ptOff, 3
        );
      }
    }
    if (ref.handle && ref.w?.rattle_nav_find_nearest) {
      if (Number.isFinite(x + y + z)) return ref.w.rattle_nav_find_nearest(ref.handle, x, y, z);
    }
    const p=asPoint(point), out=new Vector3();
    let best=Infinity, id=-1;
    for (let i=0;i<this.polys.length;i++) {
      const d=project(this.vertices,this.polys[i],p,out);
      if (d<best) { id=i; best=d; }
      if (!best) break;
    }
    return id;
  }
  findPath(start,goal) {
    const ref = this._wasmRef;
    if (ref.handle && ref.w?.rattle_nav_find_path) {
      const sx = start?.x !== undefined ? start.x : start[0];
      const sy = start?.y !== undefined ? start.y : start[1];
      const sz = start?.z !== undefined ? start.z : start[2];
      const gx = goal?.x !== undefined ? goal.x : goal[0];
      const gy = goal?.y !== undefined ? goal.y : goal[1];
      const gz = goal?.z !== undefined ? goal.z : goal[2];
      if (Number.isFinite(sx + sy + sz + gx + gy + gz)) {
        const count = ref.w.rattle_nav_find_path(ref.handle, sx, sy, sz, gx, gy, gz);
        if (count <= 0) return [];
        const data = new Float32Array(ref.w.memory.buffer, ref.w.rattle_nav_path_ptr(ref.handle), count * 3);
        const out = new Array(count);
        for (let i = 0; i < count; i++) out[i] = new Vector3(data[i * 3], data[i * 3 + 1], data[i * 3 + 2]);
        return out;
      }
    }
    const {vertices,polys}=this, n=polys.length;
    start=asPoint(start); goal=asPoint(goal);
    const source=this.findNearestPoly(start), dest=this.findNearestPoly(goal);
    if (source<0 || dest<0) return [];
    const heap=[], closed=new Uint8Array(n), prev=new Int32Array(n), costs=new Float64Array(n).fill(Infinity);
    costs[source]=0; enqueue(heap,source,0);
    while (heap.length) {
      const id=dequeue(heap);
      if (closed[id]) continue;
      closed[id]=1;
      if (id===dest) break;
      const poly=polys[id];
      for (let j=0;j<3;j++) {
        const next=poly.neighbors[j];
        if (next<0 || closed[next]) continue;
        const center=polys[next].center, g=costs[id]+poly.center.distanceTo(center);
        if (g<costs[next]) {
          prev[next]=id*3+j; costs[next]=g;
          enqueue(heap,next,g+center.distanceTo(polys[dest].center));
        }
      }
    }
    if (!closed[dest]) return [];
    const portals=[[goal,goal]];
    for (let id=dest;id!==source;) {
      const edge=prev[id]; id=Math.floor(edge/3);
      const v=polys[id].vertices;
      portals.push([vertices[v[edge%3]],vertices[v[(edge+1)%3]]]);
    }
    portals.push([start,start]);
    const path=funnel(portals.reverse());
    if (path.length>2 && clearSegment(this,source,dest,start,goal,closed)) return [start,goal];
    return path;
  }
  createDebugHelper(color=0x33ddaa) {
    const positions=[];
    for (let i=0;i<this.polys.length;i++) {
      const {vertices:v,neighbors}=this.polys[i];
      for (let j=0;j<3;j++) if (neighbors[j]<i) {
        this.vertices[v[j]].toArray(positions,positions.length);
        this.vertices[v[(j+1)%3]].toArray(positions,positions.length);
      }
    }
    const g=new BufferGeometry().setAttribute('position',new BufferAttribute(Float32Array.from(positions),3));
    return new LineSegments(g,new LineBasicMaterial({color}));
  }
}

function limit(v,speed) {
  const length=v.length();
  if (length>speed) v.multiplyScalar(speed/length);
}

// Reciprocal velocity correction at predicted closest approach. A deterministic
// lateral preference breaks symmetry for two agents on exactly reciprocal paths.
function avoid(a,b,dt) {
  const x=b.position.x-a.position.x, z=b.position.z-a.position.z, radius=a.radius+b.radius;
  const d=Math.hypot(x,z), nx=d ? x/d : 1, nz=d ? z/d : 0;
  const vx=a.velocity.x-b.velocity.x, vz=a.velocity.z-b.velocity.z;
  const closing=nx*vx+nz*vz;
  let cx=0, cz=0;
  if (d<radius) {
    const speed=Math.max(0,closing+(radius-d)/dt);
    cx=nx*speed; cz=nz*speed;
  } else if (closing>0) {
    const t=clamp((x*vx+z*vz)/(vx*vx+vz*vz),dt,Math.max(1,dt));
    const dx=x-vx*t, dz=z-vz*t, gap=Math.hypot(dx,dz);
    if (gap<radius) {
      const speed=(radius-gap)/t;
      cx=(gap>1e-5 ? dx/gap : -nz)*speed;
      cz=(gap>1e-5 ? dz/gap : nx)*speed;
    }
    const extra=Math.max(0,closing-cx*nx-cz*nz-(d-radius)/dt);
    cx+=nx*extra; cz+=nz*extra;
  } else return;
  const share=!b.maxSpeed ? 1 : !a.maxSpeed ? 0 : .5;
  a.velocity.x-=cx*share; a.velocity.z-=cz*share;
  b.velocity.x+=cx*(1-share); b.velocity.z+=cz*(1-share);
  limit(a.velocity,a.maxSpeed); limit(b.velocity,b.maxSpeed);
}

export class NavCrowd {
  constructor(navMesh) {
    this.navMesh=navMesh; this.agents=new Map(); this._active=[]; this._nextId=0;
    this._candidate=new Vector3(); this._nearest=new Vector3(); this._projected=new Vector3();
  }
  addAgent(pos,{radius=.25,maxSpeed=2}={}) {
    if (!(radius>=0 && maxSpeed>=0 && Number.isFinite(radius+maxSpeed))) throw new RangeError('Invalid agent radius or speed');
    const position=asPoint(pos), id=this._nextId++, velocity=new Vector3();
    const agent={id,position,velocity,desiredVelocity:new Vector3(),radius,maxSpeed,path:[],waypoint:0};
    this.agents.set(id,agent); this._active.push(agent);
    return id;
  }
  getAgent(id) { return this.agents.get(id); }
  setAgentTarget(id,goal) {
    const agent=this.agents.get(id);
    if (!agent) return false;
    agent.path=this.navMesh.findPath(agent.position,goal);
    agent.waypoint=1;
    return agent.path.length>0;
  }
  removeAgent(id) {
    const agent=this.agents.get(id);
    if (!agent) return false;
    this._active.splice(this._active.indexOf(agent),1);
    return this.agents.delete(id);
  }
  update(dt) {
    if (!(dt>0 && Number.isFinite(dt))) return this;
    const steps=Math.min(128,Math.ceil(dt/.1)), delta=dt/steps;
    const ref = this.navMesh?._wasmRef;
    const n = this._active.length;
    if (n && !ref?.handle && attachedBlood?.blood_nav_step_crowd && this.navMesh?.polys?.length) {
      const bp = this.navMesh._ensureBloodPack(attachedBlood);
      if (bp) {
        const bw = bp.bw, bytes = Math.ceil((n * 44) / 16) * 16 || 16;
        const ptr = bw.blood_alloc(bytes, 16) >>> 0;
        if (ptr) {
          try {
            for (let step = 0; step < steps; step++) this._advanceBlood(delta, bp, ptr);
            return this;
          } finally {
            bw.blood_free(ptr, bytes);
          }
        }
      }
    }
    if (n && ref?.handle && ref.w?.rattle_nav_step_crowd) {
      const w = ref.w, bytes = n * 44;
      const ptr = w.rattle_alloc(bytes);
      if (ptr) {
        try {
          for (let step = 0; step < steps; step++) this._advanceWasm(delta, w, ref.handle, ptr);
          return this;
        } finally {
          w.rattle_free(ptr, bytes);
        }
      }
    }
    for (let step=0;step<steps;step++) this._advance(delta);
    return this;
  }
  _advanceBlood(dt, bp, ptr) {
    const bw = bp.bw, agents = this._active, n = agents.length;
    const buf = new Float32Array(bw.memory.buffer, ptr, n * 11);
    for (let i = 0; i < n; i++) {
      const a = agents[i];
      const desired = a.desiredVelocity.set(0, 0, 0);
      while (a.waypoint < a.path.length) {
        const target = a.path[a.waypoint], distance = a.position.distanceTo(target);
        if (distance < 1e-5) { a.waypoint++; continue; }
        desired.subVectors(target, a.position).multiplyScalar(Math.min(a.maxSpeed / distance, 1 / dt));
        break;
      }
      a.velocity.copy(desired);
      const o = i * 11;
      buf[o] = a.position.x; buf[o + 1] = a.position.y; buf[o + 2] = a.position.z;
      buf[o + 3] = a.velocity.x; buf[o + 4] = a.velocity.y; buf[o + 5] = a.velocity.z;
      buf[o + 6] = desired.x; buf[o + 7] = desired.y; buf[o + 8] = desired.z;
      buf[o + 9] = a.radius; buf[o + 10] = a.maxSpeed;
    }
    const ok = bw.blood_nav_step_crowd(
      bp.ptr, bp.nv * 3, bp.ptr + bp.pvOff, bp.pc * 3, bp.ptr + bp.pnOff, bp.pc * 3,
      bp.pc, ptr, n * 11, n, dt
    );
    if (ok < 0) { this._advance(dt); return; }
    const out = new Float32Array(bw.memory.buffer, ptr, n * 11);
    for (let i = 0; i < n; i++) {
      const a = agents[i], o = i * 11;
      a.position.set(out[o], out[o + 1], out[o + 2]);
      a.velocity.set(out[o + 3], out[o + 4], out[o + 5]);
    }
  }
  _advanceWasm(dt, w, navId, ptr) {
    const agents = this._active, n = agents.length;
    const buf = new Float32Array(w.memory.buffer, ptr, n * 11);
    for (let i = 0; i < n; i++) {
      const a = agents[i];
      const desired = a.desiredVelocity.set(0, 0, 0);
      while (a.waypoint < a.path.length) {
        const target = a.path[a.waypoint], distance = a.position.distanceTo(target);
        if (distance < 1e-5) { a.waypoint++; continue; }
        desired.subVectors(target, a.position).multiplyScalar(Math.min(a.maxSpeed / distance, 1 / dt));
        break;
      }
      a.velocity.copy(desired);
      const o = i * 11;
      buf[o] = a.position.x; buf[o + 1] = a.position.y; buf[o + 2] = a.position.z;
      buf[o + 3] = a.velocity.x; buf[o + 4] = a.velocity.y; buf[o + 5] = a.velocity.z;
      buf[o + 6] = desired.x; buf[o + 7] = desired.y; buf[o + 8] = desired.z;
      buf[o + 9] = a.radius; buf[o + 10] = a.maxSpeed;
    }
    const ok = w.rattle_nav_step_crowd(navId, ptr, n, dt);
    if (ok < 0) { this._advance(dt); return; }
    const out = new Float32Array(w.memory.buffer, ptr, n * 11);
    for (let i = 0; i < n; i++) {
      const a = agents[i], o = i * 11;
      a.position.set(out[o], out[o + 1], out[o + 2]);
      a.velocity.set(out[o + 3], out[o + 4], out[o + 5]);
    }
  }
  _advance(dt) {
    const agents=this._active, nav=this.navMesh;
    for (const a of agents) {
      const desired=a.desiredVelocity.set(0,0,0);
      while (a.waypoint<a.path.length) {
        const target=a.path[a.waypoint], distance=a.position.distanceTo(target);
        if (distance<1e-5) { a.waypoint++; continue; }
        desired.subVectors(target,a.position).multiplyScalar(Math.min(a.maxSpeed/distance,1/dt));
        break;
      }
      a.velocity.copy(desired);
    }
    for (let i=0;i<agents.length;i++) for (let j=i+1;j<agents.length;j++) avoid(agents[i],agents[j],dt);
    for (const a of agents) {
      if (!a.velocity.dot(a.velocity)) continue;
      const next=this._candidate.copy(a.velocity).multiplyScalar(dt).add(a.position);
      let best=Infinity;
      // Keep lateral avoidance on the surface, even at a wall or a ramp.
      for (let i=0;i<nav.polys.length;i++) {
        const d=project(nav.vertices,nav.polys[i],next,this._projected);
        if (d<best) { best=d; this._nearest.copy(this._projected); }
        if (!best) break;
      }
      if (best<Infinity) a.position.copy(this._nearest);
    }
  }
}
