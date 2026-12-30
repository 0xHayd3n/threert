// Signed-volume XPBD on a conforming five-tetrahedra-per-cell lattice.
// Coordinates and collision primitives are local to the resulting Mesh.
import {BufferAttribute, BufferGeometry, Vector3} from './scene.impl.mjs';
import {engine as attachedEngine, bloodEngine as attachedBlood} from './engine_abi.mjs';

function releaseSoftBody(ref) {
  const { w, ptr, bytes, handle, isBlood } = ref;
  ref.w = null; ref.ptr = ref.bytes = ref.handle = 0; ref.isBlood = false;
  if (!w) return;
  if (ptr) {
    if (isBlood) w.blood_free(ptr, bytes);
    else w.rattle_free(ptr, bytes);
  }
  if (handle && !isBlood) w.rattle_softbody_destroy(handle);
}
const sbCleanup = typeof FinalizationRegistry === 'function' ? new FinalizationRegistry(releaseSoftBody) : null;

const stencil = [[0,3,5,6],[1,0,3,5],[2,0,3,6],[4,0,5,6],[7,3,5,6]];
const faces = [[1,2,3],[0,3,2],[0,1,3],[0,2,1]];
function addScaled(p,v,s) { p.x += v.x*s; p.y += v.y*s; p.z += v.z*s; }
function volume(p,[a,b,c,d]) {
  return p[b].clone().sub(p[a]).dot(p[c].clone().sub(p[a]).cross(p[d].clone().sub(p[a])))/6;
}

export class XpbdSolver {
  constructor({gravity=new Vector3(0,-9.81,0),floorY=0,restitution=.35,damping=.1,
    spheres=[],substeps=4,iterations=5}={}) {
    if (![substeps,iterations].every(n => Number.isInteger(n) && n>0)) throw new RangeError('Expected positive solver counts');
    Object.assign(this,{gravity,floorY,restitution,damping,spheres:[...spheres],substeps,iterations});
    this.positions = []; this.previous = []; this.velocities = []; this.invMass = [];
    this.edges = []; this.tets = []; this.gradients = Array.from({length:4},() => new Vector3());
    this.b = new Vector3(); this.c = new Vector3(); this.d = new Vector3();
  }
  addVertex(position,invMass=1) {
    this.positions.push(position); this.previous.push(position.clone());
    this.velocities.push(new Vector3()); this.invMass.push(invMass); return this.positions.length-1;
  }
  pin(i,position) {
    if (position) this.positions[i].copy(position);
    this.invMass[i] = 0; this.velocities[i].set(0,0,0); return this;
  }
  unpin(i,invMass=1) { this.invMass[i] = invMass; return this; }
  addSphere(center,radius) { this.spheres.push({center,radius}); return this; }
  get volume() { return this.tets.reduce((sum,t) => t.torn ? sum : sum+volume(this.positions,t.ids),0); }
  regrowTornConstraints() {
    for (const edge of this.edges) edge.torn = false;
    for (const tet of this.tets) tet.torn = false;
    this.topologyDirty = true; return this;
  }
  _distances(invH2) {
    const {positions:p,invMass:w,d} = this;
    // Sample all strains before applying corrections, independent of edge order.
    for (const e of this.edges) if (!e.torn && p[e.a].distanceTo(p[e.b])>e.restLen*e.maxStretch) e.torn = true;
    for (const e of this.edges) {
      const {a,b} = e;
      if (e.torn || (!w[a] && !w[b])) continue;
      const len = d.subVectors(p[b],p[a]).length();
      if (!len) continue;
      const alpha = e.compliance*invH2;
      const dl = (e.restLen-len-alpha*e.lambda)/(w[a]+w[b]+alpha);
      e.lambda += dl;
      addScaled(p[a],d,-dl*w[a]/len); addScaled(p[b],d,dl*w[b]/len);
    }
  }
  _volumes(invH2) {
    const {positions:p,invMass:w,gradients:g,b,c,d} = this;
    for (const t of this.tets) {
      if (t.torn) continue;
      if (t.edges.some(e => e.torn)) { this.topologyDirty = t.torn = true; continue; }
      const [i,j,k,l] = t.ids;
      b.subVectors(p[j],p[i]); c.subVectors(p[k],p[i]); d.subVectors(p[l],p[i]);
      g[1].crossVectors(c,d).multiplyScalar(1/6);
      g[2].crossVectors(d,b).multiplyScalar(1/6);
      g[3].crossVectors(b,c).multiplyScalar(1/6);
      g[0].copy(g[1]).add(g[2]).add(g[3]).multiplyScalar(-1);
      const alpha = t.compliance*invH2;
      let denom = alpha;
      for (let q=0;q<4;q++) denom += w[t.ids[q]]*g[q].dot(g[q]);
      if (!denom) continue;
      const dl = (t.restVolume-b.dot(g[1])-alpha*t.lambda)/denom;
      t.lambda += dl;
      for (let q=0;q<4;q++) addScaled(p[t.ids[q]],g[q],dl*w[t.ids[q]]);
    }
  }
  _collisions() {
    const {positions:p,invMass:w,d} = this;
    for (let i=0;i<p.length;i++) if (w[i]) {
      for (const {center,radius} of this.spheres) {
        const distance = d.subVectors(p[i],center).length();
        if (distance<radius) {
          if (!distance) d.set(0,1,0);
          p[i].copy(center); addScaled(p[i],d,radius/(distance || 1));
        }
      }
      p[i].y = Math.max(this.floorY,p[i].y);
    }
  }
  step(dt) {
    if (!(dt>0)) return this;
    const h = dt/this.substeps, invH2 = 1/(h*h), drag = 1/(1+this.damping*h);
    const {positions:p,previous,velocities:v,invMass:w} = this;
    for (let s=0;s<this.substeps;s++) {
      for (let i=0;i<p.length;i++) if (w[i]) {
        previous[i].copy(p[i]); addScaled(v[i],this.gravity,h);
        addScaled(p[i],v[i].multiplyScalar(drag),h);
      }
      for (const e of this.edges) e.lambda = 0;
      for (const t of this.tets) t.lambda = 0;
      for (let k=0;k<this.iterations;k++) {
        this._distances(invH2); this._volumes(invH2); this._collisions();
      }
      for (let i=0;i<p.length;i++) if (w[i]) {
        const incoming = v[i].y;
        v[i].subVectors(p[i],previous[i]).multiplyScalar(1/h);
        if (p[i].y<=this.floorY && incoming<0) v[i].y = -this.restitution*incoming;
      }
    }
    return this;
  }
}

export class SoftBodyLattice extends XpbdSolver {
  constructor({nx=1,ny=1,nz=1,spacing=1,origin=new Vector3(),edgeCompliance=1e-6,
    volumeCompliance=0,maxStretch=2,engine:customEngine,...solver}={}) {
    super(solver);
    if (![nx,ny,nz].every(n => Number.isInteger(n) && n>0) || !(spacing>0)) throw new RangeError('Invalid lattice dimensions');
    Object.assign(this,{nx,ny,nz,spacing});
    this._customEngine = customEngine;
    this._origin = { x: origin?.x ?? 0, y: origin?.y ?? 0, z: origin?.z ?? 0 };
    this._edgeCompliance = edgeCompliance;
    this._volumeCompliance = volumeCompliance;
    this._maxStretch = maxStretch;
    this._wasmRef = { w: null, handle: 0, ptr: 0, bytes: 0, isBlood: false };
    for (let z=0;z<=nz;z++) for (let y=0;y<=ny;y++) for (let x=0;x<=nx;x++) {
      this.addVertex(new Vector3(x,y,z).multiplyScalar(spacing).add(origin));
    }
    const edgeMap = new Map(), p = this.positions;
    for (let z=0;z<nz;z++) for (let y=0;y<ny;y++) for (let x=0;x<nx;x++) {
      // Flip the stencil on alternate cells: adjacent surface triangulations
      // agree across all three axes, so internal faces cancel pairwise.
      const parity = (x+y+z)&1;
      for (const pattern of stencil) {
        const ids = pattern.map(bit => {
          const c = bit^parity;
          return this.index(x+(c&1),y+((c>>1)&1),z+(c>>2));
        });
        const rest = volume(p,ids);
        if (rest<0) [ids[1],ids[2]] = [ids[2],ids[1]];
        const edges = [];
        for (let j=0;j<3;j++) for (let k=j+1;k<4;k++) {
          const a = Math.min(ids[j],ids[k]), b = Math.max(ids[j],ids[k]), key = a*p.length+b;
          if (!edgeMap.has(key)) {
            const edge = {a,b,restLen:p[a].distanceTo(p[b]),compliance:edgeCompliance,maxStretch,torn:false};
            this.edges.push(edge); edgeMap.set(key,edge);
          }
          edges.push(edgeMap.get(key));
        }
        this.tets.push({ids,edges,restVolume:Math.abs(rest),compliance:volumeCompliance,torn:false});
      }
    }
    this.geometry = new BufferGeometry().setAttribute('position',new BufferAttribute(new Float32Array(p.length*3),3))
      .setAttribute('normal',new BufferAttribute(new Float32Array(p.length*3),3));
    this.topologyDirty = true; this.syncGeometry();
  }
  static buildTetBox(nx,ny,nz,spacing=1,opts={}) { return new SoftBodyLattice({...opts,nx,ny,nz,spacing}); }
  index(x,y,z) { return x+(this.nx+1)*(y+(this.ny+1)*z); }
  _surface() {
    const surface = new Map();
    for (const t of this.tets) if (!t.torn) for (const corners of faces) {
      const face = corners.map(i => t.ids[i]), key = [...face].sort((a,b) => a-b).join(':');
      if (!surface.delete(key)) surface.set(key,face);
    }
    this.geometry.setIndex([...surface.values()].flat()); this.topologyDirty = false;
  }
  // Call after editing rest lengths, volumes or connectivity in place.
  markTopologyDirty() {
    this._packedTopology = null;
    this.topologyDirty = true;
    return this;
  }
  syncGeometry() {
    if (this.topologyDirty) this._surface();
    const {position,normal} = this.geometry.attributes, indices = this.geometry.index.array;
    const {positions:p,b,c,d} = this;
    // Retain attribute identities so both backends can update existing buffers.
    normal.array.fill(0);
    for (let i=0;i<indices.length;i+=3) {
      const a = p[indices[i]];
      d.crossVectors(b.subVectors(p[indices[i+1]],a),c.subVectors(p[indices[i+2]],a));
      for (let k=i;k<i+3;k++) {
        const j = 3*indices[k];
        normal.array[j] += d.x; normal.array[j+1] += d.y; normal.array[j+2] += d.z;
      }
    }
    for (let i=0;i<p.length;i++) {
      p[i].toArray(position.array,3*i); d.fromArray(normal.array,3*i).normalize().toArray(normal.array,3*i);
    }
    position.needsUpdate = normal.needsUpdate = true;
    this.geometry.boundingBox = this.geometry.boundingSphere = null;
    return this;
  }
  _releaseWasm() {
    const ref = this._wasmRef;
    if (!ref) return;
    sbCleanup?.unregister(ref);
    this._packedTopology = null;
    releaseSoftBody(ref);
  }
  _stepBlood(bw, dt) {
    const nv = this.positions.length, ne = this.edges.length, nt = this.tets.length, ns = this.spheres.length;
    if (!nv || this.substeps > 256 || this.iterations > 256) return false;
    const ref = this._wasmRef;
    if (ref.w && (!ref.isBlood || ref.w !== bw)) this._releaseWasm();
    let off = 0;
    const take = (n, sz) => { off = (off + 15) & ~15; const a = off; off += Math.max(1, n) * sz; return a; };
    const posO = take(nv * 3, 4), prevO = take(nv * 3, 4), velO = take(nv * 3, 4), invO = take(nv, 4);
    const eIdsO = take(ne * 2, 4), eRestO = take(ne, 4), eLamO = take(ne, 4), eTornO = take(ne, 1);
    const tIdsO = take(nt * 4, 4), tEdgesO = take(nt * 6, 4), tRestO = take(nt, 4), tLamO = take(nt, 4), tTornO = take(nt, 1);
    const sphO = take(ns * 4, 4), prmO = take(12, 4);
    const need = (off + 15) & ~15;
    if (!ref.ptr || need > ref.bytes) {
      if (ref.ptr) this._releaseWasm();
      const alloc = Math.ceil(need / 4096) * 4096 || 4096;
      const ptr = bw.blood_alloc(alloc, 16) >>> 0;
      if (!ptr) return false;
      ref.w = bw; ref.ptr = ptr; ref.bytes = alloc; ref.isBlood = true;
      sbCleanup?.register(this, ref, ref);
    }
    const base = ref.ptr, buf = bw.memory.buffer;
    const pV = new Float32Array(buf, base + posO, nv * 3);
    const vV = new Float32Array(buf, base + velO, nv * 3);
    // Offsets remain valid through memory.grow. New slabs, changed counts and
    // explicit edits invalidate the packed indices and rest data, not a tear.
    const topology = this._packedTopology;
    if (!topology || this.topologyDirty || topology.nv !== nv || topology.ne !== ne || topology.nt !== nt ||
        topology.edges !== this.edges || topology.tets !== this.tets) {
      const eIds = new Uint32Array(buf, base + eIdsO, ne * 2);
      const eRest = new Float32Array(buf, base + eRestO, ne);
      const edgeIdxMap = new Map();
      for (let i = 0; i < ne; i++) {
        const edge = this.edges[i];
        edgeIdxMap.set(edge, i);
        eIds[i * 2] = edge.a; eIds[i * 2 + 1] = edge.b;
        eRest[i] = edge.restLen;
      }
      const tIds = new Uint32Array(buf, base + tIdsO, nt * 4);
      const tEdges = new Uint32Array(buf, base + tEdgesO, nt * 6);
      const tRest = new Float32Array(buf, base + tRestO, nt);
      for (let i = 0; i < nt; i++) {
        const tet = this.tets[i];
        tIds.set(tet.ids, i * 4);
        for (let k = 0; k < 6; k++) tEdges[i * 6 + k] = edgeIdxMap.get(tet.edges[k]) ?? 0;
        tRest[i] = tet.restVolume;
      }
      this._packedTopology = { nv, ne, nt, edges: this.edges, tets: this.tets };
    }
    const mV = new Float32Array(buf, base + invO, nv);
    for (let i = 0; i < nv; i++) {
      const p = this.positions[i], v = this.velocities[i], o = i * 3;
      pV[o] = p.x; pV[o + 1] = p.y; pV[o + 2] = p.z;
      vV[o] = v.x; vV[o + 1] = v.y; vV[o + 2] = v.z;
      // invMass is public: pin/unpin and direct edits update just the changed slots.
      const mass = Math.fround(this.invMass[i]);
      if (mV[i] !== mass) mV[i] = mass;
    }
    const eTorn = new Uint8Array(buf, base + eTornO, ne);
    const tTorn = new Uint8Array(buf, base + tTornO, nt);
    for (let i = 0; i < ne; i++) eTorn[i] = this.edges[i].torn;
    for (let i = 0; i < nt; i++) tTorn[i] = this.tets[i].torn;
    const sV = new Float32Array(buf, base + sphO, Math.max(1, ns * 4));
    for (let i = 0; i < ns; i++) {
      const { center, radius } = this.spheres[i], o = i * 4;
      sV[o] = center.x; sV[o + 1] = center.y; sV[o + 2] = center.z; sV[o + 3] = radius;
    }
    const prm = new Float32Array(buf, base + prmO, 12);
    const g = this.gravity;
    prm[0] = dt; prm[1] = g.x; prm[2] = g.y; prm[3] = g.z;
    prm[4] = this.floorY; prm[5] = this.restitution; prm[6] = this.damping;
    prm[7] = this.substeps; prm[8] = this.iterations;
    prm[9] = this._edgeCompliance; prm[10] = this._volumeCompliance; prm[11] = this._maxStretch;

    const rc = bw.blood_softbody_step_xpbd(
      base + posO, nv * 3, base + prevO, nv * 3, base + velO, nv * 3, base + invO, nv, nv,
      base + eIdsO, Math.max(1, ne * 2), base + eRestO, Math.max(1, ne), base + eLamO, Math.max(1, ne), base + eTornO, Math.max(1, ne), ne,
      base + tIdsO, Math.max(1, nt * 4), base + tEdgesO, Math.max(1, nt * 6), base + tRestO, Math.max(1, nt), base + tLamO, Math.max(1, nt), base + tTornO, Math.max(1, nt), nt,
      base + sphO, Math.max(1, ns * 4), ns, base + prmO, 12
    );
    if (rc < 0) return false;
    const outBuf = bw.memory.buffer;
    const outP = new Float32Array(outBuf, base + posO, nv * 3);
    const outV = new Float32Array(outBuf, base + velO, nv * 3);
    for (let i = 0; i < nv; i++) {
      const o = i * 3;
      this.positions[i].set(outP[o], outP[o + 1], outP[o + 2]);
      this.velocities[i].set(outV[o], outV[o + 1], outV[o + 2]);
    }
    const outET = new Uint8Array(outBuf, base + eTornO, Math.max(1, ne));
    for (let i = 0; i < ne; i++) this.edges[i].torn = outET[i] !== 0;
    const outTT = new Uint8Array(outBuf, base + tTornO, Math.max(1, nt));
    for (let i = 0; i < nt; i++) {
      const torn = outTT[i] !== 0;
      if (torn && !this.tets[i].torn) this.topologyDirty = true;
      this.tets[i].torn = torn;
    }
    return true;
  }
  _ensureWasm() {
    const w = this._customEngine === null ? null : (this._customEngine ?? attachedEngine);
    const ref = this._wasmRef;
    // A Blood slab has a pointer but no Rattle handle. Release by owner before
    // assigning a new engine, otherwise its pointer may be reused in another heap.
    if (ref.w && (ref.isBlood || ref.w !== w)) this._releaseWasm();
    if (!w || typeof w.rattle_softbody_step !== 'function') return null;
    if (ref.handle) return w;
    const id = w.rattle_softbody_create_box(
      this.nx, this.ny, this.nz, this.spacing,
      this._origin.x, this._origin.y, this._origin.z,
      this._edgeCompliance, this._volumeCompliance, this._maxStretch,
    );
    if (!id) return null;
    ref.w = w; ref.handle = id; ref.isBlood = false;
    sbCleanup?.register(this, ref, ref);
    return w;
  }
  _ensureScratch(w, bytes) {
    const ref = this._wasmRef;
    if (bytes <= ref.bytes && ref.ptr) return ref.ptr;
    if (ref.ptr) { w.rattle_free(ref.ptr, ref.bytes); ref.ptr = 0; ref.bytes = 0; }
    const alloc = Math.ceil(bytes / 64) * 64 || 64;
    const ptr = w.rattle_alloc(alloc);
    if (!ptr) return 0;
    ref.ptr = ptr; ref.bytes = alloc;
    return ptr;
  }
  _stepWasm(w, dt) {
    const id = this._wasmRef.handle, n = this.positions.length, spheres = this.spheres;
    if (!id || this.substeps > 256 || this.iterations > 256) return false;
    const g = this.gravity;
    if (!w.rattle_softbody_set_params(id, g.x, g.y, g.z, this.floorY, this.restitution, this.damping, this.substeps, this.iterations)) {
      return false;
    }
    const posBytes = n * 12, velBytes = n * 12, massBytes = n * 4, sphBytes = spheres.length * 16;
    const base = this._ensureScratch(w, posBytes + velBytes + massBytes + sphBytes);
    if (!base) return false;
    const posPtr = base, velPtr = posPtr + posBytes, massPtr = velPtr + velBytes, sphPtr = massPtr + massBytes;
    const pView = new Float32Array(w.memory.buffer, posPtr, n * 3);
    const vView = new Float32Array(w.memory.buffer, velPtr, n * 3);
    const mView = new Float32Array(w.memory.buffer, massPtr, n);
    for (let i = 0; i < n; i++) {
      const p = this.positions[i], v = this.velocities[i], o = i * 3;
      pView[o] = p.x; pView[o + 1] = p.y; pView[o + 2] = p.z;
      vView[o] = v.x; vView[o + 1] = v.y; vView[o + 2] = v.z;
      mView[i] = this.invMass[i];
    }
    if (!w.rattle_softbody_set_state(id, posPtr, velPtr, massPtr, n)) return false;
    if (spheres.length) {
      const sView = new Float32Array(w.memory.buffer, sphPtr, spheres.length * 4);
      for (let i = 0; i < spheres.length; i++) {
        const { center, radius } = spheres[i], o = i * 4;
        sView[o] = center.x; sView[o + 1] = center.y; sView[o + 2] = center.z; sView[o + 3] = radius;
      }
      if (!w.rattle_softbody_set_spheres(id, sphPtr, spheres.length)) return false;
    } else if (!w.rattle_softbody_set_spheres(id, 0, 0)) {
      return false;
    }
    if (!w.rattle_softbody_step(id, dt)) return false;
    const outPos = new Float32Array(w.memory.buffer, w.rattle_softbody_positions_ptr(id), n * 3);
    const outVel = new Float32Array(w.memory.buffer, w.rattle_softbody_velocities_ptr(id), n * 3);
    for (let i = 0; i < n; i++) {
      const o = i * 3;
      this.positions[i].set(outPos[o], outPos[o + 1], outPos[o + 2]);
      this.velocities[i].set(outVel[o], outVel[o + 1], outVel[o + 2]);
    }
    const eLen = this.edges.length;
    if (eLen) {
      const te = new Uint8Array(w.memory.buffer, w.rattle_softbody_torn_edges_ptr(id), eLen);
      for (let i = 0; i < eLen; i++) this.edges[i].torn = te[i] !== 0;
    }
    const tLen = this.tets.length;
    if (tLen) {
      const tt = new Uint8Array(w.memory.buffer, w.rattle_softbody_torn_tets_ptr(id), tLen);
      for (let i = 0; i < tLen; i++) {
        const torn = tt[i] !== 0;
        if (torn && !this.tets[i].torn) this.topologyDirty = true;
        this.tets[i].torn = torn;
      }
    }
    return true;
  }
  regrowTornConstraints() {
    super.regrowTornConstraints();
    if (this._wasmRef.handle && this._wasmRef.w) this._wasmRef.w.rattle_softbody_regrow(this._wasmRef.handle);
    return this.syncGeometry();
  }
  step(dt) {
    if (dt > 0) {
      const bw = this._customEngine === null ? null
        : (this._customEngine?.blood_softbody_step_xpbd ? this._customEngine
          : (this._customEngine === undefined && attachedBlood?.blood_softbody_step_xpbd ? attachedBlood : null));
      if (bw && this._stepBlood(bw, dt)) {
        return this.syncGeometry();
      }
      const w = this._ensureWasm();
      if (!w || !this._stepWasm(w, dt)) super.step(dt);
    }
    return this.syncGeometry();
  }
  dispose() { this._releaseWasm(); this.geometry.dispose(); }
}
