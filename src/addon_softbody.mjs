// Signed-volume XPBD on a conforming five-tetrahedra-per-cell lattice.
// Coordinates and collision primitives are local to the resulting Mesh.
import {BufferAttribute, BufferGeometry, Vector3} from './scene.impl.mjs';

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
    volumeCompliance=0,maxStretch=2,...solver}={}) {
    super(solver);
    if (![nx,ny,nz].every(n => Number.isInteger(n) && n>0) || !(spacing>0)) throw new RangeError('Invalid lattice dimensions');
    Object.assign(this,{nx,ny,nz,spacing});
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
  regrowTornConstraints() { super.regrowTornConstraints(); return this.syncGeometry(); }
  step(dt) { super.step(dt); return this.syncGeometry(); }
  dispose() { this.geometry.dispose(); }
}
