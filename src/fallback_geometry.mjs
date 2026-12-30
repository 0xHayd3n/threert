import { Vector3, BufferAttribute, BufferGeometry } from './scene.impl.mjs';
import { engine, wasm } from './engine_abi.mjs';

// All parser/geometry getters share transient slots. Copy before another call or memory.grow.
export function readSlot(g, prim) {
  const w = wasm(), prefix = prim === undefined ? 'rattle_obj_' : 'rattle_glb_prim_';
  function read(name, Type = Float32Array) {
    const n = w[prefix+name+'_len'](prim), ptr = w[prefix+name+'_ptr'](prim);
    return new Type(w.memory.buffer, ptr, n).slice();
  }
  const p = read('positions'), n = read('normals'), uv = read('uvs'), indices = read('indices', Uint32Array);
  if (!p.length || p.length % 3 || indices.length % 3) throw new Error(`Malformed ${prefix} geometry`);
  g.setAttribute('position', new BufferAttribute(p, 3));
  if (indices.length) g.setIndex(new BufferAttribute(indices, 1));
  if (n.length === p.length && n.some(x => x !== 0)) g.setAttribute('normal', new BufferAttribute(n, 3));
  else g.computeVertexNormals();
  if (uv.length === p.length/3*2) g.setAttribute('uv', new BufferAttribute(uv, 2));
  return g;
}
class GeneratedGeometry extends BufferGeometry {
  constructor(preview,kind,...args) {
    super(); this.type = new.target.name;
    // The fixed ABI has no slots for angle ranges or extra subdivisions.
    const slots = [3,3,4,4,3][kind] ?? 4;
    if (!engine?.rattle_build_geometry || args.length>slots) { preview(this,kind,...args); return; }
    const [a=0,b=0,c=0,d=0] = args;
    if (!engine.rattle_build_geometry(kind, a,b,c,d)) throw new Error(`Rattle geometry ${kind} failed`);
    readSlot(this);
  }
}
// The common primitives don't need the extended parametric/icosahedron builders.
export class ProceduralGeometry extends GeneratedGeometry {
  constructor(kind,...args) { super(previewGeometry,kind,...args); }
}
export class BoxGeometry extends GeneratedGeometry {
  constructor(width=1,height=1,depth=1,widthSegments=1,heightSegments=1,depthSegments=1) {
    const extra = [widthSegments,heightSegments,depthSegments];
    super(primitive,0,width,height,depth,...(extra.some(n => n!==1) ? extra : []));
    this.parameters = {width,height,depth,widthSegments,heightSegments,depthSegments};
  }
}
export class SphereGeometry extends GeneratedGeometry {
  constructor(radius=1,widthSegments=32,heightSegments=16,phiStart=0,phiLength=2*Math.PI,thetaStart=0,thetaLength=Math.PI) {
    const extra = phiStart || phiLength!==2*Math.PI || thetaStart || thetaLength!==Math.PI;
    super(primitive,1,radius,widthSegments,heightSegments,...(extra ? [phiStart,phiLength,thetaStart,thetaLength] : []));
    this.parameters = {radius,widthSegments,heightSegments,phiStart,phiLength,thetaStart,thetaLength};
  }
}
export class PlaneGeometry extends ProceduralGeometry { constructor(w=1,h=1,x=1,y=1) { super(2,w,h,x,y); } }

// Standalone preview primitives for clients that have not initialized WASM.
// No file loader or showcase ever substitutes these for a failed Rattle call.
const tau = Math.PI*2;
// Segmented primitives have seams and separate cap vertices. Keep the r169
// index ordering, UV poles and material groups even without an engine slot.
function primitive(g,kind,...args) {
  const position = [], normal = [], uv = [], indices = [];
  const point = new Vector3(), n = new Vector3();
  const count = () => position.length/3;
  function vertex(u,v) {
    position.push(point.x,point.y,point.z); normal.push(n.x,n.y,n.z); uv.push(u,v);
  }
  function box(width,height,depth,sx = 1,sy = 1,sz = 1) {
    const size = [width,height,depth], segments = [sx,sy,sz].map(Math.floor);
    for (const [axis,u,v,side,du,dv] of [[0,2,1,1,-1,-1],[0,2,1,-1,1,-1],[1,0,2,1,1,1],
      [1,0,2,-1,1,-1],[2,0,1,1,1,-1],[2,0,1,-1,-1,-1]]) {
      const start = indices.length, base = count(), nx = segments[u], ny = segments[v];
      point.setComponent(axis,side*size[axis]/2); n.setScalar(0).setComponent(axis,side*size[axis]>0 ? 1 : -1);
      for (let j=0;j<=ny;j++) for (let i=0;i<=nx;i++) {
        point.setComponent(u,du*(i*(size[u]/nx)-size[u]/2)).setComponent(v,dv*(j*(size[v]/ny)-size[v]/2));
        vertex(i/nx,1-j/ny);
        if (i<nx && j<ny) {
          const a = base+j*(nx+1)+i, b = a+nx+1;
          indices.push(a,b,a+1,b,b+1,a+1);
        }
      }
      g.addGroup(start,indices.length-start,g.groups.length);
    }
  }
  function sphere(radius,widthSegments,heightSegments,phiStart = 0,phiLength = tau,thetaStart = 0,thetaLength = Math.PI) {
    const nx = Math.max(3,Math.floor(widthSegments)), ny = Math.max(2,Math.floor(heightSegments));
    const north = thetaStart===0, south = thetaStart+thetaLength>=Math.PI;
    for (let j=0;j<=ny;j++) {
      const v = j/ny, theta = thetaStart+v*thetaLength;
      const offset = !j && north ? .5/nx : j===ny && south ? -.5/nx : 0;
      for (let i=0;i<=nx;i++) {
        const u = i/nx, phi = phiStart+u*phiLength, b = count(), c = b+nx+1;
        point.set(-radius*Math.cos(phi)*Math.sin(theta),radius*Math.cos(theta),radius*Math.sin(phi)*Math.sin(theta));
        n.copy(point).normalize(); vertex(u+offset,1-v);
        if (i<nx && j<ny) {
          if (j || !north) indices.push(b+1,b,c+1);
          if (j<ny-1 || !south) indices.push(b,c,c+1);
        }
      }
    }
  }
  function cylinder(top,bottom,height,radialSegments,heightSegments = 1,open = false,start = 0,length = tau) {
    const nx = Math.floor(radialSegments), ny = Math.floor(heightSegments), slope = (bottom-top)/height;
    for (let j=0;j<=ny;j++) for (let i=0;i<=nx;i++) {
      const u = i/nx, v = j/ny, r = top+v*(bottom-top), t = start+u*length;
      point.set(r*Math.sin(t),height/2-v*height,r*Math.cos(t));
      n.set(Math.sin(t),slope,Math.cos(t)).normalize(); vertex(u,1-v);
    }
    for (let i=0;i<nx;i++) for (let j=0;j<ny;j++) {
      const a = j*(nx+1)+i, b = a+nx+1;
      // r169 gates each triangle by the end radius, even for intermediate rings.
      if (top>0) indices.push(a,b,a+1);
      if (bottom>0) indices.push(b,b+1,a+1);
    }
    g.addGroup(0,indices.length,0);
    if (open) return;
    for (const side of [1,-1]) {
      const r = side===1 ? top : bottom;
      if (r<=0) continue;
      const offset = indices.length, center = count();
      n.set(0,side,0); point.set(0,side*height/2,0);
      for (let i=0;i<nx;i++) vertex(.5,.5);
      for (let i=0;i<=nx;i++) {
        const t = start+(i/nx)*length, c = Math.cos(t), s = Math.sin(t), edge = count();
        point.x = r*s; point.z = r*c; vertex(.5+c*.5,.5+s*.5*side);
        if (i<nx) {
          if (side>0) indices.push(edge,edge+1,center+i);
          else indices.push(edge+1,edge,center+i);
        }
      }
      g.addGroup(offset,indices.length-offset,side===1 ? 1 : 2);
    }
  }
  if (kind===0) box(...args);
  else if (kind===1) sphere(...args);
  else if (kind===4) cylinder(0,...args);
  else cylinder(...args);
  for (const [key,data,size] of [['position',position,3],['normal',normal,3],['uv',uv,2]]) {
    g.setAttribute(key,new BufferAttribute(new Float32Array(data),size));
  }
  const Index = indices.some(i => i>=65535) ? Uint32Array : Uint16Array;
  return g.setIndex(new BufferAttribute(new Index(indices),1));
}
export function previewGeometry(g,kind,...args) {
  if ([0,1,3,4].includes(kind)) return primitive(g,kind,...args);
  const [a,b,c,d] = args, pos = [], uv = [], indices = [];
  function grid(nx, ny, point) {
    nx = Math.max(1, Math.floor(nx)); ny = Math.max(1, Math.floor(ny));
    for (let j = 0; j <= ny; j++) for (let i = 0; i <= nx; i++) {
      const u = i/nx, v = j/ny, k = pos.length/3;
      pos.push(...point(u,v)); uv.push(u,v);
      if (i && j) indices.push(k-nx-2,k-nx-1,k, k-nx-2,k,k-1);
    }
  }
  if (kind === 2) grid(c,d,(u,v) => [(u-.5)*a,(v-.5)*b,0]);
  if (kind === 6) {
    const n = Math.max(2,c);
    grid(d,2*n+1,(u,v) => {
      const t = (v*(2*n+1)-(v>.5?1:0))/(2*n)*Math.PI-Math.PI/2;
      const r = a*Math.cos(t);
      return [r*Math.cos(tau*u),a*Math.sin(t)+Math.sign(v-.5)*b/2,-r*Math.sin(tau*u)];
    });
  }
  if (kind === 5 || kind === 7) {
    function curve(t) {
      if (kind === 5) return new Vector3(a*Math.cos(t),a*Math.sin(t),0);
      const r = a*(1+.5*Math.cos(3*t));
      return new Vector3(r*Math.cos(2*t),r*Math.sin(2*t),a*.5*Math.sin(3*t));
    }
    grid(kind === 5 ? d : c, kind === 5 ? c : d, (u,v) => {
      const p = curve(tau*u), t = curve(tau*u+.001).sub(p).normalize();
      const n = new Vector3().crossVectors(t,new Vector3(0,0,1)).normalize();
      const bt = new Vector3().crossVectors(n,t);
      return p.add(n.multiplyScalar(b*Math.cos(tau*v))).add(bt.multiplyScalar(b*Math.sin(tau*v))).toArray();
    });
  }
  if (kind === 8) {
    const h = (1+Math.sqrt(5))/2;
    const raw = [];
    for (const i of [-1,1]) for (const j of [-h,h]) raw.push(0,i,j, i,j,0, j,0,i);
    const verts = Array.from({length:12}, (_,i) => new Vector3().fromArray(raw,3*i).normalize());
    let tris = [];
    for (let i = 0; i < 12; i++) for (let j = i+1; j < 12; j++) for (let k = j+1; k < 12; k++) {
      const x = verts[i], y = verts[j], z = verts[k];
      if (Math.max(x.distanceTo(y), x.distanceTo(z), y.distanceTo(z)) > 1.06) continue;
      if (x.dot(y.clone().cross(z)) > 0) tris.push(i,j,k); else tris.push(i,k,j);
    }
    const detail = Math.max(0, Math.min(5, Math.floor(b || 0)));
    for (let d = 0; d < detail; d++) {
      const midCache = new Map();
      const mid = (i0, i1) => {
        const key = i0 < i1 ? `${i0}_${i1}` : `${i1}_${i0}`;
        let m = midCache.get(key);
        if (m !== undefined) return m;
        m = verts.length;
        verts.push(verts[i0].clone().add(verts[i1]).normalize());
        midCache.set(key, m);
        return m;
      };
      const next = [];
      for (let t = 0; t < tris.length; t += 3) {
        const i0 = tris[t], i1 = tris[t+1], i2 = tris[t+2];
        const m01 = mid(i0, i1), m12 = mid(i1, i2), m20 = mid(i2, i0);
        next.push(i0, m01, m20, i1, m12, m01, i2, m20, m12, m01, m12, m20);
      }
      tris = next;
    }
    for (let i = 0; i < verts.length; i++) {
      const v = verts[i];
      pos.push(v.x * a, v.y * a, v.z * a);
      uv.push(Math.atan2(v.z, v.x) / tau + 0.5, Math.asin(Math.max(-1, Math.min(1, v.y))) / Math.PI + 0.5);
    }
    for (let i = 0; i < tris.length; i++) indices.push(tris[i]);
  }
  return g.setAttribute('position',new BufferAttribute(new Float32Array(pos),3))
    .setAttribute('uv',new BufferAttribute(new Float32Array(uv),2)).setIndex(indices).computeVertexNormals();
}
