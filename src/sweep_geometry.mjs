import { BufferGeometry, BufferAttribute, Vector3 } from './scene.impl.mjs';
import { buildExtrudeGeometry } from './three_geometry_ext.mjs';

const tau = Math.PI*2;
function finish(g,positions,uv,indices) {
  g.setAttribute('position',new BufferAttribute(Float32Array.from(positions),3));
  g.setAttribute('uv',new BufferAttribute(Float32Array.from(uv),2));
  g.setIndex(indices).computeVertexNormals();
}
function grid(g,cols,rows,point) {
  const positions = [], uv = [], indices = [];
  for (let j=0;j<=rows;j++) for (let i=0;i<=cols;i++) {
    const u = i/cols, v = j/rows, a = j*(cols+1)+i, b = a+cols+1;
    positions.push(...point(u,v,j)); uv.push(u,v);
    if (i<cols && j<rows) indices.push(a,a+1,b,b,a+1,b+1);
  }
  finish(g,positions,uv,indices);
}
export class RingGeometry extends BufferGeometry {
  constructor(inner=.5,outer=1,segments=32,rows=1,start=0,length=tau) {
    super();
    grid(this,segments,rows,(u,v) => {
      const r = outer+(inner-outer)*v, a = start+length*u;
      return [Math.cos(a)*r,Math.sin(a)*r,0];
    });
  }
}
export class LatheGeometry extends BufferGeometry {
  constructor(points,segments=32,start=0,length=tau) {
    super();
    grid(this,segments,points.length-1,(u,_,j) => {
      const {x,y} = points[j], a = start+length*u;
      return [x*Math.sin(a),y,x*Math.cos(a)];
    });
  }
}
export class TubeGeometry extends BufferGeometry {
  constructor(path,segments=64,radius=1,sides=8,closed=false) {
    super();
    const sample = t => path.getPointAt ? path.getPointAt(t) : path.getPoint(t);
    const centers = Array.from({length:segments+1},(_,i) => sample(closed && i===segments ? 0 : i/segments));
    let normal, binormal;
    grid(this,sides,segments,(u,_,i) => {
      if (!u) {
        const before = centers[i-1] ?? centers[closed ? segments-1 : 0];
        const after = centers[i+1] ?? centers[closed ? 1 : segments];
        const tangent = new Vector3().subVectors(after,before).normalize();
        // Transport the previous normal into the new section plane to avoid flips.
        if (!normal || Math.abs(normal.dot(tangent)) > .999) normal = Math.abs(tangent.y)<.9 ? new Vector3(0,1,0) : new Vector3(1,0,0);
        binormal = new Vector3().crossVectors(tangent,normal).normalize();
        normal = new Vector3().crossVectors(binormal,tangent);
      }
      const x = radius*Math.cos(tau*u), y = radius*Math.sin(tau*u);
      return centers[i].clone().add(normal.clone().multiplyScalar(x)).add(binormal.clone().multiplyScalar(y)).toArray();
    });
  }
}
// Straight extrusion of a convex 2D profile. Duplicate wall vertices so the
// end caps and adjacent facets retain crisp, independent normals.
export class ExtrudeGeometry extends BufferGeometry {
  constructor(shape, options = {}) {
    super();
    const isShape = Array.isArray(shape) && shape[0]?.extractPoints || shape?.extractPoints || options.bevelEnabled || (options.steps ?? 1) > 1;
    if (isShape) {
      const built = buildExtrudeGeometry(shape, options);
      this.attributes = built.attributes; this.index = built.index; this.groups = built.groups;
      this.drawRange = built.drawRange; this.version++;
      return;
    }
    const { depth = 1 } = options;
    const points = [...(shape.getPoints?.() ?? shape)];
    const first = points[0], last = points.at(-1);
    if (first.x === last.x && first.y === last.y) points.pop();
    const n = points.length, positions = [], uv = [], indices = [];
    if (n < 3) throw new RangeError('Expected at least three profile points');
    if (points.reduce((sum,p,i) => sum+p.x*points[(i+1)%n].y-p.y*points[(i+1)%n].x,0) < 0) points.reverse();
    for (const z of [0,depth]) for (const p of points) { positions.push(p.x,p.y,z); uv.push(p.x,p.y); }
    for (let i=1;i<n-1;i++) indices.push(0,i+1,i,n,n+i,n+i+1);
    for (let i=0;i<n;i++) {
      const a = points[i], b = points[(i+1)%n], k = positions.length/3;
      positions.push(a.x,a.y,0,b.x,b.y,0,b.x,b.y,depth,a.x,a.y,depth);
      uv.push(0,0,1,0,1,1,0,1); indices.push(k,k+1,k+2,k,k+2,k+3);
    }
    finish(this,positions,uv,indices);
  }
}
