import { Color, Vector2, Vector3 } from './scene.impl.mjs';
import { MathUtils } from './three_core_utils.mjs';

const tau = 2*Math.PI;
const equal = (a,b) => a.x === b.x && a.y === b.y && a.z === b.z;
const distance = (a,b) => Math.hypot(a.x-b.x,a.y-b.y,(a.z ?? 0)-(b.z ?? 0));
const angle = (a,b) => Math.acos(MathUtils.clamp(a.dot(b),-1,1));
function rotate(v,axis,theta) {
  const c = Math.cos(theta), along = axis.dot(v)*(1-c), cross = axis.clone().cross(v);
  return v.multiplyScalar(c).add(cross.multiplyScalar(Math.sin(theta))).add(axis.clone().multiplyScalar(along));
}
function sample(n,fn) { return Array.from({length:n+1},(_,i) => fn(i/(n || 1))); }

export class Curve {
  type = 'Curve'; arcLengthDivisions = 200; needsUpdate = false;
  getPoint() { throw new Error('Curve subclasses must implement getPoint(t, target)'); }
  getPointAt(u,target) { return this.getPoint(this.getUtoTmapping(u),target); }
  getPoints(divisions = 5) { return sample(divisions,t => this.getPoint(t)); }
  getSpacedPoints(divisions = 5) { return sample(divisions,u => this.getPointAt(u)); }
  getLength() { return this.getLengths().at(-1); }
  getLengths(divisions = this.arcLengthDivisions) {
    if (!this.needsUpdate && this.cacheArcLengths?.length === divisions+1) return this.cacheArcLengths;
    const lengths = [0];
    let prev = this.getPoint(0);
    for (let i=1;i<=divisions;i++) {
      const current = this.getPoint(i/divisions);
      lengths.push(lengths[i-1]+distance(current,prev)); prev = current;
    }
    this.needsUpdate = false; return this.cacheArcLengths = lengths;
  }
  updateArcLengths() { this.needsUpdate = true; this.getLengths(); }
  getUtoTmapping(u,distanceAlong) {
    const lengths = this.getLengths(), n = lengths.length-1, d = distanceAlong ?? u*lengths[n];
    if (d <= 0) return 0;
    if (d >= lengths[n]) return 1;
    let lo = 0, hi = n;
    while (hi-lo > 1) {
      const mid = (hi+lo)>>>1;
      if (lengths[mid] <= d) lo = mid; else hi = mid;
    }
    return (lo+(d-lengths[lo])/(lengths[hi]-lengths[lo]))/n;
  }
  getTangent(t,target) {
    const a = this.getPoint(Math.max(0,t-.0001)), b = this.getPoint(Math.min(1,t+.0001));
    const length = distance(a,b) || 1;
    return (target ?? a).set((b.x-a.x)/length,(b.y-a.y)/length,((b.z ?? 0)-(a.z ?? 0))/length);
  }
  getTangentAt(u,target) { return this.getTangent(this.getUtoTmapping(u),target); }
  computeFrenetFrames(segments,closed = false) {
    const tangents = sample(segments,t => this.getTangentAt(t,new Vector3()).normalize());
    const t0 = tangents[0], axes = [new Vector3(1,0,0),new Vector3(0,1,0),new Vector3(0,0,1)];
    const axis = axes.reduce((a,b) => Math.abs(a.dot(t0)) < Math.abs(b.dot(t0)) ? a : b);
    const normals = [t0.clone().cross(t0.clone().cross(axis)).normalize()];
    const binormals = [t0.clone().cross(normals[0])];
    // Parallel transport avoids flips through inflection points.
    for (let i=1;i<=segments;i++) {
      const prev = tangents[i-1], t = tangents[i], turn = prev.clone().cross(t);
      const normal = normals[i-1].clone();
      if (turn.length() > Number.EPSILON) rotate(normal,turn.normalize(),angle(prev,t));
      normals.push(normal); binormals.push(t.clone().cross(normal));
    }
    if (closed && segments) {
      const a = normals[0], b = normals[segments];
      const correction = Math.atan2(t0.dot(b.clone().cross(a)),a.dot(b))/segments;
      for (let i=1;i<=segments;i++) {
        rotate(normals[i],tangents[i],i*correction);
        binormals[i].crossVectors(tangents[i],normals[i]);
      }
    }
    return {tangents,normals,binormals};
  }
  clone() { return new this.constructor().copy(this); }
  copy(curve) { this.arcLengthDivisions = curve.arcLengthDivisions; this.cacheArcLengths = undefined; return this; }
  toJSON() {
    return {metadata:{version:4.6,type:'Curve',generator:'Curve.toJSON'},type:this.type,arcLengthDivisions:this.arcLengthDivisions};
  }
  fromJSON(json) { this.arcLengthDivisions = json.arcLengthDivisions ?? 200; this.cacheArcLengths = undefined; return this; }
}

export class CurvePath extends Curve {
  type = 'CurvePath'; curves = []; autoClose = false;
  add(curve) { this.curves.push(curve); this.cacheLengths = this.cacheArcLengths = undefined; return this; }
  closePath() {
    if (!this.curves.length) return this;
    const first = this.curves[0].getPoint(0), last = this.curves.at(-1).getPoint(1);
    if (!equal(first,last)) this.add('z' in first ? new LineCurve3(last,first) : new LineCurve(last,first));
    return this;
  }
  getPoint(t,target) {
    const lengths = this.getCurveLengths(), d = t*this.getLength();
    const i = lengths.findIndex(end => end >= d);
    if (i < 0) return null;
    const curve = this.curves[i], length = curve.getLength();
    return curve.getPointAt(length ? 1-(lengths[i]-d)/length : 0,target);
  }
  getLength() { return this.getCurveLengths().at(-1) ?? 0; }
  getCurveLengths() {
    if (this.cacheLengths?.length === this.curves.length) return this.cacheLengths;
    let sum = 0;
    return this.cacheLengths = this.curves.map(c => sum += c.getLength());
  }
  updateArcLengths() {
    this.cacheLengths = this.cacheArcLengths = undefined;
    for (const curve of this.curves) curve.updateArcLengths();
    this.getCurveLengths();
  }
  getSpacedPoints(divisions = 40) {
    const points = this.curves.length ? sample(divisions,t => this.getPoint(t)) : [];
    if (this.autoClose && points.length) points.push(points[0]);
    return points;
  }
  getPoints(divisions = 12) {
    const points = [];
    for (const c of this.curves) {
      const n = c.isEllipseCurve ? divisions*2 : c.isLineCurve || c.isLineCurve3 ? 1 : c.isSplineCurve ? divisions*c.points.length : divisions;
      for (const p of c.getPoints(n)) if (!points.length || !equal(points.at(-1),p)) points.push(p);
    }
    if (this.autoClose && points.length && !equal(points[0],points.at(-1))) points.push(points[0]);
    return points;
  }
  copy(path) {
    super.copy(path); this.curves = path.curves.map(c => c.clone()); this.autoClose = path.autoClose;
    this.cacheLengths = undefined; return this;
  }
  toJSON() { return {...super.toJSON(),autoClose:this.autoClose,curves:this.curves.map(c => c.toJSON())}; }
  fromJSON(json) {
    super.fromJSON(json); this.curves = json.curves.map(c => new curveTypes[c.type]().fromJSON(c));
    this.autoClose = json.autoClose; this.cacheLengths = undefined; return this;
  }
}

// Control points are public mutable fields. Evaluate their coordinates directly, including 2D targets.
function polynomial(Vector,keys,evaluate) {
  return class extends Curve {
    constructor(...controls) {
      super(); keys.forEach((key,i) => { this[key] = controls[i] ?? new Vector(); });
    }
    getPoint(t,out = new Vector()) {
      const values = keys.map(key => this[key]);
      const at = k => evaluate(t,...values.map(v => v[k]));
      return out.set(at('x'),at('y'),Vector === Vector3 ? at('z') : 0);
    }
    copy(src) { super.copy(src); for (const key of keys) this[key].copy(src[key]); return this; }
    toJSON() { const json = super.toJSON(); for (const key of keys) json[key] = this[key].toArray(); return json; }
    fromJSON(json) { super.fromJSON(json); for (const key of keys) this[key].set(...json[key]); return this; }
  };
}
const linear = (t,a,b) => (1-t)*a+t*b;
const quadratic = (t,a,b,c) => (1-t)**2*a+2*(1-t)*t*b+t*t*c;
const cubic = (t,a,b,c,d) => (1-t)**3*a+3*(1-t)**2*t*b+3*(1-t)*t*t*c+t**3*d;
const lineKeys = ['v1','v2'], quadKeys = ['v0','v1','v2'], cubicKeys = [...quadKeys,'v3'];
export class LineCurve extends polynomial(Vector2,lineKeys,linear) {
  type = 'LineCurve'; isLineCurve = true;
  getPointAt(t,target) { return this.getPoint(t,target); }
  getTangent(t,target = new Vector2()) {
    const length = distance(this.v1,this.v2) || 1;
    return target.set((this.v2.x-this.v1.x)/length,(this.v2.y-this.v1.y)/length,0);
  }
}
export class LineCurve3 extends polynomial(Vector3,lineKeys,linear) {
  type = 'LineCurve3'; isLineCurve3 = true;
  getPointAt(t,target) { return this.getPoint(t,target); }
  getTangent(t,target = new Vector3()) { return target.subVectors(this.v2,this.v1).normalize(); }
}
export class QuadraticBezierCurve extends polynomial(Vector2,quadKeys,quadratic) { type = 'QuadraticBezierCurve'; isQuadraticBezierCurve = true; }
export class QuadraticBezierCurve3 extends polynomial(Vector3,quadKeys,quadratic) { type = 'QuadraticBezierCurve3'; isQuadraticBezierCurve3 = true; }
export class CubicBezierCurve extends polynomial(Vector2,cubicKeys,cubic) { type = 'CubicBezierCurve'; isCubicBezierCurve = true; }
export class CubicBezierCurve3 extends polynomial(Vector3,cubicKeys,cubic) { type = 'CubicBezierCurve3'; isCubicBezierCurve3 = true; }

function hermite(t,a,b,ma,mb) {
  return a+(ma+t*(3*(b-a)-2*ma-mb+t*(2*(a-b)+ma+mb)))*t;
}
class PointCurve extends Curve {
  constructor(points = []) { super(); this.points = points; }
  copy(src) { super.copy(src); this.points = src.points.map(p => p.clone()); return this; }
  toJSON() { return {...super.toJSON(),points:this.points.map(p => p.toArray())}; }
  fromJSON(json) { super.fromJSON(json); this.points = json.points.map(p => p.length === 3 ? new Vector3(...p) : new Vector2(...p)); return this; }
}
export class SplineCurve extends PointCurve {
  type = 'SplineCurve'; isSplineCurve = true;
  getPoint(t,out = new Vector2()) {
    const p = this.points,n = p.length-1;
    if (n < 1) return n ? out.set(0,0) : out.copy(p[0]);
    const u = n*t, i = Math.min(n-1,Math.floor(u));
    const a = p[i-1] ?? p[i], b = p[i], c = p[i+1], d = p[i+2] ?? c;
    const at = k => hermite(u-i,b[k],c[k],(c[k]-a[k])/2,(d[k]-b[k])/2);
    return out.set(at('x'),at('y'),0);
  }
}
export class CatmullRomCurve3 extends PointCurve {
  type = 'CatmullRomCurve3'; isCatmullRomCurve3 = true;
  constructor(points = [],closed = false,curveType = 'centripetal',tension = .5) {
    super(points); Object.assign(this,{closed,curveType,tension});
  }
  getPoint(t,out = new Vector3()) {
    const p = this.points,n = p.length;
    if (n < 2) return n ? out.copy(p[0]) : out.setScalar(0);
    const u = t*(this.closed ? n : n-1), i = Math.min(Math.floor(u),this.closed ? n-1 : n-2);
    const b = p[i], c = p[(i+1)%n];
    const a = this.closed ? p[(i+n-1)%n] : p[i-1] ?? b.clone().multiplyScalar(2).sub(c);
    const d = this.closed ? p[(i+2)%n] : p[i+2] ?? c.clone().multiplyScalar(2).sub(b);
    let h0,h1,h2;
    if (this.curveType !== 'catmullrom') {
      const alpha = this.curveType === 'chordal' ? 1 : .5;
      h0 = a.distanceTo(b)**alpha; h1 = b.distanceTo(c)**alpha; h2 = c.distanceTo(d)**alpha;
      if (h1 < 1e-4) h1 = 1;
      if (h0 < 1e-4) h0 = h1;
      if (h2 < 1e-4) h2 = h1;
    }
    const at = k => {
      const left = b[k]-a[k], mid = c[k]-b[k], right = d[k]-c[k];
      const mb = h1 ? h1*(left/h0-(c[k]-a[k])/(h0+h1))+mid : this.tension*(c[k]-a[k]);
      const mc = h1 ? h1*(right/h2-(d[k]-b[k])/(h1+h2))+mid : this.tension*(d[k]-b[k]);
      return hermite(u-i,b[k],c[k],mb,mc);
    };
    return out.set(at('x'),at('y'),at('z'));
  }
  copy(src) { super.copy(src); this.closed = src.closed; this.curveType = src.curveType; this.tension = src.tension; return this; }
  toJSON() { return {...super.toJSON(),closed:this.closed,curveType:this.curveType,tension:this.tension}; }
  fromJSON(json) { super.fromJSON(json); this.closed = json.closed; this.curveType = json.curveType; this.tension = json.tension; return this; }
}
const ellipseKeys = ['aX','aY','xRadius','yRadius','aStartAngle','aEndAngle','aClockwise','aRotation'];
export class EllipseCurve extends Curve {
  type = 'EllipseCurve'; isEllipseCurve = true;
  constructor(aX = 0,aY = 0,xRadius = 1,yRadius = 1,aStartAngle = 0,aEndAngle = tau,aClockwise = false,aRotation = 0) {
    super(); Object.assign(this,{aX,aY,xRadius,yRadius,aStartAngle,aEndAngle,aClockwise,aRotation});
  }
  getPoint(t,out = new Vector2()) {
    const raw = this.aEndAngle-this.aStartAngle;
    let sweep = raw%tau;
    if (sweep < 0) sweep += tau;
    if (Math.abs(sweep) < Number.EPSILON) sweep = Math.abs(raw) < Number.EPSILON ? 0 : tau;
    if (this.aClockwise && sweep) sweep = sweep === tau ? -tau : sweep-tau;
    const a = this.aStartAngle+sweep*t, x = this.xRadius*Math.cos(a), y = this.yRadius*Math.sin(a);
    const c = Math.cos(this.aRotation),s = Math.sin(this.aRotation);
    return out.set(this.aX+x*c-y*s,this.aY+x*s+y*c,0);
  }
  copy(src) { super.copy(src); for (const k of ellipseKeys) this[k] = src[k]; return this; }
  toJSON() { const json = super.toJSON(); for (const k of ellipseKeys) json[k] = this[k]; return json; }
  fromJSON(json) { super.fromJSON(json); for (const k of ellipseKeys) this[k] = json[k]; return this; }
}
export class ArcCurve extends EllipseCurve {
  type = 'ArcCurve'; isArcCurve = true;
  constructor(x = 0,y = 0,r = 1,start = 0,end = tau,clockwise = false) { super(x,y,r,r,start,end,clockwise); }
}

export class Path extends CurvePath {
  type = 'Path'; currentPoint = new Vector2();
  constructor(points) { super(); if (points?.length) this.setFromPoints(points); }
  setFromPoints(points) {
    if (points.length) this.moveTo(points[0].x,points[0].y);
    for (let i=1;i<points.length;i++) this.lineTo(points[i].x,points[i].y);
    return this;
  }
  moveTo(x,y) { this.currentPoint.set(x,y); return this; }
  lineTo(x,y) { this.add(new LineCurve(this.currentPoint.clone(),new Vector2(x,y))); return this.moveTo(x,y); }
  quadraticCurveTo(cx,cy,x,y) {
    this.add(new QuadraticBezierCurve(this.currentPoint.clone(),new Vector2(cx,cy),new Vector2(x,y))); return this.moveTo(x,y);
  }
  bezierCurveTo(x1,y1,x2,y2,x,y) {
    this.add(new CubicBezierCurve(this.currentPoint.clone(),new Vector2(x1,y1),new Vector2(x2,y2),new Vector2(x,y))); return this.moveTo(x,y);
  }
  splineThru(points) {
    if (points.length) { this.add(new SplineCurve([this.currentPoint.clone(),...points])); this.currentPoint.copy(points.at(-1)); }
    return this;
  }
  arc(x,y,...args) { return this.absarc(x+this.currentPoint.x,y+this.currentPoint.y,...args); }
  absarc(x,y,r,start,end,clockwise) { return this.absellipse(x,y,r,r,start,end,clockwise,0); }
  ellipse(x,y,...args) { return this.absellipse(x+this.currentPoint.x,y+this.currentPoint.y,...args); }
  absellipse(...args) {
    const curve = new EllipseCurve(...args), first = curve.getPoint(0);
    if (this.curves.length && !equal(first,this.currentPoint)) this.lineTo(first.x,first.y);
    this.add(curve); curve.getPoint(1,this.currentPoint); return this;
  }
  copy(path) { super.copy(path); this.currentPoint.copy(path.currentPoint); return this; }
  toJSON() { return {...super.toJSON(),currentPoint:this.currentPoint.toArray()}; }
  fromJSON(json) { super.fromJSON(json); this.currentPoint.set(...json.currentPoint); return this; }
}
export class Shape extends Path {
  type = 'Shape'; uuid = MathUtils.generateUUID(); holes = [];
  getPointsHoles(divisions) { return this.holes.map(path => path.getPoints(divisions)); }
  extractPoints(divisions) { return {shape:this.getPoints(divisions),holes:this.getPointsHoles(divisions)}; }
  copy(src) { super.copy(src); this.holes = src.holes.map(p => p.clone()); return this; }
  toJSON() { return {...super.toJSON(),uuid:this.uuid,holes:this.holes.map(p => p.toJSON())}; }
  fromJSON(json) { super.fromJSON(json); this.uuid = json.uuid; this.holes = json.holes.map(h => new Path().fromJSON(h)); return this; }
}
const curveTypes = {CurvePath,LineCurve,LineCurve3,QuadraticBezierCurve,QuadraticBezierCurve3,CubicBezierCurve,
  CubicBezierCurve3,SplineCurve,CatmullRomCurve3,EllipseCurve,ArcCurve,Path,Shape};

const turn = (a,b,c) => (b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
function area(points) {
  let sum = 0;
  for (let i=2;i<points.length;i++) sum += turn(points[0],points[i-1],points[i]);
  return sum/2;
}
function onSegment(a,b,p) {
  return turn(a,b,p) === 0 && p.x >= Math.min(a.x,b.x) && p.x <= Math.max(a.x,b.x) && p.y >= Math.min(a.y,b.y) && p.y <= Math.max(a.y,b.y);
}
function inside(p,ring) {
  let hit = false;
  for (let i=0,j=ring.length-1;i<ring.length;j=i++) {
    const a = ring[j], b = ring[i];
    if (onSegment(a,b,p)) return true;
    if ((a.y>p.y) !== (b.y>p.y) && p.x < (b.x-a.x)*(p.y-a.y)/(b.y-a.y)+a.x) hit = !hit;
  }
  return hit;
}
export class ShapePath {
  type = 'ShapePath'; color = new Color(); subPaths = []; currentPath = null;
  moveTo(x,y) { this.currentPath = new Path().moveTo(x,y); this.subPaths.push(this.currentPath); return this; }
  lineTo(...args) { this.currentPath.lineTo(...args); return this; }
  quadraticCurveTo(...args) { this.currentPath.quadraticCurveTo(...args); return this; }
  bezierCurveTo(...args) { this.currentPath.bezierCurveTo(...args); return this; }
  splineThru(points) { this.currentPath.splineThru(points); return this; }
  toShapes(isCCW = false,noHoles = false) {
    const rings = this.subPaths.map(path => {
      const points = path.getPoints(); return {path,points,area:area(points)};
    });
    const asShape = ({path}) => {
      const shape = new Shape(); shape.curves = path.curves; shape.autoClose = path.autoClose;
      shape.currentPoint.copy(path.currentPoint); return shape;
    };
    if (noHoles || rings.length < 2) return rings.map(asShape);
    const solids = rings.filter(r => isCCW ? r.area > 0 : r.area < 0);
    if (!solids.length) return rings.map(asShape);
    const shapes = solids.map(asShape);
    for (const hole of rings) {
      if (solids.includes(hole) || !hole.points.length) continue;
      let owner = -1;
      solids.forEach((solid,i) => {
        if (inside(hole.points[0],solid.points) && (owner < 0 || Math.abs(solid.area) < Math.abs(solids[owner].area))) owner = i;
      });
      if (owner >= 0) shapes[owner].holes.push(hole.path); else shapes.push(asShape(hole));
    }
    return shapes;
  }
}

// A bridge may touch its two endpoints, but cannot cross a boundary or pass through a third vertex.
function obstructed(a,b,c,d) {
  if (c === a || d === a || c === b || d === b) return false;
  if (onSegment(a,b,c) || onSegment(a,b,d) || onSegment(c,d,a) || onSegment(c,d,b)) return true;
  return (turn(a,b,c)>0) !== (turn(a,b,d)>0) && (turn(c,d,a)>0) !== (turn(c,d,b)>0);
}
function bridge(polygon,hole,rings) {
  const anchor = hole[0];
  let best = Infinity, index = -1;
  for (let i=0;i<polygon.length;i++) {
    const q = polygon[i], len = distance(q,anchor);
    if (len >= best) continue;
    const before = polygon[(i+polygon.length-1)%polygon.length], after = polygon[(i+1)%polygon.length];
    const left = turn(before,q,anchor) >= 0, right = turn(q,after,anchor) >= 0;
    if (!(turn(before,q,after)>0 ? left && right : left || right)) continue;
    const mid = {x:(q.x+anchor.x)/2,y:(q.y+anchor.y)/2};
    if (!inside(mid,rings[0]) || rings.slice(1).some(h => inside(mid,h))) continue;
    if ([polygon,...rings.slice(1)].some(r => r.some((p,j) => obstructed(q,anchor,p,r[(j+1)%r.length])))) continue;
    best = len; index = i;
  }
  if (index < 0) throw new Error('Cannot bridge shape hole; check for intersecting contours');
  return [...polygon.slice(0,index+1),...hole,anchor,...polygon.slice(index)];
}
function clipEars(points) {
  const faces = [];
  let i = 0, failures = 0;
  while (points.length > 2) {
    const n = points.length;
    i %= n;
    const a = points[(i+n-1)%n], b = points[i], c = points[(i+1)%n];
    const signed = turn(a,b,c);
    const ear = signed > 0 && !points.some(p => p !== a && p !== b && p !== c &&
      turn(a,b,p) >= 0 && turn(b,c,p) >= 0 && turn(c,a,p) >= 0);
    if (ear || signed === 0 && onSegment(a,c,b)) {
      if (ear) faces.push([a.index,b.index,c.index]);
      points.splice(i,1); failures = 0;
    } else if (++failures >= n) {
      throw new Error('Cannot triangulate a non-simple contour');
    } else i++;
  }
  return faces;
}
function triangulateShape(contour,holes = []) {
  let offset = 0;
  const rings = [contour,...holes].map((ring,k) => {
    if (ring.length > 1 && equal(ring[0],ring.at(-1))) ring.pop();
    const points = ring.map(({x,y},i) => ({x,y,index:offset+i})).filter((p,i) => !i || !equal(p,ring[i-1]));
    offset += ring.length;
    if ((area(points)<0) === (k===0)) points.reverse();
    if (!k) return points;
    const start = points.reduce((j,p,i) => p.x < points[j].x || p.x === points[j].x && p.y < points[j].y ? i : j,0);
    return points.slice(start).concat(points.slice(0,start));
  });
  let poly = rings[0];
  if (poly.length < 3) return [];
  const inner = rings.slice(1).filter(h => h.length >= 3).sort((a,b) => a[0].x-b[0].x);
  for (const h of inner) poly = bridge(poly,h,rings);
  return clipEars(poly);
}
export const ShapeUtils = {area,isClockWise:points => area(points)<0,triangulateShape};
