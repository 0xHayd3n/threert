import { Object3D, Line, LineSegments, Mesh, LineBasicMaterial, MeshBasicMaterial, Camera, PerspectiveCamera,
  BufferGeometry, Matrix4, Color, Vector3, Box3, Sphere, DoubleSide } from './scene.impl.mjs';
import { WebGLCoordinateSystem } from './three_constants.mjs';
import { Float32BufferAttribute, OctahedronGeometry } from './three_geometry_ext.mjs';
import { previewGeometry } from './fallback_geometry.mjs';

function copyObject(out,src,recursive) {
  for (const k of ['name','visible','matrixAutoUpdate','castShadow','receiveShadow','renderOrder','frustumCulled','onBeforeRender','onAfterRender']) out[k] = src[k];
  for (const k of ['position','quaternion','scale','up','matrix','matrixWorld']) out[k].copy(src[k]);
  out.userData = {...src.userData}; out.layers.mask = src.layers.mask;
  if (recursive) for (const child of src.children) out.add(child.clone());
  return out;
}
function worldPosition(node) {
  node.updateWorldMatrix(true,false); return new Vector3().setFromMatrixPosition(node.matrixWorld);
}
export { Camera };
export class ArrayCamera extends PerspectiveCamera {
  type = 'ArrayCamera'; isArrayCamera = true;
  constructor(cameras = []) { super(); this.cameras = cameras; }
  clone(recursive = true) { const out = super.clone(recursive); out.cameras = this.cameras.map(c => c.clone()); return out; }
}
export class StereoCamera {
  type = 'StereoCamera'; aspect = 1; eyeSep = .064;
  cameraL = new PerspectiveCamera(); cameraR = new PerspectiveCamera();
  constructor() {
    this.cameraL.layers.enable(1); this.cameraR.layers.enable(2);
    this.cameraL.matrixAutoUpdate = this.cameraR.matrixAutoUpdate = false;
  }
  update(camera) {
    camera.updateWorldMatrix(true,false);
    const focus = camera.focus ?? 10;
    for (const [eye,side] of [[this.cameraL,-1],[this.cameraR,1]]) {
      const shift = side*this.eyeSep/2;
      for (const k of ['near','far','zoom','fov','depthClip','coordinateSystem']) eye[k] = camera[k];
      eye.aspect = camera.aspect*this.aspect; eye.focus = focus;
      eye.projectionMatrix.copy(camera.projectionMatrix);
      // Off-axis frusta converge at the focal plane without toe-in distortion.
      const e = eye.projectionMatrix.elements;
      e[0] /= this.aspect; e[8] -= shift*e[0]/focus;
      eye.projectionMatrixInverse.copy(eye.projectionMatrix).invert();
      eye.matrix.copy(camera.matrixWorld).multiply(new Matrix4().makeTranslation(shift,0,0));
      eye.updateMatrixWorld();
    }
    return this;
  }
}
export class LOD extends Object3D {
  type = 'LOD'; isLOD = true; levels = []; autoUpdate = true; _currentLevel = 0;
  addLevel(object,distance = 0,hysteresis = 0) {
    distance = Math.abs(distance);
    const i = this.levels.findIndex(level => level.distance > distance);
    this.levels.splice(i === -1 ? this.levels.length : i,0,{object,distance,hysteresis});
    return this.add(object);
  }
  removeLevel(distance) {
    const i = this.levels.findIndex(level => level.distance === distance);
    if (i < 0) return false;
    this.remove(this.levels.splice(i,1)[0].object);
    this._currentLevel = Math.max(0,Math.min(this.levels.length-1,this._currentLevel-(i < this._currentLevel ? 1 : 0)));
    return true;
  }
  getCurrentLevel() { return this._currentLevel; }
  _indexFor(distance) {
    let index = 0;
    for (let i=1;i<this.levels.length;i++) {
      const level = this.levels[i];
      if (distance < level.distance*(level.object.visible ? 1-level.hysteresis : 1)) break;
      index = i;
    }
    return index;
  }
  getObjectForDistance(distance) { return this.levels[this._indexFor(distance)]?.object ?? null; }
  raycast(raycaster,intersects) {
    const obj = this.getObjectForDistance(raycaster.ray.origin.distanceTo(worldPosition(this)));
    if (obj?.raycast) obj.raycast(raycaster,intersects);
    else if (obj) raycaster.intersectObject(obj,true,intersects);
  }
  update(camera) {
    const distance = worldPosition(camera).distanceTo(worldPosition(this))/(camera.zoom ?? 1);
    this._currentLevel = this._indexFor(distance);
    this.levels.forEach(({object},i) => { object.visible = i === this._currentLevel; });
    return this;
  }
  copy(src) {
    copyObject(this,src,false); this.autoUpdate = src.autoUpdate; this._currentLevel = src._currentLevel;
    this.remove(...this.children); this.levels = [];
    for (const {object,distance,hysteresis} of src.levels) this.addLevel(object.clone(),distance,hysteresis);
    return this;
  }
  clone() { return new this.constructor().copy(this); }
}
export class LineLoop extends Line { type = 'LineLoop'; isLineLoop = true; }
export class LineDashedMaterial extends LineBasicMaterial {
  type = 'LineDashedMaterial'; isLineDashedMaterial = true;
  constructor(params) { super({scale:1,dashSize:3,gapSize:1,...params}); }
}

const tau = Math.PI*2;
function bounds(geometry) {
  const attr = geometry.attributes.position, point = new Vector3();
  const box = geometry.boundingBox ??= new Box3(); box.makeEmpty();
  for (let i=0;i<attr.count;i++) box.expandByPoint(point.fromArray(attr.array,3*i));
  const sphere = geometry.boundingSphere ??= new Sphere();
  box.getCenter(sphere.center); sphere.radius = sphere.center.distanceTo(box.max);
  if (box.isEmpty()) sphere.radius = 0;
  return geometry;
}
function lines(positions,colors,index) {
  const g = new BufferGeometry().setAttribute('position',new Float32BufferAttribute(positions,3));
  if (colors) g.setAttribute('color',new Float32BufferAttribute(colors,3));
  if (index) g.setIndex(index);
  return bounds(g);
}
function lineMaterial(color = 0xffffff,params) { return new LineBasicMaterial({color,toneMapped:false,...params}); }
function vertexMaterial() { return lineMaterial(0xffffff,{vertexColors:true}); }
function release(helper) {
  helper.traverse(node => { node.geometry?.dispose(); node.material?.dispose(); });
}
function changed(geometry) { geometry.attributes.position.needsUpdate = true; bounds(geometry); }
function colorPair(colors,color) { colors.push(color.r,color.g,color.b,color.r,color.g,color.b); }
class HelperSegments extends LineSegments {
  update() { changed(this.geometry); return this; }
  dispose() { release(this); }
}
export class AxesHelper extends HelperSegments {
  type = 'AxesHelper'; isAxesHelper = true;
  constructor(size = 1) {
    super(lines([0,0,0,size,0,0, 0,0,0,0,size,0, 0,0,0,0,0,size],
      [1,0,0,1,.6,0, 0,1,0,.6,1,0, 0,0,1,0,.6,1]),vertexMaterial());
  }
  setColors(x,y,z) {
    const attr = this.geometry.attributes.color;
    [x,y,z].forEach((value,i) => { const c = new Color(value); c.toArray(attr.array,i*6); c.toArray(attr.array,i*6+3); });
    attr.needsUpdate = true; return this;
  }
}
export class GridHelper extends HelperSegments {
  type = 'GridHelper'; isGridHelper = true;
  constructor(size = 10,divisions = 10,colorCenterLine = 0x444444,colorGrid = 0x888888) {
    const pos = [], colors = [], half = size/2, center = new Color(colorCenterLine), grid = new Color(colorGrid);
    const n = Math.max(1,Math.floor(divisions));
    for (let i=0;i<=n;i++) {
      const p = size*i/n-half, color = i === n/2 ? center : grid;
      pos.push(-half,0,p,half,0,p,p,0,-half,p,0,half);
      colorPair(colors,color); colorPair(colors,color);
    }
    super(lines(pos,colors),vertexMaterial());
  }
}
export class PolarGridHelper extends HelperSegments {
  type = 'PolarGridHelper'; isPolarGridHelper = true;
  constructor(radius = 10,sectors = 16,rings = 8,divisions = 64,color1 = 0x444444,color2 = 0x888888) {
    const pos = [], colors = [], palette = [new Color(color2),new Color(color1)];
    const point = (r,t) => [r*Math.sin(t),0,r*Math.cos(t)];
    if (sectors > 1) for (let i=0;i<sectors;i++) {
      pos.push(0,0,0,...point(radius,tau*i/sectors)); colorPair(colors,palette[i%2]);
    }
    for (let i=0;i<rings;i++) for (let j=0;j<divisions;j++) {
      const r = radius*(1-i/rings);
      pos.push(...point(r,tau*j/divisions),...point(r,tau*(j+1)/divisions)); colorPair(colors,palette[i%2]);
    }
    super(lines(pos,colors),vertexMaterial());
  }
}
export class ArrowHelper extends Object3D {
  type = 'ArrowHelper'; isArrowHelper = true;
  constructor(dir = new Vector3(0,0,1),origin = new Vector3(),length = 1,color = 0xffff00,headLength,headWidth) {
    super(); this.position.copy(origin);
    this.line = new Line(lines([0,0,0,0,1,0]),lineMaterial(color));
    const g = previewGeometry(new BufferGeometry(),4,.5,1,5);
    for (let i=1;i<g.attributes.position.array.length;i+=3) g.attributes.position.array[i] -= .5;
    this.cone = new Mesh(bounds(g),new MeshBasicMaterial({color,toneMapped:false}));
    this.add(this.line,this.cone); this.setDirection(dir); this.setLength(length,headLength,headWidth);
  }
  setDirection(dir) {
    const n = dir.clone().normalize();
    if (n.y < -.9999999) this.quaternion.set(1,0,0,0);
    else this.quaternion.set(n.z,0,-n.x,1+n.y).normalize();
    return this;
  }
  setLength(length,headLength = length*.2,headWidth = headLength*.2) {
    this.line.scale.set(1,Math.max(.0001,length-headLength),1);
    this.cone.scale.set(headWidth,headLength,headWidth); this.cone.position.y = length;
    return this.update();
  }
  setColor(color) { this.line.material.color.set(color); this.cone.material.color.set(color); return this; }
  update() { this.updateWorldMatrix(true,true); return this; }
  dispose() { release(this); }
}

const boxEdges = [0,1,1,3,3,2,2,0,4,5,5,7,7,6,6,4,0,4,1,5,2,6,3,7];
function corners(min,max) {
  const points = [];
  for (let i=0;i<8;i++) points.push(i&1 ? max.x : min.x,i&2 ? max.y : min.y,i&4 ? max.z : min.z);
  return points;
}
export class BoxHelper extends HelperSegments {
  type = 'BoxHelper'; isBoxHelper = true;
  constructor(object,color = 0xffff00) {
    super(lines(new Float32Array(24),null,boxEdges),lineMaterial(color));
    this.object = object; this.matrixAutoUpdate = false; this.update();
  }
  update() {
    if (!this.object) return this;
    const box = new Box3().setFromObject(this.object);
    if (!box.isEmpty()) this.geometry.attributes.position.set(corners(box.min,box.max));
    return super.update();
  }
  setFromObject(object) { this.object = object; return this.update(); }
}
export class Box3Helper extends HelperSegments {
  type = 'Box3Helper'; isBox3Helper = true;
  constructor(box = new Box3(),color = 0xffff00) {
    super(lines(corners(new Vector3(-1,-1,-1),new Vector3(1,1,1)),null,boxEdges),lineMaterial(color));
    this.box = box; this.update();
  }
  update() { this.box.getCenter(this.position); this.box.getSize(this.scale).multiplyScalar(.5); this.updateMatrix(); return this; }
  updateWorldMatrix(parents,children) { this.update(); super.updateWorldMatrix(parents,children); }
}
export class PlaneHelper extends HelperSegments {
  type = 'PlaneHelper'; isPlaneHelper = true;
  constructor(plane,size = 1,color = 0xffff00) {
    super(lines([-1,-1,0,1,-1,0,1,1,0,-1,1,0,0,0,0,0,0,1],null,[0,1,1,2,2,3,3,0,0,2,1,3,4,5]),lineMaterial(color));
    this.plane = plane; this.size = size;
    const face = previewGeometry(new BufferGeometry(),2,2,2,1,1);
    this.add(new Mesh(bounds(face),new MeshBasicMaterial({color,opacity:.2,transparent:true,side:DoubleSide,depthWrite:false,toneMapped:false})));
    this.update();
  }
  update() {
    const {normal,constant} = this.plane;
    this.position.copy(normal).multiplyScalar(-constant/(normal.dot(normal) || 1));
    this.quaternion.setFromRotationMatrix(new Matrix4().lookAt(normal,new Vector3(),this.up));
    this.scale.setScalar(this.size/2); this.updateMatrix(); return this;
  }
  updateWorldMatrix(parents,children) { this.update(); super.updateWorldMatrix(parents,children); }
}

// Express a tracked world transform relative to the helper's parent without aliasing its subject's matrix.
function follow(helper,world) {
  helper.matrixAutoUpdate = false;
  if (helper.parent) helper.matrix.copy(helper.parent.matrixWorld).invert().multiply(world);
  else helper.matrix.copy(world);
  helper.matrixWorld.copy(world);
}
export class CameraHelper extends HelperSegments {
  type = 'CameraHelper'; isCameraHelper = true;
  constructor(camera) {
    super(lines(new Float32Array(25*6),new Float32Array(25*6)),vertexMaterial());
    this.camera = camera;
    this.setColors(0xffaa00,0xff0000,0x00aaff,0xffffff,0x333333); this.update();
  }
  setColors(frustum,cone,up,target,cross) {
    const attr = this.geometry.attributes.color, colors = [];
    for (const [value,count] of [[frustum,12],[cone,4],[up,3],[target,2],[cross,4]]) {
      const color = new Color(value);
      for (let i=0;i<count;i++) colorPair(colors,color);
    }
    attr.set(colors); attr.needsUpdate = true; return this;
  }
  update() {
    const camera = this.camera;
    camera.updateWorldMatrix(true,false); follow(this,camera.matrixWorld);
    const near = camera.depthClip === 'zero-to-one' ? 0 : -1, far = camera.far === Infinity ? .99999 : 1;
    const point = (x,y,z) => new Vector3(x,y,z).applyMatrix4(camera.projectionMatrixInverse);
    const points = Array.from({length:8},(_,i) => point(i&1 ? 1 : -1,i&2 ? 1 : -1,i&4 ? far : near));
    const pos = [], origin = new Vector3();
    const segment = (a,b) => pos.push(a.x,a.y,a.z,b.x,b.y,b.z);
    for (let i=0;i<boxEdges.length;i+=2) segment(points[boxEdges[i]],points[boxEdges[i+1]]);
    for (let i=0;i<4;i++) segment(origin,points[i]);
    const u = point(-.7,1.1,near), v = point(.7,1.1,near), w = point(0,2,near);
    segment(u,v); segment(v,w); segment(w,u);
    segment(origin,point(0,0,near)); segment(point(0,0,near),point(0,0,far));
    for (const z of [near,far]) {
      segment(point(-.3,0,z),point(.3,0,z)); segment(point(0,-.3,z),point(0,.3,z));
    }
    this.geometry.attributes.position.set(pos); return super.update();
  }
}
function aim(helper,origin,target) {
  const world = new Matrix4().lookAt(target,origin,helper.up).setPosition(origin);
  follow(helper,world);
}
function lightColor(helper) { return helper.color ?? helper.light.color; }
export class DirectionalLightHelper extends Object3D {
  type = 'DirectionalLightHelper'; isDirectionalLightHelper = true;
  constructor(light,size = 1,color) {
    super(); this.light = light; this.color = color;
    const s = size;
    this.lightPlane = new Line(lines([-s,-s,0,s,-s,0,s,s,0,-s,s,0,-s,-s,0]),lineMaterial());
    this.targetLine = new Line(lines([0,0,0,0,0,1]),lineMaterial());
    this.add(this.lightPlane,this.targetLine); this.update();
  }
  update() {
    const p = worldPosition(this.light), t = worldPosition(this.light.target);
    aim(this,p,t); this.targetLine.scale.z = p.distanceTo(t);
    for (const child of [this.lightPlane,this.targetLine]) {
      child.material.color.set(lightColor(this)); child.updateMatrixWorld();
    }
    return this;
  }
  dispose() { release(this); }
}
export class PointLightHelper extends Mesh {
  type = 'PointLightHelper'; isPointLightHelper = true;
  constructor(light,sphereSize = 1,color) {
    super(bounds(previewGeometry(new BufferGeometry(),1,sphereSize,8,6)),new MeshBasicMaterial({wireframe:true,toneMapped:false}));
    this.light = light; this.color = color; this.update();
  }
  update() {
    this.light.updateWorldMatrix(true,false); follow(this,this.light.matrixWorld);
    this.material.color.set(lightColor(this)); return this;
  }
  dispose() { release(this); }
}
export class SpotLightHelper extends Object3D {
  type = 'SpotLightHelper'; isSpotLightHelper = true;
  constructor(light,color) {
    super(); this.light = light; this.color = color;
    const pos = [], point = a => [Math.cos(a),Math.sin(a),1];
    for (let i=0;i<32;i++) {
      pos.push(...point(i*tau/32),...point((i+1)*tau/32));
      if (!(i%8)) pos.push(0,0,0,...point(i*tau/32));
    }
    this.cone = new LineSegments(lines(pos),lineMaterial()); this.add(this.cone); this.update();
  }
  update() {
    const length = this.light.distance || 1000, radius = length*Math.tan(this.light.angle);
    aim(this,worldPosition(this.light),worldPosition(this.light.target));
    this.cone.scale.set(radius,radius,length); this.cone.material.color.set(lightColor(this)); this.cone.updateMatrixWorld(); return this;
  }
  dispose() { release(this); }
}
export class HemisphereLightHelper extends Object3D {
  type = 'HemisphereLightHelper'; isHemisphereLightHelper = true;
  constructor(light,size = 1,color) {
    super(); this.light = light; this.color = color;
    const g = bounds(new OctahedronGeometry(size));
    g.setAttribute('color',new Float32BufferAttribute(g.attributes.position.count*3,3));
    this.add(new Mesh(g,new MeshBasicMaterial({wireframe:true,vertexColors:true,toneMapped:false}))); this.update();
  }
  update() {
    const p = worldPosition(this.light), mesh = this.children[0], {position,color} = mesh.geometry.attributes;
    aim(this,p,new Vector3());
    const sky = new Color(lightColor(this)), ground = new Color(this.color ?? this.light.groundColor);
    for (let i=0;i<position.count;i+=3) {
      const c = position.getZ(i)+position.getZ(i+1)+position.getZ(i+2) < 0 ? sky : ground;
      for (let j=i;j<i+3;j++) c.toArray(color.array,3*j);
    }
    color.needsUpdate = true; mesh.updateMatrixWorld(); return this;
  }
  dispose() { release(this); }
}
export class SkeletonHelper extends HelperSegments {
  type = 'SkeletonHelper'; isSkeletonHelper = true;
  constructor(root) {
    const bones = [], colors = [];
    root.traverse(node => { if (node.isBone) bones.push(node); });
    for (const bone of bones) if (bone.parent?.isBone) colors.push(0,0,1,0,1,0);
    super(lines(new Float32Array(colors.length),colors),lineMaterial(0xffffff,{vertexColors:true,depthTest:false,depthWrite:false,transparent:true}));
    this.root = root; this.bones = bones; this.update();
  }
  setColors(first,second) {
    const a = new Color(first), b = new Color(second), attr = this.geometry.attributes.color;
    for (let i=0;i<attr.count;i+=2) { a.toArray(attr.array,i*3); b.toArray(attr.array,i*3+3); }
    attr.needsUpdate = true; return this;
  }
  update() {
    this.root.updateWorldMatrix(true,false); follow(this,this.root.matrixWorld);
    const inverse = this.root.matrixWorld.clone().invert(), attr = this.geometry.attributes.position;
    let i = 0;
    for (const bone of this.bones) if (bone.parent?.isBone) {
      worldPosition(bone).applyMatrix4(inverse).toArray(attr.array,3*i++);
      new Vector3().setFromMatrixPosition(bone.parent.matrixWorld).applyMatrix4(inverse).toArray(attr.array,3*i++);
    }
    return super.update();
  }
  updateMatrixWorld(force) { this.update(); super.updateMatrixWorld(force); }
}
