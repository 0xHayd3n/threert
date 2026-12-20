import {Material, Mesh, Light, Object3D, BufferGeometry, BufferAttribute, Color, Matrix4,
  Box3, Sphere, Vector3, Vector2, BasicDepthPacking} from './scene.impl.mjs';
import {SphericalHarmonics3} from './three_core_utils.mjs';

const displacement = {displacementMap:null,displacementScale:1,displacementBias:0,wireframe:false};
const normals = {...displacement,normalMap:null,bumpMap:null,bumpScale:1,flatShading:false};
const lit = {...normals,map:null,alphaMap:null,emissiveMap:null,aoMap:null,aoMapIntensity:1,
  lightMap:null,lightMapIntensity:1,fog:true};
const depth = {...displacement,map:null,alphaMap:null,fog:false};

// Copy mutable material values, not texture storage or renderer disposal hooks.
function duplicate(source) {
  const params = {};
  for (const [key,value] of Object.entries(source)) {
    if (key==='_cleanup' || key==='isDisposed') continue;
    params[key] = value instanceof Color || value instanceof Vector2 || value instanceof Vector3 ? value.clone() :
      Array.isArray(value) ? value.slice() : value;
  }
  return new source.constructor(params);
}
export class MeshPhongMaterial extends Material {
  isMeshPhongMaterial = true; type = 'MeshPhongMaterial';
  constructor(params = {}) {
    super({...lit,shininess:30,specularMap:null,envMap:null,reflectivity:1,...params});
    this.specular = new Color(params.specular ?? 0x111111);
  }
  clone() { return duplicate(this); }
}
export class MeshToonMaterial extends Material {
  isMeshToonMaterial = true; type = 'MeshToonMaterial';
  constructor(params) { super({...lit,gradientMap:null,...params}); }
  clone() { return duplicate(this); }
}
export class MeshNormalMaterial extends Material {
  isMeshNormalMaterial = true; type = 'MeshNormalMaterial';
  constructor(params) { super({...normals,fog:false,...params}); }
  clone() { return duplicate(this); }
}
export class MeshDepthMaterial extends Material {
  isMeshDepthMaterial = true; type = 'MeshDepthMaterial';
  constructor(params) { super({...depth,depthPacking:BasicDepthPacking,...params}); }
  clone() { return duplicate(this); }
}
export class MeshDistanceMaterial extends Material {
  isMeshDistanceMaterial = true; type = 'MeshDistanceMaterial';
  constructor(params) { super({...depth,referencePosition:new Vector3(),nearDistance:1,farDistance:1000,...params}); }
  clone() { return duplicate(this); }
}
export class MeshMatcapMaterial extends Material {
  isMeshMatcapMaterial = true; type = 'MeshMatcapMaterial';
  constructor(params) { super({...normals,map:null,alphaMap:null,matcap:null,fog:true,...params}); }
  clone() { return duplicate(this); }
}
export class ShadowMaterial extends Material {
  isShadowMaterial = true; type = 'ShadowMaterial';
  constructor(params) { super({color:0,transparent:true,fog:true,...params}); }
  clone() { return duplicate(this); }
}
function copyObject(target,source,recursive) {
  for (const key of ['position','quaternion','up','scale','matrix','matrixWorld']) target[key].copy(source[key]);
  for (const key of ['name','visible','matrixAutoUpdate','castShadow','receiveShadow','renderOrder','frustumCulled',
    'onBeforeRender','onAfterRender']) target[key] = source[key];
  target.userData = {...source.userData}; target.layers.mask = source.layers.mask;
  if (recursive) for (const child of source.children) Object3D.prototype.add.call(target,child.clone());
  return target;
}
export class LightProbe extends Light {
  isLightProbe = true; type = 'LightProbe';
  constructor(sh = new SphericalHarmonics3(),intensity = 1) { super(0xffffff,intensity); this.sh = sh; }
  copy(source,recursive = true) {
    this.intensity = source.intensity; this.color.copy(source.color); this.sh.copy(source.sh);
    return copyObject(this,source,recursive);
  }
  clone(recursive = true) { return new this.constructor().copy(this,recursive); }
}

function capacity(n) {
  if (!Number.isSafeInteger(n) || n<0) throw new RangeError('Invalid batch capacity');
  return n;
}
function slot(table,id) {
  if (!Number.isInteger(id) || !table[id]) throw new RangeError(`Inactive batch ID ${id}`);
  return table[id];
}
function insert(table,value) {
  const free = table.indexOf(null), id = free<0 ? table.length : free;
  table[id] = value; return id;
}
function sourceData(g,indexed) {
  const {position,uv} = g.attributes;
  if (position?.itemSize!==3) throw new TypeError('Expected batch positions');
  if (!indexed && g.index) throw new RangeError('Indexed geometry requires batch index capacity');
  const normal = g.attributes.normal ?? new BufferGeometry().setAttribute('position',position).setIndex(g.index).computeVertexNormals().attributes.normal;
  if (normal.itemSize!==3 || normal.count!==position.count || (uv && (uv.itemSize!==2 || uv.count!==position.count))) {
    throw new TypeError('Incompatible batch attributes');
  }
  if (g.index?.array.some(i => !Number.isInteger(i) || i<0 || i>=position.count)) throw new RangeError('Invalid batch index');
  return {position,normal,uv,index:g.index,vertexCount:position.count,indexCount:indexed ? g.index?.count ?? position.count : 0};
}

// Indices are rebased once on upload so the same buffer works without GL baseVertex.
// Instance IDs and geometry IDs stay stable when storage is compacted.
export class BatchedMesh extends Mesh {
  isBatchedMesh = true; type = 'BatchedMesh';
  _geometryInfo = []; _instanceInfo = []; _freeInstances = [];
  _vertexEnd = 0; _indexEnd = 0;
  boundingBox = null; boundingSphere = null;
  constructor(maxInstanceCount,maxVertexCount,maxIndexCount = maxVertexCount*2,material) {
    super(new BufferGeometry(),material);
    this.maxInstanceCount = capacity(maxInstanceCount);
    this._maxVertexCount = capacity(maxVertexCount); this._maxIndexCount = capacity(maxIndexCount);
    for (const [key,size] of [['position',3],['normal',3],['uv',2]]) {
      this.geometry.setAttribute(key,new BufferAttribute(new Float32Array(maxVertexCount*size),size));
    }
    if (maxIndexCount) this.geometry.setIndex(new BufferAttribute(new Uint32Array(maxIndexCount),1));
  }
  get instanceCount() { return this._instanceInfo.length-this._freeInstances.length; }
  get unusedVertexCount() { return this._maxVertexCount-this._vertexEnd; }
  get unusedIndexCount() { return this._maxIndexCount-this._indexEnd; }
  _invalidate() { this.boundingBox = this.boundingSphere = null; }
  addGeometry(geometry,reservedVertexCount = -1,reservedIndexCount = -1) {
    const src = sourceData(geometry,!!this.geometry.index);
    const vertices = reservedVertexCount===-1 ? src.vertexCount : capacity(reservedVertexCount);
    const indices = reservedIndexCount===-1 ? src.indexCount : capacity(reservedIndexCount);
    if (vertices<src.vertexCount || indices<src.indexCount) throw new RangeError('Batch reservation too small');
    if (vertices>this.unusedVertexCount || indices>this.unusedIndexCount) this.optimize();
    if (vertices>this.unusedVertexCount || indices>this.unusedIndexCount) throw new RangeError('Batch geometry capacity exceeded');
    const item = {vertexStart:this._vertexEnd,indexStart:this._indexEnd,reservedVertexCount:vertices,reservedIndexCount:indices};
    this._vertexEnd += vertices; this._indexEnd += indices;
    this._write(item,src); return insert(this._geometryInfo,item);
  }
  _write(item,src) {
    const {vertexStart,indexStart,reservedVertexCount,reservedIndexCount} = item;
    if (src.vertexCount>reservedVertexCount || src.indexCount>reservedIndexCount) throw new RangeError('Batch reservation exceeded');
    const {attributes,index} = this.geometry;
    for (const [name,a] of Object.entries(attributes)) {
      const offset = vertexStart*a.itemSize;
      a.array.fill(0,offset,offset+reservedVertexCount*a.itemSize);
      if (src[name]) a.array.set(src[name].array,offset);
      a.needsUpdate = true;
    }
    if (index) {
      index.array.fill(vertexStart,indexStart,indexStart+reservedIndexCount);
      for (let i=0;i<src.indexCount;i++) index.array[indexStart+i] = vertexStart+(src.index?.array[i] ?? i);
      index.needsUpdate = true;
    }
    Object.assign(item,{vertexCount:src.vertexCount,indexCount:src.indexCount,start:index ? indexStart : vertexStart,
      count:index ? src.indexCount : src.vertexCount});
    this._invalidate();
  }
  setGeometryAt(id,g) { this._write(slot(this._geometryInfo,id),sourceData(g,!!this.geometry.index)); return id; }
  getGeometryRangeAt(id,target = {}) { return Object.assign(target,slot(this._geometryInfo,id)); }
  deleteGeometry(id) {
    if (!this._geometryInfo[id]) return this;
    this._geometryInfo[id] = null;
    this._instanceInfo.forEach((v,i) => { if (v?.geometryId===id) this.deleteInstance(i); });
    return this;
  }
  optimize() {
    const {attributes,index} = this.geometry;
    let vertex = 0, first = 0;
    for (const item of this._geometryInfo.filter(Boolean).sort((a,b) => a.vertexStart-b.vertexStart)) {
      const {vertexStart,indexStart,reservedVertexCount:n,reservedIndexCount:k} = item;
      for (const a of Object.values(attributes)) {
        const s = a.itemSize; a.array.copyWithin(vertex*s,vertexStart*s,(vertexStart+n)*s); a.needsUpdate = true;
      }
      for (let i=0;i<k;i++) index.array[first+i] = index.array[indexStart+i]+vertex-vertexStart;
      item.vertexStart = vertex; item.indexStart = first; item.start = index ? first : vertex; vertex += n; first += k;
    }
    if (index) index.needsUpdate = true;
    this._vertexEnd = vertex; this._indexEnd = first; return this;
  }
  addInstance(geometryId) {
    slot(this._geometryInfo,geometryId);
    if (this.instanceCount>=this.maxInstanceCount) throw new RangeError('Batch instance capacity exceeded');
    this._invalidate();
    const id = this._freeInstances.pop() ?? this._instanceInfo.length;
    this._instanceInfo[id] = {geometryId,matrix:new Matrix4(),color:new Color(),visible:true}; return id;
  }
  deleteInstance(id) {
    if (this._instanceInfo[id]) { this._instanceInfo[id] = null; this._freeInstances.push(id); this._invalidate(); }
    return this;
  }
  setMatrixAt(id,m) { slot(this._instanceInfo,id).matrix.copy(m); this._invalidate(); return this; }
  getMatrixAt(id,m) { return m.copy(slot(this._instanceInfo,id).matrix); }
  setColorAt(id,c) { slot(this._instanceInfo,id).color.copy(c); return this; }
  getColorAt(id,c) { return c.copy(slot(this._instanceInfo,id).color); }
  setVisibleAt(id,v) { slot(this._instanceInfo,id).visible = !!v; return this; }
  getVisibleAt(id) { return slot(this._instanceInfo,id).visible; }
  setGeometryIdAt(id,gid) {
    slot(this._geometryInfo,gid); slot(this._instanceInfo,id).geometryId = gid; this._invalidate(); return this;
  }
  getGeometryIdAt(id) { return slot(this._instanceInfo,id).geometryId; }
  _points(id,matrix,visit) {
    const {start,count} = slot(this._geometryInfo,id), {attributes,index} = this.geometry, point = new Vector3();
    for (let i=start;i<start+count;i++) {
      point.fromArray(attributes.position.array,(index?.array[i] ?? i)*3);
      visit(matrix ? point.applyMatrix4(matrix) : point);
    }
  }
  getBoundingBoxAt(id,out = new Box3()) { out.makeEmpty(); this._points(id,null,p => out.expandByPoint(p)); return out; }
  getBoundingSphereAt(id,out = new Sphere()) {
    this.getBoundingBoxAt(id).getCenter(out.center); out.radius = -1;
    this._points(id,null,p => { out.radius = Math.max(out.radius,out.center.distanceTo(p)); }); return out;
  }
  computeBoundingBox() {
    const box = this.boundingBox = new Box3();
    for (const v of this._instanceInfo) if (v) this._points(v.geometryId,v.matrix,p => box.expandByPoint(p));
  }
  computeBoundingSphere() {
    this.computeBoundingBox(); const s = this.boundingSphere = new Sphere(); this.boundingBox.getCenter(s.center);
    for (const v of this._instanceInfo) if (v) this._points(v.geometryId,v.matrix,p => { s.radius = Math.max(s.radius,s.center.distanceTo(p)); });
  }
  clone(recursive = true) {
    const out = new this.constructor(this.maxInstanceCount,this._maxVertexCount,this._maxIndexCount,this.material);
    for (const [key,a] of Object.entries(this.geometry.attributes)) out.geometry.attributes[key].array.set(a.array);
    if (this.geometry.index) out.geometry.index.array.set(this.geometry.index.array);
    out._geometryInfo = this._geometryInfo.map(v => v && {...v});
    out._instanceInfo = this._instanceInfo.map(v => v && {...v,matrix:v.matrix.clone(),color:v.color.clone()});
    out._freeInstances = this._freeInstances.slice(); out._vertexEnd = this._vertexEnd; out._indexEnd = this._indexEnd;
    return copyObject(out,this,recursive);
  }
  dispose() {
    this.geometry.dispose(); this._geometryInfo.length = this._instanceInfo.length = this._freeInstances.length = 0;
    this.batchRanges = this.batchData = this._packed = null;
  }
}
