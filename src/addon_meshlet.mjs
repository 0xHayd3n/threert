import {BufferAttribute, BufferGeometry, FrontSide, Group, Matrix4, Mesh, MeshBasicMaterial, Object3D, Vector3} from './scene.impl.mjs';
import {engine as attachedEngine} from './engine_abi.mjs';

// As in meshlet.rt, adjacent groups of meshlets form independent patches. A
// parent level replaces all meshlets from its child level in one operation.
const PATCH = 512;
const normal = (p,a,b,c) => new Vector3().subVectors(p[b],p[a]).cross(new Vector3().subVectors(p[c],p[a]));

function spatialOrder(faces,start,end,depth=0) {
  if (end-start <= 12) return;
  let lx=Infinity, ly=Infinity, lz=Infinity, hx=-Infinity, hy=-Infinity, hz=-Infinity;
  for (let i=start;i<end;i++) {
    const c = faces[i].center;
    lx=Math.min(lx,c.x); ly=Math.min(ly,c.y); lz=Math.min(lz,c.z);
    hx=Math.max(hx,c.x); hy=Math.max(hy,c.y); hz=Math.max(hz,c.z);
  }
  const axis = hx-lx >= Math.max(hy-ly,hz-lz) ? 'x' : hy-ly >= hz-lz ? 'y' : 'z';
  const mid = (axis==='x' ? lx+hx : axis==='y' ? ly+hy : lz+hz)*.5;
  let cut = start;
  for (let i=start;i<end;i++) if (faces[i].center[axis]<mid) {
    const t = faces[i]; faces[i] = faces[cut]; faces[cut++] = t;
  }
  if (cut===start || cut===end || depth>=24) cut = Math.floor((start+end)/2);
  spatialOrder(faces,start,cut,depth+1); spatialOrder(faces,cut,end,depth+1);
}

function ritter(p,indices) {
  let diameter=-1, center;
  for (const axis of ['x','y','z']) {
    let a=p[indices[0]], b=a;
    for (const id of indices) {
      if (p[id][axis]<a[axis]) a=p[id];
      if (p[id][axis]>b[axis]) b=p[id];
    }
    const distance=a.distanceTo(b);
    if (distance>diameter) { diameter=distance; center=a.clone().add(b).multiplyScalar(.5); }
  }
  let radius=diameter*.5;
  for (const id of indices) {
    const d=center.distanceTo(p[id]);
    if (d>radius) {
      radius=(radius+d)*.5;
      center.add(new Vector3().subVectors(p[id],center).multiplyScalar((d-radius)/d));
    }
  }
  for (const id of indices) radius=Math.max(radius,center.distanceTo(p[id]));
  return {boundCenter:center,boundRadius:radius};
}

function pack(h,p,faces,level,error,maxVertices,maxTriangles) {
  const first = h.meshlets.length;
  let end=0;
  while (end<faces.length) {
    const start=end, ids=[], local=new Map(), normals=[], coneAxis=new Vector3();
    const triangleOffset=h.meshletTriangles.length, vertexOffset=h.meshletVertices.length;
    while (end<faces.length && end-start<maxTriangles) {
      const face=faces[end];
      let count=local.size;
      for (const id of face) if (!local.has(id)) count++;
      if (count>maxVertices) break;
      for (const id of face) {
        if (!local.has(id)) { local.set(id,ids.length); ids.push(id); }
        h.meshletTriangles.push(local.get(id));
      }
      const n=normal(p,...face).normalize(); normals.push(n); coneAxis.add(n);
      end++;
    }
    h.meshletVertices.push(...ids);
    coneAxis.normalize();
    let cosine=1;
    for (const n of normals) cosine=Math.min(cosine,n.dot(coneAxis));
    h.meshlets.push({vertexOffset,vertexCount:ids.length,triangleOffset,triangleCount:end-start,
      ...ritter(p,ids),coneAxis,coneCutoff:cosine>0 ? Math.sqrt(1-cosine*cosine) : 1,
      lodLevel:level,parentError:Infinity,clusterError:error});
  }
  return {first,end:h.meshlets.length,error};
}

// Greedy independent-set edge collapses. A complete directed ring is required,
// locking every boundary edge, UV seam and shared patch border at every level.
function simplify(p,faces) {
  const rings=new Map(), remap=new Map();
  for (const face of faces) for (let j=0;j<3;j++) {
    const id=face[j];
    if (!rings.has(id)) rings.set(id,[]);
    rings.get(id).push([face[(j+1)%3],face[(j+2)%3]]);
  }
  let error=0;
  vertex: for (const [id,ring] of rings) {
    if (ring.length<3 || ring.length>48) continue;
    let target, best=Infinity;
    const outgoing=new Map();
    for (const [a,b] of ring) {
      if (remap.has(a) || remap.has(b) || outgoing.has(a)) continue vertex;
      outgoing.set(a,b);
      const d=p[id].distanceTo(p[a]);
      if (d<best) { best=d; target=a; }
    }
    const incoming=new Set();
    for (const [a,b] of ring) {
      if (!outgoing.has(b) || incoming.has(b)) continue vertex;
      incoming.add(b);
      if (a!==target && b!==target && normal(p,id,a,b).dot(normal(p,target,a,b))<=0) continue vertex;
    }
    // Reject changes of topology: the two vanishing triangles must be the
    // only common neighbours in the endpoints' links.
    for (const edge of rings.get(target)) for (const v of edge) {
      if (outgoing.has(v) && outgoing.get(v)!==target && outgoing.get(target)!==v) continue vertex;
    }
    remap.set(id,target); error=Math.max(error,best);
  }
  let n=0;
  for (const face of faces) {
    for (let k=0;k<3;k++) face[k]=remap.get(face[k]) ?? face[k];
    const [a,b,c]=face;
    if (a!==b && b!==c && c!==a) faces[n++]=face;
  }
  faces.length=n;
  return error;
}

export class MeshletHierarchy {
  meshlets=[]; meshletVertices=[]; meshletTriangles=[]; lodCount=0; patches=[];
  constructor(geometry) { this.geometry=geometry; }
}

function buildWasmMeshlets(w, geometry, attr, indices, maxVertices, maxTriangles) {
  const vertCount = attr.count;
  const idxLen = indices?.length ?? vertCount;
  if (indices) {
    for (let i = 0; i + 2 < idxLen; i += 3) {
      const a = indices[i], b = indices[i + 1], c = indices[i + 2];
      if (!(a >= 0 && a < vertCount && b >= 0 && b < vertCount && c >= 0 && c < vertCount)) {
        throw new RangeError('Invalid meshlet vertex index');
      }
    }
  }
  const h = new MeshletHierarchy(geometry);
  if (vertCount === 0 || idxLen < 3) {
    h.indexCount = 0;
    h.meshletVertices = new Uint32Array(0);
    h.meshletTriangles = new Uint8Array(0);
    return h;
  }
  const posFloats = vertCount * 3;
  const posBytes = posFloats * 4;
  const idxCount = indices ? indices.length : 0;
  const idxBytes = idxCount * 4;
  const total = posBytes + idxBytes;
  const base = w.rattle_alloc(total);
  if (!base) throw new Error(`Cannot allocate ${total} WASM bytes for meshlets`);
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
      const idxDst = new Uint32Array(w.memory.buffer, idxPtr, idxCount);
      idxDst.set(indices);
    }
    const count = w.rattle_meshlet_build(base, posFloats, idxPtr, idxCount, maxVertices, maxTriangles);
    if (count < 0) throw new Error('WASM meshlet build failed');
    const vLen = w.rattle_meshlet_vertices_len();
    const tLen = w.rattle_meshlet_triangles_len();
    h.meshletVertices = vLen ? new Uint32Array(w.memory.buffer, w.rattle_meshlet_vertices_ptr(), vLen).slice() : new Uint32Array(0);
    h.meshletTriangles = tLen ? new Uint8Array(w.memory.buffer, w.rattle_meshlet_triangles_ptr(), tLen).slice() : new Uint8Array(0);
    h.lodCount = w.rattle_meshlet_lod_count();
    let lod0Tris = 0;
    if (count > 0) {
      const hPtr = w.rattle_meshlet_headers_ptr();
      const hu = new Uint32Array(w.memory.buffer, hPtr, count * 15);
      const hf = new Float32Array(w.memory.buffer, hPtr, count * 15);
      let currentPatch = null, currentGroup = null, groupTris = 0;
      for (let i = 0; i < count; i++) {
        const o = i * 15;
        const triangleCount = hu[o + 3];
        const lodLevel = hu[o + 12];
        const parentError = hf[o + 13];
        const clusterError = hf[o + 14];
        if (lodLevel === 0) lod0Tris += triangleCount;
        h.meshlets.push({
          vertexOffset: hu[o], vertexCount: hu[o + 1],
          triangleOffset: hu[o + 2], triangleCount,
          boundCenter: new Vector3(hf[o + 4], hf[o + 5], hf[o + 6]),
          boundRadius: hf[o + 7],
          coneAxis: new Vector3(hf[o + 8], hf[o + 9], hf[o + 10]),
          coneCutoff: hf[o + 11],
          lodLevel, parentError, clusterError,
        });
        const newGroup = !currentGroup ||
          currentGroup.lodLevel !== lodLevel ||
          currentGroup.parentError !== parentError ||
          (lodLevel === 0 && !Number.isFinite(parentError) && groupTris >= PATCH);
        if (newGroup) {
          if (lodLevel === 0) {
            currentPatch = [];
            h.patches.push(currentPatch);
          }
          currentGroup = { lodLevel, parentError };
          currentPatch.push({ first: i, end: i + 1, error: clusterError });
          groupTris = triangleCount;
        } else {
          currentPatch[currentPatch.length - 1].end = i + 1;
          groupTris += triangleCount;
        }
      }
    }
    h.indexCount = 3 * lod0Tris;
    return h;
  } finally {
    w.rattle_free(base, total);
    w.rattle_meshlet_clear?.();
  }
}

export class MeshletBuilder {
  static build(geometry,{maxVertices=64,maxTriangles=124,engine:customEngine}={}) {
    const attr=geometry.attributes.position, indices=geometry.index?.array;
    if (!attr || attr.itemSize!==3 || !Number.isInteger(maxVertices) || maxVertices<3 ||
        !Number.isInteger(maxTriangles) || maxTriangles<1) throw new RangeError('Invalid meshlet geometry or limits');
    maxVertices=Math.min(64,maxVertices); maxTriangles=Math.min(124,maxTriangles);
    const w = customEngine === null ? null : (customEngine ?? attachedEngine);
    if (w && typeof w.rattle_meshlet_build === 'function') {
      return buildWasmMeshlets(w, geometry, attr, indices, maxVertices, maxTriangles);
    }
    const h=new MeshletHierarchy(geometry), all=[];
    const p=Array.from({length:attr.count},(_,i)=>new Vector3().fromArray(attr.array,i*3));
    for (let i=0;i+2<(indices?.length ?? p.length);i+=3) {
      const a=indices?.[i] ?? i, b=indices?.[i+1] ?? i+1, c=indices?.[i+2] ?? i+2;
      if (!p[a] || !p[b] || !p[c]) throw new RangeError('Invalid meshlet vertex index');
      const n=normal(p,a,b,c).length();
      if (n>0 && Number.isFinite(n)) all.push({face:[a,b,c],center:p[a].clone().add(p[b]).add(p[c]).multiplyScalar(1/3)});
    }
    spatialOrder(all,0,all.length);
    h.indexCount=3*all.length;
    for (let start=0;start<all.length;start+=PATCH) {
      const faces=all.slice(start,start+PATCH).map(t=>t.face), levels=[];
      let error=0;
      for (let level=0;level<=5;level++) {
        const group=pack(h,p,faces,level,error,maxVertices,maxTriangles);
        levels.push(group);
        const before=faces.length;
        if (before<=8 || level===5) break;
        error+=simplify(p,faces); error+=simplify(p,faces);
        if (!faces.length || faces.length*16>=before*15) break;
        for (let id=group.first;id<group.end;id++) h.meshlets[id].parentError=error;
      }
      h.patches.push(levels); h.lodCount=Math.max(h.lodCount,levels.length);
    }
    h.meshletVertices=Uint32Array.from(h.meshletVertices);
    h.meshletTriangles=Uint8Array.from(h.meshletTriangles);
    return h;
  }
}

// Affine inverse with caller-owned storage (Matrix4.invert copies its input).
function inverseAffine(out,matrix) {
  const m=matrix.elements,e=out.elements;
  const a=m[0], b=m[4], c=m[8], d=m[1], g=m[2], f=m[9], h=m[6], k=m[10], l=m[5];
  const det=a*(l*k-f*h)+b*(f*g-d*k)+c*(d*h-l*g);
  if (!det) return 0;
  const s=1/det;
  e[0]=(l*k-f*h)*s; e[4]=(c*h-b*k)*s; e[8]=(b*f-c*l)*s;
  e[1]=(f*g-d*k)*s; e[5]=(a*k-c*g)*s; e[9]=(c*d-a*f)*s;
  e[2]=(d*h-l*g)*s; e[6]=(b*g-a*h)*s; e[10]=(a*l-b*d)*s;
  for (let i=0;i<3;i++) e[12+i]=-(e[i]*m[12]+e[i+4]*m[13]+e[i+8]*m[14]);
  return det;
}

function outside(planes,c,r) {
  for (let j=0;j<24;j+=4) if (planes[j]*c.x+planes[j+1]*c.y+planes[j+2]*c.z+planes[j+3]<-r) return true;
  return false;
}

// One draw with a fixed-capacity, reusable index stream. Source attributes and
// a caller-provided material are borrowed, never disposed by this group.
export class MeshletMesh extends Group {
  constructor(source,material,options={}) {
    super();
    const h=this.hierarchy=source instanceof MeshletHierarchy ? source : MeshletBuilder.build(source,options);
    const geometry=new BufferGeometry();
    for (const [name,attr] of Object.entries(h.geometry.attributes)) geometry.setAttribute(name,attr);
    // Generate missing normals from the entire source, not the first camera's cut.
    if (!geometry.attributes.normal) geometry.setIndex(h.geometry.index).computeVertexNormals();
    geometry.setIndex(new BufferAttribute(new Uint32Array(h.indexCount),1)).setDrawRange(0,0);
    this._ownsMaterial=!material;
    this.mesh=new Mesh(geometry,material ?? new MeshBasicMaterial());
    this.add(this.mesh);
    this.backfaceCull=options.backfaceCull ?? this.mesh.material.side===FrontSide;
    this.stats={totalMeshlets:h.meshlets.length,visibleMeshlets:0,culledBackface:0,culledFrustum:0,
      lodLevels:h.lodCount,visibleTriangles:0,maxVisibleLod:0};
    this.visibleIndices=new Uint32Array(h.meshlets.length);
    this._inverse=new Matrix4(); this._view=new Matrix4(); this._vp=new Matrix4(); this._clip=new Matrix4();
    this._eye=new Vector3(); this._axis=new Vector3(); this._planes=new Float64Array(24);
  }
  update(camera,screenHeight=1080,errorThresholdPx=1) {
    const h=this.hierarchy, stats=this.stats, g=this.mesh.geometry, planes=this._planes;
    this.updateWorldMatrix(true,false);
    // Only the camera pose is needed, not Camera's allocating inverse routine.
    Object3D.prototype.updateWorldMatrix.call(camera,true,false);
    const determinant=inverseAffine(this._inverse,this.matrixWorld);
    if (!determinant || !inverseAffine(this._view,camera.matrixWorld)) {
      g.drawRange.count=stats.visibleMeshlets=stats.visibleTriangles=stats.culledBackface=stats.culledFrustum=stats.maxVisibleLod=0;
      return this;
    }
    const eye=this._eye.setFromMatrixPosition(camera.matrixWorld).applyMatrix4(this._inverse);
    const axis=this._axis.fromArray(camera.matrixWorld.elements,8);
    const inv=this._inverse.elements, ax=axis.x, ay=axis.y, az=axis.z;
    axis.set(inv[0]*ax+inv[4]*ay+inv[8]*az,inv[1]*ax+inv[5]*ay+inv[9]*az,inv[2]*ax+inv[6]*ay+inv[10]*az).normalize();
    this._vp.multiplyMatrices(camera.projectionMatrix,this._view);
    const clip=this._clip.multiplyMatrices(this._vp,this.matrixWorld).elements;
    for (let i=0;i<6;i++) {
      const row=i>>1, sign=i%2 ? -1 : 1, w=i===4 && camera.depthClip==='zero-to-one' ? 0 : 1;
      const j=i*4;
      for (let k=0;k<4;k++) planes[j+k]=w*clip[k*4+3]+sign*clip[k*4+row];
      const len=Math.hypot(planes[j],planes[j+1],planes[j+2]) || 1;
      for (let k=0;k<4;k++) planes[j+k]/=len;
    }
    const m=this.matrixWorld.elements, ortho=camera.isOrthographicCamera;
    const maxScale=Math.max(Math.hypot(m[0],m[1],m[2]),Math.hypot(m[4],m[5],m[6]),Math.hypot(m[8],m[9],m[10]));
    const pixels=Math.abs(camera.projectionMatrix.elements[5])*screenHeight*.5;
    const threshold=Math.max(0,errorThresholdPx)/Math.max(pixels,1e-6);
    let visible=0, culled=0, clipped=0, maxLod=0, count=0, changed=false;
    for (let i=0;i<h.patches.length;i++) {
      const levels=h.patches[i];
      let group=levels[0], distance=ortho ? 1/maxScale : Infinity;
      if (!ortho) for (let id=group.first;id<group.end;id++) {
        const t=h.meshlets[id]; distance=Math.min(distance,eye.distanceTo(t.boundCenter)-t.boundRadius);
      }
      for (let level=1;level<levels.length && levels[level].error<=threshold*distance;level++) group=levels[level];
      for (let id=group.first;id<group.end;id++) {
        const t=h.meshlets[id], c=t.boundCenter, n=t.coneAxis;
        if (outside(planes,c,t.boundRadius)) { clipped++; continue; }
        if (this.backfaceCull && t.coneCutoff<1) {
          const facing=ortho ? axis.dot(n) : (eye.x-c.x)*n.x+(eye.y-c.y)*n.y+(eye.z-c.z)*n.z;
          const margin=ortho ? t.coneCutoff : t.coneCutoff*eye.distanceTo(c)+t.boundRadius;
          if ((determinant<0 ? -facing : facing)<-margin) { culled++; continue; }
        }
        if (visible>=stats.visibleMeshlets || this.visibleIndices[visible]!==id) changed=true;
        this.visibleIndices[visible++]=id;
        maxLod=Math.max(maxLod,t.lodLevel);
        const size=t.triangleCount*3;
        if (changed) for (let j=0;j<size;j++) {
          g.index.array[count+j]=h.meshletVertices[t.vertexOffset+h.meshletTriangles[t.triangleOffset+j]];
        }
        count+=size;
      }
    }
    if (changed) g.index.needsUpdate=true;
    g.drawRange.count=count;
    stats.visibleMeshlets=visible; stats.culledBackface=culled; stats.culledFrustum=clipped;
    stats.visibleTriangles=count/3; stats.maxVisibleLod=maxLod;
    return this;
  }
  dispose() {
    this.parent?.remove(this); this.remove(this.mesh); this.mesh.geometry.dispose();
    if (this._ownsMaterial) this.mesh.material.dispose();
  }
}
