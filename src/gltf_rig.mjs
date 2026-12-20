// ABI 8 exposes counts, geometry and decoded images but not joint/keyframe
// arrays. Read just these accessors from the same GLB, respecting byteStride.
import { AnimationClip, Bone, BufferAttribute, BufferGeometry, Group, Matrix4, Mesh, Skeleton, SkinnedMesh } from './scene.impl.mjs';
import { asBytes } from './engine_abi.mjs';

function glbChunks(data) {
  const bytes = asBytes(data), view = new DataView(bytes.buffer,bytes.byteOffset,bytes.length);
  if (bytes.length < 20 || view.getUint32(0,true) !== 0x46546c67) return null;
  let json, bin;
  for (let offset=12;offset+8<=bytes.length;) {
    const length = view.getUint32(offset,true), type = view.getUint32(offset+4,true); offset += 8;
    if (offset+length > bytes.length) throw new Error('Truncated GLB chunk');
    if (type === 0x4e4f534a) json = JSON.parse(new TextDecoder().decode(bytes.subarray(offset,offset+length)));
    if (type === 0x004e4942) bin = new DataView(bytes.buffer,bytes.byteOffset+offset,length);
    offset += length;
  }
  return json && bin ? {json,bin} : null;
}
const components = { SCALAR:1,VEC2:2,VEC3:3,VEC4:4,MAT4:16 };
const readers = {5120:['getInt8',1,127],5121:['getUint8',1,255],5122:['getInt16',2,32767],5123:['getUint16',2,65535],
  5125:['getUint32',4,4294967295],5126:['getFloat32',4,1]};
function readAccessor({json,bin},index,Type = Float32Array) {
  const a = json.accessors[index], width = components[a.type];
  const [get,size,max] = readers[a.componentType];
  if (!width || !Number.isSafeInteger(a.count) || a.count < 0 || a.count > bin.byteLength) throw new Error('Invalid animation/skin accessor');
  const out = new Type(a.count*width);
  function read(viewIndex,offset,count,rowSize,readAt) {
    const v = json.bufferViews[viewIndex], stride = v.byteStride ?? rowSize;
    if (v.buffer || offset < 0 || stride < rowSize || offset+(count-1)*stride+rowSize > v.byteLength) throw new Error('Invalid GLB buffer view');
    for (let i=0;i<count;i++) readAt(i,(v.byteOffset ?? 0)+offset+i*stride);
  }
  function row(i,base) {
    if (i >= a.count) throw new Error('Invalid sparse accessor index');
    for (let j=0;j<width;j++) {
      const value = bin[get](base+j*size,true);
      out[i*width+j] = a.normalized ? Math.max(-1,value/max) : value;
    }
  }
  if (a.bufferView != null) read(a.bufferView,a.byteOffset ?? 0,a.count,size*width,row);
  if (a.sparse) {
    const {count,indices,values} = a.sparse, [getIndex,indexSize] = readers[indices.componentType], ids = [];
    read(indices.bufferView,indices.byteOffset ?? 0,count,indexSize,(_,p) => ids.push(bin[getIndex](p,true)));
    read(values.bufferView,values.byteOffset ?? 0,count,size*width,(i,p) => row(ids[i],p));
  }
  return out;
}
function keyframeTrack(asset,sampler,node,path) {
  const times = readAccessor(asset,sampler.input), values = readAccessor(asset,sampler.output);
  const interpolation = sampler.interpolation ?? 'LINEAR', cubic = interpolation === 'CUBICSPLINE';
  const width = values.length/times.length/(cubic ? 3 : 1), rotation = path === 'rotation';
  const property = {translation:'position',rotation:'quaternion',scale:'scale',weights:'morphTargetInfluences'}[path];
  if (!property || !times.length || !Number.isInteger(width)) throw new Error('Invalid glTF keyframe channel');
  const result = new Float32Array(width);
  return {name:`${node.name}.${property}`,target:node,property,times,values,interpolation,sample(time) {
    let a = 0, b = times.length-1;
    while (a+1 < b) { const m = (a+b)>>1; if (time < times[m]) b = m; else a = m; }
    if (time >= times[b]) a = b;
    const dt = times[b]-times[a], t = !dt || interpolation === 'STEP' ? 0 : Math.max(0,(time-times[a])/dt);
    const i = width*(cubic ? 3*a+1 : a), j = width*(cubic ? 3*b+1 : b);
    let left = 1-t, right = t;
    if (rotation && !cubic) {
      let dot = 0;
      for (let k=0;k<4;k++) dot += values[i+k]*values[j+k];
      if (Math.abs(dot) < .9995) {
        const angle = Math.acos(Math.abs(dot)), inv = 1/Math.sin(angle);
        left = Math.sin((1-t)*angle)*inv; right = Math.sin(t*angle)*inv;
      }
      if (dot < 0) right *= -1;
    }
    for (let k=0;k<width;k++) {
      const x = values[i+k], y = values[j+k];
      result[k] = cubic ? x+(y-x)*t*t*(3-2*t)+dt*t*(1-t)*((1-t)*values[i+width+k]-t*values[j-width+k]) : x*left+y*right;
    }
    if (rotation) node.quaternion.set(...result).normalize();
    else if (path === 'weights') node.morphTargetInfluences = result;
    else node[property].fromArray(result);
  }};
}

export function glbRig(data,scene,count) {
  const asset = glbChunks(data);
  if (!asset) return null;
  const {json} = asset, skins = json.skins ?? [], animations = json.animations ?? [];
  if (!skins.length && !animations.length) return null;
  const joints = new Set(skins.flatMap(s => s.joints));
  const nodes = json.nodes.map((n,i) => {
    const obj = joints.has(i) ? new Bone() : new Group(); obj.name = n.name ?? `node_${i}`;
    if (n.matrix) { obj.matrix.fromArray(n.matrix); obj.matrixAutoUpdate = false; }
    if (n.translation) obj.position.fromArray(n.translation);
    if (n.rotation) obj.quaternion.set(...n.rotation);
    if (n.scale) obj.scale.fromArray(n.scale);
    return obj;
  });
  json.nodes.forEach((n,i) => { for (const child of n.children ?? []) nodes[i].add(nodes[child]); });
  const roots = json.scenes?.[json.scene ?? 0]?.nodes?.map(i => nodes[i]) ?? nodes.filter(n => !n.parent);
  const skeletons = skins.map(s => {
    const ibm = s.inverseBindMatrices != null ? readAccessor(asset,s.inverseBindMatrices) : null;
    const matrices = s.joints.map((_,i) => ibm ? new Matrix4().fromArray(ibm,i*16) : new Matrix4());
    return new Skeleton(s.joints.map(j => nodes[j]),matrices);
  });
  const clips = animations.map((a,i) => new AnimationClip(a.name ?? `animation_${i}`,-1,
    a.channels.filter(c => c.target.node != null).map(c => keyframeTrack(asset,a.samplers[c.sampler],nodes[c.target.node],c.target.path))));
  // Some parsers expand node instances, others return the primitive table once.
  const table = (json.meshes ?? []).flatMap((m,mesh) => m.primitives.map(primitive => ({mesh,primitive})));
  const instances = json.nodes.flatMap((node,i) => node.mesh == null ? [] :
    table.filter(x => x.mesh === node.mesh).map(x => ({...x,node,object:nodes[i]})));
  const expanded = count === instances.length && count !== table.length;
  if (!expanded && count !== table.length) throw new Error('GLB rig does not match parsed primitives');
  scene.add(...roots);
  return {skeletons,animations:clips,add(index,geometry,material) {
    const entries = expanded ? [instances[index]] : instances.filter(x => x.primitive === table[index].primitive);
    for (const {node,object,primitive} of entries) {
      const {JOINTS_0,WEIGHTS_0} = primitive.attributes;
      if (node.skin == null || JOINTS_0 == null || WEIGHTS_0 == null) { object.add(new Mesh(geometry,material)); continue; }
      const joints = readAccessor(asset,JOINTS_0,Uint16Array), weights = readAccessor(asset,WEIGHTS_0);
      const skeleton = skeletons[node.skin];
      if (joints.length !== geometry.attributes.position.count*4 || weights.length !== joints.length ||
          joints.some(id => id >= skeleton.bones.length)) throw new Error('Invalid glTF joint bindings');
      // Non-skinned instances of the same geometry retain their 32-byte vertex layout.
      const skinned = new BufferGeometry().setIndex(geometry.index);
      for (const [key,attribute] of Object.entries(geometry.attributes)) skinned.setAttribute(key,attribute);
      skinned.setAttribute('skinIndex',new BufferAttribute(joints,4)).setAttribute('skinWeight',new BufferAttribute(weights,4));
      object.add(new SkinnedMesh(skinned,material).bind(skeleton,new Matrix4()));
    }
  }};
}
