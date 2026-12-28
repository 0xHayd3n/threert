import {BufferAttribute, BufferGeometry, Matrix3, Matrix4, Vector3, ShaderMaterial, BC1Format, BC2Format, BC3Format, BC4Format, BC5Format, BC7Format} from './scene.impl.mjs';
import {RGBAFormat, RedFormat, RGBA16FFormat, R16FFormat, RGBA32FFormat, HalfFloatType, FloatType,
  Data3DTexture, float32ToFloat16Array} from './render_targets.mjs';
import {decodeCompressedBlock, asBytes} from './engine_abi.mjs';
import {instanceCount,checkLayer,effectData,geometryVersion,orderedDraws} from './renderer_common.mjs';

export const bcFormats = [BC1Format,BC2Format,BC3Format,BC4Format,BC5Format,BC7Format];
const THREE_BC_FORMATS = {
  33776: BC1Format, 33777: BC1Format,
  33778: BC2Format,
  33779: BC3Format,
  36283: BC4Format,
  36285: BC5Format,
  36492: BC7Format
};
export const pixelBytes = {rgba8unorm:4,rgba16float:8,rg16float:4,r16float:2,r8unorm:1,rgba32float:16,r32float:4};
// A missing volume must still occupy its own sampler unit/binding. The normal
// image caches lazily allocate and release its zero texel per renderer.
export const emptyVolume = new Data3DTexture(new Uint8Array(4));

// Concrete float formats specify storage even when the source is Float32Array.
// Three-style RGBA/Red plus an explicit type is equivalent to the sized format.
export function textureFormat(t) {
  const {format = RGBAFormat} = t;
  if (THREE_BC_FORMATS[format]) return THREE_BC_FORMATS[format];
  if (format===RGBAFormat || format===RedFormat) {
    // Sized formats already fix storage; avoid the inferred type/image getter.
    const type = t.type;
    if (type===HalfFloatType) return format===RedFormat ? R16FFormat : RGBA16FFormat;
    if (type===FloatType) return format===RedFormat ? 'r32float' : RGBA32FFormat;
  }
  return format;
}
export function checkRead(target,x,y,w,h,out,face = 0,attachment = 0) {
  if (!target?.isRenderTarget || target.isDisposed || ![x,y,w,h].every(Number.isInteger) ||
      x<0 || y<0 || w<1 || h<1 || x+w>target.width || y+h>target.height) throw new RangeError('Invalid readback rectangle');
  checkLayer(target,face);
  if (!Number.isInteger(attachment) || attachment<0 || attachment>=(target.count ?? 1)) throw new RangeError('Invalid color attachment');
  const format = target.textures?.[attachment]?.format || target.format;
  const size = w*h*pixelBytes[format];
  const half = format.endsWith('16float'), float = format.endsWith('32float');
  out ??= half ? new Uint16Array(size/2) : float ? new Float32Array(size/4) : new Uint8Array(size);
  if (float && !(out instanceof Float32Array)) throw new TypeError('Expected Float32Array for float32 readback');
  if (!ArrayBuffer.isView(out) || out.byteLength<(half && out instanceof Float32Array ? size*2 : size)) throw new RangeError('Readback destination too small');
  return out;
}

export function cubeFaces(t) {
  const faces = (t.images ?? t.image).map(face => face.image ?? face);
  if (faces.length!==6 || !faces[0].width || faces.some(f => f.width!==faces[0].width || f.height!==faces[0].width)) {
    throw new RangeError('Expected six equal square cube images');
  }
  return faces.map(image => {
    const {width,height} = image;
    const {format,levels:[{data}]} = textureLevels({format:t.format ?? RGBAFormat,type:t.type,width,height,image},[]);
    return {width,height,format,data,image};
  });
}

// Each mip is layer-major. BC4/5 expand to the same (R,0,0,1)/(R,G,0,1) sampled by hardware.
export function textureLevels(t,hardware) {
  const {width = t.image?.width,height = t.image?.height,depth = 1} = t, format = textureFormat(t);
  if (!t.isCompressedTexture) {
    let {data} = t.image;
    if (data != null) {
      if (format.endsWith('16float')) {
        if (data instanceof Float32Array) data = float32ToFloat16Array(data);
        if (!(data instanceof Uint16Array)) throw new TypeError(`${format} requires Uint16Array or Float32Array`);
      } else if (format.endsWith('32float')) {
        if (!(data instanceof Float32Array)) throw new TypeError(`${format} requires Float32Array`);
      } else if (!(data instanceof Uint8Array || data instanceof Uint8ClampedArray)) {
        throw new TypeError(`${format} requires unsigned byte data`);
      }
      if (data.byteLength<width*height*depth*pixelBytes[format]) throw new RangeError(`Insufficient ${format} texture data`);
    }
    return {format,levels:[{width,height,data}]};
  }
  const native = hardware.includes(format), block = [BC1Format,BC4Format].includes(format) ? 8 : 16;
  if (!t.mipmaps.length) throw new Error('Missing compressed mip data');
  const levels = t.mipmaps.map((m,i) => {
    const w = Math.max(1,width>>i), h = Math.max(1,height>>i), size = Math.ceil(w/4)*Math.ceil(h/4)*block;
    const bytes = asBytes(m.data ?? m);
    if (bytes.byteLength !== size*depth) throw new RangeError(`Wrong BC byte length at mip ${i}`);
    if (native) return {width:w,height:h,data:bytes,block};
    const data = new Uint8Array(4*w*h*depth);
    const layerRGBA = format===BC1Format || format===BC3Format;
    for (let z=0;z<depth;z++) {
      const start = z*w*h*4;
      if (layerRGBA) {
        decodeCompressedBlock(format,bytes.subarray(z*size,(z+1)*size),w,h,data.subarray(start,start+w*h*4));
      } else {
        const raw = decodeCompressedBlock(format,bytes.subarray(z*size,(z+1)*size),w,h), channels = raw.length/(w*h);
        for (let j=0,k=start;j<raw.length;j+=channels,k+=4) {
          data[k] = raw[j]; if (channels===2) data[k+1] = raw[j+1]; data[k+3] = 255;
        }
      }
    }
    return {width:w,height:h,data};
  });
  return {format:native ? format : 'rgba8unorm',levels};
}

export const unwrap = v => v && typeof v === 'object' && 'value' in v ? v.value : v;
export function components(value) {
  const v = unwrap(value);
  if (v?.elements) return v.elements;
  if (v?.toArray) return v.toArray();
  if (Array.isArray(v)) {
    for (let i=0;i<v.length;i++) if (typeof v[i]!=='number') return v.flatMap(item => Array.from(components(item)));
    return v;
  }
  return ArrayBuffer.isView(v) ? v : [v];
}
// Recheck source selectors as well as the material version: named families can
// change without recompiling an otherwise unchanged material.
export function shaderFamily(registry,m,previous) {
  if (!m.isShaderMaterial) return null;
  const tag = m.userData?.shaderFamily;
  if (previous && previous.registry===registry && previous.revision===registry._version && previous.version===m.version &&
      previous.tag===tag && previous.wgsl===m.wgsl && previous.vertex===m.vertexShader && previous.fragment===m.fragmentShader) return previous;
  return {registry,revision:registry._version,version:m.version,tag,wgsl:m.wgsl,vertex:m.vertexShader,fragment:m.fragmentShader,
    family:registry.match(m)};
}
export const standardNames = new Set(['modelMatrix','viewMatrix','projectionMatrix','modelViewMatrix','normalMatrix',
  'cameraPosition','mvp','color','opacity','size','map','tint','worldMatrix','fx','dash']);
export function uniformScratch() {
  return {modelView:new Matrix4(),projection:new Matrix4(),world:new Matrix4(),fx:new Float32Array(40),dash:[0,0,0,0],
    values:{normalMatrix:new Matrix3(),cameraPosition:new Vector3(),mvp:new Matrix4(),tint:[0,0,0,0]}};
}
export function standardUniforms(object,camera,material,gl,renderer,scene,scratch = uniformScratch()) {
  const modelMatrix = object.matrixWorld, viewMatrix = camera.matrixWorldInverse;
  const modelViewMatrix = scratch.modelView.multiplyMatrices(viewMatrix,modelMatrix);
  let projectionMatrix = camera.projectionMatrix;
  if (gl === (camera.depthClip === 'zero-to-one')) {
    projectionMatrix = scratch.projection.copy(projectionMatrix);
    const e = projectionMatrix.elements;
    for (let i=2;i<16;i+=4) e[i] = gl ? 2*e[i]-e[i+1] : .5*(e[i]+e[i+1]);
  }
  if (object.isSprite) {
    // Remove camera and object rotations, matching Raycaster's camera-facing sprite basis.
    const e = modelViewMatrix.elements, m = modelMatrix.elements;
    const d = camera.isPerspectiveCamera && material.sizeAttenuation === false ? -e[14] : 1;
    const w = d*Math.hypot(m[0],m[1],m[2]), h = d*Math.hypot(m[4],m[5],m[6]);
    const r = material.rotation || 0, c = Math.cos(r), s = Math.sin(r);
    e.fill(0,0,12); e[0]=c*w; e[1]=s*w; e[4]=-s*h; e[5]=c*h; e[10]=1;
    e[12] -= e[0]*object.center.x+e[4]*object.center.y;
    e[13] -= e[1]*object.center.x+e[5]*object.center.y;
  }
  const v = scratch.values, {tint} = v, {color,opacity} = material;
  if (!material.isShaderMaterial) {
    v.worldMatrix = object.isSprite ? scratch.world.multiplyMatrices(camera.matrixWorld,modelViewMatrix) : modelMatrix;
    v.fx = effectData(material,renderer,scene,camera,scratch.fx.fill(0));
    const dash = v.dash = scratch.dash;
    dash[0] = material.dashSize ?? 3; dash[1] = material.gapSize ?? 1;
    dash[2] = material.scale ?? 1; dash[3] = +!!material.isLineDashedMaterial;
  }
  v.modelMatrix = modelMatrix; v.viewMatrix = viewMatrix; v.projectionMatrix = projectionMatrix; v.modelViewMatrix = modelViewMatrix;
  v.normalMatrix.getNormalMatrix(modelViewMatrix); v.cameraPosition.setFromMatrixPosition(camera.matrixWorld);
  v.mvp.multiplyMatrices(projectionMatrix,modelViewMatrix);
  v.color = color; v.opacity = opacity; v.size = material.size ?? 1; v.map = material.map;
  tint[0] = color?.r ?? 1; tint[1] = color?.g ?? 1; tint[2] = color?.b ?? 1; tint[3] = opacity ?? 1;
  return v;
}
const quad = new BufferGeometry().setAttribute('position',new BufferAttribute(new Float32Array([0,0,0,1,0,0,1,1,0,0,1,0]),3))
  .setAttribute('uv',new BufferAttribute(new Float32Array([0,0,1,0,1,1,0,1]),2)).setIndex([0,1,2,0,2,3]);

// A fullscreen triangle pair covers the view; unproject with translation removed.
// Cube maps and longitude/latitude maps use the same world-space ray.
const backgrounds = new Map(), cubeSources = new WeakMap();
export function backgroundFrame(f,camera) {
  let texture = f.backdrop;
  const cube = !!texture.isCubeTexture;
  if (cube && !texture.isTexture) {
    if (!cubeSources.has(texture)) cubeSources.set(texture,Object.assign(Object.create(texture),{isTexture:true}));
    texture = cubeSources.get(texture);
  }
  const sphere = !cube && (texture.mapping===303 || texture.mapping===304);
  const kind = cube ? 'cube' : sphere ? 'sphere' : 'flat';
  let material = backgrounds.get(kind);
  if (!material) {
    const glUV = cube ? 'd' : sphere ? 'vec2(atan(d.z,d.x)*.159154943+.5,asin(clamp(d.y,-1.,1.))*.318309886+.5)' : 'vUV';
    const gpuUV = cube ? 'd' : sphere ? 'vec2f(atan2(d.z,d.x)*.159154943+.5,asin(clamp(d.y,-1.,1.))*.318309886+.5)' : 'v.uv';
    material = new ShaderMaterial({side:2,depthTest:false,depthWrite:false,
      vertexShader:`out vec2 vUV; void main(){vUV=position.xy; gl_Position=vec4(vUV*2.-1.,1.,1.);}`,
      fragmentShader:`uniform mat4 rays; uniform highp ${cube ? 'samplerCube' : 'sampler2D'} sky;
        in vec2 vUV; out vec4 result;
        void main(){ vec3 d=normalize((rays*vec4(vUV*2.-1.,.5,1.)).xyz); result=texture(sky,${glUV}); }`,
      wgsl:`struct V { @builtin(position) p:vec4f, @location(0) uv:vec2f }
        @vertex fn vs(@location(0) position:vec3f)->V {return V(vec4f(position.xy*2.-1.,1.,1.),position.xy);}
        @group(0) @binding(0) var sky:texture_${cube ? 'cube' : '2d'}<f32>;
        @group(0) @binding(1) var samp:sampler;
        @group(0) @binding(2) var<uniform> rays:mat4x4f;
        @fragment fn fs(v:V)->@location(0) vec4f {
          let d=normalize((rays*vec4f(v.uv*2.-1.,.5,1.)).xyz); return textureSample(sky,samp,${gpuUV}); }`});
    backgrounds.set(kind,material);
  }
  const rays = camera.matrixWorld.clone().setPosition(0,0,0).multiply(camera.projectionMatrixInverse);
  const object = {matrixWorld:new Matrix4(),renderOrder:0};
  const draw = {object,geometry:quad,material,start:0,count:6,instanceCount:1,uniforms:{rays,sky:texture}};
  return {info:f.info,shaderDraws:[draw],lines:[],points:[],sprites:[]};
}

// Expand only the active range. A repeated index may have different distances
// on successive visits; the closing vertex also needs its own distance.
const lineRanges = new WeakMap();
export function lineDraw(draw) {
  const {geometry:g,object,material,start,count,group} = draw;
  const loop = !!object.isLineLoop, dashed = material.isLineDashedMaterial && !g.attributes.lineDistance;
  if (!loop && !dashed) return draw;
  let ranges = lineRanges.get(g);
  if (!ranges) lineRanges.set(g,ranges = new WeakMap());
  let range = ranges.get(group ?? g);
  if (!range) {
    range = {geometry:Object.assign(Object.create(g),{index:null})};
    ranges.set(group ?? g,range);
  }
  const key = `${geometryVersion(g)}/${start}/${count}/${loop}/${!!dashed}/${!!object.isLineSegments}`;
  const n = count + Number(loop), geometry = range.geometry;
  if (range.key!==key) {
    range.key = key;
    const attrs = geometry.attributes = {};
    for (const [name,a] of Object.entries(g.attributes)) {
      if (a.isInstancedBufferAttribute) { attrs[name] = a; continue; }
      const k = a.itemSize, array = new a.array.constructor(n*k);
      for (let i=0;i<n;i++) {
        const j = start+i%count, offset = k*(g.index?.array[j] ?? j);
        array.set(a.array.subarray(offset,offset+k),i*k);
      }
      attrs[name] = new BufferAttribute(array,k,a.normalized);
    }
    if (dashed || (loop && attrs.lineDistance)) {
      const d = attrs.lineDistance?.array ?? new Float32Array(n), p = attrs.position;
      const distance = i => {
        const j = i*p.itemSize, k = j-p.itemSize, a = p.array;
        return Math.hypot(a[j]-a[k],a[j+1]-a[k+1],p.itemSize>2 ? a[j+2]-a[k+2] : 0);
      };
      for (let i=dashed ? 1 : n-1;i<n;i++) d[i] = d[i-1]+(object.isLineSegments && i%2===0 ? 0 : distance(i));
      attrs.lineDistance = new BufferAttribute(d,1);
    }
  }
  return {...draw,geometry,start:0,count:n};
}

export function collectProgrammableDraws(f) {
  let list = f.shaderDraws;
  if (f.preSorted && !f.points.length && !f.lines.length && !f.sprites.length) return list;
  if (f.points.length || f.lines.length || f.sprites.length) {
    list = list.slice();
    for (const objects of [f.points,f.lines,f.sprites]) for (const object of objects) {
      const geometry = object.geometry ?? quad;
      for (const group of geometry.drawGroups(object.material)) list.push({object,geometry,...group,instanceCount:instanceCount(object)});
    }
  }
  return orderedDraws(list,list===f.shaderDraws);
}

// A group can reuse a material with different per-draw uniforms. Run hooks immediately
// around the actual draw, not while traversing the scene or building the pipeline cache.
export function programmableDraws(f,renderer,scene,camera,draw,drawArg=null) {
  const list = collectProgrammableDraws(f);
  for (let j=0;j<list.length;j++) {
    const item = list[j];
    const {object,geometry,group,count,instanceCount:n} = item;
    const line = object.isLine || object.isLineLoop;
    const topology = object.isPoints ? 'point-list' : object.isLineSegments ? 'line-list' : line ? 'line-strip' : 'triangle-list';
    // Snapshot extra passes before hooks can mutate them, but don't allocate
    // pass/argument arrays for the common single-material draw.
    const base = item.material, extras = base.extraPasses;
    const passes = extras==null || (Array.isArray(extras) && !extras.length) ? null : [base,...extras];
    for (let i=0,passCount=passes?.length ?? 1;i<passCount;i++) {
      const material = passes ? passes[i] : base;
      if (!material || material.visible === false || material.isDisposed) continue;
      if (!item.reflectionPrepared) object.onBeforeRender?.(renderer,scene,camera,geometry,material,group);
      // Both encoders consume this scratch argument synchronously, including
      // nested renders (which have their own scratch). Retaining callers omit it.
      let d = drawArg;
      if (d) {
        d.item = item; d.object = object; d.geometry = geometry; d.group = group;
        d.material = material; d.topology = topology; d.start = item.start; d.count = count;
        d.instanceCount = n; d.uniforms = item.uniforms; d.indirect = item.indirect;
      } else d = {...item,material,topology};
      draw(line ? lineDraw(d) : d);
      object.onAfterRender?.(renderer,scene,camera,geometry,material,group);
      f.info.drawCalls++;
      if (object.isPoints) f.info.points = (f.info.points || 0)+count*n;
      else if (line) f.info.lines = (f.info.lines || 0)+(object.isLineSegments ? Math.floor(count/2) : object.isLineLoop ? count : count-1)*n;
      else f.info.triangles += Math.floor(count/3)*n;
    }
  }
}

// Keep grouped built-ins on the PBR path, with one stable cache identity per range.
const groupMeshes = new WeakMap();
export function prepareGroups(f,renderer,scene,camera) {
  // A reflector renders a second camera. Capture before the main frame uniforms
  // are uploaded and before a render pass locks the shared WebGPU encoder.
  for (const item of f.shaderDraws) {
    const {object,geometry,material,group} = item;
    if (!object.isReflector) continue;
    object.onBeforeRender?.(renderer,scene,camera,geometry,material,group);
    item.reflectionPrepared = true;
  }
  for (const {object,material,geometry,group,start,count,instanceCount} of f.groupedDraws) {
    let byGroup = groupMeshes.get(object);
    if (!byGroup) groupMeshes.set(object,byGroup = new WeakMap());
    const key = group ?? geometry;
    let mesh = byGroup.get(key);
    if (!mesh) byGroup.set(key,mesh = Object.create(object));
    Object.assign(mesh,{material,range:{start,count},count:instanceCount,group,sourceObject:object});
    object.onBeforeRender?.(renderer,scene,camera,geometry,material,group);
    (material.transparent ? f.transparent : f.opaque).push(mesh); f.all.push(mesh);
    f.info.drawCalls++; f.info.triangles += Math.floor(count/3)*instanceCount;
    if (material.transparent) f.info.transparency = true;
  }
}
export function afterFixed(mesh,renderer,scene,camera) {
  const o = mesh.sourceObject ?? mesh;
  o.onAfterRender?.(renderer,scene,camera,mesh.geometry,mesh.material,mesh.group ?? null);
}
export function attributesFor({geometry,object}) {
  return object.isInstancedMesh ? {...geometry.attributes,instanceMatrix:object.instanceMatrix,instanceColor:object.instanceColor} : geometry.attributes;
}
export function track(renderer,cache,resource,item,destroy,kind) {
  if (resource.isDisposed) throw new Error('Cannot upload a disposed resource');
  const {memory} = renderer.info;
  if (kind) memory[kind]++;
  item.dispose = () => {
    if (cache.get(resource) !== item) return;
    cache.delete(resource); resource._cleanup?.delete(item.dispose);
    if (kind) memory[kind]--;
    destroy(item);
  };
  cache.set(resource,item); resource.onDispose?.(renderer,item.dispose); return item;
}
export function releaseCaches(...caches) {
  for (const cache of caches) for (const item of cache.values()) item.dispose();
}
