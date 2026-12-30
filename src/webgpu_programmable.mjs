import {BufferAttribute} from './scene.impl.mjs';
import {Texture} from './render_targets.mjs';
import {createCapabilities, GpuMedian, RendererSettings, projectionZeroToOne} from './renderer_common.mjs';
import {bcFormats,track,releaseCaches,standardUniforms as commonUniforms,uniformScratch,shaderFamily,attributesFor,programmableDraws,collectProgrammableDraws,lineDraw,unwrap,emptyVolume} from './programmable_common.mjs';
import {webgpuTargets} from './webgpu_targets.mjs';
import {pipelineKey as basePipelineKey,pipelineState,reflectBindings,bindingPlan,configurePipeline,releasePipeline,invalidateResource,bindResources,identify} from './webgpu_bindings.mjs';

// Each submission owns the offsets it records. A nested standalone submission
// (e.g. compute from a render hook) must not reset its outer encoder's arena.
function uniformArena(device,commands) {
  const alignment = Math.max(16,device.limits.minUniformBufferOffsetAlignment);
  const slices = new WeakMap();
  let buffer, staging, words, cursor = 0, epoch = 0, previousBytes = -1;
  function reset() { cursor = 0; previousBytes = -1; epoch++; }
  function flush() {
    if (cursor) device.queue.writeBuffer(buffer,0,staging,0,cursor);
    reset();
  }
  function stage(data,range) {
    const bytes = data.byteLength, byteOffset = data.byteOffset, size = Math.ceil(bytes/16)*16;
    // A reference alone isn't a snapshot: render hooks and packers often
    // mutate the same typed array between draws. Compare the arena bytes as
    // integers (including signed zero and NaN payloads) before reusing a slice.
    let slice;
    if (((byteOffset|bytes)&3)===0) {
      slice = slices.get(data);
      if (!slice || slice.src.byteLength!==bytes || slice.src.byteOffset!==byteOffset) {
        slice = {src:new Uint32Array(data.buffer,byteOffset,bytes/4),epoch:-1,offset:0};
        slices.set(data,slice);
      }
      // A different scratch array may contain the same uniform. On its first
      // use, try only the preceding allocation, without retaining its source.
      const candidate = slice.epoch===epoch ? slice.offset : previousBytes===bytes ? cursor-size : -1;
      if (candidate>=0) {
        const src = slice.src, start = candidate/4, n = src.length;
        let i = 0;
        while (i<n && src[i]===words[start+i]) i++;
        if (i===n) {
          if (slice.epoch!==epoch) { slice.epoch = epoch; slice.offset = candidate; }
          range.buffer = buffer; range.offset = candidate; range.size = size;
          return;
        }
      }
    }
    let offset = Math.ceil(cursor/alignment)*alignment;
    if (!buffer || offset+size>staging.length) {
      let capacity = buffer ? staging.length*2 : 512*1024;
      while (capacity<size) capacity *= 2;
      if (buffer) {
        // Previously encoded groups keep the old allocation through submit.
        flush(); commands.invalidateResource(buffer); commands.destroy(buffer); offset = 0;
      }
      staging = new Uint8Array(capacity); words = new Uint32Array(staging.buffer);
      buffer = identify(device.createBuffer({label:'rt-uniform-arena',size:capacity,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}));
    }
    if (slice) {
      words.set(slice.src,offset/4);
      slice.epoch = epoch; slice.offset = offset;
    } else staging.set(new Uint8Array(data.buffer,byteOffset,bytes),offset);
    cursor = offset+size; previousBytes = bytes;
    if (bytes<size) staging.fill(0,offset+bytes,cursor);
    range.buffer = buffer; range.offset = offset; range.size = size;
  }
  return {flush,stage,reset,dispose() { buffer?.destroy(); }};
}

// Multi-pass WebGPU timestamp profiler. Lazily allocates one query set and a
// small MAP_READ ring on first timestamped pass so idle renderers allocate nothing.
function createGpuProfiler(device,renderer) {
  const supported = !!(device.features?.has('timestamp-query') && typeof device.createQuerySet==='function');
  const MAX_PASSES = 32, RING_SLOTS = 3;
  const median = new GpuMedian(), passMs = Object.create(null);
  let querySet = null, resolveBuf = null, ring = null, next = 0;
  let activeSlot = null, slotEpoch = -1, disposed = false;
  let sampleCount = 0, sampleInterval = 16, warmupSamples = 5;
  function ensureResources() {
    if (querySet) return true;
    const B = GPUBufferUsage;
    querySet = device.createQuerySet({label:'rt-gpu-timestamps',type:'timestamp',count:MAX_PASSES*2});
    resolveBuf = device.createBuffer({label:'rt-gpu-ts-resolve',size:MAX_PASSES*16,usage:B.QUERY_RESOLVE|B.COPY_SRC});
    ring = Array.from({length:RING_SLOTS},(_,i) => ({
      buf:device.createBuffer({label:`rt-gpu-ts-read-${i}`,size:MAX_PASSES*16,usage:B.COPY_DST|B.MAP_READ}),
      count:0, labels:new Array(MAX_PASSES)
    }));
    return true;
  }
  function timestampWrites(label,epoch) {
    if (!supported || disposed) return undefined;
    if (slotEpoch!==epoch) {
      slotEpoch = epoch;
      const idx = sampleCount++;
      if (idx>=warmupSamples && sampleInterval>1 && (idx%sampleInterval)!==0) {
        activeSlot = null;
        return undefined;
      }
      ensureResources();
      const candidate = ring[next];
      if (candidate.buf.mapState==='unmapped') {
        next = (next+1)%RING_SLOTS;
        candidate.count = 0;
        activeSlot = candidate;
      } else activeSlot = null;
    }
    if (!activeSlot || activeSlot.count>=MAX_PASSES) return undefined;
    const idx = activeSlot.count++;
    activeSlot.labels[idx] = label || 'pass';
    return {querySet,beginningOfPassWriteIndex:idx*2,endOfPassWriteIndex:idx*2+1};
  }
  function prepareSubmit(enc) {
    const slot = activeSlot;
    activeSlot = null;
    if (!slot || !slot.count || disposed) return null;
    const n = slot.count;
    enc.resolveQuerySet(querySet,0,n*2,resolveBuf,0);
    enc.copyBufferToBuffer(resolveBuf,0,slot.buf,0,n*16);
    return {slot,n,labels:slot.labels.slice(0,n)};
  }
  function finishSubmit(ticket) {
    if (!ticket || disposed) return;
    const {slot,n,labels} = ticket;
    slot.buf.mapAsync(GPUMapMode.READ).then(() => {
      if (disposed || slot.buf.mapState!=='mapped') return;
      const stamps = new BigUint64Array(slot.buf.getMappedRange(0,n*16));
      let totalNs = 0;
      const framePasses = Object.create(null);
      for (let i=0;i<n;i++) {
        const t0 = stamps[i*2], t1 = stamps[i*2+1];
        if (t1>=t0) {
          const ns = Number(t1-t0);
          totalNs += ns;
          const lbl = labels[i];
          framePasses[lbl] = (framePasses[lbl] || 0) + ns/1e6;
        }
      }
      slot.buf.unmap();
      if (totalNs>0) {
        median.push(totalNs);
        for (const lbl in framePasses) {
          const v = framePasses[lbl];
          passMs[lbl] = passMs[lbl]===undefined ? v : passMs[lbl]*0.85 + v*0.15;
        }
        passSnap = {...passMs};
        if (renderer.stats) {
          renderer.stats.gpuTimingSupported = true;
          renderer.stats.gpuMs = median.ms;
          renderer.stats.gpuPasses = passSnap;
        }
      }
    },() => {});
  }
  let passSnap = null;
  return {
    supported,
    get ms() { return median.ms; },
    get passes() { return median.ms!==null ? passSnap : null; },
    get sampleInterval() { return sampleInterval; },
    set sampleInterval(v) { sampleInterval = Math.max(1, v | 0); },
    get warmupSamples() { return warmupSamples; },
    set warmupSamples(v) { warmupSamples = Math.max(0, v | 0); },
    timestampWrites,
    prepareSubmit,
    finishSubmit,
    abandon() { activeSlot = null; },
    dispose() {
      disposed = true; activeSlot = null;
      querySet?.destroy(); resolveBuf?.destroy();
      if (ring) for (const s of ring) s.buf.destroy();
      querySet = resolveBuf = ring = null;
    }
  };
}

// Queue writes precede the whole submission. For repeated writes to the same buffer
// within a frame use an ordered copy from a persistent bump-allocated staging ring,
// so earlier passes see their own data without per-write buffer allocation churn.
function commandStream(renderer) {
  const {device} = renderer, B = GPUBufferUsage, deferred = [], afterSubmit = [];
  const beforeSubmit = [], afterRelease = [];
  const arenas = [], invalidated = [], cache = {}, bundleLinks = new WeakMap();
  const profiler = createGpuProfiler(device,renderer);
  const MAX_STAGE_SLAB = 4*1024*1024, INITIAL_STAGE_SLAB = 256*1024;
  let active, pending = 0, submitEpoch = 1, uniformMeasure = null;
  let stageSlab = null, stageBytes = null, stageCursor = 0;
  function invalidateBundlesFor(resource) {
    if (!resource || (typeof resource!=='object' && typeof resource!=='function')) return;
    const set = bundleLinks.get(resource);
    if (!set) return;
    for (const slot of set) slot.valid = false;
  }
  function encoder() {
    if (active) return active;
    const enc = device.createCommandEncoder(); pending++; return enc;
  }
  function release() {
    if (--pending) return;
    submitEpoch++;
    for (const resource of invalidated) { invalidateResource(cache,resource); invalidateBundlesFor(resource); }
    for (const item of deferred) { invalidateBundlesFor(item); item.destroy(); }
    invalidated.length = deferred.length = 0;
    for (let i=0;i<afterRelease.length;i++) afterRelease[i]();
    afterRelease.length = 0;
  }
  function flushStage() {
    if (stageCursor && stageSlab) {
      device.queue.writeBuffer(stageSlab,0,stageBytes,0,stageCursor);
      stageCursor = 0;
    }
  }
  function flush(enc) {
    let ticket = null;
    try {
      arenas[pending-1]?.flush();
      flushStage();
      for (let i=0;i<beforeSubmit.length;i++) beforeSubmit[i]();
      ticket = profiler.prepareSubmit(enc);
      device.queue.submit([enc.finish()]);
    } finally { release(); }
    profiler.finishSubmit(ticket);
    for (const resolve of afterSubmit) resolve();
    afterSubmit.length = 0;
  }
  renderer.beginFrame = () => {
    RendererSettings.prototype.beginFrame.call(renderer);
    active = encoder(); return renderer;
  };
  renderer.endFrame = () => {
    RendererSettings.prototype.endFrame.call(renderer);
    const enc = active; active = null; flush(enc); return renderer;
  };
  renderer.writeBuffer = (buffer,data,offset=0) => {
    if (!active) return device.queue.writeBuffer(buffer,offset,data);
    const bytes = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer,data.byteOffset,data.byteLength) : new Uint8Array(data);
    if (bytes.length%4) throw new RangeError('GPU buffer writes require 4-byte alignment');
    if (!bytes.length) return;
    if (bytes.length>MAX_STAGE_SLAB) {
      const stage = device.createBuffer({label:'rt-write-stage-large',size:bytes.length,usage:B.COPY_SRC,mappedAtCreation:true});
      new Uint8Array(stage.getMappedRange()).set(bytes); stage.unmap();
      active.copyBufferToBuffer(stage,0,buffer,offset,bytes.length); deferred.push(stage);
      return;
    }
    if (!stageSlab || stageCursor+bytes.length>stageBytes.length) {
      if (stageSlab) {
        flushStage();
        deferred.push(stageSlab);
      }
      let capacity = stageBytes ? Math.min(MAX_STAGE_SLAB, stageBytes.length*2) : INITIAL_STAGE_SLAB;
      while (capacity<bytes.length) capacity = Math.min(MAX_STAGE_SLAB, capacity*2);
      stageBytes = new Uint8Array(capacity);
      stageSlab = device.createBuffer({label:'rt-write-stage',size:capacity,usage:B.COPY_SRC|B.COPY_DST});
      stageCursor = 0;
    }
    const srcOffset = stageCursor;
    stageBytes.set(bytes,srcOffset);
    stageCursor += bytes.length;
    active.copyBufferToBuffer(stageSlab,srcOffset,buffer,offset,bytes.length);
  };
  return {
    encoder,cache,views:new WeakMap(),profiler,
    timestampWrites(label) { return pending ? profiler.timestampWrites(label,submitEpoch) : undefined; },
    get submitEpoch() { return submitEpoch; },
    get inSubmission() { return pending>0 || !!active; },
    onBeforeSubmit(fn) { beforeSubmit.push(fn); },
    deferRelease(fn) { if (active || pending) afterRelease.push(fn); else fn(); },
    linkBundle(resource,slot) {
      if (!resource || (typeof resource!=='object' && typeof resource!=='function')) return;
      let set = bundleLinks.get(resource);
      if (!set) bundleLinks.set(resource,set = new Set());
      if (!set.has(slot)) { set.add(slot); slot.links.push(set); }
    },
    unlinkBundle(slot) {
      const links = slot.links;
      for (let i=0;i<links.length;i++) links[i].delete(slot);
      links.length = 0;
    },
    setUniformMeasure(fn) { uniformMeasure = fn; },
    invalidateBindings() { cache.layouts = cache.anchors = cache.byResource = undefined; },
    invalidateResource(resource) {
      invalidateBundlesFor(resource);
      // A rollover can occur halfway through resolving a group with several
      // uniforms. Retire even groups published later in this same submission.
      if (pending) invalidated.push(resource); else invalidateResource(cache,resource);
    },
    abandon() {
      // An explicit frame can still submit its previous draws in endFrame().
      if (!active) { arenas[pending-1]?.reset(); stageCursor = 0; profiler.abandon(); release(); }
    },
    uniform(data,range) {
      if (uniformMeasure) uniformMeasure(data);
      const arena = arenas[pending-1] ??= uniformArena(device,this);
      arena.stage(data,range);
    },
    submit(enc) { if (!active) flush(enc); },
    submitted(enc) { if (active) return new Promise(resolve => afterSubmit.push(resolve)); flush(enc); },
    // A later draw can replace attributes or textures referenced earlier in the
    // same automatic render, not just between explicit beginFrame/endFrame calls.
    destroy(item) { invalidateBundlesFor(item); if (active || pending) deferred.push(item); else item.destroy(); },
    dispose() {
      this.invalidateBindings(); this.views = new WeakMap(); uniformMeasure = null;
      profiler.dispose();
      stageSlab?.destroy(); stageSlab = stageBytes = null; stageCursor = 0;
      for (const arena of arenas) arena?.dispose();
      for (const item of deferred) item.destroy();
      for (const resolve of afterSubmit) resolve();
      beforeSubmit.length = 0;
      for (let i=0;i<afterRelease.length;i++) afterRelease[i]();
      afterRelease.length = 0;
      invalidated.length = deferred.length = afterSubmit.length = arenas.length = 0;
    }
  };
}
// fx: fog tint/mode, parameters, negative view-Z row, clip counts, six planes.
export const effectsWGSL = `
fn fogVisibility(world:vec3f) -> f32 {
  let p = vec4f(world,1.);
  let count = u32(obj.fx[3].x);
  var clipped = 0u;
  for (var i=0u;i<count;i++) { if (dot(p,obj.fx[4u+i])<0.) { clipped++; } }
  if (clipped>0u && (obj.fx[3].y==0. || clipped==count)) { discard; }
  let depth = dot(p,obj.fx[2]); let fog = obj.fx[1];
  if (obj.fx[0].w==1.) { return saturate((fog.y-depth)/max(fog.y-fog.x,1e-6)); }
  if (obj.fx[0].w==2.) { return exp(-fog.z*fog.z*depth*depth); }
  return 1.;
}`;
function basicSource(mapped,colored,dashed) {
  return `struct Params { mvp:mat4x4f, worldMatrix:mat4x4f, tint:vec4f, dash:vec4f, fx:array<vec4f,10> }
    @group(0) @binding(0) var<uniform> obj:Params;
    ${effectsWGSL}
    struct V { @builtin(position) p:vec4f, @location(0) uv:vec2f, @location(1) world:vec3f,
      @location(2) tint:vec4f, @location(3) distance:f32 }
    @vertex fn vs(@location(0) position:vec3f${mapped ? ', @location(1) uv:vec2f' : ''}
      ${colored ? ', @location(2) color:vec4f' : ''}${dashed ? ', @location(3) lineDistance:f32' : ''}) -> V {
      let p=vec4f(position,1);
      return V(obj.mvp*p,${mapped ? 'uv' : 'vec2f(0)'},(obj.worldMatrix*p).xyz,
        obj.tint${colored ? '*color' : ''},${dashed ? 'lineDistance' : '0.'});
    }
    ${mapped ? '@group(0) @binding(1) var map:texture_2d<f32>; @group(0) @binding(2) var samp:sampler;' : ''}
    @fragment fn fs(v:V) -> @location(0) vec4f {
      let color=v.tint${mapped ? '*textureSample(map,samp,v.uv)' : ''};
      ${dashed ? `let d=v.distance*obj.dash.z; let period=max(obj.dash.x+obj.dash.y,1e-6);
      if (d-period*floor(d/period)>obj.dash.x) { discard; }` : ''}
      return vec4f(mix(obj.fx[0].rgb,color.rgb,fogVisibility(v.world)),color.a);
    }`;
}
function sourceFor(renderer,material,colored,dashed,family) {
  let wgsl = material.isShaderMaterial ? material.wgsl : basicSource(!!material.map,colored,dashed);
  if (!wgsl || wgsl===family?.name) wgsl = family?.wgsl;
  if (typeof wgsl==='function') wgsl = wgsl(material,renderer);
  if (!wgsl) throw new Error('ShaderMaterial requires WGSL or a matching shader family');
  const shader = {wgsl}; material.onBeforeCompile?.(shader,renderer); wgsl = shader.wgsl;
  const vertex = wgsl.vertex ?? wgsl, fragment = wgsl.fragment ?? wgsl;
  const code = vertex===fragment ? vertex : vertex+'\n'+fragment;
  return {vertex,fragment,code,family};
}
// Only fragment return locations are color outputs. Vertex attributes and
// inter-stage inputs may reuse these locations in the same WGSL module.
function fragmentOutputs(source,entryPoint) {
  const code = source.replace(/\/\*[\s\S]*?\*\/|\/\/[^\n]*/g,'');
  const functions = code.matchAll(/@fragment\s+fn\s+(\w+)\s*\([^{}]*?\)\s*->\s*([^{]+)/g);
  for (const [,name,ret] of functions) {
    if (entryPoint && name!==entryPoint) continue;
    const body = new RegExp(`struct\\s+${ret.trim().match(/^\w+/)?.[0]}\\s*\\{([^}]*)\\}`).exec(code)?.[1] ?? ret;
    return new Set([...body.matchAll(/@location\s*\(\s*(\d+)/g)].map(m => +m[1]));
  }
  return new Set([0]);
}
function parseVertexSpecs(vertex,entryPoint) {
  // Only vertex inputs, never inter-stage locations. Resolve the shorthand
  // @location(0) p fallback against each geometry, not the first one seen.
  let args = '';
  for (const [,name,params] of vertex.matchAll(/@vertex\s+fn\s+(\w+)\s*\(([\s\S]*?)\)\s*->/g)) {
    if (!entryPoint || name===entryPoint) { args = params; break; }
  }
  let inputs = args;
  for (const [,type] of args.matchAll(/:\s*(\w+)/g)) {
    const body = new RegExp(`struct\\s+${type}\\s*\\{([^}]*)\\}`).exec(vertex)?.[1];
    if (body) inputs += body;
  }
  return [...inputs.matchAll(/@location\s*\(\s*(\d+)\s*\)\s*(\w+)\s*:\s*([\w<>]+)/g)].map(([,i,name,type]) =>
    ({name,location:+i,type}));
}
const conversions = new WeakMap();
function vertexArray(attr,mode) {
  const src = attr.array, repeat = mode===3 ? 1 : attr.meshPerAttribute ?? 1;
  if (!mode && repeat===1) return src;
  let variants = conversions.get(attr);
  if (!variants) conversions.set(attr,variants = []);
  const old = variants[mode];
  if (old && old.src===src && old.version===attr.version && old.repeat===repeat && old.normalized===attr.normalized &&
      old.stride===attr.itemSize) return old.array;
  let array = src;
  if (mode===3) array = Uint32Array.from(src);
  else if (mode) {
    const signed = src.constructor.name.startsWith('Int');
    if (mode===2 && !attr.normalized) array = (signed ? Int32Array : Uint32Array).from(src);
    else {
      const max = 2**(8*src.BYTES_PER_ELEMENT-Number(signed))-1;
      array = Float32Array.from(src,v => attr.normalized ? Math.max(-1,v/max) : v);
    }
  }
  if (repeat>1) {
    const repeated = new array.constructor(array.length*repeat), stride = attr.itemSize;
    for (let j=0;j<repeated.length;j++) repeated[j] = array[Math.floor(j/(stride*repeat))*stride+j%stride];
    array = repeated;
  }
  variants[mode] = {src,version:attr.version,repeat,normalized:attr.normalized,stride:attr.itemSize,array};
  return array;
}
function currentLayout(cached,draw,specs,explicit) {
  const {geometry,object} = draw, {slots} = cached, attrs = geometry.attributes;
  if (cached.explicit!==explicit || slots.length!==specs.length || cached.attributes!==attrs ||
      (object.isInstancedMesh && (cached.matrix!==object.instanceMatrix || cached.color!==object.instanceColor))) return false;
  // Direct Float32 vertex streams have no conversion/version dependency.
  // Stride and instancing can still change in place without a version bump.
  if (cached.direct) {
    for (let i=0;i<slots.length;i++) {
      const slot = slots[i], attr = attrs[slot.name];
      if (attr!==slot.attr || attr.array!==slot.src || attr.itemSize!==slot.itemSize ||
          attr.isInstancedBufferAttribute || attr.isInterleavedBufferAttribute || (attr.meshPerAttribute ?? 1)!==1 ||
          (slot.packed && (attr.usage===35048 || attr.updateRanges?.length || attr.count!==slot.vertexCount))) return false;
    }
    return true;
  }
  let names;
  for (let i=0;i<slots.length;i++) {
    const slot = slots[i], name = slot.name;
    // Parsed slots with an exact name need no descriptor lookup. Explicit
    // layouts are mutable; shorthand fallbacks also depend on property order.
    if (explicit) {
      const desc = specs[i];
      if (desc.name!==name || (desc.location ?? desc.shaderLocation ?? i)!==slot.location ||
          desc.type!==slot.type || desc.format!==slot.explicitFormat || desc.stepMode!==slot.explicitStep ||
          desc.arrayStride!==slot.explicitStride || (desc.offset ?? 0)!==slot.explicitOffset) return false;
    } else if (slot.fallback && (attrs[specs[i].name] || (names ??= Object.keys(attributesFor(draw)))[slot.location]!==name)) return false;
    const attr = slot.objectAttribute ? object[name] : attrs[name];
    const source = attr?.isInterleavedBufferAttribute ? attr.data : attr;
    if (attr!==slot.attr || !!attr.isInterleavedBufferAttribute!==slot.interleaved || source!==slot.source ||
        source.array!==slot.src || attr.itemSize!==slot.itemSize || attr.normalized!==slot.normalized ||
        (slot.interleaved && (source.stride!==slot.interleavedStride || attr.offset!==slot.interleavedOffset)) ||
        !!attr.isInstancedBufferAttribute!==slot.instanced || attr.meshPerAttribute!==slot.repeat ||
        (slot.packed && (attr.usage===35048 || attr.updateRanges?.length || attr.count!==slot.vertexCount))) return false;
    if (!slot.interleaved && slot.array!==slot.src && slot.version!==attr.version) {
      slot.array = vertexArray(attr,slot.mode); slot.version = attr.version;
    }
  }
  return true;
}
function vertexLayout(draw,p) {
  const {material,geometry,object} = draw;
  let specs = material.vertexLayout ?? p.family?.vertexLayout;
  if (typeof specs==='function') specs = specs(material,geometry);
  if (!specs) specs = p.parsedVertexSpecs ??= p.vertexEntryPoint ? parseVertexSpecs(p.vertex,p.vertexEntryPoint) :
    (p.shader.vertexSpecs ??= parseVertexSpecs(p.vertex));
  let layouts = p.vertexLayouts.get(geometry);
  if (!layouts) p.vertexLayouts.set(geometry,layouts = {});
  const instances = object.isInstancedMesh && (layouts.instances ??= new WeakMap());
  const cached = instances ? instances.get(object) : layouts.base, explicit = specs!==p.parsedVertexSpecs;
  if (cached && currentLayout(cached,draw,specs,explicit)) return cached;
  const attrs = attributesFor(draw), slots = [];
  let names, direct = !explicit && !object.isInstancedMesh;
  for (let i=0;i<specs.length;i++) {
    const desc = specs[i], location = desc.location ?? desc.shaderLocation ?? i, type = typeof desc.type==='string' ? desc.type : '';
    const name = specs===p.parsedVertexSpecs && !attrs[desc.name] ? (names ??= Object.keys(attrs))[location] : desc.name;
    const attr = attrs[name];
    if (!attr) throw new Error(`Missing GPU vertex attribute ${name}`);
    const isInterleaved = !!attr.isInterleavedBufferAttribute;
    const source = isInterleaved ? attr.data : attr;
    const instance = !!(attr.isInstancedBufferAttribute || source.isInstancedInterleavedBuffer || name==='instanceMatrix' || name==='instanceColor');
    const stepMode = desc.stepMode ?? (instance ? 'instance' : 'vertex');
    const matrix = attr.itemSize===16, n = matrix ? 4 : attr.itemSize;
    const integer = type.endsWith('i') || type.endsWith('u') || type==='i32' || type==='u32' || type.endsWith('i32>') || type.endsWith('u32>');
    const mode = desc.format || source.array instanceof Float32Array ? 0 : integer ? 2 : 1;
    const nativeInterleaved = isInterleaved && mode===0 && !matrix;
    const array = nativeInterleaved ? source.array : vertexArray(attr,mode);
    if (instance || mode || isInterleaved || name!==desc.name || array!==source.array) direct = false;
    const scalar = array instanceof Float32Array ? 'float32' : array instanceof Int32Array ? 'sint32' : 'uint32';
    const arrayStride = desc.arrayStride ?? (nativeInterleaved ? source.stride*array.BYTES_PER_ELEMENT : attr.itemSize*array.BYTES_PER_ELEMENT);
    const format = desc.format ?? scalar+(n===1 ? '' : 'x'+n);
    const offset = desc.offset ?? (nativeInterleaved ? attr.offset*array.BYTES_PER_ELEMENT : 0);
    slots.push({name,attr,source,array,location,stepMode,arrayStride,format,matrix,offset,mode,src:source.array,
      version:source.version,itemSize:attr.itemSize,normalized:attr.normalized,instanced:!!attr.isInstancedBufferAttribute,
      interleaved:nativeInterleaved,interleavedStride:nativeInterleaved ? source.stride : 0,
      interleavedOffset:nativeInterleaved ? attr.offset : 0,vertexCount:attr.count,packed:false,
      repeat:attr.meshPerAttribute,fallback:!explicit && name!==desc.name,type:desc.type,
      objectAttribute:!!object.isInstancedMesh && (name==='instanceMatrix' || name==='instanceColor'),
      explicitFormat:desc.format,explicitStep:desc.stepMode,explicitStride:desc.arrayStride,explicitOffset:desc.offset ?? 0});
  }
  // Automatically interleave 3+ static per-vertex Float32 streams into one cache-coherent
  // GPU vertex buffer (cutting setVertexBuffer calls and GPU buffer objects by ~5x).
  // Skip terrain families whose huge ground/crater meshes stay non-interleaved so
  // apron and ground share a single compiled terrain pipeline instead of duplicating it.
  const famName = p.family?.name;
  const skipAutoPack = famName==='terrain' || famName==='reviewed-terrain';
  const packCandidates = [];
  if (!skipAutoPack) for (let i=0;i<slots.length;i++) {
    const sl = slots[i];
    if (sl.mode===0 && !sl.interleaved && !sl.matrix && sl.stepMode==='vertex' && !sl.objectAttribute &&
        sl.array instanceof Float32Array && sl.explicitStride===undefined && sl.explicitOffset===0 &&
        sl.attr.usage!==35048 && !(sl.attr.updateRanges?.length) && sl.vertexCount>=3 && sl.vertexCount<=65536 &&
        sl.array.length>=sl.vertexCount*sl.itemSize) {
      packCandidates.push(sl);
    }
  }
  let packedSet = null, packedCount = 0;
  if (packCandidates.length>=3) {
    const counts = new Map();
    for (const sl of packCandidates) counts.set(sl.vertexCount,(counts.get(sl.vertexCount) ?? 0)+1);
    let bestN = 0, bestCount = 0;
    for (const [n,c] of counts) if (c>bestCount) { bestN = n; bestCount = c; }
    if (bestCount>=3) {
      const members = packCandidates.filter(sl => sl.vertexCount===bestN);
      let totalFloats = 0;
      for (const sl of members) totalFloats += sl.itemSize;
      if (totalFloats<=64) {
        packedSet = new Set(members);
        packedCount = bestN;
        for (const sl of members) sl.packed = true;
      }
    }
  }
  const vbGroups = [], interleavedMap = new Map();
  let packedGroup = null;
  for (let i=0;i<slots.length;i++) {
    const sl = slots[i];
    if (sl.interleaved) {
      const gKey = `${sl.stepMode}:${sl.arrayStride}`;
      let bySource = interleavedMap.get(sl.source);
      if (!bySource) interleavedMap.set(sl.source,bySource = new Map());
      let grp = bySource.get(gKey);
      if (!grp) {
        grp = {kind:'interleaved',mapKey:sl.source,source:sl.source,stepMode:sl.stepMode,arrayStride:sl.arrayStride,
          attributes:[],members:[]};
        bySource.set(gKey,grp);
        vbGroups.push(grp);
      }
      grp.attributes.push({shaderLocation:sl.location,offset:sl.offset,format:sl.format});
      grp.members.push(sl);
    } else if (packedSet?.has(sl)) {
      if (!packedGroup) {
        packedGroup = {kind:'packed',mapKey:'',stepMode:'vertex',arrayStride:0,totalFloats:0,vertexCount:packedCount,
          attributes:[],members:[]};
        vbGroups.push(packedGroup);
      }
      const byteOffset = packedGroup.totalFloats*4;
      packedGroup.attributes.push({shaderLocation:sl.location,offset:byteOffset,format:sl.format});
      packedGroup.members.push({...sl,packedFloatOffset:packedGroup.totalFloats});
      packedGroup.totalFloats += sl.itemSize;
      packedGroup.arrayStride = packedGroup.totalFloats*4;
    } else {
      const mapKey = (sl.name==='instanceMatrix' || sl.name==='instanceColor') ? sl.attr : sl.name;
      vbGroups.push({kind:'single',mapKey,sl,stepMode:sl.stepMode,arrayStride:sl.arrayStride,
        attributes:Array.from({length:sl.matrix ? 4 : 1},(_,j) => ({shaderLocation:sl.location+j,offset:sl.offset+j*16,format:sl.format}))});
    }
  }
  if (packedGroup) {
    packedGroup.mapKey = 'rt:packed:' + packedGroup.members.map(m => `${m.name}:${m.itemSize}:${m.location}`).join(',');
  }
  let key = '';
  const buffers = new Array(vbGroups.length);
  for (let i=0;i<vbGroups.length;i++) {
    const g = vbGroups[i];
    buffers[i] = {stepMode:g.stepMode,arrayStride:g.arrayStride,attributes:g.attributes};
    key += `|B${i}:${g.stepMode}:${g.arrayStride}`;
    for (let j=0;j<g.attributes.length;j++) {
      const a = g.attributes[j];
      key += `,${a.shaderLocation}:${a.format}@${a.offset}`;
    }
  }
  const layout = {explicit,direct,slots,vbGroups,buffers,key,attributes:geometry.attributes,matrix:object.instanceMatrix,color:object.instanceColor};
  if (instances) instances.set(object,layout);
  else layouts.base = layout;
  return layout;
}
// Ranges are element offsets, while WebGPU destinations and write lengths
// must be word-aligned. Do not sort or merge the caller's shared range list.
function writeAttribute(queue,buffer,array,ranges) {
  if (!ranges?.length) return queue.writeBuffer(buffer,0,array);
  const size = array.BYTES_PER_ELEMENT, align = Math.max(1,4/size);
  const mayNeedSort = ranges.length>4 && array.byteLength>65536;
  let lo = array.length, hi = 0, sorted = true;
  for (let i=0;i<ranges.length;i++) {
    const {start,count} = ranges[i], end = start+count;
    if (!Number.isInteger(start) || !Number.isInteger(count) || start<0 || count<=0 || end>array.length) {
      return queue.writeBuffer(buffer,0,array);
    }
    if (mayNeedSort && sorted && i && start<ranges[i-1].start) sorted = false;
    if (start<lo) lo = start;
    if (end>hi) hi = end;
  }
  lo = Math.floor(lo/align)*align; hi = Math.ceil(hi/align)*align;
  if (ranges.length>4) {
    // The common fragmented case needs just the bounds, no sort or scratch.
    if ((hi-lo)*size<=65536) return queue.writeBuffer(buffer,lo*size,array,lo,hi-lo);
    const ordered = sorted ? ranges : ranges.slice().sort((a,b) => a.start-b.start);
    const spans = [];
    let first = lo, end = lo;
    for (const range of ordered) {
      const start = Math.floor(range.start/align)*align;
      if ((start-end)*size>256) {
        spans.push(first,end);
        if (spans.length===16) return queue.writeBuffer(buffer,lo*size,array,lo,hi-lo);
        first = start;
      }
      end = Math.max(end,Math.ceil((range.start+range.count)/align)*align);
    }
    spans.push(first,end);
    for (let i=0;i<spans.length;i+=2) queue.writeBuffer(buffer,spans[i]*size,array,spans[i],spans[i+1]-spans[i]);
  } else {
    for (const range of ranges) {
      const start = Math.floor(range.start/align)*align, end = Math.ceil((range.start+range.count)/align)*align;
      queue.writeBuffer(buffer,start*size,array,start,end-start);
    }
  }
}
function writeSlabAttribute(slab,baseOffset,array,ranges) {
  const bytes = slab.bytes, src = new Uint8Array(array.buffer,array.byteOffset,array.byteLength);
  if (!ranges?.length) {
    bytes.set(src,baseOffset);
    slab.markDirty(baseOffset,baseOffset+array.byteLength);
    return;
  }
  const size = array.BYTES_PER_ELEMENT, align = Math.max(1,4/size);
  let lo = array.length, hi = 0;
  for (let i=0;i<ranges.length;i++) {
    const {start,count} = ranges[i], end = start+count;
    if (!Number.isInteger(start) || !Number.isInteger(count) || start<0 || count<=0 || end>array.length) {
      bytes.set(src,baseOffset);
      slab.markDirty(baseOffset,baseOffset+array.byteLength);
      return;
    }
    if (start<lo) lo = start;
    if (end>hi) hi = end;
  }
  lo = Math.floor(lo/align)*align; hi = Math.ceil(hi/align)*align;
  const startB = lo*size, endB = hi*size;
  bytes.set(src.subarray(startB,endB),baseOffset+startB);
  slab.markDirty(baseOffset+startB,baseOffset+endB);
}
const empty = Object.freeze({});
export function webgpuProgrammable(renderer,ctx,format) {
  const {device} = renderer, B = GPUBufferUsage;
  const reverse = !!renderer.reversedDepthBuffer;
  const pipelineKey = reverse ? (...args) => basePipelineKey(...args)+':reverse-z' : basePipelineKey;
  const reversedCompare = {less:'greater','less-equal':'greater-equal',greater:'less','greater-equal':'less-equal'};
  const standardUniforms = !reverse ? commonUniforms : (object,camera,material,gl,settings,scene,scratch) => {
    const values = commonUniforms(object,camera,material,gl,settings,scene,scratch);
    values.projectionMatrix = projectionZeroToOne(camera,scratch.projection,true);
    values.mvp.multiplyMatrices(values.projectionMatrix,values.modelViewMatrix);
    return values;
  };
  renderer.capabilities = createCapabilities('webgpu',{reversedDepthBuffer:reverse,timestampQuery:device.features.has('timestamp-query'),
    indirectFirstInstance:device.features.has('indirect-first-instance'),
    shaderF16:device.features.has('shader-f16'),
    rg11b10ufloatRenderable:device.features.has('rg11b10ufloat-renderable'),
    depth32FloatStencil8:device.features.has('depth32float-stencil8'),
    subgroups:device.features.has('subgroups'),
    compressedTextures:device.features.has('texture-compression-bc') ? [...bcFormats] : [],maxTextureSize:device.limits.maxTextureDimension2D,
    maxArrayLayers:device.limits.maxTextureArrayLayers,maxAnisotropy:16});
  const commands = commandStream(renderer), targets = webgpuTargets(renderer,ctx,format,commands);
  const geometries = new Map(), programs = new Map(), compute = new Map(), storage = new Set();
  const compiledShaders = new Map(), idleShaders = new Set(), pendingTasks = new Map();
  const resources = Object.assign(commands,{image:targets.image,sampler:targets.sampler});
  if (renderer.stats) renderer.stats.gpuTimingSupported = commands.profiler.supported;
  renderer.createStorageBuffer = (byteLength,extraUsage=0) => {
    if (!Number.isSafeInteger(byteLength) || byteLength<1) throw new RangeError('Invalid storage buffer length');
    const buffer = identify(device.createBuffer({size:Math.ceil(byteLength/4)*4,usage:B.STORAGE|B.COPY_SRC|B.COPY_DST|extraUsage}));
    storage.add(buffer); renderer.info.memory.buffers++; return buffer;
  };
  let nextComputeId = 1;
  function computeItem(wgsl,entryPoint) {
    const key = entryPoint+'\n'+wgsl;
    let item = compute.get(key);
    if (!item) {
      const module = device.createShaderModule({code:wgsl});
      compute.set(key,item = {id:nextComputeId++,module,pipelines:new Map(),pendingPipelines:new Map(),entries:reflectBindings(wgsl)});
    }
    return item;
  }
  function precompileComputeAsync({wgsl,entryPoint='main',bindings=empty,label}) {
    const item = computeItem(wgsl,entryPoint);
    const plan = item.plan = bindingPlan(device,item.entries,empty,bindings,item.plan);
    const existing = item.pipelines.get(plan.key);
    if (existing) return Promise.resolve(existing);
    const inFlight = item.pendingPipelines.get(plan.key);
    if (inFlight) return inFlight;
    const desc = {layout:plan.layout(true),compute:{module:item.module,entryPoint}};
    if (typeof device.createComputePipelineAsync!=='function') {
      const pipeline = device.createComputePipeline(desc);
      configurePipeline(pipeline,plan,commands.cache); item.pipelines.set(plan.key,pipeline);
      return Promise.resolve(pipeline);
    }
    const taskKey = `c:${item.id}:${plan.key}`;
    const taskName = label || entryPoint;
    pendingTasks.set(taskKey,taskName);
    const promise = device.createComputePipelineAsync(desc).then(pipeline => {
      if (!renderer.isDisposed && !item.pipelines.has(plan.key)) {
        configurePipeline(pipeline,plan,commands.cache);
        item.pipelines.set(plan.key,pipeline);
      }
      return item.pipelines.get(plan.key) ?? pipeline;
    }).finally(() => {
      item.pendingPipelines.delete(plan.key);
      pendingTasks.delete(taskKey);
    });
    item.pendingPipelines.set(plan.key,promise);
    return promise;
  }
  renderer.dispatchCompute = ({wgsl,entryPoint='main',bindings,workgroups=[1,1,1],label}) => {
    const item = computeItem(wgsl,entryPoint);
    const plan = item.plan = bindingPlan(device,item.entries,empty,bindings,item.plan);
    let pipeline = item.pipelines.get(plan.key);
    if (!pipeline) {
      pipeline = device.createComputePipeline({layout:plan.layout(true),compute:{module:item.module,entryPoint}});
      configurePipeline(pipeline,plan,commands.cache); item.pipelines.set(plan.key,pipeline);
    }
    const enc = commands.encoder();
    try {
      const timestampWrites = commands.timestampWrites(label || 'compute');
      const pass = enc.beginComputePass(timestampWrites ? {timestampWrites} : undefined);
      try {
        pass.setPipeline(pipeline); bindResources(device,pipeline,pass,item.entries,empty,bindings,resources,null,plan,[]);
        pass.dispatchWorkgroups(...workgroups);
      } catch (error) {
        // Close the pass even on a caller-owned frame, preserving the first error.
        try { pass.end(); } catch { /* already invalid */ }
        throw error;
      }
      pass.end();
    } catch (error) {
      commands.abandon(); throw error;
    }
    commands.submit(enc);
  };
  // Coalesced persistent slabs for Render Bundle uniform/indirect staging and
  // dynamic vertex/index attributes. Flushed once per submission via commands.onBeforeSubmit.
  function createSlab(label,usage,align,initialBytes,maxSpan = 262144,maxGap = 16,chunkShift = 12) {
    let buffer = null, bytes = null, u32 = null, dirtyChunks = null, capacity = 0, gen = 0;
    let dirtyMin = Infinity, dirtyMax = 0;
    const freeList = [];
    const CHUNK_SHIFT = chunkShift, CHUNK_SIZE = 1 << CHUNK_SHIFT;
    function flush() {
      if (!buffer || dirtyMax<=dirtyMin) return;
      const span = dirtyMax - dirtyMin;
      const firstC = dirtyMin >>> CHUNK_SHIFT, lastC = (dirtyMax - 1) >>> CHUNK_SHIFT;
      if (span<=maxSpan || !dirtyChunks) {
        device.queue.writeBuffer(buffer,dirtyMin,bytes,dirtyMin,span);
        if (dirtyChunks) dirtyChunks.fill(0,firstC,lastC+1);
      } else {
        let c = firstC;
        while (c<=lastC) {
          while (c<=lastC && !dirtyChunks[c]) c++;
          if (c>lastC) break;
          const runStartC = c;
          let runEndC = c, gap = 0;
          while (c<=lastC) {
            if (dirtyChunks[c]) { dirtyChunks[c] = 0; runEndC = c; gap = 0; }
            else if (++gap>maxGap) break;
            c++;
          }
          const lo = Math.max(dirtyMin, runStartC << CHUNK_SHIFT);
          const hi = Math.min(dirtyMax, (runEndC + 1) << CHUNK_SHIFT);
          if (hi>lo) device.queue.writeBuffer(buffer,lo,bytes,lo,hi-lo);
        }
      }
      dirtyMin = Infinity; dirtyMax = 0;
    }
    function alloc(needed) {
      const size = Math.ceil(Math.max(align,needed)/align)*align;
      if (buffer) {
        for (let i=0;i<freeList.length;i++) {
          const blk = freeList[i];
          if (blk.size>=size) {
            const offset = blk.offset;
            if (blk.size===size) freeList.splice(i,1);
            else { blk.offset += size; blk.size -= size; }
            return {buffer,offset,size,gen};
          }
        }
        flush();
        commands.invalidateResource(buffer);
        commands.destroy(buffer);
      }
      let nextCap = capacity ? capacity*2 : initialBytes;
      while (nextCap<size) nextCap *= 2;
      nextCap = Math.ceil(nextCap/align)*align;
      capacity = nextCap;
      gen++;
      bytes = new Uint8Array(capacity);
      u32 = new Uint32Array(bytes.buffer);
      dirtyChunks = new Uint8Array(Math.ceil(capacity / CHUNK_SIZE));
      buffer = identify(device.createBuffer({label,size:capacity,usage}));
      freeList.length = 0;
      if (capacity>size) freeList.push({offset:size,size:capacity-size});
      dirtyMin = Infinity; dirtyMax = 0;
      return {buffer,offset:0,size,gen};
    }
    function free(offset,size,slotGen) {
      if (!size || slotGen!==gen || !buffer) return;
      let i = 0;
      while (i<freeList.length && freeList[i].offset<offset) i++;
      freeList.splice(i,0,{offset,size});
      if (i+1<freeList.length && freeList[i].offset+freeList[i].size===freeList[i+1].offset) {
        freeList[i].size += freeList[i+1].size;
        freeList.splice(i+1,1);
      }
      if (i>0 && freeList[i-1].offset+freeList[i-1].size===freeList[i].offset) {
        freeList[i-1].size += freeList[i].size;
        freeList.splice(i,1);
      }
      if (freeList.length===1 && freeList[0].offset===0 && freeList[0].size===capacity) {
        flush();
        commands.invalidateResource(buffer);
        commands.destroy(buffer);
        buffer = bytes = u32 = dirtyChunks = null;
        freeList.length = 0; capacity = 0; dirtyMin = Infinity; dirtyMax = 0;
      }
    }
    function markDirty(start,end) {
      if (end<=start) return;
      if (start<dirtyMin) dirtyMin = start;
      if (end>dirtyMax) dirtyMax = end;
      if (dirtyChunks) {
        const c0 = start >>> CHUNK_SHIFT, c1 = (end - 1) >>> CHUNK_SHIFT;
        for (let c=c0;c<=c1;c++) dirtyChunks[c] = 1;
      }
    }
    function dispose() {
      if (buffer) {
        commands.invalidateResource(buffer);
        buffer.destroy();
        buffer = bytes = u32 = dirtyChunks = null;
      }
      freeList.length = 0; capacity = 0; dirtyMin = Infinity; dirtyMax = 0;
    }
    return {
      get buffer() { return buffer; },
      get bytes() { return bytes; },
      get u32() { return u32; },
      get gen() { return gen; },
      alloc, free, markDirty, flush, dispose
    };
  }
  const vSlab = createSlab('rt-dynamic-vb',B.VERTEX|B.INDEX|B.COPY_DST,16,2*1024*1024,32768,8,9);
  function releaseGeoBufferRecord(item) {
    if (item.vSlabGen>0) {
      const off = item.offset, sz = item.slabSize, g = item.vSlabGen;
      item.vSlabGen = 0;
      commands.deferRelease(() => vSlab.free(off,sz,g));
    } else {
      commands.destroy(item.buffer);
      renderer.info.memory.buffers--;
    }
  }
  function geometryBuffers(g) {
    let geo = geometries.get(g);
    if (!geo) geo = track(renderer,geometries,g,{buffers:new Map()},r => {
      for (const item of r.buffers.values()) releaseGeoBufferRecord(item);
      r.buffers.clear(); // also invalidate the active pass's one-entry lookup
    },'geometries');
    return geo.buffers;
  }
  function uploadRec(buffers,key,attr,array,usage,currentFrame) {
    // Different InstancedMesh objects may share the same BufferGeometry while
    // owning independent instanceMatrix/instanceColor streams.
    if (key==='instanceMatrix' || key==='instanceColor') key = attr;
    const old = buffers.get(key);
    const bytes = array.byteLength;
    const canSlab = (usage===B.VERTEX || usage===B.INDEX) && bytes>0 && bytes<=262144 && (bytes&3)===0;
    // Length-tracking views over resizable buffers can grow without changing
    // identity. Only a replacement array needs the constructor check.
    if (old && old.attr===attr && old.bytes===bytes) {
      const same = old.array===array;
      if (same && old.version===attr.version) {
        if (!old.vSlabGen || old.vSlabGen===vSlab.gen) { old.frame=currentFrame; return old; }
      } else if (old.frame!==currentFrame && bytes && (bytes&3)===0 && (same || old.type===array.constructor)) {
        const ranges = same && array===attr.array && old.version+1===attr.version && attr.updateRanges;
        if (old.vSlabGen>0) {
          if (old.vSlabGen===vSlab.gen) {
            writeSlabAttribute(vSlab,old.offset,array,ranges);
            old.frame=currentFrame; old.version=attr.version; old.array=array; return old;
          }
        } else {
          old.updates = (old.updates || 0)+1;
          if (canSlab && old.updates>=3) {
            // Promote streaming vertex/index buffers into the coalesced dynamic slab.
            releaseGeoBufferRecord(old);
            const slice = vSlab.alloc(bytes);
            vSlab.bytes.set(new Uint8Array(array.buffer,array.byteOffset,bytes),slice.offset);
            vSlab.markDirty(slice.offset,slice.offset+bytes);
            const rec = {buffer:slice.buffer,offset:slice.offset,slabSize:slice.size,vSlabGen:slice.gen,
              attr,array,version:attr.version,type:array.constructor,bytes,frame:currentFrame,updates:old.updates};
            buffers.set(key,rec);
            return rec;
          }
          writeAttribute(device.queue,old.buffer,array,ranges);
          old.frame=currentFrame; old.version=attr.version; old.array=array; return old;
        }
      }
    }
    if (canSlab && (attr.usage===35048 || old?.vSlabGen>0)) {
      if (old) releaseGeoBufferRecord(old);
      const slice = vSlab.alloc(bytes);
      vSlab.bytes.set(new Uint8Array(array.buffer,array.byteOffset,bytes),slice.offset);
      vSlab.markDirty(slice.offset,slice.offset+bytes);
      const rec = {buffer:slice.buffer,offset:slice.offset,slabSize:slice.size,vSlabGen:slice.gen,
        attr,array,version:attr.version,type:array.constructor,bytes,frame:currentFrame,updates:(old?.updates || 0)+1};
      buffers.set(key,rec);
      return rec;
    }
    const buffer = identify(device.createBuffer({size:Math.max(4,Math.ceil(bytes/4)*4),usage:usage|B.COPY_DST,mappedAtCreation:true}));
    new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(array.buffer,array.byteOffset,bytes)); buffer.unmap();
    if (old) releaseGeoBufferRecord(old);
    renderer.info.memory.buffers++;
    const rec = {buffer,offset:0,slabSize:0,vSlabGen:0,attr,array,version:attr.version,type:array.constructor,bytes,frame:currentFrame,updates:0};
    buffers.set(key,rec);
    return rec;
  }
  function uploadGroup(buffers,grp,currentFrame) {
    if (grp.kind==='single') return uploadRec(buffers,grp.mapKey,grp.sl.attr,grp.sl.array,B.VERTEX,currentFrame);
    if (grp.kind==='interleaved') return uploadRec(buffers,grp.mapKey,grp.source,grp.source.array,B.VERTEX,currentFrame);
    const old = buffers.get(grp.mapKey), members = grp.members;
    if (old && old.members.length===members.length && old.vertexCount===grp.vertexCount) {
      let same = true;
      for (let i=0;i<members.length;i++) {
        const m = members[i], om = old.members[i];
        if (m.attr!==om.attr || m.attr.array!==om.src || m.attr.version!==om.version) { same = false; break; }
      }
      if (same) { old.frame = currentFrame; return old; }
    }
    const stride = grp.totalFloats, count = grp.vertexCount, byteLength = Math.max(4,count*stride*4);
    const reuse = old && old.frame!==currentFrame && old.bytes===byteLength;
    const packed = reuse ? (old.scratch ??= new Float32Array(count*stride)) : null;
    const buffer = reuse ? old.buffer : identify(device.createBuffer({size:byteLength,usage:B.VERTEX|B.COPY_DST,mappedAtCreation:true}));
    const dst = reuse ? packed : new Float32Array(buffer.getMappedRange(),0,count*stride);
    for (let m=0;m<members.length;m++) {
      const mem = members[m], src = mem.attr.array, size = mem.itemSize, off = mem.packedFloatOffset;
      if (size===3) {
        for (let v=0,si=0,di=off;v<count;v++,si+=3,di+=stride) { dst[di]=src[si]; dst[di+1]=src[si+1]; dst[di+2]=src[si+2]; }
      } else if (size===2) {
        for (let v=0,si=0,di=off;v<count;v++,si+=2,di+=stride) { dst[di]=src[si]; dst[di+1]=src[si+1]; }
      } else if (size===4) {
        for (let v=0,si=0,di=off;v<count;v++,si+=4,di+=stride) { dst[di]=src[si]; dst[di+1]=src[si+1]; dst[di+2]=src[si+2]; dst[di+3]=src[si+3]; }
      } else {
        for (let v=0,si=0,di=off;v<count;v++,si+=size,di+=stride) for (let c=0;c<size;c++) dst[di+c]=src[si+c];
      }
    }
    if (reuse) device.queue.writeBuffer(buffer,0,dst);
    else {
      buffer.unmap();
      if (old) releaseGeoBufferRecord(old);
      renderer.info.memory.buffers++;
    }
    const snap = members.map(m => ({attr:m.attr,src:m.attr.array,version:m.attr.version}));
    const rec = {buffer,offset:0,slabSize:0,vSlabGen:0,bytes:byteLength,vertexCount:count,members:snap,scratch:packed,frame:currentFrame};
    buffers.set(grp.mapKey,rec);
    return rec;
  }
  // Share only compiled state. Material selectors, explicit vertex layouts,
  // binding inputs, packers and last-used pipeline state stay material-local.
  function acquireShader({vertex,fragment,code}) {
    // Split modules with the same concatenated text need distinct stage boundaries.
    const key = vertex===fragment ? vertex : `${vertex.length}\0${code}`;
    let shader = compiledShaders.get(key);
    if (!shader) {
      const vs = device.createShaderModule({code:vertex}), fs = vertex===fragment ? vs : device.createShaderModule({code:fragment});
      shader = {key,vs,fs,entries:reflectBindings(code),pipelines:new Map(),pendingPipelines:new Map(),refs:0};
      compiledShaders.set(key,shader);
    } else if (!shader.refs) idleShaders.delete(shader);
    shader.refs++;
    return shader;
  }
  function releaseProgram(p) {
    p.disposed = true;
    commands.invalidateResource(p);
    const {shader} = p, active = renderer.info.programs;
    for (const pipe of p.used) {
      if (--pipe._users) continue;
      active.splice(active.indexOf(pipe),1);
      // Bound dormant state variants even for a single dynamically styled shader.
      if (shader.pipelines.size>64) {
        shader.pipelines.delete(pipe._key); commands.invalidateResource(pipe); releasePipeline(commands.cache,pipe);
      }
    }
    if (--shader.refs) return;
    // An idle source remains warm across transient material lifetimes. Live
    // materials never lose their pipeline just because other sources churn.
    idleShaders.add(shader);
    if (idleShaders.size>512) {
      const oldest = idleShaders.values().next().value;
      idleShaders.delete(oldest); compiledShaders.delete(oldest.key);
      for (const pipe of oldest.pipelines.values()) { commands.invalidateResource(pipe); releasePipeline(commands.cache,pipe); }
    }
  }
  function program(m,g) {
    const colored = !!(m.vertexColors && g.attributes.color), dashed = !!m.isLineDashedMaterial;
    const p = programs.get(m), match = shaderFamily(renderer.shaderFamilies,m,p?.match), family = match?.family ?? null;
    if (p && p.version===m.version && p.family===family && p.map===!!m.map && p.colored===colored && p.dashed===dashed &&
        p.vertexEntryPoint===m.vertexEntryPoint && p.fragmentEntryPoint===m.fragmentEntryPoint) {
      p.match = match; return p;
    }
    p?.dispose();
    const source = sourceFor(renderer,m,colored,dashed,family);
    if (m.isDisposed) throw new Error('Cannot upload a disposed resource'); // onBeforeCompile may have released it.
    return track(renderer,programs,m,{...source,match,shader:acquireShader(source),version:m.version,map:!!m.map,colored,dashed,
      vertexEntryPoint:m.vertexEntryPoint,fragmentEntryPoint:m.fragmentEntryPoint,vertexLayouts:new WeakMap(),
      used:new Set(),pipelineCache:{},lastPipeline:null,disposed:false},releaseProgram);
  }
  function pipelineDescriptor(p,m,topology,t,indexed,flip,plan,vertex) {
    const {shader} = p;
    const label = m.userData?.shaderFamily || m.name || p.family?.name || '';
    const {targets,primitive,depthStencil,multisample} = pipelineState(m,topology,t,indexed);
    if (reverse && depthStencil) {
      depthStencil.depthCompare = reversedCompare[depthStencil.depthCompare] ?? depthStencil.depthCompare;
      if (depthStencil.depthBias) depthStencil.depthBias *= -1;
      if (depthStencil.depthBiasSlopeScale) depthStencil.depthBiasSlopeScale *= -1;
    }
    if (flip) primitive.frontFace = 'cw';
    if (t.colors?.length===0) {
      const desc = {label,layout:plan.layout(),vertex:{module:shader.vs,buffers:vertex.buffers,entryPoint:m.vertexEntryPoint},
        primitive,depthStencil,multisample};
      if (/\bdiscard\b/.test(p.fragment)) desc.fragment = {module:shader.fs,targets:[],entryPoint:m.fragmentEntryPoint};
      return desc;
    }
    if (t.colors?.length>1) {
      const state = targets[0];
      p.outputs ??= fragmentOutputs(p.fragment,m.fragmentEntryPoint);
      for (let i=0;i<t.colors.length;i++) {
        const fmt = t.colors[i]?.format ?? t.format;
        targets[i] = p.outputs.has(i) ? (i===0 ? {...state,format:fmt} : {format:fmt,writeMask:state.writeMask}) : {format:fmt,writeMask:0};
      }
    }
    return {label,layout:plan.layout(),vertex:{module:shader.vs,buffers:vertex.buffers,entryPoint:m.vertexEntryPoint},
      fragment:{module:shader.fs,targets,entryPoint:m.fragmentEntryPoint},primitive,depthStencil,multisample};
  }
  function installPipeline(p,key,plan,pipeline) {
    const {shader} = p;
    let stored = shader.pipelines.get(key);
    if (!stored) {
      configurePipeline(pipeline,plan,commands.cache);
      shader.pipelines.set(key,stored = pipeline);
      stored._key = key; stored._users = 0;
    }
    if (!p.disposed) {
      if (!p.used.has(stored)) {
        p.used.add(stored);
        if (++stored._users===1) renderer.info.programs.push(stored);
      }
      p.lastPipeline = stored;
    }
    return stored;
  }
  function pipelineFor(p,key,m,topology,t,indexed,flip,plan,vertex) {
    const {shader} = p;
    let pipeline = shader.pipelines.get(key);
    if (!pipeline) {
      pipeline = device.createRenderPipeline(pipelineDescriptor(p,m,topology,t,indexed,flip,plan,vertex));
    }
    return installPipeline(p,key,plan,pipeline);
  }
  function pendingPipelines() {
    if (!pendingTasks.size) return [];
    const seen = new Set(), out = [];
    for (const label of pendingTasks.values()) {
      if (!seen.has(label)) { seen.add(label); out.push(label); }
    }
    return out;
  }
  function precompileAsync(t,f,settings,scene,camera) {
    const list = collectProgrammableDraws(f);
    if (!list.length) return Promise.resolve();
    const flip = !!camera.flipWinding, jobs = [], drawScratch = {};
    let shaderScratch, builtinScratch;
    function standard({object,material}) {
      const scratch = material.isShaderMaterial ? (shaderScratch ??= uniformScratch()) : (builtinScratch ??= uniformScratch());
      return standardUniforms(object,camera,material,false,settings,scene,scratch);
    }
    const context = {standard,draw:null,values:null,pack:null};
    for (let idx=0;idx<list.length;idx++) {
      const item = list[idx], {object,geometry,group} = item;
      const base = item.material, extras = base?.extraPasses;
      const passes = extras==null || (Array.isArray(extras) && !extras.length) ? null : [base,...extras];
      for (let pi=0,passCount=passes?.length ?? 1;pi<passCount;pi++) {
        const m = passes ? passes[pi] : base;
        if (!m || m.visible===false || m.isDisposed) continue;
        if (!item.reflectionPrepared) object.onBeforeRender?.(settings,scene,camera,geometry,m,group);
        try {
          if (m.visible===false || m.isDisposed) continue;
          const topology = drawTopology(object);
          drawScratch.item = item; drawScratch.object = object; drawScratch.geometry = geometry;
          drawScratch.group = group; drawScratch.material = m; drawScratch.topology = topology;
          drawScratch.start = item.start; drawScratch.count = item.count;
          drawScratch.instanceCount = item.instanceCount; drawScratch.uniforms = item.uniforms;
          drawScratch.indirect = item.indirect;
          const d = (object.isLine || object.isLineLoop) ? lineDraw(drawScratch) : drawScratch;
          const p = program(m,d.geometry), vertex = vertexLayout(d,p);
          const bindings = m.bindings ?? p.family?.bindings, pack = m.packUniforms ?? p.family?.packUniforms;
          let supplied = d.uniforms ? {...m.uniforms,...d.uniforms} : m.uniforms ?? empty;
          if (!m.isShaderMaterial) supplied = supplied===empty ? standard(d) : {...standard(d),...supplied};
          context.draw = d; context.pack = pack;
          const {entries} = p.shader, indexed = !!d.geometry.index;
          if (entries.length || !p.plan) p.plan = bindingPlan(device,entries,supplied,bindings,p.plan,m.isShaderMaterial ? context : null);
          const plan = p.plan;
          const key = pipelineKey(m,d.topology,t,indexed,flip,p.pipelineCache,vertex.key,plan.key);
          const {shader} = p;
          if (shader.pipelines.has(key)) {
            installPipeline(p,key,plan,shader.pipelines.get(key));
            continue;
          }
          const existing = shader.pendingPipelines.get(key);
          if (existing) { jobs.push(existing); continue; }
          if (typeof device.createRenderPipelineAsync!=='function') {
            pipelineFor(p,key,m,d.topology,t,indexed,flip,plan,vertex);
            continue;
          }
          const desc = pipelineDescriptor(p,m,d.topology,t,indexed,flip,plan,vertex);
          const taskKey = `${shader.key}\0${key}`;
          const label = m.userData?.shaderFamily || m.name || p.family?.name || key;
          pendingTasks.set(taskKey,label);
          const promise = device.createRenderPipelineAsync(desc).then(pipe => {
            if (!renderer.isDisposed && compiledShaders.get(shader.key)===shader) installPipeline(p,key,plan,pipe);
          }).finally(() => {
            shader.pendingPipelines.delete(key);
            pendingTasks.delete(taskKey);
          });
          shader.pendingPipelines.set(key,promise);
          jobs.push(promise);
        } finally {
          object.onAfterRender?.(settings,scene,camera,geometry,m,group);
        }
      }
    }
    return jobs.length ? Promise.all(jobs).then(() => {}) : Promise.resolve();
  }
  const canBundle = typeof device.createRenderBundleEncoder==='function';
  const uniformAlign = Math.max(16,device.limits?.minUniformBufferOffsetAlignment ?? 256);
  const BUNDLE_CHUNK_OPAQUE = 64, BUNDLE_CHUNK_TRANSPARENT = 16, MIN_BUNDLE_LEN = 1, MAX_TARGET_SLOTS = 64;
  const screenTargetKey = {}, bundleTargets = new WeakMap(), allBundleSlots = new Set();
  const bundleStats = {hits:0,records:0,misses:0,phaseBMisses:0,bundledDraws:0,directDraws:0,uniformUploadSkips:0};
  const uSlab = createSlab('rt-bundle-uniforms',B.UNIFORM|B.COPY_DST,uniformAlign,512*1024,65536,4,12);
  const iSlab = createSlab('rt-bundle-indirect',B.INDIRECT|B.COPY_DST,64,64*1024,65536,8);
  commands.onBeforeSubmit(() => { vSlab.flush(); uSlab.flush(); iSlab.flush(); });
  function releaseSlot(slot) {
    commands.unlinkBundle(slot);
    if (slot.owner && slot.owner.alt===slot) slot.owner.alt = null;
    if (slot.alt && slot.alt.owner===slot) slot.alt.owner = null;
    slot.alt = null; slot.owner = null; slot.isAlt = false;
    slot.valid = false; slot.streak = 0; slot.gpuBundle = null; slot.records = null; slot.fp = null; slot.staticStats = null;
    const inFlight = commands.inSubmission && slot.submitEpoch===commands.submitEpoch;
    if (slot.uBuf) {
      const off = slot.uOffset, cap = slot.uCapacity, g = slot.uGen;
      slot.uBuf = null; slot.uOffset = 0; slot.uCapacity = 0; slot.uGen = 0;
      if (inFlight) commands.deferRelease(() => uSlab.free(off,cap,g));
      else uSlab.free(off,cap,g);
    }
    if (slot.iBuf) {
      const off = slot.iOffset, cap = slot.iCapacity, g = slot.iGen;
      slot.iBuf = null; slot.iOffset = 0; slot.iCapacity = 0; slot.iGen = 0; slot.indirectWords = 0;
      if (inFlight) commands.deferRelease(() => iSlab.free(off,cap,g));
      else iSlab.free(off,cap,g);
    }
    allBundleSlots.delete(slot);
  }
  function releaseTargetBundles(rt) {
    const arr = bundleTargets.get(rt);
    if (!arr) return;
    for (let i=0;i<arr.length;i++) releaseSlot(arr[i]);
    bundleTargets.delete(rt);
  }
  function ensureSlotUniforms(slot,needed) {
    if (needed<=0) return;
    if (slot.uBuf && slot.uGen===uSlab.gen && slot.uCapacity>=needed) return;
    const cap = Math.ceil(Math.max(needed,slot.uCapacity ? slot.uCapacity*2 : needed)/uniformAlign)*uniformAlign;
    if (slot.uBuf && slot.uGen===uSlab.gen) {
      const off = slot.uOffset, oldCap = slot.uCapacity, g = slot.uGen;
      if (commands.inSubmission && slot.submitEpoch===commands.submitEpoch) commands.deferRelease(() => uSlab.free(off,oldCap,g));
      else uSlab.free(off,oldCap,g);
    }
    const slice = uSlab.alloc(cap);
    slot.uBuf = slice.buffer; slot.uOffset = slice.offset; slot.uCapacity = slice.size; slot.uGen = slice.gen;
  }
  function ensureSlotIndirect(slot,neededBytes) {
    if (neededBytes<=0) return;
    if (slot.iBuf && slot.iGen===iSlab.gen && slot.iCapacity>=neededBytes) return;
    const cap = Math.ceil(Math.max(neededBytes,slot.iCapacity ? slot.iCapacity*2 : neededBytes)/64)*64;
    if (slot.iBuf && slot.iGen===iSlab.gen) {
      const off = slot.iOffset, oldCap = slot.iCapacity, g = slot.iGen;
      if (commands.inSubmission && slot.submitEpoch===commands.submitEpoch) commands.deferRelease(() => iSlab.free(off,oldCap,g));
      else iSlab.free(off,oldCap,g);
    }
    const slice = iSlab.alloc(cap);
    slot.iBuf = slice.buffer; slot.iOffset = slice.offset; slot.iCapacity = slice.size; slot.iGen = slice.gen;
  }
  function getTargetSlots(t) {
    const key = t.rt ?? screenTargetKey;
    let arr = bundleTargets.get(key);
    if (!arr) {
      arr = [];
      bundleTargets.set(key,arr);
      if (t.rt) t.rt.onDispose?.(renderer,() => releaseTargetBundles(t.rt));
    }
    return arr;
  }
  function findBundleSlot(arr,formatKey,first,blockedEpoch) {
    for (let i=0;i<arr.length;i++) {
      const s = arr[i];
      if (!s.isAlt && s.formatKey===formatKey && s.firstObj===first.object &&
          s.firstMat===first.material && s.firstGeo===first.geometry && s.submitEpoch!==blockedEpoch) return s;
    }
    return null;
  }
  function acquireBundleSlot(arr,formatKey,len,first,blockedEpoch,currentFrame) {
    let slot = findBundleSlot(arr,formatKey,first,blockedEpoch);
    if (slot) {
      if (slot.len!==len) {
        commands.unlinkBundle(slot);
        if (slot.alt) {
          const oldAlt = slot.alt;
          slot.alt = null; oldAlt.owner = null;
          const idx = arr.indexOf(oldAlt);
          if (idx>=0) arr.splice(idx,1);
          releaseSlot(oldAlt);
        }
        slot.len = len; slot.valid = false; slot.streak = 0; slot.gpuBundle = null; slot.records = null; slot.fp = null;
      }
      return slot;
    }
    // Only reuse a genuinely stale slot (>60 frames idle) or when at target cap,
    // so shadow/reflection passes running every 2-3 frames are never evicted.
    let stale = -1, oldest = Infinity;
    for (let i=0;i<arr.length;i++) {
      const s = arr[i];
      if (s.submitEpoch!==blockedEpoch && s.lastFrame<oldest && (arr.length>=MAX_TARGET_SLOTS || s.lastFrame<currentFrame-60)) {
        oldest = s.lastFrame; stale = i;
      }
    }
    if (stale>=0) {
      slot = arr[stale];
      commands.unlinkBundle(slot);
      if (slot.owner && slot.owner.alt===slot) slot.owner.alt = null;
      if (slot.alt && slot.alt.owner===slot) {
        commands.unlinkBundle(slot.alt);
        slot.alt.valid = false; slot.alt.owner = null; slot.alt.isAlt = false;
      }
      slot.alt = null; slot.owner = null; slot.isAlt = false;
      slot.formatKey = formatKey; slot.len = len;
      slot.firstObj = first.object; slot.firstMat = first.material; slot.firstGeo = first.geometry;
      slot.valid = false; slot.streak = 0; slot.gpuBundle = null; slot.records = null; slot.fp = null;
      slot.dynamicCounts = false;
      return slot;
    }
    if (arr.length>=MAX_TARGET_SLOTS) return null;
    slot = {formatKey,len,firstObj:first.object,firstMat:first.material,firstGeo:first.geometry,flip:false,
      valid:false,streak:0,isAlt:false,alt:null,owner:null,lastFrame:0,submitEpoch:0,gpuBundle:null,
      uBuf:null,uOffset:0,uCapacity:0,uGen:0,uniformBytes:0,measuredUniformBytes:0,
      iBuf:null,iOffset:0,iCapacity:0,iGen:0,indirectWords:0,dynamicCounts:false,
      staticStats:null,fp:null,records:null,links:[]};
    arr.push(slot);
    allBundleSlots.add(slot);
    return slot;
  }
  function isBundleEligible(item,hasStencil) {
    const o = item.object, m = item.material;
    if (!m || m.visible===false || m.isDisposed) return false;
    if (o.isLine || o.isLineLoop) return false;
    const extras = m.extraPasses;
    if (extras!=null && (!Array.isArray(extras) || extras.length>0)) return false;
    if (hasStencil && m.stencilWrite) return false;
    if (m.packUniforms!=null) return false;
    return true;
  }
  function drawTopology(o) {
    return o.isPoints ? 'point-list' : o.isLineSegments ? 'line-list' : (o.isLine || o.isLineLoop) ? 'line-strip' : 'triangle-list';
  }
  function recordDrawStats(info,item,includeIndirect=true) {
    const o = item.object, count = item.count, n = item.instanceCount;
    info.drawCalls++;
    if (o.isPoints) info.points = (info.points || 0)+count*n;
    else if (o.isLineSegments) info.lines = (info.lines || 0)+Math.floor(count/2)*n;
    else if (o.isLine || o.isLineLoop) info.lines = (info.lines || 0)+(o.isLineLoop ? count : count-1)*n;
    else info.triangles += Math.floor(count/3)*n;
    if (includeIndirect && item.indirect) info.indirectDraws += item.indirect.count;
  }
  function itemHasDynamicCounts(it) {
    if (it.indirect) return false;
    const o = it.object, g = it.geometry;
    return !!(o.isInstancedMesh || g.isInstancedBufferGeometry || g.drawRange.start!==0 || g.drawRange.count!==Infinity);
  }
  function matchFingerprint(list,pos,len,fp,flip,slotFlip,slot) {
    if (!fp || fp.length!==len || flip!==slotFlip) return false;
    let countDiffOnly = false;
    for (let k=0;k<len;k++) {
      const it = list[pos+k], r = fp[k], ind = it.indirect;
      if (it.object!==r.object || it.geometry!==r.geometry || it.material!==r.material ||
          it.material.version!==r.matVersion || it.uniforms!==r.itemUniforms) return false;
      if (ind) {
        if (ind.buffer!==r.indBuf || ind.offset!==r.indOff || ind.count!==r.indCount) return false;
      } else if (r.indBuf) return false;
      if (!ind && r.dynIndWord<0 && !r.isDynamic) {
        if (it.start!==r.start || it.count!==r.count || it.instanceCount!==r.instanceCount) countDiffOnly = true;
      }
    }
    if (countDiffOnly) {
      if (slot) slot.dynamicCounts = true;
      return false;
    }
    return true;
  }
  function captureFingerprint(list,pos,len,dynamicCounts) {
    const fp = new Array(len);
    for (let k=0;k<len;k++) {
      const it = list[pos+k], ind = it.indirect;
      fp[k] = {object:it.object,geometry:it.geometry,material:it.material,matVersion:it.material.version,
        start:it.start,count:it.count,instanceCount:it.instanceCount,itemUniforms:it.uniforms,
        indBuf:ind?.buffer ?? null,indOff:ind?.offset ?? 0,indCount:ind?.count ?? 0,
        dynIndWord:-1,isDynamic:!ind && (dynamicCounts || itemHasDynamicCounts(it))};
    }
    return fp;
  }
  function readSlotVal(c,m,itemUniforms,familyBindings) {
    const b = m.bindings ?? familyBindings;
    let v;
    if (c.srcKind===0) {
      v = b!=null ? b[c.name] : undefined;
      if (!c.hasResWrap && !c.hasValWrap && v===c.raw) return v;
    } else if (c.srcKind===1) {
      v = b!=null ? b[c.binding] : undefined;
    } else if (c.srcKind===2) {
      if (b!=null && (b[c.name]!==undefined || b[c.binding]!==undefined)) v = b[c.name] ?? b[c.binding];
      else v = itemUniforms?.[c.name];
    } else if (c.srcKind===3) {
      if (b!=null && (b[c.name]!==undefined || b[c.binding]!==undefined)) v = b[c.name] ?? b[c.binding];
      else v = m.uniforms?.[c.name];
    } else {
      if (b!=null && (b[c.name]!==undefined || b[c.binding]!==undefined)) v = b[c.name] ?? b[c.binding];
      else v = itemUniforms?.[c.name] ?? m.uniforms?.[c.name];
    }
    if (v!=null && typeof v==='object') {
      if (c.hasResWrap && Object.hasOwn(v,'resource')) v = v.resource;
      if (v!=null && typeof v==='object' && (c.hasValWrap || !ArrayBuffer.isView(v)) && 'value' in v) v = v.value;
    }
    if (v?.isRenderTarget) v = v.texture;
    if (c.volume && v==null) v = emptyVolume;
    return v;
  }
  function draw(pass,t,f,settings,scene,camera) {
    const currentFrame = renderer.info.render.frame;
    const bound = [], boundVBs = [], boundVBOffs = [], context = {standard,draw:null,values:null,pack:null};
    let lastPipeline, lastIndexBuffer, lastIndexFormat, lastIndexOffset = -1, shaderScratch, builtinScratch, lastGeo, lastGeoBuffers;
    function buffersFor(g) {
      if (lastGeo===g && lastGeoBuffers.size) return lastGeoBuffers;
      lastGeoBuffers = geometryBuffers(g); lastGeo = g;
      return lastGeoBuffers;
    }
    function standard({object,material}) {
      const scratch = material.isShaderMaterial ? (shaderScratch ??= uniformScratch()) : (builtinScratch ??= uniformScratch());
      return standardUniforms(object,camera,material,false,settings,scene,scratch);
    }
    function packEntry(entry) {
      // The draw argument is scratch; a user packer may keep its own snapshot.
      const {draw:d,pack,values} = context;
      const {material,topology,geometry,start,count} = d;
      return pack(material.uniforms,{...d.item,material,topology,geometry,start,count,camera,scene,renderer:settings,values,entry});
    }
    function encode(d) {
      const {material:m,geometry:g,topology,start,count,instanceCount} = d, p = program(m,g);
      const vertex = vertexLayout(d,p), attrs = vertex.slots;
      const bindings = m.bindings ?? p.family?.bindings, pack = m.packUniforms ?? p.family?.packUniforms;
      let supplied = d.uniforms ? {...m.uniforms,...d.uniforms} : m.uniforms ?? empty;
      if (!m.isShaderMaterial) supplied = supplied===empty ? standard(d) : {...standard(d),...supplied};
      context.draw = d; context.pack = pack;
      const {entries} = p.shader, indexed = !!g.index, flip = camera.flipWinding;
      if (entries.length || !p.plan) p.plan = bindingPlan(device,entries,supplied,bindings,p.plan,m.isShaderMaterial ? context : null);
      const plan = p.plan;
      const values = m.isShaderMaterial && entries.length ? context.values : supplied;
      const key = pipelineKey(m,topology,t,indexed,flip,p.pipelineCache,vertex.key,plan.key);
      const pipeline = p.lastPipeline?._key===key ? p.lastPipeline : pipelineFor(p,key,m,topology,t,indexed,flip,plan,vertex);
      if (pipeline!==lastPipeline) {
        // Only the common layout prefix is safe to carry across pipelines.
        // Auto layouts are pipeline-exclusive, including any unbound holes.
        if (lastPipeline) {
          const prev = lastPipeline._bgls, next = pipeline._bgls;
          let n = 0;
          while (n<bound.length && prev[n] && prev[n]===next[n]) n++;
          bound.length = n;
        }
        pass.setPipeline(pipeline); lastPipeline = pipeline;
      }
      if (m.stencilWrite && t.depthFormat?.includes('stencil')) pass.setStencilReference(m.stencilRef);
      const buffers = vertex.vbGroups.length || g.index ? buffersFor(g) : null;
      for (let i=0;i<vertex.vbGroups.length;i++) {
        const rec = uploadGroup(buffers,vertex.vbGroups[i],currentFrame);
        if (boundVBs[i]!==rec.buffer || boundVBOffs[i]!==rec.offset) {
          if (rec.vSlabGen>0) pass.setVertexBuffer(i,rec.buffer,rec.offset,rec.bytes);
          else pass.setVertexBuffer(i,rec.buffer);
          boundVBs[i] = rec.buffer; boundVBOffs[i] = rec.offset;
        }
      }
      context.values = values;
      if (entries.length) bindResources(device,pipeline,pass,entries,values,bindings,resources,pack && packEntry,plan,bound);
      if (g.index) {
        const a = g.index.array;
        const short = a instanceof Uint16Array && topology!=='line-strip';
        const rec = uploadRec(pack ? buffersFor(g) : buffers,null,g.index,
          short || a instanceof Uint32Array ? a : vertexArray(g.index,3),B.INDEX,currentFrame);
        const indexFormat = short ? 'uint16' : 'uint32';
        if (lastIndexBuffer!==rec.buffer || lastIndexFormat!==indexFormat || lastIndexOffset!==rec.offset) {
          if (rec.vSlabGen>0) pass.setIndexBuffer(rec.buffer,indexFormat,rec.offset,rec.bytes);
          else pass.setIndexBuffer(rec.buffer,indexFormat);
          lastIndexBuffer = rec.buffer; lastIndexFormat = indexFormat; lastIndexOffset = rec.offset;
        }
        if (d.indirect) {
          const {buffer,offset,count:commands} = d.indirect;
          for (let i=0;i<commands;i++) pass.drawIndexedIndirect(buffer,offset+20*i);
          f.info.indirectDraws += commands;
        } else pass.drawIndexed(count,instanceCount,start);
      } else pass.draw(count,instanceCount,start);
    }
    if (!canBundle) {
      try { programmableDraws(f,settings,scene,camera,encode,{}); }
      catch (error) { commands.abandon(); throw error; }
      return;
    }
    const list = collectProgrammableDraws(f);
    if (!list.length) return;
    const drawScratch = {}, pendingBundles = [];
    const hasStencil = !!t.depthFormat?.includes('stencil');
    const regRev = renderer.shaderFamilies._version;
    const flip = !!camera.flipWinding;
    const colorCount = t.colors?.length ?? 1;
    const depthFormat = t.depth ? t.depthFormat : undefined;
    const sampleCount = t.samples ?? 1;
    const formatKey = `${t.formatKey ?? t.format}:${colorCount}:${depthFormat ?? ''}:${sampleCount}:${t.face ?? 0}:${+reverse}`;
    const targetSlots = getTargetSlots(t);
    const blockedEpoch = commands.inSubmission ? commands.submitEpoch : -1;

    function resetPassState() {
      lastPipeline = lastIndexBuffer = lastIndexFormat = null;
      lastIndexOffset = -1;
      bound.length = 0; boundVBs.length = 0; boundVBOffs.length = 0;
    }
    function flushBundles() {
      if (!pendingBundles.length) return;
      pass.executeBundles(pendingBundles);
      pendingBundles.length = 0;
      resetPassState();
    }
    function fillDrawScratch(item,material) {
      drawScratch.item = item; drawScratch.object = item.object; drawScratch.geometry = item.geometry;
      drawScratch.group = item.group; drawScratch.material = material;
      drawScratch.topology = drawTopology(item.object);
      drawScratch.start = item.start; drawScratch.count = item.count;
      drawScratch.instanceCount = item.instanceCount; drawScratch.uniforms = item.uniforms;
      drawScratch.indirect = item.indirect;
      return drawScratch;
    }
    function emitDirectItem(item) {
      const {object,geometry,group,count,instanceCount:n} = item;
      const line = object.isLine || object.isLineLoop;
      const base = item.material, extras = base.extraPasses;
      const passes = extras==null || (Array.isArray(extras) && !extras.length) ? null : [base,...extras];
      for (let i=0,passCount=passes?.length ?? 1;i<passCount;i++) {
        const material = passes ? passes[i] : base;
        if (!material || material.visible===false || material.isDisposed) continue;
        if (!item.reflectionPrepared) object.onBeforeRender?.(settings,scene,camera,geometry,material,group);
        const d = fillDrawScratch(item,material);
        encode(line ? lineDraw(d) : d);
        object.onAfterRender?.(settings,scene,camera,geometry,material,group);
        bundleStats.directDraws++;
        f.info.drawCalls++;
        if (object.isPoints) f.info.points = (f.info.points || 0)+count*n;
        else if (line) f.info.lines = (f.info.lines || 0)+(object.isLineSegments ? Math.floor(count/2) : object.isLineLoop ? count : count-1)*n;
        else f.info.triangles += Math.floor(count/3)*n;
      }
    }
    function replayFallback(records,count,slot,endUniformBytes,listRef,basePos) {
      if (count<=0) return;
      flushBundles();
      if (endUniformBytes>0 && slot.uBuf && slot.uGen===uSlab.gen) {
        uSlab.markDirty(slot.uOffset,slot.uOffset+endUniformBytes);
        slot.submitEpoch = commands.submitEpoch;
      }
      resetPassState();
      for (let j=0;j<count;j++) {
        const r = records[j], curItem = listRef[basePos+j];
        if (r.pipeline!==lastPipeline) { pass.setPipeline(r.pipeline); lastPipeline = r.pipeline; }
        for (let i=0;i<r.vbs.length;i++) {
          const vb = r.vbs[i], vbo = r.vbOffs[i], vbsz = r.vbSizes[i];
          if (boundVBs[i]!==vb || boundVBOffs[i]!==vbo) {
            if (vbsz>0) pass.setVertexBuffer(i,vb,vbo,vbsz);
            else pass.setVertexBuffer(i,vb);
            boundVBs[i] = vb; boundVBOffs[i] = vbo;
          }
        }
        for (let g=0;g<r.groups.length;g++) {
          const bg = r.groups[g];
          if (bg.offsets) pass.setBindGroup(bg.index,bg.group,bg.offsets,0,bg.offsets.length);
          else pass.setBindGroup(bg.index,bg.group);
        }
        if (r.ib) {
          if (lastIndexBuffer!==r.ib || lastIndexFormat!==r.ibFormat || lastIndexOffset!==r.ibOff) {
            if (r.ibSize>0) pass.setIndexBuffer(r.ib,r.ibFormat,r.ibOff,r.ibSize);
            else pass.setIndexBuffer(r.ib,r.ibFormat);
            lastIndexBuffer = r.ib; lastIndexFormat = r.ibFormat; lastIndexOffset = r.ibOff;
          }
          if (r.indBuf) {
            for (let c=0;c<r.indCount;c++) pass.drawIndexedIndirect(r.indBuf,r.indOff+20*c);
          } else pass.drawIndexed(curItem.count,curItem.instanceCount,curItem.start);
        } else pass.draw(curItem.count,curItem.instanceCount,curItem.start);
      }
      resetPassState();
    }
    function stageU32Diff(src,dst,wordOffset,dirty) {
      const n = src.length;
      for (let j=0;j<n;j++) {
        const v = src[j];
        if (dst[wordOffset+j]!==v) {
          dst[wordOffset+j] = v;
          const b0 = wordOffset<<2, b1 = (wordOffset+n)<<2;
          if (b0<dirty.lo) dirty.lo = b0;
          if (b1>dirty.hi) dirty.hi = b1;
          for (j++;j<n;j++) dst[wordOffset+j] = src[j];
          return;
        }
      }
    }
    function stageBytesDiff(src,dst,byteOffset,dirty) {
      const n = src.length;
      for (let j=0;j<n;j++) {
        const v = src[j];
        if (dst[byteOffset+j]!==v) {
          dst[byteOffset+j] = v;
          const b1 = byteOffset+n;
          if (byteOffset<dirty.lo) dirty.lo = byteOffset;
          if (b1>dirty.hi) dirty.hi = b1;
          for (j++;j<n;j++) dst[byteOffset+j] = src[j];
          return;
        }
      }
    }
    function validateAndStage(rec,item,staging,stagingU32,uDirty) {
      const m = item.material, g = item.geometry, o = item.object;
      if (m.visible===false || m.isDisposed || m.version!==rec.matVersion ||
          rec.program.disposed || regRev!==rec.regRev) return false;
      if (m.stateVersion<0 || m.stateVersion!==rec.stateVersion) {
        if (m.side!==rec.side || m.transparent!==rec.transparent || m.colorWrite!==rec.colorWrite ||
            m.blending!==rec.blending || m.depthWrite!==rec.depthWrite || m.depthTest!==rec.depthTest ||
            m.depthFunc!==rec.depthFunc || m.polygonOffset!==rec.polygonOffset ||
            (hasStencil && m.stencilWrite) || m.wgsl!==rec.wgsl || !!m.map!==rec.hasMap ||
            m.vertexEntryPoint!==rec.vEntry || m.fragmentEntryPoint!==rec.fEntry ||
            m.userData?.shaderFamily!==rec.familyTag) return false;
        if (rec.polygonOffset && (m.polygonOffsetUnits!==rec.poUnits || m.polygonOffsetFactor!==rec.poFactor)) return false;
        if (rec.blending===5 && (m.blendSrc!==rec.bSrc || m.blendDst!==rec.bDst || m.blendEquation!==rec.bEq ||
            m.blendSrcAlpha!==rec.bSrcA || m.blendDstAlpha!==rec.bDstA || m.blendEquationAlpha!==rec.bEqA)) return false;
      }
      // Validate vertex layout & attributes, updating dirty dynamic streams in place.
      const gAttrs = g.attributes;
      if (gAttrs!==rec.geoAttrs || g.index!==rec.indexAttr) return false;
      const sameGeoVer = g.version===rec.geoVersion;
      if (rec.explicitLayout) {
        const specs = m.vertexLayout ?? rec.familyVertexLayout;
        if (specs!==rec.rawSpecs) return false;
        if (!rec.frozenSpecs) {
          const vSlots = rec.vertexSlots;
          if (specs.length!==vSlots.length) return false;
          for (let i=0;i<vSlots.length;i++) {
            const desc = specs[i], sl = vSlots[i];
            if (desc.name!==sl.name || (desc.location ?? desc.shaderLocation ?? i)!==sl.location ||
                desc.format!==sl.explicitFormat || desc.stepMode!==sl.explicitStep ||
                desc.arrayStride!==sl.explicitStride || (desc.offset ?? 0)!==sl.offset) return false;
          }
        }
      }
      if (rec.allStaticGeo && sameGeoVer && rec.staticGeoRev===BufferAttribute._staticRev) {
        const sbr = rec.staticBufRecs;
        for (let i=0;i<sbr.length;i++) if (sbr[i].frame!==currentFrame) sbr[i].frame = currentFrame;
      } else {
        const vGen = vSlab.gen;
        const vbS = rec.vbSingle;
        if (vbS) {
          for (let i=0;i<vbS.length;i++) {
            const vc = vbS[i];
            const attr = vc.objectAttr ? o[vc.name] : (sameGeoVer ? vc.attr : gAttrs[vc.name]);
            if (attr!==vc.attr || attr.array!==vc.src || attr.itemSize!==vc.itemSize ||
                attr.normalized!==vc.normalized || !!attr.isInstancedBufferAttribute!==vc.instanced ||
                attr.meshPerAttribute!==vc.repeat) return false;
            const br = vc.bufRec;
            if (vc.mode===0 && br.version===attr.version && br.array===vc.src &&
                (!br.vSlabGen || br.vSlabGen===vGen)) {
              if (br.frame!==currentFrame) br.frame = currentFrame;
            } else {
              const arr = vc.mode ? vertexArray(attr,vc.mode) : attr.array;
              const nr = uploadRec(vc.geoBuffers,vc.mapKey,attr,arr,B.VERTEX,currentFrame);
              if (nr.buffer!==vc.buffer || nr.offset!==vc.offset) return false;
              vc.bufRec = nr;
            }
          }
        }
        const vbI = rec.vbInterleaved;
        if (vbI) {
          for (let i=0;i<vbI.length;i++) {
            const vc = vbI[i];
            if (!sameGeoVer) {
              for (let j=0;j<vc.members.length;j++) {
                const mem = vc.members[j], attr = gAttrs[mem.name];
                if (attr!==mem.attr || attr.data!==vc.source || attr.offset!==mem.offset || attr.itemSize!==mem.itemSize) return false;
              }
            }
            if (vc.source.array!==vc.src || vc.source.stride!==vc.stride) return false;
            const br = vc.bufRec;
            if (br.version===vc.source.version && br.array===vc.src && (!br.vSlabGen || br.vSlabGen===vGen)) {
              if (br.frame!==currentFrame) br.frame = currentFrame;
            } else {
              const nr = uploadRec(vc.geoBuffers,vc.mapKey,vc.source,vc.source.array,B.VERTEX,currentFrame);
              if (nr.buffer!==vc.buffer || nr.offset!==vc.offset) return false;
              vc.bufRec = nr;
            }
          }
        }
        const vbP = rec.vbPacked;
        if (vbP) {
          for (let i=0;i<vbP.length;i++) {
            const vc = vbP[i];
            if (sameGeoVer) {
              for (let j=0;j<vc.members.length;j++) {
                const mem = vc.members[j], attr = mem.attr;
                if (attr.array!==mem.src || attr.version!==mem.version ||
                    attr.usage===35048 || (attr.updateRanges && attr.updateRanges.length)) return false;
              }
            } else {
              for (let j=0;j<vc.members.length;j++) {
                const mem = vc.members[j], attr = gAttrs[mem.name];
                if (attr!==mem.attr || attr.array!==mem.src || attr.version!==mem.version ||
                    attr.usage===35048 || (attr.updateRanges && attr.updateRanges.length)) return false;
              }
            }
            if (vc.bufRec.frame!==currentFrame) vc.bufRec.frame = currentFrame;
          }
        }
        const ibc = rec.ibCheck;
        if (ibc) {
          const idx = g.index;
          if (idx.array!==ibc.src) return false;
          const br = ibc.bufRec;
          if (!ibc.converted && br.version===idx.version && br.array===ibc.src &&
              (!br.vSlabGen || br.vSlabGen===vGen)) {
            if (br.frame!==currentFrame) br.frame = currentFrame;
          } else {
            const arr = ibc.converted ? vertexArray(idx,3) : idx.array;
            const nr = uploadRec(ibc.geoBuffers,null,idx,arr,B.INDEX,currentFrame);
            if (nr.buffer!==ibc.buffer || nr.offset!==ibc.offset) return false;
            ibc.bufRec = nr;
          }
        }
        if (rec.allStaticGeo && sameGeoVer) {
          let stillStatic = true;
          if (vbS) for (let i=0;i<vbS.length;i++) {
            const vc = vbS[i];
            if (vc.attr._isDynamic || vc.attr.usage===35048 || vc.bufRec.vSlabGen>0) { stillStatic = false; break; }
          }
          if (stillStatic && vbI) for (let i=0;i<vbI.length;i++) {
            const vc = vbI[i];
            if (vc.source._isDynamic || vc.source.usage===35048 || vc.bufRec.vSlabGen>0) { stillStatic = false; break; }
          }
          if (stillStatic && vbP) for (let i=0;i<vbP.length;i++) {
            const vc = vbP[i];
            if (vc.bufRec.vSlabGen>0) { stillStatic = false; break; }
            for (let j=0;j<vc.members.length;j++) {
              const ma = vc.members[j].attr;
              if (ma._isDynamic || ma.usage===35048 || (ma.updateRanges && ma.updateRanges.length)) { stillStatic = false; break; }
            }
            if (!stillStatic) break;
          }
          if (stillStatic && ibc && (g.index._isDynamic || g.index.usage===35048 || ibc.bufRec.vSlabGen>0)) stillStatic = false;
          if (stillStatic) rec.staticGeoRev = BufferAttribute._staticRev;
          else rec.allStaticGeo = false;
        }
      }
      // Monomorphic binding checks & direct uniform staging.
      // When bindingRevision matches, skip all string-keyed b[c.name] lookups and
      // validate each unique Texture/Sampler object once via deduplicated arrays.
      const b = m.bindings ?? rec.familyBindings;
      if (m.bindingRevision>=0 && m.bindingRevision===rec.bindingRevision && b===rec.bindingsObj) {
        const unis = rec.fastUniforms;
        if (unis) {
          for (let i=0;i<unis.length;i++) {
            const c = unis[i], v = c.raw;
            if (v.byteLength===c.bytes && v.byteOffset===c.byteOffset && c.u32) {
              stageU32Diff(c.u32,stagingU32,c.wordOffset,uDirty);
            } else return false;
          }
        }
        const texs = rec.fastTexsRev;
        if (texs) {
          if (rec.staticTexRev===Texture._staticTexRev) {
            if (targets.staticBundleFrame!==currentFrame) targets.staticBundleFrame = currentFrame;
            const dTexs = rec.dynTexsRev;
            if (dTexs) {
              for (let i=0;i<dTexs.length;i++) {
                const c = dTexs[i], v = c.raw;
                if (!c.isRT) {
                  const ir = c.imgRec;
                  if (ir.view===c.view && ir.version===v.version && ir.image===v.image && (!v.layerUpdates || !v.layerUpdates.size) && !v.isDisposed) {
                    if (ir.frame!==currentFrame) ir.frame = currentFrame;
                  } else if (targets.image(v)!==c.view) return false;
                } else if (v.isDisposed || c.imgRec.view!==c.view) return false;
              }
            }
          } else {
            let needDynRebuild = false;
            for (let i=0;i<texs.length;i++) {
              const c = texs[i], v = c.raw;
              if (!c.isRT) {
                const ir = c.imgRec;
                if (ir.view===c.view && ir.version===v.version && ir.image===v.image && (!v.layerUpdates || !v.layerUpdates.size) && !v.isDisposed) {
                  if (ir.frame!==currentFrame) ir.frame = currentFrame;
                } else if (targets.image(v)!==c.view) return false;
                if (v._isDynamicTex) needDynRebuild = true;
              } else if (v.isDisposed || c.imgRec.view!==c.view) return false;
            }
            if (needDynRebuild) {
              let dyn = null;
              for (let i=0;i<texs.length;i++) {
                const c = texs[i];
                if (c.isRT || c.raw._isDynamicTex || c.raw._samplerVersion===undefined) (dyn ??= []).push(c);
              }
              rec.dynTexsRev = dyn;
            }
            rec.staticTexRev = Texture._staticTexRev;
          }
        }
        const samps = rec.fastSampsRev;
        if (samps && (!rec.allSampsTracked || rec.anySamplerRev!==Texture._anySamplerVersion)) {
          for (let i=0;i<samps.length;i++) {
            const c = samps[i], v = c.raw;
            if (c.sVer>=0) {
              if (v._samplerVersion!==c.sVer) return false;
            } else if (v.wrapS!==c.ws || v.wrapT!==c.wt || v.wrapR!==c.wr ||
                v.minFilter!==c.minF || v.magFilter!==c.magF || v.anisotropy!==c.aniso ||
                (c.isRT && v.generateMipmaps!==c.genMips)) return false;
          }
          if (rec.allSampsTracked) rec.anySamplerRev = Texture._anySamplerVersion;
        }
      } else {
        let allRawMatch = m.bindingRevision>=0 && b===rec.bindingsObj;
        const ptrs = rec.fastPtrs;
        if (ptrs) {
          if (!b) return false;
          for (let i=0;i<ptrs.length;i++) {
            const c = ptrs[i];
            if (b[c.name]!==c.raw) return false;
          }
        }
        const unis = rec.fastUniforms;
        if (unis) {
          if (!b) return false;
          for (let i=0;i<unis.length;i++) {
            const c = unis[i], v = b[c.name];
            if (v===c.raw && v.byteLength===c.bytes && v.byteOffset===c.byteOffset && c.u32) {
              stageU32Diff(c.u32,stagingU32,c.wordOffset,uDirty);
            } else if (ArrayBuffer.isView(v) && v.byteLength===c.bytes) {
              allRawMatch = false;
              if (((v.byteOffset|v.byteLength)&3)===0) {
                if (c.lastView!==v || c.lastByteOff!==v.byteOffset) {
                  c.lastView = v; c.lastByteOff = v.byteOffset;
                  c.lastU32 = new Uint32Array(v.buffer,v.byteOffset,c.bytes>>>2);
                }
                stageU32Diff(c.lastU32,stagingU32,c.wordOffset,uDirty);
              } else stageBytesDiff(new Uint8Array(v.buffer,v.byteOffset,c.bytes),staging,c.wordOffset<<2,uDirty);
            } else return false;
          }
        }
        const texs = rec.fastTexs;
        if (texs) {
          if (!b) return false;
          for (let i=0;i<texs.length;i++) {
            const c = texs[i], v = b[c.name];
            if (v!==c.raw) return false;
            if (!c.isRT) {
              const ir = c.imgRec;
              if (ir.view===c.view && ir.version===v.version && ir.image===v.image && (!v.layerUpdates || !v.layerUpdates.size) && !v.isDisposed) {
                if (ir.frame!==currentFrame) ir.frame = currentFrame;
              } else if (targets.image(v)!==c.view) return false;
            } else if (v.isDisposed || c.imgRec.view!==c.view) return false;
          }
        }
        const samps = rec.fastSamps;
        if (samps) {
          if (!b) return false;
          for (let i=0;i<samps.length;i++) {
            const c = samps[i];
            let v = b[c.name];
            if (c.srcName!==null) {
              if (v!=null) return false;
              v = b[c.srcName];
            }
            if (v!==c.raw) return false;
            if (c.sVer>=0) {
              if (v._samplerVersion!==c.sVer) return false;
            } else if (v.wrapS!==c.ws || v.wrapT!==c.wt || v.wrapR!==c.wr ||
                v.minFilter!==c.minF || v.magFilter!==c.magF || v.anisotropy!==c.aniso ||
                (c.isRT && v.generateMipmaps!==c.genMips)) return false;
          }
        }
        // Re-lock bindingRevision after confirming all references returned to the
        // recorded values (e.g. after an offscreen mirror/shadow pass toggled P).
        if (allRawMatch) rec.bindingRevision = m.bindingRevision;
      }
      const checks = rec.otherChecks;
      if (checks) {
        const itemUniforms = item.uniforms, familyBindings = rec.familyBindings;
        let stdVals = null;
        for (let i=0;i<checks.length;i++) {
          const c = checks[i];
          const v = readSlotVal(c,m,itemUniforms,familyBindings);
          if (c.kind===0) {
            if (v!==c.raw) return false;
            if (c.bufCheck && (v.buffer!==c.buf || (v.offset ?? 0)!==c.bufOff || v.size!==c.bufSize)) return false;
          } else if (c.kind===1) {
            if (v===c.raw && v.byteLength===c.bytes && v.byteOffset===c.byteOffset && c.u32) {
              stageU32Diff(c.u32,stagingU32,c.wordOffset,uDirty);
            } else if (ArrayBuffer.isView(v) && v.byteLength===c.bytes) {
              if (((v.byteOffset|v.byteLength)&3)===0) stageU32Diff(new Uint32Array(v.buffer,v.byteOffset,c.bytes>>>2),stagingU32,c.wordOffset,uDirty);
              else stageBytesDiff(new Uint8Array(v.buffer,v.byteOffset,c.bytes),staging,c.wordOffset<<2,uDirty);
            } else return false;
          } else if (c.kind===2) {
            if (v!==c.raw) return false;
            if (targets.image(v)!==c.view) return false;
          } else if (c.kind===3) {
            const sv = c.inherited ? readSlotVal(c.inherited,m,itemUniforms,familyBindings) : v;
            if (c.inherited && v!=null) return false;
            if (sv!==c.raw) return false;
            if (c.isTex) {
              if (sv.wrapS!==c.ws || sv.wrapT!==c.wt || sv.wrapR!==c.wr ||
                  sv.minFilter!==c.minF || sv.magFilter!==c.magF || sv.anisotropy!==c.aniso ||
                  (sv.isRenderTargetTexture && sv.generateMipmaps!==c.genMips)) return false;
            } else if (c.isDesc) {
              if (targets.sampler(sv,c.sType,c.nonFilt)!==c.samp) return false;
            }
          } else {
            let vals;
            if (c.isBuiltin || c.needsStandard) {
              stdVals ??= standard(fillDrawScratch(item,m));
              const u = itemUniforms ? {...m.uniforms,...itemUniforms} : m.uniforms ?? empty;
              vals = u===empty ? stdVals : {...stdVals,...u};
            } else vals = itemUniforms ? {...m.uniforms,...itemUniforms} : m.uniforms ?? empty;
            let packed = c.entry.pack(vals,v,true);
            if (!ArrayBuffer.isView(packed)) packed = Float32Array.from(packed);
            if (packed.byteLength!==c.bytes) return false;
            if (((packed.byteOffset|packed.byteLength)&3)===0) {
              if (c.lastView!==packed || c.lastByteOff!==packed.byteOffset) {
                c.lastView = packed; c.lastByteOff = packed.byteOffset;
                c.lastU32 = new Uint32Array(packed.buffer,packed.byteOffset,c.bytes>>>2);
              }
              stageU32Diff(c.lastU32,stagingU32,c.wordOffset,uDirty);
            } else stageBytesDiff(new Uint8Array(packed.buffer,packed.byteOffset,c.bytes),staging,c.wordOffset<<2,uDirty);
          }
        }
      }
      return true;
    }
    function recordBundleChunk(slot,pos,len,skipFirstBeforeHook = false) {
      ensureSlotUniforms(slot,slot.measuredUniformBytes);
      let hasDynamic = false;
      for (let k=0;k<len;k++) {
        const it = list[pos+k];
        if (!it.indirect && (slot.dynamicCounts || itemHasDynamicCounts(it))) { hasDynamic = true; break; }
      }
      if (hasDynamic) ensureSlotIndirect(slot,len*20);
      commands.unlinkBundle(slot);
      if (slot.uBuf) commands.linkBundle(slot.uBuf,slot);
      if (hasDynamic && slot.iBuf) commands.linkBundle(slot.iBuf,slot);
      const uBytes = uSlab.bytes, uU32 = uSlab.u32, iU32 = iSlab.u32;
      const colorFormats = t.colors ? t.colors.map(c => c?.format ?? t.format) : (t.format ? [t.format] : []);
      const bundleEncoder = device.createRenderBundleEncoder({colorFormats,depthStencilFormat:depthFormat,sampleCount});
      const canIndirectIndexed = typeof bundleEncoder.drawIndexedIndirect==='function';
      const canIndirectNonIndexed = typeof bundleEncoder.drawIndirect==='function';
      const recBound = [], recBoundVBs = [], recBoundVBOffs = [], curGroups = [], records = new Array(len);
      let recLastPipeline = null, recLastIB = null, recLastIBFormat = null, recLastIBOff = -1;
      let bundleCursor = 0, indirectWordCursor = 0, uniformOverflow = false, overflowNeeded = 0, hasExternalIndirect = false;
      let curUniformMap = null, curImageMap = null, curSamplerMap = null;
      const recPass = {
        setPipeline(pipe) {
          bundleEncoder.setPipeline(pipe);
          if (recLastPipeline && recLastPipeline!==pipe) {
            const prev = recLastPipeline._bgls, next = pipe._bgls;
            let n = 0;
            while (n<curGroups.length && prev[n] && prev[n]===next[n]) n++;
            curGroups.length = n;
          }
          recLastPipeline = pipe;
        },
        setVertexBuffer(i,buf,off,sz) {
          if (sz>0) bundleEncoder.setVertexBuffer(i,buf,off,sz);
          else bundleEncoder.setVertexBuffer(i,buf);
          recBoundVBs[i] = buf; recBoundVBOffs[i] = off || 0;
        },
        setIndexBuffer(buf,fmt,off,sz) {
          if (sz>0) bundleEncoder.setIndexBuffer(buf,fmt,off,sz);
          else bundleEncoder.setIndexBuffer(buf,fmt);
          recLastIB = buf; recLastIBFormat = fmt; recLastIBOff = off || 0;
        },
        setBindGroup(i,group,offsets,offStart,offLen) {
          if (offLen) {
            bundleEncoder.setBindGroup(i,group,offsets,offStart,offLen);
            curGroups[i] = {index:i,group,offsets:offsets.slice(offStart,offStart+offLen)};
          } else {
            bundleEncoder.setBindGroup(i,group);
            curGroups[i] = {index:i,group,offsets:null};
          }
        },
        draw(vc,ic,fv) { bundleEncoder.draw(vc,ic,fv); },
        drawIndirect(buf,off) { bundleEncoder.drawIndirect(buf,off); },
        drawIndexed(ic,inst,fi) { bundleEncoder.drawIndexed(ic,inst,fi); },
        drawIndexedIndirect(buf,off) { bundleEncoder.drawIndexedIndirect(buf,off); },
      };
      const bundleResources = {
        cache:commands.cache, views:commands.views,
        image(tex) {
          const view = targets.image(tex);
          curImageMap.set(tex,view);
          commands.linkBundle(view,slot);
          return view;
        },
        sampler(val,type,nonFilt) {
          const samp = targets.sampler(val,type,nonFilt);
          curSamplerMap.set(val ?? (nonFilt ? type+'!' : type),samp);
          commands.linkBundle(samp,slot);
          return samp;
        },
        uniform(data,range,entry) {
          const bytes = data.byteLength, size = Math.ceil(bytes/16)*16;
          const offset = Math.ceil(bundleCursor/uniformAlign)*uniformAlign;
          if (!slot.uBuf || slot.uGen!==uSlab.gen || offset+size>slot.uCapacity) {
            uniformOverflow = true;
            overflowNeeded = Math.max(overflowNeeded,offset+size);
            // Supply a valid temporary range so bindResources doesn't throw before we abort cleanly.
            commands.uniform(data,range);
            return;
          }
          const absOff = slot.uOffset + offset;
          if (((data.byteOffset|bytes)&3)===0) {
            uU32.set(new Uint32Array(data.buffer,data.byteOffset,bytes>>>2),absOff>>>2);
          } else uBytes.set(new Uint8Array(data.buffer,data.byteOffset,bytes),absOff);
          if (bytes<size) uBytes.fill(0,absOff+bytes,absOff+size);
          bundleCursor = offset+size;
          range.buffer = slot.uBuf; range.offset = absOff; range.size = size;
          curUniformMap.set(entry,{data,wordOffset:absOff>>>2,bytes,size});
        },
      };
      const abortAt = k => {
        commands.unlinkBundle(slot);
        slot.valid = false; slot.streak = 0;
        if (uniformOverflow) slot.measuredUniformBytes = Math.max(slot.measuredUniformBytes,overflowNeeded);
        try { bundleEncoder.finish(); } catch {}
        replayFallback(records,k,slot,bundleCursor,list,pos);
        const itemK = list[pos+k];
        const dK = fillDrawScratch(itemK,itemK.material);
        encode(dK);
        itemK.object.onAfterRender?.(settings,scene,camera,itemK.geometry,itemK.material,itemK.group);
        bundleStats.directDraws++;
        recordDrawStats(f.info,itemK,false);
        for (let r=k+1;r<len;r++) emitDirectItem(list[pos+r]);
      };
      for (let k=0;k<len;k++) {
        const item = list[pos+k], o = item.object, g = item.geometry, m = item.material;
        if (!item.reflectionPrepared && !(skipFirstBeforeHook && k===0)) o.onBeforeRender?.(settings,scene,camera,g,m,item.group);
        const d = fillDrawScratch(item,m);
        const p = program(m,g);
        const bindings = m.bindings ?? p.family?.bindings, pack = m.packUniforms ?? p.family?.packUniforms;
        if (pack || Array.isArray(bindings) || (hasStencil && m.stencilWrite) ||
            typeof m.vertexLayout==='function' || typeof p.family?.vertexLayout==='function') {
          return abortAt(k);
        }
        const vertex = vertexLayout(d,p), attrs = vertex.slots;
        if (vertex.slots.some(sl => sl.fallback)) return abortAt(k);
        let supplied = d.uniforms ? {...m.uniforms,...d.uniforms} : m.uniforms ?? empty;
        let usedStandard = false;
        const stdHook = drawObj => { usedStandard = true; return standard(drawObj); };
        if (!m.isShaderMaterial) supplied = supplied===empty ? stdHook(d) : {...stdHook(d),...supplied};
        const recCtx = {standard:stdHook,draw:d,values:null,pack:null};
        const {entries} = p.shader, indexed = !!g.index;
        if (entries.length || !p.plan) p.plan = bindingPlan(device,entries,supplied,bindings,p.plan,m.isShaderMaterial ? recCtx : null);
        const plan = p.plan;
        const values = m.isShaderMaterial && entries.length ? recCtx.values : supplied;
        // Snapshot plan inputs before bindResources clears them, and check for string aliases.
        const ordered = plan.reflection.ordered;
        let hasStringAlias = false;
        const snapInputs = new Array(entries.length);
        for (let j=0;j<ordered.length;j++) {
          const sl = ordered[j], idx = sl.index;
          snapInputs[idx] = plan.inputs[idx];
          const rawB = bindings!=null ? (bindings[sl.entry.name] ?? bindings[sl.entry.binding]) : undefined;
          const rawU = rawB===undefined ? (d.uniforms?.[sl.entry.name] ?? m.uniforms?.[sl.entry.name]) : rawB;
          if (typeof unwrap(rawU)==='string') { hasStringAlias = true; break; }
        }
        if (hasStringAlias) return abortAt(k);
        const key = pipelineKey(m,d.topology,t,indexed,flip,p.pipelineCache,vertex.key,plan.key);
        const pipeline = p.lastPipeline?._key===key ? p.lastPipeline : pipelineFor(p,key,m,d.topology,t,indexed,flip,plan,vertex);
        if (pipeline!==recLastPipeline) {
          if (recLastPipeline) {
            const prev = recLastPipeline._bgls, next = pipeline._bgls;
            let n = 0;
            while (n<recBound.length && prev[n] && prev[n]===next[n]) n++;
            recBound.length = n;
          }
          recPass.setPipeline(pipeline);
        }
        commands.linkBundle(pipeline,slot);
        commands.linkBundle(p,slot);
        const vbGroups = vertex.vbGroups;
        const buffers = vbGroups.length || indexed ? buffersFor(g) : null;
        let vbSingle = null, vbInterleaved = null, vbPacked = null;
        let allStaticGeo = true;
        const staticBufRecs = [];
        const vbs = new Array(vbGroups.length);
        const vbOffs = new Array(vbGroups.length), vbSizes = new Array(vbGroups.length);
        for (let i=0;i<vbGroups.length;i++) {
          const grp = vbGroups[i];
          const rec = uploadGroup(buffers,grp,currentFrame);
          const buffer = rec.buffer, off = rec.offset, sz = rec.vSlabGen>0 ? rec.bytes : 0;
          if (recBoundVBs[i]!==buffer || recBoundVBOffs[i]!==off) recPass.setVertexBuffer(i,buffer,off,sz);
          vbs[i] = buffer; vbOffs[i] = off; vbSizes[i] = sz;
          commands.linkBundle(buffer,slot);
          if (rec.vSlabGen>0) allStaticGeo = false;
          else staticBufRecs.push(rec);
          if (grp.kind==='single') {
            const sl = grp.sl, {name,attr} = sl;
            if (sl.objectAttribute || attr._isDynamic || attr.usage===35048 || sl.mode!==0) allStaticGeo = false;
            (vbSingle ??= []).push({name,mapKey:grp.mapKey,objectAttr:sl.objectAttribute,attr,src:attr.array,
              bytes:attr.array.byteLength,itemSize:attr.itemSize,normalized:attr.normalized,
              instanced:!!attr.isInstancedBufferAttribute,repeat:attr.meshPerAttribute,mode:sl.mode,
              geoBuffers:buffers,bufRec:rec,buffer,offset:off});
          } else if (grp.kind==='interleaved') {
            if (grp.source._isDynamic || grp.source.usage===35048) allStaticGeo = false;
            (vbInterleaved ??= []).push({mapKey:grp.mapKey,source:grp.source,src:grp.source.array,
              bytes:grp.source.array.byteLength,stride:grp.source.stride,
              members:grp.members.map(mem => ({name:mem.name,attr:mem.attr,offset:mem.interleavedOffset,itemSize:mem.itemSize})),
              geoBuffers:buffers,bufRec:rec,buffer,offset:off});
          } else {
            for (let mi=0;mi<grp.members.length;mi++) {
              const ma = grp.members[mi].attr;
              if (ma._isDynamic || ma.usage===35048 || (ma.updateRanges && ma.updateRanges.length)) allStaticGeo = false;
            }
            (vbPacked ??= []).push({mapKey:grp.mapKey,
              members:grp.members.map(mem => ({name:mem.name,attr:mem.attr,src:mem.attr.array,version:mem.attr.version})),
              geoBuffers:buffers,bufRec:rec,buffer,offset:off});
          }
        }
        curUniformMap = new Map(); curImageMap = new Map(); curSamplerMap = new Map();
        const prevCursor = bundleCursor;
        if (entries.length) bindResources(device,pipeline,recPass,entries,values,bindings,bundleResources,null,plan,recBound);
        if (uniformOverflow) {
          bundleCursor = prevCursor;
          return abortAt(k);
        }
        let ibCheck = null, ib = null, ibFormat = null, ibOff = 0, ibSize = 0, dynIndWord = -1;
        const useDynInd = !d.indirect && slot.iBuf && slot.iGen===iSlab.gen && (slot.dynamicCounts || itemHasDynamicCounts(item));
        const iBaseWord = slot.iOffset >>> 2;
        if (indexed) {
          const a = g.index.array;
          const short = a instanceof Uint16Array && d.topology!=='line-strip';
          const converted = !(short || a instanceof Uint32Array);
          const rec = uploadRec(buffers,null,g.index,converted ? vertexArray(g.index,3) : a,B.INDEX,currentFrame);
          const buffer = rec.buffer, off = rec.offset, sz = rec.vSlabGen>0 ? rec.bytes : 0;
          const indexFormat = short ? 'uint16' : 'uint32';
          if (recLastIB!==buffer || recLastIBFormat!==indexFormat || recLastIBOff!==off) recPass.setIndexBuffer(buffer,indexFormat,off,sz);
          ib = buffer; ibFormat = indexFormat; ibOff = off; ibSize = sz;
          commands.linkBundle(buffer,slot);
          if (rec.vSlabGen>0 || converted || g.index._isDynamic || g.index.usage===35048) allStaticGeo = false;
          else staticBufRecs.push(rec);
          ibCheck = {src:a,bytes:a.byteLength,converted,geoBuffers:buffers,bufRec:rec,buffer,offset:off};
          if (d.indirect) {
            hasExternalIndirect = true;
            commands.linkBundle(d.indirect.buffer,slot);
            for (let c=0;c<d.indirect.count;c++) recPass.drawIndexedIndirect(d.indirect.buffer,d.indirect.offset+20*c);
          } else if (useDynInd && canIndirectIndexed && (indirectWordCursor+5)*4<=slot.iCapacity) {
            dynIndWord = iBaseWord + indirectWordCursor;
            iU32[dynIndWord] = d.count; iU32[dynIndWord+1] = d.instanceCount; iU32[dynIndWord+2] = d.start;
            iU32[dynIndWord+3] = 0; iU32[dynIndWord+4] = 0;
            indirectWordCursor += 5;
            recPass.drawIndexedIndirect(slot.iBuf,dynIndWord<<2);
          } else recPass.drawIndexed(d.count,d.instanceCount,d.start);
        } else if (useDynInd && canIndirectNonIndexed && (indirectWordCursor+4)*4<=slot.iCapacity) {
          dynIndWord = iBaseWord + indirectWordCursor;
          iU32[dynIndWord] = d.count; iU32[dynIndWord+1] = d.instanceCount; iU32[dynIndWord+2] = d.start; iU32[dynIndWord+3] = 0;
          indirectWordCursor += 4;
          recPass.drawIndirect(slot.iBuf,dynIndWord<<2);
        } else recPass.draw(d.count,d.instanceCount,d.start);
        // Build monomorphic binding check arrays for fast replay validation & uniform staging.
        const byIndex = new Array(entries.length);
        let fastPtrs = null, fastUniforms = null, fastTexs = null, fastSamps = null, otherChecks = null, deferredSamplers = null;
        for (let j=0;j<ordered.length;j++) {
          const sl = ordered[j], e = sl.entry, inp = snapInputs[sl.index];
          let srcKind = 4, rawObj;
          if (bindings!=null) {
            if (bindings[e.name]!==undefined) { srcKind = 0; rawObj = bindings[e.name]; }
            else if (bindings[e.binding]!==undefined) { srcKind = 1; rawObj = bindings[e.binding]; }
          }
          if (srcKind===4) {
            if (d.uniforms && e.name in d.uniforms) { srcKind = 2; rawObj = d.uniforms[e.name]; }
            else if (m.uniforms && e.name in m.uniforms) { srcKind = 3; rawObj = m.uniforms[e.name]; }
          }
          const hasResWrap = !!(rawObj && typeof rawObj==='object' && Object.hasOwn(rawObj,'resource'));
          const unwrappedRes = hasResWrap ? rawObj.resource : rawObj;
          const hasValWrap = !!(unwrappedRes && typeof unwrappedRes==='object' && !ArrayBuffer.isView(unwrappedRes) && 'value' in unwrappedRes);
          const isDirectBinding = srcKind===0 && !hasResWrap && !hasValWrap && !unwrappedRes?.isRenderTarget;
          let check = null;
          if (sl.uniform) {
            const uRec = curUniformMap.get(e);
            if (!uRec) {
              const buf = inp.buffer ?? inp;
              commands.linkBundle(buf,slot);
              if (isDirectBinding && (buf===inp || Object.isFrozen(inp))) {
                (fastPtrs ??= []).push({name:e.name,raw:inp});
              } else {
                check = {kind:0,srcKind,name:e.name,binding:e.binding,hasResWrap,hasValWrap,volume:false,raw:inp,
                  bufCheck:buf!==inp,buf,bufOff:inp.offset ?? 0,bufSize:inp.size};
                (otherChecks ??= []).push(check);
              }
            } else if (uRec.data===inp && ArrayBuffer.isView(inp) && srcKind<=3) {
              const u32 = ((inp.byteOffset|inp.byteLength)&3)===0 ? new Uint32Array(inp.buffer,inp.byteOffset,inp.byteLength>>>2) : null;
              if (isDirectBinding) {
                (fastUniforms ??= []).push({name:e.name,raw:inp,bytes:uRec.bytes,byteOffset:inp.byteOffset,wordOffset:uRec.wordOffset,u32,lastView:null,lastByteOff:-1,lastU32:null});
              } else {
                check = {kind:1,srcKind,name:e.name,binding:e.binding,hasResWrap,hasValWrap,volume:false,raw:inp,
                  byteOffset:inp.byteOffset,bytes:uRec.bytes,wordOffset:uRec.wordOffset,u32,lastView:null,lastByteOff:-1,lastU32:null};
                (otherChecks ??= []).push(check);
              }
            } else {
              check = {kind:4,srcKind,name:e.name,binding:e.binding,hasResWrap,hasValWrap,volume:false,entry:e,
                bytes:uRec.bytes,wordOffset:uRec.wordOffset,isBuiltin:!m.isShaderMaterial,needsStandard:usedStandard,
                lastView:null,lastByteOff:-1,lastU32:null};
              (otherChecks ??= []).push(check);
            }
          } else if (sl.sampler) {
            const nonFilt = plan.nearest.has(e);
            const samp = curSamplerMap.get(inp ?? (nonFilt ? e.type+'!' : e.type));
            if (samp===undefined) {
              commands.linkBundle(inp,slot);
              if (isDirectBinding) {
                (fastPtrs ??= []).push({name:e.name,raw:inp});
              } else {
                check = {kind:0,srcKind,name:e.name,binding:e.binding,hasResWrap,hasValWrap,volume:false,raw:inp,bufCheck:false};
                (otherChecks ??= []).push(check);
              }
            } else {
              const isTex = !!inp?.isTexture;
              const isDesc = !isTex && inp!=null && typeof inp==='object';
              const srcEntry = srcKind===4 && sl.sourceIndex!==undefined ? entries[sl.sourceIndex] : null;
              const inheritedDirect = srcEntry && bindings!=null && bindings[e.name]==null && bindings[e.binding]==null &&
                bindings[srcEntry.name]===inp && !d.uniforms?.[e.name] && !m.uniforms?.[e.name];
              const sVer = isTex ? (inp._samplerVersion ?? -1) : -1;
              if (isDirectBinding && isTex) {
                (fastSamps ??= []).push({name:e.name,srcName:null,raw:inp,sVer,ws:inp.wrapS,wt:inp.wrapT,wr:inp.wrapR,
                  minF:inp.minFilter,magF:inp.magFilter,aniso:inp.anisotropy,isRT:!!inp.isRenderTargetTexture,genMips:inp.generateMipmaps});
              } else if (inheritedDirect && isTex) {
                (fastSamps ??= []).push({name:e.name,srcName:srcEntry.name,raw:inp,sVer,ws:inp.wrapS,wt:inp.wrapT,wr:inp.wrapR,
                  minF:inp.minFilter,magF:inp.magFilter,aniso:inp.anisotropy,isRT:!!inp.isRenderTargetTexture,genMips:inp.generateMipmaps});
              } else if (srcKind===4 && !isTex && !isDesc && inp==null && bindings!=null && bindings[e.name]===undefined &&
                  bindings[e.binding]===undefined && !d.uniforms?.[e.name] && !m.uniforms?.[e.name]) {
                (fastPtrs ??= []).push({name:e.name,raw:undefined});
              } else {
                check = {kind:3,srcKind,name:e.name,binding:e.binding,hasResWrap,hasValWrap,volume:false,inherited:null,raw:inp,isTex,
                  ws:isTex ? inp.wrapS : 0,wt:isTex ? inp.wrapT : 0,wr:isTex ? inp.wrapR : 0,
                  minF:isTex ? inp.minFilter : 0,magF:isTex ? inp.magFilter : 0,aniso:isTex ? inp.anisotropy : 1,
                  genMips:isTex ? inp.generateMipmaps : false,
                  isDesc,sType:e.type,nonFilt,samp};
                (otherChecks ??= []).push(check);
                if (srcKind===4 && sl.sourceIndex!==undefined) (deferredSamplers ??= []).push(check,sl.sourceIndex);
              }
            }
          } else if (e.texture) {
            const view = curImageMap.get(inp);
            if (view!==undefined) {
              const imgRec = isDirectBinding && !sl.volume ? targets.imageEntry(inp) : null;
              if (imgRec) {
                const isRT = !!(inp.isRenderTargetTexture || inp.isDepthTexture);
                (fastTexs ??= []).push({name:e.name,raw:inp,view,imgRec,isRT});
                check = {srcKind,name:e.name,binding:e.binding,hasResWrap,hasValWrap,volume:false,raw:inp};
              } else {
                check = {kind:2,srcKind,name:e.name,binding:e.binding,hasResWrap,hasValWrap,volume:sl.volume,raw:inp,view};
                (otherChecks ??= []).push(check);
              }
            } else {
              commands.linkBundle(inp,slot);
              if (isDirectBinding && !sl.volume) {
                (fastPtrs ??= []).push({name:e.name,raw:inp});
                check = {srcKind,name:e.name,binding:e.binding,hasResWrap,hasValWrap,volume:false,raw:inp};
              } else {
                check = {kind:0,srcKind,name:e.name,binding:e.binding,hasResWrap,hasValWrap,volume:sl.volume,raw:inp,bufCheck:false};
                (otherChecks ??= []).push(check);
              }
            }
          } else {
            const buf = inp.buffer ?? inp;
            commands.linkBundle(buf,slot);
            if (isDirectBinding && buf===inp) {
              (fastPtrs ??= []).push({name:e.name,raw:inp});
            } else {
              check = {kind:0,srcKind,name:e.name,binding:e.binding,hasResWrap,hasValWrap,volume:false,raw:inp,
                bufCheck:buf!==inp,buf,bufOff:inp.offset ?? 0,bufSize:inp.size};
              (otherChecks ??= []).push(check);
            }
          }
          byIndex[sl.index] = check;
        }
        if (deferredSamplers) {
          for (let i=0;i<deferredSamplers.length;i+=2) deferredSamplers[i].inherited = byIndex[deferredSamplers[i+1]] ?? null;
        }
        const groups = [];
        const gIdx = plan.reflection.groupIndices;
        for (let gi=0;gi<gIdx.length;gi++) {
          const cg = curGroups[gIdx[gi]];
          if (cg) groups.push(cg);
        }
        const rawSpecs = m.vertexLayout ?? p.family?.vertexLayout;
        let frozenSpecs = false;
        if (vertex.explicit && rawSpecs && Object.isFrozen(rawSpecs)) {
          frozenSpecs = true;
          for (let i=0;i<rawSpecs.length;i++) if (!Object.isFrozen(rawSpecs[i])) { frozenSpecs = false; break; }
        }
        let fastTexsRev = null, dynTexsRev = null, fastSampsRev = null;
        let allSampsTracked = true;
        if (fastTexs) {
          if (fastTexs.length<=1) fastTexsRev = fastTexs;
          else {
            const seenT = new Set();
            fastTexsRev = [];
            for (let i=0;i<fastTexs.length;i++) {
              const c = fastTexs[i];
              if (!seenT.has(c.raw)) { seenT.add(c.raw); fastTexsRev.push(c); }
            }
          }
          for (let i=0;i<fastTexsRev.length;i++) {
            const c = fastTexsRev[i];
            if (c.isRT || c.raw._isDynamicTex || c.raw._samplerVersion===undefined) (dynTexsRev ??= []).push(c);
          }
        }
        if (fastSamps) {
          if (fastSamps.length<=1) fastSampsRev = fastSamps;
          else {
            const seenS = new Set();
            fastSampsRev = [];
            for (let i=0;i<fastSamps.length;i++) {
              const c = fastSamps[i];
              if (!seenS.has(c.raw)) { seenS.add(c.raw); fastSampsRev.push(c); }
            }
          }
          for (let i=0;i<fastSampsRev.length;i++) {
            if (fastSampsRev[i].sVer<0) { allSampsTracked = false; break; }
          }
        }
        records[k] = {
          object:o,geometry:g,material:m,matVersion:m.version,stateVersion:m.stateVersion,bindingRevision:m.bindingRevision,bindingsObj:bindings,
          program:p,regRev:renderer.shaderFamilies._version,
          start:d.start,count:d.count,instanceCount:d.instanceCount,itemUniforms:item.uniforms,
          indBuf:d.indirect?.buffer ?? null,indOff:d.indirect?.offset ?? 0,indCount:d.indirect?.count ?? 0,
          dynIndWord,isDynamic:dynIndWord>=0,
          side:m.side,transparent:m.transparent,colorWrite:m.colorWrite,blending:m.blending,
          depthWrite:m.depthWrite,depthTest:m.depthTest,depthFunc:m.depthFunc,
          polygonOffset:m.polygonOffset,poUnits:m.polygonOffsetUnits,poFactor:m.polygonOffsetFactor,
          bSrc:m.blendSrc,bDst:m.blendDst,bEq:m.blendEquation,bSrcA:m.blendSrcAlpha,bDstA:m.blendDstAlpha,bEqA:m.blendEquationAlpha,
          wgsl:m.wgsl,hasMap:!!m.map,vEntry:m.vertexEntryPoint,fEntry:m.fragmentEntryPoint,familyTag:m.userData?.shaderFamily,
          geoAttrs:g.attributes,geoVersion:g.version,indexAttr:g.index,
          explicitLayout:vertex.explicit,frozenSpecs,familyVertexLayout:p.family?.vertexLayout,rawSpecs,vertexSlots:attrs,
          familyBindings:p.family?.bindings,
          pipeline,vbs,vbOffs,vbSizes,ib,ibFormat,ibOff,ibSize,groups,vbSingle,vbInterleaved,vbPacked,ibCheck,
          allStaticGeo,staticGeoRev:allStaticGeo ? BufferAttribute._staticRev : -1,staticBufRecs:allStaticGeo ? staticBufRecs : null,
          staticTexRev:fastTexsRev ? Texture._staticTexRev : -1,dynTexsRev,
          allSampsTracked,anySamplerRev:allSampsTracked ? Texture._anySamplerVersion : -1,
          fastPtrs,fastUniforms,fastTexs,fastSamps,fastTexsRev,fastSampsRev,otherChecks,
          uniformEnd:bundleCursor,
        };
        o.onAfterRender?.(settings,scene,camera,g,m,item.group);
        recordDrawStats(f.info,item);
      }
      slot.gpuBundle = bundleEncoder.finish();
      slot.uniformBytes = bundleCursor;
      slot.indirectWords = indirectWordCursor;
      slot.measuredUniformBytes = Math.max(slot.measuredUniformBytes,bundleCursor);
      slot.records = records;
      slot.fp = records;
      slot.flip = flip;
      slot.valid = true;
      slot.lastFrame = currentFrame;
      if (!indirectWordCursor && !slot.dynamicCounts && !hasExternalIndirect) {
        const st = {drawCalls:0,triangles:0,lines:0,points:0,indirectDraws:0};
        for (let k=0;k<len;k++) recordDrawStats(st,list[pos+k]);
        slot.staticStats = st;
      } else slot.staticStats = null;
      if (bundleCursor>0 && slot.uBuf && slot.uGen===uSlab.gen) {
        uSlab.markDirty(slot.uOffset,slot.uOffset+bundleCursor);
        slot.submitEpoch = commands.submitEpoch;
      }
      if (indirectWordCursor>0 && slot.iBuf && slot.iGen===iSlab.gen) {
        iSlab.markDirty(slot.iOffset,slot.iOffset+(indirectWordCursor<<2));
        slot.submitEpoch = commands.submitEpoch;
      }
      bundleStats.records++;
      bundleStats.bundledDraws += len;
      pendingBundles.push(slot.gpuBundle);
    }

    const uDirty = {lo:Infinity,hi:0};
    try {
      let pos = 0;
      while (pos<list.length) {
        if (!isBundleEligible(list[pos],hasStencil)) {
          flushBundles();
          emitDirectItem(list[pos++]);
          continue;
        }
        const firstTransparent = !!list[pos].material.transparent;
        const firstLane = list[pos].object.bundleLane ?? 0;
        const maxChunk = firstTransparent ? BUNDLE_CHUNK_TRANSPARENT : BUNDLE_CHUNK_OPAQUE;
        let end = pos+1;
        while (end<list.length && end-pos<maxChunk && isBundleEligible(list[end],hasStencil) &&
            !!list[end].material.transparent===firstTransparent && (list[end].object.bundleLane ?? 0)===firstLane) end++;
        const len = end-pos;
        if (len<MIN_BUNDLE_LEN) {
          flushBundles();
          for (let k=0;k<len;k++) emitDirectItem(list[pos+k]);
          pos = end;
          continue;
        }
        const slot = acquireBundleSlot(targetSlots,formatKey,len,list[pos],blockedEpoch,currentFrame);
        if (!slot) {
          flushBundles();
          for (let k=0;k<len;k++) emitDirectItem(list[pos+k]);
          pos = end;
          continue;
        }
        const replayHit = (s, indDirty) => {
          const st = s.staticStats;
          if (st) {
            f.info.drawCalls += st.drawCalls;
            f.info.triangles += st.triangles;
            if (st.lines) f.info.lines = (f.info.lines || 0)+st.lines;
            if (st.points) f.info.points = (f.info.points || 0)+st.points;
            if (st.indirectDraws) f.info.indirectDraws += st.indirectDraws;
          }
          if (s.uniformBytes>0 && s.uBuf) {
            if (uDirty.hi>uDirty.lo) uSlab.markDirty(uDirty.lo,uDirty.hi);
            else bundleStats.uniformUploadSkips++;
            s.submitEpoch = commands.submitEpoch;
          }
          if (s.indirectWords>0 && s.iBuf) {
            if (indDirty) iSlab.markDirty(s.iOffset,s.iOffset+(s.indirectWords<<2));
            s.submitEpoch = commands.submitEpoch;
          }
          s.lastFrame = currentFrame;
          bundleStats.hits++;
          bundleStats.bundledDraws += len;
          pendingBundles.push(s.gpuBundle);
        };
        const trySingleAlt = (alt, item) => {
          if (!alt || !alt.valid || !alt.gpuBundle || alt.submitEpoch===blockedEpoch) return false;
          if ((alt.uniformBytes && alt.uGen!==uSlab.gen) || (alt.indirectWords && alt.iGen!==iSlab.gen)) return false;
          if (!matchFingerprint(list,pos,1,alt.records,flip,alt.flip,alt)) return false;
          uDirty.lo = Infinity; uDirty.hi = 0;
          const recA = alt.records[0];
          if (!validateAndStage(recA,item,uSlab.bytes,uSlab.u32,uDirty)) return false;
          let indDirty = false;
          const wi = recA.dynIndWord;
          if (wi>=0) {
            const indU32 = iSlab.u32;
            if (indU32[wi]!==item.count || indU32[wi+1]!==item.instanceCount || indU32[wi+2]!==item.start) {
              indU32[wi] = item.count; indU32[wi+1] = item.instanceCount; indU32[wi+2] = item.start;
              indDirty = true;
            }
          }
          if (item.object.onAfterRender) item.object.onAfterRender(settings,scene,camera,item.geometry,item.material,item.group);
          if (!alt.staticStats) recordDrawStats(f.info,item);
          replayHit(alt,indDirty);
          return true;
        };
        if (slot.valid && slot.gpuBundle && (!slot.uniformBytes || slot.uGen===uSlab.gen) &&
            (!slot.indirectWords || slot.iGen===iSlab.gen) && matchFingerprint(list,pos,len,slot.records,flip,slot.flip,slot)) {
          // Fast replay path: Phase A passed! Run hooks + Phase B validation & uniform staging.
          let failedAt = -1, indDirty = false;
          uDirty.lo = Infinity; uDirty.hi = 0;
          const records = slot.records, staging = uSlab.bytes, stagingU32 = uSlab.u32, indU32 = iSlab.u32;
          const st = slot.staticStats;
          for (let k=0;k<len;k++) {
            const item = list[pos+k], rec = records[k];
            if (!item.reflectionPrepared) item.object.onBeforeRender?.(settings,scene,camera,item.geometry,item.material,item.group);
            if (!validateAndStage(rec,item,staging,stagingU32,uDirty)) { failedAt = k; break; }
            const wi = rec.dynIndWord;
            if (wi>=0) {
              if (indU32[wi]!==item.count || indU32[wi+1]!==item.instanceCount || indU32[wi+2]!==item.start) {
                indU32[wi] = item.count; indU32[wi+1] = item.instanceCount; indU32[wi+2] = item.start;
                indDirty = true;
              }
            }
            if (item.object.onAfterRender) item.object.onAfterRender(settings,scene,camera,item.geometry,item.material,item.group);
            if (!st) recordDrawStats(f.info,item);
          }
          if (failedAt<0) {
            replayHit(slot,indDirty);
            pos = end;
            continue;
          }
          // Single-draw ping-pong fast path (e.g. final screen pass reading alternating TAA targets):
          // try companion alt bundle without re-running onBeforeRender.
          if (len===1 && slot.alt && trySingleAlt(slot.alt,list[pos])) {
            slot.lastFrame = currentFrame;
            pos = end;
            continue;
          }
          // Phase B abort: replay 0..failedAt-1 using already-staged bytes, then emit failedAt..len-1 directly.
          if (st) for (let j=0;j<failedAt;j++) recordDrawStats(f.info,list[pos+j]);
          bundleStats.phaseBMisses++;
          const endBytes = failedAt>0 ? records[failedAt-1].uniformEnd : 0;
          replayFallback(records,failedAt,slot,endBytes,list,pos);
          // Preserve a live len===1 bundle as a ping-pong companion slot on Phase-B miss
          // (replacing any stale companion when a secondary binding changes) so alternating
          // render-target inputs (e.g. taaA <-> taaB) converge to 100% bundle hits.
          if (len===1 && targetSlots.length<MAX_TARGET_SLOTS) {
            if (slot.alt) {
              const oldAlt = slot.alt;
              slot.alt = null; oldAlt.owner = null;
              const idx = targetSlots.indexOf(oldAlt);
              if (idx>=0) targetSlots.splice(idx,1);
              releaseSlot(oldAlt);
            }
            slot.isAlt = true;
            const fresh = {formatKey,len:1,firstObj:slot.firstObj,firstMat:slot.firstMat,firstGeo:slot.firstGeo,flip,
              valid:false,streak:1,isAlt:false,alt:slot,owner:null,lastFrame:currentFrame,submitEpoch:0,gpuBundle:null,
              uBuf:null,uOffset:0,uCapacity:0,uGen:0,uniformBytes:0,measuredUniformBytes:slot.measuredUniformBytes,
              iBuf:null,iOffset:0,iCapacity:0,iGen:0,indirectWords:0,dynamicCounts:slot.dynamicCounts,
              staticStats:null,fp:captureFingerprint(list,pos,1,slot.dynamicCounts),records:null,links:[]};
            slot.owner = fresh;
            targetSlots.push(fresh);
            allBundleSlots.add(fresh);
          } else {
            commands.unlinkBundle(slot);
            slot.valid = false; slot.streak = 0; slot.lastFrame = currentFrame;
          }
          const itemF = list[pos+failedAt];
          encode(fillDrawScratch(itemF,itemF.material));
          itemF.object.onAfterRender?.(settings,scene,camera,itemF.geometry,itemF.material,itemF.group);
          bundleStats.directDraws++;
          recordDrawStats(f.info,itemF,false);
          for (let k=failedAt+1;k<len;k++) emitDirectItem(list[pos+k]);
          pos = end;
          continue;
        }
        // Single-draw companion check while primary slot is warming up for the alternate ping-pong phase.
        let skippedFirstHook = false;
        if (len===1 && slot.alt && slot.alt.valid) {
          const item0 = list[pos];
          if (!item0.reflectionPrepared) {
            item0.object.onBeforeRender?.(settings,scene,camera,item0.geometry,item0.material,item0.group);
            skippedFirstHook = true;
          }
          if (trySingleAlt(slot.alt,item0)) {
            slot.lastFrame = currentFrame;
            pos = end;
            continue;
          }
        }
        if (!slot.valid && slot.streak>=1 && matchFingerprint(list,pos,len,slot.fp,flip,slot.flip,slot)) {
          recordBundleChunk(slot,pos,len,skippedFirstHook);
          pos = end;
          continue;
        }
        // Warmup / miss: direct encode while measuring exact uniform buffer capacity for next frame.
        flushBundles();
        bundleStats.misses++;
        let measured = 0;
        commands.setUniformMeasure(data => {
          const size = Math.ceil(data.byteLength/16)*16;
          measured = Math.ceil(measured/uniformAlign)*uniformAlign + size;
        });
        try {
          for (let k=0;k<len;k++) {
            const it = list[pos+k];
            if (skippedFirstHook && k===0) {
              const d0 = fillDrawScratch(it,it.material);
              encode(d0);
              it.object.onAfterRender?.(settings,scene,camera,it.geometry,it.material,it.group);
              bundleStats.directDraws++;
              recordDrawStats(f.info,it,false);
            } else {
              emitDirectItem(it);
            }
          }
        } finally { commands.setUniformMeasure(null); }
        commands.unlinkBundle(slot);
        slot.valid = false;
        slot.gpuBundle = null;
        slot.records = null;
        slot.fp = captureFingerprint(list,pos,len,slot.dynamicCounts);
        slot.flip = flip;
        slot.measuredUniformBytes = Math.ceil(measured/uniformAlign)*uniformAlign;
        slot.streak = 1;
        slot.lastFrame = currentFrame;
        pos = end;
      }
      flushBundles();
    } catch (error) {
      if (uDirty.hi>uDirty.lo) uSlab.markDirty(uDirty.lo,uDirty.hi);
      commands.abandon(); throw error;
    }
  }
  return {commands,targets,draw,precompileAsync,precompileComputeAsync,pendingPipelines,profiler:commands.profiler,bundleStats,dispose() {
    for (const slot of [...allBundleSlots]) releaseSlot(slot);
    uSlab.dispose(); iSlab.dispose();
    releaseCaches(programs,geometries); vSlab.dispose(); targets.dispose();
    for (const b of storage) b.destroy();
    renderer.info.memory.buffers -= storage.size;
    storage.clear(); compute.clear(); compiledShaders.clear(); idleShaders.clear(); pendingTasks.clear(); commands.dispose();
  }};
}
