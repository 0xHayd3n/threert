import {unwrap,components,textureFormat,emptyVolume,standardNames} from './programmable_common.mjs';

// A family can supply packUniforms for custom/nested layouts. The default packs
// WGSL host-shareable scalars, vectors, matrices and fixed-size arrays by name.
const align = (offset,n) => Math.ceil(offset/n)*n;
function layout(type) {
  const array = /^array<(.+),(\d+)u?>$/.exec(type);
  if (array) {
    const element = layout(array[1]), stride = align(element.size,element.align);
    // Offsets are in 32-bit words: WGSL's 16-byte uniform alignment is four
    // words, not sixteen. Otherwise every field after an array shifts.
    return {align:Math.max(4,element.align),size:stride*Number(array[2]),offsets:Array.from({length:+array[2]},(_,i) =>
      element.offsets.map(k => k+i*stride)).flat(),kind:element.kind};
  }
  const shape = /^(?:(?:mat([234])x|vec)([234]))?(?:<([fiu])32>|([fiu])(?:32)?)$/.exec(type);
  if (!shape) throw new Error(`Use packUniforms for WGSL type ${type}`);
  const cols = +(shape[1] || 1), rows = +(shape[2] || 1), alignment = rows===3 ? 4 : rows;
  return {align:alignment,size:cols===1 ? rows : cols*alignment,kind:shape[3] ?? shape[4],
    offsets:Array.from({length:cols*rows},(_,i) => Math.floor(i/rows)*alignment+i%rows)};
}
function uniformLayout(body,name,type) {
  const fields = body ? [...body.replace(/\s/g,'').matchAll(/(\w+):((?:array<[^,]+,\d+u?>)|[^,]+)/g)].map(m => [m[1],m[2]]) : [[name,type]];
  let words = 0;
  const parts = fields.map(([key,fieldType]) => {
    const desc = layout(fieldType), offset = align(words,desc.align);
    words = offset+desc.size;
    const offsets = desc.offsets, len = offsets.length;
    let contiguous = true;
    for (let i=0;i<len;i++) if (offsets[i]!==i) { contiguous = false; break; }
    return {key,offset,offsets,len,contiguous,kind:desc.kind};
  });
  let scratch;
  return (values,override,reuse=false) => {
    let views = reuse && scratch;
    if (!views) {
      const f = new Float32Array(align(words,4));
      views = {f,u:new Uint32Array(f.buffer),i:new Int32Array(f.buffer)};
      if (reuse) scratch = views;
    } else views.f.fill(0);
    const hasOverrideObj = override!=null && typeof override==='object';
    for (let p=0;p<parts.length;p++) {
      const {key,offset,offsets,len,contiguous,kind} = parts[p];
      const raw = reuse && key===name ? override : hasOverrideObj && Object.hasOwn(override,key) ? override[key] : values[key];
      if (raw==null) continue;
      const dst = views[kind];
      if (typeof raw==='number') { dst[offset] = raw; continue; }
      const v = typeof raw==='object' && 'value' in raw ? raw.value : raw;
      if (v==null) continue;
      if (typeof v==='number') { dst[offset] = v; continue; }
      if (v.isVector3) {
        if (len>0) dst[offset+offsets[0]] = v.x;
        if (len>1) dst[offset+offsets[1]] = v.y;
        if (len>2) dst[offset+offsets[2]] = v.z;
        continue;
      }
      if (v.isVector4) {
        if (len>0) dst[offset+offsets[0]] = v.x;
        if (len>1) dst[offset+offsets[1]] = v.y;
        if (len>2) dst[offset+offsets[2]] = v.z;
        if (len>3) dst[offset+offsets[3]] = v.w;
        continue;
      }
      if (v.isVector2) {
        if (len>0) dst[offset+offsets[0]] = v.x;
        if (len>1) dst[offset+offsets[1]] = v.y;
        continue;
      }
      if (v.isColor) {
        if (len>0) dst[offset+offsets[0]] = v.r;
        if (len>1) dst[offset+offsets[1]] = v.g;
        if (len>2) dst[offset+offsets[2]] = v.b;
        continue;
      }
      const elems = v.elements;
      if (elems) {
        if (contiguous && elems.length===len && kind==='f') dst.set(elems,offset);
        else for (let i=0;i<len;i++) dst[offset+offsets[i]] = elems[i] ?? 0;
        continue;
      }
      if (ArrayBuffer.isView(v)) {
        if (contiguous && v.length<=len && ((kind==='f' && v instanceof Float32Array) ||
            (kind==='u' && v instanceof Uint32Array) || (kind==='i' && v instanceof Int32Array))) {
          dst.set(v,offset);
        } else for (let i=0;i<len;i++) dst[offset+offsets[i]] = v[i] ?? 0;
        continue;
      }
      const nums = components(v);
      for (let i=0;i<len;i++) dst[offset+offsets[i]] = nums[i] ?? 0;
    }
    return views.f;
  };
}
export function reflectBindings(source) {
  const code = source.replace(/\/\*[\s\S]*?\*\/|\/\/[^\n]*/g,''), entries = new Map();
  const declarations = /((?:@(?:group|binding)\s*\(\s*\d+\s*\)\s*){2})var\s*(?:<([^>]+)>)?\s*(\w+)\s*:\s*([^;]+);/g;
  const uses = code.replace(declarations,'');
  const samples = [...code.matchAll(/\btextureSample(?:Bias|Grad|Level)?\s*\(\s*(\w+)\s*,\s*(\w+)/g)];
  for (const [,attrs,space,name,raw] of code.matchAll(declarations)) {
    const group = +attrs.match(/group\s*\(\s*(\d+)/)[1], binding = +attrs.match(/binding\s*\(\s*(\d+)/)[1];
    const type = raw.replace(/\s/g,'');
    if (!new RegExp(`\\b${name}\\b`).test(uses)) continue;
    const entry = {group,binding,name,type,space:space?.trim()};
    const texture = /^texture_(depth_)?(multisampled_)?(1d|2d|2d_array|3d|cube|cube_array)(?:<(f32|i32|u32)>)?$/.exec(type);
    if (texture) {
      const sampleType = texture[1] ? 'depth' : texture[4]==='i32' ? 'sint' : texture[4]==='u32' ? 'uint' :
        texture[2] ? 'unfilterable-float' : 'float';
      entry.texture = {viewDimension:texture[3].replace('_','-'),sampleType};
      if (texture[2]) entry.texture.multisampled = true;
    }
    if (type==='sampler') entry.sources = samples.filter(m => m[2]===name).map(m => m[1]);
    entry.standard = standardNames.has(name);
    if (entry.space==='uniform') {
      const body = /^\w+$/.test(type) && new RegExp(`\\bstruct\\s+${type}\\s*\\{([^}]+)\\}`).exec(code)?.[1];
      if (body) entry.standardFields = [...body.matchAll(/(\w+)\s*:/g)].map(m => m[1]).filter(key => standardNames.has(key));
      entry.pack = (...args) => (entry.pack = uniformLayout(body,name,type))(...args);
    }
    entries.set(`${group}:${binding}`,entry);
  }
  const list = [...entries.values()];
  // Preserve the public array (including deep equality and declaration order).
  Object.defineProperty(list,'reflection',{value:groupBindings(list)});
  return list;
}

function groupBindings(entries) {
  const groups = [], groupIndices = [], byBinding = [], textures = new Map(), samplers = [], uniforms = [];
  let hasTextures = false, hasSamplers = false;
  for (let index=0;index<entries.length;index++) {
    const entry = entries[index], {group,binding,type,texture} = entry;
    const slot = {entry,index,float:texture?.sampleType==='float',uniform:entry.space==='uniform',
      standard:entry.standard || !!entry.standardFields?.length,sampler:type.startsWith('sampler'),
      volume:texture?.viewDimension==='3d',bufferKey:`b${group}:${binding};`,floatKey:`f${group}:${binding};`};
    (groups[group] ??= []).push(slot);
    (byBinding[group] ??= [])[binding] = index;
    if (texture) hasTextures = true;
    if (slot.float) textures.set(entry.name,slot);
    if (slot.uniform) uniforms.push(slot);
    if (type==='sampler') hasSamplers = true;
    if (entry.sources) samplers.push(slot);
  }
  for (let i=0;i<groups.length;i++) if (groups[i]) groupIndices.push(i);
  for (const slot of samplers) {
    slot.sources = slot.entry.sources.map(name => textures.get(name));
    slot.sourceIndex = slot.sources[0]?.index;
  }
  const ordered = groupIndices.flatMap(i => groups[i]);
  return {groups,groupIndices,ordered,byBinding,samplers,uniforms,hasTextures,hasSamplers,
    hasStandard:ordered.some(slot => slot.standard),uniformCount:uniforms.length};
}
// Reflection also runs in environments without WebGPU. Resolve constructors
// lazily and avoid WebIDL prototype checks for ordinary uniform data.
let bufferType, samplerType, textureType, viewType;
function gpuBuffer(value) {
  if (!value || typeof value!=='object' || ArrayBuffer.isView(value) || value.isTexture) return null;
  const Type = bufferType ??= globalThis.GPUBuffer;
  if (!Type) return null;
  const buffer = value.buffer;
  return buffer instanceof Type ? buffer : value instanceof Type ? value : null;
}
function float32Texture(value) {
  const format = textureFormat(value);
  if (format==='rgba8unorm' || format==='rgba16float' || format==='r8unorm' || format==='r16float') return false;
  return format==='rgba32float' || format==='r32float' || format==='rg32float' || format?.endsWith('32float');
}
// Most custom shaders have no engine-supplied uniforms. A packed override also
// supersedes all of a struct's fields, not just its WGSL variable name.
function needsStandard(e,v,values,pack) {
  if (typeof v==='string' && standardNames.has(v) && !(v in values)) return true;
  if (e.standard && v==null && !(e.name in values)) return true;
  if (e.space!=='uniform' || (!pack && !e.standardFields?.length) || gpuBuffer(v)) return false;
  if (pack) return true; // Custom packers receive the full context, even for a raw typed value.
  if (ArrayBuffer.isView(v) && v.byteLength%16===0) return false;
  if (e.standardFields) for (const key of e.standardFields) {
    if (!(key in values) && !(v && Object.hasOwn(v,key))) return true;
  }
  return false;
}

// Private, monotonic identities avoid collisions with application expandos. Only
// non-extensible caller-owned objects need the fallback weak lookup.
const rtId = Symbol('_rtId'), externalIds = new WeakMap(), deviceLayouts = new WeakMap();
let nextId = 1;
export function identify(resource) {
  if (resource[rtId]===undefined) {
    if (Object.isExtensible(resource)) Object.defineProperty(resource,rtId,{value:nextId++});
    else if (!externalIds.has(resource)) externalIds.set(resource,nextId++);
  }
  return resource;
}
function resourceId(resource) {
  return resource[rtId] ?? identify(resource)[rtId] ?? externalIds.get(resource);
}
function sharedLayout(device,entries) {
  let cache = deviceLayouts.get(device);
  if (!cache) deviceLayouts.set(device,cache = new Map());
  const key = JSON.stringify(entries);
  let layout = cache.get(key)?.deref();
  if (!layout) {
    layout = identify(device.createBindGroupLayout({entries}));
    if (cache.size>=512) for (const [k,ref] of cache) if (!ref.deref()) cache.delete(k);
    cache.set(key,new WeakRef(layout));
  }
  return layout;
}

// Layout variants depend on float filtering and on which uniforms are supplied
// by the caller. Vertex formats, blend/depth state etc. share the same layouts.
function makeLayout(device,plan,compute,auto=false) {
  const {COMPUTE,VERTEX,FRAGMENT} = GPUShaderStage, groups = [], bgls = [];
  const {groups:reflected,hasSamplers,uniforms,uniformCount} = plan.reflection;
  const dynamic = new Set(), budget = device.limits.maxDynamicUniformBuffersPerPipelineLayout;
  for (let i=0;i<uniformCount && dynamic.size<budget;i++) {
    const {index} = uniforms[i];
    if (!gpuBuffer(plan.inputs[index])) dynamic.add(index);
  }
  for (let i=0;i<reflected.length;i++) {
    const slots = groups[i] = [];
    for (const spec of reflected[i] ?? []) {
      const {entry,index} = spec, {binding,type,space,texture} = entry;
      const desc = {binding,visibility:compute ? COMPUTE : VERTEX|FRAGMENT};
      if (texture) desc.texture = spec.float && (!hasSamplers || plan.unfilterable.has(entry)) ?
        {...texture,sampleType:'unfilterable-float'} : texture;
      else if (type==='sampler') desc.sampler = {type:plan.nearest.has(entry) ? 'non-filtering' : 'filtering'};
      else if (type==='sampler_comparison') desc.sampler = {type:'comparison'};
      else if (spec.uniform) desc.buffer = {type:'uniform',hasDynamicOffset:dynamic.has(index)};
      else if (space?.startsWith('storage')) {
        const writable = space.includes('read_write');
        if (writable && !compute) desc.visibility = FRAGMENT;
        desc.buffer = {type:writable ? 'storage' : 'read-only-storage'};
      } else auto = true;
      slots.push({entry,index,desc,sampler:spec.sampler,uniform:spec.uniform,
        range:{buffer:null,offset:0,size:0},binding:{binding,resource:null}});
    }
  }
  for (let i=0;i<groups.length;i++) {
    const slots = groups[i], ordered = slots.slice().sort((a,b) => a.entry.binding-b.entry.binding);
    // Canonicalize BOTH layout and resource keys. Call packers in declaration
    // order, but WebGPU consumes dynamic offsets in binding-number order.
    let count = 0, width = 0;
    for (const slot of ordered) {
      slot.dynamic = !auto && slot.desc.buffer?.hasDynamicOffset ? count++ : -1;
      slot.keyIndex = width; width += slot.desc.buffer ? 3 : 1;
    }
    if (!auto) bgls[i] = sharedLayout(device,ordered.map(s => s.desc));
    groups[i] = {slots,bindings:slots.map(s => s.binding),offsets:new Uint32Array(count),ids:new Array(width).fill(0),snapshot:null};
  }
  return {groups,bgls,layout:auto ? 'auto' : device.createPipelineLayout({bindGroupLayouts:bgls})};
}
function newPlan(device,entries) {
  const reflection = entries.reflection ?? groupBindings(entries), layouts = new Map();
  const inputs = new Array(entries.length);
  const plan = {reflection,inputs,groupKeys:[],unfilterable:new Set(),nearest:new Set(),key:'',
    checkFloat:reflection.hasTextures && !device.features.has('float32-filterable'),
    // Standalone reflection consumers get the same Map API. The renderer only
    // ever needs dense slot indices, so it doesn't build or walk this Map.
    get resolved() {
      return this.resolvedMap ??= new Map(entries.map((entry,index) => [entry,inputs[index]]));
    },
    get samplers() {
      return this.samplerList ??= reflection.samplers.map(({entry,sources}) => ({entry,sources:sources.map(s => s?.entry)}));
    },
    layout(compute=false) {
      const key = (compute ? 'c' : 'r')+plan.key;
      let variant = layouts.get(key);
      if (!variant) layouts.set(key,variant = makeLayout(device,plan,compute));
      plan.variant = variant;
      return variant.layout;
    }};
  return plan;
}
// Index sparse/out-of-order compute overrides once, preserving first match.
function indexOverrides(plan,bindings) {
  const overrides = plan.overrides ??= new Int32Array(plan.inputs.length);
  const {byBinding} = plan.reflection;
  overrides.fill(-1);
  for (let i=bindings.length-1;i>=0;i--) {
    const b = bindings[i], group = b?.group ?? 0, binding = b?.binding ?? i;
    const index = byBinding[group]?.[binding];
    if (typeof group==='number' && typeof binding==='number' && index!==undefined) overrides[index] = i;
  }
  return overrides;
}
// The renderer owns one work area per program. Standalone callers still receive
// independent plans, including the resolved/nearest reflection API.
export function bindingPlan(device,entries,values,bindings,plan = newPlan(device,entries),context) {
  const {inputs,unfilterable,nearest,reflection,resolvedMap,checkFloat} = plan;
  const {ordered,samplers} = reflection, pack = context?.pack;
  const overrides = Array.isArray(bindings) ? indexOverrides(plan,bindings) : null;
  const direct = bindings==null && !resolvedMap && !(context && (reflection.hasStandard || pack));
  let key = '', standard;
  if (unfilterable.size) unfilterable.clear();
  if (nearest.size) nearest.clear();
  // Dense reflection slots are already in group/declaration order. Object
  // bindings and ordinary uniforms need neither an override table nor a Map.
  for (let j=0;j<ordered.length;j++) {
    const slot = ordered[j], {entry,index} = slot, {name} = entry;
    let value, override;
    if (direct) value = unwrap(values[name]);
    else {
      if (overrides) {
        const i = overrides[index];
        if (i>=0) override = bindings[i];
      } else if (bindings!=null) override = bindings[name] ?? bindings[entry.binding];
      const v = override==null ? values[name] : (typeof override==='object' || typeof override==='function') &&
        'resource' in override && Object.hasOwn(override,'resource') ? override.resource : override;
      value = unwrap(v);
    }
    // Even a direct, non-standard slot can alias a standard uniform by name.
    if (typeof value==='string' || (!direct && (slot.standard || (slot.uniform && pack)))) {
      if (context && !standard && needsStandard(entry,value,values,pack)) {
        standard = context.standard(context.draw);
        if (value==null && !(name in values) && override==null) value = standard[name];
        values = {...standard,...values};
      }
      if (typeof value==='string') value = unwrap(values[value]);
    }
    if (value?.isRenderTarget) value = value.texture;
    if (slot.float) {
      if (slot.volume) value ??= emptyVolume;
      if (checkFloat && value && float32Texture(value)) {
        unfilterable.add(entry); key += slot.floatKey;
      }
    } else if (slot.uniform && gpuBuffer(value)) key += slot.bufferKey;
    inputs[index] = value;
    if (resolvedMap) resolvedMap.set(entry,value);
  }
  for (let i=0;i<samplers.length;i++) {
    const {entry,index,sources,sourceIndex} = samplers[i], source = inputs[sourceIndex];
    if (inputs[index]==null && source?.isTexture) {
      inputs[index] = source;
      if (resolvedMap) resolvedMap.set(entry,source);
    }
    if (unfilterable.size) {
      if (!sources.length) nearest.add(entry);
      for (let j=0;j<sources.length;j++) if (unfilterable.has(sources[j]?.entry)) { nearest.add(entry); break; }
    }
  }
  if (context) context.values = values;
  plan.key = key; return plan;
}

function equalIds(a,b) {
  const n = a.length;
  if (n!==b.length) return false;
  if (n===1) return a[0]===b[0];
  if (n===2) return a[0]===b[0] && a[1]===b[1];
  if (n===3) return a[0]===b[0] && a[1]===b[1] && a[2]===b[2];
  if (n===4) return a[0]===b[0] && a[1]===b[1] && a[2]===b[2] && a[3]===b[3];
  for (let i=0;i<n;i++) if (a[i]!==b[i]) return false;
  return true;
}
function groupKey(ids) {
  switch (ids.length) {
    case 1: return ids[0];
    case 2: return `${ids[0]}:${ids[1]}`;
    case 3: return `${ids[0]}:${ids[1]}:${ids[2]}`;
    case 4: return `${ids[0]}:${ids[1]}:${ids[2]}:${ids[3]}`;
    default: return ids.join(':');
  }
}
function groupStore(cache,layout) {
  const layouts = cache.layouts ??= new WeakMap();
  let store = layouts.get(layout);
  if (!store) layouts.set(layout,store = {groups:new Map(),last:null,prev:null,users:0});
  return store;
}
// Back-links are the sets, not their weak keys: caller-owned GPU objects must
// not become strongly reachable through a cached record. All removals (including
// dead anchors and capacity evictions) unlink the record from every resource.
function evictGroup(record) {
  const {store,key,links} = record;
  store.groups.delete(key);
  if (store.last===record) store.last = null;
  if (store.prev===record) store.prev = null;
  for (const set of links) set.delete(record);
}
export function invalidateResource(cache,resource) {
  const records = cache.byResource?.get(resource);
  if (records) for (const record of records) evictGroup(record);
}
// Per shared BGL, consecutive and alternating hits need no string or Map lookup.
// The immutable ids include static offsets/sizes, never dynamic pass offsets.
function cachedGroup(device,cache,layout,work,anchor,groupKeys,index) {
  const {bindings:items,ids} = work, store = groupStore(cache,layout);
  const {groups,last,prev} = store;
  // Return the strong result of deref directly. Only the immutable numeric
  // snapshot, never the bind group, may remain on the reusable work area.
  let record = last && equalIds(ids,last.ids) ? last : prev && equalIds(ids,prev.ids) ? prev : null;
  let hint, key;
  if (!record) {
    hint = groupKeys[index] ??= {};
    key = hint.ids && equalIds(ids,hint.ids) ? hint.key : groupKey(ids);
    record = groups.get(key);
  }
  let group = record && (record.group ?? record.weak.deref());
  if (!group) {
    if (record) key = record.key;
    group = device.createBindGroup({layout,entries:items});
    if (record) evictGroup(record);
    else if (groups.size>=4096) evictGroup(groups.values().next().value);
    const byResource = cache.byResource ??= new WeakMap(), links = [];
    record = {store,key,links,ids:ids.slice(),group:anchor ? null : group,weak:anchor ? new WeakRef(group) : null};
    for (const {resource} of items) {
      const bound = resource.buffer ?? resource;
      let records = byResource.get(bound);
      if (!records) byResource.set(bound,records = new Set());
      records.add(record); links.push(records);
    }
    // A caller-owned resource should pin only *resident* records. A Set here
    // would keep evicted groups alive as long as a shared buffer was in use.
    if (anchor) {
      const anchors = cache.anchors ??= new WeakMap();
      let pinned = anchors.get(anchor);
      if (!pinned) anchors.set(anchor,pinned = new WeakMap());
      pinned.set(record,group);
    }
    groups.set(key,record);
  }
  if (hint) { hint.ids = record.ids; hint.key = key; }
  if (store.last!==record) { store.prev = store.last; store.last = record; }
  work.snapshot = record.ids;
  return group;
}
export function configurePipeline(pipeline,plan,cache) {
  const {groups,bgls,layout} = plan.variant;
  pipeline._groups = groups;
  pipeline._autoLayout = layout==='auto';
  pipeline._bgls = pipeline._autoLayout ? [] : bgls;
  if (cache) for (const bgl of pipeline._bgls) groupStore(cache,bgl).users++;
}
// A long-lived buffer or sampler must not pin records of a retired layout.
// Explicit layouts can be shared by several shaders; auto layouts are exclusive.
export function releasePipeline(cache,pipeline) {
  for (const layout of pipeline._bgls) {
    const store = cache.layouts?.get(layout);
    if (!store || (!pipeline._autoLayout && --store.users>0)) continue;
    for (const record of store.groups.values()) evictGroup(record);
    cache.layouts.delete(layout);
  }
}
export function bindResources(device,pipeline,pass,entries,values,bindings,resources,pack,
    plan = bindingPlan(device,entries,values,bindings),state = []) {
  if (!pipeline._groups) {
    // A standalone caller can also pass its own auto-layout pipeline.
    plan.variant ??= makeLayout(device,plan,false,true);
    configurePipeline(pipeline,plan);
  }
  const cache = resources.cache ?? {}, {inputs,resolvedMap,nearest,reflection:{groupIndices}} = plan;
  // A custom packer may render another material using this same pipeline.
  // Keep its temporary descriptors separate from the draw already in progress.
  let groups = pipeline._groups;
  if (groups.busy) groups = makeLayout(device,plan,false,pipeline._autoLayout).groups;
  groups.busy = true;
  let firstWritten = groupIndices.length, endWritten = 0;
  try {
    for (let g=0;g<groupIndices.length;g++) {
      const i = groupIndices[g], work = groups[i], {slots,offsets,ids} = work;
      const layout = pipeline._bgls[i] ??= identify(pipeline.getBindGroupLayout(i));
      const last = state[i] ??= {}, count = offsets.length;
      // Raw pass buffers have stable identity and extent. Never skip staging
      // a typed array: its bytes can change in place between two draw hooks.
      if (!count && last.layout===layout && !resolvedMap && slots.length===1 && slots[0].desc.buffer) {
        const value = inputs[slots[0].index];
        if (value && !ArrayBuffer.isView(value)) {
          const buffer = value.buffer ?? value, offset = value.offset ?? 0;
          if (buffer[rtId]===last.ids[0] && offset===last.ids[1] && (value.size ?? buffer.size-offset)===last.ids[2]) continue;
        }
      }
      if (!endWritten) firstWritten = g;
      endWritten = g+1;
      let anchor = null;
      for (let j=0;j<slots.length;j++) {
        const {entry,index,binding,range,dynamic,sampler,uniform,keyIndex:k} = slots[j];
        const value = resolvedMap ? resolvedMap.get(entry) : inputs[index];
        let resource;
        if (sampler) {
          if (value && !value.isTexture && (samplerType ??= globalThis.GPUSampler) && value instanceof samplerType) {
            resource = value; anchor ??= value;
          } else resource = resources.sampler(value,entry.type,nearest.size>0 && nearest.has(entry));
        } else if (!uniform && value?.isTexture) resource = resources.image(value);
        else {
          const buffer = gpuBuffer(value);
          if (buffer) {
            anchor ??= buffer;
            if (buffer===value) {
              range.buffer = buffer; range.offset = 0; range.size = buffer.size; resource = range;
            } else resource = value;
            const offset = resource.offset ?? 0;
            ids[k] = resourceId(buffer); ids[k+1] = offset; ids[k+2] = resource.size ?? buffer.size-offset;
            binding.resource = resource; continue;
          }
          if (uniform) {
            let data = pack?.(entry);
            if (data==null && ArrayBuffer.isView(value) && value.byteLength%16===0) data = value;
            else {
              data ??= entry.pack(values,value,true);
              if (!ArrayBuffer.isView(data)) data = Float32Array.from(data);
            }
            const uploaded = resources.uniform(data,range,entry);
            if (uploaded) { range.buffer = uploaded; range.offset = 0; range.size = uploaded.size; anchor ??= uploaded; }
            if (dynamic>=0) { offsets[dynamic] = range.offset; range.offset = 0; }
            ids[k] = resourceId(range.buffer); ids[k+1] = range.offset; ids[k+2] = range.size;
            binding.resource = range; continue;
          }
          if (value && (textureType ??= globalThis.GPUTexture) && value instanceof textureType) {
            resource = resources.views?.get(value);
            if (!resource) { resource = identify(value.createView()); resources.views?.set(value,resource); }
          } else if (value && (viewType ??= globalThis.GPUTextureView) && value instanceof viewType) resource = value;
          else throw new Error(`Missing @group(${entry.group}) @binding(${entry.binding}) ${entry.name}`);
          anchor ??= value;
        }
        binding.resource = resource; ids[k] = resourceId(resource);
      }
      // Pass-wide bindings (usually group 0) often survive hundreds of draws.
      // A dynamic offset can change even when the bind group itself is identical.
      let group, snapshot;
      if (last.layout===layout && equalIds(ids,last.ids)) {
        if (!count || (count===1 ? last.offset===offsets[0] : equalIds(offsets,last.offsets))) continue;
        group = last.group; snapshot = last.ids;
      } else {
        group = cachedGroup(device,cache,layout,work,anchor,plan.groupKeys,i);
        snapshot = work.snapshot;
      }
      if (count) {
        pass.setBindGroup(i,group,offsets,0,count);
        if (count===1) last.offset = offsets[0];
        else if (last.offsets?.length!==count) last.offsets = offsets.slice();
        else last.offsets.set(offsets);
      } else pass.setBindGroup(i,group);
      last.layout = layout; last.ids = snapshot; last.group = group;
    }
  } finally {
    // Do not retain draw resources on reusable descriptors, including when a
    // packer, upload or setBindGroup throws partway through a group.
    for (let g=firstWritten;g<endWritten;g++) {
      const {slots} = groups[groupIndices[g]];
      for (let j=0;j<slots.length;j++) {
        const slot = slots[j];
        slot.binding.resource = null;
        if (slot.range.buffer) slot.range.buffer = null;
      }
    }
    groups.busy = false;
    if (resources.cache) {
      for (let i=0;i<inputs.length;i++) inputs[i] = undefined;
      if (resolvedMap) for (const entry of resolvedMap.keys()) resolvedMap.set(entry,undefined);
    }
  }
}

const factors = ['zero','one','src','one-minus-src','src-alpha','one-minus-src-alpha','dst-alpha','one-minus-dst-alpha','dst','one-minus-dst','src-alpha-saturated'];
const op = n => ['add','subtract','reverse-subtract','min','max'][n-100] ?? n;
const factor = n => factors[n-200] ?? n;
function blendFor(m) {
  const b = m.blending ?? 1;
  if (!b || (b===1 && !m.transparent)) return undefined;
  if (b===5) {
    const component = (s,d,e) => ({srcFactor:factor(s),dstFactor:factor(d),operation:op(e)});
    return {color:component(m.blendSrc,m.blendDst,m.blendEquation),
      alpha:component(m.blendSrcAlpha ?? m.blendSrc,m.blendDstAlpha ?? m.blendDst,m.blendEquationAlpha ?? m.blendEquation)};
  }
  const color = b===2 ? {srcFactor:'src-alpha',dstFactor:'one'} : b===3 ? {srcFactor:'zero',dstFactor:'one-minus-src'} :
    b===4 ? {srcFactor:'zero',dstFactor:'src'} : {srcFactor:'src-alpha',dstFactor:'one-minus-src-alpha'};
  return {color,alpha:b===1 ? {srcFactor:'one',dstFactor:'one-minus-src-alpha'} : color};
}
const stencil = n => ({0:'zero',7680:'keep',7681:'replace',7682:'increment-clamp',7683:'decrement-clamp',5386:'invert',34055:'increment-wrap',34056:'decrement-wrap'})[n] ?? n;
export function pipelineKey(m,topology,t,indexed,flip,cache=null,vertexKey,planKey) {
  const blend = m.blending ?? 1, colors = t.colors?.length ?? 1, format = t.formatKey ?? t.format, {samples,depthFormat} = t;
  const {side,transparent,colorWrite,depthWrite,depthTest,depthFunc} = m;
  const stripIdx = !!(indexed && (topology==='line-strip' || topology==='triangle-strip'));
  // Hooks may mutate any of these without touching material.version. Cache the
  // complete key on the program, not a reference to a mutable material/target.
  let extra = '';
  // Identical WGSL can expose several independent pairs of entry points.
  if (m.vertexEntryPoint!=null || m.fragmentEntryPoint!=null) extra = `:e${m.vertexEntryPoint ?? ''}:${m.fragmentEntryPoint ?? ''}`;
  if (blend===5) extra += `:b${m.blendSrc}:${m.blendDst}:${m.blendEquation}:${m.blendSrcAlpha}:${m.blendDstAlpha}:${m.blendEquationAlpha}`;
  if (m.polygonOffset) extra += `:p${m.polygonOffsetUnits}:${m.polygonOffsetFactor}`;
  if (m.stencilWrite) extra += `:s${m.stencilFunc}:${m.stencilZPass}:${m.stencilFail}:${m.stencilZFail}:${m.stencilFuncMask ?? m.stencilMask}:${m.stencilWriteMask ?? m.stencilMask}`;
  if (cache && cache.key!==undefined && cache.topology===topology && cache.indexed===stripIdx && cache.flip===flip &&
      cache.side===side && cache.format===format && cache.colors===colors && cache.samples===samples && cache.depthFormat===depthFormat &&
      cache.colorWrite===colorWrite && cache.blend===blend && cache.transparent===transparent && cache.depthWrite===depthWrite &&
      cache.depthTest===depthTest && cache.depthFunc===depthFunc && cache.extra===extra && cache.vertexKey===vertexKey &&
      cache.planKey===planKey) return cache.key;
  let key = `${topology}:${+stripIdx}:${+!!flip}:${side}:${format}:${colors}:${samples}:${depthFormat}:`+
    `${+(colorWrite!==false)}:${blend}:${+!!transparent}:${+(depthWrite ?? !transparent)}:${+(depthTest!==false)}:${depthFunc}${extra}`;
  if (cache) {
    if (vertexKey!==undefined) key += vertexKey+'#'+planKey;
    Object.assign(cache,{key,topology,indexed:stripIdx,flip,side,format,colors,samples,depthFormat,colorWrite,blend,transparent,
      depthWrite,depthTest,depthFunc,extra,vertexKey,planKey});
  }
  return key;
}
export function pipelineState(m,topology,target,indexed) {
  const {format,samples,depthFormat} = target;
  const primitive = {topology,cullMode:['back','front','none'][m.side] ?? 'none'};
  if (indexed && topology==='line-strip') primitive.stripIndexFormat = 'uint32';
  let depthStencil;
  if (depthFormat) {
    const compare = ['never','always','less','less-equal','equal','greater-equal','greater','not-equal'][m.depthFunc] ?? 'less-equal';
    depthStencil = {format:depthFormat,depthWriteEnabled:m.depthWrite ?? !m.transparent,depthCompare:m.depthTest===false ? 'always' : compare};
    if (m.polygonOffset && topology==='triangle-list') Object.assign(depthStencil,{depthBias:m.polygonOffsetUnits,depthBiasSlopeScale:m.polygonOffsetFactor});
    if (m.stencilWrite && depthFormat.includes('stencil')) {
      const face = {compare:['never','less','equal','less-equal','greater','not-equal','greater-equal','always'][m.stencilFunc-512],
        passOp:stencil(m.stencilZPass),failOp:stencil(m.stencilFail),depthFailOp:stencil(m.stencilZFail)};
      Object.assign(depthStencil,{stencilFront:face,stencilBack:face,stencilReadMask:m.stencilFuncMask ?? m.stencilMask,stencilWriteMask:m.stencilWriteMask ?? m.stencilMask});
    }
  }
  const targets = target.colors?.length===0 ? [] : [{format,blend:blendFor(m),writeMask:m.colorWrite===false ? 0 : 15}];
  return {targets,primitive,depthStencil,multisample:{count:samples}};
}
