import {unwrap,components,textureFormat,emptyVolume} from './programmable_common.mjs';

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
function uniformLayout(code,name,type) {
  const body = new RegExp(`\\bstruct\\s+${type}\\s*\\{([^}]+)\\}`).exec(code)?.[1];
  const fields = body ? [...body.replace(/\s/g,'').matchAll(/(\w+):((?:array<[^,]+,\d+u?>)|[^,]+)/g)].map(m => [m[1],m[2]]) : [[name,type]];
  let words = 0;
  const parts = fields.map(([key,fieldType]) => {
    const desc = layout(fieldType), offset = align(words,desc.align);
    words = offset+desc.size;
    return {key,offset,...desc};
  });
  return values => {
    const data = new Float32Array(align(words,4));
    const views = {f:data,u:new Uint32Array(data.buffer),i:new Int32Array(data.buffer)};
    for (const {key,offset,offsets,kind} of parts) {
      const value = values[key]; if (value==null) continue;
      const nums = components(value);
      for (let i=0;i<offsets.length;i++) views[kind][offset+offsets[i]] = nums[i] ?? 0;
    }
    return data;
  };
}
export function reflectBindings(source) {
  const code = source.replace(/\/\*[\s\S]*?\*\/|\/\/[^\n]*/g,''), entries = new Map();
  const declarations = /((?:@(?:group|binding)\s*\(\s*\d+\s*\)\s*){2})var\s*(?:<([^>]+)>)?\s*(\w+)\s*:\s*([^;]+);/g;
  const samples = [...code.matchAll(/\btextureSample(?:Bias|Grad|Level)?\s*\(\s*(\w+)\s*,\s*(\w+)/g)];
  for (const [,attrs,space,name,raw] of code.matchAll(declarations)) {
    const group = +attrs.match(/group\s*\(\s*(\d+)/)[1], binding = +attrs.match(/binding\s*\(\s*(\d+)/)[1];
    const type = raw.replace(/\s/g,'');
    if (!new RegExp(`\\b${name}\\b`).test(code.replace(declarations,''))) continue;
    const entry = {group,binding,name,type,space:space?.trim()};
    const texture = /^texture_(depth_)?(1d|2d|2d_array|3d|cube|cube_array)(?:<(f32|i32|u32)>)?$/.exec(type);
    if (texture) entry.texture = {viewDimension:texture[2].replace('_','-'),
      sampleType:texture[1] ? 'depth' : ({f32:'float',i32:'sint',u32:'uint'})[texture[3]]};
    if (type==='sampler') entry.sources = samples.filter(m => m[2]===name).map(m => m[1]);
    if (entry.space==='uniform') entry.pack = values => (entry.pack = uniformLayout(code,name,type))(values);
    entries.set(`${group}:${binding}`,entry);
  }
  return [...entries.values()];
}

// Explicit bindings accept WebGPU descriptors, bare buffers/views, or named values.
// Without overrides, WGSL binding names address material.uniforms directly.
export function bindingPlan(device,entries,values,bindings) {
  const resolved = new Map(), textures = new Map(), unfilterable = new Set(), nearest = new Set();
  for (const entry of entries) {
    const {group,binding,name,texture} = entry;
    const override = Array.isArray(bindings) ? bindings.find((b,i) => (b?.binding ?? i)===binding && (b?.group ?? 0)===group) : bindings?.[name] ?? bindings?.[binding];
    let value = unwrap(override && Object.hasOwn(override,'resource') ? override.resource : override ?? values[name]);
    if (typeof value==='string') value = unwrap(values[value]);
    if (value?.isRenderTarget) value = value.texture;
    if (texture?.sampleType==='float') {
      if (texture.viewDimension==='3d') value ??= emptyVolume;
      textures.set(name,value);
      if (value && !device.features.has('float32-filterable') && textureFormat(value)?.endsWith('32float')) unfilterable.add(name);
    }
    resolved.set(entry,value);
  }
  for (const entry of entries) if (entry.sources) {
    const source = textures.get(entry.sources[0]);
    // WGSL splits the texture and sampler. A named sampler override still wins.
    if (resolved.get(entry)==null && source?.isTexture) resolved.set(entry,source);
    if (entry.sources.some(name => unfilterable.has(name)) || (!entry.sources.length && unfilterable.size)) nearest.add(entry);
  }
  // Auto layout handles load-only f32 textures, but textureSample defaults to a
  // filtering sampler. Only that combination needs a format-specific pipeline.
  const key = nearest.size ? [...unfilterable].join(',') : '';
  function layout(compute = false) {
    if (!key) return 'auto';
    const {COMPUTE,VERTEX,FRAGMENT} = GPUShaderStage, groups = [];
    for (const entry of entries) {
      const {group,binding,name,type,space,texture} = entry;
      const desc = {binding,visibility:compute ? COMPUTE : VERTEX|FRAGMENT};
      if (texture) desc.texture = unfilterable.has(name) ? {...texture,sampleType:'unfilterable-float'} : texture;
      else if (type==='sampler') desc.sampler = {type:nearest.has(entry) ? 'non-filtering' : 'filtering'};
      else if (type==='sampler_comparison') desc.sampler = {type:'comparison'};
      else if (space==='uniform') desc.buffer = {type:'uniform'};
      else if (space?.startsWith('storage')) {
        const writable = space.includes('read_write');
        if (writable && !compute) desc.visibility = FRAGMENT;
        desc.buffer = {type:writable ? 'storage' : 'read-only-storage'};
      } else throw new Error(`Unsupported binding with unfilterable float textures: ${type}`);
      (groups[group] ??= []).push(desc);
    }
    return device.createPipelineLayout({bindGroupLayouts:Array.from(groups,entries => device.createBindGroupLayout({entries:entries ?? []}))});
  }
  return {resolved,nearest,key,layout};
}
export function bindResources(device,pipeline,pass,entries,values,bindings,resources,pack,plan = bindingPlan(device,entries,values,bindings)) {
  const groups = new Map();
  for (const entry of entries) {
    const {group,binding,name,type,space} = entry, value = plan.resolved.get(entry);
    let resource;
    if (value instanceof GPUBuffer) resource = {buffer:value};
    else if (value?.buffer instanceof GPUBuffer) resource = value;
    else if (space==='uniform') {
      const data = pack?.(entry) ?? (ArrayBuffer.isView(value) && value.byteLength%16===0 ? value : entry.pack({...values,...(typeof value==='object' ? value : {}),[name]:value}));
      resource = {buffer:resources.uniform(ArrayBuffer.isView(data) ? data : Float32Array.from(data))};
    } else if (type.startsWith('sampler')) resource = value instanceof GPUSampler ? value : resources.sampler(value,type,plan.nearest.has(entry));
    else if (value instanceof GPUTexture) resource = value.createView();
    else if (value instanceof GPUTextureView) resource = value;
    else if (value?.isTexture) resource = resources.image(value);
    else throw new Error(`Missing @group(${group}) @binding(${binding}) ${name}`);
    if (!groups.has(group)) groups.set(group,[]);
    groups.get(group).push({binding,resource});
  }
  for (const [i,entries] of groups) {
    const layout = pipeline.getBindGroupLayout(i);
    pass.setBindGroup(i,device.createBindGroup({layout,entries}));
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
  return {targets:[{format,blend:blendFor(m),writeMask:m.colorWrite===false ? 0 : 15}],primitive,depthStencil,multisample:{count:samples}};
}
