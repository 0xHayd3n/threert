import {createCapabilities, RendererSettings} from './renderer_common.mjs';
import {bcFormats,track,releaseCaches,standardUniforms,attributesFor,programmableDraws} from './programmable_common.mjs';
import {webgpuTargets} from './webgpu_targets.mjs';
import {pipelineState,reflectBindings,bindingPlan,bindResources} from './webgpu_bindings.mjs';

// Queue writes precede the whole submission. For repeated writes to the same buffer
// within a frame use an ordered copy, so earlier passes see their own data.
function commandStream(renderer) {
  const {device} = renderer, B = GPUBufferUsage, deferred = [], afterSubmit = [];
  let active, pending = false;
  function flush(enc) {
    device.queue.submit([enc.finish()]); pending = false;
    for (const item of deferred.splice(0)) item.destroy();
    for (const resolve of afterSubmit.splice(0)) resolve();
  }
  renderer.beginFrame = () => {
    RendererSettings.prototype.beginFrame.call(renderer);
    active = device.createCommandEncoder(); return renderer;
  };
  renderer.endFrame = () => {
    RendererSettings.prototype.endFrame.call(renderer);
    const enc = active; active = null; flush(enc); return renderer;
  };
  renderer.writeBuffer = (buffer,data,offset=0) => {
    if (!active) return device.queue.writeBuffer(buffer,offset,data);
    const bytes = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer,data.byteOffset,data.byteLength) : new Uint8Array(data);
    if (bytes.length%4) throw new RangeError('GPU buffer writes require 4-byte alignment');
    const stage = device.createBuffer({size:bytes.length,usage:B.COPY_SRC,mappedAtCreation:true});
    new Uint8Array(stage.getMappedRange()).set(bytes); stage.unmap();
    active.copyBufferToBuffer(stage,0,buffer,offset,bytes.length); deferred.push(stage);
  };
  return {
    encoder() { pending = true; return active ?? device.createCommandEncoder(); },
    submit(enc) { if (!active) flush(enc); },
    submitted(enc) { if (active) return new Promise(resolve => afterSubmit.push(resolve)); flush(enc); },
    // A later draw can replace attributes or textures referenced earlier in the
    // same automatic render, not just between explicit beginFrame/endFrame calls.
    destroy(item) { if (active || pending) deferred.push(item); else item.destroy(); },
    dispose() { for (const item of deferred) item.destroy(); for (const resolve of afterSubmit) resolve(); }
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
function sourceFor(renderer,material,colored,dashed) {
  const family = material.isShaderMaterial ? renderer.shaderFamilies.match(material) : null;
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
function vertexLayout(draw,source) {
  const {material} = draw, attrs = attributesFor(draw);
  let specs = material.vertexLayout ?? source.family?.vertexLayout;
  if (typeof specs==='function') specs = specs(material,draw.geometry);
  if (!specs) {
    // Ignore fragment inputs and vertex outputs. Match by name first; fall back to
    // declaration order for conventional @location(0) p shorthand.
    const args = /@vertex\s+fn\s+\w+\s*\(([\s\S]*?)\)\s*->/.exec(source.vertex)?.[1] ?? '';
    let inputs = args;
    for (const [,type] of args.matchAll(/:\s*(\w+)/g)) {
      const body = new RegExp(`struct\\s+${type}\\s*\\{([^}]*)\\}`).exec(source.vertex)?.[1];
      if (body) inputs += body;
    }
    specs = [...inputs.matchAll(/@location\s*\(\s*(\d+)\s*\)\s*(\w+)\s*:\s*([\w<>]+)/g)].map(([,i,key,type]) =>
      ({name:attrs[key] ? key : Object.keys(attrs)[+i],location:+i,type}));
  }
  return specs.map((desc,i) => {
    const {name,format,offset=0} = desc, attr = attrs[name];
    if (!attr) throw new Error(`Missing GPU vertex attribute ${name}`);
    const location = desc.location ?? desc.shaderLocation ?? i;
    const instance = attr.isInstancedBufferAttribute || name==='instanceMatrix' || name==='instanceColor';
    const stepMode = desc.stepMode ?? (instance ? 'instance' : 'vertex');
    const matrix = attr.itemSize===16, n = matrix ? 4 : attr.itemSize;
    const integer = /(?:[ui]32>|[ui]$|^[ui]32$)/.test(desc.type ?? '');
    let array = attr.array;
    // Normalize integer attributes exactly like vertexAttribPointer, including
    // unsupported 3-byte formats. meshPerAttribute is emulated by repeating rows.
    if (!format && !(array instanceof Float32Array)) {
      const signed = array.constructor.name.startsWith('Int');
      if (integer && !attr.normalized) array = (signed ? Int32Array : Uint32Array).from(array);
      else {
        const max = 2**(8*array.BYTES_PER_ELEMENT-Number(signed))-1;
        array = Float32Array.from(array,v => attr.normalized ? Math.max(-1,v/max) : v);
      }
    }
    if (attr.meshPerAttribute>1) {
      const repeated = new array.constructor(array.length*attr.meshPerAttribute);
      const stride = attr.itemSize;
      for (let j=0;j<repeated.length;j++) repeated[j] = array[Math.floor(j/(stride*attr.meshPerAttribute))*stride+j%stride];
      array = repeated;
    }
    const scalar = array instanceof Float32Array ? 'float32' : array instanceof Int32Array ? 'sint32' : 'uint32';
    const arrayStride = desc.arrayStride ?? attr.itemSize*array.BYTES_PER_ELEMENT;
    const attributes = Array.from({length:matrix ? 4 : 1},(_,j) => ({shaderLocation:location+j,offset:offset+j*16,
      format:format ?? scalar+(n===1 ? '' : 'x'+n)}));
    return {name,attr,array,layout:{stepMode,arrayStride,attributes}};
  });
}
export function webgpuProgrammable(renderer,ctx,format) {
  const {device} = renderer, B = GPUBufferUsage;
  renderer.capabilities = createCapabilities('webgpu',{timestampQuery:device.features.has('timestamp-query'),
    compressedTextures:device.features.has('texture-compression-bc') ? [...bcFormats] : [],maxTextureSize:device.limits.maxTextureDimension2D,
    maxArrayLayers:device.limits.maxTextureArrayLayers,maxAnisotropy:16});
  const commands = commandStream(renderer), targets = webgpuTargets(renderer,ctx,format,commands);
  const geometries = new Map(), programs = new Map(), compute = new Map(), uniforms = [], storage = new Set();
  let frame = -1, next = 0;
  function uniform(data) {
    if (frame!==renderer.info.render.frame) { frame = renderer.info.render.frame; next = 0; }
    let buffer = uniforms[next];
    if (!buffer || buffer.size<data.byteLength) {
      if (buffer) commands.destroy(buffer);
      uniforms[next] = buffer = device.createBuffer({size:Math.ceil(data.byteLength/16)*16,usage:B.UNIFORM|B.COPY_DST});
    }
    next++; device.queue.writeBuffer(buffer,0,data); return buffer;
  }
  const resources = {uniform,image:targets.image,sampler:targets.sampler};
  renderer.createStorageBuffer = (byteLength,extraUsage=0) => {
    if (!Number.isSafeInteger(byteLength) || byteLength<1) throw new RangeError('Invalid storage buffer length');
    const buffer = device.createBuffer({size:Math.ceil(byteLength/4)*4,usage:B.STORAGE|B.COPY_SRC|B.COPY_DST|extraUsage});
    storage.add(buffer); renderer.info.memory.buffers++; return buffer;
  };
  renderer.dispatchCompute = ({wgsl,entryPoint='main',bindings,workgroups=[1,1,1]}) => {
    const key = entryPoint+'\n'+wgsl;
    let item = compute.get(key);
    if (!item) {
      const module = device.createShaderModule({code:wgsl});
      compute.set(key,item = {module,pipelines:new Map(),entries:reflectBindings(wgsl)});
    }
    const plan = bindingPlan(device,item.entries,{},bindings);
    let pipeline = item.pipelines.get(plan.key);
    if (!pipeline) {
      pipeline = device.createComputePipeline({layout:plan.layout(true),compute:{module:item.module,entryPoint}});
      item.pipelines.set(plan.key,pipeline);
    }
    if (!renderer._inFrame) next = 0;
    const enc = commands.encoder(), pass = enc.beginComputePass();
    try {
      pass.setPipeline(pipeline); bindResources(device,pipeline,pass,item.entries,{},bindings,resources,null,plan);
      pass.dispatchWorkgroups(...workgroups);
    } finally { pass.end(); }
    commands.submit(enc);
  };
  function upload(g,key,attr,array,usage) {
    let geo = geometries.get(g);
    if (!geo) geo = track(renderer,geometries,g,{buffers:new Map()},r => {
      for (const item of r.buffers.values()) commands.destroy(item.buffer);
      renderer.info.memory.buffers -= r.buffers.size;
    },'geometries');
    // Different InstancedMesh objects may share the same BufferGeometry while
    // owning independent instanceMatrix/instanceColor streams.
    if (key==='instanceMatrix' || key==='instanceColor') key = attr;
    const old = geo.buffers.get(key);
    const currentFrame = renderer.info.render.frame;
    if (old?.attr===attr && old.type===array.constructor && old.bytes===array.byteLength) {
      if (old.version===attr.version) { old.frame=currentFrame; return old.buffer; }
      // Never mutate a buffer referenced by an earlier pass in this submission.
      // A missed version, conversion or unaligned span requires a full refresh.
      if (old.frame!==currentFrame && array.byteLength && array.byteLength%4===0) {
        const ranges = array===attr.array && old.version+1===attr.version && attr.updateRanges;
        const size = array.BYTES_PER_ELEMENT;
        if (ranges?.length && ranges.every(({start,count}) => start>=0 && count>0 && start+count<=array.length &&
            start*size%4===0 && count*size%4===0)) {
          for (const {start,count} of ranges) device.queue.writeBuffer(old.buffer,start*size,array,start,count);
        } else device.queue.writeBuffer(old.buffer,0,array);
        old.frame=currentFrame; old.version=attr.version; return old.buffer;
      }
    }
    const buffer = device.createBuffer({size:Math.max(4,Math.ceil(array.byteLength/4)*4),usage:usage|B.COPY_DST,mappedAtCreation:true});
    new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(array.buffer,array.byteOffset,array.byteLength)); buffer.unmap();
    if (old) commands.destroy(old.buffer); else renderer.info.memory.buffers++;
    geo.buffers.set(key,{buffer,attr,version:attr.version,type:array.constructor,bytes:array.byteLength,frame:currentFrame}); return buffer;
  }
  function program(m,g) {
    const colored = !!(m.vertexColors && g.attributes.color), dashed = !!m.isLineDashedMaterial;
    let p = programs.get(m);
    if (p && p.version===m.version && p.family===(m.isShaderMaterial ? renderer.shaderFamilies.match(m) : null) &&
        p.map===!!m.map && p.colored===colored && p.dashed===dashed) return p;
    p?.dispose();
    const source = sourceFor(renderer,m,colored,dashed), {vertex,fragment,code} = source;
    const vs = device.createShaderModule({code:vertex}), fs = vertex===fragment ? vs : device.createShaderModule({code:fragment});
    return track(renderer,programs,m,{...source,vs,fs,version:m.version,map:!!m.map,colored,dashed,pipelines:new Map(),entries:reflectBindings(code)},r => {
      for (const pipe of r.pipelines.values()) renderer.info.programs.splice(renderer.info.programs.indexOf(pipe),1);
    });
  }
  function draw(pass,t,f,settings,scene,camera) {
    programmableDraws(f,settings,scene,camera,d => {
      const {material:m,object,geometry:g,topology,start,count,instanceCount} = d, p = program(m,g);
      const attrs = vertexLayout(d,p), buffers = attrs.map(a => a.layout);
      const {targets,primitive,depthStencil,multisample} = pipelineState(m,topology,t,!!g.index);
      if (camera.flipWinding) primitive.frontFace = 'cw';
      if (t.colors?.length>1) {
        const state = targets[0];
        p.outputs ??= fragmentOutputs(p.fragment,m.fragmentEntryPoint);
        for (let i=0;i<t.colors.length;i++) targets[i] = p.outputs.has(i) ? state : {format:t.format,writeMask:0};
      }
      const values = {...standardUniforms(object,camera,m,false,settings,scene),...m.uniforms,...d.uniforms}, bindings = m.bindings ?? p.family?.bindings;
      const plan = bindingPlan(device,p.entries,values,bindings);
      const key = JSON.stringify([buffers,targets,primitive,depthStencil,multisample,plan.key]);
      let pipeline = p.pipelines.get(key);
      if (!pipeline) {
        pipeline = device.createRenderPipeline({layout:plan.layout(),vertex:{module:p.vs,buffers,entryPoint:m.vertexEntryPoint},
          fragment:{module:p.fs,targets,entryPoint:m.fragmentEntryPoint},primitive,depthStencil,multisample});
        p.pipelines.set(key,pipeline); renderer.info.programs.push(pipeline);
      }
      pass.setPipeline(pipeline);
      if (m.stencilWrite && t.depthFormat?.includes('stencil')) pass.setStencilReference(m.stencilRef);
      for (const [i,{name,attr,array}] of attrs.entries()) pass.setVertexBuffer(i,upload(g,name,attr,array,B.VERTEX));
      const pack = m.packUniforms ?? p.family?.packUniforms;
      bindResources(device,pipeline,pass,p.entries,values,bindings,resources,
        pack && (entry => pack(m.uniforms,{...d,camera,scene,renderer:settings,values,entry})),plan);
      if (g.index) {
        const a = g.index.array;
        const short = a instanceof Uint16Array && !primitive.stripIndexFormat;
        pass.setIndexBuffer(upload(g,null,g.index,short || a instanceof Uint32Array ? a : Uint32Array.from(a),B.INDEX),short ? 'uint16' : 'uint32');
        if (d.indirect) {
          const {buffer,offset,count:commands} = d.indirect;
          for (let i=0;i<commands;i++) pass.drawIndexedIndirect(buffer,offset+20*i);
          f.info.indirectDraws += commands;
        } else pass.drawIndexed(count,instanceCount,start);
      } else pass.draw(count,instanceCount,start);
    });
  }
  return {commands,targets,draw,dispose() {
    releaseCaches(programs,geometries); targets.dispose();
    for (const b of [...uniforms,...storage]) b.destroy();
    renderer.info.memory.buffers -= storage.size;
    storage.clear(); compute.clear(); commands.dispose();
  }};
}
