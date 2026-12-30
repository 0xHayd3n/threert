// Only RenderTarget users need GPU attachments, depth resolves and readback.
// Inject renderer-local caches so this leaf does not import the renderer graph.
// WebGPU resolves color automatically, but MSAA depth needs an explicit single-sample pass.
const resolveDepth = reduce => `
@group(0) @binding(0) var src: texture_depth_multisampled_2d;
@vertex fn vs(@builtin(vertex_index) i:u32) -> @builtin(position) vec4f {
  return vec4f(vec2f(f32((i<<1u)&2u),f32(i&2u))*2.-1.,0.,1.);
}
@fragment fn fs(@builtin(position) p:vec4f) -> @builtin(frag_depth) f32 {
  let xy = vec2i(p.xy);
  return ${reduce}(${reduce}(textureLoad(src,xy,0),textureLoad(src,xy,1)),${reduce}(textureLoad(src,xy,2),textureLoad(src,xy,3)));
}`;
const mipBlitWGSL = `
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
struct V { @builtin(position) p: vec4f, @location(0) uv: vec2f }
@vertex fn vs(@builtin(vertex_index) i: u32) -> V {
  let xy = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return V(vec4f(xy * 2. - 1., 0., 1.), vec2f(xy.x, 1. - xy.y));
}
@fragment fn fs(v: V) -> @location(0) vec4f { return textureSample(src, samp, v.uv); }`;

export function webgpuOffscreen({renderer,commands,images,depths,releaseImage,track,identify,pixelBytes,checkRead,DataUtils}) {
  const {device,reversedDepthBuffer:reverse} = renderer, T = GPUTextureUsage, B = GPUBufferUsage;
  const sampled = T.RENDER_ATTACHMENT|T.TEXTURE_BINDING;
  const targets = new Map(), resolvers = new Map(), mipPipelines = new Map();
  let resolveLayout, resolvePipelineLayout, mipLayout, mipPipelineLayout, mipModule, mipLinear;
  function blitRenderTargetMips(enc,texture,face) {
    if (commands.generateMips) return commands.generateMips(enc,texture,face);
    if (!mipLayout) {
      mipLayout = device.createBindGroupLayout({entries:[
        {binding:0,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:'float'}},
        {binding:1,visibility:GPUShaderStage.FRAGMENT,sampler:{type:'filtering'}}
      ]});
      mipPipelineLayout = device.createPipelineLayout({bindGroupLayouts:[mipLayout]});
      mipModule = device.createShaderModule({code:mipBlitWGSL});
      mipLinear = device.createSampler({magFilter:'linear',minFilter:'linear'});
    }
    let pipe = mipPipelines.get(texture.format);
    if (!pipe) {
      pipe = device.createRenderPipeline({layout:mipPipelineLayout,vertex:{module:mipModule,entryPoint:'vs'},
        fragment:{module:mipModule,entryPoint:'fs',targets:[{format:texture.format}]}});
      mipPipelines.set(texture.format,pipe);
    }
    const viewOf = mip => texture.createView({dimension:'2d',baseArrayLayer:face,arrayLayerCount:1,baseMipLevel:mip,mipLevelCount:1});
    for (let i=1;i<texture.mipLevelCount;i++) {
      const pass = enc.beginRenderPass({colorAttachments:[{view:viewOf(i),loadOp:'clear',storeOp:'store'}]});
      pass.setPipeline(pipe);
      pass.setBindGroup(0,device.createBindGroup({layout:mipLayout,entries:[{binding:0,resource:viewOf(i-1)},{binding:1,resource:mipLinear}]}));
      pass.draw(3); pass.end();
    }
  }
  function target(rt,face,level) {
    const {format,samples,depthTexture:dt,depthBuffer,stencilBuffer,textures} = rt;
    if ((textures.length && !textures.every(t => pixelBytes[t.format || format])) || rt.isDisposed) throw new Error('Invalid WebGPU target');
    const floatDepth = dt?.format==='depth32float' || (reverse && (!dt || dt.format==='depth'));
    const depthFormat = stencilBuffer ? 'depth24plus-stencil8' : !depthBuffer && !dt ? null : floatDepth ? 'depth32float' : 'depth24plus';
    const volume = rt.isWebGL3DRenderTarget, layers = rt.isWebGLCubeRenderTarget ? 6 : rt.depth;
    const arrayedDepth = !!(dt && rt.isWebGLArrayRenderTarget && layers>1);
    let item = targets.get(rt);
    if (!item || item.version!==rt.version || item.dt!==dt || (dt && depths.get(dt)!==item.resolvedDepth)) {
      item?.dispose();
      const size = [rt.width,rt.height,layers], owned = [], colors = [], attachments = [], views = new Map();
      const mipLevelCount = 1+Math.floor(Math.log2(Math.max(rt.width,rt.height,volume ? layers : 1)));
      item = track(renderer,targets,rt,{colors,views,owned,version:rt.version,dt},r => {
        // The sampled views are distinct from the per-face render attachments.
        // Borrowed depth stays live until its owner releases it via releaseImage.
        if (r.resolvedDepth && rt.ownsDepthTexture) commands.invalidateResource(r.resolvedDepth.view);
        for (const image of attachments) {
          commands.invalidateResource(image.view);
          if (images.get(image.source)===image) images.delete(image.source);
          image.source._cleanup.delete(r.dispose);
        }
        for (const texture of owned) commands.destroy(texture);
        renderer.info.memory.textures -= attachments.length;
      });
      renderer.info.memory.textures += textures.length;
      for (const t of textures) {
        const fmt = t.format || format;
        const texture = device.createTexture({label:t.name || '',size,format:fmt,mipLevelCount,dimension:volume ? '3d' : '2d',
          usage:sampled|T.COPY_SRC|T.COPY_DST});
        colors.push({texture,format:fmt,clearValue:t.clearValue}); owned.push(texture);
        const dimension = t.isCubeTexture ? 'cube' : t.isDataArrayTexture ? '2d-array' : volume ? '3d' : '2d';
        const image = {source:t,view:identify(texture.createView({dimension}))};
        attachments.push(image); images.set(t,image); t.onDispose(renderer,item.dispose);
      }
      if (dt) {
        let d = depths.get(dt);
        if (d?.version!==dt.version || d.format!==depthFormat || d.layers!==(arrayedDepth ? layers : 1)) {
          d?.dispose();
          const dLayers = arrayedDepth ? layers : 1;
          const texture = device.createTexture({label:dt.name || '',size:arrayedDepth ? [rt.width,rt.height,dLayers] : [rt.width,rt.height],
            format:depthFormat,usage:sampled|T.COPY_SRC|T.COPY_DST});
          const view = identify(texture.createView(arrayedDepth ? {dimension:'2d-array',aspect:'depth-only'} : {aspect:'depth-only'}));
          const layerViews = arrayedDepth ? Array.from({length:dLayers},(_,i) =>
            texture.createView({dimension:'2d',baseArrayLayer:i,arrayLayerCount:1})) : null;
          d = track(renderer,depths,dt,{format:depthFormat,layers:dLayers,texture,version:dt.version,view,
            attachment:arrayedDepth ? layerViews[0] : texture.createView(),layerViews},releaseImage,'textures');
        }
        item.resolvedDepth = d;
      }
    }
    const key = `${face}:${level}`;
    if (item.views.has(key)) return item.views.get(key);
    const width = Math.max(1,rt.width>>level), height = Math.max(1,rt.height>>level);
    function create(fmt,usage,sampleCount=samples) {
      const texture = device.createTexture({size:[width,height],format:fmt,usage,sampleCount}); item.owned.push(texture); return texture;
    }
    const colors = item.colors.map(({texture,format:fmt,clearValue}) => {
      const msaa = samples>1 ? create(fmt,T.RENDER_ATTACHMENT).createView() : null;
      // MSAA resolve targets cannot specify a 3D depthSlice. Resolve into a
      // temporary 2D texture and copy to the selected slice before sampling.
      const staging = volume && msaa ? create(fmt,T.RENDER_ATTACHMENT|T.COPY_SRC,1) : null;
      const view = staging ? staging.createView() : texture.createView({baseMipLevel:level,mipLevelCount:1,
        ...(volume ? {dimension:'3d'} : {dimension:'2d',baseArrayLayer:face,arrayLayerCount:1})});
      return {texture,format:fmt,clearValue,view,msaa,staging,depthSlice:volume && !msaa ? face : undefined};
    });
    const formatKey = colors.length===1 ? colors[0].format : colors.map(c => c.format).join(',');
    const sub = {width,height,format:colors[0]?.format ?? format,formatKey,samples,colors,depthFormat,face,level,rt};
    if (depthFormat) {
      const resolved = level===0 && item.resolvedDepth;
      if (resolved && samples===1) {
        sub.depth = resolved.layerViews ? resolved.layerViews[face] : resolved.attachment;
        sub.depthView = resolved.layerViews ? resolved.texture.createView({dimension:'2d',aspect:'depth-only',baseArrayLayer:face,arrayLayerCount:1}) : resolved.view;
      } else {
        const texture = create(depthFormat,sampled);
        sub.depth = texture.createView();
        sub.depthView = depthFormat.includes('stencil') ? texture.createView({aspect:'depth-only'}) : sub.depth;
        if (resolved) { sub.msDepth = sub.depthView; sub.resolvedDepth = resolved; }
      }
    }
    item.views.set(key,sub); return sub;
  }
  function finish(enc,t,skipDepthResolve = false) {
    for (const c of t.colors ?? []) {
      if (c.staging) enc.copyTextureToTexture({texture:c.staging},{texture:c.texture,mipLevel:t.level,origin:[0,0,t.face]},[t.width,t.height]);
      if (t.rt.mipmaps && !t.level && !t.rt.isWebGL3DRenderTarget) blitRenderTargetMips(enc,c.texture,t.face);
    }
    if (skipDepthResolve || !t.msDepth || t.rt.resolveDepthBuffer === false) return;
    const format = t.depthFormat;
    let pipeline = resolvers.get(format);
    if (!pipeline) {
      if (!resolveLayout) {
        resolveLayout = device.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.FRAGMENT,
          texture:{sampleType:'depth',multisampled:true}}]});
        resolvePipelineLayout = device.createPipelineLayout({bindGroupLayouts:[resolveLayout]});
      }
      const module = device.createShaderModule({code:resolveDepth(reverse ? 'max' : 'min')});
      pipeline = device.createRenderPipeline({layout:resolvePipelineLayout,vertex:{module,entryPoint:'vs'},fragment:{module,entryPoint:'fs',targets:[]},
        depthStencil:{format,depthWriteEnabled:true,depthCompare:'always'}});
      resolvers.set(format,pipeline);
    }
    const attachment = {view:t.resolvedDepth.attachment,depthLoadOp:'clear',depthClearValue:reverse ? 0 : 1,depthStoreOp:'store'};
    if (format.includes('stencil')) attachment.stencilReadOnly = true;
    const timestampWrites = commands.timestampWrites?.('depth-resolve');
    const pass = enc.beginRenderPass(timestampWrites ? {colorAttachments:[],depthStencilAttachment:attachment,timestampWrites} :
      {colorAttachments:[],depthStencilAttachment:attachment});
    pass.setPipeline(pipeline);
    t.resolveGroup ??= device.createBindGroup({layout:resolveLayout,entries:[{binding:0,resource:t.msDepth}]});
    pass.setBindGroup(0,t.resolveGroup);
    pass.draw(3); pass.end();
  }
  // Coordinates follow GL (lower left). When recording a frame the returned
  // promise cannot settle until endFrame() has submitted the copy.
  const read = async (rt,x,y,w,h,out,face=0,attachment=0) => {
    out = checkRead(rt,x,y,w,h,out,face,attachment);
    const t = target(rt,face,0), col = t.colors[attachment], fmt = col.format || t.format, row = pixelBytes[fmt]*w, bytesPerRow = Math.ceil(row/256)*256;
    const buffer = device.createBuffer({size:bytesPerRow*h,usage:B.MAP_READ|B.COPY_DST});
    try {
      const enc = commands.encoder();
      enc.copyTextureToBuffer({texture:col.texture,origin:[x,t.height-y-h,face]}, {buffer,bytesPerRow},[w,h]);
      await commands.submitted(enc); await buffer.mapAsync(GPUMapMode.READ);
      const bytes = new Uint8Array(buffer.getMappedRange()), dst = new Uint8Array(out.buffer,out.byteOffset,out.byteLength);
      for (let i=0;i<h;i++) {
        const offset = (h-1-i)*bytesPerRow, src = bytes.subarray(offset,offset+row);
        if (out instanceof Float32Array && fmt.endsWith('16float')) {
          if (typeof Float16Array !== 'undefined') out.set(new Float16Array(src.buffer,offset,row/2),i*row/2);
          else {
            const words = new Uint16Array(src.buffer,offset,row/2);
            for (let j=0;j<words.length;j++) out[i*words.length+j] = DataUtils.fromHalfFloat(words[j]);
          }
        } else dst.set(src,i*row);
      }
      return out;
    } finally { buffer.destroy(); }
  };
  return {target,finish,read,targets};
}
