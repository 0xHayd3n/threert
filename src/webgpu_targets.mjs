import {NearestFilter, RepeatWrapping, MirroredRepeatWrapping} from './scene.impl.mjs';
import {pixelBytes, textureLevels, cubeFaces, checkRead, track, releaseCaches} from './programmable_common.mjs';

// WebGPU resolves color automatically, but MSAA depth needs an explicit single-sample pass.
const resolveDepth = `
@group(0) @binding(0) var src: texture_depth_multisampled_2d;
@vertex fn vs(@builtin(vertex_index) i:u32) -> @builtin(position) vec4f {
  return vec4f(vec2f(f32((i<<1u)&2u),f32(i&2u))*2.-1.,0.,1.);
}
@fragment fn fs(@builtin(position) p:vec4f) -> @builtin(frag_depth) f32 {
  let xy = vec2i(p.xy);
  return min(min(textureLoad(src,xy,0),textureLoad(src,xy,1)),min(textureLoad(src,xy,2),textureLoad(src,xy,3)));
}`;

export function webgpuTargets(renderer,ctx,canvasFormat,commands) {
  const {device,domElement:canvas} = renderer, T = GPUTextureUsage, B = GPUBufferUsage;
  const targets = new Map(), images = new Map(), depths = new Map(), samplers = new Map(), resolvers = new Map();
  const sampled = T.RENDER_ATTACHMENT|T.TEXTURE_BINDING;
  let screen;
  function target(rt,face = renderer.getActiveCubeFace(),level = renderer.getActiveMipmapLevel()) {
    if (!rt) {
      const {width,height} = canvas;
      if (width!==screen?.width || height!==screen.height) {
        if (screen) commands.destroy(screen.texture);
        const texture = device.createTexture({size:[width,height],format:'depth24plus-stencil8',usage:T.RENDER_ATTACHMENT});
        screen = {width,height,texture,format:canvasFormat,depthFormat:texture.format,depth:texture.createView(),samples:1};
      }
      return {...screen,view:ctx.getCurrentTexture().createView()};
    }
    const {format,samples,depthTexture:dt,depthBuffer,stencilBuffer,textures} = rt;
    if (!pixelBytes[format] || rt.isDisposed) throw new Error('Invalid WebGPU target');
    const depthFormat = stencilBuffer ? 'depth24plus-stencil8' : dt?.format==='depth32float' ? 'depth32float' : depthBuffer || dt ? 'depth24plus' : null;
    const volume = rt.isWebGL3DRenderTarget, layers = rt.isWebGLCubeRenderTarget ? 6 : rt.depth;
    let item = targets.get(rt);
    if (!item || item.version!==rt.version || item.dt!==dt || (dt && depths.get(dt)!==item.resolvedDepth)) {
      item?.dispose();
      const size = [rt.width,rt.height,layers], owned = [], colors = [], views = new Map();
      const mipLevelCount = 1+Math.floor(Math.log2(Math.max(rt.width,rt.height,volume ? layers : 1)));
      item = track(renderer,targets,rt,{colors,views,owned,version:rt.version,dt},r => {
        for (const texture of owned) commands.destroy(texture);
        for (const t of textures) { images.delete(t); t._cleanup.delete(r.dispose); }
        renderer.info.memory.textures -= textures.length;
      });
      renderer.info.memory.textures += textures.length;
      for (const t of textures) {
        const texture = device.createTexture({label:t.name || '',size,format,mipLevelCount,dimension:volume ? '3d' : '2d',
          usage:sampled|T.COPY_SRC|T.COPY_DST});
        colors.push(texture); owned.push(texture);
        const dimension = t.isCubeTexture ? 'cube' : t.isDataArrayTexture ? '2d-array' : volume ? '3d' : '2d';
        t.onDispose(renderer,item.dispose); images.set(t,{view:texture.createView({dimension})});
      }
      if (dt) {
        let d = depths.get(dt);
        if (d?.version!==dt.version || d.format!==depthFormat) {
          d?.dispose();
          const texture = device.createTexture({size:[rt.width,rt.height],format:depthFormat,usage:sampled});
          d = track(renderer,depths,dt,{format:depthFormat,texture,version:dt.version,view:texture.createView({aspect:'depth-only'}),
            attachment:texture.createView()},r => commands.destroy(r.texture),'textures');
        }
        item.resolvedDepth = d;
      }
    }
    const key = `${face}:${level}`;
    if (item.views.has(key)) return item.views.get(key);
    const width = Math.max(1,rt.width>>level), height = Math.max(1,rt.height>>level);
    function create(format,usage,sampleCount=samples) {
      const texture = device.createTexture({size:[width,height],format,usage,sampleCount}); item.owned.push(texture); return texture;
    }
    const colors = item.colors.map(texture => {
      const msaa = samples>1 ? create(format,T.RENDER_ATTACHMENT).createView() : null;
      // MSAA resolve targets cannot specify a 3D depthSlice. Resolve into a
      // temporary 2D texture and copy to the selected slice before sampling.
      const staging = volume && msaa ? create(format,T.RENDER_ATTACHMENT|T.COPY_SRC,1) : null;
      const view = staging ? staging.createView() : texture.createView({baseMipLevel:level,mipLevelCount:1,
        ...(volume ? {dimension:'3d'} : {dimension:'2d',baseArrayLayer:face,arrayLayerCount:1})});
      return {texture,view,msaa,staging,depthSlice:volume && !msaa ? face : undefined};
    });
    const sub = {width,height,format,samples,colors,depthFormat,face,level,rt};
    if (depthFormat) {
      const resolved = level===0 && item.resolvedDepth;
      if (resolved && samples===1) sub.depth = resolved.attachment;
      else {
        const texture = create(depthFormat,resolved ? sampled : T.RENDER_ATTACHMENT);
        sub.depth = texture.createView();
        if (resolved) { sub.msDepth = texture.createView({aspect:'depth-only'}); sub.resolvedDepth = resolved; }
      }
    }
    item.views.set(key,sub); return sub;
  }
  function begin(enc,t,color,depth,stencil,background) {
    const c = renderer._clear;
    const colorAttachments = (t.colors ?? [t]).map(({view,msaa,depthSlice}) => ({view:msaa ?? view,depthSlice,
      resolveTarget:msaa ? view : undefined,loadOp:color ? 'clear' : 'load',clearValue:renderer._rgba(background),storeOp:'store'}));
    let depthStencilAttachment;
    if (t.depth) {
      depthStencilAttachment = {view:t.depth,depthLoadOp:depth ? 'clear' : 'load',depthClearValue:c.depth,depthStoreOp:'store'};
      if (t.depthFormat.includes('stencil')) Object.assign(depthStencilAttachment,{stencilLoadOp:stencil ? 'clear' : 'load',
        stencilClearValue:c.stencil,stencilStoreOp:'store'});
    }
    return enc.beginRenderPass({colorAttachments,depthStencilAttachment});
  }
  function finish(enc,t) {
    for (const c of t.colors ?? []) {
      if (c.staging) enc.copyTextureToTexture({texture:c.staging},{texture:c.texture,mipLevel:t.level,origin:[0,0,t.face]},[t.width,t.height]);
      if (t.rt.mipmaps && !t.level && !t.rt.isWebGL3DRenderTarget) commands.generateMips(enc,c.texture,t.face);
    }
    if (!t.msDepth) return;
    const format = t.depthFormat;
    let pipeline = resolvers.get(format);
    if (!pipeline) {
      const module = device.createShaderModule({code:resolveDepth});
      pipeline = device.createRenderPipeline({layout:'auto',vertex:{module,entryPoint:'vs'},fragment:{module,entryPoint:'fs',targets:[]},
        depthStencil:{format,depthWriteEnabled:true,depthCompare:'always'}});
      resolvers.set(format,pipeline);
    }
    const attachment = {view:t.resolvedDepth.attachment,depthLoadOp:'clear',depthClearValue:1,depthStoreOp:'store'};
    if (format.includes('stencil')) attachment.stencilReadOnly = true;
    const pass = enc.beginRenderPass({colorAttachments:[],depthStencilAttachment:attachment});
    pass.setPipeline(pipeline); pass.setBindGroup(0,device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:t.msDepth}]}));
    pass.draw(3); pass.end();
  }
  renderer.clear = (color=true,depth=true,stencil=true) => {
    const enc = commands.encoder(), t = target(renderer.getRenderTarget());
    begin(enc,t,color,depth,stencil).end(); finish(enc,t); commands.submit(enc); return renderer;
  };
  // Coordinates follow GL (lower left). When recording a frame the returned
  // promise cannot settle until endFrame() has submitted the copy.
  renderer.readRenderTargetPixels = renderer.readRenderTargetPixelsAsync = async (rt,x,y,w,h,out,face=0,attachment=0) => {
    out = checkRead(rt,x,y,w,h,out,face,attachment);
    const t = target(rt,face,0), row = pixelBytes[t.format]*w, bytesPerRow = Math.ceil(row/256)*256;
    const buffer = device.createBuffer({size:bytesPerRow*h,usage:B.MAP_READ|B.COPY_DST});
    try {
      const enc = commands.encoder();
      enc.copyTextureToBuffer({texture:t.colors[attachment].texture,origin:[x,t.height-y-h,face]}, {buffer,bytesPerRow},[w,h]);
      await commands.submitted(enc); await buffer.mapAsync(GPUMapMode.READ);
      const bytes = new Uint8Array(buffer.getMappedRange()), dst = new Uint8Array(out.buffer,out.byteOffset,out.byteLength);
      for (let i=0;i<h;i++) {
        const offset = (h-1-i)*bytesPerRow, src = bytes.subarray(offset,offset+row);
        if (out instanceof Float32Array && t.format.endsWith('16float')) out.set(new Float16Array(src.buffer,offset,row/2),i*row/2);
        else dst.set(src,i*row);
      }
      return out;
    } finally { buffer.destroy(); }
  };
  function image(t) {
    if (t.isDisposed) throw new Error('Disposed GPU texture');
    let item = t.isDepthTexture ? depths.get(t) : images.get(t);
    if (t.isRenderTargetTexture || t.isDepthTexture) {
      if (!item) throw new Error('Render target must be initialized before sampling');
      return item.view;
    }
    if (item && item.version===t.version && !t.layerUpdates?.size) {
      item.frame = renderer.info.render.frame; return item.view;
    }
    if (t.isCubeTexture) {
      const faces = cubeFaces(t), {width,height,format} = faces[0];
      item?.dispose();
      const texture = device.createTexture({label:t.name || '',size:[width,height,6],format,usage:T.COPY_DST|sampled});
      const view = texture.createView({dimension:'cube'});
      track(renderer,images,t,{texture,view,version:t.version},r => commands.destroy(r.texture),'textures');
      for (const [face,{data,image}] of faces.entries()) {
        const dst = {texture,origin:[0,0,face]};
        if (data) device.queue.writeTexture(dst,data,{bytesPerRow:width*pixelBytes[format]},[width,height]);
        else device.queue.copyExternalImageToTexture({source:image},dst,[width,height]);
      }
      return view;
    }
    const {width=t.image?.width,height=t.image?.height,depth=1} = t;
    const layered = t.isDataArrayTexture || t.isCompressedArrayTexture, dimension = t.isData3DTexture ? '3d' : '2d';
    const {format,levels} = textureLevels(t,(width%4 || height%4) ? [] : renderer.capabilities.compressedTextures);
    const external = !levels[0].data && !t.isDataTexture && !t.isData3DTexture && !t.isDataArrayTexture;
    // Queue writes precede all draws in the submission. Preserve an earlier draw's
    // snapshot on a second update in one frame, but reuse matching allocations across frames.
    const old = item?.texture;
    if (!old || item.frame===renderer.info.render.frame || !levels[0].data || old.format!==format ||
        old.width!==width || old.height!==height || old.depthOrArrayLayers!==depth || old.mipLevelCount!==levels.length) {
      item?.dispose();
      const usage = T.COPY_DST|T.TEXTURE_BINDING|(external ? T.RENDER_ATTACHMENT : 0);
      const texture = device.createTexture({label:t.name || '',size:{width,height,depthOrArrayLayers:depth},dimension,format,mipLevelCount:levels.length,usage});
      const view = texture.createView({dimension:layered ? '2d-array' : dimension});
      item = track(renderer,images,t,{texture,view},r => commands.destroy(r.texture),'textures');
    }
    const {texture} = item;
    if (t.isInstancedSkinAtlas) {
      for (const {start,count} of t.consumeDirtyRanges(item.version ?? 0)) {
        const pixels = t.data.subarray(start*width*4,(start+count)*width*4);
        device.queue.writeTexture({texture,origin:[0,start]},pixels,{bytesPerRow:width*16},[width,count]);
      }
    } else for (const [mipLevel,{width:w,height:h,data,block}] of levels.entries()) {
      const destination = {texture,mipLevel};
      if (block) {
        const cols = Math.ceil(w/4), rows = Math.ceil(h/4);
        device.queue.writeTexture(destination,data,{bytesPerRow:cols*block,rowsPerImage:rows},[4*cols,4*rows,depth]);
      } else if (data) device.queue.writeTexture(destination,data,{bytesPerRow:w*pixelBytes[format],rowsPerImage:h},
        {width:w,height:h,depthOrArrayLayers:depth});
      else if (external) device.queue.copyExternalImageToTexture({source:t.image},destination,[w,h]);
    }
    item.version = t.version; item.frame = renderer.info.render.frame;
    t.clearLayerUpdates?.(); return item.view;
  }
  function sampler(value,type,nonFiltering = false) {
    const wrap = n => n===RepeatWrapping ? 'repeat' : n===MirroredRepeatWrapping ? 'mirror-repeat' : 'clamp-to-edge';
    const desc = value?.isTexture ? {addressModeU:wrap(value.wrapS),addressModeV:wrap(value.wrapT),addressModeW:wrap(value.wrapR),
      minFilter:value.minFilter===NearestFilter ? 'nearest' : 'linear',magFilter:value.magFilter===NearestFilter ? 'nearest' : 'linear'} : {...value};
    if (value?.isRenderTargetTexture && !value.generateMipmaps) desc.lodMaxClamp = 0;
    if (nonFiltering) Object.assign(desc,{minFilter:'nearest',magFilter:'nearest',mipmapFilter:'nearest',maxAnisotropy:1});
    if (type==='sampler_comparison') desc.compare ??= 'less-equal';
    const key = JSON.stringify(desc);
    if (!samplers.has(key)) samplers.set(key,device.createSampler(desc));
    return samplers.get(key);
  }
  return {target,begin,finish,image,sampler,dispose() {
    releaseCaches(targets,images,depths); samplers.clear(); resolvers.clear(); screen?.texture.destroy();
  }};
}
