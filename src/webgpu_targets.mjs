import {NearestFilter, LinearFilter, LinearMipmapLinearFilter, RepeatWrapping, MirroredRepeatWrapping} from './scene.impl.mjs';
import {NearestMipmapNearestFilter, NearestMipmapLinearFilter, LinearMipmapNearestFilter} from './three_constants.mjs';
import {pixelBytes, textureLevels, cubeFaces, checkRead, track, releaseCaches} from './programmable_common.mjs';
import {identify} from './webgpu_bindings.mjs';
import {DataUtils} from './three_core_utils.mjs';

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

// 2x2 box-filter mipmap chain for uncompressed CPU byte/float textures so WebGPU
// matches WebGL2 gl.generateMipmap() without breaking open render passes.
function generateCpuMipLevels(baseData,width,height,depth,format) {
  const channels = format==='rgba8unorm' || format==='rgba32float' ? 4 : format==='r8unorm' || format==='r32float' ? 1 : 0;
  const isU8 = format==='rgba8unorm' || format==='r8unorm';
  const isF32 = format==='rgba32float' || format==='r32float';
  if (!channels || (!isU8 && !isF32) || (width<=1 && height<=1)) return [{width,height,data:baseData}];
  const levels = [{width,height,data:baseData}];
  let prev = baseData, pw = width, ph = height;
  while (pw>1 || ph>1) {
    const nw = Math.max(1,pw>>1), nh = Math.max(1,ph>>1);
    const next = isU8 ? new Uint8Array(nw*nh*depth*channels) : new Float32Array(nw*nh*depth*channels);
    const prevLayer = pw*ph*channels, nextLayer = nw*nh*channels;
    for (let z=0;z<depth;z++) {
      const po = z*prevLayer, no = z*nextLayer;
      for (let y=0;y<nh;y++) {
        const sy0 = Math.min(ph-1,y*2), sy1 = Math.min(ph-1,sy0+1);
        const r0 = po + sy0*pw*channels, r1 = po + sy1*pw*channels;
        const dstRow = no + y*nw*channels;
        for (let x=0;x<nw;x++) {
          const sx0 = Math.min(pw-1,x*2), sx1 = Math.min(pw-1,sx0+1);
          const i00 = r0+sx0*channels, i10 = r0+sx1*channels, i01 = r1+sx0*channels, i11 = r1+sx1*channels;
          const di = dstRow+x*channels;
          if (isU8) {
            for (let c=0;c<channels;c++) next[di+c] = (prev[i00+c]+prev[i10+c]+prev[i01+c]+prev[i11+c]+2)>>2;
          } else {
            for (let c=0;c<channels;c++) next[di+c] = (prev[i00+c]+prev[i10+c]+prev[i01+c]+prev[i11+c])*0.25;
          }
        }
      }
    }
    levels.push({width:nw,height:nh,data:next});
    prev = next; pw = nw; ph = nh;
  }
  return levels;
}

export function webgpuTargets(renderer,ctx,canvasFormat,commands) {
  const {device,domElement:canvas} = renderer, T = GPUTextureUsage, B = GPUBufferUsage;
  const targets = new Map(), images = new Map(), depths = new Map(), samplers = new Map(), resolvers = new Map(), mipPipelines = new Map();
  const sampled = T.RENDER_ATTACHMENT|T.TEXTURE_BINDING;
  const reverse = renderer.reversedDepthBuffer;
  const screenDepth = reverse ? 'depth32float' : 'depth24plus-stencil8';
  let screen, resolveLayout, resolvePipelineLayout, mipLayout, mipPipelineLayout, mipModule, mipLinear;
  let mipCanvases = null, textureSamplers = new WeakMap(), descriptorSamplers = new WeakMap();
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
  function releaseImage(item) {
    commands.invalidateResource(item.view); commands.destroy(item.texture);
  }
  function target(rt,face = renderer.getActiveCubeFace(),level = renderer.getActiveMipmapLevel()) {
    if (!rt) {
      const {width,height} = canvas;
      if (width!==screen?.width || height!==screen.height) {
        if (screen) commands.destroy(screen.texture);
        const texture = device.createTexture({size:[width,height],format:screenDepth,usage:sampled});
        screen = {width,height,texture,format:canvasFormat,depthFormat:texture.format,depth:texture.createView(),
          depthView:texture.createView({aspect:'depth-only'}),samples:1};
      }
      return {...screen,view:ctx.getCurrentTexture().createView()};
    }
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
  function begin(enc,t,color,depth,stencil,background,label,clearOverride,storeOpts) {
    const c = renderer._clear;
    const baseClear = clearOverride ? clearOverride.rgba : renderer._rgba(background);
    const depthVal = clearOverride?.depthVal ?? c.depth;
    const stencilVal = clearOverride?.stencilVal ?? c.stencil;
    const discardMsaa = !!storeOpts?.discardMsaa;
    const discardDepth = !!storeOpts?.discardDepth;
    const colorAttachments = (t.colors ?? [t]).map(({view,msaa,depthSlice,clearValue},i) => ({view:msaa ?? view,depthSlice,
      resolveTarget:msaa ? view : undefined,loadOp:color ? 'clear' : 'load',
      clearValue:clearValue ?? (i===0 ? baseClear : [0,0,0,0]),storeOp:msaa && discardMsaa ? 'discard' : 'store'}));
    let depthStencilAttachment;
    if (t.depth) {
      depthStencilAttachment = {view:t.depth,depthLoadOp:depth ? 'clear' : 'load',depthClearValue:depthVal,
        depthStoreOp:discardDepth ? 'discard' : 'store'};
      if (t.depthFormat.includes('stencil')) Object.assign(depthStencilAttachment,{stencilLoadOp:stencil ? 'clear' : 'load',
        stencilClearValue:stencilVal,stencilStoreOp:discardDepth ? 'discard' : 'store'});
    }
    const timestampWrites = commands.timestampWrites?.(label || (t.rt ? t.rt.texture?.name || 'target' : 'screen'));
    return enc.beginRenderPass(timestampWrites ? {colorAttachments,depthStencilAttachment,timestampWrites} : {colorAttachments,depthStencilAttachment});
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
  renderer.clear = (color=true,depth=true,stencil=true) => {
    const enc = commands.encoder(), t = target(renderer.getRenderTarget());
    begin(enc,t,color,depth,stencil,undefined,'clear').end(); finish(enc,t,true); commands.submit(enc); return renderer;
  };
  // Coordinates follow GL (lower left). When recording a frame the returned
  // promise cannot settle until endFrame() has submitted the copy.
  renderer.readRenderTargetPixels = renderer.readRenderTargetPixelsAsync = async (rt,x,y,w,h,out,face=0,attachment=0) => {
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
  function imageEntry(t) {
    return t.isDepthTexture ? depths.get(t) : images.get(t);
  }
  function image(t) {
    if (t.isDisposed) throw new Error('Disposed GPU texture');
    const item = t.isDepthTexture ? depths.get(t) : images.get(t);
    if (t.isRenderTargetTexture || t.isDepthTexture) {
      if (!item) throw new Error('Render target must be initialized before sampling');
      return item.view;
    }
    const frame = renderer.info.render.frame;
    if (item && item.version===t.version && item.image===t.image && !t.layerUpdates?.size) {
      if (item.frame!==frame) item.frame = frame;
      return item.view;
    }
    return uploadImage(t,item,frame);
  }
  function uploadImage(t,item,frame) {
    if (t.isCubeTexture) {
      const faces = cubeFaces(t), {width,height,format} = faces[0];
      item?.dispose();
      const texture = device.createTexture({label:t.name || '',size:[width,height,6],format,usage:T.COPY_DST|sampled});
      const view = identify(texture.createView({dimension:'cube'}));
      track(renderer,images,t,{texture,view,version:t.version,image:t.image,frame},releaseImage,'textures');
      for (const [face,{data,image}] of faces.entries()) {
        const dst = {texture,origin:[0,0,face]};
        if (data) device.queue.writeTexture(dst,data,{bytesPerRow:width*pixelBytes[format]},[width,height]);
        else device.queue.copyExternalImageToTexture({source:image},dst,[width,height]);
      }
      return view;
    }
    const {width=t.image?.width,height=t.image?.height,depth=1} = t;
    const layered = t.isDataArrayTexture || t.isCompressedArrayTexture, dimension = t.isData3DTexture ? '3d' : '2d';
    const parsed = textureLevels(t,(width%4 || height%4) ? [] : renderer.capabilities.compressedTextures);
    const format = parsed.format;
    let levels = parsed.levels;
    const external = !levels[0].data && !t.isDataTexture && !t.isData3DTexture && !t.isDataArrayTexture;
    const canGenMips = !t.isCompressedTexture && !!t.generateMipmaps && !t.isData3DTexture && !t.isInstancedSkinAtlas &&
      levels.length===1 && (width>1 || height>1);
    const externalMips = canGenMips && external && typeof OffscreenCanvas!=='undefined';
    if (canGenMips && levels[0].data) levels = generateCpuMipLevels(levels[0].data,width,height,depth,format);
    const mipLevelCount = externalMips ? 1+Math.floor(Math.log2(Math.max(width,height))) : levels.length;
    // Queue writes precede all draws in the submission. Preserve an earlier draw's
    // snapshot on a second update in one frame, but reuse matching allocations across frames.
    const old = item?.texture;
    const prevVersion = item?.version ?? -1;
    // A null data upload clears previous texels; an external image instead
    // overwrites them and only needs a render-attachment-capable destination.
    const populated = external || !!levels[0].data;
    if (!old || item.frame===frame || (!t._isDynamicTex && api.staticBundleFrame===frame) || (external && !(old.usage&T.RENDER_ATTACHMENT)) || (!populated && item.populated) ||
        old.format!==format || old.dimension!==dimension || old.width!==width || old.height!==height ||
        old.depthOrArrayLayers!==depth || old.mipLevelCount!==mipLevelCount) {
      item?.dispose();
      const usage = T.COPY_DST|T.TEXTURE_BINDING|(external ? T.RENDER_ATTACHMENT : 0);
      const texture = device.createTexture({label:t.name || '',size:{width,height,depthOrArrayLayers:depth},dimension,format,mipLevelCount,usage});
      const view = identify(texture.createView({dimension:layered ? '2d-array' : dimension}));
      item = track(renderer,images,t,{texture,view},releaseImage,'textures');
    }
    const {texture} = item;
    const reused = !!(old && texture === old);
    if (t.isInstancedSkinAtlas) {
      for (const {start,count} of t.consumeDirtyRanges(item.version ?? 0)) {
        const pixels = t.data.subarray(start*width*4,(start+count)*width*4);
        device.queue.writeTexture({texture,origin:[0,start]},pixels,{bytesPerRow:width*16},[width,count]);
      }
    } else if (externalMips) {
      device.queue.copyExternalImageToTexture({source:t.image},{texture,mipLevel:0},[width,height]);
      mipCanvases ??= [new OffscreenCanvas(1,1),new OffscreenCanvas(1,1)];
      let src = t.image, sw = width, sh = height, flip = 0;
      for (let mipLevel=1;mipLevel<mipLevelCount;mipLevel++) {
        const nw = Math.max(1,sw>>1), nh = Math.max(1,sh>>1), dst = mipCanvases[flip];
        if (dst.width!==nw || dst.height!==nh) { dst.width = nw; dst.height = nh; }
        const c2d = dst.getContext('2d');
        c2d.globalCompositeOperation = 'copy';
        c2d.imageSmoothingEnabled = true;
        c2d.imageSmoothingQuality = 'high';
        c2d.drawImage(src,0,0,sw,sh,0,0,nw,nh);
        device.queue.copyExternalImageToTexture({source:dst},{texture,mipLevel},[nw,nh]);
        src = dst; sw = nw; sh = nh; flip ^= 1;
      }
    } else if (reused && !layered && !canGenMips && !external && levels.length===1 && !levels[0].block && levels[0].data &&
        t.userData?.dirtyRows && prevVersion+1===t.version) {
      const {width:w,height:h,data} = levels[0];
      const {start,count} = t.userData.dirtyRows;
      if (start>=0 && count>0 && start+count<=h) {
        const bpr = w*pixelBytes[format];
        const slice = new Uint8Array(data.buffer,data.byteOffset+start*bpr,count*bpr);
        device.queue.writeTexture({texture,mipLevel:0,origin:[0,start]},slice,
          {bytesPerRow:bpr,rowsPerImage:count},{width:w,height:count,depthOrArrayLayers:1});
      } else {
        device.queue.writeTexture({texture,mipLevel:0},data,
          {bytesPerRow:w*pixelBytes[format],rowsPerImage:h},{width:w,height:h,depthOrArrayLayers:depth});
      }
    } else {
      // Split large texture uploads (e.g. 4096x4096x6 RGBA8 = 384 MiB panorama arrays)
      // into <= 16 MiB layer/row slices so queue.writeTexture never exceeds WebGPU's
      // default 256 MiB maxBufferSize or Chromium's Dawn wire transfer ring.
      const MAX_WRITE_BYTES = 16 * 1024 * 1024;
      for (const [mipLevel,{width:w,height:h,data,block}] of levels.entries()) {
        const destination = {texture,mipLevel};
        if (block) {
          const cols = Math.ceil(w/4), rows = Math.ceil(h/4), bpr = cols*block;
          if (data.byteLength <= MAX_WRITE_BYTES) {
            device.queue.writeTexture(destination,data,{bytesPerRow:bpr,rowsPerImage:rows},[4*cols,4*rows,depth]);
          } else {
            const layerBytes = bpr*rows, maxBlockRows = Math.max(1,Math.floor(MAX_WRITE_BYTES/Math.max(1,bpr)));
            for (let z = 0; z < depth; z++) {
              for (let br = 0; br < rows; br += maxBlockRows) {
                const count = Math.min(maxBlockRows,rows - br);
                const slice = new Uint8Array(data.buffer,data.byteOffset + z*layerBytes + br*bpr,count*bpr);
                device.queue.writeTexture({texture,mipLevel,origin:[0,br*4,z]},slice,
                  {bytesPerRow:bpr,rowsPerImage:count},[4*cols,4*count,1]);
              }
            }
          }
        } else if (data) {
          const bpr = w*pixelBytes[format];
          if (data.byteLength <= MAX_WRITE_BYTES) {
            device.queue.writeTexture(destination,data,{bytesPerRow:bpr,rowsPerImage:h},
              {width:w,height:h,depthOrArrayLayers:depth});
          } else {
            const layerBytes = bpr*h, maxRows = Math.max(1,Math.floor(MAX_WRITE_BYTES/Math.max(1,bpr)));
            for (let z = 0; z < depth; z++) {
              for (let y = 0; y < h; y += maxRows) {
                const count = Math.min(maxRows,h - y);
                const slice = new Uint8Array(data.buffer,data.byteOffset + z*layerBytes + y*bpr,count*bpr);
                device.queue.writeTexture({texture,mipLevel,origin:[0,y,z]},slice,
                  {bytesPerRow:bpr,rowsPerImage:count},{width:w,height:count,depthOrArrayLayers:1});
              }
            }
          }
        } else if (external) device.queue.copyExternalImageToTexture({source:t.image},destination,[w,h]);
      }
    }
    item.version = t.version; item.image = t.image; item.frame = frame; item.populated = populated;
    t.clearLayerUpdates?.(); return item.view;
  }
  const wrap = n => n===RepeatWrapping ? 1 : n===MirroredRepeatWrapping ? 2 : 0;
  const modes = ['clamp-to-edge','repeat','mirror-repeat'];
  function sampler(value,type,nonFiltering = false) {
    const comparison = type==='sampler_comparison', noMips = value?.isRenderTargetTexture && !value.generateMipmaps;
    const texture = value?.isTexture;
    let key;
    if (texture) {
      // Sampler state is independent of image/version, and mutable without
      // needsUpdate. Check every input before skipping descriptor construction.
      const cached = textureSamplers.get(value);
      if (cached && cached.nonFiltering===nonFiltering && cached.comparison===comparison && cached.noMips===noMips &&
          cached.wrapS===value.wrapS && cached.wrapT===value.wrapT && cached.wrapR===value.wrapR &&
          cached.minFilter===value.minFilter && cached.magFilter===value.magFilter &&
          cached.anisotropy===value.anisotropy) return cached.sampler;
      const minF = value.minFilter, magF = value.magFilter;
      const minNearest = minF===NearestFilter || minF===NearestMipmapNearestFilter || minF===NearestMipmapLinearFilter;
      const magNearest = magF===NearestFilter;
      const mipLinear = minF===LinearMipmapLinearFilter || minF===NearestMipmapLinearFilter || minF===undefined;
      // WebGPU requires magFilter, minFilter and mipmapFilter to all be 'linear'
      // whenever maxAnisotropy > 1, and prohibits anisotropy on comparison/non-filtering samplers.
      const cap = renderer.capabilities?.maxAnisotropy || 1;
      const rawAniso = value.anisotropy > 1 ? Math.min(cap, Math.floor(value.anisotropy)) : 1;
      const aniso = (!minNearest && !magNearest && mipLinear && !noMips && !nonFiltering && !comparison) ? Math.max(1, rawAniso) : 1;
      key = wrap(value.wrapS) | wrap(value.wrapT)<<2 | wrap(value.wrapR)<<4 |
        minNearest<<6 | magNearest<<7 | mipLinear<<8 |
        noMips<<9 | nonFiltering<<10 | comparison<<11 | (aniso & 31)<<12;
    } else if (value==null) key = (1<<20) | nonFiltering<<1 | comparison;
    else {
      if (typeof value==='object') {
        const cached = descriptorSamplers.get(value);
        if (cached && cached.nonFiltering===nonFiltering && cached.comparison===comparison &&
            cached.addressModeU===value.addressModeU && cached.addressModeV===value.addressModeV && cached.addressModeW===value.addressModeW &&
            cached.minFilter===value.minFilter && cached.magFilter===value.magFilter && cached.mipmapFilter===value.mipmapFilter &&
            cached.lodMinClamp===value.lodMinClamp && cached.lodMaxClamp===value.lodMaxClamp && cached.compare===value.compare &&
            cached.maxAnisotropy===value.maxAnisotropy && cached.label===value.label) return cached.sampler;
      }
      key = `${value.addressModeU}:${value.addressModeV}:${value.addressModeW}:${value.minFilter}:${value.magFilter}:${value.mipmapFilter}:`+
        `${value.lodMinClamp}:${value.lodMaxClamp}:${value.compare}:${value.maxAnisotropy}:${+nonFiltering}:${+comparison}:${value.label ?? ''}`;
    }
    let result = samplers.get(key);
    if (!result) {
      let desc;
      if (texture) {
        desc = {addressModeU:modes[key&3],addressModeV:modes[key>>2&3],addressModeW:modes[key>>4&3],
          minFilter:key&64 ? 'nearest' : 'linear',magFilter:key&128 ? 'nearest' : 'linear',
          mipmapFilter:key&256 ? 'linear' : 'nearest'};
        const aniso = (key>>12)&31;
        if (aniso>1) desc.maxAnisotropy = aniso;
      } else desc = value ? {...value} : {};
      if (noMips) desc.lodMaxClamp = 0;
      if (nonFiltering) Object.assign(desc,{minFilter:'nearest',magFilter:'nearest',mipmapFilter:'nearest',maxAnisotropy:1});
      if (comparison) { desc.compare ??= 'less-equal'; if (desc.maxAnisotropy>1) desc.maxAnisotropy = 1; }
      samplers.set(key,result = identify(device.createSampler(desc)));
    }
    if (texture) textureSamplers.set(value,{sampler:result,nonFiltering,comparison,noMips,
      wrapS:value.wrapS,wrapT:value.wrapT,wrapR:value.wrapR,minFilter:value.minFilter,magFilter:value.magFilter,anisotropy:value.anisotropy});
    else if (value!=null && typeof value==='object') descriptorSamplers.set(value,{sampler:result,nonFiltering,comparison,
      addressModeU:value.addressModeU,addressModeV:value.addressModeV,addressModeW:value.addressModeW,
      minFilter:value.minFilter,magFilter:value.magFilter,mipmapFilter:value.mipmapFilter,lodMinClamp:value.lodMinClamp,
      lodMaxClamp:value.lodMaxClamp,compare:value.compare,maxAnisotropy:value.maxAnisotropy,label:value.label});
    return result;
  }
  const api = {target,begin,finish,image,imageEntry,sampler,staticBundleFrame:-1,dispose() {
    releaseCaches(targets,images,depths); textureSamplers = new WeakMap(); descriptorSamplers = new WeakMap(); samplers.clear(); resolvers.clear(); mipPipelines.clear();
    resolveLayout = resolvePipelineLayout = mipLayout = mipPipelineLayout = mipModule = mipLinear = mipCanvases = null; screen?.texture.destroy();
  }};
  return api;
}
