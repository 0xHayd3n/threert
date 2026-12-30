import {NearestFilter, LinearFilter, LinearMipmapLinearFilter, RepeatWrapping, MirroredRepeatWrapping} from './scene.impl.mjs';
import {NearestMipmapNearestFilter, NearestMipmapLinearFilter, LinearMipmapNearestFilter} from './three_constants.mjs';
import {pixelBytes, textureLevels, cubeFaces, checkRead, track, releaseCaches} from './programmable_common.mjs';
import {identify} from './webgpu_bindings.mjs';
import {DataUtils} from './three_core_utils.mjs';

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
  const {device,domElement:canvas} = renderer, T = GPUTextureUsage;
  const images = new Map(), depths = new Map(), samplers = new Map();
  const sampled = T.RENDER_ATTACHMENT|T.TEXTURE_BINDING;
  const reverse = renderer.reversedDepthBuffer;
  const screenDepth = reverse ? 'depth32float' : 'depth24plus-stencil8';
  let screen, external;
  function offscreen(rt) {
    if (!rt?.isRenderTarget) throw new Error('Invalid WebGPU target');
    return external ??= rt._webgpuOffscreen({renderer,commands,images,depths,releaseImage,track,identify,pixelBytes,checkRead,DataUtils});
  }
  let mipCanvases = null, textureSamplers = new WeakMap(), descriptorSamplers = new WeakMap();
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
    return offscreen(rt).target(rt,face,level);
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
  function finish(...args) { return external?.finish(...args); }
  renderer.clear = (color=true,depth=true,stencil=true) => {
    const enc = commands.encoder(), t = target(renderer.getRenderTarget());
    begin(enc,t,color,depth,stencil,undefined,'clear').end(); finish(enc,t,true); commands.submit(enc); return renderer;
  };
  renderer.readRenderTargetPixels = renderer.readRenderTargetPixelsAsync = async (rt,...args) => offscreen(rt).read(rt,...args);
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
    if (external) releaseCaches(external.targets);
    releaseCaches(images,depths); textureSamplers = new WeakMap(); descriptorSamplers = new WeakMap(); samplers.clear();
    external = mipCanvases = null; screen?.texture.destroy();
  }};
  return api;
}
