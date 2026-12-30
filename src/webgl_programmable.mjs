import {BC1Format,BC3Format,BC4Format,BC5Format,BC7Format,NearestFilter,LinearFilter,LinearMipmapLinearFilter,RepeatWrapping,MirroredRepeatWrapping} from './scene.impl.mjs';
import {NearestMipmapNearestFilter,NearestMipmapLinearFilter,LinearMipmapNearestFilter} from './three_constants.mjs';
import {createCapabilities,renderRect} from './renderer_common.mjs';
import {DataUtils} from './three_core_utils.mjs';
import {emptyVolume,textureLevels,cubeFaces,checkRead,track,releaseCaches,attributesFor,unwrap,components,
  shaderFamily,standardNames,standardUniforms,uniformScratch,programmableDraws} from './programmable_common.mjs';

export const effectsGLSL = `
float fogVisibility(vec3 world) {
  vec4 p = vec4(world,1.);
  int count = int(fx[3].x), clipped = 0;
  for (int i=0;i<count;i++) if (dot(p,fx[4+i])<0.) clipped++;
  if (clipped>0 && (fx[3].y==0. || clipped==count)) discard;
  float depth = dot(p,fx[2]); vec4 fog = fx[1];
  if (fx[0].w==1.) return clamp((fog.y-depth)/max(fog.y-fog.x,1e-6),0.,1.);
  if (fx[0].w==2.) return exp(-fog.z*fog.z*depth*depth);
  return 1.;
}`;

function source(code,vertex,material) {
  code = code.replace(/^\s*#version[^\n]*/,'').replace(/\battribute\b/g,'in').replace(/\bvarying\b/g,vertex ? 'out' : 'in')
    .replace(/\btexture(?:2D|Cube)\s*\(/g,'texture(');
  const header = ['#version 300 es'];
  for (const [name,value] of Object.entries(material.defines ?? {})) if (value!==false) header.push(`#define ${name} ${value===true ? 1 : value}`);
  header.push('precision highp float; precision highp int; precision highp sampler2D; precision highp sampler2DArray; precision highp sampler3D;');
  if (!vertex && /\bgl_FragColor\b/.test(code)) {
    header.push('out vec4 rtColor;'); code = code.replace(/\bgl_FragColor\b/g,'rtColor');
  }
  if (!material.isRawShaderMaterial) {
    const declarations = code.replace(/\/\*[\s\S]*?\*\/|\/\/[^\n]*/g,' ');
    const decl = {modelMatrix:'mat4',modelViewMatrix:'mat4',projectionMatrix:'mat4',viewMatrix:'mat4',normalMatrix:'mat3',cameraPosition:'vec3'};
    const attrs = vertex ? {position:'vec3',uv:'vec2',normal:'vec3',instanceMatrix:'mat4',instanceColor:'vec3'} : {};
    for (const [key,type] of Object.entries({...decl,...attrs})) {
      if (new RegExp(`\\b${key}\\b`).test(declarations) && !new RegExp(`\\b(?:uniform|in)\\s+[^;{}]*\\b${key}\\b`).test(declarations)) {
        header.push(`${attrs[key] ? 'in' : 'uniform'} ${type} ${key};`);
      }
    }
  }
  return [...header,code].join('\n');
}
function blend(gl,m,b) {
  if (b===5) {
    const factor = n => [gl.ZERO,gl.ONE,gl.SRC_COLOR,gl.ONE_MINUS_SRC_COLOR,gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA,
      gl.DST_ALPHA,gl.ONE_MINUS_DST_ALPHA,gl.DST_COLOR,gl.ONE_MINUS_DST_COLOR,gl.SRC_ALPHA_SATURATE][n-200] ?? n;
    const eq = n => [gl.FUNC_ADD,gl.FUNC_SUBTRACT,gl.FUNC_REVERSE_SUBTRACT,gl.MIN,gl.MAX][n-100] ?? n;
    gl.blendEquationSeparate(eq(m.blendEquation),eq(m.blendEquationAlpha ?? m.blendEquation));
    gl.blendFuncSeparate(factor(m.blendSrc),factor(m.blendDst),factor(m.blendSrcAlpha ?? m.blendSrc),factor(m.blendDstAlpha ?? m.blendDst));
  } else {
    gl.blendEquation(gl.FUNC_ADD);
    if (b===2) gl.blendFunc(gl.SRC_ALPHA,gl.ONE);
    else if (b===3) gl.blendFunc(gl.ZERO,gl.ONE_MINUS_SRC_COLOR);
    else if (b===4) gl.blendFunc(gl.ZERO,gl.SRC_COLOR);
    else gl.blendFuncSeparate(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA,gl.ONE,gl.ONE_MINUS_SRC_ALPHA);
  }
}
function toggle(gl,flag,on) { if (on) gl.enable(flag); else gl.disable(flag); }
// Snapshot values, not the material: render hooks can mutate it between draws.
function state(gl,m,last) {
  const cull = m.side!==2, face = m.side===1 ? gl.FRONT : gl.BACK;
  if (last.cull!==cull) toggle(gl,gl.CULL_FACE,last.cull=cull);
  if (last.face!==face) gl.cullFace(last.face=face);
  const depth = m.depthTest!==false, mask = m.depthWrite ?? !m.transparent, func = m.depthFunc ?? 3;
  if (last.depth!==depth) toggle(gl,gl.DEPTH_TEST,last.depth=depth);
  if (last.mask!==mask) gl.depthMask(last.mask=mask);
  if (last.func!==func) {
    gl.depthFunc([gl.NEVER,gl.ALWAYS,gl.LESS,gl.LEQUAL,gl.EQUAL,gl.GEQUAL,gl.GREATER,gl.NOTEQUAL][func] ?? gl.LEQUAL);
    last.func = func;
  }
  const offset = !!m.polygonOffset;
  if (last.offset!==offset) toggle(gl,gl.POLYGON_OFFSET_FILL,last.offset=offset);
  if (offset && (last.factor!==m.polygonOffsetFactor || last.units!==m.polygonOffsetUnits)) {
    gl.polygonOffset(last.factor=m.polygonOffsetFactor,last.units=m.polygonOffsetUnits);
  }
  const stencil = !!m.stencilWrite;
  if (last.stencil!==stencil) toggle(gl,gl.STENCIL_TEST,last.stencil=stencil);
  if (stencil) {
    const write = m.stencilWriteMask ?? m.stencilMask, read = m.stencilFuncMask ?? m.stencilMask;
    if (last.write!==write) gl.stencilMask(last.write=write);
    if (last.compare!==m.stencilFunc || last.ref!==m.stencilRef || last.read!==read) {
      gl.stencilFunc(last.compare=m.stencilFunc,last.ref=m.stencilRef,last.read=read);
    }
    if (last.fail!==m.stencilFail || last.zFail!==m.stencilZFail || last.zPass!==m.stencilZPass) {
      gl.stencilOp(last.fail=m.stencilFail,last.zFail=m.stencilZFail,last.zPass=m.stencilZPass);
    }
  }
  const b = m.blending ?? 1, blending = b>1 || (b===1 && !!m.transparent);
  if (last.blending!==blending) toggle(gl,gl.BLEND,last.blending=blending);
  if (b!==last.blend || (b===5 && (last.src!==m.blendSrc || last.dst!==m.blendDst || last.eq!==m.blendEquation ||
      last.srcA!==m.blendSrcAlpha || last.dstA!==m.blendDstAlpha || last.eqA!==m.blendEquationAlpha))) {
    blend(gl,m,b); last.blend = b;
    if (b===5) {
      last.src = m.blendSrc; last.dst = m.blendDst; last.eq = m.blendEquation;
      last.srcA = m.blendSrcAlpha; last.dstA = m.blendDstAlpha; last.eqA = m.blendEquationAlpha;
    }
  }
  const color = m.colorWrite!==false;
  if (last.color!==color) { gl.colorMask(color,color,color,color); last.color = color; }
}

export function webglProgrammable(renderer,link,aniso,timer) {
  const {gl,domElement:canvas} = renderer;
  const targets = new Map(), images = new Map(), geometries = new Map(), programs = new Map(), compiledPrograms = new Map(), depths = new Map();
  const s3 = gl.getExtension('WEBGL_compressed_texture_s3tc'), rg = gl.getExtension('EXT_texture_compression_rgtc');
  const bp = gl.getExtension('EXT_texture_compression_bptc');
  const compressed = {[BC1Format]:s3?.COMPRESSED_RGBA_S3TC_DXT1_EXT,[BC3Format]:s3?.COMPRESSED_RGBA_S3TC_DXT5_EXT,
    [BC4Format]:rg?.COMPRESSED_RED_RGTC1_EXT,[BC5Format]:rg?.COMPRESSED_RED_GREEN_RGTC2_EXT,[BC7Format]:bp?.COMPRESSED_RGBA_BPTC_UNORM_EXT};
  const caps = renderer.capabilities = createCapabilities('webgl2',{maxTextureSize:gl.getParameter(gl.MAX_TEXTURE_SIZE),
    maxArrayLayers:gl.getParameter(gl.MAX_ARRAY_TEXTURE_LAYERS),timestampQuery:!!timer,
    maxAnisotropy:aniso ? gl.getParameter(aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT) : 1,
    compressedTextures:Object.keys(compressed).filter(f => compressed[f])});
  const floatLinear = gl.getExtension('OES_texture_float_linear');
  const formats = {rgba8unorm:[gl.RGBA8,gl.RGBA,gl.UNSIGNED_BYTE],rgba16float:[gl.RGBA16F,gl.RGBA,gl.HALF_FLOAT],
    rg16float:[gl.RG16F,gl.RG,gl.HALF_FLOAT],r16float:[gl.R16F,gl.RED,gl.HALF_FLOAT],r8unorm:[gl.R8,gl.RED,gl.UNSIGNED_BYTE],
    rgba32float:[gl.RGBA32F,gl.RGBA,gl.FLOAT],r32float:[gl.R32F,gl.RED,gl.FLOAT]};
  const tex = gl.TEXTURE_2D, fb = gl.FRAMEBUFFER, rb = gl.RENDERBUFFER;
  function parameters(t,type,mips = false,format = t.format) {
    const wrap = n => n===RepeatWrapping ? gl.REPEAT : n===MirroredRepeatWrapping ? gl.MIRRORED_REPEAT : gl.CLAMP_TO_EDGE;
    const nearest = !floatLinear && format.endsWith('32float');
    gl.texParameteri(type,gl.TEXTURE_WRAP_S,wrap(t.wrapS)); gl.texParameteri(type,gl.TEXTURE_WRAP_T,wrap(t.wrapT));
    if (type===gl.TEXTURE_3D) gl.texParameteri(type,gl.TEXTURE_WRAP_R,wrap(t.wrapR));
    let minF;
    if (nearest || t.minFilter===NearestFilter) minF = gl.NEAREST;
    else if (!mips) minF = (t.minFilter===NearestMipmapNearestFilter || t.minFilter===NearestMipmapLinearFilter) ? gl.NEAREST : gl.LINEAR;
    else if (t.minFilter===NearestMipmapNearestFilter) minF = gl.NEAREST_MIPMAP_NEAREST;
    else if (t.minFilter===NearestMipmapLinearFilter) minF = gl.NEAREST_MIPMAP_LINEAR;
    else if (t.minFilter===LinearMipmapNearestFilter) minF = gl.LINEAR_MIPMAP_NEAREST;
    else if (t.minFilter===LinearFilter) minF = gl.LINEAR;
    else minF = gl.LINEAR_MIPMAP_LINEAR;
    const magF = nearest || t.magFilter===NearestFilter ? gl.NEAREST : gl.LINEAR;
    gl.texParameteri(type,gl.TEXTURE_MIN_FILTER,minF);
    gl.texParameteri(type,gl.TEXTURE_MAG_FILTER,magF);
    if (t.isDepthTexture) {
      if (t.compareFunction) {
        gl.texParameteri(type,gl.TEXTURE_COMPARE_MODE,gl.COMPARE_REF_TO_TEXTURE);
        gl.texParameteri(type,gl.TEXTURE_COMPARE_FUNC,t.compareFunction);
      } else {
        gl.texParameteri(type,gl.TEXTURE_COMPARE_MODE,gl.NONE);
      }
    }
    if (aniso && type!==gl.TEXTURE_3D) {
      const want = (!nearest && minF!==gl.NEAREST && magF!==gl.NEAREST && t.anisotropy>1) ?
        Math.min(caps.maxAnisotropy, t.anisotropy) : 1;
      gl.texParameterf(type,aniso.TEXTURE_MAX_ANISOTROPY_EXT,Math.max(1,want));
    }
  }
  function textureType(t) {
    return t.isCubeTexture ? gl.TEXTURE_CUBE_MAP : t.isData3DTexture ? gl.TEXTURE_3D :
      t.isDataArrayTexture || t.isCompressedArrayTexture || (t.isDepthTexture && t.depth>1) ? gl.TEXTURE_2D_ARRAY : tex;
  }
  function attachment(t,internal,{width,height,depth} = t) {
    const texture = gl.createTexture(), type = textureType(t); gl.bindTexture(type,texture);
    const levels = t.isDepthTexture ? 1 : 1+Math.floor(Math.log2(Math.max(width,height,t.isData3DTexture ? depth : 1)));
    if (type===gl.TEXTURE_3D || type===gl.TEXTURE_2D_ARRAY) gl.texStorage3D(type,levels,internal,width,height,depth);
    else gl.texStorage2D(type,levels,internal,width,height);
    parameters(t,type,t.generateMipmaps);
    if (levels>1 && !t.generateMipmaps) {
      // ANGLE only exposes the base level to texelFetch for non-mipmap
      // filters. Keep implicit sampling at level zero but allow explicit fetches.
      const nearest = t.minFilter===NearestFilter || (!floatLinear && t.format.endsWith('32float'));
      gl.texParameteri(type,gl.TEXTURE_MIN_FILTER,nearest ? gl.NEAREST_MIPMAP_NEAREST : gl.LINEAR_MIPMAP_NEAREST);
      gl.texParameterf(type,gl.TEXTURE_MAX_LOD,0);
    }
    return texture;
  }
  function target(rt,face = renderer.getActiveCubeFace(),level = renderer.getActiveMipmapLevel()) {
    if (!rt) return {draw:null,resolve:null,width:canvas.width,height:canvas.height};
    const {depthTexture:dt,stencilBuffer:stencil,samples,textures} = rt;
    const colorFormats = textures.map(t => formats[t.format || rt.format]?.[0]);
    if ((textures.length && colorFormats.some(f => !f)) || rt.isDisposed) throw new Error('Invalid GL target');
    const depthFormat = stencil ? gl.DEPTH24_STENCIL8 : dt?.format==='depth32float' ? gl.DEPTH_COMPONENT32F : gl.DEPTH_COMPONENT24;
    const point = stencil ? gl.DEPTH_STENCIL_ATTACHMENT : gl.DEPTH_ATTACHMENT;
    let item = targets.get(rt);
    if (!item || item.version!==rt.version || item.dt!==dt || (dt && depths.get(dt)!==item.depth)) {
      item?.dispose();
      const colors = textures.map((t,i) => attachment(t,colorFormats[i],rt)), views = new Map();
      item = track(renderer,targets,rt,{colors,views,version:rt.version,dt},r => {
        for (const {draw,resolve,depthResolve,renderbuffers} of views.values()) {
          gl.deleteFramebuffer(resolve); if (draw!==resolve) gl.deleteFramebuffer(draw);
          if (depthResolve) gl.deleteFramebuffer(depthResolve);
          for (const b of renderbuffers) gl.deleteRenderbuffer(b);
        }
        for (const [i,t] of textures.entries()) {
          gl.deleteTexture(colors[i]); images.delete(t); t._cleanup.delete(r.dispose);
        }
        renderer.info.memory.textures -= textures.length;
      });
      renderer.info.memory.textures += textures.length;
      for (const [i,t] of textures.entries()) { t.onDispose(renderer,item.dispose); images.set(t,{texture:colors[i]}); }
      if (dt) {
        let depth = depths.get(dt);
        if (depth?.version!==dt.version || depth.format!==depthFormat) {
          depth?.dispose();
          depth = track(renderer,depths,dt,{texture:attachment(dt,depthFormat),format:depthFormat,version:dt.version},
            d => gl.deleteTexture(d.texture),'textures');
        }
        item.depth = depth;
      }
    }
    const key = `${face}:${level}`;
    if (item.views.has(key)) return item.views.get(key);
    const width = Math.max(1,rt.width>>level), height = Math.max(1,rt.height>>level);
    const resolve = gl.createFramebuffer(), renderbuffers = [], buffers = textures.map((_,i) => gl.COLOR_ATTACHMENT0+i);
    const sub = {width,height,colors:item.colors,buffers,renderbuffers,resolve,draw:resolve,level};
    item.views.set(key,sub);
    function renderbuffer(format,attachment) {
      const b = gl.createRenderbuffer(); renderbuffers.push(b); gl.bindRenderbuffer(rb,b);
      if (samples>1) gl.renderbufferStorageMultisample(rb,samples,format,width,height);
      else gl.renderbufferStorage(rb,format,width,height);
      gl.framebufferRenderbuffer(fb,attachment,rb,b);
    }
    function check() {
      const status = gl.checkFramebufferStatus(fb);
      if (status!==gl.FRAMEBUFFER_COMPLETE) throw new Error(`Incomplete ${rt.constructor.name} ${rt.format} GL framebuffer (0x${status.toString(16)}, face ${face}, level ${level}, ${width}x${height}x${rt.depth})`);
    }
    gl.bindFramebuffer(fb,resolve);
    for (const [i,texture] of item.colors.entries()) {
      if (rt.isWebGLArrayRenderTarget || rt.isWebGL3DRenderTarget) gl.framebufferTextureLayer(fb,buffers[i],texture,level,face);
      else gl.framebufferTexture2D(fb,buffers[i],rt.isWebGLCubeRenderTarget ? gl.TEXTURE_CUBE_MAP_POSITIVE_X+face : tex,texture,level);
    }
    gl.drawBuffers(buffers.length ? buffers : [gl.NONE]);
    // ANGLE/D3D11 cannot pair a 3D slice and a depth buffer in the same
    // framebuffer. Keep the slice attached for resolve/readback and blit to it.
    const depth = rt.depthBuffer || stencil || dt, separate = rt.isWebGL3DRenderTarget && depth;
    const attachDepth = () => {
      if (rt.isWebGLArrayRenderTarget && rt.depth>1) gl.framebufferTextureLayer(fb,point,item.depth.texture,0,face);
      else gl.framebufferTexture2D(fb,point,tex,item.depth.texture,0);
    };
    if (dt && !level && !separate) attachDepth();
    if (samples>1 || separate) {
      check(); sub.draw = gl.createFramebuffer(); gl.bindFramebuffer(fb,sub.draw);
      for (const [i,b] of buffers.entries()) renderbuffer(colorFormats[i],b);
      gl.drawBuffers(buffers.length ? buffers : [gl.NONE]);
    }
    if (dt && !level && separate && samples===1) attachDepth();
    if (depth && (!dt || level || samples>1)) renderbuffer(depthFormat,point);
    check();
    if (dt && !level && separate && samples>1) {
      sub.depthResolve = gl.createFramebuffer(); gl.bindFramebuffer(fb,sub.depthResolve);
      gl.framebufferTexture2D(fb,point,tex,item.depth.texture,0);
      gl.readBuffer(gl.NONE); gl.drawBuffers([gl.NONE]); check();
    }
    return sub;
  }
  function viewport(settings,{width,height}) {
    const v = renderRect(settings,width,height);
    gl.viewport(v.x,v.y,v.z,v.w);
    const s = renderRect(settings,width,height,true);
    if (s) { gl.enable(gl.SCISSOR_TEST); gl.scissor(s.x,s.y,s.z,s.w); }
    else gl.disable(gl.SCISSOR_TEST);
  }
  function bind(settings = renderer) {
    const t = target(renderer.getRenderTarget());
    gl.bindFramebuffer(fb,t.draw); viewport(settings,t); return t;
  }
  function finish() {
    const rt = renderer.getRenderTarget(); if (!rt) return;
    const {draw,resolve,depthResolve,width,height,colors,buffers,level} = target(rt);
    if (draw!==resolve) {
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER,draw); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,resolve);
      for (const [i,b] of buffers.entries()) {
        gl.readBuffer(b); gl.drawBuffers(buffers.map(v => v===b ? v : gl.NONE));
        const depth = rt.depthTexture && !rt.isWebGL3DRenderTarget && !level && !i ? gl.DEPTH_BUFFER_BIT : 0;
        gl.blitFramebuffer(0,0,width,height,0,0,width,height,gl.COLOR_BUFFER_BIT|depth,gl.NEAREST);
      }
      gl.readBuffer(gl.COLOR_ATTACHMENT0); gl.drawBuffers(buffers);
      if (depthResolve) {
        gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,depthResolve);
        gl.blitFramebuffer(0,0,width,height,0,0,width,height,gl.DEPTH_BUFFER_BIT,gl.NEAREST);
      }
      gl.bindFramebuffer(fb,draw);
    }
    if (rt.mipmaps && !level) for (const [i,texture] of colors.entries()) {
      const type = textureType(rt.textures[i]); gl.bindTexture(type,texture); gl.generateMipmap(type);
    }
  }
  function clear(color=true,depth=true,stencil=true,background) {
    const c = renderer._clear;
    gl.clearColor(...renderer._rgba(background)); gl.clearDepth(c.depth); gl.clearStencil(c.stencil);
    gl.colorMask(true,true,true,true); gl.depthMask(true); gl.stencilMask(255);
    gl.clear((color ? gl.COLOR_BUFFER_BIT : 0)|(depth ? gl.DEPTH_BUFFER_BIT : 0)|(stencil ? gl.STENCIL_BUFFER_BIT : 0));
  }
  renderer.clear = (...args) => { bind(); clear(...args); finish(); return renderer; };
  renderer.readRenderTargetPixels = (rt,x,y,w,h,out,face=0,attachment=0) => {
    out = checkRead(rt,x,y,w,h,out,face,attachment);
    // RGBA is the portable read format; compact single/dual-channel attachments on the CPU.
    const float = rt.format.endsWith('float'), channels = formats[rt.format][1];
    const n = channels===gl.RED ? 1 : channels===gl.RG ? 2 : 4;
    const data = float ? new Float32Array(4*w*h) : new Uint8Array(4*w*h);
    gl.bindFramebuffer(fb,target(rt,face,0).resolve); gl.readBuffer(gl.COLOR_ATTACHMENT0+attachment);
    try { gl.readPixels(x,y,w,h,gl.RGBA,float ? gl.FLOAT : gl.UNSIGNED_BYTE,data); }
    finally { gl.readBuffer(gl.COLOR_ATTACHMENT0); bind(); }
    const half = float && !(out instanceof Float32Array);
    const Half = typeof Float16Array !== 'undefined' ? Float16Array : Uint16Array;
    const dest = half ? new Half(out.buffer,out.byteOffset,w*h*n) : out;
    const encode = half && Half===Uint16Array;
    for (let i=0;i<w*h;i++) for (let j=0;j<n;j++) {
      const value = data[4*i+j];
      dest[n*i+j] = encode ? DataUtils.toHalfFloat(value) : value;
    }
    return out;
  };
  renderer.readRenderTargetPixelsAsync = async (...args) => renderer.readRenderTargetPixels(...args);

  function image(t,unit) {
    if (t?.isRenderTarget) t = t.texture;
    if (!t || t.isDisposed) throw new Error('Missing GL texture');
    const layered = t.isDataArrayTexture || t.isCompressedArrayTexture;
    const type = textureType(t);
    gl.activeTexture(gl.TEXTURE0+unit);
    let item = t.isDepthTexture ? depths.get(t) : images.get(t);
    if (t.isDepthTexture || t.isRenderTargetTexture) {
      if (!item) throw new Error('Render target must be initialized before sampling');
      gl.bindTexture(type,item.texture); return;
    }
    if (!item) item = track(renderer,images,t,{texture:gl.createTexture()},r => gl.deleteTexture(r.texture),'textures');
    gl.bindTexture(type,item.texture);
    if (item.version!==undefined && item.version===t.version && !t.layerUpdates?.size) {
      if (item.wrapS!==t.wrapS || item.wrapT!==t.wrapT || item.wrapR!==t.wrapR ||
          item.minFilter!==t.minFilter || item.magFilter!==t.magFilter || item.anisotropy!==t.anisotropy) {
        parameters(t,type,item.mips,item.format);
        item.wrapS = t.wrapS; item.wrapT = t.wrapT; item.wrapR = t.wrapR;
        item.minFilter = t.minFilter; item.magFilter = t.magFilter; item.anisotropy = t.anisotropy;
      }
      return;
    }
    let storageFormat = t.format;
    if (t.isCubeTexture) {
      const faces = cubeFaces(t); storageFormat = faces[0].format;
      const [internal,channels,dataType] = formats[storageFormat];
      gl.pixelStorei(gl.UNPACK_ALIGNMENT,1);
      try {
        for (const [i,{data,image,width,height}] of faces.entries()) {
          const target = gl.TEXTURE_CUBE_MAP_POSITIVE_X+i;
          if (data) gl.texImage2D(target,0,internal,width,height,0,channels,dataType,data);
          else gl.texImage2D(target,0,internal,channels,dataType,image);
        }
      } finally { gl.pixelStorei(gl.UNPACK_ALIGNMENT,4); }
      if (t.generateMipmaps) gl.generateMipmap(type);
    } else if (t.isInstancedSkinAtlas) {
      if (item.version===undefined) gl.texStorage2D(tex,1,gl.RGBA32F,t.width,t.height);
      for (const {start,count} of t.consumeDirtyRanges(item.version ?? 0)) {
        gl.texSubImage2D(tex,0,0,start,t.width,count,gl.RGBA,gl.FLOAT,t.data.subarray(start*t.width*4,(start+count)*t.width*4));
      }
    } else {
      const {format,levels} = textureLevels(t,caps.compressedTextures), [internal,channels,dataType] = formats[format] ?? [];
      storageFormat = format;
      gl.pixelStorei(gl.UNPACK_ALIGNMENT,1);
      try {
        for (const [i,{width:w,height:h,data,block}] of levels.entries()) {
          if (block) {
            if (layered) gl.compressedTexImage3D(type,i,compressed[format],w,h,t.depth,0,data);
            else gl.compressedTexImage2D(type,i,compressed[format],w,h,0,data);
          } else if (layered || t.isData3DTexture) gl.texImage3D(type,i,internal,w,h,t.depth,0,channels,dataType,data);
          else if (data || t.isDataTexture) gl.texImage2D(type,i,internal,w,h,0,channels,dataType,data);
          else gl.texImage2D(type,i,internal,channels,dataType,t.image);
        }
      } finally { gl.pixelStorei(gl.UNPACK_ALIGNMENT,4); }
      if (t.generateMipmaps && (floatLinear || !format.endsWith('32float'))) gl.generateMipmap(type);
      else gl.texParameteri(type,gl.TEXTURE_MAX_LEVEL,levels.length-1);
      t.clearLayerUpdates?.();
    }
    const hasMips = !!(t.generateMipmaps || t.mipmaps?.length>1);
    parameters(t,type,hasMips,storageFormat); item.version = t.version; item.mips = hasMips; item.format = storageFormat;
    item.wrapS = t.wrapS; item.wrapT = t.wrapT; item.wrapR = t.wrapR;
    item.minFilter = t.minFilter; item.magFilter = t.magFilter; item.anisotropy = t.anisotropy;
  }

  function program(material,g) {
    const colored = !!(material.vertexColors && g.attributes.color), dashed = !!material.isLineDashedMaterial;
    const item = programs.get(material), match = shaderFamily(renderer.shaderFamilies,material,item?.match), spec = match?.family ?? null;
    if (item && item.version===material.version && item.spec===spec && item.map===!!material.map && item.colored===colored && item.dashed===dashed) {
      item.match = match; return item;
    }
    item?.dispose();
    const shader = material.isShaderMaterial ? {
      vertexShader:material.vertexShader || spec?.vertexShader || spec?.vert || spec?.glsl?.vertex || spec?.glsl?.[0],
      fragmentShader:material.fragmentShader || spec?.fragmentShader || spec?.frag || spec?.glsl?.fragment || spec?.glsl?.[1]
    } : {
      vertexShader:`uniform float size; uniform mat4 worldMatrix; uniform vec4 tint;
        ${colored ? 'in vec4 color;' : ''} ${dashed ? 'in float lineDistance; out float vDistance;' : ''}
        out vec4 vTint; out vec2 vUV; out vec3 world;
        void main(){vUV=uv; gl_PointSize=size; world=(worldMatrix*vec4(position,1.)).xyz;
          vTint=tint${colored ? '*color' : ''}; ${dashed ? 'vDistance=lineDistance;' : ''}
          gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
      fragmentShader:`in vec2 vUV; in vec4 vTint; in vec3 world; uniform sampler2D map;
        uniform vec4 fx[10]; out vec4 result; ${dashed ? 'in float vDistance; uniform vec4 dash;' : ''}
        ${effectsGLSL}
        void main(){ result=vTint${material.map ? '*texture(map,'+(material.isPointsMaterial ? 'gl_PointCoord' : 'vUV')+')' : ''};
          ${dashed ? 'if (mod(vDistance*dash.z,max(dash.x+dash.y,1e-6))>dash.x) discard;' : ''}
          result.rgb=mix(fx[0].rgb,result.rgb,fogVisibility(world)); }`
    };
    material.onBeforeCompile?.(shader,renderer);
    if (!shader.vertexShader || !shader.fragmentShader) throw new Error('ShaderMaterial requires GLSL or a matching shader family');
    const vsSrc = source(shader.vertexShader,true,material), fsSrc = source(shader.fragmentShader,false,material);
    const srcKey = `${vsSrc}\0${fsSrc}`;
    let shared = compiledPrograms.get(srcKey);
    if (!shared) {
      const p = link(vsSrc,fsSrc);
      const attrs = [], uniforms = [];
      for (let i=0;i<gl.getProgramParameter(p,gl.ACTIVE_ATTRIBUTES);i++) {
        const {name,type} = gl.getActiveAttrib(p,i), location = gl.getAttribLocation(p,name);
        if (location>=0) attrs.push({name,location,integer:vectors.get(type)?.endsWith('iv'),
          cols:type===gl.FLOAT_MAT4 ? 4 : type===gl.FLOAT_MAT3 ? 3 : 1});
      }
      for (let i=0;i<gl.getProgramParameter(p,gl.ACTIVE_UNIFORMS);i++) {
        const {name,type} = gl.getActiveUniform(p,i), loc = gl.getUniformLocation(p,name);
        if (loc!==null) {
          const key = name.replace(/\[0\]$/,'');
          uniforms.push({name:key,type,loc,standard:standardNames.has(key),
            sampler:[gl.SAMPLER_2D,gl.SAMPLER_CUBE,gl.SAMPLER_2D_ARRAY,gl.SAMPLER_2D_SHADOW,gl.SAMPLER_3D].includes(type)});
        }
      }
      const outputs = new Set();
      for (const [,i] of shader.fragmentShader.matchAll(/layout\s*\(\s*location\s*=\s*(\d+)\s*\)\s*out\b/g)) outputs.add(+i);
      if (!outputs.size) outputs.add(0);
      renderer.info.programs.push(p);
      shared = {p,attrs,uniforms,outputs,refs:0};
      compiledPrograms.set(srcKey,shared);
    }
    shared.refs++;
    const {p,attrs,uniforms,outputs} = shared;
    return track(renderer,programs,material,{p,attrs,uniforms,match,spec,outputs,colored,dashed,vaos:new Set(),version:material.version,map:!!material.map},r => {
      for (const geo of r.vaos) releaseVAO(geo,r);
      if (--shared.refs<=0) {
        compiledPrograms.delete(srcKey);
        gl.deleteProgram(p);
        const idx = renderer.info.programs.indexOf(p);
        if (idx>=0) renderer.info.programs.splice(idx,1);
      }
    });
  }
  const vectors = new Map();
  for (const [types,suffix] of [[[gl.FLOAT,gl.FLOAT_VEC2,gl.FLOAT_VEC3,gl.FLOAT_VEC4],'fv'],
    [[gl.INT,gl.INT_VEC2,gl.INT_VEC3,gl.INT_VEC4],'iv'],[[gl.BOOL,gl.BOOL_VEC2,gl.BOOL_VEC3,gl.BOOL_VEC4],'iv'],
    [[gl.UNSIGNED_INT,gl.UNSIGNED_INT_VEC2,gl.UNSIGNED_INT_VEC3,gl.UNSIGNED_INT_VEC4],'uiv']]) {
    types.forEach((type,i) => vectors.set(type,`uniform${i+1}${suffix}`));
  }
  function uniforms(program,draw,camera,settings,scene,last) {
    const {material,object} = draw, supplied = material.uniforms;
    let unit = 0, standard;
    for (const u of program.uniforms) {
      const {name,type,loc} = u;
      let raw = draw.uniforms?.[name] ?? supplied?.[name];
      if (raw==null && u.standard) {
        if (!standard) {
          const scratch = material.isShaderMaterial ? (last.shaderScratch ??= uniformScratch()) : (last.builtinScratch ??= uniformScratch());
          standard = standardUniforms(object,camera,material,true,settings,scene,scratch);
        }
        raw = standard[name];
      }
      const value = unwrap(raw) ?? (type===gl.SAMPLER_3D ? emptyVolume : null);
      if (value==null) continue;
      if (u.sampler) {
        const syncDepthCompare = v => {
          if (!v?.isDepthTexture) return;
          const tType = textureType(v);
          if (type===gl.SAMPLER_2D_SHADOW) {
            gl.texParameteri(tType,gl.TEXTURE_COMPARE_MODE,gl.COMPARE_REF_TO_TEXTURE);
            gl.texParameteri(tType,gl.TEXTURE_COMPARE_FUNC,v.compareFunction || gl.LEQUAL);
            gl.texParameteri(tType,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
            gl.texParameteri(tType,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
          } else {
            gl.texParameteri(tType,gl.TEXTURE_COMPARE_MODE,gl.NONE);
            gl.texParameteri(tType,gl.TEXTURE_MIN_FILTER,gl.NEAREST);
            gl.texParameteri(tType,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
          }
        };
        if (Array.isArray(value)) {
          const indices = value.map(t => { image(t,unit); syncDepthCompare(t); return unit++; });
          gl.uniform1iv(loc,indices);
        } else { image(value,unit); syncDepthCompare(value); gl.uniform1i(loc,unit++); }
      } else if (type===gl.FLOAT_MAT4) gl.uniformMatrix4fv(loc,false,components(value));
      else if (type===gl.FLOAT_MAT3) gl.uniformMatrix3fv(loc,false,components(value));
      else if (vectors.has(type)) gl[vectors.get(type)](loc,components(value));
      else throw new Error(`Unsupported GL uniform ${name}`);
    }
  }
  const types = new Map([[Float32Array,gl.FLOAT],[Uint8Array,gl.UNSIGNED_BYTE],[Int8Array,gl.BYTE],[Uint16Array,gl.UNSIGNED_SHORT],
    [Int16Array,gl.SHORT],[Uint32Array,gl.UNSIGNED_INT],[Int32Array,gl.INT]]);
  function releaseVAO(geo,p) {
    gl.deleteVertexArray(geo.vaos.get(p).vao);
    geo.vaos.delete(p); p.vaos.delete(geo);
  }
  function upload(geo,key,a,target,bound) {
    let r = geo.buffers.get(key);
    if (!r) { geo.buffers.set(key,r = {buffer:gl.createBuffer()}); renderer.info.memory.buffers++; }
    if (r.attr!==a || r.version!==a.version || r.array!==a.array) {
      gl.bindBuffer(target,r.buffer);
      if (r.attr===a && r.bytes===a.array.byteLength) {
        const ranges = r.version+1===a.version && a.updateRanges;
        let partial = ranges?.length;
        for (let i=0;i<partial;i++) {
          const {start,count} = ranges[i];
          if (!(start>=0 && count>0 && start+count<=a.array.length)) { partial = 0; break; }
        }
        if (partial) {
          for (const {start,count} of ranges) gl.bufferSubData(target,start*a.array.BYTES_PER_ELEMENT,a.array,start,count);
        } else gl.bufferSubData(target,0,a.array);
      } else gl.bufferData(target,a.array,gl.STATIC_DRAW);
      r.version = a.version; r.attr = a; r.array = a.array; r.bytes = a.array.byteLength;
    } else if (target===gl.ELEMENT_ARRAY_BUFFER && bound!==r.buffer) gl.bindBuffer(target,r.buffer);
    return r.buffer;
  }
  function vertices(p,draw,last) {
    const {geometry:g,material} = draw, attrs = attributesFor(draw);
    let geo = geometries.get(g);
    if (!geo) geo = track(renderer,geometries,g,{vaos:new Map(),buffers:new Map()},r => {
      for (const program of r.vaos.keys()) releaseVAO(r,program);
      for (const b of r.buffers.values()) gl.deleteBuffer(b.buffer);
      renderer.info.memory.buffers -= r.buffers.size;
    },'geometries');
    let config = geo.vaos.get(p);
    if (!config) {
      geo.vaos.set(p,config = {vao:gl.createVertexArray(),slots:[]});
      p.vaos.add(geo);
    }
    if (last.vao!==config.vao) gl.bindVertexArray(last.vao=config.vao);
    let layout = material.vertexLayout ?? p.spec?.vertexLayout;
    if (typeof layout==='function') layout = layout(material,g);
    for (const {name,integer,location,cols} of p.attrs) {
      let spec;
      if (layout) for (let i=0;i<layout.length;i++) {
        const l = layout[i];
        if (l.name===name || l.location===location) { spec = l; break; }
      }
      const key = spec?.name ?? name, a = attrs[key], old = config.slots[location];
      if (!a) {
        if (old) for (let j=0;j<cols;j++) gl.disableVertexAttribArray(location+j);
        config.slots[location] = null; continue;
      }
      const buffer = upload(geo,key,a,gl.ARRAY_BUFFER);
      const n = a.itemSize/cols, bytes = a.array.BYTES_PER_ELEMENT, scalar = types.get(a.array.constructor);
      const stride = spec?.arrayStride ?? a.itemSize*bytes, base = spec?.offset ?? 0;
      const divisor = a.meshPerAttribute ?? +(spec?.stepMode==='instance' || key==='instanceMatrix' || key==='instanceColor');
      // Versions affect contents, not pointers. Shared geometry can still change
      // instance streams or acquire a different attribute layout between draws.
      if (old && old.buffer===buffer && old.n===n && old.scalar===scalar && old.stride===stride && old.base===base &&
          old.normalized===a.normalized && old.divisor===divisor) continue;
      gl.bindBuffer(gl.ARRAY_BUFFER,buffer);
      for (let j=0;j<cols;j++) {
        const i = location+j, offset = base+j*n*bytes;
        if (!old) gl.enableVertexAttribArray(i);
        if (integer) gl.vertexAttribIPointer(i,n,scalar,stride,offset);
        else gl.vertexAttribPointer(i,n,scalar,a.normalized,stride,offset);
        if (!old || old.divisor!==divisor) gl.vertexAttribDivisor(i,divisor);
      }
      config.slots[location] = {buffer,n,scalar,stride,base,normalized:a.normalized,divisor};
    }
    if (g.index) config.index = upload(geo,null,g.index,gl.ELEMENT_ARRAY_BUFFER,config.index);
  }
  function draw(f,settings,scene,camera) {
    const rt = renderer.getRenderTarget(), buffers = rt?.count>1 && target(rt).buffers;
    const last = {}, modes = {'point-list':gl.POINTS,'line-list':gl.LINES,'line-strip':gl.LINE_STRIP,'triangle-list':gl.TRIANGLES};
    try {
      programmableDraws(f,settings,scene,camera,d => {
        const p = program(d.material,d.geometry);
        if (last.program!==p) {
          if (buffers) gl.drawBuffers(buffers.map((b,i) => p.outputs.has(i) ? b : gl.NONE));
          gl.useProgram(p.p); last.program = p;
        }
        state(gl,d.material,last); vertices(p,d,last); uniforms(p,d,camera,settings,scene,last);
        const mode = modes[d.topology];
        const index = d.geometry.index?.array;
        if (index) gl.drawElementsInstanced(mode,d.count,types.get(index.constructor),d.start*index.BYTES_PER_ELEMENT,d.instanceCount);
        else gl.drawArraysInstanced(mode,d.start,d.count,d.instanceCount);
      },{});
    } finally {
      if (buffers) gl.drawBuffers(buffers);
      gl.bindVertexArray(null); gl.disable(gl.STENCIL_TEST); gl.disable(gl.POLYGON_OFFSET_FILL); gl.disable(gl.BLEND);
      gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.depthMask(true); gl.stencilMask(255);
      gl.colorMask(true,true,true,true); gl.blendEquation(gl.FUNC_ADD); gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
    }
  }
  function precompile(f,settings,scene,camera) {
    programmableDraws(f,settings,scene,camera,d => program(d.material,d.geometry),{});
  }
  return {bind,viewport,clear,finish,image,draw,precompile,dispose:() => releaseCaches(programs,geometries,targets,images,depths)};
}
