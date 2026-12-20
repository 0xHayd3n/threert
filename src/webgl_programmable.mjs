import {BC1Format,BC3Format,BC4Format,BC5Format,BC7Format,NearestFilter,LinearFilter,RepeatWrapping,MirroredRepeatWrapping} from './scene.impl.mjs';
import {createCapabilities} from './renderer_common.mjs';
import {emptyVolume,textureLevels,cubeFaces,checkRead,track,releaseCaches,attributesFor,unwrap,components,standardUniforms,programmableDraws} from './programmable_common.mjs';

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
function state(gl,m) {
  function toggle(flag,on) { if (on) gl.enable(flag); else gl.disable(flag); }
  toggle(gl.CULL_FACE,m.side!==2); gl.cullFace(m.side===1 ? gl.FRONT : gl.BACK);
  toggle(gl.DEPTH_TEST,m.depthTest!==false); gl.depthMask(m.depthWrite ?? !m.transparent);
  gl.depthFunc([gl.NEVER,gl.ALWAYS,gl.LESS,gl.LEQUAL,gl.EQUAL,gl.GEQUAL,gl.GREATER,gl.NOTEQUAL][m.depthFunc] ?? gl.LEQUAL);
  toggle(gl.POLYGON_OFFSET_FILL,m.polygonOffset); if (m.polygonOffset) gl.polygonOffset(m.polygonOffsetFactor,m.polygonOffsetUnits);
  toggle(gl.STENCIL_TEST,m.stencilWrite);
  if (m.stencilWrite) {
    gl.stencilMask(m.stencilWriteMask ?? m.stencilMask); gl.stencilFunc(m.stencilFunc,m.stencilRef,m.stencilFuncMask ?? m.stencilMask);
    gl.stencilOp(m.stencilFail,m.stencilZFail,m.stencilZPass);
  }
  const b = m.blending ?? 1;
  toggle(gl.BLEND,b>1 || (b===1 && m.transparent));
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
  const write = m.colorWrite!==false; gl.colorMask(write,write,write,write);
}

export function webglProgrammable(renderer,link,aniso,timer) {
  const {gl,domElement:canvas} = renderer;
  const targets = new Map(), images = new Map(), geometries = new Map(), programs = new Map(), depths = new Map();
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
    gl.texParameteri(type,gl.TEXTURE_MIN_FILTER,nearest || t.minFilter===NearestFilter ? gl.NEAREST : mips && t.minFilter!==LinearFilter ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
    gl.texParameteri(type,gl.TEXTURE_MAG_FILTER,nearest || t.magFilter===NearestFilter ? gl.NEAREST : gl.LINEAR);
  }
  function textureType(t) {
    return t.isCubeTexture ? gl.TEXTURE_CUBE_MAP : t.isData3DTexture ? gl.TEXTURE_3D :
      t.isDataArrayTexture || t.isCompressedArrayTexture ? gl.TEXTURE_2D_ARRAY : tex;
  }
  function attachment(t,internal,{width,height,depth} = t) {
    const texture = gl.createTexture(), type = textureType(t); gl.bindTexture(type,texture);
    const levels = t.isDepthTexture ? 1 : 1+Math.floor(Math.log2(Math.max(width,height,t.isData3DTexture ? depth : 1)));
    if (t.isData3DTexture || t.isDataArrayTexture) gl.texStorage3D(type,levels,internal,width,height,depth);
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
    const colorFormat = formats[rt.format]?.[0];
    if (!colorFormat || rt.isDisposed) throw new Error('Invalid GL target');
    const depthFormat = stencil ? gl.DEPTH24_STENCIL8 : dt?.format==='depth32float' ? gl.DEPTH_COMPONENT32F : gl.DEPTH_COMPONENT24;
    const point = stencil ? gl.DEPTH_STENCIL_ATTACHMENT : gl.DEPTH_ATTACHMENT;
    let item = targets.get(rt);
    if (!item || item.version!==rt.version || item.dt!==dt || (dt && depths.get(dt)!==item.depth)) {
      item?.dispose();
      const colors = textures.map(t => attachment(t,colorFormat,rt)), views = new Map();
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
    gl.drawBuffers(buffers);
    // ANGLE/D3D11 cannot pair a 3D slice and a depth buffer in the same
    // framebuffer. Keep the slice attached for resolve/readback and blit to it.
    const depth = rt.depthBuffer || stencil || dt, separate = rt.isWebGL3DRenderTarget && depth;
    if (dt && !level && !separate) gl.framebufferTexture2D(fb,point,tex,item.depth.texture,0);
    if (samples>1 || separate) {
      check(); sub.draw = gl.createFramebuffer(); gl.bindFramebuffer(fb,sub.draw);
      for (const b of buffers) renderbuffer(colorFormat,b);
      gl.drawBuffers(buffers);
    }
    if (dt && !level && separate && samples===1) gl.framebufferTexture2D(fb,point,tex,item.depth.texture,0);
    if (depth && (!dt || level || samples>1)) renderbuffer(depthFormat,point);
    check();
    if (dt && !level && separate && samples>1) {
      sub.depthResolve = gl.createFramebuffer(); gl.bindFramebuffer(fb,sub.depthResolve);
      gl.framebufferTexture2D(fb,point,tex,item.depth.texture,0);
      gl.readBuffer(gl.NONE); gl.drawBuffers([gl.NONE]); check();
    }
    return sub;
  }
  function bind() {
    const t = target(renderer.getRenderTarget());
    gl.bindFramebuffer(fb,t.draw); gl.viewport(0,0,t.width,t.height); return t;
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
    const dest = half ? new Float16Array(out.buffer,out.byteOffset,w*h*n) : out;
    for (let i=0;i<w*h;i++) for (let j=0;j<n;j++) dest[n*i+j] = data[4*i+j];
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
    if (item.version!==undefined && item.version===t.version && !t.layerUpdates?.size) return;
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
    parameters(t,type,t.generateMipmaps || t.mipmaps?.length>1,storageFormat); item.version = t.version;
  }

  function program(material,g) {
    const colored = !!(material.vertexColors && g.attributes.color), dashed = !!material.isLineDashedMaterial;
    const spec = material.isShaderMaterial ? renderer.shaderFamilies.match(material) : null;
    let item = programs.get(material);
    if (item && item.version===material.version && item.spec===spec && item.map===!!material.map && item.colored===colored && item.dashed===dashed) return item;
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
    const p = link(source(shader.vertexShader,true,material),source(shader.fragmentShader,false,material));
    const attrs = [], uniforms = [];
    for (let i=0;i<gl.getProgramParameter(p,gl.ACTIVE_ATTRIBUTES);i++) {
      const {name,type} = gl.getActiveAttrib(p,i), location = gl.getAttribLocation(p,name);
      if (location>=0) attrs.push({name,type,location});
    }
    for (let i=0;i<gl.getProgramParameter(p,gl.ACTIVE_UNIFORMS);i++) {
      const {name,type} = gl.getActiveUniform(p,i), loc = gl.getUniformLocation(p,name);
      if (loc!==null) uniforms.push({name:name.replace(/\[0\]$/,''),type,loc});
    }
    renderer.info.programs.push(p);
    const outputs = new Set();
    for (const [,i] of shader.fragmentShader.matchAll(/layout\s*\(\s*location\s*=\s*(\d+)\s*\)\s*out\b/g)) outputs.add(+i);
    if (!outputs.size) outputs.add(0);
    return track(renderer,programs,material,{p,attrs,uniforms,spec,outputs,colored,dashed,version:material.version,map:!!material.map},() => {
      gl.deleteProgram(p); renderer.info.programs.splice(renderer.info.programs.indexOf(p),1);
    });
  }
  const vectors = new Map();
  for (const [types,suffix] of [[[gl.FLOAT,gl.FLOAT_VEC2,gl.FLOAT_VEC3,gl.FLOAT_VEC4],'fv'],
    [[gl.INT,gl.INT_VEC2,gl.INT_VEC3,gl.INT_VEC4],'iv'],[[gl.BOOL,gl.BOOL_VEC2,gl.BOOL_VEC3,gl.BOOL_VEC4],'iv'],
    [[gl.UNSIGNED_INT,gl.UNSIGNED_INT_VEC2,gl.UNSIGNED_INT_VEC3,gl.UNSIGNED_INT_VEC4],'uiv']]) {
    types.forEach((type,i) => vectors.set(type,`uniform${i+1}${suffix}`));
  }
  function uniforms(program,draw,camera,settings,scene) {
    const {material,object} = draw, standard = standardUniforms(object,camera,material,true,settings,scene);
    let unit = 0;
    for (const {name,type,loc} of program.uniforms) {
      const value = unwrap(draw.uniforms?.[name] ?? material.uniforms?.[name] ?? standard[name]) ?? (type===gl.SAMPLER_3D ? emptyVolume : null);
      if (value==null) continue;
      if ([gl.SAMPLER_2D,gl.SAMPLER_CUBE,gl.SAMPLER_2D_ARRAY,gl.SAMPLER_2D_SHADOW,gl.SAMPLER_3D].includes(type)) {
        const indices = (Array.isArray(value) ? value : [value]).map(t => { image(t,unit); return unit++; });
        gl.uniform1iv(loc,indices);
      } else if (type===gl.FLOAT_MAT4) gl.uniformMatrix4fv(loc,false,components(value));
      else if (type===gl.FLOAT_MAT3) gl.uniformMatrix3fv(loc,false,components(value));
      else if (vectors.has(type)) gl[vectors.get(type)](loc,components(value));
      else throw new Error(`Unsupported GL uniform ${name}`);
    }
  }
  const types = new Map([[Float32Array,gl.FLOAT],[Uint8Array,gl.UNSIGNED_BYTE],[Int8Array,gl.BYTE],[Uint16Array,gl.UNSIGNED_SHORT],
    [Int16Array,gl.SHORT],[Uint32Array,gl.UNSIGNED_INT],[Int32Array,gl.INT]]);
  function vertices(p,draw) {
    const {geometry:g,material} = draw, attrs = attributesFor(draw);
    let geo = geometries.get(g);
    if (!geo) geo = track(renderer,geometries,g,{vao:gl.createVertexArray(),buffers:new Map(),enabled:[]},r => {
      gl.deleteVertexArray(r.vao); for (const b of r.buffers.values()) gl.deleteBuffer(b.buffer);
      renderer.info.memory.buffers -= r.buffers.size;
    },'geometries');
    gl.bindVertexArray(geo.vao);
    for (const i of geo.enabled) gl.disableVertexAttribArray(i);
    geo.enabled.length = 0;
    function upload(key,a,target) {
      let r = geo.buffers.get(key);
      if (!r) { geo.buffers.set(key,r = {buffer:gl.createBuffer()}); renderer.info.memory.buffers++; }
      gl.bindBuffer(target,r.buffer);
      if (r.attr!==a || r.version!==a.version) {
        if (r.attr===a && r.bytes===a.array.byteLength) {
          const ranges = r.version+1===a.version && a.updateRanges;
          if (ranges?.length && ranges.every(({start,count}) => start>=0 && count>0 && start+count<=a.array.length)) {
            for (const {start,count} of ranges) gl.bufferSubData(target,start*a.array.BYTES_PER_ELEMENT,a.array,start,count);
          } else gl.bufferSubData(target,0,a.array);
        } else gl.bufferData(target,a.array,gl.STATIC_DRAW);
        r.version = a.version; r.attr = a; r.bytes = a.array.byteLength;
      }
    }
    const layout = material.vertexLayout ?? p.spec?.vertexLayout;
    for (const {name,type,location} of p.attrs) {
      const spec = layout?.find(l => l.name===name || l.location===location);
      const key = spec?.name ?? name, a = attrs[key]; if (!a) continue;
      upload(key,a,gl.ARRAY_BUFFER);
      const cols = type===gl.FLOAT_MAT4 ? 4 : type===gl.FLOAT_MAT3 ? 3 : 1, n = a.itemSize/cols;
      const bytes = a.array.BYTES_PER_ELEMENT, scalar = types.get(a.array.constructor);
      const integer = vectors.get(type)?.endsWith('iv');
      for (let j=0;j<cols;j++) {
        const i = location+j, stride = spec?.arrayStride ?? a.itemSize*bytes, offset = (spec?.offset ?? 0)+j*n*bytes;
        gl.enableVertexAttribArray(i); geo.enabled.push(i);
        if (integer) gl.vertexAttribIPointer(i,n,scalar,stride,offset);
        else gl.vertexAttribPointer(i,n,scalar,a.normalized,stride,offset);
        gl.vertexAttribDivisor(i,a.meshPerAttribute ?? +(spec?.stepMode==='instance' || key==='instanceMatrix' || key==='instanceColor'));
      }
    }
    if (g.index) upload(null,g.index,gl.ELEMENT_ARRAY_BUFFER);
  }
  function draw(f,settings,scene,camera) {
    const rt = renderer.getRenderTarget(), buffers = rt?.count>1 && target(rt).buffers;
    try {
      programmableDraws(f,settings,scene,camera,d => {
        const p = program(d.material,d.geometry);
        if (buffers) gl.drawBuffers(buffers.map((b,i) => p.outputs.has(i) ? b : gl.NONE));
        gl.useProgram(p.p); state(gl,d.material); vertices(p,d); uniforms(p,d,camera,settings,scene);
        const mode = {'point-list':gl.POINTS,'line-list':gl.LINES,'line-strip':gl.LINE_STRIP,'triangle-list':gl.TRIANGLES}[d.topology];
        const index = d.geometry.index?.array;
        if (index) gl.drawElementsInstanced(mode,d.count,types.get(index.constructor),d.start*index.BYTES_PER_ELEMENT,d.instanceCount);
        else gl.drawArraysInstanced(mode,d.start,d.count,d.instanceCount);
      });
    } finally {
      if (buffers) gl.drawBuffers(buffers);
      gl.bindVertexArray(null); gl.disable(gl.STENCIL_TEST); gl.disable(gl.POLYGON_OFFSET_FILL); gl.disable(gl.BLEND);
      gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.depthMask(true); gl.stencilMask(255);
      gl.colorMask(true,true,true,true); gl.blendEquation(gl.FUNC_ADD); gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
    }
  }
  return {bind,clear,finish,image,draw,dispose:() => releaseCaches(programs,geometries,targets,images,depths)};
}
