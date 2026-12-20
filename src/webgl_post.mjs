import {projectionZeroToOne, toneIndex, vogelDisk} from './renderer_common.mjs';

const fullscreen = `#version 300 es
out vec2 uv;
void main() {
  uv = vec2((gl_VertexID<<1)&2, gl_VertexID&2);
  gl_Position = vec4(uv*2.-1.,0.,1.);
}`;
const pixel = `#version 300 es
precision highp float;
in vec2 uv;
out vec4 color;
uniform sampler2D src;
vec3 rgb(vec2 p) { return texture(src,p).rgb; }
`;
const bloom = pixel + `
uniform vec2 dir;
uniform float threshold;
vec3 sampleGlow(vec2 p) {
  vec3 c = rgb(p);
  float lum = max(.001,dot(c,vec3(.2126,.7152,.0722)));
  return c*max(lum-threshold,0.)/lum;
}
void main() {
  vec3 light = .227027*sampleGlow(uv)
    + .316216*(sampleGlow(uv+1.384615*dir)+sampleGlow(uv-1.384615*dir))
    + .070270*(sampleGlow(uv+3.230769*dir)+sampleGlow(uv-3.230769*dir));
  color = vec4(light,1.);
}`;
const composite = toneMap => pixel + toneMap + `
uniform sampler2D glow;
uniform highp sampler2D depth;
uniform float strength;
uniform bool ssao;
uniform vec4 projection;
uniform float focal;
float distanceAt(vec2 p) {
  float z = texture(depth,p).r;
  return (projection.w*z-projection.z)/(projection.x-projection.y*z);
}
float occlusion() {
  float center = distanceAt(uv);
  vec2 px = 1./vec2(textureSize(depth,0));
  float radius = clamp(focal/max(.001,center),2.,28.);
  const vec2 disk[9] = vec2[9](${vogelDisk.map(xy => `vec2(${xy})`).join(',')});
  float blocked = 0.;
  for (int i=0;i<9;i++) {
    float dz = center-distanceAt(uv+disk[i]*radius*px);
    blocked += smoothstep(.02,.14,dz)*(1.-smoothstep(.18,.85,dz));
  }
  return 1.-blocked*(.7/9.);
}
void main() {
  vec3 c = rgb(uv);
  if (ssao) c *= occlusion();
  if (strength>0.) c += strength*texture(glow,uv).rgb;
  color = vec4(toneMap(c),1.);
}`;
const fxaa = pixel + `
float luma(vec3 c) { return dot(c,vec3(.299,.587,.114)); }
void main() {
  vec2 px = 1./vec2(textureSize(src,0));
  vec3 center = rgb(uv);
  float m = luma(center), nw = luma(rgb(uv-px)), ne = luma(rgb(uv+px*vec2(1,-1)));
  float sw = luma(rgb(uv+px*vec2(-1,1))), se = luma(rgb(uv+px));
  float lo = min(m,min(min(nw,ne),min(sw,se))), hi = max(m,max(max(nw,ne),max(sw,se)));
  if (hi-lo < max(.0312,hi*.125)) { color = vec4(center,1.); return; }
  vec2 d = vec2((sw+se)-(nw+ne),(nw+sw)-(ne+se));
  float reduce = max((nw+ne+sw+se)*.03125,.0078125);
  vec2 dir = px*clamp(d/(min(abs(d.x),abs(d.y))+reduce),-8.,8.);
  vec3 a = .5*(rgb(uv-dir/6.)+rgb(uv+dir/6.));
  vec3 b = .5*a+.25*(rgb(uv-dir*.5)+rgb(uv+dir*.5));
  color = vec4(luma(b)<lo || luma(b)>hi ? a : b,1.);
}`;

// Framebuffer attachments have one owner. Programs survive canvas resizes;
// MSAA storage, resolve textures and post-process targets do not.
export function createPost(gl,link,toneMap,samples) {
  const programs = [];
  function program(source,names) {
    const p = link(fullscreen,source);
    programs.push(p);
    return {p,...Object.fromEntries(names.map(name => [name,gl.getUniformLocation(p,name)]))};
  }
  const blur = program(bloom,['threshold','dir']);
  const output = program(composite(toneMap),
    ['glow','depth','strength','ssao','projection','focal','uTone','uExposure']);
  const aa = program(fxaa,[]);
  gl.useProgram(output.p); gl.uniform1i(output.glow,1); gl.uniform1i(output.depth,2);
  const fb = gl.FRAMEBUFFER, tex = gl.TEXTURE_2D, rb = gl.RENDERBUFFER;
  const textures = [], buffers = [], frames = [];
  let scene, msaa, ping, pong, display;
  function release() {
    for (const f of frames.splice(0)) gl.deleteFramebuffer(f);
    for (const t of textures.splice(0)) gl.deleteTexture(t);
    for (const r of buffers.splice(0)) gl.deleteRenderbuffer(r);
    scene = msaa = ping = pong = display = null;
  }
  function target(w,h,format,withDepth=false,multi=false) {
    const fbo = gl.createFramebuffer(); frames.push(fbo); gl.bindFramebuffer(fb,fbo);
    function attach(type,format) {
      if (multi) {
        const r = gl.createRenderbuffer(); buffers.push(r); gl.bindRenderbuffer(rb,r);
        gl.renderbufferStorageMultisample(rb,samples,format,w,h);
        gl.framebufferRenderbuffer(fb,type,rb,r); return;
      }
      const t = gl.createTexture(); textures.push(t); gl.bindTexture(tex,t);
      gl.texStorage2D(tex,1,format,w,h);
      const filter = type===gl.DEPTH_ATTACHMENT ? gl.NEAREST : gl.LINEAR;
      gl.texParameteri(tex,gl.TEXTURE_MIN_FILTER,filter); gl.texParameteri(tex,gl.TEXTURE_MAG_FILTER,filter);
      gl.texParameteri(tex,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE); gl.texParameteri(tex,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
      gl.framebufferTexture2D(fb,type,tex,t,0); return t;
    }
    const color = attach(gl.COLOR_ATTACHMENT0,format), depth = withDepth && attach(gl.DEPTH_ATTACHMENT,gl.DEPTH_COMPONENT24);
    if (gl.checkFramebufferStatus(fb)!==gl.FRAMEBUFFER_COMPLETE) throw new Error('Incomplete GL post target');
    return {w,h,fbo,color,depth};
  }
  function begin(w,h,settings) {
    if (scene?.w!==w || scene.h!==h || !!display!==settings.fxaa || !!ping!==settings.bloom) {
      release(); gl.activeTexture(gl.TEXTURE0);
      scene = target(w,h,gl.RGBA16F,true);
      if (samples>1) msaa = target(w,h,gl.RGBA16F,true,true);
      if (settings.bloom) {
        ping = target(Math.max(1,w>>1),Math.max(1,h>>1),gl.RGBA16F);
        pong = target(ping.w,ping.h,gl.RGBA16F);
      }
      if (settings.fxaa) display = target(w,h,gl.RGBA8);
    }
    gl.bindFramebuffer(fb,(msaa || scene).fbo);
  }
  function end(settings,camera) {
    const {w,h} = scene;
    gl.disable(gl.DEPTH_TEST); gl.disable(gl.CULL_FACE); gl.bindVertexArray(null);
    if (msaa) {
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,scene.fbo);
      gl.blitFramebuffer(0,0,w,h,0,0,w,h,gl.COLOR_BUFFER_BIT | (settings.ssao ? gl.DEPTH_BUFFER_BIT : 0),gl.NEAREST);
    }
    function draw(src,dst) {
      gl.bindFramebuffer(fb,dst?.fbo ?? null); gl.viewport(0,0,dst?.w ?? w,dst?.h ?? h);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(tex,src.color); gl.drawArrays(gl.TRIANGLES,0,3);
    }
    if (ping) {
      gl.useProgram(blur.p); gl.uniform1f(blur.threshold,settings.bloomThreshold); gl.uniform2f(blur.dir,1/ping.w,0);
      draw(scene,ping);
      gl.uniform1f(blur.threshold,0); gl.uniform2f(blur.dir,0,1/ping.h); draw(ping,pong);
    }
    gl.useProgram(output.p);
    const p = projectionZeroToOne(camera).elements;
    gl.uniform4f(output.projection,p[10],p[11],p[14],p[15]); gl.uniform1f(output.focal,p[5]*h*.075);
    gl.uniform1i(output.ssao,settings.ssao); gl.uniform1f(output.strength,pong ? settings.bloomStrength : 0);
    gl.uniform1i(output.uTone,toneIndex(settings.toneMapping)); gl.uniform1f(output.uExposure,settings.toneMappingExposure);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(tex,pong?.color ?? scene.color);
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(tex,scene.depth);
    draw(scene,display);
    if (display) { gl.useProgram(aa.p); draw(display,null); }
    gl.enable(gl.DEPTH_TEST);
  }
  return {begin,end,release,dispose() { release(); for (const p of programs) gl.deleteProgram(p); }};
}
