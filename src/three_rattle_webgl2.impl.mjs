import { MAX_LIGHTS, MAX_FACES, SHADOW_SIZE, finishFrame, FRAME_FLOATS, OBJECT_FLOATS, frameFor, geometryData, geometryVersion, objectData, mapsFor, instancesFor, toneIndex, vogelDisk, GpuMedian, RendererSettings } from './renderer_common.mjs';
import { environmentData } from './ibl.mjs';
import { instanceStream } from './webgl_stream.mjs';
import { WebXRManager } from './three_xr.mjs';
import { createPost } from './webgl_post.mjs';
import { webglProgrammable, effectsGLSL } from './webgl_programmable.mjs';
import { prepareGroups, afterFixed, textureFormat, backgroundFrame } from './programmable_common.mjs';

const blocks = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
struct Light { vec4 posKind, rgbRange, axisOuter, params, halfX, halfY, shadow; };
layout(std140) uniform Frame {
  mat4 vp, view;
  vec4 eyeShadow, skyCount, ground;
  Light lights[${MAX_LIGHTS}]; vec4 sh[9], atlas; mat4 shadowVP[${MAX_FACES}];
};
layout(std140) uniform ObjectData {
  mat4 model; vec4 base, glowRough, lobes, effects, uvNormal, fx[10];
  vec4 spec, maps, surface, reference, options, glass, absorb, velvet, film, extra, morphWeights[2], offsets[2];
};
`;
const vertex = blocks + /* glsl */ `
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in vec2 uv;
layout(location=3) in uvec4 joints;
layout(location=4) in vec4 weights;
layout(location=5) in mat4 instanceMatrix;
layout(location=9) in vec4 instanceColor;
layout(location=10) in vec4 vertexColor;
uniform mat4 uBonePalette[56];
uniform int uKind;
uniform bool uDepth;
uniform int uFace;
uniform highp sampler2D uDisplacement, uMorph;
out vec3 vWorld, vNormal;
out vec2 vUV;
out vec4 vTint;
void main() {
  mat4 m = model; vTint = vec4(1.);
  if (uKind == 1) { m *= instanceMatrix; vTint = instanceColor; }
  if (uKind == 2) {
    m *= uBonePalette[joints.x]*weights.x + uBonePalette[joints.y]*weights.y
       + uBonePalette[joints.z]*weights.z + uBonePalette[joints.w]*weights.w;
  }
  if (fx[1].w>0.) vTint *= vertexColor;
  vec3 pos = position, norm = normal;
  for (int k=0;k<int(extra.y);k++) {
    int index = 2*(gl_VertexID+int(offsets[k/4][k%4])), width = textureSize(uMorph,0).x;
    ivec2 xy = ivec2(index%width,index/width); float weight = morphWeights[k/4][k%4];
    pos += weight*texelFetch(uMorph,xy,0).xyz; norm += weight*texelFetch(uMorph,xy+ivec2(1,0),0).xyz;
  }
  vUV = uv*uvNormal.xy+extra.zw;
  if (surface.y!=0. || surface.z!=0.) pos += normalize(norm)*(textureLod(uDisplacement,vUV,0.).r*surface.y+surface.z);
  vec4 world = m*vec4(pos,1.);
  vWorld = world.xyz; vNormal = transpose(inverse(mat3(m)))*normalize(norm);
  gl_Position = (uDepth ? shadowVP[uFace] : vp)*world;
  gl_Position.z = gl_Position.z*2.-gl_Position.w;
}`;
const fragment = blocks + /* glsl */ `
in vec3 vWorld, vNormal;
in vec2 vUV;
in vec4 vTint;
out vec4 outColor;
uniform highp sampler2D uBase, uNormal, uOrm, uEmissive;
uniform highp sampler2D uShadow, uRoughness, uMetalness, uAO, uAlpha, uBump, uLight, uEnv, uAux, uScene;
uniform highp samplerCube uPmrem;
uniform highp sampler2D uBrdf;
uniform bool uHDR;
`;
const depthFragment = blocks + /* glsl */ `
${effectsGLSL}
uniform int uLightIndex;
uniform highp sampler2D uBase, uAlpha;
in vec3 vWorld;
in vec2 vUV;
void main() {
  if (maps.w>0.) {
    int mask = int(fx[3].z); float alpha = base.a;
    if ((mask & 1)!=0) alpha *= texture(uBase,vUV).a;
    if ((mask & 128)!=0) alpha *= texture(uAlpha,vUV).g;
    if (alpha<maps.w) discard;
  }
  fogVisibility(vWorld);
  Light light = lights[uLightIndex];
  gl_FragDepth = light.posKind.w==1. ? clamp((distance(vWorld,light.posKind.xyz)-light.shadow.x)/(light.shadow.y-light.shadow.x),0.,1.) : gl_FragCoord.z;
}`;
const toneMap = /* glsl */ `
uniform float uExposure;
uniform int uTone;
vec3 toneMap(vec3 x) {
  x = max(x*(uTone == 5 ? 1. : uExposure),vec3(0.));
  if (uTone == 1) x = x*(2.51*x+0.03)/(x*(2.43*x+0.59)+0.14);
  if (uTone == 2) {
    mat3 inset = mat3(.842479,.042328,.042375,.078433,.878469,.078434,.079224,.079166,.879142);
    mat3 outset = mat3(1.196879,-.052897,-.052972,-.098020,1.151903,-.098043,-.099030,-.098961,1.151073);
    x = clamp((log2(max(inset*x,vec3(1e-8)))+12.47393)/16.5,0.,1.);
    vec3 x2 = x*x, x4 = x2*x2;
    vec3 y = 15.5*x4*x2-40.14*x4*x+31.96*x4-6.868*x2*x+.4298*x2+.1191*x-.00232;
    x = pow(clamp(outset*y,0.,1.),vec3(2.2));
  }
  if (uTone == 3) x /= 1.+x;
  if (uTone == 4) {
    x = max(x-.004,vec3(0.));
    x = pow((x*(6.2*x+.5))/(x*(6.2*x+1.7)+.06),vec3(2.2));
  }
  return mix(1.055*pow(x,vec3(1./2.4))-.055,12.92*x,lessThanEqual(x,vec3(.0031308)));
}
`;
const surface = /* glsl */ `
${effectsGLSL}
vec3 perturb(vec3 n) {
  vec3 dx = dFdx(vWorld), dy = dFdy(vWorld), a = cross(dy,n), b = cross(n,dx);
  vec2 du = dFdx(vUV), dv = dFdy(vUV);
  vec3 t = a*du.x+b*dv.x, s = a*du.y+b*dv.y;
  float scale = inversesqrt(max(max(dot(t,t),dot(s,s)),1e-16));
  float det = dot(dx,a);
  vec3 m = vec3(0.,0.,1.), bump = vec3(0.);
  if (uvNormal.z!=0. || uvNormal.w!=0.) m = texture(uNormal,vUV).rgb*2.-1.;
  if (maps.z!=0.) {
    float height = texture(uBump,vUV).r*maps.z;
    bump = (a*dFdx(height)+b*dFdy(height))*sign(det)/max(abs(det),1e-12);
  }
  return normalize(n*max(m.z,.01)+(t*m.x*uvNormal.z+s*m.y*uvNormal.w)*scale*sign(det)-bump);
}
int cubeFace(vec3 d) {
  vec3 a = abs(d);
  if (a.x>=max(a.y,a.z)) return d.x<0. ? 1 : 0;
  if (a.y>=a.z) return d.y<0. ? 3 : 2;
  return d.z<0. ? 5 : 4;
}
float visibility(Light light,vec3 n) {
  if (eyeShadow.w*effects.z<.5 || light.params.z<1.) return 1.;
  bool point = light.posKind.w==1.; vec3 pos = vWorld+n*light.shadow.z;
  int id = int(light.params.z)-1+(point ? cubeFace(pos-light.posKind.xyz) : 0);
  vec4 q = shadowVP[id]*vec4(pos,1.); vec3 p = q.xyz/q.w; p.xy = .5*p.xy+.5;
  if (q.w<=0. || any(lessThan(p,vec3(0.))) || any(greaterThan(p,vec3(1.)))) return 1.;
  float d = (point ? clamp((distance(light.posKind.xyz,pos)-light.shadow.x)/(light.shadow.y-light.shadow.x),0.,1.) : p.z)+light.params.w;
  int mode = int(atlas.x), grid = int(atlas.y); float size = atlas.z;
  ivec2 origin = ivec2(id%grid,id/grid)*int(size);
  const vec2 disk[9] = vec2[9](${vogelDisk.map(xy => `vec2(${xy})`).join(',')});
  float sum = 0., weight = 0.; vec2 moments = vec2(0.);
  for (int i=0; i<(mode==0 ? 1 : 9); i++) {
    vec2 delta = vec2(i%3-1,i/3-1); float w = 1.;
    if (mode==0) delta = vec2(0.);
    if (mode==2) { delta = disk[i]*1.6; w = 1./(1.+dot(delta,delta)*.25); }
    if (mode==3) delta *= 3.;
    ivec2 xy = origin+ivec2(clamp(p.xy*size+delta,vec2(0.),vec2(size-1.)));
    float z = texelFetch(uShadow,xy,0).r; weight += w;
    sum += d<=z ? w : 0.; moments += vec2(z,z*z)*w;
  }
  float lit = sum/weight;
  if (mode==3) {
    moments /= weight; float variance = max(moments.y-moments.x*moments.x,1e-9);
    float diff = max(0.,d-moments.x); lit = variance/(variance+diff*diff);
  }
  return mix(1.,lit,light.shadow.w);
}
vec3 probe(vec3 n) {
  return sh[0].xyz*.886227+1.023328*(sh[1].xyz*n.y+sh[2].xyz*n.z+sh[3].xyz*n.x)
    +.858086*(sh[4].xyz*n.x*n.y+sh[5].xyz*n.y*n.z+sh[7].xyz*n.x*n.z)
    +sh[6].xyz*(.743125*n.z*n.z-.247708)+sh[8].xyz*.429043*(n.x*n.x-n.y*n.y);
}
float triangleAngle(vec3 a,vec3 b,vec3 c) {
  return 2.*atan(abs(dot(a,cross(b,c))),1.+dot(a,b)+dot(b,c)+dot(c,a));
}
float area(Light light,vec3 d) {
  if (dot(light.axisOuter.xyz,d)<=0.) return 0.;
  vec3 x = light.halfX.xyz, y = light.halfY.xyz;
  vec3 a = normalize(d-x-y), b = normalize(d+x-y), c = normalize(d+x+y), e = normalize(d-x+y);
  return triangleAngle(a,b,c)+triangleAngle(a,c,e);
}
const float INV_PI = .318309886;
float ggx(float nl,float nv,float nh,float r) {
  float a2 = r*r*r*r, d = max(1.+(a2-1.)*nh*nh,1e-6);
  float smith = .5/max(nl*sqrt(nv*nv*(1.-a2)+a2) + nv*sqrt(nl*nl*(1.-a2)+a2),1e-6);
  return INV_PI*a2*smith/(d*d);
}
vec3 specularIBL(vec3 r, float nv, float rough, vec3 f0) {
  vec3 radiance = textureLod(uPmrem,r,rough*ground.w).rgb;
  vec2 split = textureLod(uBrdf,vec2(nv,rough),0.).rg;
  return radiance*(f0*split.x+split.y);
}
vec4 packedDepth(float z) {
  if (z>=1.) return vec4(1.);
  vec4 bytes = fract(max(z,0.)*vec4(1.,256.,65536.,16777216.));
  return vec4(floor(bytes.xyz*256.)/255.,bytes.w);
}
vec3 interference(vec3 f0,float nv) {
  float eta = max(1.,film.y), ct = sqrt(1.-(1.-nv*nv)/(eta*eta));
  float r1 = (nv-eta*ct)/max(.0001,nv+eta*ct);
  vec3 s = sqrt(clamp(f0,vec3(0.),vec3(.9999))), substrate = (1.+s)/(1.-s);
  vec3 r2 = (eta-substrate)/(eta+substrate);
  vec3 phase = 12.56637*eta*ct*mix(film.z,film.w,.5)/vec3(650.,510.,475.);
  vec3 fringe = 2.*r1*r2*cos(phase);
  return clamp((r1*r1+r2*r2+fringe)/(1.+r1*r1*r2*r2+fringe),0.,1.);
}
vec3 transmitted(vec3 n,vec3 v,float ior,float rough) {
  vec3 ray = refract(-v,n,1./max(1.,ior));
  vec4 q = vp*vec4(vWorld+ray*glass.y,1.); vec2 uv = q.xy/q.w*.5+.5;
  float radius = rough*rough*max(glass.y,.1)*.04;
  vec3 sum = vec3(0.);
  for (int k=0;k<9;k++) sum += textureLod(uScene,uv+vec2(k%3-1,k/3-1)*radius,0.).rgb;
  return sum/9.;
}
float anisotropic(vec3 l,vec3 v,vec3 h,vec3 n,vec3 t,float rough) {
  vec3 b = cross(n,t); float a = rough*rough, ax = mix(a,1.,velvet.w*velvet.w);
  vec3 u = vec3(dot(h,t)/ax,dot(h,b)/a,dot(h,n));
  float nl = clamp(dot(n,l),0.,1.), nv = clamp(dot(n,v),0.,1.);
  vec3 vl = vec3(dot(l,t)*ax,dot(l,b)*a,nl), vv = vec3(dot(v,t)*ax,dot(v,b)*a,nv);
  return .5*INV_PI/(ax*a*dot(u,u)*dot(u,u)*max(nl*length(vv)+nv*length(vl),1e-6));
}
void main() {
  // Uniform map-presence bits match mapNames. Missing maps contribute identity.
  int mask = int(fx[3].z); float mode = effects.w;
  vec4 albedo = base*vTint;
  if ((mask & 1)!=0) albedo *= texture(uBase,vUV);
  float alpha = albedo.a;
  if ((mask & 128)!=0) alpha *= texture(uAlpha,vUV).g;
  vec3 orm = vec3(1.), emission = glowRough.rgb, lightMap = vec3(0.), specMap = vec3(1.);
  bool useRoughness = mode==0. || options.z>0.;
  if ((mask & 4)!=0 && (useRoughness || maps.x!=0. || lobes.x!=0.)) orm = texture(uOrm,vUV).rgb;
  if ((mask & 8)!=0 && any(notEqual(emission,vec3(0.)))) emission *= texture(uEmissive,vUV).rgb;
  float rough = orm.g*glowRough.w, metal = orm.b*lobes.x, ao = 1.;
  if ((mask & 16)!=0 && useRoughness) rough *= texture(uRoughness,vUV).g;
  rough = clamp(rough,.065,1.);
  if ((mask & 32)!=0 && lobes.x!=0. && mode!=1.) metal *= texture(uMetalness,vUV).b;
  if (maps.x!=0. && (mask & 68)!=0) {
    if ((mask & 64)!=0) orm.r *= texture(uAO,vUV).r;
    ao = mix(1.,orm.r,maps.x);
  }
  if (maps.y!=0.) lightMap = texture(uLight,vUV).rgb*maps.y;
  if (mode==3. && surface.w>0.) specMap = texture(uAux,vUV).rgb;
  vec3 dx = dFdx(vWorld), dy = dFdy(vWorld);
  vec3 geom = normalize(surface.x>0. ? cross(dx,dy) : vNormal*(gl_FrontFacing ? 1. : -1.));
  vec3 n = (uvNormal.z!=0. || uvNormal.w!=0. || maps.z!=0.) ? perturb(geom) : geom;
  vec3 v = normalize(atlas.w>0. ? vec3(view[0].z,view[1].z,view[2].z) : eyeShadow.xyz-vWorld);
  vec3 rotated = vec3(0.);
  if (mode==0. && velvet.w>0.) {
    vec3 tu = dx*dFdy(vUV.y)-dy*dFdx(vUV.y), tangent = tu-n*dot(n,tu);
    vec3 fallback = cross(n,abs(n.y)>.99 ? vec3(1,0,0) : vec3(0,1,0));
    vec3 t = normalize(dot(tangent,tangent)<1e-16 ? fallback : tangent);
    rotated = cos(extra.x)*t+sin(extra.x)*cross(n,t);
  }
  if (alpha<maps.w) discard;
  float visible = fogVisibility(vWorld);
  if (mode==1.) {
    vec3 color = albedo.rgb*(vec3(1.)+lightMap)*ao;
    if (options.z>0.) {
      vec3 refl = reflect(-v,n);
      vec2 tc = vec2(atan(refl.z,refl.x)*.159154943,asin(clamp(refl.y,-1.,1.))*INV_PI)+.5;
      color *= (options.z==2. ? textureLod(uPmrem,refl,rough*4.).rgb : textureLod(uEnv,tc,rough*4.).rgb)*options.w;
    }
    float edge = effects.y*pow(1.-clamp(dot(n,v),.001,1.),2.2); alpha = clamp(alpha+edge*.22,0.,1.);
    vec3 shaded = mix(fx[0].rgb,color+emission+albedo.rgb*edge,visible);
    outColor = vec4(uHDR ? min(shaded,vec3(60000.)) : toneMap(shaded),alpha);
    return;
  }
  vec3 viewN = normalize(mat3(view)*n);
  if (mode==5.) { outColor = vec4(viewN*.5+.5,alpha); return; }
  if (mode==6.) { outColor = options.y==3201. ? packedDepth(gl_FragCoord.z) : vec4(vec3(1.-gl_FragCoord.z),alpha); return; }
  if (mode==7.) { outColor = packedDepth((distance(vWorld,reference.xyz)-reference.w)/max(.0001,options.x-reference.w)); return; }
  float nv = clamp(dot(n,v),.001,1.), rim = pow(1.-nv,5.);
  float ior = glass.x, r0 = (ior-1.)/(ior+1.);
  vec3 f0 = mix(spec.rgb*r0*r0*spec.a,albedo.rgb,metal), diffuse = INV_PI*albedo.rgb*(1.-metal)*(1.-effects.x);
  if (film.x>0.) f0 = mix(f0,interference(f0,nv),film.x);
  vec3 refl = reflect(-v,n);
  vec3 color = diffuse*(mix(ground.rgb,skyCount.rgb,.5+.5*n.y)+probe(n)+lightMap)*ao;
  if (mode==0. && ground.w>=0. && options.z==0.) {
    vec3 ibl = specularIBL(refl,nv,rough,f0);
    if (lobes.w>0.) ibl += lobes.w*velvet.rgb*rim;
    color += ao*ibl;
    if (lobes.y>0.) {
      vec3 top = specularIBL(refl,nv,max(.065,lobes.z),vec3(.04));
      color = color*(1.-lobes.y*(.04+.96*rim)) + ao*lobes.y*top;
    }
  }
  float shadow = 1.;
  for (int j=0; j<int(skyCount.w); j++) {
    Light light = lights[j]; vec3 l = light.posKind.xyz;
    float kind = light.posKind.w, atten = 1.;
    if (kind>.5) {
      vec3 delta = l-vWorld; float dist = max(length(delta),.001); l = delta/dist;
      atten /= max(.05,pow(dist,light.params.y));
      if (light.rgbRange.w>0.) atten *= pow(1.-min(pow(dist/light.rgbRange.w,4.),1.),2.);
      if (kind==2.) atten *= smoothstep(light.axisOuter.w,max(light.params.x,light.axisOuter.w+.0001),dot(light.axisOuter.xyz,l));
      if (kind==3.) atten = area(light,delta);
    }
    if (atten<=0.) continue;
    float lit = visibility(light,geom); shadow *= lit;
    float nl = clamp(dot(n,l),0.,1.); if (nl<=0. || lit<=0.) continue;
    vec3 h = normalize(l+v); float nh = clamp(dot(n,h),0.,1.), fh = pow(1.-clamp(dot(v,h),0.,1.),5.);
    vec3 direct = diffuse*nl;
    if (mode==0.) {
      vec3 fresnel = f0+(1.-f0)*fh;
      float highlight = velvet.w>0. ? anisotropic(l,v,h,n,rotated,rough) : ggx(nl,nv,nh,rough);
      direct = (1.-fresnel)*diffuse+fresnel*highlight;
      if (lobes.y>0.) {
        float fc = lobes.y*(.04+.96*fh);
        direct = direct*(1.-fc)+fc*ggx(nl,nv,nh,max(.065,lobes.z));
      }
      if (lobes.w>0.) {
        float inv = 1./max(.07,absorb.w), sheen = (2.+inv)*pow(max(1.-nh*nh,0.),.5*inv)*.5*INV_PI;
        direct += lobes.w*velvet.rgb*sheen;
      }
      direct *= nl;
    } else if (mode==3.) {
      direct += spec.rgb*specMap*pow(nh,max(.0001,spec.a));
    } else if (mode==4.) {
      vec3 band = vec3((min(2.,floor(nl*3.))+1.)/3.);
      if (surface.w>0.) {
        ivec2 size = textureSize(uAux,0);
        band = texelFetch(uAux,ivec2(min(size.x-1,int(nl*float(size.x))),size.y/2),0).rgb;
      }
      direct = diffuse*band;
    }
    color += direct*light.rgbRange.rgb*atten*lit;
  }
  if (mode==8.) {
    color = albedo.rgb;
    if (surface.w>0.) {
      vec3 vv = mat3(view)*v, x = normalize(vec3(vv.z,0.,-vv.x)), y = cross(vv,x);
      vec2 tc = vec2(dot(x,viewN),dot(y,viewN))*.495+.5;
      vec2 inset = .5/vec2(textureSize(uAux,0));
      color *= textureLod(uAux,clamp(tc,inset,1.-inset),0.).rgb;
    }
  }
  if (mode==9.) { color = albedo.rgb; alpha *= 1.-shadow; }
  if (options.z>0.) {
    vec2 tc = vec2(atan(refl.z,refl.x)*.159154943,asin(clamp(refl.y,-1.,1.))*INV_PI)+.5;
    vec3 radiance = (options.z==2. ? textureLod(uPmrem,refl,rough*4.).rgb : textureLod(uEnv,tc,rough*4.).rgb)*options.w;
    if (mode==3.) color += specMap*radiance;
    else color += radiance*ao*(f0+(1.-f0)*rim+lobes.y*.04);
  }
  if (effects.x>0.) {
    float split = glass.z*(ior-1.)*.025;
    vec3 through = transmitted(n,v,ior,rough);
    if (split!=0.) {
      through.r = transmitted(n,v,ior-split,rough).r;
      through.b = transmitted(n,v,ior+split,rough).b;
    }
    if (glass.w>0.) through *= pow(max(absorb.rgb,vec3(1e-6)),vec3(glass.y/glass.w));
    color += through*albedo.rgb*effects.x*(1.-metal)*(1.-f0)*(1.-rim);
  }
  float edge = effects.y*pow(1.-nv,2.2);
  color = mix(fx[0].rgb,color+emission+albedo.rgb*edge,visible);
  outColor = vec4(uHDR ? color : toneMap(color),clamp(alpha+edge*.22,0.,1.));
}`;

function createTimer(gl) {
  const ext = gl.getExtension('EXT_disjoint_timer_query_webgl2');
  if (!ext) return null;
  const available = [gl.createQuery(),gl.createQuery()], pending = [];
  let current, median = new GpuMedian();
  return {
    begin() {
      if (gl.getParameter(ext.GPU_DISJOINT_EXT)) {
        // A clock reset invalidates all outstanding samples, including unavailable ones.
        for (const q of pending.splice(0)) { gl.deleteQuery(q); available.push(gl.createQuery()); }
        median = new GpuMedian();
      }
      while (pending.length && gl.getQueryParameter(pending[0],gl.QUERY_RESULT_AVAILABLE)) {
        const q = pending.shift(); median.push(gl.getQueryParameter(q,gl.QUERY_RESULT)); available.push(q);
      }
      current = available.pop();
      if (current) gl.beginQuery(ext.TIME_ELAPSED_EXT,current);
    },
    end() {
      if (current) { gl.endQuery(ext.TIME_ELAPSED_EXT); pending.push(current); current = null; }
      return median.ms;
    },
    dispose() {
      if (current) { gl.endQuery(ext.TIME_ELAPSED_EXT); gl.deleteQuery(current); }
      for (const q of [...pending,...available]) gl.deleteQuery(q);
    }
  };
}

// Slots follow the current visible list, then off-screen shadow casters. Each
// shadow face and the color pass bind the same bytes, regardless of draw order.
function objectUniforms(gl) {
  const buffer = gl.createBuffer(), target = gl.UNIFORM_BUFFER, bytes = 4*OBJECT_FLOATS;
  const params = new Float32Array(OBJECT_FLOATS);
  if (typeof gl.bindBufferRange !== 'function') {
    gl.bindBuffer(target,buffer); gl.bufferData(target,bytes,gl.DYNAMIC_DRAW);
    gl.bindBufferBase(target,1,buffer);
    return {buffer,prepare() {},bind(mesh,settings,scene,camera) {
      gl.bindBuffer(target,buffer); gl.bufferSubData(target,0,objectData(mesh,params,settings,scene,camera));
    }};
  }
  const alignment = Number(gl.getParameter(gl.UNIFORM_BUFFER_OFFSET_ALIGNMENT)) || 256;
  const stride = Math.ceil(bytes/alignment)*alignment/4;
  const offsets = new WeakMap(), packed = new Uint32Array(params.buffer);
  let slab = new Float32Array(0), words;
  function prepare(f,settings,scene,camera) {
    const visible = f.all.length, count = visible + (f.updateShadows ? f.offscreenCasters.length : 0);
    if (!count) return;
    const grow = count*stride > slab.length;
    if (grow) {
      let capacity = 16;
      while (capacity < count) capacity *= 2;
      slab = new Float32Array(capacity*stride); words = new Uint32Array(slab.buffer);
      gl.bindBuffer(target,buffer); gl.bufferData(target,slab.byteLength,gl.DYNAMIC_DRAW);
    }
    let first = Infinity, end = 0;
    for (let i = 0; i < count; i++) {
      const mesh = i < visible ? f.all[i] : f.offscreenCasters[i-visible], start = i*stride;
      offsets.set(mesh,start*4);
      objectData(mesh,params,settings,scene,camera);
      if (!grow) {
        let j = 0;
        while (j < OBJECT_FLOATS && words[start+j] === packed[j]) j++;
        if (j === OBJECT_FLOATS) continue;
      }
      words.set(packed,start);
      if (start < first) first = start;
      end = start+OBJECT_FLOATS;
    }
    if (first < end) {
      gl.bindBuffer(target,buffer); gl.bufferSubData(target,first*4,slab.subarray(first,end));
    }
  }
  return {buffer,prepare,bind(mesh) { gl.bindBufferRange(target,1,buffer,offsets.get(mesh),bytes); }};
}

export class WebGL2Renderer extends RendererSettings {
  backend = 'webgl2';
  constructor(options = {}) {
    super(options,false); // WebGL2 uses forward clip depth.
    this.xr = this._animation = new WebXRManager(this);
    const canvas = this.domElement = options.canvas ?? document.createElement('canvas');
    const gl = this.gl = canvas.getContext('webgl2',{alpha:this.alpha,antialias:options.antialias !== false,
      premultipliedAlpha:options.premultipliedAlpha ?? true,preserveDrawingBuffer:!!options.preserveDrawingBuffer,
      stencil:!!options.stencil,powerPreference:options.powerPreference ?? 'high-performance'});
    if (!gl) throw new Error('WebGL2 unavailable');
    this._initialize();
    this._onLost = event => {
      event.preventDefault();
      if (this.isDisposed || this.isContextLost) return;
      this._release();
      this._contextChanged(true,event);
    };
    this._onRestored = event => {
      if (this.isDisposed || !this.isContextLost) return;
      this._initialize();
      this._contextChanged(false,event);
    };
    canvas.addEventListener('webglcontextlost',this._onLost);
    canvas.addEventListener('webglcontextrestored',this._onRestored);
  }
  _initialize() {
    const {gl,domElement:canvas} = this;
    const debug = gl.getExtension('WEBGL_debug_renderer_info');
    this.gpu = gl.getParameter(debug?.UNMASKED_RENDERER_WEBGL ?? gl.RENDERER);
    this.sampleCount = gl.getParameter(gl.SAMPLES) || 1;
    const timer = createTimer(gl);
    this.stats.gpuTimingSupported = !!timer;
    const aniso = gl.getExtension('EXT_texture_filter_anisotropic');
    function link(vs,fs) {
      const p = gl.createProgram();
      for (const [type,source] of [[gl.VERTEX_SHADER,vs],[gl.FRAGMENT_SHADER,fs]]) {
        const s = gl.createShader(type); gl.shaderSource(s,source); gl.compileShader(s);
        if (!gl.getShaderParameter(s,gl.COMPILE_STATUS)) {
          const log = gl.getShaderInfoLog(s); gl.deleteShader(s); gl.deleteProgram(p); throw new Error(log);
        }
        gl.attachShader(p,s); gl.deleteShader(s);
      }
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p,gl.LINK_STATUS)) {
        const log = gl.getProgramInfoLog(p); gl.deleteProgram(p); throw new Error(log);
      }
      return p;
    }
    function program(fs) {
      const p = link(vertex,fs);
      gl.useProgram(p);
      for (const [i,name] of ['Frame','ObjectData'].entries()) gl.uniformBlockBinding(p,gl.getUniformBlockIndex(p,name),i);
      const loc = name => gl.getUniformLocation(p,name);
      const samplers = ['uBase','uNormal','uOrm','uEmissive','uShadow','uPmrem','uBrdf','uRoughness','uMetalness',
        'uAO','uAlpha','uBump','uLight','uEnv','uAux','uScene','uDisplacement','uMorph'];
      for (const [i,name] of samplers.entries()) gl.uniform1i(loc(name),i);
      return {p,kind:loc('uKind'),depth:loc('uDepth'),face:loc('uFace'),light:loc('uLightIndex'),palette:loc('uBonePalette[0]'),
        tone:loc('uTone'),exposure:loc('uExposure'),hdr:loc('uHDR')};
    }
    const main = program(fragment+toneMap+surface), depth = program(depthFragment);
    const hdr = gl.getExtension('EXT_color_buffer_float');
    const samples = hdr && gl.getInternalformatParameter(gl.RENDERBUFFER,gl.RGBA16F,gl.SAMPLES);
    const post = hdr && createPost(gl,link,toneMap,samples.includes(this.sampleCount) ? this.sampleCount : 1);
    const renderer = this, programmable = webglProgrammable(this,link,aniso,timer), {memory} = this.info;
    // The fixed programs agree on the target of every sampler unit (5 is the
    // only cube). Other passes own their GL state, so forget it at handoff.
    const mapScratch = [];
    const units = Array.from({length:18},() => {
      const unit = {texture:null,source:null};
      unit.forget = () => {
        if (!unit.texture) unit.source?.removeEventListener('dispose',unit.forget);
        unit.source = unit.texture = null;
      };
      return unit;
    });
    let activeUnit = -1, activeVAO = null, cullSide = -1;
    function invalidate() {
      for (const unit of units) unit.forget();
      mapScratch.length = 0;
      activeUnit = cullSide = -1; activeVAO = null;
    }
    function activate(i) {
      if (activeUnit !== i) { gl.activeTexture(gl.TEXTURE0+i); activeUnit = i; }
    }
    function bindTexture(i,texture) {
      const unit = units[i];
      if (unit.texture === texture) return;
      unit.forget();
      activate(i); gl.bindTexture(i===5 ? gl.TEXTURE_CUBE_MAP : gl.TEXTURE_2D,texture);
      unit.texture = texture;
    }
    function deleteTexture(texture) {
      for (const unit of units) if (unit.texture === texture) unit.forget();
      gl.deleteTexture(texture);
    }
    function bindVAO(vao) {
      if (activeVAO !== vao) { gl.bindVertexArray(vao); activeVAO = vao; }
    }
    function cull(side) {
      if (cullSide === side) return;
      if (side === 2) gl.disable(gl.CULL_FACE);
      else {
        if (cullSide === 2 || cullSide === -1) gl.enable(gl.CULL_FACE);
        gl.cullFace(side === 1 ? gl.FRONT : gl.BACK);
      }
      cullSide = side;
    }
    this._bindTarget = () => { invalidate(); return programmable.bind(); };
    for (const name of ['clear','readRenderTargetPixels']) {
      const fn = this[name];
      this[name] = (...args) => { invalidate(); return fn(...args); };
    }
    // The two fixed programs are already linked above. Warm the material cache
    // using the same family selection and shader hooks as the first draw.
    this.compileAsync = async (scene,camera,settings = this) => {
      if (this.isDisposed || this.isContextLost || !scene || !camera) return new Set();
      const f = frameFor(scene,camera,false,-1,settings,true);
      if (f.backdrop) programmable.precompile(backgroundFrame(f,camera),settings,scene,camera);
      programmable.precompile(f,settings,scene,camera);
      return new Set();
    };
    let capture;
    function releaseCopy() {
      if (capture) { deleteTexture(capture.texture); gl.deleteFramebuffer(capture.fbo); capture = null; }
    }
    this._releaseTargets = () => { invalidate(); post?.release(); releaseCopy(); };
    function captureOpaque(width,height,format) {
      const dst = gl.getParameter(gl.DRAW_FRAMEBUFFER_BINDING);
      if (capture?.width!==width || capture.height!==height || capture.format!==format) {
        releaseCopy();
        capture = {texture:gl.createTexture(),fbo:gl.createFramebuffer(),width,height,format};
        bindTexture(15,capture.texture); gl.texStorage2D(gl.TEXTURE_2D,1,format,width,height);
        param(gl.TEXTURE_MIN_FILTER,gl.LINEAR); param(gl.TEXTURE_MAG_FILTER,gl.LINEAR);
        param(gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE); param(gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
        gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,capture.fbo);
        gl.framebufferTexture2D(gl.DRAW_FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,capture.texture,0);
      } else gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,capture.fbo);
      gl.blitFramebuffer(0,0,width,height,0,0,width,height,gl.COLOR_BUFFER_BIT,gl.NEAREST);
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,dst); bindTexture(15,capture.texture);
    }
    const frame = gl.createBuffer(), objects = objectUniforms(gl);
    gl.bindBuffer(gl.UNIFORM_BUFFER,frame); gl.bufferData(gl.UNIFORM_BUFFER,FRAME_FLOATS*4,gl.DYNAMIC_DRAW);
    gl.bindBufferBase(gl.UNIFORM_BUFFER,0,frame);
    const shadow = gl.createTexture(), fbo = gl.createFramebuffer();
    bindTexture(4,shadow); gl.texStorage2D(gl.TEXTURE_2D,1,gl.DEPTH_COMPONENT24,SHADOW_SIZE,SHADOW_SIZE);
    const param = (key,value) => gl.texParameteri(gl.TEXTURE_2D,key,value);
    param(gl.TEXTURE_MIN_FILTER,gl.NEAREST); param(gl.TEXTURE_MAG_FILTER,gl.NEAREST);
    param(gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE); param(gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
    gl.bindFramebuffer(gl.FRAMEBUFFER,fbo); gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.DEPTH_ATTACHMENT,gl.TEXTURE_2D,shadow,0);
    gl.drawBuffers([gl.NONE]); gl.readBuffer(gl.NONE);
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error('Incomplete GL shadow FBO');
    gl.bindFramebuffer(gl.FRAMEBUFFER,null);
    const cube = gl.createTexture(), lut = gl.createTexture();
    let env;
    function bindEnvironment() {
      bindTexture(5,cube); bindTexture(6,lut);
      const data = environmentData();
      if (env === data) return;
      env = data; activate(6);
      gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA8,data.size,data.size,0,gl.RGBA,gl.UNSIGNED_BYTE,data.lut);
      param(gl.TEXTURE_MIN_FILTER,gl.LINEAR); param(gl.TEXTURE_MAG_FILTER,gl.LINEAR);
      param(gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE); param(gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
      activate(5);
      for (const [level,{size,faces}] of data.levels.entries()) for (const [face,pixels] of faces.entries()) {
        gl.texImage2D(gl.TEXTURE_CUBE_MAP_POSITIVE_X+face,level,gl.RGBA8,size,size,0,gl.RGBA,gl.UNSIGNED_BYTE,pixels);
      }
      gl.texParameteri(gl.TEXTURE_CUBE_MAP,gl.TEXTURE_MAX_LEVEL,data.maxMip);
      gl.texParameteri(gl.TEXTURE_CUBE_MAP,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_CUBE_MAP,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
    }
    bindEnvironment();
    const geometries = new Map(), images = new Map(), streams = new Map();
    function bindImage(t,i) {
      if (t.isData3DTexture) throw new TypeError('Use a sampler3D shader binding for volume data, not a 2D material map');
      const unit = units[i];
      if (unit.source === t && unit.version === t.version && (unit.texture || (!t.layerUpdates?.size &&
          unit.wrapS===t.wrapS && unit.wrapT===t.wrapT && unit.wrapR===t.wrapR && unit.min===t.minFilter &&
          unit.mag===t.magFilter && unit.aniso===t.anisotropy))) return;
      if (t.isCubeTexture || t.isRenderTargetTexture || t.isCompressedTexture || t.isDepthTexture || textureFormat(t)!=='rgba8unorm') {
        // The programmable uploader owns these handles and their sampling parameters.
        unit.forget();
        programmable.image(t,i); activeUnit = i;
        unit.source = t; unit.version = t.version;
        t.addEventListener('dispose',unit.forget);
        unit.wrapS = t.wrapS; unit.wrapT = t.wrapT; unit.wrapR = t.wrapR;
        unit.min = t.minFilter; unit.mag = t.magFilter; unit.aniso = t.anisotropy;
        return;
      }
      const srgb = i===0 || i===3;
      let pair = images.get(t);
      if (!pair) {
        pair = new Map(); images.set(t,pair);
        pair.dispose = () => {
          for (const r of pair.values()) deleteTexture(r.texture);
          memory.textures -= pair.size; images.delete(t); t._cleanup.delete(pair.dispose);
        };
        t.onDispose(renderer,pair.dispose);
      }
      let r = pair.get(srgb);
      if (!r) { r = {texture:gl.createTexture()}; pair.set(srgb,r); memory.textures++; }
      const dirty = r.version !== t.version;
      bindTexture(i,r.texture);
      unit.source = t; unit.version = r.version;
      if (!dirty) return;
      // A version-only update still needs the right active unit, not a rebind.
      activate(i);
      const image = t.image, format = srgb ? gl.SRGB8_ALPHA8 : gl.RGBA8;
      if (image.data) gl.texImage2D(gl.TEXTURE_2D,0,format,image.width,image.height,0,gl.RGBA,gl.UNSIGNED_BYTE,image.data);
      else gl.texImage2D(gl.TEXTURE_2D,0,format,gl.RGBA,gl.UNSIGNED_BYTE,image);
      param(gl.TEXTURE_MIN_FILTER,t.generateMipmaps ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
      if (aniso) gl.texParameterf(gl.TEXTURE_2D,aniso.TEXTURE_MAX_ANISOTROPY_EXT,Math.min(8,gl.getParameter(aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT)));
      if (t.generateMipmaps) gl.generateMipmap(gl.TEXTURE_2D);
      unit.version = r.version = t.version;
    }
    function geometry(g) {
      let r = geometries.get(g);
      if (r?.version === geometryVersion(g)) return r;
      r?.dispose();
      const {vertices,indices,stride,version,morph} = geometryData(g);
      let morphTexture;
      if (morph) {
        morphTexture = gl.createTexture(); bindTexture(17,morphTexture);
        gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA32F,morph.width,morph.height,0,gl.RGBA,gl.FLOAT,morph.data);
        param(gl.TEXTURE_MIN_FILTER,gl.NEAREST); param(gl.TEXTURE_MAG_FILTER,gl.NEAREST); memory.textures++;
      }
      const vbo = gl.createBuffer(), ibo = gl.createBuffer(), vao = gl.createVertexArray();
      bindVAO(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER,vbo); gl.bufferData(gl.ARRAY_BUFFER,vertices,gl.STATIC_DRAW);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,ibo); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,indices,gl.STATIC_DRAW);
      memory.geometries++; memory.buffers += 2;
      const dispose = () => {
        if (morphTexture) { deleteTexture(morphTexture); memory.textures--; }
        if (activeVAO === vao) activeVAO = null;
        gl.deleteVertexArray(vao); gl.deleteBuffer(vbo); gl.deleteBuffer(ibo);
        memory.geometries--; memory.buffers -= 2;
        geometries.delete(g); g._cleanup.delete(dispose);
      };
      r = { vao,vbo,ibo,stride,version,count:indices.length,morphTexture,dispose }; geometries.set(g,r); g.onDispose(renderer,dispose); return r;
    }
    function attr(i,n,stride,offset,divisor=0) {
      gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i,n,gl.FLOAT,false,stride,offset); gl.vertexAttribDivisor(i,divisor);
    }
    // GL has neither baseVertex nor firstInstance in core. Shift input offsets rather than touching WASM packets.
    function bindVertices(r,mesh,baseVertex=0,firstInstance=0) {
      bindVAO(r.vao);
      if (r.baseVertex !== baseVertex || r.skin !== !!mesh.isSkinnedMesh) {
        const stride = r.stride, start = baseVertex*stride;
        gl.bindBuffer(gl.ARRAY_BUFFER,r.vbo);
        attr(0,3,stride,start); attr(1,3,stride,start+12); attr(2,2,stride,start+24);
        if (mesh.geometry.attributes.color) attr(10,4,stride,start+stride-16);
        else gl.disableVertexAttribArray(10);
        if (mesh.isSkinnedMesh) {
          gl.enableVertexAttribArray(3); gl.vertexAttribIPointer(3,4,gl.UNSIGNED_SHORT,stride,start+32); attr(4,4,stride,start+40);
        } else {
          gl.disableVertexAttribArray(3); gl.vertexAttribI4ui(3,0,0,0,0); gl.disableVertexAttribArray(4);
        }
        r.baseVertex = baseVertex; r.skin = !!mesh.isSkinnedMesh;
      }
      if (mesh.material.vertexColors && !mesh.geometry.attributes.color) gl.vertexAttrib4f(10,1,1,1,1);
      const item = (mesh.isInstancedMesh || mesh.isBatchedMesh) && streams.get(mesh);
      const buffer = item && item.buffer;
      if (buffer && (r.buffer !== buffer || r.first !== firstInstance || r.instanceStride !== item.stream.stride)) {
        gl.bindBuffer(gl.ARRAY_BUFFER,buffer); item.stream.bindAttributes(firstInstance);
        r.first = firstInstance; r.instanceStride = item.stream.stride; r.stream = item.stream;
      } else if (!buffer && r.buffer) for (let i=5;i<10;i++) gl.disableVertexAttribArray(i);
      r.buffer = buffer;
    }
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
    this._draw = (scene,camera,settings) => {
      bindEnvironment();
      const pmrem = settings.pmrem ?? true;
      if (!this._inFrame) this._startFrame();
      const f = frameFor(scene,camera,settings.shadowMap.enabled,pmrem ? env.maxMip : -1,settings,true), {info} = f;
      prepareGroups(f,settings,scene,camera); finishFrame(f,settings);
      const direct = !!this._requiresDirect(f,settings);
      gl.bindBuffer(gl.UNIFORM_BUFFER,frame); gl.bufferSubData(gl.UNIFORM_BUFFER,0,f.data);
      objects.prepare(f,settings,scene,camera);
      for (const mesh of f.all) if (mesh.isInstancedMesh || mesh.isBatchedMesh) {
        const {geometry:source,material} = mesh;
        let item = streams.get(mesh);
        if (item && (item.source !== source || item.material !== material)) { item.dispose(); item = null; }
        if (!item) {
          const stream = instanceStream(gl), owner = mesh.isInstancedMesh ? mesh.sourceObject ?? mesh : null;
          memory.buffers += 3;
          const dispose = () => {
            if (streams.get(mesh) !== item) return;
            owner?.removeEventListener('dispose',dispose);
            // Unbound VAOs retain deleted buffers, even for disabled attributes.
            const geo = geometries.get(source), previous = activeVAO;
            if (geo?.stream === stream) {
              bindVAO(geo.vao);
              for (let i=5; i<10; i++) gl.disableVertexAttribArray(i);
              geo.stream = geo.buffer = null;
            }
            stream.dispose(); bindVAO(previous);
            memory.buffers -= 3; streams.delete(mesh); source._cleanup.delete(dispose); material._cleanup.delete(dispose);
          };
          item = {source,material,stream,dispose}; streams.set(mesh,item);
          owner?.addEventListener('dispose',dispose);
          source.onDispose(renderer,dispose); material.onDispose(renderer,dispose);
        }
        item.buffer = item.stream.upload(instancesFor(mesh),mesh.indirect?.stride);
      }
      function draw(list,p) {
        for (const mesh of list) {
          const m = mesh.material, r = geometry(mesh.geometry);
          cull(m.side);
          objects.bind(mesh,settings,scene,camera);
          gl.uniform1i(p.kind,mesh.isSkinnedMesh ? 2 : mesh.isInstancedMesh || mesh.isBatchedMesh ? 1 : 0);
          if (mesh.isSkinnedMesh) {
            const palette = mesh.getPalette(); if (palette.length > 56*16) throw new Error('WebGL2 palette exceeds 56 bones');
            gl.uniformMatrix4fv(p.palette,false,palette);
          }
          const maps = mapsFor(m,mapScratch);
          for (let i=0; i<maps.length; i++) {
            if (p===main || i===0 || i===7 || i===12) bindImage(maps[i],i<4 ? i : i===12 ? 16 : i+3);
          }
          bindTexture(17,r.morphTexture ?? lut);
          if (p===main) {
            if (m.envMap?.isCubeTexture && !m.envMap.isDisposed) bindImage(m.envMap,5);
            else bindTexture(5,cube);
          }
          if (mesh.isBatchedMesh) {
            for (const range of mesh.batchRanges) {
              bindVertices(r,mesh,0,range.firstInstance);
              gl.drawElementsInstanced(gl.TRIANGLES,range.count,gl.UNSIGNED_INT,range.start*4,range.instanceCount);
              if (p===depth) info.shadowDraws++;
            }
          } else if (mesh.indirect) {
            const c = mesh.indirect.commands, cmd = new DataView(c.buffer,c.byteOffset,c.byteLength);
            for (let i=0; i<c.byteLength; i+=20) {
              bindVertices(r,mesh,cmd.getInt32(i+12,true),cmd.getUint32(i+16,true));
              gl.drawElementsInstanced(gl.TRIANGLES,cmd.getUint32(i,true),gl.UNSIGNED_INT,cmd.getUint32(i+8,true)*4,cmd.getUint32(i+4,true));
              if (p === depth) info.shadowDraws++;
            }
          } else {
            bindVertices(r,mesh); gl.drawElementsInstanced(gl.TRIANGLES,mesh.range?.count ?? r.count,gl.UNSIGNED_INT,(mesh.range?.start ?? 0)*4,mesh.count ?? 1);
            if (p === depth) info.shadowDraws++;
          }
          if (p === main) afterFixed(mesh,settings,scene,camera);
        }
      }
      timer?.begin();
      if (f.updateShadows) {
        gl.disable(gl.SCISSOR_TEST);
        gl.bindFramebuffer(gl.FRAMEBUFFER,fbo); gl.clearDepth(1); gl.clear(gl.DEPTH_BUFFER_BIT);
        gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1,2); gl.useProgram(depth.p); gl.uniform1i(depth.depth,1);
        for (const face of f.faces) {
          gl.viewport(face.x,face.y,face.size,face.size);
          gl.uniform1i(depth.face,face.index); gl.uniform1i(depth.light,face.light);
          draw(f.casters,depth);
        }
        gl.disable(gl.POLYGON_OFFSET_FILL); gl.bindFramebuffer(gl.FRAMEBUFFER,null);
      }
      const copy = f.hasTransmission;
      const usePost = !direct && !!post;
      let target;
      if (usePost || this._target) invalidate();
      if (usePost) { post.begin(canvas.width,canvas.height,settings); programmable.viewport(settings,canvas); }
      else { if (!direct) post?.release(); target = programmable.bind(settings); }
      if (settings.autoClear) programmable.clear(true,true,true,usePost || direct ? f.background : f.background?.map(x => x**(1/2.2)));
      function drawPrograms(list) {
        invalidate();
        programmable.draw(list,settings,scene,camera);
      }
      if (f.backdrop) drawPrograms(backgroundFrame(f,camera));
      const bindMain = () => {
        if (this._target?.count>1) gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
        gl.useProgram(main.p); gl.uniform1i(main.hdr,usePost || !!this._target); gl.uniform1i(main.depth,0); gl.uniform1i(main.tone,toneIndex(settings.toneMapping));
        gl.uniform1f(main.exposure,settings.toneMappingExposure); bindTexture(4,shadow);
        bindEnvironment(); bindTexture(15,lut);
      };
      bindMain(); draw(f.opaque,main);
      if (f.opaquePrograms) {
        drawPrograms(f.opaquePrograms);
        if (copy || f.transparent.length) bindMain();
      }
      if (copy) {
        const formats = {rgba8unorm:gl.RGBA8,rgba16float:gl.RGBA16F,rgba32float:gl.RGBA32F,r8unorm:gl.R8,r16float:gl.R16F,rg16float:gl.RG16F};
        captureOpaque(target?.width ?? canvas.width,target?.height ?? canvas.height,usePost ? gl.RGBA16F : formats[this._target?.format] ?? gl.RGBA8);
        draw(f.transmission,main);
      }
      if (f.transparent.length) {
        gl.enable(gl.BLEND); gl.blendFuncSeparate(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA,gl.ONE,gl.ONE_MINUS_SRC_ALPHA);
        gl.depthMask(false); draw(f.transparent,main); gl.depthMask(true); gl.disable(gl.BLEND);
      }
      try {
        if (f.transparentPrograms) drawPrograms(f.transparentPrograms);
        if (direct) programmable.finish();
        if (usePost) { invalidate(); gl.disable(gl.SCISSOR_TEST); post.end(settings,camera); }
      } finally { info.gpuMs = timer?.end() ?? null; }
      return this._record(Object.assign(info,{pmrem,ssao:usePost && settings.ssao,bloom:usePost && settings.bloom,
        fxaa:usePost && settings.fxaa,gpuTimingSupported:!!timer}));
    };
    this._release = () => {
      invalidate(); gl.useProgram(null); gl.bindVertexArray(null);
      programmable.dispose(); timer?.dispose(); post?.dispose(); releaseCopy(); gl.deleteTexture(cube); gl.deleteTexture(lut);
      for (const cache of [streams,images,geometries]) for (const item of cache.values()) item.dispose();
      gl.deleteTexture(shadow); gl.deleteFramebuffer(fbo); gl.deleteBuffer(frame); gl.deleteBuffer(objects.buffer);
      gl.deleteProgram(main.p); gl.deleteProgram(depth.p);
      this._release = this._draw = this._releaseTargets = this._bindTarget = null;
    };
  }
  setRenderTarget(target = null,face = 0,level = 0) {
    super.setRenderTarget(target,face,level); this._bindTarget?.(); return this;
  }
  render(scene,camera,settings=this) {
    if (this.isDisposed || this.isContextLost || this.gl.isContextLost()) return this.stats;
    return this._draw(scene,camera,settings);
  }
  dispose() {
    if (this.isDisposed) return;
    super.dispose();
    this.domElement.removeEventListener('webglcontextlost',this._onLost);
    this.domElement.removeEventListener('webglcontextrestored',this._onRestored);
    this._release?.();
  }
  getContext() { return this.gl; }
}
