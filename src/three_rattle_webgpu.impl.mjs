import { FRAME_FLOATS, OBJECT_FLOATS, MAX_LIGHTS, MAX_FACES, SHADOW_SIZE, finishFrame, frameFor, renderRect, geometryData, geometryVersion, objectData, instancesFor, mapsFor, projectionZeroToOne, toneIndex, vogelDisk, GpuMedian, RendererSettings } from './renderer_common.mjs';
import { Matrix4, Object3D, Sphere } from './scene.impl.mjs';
import { environmentData } from './ibl.mjs';
import { ssaoShader, bilateralShader } from './webgpu_ssao.mjs';
import { WebGpuBloomCompute } from './webgpu_bloom_compute.mjs';
import { webgpuProgrammable, effectsWGSL } from './webgpu_programmable.mjs';
import { prepareGroups, afterFixed, textureFormat, backgroundFrame } from './programmable_common.mjs';

const HDR = 'rgba16float';
const lighting = (forward = {}, motion = {}) => /* wgsl */ `
struct Light { posKind: vec4f, rgbRange: vec4f, axisOuter: vec4f, params: vec4f, halfX: vec4f, halfY: vec4f, shadow: vec4f }
struct Frame {
  vp: mat4x4f, view: mat4x4f, eyeShadow: vec4f, skyCount: vec4f, ground: vec4f,
  lights: array<Light, ${MAX_LIGHTS}>, sh: array<vec4f,9>, atlas: vec4f, shadowVP: array<mat4x4f,${MAX_FACES}>
}
struct ObjectData {
  model: mat4x4f, base: vec4f, glowRough: vec4f, lobes: vec4f, effects: vec4f, uvNormal: vec4f, fx: array<vec4f,10>,
  spec: vec4f, maps: vec4f, surface: vec4f, reference: vec4f, options: vec4f, glass: vec4f, absorb: vec4f,
  velvet: vec4f, film: vec4f, extra: vec4f, weights: array<vec4f,2>, offsets: array<vec4f,2>${motion.object ?? ''}
}
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<uniform> face: vec4u;
@group(1) @binding(0) var<uniform> obj: ObjectData;
@group(1) @binding(1) var<storage,read> fleet: array<vec4f>;
@group(1) @binding(2) var<storage,read> bonePalette: array<mat4x4f>;
@group(1) @binding(3) var texSampler: sampler;
@group(1) @binding(4) var albedoTex: texture_2d<f32>;
@group(1) @binding(5) var alphaTex: texture_2d<f32>;
@group(1) @binding(6) var displacementTex: texture_2d<f32>;
@group(1) @binding(7) var morphTex: texture_2d<f32>;
@group(1) @binding(8) var<storage,read> visibleInstances: array<u32>;
@group(2) @binding(0) var normalTex: texture_2d<f32>;
@group(2) @binding(1) var ormTex: texture_2d<f32>;
@group(2) @binding(2) var emissiveTex: texture_2d<f32>;
@group(2) @binding(3) var roughnessTex: texture_2d<f32>;
@group(2) @binding(4) var metalnessTex: texture_2d<f32>;
@group(2) @binding(5) var aoTex: texture_2d<f32>;
@group(2) @binding(6) var bumpTex: texture_2d<f32>;
@group(2) @binding(7) var lightTex: texture_2d<f32>;
@group(2) @binding(8) var envTex: texture_2d<f32>;
@group(2) @binding(9) var auxTex: texture_2d<f32>;
@group(2) @binding(10) var shadowTex: texture_depth_2d;
@group(2) @binding(11) var pmremCube: texture_cube<f32>;
@group(2) @binding(12) var pmremSampler: sampler;
@group(2) @binding(13) var brdfLut: texture_2d<f32>;
@group(2) @binding(14) var linearSampler: sampler;
@group(2) @binding(15) var sceneTex: texture_2d<f32>;
${effectsWGSL}
${forward.declarations ?? ''}
struct Surface {
  @builtin(position) clip: vec4f, @location(0) world: vec3f, @location(1) normal: vec3f,
  @location(2) uv: vec2f, @location(3) tint: vec4f, ${motion.surface ?? ''}
}
fn normalFor(m: mat4x4f, n: vec3f) -> vec3f {
  let a = m[0].xyz; let b = m[1].xyz; let c = m[2].xyz;
  return (mat3x3f(cross(b,c),cross(c,a),cross(a,b))*n)*sign(dot(a,cross(b,c)));
}
fn perturb(n: vec3f, p: vec3f, uv: vec2f, texel: vec3f) -> vec3f {
  let dx = dpdx(p); let dy = dpdy(p); let du = dpdx(uv); let dv = dpdy(uv);
  let a = cross(dy,n); let b = cross(n,dx);
  let t = a*du.x + b*dv.x; let s = a*du.y + b*dv.y;
  let invLen = inverseSqrt(max(max(dot(t,t),dot(s,s)),1e-16));
  let det = dot(dx,a);
  var bump = vec3f(0.);
  if (obj.maps.z != 0.) {
    let height = textureSample(bumpTex,texSampler,uv).r*obj.maps.z;
    bump = (a*dpdx(height)+b*dpdy(height))*sign(det)/max(abs(det),1e-12);
  }
  return normalize(n*max(texel.z,0.01)+(t*texel.x*obj.uvNormal.z+s*texel.y*obj.uvNormal.w)*invLen*sign(det)-bump);
}
fn cubeFace(d:vec3f) -> u32 {
  let a = abs(d);
  if (a.x>=max(a.y,a.z)) { return select(0u,1u,d.x<0.0); }
  if (a.y>=a.z) { return select(2u,3u,d.y<0.0); }
  return select(4u,5u,d.z<0.0);
}
fn radial(light:Light,p:vec3f) -> f32 {
  return saturate((distance(light.posKind.xyz,p)-light.shadow.x)/(light.shadow.y-light.shadow.x));
}
fn visibility(light:Light,p:vec3f,n:vec3f) -> f32 {
  if (frame.eyeShadow.w*obj.effects.z < 0.5 || light.params.z<1.) { return 1.; }
  let point = light.posKind.w==1.; let pos = p+n*light.shadow.z;
  let id = u32(light.params.z)-1u+select(0u,cubeFace(pos-light.posKind.xyz),point);
  let q = frame.shadowVP[id]*vec4f(pos,1.); let proj = q.xyz/q.w;
  let uv = proj.xy*vec2f(.5,-.5)+.5;
  if (q.w<=0. || any(uv<vec2f(0)) || any(uv>vec2f(1)) || proj.z<=0. || proj.z>=1.) { return 1.; }
  let d = select(proj.z,radial(light,pos),point)+light.params.w;
  let mode = u32(frame.atlas.x); let grid = u32(frame.atlas.y); let size = frame.atlas.z;
  let origin = vec2i(vec2u(id%grid,id/grid))*i32(size);
  let disk = array<vec2f,9>(${vogelDisk.map(xy => `vec2f(${xy})`).join(',')});
  var sum = 0.; var weight = 0.; var moments = vec2f(0);
  for (var i=0; i<select(9,1,mode==0u); i++) {
    var delta = vec2f(vec2i(i%3-1,i/3-1)); var w = 1.;
    if (mode==0u) { delta = vec2f(0); }
    if (mode==2u) { delta = disk[i]*1.6; w = 1./(1.+dot(delta,delta)*.25); }
    if (mode==3u) { delta *= 3.; }
    let xy = origin+vec2i(clamp(uv*size+delta,vec2f(0),vec2f(size-1.)));
    let z = textureLoad(shadowTex,xy,0); weight += w;
    sum += select(0.,w,d<=z); moments += vec2f(z,z*z)*w;
  }
  var lit = sum/weight;
  if (mode==3u) {
    // Filter the first and second depth moments, then apply the one-sided variance bound.
    moments /= weight; let variance = max(moments.y-moments.x*moments.x,1e-9);
    let diff = max(0.,d-moments.x); lit = variance/(variance+diff*diff);
  }
  return mix(1.,lit,light.shadow.w);
}
fn probe(n:vec3f) -> vec3f {
  return frame.sh[0].xyz*.886227+1.023328*(frame.sh[1].xyz*n.y+frame.sh[2].xyz*n.z+frame.sh[3].xyz*n.x)
    +.858086*(frame.sh[4].xyz*n.x*n.y+frame.sh[5].xyz*n.y*n.z+frame.sh[7].xyz*n.x*n.z)
    +frame.sh[6].xyz*(.743125*n.z*n.z-.247708)+frame.sh[8].xyz*.429043*(n.x*n.x-n.y*n.y);
}
fn triangleAngle(a:vec3f,b:vec3f,c:vec3f) -> f32 {
  return 2.*atan2(abs(dot(a,cross(b,c))),1.+dot(a,b)+dot(b,c)+dot(c,a));
}
fn area(light:Light,d:vec3f) -> f32 {
  if (dot(light.axisOuter.xyz,d)<=0.) { return 0.; }
  let x = light.halfX.xyz; let y = light.halfY.xyz;
  let a = normalize(d-x-y); let b = normalize(d+x-y); let c = normalize(d+x+y); let e = normalize(d-x+y);
  return triangleAngle(a,b,c)+triangleAngle(a,c,e);
}
const INV_PI = 0.318309886;
fn pow5(x: f32) -> f32 { return x*x*x*x*x; }
fn ggx(nl: f32, nv: f32, nh: f32, r: f32) -> f32 {
  let a2 = r*r*r*r;
  let d = max(1.0 + (a2-1.0)*nh*nh,1e-6);
  let smith = 0.5/max(nl*sqrt(nv*nv*(1.0-a2)+a2) + nv*sqrt(nl*nl*(1.0-a2)+a2),1e-6);
  return INV_PI*a2*smith/(d*d);
}
fn specularIBL(R: vec3f, NdotV: f32, roughness: f32, f0: vec3f) -> vec3f {
  let maxMip = frame.ground.w;
  let radiance = textureSampleLevel(pmremCube,pmremSampler,R,roughness*maxMip).rgb;
  let split = textureSampleLevel(brdfLut,linearSampler,vec2f(NdotV,roughness),0.).rg;
  return radiance*(f0*split.x+split.y);
}
fn packedDepth(z:f32) -> vec4f {
  if (z>=1.) { return vec4f(1); }
  let bytes = fract(max(z,0.)*vec4f(1,256,65536,16777216));
  return vec4f(floor(bytes.xyz*256.)/255.,bytes.w);
}
// Air / thin dielectric / substrate, evaluated at representative RGB wavelengths.
fn interference(f0:vec3f,nv:f32) -> vec3f {
  let eta = max(1.,obj.film.y); let ct = sqrt(1.-(1.-nv*nv)/(eta*eta));
  let r1 = (nv-eta*ct)/max(.0001,nv+eta*ct);
  let s = sqrt(clamp(f0,vec3f(0),vec3f(.9999))); let substrate = (1.+s)/(1.-s);
  let r2 = (eta-substrate)/(eta+substrate);
  let phase = 12.56637*eta*ct*mix(obj.film.z,obj.film.w,.5)/vec3f(650.,510.,475.);
  let fringe = 2.*r1*r2*cos(phase);
  return saturate((r1*r1+r2*r2+fringe)/(1.+r1*r1*r2*r2+fringe));
}
fn transmitted(p:vec3f,n:vec3f,v:vec3f,ior:f32,rough:f32) -> vec3f {
  let ray = refract(-v,n,1./max(1.,ior));
  let q = frame.vp*vec4f(p+ray*obj.glass.y,1.);
  let uv = q.xy/q.w*vec2f(.5,-.5)+.5;
  let radius = rough*rough*max(obj.glass.y,.1)*.04;
  var sum = vec3f(0);
  for (var k=0;k<9;k++) {
    sum += textureSampleLevel(sceneTex,linearSampler,uv+vec2f(vec2i(k%3-1,k/3-1))*radius,0.).rgb;
  }
  return sum/9.;
}
fn anisotropic(l:vec3f,v:vec3f,h:vec3f,n:vec3f,t:vec3f,rough:f32) -> f32 {
  let b = cross(n,t); let a = rough*rough; let ax = mix(a,1.,obj.velvet.w*obj.velvet.w);
  let u = vec3f(dot(h,t)/ax,dot(h,b)/a,dot(h,n));
  let nl = saturate(dot(n,l)); let nv = saturate(dot(n,v));
  let vl = vec3f(dot(l,t)*ax,dot(l,b)*a,nl); let vv = vec3f(dot(v,t)*ax,dot(v,b)*a,nv);
  return .5*INV_PI/(ax*a*dot(u,u)*dot(u,u)*max(nl*length(vv)+nv*length(vl),1e-6));
}
struct Lighting { @location(0) hdr: vec4f, @location(1) ambient: vec4f }
fn shade(i: Surface, front: bool) -> Lighting {
  let uv = i.uv * obj.uvNormal.xy + obj.extra.zw;
  let mode = obj.effects.w;
  // Fast uniform-gated path for MeshBasicMaterial (skips normal/bump/IBL/light/shadow loops).
  if (mode == 1.) {
    let base = textureSample(albedoTex,texSampler,uv)*obj.base*i.tint;
    var alpha = base.a*textureSample(alphaTex,texSampler,uv).g;
    var ao = 1.;
    if (obj.maps.x != 0.) {
      ao = mix(1.,textureSample(ormTex,texSampler,uv).r*textureSample(aoTex,texSampler,uv).r,obj.maps.x);
    }
    var lightMap = vec3f(0.);
    if (obj.maps.y != 0.) { lightMap = textureSample(lightTex,texSampler,uv).rgb*obj.maps.y; }
    var emissive = vec3f(0.);
    if (any(obj.glowRough.rgb != vec3f(0.))) { emissive = textureSample(emissiveTex,texSampler,uv).rgb*obj.glowRough.rgb; }
    if (alpha<obj.maps.w) { discard; }
    let visible = fogVisibility(i.world);
    var color = base.rgb*(vec3f(1)+lightMap)*ao;
    let v = normalize(select(frame.eyeShadow.xyz-i.world,vec3f(frame.view[0].z,frame.view[1].z,frame.view[2].z),frame.atlas.w>0.));
    let n = normalize(i.normal*select(-1.,1.,front));
    if (obj.options.z>0.) {
      let reflection = reflect(-v,n);
      let tc = vec2f(atan2(reflection.z,reflection.x)*.159154943,asin(clamp(reflection.y,-1.,1.))*INV_PI)+.5;
      var radiance = textureSampleLevel(envTex,linearSampler,tc,obj.glowRough.w*4.).rgb;
      if (obj.options.z==2.) { radiance = textureSampleLevel(pmremCube,pmremSampler,reflection,obj.glowRough.w*4.).rgb; }
      color *= radiance*obj.options.w;
    }
    let nv = clamp(dot(n,v),.001,1.);
    let edge = obj.effects.y*pow(1.-nv,2.2); alpha = saturate(alpha+edge*.22);
    let shaded = mix(obj.fx[0].rgb,color+emissive+base.rgb*edge,visible);
    return Lighting(vec4f(min(shaded,vec3f(60000.0)),alpha),vec4f(0.,0.,0.,alpha));
  }
  ${forward.surface ? 'var' : 'let'} base = textureSample(albedoTex,texSampler,uv)*obj.base*i.tint;
  var alpha = base.a*textureSample(alphaTex,texSampler,uv).g;
  let orm = textureSample(ormTex,texSampler,uv).rgb;
  var emissive = vec3f(0.);
  if (any(obj.glowRough.rgb != vec3f(0.))) { emissive = textureSample(emissiveTex,texSampler,uv).rgb*obj.glowRough.rgb; }
  ${forward.surface ? 'var' : 'let'} rough = clamp(orm.g*obj.glowRough.w*textureSample(roughnessTex,texSampler,uv).g,.065,1.);
  let metal = orm.b*obj.lobes.x*textureSample(metalnessTex,texSampler,uv).b;
  var ao = 1.;
  if (obj.maps.x != 0.) { ao = mix(1.,orm.r*textureSample(aoTex,texSampler,uv).r,obj.maps.x); }
  var lightMap = vec3f(0.);
  if (obj.maps.y != 0.) { lightMap = textureSample(lightTex,texSampler,uv).rgb*obj.maps.y; }
  var specMap = vec3f(1.);
  if (mode == 3.) { specMap = textureSample(auxTex,texSampler,uv).rgb; }
  var dx = vec3f(0.); var dy = vec3f(0.);
  if (obj.surface.x > 0. || obj.velvet.w > 0.) { dx = dpdx(i.world); dy = dpdy(i.world); }
  let geomN = normalize(select(i.normal*select(-1.,1.,front),cross(dy,dx),obj.surface.x>0.));
  var n = geomN;
  if (obj.uvNormal.z != 0. || obj.uvNormal.w != 0. || obj.maps.z != 0.) {
    n = perturb(geomN,i.world,uv,textureSample(normalTex,texSampler,uv).xyz*2.-1.);
  }
  let v = normalize(select(frame.eyeShadow.xyz-i.world,vec3f(frame.view[0].z,frame.view[1].z,frame.view[2].z),frame.atlas.w>0.));
  var rotated = vec3f(0.);
  if (obj.velvet.w > 0.) {
    let tu = dx*dpdy(uv.y)-dy*dpdx(uv.y); let tangent = tu-n*dot(n,tu);
    let fallback = cross(n,select(vec3f(0,1,0),vec3f(1,0,0),abs(n.y)>.99));
    let t = normalize(select(tangent,fallback,dot(tangent,tangent)<1e-16));
    rotated = cos(obj.extra.x)*t+sin(obj.extra.x)*cross(n,t);
  }
  if (alpha<obj.maps.w) { discard; }
  let visible = fogVisibility(i.world);
  let viewN = normalize((frame.view*vec4f(n,0.)).xyz);
  if (mode==5.) { return Lighting(vec4f(viewN*.5+.5,alpha),vec4f(0)); }
  if (mode==6.) { return Lighting(select(vec4f(vec3f(1.-i.clip.z),alpha),packedDepth(i.clip.z),obj.options.y==3201.),vec4f(0)); }
  if (mode==7.) { return Lighting(packedDepth((distance(i.world,obj.reference.xyz)-obj.reference.w)/max(.0001,obj.options.x-obj.reference.w)),vec4f(0)); }
  let nv = clamp(dot(n,v),.001,1.); let rim = pow5(1.-nv);
  ${forward.surface ?? ''}
  let coat = obj.lobes.y; let coatRough = max(.065,obj.lobes.z);
  let ior = obj.glass.x; let r0 = (ior-1.)/(ior+1.);
  var f0 = mix(obj.spec.rgb*r0*r0*obj.spec.a,base.rgb,metal);
  if (obj.film.x>0.) { f0 = mix(f0,interference(f0,nv),obj.film.x); }
  let diffuse = INV_PI*base.rgb*(1.-metal)*(1.-obj.effects.x);
  let hemi = mix(frame.ground.rgb,frame.skyCount.rgb,.5+.5*n.y)+probe(n)+lightMap;
  let reflection = reflect(-v,n);
  var ambient = diffuse*hemi*ao;
  if (mode==0. && frame.ground.w>=0. && obj.options.z==0.) {
    let spec = specularIBL(reflection,nv,rough,f0);
    if (coat > 0.) {
      let top = specularIBL(reflection,nv,coatRough,vec3f(.04));
      ambient = (ambient+ao*(spec+obj.lobes.w*obj.velvet.rgb*rim))*(1.-coat*(.04+.96*rim))+ao*coat*top;
    } else {
      ambient = ambient+ao*(spec+obj.lobes.w*obj.velvet.rgb*rim);
    }
  }
  var color = ambient; var shadow = 1.;
  for (var j = 0u; j < u32(frame.skyCount.w)${forward.count ?? ''}; j++) {
    let light = ${forward.light ?? 'frame.lights[j]'}; let kind = light.posKind.w;
    var l = light.posKind.xyz; var atten = 1.;
    if (kind>.5) {
      let delta = l-i.world; let dist = max(length(delta),.001); l = delta/dist;
      atten /= max(.05,pow(dist,light.params.y));
      if (light.rgbRange.w>0.) { atten *= pow(1.-saturate(pow(dist/light.rgbRange.w,4.)),2.); }
      if (kind==2.) { atten *= smoothstep(light.axisOuter.w,max(light.params.x,light.axisOuter.w+.0001),dot(light.axisOuter.xyz,l)); }
      if (kind==3.) { atten = area(light,delta); }
    }
    if (atten<=0.) { continue; }
    ${forward.visibility || 'let lit = visibility(light,i.world,geomN);'} shadow *= lit;
    let nl = saturate(dot(n,l)); if (nl<=0. || lit<=0.) { continue; }
    let h = normalize(l+v); let nh = saturate(dot(n,h)); let fh = pow5(1.-saturate(dot(v,h)));
    var direct = diffuse*nl;
    if (mode==0.) {
      let f = f0+(1.-f0)*fh;
      var spec = ggx(nl,nv,nh,rough);
      if (obj.velvet.w>0.) { spec = anisotropic(l,v,h,n,rotated,rough); }
      var lobe = (1.-f)*diffuse+f*spec;
      if (coat > 0.) {
        let fc = coat*(.04+.96*fh);
        lobe = lobe*(1.-fc)+fc*ggx(nl,nv,nh,coatRough);
      }
      if (obj.lobes.w > 0.) {
        let inv = 1./max(.07,obj.absorb.w);
        let sheen = (2.+inv)*pow(max(1.-nh*nh,0.),.5*inv)*.5*INV_PI;
        lobe += obj.lobes.w*obj.velvet.rgb*sheen;
      }
      direct = lobe*nl;
    } else if (mode==3.) {
      direct += obj.spec.rgb*specMap*pow(nh,max(.0001,obj.spec.a));
    } else if (mode==4.) {
      var band = vec3f((min(2.,floor(nl*3.))+1.)/3.);
      if (obj.surface.w>0.) {
        let size = vec2i(textureDimensions(auxTex));
        band = textureLoad(auxTex,vec2i(min(size.x-1,i32(nl*f32(size.x))),size.y/2),0).rgb;
      }
      direct = diffuse*band;
    }
    color += direct*light.rgbRange.rgb*atten*lit;
  }
  if (mode==8.) {
    let vv = (frame.view*vec4f(v,0.)).xyz; let x = normalize(vec3f(vv.z,0.,-vv.x)); let y = cross(vv,x);
    let tc = vec2f(dot(x,viewN),dot(y,viewN))*.495+.5;
    color = base.rgb*textureSampleLevel(auxTex,linearSampler,tc,0.).rgb; ambient = vec3f(0);
  }
  if (mode==9.) { color = base.rgb; ambient = vec3f(0); alpha *= 1.-shadow; }
  if (obj.options.z>0.) {
    let tc = vec2f(atan2(reflection.z,reflection.x)*.159154943,asin(clamp(reflection.y,-1.,1.))*INV_PI)+.5;
    var radiance = textureSampleLevel(envTex,linearSampler,tc,rough*4.).rgb;
    if (obj.options.z==2.) { radiance = textureSampleLevel(pmremCube,pmremSampler,reflection,rough*4.).rgb; }
    radiance *= obj.options.w;
    if (mode==3.) { color += specMap*radiance; }
    else { color += radiance*ao*(f0+(1.-f0)*rim+coat*.04); }
  }
  if (obj.effects.x>0.) {
    let split = obj.glass.z*(ior-1.)*.025;
    var through = transmitted(i.world,n,v,ior,rough);
    if (split!=0.) {
      through.r = transmitted(i.world,n,v,ior-split,rough).r;
      through.b = transmitted(i.world,n,v,ior+split,rough).b;
    }
    if (obj.glass.w>0.) { through *= pow(max(obj.absorb.rgb,vec3f(1e-6)),vec3f(obj.glass.y/obj.glass.w)); }
    color += through*base.rgb*obj.effects.x*(1.-metal)*(1.-f0)*(1.-rim);
  }
  let edge = obj.effects.y*pow(1.-nv,2.2); alpha = saturate(alpha+edge*.22);
  let shaded = mix(obj.fx[0].rgb,color+emissive+base.rgb*edge,visible);
  return Lighting(vec4f(min(shaded,vec3f(60000.0)),alpha),vec4f(ambient*visible,alpha));
}
@fragment fn fs(i: Surface, @builtin(front_facing) front: bool) -> @location(0) vec4f {
  return shade(i,front).hdr;
}
@fragment fn fsAO(i: Surface, @builtin(front_facing) front: bool) -> Lighting {
  return shade(i,front);
}
struct ShadowVertex { @builtin(position) clip:vec4f, @location(0) world:vec3f, @location(1) uv:vec2f }
@fragment fn shadowDepth(i:ShadowVertex) -> @builtin(frag_depth) f32 {
  if (obj.maps.w > 0.) {
    let uv = i.uv*obj.uvNormal.xy+obj.extra.zw;
    let opacity = textureSample(albedoTex,texSampler,uv).a*textureSample(alphaTex,texSampler,uv).g*obj.base.a;
    if (opacity<obj.maps.w) { discard; }
  }
  _ = fogVisibility(i.world);
  let light = frame.lights[face.y];
  return select(i.clip.z,radial(light,i.world),light.posKind.w==1.);
}`;

function vertex(kind, shadow, colored = false, motion) {
  const skin = kind === 'skin', inst = kind === 'instance';
  const transform = skin ? '* skin' : inst ? '* instanceModel' : '';
  return /* wgsl */ `
@vertex fn ${shadow ? 'depth' : 'surface'}_${kind}${colored ? '_color' : ''}(@builtin(vertex_index) vertexID:u32,
  @location(0) position: vec3f, @location(1) normal: vec3f, @location(2) uv: vec2f
  ${skin ? ', @location(3) joints: vec4u, @location(4) weights: vec4f' : ''}
  ${colored ? ', @location(5) color: vec4f' : ''} ${inst ? ', @builtin(instance_index) id: u32' : ''}) -> ${shadow ? 'ShadowVertex' : 'Surface'} {
  ${skin ? `let skin = bonePalette[joints.x]*weights.x + bonePalette[joints.y]*weights.y
                     + bonePalette[joints.z]*weights.z + bonePalette[joints.w]*weights.w;` : ''}
  ${inst ? `var instanceID = id;
  ${shadow ? '' : 'if (obj.fx[3].z > 0.) { instanceID = visibleInstances[id+u32(obj.fx[3].z)-1u]; }'}
  let base = instanceID*u32(obj.fx[3].w);
  let instanceModel = mat4x4f(fleet[base],fleet[base+1u],fleet[base+2u],fleet[base+3u]);` : ''}
  let m = obj.model ${transform};
  var pos = position; var norm = normal;
  for (var k=0u;k<u32(obj.extra.y);k++) {
    let index = 2u*(vertexID+u32(obj.offsets[k/4u][k%4u])); let width = textureDimensions(morphTex).x;
    let xy = vec2i(vec2u(index%width,index/width)); let weight = obj.weights[k/4u][k%4u];
    pos += weight*textureLoad(morphTex,xy,0).xyz; norm += weight*textureLoad(morphTex,xy+vec2i(1,0),0).xyz;
  }
  if (obj.surface.y!=0. || obj.surface.z!=0.) {
    pos += normalize(norm)*(textureSampleLevel(displacementTex,texSampler,uv*obj.uvNormal.xy+obj.extra.zw,0.).r*obj.surface.y+obj.surface.z);
  }
  let world = m*vec4f(pos,1.);
  ${shadow ? 'return ShadowVertex(frame.shadowVP[face.x]*world,world.xyz,uv);' : `return Surface(frame.vp*world,world.xyz,normalFor(m,normalize(norm)),uv,${inst ? 'fleet[base+4u]*' : ''}${colored ? 'select(vec4f(1),color,obj.fx[1].w>0.)' : 'vec4f(1)'}${motion?.vertex(transform) ?? ''});`}
}`;
}
const fullscreen = /* wgsl */ `
struct Pixel { @builtin(position) pos: vec4f, @location(0) uv: vec2f }
@vertex fn vs(@builtin(vertex_index) id: u32) -> Pixel {
  let uv = vec2f(f32((id<<1u)&2u),f32(id&2u));
  return Pixel(vec4f(uv*vec2f(2,-2)+vec2f(-1,1),0,1),uv);
}
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var glow: texture_2d<f32>;
struct Post { threshold: f32, strength: f32, exposure: f32, tone: f32, ssao: f32 }
@group(0) @binding(3) var<uniform> settings: Post;
@group(0) @binding(4) var ambientTex: texture_2d<f32>;
@group(0) @binding(5) var occlusionTex: texture_2d<f32>;
${bilateralShader}
fn rgb(uv: vec2f) -> vec3f { return textureSampleLevel(src,samp,uv,0.0).rgb; }
fn luma(c: vec3f) -> f32 { return dot(c,vec3f(0.299,0.587,0.114)); }
// FXAA operates on display-referred luma after the tone curve.
@fragment fn fxaa(i: Pixel) -> @location(0) vec4f {
  let uv = i.uv; let px = 1.0/vec2f(textureDimensions(src)); let pixel = textureSampleLevel(src,samp,uv,0.0); let center = pixel.rgb;
  let m = luma(center); let nw = luma(rgb(uv-px)); let ne = luma(rgb(uv+px*vec2f(1,-1)));
  let sw = luma(rgb(uv+px*vec2f(-1,1))); let se = luma(rgb(uv+px));
  let lo = min(m,min(min(nw,ne),min(sw,se))); let hi = max(m,max(max(nw,ne),max(sw,se)));
  if (hi-lo < max(0.0312,hi*0.125)) { return pixel; }
  let d = vec2f((sw+se)-(nw+ne),(nw+sw)-(ne+se));
  let reduce = max((nw+ne+sw+se)*0.03125,0.0078125);
  let dir = px*clamp(d/(min(abs(d.x),abs(d.y))+reduce),vec2f(-8),vec2f(8));
  let a = 0.5*(rgb(uv-dir/6.0)+rgb(uv+dir/6.0));
  let b = 0.5*a+0.25*(rgb(uv-dir*0.5)+rgb(uv+dir*0.5));
  return vec4f(select(b,a,luma(b)<lo || luma(b)>hi),pixel.a);
}
@fragment fn blit(i: Pixel) -> @location(0) vec4f { return textureSampleLevel(src,samp,i.uv,0.0); }
@fragment fn bright(i: Pixel) -> @location(0) vec4f {
  let c = textureSampleLevel(src,samp,i.uv,0.0).rgb;
  let lum = dot(c,vec3f(0.2126,0.7152,0.0722));
  return vec4f(c*max(lum-settings.threshold,0.0)/max(lum,0.001),1.0);
}
fn blur(uv: vec2f, dir: vec2f) -> vec4f {
  let d = dir/vec2f(textureDimensions(src));
  return 0.227027*textureSampleLevel(src,samp,uv,0.0)
    + 0.316216*(textureSampleLevel(src,samp,uv+1.384615*d,0.0)+textureSampleLevel(src,samp,uv-1.384615*d,0.0))
    + 0.070270*(textureSampleLevel(src,samp,uv+3.230769*d,0.0)+textureSampleLevel(src,samp,uv-3.230769*d,0.0));
}
@fragment fn horizontal(i: Pixel) -> @location(0) vec4f { return blur(i.uv,vec2f(1,0)); }
@fragment fn vertical(i: Pixel) -> @location(0) vec4f { return blur(i.uv,vec2f(0,1)); }
// AgX inset/outset in linear sRGB and the base sigmoid polynomial.
fn agx(c: vec3f) -> vec3f {
  let inset = mat3x3f(vec3f(0.842479,0.042328,0.042375),vec3f(0.078433,0.878469,0.078434),vec3f(0.079224,0.079166,0.879142));
  let outset = mat3x3f(vec3f(1.196879,-0.052897,-0.052972),vec3f(-0.098020,1.151903,-0.098043),vec3f(-0.099030,-0.098961,1.151073));
  let x = saturate((log2(max(inset*c,vec3f(1e-8)))+12.47393)/16.5);
  let x2 = x*x; let x4 = x2*x2;
  let y = 15.5*x4*x2 - 40.14*x4*x + 31.96*x4 - 6.868*x2*x + 0.4298*x2 + 0.1191*x - 0.00232;
  return pow(saturate(outset*y),vec3f(2.2));
}
@group(0) @binding(6) var streakTex: texture_2d<f32>;
@fragment fn composite(i: Pixel) -> @location(0) vec4f {
  return compose(i,vec3f(0.));
}
@fragment fn compositeStreak(i: Pixel) -> @location(0) vec4f {
  return compose(i,textureSampleLevel(streakTex,samp,i.uv,0.).rgb);
}
fn compose(i: Pixel, streak: vec3f) -> vec4f {
  let pixel = textureSampleLevel(src,samp,i.uv,0.0);
  var x = pixel.rgb;
  if (settings.strength > 0.) {
    x += (textureSampleLevel(glow,samp,i.uv,0.0).rgb+streak)*settings.strength;
  }
  if (settings.ssao > 0.5) {
    let indirect = textureSampleLevel(ambientTex,samp,i.uv,0.).rgb;
    let ao = textureSampleLevel(occlusionTex,samp,i.uv,0.0).r;
    x -= indirect*(1.0-ao);
  }
  x = max(x,vec3f(0.0));
  if (settings.tone != 5.0) { x *= settings.exposure; }
  switch u32(settings.tone) {
    case 1u: { x = x*(2.51*x+0.03)/(x*(2.43*x+0.59)+0.14); }
    case 2u: { x = agx(x); }
    case 3u: { x = x/(1.0+x); }
    case 4u: {
      x = max(x-0.004,vec3f(0.0));
      x = pow((x*(6.2*x+0.5))/(x*(6.2*x+1.7)+0.06),vec3f(2.2));
    }
    default: {}
  }
  let srgb = select(1.055*pow(x,vec3f(1.0/2.4))-0.055,12.92*x,x<=vec3f(0.0031308));
  return vec4f(saturate(srgb),pixel.a);
}`;

function createTimer(device) {
  if (!device.features.has('timestamp-query')) return null;
  const querySet = device.createQuerySet({type:'timestamp',count:2});
  const resolve = device.createBuffer({size:16,usage:GPUBufferUsage.QUERY_RESOLVE|GPUBufferUsage.COPY_SRC});
  const ring = Array.from({length:2},() => device.createBuffer({size:16,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ}));
  const median = new GpuMedian();
  let next = 0;
  return {
    median,
    begin() {
      // Never wait for a busy readback slot. Queue order protects the shared resolve buffer.
      const slot = ring[next];
      if (slot.mapState !== 'unmapped') return null;
      next = (next+1)%ring.length;
      return {
        start:{querySet,beginningOfPassWriteIndex:0}, end:{querySet,endOfPassWriteIndex:1},
        resolve(enc) { enc.resolveQuerySet(querySet,0,2,resolve,0); enc.copyBufferToBuffer(resolve,0,slot,0,16); },
        read() {
          slot.mapAsync(GPUMapMode.READ).then(() => {
            if (slot.mapState !== 'mapped') return;
            const stamps = new BigUint64Array(slot.getMappedRange());
            median.push(Number(stamps[1]-stamps[0])); slot.unmap();
          },() => {}); // destroy() cancels pending maps
        }
      };
    },
    dispose() { querySet.destroy(); resolve.destroy(); for (const slot of ring) slot.destroy(); }
  };
}

export async function createWebGPU(options) {
  if (!globalThis.navigator?.gpu) return null;
  let adapter, device;
  try {
    adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) return null;
    const coreFeatures = ['indirect-first-instance','timestamp-query','texture-compression-bc','float32-filterable']
      .filter(f => adapter.features.has(f));
    const optionalFeatures = ['shader-f16','rg11b10ufloat-renderable','depth32float-stencil8','subgroups']
      .filter(f => adapter.features.has(f));
    try {
      device = await adapter.requestDevice({ requiredFeatures: [...coreFeatures, ...optionalFeatures] });
    } catch {
      device = await adapter.requestDevice({ requiredFeatures: coreFeatures });
    }
  } catch { return null; }
  const info = device.adapterInfo || adapter.info;
  const gpu = [info?.vendor,info?.architecture,info?.description].filter(Boolean).join(' ') || 'WebGPU';
  const report = options.onError ?? console.error;
  const onError = e => report(e.error);
  const ctx = options.canvas.getContext('webgpu');
  if (!ctx) { device.destroy(); return null; }
  device.addEventListener('uncapturederror',onError);
  try {
    return await initialize(device,ctx,options,gpu,onError);
  } catch (error) {
    device.removeEventListener('uncapturederror',onError);
    ctx.unconfigure(); device.destroy(); throw error;
  }
}

// A culler owns its compute pipelines. Only buffers allocated here belong to
// the renderer; externally supplied GPU streams remain under caller control.
function cullerBinding(renderer,commands,culler,mesh,opts) {
  const {device} = renderer, B = GPUBufferUsage;
  if (!mesh?.isInstancedMesh || Array.isArray(mesh.material) || mesh.material.isShaderMaterial) {
    throw new TypeError('GPU culling requires an InstancedMesh with a single built-in material');
  }
  if (culler?.device && culler.device !== device) throw new Error('GPUCuller must use the renderer device');
  const packets = !!mesh.indirect || opts.slotCount != null;
  const method = packets ? 'dispatchIndirectCull' : 'dispatchInstanceCompaction';
  if (typeof culler?.[method] !== 'function') throw new TypeError(`Expected GPUCuller.${method}`);
  const owned = new Map(), world = new Matrix4(), local = new Matrix4(), sphere = new Sphere();
  let bounds, version, source, positionVersion, lastCount;
  function stream(name,size,usage = 0) {
    const external = opts[name];
    if (external) {
      if (external.size < size) throw new RangeError(`GPU culling ${name} too small`);
      return external;
    }
    let buffer = owned.get(name);
    if (!buffer || buffer.size < size) {
      if (buffer) commands.destroy(buffer); else renderer.info.memory.buffers++;
      buffer = device.createBuffer({label:`Rattle | ${name}`,size,usage:B.STORAGE|B.COPY_DST|usage});
      owned.set(name,buffer);
    }
    return buffer;
  }
  const packet = new Uint32Array(5);
  return {
    run({encoder,camera,height}) {
      if (culler.enabled === false || culler.disposed) return null;
      const params = {projScaleY:Math.abs(camera.projectionMatrix.elements[5])*height*.5,...opts};
      if (packets) {
        const data = mesh.indirect?.commands, count = opts.slotCount ?? (data ? data.byteLength/20 : 0);
        if (!count) return null;
        if (!data && !opts.indirectBuffer) throw new Error('Expected an indirect command buffer');
        if (!renderer.capabilities.indirectFirstInstance && data && !opts.indirectBuffer) {
          // Nonzero firstInstance is a no-op on these devices. Preserve the
          // renderer's CPU packet fallback instead of dropping those draws.
          const view = new DataView(data.buffer,data.byteOffset,data.byteLength);
          for (let i=16;i<data.byteLength;i+=20) if (view.getUint32(i,true)) return null;
        }
        const indirect = stream('indirectBuffer',20*count,B.INDIRECT);
        if (!opts.indirectBuffer) {
          if (data.byteLength !== count*20) throw new RangeError('GPU culling slot count mismatch');
          renderer.writeBuffer(indirect,data); params.forceDispatch = true;
        }
        culler.ensureCapacity?.(count);
        if (culler.dispatchIndirectCull(encoder,camera,indirect,count,params) === false) return null;
        return {indirect,count};
      }
      const {geometry,instanceMatrix} = mesh, count = opts.instanceCount ?? mesh.count;
      if (!(count > 0)) return null;
      if (count > mesh.count) throw new RangeError('GPU culling exceeds instance count');
      const spheres = stream('spheresBuffer',16*count), indices = stream('outIndicesBuffer',4*count);
      const indirect = stream('indirectBuffer',20,B.INDIRECT);
      if (!opts.spheresBuffer && (lastCount !== count || source !== geometry || positionVersion !== geometry.attributes.position.version ||
          !instanceMatrix.version || version !== instanceMatrix.version || !world.equals(mesh.matrixWorld))) {
        if (!geometry.boundingSphere || (source === geometry && positionVersion !== geometry.attributes.position.version)) geometry.computeBoundingSphere();
        if (!bounds || bounds.length < count*4) bounds = new Float32Array(count*4);
        world.copy(mesh.matrixWorld);
        for (let i=0;i<count;i++) {
          mesh.getMatrixAt(i,local).premultiply(world);
          sphere.copy(geometry.boundingSphere).applyMatrix4(local);
          sphere.center.toArray(bounds,4*i); bounds[4*i+3] = sphere.radius;
        }
        renderer.writeBuffer(spheres,bounds.subarray(0,count*4));
        lastCount = count; source = geometry; positionVersion = geometry.attributes.position.version; version = instanceMatrix.version;
      }
      const range = geometry.drawRange, limit = geometry.index?.count ?? geometry.attributes.position.count;
      packet[0] = Math.max(0,Math.min(range.count,limit-range.start)); packet[2] = range.start;
      renderer.writeBuffer(indirect,packet);
      if (culler.dispatchInstanceCompaction(encoder,camera,spheres,indices,indirect,count,params) === false) return null;
      return {indirect,indices,count:1};
    },
    dispose() {
      for (const buffer of owned.values()) { commands.destroy(buffer); renderer.info.memory.buffers--; }
      owned.clear();
    }
  };
}

async function initialize(device,ctx,options,gpu,onError) {
  const format = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({device,format,alphaMode:options.alpha ? 'premultiplied' : 'opaque',usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_SRC});
  const kinds = ['mesh','instance','skin'];
  const reverse = options.reversedDepthBuffer === true;
  function pbrModule(forward,motion,oit) {
    return device.createShaderModule({label:'Rattle | PBR and sun depth',code:lighting(forward,motion) +
      kinds.map(k => vertex(k,false,false,motion)+vertex(k,false,true,motion)+vertex(k,true)).join('') +
      (motion?.fragment ?? '') + (oit?._fragment(reverse) ?? '')});
  }
  const module = pbrModule();
  const post = device.createShaderModule({ label: 'Rattle | HDR resolve and mip blits', code: fullscreen });
  const defaultSamples = options.antialias === false ? 1 : 4;
  let sampleCount = defaultSamples;
  const sceneDepth = reverse ? 'depth32float' : 'depth24plus';
  // The reconstruction math uses the projection coefficients directly. Only
  // the clear-depth sky rejection depends on which way the depth axis runs.
  function aoModule() {
    const code = ssaoShader(sampleCount);
    return device.createShaderModule({label:'Rattle | SSAO',code:reverse ? code.replace('rawZ >= 0.99995','rawZ <= 0.0') : code});
  }
  const ao = aoModule();
  for (const shader of [module,post,ao]) {
    const { messages } = await shader.getCompilationInfo();
    const errors = messages.filter(m => m.type === 'error');
    if (errors.length) throw new Error(errors.map(e => `${shader.label}:${e.lineNum}:${e.linePos} ${e.message}`).join('\n'));
  }
  const timer = createTimer(device);
  const renderer = new RendererSettings(options);
  renderer.domElement = options.canvas; renderer.device = device;
  const programmable = webgpuProgrammable(renderer,ctx,format), {commands} = programmable;
  const {indirectFirstInstance} = renderer.capabilities;
  renderer.targets = programmable.targets;
  const cullers = new Map();
  renderer.attachGpuCuller = (culler,mesh,opts = {}) => {
    const binding = cullerBinding(renderer,commands,culler,mesh,opts);
    cullers.get(mesh)?.detach();
    const hook = context => {
      binding.draw = context.frameData.all.some(o => (o.sourceObject ?? o) === mesh) ? binding.run(context) : null;
    };
    binding.detach = () => {
      if (cullers.get(mesh) !== binding) return;
      renderer.removeComputeHook(hook); mesh.removeEventListener('dispose',binding.detach);
      cullers.delete(mesh); binding.dispose();
    };
    mesh.addEventListener('dispose',binding.detach);
    cullers.set(mesh,binding); renderer.addComputeHook('preOpaque',hook);
    return binding.detach;
  };
  device.lost.then(event => renderer._contextChanged(true,event));
  renderer.stats.gpuTimingSupported = !!timer;
  const B = GPUBufferUsage, T = GPUTextureUsage, V = GPUShaderStage.VERTEX, F = GPUShaderStage.FRAGMENT;
  const buffer = (size,usage) => device.createBuffer({ size,usage: usage | B.COPY_DST });
  const upload = (buf,data) => renderer.writeBuffer(buf,data);
  const layout = entries => device.createBindGroupLayout({ entries: entries.map((e,binding) => ({ binding,...e })) });
  const group = (layout,resources) => device.createBindGroup({ layout,entries: resources.map((r,binding) => ({ binding,resource: r instanceof GPUBuffer ? { buffer:r } : r })) });
  const uniform = { visibility: V|F, buffer: {} }, dynUniform = { visibility: V|F, buffer: { type: 'uniform', hasDynamicOffset: true } };
  const storage = { visibility: V, buffer: { type: 'read-only-storage' } };
  const tex = { visibility: F, texture: {} }, filtering = { visibility: F, sampler: {} };
  const globals = layout([uniform,uniform]);
  const objects = layout([dynUniform,storage,storage,{visibility:V|F,sampler:{}},tex,tex,
    {visibility:V,texture:{}},{visibility:V,texture:{sampleType:'unfilterable-float'}},storage]);
  const textures = layout([...Array(10).fill(tex),{visibility:F,texture:{sampleType:'depth'}},
    {visibility:F,texture:{viewDimension:'cube'}},filtering,tex,filtering,tex]);
  const postBindings = [tex,filtering,tex,uniform,tex,tex];
  const passes = layout(postBindings), mips = layout([tex,filtering]);
  let streakLayout, bloomCompute;
  const streakBindings = () => streakLayout ??= layout([...postBindings,tex]);
  function computeBloom(settings) {
    if (!settings.computeBloom || !settings.bloom || !(settings.bloomStrength > 0)) return null;
    bloomCompute ??= new WebGpuBloomCompute(device);
    return bloomCompute.enabled ? bloomCompute : null;
  }
  const aoLayouts = new Map(), aoModules = new Map([[sampleCount,ao]]);
  function aoLayout() {
    if (!aoLayouts.has(sampleCount)) aoLayouts.set(sampleCount,layout([{visibility:F,texture:{sampleType:'depth',multisampled:sampleCount>1}},uniform]));
    return aoLayouts.get(sampleCount);
  }
  const pipelineLayout = (...bindGroupLayouts) => device.createPipelineLayout({ bindGroupLayouts });
  const mainLayout = pipelineLayout(globals,objects,textures), shadowLayout = pipelineLayout(globals,objects);
  const frameBuffer = buffer(4*FRAME_FLOATS,B.UNIFORM), frameGroup = group(globals,[frameBuffer,frameBuffer]);
  const faceGroups = [];
  function shadowGroup({index,light}) {
    let entry = faceGroups[index];
    if (!entry) {
      const selector = buffer(16,B.UNIFORM);
      faceGroups[index] = entry = {selector,bind:group(globals,[frameBuffer,selector])};
    }
    if (entry.light!==light) {
      upload(entry.selector,new Uint32Array([index,light,0,0])); entry.light = light;
    }
    return entry.bind;
  }
  const postBuffer = buffer(32,B.UNIFORM), projectionBuffer = buffer(32,B.UNIFORM), dummy = buffer(96,B.STORAGE);
  const sampler = device.createSampler({ magFilter:'linear', minFilter:'linear', mipmapFilter:'linear', maxAnisotropy: 8,
    addressModeU:'repeat', addressModeV:'repeat' });
  const linear = device.createSampler({ magFilter:'linear',minFilter:'linear' });
  const pmremSampler = device.createSampler({magFilter:'linear',minFilter:'linear',mipmapFilter:'linear'});
  let env;
  function updateEnvironment() {
    const data = environmentData();
    if (data === env?.data) return;
    env?.dispose();
    const image = {format:'rgba8unorm',usage:T.COPY_DST|T.TEXTURE_BINDING};
    const cube = device.createTexture({...image,size:[data.size,data.size,6],mipLevelCount:data.levels.length});
    for (const [mipLevel,{size,faces}] of data.levels.entries()) for (const [face,pixels] of faces.entries()) {
      device.queue.writeTexture({texture:cube,mipLevel,origin:[0,0,face]},pixels,{bytesPerRow:size*4},[size,size,1]);
    }
    const lut = device.createTexture({...image,size:[data.size,data.size]});
    device.queue.writeTexture({texture:lut},data.lut,{bytesPerRow:data.size*4},[data.size,data.size]);
    env = {data,cube:cube.createView({dimension:'cube'}),lut:lut.createView(),dispose() {cube.destroy(); lut.destroy();}};
  }
  updateEnvironment();
  const shadow = device.createTexture({ size:[SHADOW_SIZE,SHADOW_SIZE],format:'depth32float',usage:T.RENDER_ATTACHMENT|T.TEXTURE_BINDING });
  const legacyShadow = shadow.createView();
  let shadowView = legacyShadow, forward, forwardGroup, forwardLayout, taa, oit, variant = 0;
  const variants = new Map([[0,module]]);
  function selectFeatures(settings,direct,f,csm) {
    taa = !direct && !settings.taa?.disposed ? settings.taa : null;
    oit = !direct && settings.oit && (f.transparent.length || f.groupedDraws.some(d=>d.material.transparent)) ? settings.oit : null;
    if (oit) oit.depthCompare = reverse ? 'greater-equal' : 'less-equal';
    sampleCount = taa || oit ? 1 : defaultSamples;
    const cluster = settings.clusteredLighting?.enabled && settings.clusteredLighting._forwardBindings && settings.clusteredLighting;
    const provider = csm || cluster;
    shadowView = csm?.atlasView ?? legacyShadow;
    variant = (provider ? 1 : 0) | (csm ? 2 : 0) | (taa ? 4 : 0) | (oit ? 8 : 0);
    if (provider && !forward) {
      forward = provider._forwardBindings(device,layout,group,buffer);
      forwardLayout = pipelineLayout(globals,objects,textures,forward.layout);
    }
    const next = provider && forward.bind(csm,cluster);
    if (forwardGroup !== next) { forwardGroup = next; bundleEpoch++; }
    if (!variants.has(variant)) variants.set(variant,pbrModule(provider ? provider._forwardShader(csm) : undefined,taa?._motion,oit));
  }
  const pipelines = new Map(), warming = new Map();
  function createPipeline(key,desc,asyncCompile) {
    if (asyncCompile && device.createRenderPipelineAsync) {
      if (!warming.has(key)) {
        const promise = device.createRenderPipelineAsync(desc).then(pipeline => {
          if (!renderer.isDisposed && !pipelines.has(key)) pipelines.set(key,pipeline);
        }).finally(() => warming.delete(key));
        warming.set(key,promise);
      }
      return warming.get(key);
    }
    const pipeline = device.createRenderPipeline(desc);
    pipelines.set(key,pipeline); return pipeline;
  }
  function scenePipeline(kind, side, depth, alpha, ssao, target, colored, asyncCompile = false) {
    const output = target?.format ?? HDR, samples = target?.samples ?? sampleCount;
    const depthFormat = depth ? 'depth32float' : target ? target.depthFormat : sceneDepth;
    // Shadow maps have their own forward-Z coordinates, compare and bias.
    const weighted = alpha && oit;
    const depthCompare = weighted ? oit.depthCompare : reverse && !depth ? 'greater-equal' : 'less-equal';
    const count = target?.colors?.length ?? 1, frontFace = target?.flipWinding ? 'cw' : 'ccw';
    const key = `${kind}/${side}/${depth}/${alpha}/${ssao}/${output}/${samples}/${depthFormat}/${depthCompare}/${count}/${frontFace}/${colored}/${depth ? 0 : variant}`;
    if (pipelines.has(key)) return pipelines.get(key);
    if (asyncCompile && warming.has(key)) return warming.get(key);
    const attributes = ['float32x3','float32x3','float32x2','uint16x4','float32x4'].slice(0,kind==='skin'?5:3)
      .map((format,shaderLocation) => ({ format,shaderLocation,offset:[0,12,24,32,40][shaderLocation] }));
    const stride = kind==='skin' ? 56 : 32;
    if (colored && !depth) attributes.push({format:'float32x4',shaderLocation:5,offset:stride});
    const blend = alpha ? { color:{srcFactor:'src-alpha',dstFactor:'one-minus-src-alpha'},alpha:{srcFactor:'one',dstFactor:'one-minus-src-alpha'} } : undefined;
    const module = variants.get(depth ? 0 : variant);
    const colors = weighted ? oit._blendStates : Array.from({length:ssao ? 2 : count},
      (_,i) => ({format:output,blend,writeMask:ssao || !i ? 15 : 0}));
    if (!depth && taa && !weighted) colors.push({format:'rg16float',writeMask:alpha ? 0 : 3});
    const entryPoint = weighted ? 'fsOit' : 'fs'+(taa && !alpha ? 'Motion' : '')+(ssao ? 'AO' : '');
    return createPipeline(key,{ label: key, layout: depth ? shadowLayout : forwardGroup ? forwardLayout : mainLayout,
      vertex:{ module,entryPoint:`${depth?'depth':'surface'}_${kind}${colored && !depth ? '_color' : ''}`,
        buffers:[{arrayStride:stride+(colored ? 16 : 0),attributes}] },
      fragment:depth ? {module,entryPoint:'shadowDepth',targets:[]} : {module,entryPoint,targets:colors},
      primitive:{ frontFace,cullMode:['back','front','none'][side] },multisample:{ count:depth ? 1 : samples },
      depthStencil:depthFormat ? { format:depthFormat,depthWriteEnabled:!alpha,depthCompare,
        depthBias:depth ? 2 : 0,depthBiasSlopeScale:depth ? 1 : 0 } : undefined },asyncCompile);
  }
  function screenPipeline(entryPoint,output,asyncCompile = false) {
    const isAO = entryPoint === 'occlusion';
    const key = entryPoint+'/'+output+(isAO ? sampleCount : '');
    if (isAO && !aoModules.has(sampleCount)) aoModules.set(sampleCount,aoModule());
    const bindings = isAO ? aoLayout() : entryPoint === 'compositeStreak' ? streakBindings() :
      ['composite','bright','horizontal','vertical'].includes(entryPoint) ? passes : mips;
    if (pipelines.has(key)) return pipelines.get(key);
    return createPipeline(key,{ label:key,
      layout:pipelineLayout(bindings),vertex:{module:post,entryPoint:'vs'},
      fragment:{module:isAO ? aoModules.get(sampleCount) : post,entryPoint,targets:[{format:output}]} },asyncCompile);
  }
  function fullscreenPass(encoder,name,output,bind,fmt = HDR,timestampWrites) {
    const pass = encoder.beginRenderPass({ label:name === 'compositeStreak' ? 'composite' : name,timestampWrites,colorAttachments:[{view:output,loadOp:'clear',storeOp:'store'}] });
    pass.setPipeline(screenPipeline(name,fmt)); pass.setBindGroup(0,bind); pass.draw(3); pass.end();
  }
  commands.generateMips = (encoder,texture,face) => {
    const view = baseMipLevel => texture.createView({dimension:'2d',baseArrayLayer:face,arrayLayerCount:1,baseMipLevel,mipLevelCount:1});
    for (let i=1;i<texture.mipLevelCount;i++) fullscreenPass(encoder,'blit',view(i),group(mips,[view(i-1),linear]),texture.format);
  };
  // Programmable pipelines (and their render bundles) need the exact same
  // attachment signature as the fixed pass, including the SSAO ambient MRT.
  function hdrLayout(ssao) {
    const colors = ssao ? [{format:HDR},{format:HDR}] : [{format:HDR}];
    if (taa) colors.push({format:'rg16float'});
    return {format:HDR,samples:sampleCount,depthFormat:sceneDepth,formatKey:colors.map(c=>c.format).join(','),colors};
  }
  // The optional Hi-Z and GTAO modules assume forward depth. Adapt once per
  // opaque pass, preserving individual MSAA samples and the original attachment
  // for SSAO, transparency and user hooks. No conversion on the normal path.
  const depthConversions = new Map();
  let pluginDepth;
  function forwardDepth(enc,view,{width,height,samples}) {
    let conversion = depthConversions.get(samples);
    if (!conversion) {
      const multi = samples > 1;
      const bindings = layout([{visibility:F,texture:{sampleType:'depth',multisampled:multi}}]);
      const code = `@group(0) @binding(0) var srcDepth: ${multi ? 'texture_depth_multisampled_2d' : 'texture_depth_2d'};
        @fragment fn forward(@builtin(position) p:vec4f ${multi ? ', @builtin(sample_index) s:u32' : ''}) -> @builtin(frag_depth) f32 {
          return 1. - textureLoad(srcDepth,vec2i(p.xy),${multi ? 's' : '0'});
        }`;
      const pipe = device.createRenderPipeline({layout:pipelineLayout(bindings),vertex:{module:post,entryPoint:'vs'},
        fragment:{module:device.createShaderModule({code}),entryPoint:'forward',targets:[]},multisample:{count:samples},
        depthStencil:{format:'depth32float',depthWriteEnabled:true,depthCompare:'always'}});
      conversion = {bindings,pipe,groups:new WeakMap()}; depthConversions.set(samples,conversion);
    }
    if (pluginDepth?.width !== width || pluginDepth.height !== height || pluginDepth.samples !== samples) {
      if (pluginDepth) commands.destroy(pluginDepth.texture);
      const texture = device.createTexture({size:[width,height],format:'depth32float',sampleCount:samples,usage:T.RENDER_ATTACHMENT|T.TEXTURE_BINDING});
      pluginDepth = {width,height,samples,texture,view:texture.createView()};
    }
    let bind = conversion.groups.get(view);
    if (!bind) conversion.groups.set(view,bind = group(conversion.bindings,[view]));
    const pass = enc.beginRenderPass({label:'Forward depth for compute',colorAttachments:[],depthStencilAttachment:{
      view:pluginDepth.view,depthLoadOp:'clear',depthClearValue:0,depthStoreOp:'store'}});
    pass.setPipeline(conversion.pipe); pass.setBindGroup(0,bind); pass.draw(3); pass.end();
    return pluginDepth.view;
  }
  let targets, capture;
  renderer._releaseTargets = () => {
    if (pluginDepth) commands.destroy(pluginDepth.texture); pluginDepth = null;
    targets?.dispose(); targets = null;
    bloomCompute?.dispose(); bloomCompute = null;
    if (capture) commands.destroy(capture.texture); capture = null;
  };
  function sceneCopy(target) {
    const {width,height,format} = target;
    if (capture?.width!==width || capture.height!==height || capture.format!==format) {
      if (capture) commands.destroy(capture.texture);
      const texture = device.createTexture({size:[width,height],format,usage:T.TEXTURE_BINDING|T.COPY_DST});
      capture = {width,height,format,texture,view:texture.createView()};
    }
    return capture;
  }
  function resize(w,h,ssao,fxaa) {
    const outputW = options.canvas.width, outputH = options.canvas.height;
    if (targets?.w === w && targets.h === h && targets.ssao === ssao && targets.fxaa === fxaa &&
        targets.samples === sampleCount && targets.velocity === taa?.velocityView) return;
    if (targets || capture || pluginDepth) renderer._releaseTargets();
    const allocated = [];
    function attachmentTexture(format,samples = 1,half = false,display = false) {
      const width = display ? outputW : w, height = display ? outputH : h;
      const size = half ? [Math.max(1,width>>1),Math.max(1,height>>1)] : [width,height];
      const texture = device.createTexture({ size,format,sampleCount:samples,
        usage:T.RENDER_ATTACHMENT | (samples === 1 || format === sceneDepth ? T.TEXTURE_BINDING : 0) | (samples===1 && format===HDR ? T.COPY_SRC : 0) });
      allocated.push(texture); return texture;
    }
    const attachment = (...params) => attachmentTexture(...params).createView();
    const depth = attachment(sceneDepth,sampleCount), hdrTexture = attachmentTexture(HDR), hdr = hdrTexture.createView();
    const msaa = sampleCount > 1 ? attachment(HDR,sampleCount) : null;
    // WebGPU zero-initializes the one-texel fallback. Disabled bloom never samples it.
    const black = device.createTexture({size:[1,1],format:'rgba8unorm',usage:T.TEXTURE_BINDING});
    allocated.push(black);
    const ambient = ssao && attachment(HDR), ambientMS = ssao && sampleCount > 1 && attachment(HDR,sampleCount);
    const raw = ssao && attachment('rg16float',1,true), temp = ssao && attachment('rg16float',1,true);
    const display = fxaa && attachment('rgba8unorm',1,false,true);
    const outputs = new WeakMap(), blackView = black.createView();
    const screen = (src,aux = src,streak) => {
      const resources = [src,linear,aux,postBuffer,ambient || src,raw || src];
      if (streak) resources.push(streak);
      return group(streak ? streakBindings() : passes,resources);
    };
    targets = { ...hdrLayout(ssao),w,h,width:w,height:h,hdrTexture,ssao,fxaa,depth,hdr,msaa,ambient,ambientMS,raw,temp,display,
      velocity:taa?.velocityView,
      output(src) {
        if (!outputs.has(src)) outputs.set(src,{
          plain:screen(src,blackView),
          computed(compute,streak) {
            if (streak) return this.withStreak ??= screen(src,compute.bloomView,compute.streakView);
            return this.withBloom ??= screen(src,compute.bloomView);
          },
          ensureBloom() {
            const ping = targets.ping ??= attachment(HDR,1,true,true), pong = targets.pong ??= attachment(HDR,1,true,true);
            return this.bloom ??= {ping,pong,bright:screen(src),horizontal:screen(ping),vertical:screen(pong),composite:screen(src,ping)};
          }
        });
        return outputs.get(src);
      },
      ao:ssao && group(aoLayout(),[depth,projectionBuffer]),aoH:ssao && group(mips,[raw,linear]),aoV:ssao && group(mips,[temp,linear]),
      present:fxaa && group(mips,[display,linear]),dispose:() => allocated.forEach(t => t.destroy()) };
  }
  const geometries = new Map(), images = new Map(), draws = new Map(), matGroups = new Map(), {memory} = renderer.info;
  // Packed dynamic-offset object uniform slab: 1 single writeBuffer upload per frame for only dirty range!
  const objAlign = Math.max(256, device.limits?.minUniformBufferOffsetAlignment || 256);
  // The temporal variant appends prevModel in the unused object stride.
  const objByteSize = (OBJECT_FLOATS+16) * 4;
  const objStrideBytes = Math.ceil(objByteSize / objAlign) * objAlign;
  const objStrideFloats = objStrideBytes >> 2;
  let objCapacity = 256;
  let objSlabBuf = buffer(objCapacity * objStrideBytes, B.UNIFORM);
  let objSlabF32 = new Float32Array(objCapacity * objStrideFloats);
  let objSlabU32 = new Uint32Array(objSlabF32.buffer);
  const objScratchF32 = new Float32Array(OBJECT_FLOATS+16);
  const objScratchU32 = new Uint32Array(objScratchF32.buffer);
  memory.buffers++;
  const freeSlots = [];
  let highWaterSlot = 0;
  let bundleEpoch = 1;
  let renderFrameId = 0;
  const canBundle = typeof device.createRenderBundleEncoder === 'function';
  let opaqueBundle = null;
  const shadowBundles = [];
  const defaultAfterRender = Object3D.prototype.onAfterRender;
  const projUniformScratch = new Float32Array(8), postUniformScratch = new Float32Array(8);
  let projZ01Mat = null;
  function ensureObjSlab(minSlots) {
    if (minSlots <= objCapacity) return;
    let nextCap = objCapacity * 2;
    while (nextCap < minSlots) nextCap *= 2;
    const nextF32 = new Float32Array(nextCap * objStrideFloats);
    nextF32.set(objSlabF32);
    commands.destroy(objSlabBuf);
    objSlabBuf = buffer(nextCap * objStrideBytes, B.UNIFORM);
    objSlabF32 = nextF32;
    objSlabU32 = new Uint32Array(nextF32.buffer);
    objCapacity = nextCap;
    bundleEpoch++;
  }
  function geometry(g) {
    let res = geometries.get(g);
    if (res) {
      if (res.frame === renderFrameId || res.version === geometryVersion(g)) {
        res.frame = renderFrameId;
        return res;
      }
      res.dispose();
    }
    const { vertices,indices,version,morph } = geometryData(g);
    let morphTexture;
    if (morph) {
      const {width,height,data} = morph;
      morphTexture = device.createTexture({size:[width,height],format:'rgba32float',usage:T.TEXTURE_BINDING|T.COPY_DST});
      device.queue.writeTexture({texture:morphTexture},data,{bytesPerRow:width*16},[width,height]); memory.textures++;
    }
    const vertex = buffer(vertices.byteLength,B.VERTEX), index = buffer(indices.byteLength,B.INDEX);
    upload(vertex,vertices); upload(index,indices);
    memory.geometries++; memory.buffers += 2;
    const dispose = () => {
      if (morphTexture) { commands.destroy(morphTexture); memory.textures--; }
      commands.destroy(vertex); commands.destroy(index); geometries.delete(g); g._cleanup.delete(dispose);
      memory.geometries--; memory.buffers -= 2; bundleEpoch++;
    };
    res = { vertex,index,version,frame:renderFrameId,count:indices.length,morph:morphTexture?.createView(),dispose }; g.onDispose(renderer,dispose); geometries.set(g,res); bundleEpoch++; return res;
  }
  function textureView(t,srgb,encoder) {
    if (t.isData3DTexture) throw new TypeError('Use a texture_3d shader binding for volume data, not a 2D material map');
    const storageFormat = textureFormat(t);
    if (storageFormat?.endsWith('32float') && !device.features.has('float32-filterable')) {
      throw new Error('Filtered float32 material maps require float32-filterable; use a half-float map or a ShaderMaterial');
    }
    if (t.isRenderTargetTexture || t.isCompressedTexture || storageFormat!=='rgba8unorm') return programmable.targets.image(t);
    let pair = images.get(t);
    if (!pair) {
      pair = new Map(); images.set(t,pair);
      pair.dispose = () => {
        for (const r of pair.values()) commands.destroy(r.texture);
        memory.textures -= pair.size; images.delete(t); t._cleanup.delete(pair.dispose);
      };
      t.onDispose(renderer,pair.dispose);
    }
    const old = pair.get(srgb);
    if (old?.version === t.version) return old.view;
    if (old) commands.destroy(old.texture); else memory.textures++;
    const image = t.image, {width,height} = image, size = [width,height];
    const fmt = srgb ? 'rgba8unorm-srgb' : 'rgba8unorm';
    const mipLevelCount = t.generateMipmaps ? 1+Math.floor(Math.log2(Math.max(width,height))) : 1;
    const texture = device.createTexture({ size,format:fmt,mipLevelCount,usage:T.COPY_DST|T.TEXTURE_BINDING|T.RENDER_ATTACHMENT });
    if (image.data) device.queue.writeTexture({texture},image.data,{bytesPerRow:width*4},size);
    else device.queue.copyExternalImageToTexture({source:image},{texture},size);
    const level = baseMipLevel => texture.createView({baseMipLevel,mipLevelCount:1});
    for (let i = 1; i < mipLevelCount; i++) fullscreenPass(encoder,'blit',level(i),group(mips,[level(i-1),linear]),fmt);
    const view = texture.createView(); pair.set(srgb,{texture,view,version:t.version}); return view;
  }
  const mapScratch = new Array(13), viewScratch = new Array(15);
  // Per-frame material texture & BindGroup cache: resolves mapsFor + 13 textureView calls
  // ONCE per unique Material per frame and shares the group(2) textures BindGroup across meshes!
  function materialViews(material,encoder) {
    let entry = matGroups.get(material);
    if (entry && entry.frame === renderFrameId) return entry;
    if (!entry) {
      entry = { frame: 0, env: null, views: new Array(15), textures: null, albedo: null, alpha: null, disp: null };
      entry.dispose = () => { matGroups.delete(material); material._cleanup.delete(entry.dispose); bundleEpoch++; };
      material.onDispose(renderer, entry.dispose);
      matGroups.set(material, entry);
    }
    const maps = mapsFor(material, mapScratch);
    for (let i = 0; i < 13; i++) viewScratch[i] = textureView(maps[i],i===0 || i===3,encoder);
    const cube = material.envMap?.isCubeTexture && !material.envMap.isDisposed ? programmable.targets.image(material.envMap) : env.cube;
    const background = material.transmission>0 && capture ? capture.view : env.lut;
    viewScratch[13] = cube; viewScratch[14] = background;
    let changed = !entry.textures || entry.env !== env || entry.shadow !== shadowView;
    if (!changed) for (let i = 0; i < 15; i++) if (viewScratch[i] !== entry.views[i]) { changed = true; break; }
    if (changed) {
      for (let i = 0; i < 15; i++) entry.views[i] = viewScratch[i];
      entry.env = env; entry.shadow = shadowView;
      entry.albedo = viewScratch[0]; entry.alpha = viewScratch[7]; entry.disp = viewScratch[12];
      entry.textures = group(textures,[viewScratch[1],viewScratch[2],viewScratch[3],viewScratch[4],viewScratch[5],viewScratch[6],
        viewScratch[8],viewScratch[9],viewScratch[10],viewScratch[11],shadowView,cube,pmremSampler,env.lut,linear,background]);
      bundleEpoch++;
    }
    entry.frame = renderFrameId;
    return entry;
  }
  let dirtySlotMin = Infinity, dirtySlotMax = 0;
  function prepare(mesh,encoder,settings,scene,camera) {
    let r = draws.get(mesh);
    const {geometry:source,material} = mesh;
    if (r && (r.source !== source || r.material !== material)) { r.dispose(); r = null; }
    if (!r) {
      const slot = freeSlots.length ? freeSlots.pop() : highWaterSlot++;
      ensureObjSlab(slot + 1);
      r = { source,material,slot,dynOffset:[slot * objStrideBytes],slabBuf:null,fresh:true,
        albedo:null,alpha:null,disp:null,morph:null,textures:null,
        pipeMainKey:-1,pipeMain:null,pipeShadowKey:-1,pipeShadow:null };
      const owner = mesh.isInstancedMesh ? mesh.sourceObject ?? mesh : null;
      r.dispose = () => {
        if (draws.get(mesh) !== r) return;
        owner?.removeEventListener('dispose',r.dispose);
        for (const name of ['bones','instances','commands']) if (r[name]) { commands.destroy(r[name]); memory.buffers--; }
        freeSlots.push(r.slot); bundleEpoch++;
        source._cleanup.delete(r.dispose); material._cleanup.delete(r.dispose); draws.delete(mesh);
      };
      draws.set(mesh,r);
      owner?.addEventListener('dispose',r.dispose);
      source.onDispose(renderer,r.dispose); material.onDispose(renderer,r.dispose);
    }
    const prevGeo = r.geo;
    r.geo = geometry(mesh.geometry);
    if (prevGeo && prevGeo !== r.geo) bundleEpoch++;
    const kindIdx = mesh.isSkinnedMesh ? 2 : mesh.isInstancedMesh || mesh.isBatchedMesh || mesh.gpuDraw ? 1 : 0;
    r.kindIdx = kindIdx;
    r.kind = kindIdx === 2 ? 'skin' : kindIdx === 1 ? 'instance' : 'mesh';
    objectData(mesh,objScratchF32,settings,scene,camera);
    if (taa) objScratchF32.set(taa.getPrevModel(mesh,mesh.matrixWorld.elements),OBJECT_FLOATS);
    const culled = mesh.gpuDraw || (mesh.isInstancedMesh && cullers.get(mesh.sourceObject ?? mesh)?.draw);
    if (r.culled?.indices !== culled?.indices || r.culled?.indirect !== culled?.indirect || r.culled?.count !== culled?.count) {
      r.bind = null; bundleEpoch++;
    }
    r.culled = culled;
    // fx[2].w holds fog depth. Instead encode base+1 in the compaction
    // selector (fx[3].z), keeping zero for non-compacted instancing.
    if (culled?.indices) objScratchF32[50] = 1+(culled.baseOffset ?? 0);
    if (mesh.gpuDraw) objScratchF32[51] = 5; // resident mat4 + linear RGBA
    const baseOff = r.slot * objStrideFloats;
    let objDirty = r.fresh || r.slabBuf !== objSlabBuf;
    if (objDirty) {
      objSlabU32.set(objScratchU32, baseOff);
      r.fresh = false;
    } else {
      const words = taa ? OBJECT_FLOATS+16 : OBJECT_FLOATS;
      for (let i = 0; i < words; i++) {
        const w = objScratchU32[i];
        if (objSlabU32[baseOff + i] !== w) {
          objSlabU32[baseOff + i] = w;
          objDirty = true;
        }
      }
    }
    if (objDirty) {
      if (r.slot < dirtySlotMin) dirtySlotMin = r.slot;
      if (r.slot + 1 > dirtySlotMax) dirtySlotMax = r.slot + 1;
    }
    function dynamic(name,src,usage) {
      if (!r[name] || r[name].size < src.byteLength) {
        if (r[name]) commands.destroy(r[name]); else memory.buffers++;
        r[name] = buffer(Math.max(src.byteLength, name==='bones' ? 64 : 16),usage); r.bind = null; bundleEpoch++;
      }
      upload(r[name],src);
    }
    if (kindIdx === 2) dynamic('bones',mesh.getPalette(),B.STORAGE);
    if (kindIdx === 1 && !mesh.gpuDraw) {
      const staticInst = mesh.isInstancedMesh && !mesh.indirect &&
        (mesh.instanceMatrix.version > 0 || mesh.instanceColor.version > 0);
      const src = instancesFor(mesh);
      const sameInst = staticInst && r.instances && r.instances.size >= src.byteLength &&
        r.instSrc === src && r.instMatVer === mesh.instanceMatrix.version &&
        r.instColVer === mesh.instanceColor.version && r.instCount === mesh.count;
      if (!sameInst) {
        dynamic('instances',src,B.STORAGE);
        r.instSrc = staticInst ? src : null; r.instMatVer = mesh.instanceMatrix.version;
        r.instColVer = mesh.instanceColor.version; r.instCount = mesh.count;
      }
    }
    if (mesh.indirect && indirectFirstInstance && (!culled || mesh.castShadow)) dynamic('commands',mesh.indirect.commands,B.INDIRECT);
    const mv = materialViews(material, encoder);
    r.textures = mv.textures;
    const morphView = r.geo.morph || env.lut;
    if (!r.bind || r.slabBuf !== objSlabBuf || r.albedo !== mv.albedo || r.alpha !== mv.alpha ||
        r.disp !== mv.disp || r.morph !== morphView) {
      r.slabBuf = objSlabBuf; r.albedo = mv.albedo; r.alpha = mv.alpha; r.disp = mv.disp; r.morph = morphView;
      r.bind = group(objects,[{buffer:objSlabBuf,offset:0,size:objByteSize},culled?.instances || r.instances || dummy,r.bones || dummy,sampler,mv.albedo,mv.alpha,mv.disp,morphView,culled?.indices ?? dummy]);
      bundleEpoch++;
    }
  }
  function fastScenePipeline(r,mesh,depth,alpha,aoFlag,target) {
    const colored = mesh.geometry.attributes.color ? 1 : 0;
    if (!target && !alpha) {
      const pKey = (depth ? 0 : variant << 6) | (r.kindIdx << 4) | (mesh.material.side << 2) | (colored << 1) | (aoFlag ? 1 : 0);
      if (depth) {
        if (r.pipeShadowKey !== pKey) {
          r.pipeShadowKey = pKey;
          r.pipeShadow = scenePipeline(r.kind,mesh.material.side,true,false,false,null,!!colored);
        }
        return r.pipeShadow;
      }
      if (r.pipeMainKey !== pKey) {
        r.pipeMainKey = pKey;
        r.pipeMain = scenePipeline(r.kind,mesh.material.side,false,false,aoFlag,null,!!colored);
      }
      return r.pipeMain;
    }
    return scenePipeline(r.kind,mesh.material.side,depth,alpha,aoFlag,target,!!colored);
  }
  function mainPass(pass,settings,{width,height}) {
    // WebGPU attachment coordinates start at the top; the public API uses GL's lower left.
    const v = renderRect(settings,width,height);
    pass.setViewport(v.x,height-v.y-v.w,v.z,v.w,0,1);
    const s = renderRect(settings,width,height,true);
    if (s) pass.setScissorRect(s.x,height-s.y-s.w,s.z,s.w);
    return pass;
  }
  let driven, motionGroup, motionBuffer;
  renderer.attachGpuDrivenScene = (gpuScene,meshes,opts) => {
    const binding = gpuScene._attach(renderer,meshes,opts);
    driven?.release(draws); driven = binding;
    return () => { if (driven === binding) { driven.release(draws); driven = null; } };
  };
  function render(scene,camera,settings = renderer) {
    if (renderer.isDisposed || renderer.isContextLost) return renderer.stats;
    renderFrameId++;
    updateEnvironment();
    const {pmrem = true,ssao = true,fxaa = defaultSamples === 1} = settings;
    if (!renderer._inFrame) renderer._startFrame();
    const f = frameFor(scene,camera,settings.shadowMap.enabled || settings.csm,pmrem ? env.data.maxMip : -1,settings,true,false,driven?.sources), {info} = f;
    prepareGroups(f,settings,scene,camera);
    const csm = settings.csm?._fit(f,camera);
    if (csm) f._castersReady = false;
    finishFrame(f,settings);
    const direct = !!renderer._requiresDirect(f,settings);
    selectFeatures(settings,direct,f,csm);
    const {width:canvasW,height:canvasH} = options.canvas;
    if (taa) {
      taa.ensureTargets(canvasW,canvasH);
      const buf = taa._beginScene(camera,f.data,projectionZeroToOne(camera,new Matrix4(),reverse));
      if (motionBuffer !== buf) { motionGroup = group(globals,[frameBuffer,buf]); motionBuffer = buf; }
    }
    if (!direct) resize(taa?.renderWidth ?? canvasW,taa?.renderHeight ?? canvasH,ssao,fxaa);
    const t = targets, enc = commands.encoder(), timing = direct ? null : timer?.begin();
    const target = direct ? programmable.targets.target(renderer.getRenderTarget()) : null;
    const surface = target ?? t;
    const hooks = settings._computeHooks, internal = settings === renderer ? null : renderer._computeHooks;
    const {clusteredLighting,hiz,lightingCompute,volumetricFog,worldSdf} = settings;
    let retryHiZ;
    const opaqueHooks = !!(hooks?.postOpaque?.size || internal?.postOpaque?.size || hiz || lightingCompute || volumetricFog);
    const keepDepth = taa || oit || driven || opaqueHooks || hooks?.postComposite?.size || internal?.postComposite?.size;
    const colorView = direct ? target.colors?.[0]?.view ?? target.view : t.hdr;
    const depthView = surface.depthView ?? surface.depth;
    function runHooks(stage,color = colorView) {
      const local = hooks?.[stage], extra = internal?.[stage];
      if (!local?.size && !extra?.size && !(stage === 'preOpaque' && (clusteredLighting || worldSdf || driven)) && !(stage === 'postOpaque' && opaqueHooks)) return;
      const {width,height,samples} = surface;
      const context = {device,encoder:enc,colorView:color,depthView,width,height,samples,camera,scene,
        frame:renderer.info.render.frame,frameData:f,reversedDepthBuffer:reverse};
      try {
        if (stage === 'preOpaque') {
          clusteredLighting?.dispatch(enc,camera);
          worldSdf?.dispatch(enc);
          retryHiZ = driven?.prepare(enc,camera,f,hiz);
        }
        if (stage === 'postOpaque') {
          const depth = reverse && depthView && (hiz || lightingCompute) ? forwardDepth(enc,depthView,surface) : depthView;
          if (hiz && hiz!==retryHiZ && depth) hiz.build(enc,depth,width,height,samples,camera);
          if (lightingCompute || volumetricFog) {
            const projection = projectionZeroToOne(camera,new Matrix4());
            taa?._jitterProjection(camera,projection);
            const viewProj = new Matrix4().multiplyMatrices(projection,camera.matrixWorldInverse).elements;
            const cameraPosition = f.data.subarray(32,35);
            const invViewProj = new Matrix4().fromArray(viewProj).invert().elements;
            if (lightingCompute && depth && color && lightingCompute.dispatch(enc,depth,color,width,height,samples,
              {viewProj,invViewProj,cameraPosition,projectionMatrix:projection.elements,near:camera.near,far:Math.min(camera.far,1e12),
                scenePbr:true,ssr:settings.ssrStrength!==0}) && !direct && settings.applyIndirectGi!==false) {
              lightingCompute.composite?.(enc,t,settings);
            }
            if (volumetricFog) volumetricFog.dispatch(enc,invViewProj,viewProj,cameraPosition);
          }
        }
        if (extra) for (const fn of extra) fn(context);
        if (local) for (const fn of local) fn(context);
      } catch (error) { commands.abandon(); throw error; }
    }
    const copy = f.hasTransmission && sceneCopy(surface);
    function captureOpaque() {
      const c = target?.colors?.[0];
      const src = !target ? {texture:t.hdrTexture} : !c ? {texture:ctx.getCurrentTexture()} : c.staging ? {texture:c.staging} :
        {texture:c.texture,mipLevel:target.level,origin:[0,0,target.face]};
      enc.copyTextureToTexture(src,{texture:copy.texture},[copy.width,copy.height]);
    }
    if (driven || f.all.length || f.updateShadows) upload(frameBuffer,f.data);
    if (!direct && ssao) {
      projZ01Mat ??= camera.projectionMatrix.clone();
      const p = projectionZeroToOne(camera,projZ01Mat,reverse).elements;
      projUniformScratch[0] = p[0]; projUniformScratch[1] = p[5]; projUniformScratch[2] = p[12]; projUniformScratch[3] = p[13];
      projUniformScratch[4] = p[10]; projUniformScratch[5] = p[11]; projUniformScratch[6] = p[14]; projUniformScratch[7] = p[15];
      upload(projectionBuffer,projUniformScratch);
    }
    const bloom = !direct && settings.bloom && settings.bloomStrength > 0;
    if (!direct) {
      postUniformScratch[0] = settings.bloomThreshold;
      postUniformScratch[1] = bloom ? settings.bloomStrength : 0;
      postUniformScratch[2] = settings.toneMappingExposure;
      postUniformScratch[3] = toneIndex(settings.toneMapping);
      postUniformScratch[4] = +ssao;
      upload(postBuffer,postUniformScratch);
    }
    runHooks('preOpaque');
    const extraCasters = f.updateShadows && f.offscreenCasters?.length ? f.offscreenCasters : null;
    if (f.all.length || extraCasters) {
      // Pre-reserve slab capacity upfront so objSlabBuf never reallocates mid-prepare.
      let neededNew = 0;
      for (let i = 0; i < f.all.length; i++) if (!draws.has(f.all[i])) neededNew++;
      if (extraCasters) for (let i = 0; i < extraCasters.length; i++) if (!draws.has(extraCasters[i])) neededNew++;
      if (neededNew > freeSlots.length) ensureObjSlab(highWaterSlot + (neededNew - freeSlots.length));
      dirtySlotMin = Infinity; dirtySlotMax = 0;
      for (let i = 0; i < f.all.length; i++) prepare(f.all[i],enc,settings,scene,camera);
      if (extraCasters) for (let i = 0; i < extraCasters.length; i++) prepare(extraCasters[i],enc,settings,scene,camera);
      if (dirtySlotMax > dirtySlotMin) {
        renderer.writeBuffer(
          objSlabBuf,
          objSlabF32.subarray(dirtySlotMin * objStrideFloats, dirtySlotMax * objStrideFloats),
          dirtySlotMin * objStrideBytes
        );
      }
    }
    function emitDraws(encPass,list,depth,alpha,target,recordStats) {
      let lastPipe = null, lastGeo = null, lastTex = null, shadowDraws = 0, indirectDraws = 0;
      const aoFlag = ssao && !depth && !target;
      if (!depth && forwardGroup) encPass.setBindGroup(3,forwardGroup);
      for (let idx = 0; idx < list.length; idx++) {
        const mesh = list[idx];
        const r = draws.get(mesh);
        const pipe = fastScenePipeline(r,mesh,depth,alpha,aoFlag,target);
        if (pipe !== lastPipe) { encPass.setPipeline(pipe); lastPipe = pipe; }
        encPass.setBindGroup(1,r.bind,r.dynOffset);
        if (!depth && r.textures !== lastTex) { encPass.setBindGroup(2,r.textures); lastTex = r.textures; }
        if (r.geo !== lastGeo) {
          encPass.setVertexBuffer(0,r.geo.vertex);
          encPass.setIndexBuffer(r.geo.index,'uint32');
          lastGeo = r.geo;
        }
        if (mesh.isBatchedMesh) {
          for (const range of mesh.batchRanges) {
            encPass.drawIndexed(range.count,range.instanceCount,range.start,0,range.firstInstance);
            if (depth) shadowDraws++;
          }
        } else if (!depth && r.culled) {
          for (let i=0;i<r.culled.count;i++) encPass.drawIndexedIndirect(r.culled.indirect,(r.culled.indirectOffset ?? 0)+20*i);
          indirectDraws += r.culled.count;
        } else if (mesh.indirect) {
          const cmd = mesh.indirect.commands;
          // The optional feature only restricts *indirect* firstInstance. The
          // CPU packet is already available, so preserve all five words directly.
          const view = !indirectFirstInstance && new DataView(cmd.buffer,cmd.byteOffset,cmd.byteLength);
          for (let i = 0; i < cmd.byteLength; i += 20) {
            if (view) encPass.drawIndexed(view.getUint32(i,true),view.getUint32(i+4,true),view.getUint32(i+8,true),
              view.getInt32(i+12,true),view.getUint32(i+16,true));
            else encPass.drawIndexedIndirect(r.commands,i);
            if (depth) shadowDraws++; else if (!view) indirectDraws++;
          }
        } else {
          encPass.drawIndexed(mesh.range?.count ?? r.geo.count,mesh.count ?? 1,mesh.range?.start ?? 0);
          if (depth) shadowDraws++;
        }
        if (recordStats && !depth) afterFixed(mesh,settings,scene,camera);
      }
      if (recordStats) { info.shadowDraws += shadowDraws; info.indirectDraws += indirectDraws; }
      return { shadowDraws, indirectDraws };
    }
    function runBundled(pass,list,depth,bind0,cache,setCache) {
      const len = list.length;
      if (!canBundle || len < 4) return false;
      const aoFlag = ssao && !depth;
      const bundleKey = depth ? (bind0===frameGroup ? 100 : 101) : (aoFlag ? 10 + sampleCount : sampleCount);
      let canUse = true, hasAfter = false;
      let hit = !!(cache && cache.epoch === bundleEpoch && cache.key === bundleKey && cache.bind0 === bind0 && cache.len === len);
      for (let i = 0; i < len; i++) {
        const m = list[i];
        // Direct fallbacks bake changing packet contents into a bundle.
        if (m.isBatchedMesh || (m.indirect && !indirectFirstInstance)) { canUse = false; break; }
        const o = m.sourceObject ?? m;
        if (!depth && o.onAfterRender && o.onAfterRender !== defaultAfterRender) hasAfter = true;
        if (hit) {
          const r = draws.get(m);
          const pipe = fastScenePipeline(r,m,depth,false,aoFlag,null);
          const indLen = m.indirect ? m.indirect.commands.byteLength : -1;
          if (cache.meshes[i] !== m || cache.pipes[i] !== pipe || cache.slots[i] !== r.slot ||
              cache.counts[i] !== (m.count ?? 1) || cache.starts[i] !== (m.range?.start ?? 0) ||
              cache.rcounts[i] !== (m.range?.count ?? r.geo.count) || cache.indLens[i] !== indLen) {
            hit = false;
          }
        }
      }
      if (!canUse) return false;
      if (hit) {
        pass.executeBundles([cache.bundle]);
        info.shadowDraws += cache.shadowDraws;
        info.indirectDraws += cache.indirectDraws;
        if (hasAfter) for (let i = 0; i < len; i++) afterFixed(list[i],settings,scene,camera);
        return true;
      }
      const colorFormats = depth ? [] : t.colors.map(c=>c.format);
      const bundleEnc = device.createRenderBundleEncoder({
        colorFormats,
        depthStencilFormat: depth ? 'depth32float' : sceneDepth,
        sampleCount: depth ? 1 : sampleCount,
      });
      bundleEnc.setBindGroup(0, bind0);
      const { shadowDraws, indirectDraws } = emitDraws(bundleEnc,list,depth,false,null,false);
      const bundle = bundleEnc.finish();
      const meshes = new Array(len), pipes = new Array(len), slots = new Int32Array(len);
      const counts = new Int32Array(len), starts = new Int32Array(len), rcounts = new Int32Array(len), indLens = new Int32Array(len);
      for (let i = 0; i < len; i++) {
        const m = list[i], r = draws.get(m);
        meshes[i] = m;
        pipes[i] = fastScenePipeline(r,m,depth,false,aoFlag,null);
        slots[i] = r.slot;
        counts[i] = m.count ?? 1;
        starts[i] = m.range?.start ?? 0;
        rcounts[i] = m.range?.count ?? r.geo.count;
        indLens[i] = m.indirect ? m.indirect.commands.byteLength : -1;
      }
      setCache({ epoch: bundleEpoch, key: bundleKey, bind0, len, bundle, shadowDraws, indirectDraws, meshes, pipes, slots, counts, starts, rcounts, indLens });
      pass.executeBundles([bundle]);
      info.shadowDraws += shadowDraws;
      info.indirectDraws += indirectDraws;
      if (hasAfter) for (let i = 0; i < len; i++) afterFixed(list[i],settings,scene,camera);
      return true;
    }
    function draw(pass,list,depth,alpha,target,faceIndex = -1,bind0 = taa ? motionGroup : frameGroup) {
      if (list.length) {
        if (!target && !alpha && runBundled(pass,list,depth,bind0,depth ? shadowBundles[faceIndex] : opaqueBundle, c => {
          if (depth) shadowBundles[faceIndex] = c; else opaqueBundle = c;
        })) {
          return;
        }
        if (!depth) pass.setBindGroup(0,bind0);
        emitDraws(pass,list,depth,alpha,target,true);
      }
    }
    if (f.updateShadows) {
      const bindings = f.faces.map(shadowGroup);
      const pass = enc.beginRenderPass({label:'Shadow atlas',timestampWrites:timing?.start,colorAttachments:[],depthStencilAttachment:{
        view:shadowView,depthLoadOp:'clear',depthClearValue:1,depthStoreOp:'store'}});
      for (const {index,x,y,size} of f.faces) {
        pass.setViewport(x,y,size,size,0,1); pass.setBindGroup(0,bindings[index]); draw(pass,f.casters,true,false,null,index,bindings[index]);
      }
      pass.end();
    }
    if (target) target.flipWinding = camera.flipWinding;
    function scenePass(resume,final,label) {
      const clear = !resume && settings.autoClear;
      if (direct) return mainPass(programmable.targets.begin(enc,target,clear,clear,clear,f.background),settings,target);
      const loadOp = clear ? 'clear' : 'load';
      const color = (view,ms,clearValue) => ({view:ms || view,resolveTarget:ms && (final || copy || opaqueHooks || retryHiZ) ? view : undefined,
        loadOp,clearValue,storeOp:ms && final && !lightingCompute && settings.autoClear ? 'discard' : 'store'});
      const colorAttachments = [color(t.hdr,t.msaa,renderer._rgba(f.background))];
      if (ssao) colorAttachments.push(color(t.ambient,t.ambientMS,[0,0,0,0]));
      if (taa) colorAttachments.push(color(taa.velocityView,null,[0,0,0,0]));
      return mainPass(enc.beginRenderPass({ label:label ?? (resume ? 'Transparent | back to front' : 'Opaque | HDR'),colorAttachments,
        timestampWrites:!f.updateShadows && !resume ? timing?.start : undefined,
        depthStencilAttachment:{view:t.depth,depthLoadOp:loadOp,depthClearValue:renderer._clear.depth,
          depthStoreOp:final && !ssao && !keepDepth && settings.autoClear ? 'discard' : 'store'} }),settings,t);
    }
    const split = copy || ((!direct || opaqueHooks || retryHiZ) && info.transparency);
    const weighted = oit && f.transparent.length;
    let pass = scenePass(false,!split && !retryHiZ);
    try {
      if (f.backdrop) programmable.draw(pass,surface,backgroundFrame(f,camera),settings,scene,camera);
      draw(pass,f.opaque,false,false,target);
      if (f.opaquePrograms) programmable.draw(pass,surface,f.opaquePrograms,settings,scene,camera);
      if (retryHiZ && depthView) {
        pass.end(); pass = null;
        const depth = reverse ? forwardDepth(enc,depthView,surface) : depthView;
        retryHiZ.build(enc,depth,surface.width,surface.height,surface.samples,camera);
        const retry = driven.retry(enc,camera);
        if (retry) {
          pass = scenePass(true,!split,'Opaque | Hi-Z retry');
          draw(pass,retry,false,false,target); info.drawCalls += retry.length;
        }
      }
      if (split) {
        pass?.end(); pass = null;
        runHooks('postOpaque');
        if (copy) captureOpaque();
        if (copy || !weighted) pass = scenePass(true,true);
        if (copy) draw(pass,f.transmission,false,false,target);
      }
      if (weighted) {
        pass?.end(); pass = null;
        oit.ensureTargets(t.width,t.height);
        pass = mainPass(oit.beginTransparentPass(enc,depthView,reverse),settings,t);
        draw(pass,f.transparent,false,true,target);
        pass.end(); pass = null;
        oit.composite(enc,t.hdr);
      } else if (f.transparent.length) draw(pass,f.transparent,false,true,target);
      if (f.transparentPrograms) programmable.draw(pass ??= scenePass(true,true),surface,f.transparentPrograms,settings,scene,camera);
    } finally { pass?.end(); }
    if (!split) runHooks('postOpaque');
    if (direct) {
      programmable.targets.finish(enc,target); runHooks('postComposite'); commands.submit(enc);
      return renderer._record(Object.assign(info,{pmrem,ssao:false,fxaa:false,
        gpuMs:programmable.profiler.ms ?? null,gpuPasses:programmable.profiler.passes,gpuTimingSupported:!!timer || programmable.profiler.supported}));
    }
    if (ssao) {
      fullscreenPass(enc,'occlusion',t.raw,t.ao,'rg16float');
      fullscreenPass(enc,'aoHorizontal',t.temp,t.aoH,'rg16float');
      fullscreenPass(enc,'aoVertical',t.raw,t.aoV,'rg16float');
    }
    const src = taa ? taa.resolve(enc,t.hdr,t.depth,{reversedDepth:reverse}).view : t.hdr;
    const resolved = t.output(src);
    let composite = resolved.plain, entry = 'composite';
    if (bloom) {
      const compute = enc.beginComputePass && computeBloom(settings);
      const {streak = false,mode = 2,cutoff = settings.bloomThreshold} = settings.computeBloom ?? {};
      if (compute && compute.dispatch(enc,src,canvasW,canvasH,{mode,cutoff,streak})) {
        composite = resolved.computed(compute,streak);
        if (streak) entry = 'compositeStreak';
      } else {
        const blur = resolved.ensureBloom();
        fullscreenPass(enc,'bright',blur.ping,blur.bright);
        fullscreenPass(enc,'horizontal',blur.pong,blur.horizontal);
        fullscreenPass(enc,'vertical',blur.ping,blur.vertical);
        composite = blur.composite;
      }
      info.bloom = true;
    }
    const output = ctx.getCurrentTexture().createView();
    fullscreenPass(enc,entry,t.display || output,composite,
      fxaa ? 'rgba8unorm' : format,fxaa ? undefined : timing?.end);
    if (fxaa) fullscreenPass(enc,'fxaa',output,t.present,format,timing?.end);
    runHooks('postComposite',output);
    timing?.resolve(enc); commands.submit(enc); timing?.read();
    return renderer._record(Object.assign(info,{pmrem,ssao,fxaa,gpuMs:timer?.median.ms ?? null,gpuTimingSupported:!!timer}));
  }
  function dispose() {
    if (renderer.isDisposed) return;
    RendererSettings.prototype.dispose.call(renderer);
    device.removeEventListener('uncapturederror',onError);
    for (const binding of cullers.values()) binding.detach();
    for (const cache of [draws,images,geometries,matGroups]) for (const item of cache.values()) item.dispose();
    pipelines.clear(); depthConversions.clear(); renderer._releaseTargets(); programmable.dispose();
    timer?.dispose(); env.dispose(); shadow.destroy();
    forward?.dispose(); variants.clear(); driven = motionGroup = motionBuffer = forwardGroup = taa = oit = null;
    for (const entry of faceGroups) entry.selector.destroy();
    frameBuffer.destroy(); postBuffer.destroy(); projectionBuffer.destroy(); dummy.destroy();
    objSlabBuf?.destroy(); objSlabBuf = null; memory.buffers--;
    opaqueBundle = null; shadowBundles.length = 0;
    ctx.unconfigure(); device.destroy();
  }
  renderer.pendingPipelines = () => [...warming.keys(),...programmable.pendingPipelines()];
  renderer.compileAsync = async (scene,camera,settings = renderer) => {
    if (renderer.isDisposed || renderer.isContextLost || !scene || !camera) return new Set();
    const f = frameFor(scene,camera,settings.shadowMap.enabled,-1,settings,true,false,driven?.sources);
    const direct = !!renderer._requiresDirect(f,settings), rt = renderer.getRenderTarget();
    selectFeatures(settings,direct,f,settings.csm?._fit(f,camera));
    const target = direct ? {...(rt ? programmable.targets.target(rt) : {format,depthFormat:reverse ? 'depth32float' : 'depth24plus-stencil8',samples:1}),
      flipWinding:camera.flipWinding} : null;
    const jobs = new Set();
    function warm(mesh,material,shadowOnly = false) {
      const kind = mesh.isSkinnedMesh ? 'skin' : mesh.isInstancedMesh || mesh.isBatchedMesh ? 'instance' : 'mesh';
      const colored = !!mesh.geometry.attributes.color;
      if (!shadowOnly) jobs.add(scenePipeline(kind,material.side,false,!!material.transparent,!direct && settings.ssao,target,colored,true));
      if (f.faces.length && mesh.castShadow) jobs.add(scenePipeline(kind,material.side,true,false,false,null,colored,true));
    }
    for (const mesh of f.all) warm(mesh,mesh.material);
    for (const {object,material} of f.groupedDraws) warm(object,material);
    for (const mesh of f.offscreenCasters) warm(mesh,mesh.material,true);
    const surface = target ?? hdrLayout(settings.ssao);
    jobs.add(programmable.precompileAsync(surface,f,settings,scene,camera));
    if (f.backdrop) jobs.add(programmable.precompileAsync(surface,backgroundFrame(f,camera),settings,scene,camera));
    if (!direct) {
      if (settings.ssao) for (const name of ['occlusion','aoHorizontal','aoVertical']) jobs.add(screenPipeline(name,'rg16float',true));
      const compute = computeBloom(settings);
      if (!compute && settings.bloom && settings.bloomStrength > 0) for (const name of ['bright','horizontal','vertical']) jobs.add(screenPipeline(name,HDR,true));
      jobs.add(screenPipeline(compute && settings.computeBloom.streak ? 'compositeStreak' : 'composite',settings.fxaa ? 'rgba8unorm' : format,true));
      if (settings.fxaa) jobs.add(screenPipeline('fxaa',format,true));
    }
    await Promise.all(jobs);
    return new Set();
  };
  return Object.assign(renderer,{backend:'webgpu',device,gpu,sampleCount:defaultSamples,render,dispose});
}
