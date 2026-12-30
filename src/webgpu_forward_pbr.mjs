// Shared by the opt-in CSM and clustered systems, not the core entry. Group 3
// adds four fragment storage buffers and one sampler, no sampled textures.
export function forwardBindings(device, layout, group, buffer) {
  const visibility = GPUShaderStage.FRAGMENT;
  const uniform = {visibility,buffer:{type:'uniform'}};
  const storage = {visibility,buffer:{type:'read-only-storage'}};
  const bindings = layout([uniform,{visibility,sampler:{type:'comparison'}},uniform,storage,storage,storage,storage]);
  const dummy = [], sizes = [320,0,160,32,112,16,4];
  let previous, bind;
  return {
    layout:bindings,
    bind(csm,cluster) {
      // dispatch() skips an empty list; never reuse the last non-empty grid.
      if (!cluster?.lightCount && !cluster?.decalCount) cluster = null;
      const resources = [csm?.uniformBuffer,csm?.sampler,cluster?.uniformBuf,cluster?.lightBuf,
        cluster?.decalBuf,cluster?.gridBuf,cluster?.indexBuf];
      for (let i=0;i<resources.length;i++) resources[i] ??= (dummy[i] ??= i===1
        ? device.createSampler({compare:'less-equal'})
        : buffer(sizes[i],i<3 ? GPUBufferUsage.UNIFORM : GPUBufferUsage.STORAGE));
      if (!previous || resources.some((value,i) => value!==previous[i])) {
        previous = resources;
        bind = group(bindings,resources);
      }
      return bind;
    },
    dispose() { for (const item of dummy) item?.destroy?.(); }
  };
}

// The cluster loop creates a light in the built-in Light representation. Its
// pre-attenuated radiance goes through exactly the same BRDF as the sun.
export function forwardShader(csm) {
  return {
    declarations: /* wgsl */ `
${csm?._shadowWGSL ?? 'struct CsmUniforms { lightVP: array<mat4x4f,4>, splits:vec4f, texelSizes:vec4f, params:vec4f, pcssParams:vec4f }'}
struct ClusterUniforms { view:mat4x4f, invProj:mat4x4f, zParams:vec4f, counts:vec4u }
struct ClusterLight { posRadius:vec4f, colorSpot:vec4f }
struct ClusterDecal { invMat:mat4x4f, bounds:vec4f, tintHeat:vec4f, params:vec4f }
@group(3) @binding(0) var<uniform> csmUniforms: CsmUniforms;
@group(3) @binding(1) var csmSampler: sampler_comparison;
@group(3) @binding(2) var<uniform> clusterUniforms: ClusterUniforms;
@group(3) @binding(3) var<storage,read> clusterLights: array<ClusterLight>;
@group(3) @binding(4) var<storage,read> clusterDecals: array<ClusterDecal>;
@group(3) @binding(5) var<storage,read> clusterGrid: array<vec4u>;
@group(3) @binding(6) var<storage,read> clusterIndices: array<u32>;
fn clusterCell(p:vec3f, depth:f32) -> vec4u {
  let counts = clusterUniforms.counts;
  if ((counts.x | counts.y)==0u) { return vec4u(0); }
  let clip = frame.vp*vec4f(p,1.);
  let uv = saturate(clip.xy/clip.w*vec2f(.5,-.5)+.5);
  let xy = min(vec2u(uv*vec2f(counts.zw)),counts.zw-1u);
  let z = clusterUniforms.zParams;
  let slice = min(23u,u32(log(max(depth/z.x,1.))*z.z*24.));
  let cid = xy.x+counts.z*(xy.y+counts.w*slice);
  return clusterGrid[cid];
}
fn forwardLight(j:u32, cell:vec4u, p:vec3f) -> Light {
  let directCount = u32(frame.skyCount.w);
  if (j<directCount) { return frame.lights[j]; }
  let source = clusterLights[clusterIndices[cell.x+(j-directCount)]];
  let delta = source.posRadius.xyz-p;
  let d2 = max(dot(delta,delta),1e-6);
  let dir = delta*inverseSqrt(d2);
  let u2 = saturate(d2/(source.posRadius.w*source.posRadius.w));
  let cone = mix(1.,smoothstep(.18,.84,dir.z),saturate(-source.colorSpot.w));
  let attenuation = (1.-u2)*(1.-u2)*cone/(1.+3.5*u2);
  var light:Light;
  light.posKind = vec4f(dir,-1.);
  light.rgbRange = vec4f(source.colorSpot.rgb*attenuation,0.);
  return light;
}`,
    surface: /* wgsl */ `
  let viewDepth = -(frame.view*vec4f(i.world,1.)).z;
  let cell = clusterCell(i.world,viewDepth);
  for (var k=0u;k<cell.w;k++) {
    let D = clusterDecals[clusterIndices[cell.z+k]];
    let local = (D.invMat*vec4f(i.world,1.)).xyz;
    if (any(abs(local)>vec3f(1.))) { continue; }
    let r = length(local.xy)*(1.+.06*sin(5.*atan2(local.y,local.x)+D.params.w*6.283));
    let core = 1.-smoothstep(.06,.36,r);
    let ring = smoothstep(.2,.42,r)*(1.-smoothstep(.42,.72,r));
    let opacity = D.params.x*(1.-smoothstep(.55,1.,abs(local.z)));
    let mask = saturate(opacity*(pow(saturate(1.-r*r),2.1)+select(0.,ring*.4,D.params.z>.5)));
    base = vec4f(mix(base.rgb,D.tintHeat.rgb*(1.-core*.68),mask),base.a);
    rough = clamp(rough+D.params.y*mask,.065,1.);
    let ember = select(vec3f(1.35,.34,.04),vec3f(.28,.72,1.65),D.params.z>1.5);
    emissive += ember*(core*.6+ring*.45)*D.tintHeat.w*D.tintHeat.w*opacity;
  }`,
    count:'+cell.y', light:'forwardLight(j,cell,i.world)',
    visibility:csm && /* wgsl */ `var lit = 1.;
    if (csmUniforms.params.x > .5 && kind==0. && light.params.z>0. && frame.eyeShadow.w*obj.effects.z>.5) {
      lit = sampleCsmShadow(i.world,geomN,viewDepth,i.clip.xy,csmUniforms,shadowTex,csmSampler);
    }`
  };
}
