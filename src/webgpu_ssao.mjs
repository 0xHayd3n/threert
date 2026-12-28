// The only difference between 1x and 4x is the resource type. The last load
// argument selects mip 0 for 1x, sample 0 for MSAA (no depth resolve required).
export function ssaoShader(samples, halfRes = true) {
  return /* wgsl */ `
struct Projection { xy: vec4f, z: vec4f }
@group(0) @binding(0) var sceneDepth: ${samples > 1 ? 'texture_depth_multisampled_2d' : 'texture_depth_2d'};
@group(0) @binding(1) var<uniform> proj: Projection;
fn viewDepthFromZ(z: f32) -> f32 {
  return min(60000.0,(proj.z.z-z*proj.z.w)/(proj.z.x-z*proj.z.y));
}
fn viewDepth(pixel: vec2i, size: vec2i) -> f32 {
  let z = textureLoad(sceneDepth,clamp(pixel,vec2i(0),size-1),0);
  return viewDepthFromZ(z);
}
fn viewPositionWithDepth(pixel: vec2i, size: vec2i, depth: f32) -> vec3f {
  let uv = (vec2f(pixel)+0.5)/vec2f(size);
  let ndc = uv*vec2f(2,-2)+vec2f(-1,1);
  let w = proj.z.w-depth*proj.z.y;
  return vec3f((ndc*w-proj.xy.zw)/proj.xy.xy,-depth);
}
fn viewPosition(pixel: vec2i, size: vec2i) -> vec3f {
  return viewPositionWithDepth(pixel,size,viewDepth(pixel,size));
}
fn gradient(center: vec3f, pixel: vec2i, dir: vec2i, size: vec2i) -> vec3f {
  let a = viewPosition(pixel+dir,size)-center;
  let b = center-viewPosition(pixel-dir,size);
  return select(a,b,abs(b.z)<abs(a.z));
}
@fragment fn occlusion(@builtin(position) pos: vec4f) -> @location(0) vec2f {
  let size = vec2i(textureDimensions(sceneDepth));
  let pixel = clamp(vec2i(pos.xy)${halfRes ? ' * 2' : ''},vec2i(0),size-1);
  let rawZ = textureLoad(sceneDepth,pixel,0);
  if (rawZ >= 0.99995) { return vec2f(1.0, 60000.0); }
  let centerDepth = viewDepthFromZ(rawZ);
  let p = viewPositionWithDepth(pixel,size,centerDepth);
  let stepPx = ${halfRes ? 2 : 1};
  let dx = gradient(p,pixel,vec2i(stepPx,0),size);
  let dy = gradient(p,pixel,vec2i(0,-stepPx),size);
  let rawN = cross(dx,dy);
  let nLen = length(rawN);
  let n = select(vec3f(0,0,1),rawN/nLen,nLen>1e-6);
  let tangent = normalize(cross(select(vec3f(0,1,0),vec3f(1,0,0),abs(n.y)>0.95),n));
  let basis = mat3x3f(tangent,cross(n,tangent),n);
  let seed = 6.283185*fract(52.982*fract(dot(pos.xy,vec2f(0.06711056,0.00583715))));
  let radius = clamp(-p.z*0.035,0.15,1.25);
  var blocked = 0.0;
  for (var i=0; i<8; i++) {
    let angle = seed+f32(i)*2.399963;
    let z = (f32((i*5)%8)+0.5)*0.125;
    let dir = vec3f(vec2f(cos(angle),sin(angle))*sqrt(1.0-z*z),z);
    let q = p+basis*dir*radius*(0.15+0.85*pow((f32(i)+1.0)*0.125,2.0));
    let ndc = (proj.xy.xy*q.xy+proj.xy.zw)/(proj.z.w+q.z*proj.z.y);
    if (any(abs(ndc)>vec2f(1))) { continue; }
    let uv = ndc*vec2f(0.5,-0.5)+0.5;
    let depth = viewDepth(vec2i(uv*vec2f(size)),size);
    let range = 1.0-smoothstep(0.4*radius,radius,abs(depth+p.z));
    blocked += select(0.0,range,depth < -q.z-radius*0.022);
  }
  return vec2f(1.0-0.9*blocked/8.0,centerDepth);
}`;
}

// Keep linear depth with the AO factor, so the two bilateral passes never need MSAA reads.
export const bilateralShader = /* wgsl */ `
fn bilateral(pixel: vec2i, dir: vec2i) -> vec2f {
  let center = textureLoad(src,pixel,0).rg;
  if (center.y >= 59000.0) { return center; }
  let last = vec2i(textureDimensions(src))-1;
  var ao = 0.0; var total = 0.0;
  let sigma = max(0.005,0.009*center.y);
  for (var i=-2; i<=2; i++) {
    let s = textureLoad(src,clamp(pixel+i*dir,vec2i(0),last),0).rg;
    let d = (s.y-center.y)/sigma;
    let weight = exp(-0.5*(f32(i*i)+d*d));
    ao += weight*s.x; total += weight;
  }
  return vec2f(ao/total,center.y);
}
@fragment fn aoHorizontal(i: Pixel) -> @location(0) vec2f { return bilateral(vec2i(i.pos.xy),vec2i(1,0)); }
@fragment fn aoVertical(i: Pixel) -> @location(0) vec2f { return bilateral(vec2i(i.pos.xy),vec2i(0,1)); }
`;
