import { engine, bloodEngine } from './engine_abi.mjs';
import { CubeCamera, WebGLCubeRenderTarget, CubeReflectionMapping } from './scene.impl.mjs';
import { DataUtils } from './three_core_utils.mjs';

// Importance-sampled GGX, with a Hammersley sequence shared by all pixels in a mip/row.
function halfVectors(roughness) {
  const samples = [];
  for (let i = 0; i < 64; i++) {
    let v = 0;
    for (let j = i, w = .5; j; j >>= 1, w *= .5) v += (j & 1)*w;
    const phi = Math.PI*2*i/64, z = Math.sqrt((1-v)/(1+(roughness**4-1)*v)), r = Math.sqrt(1-z*z);
    samples.push([r*Math.cos(phi), r*Math.sin(phi), z]);
  }
  return samples;
}
const byte = x => Math.round(Math.min(1,Math.max(0,x))*255);
function integrateBRDF(size) {
  const pixels = new Uint8Array(size*size*4);
  for (let y = 0; y < size; y++) {
    const roughness = (y+.5)/size, samples = halfVectors(roughness), k = roughness**2/2;
    const smith = n => n/(n*(1-k)+k);
    for (let x = 0; x < size; x++) {
      const nv = (x+.5)/size, vx = Math.sqrt(1-nv*nv);
      let scale = 0, bias = 0;
      for (const [hx,,nh] of samples) {
        const vh = Math.max(vx*hx+nv*nh,0), nl = 2*vh*nh-nv;
        if (nl <= 0) continue;
        const vis = smith(nv)*smith(nl)*vh/(nh*nv), f = (1-vh)**5;
        scale += (1-f)*vis; bias += f*vis;
      }
      pixels.set([byte(scale/samples.length),byte(bias/samples.length),0,255],(y*size+x)*4);
    }
  }
  return pixels;
}
function filterFace(size, face, samples, sample) {
  const pixels = new Uint8Array(size*size*4);
  for (let j = 0; j < size; j++) for (let i = 0; i < size; i++) {
    const u = (2*i+1)/size-1, v = (2*j+1)/size-1;
    const [nx,ny,nz] = [[1,-v,-u],[-1,-v,u],[u,1,v],[u,-1,-v],[u,-v,1],[-u,-v,-1]][face]
      .map(n => n/Math.sqrt(1+u*u+v*v));
    const len = Math.hypot(nx,nz), tx = len ? nz/len : 1, tz = len ? -nx/len : 0;
    let red = 0, green = 0, blue = 0, sum = 0;
    for (const [hx,hy,hz] of samples) {
      // View is the normal. Transform reflected light from tangent to cube space.
      const nl = 2*hz*hz-1;
      if (nl <= 0) continue;
      const a = 2*hz*hx, b = 2*hz*hy;
      const x = nx*nl+tx*a+ny*tz*b, y = ny*nl+len*b, z = nz*nl+tz*a-ny*tx*b;
      if (sample) {
        const rgb = sample(x,y,z);
        red += nl*rgb[0]; green += nl*rgb[1]; blue += nl*rgb[2]; sum += nl; continue;
      }
      const band = Math.exp(-Math.abs(y)*18), sun = Math.max(0,-.442*x+.608*y-.663*z)**80;
      const sky = Math.max(0,y);
      red += nl*(.075+.12*sky+.50*band+sun);
      green += nl*(.09+.22*sky+.70*band+sun);
      blue += nl*(.16+.35*sky+.84*band+.94*sun); sum += nl;
    }
    pixels.set([byte(red/sum),byte(green/sum),byte(blue/sum),255],4*(j*size+i));
  }
  return pixels;
}
function proceduralLevels(base) {
  const levels = [], maxMip = Math.floor(Math.log2(base));
  for (let m = 0; m <= maxMip; m++) {
    const size = base >> m, samples = m ? halfVectors(m/maxMip) : [[0,0,1]];
    levels.push({ size, faces:Array.from({length:6},(_,i) => filterFace(size,i,samples)) });
  }
  return levels;
}
function bloodLevels(bw, base) {
  if (!bw?.blood_gen_pmrem_face) return null;
  const maxBytes = base * base * 4;
  const alloc = Math.ceil(maxBytes / 16) * 16 || 16;
  const ptr = bw.blood_alloc(alloc, 16) >>> 0;
  if (!ptr) return null;
  try {
    const levels = [], maxMip = Math.floor(Math.log2(base));
    for (let m = 0; m <= maxMip; m++) {
      const size = base >> m, bytes = size * size * 4, rough = m / (maxMip || 1), isMip0 = m === 0 ? 1 : 0;
      const faces = [];
      for (let i = 0; i < 6; i++) {
        if (bw.blood_gen_pmrem_face(size, i, rough, isMip0, ptr, bytes) !== bytes) return null;
        faces.push(new Uint8Array(bw.memory.buffer, ptr, bytes).slice());
      }
      levels.push({ size, faces });
    }
    return levels;
  } finally {
    bw.blood_free(ptr, alloc);
  }
}
function bloodLut(bw, size) {
  if (!bw?.blood_gen_brdf_lut) return null;
  const bytes = size * size * 4;
  const alloc = Math.ceil(bytes / 16) * 16 || 16;
  const ptr = bw.blood_alloc(alloc, 16) >>> 0;
  if (!ptr) return null;
  try {
    if (bw.blood_gen_brdf_lut(size, ptr, bytes) !== bytes) return null;
    return new Uint8Array(bw.memory.buffer, ptr, bytes).slice();
  } finally {
    bw.blood_free(ptr, alloc);
  }
}
function wasmLevels(w, base) {
  if (!w?.rattle_pmrem_face_ptr || !w.rattle_pmrem_mip_size) return null;
  const count = w.rattle_gen_pmrem_ibl?.(base);
  if (!count || count > 1+Math.floor(Math.log2(base))) return null;
  const levels = [];
  for (let m = 0; m < count; m++) {
    const size = w.rattle_pmrem_mip_size(m), faces = [], bytes = size*size*4;
    if (size !== (base >> m)) return null;
    for (let i = 0; i < 6; i++) {
      const ptr = w.rattle_pmrem_face_ptr(m,i);
      if (!ptr || (w.rattle_pmrem_face_byte_len?.(m,i) ?? bytes) !== bytes) return null;
      faces.push(new Uint8Array(w.memory.buffer,ptr,bytes).slice());
    }
    levels.push({ size, faces });
  }
  return levels;
}
function wasmLut(w,size) {
  const bytes = size*size*4;
  if (!w?.rattle_brdf_lut_ptr || w.rattle_gen_brdf_lut?.(size) !== bytes || (w.rattle_brdf_lut_byte_len?.() ?? bytes) !== bytes) return null;
  const ptr = w.rattle_brdf_lut_ptr();
  return ptr ? new Uint8Array(w.memory.buffer,ptr,bytes).slice() : null;
}
// Without a renderer the same GGX integrator can sample raw panorama pixels.
function panoramaSampler(texture) {
  const {width,height,data} = texture.image ?? {};
  if (!data || !width || !height) return null;
  const channels = data.length/(width*height), rgb = [0,0,0];
  const read = data instanceof Uint16Array ? DataUtils.fromHalfFloat : data instanceof Float32Array ? v => v : v => v/255;
  return (x,y,z) => {
    const u = Math.floor(width*(.5+Math.atan2(z,x)/(2*Math.PI)))%width;
    const v = .5+(texture.flipY ? -1 : 1)*Math.asin(Math.max(-1,Math.min(1,y)))/Math.PI;
    const offset = (Math.min(height-1,Math.floor(v*height))*width+u)*channels;
    for (let i=0;i<3;i++) rgb[i] = read(data[offset+(channels<3 ? 0 : i)]);
    return rgb;
  };
}
export class PMREMGenerator {
  constructor(renderer) { this.renderer = renderer; }
  compileEquirectangularShader() {}
  _cube(size,sample,sigma = 0) {
    const target = new WebGLCubeRenderTarget(size,{generateMipmaps:true});
    const texture = target.texture; texture.mapping = CubeReflectionMapping;
    if (sample) {
      // CPU-generated faces upload as ordinary cube images. They have no backing
      // framebuffer entry in the renderer's render-target cache.
      texture.isRenderTargetTexture = false;
      const max = Math.floor(Math.log2(size));
      for (let i=0;i<=max;i++) {
        const width = size>>i, roughness = Math.min(1,Math.max(sigma,i/(max || 1)));
        const samples = roughness ? halfVectors(roughness) : [[0,0,1]];
        const faces = Array.from({length:6},(_,face) => ({width,height:width,data:filterFace(width,face,samples,sample)}));
        if (i===0) texture.image = faces;
        else texture.mipmaps.push({image:faces});
      }
      texture.needsUpdate = true;
    }
    return target;
  }
  fromEquirectangular(tex) {
    const size = 2**Math.floor(Math.log2(Math.max(1,Math.min(256,(tex.image?.width || 128)/4))));
    const sample = panoramaSampler(tex);
    if (sample) return this._cube(size,sample);
    const target = this._cube(size);
    if (this.renderer?.render) return target.fromEquirectangularTexture(this.renderer,tex);
    // Preserve an opaque image source for a later upload in a rendering context.
    target.texture = tex.clone(); target.texture.mapping = 303; return target;
  }
  fromScene(scene,sigma = 0,near = .1,far = 100) {
    if (this.renderer?.render) {
      const target = this._cube(256);
      new CubeCamera(near,far,target).update(this.renderer,scene); return target;
    }
    const bg = scene.background;
    if (bg?.isTexture) return this.fromEquirectangular(bg);
    const rgb = bg?.toArray?.() ?? [0,0,0];
    return this._cube(32,() => rgb,sigma);
  }
  dispose() { this.renderer = null; }
  generate(size = 32) { return generateEnvironment(size); }
}

// The renderer needs only the CPU payload, not the panorama and cube-camera adapters.
function generateEnvironment(size) {
  if (!Number.isInteger(size) || size < 1 || size > 1024) throw new RangeError('Expected PMREM size 1..1024');
  // Copy all faces before invoking the LUT generator: WASM allocation may grow memory.
  const levels = bloodLevels(bloodEngine,size) ?? wasmLevels(engine,size) ?? proceduralLevels(size);
  const lut = bloodLut(bloodEngine,size) ?? wasmLut(engine,size) ?? integrateBRDF(size);
  return {size,levels,maxMip:levels.length-1,lut};
}

// Cache the small CPU payload, not GPU resources. A late engine attachment replaces
// the fallback. Warm this before exposing any zero-copy instance/indirect packets.
let source, bloodSource, cached;
export function environmentData() {
  if (source !== engine || bloodSource !== bloodEngine || !cached) {
    cached = generateEnvironment(32); source = engine; bloodSource = bloodEngine;
  }
  return cached;
}
