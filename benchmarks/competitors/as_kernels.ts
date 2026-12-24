// Standalone AssemblyScript -> WASM SIMD128 competitor kernels (`asc --optimize --enable simd`).
// Implements the exact same algorithms as three.rt Blood WASM and standalone Rust WASM.

let arenaHead: usize = 65536;
export function as_reset(): void {
  arenaHead = 65536;
}
export function as_alloc(bytes: usize): usize {
  const aligned = (arenaHead + 15) & ~15;
  const end = aligned + bytes;
  const needPages = (<i32>((end + 65535) >>> 16)) - memory.size();
  if (needPages > 0) memory.grow(needPages);
  arenaHead = end;
  return aligned;
}

// 1. Frustum Sphere Culling (SoA SIMD128)
export function as_cull_spheres_soa(
  planes: usize,
  xs: usize,
  ys: usize,
  zs: usize,
  rs: usize,
  count: i32,
  out: usize,
): i32 {
  for (let i = 0; i < 24; i++) {
    if (!isFinite(load<f32>(planes + (<usize>i << 2)))) return -1;
  }
  const p0x = f32x4.splat(load<f32>(planes));      const p0y = f32x4.splat(load<f32>(planes + 4));  const p0z = f32x4.splat(load<f32>(planes + 8));  const p0d = f32x4.splat(load<f32>(planes + 12));
  const p1x = f32x4.splat(load<f32>(planes + 16)); const p1y = f32x4.splat(load<f32>(planes + 20)); const p1z = f32x4.splat(load<f32>(planes + 24)); const p1d = f32x4.splat(load<f32>(planes + 28));
  const p2x = f32x4.splat(load<f32>(planes + 32)); const p2y = f32x4.splat(load<f32>(planes + 36)); const p2z = f32x4.splat(load<f32>(planes + 40)); const p2d = f32x4.splat(load<f32>(planes + 44));
  const p3x = f32x4.splat(load<f32>(planes + 48)); const p3y = f32x4.splat(load<f32>(planes + 52)); const p3z = f32x4.splat(load<f32>(planes + 56)); const p3d = f32x4.splat(load<f32>(planes + 60));
  const p4x = f32x4.splat(load<f32>(planes + 64)); const p4y = f32x4.splat(load<f32>(planes + 68)); const p4z = f32x4.splat(load<f32>(planes + 72)); const p4d = f32x4.splat(load<f32>(planes + 76));
  const p5x = f32x4.splat(load<f32>(planes + 80)); const p5y = f32x4.splat(load<f32>(planes + 84)); const p5z = f32x4.splat(load<f32>(planes + 88)); const p5d = f32x4.splat(load<f32>(planes + 92));
  const zero = f32x4.splat(0.0);
  const inf = f32x4.splat(<f32>Infinity);

  let vis = 0;
  let i = 0;
  const n4 = count & ~3;
  while (i < n4) {
    const off = <usize>i << 2;
    const vx = v128.load(xs + off);
    const vy = v128.load(ys + off);
    const vz = v128.load(zs + off);
    const vr = v128.load(rs + off);
    const always = f32x4.lt(vr, zero);
    const fin = v128.and(
      v128.and(f32x4.lt(f32x4.abs(vx), inf), f32x4.lt(f32x4.abs(vy), inf)),
      v128.and(f32x4.lt(f32x4.abs(vz), inf), f32x4.lt(f32x4.abs(vr), inf)),
    );
    const nr = f32x4.neg(vr);
    const d0 = f32x4.add(f32x4.add(f32x4.mul(p0x, vx), f32x4.mul(p0y, vy)), f32x4.add(f32x4.mul(p0z, vz), p0d));
    const d1 = f32x4.add(f32x4.add(f32x4.mul(p1x, vx), f32x4.mul(p1y, vy)), f32x4.add(f32x4.mul(p1z, vz), p1d));
    const d2 = f32x4.add(f32x4.add(f32x4.mul(p2x, vx), f32x4.mul(p2y, vy)), f32x4.add(f32x4.mul(p2z, vz), p2d));
    const d3 = f32x4.add(f32x4.add(f32x4.mul(p3x, vx), f32x4.mul(p3y, vy)), f32x4.add(f32x4.mul(p3z, vz), p3d));
    const d4 = f32x4.add(f32x4.add(f32x4.mul(p4x, vx), f32x4.mul(p4y, vy)), f32x4.add(f32x4.mul(p4z, vz), p4d));
    const d5 = f32x4.add(f32x4.add(f32x4.mul(p5x, vx), f32x4.mul(p5y, vy)), f32x4.add(f32x4.mul(p5z, vz), p5d));
    const inside = v128.and(
      v128.and(v128.and(f32x4.ge(d0, nr), f32x4.ge(d1, nr)), v128.and(f32x4.ge(d2, nr), f32x4.ge(d3, nr))),
      v128.and(f32x4.ge(d4, nr), f32x4.ge(d5, nr)),
    );
    const bits = i32x4.bitmask(v128.or(always, v128.and(fin, inside)));
    const b0 = bits & 1, b1 = (bits >> 1) & 1, b2 = (bits >> 2) & 1, b3 = (bits >> 3) & 1;
    store<u8>(out + <usize>i, <u8>b0);
    store<u8>(out + <usize>(i + 1), <u8>b1);
    store<u8>(out + <usize>(i + 2), <u8>b2);
    store<u8>(out + <usize>(i + 3), <u8>b3);
    vis += b0 + b1 + b2 + b3;
    i += 4;
  }
  while (i < count) {
    const off = <usize>i << 2;
    const x = load<f32>(xs + off), y = load<f32>(ys + off), z = load<f32>(zs + off), r = load<f32>(rs + off);
    let v = 0;
    if (r < 0.0) v = 1;
    else if (isFinite(x) && isFinite(y) && isFinite(z) && isFinite(r)) {
      const nr = -r;
      if (
        load<f32>(planes)*x + load<f32>(planes+4)*y + load<f32>(planes+8)*z + load<f32>(planes+12) >= nr &&
        load<f32>(planes+16)*x + load<f32>(planes+20)*y + load<f32>(planes+24)*z + load<f32>(planes+28) >= nr &&
        load<f32>(planes+32)*x + load<f32>(planes+36)*y + load<f32>(planes+40)*z + load<f32>(planes+44) >= nr &&
        load<f32>(planes+48)*x + load<f32>(planes+52)*y + load<f32>(planes+56)*z + load<f32>(planes+60) >= nr &&
        load<f32>(planes+64)*x + load<f32>(planes+68)*y + load<f32>(planes+72)*z + load<f32>(planes+76) >= nr &&
        load<f32>(planes+80)*x + load<f32>(planes+84)*y + load<f32>(planes+88)*z + load<f32>(planes+92) >= nr
      ) v = 1;
    }
    store<u8>(out + <usize>i, <u8>v);
    vis += v;
    i++;
  }
  return vis;
}

@inline
function mulMat4Simd(a: usize, b: usize, out: usize): void {
  const a0 = v128.load(a);
  const a1 = v128.load(a + 16);
  const a2 = v128.load(a + 32);
  const a3 = v128.load(a + 48);
  for (let c: usize = 0; c < 64; c += 16) {
    const r0 = f32x4.mul(a0, f32x4.splat(load<f32>(b + c)));
    const r1 = f32x4.mul(a1, f32x4.splat(load<f32>(b + c + 4)));
    const r2 = f32x4.mul(a2, f32x4.splat(load<f32>(b + c + 8)));
    const r3 = f32x4.mul(a3, f32x4.splat(load<f32>(b + c + 12)));
    v128.store(out + c, f32x4.add(f32x4.add(r0, r1), f32x4.add(r2, r3)));
  }
}

// 2. Batched 4x4 Matrix Multiply (SIMD128)
export function as_mat4_mul_batch(a: usize, b: usize, count: i32, out: usize): i32 {
  for (let i = 0; i < count; i++) {
    const off = <usize>i << 6;
    mulMat4Simd(a + off, b + off, out + off);
  }
  return count;
}

// 3. Skeletal Skin Palette Evaluation (SIMD128)
export function as_skin_eval_batch(
  world: usize,
  invBind: usize,
  boneCount: i32,
  boneMap: usize,
  paletteCount: i32,
  out: usize,
): i32 {
  for (let s = 0; s < paletteCount; s++) {
    const idx = load<u32>(boneMap + (<usize>s << 2));
    if (idx >= <u32>boneCount) return 0;
  }
  for (let s = 0; s < paletteCount; s++) {
    const idx = <usize>load<u32>(boneMap + (<usize>s << 2));
    const base = idx << 6;
    mulMat4Simd(world + base, invBind + base, out + (<usize>s << 6));
  }
  return paletteCount;
}

// 4. BC3 / DXT5 Decode (using fixed low-memory 32-byte scratch at offset 64..95 — 0 host imports)
const SCRATCH_ALPHA: usize = 64;
const SCRATCH_CR: usize = 72;
const SCRATCH_CG: usize = 76;
const SCRATCH_CB: usize = 80;
export function as_decode_bc3(blocks: usize, w: i32, h: i32, out: usize): i32 {
  let i: usize = 0;
  for (let y = 0; y < h; y += 4) {
    for (let x = 0; x < w; x += 4) {
      const a0 = <u32>load<u8>(blocks + i);
      const a1 = <u32>load<u8>(blocks + i + 1);
      store<u8>(SCRATCH_ALPHA, <u8>a0);
      store<u8>(SCRATCH_ALPHA + 1, <u8>a1);
      if (a0 > a1) {
        for (let k: u32 = 1; k < 7; k++) store<u8>(SCRATCH_ALPHA + <usize>(k + 1), <u8>(((7 - k) * a0 + k * a1) / 7));
      } else {
        for (let k: u32 = 1; k < 5; k++) store<u8>(SCRATCH_ALPHA + <usize>(k + 1), <u8>(((5 - k) * a0 + k * a1) / 5));
        store<u8>(SCRATCH_ALPHA + 6, 0);
        store<u8>(SCRATCH_ALPHA + 7, 255);
      }
      const lo = (<u32>load<u8>(blocks + i + 2)) | ((<u32>load<u8>(blocks + i + 3)) << 8) | ((<u32>load<u8>(blocks + i + 4)) << 16);
      const hi = (<u32>load<u8>(blocks + i + 5)) | ((<u32>load<u8>(blocks + i + 6)) << 8) | ((<u32>load<u8>(blocks + i + 7)) << 16);
      i += 8;
      const c0 = <u32>load<u16>(blocks + i);
      const c1 = <u32>load<u16>(blocks + i + 2);
      const r0 = (c0 >> 11) & 31, g0 = (c0 >> 5) & 63, b0 = c0 & 31;
      const r1 = (c1 >> 11) & 31, g1 = (c1 >> 5) & 63, b1 = c1 & 31;
      const cr0 = (r0 << 3) | (r0 >> 2), cg0 = (g0 << 2) | (g0 >> 4), cb0 = (b0 << 3) | (b0 >> 2);
      const cr1 = (r1 << 3) | (r1 >> 2), cg1 = (g1 << 2) | (g1 >> 4), cb1 = (b1 << 3) | (b1 >> 2);
      store<u8>(SCRATCH_CR, <u8>cr0); store<u8>(SCRATCH_CG, <u8>cg0); store<u8>(SCRATCH_CB, <u8>cb0);
      store<u8>(SCRATCH_CR + 1, <u8>cr1); store<u8>(SCRATCH_CG + 1, <u8>cg1); store<u8>(SCRATCH_CB + 1, <u8>cb1);
      store<u8>(SCRATCH_CR + 2, <u8>((cr0 * 2 + cr1) / 3)); store<u8>(SCRATCH_CG + 2, <u8>((cg0 * 2 + cg1) / 3)); store<u8>(SCRATCH_CB + 2, <u8>((cb0 * 2 + cb1) / 3));
      store<u8>(SCRATCH_CR + 3, <u8>((cr0 + cr1 * 2) / 3)); store<u8>(SCRATCH_CG + 3, <u8>((cg0 + cg1 * 2) / 3)); store<u8>(SCRATCH_CB + 3, <u8>((cb0 + cb1 * 2) / 3));
      const codes = load<u32>(blocks + i + 4);
      i += 8;
      for (let k = 0; k < 16; k++) {
        const px = x + (k & 3), py = y + (k >> 2);
        if (px < w && py < h) {
          const ci = <usize>((codes >>> (k * 2)) & 3);
          const ai = <usize>(k < 8 ? ((lo >>> (k * 3)) & 7) : ((hi >>> ((k - 8) * 3)) & 7));
          const at = out + (<usize>((py * w + px) << 2));
          store<u8>(at, load<u8>(SCRATCH_CR + ci));
          store<u8>(at + 1, load<u8>(SCRATCH_CG + ci));
          store<u8>(at + 2, load<u8>(SCRATCH_CB + ci));
          store<u8>(at + 3, load<u8>(SCRATCH_ALPHA + ai));
        }
      }
    }
  }
  return w * h * 4;
}

// 5. Float32 -> Float16 Clamped
export function as_f32_to_f16(src: usize, dst: usize, n: i32): i32 {
  for (let i = 0; i < n; i++) {
    const bits = load<u32>(src + (<usize>i << 2));
    const sign = (bits >>> 16) & 0x8000;
    const exp = (bits >>> 23) & 0xff;
    const mant = bits & 0x007fffff;
    const e = <i32>exp - 127;
    let base: u32 = 0, shift: u32 = 13;
    if (e < -24) { base = 0; shift = 24; }
    else if (e < -14) { base = 0x0400 >>> <u32>(-e - 14); shift = <u32>(-e - 1); }
    else if (e <= 15) { base = (<u32>(e + 15)) << 10; shift = 13; }
    else if (e < 128) { base = 0x7bff; shift = 24; }
    else { base = 0x7c00; shift = 13; }
    const shifted = shift >= 24 ? 0 : mant >>> shift;
    store<u16>(dst + (<usize>i << 1), <u16>((sign | base) + shifted));
  }
  return n;
}

// 6. LSD Radix Sort (u32 keys -> sorted indices)
export function as_radix_sort_u32(keys: usize, count: i32, outOrder: usize, scratch: usize): i32 {
  if (count <= 0) return 0;
  const tmp = scratch;
  const hist = scratch + (<usize>count << 2);
  for (let i = 0; i < count; i++) store<u32>(outOrder + (<usize>i << 2), <u32>i);
  let src = outOrder, dst = tmp;
  for (let pass = 0; pass < 4; pass++) {
    const shift = <u32>(pass * 8);
    for (let b = 0; b < 256; b++) store<u32>(hist + (<usize>b << 2), 0);
    for (let i = 0; i < count; i++) {
      const idx = load<u32>(src + (<usize>i << 2));
      const b = (load<u32>(keys + (<usize>idx << 2)) >>> shift) & 0xff;
      const p = hist + (<usize>b << 2);
      store<u32>(p, load<u32>(p) + 1);
    }
    let sum: u32 = 0;
    for (let b = 0; b < 256; b++) {
      const p = hist + (<usize>b << 2);
      const c = load<u32>(p);
      store<u32>(p, sum);
      sum += c;
    }
    for (let i = 0; i < count; i++) {
      const idx = load<u32>(src + (<usize>i << 2));
      const b = (load<u32>(keys + (<usize>idx << 2)) >>> shift) & 0xff;
      const p = hist + (<usize>b << 2);
      const pos = load<u32>(p);
      store<u32>(p, pos + 1);
      store<u32>(dst + (<usize>pos << 2), idx);
    }
    const swap = src; src = dst; dst = swap;
  }
  return count;
}

// 7. SIMD128 SoA Particle Physics Step
export function as_particle_step_soa(
  px: usize, py: usize, pz: usize,
  vx: usize, vy: usize, vz: usize,
  age: usize, life: usize,
  count: i32,
  dt: f32, dragMul: f32, gx: f32, gy: f32, gz: f32,
  outAlive: usize,
): i32 {
  const vdt = f32x4.splat(dt);
  const vdrag = f32x4.splat(dragMul);
  const vgx = f32x4.splat(gx * dt);
  const vgy = f32x4.splat(gy * dt);
  const vgz = f32x4.splat(gz * dt);
  let alive = 0;
  let i = 0;
  const n4 = count & ~3;
  while (i < n4) {
    const off = <usize>i << 2;
    const nvx = f32x4.mul(f32x4.add(v128.load(vx + off), vgx), vdrag);
    const nvy = f32x4.mul(f32x4.add(v128.load(vy + off), vgy), vdrag);
    const nvz = f32x4.mul(f32x4.add(v128.load(vz + off), vgz), vdrag);
    v128.store(vx + off, nvx);
    v128.store(vy + off, nvy);
    v128.store(vz + off, nvz);
    v128.store(px + off, f32x4.add(v128.load(px + off), f32x4.mul(nvx, vdt)));
    v128.store(py + off, f32x4.add(v128.load(py + off), f32x4.mul(nvy, vdt)));
    v128.store(pz + off, f32x4.add(v128.load(pz + off), f32x4.mul(nvz, vdt)));
    const na = f32x4.add(v128.load(age + off), vdt);
    v128.store(age + off, na);
    const mask = i32x4.bitmask(f32x4.lt(na, v128.load(life + off)));
    if ((mask & 1) != 0) { store<u32>(outAlive + (<usize>alive << 2), <u32>i); alive++; }
    if ((mask & 2) != 0) { store<u32>(outAlive + (<usize>alive << 2), <u32>(i + 1)); alive++; }
    if ((mask & 4) != 0) { store<u32>(outAlive + (<usize>alive << 2), <u32>(i + 2)); alive++; }
    if ((mask & 8) != 0) { store<u32>(outAlive + (<usize>alive << 2), <u32>(i + 3)); alive++; }
    i += 4;
  }
  while (i < count) {
    const off = <usize>i << 2;
    const nvx = (load<f32>(vx + off) + gx * dt) * dragMul;
    const nvy = (load<f32>(vy + off) + gy * dt) * dragMul;
    const nvz = (load<f32>(vz + off) + gz * dt) * dragMul;
    store<f32>(vx + off, nvx); store<f32>(vy + off, nvy); store<f32>(vz + off, nvz);
    store<f32>(px + off, load<f32>(px + off) + nvx * dt);
    store<f32>(py + off, load<f32>(py + off) + nvy * dt);
    store<f32>(pz + off, load<f32>(pz + off) + nvz * dt);
    const na = load<f32>(age + off) + dt;
    store<f32>(age + off, na);
    if (na < load<f32>(life + off)) { store<u32>(outAlive + (<usize>alive << 2), <u32>i); alive++; }
    i++;
  }
  return alive;
}
