// Standalone, hand-tuned Rust -> wasm32-unknown-unknown (SIMD128, opt-level=3, LTO=fat)
// competitor kernels implementing the exact same algorithms as three.rt's Blood WASM backend.
// Compiled with:
//   rustc --crate-type cdylib --target wasm32-unknown-unknown -C opt-level=3 -C lto=fat -C panic=abort -C target-feature=+simd128
#![no_std]

use core::arch::wasm32::*;
use core::panic::PanicInfo;

#[panic_handler]
fn panic(_: &PanicInfo) -> ! {
    loop {}
}

// Simple bump/reset arena allocator (0 host imports, 16-byte aligned)
const ARENA_CAP: usize = 32 * 1024 * 1024;
#[repr(align(16))]
struct Arena([u8; ARENA_CAP]);
static mut ARENA: Arena = Arena([0; ARENA_CAP]);
static mut HEAD: usize = 0;

#[no_mangle]
pub unsafe extern "C" fn rs_reset() {
    HEAD = 0;
}

#[no_mangle]
pub unsafe extern "C" fn rs_alloc(bytes: usize) -> *mut u8 {
    let aligned = (HEAD + 15) & !15;
    let next = aligned + bytes;
    if next > ARENA_CAP {
        return core::ptr::null_mut();
    }
    HEAD = next;
    ARENA.0.as_mut_ptr().add(aligned)
}

// 1. Frustum Sphere Culling (SoA SIMD128, 4 spheres per iteration)
#[no_mangle]
pub unsafe extern "C" fn rs_cull_spheres_soa(
    planes: *const f32,
    xs: *const f32,
    ys: *const f32,
    zs: *const f32,
    rs: *const f32,
    count: usize,
    out: *mut u8,
) -> i32 {
    for i in 0..24 {
        if !(*planes.add(i)).is_finite() {
            return -1;
        }
    }
    let p0x = f32x4_splat(*planes.add(0));  let p0y = f32x4_splat(*planes.add(1));  let p0z = f32x4_splat(*planes.add(2));  let p0d = f32x4_splat(*planes.add(3));
    let p1x = f32x4_splat(*planes.add(4));  let p1y = f32x4_splat(*planes.add(5));  let p1z = f32x4_splat(*planes.add(6));  let p1d = f32x4_splat(*planes.add(7));
    let p2x = f32x4_splat(*planes.add(8));  let p2y = f32x4_splat(*planes.add(9));  let p2z = f32x4_splat(*planes.add(10)); let p2d = f32x4_splat(*planes.add(11));
    let p3x = f32x4_splat(*planes.add(12)); let p3y = f32x4_splat(*planes.add(13)); let p3z = f32x4_splat(*planes.add(14)); let p3d = f32x4_splat(*planes.add(15));
    let p4x = f32x4_splat(*planes.add(16)); let p4y = f32x4_splat(*planes.add(17)); let p4z = f32x4_splat(*planes.add(18)); let p4d = f32x4_splat(*planes.add(19));
    let p5x = f32x4_splat(*planes.add(20)); let p5y = f32x4_splat(*planes.add(21)); let p5z = f32x4_splat(*planes.add(22)); let p5d = f32x4_splat(*planes.add(23));
    let zero = f32x4_splat(0.0);
    let inf = f32x4_splat(f32::INFINITY);

    let mut vis: i32 = 0;
    let mut i = 0;
    let n4 = count & !3;
    while i < n4 {
        let vx = v128_load(xs.add(i) as *const v128);
        let vy = v128_load(ys.add(i) as *const v128);
        let vz = v128_load(zs.add(i) as *const v128);
        let vr = v128_load(rs.add(i) as *const v128);

        let always = f32x4_lt(vr, zero);
        let fin = v128_and(
            v128_and(f32x4_lt(f32x4_abs(vx), inf), f32x4_lt(f32x4_abs(vy), inf)),
            v128_and(f32x4_lt(f32x4_abs(vz), inf), f32x4_lt(f32x4_abs(vr), inf)),
        );
        let nr = f32x4_neg(vr);
        let d0 = f32x4_add(f32x4_add(f32x4_mul(p0x, vx), f32x4_mul(p0y, vy)), f32x4_add(f32x4_mul(p0z, vz), p0d));
        let d1 = f32x4_add(f32x4_add(f32x4_mul(p1x, vx), f32x4_mul(p1y, vy)), f32x4_add(f32x4_mul(p1z, vz), p1d));
        let d2 = f32x4_add(f32x4_add(f32x4_mul(p2x, vx), f32x4_mul(p2y, vy)), f32x4_add(f32x4_mul(p2z, vz), p2d));
        let d3 = f32x4_add(f32x4_add(f32x4_mul(p3x, vx), f32x4_mul(p3y, vy)), f32x4_add(f32x4_mul(p3z, vz), p3d));
        let d4 = f32x4_add(f32x4_add(f32x4_mul(p4x, vx), f32x4_mul(p4y, vy)), f32x4_add(f32x4_mul(p4z, vz), p4d));
        let d5 = f32x4_add(f32x4_add(f32x4_mul(p5x, vx), f32x4_mul(p5y, vy)), f32x4_add(f32x4_mul(p5z, vz), p5d));
        let inside = v128_and(
            v128_and(v128_and(f32x4_ge(d0, nr), f32x4_ge(d1, nr)), v128_and(f32x4_ge(d2, nr), f32x4_ge(d3, nr))),
            v128_and(f32x4_ge(d4, nr), f32x4_ge(d5, nr)),
        );
        let pass = v128_or(always, v128_and(fin, inside));
        let bits = i32x4_bitmask(pass);
        let b0 = (bits & 1) as u8;
        let b1 = ((bits >> 1) & 1) as u8;
        let b2 = ((bits >> 2) & 1) as u8;
        let b3 = ((bits >> 3) & 1) as u8;
        *out.add(i) = b0;
        *out.add(i + 1) = b1;
        *out.add(i + 2) = b2;
        *out.add(i + 3) = b3;
        vis += (b0 + b1 + b2 + b3) as i32;
        i += 4;
    }
    while i < count {
        let x = *xs.add(i); let y = *ys.add(i); let z = *zs.add(i); let r = *rs.add(i);
        let v = if r < 0.0 {
            1u8
        } else if x.is_finite() && y.is_finite() && z.is_finite() && r.is_finite() {
            let nr = -r;
            let ok = (*planes.add(0)*x + *planes.add(1)*y + *planes.add(2)*z + *planes.add(3) >= nr)
                && (*planes.add(4)*x + *planes.add(5)*y + *planes.add(6)*z + *planes.add(7) >= nr)
                && (*planes.add(8)*x + *planes.add(9)*y + *planes.add(10)*z + *planes.add(11) >= nr)
                && (*planes.add(12)*x + *planes.add(13)*y + *planes.add(14)*z + *planes.add(15) >= nr)
                && (*planes.add(16)*x + *planes.add(17)*y + *planes.add(18)*z + *planes.add(19) >= nr)
                && (*planes.add(20)*x + *planes.add(21)*y + *planes.add(22)*z + *planes.add(23) >= nr);
            ok as u8
        } else {
            0u8
        };
        *out.add(i) = v;
        vis += v as i32;
        i += 1;
    }
    vis
}

// 2. Batched 4x4 Column-Major Matrix Multiply (SIMD128)
#[inline(always)]
unsafe fn mul_mat4_simd(a: *const f32, b: *const f32, out: *mut f32) {
    let a0 = v128_load(a as *const v128);
    let a1 = v128_load(a.add(4) as *const v128);
    let a2 = v128_load(a.add(8) as *const v128);
    let a3 = v128_load(a.add(12) as *const v128);
    for c in 0..4 {
        let off = c * 4;
        let r0 = f32x4_mul(a0, f32x4_splat(*b.add(off)));
        let r1 = f32x4_mul(a1, f32x4_splat(*b.add(off + 1)));
        let r2 = f32x4_mul(a2, f32x4_splat(*b.add(off + 2)));
        let r3 = f32x4_mul(a3, f32x4_splat(*b.add(off + 3)));
        v128_store(out.add(off) as *mut v128, f32x4_add(f32x4_add(r0, r1), f32x4_add(r2, r3)));
    }
}

#[no_mangle]
pub unsafe extern "C" fn rs_mat4_mul_batch(
    a: *const f32,
    b: *const f32,
    count: usize,
    out: *mut f32,
) -> i32 {
    for i in 0..count {
        let off = i * 16;
        mul_mat4_simd(a.add(off), b.add(off), out.add(off));
    }
    count as i32
}

// 3. Skeletal Skin Palette Evaluation (SIMD128)
#[no_mangle]
pub unsafe extern "C" fn rs_skin_eval_batch(
    world: *const f32,
    inv_bind: *const f32,
    bone_count: usize,
    bone_map: *const u32,
    palette_count: usize,
    out: *mut f32,
) -> i32 {
    for s in 0..palette_count {
        let idx = *bone_map.add(s) as usize;
        if idx >= bone_count {
            return 0;
        }
    }
    for s in 0..palette_count {
        let idx = *bone_map.add(s) as usize;
        let base = idx * 16;
        mul_mat4_simd(world.add(base), inv_bind.add(base), out.add(s * 16));
    }
    palette_count as i32
}

// 4. BC3 / DXT5 Block Texture Decode
#[no_mangle]
pub unsafe extern "C" fn rs_decode_bc3(
    blocks: *const u8,
    w: usize,
    h: usize,
    out: *mut u8,
) -> usize {
    let mut i = 0usize;
    let mut alpha = [0u8; 8];
    let mut cr = [0u8; 4];
    let mut cg = [0u8; 4];
    let mut cb = [0u8; 4];
    let mut y = 0usize;
    while y < h {
        let mut x = 0usize;
        while x < w {
            let a0 = *blocks.add(i) as u32;
            let a1 = *blocks.add(i + 1) as u32;
            alpha[0] = a0 as u8;
            alpha[1] = a1 as u8;
            if a0 > a1 {
                for k in 1..7u32 {
                    alpha[(k + 1) as usize] = (((7 - k) * a0 + k * a1) / 7) as u8;
                }
            } else {
                for k in 1..5u32 {
                    alpha[(k + 1) as usize] = (((5 - k) * a0 + k * a1) / 5) as u8;
                }
                alpha[6] = 0;
                alpha[7] = 255;
            }
            let lo = (*blocks.add(i + 2) as u32)
                | ((*blocks.add(i + 3) as u32) << 8)
                | ((*blocks.add(i + 4) as u32) << 16);
            let hi = (*blocks.add(i + 5) as u32)
                | ((*blocks.add(i + 6) as u32) << 8)
                | ((*blocks.add(i + 7) as u32) << 16);
            i += 8;
            let c0 = (*blocks.add(i) as u32) | ((*blocks.add(i + 1) as u32) << 8);
            let c1 = (*blocks.add(i + 2) as u32) | ((*blocks.add(i + 3) as u32) << 8);
            let r0 = (c0 >> 11) & 31; let g0 = (c0 >> 5) & 63; let b0 = c0 & 31;
            let r1 = (c1 >> 11) & 31; let g1 = (c1 >> 5) & 63; let b1 = c1 & 31;
            cr[0] = ((r0 << 3) | (r0 >> 2)) as u8;
            cg[0] = ((g0 << 2) | (g0 >> 4)) as u8;
            cb[0] = ((b0 << 3) | (b0 >> 2)) as u8;
            cr[1] = ((r1 << 3) | (r1 >> 2)) as u8;
            cg[1] = ((g1 << 2) | (g1 >> 4)) as u8;
            cb[1] = ((b1 << 3) | (b1 >> 2)) as u8;
            cr[2] = (((cr[0] as u32) * 2 + cr[1] as u32) / 3) as u8;
            cg[2] = (((cg[0] as u32) * 2 + cg[1] as u32) / 3) as u8;
            cb[2] = (((cb[0] as u32) * 2 + cb[1] as u32) / 3) as u8;
            cr[3] = ((cr[0] as u32 + (cr[1] as u32) * 2) / 3) as u8;
            cg[3] = ((cg[0] as u32 + (cg[1] as u32) * 2) / 3) as u8;
            cb[3] = ((cb[0] as u32 + (cb[1] as u32) * 2) / 3) as u8;
            let codes = (*blocks.add(i + 4) as u32)
                | ((*blocks.add(i + 5) as u32) << 8)
                | ((*blocks.add(i + 6) as u32) << 16)
                | ((*blocks.add(i + 7) as u32) << 24);
            i += 8;
            for k in 0..16usize {
                let px = x + (k & 3);
                let py = y + (k >> 2);
                if px < w && py < h {
                    let ci = ((codes >> (k * 2)) & 3) as usize;
                    let ai = if k < 8 { ((lo >> (k * 3)) & 7) as usize } else { ((hi >> ((k - 8) * 3)) & 7) as usize };
                    let at = (py * w + px) * 4;
                    *out.add(at) = cr[ci];
                    *out.add(at + 1) = cg[ci];
                    *out.add(at + 2) = cb[ci];
                    *out.add(at + 3) = alpha[ai];
                }
            }
            x += 4;
        }
        y += 4;
    }
    w * h * 4
}

// 5. Float32 -> Clamped IEEE-754 Float16
#[inline(always)]
fn f32_to_f16_clamped(bits: u32) -> u16 {
    let sign = (bits >> 16) & 0x8000;
    let exp = (bits >> 23) & 0xff;
    let mant = bits & 0x007f_ffff;
    let e = (exp as i32) - 127;
    let (base, shift): (u32, u32) = if e < -24 {
        (0, 24)
    } else if e < -14 {
        (0x0400 >> ((-e - 14) as u32), (-e - 1) as u32)
    } else if e <= 15 {
        (((e + 15) as u32) << 10, 13)
    } else if e < 128 {
        (0x7bff, 24)
    } else {
        (0x7c00, 13)
    };
    let shifted = if shift >= 24 { 0 } else { mant >> shift };
    ((sign | base) + shifted) as u16
}

#[no_mangle]
pub unsafe extern "C" fn rs_f32_to_f16(src: *const f32, dst: *mut u16, n: usize) -> usize {
    for i in 0..n {
        *dst.add(i) = f32_to_f16_clamped((*src.add(i)).to_bits());
    }
    n
}

// 6. 8-bit 4-pass LSD Radix Sort (u32 keys -> sorted indices)
#[no_mangle]
pub unsafe extern "C" fn rs_radix_sort_u32(
    keys: *const u32,
    count: usize,
    out_order: *mut u32,
    scratch: *mut u32,
) -> usize {
    if count == 0 {
        return 0;
    }
    let tmp = scratch;
    let hist = scratch.add(count);
    for i in 0..count {
        *out_order.add(i) = i as u32;
    }
    let mut src_idx = out_order;
    let mut dst_idx = tmp;
    for pass in 0..4u32 {
        let shift = pass * 8;
        for b in 0..256 {
            *hist.add(b) = 0;
        }
        for i in 0..count {
            let idx = *src_idx.add(i) as usize;
            let bucket = ((*keys.add(idx) >> shift) & 0xff) as usize;
            *hist.add(bucket) += 1;
        }
        let mut sum = 0u32;
        for b in 0..256 {
            let c = *hist.add(b);
            *hist.add(b) = sum;
            sum += c;
        }
        for i in 0..count {
            let idx = *src_idx.add(i) as usize;
            let bucket = ((*keys.add(idx) >> shift) & 0xff) as usize;
            let pos = *hist.add(bucket) as usize;
            *hist.add(bucket) = (pos + 1) as u32;
            *dst_idx.add(pos) = idx as u32;
        }
        let swap = src_idx;
        src_idx = dst_idx;
        dst_idx = swap;
    }
    count
}

// 7. SIMD128 SoA Particle Physics Step + Alive Compaction
#[no_mangle]
pub unsafe extern "C" fn rs_particle_step_soa(
    px: *mut f32, py: *mut f32, pz: *mut f32,
    vx: *mut f32, vy: *mut f32, vz: *mut f32,
    age: *mut f32, life: *const f32,
    count: usize,
    dt: f32, drag_mul: f32, gx: f32, gy: f32, gz: f32,
    out_alive: *mut u32,
) -> usize {
    let vdt = f32x4_splat(dt);
    let vdrag = f32x4_splat(drag_mul);
    let vgx = f32x4_splat(gx * dt);
    let vgy = f32x4_splat(gy * dt);
    let vgz = f32x4_splat(gz * dt);
    let mut alive = 0usize;
    let mut i = 0usize;
    let n4 = count & !3;
    while i < n4 {
        let nvx = f32x4_mul(f32x4_add(v128_load(vx.add(i) as *const v128), vgx), vdrag);
        let nvy = f32x4_mul(f32x4_add(v128_load(vy.add(i) as *const v128), vgy), vdrag);
        let nvz = f32x4_mul(f32x4_add(v128_load(vz.add(i) as *const v128), vgz), vdrag);
        v128_store(vx.add(i) as *mut v128, nvx);
        v128_store(vy.add(i) as *mut v128, nvy);
        v128_store(vz.add(i) as *mut v128, nvz);
        v128_store(px.add(i) as *mut v128, f32x4_add(v128_load(px.add(i) as *const v128), f32x4_mul(nvx, vdt)));
        v128_store(py.add(i) as *mut v128, f32x4_add(v128_load(py.add(i) as *const v128), f32x4_mul(nvy, vdt)));
        v128_store(pz.add(i) as *mut v128, f32x4_add(v128_load(pz.add(i) as *const v128), f32x4_mul(nvz, vdt)));
        let na = f32x4_add(v128_load(age.add(i) as *const v128), vdt);
        v128_store(age.add(i) as *mut v128, na);
        let mask = i32x4_bitmask(f32x4_lt(na, v128_load(life.add(i) as *const v128)));
        if (mask & 1) != 0 { *out_alive.add(alive) = i as u32; alive += 1; }
        if (mask & 2) != 0 { *out_alive.add(alive) = (i + 1) as u32; alive += 1; }
        if (mask & 4) != 0 { *out_alive.add(alive) = (i + 2) as u32; alive += 1; }
        if (mask & 8) != 0 { *out_alive.add(alive) = (i + 3) as u32; alive += 1; }
        i += 4;
    }
    while i < count {
        let nvx = (*vx.add(i) + gx * dt) * drag_mul;
        let nvy = (*vy.add(i) + gy * dt) * drag_mul;
        let nvz = (*vz.add(i) + gz * dt) * drag_mul;
        *vx.add(i) = nvx; *vy.add(i) = nvy; *vz.add(i) = nvz;
        *px.add(i) += nvx * dt; *py.add(i) += nvy * dt; *pz.add(i) += nvz * dt;
        let na = *age.add(i) + dt;
        *age.add(i) = na;
        if na < *life.add(i) {
            *out_alive.add(alive) = i as u32;
            alive += 1;
        }
        i += 1;
    }
    alive
}
