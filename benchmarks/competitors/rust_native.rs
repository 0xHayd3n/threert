// Native Rust x86-64 reference benchmark ceiling (`rustc -C opt-level=3 -C target-cpu=native`).
// Runs the exact same workloads, data sizes, seeds, and iteration counts as benchmarks/run-compute-bench.mjs
// and emits JSON to stdout. Optional output directory for untimed parity checks.
use std::hint::black_box;
use std::time::Instant;

struct Rng(u32);
impl Rng {
    // JS scales in f64 before assignment to a Float32Array.
    fn sample(&mut self, offset: f64, scale: f64) -> f32 {
        ((self.next_u32() as f64 / 4294967296.0 + offset) * scale) as f32
    }
    fn matrix_pair(&mut self, count: usize) -> (Vec<f32>, Vec<f32>) {
        (0..count * 16).map(|_| (self.sample(-0.5, 4.0), self.sample(-0.5, 4.0))).unzip()
    }
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        self.0
    }
}

fn save(name: &str, bytes: impl AsRef<[u8]>) {
    if let Some(dir) = std::env::args_os().nth(1) {
        std::fs::write(std::path::Path::new(&dir).join(name), bytes).unwrap();
    }
}

fn bench<F: FnMut() -> u64>(mut f: F, warmup: usize, iters: usize, rounds: usize) -> f64 {
    for _ in 0..warmup {
        black_box(f());
    }
    let mut times = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t0 = Instant::now();
        let mut acc = 0u64;
        for _ in 0..iters {
            acc = acc.wrapping_add(f());
        }
        black_box(acc);
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    times[rounds / 2]
}

#[inline(always)]
fn mul_mat4(a: &[f32], b: &[f32], out: &mut [f32]) {
    let (a00, a10, a20, a30) = (a[0], a[1], a[2], a[3]);
    let (a01, a11, a21, a31) = (a[4], a[5], a[6], a[7]);
    let (a02, a12, a22, a32) = (a[8], a[9], a[10], a[11]);
    let (a03, a13, a23, a33) = (a[12], a[13], a[14], a[15]);
    for c in 0..4 {
        let o = c * 4;
        let (b0, b1, b2, b3) = (b[o], b[o + 1], b[o + 2], b[o + 3]);
        out[o] = a00 * b0 + a01 * b1 + a02 * b2 + a03 * b3;
        out[o + 1] = a10 * b0 + a11 * b1 + a12 * b2 + a13 * b3;
        out[o + 2] = a20 * b0 + a21 * b1 + a22 * b2 + a23 * b3;
        out[o + 3] = a30 * b0 + a31 * b1 + a32 * b2 + a33 * b3;
    }
}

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

fn main() {
    // 1. Frustum Sphere Culling (10,000 spheres x 400 passes) — slice-zipped for clean LLVM AVX2 auto-vectorization
    let cull_ms = {
        let count = 10_000usize;
        let p: [f32; 24] = [
            1.0, 0.0, 0.0, 50.0, -1.0, 0.0, 0.0, 50.0,
            0.0, 1.0, 0.0, 50.0, 0.0, -1.0, 0.0, 50.0,
            0.0, 0.0, 1.0, 50.0, 0.0, 0.0, -1.0, 50.0,
        ];
        let mut rng = Rng(0xC0FFEE);
        let mut xs = vec![0.0f32; count];
        let mut ys = vec![0.0f32; count];
        let mut zs = vec![0.0f32; count];
        let mut rs = vec![0.0f32; count];
        for i in 0..count {
            xs[i] = rng.sample(-0.5, 160.0);
            ys[i] = rng.sample(-0.5, 160.0);
            zs[i] = rng.sample(-0.5, 160.0);
            rs[i] = rng.sample(0.0, 12.0);
        }
        let mut out = vec![0u8; count];
        let (p0x, p0y, p0z, p0d) = (p[0], p[1], p[2], p[3]);
        let (p1x, p1y, p1z, p1d) = (p[4], p[5], p[6], p[7]);
        let (p2x, p2y, p2z, p2d) = (p[8], p[9], p[10], p[11]);
        let (p3x, p3y, p3z, p3d) = (p[12], p[13], p[14], p[15]);
        let (p4x, p4y, p4z, p4d) = (p[16], p[17], p[18], p[19]);
        let (p5x, p5y, p5z, p5d) = (p[20], p[21], p[22], p[23]);
        let elapsed = bench(|| {
            let mut vis = 0u32;
            for i in 0..count {
                let (x, y, z, r) = (xs[i], ys[i], zs[i], rs[i]);
                let nr = -r;
                let ok = (p0x*x + p0y*y + p0z*z + p0d >= nr)
                    & (p1x*x + p1y*y + p1z*z + p1d >= nr)
                    & (p2x*x + p2y*y + p2z*z + p2d >= nr)
                    & (p3x*x + p3y*y + p3z*z + p3d >= nr)
                    & (p4x*x + p4y*y + p4z*z + p4d >= nr)
                    & (p5x*x + p5y*y + p5z*z + p5d >= nr);
                let v = ok as u8;
                out[i] = v;
                vis += v as u32;
            }
            black_box(out.as_slice());
            vis as u64
        }, 30, 400, 9);
        save("cull.u8", out);
        elapsed
    };

    // 2. Batched 4x4 Matrix Multiply (8,192 x 100)
    let mat4_ms = {
        let count = 8_192usize;
        let mut rng = Rng(0x123456);
        let (a, b) = rng.matrix_pair(count);
        let mut out = vec![0.0f32; count * 16];
        let elapsed = bench(|| {
            for i in 0..count {
                let o = i * 16;
                mul_mat4(&a[o..o + 16], &b[o..o + 16], &mut out[o..o + 16]);
            }
            black_box(out.as_slice())[0].to_bits() as u64
        }, 15, 100, 9);
        save("mat4.f32", out.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>());
        elapsed
    };

    // 3. Skeletal Skin Palette (64 bones x 4,000)
    let (skin_ms, skin_mapped_ms) = {
        let bones = 64usize;
        let mut rng = Rng(0x646464);
        let (world, inv) = rng.matrix_pair(bones);
        let bmap: Vec<usize> = (0..bones).map(|i| (i * 7 + 3) % bones).collect();
        let mut out = vec![0.0f32; bones * 16];
        let contiguous = bench(|| {
            for s in 0..bones {
                let base = s * 16;
                mul_mat4(&world[base..base + 16], &inv[base..base + 16], &mut out[base..base + 16]);
            }
            black_box(out.as_slice())[0].to_bits() as u64
        }, 100, 4000, 9);
        save("skin.f32", out.iter().copied().flat_map(f32::to_le_bytes).collect::<Vec<_>>());
        let mapped = bench(|| {
            for s in 0..bones {
                let base = bmap[s] * 16;
                mul_mat4(&world[base..base + 16], &inv[base..base + 16], &mut out[s * 16..s * 16 + 16]);
            }
            black_box(out.as_slice())[0].to_bits() as u64
        }, 100, 4000, 9);
        save("skin_mapped.f32", out.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>());
        (contiguous, mapped)
    };

    // 4. BC3 / DXT5 Decode (256x256 x 80)
    let bc3_ms = {
        let (w, h) = (256usize, 256usize);
        let mut rng = Rng(0xBC3BC3);
        let blocks: Vec<u8> = (0..(w / 4) * (h / 4) * 16).map(|_| (rng.next_u32() >> 24) as u8).collect();
        let mut out = vec![0u8; w * h * 4];
        let elapsed = bench(|| {
            let mut i = 0usize;
            let mut alpha = [0u8; 8];
            let mut cr = [0u8; 4]; let mut cg = [0u8; 4]; let mut cb = [0u8; 4];
            for y in (0..h).step_by(4) {
                for x in (0..w).step_by(4) {
                    let a0 = blocks[i] as u32; let a1 = blocks[i + 1] as u32;
                    alpha[0] = a0 as u8; alpha[1] = a1 as u8;
                    if a0 > a1 {
                        for k in 1..7u32 { alpha[(k + 1) as usize] = (((7 - k) * a0 + k * a1) / 7) as u8; }
                    } else {
                        for k in 1..5u32 { alpha[(k + 1) as usize] = (((5 - k) * a0 + k * a1) / 5) as u8; }
                        alpha[6] = 0; alpha[7] = 255;
                    }
                    let lo = (blocks[i + 2] as u32) | ((blocks[i + 3] as u32) << 8) | ((blocks[i + 4] as u32) << 16);
                    let hi = (blocks[i + 5] as u32) | ((blocks[i + 6] as u32) << 8) | ((blocks[i + 7] as u32) << 16);
                    i += 8;
                    let c0 = (blocks[i] as u32) | ((blocks[i + 1] as u32) << 8);
                    let c1 = (blocks[i + 2] as u32) | ((blocks[i + 3] as u32) << 8);
                    let (r0, g0, b0) = ((c0 >> 11) & 31, (c0 >> 5) & 63, c0 & 31);
                    let (r1, g1, b1) = ((c1 >> 11) & 31, (c1 >> 5) & 63, c1 & 31);
                    cr[0] = ((r0 << 3) | (r0 >> 2)) as u8; cg[0] = ((g0 << 2) | (g0 >> 4)) as u8; cb[0] = ((b0 << 3) | (b0 >> 2)) as u8;
                    cr[1] = ((r1 << 3) | (r1 >> 2)) as u8; cg[1] = ((g1 << 2) | (g1 >> 4)) as u8; cb[1] = ((b1 << 3) | (b1 >> 2)) as u8;
                    cr[2] = (((cr[0] as u32) * 2 + cr[1] as u32) / 3) as u8;
                    cg[2] = (((cg[0] as u32) * 2 + cg[1] as u32) / 3) as u8;
                    cb[2] = (((cb[0] as u32) * 2 + cb[1] as u32) / 3) as u8;
                    cr[3] = ((cr[0] as u32 + (cr[1] as u32) * 2) / 3) as u8;
                    cg[3] = ((cg[0] as u32 + (cg[1] as u32) * 2) / 3) as u8;
                    cb[3] = ((cb[0] as u32 + (cb[1] as u32) * 2) / 3) as u8;
                    let codes = (blocks[i + 4] as u32) | ((blocks[i + 5] as u32) << 8)
                        | ((blocks[i + 6] as u32) << 16) | ((blocks[i + 7] as u32) << 24);
                    i += 8;
                    for k in 0..16usize {
                        let ci = ((codes >> (k * 2)) & 3) as usize;
                        let ai = if k < 8 { ((lo >> (k * 3)) & 7) as usize } else { ((hi >> ((k - 8) * 3)) & 7) as usize };
                        let at = ((y + (k >> 2)) * w + (x + (k & 3))) * 4;
                        out[at] = cr[ci]; out[at + 1] = cg[ci]; out[at + 2] = cb[ci]; out[at + 3] = alpha[ai];
                    }
                }
            }
            black_box(out.as_slice())[0] as u64
        }, 10, 80, 9);
        save("bc3.u8", out);
        elapsed
    };

    // 5. Float32 -> Float16 Packing (262,144 floats x 80)
    let f16_ms = {
        let n = 262_144usize;
        let mut rng = Rng(0xF16F16);
        let src: Vec<f32> = (0..n).map(|_| rng.sample(-0.5, 1000.0)).collect();
        let mut dst = vec![0u16; n];
        let elapsed = bench(|| {
            for i in 0..n {
                dst[i] = f32_to_f16_clamped(src[i].to_bits());
            }
            black_box(dst.as_slice())[0] as u64
        }, 10, 80, 9);
        save("half.u16", dst.into_iter().flat_map(u16::to_le_bytes).collect::<Vec<_>>());
        elapsed
    };

    // 6. LSD Radix Sort (100,000 u32 keys x 20)
    let radix_ms = {
        let n = 100_000usize;
        let mut rng = Rng(0x505050);
        let keys: Vec<u32> = (0..n).map(|_| rng.next_u32()).collect();
        let mut order = vec![0u32; n];
        let mut tmp = vec![0u32; n];
        let mut hist = [0u32; 256];
        let elapsed = bench(|| {
            for i in 0..n { order[i] = i as u32; }
            for pass in 0..4u32 {
                let shift = pass * 8;
                hist.fill(0);
                let (src, dst): (&[u32], &mut [u32]) = if pass & 1 == 0 { (&order, &mut tmp) } else { (&tmp, &mut order) };
                for &idx in src { hist[((keys[idx as usize] >> shift) & 0xff) as usize] += 1; }
                let mut sum = 0u32;
                for b in 0..256 { let c = hist[b]; hist[b] = sum; sum += c; }
                for &idx in src {
                    let b = ((keys[idx as usize] >> shift) & 0xff) as usize;
                    let p = hist[b] as usize;
                    hist[b] = (p + 1) as u32;
                    dst[p] = idx;
                }
            }
            black_box(order.as_slice())[0] as u64
        }, 4, 20, 9);
        save("order.u32", order.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>());
        elapsed
    };

    // 7. SoA Particle Physics Step (50,000 particles x 200 steps)
    let particles = |half: bool| {
        let n = 50_000usize;
        let mut rng = Rng(0x998877);
        let mut column = |offset, scale| (0..n).map(|_| rng.sample(offset, scale)).collect::<Vec<_>>();
        let mut px = column(-0.5, 100.0);
        let mut py = column(-0.5, 100.0);
        let mut pz = column(0.0, 50.0);
        let mut vx = column(-0.5, 10.0);
        let mut vy = column(-0.5, 10.0);
        let mut vz = column(0.0, 8.0);
        let mut age = vec![0.0f32; n];
        let mut life: Vec<f32> = (0..n).map(|_| (2.0 + rng.next_u32() as f64 / 4294967296.0 * 6.0) as f32).collect();
        if half {
            life[..n / 2].fill(0.0);
            let mut shuffle = Rng(0x5050);
            for i in (1..n).rev() { life.swap(i, shuffle.next_u32() as usize % (i + 1)); }
        }
        let mut alive_out = vec![0u32; n];
        let (dt, drag, gx, gy, gz) = (0.016f32, 0.995f32, 0.0f32, 0.0f32, -9.81f32);
        let elapsed = bench(|| {
            age.fill(0.0);
            let (gxd, gyd, gzd) = (gx * dt, gy * dt, gz * dt);
            for i in 0..n {
                let nvx = (vx[i] + gxd) * drag;
                let nvy = (vy[i] + gyd) * drag;
                let nvz = (vz[i] + gzd) * drag;
                vx[i] = nvx; vy[i] = nvy; vz[i] = nvz;
                px[i] += nvx * dt; py[i] += nvy * dt; pz[i] += nvz * dt;
                age[i] += dt;
            }
            let mut alive = 0usize;
            for i in 0..n {
                if age[i] < life[i] {
                    alive_out[alive] = i as u32;
                    alive += 1;
                }
            }
            black_box((&px[..], &py[..], &pz[..], &vx[..], &vy[..], &vz[..], &age[..], &alive_out[..]));
            alive as u64
        }, 15, 200, 9);
        let live = if half { n / 2 } else { n };
        save(if half { "half.u32" } else { "alive.u32" },
             alive_out[..live].iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<_>>());
        elapsed
    };

    println!(
        "{{\"cull_ms\":{:.4},\"mat4_ms\":{:.4},\"skin_ms\":{:.4},\"skin_mapped_ms\":{:.4},\"bc3_ms\":{:.4},\"f16_ms\":{:.4},\"radix_ms\":{:.4},\"particle_ms\":{:.4},\"half_ms\":{:.4}}}",
        cull_ms, mat4_ms, skin_ms, skin_mapped_ms, bc3_ms, f16_ms, radix_ms, particles(false), particles(true)
    );
}
