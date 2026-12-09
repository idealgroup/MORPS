//! **The butterfly `u += t·v; v += u` over one row pair, by multiply
//! kernel**, single-threaded, ns per butterfly (median of runs).
//!
//! ```text
//! cargo run --release -p morps-ntt --example butterfly_kernels
//! ```

#![allow(clippy::disallowed_methods, reason = "a test/example/bench crate: the truncating zip is allowed (clippy.toml)")]

use std::hint::black_box;
use std::time::Instant;

use morps_field::{F128, testing::SplitMix};

fn time(reps: usize, n: usize, mut f: impl FnMut()) -> f64 {
    f();
    let mut v: Vec<f64> = (0..reps)
        .map(|_| {
            let t0 = Instant::now();
            f();
            t0.elapsed().as_nanos() as f64 / n as f64
        })
        .collect();
    v.sort_by(f64::total_cmp);
    v[reps / 2]
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
fn main() {
    use core::arch::aarch64::*;
    use morps_field::neon::MulBy;

    let mut r = SplitMix(1);
    let t = r.f128();
    for n in [256usize, 1024, 4096, 65536] {
        let (u0, v0) = (r.point(n), r.point(n));
        let (mut u, mut v) = (u0.clone(), v0.clone());
        let reps = 2000 * 1024 / n;
        let general = time(reps, n, || {
            for i in 0..n {
                u[i] += v[i] * t;
                v[i] += u[i];
            }
            black_box(&mut u);
        });
        let m = unsafe { MulBy::new(t) };
        let mulby = time(reps, n, || {
            for i in 0..n {
                u[i] += unsafe { m.mul_f128(v[i]) };
                v[i] += u[i];
            }
            black_box(&mut u);
        });
        let mulby4 = time(reps, n, || unsafe {
            let (up, vp) = (u.as_mut_ptr() as *mut u64, v.as_mut_ptr() as *mut u64);
            let mut i = 0;
            while i < n {
                let vs = [0, 1, 2, 3].map(|k| vld1q_u64(vp.add(2 * (i + k))));
                let us = [0, 1, 2, 3].map(|k| vld1q_u64(up.add(2 * (i + k))));
                let ps = vs.map(|x| m.mul(x));
                for k in 0..4 {
                    let nu = veorq_u64(us[k], ps[k]);
                    vst1q_u64(up.add(2 * (i + k)), nu);
                    vst1q_u64(vp.add(2 * (i + k)), veorq_u64(vs[k], nu));
                }
                i += 4;
            }
            black_box(&mut u);
        });
        let unrolled = |mul: &dyn Fn(uint64x2_t) -> uint64x2_t, u: &mut [F128], v: &mut [F128], w: usize| {
            let (up, vp) = (u.as_mut_ptr() as *mut u64, v.as_mut_ptr() as *mut u64);
            let mut i = 0;
            while i < n {
                for k in 0..w {
                    unsafe {
                        let x = vld1q_u64(vp.add(2 * (i + k)));
                        let nu = veorq_u64(vld1q_u64(up.add(2 * (i + k))), mul(x));
                        vst1q_u64(up.add(2 * (i + k)), nu);
                        vst1q_u64(vp.add(2 * (i + k)), veorq_u64(x, nu));
                    }
                }
                i += w;
            }
        };
        let tv = unsafe { vreinterpretq_u64_u8(morps_field::neon::to_vec(t)) };
        let gen4 = time(reps, n, || {
            unrolled(&|x| unsafe { vreinterpretq_u64_u8(morps_field::neon::mul(vreinterpretq_u8_u64(x), vreinterpretq_u8_u64(tv))) }, &mut u, &mut v, 4);
            black_box(&mut u);
        });
        let mb2 = time(reps, n, || {
            unrolled(&|x| unsafe { m.mul(x) }, &mut u, &mut v, 2);
            black_box(&mut u);
        });
        let mb8 = time(reps, n, || {
            unrolled(&|x| unsafe { m.mul(x) }, &mut u, &mut v, 8);
            black_box(&mut u);
        });
        println!("           general ×4 (vector) {gen4:.2} | MulBy ×2 {mb2:.2} | MulBy ×8 {mb8:.2}");
        let build = time(200, 1, || {
            black_box(unsafe { MulBy::new(black_box(t)) });
        });
        println!("n = {n:6}: general {general:.2} | MulBy {mulby:.2} | MulBy ×4 {mulby4:.2} ns/butterfly (MulBy::new {build:.1} ns)");
        let _ = (&u0, &v0);
    }
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
fn main() {
    println!("aarch64 + aes only");
}
