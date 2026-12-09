//! Bench for the field type (`morps_field::F128`, the 0x87
//! representation): the library `Mul` / `F256Unreduced` MAC, morps-core's
//! `*` / `Acc256` layer over them, and the aarch64 batched pair
//! and unreduced MAC. Latency (dependent chain), throughput (independent
//! elementwise), and dot-product MAC with one final reduce.

#![allow(clippy::disallowed_methods, reason = "a test/example/bench crate: the truncating zip is allowed (clippy.toml)")]

use std::time::Instant;

use morps_core::F128 as G;
use morps_field::F256Unreduced;
use morps_field::kernels::Acc256;
type P = G;

fn rng_words(seed: u64, n: usize) -> Vec<(u64, u64)> {
    let mut r = morps_core::testing::Xorshift(seed | 1);
    (0..n).map(|_| (r.word(), r.word())).collect()
}

fn bench<F: FnMut()>(iters: usize, mut f: F) -> f64 {
    let mut best = f64::MAX;
    for _ in 0..5 {
        let t = Instant::now();
        for _ in 0..iters {
            f();
        }
        best = best.min(t.elapsed().as_secs_f64());
    }
    best
}

fn main() {
    const N: usize = 1 << 14; // L1/L2-resident arrays
    const CHAIN: usize = 1 << 20;
    let w = rng_words(0xF1E1D, N);
    let w2 = rng_words(0xBEEF, N);
    let pa: Vec<P> = w.iter().map(|&(a, b)| P::new(a, b)).collect();
    let pb: Vec<P> = w2.iter().map(|&(a, b)| P::new(a, b)).collect();
    let ga: Vec<G> = w.iter().map(|&(a, b)| G::new(a, b)).collect();
    let gb: Vec<G> = w2.iter().map(|&(a, b)| G::new(a, b)).collect();

    println!("\n  F_{{2^128}} (0x87) kernel variants (aarch64 PMULL), ns per multiply");
    println!("  {:<34} {:>10} {:>10} {:>10}", "kernel", "latency", "throughput", "MAC-dot");
    println!("  ───────────────────────────────────┼──────────┼──────────┼──────────");

    // ---- POLYVAL via binius Mul.
    let lat = {
        let y = pb[1];
        let mut x = pa[1];
        bench(1, || {
            for _ in 0..CHAIN {
                x *= y;
            }
            std::hint::black_box(x);
        }) / CHAIN as f64
    };
    let thr = {
        let mut out = vec![P::ZERO; N];
        bench(64, || {
            for i in 0..N {
                out[i] = pa[i] * pb[i];
            }
            std::hint::black_box(&out);
        }) / (64 * N) as f64
    };
    let dot = bench(64, || {
        let mut acc = P::ZERO;
        for i in 0..N {
            acc += pa[i] * pb[i];
        }
        std::hint::black_box(acc);
    }) / (64 * N) as f64;
    println!("  {:<34} {:>8.2}ns {:>8.2}ns {:>8.2}ns", "F128 Mul (reduce each)", lat * 1e9, thr * 1e9, dot * 1e9);

    // ---- POLYVAL via `*` + morps-core Acc256.
    let lat = {
        let y = pb[1];
        let mut x = pa[1];
        bench(1, || {
            for _ in 0..CHAIN {
                x *= y;
            }
            std::hint::black_box(x);
        }) / CHAIN as f64
    };
    let thr = {
        let mut out = vec![P::ZERO; N];
        bench(64, || {
            for i in 0..N {
                out[i] = pa[i] * pb[i];
            }
            std::hint::black_box(&out);
        }) / (64 * N) as f64
    };
    let dot = bench(64, || {
        let mut acc = Acc256::zero();
        for i in 0..N {
            acc.mac(pa[i], pb[i]);
        }
        std::hint::black_box(acc.reduce());
    }) / (64 * N) as f64;
    println!("  {:<34} {:>8.2}ns {:>8.2}ns {:>8.2}ns", "morps * / Acc256 layer", lat * 1e9, thr * 1e9, dot * 1e9);

    // ---- flock GHASH (0x87).
    let lat = {
        let y = gb[1];
        let mut x = ga[1];
        bench(1, || {
            for _ in 0..CHAIN {
                x *= y;
            }
            std::hint::black_box(x);
        }) / CHAIN as f64
    };
    let thr = {
        let mut out = vec![G::ZERO; N];
        bench(64, || {
            for i in 0..N {
                out[i] = ga[i] * gb[i];
            }
            std::hint::black_box(&out);
        }) / (64 * N) as f64
    };
    let dot = bench(64, || {
        let mut acc = F256Unreduced::ZERO;
        for i in 0..N {
            acc ^= ga[i].mul_unreduced(gb[i]);
        }
        std::hint::black_box(acc.reduce());
    }) / (64 * N) as f64;
    println!("  {:<34} {:>8.2}ns {:>8.2}ns {:>8.2}ns", "F128 Mul / F256Unreduced MAC", lat * 1e9, thr * 1e9, dot * 1e9);
    println!();
    println!("  latency = dependent chain x = x*y; throughput = independent elementwise");
    println!("  c[i] = a[i]*b[i] (2^14 in cache); MAC-dot = sum a[i]*b[i] with the kernel's");
    println!("  deferred-reduction accumulator (one reduce at the end).");
}
