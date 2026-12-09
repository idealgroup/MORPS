//! Bare Keccak-f\[1600\] throughput: `keccak::f1600` (one state, the SHA3
//! extension where present) and `morps_hash::batch`'s pair, as ns per
//! permutation on one thread and on all.
//!
//! ```text
//! cargo run --release -p morps-hash --example permute_bench
//! ```

#![allow(clippy::disallowed_methods, reason = "a test/example/bench crate: the truncating zip is allowed (clippy.toml)")]
use morps_hash::batch;
use rayon::prelude::*;
use std::time::Instant;

const ROUNDS: usize = 200_000;

/// ns per permutation of `N` states, `f` called `ROUNDS` times on
/// states chained through it, on one thread or on every thread at once.
fn time<const N: usize>(f: fn(&mut [[u64; 25]; N]), threads: usize) -> f64 {
    let start = Instant::now();
    let sink: u64 = (0..threads)
        .into_par_iter()
        .map(|t| {
            let mut s = [[t as u64 + 1; 25]; N];
            for _ in 0..ROUNDS {
                f(&mut s);
            }
            s[0][0]
        })
        .sum();
    std::hint::black_box(sink);
    start.elapsed().as_secs_f64() * 1e9 / (ROUNDS * N * threads) as f64
}

/// A layout's name and its timing at a thread count.
type Row = (&'static str, Box<dyn Fn(usize) -> f64 + Sync>);

fn main() {
    let all = rayon::current_num_threads();
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().expect("pool");
    let rows: [Row; 4] = [
        ("keccak::keccak_p (portable) x1", Box::new(|t| time::<1>(|s| keccak::keccak_p(&mut s[0], 24), t))),
        ("keccak::f1600 x1", Box::new(|t| time::<1>(|s| keccak::f1600(&mut s[0]), t))),
        ("keccak::f1600 x2 (in turn)", Box::new(|t| time::<2>(|s| s.iter_mut().for_each(keccak::f1600), t))),
        ("permute_batch (neon x2)", Box::new(|t| time::<2>(batch::permute_batch, t))),
    ];
    println!("{:<30} {:>12} {:>12}", "ns / permutation", "1 thread", format!("{all} threads"));
    for (name, f) in &rows {
        let single = one.install(|| f(1));
        let many = f(all);
        println!("{name:<30} {single:>12.1} {many:>12.1}");
    }
}
