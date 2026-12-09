//! The grind's cost: `Grind::search` on one shape (nonce lane 0, lane 1
//! tested) over many random templates, on one thread and on all, as mean
//! wall time per grind and ns per nonce below the winner (the attempts a
//! serial scan makes); beside it, ns per attempt of the scan by whole
//! states (two templates copied, the nonce XORed in, `permute_batch`),
//! the path of the shapes the kernel does not take.
//!
//! ```text
//! cargo run --release -p morps-hash --example grind_bench [bits] [templates]
//! ```

#![allow(clippy::disallowed_methods, reason = "a test/example/bench crate: the truncating zip is allowed (clippy.toml)")]
use morps_field::testing::SplitMix;
use morps_hash::batch::permute_batch;
use morps_hash::grind::Grind;
use std::time::Instant;

/// ns per attempt of the scan by whole states over `n` nonces that never
/// win (all 64 bits of lane 1 tested), best of five.
fn by_states(state: &[u64; 25], n: u64) -> f64 {
    let mut best = f64::MAX;
    for _ in 0..5 {
        let start = Instant::now();
        let mut hits = 0u64;
        for lo in (0..n).step_by(2) {
            let mut s = [*state; 2];
            s[0][0] ^= lo;
            s[1][0] ^= lo + 1;
            permute_batch(&mut s);
            hits += u64::from(s[0][1] == 0) + u64::from(s[1][1] == 0);
        }
        std::hint::black_box(hits);
        best = best.min(start.elapsed().as_secs_f64() * 1e9 / n as f64);
    }
    best
}

fn main() {
    let args: Vec<u64> = std::env::args().skip(1).map(|a| a.parse().expect("a number")).collect();
    let bits = args.first().copied().unwrap_or(20) as u32;
    let templates = args.get(1).copied().unwrap_or(30);
    let all = rayon::current_num_threads();

    let mut x = SplitMix(1);
    let state: [u64; 25] = core::array::from_fn(|_| x.word());
    println!("whole states (permute_batch), 1 thread: {:.1} ns / attempt", by_states(&state, 1 << 21));

    let grinds: Vec<Grind> = (0..templates)
        .map(|s| {
            let mut x = SplitMix(1000 + s);
            Grind::new(core::array::from_fn(|_| x.word()), 0, bits)
        })
        .collect();
    for threads in [1, all] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().expect("pool");
        let start = Instant::now();
        let nonces: u64 = grinds.iter().map(|g| pool.install(|| g.search())).sum();
        let secs = start.elapsed().as_secs_f64();
        println!(
            "Grind::search, {bits} bits, {templates} templates, {threads:>2} threads: {:>8.2} ms mean, {:>5.1} ns / nonce (mean nonce {})",
            secs * 1e3 / templates as f64,
            secs * 1e9 / nonces as f64,
            nonces / templates,
        );
    }
}
