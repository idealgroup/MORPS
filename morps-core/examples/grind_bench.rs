//! Grind cost: the transcript's kernel (`Transcript::grind`) against the
//! clone-per-attempt reference (`Transcript::grind_by_clones`), on one
//! thread and on all, as ns per attempt (attempts read off the permutation
//! counter) and wall time.
//!
//! ```text
//! cargo run --release -p morps-core --example grind_bench [bits...]
//! ```

#![allow(clippy::disallowed_methods, reason = "a test/example/bench crate: the truncating zip is allowed (clippy.toml)")]
use morps_core::F128;
use morps_core::transcript::Transcript;
use morps_hash::perm_count;
use std::time::Instant;

fn run(name: &str, t: &Transcript, bits: u32, perms_per_attempt: u64, f: fn(&Transcript, u8, u32) -> u64) {
    let before = perm_count();
    let start = Instant::now();
    let n = f(t, 0x32, bits);
    let secs = start.elapsed().as_secs_f64();
    let attempts = (perm_count() - before) / perms_per_attempt;
    println!("  {name:<8} {bits:>2} bits: nonce {n:>10}  {:>9.2} ms  {:>7.1} ns/attempt over {attempts} attempts", secs * 1e3, secs * 1e9 / attempts as f64,);
}

fn main() {
    let bits: Vec<u32> = std::env::args().skip(1).map(|a| a.parse().expect("bits")).collect();
    let bits = if bits.is_empty() { vec![16, 20] } else { bits };
    // The deployed shape: `ū` fills its block, so the nonce opens a fresh one
    // at slot 0; and the nonce at slot 7, the block's last. One permutation
    // an attempt in both (`docs/hash-function.md` §4 rule 4).
    let mut slot0 = Transcript::new(b"grind-bench");
    slot0.absorb_tagged(0x31, &(1..=8u128).map(F128::from_u128).collect::<Vec<_>>());
    let mut slot7 = Transcript::new(b"grind-bench");
    slot7.absorb_tagged(0x31, &(1..=7u128).map(F128::from_u128).collect::<Vec<_>>());
    let all = rayon::current_num_threads();
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().expect("pool");
    for (shape, t, perms) in [("slot 0", &slot0, 1), ("slot 7", &slot7, 1)] {
        for &b in &bits {
            println!("{shape}, 1 thread:");
            one.install(|| {
                run("clones", t, b, perms, Transcript::grind_by_clones);
                run("kernel", t, b, perms, Transcript::grind);
            });
            println!("{shape}, {all} threads:");
            run("clones", t, b, perms, Transcript::grind_by_clones);
            run("kernel", t, b, perms, Transcript::grind);
        }
    }
}
