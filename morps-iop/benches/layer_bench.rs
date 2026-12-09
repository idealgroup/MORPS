//! Single interior-layer bench: one b_H-first layer sumcheck over
//! 2^NU invocations (2^(NU+12) padded / 2^NU * 1600 real state bits).
//!
//! Timed region: prove_layer only (P pullback, LUTs, eq tables, trit
//! phase, all rounds). Witness generation and the initial claim sit
//! outside. Random layer bits (real states cost the same compute shape;
//! correctness is covered by the differential test at small nu); sigma0
//! is computed honestly from the data so the debug-assert build passes.
//!
//! NU=17 ELL=7 CHECK=1 cargo bench -p morps-iop --bench layer_bench

#![allow(clippy::disallowed_methods, reason = "a test/example/bench crate: the truncating zip is allowed (clippy.toml)")]

use morps_core::F128;
use morps_core::channel::{Prover, Verifier};
use morps_core::claim::MapVal;
use morps_core::mle::eval_bits;
use morps_core::sym::{Native, Plain};
use morps_core::testing::rand_point_hi_first;
use morps_field::eq_table;
use morps_iop::keccak::State;
use morps_iop::keccak::layout::{self, coords_from_bound};
use morps_iop::keccak::layout::{PACKED_BLOCK_WORDS, expand_packed_plain};
use morps_iop::keccak::prover::verify::run_deferred_layer;
use morps_iop::keccak::prover::{LayerClaim, prove_layer};
use morps_iop::keccak::weight::{dot_bits, pullback, v_tensor};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Wall time per phase off the prover's own marks (`morps_core::probe`):
/// a mark opens the phase it names and closes the one before, and a
/// phase met again (one per χ layer) accumulates.
static PHASES: Mutex<(Option<(&'static str, Instant)>, Totals)> = Mutex::new((None, Vec::new()));

/// Each phase's accumulated wall time, in the order first marked.
type Totals = Vec<(&'static str, Duration)>;

fn on_mark(label: &'static str) {
    let now = Instant::now();
    let mut g = PHASES.lock().expect("the phase table");
    let ph = &mut *g;
    if let Some((open, t)) = ph.0.replace((label, now)) {
        match ph.1.iter_mut().find(|(l, _)| *l == open) {
            Some((_, d)) => *d += now - t,
            None => ph.1.push((open, now - t)),
        }
    }
}

/// The phases marked since the last call, the open one closed.
fn take_phases() -> Totals {
    on_mark("");
    let mut g = PHASES.lock().expect("the phase table");
    g.0 = None;
    std::mem::take(&mut g.1)
}

/// One phase's total, zero if it never opened.
fn phase(phases: &[(&'static str, Duration)], label: &str) -> Duration {
    phases.iter().find(|(l, _)| *l == label).map_or(Duration::ZERO, |&(_, d)| d)
}

fn env(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

/// Random packed layer blocks (25 real lanes, `State::lanes` order).
fn random_blocks(nu: usize, seed: u64) -> Vec<u64> {
    let mut r = morps_core::testing::Xorshift(seed | 1);
    (0..(1usize << nu) * PACKED_BLOCK_WORDS).map(|_| r.word()).collect()
}

/// On a thread of one rayon pool, so the prover's parallel regions start
/// on a worker of their pool rather than wake one from outside it.
fn main() {
    rayon::ThreadPoolBuilder::new().build().expect("a pool").install(run_main)
}

/// [`main`]'s bench.
fn run_main() {
    morps_core::probe::install(on_mark);
    let nu = env("NU", 17);
    let ell = env("ELL", 7);
    let runs = env("RUNS", 3);
    let check = env("CHECK", 0) != 0;
    let n = nu + 12;
    let real_bits = (1u64 << nu) * 1600;

    println!("nu={nu} ell={ell}: 2^{nu} invocations, {real_bits} real state bits/layer");
    let bits = random_blocks(nu, 0x5eed_cafe_f00d_0001);
    let tau = rand_point_hi_first(0xdead_beef, n);
    // A point is LSB-first; the layer API takes its instance block in
    // binding order (top bit first) and the weights its state half.
    let c = layout::split(&tau, nu);
    let tau_h_bound = coords_from_bound(c.instance);
    let (tau_h, tau_s) = (&tau_h_bound[..], c.state);
    let v = v_tensor(tau_s);
    let p = pullback(&v);

    // sigma0 = sum eq(tau_H) P(s) [w + w2 + w1 w2] computed directly
    // (outside the timed region; the layer identity's gamma + kappa
    // equals this by construction on a real witness chain).
    let t0 = Instant::now();
    let eqh = eq_table(c.instance);
    let mut sigma0 = F128::ZERO;
    for (h, blk) in bits.chunks(PACKED_BLOCK_WORDS).enumerate() {
        // chi on the packed block, laid into the 64-word cell space
        // dot_bits indexes (word w -> cells w*64..).
        let bblk = expand_packed_plain(State::from_packed(blk).chi().lanes());
        let cell_sum = dot_bits(&p, &bblk);
        if cell_sum != F128::ZERO {
            sigma0 += eqh[h] * cell_sum;
        }
    }
    println!("claim computed in {:.1?} (untimed)", t0.elapsed());

    let mut best = f64::INFINITY;
    for run in 0..runs.max(2) {
        let mut tp = Prover::new(b"keccak-layer-bench", Plain);
        take_phases();
        let t0 = Instant::now();
        let _ = prove_layer(&bits, nu, ell, LayerClaim { tau_h, p: &p, sigma0 }, &mut tp);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let m = take_phases();
        let ph = |l| phase(&m, l);
        println!(
            "  run {run}: {ms:.1} ms  (setup {:.1?}, trit {:.1?}, cheap {:.1?}, mat {:.1?}, tail {:.1?}, dense {:.1?})",
            ph("stmt.chi.setup"),
            ph("stmt.chi.trit"),
            ph("stmt.chi.cheap_rounds"),
            ph("stmt.chi.materialize"),
            ph("stmt.chi.tail_rounds"),
            ph("stmt.chi.dense")
        );
        if run > 0 && ms < best {
            best = ms;
        }
        if check && run == 0 {
            let mut tv = Verifier::new(b"keccak-layer-bench", Native, morps_core::wire::ProofReader::new(tp.log()));
            // An interior layer's terminal is deferred — no verifier folds
            // a table weight — so its claim about the map is
            // decided here against `m̃`, as the chain's accumulation would.
            let run = run_deferred_layer(&mut tv, nu, &tau_h.assume_fixed(), sigma0.assume_fixed()).expect("verify").read_out();
            let (ver, value, bracket) = (run.layer, run.value, run.bracket);
            let state = layout::split(&ver.out_point, nu).state;
            let mut sum = F128::ZERO;
            for (c, b) in bracket.iter().enumerate().take(5) {
                let mut col = state.to_vec();
                for k in 0..3 {
                    col[6 + k] = if (c >> k) & 1 == 1 { F128::ONE } else { F128::ZERO };
                }
                sum += *b * morps_core::sym::Leaf::eval(&morps_iop::keccak::chain::map_leaf(), &[tau_s, &col[..]].concat())[0];
            }
            assert_eq!(sum, value, "the deferred claim about m is false");
            let t1 = Instant::now();
            let plain = expand_packed_plain(&bits);
            let direct = eval_bits(&plain, n, &ver.out_point);
            assert_eq!(ver.out_claim, direct, "outgoing claim mismatch");
            println!("  check: verified + outgoing claim matches direct eval ({:.1?})", t1.elapsed());
        }
    }
    let ns_per_bit = best * 1e6 / real_bits as f64;
    // A full permutation is 24 rounds of 1600 bits; one layer proves
    // one round for every invocation.
    let per_perm_us = 24.0 * best * 1e3 / (1u64 << nu) as f64;
    println!("BEST {best:.1} ms = {ns_per_bit:.2} ns/real-bit; x24 layers -> {per_perm_us:.1} us/perm, {:.1} k perms/s", 1e3 / per_perm_us);
}
