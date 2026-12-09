//! Bench: the two layouts of one protocol, `Pcs<Plain>` (Ligero) and
//! `Pcs<Hiding>` (zk-Ligero).
//!
//! Two rows per size, both from a shape searched under the same security
//! target, grinding budget and encode budget, so the difference is what the
//! mask region costs: the extra columns (`q`, `Z₁`, `Z₂`, the pad block), the
//! random row, the per-leaf salts, and the query count the longer message
//! implies. One dense-weight linear claim per opening, stated as the same
//! `Constraint` on both sides. One code path measured twice
//! (`plain_and_hiding_share_one_verifier`).
//!
//! Run: `cargo run --release -p morps-pcs --example zk_bench`

#![allow(clippy::disallowed_methods, reason = "a test/example/bench crate: the truncating zip is allowed (clippy.toml)")]

use std::time::Instant;

use morps_artifact::mode::Plain;
use morps_core::F128;
use morps_core::cs::Pcs as _;
use morps_core::cs::Witness;
use morps_core::cs::lift_batch;
use morps_core::cs::{Constraint, LinearClaim};
use morps_core::sym::Native;
use morps_core::testing::SplitMix;
use morps_field::{LOG_PACKING, eq_table};
use morps_pcs::testing::{opening_prover, opening_verifier};
use morps_pcs::{Objective, PlainPcs, SearchOpts, Shape, ZkPcs, ZkShape, mode::Mode};

fn ms(d: std::time::Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// The honest value of one dense-weight claim over `cells`.
fn honest(cells: &[F128], eq: &[F128], weights: &[F128]) -> F128 {
    let mut v = F128::ZERO;
    for (y, &e) in cells.iter().enumerate() {
        for (j, &w) in weights.iter().enumerate() {
            if e.bit(j) {
                v += eq[y] * w;
            }
        }
    }
    v
}

/// A geometry line for a resolved shape.
fn describe<M: Mode>(shape: &Shape<M>) -> String {
    let l = shape.layout();
    format!(
        "k0={}, {} committed rows, K={}, domain {}, rate {:.3}, {} queries",
        shape.k0,
        l.n_rows,
        l.msg_len(),
        l.codeword_len(),
        l.msg_len() as f64 / l.codeword_len() as f64,
        shape.n_queries,
    )
}

fn bench(m: usize) {
    const GRIND: u32 = 16;
    let opts = || SearchOpts { grind: GRIND, objective: Objective::ProofBytes, max_encode: Some(8.0), ..Default::default() };
    let n0 = m - LOG_PACKING;
    // `2^m` bits in `2^12`-bit units: a power-of-two witness fills its box.
    let wit = Witness::new(1 << m, 1 << 12);
    let plain_shape = Shape::<Plain>::search_for(&wit, &opts()).expect("plain shape search");
    let plain = PlainPcs::build(&plain_shape.pcs_shape()).expect("plain pcs");
    let zk_shape = ZkShape::search_for(&wit, &opts()).expect("hiding shape search");
    let zk = ZkPcs::build(&zk_shape.pcs_shape()).expect("hiding pcs");

    let mut rng = SplitMix(0xBE9C4 ^ m as u64);
    let packed: Vec<F128> = (0..1usize << n0).map(|_| rng.f128()).collect();
    let point: Vec<F128> = (0..n0).map(|_| rng.f128()).collect();
    let weights: Vec<F128> = (0..128).map(|_| rng.f128()).collect();
    let eq = eq_table(&point);

    // --- Plain ---
    let cells = &packed[..plain.grid().packed_len()];
    let claim = LinearClaim { point: point.clone(), weights: weights.clone(), value: honest(cells, &eq, &weights) };
    let batch = [Constraint::linear(&claim, &plain.grid()).expect("shape")];
    let t = Instant::now();
    // Plain draws nothing from the seed; the interface asks for one
    // because a hiding backend must be GIVEN its randomness.
    let (c_p, pd_p) = plain.commit(cells, morps_hash::prg::ProverSeed::pinned(rng.word()));
    let t_commit_p = t.elapsed();
    let (mut tp, sampled) = opening_prover(&plain, b"bench", &c_p, &pd_p, &batch);
    let start = tp.log().len();
    let t = Instant::now();
    let opened_p = plain.open(&pd_p, &sampled, &batch, &[], &mut tp);
    let t_open_p = t.elapsed();
    let proof_p = plain.proof_of(&tp.log()[start..], &opened_p).expect("the opening decodes");
    let stream_p = tp.log().to_vec();
    let t = Instant::now();
    let (mut tv, cap) = opening_verifier(&plain, b"bench", Native, &stream_p, &batch).expect("the cap");
    plain.verify(&cap, &lift_batch(&batch, &tv), &opened_p, &mut tv).expect("plain verifies");
    let t_verify_p = t.elapsed();

    // --- Hiding (preferred 2^k0 − 1 rows: the random row lands the
    // committed count on 2^k0 with no pad row, which is the minimal ν) ---
    let cells_zk = &packed[..zk.grid().packed_len()];
    let claim_zk = LinearClaim { point: point.clone(), weights: weights.clone(), value: honest(cells_zk, &eq, &weights) };
    let batch_zk = [Constraint::linear(&claim_zk, &zk.grid()).expect("shape")];
    let t = Instant::now();
    let (c_zk, pd_zk) = zk.commit(cells_zk, morps_hash::prg::ProverSeed::pinned(rng.word()));
    let t_commit_zk = t.elapsed();
    let (mut tp, sampled) = opening_prover(&zk, b"bench", &c_zk, &pd_zk, &batch_zk);
    let start = tp.log().len();
    let t = Instant::now();
    let opened_zk = zk.open(&pd_zk, &sampled, &batch_zk, &[], &mut tp);
    let t_open_zk = t.elapsed();
    let proof_zk = zk.proof_of(&tp.log()[start..], &opened_zk).expect("the opening decodes");
    let t = Instant::now();
    let (mut tv, cap) = opening_verifier(&zk, b"bench", Native, tp.log(), &batch_zk).expect("the cap");
    zk.verify(&cap, &lift_batch(&batch_zk, &tv), &opened_zk, &mut tv).expect("hiding verifies");
    let t_verify_zk = t.elapsed();

    println!("m={m} (2^{n0} elements; grind {GRIND}, target 100 bits, encode <= 8x)");
    println!("  plain : {}", describe(&plain_shape));
    println!("  hiding: {}", describe(&zk_shape));
    println!("  {:>8}  {:>12} {:>12} {:>12} {:>12}", "", "commit", "open", "verify", "proof bytes");
    for (name, tc, to, tvf, bytes) in
        [("plain", t_commit_p, t_open_p, t_verify_p, proof_p.size_bytes()), ("hiding", t_commit_zk, t_open_zk, t_verify_zk, proof_zk.size_bytes())]
    {
        println!("  {name:>8}  {:>10.1}ms {:>10.1}ms {:>10.1}ms {bytes:>12}", ms(tc), ms(to), ms(tvf),);
    }
    println!();
}

/// On a thread of one rayon pool, so the prover's parallel regions start
/// on a worker of their pool rather than wake one from outside it.
fn main() {
    rayon::ThreadPoolBuilder::new().build().expect("a pool").install(|| {
        // From `2^18` bits: below it the mask region is larger than the
        // witness, and no hiding shape meets the encode budget.
        for m in [18usize, 20, 22] {
            bench(m);
        }
    })
}
