//! **The port check for the lincheck residual.** A prover that hands the
//! opening a rank-1 term's fold ([`Folded`]) spares the pass over the cells,
//! because the fold and the ring switch's `F` are two readings of one F₂
//! matrix (`docs/sumcheck-kernels.md` §8.2, `docs/pcs-interface.md` §2.3).
//!
//! That changes how a value is obtained, not what it is: the same statement
//! opened with folds supplied and withheld must give the same `Ŝ`, the same
//! proof to the last byte and the same sponge state. If it fails, fix the
//! route, never the expectation. The folds here are built directly
//! ([`true_residual`]); the level's are its lincheck's
//! (`morps_sumcheck::linrows::Kept`), pinned by the level's wire.

use morps_core::F128;
use morps_core::cs::Pcs as _;
use morps_core::cs::{Constraint, Folded, LinearClaim};
use morps_core::cs::{Grid, lift_batch};
use morps_core::query::Opened;
use morps_core::sym::Native;
use morps_core::testing::SplitMix;
use morps_pcs::Pcs;
use morps_pcs::testing::{opening_prover, opening_verifier};

const M: usize = 13;
const N0: usize = M - 7;

/// `eq(point, y)` over the grid's cells, `y = x·wit_cols + c` and the
/// point `[cols ‖ rows]` LSB-first — the scalar the rank-1 term gives
/// cell `y`.
fn eq_over_cells(point: &[F128], grid: &Grid) -> Vec<F128> {
    let mut eq = morps_field::eq_table(point);
    eq.truncate(grid.packed_len());
    eq
}

/// The residual a reduction to `point` folds on the way:
/// `ŝ_j = Σ_cells eq(point, cell)·bit_j(cell)`.
fn true_residual(packed: &[F128], point: &[F128], grid: &Grid) -> Vec<F128> {
    let eq = eq_over_cells(point, grid);
    (0..128).map(|j| packed.iter().zip(&eq).filter(|&(&f, _)| f.bit(j)).fold(F128::ZERO, |a, (_, &e)| a + e)).collect()
}

/// The honest value of a batch, on the cells directly.
fn honest_values<Md: morps_pcs::mode::Mode>(pcs: &Pcs<Md>, packed: &[F128], batch: &[Constraint]) -> Vec<F128> {
    morps_core::cs::evaluate(&pcs.grid(), packed, batch).expect("shape")
}

/// Open `batch` with `folded` on a test caller's transcript, and
/// report the sponge afterwards — so the comparison covers the proof
/// *and* everything the opening absorbed to produce it.
fn open_once<Md: morps_pcs::mode::Mode>(
    pcs: &Pcs<Md>,
    pd: &morps_pcs::ZkProverData,
    commitment: &[morps_hash::Digest],
    batch: &[Constraint],
    folded: &[Folded<'_>],
) -> (Opened, F128, Vec<u8>) {
    let (mut tp, sampled) = opening_prover(pcs, b"residual-port", commitment, pd, batch);
    let proof = pcs.open(pd, &sampled, batch, folded, &mut tp);
    let after = tp.challenge();
    (proof, after, tp.log().to_vec())
}

/// The two routes, on one statement: identical `Ŝ`, identical opening,
/// identical sponge, and the proof verifies.
fn assert_routes_agree<Md: morps_pcs::mode::Mode>(pcs: &Pcs<Md>, packed: &[F128], rng: &mut SplitMix, batch: &[Constraint], folded: &[Folded<'_>], what: &str) {
    assert!(!folded.is_empty(), "{what}: this batch exercises no fold at all");
    let (commitment, pd) = pcs.commit(packed, morps_hash::prg::ProverSeed::pinned(rng.word()));

    let (ported, sponge_ported, ported_stream) = open_once(pcs, &pd, &commitment, batch, folded);
    let (rebuilt, sponge_rebuilt, rebuilt_stream) = open_once(pcs, &pd, &commitment, batch, &[]);
    // The ring-switch message, the rounds, `ū` and the nonce.
    assert_eq!(ported_stream, rebuilt_stream, "{what}: the stream");
    // The columns and the Merkle paths.
    assert!(ported == rebuilt, "{what}: the trailers differ");
    assert_eq!(sponge_ported, sponge_rebuilt, "{what}: transcript state");

    // And it is a real proof of the real statement.
    let (mut tv, cap) = opening_verifier(pcs, b"residual-port", Native, &ported_stream, batch).expect("the cap");
    pcs.verify(&cap, &lift_batch(batch, &tv), &ported, &mut tv).expect("verifies");
    assert_eq!(sponge_ported, tv.challenge(), "{what}: verifier sponge");
}

/// The batch cases the single claim does not reach: a fold at a λ
/// power past the first, a rank-1 term with **no** fold beside one that
/// has it, and a fold of a constraint that also names sparse cells
/// (whose `Ŝ` contribution is added by the dense route on both runs, so
/// the two parts must not interfere).
#[test]
fn ported_residuals_mix_with_plain_constraints_in_one_batch() {
    let mut rng = SplitMix(0x5EED_0B77);
    let pcs = morps_pcs::testing::pcs::<morps_artifact::mode::Hiding>(morps_core::cs::Grid::new(1 << 2, M - 7 - 2), 7, 4).expect("shape");
    let grid = pcs.grid();
    let packed: Vec<F128> = (0..pcs.grid().packed_len()).map(|_| rng.f128()).collect();

    let mk_point = |rng: &mut SplitMix| (0..N0).map(|_| rng.f128()).collect::<Vec<_>>();
    let mk_weights = |rng: &mut SplitMix| (0..128).map(|_| rng.f128()).collect::<Vec<_>>();

    // 1. Rank-1, folded.
    let p0 = mk_point(&mut rng);
    let r0 = true_residual(&packed, &p0, &grid);
    let c0 = LinearClaim { point: p0, weights: mk_weights(&mut rng), value: F128::ZERO };
    // 2. Rank-1, not folded, at λ².
    let c1 = LinearClaim { point: mk_point(&mut rng), weights: mk_weights(&mut rng), value: F128::ZERO };
    // 3. Rank-1 **and** sparse cells, folded: the fold covers the rank-1
    //    part only, the cells are read directly.
    let p2 = mk_point(&mut rng);
    let r2 = true_residual(&packed, &p2, &grid);
    let cells: Vec<(usize, F128)> = [1usize, 5, 5, 9].iter().map(|&idx| (idx, rng.f128())).collect();
    let c2 = Constraint::masked(p2, mk_weights(&mut rng), &cells, F128::ZERO, &grid).expect("shape");

    let mut batch = vec![Constraint::linear(&c0, &grid).expect("shape"), Constraint::linear(&c1, &grid).expect("shape"), c2];
    // Make every claim true of the witness before opening it.
    let values = honest_values(&pcs, &packed, &batch);
    for (c, v) in batch.iter_mut().zip(values) {
        c.value = v;
    }
    let folded = [Folded { at: 0, residual: &r0 }, Folded { at: 2, residual: &r2 }];
    assert_routes_agree(&pcs, &packed, &mut rng, &batch, &folded, "mixed batch");
}

/// A fold is checked against the prover's batch: it must have the
/// width's slots, name a constraint with a rank-1 term, and name it once.
/// The batch is the prover's own, so a fold that does not fit it is a
/// bug the opening refuses to run with.
#[test]
fn a_malformed_fold_is_refused() {
    let mut rng = SplitMix(0x5EED_0BAD);
    let pcs = morps_pcs::testing::pcs::<morps_artifact::mode::Plain>(morps_core::cs::Grid::new(1 << 2, M - 7 - 2), 6, 4).expect("shape");
    let grid = pcs.grid();
    let packed: Vec<F128> = (0..pcs.grid().packed_len()).map(|_| rng.f128()).collect();
    let (commitment, pd) = pcs.commit(&packed, morps_hash::prg::ProverSeed::pinned(rng.word()));
    let claim = LinearClaim { point: (0..N0).map(|_| rng.f128()).collect(), weights: (0..128).map(|_| rng.f128()).collect(), value: F128::ZERO };
    let mut good = Constraint::linear(&claim, &grid).expect("shape");
    good.value = honest_values(&pcs, &packed, std::slice::from_ref(&good))[0];
    let orphan = Constraint {
        rank1: None,
        cells: vec![(0, morps_core::cs::CellShape::Explicit(Box::new([F128::ONE; 128])), F128::ONE)],
        value: F128::ZERO,
        tensors: Vec::new(),
    };
    let batch = [good, orphan];
    let (short, full) = (vec![F128::ONE; 127], vec![F128::ONE; 128]);
    let cases: [(&str, Vec<Folded<'_>>); 3] = [
        ("short", vec![Folded { at: 0, residual: &short }]),
        ("no rank-1 term", vec![Folded { at: 1, residual: &full }]),
        ("twice", vec![Folded { at: 0, residual: &full }, Folded { at: 0, residual: &full }]),
    ];
    for (what, folded) in cases {
        let opened = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let (mut tp, sampled) = opening_prover(&pcs, b"residual-port-bad", &commitment, &pd, &batch);
            pcs.open(&pd, &sampled, &batch, &folded, &mut tp)
        }));
        assert!(opened.is_err(), "a fold that is {what} must be refused");
    }
}
