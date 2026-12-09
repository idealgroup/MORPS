use super::*;
use crate::ligero::protocol::ConstraintSource;
use morps_core::cs::{CellShape, FieldTensor, LinearClaim, Rank1, lift_batch};
use morps_core::sym::{Arith, Native};
use morps_core::testing::SplitMix;
use morps_field::eq_table;

/// The opening's refusal of a false claim: its one terminal relation.
const REJECT: Result<(), VerifyError> = Err(VerifyError::Reject { at: "the opening's row half", index: 0 });

// The tests below are written at the full packing width, which is
// the one P3a builds ([`Grid::check`]).
use morps_field::PACKING;
const KAPPA: usize = morps_field::LOG_PACKING;

use crate::shape::{Objective, SearchOpts};
use morps_core::cs::Witness;
use morps_field::LOG_PACKING;

impl<M: Mode> Pcs<M> {
    /// Open `batch` on a test caller's prover at `label`
    /// ([`crate::testing::opening_prover`]: the cap sent, the claimed values
    /// bound): the opening and the prover's log.
    fn open_on(&self, pd: &ZkProverData, commitment: &[morps_hash::Digest], batch: &[Constraint], label: &[u8]) -> (ZkProof, Vec<u8>) {
        let (mut tp, sampled) = crate::testing::opening_prover(self, label, commitment, pd, batch);
        let start = tp.log().len();
        let opened = self.open(pd, &sampled, batch, &[], &mut tp);
        let proof = self.proof_of(&tp.log()[start..], &opened).expect("the opening decodes");
        (proof, tp.log().to_vec())
    }

    /// The test caller's verifier at `label` over `log`
    /// ([`crate::testing::opening_verifier`]), deciding `batch` against it:
    /// a lie in `batch` is bound before `λ`, as in a level.
    fn verdict(&self, batch: &[Constraint], proof: &ZkProof, log: &[u8], label: &[u8]) -> Result<(), VerifyError> {
        let (mut v, cap) = crate::testing::opening_verifier(self, label, Native, log, batch)?;
        self.verify(&cap, &lift_batch(batch, &v), &proof.opened, &mut v)
    }
}

/// Whether `M` is [`Hiding`](morps_artifact::mode::Hiding), for a test's labels
/// and seeds.
fn is_hiding<M: Mode>() -> bool {
    std::any::TypeId::of::<M>() == std::any::TypeId::of::<morps_artifact::mode::Hiding>()
}

/// The claim's value computed directly on the packed vector:
/// `Σ_y eq(point, y)·Σ_u weights[u]·bit_u(packed[y])`.
fn honest_value<M: Mode>(pcs: &Pcs<M>, packed: &[F128], point: &[F128], weights: &[F128]) -> F128 {
    let claim = LinearClaim { point: point.to_vec(), weights: weights.to_vec(), value: F128::ZERO };
    let batch = [Constraint::linear(&claim, &pcs.grid()).expect("shape")];
    morps_core::cs::evaluate(&pcs.grid(), packed, &batch).expect("shape")[0]
}

/// One claim as a batch of one.
fn one<M: Mode>(pcs: &Pcs<M>, claim: &LinearClaim) -> Vec<Constraint> {
    vec![Constraint::linear(claim, &pcs.grid()).expect("shape")]
}

fn instance(seed: u64, m: usize, log_rows: usize) -> (ZkPcs, Vec<F128>, SplitMix) {
    let pcs = crate::testing::pcs::<Hiding>(Grid::new(1 << log_rows, m - 7 - log_rows), 7, 4).unwrap();
    let mut rng = SplitMix(seed);
    let packed: Vec<F128> = (0..pcs.grid().packed_len()).map(|_| rng.f128()).collect();
    (pcs, packed, rng)
}

/// Commit / open / verify a random dense-weight claim; the transcripts stay
/// in lockstep; a wrong value is rejected.
#[test]
fn zk_roundtrip() {
    let (pcs, packed, mut rng) = instance(0x2E0, 13, 2);
    let n0 = 13 - LOG_PACKING;
    let (commitment, pd) = pcs.commit(&packed, ProverSeed::pinned(rng.word()));

    let point: Vec<F128> = (0..n0).map(|_| rng.f128()).collect();
    let weights: Vec<F128> = (0..PACKING).map(|_| rng.f128()).collect();
    let value = honest_value(&pcs, &packed, &point, &weights);
    let claim = LinearClaim { point, weights, value };

    let (mut tp, sampled) = crate::testing::opening_prover(&pcs, b"zkpcs", &commitment, &pd, &one(&pcs, &claim));
    let opened = pcs.open(&pd, &sampled, &one(&pcs, &claim), &[], &mut tp);
    let after_prove = tp.challenge();

    let tv_bytes = tp.log().to_vec();
    let (mut tv, cap) = crate::testing::opening_verifier(&pcs, b"zkpcs", Native, &tv_bytes, &one(&pcs, &claim)).expect("the cap");
    pcs.verify(&cap, &lift_batch(&one(&pcs, &claim), &tv), &opened, &mut tv).expect("verifies");
    assert_eq!(after_prove, tv.challenge(), "transcripts in lockstep");

    let (proof, log) = pcs.open_on(&pd, &commitment, &one(&pcs, &claim), b"zkpcs");
    let bad = LinearClaim { value: claim.value + F128::ONE, ..claim };
    assert_eq!(pcs.verdict(&one(&pcs, &bad), &proof, &log, b"zkpcs"), REJECT);

    // An empty batch proves nothing about the caller's statement —
    // only the backend's own mask constraints — so it is refused
    // rather than accepted vacuously.
    assert_eq!(pcs.verdict(&[], &proof, &log, b"zkpcs"), Err(VerifyError::Setup("at least one constraint".into())), "empty batch");
}

/// A point evaluation: weights = the eq tensor over the in-element bits.
#[test]
fn zk_point_evaluation() {
    let (pcs, packed, mut rng) = instance(0x9E7, 13, 3);
    let n0 = 13 - LOG_PACKING;
    let (commitment, pd) = pcs.commit(&packed, ProverSeed::pinned(rng.word()));

    let point: Vec<F128> = (0..n0).map(|_| rng.f128()).collect();
    let intra: Vec<F128> = (0..LOG_PACKING).map(|_| rng.f128()).collect();
    let weights = morps_field::eq_table(&intra);
    let value = honest_value(&pcs, &packed, &point, &weights);
    let claim = LinearClaim { point, weights, value };

    let (proof, log) = pcs.open_on(&pd, &commitment, &one(&pcs, &claim), b"zkpt");
    pcs.verdict(&one(&pcs, &claim), &proof, &log, b"zkpt").expect("point evaluation verifies");
}

/// Two claims batched into one proof (one ring-switch message, one sumcheck).
#[test]
fn zk_batch_of_two() {
    let (pcs, packed, mut rng) = instance(0xBA7C, 13, 2);
    let n0 = 13 - LOG_PACKING;
    let (commitment, pd) = pcs.commit(&packed, ProverSeed::pinned(rng.word()));

    let mk = |rng: &mut SplitMix| {
        let point: Vec<F128> = (0..n0).map(|_| rng.f128()).collect();
        let weights: Vec<F128> = (0..PACKING).map(|_| rng.f128()).collect();
        let value = honest_value(&pcs, &packed, &point, &weights);
        LinearClaim { point, weights, value }
    };
    let claims = [mk(&mut rng), mk(&mut rng)];

    let batch = |cs: &[LinearClaim]| -> Vec<Constraint> { cs.iter().map(|c| Constraint::linear(c, &pcs.grid()).expect("shape")).collect() };
    let (proof, log) = pcs.open_on(&pd, &commitment, &batch(&claims), b"zkbatch");
    pcs.verdict(&batch(&claims), &proof, &log, b"zkbatch").expect("batch verifies");

    // Tampering with either claim's value is rejected.
    for i in 0..2 {
        let mut bad = claims.to_vec();
        bad[i].value += F128::ONE;
        assert_eq!(pcs.verdict(&batch(&bad), &proof, &log, b"zkbatch"), REJECT);
    }
}

/// The search returns a box and a region, and the region opens
/// (`docs/pcs-interface.md` §4.2). On a Keccak-like witness whose bit length
/// is not a power of two:
///
/// - the region is a whole number of units per row and covers the witness;
/// - the `L`-row block holds the slots;
/// - the box is the smallest power of two in both dimensions around the
///   region, and the claim's grid is that box;
/// - a batch over the box (a rank-1 claim plus named cells) verifies at the
///   value [`morps_core::cs::evaluate`] computes on the box.
#[test]
fn the_search_returns_a_box_and_a_region() {
    // 50 states and a bit: no power of two on the row axis.
    let wit = Witness::new(50 * 4096 + 777, 4096).with_slots(6);
    // At 100 bits: at 120 the search finds no shape of rate 1/4 without a grind.
    let opts = SearchOpts { rate0: Some(2), grind: 0, target: 100.0, ..Default::default() };
    region_case::<morps_artifact::mode::Plain>(&wit, &opts);
    region_case::<morps_artifact::mode::Hiding>(&wit, &opts);
}

fn region_case<M: Mode>(wit: &Witness, opts: &SearchOpts) {
    let shape = Shape::<M>::search_for(wit, opts).expect("a searched region");
    let pcs = Pcs::<M>::build(&shape.pcs_shape()).expect("the shape builds");
    let r = shape.grid;
    let what = format!("hiding = {}: {}", is_hiding::<M>(), shape.describe());
    let grid = pcs.grid();
    let l = pcs.layout();

    // **The region**: whole units per row, covering the witness and
    // not by a whole row.
    let per_unit = 4096 / PACKING;
    let (n_cols, log_unit) = (r.wit_cols(), per_unit.trailing_zeros() as usize);
    let n_units = n_cols >> log_unit;
    assert_eq!(n_cols, n_units * per_unit, "{what}: C is whole units, the whole box row");
    assert!(n_units.is_power_of_two(), "{what}: a power-of-two unit count");
    assert_eq!(l.wit_cols, n_cols, "{what}: and it is what is committed");
    assert!(n_units * r.committed >= wit.units(), "{what}: covered");
    assert!(n_units * (r.committed - 1) < wit.units(), "{what}: tightly");

    // **The `L`-row block.**
    assert!(r.l_rows * n_cols >= wit.n_slots, "{what}: the slots fit");
    assert_eq!(grid.l_rows, r.l_rows);

    // **The box**, in both dimensions, and it is the claim's grid; the
    // commitment the region, with any pad rows the box gives.
    assert_eq!(r.p_rows, r.committed.next_power_of_two(), "{what}");
    assert_eq!((grid.p_rows, grid.log_wit_cols), (r.p_rows, r.log_wit_cols), "{what}: the claim's grid is the box");
    assert!(grid.committed >= r.committed, "{what}");

    // A witness of exactly `n_bits` bits: the box, zero off the
    // region — rows past `R`'s units, and the tail of the last row past
    // the witness's last unit.
    let mut rng = SplitMix(0x5EA4_C080 + is_hiding::<M>() as u64);
    let box_cols = r.wit_cols();
    let live_units = wit.units();
    let mut packed: Vec<F128> = (0..pcs.grid().packed_len()).map(|_| rng.f128()).collect();
    for (y, word) in packed.iter_mut().enumerate() {
        let (row, col) = (y / box_cols, y % box_cols);
        // Past the units the witness actually occupies.
        let dead = row < grid.p_rows && row * n_units + (col >> log_unit) >= live_units;
        if dead {
            *word = F128::ZERO;
        }
    }

    // A batch over the box: a rank-1 claim and a named `P`-row cell,
    // against `morps_core::cs::evaluate` on the box.
    let trivial = grid;
    let n_pt = grid.log_wit_cols + grid.log_row_cube();
    let live_col = 0;
    let batch = vec![Constraint {
        rank1: Some(Rank1 { point: (0..n_pt).map(|_| rng.f128()).collect(), weights: (0..PACKING).map(|_| rng.f128()).collect() }),
        cells: vec![(live_col, CellShape::Explicit((0..PACKING).map(|_| rng.f128()).collect::<Vec<_>>().into_boxed_slice()), rng.f128())],
        value: F128::ZERO,
        tensors: Vec::new(),
    }];
    let vals = morps_core::cs::evaluate(&trivial, &packed, &batch).expect("a valid statement");
    let batch: Vec<Constraint> = batch.into_iter().zip(vals).map(|(c, v)| Constraint { value: v, ..c }).collect();
    morps_core::cs::check(&trivial, &packed, &batch).expect("the box evaluator agrees");

    let label: &'static [u8] = b"searched-region";
    let (commitment, pd) = pcs.commit(&packed, ProverSeed::pinned(rng.word()));
    let (proof, log) = pcs.open_on(&pd, &commitment, &batch, label);
    pcs.verdict(&batch, &proof, &log, label).unwrap_or_else(|e| panic!("{what}: {e}"));

    let mut bad = batch.clone();
    bad[0].value += F128::ONE;
    assert_eq!(pcs.verdict(&bad, &proof, &log, label), REJECT, "{what}");
}

/// Hiding: committing the same witness twice gives different caps.
#[test]
fn zk_commit_is_hiding() {
    let (pcs, packed, _) = instance(0x81D, 13, 2);
    let (c1, _) = pcs.commit(&packed, ProverSeed::pinned(1));
    let (c2, _) = pcs.commit(&packed, ProverSeed::pinned(2));
    assert_ne!(c1, c2, "salted commitments must differ");
}

/// A proof opened against one cap is rejected against another. The
/// transcript read the cap, so a stream with the other cap in place moves
/// every challenge, and the row half's terminal refuses it (relation 0)
/// before any path is walked; a prover that opens this commitment's data
/// under the other cap, its transcript consistent, is refused by the
/// Merkle check alone (`pcs merkle`): its paths reach this cap's entries,
/// not the other's.
#[test]
fn zk_cap_binding() {
    let (pcs, packed, mut rng) = instance(0xB1D, 13, 2);
    let n0 = 13 - LOG_PACKING;
    let (commitment, pd) = pcs.commit(&packed, ProverSeed::pinned(rng.word()));
    let (other, _) = pcs.commit(&packed, ProverSeed::pinned(0x07E2));

    let point: Vec<F128> = (0..n0).map(|_| rng.f128()).collect();
    let weights: Vec<F128> = (0..PACKING).map(|_| rng.f128()).collect();
    let value = honest_value(&pcs, &packed, &point, &weights);
    let claim = LinearClaim { point, weights, value };

    let (proof, log) = pcs.open_on(&pd, &commitment, &one(&pcs, &claim), b"zkroot");
    // The stream with the other commitment's cap in place of this one's.
    let mut swapped = log.clone();
    swapped[..32 * pcs.commitment_len()].copy_from_slice(other.as_flattened());
    assert_eq!(pcs.verdict(&one(&pcs, &claim), &proof, &swapped, b"zkroot"), Err(VerifyError::Reject { at: "the opening's row half", index: 0 }));
    // ...and the rejection is specifically the cap: the same proof
    // verifies against the commitment it was opened for.
    pcs.verdict(&one(&pcs, &claim), &proof, &log, b"zkroot").expect("correct commitment verifies");
    // This commitment's data opened under the other cap: the row half
    // holds on its own transcript, and the paths do not reach the cap.
    let (lied, lied_log) = pcs.open_on(&pd, &other, &one(&pcs, &claim), b"zkroot");
    assert_eq!(pcs.verdict(&one(&pcs, &claim), &lied, &lied_log, b"zkroot"), Err(VerifyError::Reject { at: "pcs merkle", index: 0 }));
}

/// A view of [`Constraints`] with the rank-1 overrides stripped, so the
/// orbit and residual-weight passes fall back to the dense defaults. The
/// field cells are delegated too: the default residual-weight stream reads
/// them, so leaving them out would make the reference a different claim.
struct DenseOnly<'a>(&'a Constraints<'a>);
impl ConstraintSource for DenseOnly<'_> {
    fn len(&self) -> usize {
        self.0.len()
    }
    fn value(&self, i: usize) -> F128 {
        self.0.value(i)
    }
    fn for_each_weight(&self, i: usize, sink: &mut dyn FnMut(usize, usize, &[F128])) {
        self.0.for_each_weight(i, sink)
    }
    fn for_each_field_cell(&self, i: usize, sink: &mut dyn FnMut(usize, usize, F128)) {
        self.0.for_each_field_cell(i, sink)
    }
    fn for_each_row_cell(&self, i: usize, sink: &mut dyn FnMut(usize, usize, F128)) {
        self.0.for_each_row_cell(i, sink)
    }
}

/// A batch with every part: a pure rank-1 claim, a pure sparse row, and one
/// constraint with a rank-1 term, field cells and a bit-weighted cell (added
/// by hand: no constructor emits that shape, but the prover's paths must
/// add all three).
fn mixed_batch(pcs: &ZkPcs, rng: &mut SplitMix) -> Vec<Constraint> {
    let grid = pcs.grid();
    let n0 = grid.log_wit_cols + grid.log_row_cube();
    let mk = |rng: &mut SplitMix| ((0..n0).map(|_| rng.f128()).collect::<Vec<F128>>(), (0..PACKING).map(|_| rng.f128()).collect::<Vec<F128>>());
    let (p0, w0) = mk(rng);
    let (p1, w1) = mk(rng);
    let cells: Vec<(usize, F128)> = (0..3).map(|k| (2 * k + 1, rng.f128())).collect();
    let sparse: Vec<(usize, CellShape, F128)> = (0..2)
        .map(|k| {
            let mut ws = [F128::ZERO; PACKING];
            for (u, wu) in ws.iter_mut().enumerate() {
                if u % 3 == 0 {
                    *wu = rng.f128();
                }
            }
            (3 * k, CellShape::Explicit(Box::new(ws)), F128::ONE)
        })
        .collect();
    let mut masked = Constraint::masked(p1, w1, &cells, F128::ZERO, &grid).unwrap();
    let mut bolt = [F128::ZERO; PACKING];
    for w in bolt.iter_mut() {
        *w = rng.f128();
    }
    masked.cells.push((2, CellShape::Explicit(Box::new(bolt)), rng.f128()));
    vec![
        Constraint::linear(&LinearClaim { point: p0, weights: w0, value: F128::ZERO }, &grid).unwrap(),
        masked,
        Constraint { rank1: None, cells: sparse, value: F128::ZERO, tensors: Vec::new() },
    ]
}

/// The rank-1 orbit accumulation equals the dense default on the
/// same batch (through `orbit_for`, masks included on both sides).
#[test]
fn rank1_orbit_matches_dense() {
    let (pcs, _packed, mut rng) = instance(0x5A71, 13, 2);
    let cs = mixed_batch(&pcs, &mut rng);
    let src = Constraints::new(&pcs.grid(), &cs).unwrap();
    let dense = DenseOnly(&src);
    let lambda = rng.f128();
    let get_f = |r: usize, c: usize| F128::new((r * 7919 + c * 31 + 3) as u64, 11);

    let fast = protocol::orbit_for(pcs.layout(), &[&src as &dyn ConstraintSource], lambda, &mut { get_f });
    let slow = protocol::orbit_for(pcs.layout(), &[&dense as &dyn ConstraintSource], lambda, &mut { get_f });
    assert_eq!(fast, slow, "rank-1 orbit values must equal the dense path");
}

/// The rank-1 residual-weight stream equals the dense default,
/// cell for cell, on every constraint of the mixed batch.
#[test]
fn rank1_residual_weights_match_dense() {
    use std::collections::BTreeMap;
    let (pcs, _packed, mut rng) = instance(0x5A72, 13, 3);
    let cs = mixed_batch(&pcs, &mut rng);
    let src = Constraints::new(&pcs.grid(), &cs).unwrap();
    let dense = DenseOnly(&src);
    let mut rpp = [F128::ZERO; KAPPA];
    for r in rpp.iter_mut() {
        *r = rng.f128();
    }
    let eq = eq_table(&rpp);
    let eq_map = crate::ligero::fast::lambda_map(&eq);
    let pow = rng.f128();

    let collect = |s: &dyn ConstraintSource, i: usize| {
        let mut m: BTreeMap<(usize, usize), F128> = BTreeMap::new();
        s.for_each_residual_weight(i, pow, &eq, &eq_map, &mut |r, c, w| {
            *m.entry((r, c)).or_insert(F128::ZERO) += w;
        });
        m.retain(|_, w| !w.is_zero());
        m
    };
    for i in 0..cs.len() {
        assert_eq!(collect(&src, i), collect(&dense, i), "constraint {i}: rank-1 residual weights must equal the dense path");
    }
}

/// The fused residual-weight pass against the scatter of
/// `for_each_residual_weight`'s cells into the column-major table, bit for
/// bit, over the mixed batch and against the dense default.
#[test]
fn fused_residual_table_matches_the_two_pass_form() {
    for (seed, m, log_rows) in [(0x5A73u64, 13usize, 2usize), (0x5A74, 13, 3)] {
        let (pcs, _packed, mut rng) = instance(seed, m, log_rows);
        let cs = mixed_batch(&pcs, &mut rng);
        let src = Constraints::new(&pcs.grid(), &cs).unwrap();
        let dense = DenseOnly(&src);
        let layout = pcs.layout();
        let cube = 1usize << layout.nu();
        let mut rpp = [F128::ZERO; KAPPA];
        for r in rpp.iter_mut() {
            *r = rng.f128();
        }
        let eq = eq_table(&rpp);
        let eq_map = crate::ligero::fast::lambda_map(&eq);
        let pow = rng.f128();

        // The fused pass, and the scatter it is checked against —
        // same buffer, same window, same constraints, same order.
        let build = |fused: bool| {
            let mut tab = vec![F128::ZERO; layout.cube_cols() * cube];
            {
                let mut view = protocol::ResidualTable::new(&mut tab, cube);
                view.window(layout.support_rows(), layout.wit_cols, layout.p_rows());
                for i in 0..src.len() {
                    if fused {
                        src.add_residual_weights(i, pow, &eq, &eq_map, &mut view);
                    } else {
                        // Alternating sources: the pin reaches the
                        // rank-1 stream and the dense default both.
                        let s: &dyn ConstraintSource = if i % 2 == 0 { &src } else { &dense };
                        s.for_each_residual_weight(i, pow, &eq, &eq_map, &mut |r, c, w| view.add(r, c, w));
                    }
                }
            }
            tab
        };
        assert_eq!(build(true), build(false), "the fused residual-weight table must be bit-identical to the scatter");
    }
}

/// The searched shape is feasible, its query count covers the target at the
/// true rate, and a proof roundtrips through it.
#[test]
fn zk_searched_shape_roundtrip() {
    let opts = SearchOpts {
        grind: 8,      // keep the test's PoW cheap
        target: 100.0, // at 120 the search finds no shape here
        max_encode: Some(16.0),
        objective: Objective::ProofBytes,
        ..Default::default()
    };
    let shape = ZkShape::search_for(&Witness::new(1 << 17, 4096), &opts).expect("search succeeds");
    let pcs = ZkPcs::build(&shape.pcs_shape()).expect("the shape builds");
    let l = pcs.layout();
    // The invariants: K = live_cols + q exactly (no alignment zeros)
    // and the q-block sits at an aligned offset. A **searched** shape
    // has no idle logical column — its `wit_cols` is a power of two
    // at least as wide as the pad block — so `cube_cols` is
    // `live_cols` here, asserted rather than assumed.
    assert_eq!(l.msg_len(), l.live_cols() + l.q_len());
    assert_eq!(l.msg_len() % 8, 0, "the row fills whole UBar messages");
    assert_eq!(l.idle_cols(), 0, "a searched shape's pad block is aligned for free");
    assert_eq!(l.cube_cols(), l.live_cols());
    assert_eq!(l.q_block_start() % l.q, 0, "padding block must be aligned");
    // The query count covers target − grind bits at ρ₋ = (K−1)/2^t.
    let per_q = morps_artifact::security::Proximity::new(l.codeword_len(), l.msg_len(), shape.eta).expect("workable rate").per_query_bits();
    assert!(shape.n_queries as f64 * per_q >= shape.target - shape.grind as f64);
    // The schedule grinds only what that count leaves: within a bit of the target.
    let q_bits = shape.n_queries as f64 * per_q + shape.query_grind as f64;
    assert!(q_bits >= shape.target - morps_artifact::security::BITS_TOLERANCE && q_bits < shape.target + 1.0, "{q_bits}");
    assert_eq!(pcs.grind().query, shape.query_grind, "the PCS grinds the schedule's query grind");
    assert!(shape.q >= shape.n_queries && shape.q.is_power_of_two());

    let mut rng = SplitMix(0x5EA2);
    let packed: Vec<F128> = (0..pcs.grid().packed_len()).map(|_| rng.f128()).collect();
    let (commitment, pd) = pcs.commit(&packed, ProverSeed::pinned(rng.word()));
    let n0 = 17 - LOG_PACKING;
    let point: Vec<F128> = (0..n0).map(|_| rng.f128()).collect();
    let weights: Vec<F128> = (0..PACKING).map(|_| rng.f128()).collect();
    let value = honest_value(&pcs, &packed, &point, &weights);
    let claim = LinearClaim { point, weights, value };

    let (proof, log) = pcs.open_on(&pd, &commitment, &one(&pcs, &claim), b"zksearch");
    pcs.verdict(&one(&pcs, &claim), &proof, &log, b"zksearch").expect("searched shape verifies");

    // The cost model's proof size tracks the real one: the cap and the
    // opening (path count is per-distinct-position, so the model's t
    // is an upper bound).
    let modeled = shape.costs().proof_bytes;
    let actual = (32 * commitment.len() + proof.size_bytes()) as f64;
    assert!((modeled - actual).abs() <= 0.12 * actual, "proof-size model {modeled:.0} strays from actual {actual:.0}");
}

/// Non-power-of-two witness rows: one extra committed row (the random row),
/// no pad row, and the claim is the zero-extended row cube's MLE.
#[test]
fn zk_ragged_rows_roundtrip() {
    // 5 rows × 8 cols = 40 packed elements; ⌈log₂ 5⌉ = 3 row coords.
    let pcs = crate::testing::pcs::<Hiding>(Grid::new(5, 3), 7, 4).unwrap();
    assert_eq!(pcs.layout().n_rows, 6, "ragged rows must commit rows + 1 only (random row, no pad)");
    assert_eq!(pcs.grid().packed_len(), 40);

    let mut rng = SplitMix(0x8A66);
    let packed: Vec<F128> = (0..pcs.grid().packed_len()).map(|_| rng.f128()).collect();
    let (commitment, pd) = pcs.commit(&packed, ProverSeed::pinned(rng.word()));

    let point: Vec<F128> = (0..6).map(|_| rng.f128()).collect();
    let weights: Vec<F128> = (0..PACKING).map(|_| rng.f128()).collect();
    let value = honest_value(&pcs, &packed, &point, &weights);
    let claim = LinearClaim { point, weights, value };

    let (proof, log) = pcs.open_on(&pd, &commitment, &one(&pcs, &claim), b"zkragged");
    pcs.verdict(&one(&pcs, &claim), &proof, &log, b"zkragged").expect("ragged-rows proof verifies");

    let bad = LinearClaim { value: claim.value + F128::ONE, ..claim };
    assert_eq!(pcs.verdict(&one(&pcs, &bad), &proof, &log, b"zkragged"), REJECT);
}

/// Pad rows appear exactly at the boundary counts: a power-of-two grid pays
/// one pad row; everything else pays none. Two or three witness rows would
/// commit four, a `ν = 2` cube, and are refused
/// (`ligero::layout::MIN_MASK_NU`).
#[test]
fn zk_pad_rows_only_at_boundaries() {
    for rows in [2usize, 3] {
        let err = crate::testing::pcs::<Hiding>(Grid::new(rows, 2), 8, 4).expect_err("ν = 2 is refused");
        assert!(err.contains("ν ≥ 3"), "rows = {rows}: {err}");
    }
    for (rows, expect_n) in [
        (4usize, 6usize), // pow2: 4+1 leaves support = half-cube ⇒ one pad
        (5, 6),           // no pad
        (7, 8),           // no pad
        (8, 10),          // pow2 ⇒ one pad
        (11, 12),         // no pad
    ] {
        let pcs = crate::testing::pcs::<Hiding>(Grid::new(rows, 2), 8, 4).unwrap();
        assert_eq!(pcs.layout().n_rows, expect_n, "rows = {rows}: wrong committed row count");
    }
}

/// A batch with field cells, opened and verified on `pcs`'s layout: a
/// rank-1 claim with field cells beside it, a field-only constraint, and a
/// plain rank-1 claim, in one λ batch. The oracle is `morps_core::cs::evaluate`.
fn field_cell_batch<M: Mode>(pcs: &Pcs<M>, label: &'static [u8], seed: u64) {
    let n0 = pcs.grid().packed_len().trailing_zeros() as usize;
    let mut rng = SplitMix(seed);
    let packed: Vec<F128> = (0..pcs.grid().packed_len()).map(|_| rng.f128()).collect();
    let (commitment, pd) = pcs.commit(&packed, ProverSeed::pinned(rng.word()));

    let rank1_of = |rng: &mut SplitMix| Rank1 { point: (0..n0).map(|_| rng.f128()).collect(), weights: (0..PACKING).map(|_| rng.f128()).collect() };
    // (a) a rank-1 part *plus* field cells — the evaluation claim's
    // shape (`docs/zk-pads.md` §5.6, row 0).
    let mixed = Constraint {
        rank1: Some(rank1_of(&mut rng)),
        cells: vec![(3, CellShape::Field, rng.f128()), (5, CellShape::Field, rng.f128())],
        value: F128::ZERO,
        tensors: Vec::new(),
    };
    // (b) field cells alone: a field-linear row over whole elements,
    // which is what `P̂`'s rows are.
    let field_only =
        Constraint { rank1: None, cells: vec![(1, CellShape::Field, rng.f128()), (7, CellShape::Field, F128::ONE)], value: F128::ZERO, tensors: Vec::new() };
    // (c) a field cell beside a *bit*-weighted one, in one constraint.
    let mut ws = [F128::ZERO; PACKING];
    for w in ws.iter_mut() {
        *w = rng.f128();
    }
    let both_species = Constraint {
        rank1: None,
        cells: vec![(2, CellShape::Explicit(Box::new(ws)), rng.f128()), (6, CellShape::Field, rng.f128())],
        value: F128::ZERO,
        tensors: Vec::new(),
    };
    // (d) an ordinary rank-1 claim, batched with the rest.
    let plain = Constraint { rank1: Some(rank1_of(&mut rng)), cells: Vec::new(), value: F128::ZERO, tensors: Vec::new() };
    // (e) a field tensor — an aligned run of four cells read at one
    // point, S7's closed form at the verifier — beside a field cell:
    // the claim on a statement's committed block (`docs/recursion.md` §3.6).
    let tensor = Constraint {
        rank1: None,
        cells: vec![(1, CellShape::Field, rng.f128())],
        value: F128::ZERO,
        tensors: vec![FieldTensor { first: 4, point: vec![rng.f128(), rng.f128()], coeff: rng.f128() }],
    };

    let trivial = pcs.grid();
    let honest = |cs: &[Constraint]| -> Vec<Constraint> {
        let vals = morps_core::cs::evaluate(&trivial, &packed, cs).expect("a valid statement");
        cs.iter().zip(vals).map(|(c, v)| Constraint { value: v, ..c.clone() }).collect()
    };
    let open_and_verify = |cs: &[Constraint]| {
        let cs = honest(cs);
        morps_core::cs::check(&trivial, &packed, &cs).expect("the oracle agrees");
        let (proof, tv_bytes) = pcs.open_on(&pd, &commitment, &cs, label);
        pcs.verdict(&cs, &proof, &tv_bytes, label).expect("field cells verify");
        (cs, proof, tv_bytes)
    };

    // Each shape on its own, then all four in one batch.
    open_and_verify(std::slice::from_ref(&mixed));
    open_and_verify(std::slice::from_ref(&field_only));
    open_and_verify(std::slice::from_ref(&both_species));
    open_and_verify(std::slice::from_ref(&tensor));
    let batch = [mixed, field_only, both_species, plain, tensor];
    let (cs, proof, log) = open_and_verify(&batch);

    // A lied value is rejected: the derivation puts `v` into the
    // residual target, so a wrong `v` is a wrong claim for the rounds.
    for i in 0..cs.len() {
        let mut bad = cs.clone();
        bad[i].value += F128::ONE;
        assert_eq!(pcs.verdict(&bad, &proof, &log, label), REJECT, "constraint {i}: a wrong value must be rejected");
    }
    // And a corrupted *field coefficient* on the verifier's side is
    // rejected: it is not bound by the statement, so the only thing
    // that catches it is the residual weight it contributes at the
    // terminal.
    let mut bad = cs.clone();
    let (_, _, g) = &mut bad[0].cells[0];
    *g += F128::ONE;
    assert_eq!(pcs.verdict(&bad, &proof, &log, label), REJECT, "a corrupted field coefficient must be rejected");
    // So is a field tensor's point or coefficient moved: the closed
    // form at the terminal is the only thing that reads either.
    for moved in [0usize, 1] {
        let mut bad = cs.clone();
        let t = &mut bad[4].tensors[0];
        if moved == 0 {
            t.point[1] += F128::ONE;
        } else {
            t.coeff += F128::ONE;
        }
        assert_eq!(pcs.verdict(&bad, &proof, &log, label), REJECT, "a moved field tensor must be rejected");
    }
    // And a tensor off its block's alignment is a shape error.
    let mut bad = cs.clone();
    bad[4].tensors[0].first = 2;
    assert!(matches!(pcs.verifier_batch(&bad), Err(e) if e.contains("is not an aligned run")), "an unaligned field tensor is refused");
}

/// A batch naming [`CellShape::Field`] cells opens and verifies
/// (`docs/zk-lincheck.md` §3.2: the verifier derives
/// `V_field = v + V_bits`), under [`Hiding`] and [`morps_artifact::mode::Plain`].
#[test]
fn field_cells_open_and_verify() {
    field_cell_batch(&crate::testing::pcs::<Hiding>(Grid::new(4, 4), 7, 4).unwrap(), b"field-hiding", 0xF1E1D);
    field_cell_batch(&crate::testing::pcs::<morps_artifact::mode::Plain>(Grid::new(4, 4), 6, 4).unwrap(), b"field-plain", 0xF1E1E);
}

/// Isolation by alphabet (`docs/packing-field.md` §2): no
/// bit-weighted species may carry weight on an `L`-row. On a grid with both
/// alphabets:
///
/// 1. a rank-1 tensor in the `P`-rows with field cells in the `L`-rows opens
///    and verifies;
/// 2. an `Explicit` cell on an `L`-row is refused when the batch is built;
/// 3. the rank-1 row table stops at the `P`-rows.
#[test]
fn isolation_by_alphabet() {
    let mut rng = SplitMix(0x150_1A7E);
    // 2 `P`-rows then 2 `L`-rows, 8 columns (a plain `K` fills whole
    // `UBar` messages): cells 0..16 are P, 16..32 L.
    let pcs = crate::testing::pcs::<morps_artifact::mode::Plain>(Grid::split(2, 2, 3), 6, 4).unwrap();
    let grid = pcs.grid();
    assert_eq!((grid.p_rows, grid.l_rows, grid.rows()), (2, 2, 4));
    assert_eq!(grid.packed_len(), 32, "the caller's packed words");
    assert_eq!(grid.l_base_bits(), 2 * 8 * 128, "the L-rows start after the P-rows");
    assert_eq!(pcs.layout().p_rows(), 2, "the layout carries the same split");

    let packed: Vec<F128> = (0..grid.packed_len()).map(|_| rng.f128()).collect();
    let n0 = grid.log_wit_cols + grid.log_row_cube();
    let rank1 = Rank1 { point: (0..n0).map(|_| rng.f128()).collect(), weights: (0..PACKING).map(|_| rng.f128()).collect() };
    // (3) the tensor stops at the `P`-rows.
    let only = [Constraint { rank1: Some(rank1.clone()), cells: Vec::new(), value: F128::ZERO, tensors: Vec::new() }];
    let src = Constraints::new(&grid, &only).expect("a valid batch");
    let mut rows_touched = std::collections::BTreeSet::new();
    src.for_each_weight(0, &mut |r, _, _| {
        rows_touched.insert(r);
    });
    assert_eq!(rows_touched, [0usize, 1].into_iter().collect(), "a rank-1 tensor weighs P-rows only");

    // (1) the honest batch: the tensor on the `P`-rows, field cells
    // on the `L`-rows, and one field cell on a `P`-row — legitimate,
    // since a `P` element read whole is an element of `L`.
    let batch = |vals: [F128; 2]| {
        vec![
            Constraint {
                rank1: Some(rank1.clone()),
                cells: vec![
                    (18, CellShape::Field, F128::ONE), // an L-row
                    (3, CellShape::Field, F128::ONE),  // a P-row: allowed
                ],
                value: vals[0],
                tensors: Vec::new(),
            },
            Constraint { rank1: None, cells: vec![(25, CellShape::Field, F128::ONE)], value: vals[1], tensors: Vec::new() },
        ]
    };
    let trivial = grid;
    let got = morps_core::cs::evaluate(&trivial, &packed, &batch([F128::ZERO; 2])).expect("a valid statement");
    let cs = batch([got[0], got[1]]);
    morps_core::cs::check(&trivial, &packed, &cs).expect("the oracle agrees");
    let (cmt, pd) = pcs.commit(&packed, ProverSeed::pinned(rng.word()));
    let (proof, log) = pcs.open_on(&pd, &cmt, &cs, b"alphabet");
    pcs.verdict(&cs, &proof, &log, b"alphabet").expect("the honest batch verifies");

    // (2) the negative case: the one bit-weighted spelling left.
    let ws: Vec<F128> = (0..PACKING).map(|_| rng.f128()).collect();
    let bad =
        [Constraint { rank1: None, cells: vec![(18, CellShape::Explicit(ws.clone().into_boxed_slice()), F128::ONE)], value: F128::ZERO, tensors: Vec::new() }];
    match Constraints::new(&grid, &bad) {
        Err(m) => assert!(m.contains("isolation by alphabet"), "{m}"),
        Ok(_) => panic!("a bit-weighted cell on an L-row must be refused"),
    }
    // …and the same cell as a field cell is fine, which is the whole
    // of the distinction.
    assert!(
        Constraints::new(&grid, &[Constraint { rank1: None, cells: vec![(18, CellShape::Field, F128::ONE)], value: F128::ZERO, tensors: Vec::new() }]).is_ok()
    );
}

/// The direct bit evaluator and the opening prove the same claim on a
/// grid with 6 `P`-rows and 2 `L`-rows, both modes: a rank-1
/// claim alone; a rank-1 claim plus field cells on `L`-row slots; and a
/// mixed batch with a bit-weighted `Explicit` cell. Then a wrong value and a
/// forged opened symbol (it must still survive the leaf hash and the
/// fold). Under hiding the mask columns, the pad block, the `L`-valued
/// random row and per-row query padding all have to agree for the
/// terminal to close, and two commitments to one witness differ.
#[test]
fn the_split_grid_opens_what_the_evaluator_evaluates() {
    fn case<M: Mode>(label: &'static [u8], seed: u64, log_domain: usize) {
        let mut rng = SplitMix(seed);
        // 6 P-rows + 2 L-rows of 8 columns.
        let pcs = crate::testing::pcs::<M>(Grid::split(6, 2, 3), log_domain, 4).unwrap_or_else(|e| panic!("{e}"));
        let grid = pcs.grid();
        let l = pcs.layout();
        assert_eq!(l.cube_cols(), l.live_cols() + l.idle_cols(), "every cube column is live or idle");
        if !is_hiding::<M>() {
            assert_eq!(l.leaf_symbol_bytes(), 8 * 16, "the leaf is a 16-byte symbol a row");
        }
        let packed: Vec<F128> = (0..pcs.grid().packed_len()).map(|_| rng.f128()).collect();
        let (commitment, pd) = pcs.commit(&packed, ProverSeed::pinned(rng.word()));

        let n_pt = grid.log_wit_cols + grid.log_row_cube();
        let rank1_of = |rng: &mut SplitMix| Rank1 { point: (0..n_pt).map(|_| rng.f128()).collect(), weights: (0..PACKING).map(|_| rng.f128()).collect() };
        // Cells: `P`-rows are [0, 48), `L`-rows are [48, 64); the mask
        // region reserves none of the `L`-row cells.
        let l_base = grid.p_rows * grid.wit_cols();
        assert_eq!(l_base, 48);
        let second_row = l_base + grid.wit_cols() + 2;
        let explicit: Box<[F128]> = (0..PACKING).map(|_| rng.f128()).collect::<Vec<_>>().into_boxed_slice();

        let plain = Constraint { rank1: Some(rank1_of(&mut rng)), cells: Vec::new(), value: F128::ZERO, tensors: Vec::new() };
        let slots = Constraint {
            rank1: Some(rank1_of(&mut rng)),
            cells: vec![(l_base, CellShape::Field, rng.f128()), (second_row, CellShape::Field, rng.f128())],
            value: F128::ZERO,
            tensors: Vec::new(),
        };
        let mixed = Constraint {
            rank1: None,
            cells: vec![(2, CellShape::Explicit(explicit), rng.f128()), (l_base + 3, CellShape::Field, rng.f128())],
            value: F128::ZERO,
            tensors: Vec::new(),
        };

        let trivial = grid;
        let honest = |cs: &[Constraint]| -> Vec<Constraint> {
            let vals = morps_core::cs::evaluate(&trivial, &packed, cs).expect("a valid statement");
            cs.iter().zip(vals).map(|(c, v)| Constraint { value: v, ..c.clone() }).collect()
        };
        let run = |cs: &[Constraint]| {
            let cs = honest(cs);
            morps_core::cs::check(&trivial, &packed, &cs).expect("the evaluator agrees");
            let (proof, tv_bytes) = pcs.open_on(&pd, &commitment, &cs, label);
            pcs.verdict(&cs, &proof, &tv_bytes, label).unwrap_or_else(|e| panic!("{e}"));
            (cs, proof, tv_bytes)
        };

        run(std::slice::from_ref(&plain));
        run(std::slice::from_ref(&slots));
        let (batch, proof, log) = run(&[plain.clone(), slots.clone(), mixed.clone()]);

        // A lied-about value.
        let mut bad = batch.clone();
        bad[1].value += F128::ONE;
        assert_eq!(pcs.verdict(&bad, &proof, &log, label), REJECT, "a wrong value must be rejected");

        // **A forged opened symbol.** On a `P`-row it is read back
        // through its own `w` bits, so the forgery that survives the
        // wire is the projection of what was written — and that
        // still has to match the committed leaf.
        let mut forged = proof.clone();
        forged.opened.columns[0].symbols[0] += F128::ONE;
        assert_eq!(
            pcs.verdict(&batch, &forged, &log, label),
            Err(VerifyError::Reject { at: "pcs merkle", index: 0 }),
            "a forged P-row symbol must be rejected"
        );

        if is_hiding::<M>() {
            // **A hiding commitment hides**: two commitments to one
            // witness differ.
            let (c2, _) = pcs.commit(&packed, ProverSeed::pinned(SplitMix(0x5EED_0080).word()));
            assert_ne!(commitment.as_flattened(), c2.as_flattened(), "the mask region draws randomness");
        }
    }
    case::<morps_artifact::mode::Plain>(b"widths", 0x0DD_0080, 5);
    case::<Hiding>(b"hiding-widths", 0x11D_0080, 6);
}

/// The box is virtual (`docs/zk-lincheck.md` §1): a grid over an 8-row box
/// of which the commitment carries 5 `P`-rows (6 when a hiding pad row is
/// taken from the box) opens what the direct evaluator evaluates over the
/// box, both modes, with and without `L`-rows. The rank-1
/// claims weigh the virtual rows. Then the refusals: a nonzero bit on a
/// virtual row (`Pcs::commit` asserts), a named cell on one, and a wrong
/// value.
#[test]
fn a_virtual_box_opens_what_the_evaluator_evaluates() {
    fn case<M: Mode>(p: usize, l_rows: usize) {
        let (cbits, log_domain) = (3, 7);
        let what = format!("{} {p} of 8 P-rows, {l_rows} L-rows", if is_hiding::<M>() { "Hiding" } else { "Plain" });
        let label: &'static [u8] = b"virtual-box";
        let mut rng = SplitMix(0xE2C5 + (p * 10 + l_rows) as u64);
        let unboxed = crate::testing::pcs::<M>(Grid::split(p, l_rows, cbits), log_domain, 4).unwrap_or_else(|e| panic!("{what}: {e}"));
        // A hiding layout's zero pad rows come out of the box's
        // virtual rows first, as zero `P`-rows: same row count.
        let pads = unboxed.layout().support_rows() - p - l_rows;
        let n_rows = unboxed.layout().n_rows;
        let kept = p + pads.min(8 - p);
        let pcs = crate::testing::pcs::<M>(Grid { p_rows: 8, ..Grid::split(p, l_rows, cbits) }, log_domain, 4).unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(pcs.layout().n_rows, n_rows, "{what}: the row count moved");
        let grid = pcs.grid();
        let l = pcs.layout();
        assert_eq!((grid.p_rows, grid.committed, l.p_rows()), (8, kept, kept), "{what}");
        if kept == 8 {
            return;
        }
        assert_eq!(l.leaf_symbol_bytes(), l.n_rows * 16, "{what}: the leaf carries the committed rows only");
        let mut packed: Vec<F128> = (0..pcs.grid().packed_len()).map(|_| rng.f128()).collect();
        let (v0, v1) = grid.virtual_words();
        assert_eq!(v1 - v0, (8 - kept) * grid.wit_cols(), "{what}: the virtual rows");
        // The region's own rows carry data; the box rows past them,
        // committed as pads or not, are zero.
        packed[p * grid.wit_cols()..v0].fill(F128::ZERO);
        packed[v0..v1].fill(F128::ZERO);
        let (commitment, pd) = pcs.commit(&packed, ProverSeed::pinned(rng.word()));

        // **A nonzero bit on a virtual row cannot be committed.**
        let mut forged = packed.clone();
        forged[v0 + 1] = F128::ONE;
        let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pcs.commit(&forged, ProverSeed::pinned(1))));
        assert!(refused.is_err(), "{what}: a nonzero virtual row was committed");

        let n_pt = grid.log_wit_cols + grid.log_row_cube();
        if (p, l_rows) == (5, 2) {
            assert!(grid.log_row_cube() > l.nu(), "{what}: the logical cube outruns ν");
        }
        let rank1_of = |rng: &mut SplitMix| Rank1 { point: (0..n_pt).map(|_| rng.f128()).collect(), weights: (0..PACKING).map(|_| rng.f128()).collect() };
        let l_base = grid.p_rows * grid.wit_cols();
        let free = l_base;
        let explicit: Box<[F128]> = (0..PACKING).map(|_| rng.f128()).collect::<Vec<_>>().into_boxed_slice();
        let plain = Constraint { rank1: Some(rank1_of(&mut rng)), cells: Vec::new(), value: F128::ZERO, tensors: Vec::new() };
        let mut batch = vec![plain.clone()];
        if l_rows > 0 {
            batch.push(Constraint {
                rank1: Some(rank1_of(&mut rng)),
                cells: vec![
                    (free, CellShape::Field, rng.f128()),
                    (l_base + (l_rows - 1) * grid.wit_cols() + grid.wit_cols() - 1, CellShape::Field, rng.f128()),
                ],
                value: F128::ZERO,
                tensors: Vec::new(),
            });
        }
        batch.push(Constraint {
            rank1: None,
            cells: vec![(2 * grid.wit_cols() + 1, CellShape::Explicit(explicit.clone()), rng.f128())],
            value: F128::ZERO,
            tensors: Vec::new(),
        });

        let trivial = grid;
        let honest = |cs: &[Constraint]| -> Vec<Constraint> {
            let vals = morps_core::cs::evaluate(&trivial, &packed, cs).expect("a valid statement");
            cs.iter().zip(vals).map(|(c, v)| Constraint { value: v, ..c.clone() }).collect()
        };
        let verify = |cs: &[Constraint], proof: &ZkProof, log: &[u8]| pcs.verdict(cs, proof, log, label);
        let cs = honest(&batch);
        let (proof, log) = pcs.open_on(&pd, &commitment, &cs, label);
        verify(&cs, &proof, &log).unwrap_or_else(|e| panic!("{what}: {e}"));

        // **The claim's weight on the virtual rows is real**: its eq
        // table is nonzero on each of them, so the box claim verified
        // *because* the rows are zero, not because nothing reached
        // them.
        let r1 = plain.rank1.as_ref().expect("a rank-1 claim");
        let rows = eq_table(&r1.point[grid.log_wit_cols..]);
        assert!(rows[kept..8].iter().all(|x| !x.is_zero()) && !cs[0].value.is_zero(), "{what}: the claim must weigh the virtual rows, and not vacuously");

        // A lied-about value.
        let mut bad = cs.clone();
        bad[0].value += F128::ONE;
        assert_eq!(verify(&bad, &proof, &log), REJECT, "{what}: a wrong value must be rejected");

        // **A named cell on a virtual row is a shape error**, on the
        // verifier's side, as a structural-zero column is.
        let on_virtual =
            Constraint::<F128> { tensors: Vec::new(), rank1: None, cells: vec![(7 * grid.wit_cols() + 1, CellShape::Field, F128::ONE)], value: F128::ZERO };
        match verify(std::slice::from_ref(&on_virtual), &proof, &log) {
            Err(VerifyError::Setup(m)) => assert!(m.contains("virtual row"), "{what}: {m}"),
            other => panic!("{what}: a cell on a virtual row gave {other:?}"),
        }
    }
    case::<morps_artifact::mode::Plain>(5, 2);
    case::<morps_artifact::mode::Plain>(5, 0);
    case::<Hiding>(5, 2);
    // 5 + 3 rows need one zero pad row for the half-cube, which
    // becomes the sixth P-row; 7 + 1 fill the box with it.
    case::<Hiding>(5, 3);
    case::<Hiding>(7, 1);
    case::<Hiding>(5, 0);
}

/// The allocator places a statement's bit regions in the `P`-rows and its
/// element regions in the `L`-rows (`docs/packing-field.md` §2 item
/// 15), and a level-like batch over those placements opens.
#[test]
fn the_allocator_places_slots_in_the_l_rows() {
    use morps_core::cs::regions::Regions;
    use morps_field::PACKING;
    let mut rng = SplitMix(0x00A1_10C8);
    // 6 `P`-rows then 2 `L`-rows of 8 cells: 6·8·128 = 6144 bits of
    // witness, then 16 field-element cells.
    let pcs = crate::testing::pcs::<morps_artifact::mode::Plain>(Grid::split(6, 2, 3), 5, 4).unwrap();
    let grid = pcs.grid();

    let mut regions = Regions::for_grid(&grid);
    assert_eq!(regions.l_base(), Some(grid.l_base_bits()));
    let bits = regions.aligned(10); // 1024 statement bits, P-rows
    assert_eq!(bits.base, 0);
    let slots = regions.elements(3); // three field elements
    assert_eq!(slots.base, grid.l_base_bits(), "an element region starts at the L-rows");
    assert!(regions.end() <= grid.rows() * grid.wit_cols() * PACKING, "it fits");

    // The allocator addresses the flat **bit** axis; a cell index is
    // that over 128 (`Grid::l_base_bits`).
    let cell_of = |bit: usize| bit / PACKING;
    let packed: Vec<F128> = (0..pcs.grid().packed_len()).map(|_| rng.f128()).collect();
    let (commitment, pd) = pcs.commit(&packed, ProverSeed::pinned(rng.word()));

    let n_pt = grid.log_wit_cols + grid.log_row_cube();
    let batch = [Constraint {
        rank1: Some(Rank1 { point: (0..n_pt).map(|_| rng.f128()).collect(), weights: (0..PACKING).map(|_| rng.f128()).collect() }),
        cells: (0..3).map(|k| (cell_of(slots.base + k * PACKING), CellShape::Field, rng.f128())).collect(),
        value: F128::ZERO,
        tensors: Vec::new(),
    }];
    let trivial = grid;
    let value = morps_core::cs::evaluate(&trivial, &packed, &batch).expect("shape")[0];
    let batch = [Constraint { value, ..batch[0].clone() }];

    let (proof, log) = pcs.open_on(&pd, &commitment, &batch, b"alloc");
    pcs.verdict(&batch, &proof, &log, b"alloc").expect("the allocator's placement opens");
}

/// Constraint 0 is a rank-1 tensor with no bit-weighted cell beside it: the
/// dense reference's twist route (`reference::TwistWeights`).
fn succinct(src: &Constraints<'_, F128>) -> bool {
    let mut scatter = false;
    ConstraintSource::<F128>::for_each_bit_cell(src, 0, &mut |_, _, _, _| scatter = true);
    ConstraintSource::<F128>::rank_one(src, 0).is_some() && !scatter
}

/// A constraint whose only sparse cells are [`CellShape::Field`] declares
/// itself rank 1 (`docs/zk-lincheck.md` §7.3), so the verifier's
/// terminal takes the twist identity's closed form. `field_cell_batch` runs
/// the end-to-end batch of this shape.
#[test]
fn field_cells_keep_the_succinct_terminal() {
    let mut rng = SplitMix(0x5CCE_55ED);
    let pcs = crate::testing::pcs::<Hiding>(Grid::new(4, 4), 7, 4).unwrap();
    let grid = pcs.grid();
    let n0 = pcs.grid().packed_len().trailing_zeros() as usize;
    let rank1 = Rank1 { point: (0..n0).map(|_| rng.f128()).collect(), weights: (0..PACKING).map(|_| rng.f128()).collect() };
    let with = |shape: CellShape| Constraint {
        rank1: Some(rank1.clone()),
        cells: vec![(3, CellShape::Field, F128::ONE), (5, shape, F128::ONE)],
        value: F128::ZERO,
        tensors: Vec::new(),
    };
    // Field cells only: the tensor is still exactly the bit weights,
    // so the declaration stands.
    let all_field = [with(CellShape::Field)];
    let src = Constraints::new(&grid, &all_field).expect("a valid batch");
    assert!(succinct(&src), "field cells must not cost the succinct terminal");
    // One bit-weighted cell, and it does not: the declaration would
    // have to describe a tensor plus a scatter.
    let mixed = [with(CellShape::Explicit(Box::new([F128::ONE; PACKING])))];
    let src = Constraints::new(&grid, &mixed).expect("a valid batch");
    assert!(!succinct(&src), "a bit-weighted cell still forfeits the closed form");

    // And the shape opens and verifies, on both layouts.
    field_cell_batch(&crate::testing::pcs::<Hiding>(Grid::new(4, 4), 7, 4).unwrap(), b"succinct-hiding", 0x5CC01);
    field_cell_batch(&crate::testing::pcs::<morps_artifact::mode::Plain>(Grid::new(4, 4), 6, 4).unwrap(), b"succinct-plain", 0x5CC02);
}

/// [`Constraint::masked`] names its cells whole and takes the succinct
/// terminal (`docs/zk-pads.md` §5.6).
#[test]
fn the_constructors_name_field_cells() {
    let mut rng = SplitMix(0xC0_0757);
    let pcs = crate::testing::pcs::<Hiding>(Grid::new(4, 4), 7, 4).unwrap();
    let grid = pcs.grid();
    let n0 = pcs.grid().packed_len().trailing_zeros() as usize;

    // `Constraint::masked`: the witness claim plus one cell per
    // blinder, and every one of those cells is a field cell.
    let cells: Vec<(usize, F128)> = vec![(1, rng.f128()), (4, rng.f128()), (6, rng.f128())];
    let masked = Constraint::masked((0..n0).map(|_| rng.f128()).collect(), (0..PACKING).map(|_| rng.f128()).collect(), &cells, F128::ZERO, &grid)
        .expect("a valid shape");
    assert_eq!(masked.cells.len(), cells.len(), "one cell per blinder, zero coefficients aside");
    assert!(masked.cells.iter().all(|(_, s, _)| *s == CellShape::Field), "a masked handover names its blinders as field cells");
    // So the bit transform sees only the witness claim, and the
    // constraint declares rank 1: the succinct terminal.
    let batch = [masked];
    let src = Constraints::new(&grid, &batch).expect("a valid batch");
    assert!(succinct(&src), "the masked chain's shape must take the succinct terminal");
    // A zero coefficient names no cell.
    let dropped = Constraint::masked(vec![F128::ZERO; n0], vec![F128::ZERO; PACKING], &[(1, F128::ZERO)], F128::ZERO, &grid).expect("a valid shape");
    assert!(dropped.cells.is_empty(), "a zero coefficient names no cell");
}

/// A batch of one's application coefficient on `pcs`'s layout
/// (`ligero::protocol::batch_coefficients`): `λ` without a mask region,
/// `λ·(1 + λ²)` with one.
fn one_coefficient<M: Mode>(pcs: &Pcs<M>, lambda: F128) -> F128 {
    use crate::ligero::protocol::{batch_coefficients, mask_count};
    batch_coefficients(&lambda, 1, mask_count(pcs.layout())).app[0]
}

/// `t*_0`, the unsent orbit value of a batch of one, computed directly
/// from the committed cells at coefficient `w1`.
fn t_star_0<M: Mode>(pcs: &Pcs<M>, batch: &[Constraint], w1: F128, pd: &ZkProverData) -> F128 {
    let l = pcs.layout();
    let src = Constraints::new(&pcs.grid(), batch).expect("shape");
    let mut t = vec![F128::ZERO; PACKING];
    ConstraintSource::accumulate_orbit(&src, 0, w1, &mut |r, c| pd.0.cells.get(r, l.phys(c)), &mut t);
    t[0]
}

/// The ring-switch message is uniform, so the value the verifier
/// derives from it, `V_field = v + Σ_{i≥1} t_i^{2^{-i}}`, is
/// padded (`docs/zk-lincheck.md` §2, `docs/zk-lincheck.md` §4.1):
/// the pad cells are uniform and `ζ` carries their inverse-Frobenius
/// sum, so `V_field = ζ`. One statement, several commitments; the
/// derived value is computed with the batch's λ, as the verifier does.
#[test]
fn the_orbit_message_is_uniform() {
    // One statement: one witness, one claim, one honest value.
    let pcs = crate::testing::pcs::<Hiding>(Grid::new(4, 4), 7, 4).unwrap();
    let plain = crate::testing::pcs::<morps_artifact::mode::Plain>(Grid::new(4, 4), 6, 4).unwrap();
    assert_eq!(pcs.grid(), plain.grid(), "one witness grid, two layouts");
    let n0 = 13 - LOG_PACKING;
    let mut fixed = SplitMix(0x5EA1_C0DE);
    let packed: Vec<F128> = (0..pcs.grid().packed_len()).map(|_| fixed.f128()).collect();
    let point: Vec<F128> = (0..n0).map(|_| fixed.f128()).collect();
    let weights: Vec<F128> = (0..PACKING).map(|_| fixed.f128()).collect();
    let value = honest_value(&pcs, &packed, &point, &weights);
    let claim = LinearClaim { point, weights, value };
    assert!(!value.is_zero(), "a value of zero would make V_field trivially so");

    // `V_field` as the verifier derives it: the batched value plus
    // the inverse-Frobenius sum of the proof's own `t`. A `fn` rather
    // than a closure because it runs on both layouts and a closure's
    // parameter type is fixed by its first call.
    fn v_field<M: Mode>(pcs: &Pcs<M>, claim: &LinearClaim, packed: &[F128], label: &'static [u8], seed: u64) -> (F128, F128) {
        let value = claim.value;
        let batch = one(pcs, claim);
        let mut rng = SplitMix(seed);
        let (commitment, pd) = pcs.commit(packed, ProverSeed::pinned(rng.word()));
        let (proof, log) = pcs.open_on(&pd, &commitment, &batch, label);

        pcs.verdict(&batch, &proof, &log, label).expect("verifies");

        // λ, replayed on a verifier standing where `verify_row_half`
        // starts: the first challenge after the cap and the values.
        // `v = w₁·value` for a batch of one, `w₁` its one application
        // coefficient.
        let (mut tl, _) = crate::testing::opening_verifier(pcs, label, Native, &log, &batch).expect("the cap");
        let lambda = *tl.challenge();
        let w1 = one_coefficient(pcs, lambda);
        (w1 * value + morps_artifact::leaf::orbit_check(&morps_cart::affine::Native, &proof.orbit), t_star_0(pcs, &batch, w1, &pd))
    }

    // **Plain**: no pad, no ζ, no field cell, so the derivation is
    // exactly `t*_0`, the unsent orbit value computed directly.
    let (derived, t0) = v_field(&plain, &claim, &packed, b"vfield-plain", 7);
    assert_eq!(derived, t0, "with no mask region V_field is the unhidden t*_0");

    // **Hiding**: `ζ`, a fresh uniform element per commitment.
    // Before R1′ every one of these was zero.
    let padded: Vec<F128> = [1u64, 2, 3, 4, 5].iter().map(|&s| v_field(&pcs, &claim, &packed, b"vfield-hiding", s).0).collect();
    assert!(padded.iter().all(|x| !x.is_zero()), "a trace-zero pad would leave V_field at zero: {padded:?}");
    assert!(padded.windows(2).any(|w| w[0] != w[1]), "V_field must not be constant across commitments: {padded:?}");
}

/// A level-shaped batch opens under both modes: a
/// row box of 8 `P`-rows committing 5, two `L`-rows of slot cells from
/// [`Pcs::regions`], and the level opening's species in its order
/// (`morps_snark`'s `pads::batch::opening_batch`): the evaluation claim (rank 1 over the
/// box plus its eval cell), a relation row of [`CellShape::Row`] cells,
/// and a block claim (an S7 field tensor over an aligned run of `L`-row
/// cells plus a field cell). `Pcs<Plain>` is the clear level's opening.
/// A lied value, a moved row coefficient and a moved tensor point are
/// refused.
#[test]
fn a_proof_shaped_batch_opens_in_both_modes() {
    fn case<M: Mode>() {
        let (cbits, log_domain) = (3, 7);
        let what = (if is_hiding::<M>() { "Hiding" } else { "Plain" }).to_string();
        let label: &'static [u8] = b"level-shaped";
        let mut rng = SplitMix(0x1E7E_5B1E);
        let pcs = crate::testing::pcs::<M>(Grid { p_rows: 1 << 3, committed: 5, l_rows: 2, log_wit_cols: cbits }, log_domain, 4)
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        let grid = pcs.grid();
        assert!(grid.committed < grid.p_rows, "{what}: the box has virtual rows");

        let mut regions = morps_core::cs::regions::Regions::for_grid(&pcs.grid());
        let slots = regions.elements(4); // the eval blinder, then row cells
        let (block, _) = regions.elements_aligned(4, 2); // the statement block
        let cell = |e: usize| e;
        assert!(cell(block.element(3)) < grid.rows() * grid.wit_cols(), "{what}: the block fits");

        // The region's 5 rows carry data; the box rows past them,
        // committed as pads or virtual, are zero.
        let mut packed: Vec<F128> = (0..pcs.grid().packed_len()).map(|_| rng.f128()).collect();
        let (_, v1) = grid.virtual_words();
        packed[5 * grid.wit_cols()..v1].fill(F128::ZERO);
        let (commitment, pd) = pcs.commit(&packed, ProverSeed::pinned(rng.word()));

        let n_pt = grid.log_wit_cols + grid.log_row_cube();
        let rho = rng.f128();
        let eval = Constraint::masked(
            (0..n_pt).map(|_| rng.f128()).collect(),
            (0..PACKING).map(|_| rng.f128()).collect(),
            &[(cell(slots.element(0)), rho)],
            F128::ZERO,
            &grid,
        )
        .expect("shape");
        let row = Constraint {
            rank1: None,
            cells: (1..4).map(|i| (cell(slots.element(i)), CellShape::Row, rng.f128())).collect(),
            value: F128::ZERO,
            tensors: Vec::new(),
        };
        let block_claim = Constraint {
            rank1: None,
            cells: vec![(cell(slots.element(1)), CellShape::Field, rng.f128())],
            value: F128::ZERO,
            tensors: vec![FieldTensor { first: cell(block.element(0)), point: vec![rng.f128(), rng.f128()], coeff: F128::ONE }],
        };
        let trivial = grid;
        let batch = [eval, row, block_claim];
        let vals = morps_core::cs::evaluate(&trivial, &packed, &batch).expect("a valid statement");
        let batch: Vec<Constraint> = batch.iter().zip(vals).map(|(c, v)| Constraint { value: v, ..c.clone() }).collect();

        let (proof, log) = pcs.open_on(&pd, &commitment, &batch, label);
        let verify = |cs: &[Constraint]| pcs.verdict(cs, &proof, &log, label);
        verify(&batch).unwrap_or_else(|e| panic!("{what}: {e}"));

        for i in 0..batch.len() {
            let mut bad = batch.clone();
            bad[i].value += F128::ONE;
            assert_eq!(verify(&bad), REJECT, "{what}: a wrong value on constraint {i}");
        }
        let mut bad = batch.clone();
        bad[1].cells[0].2 += F128::ONE;
        assert_eq!(verify(&bad), REJECT, "{what}: a moved row coefficient");
        let mut bad = batch.clone();
        bad[2].tensors[0].point[0] += F128::ONE;
        assert_eq!(verify(&bad), REJECT, "{what}: a moved tensor point");
    }
    case::<morps_artifact::mode::Plain>();
    case::<Hiding>();
}

/// Geometry validation: bad shapes are errors, not panics.
#[test]
fn zk_shape_errors() {
    let refused = |r: Result<ZkPcs, String>, why: &str| matches!(r, Err(e) if e.contains(why));
    assert!(refused(crate::testing::pcs::<Hiding>(Grid::new(1, 6), 6, 4), "need at least 2 witness rows"), "one row");
    assert!(
        refused(crate::testing::pcs::<Hiding>(Grid { p_rows: 4, committed: 5, l_rows: 0, log_wit_cols: 4 }, 6, 4), "do not fit a 4-row box"),
        "a box under its rows"
    );
    assert!(refused(crate::testing::pcs::<Hiding>(Grid::new(4, 4), 5, 4), "does not fit message length"), "domain below message");
    assert!(refused(crate::testing::pcs::<Hiding>(Grid::new(4, 4), 6, 0), "need at least one query"), "no queries");
}

/// **`reaches` prices every class it is handed** ([`ZkPcs::reaches`]):
/// a resolved shape reaches its target; one query fewer, the query grind
/// dropped, or the fold grind dropped each falls short in its own class.
/// The shape is an explicit geometry at a `2^16` domain over `2^10`
/// columns at a 120-bit target, above a BEEP fold round's 112 bits
/// (`docs/beep-opening.md` §6.4), so the resolved shape carries both
/// grinds and each drop bites.
#[test]
fn reaches_prices_every_class() {
    use morps_artifact::security::{Grind, Insecure};
    let shape = ZkShape::ligero(22, 5, 6, 16, 120.0).expect("the shape resolves");
    let pcs = ZkPcs::build(&shape.pcs_shape()).expect("the shape builds");
    assert_eq!(shape.log_domain, 16);
    let g = pcs.grind();
    assert!(g.query > 0 && g.fold > 0, "both grinds are needed here: {g:?}");
    pcs.reaches(shape.target, shape.eta).expect("the resolved PCS reaches its target");
    let short = |p: &ZkPcs| match p.reaches(shape.target, shape.eta) {
        Err(Insecure::Short { class, bits, target, .. }) => {
            assert!(bits < target);
            class
        }
        other => panic!("not a shortfall: {other:?}"),
    };
    let at = |s: PcsShape| ZkPcs::build(&s).expect("the shape builds");
    let s = pcs.shape().clone();
    assert_eq!(short(&at(PcsShape { n_queries: s.n_queries - 1, ..s.clone() })), "queries", "one query fewer");
    assert_eq!(short(&at(PcsShape { grind: Grind::new(0, g.fold), ..s.clone() })), "queries", "the query grind dropped");
    assert_eq!(short(&at(PcsShape { grind: Grind::new(g.query, 0), ..s })), "fold round", "the fold grind dropped");
}

mod cart {
    use crate::ligero::twist;
    use crate::shape::Shape;
    use crate::testing::{LIN_IDENTITY, identity_artifact, identity_hash};
    use morps_artifact::leaf::untwisted_duals_leaf;
    use morps_artifact::mode::Plain;
    use morps_cart::{AlignedBytes, Artifact};
    use morps_core::code::{ENCODER, encode_matrix_artifact};
    use morps_core::cs::Pcs as _;
    use morps_field::F128;
    use morps_field::PACKING;

    /// Commit for real, then check that the matrix the emitted file describes
    /// reproduces the committed codeword, every row and position, on
    /// [`crate::PlainPcs`], each row's message as the grid holds it.
    #[test]
    fn the_emitted_encoder_reproduces_the_committed_codeword() {
        let shape = Shape::<Plain>::ligero(22, 4, 2, 0, 100.0).unwrap();
        let pcs = crate::PlainPcs::build(&shape.pcs_shape()).unwrap();

        let mut rng = morps_core::testing::SplitMix(0x00CA_27F0);
        let packed: Vec<F128> = (0..pcs.grid().packed_len()).map(|_| rng.f128()).collect();
        let (_commitment, pd) = pcs.commit(&packed, morps_hash::prg::ProverSeed::pinned(rng.word()));

        let bytes = AlignedBytes::from_slice(&encode_matrix_artifact(shape.log_committed_cols() as u32, shape.log_domain as u32).unwrap());
        let a = Artifact::parse(&bytes).unwrap();
        let m = a.matrix(a.matrix_by_name(ENCODER).expect("named encoder")).unwrap();

        let (wit_cols, code_len) = (shape.wit_cols(), 1usize << shape.log_domain);
        assert_eq!((m.num_cols() as usize, m.num_rows() as usize), (wit_cols, code_len));
        let columns = pd.codeword_columns();
        for (row, msg) in packed.chunks(wit_cols).enumerate() {
            let got = m.apply(msg).unwrap();
            for pos in 0..code_len {
                assert_eq!(got[pos], columns[pos][row], "row {row}, position {pos}");
            }
        }
    }

    /// Every dimension moves the lifted identity's hash, and an identity that
    /// does not fit is refused.
    #[test]
    fn the_lifted_identity_hash_names_its_matrix() {
        let h = |i, r, c| identity_hash(i, r, c).unwrap();
        assert_ne!(h(2, 2, 10), h(1, 2, 10), "the inner size is in the identity");
        assert_ne!(h(2, 2, 10), h(2, 3, 10), "the row width is");
        assert_ne!(h(2, 2, 10), h(2, 2, 11), "the column width is");
        assert!(matches!(identity_artifact(3, 2, 10), Err(e) if e.contains("does not fit")), "an identity that does not fit");
        let bytes = AlignedBytes::from_slice(&identity_artifact(2, 2, 10).unwrap());
        let a = Artifact::parse(&bytes).unwrap();
        let m = a.matrix(a.matrix_by_name(LIN_IDENTITY).unwrap()).unwrap();
        assert_eq!((m.num_rows(), m.num_cols()), (4, 1024));
        for i in 0..4u64 {
            for j in 0..8u64 {
                let want = if i == j { morps_field::F128::ONE } else { morps_field::F128::ZERO };
                assert_eq!(m.entry(i, j), want, "({i},{j})");
            }
        }
    }

    /// `κ_i[w] = Σ_u β_u^∨·w_u^{2^i}` equals `Sq^i` of the untwisted map applied
    /// to `w` (`docs/zk-lincheck.md` §7.4).
    #[test]
    fn the_untwisted_map_and_a_frobenius_chain_are_kappa() {
        use morps_core::sym::Leaf;
        let mut rng = morps_core::testing::SplitMix(0x0CAB_1E17);
        for trial in 0..3 {
            let w: Vec<F128> = (0..PACKING).map(|_| rng.f128()).collect();
            let t = untwisted_duals_leaf().eval(&w);
            let kappa = twist::kappa_of(&w);
            for i in 0..PACKING {
                assert_eq!(t[i].frobenius(i as u32), kappa[i], "trial {trial}, i = {i}");
            }
        }
    }
}
