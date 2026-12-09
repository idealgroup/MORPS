//! Determinism of the trace domain over the opening — the completeness
//! check for its leaf census
//! (`docs/verifier-artifact.md` §7).
//!
//! Every proof-dependent quantity must reach a tape as an indexed node
//! (`Msg`, `Challenge`, `Input`, `Leaf`), never as a transcript-dependent
//! `Const`: two proofs of one statement shape must produce equal tapes.
//! When a relation folds a table host-side instead of through
//! [`Source::leaf`](morps_core::sym::Source::leaf), these tests fail.
//!
//! Scope note, mirroring the chain's determinism tests: these tapes are
//! *per-statement* — the dimensions are protocol constants; the
//! caller-supplied points enter as named `Input`s and the claimed sums as
//! wire messages.

use morps_core::F128;
use morps_core::channel::Verifier;
use morps_core::cs::Pcs as _;
use morps_core::cs::lift_batch;
use morps_core::sym::{Fixed, Native, assume_fixed};
use morps_core::testing::Xorshift;
use morps_core::trace::{Event, Tape, Trace, Traced};
use morps_core::transcript::Keyed;

// ------------------------------------------------------- the opening

/// One zk opening of a fixed statement, traced: the same witness and the
/// same claim under a different commitment randomness, so the root, `λ`,
/// `Ŝ`, the round pairs, `ū`, the nonce and the queried columns all
/// differ while the *statement* does not.
fn opening_tape(seed: u64, log_rows: usize) -> Tape {
    opening_tape_of(0x09E0_0001, 0x09E0_0001, seed, log_rows, batch_as_inputs).0
}

/// The same, with the witness — hence the claimed value — under the
/// caller's control, and that value returned. `lift` hands the batch to the
/// traced verifier: as tape inputs ([`batch_as_inputs`]), or as constants
/// ([`lift_batch`], `degree_audit`'s budget tape).
pub(crate) fn opening_tape_of(
    wit_seed: u64,
    claim_seed: u64,
    seed: u64,
    log_rows: usize,
    lift: impl FnOnce(&[morps_core::cs::Constraint], &mut Verifier<Trace>) -> Vec<morps_core::cs::Constraint<Fixed<Traced>>>,
) -> (Tape, F128) {
    use morps_core::cs::Constraint;
    use morps_core::cs::LinearClaim;
    use morps_core::testing::SplitMix;

    const M: usize = 13;
    let pcs = morps_pcs::testing::pcs::<morps_artifact::mode::Hiding>(morps_core::cs::Grid::new(1 << log_rows, M - 7 - log_rows), 7, 4).expect("shape");
    // The witness and the claim come off a fixed stream; only the
    // commitment randomness moves with `seed`.
    let mut wit = Xorshift(wit_seed);
    let packed: Vec<F128> = (0..pcs.grid().packed_len()).map(|_| wit.f128()).collect();
    let mut fixed = Xorshift(claim_seed);
    let point: Vec<F128> = (0..M - 7).map(|_| fixed.f128()).collect();
    let weights: Vec<F128> = (0..128).map(|_| fixed.f128()).collect();
    let probe = LinearClaim { point: point.clone(), weights: weights.clone(), value: F128::ZERO };
    let value = morps_core::cs::evaluate(&pcs.grid(), &packed, &[Constraint::linear(&probe, &pcs.grid()).expect("shape")]).expect("shape")[0];
    let claim = LinearClaim { point, weights, value };
    let batch = [Constraint::linear(&claim, &pcs.grid()).expect("shape")];

    let mut rng = SplitMix(seed);
    let (commitment, pd) = pcs.commit(&packed, morps_hash::prg::ProverSeed::pinned(rng.word()));
    // The opening on a test caller's transcript: the cap sent, the value
    // bound.
    let (mut tp, sampled) = morps_pcs::testing::opening_prover(&pcs, b"trace-opening", &commitment, &pd, &batch);
    let opened = pcs.open(&pd, &sampled, &batch, &[], &mut tp);

    // Native first: the proof verifies. Then the identical walk at the
    // recording domain — one `verify`, two domains.
    let (mut tn, cap) = morps_pcs::testing::opening_verifier(&pcs, b"trace-opening", Native, tp.log(), &batch).expect("the cap");
    pcs.verify(&cap, &lift_batch(&batch, &tn), &opened, &mut tn).expect("native verify");

    // Recorded on a keyed handle through `Pcs::verify_rows`, the same walk
    // from the opening's first message: the test caller's raw absorb (the
    // claimed values) has no event, so the recorder refuses one, and the
    // tape never held it. The row half alone: the query half is recorded
    // on a level's tape (`morps_snark::trace`).
    let opening = &tp.log()[32 * pcs.commitment_len()..];
    let mut tt = Verifier::keyed(Keyed::new(b"trace-opening", &[0u8; 32]), Trace::new(), morps_core::wire::ProofReader::new(opening));
    let sample = morps_core::cs::read_sample(pcs.sample_shape(), &mut tt).expect("the commitment's sample");
    let lifted = lift(&batch, &mut tt);
    pcs.verify_rows(&sample, &lifted, &mut tt).expect("traced verify");
    (tt.into_domain().take_tape(), value)
}

/// The batch with its statement data — each claimed value, rank-1 point
/// and slot weight — as the tape's inputs ([`Trace::input`]) rather than
/// constants: what the caller supplies to an interpreter as
/// `Instance::inputs`, so the tape is one per shape. Handed in: nothing
/// fixes them on the recording (`assume_fixed`).
fn batch_as_inputs(cs: &[morps_core::cs::Constraint], v: &mut Verifier<Trace>) -> Vec<morps_core::cs::Constraint<Fixed<Traced>>> {
    use morps_core::cs::{Constraint, Rank1};
    let dom = v.domain_mut();
    let batch: Vec<Constraint<Traced>> = cs
        .iter()
        .map(|c| Constraint {
            value: dom.input(c.value),
            rank1: c
                .rank1
                .as_ref()
                .map(|r| Rank1 { point: r.point.iter().map(|&x| dom.input(x)).collect(), weights: r.weights.iter().map(|&x| dom.input(x)).collect() }),
            cells: c.cells.iter().map(|(i, sh, a)| (*i, sh.clone(), dom.input(*a))).collect(),
            tensors: c
                .tensors
                .iter()
                .map(|t| morps_core::cs::FieldTensor { first: t.first, point: t.point.iter().map(|&x| dom.input(x)).collect(), coeff: dom.input(t.coeff) })
                .collect(),
        })
        .collect();
    batch.into_iter().map(|c| c.map(assume_fixed)).collect()
}

/// **Two openings, one statement shape ⇒ one tape.** The PCS verifier is
/// the domain-generic `verify_rows` (`docs/pcs-interface.md` §6), so this is
/// the leaf census of the opening: anything it folded host-side out of `λ`,
/// `r''`, `α` or the position squeezes would enter as a transcript-dependent
/// `Const` and split the two tapes.
///
/// Scope, as for the tapes above: *per shape*. The claimed values are
/// statement data the caller supplies as the tape's inputs, so they do
/// not reach the tape at all —
/// `an_openings_tape_does_not_depend_on_the_claimed_value` is that half;
/// what varies between *these* two runs is everything the *proof*
/// carries.
#[test]
fn opening_tape_is_per_shape() {
    let a = opening_tape(0x09E0_0001, 2);
    let b = opening_tape(0xC0FF_EE02, 2);
    assert_eq!(a, b, "a transcript-dependent constant escaped into the tape");

    // The census: nothing of the ring switch is behind a leaf — the
    // F₂-linear derivation `V_bits = Σ_i t_i^{2^{-i}}` and the eq table at
    // `r''` whose 128 entries batch `μ̃(ξ)`'s species are formulas, the
    // tape's nodes, and `μ̃(ξ)` itself is arithmetic, species by species, in
    // the verifier's own domain (`morps_pcs::ligero::mu`). `ũ(ξ)` is one `pcs.row_mle` call whose
    // context is the proof's `ū`. The rank-1 species'
    // `κ_i[w] = Σ_u β_u^∨·w_u^{2^i}` is one `core.linear_map` call on the
    // fixed matrix `pcs.untwisted_duals` followed by `Sq^i`, **one call
    // per rank-1 constraint**, and this statement has one.
    let ids: Vec<&str> = a.calls.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(ids, vec!["pcs.row_mle", "core.linear_map"], "the opening's leaf census, in call order");
    // One relation: the terminal. It is `emit`ted, so it is a check node
    // here and a row in a masking meaning. **The orbit derivation is not emitted**
    // (`docs/zk-lincheck.md` §3.2): its value is the batch's bit part,
    // from which the verifier derives the field part
    // `V_field = v + V_bits` and raises the residual claim by it.
    assert_eq!(a.checks.len(), 1, "one check per emitted relation");
    // **One matrix, and it is a setup constant.** The opening consumes
    // no *committed* matrix — the constraint system is statement data
    // (its points are the caller's challenges) and the queried columns
    // are per-proof, so neither can be pinned by content hash
    // (`docs/matrix-catalog.md` §1). What the table holds
    // is `pcs.untwisted_duals`, the terminal weight's one constant map,
    // named by the `core.linear_map` call above and interned once
    // however many calls want it.
    assert_eq!(a.matrices, vec![morps_artifact::leaf::untwisted_duals_hash()], "the opening's one constant matrix, by content hash");
    let named: Vec<usize> = a.calls.iter().enumerate().filter(|(_, c)| c.matrix.is_some()).map(|(i, _)| i).collect();
    for i in &named {
        assert_eq!(a.calls[*i].id, "core.linear_map");
        assert_eq!(a.calls[*i].matrix, Some(0));
    }
    assert_eq!(named.len(), 1, "one rank-1 constraint, one map call");
    // Every message of an opening is read **clear**: the mask is in the
    // committed grid, so no message carries a blinder, and a masked
    // interpretation of this tape allocates none
    // (`docs/verifier-artifact-format.md` §3, kind 6). A `ReadMsg` here would be a
    // blinder slot the prover never committed.
    let clear = a.reads().filter(|e| matches!(e, Event::ReadClear { .. })).count();
    assert!(clear > 0, "the opening reads its messages");
    assert!(!a.reads().any(|e| matches!(e, Event::ReadMsg { .. })), "an opening's message was recorded as blinded");

    // A different geometry is a different shape, and says so.
    let c = opening_tape(0x09E0_0001, 3);
    assert_ne!(a, c, "ν is part of the shape");
}

/// **An opening verifies in the padded meaning, and every relation it
/// states is a constant.**
///
/// The opening's two readings, checked where they meet
/// (`docs/verifier-artifact-format.md` §3, §9). The messages are read clear
/// (`Source::clear_message`), so the padded meaning allocates no pad for
/// them; the claimed values arrive **in the domain**
/// (`ConstraintSource::value`, generic in its value ring) rather than as
/// numbers the verifier lifts. Together that makes a padded run of an
/// opening produce rows with no slots at all — which is what "an opening's
/// messages carry no pad" means when it is a property of the code rather
/// than a sentence in a document (`docs/zk-pads.md` §14 U18).
///
/// A row with a slot here would be a pad cell the prover never committed.
#[test]
fn an_openings_padded_relations_carry_no_pad() {
    use morps_core::cs::Constraint;
    use morps_core::cs::LinearClaim;
    use morps_core::sym::{Padded, Unit};
    use morps_core::testing::SplitMix;

    const M: usize = 13;
    let pcs = morps_pcs::testing::pcs::<morps_artifact::mode::Hiding>(morps_core::cs::Grid::new(1 << 2, M - 7 - 2), 7, 4).expect("shape");
    let mut fixed = Xorshift(0x09E0_0001);
    let packed: Vec<F128> = (0..pcs.grid().packed_len()).map(|_| fixed.f128()).collect();
    let point: Vec<F128> = (0..M - 7).map(|_| fixed.f128()).collect();
    let weights: Vec<F128> = (0..128).map(|_| fixed.f128()).collect();
    let probe = LinearClaim { point: point.clone(), weights: weights.clone(), value: F128::ZERO };
    let value = morps_core::cs::evaluate(&pcs.grid(), &packed, &[Constraint::linear(&probe, &pcs.grid()).expect("shape")]).expect("shape")[0];
    let claim = LinearClaim { point, weights, value };
    let batch = [Constraint::linear(&claim, &pcs.grid()).expect("shape")];

    let mut rng = SplitMix(0x09E0_0002);
    let (commitment, pd) = pcs.commit(&packed, morps_hash::prg::ProverSeed::pinned(rng.word()));
    let (mut tp, sampled) = morps_pcs::testing::opening_prover(&pcs, b"masked-opening", &commitment, &pd, &batch);
    let opened = pcs.open(&pd, &sampled, &batch, &[], &mut tp);

    let (mut tm, cap) = morps_pcs::testing::opening_verifier(&pcs, b"masked-opening", Padded::<F128, Unit>::at_scale(), tp.log(), &batch).expect("the cap");
    pcs.verify(&cap, &lift_batch(&batch, &tm), &opened, &mut tm).expect("masked verify");
    let rows = tm.into_domain().take_rows();

    // Not vacuous: the walk reached every relation the tape records
    // (`opening_tape_is_per_shape`), so the messages really were read. The
    // terminal is the one: the query half's checks are tables, decided on
    // public values, which emit no row.
    assert_eq!(rows.len(), 1, "one row per emitted relation");
    for (i, row) in rows.iter().enumerate() {
        assert!(row.linear_part().is_empty(), "relation {i} names {:?}: an opening's messages carry no pad", row.linear_part());
        assert_eq!(*row.constant_part(), F128::ZERO, "relation {i} must hold");
    }
}

/// **One shape, one artifact — whatever the claim says.**
///
/// Two openings of the same geometry whose *claimed value* differs
/// trace to the same tape and the same bytes. The header that binds the
/// values is a raw absorb `verify` makes before the opening, which no
/// event records, and the verifier's arithmetic takes each value as a
/// tape input ([`batch_as_inputs`]). Lifted as `Const` nodes instead, a
/// proof of a different value would be a different artifact — one
/// recursive circuit per claimed value, and by `Node`'s own rule an
/// escaped precomputation (`docs/recursion.md` §11).
///
/// The sister pin `opening_tape_is_per_shape` varies the commitment
/// randomness and holds the statement fixed; this one does the reverse,
/// which is the half that was missing.
#[test]
fn an_openings_tape_does_not_depend_on_the_claimed_value() {
    // The claim's point and weights vary too, not only its value: the
    // verifier's arithmetic names them as operands, so a lifted constant
    // per coordinate would put the whole claim into the tape. They are inputs
    // instead, which is what keeps this an artifact per *shape*.
    let (a, va) = opening_tape_of(0x1111_1111, 0x3333_3333, 0x5EED_0101, 2, batch_as_inputs);
    let (b, vb) = opening_tape_of(0x2222_2222, 0x4444_4444, 0x5EED_0101, 2, batch_as_inputs);
    assert_ne!(va, vb, "not vacuous: the two statements claim different values");
    assert_eq!(a, b, "the claimed value must not reach the tape");
    assert_eq!(morps_core::artifact::encode_tape(&a), morps_core::artifact::encode_tape(&b), "nor the artifact's bytes");
    // And the header is a raw absorb, not an event: the first thing the
    // opening does is squeeze `λ`.
    assert_eq!(a.schedule()[0], Event::Squeeze, "λ is the first event");
}
