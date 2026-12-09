//! **The selector sumcheck welded to the chain** (`docs/hash-layout.md`
//! §7.1 into `docs/global-circuit.md` §3 rows S1–S2): a batch of region
//! claims on the `Hashes` table reduces to one `(r, W, gamma)` entry,
//! and the Keccak chain runs from it on the same transcript — with the
//! weight carried as the **terms** the selector landed
//! (`select::WeightTerm`s) rather than as 4,096 cells.
//!
//! The two sides are the same object seen twice. `HashTables`' `Y` is
//! `Keccak-f` of every instance of the padded axis; the chain's `yout`
//! is the same permutation of the same states, so the first assertion
//! here is that the two tables agree word for word. Everything after it
//! is one transcript: bind, select, chain, and one claim on `x_wit` that
//! the committed inputs answer.
//!
//! The second half of the file runs the **whole** level statement's
//! region half — `docs/selector-level.md` §3's eight phases — through
//! [`morps_iop::keccak::region::pipeline`], which is one prover function and
//! one verifier function. The phase-by-phase plumbing these tests used
//! to spell out is that module's body now.

use morps_core::channel::{ClaimedSum, Message, Prover, Verifier};
use morps_core::claim::MapVal;
use morps_core::mle::eval_bits;
use morps_core::sym::{Domain, Fixed as Fx, Native, Plain};
use morps_core::testing::SplitMix;
use morps_core::wire::ProofReader;
use morps_core::{F128, VerifyError};

use morps_iop::keccak::chain::{ChainClaim, KeccakTables, Landing, Riding, RidingIn, Stored, build_tables, prove_chain_with, run_chain_weighted_restated};
use morps_iop::keccak::classes::{LEAVES, PATH_NODES};
use morps_iop::keccak::layout::{STATE_VARS, expand_packed_plain};
use morps_iop::keccak::prover::WitnessClaims;
use morps_iop::keccak::region::bind;
use morps_iop::keccak::region::fixed::{FixedVector, check_contractions, specs, vectors};
use morps_iop::keccak::region::fixtures::{
    Workload, claim_set, duplex_fold_workload_with, duplex_workload, duplex_workload_with, duplex_workload_with_nonce, grind_holds, workload_with,
};
use morps_iop::keccak::region::layout::{HashLayout, Reads, Side, TileId};
use morps_iop::keccak::region::opening::DUPLEX_LABEL;
use morps_iop::keccak::region::pipeline::{self, Params, PipelineOut, Reached, Sets, Witness};
use morps_iop::keccak::region::select::{Carried, InstanceFactor, Landed, TableClaim, contract, pieces, prove_select, run_select};
use morps_iop::keccak::region::split::XClaim;
use morps_iop::keccak::region::tables::{ClaimSet, HashTables};
use morps_iop::keccak::{Lane, State};

/// Where a false incoming claim surfaces: the chain's output layer, its
/// one relation.
const OUTPUT_LAYER: VerifyError = VerifyError::Reject { at: "output layer", index: 0 };
/// Where a false `X` claim surfaces: phase 4b's `scale·u = value`.
const X_CLAIM: VerifyError = VerifyError::Reject { at: "the split's X claim", index: 0 };
/// The selector's honest check refusing a landed `gamma`.
const SELECT: VerifyError = VerifyError::Reject { at: "select", index: 0 };
/// The split's own check of a landed `X` claim against the tables.
const SPLIT: VerifyError = VerifyError::Reject { at: "split", index: 0 };
/// The duplex fixture's zero claims by name: the query nonce's high half and
/// the grind's four bits, and the ground rounds' nonces and grind bits.
const NONCE: &str = "class 2 zero bits 320..384";
const GRIND: &str = "class 2 zero on Hashes bits 64..68";
const FOLD_NONCE: &str = "class 2 zero bits 576..640";
const FOLD_GRIND: &str = "class 2 zero on Hashes bits 192..195";

/// The three `Side::Hashes` regions a claim set can hold on every layout
/// (`region::fixtures::expressible` — `PCS.Cols` and `PCS.Caps` joined
/// it when the merged message format stopped their item runs wrapping a
/// block, `Path.Children` when it replaced `merkle.child`). `PCS.Sel` is
/// the fourth on a layout carrying the opening's runs ([`opening_set`]).
fn hashes_regions(r: &Reads) -> [TileId; 3] {
    [r.node_digest, r.node_child, r.duplex_challenges]
}

/// The five `Side::Preimages` regions a `Preimages` batch can hold on
/// every layout; `PCS.Row` is the sixth on one carrying the opening's
/// runs.
fn preimages_regions(r: &Reads) -> [TileId; 5] {
    [r.node_left, r.node_right, r.duplex_msgs, r.payload, r.cap]
}

// ------------------------------------------ the caller's binding phase
//
// The obligation the selector's header puts on its caller: one
// `ClaimedSum` per claim, sent before `λ` is squeezed. The selector
// absorbs no claim value itself. `region::bind` is the phase; the two
// wrappers below are this file's names for it.

/// The chain's `Native` run from a selector-landed claim, its state
/// weight carried as the terms that define it (`select::Landed`): the
/// witness claim.
fn verify_terms(nu: usize, tau_h: &[Fx<F128>], terms: &Landed<Fx<F128>>, gamma: Fx<F128>, v: &mut Verifier<Native>) -> Result<(Vec<F128>, F128), VerifyError> {
    run_chain_weighted_restated(v, nu, tau_h, terms, gamma, &WitnessClaims::none(), RidingIn::none(&morps_iop::keccak::live::Live::ones(1, nu)))
        .map(|run| (run.out.landing.point.read_out(), *run.out.landing.leaf))
}

/// `n` bound values, read back off the stream at the same transcript
/// position.
fn read_values<D: Domain>(v: &mut Verifier<D>, n: usize) -> Vec<D::Val> {
    bind::read_values(v, n).expect("the claims replay")
}

/// The set a verifier batches: its values read back off the stream, the
/// set's own regions and points lifted.
fn bind_verifier<D: Domain>(v: &mut Verifier<D>, set: &ClaimSet) -> ClaimSet<D::Val> {
    let read = read_values(v, set.claims.len());
    bind::read_set(v, set, &read)
}

/// Both expressible `Hashes` regions, claimed at their own random points.
fn hashes_set(w: &Workload, seed: u64) -> ClaimSet {
    claim_set(&w.tables, Side::Hashes, &hashes_regions(&w.tables.layout.groups[0].reads), seed)
}

/// All four expressible `Preimages` regions.
fn preimages_set(w: &Workload, seed: u64) -> ClaimSet {
    claim_set(&w.tables, Side::Preimages, &preimages_regions(&w.tables.layout.groups[0].reads), seed)
}

/// The chain side's layer tables over the workload's axis, built whole
/// ([`build_tables`]): every instance's 25 round states, pads included.
fn ktables(w: &Workload) -> KeccakTables {
    let rounds: Vec<Vec<State>> = w.inputs.iter().map(|&s| morps_iop::keccak::witness::round_states(s)).collect();
    build_tables(&rounds)
}

/// The prover's half of the pipeline on one transcript: bind, select,
/// chain. Returns the log, the byte offset of the selector's first round
/// as the recorded prover sent it, the landed claim and the chain's output.
fn prove(label: &[u8], w: &Workload, bound: &ClaimSet, proved: &ClaimSet) -> (Vec<u8>, usize, TableClaim, morps_iop::keccak::chain::ChainOutput) {
    let mut p = Prover::new(label, Plain);
    bind::bind_set(&mut p, bound);
    let start = p.log().len();
    let (red, sent) = morps_core::testing::tamper::record(|| prove_select(&mut p, &w.tables, proved, &[]));
    let first_round = start + sent.locator().locate(morps_core::channel::RoundPair::TAG, 0).expect("the selector's first round");
    let out = prove_chain_with(
        &mut Stored(&ktables(w)),
        &WitnessClaims::none(),
        &mut Riding::none(),
        w.nu,
        w.ell,
        ChainClaim { tau_h: &red.r, v: &red.weight_table(), gamma: red.gamma, live: &morps_iop::keccak::live::Live::ones(1, w.nu) },
        &mut p,
    );
    (p.log().to_vec(), first_round, red, out)
}

// -------------------------------------------------------------- tests

/// **The two `Y` tables are one object.** `HashTables`' `Hashes` side is
/// `Keccak-f` of the padded input axis; the chain's `yout` is `A_24` of
/// the same states with the ghost words cleared. If these ever diverge
/// the weld is meaningless, however well the sumchecks compose.
#[test]
fn the_region_tables_y_is_the_chains_yout() {
    let w = duplex_workload();
    let kt = ktables(&w);
    assert_eq!(w.tables.layout.bits, w.nu + STATE_VARS);
    assert_eq!(kt.yout.len(), (1 << w.nu) * morps_iop::keccak::layout::BLOCK_WORDS);
    assert_eq!(w.tables.side_dense(Side::Hashes), kt.yout[..], "Y is yout");
}

/// **Honest, end to end.** Region claims on `Y` → the selector sumcheck
/// → the chain, one transcript, the verifier carrying the weight as
/// its terms. The chain's terminal claim is the true claim on
/// the committed inputs, read back off `x_wit` by the chain's own
/// convention: `x_wit` is packed raw (25 real lanes a block), so the
/// evaluation is over its plain expansion at `nu + 12` coordinates.
#[test]
fn select_then_chain() {
    let w = duplex_workload();
    let set = hashes_set(&w, 0x5E1EC7);
    set.verify_against(&w.tables).expect("the set is honest");

    let (stream, _, red, out) = prove(b"select-chain", &w, &set, &set);
    red.check(&w.tables).expect("the landed claim is true of the tables");

    let mut v = Verifier::new(b"select-chain", Native, ProofReader::new(&stream));
    let vset = bind_verifier(&mut v, &set);
    let redv = run_select(&mut v, &w.tables.layout, &vset, &[]).expect("select verifies");
    assert_eq!(red, redv.read_out(), "the two sides land on the same claim");

    let (wit_point, wit_claim) =
        verify_terms(w.nu, &redv.r, &Landed::new(redv.terms.clone()), redv.gamma, &mut v).expect("the chain runs from the landed terms");
    assert_eq!(wit_point, out.wit_point);
    assert_eq!(wit_claim, out.wit_claim);

    let direct = eval_bits(&expand_packed_plain(&ktables(&w).xwit), w.nu + STATE_VARS, &wit_point);
    assert_eq!(wit_claim, direct, "the pipeline missed the true x_wit claim");
}

/// **`Path.Children`, the one lifted tile, on its own**: an honest claim
/// lands and the chain takes it; a claim that read one bit moved is
/// refused at the chain's output layer.
///
/// Two moves, because a lifted tile can be wrong in two ways. **A moved
/// bit** — the tile's bit vector with one real bit flipped, at level 1
/// where the lift reads node `(0, q)`, the class's first instances.
/// **The unlifted read** — `Path.Hashes` at the same point, which is the
/// same digests one level early: what the tile would claim if the lift
/// were dropped. Both bind their false value, the prover proves the true
/// sums, and the verifier lands on a `γ` the chain refutes.
#[test]
fn a_path_children_claim_lands_and_a_moved_bit_is_caught() {
    let w = duplex_workload();
    let layout = &w.tables.layout;
    let region = layout.groups[0].reads.node_child;
    assert_ne!(layout.lift(region).unwrap(), 0, "the tile is lifted");
    let set = claim_set(&w.tables, Side::Hashes, &[region], 0xC41D);
    set.verify_against(&w.tables).expect("the claim is honest");
    let rho = set.claims[0].point.clone();

    let (stream, _, red, out) = prove(b"select-children", &w, &set, &set);
    red.check(&w.tables).expect("the landed claim is true of the tables");
    let mut v = Verifier::new(b"select-children", Native, ProofReader::new(&stream));
    let vset = bind_verifier(&mut v, &set);
    let redv = run_select(&mut v, layout, &vset, &[]).expect("select verifies");
    assert_eq!(red, redv.read_out(), "the two sides land on the same claim");
    let (_, wit_claim) = verify_terms(w.nu, &redv.r, &Landed::new(redv.terms.clone()), redv.gamma, &mut v).expect("the chain runs from the landed terms");
    assert_eq!(wit_claim, out.wit_claim);

    // The moved values: one real bit flipped (bit 5 of level 1, query 1),
    // and the unlifted read.
    let local = layout.local_bits(region).unwrap();
    let mut bits = w.tables.bits(region).unwrap();
    let flip = 5 | (1 << 8) | (1 << (8 + layout.groups[0].dims().log_levels as usize));
    assert!(layout.cells(region).unwrap()[flip] != usize::MAX, "a real cell of the tile");
    bits.flip(flip);
    let flipped = eval_bits(bits.words(), local, &rho);
    let unlifted = w.tables.claim(w.tables.layout.groups[0].reads.node_digest, &rho).unwrap().value;
    for (what, value) in [("a moved bit", flipped), ("the unlifted read", unlifted)] {
        assert_ne!(value, set.claims[0].value, "{what} changes the claim");
        let mut bad = set.clone();
        bad.claims[0].value = value;
        let (stream, _, _, _) = prove(b"select-children-bad", &w, &bad, &set);
        let mut v = Verifier::new(b"select-children-bad", Native, ProofReader::new(&stream));
        let vset = bind_verifier(&mut v, &bad);
        let redv = run_select(&mut v, layout, &vset, &[]).expect("the wire replays");
        assert_eq!(redv.read_out().check(&w.tables), Err(SELECT), "{what}");
        let err = verify_terms(w.nu, &redv.r, &Landed::new(redv.terms.clone()), redv.gamma, &mut v).expect_err("a false Path.Children claim must not verify");
        assert_eq!(err, OUTPUT_LAYER, "{what}: {err}");
    }
}

/// **A false region claim.** Both sides bind the altered value — the
/// transcripts stay in step — and the prover proves the *true* sums, so
/// the selector lands the verifier on a `gamma` the tables refute. That
/// false `gamma` is the chain's incoming claim, and the chain's output
/// layer is the first thing to state an identity about it: the run fails
/// there rather than reaching the witness claim at all.
#[test]
fn an_altered_region_claim_is_rejected_by_the_chains_output_layer() {
    let w = duplex_workload();
    let set = hashes_set(&w, 0xBAD1);
    let mut bad = set.clone();
    bad.claims[0].value += F128::ONE;

    let (stream, _, _, _) = prove(b"select-bad-claim", &w, &bad, &set);

    let mut v = Verifier::new(b"select-bad-claim", Native, ProofReader::new(&stream));
    let vset = bind_verifier(&mut v, &bad);
    let redv = run_select(&mut v, &w.tables.layout, &vset, &[]).expect("the wire replays");
    assert_eq!(redv.read_out().check(&w.tables), Err(SELECT));

    let err = verify_terms(w.nu, &redv.r, &Landed::new(redv.terms.clone()), redv.gamma, &mut v).expect_err("a false entry must not verify");
    assert_eq!(err, OUTPUT_LAYER, "{err}");
}

/// **A tampered selector round.** The walker accepts any pair of field
/// elements — recovery is division-free — so nothing rejects on the
/// selector's own wire. What the tamper does is move the transcript:
/// the altered message is absorbed, so every challenge after it diverges
/// from the prover's, the reduction lands somewhere else, and the chain
/// replays against challenges its proof was never built for. It fails at
/// the output layer for the same reason the false claim does.
#[test]
fn a_tampered_selector_round_is_rejected_by_the_chain() {
    let w = duplex_workload();
    let set = hashes_set(&w, 0xBAD2);
    let (stream, first_round, honest, _) = prove(b"select-bad-round", &w, &set, &set);
    honest.check(&w.tables).expect("the honest run lands");
    let stream = crate::support::moved_at(&stream, first_round, 1);

    let mut v = Verifier::new(b"select-bad-round", Native, ProofReader::new(&stream));
    let vset = bind_verifier(&mut v, &set);
    let redv = run_select(&mut v, &w.tables.layout, &vset, &[]).expect("the walker accepts any pair of field elements");
    assert_ne!(redv.r, honest.r, "the tamper moved the transcript");

    let err = verify_terms(w.nu, &redv.r, &Landed::new(redv.terms.clone()), redv.gamma, &mut v).expect_err("a tampered round must not verify");
    assert_eq!(err, OUTPUT_LAYER, "{err}");
}

/// **Arithmetizable later.** The whole weld — the caller's binding, the
/// selector and the chain under the landed terms — runs in a recording
/// domain: every closed form the terms path adds is Arith arithmetic on
/// values already in the domain, so the tape closes. The claim values
/// and the region points enter as named inputs, and the witness claim
/// leaves as an output.
///
/// It runs [`run_chain_weighted_restated`] in the recording domain rather than
/// at `Native`, as [`verify_terms`] does for the tests above. The accumulation's
/// terminal is the map's leaf, which a recording domain records as a
/// call and a native one evaluates; it leaves as a claim rather than as
/// an identity discharged here.
#[test]
fn the_weld_records() {
    use morps_core::trace::Trace;

    let w = duplex_workload();
    let set = hashes_set(&w, 0x7ACE);
    let (stream, _, _, _) = prove(b"select-trace", &w, &set, &set);

    let mut tt = Verifier::new(b"select-trace", Trace::new(), ProofReader::new(&stream));
    let vset = bind_verifier(&mut tt, &set);
    let redv = run_select(&mut tt, &w.tables.layout, &vset, &[]).expect("traced select");
    let Landing { point: wit_point, leaf: wit_claim } = run_chain_weighted_restated(
        &mut tt,
        w.nu,
        &redv.r,
        &Landed::new(redv.terms.clone()),
        redv.gamma,
        &WitnessClaims::none(),
        RidingIn::none(&morps_iop::keccak::live::Live::ones(1, w.nu)),
    )
    .expect("traced chain from the landed terms")
    .out
    .landing;
    let dom = tt.domain_mut();
    dom.output(&wit_claim);
    for c in &wit_point {
        dom.output(c);
    }
    let tape = tt.into_domain().take_tape();
    assert!(tape.reads().next().is_some(), "the weld recorded no transcript");
    assert!(!tape.checks.is_empty(), "the chain's terminals recorded no relation");
    assert_eq!(tape.outputs.len(), 1 + w.nu + STATE_VARS);
}

// ------------------------------------------------- the whole pipeline
//
// `region::pipeline` is the eight phases of `docs/selector-level.md` §3
// as one prover function and one verifier function, which these tests
// call.
//
// The pipeline takes **valued** claims and binds none of them: every
// claim's value is bound by the consumer that makes it
// (`morps_snark::recursion::consumer`). This file is its own consumer. It states its
// claims at seeded points and binds their values in one phase before the
// pipeline, the `Preimages` side's then the `Hashes` side's — which is
// where a tamper test moves a value.

/// **Whether the run carries `region::fixed`'s claims, and whose values
/// the prover proves.**
///
/// `On` is the pipeline: both sides state the shape's constants.
/// `ProverHonest` gives the prover the honest contraction of its own
/// tables instead, so a *corrupted witness* does not trip the prover's
/// own terminal identity (a debug assertion, and a prover bug) and the
/// disagreement reaches the verifier, which is where the test wants it —
/// the same device as `bound` versus `proved` below, and both go through
/// [`pipeline::prove_pipeline_with`]'s one hook.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fixed {
    On,
    ProverHonest,
}

/// **The honest contraction of the tables against a carried claim** —
/// `Σ_h f(h)·⟨W, Preimages_h⟩`, the number `Carried::check` compares its
/// value to.
fn honest_value(t: &HashTables, c: &Carried) -> F128 {
    let f = match &c.factor {
        InstanceFactor::Accessor { high, rho } => high.table(rho),
        InstanceFactor::Lifted { .. } | InstanceFactor::Successor { .. } => {
            panic!("a fixed claim carries a box, not a shift")
        }
    };
    contract(t, c.side, &f, &pieces(&c.terms))
}

/// The fixed claims that are **false** of the tables, by spec name.
fn failing_fixed(t: &HashTables, claims: &[Carried]) -> Vec<String> {
    specs(&t.layout).iter().zip(claims).filter(|(_, c)| c.check(t).is_err()).map(|(s, _)| s.name()).collect()
}

/// The run's public parameters: one matrix, one folded matrix, the
/// vectors from zero.
fn params() -> Params {
    Params::default()
}

/// The two sides' batches, as the consumers state them.
fn sets<'a>(p: &'a ClaimSet, h: &'a ClaimSet) -> Sets<'a> {
    Sets { preimages: p, hashes: h }
}

/// **One run's wire**: this file's consumer's values, then the
/// pipeline's.
struct Run {
    /// The prover's log: the values this file's consumer bound — the
    /// `Preimages` claims', then the `Hashes` claims', in batching order —
    /// then the pipeline's messages: what the verifier reads.
    stream: Vec<u8>,
}

/// **The prover's half of the whole pipeline**: this file's consumer,
/// then one call.
///
/// `pbound` is what the consumer binds and `pproved` what the pipeline
/// proves. The two differ in a tamper test: a false value is bound
/// while the prover stays honest about its own tables, which a prover
/// handed a false claim would not be (it trips its own terminal
/// identity, a debug assertion).
fn prove_run(label: &[u8], w: &Workload, pbound: &ClaimSet, pproved: &ClaimSet, hset: &ClaimSet, fixed: Fixed) -> (Run, PipelineOut<F128>) {
    let file = vectors(&w.tables.layout);
    let wit = Witness { tables: &w.tables, ell: w.ell, file: &file };
    let mut p = Prover::new(label, Plain);
    // The consumer's phase: its values, before the pipeline squeezes
    // anything.
    let values: Vec<F128> = pbound.claims.iter().chain(&hset.claims).map(|c| c.value).collect();
    bind::bind_values(&mut p, &values);
    let out = pipeline::prove_pipeline_with(
        &mut p,
        &wit,
        &sets(pproved, hset),
        &params(),
        // Nothing rides: this file's runs are not inside a level.
        &mut Riding::none(),
        &mut |carried| {
            if fixed == Fixed::ProverHonest {
                for x in carried.iter_mut() {
                    x.value = honest_value(&w.tables, x);
                }
            }
        },
    );
    (Run { stream: p.log().to_vec() }, out)
}

/// [`prove_run`] at [`Fixed::On`], honest, recorded: where each message of
/// its stream sits, its segments the prover's phase marks.
fn prove_run_located(label: &[u8], w: &Workload, pset: &ClaimSet, hset: &ClaimSet) -> (Run, PipelineOut<F128>, morps_core::wire::Locator) {
    let ((run, out), sent) = morps_core::testing::tamper::record(|| prove_run(label, w, pset, pset, hset, Fixed::On));
    (run, out, sent.locator())
}

/// The byte offset of the `j`-th message of `tag` the phase `mark` opens
/// sent.
fn sent_at(loc: &morps_core::wire::Locator, mark: &str, tag: u8, j: usize) -> usize {
    loc.locate_in(mark, tag, j).unwrap_or_else(|| panic!("{mark} sent no message {j} of {tag:#04x}"))
}

/// The verifier's half, in whichever domain the caller opened: one call
/// too, with the phases' landed claims left in `reached` whether or not
/// it finishes.
fn run_run<D: Domain>(
    v: &mut Verifier<D>,
    w: &Workload,
    pset: &ClaimSet,
    hset: &ClaimSet,
    _fixed: Fixed,
    reached: &mut Reached<D::Val>,
) -> Result<PipelineOut<D::Val>, VerifyError> {
    // The verifier's vectors are the shape's, whatever file the prover
    // held: its leaves are its own (`docs/transcript.md` rule 3).
    run_with(v, w, &vectors(&w.tables.layout), pset, hset, reached)
}

/// [`run_run`] with the verifier holding `file` for the deferred
/// vectors' leaves.
fn run_with<D: Domain>(
    v: &mut Verifier<D>,
    w: &Workload,
    file: &[FixedVector],
    pset: &ClaimSet,
    hset: &ClaimSet,
    reached: &mut Reached<D::Val>,
) -> Result<PipelineOut<D::Val>, VerifyError> {
    // The consumer's phase, read back. The points here are **chosen**,
    // not squeezed: every test in this file states its claims at seeded
    // points and then moves a value, a round or a file under them. So
    // they enter the verifier lifted, and the values are the wire's. A
    // *level*'s consumers squeeze their points instead
    // (`morps_snark::recursion::consumer`), which is the one thing a stand-in can do
    // that is sound.
    let read = read_values(v, pset.claims.len() + hset.claims.len());
    let (rp, rh) = read.split_at(pset.claims.len());
    let (lp, lh) = (bind::read_set(v, pset, rp), bind::read_set(v, hset, rh));
    pipeline::run_pipeline(
        v,
        &w.tables.layout,
        file,
        &Sets { preimages: &lp, hashes: &lh },
        &params(),
        RidingIn::none(&morps_iop::keccak::live::Live::ones_of(&w.tables.layout.lay)),
        reached,
    )
}

/// **The split's `X` claim a verifier lands on for `proof`**, read off
/// [`Reached`]. It does not leave the run as a claim row of its own —
/// phase 4b discharges it and the chain's witness layer carries it — so
/// a test that wants the honest claim runs the verifier on the honest
/// proof and takes what the split landed.
fn landed_x(label: &[u8], w: &Workload, pset: &ClaimSet, hset: &ClaimSet, proof: &Run) -> XClaim {
    let mut v = Verifier::new(label, Native, ProofReader::new(&proof.stream));
    let mut reached = Reached::default();
    let _ = run_run(&mut v, w, pset, hset, Fixed::On, &mut reached);
    let reached = reached.read_out();
    reached.x.expect("the split landed a claim")
}

/// **Honest, end to end, through the whole pipeline.** `Preimages`
/// claims → the fixed-bytes claims → selector → split → the `X` half,
/// sent unscaled and carried by the chain's witness layer, and the `Y`
/// half carried into the next `Hashes` batch → selector → chain → the
/// map. One claim row leaves: the witness layer's.
///
/// **On the carried value.** Nothing publishes `σ_Y`: the batch takes the `σ_Y` the verifier
/// *derived* from the split, because a chained claim's truth comes from
/// the prefix that produced it — here `γ` and the published `σ_X`, both
/// already bound. There is no published copy to prefer any more, which
/// is `docs/selector-level.md` §3's decision and
/// [`an_altered_preimages_claim_survives_the_x_half_and_fails_the_chain`]'s
/// subject.
#[test]
fn preimages_split_then_chain() {
    let w = duplex_workload();
    let pset = preimages_set(&w, 0x5911);
    let hset = hashes_set(&w, 0x11A5);
    pset.verify_against(&w.tables).expect("the Preimages set is honest");
    hset.verify_against(&w.tables).expect("the Hashes set is honest");

    let (proof, out, sent) = prove_run_located(b"split-chain", &w, &pset, &hset);

    // **The X half is a claim on the committed inputs.** `HashTables`'
    // `X` and the chain's `x_wit` are the same table seen twice — the
    // region side holds it 64 words a block with the ghosts zero, the
    // chain packs the 25 real lanes — so the claim checks against both.
    let xwit = expand_packed_plain(&ktables(&w).xwit);
    assert_eq!(w.tables.inputs_dense(), xwit[..], "X is x_wit");

    // The verifier, on the same transcript.
    let mut v = Verifier::new(b"split-chain", Native, ProofReader::new(&proof.stream));
    let mut reached = Reached::default();
    let vout = run_run(&mut v, &w, &pset, &hset, Fixed::On, &mut reached).expect("the pipeline verifies");
    let reached = reached.read_out();
    let vout = vout.read_out();
    let x = reached.x.clone().expect("the split landed");
    x.check(&w.tables.inputs_dense(), w.tables.layout.bits).expect("the X claim is true of X");
    x.check(&xwit, w.tables.layout.bits).expect("the X claim is true of x_wit");

    // Every phase landed where the prover's did, and each landed claim
    // is true of the tables.
    let pred = reached.preimages.as_ref().expect("the Preimages selector landed");
    pred.check(&w.tables).expect("the landed Preimages claim is true");
    reached.carried.as_ref().unwrap().check(&w.tables).expect("the carried Y half is true");
    reached.hashes.as_ref().unwrap().check(&w.tables).expect("the landed Hashes claim is true");

    // **The `X` half is discharged inside the run**, phase 4b: the wire
    // carries `u = X̃(point)` unscaled — a clear prover's is the value
    // itself — and `scale·u = value` held, which is what let the run
    // finish. `u` then rode the witness layer to the one landing below.
    let x_value = morps_core::wire::element_at(&proof.stream, sent_at(&sent, "region.x_value", ClaimedSum::TAG, 0));
    assert_eq!(x_value, eval_bits(&w.tables.inputs_dense(), w.tables.layout.bits, &x.point), "the wire's X value is X at the split's point");
    assert_eq!(x.scale * x_value, x.value, "the weighted form, read forwards");

    // **The fixed-bytes claims are true of the tables.** Their values
    // are the shape's constants, computed on both sides from the
    // squeezed points alone, and this is the statement that the sponge
    // really did absorb rate-only, tagged and padded.
    assert_eq!(reached.fixed.len(), specs(&w.tables.layout).len(), "one claim a spec");
    assert!(!reached.fixed.is_empty(), "the shape states no fixed claims");
    assert!(failing_fixed(&w.tables, &reached.fixed).is_empty(), "a fixed claim is false of the tables");

    // **And the deferred constants are the file's.** The verifier took
    // each from its contraction leaf, whose claim the accumulator carries
    // and a decider discharges from the file.
    check_contractions(&w.tables.layout, &reached.fixed).expect("the decider's check");

    // The one row, both sides.
    assert_eq!(vout.wit_row.row, out.wit_row.row, "the witness layer lands in one place");
    assert_eq!(vout.wit_row.value, out.wit_row.value, "and on one claim");
    assert_eq!(vout.wit_row.value, eval_bits(&xwit, w.nu + STATE_VARS, &vout.wit_row.row), "the pipeline missed the true x_wit claim");

    // **One row on the committed table**, covering both claims: the
    // split's `X` claim is always discharged in the run, which is what a
    // level needs.
    assert_ne!(x.point, vout.wit_row.row, "the X claim was carried to a different point");
    assert_eq!(vout.wit_row.scale, F128::ONE, "the chain's row is unscaled");

    // The map's claim leaves rather than being discharged here
    // (`docs/selector-level.md` §5).
    assert_eq!(vout.map.0, out.map.0);
    assert_eq!(vout.map.1.at.betas(), out.map.1.at.betas(), "the accumulation lands in one place");
    assert_eq!(vout.map.1.value, out.map.1.value);
}

/// **Both tamper sweeps over the region half and the whole pipeline**
/// (`morps_core::testing::tamper`), on [`preimages_split_then_chain`]'s
/// run: every element moved, the stream cut and extended, and a prover
/// lying at every message. The verdict is the run and every claim it
/// hands on, checked against the tables: the region half's landed
/// `Hashes` claim and its `u` (phases 1–6, every cell); the pipeline's
/// witness row (sampled). The map's claim is the native leaf's.
#[test]
fn the_pipeline_sweeps() {
    use morps_core::testing::tamper::{Cells, Plan, lie_sweep, record, sweep};
    use morps_iop::keccak::region::pipeline::{prove_region_half, run_region_half};
    let w = duplex_workload();
    let (layout, bits) = (&w.tables.layout, w.tables.layout.bits);
    let (pset, hset) = (preimages_set(&w, 0x5EE8), hashes_set(&w, 0x5EE9));
    let file = vectors(layout);
    let values: Vec<F128> = pset.claims.iter().chain(&hset.claims).map(|c| c.value).collect();
    let xwit = expand_packed_plain(&ktables(&w).xwit);
    let refuse = |what: &str| VerifyError::Setup(format!("the handed-on {what}"));
    // The consumer's values read back, the sets lifted.
    type Lifted = (ClaimSet<Fx<F128>>, ClaimSet<Fx<F128>>);
    let read = |v: &mut Verifier<Native>| -> Result<Lifted, VerifyError> {
        let read = bind::read_values(v, values.len())?;
        let (rp, rh) = read.split_at(pset.claims.len());
        Ok((bind::read_set(v, &pset, rp), bind::read_set(v, &hset, rh)))
    };

    let half = || {
        let mut p = Prover::new(b"region-half-sweep", Plain);
        bind::bind_values(&mut p, &values);
        prove_region_half(&mut p, &w.tables, &file, &sets(&pset, &hset));
        p.log().to_vec()
    };
    let verify_half = |b: &[u8]| {
        let mut v = Verifier::new(b"region-half-sweep", Native, ProofReader::new(b));
        let (lp, lh) = read(&mut v)?;
        let mut reached = Reached::default();
        let u = *run_region_half(&mut v, layout, &file, &Sets { preimages: &lp, hashes: &lh }, &mut reached)?;
        v.finish()?;
        let reached = reached.read_out();
        reached.hashes.ok_or_else(|| refuse("Hashes claim"))?.check(&w.tables)?;
        let x = reached.x.ok_or_else(|| refuse("X claim"))?;
        if u != eval_bits(&w.tables.inputs_dense(), bits, &x.point) {
            return Err(refuse("u"));
        }
        Ok(())
    };
    let (log, rec) = record(half);
    sweep("region half wire", &log, &Cells::sent(&rec, 0), Plan::Full, verify_half).assert_sound();
    lie_sweep("region half lies", Plan::Full, &[], half, |b: &Vec<u8>| verify_half(b)).assert_sound();

    let whole = || prove_run(b"pipeline-sweep", &w, &pset, &pset, &hset, Fixed::On).0.stream;
    let verify = |b: &[u8]| {
        let mut v = Verifier::new(b"pipeline-sweep", Native, ProofReader::new(b));
        let (lp, lh) = read(&mut v)?;
        let sets = Sets { preimages: &lp, hashes: &lh };
        let out = pipeline::run_pipeline(
            &mut v,
            layout,
            &file,
            &sets,
            &params(),
            RidingIn::none(&morps_iop::keccak::live::Live::ones_of(&layout.lay)),
            &mut Reached::default(),
        )?;
        v.finish()?;
        let row = out.wit_row.read_out();
        if row.value != row.scale * eval_bits(&xwit, w.nu + STATE_VARS, &row.row) {
            return Err(refuse("witness row"));
        }
        Ok(())
    };
    let (log, rec) = record(whole);
    sweep("pipeline wire", &log, &Cells::sent(&rec, 0), Plan::Sample { random: 2, seed: 0x5EEA }, verify).assert_sound();
    lie_sweep("pipeline lies", Plan::Sample { random: 0, seed: 0x5EEB }, &[], whole, |b: &Vec<u8>| verify(b)).assert_sound();
}

/// **A false `Preimages` region claim.** Both sides bind the altered
/// value and the prover proves the true sums, so the verifier lands on a
/// false `γ`. The split's `σ_X` is the prover's honest one and the
/// twelve rounds are honest, so the **`X` half still checks** — the
/// falseness is carried entirely by `σ_Y = γ + σ_X`, which the next
/// batch derives and takes into the chain, and the chain's output layer
/// is the first thing to state an identity about it.
#[test]
fn an_altered_preimages_claim_survives_the_x_half_and_fails_the_chain() {
    let w = duplex_workload();
    let pset = preimages_set(&w, 0xBAD3);
    let hset = hashes_set(&w, 0xBAD4);
    let mut bad = pset.clone();
    bad.claims[0].value += F128::ONE;

    let (proof, _) = prove_run(b"split-bad-claim", &w, &bad, &pset, &hset, Fixed::On);

    let mut v = Verifier::new(b"split-bad-claim", Native, ProofReader::new(&proof.stream));
    let mut reached = Reached::default();
    let err = run_run(&mut v, &w, &bad, &hset, Fixed::On, &mut reached).expect_err("a false carried claim must not verify");
    assert_eq!(err, OUTPUT_LAYER, "{err}");

    // What the run reached says where the falseness went.
    let reached = reached.read_out();
    assert_eq!(reached.preimages.as_ref().unwrap().check(&w.tables), Err(SELECT), "the landed Preimages claim is false");
    reached
        .x
        .as_ref()
        .unwrap()
        .check(&w.tables.inputs_dense(), w.tables.layout.bits)
        .expect("the X half is honest: sigma_X and the twelve rounds are the prover's");
    assert_eq!(reached.carried.as_ref().unwrap().check(&w.tables), Err(VerifyError::Reject { at: "carried", index: 0 }));
}

/// **A tampered `σ_X`.** Both sides read the altered scalar, so the
/// transcripts stay in step but every challenge after it diverges from
/// the prover's: the split's twelve rounds land somewhere the proof was
/// never built for, so the `X` claim is false — and phase 4b, which
/// decides `scale·u = value` against the prover's unscaled `u`, is the
/// first identity stated about it.
#[test]
fn a_tampered_sigma_x_breaks_the_x_claim_and_the_chain() {
    let w = duplex_workload();
    let pset = preimages_set(&w, 0xBAD6);
    let hset = hashes_set(&w, 0xBAD7);
    let (mut proof, _, sent) = prove_run_located(b"split-bad-sum", &w, &pset, &hset);
    let honest = landed_x(b"split-bad-sum", &w, &pset, &hset, &proof);
    honest.check(&w.tables.inputs_dense(), w.tables.layout.bits).expect("the honest run lands");
    proof.stream = crate::support::moved_at(&proof.stream, sent_at(&sent, "region.split", ClaimedSum::TAG, 0), 0);

    let mut v = Verifier::new(b"split-bad-sum", Native, ProofReader::new(&proof.stream));
    let mut reached = Reached::default();
    let err = run_run(&mut v, &w, &pset, &hset, Fixed::On, &mut reached).expect_err("a tampered sigma_X must not verify");
    assert_eq!(err, X_CLAIM, "{err}");

    let reached = reached.read_out();
    let xv = reached.x.clone().expect("the split still landed a claim");
    assert_ne!(xv.point, honest.point, "the tamper moved the transcript");
    assert_eq!(xv.check(&w.tables.inputs_dense(), w.tables.layout.bits).err(), Some(SPLIT), "a tampered sigma_X must not land an X claim");
}

/// **A tampered split round.** The walker accepts any pair of field
/// elements — recovery is division-free — so nothing rejects on the
/// wire; what the tamper does is move the transcript from that round on.
/// The `X` claim is false, and phase 4b's `scale·u = value` is the first
/// identity stated about it.
#[test]
fn a_tampered_split_round_breaks_the_x_claim() {
    let w = duplex_workload();
    let pset = preimages_set(&w, 0xBAD8);
    let hset = hashes_set(&w, 0xBAD9);
    let (mut proof, _, sent) = prove_run_located(b"split-bad-round", &w, &pset, &hset);
    let honest = landed_x(b"split-bad-round", &w, &pset, &hset, &proof);
    honest.check(&w.tables.inputs_dense(), w.tables.layout.bits).expect("the honest run lands");
    proof.stream = crate::support::moved_at(&proof.stream, sent_at(&sent, "region.split", morps_core::channel::RoundPair::TAG, 0), 1);

    let mut v = Verifier::new(b"split-bad-round", Native, ProofReader::new(&proof.stream));
    let mut reached = Reached::default();
    let err = run_run(&mut v, &w, &pset, &hset, Fixed::On, &mut reached).expect_err("a tampered round must not verify");
    assert_eq!(err, X_CLAIM, "the moved transcript lands a false X claim");

    let reached = reached.read_out();
    let xv = reached.x.clone().expect("the walker accepts any pair of field elements");
    assert_ne!(xv.point, honest.point, "the tamper moved the transcript");
    assert_ne!(xv.value, honest.value, "and the running claim with it");
    assert_eq!(xv.check(&w.tables.inputs_dense(), w.tables.layout.bits).err(), Some(SPLIT), "a tampered round must not land an X claim");
    // The Y half is untouched by this tamper — `σ_Y = γ + σ_X` and both
    // are read before the rounds — so it is still true of the tables.
    reached.carried.as_ref().unwrap().check(&w.tables).expect("sigma_Y predates the tampered round");
}

/// **Arithmetizable later, the whole pipeline.** Bind, the fixed claims'
/// public reads, select, split, select with the carried claim, the chain
/// under the landed terms and the map's accumulation all run in a
/// recording domain: the split's twelve rounds, the landed weight's
/// closed form, the successor's
/// ([`morps_iop::keccak::region::shift::successor_eval`]) and the deferred
/// vectors' tensor weights are Arith arithmetic on values already in the
/// domain, so the tape closes.
///
/// [`pipeline::run_pipeline`] is generic exactly so that this works: it
/// stops, as the chain's own tape does, at claims rather than at an
/// opening, and the map's terminal is a leaf call the tape records.
#[test]
fn the_pipeline_records() {
    use morps_core::trace::Trace;

    let w = duplex_workload();
    let pset = preimages_set(&w, 0x7ACF);
    let hset = hashes_set(&w, 0x7AD0);
    let (proof, _) = prove_run(b"split-trace", &w, &pset, &pset, &hset, Fixed::On);

    let mut tt = Verifier::new(b"split-trace", Trace::new(), ProofReader::new(&proof.stream));
    let mut reached = Reached::default();
    let out = run_run(&mut tt, &w, &pset, &hset, Fixed::On, &mut reached).expect("the pipeline records");

    // The claim an opening will answer leaves as outputs: the chain's
    // row — the one row, the split's `X` claim having ridden the witness
    // layer to it.
    let dom = tt.domain_mut();
    dom.output(&out.wit_row.value);
    for c in &out.wit_row.row {
        dom.output(c);
    }
    let tape = tt.into_domain().take_tape();
    assert!(tape.reads().next().is_some(), "the pipeline recorded no transcript");
    assert!(!tape.checks.is_empty(), "the chain's terminals recorded no relation");
    assert_eq!(tape.outputs.len(), 1 + (w.nu + STATE_VARS));
}

// ------------------------------------------- the fixed-bytes claims

/// The instance a class's `(block j, hash h)` sits at
/// ([`morps_iop::keccak::sponge::ClassRegion::instance`]).
fn at(layout: &HashLayout, class: usize, j: usize, h: usize) -> usize {
    layout.lay.classes[class].instance(j, h)
}

/// **A state that is not zero, held by every pad hash slot**: the
/// bare pipeline's pad inputs are free (no committed form makes them
/// zero there), so a prover may put this in them.
fn odd_pad_state() -> State {
    let mut s = State::default();
    s[Lane::xy(0, 0)] = 1;
    s
}

/// Put `s` in every pad hash slot of every class, at every block of the
/// padded axis.
fn pad_slots_hold(states: &mut [State], layout: &HashLayout, s: State) {
    for (ci, c) in layout.lay.classes.iter().enumerate() {
        for j in 0..c.blocks.next_power_of_two() {
            for h in c.real..c.hashes {
                states[at(layout, ci, j, h)] = s;
            }
        }
    }
}

/// **The whole pipeline over one workload**, at a given `Fixed` mode:
/// which fixed claims are false of its tables, what the run says, and
/// the verifier's fixed-bytes claims — whose deferred values a decider
/// checks against the file ([`check_contractions`]).
type Verdict = (Vec<String>, Result<(), VerifyError>, Vec<Carried>);

fn pipeline_verdict(label: &[u8], w: &Workload, fixed: Fixed) -> Verdict {
    let pset = preimages_set(w, 0x5911);
    let hset = hashes_set(w, 0x11A5);
    let (proof, out) = prove_run(label, w, &pset, &pset, &hset, fixed);

    let mut v = Verifier::new(label, Native, ProofReader::new(&proof.stream));
    let mut reached = Reached::default();
    let got = run_run(&mut v, w, &pset, &hset, fixed, &mut reached);
    let reached = reached.read_out();
    let bad = failing_fixed(&w.tables, &reached.fixed);
    let verdict = got.map(|r| {
        assert_eq!(r.wit_row.row, out.wit_row.row);
        assert_eq!(r.wit_row.value, out.wit_row.value);
    });
    (bad, verdict, reached.fixed)
}

/// The corruptions: **rejected**, and by the fixed claims alone. Every
/// region claim is honest about the corrupted witness — the consumers'
/// sets verify against its tables — and the fixed claims the run lands
/// are exactly the ones named false, so nothing else in the pipeline has
/// anything to say about these cells. The control is stated through
/// [`Reached`] — which claims are false — rather than through a run that
/// omits them.
fn corruption_is_caught(label: &[u8], w: &Workload, want: &[&str]) {
    preimages_set(w, 0x5911).verify_against(&w.tables).expect("the Preimages claims are honest of the corrupted tables");
    hashes_set(w, 0x11A5).verify_against(&w.tables).expect("the Hashes claims are honest of the corrupted tables");

    let (bad, err, _) = pipeline_verdict(&[label, b"-on"].concat(), w, Fixed::ProverHonest);
    assert_eq!(bad, want.to_vec(), "the wrong claims noticed");
    assert_eq!(err.unwrap_err(), OUTPUT_LAYER, "the false constant must reach the chain");
}

/// **A capacity bit set in a real input.** `Preimages = X ⊕ Shift(Y)`
/// holds, every region claim is honest, and the chain proves the
/// permutation of exactly these states — the sponge relation has nothing
/// to say about a message that absorbed into the capacity. The
/// capacity-real claim does: its value is zero and the contraction is
/// not, so the `Preimages` batch lands on a `gamma` the tables refute
/// and the chain's output layer refuses it.
#[test]
fn a_capacity_bit_in_a_real_input_is_caught() {
    let w = workload_with(|states, layout| {
        let i = at(layout, LEAVES, 2, 0);
        states[i][Lane::new(17)] ^= 1;
    });
    corruption_is_caught(b"fixed-capacity", &w, &["class 1 capacity"]);
}

/// **A cleared `0x80` on a closing block.** FIPS-202 puts it at rate
/// byte 135, the top byte of lane 16 — the side channel, which carries
/// no payload byte at all (`docs/hash-function.md` §4.1). Without the
/// closing block's lane-16 claim the hash is simply a hash of a
/// differently framed message.
#[test]
fn a_cleared_pad_byte_is_caught() {
    let w = workload_with(|states, layout| {
        let i = at(layout, LEAVES, 2, 0);
        states[i][Lane::new(16)] ^= 1u64 << 63;
    });
    corruption_is_caught(b"fixed-padding", &w, &["class 1 lane16 closing"]);
}

/// **A cleared `0x06` inside the payload lanes.** The leaf's payload
/// stops at byte 16 of its closing block, so the suffix lands *there*
/// and not in lane 16 — the one case §4.1's rule 3 splits off, and the
/// only reason there is a tail kind at all.
#[test]
fn a_cleared_suffix_byte_inside_the_payload_is_caught() {
    let w = workload_with(|states, layout| {
        // Byte 16 of the closing block is lane 2, bit 1 of `0x06`.
        let i = at(layout, LEAVES, 2, 0);
        states[i][Lane::new(2)] ^= 1u64 << 1;
    });
    corruption_is_caught(b"fixed-tail", &w, &["class 1 tail closing"]);
}

/// **A message byte smuggled into the side channel.** §4.1 puts 128
/// payload bytes in a 136-byte block, so lane 16 of an *interior* block
/// absorbs eight zero bytes and nothing else. A prover that absorbed
/// there would be running a 136-byte-per-block sponge — a different
/// hash, with every region claim still honest about it. The lane-16
/// claim is the one thing that says so.
#[test]
fn a_message_byte_in_the_side_channel_is_caught() {
    let w = workload_with(|states, layout| {
        // Block 1 of a three-block leaf: interior, so lane 16 is the
        // interior span's and not the closing one's.
        let i = at(layout, LEAVES, 1, 0);
        states[i][Lane::new(16)] ^= 1;
    });
    // The corruption is on an *input*, so `Keccak-f` carries it into
    // the next block's `Preimages` too: four claims of this class go
    // false, and the interior lane-16 one is the only one that could
    // have noticed the absorb itself.
    corruption_is_caught(b"fixed-lane16", &w, &["class 1 capacity", "class 1 lane16 interior", "class 1 lane16 closing", "class 1 tail closing"]);
}

/// **A changed domain byte.** Rate byte 128 of block 0 — the low byte of
/// lane 16, the side channel's first — is the class's
/// `morps_hash::domain` tag, and a node hashed under the leaf tag is a
/// domain collision the rest of the pipeline cannot see.
#[test]
fn a_changed_tag_byte_is_caught() {
    let w = workload_with(|states, layout| {
        let i = at(layout, PATH_NODES, 0, 0);
        states[i][Lane::new(16)] ^= 1;
    });
    corruption_is_caught(b"fixed-tag", &w, &["class 0 lane16 block 0"]);
}

/// **A pad input is free and moves nothing** (`docs/hash-layout.md` §6).
/// No fixed-bytes claim covers a pad hash slot and no tile reads one, so a
/// prover that fills every pad slot of the bare pipeline (where nothing
/// makes a pad's input zero) with a nonzero state, at every block, states
/// the same tile claims as the honest workload, every fixed claim the run
/// lands is true of its tables, and the run verifies. At a level the same
/// inputs have no committed bit: `X = G·D + c` is zero at every pad.
#[test]
fn a_pad_input_is_free_and_moves_no_tile_claim() {
    let honest = duplex_workload();
    let w = workload_with(|states, layout| pad_slots_hold(states, layout, odd_pad_state()));
    let pads = (0..1usize << w.nu).filter(|&i| w.inputs[i] != honest.inputs[i]).count();
    assert!(pads > 0, "the workload has pad slots to fill");
    for (seed, side) in [(0x5911, Side::Preimages), (0x11A5, Side::Hashes)] {
        let (a, b) = match side {
            Side::Preimages => (preimages_set(&honest, seed), preimages_set(&w, seed)),
            Side::Hashes => (hashes_set(&honest, seed), hashes_set(&w, seed)),
        };
        let values = |s: &ClaimSet| s.claims.iter().map(|c| c.value).collect::<Vec<_>>();
        assert_eq!(values(&a), values(&b), "{side:?}: a filled pad moved a tile claim");
    }
    let (bad, verdict, _) = pipeline_verdict(b"fixed-free-pads", &w, Fixed::On);
    assert!(bad.is_empty(), "a fixed claim covers a pad: {bad:?}");
    verdict.expect("the run over filled pads verifies");
}

// ---------------------------------------- the deferred vectors' values

/// **A deferred constant's value is the verifier's own leaf.** Each
/// deferred vector's value enters the fixed-bytes claims as its
/// contraction leaf's output, which the verifier evaluates over the
/// vectors it holds (`docs/transcript.md` rule 3) and nobody
/// sends; the accumulator carries the leaf's claim, and a decider answers
/// it from the file. So a verifier holding another vector computes
/// another value, and refuses what the prover proved against the shape's.
/// It runs on the small shape's two vectors — the framing and the label —
/// moving one bit of the framing's.
#[test]
fn a_verifier_holding_another_vector_refuses() {
    let w = duplex_workload();
    let pset = preimages_set(&w, 0x7EC70);
    let hset = hashes_set(&w, 0x7EC71);
    let (proof, _) = prove_run(b"vector-point", &w, &pset, &pset, &hset, Fixed::On);

    let file = vectors(&w.tables.layout);
    assert_eq!(file.len(), 2, "the shape's deferred vectors");
    let mut v = Verifier::new(b"vector-point", Native, ProofReader::new(&proof.stream));
    let mut reached = Reached::default();
    let _ = run_with(&mut v, &w, &file, &pset, &hset, &mut reached).expect("the shape's own vectors verify");

    let mut other = file.clone();
    let mut shape = other[0].shape.clone();
    shape.rows[0].flip(0);
    other[0] = other[0].clone().with_shape(shape);
    let mut v = Verifier::new(b"vector-point", Native, ProofReader::new(&proof.stream));
    let mut reached = Reached::default();
    assert_eq!(
        run_with(&mut v, &w, &other, &pset, &hset, &mut reached).err(),
        Some(OUTPUT_LAYER),
        "a claim whose deferred value is not the verifier's vector's must not verify"
    );
}

// ------------------------------------- the transcript's framing bytes

/// **A changed framing byte is caught** (`docs/global-circuit.md` §3), on the
/// duplex fixture whose blocks carry, in lane 16: the transcript's opening,
/// the label's header and the key's byte count (block 0), the cap's tag map
/// `33 00 33 00` closed by `0x06`/`0x80` (1), a full block's one tag `07`
/// (2), a slot tag map closed by `0x06`/`0x80` (3), an empty run's close — a
/// squeeze-only block (4 to 7) — a one-tag map and close (8), and the
/// opening's `SHatHead` at slot 0 with a `SHat` beginning at slot 7, its tag
/// `0x30` in the high bits of bytes `128..135` (9)
/// (`region::fixtures::duplex_events`).
///
/// Each corruption is a transcript that **really absorbed** the changed
/// byte: the duplex is rerun over the edited delta, so the sponge is
/// consistent, `Preimages = X ⊕ Shift(Y)` holds, every region claim and
/// the capacity claim are honest, and the chain proves exactly these
/// permutations. Without the fixed claims the whole run verifies; with
/// them the framing claim is false, and the chain's output layer refuses
/// the batch that carries it. That is the owner's rule, "no absorbed bit
/// is left unconstrained", for the bits the schedule fixes.
///
/// **The grind claim is false too**, and has to be: a transcript that
/// absorbed something else squeezes something else, and the nonce was
/// ground for the honest one (`docs/hash-function.md` §5.1). At four
/// grind bits a changed transcript keeps them clear one time in sixteen;
/// at these corruptions it does not.
#[test]
fn a_changed_framing_byte_is_caught() {
    // Rate byte 128 is lane 16's first byte.
    for (label, j, byte, mask) in [
        // The opening's label length, `u32` at rate bytes 129..133 of block 0.
        (&b"framing-label-len"[..], 0usize, 129usize, 0x01u8),
        // The opening's public-item byte count at byte 133: a key's `0x20`
        // read as a key and a depth's `0x30`.
        (b"framing-public-count", 0, 133, 0x10),
        // The cap's first slot tag, `0x33` at rate byte 128 of block 1.
        (b"framing-cap-tag", 1, 128, 0x01),
        // A slot tag: the `0x04` of block 3's third slot.
        (b"framing-tag", 3, 130, 0x01),
        // The run's close: `0x80` at rate byte 135 of block 5.
        (b"framing-close", 5, 135, 0x80),
        // The tag map's close of block 3.
        (b"framing-close-3", 3, 135, 0x80),
        // Slot 7's tag: bit 4 of block 9's `0x30`, the high bit of byte 132.
        (b"framing-slot7-tag", 9, 132, 0x80),
        // Slot 7's tag gains bit 0, the high bit of byte 128 (`0x35` becomes
        // `0xB5`).
        (b"framing-slot7-bit0", 9, 128, 0x80),
    ] {
        let w = duplex_workload_with(|fixed| fixed[j][byte] ^= mask);
        corruption_is_caught(label, &w, &["class 2 framing", GRIND]);
    }
}

/// **A nonce that was not ground is caught by the grind claim alone**
/// (`docs/hash-function.md` §5.1). The transcript absorbed a different
/// nonce, so it is a consistent sponge and every other claim is honest
/// of it; what is false is lane 1 of the first query challenge's state,
/// which the grind claim pins at zero on `Hashes` — the one fixed claim
/// that rides that side's selector.
#[test]
fn an_unground_nonce_is_caught() {
    let (mut caught, mut n) = (0, 0u128);
    while caught < 2 {
        let w = duplex_workload_with_nonce(n);
        let (bad, _, _) = pipeline_verdict(b"grind-probe", &w, Fixed::ProverHonest);
        if !bad.is_empty() {
            corruption_is_caught(b"grind", &w, &[GRIND]);
            caught += 1;
        }
        n += 1;
        // Fifteen in sixteen nonces miss a four-bit grind: a search this
        // long finding two is a grind claim that never goes false.
        assert!(n < 64, "{caught} unground nonces in {n}: the grind claim is never false");
    }
}

/// **A nonce element with a nonzero high half is caught by the nonce claim
/// alone.** The native verifier refuses such a nonce
/// (`ligero::protocol::verify_query_half`): only its low half is the nonce.
/// Here the transcript really absorbed it — a consistent sponge, every
/// region claim honest — and the high half is chosen so the grind bits stay
/// clear, so the grind claim is honest too; what is false is the nonce
/// claim, which pins the slot's high eight bytes at zero on `Preimages`,
/// and the chain's output layer refuses the batch that carries it.
#[test]
fn a_nonce_with_a_high_half_is_caught() {
    let w = (0u128..256)
        .map(|k| duplex_workload_with_nonce((1 << 64) | k))
        .find(|w| pipeline_verdict(b"nonce-probe", w, Fixed::ProverHonest).0 == [NONCE])
        .expect("a high half that keeps the grind bits clear");
    corruption_is_caught(b"nonce-high", &w, &[NONCE]);
}

/// **The row rounds' grinds, in the parent's relation**
/// (`docs/pcs-interface.md` §9): on the duplex fixture whose two row rounds
/// grind three bits, the honest workload's fixed claims all hold and the
/// run verifies; a last-round nonce that misses its grind is caught by the
/// fold grind claim alone (on `Hashes`, lane 3 of the round's state), and
/// one with a high half that keeps the grind is caught by the fold nonce
/// claim alone (on `Preimages`). The query nonce is ground again after each
/// edit, so nothing else is false.
#[test]
fn the_fold_grinds_are_the_parents_claims() {
    let honest = duplex_fold_workload_with(|_, _, _| {});
    let (bad, verdict, _) = pipeline_verdict(b"fold-honest", &honest, Fixed::ProverHonest);
    assert!(bad.is_empty(), "the honest fold workload's false claims: {bad:?}");
    verdict.expect("the honest fold workload verifies");

    let unground = duplex_fold_workload_with(|o, image, z| {
        let (e, c) = o.folds[o.folds.len() - 1];
        let n = (0u128..).find(|&n| {
            z[e] = F128::from_u128(n);
            !grind_holds(image, z, c, o.dims.fold_grind_bits)
        });
        assert!(n.is_some());
    });
    corruption_is_caught(b"fold-grind", &unground, &[FOLD_GRIND]);

    let high = duplex_fold_workload_with(|o, image, z| {
        let (e, c) = o.folds[o.folds.len() - 1];
        let n = (0u128..).find(|&k| {
            z[e] = F128::from_u128((1 << 64) | k);
            grind_holds(image, z, c, o.dims.fold_grind_bits)
        });
        assert!(n.is_some());
    });
    corruption_is_caught(b"fold-nonce-high", &high, &[FOLD_NONCE]);
}

/// **A flipped bit in lane 16 of a step that continues an item, and of a
/// full step.** Block 4 opens with the second element of a message that
/// began at slot 7 of block 3, so byte 130, slot 2's tag-map entry, is
/// `0x00`; a flipped bit there claims an item begins. Block 2 is a step
/// filled by six elements of one message after the accumulator, and byte
/// 128 is the accumulator's `TAG_CHAIN` (`docs/hash-function.md` §4; the
/// blocks are `fixtures::duplex_events`' table).
#[test]
fn a_squeeze_only_or_continuation_blocks_lane16_is_caught() {
    for (label, j, byte, mask) in [
        // Bit 4 rather than bit 5: a flip of bit 5 happens to keep the
        // grind bits clear (one in sixteen).
        (&b"framing-squeeze-only"[..], 4usize, 130usize, 0x10u8),
        (b"framing-full-block", 2, 128, 0x7F),
    ] {
        let w = duplex_workload_with(|fixed| fixed[j][byte] ^= mask);
        corruption_is_caught(label, &w, &["class 2 framing", GRIND]);
    }
}

/// **A changed label byte is caught.** The label is the one payload item
/// the schedule fixes: block 0's first slots hold its bytes, so a
/// transcript opened under a different domain separator is a different
/// transcript that nothing but the label claim can see. The claim pins
/// the slots the label **occupies** — its bytes, and the zero fill of its
/// last slot past its last byte, so a byte smuggled in there is caught
/// too.
///
/// **A fill byte in a slot the label does not occupy is not the
/// statement's.** That zero fill is the consumer's to pin — the inner
/// verifier's zerocheck, which pins the zero fill of every slot no item
/// occupies (`docs/selector-level.md` §2) — so here, with no consumer
/// attached, the changed byte verifies and no fixed claim is false.
#[test]
fn a_changed_label_byte_is_caught() {
    let len = DUPLEX_LABEL.len();
    let occupied = len.div_ceil(16) * 16;
    assert!(len < occupied, "the fixture's label leaves fill inside its last slot");
    // Byte 5 rather than 3 or 4: a flip at either happens to keep the
    // grind bits clear under some transcript, the one-in-sixteen case.
    for (label, byte) in [(&b"label-byte"[..], 5usize), (b"label-slot-fill", len)] {
        let w = duplex_workload_with(|fixed| fixed[0][byte] ^= 0x20);
        // And the grind's, the transcript having absorbed something else.
        corruption_is_caught(label, &w, &["class 2 label", GRIND]);
    }

    // Slot 6 of block 0: no item occupies it, and the statement leaves
    // it to the consumer.
    // Byte 101 rather than 100: under the keyed schedule a flip at 100
    // happens to keep the grind bits clear, the one-in-sixteen case.
    let byte = 101;
    assert!(byte >= occupied, "a byte past the label's slots");
    // The grind notices — the transcript absorbed something else, so it
    // squeezes something else — but that is the nonce's grind failing on
    // a changed sponge, one time in sixteen not at all, and no claim
    // about the slot: no schedule claim is false.
    let w = duplex_workload_with(|fixed| fixed[0][byte] ^= 0x20);
    let (bad, _, _) = pipeline_verdict(b"label-free-fill", &w, Fixed::ProverHonest);
    assert_eq!(bad, [GRIND], "no schedule claim covers an unoccupied slot: {bad:?}");

    // The key, in the opening's slots after the label's: the proof's public
    // input, which the SC consumer ties to its parent's key
    // (`docs/recursion.md` §7.2), so no schedule claim pins it and the
    // shape does not see it (§7.4).
    let byte = occupied + 5;
    let w = duplex_workload_with(|fixed| fixed[0][byte] ^= 0x20);
    let (bad, _, _) = pipeline_verdict(b"key-byte", &w, Fixed::ProverHonest);
    assert!(bad.iter().all(|b| *b == GRIND), "a schedule claim pins the key: {bad:?}");
}

// ------------------------------------------ the opening's two tiles

/// **The opening's claims, as their consumers state them**, on the
/// duplex fixture (whose transcript carries an opening segment,
/// `region::fixtures::duplex_opening`): `PCS.Row` at a **packed** point
/// — the seven bit coordinates at the packing point, the element axis
/// seeded, the form S6 owes (`docs/selector-level.md` §2.1) — and
/// `PCS.Sel` at a point free on **every** coordinate, bit axis included,
/// since it is claimed at bit granularity.
fn opening_claim(w: &Workload, region: TileId, seed: u64) -> morps_iop::keccak::region::tables::RegionClaim {
    let local = w.tables.layout.local_bits(region).expect("the duplex carries its runs");
    let mut rng = SplitMix(seed);
    let point = if w.tables.layout.spec(region).bit_granular {
        rng.point(local)
    } else {
        let mut p = morps_core::mle::packing_point(7);
        p.extend(rng.point(local - 7));
        p
    };
    w.tables.claim(region, &point).expect("an honest claim")
}

/// A side's batch on the duplex fixture: that side's everyday tiles and
/// the opening's tile on it.
fn opening_set(w: &Workload, side: Side, seed: u64) -> ClaimSet {
    let r = &w.tables.layout.groups[0].reads;
    let (everyday, opening): (Vec<TileId>, TileId) = match side {
        Side::Preimages => (preimages_regions(r).to_vec(), r.u),
        Side::Hashes => (hashes_regions(r).to_vec(), r.positions),
    };
    let mut set = claim_set(&w.tables, side, &everyday, seed);
    set.push(&w.tables.layout, opening_claim(w, opening, seed ^ 0x0E)).expect("the claim fits");
    set
}

/// **`PCS.Row` and `PCS.Sel` ride the whole pipeline.** On a transcript
/// with an opening segment, both opening tiles join their side's batch —
/// the row among the `Preimages` claims, the query bits among the
/// `Hashes` — and the eight phases prove and verify with the fixed
/// claims on, exactly as the other seven tiles do. Nothing in the
/// pipeline knows the two are new: a tile is its accessor pieces.
#[test]
fn the_opening_tiles_ride_the_pipeline() {
    let w = duplex_workload();
    let pset = opening_set(&w, Side::Preimages, 0x0B01);
    let hset = opening_set(&w, Side::Hashes, 0x0B02);
    pset.verify_against(&w.tables).expect("the Preimages set is honest");
    hset.verify_against(&w.tables).expect("the Hashes set is honest");

    let (proof, _) = prove_run(b"opening-tiles", &w, &pset, &pset, &hset, Fixed::On);
    let mut v = Verifier::new(b"opening-tiles", Native, ProofReader::new(&proof.stream));
    let mut reached = Reached::default();
    let _ = run_run(&mut v, &w, &pset, &hset, Fixed::On, &mut reached).expect("the opening's tiles verify");
    let reached = reached.read_out();
    reached.preimages.as_ref().unwrap().check(&w.tables).expect("the landed Preimages claim is true");
    reached.hashes.as_ref().unwrap().check(&w.tables).expect("the landed Hashes claim is true");
    let x = reached.x.as_ref().expect("the split landed");
    x.check(&w.tables.inputs_dense(), w.tables.layout.bits).expect("the X claim is true of X");
    assert!(failing_fixed(&w.tables, &reached.fixed).is_empty(), "a fixed claim is false");
}

/// **A moved bit is caught, on either tile.** The claim a prover binds
/// is the MLE of its tile with one bit moved — a row element's bit for
/// `PCS.Row`, a query position's bit for `PCS.Sel` — while the tables,
/// and so every proof it can produce, hold the transcript's own. The
/// row's claim lands the `Preimages` selector on a false `γ` and the
/// query bit's lands the `Hashes` selector on one; either way the
/// chain's output layer is the first identity stated about it, and it
/// refuses.
///
/// And the moved bit is a bit of the tile: the claims differ. A bit of
/// the challenge *past* the position's `log₂ n` is not in `PCS.Sel` at
/// all (`region::tables`' `the_opening_tiles_read_the_opening`).
#[test]
fn a_moved_row_or_query_bit_is_caught() {
    let w = duplex_workload();
    let lg_b = morps_core::mle::log2_ceil(w.tables.layout.groups[0].query.log_domain as usize);
    for (region, local) in [
        // Bit 5 of the row's fourth element.
        (w.tables.layout.groups[0].reads.u, 5 | (3 << 7)),
        // Bit 1 of the third query's position.
        (w.tables.layout.groups[0].reads.positions, 1 | (2 << lg_b)),
    ] {
        let honest = opening_claim(&w, region, 0x0B03);
        let mut bits = w.tables.bits(region).expect("the tile's bits");
        bits.flip(local);
        let n = w.tables.layout.local_bits(region).unwrap();
        let moved = eval_bits(bits.words(), n, &honest.point);
        let spec = w.tables.layout.spec(region);
        assert_ne!(moved, honest.value, "{}: the moved bit is in the tile", spec.name);

        let side = spec.side;
        let set = opening_set(&w, side, 0x0B04);
        let at = set.claims.iter().position(|c| c.region == region).expect("the tile is claimed");
        let mut good = set.clone();
        good.claims[at] = honest.clone();
        let mut bad = good.clone();
        bad.claims[at].value = moved;

        let err = match side {
            Side::Preimages => {
                let hset = opening_set(&w, Side::Hashes, 0x0B05);
                let (proof, _) = prove_run(b"moved-row-bit", &w, &bad, &good, &hset, Fixed::On);
                let mut v = Verifier::new(b"moved-row-bit", Native, ProofReader::new(&proof.stream));
                run_run(&mut v, &w, &bad, &hset, Fixed::On, &mut Reached::default()).expect_err("a moved row bit must not verify")
            }
            Side::Hashes => {
                let (stream, _, _, _) = prove(b"moved-query-bit", &w, &bad, &good);
                let mut v = Verifier::new(b"moved-query-bit", Native, ProofReader::new(&stream));
                let vset = bind_verifier(&mut v, &bad);
                let redv = run_select(&mut v, &w.tables.layout, &vset, &[]).expect("the wire replays");
                verify_terms(w.nu, &redv.r, &Landed::new(redv.terms.clone()), redv.gamma, &mut v).expect_err("a moved query bit must not verify")
            }
        };
        assert_eq!(err, OUTPUT_LAYER, "{}: {err}", spec.name);
    }
}

/// **A child whose hash constants are scaled by zero hashes zero to zero**
/// (`docs/recursion.md` §8): two children, the second's inputs and images
/// zero in every class with its pads, its fixed bytes and round constants
/// scaled by its flag. The pipeline proves and verifies under the flags
/// `(1, 0)`, and the same proof is refused under `(1, 1)`, where the second
/// child's constants are themselves.
#[test]
fn a_child_scaled_by_zero_hashes_zero_to_zero() {
    use morps_core::sym::assume_fixed;
    use morps_iop::keccak::live::Live;
    let w = morps_iop::keccak::region::fixtures::duplex_children_workload_scaled(&[F128::ONE, F128::ZERO]);
    let layout = &w.tables.layout;
    let (pset, hset) = (preimages_set(&w, 0xDEAD), hashes_set(&w, 0xDEAE));
    let (run, _) = prove_run(b"dead-child", &w, &pset, &pset, &hset, Fixed::On);
    let file = vectors(layout);
    let verify = |flags: [F128; 2]| -> Result<(), VerifyError> {
        let mut v = Verifier::new(b"dead-child", Native, ProofReader::new(&run.stream));
        let read = bind::read_values(&mut v, pset.claims.len() + hset.claims.len())?;
        let (rp, rh) = read.split_at(pset.claims.len());
        let (lp, lh) = (bind::read_set(&v, &pset, rp), bind::read_set(&v, &hset, rh));
        let live = Live::of(flags.map(assume_fixed).to_vec(), layout.lay.groups[0].lg_copy, layout.lay.unshared());
        let _claims =
            pipeline::run_pipeline(&mut v, layout, &file, &Sets { preimages: &lp, hashes: &lh }, &params(), RidingIn::none(&live), &mut Reached::default())?;
        v.finish()
    };
    verify([F128::ONE, F128::ZERO]).expect("the second child scaled by zero");
    assert_eq!(verify([F128::ONE, F128::ONE]).err(), Some(OUTPUT_LAYER), "the second child's constants themselves");
}

/// **The pipeline over two groups** (`docs/lowering.md` §5.2): the small
/// hiding shape beside the duplex's two children, the second scaled by
/// zero, every expressible tile of both groups claimed. It proves and
/// verifies under each group's own scale; the same proof is refused with
/// the second child's constants themselves; and a sampled tamper sweep
/// over its wire is refused.
#[test]
fn two_groups_prove_and_verify_under_their_own_scales() {
    use morps_core::sym::assume_fixed;
    use morps_core::testing::tamper::{Cells, Plan, record, sweep};
    use morps_iop::keccak::live::Live;
    let w = morps_iop::keccak::region::fixtures::two_groups_workload(&[F128::ONE, F128::ZERO]);
    let layout = &w.tables.layout;
    let both = |f: fn(&Reads) -> Vec<TileId>| layout.groups.iter().flat_map(|g| f(&g.reads)).collect::<Vec<_>>();
    let pset = claim_set(&w.tables, Side::Preimages, &both(|r| preimages_regions(r).to_vec()), 0x26A0);
    let hset = claim_set(&w.tables, Side::Hashes, &both(|r| hashes_regions(r).to_vec()), 0x26A1);
    let file = vectors(layout);
    let verify = |stream: &[u8], second: F128| -> Result<(), VerifyError> {
        let mut v = Verifier::new(b"two-groups", Native, ProofReader::new(stream));
        let read = bind::read_values(&mut v, pset.claims.len() + hset.claims.len())?;
        let (rp, rh) = read.split_at(pset.claims.len());
        let (lp, lh) = (bind::read_set(&v, &pset, rp), bind::read_set(&v, &hset, rh));
        let lay = &layout.lay;
        let live = Live::stacked(
            lay,
            vec![Live::ones(1, lay.groups[0].lg_copy), Live::of([F128::ONE, second].map(assume_fixed).to_vec(), lay.groups[1].lg_copy, None)],
        );
        let _out =
            pipeline::run_pipeline(&mut v, layout, &file, &Sets { preimages: &lp, hashes: &lh }, &params(), RidingIn::none(&live), &mut Reached::default())?;
        v.finish()
    };
    let whole = || prove_run(b"two-groups", &w, &pset, &pset, &hset, Fixed::On).0.stream;
    let (log, rec) = record(whole);
    verify(&log, F128::ZERO).expect("two groups under their own scales");
    assert_eq!(verify(&log, F128::ONE).err(), Some(OUTPUT_LAYER), "the second child's constants themselves");
    sweep("two groups' pipeline wire", &log, &Cells::sent(&rec, 0), Plan::Sample { random: 2, seed: 0x26A2 }, |b: &[u8]| verify(b, F128::ZERO)).assert_sound();
}
