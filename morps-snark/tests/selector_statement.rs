//! **The selector pipeline run as a level statement**
//! (`docs/selector-level.md` §3): `morps_snark::recursion::selector`'s
//! [`RegionStatement`] / [`RegionStatementProver`] inside `morps_snark`'s
//! pure-pad driver, on the small fixture.
//!
//! What `select_chain.rs` runs on a transcript of its own, this runs
//! where it belongs: after a commitment to the **dense** inputs, with
//! `X` read back through the unpack matrix, the children's claims on
//! that matrix and on the deferred vectors riding the chain's witness
//! layer, and their claims on the round map folded by the chain's own
//! twenty-four rounds.
//!
//! **The shape is the duplex fixture's** (`region::fixtures::duplex_layout`):
//! the small shape with a real padded-duplex transcript, so the level
//! declares two deferred vectors — the transcript's framing and label
//! (`docs/global-circuit.md` §3) — and that
//! transcript ends in an opening segment, so all nine tiles are claimed,
//! `PCS.Row` and `PCS.Sel` among them.
//!
//! **The claims come from a stand-in consumer**: the level's one
//! consumer squeezes a point per claimed tile from its own transcript
//! and sends the tile's value there (`morps_snark::recursion::consumer::StandIn`, whose
//! doc says what that does and does not prove). This file states only
//! which *tiles* are claimed ([`stand_in`]).
//!
//! What is asserted:
//!
//! 1. a level proves and verifies the statement end to end on honest
//!    consumer claims over the **dense layout** (`X = G·D + c`), and the
//!    claims that leave — one row on the unpack matrix, carrying `c̃`, one
//!    point claim per vector, one on the map — are true of the objects
//!    they name; a verifier holding another layout's constant refuses the
//!    proof;
//! 2. a consumer's claim **value** moved on the wire is refused;
//! 3. a map the configuration does not declare is refused at the shape;
//! 4. what the statement's verifier **costs**, priced by running it in
//!    the counting domain;
//! 5. the **path consumer** (`morps_snark::recursion::consumer::Path`, S10) runs in the
//!    level over an honest Merkle opening, with its compiled tape; a
//!    miswired path is refused by its steering; a changed sibling passes
//!    the steering and is refused by the selector; and it cannot share a
//!    tile with the stand-in;
//! 6. the level in the pure-pad mode: its census and its tamper sample.
//!
//! [`RegionStatement`]: morps_snark::recursion::selector::RegionStatement
//! [`RegionStatementProver`]: morps_snark::recursion::selector::RegionStatementProver

use morps_cart::{AlignedBytes, Artifact};
use morps_core::channel::{ClaimedSum, Message, Prover, Verifier};
use morps_core::claim::MapVal;
use morps_core::claim::{Accumulator, ProofConfig};
use morps_core::sym::{Native, Plain};
use morps_core::testing::SplitMix;
use morps_core::transcript::Keyed;
use morps_core::wire::Locator;
use morps_core::{F128, StreamError, VerifyError};
use morps_sumcheck::fold::FoldScalar;
use morps_sumcheck::matrix::{FoldMatrixProver, dense_mle as mle};

use morps_hash::hash_node;
use morps_iop::keccak::cart::{KECCAK_M_HASH, X_GATHER};
use morps_iop::keccak::classes::TRANSCRIPT;
use morps_iop::keccak::dense::{DenseFold, DenseLayout, constant_mle};
use morps_iop::keccak::region::fixed::vectors;
use morps_iop::keccak::region::fixtures::{Workload, duplex_workload, expressible_on, merkle_workload, merkle_workload_with};
use morps_iop::keccak::region::layout::{HashLayout, Side, TileId};
use morps_iop::keccak::region::pipeline::{Params, Witness};
use morps_iop::keccak::region::tables::ClaimSet;
use morps_iop::keccak::sponge::dense_inputs;
use morps_snark::recursion::case::plain_region;
use morps_snark::recursion::consumer::{Consumer, Path, PathDims, Query, ScChecking, ScProving, SetStep, StandIn, check_consumers, claimed, prove_consumers};
use morps_snark::recursion::fixtures::{committed_bits, honest_child};
use morps_snark::recursion::lower::Matrices;
use morps_snark::recursion::proof::lifted_map;
use morps_snark::recursion::selector::{RegionStatement, RegionStatementProver};
use morps_snark::testing::opening::{HonestOpening, honest_opening_workload, honest_opening_workload_with};

use morps_artifact::file::ProofFile;
use morps_artifact::mode::Pads;
use morps_core::cs::regions::Regions;
use morps_pcs::zk::ZkPcs;
use morps_snark::{CompiledShape, ProofContext, ProveIn};

// ------------------------------------------------------- the fixture

/// **The level's configuration**: `lower::Lowered::config`'s —
/// the unpack matrix and the round map, with the shape's deferred
/// vectors declared — and the unpack matrix's CART bytes.
fn config(w: &Workload, dl: &DenseLayout, region: &morps_core::cs::Grid) -> (ProofConfig, Vec<u8>) {
    let unpack = morps_snark::recursion::honest::UnpackMatrix::build(&w.tables.layout.lay, dl, region).expect("the dense unpack matrix emits");
    let cfg = morps_snark::recursion::lower::Lowered::stand_in(w.tables.layout.clone(), 0).config(&unpack, &[]).expect("region config");
    let bytes = unpack.file.bytes().to_vec();
    assert_eq!(cfg.digests.len(), 2, "the region config is the unpack and the map");
    assert_eq!(cfg.digests[1], KECCAK_M_HASH, "the map is the second matrix");
    (cfg, bytes)
}

/// **The consumers**: one stand-in claiming every tile the layout can
/// decompose ([`expressible_on`]), the `Preimages` side's first — all
/// nine of §2's table on the duplex fixture, whose transcript carries
/// the opening's runs, and the seven of [`expressible`] on the plain
/// small shape, which has no opening to cut `PCS.Row` and `PCS.Sel`
/// from.
///
/// Only the tiles' **names** are here. Where each is read is the
/// stand-in's squeeze and what it reads is the wire's, so this file
/// states neither. The seeded points stay in `select_chain.rs`, whose
/// tamper tests need a point of their own.
///
/// [`expressible`]: morps_iop::keccak::region::fixtures::expressible
fn stand_in(layout: &HashLayout) -> Vec<Consumer> {
    let all = expressible_on(layout);
    let side = |s: Side| all.iter().copied().filter(move |&r| layout.spec(r).side == s);
    let tiles = side(Side::Preimages).chain(side(Side::Hashes)).collect();
    vec![Consumer::StandIn(StandIn { tiles })]
}

// -------------------------------------------------------- the driver

/// One built level, handed to a test body: everything a call to
/// [`morps_snark::prove`] or [`morps_snark::verify`] needs.
struct Built<'a> {
    w: &'a Workload,
    cfg: &'a ProofConfig,
    pcs: &'a ZkPcs,
    check: &'a RegionStatement<'a>,
    /// The level's matrices, in configuration order.
    matrices: &'a [&'a dyn FoldMatrixProver],
    /// **The level's shape, if it lays out**: a statement whose consumers
    /// need what the fixture does not build (the query check without an
    /// SC consumer's block) is built for its consumers alone, and never
    /// asks for a level ([`Built::ctx`]).
    shape: &'a Result<CompiledShape, String>,
    wit: &'a ProveIn<'a, RegionStatementProver<'a>>,
    /// The unpack matrix the configuration declares: the dense layout's,
    /// through `DenseFold`.
    fold: &'a dyn FoldMatrixProver,
    /// The unpack matrix's CART file.
    bytes: &'a [u8],
    /// The statement's deferred vectors.
    file: &'a [morps_iop::keccak::region::fixed::FixedVector],
}

/// Build the whole level over the duplex fixture and run `body` on it.
///
/// The borrow chain — bytes, artifact, matrix, fold prover, context,
/// witness — is why this is a callback rather than a returned struct.
fn built<T>(body: impl FnOnce(Built<'_>) -> T) -> T {
    built_on(duplex_workload(), body)
}

/// [`built`] over any workload of the small shape — the plain one, whose
/// transcript has no schedule, is the census's comparison.
fn built_on<T>(w: Workload, body: impl FnOnce(Built<'_>) -> T) -> T {
    let consumers = stand_in(&w.tables.layout);
    built_with(w, consumers, body)
}

/// [`built_on`] with the level's consumers given.
fn built_with<T>(w: Workload, consumers: Vec<Consumer>, body: impl FnOnce(Built<'_>) -> T) -> T {
    // The fixture's transcript class is the Fiat–Shamir duplex, at the
    // An opening's index: all seventeen rate lanes of its block 0 live.
    let dl = DenseLayout::with_transcript(&w.tables.layout.lay, TRANSCRIPT);
    // A plain rectangle, built by hand rather than searched: at this size
    // the search has no hiding shape under its cap (`dense_packing.rs`'s
    // `searched_region`).
    let region = plain_region(&dl);
    let (cfg, bytes) = config(&w, &dl, &region);
    let bits = committed_bits(&dl, &region, &dense_inputs(&w.tables.layout.lay, &w.absorbed), cfg.dims.1);
    let file = vectors(&w.tables.layout);
    let aligned = AlignedBytes::from_slice(&bytes);
    let a = Artifact::parse(&aligned).expect("parse");
    let mx = a.matrix_named(X_GATHER).expect("no gather");
    let fold: Box<dyn FoldMatrixProver + '_> =
        Box::new(DenseFold::new(mx, &dl, morps_iop::keccak::dense::DenseBox::new(&region)).expect("the dense fold object"));
    assert_eq!((fold.nu_rows(), fold.nu_cols()), cfg.dims, "the config is the file's matrix");
    let kmap = lifted_map(&cfg);
    let matrices: Vec<&dyn FoldMatrixProver> = vec![fold.as_ref(), &kmap];
    let check = RegionStatement {
        layout: &w.tables.layout,
        consumers: &consumers,
        params: Matrices::of(0).params,
        // Over `D` the claim row carries `c̃`.
        dense: &dl,
        file: &file,
        // The stand-in verifies no child: nothing is owed.
        owed: &[],
        config: &cfg,
        aux: &morps_snark::recursion::proof::NO_AUX,
        n_params: 0,
    };
    // The prover builds its tables inside its own run, from the hashes the
    // workload's tables were built from.
    let prover = RegionStatementProver { check, inputs: &w.absorbed, ell: w.ell, sc: &[] };
    // Room for the statement's pads beside the level's own: every message
    // it sends takes one. Those do not shrink with the witness, so the grid
    // never drops below the whole-input gather's `2^20` bits: eight times
    // `D`'s smaller box leaves the level short of cells.
    // Built by the geometry's recipe (`docs/verifier-artifact-format.md`
    // §10.3: a full column map, a row box), so the level's artifact carries
    // a level part the decider admits.
    let m = (cfg.dims.1 + 3).max(20);
    let (log_rows, log_cols) = (7usize, m - 7 - 7);
    let pcs = morps_pcs::testing::pcs::<morps_artifact::mode::Hiding>(morps_core::cs::Grid::new(1 << log_rows, log_cols), m - 7 - 7 + 2, 4).expect("pcs shape");
    let shape = CompiledShape::derived::<Pads, _, _>(&pcs, &cfg, &check, &matrices, Regions::new()).map(|d| d.shape);
    let mut crng = SplitMix(0x4A5E);
    let ca = honest_child(&cfg, fold.as_ref(), &mut crng);
    let cb = honest_child(&cfg, fold.as_ref(), &mut crng);
    let wit = ProveIn { statement: &prover, bits: morps_snark::WitnessIn::Dense { matrices: &matrices, witness: &bits }, children: &[&ca, &cb] };
    body(Built { w: &w, cfg: &cfg, pcs: &pcs, check: &check, matrices: &matrices, shape: &shape, wit: &wit, fold: fold.as_ref(), bytes: &bytes, file: &file })
}

impl<'a> Built<'a> {
    /// **The level's context**, at the shape it derives once
    /// (`CompiledShape::derived`): what `prove`, `verify` and
    /// `trace` take.
    ///
    /// # Panics
    ///
    /// If the level does not lay out.
    fn ctx(&self) -> ProofContext<'a, RegionStatement<'a>> {
        let shape = self.shape.as_ref().expect("the level lays out");
        ProofContext { statement: self.check, cfg: self.cfg, deferred: self.matrices, shape }
    }

    /// **A proof under `key`** at prover seed `seed`: the outgoing
    /// accumulator and the file.
    fn prove(&self, key: &[u8; 32], seed: u64) -> (Accumulator, ProofFile) {
        let mut tp = Prover::keyed(Keyed::new(b"region-level", key), Plain);
        morps_snark::prove::<Pads, _, _, _>(self.pcs, &self.ctx(), self.wit, morps_hash::prg::ProverSeed::pinned(seed), &mut tp).expect("the level proves")
    }

    /// **The compiled tape and key of `ctx`'s statement**: its tape recorded
    /// over a proof of this level under a placeholder key (the tape is the
    /// shape's), emitted with its level part (`MORPSA20`), and its key the
    /// artifact's hash.
    fn compiled(&self, ctx: &ProofContext<'_, RegionStatement<'_>>) -> (morps_core::trace::Tape, [u8; 32]) {
        let (_, f0) = self.prove(&[0u8; 32], 1);
        let mut tv = Verifier::keyed(Keyed::new(b"region-level", &[0u8; 32]), morps_core::trace::Trace::new(), morps_core::wire::ProofReader::new(&f0.stream));
        let tape = morps_snark::trace::<Pads, _, _>(self.pcs, ctx, &f0, &mut tv).expect("the compiled tape records");
        let (_, art) = morps_snark::artifact::emit::<Pads, _>(&tape, self.pcs, ctx, &[]).expect("the artifact emits");
        (art.tape.clone(), art.hash)
    }

    /// **Where each message of `file`'s stream sits** (`docs/proof-format.md`
    /// §5.5): the level's walk recorded again over it under `key` with the
    /// verifier's phase marks.
    fn locator(&self, key: &[u8; 32], file: &ProofFile) -> Locator {
        let mut tt = Verifier::keyed(Keyed::new(b"region-level", key), morps_core::trace::Trace::new(), morps_core::wire::ProofReader::new(&file.stream));
        let (tape, marks) = morps_core::trace::with_marks(|| morps_snark::trace::<Pads, _, _>(self.pcs, &self.ctx(), file, &mut tt));
        let marks: Vec<(&str, usize)> = marks.into_iter().map(|(l, (events, _))| (l, events)).collect();
        Locator::new(&tape.expect("the level records").schedule(), &marks)
    }

    /// **`ctx`'s verifier** on `file`, keyed by `key`.
    fn verify(
        &self,
        ctx: &ProofContext<'_, RegionStatement<'_>>,
        (tape, key): (&morps_core::trace::Tape, &[u8; 32]),
        file: &ProofFile,
    ) -> Result<Accumulator, morps_core::VerifyError> {
        morps_snark::verify::<Pads, _, _>(self.pcs, ctx, (tape, key), Keyed::new(b"region-level", key), file).map(|v| v.acc)
    }
}

// --------------------------------------------------------- the tests

/// **The child's row challenges `α`**, LSB-first — the row rounds, bound
/// top bit first, reversed: what a caller outside a level hands the query
/// check, which reads `α` off the SC consumer's committed block inside one
/// (`docs/recursion.md` §3.2).
fn alpha_of(o: &HonestOpening) -> Vec<F128> {
    o.alphas.iter().rev().copied().collect()
}

/// **Honest, native, end to end, over the dense layout**
/// (`docs/hash-layout.md` §8): the level commits `D` — each real
/// instance's live lanes, placed in its box by `proof::deployed_words` —
/// under the selector level's configuration
/// (`lower::Lowered::config`), reads `X = G·D + c` back through
/// that unpack matrix, runs the statement first in its bracket, and the
/// claims that leave are true of the objects they name; the one claim
/// row the statement leaves carries `c̃` ([`RegionStatement::row`]'s
/// `dense`).
///
/// And the constant is load-bearing: `c̃` is nonzero at the claim's row
/// point, and the same proof checked by a verifier holding **another**
/// constant — class 0's lane-16 tag off by a bit — is refused.
///
/// [`RegionStatement::row`]: morps_snark::recursion::selector::RegionStatement
#[test]
fn a_proof_proves_the_selector_statement_and_carries_the_constant() {
    built(|b| {
        let dl = b.check.dense;
        let (pacc, file) = checked_proof(&b);

        // **The constant is there to carry.** `c` is lane 16 of block 0
        // of every fresh-sponge hash — the tag, and the pad of a
        // single-block class — so it is nonzero on this shape, and its
        // extension at the point the row leaves at is too.
        let g = &pacc.claims[0];
        assert_ne!(
            constant_mle(dl, g.at.rows(), &[F128::ZERO], &morps_iop::keccak::live::Live::ones(1, dl.nu)),
            F128::ZERO,
            "c̃'s closed form vanishes at the landing point"
        );

        // **And it is load-bearing.** The same proof, the same
        // transcript — the statement read does not name the layout —
        // checked by a verifier whose statement subtracts another
        // constant (class 0's tag off by a bit): its claim row is off by
        // the difference, and the level's lincheck refuses.
        let mut other = dl.clone();
        other.classes[0].lane16 ^= 1;
        assert_ne!(
            constant_mle(&other, g.at.rows(), &[F128::ZERO], &morps_iop::keccak::live::Live::ones(1, other.nu)),
            constant_mle(dl, g.at.rows(), &[F128::ZERO], &morps_iop::keccak::live::Live::ones(1, dl.nu)),
            "another tag moves the constant at the landing point"
        );
        let bare = RegionStatement { dense: &other, ..*b.check };
        let bshape = CompiledShape::derived::<Pads, _, _>(b.pcs, b.cfg, &bare, b.matrices, Regions::new()).map(|d| d.shape).expect("the other constant shapes");
        // A refusal of the relation, not of the shape: the two statements
        // lay out identically, and the other verifier is its own compiled
        // tape under the honest proof's key.
        assert_eq!(bshape.level.layout, b.shape.as_ref().expect("the level lays out").level.layout, "the two statements lay out identically");
        let ctx = ProofContext { statement: &bare, shape: &bshape, ..b.ctx() };
        let mut tv =
            Verifier::keyed(Keyed::new(b"region-level", &[0u8; 32]), morps_core::trace::Trace::new(), morps_core::wire::ProofReader::new(&file.stream));
        let tape = morps_snark::trace::<Pads, _, _>(b.pcs, &ctx, &file, &mut tv).expect("the other verifier records");
        let key = b.compiled(&b.ctx()).1;
        assert!(
            matches!(b.verify(&ctx, (&tape, &key), &file), Err(VerifyError::Reject { at: "opening", .. })),
            "a verifier with the wrong dense constant refuses the relation"
        );
    });
}

/// **The level, proved, verified and checked**: the body the selector
/// and the path tests share. Returns the prover's outgoing accumulator
/// and the proof, under its compiled tape's key ([`Built::compiled`]).
fn checked_proof(b: &Built<'_>) -> (Accumulator, ProofFile) {
    let (tape, key) = b.compiled(&b.ctx());
    let (pacc, file) = b.prove(&key, 2);
    let vacc = b.verify(&b.ctx(), (&tape, &key), &file).expect("the level verifies it");
    let loc = b.locator(&key, &file);
    let scalar = <FoldScalar as Message>::TAG;

    // **One claim per deferred matrix, and both sides agree.** The
    // unpack matrix's is at the witness layer's landing point — it is
    // hosted, so nothing folds it — the map's at its own cubes,
    // accumulated by the chain's own rounds (`docs/matrix-folding.md`
    // §13.12).
    assert_eq!(pacc.claims.len(), b.cfg.n_matrices(), "one outgoing claim a matrix");
    for (p, v) in pacc.claims.iter().zip(&vacc.claims) {
        assert_eq!((p.value, p.at.rows(), p.at.cols()), (v.value, v.at.rows(), v.at.cols()));
    }
    assert_eq!(
        b.shape.as_ref().expect("the level lays out").spans()[3],
        0,
        "the unpack matrix rides the witness layer and the map is the chain's: the level folds nothing"
    );
    assert_eq!(loc.count_in("v.stmt.folds", scalar), 0, "a statement that verifies no child folds nothing of its own");
    let g = &pacc.claims[0];
    assert_eq!(g.value, mle(b.fold, g.at.rows(), g.at.cols()), "the outgoing claim on the unpack matrix is false");

    // The wire is the pipeline's: phase 4b's unscaled `X` value, and
    // every child claim on the hosted
    // matrix riding every witness round. The vectors' leaves are not on
    // it: they are leaf outputs.
    assert_eq!(loc.count_in("v.chain.witness", scalar), 2 * (b.w.nu + 12), "two children's claims on the matrix ride every witness round");
    (pacc, file)
}

/// **A consumer's claim value moved on the wire is refused.** The claims
/// are inputs and the statement states no identity about them — but the
/// run it drives does: a moved `Preimages` value lands the verifier on a
/// false `γ`, the split carries the falseness onto `σ_Y`, and the
/// chain's output layer is the first thing to state an identity about it
/// (`select_chain.rs`'s
/// `an_altered_preimages_claim_survives_the_x_half_and_fails_the_chain`,
/// here through a whole level). The same for the opening's two tiles:
/// a moved `PCS.Row` value is a `Preimages` value like the first, and a
/// moved `PCS.Sel` value lands the `Hashes` selector on a false `γ`,
/// which the chain's output layer refuses in the same way.
#[test]
fn a_moved_consumer_value_is_refused_by_the_verifier() {
    built(|b| {
        let (tape, key) = b.compiled(&b.ctx());
        let (_, file) = b.prove(&key, 1);
        let loc = b.locator(&key, &file);
        // The values are the stand-in's: its wire holds one a tile, in
        // its own order, and that is where a value is moved.
        let layout = &b.w.tables.layout;
        let tiles = b.check.consumers[0].tiles(&layout.groups[0].reads);
        let at = |r: TileId| tiles.iter().position(|&t| t == r).expect("the duplex claims the opening's tiles");
        assert_eq!(layout.spec(tiles[0]).side, Side::Preimages, "the stand-in claims Preimages first");
        for (what, i) in [
            ("the first Preimages value", 0),
            ("PCS.Row's value", at(b.w.tables.layout.groups[0].reads.u)),
            ("PCS.Sel's value", at(b.w.tables.layout.groups[0].reads.positions)),
        ] {
            let at = loc.locate_in("v.consumer.stand_in", <ClaimedSum as Message>::TAG, i).expect("the stand-in's value");
            let bad = ProofFile { stream: crate::support::moved_at(&file.stream, at, 0), opened: file.opened.clone(), deferred: file.deferred.clone() };
            // The moved value moves every later challenge, the query
            // positions among them: refused at the paths, or — when the
            // new positions repeat one, fewer distinct than the trailer
            // opened — by the query set's advice count.
            let got = b.verify(&b.ctx(), (&tape, &key), &bad);
            let refused = matches!(got, Err(VerifyError::Reject { at: "pcs merkle", .. }) | Err(VerifyError::Stream(morps_core::StreamError::Trailing)));
            assert!(refused, "{what}, moved: {got:?}");
        }
    });
}

// ------------------------------------------------------- the refusal

/// **The statement cannot reach the state a recording refusal is for.**
///
/// A statement whose Keccak map the configuration does not declare
/// would decide the accumulation's terminal *against the matrix* on the
/// host, which no tape can record and no recursive verifier can do
/// (`docs/matrix-folding.md` §13.12). The old hash statement could reach
/// that state, its `map` being an `Option<usize>`, and refused it when
/// recording.
///
/// This statement cannot. [`Params::map`] and [`Params::unpack`] are
/// plain indices, `Statement::host` always names both — the map in
/// `folded`, the unpack matrix in `matrices` — and so the map's terminal
/// always leaves as a claim, in every domain (`morps_snark::recursion::selector`'s header).
/// The undeclared case is not a recording refusal but a **shape** error,
/// and it is refused on every path rather than only the recording one:
/// `morps_snark`'s `Hosting::of` builds the hosting from
/// `host()` before any walk, and a hosted or folded index that is not a
/// matrix of the level's configuration is refused there.
///
/// So there is nothing for the recording check to refuse, and this is what
/// catches a configuration that does not declare the map — at the
/// shape, which `prove`, `verify` and `trace` all take.
#[test]
fn a_map_the_configuration_does_not_declare_is_refused_before_any_walk() {
    built(|b| {
        let layout = |params: Params| {
            let check = RegionStatement { params, ..*b.check };
            CompiledShape::derived::<Pads, _, _>(b.pcs, b.cfg, &check, b.matrices, Regions::new()).map(|d| d.shape).map(|_| ())
        };
        layout(Matrices::of(0).params).expect("the statement's own parameters lay out");
        // The map at an index the configuration does not declare: the
        // level declares two matrices, so 2 is past the end.
        let err = layout(Params { map: 2, ..Matrices::of(0).params }).expect_err("an undeclared map laid out");
        assert!(format!("{err:?}").contains("not one of the level's"), "the refusal is not the undeclared matrix's: {err:?}");
        // …and the same for the hosted unpack matrix.
        assert!(
            matches!(layout(Params { unpack: 3, ..Matrices::of(0).params }), Err(e) if format!("{e:?}").contains("not one of the level's")),
            "an undeclared host laid out"
        );
    });
}

// -------------------------------------------------------- the census

/// **What the statement's verifier costs**, at the small fixture:
/// multiplications, priced by running the relation itself in
/// [`Counting`] — `Native` over a field that tallies its own products,
/// the technique `region::select`'s own census uses — and challenges,
/// counted off a recording run of the same walk.
///
/// The walk priced is the statement's: the stand-in consumer's points
/// and values, then `region::pipeline`'s eight phases at the
/// level's own [`Params`]. What is **not** in it is the riders — the
/// children's claims on the hosted matrix — which are the level's
/// arithmetic riding the statement rather than the statement's own, and
/// which vary with the number of children.
///
/// Run with `cargo test --release -p morps-snark --test all selector_statement:: --
/// --ignored --nocapture`.
#[test]
#[ignore = "measurement"]
fn the_statements_verifier_census() {
    let (dmuls, dsqueezes) = census(&duplex_workload());
    // The same duplex with the framing claim alone — the label's window
    // emptied — which prices the label's claim.
    let mut unlabelled = duplex_workload();
    let f = &mut std::sync::Arc::make_mut(&mut unlabelled.tables.layout).groups[0].framing;
    (f.payload, f.slots) = (0..0, 0);
    let (fmuls, fsqueezes) = census(&unlabelled);
    // **What the label adds** (`docs/global-circuit.md` §3): its
    // value costs nothing — a per-block leaf is the claim's value — so
    // what is left is one more claim in the `Preimages` selector's batch
    // and terminal, its pieces through the split, and one more restated
    // weight at the witness layer's terminal.
    println!(
        "the label claim's share: {} multiplications and {} challenges over the unlabelled \
         duplex's {fmuls} and {fsqueezes}",
        dmuls - fmuls,
        dsqueezes - fsqueezes,
    );
}

/// [`the_statements_verifier_census`] on one workload: the verifier's
/// multiplications and challenges, printed and returned.
fn census(w: &Workload) -> (usize, usize) {
    census_with(w, &stand_in(&w.tables.layout), &[])
}

/// [`census`] with the consumers given, and the child's `α` ([`alpha_of`]) for
/// the query check.
fn census_with(w: &Workload, consumers: &[Consumer], alpha: &[F128]) -> (usize, usize) {
    use morps_core::sym::Counting;
    use morps_core::trace::Trace;
    use morps_iop::keccak::chain::{Riding, RidingIn};
    use morps_iop::keccak::region::pipeline::{self, Reached};

    const LABEL: &[u8] = b"region-level-census";
    let layout = &w.tables.layout;
    let file = vectors(layout);

    // The consumers first, then the pipeline over their valued claims:
    // the statement's own walk, less the riders.
    let mut p = Prover::new(LABEL, Plain);
    let alpha = alpha.to_vec();
    let mut sc = ScProving { alphas: std::slice::from_ref(&alpha), ..ScProving::none() };
    let claims = prove_consumers(&mut p, &w.tables, consumers, std::slice::from_mut(&mut sc)).expect("the consumers prove");
    let wit = Witness { tables: &w.tables, ell: w.ell, file: &file };
    let _ = pipeline::prove_pipeline(&mut p, &wit, &claims.sets(), &Matrices::of(0).params, &mut Riding::none());

    // The census proper: the same walk, in the counting domain.
    let mut c = Verifier::new(LABEL, Counting, morps_core::wire::ProofReader::new(p.log()));
    Counting::reset();
    let alpha_c: Vec<_> = alpha.iter().map(|&a| c.lift(a)).collect();
    let cclaims = check_consumers(&mut c, layout, consumers, &[ScChecking { alphas: std::slice::from_ref(&alpha_c), ..ScChecking::none() }])
        .expect("the consumers check");
    let mut reached = Reached::default();
    let _ = pipeline::run_pipeline(
        &mut c,
        layout,
        &file,
        &cclaims.sets(),
        &Matrices::of(0).params,
        RidingIn::none(&morps_iop::keccak::live::Live::ones_of(&layout.lay)),
        &mut reached,
    )
    .expect("the census run verifies");
    let muls = Counting::total();

    // The challenges: the same walk again, recorded, counting the
    // squeezes the tape holds. A recording run is the one place the
    // number is a fact about the protocol rather than about a counter
    // somebody remembered to bump.
    let mut t = Verifier::new(LABEL, Trace::new(), morps_core::wire::ProofReader::new(p.log()));
    let alpha_t: Vec<_> = alpha.iter().map(|&a| t.lift(a)).collect();
    let tclaims = check_consumers(&mut t, layout, consumers, &[ScChecking { alphas: std::slice::from_ref(&alpha_t), ..ScChecking::none() }])
        .expect("the consumers record");
    let mut reached = Reached::default();
    let _ = pipeline::run_pipeline(
        &mut t,
        layout,
        &file,
        &tclaims.sets(),
        &Matrices::of(0).params,
        RidingIn::none(&morps_iop::keccak::live::Live::ones_of(&layout.lay)),
        &mut reached,
    )
    .expect("the recording run verifies");
    let tape = t.into_domain().take_tape();
    let squeezes = morps_core::absorb::squeezes(&tape.schedule());
    // The stand-in's own share, which no real consumer will have: one
    // squeeze a coordinate the packing point does not pin.
    let tiles: Vec<TileId> = consumers.iter().filter(|c| matches!(c, Consumer::StandIn(_))).flat_map(|c| c.tiles(&layout.groups[0].reads)).collect();
    let stand_in_squeezes: usize = tiles
        .iter()
        .map(|&r| {
            let local = layout.local_bits(r).expect("an expressible tile");
            if layout.spec(r).bit_granular { local } else { local - 7 }
        })
        .sum();

    println!(
        "the selector statement's verifier at ν = {}: {muls} multiplications, \
         {squeezes} challenges ({stand_in_squeezes} of them the stand-in's, over {} tiles), \
         {} deferred vectors",
        w.nu,
        tiles.len(),
        file.len(),
    );
    (muls, squeezes)
}

// ---------------------------------------------------- the path consumer

/// **The consumers with the path steering**: [`Consumer::Path`] on its
/// five tiles, then the stand-in on every other tile the layout
/// expresses.
fn path_and_stand_in(layout: &HashLayout) -> Vec<Consumer> {
    let rest = expressible_on(layout).into_iter().filter(|r| !Path::tiles(&layout.groups[0].reads).contains(r)).collect();
    vec![Consumer::Path(path_dims(layout)), Consumer::StandIn(StandIn { tiles: rest })]
}

/// The path step's dimensions on a fixture's layout
/// ([`morps_snark::recursion::lower::path`]).
fn path_dims(layout: &HashLayout) -> PathDims {
    morps_snark::recursion::lower::path(layout, 0).expect("the fixture's layout carries the steering")
}

/// The query step on a fixture's layout
/// ([`morps_snark::recursion::lower::set`]).
fn set_step(layout: &HashLayout) -> SetStep {
    morps_snark::recursion::lower::set(layout, 0).expect("a live opening fits the query check")
}

/// **A level whose path tiles are claimed by the steering** (S10, step
/// P3), over an honest Merkle opening on the duplex shape
/// (`region::fixtures::merkle_workload`): the tree is hashed honestly and
/// read at the positions the transcript squeezes.
///
/// * The path consumer's five claims are true of the tables, and its
///   `PCS.Sel` claim carries zeros on the bit coordinates above the
///   levels.
/// * The level proves and verifies, with every check [`checked_proof`]
///   makes.
/// * It proves and verifies masked; the slot census the layout derives
///   from the zero stream is exactly what the proof sends; and the masked
///   walk records a tape.
#[test]
fn a_proof_with_the_path_consumer_proves_verifies_and_records() {
    let w = merkle_workload();
    let consumers = path_and_stand_in(&w.tables.layout);
    built_with(w, consumers, |b| {
        let t = &b.w.tables;
        let dims = path_dims(&t.layout);
        assert_eq!((dims.path.log_bits, dims.path.log_levels, dims.path.log_queries), (1, 1, 2));
        assert!(dims.sel_bits > dims.path.log_levels, "PCS.Sel has bit coordinates above the levels");

        // The consumer's own claims, each true of its tile.
        let mut p = Prover::new(b"path-claims", Plain);
        let claims = prove_consumers(&mut p, t, &b.check.consumers[..1], &mut [ScProving::none()]).expect("the path proves");
        claims.preimages.verify_against(t).expect("the Path.Preimages claims are true");
        claims.hashes.verify_against(t).expect("the Children, leaf and selector claims are true");
        let regions = |s: &ClaimSet| s.claims.iter().map(|c| c.region).collect::<Vec<_>>();
        assert_eq!(regions(&claims.preimages), [t.layout.groups[0].reads.node_left, t.layout.groups[0].reads.node_right]);
        assert_eq!(regions(&claims.hashes), [t.layout.groups[0].reads.node_child, t.layout.groups[0].reads.digest, t.layout.groups[0].reads.positions]);
        let sel = &claims.hashes.claims[2].point;
        assert!(sel[dims.path.log_levels..dims.sel_bits].iter().all(|v| v.is_zero()), "the selector claim is zero on the bit coordinates above the levels");

        // Proved, verified and checked.
        let _ = checked_proof(&b);

        // The census: every element the statement sends is padded, and the
        // path's wire comes first.
        let (_, key) = b.compiled(&b.ctx());
        let ((_, file), sent) = morps_core::testing::tamper::record(|| b.prove(&key, 2));
        let loc = b.locator(&key, &file);
        let shape = b.shape.as_ref().expect("the level lays out");
        let [cap, statement, ..] = shape.spans();
        assert_eq!(loc.mark_at("v.consumer.path"), loc.mark_at("v.level.statement"), "the path's wire comes first");
        // The statement's sends: from the cap to the lincheck's first (its
        // phase marks are `lin.*`), which sends first after it.
        let to_lincheck = sent.sent.iter().take_while(|s| !s.segment.starts_with("lin.")).map(|s| s.arity as usize).sum::<usize>();
        let sent_statement = to_lincheck - cap;
        assert_eq!(statement, sent_statement, "the walk reads the statement's wire, element for element");
        println!(
            "the path consumer's level: {} pads, {} of the statement's, {} of them the steering's",
            shape.level.layout.n_iop,
            sent_statement,
            loc.elements_in("v.consumer.path")
        );
    });
}

/// Whether the path consumer, run by an honest prover over `w`'s tables
/// (in a dishonest scope: the tables are miswired on purpose), fails to
/// convince its verifier.
fn path_rejects(w: &Workload) -> bool {
    let consumers = [Consumer::Path(path_dims(&w.tables.layout))];
    let mut p = Prover::new(b"path-miswired", Plain);
    let _ = morps_core::honesty::dishonest(|| prove_consumers(&mut p, &w.tables, &consumers, &mut [ScProving::none()]).expect("the path proves"));
    let mut v = Verifier::new(b"path-miswired", Native, morps_core::wire::ProofReader::new(p.log()));
    matches!(check_consumers(&mut v, &w.tables.layout, &consumers, &[ScChecking::none()]), Err(VerifyError::Reject { at: "steering", .. }))
}

/// **A miswired path is refused by the path consumer**, on witnesses the
/// sponge agrees with (every hash recomputed from what the edited
/// opening absorbs):
///
/// * a leaf digest moved to another query (two queries' leaves swapped);
/// * a flipped selector bit: query 0's level-0 pair swapped and the path
///   above rehashed, so its one wrong constraint is that bit;
/// * a changed child: the sibling of query 0's level-0 node changed, so
///   its output — `Path.Children` at level 1 — is not the half level 1
///   holds;
/// * swapped halves at the top level, nothing rehashed.
///
/// The honest opening passes, and the random duplex workload, whose
/// paths are no paths at all, does not.
#[test]
fn a_miswired_path_is_refused_by_the_path_consumer() {
    assert!(!path_rejects(&merkle_workload()), "the honest opening verifies");
    assert!(path_rejects(&duplex_workload()), "random payloads are no Merkle paths");

    let moved = merkle_workload_with(|o| {
        let q = (1..o.positions.len()).find(|&q| o.positions[q] != o.positions[0]).expect("two queries at different positions");
        o.leaves.swap(0, q);
    });
    assert!(path_rejects(&moved), "a moved leaf digest");

    let flipped = merkle_workload_with(|o| {
        let levels = o.nodes.len() / o.positions.len();
        let (l, r) = o.nodes[0];
        o.nodes[0] = (r, l);
        for d in 1..levels {
            let child = hash_node(&o.nodes[d - 1].0, &o.nodes[d - 1].1);
            let node = &mut o.nodes[d];
            if (o.positions[0] >> d) & 1 == 0 { node.0 = child } else { node.1 = child }
        }
    });
    assert!(path_rejects(&flipped), "a flipped selector bit");

    let changed = merkle_workload_with(|o| {
        let node = &mut o.nodes[0];
        let sib = if o.positions[0] & 1 == 0 { &mut node.1 } else { &mut node.0 };
        sib[0] ^= 1;
    });
    assert!(path_rejects(&changed), "a changed child");

    let swapped = merkle_workload_with(|o| {
        let top = o.nodes.len() / o.positions.len() - 1;
        let (l, r) = o.nodes[top];
        o.nodes[top] = (r, l);
    });
    assert!(path_rejects(&swapped), "swapped halves");
}

/// **A changed sibling passes the steering and is caught by its
/// `Path.Preimages` claim, in the selector**, end to end: the path
/// consumer's check and then the pipeline — both selectors, the split
/// and the chain.
///
/// The prover runs the steering on the tiles' tables with one sibling
/// half changed, which no constraint reads, while the committed witness
/// keeps the honest one. So its wire is a steering proof the verifier's
/// consumer check accepts, and the claim it leaves on the sibling's
/// `Path.Preimages` tile is false of the tables — the only false one.
/// The pipeline batches it into the `Preimages` selector like any other
/// claim, and the run is refused. The same walk on the honest tables
/// verifies.
#[test]
fn a_changed_sibling_passes_the_steering_and_fails_the_selector() {
    use morps_iop::keccak::chain::{Riding, RidingIn};
    use morps_iop::keccak::region::pipeline::{Reached, Sets, prove_pipeline, run_pipeline};
    use morps_iop::lookup_encode::steering;

    const LABEL: &[u8] = b"path-sibling";
    let w = merkle_workload();
    let (t, layout) = (&w.tables, &w.tables.layout);
    let file = vectors(layout);
    let dims = path_dims(layout);
    let consumers = [Consumer::Path(dims)];

    // The sibling at level 1 of query 0: the half its selector bit does
    // not choose.
    let (d, q) = (1usize, 0usize);
    let honest = Path::tables(t, &t.layout.groups[0].reads, &dims).expect("the steering's tables");
    let at = dims.path.digest(d, q).start;
    let sel = honest.sel[dims.path.slot(d, q)];
    let region = if sel.is_zero() { layout.groups[0].reads.node_right } else { layout.groups[0].reads.node_left };

    // One run over steering tables `st`: the tiles its claims are false
    // of, and the verifier's verdict.
    let run = |st: &steering::SteeringTables| -> (Vec<TileId>, Result<(), morps_core::VerifyError>) {
        let mut p = Prover::new(LABEL, Plain);
        let sc = steering::prove(&mut p, st, dims.path.log_bits, dims.path.log_levels, dims.path.log_queries);
        let claims = Path::claims(&layout.groups[0].reads, &dims, sc);
        let (mut pre, mut hashes) = (ClaimSet::new(Side::Preimages), ClaimSet::new(Side::Hashes));
        for c in &claims {
            let set = if layout.spec(c.region).side == Side::Preimages { &mut pre } else { &mut hashes };
            set.push(layout, c.clone()).expect("a tile claim");
        }
        let false_of: Vec<TileId> = claims.iter().filter(|c| t.claim(c.region, &c.point).expect("claim").value != c.value).map(|c| c.region).collect();
        let wit = Witness { tables: t, ell: w.ell, file: &file };
        let sets = Sets { preimages: &pre, hashes: &hashes };
        // The pipeline's prover over a false claim, on purpose.
        let _ = morps_core::honesty::dishonest(|| prove_pipeline(&mut p, &wit, &sets, &Matrices::of(0).params, &mut Riding::none()));

        let mut v = Verifier::new(LABEL, Native, morps_core::wire::ProofReader::new(p.log()));
        let got = check_consumers(&mut v, layout, &consumers, &[ScChecking::none()]).expect("the steering passes: no constraint reads a sibling");
        assert_eq!((&got.preimages.read_out(), &got.hashes.read_out()), (&pre, &hashes), "both sides hold one set of claims");
        let mut reached = Reached::default();
        let verdict = run_pipeline(
            &mut v,
            layout,
            &file,
            &got.sets(),
            &Matrices::of(0).params,
            RidingIn::none(&morps_iop::keccak::live::Live::ones_of(&layout.lay)),
            &mut reached,
        )
        .map(|_| ());
        (false_of, verdict)
    };

    let (false_of, verdict) = run(&honest);
    assert!(false_of.is_empty(), "an honest claim is false of {false_of:?}");
    verdict.expect("the honest steering's claims pass the pipeline");

    let mut bad = honest.clone();
    let sib = if region == layout.groups[0].reads.node_right { &mut bad.parent_right } else { &mut bad.parent_left };
    sib[at] += F128::ONE;
    let (false_of, verdict) = run(&bad);
    assert_eq!(false_of, [region], "the sibling's tile claim, and only it, is false");
    assert!(matches!(verdict, Err(VerifyError::Reject { at: "output layer", .. })), "a changed sibling's false tile claim passed the pipeline");
}

/// **A stand-in shares no tile**: the path consumer beside a stand-in
/// that also claims one of its tiles is refused, by name; beside a
/// stand-in on the rest it is not. (Two real consumers may share one:
/// `morps_snark::recursion::consumer`'s `who_may_claim_a_tile`.)
#[test]
fn the_path_and_a_stand_in_cannot_both_claim_a_path_tile() {
    let layout = merkle_workload().tables.layout;
    claimed(&layout, &path_and_stand_in(&layout)).expect("the path and the rest");
    for region in Path::tiles(&layout.groups[0].reads) {
        let both = [Consumer::Path(path_dims(&layout)), Consumer::StandIn(StandIn { tiles: vec![region] })];
        let err = claimed(&layout, &both).expect_err("a tile claimed twice");
        assert!(err.contains("claimed twice") && err.contains(layout.spec(region).name), "{err}");
    }
}

// --------------------------------------------------- the query consumer

/// **The consumers with the query check**: [`Consumer::Query`] on its
/// six tiles, [`Consumer::Path`] on its five — the two share `PCS.Sel`
/// — and the stand-in on every other tile the layout expresses (the
/// transcript's two `SC` tiles).
fn query_path_and_stand_in(layout: &HashLayout) -> Vec<Consumer> {
    let rest = expressible_on(layout)
        .into_iter()
        .filter(|r| !Query::tiles(&layout.groups[0].reads).contains(r) && !Path::tiles(&layout.groups[0].reads).contains(r))
        .collect();
    vec![Consumer::Query(set_step(layout)), Consumer::Path(path_dims(layout)), Consumer::StandIn(StandIn { tiles: rest })]
}

/// **The query check over a live child opening** (step Q6), with the path
/// steering beside it and the stand-in on the rest, outside a level: the
/// query check folds by `α` off the SC consumer's committed block inside
/// one (`docs/recursion.md` §3.2), so a level that runs it
/// runs the SC consumer too — the deployed proof, whose tests run it at a
/// level (`tests/fixed_point.rs`). Here the caller holds `α`, off the
/// child's transcript.
///
/// * The two real consumers' claims are each true of their tile, in the
///   order the query check documents; and the stand-in claims the `SC`
///   tiles.
/// * The query check's own walk, traced, is within the zk-IOP bounds and
///   of degree two in the messages.
/// * What the query check costs the verifier, printed: its own walk, and
///   the whole statement against the stand-in on the same tiles.
#[test]
fn the_query_consumer_proves_and_verifies_over_a_live_opening() {
    use morps_core::audit::audit;
    use morps_core::sym::Counting;
    use morps_core::trace::Trace;

    let o = honest_opening_workload();
    let consumers = query_path_and_stand_in(&o.workload.tables.layout);
    // The comparison: the same workload with the stand-in on the query
    // check's tiles.
    let stand_in_rest = |layout: &HashLayout| -> Vec<Consumer> {
        let rest = expressible_on(layout).into_iter().filter(|r| !Path::tiles(&layout.groups[0].reads).contains(r)).collect();
        vec![Consumer::Path(path_dims(layout)), Consumer::StandIn(StandIn { tiles: rest })]
    };
    let alpha = alpha_of(&o);
    let (with_query, _) = census_with(&o.workload, &consumers, &alpha);
    let (without, _) = census_with(&o.workload, &stand_in_rest(&o.workload.tables.layout), &alpha);
    built_with(o.workload, consumers, |b| {
        let t = &b.w.tables;
        let dims = set_step(&t.layout).dims;
        assert_eq!((dims.nu, dims.log_row_len, dims.log_encode_len), (5, 9, 12), "the deployed child's code");
        assert_eq!((dims.log_queries, dims.live_queries, dims.path_levels), (6, 54, 4));

        // The real consumers' claims, each true of its tile.
        let mut p = Prover::new(b"query-claims", Plain);
        let mut sc = ScProving { alphas: std::slice::from_ref(&alpha), ..ScProving::none() };
        let (claims, sent) = morps_core::testing::tamper::record(|| prove_consumers(&mut p, t, &b.check.consumers[..2], std::slice::from_mut(&mut sc)));
        let claims = claims.expect("the real consumers prove");
        // The query consumer's wire, the first on the log.
        let query_wire = sent.locator().elements_in("stmt.cons.query");
        claims.preimages.verify_against(t).expect("the Preimages claims are true");
        claims.hashes.verify_against(t).expect("the Hashes claims are true");
        let regions = |s: &ClaimSet| s.claims.iter().map(|c| c.region).collect::<Vec<_>>();
        assert_eq!(
            regions(&claims.preimages),
            [
                t.layout.groups[0].reads.u,
                t.layout.groups[0].reads.payload,
                t.layout.groups[0].reads.cap,
                t.layout.groups[0].reads.node_left,
                t.layout.groups[0].reads.node_right
            ]
        );
        let hashes = [
            t.layout.groups[0].reads.node_digest,
            t.layout.groups[0].reads.positions,
            t.layout.groups[0].reads.node_child,
            t.layout.groups[0].reads.digest,
            t.layout.groups[0].reads.positions,
        ];
        assert_eq!(regions(&claims.hashes), hashes, "PCS.Sel twice: the query check's, then the steering's");
        let Consumer::StandIn(rest) = &b.check.consumers[2] else { panic!("the stand-in is last") };
        assert_eq!(
            rest.tiles,
            [
                t.layout.groups[0].reads.duplex_msgs,
                t.layout.groups[0].reads.duplex_challenges,
                t.layout.groups[0].reads.duplex_accs,
                t.layout.groups[0].reads.duplex_digests
            ],
            "the stand-in claims the SC tiles"
        );

        // The query check alone: degree two in the messages, and its cost.
        let query = &b.check.consumers[..1];
        let mut tv = Verifier::new(b"query-claims", Trace::new(), morps_core::wire::ProofReader::new(p.log()));
        let alpha_t: Vec<_> = alpha.iter().map(|&a| tv.lift(a)).collect();
        let traced = check_consumers(&mut tv, &t.layout, query, &[ScChecking { alphas: std::slice::from_ref(&alpha_t), ..ScChecking::none() }])
            .expect("the query check records");
        let dom = tv.domain_mut();
        for c in traced.preimages.claims.iter().chain(&traced.hashes.claims) {
            dom.output(&c.value);
        }
        let a = audit(&tv.into_domain().take_tape());
        a.hidden_degree_bounds().expect("the hidden-degree bounds");
        assert!(a.worst().msg <= 2, "degree {} in messages", a.worst().msg);
        let mut cv = Verifier::new(b"query-claims", Counting, morps_core::wire::ProofReader::new(p.log()));
        Counting::reset();
        let alpha_c: Vec<_> = alpha.iter().map(|&a| cv.lift(a)).collect();
        let _ = check_consumers(&mut cv, &t.layout, query, &[ScChecking { alphas: std::slice::from_ref(&alpha_c), ..ScChecking::none() }])
            .expect("the query check counts");
        let own = Counting::total();
        println!(
            "the query consumer: {} wire elements, {own} multiplications in its own walk \
             ({} traced); the statement {with_query} with it against {without} with the stand-in \
             on its tiles",
            query_wire, a.muls,
        );
    });
}

/// Whether the query check, its prover run over `edit`ed tables while the
/// committed witness stays `o`'s, is refused: by its own relations, or by
/// the selector pipeline its tile claims ride.
fn query_rejects(o: &HonestOpening, edit: impl FnOnce(&mut morps_snark::recursion::consumer::QueryTables, &mut Vec<F128>)) -> bool {
    use morps_iop::keccak::chain::{Riding, RidingIn};
    use morps_iop::keccak::region::pipeline::{Reached, Sets, prove_pipeline, run_pipeline};

    const LABEL: &[u8] = b"query-lie";
    let w = &o.workload;
    let (t, layout) = (&w.tables, &w.tables.layout);
    let file = vectors(layout);
    let step = set_step(layout);
    let mut lie = Query::tables(t, &layout.groups[0], &step.dims).expect("the query check's tables");
    // `α` as the verifier holds it, and as the prover folds by.
    let alpha = alpha_of(o);
    let mut folds_by = alpha.clone();
    edit(&mut lie, &mut folds_by);
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _lying = morps_core::honesty::Dishonest::enter();
        let mut p = Prover::new(LABEL, Plain);
        let made = Query::prove_on(&mut p, &layout.groups[0], &step.dims, &lie, &[folds_by.as_slice()]).expect("the query check proves");
        let (mut pre, mut hashes) = (ClaimSet::new(Side::Preimages), ClaimSet::new(Side::Hashes));
        for c in &made.tiles {
            let set = if layout.spec(c.region).side == Side::Preimages { &mut pre } else { &mut hashes };
            set.push(layout, c.clone()).expect("a tile claim");
        }
        let wit = Witness { tables: t, ell: w.ell, file: &file };
        let sets = Sets { preimages: &pre, hashes: &hashes };
        let _ = prove_pipeline(&mut p, &wit, &sets, &Matrices::of(0).params, &mut Riding::none());

        let mut v = Verifier::new(LABEL, Native, morps_core::wire::ProofReader::new(p.log()));
        // `α` is handed in: assumed fixed (a level reads it off the
        // committed blocks).
        let alpha_f = alpha.assume_fixed();
        let sc = ScChecking { alphas: std::slice::from_ref(&alpha_f), ..ScChecking::none() };
        let Ok(got) = check_consumers(&mut v, layout, &[Consumer::Query(step.clone())], std::slice::from_ref(&sc)) else {
            return true;
        };
        let mut reached = Reached::default();
        let verdict = run_pipeline(
            &mut v,
            layout,
            &file,
            &got.sets(),
            &Matrices::of(0).params,
            RidingIn::none(&morps_iop::keccak::live::Live::ones_of(&layout.lay)),
            &mut reached,
        );
        matches!(verdict, Err(VerifyError::Reject { at: "output layer", .. }))
    }))
    .unwrap_or(true)
}

/// **Every lie about the opening is refused** — each one a prover that
/// runs the query check over a table it changed, while the committed
/// witness keeps the live opening:
///
/// * a column symbol, an element of `ū`, a flipped position bit, an `α`
///   and a cap entry;
///
/// and one witness the sponge agrees with, rebuilt from an edited
/// opening:
///
/// * a top digest that is not its cap entry — the top-level sibling of
///   query 0 changed, so its path ends elsewhere. The steering does not
///   read a sibling, so only the top boundary can refuse it.
///
/// The honest prover over the honest tables is not refused.
#[test]
fn a_lie_about_the_opening_is_refused_by_the_query_consumer() {
    let o = honest_opening_workload();
    assert!(!query_rejects(&o, |_, _| {}), "the honest opening verifies");
    assert!(query_rejects(&o, |t, _| t.cols[0] += F128::ONE), "a changed column symbol");
    assert!(query_rejects(&o, |t, _| t.row[0] += F128::ONE), "a changed element of ū");
    assert!(query_rejects(&o, |t, _| t.positions[0] ^= 1), "a flipped position bit");
    // The prover folds by an `α` that is not the verifier's: its top
    // coordinate, which every earlier round's message reads.
    assert!(query_rejects(&o, |_, a| *a.last_mut().expect("a row round") += F128::ONE), "a changed α");
    assert!(query_rejects(&o, |t, _| t.cap[0] += F128::ONE), "a changed cap entry");

    let off_cap = honest_opening_workload_with(|op| {
        let levels = op.nodes.len() / op.positions.len();
        let top = &mut op.nodes[levels - 1];
        let sib = if (op.positions[0] >> (levels - 1)) & 1 == 0 { &mut top.1 } else { &mut top.0 };
        sib[0] ^= 1;
    });
    assert!(query_rejects(&off_cap, |_, _| {}), "a top digest that is not its cap entry");
    assert!(!path_rejects(&off_cap.workload), "the steering alone passes a changed top sibling");
}

/// **The selector level in the pure-pad mode** (`docs/zk-pads.md` §7):
/// a level whose statement is the Keccak region over the duplex
/// workload beside two committed children (§14 U17). Its
/// source tape compiles, its compiled tape records and emits as `MORPSA20`,
/// a proof bound to its key verifies by the interpreter, and the verifier's
/// accumulator is the prover's; a sample of moved elements, across the
/// statement, the lincheck, the fold, the system and the opening, is
/// refused.
#[test]
fn the_selector_statement_proves_and_verifies_padded() {
    built(|b| {
        let shape = CompiledShape::derived::<Pads, _, _>(b.pcs, b.cfg, b.check, b.matrices, Regions::new()).map(|d| d.shape).expect("the pure-pad shape");
        let ctx = ProofContext { cfg: b.cfg, deferred: b.matrices, shape: &shape, statement: b.check };
        let prove = |key: &[u8; 32], seed: u64| {
            let mut tp = Prover::keyed(Keyed::new(b"region-level", key), Plain);
            morps_snark::prove::<Pads, _, _, _>(b.pcs, &ctx, b.wit, morps_hash::prg::ProverSeed::pinned(seed), &mut tp).expect("the level proves")
        };
        let (_, f0) = prove(&[0u8; 32], 1);
        // The source tape recorded over zeros is the one a real proof
        // traces: the walk is data-independent (docs/zk-pads.md §3.1).
        for (key, seed) in [([0u8; 32], 1u64), ([9u8; 32], 3)] {
            let (_, f) = prove(&key, seed);
            let mut sv = Verifier::keyed(
                Keyed::new(b"region-level", &key),
                morps_core::trace::Trace::<morps_core::trace::Truth>::default(),
                morps_core::wire::ProofReader::new(&f.stream),
            );
            let traced = morps_snark::source_tape::<Pads, _, _>(b.pcs, b.cfg, b.check, b.matrices, &mut sv).expect("the walk records over the proof");
            assert!(
                morps_snark::Source::of(&morps_core::artifact::Canonical::of(&traced)) == shape.source,
                "seed {seed}: the source tape traced from a proof is not the one recorded over zeros"
            );
        }
        let mut tv = Verifier::keyed(Keyed::new(b"region-level", &[0u8; 32]), morps_core::trace::Trace::new(), morps_core::wire::ProofReader::new(&f0.stream));
        let tape = morps_snark::trace::<Pads, _, _>(b.pcs, &ctx, &f0, &mut tv).expect("the compiled tape records");
        let (_, art) = morps_snark::artifact::emit::<Pads, _>(&tape, b.pcs, &ctx, &[]).expect("the artifact emits with its level part");
        let (tape, key) = (art.tape.clone(), art.hash);
        let (acc, file) = prove(&key, 2);
        let verify = |file: &ProofFile| morps_snark::verify::<Pads, _, _>(b.pcs, &ctx, (&tape, &key), Keyed::new(b"region-level", &key), file).map(|v| v.acc);
        assert_eq!(verify(&file).expect("the honest proof verifies"), acc, "the verifier's accumulator is the prover's");
        let e = morps_field::ELEM_BYTES;
        let n = file.stream.len() / e;
        let step = (n / 97).max(1);
        for i in (0..n).step_by(step).chain([n - 1]) {
            let mut bad = file.clone();
            bad.stream[i * e] ^= 1;
            // A moved element fails the Merkle check, or one past the schedule is left unread.
            let r = verify(&bad);
            assert!(matches!(r, Err(VerifyError::Reject { at: "pcs merkle", .. } | VerifyError::Stream(StreamError::Trailing))), "element {i} of {n}: {r:?}");
        }
        let census = shape.compiled.census(shape.source.tape().expect("the source decodes").checks.len());
        // Pinned: the compiled level's census (docs/zk-pads.md §4.4).
        assert_eq!(
            (census.checks, census.terms, census.gates, census.p_len, census.u),
            ((8, 8), (911, 1109), (2022, 11, 26), 1688, (1349, 13)),
            "the selector level's compiled census"
        );
        println!("selector level, pure pads: {census:?}; layout {:?} cells; proof {} B", shape.level.layout.n_cells, file.stream.len());
    });
}

/// **The selector level, recorded as a `MORPSA20` artifact and decided from
/// files** (`docs/verifier-artifact-format.md` §10, `docs/zk-pads.md` §9),
/// modelled on `fixed_point.rs`'s
/// `a_proof_verifies_a_deployed_proof_and_the_decider_decides_it` but at the
/// small duplex shape, whose schedule the wrong-file case below moves by
/// hand. The fixture's PCS is built by the geometry's recipe, so
/// the compiled tape emits with its level part.
///
/// 1. **The level records.** A padded proof under a placeholder key traces
///    to the compiled tape; every call that is not the opening's row half
///    or the system's own pure leaves declares its matrix
///    (`docs/transcript.md` rule 3), and the matrix table is exactly the
///    unpack matrix, the map, the level's own
///    code (its query half's `code.at`), the duals, the deferred vectors
///    and the level's own `level.system`.
/// 2. **The decider decides it from its files.** A second proof, bound to
///    the artifact's hash, is decided by `morps_decider` over a store of the
///    shape's CART files alone: it admits and audits the artifact, answers
///    every call itself, its outputs are the prover's accumulator, the
///    opening's terminal holds, and its sponge ends where the native
///    verifier's does.
/// 3. **A wrong vectors file is refused.** Given a store whose vectors file
///    is another shape's, a contraction's declared hash resolves to nothing
///    and the decider refuses rather than taking the file on faith.
#[test]
fn the_selector_statement_records_and_the_decider_runs_it_from_files() {
    use crate::scratch::Scratch;
    use morps_artifact::leaf::ROW_HALF_IDS;
    use morps_cart::store::MatrixStore;
    use morps_core::trace::Trace;
    use morps_decider::Decider;
    use morps_iop::keccak::cart::{fixed_vectors_artifact, keccak_m_artifact};
    use morps_iop::keccak::region::fixtures::duplex_layout;

    const LABEL: &[u8] = b"region-level-deployed";
    built(|b| {
        let shape = CompiledShape::derived::<Pads, _, _>(b.pcs, b.cfg, b.check, b.matrices, Regions::new()).map(|d| d.shape).expect("the pure-pad shape");
        let ctx = ProofContext { cfg: b.cfg, deferred: b.matrices, shape: &shape, statement: b.check };
        let prove = |key: &[u8; 32], seed: u64| {
            let mut tp = Prover::keyed(Keyed::new(LABEL, key), Plain);
            morps_snark::prove::<Pads, _, _, _>(b.pcs, &ctx, b.wit, morps_hash::prg::ProverSeed::pinned(seed), &mut tp).expect("the level proves")
        };

        // Pass one: a proof under the placeholder key, which is what a
        // tape is recorded from (no tape holds its key).
        let (_, f0) = prove(&[0u8; 32], 1);
        let mut tv = Verifier::keyed(Keyed::new(LABEL, &[0u8; 32]), Trace::new(), morps_core::wire::ProofReader::new(&f0.stream));
        let tape = morps_snark::trace::<Pads, _, _>(b.pcs, &ctx, &f0, &mut tv).expect("the compiled tape records");
        let (bytes, art) = morps_snark::artifact::emit::<Pads, _>(&tape, b.pcs, &ctx, &[]).expect("the artifact emits with its level part");
        for call in &art.tape.calls {
            if !ROW_HALF_IDS.contains(&call.id.as_str()) && !["level.coeff_mle", "level.sent_mle", "core.eq_table"].contains(&call.id.as_str()) {
                assert!(call.matrix.is_some(), "{} declares no matrix", call.id);
            }
        }
        // The level's own code is the one its query half's `code.at` reads.
        let duals = morps_artifact::leaf::untwisted_duals_hash();
        let l = b.pcs.layout();
        let code = morps_core::code::OpeningCode::new(l.log_domain, morps_core::mle::log2_ceil(l.msg_len())).expect("the level's code");
        let mut declared: Vec<[u8; 32]> = vec![b.cfg.digests[0], morps_iop::keccak::cart::KECCAK_M_HASH, duals, shape.level.system_hash];
        declared.push(morps_core::query::Code::matrix(&code));
        declared.extend(b.file.iter().map(|v| v.digest));
        declared.sort();
        declared.dedup();
        let mut table = art.tape.matrices.clone();
        table.sort();
        assert_eq!(table, declared, "the table is the unpack matrix, the map, the level's code, the duals, the system and the vectors");

        // Pass two: a proof bound to the artifact, which is what a decider
        // is ever handed; the native verifier's accumulator and sponge.
        let key = morps_snark::recursion::setup::family_key(art.hash);
        let (acc, file) = prove(&key, 3);
        let native = morps_snark::verify::<Pads, _, _>(b.pcs, &ctx, (&art.tape, &key), Keyed::new(LABEL, &key), &file).expect("the bound proof verifies");
        assert_eq!(native.acc, acc, "the native verifier's accumulator is the prover's");

        // The shape's files, each the matrix its content hash names.
        let vbytes = fixed_vectors_artifact(&b.w.tables.layout).expect("the vectors emit");
        let store_with = |name: &str, vectors: &[u8]| {
            let s = Scratch::new(name);
            s.put("unpack.cart", b.bytes);
            s.put("keccak-m.cart", &keccak_m_artifact().expect("the map emits"));
            s.put("vectors.cart", vectors);
            s.put("code.cart", &code.artifact().expect("the level's code emits"));
            s.put("duals.cart", &morps_artifact::leaf::untwisted_duals_artifact());
            s.put("system.cart", &morps_snark::system::system_artifact(&shape.level.stack).expect("level.system emits"));
            let d = Decider::new(
                MatrixStore::from_files(morps_decider::Dir::read(s.dir()).expect("the directory reads").carts).expect("the store indexes"),
                morps_snark::recursion::leaf_table(),
            );
            (s, d)
        };
        // Admission on the selector level: each edit refused by its rule
        // (the cases Python is handed).
        let cases = morps_snark::testing::admission::cases::<Pads>(&bytes);
        for c in &cases {
            morps_snark::testing::admission::refused_by_name::<Pads>(c).unwrap_or_else(|e| panic!("{e}"));
        }
        let (_store, mut decider) = store_with("files", &vbytes);
        assert_eq!(decider.admit(&bytes).expect("the store admits the artifact"), art.hash, "admitted under its hash");
        morps_snark::artifact::audit(&art, b.cfg, b.check, b.matrices).expect("the audit derives the level part again");
        let (decided, mut td) = decider.run_proof(&art.hash, Keyed::new(LABEL, &key), &file).expect("the decider runs the selector level");
        assert!(decided.checks.iter().all(|c| c.is_zero()), "the opening's row half holds");
        let values: Vec<F128> = decided.outputs.clone();
        assert_eq!(shape.accumulator_at(b.cfg, &values).expect("the outputs fit the run"), acc, "the decider's outputs are the prover's accumulator");
        assert_eq!(td.challenge(), native.after, "lockstep through the whole proof, the query half included");

        // **A wrong vectors file**: one framing byte of the schedule
        // moved changes the framing vector's rows, so its content hash
        // differs, and the tape's contraction names a hash the store
        // cannot resolve: refused at admission (`docs/verifier-artifact-format.md` §11).
        let mut other = duplex_layout();
        other.groups[0].framing.fixed[0][morps_hash::MESSAGE_RATE] ^= 1;
        let obytes = fixed_vectors_artifact(&other).expect("the other shape's vectors emit");
        assert_ne!(obytes, vbytes, "the two shapes emit the same vectors file");
        let (_wrong, mut refuser) = store_with("wrong", &obytes);
        assert!(matches!(refuser.admit(&bytes), Err(morps_decider::Error::UnknownMatrix(_))), "a wrong vectors file answered the level's contractions");
    });
}
