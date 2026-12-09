//! The selector pipeline as one prover function and one verifier function
//! (`docs/selector-level.md` §3, whose table lists the phases and their
//! wire): phases 1–8 of the level statement's region half on one
//! transcript, generic over the ring. The phases' provers are
//! [`fixed::prove_fixed`], [`select::prove_select`] and
//! [`split::prove_split`], then the chain from the landed claim
//! ([`select::Landed`]), which accumulates its own round map.
//!
//! The claim sets arrive valued, bound by their consumers
//! (`morps_snark::recursion::consumer`), so this run binds none of them
//! ([`bind`]'s chained case). [`PipelineOut`] has two items (§4): the
//! chain's witness claim, the one row that leaves on `keccak.x_gather`, and
//! the round map's accumulated claim (`map_claim`).
use morps_core::F128;
use morps_core::channel::{Prover, Verifier};
use morps_core::claim::{MatClaim, MatrixId};
use morps_core::error::{VerifyError, at};
use morps_core::probe::mark;
use morps_core::sym::{Arith, Domain, Sinks, Source};
use morps_sumcheck::linrows::RowClaim;

use crate::keccak::chain::{ChainClaim, RestatedRun, Riding, RidingIn, Stepped, WeightedRun, prove_chain_with, run_chain_weighted_restated};
use crate::keccak::prover::WitnessClaims;

use super::bind;
use super::fixed::{self, FixedVector};
use super::layout::{HashLayout, Side};
use super::select::{self, Carried, Landed, TableClaim};
use super::split::{self, XClaim};
use super::tables::{ClaimSet, HashTables};

// ------------------------------------------------------------- inputs

/// The public parameters of one run: which of the level's objects each
/// outgoing claim names. Shape, not witness.
#[derive(Clone, Copy, Debug, Default)]
pub struct Params {
    /// The level's index for `keccak.x_gather` (`G`, the matrix this statement
    /// hosts and the outgoing row claim is on; `docs/selector-level.md` §5).
    pub unpack: usize,
    /// The level's index for the folded Keccak map `keccak.m` (§5).
    pub map: usize,
}

/// The consumers' claims, one [`ClaimSet`] per side (§2), valued: every
/// value is already bound by its consumer. `V` is the domain the claims are
/// stated in (`F128` for a prover).
#[derive(Clone, Copy, Debug)]
pub struct Sets<'a, V = F128> {
    /// The `Preimages` side's batch, phase 1's and phase 3's.
    pub preimages: &'a ClaimSet<V>,
    /// The `Hashes` side's batch, phase 5's and phase 6's.
    pub hashes: &'a ClaimSet<V>,
}

impl Sets<'_> {
    /// A public batch in a verifier's domain, every coordinate and value lifted
    /// through `v` as a public constant, for [`run_pipeline`]. The run takes the
    /// values as bound; the caller is responsible for that. Test-only
    /// (`docs/transcript.md` §4.1): a value lifted from outside is fixed by
    /// nothing, so only a test may hand one to a verifier.
    #[cfg(any(test, feature = "testing"))]
    pub fn lift<D: Domain>(&self, v: &Verifier<D>) -> (ClaimSet<D::Val>, ClaimSet<D::Val>) {
        let one = |set: &ClaimSet| ClaimSet {
            side: set.side,
            claims: set
                .claims
                .iter()
                .map(|c| super::tables::RegionClaim { region: c.region, point: c.point.iter().map(|&x| v.lift(x)).collect(), value: v.lift(c.value) })
                .collect(),
        };
        (one(self.preimages), one(self.hashes))
    }
}

/// What only a prover has: the tables over one padded axis, and its own
/// copy of the deferred constants.
#[derive(Clone, Copy)]
pub struct Witness<'a> {
    /// The region side's tables — `X`, `Hashes` and `Preimages` — whose
    /// layout is the run's shape. The chain steps its layer tables from
    /// their `X` and `Y` ([`Stepped`]).
    pub tables: &'a HashTables,
    /// The trit-phase depth the layer provers run at.
    pub ell: usize,
    /// The prover's copy of the deferred constants, one per [`fixed::vectors`]
    /// entry (as in [`fixed::prove_fixed`]).
    pub file: &'a [FixedVector],
}

// -------------------------------------------------------------- output

/// What one run leaves (the module header's two items).
#[derive(Clone, Debug)]
#[must_use = "the pipeline's outgoing claims: discharge them or hand them on"]
pub struct PipelineOut<V = F128> {
    /// The chain's witness claim at the witness layer's landing point:
    /// the one row on the unpack matrix, covering the split's `X` claim
    /// too (phase 4b).
    pub wit_row: RowClaim<V>,
    /// The round map's accumulated claim, at the map's own cubes.
    pub map: (MatrixId, MatClaim<V>),
    /// The riders' values at the witness layer's landing point, in
    /// [`Riding::riders`]' order. A host compares each against its stream's
    /// claim (`docs/matrix-folding.md` §13.3).
    pub riders: Vec<V>,
}

morps_core::map_val!(PipelineOut { nested wit_row, nested map, vec riders });

/// What a run reached, phase by phase, filled in as each phase lands and
/// returned even when a later phase refuses (a false region claim leaves
/// the `X` half honest and moves the falseness onto the carried `Y` half).
#[derive(Clone, Debug)]
#[must_use = "the claims a run reached: discharge them or hand them on"]
pub struct Reached<V = F128> {
    /// Phase 2's carried claims, in [`fixed::specs`]' order.
    pub fixed: Vec<Carried<V>>,
    /// Phase 3's landed `Preimages` claim.
    pub preimages: Option<TableClaim<V>>,
    /// Phase 4's `X` half.
    pub x: Option<XClaim<V>>,
    /// Phase 4's carried `Y` half, at the **derived** `σ_Y`.
    pub carried: Option<Carried<V>>,
    /// Phase 6's landed `Hashes` claim.
    pub hashes: Option<TableClaim<V>>,
}

impl<V> Default for Reached<V> {
    fn default() -> Self {
        Self { fixed: Vec::new(), preimages: None, x: None, carried: None, hashes: None }
    }
}

morps_core::map_val!(Reached { nested fixed, opt preimages, opt x, opt carried, opt hashes });

// ------------------------------------------------ the shared arithmetic

/// The map's outgoing claim: the accumulation's landing point and terminal
/// at the map's own cubes (the level lifts it into its own,
/// `docs/matrix-folding.md` §13.12).
pub fn map_claim<V: Arith>(matrix: usize, fold: &morps_sumcheck::fold::FoldOutput<V>) -> (MatrixId, MatClaim<V>) {
    (MatrixId(matrix), fold.claim(0))
}

/// Phase 2's claims by the selector that batches them: the `Preimages`
/// ones, then the `Hashes` ones, each in [`fixed::specs`]' order.
fn by_side<V>(claims: Vec<Carried<V>>) -> (Vec<Carried<V>>, Vec<Carried<V>>) {
    claims.into_iter().partition(|c| c.side == Side::Preimages)
}

/// The split's `X` claim as the witness layer batches it: one point, the
/// unscaled value `u` (phase 4b).
fn x_claims<V: Clone>(x: &XClaim<V>, u: &V) -> WitnessClaims<V> {
    WitnessClaims { points: vec![x.point.clone()], values: vec![u.clone()] }
}

// -------------------------------------------------------------- prover

/// Prove the pipeline: `docs/selector-level.md` §3's eight phases on `ch`,
/// returning the claims that leave. The claim sets' values are already
/// bound on `ch`.
///
/// # Panics
///
/// If a set holds a region with no accessor decomposition or one on the
/// other side, if a point is of the wrong width, or if `file` does not
/// have one entry per deferred vector.
#[cfg(any(test, feature = "testing"))]
pub fn prove_pipeline<S: Sinks>(ch: &mut Prover<S>, w: &Witness<'_>, sets: &Sets<'_>, params: &Params, riding: &mut Riding<'_>) -> PipelineOut<F128> {
    prove_pipeline_with(ch, w, sets, params, riding, &mut |_| {})
}

/// [`prove_pipeline`] with phase 2's carried claims handed to `proved`
/// before phase 3, which proves against what it returns. The identity for
/// an honest prover; `tests/select_chain.rs`'s corrupted-witness controls
/// substitute the honest contraction of the prover's own tables so the
/// disagreement reaches the verifier.
#[cfg(any(test, feature = "testing"))]
pub fn prove_pipeline_with<S: Sinks>(
    ch: &mut Prover<S>,
    w: &Witness<'_>,
    sets: &Sets<'_>,
    params: &Params,
    riding: &mut Riding<'_>,
    proved: &mut dyn FnMut(&mut Vec<Carried<F128>>),
) -> PipelineOut<F128> {
    mark("region.fixed");
    let mut carried = fixed::prove_fixed(ch, &w.tables.layout, w.file, w.tables.live());
    proved(&mut carried);
    let region = prove_selected(ch, w.tables, sets, carried);
    prove_chain_half(ch, region, w.tables.permuted().clone(), w.ell, params, riding)
}

/// The region half of the pipeline, proved: phases 1–6, the last that read
/// the region side's tables ([`prove_region_half`]), and what the chain
/// half takes from them ([`prove_chain_half`]).
pub struct RegionHalf {
    /// The padded instance axis's bits.
    nu: usize,
    /// The split's `X` claim and its unscaled value (phase 4b).
    x: XClaim,
    x_clear: F128,
    /// The `Hashes` selector's landed claim, which the chain starts from.
    hred: TableClaim,
}

/// Phases 1–6 of the pipeline over the region side's `tables`. Nothing
/// after them reads the tables but their `X` and `Y`, so a caller may keep
/// those alone ([`HashTables::into_permuted`]) for [`prove_chain_half`].
/// The two halves in sequence are the pipeline's prover.
pub fn prove_region_half<S: Sinks>(ch: &mut Prover<S>, tables: &HashTables, file: &[FixedVector], sets: &Sets<'_>) -> RegionHalf {
    // Phase marks (`morps_core::probe`): names only, one per phase of
    // the module header's table, so a measurement binary can hang a
    // clock or an allocator off them. The chain names its own inside.
    // 1. The `Preimages` claims arrive valued: their consumers bound
    //    them before this run.
    // 2. The statement's own assertions, their points prefixes of one
    //    squeezed point; the deferred vectors' leaves are not sent.
    mark("region.fixed");
    let carried = fixed::prove_fixed(ch, &tables.layout, file, tables.live());
    prove_selected(ch, tables, sets, carried)
}

/// Phases 3–6 of [`prove_region_half`], from phase 2's carried claims.
fn prove_selected<S: Sinks>(ch: &mut Prover<S>, tables: &HashTables, sets: &Sets<'_>, carried: Vec<Carried<F128>>) -> RegionHalf {
    let layout = &tables.layout;
    let nu = layout.lay.nu;
    // Each fixed claim rides its own side's selector: every kind but the
    // grinds is about `Preimages` ([`fixed::Kind::side`]).
    let (pcarried, hcarried) = by_side(carried);

    // 3. The `Preimages` selector, carrying them.
    mark("region.select.preimages");
    let pred = select::prove_select(ch, tables, sets.preimages, &pcarried);
    // 4. The split: the `X` half leaves, the `Y` half is carried.
    mark("region.split");
    let (x, ycarried, x_clear) = split::prove_split(ch, tables, &pred);

    // 4b. The `X` half unscaled, so that it rides the witness layer and
    //     no second claim row leaves. It is a value of the prover's
    //     table, so it is a message and not a public read. The prover's
    //     chain arithmetic runs on `u`, its own evaluation.
    //     The value is the split's folded table's last entry.
    mark("region.x_value");
    debug_assert_eq!(x_clear, morps_core::mle::eval_bits(&tables.inputs_dense(), layout.bits, &x.point));
    bind::bind_values(ch, std::slice::from_ref(&x_clear));
    // 5. The `Hashes` claims arrive valued too, and `σ_Y` is derived:
    //    phase 4 has already bound it through `γ` and `σ_X` (the module
    //    header).
    // 6. The `Hashes` selector, batching the carried half after them,
    //    and phase 2's `Hashes` claims after it.
    mark("region.select.hashes");
    let hcarried: Vec<Carried<F128>> = std::iter::once(ycarried).chain(hcarried).collect();
    let hred = select::prove_select(ch, tables, sets.hashes, &hcarried);
    RegionHalf { nu, x, x_clear, hred }
}

/// Phases 7 and 8 of the pipeline, after [`prove_region_half`]:
/// the chain from the `Hashes` selector's landed claim over tables stepped
/// from `chain` — the region side's `X` and `Y`
/// ([`HashTables::into_permuted`]) — at trit depth `ell`, the split's `X`
/// claim restated into its witness layer, `riding` on it, and the map
/// accumulated.
pub fn prove_chain_half<S: Sinks>(
    ch: &mut Prover<S>,
    region: RegionHalf,
    chain: crate::keccak::witness::Permuted,
    ell: usize,
    params: &Params,
    riding: &mut Riding<'_>,
) -> PipelineOut<F128> {
    let RegionHalf { nu, x, x_clear, hred } = region;
    let live = chain.live().clone();
    // 7, 8. The chain from the landed claim, with the split's `X`
    //       claim restated into its witness layer and the map accumulated
    //       by its own 24 rounds.
    mark("region.chain");
    let batched = x_claims(&x, &x_clear);
    let v = hred.weight_table();
    // Stepped last, so the walk and its live states exist only while the
    // chain runs, and its own marks (`stmt.step.*`) time nothing but the
    // stepping.
    let mut ktables = Stepped::new(chain, ell);
    let claim = ChainClaim { tau_h: &hred.r, v: &v, gamma: hred.gamma, live: &live };
    let out = prove_chain_with(&mut ktables, &batched, riding, nu, ell, claim, ch);
    drop(ktables);
    mark("region.out");

    let fold = out.m_claim;
    PipelineOut {
        wit_row: RowClaim::new(params.unpack, out.wit_point.clone(), out.wit_claim),
        map: map_claim(params.map, &fold),
        riders: riding.riders.iter().map(morps_sumcheck::fold::Rider::value).collect(),
    }
}

// ------------------------------------------------------------ verifier

/// Run the pipeline in the handle's domain: the same eight phases at the
/// same transcript positions, from `layout`, the deferred vectors `file`
/// ([`fixed::vectors`]`(layout)`) and the consumers' valued claim sets.
/// `reached` is filled as each phase lands ([`Reached`]).
///
/// # Errors
///
/// From whichever phase refuses first. A `Native` run's chain relations
/// are checked as emitted, so a false incoming claim surfaces in the chain
/// ("output layer: relation 0 does not hold"); the region half states no
/// identity about the values it is handed except phase 4b's
/// `scale·u = value`.
pub fn run_pipeline<D: Domain>(
    v: &mut Verifier<D>,
    layout: &HashLayout,
    file: &[FixedVector],
    sets: &Sets<'_, D::Val>,
    params: &Params,
    riding: RidingIn<'_, D::Val>,
    reached: &mut Reached<D::Val>,
) -> Result<PipelineOut<D::Val>, VerifyError> {
    let nu = layout.lay.nu;

    let HalfLanded { x, x_value, hred } = region_half(v, layout, file, sets, riding.live, reached)?;

    // 7, 8. The chain, the witness layer with the split's `X` claim
    //       restated into it, and the map's accumulation. The map's
    //       terminal leaves as a claim rather than an identity, decided
    //       by whoever holds the map (`docs/selector-level.md` §5).
    mark("region.chain");
    let batched = x_claims(&x, &x_value);
    let RestatedRun { out: WeightedRun { landing, m_fold: fold }, riders } =
        run_chain_weighted_restated(v, nu, &hred.r, &Landed::new(hred.terms), hred.gamma, &batched, riding)?;
    mark("region.out");

    Ok(PipelineOut { wit_row: RowClaim::new(params.unpack, landing.point, landing.leaf), map: map_claim(params.map, &fold), riders })
}

/// What [`region_half`] lands: the split's `X` half, phase 4b's `u` and the
/// landed `Hashes` claim.
#[must_use = "the region half's owed claims: the chain must take them"]
struct HalfLanded<V> {
    /// The split's `X` half.
    x: XClaim<V>,
    /// Phase 4b's `u`, the `X` half's value unscaled.
    x_value: V,
    /// The landed `Hashes` claim.
    hred: TableClaim<V>,
}

/// [`run_pipeline`]'s phases 1–6, the region half: the fixed claims, both
/// selectors and the split, stopping before the chain. Returns the split's
/// `X` half, phase 4b's `u` and the landed `Hashes` claim; `reached` is
/// filled as each phase lands.
///
/// # Errors
///
/// From whichever of phases 2–6 refuses first.
fn region_half<D: Domain>(
    v: &mut Verifier<D>,
    layout: &HashLayout,
    file: &[FixedVector],
    sets: &Sets<'_, D::Val>,
    live: &crate::keccak::live::Live<D::Val>,
    reached: &mut Reached<D::Val>,
) -> Result<HalfLanded<D::Val>, VerifyError> {
    // 1. The `Preimages` claims arrive valued, bound by their
    //    consumers. The prover's phase marks sit at the same boundaries.
    // 2. The statement's own assertions, at the same squeezes.
    mark("region.fixed");
    reached.fixed = fixed::run_fixed(v, layout, file, live)?;
    // 3. The `Preimages` selector, with phase 2's `Preimages` claims.
    mark("region.select.preimages");
    let (pcarried, hcarried) = by_side(reached.fixed.clone());
    let pred = select::run_select(v, layout, sets.preimages, &pcarried)?;
    reached.preimages = Some(pred.clone());
    // 4. The split. Its `Y` half's value is `γ + σ_X`, derived here from
    //    two values this transcript has already bound and published by
    //    nobody (the module header).
    mark("region.split");
    let split::SplitClaims { x, y: ycarried } = split::run_split(v, layout, &pred)?;
    reached.x = Some(x.clone());
    reached.carried = Some(ycarried.clone());

    // 4b. The `X` half unscaled: one message, and the relation
    //     `scale·u = value` decided here. `scale` is a public closed
    //     form (`split`'s header), so the relation is linear in the
    //     message.
    mark("region.x_value");
    let x_value = v
        .run_phase(bind::BOUND, 1, |src| {
            let u = src.message::<morps_core::channel::ClaimedSum>()?[0].clone();
            src.emit(x.scale.mul(&u).add(&x.value));
            Ok(u)
        })
        .map_err(at("the split's X claim"))?;
    // 5. The `Hashes` claims arrive valued too.
    // 6. The `Hashes` selector, with the carried half and phase 2's
    //    `Hashes` claims after it, in the prover's order.
    mark("region.select.hashes");
    let hcarried: Vec<Carried<D::Val>> = std::iter::once(ycarried).chain(hcarried).collect();
    let hred = select::run_select(v, layout, sets.hashes, &hcarried)?;
    reached.hashes = Some(hred.clone());
    Ok(HalfLanded { x, x_value, hred })
}

/// [`run_pipeline`]'s region half alone (phases 1–6, the function
/// `run_pipeline` itself runs, so the same calls at the same transcript
/// positions), for a test that runs the selectors and the split
/// in isolation. Returns
/// phase 4b's `u`. The counterpart of [`prove_region_half`].
///
/// # Errors
///
/// As [`run_pipeline`]'s phases 2–6.
#[cfg(any(test, feature = "testing"))]
pub fn run_region_half<D: Domain>(
    v: &mut Verifier<D>,
    layout: &HashLayout,
    file: &[FixedVector],
    sets: &Sets<'_, D::Val>,
    reached: &mut Reached<D::Val>,
) -> Result<D::Val, VerifyError> {
    region_half(v, layout, file, sets, &crate::keccak::live::Live::ones_of(&layout.lay), reached).map(|h| h.x_value)
}
