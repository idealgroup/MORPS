//! The **level lincheck** (docs/matrix-folding.md §4): one batched degree-2
//! sumcheck over the witness cube that merges every claim row
//! ([`RowClaim`], `scale·⟨eq(row)ᵀ·M_j, w⟩ = v`) of the level before the
//! PCS, so the opening receives a single evaluation claim. It is distinct
//! from the PCS's own Ligero row sumcheck (`morps_pcs::ligero::protocol`)
//! and has no rows of its own.
//!
//! The terminal factors as `W̃(r)·w̃(r)`: the weight side is one deferred
//! leaf output per claim row ([`crate::accumulate::MatrixMleLeaf`]), neither
//! sent nor absorbed (`docs/transcript.md` rule 3); the witness side is
//! sent ([`Scalar`]) and becomes the opening's evaluation claim. `check`
//! is the one verifier, generic over the [`Domain`].
//!
//! Backends ([`PairSource`], `docs/sumcheck-kernels.md` §2, §5):
//! [`DensePair`] (`prove`, [`prove_with_riders`]) and
//! [`crate::stream::StreamPair`] ([`prove_streamed_with_riders`]), which
//! takes the same [`RowClaim`]s and [`Rider`](crate::fold::Rider)s, needs
//! [`ColumnWeight`] of each matrix, materializes neither the row weights
//! ([`RowWeight`](crate::matrix::RowWeight)'s √-split) nor a table over the witness cube, and sends
//! the same wire.

use crate::accumulate::MatrixMleLeaf;
use crate::eqmat::{self, EqSum};
use crate::fold::RiderPair;
use crate::matrix::{ColumnWeight, FoldMatrixProver, Lanes, SplitRows};
use crate::stream::StreamPair;
use crate::sumcheck::{DensePair, PairSource};
use morps_core::F128;
use morps_core::channel::{Count, Prover, RoundPair, SUM_SHAPE, Shape, Sink, Tag, Verifier, message};
use morps_core::error::VerifyError;
use morps_core::mle::{log2_ceil, tensor_weights};
use morps_core::sym::{Arith, Domain, Leaf, Sinks, Source, one_output};
use morps_field::ZipEq;

message!(
    /// One scalar on its own, the shared single-element kind: the lincheck's
    /// evaluation, and lookup-encode's lone evaluations and round scalars.
    Scalar, Tag::Scalar, { s }
);

/// The evaluation section's shape: the single evaluation scalar.
pub const LIN_EVAL_SHAPE: Shape = Shape::new(&[(Scalar::KIND, Count::Fixed(1))]);

/// The lincheck's public shape: the matrices its claim rows may name and
/// the witness cube they act on (every input of `check` other than the
/// wire and the claim rows).
///
/// Nothing absorbs it: the verifier key a level's transcript absorbed
/// commits to the level's configuration, and its claim rows are derived on
/// that transcript. The engines (`prove`,
/// [`prove_with_riders`], [`prove_streamed_with_riders`], `check`,
/// [`check_with_riders`]) absorb nothing: the check's claim rows are fixed
/// by type (`docs/transcript.md` §4.1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinStatement {
    /// The CART content hash of each matrix (`docs/matrix-catalog.md` §3):
    /// what a claim row's leaf declares and the artifact's matrix table
    /// resolves.
    pub digests: Vec<[u8; 32]>,
    /// Witness-cube variables.
    pub nu: usize,
}

morps_core::map_val!(RowClaim { copy matrix, vec row, val scale, val value });

morps_core::map_val!(LinOutput { vec r, vec claimed, vec leaves, val eval });

impl LinStatement {
    fn n_matrices(&self) -> usize {
        self.digests.len()
    }
}

/// Elements a lincheck sends, in transcript order: `2ν` round scalars,
/// then one evaluation. Riders add `ν` scalars each, which their host
/// counts.
pub fn element_count(nu: usize) -> usize {
    SUM_SHAPE.elements(nu) + LIN_EVAL_SHAPE.elements(0)
}

/// A claim row: `⟨eq(row)ᵀ·M_matrix, w⟩ = value`, at its own row point
/// (`row` has the matrix's row count of coordinates). It is what a
/// sub-argument run after the commitment leaves about the witness through
/// one of the level's matrices: a hash statement's claims on the gathered
/// table (`X = G·D`), the constraint system's three views. It joins the
/// one batched sumcheck at no rounds of its own. Neither side reads it from
/// the statement: it is bound in the transcript that produced it and
/// arrives in the verifier's domain. The weight side publishes
/// `M̃(row, r)`, which leaves as a claim at `(row, r)`.
///
/// **Weighted, never divided** (`docs/matrix-folding.md` §4). A producer
/// that reaches a claim only as `scale · ⟨eq(row)ᵀM, w⟩` (a landed hash
/// claim's split, `morps_iop::keccak::region::split::XClaim`) hands it over
/// scaled: the row enters the batch at `λ_i·scale` and contributes
/// `λ_i·value` to the claimed sum. No side divides by the scale (an
/// inversion would be a leaf call on a tape, and undefined where an
/// adversary can steer the scale to zero), and nothing branches on it being
/// zero.
///
/// The published value stays the unweighted `M̃(row, r)`
/// ([`LinOutput::claimed`], a rider's landing). The scale must be a domain
/// constant, never a message: it multiplies the weight side of `W̃·w̃`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use = "a claim row: a lincheck must reduce it"]
pub struct RowClaim<V = F128> {
    /// The matrix, in statement numbering.
    pub matrix: usize,
    /// The row point, `nu_rows` coordinates, LSB-first.
    pub row: Vec<V>,
    /// The claim's scale: the row enters the batch at `λ_i·scale`. One for an
    /// unscaled claim ([`RowClaim::new`]).
    pub scale: V,
    /// The claimed value, `scale · ⟨eq(row)ᵀ·M_matrix, w⟩`.
    pub value: V,
}

impl<V: Arith> RowClaim<V> {
    /// An unscaled claim row: `value = ⟨eq(row)ᵀ·M_matrix, w⟩`, `scale` one.
    pub fn new(matrix: usize, row: Vec<V>, value: V) -> Self {
        Self { matrix, row, scale: V::one(), value }
    }

    /// A weighted claim row: `value = scale · ⟨eq(row)ᵀ·M_matrix, w⟩`.
    pub fn scaled(matrix: usize, row: Vec<V>, scale: V, value: V) -> Self {
        Self { matrix, row, scale, value }
    }
}

/// The streamed backend's witness ([`prove_streamed_with_riders`]): the
/// witness as packed bits, the matrices with their column face, the
/// switch-over depth, and the depth whose witness table the prover keeps.
#[derive(Clone, Copy)]
pub struct Streamed<'a> {
    /// The matrices, with [`ColumnWeight`] for their lanes.
    pub matrices: &'a [&'a dyn ColumnWeight],
    /// The witness as packed bits, LSB-first.
    pub words: &'a [u64],
    /// Lane rounds before the dense switch, capped at `ν − keep` so the
    /// table [`Self::keep`] names exists when it is reached.
    pub ell: usize,
    /// The unbound variables at which the witness table is kept ([`Kept`]).
    pub keep: usize,
    /// The claim rows' faces the caller already holds ([`RowFace`]).
    pub faces: &'a [RowFace],
}

/// The dense backend's witness ([`prove_with_riders`]): the matrices,
/// the witness over the cube as field elements, and the depth whose
/// witness table the prover keeps.
#[derive(Clone, Copy)]
pub struct Materialized<'a> {
    /// The matrices, applied to build the batched weight table.
    pub matrices: &'a [&'a dyn FoldMatrixProver],
    /// The witness over the `ν`-cube.
    pub witness: &'a [F128],
    /// The unbound variables at which the witness table is kept ([`Kept`]).
    pub keep: usize,
    /// The claim rows' faces the caller already holds ([`RowFace`]).
    pub faces: &'a [RowFace],
}

/// **A claim row's face**: its matrix's extension at the row, with the
/// matrix's diagonal row coordinates zero ([`FoldMatrixProver::diagonal`]),
/// as a function of the columns in power form
/// ([`FoldMatrixProver::rider_row_fixed`]). A caller that built it for a
/// rider on the row (`Rider::power`) hands it on. The lincheck's terminal
/// reads the row's leaf off it ([`crate::matrix::PowerTable::mle`]) instead
/// of evaluating the matrix again, and the streamed backend its weight
/// ([`Lanes::power`]).
pub struct RowFace {
    /// The claim row, by position among the lincheck's claims.
    pub claim: usize,
    /// `M̃(x₀, ·)` in power form, `x₀` the claim's row with the diagonal's
    /// coordinates zero.
    pub face: crate::matrix::PowerTable,
}

/// The witness table with `keep` variables left: after `ν − keep` rounds
/// (top variable first) the witness side is
/// `kept[j] = Σ_y eq(r[keep..], y)·w(y·2^keep + j)`, `2^keep` entries. An
/// opening that reads the witness at `r` split at `keep` takes this fold
/// instead of recomputing it.
pub type Kept = Vec<F128>;

/// Run the lincheck over the materialized witness, batching `claims`.
/// Padded iff the handle's strategy pads; a
/// [`Padding`](morps_core::sym::Padding) one must hold [`element_count`] pads.
/// Returns the point `r`, the evaluation as sent, and each claim
/// row's published value at `(row, r)`; verifiers derive theirs through
/// [`check`]. Absorbs nothing beyond its own messages.
#[cfg(any(test, feature = "testing"))]
pub fn prove<S: Sinks>(stmt: &LinStatement, claims: &[RowClaim], matrices: &[&dyn FoldMatrixProver], witness: &[F128], ch: &mut Prover<S>) -> LinOutput {
    prove_with_riders(stmt, claims, &mut [], &[], &Materialized { matrices, witness, keep: 0, faces: &[] }, ch).0
}

/// `prove` carrying riders (`docs/matrix-folding.md` §13): committed
/// claims whose column variables are the witness cube ride its rounds,
/// each round the engine's pair, then the riders' scalars, then the
/// challenge. With none it is `prove`. Also returns the witness table at
/// [`Materialized::keep`] ([`Kept`]).
pub fn prove_with_riders<S: Sinks>(
    stmt: &LinStatement,
    claims: &[RowClaim],
    riders: &mut [crate::fold::Rider],
    pairs: &[RiderPair],
    dense: &Materialized<'_>,
    ch: &mut Prover<S>,
) -> (LinOutput, Kept) {
    let Materialized { matrices, witness, keep, faces } = *dense;
    assert_eq!(witness.len(), 1usize << stmt.nu);
    // The dense backend: materialize the batched weight table and pair it
    // with the witness (`prove_streamed_with_riders` replaces this block).
    prove_sections(stmt, claims, matrices, faces, ch, |lambdas, sum, ch| {
        // One transpose per matrix ([`crate::eqmat`]): every claim row on a
        // matrix summed over its rows before the matrix is touched.
        let mut weights = vec![F128::ZERO; 1usize << stmt.nu];
        for (m, w) in matrices.iter().zip_eq(&row_weights(matrices.len(), claims.iter().zip_eq(lambdas))) {
            eqmat::transpose_into(*m, w, &mut weights);
        }
        let mut pair = DensePair::new(weights, witness.to_vec());
        rounds_and_terminal(&mut pair, sum, stmt.nu, keep, (riders, pairs, pair_weight(lambdas)), ch)
    })
}

/// The weight every rider pair runs at ([`RiderPair`]): the batch's second
/// weight, a nonconstant polynomial of the lincheck's one challenge, which
/// is squeezed after every paired claim was committed; one without a
/// second claim row.
fn pair_weight<V: Arith>(lambdas: &[V]) -> V {
    lambdas.get(1).cloned().unwrap_or_else(V::one)
}

/// Each matrix's batched row weight: every claim row on it at `λ·scale`.
/// Both backends batch through this.
fn row_weights<'c>(n_matrices: usize, claims: impl Iterator<Item = (&'c RowClaim, &'c F128)>) -> Vec<EqSum> {
    let mut rows: Vec<EqSum> = (0..n_matrices).map(|_| EqSum::new()).collect();
    for (c, &l) in claims {
        rows[c.matrix].push(l * c.scale, c.row.clone());
    }
    rows
}

/// The lincheck's wire, shared by both backends: the RLC challenge, the
/// claimed sum and the evaluation section; `rounds` runs the backend's
/// [`PairSource`]. Returns the output (the point, the claim rows' published
/// values, their leaves ([`LinOutput::leaves`]) and the evaluation as sent)
/// and the kept table.
fn prove_sections<S: Sinks>(
    stmt: &LinStatement,
    claims: &[RowClaim],
    matrices: &[&dyn FoldMatrixProver],
    faces: &[RowFace],
    ch: &mut Prover<S>,
    rounds: impl FnOnce(&[F128], F128, &mut Prover<S>) -> (Vec<F128>, F128, Kept),
) -> (LinOutput, Kept) {
    check_shapes(stmt, matrices);
    for c in claims {
        assert!(c.matrix < matrices.len(), "a claim row names one of the statement's matrices");
        assert_eq!(c.row.len(), matrices[c.matrix].nu_rows(), "a claim row's point spans its matrix's rows");
    }
    // The batch weights ([`morps_core::mle::tensor_weights`]).
    let lambdas = tensor_weights(&ch.challenges(log2_ceil(claims.len())), claims.len());

    // The claimed sum. A claim row's value already carries its scale, so it
    // enters at `λ` alone; the row's coefficient carries the scale.
    let sum = claims.iter().zip_eq(&lambdas).fold(F128::ZERO, |s, (c, &l)| s + l * c.value);

    // The rounds: the backend's.
    let (r, w_eval, kept) = rounds(&lambdas, sum, ch);

    let (claimed, leaves) = terminal_values(claims, matrices, faces, &r);

    // The evaluation: the opening's claim is at the element sent.
    let eval = ch.run_phase(LIN_EVAL_SHAPE, 0, |k| k.message(Scalar::new([w_eval])).s);
    (LinOutput { r, claimed, leaves, eval }, kept)
}

/// Each claim row's published value at `(row, r)` times the terminal's
/// scale ([`terminal_scale`]) and its leaf, neither sent nor absorbed (the
/// verifier's are leaf outputs). The leaf is the matrix at the point with
/// its row child coordinates zero ([`FoldMatrixProver::diagonal`],
/// [`zeroed`]), what leaves the level on it; the published value is the
/// verifier's own term ([`check_with_riders`]), so a level with no stack
/// publishes its leaves. A claim with a face ([`RowFace`]) reads its
/// leaf off it; the others are one [`FoldMatrixProver::mle_rows`] call per
/// matrix for every row point they name on it, the matrices' calls run as
/// parallel tasks.
fn terminal_values(claims: &[RowClaim], matrices: &[&dyn FoldMatrixProver], faces: &[RowFace], r: &[F128]) -> (Vec<F128>, Vec<F128>) {
    let diags: Vec<Vec<(usize, usize)>> = matrices.iter().map(|m| m.diagonal()).collect();
    let scale = terminal_scale(&diags, r).expect("one set of child coordinates");
    // Each claim's row point: its row child coordinates zero.
    let rows: Vec<Vec<F128>> = claims.iter().map(|c| zeroed(&diags[c.matrix], &c.row)).collect();
    let mut leaves: Vec<Option<F128>> = vec![None; claims.len()];
    for f in faces {
        leaves[f.claim] = Some(f.face.mle(r));
    }
    let mut want: Vec<Vec<usize>> = vec![Vec::new(); matrices.len()];
    for (i, c) in claims.iter().enumerate().filter(|(i, _)| leaves[*i].is_none()) {
        want[c.matrix].push(i);
    }
    // The matrices' calls are independent: one task a matrix (a level's
    // are a large views matrix beside small ones, so they run side by side
    // rather than one after another).
    let vals: Vec<Vec<F128>> = {
        use rayon::prelude::*;
        matrices
            .par_iter()
            .zip_eq(&want)
            .map(|(m, at)| {
                if at.is_empty() {
                    return Vec::new();
                }
                let points: Vec<&[F128]> = at.iter().map(|&i| rows[i].as_slice()).collect();
                m.mle_rows(&points, r)
            })
            .collect()
    };
    for (at, vals) in want.iter().zip_eq(vals) {
        for (&i, v) in at.iter().zip_eq(vals) {
            leaves[i] = Some(v);
        }
    }
    let leaves: Vec<F128> = leaves.into_iter().map(|l| l.expect("every claim row's leaf")).collect();
    let claimed = claims
        .iter()
        .zip_eq(&leaves)
        .map(|(c, &t)| {
            let diag = &diags[c.matrix];
            if diag.is_empty() {
                return scale.map_or(t, |s| s * t);
            }
            let (rows, rs): (Vec<F128>, Vec<F128>) = diag.iter().map(|&(a, b)| (c.row[a], r[b])).unzip();
            t * morps_core::mle::eq_points(&rows, &rs)
        })
        .collect();
    (claimed, leaves)
}

/// A claim row's row point with a stacked matrix's row child coordinates
/// zero ([`FoldMatrixProver::diagonal`]): the row half of its one deferred
/// call, whose column half is the lincheck's point `r` as it is.
pub fn zeroed<V: Arith>(diag: &[(usize, usize)], x: &[V]) -> Vec<V> {
    let mut x0 = x.to_vec();
    for &(a, _) in diag {
        x0[a] = V::zero();
    }
    x0
}

/// **The terminal's scale** (`docs/accumulation-soundness.md` §3.4):
/// with a stacked matrix among the claim rows, `Π_c (1 + r_c)` over its
/// column child coordinates, else none. A stack's leaf at the row child
/// coordinates zero and the column point `r` is `t·Π_c (1 + r_c)`, `t` the
/// matrix at both zero; a claim row at row child coordinates `x_c` weighs
/// `t·Π eq(x_c, r_c)`. So the terminal relation is stated times the scale:
/// the leaf times `Π eq(x_c, r_c)` for a stack's row, the leaf times the
/// scale for any other, and the final claim times the scale. An
/// equivalence, not a batch: for every `r` with a nonzero scale the scaled
/// relation holds exactly when the relation does, whenever `r_c` was
/// drawn. The scale is zero only when some `r_c = 1`, a challenge taking
/// one value, `1/|F|` an attempt, counted beside its round's own error
/// (§3.4), not checked. Every stack's diagonal is one set of column
/// coordinates, or the statement is refused.
fn terminal_scale<V: Arith>(diags: &[Vec<(usize, usize)>], r: &[V]) -> Result<Option<V>, VerifyError> {
    let mut cols = diags.iter().filter(|d| !d.is_empty()).map(|d| d.iter().map(|&(_, b)| b).collect::<Vec<usize>>());
    let Some(first) = cols.next() else { return Ok(None) };
    if cols.any(|c| c != first) {
        return Err("shape".into());
    }
    let rc: Vec<V> = first.iter().map(|&b| r[b].clone()).collect();
    Ok(Some(morps_core::mle::eq_at(&rc, 0)))
}

/// The rounds for any [`PairSource`] backend: each round the engine's pair
/// as a phase of [`SUM_SHAPE`], the riders' scalars (if any) and the
/// challenge, returning the point, the true terminal evaluation and the kept
/// table.
fn rounds_and_terminal<S: Sinks, P: PairSource + ?Sized>(
    pair: &mut P,
    sum: F128,
    nu: usize,
    keep: usize,
    (riders, pairs, w): (&mut [crate::fold::Rider], &[RiderPair], F128),
    ch: &mut Prover<S>,
) -> (Vec<F128>, F128, Kept) {
    assert!(keep <= nu, "a kept table of {keep} variables over a {nu}-cube");
    let mut pair = Keeping { kept: if keep == nu { pair.second().to_vec() } else { Vec::new() }, pair, left: nu, keep };
    // Each round is the engine's pair as one phase, the riders' scalars as
    // the next (no phase without riders), then the challenge the pair and
    // every rider bind with (the same wire as one phase).
    let (r, sigma) = ch.phased_sum_rounds(
        "lincheck",
        (SUM_SHAPE, 1),
        nu,
        sum,
        &mut pair,
        |pair, _, _, _| {
            morps_core::probe::mark("lin.pair");
            (RoundPair::new(pair.message()), None)
        },
        |ch, pair, _| {
            morps_core::probe::mark("lin.riders");
            let alpha = crate::fold::ride_paired(riders, pairs, w, ch);
            morps_core::probe::mark("lin.pair");
            pair.fold(alpha);
            alpha
        },
    );
    morps_core::probe::mark("lin.terminal");
    let (wt, w_eval) = pair.terminal();
    morps_core::honest_assert_eq!(sigma, wt * w_eval, "lincheck: dishonest sum or tables");
    (r.into_point_top_first(), w_eval, pair.kept)
}

/// A [`PairSource`] that copies its witness table ([`PairSource::second`])
/// when `keep` variables are left unbound ([`Kept`]). It counts the
/// rounds itself: a streamed source reports its whole cube as `nu`.
struct Keeping<'p, P: ?Sized> {
    pair: &'p mut P,
    left: usize,
    keep: usize,
    kept: Kept,
}

impl<P: PairSource + ?Sized> PairSource for Keeping<'_, P> {
    fn nu(&self) -> usize {
        self.pair.nu()
    }
    fn message(&self) -> [F128; 2] {
        self.pair.message()
    }
    fn fold(&mut self, alpha: F128) {
        self.pair.fold(alpha);
        self.left -= 1;
        if self.left == self.keep {
            self.kept = self.pair.second().to_vec();
        }
    }
    fn terminal(&self) -> (F128, F128) {
        self.pair.terminal()
    }
    fn second(&self) -> &[F128] {
        self.pair.second()
    }
}

fn check_shapes(stmt: &LinStatement, matrices: &[&dyn FoldMatrixProver]) {
    assert_eq!(matrices.len(), stmt.n_matrices(), "one matrix per digest");
    for m in matrices {
        assert_eq!(m.nu_cols(), stmt.nu, "the matrices act on the witness cube");
    }
}

/// What every consumer needs from a verified lincheck: the point `r` and
/// each claim row's published value `M̃(row_i, r)`. Both sides build it,
/// the prover in `F128` and the verifier in its domain.
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use = "the lincheck's outgoing claims: discharge them or hand them on"]
pub struct LinOutput<V = F128> {
    /// The lincheck point: the engine's round challenges.
    pub r: Vec<V>,
    /// `M̃(row_i, r)` of each [`RowClaim`] times the terminal's scale
    /// (`Π_c (1 + r_c)` with a stack among the rows; one without), in
    /// claim order: the matrix
    /// itself, unweighted (a claim's scale rides its batch coefficient only).
    pub claimed: Vec<V>,
    /// Each claim row's deferred call, in claim order: the matrix at
    /// `(row_i, r)` with its row child coordinates zero
    /// ([`FoldMatrixProver::diagonal`], [`zeroed`]), the claim that leaves the
    /// level on it. For a matrix that is no stack, [`Self::claimed`] is it
    /// times the scale; for a stack, it times `Π eq(x_c, r_c)`.
    pub leaves: Vec<V>,
    /// The witness's evaluation `w̃(r)` as the verifier read it (the
    /// [`Scalar`] message, in the verifier's domain); the level's opening
    /// proves it against the commitment. The prover's is the element as its
    /// sink sent it.
    pub eval: V,
}

/// The one verifier, generic over the value domain: at
/// `Native` it decides the terminal relation; a
/// recording domain records it. Each claim row adds `λ·value` to the claimed sum and
/// `λ·scale·M̃(row, r)` to the weight side, that value the output of a leaf
/// declaring its matrix by the statement's digest
/// ([`crate::accumulate::MatrixMleLeaf`], context `matrices[j]`). Absorbs
/// nothing beyond the wire; the claim rows arrive in the domain.
#[cfg(any(test, feature = "testing"))]
pub fn check<D: Domain>(
    stmt: &LinStatement,
    claims: &[RowClaim<D::Val>],
    matrices: &[&dyn FoldMatrixProver],
    v: &mut Verifier<D>,
) -> Result<LinOutput<D::Val>, VerifyError> {
    check_with_riders(stmt, claims, &[], &[], matrices, v)
}

/// A rider of the lincheck as the verifier holds it: the column half of a
/// committed claim ([`crate::fold::RiderIn`] over the witness cube) and
/// the claim row whose published value its chain must land on.
#[derive(Clone, Debug)]
pub struct LinRider<V> {
    /// Zeroizers over the witness cube and the value entering.
    pub rider: crate::fold::RiderIn<V>,
    /// Index into the claim rows.
    pub lands_on: usize,
}

/// `check` carrying riders: their scalars read each round after the
/// engine's pair, each chain advanced by the round's challenge, and each
/// landing emitted as a relation against its claim row's published value
/// (`docs/matrix-folding.md` §13). With none it is `check`.
pub fn check_with_riders<D: Domain>(
    stmt: &LinStatement,
    claims: &[RowClaim<D::Val>],
    riders: &[LinRider<D::Val>],
    pairs: &[RiderPair],
    matrices: &[&dyn FoldMatrixProver],
    v: &mut Verifier<D>,
) -> Result<LinOutput<D::Val>, VerifyError> {
    let (m, e) = (stmt.n_matrices(), claims.len());
    if matrices.len() != m
        || claims.iter().any(|c| c.matrix >= m || c.row.len() != matrices[c.matrix].nu_rows())
        || matrices.iter().any(|d| d.nu_cols() != stmt.nu)
        || riders.iter().any(|rd| rd.rider.betas.len() != stmt.nu || rd.lands_on >= e)
        || !RiderPair::well_formed(pairs, riders.len())
    {
        return Err("shape".into());
    }

    // The RLC challenge and its weights, in the domain.
    let lambdas = tensor_weights(&v.challenges(log2_ceil(e)), e);

    // The claimed sum, in the domain. A claim row's value already carries
    // its scale, so it enters at `λ` alone ([`RowClaim`]).
    let sum = lambdas.iter().zip_eq(claims).fold(D::Val::zero(), |s, (l, c)| s.add(&l.mul(&c.value)));

    // The engine's rounds: a phase per round for the pair, and one for the
    // riders' scalars when there are riders.
    // Paired riders run as one chain at the pairs' weight.
    let w = pair_weight(&lambdas);
    let ins: Vec<&crate::fold::RiderIn<D::Val>> = riders.iter().map(|rd| &rd.rider).collect();
    let mut rider_values = crate::fold::paired_heads(&ins, pairs, &w);
    let (r, claim) = v.phased_sum_rounds::<RoundPair>("lincheck", (SUM_SHAPE, 1), stmt.nu, sum, |v, i| {
        crate::fold::ride_check_paired(v, &ins, pairs, &mut rider_values, i)
    })?;
    let r = r.into_point_top_first();

    // The evaluation and the terminal relation, in the domain. Each claim
    // row's weight is its matrix's published value at (row, r), a leaf, at
    // coefficient `λ·scale`.
    let claimed = v.run_phase(LIN_EVAL_SHAPE, 0, |src| {
        let eval = src.scalar::<Scalar>()?;
        let mut w_tilde = D::Val::zero();
        let mut claimed: Vec<D::Val> = Vec::with_capacity(e);
        let mut leaves: Vec<D::Val> = Vec::with_capacity(e);
        // A rider on each claim row's matrix lands on its leaf: the matrix
        // at `(row, r)` with the row's child coordinates zero.
        let diags: Vec<Vec<(usize, usize)>> = matrices.iter().map(|m| m.diagonal()).collect();
        let scale = terminal_scale(&diags, &r)?;
        for (lambda, c) in lambdas.iter().zip_eq(claims) {
            let m = matrices[c.matrix];
            let leaf = MatrixMleLeaf { matrix: m, digest: stmt.digests[c.matrix] };
            // A stacked matrix is one call at the point with its row child
            // coordinates zero, its row's `eq` factors here
            // (`FoldMatrixProver::diagonal`); every other matrix is its call
            // at `(row, r)`, times the scale.
            let diag = &diags[c.matrix];
            let at: Vec<D::Val> = zeroed(diag, &c.row).into_iter().chain(r.iter().cloned()).collect();
            let t = one_output(src.leaf(&leaf, &at)?, leaf.id())?;
            let term = if diag.is_empty() {
                scale.as_ref().map_or_else(|| t.clone(), |s| s.mul(&t))
            } else {
                let (rows, rs): (Vec<D::Val>, Vec<D::Val>) = diag.iter().map(|&(a, b)| (c.row[a].clone(), r[b].clone())).unzip();
                t.mul(&morps_core::mle::eq_points(&rows, &rs))
            };
            w_tilde = w_tilde.add(&lambda.mul(&c.scale).mul(&term));
            claimed.push(term);
            leaves.push(t);
        }
        // (scale·final) + (scale·W̃(r))·w̃(r) vanishes (char 2).
        let relation = scale.as_ref().map_or_else(|| claim.clone(), |s| s.mul(&claim)).add(&w_tilde.mul(&eval));
        src.emit(relation);
        // Each rider lands on its claim row's leaf: the committed claim's
        // chain ends there. A pair's chain lands on its two riders' leaves
        // at the pair's weights.
        let lands: Vec<D::Val> = riders.iter().map(|rd| leaves[rd.lands_on].clone()).collect();
        for (val, want) in rider_values.iter().zip_eq(&crate::fold::paired_landings(&lands, pairs, &w)) {
            src.emit(val.add(want));
        }
        Ok((claimed, leaves, eval))
    });
    let claimed = claimed.map_err(morps_core::error::at("lincheck"))?;

    let (claimed, leaves, eval) = claimed;
    Ok(LinOutput { r, claimed, leaves, eval })
}

// ---------------------------------------------------- streamed backend

/// [`prove_with_riders`] on the streamed backend: the same inputs, wire
/// and kept table, and no table over either cube
/// (`docs/sumcheck-kernels.md` §5). A claim row with a power form adds its
/// face to one [`Lanes`], the other rows are batched per matrix into a
/// [`SplitRows`] under which the matrix adds its columns, and
/// [`StreamPair`] pairs the weight with the bits; the rounds, rider scalars
/// and terminal are the shared body's.
pub fn prove_streamed_with_riders<S: Sinks>(
    stmt: &LinStatement,
    claims: &[RowClaim],
    riders: &mut [crate::fold::Rider],
    pairs: &[RiderPair],
    streamed: &Streamed<'_>,
    ch: &mut Prover<S>,
) -> (LinOutput, Kept) {
    let Streamed { matrices, words, ell, keep, faces } = *streamed;
    let ell = ell.min(stmt.nu - keep);
    let fold_mats: Vec<&dyn FoldMatrixProver> = matrices.iter().map(|m| *m as &dyn FoldMatrixProver).collect();
    // Every claim row with a power form has its face: the caller's, or
    // built here.
    let held = |i: usize| faces.iter().find(|f| f.claim == i).map(|f| f.face.clone());
    let faces: Vec<RowFace> = claims
        .iter()
        .enumerate()
        .filter_map(|(claim, c)| {
            let m = matrices.get(c.matrix)?;
            let face = held(claim).or_else(|| m.rider_row_fixed(&zeroed(&m.diagonal(), &c.row)))?;
            Some(RowFace { claim, face })
        })
        .collect();
    prove_sections(stmt, claims, &fold_mats, &faces, ch, |lambdas, sum, ch| {
        let mut weight = Lanes::new(words.len());
        // A claim row with a face adds it, once a child of a stacked
        // matrix at that child's `eq` factor ([`FoldMatrixProver::diagonal`]).
        for f in &faces {
            let c = &claims[f.claim];
            let diag = matrices[c.matrix].diagonal();
            let at: Vec<(usize, F128)> = (0..1usize << diag.len())
                .map(|child| {
                    diag.iter().enumerate().fold((0, lambdas[f.claim] * c.scale), |(at, e), (j, &(a, b))| {
                        if (child >> j) & 1 == 1 { (at | (1usize << b), e * c.row[a]) } else { (at, e * (F128::ONE + c.row[a])) }
                    })
                })
                .collect();
            weight.power(&f.face, &at);
        }
        // The others batched per matrix, term for term as the dense
        // backend's ([`row_weights`]), as [`SplitRows`]: every claim row on
        // a matrix summed before the matrix is touched.
        let rest = claims.iter().zip_eq(lambdas).enumerate().filter(|(i, _)| faces.iter().all(|f| f.claim != *i)).map(|(_, c)| c);
        let rows: Vec<SplitRows> = row_weights(matrices.len(), rest).iter().zip_eq(matrices).map(|(w, m)| SplitRows::of(w, m.nu_rows())).collect();
        for (m, w) in matrices.iter().zip_eq(&rows).filter(|(_, w)| !w.is_empty()) {
            m.lanes(&w.view(), 0, &mut weight);
        }
        let mut pair = StreamPair::new(weight, words, stmt.nu, ell);
        rounds_and_terminal(&mut pair, sum, stmt.nu, keep, (riders, pairs, pair_weight(lambdas)), ch)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fold::FoldScalar;
    use crate::matrix::{DenseMatrix as CoreMatrix, LinLift, RowForm, SPLIT_ROWS_MIN};
    use morps_core::channel::Message;
    use morps_core::claim::MapVal;
    use morps_core::mle::eval_mle;
    use morps_core::sym::{Fixed, Native, PadCursor, Padding, Plain, assume_fixed};
    use morps_core::testing::{SplitMix, bound};
    use morps_core::wire::ProofReader;
    use morps_field::{dot, eq_table};

    /// The riders' scalars each round of a recorded lincheck sends: the
    /// `FoldScalar` reads after each round's pair.
    fn riders_per_round(loc: &morps_core::wire::Locator) -> Vec<usize> {
        let mut per = Vec::new();
        for r in loc.reads() {
            if r.tag == RoundPair::TAG {
                per.push(0);
            } else if r.tag == FoldScalar::TAG {
                *per.last_mut().expect("a round's pair first") += 1;
            }
        }
        per
    }

    /// `w̃(r)` as a recorded lincheck sent it: its one `Scalar` message.
    fn eval_sent(log: &[u8], loc: &morps_core::wire::Locator) -> F128 {
        morps_core::wire::element_at(log, loc.locate(Scalar::TAG, 0).expect("the evaluation"))
    }

    /// Two random matrices, a witness, and three claim rows on them at
    /// row points of their own — the second weighted — all true.
    struct Instance {
        stmt: LinStatement,
        m0: CoreMatrix,
        m1: CoreMatrix,
        witness: Vec<F128>,
        claims: Vec<RowClaim>,
    }

    impl Instance {
        fn mats(&self) -> Vec<&dyn FoldMatrixProver> {
            vec![&self.m0, &self.m1]
        }
    }

    /// `scale · ⟨eq(row)ᵀ·M, w⟩`: the true value of a claim row.
    fn claim_on(m: &dyn FoldMatrixProver, matrix: usize, row: Vec<F128>, scale: F128, w: &[F128]) -> RowClaim {
        let value = scale * dot(&m.apply_transpose(&eq_table(&row)), w);
        RowClaim::scaled(matrix, row, scale, value)
    }

    fn instance(seed: u64, bits: bool) -> Instance {
        let mut s = SplitMix(seed);
        let (nu_r, nu) = (3usize, 5usize);
        let m0 = CoreMatrix { nu_rows: nu_r, nu_cols: nu, entries: s.point(1 << (nu_r + nu)) };
        let m1 = CoreMatrix { nu_rows: nu_r, nu_cols: nu, entries: s.point(1 << (nu_r + nu)) };
        let witness: Vec<F128> = if bits { (0..1usize << nu).map(|_| F128::from_u128((s.word() & 1) as u128)).collect() } else { s.point(1 << nu) };
        let claims = vec![
            claim_on(&m1, 1, s.point(nu_r), F128::ONE, &witness),
            claim_on(&m0, 0, s.point(nu_r), s.f128(), &witness),
            claim_on(&m1, 1, s.point(nu_r), F128::ONE, &witness),
        ];
        let stmt = LinStatement { digests: vec![[101u8; 32], [102u8; 32]], nu };
        Instance { stmt, m0, m1, witness, claims }
    }

    /// Claim rows through two matrices at their own row points verify; the
    /// verifier's output is the prover's; each published value is its matrix
    /// at `(row, r)`; a wrong value or a moved row point is refused.
    #[test]
    fn claim_rows_batch_into_one_sumcheck() {
        let inst = instance(0xC1A1, false);
        let mats = inst.mats();
        let mut tp = Prover::over(bound(b"lin-claims", &(&inst.stmt, &inst.claims)), Plain);
        let (pout, rec) = morps_core::testing::tamper::record(|| prove(&inst.stmt, &inst.claims, &mats, &inst.witness, &mut tp));
        let log = tp.log().to_vec();
        let check_at = |claims: &[RowClaim]| {
            let mut tv = Verifier::over(bound(b"lin-claims", &(&inst.stmt, claims)), Native, ProofReader::new(&log));
            let tv_claims = claims.assume_fixed();
            check(&inst.stmt, &tv_claims, &mats, &mut tv).map(|o| (o.map(|x| **x), *tv.challenge()))
        };
        let (out, vch) = check_at(&inst.claims).expect("claim rows verify");
        assert_eq!(out, pout);
        assert_eq!(tp.challenge(), vch, "lockstep");
        for (c, &v) in inst.claims.iter().zip(&out.claimed) {
            assert_eq!(v, mats[c.matrix].mle_rows(&[&c.row], &out.r)[0], "a claim row's published value is not M~(row, r)");
        }
        assert_eq!(eval_sent(&log, &rec.locator()), eval_mle(&inst.witness, &out.r), "the clear wire is w̃(r)");

        let mut bad = inst.claims.clone();
        bad[0].value += F128::ONE;
        assert_eq!(check_at(&bad).err(), Some(VerifyError::Reject { at: "lincheck", index: 0 }), "a wrong claim-row value verified");
        let mut moved = inst.claims.clone();
        moved[1].row[0] += F128::ONE;
        assert_eq!(check_at(&moved).err(), Some(VerifyError::Reject { at: "lincheck", index: 0 }), "a claim row at another point verified");
    }

    /// A claim row over two children's blocks is one call
    /// (`docs/recursion.md` §10.2): a row of `V` against the
    /// witness's two blocks folded at `r_c` is a claim row on `I_2 ⊗ V`
    /// ([`crate::matrix::Stacked`]) at `x ‖ r_c`. It verifies on both backends;
    /// its one deferred call (the tape's only leaf) is `V`'s lift at `(x, r)`,
    /// which is `Ṽ(x, r')·(1 + r_b)`, `r'` the point with the child's column
    /// coordinate zero; its published value, the terminal's term, is
    /// that leaf times `eq(r_c, r_b)`; a rider on `V` lands on the same call;
    /// the level's claim is decided from `V` alone; a false value is refused.
    #[test]
    fn a_stacked_claim_row_is_one_call() {
        use crate::matrix::{OffsetLifted, Stacked};
        use morps_core::claim::DeferredCall;
        let mut s = SplitMix(0x57AC);
        // V: 2^2 × 2^3, lifted into 2^5 × 2^6; the child is row 2 and
        // column 3.
        let (vr, vc, nr, nc) = (2usize, 3usize, 5usize, 6usize);
        let v = CoreMatrix { nu_rows: vr, nu_cols: vc, entries: s.point(1 << (vr + vc)) };
        let lift = OffsetLifted::new(&v, nr, nc, 0);
        let stacked = Stacked::new(OffsetLifted::new(&v, nr, nc, 0), 2).expect("a stack of two");
        assert_eq!(stacked.diagonal(), vec![(vr, vc)]);
        // Two distinct children's blocks of bits, and nothing past them.
        let mut w = vec![F128::ZERO; 1 << nc];
        for x in &mut w[..1 << (vc + 1)] {
            *x = F128::from_u128((s.word() & 1) as u128);
        }
        assert_ne!(w[..1 << vc], w[1 << vc..1 << (vc + 1)], "two distinct children");
        let words: Vec<u64> = w.chunks(64).map(|c| c.iter().enumerate().fold(0u64, |a, (i, b)| a | ((b.to_u128() as u64) << i))).collect();
        let lin_stack = Stacked::new(LinLift::low(&v, nr, nc), 2).expect("a stack of two");
        let (x, r_c) = (s.point(vr), s.f128());
        let row: Vec<F128> = x.iter().copied().chain([r_c, F128::ZERO, F128::ZERO]).collect();
        let fold = |c: usize| dot(&v.apply_transpose(&eq_table(&x)), &w[c << vc..(c + 1) << vc]);
        let value = (F128::ONE + r_c) * fold(0) + r_c * fold(1);
        assert_eq!(value, dot(&stacked.apply_transpose(&eq_table(&row)), &w), "the stack is the fold at r_c");
        let claims = vec![RowClaim::new(0, row.clone(), value)];
        let stmt = LinStatement { digests: vec![[103u8; 32]], nu: nc };
        let mats: Vec<&dyn FoldMatrixProver> = vec![&stacked];
        // A claim on V itself, child 0's block, riding the lincheck.
        let beta = s.point(nc);
        let x0: Vec<F128> = x.iter().copied().chain([F128::ZERO; 3]).collect();
        let rider_table = lift.apply_transpose(&eq_table(&x0));
        let sigma = morps_core::mle::eval_mle(&rider_table, &beta);
        let run = |claims: &[RowClaim], streamed: bool| {
            let mut tp = Prover::over(bound(b"lin-stack", &(&stmt, claims)), Plain);
            let mut riders = vec![crate::fold::Rider::new(rider_table.clone(), beta.clone(), sigma)];
            let (out, _) = if streamed {
                let lin: Vec<&dyn ColumnWeight> = vec![&lin_stack];
                let st = Streamed { matrices: &lin, words: &words, ell: 3, keep: 0, faces: &[] };
                prove_streamed_with_riders(&stmt, claims, &mut riders, &[], &st, &mut tp)
            } else {
                prove_with_riders(&stmt, claims, &mut riders, &[], &Materialized { matrices: &mats, witness: &w, keep: 0, faces: &[] }, &mut tp)
            };
            (out, tp.challenge(), tp.log().to_vec())
        };
        let riders_in = [LinRider { rider: crate::fold::RiderIn { betas: beta.clone(), sigma }, lands_on: 0 }];
        // The rider's claim is the caller's, handed in: nothing here fixes it.
        let riders_fixed: Vec<LinRider<Fixed<F128>>> = riders_in
            .iter()
            .map(|r| LinRider {
                rider: crate::fold::RiderIn { betas: r.rider.betas.iter().map(|&y| assume_fixed(y)).collect(), sigma: assume_fixed(r.rider.sigma) },
                lands_on: r.lands_on,
            })
            .collect();
        let check_at = |bytes: &[u8], claims: &[RowClaim]| {
            let mut tv = Verifier::over(bound(b"lin-stack", &(&stmt, claims)), Native, ProofReader::new(bytes));
            let tv_claims = claims.assume_fixed();
            check_with_riders(&stmt, &tv_claims, &riders_fixed, &[], &mats, &mut tv).map(|o| (o.map(|x| **x), *tv.challenge()))
        };
        let (pout, pch, log) = run(&claims, false);
        let (out, vch) = check_at(&log, &claims).expect("the stacked claim row verifies");
        assert_eq!(out, pout);
        assert_eq!(pch, vch, "lockstep");
        let (sout, sch, slog) = run(&claims, true);
        assert!((&slog, &sout, sch) == (&log, &pout, pch), "the streamed backend is the dense one");
        let r0: Vec<F128> = out.r.iter().enumerate().map(|(i, &y)| if i == vc { F128::ZERO } else { y }).collect();
        let t = lift.mle_rows(&[&x0], &r0)[0];
        let leaf = t * (F128::ONE + out.r[vc]);
        assert_eq!(out.leaves[0], leaf, "the leaf is V's lift at the zeroed point times 1 + r_b");
        assert_eq!(out.leaves[0], lift.mle_rows(&[&x0], &out.r)[0], "the leaf is V's lift at (x, r)");
        assert_eq!(out.claimed[0], leaf * (F128::ONE + r_c + out.r[vc]), "the published value is the leaf times eq(r_c, r_b)");
        // The recorded check makes one call, V's lift's. A recording binds
        // through its constructor, under a placeholder key: a raw absorb has
        // no event, and the recorder refuses one.
        let mut tt = Verifier::keyed(morps_core::transcript::Keyed::new(b"lin-stack", &[0u8; 32]), morps_core::trace::Trace::new(), ProofReader::new(&log));
        let traced: Vec<RowClaim<Fixed<morps_core::trace::Traced>>> = claims
            .iter()
            .map(|c| RowClaim {
                matrix: c.matrix,
                row: c.row.iter().map(|&y| assume_fixed(morps_core::sym::Ring::from_f128(y))).collect(),
                scale: morps_core::sym::Arith::one(),
                value: assume_fixed(morps_core::sym::Ring::from_f128(c.value)),
            })
            .collect();
        let traced_riders: Vec<LinRider<Fixed<morps_core::trace::Traced>>> = riders_in
            .iter()
            .map(|r| LinRider {
                rider: crate::fold::RiderIn {
                    betas: r.rider.betas.iter().map(|&y| assume_fixed(morps_core::sym::Ring::from_f128(y))).collect(),
                    sigma: assume_fixed(morps_core::sym::Ring::from_f128(r.rider.sigma)),
                },
                lands_on: r.lands_on,
            })
            .collect();
        let _ = check_with_riders(&stmt, &traced, &traced_riders, &[], &mats, &mut tt).expect("it records");
        let tape = tt.into_domain().take_tape();
        assert_eq!(tape.calls.len(), 1, "one deferred call");
        let low = DeferredCall::of(&MatrixMleLeaf { matrix: &lift, digest: [103u8; 32] }).expect("a call");
        let got = DeferredCall { id: tape.calls[0].id.clone(), param: tape.calls[0].param.clone(), digest: [103u8; 32] };
        assert_eq!(got, low, "the call is V's lift at the low corner");
        // Two lifted rows would be two objects: the second block's lift is
        // another call.
        let second = OffsetLifted::new(&v, nr, nc, 1 << vc);
        let high = DeferredCall::of(&MatrixMleLeaf { matrix: &second, digest: [103u8; 32] }).expect("a call");
        assert_ne!(high, low, "a lifted pair is two claims");
        // A false value is refused, against the honest wire: the prover
        // cannot run on a false sum (its terminal debug-asserts one), so
        // the tamper is the verifier's claim, as in the other claim tests.
        let mut wrong = claims.clone();
        wrong[0].value += F128::ONE;
        assert_eq!(check_at(&log, &wrong).err(), Some(VerifyError::Reject { at: "lincheck", index: 0 }), "a false stacked claim row verified");
        // The rider's scalars and the lincheck's wire, every element moved
        // and every message lied about ([`morps_core::testing::tamper`]).
        use morps_core::testing::tamper::{Cells, Plan, lie_sweep, record, sweep};
        let (log, rec) = record(|| run(&claims, false).2);
        let check = |b: &[u8]| {
            let mut tv = Verifier::over(bound(b"lin-stack", &(&stmt, &claims)), Native, ProofReader::new(b));
            let tv_claims = claims.assume_fixed();
            let _ = check_with_riders(&stmt, &tv_claims, &riders_fixed, &[], &mats, &mut tv)?;
            tv.finish()
        };
        sweep("lincheck with a rider wire", &log, &Cells::sent(&rec, 0), Plan::Full, check).assert_sound();
        lie_sweep("lincheck with a rider lies", Plan::Full, &[], || run(&claims, false).2, |b: &Vec<u8>| check(b)).assert_sound();
    }

    /// **A stack's rider pairs with another matrix's at one point**:
    /// a claim row on a matrix `U` and one on the stack `I_2 ⊗ V`, the
    /// terminal scaled by `1 + r_b`, and a rider on each at one column
    /// point `β` (the `V` rider's row child coordinate zero, its column
    /// child coordinate `β_b`, as the level states a child's claim on `V`
    /// beside its unpack claim). Both claims are the dense computation's,
    /// the pair sends one scalar a round, each rider lands on its row's
    /// leaf, and every moved scalar and lie, and either claim moved, are
    /// refused.
    #[test]
    fn a_stacks_rider_pairs_with_another_at_one_point() {
        use crate::fold::{Rider, RiderIn};
        use crate::matrix::{OffsetLifted, Stacked};
        use morps_core::testing::tamper::{Cells, Plan, lie_sweep, record, sweep};
        let mut s = SplitMix(0x57AD);
        let (vr, vc, nr, nc) = (2usize, 3usize, 5usize, 6usize);
        let v = CoreMatrix { nu_rows: vr, nu_cols: vc, entries: s.point(1 << (vr + vc)) };
        let u = CoreMatrix { nu_rows: vr, nu_cols: vc + 1, entries: s.point(1 << (vr + vc + 1)) };
        let (lift, ulift) = (OffsetLifted::new(&v, nr, nc, 0), OffsetLifted::new(&u, nr, nc, 0));
        let stacked = Stacked::new(OffsetLifted::new(&v, nr, nc, 0), 2).expect("a stack of two");
        let w: Vec<F128> = (0..1usize << nc).map(|i| if i < 1 << (vc + 1) { F128::from_u128((s.word() & 1) as u128) } else { F128::ZERO }).collect();
        let mats: Vec<&dyn FoldMatrixProver> = vec![&ulift, &stacked];
        let (xu, xv, r_c) = (s.point(nr), s.point(vr), s.f128());
        let row_v: Vec<F128> = xv.iter().copied().chain([r_c, F128::ZERO, F128::ZERO]).collect();
        let dense = |m: &dyn FoldMatrixProver, row: &[F128]| dot(&m.apply_transpose(&eq_table(row)), &w);
        let claims = vec![RowClaim::new(0, xu.clone(), dense(&ulift, &xu)), RowClaim::new(1, row_v.clone(), dense(&stacked, &row_v))];
        let stmt = LinStatement { digests: vec![[104u8; 32], [103u8; 32]], nu: nc };
        // The riders: `U` at its row, `V` at the row with its child
        // coordinate zero; one column point.
        let beta = s.point(nc);
        let xv0: Vec<F128> = xv.iter().copied().chain([F128::ZERO; 3]).collect();
        let tables = [ulift.apply_transpose(&eq_table(&xu)), lift.apply_transpose(&eq_table(&xv0))];
        assert_eq!(tables[1], stacked.apply_transpose(&eq_table(&xv0)), "V's rider is the stack's row at child zero");
        let truth = tables.clone().map(|t| morps_core::mle::eval_mle(&t, &beta));
        let pair = [RiderPair { first: 0, second: 1 }];
        let prove = |sigmas: [F128; 2]| {
            let mut tp = Prover::over(bound(b"lin-stack-pair", &(&stmt, &claims)), Plain);
            let mut riders: Vec<Rider> = tables.iter().zip(sigmas).map(|(t, sg)| Rider::new(t.clone(), beta.clone(), sg)).collect();
            let (out, _) = prove_with_riders(&stmt, &claims, &mut riders, &pair, &Materialized { matrices: &mats, witness: &w, keep: 0, faces: &[] }, &mut tp);
            (out, tp.log().to_vec())
        };
        let check = |bytes: &[u8], sigmas: [F128; 2]| {
            let riders: Vec<LinRider<Fixed<F128>>> = (0..2)
                .map(|i| LinRider { rider: RiderIn { betas: beta.iter().map(|&y| assume_fixed(y)).collect(), sigma: assume_fixed(sigmas[i]) }, lands_on: i })
                .collect();
            let mut tv = Verifier::over(bound(b"lin-stack-pair", &(&stmt, &claims)), Native, ProofReader::new(bytes));
            let out = check_with_riders(&stmt, &claims.assume_fixed(), &riders, &pair, &mats, &mut tv)?;
            tv.finish()?;
            Ok::<_, VerifyError>(out.map(|x| **x))
        };
        let (pout, log) = prove(truth);
        let out = check(&log, truth).expect("the pair verifies");
        assert_eq!(out, pout, "both sides' output");
        assert_eq!(out.leaves[1], lift.mle_rows(&[&xv0], &out.r)[0], "V's leaf is its lift at (x, r)");
        assert_eq!(
            [out.leaves[0], out.leaves[1]],
            [morps_core::mle::eval_mle(&tables[0], &out.r), morps_core::mle::eval_mle(&tables[1], &out.r)],
            "each rider lands on its row's leaf"
        );
        let (log, rec) = record(|| prove(truth).1);
        assert_eq!(riders_per_round(&rec.locator()), vec![1; nc], "one scalar a round");
        sweep("a stack's pair wire", &log, &Cells::sent(&rec, 0), Plan::Full, |b: &[u8]| check(b, truth).map(drop)).assert_sound();
        lie_sweep("a stack's pair lies", Plan::Full, &[], || prove(truth).1, |b: &Vec<u8>| check(b, truth).map(drop)).assert_sound();
        for k in 0..2 {
            let mut moved = truth;
            moved[k] += F128::ONE;
            assert_eq!(check(&log, moved).err(), Some(VerifyError::Reject { at: "lincheck", index: 1 }), "rider {k}'s claim moved");
        }
    }

    /// Two riders whose column points are one go as a pair ([`RiderPair`],
    /// `docs/matrix-folding.md` §13.14): one scalar a round. Every moved
    /// scalar and lie and either claim moved are refused, and two riders
    /// whose points differ at one coordinate, paired, are refused honest.
    #[test]
    fn riders_at_one_point_go_as_a_pair() {
        let inst = instance(0x9A12, false);
        let (mats, nu) = (inst.mats(), inst.stmt.nu);
        let mut s = SplitMix(0x9A13);
        let beta = s.point(nu);
        let other = beta.clone();
        // A committed claim on each of the first two claim rows' matrices,
        // at the rows' points and these columns.
        let table = |i: usize| mats[inst.claims[i].matrix].apply_transpose(&eq_table(&inst.claims[i].row));
        let sigmas = [morps_core::mle::eval_mle(&table(0), &beta), morps_core::mle::eval_mle(&table(1), &other)];
        let pair = [RiderPair { first: 0, second: 1 }];
        let prove = |sigmas: [F128; 2]| {
            let mut tp = Prover::over(bound(b"lin-pair", &(&inst.stmt, &inst.claims)), Plain);
            let mut riders = vec![crate::fold::Rider::new(table(0), beta.clone(), sigmas[0]), crate::fold::Rider::new(table(1), other.clone(), sigmas[1])];
            let _ = prove_with_riders(
                &inst.stmt,
                &inst.claims,
                &mut riders,
                &pair,
                &Materialized { matrices: &mats, witness: &inst.witness, keep: 0, faces: &[] },
                &mut tp,
            );
            tp.log().to_vec()
        };
        let check = |bytes: &[u8], sigmas: [F128; 2], pairs: &[RiderPair]| {
            let riders: Vec<LinRider<Fixed<F128>>> = [(&beta, 0), (&other, 1)]
                .into_iter()
                .map(|(b, i)| LinRider {
                    rider: crate::fold::RiderIn { betas: b.iter().map(|&y| assume_fixed(y)).collect(), sigma: assume_fixed(sigmas[i]) },
                    lands_on: i,
                })
                .collect();
            let mut tv = Verifier::over(bound(b"lin-pair", &(&inst.stmt, &inst.claims)), Native, ProofReader::new(bytes));
            let _ = check_with_riders(&inst.stmt, &inst.claims.assume_fixed(), &riders, pairs, &mats, &mut tv)?;
            tv.finish()
        };
        let log = prove(sigmas);
        check(&log, sigmas, &pair).expect("the honest pair verifies");
        {
            use morps_core::testing::tamper::{Cells, Plan, lie_sweep, record, sweep};
            let (log, rec) = record(|| prove(sigmas));
            let per = riders_per_round(&rec.locator());
            assert_eq!(per, vec![1; nu], "one scalar a round");
            sweep("paired riders wire", &log, &Cells::sent(&rec, 0), Plan::Full, |b: &[u8]| check(b, sigmas, &pair)).assert_sound();
            lie_sweep("paired riders lies", Plan::Full, &[], || prove(sigmas), |b: &Vec<u8>| check(b, sigmas, &pair)).assert_sound();
        }
        for k in 0..2 {
            let mut moved = sigmas;
            moved[k] += F128::ONE;
            assert_eq!(check(&log, moved, &pair).err(), Some(VerifyError::Reject { at: "lincheck", index: 1 }), "rider {k}'s claim moved");
        }
        // Two points that differ at coordinate 1, paired: the verifier steps
        // both at the first's zeroizer, and the honest riders do not land.
        let mut apart = beta.clone();
        apart[1] = s.f128();
        let truth = morps_core::mle::eval_mle(&table(1), &apart);
        let mut tp = Prover::over(bound(b"lin-pair", &(&inst.stmt, &inst.claims)), Plain);
        let mut riders = vec![crate::fold::Rider::new(table(0), beta.clone(), sigmas[0]), crate::fold::Rider::new(table(1), apart.clone(), truth)];
        let _ = prove_with_riders(
            &inst.stmt,
            &inst.claims,
            &mut riders,
            &pair,
            &Materialized { matrices: &mats, witness: &inst.witness, keep: 0, faces: &[] },
            &mut tp,
        );
        let riders: Vec<LinRider<Fixed<F128>>> = [(&beta, 0, sigmas[0]), (&apart, 1, truth)]
            .into_iter()
            .map(|(b, i, v)| LinRider {
                rider: crate::fold::RiderIn { betas: b.iter().map(|&y| assume_fixed(y)).collect(), sigma: assume_fixed(v) },
                lands_on: i,
            })
            .collect();
        let bytes = tp.log().to_vec();
        let mut tv = Verifier::over(bound(b"lin-pair", &(&inst.stmt, &inst.claims)), Native, ProofReader::new(&bytes));
        let verdict = check_with_riders(&inst.stmt, &inst.claims.assume_fixed(), &riders, &pair, &mats, &mut tv).and_then(|_| tv.finish());
        assert_eq!(verdict.err(), Some(VerifyError::Reject { at: "lincheck", index: 1 }), "riders at two points paired as at one");
    }

    /// **The apart round's forgery is refused:** two riders at points that
    /// differ at coordinate 1, the first claim moved by one, the two
    /// scalars of the round that binds coordinate 1 moved by the forgery's
    /// `d₁ = w·d₂`, `d₂ = Δ / (w·(β₁ + β₂))`. Under a pair that round
    /// cancelled the pair's error at every challenge; the two riders now go
    /// alone, and the false claim is refused with honest messages and with
    /// the moved ones.
    #[test]
    fn a_false_claim_is_refused_whatever_the_round_apart_sends() {
        use morps_core::testing::tamper::{lies, record};
        let inst = instance(0x9A12, false);
        let (mats, nu) = (inst.mats(), inst.stmt.nu);
        let mut s = SplitMix(0x9A13);
        let beta = s.point(nu);
        let mut other = beta.clone();
        other[1] = s.f128();
        let table = |i: usize| mats[inst.claims[i].matrix].apply_transpose(&eq_table(&inst.claims[i].row));
        let truth = [morps_core::mle::eval_mle(&table(0), &beta), morps_core::mle::eval_mle(&table(1), &other)];
        let sigmas = [truth[0] + F128::ONE, truth[1]];
        let apart: [RiderPair; 0] = [];
        let prove = || {
            let mut tp = Prover::over(bound(b"lin-pair", &(&inst.stmt, &inst.claims)), Plain);
            let mut riders = vec![crate::fold::Rider::new(table(0), beta.clone(), sigmas[0]), crate::fold::Rider::new(table(1), other.clone(), sigmas[1])];
            let _ = prove_with_riders(
                &inst.stmt,
                &inst.claims,
                &mut riders,
                &apart,
                &Materialized { matrices: &mats, witness: &inst.witness, keep: 0, faces: &[] },
                &mut tp,
            );
            tp.log().to_vec()
        };
        let check = |bytes: &[u8]| {
            let riders: Vec<LinRider<Fixed<F128>>> = [(&beta, 0), (&other, 1)]
                .into_iter()
                .map(|(b, i)| LinRider {
                    rider: crate::fold::RiderIn { betas: b.iter().map(|&y| assume_fixed(y)).collect(), sigma: assume_fixed(sigmas[i]) },
                    lands_on: i,
                })
                .collect();
            let mut tv = Verifier::over(bound(b"lin-pair", &(&inst.stmt, &inst.claims)), Native, ProofReader::new(bytes));
            let _ = check_with_riders(&inst.stmt, &inst.claims.assume_fixed(), &riders, &apart, &mats, &mut tv)?;
            tv.finish()
        };
        let (log, rec) = morps_core::honesty::dishonest(|| record(prove));
        assert!(check(&log).is_err(), "the false claim with honest messages is refused");
        // The round that binds coordinate 1 sends the riders' two scalars;
        // the batch point is the run's first squeeze.
        let round = nu - 1 - 1;
        let pairs: Vec<usize> = (0..rec.sent.len()).filter(|&k| rec.sent[k].tag == RoundPair::TAG).collect();
        let (f1, f2) = (pairs[round] + 1, pairs[round] + 2);
        assert!([f1, f2].iter().all(|&k| rec.sent[k].tag == FoldScalar::TAG), "the round's two scalars");
        let w = pair_weight(&tensor_weights(&rec.squeezes[..log2_ceil(inst.claims.len())], inst.claims.len()));
        let d2 = (sigmas[0] + truth[0]) * (w * (beta[1] + other[1])).invert().expect("apart");
        let (moved, _) = lies(&[(f1, 0, w * d2), (f2, 0, d2)], prove);
        assert!(check(&moved).is_err(), "a false claim landed through the round apart");
    }

    /// A weighted claim row (`docs/matrix-folding.md` §4) rides its scale into
    /// the batch coefficient. At `scale = 1` the wire, transcript and output
    /// equal the unweighted claim's. At another nonzero scale the honest prover
    /// verifies, the published value is the matrix unweighted, and the unscaled
    /// value (or the scaled value at scale one) is refused. At scale zero the
    /// row claims zero, and a nonzero value is refused.
    #[test]
    fn a_weighted_claim_row_enters_at_lambda_scale() {
        let inst = instance(0x5CA1, false);
        let mats = inst.mats();
        let mut s = SplitMix(0x5CA1E);
        let row = s.point(3);
        // The row's true contraction, `⟨eq(row)ᵀ·m1, w⟩`.
        let bare = dot(&inst.m1.apply_transpose(&eq_table(&row)), &inst.witness);
        let run = |claims: &[RowClaim]| {
            let mut tp = Prover::over(bound(b"lin-scale", &(&inst.stmt, claims)), Plain);
            let out = prove(&inst.stmt, claims, &mats, &inst.witness, &mut tp);
            (out, tp.challenge(), tp.log().to_vec())
        };
        let check_at = |bytes: &[u8], claims: &[RowClaim]| {
            let mut tv = Verifier::over(bound(b"lin-scale", &(&inst.stmt, claims)), Native, ProofReader::new(bytes));
            let tv_claims = claims.assume_fixed();
            let out = check(&inst.stmt, &tv_claims, &mats, &mut tv);
            out.map(|o| (o.map(|x| **x), *tv.challenge()))
        };

        // Scale one is the unweighted row: `RowClaim::new`'s own scale,
        // and the same run either way.
        let unweighted = RowClaim::new(1, row.clone(), bare);
        assert_eq!(unweighted.scale, F128::ONE, "an unweighted claim row is not at scale one");
        let at_one = RowClaim::scaled(1, row.clone(), F128::ONE, bare);
        let (o_bare, ch_bare, l_bare) = run(std::slice::from_ref(&unweighted));
        let (o_one, ch_one, l_one) = run(std::slice::from_ref(&at_one));
        assert!((&l_bare, &o_bare, ch_bare) == (&l_one, &o_one, ch_one), "a row weighted by one moved the wire");
        let _ = check_at(&l_one, std::slice::from_ref(&unweighted)).expect("the unweighted row verifies at one's wire");
        let _ = check_at(&l_bare, std::slice::from_ref(&at_one)).expect("the row at scale one verifies at the unweighted wire");

        // A scale that is neither zero nor one: the weighted claim is
        // carried, and the published value is the matrix itself.
        let scale = s.point(1)[0];
        assert!(scale != F128::ZERO && scale != F128::ONE, "the test's scale is trivial");
        let weighted = RowClaim::scaled(1, row.clone(), scale, scale * bare);
        let (pout, pch, log) = run(std::slice::from_ref(&weighted));
        let (out, vch) = check_at(&log, std::slice::from_ref(&weighted)).expect("a weighted claim row verifies");
        assert_eq!(out, pout);
        assert_eq!(pch, vch, "lockstep");
        assert_eq!(out.claimed[0], inst.m1.mle(&row, &out.r), "a weighted row published a weighted value");

        // The unscaled value at that scale, and the scaled value at scale
        // one, are two different statements — both refused.
        let unscaled = RowClaim::scaled(1, row.clone(), scale, bare);
        assert_eq!(
            check_at(&log, &[unscaled]).err(),
            Some(VerifyError::Reject { at: "lincheck", index: 0 }),
            "an unscaled value verified at a scale of its own"
        );
        let mis_scaled = RowClaim::new(1, row.clone(), scale * bare);
        assert_eq!(check_at(&log, &[mis_scaled]).err(), Some(VerifyError::Reject { at: "lincheck", index: 0 }), "a scaled value verified at scale one");

        // Scale zero: total, and claiming zero.
        let vanishing = RowClaim::scaled(1, row.clone(), F128::ZERO, F128::ZERO);
        let (_, _, log) = run(std::slice::from_ref(&vanishing));
        let _ = check_at(&log, std::slice::from_ref(&vanishing)).expect("a vanishing scale is a claim on nothing");
        let nonzero = RowClaim::scaled(1, row.clone(), F128::ZERO, F128::ONE);
        assert_eq!(check_at(&log, &[nonzero]).err(), Some(VerifyError::Reject { at: "lincheck", index: 0 }), "a nonzero value verified at a vanishing scale");
    }

    /// The published claims are honest fold-engine claims: each claim row's
    /// `M̃(row, r)` folds onto its matrix's terminal.
    #[test]
    fn the_published_claims_fold() {
        let inst = instance(0x11CC, false);
        let mats = inst.mats();
        let mut tp = Prover::over(bound(b"lin-test", &(&inst.stmt, &inst.claims)), Plain);
        let pout = prove(&inst.stmt, &inst.claims, &mats, &inst.witness, &mut tp);
        let mut tv = Verifier::over(bound(b"lin-test", &(&inst.stmt, &inst.claims)), Native, ProofReader::new(tp.log()));
        let tv_claims = inst.claims.assume_fixed();
        let out = check(&inst.stmt, &tv_claims, &mats, &mut tv).expect("verifies").map(|x| **x);
        assert_eq!(out, pout);

        let claims: Vec<morps_core::claim::MatClaim> = inst
            .claims
            .iter()
            .zip(&out.claimed)
            .map(|(c, &value)| morps_core::claim::MatClaim::tensor(morps_core::claim::MatPoint::new(&c.row, &out.r), value))
            .collect();
        let fstmt = crate::fold::FoldStatement {
            n_matrices: 2,
            dims: (3, inst.stmt.nu),
            matrix_of: inst.claims.iter().map(|c| c.matrix).collect(),
            // Published claims: public points, so they batch.
            n_committed: 0,
            clear: crate::fold::PublicStream::Batched,
        };
        let mut fp = Prover::over(bound(b"lin-fold", &(&fstmt, &claims)), Plain);
        let _ = crate::fold::prove(&fstmt, &mats, &claims, &mut fp);
        let mut tfv = Verifier::over(bound(b"lin-fold", &(&fstmt, &claims)), Native, ProofReader::new(fp.log()));

        let leaves: Vec<MatrixMleLeaf> = mats.iter().zip(&inst.stmt.digests).map(|(m, &digest)| MatrixMleLeaf { matrix: *m, digest }).collect();
        let terminals: Vec<&dyn morps_core::sym::Leaf> = leaves.iter().map(|l| l as &dyn morps_core::sym::Leaf).collect();
        let lifted = crate::fold::public_claims(&claims, &Native);
        let _ = crate::fold::check("the published claims' fold", &fstmt, &lifted, &terminals, &mut tfv).expect("published claims fold");
    }

    /// Tampering any wire element, a dishonest prover's lie at any message,
    /// or evaluating a published value on another matrix, is rejected by
    /// the Native check.
    #[test]
    fn wire_corruption_rejected() {
        let inst = instance(0xC0FF, false);
        let mats = inst.mats();
        let check_with = |bytes: &[u8], mats: &[&dyn FoldMatrixProver]| {
            let mut tv = Verifier::over(bound(b"lin-test", &(&inst.stmt, &inst.claims)), Native, ProofReader::new(bytes));
            let tv_claims = inst.claims.assume_fixed();
            check(&inst.stmt, &tv_claims, mats, &mut tv).and_then(|o| tv.finish().map(|_| o))
        };
        // The stream, every element moved and every message lied about
        // ([`morps_core::testing::tamper`]).
        use morps_core::testing::tamper::{Cells, Plan, lie_sweep, record, sweep};
        let prove_log = || {
            let mut tp = Prover::over(bound(b"lin-test", &(&inst.stmt, &inst.claims)), Plain);
            let _ = prove(&inst.stmt, &inst.claims, &mats, &inst.witness, &mut tp);
            tp.log().to_vec()
        };
        let check = |b: &[u8]| check_with(b, &mats).map(drop);
        let (log, rec) = record(prove_log);
        sweep("lincheck wire", &log, &Cells::sent(&rec, 0), Plan::Full, check).assert_sound();
        lie_sweep("lincheck lies", Plan::Full, &[], prove_log, |b: &Vec<u8>| check(b)).assert_sound();
        // A published value is a leaf output: the leaf over another
        // matrix is a different weight, and the terminal refuses it.
        let other = CoreMatrix { nu_rows: inst.m0.nu_rows, nu_cols: inst.m0.nu_cols, entries: SplitMix(0xC0FE).point(inst.m0.entries.len()) };
        let wrong: Vec<&dyn FoldMatrixProver> = vec![&other, &inst.m1];
        assert_eq!(check_with(&log, &wrong).err(), Some(VerifyError::Reject { at: "lincheck", index: 0 }), "published value escaped the terminal");
    }

    /// The streaming backend against the dense reference, clear and
    /// masked: byte-identical wire across phase-switch positions.
    #[test]
    fn streamed_prove_matches_dense() {
        let mut s = SplitMix(0x57BE);
        for rho_case in [false, true] {
            let inst = instance(0x57BE ^ rho_case as u64, true);
            let blinders = s.point(element_count(inst.stmt.nu));
            let mats = inst.mats();
            // A runtime choice of mode becomes two monomorphic branches.
            let dense_wire = if rho_case {
                let mut mask = PadCursor::new(blinders.clone());
                let mut ch = Prover::over(bound(b"lin-stream", &(&inst.stmt, &inst.claims)), Padding::new(&mut mask));
                let _ = prove(&inst.stmt, &inst.claims, &mats, &inst.witness, &mut ch);
                ch.log().to_vec()
            } else {
                let mut ch = Prover::over(bound(b"lin-stream", &(&inst.stmt, &inst.claims)), Plain);
                let _ = prove(&inst.stmt, &inst.claims, &mats, &inst.witness, &mut ch);
                ch.log().to_vec()
            };

            let words = morps_core::bits::Bits::from_fn(inst.witness.len(), |i| !inst.witness[i].is_zero()).into_words();
            let lmats: Vec<&dyn ColumnWeight> = vec![&inst.m0, &inst.m1];
            for ell in [0usize, 2, inst.stmt.nu] {
                let streamed = Streamed { matrices: &lmats, words: &words, ell, keep: 0, faces: &[] };
                let sw = if rho_case {
                    let mut mask = PadCursor::new(blinders.clone());
                    let mut ch = Prover::over(bound(b"lin-stream", &(&inst.stmt, &inst.claims)), Padding::new(&mut mask));
                    let _ = prove_streamed_with_riders(&inst.stmt, &inst.claims, &mut [], &[], &streamed, &mut ch);
                    ch.log().to_vec()
                } else {
                    let mut ch = Prover::over(bound(b"lin-stream", &(&inst.stmt, &inst.claims)), Plain);
                    let _ = prove_streamed_with_riders(&inst.stmt, &inst.claims, &mut [], &[], &streamed, &mut ch);
                    ch.log().to_vec()
                };
                assert_eq!(sw, dense_wire, "the stream: the rounds and the evaluation (ℓ={ell})");
            }
        }
    }

    /// The √-split is the table (`docs/sumcheck-kernels.md` §3): each
    /// term's two half tables, indexed, are `EqSum::table`'s weight, for points
    /// with Boolean coordinates on either side of the split and dense ones,
    /// across the [`SplitRows`] threshold.
    #[test]
    fn the_split_row_weight_is_the_dense_one() {
        let mut s = SplitMix(0x5911);
        for n in [3usize, SPLIT_ROWS_MIN - 1, SPLIT_ROWS_MIN, SPLIT_ROWS_MIN + 1] {
            let mut w = EqSum::new();
            let mut boolean = s.point(n);
            boolean[0] = F128::ONE;
            boolean[n / 2] = F128::ZERO;
            boolean[n - 1] = F128::ONE;
            for p in [s.point(n), boolean, s.point(n)] {
                w.push(s.f128(), p);
            }
            let split = SplitRows::of(&w, n);
            assert_eq!(split.table(), w.table(n), "n = {n}");
            assert!(!split.is_empty());
            match &split.form {
                RowForm::Split(terms) => {
                    assert!(n >= SPLIT_ROWS_MIN, "form at n = {n}");
                    let held: usize = terms.iter().map(|t| t.eq.held()).sum();
                    assert!(held < 1usize << n, "the split holds {held} entries, the table 2^{n}");
                }
                RowForm::Dense(_) => assert!(n < SPLIT_ROWS_MIN, "form at n = {n}"),
                RowForm::Empty => panic!("n = {n}: a weight with rows is not empty"),
            }
        }
        // No rows, no weight: the oracle skips the matrix exactly as
        // `eqmat::transpose_into` skips an empty `EqSum`.
        let empty = SplitRows::of(&EqSum::new(), 20);
        assert!(empty.is_empty() && empty.view().is_empty());
    }

    /// [`RowWeight::add_range`] against [`RowWeight::at`], in both forms, for
    /// blocks straddling the split's high-half boundary.
    #[test]
    fn the_block_faces_are_the_per_index_one() {
        let mut s = SplitMix(0xB10C);
        for n in [5usize, SPLIT_ROWS_MIN + 1] {
            let mut w = EqSum::new();
            for _ in 0..2 {
                w.push(s.f128(), s.point(n));
            }
            let split = SplitRows::of(&w, n);
            let (v, table) = (split.view(), split.table());
            let lo_vars = match &split.form {
                RowForm::Split(_) => n / 2,
                _ => n,
            };
            let mut cases = vec![(0usize, 1usize << n), (3, 5), ((1 << lo_vars) - 7, 20)];
            cases.retain(|&(r0, len)| r0 + len <= 1 << n);
            for (r0, len) in cases {
                let scale = s.f128();
                let mut got = vec![F128::ZERO; len];
                v.add_range(r0, scale, &mut got);
                let want: Vec<F128> = (0..len).map(|i| scale * table[r0 + i]).collect();
                assert_eq!(got, want, "add_range n={n} r0={r0} len={len}");
            }
        }
    }

    /// The streamed backend against [`prove_with_riders`] with claim rows and
    /// riders: the wire scalar for scalar, the transcript in lockstep, and the
    /// [`LinOutput`] equal, clear and masked, at every phase switch. The
    /// matrices are the deployed lincheck's shapes: one read by two claim rows
    /// and a placed lift ([`LinLift`]), over [`SPLIT_ROWS_MIN`] row variables
    /// so the √-split runs.
    #[test]
    fn streamed_carries_claim_rows_and_riders() {
        use crate::fold::Rider;
        let mut s = SplitMix(0xC1DE);
        let (nu_r, nu) = (SPLIT_ROWS_MIN, 5usize);
        let m0 = CoreMatrix { nu_rows: nu_r, nu_cols: nu, entries: s.point(1 << (nu_r + nu)) };
        let inner = CoreMatrix { nu_rows: 3, nu_cols: 3, entries: s.point(1 << 6) };
        let m1 = LinLift::place(&inner, nu_r, nu, 8);
        let lmats: Vec<&dyn ColumnWeight> = vec![&m0, &m1];
        let mats: Vec<&dyn FoldMatrixProver> = vec![&m0, &m1];

        let witness: Vec<F128> = (0..1usize << nu).map(|_| F128::from_u128((s.word() & 1) as u128)).collect();
        let words = morps_core::bits::Bits::from_fn(witness.len(), |i| !witness[i].is_zero()).into_words();
        let stmt = LinStatement { digests: vec![[201u8; 32], [202u8; 32]], nu };
        // Two claim rows on matrix 0 — batched into one weight — and one
        // on the lift; the second carries a scale, so the streamed
        // backend is compared with one.
        let claims: Vec<RowClaim> = [(0usize, F128::ONE), (0, s.point(1)[0]), (1, F128::ONE)]
            .into_iter()
            .map(|(matrix, scale)| claim_on(mats[matrix], matrix, s.point(nu_r), scale, &witness))
            .collect();
        // Two riders over the witness cube, honest at round zero.
        let rider_data: Vec<(Vec<F128>, Vec<F128>)> = (0..2).map(|_| (s.point(1 << nu), s.point(nu))).collect();
        let riders = || -> Vec<Rider> { rider_data.iter().map(|(t, b)| Rider::new(t.clone(), b.clone(), eval_mle(t, b))).collect() };
        // The riders' scalars are padded messages too, one per rider per
        // round, beyond what [`element_count`] sizes for the lincheck's
        // own sections.
        let n_blind = element_count(nu) + nu * rider_data.len();
        let blinders = s.point(n_blind);

        // One body over both backends, generic in the mode — a closure
        // cannot be, and the point of the test is that the two calls are
        // interchangeable.
        enum Backend<'a> {
            Dense(Materialized<'a>),
            Lanes(Streamed<'a>),
        }
        fn go<S: Sinks>(stmt: &LinStatement, claims: &[RowClaim], rs: &mut [Rider], backend: &Backend<'_>, ch: &mut Prover<S>) -> (LinOutput, Kept) {
            match backend {
                Backend::Dense(m) => prove_with_riders(stmt, claims, rs, &[], m, ch),
                Backend::Lanes(l) => prove_streamed_with_riders(stmt, claims, rs, &[], l, ch),
            }
        }

        for masked in [false, true] {
            let run = |streamed: Option<usize>| {
                let mut rs = riders();
                let mut mask = PadCursor::new(blinders.clone());
                // The kept table at the in-cell split a level's opening reads.
                let keep = 3;
                let backend = match streamed {
                    None => Backend::Dense(Materialized { matrices: &mats, witness: &witness, keep, faces: &[] }),
                    Some(ell) => Backend::Lanes(Streamed { matrices: &lmats, words: &words, ell, keep, faces: &[] }),
                };
                // A runtime choice of mode, two monomorphic branches.
                let ((o, k), (log, c), rec) = if masked {
                    let mut ch = Prover::over(bound(b"lin-cr", &(&stmt, &claims)), Padding::new(&mut mask));
                    let (ok, rec) = morps_core::testing::tamper::record(|| go(&stmt, &claims, &mut rs, &backend, &mut ch));
                    (ok, (ch.log().to_vec(), ch.challenge()), rec)
                } else {
                    let mut ch = Prover::over(bound(b"lin-cr", &(&stmt, &claims)), Plain);
                    let (ok, rec) = morps_core::testing::tamper::record(|| go(&stmt, &claims, &mut rs, &backend, &mut ch));
                    (ok, (ch.log().to_vec(), ch.challenge()), rec)
                };
                ((log, riders_per_round(&rec.locator())), (o, k), c, rs.iter().map(|r| r.value()).collect::<Vec<_>>())
            };
            let (dw, (dout, dkept), dch, dvals) = run(None);
            // The kept table is the witness folded at the point's high
            // coordinates, its three low ones free.
            let hi = eq_table(&dout.r[3..]);
            let want: Vec<F128> = (0..8).map(|j| hi.iter().enumerate().fold(F128::ZERO, |a, (y, &e)| a + e * witness[(y << 3) | j])).collect();
            assert_eq!(dkept, want, "the kept table is the witness folded over its high variables");
            assert!(dw.1.len() == nu && dw.1.iter().all(|&r| r == 2), "two riders, one scalar each per round");
            assert_eq!(dout.claimed.len(), 3, "one published value per claim row");
            for (c, &v) in claims.iter().zip(&dout.claimed) {
                assert_eq!(v, mats[c.matrix].mle_rows(&[&c.row], &dout.r)[0]);
            }
            for ell in [0usize, 2, nu] {
                let (sw, (sout, skept), sch, svals) = run(Some(ell));
                assert_eq!(skept, dkept, "kept table (masked={masked}, ℓ={ell})");
                let at = format!("masked={masked}, ℓ={ell}");
                assert!(sw == dw, "round pairs, rider scalars and evaluation ({at})");
                assert_eq!(sout, dout, "output ({at})");
                assert_eq!(sch, dch, "lockstep ({at})");
                assert_eq!(svals, dvals, "riders landed elsewhere ({at})");
            }
        }

        // And a streamed wire verifies: the differential above is against
        // the other backend, this is against the verifier. No riders, so
        // the clear check is the whole relation.
        let mut vp = Prover::over(bound(b"lin-cr-v", &(&stmt, &claims)), Plain);
        let (pout, _) =
            prove_streamed_with_riders(&stmt, &claims, &mut [], &[], &Streamed { matrices: &lmats, words: &words, ell: 2, keep: 0, faces: &[] }, &mut vp);
        let bytes = vp.log().to_vec();
        let mut tv = Verifier::over(bound(b"lin-cr-v", &(&stmt, &claims)), Native, ProofReader::new(&bytes));
        let tv_claims = claims.assume_fixed();
        let out = check(&stmt, &tv_claims, &mats, &mut tv).expect("the streamed wire, with claim rows, verifies").map(|x| **x);
        assert_eq!(out, pout);
        let mut bad = claims.clone();
        bad[2].value += F128::ONE;
        let mut tb = Verifier::over(bound(b"lin-cr-v", &(&stmt, &bad)), Native, ProofReader::new(&bytes));
        let tb_claims = bad.assume_fixed();
        assert_eq!(
            check(&stmt, &tb_claims, &mats, &mut tb).err(),
            Some(VerifyError::Reject { at: "lincheck", index: 0 }),
            "a wrong claim-row value verified against a streamed wire"
        );
    }

    /// A Frobenius expansion (`crate::matrix::FrobeniusExpanded`) joins the
    /// lincheck as one more matrix, lifted into the witness cube's low corner
    /// beside a matrix over the whole cube: its claim rows batch into the one
    /// sumcheck and `w̃(r)`, the streamed wire is the dense one's, the verifier
    /// accepts and refuses a moved value, and a claim at a Boolean row is that
    /// row's field value over the cells.
    #[test]
    fn a_frobenius_expansion_joins_the_lincheck() {
        use crate::matrix::FrobeniusExpanded;
        let mut s = SplitMix(0xF40F);
        let (nu_r, nu, nu_cells) = (3usize, 10usize, 1usize);
        let mut v = CoreMatrix { nu_rows: nu_r, nu_cols: 7 + nu_cells, entries: vec![F128::ZERO; 1 << (nu_r + 8)] };
        for r in 0..1usize << nu_r {
            for (c, k) in [(0usize, 0usize), (1, 3), (0, 90)] {
                v.entries[(r << 8) | (c << 7) | k] = s.f128();
            }
        }
        let fe = FrobeniusExpanded::new(&v);
        let lifted = LinLift::low(&fe, nu_r, nu);
        let m0 = CoreMatrix { nu_rows: nu_r, nu_cols: nu, entries: s.point(1 << (nu_r + nu)) };
        let cells = [s.f128(), s.f128()];
        let witness: Vec<F128> = (0..1usize << nu)
            .map(|i| {
                let bit = if i < 256 { cells[i / 128].bit(i % 128) } else { s.word() & 1 == 1 };
                if bit { F128::ONE } else { F128::ZERO }
            })
            .collect();
        let words = morps_core::bits::Bits::from_fn(witness.len(), |i| !witness[i].is_zero()).into_words();
        let lmats: Vec<&dyn ColumnWeight> = vec![&m0, &lifted];
        let mats: Vec<&dyn FoldMatrixProver> = vec![&m0, &lifted];
        let stmt = LinStatement { digests: vec![[31u8; 32], [32u8; 32]], nu };

        // Row 5 at a Boolean point: the field meaning, power by power.
        let row5: Vec<F128> = (0..nu_r).map(|b| if (5 >> b) & 1 == 1 { F128::ONE } else { F128::ZERO }).collect();
        let pow = |x: F128, k: usize| x.frobenius(k as u32);
        let meaning = [(0usize, 0usize), (1, 3), (0, 90)].iter().fold(F128::ZERO, |a, &(c, k)| a + v.entries[(5 << 8) | (c << 7) | k] * pow(cells[c], k));
        let claims = vec![
            claim_on(&m0, 0, s.point(nu_r), F128::ONE, &witness),
            claim_on(&lifted, 1, s.point(nu_r), s.f128(), &witness),
            RowClaim::new(1, row5, meaning),
        ];
        for c in &claims {
            let got = c.scale * dot(&mats[c.matrix].apply_transpose(&eq_table(&c.row)), &witness);
            assert_eq!(got, c.value, "a claim row is not its matrix on the witness");
        }

        let mut dp = Prover::over(bound(b"lin-frob", &(&stmt, &claims)), Plain);
        let dout = prove(&stmt, &claims, &mats, &witness, &mut dp);
        let bytes = dp.log().to_vec();
        for ell in [0usize, 3, nu] {
            let mut sp = Prover::over(bound(b"lin-frob", &(&stmt, &claims)), Plain);
            let (sout, _) =
                prove_streamed_with_riders(&stmt, &claims, &mut [], &[], &Streamed { matrices: &lmats, words: &words, ell, keep: 0, faces: &[] }, &mut sp);
            assert_eq!(sp.log(), &bytes[..], "the rounds and the evaluation, ℓ = {ell}");
            assert_eq!(sout, dout, "ℓ = {ell}");
        }
        let mut tv = Verifier::over(bound(b"lin-frob", &(&stmt, &claims)), Native, ProofReader::new(&bytes));
        let tv_claims = claims.assume_fixed();
        let out = check(&stmt, &tv_claims, &mats, &mut tv).expect("the lincheck verifies").map(|x| **x);
        assert_eq!(out.eval, eval_mle(&witness, &out.r), "one w̃(r) for both matrices");
        let mut bad = claims.clone();
        bad[2].value += F128::ONE;
        let mut tb = Verifier::over(bound(b"lin-frob", &(&stmt, &bad)), Native, ProofReader::new(&bytes));
        let tb_claims = bad.assume_fixed();
        assert_eq!(check(&stmt, &tb_claims, &mats, &mut tb).err(), Some(VerifyError::Reject { at: "lincheck", index: 0 }), "a moved field value verified");
    }

    /// [`add_shifted`] equals `w·Φ[0, u]` by multiply at every `u` and over
    /// every sub-range a block can hand it.
    #[test]
    fn shifted_bit_weights_are_the_first_power_row() {
        let phi = crate::matrix::frobenius_encode();
        let mut s = SplitMix(0x5A1F);
        let ws = [F128::ONE, F128::new(0, 1 << 63), F128::new(u64::MAX, u64::MAX), s.f128(), s.f128()];
        for &w in &ws {
            for (u0, len) in [(0usize, 128usize), (0, 10), (5, 59), (5, 60), (63, 2), (64, 64), (100, 28), (127, 1)] {
                let mut got = vec![F128::ZERO; len];
                crate::matrix::add_shifted(w, u0, &mut got);
                let want: Vec<F128> = (u0..u0 + len).map(|u| w * phi.entries[u]).collect();
                assert_eq!(got, want, "w·x^u over {u0}..{}", u0 + len);
            }
        }
    }
}
