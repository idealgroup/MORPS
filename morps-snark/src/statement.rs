use super::*;
use morps_sumcheck::fold::RiderPair;

// ------------------------------------------------------------- the driver

// --------------------------------------- a statement inside the level

/// A statement a level proves inside its own transcript, whose claims on the
/// witness go through the level's matrices: the prover's half (the hash
/// statement in `morps_iop`). It runs first in the level's IOP, after
/// the cap, on the mode's sinks, each message taking a pad the layout
/// placed ([`super::Layout`]).
pub trait StatementProver {
    /// Prove on the level's handle.
    ///
    /// # Errors
    ///
    /// If the witness does not satisfy the statement, or its inputs are not the
    /// statement's shape.
    fn prove<S: Sinks>(&self, p: &mut Prover<S>, w: StatementProving<'_>) -> Result<StatementOut, String>;

    /// The committed block's values ([`StatementHost::cells`]), in order,
    /// functions of the statement's witness alone (committed before the cap).
    ///
    /// # Errors
    ///
    /// If the witness does not make them.
    fn cells(&self) -> Result<Vec<F128>, String>;
}

/// What the level hands a statement's prover: the claims riding its host
/// ([`Statement::host`]), per matrix, bound at the host's landing
/// point, and the level's matrices (`docs/matrix-folding.md` §13.3).
pub struct StatementProving<'a> {
    /// The riders, per hosted matrix in child order, each in its host's binding
    /// order; their values come back in [`StatementOut::riders`].
    pub riders: PerHost<Vec<Rider>>,
    /// The incoming claims on the matrices it accumulates entirely
    /// ([`StatementHost::folded`]), child-major.
    pub folded: &'a [(MatrixId, MatClaim<F128>)],
    /// The level's matrices, in config numbering.
    pub matrices: &'a [&'a dyn FoldMatrixProver],
}

/// What the level hands a statement's check: the riders as the verifier
/// holds them, per matrix, and the incoming claims on the matrices it
/// accumulates entirely.
pub struct StatementIn<'a, V> {
    /// The riders, per hosted matrix in child order: row zeroizers in the host's
    /// order, values the incoming claims'.
    pub riders: PerHost<Vec<RiderIn<V>>>,
    /// The incoming claims on the matrices it accumulates entirely
    /// ([`StatementHost::folded`]), child-major.
    pub folded: &'a [(MatrixId, MatClaim<V>)],
    /// The commitment's cap as the level read it: the statement's door to
    /// its committed block ([`Verifier::z_cell`]).
    pub cap: &'a Fixed<Vec<Digest>>,
}

/// One `T` per matrix a statement's host hosts, in
/// [`StatementHost::hosted`]' order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PerHost<T>(pub Vec<(MatrixId, T)>);

impl<T> PerHost<T> {
    /// Hosted matrix `d`'s.
    ///
    /// # Errors
    ///
    /// If `d` is not one of the hosted matrices.
    pub fn of(&self, d: MatrixId) -> Result<&T, String> {
        self.0.iter().find(|(x, _)| *x == d).map(|(_, t)| t).ok_or_else(|| format!("matrix {} is not hosted", d.0))
    }

    /// Hosted matrix `d`'s, moved out.
    ///
    /// # Errors
    ///
    /// If `d` is not one of the hosted matrices.
    pub fn take(&mut self, d: MatrixId) -> Result<T, String>
    where
        T: Default,
    {
        self.0.iter_mut().find(|(x, _)| *x == d).map(|(_, t)| std::mem::take(t)).ok_or_else(|| format!("matrix {} is not hosted", d.0))
    }
}

/// A statement's host sumchecks (`docs/matrix-folding.md` §13): the
/// sumchecks it runs over the rows of its `hosted` matrices, whose incoming
/// claims ride them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StatementHost {
    /// The hosted matrices: each has one claim row at its host's landing
    /// point.
    pub hosted: Vec<Hosted>,
    /// Matrices the statement accumulates entirely: they act on nothing of
    /// the level's witness, so they have no claim row and their outgoing
    /// claims come from the statement (`docs/matrix-folding.md` §13.12).
    pub folded: Vec<Folded>,
    /// The statement's committed block (`docs/recursion.md`
    /// §3.2): field cells it reads as committed unknowns, `Slot::Z(0..cells)`,
    /// first in the `z` numbering ([`StatementProver::cells`]), placed as
    /// one aligned block so a claim on it is one tensor ([`BlockClaim`]).
    pub cells: usize,
    /// How many claims its run makes on the block ([`BlockClaim`]): one
    /// constraint of the batch each, placed as `docs/zk-pads.md` §5.6 lists
    /// (`pads::batch::opening_batch`).
    pub cell_claims: usize,
}

impl StatementHost {
    /// No host: a statement that hosts, folds and commits nothing.
    pub const NONE: Self = Self { hosted: Vec::new(), folded: Vec::new(), cells: 0, cell_claims: 0 };
}

/// A matrix a statement's host hosts, named by the order its host binds its
/// rows in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hosted {
    /// The matrix.
    pub matrix: MatrixId,
    /// The row coordinate each round of its host binds, in round order, a
    /// permutation of `0..order.len()`, LSB-first over the matrix's claim
    /// rows ([`LevelShape::claim_dims`](super::LevelShape::claim_dims)).
    pub order: Vec<usize>,
}

/// A matrix a statement accumulates entirely, at its own cubes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Folded {
    /// The matrix.
    pub matrix: MatrixId,
    /// Its cubes, `(row vars, col vars)`: its claims' dims, in and out.
    pub dims: (usize, usize),
}

/// A claim on a level statement's committed block
/// (`docs/recursion.md` §3.6): the block's MLE at `point` is
/// `value`, a message the statement sent. The opening proves it as one field
/// tensor beside the value's pad cell.
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use = "a block claim the opening must prove"]
pub struct BlockClaim<V = F128> {
    /// The point, LSB-first over the block's coordinates.
    pub point: Vec<V>,
    /// The value, as the statement read it.
    pub value: V,
}

/// What a statement's run leaves, on both sides: its claim rows, its riders'
/// values, the outgoing claims on matrices it accumulates entirely, the
/// claims it owes for the child it verified ([`OwedClaim`],
/// `docs/recursion.md` §4.4), its late riders (§4.3) and its
/// block claims (§3.6).
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use = "the statement's outgoing claims: discharge them or hand them on"]
pub struct StatementOut<V = F128> {
    /// The claim rows: one per hosted matrix, rows at most the matrix's claim
    /// rows ([`LevelShape::claim_dims`](super::LevelShape::claim_dims); the level zero-extends them to `dims.0`).
    pub rows: Vec<RowClaim<V>>,
    /// The incoming riders' values at the landing point, per hosted
    /// matrix in child order ([`StatementIn::riders`]' grouping).
    pub riders: PerHost<Vec<V>>,
    /// The outgoing claims on the matrices it accumulates entirely.
    pub mapped: Vec<(MatrixId, MatClaim<V>)>,
    /// The claims it owes for the child it verified.
    pub owed: Vec<OwedClaim<V>>,
    /// Its late riders, landed on its host.
    pub late: Vec<LateRider<V>>,
    /// The late riders that go in pairs on the lincheck, by index into
    /// [`Self::late`] (`docs/matrix-folding.md` §13.14): the statement's
    /// shape, the same on both sides.
    pub late_pairs: Vec<RiderPair>,
    /// Its claims on its committed block.
    pub blocks: Vec<BlockClaim<V>>,
}

impl<V> StatementOut<V> {
    /// A statement's that makes no claim.
    pub fn none() -> Self {
        Self {
            rows: Vec::new(),
            riders: PerHost(Vec::new()),
            mapped: Vec::new(),
            owed: Vec::new(),
            late: Vec::new(),
            late_pairs: Vec::new(),
            blocks: Vec::new(),
        }
    }
}

/// A verified child's owed claim on the level's own hosted matrix, made
/// inside the statement's run (`docs/recursion.md` §4.3). The
/// statement rides its row half on the host; its column half rides the
/// lincheck and lands on the statement's claim row on `matrix`. Its point is
/// committed, so each half keeps one scalar a round and its cross cell.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LateRider<V = F128> {
    /// The hosted matrix, config index.
    pub matrix: usize,
    /// The claim's column point, the lincheck's `dims.1` coordinates.
    pub col: Vec<V>,
    /// Its row half's value at the host's landing point.
    pub value: V,
}

/// A statement's pairs of late riders ([`StatementOut::late_pairs`]) as
/// pairs of the lincheck's riders, the late ones `from` on.
pub(crate) fn pairs_from(late_pairs: Vec<RiderPair>, from: usize) -> Vec<RiderPair> {
    late_pairs.into_iter().map(|p| RiderPair { first: from + p.first, second: from + p.second }).collect()
}

/// A level statement, the verifier's half of a [`StatementProver`]: its
/// shape, its proof's type, and one check, generic over the walk's domain,
/// returning the prover's [`StatementOut`] in that domain.
pub trait Statement {
    /// The level's groups (`docs/verifier-artifact-format.md` §10, §13): each
    /// group's children, held side by side, their mode and their `Aux`
    /// capacity, in group order. None for no workload ([`NoStatement`]).
    fn groups(&self) -> Vec<GroupShape>;
    /// The application the level proves (`docs/business-logic.md`,
    /// `docs/verifier-artifact-format.md` §10.5):
    /// [`Application::NONE`](morps_artifact::artifact::Application::NONE)
    /// for none.
    fn application(&self) -> morps_artifact::artifact::Application;
    /// The host sumchecks whose rounds claims may ride
    /// ([`StatementHost::NONE`] for a statement with none).
    fn host(&self) -> StatementHost;
    /// The check, in the walk's domain. A statement that decides anything on the
    /// host (evaluates a deferred matrix, forms a constant from data a tape does
    /// not carry) must refuse to record (`docs/matrix-folding.md` §13.12).
    ///
    /// # Errors
    ///
    /// If the proof does not verify, or the inputs are not its shape.
    fn check<D: Domain>(&self, ins: StatementIn<'_, D::Val>, v: &mut Verifier<D>) -> Result<StatementOut<D::Val>, VerifyError>;
}

/// **What a statement knows of one group** (`docs/verifier-artifact-format.md`
/// §10): its level part's group less the role, which is the family's
/// (`docs/family-key.md` §4.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupShape {
    /// The group's children.
    pub arity: usize,
    /// Their mode, as their query set's salt says it.
    pub mode: morps_artifact::mode::ModeTag,
    /// The cells its last child's `Aux` block is committed at; zero for a
    /// group with no SC consumer.
    pub capacity: u32,
}

/// The statement of a level that proves none: no host, mask, messages or
/// claims. Its proof is `()`.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoStatement;

impl StatementProver for NoStatement {
    fn prove<S: Sinks>(&self, _: &mut Prover<S>, _: StatementProving<'_>) -> Result<StatementOut, String> {
        Ok(StatementOut::none())
    }
    fn cells(&self) -> Result<Vec<F128>, String> {
        Ok(Vec::new())
    }
}

impl Statement for NoStatement {
    /// No workload: no groups.
    fn groups(&self) -> Vec<GroupShape> {
        Vec::new()
    }
    fn application(&self) -> morps_artifact::artifact::Application {
        morps_artifact::artifact::Application::NONE
    }
    fn host(&self) -> StatementHost {
        StatementHost::NONE
    }
    fn check<D: Domain>(&self, _: StatementIn<'_, D::Val>, _: &mut Verifier<D>) -> Result<StatementOut<D::Val>, VerifyError> {
        Ok(StatementOut::none())
    }
}
