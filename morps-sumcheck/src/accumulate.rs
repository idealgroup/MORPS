//! The level's engine side: the shape checks a driver runs over its
//! configuration and matrices ([`check_inputs`], [`lin_statement`]), the
//! deferred matrix leaf ([`MatrixMleLeaf`]) and the claimed-value leaves
//! ([`Claimed`], [`Known`]) (docs/matrix-folding.md §1, §5; §8.2 the
//! decider). The configuration and the accumulator are data, in
//! [`morps_core::claim`]; the one driver that composes the engines under a
//! commitment is `morps_snark`.
//!
//! A level runs its statement's hosts, the level lincheck (§4) and the
//! witness-acting fold (§3), and leaves one claim per matrix; its arity is
//! [`ProofConfig::children`](morps_core::claim::ProofConfig::children).
//! The engines absorb nothing of their own: the key binds the
//! configuration, and the deferred evaluations are leaf outputs, neither
//! sent nor absorbed (docs/transcript.md §2, §3). The outgoing claims'
//! truth is the decider's to check.

use crate::linrows::LinStatement;
use crate::matrix::FoldMatrixProver;
use morps_core::F128;
use morps_core::claim::{Accumulator, ProofConfig, matrix_dims};
use morps_core::sym::Leaf;
use morps_field::ZipEq;

// --------------------------------------- what both sides say the same

/// The shape facts a driver asserts before it starts: one matrix per
/// digest, each at its declared dims ([`ProofConfig::matrix_dims`]), and
/// [`ProofConfig::children`] committed children, each at the claim dims `dims`.
pub fn check_inputs(cfg: &ProofConfig, matrices: &[&dyn FoldMatrixProver], children: &[&Accumulator], dims: &[(usize, usize)]) {
    assert_eq!(matrices.len(), cfg.n_matrices());
    assert_eq!(cfg.placed.len(), cfg.n_matrices(), "one placement per matrix");
    for (d, m) in matrices.iter().enumerate() {
        assert_eq!((m.nu_rows(), m.nu_cols()), cfg.matrix_dims(d), "matrices at their declared dims");
    }
    assert_eq!(children.len(), cfg.children, "one accumulator a committed child");
    for child in children {
        cfg.check_child(child, dims);
    }
}

/// The lincheck statement for a level: the matrices its claim rows may
/// name ([`ProofConfig::lin_matrices`], in order), over the witness cube.
pub fn lin_statement(cfg: &ProofConfig) -> LinStatement {
    LinStatement { digests: cfg.lin_matrices().iter().map(|&d| cfg.digests[d]).collect(), nu: cfg.dims.1 }
}

// ------------------------------------------------ the deferred leaves

/// A deferred matrix's extension at a point, as a leaf: `M̃(rows, cols)`,
/// the matrix named by its CART content hash ([`Leaf::matrix`]). The value
/// of every deferred evaluation a level takes on a matrix (the claim rows'
/// published values and the fold's terminals,
/// `docs/transcript.md` rule 3), neither sent nor absorbed: a
/// native verifier evaluates `matrix`, a decider reads the file, a
/// recursion's parent commits the value as the child's claim.
///
/// The param is `[ν_rows, ν_cols]`, the matrix's dims as the call sees
/// them (`param[0]` splits the inputs `rows ‖ cols`). A matrix placed in
/// larger cubes than its file's ([`FoldMatrixProver::placement`]) declares
/// the placement after them: `[ν_rows, ν_cols, file rows, file cols, column
/// offset]` ([`morps_core::claim::Placement`]). A decider evaluates exactly that and
/// refuses a call whose dims and file disagree without one.
pub struct MatrixMleLeaf<'a> {
    /// The matrix, evaluated through its applies.
    pub matrix: &'a dyn FoldMatrixProver,
    /// Its CART content hash, declared through [`Leaf::matrix`].
    pub digest: [u8; 32],
}

impl Leaf for MatrixMleLeaf<'_> {
    fn id(&self) -> &'static str {
        "level.matrix_mle"
    }
    fn param(&self) -> Vec<F128> {
        self.matrix.placement().to_param((self.matrix.nu_rows(), self.matrix.nu_cols()))
    }
    fn matrix(&self) -> Option<[u8; 32]> {
        Some(self.digest)
    }
    fn eval(&self, inputs: &[F128]) -> Vec<F128> {
        let nu_r = self.matrix.nu_rows();
        assert_eq!(inputs.len(), nu_r + self.matrix.nu_cols(), "level.matrix_mle: rows then columns");
        let (rows, cols) = inputs.split_at(nu_r);
        self.matrix.mle_rows(&[rows], cols)
    }
}

/// What a level's own prover claimed of its deferred calls: its outgoing
/// accumulator (one claim a configuration matrix, on the matrix `cfg` names
/// by index, and the owed claims, each naming its object), which a leaf of
/// the level's tape reads in place of evaluating its object ([`Known`]) when
/// the level is filled as its parent's child. An honest prover's claim is
/// the object's evaluation at the point its verifier's call is at.
///
/// A call at a point no claim is at is evaluated. A false claim makes a
/// witness whose owed cell is the claim (what the parent then owes the
/// decider, which refuses it); an honest proof is filled alike either way
/// (`debug_assertions` check each claim read against the evaluation).
#[derive(Clone, Copy)]
pub struct Claimed<'a> {
    /// The level's outgoing accumulator.
    pub acc: &'a Accumulator,
    /// Its configuration: the digest of each matrix a claim indexes.
    pub cfg: &'a ProofConfig,
}

impl Claimed<'_> {
    /// The points this names on `leaf`'s object, with their values: the
    /// matrix claims on its digest (rows then columns, as its inputs) and the
    /// owed claims on its id, param and digest. A matrix claim fewer rows deep
    /// than the call reads is at the call's point with the rows past it zero
    /// (every level matrix sits in the low row corner of the dims it is read at,
    /// [`ProofConfig::dims`]).
    fn on(&self, leaf: &dyn Leaf) -> Vec<(Vec<F128>, F128)> {
        let Some(digest) = leaf.matrix() else { return Vec::new() };
        let param = leaf.param();
        let dims = matrix_dims(leaf.id(), &param);
        // One claim a configuration matrix, or none at all: an empty
        // accumulator (a fill by evaluation) names no matrix point.
        let digests = if self.acc.claims.is_empty() { &[][..] } else { &self.cfg.digests[..] };
        let matrices = self
            .acc
            .claims
            .iter()
            .zip_eq(digests)
            .filter(|(_, d)| **d == digest)
            .filter_map(|(c, _)| dims.map(|(rows, cols)| (c, rows, cols)))
            .filter(|&(c, rows, cols)| cols == c.at.cols().len() && rows >= c.at.rows().len())
            .map(|(c, rows, _)| {
                let pad = rows - c.at.rows().len();
                let point = c.at.rows().iter().copied().chain(std::iter::repeat_n(F128::ZERO, pad)).chain(c.at.cols().iter().copied());
                (point.collect(), c.value)
            });
        let owed =
            self.acc.owed.iter().filter(|o| o.call.id == leaf.id() && o.call.param == param && o.call.digest == digest).map(|o| (o.point.clone(), o.value));
        matrices.chain(owed).collect()
    }
}

/// A leaf read at the points its level's prover claimed ([`Claimed`]): the
/// claim's value there, its object's evaluation anywhere else.
pub struct Known<'a> {
    leaf: &'a dyn Leaf,
    at: Vec<(Vec<F128>, F128)>,
}

impl<'a> Known<'a> {
    /// `leaf`, read at the points `claimed` names on its object.
    pub fn new(leaf: &'a dyn Leaf, claimed: Claimed<'_>) -> Self {
        Self { leaf, at: claimed.on(leaf) }
    }
}

impl Leaf for Known<'_> {
    fn id(&self) -> &'static str {
        self.leaf.id()
    }
    fn param(&self) -> Vec<F128> {
        self.leaf.param()
    }
    fn matrix(&self) -> Option<[u8; 32]> {
        self.leaf.matrix()
    }
    fn eval(&self, inputs: &[F128]) -> Vec<F128> {
        match self.at.iter().find(|(p, _)| p[..] == *inputs) {
            Some(&(_, v)) => {
                debug_assert_eq!(self.leaf.eval(inputs), [v], "{}: the claim read is the evaluation", self.leaf.id());
                vec![v]
            }
            None => self.leaf.eval(inputs),
        }
    }
}
