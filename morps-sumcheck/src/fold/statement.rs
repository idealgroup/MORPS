//! The fold's public statement.

use super::*;

/// The complete public statement of a fold run: every semantic input of
/// [`check`] other than the wire and the domain-lifted claims. `check`
/// takes no loose semantic parameters.
///
/// Nothing absorbs it: `dims` and the matrix set are bound by the verifier
/// key the transcript's constructor absorbs, and `matrix_of` is a function
/// of that configuration (asserted by `check_child` and the routing
/// asserts).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FoldStatement {
    /// How many matrices the run folds over (one terminal each).
    pub n_matrices: usize,
    /// The shared `(nu_rows, nu_cols)` every matrix and claim has.
    pub dims: (usize, usize),
    /// `matrix_of[k]` = the matrix claim `k` folds into.
    pub matrix_of: Vec<usize>,
    /// The first `n_committed` claims have committed points and keep one
    /// stream each; the rest have public points and are sent as [`Self::clear`]
    /// says (`docs/matrix-folding.md` §3). Load-bearing: batching
    /// pre-multiplies a claim's point into the prover's message, which removes
    /// the only binding of a committed point, so a committed claim batched here
    /// is a claim whose point the prover may lie about.
    pub n_committed: usize,
    /// How the clear claims (those past `n_committed`) are sent.
    pub clear: PublicStream,
}

/// How a fold sends its clear claims, the ones with public points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PublicStream {
    /// One sum-rule stream for all of them, two scalars a round
    /// ([`morps_core::round::sum_round`]): a batch's folded weight is not a
    /// tensor, so it cannot be eq-stripped. Any number of claims, any
    /// weights.
    Batched,
    /// Exactly one clear claim, a tensor claim ([`MatClaim::is_tensor`]):
    /// its weight is `eq(rows)·eq(cols)`, so it is sent eq-stripped like a
    /// committed claim, one scalar a round, and lands on its matrix's
    /// terminal. Its point is public, so the verifier's step multiplies a
    /// message by a constant and names no product cell.
    Stripped,
}

impl PublicStream {
    /// The scalars a round `n_clear` clear claims send this way: none
    /// without one, else two batched or one stripped.
    pub fn scalars(self, n_clear: usize) -> usize {
        match (n_clear, self) {
            (0, _) => 0,
            (_, PublicStream::Batched) => 2,
            (_, PublicStream::Stripped) => 1,
        }
    }
}

impl FoldStatement {
    /// `n` claims on one matrix at `dims`, the first `n_committed` committed.
    pub fn one_matrix(dims: (usize, usize), n_committed: usize, n: usize, clear: PublicStream) -> Self {
        Self { n_matrices: 1, dims, matrix_of: vec![0; n], n_committed, clear }
    }
    /// Claims with public points, past the committed ones.
    pub(super) fn n_clear(&self) -> usize {
        self.matrix_of.len() - self.n_committed
    }
    /// Claims sent as their own eq-stripped stream, the first ones: the
    /// committed claims, and a [`PublicStream::Stripped`] clear claim.
    pub(super) fn n_streams(&self) -> usize {
        match self.clear {
            PublicStream::Batched => self.n_committed,
            PublicStream::Stripped => self.n_claims(),
        }
    }
    /// Claims that share the batched stream, the rest.
    pub(super) fn n_batched(&self) -> usize {
        self.n_claims() - self.n_streams()
    }
    /// Round messages per round ([`fold_scalars_per_round`]).
    pub(super) fn scalars_per_round(&self) -> usize {
        fold_scalars_per_round(self.n_committed, self.n_claims(), self.clear)
    }
    pub(super) fn nu_tot(&self) -> usize {
        self.dims.0 + self.dims.1
    }
    pub(super) fn n_claims(&self) -> usize {
        self.matrix_of.len()
    }
    pub(super) fn well_formed(&self) -> bool {
        let clear = match self.clear {
            PublicStream::Batched => true,
            PublicStream::Stripped => self.n_clear() == 1,
        };
        clear && !self.matrix_of.is_empty() && self.matrix_of.iter().all(|&m| m < self.n_matrices)
    }
}
