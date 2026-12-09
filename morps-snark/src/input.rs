use super::*;

/// What only the prover holds (`prove`): the level's witness, the
/// children committed beside it and the statement's prover.
pub struct ProveIn<'a, Sp> {
    /// The level's witness, with the statement's matrices.
    pub bits: WitnessIn<'a>,
    /// The committed children's public accumulators, [`ProofConfig::children`]
    /// of them: none on a level whose child reaches it through its SC consumer
    /// (`docs/recursion.md` §3.7).
    pub children: &'a [&'a Accumulator],
    /// The level statement's prover ([`StatementProver`]).
    pub statement: &'a Sp,
}

impl<Sp> Clone for ProveIn<'_, Sp> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<Sp> Copy for ProveIn<'_, Sp> {}

/// The level's witness as packed bits, with matrices that serve columns
/// ([`WitnessIn::Packed`]): the commitment takes `words` directly
/// (`Layout::pack_words_into`) and the lincheck streams
/// ([`linrows::prove_streamed_with_riders`]). The wire is the dense path's.
#[derive(Clone, Copy)]
pub struct PackedWitness<'a> {
    /// The statement's matrices, lifted to the master dims, in matrix order,
    /// each with both faces ([`morps_sumcheck::matrix::ColumnWeight`]).
    pub matrices: &'a [&'a dyn morps_sumcheck::matrix::ColumnWeight],
    /// The witness as packed bits, [`morps_core::bits::Bits`]' words.
    pub words: &'a [u64],
    /// Lincheck rounds over the witness's lanes before the phase switch
    /// ([`morps_sumcheck::stream::StreamPair`]), at which two `2^{ν−ℓ}`-entry tables
    /// are materialized. [`PackedWitness::ELL`] capped at `ν`
    /// ([`Self::ell_for`]).
    pub ell: usize,
}

impl PackedWitness<'_> {
    /// The lane rounds: each one more halves the switch's tables.
    pub const ELL: usize = 6;

    /// [`Self::ELL`] capped at `ν`.
    pub fn ell_for(nu: usize) -> usize {
        Self::ELL.min(nu)
    }
}

/// The two representations of a level's witness in the prover, each with
/// the statement's matrices, lifted to the master dims, in matrix order. A
/// production prover builds only `Packed`; `Dense` is the reference the
/// tests hold it to (AGENTS.md §8), compiled for tests and fixtures only.
#[derive(Clone, Copy)]
pub enum WitnessIn<'a> {
    /// Boolean field elements over the cube.
    #[cfg(any(test, feature = "fixtures"))]
    Dense {
        /// The matrices.
        matrices: &'a [&'a dyn FoldMatrixProver],
        /// The witness.
        witness: &'a [F128],
    },
    /// Packed bits, matrices with columns ([`PackedWitness`]).
    Packed(PackedWitness<'a>),
}
