//! The verifier's rounds over one fold, and the standalone prove and check.

use super::*;
use morps_field::ZipEq;

/// What a fold's verifier rounds leave behind, in the domain: each
/// claim's final `σ_k` and the joint point.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FoldRun<V> {
    /// The recovery chains' ends: one per stream (the committed claims and
    /// a [`PublicStream::Stripped`] clear claim), in claim order, then one
    /// for the batched clear claims when there are any.
    pub finals: Vec<V>,
    /// The clear claims' batching weights ([`tensor_weights`]); empty when
    /// nothing batched.
    pub weights: Vec<V>,
    /// The joint point `ρ_cols ‖ ρ_rows` in the layout of
    /// [`MatPoint::betas`], round `i`'s challenge at index
    /// `ν_tot − 1 − i`.
    pub point: Vec<V>,
}

/// The verifier's [`batch_weights`].
pub(super) fn check_weights<S: Source>(stmt: &FoldStatement, src: &mut S) -> Vec<S::Val> {
    let n = stmt.n_batched();
    tensor_weights(&src.challenges(log2_ceil(n)), n)
}

/// One fold's verifier, a round at a time ([`RoundsProver`]'s mirror):
/// [`RoundsCheck::read`] a round's messages, [`RoundsCheck::bind`] the
/// challenge squeezed after them, [`RoundsCheck::finish`] after the last.
/// A [`PublicStream::Stripped`] clear claim runs as a stream, its point a
/// constant of the domain.
pub(super) struct RoundsCheck<'c, V> {
    stmt: &'c FoldStatement,
    claims: &'c [MatClaim<V>],
    /// The streams' running values (the committed claims', then a stripped
    /// clear claim's).
    sigmas: Vec<V>,
    /// The clear claims' batching weights and their running value.
    weights: Vec<V>,
    batched: V,
    /// The joint point, round `i`'s challenge at `ν_tot − 1 − i`.
    point: Vec<V>,
    /// The next round, and the messages [`Self::read`] last read: the
    /// committed claims' scalars, then the batch's pair when it has one.
    round: usize,
    msgs: Vec<V>,
    /// The streams a schedule's group reads for it ([`Schedule`]).
    pub(super) muted: Vec<usize>,
}

impl<'c, V: Arith> RoundsCheck<'c, V> {
    pub(super) fn new(stmt: &'c FoldStatement, claims: &'c [MatClaim<V>], weights: Vec<V>) -> Self {
        assert_eq!(claims.len(), stmt.n_claims());
        let n_c = stmt.n_streams();
        assert_eq!(weights.len(), stmt.n_batched(), "fold: one batching weight a batched claim");
        let mut batched = V::zero();
        for (w, c) in weights.iter().zip_eq(&claims[n_c..]) {
            batched = batched.add(&w.mul(&c.value));
        }
        Self {
            stmt,
            claims,
            sigmas: claims[..n_c].iter().map(|c| c.value.clone()).collect(),
            weights,
            batched,
            point: (0..stmt.nu_tot()).map(|_| V::zero()).collect(),
            round: 0,
            msgs: Vec::with_capacity(stmt.scalars_per_round()),
            muted: Vec::new(),
        }
    }

    /// The next round's messages, off `src`.
    pub(super) fn read<S: Source<Val = V>>(&mut self, src: &mut S) -> Result<(), StreamError> {
        assert!(self.round < self.stmt.nu_tot(), "fold: a round past the last");
        self.msgs.clear();
        for k in 0..self.stmt.scalars_per_round() {
            let m = if self.muted.contains(&k) { V::zero() } else { src.scalar::<FoldScalar>()? };
            self.msgs.push(m);
        }
        Ok(())
    }

    /// The round's challenge: every chain advanced and the point recorded.
    pub(super) fn bind(&mut self, alpha: &V) {
        let (n_c, nu_tot) = (self.stmt.n_streams(), self.stmt.nu_tot());
        // Round i binds joint variable ν_tot−1−i: its zeroizer and its
        // slot in the point are that coordinate.
        let v = nu_tot - 1 - self.round;
        for k in (0..n_c).filter(|k| !self.muted.contains(k)) {
            self.sigmas[k] = rider_step(&self.sigmas[k], alpha, &self.claims[k].at.betas()[v], &self.msgs[k]);
        }
        if self.stmt.n_batched() > 0 {
            let (_c1, next) = morps_core::round::sum_round(&self.batched, &self.msgs[n_c..n_c + 2], alpha);
            self.batched = next;
        }
        self.point[v] = alpha.clone();
        self.round += 1;
    }

    pub(super) fn finish(self) -> FoldRun<V> {
        assert_eq!(self.round, self.stmt.nu_tot(), "fold: finished before its last round");
        let mut finals = self.sigmas;
        if self.stmt.n_batched() > 0 {
            finals.push(self.batched);
        }
        FoldRun { finals, weights: self.weights, point: self.point }
    }
}

/// The checked run: the shared point and the accepted terminals (the
/// outgoing deferred claims `M̃(ρ_rows, ρ_cols) = terminals[m]`). The
/// relations went to the domain. A verifier's output is in its domain and
/// comes down to field elements through [`FoldOutput::public`]; the
/// prover's is `F128`.
#[derive(Clone, Debug)]
#[must_use = "the fold's outgoing deferred claims: discharge them or hand them on"]
pub struct FoldOutput<V = F128> {
    /// The row-cube point: `rho_rows[k]` ↔ row bit `k` (row round `i`
    /// bound `ν_r−1−i`).
    pub rho_rows: Vec<V>,
    /// The column-cube point: `rho_cols[k]` ↔ column bit `k`.
    pub rho_cols: Vec<V>,
    /// The accepted terminals, one per matrix: `M̃(rho_rows, rho_cols)`.
    pub terminals: Vec<V>,
}

impl<V: Clone> FoldOutput<V> {
    /// The landing point.
    pub fn point(&self) -> MatPoint<V> {
        MatPoint::new(&self.rho_rows, &self.rho_cols)
    }

    /// The tensor claim matrix `j`'s terminal makes at the landing point.
    pub fn claim(&self, j: usize) -> MatClaim<V> {
        MatClaim::tensor(self.point(), self.terminals[j].clone())
    }
}

impl<V: Arith> FoldOutput<V> {
    /// Down to field elements: every part is a challenge or a public read, so
    /// this fails only in a domain whose values do not answer (a trace).
    pub fn public(&self) -> Result<FoldOutput<F128>, String> {
        self.try_map(&mut |v| v.public().ok_or_else(|| "fold: an output is not public here".to_string()))
    }
}

morps_core::map_val!(FoldOutput { vec rho_rows, vec rho_cols, vec terminals });

// ---------------------------------------------------- standalone API

/// Run the fold: one phase over [`FOLD_SHAPE`]. Returns the derived point
/// `(ρ_rows, ρ_cols)` with the terminals there (the outgoing claims,
/// neither sent nor absorbed). The statement and claim data are the
/// handle's to bind ([`FoldStatement`]); this body absorbs only its own
/// round messages. It is [`prove_scheduled`] over one fold.
pub fn prove<S: Sinks>(stmt: &FoldStatement, matrices: &[&dyn FoldMatrixProver], claims: &[MatClaim], ch: &mut Prover<S>) -> FoldOutput {
    prove_scheduled(&[FoldJob { stmt, matrices, claims }], ch).remove(0)
}

/// The check, generic over the domain: replay the wire, run the chains
/// with the caller-lifted claims, and emit each claim's terminal relation
/// `σ_k + t_{matrix_of[k]} = 0` (`Native` decides it;
/// [`morps_core::sym::Padded`] keeps it as the row).
///
/// The terminals are leaf outputs (`docs/transcript.md` rule 3):
/// `terminals` holds one leaf per matrix ([`crate::accumulate::MatrixMleLeaf`]),
/// called at `ρ_rows ‖ ρ_cols` after the last round; nothing about them is
/// read from the wire or absorbed.
///
/// The inputs are exactly the statement, the lifted claims, the leaves and
/// the verifier's handle: a semantic parameter belongs in
/// [`FoldStatement`], bound by the verifier key. This body absorbs nothing
/// beyond the wire. It is [`check_scheduled`] over one fold, refusing at
/// `label`, the caller's name for this fold.
pub fn check<D: Domain>(
    label: &'static str,
    stmt: &FoldStatement,
    claims: &[MatClaim<D::Val>],
    terminals: &[&dyn Leaf],
    v: &mut Verifier<D>,
) -> Result<FoldOutput<D::Val>, VerifyError> {
    shape(stmt, terminals.len(), claims)?;
    Ok(run_checks(label, &[CheckJob { stmt, claims, leaves: terminals }], Vec::new(), v)?.remove(0))
}
