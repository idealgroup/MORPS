//! The fold engine (docs/matrix-folding.md §3): parallel zerocheck-style
//! sumchecks that consume matrix-MLE evaluation claims ([`MatClaim`],
//! `value = Σ eq(rows, r)·M(r, c)·eq(cols, c)`) and unify them at this
//! level's challenge point: shared round challenges, separate univariate
//! streams, one terminal per matrix.
//!
//! The rounds bind the row block, then the column block, each from its top
//! variable down ([`morps_core::mle::fold_top`]): round `i < ν_r` binds row bit
//! `ν_r−1−i`, round `ν_r + j` binds column bit `ν_c−1−j`, and the derived
//! point `(ρ_rows, ρ_cols)` is filled from the end. A committed claim sends
//! one scalar a round, committed streams of a schedule whose claims share
//! their points one between them ([`Schedule::grouped`]); the clear claims
//! are sent as [`FoldStatement::clear`] says ([`PublicStream`]). The terminal is a deferred leaf output
//! ([`crate::accumulate::MatrixMleLeaf`]), neither sent nor absorbed
//! (`docs/transcript.md` rule 3), and public in every domain whose
//! challenges are, so the level that welds the outgoing claim can read it.
//!
//! The prover works through [`FoldMatrixProver`] (two applies against eq
//! tables, docs/matrix-folding.md §6). The verifier [`check`] is
//! matrix-blind and generic over the [`Domain`]: an incoming claim of a
//! padded level is read as committed cells ([`committed_claims`]), and its
//! terminal relation is the system's to check (`docs/zk-pads.md` §4).
//!
//! ## Example
//!
//! Two honest claims about one matrix, proved in the clear and checked
//! at the `Native` domain; the claims merge into
//! one terminal, which is the matrix's MLE at the derived point.
//!
//! ```
//! use morps_core::F128;
//! use morps_core::claim::{MapVal, MatClaim, MatPoint};
//! use morps_sumcheck::fold::{check, prove, FoldStatement, PublicStream};
//! use morps_sumcheck::matrix::{DenseMatrix, FoldMatrixProver};
//! use morps_core::channel::{Prover, Verifier};
//! use morps_sumcheck::accumulate::MatrixMleLeaf;
//! use morps_core::sym::{Leaf, Native, Plain};
//!
//! // A 2^2 × 2^3 matrix.
//! let m = DenseMatrix {
//!     nu_rows: 2,
//!     nu_cols: 3,
//!     entries: (0..32u128).map(|i| F128::from_u128(i * i + 1)).collect(),
//! };
//! let point = |seed: u128, n: usize| -> Vec<F128> {
//!     (0..n as u128).map(|i| F128::from_u128(seed + 31 * i)).collect()
//! };
//! let claims: Vec<MatClaim> = [7u128, 9]
//!     .iter()
//!     .map(|&s| {
//!         let (row_point, col_point) = (point(s, 2), point(s + 100, 3));
//!         let value = m.mle(&row_point, &col_point);
//!         MatClaim::tensor(MatPoint::new(&row_point, &col_point), value)
//!     })
//!     .collect();
//! let stmt = FoldStatement::one_matrix((2, 3), 0, 2, PublicStream::Batched);
//! let mats: Vec<&dyn FoldMatrixProver> = vec![&m];
//!
//! // Prove in the clear over a transcript that bound the statement and
//! // the claims; the handle names the mode.
//! let bound = || morps_core::testing::bound(b"fold-example", &(&stmt, &claims));
//! let mut tp = Prover::over(bound(), Plain);
//! prove(&stmt, &mats, &claims, &mut tp);
//!
//! // Check at Native over the prover's log: the claims, handed in, are
//! // lifted, and the terminal is the matrix's leaf.
//! let reader = morps_core::wire::ProofReader::new(tp.log());
//! let mut tv = Verifier::over(bound(), Native, reader);
//! let fixed = claims.assume_fixed();
//! let leaf = MatrixMleLeaf { matrix: &m, digest: [0u8; 32] };
//! let out = check("fold", &stmt, &fixed, &[&leaf as &dyn Leaf], &mut tv).expect("honest folds verify").read_out();
//! assert_eq!(out.terminals, vec![m.mle(&out.rho_rows, &out.rho_cols)]);
//! ```
//!
//! [`Sink`]: morps_core::channel::Sink
//! [`Plain`]: morps_core::sym::Plain

use std::collections::BTreeMap;

#[cfg(debug_assertions)]
use crate::matrix::table::low_dot;
use crate::matrix::table::{Zeroizer, merge_halves, zeroized_scalar};
use crate::matrix::{ClosedMle, FoldMatrixProver, FoldTable, LiveTable, PowerFrame, PowerTable, RiderEval, cube_point, frobenius_encode};
use morps_core::F128;
use morps_core::channel::{Count, Prover, Shape, Sink, Tag, Verifier, message};
use morps_core::claim::{ColTerm, ColWeight, MapVal, MatClaim, MatPoint, SparseTable, TermPoint};
use morps_core::error::{StreamError, VerifyError};
#[cfg(test)]
use morps_core::mle::fold_top;
use morps_core::mle::{fold_top_par, log2_ceil, tensor_weights};
use morps_core::sym::{Arith, Domain, Fixed, Leaf, Sinks, Source};
use morps_field::kernels::Acc256;
use morps_field::{LOG_PACKING, PACKING};
use morps_field::{dot, eq_table};
use rayon::prelude::*;

mod check;
mod claim;
mod prove;
mod rider;
mod schedule;
mod statement;
mod table;
#[cfg(test)]
mod tests;

pub use check::{FoldOutput, FoldRun, check, prove};
use check::{RoundsCheck, check_weights};
#[cfg(any(test, feature = "testing"))]
pub use claim::public_claims;
pub use claim::{ZNumbering, col_weight, committed_claims, lift_claim, z_vector};
use prove::RoundsProver;
pub use rider::{
    Challenge, Rider, RiderIn, RiderPair, coords_from_host_order, in_host_order, paired_heads, paired_landings, read_rider_scalars, ride, ride_check,
    ride_check_paired, ride_paired, rider_step, send_paired, send_rider_scalars, step_paired, units,
};
pub use schedule::{CheckJob, FoldJob, Schedule, StreamGroup, check_grouped, check_scheduled, prove_grouped, prove_scheduled, round_blocks};
use schedule::{run_checks, shape};
pub use statement::{FoldStatement, PublicStream};
pub use table::StrippedStream;
use table::{batch_weights, term_extension};

message!(
    /// One round scalar: a committed or stripped claim's, or one of the clear batch's two.
    FoldScalar, Tag::FoldScalar, { s }
);

/// The engine's shape: one phase of round scalars, `var` = `ν_tot ×`
/// [`fold_scalars_per_round`] (round-major: one scalar per committed
/// stream, then the clear claims' scalars; all of a round's scalars precede
/// its challenge).
pub const FOLD_SHAPE: Shape = Shape::new(&[(FoldScalar::KIND, Count::Var)]);

/// Round messages the fold sends per round, for `n_claims` claims of which
/// the first `n_committed` are committed and the rest sent `clear`: one
/// stream per committed claim, then the clear claims' scalars
/// ([`PublicStream::scalars`]). This is the stride of the fold's message
/// indices, not the claim count.
pub fn fold_scalars_per_round(n_committed: usize, n_claims: usize, clear: PublicStream) -> usize {
    assert!(n_committed <= n_claims, "more committed claims than claims");
    n_committed + clear.scalars(n_claims - n_committed)
}
