//! **zk-Ligero for tests** (feature `testing`): a proof file's map for the
//! tamper harness ([`tamper`]), an opening's caller ([`opening_prover`],
//! [`opening_verifier`]), a mask block's rank ([`MaskRank`]), a test's
//! PCS ([`pcs`]), and the lifted identity as a CART artifact
//! ([`identity_artifact`]).

pub mod tamper;

use morps_cart::{Builder, content_hash_of};
use morps_core::channel::{Prover, Verifier};
use morps_core::sym::{Domain, Fixed, Plain};
use morps_core::wire::ProofReader;
use morps_core::{F128, VerifyError};
use morps_hash::Digest;

use crate::mode::Mode;
use crate::zk::Pcs;
use morps_core::cs::{Constraint, Pcs as _, Sample};

/// **A test's PCS** ([`Pcs::build`], `docs/pcs-interface.md` §4.1): the
/// recipe of `grid` at a `2^log_domain` domain and `n_queries` queries, with
/// no grind. The grid is built as given: unboxed ([`morps_core::cs::Grid::new`],
/// [`morps_core::cs::Grid::split`]) stays unboxed.
///
/// # Errors
///
/// As [`Pcs::build`].
pub fn pcs<M: Mode>(grid: morps_core::cs::Grid, log_domain: usize, n_queries: usize) -> Result<Pcs<M>, String> {
    Pcs::build(&crate::geometry::PcsShape { grid, log_domain, n_queries, grind: Default::default() })
}

/// The mask block's rank (`docs/zk-lincheck.md` §4.5).
pub use crate::ligero::protocol::mask_rank::{MaskRank, mask_block_rank, mask_block_rank_at, sample_padding_rank};

/// **A test's caller of an opening, prover side**: a transcript at `label`
/// that has bound every claimed value of `batch` ([`bound`]) and sent the
/// commitment ([`morps_core::cs::send_commitment`]) and its sample
/// ([`morps_core::cs::Pcs::sample`]), which is what
/// [`morps_core::cs::Pcs::open`] requires of its handle (`docs/transcript.md`
/// rule 5); with the sample's points, for the opening. A level's transcript
/// binds its values its own way; a test binds them here, so a lie about a
/// value is bound before `λ` as in a level.
pub fn opening_prover<M: Mode>(
    pcs: &Pcs<M>,
    label: &[u8],
    commitment: &[Digest],
    pd: &crate::zk::ZkProverData,
    batch: &[Constraint],
) -> (Prover<Plain>, [F128; crate::ligero::layout::SAMPLES]) {
    let mut p = Prover::over(bound(label, batch), Plain);
    debug_assert_eq!(commitment.len(), pcs.commitment_len(), "a cap of this PCS");
    morps_core::cs::send_commitment(commitment, &mut p);
    let sampled = pcs.sample(pd, &mut p);
    (p, sampled)
}

/// A commitment as a verifier read it: its cap and its sample.
pub type Committed<D> = (Fixed<Vec<Digest>>, Sample<<D as Domain>::Val>);

/// [`opening_prover`]'s verifier: a transcript at `label` in `dom` over the
/// proof stream `log` that has bound `batch`'s claimed values and read the
/// cap ([`morps_core::cs::read_commitment`]) and its sample
/// ([`morps_core::cs::read_sample`]). Returns the handle and both, ready
/// for [`Pcs::verify`].
///
/// # Errors
///
/// A stream too short for the cap.
pub fn opening_verifier<'r, M: Mode, D: Domain>(
    pcs: &Pcs<M>,
    label: &[u8],
    dom: D,
    log: &'r [u8],
    batch: &[Constraint],
) -> Result<(Verifier<'r, D>, Committed<D>), VerifyError> {
    let mut v = Verifier::over(bound(label, batch), dom, ProofReader::new(log));
    let cap = morps_core::cs::read_commitment(pcs.commitment_len(), &mut v)?;
    let sample = morps_core::cs::read_sample(pcs.sample_shape(), &mut v)?;
    Ok((v, (cap, sample)))
}

/// A transcript at `label` that absorbed the claimed values, in batch order,
/// as one run.
fn bound(label: &[u8], batch: &[Constraint]) -> morps_core::transcript::Transcript {
    let mut t = morps_core::transcript::Transcript::new(label);
    t.absorb_slice(&batch.iter().map(|c| c.value).collect::<Vec<F128>>());
    t
}

/// The identity lifted to a level's master dims (`docs/matrix-folding.md`
/// §6's low-corner lift): a test matrix, built for tests and under the
/// `testing` feature.
pub const LIN_IDENTITY: &str = "lincheck.identity";

/// Emit the lifted identity: `2^log_rows × 2^log_cols` with `M[i][i] = 1`
/// for `i < 2^log_inner` and nothing else: one aligned run.
pub fn identity_artifact(log_inner: u32, log_rows: u32, log_cols: u32) -> Result<Vec<u8>, String> {
    if log_inner > log_rows || log_inner > log_cols {
        return Err(format!("identity of 2^{log_inner} does not fit 2^{log_rows} × 2^{log_cols}"));
    }
    let err = |e: morps_cart::Error| e.to_string();
    let mut b = Builder::new();
    let rows = b.space("rows", &[("row", log_rows)]).map_err(err)?;
    let cols = b.space("cols", &[("col", log_cols)]).map_err(err)?;
    let body = b.run_list(&[(0, 1u32 << log_inner, 0)]);
    b.matrix(LIN_IDENTITY, rows, cols, &[], body).map_err(err)?;
    Ok(b.build())
}

/// The content hash of the lifted identity, what a leaf over it declares
/// through `Leaf::matrix`.
pub fn identity_hash(log_inner: u32, log_rows: u32, log_cols: u32) -> Result<[u8; 32], String> {
    content_hash_of(&identity_artifact(log_inner, log_rows, log_cols)?, LIN_IDENTITY).map_err(|e| e.to_string())
}
