//! The zk-Ligero prover and verifier (`docs/zk-lincheck.md` §3), ending at
//! `r = 0`: `ū` sent in the clear.
//!
//! The flow, from `λ` through the row and column sumcheck to `ū` and the
//! queries, is `docs/zk-lincheck.md` §3.3; the three mask constraints are
//! appended after the caller's, which come through [`ConstraintSource`]
//! (`docs/pcs-interface.md` §5). The terminal weight `μ̃(ξ)` is arithmetic
//! in the verifier's domain ([`mu::mu_at`], `docs/zk-lincheck.md` §7.3).
//!
//! The verifier is generic over [`Domain`] and is two functions called in
//! order on one handle, [`verify_row_half`] and [`verify_query_half`]; its
//! one leaf (`pcs.row_mle`) and its formulas are `docs/pcs-interface.md` §6.
//! The prover is [`prove_committed`].

#[cfg(test)]
pub(crate) mod reference;

use crate::msg::{COLUMN_ROUNDS, FoldNonce, OPENING_QUERY, OPENING_ROW, OPENING_SWITCH, PowNonce, ROW_ROUND, SHat, SHatHead, UBar, ubar_msgs};
use morps_artifact::security::Grind;
use morps_core::VerifyError;
use morps_core::channel::{Message, Prover, RoundPair, Sink, Verifier};
use morps_core::mle::eq_table_bound_order;
use morps_core::sym::{Arith, Domain, EqTable, LinearMap, Plain, Ring, Source};
use morps_field::{F128, eq_table};

use super::commit::{Cells, Committed};
use super::fast::{lambda_map, residual_weight_fast};
use super::layout::Layout;
use super::{mu, twist};
use morps_artifact::leaf::{OrbitCheck, PHat, Piece, RowMle, orbit_check};
use morps_core::query::wire_positions;
use morps_field::F2Map;

mod batch;
mod beep;
#[cfg(any(test, feature = "testing"))]
pub mod mask_rank;
mod open;
mod source;
mod verify;

pub use batch::*;
pub use beep::{b_tilde, sample_shape, send_sample};
pub use open::*;
pub use source::*;
pub use verify::*;

#[cfg(test)]
mod tests;

/// The queried codeword positions in squeeze order, one per challenge,
/// repeats included: the low `log_domain` bits of each challenge's low
/// lane. This is the order the recursive query consumer checks.
pub(super) fn squeezed_positions(layout: &Layout, squeezes: &[F128]) -> Vec<usize> {
    let mask = layout.codeword_len() - 1;
    squeezes.iter().map(|c| (c.lo as usize) & mask).collect()
}

/// `pcs.row_mle` over `u_bar`, its lane map `layout`'s: one piece a run of
/// consecutive live columns and coefficients, then the query padding at
/// `cube_cols` ([`Layout::position`], `docs/beep-opening.md` §3.4). Missing
/// entries read as zero; the verifier refuses a wrong-shaped proof before it
/// asks.
pub fn row_mle(layout: &Layout, u_bar: &[F128]) -> RowMle {
    let mut pieces: Vec<Piece> = Vec::new();
    for c in (0..layout.cube_cols()).filter(|&c| layout.is_live(c)) {
        let e = layout.phys(c) as u64;
        match pieces.last_mut() {
            Some(q) if q.col + q.len == c as u64 && q.elem + q.len == e => q.len += 1,
            _ => pieces.push(Piece { col: c as u64, elem: e, len: 1 }),
        }
    }
    if layout.q_len() > 0 {
        pieces.push(Piece { col: layout.cube_cols() as u64, elem: layout.q_block_start() as u64, len: layout.q_len() as u64 });
    }
    RowMle::laid(layout.nu_cols(), pieces, u_bar)
}

/// `pcs.p_hat` over `sources`' row cells on `layout`, and their
/// coefficients, its arguments after the point.
pub fn p_hat<V: Arith>(layout: &Layout, sources: &[&dyn ConstraintSource<V>]) -> (PHat, Vec<V>) {
    let n_app: usize = sources.iter().map(|s| s.len()).sum();
    let ell = morps_core::mle::log2_ceil(batch_size(n_app, mask_count(layout)));
    let (mut cells, mut coefs, mut k) = (Vec::new(), Vec::new(), 0);
    for src in sources {
        for i in 0..src.len() {
            // Application constraint `k` is batch index `k + 1`.
            k += 1;
            src.for_each_row_cell(i, &mut |row, col, g| {
                cells.push((k, row, col));
                coefs.push(g);
            });
        }
    }
    (PHat::new([ell as usize, layout.nu(), layout.nu_cols()], cells), coefs)
}
