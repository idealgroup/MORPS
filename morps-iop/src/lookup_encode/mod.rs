//! A child opening's query half as protocols over a level's tiles, over the
//! additive-NTT code and F_{2^128} (docs/additive-encode-mle.md §5):
//! [`query`](crate::lookup_encode::query) (fold consistency and the top
//! boundary), [`cols`](crate::lookup_encode::cols) (the column fold it
//! starts from), [`steering`](crate::lookup_encode::steering) (the Merkle
//! paths) and [`msg`](crate::lookup_encode::msg) (their message kinds).
//!
//! The query axis is `2^k`: its first `live` entries are the squeezed
//! positions in squeeze order, repeats included, and the rest padding at
//! position 0 with batching weight zero. The verifiers are written against
//! [`morps_core::sym::Source`] and the provers send through a
//! [`Sink`](morps_core::channel::Sink), so the padded prover is the plain
//! one at `Prover<`[`Padding`](morps_core::sym::Padding)`>`.

pub mod cols;
pub mod msg;
pub mod query;
pub mod steering;

use morps_core::F128;

/// The code a PCS shape commits under: every committed row holds
/// `2^log_row_len` message columns, RS-encoded to `2^log_encode_len` on
/// the commitment's domain, the standard coset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpeningStatement {
    /// log₂ message columns per committed row.
    pub log_row_len: usize,
    /// log₂ codeword columns per committed row.
    pub log_encode_len: usize,
}

impl OpeningStatement {
    /// **The code an opening's numbers imply** (`docs/pcs-interface.md`
    /// §1.4), read off the tape ([`morps_artifact::security::OpeningDims`]): the
    /// row is the *message* `K` the code encodes, zero-extended to the next
    /// power of two, the codeword the domain.
    pub fn of(dims: &morps_artifact::security::OpeningDims) -> Self {
        Self { log_row_len: morps_core::mle::log2_ceil(dims.row), log_encode_len: dims.log_domain }
    }
}

/// Compressed round polynomial: `[c0, c2]` of `g = c0 + c1·X + c2·X²`.
pub type RoundPoly = [F128; 2];
