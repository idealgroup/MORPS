//! The IOP layer: the Keccak chain and its selector statement
//! ([`keccak`]), and the proof-side engines for a child's query set
//! ([`lookup_encode`]: the code and the cap at the positions, the column
//! fold, the path steering). Nothing here names a PCS: a statement
//! is handed the grid its witness sits in (`morps_core::cs::Grid`).

#![cfg_attr(test, allow(clippy::disallowed_methods, reason = "unit tests may zip unequal lengths; library code may not (clippy.toml)"))]

pub mod keccak;
/// The lookup-encode sumcheck: proves that queried codeword columns are the
/// encoding of the committed row, so a recursive verifier can prove the
/// consistency check instead of performing it.
pub mod lookup_encode;
