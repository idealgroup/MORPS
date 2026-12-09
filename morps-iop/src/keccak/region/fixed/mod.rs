//! The fixed-bytes claims: the verifier-stated claims that pin every cell
//! of `Preimages` whose value the shape fixes — the capacity, the side
//! channel of lane 16, the zero fill and `0x06` a message ending inside the
//! payload lanes leaves behind it, the transcript's framing and label, and
//! the zero claims of a child's query set. They say that what
//! [`super::tables`]' `Preimages` absorbed is a rate-only XOR of the
//! format's bytes.
//!
//! Entry points: [`specs`] / [`try_specs`] (one [`FixedClaimSpec`] per
//! class, [`Kind`] and [`Span`]), [`prove_fixed`] and [`run_fixed`]; the
//! per-block constants are deferred [`FixedVector`]s, each a
//! `keccak.fixed_contract` leaf ([`FixedLeaf`]) built from the schedule's
//! [`Framing`]. The kinds, each claim's instance box, the points and the
//! value are (docs/hash-layout.md §6); the message format
//! (docs/hash-function.md §4.1). It opens no phase: the deferred leaves are
//! neither sent nor absorbed.

use crate::keccak::{CAPACITY_LANE, LANE_BITS};
use morps_hash::MESSAGE_RATE;
/// The capacity's cut axis: eight lanes, `2^9` values exactly.
const CAPACITY_LG: usize = 9;
/// Lane 16's cut axis: one lane, `2^6` values exactly; lane 1's (the
/// grind's) is the same width.
const LANE16_LG: usize = 6;
/// Payload bits of one block: the tail's cut axis, `2^10` exactly.
const MESSAGE_BITS: usize = 8 * MESSAGE_RATE;
/// The tail's cut axis.
const TAIL_LG: usize = 10;

mod framing;
mod leaf;
mod prove;
mod spec;
mod vectors;

#[cfg(test)]
mod tests;

pub use framing::{Framing, Kind, Span};
pub use leaf::{FixedLeaf, contraction_params, framing_leaf};
#[cfg(any(test, feature = "testing"))]
pub use prove::check_contractions;
pub use prove::{prove_fixed, run_fixed};
pub(in crate::keccak::region) use spec::build_specs;
pub use spec::{FixedClaimSpec, specs, try_specs};
pub(crate) use vectors::row_block;
pub use vectors::{FixedVector, VectorRows, VectorShape, vectors};
