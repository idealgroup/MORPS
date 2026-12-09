//! The message kinds and shapes the lookup-encode protocols share: the
//! degree-2 round tail, the evaluation pair a phase ends with, one scalar
//! on its own, and the claimed value at a protocol's head. What the tails
//! and evaluations mean belongs to the relation that walks the phase, not
//! to the wire. A protocol's own shapes are declared beside it.

use morps_core::channel::{ClaimedSum, Count, RoundPair, Shape, Tag, message};
use morps_sumcheck::linrows::Scalar;

message!(
    /// The two evaluations a phase ends with, `(e0, e1)`; their meaning is the
    /// walking relation's.
    Evals, Tag::Evals, { e0, e1 }
);

// Tags are the registry's (`morps_core::channel::Tag`) and globally
// unique; 0x0A is recorded there as `Evals`, and the shared kinds live
// in `morps_core::channel`.

// ------------------------------------------------------------ shapes

/// One claimed value at a protocol's head (the query check's batched top
/// digests), of the shared [`ClaimedSum`] kind.
pub const OUTPUT: Shape = Shape::new(&[(ClaimedSum::KIND, Count::Fixed(1))]);

/// The steering zerocheck: `var` round tails, then two evaluation pairs
/// (`(parent_left, parent_right)`, `(leaf, children)`), then the selector.
pub const STEER: Shape = Shape::new(&[(RoundPair::KIND, Count::Var), (Evals::KIND, Count::Fixed(2)), (Scalar::KIND, Count::Fixed(1))]);
