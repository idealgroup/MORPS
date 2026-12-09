//! The Keccak GKR protocols' message types and shapes.
//!
//! Each message kind is a type, so the wire arity and the framing tag are
//! checked: sending a message of the wrong kind in a phase is a
//! phase-cursor panic, and passing one kind where another is expected does
//! not typecheck. The [`Shape`] tables drive phase checking on both sides
//! and size the proof.

use morps_core::channel::{Count, Shape, Tag, message};

// ------------------------------------------------------- chi layer

message!(
    /// Instance round of a chi layer: `[q1, q2]`, the tail of the
    /// eq-factored quadratic (`q0` is recovered from the claim).
    EqTail, Tag::EqTail, { q1, q2 }
);

message!(
    /// Dense z/y round: `[c0, c2, c3]` of the cubic (`c1` by sum recovery).
    DenseTail, Tag::DenseTail, { c0, c2, c3 }
);

message!(
    /// Early termination: `w_{i-1}` restricted to boolean `x = 0..4`,
    /// as `w0..w4`.
    Slices, Tag::Slices, { w0, w1, w2, w3, w4 }
);

// ---------------------------------------------------- witness layer

message!(
    /// Witness dense round: `[c0, c2]` of the quadratic.
    WitDenseTail, Tag::WitDenseTail, { c0, c2 }
);

message!(
    /// The terminal leaf `x~_wit(sigma*)`, handed to the PCS.
    ///
    /// Tags are the registry's ([`Tag`], `morps_core::channel`) and globally
    /// unique: the tag is absorbed as the framing byte, so a kind mismatch
    /// between prover and verifier diverges the sponge.
    WitnessLeaf, Tag::WitnessLeaf, { value }
);

// ------------------------------------------------------------ shapes

/// One chi layer: `nu` instance rounds, 6 z + 3 y dense rounds, the slices.
pub const LAYER: Shape = Shape::new(&[(EqTail::KIND, Count::Var), (DenseTail::KIND, Count::Fixed(9)), (Slices::KIND, Count::Fixed(1))]);

/// One round of the witness layer, as its own phase: every one of its
/// `nu + 12` rounds dense, each followed by the riders' scalars, if any.
/// The eq-stripped kernel's instance rounds are rescaled by the tail
/// before sending and have no message kind of their own.
pub const WITNESS_ROUND: Shape = Shape::new(&[(WitDenseTail::KIND, Count::Fixed(1))]);

/// The witness layer's terminal, as one phase: `x_wit`'s leaf.
pub const WITNESS_LEAF: Shape = Shape::new(&[(WitnessLeaf::KIND, Count::Fixed(1))]);
