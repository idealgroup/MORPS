//! The opening's message types and its phase shape (the commitment's
//! messages are `morps_core::cs`'s).
//!
//! Five kinds, `0x30`–`0x32`, `0x34` and `0x35` of the second protocol
//! range (`morps_core::channel::Tag`, `docs/hash-function.md` §5): the
//! ring-switch message `t` (a head and full runs), the row RLC `ū`, the
//! query phase's nonce and a row round's nonce. With the shared [`RoundPair`](morps_core::channel::RoundPair) they
//! are all the opening sends; `t` and `ū` are runs of eight-element
//! messages. The [`Shape`] is `ν + 4` phases: [`OPENING_SWITCH`], one
//! [`ROW_ROUND`] per row round, [`OPENING_ROW`], [`COLUMN_ROUNDS`] and
//! [`OPENING_QUERY`]. The order, the arities and why nothing else is
//! absorbed are `docs/pcs-interface.md` §3.3.

use morps_core::channel::{Count, Message, Shape, Tag, message};

message!(
    /// Eight orbit values `t_i` of the ring-switch message, ascending: the
    /// run after [`SHatHead`], message `k` carrying Frobenius powers
    /// `8(k+1)..8(k+1)+8` (`docs/packing-field.md` §3:
    /// `t_i = Σ_{x,j} f(x,j)·A_i(x,j)`, `A_i = Σ_u β_u^∨·W(·,u)^{2^i}`). The
    /// name and tag are the bit-matrix message's (`Ŝ⟨c⟩ = Σ_i
    /// (β_c^∨)^{2^i}·t_i`), but a slot is an orbit value, not a column. The
    /// verifier's `V_bits` and `r''`-batching range over the whole run, so
    /// the chunk boundaries mean nothing.
    SHat, Tag::SHat, { s0, s1, s2, s3, s4, s5, s6, s7 }
);

message!(
    /// The first seven orbit values `t_1 … t_7` of the ring-switch message.
    /// `t_0` is not sent (`docs/zk-lincheck.md` §3.2): index 0 is carried by
    /// the residual weight alone, so 127 values go on the wire and every
    /// [`SHat`] after this one is full.
    SHatHead, Tag::SHatHead, { s0, s1, s2, s3, s4, s5, s6 }
);

message!(
    /// Eight entries `ū_j` of the row RLC, ascending: message `i` carries
    /// columns `8i..8i+8` (`docs/zk-lincheck.md` §3.3,
    /// `docs/zk-lincheck.md` §3.3: the column rounds end in
    /// `μ̃(ξ)·ũ(ξ)`, `ũ(ξ) = Σ_j eq(ξ,j)·ū_{phys(j)}`, which the queried
    /// positions test against the codeword). `ū` has `K = live_cols + q′`
    /// entries, a multiple of eight (`ligero::layout::Layout::msg_len`), so
    /// every message is full and nothing is padded.
    UBar, Tag::UBar, { u0, u1, u2, u3, u4, u5, u6, u7 }
);

message!(
    /// The query phase's proof-of-work nonce, the `u64` widened into one field
    /// element (zero with no grinding). After `ū`, before the query squeezes
    /// (`docs/zk-lincheck.md` §5 D6); the run closes after it, and the first
    /// challenge squeezed from the next block (query 0) must have the low
    /// `grind_bits` bits of its lane 1 zero (`docs/hash-function.md` §5.1).
    PowNonce, Tag::PowNonce, { nonce }
);

message!(
    /// A row-sumcheck round's proof-of-work nonce, the `u64` widened into one
    /// field element (`docs/pcs-interface.md` §9). Sent after the round's
    /// `RoundPair` and before its challenge `α_i`, in every row round of an
    /// opening whose fold grinds ([`Grind::fold`] `> 0`), in none otherwise.
    /// The run closes after it; `α_i` is the first challenge squeezed, and
    /// the second, the other half of the same digest, must have the low
    /// `fold` bits of its lane 1 zero (`docs/hash-function.md` §5.1).
    FoldNonce, Tag::FoldNonce, { nonce }
);

/// The [`SHat`] messages an opening schedule of width `w`
/// ([`morps_artifact::security::OpeningDims::width`]) takes after its one [`SHatHead`]:
/// `w / ARITY − 1`, `15` for every opening the PCS makes.
pub const fn shat_msgs(width: usize) -> usize {
    width / SHat::ARITY - 1
}

/// The opening's first phase: the 16 ring-switch chunks, the head then the
/// full ones (`r''` is squeezed after them; squeezes need no phase).
pub const OPENING_SWITCH: Shape = Shape::new(&[(SHatHead::KIND, Count::Fixed(1)), (SHat::KIND, Count::Fixed(shat_msgs(morps_field::PACKING)))]);

/// One row-sumcheck round: its [`RoundPair`](morps_core::channel::RoundPair),
/// then its [`FoldNonce`] when the fold grinds; `var` is `1` then, `0`
/// otherwise. `α_i` (and the grind's challenge after it) is squeezed at the
/// end.
pub const ROW_ROUND: Shape = Shape::new(&[(Tag::RoundPair, Count::Fixed(1)), (FoldNonce::KIND, Count::Var)]);

/// The column rounds (`docs/zk-lincheck.md` §3.3), after [`OPENING_ROW`]:
/// `ν_c` [`RoundPair`](morps_core::channel::RoundPair)s, a challenge after
/// each; `var` is `ν_c`. None grinds. The terminal check follows, and
/// nothing is squeezed before the query half.
pub const COLUMN_ROUNDS: Shape = Shape::new(&[(Tag::RoundPair, Count::Var)]);

/// The `K/8` chunks of `ū`, straight after the last row round; `var` is
/// `K/8`. The column rounds follow (`docs/pcs-interface.md` §3.3).
pub const OPENING_ROW: Shape = Shape::new(&[(UBar::KIND, Count::Var)]);

/// The query half's phase: the nonce, straight after the last column round;
/// the `t` query squeezes follow, the first carrying the grind bits in its
/// high lane (`docs/zk-lincheck.md` §5 D6, `docs/hash-function.md` §5.1).
pub const OPENING_QUERY: Shape = Shape::new(&[(PowNonce::KIND, Count::Fixed(1))]);

/// Wire chunks a `ū` of `msg_len` entries takes, `⌈K/8⌉`: the
/// [`OPENING_ROW`] phase's `var`. `K` is a multiple of eight, so every chunk
/// is full; for another length the prover asserts and the verifier's replay
/// rejects.
pub const fn ubar_msgs(msg_len: usize) -> usize {
    msg_len.div_ceil(UBar::ARITY)
}
