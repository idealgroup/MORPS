//! Typed Fiat-Shamir channels: one place that pairs "absorb a prover
//! message" with "write it to the stream / read it back", so the prover
//! and verifier of a protocol cannot drift apart in what they send or in
//! what order: the kind is a [`Message`] type, the order a [`PhaseCursor`]
//! over a [`Shape`], the count the phase views' `close`
//! (`docs/transcript.md` §5). Each message is absorbed tagged through
//! [`Transcript::absorb_tagged`] (`docs/hash-function.md` §4).
//!
//! **The two handles.** [`Prover`] owns the transcript and the [`Sinks`];
//! [`Verifier`] the transcript and the [`Domain`]. Phases open on them
//! ([`Prover::run_phase`], [`Verifier::run_phase`]) and the squeezes and
//! leaf calls live on them, so no protocol function names a bare
//! [`Transcript`]; the only way past is [`Prover::into_parts`],
//! [`Verifier::into_parts`] and [`Verifier::over`] (`docs/transcript.md`
//! §4). Pinned by `morps-core/tests/no_bare_transcript.rs`.

use crate::F128;
use crate::error::{StreamError, VerifyError};
use crate::mle::Bound;
use crate::round::Update;
use crate::sym::seal::{RawSource, Wrap};
use crate::sym::{Constants, Domain, Fixed, Leaf, PaddedMessage, Sinks, Source};
use crate::transcript::{Keyed, Transcript};
use crate::wire::ProofReader;
use morps_field::ZipEq;
use morps_hash::WIDTH;

/// Largest [`Message::ARITY`] the fixed-size encode buffer supports.
pub const MAX_ARITY: usize = 8;

/// One kind of prover message. `TAG` names the kind for the sponge's
/// framing and phase checking; `ARITY` is its width in field elements.
pub trait Message: Copy + Sized {
    /// The kind's framing tag: the byte of its [`Tag`] variant, absorbed in
    /// lane 16 at the slot its first element fills. Declare a kind with
    /// [`message!`] and the tag comes from the registry.
    const TAG: u8;
    /// Wire width in field elements, `<= MAX_ARITY`, fixed per tag (so the
    /// framing omits a length).
    const ARITY: usize;

    /// Write this message's field elements into `out[..ARITY]`.
    fn encode(&self, out: &mut [F128; MAX_ARITY]);
    /// Read a message from exactly `ARITY` field elements.
    fn decode(src: &[F128]) -> Self;
}

// ------------------------------------------------------------ registry

/// The registry from its one table: each row `Name = byte, arity;` with
/// its doc comment generates the enum and every lookup over it.
macro_rules! registry {
    ($(#[$meta:meta])* $vis:vis enum $tag:ident {
        $($(#[$doc:meta])* $name:ident = $byte:literal, $arity:literal;)+
    }) => {
        $(#[$meta])*
        #[repr(u8)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        $vis enum $tag {
            $($(#[$doc])* $name = $byte,)+
        }

        impl $tag {
            /// Every registered kind, in table order (tag order).
            pub const ALL: &'static [$tag] = &[$($tag::$name),+];

            /// The kind's wire width in field elements, the registry's arity column.
            /// Each kind's struct asserts its field count against it at compile time
            /// ([`message!`]).
            pub const fn arity(self) -> usize {
                match self {
                    $($tag::$name => $arity,)+
                }
            }

            /// The kind's name, as the registry table spells it.
            pub const fn name(self) -> &'static str {
                match self {
                    $($tag::$name => stringify!($name),)+
                }
            }

            /// The registered kind a framing byte names, or `None` for a byte no kind
            /// claims.
            #[cfg(any(test, feature = "testing"))]
            pub const fn from_u8(b: u8) -> Option<$tag> {
                match b {
                    $($byte => Some($tag::$name),)+
                    _ => None,
                }
            }
        }

        const _: () = {
            $(assert!($tag::is_protocol_tag($byte), "registry: a tag outside the protocol ranges");)+
        };
    };
}

registry! {
    /// The protocol-message tag registry: every message kind the stack can
    /// absorb into a live transcript. The discriminant is the framing byte
    /// [`Transcript::absorb_tagged`] writes into lane 16, so two kinds cannot
    /// claim one byte. `registry!` generates from the table the enum,
    /// [`Tag::ALL`], [`Tag::arity`] (one arity per tag), [`Tag::name`],
    /// `Tag::from_u8` and a compile-time check that every byte is a
    /// [`Tag::is_protocol_tag`] (`docs/hash-function.md` §5 is the human copy,
    /// pinned equal by `morps-snark/tests/tag_registry.rs`).
    ///
    /// Tags are global, not per-protocol: a tag is bound into the sponge, so
    /// uniqueness must hold across everything that can share a transcript.
    /// Core knows each kind's name and arity, never its type; the struct is
    /// declared where its protocol lives ([`message!`]) and points at its
    /// variant.
    ///
    /// Protocol tags are `0x04..=0x0F` and `0x30..=0x3F`
    /// ([`Tag::is_protocol_tag`]); `docs/hash-function.md` §5 has every range
    /// and the allocation. The wire and the artifact stay `u8`
    /// ([`Message::TAG`], [`crate::trace::Event::ReadMsg`]); `Tag::from_u8`
    /// looks a byte up.
    pub enum Tag {
        /// Chi-layer instance round `[q1, q2]` (`morps_iop::keccak::msg::EqTail`).
        EqTail = 0x04, 2;
        /// Chi-layer z/y dense round `[c0, c2, c3]` (`morps_iop::keccak::msg::DenseTail`).
        DenseTail = 0x05, 3;
        /// Chi-layer early-termination slices (`morps_iop::keccak::msg::Slices`).
        Slices = 0x06, 5;
        /// An eq-stripped linear round `[q1]`: the column fold's
        /// (`morps_iop::lookup_encode::cols::ColsEqTail`).
        ColsEqTail = 0x07, 1;
        /// Witness dense round `[c0, c2]` (`morps_iop::keccak::msg::WitDenseTail`).
        WitDenseTail = 0x08, 2;
        /// Witness terminal leaf (`morps_iop::keccak::msg::WitnessLeaf`).
        WitnessLeaf = 0x09, 1;
        /// The two reduced evaluations closing a lookup-encode phase
        /// (`morps_iop::lookup_encode::msg::Evals`).
        Evals = 0x0A, 2;
        /// One round of the SC consumer's Hadamard sumcheck `[c0, c2, c3]`
        /// (`morps_sumcheck::hadamard::GateRound`).
        GateRound = 0x0B, 3;
        /// The shared degree-2 round `(c0, c2)` ([`RoundPair`]).
        RoundPair = 0x0C, 2;
        /// One scalar on its own (`morps_sumcheck::linrows::Scalar`): the
        /// lincheck's evaluation, a lookup-encode evaluation or round scalar.
        Scalar = 0x0D, 1;
        /// One round scalar of a fold stream (`morps_sumcheck::fold::FoldScalar`).
        FoldScalar = 0x0E, 1;
        /// The shared claimed sum at a protocol's head ([`ClaimedSum`]).
        ClaimedSum = 0x0F, 1;
        /// Eight orbit values of the PCS opening's ring-switch message
        /// (`morps_pcs::msg::SHat`); `w/8 − 1` per opening.
        SHat = 0x30, 8;
        /// Eight entries of the PCS opening's row RLC `ū`
        /// (`morps_pcs::msg::UBar`); `K/8` per opening, every one full:
        /// the layout rounds `K` to a multiple of eight
        /// (`ligero::layout::Layout::msg_len`).
        UBar = 0x31, 8;
        /// The PCS query phase's proof-of-work nonce
        /// (`morps_pcs::msg::PowNonce`).
        PowNonce = 0x32, 1;
        /// One entry of a level's commitment cap, a 32-byte digest in two
        /// elements ([`Cap`]). The cap is the commitment: the
        /// prover sends every entry in the clear, before the first challenge.
        Cap = 0x33, 2;
        /// A PCS row-sumcheck round's proof-of-work nonce
        /// (`morps_pcs::msg::FoldNonce`): after the round's `RoundPair`,
        /// before its challenge, in every round of an opening whose fold
        /// grinds.
        FoldNonce = 0x34, 1;
        /// The first seven orbit values `t_1 … t_7` of the PCS opening's
        /// ring-switch message (`morps_pcs::msg::SHatHead`); one per opening.
        SHatHead = 0x35, 7;
        /// Five coefficients of a query-axis round's eq-stripped polynomial
        /// (`morps_iop::lookup_encode::query::AxisTail`); `⌈d/5⌉` per round
        /// of degree `d`.
        AxisTail = 0x36, 5;
        /// The answers of one fold round's two out-of-domain samples
        /// ([`crate::cs::SampleAnswers`], `docs/beep-opening.md` §3.2): the
        /// commitment's round after its cap, the opening's after each row
        /// round but the last.
        SampleAnswers = 0x37, 4;
        /// The system protocol's landing `[q, a, b]`, sent in the clear
        /// (`morps_snark::system::SystemLanding`, `docs/zk-pads.md` §5.2).
        SystemLanding = 0x38, 3;
    }
}

impl Tag {
    /// Whether `b` lies in a protocol-message range, `0x04..=0x0F` or
    /// `0x30..=0x3F`: what the framing ([`Transcript::absorb_tagged`]), the
    /// artifact loader (`crate::artifact::decode`) and their Python mirror
    /// check a read event's tag against. The range, not membership in
    /// [`Tag::ALL`], so the Python side needs no table.
    pub const fn is_protocol_tag(b: u8) -> bool {
        matches!(b, 0x04..=0x0F | 0x30..=0x3F)
    }
}

/// Declare one message kind: a named struct with named `F128` fields,
/// its [`Message`] impl, and a compile-time check that the field count
/// is the registry's arity for its [`Tag`].
///
/// ```
/// use morps_core::channel::{message, Message, Tag, MAX_ARITY};
/// use morps_core::F128;
///
/// message!(
///     /// One round's compressed pair.
///     Pair, Tag::RoundPair, { c0, c2 }
/// );
///
/// let m = Pair::new([F128::ONE, F128::ZERO]);
/// assert_eq!((Pair::TAG, Pair::ARITY), (0x0C, 2));
/// assert_eq!(m.elems(), [F128::ONE, F128::ZERO]);
/// let mut buf = [F128::ZERO; MAX_ARITY];
/// m.encode(&mut buf);
/// assert_eq!(Pair::decode(&buf), Pair { c0: F128::ONE, c2: F128::ZERO });
/// ```
///
/// Field order is wire order. The struct is `Copy` with public fields;
/// `elems` is the wire view. `new` takes the elements as one array, not
/// positional arguments: one argument at every arity (up to eight
/// same-typed elements a caller could transpose), the inverse of `elems`.
#[macro_export]
macro_rules! message {
    ($(#[$meta:meta])* $name:ident, $tag:expr, { $($field:ident),+ $(,)? }) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub struct $name {
            $(
                #[doc = concat!("Element `", stringify!($field), "` of the message, in wire order.")]
                pub $field: $crate::F128,
            )+
        }

        impl $name {
            /// The kind's registry entry.
            pub const KIND: $crate::channel::Tag = $tag;

            /// From its elements, in wire order (one array, whatever the arity).
            pub const fn new(
                elems: [$crate::F128; [$(stringify!($field)),+].len()],
            ) -> Self {
                let mut i = 0usize;
                $(
                    let $field = elems[i];
                    i += 1;
                )+
                let _ = i;
                Self { $($field),+ }
            }

            /// Its elements, in wire order.
            pub fn elems(&self) -> [$crate::F128; <Self as $crate::channel::Message>::ARITY] {
                [$(self.$field),+]
            }
        }

        impl $crate::channel::Message for $name {
            const TAG: u8 = $tag as u8;
            const ARITY: usize = [$(stringify!($field)),+].len();
            fn encode(&self, out: &mut [$crate::F128; $crate::channel::MAX_ARITY]) {
                let mut i = 0;
                $(
                    out[i] = self.$field;
                    i += 1;
                )+
                let _ = i;
            }
            fn decode(src: &[$crate::F128]) -> Self {
                let mut it = src.iter();
                Self { $($field: *it.next().expect("message: short slice")),+ }
            }
        }

        const _: () = {
            assert!(
                <$name as $crate::channel::Message>::ARITY == $name::KIND.arity(),
                "message!: field count is not the registry's arity for this tag"
            );
            assert!(
                <$name as $crate::channel::Message>::ARITY <= $crate::channel::MAX_ARITY,
                "message!: arity over MAX_ARITY"
            );
        };
    };
}

pub use crate::message;

message!(
    /// One round's compressed coefficient pair `(c0, c2)` of a degree-2
    /// sum-recovery round (`c1` recovered from the running claim,
    /// [`crate::round::sum_round`]): the shared round kind of the core
    /// sumcheck engine's streams, the PCS lincheck's rounds and the
    /// lookup-encode family's tails.
    RoundPair, Tag::RoundPair, { c0, c2 }
);

/// The sumcheck engine's shape: one phase of round pairs, `var` = `ν`
/// (`morps_sumcheck::sumcheck`).
pub const SUM_SHAPE: Shape = Shape::new(&[(RoundPair::KIND, Count::Var)]);

message!(
    /// A protocol's claimed sum, declared at the head of its shape: one shared
    /// kind for that boundary. A witness-dependent incoming claim is a wire
    /// message, never a public absorb: read once inside the protocol's walk and
    /// surfaced to the caller as a `Val` for exactly one discharger. Public
    /// claims stay parameters.
    ClaimedSum, Tag::ClaimedSum, { sum }
);

message!(
    /// One entry of a level's commitment cap (`docs/transcript.md`
    /// §2.1): the cap is the Merkle tree's level at the cap depth, one digest
    /// per entry, sent in order as the level's first messages, in the clear
    /// (a digest hides nothing), before the first challenge. Each entry is its 32-byte digest as
    /// two little-endian 16-byte halves
    /// ([`crate::channel::bytes_as_elements`]). Arity 2: four messages fill
    /// a block (`docs/hash-function.md` §4, rule 2), and a cap of one or two
    /// entries needs no zero fill.
    Cap, Tag::Cap, { lo, hi }
);

impl Cap {
    /// The message carrying the cap entry `digest`.
    pub fn of(digest: &[u8; 32]) -> Self {
        let e = crate::channel::bytes_as_elements(digest);
        Self::new([e[0], e[1]])
    }

    /// The digest an entry's two elements carry ([`Self::of`]'s inverse).
    pub fn digest(elems: &[crate::F128; 2]) -> [u8; 32] {
        let mut d = [0u8; 32];
        for (half, x) in d.as_chunks_mut::<16>().0.iter_mut().zip_eq(elems) {
            half.copy_from_slice(&x.to_le_bytes());
        }
        d
    }
}

/// A finished proof being replayed: the verifier pulls messages back out
/// in the same order.
pub trait Replay {
    /// Read the next message of kind `tag` into `out[..arity]`, returning
    /// `false` if that slot is exhausted.
    fn get(&mut self, tag: u8, out: &mut [F128]) -> bool;
    /// True when every slot has been fully consumed.
    fn is_eof(&self) -> bool;
}

// ------------------------------------------------------------ shape

/// How many messages a phase holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Count {
    /// A count fixed by the protocol.
    Fixed(usize),
    /// The protocol's one variable count, supplied per instance (for the
    /// Keccak layers, `nu`).
    Var,
}

/// A protocol's message sequence: phases in order, each a run of one kind,
/// as `(tag, count)`. The same table drives phase checking on both sides
/// and sizes the proof. A phase's wire width is its tag's [`Tag::arity`]
/// (debug-asserted against each message's [`Message::ARITY`]);
/// [`Shape::elements`] is what a padded prover sizes its pad commitment
/// from before the protocol runs.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    /// The phases in wire order: `(tag, count)` each.
    pub phases: &'static [(Tag, Count)],
}

impl Shape {
    /// A shape from its phase table; `const` so protocols declare theirs
    /// as constants.
    pub const fn new(phases: &'static [(Tag, Count)]) -> Self {
        Self { phases }
    }

    fn count(c: Count, var: usize) -> usize {
        match c {
            Count::Fixed(n) => n,
            Count::Var => var,
        }
    }

    /// Total message count for a given variable count.
    pub fn len(&self, var: usize) -> usize {
        self.phases.iter().map(|&(_, c)| Self::count(c, var)).sum()
    }

    /// Total field elements sent: the pad slots a padded run claims.
    pub fn elements(&self, var: usize) -> usize {
        self.phases.iter().map(|&(t, c)| Self::count(c, var) * t.arity()).sum()
    }

    /// A shape with no phases at all.
    pub fn is_empty(&self) -> bool {
        self.phases.is_empty()
    }
}

/// Position within a [`Shape`]: which phase, and how far into it.
#[derive(Clone, Debug)]
pub struct PhaseCursor {
    shape: Shape,
    var: usize,
    idx: usize,
    seen: usize,
}

impl PhaseCursor {
    /// At the start of `shape`, with `var` the instance's value for the
    /// [`Count::Var`] phases. Leading zero-count phases are skipped.
    pub fn new(shape: Shape, var: usize) -> Self {
        let mut c = Self { shape, var, idx: 0, seen: 0 };
        c.skip_empty();
        c
    }

    fn target(&self) -> usize {
        Shape::count(self.shape.phases[self.idx].1, self.var)
    }

    /// Advance past phases whose count is zero (`Var` with `var == 0`).
    fn skip_empty(&mut self) {
        while self.idx < self.shape.phases.len() && self.target() == 0 {
            self.idx += 1;
        }
    }

    /// The kind expected next, or `None` if the protocol is complete.
    pub fn expected(&self) -> Option<u8> {
        self.shape.phases.get(self.idx).map(|&(t, _)| t as u8)
    }

    /// Record one message of kind `tag`.
    ///
    /// # Panics
    ///
    /// On a kind mismatch: both sides drive the cursor from the same shape, so
    /// it is a protocol bug no proof can provoke.
    pub fn advance(&mut self, tag: u8, arity: usize) {
        match self.expected() {
            None => panic!("channel: message {tag:#04x} after the protocol ended"),
            Some(want) if want != tag => panic!("channel: phase {} expects {want:#04x}, got {tag:#04x}", self.idx),
            Some(_) => {}
        }
        debug_assert_eq!(self.shape.phases.get(self.idx).map(|&(t, _)| t.arity()), Some(arity), "channel: shape declares a different width for {tag:#04x}");
        self.seen += 1;
        if self.seen == self.target() {
            self.idx += 1;
            self.seen = 0;
            self.skip_empty();
        }
    }

    /// Every phase consumed.
    pub fn is_complete(&self) -> bool {
        self.idx >= self.shape.phases.len()
    }
}

// --------------------------------------------------------- the sink

/// What a prover needs from the world: send a message, draw a challenge.
/// The prover's values are honest `F128` whether or not the proof is
/// zero-knowledge, so unlike [`crate::sym::Source`] this carries no value
/// domain: [`Plain`](crate::sym::Plain)'s writer sends `v`,
/// [`Padding`](crate::sym::Padding)'s sends `v + m`, and the prover body
/// cannot tell.
pub trait Sink {
    /// Send one message of kind `M`; returns it as sent (`v + m` on a
    /// padding sink), for a prover that must state what the stream carries.
    fn message<M: Message>(&mut self, m: M) -> M;
    /// Send one message of kind `M` without a pad (the mirror of
    /// [`crate::sym::Source::clear_message`]).
    fn clear_message<M: Message>(&mut self, m: M) -> M {
        self.message(m)
    }
    /// Draw the next challenge.
    fn challenge(&mut self) -> F128;
    /// Draw `n` challenges, in order.
    fn challenges(&mut self, n: usize) -> Vec<F128> {
        (0..n).map(|_| self.challenge()).collect()
    }

    /// Walk a run of eq-factored rounds (the mirror of
    /// [`crate::sym::Source::eq_rounds`]): per entry of `taus`,
    /// `round(i, prev, sigma)` folds by the previous round's challenge (`None`
    /// at round 0), sees the round's incoming claim, and returns round `i`'s
    /// message and, when the prover has it, the dropped coefficient `q₀`,
    /// debug-asserted against the verifier's recovery. The claim advances by
    /// [`crate::round::eq_round`]. Returns the challenges in binding order
    /// ([`Bound`]) and the claim they leave; the caller folds the last
    /// challenge. `label` prefixes the assertion's message (e.g.
    /// `steering: eq round 3: the wire's recovery disagrees`).
    fn eq_rounds<M: Message>(
        &mut self,
        label: &'static str,
        taus: &[F128],
        sigma: F128,
        mut round: impl FnMut(usize, Option<F128>, F128) -> (M, Option<F128>),
    ) -> (Bound<F128>, F128) {
        walk_rounds(
            self,
            label,
            Update::Eq(taus),
            sigma,
            &mut round,
            |r, i, p, s| r(i, p, s),
            |k, _, m, _| {
                k.message(m);
                k.challenge()
            },
        )
    }

    /// Walk a run of eq-factored rounds of a long tail (the mirror of
    /// [`crate::sym::Source::eq_rounds_wide`]): as [`Self::eq_rounds`], but
    /// `round` returns the tail `q₁ … q_degree` itself, sent as
    /// `⌈degree / M::ARITY⌉` messages of kind `M`, zero past the degree, and
    /// the claim advances by [`crate::round::eq_round_wide`].
    fn eq_rounds_wide<M: Message>(
        &mut self,
        label: &'static str,
        taus: &[F128],
        sigma: F128,
        degree: usize,
        mut round: impl FnMut(usize, Option<F128>, F128) -> (Vec<F128>, Option<F128>),
    ) -> (Bound<F128>, F128) {
        let mut sigma = sigma;
        let mut rs = Bound::with_capacity(taus.len());
        for (i, tau) in taus.iter().enumerate() {
            let (mut tail, dropped) = round(i, rs.last().copied(), sigma);
            assert_eq!(tail.len(), degree, "{label}: eq round {i}: a tail of the round's degree");
            tail.resize(degree.div_ceil(M::ARITY) * M::ARITY, F128::ZERO);
            for part in tail.chunks(M::ARITY) {
                self.message(M::decode(part));
            }
            let r = self.challenge();
            let (q0, next) = crate::round::eq_round_wide(tau, &sigma, &tail[..degree], &r);
            if let Some(d) = dropped {
                crate::honest_assert_eq!(q0, d, "{label}: eq round {i}: the wire's recovery disagrees");
            }
            sigma = next;
            rs.push(r);
        }
        (rs, sigma)
    }

    /// Walk a run of sum rounds (the mirror of
    /// [`crate::sym::Source::sum_rounds`]), as [`Self::eq_rounds`], the claim
    /// advancing by [`crate::round::sum_round`] and the optional dropped value
    /// being `c₁`.
    fn sum_rounds<M: Message>(
        &mut self,
        label: &'static str,
        n: usize,
        sigma: F128,
        mut round: impl FnMut(usize, Option<F128>, F128) -> (M, Option<F128>),
    ) -> (Bound<F128>, F128) {
        walk_rounds(
            self,
            label,
            Update::Sum(n),
            sigma,
            &mut round,
            |r, i, p, s| r(i, p, s),
            |k, _, m, _| {
                k.message(m);
                k.challenge()
            },
        )
    }
    /// [`Self::sum_rounds`] sent through [`Self::clear_message`] (an
    /// opening's rounds; mirror [`crate::sym::Source::clear_sum_rounds`]).
    fn clear_sum_rounds<M: Message>(
        &mut self,
        label: &'static str,
        n: usize,
        sigma: F128,
        mut round: impl FnMut(usize, Option<F128>, F128) -> (M, Option<F128>),
    ) -> (Bound<F128>, F128) {
        walk_rounds(
            self,
            label,
            Update::Sum(n),
            sigma,
            &mut round,
            |r, i, p, s| r(i, p, s),
            |k, _, m, _| {
                k.clear_message(m);
                k.challenge()
            },
        )
    }
}

/// The loop under [`Sink::eq_rounds`], [`Sink::sum_rounds`],
/// [`Sink::clear_sum_rounds`] and [`Prover::phased_sum_rounds`]: per round,
/// the message `round` makes from `state`, sent by `send`, which returns the
/// round's challenge, and the claim advanced by `update`, its recovered
/// coefficient debug-asserted against the prover's
/// ([`crate::honest_assert_eq!`]: a false `sigma` moves it).
fn walk_rounds<K: ?Sized, M: Message, T: ?Sized>(
    k: &mut K,
    label: &'static str,
    update: Update<'_, F128>,
    sigma: F128,
    state: &mut T,
    mut round: impl FnMut(&mut T, usize, Option<F128>, F128) -> (M, Option<F128>),
    mut send: impl FnMut(&mut K, &mut T, M, usize) -> F128,
) -> (Bound<F128>, F128) {
    let n = update.rounds();
    let mut sigma = sigma;
    let mut rs = Bound::with_capacity(n);
    for i in 0..n {
        let (m, dropped) = round(state, i, rs.last().copied(), sigma);
        let mut wire = [F128::ZERO; MAX_ARITY];
        m.encode(&mut wire);
        let r = send(k, state, m, i);
        let (c, next) = update.step(i, &sigma, &wire[..M::ARITY], &r);
        if let Some(d) = dropped {
            crate::honest_assert_eq!(c, d, "{label}: {} round {i}: the wire's recovery disagrees", update.name());
        }
        sigma = next;
        rs.push(r);
    }
    (rs, sigma)
}

/// A helper taking `&mut K` accepts a `&mut &mut K`.
impl<T: Sink + ?Sized> Sink for &mut T {
    fn message<M: Message>(&mut self, m: M) -> M {
        (**self).message(m)
    }
    fn clear_message<M: Message>(&mut self, m: M) -> M {
        (**self).clear_message(m)
    }
    fn challenge(&mut self) -> F128 {
        (**self).challenge()
    }
    fn challenges(&mut self, n: usize) -> Vec<F128> {
        (**self).challenges(n)
    }
}

/// The phase reader, `pub(crate)` (constructor included): what `Native`,
/// `Padded` and `Trace` open inside their sources, reached by callers only
/// as [`Phase`], so no crate outside core builds one over a bare transcript
/// (`docs/transcript.md` §4). [`ProverPhase`] is the prover's
/// writer.
///
/// Pulls each message from the handle's stream ([`Verifier`] owns the
/// [`ProofReader`]) and absorbs it: `16·arity` bytes per message its shape
/// names. The stream runs on past the phase; that nothing is left unread is
/// checked once, at [`Verifier::finish`].
pub(crate) struct PhaseReader<'a, 'r> {
    sponge: &'a mut Transcript,
    reader: &'a mut ProofReader<'r>,
    cursor: PhaseCursor,
}

impl<'a, 'r> PhaseReader<'a, 'r> {
    /// Open a reader over `sponge` reading from `reader`, walking `shape`
    /// with `var` for its [`Count::Var`] phases (the prover's `var`).
    pub(crate) fn new(sponge: &'a mut Transcript, reader: &'a mut ProofReader<'r>, shape: Shape, var: usize) -> Self {
        Self { sponge, reader, cursor: PhaseCursor::new(shape, var) }
    }

    /// Receive one message as raw field elements: read it from the stream,
    /// then absorb it. Undecoded, because a verifier over a value domain
    /// ([`crate::sym`]) lifts the elements itself; the tag and arity come from
    /// `M`. Errors only on a stream too short; a wrong kind panics via the
    /// cursor.
    pub(crate) fn elements<M: Message>(&mut self) -> Result<[F128; MAX_ARITY], StreamError> {
        debug_assert!(M::ARITY <= MAX_ARITY, "arity over MAX_ARITY");
        self.cursor.advance(M::TAG, M::ARITY);
        let buf = self.reader.next(M::ARITY).ok_or(StreamError::Exhausted { tag: M::TAG })?;
        self.sponge.absorb_tagged(M::TAG, &buf[..M::ARITY]);
        Ok(buf)
    }

    /// Draw the next challenge.
    pub(crate) fn challenge(&mut self) -> F128 {
        self.sponge.challenge()
    }

    /// Check the shape was walked to the end (the stream's end is
    /// [`Verifier::finish`]'s).
    pub(crate) fn finalize(self) -> Result<(), StreamError> {
        if !self.cursor.is_complete() {
            return Err(StreamError::Incomplete { expected: self.cursor.expected().unwrap_or(0) });
        }
        Ok(())
    }
}

// ------------------------------------------------------------ verifier

/// The verifier's handle: the Fiat-Shamir state, the meaning and the
/// proof's reader, owned together.
///
/// The domain is the mode (`Native` decides, `Padded` collects rows,
/// `Trace` records a tape), named once where the handle is built; every
/// protocol function takes `&mut Verifier<D>` and cannot tell which it has.
/// The handle offers `docs/transcript.md` §4's vocabulary: the
/// domain's hooks between phases ([`Self::challenge`], [`Self::leaf`]) and a phase over the proof's stream ([`Self::phase`],
/// [`Self::run_phase`]); the domain's state through [`Self::domain`] /
/// [`Self::domain_mut`].
///
/// It owns the transcript (`docs/transcript.md` §4): no lifetime on verifier
/// signatures, and a lockstep mirror is a clone ([`Self::over`]). The bare
/// sponge is reached only by consuming the handle ([`Self::into_parts`]).
///
/// It owns the proof's reader (`docs/proof-format.md` §5.2), from which
/// every phase pulls its messages in schedule order (a shaping walk reads
/// [`ProofReader::zeros`]). A phase checks its own shape when it closes;
/// the stream's end is checked once ([`Self::finish`]).
///
/// It owns the proof's **advice** too ([`Self::with_advice`]): data the
/// proof carries and the transcript never absorbs, which its query sets
/// open ([`Self::query_set`]); none unless supplied.
pub struct Verifier<'r, D: Domain> {
    tr: Transcript,
    dom: D,
    reader: ProofReader<'r>,
    advice: crate::query::Advice<'r>,
}

/// Byte-shaped statement data as field elements: little-endian 16-byte
/// chunks, the last zero-padded (a 32-byte digest is two elements).
pub fn bytes_as_elements(bytes: &[u8]) -> Vec<F128> {
    bytes
        .chunks(16)
        .map(|c| {
            let mut w = [0u8; 16];
            w[..c.len()].copy_from_slice(c);
            F128::from_le_bytes(w)
        })
        .collect()
}

/// The verifier key's elements: two, one a 16-byte slot, as the key is
/// absorbed ([`Transcript::keyed`]) (`docs/recursion.md` §7.1).
pub const KEY_ELEMS: usize = 2;

/// The key's two elements, little-endian, slot by slot:
/// [`bytes_as_elements`] of the key.
pub fn key_elements(key: &[u8; 32]) -> [F128; KEY_ELEMS] {
    let e = bytes_as_elements(key);
    [e[0], e[1]]
}

/// The public state's elements: two, one a 16-byte slot, as the state is
/// absorbed after the key (`docs/business-logic.md` §2.1).
pub const STATE_ELEMS: usize = 2;

/// The state's two elements, little-endian, slot by slot:
/// [`bytes_as_elements`] of the state.
pub fn state_elements(state: &[u8; 32]) -> [F128; STATE_ELEMS] {
    let e = bytes_as_elements(state);
    [e[0], e[1]]
}

/// The network parameters' elements, one a 16-byte slot, little-endian:
/// [`bytes_as_elements`] of their bytes (`docs/network-parameters.md` §2.1).
pub fn params_elements(params: &[u8]) -> Vec<F128> {
    bytes_as_elements(params)
}

/// A recursive proof's public elements at `n_params` parameter elements:
/// the key's two, the parameters', then its state's
/// (`docs/recursion.md` §7.1, `docs/network-parameters.md` §2.2), the
/// inputs its walk reads in order and the elements of its [`public_item`].
pub const fn public_elems(n_params: usize) -> usize {
    KEY_ELEMS + n_params + STATE_ELEMS
}

/// The parameter elements a walk of `inputs` tape inputs reads: those past
/// the key's and the state's, none for fewer (`docs/network-parameters.md`
/// §2.1). The family's count, a shape constant, read off any of its tapes.
pub const fn n_params(inputs: u32) -> usize {
    (inputs as usize).saturating_sub(public_elems(0))
}

/// **A public item's elements, held inline**: the key's, the parameters'
/// and the state's, at most [`public_elems`] of
/// [`crate::transcript::MAX_PARAMS`], so a prover's copy of its public
/// input takes no heap. Read as a slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PublicElems {
    elems: [F128; public_elems(crate::transcript::MAX_PARAMS)],
    len: usize,
}

impl PublicElems {
    /// The elements of `key`, `params` (sixteen bytes an element,
    /// little-endian as [`bytes_as_elements`]) and `state`.
    ///
    /// # Panics
    ///
    /// Past [`crate::transcript::MAX_PARAMS`] parameter elements, which no
    /// transcript holds.
    pub fn new(key: &[u8; 32], params: &[u8], state: &[u8; 32]) -> Self {
        let mut out = Self { elems: [F128::ZERO; public_elems(crate::transcript::MAX_PARAMS)], len: 0 };
        for c in key.chunks(16).chain(params.chunks(16)).chain(state.chunks(16)) {
            let mut w = [0u8; 16];
            w[..c.len()].copy_from_slice(c);
            out.elems[out.len] = F128::from_le_bytes(w);
            out.len += 1;
        }
        out
    }
}

impl std::ops::Deref for PublicElems {
    type Target = [F128];
    fn deref(&self) -> &[F128] {
        &self.elems[..self.len]
    }
}

/// **The public item a shape is recorded under**: `key`, `n_params` zero
/// parameter elements and the null state. The placement fills the item's
/// slots by its length, so no shape sees the values
/// (`docs/recursion.md` §7.4).
pub fn placeholder(key: &[u8; 32], n_params: usize) -> Vec<u8> {
    public_item(key, &vec![0; 16 * n_params], &NULL_STATE)
}

/// The state of a proof with no application, and of a dummy child
/// (`docs/recursion.md` §8): no hash output is zero.
pub const NULL_STATE: [u8; 32] = [0; 32];

/// The public item a recursive level's transcript absorbs: the key's 32
/// bytes, the network parameters' sixteen an element, then its 32-byte
/// state ([`crate::transcript::Transcript::keyed`],
/// `docs/network-parameters.md` §2.2).
pub fn public_item(key: &[u8; 32], params: &[u8], state: &[u8; 32]) -> Vec<u8> {
    [key.as_slice(), params, state].concat()
}

impl<'r, D: Domain> Verifier<'r, D> {
    /// A fresh transcript under `label` ([`Transcript::new`]), in `dom`,
    /// reading the proof's stream from `reader`.
    pub fn new(label: &[u8], dom: D, reader: ProofReader<'r>) -> Self {
        Self { tr: Transcript::new(label), dom, reader, advice: crate::query::Advice::none() }
    }

    /// A fresh transcript opened with `keyed`'s label and public item (the
    /// verifier key, or a recursive proof's key and state, [`public_item`];
    /// [`Transcript::keyed`]), in `dom`. A recording run passes a placeholder
    /// key: the key is never an event, so the tape does not depend on it.
    pub fn keyed(keyed: Keyed<'_>, dom: D, reader: ProofReader<'r>) -> Self {
        Self { tr: Transcript::keyed(keyed), dom, reader, advice: crate::query::Advice::none() }
    }

    /// Over a transcript the caller already advanced (the level prover's
    /// mirror: `Verifier::over(snapshot, M::domain(), reader)` over its log).
    pub fn over(tr: Transcript, dom: D, reader: ProofReader<'r>) -> Self {
        Self { tr, dom, reader, advice: crate::query::Advice::none() }
    }

    /// The same handle reading its query sets' advice from `advice`.
    pub fn with_advice(mut self, advice: crate::query::Advice<'r>) -> Self {
        self.set_advice(advice);
        self
    }

    /// Read query-set advice from `advice` from here on: a caller that holds
    /// the handle by reference hands it the proof's advice before a set
    /// opens it.
    pub fn set_advice(&mut self, advice: crate::query::Advice<'r>) {
        self.advice = advice;
    }

    /// The domain (the rows, the tape), the transcript dropped.
    #[cfg(any(test, feature = "testing"))]
    pub fn into_domain(self) -> D {
        self.dom
    }

    /// Both parts; the reader is dropped.
    pub fn into_parts(self) -> (Transcript, D) {
        (self.tr, self.dom)
    }

    /// Elements the walk has read so far ([`ProofReader::served`]).
    pub fn served(&self) -> usize {
        self.reader.served()
    }

    /// Stream bytes not yet read ([`ProofReader::remaining`]).
    pub fn remaining(&self) -> usize {
        self.reader.remaining()
    }

    /// The end of the proof's stream (`docs/proof-format.md` §5.2): every byte
    /// was read, else [`StreamError::Trailing`]. Called after the last read
    /// (the opening's nonce).
    pub fn finish(&self) -> Result<(), VerifyError> {
        if self.reader.remaining() != 0 || !self.advice.done() {
            return Err(StreamError::Trailing.into());
        }
        Ok(())
    }

    /// The domain, for what only it can answer (slots spent, rows).
    pub fn domain(&self) -> &D {
        &self.dom
    }

    /// The domain, mutably: its z cells, inputs and outputs, what a mode
    /// drains after the walk.
    pub fn domain_mut(&mut self) -> &mut D {
        &mut self.dom
    }

    /// A driver-level challenge, in the domain ([`Domain::challenge`]).
    pub fn challenge(&mut self) -> D::Val {
        Wrap::wrap(self.dom.challenge(&mut self.tr))
    }

    /// The verifier key as this run's public input: the key the constructor
    /// absorbed ([`Transcript::key`]) as its two slot elements, each a domain
    /// input ([`Domain::input`]), so a recording run names them tape inputs `0`
    /// and `1` (`docs/recursion.md` §7.1). Read once a walk.
    pub fn key(&mut self) -> [D::Val; KEY_ELEMS] {
        let [a, b] = key_elements(self.tr.key());
        [Wrap::wrap(self.dom.input(a)), Wrap::wrap(self.dom.input(b))]
    }

    /// The network parameters as this run's public input after the key
    /// (`docs/network-parameters.md` §2.2): the constructor's
    /// ([`Transcript::params`]) as `n` slot elements, domain inputs (tape
    /// inputs `2 … 1 + n`), zero when it absorbed none, as [`Self::key`]
    /// and [`Self::state`] are. Read once a walk, between the two.
    ///
    /// # Errors
    ///
    /// A transcript keyed with another count of parameters than `n`.
    pub fn params(&mut self, n: usize) -> Result<Vec<D::Val>, VerifyError> {
        let absorbed = params_elements(self.tr.params());
        if !absorbed.is_empty() && absorbed.len() != n {
            return Err(format!("the public item holds {} parameter elements, the walk reads {n}", absorbed.len()).into());
        }
        Ok((0..n).map(|i| Wrap::wrap(self.dom.input(absorbed.get(i).copied().unwrap_or(F128::ZERO)))).collect())
    }

    /// The state as this run's public input after the key and the
    /// parameters (`docs/recursion.md` §7.1): the constructor's state
    /// ([`Transcript::state`]) as its two slot elements, domain inputs (tape
    /// inputs `2 + n_π` and `3 + n_π`). Read once a walk.
    pub fn state(&mut self) -> [D::Val; STATE_ELEMS] {
        let [a, b] = state_elements(self.tr.state());
        [Wrap::wrap(self.dom.input(a)), Wrap::wrap(self.dom.input(b))]
    }

    /// `n` driver-level challenges, in order.
    pub fn challenges(&mut self, n: usize) -> Vec<D::Val> {
        (0..n).map(|_| self.challenge()).collect()
    }

    /// Lift a value into the domain as a public constant ([`Domain::lift`]).
    /// Test-only (`docs/transcript.md` §4.1).
    #[cfg(any(test, feature = "testing"))]
    pub fn lift(&self, v: F128) -> D::Val {
        self.dom.lift(v)
    }

    /// A driver-level leaf, between phases ([`Domain::leaf`]).
    pub fn leaf(&mut self, f: &dyn Leaf, inputs: &[D::Val]) -> Result<Vec<D::Val>, VerifyError> {
        let raw: Vec<_> = inputs.iter().map(|x| x.raw().clone()).collect();
        Ok(self.dom.leaf(f, &raw)?.into_iter().map(Wrap::wrap).collect())
    }

    /// A driver-level formula, between phases ([`Domain::formula`]).
    pub fn formula<F: crate::sym::Formula>(&mut self, f: &F, inputs: &[D::Val]) -> Result<Vec<D::Val>, VerifyError> {
        let raw: Vec<_> = inputs.iter().map(|x| x.raw().clone()).collect();
        Ok(self.dom.formula(f, &raw)?.into_iter().map(Wrap::wrap).collect())
    }

    /// A shape or program constant, lifted into the domain ([`Constants`]):
    /// the key binds it, through the artifact, before any challenge
    /// (`docs/transcript.md` §4.1). Never a value from outside the program.
    pub fn constant(&self, c: F128) -> D::Val {
        self.constants().constant(c)
    }

    /// The domain's [`Constants`], for a helper that lifts program constants.
    pub fn constants(&self) -> Constants<D::Val> {
        Constants::fixed()
    }

    /// The `k`-th committed cell of the z region ([`crate::sym::Slot::Z`]) as
    /// a value, under the cap [`crate::cs::read_commitment`] returned, the
    /// one door to the committed cells: an incoming claim to a verifier that
    /// never sees it.
    ///
    /// # Errors
    ///
    /// A domain with no committed cells ([`Domain::z_cell`]).
    pub fn z_cell<T>(&mut self, _cap: &Fixed<Vec<T>>, k: u32) -> Result<D::Val, VerifyError> {
        Ok(Wrap::wrap(self.dom.z_cell(k)?))
    }

    /// Open one phase over the proof's stream: the domain's source over the
    /// handle's reader, walking `shape` with `var` for its [`Count::Var`]
    /// phases. The view borrows the transcript, domain and reader, so no
    /// handle method is callable until [`Phase::close`].
    pub fn phase<'a>(&'a mut self, shape: Shape, var: usize) -> Phase<'a, 'r, D> {
        let Self { tr, dom, reader, .. } = self;
        Phase { src: dom.open(tr, reader, shape, var), dom }
    }

    /// Run one phase: open it, hand the view to `body`, close it. A body error
    /// returns without closing.
    pub fn run_phase<'a, T>(
        &'a mut self,
        shape: Shape,
        var: usize,
        body: impl FnOnce(&mut Phase<'a, 'r, D>) -> Result<T, VerifyError>,
    ) -> Result<T, VerifyError> {
        let mut ph = self.phase(shape, var);
        let out = body(&mut ph)?;
        ph.close()?;
        Ok(out)
    }

    /// [`Prover::phased_sum_rounds`]' mirror: per round, the message read
    /// as one phase of `shape` at `count`, then `draw(self, i)` (the riders'
    /// scalars, `morps_sumcheck::fold::ride_check`) for the round's challenge, then
    /// the claim advanced by [`crate::round::sum_round`]. `label` is carried
    /// for symmetry, as [`Source::sum_rounds`]'.
    pub fn phased_sum_rounds<M: Message>(
        &mut self,
        _label: &'static str,
        (shape, count): (Shape, usize),
        n: usize,
        sigma: D::Val,
        mut draw: impl FnMut(&mut Self, usize) -> Result<D::Val, VerifyError>,
    ) -> Result<(Bound<D::Val>, D::Val), VerifyError> {
        crate::sym::read_rounds::<_, M, _, _>(self, Update::Sum(n), sigma, |v, i| {
            let wire = v.run_phase(shape, count, |src| Ok(src.message::<M>()?))?;
            Ok((wire, draw(v, i)?))
        })
    }

    /// **One query set** ([`crate::query::Opening`], `docs/query-sets.md`
    /// §3.2): checked at a deciding domain over the proof's advice
    /// ([`Self::with_advice`]), recorded at a recording one.
    ///
    /// # Errors
    ///
    /// The check's refusal ([`crate::query::check`]); at a recording domain,
    /// values that are not the atoms a set reads.
    pub fn query_set(&mut self, set: crate::query::Opening<'_, D::Val>) -> Result<(), VerifyError> {
        let set = set.values(|x| Ok::<_, std::convert::Infallible>(x.into_raw())).unwrap_or_else(|e| match e {});
        self.dom.query_set(set, &mut self.advice)
    }
}

impl Verifier<'_, crate::trace::Trace> {
    /// **An atom the recording already holds** ([`crate::trace::Trace::atom`]),
    /// fixed as it was when this handle read, squeezed or computed it
    /// (`docs/transcript.md` §4.1, items 1, 2, 3 and 5): what a compiled
    /// tape's `p` program is evaluated over once the IOP is recorded
    /// (`docs/zk-pads.md` §4.3, §10). `None` for one not recorded yet.
    pub fn recorded(&self, a: crate::trace::Recorded) -> Option<Fixed<crate::trace::Traced>> {
        self.dom.atom(a).map(Fixed::new)
    }
}

impl<C: crate::sym::Ring, R: crate::sym::PadScale> Verifier<'_, crate::sym::Padded<C, R>> {
    /// **An atom this run holds**, fixed as it was when this handle read,
    /// squeezed or computed it, as a constant form: the padded run's
    /// counterpart of a recording's `recorded`, for the compiled verifier's `p` program over its own IOP's atoms
    /// (`docs/zk-pads.md` §7.2). `None` for one the run has not made.
    pub fn recorded(&self, a: crate::trace::Recorded) -> Option<Fixed<crate::sym::Affine<C>>> {
        self.dom.atom(a).map(Fixed::new)
    }
}

/// One open phase of a [`Verifier`]: the domain's source over the handle's
/// reader, and the domain it is handed back to. Implements [`Source`] by
/// forwarding. `#[must_use]`: an unclosed phase never had its shape
/// checked.
#[must_use = "a phase must be closed for its shape to be checked"]
pub struct Phase<'a, 'r: 'a, D: Domain> {
    src: D::Src<'a, 'r>,
    dom: &'a mut D,
}

impl<D: Domain> Phase<'_, '_, D> {
    /// End the phase: the domain checks the walk (kind, order and count) and
    /// takes back what it accumulated.
    pub fn close(self) -> Result<(), VerifyError> {
        self.dom.close(self.src)
    }
}

impl<D: Domain> crate::sym::seal::Sealed for Phase<'_, '_, D> {}

/// The domain's source, its values wrapped: the one [`Source`].
impl<D: Domain> Source for Phase<'_, '_, D> {
    type Val = D::Val;

    fn message<M: Message>(&mut self) -> Result<[D::Val; MAX_ARITY], StreamError> {
        Ok(self.src.message::<M>()?.map(Wrap::wrap))
    }
    fn clear_message<M: Message>(&mut self) -> Result<[D::Val; MAX_ARITY], StreamError> {
        Ok(self.src.clear_message::<M>()?.map(Wrap::wrap))
    }
    fn padded_message<M: Message>(&mut self) -> Result<PaddedMessage<D::Val>, StreamError> {
        Ok(self.src.padded_message::<M>()?.map(Wrap::wrap))
    }
    fn challenge(&mut self) -> D::Val {
        Wrap::wrap(self.src.challenge())
    }
    fn emit(&mut self, p: D::Val) {
        self.src.emit(p.into_raw())
    }
    fn leaf(&mut self, f: &dyn Leaf, inputs: &[D::Val]) -> Result<Vec<D::Val>, VerifyError> {
        let raw: Vec<_> = inputs.iter().map(|x| x.raw().clone()).collect();
        Ok(self.src.leaf(f, &raw)?.into_iter().map(Wrap::wrap).collect())
    }
    fn formula<F: crate::sym::Formula>(&mut self, f: &F, inputs: &[D::Val]) -> Result<Vec<D::Val>, VerifyError> {
        let raw: Vec<_> = inputs.iter().map(|x| x.raw().clone()).collect();
        Ok(self.src.formula(f, &raw)?.into_iter().map(Wrap::wrap).collect())
    }
}

// ------------------------------------------------------------ prover

/// The prover's handle: the Fiat-Shamir state, the strategy and the byte
/// log, owned together.
///
/// The strategy is the mode ([`Sinks`]: `Plain` sends what the prover
/// computed, `Padding` sends `v + m`), named once; every prover takes
/// `&mut Prover<S>` and cannot tell which it has. The handle offers the
/// prover's half of `docs/transcript.md` §4: the driver squeezes
/// ([`Self::challenge`]) and a phase onto its log ([`Self::phase`],
/// [`Self::run_phase`]). It owns the transcript (`docs/transcript.md` §4):
/// the level's lockstep mirror is a verifier over a clone
/// ([`Self::snapshot`]) reading
/// [`Self::log`], a mode change mid-run is [`Self::with_sinks`], and the
/// bare sponge is reached only by [`Self::into_parts`].
///
/// **The byte log** (`docs/proof-format.md` §5.4): every message a phase
/// sends is appended as it is absorbed, its outgoing elements (after the
/// strategy's transform) sixteen bytes apiece in send order
/// ([`crate::wire`]), no tag, no length. The log since the constructor is
/// the proof's stream. Beside it, every challenge drawn, in draw
/// order ([`Self::drawn`]): with the log, the run's transcript atoms, which
/// a level's prover reads its own public values from (`docs/zk-pads.md`
/// §7.1).
pub struct Prover<S: Sinks> {
    tr: Transcript,
    sinks: S,
    log: Vec<u8>,
    drawn: Vec<F128>,
}

impl<S: Sinks> Prover<S> {
    /// A fresh transcript under `label` ([`Transcript::new`]), sending
    /// through `sinks`.
    pub fn new(label: &[u8], sinks: S) -> Self {
        Self::over(Transcript::new(label), sinks)
    }

    /// A fresh transcript opened with `keyed`'s label and public item
    /// ([`Transcript::keyed`]): the prover's side of [`Verifier::keyed`].
    pub fn keyed(keyed: Keyed<'_>, sinks: S) -> Self {
        Self::over(Transcript::keyed(keyed), sinks)
    }

    /// Over a transcript the caller already advanced; the log starts empty.
    pub fn over(tr: Transcript, sinks: S) -> Self {
        Self { tr, sinks, log: Vec::new(), drawn: Vec::new() }
    }

    /// The byte log: every message sent since the constructor as the stream
    /// carries it (`docs/proof-format.md` §3.2, §5.4), each element after the
    /// strategy's transform, in send order, sixteen little-endian bytes apiece.
    pub fn log(&self) -> &[u8] {
        &self.log
    }

    /// Every challenge drawn since the constructor, in draw order.
    pub fn drawn(&self) -> &[F128] {
        &self.drawn
    }

    /// Both parts.
    pub fn into_parts(self) -> (Transcript, S) {
        (self.tr, self.sinks)
    }

    /// The strategy (how many pads were spent).
    pub fn sinks(&self) -> &S {
        &self.sinks
    }

    /// A clone of the transcript, for a lockstep assertion or a second handle
    /// over the same prefix.
    pub fn snapshot(&self) -> Transcript {
        self.tr.clone()
    }

    /// A driver-level challenge, between phases.
    pub fn challenge(&mut self) -> F128 {
        let c = squeezed(self.tr.challenge());
        self.drawn.push(c);
        c
    }

    /// The verifier key as the proof's public input ([`Verifier::key`]'s
    /// prover side).
    pub fn key(&self) -> [F128; KEY_ELEMS] {
        key_elements(self.tr.key())
    }

    /// The network parameters as the proof's public input
    /// ([`Verifier::params`]'s prover side).
    pub fn params(&self) -> Vec<F128> {
        params_elements(self.tr.params())
    }

    /// The whole public input, the key's, the parameters' and the state's
    /// elements, inline ([`PublicElems`]).
    pub fn public(&self) -> PublicElems {
        PublicElems::new(self.tr.key(), self.tr.params(), self.tr.state())
    }

    /// The state as the proof's public input ([`Verifier::state`]'s prover
    /// side).
    pub fn state(&self) -> [F128; STATE_ELEMS] {
        state_elements(self.tr.state())
    }

    /// `n` driver-level challenges, in order.
    pub fn challenges(&mut self, n: usize) -> Vec<F128> {
        (0..n).map(|_| self.challenge()).collect()
    }

    /// Open one phase: a writer sending through this handle's strategy to its
    /// log, walking `shape` with `var` for its [`Count::Var`] phases. No handle
    /// method is callable until [`ProverPhase::close`]; prefer
    /// [`Self::run_phase`].
    pub fn phase<'a>(&'a mut self, shape: Shape, var: usize) -> ProverPhase<'a, S>
    where
        S: 'a,
    {
        let Self { tr, sinks, log, drawn } = self;
        ProverPhase { sponge: tr, cursor: PhaseCursor::new(shape, var), sinks, log, drawn }
    }

    /// Run one phase: open a writer, hand it to `body`, close it (panicking if
    /// the body stopped short of the shape).
    pub fn run_phase<'a, T>(&'a mut self, shape: Shape, var: usize, body: impl FnOnce(&mut ProverPhase<'a, S>) -> T) -> T
    where
        S: 'a,
    {
        let mut ph = self.phase(shape, var);
        let out = body(&mut ph);
        ph.close();
        out
    }

    /// **Sum rounds whose challenge comes after phases of their own**: per
    /// round, the message `round(state, i, prev, sigma)` makes, as
    /// [`Sink::sum_rounds`]'s, sent as one phase of `shape` at `count`, then
    /// `draw(self, state, i)`, which may run phases (the riders' scalars,
    /// `morps_sumcheck::fold::ride`) and returns the round's challenge, then the claim
    /// advanced by [`crate::round::sum_round`], a dropped `c₁` asserted as
    /// there. Returns the challenges in binding order and the claim they leave.
    #[allow(clippy::too_many_arguments, reason = "the walker's inputs: label, round tag, rounds, claim, the caller's state and its two hooks")]
    pub fn phased_sum_rounds<M: Message, T: ?Sized>(
        &mut self,
        label: &'static str,
        (shape, count): (Shape, usize),
        n: usize,
        sigma: F128,
        state: &mut T,
        round: impl FnMut(&mut T, usize, Option<F128>, F128) -> (M, Option<F128>),
        mut draw: impl FnMut(&mut Self, &mut T, usize) -> F128,
    ) -> (Bound<F128>, F128) {
        walk_rounds(self, label, Update::Sum(n), sigma, state, round, |h, t, m, i| {
            h.run_phase(shape, count, |k| k.message(m));
            draw(h, t, i)
        })
    }

    /// Run `body` on a handle over this transcript and log sending through
    /// `sinks`, then continue here.
    /// The PCS opening (`morps_pcs::Pcs::open`) sends at
    /// [`Plain`](crate::sym::Plain) whatever the caller's mode, its messages
    /// carrying no pads (`docs/transcript.md` §4). What the bracket sends is logged in order with the
    /// rest; a panic inside `body` leaves a blank transcript.
    pub fn with_sinks<S2: Sinks, T>(&mut self, sinks: S2, body: impl FnOnce(&mut Prover<S2>) -> T) -> T {
        let tr = std::mem::replace(&mut self.tr, Transcript::from_state([0; WIDTH]));
        let (log, drawn) = (std::mem::take(&mut self.log), std::mem::take(&mut self.drawn));
        let mut inner = Prover { tr, sinks, log, drawn };
        let out = body(&mut inner);
        (self.tr, self.log, self.drawn) = (inner.tr, inner.log, inner.drawn);
        out
    }
}

/// One open phase of a [`Prover`], and the prover-side writer: transcript,
/// phase cursor, strategy and byte log, as disjoint borrows of the handle.
/// It implements [`Sink`]; a strategy only transforms the elements on the
/// way out ([`Sinks::outgoing`]). `#[must_use]`: an unclosed phase never had
/// its shape checked.
#[must_use = "a phase must be closed for its shape to be checked"]
pub struct ProverPhase<'a, S: Sinks + 'a> {
    sponge: &'a mut Transcript,
    cursor: PhaseCursor,
    sinks: &'a mut S,
    log: &'a mut Vec<u8>,
    drawn: &'a mut Vec<F128>,
}

impl<S: Sinks> ProverPhase<'_, S> {
    /// End the phase.
    ///
    /// # Panics
    ///
    /// If the shape was not walked to the end (a prover bug, unlike
    /// [`Phase::close`]'s verdict on someone else's proof).
    pub fn close(self) {
        if let Some(expected) = (!self.cursor.is_complete()).then(|| self.cursor.expected()).flatten() {
            panic!("channel: prover finished early, still expecting {expected:#04x}");
        }
    }

    /// A clone of the transcript at this point of the phase: what a grind
    /// searches from ([`Transcript::grind`]) before the winner is sent.
    pub fn snapshot(&self) -> Transcript {
        self.sponge.clone()
    }

    /// What every send does once the strategy has set `vals` as sent: the
    /// tamper harness's hook, the cursor, the absorb and the proof log.
    fn emit(&mut self, tag: u8, vals: &mut [F128]) {
        #[cfg(any(test, feature = "testing"))]
        crate::testing::tamper::on_send(tag, vals);
        self.cursor.advance(tag, vals.len());
        self.sponge.absorb_tagged(tag, vals);
        log_elements(self.log, vals);
    }
}

impl<S: Sinks> Sink for ProverPhase<'_, S> {
    /// Send one message: encode it, let the strategy transform the elements,
    /// advance the cursor, absorb and log what goes on the wire (a padded
    /// element is bound padded), and return it.
    fn message<M: Message>(&mut self, m: M) -> M {
        debug_assert!(M::ARITY <= MAX_ARITY, "arity over MAX_ARITY");
        let mut buf = [F128::ZERO; MAX_ARITY];
        m.encode(&mut buf);
        let vals = &mut buf[..M::ARITY];
        self.sinks.outgoing(M::TAG, vals);
        let sent = M::decode(vals);
        self.emit(M::TAG, vals);
        sent
    }

    fn clear_message<M: Message>(&mut self, m: M) -> M {
        debug_assert!(M::ARITY <= MAX_ARITY, "arity over MAX_ARITY");
        let mut buf = [F128::ZERO; MAX_ARITY];
        m.encode(&mut buf);
        let vals = &mut buf[..M::ARITY];
        self.sinks.clear_outgoing(M::TAG, M::ARITY);
        self.emit(M::TAG, vals);
        m
    }

    fn challenge(&mut self) -> F128 {
        let c = squeezed(self.sponge.challenge());
        self.drawn.push(c);
        c
    }

    fn challenges(&mut self, n: usize) -> Vec<F128> {
        (0..n).map(|_| self.challenge()).collect()
    }
}

/// A prover squeeze, reported to the tamper harness's recorder
/// ([`crate::testing::tamper`]) where there is one.
#[inline]
fn squeezed(c: F128) -> F128 {
    #[cfg(any(test, feature = "testing"))]
    crate::testing::tamper::on_squeeze(c);
    c
}

/// Append `vals` to a byte log as the stream carries them
/// ([`F128::to_le_bytes`]).
fn log_elements(log: &mut Vec<u8>, vals: &[F128]) {
    for &v in vals {
        log.extend_from_slice(&v.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sym::{Native, Plain};
    use crate::testing::f;

    // A toy two-phase protocol on the EqTail and DenseTail bytes: `var`
    // pairs, then exactly one triple.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    struct Pair([F128; 2]);
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    struct Triple([F128; 3]);

    impl Message for Pair {
        const TAG: u8 = 0x04;
        const ARITY: usize = 2;
        fn encode(&self, out: &mut [F128; MAX_ARITY]) {
            out[..2].copy_from_slice(&self.0);
        }
        fn decode(src: &[F128]) -> Self {
            Self([src[0], src[1]])
        }
    }
    impl Message for Triple {
        const TAG: u8 = 0x05;
        const ARITY: usize = 3;
        fn encode(&self, out: &mut [F128; MAX_ARITY]) {
            out[..3].copy_from_slice(&self.0);
        }
        fn decode(src: &[F128]) -> Self {
            Self([src[0], src[1], src[2]])
        }
    }

    const TOY: Shape = Shape::new(&[(Tag::EqTail, Count::Var), (Tag::DenseTail, Count::Fixed(1))]);

    /// The prover side of the toy, through the handle: one phase over
    /// the proof, closed by `run_phase`; its byte log is the stream.
    fn run_prover(var: usize) -> (Vec<u8>, Vec<F128>) {
        let mut p = Prover::new(b"toy", Plain);
        let cs = p.run_phase(TOY, var, |ch| {
            let mut cs = Vec::new();
            for k in 0..var {
                ch.message(Pair([f(k as u128 + 1), f(k as u128 + 2)]));
                cs.push(ch.challenge());
            }
            ch.message(Triple([f(7), f(8), f(9)]));
            cs.push(ch.challenge());
            cs
        });
        (p.log().to_vec(), cs)
    }

    /// The verifier side of the toy, through the handle at `Native`:
    /// `run_phase` walks and closes, and the close is the reader's
    /// count check.
    #[test]
    fn roundtrip_matches_and_finalizes() {
        for var in [0usize, 1, 5] {
            let (log, cs_p) = run_prover(var);
            let mut v = Verifier::new(b"toy", Native, crate::wire::ProofReader::new(&log));
            let cs_v = v
                .run_phase(TOY, var, |src| {
                    let mut cs_v = Vec::new();
                    for k in 0..var {
                        let Pair(got) = Pair::decode(&src.message::<Pair>()?.map(Fixed::into_inner));
                        assert_eq!(got, [f(k as u128 + 1), f(k as u128 + 2)]);
                        cs_v.push(src.challenge());
                    }
                    let Triple(got) = Triple::decode(&src.message::<Triple>()?.map(Fixed::into_inner));
                    assert_eq!(got, [f(7), f(8), f(9)]);
                    cs_v.push(src.challenge());
                    Ok(cs_v)
                })
                .expect("walks to the end and closes");
            v.finish().expect("the stream is read to its end");
            assert_eq!(cs_p, cs_v, "challenges diverge at var={var}");
        }
    }

    /// The byte log is the stream (`docs/proof-format.md` §5.4): each
    /// message's elements in send order, sixteen bytes apiece, and a verifier
    /// reading it through [`crate::wire::ProofReader`] walks to the end on the
    /// prover's challenges.
    #[test]
    fn the_log_is_the_stream_the_verifier_reads() {
        let var = 3;
        let mut p = Prover::new(b"toy", Plain);
        let cs_p = p.run_phase(TOY, var, |ch| {
            let mut cs = Vec::new();
            for k in 0..var {
                ch.message(Pair([f(k as u128 + 1), f(k as u128 + 2)]));
                cs.push(ch.challenge());
            }
            ch.clear_message(Triple([f(7), f(8), f(9)]));
            cs.push(ch.challenge());
            cs
        });
        let want: Vec<u8> = (0..var as u128).flat_map(|k| [f(k + 1), f(k + 2)]).chain([f(7), f(8), f(9)]).flat_map(F128::to_le_bytes).collect();
        assert_eq!(p.log(), &want[..]);
        let mut v = Verifier::new(b"toy", Native, crate::wire::ProofReader::new(p.log()));
        let cs_v = v
            .run_phase(TOY, var, |src| {
                let mut cs = Vec::new();
                for _ in 0..var {
                    src.message::<Pair>()?;
                    cs.push(src.challenge());
                }
                src.message::<Triple>()?;
                cs.push(src.challenge());
                Ok(cs)
            })
            .expect("the log walks to the end");
        assert_eq!(cs_p, cs_v);

        // A bracket re-moded mid-run logs in order with the rest.
        let mut q = Prover::new(b"toy", Plain);
        q.run_phase(TOY, 0, |ch| ch.message(Triple([f(1), f(2), f(3)])));
        q.with_sinks(Plain, |inner| inner.run_phase(TOY, 0, |ch| ch.message(Triple([f(4), f(5), f(6)]))));
        let want: Vec<u8> = (1..=6).flat_map(|k| f(k).to_le_bytes()).collect();
        assert_eq!(q.log(), &want[..]);
    }

    /// A channel message is exactly `TAG || elements` in the sponge.
    #[test]
    fn channel_frames_messages_as_tag_then_elements() {
        let (_, cs_channel) = run_prover(4);
        let mut t = Transcript::new(b"toy");
        let mut cs_manual = Vec::new();
        for k in 0..4u128 {
            t.absorb_tagged(Pair::TAG, &[f(k + 1), f(k + 2)]);
            cs_manual.push(t.challenge());
        }
        t.absorb_tagged(Triple::TAG, &[f(7), f(8), f(9)]);
        cs_manual.push(t.challenge());
        assert_eq!(cs_channel, cs_manual);
    }

    /// The tag is bound: two kinds carrying the same elements give different
    /// challenges.
    #[test]
    fn the_kind_tag_is_bound() {
        let mut a = Transcript::new(b"toy");
        a.absorb_tagged(Pair::TAG, &[f(1), f(2)]);
        let mut b = Transcript::new(b"toy");
        b.absorb_tagged(Pair::TAG + 1, &[f(1), f(2)]);
        assert_ne!(a.challenge(), b.challenge());
    }

    #[test]
    fn close_rejects_a_short_protocol() {
        let (log, _) = run_prover(3);
        let mut v = Verifier::new(b"toy", Native, crate::wire::ProofReader::new(&log));
        let mut ph = v.phase(TOY, 3);
        for _ in 0..3 {
            ph.message::<Pair>().unwrap();
        }
        // Never read the triple.
        assert_eq!(ph.close(), Err(StreamError::Incomplete { expected: Triple::TAG }.into()));
    }

    /// A stream carrying more than the protocol reads: every phase closes on
    /// its shape, and the end-of-proof check refuses the rest
    /// (`docs/proof-format.md` §5.2).
    #[test]
    fn finish_rejects_trailing_bytes() {
        let (mut log, _) = run_prover(3);
        log.extend(f(99).to_le_bytes());
        log.extend(f(99).to_le_bytes());
        let mut v = Verifier::new(b"toy", Native, crate::wire::ProofReader::new(&log));
        let mut ph = v.phase(TOY, 3);
        for _ in 0..3 {
            ph.message::<Pair>().unwrap();
        }
        ph.message::<Triple>().unwrap();
        assert_eq!(ph.close(), Ok(()), "the phase is complete");
        assert_eq!(v.finish(), Err(StreamError::Trailing.into()));
    }

    #[test]
    fn a_short_proof_errors_rather_than_panicking() {
        let (log, _) = run_prover(3);
        // The stream cut one element into the third pair.
        let cut = &log[..2 * 32 + 16];
        let mut v = Verifier::new(b"toy", Native, crate::wire::ProofReader::new(cut));
        let mut ph = v.phase(TOY, 3);
        ph.message::<Pair>().unwrap();
        ph.message::<Pair>().unwrap();
        assert_eq!(ph.message::<Pair>().unwrap_err(), StreamError::Exhausted { tag: Pair::TAG });
        // A malformed proof is a verdict, not a phase to close.
        drop(ph);
    }

    #[test]
    #[should_panic(expected = "expects 0x04")]
    fn wrong_kind_in_a_phase_panics() {
        let mut p = Prover::new(b"toy", Plain);
        let mut ch = p.phase(TOY, 2);
        ch.message(Triple([f(1), f(2), f(3)])); // phase 0 wants a Pair
        ch.close();
    }

    #[test]
    #[should_panic(expected = "after the protocol ended")]
    fn a_message_past_the_end_panics() {
        let mut p = Prover::new(b"toy", Plain);
        let mut ch = p.phase(TOY, 1);
        ch.message(Pair([f(1), f(2)]));
        ch.message(Triple([f(1), f(2), f(3)]));
        ch.message(Triple([f(4), f(5), f(6)]));
        ch.close();
    }

    /// A phase that stops short of its shape panics when closed.
    #[test]
    #[should_panic(expected = "prover finished early")]
    fn a_short_phase_panics_on_close() {
        let mut p = Prover::new(b"toy", Plain);
        p.run_phase(TOY, 2, |ch| {
            ch.message(Pair([f(1), f(2)]));
            // the second pair and the triple are never sent
        });
    }

    #[test]
    fn shape_len_counts_the_variable_phase() {
        assert_eq!(TOY.len(0), 1);
        assert_eq!(TOY.len(20), 21);
    }

    /// `elements` counts messages weighted by their wire width.
    #[test]
    fn shape_elements_counts_field_elements() {
        assert_eq!(TOY.elements(0), 3);
        assert_eq!(TOY.elements(20), 20 * 2 + 3);
    }

    /// **No committed cell without a cap**: `z_cell` takes the cap
    /// `read_commitment` returned, here a cap of none on a walk that only
    /// shapes, and a domain with no commitment refuses the cell.
    #[test]
    fn a_committed_cell_comes_through_a_read_cap() {
        let mut v = Verifier::new(b"fixed", crate::trace::Trace::new(), crate::wire::ProofReader::new(&[]));
        let cap = crate::cs::read_commitment(0, &mut v).expect("an empty cap");
        assert!(v.z_cell(&cap, 3).is_ok(), "a recording names a committed cell");
        let mut n = Verifier::new(b"fixed", Native, crate::wire::ProofReader::new(&[]));
        let cap = crate::cs::read_commitment(0, &mut n).expect("an empty cap");
        assert!(matches!(n.z_cell(&cap, 0), Err(crate::VerifyError::Setup(s)) if s.contains("no committed cells")), "Native has no committed cells");
    }
}
