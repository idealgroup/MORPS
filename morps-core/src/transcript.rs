//! Fiat-Shamir as a chain of SHA3-256 calls (`docs/hash-function.md`
//! §3–§4): every call after the opening begins with the previous call's
//! digest, the accumulator, and every challenge is a half of one call's
//! digest.
//!
//! A standalone transcript starts from the all-zero state with a label; an
//! embedded protocol takes the parent's sponge by [`Transcript::from_state`]
//! and hands it back by [`Transcript::into_state`], which ratchets first.
//! Every item is tag-framed in lane 16: the generic entries
//! ([`Transcript::absorb`], [`Transcript::absorb_slice`],
//! [`Transcript::absorb_bytes`]) carry a length where the tag does not fix
//! the width, a message ([`Transcript::absorb_tagged`]) its kind tag alone,
//! a further block [`TAG_CONTINUE`]; `Framing` cuts the calls
//! (`docs/hash-function.md` §4, normative; `docs/hash-layout.md` §0).

use crate::F128;
use morps_field::ELEM_BYTES;

// Framing tags (docs/hash-function.md §5): `0x01..=0x03` the generic items
// below; `0x04..=0x0F` and `0x30..=0x3F` protocol message kinds, registered
// in `morps_core::channel::Tag`; `0x10..=0x2F` fresh-sponge domains, never
// inside a live transcript, and `morps_hash::TAG_CHAIN` (`0x16`), the
// accumulator's; `0x7F` [`TAG_CONTINUE`], lane 16 only.
use morps_hash::{SIDE_BYTES, SLOTS};

const TAG_SCALAR: u8 = 0x01;
const TAG_SCALARS: u8 = 0x02;
pub(crate) const TAG_BYTES: u8 = 0x03;

/// Lane-16 byte 128 of a block continuing a variable-length item: no item
/// begins here. Outside every tag range (items stop at `0x3F`, fresh-sponge
/// domains at `0x2F`), so a block's first lane-16 byte says which of the
/// three kinds of block it is. Framing only: never absorbed as an item's
/// tag, no `channel::Tag` variant.
pub const TAG_CONTINUE: u8 = 0x7F;

/// Bytes of the length a variable-length item carries in lane 16, a `u32`
/// little-endian at bytes `129..133` (elements for `0x02`, bytes for
/// `0x03`): the tag and the length share lane 16's eight bytes. A single
/// absorbed item is bounded at `u32::MAX` elements or bytes; both entries
/// reject a longer one rather than truncate.
pub(crate) const LEN_BYTES: usize = 4;

/// Lane-16 offset of the public item's byte count in a keyed transcript's
/// opening (`docs/hash-function.md` §4, the transcript's opening): byte
/// 133, just past the label's `0x03` header, so a keyed opening's first
/// block closes at `f = 6`. Absent from an unkeyed opening, whose block is
/// an opaque-bytes item's.
pub(crate) const PUBLIC_LEN_AT: usize = 1 + LEN_BYTES;

/// The slot tag map's entry for an item of tag `tag` beginning at `slot`
/// (`docs/hash-function.md` §4 rule 2), handed to `write` as lane-16 bytes
/// at an offset: byte `128 + slot` for slots 0–6; for slot 7 the tag's
/// seven bits in the high bits of bytes `128..135`, leaving byte 135 to the
/// run's close (rule 4). Every tag is below `0x80`.
pub(crate) fn tag_entry(slot: usize, tag: u8, write: impl FnOnce(usize, &[u8])) {
    debug_assert!(tag < 0x80, "tag {tag:#04x}: the slot tag map holds seven bits");
    if slot + 1 < SLOTS {
        write(slot, &[tag]);
    } else {
        write(0, &std::array::from_fn::<u8, { SIDE_BYTES - 1 }, _>(|j| ((tag >> j) & 1) << 7));
    }
}

/// **A wide kind**: a fixed-arity item whose run is one multi-block call,
/// eight slots a block after the call's first — the PCS's long clear runs
/// (`Cap`, `SHatHead`, `SHat`, `UBar`; `docs/hash-function.md` §3–§4).
pub(crate) const fn wide(tag: u8) -> bool {
    matches!(tag, 0x30 | 0x31 | 0x33 | 0x35)
}

/// **What the block framing writes into**: the sponge
/// ([`morps_hash::Sponge`], a live [`Transcript`]) or the transcript's image
/// (`crate::absorb`), which replays the framing ([`Framing`]) byte for byte.
pub(crate) trait FrameSink {
    /// Permute into a fresh rate block.
    fn next_block(&mut self);
    /// Close the open step, whose lane 16 holds `frame` bytes, and begin the
    /// next: its accumulator and tag.
    fn next_step(&mut self, frame: usize);
    /// Framing bytes into lane 16 at offset `off`.
    fn frame(&mut self, off: usize, bytes: &[u8]);
}

impl<O: morps_hash::PermSink> FrameSink for morps_hash::Sponge<O> {
    fn next_block(&mut self) {
        morps_hash::Sponge::next_block(self);
    }
    fn next_step(&mut self, _frame: usize) {
        morps_hash::Sponge::next_step(self);
    }
    fn frame(&mut self, off: usize, bytes: &[u8]) {
        self.absorb_frame(off, bytes);
    }
}

/// **The block framing** (`docs/hash-function.md` §4): the three steps
/// every absorbed byte goes through — start a fixed-arity item (its tag
/// into the slot tag map), open a variable-length item, fill a payload slot
/// — and the transcript's opening, with their cursors. A block fills from
/// both ends: `slot` walks the payload slots, `frame` lane 16. One copy,
/// which [`Transcript`] runs over its sponge and `crate::absorb` over the
/// image it places.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Framing {
    /// The open item is a wide one ([`wide`]): its blocks after the call's
    /// first hold eight slots and no accumulator.
    wide: bool,
    /// Payload slots of the open block spoken for, `0..=SLOTS`.
    pub(crate) slot: usize,
    /// Lane-16 bytes of the open block written, `0..SIDE_BYTES`: where the
    /// run's close goes when it closes here.
    pub(crate) frame: usize,
    /// The open block belongs to a variable-length item, which owns every
    /// block it touches, so the next item opens a fresh one.
    blob: bool,
}

impl Framing {
    /// Permute into the call's next rate block, both cursors at its head:
    /// a wide item's or a variable-length item's continuation.
    fn next_block(&mut self, s: &mut impl FrameSink) {
        s.next_block();
        *self = Self { wide: self.wide, ..Self::default() };
    }

    /// End the step and chain into the next (`docs/hash-function.md`
    /// §3–§4): the open block cannot take what comes next.
    fn next_step(&mut self, s: &mut impl FrameSink) {
        s.next_step(self.frame);
        *self = Self::chained();
    }

    /// The framing of a chained call's first block: the accumulator in its
    /// first slots, its tag the lane's first byte. After a squeeze, and after
    /// a step.
    pub(crate) fn chained() -> Self {
        Self { slot: morps_hash::CHAIN_SLOTS, frame: 1, ..Self::default() }
    }

    fn write(&mut self, s: &mut impl FrameSink, off: usize, bytes: &[u8]) {
        s.frame(off, bytes);
        self.frame = off + bytes.len();
    }

    /// Start a fixed-arity item: its tag at the slot tag map's entry
    /// ([`tag_entry`]) for the slot its first element fills.
    pub(crate) fn begin_item(&mut self, tag: u8, s: &mut impl FrameSink) {
        match (wide(tag), self.wide) {
            // A wide item's first: its own blocks, after the call's first
            // (the accumulator's alone, or a variable-length item's last).
            (true, false) => {
                if !self.blob && (self.slot, self.frame) != (morps_hash::CHAIN_SLOTS, 1) {
                    self.next_step(s);
                }
                self.wide = true;
                self.next_block(s);
            }
            (true, true) => {
                if self.slot == SLOTS {
                    self.next_block(s);
                }
            }
            (false, _) => {
                if self.blob || self.wide || self.slot == SLOTS {
                    self.next_step(s);
                }
            }
        }
        tag_entry(self.slot, tag, |off, bytes| self.write(s, off, bytes));
    }

    /// Start a variable-length item: a fresh block whose lane 16 carries the
    /// tag at byte 128 and `len` at bytes `129..133`, its payload slots owned
    /// by this item to the end of its last block.
    pub(crate) fn open_item(&mut self, tag: u8, len: u32, s: &mut impl FrameSink) {
        if self.blob || self.slot > 0 || self.frame > 0 {
            self.next_block(s);
        }
        let mut lane = [0u8; 1 + LEN_BYTES];
        lane[0] = tag;
        lane[1..].copy_from_slice(&len.to_le_bytes());
        self.write(s, 0, &lane);
        self.blob = true;
    }

    /// The payload slot the next chunk fills, opening the next block when
    /// this one is full. A fixed-arity item continues into the next block
    /// with no lane-16 byte (its tag named its start, its arity its length);
    /// a variable-length item marks each continuation block with
    /// [`TAG_CONTINUE`].
    pub(crate) fn fill_slot(&mut self, s: &mut impl FrameSink) -> usize {
        if self.slot == SLOTS {
            if self.blob {
                self.next_block(s);
                self.write(s, 0, &[TAG_CONTINUE]);
                self.blob = true;
            } else if self.wide {
                self.next_block(s);
            } else {
                self.next_step(s);
            }
        }
        self.slot += 1;
        self.slot - 1
    }

    /// **The transcript's opening** (`docs/hash-function.md` §4): the
    /// label's opaque-bytes header (`0x03` and the label's byte count), the
    /// public item's byte count at [`PUBLIC_LEN_AT`] when there is one, then
    /// the item's payload slots, each handed to `fill` with its slot: the
    /// label sixteen bytes to a slot, the public item from the slot after
    /// the label's last. One variable-length item, owning its blocks (rule 3).
    pub(crate) fn open<S: FrameSink>(&mut self, label: &[u8], public: &[u8], s: &mut S, mut fill: impl FnMut(&mut S, usize, &[u8])) {
        let len = u32::try_from(label.len()).expect("a label over u32::MAX bytes");
        self.open_item(TAG_BYTES, len, s);
        if !public.is_empty() {
            self.write(s, PUBLIC_LEN_AT, &[u8::try_from(public.len()).expect("a public item over 255 bytes")]);
        }
        for chunk in label.chunks(ELEM_BYTES).chain(public.chunks(ELEM_BYTES)) {
            let k = self.fill_slot(s);
            fill(s, k, chunk);
        }
    }
}

// The permutation and the raw sponge live in `morps-hash`; this module is
// the framing layer on top (tags, lengths, field-element conversion). The
// KATs below pin the framing bytes; the stock-SHA3 property of the raw
// sponge is pinned in `morps-hash` (`padded_duplex_challenges_are_sha3`).

use morps_hash::WIDTH;

// -------------------------------------------------------- transcript

/// A Fiat-Shamir transcript: a chain of SHA3-256 calls over one Keccak
/// sponge (`docs/hash-function.md` §3).
///
/// Both roles drive one of these through the same sequence of absorbs
/// and squeezes; the challenges agree exactly when everything absorbed
/// before them did.
///
/// ```
/// use morps_core::F128;
/// use morps_core::transcript::Transcript;
///
/// let mut prover = Transcript::new(b"example");
/// prover.absorb(F128::from_u128(7));
/// prover.absorb_slice(&[F128::ONE, F128::ZERO]);
/// let c = prover.challenge();
///
/// // The verifier, absorbing the same items, draws the same challenge.
/// let mut verifier = Transcript::new(b"example");
/// verifier.absorb(F128::from_u128(7));
/// verifier.absorb_slice(&[F128::ONE, F128::ZERO]);
/// assert_eq!(verifier.challenge(), c);
///
/// // Any difference in what was absorbed — or in the label — diverges.
/// let mut other = Transcript::new(b"example");
/// other.absorb(F128::from_u128(8));
/// assert_ne!(other.challenge(), c);
/// ```
#[derive(Clone)]
pub struct Transcript<O: morps_hash::PermSink = ()> {
    /// Its sponge, telling `O` of each permutation (`morps_hash::PermSink`:
    /// `()` tells nothing, `morps_hash::Record` keeps every one).
    sponge: morps_hash::Sponge<O>,
    /// The block framing's cursors over the open block.
    framing: Framing,
    /// The public item the constructor absorbed ([`Transcript::keyed`]),
    /// which a verifier's walk reads back.
    public: Public,
}

/// The most parameter elements a public item carries
/// (`docs/network-parameters.md` §2.2).
pub const MAX_PARAMS: usize = 3;

/// The bytes of a public item with `n_params` parameter elements: the
/// key's 32, sixteen a parameter, the state's 32
/// (`docs/network-parameters.md` §2.2).
pub const fn public_bytes(n_params: usize) -> usize {
    64 + 16 * n_params
}

/// Whether `len` is a public item's length: a key's 32, or
/// [`public_bytes`] of at most [`MAX_PARAMS`] parameter elements.
pub fn is_public_len(len: usize) -> bool {
    len == 32 || public_params(len).is_some()
}

/// The parameter elements of a public item of `len` bytes beside a key and
/// a state; `None` for a key alone or another length.
fn public_params(len: usize) -> Option<usize> {
    (0..=MAX_PARAMS).find(|&n| len == public_bytes(n))
}

/// **The public item a keyed transcript absorbed**, as its walk reads it
/// back: the key, `params` parameter elements, the state
/// (`docs/network-parameters.md` §2.2). A key alone reads as no parameters
/// and a zero state; an unkeyed transcript's is all zero.
#[derive(Clone, Copy)]
struct Public {
    /// The item, zero past its end.
    bytes: [u8; public_bytes(MAX_PARAMS)],
    /// Its parameter elements.
    params: usize,
}

impl Public {
    const NONE: Self = Self { bytes: [0; public_bytes(MAX_PARAMS)], params: 0 };

    /// `item`; panics unless [`is_public_len`].
    fn new(item: &[u8]) -> Self {
        assert!(is_public_len(item.len()), "a public item is a key, or a key, at most three parameters and a state");
        let mut out = Self { params: public_params(item.len()).unwrap_or(0), ..Self::NONE };
        out.bytes[..item.len()].copy_from_slice(item);
        out
    }

    fn key(&self) -> &[u8; 32] {
        self.bytes[..32].try_into().expect("32 bytes")
    }

    fn params(&self) -> &[u8] {
        &self.bytes[32..32 + 16 * self.params]
    }

    fn state(&self) -> &[u8; 32] {
        let at = 32 + 16 * self.params;
        self.bytes[at..at + 32].try_into().expect("32 bytes")
    }
}

/// What a keyed transcript opens with ([`Transcript::keyed`]): its
/// domain-separation label, then its public item — the verifier key (the
/// artifact's hash, `crate::artifact::hash`), or the key, the network
/// parameters and a recursive proof's state (`docs/recursion.md` §7.1,
/// `docs/network-parameters.md` §2.2, `crate::channel::public_item`), 32 or
/// [`public_bytes`] bytes ([`is_public_len`]). Both are one item, the
/// opening (`docs/hash-function.md` §4), in one block when the label and
/// the item fill at most its eight slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Keyed<'a> {
    /// The label, absorbed first.
    pub label: &'a [u8],
    /// The public item, absorbed after the label.
    pub public: &'a [u8],
}

impl<'a> Keyed<'a> {
    /// `label`, then `public`.
    pub fn new(label: &'a [u8], public: &'a [u8]) -> Self {
        Self { label, public }
    }
}

impl Transcript {
    /// Start a standalone transcript bound to a domain-separation
    /// label (fresh all-zero sponge).
    pub fn new(label: &[u8]) -> Self {
        let mut t = Self::from_state([0u8; WIDTH]);
        t.open(label, &[]);
        t
    }

    /// A transcript that only shapes a walk under `label`: the same framing and
    /// block layout over a sponge that does not hash
    /// ([`morps_hash::Sponge::shaping`]). Its challenges are generic values, not
    /// Fiat–Shamir ones, and it spends no permutation; for a walk whose outcome
    /// is its shape alone (a level's shape).
    pub fn shaping(label: &[u8]) -> Self {
        let mut t = Self { sponge: morps_hash::Sponge::shaping(), ..Self::from_state([0u8; WIDTH]) };
        t.absorb_bytes(label);
        t
    }

    /// Start the transcript of a run that verifies against an artifact: the
    /// label, then the public item in the slots after it, one opening item
    /// (`docs/hash-function.md` §4, `docs/transcript.md` §2.1, [`Keyed`]).
    /// Every challenge then depends on the whole verifier.
    pub fn keyed(keyed: Keyed<'_>) -> Self {
        Self::keyed_in(keyed, ())
    }

    /// Continue from a parent protocol's 200-byte sponge state at a unit
    /// boundary (e.g. [`Transcript::into_state`]'s output). Positions start as
    /// a fresh block, as after `ratchet`.
    pub fn from_state(state: [u8; WIDTH]) -> Self {
        Self { sponge: morps_hash::Sponge::from_state(state), framing: Framing::default(), public: Public::NONE }
    }
}

impl<O: morps_hash::PermSink> Transcript<O> {
    /// [`Transcript::keyed`], its sponge telling `sink` of each permutation.
    pub fn keyed_in(keyed: Keyed<'_>, sink: O) -> Self {
        let Keyed { label, public } = keyed;
        let mut t = Transcript { sponge: morps_hash::Sponge::new().with_sink(sink), framing: Framing::default(), public: Public::new(public) };
        t.open(label, public);
        t
    }

    /// Its sponge's sink.
    pub fn sink_mut(&mut self) -> &mut O {
        self.sponge.sink_mut()
    }

    /// Absorb the opening ([`Framing::open`]): the label and the public item,
    /// none for an unkeyed transcript, whose opening is the label's
    /// opaque-bytes item.
    fn open(&mut self, label: &[u8], public: &[u8]) {
        self.framing.open(label, public, &mut self.sponge, |s, k, chunk| s.absorb_slot(k, chunk));
    }

    /// The verifier key this transcript was keyed with (the proof's public
    /// input, `docs/recursion.md` §7.1), which a level's walk reads
    /// to check its child absorbed the same one. All zero when none was
    /// absorbed.
    pub fn key(&self) -> &[u8; 32] {
        self.public.key()
    }

    /// The network parameters this transcript was keyed with, after the key:
    /// sixteen bytes an element (`docs/network-parameters.md` §2.2). Empty
    /// when the constructor absorbed a key alone, or nothing.
    pub fn params(&self) -> &[u8] {
        self.public.params()
    }

    /// The state this transcript was keyed with, after the key and the
    /// parameters (`docs/recursion.md` §7.1). Zero when the constructor
    /// absorbed a key alone, or nothing.
    pub fn state(&self) -> &[u8; 32] {
        self.public.state()
    }

    /// Hand the sponge back to a parent protocol: flush any pending absorption
    /// (`ratchet` zeroes the rate without permuting, so it would otherwise be
    /// discarded), ratchet (one-way) and return the state. The parent learns
    /// nothing invertible about this protocol's absorptions.
    pub fn into_state(self) -> [u8; WIDTH] {
        self.sponge.into_state()
    }

    /// Raw sponge absorb (XOR mode), [`morps_hash::Sponge::absorb`], for the
    /// raw-sponge KATs. Unframed, outside §4's block layout: it writes at the
    /// sponge's own absorb position, which while a framed block fills is in
    /// lane 16, so raw and framed absorbs must not share a block.
    #[cfg(test)]
    pub fn absorb_raw(&mut self, input: &[u8]) {
        self.sponge.absorb(input);
    }

    /// Raw squeeze, [`morps_hash::Sponge::squeeze`]: at most
    /// [`morps_hash::SQUEEZE_RATE`] bytes from one permutation. Closes the open
    /// call first, so the next item begins a chained call on the digest read,
    /// after the accumulator's slots (`Framing::chained`).
    pub fn squeeze_raw(&mut self, output: &mut [u8]) {
        if output.is_empty() {
            return;
        }
        self.sponge.squeeze(output);
        self.framing = Framing::chained();
    }

    /// One-way ratchet: zero the rate, permute.
    #[cfg(test)]
    pub fn ratchet(&mut self) {
        self.sponge.ratchet();
        self.framing = Framing::default();
    }

    /// Absorb opaque bytes (protocol parameters, commitments): a
    /// variable-length item, `0x03` and the byte count in lane 16 of a fresh
    /// block, the bytes in its payload slots and continuation blocks.
    pub fn absorb_bytes(&mut self, bytes: &[u8]) {
        let len = u32::try_from(bytes.len()).expect("absorbed byte string over u32::MAX");
        self.framing.open_item(TAG_BYTES, len, &mut self.sponge);
        for chunk in bytes.chunks(ELEM_BYTES) {
            self.fill_slot(chunk);
        }
    }

    /// Absorb one field element.
    pub fn absorb(&mut self, value: F128) {
        self.framing.begin_item(TAG_SCALAR, &mut self.sponge);
        self.fill_slot(&value.to_le_bytes());
    }

    /// Absorb a slice of field elements: a variable-length item, lane 16
    /// carrying the element count (one element to a slot), the item owning its
    /// blocks.
    pub fn absorb_slice(&mut self, values: &[F128]) {
        let len = u32::try_from(values.len()).expect("absorbed slice over u32::MAX elements");
        self.framing.open_item(TAG_SCALARS, len, &mut self.sponge);
        for &v in values {
            self.fill_slot(&v.to_le_bytes());
        }
    }

    /// Absorb one protocol message: its kind tag, then its elements. No length:
    /// the tag fixes the arity, so the message may share its block with the
    /// items either side. The caller keeps one arity per tag (the
    /// `morps_core::channel::Message` trait enforces it). The arity is
    /// `1..=channel::MAX_ARITY`: an empty message would leave two items
    /// claiming one lane-16 byte.
    pub fn absorb_tagged(&mut self, tag: u8, values: &[F128]) {
        debug_assert!(crate::channel::Tag::is_protocol_tag(tag), "protocol message tag {tag:#04x} outside 0x04..=0x0F | 0x30..=0x3F");
        debug_assert!(!values.is_empty(), "a fixed-arity item absorbs at least one element");
        self.framing.begin_item(tag, &mut self.sponge);
        for &v in values {
            self.fill_slot(&v.to_le_bytes());
        }
    }

    /// Absorb `chunk` (at most one slot) into the next payload slot
    /// ([`Framing::fill_slot`]).
    fn fill_slot(&mut self, chunk: &[u8]) {
        let k = self.framing.fill_slot(&mut self.sponge);
        self.sponge.absorb_slot(k, chunk);
    }

    /// Squeeze a challenge. Successive squeezes advance through the digest
    /// (rate bytes `[0, 32)`, two challenges) and then hash the accumulator
    /// alone ([`morps_hash::SQUEEZE_RATE`], `docs/hash-function.md` §4 rule
    /// 5). Every challenge is one half of a stock `SHA3-256` digest and
    /// lies wholly inside lanes 0–1 or 2–3 of one state.
    pub fn challenge(&mut self) -> F128 {
        let mut bytes = [0u8; 16];
        self.squeeze_raw(&mut bytes);
        F128::from_le_bytes(bytes)
    }

    /// Squeeze `n` challenges: `⌈n/2⌉` calls.
    pub fn challenges(&mut self, n: usize) -> Vec<F128> {
        (0..n).map(|_| self.challenge()).collect()
    }
}

impl Transcript {
    /// Grind on the transcript (`docs/hash-function.md` §5.1): the smallest
    /// nonce `n` such that absorbing the one-element protocol message `tag ‖ n`
    /// here and squeezing once gives a challenge whose low `bits` bits of lane
    /// 1 are zero ([`grind_ok`]). `0` when `bits == 0`, without permuting.
    ///
    /// The candidate is the message the prover will send and the bits come
    /// from the block the next squeeze reads anyway (lane 1, the high half of
    /// the first challenge, whose low lane a query position reads), so the
    /// verifier spends no squeeze on it. Everything up to the nonce is done
    /// once — the tag and any block change on a clone, then the lanes the
    /// squeeze will permute with the run's close in place — and the search is
    /// [`morps_hash::grind::Grind`]'s: per attempt the nonce XORed into its
    /// lane and one permutation. The nonce does not depend on the thread
    /// count.
    pub fn grind(&self, tag: u8, bits: u32) -> u64 {
        assert!(bits <= 64, "grinding {bits} bits: lane 1 holds 64");
        debug_assert!(crate::channel::Tag::is_protocol_tag(tag), "the nonce is a protocol message");
        if bits == 0 {
            return 0;
        }
        match self.grind_kernel(tag, bits) {
            Some(g) => g.search(),
            // A shaping transcript: its permutation is not Keccak's.
            None => self.grind_by_clones(tag, bits),
        }
    }

    /// The search [`Transcript::grind`] and [`Transcript::grind_second`]
    /// run, reading lane 1 (the first challenge's lane 1): everything up to
    /// the nonce done once — the tag and any block change on a clone, then
    /// the lanes the squeeze after the nonce permutes, the run's close in
    /// place. `None` for a shaping transcript. `bits` in `1..=64`.
    fn grind_kernel(&self, tag: u8, bits: u32) -> Option<morps_hash::grind::Grind> {
        use morps_hash::grind::Grind;
        let mut base = self.clone();
        base.framing.begin_item(tag, &mut base.sponge);
        // The nonce's slot: lanes `2·slot` (its `u64`) and `2·slot + 1` (the
        // zero high half of its element).
        // The close fits in this block's lane 16 (rule 4): the squeeze's one
        // permutation reads the block as it stands, nonce aside.
        base.sponge.squeeze_input().map(|state| Grind::new(state, 2 * base.framing.slot, bits))
    }

    /// [`Transcript::grind`] by the transcript's own steps: per attempt a
    /// clone, the nonce absorbed as the message it is, one squeeze; chunked
    /// and parallel, the minimum of the first chunk holding a winner. The
    /// definition the kernel is tested against, and the search of a shaping
    /// transcript.
    #[doc(hidden)]
    pub fn grind_by_clones(&self, tag: u8, bits: u32) -> u64 {
        self.search_by_clones(tag, bits, 0)
    }

    /// [`Transcript::grind_second`] by the transcript's own steps: per
    /// attempt a clone, the nonce absorbed, two squeezes, the second tested.
    /// The definition the kernel is tested against, and the search of a
    /// shaping transcript.
    #[doc(hidden)]
    pub fn grind_second_by_clones(&self, tag: u8, bits: u32) -> u64 {
        self.search_by_clones(tag, bits, 1)
    }

    /// The clone-per-attempt search: the least nonce whose challenge after
    /// `skip` others passes [`grind_ok`], in parallel chunks of nonces;
    /// the least winner, as [`morps_hash::grind::Grind::search`]'s is.
    fn search_by_clones(&self, tag: u8, bits: u32, skip: usize) -> u64 {
        use rayon::prelude::*;
        assert!(bits <= 64, "grinding {bits} bits: lane 1 holds 64");
        if bits == 0 {
            return 0;
        }
        let mut base = self.clone();
        base.framing.begin_item(tag, &mut base.sponge);
        let wins = |n: u64| {
            let mut t = base.clone();
            t.fill_slot(&u128::from(n).to_le_bytes());
            for _ in 0..skip {
                t.challenge();
            }
            grind_ok(t.challenge(), bits)
        };
        let chunk: u64 = 1u64 << (bits + 2).clamp(6, 14);
        let mut lo = 0u64;
        loop {
            if let Some(n) = (lo..lo + chunk).into_par_iter().filter(|&n| wins(n)).min() {
                return n;
            }
            lo += chunk;
        }
    }
}

/// The grind predicate (`docs/hash-function.md` §5.1): the low `bits` bits
/// of `c`'s lane 1 (bits `[64, 64 + bits)` of the challenge) are zero;
/// always true at `bits == 0`. Lane 1 because a query position is the low
/// `log₂ n` bits of a challenge's low lane, so grind bits and query bits are
/// disjoint and the first query challenge carries both.
pub fn grind_ok(c: F128, bits: u32) -> bool {
    assert!(bits <= 64, "grinding {bits} bits: lane 1 holds 64");
    let lane1 = (c.to_u128() >> 64) as u64;
    bits == 0 || lane1.trailing_zeros() >= bits
}

impl Transcript {
    /// The grind for a challenge squeezed second (`docs/hash-function.md`
    /// §5.1): the smallest nonce `n` such that absorbing the one-element
    /// protocol message `tag ‖ n` here and squeezing twice gives a second
    /// challenge passing [`grind_ok`]. `0` when `bits == 0`, without
    /// permuting.
    ///
    /// The first challenge is the protocol's own, all 128 bits of it (a PCS
    /// row-sumcheck round's `α_i`); the second is the other half of the same
    /// digest, so its lane 1 (rate bytes `24..32` of the state) carries the
    /// grind bits, disjoint from the first challenge's and from no extra
    /// permutation. The search is [`Transcript::grind`]'s kernel reading the
    /// state's lane 3 in place of lane 1: per attempt one permutation, the
    /// least winner, so the
    /// nonce depends on neither the thread count nor the chunk.
    pub fn grind_second(&self, tag: u8, bits: u32) -> u64 {
        assert!(bits <= 64, "grinding {bits} bits: lane 1 holds 64");
        debug_assert!(crate::channel::Tag::is_protocol_tag(tag), "the nonce is a protocol message");
        if bits == 0 {
            return 0;
        }
        match self.grind_kernel(tag, bits) {
            // The second challenge is rate bytes 16..32: its lane 1 is the
            // state's lane 3.
            Some(g) => g.reading(3).search(),
            None => self.grind_second_by_clones(tag, bits),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::f;

    /// [`Transcript::grind_second`]'s nonce, absorbed, makes the second
    /// challenge after it pass [`grind_ok`], and no smaller nonce does; the
    /// first challenge is not what is ground.
    #[test]
    fn the_second_grind_is_the_second_squeeze() {
        let mut t = Transcript::new(b"grind-second");
        t.absorb_tagged(0x0C, &[f(1), f(2)]);
        assert_eq!(t.grind_second(0x34, 0), 0);
        for bits in [1u32, 6, 10] {
            let n = t.grind_second(0x34, bits);
            let at = |n: u64| {
                let mut u = t.clone();
                u.absorb_tagged(0x34, &[f(u128::from(n))]);
                (u.challenge(), u.challenge())
            };
            assert!(grind_ok(at(n).1, bits), "{bits} bits");
            assert!((0..n).all(|m| !grind_ok(at(m).1, bits)), "a smaller nonce wins at {bits} bits");
        }
    }

    /// The nonce [`Transcript::grind`] returns, absorbed, makes the next
    /// challenge pass [`grind_ok`], and it is the smallest that does. Zero bits
    /// is nonce 0.
    #[test]
    fn grind_kat_is_stable() {
        // The cross-language pin (`python/morpsa/test_kats.py`,
        // `test_grind_kat`): a full `ū`-shaped message of eight, then the
        // nonce ground at ten bits and the challenge it buys.
        let mut t = Transcript::new(b"morps-kat");
        t.absorb_tagged(0x31, &(1..=8u128).map(f).collect::<Vec<_>>());
        let n = t.grind(0x32, 10);
        t.absorb_tagged(0x32, &[f(u128::from(n))]);
        let c = t.challenge();
        assert!(grind_ok(c, 10));
        assert_eq!((n, c.to_u128()), (1532, 7878185277364252058269680707540417622));
    }

    #[test]
    fn the_grind_is_the_next_squeeze() {
        let mut t = Transcript::new(b"grind");
        t.absorb_tagged(0x05, &[f(1), f(2)]);
        assert_eq!(t.grind(0x32, 0), 0);
        for bits in [1u32, 6, 10] {
            let n = t.grind(0x32, bits);
            let at = |n: u64| {
                let mut u = t.clone();
                u.absorb_tagged(0x32, &[f(u128::from(n))]);
                u.challenge()
            };
            assert!(grind_ok(at(n), bits), "{bits} bits");
            assert!((0..n).all(|m| !grind_ok(at(m), bits)), "a smaller nonce wins at {bits} bits");
        }
    }

    /// The kernel's nonce is the transcript's own: [`Transcript::grind`]
    /// against [`Transcript::grind_by_clones`], and [`Transcript::grind_second`]
    /// against [`Transcript::grind_second_by_clones`], over transcript states that
    /// put the nonce at every item slot — slot 7 its tag in the high bits —
    /// after fixed-arity messages, variable-length items, squeezes and a
    /// handed-over state, across tags and bit counts, some past a chunk.
    #[test]
    fn the_grind_kernel_is_the_transcript_grind() {
        let mut states = Vec::new();
        for label in [&b"grind-a"[..], b"grind-b"] {
            let t = Transcript::new(label);
            states.push(t.clone());
            for k in 1..=8u128 {
                // A message of `k` elements: the nonce at slot `k mod 8`,
                // after a block change at `k = 8`.
                let mut u = t.clone();
                u.absorb_tagged(0x31, &(0..k).map(|i| f(i * 7 + 1)).collect::<Vec<_>>());
                states.push(u.clone());
                // Then a second message, the nonce further along or past it.
                u.absorb_tagged(0x05, &[f(k), f(k + 1)]);
                states.push(u.clone());
                // A squeeze between: the nonce opens the squeezed block.
                let mut w = u.clone();
                w.challenge();
                w.absorb_tagged(0x04, &(0..k).map(f).collect::<Vec<_>>());
                states.push(w);
            }
            let mut v = t.clone();
            v.absorb_slice(&[f(3); 11]);
            states.push(v.clone());
            v.absorb_bytes(&[9u8; 200]);
            states.push(v.clone());
            v.absorb(f(5));
            states.push(v);
        }
        let mut handed = [0u8; WIDTH];
        for (i, b) in handed.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(29).wrapping_add(3);
        }
        let mut h = Transcript::from_state(handed);
        states.push(h.clone());
        h.absorb_tagged(0x31, &[f(1); 7]);
        states.push(h);

        let mut slots = [false; SLOTS];
        for (i, t) in states.iter().enumerate() {
            let mut base = t.clone();
            base.framing.begin_item(0x32, &mut base.sponge);
            slots[base.framing.slot] = true;
            for (tag, bits) in [(0x32, 1u32), (0x32, 5), (0x06, 9), (0x32, 12)] {
                assert_eq!(t.grind(tag, bits), t.grind_by_clones(tag, bits), "state {i}, tag {tag:#x}, {bits} bits");
            }
            for (tag, bits) in [(0x34, 1u32), (0x34, 2), (0x34, 5), (0x06, 9), (0x34, 12)] {
                assert_eq!(t.grind_second(tag, bits), t.grind_second_by_clones(tag, bits), "second, state {i}, tag {tag:#x}, {bits} bits");
            }
        }
        // Slot 1 is the accumulator's second, never an item's first; slot 0
        // is reached from the handed state alone.
        assert!(slots[morps_hash::CHAIN_SLOTS..].iter().all(|&s| s), "the nonce reached every item slot: {slots:?}");
        // Past the first chunks of both scans.
        for t in [&states[1], &states[7 * 3]] {
            assert_eq!(t.grind(0x32, 16), t.grind_by_clones(0x32, 16));
            assert_eq!(t.grind_second(0x34, 16), t.grind_second_by_clones(0x34, 16));
        }
    }

    use morps_hash::{MESSAGE_RATE, RATE};

    /// **The chain, built by hand** from `docs/hash-function.md` §3–§4
    /// and `docs/hash-function.md` §4 alone, over a foreign SHA3-256: the open
    /// call's rate blocks, each 136 bytes. A second implementation of the
    /// layout, which the tests below hold the live transcript to.
    #[derive(Clone, Default)]
    struct Framing {
        blocks: Vec<[u8; RATE]>,
        slot: usize,
        frame: usize,
        blob: bool,
        wide: bool,
    }

    impl Framing {
        fn block(&mut self) -> &mut [u8; RATE] {
            if self.blocks.is_empty() {
                self.blocks.push([0u8; RATE]);
            }
            self.blocks.last_mut().expect("a block")
        }

        /// The call's next block: a continuation, eight slots.
        fn next_block(&mut self) {
            self.block();
            self.blocks.push([0u8; RATE]);
            self.slot = 0;
            self.frame = 0;
            self.blob = false;
        }

        /// The call's digest: stock SHA3-256 of its string. The next call
        /// opens with it, the accumulator, in slots 0 and 1 under
        /// `TAG_CHAIN`.
        fn digest(&mut self) -> [u8; 32] {
            use sha3::{Digest as _, Sha3_256};
            let d: [u8; 32] = Sha3_256::digest(self.clone().string()).into();
            let mut b = [0u8; RATE];
            b[..32].copy_from_slice(&d);
            b[MESSAGE_RATE] = morps_hash::TAG_CHAIN;
            *self = Self { blocks: vec![b], slot: 2, frame: 1, blob: false, wide: false };
            d
        }

        fn lane(&mut self, off: usize, bytes: &[u8]) {
            let b = self.block();
            for (x, &y) in b[MESSAGE_RATE + off..].iter_mut().zip(bytes) {
                *x ^= y;
            }
            self.frame = off + bytes.len();
        }

        fn slot_bytes(&mut self, chunk: &[u8]) {
            if self.slot == SLOTS {
                if self.blob {
                    self.next_block();
                    self.lane(0, &[TAG_CONTINUE]);
                    self.blob = true;
                } else if self.wide {
                    self.next_block();
                } else {
                    // A run past a step's slots: the step's digest chains
                    // into the next.
                    self.digest();
                }
            }
            let (s, n) = (self.slot, chunk.len());
            let b = self.block();
            b[s * ELEM_BYTES..s * ELEM_BYTES + n].copy_from_slice(chunk);
            self.slot += 1;
        }

        /// A fixed-arity item: one tag byte, `values.len()` slots. A wide
        /// kind's run takes the call's blocks after its first.
        fn fixed(&mut self, tag: u8, values: &[F128]) {
            let is_wide = matches!(tag, 0x30 | 0x31 | 0x33 | 0x35);
            if is_wide && !self.wide {
                if !self.blob && (self.slot, self.frame) != (2, 1) {
                    self.digest();
                }
                self.next_block();
                self.wide = true;
            } else if is_wide && self.slot == SLOTS {
                self.next_block();
                self.wide = true;
            } else if !is_wide && (self.blob || self.wide || self.slot == SLOTS) {
                self.digest();
            }
            let at = self.slot;
            if at < 7 {
                self.lane(at, &[tag]);
            } else {
                // Slot 7: bit `j` of the tag at bit 7 of byte `128 + j`.
                let high: Vec<u8> = (0..7).map(|j| ((tag >> j) & 1) << 7).collect();
                self.lane(0, &high);
            }
            for v in values {
                self.slot_bytes(&v.to_le_bytes());
            }
        }

        /// A variable-length item: tag and `u32` length in a fresh
        /// block's lane, payload in the blocks it then owns.
        fn var(&mut self, tag: u8, len: u32, data: &[u8]) {
            if self.blob || self.slot > 0 || self.frame > 0 {
                self.next_block();
            }
            let mut lane = [0u8; 5];
            lane[0] = tag;
            lane[1..].copy_from_slice(&len.to_le_bytes());
            self.lane(0, &lane);
            self.blob = true;
            for chunk in data.chunks(ELEM_BYTES) {
                self.slot_bytes(chunk);
            }
        }

        /// The opening: the label's `0x03` header, the public item's byte
        /// count at byte 133 when there is one, the label's slots, then the
        /// public item's from the next slot, all one owned item.
        fn opening(&mut self, label: &[u8], public: &[u8]) {
            self.var(TAG_BYTES, label.len() as u32, label);
            if !public.is_empty() {
                self.lane(5, &[public.len() as u8]);
            }
            for chunk in public.chunks(ELEM_BYTES) {
                self.slot_bytes(chunk);
            }
        }

        /// The call's absorbed string: whole blocks, then the closing block
        /// cut at the byte its close marker would occupy, which leaves
        /// SHA3-256's own `0x06`/`0x80` to supply the close.
        fn string(mut self) -> Vec<u8> {
            self.block();
            let cut = MESSAGE_RATE + self.frame;
            let mut out = Vec::new();
            let last = self.blocks.len() - 1;
            for (i, b) in self.blocks.iter().enumerate() {
                out.extend_from_slice(if i == last { &b[..cut] } else { &b[..] });
            }
            out
        }
    }

    /// The framing is stock SHA3-256 material (§4's equivalence): a
    /// single-run transcript's first 32 squeezed bytes are `SHA3-256(S)`, `S`
    /// every rate byte of the run's blocks up to the close marker's position
    /// (how `python/morpsa` computes an artifact's self-hash with `hashlib`).
    /// The corners: a run inside one block, a variable-length item owning
    /// several, an item beginning at slot 7 and eight one-element items
    /// (each closes in its block, the marker at byte 135), and a block filled
    /// exactly.
    #[test]
    fn a_single_run_is_sha3_of_its_framing() {
        let e = |i: u128| f(i * 0x1234_5678_9abc_def0 + 1);
        // Each case is a label and the arities of the messages the run
        // absorbs, tagged `0x04 + k`: one element, a block filled
        // exactly, an item beginning at slot 7, eight items of one element,
        // and items crossing a block boundary under a label longer than one
        // slot.
        let cases: [(&str, &[usize], &[u8]); 5] = [
            ("one element", &[1], b"lbl"),
            ("a full block", &[8], b"lbl"),
            ("an item at slot 7", &[7, 1], b"lbl"),
            ("eight items", &[1; 8], b"lbl"),
            ("items across a boundary", &[5, 6, 1], b"a much longer domain separation label than one slot"),
        ];

        for (name, arities, label) in cases {
            let items: Vec<(u8, Vec<F128>)> = arities.iter().enumerate().map(|(k, &a)| (0x04 + k as u8, vec![e(k as u128 + 1); a])).collect();
            let mut t = Transcript::new(label);
            let mut fr = Framing::default();
            fr.var(TAG_BYTES, label.len() as u32, label);
            for (tag, vals) in &items {
                t.absorb_tagged(*tag, vals);
                fr.fixed(*tag, vals);
            }
            let mut got = [0u8; 32];
            t.squeeze_raw(&mut got);
            let want = fr.digest();
            assert_eq!(got, want, "{name}: the first squeeze is not SHA3-256 of the call's string");
        }
    }

    /// A keyed transcript's opening is one item in one block when it fits
    /// (`docs/hash-function.md` §4): the first squeeze after it is
    /// `SHA3-256` of the hand-built framing, and the opening takes the
    /// blocks counted. The corners: a key, a key and a state, an empty
    /// label, a label of 64 bytes (the key and state fill the block), one of
    /// 65 (the state spills into a continuation block), and one of 96 beside
    /// a key alone (the block filled).
    #[test]
    fn a_keyed_opening_is_one_item() {
        let key: Vec<u8> = (0..32u8).map(|i| i.wrapping_mul(37) ^ 0x5A).collect();
        let item: Vec<u8> = key.iter().copied().chain((0..32u8).map(|i| i + 1)).collect();
        let long = [0x61u8; 64];
        let longer = [0x62u8; 65];
        let widest = [0x63u8; 96];
        let cases: [(&[u8], &[u8], usize); 6] =
            [(b"lbl", &key, 1), (b"lbl", &item, 1), (b"", &item, 1), (&long, &item, 1), (&longer, &item, 2), (&widest, &key, 1)];
        for (label, public, blocks) in cases {
            let mut t = Transcript::keyed(Keyed::new(label, public));
            let mut fr = Framing::default();
            fr.opening(label, public);
            assert_eq!(fr.blocks.len(), blocks, "a label of {} bytes and a public item of {}", label.len(), public.len());
            t.absorb_tagged(0x04, &[f(3)]);
            fr.fixed(0x04, &[f(3)]);
            let mut got = [0u8; 32];
            t.squeeze_raw(&mut got);
            let want = fr.digest();
            assert_eq!(got, want, "the keyed opening under a label of {} bytes", label.len());
        }
    }

    /// The opening stays injective (`docs/hash-function.md` §4): lane 16 of
    /// block 0 gives the label's length and the public item's, so no
    /// re-split of the same payload bytes collides — not a label that ends
    /// with a key's first slot, not a label that is the label and key of
    /// another, not an unkeyed transcript under the label and key joined,
    /// not a label that is a prefix of another.
    #[test]
    fn a_keyed_opening_is_unambiguous() {
        let key = [0x11u8; 32];
        let item: Vec<u8> = key.iter().copied().chain([0x22u8; 32]).collect();
        let first = |t: Transcript| {
            let mut t = t;
            t.challenge()
        };
        let base = first(Transcript::keyed(Keyed::new(b"label-sixteen-b!", &key)));
        // The label then the key's first half, then a key and a state: the
        // same first 32 payload bytes, split elsewhere.
        let mut longer = b"label-sixteen-b!".to_vec();
        longer.extend_from_slice(&key[..16]);
        let resplit = first(Transcript::keyed(Keyed::new(&longer, &item)));
        let mut joined = b"label-sixteen-b!".to_vec();
        joined.extend_from_slice(&key);
        let unkeyed = first(Transcript::new(&joined));
        let prefix = first(Transcript::keyed(Keyed::new(b"label-sixteen-b", &key)));
        let with_state = first(Transcript::keyed(Keyed::new(b"label-sixteen-b!", &item)));
        let all = [base, resplit, unkeyed, prefix, with_state];
        for i in 0..all.len() {
            for j in i + 1..all.len() {
                assert_ne!(all[i], all[j], "openings {i} and {j} collide");
            }
        }
    }

    /// **A keyed opening carries `n` parameter elements** between the key
    /// and the state (`docs/network-parameters.md` §2.2,
    /// `docs/hash-function.md` §4), at `n` = 0, 1 and 3: block 0 is the
    /// label from slot 0 and the item from slot 1, byte 133 is
    /// `0x40 + 0x10·n`, the first squeeze is `SHA3-256` of that block, the
    /// absorb image finds the item, and the transcript reads the key, the
    /// parameters and the state back. Parameters move the challenges.
    #[test]
    fn a_keyed_opening_carries_parameters() {
        let (key, state) = ([0x5Au8; 32], [0x6Bu8; 32]);
        let label = b"lbl";
        let mut firsts = Vec::new();
        for n in [0usize, 1, 3] {
            let params: Vec<u8> = (0..16 * n as u8).map(|i| i ^ 0xA5).collect();
            let item = crate::channel::public_item(&key, &params, &state);
            assert_eq!(item.len(), public_bytes(n));
            let mut fr = Framing::default();
            fr.opening(label, &item);
            let block = fr.blocks[0];
            assert_eq!(fr.blocks.len(), 1, "n = {n}: one block");
            assert_eq!(&block[..label.len()], label);
            assert_eq!(&block[ELEM_BYTES..ELEM_BYTES + item.len()], &item[..], "n = {n}: the item from slot 1");
            assert_eq!(block[MESSAGE_RATE + PUBLIC_LEN_AT], 0x40 + 0x10 * n as u8, "n = {n}: byte 133");
            let keyed = Keyed::new(label, &item);
            let im = crate::absorb::place([], keyed);
            assert_eq!(im.public_item(), Some((1, item.len())), "n = {n}: the image finds the item");
            let mut t = Transcript::keyed(keyed);
            assert_eq!((t.key(), t.params(), t.state()), (&key, &params[..], &state), "n = {n}: read back");
            let mut got = [0u8; 32];
            t.clone().squeeze_raw(&mut got);
            assert_eq!(got, fr.digest(), "n = {n}: SHA3-256 of the opening");
            firsts.push(t.challenge());
        }
        assert!(firsts[0] != firsts[1] && firsts[1] != firsts[2], "parameters move the challenges");
    }

    /// A public item of no admitted length is refused: a key and half a
    /// parameter (`docs/network-parameters.md` §2.2).
    #[test]
    #[should_panic(expected = "a public item is a key")]
    fn a_public_item_of_another_length_is_refused() {
        assert!(!is_public_len(72) && !is_public_len(public_bytes(MAX_PARAMS + 1)));
        Transcript::keyed(Keyed::new(b"lbl", &[0u8; 72]));
    }

    /// The cross-language pin on a keyed opening with one parameter
    /// (`python/morpsa/test_kats.py`, `test_transcript_kats`): a label, a
    /// key, a parameter and a state in one block, then a message and two
    /// challenges.
    #[test]
    fn kat_keyed_opening_with_a_parameter() {
        let item: Vec<u8> = (0..80u8).collect();
        let mut t = Transcript::keyed(Keyed::new(b"morps-kat", &item));
        t.absorb_tagged(0x0E, &[f(7)]);
        let (c1, c2) = (t.challenge(), t.challenge());
        assert_eq!((c1.to_u128(), c2.to_u128()), (69066158583501488049346170160342747826, 92363410682841381025010004984391748638));
    }

    /// The cross-language pin on the keyed opening
    /// (`python/morpsa/test_kats.py`, `test_transcript_kats`): a label, a
    /// key and a state in one block, then a message and two challenges.
    #[test]
    fn kat_keyed_opening() {
        let item: Vec<u8> = (0..64u8).collect();
        let mut t = Transcript::keyed(Keyed::new(b"morps-kat", &item));
        t.absorb_tagged(0x0E, &[f(7)]);
        let (c1, c2) = (t.challenge(), t.challenge());
        assert_eq!((c1.to_u128(), c2.to_u128()), (33671223984751789561106987583952360356, 1485703147048463335618348608663963938));
    }

    /// A squeeze run reads the digest pair and no more
    /// (`docs/hash-function.md` §3–§4): challenge `j` of a run is half
    /// `j mod 2` of a stock `SHA3-256` digest, and each digest after the
    /// first is of the accumulator alone. Five challenges (three digests, a
    /// half unread), then an absorb, which chains from the third digest.
    #[test]
    fn a_long_run_reads_digest_pairs() {
        let label = b"run";
        let vals = [f(5), f(6), f(7)];
        let mut t = Transcript::new(label);
        t.absorb_tagged(0x04, &vals);
        let got = t.challenges(5);

        let mut fr = Framing::default();
        fr.var(TAG_BYTES, label.len() as u32, label);
        fr.fixed(0x04, &vals);
        let mut want = Vec::new();
        for _ in 0..3 {
            let d = fr.digest();
            for h in 0..2 {
                want.push(F128::from_le_bytes(d[16 * h..16 * h + 16].try_into().unwrap()));
            }
        }
        assert_eq!(got, want[..5], "a run of five is three SHA3-256 digests, halved");

        t.absorb_tagged(0x05, &[f(8)]);
        let next = t.challenge();
        fr.fixed(0x05, &[f(8)]);
        let d = fr.digest();
        assert_eq!(next, F128::from_le_bytes(d[..16].try_into().unwrap()), "absorb after a long run");
    }

    /// **Every call is SHA3-256 of its own string**, wide runs and cut runs
    /// included: a cap-shaped run after the opening, rounds, a row-shaped
    /// run after a squeeze, a run of fifteen elements cut into steps, and
    /// challenge runs of one, two and three.
    #[test]
    fn every_call_is_sha3_of_its_string() {
        let e = |i: u128| f(i * 0x0fed_cba9_8765_4321 + 7);
        let mut t = Transcript::keyed(Keyed::new(b"chain", &[0x42u8; 32]));
        let mut fr = Framing::default();
        fr.opening(b"chain", &[0x42u8; 32]);
        let half = |d: [u8; 32], h: usize| F128::from_le_bytes(d[16 * h..16 * h + 16].try_into().unwrap());
        // Each run: its items, then how many challenges follow it.
        let runs: Vec<(Vec<(u8, usize)>, usize)> = vec![
            (vec![(0x33, 2); 9], 1),
            (vec![(0x0C, 2)], 1),
            (vec![(0x05, 3), (0x0D, 1)], 2),
            (vec![(0x0E, 1); 15], 1),
            (vec![], 3),
            (vec![(0x35, 7), (0x30, 8), (0x30, 8)], 1),
            (vec![(0x0C, 2), (0x34, 1)], 2),
            (vec![(0x31, 8); 3], 5),
        ];
        let mut k = 0u128;
        // The half of `d` the next challenge reads; two is a digest spent.
        let (mut d, mut at) = ([0u8; 32], 2);
        for (n, (items, challenges)) in runs.iter().enumerate() {
            for &(tag, arity) in items {
                let vals: Vec<F128> = (0..arity)
                    .map(|_| {
                        k += 1;
                        e(k)
                    })
                    .collect();
                t.absorb_tagged(tag, &vals);
                fr.fixed(tag, &vals);
            }
            if !items.is_empty() {
                at = 2;
            }
            for c in 0..*challenges {
                if at == 2 {
                    (d, at) = (fr.digest(), 0);
                }
                assert_eq!(t.challenge(), half(d, at), "run {n}, challenge {c}");
                at += 1;
            }
        }
    }

    /// A slice and opaque bytes carry their length in the lane: the same
    /// payload slots under a different length hash differently.
    #[test]
    fn a_variable_length_item_carries_its_length() {
        use sha3::{Digest as _, Sha3_256};

        let vals = [f(1), f(2), f(3)];
        let mut t = Transcript::new(b"var");
        t.absorb_slice(&vals);
        t.absorb_bytes(b"seventeen bytes!!");
        let mut got = [0u8; 32];
        t.squeeze_raw(&mut got);

        let mut fr = Framing::default();
        fr.var(TAG_BYTES, 3, b"var");
        let elems: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        fr.var(TAG_SCALARS, vals.len() as u32, &elems);
        fr.var(TAG_BYTES, 17, b"seventeen bytes!!");
        let want: [u8; 32] = Sha3_256::digest(fr.string()).into();
        assert_eq!(got, want, "a variable-length item's framing");

        // The trailing zero a slot's fill would hide is separated by the
        // length.
        let mut a = Transcript::new(b"var");
        a.absorb_bytes(b"ab");
        let mut b = Transcript::new(b"var");
        b.absorb_bytes(b"ab\0");
        assert_ne!(a.challenge(), b.challenge(), "the length separates a trailing zero");
    }

    /// Byte-level KAT pinning the framing layer: any framing change moves
    /// every challenge, including a single-block one.
    #[test]
    fn kat_bytes_are_stable() {
        let mut t = Transcript::new(b"morps-kat");
        t.absorb(f(0x0123_4567_89ab_cdef));
        t.absorb_slice(&[f(1), f(2), f(3)]);
        t.absorb_bytes(b"payload");
        let c1 = t.challenge();
        let c2 = t.challenge();
        assert_eq!(c1.to_u128(), 238732190129388033270413680735344149539);
        assert_eq!(c2.to_u128(), 123732008635200061118361309296854196954);
        assert_eq!(&t.into_state()[..8], &[4, 143, 175, 103, 36, 56, 146, 46]);
    }

    /// The cross-language pin on slot 7's tag-map entry
    /// (`python/morpsa/test_kats.py`, `test_transcript_kats`): eight
    /// one-element messages close in their block, the last one's tag in the
    /// high bits of lane 16.
    #[test]
    fn kat_eight_items_close_in_their_block() {
        let mut t = Transcript::new(b"morps-kat");
        for i in 1..=8u128 {
            t.absorb_tagged(0x0E, &[f(i)]);
        }
        assert_eq!(t.challenge().to_u128(), 143507869222644442135571765096569548769);
    }

    /// Byte-level KAT for an absorb crossing a rate boundary, an absorb after
    /// a squeeze (XOR into a permuted rate), and a ratcheted continuation. The
    /// sponge itself is pinned to FIPS-202 in `morps-hash`.
    #[test]
    fn kat_bytes_cross_blocks() {
        let mut t = Transcript::from_state([0u8; WIDTH]);
        let big: Vec<u8> = (0..300u32).map(|i| (i * 7 + 3) as u8).collect();
        t.absorb_raw(&big);
        let mut a = [0u8; 17];
        t.squeeze_raw(&mut a);
        assert_eq!(a, [6, 74, 243, 64, 90, 172, 181, 61, 93, 119, 238, 133, 143, 236, 30, 110, 34], "multi-block absorb");
        t.absorb_raw(b"interleave");
        let mut b = [0u8; 32];
        t.squeeze_raw(&mut b);
        assert_eq!(
            b,
            [
                38, 179, 139, 219, 213, 209, 123, 1, 126, 242, 206, 203, 227, 151, 206, 76, 194, 22, 58, 71, 151, 204, 229, 124, 45, 132, 110, 42, 105, 169,
                71, 39
            ],
            "absorb after squeeze opens a chained call"
        );
        t.ratchet();
        let c = t.challenge();
        assert_eq!(c.to_u128(), 100441473426942064721209717290694169316, "ratcheted continuation");
    }

    /// Identical message sequences give identical challenges; any
    /// difference diverges.
    #[test]
    fn challenges_are_deterministic_and_message_dependent() {
        let mut a = Transcript::new(b"test");
        let mut b = Transcript::new(b"test");
        a.absorb(f(7));
        b.absorb(f(7));
        assert_eq!(a.challenge(), b.challenge());

        let mut c = Transcript::new(b"test");
        c.absorb(f(8));
        let mut d = Transcript::new(b"test");
        d.absorb(f(7));
        assert_ne!(c.challenge(), d.challenge());

        let mut e = Transcript::new(b"other");
        e.absorb(f(7));
        let mut g = Transcript::new(b"test");
        g.absorb(f(7));
        assert_ne!(e.challenge(), g.challenge());
    }

    /// Repeated squeezes without absorbs are distinct, and each
    /// challenge feeds the next.
    #[test]
    fn successive_challenges_differ() {
        let mut t = Transcript::new(b"test");
        let cs = t.challenges(20); // ten digests, nine continuations
        for i in 0..cs.len() {
            for j in i + 1..cs.len() {
                assert_ne!(cs[i], cs[j]);
            }
        }
    }

    /// A challenge depends on everything absorbed before it.
    #[test]
    fn challenge_binds_prior_messages() {
        let mut a = Transcript::new(b"test");
        a.absorb(f(1));
        let a1 = a.challenge();
        a.absorb(f(2));
        let a2 = a.challenge();

        let mut b = Transcript::new(b"test");
        b.absorb(f(1));
        let b1 = b.challenge();
        b.absorb(f(3));
        let b2 = b.challenge();

        assert_eq!(a1, b1);
        assert_ne!(a2, b2);
    }

    /// Length prefixing prevents re-partitioning.
    #[test]
    fn absorption_is_unambiguous() {
        let mut a = Transcript::new(b"test");
        a.absorb_slice(&[f(1), f(2)]);
        let mut b = Transcript::new(b"test");
        b.absorb(f(1));
        b.absorb(f(2));
        assert_ne!(a.challenge(), b.challenge());

        let mut c = Transcript::new(b"test");
        c.absorb_bytes(b"ab");
        c.absorb_bytes(b"c");
        let mut d = Transcript::new(b"test");
        d.absorb_bytes(b"abc");
        assert_ne!(c.challenge(), d.challenge());

        // Slot 7's tag, in the high bits of lane 16, separates an item there
        // from the zero fill, and one tag there from another.
        let seven = |last: Option<u8>| {
            let mut t = Transcript::new(b"test");
            t.absorb_tagged(0x31, &[f(1); 7]);
            if let Some(tag) = last {
                t.absorb_tagged(tag, &[F128::ZERO]);
            }
            t.challenge()
        };
        let (none, scalar, fold) = (seven(None), seven(Some(0x0D)), seven(Some(0x0E)));
        assert!(none != scalar && none != fold && scalar != fold);
    }

    /// Sub-protocol composition: parent state, child transcript, returned
    /// state is deterministic and depends on the child's messages.
    #[test]
    fn composes_via_state_handoff() {
        let mut parent = Transcript::new(b"parent");
        parent.absorb(f(99));
        let handoff = parent.into_state();

        let mut child1 = Transcript::from_state(handoff);
        child1.absorb(f(1));
        let s1 = child1.into_state();

        let mut child2 = Transcript::from_state(handoff);
        child2.absorb(f(1));
        let s2 = child2.into_state();
        assert_eq!(s1, s2);

        let mut child3 = Transcript::from_state(handoff);
        child3.absorb(f(2));
        assert_ne!(s1, child3.into_state());

        // The parent's continuation differs from a fresh transcript.
        let mut resumed = Transcript::from_state(s1);
        let mut fresh = Transcript::new(b"parent");
        assert_ne!(resumed.challenge(), fresh.challenge());
    }
}
