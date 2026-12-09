//! The single Keccak implementation for the whole stack: one permutation,
//! one sponge construction and one domain-tag table, so a recursive
//! verifier arithmetizes one primitive for Fiat-Shamir and Merkle trees
//! alike (`docs/hash-function.md`).
//!
//! The sponge is Keccak-f\[1600\] with SHA3-256's parameters and **XOR
//! absorb** (`docs/hash-function.md` §3): [`Sponge`], squeezing at most
//! [`SQUEEZE_RATE`] bytes a permutation, a write after a read beginning a
//! new SHA3-256 call on the digest read ([`TAG_CHAIN`]).
//! [`Sponge::finalize_sha3`] makes every fresh-sponge digest FIPS-202
//! `SHA3-256` of the bytes [`framed`] builds; [`sha3_256`] is the raw,
//! unframed entry.
//!
//! The fresh-sponge hashes (`hash_leaf`, `hash_leaf_salted`, [`hash_node`],
//! `hash_cap`, [`merkle::LeafHasher`]) absorb through [`Framed`], the one
//! implementation of §4.1's format ([`MESSAGE_RATE`], [`SIDE_BYTES`],
//! [`domain`], [`Framed::with_salt`], [`MIN_SALTED_BLOCKS`]); their cost is
//! [`hash_permutations`] / [`salted_permutations`]. The live transcript
//! (`morps_core::transcript`) is not framed: it drives the rate block by
//! block ([`Sponge::next_block`], [`Sponge::next_step`],
//! [`Sponge::absorb_slot`], [`Sponge::absorb_frame`]; §4).

#![cfg_attr(test, allow(clippy::disallowed_methods, reason = "unit tests may zip unequal lengths; library code may not (clippy.toml)"))]

use morps_field::{ELEM_BYTES, ZipEq};

// The sponge keeps its state as Keccak lanes (little-endian by definition)
// and views them as bytes in place, which needs a little-endian target.
#[cfg(target_endian = "big")]
compile_error!("morps-hash assumes a little-endian target (Keccak lanes are LE)");

/// Sponge width in bytes (Keccak-f\[1600\]).
pub const WIDTH: usize = 200;
/// Duplex rate in bytes (1088 bits). Capacity is `WIDTH - RATE` = 512 bits.
pub const RATE: usize = 136;

/// Payload bytes a [`Framed`] hash places in one rate block: sixteen of
/// the rate's seventeen lanes, item-aligned from slot 0 of block 0.
pub const MESSAGE_RATE: usize = 128;

/// The side channel in each rate block: lane 16, rate bytes
/// `[MESSAGE_RATE, RATE)`. It carries no payload — the domain tag on
/// block 0, a salt half on blocks `B−3` and `B−2` of a salted leaf, the
/// `pad10*1` bytes on the closing block, zeros everywhere else.
pub const SIDE_BYTES: usize = RATE - MESSAGE_RATE;

/// Bytes of salt a hiding Merkle leaf carries in the side channel
/// ([`Framed::with_salt`]): two 8-byte halves, so two blocks' lanes.
pub const SALT_BYTES: usize = 2 * SIDE_BYTES;

/// Payload slots in one rate block: [`MESSAGE_RATE`] / [`ELEM_BYTES`] = 8, one
/// element a slot; every item the live transcript absorbs starts on one
/// (`docs/hash-function.md` §4).
pub const SLOTS: usize = MESSAGE_RATE / ELEM_BYTES;

/// **Bytes a squeeze reads from one permutation**: rate bytes `[0, 32)`,
/// the digest pair (two 16-byte challenges, lanes 0–3). A run that needs
/// more closes an empty run and permutes ([`Sponge::squeeze`]), so every
/// 32 squeezed bytes are a stock `SHA3-256` digest of a reconstructible
/// string (`docs/hash-function.md` §4 rule 5, `docs/hash-layout.md` §1).
/// The sponge has no uncapped (XOF) read.
pub const SQUEEZE_RATE: usize = 32;

/// **The accumulator's tag**: the slot tag map's entry for the two-slot item
/// that opens every call of the transcript's chain after the first, the
/// previous call's digest (`docs/hash-function.md` §4).
pub const TAG_CHAIN: u8 = 0x16;

/// Payload slots the accumulator takes at the head of a chained call.
pub const CHAIN_SLOTS: usize = SQUEEZE_RATE / ELEM_BYTES;

const _: () = assert!(SQUEEZE_RATE == std::mem::size_of::<Digest>());
const _: () = assert!(SQUEEZE_RATE.is_multiple_of(ELEM_BYTES), "a challenge never straddles the digest pair");

/// **The floor on a salted message's block count.** The salt's halves
/// need two lanes strictly between block 0's (the tag) and the closing
/// block's (the padding): `B−3` and `B−2`, distinct from block 0 exactly
/// when `B ≥ 4`. A salted message shorter than 385 payload bytes is
/// zero-extended to four blocks ([`salted_permutations`]); above 384 the
/// salt costs no block.
pub const MIN_SALTED_BLOCKS: usize = 4;

pub mod batch;
pub mod grind;
pub mod merkle;
pub mod prg;

/// Domain tags: byte 128 of a **fresh** sponge message's first block
/// (block 0's side lane, see [`Framed`]), so a digest produced in one
/// context can never be reinterpreted as another.
///
/// Disjoint from the transcript's framing tags (`0x01..=0x03`,
/// `0x04..=0x0F` and `0x30..=0x3F`, registered in
/// `morps_core::channel::Tag`); a transcript's first absorbed byte is its
/// label's `0x03`.
pub mod domain {
    /// Merkle leaf: `hash_leaf`, payload the symbols
    /// (no length prefix; see [`Framed`](crate::Framed) on lengths).
    pub const MERKLE_LEAF: u8 = 0x10;
    /// Merkle interior node: [`hash_node`](crate::hash_node), payload
    /// `left ‖ right` from byte 0.
    pub const MERKLE_NODE: u8 = 0x11;
    /// Merkle cap digest: `hash_cap`, payload the
    /// cap entries.
    pub const MERKLE_CAP: u8 = 0x12;
    /// The prover's PRG: the key message of every
    /// [`prg::PrgStream`](crate::prg::PrgStream) and every
    /// [`prg::ProverSeed::child`](crate::prg::ProverSeed::child), payload
    /// `seed ‖ kind ‖ index ‖ len ‖ label`. Never absorbed by a verifier.
    pub const PROVER_PRG: u8 = 0x13;
    /// An application's hashes (`docs/business-logic.md` §5): every hash of
    /// the application class, payload the application's 128 bytes.
    pub const APPLICATION: u8 = 0x14;
    /// A family's key (`docs/family-key.md` §3): payload a family
    /// manifest's whole bytes, its count fixing its length.
    pub const FAMILY: u8 = 0x15;
    // `0x16` is `TAG_CHAIN`, the transcript's accumulator: never assign it.
    /// An application's never-proven hashes (`docs/hash-function.md` §5):
    /// reserved for an application, payload `len_le64 ‖ data`, computed by the application outside any relation.
    /// No MORPS crate hashes under it.
    pub const UNPROVEN: u8 = 0x17;
    // `0x20` is reserved: never assign it.
}

/// Permutation counter (feature `testing` only): every Keccak
/// evaluation in the process, prover and verifier alike ([`perm_count`]).
/// Sharded into cache-line-padded per-thread counters so the hot path's add
/// is uncontended. A build without the feature has no counter and no
/// `perm_count`, so nothing can read a count that was never taken.
#[cfg(feature = "testing")]
mod count {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    const SHARDS: usize = 64;

    #[repr(align(128))]
    struct Shard(AtomicU64);

    static PERM_COUNT: [Shard; SHARDS] = [const { Shard(AtomicU64::new(0)) }; SHARDS];
    static NEXT_SHARD: AtomicU64 = AtomicU64::new(0);

    thread_local! {
        static MY_SHARD: usize = (NEXT_SHARD.fetch_add(1, Relaxed) as usize) % SHARDS;
    }

    /// Count `n` permutations: one per [`permute_lanes`](crate::permute_lanes),
    /// two per pair, a piece's attempts at once for the grind's kernel.
    #[inline]
    pub(crate) fn add_perm_count(n: u64) {
        let shard = MY_SHARD.try_with(|s| *s).unwrap_or(0);
        PERM_COUNT[shard].0.fetch_add(n, Relaxed);
    }

    /// Total Keccak-f\[1600\] evaluations so far, summed over shards.
    pub fn perm_count() -> u64 {
        PERM_COUNT.iter().map(|s| s.0.load(Relaxed)).sum()
    }
}
#[cfg(feature = "testing")]
use count::add_perm_count;
#[cfg(feature = "testing")]
pub use count::perm_count;

/// Not counted without `testing`.
#[cfg(not(feature = "testing"))]
#[inline(always)]
fn add_perm_count(_: u64) {}

/// Keccak-f\[1600\] on the lane state — the only permutation implementation
/// in the stack.
///
/// Dispatches to the ARMv8.2-SHA3 backend (EOR3/RAX1/XAR/BCAX) when the
/// CPU has it, via `keccak`'s runtime `cpufeatures` probe; portable
/// otherwise.
#[inline]
pub fn permute_lanes(lanes: &mut [u64; 25]) {
    add_perm_count(1);
    keccak::f1600(lanes);
}

/// [`permute_lanes`] on two states at once ([`batch::permute_pair`]):
/// counted as two permutations.
#[inline]
fn permute_lanes_pair(a: &mut [u64; 25], b: &mut [u64; 25]) {
    add_perm_count(2);
    batch::permute_pair(a, b);
}

/// **The shaping sponge's permutation** ([`Sponge::shaping`]): a
/// SplitMix64 chain around the 25 lanes, starting from the last. A cheap
/// bijection that moves every lane; not a hash, and not counted.
fn shape_mix(lanes: &mut [u64; 25]) {
    let mut c = lanes[24];
    for l in lanes.iter_mut() {
        let mut z = (*l ^ c).wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        c = z ^ (z >> 31);
        *l = c;
    }
}

/// [`permute_lanes`] on a 200-byte little-endian state, for callers holding
/// bytes.
#[inline]
pub fn permute(state: &mut [u8; WIDTH]) {
    let lanes = unsafe { &mut *(state.as_mut_ptr() as *mut [u64; 25]) };
    permute_lanes(lanes);
}

/// **What a sponge tells of each permutation it runs**, its lanes before
/// and after (`docs/setup-phase.md` §3.2): `()` nothing,
/// [`Record`] both.
pub trait PermSink {
    /// The lanes about to be permuted.
    #[inline(always)]
    fn before(&mut self, _lanes: &[u64; 25]) {}
    /// The lanes just permuted.
    #[inline(always)]
    fn after(&mut self, _lanes: &[u64; 25]) {}
}

impl PermSink for () {}

impl<S: PermSink + ?Sized> PermSink for &mut S {
    #[inline(always)]
    fn before(&mut self, lanes: &[u64; 25]) {
        (**self).before(lanes);
    }
    #[inline(always)]
    fn after(&mut self, lanes: &[u64; 25]) {
        (**self).after(lanes);
    }
}

/// **Every permutation a sponge ran, in order**: input `j` and its image
/// `outputs[j] = Keccak-f(inputs[j])` (`docs/setup-phase.md` §3.2).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Record {
    /// The permutation inputs.
    pub inputs: Vec<[u64; 25]>,
    /// Their images.
    pub outputs: Vec<[u64; 25]>,
}

impl Record {
    /// Permutations recorded.
    pub fn len(&self) -> usize {
        self.inputs.len()
    }

    /// Whether none was.
    pub fn is_empty(&self) -> bool {
        self.inputs.is_empty()
    }
}

impl PermSink for Record {
    #[inline(always)]
    fn before(&mut self, lanes: &[u64; 25]) {
        self.inputs.push(*lanes);
    }
    #[inline(always)]
    fn after(&mut self, lanes: &[u64; 25]) {
        self.outputs.push(*lanes);
    }
}

/// **A sponge's permutation** ([`Sponge`]).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Permutation {
    /// Keccak-f\[1600\] ([`permute_lanes`]).
    Keccak,
    /// [`shape_mix`]: a sponge that only shapes a walk ([`Sponge::shaping`]).
    Shape,
}

/// The sponge (`docs/hash-function.md` §3). Framing belongs to the caller;
/// at every absorb→squeeze transition the sponge closes the pending
/// message with the SHA3 suffix `0x06` and `pad10*1`, and the first write
/// after a read begins a new call on the digest read (`begin_call`). Every
/// 32 squeezed bytes are therefore a stock SHA3-256 of one call's string
/// (`padded_duplex_challenges_are_sha3`).
#[derive(Clone)]
pub struct Sponge<O: PermSink = ()> {
    /// State as Keccak lanes; byte access goes through [`Sponge::bytes`].
    lanes: [u64; 25],
    absorb_pos: usize,
    squeeze_pos: usize,
    /// A nonempty absorb happened since the last close — the next
    /// squeeze pads it shut first.
    pending: bool,
    /// The permutation the duplex runs.
    permutation: Permutation,
    /// What each permutation is told to ([`PermSink`]).
    sink: O,
}

impl Default for Sponge {
    fn default() -> Self {
        Self::new()
    }
}

impl Sponge {
    /// A fresh all-zero sponge.
    pub fn new() -> Self {
        Self { lanes: [0u64; 25], absorb_pos: 0, squeeze_pos: RATE, pending: false, permutation: Permutation::Keccak, sink: () }
    }

    /// **A sponge that only shapes a walk**: the same duplex (positions,
    /// padding, squeeze schedule) over `shape_mix` in place of
    /// Keccak-f\[1600\]. Not a hash, and never counted by `perm_count`.
    /// For a walk whose outcome depends on the transcript's shape alone and
    /// reads its challenges only as generic values, such as a level's shape
    /// (`morps_core::transcript`'s `Transcript::shaping`).
    pub fn shaping() -> Self {
        Self { permutation: Permutation::Shape, ..Self::new() }
    }

    /// Continue from a sponge state (e.g. [`Sponge::into_state`]'s);
    /// positions start as a fresh block, matching a ratcheted sponge.
    pub fn from_state(state: [u8; WIDTH]) -> Self {
        let mut s = Self::new();
        s.bytes().copy_from_slice(&state);
        s
    }
}

impl<O: PermSink> Sponge<O> {
    /// This sponge, its permutations told to `sink` from here on.
    pub fn with_sink<P: PermSink>(self, sink: P) -> Sponge<P> {
        let Self { lanes, absorb_pos, squeeze_pos, pending, permutation, sink: _ } = self;
        Sponge { lanes, absorb_pos, squeeze_pos, pending, permutation, sink }
    }

    /// Its sink.
    pub fn sink_mut(&mut self) -> &mut O {
        &mut self.sink
    }

    /// Run the permutation on the state, its sink told.
    #[inline(always)]
    fn permute(&mut self) {
        self.sink.before(&self.lanes);
        match self.permutation {
            Permutation::Keccak => permute_lanes(&mut self.lanes),
            Permutation::Shape => shape_mix(&mut self.lanes),
        }
        self.sink.after(&self.lanes);
    }

    /// The state as bytes (the lanes' own little-endian encoding).
    #[inline]
    fn bytes(&mut self) -> &mut [u8; WIDTH] {
        // SAFETY: `[u64; 25]` is exactly WIDTH = 200 initialized bytes and
        // is 8-aligned, so reborrowing it as `[u8; 200]` is in-bounds and
        // correctly aligned; little-endianness is enforced above.
        unsafe { &mut *(self.lanes.as_mut_ptr() as *mut [u8; WIDTH]) }
    }

    /// **The lanes the next squeeze permutes**, its close applied
    /// ([`close_mask`] at the absorb position), when that permutation is the
    /// squeeze's first: a Keccak sponge with a pending run that does not
    /// fill the rate. `None` otherwise (a shaping sponge, nothing pending, a
    /// full rate whose close permutes first).
    pub fn squeeze_input(&self) -> Option<[u64; 25]> {
        if self.permutation == Permutation::Shape || !self.pending || self.absorb_pos >= RATE {
            return None;
        }
        let mut lanes = self.lanes;
        for (l, m) in lanes.iter_mut().zip_eq(close_mask(self.absorb_pos)) {
            *l ^= m;
        }
        Some(lanes)
    }

    /// Hand the sponge back: flush any pending absorption (a 1-byte
    /// squeeze, since a ratchet would discard un-permuted bytes), ratchet,
    /// return the state.
    pub fn into_state(mut self) -> [u8; WIDTH] {
        if self.absorb_pos > 0 {
            let mut flush = [0u8; 1];
            self.squeeze(&mut flush);
        }
        self.ratchet();
        *self.bytes()
    }

    /// XOR-mode absorb into the rate, permuting when it fills. The message
    /// stays open until the next squeeze pads it shut. An empty input is a
    /// no-op: it neither opens a message nor disturbs a squeeze in
    /// progress (as in the CFRG Fiat-Shamir draft).
    pub fn absorb(&mut self, input: &[u8]) {
        if !input.is_empty() {
            self.begin_call();
        }
        Self::absorb_n([self], [input]);
    }

    /// [`Sponge::absorb`] on `N` sponges **in lockstep** (one, or a Keccak
    /// pair): at the same position, with inputs of one length, every
    /// permutation falls at the same place in each, so they permute
    /// together ([`Sponge::permute_n`]). Each sponge ends as its own
    /// `absorb` would leave it.
    #[inline(always)]
    fn absorb_n<const N: usize>(mut s: [&mut Sponge<O>; N], mut x: [&[u8]; N]) {
        let len = x[0].len();
        assert!(x.iter().all(|x| x.len() == len), "a lockstep absorb takes inputs of one length");
        debug_assert!(Self::lockstep(&s));
        if len == 0 {
            return;
        }
        for t in &mut s {
            t.pending = true;
            t.squeeze_pos = RATE;
        }
        while !x[0].is_empty() {
            let pos = s[0].absorb_pos;
            if pos == RATE {
                Self::permute_n(&mut s);
            } else {
                let n = x[0].len().min(RATE - pos);
                for (t, x) in s.iter_mut().zip_eq(&mut x) {
                    let (chunk, rest) = x.split_at(n);
                    for (b, &c) in t.bytes()[pos..pos + n].iter_mut().zip_eq(chunk) {
                        *b ^= c;
                    }
                    t.absorb_pos += n;
                    *x = rest;
                }
            }
        }
    }

    /// Permute `N` lockstep sponges and reset their absorb position: one
    /// through its own permutation, a pair as Keccak-f\[1600\] on both
    /// ([`batch::permute_pair`]).
    #[inline(always)]
    fn permute_n<const N: usize>(s: &mut [&mut Sponge<O>; N]) {
        match &mut s[..] {
            [a] => a.permute(),
            [a, b] => {
                a.sink.before(&a.lanes);
                b.sink.before(&b.lanes);
                permute_lanes_pair(&mut a.lanes, &mut b.lanes);
                a.sink.after(&a.lanes);
                b.sink.after(&b.lanes);
            }
            _ => unreachable!("a lockstep run is one sponge or a pair"),
        }
        for t in s {
            t.absorb_pos = 0;
        }
    }

    /// One sponge, or Keccak sponges at one position.
    fn lockstep<const N: usize>(s: &[&mut Sponge<O>; N]) -> bool {
        N == 1 || s.iter().all(|t| t.permutation == Permutation::Keccak && t.absorb_pos == s[0].absorb_pos)
    }

    /// [`Sponge::finalize_sha3`] on `N` sponges in lockstep
    /// ([`Sponge::absorb_n`]): every close, then one permutation of all.
    #[inline(always)]
    fn finalize_n<const N: usize>(mut s: [&mut Sponge<O>; N]) -> [Digest; N] {
        debug_assert!(Self::lockstep(&s));
        if s[0].absorb_pos == RATE {
            Self::permute_n(&mut s);
        }
        // At a position below the rate, no close permutes.
        for t in &mut s {
            t.close_pending();
        }
        Self::permute_n(&mut s);
        s.map(|t| {
            t.squeeze_pos = SQUEEZE_RATE;
            let mut out = [0u8; 32];
            out.copy_from_slice(&t.bytes()[..32]);
            out
        })
    }

    /// Absorb `n` zero bytes **inside the current block** by advancing the
    /// position (XOR with zero leaves the state unchanged): [`Framed`]'s
    /// single-block zero fill. `n` must not carry the position past
    /// [`RATE`].
    #[inline(always)]
    fn absorb_zeros(&mut self, n: usize) {
        if n == 0 {
            return;
        }
        debug_assert!(self.absorb_pos + n <= RATE, "a zero run crossing a block must permute");
        self.pending = true;
        self.squeeze_pos = RATE;
        self.absorb_pos += n;
    }

    // --------------------------------- the live transcript's rate block
    //
    // The transcript (`morps_core::transcript`, the only caller) drives
    // the rate block by block (`docs/hash-function.md` §4): items into the
    // eight payload slots, framing bytes into lane 16, and the absorb
    // position parked in lane 16 so the close's `0x06` lands after the
    // block's last framing byte, never in a payload slot.

    /// **Open the next rate block of a live transcript**: permute, and
    /// park the absorb position at the head of lane 16. The caller decides
    /// when a block is full; the pending flag is left alone (a move inside
    /// an absorb run).
    pub fn next_block(&mut self) {
        self.begin_call();
        self.permute();
        self.absorb_pos = MESSAGE_RATE;
        self.squeeze_pos = RATE;
    }

    /// **Absorb one payload slot**: XOR `item` (at most [`ELEM_BYTES`]
    /// bytes, a short final chunk allowed) into payload slot `slot` of
    /// the open block.
    ///
    /// The absorb position does not move (the slot cursor is the
    /// caller's); unwritten slot bytes stay zero. Panics if `slot` or the
    /// length is out of range.
    pub fn absorb_slot(&mut self, slot: usize, item: &[u8]) {
        assert!(slot < SLOTS, "payload slot {slot} outside the block");
        assert!(item.len() <= ELEM_BYTES, "a payload slot holds at most {ELEM_BYTES} bytes");
        self.begin_call();
        self.pending = true;
        self.squeeze_pos = RATE;
        let at = slot * ELEM_BYTES;
        let bytes = self.bytes();
        for (b, &c) in bytes[at..at + item.len()].iter_mut().zip_eq(item) {
            *b ^= c;
        }
    }

    /// **Absorb framing bytes into lane 16** at offset `off` of the open
    /// block, leaving the absorb position just past them.
    ///
    /// A close writes its `0x06` at that position, so a write must not end
    /// before an earlier one did (bytes XOR, so a later write may share an
    /// earlier one's bytes: slot 7's tag-map entry). Panics past lane 16.
    pub fn absorb_frame(&mut self, off: usize, bytes: &[u8]) {
        assert!(off + bytes.len() <= SIDE_BYTES, "lane 16 holds {SIDE_BYTES} bytes");
        self.begin_call();
        let at = MESSAGE_RATE + off;
        debug_assert!(
            self.absorb_pos <= at + bytes.len() || self.absorb_pos < MESSAGE_RATE,
            "lane 16 written out of order: {} past {}",
            self.absorb_pos,
            at + bytes.len()
        );
        self.pending = true;
        self.squeeze_pos = RATE;
        let state = self.bytes();
        for (b, &c) in state[at..at + bytes.len()].iter_mut().zip_eq(bytes) {
            *b ^= c;
        }
        self.absorb_pos = at + bytes.len();
    }

    /// FIPS-202 finalization: `0x06` after the last absorbed byte, `0x80`
    /// at the block's final byte, permute, read the 256-bit digest. On a
    /// fresh sponge, `absorb` + `finalize_sha3` is SHA3-256.
    pub fn finalize_sha3(&mut self) -> Digest {
        let [d] = Self::finalize_n([self]);
        d
    }

    /// Close the pending message: SHA3 padding into the persistent state
    /// (the caller permutes).
    fn close_pending(&mut self) {
        if self.absorb_pos == RATE {
            self.permute();
            self.absorb_pos = 0;
        }
        let pos = self.absorb_pos;
        self.bytes()[pos] ^= 0x06;
        self.bytes()[RATE - 1] ^= 0x80;
        self.pending = false;
    }

    /// Squeeze, **capped at the digest** ([`SQUEEZE_RATE`]): pad the pending
    /// message shut, permute, read rate bytes `[0, 32)`. Past 32 bytes in one
    /// run it hashes **the accumulator alone** (a call on the digest read,
    /// [`TAG_CHAIN`] at byte [`MESSAGE_RATE`], closed at the byte after it),
    /// and reads `[0, 32)` of that digest.
    pub fn squeeze(&mut self, mut output: &mut [u8]) {
        if output.is_empty() {
            return;
        }
        if self.pending {
            self.close_pending();
        }
        self.absorb_pos = 0;
        while !output.is_empty() {
            if self.squeeze_pos >= SQUEEZE_RATE {
                if self.squeeze_pos == SQUEEZE_RATE {
                    self.begin_call();
                    self.close_pending();
                }
                self.squeeze_pos = 0;
                self.permute();
            }
            let n = output.len().min(SQUEEZE_RATE - self.squeeze_pos);
            let (chunk, rest) = output.split_at_mut(n);
            let pos = self.squeeze_pos;
            chunk.copy_from_slice(&self.bytes()[pos..pos + n]);
            self.squeeze_pos += n;
            output = rest;
        }
    }

    /// **Begin the next call of the chain** (`docs/hash-function.md`
    /// §3–§4), when the state has been read: a fresh sponge whose first two
    /// payload slots hold the digest just read, the accumulator, under
    /// [`TAG_CHAIN`] at the head of lane 16. A no-op on a state not read
    /// (`squeeze_pos == RATE`): the first call, or a block inside one.
    fn begin_call(&mut self) {
        if self.squeeze_pos == RATE {
            return;
        }
        let bytes = self.bytes();
        bytes[SQUEEZE_RATE..].fill(0);
        bytes[MESSAGE_RATE] = TAG_CHAIN;
        self.absorb_pos = MESSAGE_RATE + 1;
        self.squeeze_pos = RATE;
        self.pending = true;
    }

    /// **End a step and begin the next** inside one absorb run: close the
    /// call, permute, and chain its digest into a new one. A run longer than
    /// a step's slots is cut this way.
    pub fn next_step(&mut self) {
        self.close_pending();
        self.permute();
        self.squeeze_pos = 0;
        self.begin_call();
    }

    /// One-way ratchet: zero the rate, permute. Discards any pending
    /// un-squeezed absorption — [`Sponge::into_state`] flushes first.
    pub fn ratchet(&mut self) {
        self.absorb_pos = RATE;
        self.squeeze_pos = RATE;
        self.pending = false;
        self.bytes()[..RATE].fill(0);
        self.permute();
    }
}

/// **The XOR a run's close applies** to the lanes when the run ends at rate
/// byte `pos < RATE`: the SHA3 suffix `0x06` at `pos` and `pad10*1`'s
/// `0x80` at `RATE − 1` (one byte `0x86` when they meet). The bytes
/// [`Sponge`]'s squeeze writes when it closes a pending run.
pub fn close_mask(pos: usize) -> [u64; 25] {
    assert!(pos < RATE, "a close at byte {pos} is past the rate");
    let mut lanes = [0u64; 25];
    lanes[pos / 8] ^= 0x06 << (8 * (pos % 8));
    lanes[(RATE - 1) / 8] ^= 0x80 << (8 * ((RATE - 1) % 8));
    lanes
}

/// A 256-bit digest.
pub type Digest = [u8; 32];

/// Bits of one [`Digest`].
pub const DIGEST_BITS: usize = 8 * std::mem::size_of::<Digest>();

// ------------------------------------------------ the fresh-sponge format

/// **The one implementation of the fresh-sponge message format**
/// (`docs/hash-function.md` §4.1, normative): the digest is stock `SHA3-256` of
/// [`framed`]`(tag, payload, salt)`. The side lanes key off the
/// **cumulative payload position**, so a streamed message and the same
/// bytes in one call absorb identically.
///
/// Within a single block, a payload and its zero-extension hash equal (the
/// fill to byte 128 makes them one string); `pad10*1` separates lengths
/// only from two blocks up. A caller whose payload length is data rather
/// than fixed by the shape must absorb the length.
///
/// `#[inline(always)]` throughout, so a caller's position arithmetic
/// folds to constants.
pub struct Framed<O: PermSink = ()> {
    sponge: Sponge<O>,
    /// The domain tag, written into block 0's side lane when the payload
    /// leaves block 0, or at [`Framed::finish`] on a single-block hash.
    tag: u8,
    /// Payload bytes absorbed so far.
    pos: usize,
    /// A scheduled salt and the block count it was scheduled against
    /// ([`Framed::with_salt`]).
    salt: Option<([u8; SALT_BYTES], usize)>,
}

impl Framed {
    /// Open a fresh sponge under domain `tag`; nothing is absorbed yet.
    #[inline(always)]
    pub fn new(tag: u8) -> Self {
        Self::new_in(tag, ())
    }
}

impl<O: PermSink> Framed<O> {
    /// [`Framed::new`], its permutations told to `sink`.
    #[inline(always)]
    pub fn new_in(tag: u8, sink: O) -> Self {
        Self { sponge: Sponge::new().with_sink(sink), tag, pos: 0, salt: None }
    }

    /// Schedule `salt`, if any, at the **end** of the side channel of a message of
    /// `payload_len` payload bytes: halves in the lanes of blocks `B−3`
    /// and `B−2`, `B` = [`salted_permutations`]`(payload_len)` (the length
    /// is needed up front because the placement is relative to the end).
    /// [`Framed::finish`] panics if the absorbed length gives a different
    /// block count.
    #[inline(always)]
    pub fn with_salt(mut self, salt: Option<&[u8; SALT_BYTES]>, payload_len: usize) -> Self {
        self.salt = salt.map(|s| (*s, salted_permutations(payload_len) as usize));
        self
    }

    /// Blocks this message absorbs as: the scheduled count when salted,
    /// else the payload's own so far.
    #[inline(always)]
    fn blocks(&self) -> usize {
        self.blocks_for(self.pos)
    }

    /// [`Framed::blocks`] for a payload length not yet absorbed.
    #[inline(always)]
    fn blocks_for(&self, payload_len: usize) -> usize {
        match &self.salt {
            Some((_, b)) => *b,
            None => hash_permutations(payload_len) as usize,
        }
    }

    /// The side lane of block `b`, which is **not** the closing block.
    #[inline(always)]
    fn side(&self, b: usize) -> [u8; SIDE_BYTES] {
        let mut lane = [0u8; SIDE_BYTES];
        if b == 0 {
            lane[0] = self.tag;
            return lane;
        }
        if let Some((salt, blocks)) = &self.salt {
            if b + 3 == *blocks {
                lane.copy_from_slice(&salt[..SIDE_BYTES]);
            } else if b + 2 == *blocks {
                lane.copy_from_slice(&salt[SIDE_BYTES..]);
            }
        }
        lane
    }

    /// Absorb the next part of the payload. A block's side lane is written
    /// once the payload crosses into the next block (the closing block's
    /// lane belongs to [`Sponge::finalize_sha3`]).
    #[inline(always)]
    pub fn absorb(&mut self, data: &[u8]) {
        Self::absorb_n([self], [data]);
    }

    /// FIPS-202-finalize. A **single-block** hash zero-fills to byte 128
    /// and writes the tag there (`0x06` then lands at 129); a
    /// **multi-block** hash's closing lane is padding alone. Panics if a
    /// salt was scheduled against a length of a different block count.
    #[inline(always)]
    pub fn finish(mut self) -> Digest {
        let [d] = Self::finish_n([&mut self]);
        d
    }

    /// [`Framed::finish`], handing back the finalized sponge rather than
    /// its digest (rate bytes `[0, 32)` are the digest): the key state
    /// [`prg::PrgStream`] squeezes from.
    #[inline(always)]
    fn finish_sponge(mut self) -> Sponge<O> {
        Self::finish_n([&mut self]);
        self.sponge
    }

    /// [`Framed::absorb`] on two messages **in lockstep**: at one payload
    /// position, parts of one length, so their block boundaries coincide and
    /// every permutation pairs ([`batch::permute_pair`]). The side lanes stay
    /// each message's own (two salts differ; their placement does not). Each
    /// message ends as its own `absorb` would leave it.
    #[inline(always)]
    pub fn absorb_pair(a: &mut Self, b: &mut Self, x: &[u8], y: &[u8]) {
        Self::absorb_n([a, b], [x, y]);
    }

    /// [`Framed::finish`] on two messages in lockstep
    /// ([`Framed::absorb_pair`]): the digests their own `finish` gives.
    /// Panics as `finish` does, and if their block counts differ.
    #[inline(always)]
    pub fn finish_pair(mut a: Self, mut b: Self) -> [Digest; 2] {
        Self::finish_n([&mut a, &mut b])
    }

    /// The sponges of `N` lockstep messages.
    #[inline(always)]
    fn sponges<'a, const N: usize>(f: &'a mut [&mut Self; N]) -> [&'a mut Sponge<O>; N] {
        f.each_mut().map(|g| &mut g.sponge)
    }

    /// [`Framed::absorb`] on `N` messages in lockstep (one, or a pair).
    #[inline(always)]
    fn absorb_n<const N: usize>(mut f: [&mut Self; N], mut x: [&[u8]; N]) {
        let len = x[0].len();
        assert!(x.iter().all(|x| x.len() == len), "a lockstep absorb takes parts of one length");
        let pos = f[0].pos;
        assert!(f.iter().all(|g| g.pos == pos), "a lockstep absorb takes messages at one position");
        while !x[0].is_empty() {
            let off = f[0].pos % MESSAGE_RATE;
            if off == 0 && f[0].pos > 0 {
                // A full block of payload is behind us and more is
                // coming, so that block is not the closing one: its side
                // lane is ours to write.
                let block = f[0].pos / MESSAGE_RATE - 1;
                let lanes = f.each_ref().map(|g| g.side(block));
                Sponge::absorb_n(Self::sponges(&mut f), lanes.each_ref().map(|l| &l[..]));
            }
            let n = x[0].len().min(MESSAGE_RATE - off);
            Sponge::absorb_n(Self::sponges(&mut f), x.map(|x| &x[..n]));
            for g in &mut f {
                g.pos += n;
            }
            x = x.map(|x| &x[n..]);
        }
    }

    /// [`Framed::finish`] on `N` messages in lockstep, each sponge left
    /// finalized.
    #[inline(always)]
    fn finish_n<const N: usize>(mut fs: [&mut Self; N]) -> [Digest; N] {
        for g in &fs {
            if let Some((_, blocks)) = &g.salt {
                assert_eq!(salted_permutations(g.pos) as usize, *blocks, "the salt was scheduled against a different length");
            }
        }
        let blocks = fs[0].blocks();
        assert!(fs.iter().all(|g| g.blocks() == blocks), "a lockstep finish takes messages of one block count");
        let pos = fs[0].pos;
        assert!(fs.iter().all(|g| g.pos == pos), "a lockstep finish takes messages at one position");
        if blocks == 1 {
            let tags = fs.each_ref().map(|g| [g.tag]);
            for g in &mut fs {
                g.sponge.absorb_zeros(MESSAGE_RATE - g.pos);
            }
            Sponge::absorb_n(Self::sponges(&mut fs), tags.each_ref().map(|t| &t[..]));
        } else {
            // A salted message below the floor is zero-extended until the
            // closing block is block `B−1` ([`MIN_SALTED_BLOCKS`]); absorbing
            // the zeros through [`Framed::absorb`] emits the side lanes.
            let target = (blocks - 1) * MESSAGE_RATE;
            while fs[0].pos < target {
                let zeros = [0u8; MESSAGE_RATE];
                let n = (target - fs[0].pos).min(MESSAGE_RATE);
                Self::absorb_n(fs.each_mut().map(|g| &mut **g), [&zeros[..n]; N]);
            }
            if fs[0].pos == target {
                // The closing block holds no payload, so nothing has yet
                // asked for the previous block's side lane. Write it, or
                // the padding would close block `B−2` and the message would
                // be a block short.
                let lanes = fs.each_ref().map(|g| g.side(blocks - 2));
                Sponge::absorb_n(Self::sponges(&mut fs), lanes.each_ref().map(|l| &l[..]));
            }
        }
        Sponge::finalize_n(Self::sponges(&mut fs))
    }
}

/// **The byte string a fresh-sponge hash's digest is stock `SHA3-256`
/// of** ([`Framed`]'s absorb, materialized): per block 128 payload bytes
/// then its 8 side bytes, except the closing block, which contributes its
/// payload tail alone; a single-block message is zero-filled to byte 128
/// and ends with the tag. `sha3_256(&framed(tag, payload, salt))`
/// reproduces any wrapper below.
pub fn framed(tag: u8, payload: &[u8], salt: Option<&[u8; SALT_BYTES]>) -> Vec<u8> {
    let f = Framed::new(tag).with_salt(salt, payload.len());
    let blocks = f.blocks_for(payload.len());
    let mut out = Vec::with_capacity(blocks * RATE);
    for b in 0..blocks {
        let lo = (b * MESSAGE_RATE).min(payload.len());
        let hi = (b * MESSAGE_RATE + MESSAGE_RATE).min(payload.len());
        out.extend_from_slice(&payload[lo..hi]);
        if b + 1 < blocks {
            // Zero-fill this block's payload region (only a
            // zero-extended salted message ever has one to fill) and
            // write its side lane.
            out.resize(b * RATE + MESSAGE_RATE, 0);
            out.extend_from_slice(&f.side(b));
        }
    }
    if blocks == 1 {
        out.resize(MESSAGE_RATE, 0);
        out.push(tag);
    }
    out
}

/// **The rate blocks a fresh-sponge hash absorbs**, one a permutation:
/// [`framed`] closed by FIPS-202's `0x06` and `pad10*1`, so XORing them in
/// and permuting after each ends at [`Framed`]'s digest. What
/// `morps_iop::keccak::sponge` lays out as a hash's permutation inputs.
pub fn rate_blocks(tag: u8, payload: &[u8], salt: Option<&[u8; SALT_BYTES]>) -> Vec<[u8; RATE]> {
    let s = framed(tag, payload, salt);
    // The closing block's share of the string is under a block, so it
    // always opens one more block.
    let mut out = vec![[0u8; RATE]; s.len() / RATE + 1];
    for (j, chunk) in s.chunks(RATE).enumerate() {
        out[j][..chunk.len()].copy_from_slice(chunk);
    }
    let last = out.last_mut().expect("at least one block");
    last[s.len() % RATE] ^= 0x06;
    last[RATE - 1] ^= 0x80;
    out
}

/// FIPS-202 SHA3-256 of `data` — the **raw** compatibility entry. It is
/// not [`Framed`]: no tag, no side channel, no domain separation.
pub fn sha3_256(data: &[u8]) -> Digest {
    let mut s = Sponge::new();
    s.absorb(data);
    s.finalize_sha3()
}

/// Merkle leaf hash: [`Framed`] under [`domain::MERKLE_LEAF`] over
/// `data`, with no salt and no length prefix (see [`Framed`] on lengths).
#[cfg(any(test, feature = "testing"))]
pub fn hash_leaf(data: &[u8]) -> Digest {
    let mut f = Framed::new(domain::MERKLE_LEAF);
    f.absorb(data);
    f.finish()
}

/// [`hash_leaf`] with a **hiding** salt in the side channel
/// ([`Framed::with_salt`]): the same block count as the plain leaf from
/// [`MIN_SALTED_BLOCKS`] up. The hiding zk-Ligero column leaf
/// (`morps_pcs::ligero`).
#[cfg(any(test, feature = "testing"))]
pub fn hash_leaf_salted(salt: &[u8; SALT_BYTES], data: &[u8]) -> Digest {
    let mut f = Framed::new(domain::MERKLE_LEAF).with_salt(Some(salt), data.len());
    f.absorb(data);
    f.finish()
}

/// Merkle interior node: [`Framed`] under [`domain::MERKLE_NODE`] over
/// `left ‖ right`. Fixed 64-byte payload, one permutation.
pub fn hash_node(left: &Digest, right: &Digest) -> Digest {
    let mut f = Framed::new(domain::MERKLE_NODE);
    f.absorb(left);
    f.absorb(right);
    f.finish()
}

/// Two [`hash_node`]s at once: `[hash_node(l0, r0), hash_node(l1, r1)]`,
/// one paired permutation ([`Framed::absorb_pair`]).
pub fn hash_node_pair(l0: &Digest, r0: &Digest, l1: &Digest, r1: &Digest) -> [Digest; 2] {
    let (mut a, mut b) = (Framed::new(domain::MERKLE_NODE), Framed::new(domain::MERKLE_NODE));
    Framed::absorb_pair(&mut a, &mut b, l0, l1);
    Framed::absorb_pair(&mut a, &mut b, r0, r1);
    Framed::finish_pair(a, b)
}

/// Cap digest: [`Framed`] under [`domain::MERKLE_CAP`] over the entries,
/// one flat absorb.
#[cfg(any(test, feature = "testing"))]
pub fn hash_cap(cap: &[Digest]) -> Digest {
    let mut f = Framed::new(domain::MERKLE_CAP);
    // SAFETY: `Digest` is `[u8; 32]`, so `cap` is exactly `32·len`
    // initialized, contiguous, unpadded bytes.
    let bytes: &[u8] = unsafe { core::slice::from_raw_parts(cap.as_ptr() as *const u8, cap.len() * 32) };
    f.absorb(bytes);
    f.finish()
}

/// Permutations a fresh-sponge hash of `payload_len` payload bytes
/// costs: `max(1, ⌈payload_len / MESSAGE_RATE⌉)`.
///
/// **`payload_len` is payload alone** (`left ‖ right`, the cap entries, a
/// leaf's symbols), the convention `morps_iop::keccak::sponge::Salt::blocks`
/// shares; the tag, salt and padding ride lane 16. Checked against the
/// live counter by `permutation_counts_match_the_model`.
pub fn hash_permutations(payload_len: usize) -> u64 {
    payload_len.div_ceil(MESSAGE_RATE).max(1) as u64
}

/// [`hash_permutations`] for a **salted** message: floored at
/// [`MIN_SALTED_BLOCKS`] so two free side lanes exist for the salt
/// (equal to [`hash_permutations`] above 384 payload bytes).
pub fn salted_permutations(payload_len: usize) -> u64 {
    hash_permutations(payload_len).max(MIN_SALTED_BLOCKS as u64)
}

/// [`PERM_COUNT`] is process-global, so a test measuring a DELTA needs
/// exclusive use of it (write lock) while every other permuting test —
/// the merkle module's included, which is why this lives at crate level —
/// takes a read lock. Poisoning is deliberately ignored: one failing
/// test must not cascade into lock panics across the suite.
#[cfg(test)]
pub(crate) static PERM_TEST_LOCK: std::sync::RwLock<()> = std::sync::RwLock::new(());

#[cfg(test)]
pub(crate) fn perm_test_read() -> std::sync::RwLockReadGuard<'static, ()> {
    PERM_TEST_LOCK.read().unwrap_or_else(|p| p.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The published Keccak-f[1600] value for the all-zero state.
    #[test]
    fn permutation_kat() {
        let _serial = crate::perm_test_read();
        let mut lanes = [0u64; 25];
        permute_lanes(&mut lanes);
        assert_eq!(lanes[0], 0xF1258F7940E1DDE7);
        assert_eq!(lanes[24], 0xEAF1FF7B5CECA249);
        // The byte-state entry point agrees.
        let mut st = [0u8; WIDTH];
        permute(&mut st);
        assert_eq!(u64::from_le_bytes(st[0..8].try_into().unwrap()), lanes[0]);
    }

    /// The absorbed string of a domain's payload parts, built by hand
    /// from the *rule* rather than from [`framed`]: payload 128 bytes a
    /// block, each non-closing block followed by its side lane, a
    /// single block zero-filled to 128 and ending with the tag.
    fn by_hand(domain: u8, payload: &[&[u8]], salt: Option<&[u8; SALT_BYTES]>) -> Vec<u8> {
        let mut m = Vec::new();
        for p in payload {
            m.extend_from_slice(p);
        }
        let mut blocks = m.len().div_ceil(MESSAGE_RATE).max(1);
        if salt.is_some() {
            blocks = blocks.max(MIN_SALTED_BLOCKS);
        }
        let mut out = Vec::new();
        for b in 0..blocks {
            let lo = (b * MESSAGE_RATE).min(m.len());
            let hi = (lo + MESSAGE_RATE).min(m.len());
            out.extend_from_slice(&m[lo..hi]);
            if b + 1 == blocks {
                break;
            }
            out.resize(b * RATE + MESSAGE_RATE, 0);
            let mut lane = [0u8; SIDE_BYTES];
            if b == 0 {
                lane[0] = domain;
            }
            if let Some(s) = salt {
                if b + 3 == blocks {
                    lane.copy_from_slice(&s[..SIDE_BYTES]);
                } else if b + 2 == blocks {
                    lane.copy_from_slice(&s[SIDE_BYTES..]);
                }
            }
            out.extend_from_slice(&lane);
        }
        if blocks == 1 {
            out.resize(MESSAGE_RATE, 0);
            out.push(domain);
        }
        out
    }

    /// The digest a bare Keccak sponge reaches over `blocks`: each XORed
    /// into the rate, then permuted.
    fn over_blocks(blocks: &[[u8; RATE]]) -> Digest {
        let mut st = [0u8; WIDTH];
        for b in blocks {
            for (s, x) in st.iter_mut().zip(b) {
                *s ^= x;
            }
            permute(&mut st);
        }
        st[..32].try_into().unwrap()
    }

    /// Every fresh-sponge digest is FIPS-202 SHA3-256 of the byte string
    /// the format describes — the payload at 128 bytes a block, the
    /// side lanes between: pinned against the stock `sha3` crate across
    /// block boundaries, and the raw entry against the published
    /// SHA3-256("") vector so the pin does not rest on one crate.
    ///
    /// The string is built here from the rule ([`by_hand`]) rather than
    /// with [`framed`], so the test compares the hashers against the
    /// format and not against a second call into the same code.
    #[test]
    fn fresh_sponge_hashes_are_fips202() {
        use sha3::{Digest as _, Sha3_256};
        let _serial = crate::perm_test_read();
        let stock = |m: &[u8]| -> Digest { Sha3_256::digest(m).into() };
        assert_eq!(
            sha3_256(b""),
            [
                0xa7, 0xff, 0xc6, 0xf8, 0xbf, 0x1e, 0xd7, 0x66, 0x51, 0xc1, 0x47, 0x56, 0xa0, 0x61, 0xd6, 0x62, 0xf5, 0x80, 0xff, 0x4d, 0xe4, 0x3b, 0x49, 0xfa,
                0x82, 0xd8, 0x0a, 0x4b, 0x80, 0xf8, 0x43, 0x4a,
            ],
            "published SHA3-256 empty-message vector"
        );
        // Lengths spanning every boundary the format has: the payload
        // rate (128 bytes is a full block), the raw rate, and multiples
        // of both.
        for len in [0usize, 1, 127, 128, 129, 134, 135, 136, 137, 255, 256, 257, 271, 300, 4096] {
            let data: Vec<u8> = (0..len).map(|i| (i * 7 + 5) as u8).collect();
            assert_eq!(sha3_256(&data), stock(&data), "sha3_256 len {len}");
            let want = by_hand(domain::MERKLE_LEAF, &[&data], None);
            assert_eq!(framed(domain::MERKLE_LEAF, &data, None), want, "framed len {len}");
            assert_eq!(hash_leaf(&data), stock(&want), "leaf len {len}");
            let blocks = rate_blocks(domain::MERKLE_LEAF, &data, None);
            assert_eq!(blocks.len() as u64, hash_permutations(len), "blocks len {len}");
            assert_eq!(over_blocks(&blocks), stock(&want), "blocks len {len}");
        }
        let (l, r) = ([7u8; 32], [9u8; 32]);
        assert_eq!(hash_node(&l, &r), stock(&by_hand(domain::MERKLE_NODE, &[&l, &r], None)));
        assert_eq!(hash_cap(&[l, r]), stock(&by_hand(domain::MERKLE_CAP, &[&l, &r], None)));

        // **The salted leaf**, at the four-block minimum and above it.
        let salt: [u8; SALT_BYTES] = std::array::from_fn(|i| (0xA0 + i) as u8);
        for len in [3 * MESSAGE_RATE + 1, 8 * MESSAGE_RATE, 1000] {
            let data: Vec<u8> = (0..len).map(|i| (i * 11 + 3) as u8).collect();
            let want = by_hand(domain::MERKLE_LEAF, &[&data], Some(&salt));
            assert_eq!(framed(domain::MERKLE_LEAF, &data, Some(&salt)), want, "salted {len}");
            assert_eq!(hash_leaf_salted(&salt, &data), stock(&want), "salted leaf {len}");
            let blocks = rate_blocks(domain::MERKLE_LEAF, &data, Some(&salt));
            assert_eq!(blocks.len() as u64, salted_permutations(len), "salted blocks {len}");
            assert_eq!(over_blocks(&blocks), stock(&want), "salted blocks {len}");
            // And it is not the plain leaf of the same data.
            assert_ne!(hash_leaf_salted(&salt, &data), hash_leaf(&data), "salt {len}");
        }
    }

    /// **The format, byte by byte.** The payload starts at byte 0 of
    /// block 0; block 0's side lane is the tag and seven zeros; a
    /// single short block is zero-filled to 128 with the tag at 128 and
    /// `0x06` at 129; every other interior lane is zero; and a salted
    /// leaf's halves sit in blocks `B−3` and `B−2`.
    #[test]
    fn the_absorbed_string_is_the_layout_it_claims() {
        // A single short block: zero-filled to 128, the tag there, and
        // the string ends — so SHA3's own `0x06` lands at 129 alone.
        let s = framed(0x11, &[1u8; 5], None);
        assert_eq!(s.len(), MESSAGE_RATE + 1);
        assert_eq!(&s[..5], &[1u8; 5]);
        assert!(s[5..MESSAGE_RATE].iter().all(|&b| b == 0), "the fill is zero");
        assert_eq!(s[MESSAGE_RATE], 0x11, "the tag sits at byte 128");

        // A single FULL block: no fill, tag still at 128.
        let s = framed(0x11, &[2u8; MESSAGE_RATE], None);
        assert_eq!(s.len(), MESSAGE_RATE + 1);
        assert_eq!(s[MESSAGE_RATE], 0x11);

        // Multi-block: block 0's lane is the tag, the interior lanes are
        // zero, and the closing block contributes its tail alone.
        let msg: Vec<u8> = (0..5 * MESSAGE_RATE).map(|i| (i % 251 + 1) as u8).collect();
        let s = framed(0x12, &msg, None);
        assert_eq!(s.len(), 4 * RATE + MESSAGE_RATE, "four full blocks and a closing tail");
        assert_eq!(s[MESSAGE_RATE], 0x12, "block 0's lane opens with the tag");
        assert!(s[MESSAGE_RATE + 1..RATE].iter().all(|&b| b == 0), "and is zero after it");
        for b in 1..4 {
            assert!(s[b * RATE + MESSAGE_RATE..(b + 1) * RATE].iter().all(|&x| x == 0), "block {b}: an interior lane is not zero");
        }

        // The salt at the END of the side channel: blocks B−3 and B−2.
        let salt: [u8; SALT_BYTES] = std::array::from_fn(|i| (0xA0 + i) as u8);
        let s = framed(0x10, &msg, Some(&salt));
        let lane = |b: usize| &s[b * RATE + MESSAGE_RATE..(b + 1) * RATE];
        assert_eq!(lane(2), &salt[..SIDE_BYTES], "B−3 = block 2 carries the low half");
        assert_eq!(lane(3), &salt[SIDE_BYTES..], "B−2 = block 3 carries the high half");
        assert_eq!(s[MESSAGE_RATE], 0x10, "and block 0 still carries the tag");
        assert!(lane(1).iter().all(|&x| x == 0), "block 1 is still empty");
    }

    /// **Every kind of hash the level proves, byte for byte.**
    ///
    /// [`fresh_sponge_hashes_are_fips202`] sweeps lengths; this walks
    /// the five *cases the recursion actually contains* and checks each
    /// one both ways — the hasher against `sha3_256` of the explicitly
    /// constructed string, and the string against the rule's own byte
    /// positions. `morps_iop::keccak::sponge`'s
    /// `sponge_inputs_agree_with_the_hashers` runs the same five
    /// against its independent block builder.
    ///
    /// 1. **A path node**: 64 payload bytes, one block, halves on lanes
    ///    0–3 and 4–7, tag at 128, `0x06` at 129.
    /// 2. **A short message**: 40 bytes, zero-filled up to the tag.
    /// 3. **A column leaf**, plain and hiding, at the measured shape's
    ///    64 symbols (1,024 bytes, exactly eight blocks) and at a ragged
    ///    33 (528 bytes, five blocks).
    /// 4. **A cap**: the measured 256 entries and a small one.
    /// 5. **A payload of exactly `128k` bytes**, which must stay `k`
    ///    blocks.
    #[test]
    fn every_hash_the_proof_proves_is_the_format() {
        let _serial = crate::perm_test_read();
        fn lane(s: &[u8], b: usize) -> &[u8] {
            &s[b * RATE + MESSAGE_RATE..(b + 1) * RATE]
        }

        // 1. A path node.
        let (l, r) = ([0x11u8; 32], [0x22u8; 32]);
        let mut node = l.to_vec();
        node.extend_from_slice(&r);
        let s = framed(domain::MERKLE_NODE, &node, None);
        assert_eq!(hash_node(&l, &r), sha3_256(&s), "node: not SHA3 of the string");
        assert_eq!(hash_permutations(64), 1, "node: one block");
        assert_eq!(&s[0..32], &l, "node: the left half is at byte 0, lanes 0-3");
        assert_eq!(&s[32..64], &r, "node: the right half is at byte 32, lanes 4-7");
        assert!(s[64..MESSAGE_RATE].iter().all(|&b| b == 0), "node: the fill is zero");
        assert_eq!(s[MESSAGE_RATE], domain::MERKLE_NODE, "node: the tag is at 128");
        assert_eq!(s.len(), MESSAGE_RATE + 1, "node: 0x06 goes at 129");

        // 2. A short message: a 40-byte leaf (digest ‖ nonce).
        let short = {
            let mut m = [0x33u8; 32].to_vec();
            m.extend_from_slice(&0xfeedu64.to_le_bytes());
            m
        };
        assert_eq!(short.len(), 40);
        let s = framed(domain::MERKLE_LEAF, &short, None);
        assert_eq!(hash_leaf(&short), sha3_256(&s), "short: not SHA3 of the string");
        assert_eq!(&s[..40], &short[..], "short: the payload is at byte 0");
        assert!(s[40..MESSAGE_RATE].iter().all(|&b| b == 0), "short: 88 bytes of fill");
        assert_eq!(s[MESSAGE_RATE], domain::MERKLE_LEAF, "short: the tag is still at 128");
        assert_eq!(s.len(), MESSAGE_RATE + 1);

        // 3. Column leaves, plain and hiding, at eight blocks and at a
        //    ragged five.
        let salt: [u8; SALT_BYTES] = std::array::from_fn(|i| (i as u8) ^ 0xC3);
        for (symbols, want_blocks) in [(64usize, 8u64), (33, 5)] {
            let col: Vec<u8> = (0..symbols * 16).map(|i| (i * 31 + 7) as u8).collect();
            assert_eq!(hash_permutations(col.len()), want_blocks, "leaf {symbols}: blocks");

            let plain = framed(domain::MERKLE_LEAF, &col, None);
            assert_eq!(hash_leaf(&col), sha3_256(&plain), "plain leaf {symbols}");
            assert_eq!(plain[MESSAGE_RATE], domain::MERKLE_LEAF, "leaf {symbols}: the tag");
            for b in 1..want_blocks as usize - 1 {
                assert!(lane(&plain, b).iter().all(|&x| x == 0), "plain leaf {symbols} lane {b}");
            }

            let hiding = framed(domain::MERKLE_LEAF, &col, Some(&salt));
            assert_eq!(hash_leaf_salted(&salt, &col), sha3_256(&hiding), "hiding leaf {symbols}");
            assert_eq!(hiding.len(), plain.len(), "leaf {symbols}: the salt cost a byte of message");
            let b = want_blocks as usize;
            assert_eq!(lane(&hiding, b - 3), &salt[..SIDE_BYTES], "leaf {symbols}: salt at B-3");
            assert_eq!(lane(&hiding, b - 2), &salt[SIDE_BYTES..], "leaf {symbols}: salt at B-2");
            assert_eq!(hiding[MESSAGE_RATE], domain::MERKLE_LEAF, "leaf {symbols}: tag survives");
            assert_ne!(hash_leaf_salted(&salt, &col), hash_leaf(&col));
        }

        // 4. Caps: the measured 256 entries, and a small one.
        for entries in [256usize, 3] {
            let cap: Vec<Digest> = (0..entries).map(|i| [(i * 7 + 1) as u8; 32]).collect();
            let flat: Vec<u8> = cap.iter().flatten().copied().collect();
            let s = framed(domain::MERKLE_CAP, &flat, None);
            assert_eq!(hash_cap(&cap), sha3_256(&s), "cap {entries}");
            assert_eq!(s[MESSAGE_RATE], domain::MERKLE_CAP, "cap {entries}: the tag");
        }
        // 256 entries is 8,192 payload bytes, which is exactly 64 blocks
        // — the measured shape's cap class.
        assert_eq!(hash_permutations(256 * 32), 64);

        // 5. A payload of exactly 128k bytes stays k blocks, and its
        //    `0x06` lands at byte 128 of the block it filled.
        for k in [1usize, 2, 8, 64] {
            let data = vec![0x5Au8; k * MESSAGE_RATE];
            assert_eq!(hash_permutations(data.len()), k as u64, "128·{k} is {k} blocks");
            let s = framed(domain::MERKLE_LEAF, &data, None);
            assert_eq!(hash_leaf(&data), sha3_256(&s), "128·{k}");
            if k == 1 {
                // The one block is also the closing one: tag at 128.
                assert_eq!(s.len(), MESSAGE_RATE + 1);
            } else {
                // The closing block contributes its 128 payload bytes
                // and no lane; SHA3's own `0x06` lands at 128.
                assert_eq!(s.len(), (k - 1) * RATE + MESSAGE_RATE);
            }
        }
    }

    /// **A salted message below the floor is extended, not refused**
    /// ([`MIN_SALTED_BLOCKS`]): a short hiding leaf still hashes, and
    /// what it pays is the blocks the salt's two free lanes need.
    ///
    /// The extension is zero payload, so the digest is the four-block
    /// one — which is why a short salted leaf and a short plain leaf
    /// are different hashes and neither is the other's prefix.
    #[test]
    fn a_short_salted_leaf_is_extended_to_the_floor() {
        use sha3::{Digest as _, Sha3_256};
        let _serial = crate::perm_test_read();
        let salt: [u8; SALT_BYTES] = std::array::from_fn(|i| (i as u8) ^ 0x33);
        for len in [0usize, 5, 128, 256, 384] {
            assert_eq!(salted_permutations(len), MIN_SALTED_BLOCKS as u64, "len {len}");
            let data = vec![9u8; len];
            let want = by_hand(domain::MERKLE_LEAF, &[&data], Some(&salt));
            // Four blocks: three full rate blocks and a closing one
            // with no payload at all.
            assert_eq!(want.len(), 3 * RATE, "len {len}: the extension is to four blocks");
            assert_eq!(framed(domain::MERKLE_LEAF, &data, Some(&salt)), want, "len {len}");
            let want_digest: Digest = Sha3_256::digest(&want).into();
            assert_eq!(hash_leaf_salted(&salt, &data), want_digest, "len {len}");
            let blocks = rate_blocks(domain::MERKLE_LEAF, &data, Some(&salt));
            assert_eq!((blocks.len(), over_blocks(&blocks)), (MIN_SALTED_BLOCKS, want_digest), "len {len}");
            assert_ne!(hash_leaf_salted(&salt, &data), hash_leaf(&data));
        }
        // 385 bytes is the first length that needs no extension.
        assert_eq!(salted_permutations(385), 4);
        assert_eq!(salted_permutations(512), 4);
        assert_eq!(salted_permutations(513), 5);
        assert_eq!(hash_permutations(385), 4, "and there the two agree");
    }

    /// Neither the padding nor the tag nor the salt buys a block: both
    /// live in lane 16, which no payload byte reaches, so the count is
    /// `max(1, ⌈payload/128⌉)` with no `+1` case anywhere.
    #[test]
    fn a_full_block_needs_no_extra_permutation() {
        let _serial = crate::perm_test_read();
        // A payload of exactly 128k bytes stays k blocks.
        for (payload_len, want) in [(0usize, 1u64), (1, 1), (127, 1), (128, 1), (129, 2), (256, 2), (257, 3), (1024, 8)] {
            assert_eq!(hash_permutations(payload_len), want, "payload {payload_len}");
        }
        // And a salted leaf costs what the same payload costs plain.
        let salt = [3u8; SALT_BYTES];
        let data = [7u8; 1000];
        assert_eq!(
            framed(domain::MERKLE_LEAF, &data, Some(&salt)).len(),
            framed(domain::MERKLE_LEAF, &data, None).len(),
            "the salt rides lanes that were empty"
        );
    }

    /// Domain tags actually separate: the same bytes hashed in different
    /// contexts give different digests.
    #[test]
    fn domains_are_separated() {
        let _serial = crate::perm_test_read();
        let (l, r) = ([7u8; 32], [9u8; 32]);
        let mut concat = Vec::new();
        concat.extend_from_slice(&l);
        concat.extend_from_slice(&r);
        assert_ne!(hash_node(&l, &r), hash_leaf(&concat));
        assert_ne!(hash_node(&l, &r), hash_cap(&[l, r]));
        assert_ne!(hash_leaf(&concat), hash_cap(&[l, r]));
    }

    /// **What frames the length, and the one case that is not framed.**
    ///
    /// Above one block `pad10*1` frames the length: the `0x06` sits at
    /// the closing block's own payload offset, so a message and its
    /// zero-extension differ wherever that offset or the block count does.
    ///
    /// **Within a single block it does not.** A short payload is
    /// zero-filled to byte 128 before the tag is written (the tag's
    /// position is what the recursive verifier needs fixed), so a
    /// payload and its zero-extension *inside the same block* absorb the
    /// identical string and hash equal. That is safe here and nowhere
    /// near general: every caller's payload length is fixed by the
    /// shape — 64 bytes for a node, `32·2^cap_depth` for a cap,
    /// `rows · symbol` for a leaf — so no verifier ever accepts
    /// two lengths at one call site. A future caller whose length is
    /// data rather than shape must absorb it.
    #[test]
    fn padding_separates_prefixes() {
        let _serial = crate::perm_test_read();
        // Two blocks and up: separated, by the closing offset…
        let long: Vec<u8> = (0..300u32).map(|i| i as u8).collect();
        let mut longer = long.clone();
        longer.push(0);
        assert_ne!(hash_leaf(&long), hash_leaf(&longer));
        // …and across a block count.
        assert_ne!(hash_leaf(&[0u8; MESSAGE_RATE]), hash_leaf(&[0u8; MESSAGE_RATE + 1]));

        // Inside one block: NOT separated. This is an assertion of
        // equality on purpose — if the zero-fill ever moves, this is
        // the test that says so.
        assert_eq!(hash_leaf(b"abc"), hash_leaf(b"abc\0"));
        assert_eq!(hash_leaf(&[0u8; 8]), hash_leaf(&[0u8; 9]));
        // Distinct CONTENT inside one block still separates, which is
        // all any caller here relies on.
        assert_ne!(hash_leaf(b"abc"), hash_leaf(b"abd"));
    }

    /// Absorb is XOR, not overwrite, and the squeeze pads the pending
    /// message shut: reconstructed by hand — under overwrite absorb or
    /// an unpadded squeeze the final compare fails.
    #[test]
    fn absorb_xors_into_the_rate() {
        let _serial = crate::perm_test_read();
        let mut a = Sponge::new();
        a.absorb(&[0u8; RATE]); // XOR of zeros: state stays zero, block full
        a.absorb(&[0xAB; 8]); // crossing permutes f(0), then XORs
        let mut da = [0u8; 32];
        a.squeeze(&mut da);

        // By hand: f(0), rate[0..8] ^= 0xAB, the pad closing the
        // message, then the squeeze's permute.
        let mut st = [0u8; WIDTH];
        permute(&mut st);
        for b in &mut st[..8] {
            *b ^= 0xAB;
        }
        st[8] ^= 0x06;
        st[RATE - 1] ^= 0x80;
        permute(&mut st);
        assert_eq!(da, st[..32]);
    }

    /// THE chain property (`docs/hash-function.md` §3): every challenge is
    /// one half of a stock SHA3-256 digest of one call's string — the
    /// accumulator's head (the previous digest, zero fill, [`TAG_CHAIN`]),
    /// then the message, the first call with no head.
    ///
    /// **A run of any length**, since the squeeze reads at most the digest
    /// from a permutation ([`SQUEEZE_RATE`]): challenge `j` of a run is half
    /// `j mod 2` of digest `⌊j/2⌋`, and digest `p ≥ 1` is `SHA3-256` of the
    /// head of digest `p − 1` alone. Runs of 1, 2, 3 and 7 challenges here,
    /// so odd runs leave a half unread and the next absorb chains from a
    /// digest read part-way.
    #[test]
    fn padded_duplex_challenges_are_sha3() {
        use sha3::{Digest as _, Sha3_256};
        let _serial = crate::perm_test_read();

        // A chained call's head: the previous digest, the accumulator, in
        // the first two payload slots, zero fill, and its tag in lane 16.
        let head = |d: &[u8; 32]| -> Vec<u8> {
            let mut h = d.to_vec();
            h.resize(MESSAGE_RATE, 0);
            h.push(TAG_CHAIN);
            h
        };

        let msgs: Vec<Vec<u8>> = [10usize, 300, 135, 136, 1].iter().enumerate().map(|(i, &n)| (0..n).map(|j| (j * 7 + i) as u8).collect()).collect();
        let runs = [2usize, 7, 1, 3, 2];

        let mut s = Sponge::new();
        let mut d: Option<[u8; 32]> = None;
        for (i, (m, &run)) in msgs.iter().zip(&runs).enumerate() {
            s.absorb(m);
            // The run's first call: the accumulator's head, then the
            // message. Each further digest is of the head alone.
            let mut call = d.as_ref().map(head).unwrap_or_default();
            call.extend_from_slice(m);
            for j in 0..run {
                if j % 2 == 0 {
                    if j > 0 {
                        call = head(&d.expect("a digest read"));
                    }
                    d = Some(Sha3_256::digest(&call).into());
                }
                let mut ch = [0u8; 16];
                s.squeeze(&mut ch);
                let h = 16 * (j % 2);
                assert_eq!(ch, d.expect("the digest")[h..h + 16], "message {i}, challenge {j}: not half of SHA3-256 of its call");
            }
        }

        // One call reading past a digest is the same run: the cap is a
        // property of the sponge, not of the 16-byte call pattern.
        let (mut a, mut b) = (Sponge::new(), Sponge::new());
        a.absorb(b"one call");
        b.absorb(b"one call");
        let mut whole = [0u8; 80];
        a.squeeze(&mut whole);
        for (k, chunk) in whole.chunks(16).enumerate() {
            let mut ch = [0u8; 16];
            b.squeeze(&mut ch);
            assert_eq!(ch, chunk, "an 80-byte squeeze is five challenges (chunk {k})");
        }
    }

    /// **A recorded hash is the hash, and its record is its rate blocks'
    /// chain** ([`Record`]): a [`Framed`] over a [`Record`] gives the
    /// unrecorded digest, and records one input a block, each the previous
    /// image XOR the next of [`rate_blocks`], its output the input permuted;
    /// a pair in lockstep records each message's own.
    #[test]
    fn a_record_is_the_rate_blocks_chain() {
        let _serial = crate::perm_test_read();
        let salt: [u8; SALT_BYTES] = std::array::from_fn(|i| i as u8 + 1);
        for (len, salted) in [(0usize, false), (64, false), (300, false), (1024, true), (40, true)] {
            let data: Vec<u8> = (0..len).map(|i| (i * 5 + 3) as u8).collect();
            let salt = salted.then_some(&salt);
            let mut rec = Record::default();
            let mut f = Framed::new_in(domain::MERKLE_LEAF, &mut rec).with_salt(salt, len);
            f.absorb(&data);
            let want = sha3_256(&framed(domain::MERKLE_LEAF, &data, salt));
            assert_eq!(f.finish(), want, "len {len}: the digest");
            let blocks = rate_blocks(domain::MERKLE_LEAF, &data, salt);
            assert_eq!(rec.len(), blocks.len(), "len {len}: one record a block");
            let mut st = [0u64; 25];
            for (j, b) in blocks.iter().enumerate() {
                for (l, w) in st.iter_mut().zip(b.chunks(8)) {
                    *l ^= u64::from_le_bytes(w.try_into().unwrap());
                }
                assert_eq!(rec.inputs[j], st, "len {len}: input {j}");
                permute_lanes(&mut st);
                assert_eq!(rec.outputs[j], st, "len {len}: output {j}");
            }
        }
        let (mut ra, mut rb) = (Record::default(), Record::default());
        let (mut a, mut b) = (Framed::new_in(domain::MERKLE_NODE, &mut ra), Framed::new_in(domain::MERKLE_NODE, &mut rb));
        let (l0, r0, l1, r1) = ([1u8; 32], [2u8; 32], [3u8; 32], [4u8; 32]);
        Framed::absorb_pair(&mut a, &mut b, &l0, &l1);
        Framed::absorb_pair(&mut a, &mut b, &r0, &r1);
        assert_eq!(Framed::finish_pair(a, b), [hash_node(&l0, &r0), hash_node(&l1, &r1)]);
        let (mut one, mut other) = (Record::default(), Record::default());
        let mut f = Framed::new_in(domain::MERKLE_NODE, &mut one);
        f.absorb(&[l0, r0].concat());
        f.finish();
        let mut f = Framed::new_in(domain::MERKLE_NODE, &mut other);
        f.absorb(&[l1, r1].concat());
        f.finish();
        assert_eq!((ra, rb), (one, other), "a pair records each message's own");
    }

    /// A squeeze advances the state, so successive squeezes differ and a
    /// sponge that absorbed different data diverges.
    #[test]
    fn squeezes_advance_and_bind() {
        let _serial = crate::perm_test_read();
        let mut s = Sponge::new();
        s.absorb(b"context");
        let (mut x, mut y) = ([0u8; 32], [0u8; 32]);
        s.squeeze(&mut x);
        s.squeeze(&mut y);
        assert_ne!(x, y);

        let mut t = Sponge::new();
        t.absorb(b"contexu");
        let mut z = [0u8; 32];
        t.squeeze(&mut z);
        assert_ne!(x, z);
    }
}
