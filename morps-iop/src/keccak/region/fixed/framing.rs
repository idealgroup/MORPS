use std::ops::Range;

use morps_field::ELEM_BYTES;
use morps_hash::{RATE, SLOTS};

use crate::keccak::classes::TRANSCRIPT;
use crate::keccak::region::layout::Side;
use morps_hash::MESSAGE_RATE;

use super::{CAPACITY_LG, LANE16_LG, TAIL_LG};

/// Which of the shape's fixed cells a claim pins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The eight capacity lanes, which a sponge never absorbs into.
    Capacity,
    /// The side channel — lane 16, rate bytes `[128, 136)` — whose
    /// constant is fixed by the block's position in the hash
    /// ([`Span`]).
    Lane16,
    /// The payload lanes past the message's end: the zero fill after it, the
    /// `0x06` on the closing block, and, for a salted message the hash
    /// extended to its floor, the zero payload of the blocks past the one it
    /// ends in.
    Tail,
    /// The transcript's framing: lane 16 of every real [`TRANSCRIPT`] block,
    /// against lane 16 of the schedule's image at that block ([`Framing`];
    /// `docs/hash-function.md` §4). Per block, so always deferred.
    Framing,
    /// The schedule's payload bytes: the label's, in the 16-byte payload
    /// slots `0 .. `[`Framing::slots`] of each transcript block
    /// [`Framing::payload`] names, against the image's bytes there (the label
    /// and the zero fill of its last slot). The zero fill of the slots it does
    /// not occupy is the consumer's to pin (`docs/selector-level.md` §2). Per
    /// block, so always deferred.
    Label,
    /// A zero claim of the child's query set (`QuerySet::zeros`,
    /// [`morps_core::query::ZeroBits`]), one box of them
    /// ([`ZeroRun`](crate::keccak::region::layout::ZeroRun)): bits of a transcript
    /// block the child's verifier refuses nonzero — the high half of a
    /// proof-of-work nonce's slot (`ligero::protocol::verify_query_half`,
    /// `docs/proof-format.md` §5.1) on `Preimages`, a grind's bits
    /// (`docs/hash-function.md` §5.1) on `Hashes`, where it joins the `Hashes`
    /// selector's batch as a [`Carried`](crate::keccak::region::select::Carried)
    /// claim. Without it the parent would accept a child the child's own
    /// verifier refuses. Constant zero.
    Zero {
        /// The table the bits are of.
        side: Side,
        /// The rate bits, `[lo, hi)`, inside one lane.
        bits: (usize, usize),
        /// The transcript blocks, `[lo, hi)`.
        blocks: (usize, usize),
    },
}

impl Kind {
    /// The shape's kinds, in the order [`specs`](super::specs) emits them:
    /// the capacity, the side channel, the tail and the transcript's two
    /// per-block kinds (so their vectors follow the tensor ones). The zero
    /// claims follow them, one a box of the layout's.
    pub const ALL: [Kind; 5] = [Kind::Capacity, Kind::Lane16, Kind::Tail, Kind::Framing, Kind::Label];

    /// The table the kind's claims are about, and so the selector that
    /// batches them: a zero claim's own side, `Preimages` otherwise.
    pub fn side(&self) -> Side {
        match self {
            Kind::Zero { side, .. } => *side,
            _ => Side::Preimages,
        }
    }

    /// Whether the constant is one row per block ([`VectorShape`](super::VectorShape), the
    /// leaf being the claim's whole value): the transcript's two kinds.
    pub fn per_block(&self) -> bool {
        matches!(self, Kind::Framing | Kind::Label)
    }

    /// Whether the kind states a claim about `class`: the capacity about
    /// every class, the fresh-sponge kinds about every class but the
    /// transcript, the per-block kinds and the zero claims about the
    /// transcript alone.
    pub(super) fn applies(&self, class: usize) -> bool {
        match self {
            Kind::Capacity => true,
            Kind::Lane16 | Kind::Tail => class != TRANSCRIPT,
            Kind::Framing | Kind::Label | Kind::Zero { .. } => class == TRANSCRIPT,
        }
    }

    /// The kind's name, as the census and the errors print it.
    pub fn name(&self) -> &'static str {
        match self {
            Kind::Capacity => "capacity",
            Kind::Lane16 => "lane16",
            Kind::Tail => "tail",
            Kind::Framing => "framing",
            Kind::Label => "label",
            Kind::Zero { side: Side::Preimages, .. } => "zero",
            Kind::Zero { side: Side::Hashes, .. } => "zero on Hashes",
        }
    }

    /// The padded width of the kind's cut axis, the coordinates its shared
    /// `ρ_low` carries. The label's is its widest, all eight slots; a label
    /// claim's own is narrower (`label_lg`, [`FixedClaimSpec::cut_lg`](super::FixedClaimSpec::cut_lg)).
    pub fn cut_lg(&self) -> usize {
        match self {
            Kind::Capacity => CAPACITY_LG,
            Kind::Lane16 | Kind::Framing | Kind::Zero { .. } => LANE16_LG,
            Kind::Label => TAIL_LG,
            // The tail's cells are a window of the payload lanes, and
            // the window's start is the class's; the *axis* is the whole
            // payload bit index, which is what lets every class share
            // one point on it.
            Kind::Tail => TAIL_LG,
        }
    }

    /// The spans this kind states a box for, in [`specs`](super::specs)'
    /// order.
    pub(super) fn spans(&self) -> &'static [Span] {
        match self {
            Kind::Capacity => &[Span::Whole],
            Kind::Lane16 => &[Span::First, Span::Interior, Span::Last],
            Kind::Tail => &[Span::End, Span::Extension, Span::Last],
            Kind::Framing | Kind::Label | Kind::Zero { .. } => &[Span::Whole],
        }
    }
}

/// Which blocks of a hash a claim's box runs over
/// (`docs/hash-function.md` §4.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Span {
    /// Every block the box's rows have.
    Whole,
    /// Block 0 alone, which carries the domain tag.
    First,
    /// Strictly between block 0 and the closing block — less a hiding
    /// leaf's two salt lanes, which are witness.
    Interior,
    /// The closing block alone, which carries `pad10*1`.
    Last,
    /// The block the payload ends in, when that is not the closing
    /// block: a salted message the hash extended to its floor.
    End,
    /// The blocks strictly between [`Span::End`]'s and the closing
    /// block, whose payload the extension zero-filled.
    Extension,
}

impl Span {
    /// What the claim's name prints after the kind.
    pub(super) fn name(&self) -> &'static str {
        match self {
            Span::Whole => "",
            Span::First => " block 0",
            Span::Interior => " interior",
            Span::Last => " closing",
            Span::End => " end",
            Span::Extension => " extension",
        }
    }
}

/// What a padded-duplex transcript's schedule fixes, block by block: the
/// data [`Kind::Framing`] and [`Kind::Label`] pin, as a layout carries it
/// ([`HashLayout::framing`](crate::keccak::region::layout::Walk::framing)).
///
/// It is `morps_core::absorb::Image::fixed` over the real transcript
/// blocks: per block, lane 16 is framing (`docs/hash-function.md` §4) and
/// the payload is zero except where the schedule put opaque bytes (the
/// label and the verifier key). Derived from the image, never written.
/// The verifier's [`specs`](super::specs) read the shape alone (`fixed.len()`,
/// [`Framing::payload`], [`Framing::slots`]); the bytes become two deferred
/// vectors ([`vectors`](super::vectors())) a level declares by content hash.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Framing {
    /// One rate block per real transcript permutation: the schedule's
    /// fixed bytes, XOR-accumulated.
    pub fixed: Vec<[u8; RATE]>,
    /// The blocks whose payload the schedule fixes: the label's `⌈len/128⌉`
    /// blocks from block 0, `len` read off its lane-16 header
    /// ([`Image::opaque_len`]). The label is the first opaque item the
    /// schedule places; a variable-length item owns every block it touches
    /// (`docs/hash-function.md` §4 rule 3).
    ///
    /// [`Image::opaque_len`]: morps_core::absorb::Image::opaque_len
    pub payload: Range<usize>,
    /// The payload slots the label claim pins on each of those blocks, from
    /// slot 0: `⌈len/16⌉` when the label fits one block, all eight when it
    /// spans several (one window for every block, so one box and one row
    /// width). Zero exactly when `payload` is empty. The zero fill outside
    /// the window is the consumer's (`docs/selector-level.md` §2).
    pub slots: usize,
    /// The block the verifier key begins in: the opening's, in the slot after
    /// the label's last (`docs/hash-function.md` §4,
    /// [`Image::public_item`]). Its payload slots are not pinned here — the
    /// key is the proof's public input, which the SC consumer ties to its own
    /// key (`morps_snark::recursion::consumer::Sc`, `docs/recursion.md`
    /// §7.2).
    ///
    /// [`Image::public_item`]: morps_core::absorb::Image::public_item
    pub key: usize,
    /// The public item's first payload slot, counted flat over the blocks
    /// from slot 0 of block 0: the slot after the label's last.
    pub start: usize,
    /// How many elements the public item holds: the key's two, or the
    /// key's, the parameters' and the state's (a recursive proof's,
    /// `docs/recursion.md` §7.1, `docs/network-parameters.md` §2.2).
    pub public: usize,
}

impl Framing {
    /// The framing of an image: its first [`Image::perms`] blocks (the last
    /// state is squeezed from, never absorbed into), the label's blocks, and
    /// the slots it occupies on them.
    ///
    /// # Errors
    ///
    /// If block 0 does not open with an opaque-bytes header, the opening
    /// carries no 32-byte key or 64-byte key and state, the label runs past
    /// the transcript's blocks, a label over several blocks shares its last
    /// with the public item (one label window for every block would pin the
    /// key), or the schedule fixes a payload byte past the opening's slots.
    ///
    /// [`Image::perms`]: morps_core::absorb::Image::perms
    pub fn of(image: &morps_core::absorb::Image) -> Result<Self, String> {
        let fixed = image.fixed[..image.perms()].to_vec();
        let len = image.opaque_len(0).ok_or("the transcript does not open with a label")?;
        let blocks = len.div_ceil(MESSAGE_RATE);
        if blocks > fixed.len() {
            return Err(format!("a label of {len} bytes over {blocks} blocks, in a transcript of {}", fixed.len()));
        }
        let payload = 0..blocks;
        let slots = match blocks {
            0 => 0,
            1 => len.div_ceil(ELEM_BYTES),
            _ => SLOTS,
        };
        let (start, public) = match image.public_item() {
            Some((start, bytes)) => (start, bytes / ELEM_BYTES),
            None => return Err("the transcript's opening carries no verifier key".to_string()),
        };
        if blocks > 1 && start < blocks * SLOTS {
            return Err(format!("a label of {len} bytes shares its last block with the public item"));
        }
        let key = start / SLOTS;
        // The opening's slots, flat: the label's, then the public item's.
        let end = start + public;
        let outside: Vec<usize> = (0..fixed.len())
            .filter(|&j| {
                let from = end.saturating_sub(SLOTS * j).min(SLOTS) * ELEM_BYTES;
                fixed[j][from..MESSAGE_RATE].iter().any(|&b| b != 0)
            })
            .collect();
        if !outside.is_empty() {
            return Err(format!("the schedule fixes payload bytes past the opening's {end} slots, on blocks {outside:?}"));
        }
        Ok(Self { fixed, payload, slots, key, start, public })
    }
}

/// The label claim's cut width: the padded width of `128·slots` payload
/// bits (7 bits for one slot, 8 for two, 10 for eight).
pub(super) fn label_lg(slots: usize) -> usize {
    morps_core::mle::log2_ceil(8 * ELEM_BYTES * slots)
}
