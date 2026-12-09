//! An opening stated by hand, for a child no verifier recorded: its
//! commitment's hashes ([`OpeningCommitment`]) and its opening's schedule
//! ([`schedule`]), together the [`QuerySet`] a recorded child's tape
//! would state, the smallest input a layout takes
//! ([`HashLayout::of_query`]). [`measured_layout_of`] places one with a
//! real padded-duplex transcript of a given length, the layout of the base
//! of a recursion at keygen's seed (`morps_snark::recursion::case::BaseSize`);
//! [`Duplex`] is a placed transcript and the elements it absorbs. Not
//! protocol code. The canned workloads over these shapes are
//! `super::fixtures`, behind the `testing` feature.

use morps_artifact::security::{OpeningDims, OpeningDraw, OpeningEvent};
use morps_core::F128;
use morps_core::absorb::{self, Image};
use morps_core::channel::Cap as CapMsg;
use morps_core::channel::MAX_ARITY;
use morps_core::channel::Message;
use morps_core::trace::Event;
use morps_core::transcript::Keyed;
use morps_field::ELEM_BYTES;
use morps_hash::RATE;

use crate::keccak::cart::MerkleDims;
use crate::keccak::classes::LEAVES;
use crate::keccak::sponge::HashClass;
use crate::keccak::sponge::Salt;
use morps_core::query::{QuerySet, Target};

use super::layout::HashLayout;

/// A commitment's hashes, written by hand: the two fresh-sponge classes
/// (path nodes and leaves, [`PATH_NODES`](crate::keccak::classes::PATH_NODES) then [`LEAVES`]) and the path's
/// dimensions, one child's.
#[derive(Clone, Debug)]
pub struct OpeningCommitment {
    /// Path nodes and leaves.
    pub classes: [HashClass; 2],
    /// The path.
    pub dims: MerkleDims,
}

/// The label the duplex fixture's transcript opens with (two payload slots of
/// block 0).
pub const DUPLEX_LABEL: &[u8] = b"morps-region-duplex";

/// The verifier key the duplex fixture's transcript absorbs after its label
/// (`morps_core::transcript::Transcript::keyed`), in block 0's payload
/// slots 2 and 3. A stand-in: no artifact has this hash.
pub const DUPLEX_KEY: [u8; 32] = [0x6B; 32];

/// What the duplex fixture's transcript opens with: [`DUPLEX_LABEL`], then
/// [`DUPLEX_KEY`].
pub const DUPLEX_KEYED: Keyed<'static> = Keyed { label: DUPLEX_LABEL, public: &DUPLEX_KEY };

/// A level's first events: the cap's `entries` digests, one `Cap` message
/// each and four to a block, then its first challenge (`morps_snark`'s driver).
pub fn cap_reads(entries: usize) -> Vec<Event> {
    let cap = Event::ReadClear { tag: CapMsg::TAG, arity: CapMsg::ARITY as u8 };
    let mut e = vec![cap; entries];
    e.push(Event::Squeeze);
    e
}

/// [`duplex_events`] after its cap and its wide reads: three short
/// messages, nine challenges, a three-element message and one more
/// challenge.
pub(crate) fn duplex_tail() -> Vec<Event> {
    let mut e = vec![Event::ReadMsg { tag: 0x04, arity: 1 }, Event::ReadMsg { tag: 0x05, arity: 2 }, Event::ReadClear { tag: 0x06, arity: 1 }];
    e.extend(std::iter::repeat_n(Event::Squeeze, 9));
    e.push(Event::ReadMsg { tag: 0x04, arity: 3 });
    e.push(Event::Squeeze);
    e
}

/// `n` elements read as messages of the widest kind, eight per message and
/// so per block, the last holding the rest.
pub(crate) fn wide_reads(n: u32) -> Vec<Event> {
    let full = MAX_ARITY as u32;
    let mut e = vec![Event::ReadMsg { tag: 0x07, arity: full as u8 }; (n / full) as usize];
    if !n.is_multiple_of(full) {
        e.push(Event::ReadMsg { tag: 0x07, arity: (n % full) as u8 });
    }
    e
}

/// **A hand-written opening's schedule**: `before`'s events, then
/// [`OpeningDims::events`] of `d`, and, as a [`QuerySet`], where the items a layout reads sit (indices
/// absolute, the cap the first reads of `before`), the grinds, and the
/// commitment's leaf symbols and path, its matrix the one after the row
/// half's.
pub fn schedule(c: &OpeningCommitment, d: &OpeningDims, before: &[Event]) -> Schedule {
    use morps_core::channel::Tag;
    /// The events so far and the element and challenge counts reached.
    struct Walk {
        events: Vec<Event>,
        elems: usize,
        chals: usize,
    }
    impl Walk {
        fn read(&mut self, tag: Tag) -> usize {
            let arity = tag.arity();
            self.events.push(Event::ReadClear { tag: tag as u8, arity: arity as u8 });
            self.elems += arity;
            self.elems - arity
        }
        fn squeeze(&mut self) -> usize {
            self.events.push(Event::Squeeze);
            self.chals += 1;
            self.chals - 1
        }
    }
    let mut w = Walk { events: before.to_vec(), elems: absorb::elements(before), chals: absorb::squeezes(before) };
    let (mut alphas, mut folds, mut fold_nonce, mut row, mut nonce, mut queries) = (Vec::new(), Vec::new(), 0, None, 0, None);
    for e in d.events() {
        match e {
            OpeningEvent::Read(tag) => match (tag, w.read(tag)) {
                (Tag::FoldNonce, at) => fold_nonce = at,
                (Tag::UBar, at) => _ = row.get_or_insert(at),
                (Tag::PowNonce, at) => nonce = at,
                _ => {}
            },
            OpeningEvent::Draw(draw) => match (draw, w.squeeze()) {
                (OpeningDraw::Alpha, at) => alphas.push(at),
                (OpeningDraw::FoldGrind, at) => folds.push((fold_nonce, at)),
                (OpeningDraw::Query, at) => queries.get_or_insert(at..at).end = at + 1,
                _ => {}
            },
        }
    }
    let row = row.unwrap_or(nonce)..row.unwrap_or(nonce) + d.row;
    let queries = queries.unwrap_or(w.chals..w.chals);
    let leaf = &c.classes[LEAVES];
    let span = |r: std::ops::Range<usize>| r.start as u32..r.end as u32;
    debug_assert_eq!(c.dims.path_levels as usize + c.dims.cap_depth as usize, d.log_domain, "a path to the cap from the positions");
    let opening = QuerySet {
        root: 0..(CapMsg::ARITY << c.dims.cap_depth) as u32,
        queries: span(queries),
        log_domain: d.log_domain as u8,
        grind: d.grind_bits as u8,
        rows: (leaf.payload_len / ELEM_BYTES) as u32,
        salted: leaf.salt == Salt::Salted,
        point: alphas.iter().rev().map(|&a| a as u32).collect(),
        fold_grind: d.fold_grind_bits as u8,
        target: Target::Code { matrix: 1, message: span(row) },
    };
    Schedule { events: w.events, nonce, folds, dims: *d, opening }
}

/// A hand-written opening's schedule ([`schedule`]).
#[derive(Clone, Debug)]
pub struct Schedule {
    /// `before`'s events, then the opening's.
    pub events: Vec<Event>,
    /// The query nonce's element.
    pub nonce: usize,
    /// Each ground row round's fold nonce element and grind challenge.
    pub folds: Vec<(usize, usize)>,
    /// The opening's numbers.
    pub dims: OpeningDims,
    /// The opening's query set as a recorded tape would state it.
    pub opening: QuerySet,
}

/// **A real padded-duplex transcript** and the elements it absorbs.
pub struct Duplex {
    /// The schedule's placement ([`absorb::place`]), its value cells
    /// renumbered so element `k` of the stream is cell `k` of
    /// [`Duplex::z`].
    pub image: Image,
    /// The absorbed elements, pseudorandom.
    pub z: Vec<F128>,
}

impl Duplex {
    /// The permutation inputs of the duplex run over `fixed` in place of the
    /// schedule's bytes: the honest chain at `self.image.fixed`, a consistent
    /// but differently framed sponge otherwise.
    pub fn chain(&self, fixed: &[[u8; RATE]]) -> absorb::Chain {
        let im = Image { fixed: fixed.to_vec(), ..self.image.clone() };
        absorb::chain(&im, &self.z)
    }
}

/// An opening's layout with a real transcript of `perms` permutations
/// (the cap, then the duplex fixture's tail with its wide reads lengthened
/// to fit), no element drawn or ground.
///
/// # Panics
///
/// If no read length lands on `perms`.
pub fn measured_layout_of(commitment: &OpeningCommitment, dims: &OpeningDims, perms: usize) -> HashLayout {
    measured_schedule(commitment, dims, perms).0
}

/// [`measured_layout_of`]'s layout, its image renumbered one cell an
/// element, and its schedule.
pub(crate) fn measured_schedule(commitment: &OpeningCommitment, dims: &OpeningDims, perms: usize) -> (HashLayout, Image, Schedule) {
    let events = |n: u32| {
        let mut e = cap_reads(1 << commitment.dims.cap_depth);
        e.extend(wide_reads(n));
        e.extend(duplex_tail());
        e
    };
    // The tape runs through the opening, as a level's does.
    let sched = |n: u32| schedule(commitment, dims, &events(n));
    let place = |n: u32| absorb::place(sched(n).events, DUPLEX_KEYED);
    // The smallest read that reaches `perms`: `n` elements take `⌈n / 8⌉`
    // blocks, so the image grows one block at a time.
    let (mut lo, mut hi) = (1u32, 8 * perms as u32 + 8);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if place(mid).perms() < perms { lo = mid + 1 } else { hi = mid }
    }
    let mut image = place(lo);
    assert_eq!(image.perms(), perms, "no read length lands the transcript on {perms} permutations");
    let s = sched(lo);
    let layout = HashLayout::of_query(&s.opening, s.events.iter().copied(), DUPLEX_KEYED, 1).expect("the measured transcript places its framing and its runs");
    for (i, v) in image.values.iter_mut().enumerate() {
        v.cell = (i / ELEM_BYTES) as u32;
    }
    (layout, image, s)
}
