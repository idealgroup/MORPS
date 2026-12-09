use morps_core::bits::Bits;
use morps_field::ELEM_BYTES;
use morps_hash::{RATE, SLOTS};

use crate::keccak::Lane;
use crate::keccak::classes::{CLASS_COUNT, TRANSCRIPT};
use crate::keccak::layout::{STATE_VARS, rate_bit_cell};
use crate::keccak::live::Live;
use crate::keccak::region::Accessor;
use crate::keccak::region::layout::HashLayout;
use crate::keccak::sponge::{ClassRegion, payload_in_block};
use morps_cart::affine::Field;
use morps_core::sym::Arith;
use morps_hash::MESSAGE_RATE;

use super::framing::{Kind, Span, label_lg};
use super::{CAPACITY_LANE, CAPACITY_LG, LANE_BITS, LANE16_LG, MESSAGE_BITS, TAIL_LG};

/// One fixed-bytes claim, as shape data: which cells, which instances, and
/// what the cells hold. Derived from the layout alone ([`specs`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FixedClaimSpec {
    /// The group whose class it is (`docs/lowering.md` §5.2, G4).
    pub group: usize,
    /// The region the claim is about: its group's
    /// [`crate::keccak::classes`] index, child 0's copy.
    pub class: usize,
    /// Which fixed cells it pins.
    pub kind: Kind,
    /// Which blocks of the hash the box runs over.
    pub span: Span,
    /// The box as an accessor over the `ν`-bit instance axis: the child
    /// field first where the class has one ([`Self::child_bits`]), then
    /// fields `h` at stride 1 and `j` at stride `2^{lg_h}`, offset the
    /// class's base.
    pub high: Accessor,
    /// The cut map's pieces, each a 12-bit in-block accessor over one
    /// stretch of the cut axis.
    pub pieces: Vec<Accessor>,
    /// The cells' values as bits over the cut axis's `2^cut_lg` local
    /// indices, zero outside the pieces' ranges. All zero for a
    /// [`Kind::per_block`] claim, whose values live in its vector's rows.
    pub constant: Bits,
    /// The child axis's coordinates at the bottom of [`Self::high`]'s local
    /// index (`HashLayout::child_instances`): `None` for a class that is
    /// no child's, no coordinate at one child.
    pub child_bits: Option<usize>,
    /// `Some(k)` when the constant is [`vectors`](super::vectors())`(layout)[k]`, a deferred
    /// vector (a [`Kind::per_block`] claim's); `None` when it is evaluated
    /// inline.
    pub vector: Option<usize>,
}

impl FixedClaimSpec {
    /// The cut axis's padded width, the coordinates `ρ_low` carries: the
    /// kind's ([`Kind::cut_lg`]), except a label claim's, its window's
    /// ([`Framing::slots`](super::Framing::slots)). Read off the pieces.
    pub fn cut_lg(&self) -> usize {
        self.pieces.first().map_or_else(|| self.kind.cut_lg(), |p| p.fields[0].lg)
    }

    /// The claim's point over its cut axis: the first [`Self::cut_lg`]
    /// coordinates of the claims' point ([`span`](super::prove::span)).
    pub(super) fn rho_low<'a, R>(&self, rho: &'a [R]) -> &'a [R] {
        &rho[..self.cut_lg()]
    }

    /// The claim's point over its instance box: the coordinates after
    /// [`Self::rho_low`].
    pub(super) fn rho_high<'a, R>(&self, rho: &'a [R]) -> &'a [R] {
        &rho[self.cut_lg()..self.cut_lg() + self.high.local_bits()]
    }

    /// The inputs of the leaf of the vector this spec names first
    /// ([`fixed_leaves`](super::leaf::fixed_leaves)): `ρ_low`, then — for a per-block vector, whose
    /// leaf is over the spec's box — `ρ_high`.
    /// The leaf is to be one child's rows, which every child's are, so the
    /// children's scales multiply it ([`Self::scaled`]): over a full child
    /// axis it is that at any child coordinates, the children's mass being
    /// one; over a ragged one the child's coordinates are zero, the first
    /// child's.
    pub(super) fn leaf_point<R: Arith>(&self, rho: &[R]) -> Vec<R> {
        let high = if self.kind.per_block() { self.high.local_bits() } else { 0 };
        let n = self.child_bits.unwrap_or(0);
        let ragged = high > 0 && n > 0 && !self.high.fields.first().is_some_and(Field::is_full);
        let child = self.cut_lg()..self.cut_lg() + if ragged { n } else { 0 };
        rho[..self.cut_lg() + high].iter().enumerate().map(|(i, r)| if child.contains(&i) { R::zero() } else { r.clone() }).collect()
    }

    /// `v`, a constant of one child's box, over every child's: times the
    /// children's scales at the box's child coordinates
    /// ([`Live::scaled`], `docs/recursion.md` §8).
    pub(super) fn scaled<R: Arith>(&self, v: &R, rho_high: &[R], live: &Live<R>) -> R {
        self.child_bits.map_or_else(|| v.clone(), |n| live.group(self.group).scaled(v, &rho_high[..n]))
    }

    /// The mass of one child's box at `rho_high`: the box's without its
    /// child axis ([`Accessor::mass`]).
    pub(super) fn mass<R: Arith>(&self, rho_high: &[R]) -> R {
        let child = usize::from(self.child_bits.is_some_and(|n| n > 0));
        let (mut acc, mut at) = (None::<R>, self.child_bits.unwrap_or(0));
        for f in &self.high.fields[child..] {
            let block = &rho_high[at..at + f.lg];
            at += f.lg;
            if !f.is_full() {
                let m = crate::keccak::region::range_mass(f, block);
                acc = Some(acc.map_or(m.clone(), |a| a.mul(&m)));
            }
        }
        acc.unwrap_or_else(R::one)
    }

    /// Set bits of the constant: what its extension costs.
    pub fn popcount(&self) -> u32 {
        self.constant.count() as u32
    }

    /// The claim's name, as the census prints it.
    pub fn name(&self) -> String {
        let bits = match self.kind {
            Kind::Zero { bits: (lo, hi), .. } => format!(" bits {lo}..{hi}"),
            _ => String::new(),
        };
        format!("class {} {}{}{bits}", self.class, self.kind.name(), self.span.name())
    }
}

/// The shape's whole list of fixed-bytes claims, in a deterministic order:
/// kind-major, then class, then `Kind::spans`' order; then the zero claims,
/// in the layout's order.
///
/// # Panics
///
/// If the layout is not an opening's ([`try_specs`] is the checked
/// form), or a class's own numbers do not describe a box.
pub fn specs(layout: &HashLayout) -> Vec<FixedClaimSpec> {
    try_specs(layout).unwrap_or_else(|e| panic!("fixed::specs: {e}"))
}

/// [`specs`], returning the reason a layout has no list: the list the layout
/// made with its tiles, so every run reads the same accessors.
pub fn try_specs(layout: &HashLayout) -> Result<Vec<FixedClaimSpec>, String> {
    layout.fixed_specs().clone()
}

/// The fixed-bytes claims of `layout`, made ([`try_specs`]).
pub(in crate::keccak::region) fn build_specs(layout: &HashLayout) -> Result<Vec<FixedClaimSpec>, String> {
    let mut out = Vec::new();
    // Each group's list, in group order (`docs/lowering.md` §5.2, G4).
    for (g, (a, walk)) in morps_field::ZipEq::zip_eq(layout.lay.groups.iter(), &layout.groups).enumerate() {
        if !(CLASS_COUNT..=CLASS_COUNT + 1).contains(&a.one) {
            return Err(format!("a layout of {} classes, not an opening's {CLASS_COUNT}, or one more with an application", a.one));
        }
        let f = &walk.framing;
        let blocks = layout.lay.classes[a.first + TRANSCRIPT].blocks;
        if f.fixed.len() != blocks || f.payload.end > blocks {
            return Err(format!("a framing of {} blocks, payload {:?}, for a transcript of {blocks}", f.fixed.len(), f.payload));
        }
        // The label's window: some slots when it has blocks, none when it has
        // none, and never more than a block holds.
        if f.slots > SLOTS || (f.slots == 0) != f.payload.is_empty() {
            return Err(format!("a label window of {} slots over blocks {:?}", f.slots, f.payload));
        }
        for kind in Kind::ALL {
            for class in 0..a.one {
                // The transcript has no domain tag and no `pad10*1`, but its
                // capacity vanishes like every other class's, and its framing
                // is pinned too.
                if !kind.applies(class) {
                    continue;
                }
                for &span in kind.spans() {
                    if let Some(s) = spec(layout, g, a.first + class, kind, span)? {
                        out.push(s);
                    }
                }
            }
        }
        // The zero claims, one a box, in the layout's order.
        for z in &walk.zeros {
            let kind = Kind::Zero { side: z.side, bits: (z.bits.start, z.bits.end), blocks: (z.blocks.start, z.blocks.end) };
            if let Some(s) = spec(layout, g, a.first + TRANSCRIPT, kind, Span::Whole)? {
                out.push(s);
            }
        }
    }
    assign_vectors(&mut out);
    Ok(out)
}

/// Point every deferred spec at its vector: a per-block kind's constant
/// (the schedule's bytes) is deferred, keyed by its group and kind, and the
/// first spec of a key mints the vector. Every other constant is evaluated
/// inline.
fn assign_vectors(specs: &mut [FixedClaimSpec]) {
    let mut seen: Vec<(usize, Kind)> = Vec::new();
    for s in specs.iter_mut().filter(|s| s.kind.per_block()) {
        s.vector = Some(match seen.iter().position(|k| *k == (s.group, s.kind)) {
            Some(k) => k,
            None => {
                seen.push((s.group, s.kind));
                seen.len() - 1
            }
        });
    }
}

/// One spec, or `None` where the class's shape leaves the box empty.
fn spec(layout: &HashLayout, group: usize, class: usize, kind: Kind, span: Span) -> Result<Option<FixedClaimSpec>, String> {
    let c = &layout.lay.classes[class];
    let t_pad = c.blocks.next_power_of_two();
    let lg_t = t_pad.trailing_zeros() as usize;
    // Where the payload stops: the block it ends in, and how far into
    // each block the tail's window starts.
    let ends_in = c.payload_len.saturating_sub(1) / MESSAGE_RATE;
    let start = |j: usize| payload_in_block(c.payload_len, j);
    // **A hiding leaf's salt withdraws two interior lanes.** §4.1 rule 4
    // puts its halves in the side lanes of blocks `B−3` and `B−2`, and
    // they are witness, so the interior span stops where they start. An
    // unsalted class's salt lanes are empty at `B−1`.
    let interior_end = c.salt.lanes(c.blocks).start;
    // The box, in the class's own `(h, j)`: the real hash slots, over
    // the blocks the kind and span name. No claim covers a pad slot
    // (`h ≥ real`): its input is zero by the commitment's form and no
    // tile reads it (`docs/hash-layout.md` §6).
    let h = (0, c.real);
    let j = match (kind, span) {
        (Kind::Capacity, Span::Whole) => (0, c.blocks),
        // Block 0's side lane is the tag — and, on a single-block hash,
        // the padding too, the tag being the last message byte.
        (Kind::Lane16, Span::First) => (0, 1),
        (Kind::Lane16, Span::Interior) => (1, interior_end),
        // A single-block hash's closing block *is* block 0, already
        // claimed with the tag.
        (Kind::Lane16, Span::Last) if c.blocks == 1 => return Ok(None),
        (Kind::Lane16, Span::Last) => (c.blocks - 1, c.blocks),
        // A payload that fills its closing block leaves no tail: the
        // `0x06` is in lane 16 and the lane-16 claim has it.
        (Kind::Tail, Span::Last) if start(c.blocks - 1) == MESSAGE_RATE => return Ok(None),
        (Kind::Tail, Span::Last) => (c.blocks - 1, c.blocks),
        // The payload ends before the closing block only when a short
        // salted message was extended, and then the rest of its block
        // is zero fill — unless the payload filled it.
        (Kind::Tail, Span::End) if ends_in + 1 >= c.blocks => return Ok(None),
        (Kind::Tail, Span::End) if start(ends_in) == MESSAGE_RATE => return Ok(None),
        (Kind::Tail, Span::End) => (ends_in, ends_in + 1),
        // The blocks the extension added before the closing block: no
        // payload at all. Empty when there are none.
        (Kind::Tail, Span::Extension) => (ends_in + 1, c.blocks - 1),
        // Every real transcript block carries framing — a squeeze-only
        // block's is zero, and pinned at zero.
        (Kind::Framing, Span::Whole) => (0, c.blocks),
        // The blocks whose payload the schedule fixes, which `try_specs`
        // checked lie inside the transcript. An empty run is no claim.
        (Kind::Label, Span::Whole) => {
            let p = &layout.groups[group].framing.payload;
            (p.start, p.end)
        }
        // A zero box's blocks, real transcript blocks.
        (Kind::Zero { blocks, .. }, Span::Whole) => {
            if blocks.1 > c.blocks {
                return Err(format!("a zero claim's blocks {blocks:?} run past the transcript's {}", c.blocks));
            }
            blocks
        }
        (k, s) => unreachable!("fixed::spec: {} has no {s:?} box", k.name()),
    };
    if h.0 >= h.1 || j.0 >= j.1 {
        return Ok(None);
    }
    let high = Accessor::new(
        layout.lay.nu,
        c.base,
        // Every child's copy of the box, the child its lowest coordinates:
        // the children's rows are equal, so a fold that binds the box's low
        // coordinates first keeps a deferred vector's table in bits.
        layout.child_instances(class).into_iter().chain([Field::range(c.lg_h, h.0, h.1, 1), Field::range(lg_t, j.0, j.1, c.hashes)]).collect(),
    )
    .map_err(|e| format!("class {class} {}: the instance box is not an accessor: {e}", kind.name()))?;

    let lane16 = || -> Vec<usize> { (0..LANE_BITS).map(|p| rate_bit_cell(MESSAGE_RATE + p / 8, p % 8)).collect() };
    let payload = || -> Vec<usize> { (0..MESSAGE_BITS).map(|p| rate_bit_cell(p / 8, p % 8)).collect() };
    // A per-block kind's constant is not one cut-axis table, so the spec
    // carries zeros and the vector carries the rows ([`per_block_rows`]).
    let (pieces, constant) = match kind {
        Kind::Capacity => (capacity_pieces()?, Bits::zeros(1 << CAPACITY_LG)),
        Kind::Lane16 => (cut_pieces(LANE16_LG, &lane16(), 0, LANE_BITS)?, side_constant(c, span)),
        // The window starts at the payload's end in the claim's block;
        // every block of the box starts at the same byte, so its first
        // block's start is the window's.
        Kind::Tail => (cut_pieces(TAIL_LG, &payload(), 8 * start(j.0), MESSAGE_BITS)?, tail_constant(c, j.0)),
        Kind::Framing => (cut_pieces(LANE16_LG, &lane16(), 0, LANE_BITS)?, Bits::zeros(1 << LANE16_LG)),
        // The slots the label occupies, a prefix of the payload-bit axis
        // cut to its own padded width: one piece up to two slots.
        Kind::Label => {
            let slots = layout.groups[group].framing.slots;
            let lg = label_lg(slots);
            let bits = 8 * ELEM_BYTES * slots;
            (cut_pieces(lg, &payload(), 0, bits)?, Bits::zeros(1 << lg))
        }
        // The box's bits, at zero: a window of their lane's axis.
        Kind::Zero { bits: (lo, hi), .. } => {
            let lane = lo / LANE_BITS;
            let cells: Vec<usize> = (0..LANE_BITS).map(|p| rate_bit_cell(8 * lane + p / 8, p % 8)).collect();
            (cut_pieces(LANE16_LG, &cells, lo - LANE_BITS * lane, hi - LANE_BITS * lane)?, Bits::zeros(1 << LANE16_LG))
        }
    };
    // `vector` is filled by `assign_vectors`, which needs the whole
    // list to deduplicate over.
    Ok(Some(FixedClaimSpec {
        group,
        class,
        kind,
        span,
        high,
        pieces,
        constant,
        child_bits: c.per_child().then(|| layout.child_instances(class).map_or(0, |f| f.lg)),
        vector: None,
    }))
}

/// The capacity's cut map: lanes 17..25 in lane order, 64 bits per lane,
/// over the 512-bit cut axis. Its claim's constant (all zero, the
/// [`Kind::Capacity`] arm of the spec) is indexed the same way, a word of it
/// a lane.
pub(super) fn capacity_pieces() -> Result<Vec<Accessor>, String> {
    let cells: Vec<usize> = Lane::ALL[CAPACITY_LANE..].iter().flat_map(|l| l.cells()).collect();
    cut_pieces(CAPACITY_LG, &cells, 0, cells.len())
}

/// A cut axis's pieces over `[lo, hi)`: one accessor per affine stretch of
/// `cut_cell` (a run of rate bytes crossing lane 4 onto lane 5 jumps from
/// cell 320 to 512, so it splits).
fn cut_pieces(cut_lg: usize, cut_cell: &[usize], lo: usize, hi: usize) -> Result<Vec<Accessor>, String> {
    let mut out = Vec::new();
    let mut at = lo;
    while at < hi {
        let delta = cut_cell[at] as isize - at as isize;
        let mut end = at + 1;
        while end < hi && cut_cell[end] as isize - end as isize == delta {
            end += 1;
        }
        let offset = usize::try_from(delta).map_err(|_| "a fixed piece starts below cell zero".to_string())?;
        out.push(Accessor::new(STATE_VARS, offset, vec![Field::range(cut_lg, at, end, 1)])?);
        at = end;
    }
    Ok(out)
}

/// Lane 16 of one rate block as the 64-bit word the cut axis indexes:
/// the lane is little-endian rate bytes `[128, 136)`, so the word is
/// the constant and its bit `i` is cut value `i`.
pub(super) fn side_lane(block: &[u8; RATE]) -> u64 {
    u64::from_le_bytes(block[MESSAGE_RATE..RATE].try_into().expect("eight side bytes"))
}

/// The lane-16 claim's constant over its 64-bit cut axis, by span: the
/// side lane the format writes on that block (`ClassRegion::shape_blocks`).
fn side_constant(c: &ClassRegion, span: Span) -> Bits {
    let word = match span {
        // Nothing but the side lane's own zeros — cheap enough that
        // building the blocks for it would be waste.
        Span::Interior => 0,
        Span::First => side_lane(&c.shape_blocks()[0]),
        Span::Last => side_lane(&c.shape_blocks()[c.blocks - 1]),
        Span::Whole | Span::End | Span::Extension => {
            unreachable!("lane 16 has no {span:?} real claim")
        }
    };
    Bits::from_words(vec![word], 1 << LANE16_LG)
}

/// The tail claim's constant over the payload-bit axis: block `j`'s
/// payload lanes with a zero payload (`ClassRegion::shape_blocks`). On the
/// closing block of a multi-block hash that is the `0x06` at the message's
/// end (byte 0 when a salted message was extended past it); on a
/// single-block hash nothing (its `0x06` is in lane 16); zero on any other
/// block. The cells above the message's end are §4.1 rule 2's zero fill.
fn tail_constant(c: &ClassRegion, j: usize) -> Bits {
    let block = &c.shape_blocks()[j];
    Bits::from_fn(1 << TAIL_LG, |p| p < MESSAGE_BITS && (block[p / 8] >> (p % 8)) & 1 == 1)
}
