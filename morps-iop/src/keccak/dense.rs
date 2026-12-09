//! The dense layout of the committed Keccak witness
//! (`docs/hash-layout.md` §8): each real permutation instance commits only
//! its live lanes, and the padded state cube is
//!
//! ```text
//! X = G · D + c
//! ```
//!
//! with `D` the committed dense bit string ([`pack`]; its order §8.1, its
//! live lanes [`DenseLayout::lanes`]), `G` the unpack matrix
//! ([`dense_gather_artifact_in`], CART name [`crate::keccak::cart::X_GATHER`], §8.4)
//! and `c` a public constant ([`constant_mle`], §8.2). [`pack`] commits
//! `X + c` on the live lanes and checks that every bit it drops is a bit of
//! `c`. In the box, `D` follows a child
//! verifier's `Aux` block in one contiguous committed run
//! ([`DenseLayout::witness`], [`DenseLayout::after_aux`],
//! [`DenseLayout::start`], [`DenseBox`]; §8.3).

use morps_cart::affine::{self, Affine};
use morps_cart::{Builder, Repl};
use morps_core::F128;
use morps_core::sym::Arith;
use morps_field::PACKING;

use crate::keccak::layout::{self, Coords, STATE_VARS};
use crate::keccak::region::Accessor;
use crate::keccak::sponge::Layout;
use crate::keccak::{LANES, Lane, SIDE_LANE, State};
use morps_cart::affine::Field;
use morps_core::absorb::Input;
use morps_hash::MESSAGE_RATE;

/// **One class of the dense layout**: its place on the padded axis, its
/// blocks' live lane counts, and where its bits start in `D`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseClass {
    /// First padded instance of the class's region ([`crate::keccak::sponge::ClassRegion::base`]).
    pub base: usize,
    /// Hash-axis width (`2^lg_h`).
    pub hashes: usize,
    /// Real hashes: the only ones `D` holds.
    pub real: usize,
    /// Permutations per hash.
    pub blocks: usize,
    /// The class's blocks cut into stretches of one live-lane count, in
    /// block order: the exact runs, merged (`merge`,
    /// `docs/hash-layout.md` §8.1).
    pub stretches: Vec<DenseStretch>,
    /// Lane 16 of block 0 as `c` holds it: the tag at rate byte 128 (bits
    /// 0..8), and on a one-block class also `0x06` at byte 129 (bits 9, 10)
    /// and `0x80` at byte 135 (bit 63). Zero for the transcript class.
    pub lane16: u64,
    /// The transcript's placed blocks, the layout's own
    /// ([`crate::keccak::sponge::ClassRegion::calls`]): `c` holds each one's
    /// framing in lane 16, the framing vector's rows
    /// (`docs/hash-layout.md` §8.2). Empty for a fresh-sponge class.
    pub calls: std::sync::Arc<[morps_core::absorb::Block]>,
    /// Whether every child has the class
    /// ([`crate::keccak::sponge::ClassRegion::per_child`]).
    pub per_child: bool,
}

/// **Consecutive blocks of one class with one live-lane count**: blocks
/// `first..first + blocks`, each real hash's instance committing its first
/// `lanes` lanes, block-major from dense bit `dense`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseStretch {
    /// The stretch's first block.
    pub first: usize,
    /// Its blocks.
    pub blocks: usize,
    /// Live lanes of each of its instances.
    pub lanes: usize,
    /// Dense bit offset of instance `(first, h = 0)`.
    pub dense: usize,
}

impl DenseClass {
    /// Where block `j` of hash `h` sits on the padded instance axis:
    /// `base + j·hashes + h`.
    #[inline]
    pub fn instance(&self, j: usize, h: usize) -> usize {
        self.base + j * self.hashes + h
    }

    /// Lane 16 of block `j`'s real instances in `c`.
    pub fn side(&self, j: usize) -> u64 {
        let tag = if j == 0 { self.lane16 } else { 0 };
        tag ^ self.calls.get(j).map_or(0, |b| b.side)
    }

    /// The stretch holding block `j`, a real one.
    fn stretch(&self, j: usize) -> &DenseStretch {
        debug_assert!(j < self.blocks);
        &self.stretches[self.stretches.partition_point(|s| s.first <= j) - 1]
    }

    /// Live lanes of block `j`.
    pub fn lanes(&self, j: usize) -> usize {
        self.stretch(j).lanes
    }

    /// Dense bit offset of instance `(j, h)` — a real one.
    pub fn offset(&self, j: usize, h: usize) -> usize {
        debug_assert!(j < self.blocks && h < self.real);
        let s = self.stretch(j);
        s.dense + 64 * s.lanes * ((j - s.first) * self.real + h)
    }

    /// Padded instances the class's region spans.
    fn span(&self) -> usize {
        self.blocks.next_power_of_two() * self.hashes
    }
}

/// The most zero bits one merge of two stretches may commit a hash
/// ([`merge`]): ten lanes, swept (`docs/hash-layout.md` §8.1).
const MERGE_BITS: usize = 64 * 10;

/// **The merge rule** (`docs/hash-layout.md` §8.1): `stretches`, exact runs
/// of one live-lane count, merged in place. While some two neighbours,
/// neither block 0's nor of [`LANES`], cost one hash at most
/// [`MERGE_BITS`] to commit at the larger count (`64·Δlanes·blocks` of the
/// smaller side), the cheapest pair, leftmost on a tie, becomes one
/// stretch at that count. The lanes it adds are zeros of `X + c`. The
/// rule reads no hash count, so `real` hashes of one schedule (a level's
/// children) cut alike.
fn merge(stretches: &mut Vec<DenseStretch>) {
    let fixed = |s: &DenseStretch| s.first == 0 || s.lanes == LANES;
    let cost = |a: &DenseStretch, b: &DenseStretch| {
        let small = if a.lanes < b.lanes { a } else { b };
        64 * small.blocks * a.lanes.abs_diff(b.lanes)
    };
    while let Some((k, _)) = stretches
        .windows(2)
        .enumerate()
        .filter(|(_, w)| !fixed(&w[0]) && !fixed(&w[1]))
        .map(|(k, w)| (k, cost(&w[0], &w[1])))
        .filter(|&(_, c)| c <= MERGE_BITS)
        .min_by_key(|&(k, c)| (c, k))
    {
        let b = stretches.remove(k + 1);
        let a = &mut stretches[k];
        (a.blocks, a.lanes) = (a.blocks + b.blocks, a.lanes.max(b.lanes));
    }
}

/// A stretch of `D` that holds bits, as `(class, stretch)` indices, in
/// dense order: what [`DenseLayout::dense_to_cell`] searches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Segment {
    class: usize,
    stretch: usize,
}

/// The dense layout of a statement layout: per class its stretches of one
/// live lane count, the dense offset of every real instance, and the two
/// maps between `D` and `X`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseLayout {
    /// The padded axis's variables: `X` is `2^(nu + 12)` cells.
    pub nu: usize,
    /// One per class, in index order.
    pub classes: Vec<DenseClass>,
    segments: Vec<Segment>,
    n_bits: usize,
    /// The `Aux` cells committed before `D` ([`Self::after_aux`]).
    aux: usize,
    /// Each group's Fiat–Shamir duplex class, child 0's region, whose lane
    /// 16 `c` reads through the group's framing vector
    /// ([`Self::framing_point`]); empty without a transcript.
    transcripts: Vec<usize>,
    /// The groups' axes ([`crate::keccak::sponge::Layout::groups`]): each
    /// one's input classes, its children and its window.
    groups: Vec<crate::keccak::sponge::Axis>,
}

impl DenseLayout {
    /// The dense layout of `lay` with each group's class `transcript` the
    /// Fiat–Shamir duplex (`crate::keccak::classes::TRANSCRIPT` for an
    /// opening's workload), its blocks placed
    /// ([`crate::keccak::sponge::Layout::with_calls`]).
    ///
    /// # Panics
    ///
    /// If a group has no such class or its blocks are not placed.
    pub fn with_transcript(lay: &Layout, transcript: usize) -> Self {
        let transcripts: Vec<usize> = (0..lay.groups.len()).map(|g| lay.region(g, transcript, 0)).collect();
        for &t in &transcripts {
            let t = &lay.classes[t];
            assert_eq!(t.calls.len(), t.blocks, "the transcript's blocks are placed (Layout::with_calls)");
        }
        Self { transcripts, ..Self::build(lay, |ci| lay.class_of(ci) == transcript) }
    }

    /// The dense layout of `lay` with every class a fresh-sponge hash:
    /// no transcript class.
    #[cfg(any(test, feature = "testing"))]
    pub fn fresh_sponge(lay: &Layout) -> Self {
        Self::build(lay, |_| false)
    }

    /// The layout with `is_transcript(ci)` saying which class is the
    /// Fiat–Shamir duplex (`docs/hash-layout.md` §8.1). A block whose input
    /// continues the block before commits all [`LANES`]; one that opens a
    /// hash its payload's lanes, and one that opens a call on the transcript
    /// its filled slots' ([`Input::Opens`]), lane 16 in `c`.
    fn build(lay: &Layout, is_transcript: impl Fn(usize) -> bool) -> Self {
        let mut classes = Vec::with_capacity(lay.classes.len());
        let mut segments = Vec::new();
        let mut at = 0usize;
        for (ci, r) in lay.classes.iter().enumerate() {
            let is_transcript = is_transcript(ci);
            let opens = r.payload_len.min(MESSAGE_RATE).div_ceil(8);
            let live = |j: usize| match r.calls.get(j).map(|b| b.input) {
                _ if !is_transcript && r.shifted.iter().any(|s| s.contains(&j)) => LANES,
                _ if !is_transcript => opens,
                Some(Input::Opens { slots }) => 2 * slots,
                Some(Input::Continues) | None => LANES,
            };
            let calls = if is_transcript { r.calls.clone() } else { std::sync::Arc::from([]) };
            // Block 0's side lane as the format writes it: the statement's
            // block builder over the class's shape, not a second copy of
            // where the tag and a one-block hash's padding go.
            let lane16 = if is_transcript {
                0
            } else {
                let block0 = r.shape_blocks().swap_remove(0);
                u64::from_le_bytes(block0[MESSAGE_RATE..].try_into().expect("eight side bytes"))
            };
            let mut stretches: Vec<DenseStretch> = Vec::new();
            for j in 0..r.blocks {
                let lanes = live(j);
                match stretches.last_mut() {
                    Some(s) if s.lanes == lanes => s.blocks += 1,
                    _ => stretches.push(DenseStretch { first: j, blocks: 1, lanes, dense: 0 }),
                }
            }
            merge(&mut stretches);
            classes.push(DenseClass { base: r.base, hashes: r.hashes, real: r.real, blocks: r.blocks, stretches, lane16, calls, per_child: r.per_child() });
        }
        // `D`'s order: class by class, stretch by stretch, and a stretch's
        // copies side by side, one a child (`docs/hash-layout.md` §8.1): a
        // stretch and its copies are then one run of `D`, so the unpack
        // matrix takes the child as one more digit of one piece set.
        for (g, a) in lay.groups.iter().enumerate() {
            for ci in 0..a.one {
                let copies: Vec<usize> = (0..a.copies).map(|c| lay.region(g, ci, c)).collect();
                let copies = if classes[a.first + ci].per_child { &copies[..] } else { &copies[..1] };
                for k in 0..classes[a.first + ci].stretches.len() {
                    for &r in copies {
                        let real = classes[r].real;
                        let s = &mut classes[r].stretches[k];
                        s.dense = at;
                        at += 64 * s.lanes * real * s.blocks;
                        if real > 0 && s.lanes > 0 {
                            segments.push(Segment { class: r, stretch: k });
                        }
                    }
                }
            }
        }
        Self { nu: lay.nu, classes, segments, n_bits: at, aux: 0, transcripts: Vec::new(), groups: lay.groups.clone() }
    }

    /// This layout with a child verifier's `Aux` block committed before `D`:
    /// `cells` field elements of 128 bits, cell `c`'s bit `u` at run bit
    /// `128·c + u`, and `D` from run bit `128·cells` ([`Self::start`]).
    pub fn after_aux(mut self, cells: usize) -> Self {
        self.aux = cells;
        self
    }

    /// The `Aux` cells committed before `D`: zero for a level that carries
    /// no child verifier.
    pub fn aux_cells(&self) -> usize {
        self.aux
    }

    /// Where `D` starts in the committed run: `128·`[`Self::aux_cells`], a
    /// multiple of a lane.
    pub fn start(&self) -> usize {
        128 * self.aux
    }

    /// The committed run's bits: the `Aux` block, then `D`.
    pub fn run_bits(&self) -> usize {
        self.start() + self.n_bits
    }

    /// Bits of `D`.
    pub fn n_bits(&self) -> usize {
        self.n_bits
    }

    /// Real instances `D` holds: `real` hashes in each block of each class.
    pub fn instances(&self) -> usize {
        self.classes.iter().map(|c| c.real * c.blocks).sum()
    }

    /// Live lanes of block `j` of class `class`.
    pub fn lanes(&self, class: usize, j: usize) -> usize {
        self.classes[class].lanes(j)
    }

    /// Dense bit offset of real instance `(class, j, h)`.
    pub fn offset(&self, class: usize, j: usize, h: usize) -> usize {
        self.classes[class].offset(j, h)
    }

    /// The committed run as the shape search takes it (the `Aux` block and
    /// `D`, [`Self::run_bits`] zero-padded to the unit, one committed cell,
    /// contract §4) with no pattern, and the proof's field-valued slots.
    pub fn witness(&self, n_slots: usize) -> morps_core::cs::Witness {
        let unit = PACKING;
        morps_core::cs::Witness::new(self.run_bits().max(1).next_multiple_of(unit), unit).with_slots(n_slots)
    }

    /// Dense bit → `X` cell: `4096·instance + cell(x, y, z)` with instance
    /// `base + j·hashes + h`, or `None` past `D`. No table over either index.
    pub fn dense_to_cell(&self, d: usize) -> Option<usize> {
        if d >= self.n_bits {
            return None;
        }
        let stretch = |s: &Segment| &self.classes[s.class].stretches[s.stretch];
        let seg = &self.segments[self.segments.partition_point(|s| stretch(s).dense <= d) - 1];
        let (c, s) = (&self.classes[seg.class], stretch(seg));
        let k = d - s.dense;
        let per = 64 * s.lanes;
        let (i, rem) = (k / per, k % per);
        let (lane, z) = (rem >> 6, rem & 63);
        let (j, h) = (s.first + i / c.real, i % c.real);
        let instance = c.instance(j, h);
        Some((instance << STATE_VARS) | Lane::new(lane).cell(z))
    }

    /// `X` cell → dense bit, or `None` at every cell `D` does not hold (ghost
    /// and grid-padding cells, pad instances, lanes past a block's live
    /// prefix).
    #[cfg(any(test, feature = "testing"))]
    pub fn cell_to_dense(&self, c: usize) -> Option<usize> {
        let (instance, cell) = (c >> STATE_VARS, c & ((1 << STATE_VARS) - 1));
        let (lane, z) = Lane::of_cell(cell)?;
        let lane = lane.index();
        let k = self.classes.iter().find(|k| (k.base..k.base + k.span()).contains(&instance))?;
        let rel = instance - k.base;
        if rel >= k.span() {
            return None;
        }
        let (j, h) = (rel / k.hashes, rel % k.hashes);
        if j >= k.blocks || h >= k.real || lane >= k.lanes(j) {
            return None;
        }
        Some(k.offset(j, h) + 64 * lane + z)
    }
}

/// Pack `D` from the real permutation inputs in `D`'s order
/// ([`crate::keccak::sponge::dense_inputs`]) as words, dense bit `d` at word
/// `d / 64`, bit `d % 64`; each word is one lane of `X + c` (`c` is nonzero
/// on a live lane only at a transcript block inside a wide call, lane 16).
///
/// Every dropped lane equals the same lane of `c` (contract §2) for a true
/// statement: the transcript's lane 16 is the schedule's framing only for a
/// sponge that ran the schedule. A debug build of an honest prover checks it
/// (`morps_core::honest_assert_eq!`) and names the first class, block, hash
/// and lane that does not.
///
/// # Errors
///
/// If `states` is not one state per real instance.
pub fn pack(lay: &DenseLayout, states: &[State], scale: &crate::keccak::live::Live<morps_core::F128>) -> Result<Vec<u64>, String> {
    if states.len() != lay.instances() {
        return Err(format!("dense pack: {} states, the layout holds {} real instances", states.len(), lay.instances()));
    }
    let mut out = vec![0u64; lay.n_bits / 64];
    let mut next = states.iter();
    for (ci, c) in lay.classes.iter().enumerate() {
        if c.real == 0 {
            continue;
        }
        for j in 0..c.blocks {
            let (live, side) = (c.lanes(j), c.side(j));
            for h in 0..c.real {
                let st = next.next().expect("counted above");
                // An instance whose constants are scaled by zero has none.
                let side = if scale.on(c.instance(j, h)) { side } else { 0 };
                let at = if live > 0 { c.offset(j, h) / 64 } else { 0 };
                for (l, &v) in st.lanes().iter().enumerate() {
                    let want = if l == SIDE_LANE { side } else { 0 };
                    if l < live {
                        out[at + l] = v ^ want;
                        continue;
                    }
                    morps_core::honest_assert_eq!(v, want, "dense pack: class {ci} block {j} hash {h} lane {l} is dropped, and not c's");
                }
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------- the constant

/// `c`'s closed-form part per class: lane 16 of block 0 of each real hash
/// ([`DenseClass::lane16`]), one word per class in index order (zero for
/// the transcript). Bit `z` is cell `cell(1, 3, z)`, i.e.
/// [`crate::keccak::layout::rate_bit_cell`]`(128 + z / 8, z % 8)`.
#[cfg(any(test, feature = "testing"))]
pub fn constant_bits(lay: &DenseLayout) -> Vec<u64> {
    lay.classes.iter().map(|c| c.lane16).collect()
}

/// `c` as a dense table over `X`'s cells, `2^(nu + 12)` entries: the test
/// reference for [`constant_mle`].
#[cfg(any(test, feature = "testing"))]
pub fn constant_table(lay: &DenseLayout) -> Vec<F128> {
    let mut t = vec![F128::ZERO; 1usize << (lay.nu + STATE_VARS)];
    for c in &lay.classes {
        for j in 0..c.blocks {
            let side = c.side(j);
            for h in 0..c.real {
                for z in (0..64).filter(|z| (side >> z) & 1 == 1) {
                    let cell = crate::keccak::layout::rate_bit_cell(MESSAGE_RATE + z / 8, z % 8);
                    t[(c.instance(j, h) << STATE_VARS) | cell] = F128::ONE;
                }
            }
        }
    }
    t
}

impl DenseLayout {
    /// The framing leaf's inputs at a point over `X`'s coordinates: `z`,
    /// then the child's coordinates, or zero for each over a ragged child
    /// axis, then the transcript's `(h, j)` box bits, the instance bits
    /// below its region's size (`FixedClaimSpec::leaf_point`): one child's rows, which every
    /// child's are (the framing claim's box,
    /// `region::fixed`'s `FixedLeaf` over
    /// [`Kind::Framing`](crate::keccak::region::fixed::Kind)), of group
    /// `g`'s transcript. Empty without a transcript.
    pub fn framing_point<R: Arith>(&self, g: usize, point: &[R]) -> Vec<R> {
        let Some(&t) = self.transcripts.get(g) else { return Vec::new() };
        let (c, a) = (&self.classes[t], &self.groups[g]);
        let local = c.span().trailing_zeros() as usize;
        let Coords { z, instance: inst, .. } = layout::split(point, self.nu);
        let full = a.copies.is_power_of_two();
        z.iter().cloned().chain(inst[a.lg_copy..a.lg].iter().map(|r| if full { r.clone() } else { R::zero() })).chain(inst[..local].iter().cloned()).collect()
    }
}

/// `c̃` at a point over `X`'s `nu + 12` coordinates, LSB-first
/// (`z ‖ x ‖ y ‖ instance`, [`crate::keccak::layout::point`]):
///
/// ```text
/// c̃(p) = eq(p_x, 1)·eq(p_y, 3) · Σ_class mass_class(p_inst) · patterñ_class(p_z)
/// ```
///
/// with `mass` the eq mass of the class's block-0 real instances
/// `[base, base + real)` ([`crate::keccak::region::range_mass`]) and `patterñ` the
/// MLE of its lane-16 word over `z` ([`crate::keccak::region::bits_mle_in`]);
/// and the transcript's part, the framing vector's extension: `framing`,
/// the framing leaf at [`DenseLayout::framing_point`]`(p)` (zero without a
/// transcript), times `eq` of the instance bits above the box at the
/// transcript's base. Generic over [`Arith`].
pub fn constant_mle<R: Arith>(lay: &DenseLayout, point: &[R], framing: &[R], live: &crate::keccak::live::Live<R>) -> R {
    let Coords { z, x, y, instance: inst, .. } = layout::split(point, lay.nu);
    let one = R::one();
    let not = |r: &R| one.add(r);
    // `eq` of the coordinates `rho` against the bits of `at` from bit `from`.
    let at_bits = |v: R, rho: &[R], at: usize, from: usize| {
        rho.iter().enumerate().fold(v, |a, (k, r)| a.mul(&if (at >> (from + k)) & 1 == 1 { r.clone() } else { not(r) }))
    };
    // Every child's copy of a class holds the class's constant times the
    // child's scale (`docs/recursion.md` §8): one mass over a child's
    // axis, times the scales' extension over the child axis.
    let range = |lg: usize, lo: usize, hi: usize, rho: &[R]| crate::keccak::region::range_mass(&morps_cart::affine::Field::range(lg, lo, hi, 1), rho);
    // Each group's part over its window, times its window's indicator
    // (`docs/lowering.md` §5.2, G6): no factor for a group that fills the axis.
    let mut total: Option<R> = None;
    for (g, a) in lay.groups.iter().enumerate() {
        let live = live.group(g);
        let top = &inst[a.lg_copy..a.lg];
        let mut acc = match lay.transcripts.get(g) {
            Some(&t) => {
                let c = &lay.classes[t];
                let local = c.span().trailing_zeros() as usize;
                // One child's framing, times the children's scales below.
                live.scaled(&at_bits(framing[g].clone(), &inst[local..a.lg_copy], c.base - a.base, local), top)
            }
            None => R::zero(),
        };
        for c in &lay.classes[a.first..a.first + a.one] {
            if c.lane16 == 0 || c.real == 0 {
                continue;
            }
            let mass = if c.per_child {
                live.scaled(&range(a.lg_copy, c.base - a.base, c.base - a.base + c.real, &inst[..a.lg_copy]), top)
            } else {
                range(a.lg, c.base - a.base, c.base - a.base + c.real, &inst[..a.lg])
            };
            let pattern = crate::keccak::region::bits_mle_in(&morps_core::bits::Bits::view(&[c.lane16], 64), z);
            acc = acc.add(&mass.mul(&pattern));
        }
        let part = at_bits(acc, &inst[a.lg..], a.base, a.lg);
        total = Some(match total {
            None => part,
            Some(t) => t.add(&part),
        });
    }
    let acc = total.unwrap_or_else(R::zero);
    if acc.is_zero() {
        return acc;
    }
    // Lane 16 is x = 1 (bits 1,0,0) and y = 3 (bits 1,1,0).
    let lane = x[0].mul(&not(&x[1])).mul(&not(&x[2])).mul(&y[0]).mul(&y[1]).mul(&not(&y[2]));
    acc.mul(&lane)
}

// ---------------------------------------------------------- the box

/// Where the committed run sits in the bit box (contract §4): run bit `i`
/// at the region's `i`-th committed bit, row-major, 128 bits a cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseBox {
    /// Box bits to a box row, every one committed: `128·2^log_cols`.
    row_bits: usize,
    /// Committed rows.
    p_rows: usize,
    /// The box's variables: `7 + log_cols + log_rows`.
    nu: usize,
}

impl DenseBox {
    /// The box of `grid`, its committed `P`-rows whole rows: its rows are
    /// whole cells, so whole lanes.
    pub fn new(grid: &morps_core::cs::Grid) -> Self {
        let row_bits = PACKING << grid.log_wit_cols;
        let nu = morps_field::LOG_PACKING + grid.log_wit_cols + morps_core::mle::log2_ceil(grid.p_rows);
        Self { row_bits, p_rows: grid.committed, nu }
    }

    /// The box's variables — the unpack matrix's column cube.
    pub fn nu(&self) -> usize {
        self.nu
    }

    /// Bits the region commits: `p_rows · w · 2^log_cols`.
    pub fn capacity(&self) -> usize {
        self.p_rows * self.row_bits
    }

    /// Run bit at box bit `b` — the same bit, the run filling whole rows —
    /// or `None` past the region's committed rows (which block of the run
    /// it is, and the run's own end, are the caller's checks).
    pub fn dense_bit(&self, b: usize) -> Option<usize> {
        (b < self.capacity()).then_some(b)
    }

    /// The run's words (`morps_snark::recursion::proof::deployed_words`) scattered into the
    /// whole box, `2^nu` bits, box bit `i` at word `i / 64`. Rows past the
    /// region's `p_rows` are zero: the virtual rows (`docs/zk-lincheck.md`
    /// §1).
    pub fn words(&self, dense: &[u64]) -> Vec<u64> {
        assert!(dense.len() * 64 <= self.capacity(), "the run does not fit the region");
        let mut out = vec![0u64; (1usize << self.nu).div_ceil(64)];
        out[..dense.len()].copy_from_slice(dense);
        out
    }
}

// ---------------------------------------------------------- the matrix

/// Emit `G` (contract §5): the unpack matrix from the region's box bits to
/// `X`'s `2^(nu + 12)` cells, one 1 per dense bit, named
/// [`crate::keccak::cart::X_GATHER`]. The `z` axis is a replicated 6-bit block
/// pair, and the body a balanced `Sum` of one `Affine::Pair` node per
/// piece (`pieces`), each over lanes: `X`'s `nu + 6` lane-slot bits, the
/// box's `nu_box − 6` lane bits. The file is minor 1, the `Affine` node's
/// (`docs/cart-format.md` §3.2). `lay` must be the layout `dense` was
/// built from.
///
/// # Errors
///
/// A layout that is not `lay`'s, a `D` that does not fit the box, and
/// `pieces`'.
pub fn dense_gather_artifact_in(lay: &Layout, dense: &DenseLayout, bx: DenseBox) -> Result<Vec<u8>, String> {
    if lay.nu != dense.nu || lay.classes.len() != dense.classes.len() {
        return Err("dense_gather_artifact_in: the dense layout is not this layout's".into());
    }
    let err = |e: morps_cart::Error| e.to_string();
    let lane_vars = bx.nu().checked_sub(6).ok_or("a box narrower than one lane")? as u32;
    let mut bld = Builder::new();
    // Block 0 is the low bits on both sides: a row is `z + 64·(lane slot
    // + 64·instance)` and a column `z + 64·box lane`.
    let rows = bld.space("padded", &[("z", 6), ("lane", 6), ("instance", lay.nu as u32)]).map_err(err)?;
    let cols = bld.space("box", &[("z", 6), ("lane", lane_vars)]).map_err(err)?;
    let nodes =
        pieces(dense, bx)?.into_iter().map(|(r, c)| bld.affine(&Affine::Pair((*r).clone(), (*c).clone())).map_err(err)).collect::<Result<Vec<_>, _>>()?;
    let body = bld.sum_all(&nodes).ok_or("an unpack matrix with no dense bits")?;
    bld.matrix(crate::keccak::cart::X_GATHER, rows, cols, &[Repl { row_block: 0, col_block: 0 }], body).map_err(err)?;
    Ok(bld.build())
}

// ---------------------------------------------------------- the pieces

/// `X`'s lane slots to an instance: `2^12` cells over 64-bit lanes.
const SLOTS: usize = 1 << (STATE_VARS - 6);

/// The most states the pieces keeping a block or repetition field may
/// walk at, summed over the pieces ([`cut_specs`],
/// [`morps_cart::affine::live`]); past it, or past what one piece set a
/// value would walk in all, the field is cut, one piece set a value.
const BLOCK_FIELD_CAP: usize = 1 << 12;

/// A [`DenseStretch`] of `D` as mixed-radix digits over lanes. Rows are
/// `X`'s lane slots (64 per instance) and columns the box's lanes. Digit 0
/// is the lane inside an instance (radix `lanes`); each further digit is
/// `(radix, row stride, column stride)`: the hash `h` (64, `lanes`), the
/// block `j − first` (`64·hashes`, `lanes·real`), and in a period
/// ([`periods`]) the repetition (`64·hashes·P`, the period's dense lanes).
struct Stretch {
    /// Live lanes per instance: digit 0's radix.
    lanes: usize,
    /// `(radix, row stride, column stride)` of each digit above the lane.
    digits: Vec<(usize, usize, usize)>,
    /// The `X` lane slot of lane 0 of the stretch's first instance.
    row0: usize,
    /// The dense lane of the same lane.
    d0: usize,
}

/// **A class's stretches as periods** (`docs/hash-layout.md` §8.4): from
/// each stretch in order, the group of `k` stretches that repeats most often
/// back to back (by lane count and blocks), as `(k, repetitions)`, the most
/// stretches covered and the shortest group on a tie; `(1, 1)` where nothing
/// repeats.
fn periods(st: &[DenseStretch]) -> Vec<(usize, usize)> {
    let same = |a: &DenseStretch, b: &DenseStretch| (a.lanes, a.blocks) == (b.lanes, b.blocks);
    let mut out = Vec::new();
    let mut i = 0;
    while i < st.len() {
        let reps = |k: usize| 1 + (1..).take_while(|r| i + (r + 1) * k <= st.len() && (0..k).all(|t| same(&st[i + t], &st[i + r * k + t]))).count();
        let (k, r) = (1..=(st.len() - i) / 2).map(|k| (k, reps(k))).fold((1, 1), |best, g| if g.1 > 1 && g.0 * g.1 > best.0 * best.1 { g } else { best });
        out.push((k, r));
        i += k * r;
    }
    out
}

impl Stretch {
    /// The stretches of `dense`, in dense order, their lanes counted in the
    /// committed run, each period's stretches with the repetition digit.
    fn of(dense: &DenseLayout) -> Vec<Self> {
        let s = dense.start();
        let mut out = Vec::new();
        // A class every child has is one stretch set, the child a digit
        // above the blocks: a copy's rows are one child's axis on, and its
        // lanes of `D` follow the copy before's.
        for (a, c) in dense.groups.iter().flat_map(|a| dense.classes[a.first..a.first + a.one].iter().map(move |c| (a, c))).filter(|(_, c)| c.real > 0) {
            let copies = if c.per_child { a.copies } else { 1 };
            let mut i = 0;
            for (k, r) in periods(&c.stretches) {
                let group = &c.stretches[i..i + k];
                let blocks: usize = group.iter().map(|st| st.blocks).sum();
                let lanes: usize = group.iter().map(|st| st.lanes * st.blocks * c.real * copies).sum();
                for st in group.iter().filter(|st| st.lanes > 0) {
                    let mut digits = vec![(c.real, SLOTS, st.lanes), (st.blocks, c.hashes * SLOTS, st.lanes * c.real)];
                    if copies > 1 {
                        digits.push((copies, SLOTS << a.lg_copy, st.lanes * c.real * st.blocks));
                    }
                    if r > 1 {
                        digits.push((r, blocks * c.hashes * SLOTS, lanes));
                    }
                    out.push(Self { lanes: st.lanes, digits, row0: (c.base + st.first * c.hashes) * SLOTS, d0: (s + st.dense) / 64 });
                }
                i += k * r;
            }
        }
        out
    }

    /// Radices, lane first.
    fn radices(&self) -> Vec<usize> {
        std::iter::once(self.lanes).chain(self.digits.iter().map(|d| d.0)).collect()
    }

    /// Lanes of `D` the stretch spans.
    fn units(&self) -> usize {
        self.radices().iter().product()
    }

    /// `(row stride, column stride)` of digit `k ≥ 1`, in lanes.
    fn strides(&self, k: usize) -> (usize, usize) {
        let (_, row, col) = self.digits[k - 1];
        (row, col)
    }
}

/// One box of a mixed-radix range ([`decompose`]): digit `level` runs
/// `[lo, hi)`, every digit below it runs whole, the digits above are
/// `fixed` (top digit first).
#[derive(Clone, Debug)]
struct Cut {
    level: usize,
    lo: usize,
    hi: usize,
    fixed: Vec<usize>,
}

/// A range `[lo, hi)` of a mixed-radix index as boxes: at most two per
/// digit (the ragged head, the whole middle, the ragged tail).
fn decompose(radices: &[usize], lo: usize, hi: usize, prefix: &mut Vec<usize>, out: &mut Vec<Cut>) {
    if lo >= hi {
        return;
    }
    let k = radices.len() - 1;
    if k == 0 {
        out.push(Cut { level: 0, lo, hi, fixed: prefix.clone() });
        return;
    }
    let b: usize = radices[..k].iter().product();
    let (lq, hq) = (lo / b, (hi - 1) / b);
    if lq == hq {
        prefix.push(lq);
        decompose(&radices[..k], lo % b, (hi - 1) % b + 1, prefix, out);
        prefix.pop();
        return;
    }
    let (mut first, last) = (lq, hi / b);
    if !lo.is_multiple_of(b) {
        prefix.push(lq);
        decompose(&radices[..k], lo % b, b, prefix, out);
        prefix.pop();
        first += 1;
    }
    if first < last {
        out.push(Cut { level: k, lo: first, hi: last, fixed: prefix.clone() });
    }
    if !hi.is_multiple_of(b) {
        prefix.push(hi / b);
        decompose(&radices[..k], 0, hi % b, prefix, out);
        prefix.pop();
    }
}

/// A piece before it is an accessor pair: the shared box as `(count, row
/// stride, column stride)` per field, and the two offsets.
struct Spec {
    fields: Vec<(usize, usize, usize)>,
    row: usize,
    col: usize,
}

impl Spec {
    /// The accessor pair, fields of one value dropped.
    fn pair(&self, nu_rows: usize, nu_cols: usize) -> Result<(Accessor, Accessor), String> {
        let kept: Vec<&(usize, usize, usize)> = self.fields.iter().filter(|f| f.0 > 1).collect();
        let side = |bits: usize, off: usize, pick: fn(&(usize, usize, usize)) -> usize| {
            Accessor::new(bits, off, kept.iter().map(|f| Field::new(morps_core::mle::log2_ceil(f.0), f.0, pick(f))).collect())
        };
        let rows = side(nu_rows, self.row, |f| f.1).map_err(|e| format!("a piece's row side: {e}"))?;
        let cols = side(nu_cols, self.col, |f| f.2).map_err(|e| format!("a piece's column side: {e}"))?;
        Ok((rows, cols))
    }

    /// Dense lanes the piece covers.
    fn lanes(&self) -> usize {
        self.fields.iter().map(|f| f.0).product()
    }
}

/// `G` as [`Accessor`] pairs over lanes (contract §5), what
/// [`dense_gather_artifact_in`] writes one `Affine::Pair` node each: a sum
/// of pieces, each one box of local coordinates under two affine maps (rows
/// into `X`'s lane slots, columns into the box's lanes). Per stretch:
///
/// * a stretch of one block: the full lane rows (`x < 5, y < ⌊L/5⌋,
///   h < real`) and the partial row (`x < L mod 5, h`), at most two pieces;
/// * a longer stretch: the same with `j − first` as a field;
/// * a stretch of a period ([`periods`]): the same with the repetition as
///   one more field;
///
/// a field kept while the pieces' walks' live states
/// ([`morps_cart::affine::live`]) are at most `BLOCK_FIELD_CAP` in all and
/// at most what cutting would walk, else cut one piece set a value. The
/// region commits its box's whole rows, so a box lane is its dense lane.
///
/// # Errors
///
/// A `D` that does not fit the region, a piece that is not an accessor
/// pair, and pieces that do not cover `D` exactly.
fn pieces(dense: &DenseLayout, bx: DenseBox) -> Result<Vec<(Accessor, Accessor)>, String> {
    if dense.run_bits() > bx.capacity() {
        return Err(format!("{} run bits (Aux and D) do not fit a region of {} committed bits", dense.run_bits(), bx.capacity()));
    }
    let (lane_rows, lane_cols) = (dense.nu + STATE_VARS - 6, bx.nu() - 6);
    let mut pieces = Vec::new();
    let mut covered = 0usize;
    for st in Stretch::of(dense) {
        let mut cuts = Vec::new();
        decompose(&st.radices(), 0, st.units(), &mut Vec::new(), &mut cuts);
        for cut in cuts {
            for sp in cut_specs(&st, &cut, lane_rows, lane_cols)? {
                covered += 64 * sp.lanes();
                pieces.push(sp.pair(lane_rows, lane_cols)?);
            }
        }
    }
    if covered != dense.n_bits() {
        return Err(format!("the pieces cover {covered} dense bits of {}", dense.n_bits()));
    }
    Ok(pieces)
}

/// The specs of one cut, with the block-field decision taken for a cut
/// whose ranged digit is above the hash.
fn cut_specs(st: &Stretch, cut: &Cut, lane_rows: usize, lane_cols: usize) -> Result<Vec<Spec>, String> {
    let whole = specs(st, cut);
    if cut.level < 2 || cut.hi - cut.lo == 1 {
        return Ok(whole);
    }
    let states = |specs: &[Spec]| -> Option<usize> {
        specs.iter().try_fold(0usize, |acc, sp| {
            let (r, c) = sp.pair(lane_rows, lane_cols).ok()?;
            Some(acc + affine::live(&Affine::Pair((*r).clone(), (*c).clone())).ok()?)
        })
    };
    // One piece per value of the ranged digit, the digit below it whole:
    // the first one's cost, times the count, is what cutting would run.
    let per = |v: usize| {
        let mut fixed = cut.fixed.clone();
        fixed.push(v);
        Cut { level: cut.level - 1, lo: 0, hi: st.radices()[cut.level - 1], fixed }
    };
    let cut_cost = states(&specs(st, &per(cut.lo))).map(|s| s * (cut.hi - cut.lo));
    let keep = match (states(&whole), cut_cost) {
        (Some(w), Some(c)) => w <= BLOCK_FIELD_CAP && w <= c,
        (Some(w), None) => w <= BLOCK_FIELD_CAP,
        (None, _) => false,
    };
    if keep {
        return Ok(whole);
    }
    let mut out = Vec::new();
    for v in cut.lo..cut.hi {
        out.extend(cut_specs(st, &per(v), lane_rows, lane_cols)?);
    }
    Ok(out)
}

/// One cut as specs over lanes: the lane digit as `x`/`y` boxes (at most
/// two), the whole digits between, the ranged digit, and the fixed digits
/// as offsets.
fn specs(st: &Stretch, cut: &Cut) -> Vec<Spec> {
    let top = st.digits.len();
    let (mut row, mut col) = (st.row0, st.d0);
    // Fixed digits, top first.
    for (i, &v) in cut.fixed.iter().enumerate() {
        let (rs, cs) = st.strides(top - i);
        row += v * rs;
        col += v * cs;
    }
    let mut above: Vec<(usize, usize, usize)> = Vec::new();
    let lanes = if cut.level == 0 {
        (cut.lo, cut.hi)
    } else {
        for k in 1..cut.level {
            let (rs, cs) = st.strides(k);
            above.push((st.digits[k - 1].0, rs, cs));
        }
        let (rs, cs) = st.strides(cut.level);
        row += cut.lo * rs;
        col += cut.lo * cs;
        above.push((cut.hi - cut.lo, rs, cs));
        (0, st.lanes)
    };
    // The lanes `[a, b)` of one instance as `x`/`y` boxes: lane
    // `l = x + 5y` is lane slot `x + 8y` and dense lane `l`, a `y` row
    // `GRID_ROW` slots and `PACKED_ROW` dense lanes.
    const GRID_ROW: usize = 8;
    const PACKED_ROW: usize = 5;
    let mut lane_cuts = Vec::new();
    decompose(&[5, 5], lanes.0, lanes.1, &mut Vec::new(), &mut lane_cuts);
    lane_cuts
        .into_iter()
        .map(|lc| {
            let mut fields = Vec::new();
            let (r, c) = if lc.level == 0 {
                let y = lc.fixed[0];
                fields.push((lc.hi - lc.lo, 1, 1));
                (lc.lo + GRID_ROW * y, lc.lo + PACKED_ROW * y)
            } else {
                fields.push((5, 1, 1));
                fields.push((lc.hi - lc.lo, GRID_ROW, PACKED_ROW));
                (GRID_ROW * lc.lo, PACKED_ROW * lc.lo)
            };
            fields.extend(above.iter().copied());
            Spec { fields, row: row + r, col: col + c }
        })
        .collect()
}

/// `G`'s extension as the prover's closed form: the file's `Affine` nodes
/// walked ([`morps_cart::AffineMle`]), shared by every fold of the
/// matrix and every rider it hands one to.
struct UnpackMle(std::sync::Arc<morps_cart::AffineMle>);

impl morps_sumcheck::matrix::ClosedMle for UnpackMle {
    fn mle(&self, row: &[F128], col: &[F128]) -> F128 {
        self.0.mle(row, col)
    }

    /// A rider's round moves a coordinate or two: the rider holds its own
    /// walks of the nodes and pays the steps between
    /// (`docs/affine-walk.md` §2.10).
    fn at_row(self: Box<Self>, row: Vec<F128>) -> morps_sumcheck::matrix::RiderEval {
        let mut last = morps_cart::LocalSum::default();
        Box::new(move |col: &[F128]| self.0.mle_after(&mut last, &row, col))
    }

    /// [`Self::at_row`]'s mirror.
    fn at_col(self: Box<Self>, col: Vec<F128>) -> morps_sumcheck::matrix::RiderEval {
        let mut last = morps_cart::LocalSum::default();
        Box::new(move |row: &[F128]| self.0.mle_after(&mut last, row, &col))
    }
}

/// `G` for the prover, every face the deployed level asks of it: the
/// applies are the parsed artifact's reader ([`morps_sumcheck::matrix::CartFold`]) and
/// [`FoldMatrixProver::closed_mle`](morps_sumcheck::matrix::FoldMatrixProver::closed_mle)
/// its `Affine` nodes walked, so what the prover folds is what the
/// configuration's content hash names; the column face is arithmetic on
/// the [`DenseLayout`] (box bit → dense bit, [`DenseBox::dense_bit`] →
/// cell, [`DenseLayout::dense_to_cell`]). `G` is deferred, by content hash;
/// the verifier never sees this.
pub struct DenseFold<'a> {
    fold: morps_sumcheck::matrix::CartFold<'a>,
    dense: DenseLayout,
    bx: DenseBox,
    mle: std::sync::Arc<morps_cart::AffineMle>,
}

impl<'a> DenseFold<'a> {
    /// Over `mx`, the parsed [`dense_gather_artifact_in`] of `dense` in
    /// `bx`, its nodes read here.
    ///
    /// # Errors
    ///
    /// As [`Self::with_mle`], and a body that is not all `Affine`.
    pub fn new(mx: morps_cart::Matrix<'a>, dense: &DenseLayout, bx: DenseBox) -> Result<Self, String> {
        let mle = mx.affine_mle().ok_or("the unpack matrix's body is not all Affine")?;
        Self::with_mle(mx, std::sync::Arc::new(mle), dense, bx)
    }

    /// [`Self::new`] over nodes already read, shared by every fold of
    /// one file: `mle` must be [`morps_cart::Matrix::affine_mle`] of a matrix
    /// of the same file as `mx`.
    ///
    /// # Errors
    ///
    /// A matrix whose two cubes are not the dense layout's.
    pub fn with_mle(mx: morps_cart::Matrix<'a>, mle: std::sync::Arc<morps_cart::AffineMle>, dense: &DenseLayout, bx: DenseBox) -> Result<Self, String> {
        let want = (1u64 << (dense.nu + STATE_VARS), 1u64 << bx.nu());
        if (mx.num_rows(), mx.num_cols()) != want {
            return Err(format!("the matrix is {} × {}, the dense layout's is {} × {}", mx.num_rows(), mx.num_cols(), want.0, want.1));
        }
        Ok(Self { fold: morps_sumcheck::matrix::CartFold { mx }, dense: dense.clone(), bx, mle })
    }

    /// The row `G` reads column (box bit) `c` from, if any: none on the
    /// `Aux` block the run holds before `D`.
    pub fn row_of(&self, c: usize) -> Option<usize> {
        self.dense.dense_to_cell(self.bx.dense_bit(c)?.checked_sub(self.dense.start())?)
    }
}

impl morps_sumcheck::matrix::FoldMatrixProver for DenseFold<'_> {
    fn nu_rows(&self) -> usize {
        self.dense.nu + STATE_VARS
    }
    fn nu_cols(&self) -> usize {
        self.bx.nu()
    }
    fn apply(&self, w: &[F128]) -> Vec<F128> {
        self.fold.apply(w)
    }
    fn apply_transpose(&self, w: &[F128]) -> Vec<F128> {
        self.fold.apply_transpose(w)
    }
    fn closed_mle(&self) -> Option<Box<dyn morps_sumcheck::matrix::ClosedMle>> {
        Some(Box::new(UnpackMle(self.mle.clone())))
    }
}

impl morps_sumcheck::matrix::ColumnWeight for DenseFold<'_> {
    fn column_weight(&self, rows: &morps_sumcheck::matrix::RowWeight<'_>, c: usize) -> F128 {
        self.row_of(c).map_or(F128::ZERO, |r| rows.at(r))
    }

    /// A box lane is a dense lane is a lane of `X`, so the columns of a block
    /// inside one box lane read consecutive rows: one
    /// [`RowWeight::add_range`](morps_sumcheck::matrix::RowWeight::add_range) per
    /// lane the block meets.
    fn column_weight_block(&self, rows: &morps_sumcheck::matrix::RowWeight<'_>, c0: usize, scale: F128, out: &mut [F128]) {
        let c1 = c0 + out.len();
        let mut c = c0;
        while c < c1 {
            let end = ((c | 63) + 1).min(c1);
            if let Some(r) = self.row_of(c) {
                rows.add_range(r, scale, &mut out[c - c0..end - c0]);
            }
            c = end;
        }
    }

    /// Under a split weight a lane's 64 rows share every coordinate above
    /// the lane's bit index, so each row term is one lane term: its `eq`
    /// over the six low coordinates the slots, the rest the lane's weight.
    fn lanes(&self, rows: &morps_sumcheck::matrix::RowWeight<'_>, c0: usize, out: &mut morps_sumcheck::matrix::Lanes) {
        use rayon::prelude::*;
        let n = 1usize << self.bx.nu();
        let morps_sumcheck::matrix::RowWeight::Split { terms } = rows else {
            return out.columns(c0, n, |c, w| self.column_weight_block(rows, c, F128::ONE, w));
        };
        assert!(c0.is_multiple_of(64) && n >= 64, "DenseFold: the box holds whole lanes");
        for t in terms.iter() {
            let (slot, eq) = t.eq.split_low(6);
            let slot: morps_sumcheck::matrix::Slots = slot.try_into().expect("64 slots");
            out.term(&slot)[c0 / 64..][..n / 64].par_iter_mut().enumerate().for_each(|(lane, o)| {
                if let Some(r) = self.row_of(64 * lane) {
                    debug_assert!(r.is_multiple_of(64), "a box lane is a lane of X");
                    *o += t.scale * eq.at(r >> 6);
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keccak::RATE_LANES;
    use crate::keccak::classes::TRANSCRIPT;
    use crate::keccak::region::fixtures::{Workload, duplex, duplex_children_workload, duplex_workload};
    use crate::keccak::sponge::{dense_inputs, witness_states};
    use morps_field::ZipEq;

    /// A box of rows of `2^log_cols` cells, tall enough for `n_bits`.
    fn tall_box(n_bits: usize, log_cols: usize) -> DenseBox {
        DenseBox::new(&morps_core::cs::Grid::new(n_bits.div_ceil(128 << log_cols).max(1), log_cols))
    }

    /// **The transcript's stretches, and `X = G·D + c` on it**: a block that
    /// opens a call commits at least its filled slots' lanes (block 0 the
    /// label's and the key's, a chained block the accumulator's and its
    /// items'; more where the merge rule took it into a wider stretch) and
    /// no lane 16, one inside a wide call all 25 lanes; unpacking `D` by
    /// [`DenseLayout::dense_to_cell`] and adding `c` is the padded input
    /// table bit for bit (so every dropped bit is `c`'s, the framing in lane
    /// 16, the empty slots and lanes 17–24 of an opening block included),
    /// [`DenseLayout::cell_to_dense`] inverts it, and the unpack matrix's
    /// pieces are the same map, at two row widths and after an `Aux`
    /// block. On the duplex fixture (three wide calls, steps of several
    /// element counts) and at two children.
    #[test]
    fn the_stretches_pack_and_unpack_a_chained_transcript() {
        let blocks = duplex().image.blocks();
        for w in [duplex_workload(), duplex_children_workload(2, |_, _| {})] {
            let Workload { tables, absorbed, .. } = w;
            let lay = &tables.layout.lay;
            let dense = DenseLayout::with_transcript(lay, TRANSCRIPT);
            let t = &dense.classes[TRANSCRIPT];
            let mut steps = std::collections::BTreeSet::new();
            for (j, block) in blocks.iter().enumerate().take(t.blocks) {
                let lanes = dense.lanes(TRANSCRIPT, j);
                match block.input {
                    Input::Continues => assert_eq!(lanes, LANES, "transcript block {j}"),
                    Input::Opens { slots } => {
                        steps.insert(slots);
                        assert!((2 * slots..SIDE_LANE + 1).contains(&lanes), "transcript block {j}: {lanes} lanes, {slots} slots");
                    }
                }
                assert_eq!(t.side(j), block.side, "c's lane 16 at block {j}");
            }
            assert!(steps.len() > 2, "steps of several element counts: {steps:?}");
            assert!(t.stretches.iter().any(|s| s.lanes < RATE_LANES && s.blocks > 1), "a stretch of steps: {:?}", t.stretches);

            let words = pack(&dense, &dense_inputs(lay, &absorbed), &crate::keccak::live::Live::ones(1, 0)).expect("pack");
            let (states, _) = witness_states(lay, &absorbed);
            let x = crate::keccak::layout::expand_packed_plain(&states.iter().flat_map(|s| s.lanes().to_vec()).collect::<Vec<_>>());
            let mut got: Vec<u64> =
                constant_table(&dense).chunks(64).map(|c| c.iter().enumerate().fold(0, |a, (i, v)| a | (u64::from(*v == F128::ONE) << i))).collect();
            for d in 0..dense.n_bits() {
                let cell = dense.dense_to_cell(d).expect("a dense bit's cell");
                assert_eq!(dense.cell_to_dense(cell), Some(d));
                got[cell / 64] ^= ((words[d / 64] >> (d % 64)) & 1) << (cell % 64);
            }
            assert_eq!(got, x, "X = G·D + c");

            for (aux, log_cols) in [(0, 5), (0, 4), (3, 5)] {
                let dl = dense.clone().after_aux(aux);
                let bx = tall_box(dl.run_bits(), log_cols);
                let mut seen = 0usize;
                for (rows, cols) in pieces(&dl, bx).expect("the pieces") {
                    for ((_, slot), (_, lane)) in rows.cells().zip_eq_lazy(cols.cells()) {
                        let d = bx.dense_bit(64 * lane).expect("a committed lane") - dl.start();
                        assert_eq!(dl.dense_to_cell(d).map(|c| c >> 6), Some(slot), "box lane {lane}");
                        seen += 1;
                    }
                }
                assert_eq!(64 * seen, dl.n_bits(), "the pieces cover D once");
            }
        }
    }

    /// **`c̃`'s transcript part is the framing leaf**: [`constant_mle`] with
    /// the framing vector's leaf at [`DenseLayout::framing_point`] is the MLE
    /// of [`constant_table`], at random points, on the duplex fixture and at
    /// two children.
    #[test]
    fn the_constant_reads_the_framing_through_its_leaf() {
        use morps_core::sym::Leaf;
        let mut s = morps_core::testing::SplitMix(0xF4A3);
        for w in [duplex_workload(), duplex_children_workload(2, |_, _| {})] {
            let layout = &w.tables.layout;
            let dense = DenseLayout::with_transcript(&layout.lay, TRANSCRIPT);
            let file = crate::keccak::region::fixed::vectors(layout);
            let leaf = crate::keccak::region::fixed::framing_leaf(layout, &file, 0).expect("the framing leaf");
            let table = constant_table(&dense);
            for _ in 0..3 {
                let p = s.point(dense.nu + STATE_VARS);
                let framing = leaf.eval(&dense.framing_point(0, &p));
                let live = crate::keccak::live::Live::ones_of(&layout.lay);
                assert_eq!(constant_mle(&dense, &p, &framing[..1], &live), morps_core::mle::eval_mle(&table, &p));
            }
        }
    }

    /// **`c̃` at two groups** (`docs/lowering.md` §5.2, G6): each group's
    /// part under its window, its framing its own leaf's, is the MLE of
    /// [`constant_table`].
    #[test]
    fn the_constant_at_two_groups_is_the_tables() {
        use morps_core::sym::Leaf;
        let mut s = morps_core::testing::SplitMix(0xF4A4);
        let w = crate::keccak::region::fixtures::two_groups_workload(&[F128::ONE, F128::ONE]);
        let layout = &w.tables.layout;
        let dense = DenseLayout::with_transcript(&layout.lay, TRANSCRIPT);
        let file = crate::keccak::region::fixed::vectors(layout);
        let table = constant_table(&dense);
        let live = crate::keccak::live::Live::ones_of(&layout.lay);
        for _ in 0..3 {
            let p = s.point(dense.nu + STATE_VARS);
            let framing: Vec<F128> = (0..2)
                .map(|g| crate::keccak::region::fixed::framing_leaf(layout, &file, g).expect("a framing leaf").eval(&dense.framing_point(g, &p))[0])
                .collect();
            assert_eq!(constant_mle(&dense, &p, &framing, &live), morps_core::mle::eval_mle(&table, &p));
        }
    }
}
