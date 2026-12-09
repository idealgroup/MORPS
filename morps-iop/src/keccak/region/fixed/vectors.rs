use morps_field::{ZipEq, eq_table};

use morps_core::F128;
use morps_core::bits::{Bits, CellSet};
use morps_hash::RATE;

use crate::keccak::layout::STATE_VARS;
use crate::keccak::region::layout::HashLayout;

use super::LANE_BITS;
use super::framing::Kind;
use super::spec::{FixedClaimSpec, side_lane, specs};

/// A public constant vector the verifier does not evaluate: its identity
/// is its content hash, its evaluation a claim the accumulator carries
/// (`docs/recursion.md` §6).
///
/// The index is the level's master rows, the `ν + 12` coordinates of the
/// virtual table `X` (row `cell + 4096·instance`, LSB-first,
/// `docs/selector-level.md` §5), so its file is a one-column matrix and a
/// contraction's param names its cells there ([`FixedLeaf`](super::FixedLeaf)). The column
/// is factored ([`VectorShape`]); every consumer walks the factors.
#[derive(Clone, Debug)]
pub struct FixedVector {
    /// What it is, as the digest's domain separator names it:
    /// `region.fixed.framing` or `region.fixed.label`.
    pub name: String,
    /// The index's width, `ν + 12` — `X`'s index.
    pub lg: usize,
    /// The column's factors.
    pub shape: VectorShape,
    /// The column itself, `2^lg` bits ([`VectorShape::column`]), written
    /// out on first read ([`Self::bits`]).
    bits: std::sync::OnceLock<Bits>,
    /// The column's rows, each distinct one once ([`Self::rows`]), built
    /// from [`Self::shape`] on first read.
    rows: std::sync::OnceLock<VectorRows>,
    /// Its identity: the CART content hash of the one-column matrix this
    /// vector is (`crate::keccak::cart::fixed_vectors_artifact`;
    /// `docs/cart-format.md` §5). A level declares it in
    /// `ProofConfig::vectors`, and the decider resolves it through its matrix
    /// store.
    pub digest: [u8; 32],
}

/// How a deferred vector's column factors over `X`'s index,
/// `cell + 4096·instance`: per-instance rows over one cell window, the
/// column's bit at `window[i] + 4096·instances[k]` bit `i` of row `k`,
/// zero elsewhere.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VectorShape {
    /// `window[i]` is the in-block cell ([`crate::keccak::layout::cell`]) of cut
    /// value `i`.
    pub window: Vec<usize>,
    /// The instance each row sits at, ascending.
    pub instances: Vec<usize>,
    /// The rows, `window.len()` bits each, row `k` at instance
    /// `instances[k]`.
    pub rows: Vec<Bits>,
}

impl VectorShape {
    /// Instance `h`'s row of the column, its `2^12` in-block cells: the
    /// column at `cell + 4096·h`, without the column.
    pub fn block_at(&self, h: usize) -> CellSet {
        match self.instances.binary_search(&h) {
            Ok(k) => row_block(&self.window, &self.rows[k]),
            Err(_) => CellSet::EMPTY,
        }
    }

    /// The dense column the factors scatter to, `2^lg` bits; the work is the
    /// support's.
    pub fn column(&self, lg: usize) -> Bits {
        let mut out = Bits::zeros(1 << lg);
        for (&h, row) in self.instances.iter().zip_eq(&self.rows) {
            for i in row.ones() {
                out.set((h << STATE_VARS) | self.window[i]);
            }
        }
        out
    }

    /// The column's extension at a point of `X`'s index, LSB-first, from the
    /// factors: `O(2^12 + 2^ν)`, never a fold over `2^(ν + 12)` entries.
    pub fn mle(&self, point: &[F128]) -> F128 {
        let (cell, inst) = point.split_at(STATE_VARS);
        let (ec, eh) = (eq_table(cell), eq_table(inst));
        self.instances.iter().zip_eq(&self.rows).fold(F128::ZERO, |acc, (&h, row)| {
            let inner = row.ones().fold(F128::ZERO, |a, i| a + ec[self.window[i]]);
            acc + eh[h] * inner
        })
    }
}

/// A per-instance row scattered onto the state's cells: bit `i` of `row`
/// at cell `window[i]`.
pub(crate) fn row_block(window: &[usize], row: &Bits) -> CellSet {
    let mut out = CellSet::EMPTY;
    for i in row.ones() {
        out.set(window[i]);
    }
    out
}

/// **A vector's column by instance rows, each distinct row held once**
/// ([`FixedVector::rows`]): the nonzero rows' in-block tables, and which of
/// them each instance carries: one per distinct schedule row (the framing's
/// and the label's repeat across blocks).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VectorRows {
    /// The distinct nonzero rows, in first-appearance order.
    pub distinct: Vec<CellSet>,
    /// Per instance of the column's index, the row it carries, or
    /// [`VectorRows::ZERO`] for an all-zero one.
    pub of: Vec<u32>,
}

impl VectorRows {
    /// An instance whose row is zero.
    pub const ZERO: u32 = u32::MAX;

    /// The rows of `shape` over `2^nu` instances, each nonzero row found by
    /// [`VectorShape::block_at`] at the instances the shape says are its
    /// support.
    fn of(shape: &VectorShape, nu: usize) -> Self {
        let mut of = vec![Self::ZERO; 1usize << nu];
        let mut distinct: Vec<CellSet> = Vec::new();
        let mut index: morps_core::fxhash::FxHashMap<CellSet, u32> = Default::default();
        for &h in &shape.instances {
            let row = shape.block_at(h);
            if row.live_len() == 0 {
                continue;
            }
            let next = u32::try_from(distinct.len()).expect("fewer distinct rows than u32::MAX");
            let id = *index.entry(row).or_insert_with(|| {
                distinct.push(row);
                next
            });
            of[h] = id;
        }
        Self { distinct, of }
    }
}

/// Two vectors are the same when their factors, identity and (where
/// either has been written out, perhaps edited) their columns are.
impl PartialEq for FixedVector {
    fn eq(&self, other: &Self) -> bool {
        (&self.name, self.lg, &self.shape, self.digest) == (&other.name, other.lg, &other.shape, other.digest)
            && (self.bits.get().is_none() && other.bits.get().is_none() || self.bits() == other.bits())
    }
}

impl Eq for FixedVector {}

impl FixedVector {
    /// The vector of its parts, as a holder kept them ([`vectors`]'s).
    pub fn of_parts(name: String, lg: usize, shape: VectorShape, digest: [u8; 32]) -> Self {
        Self { name, lg, shape, bits: std::sync::OnceLock::new(), rows: std::sync::OnceLock::new(), digest }
    }

    /// The column, `2^lg` bits ([`VectorShape::column`]), written out the
    /// first time it is read.
    pub fn bits(&self) -> &Bits {
        self.bits.get_or_init(|| self.shape.column(self.lg))
    }

    /// **Instance `h`'s row of the column**, its `2^12` in-block cells:
    /// the written-out column's where there is one (it may have been
    /// edited), else the factors' ([`VectorShape::block_at`]).
    pub fn block_at(&self, h: usize) -> CellSet {
        match self.bits.get() {
            Some(bits) => bits.slab(h),
            None => self.shape.block_at(h),
        }
    }

    /// **The column's rows, each distinct one once** ([`VectorRows`]), read off
    /// the factors on first use and kept with the vector — or `None` once
    /// the column is written out ([`Self::bits`]), which may have been
    /// edited and is then read row by row ([`Self::block_at`]).
    pub fn rows(&self) -> Option<&VectorRows> {
        match self.bits.get() {
            Some(_) => None,
            None => Some(self.rows.get_or_init(|| VectorRows::of(&self.shape, self.lg - STATE_VARS))),
        }
    }

    /// The column, written out, to edit: a test's lie about one bit.
    #[cfg(any(test, feature = "testing"))]
    pub fn bits_mut(&mut self) -> &mut Bits {
        let _ = self.bits();
        self.bits.get_mut().expect("written out above")
    }

    /// The same vector over other factors, its column read from them.
    #[cfg(any(test, feature = "testing"))]
    pub fn with_shape(self, shape: VectorShape) -> Self {
        Self { shape, bits: std::sync::OnceLock::new(), rows: std::sync::OnceLock::new(), ..self }
    }
}

/// The shape's deferred constants, in a deterministic order: for a layout
/// carrying its transcript's [`Framing`](super::Framing), the framing and
/// the label. A spec names one by index ([`FixedClaimSpec::vector`]).
///
/// # Panics
///
/// If the layout is not an opening's ([`specs`]).
pub fn vectors(layout: &HashLayout) -> Vec<FixedVector> {
    vectors_of(layout, &specs(layout))
}

/// [`vectors`] from a list [`try_specs`](super::try_specs) already built. A
/// vector is named by exactly one spec; its rows are the schedule's bytes
/// at each block of that spec's box ([`cut_row`]).
fn vectors_of(layout: &HashLayout, specs: &[FixedClaimSpec]) -> Vec<FixedVector> {
    let mut out: Vec<FixedVector> = Vec::new();
    for s in specs {
        let Some(k) = s.vector else { continue };
        assert!(k == out.len(), "fixed::vectors: vector {k} is named by a second spec, {}", s.name());
        let name = deferred_name(s.kind).expect("fixed::vectors: a spec defers a constant with no name");
        // The digest and the column land below, once every vector is
        // in: a vector's identity is its matrix's content hash, and the
        // matrices are emitted together.
        out.push(FixedVector {
            name,
            lg: s.high.bits + STATE_VARS,
            shape: per_block_rows(layout, s),
            bits: std::sync::OnceLock::new(),
            rows: std::sync::OnceLock::new(),
            digest: [0u8; 32],
        });
    }
    let items: Vec<crate::keccak::cart::VectorColumn<'_>> = out.iter().map(crate::keccak::cart::VectorColumn::of).collect();
    let digests = crate::keccak::cart::vector_digests(&items);
    for (v, d) in out.iter_mut().zip_eq(digests) {
        v.digest = d;
    }
    out
}

/// A per-block spec's rows: one per instance of its box, ascending, each
/// the schedule's fixed bytes at that block along the kind's cut axis
/// ([`cut_row`]), over the prefix of that axis the spec's pieces cover.
///
/// # Panics
///
/// If the pieces leave a hole inside the prefix.
fn per_block_rows(layout: &HashLayout, s: &FixedClaimSpec) -> VectorShape {
    let framing = &layout.groups[s.group].framing;
    let lg_copy = layout.lay.groups[s.group].lg_copy;
    let c = &layout.lay.classes[s.class];
    let mut window = vec![usize::MAX; 1usize << s.cut_lg()];
    for p in &s.pieces {
        for (local, cell) in p.cells() {
            window[local] = cell;
        }
    }
    let covered = window.iter().position(|&c| c == usize::MAX).unwrap_or(window.len());
    assert!(window[covered..].iter().all(|&c| c == usize::MAX), "fixed::vectors: {} has a hole", s.name());
    window.truncate(covered);
    let (mut instances, mut rows) = (Vec::new(), Vec::new());
    let mut cells: Vec<usize> = s.high.cells().map(|(_, flat)| flat).collect();
    cells.sort_unstable();
    for flat in cells {
        instances.push(flat);
        // The block within its child's copy: the children's rows are one
        // child's.
        let row = cut_row(s.kind, &framing.fixed[((flat - c.base) & ((1 << lg_copy) - 1)) / c.hashes], window.len());
        rows.push(Bits::from_words(row, window.len()));
    }
    assert!(instances.is_sorted(), "fixed::vectors: {}'s box is not ascending", s.name());
    VectorShape { window, instances, rows }
}

/// One block's fixed bytes along a per-block kind's cut axis, over its
/// first `bits` values: lane 16 as one 64-bit word for the framing (bit
/// `i` is rate byte `128 + i/8`, bit `i mod 8`), and two words per slot
/// for the label (bit `p` is payload byte `p/8`, bit `p mod 8`).
pub(super) fn cut_row(kind: Kind, block: &[u8; RATE], bits: usize) -> Vec<u64> {
    match kind {
        Kind::Framing => {
            assert_eq!(bits, LANE_BITS, "fixed::cut_row: the framing's window is lane 16");
            vec![side_lane(block)]
        }
        Kind::Label => block[..bits / 8].chunks(8).map(|b| u64::from_le_bytes(b.try_into().expect("eight payload bytes"))).collect(),
        k => unreachable!("fixed::cut_row: {} is not a per-block kind", k.name()),
    }
}

/// How many deferred vectors a spec list names.
pub(super) fn n_vectors(specs: &[FixedClaimSpec]) -> usize {
    specs.iter().filter_map(|s| s.vector).max().map_or(0, |k| k + 1)
}

/// The name a deferred constant is hashed under — a per-block kind's — or
/// `None` for a kind whose constant is evaluated inline.
pub(super) fn deferred_name(kind: Kind) -> Option<String> {
    match kind {
        Kind::Capacity | Kind::Lane16 | Kind::Tail => None,
        Kind::Framing => Some("region.fixed.framing".to_string()),
        Kind::Label => Some("region.fixed.label".to_string()),
        Kind::Zero { .. } => None,
    }
}
