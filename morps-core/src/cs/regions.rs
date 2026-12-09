//! Allocating regions of the committed witness: every statement a proof
//! commits is a sequence of regions from this one allocator.
//!
//! The axis is bits: cell `c` is bit `c % 128` of element `c / 128`
//! (`docs/packing-field.md` §1), the axis the CART matrices index.
//! [`Regions::elements`] allocates whole field elements, [`PACKING`] bits
//! each, based at [`Span::element_base`]; [`Regions::aligned`] rounds to a
//! power of two at a base aligned to its size, so a matrix addresses it by
//! fixing high bits; `Regions::contiguous` appends, for cells addressed one
//! at a time. With an `L`-row offset ([`Regions::with_l_base`],
//! [`Regions::for_grid`]) bit regions end at or below it and element
//! regions start at or above it; one cursor, so all bit regions come first
//! (`docs/packing-field.md` §2). A searched grid has an `L`-row block
//! whenever it was given a slot count.

use morps_field::PACKING;

/// A region of the committed witness: a base cell and a length, in bits.
/// An element region covers `len / PACKING` cells from
/// [`Span::element_base`]; read the `i`-th with [`Span::element`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    /// First cell (a bit index in the box index space).
    pub base: usize,
    /// Cells covered.
    pub len: usize,
}

impl Span {
    /// The region of `len` cells from `base`.
    pub fn new(base: usize, len: usize) -> Self {
        Self { base, len }
    }

    /// The element index holding this region's `i`-th cell.
    pub fn element(&self, i: usize) -> usize {
        debug_assert!(i * PACKING < self.len, "element {i} past the region");
        self.base / PACKING + i
    }

    /// One past the last cell, in bits.
    pub fn end(&self) -> usize {
        self.base + self.len
    }

    /// The region's width in bits.
    ///
    /// # Panics
    ///
    /// Unless the length is a power of two (an [`aligned`](Regions::aligned)
    /// region).
    pub fn log_len(&self) -> u32 {
        assert!(self.len.is_power_of_two(), "not a block: {} cells", self.len);
        self.len.trailing_zeros()
    }

    /// Whether `cell` lies in `base..end()`.
    pub fn contains(&self, cell: usize) -> bool {
        cell >= self.base && cell < self.end()
    }

    /// The region's base as an element index. Meaningful only for an
    /// element-aligned region ([`Regions::elements`], or a block of at least
    /// [`PACKING`] bits).
    pub fn element_base(&self) -> usize {
        assert_eq!(self.base % PACKING, 0, "region {self:?} is not element-aligned");
        self.base / PACKING
    }

    /// Whole elements the region spans.
    pub fn elements(&self) -> usize {
        self.len.div_ceil(PACKING)
    }
}

/// A cursor over the committed witness, handing out regions in order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Regions {
    cursor: usize,
    /// Where the `L`-rows start, in bits, when the grid has two row alphabets
    /// (`docs/packing-field.md` §2); `None` when every row is a
    /// `P`-row. With it, [`Regions::elements`] allocates at or above it and bit
    /// regions stay below.
    l_base: Option<usize>,
}

impl Regions {
    /// An empty witness: the cursor at cell 0.
    pub fn new() -> Self {
        Self::default()
    }

    /// Continue after a witness that is already placed, without knowing its
    /// shape.
    #[cfg(test)]
    pub fn resuming_at(end: usize) -> Self {
        Self { cursor: end, l_base: None }
    }

    /// Declare where this grid's `L`-rows begin
    /// ([`super::Grid::l_base_bits`]).
    pub fn with_l_base(mut self, l_base: usize) -> Self {
        self.l_base = Some(l_base);
        self
    }

    /// The declared `L`-row offset, if any.
    pub fn l_base(&self) -> Option<usize> {
        self.l_base
    }

    /// An empty witness over a grid: the `L`-row offset taken from the grid
    /// ([`super::Grid::l_base_bits`]) when it has `L`-rows; otherwise
    /// [`Regions::new`].
    pub fn for_grid(grid: &super::Grid) -> Self {
        let r = Self::new();
        if grid.l_rows == 0 { r } else { r.with_l_base(grid.l_base_bits()) }
    }

    /// A bit region must stay inside the `P`-rows: its cells are read through
    /// the ring switch, which the `L`-rows are outside of.
    fn check_bits(&self, r: &Span) {
        if let Some(l) = self.l_base {
            assert!(
                r.end() <= l,
                "bit region {r:?} reaches past the L-row offset {l} \
                 (isolation by alphabet)"
            );
        }
    }

    /// A block region: `2^log_size` cells, based at a multiple of its own size.
    pub fn aligned(&mut self, log_size: u32) -> Span {
        let len = 1usize << log_size;
        let base = self.cursor.next_multiple_of(len);
        self.cursor = base + len;
        let r = Span::new(base, len);
        self.check_bits(&r);
        r
    }

    /// The first element at or after the cursor, counted from the element
    /// regions' origin: the `L`-row offset on a grid with two alphabets
    /// (whose cells are 128 bits each), else zero.
    fn next_element(&self) -> (usize, usize) {
        let origin = self.l_base.unwrap_or(0);
        (origin, self.cursor.max(origin).saturating_sub(origin).div_ceil(PACKING))
    }

    /// A region of `n` whole field elements, `PACKING` bits each, based
    /// at an element boundary (pads, incoming claims, committed cells).
    /// Allocated from the `L`-row offset when the grid declares one
    /// ([`Regions::with_l_base`]).
    pub fn elements(&mut self, n: usize) -> Span {
        let (origin, k) = self.next_element();
        let r = Span::new(origin + k * PACKING, n * PACKING);
        self.cursor = r.end();
        r
    }

    /// A block of `n` whole field elements whose first cell is a multiple of
    /// `2^lg` cells from the origin, so the `2^lg` cells from it are one
    /// aligned run of a row wherever a row holds a multiple of `2^lg` cells
    /// (a field tensor's block, `morps_core::cs::FieldTensor`,
    /// `docs/recursion.md` §3.2). The second value is the count of cells
    /// skipped to align.
    pub fn elements_aligned(&mut self, n: usize, lg: usize) -> (Span, usize) {
        let (origin, from) = self.next_element();
        let start = from.next_multiple_of(1usize << lg);
        let r = Span::new(origin + start * PACKING, n * PACKING);
        self.cursor = r.end();
        (r, start - from)
    }

    /// The element region of `n` cells from element `ordinal` of the origin
    /// (`docs/verifier-artifact-format.md` §10.3): where [`Self::elements`]
    /// would have placed it with the cursor there. The cursor does not move.
    pub fn run_at(&self, ordinal: usize, n: usize) -> Span {
        let origin = self.l_base.unwrap_or(0);
        Span::new(origin + ordinal * PACKING, n * PACKING)
    }

    /// A region whose cells are addressed individually: appended as-is.
    #[cfg(any(test, feature = "testing"))]
    pub fn contiguous(&mut self, len: usize) -> Span {
        let base = self.cursor;
        self.cursor = base + len;
        let r = Span::new(base, len);
        self.check_bits(&r);
        r
    }

    /// One past the last allocated cell.
    pub fn end(&self) -> usize {
        self.cursor
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Aligned regions are blocks: based at a multiple of their own size.
    #[test]
    fn aligned_regions_are_blocks() {
        let mut r = Regions::new();
        let a = r.aligned(4);
        let b = r.aligned(6);
        assert_eq!(a.base % a.len, 0);
        assert_eq!(b.base % b.len, 0);
        assert!(b.base >= a.end(), "regions do not overlap");
        assert_eq!(b.log_len(), 6);
    }

    /// Contiguous regions pack: no alignment, no waste.
    #[test]
    fn contiguous_regions_pack() {
        let mut r = Regions::new();
        let a = r.aligned(3);
        let b = r.contiguous(5);
        let c = r.contiguous(7);
        assert_eq!(b.base, a.end());
        assert_eq!(c.base, b.end());
        assert_eq!(r.end(), a.len + 5 + 7);
    }

    /// Resuming places later regions after an existing witness without knowing
    /// its shape.
    #[test]
    fn resuming_appends_after_a_placed_witness() {
        let mut r = Regions::resuming_at(1000);
        let a = r.contiguous(3);
        assert_eq!(a.base, 1000);
        // And an aligned region still aligns, from wherever it resumed.
        let b = r.aligned(5);
        assert_eq!(b.base % 32, 0);
        assert!(b.base >= 1003);
    }

    /// A declared `L`-row offset pushes every element region at or above it,
    /// and a bit region reaching past it panics (`docs/packing-field.md` §2).
    /// `zk::tests::the_allocator_places_slots_in_the_l_rows` opens a batch
    /// over what [`Regions::for_grid`] places.
    #[test]
    fn element_regions_start_at_the_l_row_offset() {
        let mut r = Regions::new().with_l_base(4096);
        let bits = r.aligned(10); // 1024 bits of P-rows
        assert_eq!(bits.base, 0);
        let e = r.elements(3);
        assert_eq!(e.base, 4096, "a slot region starts at the L-rows");
        assert_eq!(e.len, 3 * PACKING);
        // And the next one continues from the cursor, not from the base.
        assert_eq!(r.elements(1).base, 4096 + 3 * PACKING);
        assert_eq!(r.l_base(), Some(4096));
    }

    #[test]
    #[should_panic(expected = "isolation by alphabet")]
    fn a_bit_region_may_not_reach_the_l_rows() {
        let mut r = Regions::new().with_l_base(1024);
        r.aligned(11);
    }

    #[test]
    fn membership_is_by_range() {
        let mut r = Regions::new();
        let a = r.aligned(2);
        assert!(a.contains(a.base) && a.contains(a.end() - 1));
        assert!(!a.contains(a.end()));
    }
}
