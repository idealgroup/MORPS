//! The witness's box: the geometry every constraint addresses.

use crate::F128;

/// **The witness's box** (`docs/pcs-interface.md` §2): the index space every
/// [`Constraint`](super::Constraint) addresses, and all a driver reads of a
/// PCS's geometry. `rows()` rows of `2^log_wit_cols` 128-bit cells, packed
/// `y = x·wit_cols + c`; a point is `log_wit_cols` column coordinates then
/// `⌈log₂ rows⌉` row coordinates, and over the full bit cube the seven
/// in-cell coordinates come first. The factoring is the layout's tiling; a
/// PCS commits the cells as its own matrix, which this type does not name.
///
/// `p_rows` `P`-rows carry the packed bit witness; the `l_rows` `L`-rows
/// after them carry field-valued cells, from [`Grid::l_base_bits`] on the
/// flat bit axis (`docs/packing-field.md` §2). Bit-weighted species may weigh
/// `P`-rows only (`docs/packing-field.md` §2). The first `committed` `P`-rows
/// are the region a PCS commits; the box's `P`-rows past them are zeros (the
/// box is virtual, `docs/zk-lincheck.md` §1; [`Grid::committed_cell`]). An
/// unboxed grid commits every `P`-row, `committed == p_rows`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    /// `P`-rows: the packed bit witness, the box's when it has one.
    pub p_rows: usize,
    /// The committed `P`-rows, a prefix of them (a hiding layout's pad rows
    /// included): at most `p_rows`.
    pub committed: usize,
    /// `L`-rows: field-valued cells, after the `P`-rows on the flat bit axis.
    pub l_rows: usize,
    /// log₂ of the witness columns (a power of two, for the point split).
    pub log_wit_cols: usize,
}

impl Grid {
    /// `rows` `P`-rows by `2^log_wit_cols` columns, every one committed.
    pub fn new(rows: usize, log_wit_cols: usize) -> Self {
        Self::split(rows, 0, log_wit_cols)
    }
    /// A grid with both alphabets: `p_rows` `P`-rows, then `l_rows` `L`-rows,
    /// every one committed.
    pub fn split(p_rows: usize, l_rows: usize, log_wit_cols: usize) -> Self {
        Self { p_rows, committed: p_rows, l_rows, log_wit_cols }
    }
    /// Committed rows, both alphabets: `p_rows + l_rows`.
    pub fn rows(&self) -> usize {
        self.p_rows + self.l_rows
    }
    /// Witness columns.
    pub fn wit_cols(&self) -> usize {
        1usize << self.log_wit_cols
    }
    /// The caller's packed `F128` words, one a cell: `rows()·wit_cols`.
    pub fn packed_len(&self) -> usize {
        self.rows() << self.log_wit_cols
    }
    /// Where the `L`-rows start on the flat bit axis: `p_rows·wit_cols·128`
    /// bits (`docs/packing-field.md` §2).
    pub fn l_base_bits(&self) -> usize {
        self.p_rows * self.wit_cols() * morps_field::PACKING
    }
    /// ⌈log₂ rows⌉: the row half of a claim's point coordinates.
    pub fn log_row_cube(&self) -> usize {
        crate::mle::log2_ceil(self.rows())
    }
    /// Bit variables of the full grid cube: the length of a point over every
    /// committed bit (`intra ‖ cols ‖ rows`, low to high).
    pub fn grid_bit_vars(&self) -> usize {
        self.log_row_cube() + self.log_wit_cols + morps_field::LOG_PACKING
    }
    /// The `(row, col)` of a flat cell index.
    pub fn cell(&self, idx: usize) -> (usize, usize) {
        (idx >> self.log_wit_cols, idx & (self.wit_cols() - 1))
    }

    /// **A rank-1 term's two tensor halves** ([`Rank1`](super::Rank1)) at a
    /// point over the box: the row side `eq(point[cbits..], x)` stopped at
    /// the `P`-rows (a bit-weighted species weighs no `L`-row,
    /// `docs/packing-field.md` §2), and the column side
    /// `eq(point[..cbits], c)`.
    pub fn rank1_tables(&self, point: &[F128]) -> (Vec<F128>, Vec<F128>) {
        let (cols, rows) = point.split_at(self.log_wit_cols);
        let mut rows = morps_field::eq_table(rows);
        rows.truncate(self.p_rows);
        (rows, morps_field::eq_table(cols))
    }

    /// The packed words of the box's virtual rows (`docs/zk-lincheck.md`
    /// §1): the range `[committed·wit_cols, p_rows·wit_cols)`, which must be
    /// zero.
    pub fn virtual_words(&self) -> (usize, usize) {
        debug_assert!(self.committed <= self.p_rows);
        (self.committed * self.wit_cols(), self.p_rows * self.wit_cols())
    }

    /// One cell of the caller's packed words read as cells
    /// (`docs/packing-field.md` §2), in place: the caller's word at row `row`
    /// of the committed rows (the `committed` `P`-rows, then every `L`-row),
    /// the box's virtual `P`-rows skipped.
    pub fn committed_cell(&self, packed: &[F128], row: usize, col: usize) -> F128 {
        let (cols, kept) = (self.wit_cols(), self.committed);
        debug_assert!(row < kept + self.l_rows && col < cols, "cell ({row}, {col})");
        if row >= kept {
            return packed[self.p_rows * cols + (row - kept) * cols + col];
        }
        packed[row * cols + col]
    }

    /// The `u`-th packing coordinate of the cell at flat index `idx`, read off
    /// the caller's packed words: bit `u` of its word.
    pub fn packed_bit(&self, packed: &[F128], idx: usize, u: usize) -> bool {
        debug_assert!(u < morps_field::PACKING);
        debug_assert!(idx < self.p_rows * self.wit_cols(), "only a P-row cell has packing coordinates (isolation by alphabet)");
        packed[idx].bit(u)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mle::eval_bits;
    use crate::testing::rand_point_lo_first;
    use morps_field::LOG_PACKING;

    /// The bit MLE through the grid (`docs/packing-field.md` §4.5): `ŝ_j`
    /// against the packed words, contracted with the point's in-cell
    /// tensor, is `x̃_wit(point)`. The witness is ghost-shaped (a Keccak
    /// state's lanes `x, y ≥ 5` zero), as the real commitments are.
    #[test]
    fn the_bit_mle_is_the_committed_mle() {
        let m = 16usize; // 2^16 bits = 16 states
        let mut r = crate::testing::Xorshift(0x5a1e | 1);
        let words: Vec<u64> = (0..1usize << (m - 6))
            .map(|w| {
                let word = r.word();
                if w % 8 >= 5 || (w % 64) / 8 >= 5 { 0 } else { word }
            })
            .collect();
        let packed: Vec<F128> = F128::from_words(&words).collect();
        let point = rand_point_lo_first(0x64c, m);
        let want = eval_bits(&words, m, &point);

        let log_cols = 4usize;
        let p_rows = 1usize << (m - LOG_PACKING - log_cols);
        let grid = Grid::new(p_rows, log_cols);
        assert_eq!(grid.packed_len(), packed.len());
        let (intra, elem) = point.split_at(LOG_PACKING);
        let eq = morps_field::eq_table(elem);
        let cells = p_rows << log_cols;
        let s_hat: Vec<F128> =
            (0..1usize << LOG_PACKING).map(|j| (0..cells).filter(|&y| grid.packed_bit(&packed, y, j)).fold(F128::ZERO, |a, y| a + eq[y])).collect();
        let got = morps_field::eq_table(intra).iter().zip(&s_hat).fold(F128::ZERO, |a, (&w, &v)| a + w * v);
        assert_eq!(got, want, "the bit MLE moved");
    }
}
