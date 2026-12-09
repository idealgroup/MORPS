//! Dense backends: a table and a bit column.

use super::{ColumnWeight, FoldMatrixProver, LiveTable, RowWeight};
use morps_core::F128;
use morps_core::bits::Bits;
use morps_field::eq_table;

/// A dense matrix (row-major over the two cubes): the reference backend.
pub struct DenseMatrix {
    /// Row-cube variables.
    pub nu_rows: usize,
    /// Column-cube variables.
    pub nu_cols: usize,
    /// `entries[r << nu_cols | c]`.
    pub entries: Vec<F128>,
}

impl DenseMatrix {
    /// A test's matrix: `rng`'s next elements, row-major.
    #[cfg(any(test, feature = "testing"))]
    pub fn random(rng: &mut morps_core::testing::SplitMix, nu_rows: usize, nu_cols: usize) -> Self {
        Self { nu_rows, nu_cols, entries: rng.point(1 << (nu_rows + nu_cols)) }
    }

    /// `M̃(row_point, col_point) = eq(row)ᵀ · M · eq(col)` directly.
    pub fn mle(&self, row_point: &[F128], col_point: &[F128]) -> F128 {
        let er = eq_table(row_point);
        let ec = eq_table(col_point);
        let mut acc = F128::ZERO;
        for (r, &wr) in er.iter().enumerate() {
            for (c, &wc) in ec.iter().enumerate() {
                acc += wr * wc * self.entries[(r << self.nu_cols) | c];
            }
        }
        acc
    }
}

impl FoldMatrixProver for DenseMatrix {
    fn nu_rows(&self) -> usize {
        self.nu_rows
    }
    fn nu_cols(&self) -> usize {
        self.nu_cols
    }
    fn apply(&self, w: &[F128]) -> Vec<F128> {
        let cols = 1usize << self.nu_cols;
        debug_assert_eq!(w.len(), cols);
        (0..1usize << self.nu_rows)
            .map(|r| {
                let mut acc = F128::ZERO;
                for (c, &wc) in w.iter().enumerate() {
                    acc += self.entries[(r << self.nu_cols) | c] * wc;
                }
                acc
            })
            .collect()
    }
    fn apply_transpose(&self, w: &[F128]) -> Vec<F128> {
        (0..1usize << self.nu_cols)
            .map(|c| {
                let mut acc = F128::ZERO;
                for (r, &wr) in w.iter().enumerate() {
                    acc += self.entries[(r << self.nu_cols) | c] * wr;
                }
                acc
            })
            .collect()
    }
}

/// A one-column matrix of `F₂` entries as bits: row `r` is bit `r`.
pub struct BitColumn {
    bits: Bits,
}

impl BitColumn {
    /// The column whose entries are `bits`.
    ///
    /// # Panics
    ///
    /// If the row count is not a power of two.
    pub fn new(bits: Bits) -> Self {
        assert!(bits.len().is_power_of_two(), "BitColumn: {} rows", bits.len());
        Self { bits }
    }
}

impl FoldMatrixProver for BitColumn {
    fn nu_rows(&self) -> usize {
        self.bits.len().trailing_zeros() as usize
    }
    fn nu_cols(&self) -> usize {
        0
    }
    fn apply(&self, w: &[F128]) -> Vec<F128> {
        debug_assert_eq!(w.len(), 1);
        (0..self.bits.len()).map(|r| if self.bits.get(r) { w[0] } else { F128::ZERO }).collect()
    }
    fn apply_transpose(&self, w: &[F128]) -> Vec<F128> {
        vec![self.bits.ones().fold(F128::ZERO, |a, r| a + w[r])]
    }
    /// The rows up to the last set bit, and only those.
    fn apply_eq_live(&self, col: &[F128]) -> LiveTable {
        debug_assert!(col.is_empty(), "one column");
        let live = (0..self.bits.live_len()).map(|r| if self.bits.get(r) { F128::ONE } else { F128::ZERO });
        LiveTable::from_prefix(self.nu_rows(), live.collect())
    }
}

impl ColumnWeight for DenseMatrix {
    fn column_weight(&self, rows: &RowWeight<'_>, c: usize) -> F128 {
        let mut acc = F128::ZERO;
        for r in 0..1usize << self.nu_rows {
            acc += rows.at(r) * self.entries[(r << self.nu_cols) | c];
        }
        acc
    }
}
