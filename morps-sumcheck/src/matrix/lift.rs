//! Placing a matrix inside larger cubes.

use super::{ClosedMle, ColumnWeight, FoldMatrixProver, Lanes, LiveTable, PowerTable, RiderEval, RowWeight};
use crate::eqmat::EqSum;
use morps_core::F128;
use morps_core::claim::Placement;
use morps_core::mle::eq_at;
use morps_field::ZipEq;

/// A matrix placed at an aligned column block of a larger cube: columns at
/// `col_offset` (a multiple of its own column count), rows in the low
/// corner; offset zero is the low-corner lift. Two constraint systems over
/// different witnesses share one level, and one commitment, by reading
/// different blocks.
///
/// A claim about the inner matrix at `(r, c)` is a claim about this one at
/// `(r ‖ 0…0, c ‖ bits of the block index)` with the same value
/// ([`OffsetLifted::lift_claim`]). At any other point the value is the
/// inner matrix's at the low coordinates times `prod (1 + r_high)` and
/// `eq(c_high, block)` ([`Placement::mle`]).
///
/// The inner matrix's type is a parameter: over a matrix with a column face
/// the lift serves columns too ([`LinLift`]).
pub struct OffsetLifted<'a, M: ?Sized = dyn FoldMatrixProver + 'a> {
    /// The matrix being placed.
    pub inner: &'a M,
    /// Master row-cube variables.
    pub nu_rows: usize,
    /// Master column-cube variables.
    pub nu_cols: usize,
    /// First master column of the inner matrix's block.
    pub col_offset: usize,
}

/// A placed lift that serves columns: [`OffsetLifted`] over an inner matrix
/// with a column face. `col_offset` zero is the low-corner lift.
pub type LinLift<'a> = OffsetLifted<'a, dyn ColumnWeight + 'a>;

impl<'a> OffsetLifted<'a> {
    /// [`Self::place`] behind the fold engine's trait object, so lifts of
    /// different matrices share one type.
    pub fn new(inner: &'a dyn FoldMatrixProver, nu_rows: usize, nu_cols: usize, col_offset: usize) -> Self {
        Self::place(inner, nu_rows, nu_cols, col_offset)
    }
}

impl<'a, M: ?Sized + FoldMatrixProver> OffsetLifted<'a, M> {
    /// Place `inner` at `col_offset` inside `(nu_rows, nu_cols)`.
    ///
    /// # Panics
    ///
    /// Unless the block is aligned to its own width and fits.
    pub fn place(inner: &'a M, nu_rows: usize, nu_cols: usize, col_offset: usize) -> Self {
        assert!(inner.nu_rows() <= nu_rows && inner.nu_cols() <= nu_cols, "a lift cannot shrink");
        let w = 1usize << inner.nu_cols();
        assert!(col_offset.is_multiple_of(w), "block at {col_offset} is not aligned to its width {w}");
        assert!(col_offset + w <= 1usize << nu_cols, "block at {col_offset} runs past the witness");
        Self { inner, nu_rows, nu_cols, col_offset }
    }

    /// The low-corner lift: `col_offset = 0`.
    pub fn low(inner: &'a M, nu_rows: usize, nu_cols: usize) -> Self {
        Self::place(inner, nu_rows, nu_cols, 0)
    }

    /// A claim about the inner matrix, as a claim about this one: rows
    /// zero-extended, columns extended by the block index's bits, the
    /// value unchanged.
    pub fn lift_claim(&self, row: &[F128], col: &[F128]) -> (Vec<F128>, Vec<F128>) {
        let mut r = row.to_vec();
        r.resize(self.nu_rows, F128::ZERO);
        let block = self.col_offset >> self.inner.nu_cols();
        let mut c = col.to_vec();
        c.extend(morps_core::mle::index_point::<F128>(block, self.nu_cols - self.inner.nu_cols()));
        (r, c)
    }
}

impl<M: ?Sized + FoldMatrixProver> FoldMatrixProver for OffsetLifted<'_, M> {
    fn nu_rows(&self) -> usize {
        self.nu_rows
    }
    fn nu_cols(&self) -> usize {
        self.nu_cols
    }
    fn apply(&self, w: &[F128]) -> Vec<F128> {
        debug_assert_eq!(w.len(), 1usize << self.nu_cols);
        let n = 1usize << self.inner.nu_cols();
        let mut out = self.inner.apply(&w[self.col_offset..self.col_offset + n]);
        out.resize(1usize << self.nu_rows, F128::ZERO);
        out
    }
    fn apply_transpose(&self, w: &[F128]) -> Vec<F128> {
        debug_assert_eq!(w.len(), 1usize << self.nu_rows);
        let col = self.inner.apply_transpose(&w[..1usize << self.inner.nu_rows()]);
        let mut out = vec![F128::ZERO; 1usize << self.nu_cols];
        out[self.col_offset..self.col_offset + col.len()].copy_from_slice(&col);
        out
    }
    fn transpose_eq(&self, w: &EqSum) -> Vec<F128> {
        let col = self.inner.transpose_eq(&w.low_corner(self.inner.nu_rows()));
        let mut out = vec![F128::ZERO; 1usize << self.nu_cols];
        out[self.col_offset..self.col_offset + col.len()].copy_from_slice(&col);
        out
    }
    fn apply_eq(&self, col: &[F128]) -> Vec<F128> {
        let ic = self.inner.nu_cols();
        let block = self.col_offset >> ic;
        let c = eq_at(&col[ic..], block as u64);
        let mut out = if c.is_zero() { Vec::new() } else { self.inner.apply_eq(&col[..ic]) };
        for x in &mut out {
            *x *= c;
        }
        out.resize(1usize << self.nu_rows, F128::ZERO);
        out
    }
    /// The inner matrix's live prefix, scaled: the lifted rows past the
    /// inner ones are zero, so no table of the lifted size is built.
    fn apply_eq_live(&self, col: &[F128]) -> LiveTable {
        let ic = self.inner.nu_cols();
        let c = eq_at(&col[ic..], (self.col_offset >> ic) as u64);
        if c.is_zero() {
            return LiveTable::from_prefix(self.nu_rows, Vec::new());
        }
        self.inner.apply_eq_live(&col[..ic]).lifted(self.nu_rows).scaled(c)
    }
    fn placement(&self) -> Placement {
        let dims = (self.inner.nu_rows(), self.inner.nu_cols());
        self.inner.placement().within(dims, self.col_offset, (self.nu_rows, self.nu_cols))
    }
    /// The inner matrix's closed form, placed: its value at the low
    /// coordinates times the rows' origin factor and the columns'
    /// `eq(c_high, block)`.
    fn closed_mle(&self) -> Option<Box<dyn ClosedMle>> {
        let inner = self.inner.closed_mle()?;
        let (ir, ic) = (self.inner.nu_rows(), self.inner.nu_cols());
        Some(Box::new(PlacedMle { inner, ir, ic, block: self.col_offset >> ic }))
    }
    /// The inner matrix's rows, times the placement's column factor: the
    /// lifted rows past the inner ones are zero.
    fn rider_col_fixed(&self, col: &[F128], n_rows: usize) -> Option<Vec<(u64, F128)>> {
        let ic = self.inner.nu_cols();
        let mut rows = self.inner.rider_col_fixed(&col[..ic], n_rows)?;
        let c = eq_at(&col[ic..], (self.col_offset >> ic) as u64);
        if c != F128::ONE {
            rows.iter_mut().for_each(|e| e.1 *= c);
            rows.retain(|e| !e.1.is_zero());
        }
        Some(rows)
    }
    /// The inner matrix's power form, its cells moved to the block and scaled
    /// by the rows' origin factor (shared when both are trivial).
    fn rider_row_fixed(&self, row: &[F128]) -> Option<PowerTable> {
        let (ir, ic) = (self.inner.nu_rows(), self.inner.nu_cols());
        let inner = self.inner.rider_row_fixed(&row[..ir])?;
        let (scale, block) = (eq_at(&row[ir..], 0), (self.col_offset >> ic) as u64);
        if scale == F128::ONE && block == 0 {
            return Some(PowerTable { nu_cols: self.nu_cols, entries: inner.entries, raw: inner.raw });
        }
        let entries = inner.entries.iter().map(|&(x, v)| (x | (block << ic), v * scale)).filter(|e| !e.1.is_zero()).collect();
        let raw = inner.raw.iter().map(|&(x, v)| (x | (block << ic), v * scale)).filter(|e| !e.1.is_zero()).collect();
        Some(PowerTable { nu_cols: self.nu_cols, entries: std::sync::Arc::new(entries), raw: std::sync::Arc::new(raw) })
    }
    /// The inner matrix at the low coordinates, times the rows' origin
    /// factor and the columns' `eq(c_high, block)`.
    fn mle_rows(&self, rows: &[&[F128]], col: &[F128]) -> Vec<F128> {
        let (ir, ic) = (self.inner.nu_rows(), self.inner.nu_cols());
        let block = self.col_offset >> ic;
        let c = eq_at(&col[ic..], block as u64);
        let inner: Vec<&[F128]> = rows.iter().map(|p| &p[..ir]).collect();
        self.inner.mle_rows(&inner, &col[..ic]).into_iter().zip_eq(rows).map(|(v, p)| v * c * eq_at(&p[ir..], 0)).collect()
    }
}

/// [`OffsetLifted`]'s closed form: the inner one's at the low
/// coordinates, times the placement's factors.
struct PlacedMle {
    inner: Box<dyn ClosedMle>,
    ir: usize,
    ic: usize,
    block: usize,
}

impl ClosedMle for PlacedMle {
    fn mle(&self, row: &[F128], col: &[F128]) -> F128 {
        let c = eq_at(&col[self.ic..], self.block as u64);
        self.inner.mle(&row[..self.ir], &col[..self.ic]) * c * eq_at(&row[self.ir..], 0)
    }
    /// The inner matrix's own, the placement's row factor a constant.
    fn at_row(self: Box<Self>, row: Vec<F128>) -> RiderEval {
        let Self { inner, ir, ic, block } = *self;
        let origin = eq_at(&row[ir..], 0);
        let mut f = inner.at_row(row[..ir].to_vec());
        Box::new(move |col: &[F128]| f(&col[..ic]) * eq_at(&col[ic..], block as u64) * origin)
    }
    /// The inner matrix's own, the placement's column factor a constant.
    fn at_col(self: Box<Self>, col: Vec<F128>) -> RiderEval {
        let Self { inner, ir, ic, block } = *self;
        let c = eq_at(&col[ic..], block as u64);
        let mut f = inner.at_col(col[..ic].to_vec());
        Box::new(move |row: &[F128]| f(&row[..ir]) * c * eq_at(&row[ir..], 0))
    }
}

/// Zero outside the inner matrix's column block; inside it, the inner
/// matrix's column under the same row weight (the inner reads nothing above
/// its rows, [`ColumnWeight`]'s contract, so no restriction is needed).
impl<M: ?Sized + ColumnWeight> ColumnWeight for OffsetLifted<'_, M> {
    fn column_weight(&self, rows: &RowWeight<'_>, c: usize) -> F128 {
        let w = 1usize << self.inner.nu_cols();
        if (self.col_offset..self.col_offset + w).contains(&c) { self.inner.column_weight(rows, c - self.col_offset) } else { F128::ZERO }
    }
    fn column_weight_block(&self, rows: &RowWeight<'_>, c0: usize, scale: F128, out: &mut [F128]) {
        lift_block(self.col_offset, 1usize << self.inner.nu_cols(), c0, out, |c, o| self.inner.column_weight_block(rows, c, scale, o));
    }
    fn lanes(&self, rows: &RowWeight<'_>, c0: usize, out: &mut Lanes) {
        self.inner.lanes(rows, c0 + self.col_offset, out);
    }
}

/// The inner block's part of `c0..c0 + out.len()`, handed to `f` at the
/// inner matrix's own column numbering: a lift's columns are zero
/// outside `col_offset..col_offset + width`.
#[inline]
fn lift_block(col_offset: usize, width: usize, c0: usize, out: &mut [F128], f: impl FnOnce(usize, &mut [F128])) {
    let lo = col_offset.max(c0);
    let hi = (col_offset + width).min(c0 + out.len());
    if lo < hi {
        f(lo - col_offset, &mut out[lo - c0..hi - c0]);
    }
}

#[cfg(test)]
mod offset_lift_tests {
    use super::*;
    use crate::matrix::DenseMatrix;
    use morps_core::testing::SplitMix;

    /// A claim about the inner matrix is the same-valued claim about the
    /// placed one at `lift_claim`'s point, for every aligned block,
    /// `apply` and `apply_transpose` are adjoint, and the live prefix is the
    /// lifted table trimmed.
    #[test]
    fn an_offset_lift_keeps_claims_and_adjointness() {
        let mut r = SplitMix(0x0FF5E7);
        let inner = DenseMatrix { nu_rows: 2, nu_cols: 3, entries: r.point(1 << 5) };
        for block in 0..4usize {
            let m = OffsetLifted::new(&inner, 4, 5, block << 3);
            let (rp, cp) = (r.point(2), r.point(3));
            let (lrp, lcp) = m.lift_claim(&rp, &cp);
            let direct = m.apply_transpose(&morps_field::eq_table(&lrp)).iter().zip(morps_field::eq_table(&lcp)).fold(F128::ZERO, |a, (x, y)| a + *x * y);
            assert_eq!(direct, inner.mle(&rp, &cp), "block {block}: the lifted claim changed value");

            let (u, w) = (r.point(1 << 5), r.point(1 << 4));
            let lhs = m.apply(&u).iter().zip(&w).fold(F128::ZERO, |a, (x, y)| a + *x * *y);
            let rhs = m.apply_transpose(&w).iter().zip(&u).fold(F128::ZERO, |a, (x, y)| a + *x * *y);
            assert_eq!(lhs, rhs, "block {block}: apply and apply_transpose are not adjoint");
            let col = r.point(5);
            let trimmed = super::LiveTable::trimmed(m.apply_eq(&col));
            assert_eq!(m.apply_eq_live(&col), trimmed, "block {block}: the live prefix is the trimmed table");
        }
    }
}
