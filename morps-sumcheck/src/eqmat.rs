//! A matrix against sums of eq tensors, once per matrix: the shared
//! primitive of every lincheck-shaped product in the stack. Claims on one
//! matrix combine in the row weight before the matrix is touched: one
//! transpose for the weight side, one apply and a dot per claim for the
//! published side. [`EqSum`] holds the row weight as its terms and builds
//! it over each point's support ([`morps_core::mle::eq_scatter`]);
//! [`transpose_into`] is the transpose (docs/sumcheck-kernels.md §6).

use crate::matrix::FoldMatrixProver;
use morps_core::F128;
use morps_core::mle::{eq_at, eq_scatter};
use morps_field::ZipEq;

/// `Σ_i s_i · eq(p_i, ·)` over a matrix's rows, held as its terms.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EqSum {
    /// `(s_i, p_i)`: a scale and a point, each point one coordinate per
    /// row variable.
    pub terms: Vec<(F128, Vec<F128>)>,
}

impl EqSum {
    /// No terms: the zero weight.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add `scale · eq(point, ·)`.
    pub fn push(&mut self, scale: F128, point: Vec<F128>) {
        self.terms.push((scale, point));
    }

    /// Whether the weight has no terms.
    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    /// The weight restricted to the low `2^n` rows (what a matrix lifted into
    /// the low corner sees): each term's point cut to its low `n` coordinates
    /// and its scale multiplied by `eq(p_high, 0)`; a term whose high
    /// coordinates pick a row outside the corner drops out.
    pub fn low_corner(&self, n: usize) -> EqSum {
        let terms = self
            .terms
            .iter()
            .filter_map(|(s, p)| {
                let f = *s * eq_at(&p[n..], 0);
                (!f.is_zero()).then(|| (f, p[..n].to_vec()))
            })
            .collect();
        EqSum { terms }
    }

    /// The weight as a table over `2^n` rows, each term scattered over its
    /// point's support.
    pub fn table(&self, n: usize) -> Vec<F128> {
        let mut acc = vec![F128::ZERO; 1usize << n];
        for (s, p) in &self.terms {
            assert_eq!(p.len(), n, "eqmat: a term's point spans the rows");
            eq_scatter(p, *s, &mut acc);
        }
        acc
    }
}

/// Add `Mᵀ · w` into `acc`, skipping the matrix when `w` is empty: every
/// term's column weight in one transpose, at the matrix's own size when it
/// is a lift ([`FoldMatrixProver::transpose_eq`]).
pub fn transpose_into(m: &dyn FoldMatrixProver, w: &EqSum, acc: &mut [F128]) {
    if w.is_empty() {
        return;
    }
    for (a, c) in acc.iter_mut().zip_eq(m.transpose_eq(w)) {
        *a += c;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::DenseMatrix;
    use morps_core::mle::eq_dot;
    use morps_core::testing::SplitMix;
    use morps_field::eq_table;

    /// The combined forms are the per-claim forms: one transpose of the
    /// summed weight equals the sum of per-point transposes, and the dot
    /// against `M·eq(col)` equals each point's matrix extension — for
    /// dense points, for slice points with Boolean coordinates anywhere,
    /// and for a point that is all Boolean.
    #[test]
    fn combined_is_per_claim() {
        let mut s = SplitMix(0xE9A7);
        let (nr, nc) = (5usize, 4usize);
        let m = DenseMatrix { nu_rows: nr, nu_cols: nc, entries: s.point(1 << (nr + nc)) };
        let mut slice = s.point(nr);
        slice[1] = F128::ZERO;
        slice[3] = F128::ONE;
        let mut high = s.point(nr);
        high[3] = F128::ONE;
        high[4] = F128::ZERO;
        let boolean: Vec<F128> = [1u32, 0, 1, 1, 0].iter().map(|&b| F128::from_u128(b as u128)).collect();
        let points = [s.point(nr), slice, high, boolean];
        let scales = s.point(points.len());

        let mut w = EqSum::new();
        for (sc, p) in scales.iter().zip(&points) {
            w.push(*sc, p.clone());
        }
        let mut want = vec![F128::ZERO; 1 << nc];
        for (sc, p) in scales.iter().zip(&points) {
            for (a, c) in want.iter_mut().zip(m.apply_transpose(&eq_table(p))) {
                *a += *sc * c;
            }
        }
        assert_eq!(m.transpose_eq(&w), want, "one transpose of the sum is the sum of transposes");

        let col = s.point(nc);
        let applied = m.apply(&eq_table(&col));
        let rows: Vec<&[F128]> = points.iter().map(|p| p.as_slice()).collect();
        for (got, p) in rows.iter().map(|p| eq_dot(p, &applied)).zip(&points) {
            assert_eq!(got, m.mle(p, &col), "a dot over the support is the matrix's extension");
        }
    }

    /// The wrappers' shortcuts are the full-size formula: a placement in the
    /// low corner or at another column block overrides
    /// [`FoldMatrixProver::transpose_eq`] and [`FoldMatrixProver::mle_rows`] to
    /// work at the inner matrix's size, and both equal the default built over
    /// every lifted row and column, including points whose high row coordinates
    /// are `1` (selecting no row of the corner).
    #[test]
    fn the_lifts_shortcut_the_full_size_formula() {
        use crate::matrix::{OffsetLifted, WeightedRows};
        let mut s = SplitMix(0x11F7);
        let inner = DenseMatrix { nu_rows: 3, nu_cols: 4, entries: s.point(1 << 7) };
        let one = |cs: &[u32]| cs.iter().map(|&c| (c, F128::ONE)).collect::<Vec<_>>();
        let sparse = WeightedRows::from_rows(3, 2, [one(&[0, 3]), one(&[1]), one(&[]), one(&[2, 1]), one(&[3])]);
        let lifted = OffsetLifted::new(&inner, 6, 7, 0);
        let offset = OffsetLifted::new(&inner, 6, 7, 3 << 4);
        let sparse_offset = OffsetLifted::new(&sparse, 6, 7, 1 << 6);
        let cases: [&dyn FoldMatrixProver; 3] = [&lifted, &offset, &sparse_offset];
        for (n, m) in cases.iter().enumerate() {
            let nr = m.nu_rows();
            let mut w = EqSum::new();
            let mut points = vec![s.point(nr), s.point(nr)];
            if nr > 3 {
                points[1][nr - 1] = F128::ONE; // outside the corner
                let mut corner = s.point(nr);
                for x in &mut corner[3..] {
                    *x = F128::ZERO;
                }
                points.push(corner);
            }
            for p in &points {
                w.push(s.f128(), p.clone());
            }
            assert_eq!(m.transpose_eq(&w), m.apply_transpose(&w.table(nr)), "case {n}: transpose_eq");
            let col = s.point(m.nu_cols());
            let rows: Vec<&[F128]> = points.iter().map(|p| p.as_slice()).collect();
            let applied = m.apply(&eq_table(&col));
            let full: Vec<F128> = rows.iter().map(|p| eq_dot(p, &applied)).collect();
            assert_eq!(m.mle_rows(&rows, &col), full, "case {n}: mle_rows");
            assert_eq!(m.apply_eq(&col), m.apply(&eq_table(&col)), "case {n}: apply_eq");
            // A Boolean top column coordinate: for the placed matrices it
            // either picks their block or misses it entirely.
            let mut off = col.clone();
            *off.last_mut().expect("a column coordinate") = F128::ZERO;
            assert_eq!(m.apply_eq(&off), m.apply(&eq_table(&off)), "case {n}: apply_eq off the block");
        }
    }
}
