//! A parsed CART matrix as a fold matrix: the generic adapter from the
//! artifact format to the fold engine.

use super::FoldMatrixProver;
use morps_core::F128;

/// A parsed CART matrix, as the fold drives it
/// ([`FoldMatrixProver`]): `apply` and `apply_transpose`
/// are `morps_cart::Matrix`'s, so the matrix a level folds is the one its
/// content hash names. Both axes must be powers of two.
pub struct CartFold<'a> {
    /// The matrix, borrowed from its parsed artifact.
    pub mx: morps_cart::Matrix<'a>,
}

impl CartFold<'_> {
    /// The row space's block widths, low first.
    fn row_blocks(&self) -> Vec<u32> {
        let bits = self.mx.row_bits();
        let mut b: Vec<(u32, u32)> = bits.repl.iter().chain(bits.local).copied().collect();
        b.sort_unstable();
        b.into_iter().map(|(_, w)| w).collect()
    }

    fn log(n: u64, what: &str) -> usize {
        assert!(n.is_power_of_two(), "a folded matrix's {what} must be a power of two, got {n}");
        n.trailing_zeros() as usize
    }
}

impl FoldMatrixProver for CartFold<'_> {
    fn nu_rows(&self) -> usize {
        Self::log(self.mx.num_rows(), "row count")
    }
    fn nu_cols(&self) -> usize {
        Self::log(self.mx.num_cols(), "column count")
    }
    fn apply(&self, w: &[F128]) -> Vec<F128> {
        self.mx.apply(w).expect("CART apply over the matrix's own column space")
    }
    fn apply_transpose(&self, w: &[F128]) -> Vec<F128> {
        self.mx.apply_transpose(w).expect("CART transpose over the matrix's own row space")
    }
    /// The file's operation 3 per term, without the table over the rows
    /// (`docs/cart-format.md` §5.0); more than a couple of terms share the
    /// one table instead.
    fn transpose_eq(&self, w: &crate::eqmat::EqSum) -> Vec<F128> {
        if w.terms.len() > 2 {
            return self.apply_transpose(&w.table(self.nu_rows()));
        }
        let widths = self.row_blocks();
        let mut out = vec![F128::ZERO; 1usize << self.nu_cols()];
        for (scale, point) in &w.terms {
            let f = morps_cart::Factored::eq(point, &widths);
            let t = self.mx.apply_transpose_factored(&f).expect("a point of the matrix's own rows").to_dense();
            morps_field::kernels::axpy(&mut out, *scale, &t);
        }
        out
    }
}
