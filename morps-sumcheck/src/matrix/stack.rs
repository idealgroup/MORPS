//! Copies of a placed matrix, or distinct ones, on a block diagonal.

use super::{ClosedMle, ColumnWeight, FoldMatrixProver, Lanes, PowerTable, RiderEval, RowWeight, add_into};
use morps_core::F128;
use morps_core::claim::Placement;
use morps_field::ZipEq;

/// `K` copies of a placed matrix on a block diagonal
/// (`docs/recursion.md` §10.2): `M⁺(x, y) = M(x', y')·[x_c =
/// y_c]`, the child `c` the `lg K` row coordinates right above the file's
/// rows and the `lg K` column coordinates right above its columns, `x'` and
/// `y'` the points with them zero. So `M⁺·[w_0; w_1; …]` is `M·w_c` on
/// child `c`'s rows, and one claim row on `M⁺` at `x ‖ r_c` is
/// `Σ_c eq(r_c, c)·(M·w_c)(x)`. Its extension is
///
/// ```text
/// M̃⁺(x, y) = M̃(x', y') · Π eq(x_c, y_c)
/// ```
///
/// one evaluation of the placed matrix (the object its digest names;
/// [`Self::placement`] is the inner one's) and the `eq` factors
/// ([`FoldMatrixProver::diagonal`]): a verifier makes one deferred call and
/// multiplies in its own arithmetic.
///
/// The inner matrix is a low-corner lift of its file into these cubes, so
/// its rows and columns at and above the child coordinates are zero; `K` is
/// a power of two, at least two: a stack of one is its inner matrix.
///
/// **Distinct blocks** ([`Self::of_blocks`], `docs/stacked-groups.md` §3):
/// `M⁺(x, y) = Σ_c eq(x_c, c)·eq(y_c, c)·M_c(x', y')`, one matrix a block,
/// no `eq` factorization: the stack is the object its digest names, a
/// file of its own at `(row_at + lg K, col_at + lg K)` ([`Self::placement`]),
/// and its extension is the blocks' sum.
pub struct Stacked<M> {
    /// The blocks: one, every child's, or one a child.
    pub blocks: Vec<M>,
    /// The first row coordinate of the child: the file's rows.
    pub row_at: usize,
    /// The first column coordinate of the child: the file's columns.
    pub col_at: usize,
    /// `lg K`.
    pub lg_k: usize,
}

impl<M: FoldMatrixProver> Stacked<M> {
    /// `children` copies of `inner`, a low-corner lift of its file.
    ///
    /// # Errors
    ///
    /// If `children` is not a power of two past one, `inner` is not a
    /// low-corner lift, or the child's coordinates do not fit its cubes.
    pub fn new(inner: M, children: usize) -> Result<Self, String> {
        if !children.is_power_of_two() || children < 2 {
            return Err(format!("a stack of {children} children: a power of two past one (a stack of one is its inner matrix)"));
        }
        let lg_k = children.trailing_zeros() as usize;
        let (row_at, col_at) = match inner.placement() {
            Placement::Lifted { inner: (r, c), col_offset: 0 } => (r, c),
            p => return Err(format!("a stack is over a low-corner lift of its file, not {p:?}")),
        };
        if row_at + lg_k > inner.nu_rows() || col_at + lg_k > inner.nu_cols() {
            return Err("a stack's child coordinates run past its cubes".into());
        }
        Ok(Self { blocks: vec![inner], row_at, col_at, lg_k })
    }

    /// **Distinct blocks**, `blocks[c]` child `c`'s, each a low-corner lift
    /// of its own file into one pair of cubes, the child's coordinates
    /// from row `row_at` and column `col_at` up.
    ///
    /// # Errors
    ///
    /// If the blocks are not a power of two past one, of one pair of cubes,
    /// or the child's coordinates do not fit them.
    pub fn of_blocks(blocks: Vec<M>, row_at: usize, col_at: usize) -> Result<Self, String> {
        let (n, first) = (blocks.len(), blocks.first().ok_or("a stack of no blocks")?);
        if !n.is_power_of_two() || n < 2 {
            return Err(format!("a stack of {n} blocks: a power of two past one"));
        }
        let lg_k = n.trailing_zeros() as usize;
        let dims = (first.nu_rows(), first.nu_cols());
        if blocks.iter().any(|b| (b.nu_rows(), b.nu_cols()) != dims || !matches!(b.placement(), Placement::Lifted { col_offset: 0, .. })) {
            return Err("a stack's blocks are not low-corner lifts into one pair of cubes".into());
        }
        if row_at + lg_k > dims.0 || col_at + lg_k > dims.1 {
            return Err("a stack's child coordinates run past its cubes".into());
        }
        Ok(Self { blocks, row_at, col_at, lg_k })
    }

    /// Child `c`'s block.
    fn block(&self, c: usize) -> &M {
        &self.blocks[c % self.blocks.len()]
    }

    /// Whether every child's block is the one matrix.
    fn copies(&self) -> bool {
        self.blocks.len() == 1
    }

    /// The children.
    fn k(&self) -> usize {
        1 << self.lg_k
    }

    /// The child's row and column coordinates.
    fn child(&self) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
        (self.row_at..self.row_at + self.lg_k, self.col_at..self.col_at + self.lg_k)
    }

    /// Whether the child's coordinates of a row point are all zero:
    /// child 0's rows, which are the inner matrix's own.
    fn child_zero(&self, at: usize, p: &[F128]) -> bool {
        p[at..at + self.lg_k].iter().all(|x| x.is_zero())
    }
}

impl<M: FoldMatrixProver> FoldMatrixProver for Stacked<M> {
    fn nu_rows(&self) -> usize {
        self.blocks[0].nu_rows()
    }
    fn nu_cols(&self) -> usize {
        self.blocks[0].nu_cols()
    }
    fn apply(&self, w: &[F128]) -> Vec<F128> {
        let (rs, cs) = (1usize << self.row_at, 1usize << self.col_at);
        let mut out = vec![F128::ZERO; 1usize << self.nu_rows()];
        // One buffer for every child: only its low block is ever written.
        let mut wc = vec![F128::ZERO; w.len()];
        for c in 0..self.k() {
            wc[..cs].copy_from_slice(&w[c * cs..(c + 1) * cs]);
            let oc = self.block(c).apply(&wc);
            add_into(&mut out[c * rs..(c + 1) * rs], &oc[..rs]);
        }
        out
    }
    fn apply_transpose(&self, w: &[F128]) -> Vec<F128> {
        let (rs, cs) = (1usize << self.row_at, 1usize << self.col_at);
        let mut out = vec![F128::ZERO; 1usize << self.nu_cols()];
        let mut wc = vec![F128::ZERO; w.len()];
        for c in 0..self.k() {
            wc[..rs].copy_from_slice(&w[c * rs..(c + 1) * rs]);
            let oc = self.block(c).apply_transpose(&wc);
            add_into(&mut out[c * cs..(c + 1) * cs], &oc[..cs]);
        }
        out
    }
    /// Child `c`'s columns: the inner matrix's under each term's weight
    /// on child `c`'s rows, `eq(p_c, c)` times its point with the child's
    /// coordinates zero.
    fn transpose_eq(&self, w: &crate::eqmat::EqSum) -> Vec<F128> {
        let cs = 1usize << self.col_at;
        let child = self.row_at..self.row_at + self.lg_k;
        // Per term, its scale times `eq(p_c, c)` for every child, and its
        // point with the child's coordinates zero.
        let terms: Vec<(Vec<F128>, Vec<F128>)> = w
            .terms
            .iter()
            .map(|(s, p)| {
                let mut p0 = p.clone();
                p0[child.clone()].fill(F128::ZERO);
                (morps_field::eq_table_scaled(&p[child.clone()], *s), p0)
            })
            .collect();
        let mut out = vec![F128::ZERO; 1usize << self.nu_cols()];
        for c in 0..self.k() {
            let mut wc = crate::eqmat::EqSum::new();
            for (f, p0) in &terms {
                if !f[c].is_zero() {
                    wc.push(f[c], p0.clone());
                }
            }
            if wc.is_empty() {
                continue;
            }
            let oc = self.block(c).transpose_eq(&wc);
            add_into(&mut out[c * cs..(c + 1) * cs], &oc[..cs]);
        }
        out
    }
    /// Child `c`'s rows: the inner matrix's at the point with the child's
    /// column coordinates zero, times `eq(col_c, c)`.
    fn apply_eq(&self, col: &[F128]) -> Vec<F128> {
        let rs = 1usize << self.row_at;
        let child = self.col_at..self.col_at + self.lg_k;
        let mut c0 = col.to_vec();
        c0[child.clone()].fill(F128::ZERO);
        let shared = self.copies().then(|| self.blocks[0].apply_eq(&c0));
        let mut out = vec![F128::ZERO; 1usize << self.nu_rows()];
        for (c, (o, &f)) in out[..rs << self.lg_k].chunks_exact_mut(rs).zip_eq(&morps_field::eq_table(&col[child])).enumerate() {
            let own;
            let inner = match &shared {
                Some(t) => t,
                None => {
                    own = self.block(c).apply_eq(&c0);
                    &own
                }
            };
            for (o, &v) in o.iter_mut().zip_eq(&inner[..rs]) {
                *o = f * v;
            }
        }
        out
    }
    /// Child `c`'s rows are the inner matrix's sparse rows at the column
    /// point with the child's coordinates zero, times `eq(col_c, c)`
    /// ([`Self::apply_eq`]), each child below `2^n_rows` (a claim at row
    /// child coordinates zero reads child 0's alone); distinct blocks only at
    /// a column point whose child coordinates are zero, child 0's rows, or
    /// over every block's rows, block `c`'s at its `eq(col_c, c)`.
    fn rider_col_fixed(&self, col: &[F128], n_rows: usize) -> Option<Vec<(u64, F128)>> {
        if !self.copies() && self.child_zero(self.col_at, col) {
            return self.blocks[0].rider_col_fixed(col, n_rows);
        }
        let child = self.col_at..self.col_at + self.lg_k;
        let mut c0 = col.to_vec();
        c0[child.clone()].fill(F128::ZERO);
        if !self.copies() {
            if n_rows < self.row_at + self.lg_k {
                return None;
            }
            let mut rows = Vec::new();
            for (c, (b, &f)) in self.blocks.iter().zip_eq(&morps_field::eq_table(&col[child])).enumerate() {
                let at = (c as u64) << self.row_at;
                rows.extend(b.rider_col_fixed(&c0, self.row_at)?.into_iter().map(|(i, v)| (at + i, f * v)).filter(|e| !e.1.is_zero()));
            }
            return Some(rows);
        }
        let mut rows = self.blocks[0].rider_col_fixed(&c0, n_rows.min(self.row_at))?;
        let e = morps_field::eq_table(&col[child]);
        let shown = if n_rows > self.row_at { (1usize << (n_rows - self.row_at)).min(self.k()) } else { 1 };
        let inner = if shown > 1 { rows.clone() } else { Vec::new() };
        rows.iter_mut().for_each(|r| r.1 *= e[0]);
        for (c, f) in e.iter().enumerate().take(shown).skip(1) {
            rows.extend(inner.iter().map(|&(i, v)| (((c as u64) << self.row_at) + i, *f * v)));
        }
        rows.retain(|r| !r.1.is_zero());
        Some(rows)
    }
    /// Child 0's row is the inner matrix's own: its power form at a row
    /// point whose child coordinates are zero.
    fn rider_row_fixed(&self, row: &[F128]) -> Option<PowerTable> {
        if self.copies() {
            return if self.child_zero(self.row_at, row) { self.blocks[0].rider_row_fixed(row) } else { None };
        }
        // Distinct blocks: each block's face at the row with the child's
        // coordinates zero, at its `eq(x_c, c)`, its columns at its block.
        let child = self.row_at..self.row_at + self.lg_k;
        let e = morps_field::eq_table(&row[child.clone()]);
        let mut x0 = row.to_vec();
        x0[child].fill(F128::ZERO);
        let (mut entries, mut raw, mut nu_cols) = (Vec::new(), Vec::new(), self.nu_cols());
        for (c, (b, &f)) in self.blocks.iter().zip_eq(&e).enumerate().filter(|(_, (_, f))| !f.is_zero()) {
            let t = b.rider_row_fixed(&x0)?;
            let at = (c as u64) << self.col_at;
            nu_cols = t.nu_cols;
            entries.extend(t.entries.iter().map(|&(i, v)| (at + i, f * v)));
            raw.extend(t.raw.iter().map(|&(i, v)| (at + i, f * v)));
        }
        Some(PowerTable { nu_cols, entries: std::sync::Arc::new(entries), raw: std::sync::Arc::new(raw) })
    }
    /// Each block's closed form at the zeroed point, times its `eq`
    /// factors (`StackedMle`); none unless every block has one.
    fn closed_mle(&self) -> Option<Box<dyn ClosedMle>> {
        let blocks = self.blocks.iter().map(FoldMatrixProver::closed_mle).collect::<Option<Vec<_>>>()?;
        let (rows, cols) = self.child();
        Some(Box::new(StackedMle { blocks, rows, cols }))
    }
    /// Copies: the inner matrix's; distinct blocks: the stack's own file.
    fn placement(&self) -> Placement {
        match self.copies() {
            true => self.blocks[0].placement(),
            false => Placement::Lifted { inner: (self.row_at + self.lg_k, self.col_at + self.lg_k), col_offset: 0 },
        }
    }
    /// Copies: the child's coordinates; distinct blocks have none.
    fn diagonal(&self) -> Vec<(usize, usize)> {
        match self.copies() {
            true => (0..self.lg_k).map(|i| (self.row_at + i, self.col_at + i)).collect(),
            false => Vec::new(),
        }
    }
    /// Each block at the zeroed point, times its `eq` factors: the inner
    /// matrix once for copies.
    fn mle_rows(&self, rows: &[&[F128]], col: &[F128]) -> Vec<F128> {
        let (rs, cs) = self.child();
        let y0 = zero_at(col, cs.clone());
        rows.iter()
            .map(|p| {
                let x0 = zero_at(p, rs.clone());
                blocks_sum(&p[rs.clone()], &col[cs.clone()], self.blocks.len(), |c| self.blocks[c].mle_rows(&[&x0], &y0)[0])
            })
            .collect()
    }
}

/// [`Stacked`]'s closed form, its extension's formula:
/// `M̃⁺(x, y) = Σ_c eq(x_c, c)·eq(y_c, c)·M̃_c(x', y')`, which for copies is
/// `M̃(x', y')·Π eq(x_c, y_c)`. Fixing a row or a column fixes each block's
/// once ([`ClosedMle::at_row`], [`ClosedMle::at_col`]), so a claim riding
/// it evaluates the blocks' own contractions and builds no table over the
/// stack's cubes.
struct StackedMle {
    /// One closed form a block: one for copies.
    blocks: Vec<Box<dyn ClosedMle>>,
    /// The child's row coordinates.
    rows: std::ops::Range<usize>,
    /// The child's column coordinates.
    cols: std::ops::Range<usize>,
}

/// `p` with the coordinates `at` zero.
fn zero_at(p: &[F128], at: std::ops::Range<usize>) -> Vec<F128> {
    let mut p0 = p.to_vec();
    p0[at].fill(F128::ZERO);
    p0
}

/// **The stack's extension from its blocks'**, at child coordinates
/// `x_c` and `y_c`: `Σ_c eq(x_c, c)·eq(y_c, c)·f_c`, `f_c` block `c`'s value
/// at the zeroed point; for copies, one block, `f_0·Π eq(x_c, y_c)`.
fn blocks_sum(xc: &[F128], yc: &[F128], n_blocks: usize, mut f: impl FnMut(usize) -> F128) -> F128 {
    if n_blocks == 1 {
        return f(0) * morps_core::mle::eq_points(xc, yc);
    }
    let (ex, ey) = (morps_field::eq_table(xc), morps_field::eq_table(yc));
    ex.iter().zip_eq(&ey).enumerate().filter(|(_, (x, y))| !x.is_zero() && !y.is_zero()).fold(F128::ZERO, |s, (c, (x, y))| s + *x * *y * f(c))
}

impl ClosedMle for StackedMle {
    fn mle(&self, row: &[F128], col: &[F128]) -> F128 {
        let (x0, y0) = (zero_at(row, self.rows.clone()), zero_at(col, self.cols.clone()));
        blocks_sum(&row[self.rows.clone()], &col[self.cols.clone()], self.blocks.len(), |c| self.blocks[c].mle(&x0, &y0))
    }
    /// Each block's row fixed at the zeroed row.
    fn at_row(self: Box<Self>, row: Vec<F128>) -> RiderEval {
        let Self { blocks, rows, cols } = *self;
        let x0 = zero_at(&row, rows.clone());
        let n = blocks.len();
        let mut fs: Vec<RiderEval> = blocks.into_iter().map(|b| b.at_row(x0.clone())).collect();
        Box::new(move |col: &[F128]| {
            let y0 = zero_at(col, cols.clone());
            blocks_sum(&row[rows.clone()], &col[cols.clone()], n, |c| fs[c](&y0))
        })
    }
    /// [`Self::at_row`]'s mirror.
    fn at_col(self: Box<Self>, col: Vec<F128>) -> RiderEval {
        let Self { blocks, rows, cols } = *self;
        let y0 = zero_at(&col, cols.clone());
        let n = blocks.len();
        let mut fs: Vec<RiderEval> = blocks.into_iter().map(|b| b.at_col(y0.clone())).collect();
        Box::new(move |row: &[F128]| {
            let x0 = zero_at(row, rows.clone());
            blocks_sum(&row[rows.clone()], &col[cols.clone()], n, |c| fs[c](&x0))
        })
    }
}

/// A stack's columns: child `c`'s block is the inner matrix's columns
/// under the weight on child `c`'s rows ([`RowWeight::Offset`]); nothing
/// past the children's blocks.
impl<M: ColumnWeight> ColumnWeight for super::Stacked<M> {
    fn column_weight(&self, rows: &RowWeight<'_>, c: usize) -> F128 {
        let (child, y) = (c >> self.col_at, c & ((1usize << self.col_at) - 1));
        if child >> self.lg_k != 0 {
            return F128::ZERO;
        }
        self.block(child).column_weight(&RowWeight::Offset { base: rows, by: child << self.row_at }, y)
    }
    fn column_weight_block(&self, rows: &RowWeight<'_>, c0: usize, scale: F128, out: &mut [F128]) {
        stack_block(self.col_at, self.row_at, self.lg_k, rows, c0, out, |child, view, c, o| self.block(child).column_weight_block(view, c, scale, o));
    }
    /// Each child's block, under that child's rows.
    fn lanes(&self, rows: &RowWeight<'_>, c0: usize, out: &mut Lanes) {
        for child in 0..1usize << self.lg_k {
            self.block(child).lanes(&RowWeight::Offset { base: rows, by: child << self.row_at }, c0 + (child << self.col_at), out);
        }
    }
}

/// `c0..c0 + out.len()` cut at the children's column blocks, each piece
/// handed to `f` with its child's rows ([`RowWeight::Offset`]) and its
/// first column in the child's own numbering; nothing past the `2^lg_k` children.
#[inline]
fn stack_block(
    col_at: usize,
    row_at: usize,
    lg_k: usize,
    rows: &RowWeight<'_>,
    c0: usize,
    out: &mut [F128],
    mut f: impl FnMut(usize, &RowWeight<'_>, usize, &mut [F128]),
) {
    let cs = 1usize << col_at;
    let end = (c0 + out.len()).min(cs << lg_k);
    let mut c = c0;
    while c < end {
        let child = c >> col_at;
        let hi = ((child + 1) * cs).min(end);
        let view = RowWeight::Offset { base: rows, by: child << row_at };
        f(child, &view, c - child * cs, &mut out[c - c0..hi - c0]);
        c = hi;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::{DenseMatrix, OffsetLifted};
    use morps_core::testing::SplitMix;

    /// **Distinct blocks are their dense block diagonal**
    /// ([`Stacked::of_blocks`]): two 2 × 3 matrices lifted into 4 × 5 cubes,
    /// the child coordinate row 2 and column 3; `apply`, `apply_transpose`,
    /// `apply_eq` and `mle_rows` are the dense matrix's, its placement its
    /// own file's, and it has no diagonal.
    #[test]
    fn distinct_blocks_are_their_dense_block_diagonal() {
        let mut rng = SplitMix(0xB10C);
        let (a, b) = (DenseMatrix::random(&mut rng, 2, 3), DenseMatrix::random(&mut rng, 2, 3));
        let s = Stacked::of_blocks(vec![OffsetLifted::new(&a, 4, 5, 0), OffsetLifted::new(&b, 4, 5, 0)], 2, 3).expect("two blocks");
        let mut dense = DenseMatrix { nu_rows: 4, nu_cols: 5, entries: vec![F128::ZERO; 1 << 9] };
        for (g, m) in [&a, &b].into_iter().enumerate() {
            for r in 0..4 {
                for c in 0..8 {
                    dense.entries[((g << 2 | r) << 5) | (g << 3 | c)] = m.entries[(r << 3) | c];
                }
            }
        }
        let (w, v) = (rng.point(32), rng.point(16));
        assert_eq!(s.apply(&w), dense.apply(&w), "apply");
        assert_eq!(s.apply_transpose(&v), dense.apply_transpose(&v), "apply_transpose");
        let (x, y) = (rng.point(4), rng.point(5));
        assert_eq!(s.apply_eq(&y), dense.apply_eq(&y), "apply_eq");
        assert_eq!(s.mle_rows(&[&x], &y), dense.mle_rows(&[&x], &y), "mle_rows");
        assert_eq!(s.placement(), Placement::Lifted { inner: (3, 4), col_offset: 0 }, "its own file's");
        assert!(s.diagonal().is_empty(), "no eq factorization");
    }

    /// A dense matrix with its formula as a closed form.
    struct Closed(DenseMatrix);
    impl ClosedMle for Closed {
        fn mle(&self, row: &[F128], col: &[F128]) -> F128 {
            self.0.mle(row, col)
        }
    }
    impl FoldMatrixProver for Closed {
        fn nu_rows(&self) -> usize {
            self.0.nu_rows
        }
        fn nu_cols(&self) -> usize {
            self.0.nu_cols
        }
        fn apply(&self, w: &[F128]) -> Vec<F128> {
            self.0.apply(w)
        }
        fn apply_transpose(&self, w: &[F128]) -> Vec<F128> {
            self.0.apply_transpose(w)
        }
        fn closed_mle(&self) -> Option<Box<dyn ClosedMle>> {
            Some(Box::new(Closed(DenseMatrix { nu_rows: self.0.nu_rows, nu_cols: self.0.nu_cols, entries: self.0.entries.clone() })))
        }
    }

    /// **A stack's closed form is its extension** ([`StackedMle`]): for
    /// distinct blocks and for copies, two 2 × 3 matrices lifted into 4 × 5
    /// cubes, its value, its row fixed and its column fixed are the dense
    /// extension's at random points; a stack over a block without one has
    /// none.
    #[test]
    fn a_stacks_closed_form_is_its_extension() {
        let mut rng = SplitMix(0xC105);
        let (a, b) = (Closed(DenseMatrix::random(&mut rng, 2, 3)), Closed(DenseMatrix::random(&mut rng, 2, 3)));
        let distinct = Stacked::of_blocks(vec![OffsetLifted::new(&a, 4, 5, 0), OffsetLifted::new(&b, 4, 5, 0)], 2, 3).expect("two blocks");
        let copies = Stacked::new(OffsetLifted::new(&a, 4, 5, 0), 2).expect("two copies");
        for s in [&distinct, &copies] {
            let form = s.closed_mle().expect("every block has one");
            for _ in 0..4 {
                let (x, y) = (rng.point(4), rng.point(5));
                let want = crate::matrix::dense_mle(s, &x, &y);
                assert_eq!(form.mle(&x, &y), want, "its value");
                assert_eq!(s.closed_mle().expect("closed").at_row(x.clone())(&y), want, "its row fixed");
                assert_eq!(s.closed_mle().expect("closed").at_col(y.clone())(&x), want, "its column fixed");
            }
        }
        let dense = DenseMatrix::random(&mut rng, 2, 3);
        assert!(Stacked::new(OffsetLifted::new(&dense, 4, 5, 0), 2).expect("two copies").closed_mle().is_none(), "a block without one");
    }
}
