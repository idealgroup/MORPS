//! The Frobenius-encode matrix `Φ` and the bit form `V·(I⊗Φ)`.

use super::{ColumnWeight, DenseMatrix, FoldMatrixProver, RowWeight};
use morps_core::F128;
use morps_field::{LOG_PACKING, PACKING, ZipEq, eq_table};

/// `Φ · eq(s)`: the power weights a column point's slot coordinates
/// induce, `φ[k] = Φ̃(k, s)` ([`power_weight`]), every power's.
pub fn power_weights(slots: &[F128]) -> Vec<F128> {
    (0..PACKING).map(|k| power_weight(slots, k)).collect()
}

/// `Φ̃(k, s)`, power `k`'s weight at the slot coordinates `s`, in closed
/// form. `Φ[k, u] = x^(u·2^k)` and `eq(s, u)` both factor over the bits of
/// `u`, so the sum over `u` is a product over them:
///
/// ```text
/// Φ̃(k, s) = Π_{i<7} (1 + s_i·(1 + x^(2^(i+k))))
/// ```
///
/// with `x^(2^128) = x`: thirteen products a power, where a row of the
/// matrix against `eq(s)` is 128 and the table.
pub fn power_weight(slots: &[F128], k: usize) -> F128 {
    assert_eq!(slots.len(), LOG_PACKING, "seven slot coordinates");
    // `1 + x^(2^j)`: `Φ`'s column 1 is `x^(2^k)`.
    static ROOTS: std::sync::OnceLock<[F128; PACKING]> = std::sync::OnceLock::new();
    let roots = ROOTS.get_or_init(|| std::array::from_fn(|j| F128::ONE + frobenius_encode().entries[(j << LOG_PACKING) | 1]));
    slots.iter().enumerate().fold(F128::ONE, |a, (i, &s)| a * (F128::ONE + s * roots[(i + k) & (PACKING - 1)]))
}

/// A column point `s ‖ c` of a bit form `V·(I⊗Φ)`, as weights on `V`'s
/// columns: column `128·c + k` weighs `(Φ·eq(s))[k]·eq(c)`.
pub struct ColWeights {
    powers: Vec<F128>,
    cells: Vec<F128>,
}

impl ColWeights {
    /// The weights of `col`: seven slot coordinates, then `nu_cells` cell ones.
    pub fn new(col: &[F128], nu_cells: usize) -> Self {
        debug_assert_eq!(col.len(), LOG_PACKING + nu_cells);
        Self { powers: power_weights(&col[..LOG_PACKING]), cells: eq_table(&col[LOG_PACKING..]) }
    }

    /// Column `128·c + k`'s.
    #[inline]
    pub fn at(&self, col: usize) -> F128 {
        self.powers[col & (PACKING - 1)] * self.cells[col >> LOG_PACKING]
    }
}

/// The columns `c0..c0 + out.len()` of a matrix over `(slot, cell)`, cut at
/// cell boundaries: each cell they meet, its slots among them, and their
/// part of `out`.
pub fn cell_runs(c0: usize, out: &mut [F128]) -> impl Iterator<Item = (usize, std::ops::Range<usize>, &mut [F128])> {
    let (cell, lo) = (c0 >> LOG_PACKING, c0 & (PACKING - 1));
    let (head, rest) = out.split_at_mut((PACKING - lo).min(out.len()));
    let first = (!head.is_empty()).then(|| (cell, lo..lo + head.len(), head));
    first.into_iter().chain(rest.chunks_mut(PACKING).enumerate().map(move |(i, d)| (cell + 1 + i, 0..d.len(), d)))
}

/// The Frobenius-encode matrix `Φ`: `2^7 × 2^7`, row `k` a Frobenius power
/// and column `u` a slot, `Φ[k, u] = β_u^(2^k) = x^(u·2^k)`: a cell's
/// `k`-th Frobenius power over its bits, `x^(2^k) = Σ_u bit_u(x)·β_u^(2^k)`
/// (the Frobenius is additive, a bit its own square). Row 0 is `β`. A
/// content-hashed CART matrix; a claim on it is deferred to the decider
/// (`morps_snark::recursion::cart::frobenius_artifact`). A `DenseMatrix`
/// copy of [`morps_cart::builtin::phi`], the one table.
pub fn frobenius_encode() -> &'static DenseMatrix {
    static PHI: std::sync::OnceLock<DenseMatrix> = std::sync::OnceLock::new();
    PHI.get_or_init(|| DenseMatrix { nu_rows: LOG_PACKING, nu_cols: LOG_PACKING, entries: morps_cart::builtin::phi().to_vec() })
}

/// A matrix over Frobenius powers of cells, expanded to act on their bits:
/// `V_bits = V · (I_cells ⊗ Φ)`. A constraint system whose witness is
/// committed as bits may read a cell's Frobenius power `x^(2^k)` as a
/// linear term (`morps_snark::wiring::padded`), whose entry `c·β_u^(2^k)` on bit
/// `u` depends on `k`. So `V` keeps the power as a column coordinate:
/// column `128·c + k` is cell `c`'s `k`-th power, and `V_bits`' column
/// `128·c + u` is cell `c`'s bit `u` (the power's seven variables in the
/// slot's place). `powers` is `Φ` ([`frobenius_encode`]).
///
/// Never materialised. The extension does not factor:
///
/// ```text
/// Ṽ_bits(r, (s, c)) = Σ_k Ṽ(r, (k, c)) · Φ̃(k, s)
/// ```
///
/// over the `2^7` Boolean `k`, so a claim on `V_bits` becomes claims on
/// `V` and `Φ` only through a seven-round sumcheck over `k` (the
/// consumer's). A native evaluation sums the `2^7` terms, each one of `V`'s
/// own ([`FoldMatrixProver::mle_rows`] at a Boolean `k`), so `V` must
/// evaluate without a table over its column cube.
pub struct FrobeniusExpanded<'a> {
    /// `V`, over `(power, cell)`: column `128·c + k`.
    pub inner: &'a dyn super::ColumnWeight,
    /// `Φ`, `2^7 × 2^7` ([`frobenius_encode`]).
    pub powers: &'a DenseMatrix,
}

impl<'a> FrobeniusExpanded<'a> {
    /// `V` expanded by [`frobenius_encode`].
    pub fn new(inner: &'a dyn super::ColumnWeight) -> Self {
        assert!(inner.nu_cols() >= LOG_PACKING, "a Frobenius expansion's inner matrix has a power axis");
        Self { inner, powers: frobenius_encode() }
    }

    /// `Φ[k, u]`.
    #[inline]
    pub fn phi(&self, k: usize, u: usize) -> F128 {
        self.powers.entries[(k << LOG_PACKING) | u]
    }

    /// A column point over `(k, c)` with `k` Boolean: `bits(k) ‖ cells`.
    fn at_power(k: usize, cells: &[F128]) -> Vec<F128> {
        morps_core::mle::index_point(k, LOG_PACKING).into_iter().chain(cells.iter().copied()).collect()
    }

    /// `(I ⊗ Φᵀ)·y`: a vector over `(k, c)` spread to `(u, c)`.
    fn spread_powers(&self, y: &[F128]) -> Vec<F128> {
        let mut out = vec![F128::ZERO; y.len()];
        for (c, ys) in y.chunks(PACKING).enumerate() {
            for (k, &v) in ys.iter().enumerate() {
                if v.is_zero() {
                    continue;
                }
                for u in 0..PACKING {
                    out[PACKING * c + u] += v * self.phi(k, u);
                }
            }
        }
        out
    }
}

impl FoldMatrixProver for FrobeniusExpanded<'_> {
    fn nu_rows(&self) -> usize {
        self.inner.nu_rows()
    }
    fn nu_cols(&self) -> usize {
        self.inner.nu_cols()
    }
    /// `V · ((I ⊗ Φ)·w)`: each cell's bits recomposed into its `2^7`
    /// powers, then `V`.
    fn apply(&self, w: &[F128]) -> Vec<F128> {
        debug_assert_eq!(w.len(), 1usize << self.nu_cols());
        let mut x = vec![F128::ZERO; w.len()];
        for (c, ws) in w.chunks(PACKING).enumerate() {
            for (u, &v) in ws.iter().enumerate() {
                if v.is_zero() {
                    continue;
                }
                for k in 0..PACKING {
                    x[PACKING * c + k] += self.phi(k, u) * v;
                }
            }
        }
        self.inner.apply(&x)
    }
    fn apply_transpose(&self, w: &[F128]) -> Vec<F128> {
        self.spread_powers(&self.inner.apply_transpose(w))
    }
    fn transpose_eq(&self, w: &crate::eqmat::EqSum) -> Vec<F128> {
        self.spread_powers(&self.inner.transpose_eq(w))
    }
    /// `Σ_k φ[k] · V·eq(bits(k) ‖ c)`: one of `V`'s column evaluations a power.
    fn apply_eq(&self, col: &[F128]) -> Vec<F128> {
        let phi = power_weights(&col[..LOG_PACKING]);
        let mut out = vec![F128::ZERO; 1usize << self.nu_rows()];
        for (k, &f) in phi.iter().enumerate() {
            if f.is_zero() {
                continue;
            }
            morps_field::kernels::axpy(&mut out, f, &self.inner.apply_eq(&Self::at_power(k, &col[LOG_PACKING..])));
        }
        out
    }
    /// The extension's sum over `k`, one of `V`'s evaluations a power.
    fn mle_rows(&self, rows: &[&[F128]], col: &[F128]) -> Vec<F128> {
        let phi = power_weights(&col[..LOG_PACKING]);
        let mut out = vec![F128::ZERO; rows.len()];
        for (k, &f) in phi.iter().enumerate() {
            if f.is_zero() {
                continue;
            }
            morps_field::kernels::axpy(&mut out, f, &self.inner.mle_rows(rows, &Self::at_power(k, &col[LOG_PACKING..])));
        }
        out
    }
}

/// A Frobenius expansion's columns, streamed: cell `c`'s `2^7` power
/// weights `u_c[k]` read off `V`'s own columns, then bit `u`'s weight
/// `Σ_k u_c[k]·Φ[k, u]` over the nonzero powers. Nothing over the bit cube
/// is built.
impl ColumnWeight for super::FrobeniusExpanded<'_> {
    fn column_weight(&self, rows: &RowWeight<'_>, c: usize) -> F128 {
        let (cell, u) = (c >> 7, c & 127);
        let mut acc = F128::ZERO;
        for k in 0..128 {
            let w = self.inner.column_weight(rows, (cell << 7) | k);
            if !w.is_zero() {
                acc += w * self.phi(k, u);
            }
        }
        acc
    }
    fn column_weight_block(&self, rows: &RowWeight<'_>, c0: usize, scale: F128, out: &mut [F128]) {
        let mut powers = [F128::ZERO; 128];
        for (cell, slots, dst) in cell_runs(c0, out) {
            powers.fill(F128::ZERO);
            self.inner.column_weight_block(rows, cell << LOG_PACKING, scale, &mut powers);
            // The cell itself (`k = 0`): `Φ[0, u] = β_u = x^u`, so its bit weights
            // are `w` shifted ([`add_shifted`]).
            if !powers[0].is_zero() {
                add_shifted(powers[0], slots.start, dst);
            }
            for (k, &w) in powers.iter().enumerate().skip(1) {
                if w.is_zero() {
                    continue;
                }
                for (u, o) in slots.clone().zip_eq(dst.iter_mut()) {
                    *o += w * self.phi(k, u);
                }
            }
        }
    }
}

/// `w·x^s` for `s < 64`: the 128-bit shift, and the `s` bits it pushes
/// past `x^127` folded back by `x^128 = x^7 + x^2 + x + 1`. The overflow
/// `o < 2^s` times `0x87` has degree below `s + 8 ≤ 71`, so one fold is
/// the whole reduction.
#[inline(always)]
fn shl_reduce(w: F128, s: usize) -> F128 {
    if s == 0 {
        return w;
    }
    let o = w.hi >> (64 - s);
    F128 { lo: (w.lo << s) ^ o ^ (o << 1) ^ (o << 2) ^ (o << 7), hi: ((w.hi << s) | (w.lo >> (64 - s))) ^ (o >> 63) ^ (o >> 62) ^ (o >> 57) }
}

/// `dst[i] += w·x^(u0 + i)` for `u0 + dst.len() ≤ 128`: a cell's bit
/// weights at its first power, `Φ[0, u] = β_u = x^u`
/// ([`morps_cart::builtin::packing_basis`]), as shifts of `w`, equal to
/// `w * Φ[0, u]`. Four independent chains of [`morps_field::mul_by_x`],
/// each started by `x_pow`; the entries past four equal chains take
/// `x_pow` directly.
pub fn add_shifted(w: F128, u0: usize, dst: &mut [F128]) {
    debug_assert!(u0 + dst.len() <= 128);
    let q = dst.len() / 4;
    let (chains, rest) = dst.split_at_mut(4 * q);
    if q > 0 {
        let mut ch = [0, 1, 2, 3].map(|j| x_pow(w, u0 + j * q));
        let (a, bcd) = chains.split_at_mut(q);
        let (b, cd) = bcd.split_at_mut(q);
        let (c, d) = cd.split_at_mut(q);
        for i in 0..q {
            a[i] += ch[0];
            b[i] += ch[1];
            c[i] += ch[2];
            d[i] += ch[3];
            ch = ch.map(morps_field::mul_by_x);
        }
    }
    for (i, o) in rest.iter_mut().enumerate() {
        *o += x_pow(w, u0 + 4 * q + i);
    }
}

/// `w·x^u` for `u < 128`: [`shl_reduce`] once below `x^64`, twice above.
#[inline]
fn x_pow(w: F128, u: usize) -> F128 {
    if u < 64 { shl_reduce(w, u) } else { shl_reduce(shl_reduce(shl_reduce(w, 32), 32), u - 64) }
}

impl super::PowerTable {
    /// The extension at the column point `col` (LSB-first, the seven bit
    /// variables low): `Σ_(c, k) W(k, c)·(Φ·eq(col_bits))[k]·eq(col_cells, c)`
    /// over the nonzeros, `eq(col_cells, ·)` a [`SplitEq`](morps_field::split_eq::SplitEq).
    /// One pass over the entries, nothing over the column cube built.
    ///
    /// # Panics
    ///
    /// If `col` does not span the table's columns.
    pub fn mle(&self, col: &[F128]) -> F128 {
        assert_eq!(col.len(), self.nu_cols, "a power table's point spans its columns");
        let phi = power_weights(&col[..LOG_PACKING]);
        let cells = morps_field::split_eq::SplitEq::new(&col[LOG_PACKING..]);
        // The entries are sorted by index, so by cell.
        let raw = morps_field::split_eq::SplitEq::new(col).dot_sorted(self.raw.iter().map(|&(x, v)| (x as usize, v)));
        raw + cells.dot_sorted(self.entries.iter().map(|&(x, v)| ((x >> LOG_PACKING) as usize, v * phi[(x as usize) & (PACKING - 1)])))
    }
}

#[cfg(test)]
mod frobenius_tests {
    use super::*;
    use crate::eqmat::EqSum;
    use crate::matrix::{ColumnWeight, RowWeight, SPLIT_ROWS_MIN, SplitRows};
    use morps_cart::builtin::packing_basis;
    use morps_core::testing::SplitMix;

    /// `V_bits = V · (I ⊗ Φ)`, written out entry by entry over `V`'s
    /// nonzeros: the reference.
    fn expanded(v: &DenseMatrix) -> DenseMatrix {
        let phi = frobenius_encode();
        let nc = v.nu_cols;
        let mut entries = vec![F128::ZERO; v.entries.len()];
        for (i, &e) in v.entries.iter().enumerate() {
            if e.is_zero() {
                continue;
            }
            let (row_cell, k) = (i >> LOG_PACKING, i & (PACKING - 1));
            for u in 0..PACKING {
                entries[(row_cell << LOG_PACKING) | u] += e * phi.entries[(k << LOG_PACKING) | u];
            }
        }
        DenseMatrix { nu_rows: v.nu_rows, nu_cols: nc, entries }
    }

    /// A sparse `V` over `(power, cell)`: three entries a row, each at a
    /// power drawn from `powers`.
    fn sparse_v(s: &mut SplitMix, nu_r: usize, nu_cells: usize, powers: &[usize]) -> DenseMatrix {
        let nc = LOG_PACKING + nu_cells;
        let mut entries = vec![F128::ZERO; 1usize << (nu_r + nc)];
        for r in 0..1usize << nu_r {
            for _ in 0..3 {
                let c = (s.word() as usize) % (1 << nu_cells);
                let k = powers[(s.word() as usize) % powers.len()];
                entries[(r << nc) | (c << LOG_PACKING) | k] += s.f128();
            }
        }
        DenseMatrix { nu_rows: nu_r, nu_cols: nc, entries }
    }

    /// The closed form is the matrix product at random points and at
    /// points with zero and one coordinates.
    #[test]
    fn power_weights_are_phi_applied() {
        let mut r = SplitMix(0x9F1E);
        let mut points: Vec<Vec<F128>> = (0..8).map(|_| r.point(LOG_PACKING)).collect();
        points.push(vec![F128::ZERO; LOG_PACKING]);
        points.push(vec![F128::ONE; LOG_PACKING]);
        points.push((0..LOG_PACKING).map(|i| if i % 2 == 0 { F128::ONE } else { r.f128() }).collect());
        for p in points {
            assert_eq!(power_weights(&p), frobenius_encode().apply(&eq_table(&p)), "at {p:?}");
        }
    }

    /// **`Φ` is the Frobenius over bits**: row `k` applied to a cell's
    /// bits is the cell's `2^k`-th power, and row 0 is the packing basis.
    #[test]
    fn phi_is_the_frobenius_over_bits() {
        let phi = frobenius_encode();
        let mut s = SplitMix(0xF40B);
        let x = s.f128();
        let bits: Vec<F128> = (0..PACKING).map(|u| if x.bit(u) { F128::ONE } else { F128::ZERO }).collect();
        let mut p = x;
        for (k, pk) in phi.apply(&bits).into_iter().enumerate() {
            assert_eq!(pk, p, "row {k} is not the 2^{k}-th power");
            p = p.square();
        }
        assert!((0..PACKING).all(|u| phi.entries[u] == packing_basis(u)), "row 0 is β");
    }

    /// Every face of [`FrobeniusExpanded`] against the written-out
    /// `V · (I ⊗ Φ)`: the applies, the eq-shaped faces and the extension at
    /// random points.
    #[test]
    fn the_frobenius_expansion_is_the_product() {
        let mut s = SplitMix(0xF40C);
        let (nu_r, nu_cells) = (3usize, 2usize);
        let v = sparse_v(&mut s, nu_r, nu_cells, &[0, 1, 5, 64, 127]);
        let m = FrobeniusExpanded::new(&v);
        let dense = expanded(&v);
        let (nr, nc) = (1usize << nu_r, 1usize << (LOG_PACKING + nu_cells));
        assert_eq!((m.nu_rows(), m.nu_cols()), (nu_r, LOG_PACKING + nu_cells));

        let (w, y) = (s.point(nc), s.point(nr));
        assert_eq!(m.apply(&w), dense.apply(&w), "apply");
        assert_eq!(m.apply_transpose(&y), dense.apply_transpose(&y), "apply_transpose");
        let mut sum = EqSum::new();
        for _ in 0..2 {
            sum.push(s.f128(), s.point(nu_r));
        }
        assert_eq!(m.transpose_eq(&sum), dense.transpose_eq(&sum), "transpose_eq");
        let col = s.point(LOG_PACKING + nu_cells);
        assert_eq!(m.apply_eq(&col), dense.apply(&eq_table(&col)), "apply_eq");
        let (r0, r1) = (s.point(nu_r), s.point(nu_r));
        assert_eq!(m.mle_rows(&[&r0, &r1], &col), vec![dense.mle(&r0, &col), dense.mle(&r1, &col)], "mle_rows");
    }

    /// The streamed columns `Σ_k u_c[k]·Φ[k, u]` against the written-out
    /// transpose, per column and per block (blocks starting and ending inside a
    /// cell), under a row weight over [`SPLIT_ROWS_MIN`] rows (the √-split).
    #[test]
    fn its_streamed_columns_are_the_products() {
        let mut s = SplitMix(0xF40E);
        let (nu_r, nu_cells) = (SPLIT_ROWS_MIN, 1usize);
        let v = sparse_v(&mut s, nu_r, nu_cells, &[0, 3, 100]);
        let m = FrobeniusExpanded::new(&v);
        let dense = expanded(&v);
        let nc = 1usize << (LOG_PACKING + nu_cells);
        let mut sum = EqSum::new();
        for _ in 0..2 {
            sum.push(s.f128(), s.point(nu_r));
        }
        let rows = SplitRows::of(&sum, nu_r);
        let view = rows.view();
        assert!(matches!(view, RowWeight::Split { .. }), "the rows run split at SPLIT_ROWS_MIN");
        let want = dense.apply_transpose(&rows.table());
        for c in [0usize, 5, 127, 128, nc - 1] {
            assert_eq!(m.column_weight(&view, c), want[c], "column {c}");
        }
        for (c0, len) in [(0usize, nc), (3, 130), (127, 2), (200, 56)] {
            let scale = s.f128();
            let mut got = vec![F128::ZERO; len];
            m.column_weight_block(&view, c0, scale, &mut got);
            let want_block: Vec<F128> = (0..len).map(|i| scale * want[c0 + i]).collect();
            assert_eq!(got, want_block, "block {c0}+{len}");
        }
    }

    /// **With every entry at power 0 it is the basis expansion**: the
    /// same matrix, face for face, as `A ⊗ βᵀ` written out densely —
    /// column `128·c + u` is `A[·, c]·β_u`, `β` the packing basis.
    #[test]
    fn at_power_zero_it_is_the_basis_expansion() {
        let mut s = SplitMix(0xF40D);
        let (nu_r, nu_cells) = (3usize, 2usize);
        let v = sparse_v(&mut s, nu_r, nu_cells, &[0]);
        let cells = DenseMatrix {
            nu_rows: nu_r,
            nu_cols: nu_cells,
            entries: (0..1usize << (nu_r + nu_cells))
                .map(|i| v.entries[((i >> nu_cells) << v.nu_cols) | ((i & ((1 << nu_cells) - 1)) << LOG_PACKING)])
                .collect(),
        };
        let nu_cols = nu_cells + LOG_PACKING;
        let b = DenseMatrix {
            nu_rows: nu_r,
            nu_cols,
            entries: (0..1usize << (nu_r + nu_cols))
                .map(|i| {
                    let (row, col) = (i >> nu_cols, i & ((1 << nu_cols) - 1));
                    cells.entries[(row << nu_cells) | (col >> LOG_PACKING)] * packing_basis(col & (PACKING - 1))
                })
                .collect(),
        };
        let f = FrobeniusExpanded::new(&v);
        let (w, y) = (s.point(1 << f.nu_cols()), s.point(1 << nu_r));
        assert_eq!(f.apply(&w), b.apply(&w));
        assert_eq!(f.apply_transpose(&y), b.apply_transpose(&y));
        let (rp, cp) = (s.point(nu_r), s.point(f.nu_cols()));
        assert_eq!(f.mle_rows(&[&rp], &cp), b.mle_rows(&[&rp], &cp));
        assert_eq!(f.apply_eq(&cp), b.apply_eq(&cp));
    }
}
