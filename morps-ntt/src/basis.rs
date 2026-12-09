//! **The encoding matrix by its basis** (`docs/additive-encode-mle.md` §1–§4,
//! `docs/cart-format.md` §6): the domain and basis tables, the entry formula
//! `E[j, i] = X̂_i(ω_j) = Π_{t ∈ bits(i)} Ŵ_t(ω_j)`, the row evaluation
//! `(E·u)[j]` ([`Matrix::code_at`]), and the closed forms a CART reader's
//! operations take ([`Matrix::left_mult`], [`Matrix::mle_eval`],
//! [`Matrix::transpose_mult`]). Scalar and small: everything a verifier
//! needs, and no forward transform ([`crate::transform`]'s). A decider reads
//! this module only.
//!
//! The basis is `β_t = x^t` and the domain the coset `u₀ + span(β_0 … β_{n−1})`,
//! `u₀ = x^64` ([`Domain::StandardCoset`]) or `0` ([`Domain::Subspace`]). The
//! entry formula is the definition; every other operation here, and the
//! transform, is tested against it.

use morps_field::kernels;
use morps_field::{F128, ZipEq};

/// The evaluation set of an encoding: the basis `β_t = x^t` spans `V`, and
/// the domain is `u₀ + V`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Domain {
    /// `u₀ = x^64`, outside every standard span of at most 64 dimensions,
    /// so no codeword position is a message position: the code the PCS
    /// commits under.
    StandardCoset,
    /// `u₀ = 0`: the principal subspace `{0, …, 2^n − 1}`.
    Subspace,
}

impl Domain {
    /// The coset offset `u₀`.
    pub fn offset(self) -> F128 {
        match self {
            Domain::StandardCoset => F128::new(0, 1),
            Domain::Subspace => F128::ZERO,
        }
    }
}

/// **The basis tables of a `2^dim` domain**: `row(t)[k] = Ŵ_t(β_{t+k})` for
/// `t + k < dim` (so `row(t)[0] = 1`) and `offset(t) = Ŵ_t(u₀)`, the
/// normalized subspace polynomials `Ŵ_t = W_t / W_t(β_t)` on the basis and
/// on the offset. Every value of the encoding is an F₂-span of these: one
/// recurrence, which the transform's twiddles read too.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tables {
    rows: Vec<Vec<F128>>,
    offsets: Vec<F128>,
}

impl Tables {
    /// The tables of `{1, x, …, x^{dim−1}}` on `domain`.
    ///
    /// The unnormalized recurrence `W_0(X) = X`,
    /// `W_t(X) = W_{t−1}(X)·(W_{t−1}(X) + W_{t−1}(β_{t−1}))` runs on the
    /// basis and on the offset together; each row is then normalized by
    /// `W_t(β_t)`. The unnormalized row seeds the next one, so the
    /// normalized copy is what is stored.
    ///
    /// # Panics
    ///
    /// `dim > 64`: the basis must stop short of the offset `x^64`.
    pub fn new(dim: usize, domain: Domain) -> Self {
        assert!(dim <= 64, "a standard basis of at most 64 dimensions");
        let mut rows: Vec<Vec<F128>> = Vec::with_capacity(dim);
        let mut offsets: Vec<F128> = Vec::with_capacity(dim);
        // `row[k] = W_t(β_{t+k})`, `point = W_t(u₀)`.
        let mut row: Vec<F128> = (0..dim).map(|t| F128::from_u128(1u128 << t)).collect();
        let mut point = domain.offset();
        for t in 0..dim {
            if t > 0 {
                let w_beta = row[0];
                row = row[1..].iter().map(|&w| w * (w + w_beta)).collect();
                point = point * (point + w_beta);
            }
            let inv = row[0].inv();
            rows.push(row.iter().map(|&w| w * inv).collect());
            offsets.push(point * inv);
        }
        Self { rows, offsets }
    }

    /// `dim`: the domain has `2^dim` points.
    pub fn dim(&self) -> usize {
        self.rows.len()
    }

    /// `Ŵ_t` on the basis from `β_t` up: `[Ŵ_t(β_t) = 1, Ŵ_t(β_{t+1}), …]`.
    pub fn row(&self, t: usize) -> &[F128] {
        &self.rows[t]
    }

    /// `Ŵ_t(u₀)`, zero on the subspace. A reader of [`Self::row`] alone
    /// computes the subspace's matrix at the coset's dimensions.
    pub fn offset(&self, t: usize) -> F128 {
        self.offsets[t]
    }

    /// `Ŵ_t(ω_j) = Ŵ_t(u₀) + Σ_{b ≥ t} bit_b(j)·Ŵ_t(β_b)`.
    ///
    /// Bits below `t` do not appear because `Ŵ_t` vanishes on
    /// `span(β_0 … β_{t−1})`, which is also why one twiddle serves a whole
    /// butterfly block.
    #[inline]
    pub fn w_hat(&self, t: usize, j: u64) -> F128 {
        let row = &self.rows[t];
        let mut acc = self.offsets[t];
        let mut rest = j >> t;
        let mut b = 0usize;
        while rest != 0 {
            if rest & 1 == 1 {
                acc += row[b];
            }
            rest >>= 1;
            b += 1;
        }
        acc
    }
}

/// **The encoding matrix `E`**: `2^log_code` rows (codeword positions) by
/// `2^log_msg` columns (novel-basis coefficients), `E[j, i] = X̂_i(ω_j)` over
/// [`Tables`] of `log_code` dimensions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Matrix {
    log_msg: usize,
    tables: Tables,
}

impl Matrix {
    /// The `2^log_code × 2^log_msg` encoding on `domain`.
    ///
    /// # Panics
    ///
    /// `log_msg > log_code` or `log_code > 64`; a reader of a descriptor
    /// checks it first (`morps_cart::ntt::check_desc`).
    pub fn new(log_msg: usize, log_code: usize, domain: Domain) -> Self {
        assert!(log_msg <= log_code, "a message longer than its codeword");
        Self { log_msg, tables: Tables::new(log_code, domain) }
    }

    /// `k`: log₂ of the columns.
    pub fn log_msg(&self) -> usize {
        self.log_msg
    }

    /// `n`: log₂ of the rows.
    pub fn log_code(&self) -> usize {
        self.tables.dim()
    }

    /// The basis tables, `log_code` dimensions.
    pub fn tables(&self) -> &Tables {
        &self.tables
    }

    /// `2^log_code`: codeword positions.
    pub fn num_rows(&self) -> usize {
        1usize << self.log_code()
    }

    /// `2^log_msg`: message coefficients.
    pub fn num_cols(&self) -> usize {
        1usize << self.log_msg
    }

    /// [`Tables::w_hat`].
    #[inline]
    pub fn w_hat(&self, t: usize, j: u64) -> F128 {
        self.tables.w_hat(t, j)
    }

    /// Row `j`'s tensor factors `Ŵ_t(ω_j)`, `t < log_msg`:
    /// `E[j, ·] = ⊗_t (1, factors[t])`.
    pub fn row_factors(&self, j: u64) -> Vec<F128> {
        (0..self.log_msg).map(|t| self.w_hat(t, j)).collect()
    }

    /// `E[j, i] = X̂_i(ω_j) = Π_{t ∈ bits(i)} Ŵ_t(ω_j)`: the definition.
    pub fn entry(&self, j: u64, i: u64) -> F128 {
        debug_assert!(j < self.num_rows() as u64 && i < self.num_cols() as u64);
        let mut acc = F128::ONE;
        let mut rest = i;
        let mut t = 0usize;
        while rest != 0 {
            if rest & 1 == 1 {
                acc *= self.w_hat(t, j);
            }
            rest >>= 1;
            t += 1;
        }
        acc
    }

    /// **`code.at`**: `(E·u)[j]` at each row `j` of `rows`, by rows: no
    /// transform and no codeword. `u` is zero-extended to `2^log_msg`.
    ///
    /// Row `j` is the tensor `⊗_t (1, Ŵ_t(ω_j))` over the message bits, so
    /// its dot with `u` folds `u` one bit at a time, low bit first:
    /// `u'[m] = u[2m] + Ŵ_t(ω_j)·u[2m+1]`. `O(len u)` products and
    /// `O(log_msg · log_code)` additions a row.
    ///
    /// # Panics
    ///
    /// A message longer than `2^log_msg`, or a row past `2^log_code`; a
    /// reader of untrusted positions checks them first.
    pub fn code_at(&self, u: &[F128], rows: &[u64]) -> Vec<F128> {
        assert!(u.len() as u128 <= 1u128 << self.log_msg, "a message longer than the code's columns");
        let mut buf = Vec::with_capacity(u.len());
        rows.iter()
            .map(|&j| {
                assert!((j as u128) < 1u128 << self.log_code(), "a row past the code");
                buf.clear();
                buf.extend_from_slice(u);
                let mut t = 0;
                while buf.len() > 1 {
                    let c = self.w_hat(t, j);
                    let half = buf.len().div_ceil(2);
                    for m in 0..half {
                        let hi = buf.get(2 * m + 1).copied().unwrap_or(F128::ZERO);
                        buf[m] = buf[2 * m] + c * hi;
                    }
                    buf.truncate(half);
                    t += 1;
                }
                buf.first().copied().unwrap_or(F128::ZERO)
            })
            .collect()
    }

    /// `Ŵ_m(ω_j)` for every codeword position, indexed by `h = j >> m` (the
    /// factor depends on no lower bit), built by XOR-doubling
    /// `w[h + 2^t] = w[h] + row[t]` from the coset constant.
    fn w_hat_table(&self, m: usize) -> Vec<F128> {
        let n = self.log_code();
        let row = self.tables.row(m);
        let mut wv = Vec::with_capacity(1usize << (n - m));
        wv.push(self.tables.offset(m));
        for &r in &row[..n - m] {
            for x in 0..wv.len() {
                let v = wv[x] + r;
                wv.push(v);
            }
        }
        wv
    }

    /// `Eᵀ·eq(point)` over the message indices, `point` the codeword
    /// variables, LSB first, as the transposed twisted-CT operator product:
    ///
    /// ```text
    /// u = Π_b ( (1 + point[b])·I + point[b] · ⊗_i [[1,0],[w_{i,b},1]] )
    ///     · ⊗_i [[1,0],[Ŵ_i(u₀),1]] · e_∅
    /// ```
    ///
    /// one codeword bit per factor. `O(2^k · k · n)`.
    pub fn left_mult(&self, point: &[F128]) -> Vec<F128> {
        let (n_e, n_r) = (point.len(), self.log_msg);
        assert_eq!(n_e, self.log_code(), "a codeword point spans the code");
        let mut g = vec![F128::ZERO; 1usize << n_r];
        g[0] = F128::ONE;
        // The coset constant is one more triangular factor, applied
        // unconditionally: the factors commute and compose by adding their
        // `w` vectors, so `T_off·e_∅` is the starting vector.
        for i in 0..n_r {
            triangular(&mut g, i, self.tables.offset(i));
        }
        let mut h = vec![F128::ZERO; 1usize << n_r];
        for (b, &p) in point.iter().enumerate() {
            h.copy_from_slice(&g);
            for i in 0..n_r.min(b + 1) {
                triangular(&mut h, i, self.tables.row(i)[b - i]);
            }
            // g ← (1+p)·g + p·h = g + p·(g + h)   (char 2)
            kernels::fold_halves(&mut g, &h, p);
        }
        g
    }

    /// `Ẽ(row, col)`: [`Self::left_mult`] dotted with `eq(col)`.
    /// `O(2^k · k · n)`.
    pub fn mle_eval(&self, row: &[F128], col: &[F128]) -> F128 {
        assert_eq!(col.len(), self.log_msg, "a message point spans the message");
        morps_field::dot(&self.left_mult(row), &morps_field::eq_table(col))
    }

    /// `Eᵀ·w` for any `w` over the codeword positions. Factor `m` depends
    /// only on `j_{≥m}`, so the codeword bits are summed out from the low end
    /// as the message bits come in:
    ///
    /// ```text
    /// s_{m+1}[k_{≤m}, j_{>m}] = Σ_{j_m} s_m[k_{<m}, j_{≥m}] · Ŵ_m(ω_j)^{k_m}
    /// ```
    ///
    /// from `s_0 = w`, the leftover codeword bits summed at the end.
    /// `O(k · 2^n)`.
    pub fn transpose_mult(&self, w: &[F128]) -> Vec<F128> {
        assert_eq!(w.len(), self.num_rows(), "row-vector length");
        let n_r = self.log_msg;
        // s[h·2^m + k]: `k` the message bits below `m`, `h = j >> m`.
        let mut s = w.to_vec();
        let mut next = vec![F128::ZERO; w.len()];
        for m in 0..n_r {
            let wv = self.w_hat_table(m);
            let km = 1usize << m;
            next.fill(F128::ZERO);
            for (h, &wh) in wv.iter().enumerate() {
                let src = &s[h * km..(h + 1) * km];
                // `j_m = h & 1` is summed out; `k_m` is the new high bit.
                let base = (h >> 1) * 2 * km;
                let (lo, hi) = next[base..base + 2 * km].split_at_mut(km);
                for ((a, b), &x) in lo.iter_mut().zip_eq(hi.iter_mut()).zip_eq(src) {
                    *a += x;
                    *b += wh * x;
                }
            }
            std::mem::swap(&mut s, &mut next);
        }
        let mut out = vec![F128::ZERO; 1usize << n_r];
        for chunk in s.chunks(1usize << n_r) {
            for (o, &x) in out.iter_mut().zip_eq(chunk) {
                *o += x;
            }
        }
        out
    }
}

/// The butterfly `[[1,0],[w,1]]` on bit `i` of `v`: `v[k | 2^i] += w·v[k]`
/// for every `k` with bit `i` clear, a block of `2^i` at a time.
fn triangular(v: &mut [F128], i: usize, w: F128) {
    if w == F128::ZERO {
        return;
    }
    let bit = 1usize << i;
    for block in v.chunks_exact_mut(2 * bit) {
        let (lo, hi) = block.split_at_mut(bit);
        if bit >= 8 {
            kernels::axpy(hi, w, lo);
        } else {
            for (y, &x) in hi.iter_mut().zip_eq(lo.iter()) {
                *y += w * x;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transform::encode;
    use morps_field::testing::Xorshift;
    use morps_field::{dot, eq_table};

    const DOMAINS: [Domain; 2] = [Domain::StandardCoset, Domain::Subspace];

    fn vector(seed: u64, len: usize) -> Vec<F128> {
        Xorshift::seeded(seed).point(len)
    }

    /// Every shape the format's reference tests and the transform
    /// differential covered, `(log_msg, log_code)`.
    fn shapes() -> Vec<(usize, usize)> {
        vec![(0, 0), (0, 3), (1, 1), (2, 2), (2, 4), (3, 5), (4, 6), (5, 7), (4, 7), (6, 9)]
    }

    /// **The fast transform computes the matrix the entry formula
    /// defines**: [`encode`] (the forward transform the PCS commits with)
    /// and `Eᵀ·w` ([`Matrix::transpose_mult`]), against `E[j, i]`, every row
    /// and column.
    #[test]
    fn the_transform_matches_the_entry_formula() {
        for domain in DOMAINS {
            for (k, n) in shapes() {
                let e = Matrix::new(k, n, domain);
                let (rows, cols) = (e.num_rows(), e.num_cols());
                let m = vector(1 + k as u64 + 7 * n as u64, cols);
                let code = encode(&e, &m);
                for (j, &got) in code.iter().enumerate() {
                    let want = m.iter().enumerate().fold(F128::ZERO, |acc, (i, &x)| acc + e.entry(j as u64, i as u64) * x);
                    assert_eq!(got, want, "domain={domain:?} k={k} n={n} row {j}");
                }
                let r = vector(2 + k as u64 + 7 * n as u64, rows);
                let rt = e.transpose_mult(&r);
                assert_eq!(rt.len(), cols);
                for (i, &got) in rt.iter().enumerate() {
                    let want = r.iter().enumerate().fold(F128::ZERO, |acc, (j, &x)| acc + x * e.entry(j as u64, i as u64));
                    assert_eq!(got, want, "domain={domain:?} k={k} n={n} col {i}");
                }
            }
        }
    }

    /// The transform against the entry formula at the shape a Ligero
    /// commits at for a 2^24-bit witness, `2^11` columns into `2^15`, on
    /// both domains: sampled rows (every row is `2^26` entries).
    #[test]
    fn the_transform_matches_the_entry_formula_at_a_real_opening_shape() {
        for domain in DOMAINS {
            let e = Matrix::new(11, 15, domain);
            let m = vector(0xC0DE, e.num_cols());
            let code = encode(&e, &m);
            for j in (0..e.num_rows() as u64).step_by(1021).chain([e.num_rows() as u64 - 1]) {
                let want = (0..e.num_cols()).fold(F128::ZERO, |acc, i| acc + e.entry(j, i as u64) * m[i]);
                assert_eq!(code[j as usize], want, "domain={domain:?} row {j}");
            }
        }
    }

    /// **The row evaluation is the codeword**: [`Matrix::code_at`] at every
    /// position (past the message's own rows too) equals the full encoding,
    /// for messages of every length up to the row (zero-extended), on both
    /// domains, at small shapes and at the deployed `pcs.encode` shapes
    /// `(10, 15)`, `(9, 12)` and `(11, 16)`.
    #[test]
    fn code_at_is_the_codeword_at_its_positions() {
        for domain in DOMAINS {
            let mut shapes = shapes();
            shapes.extend([(10, 15), (9, 12), (11, 16)]);
            for (k, n) in shapes {
                let e = Matrix::new(k, n, domain);
                let cols = e.num_cols();
                let full = vector(5 + k as u64 + 7 * n as u64, cols);
                let lens = [0, 1, cols / 2 + 1, cols.saturating_sub(1), cols];
                for len in lens.into_iter().filter(|&l| l <= cols) {
                    let code = encode(&e, &full[..len]);
                    let rows: Vec<u64> = if n <= 9 {
                        (0..e.num_rows() as u64).collect()
                    } else {
                        // Every position is too many at 2^16: the first and
                        // last few, the message's rows' edge, and a stride.
                        let r = e.num_rows() as u64;
                        let edge = cols as u64;
                        [0, 1, edge - 1, edge, edge + 1, r - 2, r - 1].into_iter().chain((0..r).step_by(997)).collect()
                    };
                    let got = e.code_at(&full[..len], &rows);
                    for (&j, g) in rows.iter().zip_eq(&got) {
                        assert_eq!(*g, code[j as usize], "domain={domain:?} k={k} n={n} len={len} row {j}");
                    }
                }
            }
        }
    }

    #[test]
    fn transpose_is_the_adjoint() {
        for domain in DOMAINS {
            for (k, n) in shapes() {
                let e = Matrix::new(k, n, domain);
                let m = vector(3, e.num_cols());
                let r = vector(4, e.num_rows());
                assert_eq!(dot(&r, &encode(&e, &m)), dot(&e.transpose_mult(&r), &m));
            }
        }
    }

    /// `E(k, n)` is the left `2^k` columns of the square `E(n, n)`.
    #[test]
    fn a_narrower_matrix_is_the_left_columns_of_the_square_one() {
        for domain in DOMAINS {
            let square = Matrix::new(5, 5, domain);
            for k in 0..=5 {
                let e = Matrix::new(k, 5, domain);
                for j in 0..32u64 {
                    for i in 0..(1u64 << k) {
                        assert_eq!(e.entry(j, i), square.entry(j, i));
                    }
                }
            }
        }
    }

    /// The closed forms are `E`'s, against the entry formula: `Eᵀ·eq` and
    /// the extension.
    #[test]
    fn the_closed_forms_match_the_entry_formula() {
        for domain in DOMAINS {
            for (k, n) in [(3usize, 5usize), (6, 7), (0, 3), (4, 4)] {
                let e = Matrix::new(k, n, domain);
                let (row, col) = (vector(11 + n as u64, n), vector(12 + k as u64, k));
                let (eq_r, eq_c) = (eq_table(&row), eq_table(&col));
                let left = e.left_mult(&row);
                for (i, &got) in left.iter().enumerate() {
                    let want = eq_r.iter().enumerate().fold(F128::ZERO, |a, (j, &x)| a + x * e.entry(j as u64, i as u64));
                    assert_eq!(got, want, "left mult {i} at k={k} n={n}");
                }
                assert_eq!(e.mle_eval(&row, &col), dot(&e.transpose_mult(&eq_r), &eq_c), "extension at k={k} n={n}");
            }
        }
    }

    /// `X̂_0 = 1`, so a one-column matrix is the all-ones vector.
    #[test]
    fn one_column_is_all_ones() {
        for domain in DOMAINS {
            let e = Matrix::new(0, 4, domain);
            for j in 0..16u64 {
                assert_eq!(e.entry(j, 0), F128::ONE);
            }
            assert_eq!(encode(&e, &[F128::new(5, 9)]), vec![F128::new(5, 9); 16]);
        }
    }

    /// Column 1 is `Ŵ_0(ω_j) = ω_j`, so it reads the domain back and shows the
    /// coset shift; and the two domains are different codes.
    #[test]
    fn the_coset_is_a_shifted_domain() {
        let coset = Matrix::new(3, 3, Domain::StandardCoset);
        let plain = Matrix::new(3, 3, Domain::Subspace);
        for j in 0..8u64 {
            assert_eq!(plain.entry(j, 1), F128::new(j, 0));
            assert_eq!(coset.entry(j, 1), F128::new(j, 1));
        }
        let msg = vector(7, 8);
        assert_ne!(encode(&coset, &msg), encode(&plain, &msg), "the coset shift must move the codeword");
    }

    /// The bound itself is legal on both domains.
    #[test]
    fn sixty_four_dimensions_build() {
        assert_eq!(Matrix::new(0, 64, Domain::StandardCoset).log_code(), 64);
        assert_eq!(Matrix::new(64, 64, Domain::Subspace).log_msg(), 64);
    }
}
