//! The generated constants (§6.1): `Φ` and the untwisted duals `D`.
//!
//! Both depend only on the field and its packing basis, so the format names
//! them and pins their construction, as it pins the NTT's. With
//! `β_u = x^u` and `β_u^∨` its dual under the absolute trace `Tr`:
//!
//! ```text
//! Φ[k, u] = β_u^(2^k)      D[i, u] = (β_u^∨)^(2^(128 - i))      k, i, u < 128
//! ```
//!
//! Each table is built once per process, `128²` operations, and every
//! operation is dense on it. This is the one copy of the basis, `Φ` and `D`:
//! `morps-sumcheck` and `morps-pcs` read them from here.

use std::sync::OnceLock;

use morps_field::{F128, F256Unreduced, PACKING, ZipEq};

/// `β_u = x^u`, `u < 128`, the packing basis: only bit `u` set, so a cell
/// is `Σ_u bit_u(cell)·β_u` exactly.
pub fn packing_basis(u: usize) -> F128 {
    F128::from_u128(1u128 << u)
}

/// The Frobenius orbit `(x, x², x⁴, …, x^(2^127))`, entry `k` squared
/// from entry `k − 1`.
fn orbit(mut x: F128) -> [F128; PACKING] {
    std::array::from_fn(|_| {
        let next = x.square();
        std::mem::replace(&mut x, next)
    })
}

/// `Tr(z)`, the absolute trace of `F_{2^128}`.
pub fn trace(z: F128) -> bool {
    orbit(z).into_iter().fold(F128::ZERO, |acc, c| acc + c) == F128::ONE
}

/// The coordinate traces, bit `u` holding `Tr(x^u)`: a constant of the
/// field, which `the_trace_mask_is_the_traces` holds to [`trace`].
const TRACE_MASK: u128 = 0x8200_0000_0000_0000_0000_0000_0000_0000;

/// The Gram matrix of the packing basis under the trace, row `i` bit `j`
/// holding `Tr(x^i·x^j)`. `Tr` is `F_2`-linear, so it is a parity against
/// [`TRACE_MASK`], and `x^i·x^j` is the power `x^(i+j)`: 255 powers, each
/// the one before times `x`.
fn gram() -> Vec<u128> {
    let w = PACKING;
    let x = packing_basis(1);
    let powers: Vec<u128> = std::iter::successors(Some(F128::ONE), |&p| Some(p * x)).take(2 * w - 1).map(F128::to_u128).collect();
    let tr = |k: usize| u128::from((powers[k] & TRACE_MASK).count_ones() & 1);
    (0..w).map(|i| (0..w).fold(0u128, |acc, j| acc | (tr(i + j) << j))).collect()
}

/// The trace dual of [`packing_basis`]: `Tr(β_u^∨·β_v) = [u = v]`. The Gram
/// matrix of the basis under the trace (`gram`), inverted over `F_2`.
pub fn dual_basis() -> &'static [F128] {
    static TABLE: OnceLock<Vec<F128>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let w = PACKING;
        let basis: Vec<F128> = (0..w).map(packing_basis).collect();
        // Augmented rows: the Gram row in the low `w` bits' place, the inverse
        // accumulating in `inv`.
        let mut gram = gram();
        let mut inv: Vec<u128> = (0..w).map(|i| 1u128 << i).collect();
        for col in 0..w {
            let pivot = (col..w).find(|&r| (gram[r] >> col) & 1 == 1).expect("a basis has an invertible Gram matrix");
            gram.swap(col, pivot);
            inv.swap(col, pivot);
            for r in 0..w {
                if r != col && (gram[r] >> col) & 1 == 1 {
                    gram[r] ^= gram[col];
                    inv[r] ^= inv[col];
                }
            }
        }
        inv.iter().map(|&row| (0..w).filter(|&j| (row >> j) & 1 == 1).fold(F128::ZERO, |acc, j| acc + basis[j])).collect()
    })
}

/// `Φ`, row `k` (the Frobenius power) then column `u` (the slot), `128²`
/// entries flat.
pub fn phi() -> &'static [F128] {
    static TABLE: OnceLock<Vec<F128>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let w = PACKING;
        let mut t = vec![F128::ZERO; w * w];
        for u in 0..w {
            for (k, b) in orbit(packing_basis(u)).into_iter().enumerate() {
                t[k * w + u] = b;
            }
        }
        t
    })
}

/// **`cᵀ·Φ`**, the bit weights `w[u] = Σ_k c[k]·Φ[k, u]` of a cell read
/// at the Frobenius powers `c` (`docs/sumcheck-kernels.md` §5). At
/// most [`DIRECT_POWERS`] nonzero powers, or under a carry-less multiply,
/// each adds its row of `Φ` (unreduced products); otherwise the
/// normal-basis correlation: with `θ_j = θ^(2^j)` and
/// `β_u = Σ_j N[u, j]·θ_j`, `w[u] = Σ_j N[u, j]·D[j]`,
/// `D[j] = Σ_k c[k]·θ_(j+k mod 128)`, `3^7` unreduced products by
/// Karatsuba, `128` reductions, then additions.
pub fn phi_combine(c: &[F128; PACKING]) -> [F128; PACKING] {
    let powers = c.iter().filter(|v| !v.is_zero()).count();
    if !morps_field::cmul::SOFTWARE || powers <= DIRECT_POWERS {
        let t = phi();
        return std::array::from_fn(|u| {
            let mut acc = morps_field::kernels::Acc256::zero();
            for (k, &v) in c.iter().enumerate().filter(|(_, v)| !v.is_zero()) {
                acc.mac(v, t[k * PACKING + u]);
            }
            acc.reduce()
        });
    }
    normal_combine(c)
}

/// [`phi_combine`] by the normal-basis correlation, at any `c`.
fn normal_combine(c: &[F128; PACKING]) -> [F128; PACKING] {
    let nb = normal_basis();
    let rev: [F128; PACKING] = std::array::from_fn(|m| c[m.wrapping_neg() & (PACKING - 1)]);
    let mut prod = [F256Unreduced::ZERO; 2 * PACKING];
    let (mut sums, mut mids) = ([F128::ZERO; 2 * PACKING], [F256Unreduced::ZERO; 2 * PACKING]);
    karatsuba(&rev, &nb.theta, &mut prod, (&mut sums, &mut mids));
    let d: [F128; PACKING] = std::array::from_fn(|j| (prod[j] ^ prod[j + PACKING]).reduce());
    std::array::from_fn(|u| {
        let (mut acc, mut bits) = (F128::ZERO, nb.coords[u]);
        while bits != 0 {
            acc += d[bits.trailing_zeros() as usize];
            bits &= bits - 1;
        }
        acc
    })
}

/// `(I ⊗ Φᵀ)·y`: a vector over `(k, c)` spread to `(u, c)`, a cell at a
/// time by [`phi_combine`], a zero cell left zero.
pub fn spread_powers(y: &[F128]) -> Vec<F128> {
    let mut out = vec![F128::ZERO; y.len()];
    for (ys, dst) in y.as_chunks::<PACKING>().0.iter().zip_eq(out.as_chunks_mut::<PACKING>().0) {
        if ys.iter().any(|v| !v.is_zero()) {
            *dst = phi_combine(ys);
        }
    }
    out
}

/// Nonzero powers above which [`phi_combine`] takes the normal-basis
/// correlation under the software field: a row is `128` products and the
/// correlation about `2,200`.
pub const DIRECT_POWERS: usize = 16;

/// A normal basis `θ_j = θ^(2^j)` and the packing basis in it:
/// `β_u = Σ_j bit_j(coords[u])·θ_j`.
struct NormalBasis {
    theta: [F128; PACKING],
    coords: [u128; PACKING],
}

/// The normal basis of the first `θ = x^121 + s` whose conjugates are
/// independent over `F₂`. In degree `2^7` an element is normal exactly
/// when its trace is `1`; under `x^128 + x^7 + x^2 + x + 1` every `x^i`
/// below `x^121` has trace `0` and `x^121` trace `1`, so `s = 0` is taken.
fn normal_basis() -> &'static NormalBasis {
    static NB: OnceLock<NormalBasis> = OnceLock::new();
    NB.get_or_init(|| (0u128..).find_map(|s| NormalBasis::of(F128::from_u128(1 << 121 | s))).expect("a normal element exists"))
}

impl NormalBasis {
    /// `θ`'s orbit and, by Gauss–Jordan over `F₂`, each bit `x^b` in it,
    /// then each `β_u` as the sum of its bits'; `None` if the orbit is
    /// dependent. A row keeps `bits = Σ_j bit_j(coords)·θ_j`.
    fn of(theta: F128) -> Option<Self> {
        let theta = orbit(theta);
        let mut rows: [(u128, u128); PACKING] = std::array::from_fn(|j| (theta[j].to_u128(), 1u128 << j));
        for col in 0..PACKING {
            let pivot = (col..PACKING).find(|&r| rows[r].0 >> col & 1 == 1)?;
            rows.swap(col, pivot);
            let p = rows[col];
            for (r, row) in rows.iter_mut().enumerate() {
                if r != col && row.0 >> col & 1 == 1 {
                    *row = (row.0 ^ p.0, row.1 ^ p.1);
                }
            }
        }
        let coords = std::array::from_fn(|u| {
            let mut bits = packing_basis(u).to_u128();
            let mut acc = 0u128;
            while bits != 0 {
                acc ^= rows[bits.trailing_zeros() as usize].1;
                bits &= bits - 1;
            }
            acc
        });
        Some(Self { theta, coords })
    }
}

/// `out = a·b` as polynomials of `a.len()` (a power of two) coefficients,
/// unreduced, `out` twice as long; each scratch at least `2·a.len()`.
fn karatsuba(a: &[F128], b: &[F128], out: &mut [F256Unreduced], (sums, mids): (&mut [F128], &mut [F256Unreduced])) {
    let n = a.len();
    if n == 1 {
        (out[0], out[1]) = (a[0].mul_unreduced(b[0]), F256Unreduced::ZERO);
        return;
    }
    let h = n / 2;
    let (lo, hi) = out.split_at_mut(n);
    karatsuba(&a[..h], &b[..h], lo, (sums, mids));
    karatsuba(&a[h..], &b[h..], hi, (sums, mids));
    let (ab, sums) = sums.split_at_mut(n);
    let (mid, mids) = mids.split_at_mut(n);
    let (sa, sb) = ab.split_at_mut(h);
    for i in 0..h {
        (sa[i], sb[i]) = (a[i] + a[h + i], b[i] + b[h + i]);
    }
    karatsuba(sa, sb, mid, (sums, mids));
    for i in 0..n {
        mid[i] ^= out[i] ^ out[n + i];
    }
    for (o, &m) in out[h..h + n].iter_mut().zip_eq(mid.iter()) {
        *o ^= m;
    }
}

/// `D`, row `i` then column `u`, `128²` entries flat.
pub fn untwisted_duals() -> &'static [F128] {
    static TABLE: OnceLock<Vec<F128>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let w = PACKING;
        let mut t = vec![F128::ZERO; w * w];
        for (u, &dual) in dual_basis().iter().enumerate() {
            // Entry `(128 − i) mod 128` of the orbit: 128 squarings is the
            // identity on `F_{2^128}`, so `i = 0` is the dual itself.
            let chain = orbit(dual);
            for i in 0..w {
                t[i * w + u] = chain[(128 - i) % 128];
            }
        }
        t
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both ways of `cᵀ·Φ` are `Φ` written out, at a full, a sparse and a
    /// zero power vector.
    #[test]
    fn the_phi_product_is_the_rows_of_phi() {
        let t = phi();
        let mut x = F128::from_u128(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c834);
        let mut next = || {
            x = x * x + F128::from_u128(3);
            x
        };
        let full: [F128; PACKING] = std::array::from_fn(|_| next());
        let sparse: [F128; PACKING] = std::array::from_fn(|k| if k % 37 == 5 { next() } else { F128::ZERO });
        for c in [full, sparse, [F128::ZERO; PACKING]] {
            let want: Vec<F128> = (0..PACKING).map(|u| (0..PACKING).fold(F128::ZERO, |a, k| a + c[k] * t[k * PACKING + u])).collect();
            assert_eq!(phi_combine(&c).to_vec(), want);
            assert_eq!(normal_combine(&c).to_vec(), want);
        }
    }

    /// The dual is a dual: `Tr(β_u^∨·β_v) = [u = v]`.
    #[test]
    fn the_dual_basis_is_the_trace_dual() {
        let d = dual_basis();
        for (u, du) in d.iter().enumerate() {
            for v in 0..PACKING {
                assert_eq!(trace(*du * packing_basis(v)), u == v, "({u},{v})");
            }
        }
    }

    /// [`gram`] is the Gram matrix entry by entry, each `Tr(b_i·b_j)` as
    /// [`trace`]'s squarings make it; the dual basis is its inverse, so its
    /// table is bit-identical too.
    #[test]
    fn the_gram_matrix_is_the_traces() {
        let basis: Vec<F128> = (0..PACKING).map(packing_basis).collect();
        let slow: Vec<u128> = basis.iter().map(|&bi| basis.iter().enumerate().fold(0u128, |acc, (j, &bj)| acc | (u128::from(trace(bi * bj)) << j))).collect();
        assert_eq!(gram(), slow);
    }

    /// [`TRACE_MASK`] is each coordinate's trace, as [`trace`]'s squarings
    /// make it.
    #[test]
    fn the_trace_mask_is_the_traces() {
        let t = (0..PACKING).fold(0u128, |t, u| t | (u128::from(trace(packing_basis(u))) << u));
        assert_eq!(t, TRACE_MASK);
    }

    /// `Φ`'s row `k` is the `2^k`-th power of the row-0 combination.
    #[test]
    fn phi_rows_are_frobenius_powers() {
        let n = PACKING;
        let t = phi();
        for u in [0, 1, n / 2, n - 1] {
            assert_eq!(t[u], packing_basis(u));
            for k in 1..n {
                assert_eq!(t[k * n + u], t[(k - 1) * n + u].square(), "k={k} u={u}");
            }
        }
    }

    /// `D[i, u]^(2^i)` is the dual element (`i = 0` is the dual basis).
    #[test]
    fn duals_untwist_to_the_dual_basis() {
        let n = PACKING;
        let (t, dual) = (untwisted_duals(), dual_basis());
        for u in [0, 3, n - 1] {
            assert_eq!(t[u], dual[u], "row 0");
            for i in [1usize, 7, n - 1] {
                let mut x = t[i * n + u];
                for _ in 0..i {
                    x = x.square();
                }
                assert_eq!(x, dual[u], "i={i} u={u}");
            }
        }
    }
}
