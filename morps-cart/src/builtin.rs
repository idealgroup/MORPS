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

use morps_field::{F128, PACKING};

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
