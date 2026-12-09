//! Throughput kernels for the zk-Ligero ring switch: the algebra of the
//! reference paths with word-level operations.
//!
//! - [`transpose128`]: bit-matrix transpose
//!   (Hacker's-Delight block swaps on `u128` rows);
//! - [`f_acc_from_residual`]: the rank-1 witness pass read off a lincheck
//!   residual, the same F₂ matrix transposed;
//! - [`orbit_from_f_acc`]: that pass's sums turned into the rank-1 term's
//!   orbit values, `t_i = κ_i[w]·Σ_g (x^g)^{2^i}·F_g`;
//! - [`lambda_map`]: the orbit projection `Λ′(z) = Σ_i eq(r'',i)·z^{2^i}` as
//!   an [`F2Map`] (byte-sliced, 16 lookups per application);
//! - [`residual_weight_fast`]: the residual weight through `Λ′`.
//!
//! Per-source orbit accumulation lives on
//! [`super::protocol::ConstraintSource`].

use morps_field::ZipEq;
use morps_field::{F2Map, F128};

use morps_cart::builtin::{dual_basis, phi};
use morps_field::PACKING;

/// In-place 128×128 bit-matrix transpose: afterwards, bit `u` of
/// `rows[c]` equals bit `c` of the original `rows[u]`.
pub fn transpose128(rows: &mut [u128; 128]) {
    let mut j: usize = 64;
    let mut m: u128 = (1u128 << 64) - 1;
    while j != 0 {
        let mut k: usize = 0;
        while k < 128 {
            // LSB-first columns (bit c = column c): pair the high bits of
            // rows[k] with the low bits of rows[k+j]. (Hacker's Delight's
            // classic form assumes MSB-first columns and would transpose
            // along the anti-diagonal here.)
            let t = ((rows[k] >> j) ^ rows[k + j]) & m;
            rows[k] ^= t << j;
            rows[k + j] ^= t;
            k = (k + j + 1) & !j;
        }
        j >>= 1;
        m ^= m << j;
    }
}

/// The rank-1 witness pass read off a lincheck residual. The pass computes
/// `F_g = Σ_cells bit_g(pow·a)·f`; a reduction that folded the same eq
/// tensor holds `ŝ_j = Σ_cells a·bit_j(f)`, and the two are readings of one
/// F₂ matrix
///
/// ```text
/// M[g][j] = Σ_cells bit_g(a)·bit_j(f) = bit_j(F_g) = bit_g(ŝ_j)
/// ```
///
/// so `F` at `pow = 1` is `ŝ` bit-transposed, and the batching power enters
/// as one F₂ matrix multiply (multiplication by `pow` is F₂-linear):
///
/// ```text
/// F_g^{pow} = Σ_h bit_g(pow·x^h)·F_h^{1}
/// ```
///
/// `residual` must be the fold of the committed grid against the
/// constraint's own eq tensor (`docs/zk-lincheck.md` §3,
/// `docs/pcs-interface.md` §2.3); a wrong one produces a wrong message,
/// which the residual claim rejects.
pub fn f_acc_from_residual(residual: &[F128], pow: F128) -> Vec<F128> {
    // `ŝ` is indexed by the packing slot `j` (it folds `bit_j(f)` over
    // cells); `F` by the `L` basis `g` (it folds `bit_g(a)`, `a = pow·eq`
    // an `L` element). Both run to 128, and in the packing basis `x^j`
    // `bit_j` is the raw `u128` bit (`docs/packing-field.md` §3).
    debug_assert!(residual.len() <= PACKING);
    let mut rows = [0u128; PACKING];
    for (r, s) in rows[..residual.len()].iter_mut().zip_eq(residual.iter()) {
        *r = s.to_u128();
    }
    // Now `rows[g]` is `F_g`'s packing coordinates at pow = 1: bit j of
    // row g was bit g of ŝ_j.
    transpose128(&mut rows);
    let mut out = vec![F128::ZERO; PACKING];
    let x_gen = morps_cart::builtin::packing_basis(1);
    let mut p = pow;
    for &f_h in rows.iter() {
        let f_h = F128::from_u128(f_h);
        if !f_h.is_zero() {
            let mut bits = p.to_u128();
            while bits != 0 {
                out[bits.trailing_zeros() as usize] += f_h;
                bits &= bits - 1;
            }
        }
        p *= x_gen;
    }
    out
}

/// The rank-1 term's orbit values from its witness pass
/// (`docs/packing-field.md` §3, "Prover"):
///
/// ```text
/// t_i = κ_i[w] · Σ_g (x^g)^{2^i} · F_g
/// ```
///
/// with `F_g = Σ_cells bit_g(pow·a)·f` and `κ_i[w]`
/// ([`super::twist::kappa_of`]) the slot vector's constants: Frobenius is
/// additive and fixes F₂, so `(pow·a)^{2^i} = Σ_g bit_g(pow·a)·(x^g)^{2^i}`.
/// `(x^g)^{2^i}` is `Φ[i, g]` ([`phi`]), so this is `128·w`
/// multiplications by constants (128 basis elements by `w` powers, plus `w`
/// by `κ`), independent of the witness size.
pub fn orbit_from_f_acc(f_acc: &[F128], kappa: &[F128]) -> Vec<F128> {
    // `g` runs over the **`L` basis** (`f_acc`, 128 of them: `a` is an
    // `L` element), `i` over the **Frobenius powers** (`kappa`, 128 of
    // them).
    debug_assert_eq!(f_acc.len(), PACKING, "F is indexed by the L basis");
    let b = phi().as_chunks::<PACKING>().0;
    let mut out = vec![F128::ZERO; kappa.len()];
    for (i, o) in out.iter_mut().enumerate() {
        if kappa[i].is_zero() {
            continue;
        }
        let mut acc = F128::ZERO;
        for (g, fg) in f_acc.iter().enumerate() {
            if !fg.is_zero() {
                acc += b[i][g] * *fg;
            }
        }
        *o = kappa[i] * acc;
    }
    out
}

/// The orbit projection `Λ′(z) = Σ_i eq(r'',i)·z^{2^i}` as a byte-sliced
/// map, built from its images on the packing basis (`Φ` again). F₂-linear in `z`, so an [`F2Map`]; consumed by
/// [`residual_weight_fast`] and `zk::Constraints::rank1_gmap`.
pub fn lambda_map(eq_r: &[F128]) -> F2Map {
    // **`Λ′`'s domain is `L`, not `P`.** It is applied to the batched
    // weights `W(y, u) ∈ L`, so the map needs the image of each of
    // **128** basis elements — `Λ′(x^g) = Σ_{i<w} eq(r'',i)·(x^g)^{2^i}`
    // — while the *sum* runs over the `w` Frobenius powers. Sizing the
    // images by `w` would be a map on the wrong space
    // (`docs/packing-field.md` §3).
    let b = phi().as_chunks::<PACKING>().0;
    let mut images = vec![F128::ZERO; PACKING];
    for (g, img) in images.iter_mut().enumerate() {
        let mut acc = F128::ZERO;
        for (i, e) in eq_r.iter().enumerate() {
            acc += *e * b[i][g];
        }
        *img = acc;
    }
    F2Map::new(&images)
}

/// The residual weight `W′ = Σ_u β_u^∨·Λ′(W_u)` ([`lambda_map`], one per
/// `r''`), which expands to `Σ_i eq(r'',i)·A_i`: equal to
/// `protocol::reference::residual_weight`.
pub fn residual_weight_fast(eq_map: &F2Map, w_slots: &[F128]) -> F128 {
    debug_assert_eq!(w_slots.len(), PACKING);
    let dual = dual_basis();
    let mut acc = F128::ZERO;
    for (u, wu) in w_slots.iter().enumerate() {
        let lam = eq_map.apply(wu.to_u128());
        if !lam.is_zero() {
            acc += dual[u] * lam;
        }
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ligero::protocol::reference::residual_weight;
    use crate::ligero::twist::kappa_of;
    use morps_core::testing::SplitMix;
    use morps_field::{LOG_PACKING, eq_table};

    #[test]
    fn transpose_matches_naive() {
        let mut s = SplitMix(0x7125);
        let mut rows = [0u128; 128];
        for r in rows.iter_mut() {
            *r = s.f128().to_u128();
        }
        let orig = rows;
        transpose128(&mut rows);
        for (u, &o) in orig.iter().enumerate() {
            for (c, &rc) in rows.iter().enumerate() {
                assert_eq!((rc >> u) & 1, (o >> c) & 1, "transpose bit ({u},{c})");
            }
        }
    }

    #[test]
    fn f2map_matches_naive() {
        let mut s = SplitMix(0xF2);
        let mut images = [F128::ZERO; 128];
        for im in images.iter_mut() {
            *im = s.f128();
        }
        let map = F2Map::new(&images[..]);
        for _ in 0..16 {
            let x = s.f128();
            let mut want = F128::ZERO;
            for (u, im) in images.iter().enumerate() {
                if x.bit(u) {
                    want += *im;
                }
            }
            assert_eq!(map.apply(x.to_u128()), want);
        }
    }

    /// The transpose route to `F_g` against the cell scatter, at a batching
    /// power other than 1.
    #[test]
    fn f_acc_from_a_residual_matches_the_cell_scatter() {
        let mut s = SplitMix(0xF0DE);
        let cells: Vec<(F128, F128)> = (0..500).map(|_| (s.f128(), s.f128())).collect(); // (a, f)
        for pow in [F128::ONE, s.f128(), s.f128()] {
            // The scatter `accumulate_orbit` would do over the cells.
            let mut want = vec![F128::ZERO; PACKING];
            for &(a, f) in &cells {
                let mut bits = (pow * a).to_u128();
                while bits != 0 {
                    want[bits.trailing_zeros() as usize] += f;
                    bits &= bits - 1;
                }
            }
            // The residual a lincheck over the same eq tensor would
            // hold: `ŝ_j = Σ a·bit_j(f)`, the **packing** coordinate.
            let duals = dual_basis();
            let mut residual = vec![F128::ZERO; PACKING];
            for (j, sj) in residual.iter_mut().enumerate() {
                for &(a, f) in &cells {
                    if morps_cart::builtin::trace(duals[j] * f) {
                        *sj += a;
                    }
                }
            }
            assert_eq!(f_acc_from_residual(&residual, pow), want);
        }
    }

    #[test]
    fn fast_paths_match_reference() {
        let mut s = SplitMix(0xFA57);
        let r: Vec<F128> = (0..LOG_PACKING).map(|_| s.f128()).collect();
        let eq = eq_table(&r);
        let eq_map = lambda_map(&eq);
        for _ in 0..8 {
            let w: Vec<F128> = (0..PACKING).map(|_| s.f128()).collect();
            assert_eq!(residual_weight_fast(&eq_map, &w), residual_weight(&w, &eq), "residual weight");
        }
    }

    /// The collapsed rank-1 orbit route (`F_g` then [`orbit_from_f_acc`])
    /// against the dense `Σ_cells f·A_i` on a hand-built rank-1 grid, at a
    /// batching power other than 1.
    #[test]
    fn orbit_from_f_acc_matches_the_dense_orbit_values() {
        let mut s = SplitMix(0x0B17_F0DE);
        let w: Vec<F128> = (0..PACKING).map(|_| s.f128()).collect();
        let cells: Vec<(F128, F128)> = (0..200).map(|_| (s.f128(), s.f128())).collect(); // (a, f)
        for pow in [F128::ONE, s.f128()] {
            // The definition: every cell's weights are `pow·a·w`.
            let mut want = vec![F128::ZERO; PACKING];
            for &(a, f) in &cells {
                let mut ws = vec![F128::ZERO; PACKING];
                for (u, wu) in ws.iter_mut().enumerate() {
                    *wu = pow * a * w[u];
                }
                let av = kappa_of(&ws);
                for (t, ai) in want.iter_mut().zip(av.iter()) {
                    *t += f * *ai;
                }
            }
            // The collapsed route.
            let mut f_acc = vec![F128::ZERO; PACKING];
            for &(a, f) in &cells {
                let mut bits = (pow * a).to_u128();
                while bits != 0 {
                    f_acc[bits.trailing_zeros() as usize] += f;
                    bits &= bits - 1;
                }
            }
            assert_eq!(orbit_from_f_acc(&f_acc, &kappa_of(&w)), want);
        }
    }
}
