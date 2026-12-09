//! Weight evaluation via Frobenius twisting (`docs/zk-lincheck.md` §7): the
//! ring switch's residual weight `W′ = Ψ(a)` is a linearized polynomial, so
//! the residual MLEs the verifier's terminal needs are eq evaluations at the
//! Frobenius orbit of the claim point (§7.1–§7.2); in orbit form
//! `c_i = κ_i[w]·eq(r'', i)` (`docs/packing-field.md` §3).
//!
//! The forbidden shortcut (§7.2): `MLE[Ψ∘E](ρ) ≠ Ψ(eq(p, ρ))`, because
//! Frobenius of the single evaluation twists `ρ` too. `Ψ` applies to cube
//! values only (pinned by tests).
//!
//! Eq tables are [`morps_field::eq_table`]'s (bit `l` ↔ coordinate `l`). The row
//! sumcheck binds the top bit first, so its challenges reversed are the row
//! point.

use morps_cart::builtin::dual_basis;
use morps_field::F128;
use morps_field::PACKING;

/// The per-row constants `κ_i[w] = Σ_u β_u^∨·w_u^(2^i)` for slot vector
/// `w`; also a cell's orbit weights `A_i` (the A-transform,
/// `docs/packing-field.md` §3). For `w = β` they are setup constants with
/// `κ_0 = 1` (`kappa_zero_is_one`). Zero slots are skipped, so a sparse
/// vector costs `nnz·w` rather than `w²`.
pub fn kappa_of(w: &[F128]) -> Vec<F128> {
    let width = w.len();
    debug_assert_eq!(width, PACKING, "a slot vector has 128 slots");
    let dual = dual_basis();
    let mut out = vec![F128::ZERO; width];
    // Maintain w_u^(2^i) incrementally across i. Squaring fixes zero, so
    // a slot that starts zero stays zero and never enters either loop.
    let live: Vec<usize> = (0..width).filter(|&u| !w[u].is_zero()).collect();
    let mut wpow: Vec<F128> = w.to_vec();
    for o in out.iter_mut() {
        let mut acc = F128::ZERO;
        for &u in &live {
            acc += dual[u] * wpow[u];
        }
        *o = acc;
        for &u in &live {
            wpow[u] = wpow[u].square();
        }
    }
    out
}

/// The twist identity's reference forms (`docs/zk-lincheck.md` §7) as test
/// oracles for the digit walk and the
/// column tables (`protocol::reference`), against cube sums and the
/// ring-switch path.
#[cfg(test)]
mod tests {
    use super::super::protocol::reference::*;
    use morps_cart::builtin::packing_basis;
    use morps_core::mle::eval_mle;
    use morps_core::testing::SplitMix;
    use morps_field::{LOG_PACKING, eq_table};

    // The reference forms below are written at the full width, which is
    // the one P3a builds; these are the local names for it.
    const D: usize = PACKING;
    const KAPPA: usize = LOG_PACKING;

    fn frobenius_chain_d(x: F128) -> [F128; D] {
        morps_core::mle::frobenius_chain(&x, D).try_into().expect("D powers")
    }
    fn orbit_pair_prefix_d(p: &[F128], alpha: &[F128], n: usize) -> [F128; D] {
        orbit_pair_prefix(p, alpha, n).try_into().expect("D powers")
    }
    fn orbit_values_d<'a>(cells: impl IntoIterator<Item = &'a WeightedCell>) -> [F128; D] {
        orbit_values(PACKING, cells).try_into().expect("D orbit values")
    }
    use super::*;

    /// `κ_i[β]` for the monomial packing basis: setup constants, `κ_0 = 1`.
    fn kappa_beta() -> Vec<F128> {
        let mut b = [F128::ZERO; PACKING];
        for (u, bu) in b.iter_mut().enumerate() {
            *bu = packing_basis(u);
        }
        kappa_of(&b)
    }

    /// The linearized map `Ψ(t) = Σ_i c_i·t^(2^i)` at a **cube value**
    /// `t` — the residual map itself. Applying it to an MLE value is
    /// the forbidden shortcut (§7.2).
    fn psi(coeffs: &[F128], t: F128) -> F128 {
        let tp = frobenius_chain_d(t);
        let mut acc = F128::ZERO;
        for i in 0..D {
            acc += coeffs[i] * tp[i];
        }
        acc
    }

    /// Char-2 one-shot eq: `eq(p, x) = Π_l (1 + p_l + x_l)`.
    fn eq_point(p: &[F128], x: &[F128]) -> F128 {
        assert_eq!(p.len(), x.len());
        let mut acc = F128::ONE;
        for (pl, xl) in p.iter().zip(x.iter()) {
            acc *= F128::ONE + *pl + *xl;
        }
        acc
    }

    /// The orbit factors `eq(p^(i), ρ) = Π_l (1 + p_l^(2^i) + ρ_l)`
    /// for `i = 0..D` (Lemma T2's right-hand side).
    fn orbit_eq(p: &[F128], rho: &[F128]) -> Vec<F128> {
        assert_eq!(p.len(), rho.len());
        let mut cur: Vec<F128> = p.to_vec();
        let mut out = vec![F128::ZERO; D];
        for o in out.iter_mut() {
            *o = eq_point(&cur, rho);
            for cl in cur.iter_mut() {
                *cl = cl.square();
            }
        }
        out
    }

    /// **Lemma T2, the twist identity**: the MLE of `x ↦ Ψ(eq(p, x))`
    /// at `ρ` — `Σ_x eq(ρ,x)·Ψ(eq(p,x)) = Σ_i c_i·Π_l(1 + p_l^(2^i) +
    /// ρ_l)`.
    fn residual_mle(coeffs: &[F128], p: &[F128], rho: &[F128]) -> F128 {
        let orbit = orbit_eq(p, rho);
        (0..D).fold(F128::ZERO, |acc, i| acc + coeffs[i] * orbit[i])
    }

    /// **Lemma T3, tensor rows**: the MLE of `(x,j) ↦
    /// Ψ(eq(p_r,x)·eq(p_c,j))` at `(α, ζ)` — `Σ_i c_i·eq(p_r^(i),
    /// α)·eq(p_c^(i), ζ)`.
    fn tensor_residual_mle(coeffs: &[F128], p_r: &[F128], alpha: &[F128], p_c: &[F128], zeta: &[F128]) -> F128 {
        let orbit_r = orbit_eq(p_r, alpha);
        let orbit_c = orbit_eq(p_c, zeta);
        (0..D).fold(F128::ZERO, |acc, i| acc + coeffs[i] * orbit_r[i] * orbit_c[i])
    }

    fn rand_rpp(s: &mut SplitMix) -> [F128; KAPPA] {
        let mut r = [F128::ZERO; KAPPA];
        for ri in r.iter_mut() {
            *ri = s.f128();
        }
        r
    }
    fn rand_slots(s: &mut SplitMix) -> Vec<F128> {
        (0..PACKING).map(|_| s.f128()).collect()
    }

    #[test]
    fn eq_at_matches_eq_table() {
        let mut seed = SplitMix(0x511D);
        let r = rand_rpp(&mut seed);
        let tab = eq_table(&r);
        for (c, &t) in tab[..PACKING].iter().enumerate() {
            assert_eq!(t, morps_core::mle::eq_at(&r, c as u64), "index convention drift at c={c}");
        }
    }

    #[test]
    fn kappa_zero_is_one() {
        assert_eq!(kappa_beta()[0], F128::ONE, "Σ_u β_u^∨·β_u must be 1");
    }

    /// The residual weight of a cell is `Σ_u β_u^∨·Λ′(w_u)` with
    /// `Λ′(z) = Σ_i eq(r'',i)·z^{2^i}` (`docs/packing-field.md` §3), checked
    /// against [`super::super::residual_weight`] on a one-hot slot vector.
    #[test]
    fn the_orbit_coefficients_are_the_eq_outputs() {
        let mut seed = SplitMix(0xD317);
        let dual = dual_basis();
        for _ in 0..8 {
            let eq_r = eq_table(&rand_rpp(&mut seed));
            for u in [0usize, 1, 40, 127] {
                let z = seed.f128();
                let mut w = [F128::ZERO; PACKING];
                w[u] = z;
                let zp = frobenius_chain_d(z);
                let mut lin = F128::ZERO;
                for i in 0..D {
                    lin += eq_r[i] * zp[i];
                }
                assert_eq!(residual_weight(&w, &eq_r), dual[u] * lin, "slot {u}");
            }
        }
    }

    #[test]
    fn psi_matches_ring_switch_residual() {
        // T1 against the reference path: for a rank-1 row with slot vector w
        // and cell coefficient a (λ^a folded in per `docs/zk-lincheck.md`
        // §6's convention), residual_weight(a·w, eq) == Ψ(λ·a₀) with the
        // λ-free coefficients — checked both plain and λ-scaled.
        let mut seed = SplitMix(0x9517);
        for _ in 0..4 {
            let eq_r = eq_table(&rand_rpp(&mut seed));
            let w = rand_slots(&mut seed);
            let c = coefficients(&kappa_of(&w), &eq_r);
            let lambda = seed.f128();
            let cbar = effective(&c, lambda);
            for _ in 0..4 {
                let a0 = seed.f128();
                // Plain: W(cell, u) = a₀·w_u.
                let mut slots = [F128::ZERO; PACKING];
                for u in 0..PACKING {
                    slots[u] = a0 * w[u];
                }
                assert_eq!(residual_weight(&slots, &eq_r), psi(&c, a0));
                // λ-batched: W(cell, u) = λ·a₀·w_u; effective c̄ on a₀.
                let mut lslots = [F128::ZERO; PACKING];
                for u in 0..PACKING {
                    lslots[u] = lambda * a0 * w[u];
                }
                assert_eq!(residual_weight(&lslots, &eq_r), psi(&cbar, a0));
            }
        }
    }

    #[test]
    fn frobenius_fixes_booleans() {
        // The engine of T2: on the cube, E^(2^i) is the table at the
        // twisted point.
        let mut seed = SplitMix(0xB001);
        let nu = 4;
        let p = seed.point(nu);
        for i in [1usize, 5, 63, 127] {
            let mut p_tw = p.clone();
            for _ in 0..i {
                for c in p_tw.iter_mut() {
                    *c = c.square();
                }
            }
            for idx in 0..(1 << nu) {
                let mut e = morps_core::mle::eq_at(&p, idx as u64);
                for _ in 0..i {
                    e = e.square();
                }
                assert_eq!(e, morps_core::mle::eq_at(&p_tw, idx as u64));
            }
        }
    }

    #[test]
    fn twist_identity_matches_cube_sum() {
        // T2 end-to-end: Σ_x eq(ρ,x)·Ψ(eq(p,x)) == residual_mle, at
        // random (r'', w, λ, p, ρ), small ν.
        let mut seed = SplitMix(0x1D31);
        for nu in [3usize, 5] {
            let eq_r = eq_table(&rand_rpp(&mut seed));
            let cbar = effective(&coefficients(&kappa_of(&rand_slots(&mut seed)), &eq_r), seed.f128());
            let p = seed.point(nu);
            let rho = seed.point(nu);
            let table: Vec<F128> = (0..(1 << nu)).map(|idx| psi(&cbar, morps_core::mle::eq_at(&p, idx as u64))).collect();
            assert_eq!(eval_mle(&table, &rho), residual_mle(&cbar, &p, &rho));
        }
    }

    #[test]
    fn forbidden_shortcut_differs() {
        // §7.2's pin: MLE[Ψ∘E](ρ) ≠ Ψ(eq(p,ρ)) at non-Boolean ρ — no
        // implementation or refactor may take the shortcut.
        let mut seed = SplitMix(0xF0BD);
        let nu = 4;
        let eq_r = eq_table(&rand_rpp(&mut seed));
        let c = coefficients(&kappa_of(&rand_slots(&mut seed)), &eq_r);
        let p = seed.point(nu);
        let rho = seed.point(nu);
        let correct = residual_mle(&c, &p, &rho);
        let shortcut = psi(&c, eq_point(&p, &rho));
        assert_ne!(correct, shortcut, "the forbidden shortcut agreed — investigate");
        // And on the cube they DO agree (Frobenius fixes Booleans):
        for idx in 0..(1 << nu) {
            let x: Vec<F128> = (0..nu).map(|l| if (idx >> l) & 1 == 1 { F128::ONE } else { F128::ZERO }).collect();
            assert_eq!(residual_mle(&c, &p, &x), psi(&c, eq_point(&p, &x)));
        }
    }

    #[test]
    fn tensor_rows_match_per_column_and_jointly() {
        // T3: per Boolean column j, and jointly at a random ζ.
        let mut seed = SplitMix(0x7E27);
        let (nr, nc) = (3usize, 3usize);
        let eq_r = eq_table(&rand_rpp(&mut seed));
        let c = coefficients(&kappa_of(&rand_slots(&mut seed)), &eq_r);
        let p_r = seed.point(nr);
        let p_c = seed.point(nc);
        let alpha = seed.point(nr);
        // Per column j: Σ_x eq(α,x)·Ψ(eq(p_r,x)·eq(p_c,j)).
        for j in 0..(1 << nc) {
            let col: Vec<F128> = (0..(1 << nr)).map(|x| psi(&c, morps_core::mle::eq_at(&p_r, x as u64) * morps_core::mle::eq_at(&p_c, j as u64))).collect();
            let jpt: Vec<F128> = (0..nc).map(|l| if (j >> l) & 1 == 1 { F128::ONE } else { F128::ZERO }).collect();
            assert_eq!(eval_mle(&col, &alpha), tensor_residual_mle(&c, &p_r, &alpha, &p_c, &jpt));
        }
        // Jointly at random ζ.
        let zeta = seed.point(nc);
        let full: Vec<F128> = (0..(1 << (nr + nc)))
            .map(|xj| {
                let (x, j) = (xj & ((1 << nr) - 1), xj >> nr);
                psi(&c, morps_core::mle::eq_at(&p_r, x as u64) * morps_core::mle::eq_at(&p_c, j as u64))
            })
            .collect();
        let point: Vec<F128> = alpha.iter().chain(zeta.iter()).copied().collect();
        assert_eq!(eval_mle(&full, &point), tensor_residual_mle(&c, &p_r, &alpha, &p_c, &zeta));
    }

    #[test]
    fn orbit_pair_prefix_matches_naive_and_full_cube_identity() {
        let mut seed = SplitMix(0x0A17);
        let rho = 4;
        let p = seed.point(rho);
        let alpha = seed.point(rho);
        // Naive per-i comparison at a few Frobenius powers, ragged n.
        for n in [1usize, 5, 11, 16] {
            let pref = orbit_pair_prefix_d(&p, &alpha, n);
            let mut p_tw = p.clone();
            for (i, &pi) in pref[..D].iter().enumerate() {
                if i < 3 || i == 63 || i == 127 {
                    let mut naive = F128::ZERO;
                    for x in 0..n {
                        naive += morps_core::mle::eq_at(&alpha, x as u64) * morps_core::mle::eq_at(&p_tw, x as u64);
                    }
                    assert_eq!(pi, naive, "prefix mismatch at n={n}, i={i}");
                }
                for c in p_tw.iter_mut() {
                    *c = c.square();
                }
            }
        }
        // Full cube, i = 0: the standard pair identity Σ_x eq·eq = eq(α, p).
        let full = orbit_pair_prefix_d(&p, &alpha, 1 << rho);
        assert_eq!(full[0], eq_point(&alpha, &p));
    }

    /// The column side as `eq_at` per (Frobenius power, column), the orbit
    /// advanced by squaring: the oracle the fast form is pinned against.
    fn orbit_column_weights_per_index(p: &[F128], scale: &[F128]) -> Vec<F128> {
        let cols = 1usize << p.len();
        let mut out = vec![F128::ZERO; cols];
        let mut cur = p.to_vec();
        for s in scale.iter() {
            for (c, oc) in out.iter_mut().enumerate() {
                *oc += *s * morps_core::mle::eq_at(&cur, c as u64);
            }
            for cl in cur.iter_mut() {
                *cl = cl.square();
            }
        }
        out
    }

    #[test]
    fn orbit_column_weights_ports_the_per_index_loop() {
        // A **port check**, not an identity: the eq-table-per-power
        // form must reproduce the per-index loop bit for bit,
        // because this vector is the reference `docs/zk-lincheck.md` §7.3's
        // correctness pin holds `μ̃(ξ)`'s closed forms against. Widths span
        // the empty point (one column) to a cube wider than the rayon split,
        // and a zero scale exercises the skip.
        let mut seed = SplitMix(0xC01D);
        for width in [0usize, 1, 3, 7, 11] {
            let p = seed.point(width);
            let mut scale = vec![F128::ZERO; D];
            for (i, s) in scale.iter_mut().enumerate() {
                if i % 17 != 3 {
                    *s = seed.f128();
                }
            }
            assert_eq!(orbit_column_weights(&p, &scale), orbit_column_weights_per_index(&p, &scale), "column weights moved at width {width}");
        }
        // An all-zero scale must still return the right shape of zeros.
        let p = seed.point(4);
        let zero = vec![F128::ZERO; D];
        assert_eq!(orbit_column_weights(&p, &zero), vec![F128::ZERO; 16]);
    }

    #[test]
    fn orbit_column_weights_matches_the_identity_on_the_cube() {
        // And against T2 itself: at a Boolean column j the dense entry
        // is Σ_i scale_i·eq(p^(i), j), which is `orbit_eq` contracted.
        let mut seed = SplitMix(0x0C01);
        let width = 5;
        let p = seed.point(width);
        let mut scale = vec![F128::ZERO; D];
        for s in scale.iter_mut() {
            *s = seed.f128();
        }
        let dense = orbit_column_weights(&p, &scale);
        for (j, &dj) in dense[..1usize << width].iter().enumerate() {
            let jpt: Vec<F128> = (0..width).map(|l| if (j >> l) & 1 == 1 { F128::ONE } else { F128::ZERO }).collect();
            let orbit = orbit_eq(&p, &jpt);
            let want = (0..D).fold(F128::ZERO, |a, i| a + scale[i] * orbit[i]);
            assert_eq!(dj, want, "column {j}");
        }
    }

    #[test]
    fn s0_anchor_against_the_real_ring_switch() {
        // §7.2's anchor on the REAL message path: for a rank-1 row over
        // a small cube, s₀ = dot(orbit_values_d(...), eq(r'')) equals
        // Σ_i c̄_i·f̃(p^(i)).
        let mut seed = SplitMix(0x50AC);
        let nu = 4;
        let rpp = rand_rpp(&mut seed);
        let eq_r = eq_table(&rpp);
        let w = rand_slots(&mut seed);
        let lambda = seed.f128();
        let cbar = effective(&coefficients(&kappa_of(&w), &eq_r), lambda);
        let p = seed.point(nu);
        let f: Vec<F128> = (0..(1 << nu)).map(|_| seed.f128()).collect();
        let cells: Vec<WeightedCell> = (0..(1 << nu))
            .map(|idx| {
                let a = lambda * morps_core::mle::eq_at(&p, idx as u64);
                let mut w_slots = [F128::ZERO; PACKING];
                for u in 0..PACKING {
                    w_slots[u] = a * w[u];
                }
                WeightedCell { f: f[idx], w_slots: w_slots.to_vec() }
            })
            .collect();
        let s0 = morps_field::dot(&orbit_values_d(cells.iter()), &eq_r);
        // Orbit form: Σ_i c̄_i·f̃(p^(i)).
        let mut cur = p.clone();
        let mut orbit_sum = F128::ZERO;
        for cb in cbar.iter() {
            orbit_sum += *cb * eval_mle(&f, &cur);
            for cl in cur.iter_mut() {
                *cl = cl.square();
            }
        }
        assert_eq!(s0, orbit_sum, "s₀ anchor failed against the real orbit path");
    }
}
