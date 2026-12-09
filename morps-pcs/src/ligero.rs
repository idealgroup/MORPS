//! zk-Ligero ring-switch core, in orbit form (`docs/zk-lincheck.md` §3,
//! `docs/packing-field.md` §3): one batched linear constraint over the bits
//! of the committed cells becomes the ring-switch message `t`, the orbit
//! values `t_i = Σ_cells f·A_i` (`A_i` a cell's orbit weight at Frobenius
//! power `i`, [`twist::kappa_of`] of its slot weights), and an F128 lincheck
//! over the cells. The verifier's two sums (§3.2) are the derivation
//! ([`orbit_check`]) and the `r''`-projection minting the residual weights
//! `W′ = A_0 + Σ_{i≥1} eq(r'',i)·A_i`.
//!
//! The bit-matrix message `Ŝ⟨c⟩ = Σ_i (β_c^∨)^{2^i}·t_i` is one invertible
//! change of coordinates away (a Moore matrix on a basis,
//! the CART builtin's untwisted duals), which `pcs.untwisted_duals` is built from.

pub mod commit;
pub mod constraints;
pub mod fast;
pub mod layout;
pub mod mu;
pub mod protocol;
pub mod twist;

#[cfg(test)]
mod tests {
    use super::protocol::reference::{WeightedCell, orbit_values, residual_weight};
    use morps_artifact::leaf::orbit_check;
    use morps_cart::affine::Native;
    use morps_core::testing::SplitMix;
    use morps_field::{F128, LOG_PACKING, PACKING};

    /// The `pcs.orbit_check` cross-language anchor's value, quoted by the Rust
    /// KAT and `python/morpsa/test_kats.py`.
    const ORBIT_CHECK_KAT: u128 = 0x60a7_7698_42b8_9f6c_0127_789d_7d9d_914f;

    fn rand_cells(seed: &mut SplitMix, n: usize) -> Vec<WeightedCell> {
        (0..n)
            .map(|_| {
                let w: Vec<F128> = (0..PACKING).map(|_| seed.f128()).collect();
                WeightedCell { f: seed.f128(), w_slots: w }
            })
            .collect()
    }

    /// `orbit_check`'s Horner chain is `Σ_{i≥1} t_i^{2^{128−i}}` term by term.
    #[test]
    fn orbit_check_is_the_inverse_frobenius_sum() {
        let mut seed = SplitMix(0x0B17);
        for _ in 0..4 {
            let t: Vec<F128> = (0..PACKING - 1).map(|_| seed.f128()).collect();
            let mut want = F128::ZERO;
            for (i, ti) in t.iter().enumerate() {
                want += ti.frobenius((PACKING - i - 1) as u32);
            }
            assert_eq!(orbit_check(&Native, &t), want);
        }
    }

    /// The identities of `docs/packing-field.md` §3: `Σ_i t_i^{2^{-i}}`
    /// reconstructs `Σ_cells Σ_u W(cell,u)·bit_u(f(cell))`, and
    /// `s₀ = Σ_cells f·W′(cell)`.
    #[test]
    fn usum_identities() {
        let mut seed = SplitMix(0x5AD5);
        for _trial in 0..3 {
            let cells = rand_cells(&mut seed, 17);
            let t = orbit_values(PACKING, cells.iter());

            // u-sum #1 vs the direct bit-level value: `orbit_check` is the
            // sum over the sent indices, and `t_0` the rest.
            let mut v = F128::ZERO;
            for cell in &cells {
                for u in 0..PACKING {
                    if cell.f.bit(u) {
                        v += cell.w_slots[u];
                    }
                }
            }
            assert_eq!(orbit_check(&Native, &t[1..]) + t[0], v, "u-sum #1 does not reconstruct v");

            // u-sum #2 vs the residual lincheck.
            let r: Vec<F128> = (0..LOG_PACKING).map(|_| seed.f128()).collect();
            let eq = morps_field::eq_table(&r);
            let s0 = morps_field::dot(&t, &eq);
            let mut direct = F128::ZERO;
            for cell in &cells {
                direct += cell.f * residual_weight(&cell.w_slots, &eq);
            }
            assert_eq!(s0, direct, "u-sum #2 does not match the residual lincheck");
        }
    }

    /// The cross-language anchor for `pcs.orbit_check`
    /// (`docs/verifier-artifact-format.md` §7.1): the derivation on a fixed,
    /// formula-generated `t`. Python's `morpsa.leaves.OrbitCheck` asserts the
    /// same answer (`python/morpsa/test_kats.py`), pinning the Frobenius
    /// direction and the `F128` multiplication across the two.
    #[test]
    fn orbit_check_kat() {
        let mut t = vec![F128::ZERO; PACKING - 1];
        for (i, ti) in t.iter_mut().enumerate() {
            let k = (i as u64).wrapping_add(1);
            *ti = F128::new(0x9E37_79B9_7F4A_7C15u64.wrapping_mul(k), 0xBF58_476D_1CE4_E5B9u64.wrapping_mul(k));
        }
        assert_eq!(orbit_check(&Native, &t).to_u128(), ORBIT_CHECK_KAT, "pcs.orbit_check moved");
    }

    /// R1′ is a direct one-time pad of the sent `t` (`docs/packing-field.md`
    /// §3.1, `docs/zk-lincheck.md` §4.1):
    ///
    /// - pad cell `π_j`, `j ≥ 1`, has orbit weight `A_i = [i = j]`, so `t_j =
    ///   t_j^{app} + π_j`, a translation by a uniform element;
    /// - the pad's contribution to the derivation is `Σ_{j≥1} π_j^{2^{-j}}`, which
    ///   `ζ` cancels, so the constraint's value stays `0` and `V_field` stays
    ///   one-time-padded (`the_orbit_message_is_uniform` in `crate::zk`);
    /// - this works only at coefficient 1: at `λ^a` the contribution is
    ///   `Σ_j (λ^a π_j)^{2^{-j}}`, in which `λ` does not factor, so no `ζ`
    ///   committed before `λ` could cancel it (checked as an inequality; it is
    ///   why `protocol::batch_coefficients` gives R1′ coefficient 1).
    #[test]
    fn pad_constraint_is_one_time_pad() {
        // The pad is 127 cells, and every statement below is about `L`
        // values and `L`'s inverse Frobenius (`docs/packing-field.md` §3.1).
        let mut seed = SplitMix(0x9AD + PACKING as u64);

        // A pad cell's orbit weights are the indicator, so the whole
        // block's image in the sent `t` is the block itself.
        let pad: Vec<F128> = (1..PACKING).map(|_| seed.f128()).collect();
        let mut t = vec![F128::ZERO; PACKING - 1];
        for (j, pj) in pad.iter().enumerate() {
            t[j] += *pj;
        }
        assert_eq!(t, pad, "the pad adds straight into the orbit values");

        // Against a real application message: `t` is the true message
        // translated, one orbit value at a time.
        let app: Vec<F128> = (1..PACKING).map(|_| seed.f128()).collect();
        let padded: Vec<F128> = app.iter().zip(&pad).map(|(a, p)| *a + *p).collect();
        for j in 0..PACKING - 1 {
            assert_eq!(padded[j] + app[j], pad[j], "orbit value {} is padded by π_{}", j + 1, j + 1);
        }

        // ζ as `commit` derives it, and R1′'s value: zero.
        let zeta = orbit_check(&Native, &pad);
        assert!(!zeta.is_zero(), "a uniform pad has a nonzero ζ here");
        assert_eq!(orbit_check(&Native, &pad) + zeta, F128::ZERO, "R1′: Σ_{{j≥1}} π_j^{{2^{{-j}}}} + ζ must vanish");
        // Spelled out term by term, so the Frobenius direction is
        // pinned here too and not only in
        // `orbit_check_is_the_inverse_frobenius_sum`. The exponent is
        // `L`'s inverse Frobenius, 127 squarings.
        let mut direct = F128::ZERO;
        for (j, pj) in pad.iter().enumerate() {
            direct += pj.frobenius((PACKING - j - 1) as u32);
        }
        assert_eq!(direct, zeta, "ζ is the inverse-Frobenius sum of the pad");

        // The derivation is padded: `V_bits` of the padded message is
        // the true bit part plus ζ, so the value the verifier reads
        // off `t` moves with the commitment and not with the
        // statement.
        assert_eq!(orbit_check(&Native, &padded), orbit_check(&Native, &app) + zeta, "V_bits(t) = V_bits(t^app) + ζ");

        // **Why coefficient 1.** At orbit weight `λ^a` the pad's
        // contribution is `Σ_{j≥1} (λ^a π_j)^{2^{-j}}`, which is not
        // `λ^a·ζ`: λ does not factor through the inverse Frobenius,
        // so a ζ committed before λ could not cancel it.
        let lambda_a = seed.f128();
        let scaled: Vec<F128> = pad.iter().map(|p| lambda_a * *p).collect();
        assert_ne!(orbit_check(&Native, &scaled), lambda_a * zeta, "λ must not factor out of the inverse-Frobenius sum");
    }
}
