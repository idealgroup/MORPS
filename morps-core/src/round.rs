//! Sumcheck round updates as **pure functions**, generic over the value
//! domain [`Arith`]: recover the one coefficient the wire drops, evaluate
//! at the challenge for the next claim. The verifier runs it to advance and
//! the prover to assert it advanced the same way; at `R = F128` it is the
//! field update, at `R = Affine<_>` the padded verifier's rows
//! ([`crate::sym`]). Both recoveries are division-free.
//!
//! | family | wire carries | recovered from | claim passes through as |
//! | --- | --- | --- | --- |
//! | [`eq_round`], [`eq_round_wide`] | `q₁ … q_d` | `σ = q₀ + τ(q₁ + … + q_d)` | `σ` |
//! | [`sum_round`] | `c₀, c₂ … c_d` | `σ = c₁ + c₂ + … + c_d` | `r·σ` |
//!
//! [`eq_round`] is eq-factored, `s(X) = eq(τ, X)·q(X)`, and the claim tracks
//! `q`: the eq-stripped convention, no eq prefix accumulates
//! (`docs/keccak-gkr.tex` §6).

use crate::sym::Arith;

/// Coefficients in the largest message any current protocol sends (a
/// cubic: the χ bracket's degree 2 times the linear weight `P`).
pub const MAX_COEFFS: usize = 4;

/// Evaluate a univariate in coefficient form (ascending) by Horner, seeded
/// from the top coefficient rather than from zero, so no `0·x` product
/// appears (a gate in a traced run).
#[inline]
pub fn poly_eval<R: Arith>(c: &[R], x: &R) -> R {
    let mut it = c.iter().rev();
    let Some(top) = it.next() else { return R::zero() };
    let mut acc = top.clone();
    for ci in it {
        acc = acc.mul(x).add(ci);
    }
    acc
}

/// One eq-factored round. `tail` is `(q₁ … q_d)`; `q₀` is recovered from
/// the incoming claim. Returns `(q₀, q(r))`.
///
/// The claim identity is `σ = q(0) + τ·(q(1) − q(0))`, which in
/// characteristic 2 collapses to `σ = q₀ + τ·Σ_{j≥1} q_j` — no division,
/// and no eq factor multiplied back in. The incoming claim reaches the
/// outgoing one with coefficient exactly `1`.
///
/// A verifier that does not read `q₀` takes [`eq_round_claim`].
#[inline]
pub fn eq_round<R: Arith>(tau: &R, sigma: &R, tail: &[R], r: &R) -> (R, R) {
    debug_assert!(!tail.is_empty() && tail.len() < MAX_COEFFS);
    let mut sum = R::zero();
    for c in tail {
        sum = sum.add(c);
    }
    let q0 = sigma.add(&tau.mul(&sum));
    // q(r) = q₀ + r·(q₁ + q₂r + … ), by Horner over the tail.
    let acc = poly_eval(tail, r);
    let at_r = q0.add(&r.mul(&acc));
    (q0, at_r)
}

/// [`eq_round`]'s outgoing claim `q(r)` alone. A linear tail (`d = 1`)
/// takes one multiplication, `q(r) = q₀ + r·q₁ = σ + (τ + r)·q₁`, and
/// never forms `q₀`; a longer one is [`eq_round`]'s.
#[inline]
pub fn eq_round_claim<R: Arith>(tau: &R, sigma: &R, tail: &[R], r: &R) -> R {
    match tail {
        [q1] => sigma.add(&tau.add(r).mul(q1)),
        _ => eq_round(tau, sigma, tail, r).1,
    }
}

/// One eq-factored round of a long tail `(q₁ … q_d)`, `d` past
/// [`MAX_COEFFS`] (a product of many multilinear factors). As [`eq_round`],
/// with `q(r)` taken over explicit powers of `r`, an even one a square: a
/// Horner chain would multiply the running value, which carries the
/// messages, by `r` at every step. Returns `(q₀, q(r))`.
#[inline]
pub fn eq_round_wide<R: Arith>(tau: &R, sigma: &R, tail: &[R], r: &R) -> (R, R) {
    let mut sum = R::zero();
    for c in tail {
        sum = sum.add(c);
    }
    let q0 = sigma.add(&tau.mul(&sum));
    let mut pw: Vec<R> = Vec::with_capacity(tail.len());
    let mut at_r = q0.clone();
    for (j, c) in tail.iter().enumerate() {
        // `pw[j] = r^{j+1}`.
        let p = match j {
            0 => r.clone(),
            _ if j % 2 == 1 => pw[j / 2].square(),
            _ => pw[j - 1].mul(r),
        };
        at_r = at_r.add(&c.mul(&p));
        pw.push(p);
    }
    (q0, at_r)
}

/// One sum-recovery round. `tail` is `(c₀, c₂ … c_d)`; `c₁` is recovered
/// from `σ = m(0) + m(1) = c₁ + c₂ + … + c_d` (char 2). Returns
/// `(c₁, m(r))`.
///
/// Unlike [`eq_round`], the incoming claim reaches the outgoing one with
/// coefficient `r`, since it enters only through `c₁`.
#[inline]
pub fn sum_round<R: Arith>(sigma: &R, tail: &[R], r: &R) -> (R, R) {
    debug_assert!(tail.len() >= 2 && tail.len() <= MAX_COEFFS);
    let mut c1 = sigma.clone();
    for c in &tail[1..] {
        c1 = c1.add(c);
    }
    // m(r) = c₀ + c₁r + r²·(c₂ + c₃r + … ).
    let high = poly_eval(&tail[1..], r);
    let rr = r.mul(r);
    let at_r = tail[0].add(&r.mul(&c1)).add(&rr.mul(&high));
    (c1, at_r)
}

/// Which update a run of rounds advances its claim by: [`eq_round`] with
/// round `i`'s zeroizer `taus[i]`, or [`sum_round`] for `n` rounds. It
/// is the one thing the transcript walkers
/// ([`crate::channel::Sink::eq_rounds`] and `sum_rounds`, and their
/// [`crate::sym::Source`] mirrors) differ in.
#[derive(Clone, Copy)]
pub(crate) enum Update<'a, R> {
    Eq(&'a [R]),
    Sum(usize),
}

impl<R: Arith> Update<'_, R> {
    /// The number of rounds in the run.
    pub(crate) fn rounds(&self) -> usize {
        match self {
            Update::Eq(taus) => taus.len(),
            Update::Sum(n) => *n,
        }
    }

    /// Round `i`'s update: the recovered coefficient and the next claim.
    #[inline]
    pub(crate) fn step(&self, i: usize, sigma: &R, tail: &[R], r: &R) -> (R, R) {
        match self {
            Update::Eq(taus) => eq_round(&taus[i], sigma, tail, r),
            Update::Sum(_) => sum_round(sigma, tail, r),
        }
    }

    /// Round `i`'s next claim alone, the verifier's ([`eq_round_claim`]).
    #[inline]
    pub(crate) fn next(&self, i: usize, sigma: &R, tail: &[R], r: &R) -> R {
        match self {
            Update::Eq(taus) => eq_round_claim(&taus[i], sigma, tail, r),
            Update::Sum(_) => sum_round(sigma, tail, r).1,
        }
    }

    /// The family's name, for a walker's assertion message.
    pub(crate) fn name(&self) -> &'static str {
        match self {
            Update::Eq(_) => "eq",
            Update::Sum(_) => "sum",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::F128;
    use crate::sym::{Affine, Slot};
    use crate::testing::f;

    /// `eq_round` inverts the identity the prover asserts: given the true
    /// claim, it recovers the true `q₀`.
    #[test]
    fn eq_round_recovers_the_dropped_coefficient() {
        for &tau in &[f(0), f(1), f(0x9e3779b97f4a7c15), f(u128::MAX)] {
            for q in [
                [f(3), f(5), f(7)].to_vec(), // quadratic
                [f(11), f(13)].to_vec(),     // linear (witness rounds)
            ] {
                // The claim the prover would be carrying.
                let sum = q[1..].iter().fold(F128::ZERO, |a, &c| a + c);
                let sigma = q[0] + tau * sum;
                let r = f(0xabad_cafe);
                let (q0, next) = eq_round(&tau, &sigma, &q[1..], &r);
                assert_eq!(q0, q[0], "recovery");
                assert_eq!(next, poly_eval(&q, &r), "claim update");
            }
        }
    }

    /// `eq_round_wide` is `eq_round`'s recovery and claim at any degree.
    #[test]
    fn eq_round_wide_is_the_polynomial_at_the_challenge() {
        for d in [1usize, 2, 3, 5, 10, 11] {
            let q: Vec<F128> = (0..=d).map(|j| f(0x1000_0001 * (j as u128 + 3))).collect();
            let (tau, r) = (f(0x9e3779b97f4a7c15), f(0xabad_cafe));
            let sigma = q[0] + tau * q[1..].iter().fold(F128::ZERO, |a, &c| a + c);
            let (q0, next) = eq_round_wide(&tau, &sigma, &q[1..], &r);
            assert_eq!((q0, next), (q[0], poly_eval(&q, &r)), "d = {d}");
        }
    }

    /// `eq_round_claim` is `eq_round`'s claim, the linear tail's by its
    /// one-multiplication form.
    #[test]
    fn eq_round_claim_is_eq_round_s_claim() {
        for tail in [[f(13)].to_vec(), [f(5), f(7)].to_vec(), [f(2), f(3), f(5)].to_vec()] {
            let (tau, sigma, r) = (f(0x9e37), f(0x51), f(0xabad_cafe));
            assert_eq!(eq_round_claim(&tau, &sigma, &tail, &r), eq_round(&tau, &sigma, &tail, &r).1, "d = {}", tail.len());
        }
    }

    #[test]
    fn sum_round_recovers_the_dropped_coefficient() {
        for m in [
            [f(2), f(3), f(5), f(7)].to_vec(), // cubic: MAX_COEFFS
            [f(2), f(3), f(5)].to_vec(),       // quadratic
        ] {
            // sigma = m(0) + m(1) = c1 + c2 + ... in char 2.
            let sigma = m[1..].iter().fold(F128::ZERO, |a, &c| a + c);
            let mut tail = vec![m[0]];
            tail.extend_from_slice(&m[2..]);
            let r = f(0x1234_5678);
            let (c1, next) = sum_round(&sigma, &tail, &r);
            assert_eq!(c1, m[1], "recovery");
            assert_eq!(next, poly_eval(&m, &r), "claim update");
        }
    }

    /// Both are affine in the incoming claim with public coefficients —
    /// the property `docs/zk-pads.md` §5.5 leans on when it composes the
    /// per-round updates into the round chains `K₁`, `K₂`.
    #[test]
    fn updates_are_affine_in_the_claim() {
        let (d0, d1) = (f(0x100), f(0x200));
        let lin = |g: fn(F128) -> F128| g(d0 + d1) == g(d0) + g(d1) + g(F128::ZERO);
        assert!(lin(|s| eq_round(&f(0x51), &s, &[f(9), f(4)], &f(0x73)).1));
        assert!(lin(|s| sum_round(&s, &[f(9), f(4)], &f(0x73)).1));
    }

    /// The transfer coefficients the mask functional is built from: `1`
    /// through an eq round, `r` through a sum round. Read off by running
    /// the update in the affine domain with the incoming claim as the only
    /// unknown.
    #[test]
    fn the_claim_transfer_coefficients_are_one_and_r() {
        let lift = |v: F128| Affine::<F128>::constant(v);
        let sigma = Affine::slot(Slot::Msg(0), F128::ONE);
        let r = f(0x4242);

        let (_, out) = eq_round(&lift(f(7)), &sigma, &[lift(f(9)), lift(f(4))], &lift(r));
        assert_eq!(out.linear_part(), &[(Slot::Msg(0), F128::ONE)], "an eq round passes the claim through unchanged");

        let (_, out) = sum_round(&sigma, &[lift(f(9)), lift(f(4))], &lift(r));
        assert_eq!(out.linear_part(), &[(Slot::Msg(0), r)], "a sum round scales the claim by r");
    }

    /// A padded message element reaches the next claim with the coefficient
    /// `τ + r` on its pad, and evaluating at the true pad reproduces the
    /// unpadded update exactly.
    #[test]
    fn a_padded_message_shifts_the_claim_by_a_public_coefficient() {
        let (tau, r, m) = (f(0x51), f(0x73), f(0xfeed));
        let (q1, q2, sigma) = (f(9), f(4), f(0x1234));
        // The prover sends q1 padded; q2 and the claim are unpadded here so
        // the coefficient can be read off in isolation.
        let sent = q1 + m;

        let k = Affine::<F128>::constant;
        let wire = [k(sent).add(&Affine::slot(Slot::Msg(0), F128::ONE)), k(q2)];
        let (_, out) = eq_round(&k(tau), &k(sigma), &wire, &k(r));

        assert_eq!(out.linear_part(), &[(Slot::Msg(0), tau + r)], "τ + r^1");
        let at_truth = out.eval(|_| m);
        let (_, plain) = eq_round(&tau, &sigma, &[q1, q2], &r);
        assert_eq!(at_truth, plain, "the row evaluated at the pad is the plain update");
    }
}
