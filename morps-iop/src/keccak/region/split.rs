//! Splitting a landed `Preimages` claim (`docs/hash-layout.md` §7.3): one
//! claim `(r, W, γ)` on the relation `Preimages = X ⊕ Shift(Y)` becomes one
//! claim on the committed inputs `X` and one carried claim on `Y`. By
//! F₂-linearity,
//!
//! ```text
//! γ = σ_X ⊕ σ_Y
//! σ_X = Σ_inst eq(r, inst)·⟨W, X_inst⟩
//! σ_Y = Σ_h S̃ᵀ(r, h)·⟨W, Y_h⟩,   S̃ᵀ(r, h) = eq(r, succ(h)) or 0
//! ```
//!
//! ([`super::shift`]; the next selector run evaluates the successor
//! through [`InstanceFactor::Successor`]). The prover publishes `σ_X` as a
//! [`ClaimedSum`] and the verifier takes `σ_Y = γ + σ_X`: one number on the
//! wire. Neither half is checked here.
//!
//! The `X` half binds the twelve state coordinates and lands on `X` itself
//! (the chain's `x_wit`), an evaluation claim an opening answers. The `Y`
//! half must not be bound: the chain's output layer requires a weight that
//! vanishes at the invalid cells (`docs/global-circuit.md` §3 row S2,
//! [`crate::keccak::weight::vanishes_at_invalid`]), so it keeps the landed weight's
//! terms and leaves as a [`Carried`] claim on [`Side::Hashes`].
//!
//! The `X` claim is weighted, not divided ([`XClaim`]): after the twelve
//! rounds the running claim is `W̃(r_state) · X̃(r_state ‖ r)`, and dividing
//! by `W̃(r_state)` would need an inversion, undefined when it is zero.

use morps_core::F128;
use morps_core::channel::{ClaimedSum, Count, Prover, RoundPair as SplitRound, Shape, Sink, Verifier};
use morps_core::error::{VerifyError, at};
use morps_core::sym::{Arith, Domain, Formula, Sinks, Source, one_output};
use morps_field::ZipEq;
use morps_sumcheck::sumcheck::{DensePair, PairSource, product_rounds};

use super::layout::{HashLayout, Side};
use super::select::{Carried, InstanceFactor, Landed, TableClaim};
use super::tables::HashTables;
use crate::keccak::layout::{BLOCK_CELLS, STATE_VARS};
use morps_core::expanded::Output;

/// A claim on the padded input table `X` in weighted form,
/// `value = scale · X̃(point)`: `scale` is the landed weight's closed form
/// at the state half of `point`, multiplied by, never inverted.
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use = "a claim on X: discharge it or hand it on"]
pub struct XClaim<V = F128> {
    /// The point on `X`'s flat index, `ν + 12` coordinates LSB-first: the
    /// twelve state coordinates in slot order (`z ‖ x ‖ y`,
    /// [`crate::keccak::layout::Coords::state`]) then the `ν` instance ones.
    pub point: Vec<V>,
    /// `W̃(r_state)`, the landed weight at the point's state half (the
    /// weight's call, `weight_at`).
    pub scale: V,
    /// The claimed `scale · X̃(point)`.
    pub value: V,
}

morps_core::map_val!(XClaim { vec point, val scale, val value });

/// **What a split reduces to**: the weighted claim on the committed
/// inputs, and the shifted half carried onto `Y`.
#[must_use = "the split's reduced claims: the commitment and the Hashes selector must take them"]
pub struct SplitClaims<V> {
    /// The weighted claim on the committed inputs `X`.
    pub x: XClaim<V>,
    /// The shifted half, carried onto `Y` for a `Hashes` run.
    pub y: Carried<V>,
}

/// The protocol: the published `σ_X`, then [`STATE_VARS`] rounds of
/// [`SplitRound`] over the state cube (`[c0, c2]`, `c1` by the sum rule).
/// The round count is declared [`Count::Var`] and is always
/// [`STATE_VARS`].
pub const SPLIT: Shape = Shape::new(&[(ClaimedSum::KIND, Count::Fixed(1)), (SplitRound::KIND, Count::Var)]);

// ---------------------------------------------------------- the output

#[cfg(any(test, feature = "testing"))]
impl XClaim<F128> {
    /// The honest check: `value == scale · X̃(point)` against the committed
    /// input table, `bits` wide. `x_bits` is [`HashTables::inputs_dense`] or,
    /// equally, the chain's `x_wit` expanded
    /// ([`crate::keccak::layout::expand_packed_plain`]).
    pub fn check(&self, x_bits: &[u64], bits: usize) -> Result<(), VerifyError> {
        if self.point.len() != bits {
            return Err(format!("split: a point of {bits} coordinates, not {}", self.point.len()).into());
        }
        let got = self.scale * morps_core::mle::eval_bits(x_bits, bits, &self.point);
        if got != self.value {
            return Err(VerifyError::Reject { at: "split", index: 0 });
        }
        Ok(())
    }
}

// ------------------------------------------------------------ prover

/// The prover body: fold `X` over the instance axis at `r`, publish the
/// dot against the landed weight, walk the twelve state rounds, and read
/// the two outgoing claims off the terminal.
fn split_body<K: Sink>(ch: &mut K, tables: &HashTables, claim: &TableClaim) -> (SplitClaims<F128>, F128) {
    // `fold_bits` binds the TOP variables, challenges in binding order:
    // the instance's coordinate `k` is flat variable `12 + k`, so the
    // order is `r` reversed — `TableClaim::check`'s convention exactly.
    let rs: Vec<F128> = claim.r.iter().rev().copied().collect();
    let x = tables.fold_inputs(&rs);
    debug_assert_eq!(x.len(), BLOCK_CELLS);
    let w = claim.weight_table();
    let sigma_x = w.iter().zip_eq(&x).fold(F128::ZERO, |a, (&p, &q)| a + p * q);
    ch.message(ClaimedSum::new([sigma_x]));

    // Twelve degree-2 rounds over the state cube, binding the TOP state
    // bit first (slot 11, `y`'s bit 2), so the landing point in slot
    // order is the schedule reversed. One table pair, which is the
    // selector's loop at its narrowest ([`product_rounds`]).
    let mut pair = [DensePair::new(w, x)];
    let (rs, sigma) = product_rounds(ch, "split", STATE_VARS, sigma_x, &mut pair);
    let (w0, x0) = pair[0].terminal();
    let r_state = rs.into_point_top_first();

    // The folded weight IS the scale; the verifier's call is pinned to it
    // by the terminal identity.
    let scale = w0;
    #[cfg(debug_assertions)]
    {
        let (f, ins) = weight_at(claim, &r_state);
        debug_assert_eq!(f.eval(&morps_cart::affine::Native, &ins)[0], w0, "split: the folded weight is not its formula's value");
    }
    debug_assert_eq!(sigma, w0 * x0, "split terminal identity");

    let mut point = r_state;
    point.extend_from_slice(&claim.r);
    (
        SplitClaims {
            x: XClaim { point, scale, value: sigma },
            y: Carried {
                // The shifted half is a statement about `Y`, so it joins a
                // `Hashes` run — never the `Preimages` one it came from.
                side: Side::Hashes,
                factor: InstanceFactor::Successor { r: claim.r.clone() },
                terms: claim.terms.clone(),
                // char 2: `σ_Y = γ − σ_X = γ + σ_X`.
                value: claim.gamma + sigma_x,
            },
        },
        x0,
    )
}

/// Prove the split of a landed `Preimages` claim, returning the claim on
/// `X`, the claim carried onto `Y`, and `X̃` at the `X` claim's point
/// unscaled (the pipeline's phase 4b sends it). The carried claim's value
/// is the caller's to bind before the run that batches it; `σ_X` is bound
/// here, as this protocol's head.
///
/// # Panics
///
/// If the claim is not on [`Side::Preimages`], or its point is not the
/// layout's `ν` coordinates.
pub fn prove_split<S: Sinks>(ch: &mut Prover<S>, tables: &HashTables, claim: &TableClaim) -> (XClaim, Carried, F128) {
    shape_check(&tables.layout, claim).unwrap_or_else(|e| panic!("prove_split: {e}"));
    let (SplitClaims { x, y }, x_eval) = ch.run_phase(SPLIT, STATE_VARS, |k| split_body(k, tables, claim));
    (x, y, x_eval)
}

// ---------------------------------------------------------- verifier

/// What both sides insist on before anything runs: the claim is on the
/// side that is a relation, and its point is the instance axis's.
fn shape_check<V>(layout: &HashLayout, claim: &TableClaim<V>) -> Result<(), String> {
    if claim.side != Side::Preimages {
        return Err(format!("a {:?} claim has no shifted half to split — only Preimages is a relation", claim.side));
    }
    if claim.r.len() != layout.lay.nu {
        return Err(format!("a point of {} coordinates, not {}", claim.r.len(), layout.lay.nu));
    }
    Ok(())
}

/// The verifier arithmetic in the source's domain: read `σ_X`, take
/// `σ_Y = γ + σ_X`, advance through the twelve rounds, and evaluate the
/// landed weight at the landing point. Nothing is emitted.
fn split_relation<Src: Source>(src: &mut Src, layout: &HashLayout, claim: &TableClaim<Src::Val>) -> Result<SplitClaims<Src::Val>, VerifyError> {
    shape_check(layout, claim).map_err(|e| format!("split: {e}"))?;
    let sigma_x = src.scalar::<ClaimedSum>()?;
    let sigma_y = claim.gamma.add(&sigma_x);
    let (rs, sigma) = src.sum_rounds::<SplitRound>("split", STATE_VARS, sigma_x)?;
    // Binding order (top state bit first) → the point, in slot order.
    let r_state = rs.into_point_top_first();
    let (f, ins) = weight_at(claim, &r_state);
    let scale = one_output(src.formula(&f, &ins)?, f.name())?;
    let mut point = r_state;
    point.extend(claim.r.iter().cloned());
    Ok(SplitClaims {
        x: XClaim { point, scale, value: sigma },
        y: Carried { side: Side::Hashes, factor: InstanceFactor::Successor { r: claim.r.clone() }, terms: claim.terms.clone(), value: sigma_y },
    })
}

/// The `Preimages` weight's call ([`Landed::weight_call`]): `W̃(r_state)`, one
/// output.
fn weight_at<V: Arith>(claim: &TableClaim<V>, r_state: &[V]) -> (morps_core::expanded::Expanded, Vec<V>) {
    Landed::new(claim.terms.clone()).weight_call(&[r_state.to_vec()], vec![Output { free: 1, cells: Vec::new() }])
}

/// Run the split in the handle's domain. Errors on a malformed proof or a
/// claim that is not a `Preimages` one; the two reduced claims are their
/// consumers' incoming claims.
pub fn run_split<D: Domain>(v: &mut Verifier<D>, layout: &HashLayout, claim: &TableClaim<D::Val>) -> Result<SplitClaims<D::Val>, VerifyError> {
    let mut src = v.phase(SPLIT, STATE_VARS);
    let out = split_relation(&mut src, layout, claim)?;
    src.close().map_err(at("split"))?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keccak::region::bind;
    use crate::keccak::region::fixtures::{honest_set, measured, small};
    use crate::keccak::region::select::{prove_select, run_select};
    use crate::keccak::region::tables::ClaimSet;
    use morps_core::channel::Message;
    use morps_core::claim::MapVal;
    use morps_core::sym::{Counting, Plain};
    use morps_core::sym::{Fixed, Native};
    use morps_core::testing::SplitMix;
    use morps_core::wire::ProofReader;

    fn bind_verifier(v: &mut Verifier<Native>, vals: &[F128]) -> Vec<Fixed<F128>> {
        bind::read_values(v, vals.len()).expect("the claims replay")
    }

    /// Select then split, one transcript, both sides.
    fn round_trip(t: &HashTables, seed: u64) -> (XClaim, Carried) {
        let set = honest_set(t, Side::Preimages, seed);
        set.verify_against(t).expect("the set is honest");
        let vals: Vec<F128> = set.claims.iter().map(|c| c.value).collect();

        let mut p = Prover::new(b"split-e2e", Plain);
        bind::bind_values(&mut p, &vals);
        let red = prove_select(&mut p, t, &set, &[]);
        red.check(t).expect("the landed Preimages claim is true");
        let (x, y, _) = prove_split(&mut p, t, &red);

        let mut v = Verifier::new(b"split-e2e", Native, ProofReader::new(p.log()));
        let read = bind_verifier(&mut v, &vals);
        assert_eq!(read, vals);
        let vset = bind::read_set(&v, &set, &read);
        let redv = run_select(&mut v, &t.layout, &vset, &[]).expect("select");
        assert_eq!(red, redv.map(|x| **x));
        let SplitClaims { x: xv, y: yv } = run_split(&mut v, &t.layout, &redv).expect("split verifies");
        assert_eq!((&x, &y), (&xv.map(|x| **x), &yv.map(|x| **x)), "the two sides land on the same pair");
        (x, y)
    }

    /// **Test 1.** The two halves are the claim: `γ = σ_X ⊕ σ_Y`, the
    /// `X` half checks against the input table, and the `Y` half checks
    /// against `Y` through the successor.
    #[test]
    fn the_halves_are_the_claim() {
        let t = small().tables;
        for i in 0..2u64 {
            let set = honest_set(&t, Side::Preimages, 0x5911 ^ i);
            let vals: Vec<F128> = set.claims.iter().map(|c| c.value).collect();
            let mut p = Prover::new(b"split-halves", Plain);
            bind::bind_values(&mut p, &vals);
            let red = prove_select(&mut p, &t, &set, &[]);
            let start = p.log().len();
            let ((x, y, x_eval), rec) = morps_core::testing::tamper::record(|| prove_split(&mut p, &t, &red));
            let loc = rec.locator();
            assert!(rec.sent.len() == 1 + STATE_VARS && loc.count(SplitRound::TAG) == STATE_VARS, "σ_X and twelve rounds");
            let sigma_x = morps_core::wire::element_at(&p.log()[start..], loc.locate(ClaimedSum::TAG, 0).expect("σ_X"));
            assert_eq!(red.gamma, sigma_x + y.value, "gamma is the two halves");
            x.check(&t.inputs_dense(), t.layout.bits).expect("the X claim is true of the inputs");
            assert_eq!(x_eval, morps_core::mle::eval_bits(&t.inputs_dense(), t.layout.bits, &x.point), "X̃ at the X claim's point");
            y.check(&t).expect("the Y claim is true of the hashes");
        }
    }

    /// **Test 2.** Honest end to end, both shapes: the prover's and the
    /// verifier's pairs agree, and both halves check.
    #[test]
    fn honest_round_trip() {
        for (i, t) in [small().tables, measured()].into_iter().enumerate() {
            let (x, y) = round_trip(&t, 0xA71E ^ i as u64);
            assert_eq!(x.point.len(), t.layout.bits);
            x.check(&t.inputs_dense(), t.layout.bits).unwrap();
            y.check(&t).unwrap();
        }
        // Every element of the bound values, the selector and the split
        // moved, the stream cut and extended, and a prover lying at every
        // message (`morps_core::testing::tamper`); the verdict is the walk
        // and both halves, checked against the tables.
        use morps_core::testing::tamper::{Cells, Plan, lie_sweep, record, sweep};
        let t = small().tables;
        let set = honest_set(&t, Side::Preimages, 0x5EE7);
        let vals: Vec<F128> = set.claims.iter().map(|c| c.value).collect();
        let run = || {
            let mut p = Prover::new(b"split-e2e", Plain);
            bind::bind_values(&mut p, &vals);
            let red = prove_select(&mut p, &t, &set, &[]);
            let _ = prove_split(&mut p, &t, &red);
            p.log().to_vec()
        };
        let verify = |b: &[u8]| {
            let mut v = Verifier::new(b"split-e2e", Native, ProofReader::new(b));
            let read = bind::read_values(&mut v, vals.len())?;
            let vset = bind::read_set(&v, &set, &read);
            let redv = run_select(&mut v, &t.layout, &vset, &[])?;
            let SplitClaims { x, y } = run_split(&mut v, &t.layout, &redv)?;
            v.finish()?;
            x.map(|x| **x).check(&t.inputs_dense(), t.layout.bits)?;
            y.map(|x| **x).check(&t)
        };
        let (log, rec) = record(run);
        sweep("split wire", &log, &Cells::sent(&rec, 0), Plan::Full, verify).assert_sound();
        lie_sweep("split lies", Plan::Full, &[], run, |b: &Vec<u8>| verify(b)).assert_sound();
    }

    /// **Test 3.** The `X` claim is weighted, not divided: its `scale`
    /// is the landed weight's closed form at the point's state half, and
    /// the value is that times the table's own evaluation.
    #[test]
    fn the_x_claim_is_the_weight_times_the_table() {
        let t = small().tables;
        let (x, _) = round_trip(&t, 0x3CA1E);
        assert_eq!(x.value, x.scale * morps_core::mle::eval_bits(&t.inputs_dense(), t.layout.bits, &x.point));
        // And the carried half's factor is the claim's own instance
        // point, not the landing point of the twelve rounds.
        assert_eq!(x.point[STATE_VARS..].len(), t.layout.lay.nu);
    }

    /// **Test 4.** A `Hashes` claim has nothing to split, and says so.
    #[test]
    fn a_hashes_claim_is_refused() {
        let t = small().tables;
        let mut set = ClaimSet::new(Side::Hashes);
        let mut rng = SplitMix(0x40DE);
        let region = t.layout.groups[0].reads.duplex_challenges;
        let rho = rng.point(t.layout.local_bits(region).unwrap());
        set.push(&t.layout, t.claim(region, &rho).unwrap()).unwrap();
        let vals: Vec<F128> = set.claims.iter().map(|c| c.value).collect();
        let mut p = Prover::new(b"split-side", Plain);
        bind::bind_values(&mut p, &vals);
        let red = prove_select(&mut p, &t, &set, &[]);
        let err = shape_check(&t.layout, &red).unwrap_err();
        assert!(err.contains("only Preimages is a relation"), "{err}");
    }

    /// **Test 5.** A tampered `σ_X` moves the whole split: the `X`
    /// claim is false and so is the `Y` half, since the two must sum to
    /// the incoming `γ` and the prover's rounds prove the honest one.
    #[test]
    fn a_tampered_sigma_x_breaks_both_halves() {
        let t = small().tables;
        let set = honest_set(&t, Side::Preimages, 0xBAD5);
        let vals: Vec<F128> = set.claims.iter().map(|c| c.value).collect();
        let mut p = Prover::new(b"split-tamper", Plain);
        bind::bind_values(&mut p, &vals);
        let red = prove_select(&mut p, &t, &set, &[]);
        let _ = prove_split(&mut p, &t, &red);
        // `σ_X`, the split's first message: after the bound values and the
        // selector's rounds.
        let mut moved = p.log().to_vec();
        morps_core::wire::add(&mut moved, 16 * (vals.len() + 2 * t.layout.lay.nu), 0, F128::ONE);

        let mut v = Verifier::new(b"split-tamper", Native, ProofReader::new(&moved));
        let read = bind_verifier(&mut v, &vals);
        let vset = bind::read_set(&v, &set, &read);
        let redv = run_select(&mut v, &t.layout, &vset, &[]).unwrap();
        let SplitClaims { x, y } = run_split(&mut v, &t.layout, &redv).expect("the wire replays");
        let (x, y) = (x.map(|x| **x), y.map(|x| **x));
        assert_eq!(x.check(&t.inputs_dense(), t.layout.bits), Err(VerifyError::Reject { at: "split", index: 0 }), "the X half must not check");
        assert_eq!(y.check(&t), Err(VerifyError::Reject { at: "carried", index: 0 }), "the Y half must not check");
    }

    // ------------------------------------------------------- the census

    /// The census: what the split's verifier costs at the measured shape (the
    /// twelve `sum_round`s plus the landed weight's closed form), counted by
    /// running [`run_split`] in [`Counting`] and checked to be the real run.
    /// Run with `cargo test -p morps-iop region -- --nocapture`.
    #[test]
    fn verifier_multiplication_census() {
        let t = measured();
        let set = honest_set(&t, Side::Preimages, 0xCE1155);
        let vals: Vec<F128> = set.claims.iter().map(|c| c.value).collect();
        let mut p = Prover::new(b"split-census", Plain);
        bind::bind_values(&mut p, &vals);
        let red = prove_select(&mut p, &t, &set, &[]);
        let (x, _, _) = prove_split(&mut p, &t, &red);

        // The select run outside the bracket, the split inside it.
        let mut c = Verifier::new(b"split-census", Counting, ProofReader::new(p.log()));
        let read = bind::read_values(&mut c, vals.len()).expect("the claims replay");
        let cset = bind::read_set(&c, &set, &read);
        let credv = run_select(&mut c, &t.layout, &cset, &[]).unwrap();
        Counting::reset();
        let SplitClaims { x: cx, .. } = run_split(&mut c, &t.layout, &credv).unwrap();
        let counted = Counting::total();
        assert_eq!((cx.value.0, cx.scale.0), (x.value, x.scale), "the counted run is the real one");

        println!("\nsplit census, nu = {}, {} regions, {} terms: {counted} multiplications", t.layout.lay.nu, set.claims.len(), red.terms.len(),);
    }
}
