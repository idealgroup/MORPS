//! Full-chain differential test: on real Keccak-f[1600] executions, a
//! claim on y_out at a random point walks down all 25 sumchecks
//! (output + 23 interior + witness) and the final claim matches the
//! direct MLE evaluation of the committed input states.
use crate::support::map_value;
use crate::support::{native_point_chain, prove_point_chain};
use morps_core::channel::{Message, Prover, Verifier};
use morps_core::claim::MapVal;
use morps_core::mle::eval_bits;
use morps_core::sym::{Native, Plain};
use morps_core::testing::rand_point_hi_first;
use morps_core::{F128, VerifyError};
use morps_iop::keccak::chain::{Landing, Stored, WeightedRun, build_tables};
use morps_iop::keccak::layout::{self, coords_from_bound, expand_packed_plain};
use morps_iop::keccak::msg::{WitDenseTail, WitnessLeaf};
use morps_iop::keccak::region::select::masked_tensor;
use morps_iop::keccak::witness::random_states;
use morps_sumcheck::fold::FoldScalar;

fn run_chain(nu: usize, ell: usize, seed: u64) {
    let n = nu + 12;
    let states = random_states(1 << nu, seed);
    let tables = build_tables(&states);

    let tau = rand_point_hi_first(seed ^ 0xfeed, n);
    let gamma = eval_bits(&tables.yout, n, &tau);

    let mut tp = Prover::new(b"keccak-chain-test", Plain);
    let out = prove_point_chain(&mut Stored(&tables), nu, ell, &tau, gamma, &mut tp);

    let mut tv = Verifier::new(b"keccak-chain-test", Native, morps_core::wire::ProofReader::new(tp.log()));
    let WeightedRun { landing: Landing { point: vpoint, leaf: vclaim }, .. } =
        native_point_chain(&mut tv, nu, &tau, gamma).unwrap_or_else(|e| panic!("nu={nu} ell={ell}: {e}"));
    assert_eq!(vpoint, out.wit_point);
    assert_eq!(vclaim, out.wit_claim);

    let direct = eval_bits(&expand_packed_plain(&tables.xwit), n, &vpoint);
    assert_eq!(vclaim, direct, "nu={nu} ell={ell}: witness claim != direct evaluation of x_wit");
}

#[test]
fn chain_small() {
    run_chain(3, 2, 11);
    run_chain(4, 3, 22);
}

/// Localize: walk the chain manually, asserting each outgoing claim
/// against direct evaluation of the next table.
///
/// The χ tables hold their instances bit-reversed
/// (`layout::chi_position`), so a χ layer's outgoing claim is about the
/// table as stored, at a point in its positions' coordinates — and so the
/// natural table at that point with its instance block reversed. The
/// claim point's instance block enters as the output layer's binding
/// order, and the last χ out-point's as the witness layer's.
#[test]
fn chain_step_localizer() {
    use morps_hash::batch::RC;
    use morps_iop::keccak::chain::{D, MappedLanding, build_tables};
    use morps_iop::keccak::prover::{LayerClaim, WitnessClaims, prove_layer, prove_witness_layer_restated};
    use morps_iop::keccak::weight::{pullback, rc_offset, v_tensor, v_tensor_masked};
    let (nu, ell, seed) = (3usize, 2usize, 11u64);
    let n = nu + 12;
    let states = random_states(1 << nu, seed);
    let tables = build_tables(&states);
    let tau = rand_point_hi_first(seed ^ 0xfeed, n);
    let gamma = eval_bits(&tables.yout, n, &tau);
    let c = layout::split(&tau, nu);
    let mut tp = Prover::new(b"localizer", Plain);
    let v = v_tensor_masked(c.state);
    let kap = rc_offset(&v, RC[D - 1]);
    let mut prev = prove_layer(&tables.w[D - 1], nu, ell, LayerClaim { tau_h: c.instance, p: &v, sigma0: gamma + kap }, &mut tp).layer;
    let direct = eval_bits(&expand_packed_plain(&tables.w[D - 1]), n, &prev.out_point);
    assert_eq!(prev.out_claim, direct, "output layer -> w_23 claim wrong");
    let natural = morps_iop::keccak::witness::layer_bits(&states, D - 1);
    let out = layout::split(&prev.out_point, nu);
    let logical = layout::point(&coords_from_bound(out.instance), out.y, out.x, out.z);
    assert_eq!(prev.out_claim, eval_bits(&expand_packed_plain(&natural), n, &logical), "w_23 in instance order at the reversed point");
    for j in (1..D).rev() {
        let c = layout::split(&prev.out_point, nu);
        let h = coords_from_bound(c.instance);
        let v = v_tensor(c.state);
        let p = pullback(&v);
        let kap = rc_offset(&pullback(&v), RC[j - 1]);
        let sigma0 = prev.out_claim + kap;
        prev = prove_layer(&tables.w[j - 1], nu, ell, LayerClaim { tau_h: &h, p: &p, sigma0 }, &mut tp).layer;
        let direct = eval_bits(&expand_packed_plain(&tables.w[j - 1]), n, &prev.out_point);
        assert_eq!(prev.out_claim, direct, "interior j={j} -> w_{} claim wrong", j - 1);
    }
    let c = layout::split(&prev.out_point, nu);
    let v = v_tensor(c.state);
    let p0 = pullback(&v);
    let none = WitnessClaims::none();
    let MappedLanding { landing: Landing { point: wpoint, leaf: wclaim }, tail: wtail } =
        prove_witness_layer_restated(&tables.xwit, nu, LayerClaim { tau_h: c.instance, p: &p0, sigma0: prev.out_claim }, &none, &mut [], &mut tp);
    let direct = eval_bits(&expand_packed_plain(&tables.xwit), n, &wpoint);
    assert_eq!(wclaim, direct, "witness layer -> x_wit claim wrong");
    // The one witness tail's instance rounds are not eq-stripped on the
    // wire, so its scale carries `eq(τ_H, r_H)` beside the leaf — `τ_H`
    // the χ out-point's instance block reversed into instance order.
    let eq_h = coords_from_bound(c.instance).iter().zip(layout::split(&wpoint, nu).instance).fold(F128::ONE, |a, (&x, &y)| a * (F128::ONE + x + y));
    assert_eq!(wtail.scale, eq_h * wclaim, "witness layer -> the deferred claim's scale is eq(τ_H, r_H)·leaf");
    assert_eq!(wtail.value, wtail.scale * map_value(c.state, &wpoint[..12]), "witness layer -> the deferred claim about m is false");
}

/// **The accumulation is part of the verdict, not a side channel.**
///
/// The 23 interior layers run `Weight::Deferred`: not one of them
/// checks its own weight against the round map, so the layer walk on
/// its own decides nothing about *which* linear map produced the
/// proof. The claims they hand back, discharged by the fold, are what
/// decides it: a moved fold round is refused.
#[test]
fn chain_accumulation_is_checked() {
    let (nu, ell, seed) = (3usize, 2usize, 11u64);
    let n = nu + 12;
    let states = random_states(1 << nu, seed);
    let tables = build_tables(&states);
    let tau = rand_point_hi_first(seed ^ 0xfeed, n);
    let gamma = eval_bits(&tables.yout, n, &tau);

    let mut tp = Prover::new(b"keccak-chain-test", Plain);
    let (_, sent) = morps_core::testing::tamper::record(|| prove_point_chain(&mut Stored(&tables), nu, ell, &tau, gamma, &mut tp));

    // Sanity: the untampered proof verifies through this entry.
    let mut tv = Verifier::new(b"keccak-chain-test", Native, morps_core::wire::ProofReader::new(tp.log()));
    let _ = native_point_chain(&mut tv, nu, &tau, gamma).expect("the honest proof verifies");

    let reject = |what: &str, bad: &[u8]| {
        let mut tv = Verifier::new(b"keccak-chain-test", Native, morps_core::wire::ProofReader::new(bad));
        let r = native_point_chain(&mut tv, nu, &tau, gamma);
        assert!(matches!(r, Err(VerifyError::Reject { at: "accumulation", .. })), "the chain's verifier accepted a corrupted {what}: {r:?}");
    };

    // The value of m~ at the landing point — what the whole accumulation
    // exists to certify — is not on the wire: it is the map's leaf,
    // which this native verifier evaluates.
    // A round message of the fold's own sumcheck: with no rider, the
    // chain's only scalars are the fold's.
    let first = sent.locator().locate(FoldScalar::TAG, 0).expect("the fold's first scalar");
    reject("fold round scalar", &crate::support::moved_at(tp.log(), first, 0));

    // Every (segment, kind) of the chain — the χ layers' setup, tail and
    // dense rounds and slices, the witness layer's, the fold's — moved on
    // the wire and lied about by a prover, sampled
    // (`morps_core::testing::tamper`).
    use morps_core::testing::tamper::{Cells, Plan, lie_sweep, record, sweep};
    let run = || {
        let mut tp = Prover::new(b"keccak-chain-test", Plain);
        let _ = prove_point_chain(&mut Stored(&tables), nu, ell, &tau, gamma, &mut tp);
        tp.log().to_vec()
    };
    // The verdict is the walk's and the deferred claim's: the witness
    // claim the chain hands the commitment, discharged here directly.
    let x = expand_packed_plain(&tables.xwit);
    let verify = |b: &[u8]| {
        let mut tv = Verifier::new(b"keccak-chain-test", Native, morps_core::wire::ProofReader::new(b));
        let WeightedRun { landing: Landing { point, leaf: claim }, .. } = native_point_chain(&mut tv, nu, &tau, gamma)?;
        tv.finish()?;
        if claim != eval_bits(&x, n, &point) {
            return Err(morps_core::VerifyError::Setup("the deferred witness claim".into()));
        }
        Ok(())
    };
    let (log, rec) = record(run);
    sweep("keccak chain wire", &log, &Cells::sent(&rec, 0), Plan::Sample { random: 8, seed: 0xC4A1 }, verify).assert_sound();
    lie_sweep("keccak chain lies", Plan::Sample { random: 3, seed: 0xC4A2 }, &[], run, |b: &Vec<u8>| verify(b)).assert_sound();
}

/// **Claims on `x_wit` restated into the witness layer, and a claim
/// riding it** (`docs/matrix-folding.md` §13.10): evaluations at points
/// of their own ride the layer's rounds and land with the chain's
/// terminal claim on its one leaf, which is still `x̃_wit` at the landing
/// point. A committed claim's stream on a table of the layer's size,
/// built in the layer's binding order, rides the same rounds and lands on
/// the table's value at the landing point. A false restated value is
/// refused, and so is every sampled tamper of both sweeps, the rider's
/// scalars among them.
#[test]
fn restated_claims_ride_the_witness_layer() {
    use morps_core::claim::MatClaim;
    use morps_core::claim::coords_in_host_order;
    use morps_core::mle::eval_mle;
    use morps_iop::keccak::chain::{ChainClaim, Riding, RidingIn, prove_chain_with, run_chain_weighted_restated};
    use morps_iop::keccak::prover::WitnessClaims;
    use morps_iop::keccak::prover::witness_round_order;
    use morps_iop::keccak::weight::v_tensor_masked;
    use morps_sumcheck::fold::{Rider, RiderIn, in_host_order};

    for (nu, ell, seed) in [(3usize, 2usize, 41u64), (4, 4, 42), (4, 1, 43)] {
        let n = nu + 12;
        let states = random_states(1 << nu, seed);
        let tables = build_tables(&states);
        let tau = rand_point_hi_first(seed ^ 0xfeed, n);
        let gamma = eval_bits(&tables.yout, n, &tau);
        let c = layout::split(&tau, nu);
        let v = v_tensor_masked(c.state);
        let x = expand_packed_plain(&tables.xwit);
        let points: Vec<Vec<F128>> = (0..3).map(|k| rand_point_hi_first(seed ^ (0x100 + k), n)).collect();
        let values: Vec<F128> = points.iter().map(|pt| eval_bits(&x, n, pt)).collect();
        let claims = WitnessClaims { points, values };
        // A rider: a table over x_wit's index and a point, in the layer's
        // binding order.
        let order = witness_round_order(nu);
        let (t, beta) = (rand_point_hi_first(seed ^ 0x77, 1 << n), rand_point_hi_first(seed ^ 0x78, n));
        let (th, bh) = (in_host_order(&t, &order), coords_in_host_order(&beta, &order));
        let sigma = eval_mle(&t, &beta);
        assert_eq!(eval_mle(&th, &bh), sigma, "a host order changes the table's value");
        let mut riders = vec![Rider::new(th.clone(), bh.clone(), sigma)];
        // A parent's claim on the Keccak map, riding the accumulation as a
        // committed stream (§13.12): true, so the terminal it lands on is
        // the map at the landing point.
        let mrow = rand_point_hi_first(seed ^ 0xa1, 12);
        let mcol = rand_point_hi_first(seed ^ 0xa2, 12);
        let mval = morps_field::dot(&morps_field::eq_table(&mrow), &morps_iop::keccak::map::apply(&morps_field::eq_table(&mcol)));
        let m_out = [MatClaim::tensor(morps_core::claim::MatPoint::new(&mrow, &mcol), mval)];
        let m_in = [MatClaim::tensor(morps_core::claim::MatPoint::new(&mrow, &mcol), mval)];

        let mut tp = Prover::new(b"restated-witness", Plain);
        let (out, sent) = morps_core::testing::tamper::record(|| {
            prove_chain_with(
                &mut morps_iop::keccak::chain::Stored(&tables),
                &claims,
                &mut Riding { riders: &mut riders, folded: &m_out },
                nu,
                ell,
                ChainClaim { tau_h: c.instance, v: &v, gamma, live: &morps_iop::keccak::live::Live::ones(1, nu) },
                &mut tp,
            )
        });
        let log = tp.log().to_vec();
        // The witness layer's messages: its rounds, each with its rider's
        // scalar after it, up to its leaf.
        let loc = sent.locator();
        let leaf = loc.locate(WitnessLeaf::TAG, 0).expect("the witness layer's leaf");
        let from = loc.locate(WitDenseTail::TAG, 0).expect("the witness layer's first round");
        let witness: Vec<u8> = loc.reads().iter().filter(|r| (from..leaf).contains(&r.at)).map(|r| r.tag).collect();
        assert_eq!(witness.iter().filter(|&&t| t == WitDenseTail::TAG).count(), n, "every round dense");
        assert_eq!(witness.iter().filter(|&&t| t == FoldScalar::TAG).count(), n, "one rider scalar per round");
        // The point claim, the restated claims, the rider and the map claims
        // are handed in: nothing in the fragment fixes them.
        let rin = [RiderIn { betas: bh.clone(), sigma }].assume_fixed();
        let (inst_f, state_f, gamma_f) = (c.instance.assume_fixed(), c.state.assume_fixed(), gamma.assume_fixed());
        let check = |stream: &[u8], claims: &WitnessClaims, m: &[MatClaim<F128>]| {
            let mut tv = Verifier::new(b"restated-witness", Native, morps_core::wire::ProofReader::new(stream));
            let (claims, m) = (claims.assume_fixed(), m.assume_fixed());
            run_chain_weighted_restated(
                &mut tv,
                nu,
                &inst_f,
                &masked_tensor(&state_f),
                gamma_f,
                &claims,
                RidingIn { riders: &rin, folded: &m, live: &morps_iop::keccak::live::Live::ones(1, nu) },
            )
            .map(|run| (crate::support::read_run(&run.out), run.riders.read_out()))
        };
        let (WeightedRun { landing: Landing { point, leaf: claim }, m_fold }, vals) =
            check(&log, &claims, &m_in).unwrap_or_else(|e| panic!("nu {nu} ell {ell}: {e}"));
        // The accumulation's terminal covers the parent's claim and the
        // chain's own: it is the map at the landing point, which nobody
        // recomputed inside the run.
        let want = morps_field::dot(&morps_field::eq_table(&m_fold.rho_rows), &morps_iop::keccak::map::apply(&morps_field::eq_table(&m_fold.rho_cols)));
        assert_eq!(m_fold.terminals[0], want, "the accumulated map claim is not the map at the landing point");
        assert_eq!((&point, claim), (&out.wit_point, out.wit_claim));
        assert_eq!(claim, eval_bits(&x, n, &point), "the leaf is not x_wit at the landing point");
        assert_eq!(vals, vec![riders[0].value()], "the rider's value, both sides");
        assert_eq!(vals[0], eval_mle(&t, &point), "the rider did not land on its table at the landing point");

        let mut lying = claims.clone();
        lying.values[1] += F128::ONE;
        assert_eq!(check(&log, &lying, &m_in).err(), Some(VerifyError::Reject { at: "accumulation", index: 1 }), "a false restated claim verified");
        let mut lying = m_in.clone();
        lying[0].value += F128::ONE;
        assert_eq!(check(&log, &claims, &lying).err(), Some(VerifyError::Reject { at: "accumulation", index: 0 }), "a false claim on the map verified");

        // Every (segment, kind) moved and lied about, sampled
        // (`morps_core::testing::tamper`): the witness layer's rounds and
        // its rider's scalars among them.
        use morps_core::testing::tamper::{Cells, Plan, lie_sweep, record, sweep};
        let run = || {
            let mut riders = vec![Rider::new(th.clone(), bh.clone(), sigma)];
            let mut tp = Prover::new(b"restated-witness", Plain);
            let _ = prove_chain_with(
                &mut morps_iop::keccak::chain::Stored(&tables),
                &claims,
                &mut Riding { riders: &mut riders, folded: &m_out },
                nu,
                ell,
                ChainClaim { tau_h: c.instance, v: &v, gamma, live: &morps_iop::keccak::live::Live::ones(1, nu) },
                &mut tp,
            );
            tp.log().to_vec()
        };
        // The verdict is the walk's and its deferred claims': the witness
        // claim (the commitment's) and the rider's landing (its owner's),
        // discharged here directly.
        let verify = |b: &[u8]| {
            let mut tv = Verifier::new(b"restated-witness", Native, morps_core::wire::ProofReader::new(b));
            let (claims, m_in) = (claims.assume_fixed(), m_in.assume_fixed());
            let run = run_chain_weighted_restated(
                &mut tv,
                nu,
                &inst_f,
                &masked_tensor(&state_f),
                gamma_f,
                &claims,
                RidingIn { riders: &rin, folded: &m_in, live: &morps_iop::keccak::live::Live::ones(1, nu) },
            )?;
            let (Landing { point, leaf: claim }, vals) = (crate::support::read_run(&run.out).landing, run.riders.read_out());
            tv.finish()?;
            if claim != eval_bits(&x, n, &point) || vals[0] != eval_mle(&t, &point) {
                return Err(morps_core::VerifyError::Setup("a deferred claim".into()));
            }
            Ok(())
        };
        let (log, rec) = record(run);
        assert!(rec.sent.iter().any(|s| s.tag == morps_sumcheck::fold::FoldScalar::KIND as u8), "the rider's scalars ride the witness layer");
        let at = format!("ν {nu}, ℓ {ell}");
        sweep(&format!("restated chain wire, {at}"), &log, &Cells::sent(&rec, 0), Plan::Sample { random: 2, seed: seed ^ 0x5EE }, verify).assert_sound();
        lie_sweep(&format!("restated chain lies, {at}"), Plan::Sample { random: 0, seed: seed ^ 0x11E }, &[], run, |b: &Vec<u8>| verify(b)).assert_sound();
    }
}
