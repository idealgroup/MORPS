//! Differential test of one interior GKR layer: on real Keccak round
//! states, a plain evaluation claim on w_i = m(chi(w_{i-1}) + rc_{i-1})
//! reduces -- through the full b_H-first sumcheck with early
//! termination -- to a claim on w_{i-1} that matches direct MLE
//! evaluation of the (ghost-free) input table. Exercises every phase:
//! trit tables, table rounds, materialize, Gruen lookahead tail, the
//! odd trailing round, dense z/y rounds, terminal identity.
//!
//! No verifier here takes a weight *table*: a layer
//! is run either as the chain's output layer runs, under the masked eq
//! tensor as a selector term (`select::masked_tensor`, `run_layer`), or as an
//! interior layer runs, under `P = mᵀV` **deferred**
//! (`run_deferred_layer`, no weight at all) — whose
//! claim about the map the test then decides natively against `m̃`, the
//! check the chain's accumulation makes.

use crate::support::{OutputLayer, map_value, output_layer_claim};
use morps_core::F128;
use morps_core::channel::{Message, Prover, Verifier};
use morps_core::claim::MapVal;
use morps_core::mle::eval_bits;
use morps_core::sym::{Native, Plain, Sinks};
use morps_core::testing::rand_point_hi_first;
use morps_core::wire::ProofReader;
use morps_hash::batch::RC;
use morps_iop::keccak::layout::expand_packed_plain;
use morps_iop::keccak::layout::{self, coords_from_bound};
use morps_iop::keccak::msg::{DenseTail, Slices};
use morps_iop::keccak::prover::verify::{DeferredLayer, run_deferred_layer, run_layer};
use morps_iop::keccak::prover::{LayerClaim, prove_layer};
use morps_iop::keccak::region::select::masked_tensor;
use morps_iop::keccak::weight::{pullback, rc_offset, v_tensor};
use morps_iop::keccak::witness::{layer_bits, random_states};

/// A layer run as the chain's **output** layer runs
/// ([`output_layer_claim`] at `tau = rand_point_hi_first(seed ^ 0xabcdef)`),
/// proved by `p`; the verifier folds the weight by its terms' call
/// (`select::masked_tensor`). Returns the prover's output and its log — the
/// stream a verifier reads — and the incoming claim
/// `sigma0 = Ã(tau) + ⟨V, rc⟩`.
struct TensorLayer {
    out: DeferredLayer,
    log: Vec<u8>,
    tau_h: Vec<F128>,
    tau_s: Vec<F128>,
    sigma0: F128,
}

fn tensor_layer<S: Sinks>(nu: usize, ell: usize, layer: usize, seed: u64, p: &mut Prover<S>) -> TensorLayer {
    let OutputLayer { w_in, tau_h, tau_s, v, sigma0 } = output_layer_claim(nu, layer, seed, &rand_point_hi_first(seed ^ 0xabcdef, nu + 12));
    let out = prove_layer(&w_in, nu, ell, LayerClaim { tau_h: &tau_h, p: &v, sigma0 }, p);
    TensorLayer { out, log: p.log().to_vec(), tau_h, tau_s, sigma0 }
}

fn reduce_one_layer(nu: usize, ell: usize, layer: usize, seed: u64) {
    let n = nu + 12;
    let states = random_states(1 << nu, seed);
    let w_in = layer_bits(&states, layer - 1);
    let w_out = layer_bits(&states, layer);

    // **As the output layer runs**: a claim on A_layer under the eq
    // tensor, its terminal checked against its terms' call.
    let t = tensor_layer(nu, ell, layer, seed, &mut Prover::new(b"keccak-layer-tensor", Plain));
    let mut tv = Verifier::new(b"keccak-layer-tensor", Native, ProofReader::new(&t.log));
    let ver =
        run_layer(&mut tv, nu, &t.tau_h.assume_fixed(), &masked_tensor(&t.tau_s.assume_fixed()), t.sigma0.assume_fixed(), (0, &morps_core::sym::Arith::one()))
            .map(|o| o.read_out())
            .unwrap_or_else(|e| panic!("tensor nu={nu} ell={ell} layer={layer}: {e}"));
    assert_eq!(ver, t.out.layer);
    assert_eq!(
        ver.out_claim,
        eval_bits(&expand_packed_plain(&w_in), n, &ver.out_point),
        "tensor nu={nu} ell={ell} layer={layer}: outgoing claim != direct evaluation"
    );

    // **As an interior layer runs**: a claim on w_layer = m(A_layer)
    // under P = mᵀV, its terminal deferred.
    let tau = rand_point_hi_first(seed ^ 0xabcdef, n);
    // A point is LSB-first; the layer API takes its instance block in
    // binding order (top bit first) and the weights its state half.
    let c = layout::split(&tau, nu);
    let tau_h_bound = coords_from_bound(c.instance);
    let (tau_h, tau_s) = (&tau_h_bound[..], c.state);
    let gamma = eval_bits(&expand_packed_plain(&w_out), n, &tau);

    // Weight side, the prover's: V, P = m^T V, kappa.
    let v = v_tensor(tau_s);
    let p = pullback(&v);
    let kap = rc_offset(&pullback(&v), RC[layer - 1]);
    let sigma0 = gamma + kap;

    let mut tp = Prover::new(b"keccak-layer-test", Plain);
    let (out, rec) = morps_core::testing::tamper::record(|| prove_layer(&w_in, nu, ell, LayerClaim { tau_h, p: &p, sigma0 }, &mut tp));

    // Verify: identical transcript; the terminal comes back as a claim.
    let log = tp.log().to_vec();
    let mut tv = Verifier::new(b"keccak-layer-test", Native, ProofReader::new(&log));
    let run = run_deferred_layer(&mut tv, nu, &tau_h.assume_fixed(), sigma0.assume_fixed())
        .map(|o| o.read_out())
        .unwrap_or_else(|e| panic!("nu={nu} ell={ell} layer={layer}: {e}"));
    assert_eq!(run, out, "nu={nu} ell={ell} layer={layer}: the verifier's layer is the prover's");
    let ver = &run.layer;
    assert!(deferred_holds(&run, tau_s, nu), "nu={nu} ell={ell} layer={layer}: the deferred claim about m is false");
    // Not vacuous: a tampered slice replays — nothing is checked in
    // place — and lands on a claim about `m` that is false.
    let slices = rec.locator().locate(Slices::TAG, 0).expect("the slices");
    let tb_bytes = crate::support::moved_at(&log, slices, 2);
    let mut tb = Verifier::new(b"keccak-layer-test", Native, ProofReader::new(&tb_bytes));
    let vb = run_deferred_layer(&mut tb, nu, &tau_h.assume_fixed(), sigma0.assume_fixed()).map(|o| o.read_out()).expect("a deferred layer replays");
    assert!(!deferred_holds(&vb, tau_s, nu), "a tampered slice left the claim about m true");

    // The reduced claim must be the input layer's actual evaluation.
    let direct = eval_bits(&expand_packed_plain(&w_in), n, &ver.out_point);
    assert_eq!(ver.out_claim, direct, "nu={nu} ell={ell} layer={layer}: outgoing claim != direct evaluation");
}

/// **A deferred layer's claim about `m`, decided natively**: the running
/// claim at the terminal is `Σ_c bracket_c · m̃(p, (z, c, y))` — `p` the
/// incoming state point, `(z, y)` the landing's, `c` the five real `x`
/// lanes — which is the identity the chain's accumulation checks for
/// every interior layer at once (`chain::interior_claim`). Here it is
/// checked one layer at a time against the map itself.
fn deferred_holds(run: &DeferredLayer, row: &[F128], nu: usize) -> bool {
    let (value, bracket) = (run.value, &run.bracket);
    let state = layout::split(&run.layer.out_point, nu).state;
    let mut sum = F128::ZERO;
    for (c, b) in bracket.iter().enumerate().take(5) {
        let mut col = state.to_vec();
        for k in 0..3 {
            col[6 + k] = if (c >> k) & 1 == 1 { F128::ONE } else { F128::ZERO };
        }
        sum += *b * map_value(row, &col);
    }
    sum == value
}

#[test]
fn layer_reduction_small() {
    // nu=4: even tail length (4-2=2, one lookahead pass); nu=5, ell=2:
    // odd tail (3 = pass + trailing round); nu=3, ell=3: no tail at all.
    reduce_one_layer(4, 2, 1, 1001);
    reduce_one_layer(5, 2, 12, 2002);
    reduce_one_layer(3, 3, 24 - 1, 3003);
}

#[test]
fn layer_reduction_deeper_trit() {
    // ell = 4 with a 2-round tail, mid-chain layer.
    reduce_one_layer(6, 4, 7, 4004);
}

/// The checks the eq-stripped claim rests on are load-bearing.
///
/// Under this convention the verifier touches `tau_H` in exactly ONE
/// place -- the per-round recovery `q0 = sigma + tau_k (q1 + q2)` -- and
/// the terminal identity carries no `eq_nu(tau_H, r_H)` prefix to fall
/// back on. So a wrong instance point, or any tampered message, must be
/// caught by the terminal identity alone.
#[test]
fn terminal_identity_rejects_tampering() {
    let (nu, ell, layer, seed) = (5, 2, 12, 777);
    let t = tensor_layer(nu, ell, layer, seed, &mut Prover::new(b"keccak-layer-tensor", Plain));
    let (tau_h, sigma0) = (&t.tau_h[..], t.sigma0);

    let honest = |bytes: &[u8], th: &[F128], s0: F128| {
        let mut tv = Verifier::new(b"keccak-layer-tensor", Native, ProofReader::new(bytes));
        run_layer(&mut tv, nu, &th.assume_fixed(), &masked_tensor(&t.tau_s.assume_fixed()), s0.assume_fixed(), (0, &morps_core::sym::Arith::one()))
            .map(|o| o.read_out())
            .is_ok()
    };
    let log = &t.log[..];
    assert!(honest(log, tau_h, sigma0), "honest proof must verify");

    // Wrong instance point: the only place tau_H binds is the recovery.
    for k in 0..nu {
        let mut bad = tau_h.to_vec();
        bad[k] += F128::ONE;
        assert!(!honest(log, &bad, sigma0), "tau_H[{k}] not bound");
    }
    // Wrong incoming claim.
    assert!(!honest(log, tau_h, sigma0 + F128::ONE), "sigma0 not bound");
    // Tampered instance-round wire, dense-round wire, and slice, at the
    // offsets the recorded prover sent them at (`docs/proof-format.md`
    // §5.5): the instance rounds' pairs, then the dense rounds' triples,
    // then the five slices.
    use crate::support::{cut, spliced};
    use morps_core::testing::tamper::{Cells, Plan, lie_sweep, record, sweep};
    let run = || tensor_layer(nu, ell, layer, seed, &mut Prover::new(b"keccak-layer-tensor", Plain)).log;
    let (wire, rec) = record(run);
    assert_eq!(wire, t.log);
    let loc = rec.locator();
    let (dense, slices) = (loc.locate(DenseTail::TAG, 0).expect("a dense round"), loc.locate(Slices::TAG, 0).expect("the slices"));
    // Every element moved, the stream cut and extended at its end, and a
    // prover lying at every message (`morps_core::testing::tamper`); the
    // verdict is the terminal identity and the outgoing claim on `w_in`,
    // discharged here directly.
    let n = nu + 12;
    let w_in = expand_packed_plain(&layer_bits(&random_states(1 << nu, seed), layer - 1));
    let verify = |b: &[u8]| {
        let mut tv = Verifier::new(b"keccak-layer-tensor", Native, ProofReader::new(b));
        let out =
            run_layer(&mut tv, nu, &tau_h.assume_fixed(), &masked_tensor(&t.tau_s.assume_fixed()), sigma0.assume_fixed(), (0, &morps_core::sym::Arith::one()))
                .map(|o| o.read_out())?;
        tv.finish()?;
        if out.out_claim != eval_bits(&w_in, n, &out.out_point) {
            return Err(morps_core::VerifyError::Setup("the outgoing claim".into()));
        }
        Ok(())
    };
    sweep("χ layer wire", log, &Cells::sent(&rec, 0), Plan::Full, verify).assert_sound();
    lie_sweep("χ layer lies", Plan::Full, &[], run, |b: &Vec<u8>| verify(b)).assert_sound();

    // The message counts are the channel's phase cursor and `finalize`'s
    // to check, in both directions: a round short and a round over.
    assert!(!honest(&cut(log, dense - 32, 2), tau_h, sigma0), "short instance rounds accepted");
    assert!(!honest(&cut(log, slices - 48, 3), tau_h, sigma0), "short dense rounds accepted");
    assert!(!honest(&spliced(log, dense, &[F128::ONE; 2]), tau_h, sigma0), "trailing instance round accepted");
    assert!(!honest(&spliced(log, slices, &[F128::ONE; 3]), tau_h, sigma0), "trailing dense round accepted");
}
