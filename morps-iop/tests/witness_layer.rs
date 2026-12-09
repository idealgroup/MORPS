//! The witness layer alone: its tamper sweeps.
//!
//! The witness tail runs `nu + 12` dense rounds and one leaf, and hands
//! two claims on: the leaf (the value the PCS opens the witness against at
//! the landing point) and a deferred claim about `m`
//! (`docs/keccak-gkr.tex` §6.4).

use crate::support::map_value;
use morps_core::F128;
use morps_core::channel::{Prover, Verifier};
use morps_core::mle::eval_bits;
use morps_core::testing::rand_point_hi_first;
use morps_iop::keccak::chain::{Landing, MappedLanding, build_tables, run_witness_restated};
use morps_iop::keccak::layout::expand_packed_plain;
use morps_iop::keccak::layout::{self, coords_from_bound};
use morps_iop::keccak::prover::{LayerClaim, WitnessClaims, prove_witness_layer_restated};
use morps_iop::keccak::weight::{pullback, v_tensor};
use morps_iop::keccak::witness::random_states;

/// Setup shared by both tails: the real witness table, and the claim the
/// chain would hand down to it.
///
/// The incoming claim is on `w_0 = m * x_wit`, not on `x_wit` -- the
/// witness layer is where the initial linear layer is paid, by one more
/// pullback rather than an extra GKR layer. So sigma0 evaluates `w[0]`
/// while the prover is handed `xwit`.
fn setup(nu: usize, seed: u64) -> (Vec<u64>, Vec<F128>, Vec<F128>, F128) {
    let n = nu + 12;
    let states = random_states(1 << nu, seed);
    let tables = build_tables(&states);
    let tau = rand_point_hi_first(seed ^ 0x5eed, n);
    // A point is LSB-first; the layer API takes its instance block in
    // binding order (top bit first) and the weights its state half.
    let c = layout::split(&tau, nu);
    let tau_h_bound = coords_from_bound(c.instance);
    let (tau_h, tau_s) = (&tau_h_bound[..], c.state);
    let v = v_tensor(tau_s);
    let p = pullback(&v);
    // `w_0` in instance order: the χ tables hold theirs bit-reversed
    // (`layout::chi_position`), and the claim here is on the natural one.
    let sigma0 = eval_bits(&expand_packed_plain(&morps_iop::keccak::witness::layer_bits(&states, 0)), n, &tau);
    (tables.xwit, tau_h.to_vec(), p, sigma0)
}

/// **Both tamper sweeps over the witness layer alone**, at `Native`
/// (`morps_core::testing::tamper`): every element moved, the stream cut
/// and extended, and a prover lying at every message. The verdict is the
/// walk and the two claims it hands on, checked here: the leaf against
/// `x_wit` at the landing, and the deferred claim about `m`.
#[test]
fn the_witness_layer_sweeps() {
    use morps_core::claim::MapVal;
    use morps_core::sym::{Native, Plain, assume_fixed};
    use morps_core::testing::tamper::{Cells, Plan, lie_sweep, record, sweep};
    let (nu, seed) = (4usize, 31337);
    let (xwit, tau_h, p, sigma0) = setup(nu, seed);
    let tau_s = &rand_point_hi_first(seed ^ 0x5eed, nu + 12)[..12];
    let x = expand_packed_plain(&xwit);
    let run = || {
        let mut tp = Prover::new(b"witness-sweep", Plain);
        let claim = LayerClaim { tau_h: &tau_h, p: &p, sigma0 };
        let _ = prove_witness_layer_restated(&xwit, nu, claim, &WitnessClaims::none(), &mut [], &mut tp);
        tp.log().to_vec()
    };
    let verify = |b: &[u8]| {
        let mut tv = Verifier::new(b"witness-sweep", Native, morps_core::wire::ProofReader::new(b));
        let none = WitnessClaims::none();
        let MappedLanding { landing: Landing { point, leaf }, tail } =
            run_witness_restated(&mut tv, nu, &tau_h.assume_fixed(), assume_fixed(sigma0), &none, &[], &[])?.out;
        tv.finish()?;
        let point = point.read_out();
        if *leaf != eval_bits(&x, nu + 12, &point) || *tail.value != *tail.scale * map_value(tau_s, &point[..12]) {
            return Err(morps_core::VerifyError::Setup("a handed-on claim".into()));
        }
        Ok(())
    };
    let (log, rec) = record(run);
    sweep("witness layer wire", &log, &Cells::sent(&rec, 0), Plan::Full, verify).assert_sound();
    lie_sweep("witness layer lies", Plan::Full, &[], run, |b: &Vec<u8>| verify(b)).assert_sound();
}
