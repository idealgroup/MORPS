//! Determinism of the trace domain — the completeness check for the leaf
//! census (`docs/verifier-artifact.md` §7). Every proof-dependent quantity
//! reaches a tape only as an indexed node (`Msg`, `Challenge`, `Input`,
//! `Leaf`), so tapes differ only if arithmetic escaped the
//! `Source`/`Domain` interface as transcript-dependent constants.
//!
//! Two strengths: a standalone layer takes its instance point and weight
//! table as caller-lifted constants, so its tape is per statement (equal
//! across witnesses); the full chain runs its wiring through leaves and
//! takes `tau`, `gamma` as named inputs, so its tape is per shape (equal
//! across public parameters).

use crate::support::{consts, output_layer_claim, seeded_chain_tape};
use morps_core::F128;
use morps_core::artifact;
use morps_core::channel::{Prover, Verifier};
use morps_core::claim::MapVal;
use morps_core::sym::{Native, Plain};
use morps_core::testing::{Xorshift, rand_point_hi_first};
use morps_core::trace::{Tape, Trace};
use morps_iop::keccak::msg::LAYER;
use morps_iop::keccak::prover::verify::run_layer;
use morps_iop::keccak::prover::{LayerClaim, prove_layer};
use morps_iop::keccak::region::select::masked_tensor;
use morps_iop::lookup_encode::steering;

/// Prove one layer on a seeded witness, then replay the proof in the
/// trace domain. The layer runs as the chain's output layer does: a
/// claim on the round state `A_layer` under the masked eq tensor of its
/// state half as a selector term ([`masked_tensor`]), its fold one call
/// (no verifier takes a weight table). The incoming claim is
/// witness-dependent, so it enters through `Trace::input`; the instance
/// point and the tensor's coordinates are caller-lifted constants at this
/// standalone scope. Cross-checks the concolic values against a `Native`
/// run before handing the tape back.
fn trace_one_layer(nu: usize, ell: usize, layer: usize, seed: u64, tau: &[F128]) -> Tape {
    let o = output_layer_claim(nu, layer, seed, tau);
    let (w_in, tau_h, tau_s, v, sigma0) = (&o.w_in, &o.tau_h[..], &o.tau_s[..], &o.v, o.sigma0);

    let mut tp = Prover::new(b"keccak-trace-test", Plain);
    let _ = prove_layer(w_in, nu, ell, LayerClaim { tau_h, p: v, sigma0 }, &mut tp);

    let mut tn = Verifier::new(b"keccak-trace-test", Native, morps_core::wire::ProofReader::new(tp.log()));
    let nat = run_layer(&mut tn, nu, &tau_h.assume_fixed(), &masked_tensor(&tau_s.assume_fixed()), sigma0.assume_fixed(), (0, &morps_core::sym::Arith::one()))
        .unwrap_or_else(|e| panic!("native nu={nu} seed={seed}: {e}"));

    let mut tt = Verifier::new(b"keccak-trace-test", Trace::new(), morps_core::wire::ProofReader::new(tp.log()));
    let sigma0v = morps_core::sym::assume_fixed(tt.domain_mut().input(sigma0));
    let tr = run_layer(&mut tt, nu, &consts(tau_h), &masked_tensor(&consts(tau_s)), sigma0v, (0, &morps_core::sym::Arith::one()))
        .unwrap_or_else(|e| panic!("trace nu={nu} seed={seed}: {e}"));

    // Concolic cross-check: the values riding the trace are exactly the
    // Native verifier's.
    let tr_point: Vec<F128> = tr.out_point.iter().map(|v| v.value()).collect();
    assert_eq!(tr_point, nat.out_point, "traced point drifted");
    assert_eq!(tr.out_claim.value(), nat.out_claim, "traced claim drifted");

    tt.into_domain().take_tape()
}

#[test]
fn same_shape_different_witnesses_trace_identically() {
    let (nu, ell, layer) = (4, 2, 1);
    let tau = rand_point_hi_first(999, nu + 12);
    let t1 = trace_one_layer(nu, ell, layer, 111, &tau);
    let t2 = trace_one_layer(nu, ell, layer, 222, &tau);
    assert_eq!(t1, t2, "a public precomputation escaped Source::leaf");

    // The tape's shape facts, pinned: one terminal identity, no call, and
    // counters matching the Shape table. The weight's fold is the terms'
    // formula, the tape's nodes
    // (`morps_iop::keccak::region::select::Landed::output_call`), and the
    // outgoing lane weights a closed form
    // (`morps_iop::keccak::weight::lanes_at`).
    assert_eq!(t1.checks.len(), 1);
    assert!(t1.calls.is_empty(), "a standalone layer's output fold is its nodes");
    assert_eq!(t1.msgs as usize, LAYER.elements(nu));
    // Three outgoing-claim challenges, the `x` point's coordinates.
    assert_eq!(t1.challenges as usize, nu + 9 + 3);
    assert_eq!(t1.inputs, 1, "sigma0 is the one external input");
}

/// The equality above is not vacuous: constants do participate. At
/// standalone-layer scope the instance point is lifted as `Const`
/// nodes, so tapes at different public parameters differ — which is
/// exactly how an *escaped* precomputation (transcript values
/// re-entering as constants) would be caught by the test above.
#[test]
fn different_public_parameters_trace_differently() {
    let (nu, ell, layer) = (4, 2, 1);
    let ta = rand_point_hi_first(999, nu + 12);
    let tb = rand_point_hi_first(777, nu + 12);
    let t1 = trace_one_layer(nu, ell, layer, 111, &ta);
    let t2 = trace_one_layer(nu, ell, layer, 111, &tb);
    assert_ne!(t1, t2, "a lifted tau reaches a standalone tape as Const nodes");
}

#[test]
fn a_different_shape_traces_differently() {
    let tau4 = rand_point_hi_first(999, 4 + 12);
    let tau5 = rand_point_hi_first(999, 5 + 12);
    let t4 = trace_one_layer(4, 2, 1, 111, &tau4);
    let t5 = trace_one_layer(5, 2, 1, 111, &tau5);
    assert_ne!(t4, t5, "nu is part of the shape; the tapes must differ");
}

/// Trace the full 25-sub-protocol chain, with `tau` and `gamma` as
/// named inputs and every piece of inter-layer wiring a leaf.
fn trace_chain(nu: usize, ell: usize, seed: u64, tau: &[F128]) -> Tape {
    seeded_chain_tape(b"keccak-trace-chain", nu, ell, seed, tau)
}

/// The flagship: the chain tape is per-SHAPE. Different witnesses AND
/// different public parameters — everything that varies enters as
/// `Input`, `Msg`, `Challenge` or `Leaf` nodes, so the tapes are equal.
/// This is the property that lets one artifact serve every statement of
/// its shape (`docs/verifier-artifact.md` §4).
#[test]
fn chain_tapes_are_per_shape() {
    let (nu, ell) = (3, 3);
    let t1 = trace_chain(nu, ell, 101, &rand_point_hi_first(1234, nu + 12));
    let t2 = trace_chain(nu, ell, 202, &rand_point_hi_first(5678, nu + 12));
    assert_eq!(t1, t2, "the chain tape depends on something besides its shape");
    // ...and so are their canonical bytes, which is what makes the §4b
    // self-hash a well-defined name for the shape.
    let (b1, b2) = (artifact::encode_tape(&t1), artifact::encode_tape(&t2));
    assert_eq!(b1, b2, "equal tapes must serialize identically");
    assert_eq!(artifact::encode_tape(&artifact::decode(&b1).expect("decode").tape), b1, "round trip");

    // Two relations: the output layer's terminal, and the accumulation's
    // closing check over the 23 deferred interior terminals and the
    // witness layer's (`docs/keccak-gkr.tex` §7). tau (nu+12) and
    // gamma are the only inputs.
    assert_eq!(t1.checks.len(), 2);
    assert_eq!(t1.inputs as usize, nu + 12 + 1);
    // The point claim is declared: the landing (nu+12), then the leaf.
    assert_eq!(t1.outputs.len(), nu + 12 + 1);
    // **The chain tape calls one leaf**, the map's: the output layer's
    // fold is the tape's nodes. Every layer below the output layer — the witness layer included — defers its terminal to
    // the accumulation, and each layer's outgoing lane weights are a
    // closed form of its own x-challenge. The accumulation's terminal is
    // the one deferred evaluation, a leaf that declares `keccak.m` and
    // that a gate checker takes from the parent's commitment
    // (`docs/transcript.md` rule 3).
    let ids: Vec<&str> = t1.calls.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(ids, ["level.matrix_mle"], "the chain tape calls the map's leaf");
    assert_eq!(t1.matrices, [morps_iop::keccak::cart::KECCAK_M_HASH], "the map, declared by its content hash");
}

// ---------------------------------------------------------- steering

fn steering_tape(seed: u64, n_b: usize, n_l: usize, n_q: usize) -> Tape {
    let mut rng = Xorshift(seed);
    let shape = steering::PathShape { log_bits: n_b, log_levels: n_l, log_queries: n_q };
    let (l, q) = (1usize << n_l, shape.queries());
    let indices: Vec<usize> = (0..q).map(|_| (rng.word() as usize) % (1 << l)).collect();
    let mut t = steering::SteeringTables::zeros(shape);
    for (qi, &index) in indices.iter().enumerate() {
        for d in 0..l {
            let s = (index >> d) & 1;
            t.sel[shape.slot(d, qi)] = if s == 1 { F128::ONE } else { F128::ZERO };
            for (pos, leaf) in shape.digest(d, qi).zip(shape.leaf(qi)) {
                let child = rng.f128();
                let sib = rng.f128();
                if d == 0 {
                    t.leaf[leaf] = child;
                } else {
                    t.children[pos] = child;
                }
                if s == 0 {
                    t.parent_left[pos] = child;
                    t.parent_right[pos] = sib;
                } else {
                    t.parent_left[pos] = sib;
                    t.parent_right[pos] = child;
                }
            }
        }
    }

    let mut tp = Prover::new(b"trace-steer", Plain);
    let _ = steering::prove(&mut tp, &t, n_b, n_l, n_q);
    let mut tt = Verifier::new(b"trace-steer", Trace::new(), morps_core::wire::ProofReader::new(tp.log()));
    let claims = steering::run_steering(&mut tt, n_b, n_l, n_q).expect("trace run");
    let dom = tt.domain_mut();
    for c in [&claims.sel, &claims.parent_left, &claims.parent_right, &claims.leaf, &claims.children] {
        dom.output(&c.eval);
    }
    tt.into_domain().take_tape()
}

/// The steering zerocheck needs no leaves at all — its whole walk is
/// wire reads, squeezes, and Arith arithmetic — so determinism is free
/// and pins exactly that. At the packed width (one element axis
/// variable, as a 256-bit digest has) the tape keeps the compile's
/// bounds (`docs/zk-pads.md` §3.4): one check, the gate, degree 2 in the messages through its
/// one product; the child digest formed from its two parts is linear.
#[test]
fn steering_tape_is_per_statement() {
    let (n_b, n_l, n_q) = (1usize, 2usize, 2usize);
    let a = steering_tape(0x57EE_0001, n_b, n_l, n_q);
    let b = steering_tape(0xBADC_0FEE, n_b, n_l, n_q);
    assert_eq!(a, b);
    assert!(a.calls.is_empty(), "steering has no public precomputation");

    let audit = morps_core::audit::audit(&a);
    audit.hidden_degree_bounds().expect("steering keeps the zk-iop bounds");
    assert_eq!(audit.checks.len(), 1, "the gate is the one check");
    assert_eq!(audit.checks[0].msg, 2, "the gate is degree 2 in messages");
    assert!(audit.worst().msg <= 2);
}
