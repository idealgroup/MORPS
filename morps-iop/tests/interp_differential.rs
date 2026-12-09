//! Differential test of the tape interpreter against the monomorphized
//! `Native` verifier — the load-bearing test of
//! `docs/verifier-artifact.md` §7.
//!
//! One honest tape is generated per shape (or per statement, for the
//! standalone layer); then the *same* tape interprets honest and
//! tampered proofs, and its verdict must equal the `Native` verdict on
//! every one — accept for accept, reject for reject.
//!
//! The tapes are standalone fragments' (a layer, a chain) whose inputs
//! stand for the claim their caller hands in — a claimed sum, a point and
//! its value — which no transcript absorbed, so they run through
//! `interp::assume_fixed` (`docs/transcript.md` §4.1).

use crate::scratch::Scratch;
use crate::support::{consts, output_layer_claim, prove_seeded_chain, run_point_chain, trace_point_chain};
use crate::support::{cut, moved_at, spliced};
use morps_core::F128;
use morps_core::artifact;
use morps_core::channel::{Message, Prover, Verifier};
use morps_core::claim::MapVal;
use morps_core::interp::{self, Instance};
use morps_core::sym::{Fixed, Leaf, Native, Plain};
use morps_core::testing::rand_point_hi_first;
use morps_core::trace::{Tape, Trace, Traced};
use morps_core::transcript::{Keyed, Transcript};
use morps_core::wire::Locator;
use morps_core::wire::ProofReader;
use morps_iop::keccak::msg::{DenseTail, EqTail, Slices, WitDenseTail, WitnessLeaf};
use morps_iop::keccak::prover::verify::run_layer;
use morps_iop::keccak::prover::{LayerClaim, prove_layer};
use morps_iop::keccak::region::select::masked_tensor;

#[test]
fn layer_verdicts_match_native_on_honest_and_tampered_proofs() {
    let (nu, ell, layer, seed) = (5, 2, 12, 777);
    // The layer runs as the chain's output layer does — a claim on the
    // round state `A_layer` under the masked eq tensor as a selector term,
    // its fold one call (no verifier takes a weight table).
    let o = output_layer_claim(nu, layer, seed, &rand_point_hi_first(seed ^ 0xabcdef, nu + 12));
    let (w_in, tau_h, tau_s, v, sigma0) = (&o.w_in, &o.tau_h[..], &o.tau_s[..], &o.v, o.sigma0);

    let mut tp = Prover::new(b"keccak-interp-test", Plain);
    let _ = prove_layer(w_in, nu, ell, LayerClaim { tau_h, p: v, sigma0 }, &mut tp);
    let log = tp.log().to_vec();

    // One tape, from the honest proof; tau enters as constants at this
    // standalone scope, and the weight's fold is the tape's one call.
    let tape: Tape = {
        let mut tt = Verifier::new(b"keccak-interp-test", Trace::new(), ProofReader::new(&log));
        let s0 = morps_core::sym::assume_fixed(tt.domain_mut().input(sigma0));
        let _ = run_layer(&mut tt, nu, &consts(tau_h), &masked_tensor(&consts(tau_s)), s0, (0, &morps_core::sym::Arith::one())).expect("honest trace");
        tt.into_domain().take_tape()
    };
    assert_eq!(tape.calls.len(), 0, "a standalone layer's output fold is the tape's nodes");
    let leaves: [&dyn Leaf; 0] = [];

    let native = |bytes: &[u8], s0: F128| {
        let mut tv = Verifier::new(b"keccak-interp-test", Native, ProofReader::new(bytes));
        run_layer(&mut tv, nu, &tau_h.assume_fixed(), &masked_tensor(&tau_s.assume_fixed()), s0.assume_fixed(), (0, &morps_core::sym::Arith::one()))
            .and_then(|_| tv.finish())
            .is_ok()
    };
    let interp = |bytes: &[u8], s0: F128| {
        let mut ti = Transcript::new(b"keccak-interp-test");
        interp::assume_fixed::run(&tape, &Instance { leaves: &leaves, inputs: &[s0] }, &mut ti, ProofReader::new(bytes)).is_ok()
    };
    let agree = |bytes: &[u8], s0: F128, what: &str| {
        let (nv, iv) = (native(bytes, s0), interp(bytes, s0));
        assert_eq!(nv, iv, "{what}: native={nv}, interp={iv}");
        nv
    };

    assert!(agree(&log, sigma0, "honest"), "honest proof must verify");
    assert!(!agree(&log, sigma0 + F128::ONE, "wrong claim"));

    // Tampers by offset (`docs/proof-format.md` §5.5): a round cut or
    // added is the same bytes cut or extended at its message boundary.
    let loc = Locator::new(&tape.schedule(), &[]);
    let at = |tag: u8, j: usize| loc.locate(tag, j).expect("the schedule reads it");
    let count = |tag: u8| loc.reads().iter().filter(|r| r.tag == tag).count();
    let (h, d) = (count(EqTail::TAG), count(DenseTail::TAG));
    assert!(!agree(&moved_at(&log, at(EqTail::TAG, 0), 1), sigma0, "tampered instance wire"));
    assert!(!agree(&moved_at(&log, at(DenseTail::TAG, 3), 2), sigma0, "tampered dense wire"));
    assert!(!agree(&moved_at(&log, at(Slices::TAG, 0), 2), sigma0, "tampered slice"));

    assert!(!agree(&cut(&log, at(EqTail::TAG, h - 1), 2), sigma0, "short instance rounds"));
    assert!(!agree(&cut(&log, at(DenseTail::TAG, d - 1), 3), sigma0, "short dense rounds"));
    assert!(!agree(&spliced(&log, at(DenseTail::TAG, 0), &[F128::ONE; 2]), sigma0, "trailing instance round"));
    assert!(!agree(&spliced(&log, at(Slices::TAG, 0), &[F128::ONE; 3]), sigma0, "trailing dense round"));
}

/// The leaves of one chain tape, in call order — what the chain's verifier does,
/// restated as data. This list is the interpreter's entire per-shape
/// configuration: every table flows through the tape itself.
fn chain_leaves() -> Vec<Box<dyn Leaf>> {
    // The accumulation's terminal: `m̃` at the landing point (the output
    // layer's fold is the tape's nodes), declared by the map's content hash
    // (`chain::map_leaf`). The interior layers defer their terminals to
    // the accumulation, and so does the witness layer; and each layer's
    // outgoing claim is its lanes folded at its x-challenge
    // (`morps_iop::keccak::weight::lanes_at`).
    vec![Box::new(morps_iop::keccak::chain::map_leaf())]
}

/// Chain-scope differential: one per-shape tape (tau and gamma as
/// inputs, wiring as leaves) interprets honest and tampered chain
/// proofs — including proofs of a *different statement* of the same
/// shape — and always agrees with `Native`.
#[test]
fn chain_verdicts_match_native() {
    let (nu, ell) = (3, 3);
    let n = nu + 12;

    let prove = |seed: u64, tau: &[F128]| {
        let mut tp = Prover::new(b"keccak-interp-chain", Plain);
        let gamma = prove_seeded_chain(nu, ell, seed, tau, &mut tp);
        (tp.log().to_vec(), gamma)
    };

    let tau_a = rand_point_hi_first(0xa1, n);
    let (proof_a, gamma_a) = prove(11, &tau_a);

    // The per-shape tape, traced from statement A, with the produced
    // point claim (landing, leaf) declared as outputs — then serialized and decoded,
    // so what the interpreter runs came through the bytes.
    let tape = trace_point_chain(Verifier::new(b"keccak-interp-chain", Trace::new(), ProofReader::new(&proof_a)), nu, &tau_a, gamma_a);
    // Through the filesystem, not just through memory: the artifact is
    // a file a different process (or language) picks up.
    let dir = Scratch::new("chain-verdicts");
    dir.put("chain.morpsa", &artifact::encode_tape(&tape));
    let bytes = std::fs::read(dir.path("chain.morpsa")).expect("read artifact");
    let art = artifact::decode(&bytes).expect("the encoder's output must validate");
    assert_eq!(artifact::encode_tape(&art.tape), bytes, "round trip, up to the canonical node table");
    let boxes = chain_leaves();
    let leaves: Vec<&dyn Leaf> = boxes.iter().map(|b| b.as_ref()).collect();

    let native = |bytes: &[u8], tau: &[F128], gamma: F128| {
        let mut tv = Verifier::new(b"keccak-interp-chain", Native, ProofReader::new(bytes));
        crate::support::native_point_chain(&mut tv, nu, tau, gamma).ok().map(|w| (w.landing.point, w.landing.leaf)).filter(|_| tv.finish().is_ok())
    };
    let interp = |bytes: &[u8], tau: &[F128], gamma: F128| {
        let mut inputs = tau.to_vec();
        inputs.push(gamma);
        let mut ti = Transcript::new(b"keccak-interp-chain");
        interp::assume_fixed::run(&art.tape, &Instance { leaves: &leaves, inputs: &inputs }, &mut ti, ProofReader::new(bytes)).ok()
    };
    let agree = |bytes: &[u8], tau: &[F128], gamma: F128, what: &str| {
        let (nv, iv) = (native(bytes, tau, gamma), interp(bytes, tau, gamma));
        assert_eq!(nv.is_some(), iv.is_some(), "{what}: verdicts diverge");
        if let (Some(nc), Some(io)) = (&nv, &iv) {
            // The interpreter's outputs ARE the claim, in declaration
            // order: the landing point, then the leaf.
            let mut want = nc.0.clone();
            want.push(nc.1);
            assert_eq!(*io, want, "{what}: outputs diverge from the native claim");
        }
        nv.is_some()
    };

    assert!(agree(&proof_a, &tau_a, gamma_a, "honest A"), "A must verify");

    // A different statement of the same shape, against the SAME tape.
    let tau_b = rand_point_hi_first(0xb2, n);
    let (proof_b, gamma_b) = prove(22, &tau_b);
    assert!(agree(&proof_b, &tau_b, gamma_b, "honest B"), "B must verify");

    // Tampers, spread across the chain, by offset
    // (`docs/proof-format.md` §5.5). Each layer sends `DENSE` dense
    // rounds.
    assert!(!agree(&proof_a, &tau_a, gamma_a + F128::ONE, "wrong gamma"));
    let loc = Locator::new(&art.tape.schedule(), &[]);
    let at = |tag: u8, j: usize| loc.locate(tag, j).expect("the schedule reads it");
    let dense = loc.reads().iter().filter(|r| r.tag == DenseTail::TAG).count() / 24;
    assert!(!agree(&moved_at(&proof_a, at(DenseTail::TAG, 7 * dense + 4), 1), &tau_a, gamma_a, "tampered interior wire"));
    assert!(!agree(&moved_at(&proof_a, at(Slices::TAG, 23), 0), &tau_a, gamma_a, "tampered final-layer slice"));
    // A tampered witness round breaks no local identity — the witness
    // layer emits no relation — but its deferred claim about the map is
    // then false, and the accumulation's closing relation rejects it.
    assert!(!agree(&moved_at(&proof_a, at(WitDenseTail::TAG, 2), 0), &tau_a, gamma_a, "tampered witness round"));
    // A tampered leaf moves the claim handed to the PCS *and* the
    // deferred claim's scale, so it is rejected here too.
    assert!(!agree(&moved_at(&proof_a, at(WitnessLeaf::TAG, 0), 0), &tau_a, gamma_a, "tampered witness leaf"));
    let short = cut(&proof_a, at(DenseTail::TAG, 13 * dense - 1), 3);
    assert!(!agree(&short, &tau_a, gamma_a, "short interior layer"));
}

/// §4b end to end: the proof describes its own verifier. Generation is
/// a two-pass dance — the artifact's hash cannot exist while the tape
/// is being made, so pass one runs under a placeholder key, which the
/// tape never sees; real proofs then run under the real key, and the
/// interpreter starts from a sponge keyed with the hash of what it
/// actually loaded, so a proof made for any other artifact diverges in
/// the sponge at the first squeeze.
#[test]
fn the_proof_binds_the_artifact_it_was_proven_against() {
    let (nu, ell) = (3, 3);
    let n = nu + 12;
    let tau = rand_point_hi_first(0xc3, n);

    let prove_bound = |seed: u64, binding: &[u8; 32]| {
        let mut tp = Prover::keyed(Keyed::new(b"keccak-bound-chain", binding), Plain);
        let gamma = prove_seeded_chain(nu, ell, seed, &tau, &mut tp);
        (tp.log().to_vec(), gamma)
    };

    // Pass one: a placeholder-keyed proof, traced; serialize; only now
    // does the hash exist.
    let (proof0, gamma0) = prove_bound(1, &[0u8; 32]);
    let tape = {
        let mut tt = Verifier::keyed(Keyed::new(b"keccak-bound-chain", &[0u8; 32]), Trace::new(), ProofReader::new(&proof0));
        let tau_v: Vec<Fixed<Traced>> = tau.iter().map(|&t| morps_core::sym::assume_fixed(tt.domain_mut().input(t))).collect();
        let g = morps_core::sym::assume_fixed(tt.domain_mut().input(gamma0));
        let _ = run_point_chain(&mut tt, nu, &tau_v, g).expect("placeholder-bound trace");
        tt.into_domain().take_tape()
    };
    let art = artifact::decode(&artifact::encode_tape(&tape)).expect("validate");

    // Pass two: a proof bound to the real hash.
    let (proof, gamma) = prove_bound(2, &art.hash);

    let boxes = chain_leaves();
    let leaves: Vec<&dyn Leaf> = boxes.iter().map(|b| b.as_ref()).collect();
    let native = |bytes: &[u8], binding: &[u8; 32], gamma: F128| {
        let mut tv = Verifier::keyed(Keyed::new(b"keccak-bound-chain", binding), Native, ProofReader::new(bytes));
        crate::support::native_point_chain(&mut tv, nu, &tau, gamma).is_ok()
    };
    let run_interp = |bytes: &[u8], gamma: F128| {
        let mut inputs = tau.to_vec();
        inputs.push(gamma);
        let mut ti = Transcript::keyed(Keyed::new(b"keccak-bound-chain", &art.hash));
        interp::assume_fixed::run(&art.tape, &Instance { leaves: &leaves, inputs: &inputs }, &mut ti, ProofReader::new(bytes)).is_ok()
    };

    assert!(native(&proof, &art.hash, gamma), "bound proof verifies natively");
    assert!(run_interp(&proof, gamma), "bound proof verifies under the interpreter");

    // The placeholder-keyed proof is a proof of a DIFFERENT verifier:
    // the interpreter's sponge is keyed with the hash of what it loaded
    // and diverges at the first squeeze. Native, given the same key,
    // agrees.
    assert!(!run_interp(&proof0, gamma0), "a proof bound elsewhere must not verify");
    assert!(!native(&proof0, &art.hash, gamma0), "native agrees, given the same binding");

    // A sponge without the key is another verifier's, never a pass.
    let mut inputs = tau.to_vec();
    inputs.push(gamma);
    let mut ti = Transcript::new(b"keccak-bound-chain");
    let unkeyed = interp::assume_fixed::run(&art.tape, &Instance { leaves: &leaves, inputs: &inputs }, &mut ti, ProofReader::new(&proof));
    assert_eq!(unkeyed.err(), Some(morps_core::VerifyError::Reject { at: "tape", index: 0 }), "the bound proof verified without its key");
}
