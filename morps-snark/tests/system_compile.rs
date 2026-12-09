//! **The zk-pads compile step on the Keccak chain's tape**
//! (`docs/zk-pads.md` §4, §16): the chain's verifier compiled to
//! `[U;A;B]` and the `p` program, then run against the interpreter on
//! honest and tampered proofs: plain proofs, padded inside `u` (`x = v + m`
//! for random `m`); the challenges come from `v`, the algebra is the same.
//! The interpreter's verdict is its plain run.
//!
//! The gate sum is zero on every honest proof and nonzero on
//! every proof with one element moved, exactly where the interpreter
//! rejects; at random pads it is the batch of the interpreter's own rows.

use expect_test::expect;
use morps_core::F128;
use morps_core::channel::{Prover, Verifier};
use morps_core::interp::{self, Instance};
use morps_core::mle::eval_bits;
use morps_core::sym::{Leaf, Plain};
use morps_core::testing::tamper::{Cells, Plan, lie_sweep, record, sweep};
use morps_core::testing::{SplitMix, rand_point_hi_first};
use morps_core::trace::{Reading, Sent, Tape, Trace, Truth};
use morps_core::transcript::Transcript;
use morps_core::wire::ProofReader;
use morps_iop::keccak::chain::{Stored, build_tables};
use morps_iop::keccak::witness::random_states;
use morps_snark::system::compile::{Committed, CompileError, Compiled, Element, Public};

use crate::support::{prove_point_chain, trace_point_chain};
use morps_field::hex::encode as hex;

const LABEL: &[u8] = b"zk-pads-chain";

/// The compile of `t`'s canonical form.
fn compile(t: &Tape) -> Result<Compiled, CompileError> {
    morps_snark::system::compile::compile(morps_core::artifact::Canonical::of(t))
}
const NU: usize = 3;
const ELL: usize = 3;

fn tau(seed: u64) -> Vec<F128> {
    rand_point_hi_first(seed, NU + morps_iop::keccak::layout::STATE_VARS)
}

/// One chain proof of the states drawn at `seed` under the point claim at
/// `tau`, plain. Returns the stream, `γ` and the witness claim the chain
/// hands on.
fn prove(seed: u64, tau: &[F128]) -> (Vec<u8>, F128, F128) {
    let tables = build_tables(&random_states(1 << NU, seed));
    let gamma = eval_bits(&tables.yout, NU + morps_iop::keccak::layout::STATE_VARS, tau);
    let mut tp = Prover::new(LABEL, Plain);
    let out = prove_point_chain(&mut Stored(&tables), NU, ELL, tau, gamma, &mut tp);
    (tp.log().to_vec(), gamma, out.wit_claim)
}

/// The chain's tape, traced from a plain proof (its shape is every
/// proof's).
fn chain_tape<R: Reading>() -> Tape {
    let t = tau(0xa1);
    let (proof, gamma, _) = prove(11, &t);
    trace_point_chain(Verifier::new(LABEL, Trace::<R>::default(), ProofReader::new(&proof)), NU, &t, gamma)
}

fn leaves() -> Vec<Box<dyn Leaf>> {
    vec![Box::new(morps_iop::keccak::chain::map_leaf())]
}

/// The run's atoms on `proof` under the tape's inputs `tau ‖ γ`.
fn atoms(tape: &Tape, inputs: &[F128], proof: &[u8]) -> interp::Atoms<F128> {
    let boxes = leaves();
    let leaves: Vec<&dyn Leaf> = boxes.iter().map(|b| b.as_ref()).collect();
    interp::atoms(tape, &Instance { leaves: &leaves, inputs }, &mut interp::Queries::none(), &mut Transcript::new(LABEL), ProofReader::new(proof))
        .expect("the chain's atoms")
}

/// What one proof gives the system at pads `pads` (by compact index):
/// the gate sum, and the source batch evaluated directly. `padded` pads
/// the sent elements inside `u` (a plain proof read as a padded one).
pub(crate) fn system_at(sys: &Compiled, tape: &Tape, inputs: &[F128], proof: &[u8], pads: &[F128], lambda: &[F128], padded: bool) -> (F128, F128) {
    let atoms = atoms(tape, inputs, proof);
    let mut atoms = atoms;
    if padded {
        for (t, e) in sys.elements.iter().enumerate() {
            if let Element::Padded(c) = *e {
                atoms.msgs[t] += pads[c as usize];
            }
        }
    }
    let public = Public { inputs, atoms: &atoms, lambda };
    let p = sys.p_values(&public).expect("p");
    let com = Committed { pads, z: &[], free: [lambda[0].square(), lambda[0] + F128::ONE] };
    // The chain sends no cap: `x` is every element.
    let u = sys.layout.u(&p, &atoms.msgs, pads, &[], com.free);
    (sys.stack().gate_sum(&u), sys.source_batch(tape, &public, &com).expect("the batch"))
}

/// **Against the plain interpreter**: on three statements' honest proofs,
/// padded inside `u` at random pads, the gate sum is zero and the hidden
/// output is the witness claim; on the first, a sample of the wire's
/// elements moved and of the messages the prover sends moved, every
/// `(segment, kind)` tried (`morps_core::testing::tamper`, `Plan::Sample`),
/// makes the sum nonzero, the direct batch, and the interpreter rejects it.
#[test]
fn the_system_agrees_with_the_interpreter_on_every_element() {
    let tape = chain_tape::<Truth>();
    let sys = compile(&tape).expect("the chain compiles in the textbook reading");
    let boxes = leaves();
    let leaves: Vec<&dyn Leaf> = boxes.iter().map(|b| b.as_ref()).collect();
    let read = chain_tape::<Sent>();
    let mut rng = SplitMix(0x2b);
    for (k, seed) in [11u64, 22, 33].into_iter().enumerate() {
        let t = tau(0xc0 + seed);
        let (proof, gamma, wit) = prove(seed, &t);
        let inputs: Vec<F128> = t.iter().copied().chain([gamma]).collect();
        let pads: Vec<F128> = (0..sys.layout.n_pads).map(|_| rng.f128()).collect();
        let lambda: Vec<F128> = (0..sys.lambda_coords()).map(|_| rng.f128()).collect();
        let plain = |bytes: &[u8]| {
            interp::assume_fixed::run(&read, &Instance { leaves: &leaves, inputs: &inputs }, &mut Transcript::new(LABEL), ProofReader::new(bytes)).is_ok()
        };
        assert!(plain(&proof), "honest {seed}: the interpreter rejects");
        let (sum, direct) = system_at(&sys, &tape, &inputs, &proof, &pads, &lambda, true);
        assert_eq!((sum, direct), (F128::ZERO, F128::ZERO), "honest {seed}");
        let mut a = atoms(&tape, &inputs, &proof);
        for (t, e) in sys.elements.iter().enumerate() {
            if let Element::Padded(c) = *e {
                a.msgs[t] += pads[c as usize];
            }
        }
        let com = Committed { pads: &pads, z: &[], free: [F128::ZERO; 2] };
        let last = *sys.hidden_outputs.last().expect("the witness claim is hidden") as usize;
        let public = Public { inputs: &inputs, atoms: &a, lambda: &lambda };
        assert_eq!(sys.source_output(&tape, last, &public, &com).expect("the output"), wit, "honest {seed}: the witness claim");
        if k > 0 {
            continue;
        }
        // A proof is refused when the interpreter refuses it and its gate
        // sum, the direct batch's, is nonzero.
        let verify = |bytes: &[u8]| -> Result<(), &str> {
            if plain(bytes) {
                return Ok(());
            }
            if bytes.len() == proof.len() {
                let (sum, direct) = system_at(&sys, &tape, &inputs, bytes, &pads, &lambda, true);
                assert_eq!(sum, direct, "the gate sum is not the direct batch");
                if sum == F128::ZERO {
                    return Ok(());
                }
            }
            Err("refused")
        };
        let (log, rec) = record(|| prove(seed, &t).0);
        sweep("the chain's system, its wire", &log, &Cells::sent(&rec, 0), Plan::Sample { random: 2, seed: 0x5C0A }, verify).assert_sound();
        lie_sweep("the chain's system, its prover's lies", Plan::Sample { random: 0, seed: 0x5C0B }, &[], || prove(seed, &t).0, |b: &Vec<u8>| verify(b))
            .assert_sound();
    }
}

/// **At random pads the gate sum is the source batch** — the identity of
/// §4.2, not only its zero — on an honest proof.
#[test]
fn the_gate_sum_is_the_batch_at_random_pads() {
    let tape = chain_tape::<Truth>();
    let t = tau(0xa1);
    let (proof, gamma, _) = prove(11, &t);
    let inputs: Vec<F128> = t.iter().copied().chain([gamma]).collect();
    let mut rng = SplitMix(0x2c);
    let sys = compile(&tape).expect("compiles");
    for _ in 0..4 {
        let pads: Vec<F128> = (0..sys.layout.n_pads).map(|_| rng.f128()).collect();
        let (sum, direct) = system_at(&sys, &tape, &inputs, &proof, &pads, &(0..sys.lambda_coords()).map(|_| rng.f128()).collect::<Vec<_>>(), false);
        assert_eq!(sum, direct);
        assert_ne!(sum, F128::ZERO, "random pads satisfy the system");
    }
}

/// **`level.system` as CART**: the file's matrix applied to `u` is
/// `(U p, A u, B u)` gate by gate, so its batched sum is the system's.
#[test]
fn the_cart_file_is_the_system() {
    let tape = chain_tape::<Truth>();
    let sys = compile(&tape).expect("compiles");
    let m = sys.stack();
    let bytes = morps_cart::AlignedBytes::from_slice(&morps_snark::system::system_artifact(m).expect("emits"));
    let (n_g, n_y) = m.dims();
    let a = morps_cart::Artifact::parse(&bytes).expect("parses");
    let cart = a.matrix(a.matrix_by_name(morps_snark::system::LEVEL_SYSTEM).expect("named")).expect("resolves");
    assert_eq!((cart.num_rows(), cart.num_cols()), (1u64 << (n_g + 2), 1u64 << n_y));
    let t = tau(0xa1);
    let (proof, gamma, _) = prove(11, &t);
    let inputs: Vec<F128> = t.iter().copied().chain([gamma]).collect();
    let at = atoms(&tape, &inputs, &proof);
    let mut rng = SplitMix(0x2d);
    let lambda: Vec<F128> = (0..sys.lambda_coords()).map(|_| rng.f128()).collect();
    let public = Public { inputs: &inputs, atoms: &at, lambda: &lambda };
    let pads: Vec<F128> = (0..sys.layout.n_pads).map(|_| rng.f128()).collect();
    let p = sys.p_values(&public).expect("p");
    let u = sys.layout.u(&p, &at.msgs, &pads, &[], [rng.f128(), rng.f128()]);
    let rows = cart.apply(&u).expect("applies");
    let box_ = 1usize << n_g;
    let [uq, ua, ub] = [0, 1, 2].map(|k| m.apply_block(k, &u));
    for j in 0..(sys.counts.terms.0 + sys.counts.terms.1) + 2 {
        assert_eq!([rows[j], rows[box_ + j], rows[2 * box_ + j]], [uq[j], ua[j], ub[j]], "gate {j}");
    }
    assert!(rows[(sys.counts.terms.0 + sys.counts.terms.1) + 2..box_].iter().chain(&rows[3 * box_..]).all(|v| *v == F128::ZERO), "padding rows");
    assert_eq!(cart.content_hash(), morps_snark::system::system_hash(m).expect("hashes"));
}

/// **Determinism and the census, pinned**: the chain compiles to the
/// same system from a tape traced on another statement's proof and from
/// its decoded artifact; `level.system`'s content hash is pinned beside
/// the census (`docs/zk-pads.md` §4.4).
#[test]
fn the_chain_compiles_deterministically_to_its_pinned_census() {
    let tape = chain_tape::<Truth>();
    let other = {
        let t = tau(0xd4);
        let (proof, gamma, _) = prove(44, &t);
        trace_point_chain(Verifier::new(LABEL, Trace::<Truth>::default(), ProofReader::new(&proof)), NU, &t, gamma)
    };
    let decoded = morps_core::artifact::decode(&morps_core::artifact::encode_tape(&tape)).expect("decodes").tape;
    let mut out = String::new();
    {
        let sys = compile(&tape).expect("compiles");
        assert_eq!(sys, compile(&other).expect("compiles"), "another statement's tape");
        assert_eq!(sys, compile(&decoded).expect("compiles"), "the decoded artifact");
        for seed in 0..4 {
            let r = morps_core::testing::neutral_rewrite(tape.clone(), seed);
            assert_eq!(sys, compile(&r).expect("compiles"), "seed {seed}'s cost-neutral rewrite");
        }
        let c = sys.census(tape.checks.len());
        out += &format!(
            "checks {:?} terms {:?} gates {:?} p_len {} named {:?} nonzeros {:?} coefficient muls {:?} p muls {} coefficients {:?} (n_x, n_y) {:?}\n  level.system {}\n",
            c.checks,
            c.terms,
            c.gates,
            c.p_len,
            c.named,
            c.nonzeros,
            c.coefficient_muls,
            c.p_muls,
            c.coefficients,
            c.u,
            hex(&morps_snark::system::system_hash(sys.stack()).expect("hashes")),
        );
    }
    expect![[r#"
        checks (2, 2) terms (592, 943) gates (1537, 11, 511) p_len 1261 named {Challenge: 312, Input: 4, ConeProduct: 25, PassProduct: 784, LambdaProduct: 2, ConeSquare: 39} nonzeros [2088, 2574, 2368] coefficient muls (812, 4) p muls 1679 coefficients (1150, 385) (n_x, n_y) (991, 13)
          level.system 82c393abe0cec36b7ca59dfbe6558a12b7030ac56d6df4ccdc55e52908705142
    "#]].assert_eq(&out);
}
