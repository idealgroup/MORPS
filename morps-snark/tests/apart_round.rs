//! **A child its own verifier refuses, carried through a rider pair's
//! apart round**, at `S₂` in both
//! modes: the counterexample kept (`AGENTS.md` §10), and the whole verdict
//! over it (`AGENTS.md` §8).
//!
//! The forgery, step by step:
//!
//! 1. **The child**: `S₂` over two first proofs, its last `level.system`
//!    message moved by one ([`lies`]). Those rounds are sum-recovery
//!    rounds, so the move reaches only the system's terminal; the child's
//!    own verifier, its verifier's setup and the decider refuse it.
//! 2. **Its file's deferred outputs**: the unpack matrix's output moved so
//!    that the check the parent reads of the child holds again, solved on
//!    the child's tape (its checks are affine in the output).
//! 3. **The parent over it** with honest messages is refused: the child's
//!    unpack claim is now false, and its late rider pair's chain does not
//!    land.
//! 4. **The cheat**: on the lincheck round that binds the pair's
//!    coordinate apart, the pair's two scalars moved by `d₁ = w·d₂`,
//!    `d₂ = Δ / (w·(β₁ + β₂))`, which cancels the chain's error `Δ` at
//!    every challenge. The parent, and the proof over it, must be refused.

use super::{LABEL, keygen_cached, store_for};
use morps_artifact::file::ProofFile;
use morps_artifact::mode::{Clear, Pads};
use morps_core::F128;
use morps_core::interp::Atoms;
use morps_core::testing::tamper::{Record, lies, record};
use morps_core::trace::{Arg, Node, Tape};
use morps_decider::{Decider, Expected, State};
use morps_snark::recursion::LevelMode;
use morps_snark::recursion::setup::{ChainProof, ProverSetup, VerifierSetup};

/// Every node of `tape` at `atoms` and `inputs`, each vector MLE
/// (`level.coeff_mle`, `level.sent_mle`) made again from its arguments
/// and every other call's outputs taken from `atoms`.
fn node_values(tape: &Tape, atoms: &Atoms<F128>, inputs: &[F128]) -> Vec<F128> {
    let mut leaves = atoms.leaves.clone();
    tape.dag
        .values::<F128, ()>(|n, vals| {
            Ok(match n {
                Node::Const(c) => tape.dag.value(c),
                Node::Input(i) => inputs[i as usize],
                Node::Challenge(j) => atoms.challenges[j as usize],
                Node::Msg(t) => atoms.msgs[t as usize],
                Node::Leaf { call, out } => {
                    let c = &tape.calls[call as usize];
                    if c.id == morps_core::leaf::COEFF_MLE || c.id == morps_core::leaf::SENT_MLE {
                        let l = c.param[0].lo as usize;
                        let a = args(tape, vals, &leaves, call as usize);
                        let (v, point) = a.split_at(a.len() - l);
                        leaves[call as usize] = vec![morps_field::dot(&morps_field::eq_table(point)[..v.len()], v)];
                    }
                    leaves[call as usize][out as usize]
                }
                _ => F128::ZERO,
            })
        })
        .expect("the tape's values")
}

/// The values of call `k`'s arguments.
fn args(tape: &Tape, vals: &[F128], leaves: &[Vec<F128>], k: usize) -> Vec<F128> {
    tape.calls[k]
        .inputs
        .iter()
        .flat_map(|a| match *a {
            Arg::Node(n) => vec![vals[n.index()]],
            Arg::Span { call, from, to } => leaves[call as usize][from as usize..to as usize].to_vec(),
        })
        .collect()
}

/// Every check's value, then every relation's constant.
fn residuals(tape: &Tape, atoms: &Atoms<F128>, inputs: &[F128]) -> Vec<F128> {
    let vals = node_values(tape, atoms, inputs);
    let walk = morps_core::interp::walk_of(tape, &vals, atoms);
    walk.checks.iter().copied().chain(walk.rows.iter().map(|r| *r.constant_part())).collect()
}

/// The indices of `v`'s nonzero entries.
fn nonzero(v: &[F128]) -> Vec<usize> {
    (0..v.len()).filter(|&i| !v[i].is_zero()).collect()
}

/// The messages of segment `seg`, in runs of consecutive sends.
fn runs(rec: &Record, seg: &str) -> Vec<Vec<usize>> {
    let mut out: Vec<Vec<usize>> = Vec::new();
    for (i, _) in rec.sent.iter().enumerate().filter(|(_, s)| s.segment == seg) {
        match out.last_mut() {
            Some(r) if r.last() == Some(&(i - 1)) => r.push(i),
            _ => out.push(vec![i]),
        }
    }
    out
}

/// A proof's verdict: its native verifier, its verifier's setup over its
/// file, and the decider over its file.
type Verdict = [Result<(), String>; 3];

/// A cheat: its name and its lies, each `(k, element, delta)` as
/// `tamper::lies` takes them.
type Cheat = (&'static str, Vec<(usize, usize, F128)>);

/// Whether any of the three accepted.
fn accepted(v: &Verdict) -> bool {
    v.iter().any(Result::is_ok)
}

/// What the forgery's steps came to.
struct Forgery {
    /// The lying child.
    child: Verdict,
    /// The parent over the child with its unpack output moved, honest.
    honest_parent: Verdict,
    /// Rider scalars each lincheck round of the parent sends.
    per_round: Vec<usize>,
    /// Whether the round the cheat moves sends more scalars than the others.
    apart: bool,
    /// Each cheat: its name, the parent with it, and the proof over it.
    forged: Vec<(&'static str, Verdict, Verdict)>,
}

/// The forgery with the child's lie on the last message of segment `seg`.
fn forgery<M: LevelMode>(what: &str, seg: &str) -> Forgery {
    let found = keygen_cached::<2, M>();
    let setup = ProverSetup::<2, M>::from_key(&found, LABEL).expect("S₂'s setup");
    let verifier = VerifierSetup::<2, M>::from_key(&found, LABEL).expect("S₂'s verifier setup");
    let shape = found.art.artifact().file_shape().expect("S₂'s file shape");
    let seed = |k| morps_hash::prg::ProverSeed::pinned(0).child("apart_round", k);
    let step = morps_snark::recursion::app::Step::default();
    let [x, y] = setup.firsts("apart_round.first");
    let mut decider = Decider::new(store_for(&x.child().files), morps_snark::recursion::leaf_table());
    decider.admit(&x.art().bytes).expect("the decider admits S₂");
    let verdict = |l: &ChainProof<2, M>| -> Verdict {
        let bytes = l.file().expect("the proof writes");
        let expected = Expected { label: LABEL, params: &[], state: State::Is(l.state()), role: morps_decider::RoleId(0) };
        [
            l.verify().map_err(|e| e.to_string()),
            verifier.verify(&bytes, &l.state()).map(drop).map_err(|e| e.to_string()),
            decider.decide(&bytes, expected).map(drop).map_err(|e| format!("{e:?}")),
        ]
    };

    // 1. The child, its last message of `seg` moved.
    let child = || setup.prove([x.child().clone(), y.child().clone()], &step, seed(1));
    let (honest, rec) = record(child);
    assert!(verdict(&honest).iter().all(Result::is_ok), "{what}: the honest child is accepted");
    let last = rec.sent.iter().rposition(|s| s.segment == seg).expect("the segment's messages");
    let (lying, _) = lies(&[(last, 0, F128::ONE)], child);
    let child_verdict = verdict(&lying);

    // 2. Its unpack output, solved so that the check the parent reads holds.
    let tape = lying.tape();
    let atoms = lying.child().run().atoms.clone();
    let inputs = |l: &ChainProof<2, M>| {
        let [k0, k1] = morps_core::channel::key_elements(&setup.key());
        let [s0, s1] = morps_core::channel::state_elements(&l.state());
        [k0, k1, s0, s1][..tape.inputs as usize].to_vec()
    };
    let h_atoms = &honest.child().run().atoms;
    let rh = residuals(honest.tape(), h_atoms, &inputs(&honest));
    eprintln!("{what}: the honest child's residuals {:?} of {} checks", nonzero(&rh), tape.checks.len());
    assert!(rh[..tape.checks.len()].iter().all(|r| r.is_zero()), "{what}: the honest child's checks hold at its atoms");
    let inputs = inputs(&lying);
    let vals = node_values(tape, &atoms, &inputs);
    // The unpack matrix's and `V`'s calls: the two claims at the lincheck's
    // point, `V`'s with its child coordinates zero.
    let dims = [F128::from_u128(25), F128::from_u128(23)];
    let wide: Vec<usize> = (0..tape.calls.len()).filter(|&k| tape.calls[k].id == "level.matrix_mle" && tape.calls[k].param[..2] == dims).collect();
    let zeros = |k: usize| args(tape, &vals, &atoms.leaves, k).iter().filter(|a| a.is_zero()).count();
    let [ku, kv] = match wide[..] {
        [a, b] if zeros(a) == 0 && zeros(b) > 0 => [a, b],
        _ => panic!("{what}: the unpack and V calls: {wide:?}"),
    };
    let r0 = residuals(tape, &atoms, &inputs);
    let mut one = atoms.clone();
    one.leaves[ku][0] += F128::ONE;
    let cu: Vec<F128> = r0.iter().zip(&residuals(tape, &one, &inputs)).map(|(a, b)| *a + *b).collect();
    // A parent reads the child's relations through its opening's batch,
    // check 0 (`docs/recursion.md` §2.5); the child's own verifier decides
    // each relation as well.
    let du = r0[0] * cu[0].invert().expect("the unpack output reaches check 0");
    let mut fixed = atoms.clone();
    fixed.leaves[ku][0] += du;
    eprintln!(
        "{what}: the lying child's residuals {:?}, the unpack output moves {:?}, after the move {:?}",
        nonzero(&r0),
        nonzero(&cu),
        nonzero(&residuals(tape, &fixed, &inputs))
    );
    let given = morps_snark::recursion::honest::deferred_calls(tape);
    let at: usize = given.iter().take_while(|&&g| g as usize != ku).map(|&g| tape.calls[g as usize].outs as usize).sum();
    let (header, mut file) = ProofFile::parse(&lying.file().expect("the child writes"), &shape).expect("the child parses");
    file.deferred[at] += du;
    let forged_child = file.write(&header, &shape).expect("the forged child writes");
    let fx = x.file().expect("the first proof writes");

    // 3. The parent over it, honest.
    let parent = || setup.prove_step_files([Some(&forged_child), Some(&fx)], &step, seed(2)).expect("the parent proves");
    let (p0, rec_p) = record(|| morps_core::honesty::dishonest(parent));
    let honest_parent = verdict(&p0);

    // 4. The cheats, on the lincheck round that binds the stack's column
    //    child coordinate (round `ν − 1 − 20`, the stack's `col_at`). Child
    //    0's late riders send there: paired apart (before) its pair's
    //    two scalars first; unpaired its unpack claim's first and its `V`
    //    claim's third; paired at one point its pair's one scalar
    //    first.
    let rider_runs = runs(&rec_p, "lin.riders");
    let per_round: Vec<usize> = rider_runs.iter().map(Vec::len).collect();
    let fv = node_values(tape, &fixed, &inputs);
    let (bu, bv) = (args(tape, &fv, &fixed.leaves, ku), args(tape, &fv, &fixed.leaves, kv));
    let coord = 25 + 20;
    assert!(bv[coord].is_zero() || bv[coord] == bu[coord], "{what}: the column child coordinate");
    let run = &rider_runs[47 - coord];
    let apart = run.len() > per_round[0];
    // The pair's weight: the lincheck's second batch weight over its two
    // claim rows, `tensor_weights(λ, 2)[1] = λ`, `λ` the squeeze before its
    // first round.
    let first = rec_p.sent.iter().position(|s| s.segment == "lin.pair").expect("the lincheck");
    let w = rec_p.squeezes[rec_p.sent[first].squeezed - 1];
    let d2 = du * (w * (bu[coord] + bv[coord] + F128::ONE)).invert().expect("a nonzero sum");
    let cheats: Vec<Cheat> = match run.len() {
        // The pair apart's cancellation (`β_V = 0` there).
        4 if apart => {
            let d2 = du * (w * (bu[coord] + bv[coord])).invert().expect("apart");
            vec![("the two scalars of the pair apart", vec![(run[0], 0, w * d2), (run[1], 0, d2)])]
        }
        // Unpaired: the same two moves on the two riders' scalars.
        4 => vec![("the two riders' scalars", vec![(run[0], 0, w * d2), (run[2], 0, d2)])],
        // One scalar a pair: no second scalar of the pair to cancel with.
        // Its one scalar moved to cancel the error's constant term, and the
        // two pairs' scalars moved together.
        _ => {
            let d = du * bu[coord].invert().expect("a challenge");
            vec![("the pair's one scalar", vec![(run[0], 0, d)]), ("both pairs' scalars", vec![(run[0], 0, w * d2), (run[1], 0, d2)])]
        }
    };
    let forged = cheats
        .into_iter()
        .map(|(name, moved)| {
            let (p, _) = lies(&moved, parent);
            let over = morps_core::honesty::dishonest(|| setup.prove([p.child().clone(), x.child().clone()], &step, seed(3)));
            (name, verdict(&p), verdict(&over))
        })
        .collect();
    Forgery { child: child_verdict, honest_parent, per_round, apart, forged }
}

/// The forgery's verdicts asserted: the child and the honest parent
/// refused (the forgery's premise), no round apart, and the cheat
/// refused, with the proof over it.
fn refused_through_the_apart_round<M: LevelMode>(what: &str) {
    // The child's lie on its system's terminal (the forgery's), then on its
    // lincheck's terminal.
    for seg in ["level.system", "lin.terminal"] {
        refused_with_the_childs_lie_at::<M>(what, seg);
    }
}

/// [`refused_through_the_apart_round`] with the child's lie in `seg`.
fn refused_with_the_childs_lie_at<M: LevelMode>(what: &str, seg: &str) {
    let f = forgery::<M>(what, seg);
    eprintln!("{what}: the child's lie in {seg}");
    eprintln!("{what}: the lying child {:?}", f.child);
    eprintln!("{what}: the parent over it, honest messages {:?}", f.honest_parent);
    eprintln!("{what}: rider scalars a lincheck round {:?}", f.per_round);
    assert!(!accepted(&f.child), "{what}: the lying child is refused by its own verifiers");
    assert!(!accepted(&f.honest_parent), "{what}: the parent over the false claim, honest, is refused");
    for (name, parent, over) in &f.forged {
        eprintln!("{what}: the parent with the cheat on {name} {parent:?}; the proof over it {over:?}");
        assert!(!accepted(parent) && !accepted(over), "{what}: a child its own verifier refuses was ACCEPTED through {name}");
    }
    assert!(!f.apart, "{what}: a lincheck round sends a pair's two scalars");
}

/// **A child of the padded `S₂` its own verifier refuses is refused
/// through the lincheck's round apart** (the module's forgery). A release
/// build's: a debug prover's own checks (its fill of the lying child, the
/// reload's evaluation of a deferred output) stop the forgery before any
/// verifier, and a forger's prover makes neither.
#[test]
#[cfg_attr(debug_assertions, ignore = "a release prover's forgery: a debug prover's own checks stop it first")]
fn s2_a_refused_child_is_refused_through_the_apart_round() {
    refused_through_the_apart_round::<Pads>("S₂");
}

/// **[`s2_a_refused_child_is_refused_through_the_apart_round`] at the
/// clear `S₂`.**
#[test]
#[cfg_attr(debug_assertions, ignore = "a release prover's forgery: a debug prover's own checks stop it first")]
fn clear_s2_a_refused_child_is_refused_through_the_apart_round() {
    refused_through_the_apart_round::<Clear>("clear S₂");
}
