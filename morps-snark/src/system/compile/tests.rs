//! The compile on small hand-built tapes: the identity of
//! `docs/zk-pads.md` §4.2 at random points, the free
//! gates, determinism under cost-neutral rewrites, the refusals of §3.4.

use super::*;
use morps_core::interp::Atoms;
use morps_core::testing::{SplitMix, neutral_rewrite};
use morps_core::trace::{Arg, Build, Event, LeafCall};

/// [`super::compile`] of `t`'s canonical form.
fn compile(t: &Tape) -> Result<Compiled, CompileError> {
    super::compile(Canonical::of(t))
}

/// A tape of every shape the pass meets: six padded elements, three
/// challenges, an input, a leaf, two
/// block cells; checks of hidden degree 0, 1 and 2 through sums, products
/// by constants and by public values, a square, a distribution; a hidden
/// output of degree 1.
fn tape() -> Tape {
    let nb = Build::default();
    let c = |v: u128| nb.c(F128::from_u128(v));
    let v: Vec<NodeId> = (0..6).map(|t| nb.truth(t)).collect();
    let ch: Vec<NodeId> = (0..3).map(|j| nb.ch(j)).collect();
    let (inp, leaf) = (nb.input(0), nb.leaf(0, 0));
    let z: Vec<NodeId> = (0..2).map(|k| nb.z(k)).collect();
    let truth4 = v[4];
    let rs = nb.mul(ch[0], ch[1]);
    let checks = vec![
        // degree 0: public arithmetic only
        nb.add(nb.mul(rs, leaf), c(7)),
        // degree 1: a public coefficient times a sum, plus a constant multiple
        nb.add(nb.mul(rs, nb.add(v[0], nb.mul(c(3), z[0]))), nb.mul(inp, truth4)),
        // degree 2: (r·v0 + v1)·(s·v2 + z1), a distribution and a cut
        nb.mul(nb.add(nb.mul(ch[0], v[0]), v[1]), nb.add(nb.mul(ch[2], v[2]), z[1])),
        // degree 2: a square of an admissible form, times a constant
        nb.mul(c(5), nb.sq(nb.add(v[3], nb.add(ch[2], z[0])))),
        // degree 2: public × (admissible × non-admissible), and element 4
        nb.add(nb.mul(leaf, nb.mul(nb.add(v[1], v[5]), nb.mul(rs, v[2]))), nb.mul(truth4, v[0])),
    ];
    Tape {
        events: Vec::new(),
        marks: Vec::new(),
        msgs: 6,
        challenges: 3,
        inputs: 1,
        z_cells: 2,
        calls: vec![LeafCall { id: "test.leaf".into(), param: vec![], inputs: vec![Arg::Node(ch[1])], outs: 1, matrix: None }],
        checks,
        relations: vec![],
        outputs: vec![nb.add(nb.mul(ch[0], v[0]), z[1]), rs],
        matrices: vec![],
        deferred: vec![],
        query_sets: Vec::new(),
        dag: nb.dag(),
    }
    .scheduled(&[
        Event::ReadMsg { tag: 0x04, arity: 2 },
        Event::Squeeze,
        Event::ReadMsg { tag: 0x05, arity: 2 },
        Event::Squeeze,
        Event::ReadMsg { tag: 0x06, arity: 2 },
        Event::Squeeze,
    ])
}

/// `t` with nodes appended by `f`, a builder over its table.
fn edit(mut t: Tape, f: impl FnOnce(&Build, &mut Tape)) -> Tape {
    let nb = Build::on(std::mem::take(&mut t.dag));
    f(&nb, &mut t);
    t.dag = nb.dag();
    t
}

/// A run's public atoms and committed values: inputs, atoms, `λ`, pads,
/// cells, free cells.
type Point = (Vec<F128>, Atoms<F128>, Vec<F128>, Vec<F128>, Vec<F128>, [F128; 2]);

/// Random atoms and committed values for `t` under `sys`.
fn point(t: &Tape, sys: &Compiled, rng: &mut SplitMix) -> Point {
    let inputs: Vec<F128> = (0..t.inputs).map(|_| rng.f128()).collect();
    let atoms = Atoms {
        msgs: (0..t.msgs).map(|_| rng.f128()).collect(),
        challenges: (0..t.challenges).map(|_| rng.f128()).collect(),
        leaves: t.calls.iter().map(|c| (0..c.outs).map(|_| rng.f128()).collect()).collect(),
    };
    let pads = (0..sys.layout.n_pads).map(|_| rng.f128()).collect();
    let z = (0..t.z_cells).map(|_| rng.f128()).collect();
    let lambda = (0..sys.lambda_coords()).map(|_| rng.f128()).collect();
    (inputs, atoms, lambda, pads, z, [rng.f128(), rng.f128()])
}

/// The identity at `points` random points: the gate sum is the source
/// batch evaluated directly; and moving a free cell moves nothing.
fn identity(t: &Tape, points: usize) -> Compiled {
    let sys = compile(t).expect("compiles");
    let m = sys.stack();
    let mut rng = SplitMix(0x0051_57E3);
    for _ in 0..points {
        let (inputs, atoms, lambda, pads, z, free) = point(t, &sys, &mut rng);
        let public = Public { inputs: &inputs, atoms: &atoms, lambda: &lambda };
        let p = sys.p_values(&public).expect("p");
        let com = Committed { pads: &pads, z: &z, free };
        let u = sys.layout.u(&p, &atoms.msgs, &pads, &z, free);
        let want = sys.source_batch(t, &public, &com).expect("direct");
        assert_eq!(m.gate_sum(&u), want, "the gate sum is not the batch");
        let u2 = sys.layout.u(&p, &atoms.msgs, &pads, &z, [free[0] + F128::ONE, free[1] + lambda[0]]);
        assert_eq!(m.gate_sum(&u2), want, "a free cell moved the sum");
    }
    sys
}

#[test]
fn the_gate_sum_is_the_batch() {
    let t = tape();
    {
        let sys = identity(&t, 8);
        assert_eq!(sys.system_checks, vec![0, 1, 2, 3, 4]);
        assert_eq!(sys.hidden_outputs, vec![0]);
        // A term's coefficient reads p only; the free pair follows the terms.
        let n = sys.counts.terms.0 + sys.counts.terms.1;
        assert_eq!(sys.stack().free_gates(), [n, n + 1]);
        assert!((0..n).all(|j| sys.stack().matrix().row(j).all(|(k, _)| (k as usize) < sys.p.len())));
    }
}

/// The batch's checks are independent: zero at an assignment that zeroes
/// every check (a check moved alone moves the sum, `λ`'s weights being an
/// eq table in distinct indices).
#[test]
fn each_check_moves_the_sum() {
    let t = tape();
    let sys = compile(&t).expect("compiles");
    let m = sys.stack();
    let mut rng = SplitMix(0x77);
    let (inputs, atoms, lambda, pads, z, free) = point(&t, &sys, &mut rng);
    let public = Public { inputs: &inputs, atoms: &atoms, lambda: &lambda };
    let lam = sys.lambda_values(&public).expect("λ");
    let mut seen = std::collections::HashSet::new();
    for l in &lam {
        assert!(seen.insert((l.hi, l.lo)), "two checks share a weight");
    }
    let p = sys.p_values(&public).expect("p");
    let u = sys.layout.u(&p, &atoms.msgs, &pads, &z, free);
    assert_ne!(m.gate_sum(&u), F128::ZERO);
}

/// **Determinism**: every byte the compile and the encoding make of
/// a tape is a function of its canonical form. Under eight seeds of
/// [`neutral_rewrite`] (recording order, operand order, sharing), the
/// encoding, the `Compiled` and `level.system`'s hash are the tape's own.
#[test]
fn the_compile_is_a_function_of_the_canonical_tape() {
    let t = tape();
    let hash = |c: &Compiled| crate::system::system_hash(c.stack()).expect("hashes");
    let a = compile(&t).expect("compiles");
    for seed in 0..8 {
        let r = neutral_rewrite(t.clone(), seed);
        assert_ne!(r, t, "seed {seed} rewrote nothing");
        assert_eq!(morps_core::artifact::encode_tape(&r), morps_core::artifact::encode_tape(&t), "seed {seed} moved the encoding");
        let b = compile(&r).expect("compiles");
        assert_eq!(hash(&b), hash(&a), "seed {seed} moved level.system");
        assert_eq!(b, a, "seed {seed} moved the system");
    }
}

/// **The refusals** of §3.4: a system check of hidden degree 3, a leaf
/// with a hidden argument, an output of hidden degree 2, the true value of
/// an unpadded element, a system check that reads the cap, a clear element
/// past the cap.
#[test]
fn the_compile_refuses_what_it_cannot_compile() {
    let v = |nb: &Build| -> Vec<NodeId> { (0..3).map(|t| nb.truth(t)).collect() };
    let t = edit(tape(), |nb, t| {
        let v = v(nb);
        t.checks.insert(0, nb.mul(nb.mul(v[0], v[1]), v[2]));
    });
    assert_eq!(compile(&t), Err(CompileError::Degree { check: 0, degree: 3 }));
    let t = edit(tape(), |nb, t| t.calls[0].inputs = vec![Arg::Node(v(nb)[0])]);
    assert_eq!(compile(&t), Err(CompileError::HiddenLeafInput { call: 0 }));
    let t = edit(tape(), |nb, t| {
        let v = v(nb);
        t.outputs.push(nb.mul(v[0], v[1]));
    });
    assert_eq!(compile(&t), Err(CompileError::HiddenOutput { output: 2, degree: 2 }));
    // A cap: a kind-6 read before anything else, every element after it
    // one index on.
    let mut ev = tape().schedule();
    ev.insert(0, Event::ReadClear { tag: 0x33, arity: 1 });
    let mut t = tape()
        .rewrite(|n, new| match n {
            Node::Msg(t) => Some(new.push(Node::Msg(t + 1))),
            Node::Truth(t) => Some(new.push(Node::Truth(t + 1))),
            _ => None,
        })
        .scheduled(&ev);
    t.msgs += 1;
    if let Err(e) = compile(&t) {
        panic!("the shifted tape: {e}");
    }
    // The true value of the cap's element, which has no pad.
    let bad = edit(t.clone(), |nb, t| t.checks.push(nb.mul(nb.truth(0), nb.ch(0))));
    assert_eq!(compile(&bad), Err(CompileError::Malformed("the true value of an element no padded read reads")));
    let t = edit(t, |nb, t| t.checks.push(nb.mul(nb.msg(0), nb.msg(1))));
    let n = t.checks.len() - 1;
    assert_eq!(compile(&t), Err(CompileError::ReadsCap { check: n }));
    // An opening's: a kind-6 read past the cap.
    let mut ev = tape().schedule();
    ev.push(Event::ReadClear { tag: 0x30, arity: 1 });
    let mut t = tape().scheduled(&ev);
    t.msgs += 1;
    assert_eq!(compile(&t), Err(CompileError::Malformed(super::graph::OPENING)));
}
