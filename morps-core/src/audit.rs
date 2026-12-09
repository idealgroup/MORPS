//! What a recursive verifier would have to build, read off a recorded tape
//! without running it.
//!
//! A tape ([`crate::trace::Tape`]) is the verifier as data; proving it
//! inside another proof turns its DAG into a circuit whose size and degree
//! this module answers statically: [`Degrees`] per node, total and by atom
//! class, the hidden-degree check [`Audit::hidden_degree_bounds`]
//! (`docs/zk-pads.md` §3.4, §4.2), the gate count [`Audit::muls`], the
//! linear nodes [`Audit::lins`] and the leaf census [`Audit::calls`]. What
//! is priced, and why leaf internals are not (`docs/tape-dag.md` §4).

use std::collections::{HashMap, HashSet};

use crate::leaf::LINEAR_MAP;
use crate::trace::{Arg, Event, Node, NodeId, Tape};

/// Degree of one node, total and by atom class. "By class" means that class
/// atomic and every other atom a constant, so a node with no challenge has
/// `challenge == 0` however large its total.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Degrees {
    /// Every atom counted: the circuit's own degree.
    pub total: usize,
    /// In squeezed challenges alone.
    pub challenge: usize,
    /// In padded proof elements alone, bounded by 2 (a clear read is no
    /// padded element).
    pub msg: usize,
    /// In committed cells alone, bounded by 1.
    pub z: usize,
    /// In padded proof elements and committed cells together, bounded by 2.
    pub msg_z: usize,
}

impl Degrees {
    fn atom(kind: Class) -> Self {
        Degrees {
            total: 1,
            challenge: usize::from(kind == Class::Challenge),
            msg: usize::from(kind == Class::Msg),
            z: usize::from(kind == Class::Z),
            msg_z: usize::from(kind == Class::Msg || kind == Class::Z),
        }
    }
    /// Field by field, `f` of the two.
    fn zip(self, o: Self, f: fn(usize, usize) -> usize) -> Self {
        Degrees {
            total: f(self.total, o.total),
            challenge: f(self.challenge, o.challenge),
            msg: f(self.msg, o.msg),
            z: f(self.z, o.z),
            msg_z: f(self.msg_z, o.msg_z),
        }
    }
    fn max(self, o: Self) -> Self {
        self.zip(o, usize::max)
    }
    fn sum(self, o: Self) -> Self {
        self.zip(o, |a, b| a + b)
    }
    /// Under `x ↦ x^{2^k}` (`Sq` is `k = 1`): linear over F₂, so no
    /// multiplication gate and no rise in the circuit's degree; a squared
    /// committed value is a product cell, so the commitment-side degrees
    /// scale by `2^k`.
    fn frobenius(self, k: u32) -> Self {
        let times = |x: usize| x.saturating_mul(1usize.checked_shl(k).unwrap_or(usize::MAX));
        Degrees { msg: times(self.msg), z: times(self.z), msg_z: times(self.msg_z), ..self }
    }
}

/// Which atom a node is, for the per-class degrees.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    Challenge,
    Msg,
    Z,
    /// Input or leaf output: an atom in no bounded class.
    OtherAtom,
}

/// The elements read clear: every element of a clear read
/// ([`Event::ReadClear`]). Wires of no bounded class: they carry no pad.
fn clear_reads(tape: &Tape) -> HashSet<u32> {
    let mut out = HashSet::new();
    let mut t = 0u32;
    for e in tape.reads() {
        match e {
            Event::ReadMsg { arity, .. } => t += arity as u32,
            Event::ReadClear { arity, .. } => {
                out.extend(t..t + arity as u32);
                t += arity as u32;
            }
            Event::Squeeze => {}
        }
    }
    out
}

/// The static reading of one tape.
#[derive(Clone, Debug, Default)]
pub struct Audit {
    /// Distinct DAG nodes reachable from the checks, the relations and the
    /// outputs.
    pub nodes: usize,
    /// Distinct `Mul` nodes (two non-constant operands): the multiplication
    /// gates of the DAG evaluated with sharing, what a recursion is priced by.
    pub muls: usize,
    /// Distinct `Sq` and `Frob` nodes: Frobenius maps, linear over F₂, not
    /// gates.
    pub sqs: usize,
    /// Distinct linear nodes, every sum and product by a constant: linear
    /// rows, not gates (`docs/recursion.md` §2.2).
    pub lins: usize,
    /// Nodes reached from more than one parent: the shared wires.
    pub shared: usize,
    /// Distinct atoms, by kind: constants, inputs, challenges, messages, leaf
    /// outputs, committed cells, pads.
    pub atoms: Atoms,
    /// Degrees of each emitted relation, in emit order.
    pub checks: Vec<Degrees>,
    /// Degrees of each declared output, in order.
    pub outputs: Vec<Degrees>,
    /// Leaf calls by registry id, most frequent first.
    pub calls: Vec<(String, usize)>,
}

/// Distinct atoms by kind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(missing_docs, reason = "each counter is named by its atom kind")]
pub struct Atoms {
    pub consts: usize,
    pub inputs: usize,
    pub challenges: usize,
    pub msgs: usize,
    pub leaves: usize,
    pub z_cells: usize,
    /// True values ([`Node::Truth`]): a source tape's hidden elements.
    pub truths: usize,
}

impl Audit {
    /// The worst degree over every check and output.
    pub fn worst(&self) -> Degrees {
        self.checks.iter().chain(&self.outputs).copied().fold(Degrees::default(), Degrees::max)
    }

    /// **The hidden-degree bounds** as a verdict (`docs/zk-pads.md` §3.4):
    /// every check and output of degree at most 2 in the sent elements and
    /// the committed cells together, at most 1 in the cells. The compile
    /// refuses a system check above them (`morps_snark::system::compile`).
    /// `Ok(())` or the first violation, named by where it is.
    pub fn hidden_degree_bounds(&self) -> Result<(), String> {
        for (kind, list) in [("check", &self.checks), ("output", &self.outputs)] {
            for (i, d) in list.iter().enumerate() {
                if d.msg > 2 {
                    return Err(format!("{kind} {i}: degree {} in messages, bound is 2", d.msg));
                }
                if d.z > 1 {
                    return Err(format!("{kind} {i}: degree {} in z cells, bound is 1", d.z));
                }
                if d.msg_z > 2 {
                    return Err(format!("{kind} {i}: degree {} in messages and z cells together, bound is 2", d.msg_z));
                }
            }
        }
        Ok(())
    }
}

/// The degree of a node from its operands' degrees `deg` (every node before
/// it, the tape being straight-line) and its call's worth when it is a leaf
/// output.
fn degree_of(tape: &Tape, node: Node, deg: &[Degrees], call_deg: &mut [Option<Degrees>], clear: &HashSet<u32>) -> Degrees {
    let d = |n: NodeId| deg[n.index()];
    match node {
        Node::Lin(t) => tape.dag.terms(t).iter().fold(Degrees::default(), |acc, &(x, _)| acc.max(d(x))),
        Node::Mul(a, b) => d(a).sum(d(b)),
        Node::Sq(a) => d(a).frobenius(1),
        Node::Frob(a, k) => d(a).frobenius(k),
        Node::Leaf { call, .. } => call_degree(tape, call, deg, call_deg),
        Node::Const(_) => Degrees::default(),
        Node::Challenge(_) => Degrees::atom(Class::Challenge),
        // A clear read: no pad.
        Node::Msg(t) if clear.contains(&t) => Degrees::atom(Class::OtherAtom),
        // `Truth(t)`: hidden as a padded element is.
        Node::Msg(_) | Node::Truth(_) => Degrees::atom(Class::Msg),
        Node::Z(_) => Degrees::atom(Class::Z),
        Node::Input(_) => Degrees::atom(Class::OtherAtom),
    }
}

/// What call `i`'s outputs are worth, memoized in `call_deg`: a
/// `core.linear_map` call's the maximum of its inputs' (a span's its call's),
/// every other call's an opaque atom. Its node arguments, and those of every
/// call a span reads, come before its outputs (`docs/verifier-artifact-format.md`
/// §4), so `deg` holds them.
fn call_degree(tape: &Tape, i: u32, deg: &[Degrees], call_deg: &mut [Option<Degrees>]) -> Degrees {
    // A fragment's tape may name calls it does not hold: opaque atoms.
    let Some(call) = tape.calls.get(i as usize).filter(|c| c.id == LINEAR_MAP) else {
        return Degrees::atom(Class::OtherAtom);
    };
    if let Some(d) = call_deg[i as usize] {
        return d;
    }
    // A map of no inputs is a constant vector: degree zero.
    let d = call.inputs.iter().fold(Degrees::default(), |d, arg| {
        d.max(match *arg {
            Arg::Node(n) => deg[n.index()],
            Arg::Span { call, .. } => call_degree(tape, call, deg, call_deg),
        })
    });
    call_deg[i as usize] = Some(d);
    d
}

/// Read a tape statically: DAG size, sharing, degrees, leaf calls.
pub fn audit(tape: &Tape) -> Audit {
    audit_from(tape, &[])
}

/// [`audit`] with every leaf call's node arguments among the roots: the
/// arithmetic a verifier runs to form a leaf's inputs, which no check or
/// output reaches when the leaf's outputs feed nothing but the opening's row
/// atoms — a compiled tape's `p` program, the arguments of its
/// `level.coeff_mle` call (`docs/zk-pads.md` §3.2) — is counted too. The
/// degrees are the checks' and the outputs' as [`audit`]'s.
pub fn audit_with_calls(tape: &Tape) -> Audit {
    let args: Vec<NodeId> = tape.call_nodes().collect();
    audit_from(tape, &args)
}

/// [`audit`] over the checks, the relations, the outputs and `extra` roots.
fn audit_from(tape: &Tape, extra: &[NodeId]) -> Audit {
    let dag = &tape.dag;
    let roots = tape.checks.iter().copied().chain(tape.relation_nodes()).chain(tape.outputs.iter().copied()).chain(extra.iter().copied());
    let order = dag.cone(roots, |_| false);
    let mut refs = vec![0usize; dag.len()];
    for &n in &order {
        for child in dag.operands(dag.node(n)) {
            refs[child.index()] += 1;
        }
    }

    // Every node's degree, in id order (a call's inputs priced whether or
    // not the checks reach them).
    let clear = clear_reads(tape);
    let mut call_deg: Vec<Option<Degrees>> = vec![None; tape.calls.len()];
    let mut deg: Vec<Degrees> = Vec::with_capacity(dag.len());
    for (_, node) in dag.iter() {
        let d = degree_of(tape, node, &deg, &mut call_deg, &clear);
        deg.push(d);
    }
    let mut out = Audit { nodes: order.len(), ..Audit::default() };
    for &n in &order {
        let node = dag.node(n);
        match node {
            Node::Lin(_) => out.lins += 1,
            Node::Mul(..) => out.muls += 1,
            Node::Sq(..) | Node::Frob(..) => out.sqs += 1,
            Node::Const(_) => out.atoms.consts += 1,
            Node::Input(_) => out.atoms.inputs += 1,
            Node::Challenge(_) => out.atoms.challenges += 1,
            Node::Msg(_) => out.atoms.msgs += 1,
            Node::Leaf { .. } => out.atoms.leaves += 1,
            Node::Z(_) => out.atoms.z_cells += 1,
            Node::Truth(_) => out.atoms.truths += 1,
        }
    }
    out.shared = refs.iter().filter(|&&n| n > 1).count();
    let at = |n: &NodeId| deg[n.index()];
    out.checks = tape.checks.iter().map(at).collect();
    out.outputs = tape.outputs.iter().map(at).collect();

    let mut by_id: HashMap<&str, usize> = HashMap::new();
    for c in &tape.calls {
        *by_id.entry(c.id.as_str()).or_insert(0) += 1;
    }
    let mut calls: Vec<(String, usize)> = by_id.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
    calls.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out.calls = calls;
    out
}

impl std::fmt::Display for Audit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let w = self.worst();
        // Gates first, labelled: `gate mul` is the count a recursion is priced
        // by (`docs/recursion.md` §2.2).
        writeln!(f, "nodes {} (gate mul {}, linear {}, sq {}, shared {})", self.nodes, self.muls, self.lins, self.sqs, self.shared)?;
        writeln!(
            f,
            "atoms: const {} input {} challenge {} msg {} leaf {} z {}",
            self.atoms.consts, self.atoms.inputs, self.atoms.challenges, self.atoms.msgs, self.atoms.leaves, self.atoms.z_cells
        )?;
        writeln!(
            f,
            "worst degree: total {} (challenge {}, msg {}, z {}, msg+z {}) over {} checks, {} outputs",
            w.total,
            w.challenge,
            w.msg,
            w.z,
            w.msg_z,
            self.checks.len(),
            self.outputs.len()
        )?;
        for (id, n) in &self.calls {
            writeln!(f, "  leaf {id} x{n}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::F128;
    use crate::trace::{Build, Tape};

    fn tape_of(nb: &Build, checks: Vec<NodeId>) -> Tape {
        Tape { dag: nb.dag(), checks, ..Tape::default() }
    }

    /// `Add` takes the maximum degree, `Mul` the sum, and a `Const` is
    /// the only node worth nothing.
    #[test]
    fn degrees_compose_the_obvious_way() {
        let nb = Build::default();
        let c = nb.ch(0);
        let k = nb.c(F128::ONE);
        assert_eq!(audit(&tape_of(&nb, vec![k])).checks[0], Degrees::default());
        assert_eq!(audit(&tape_of(&nb, vec![c])).checks[0].total, 1);

        let sum = nb.add(c, k);
        assert_eq!(audit(&tape_of(&nb, vec![sum])).checks[0].total, 1, "a constant adds no degree");
        let prod = nb.mul(c, k);
        assert_eq!(audit(&tape_of(&nb, vec![prod])).checks[0].total, 1, "nor multiplies it");

        let sq = nb.mul(c, c);
        let d = audit(&tape_of(&nb, vec![sq])).checks[0];
        assert_eq!((d.total, d.challenge), (2, 2), "x·x is degree two in x");

        let cube = nb.mul(sq, c);
        assert_eq!(audit(&tape_of(&nb, vec![cube])).checks[0].total, 3);
    }

    /// Per-class degree isolates its class (everything else a constant), so
    /// `msg` and `z` compare to the compile's bounds (`docs/zk-pads.md` §3.4).
    #[test]
    fn a_class_degree_ignores_the_other_atoms() {
        let nb = Build::default();
        let ch = nb.ch(0);
        let m = nb.msg(0);
        let z = nb.z(0);
        // ch·ch·m·z
        let e = nb.mul(nb.mul(nb.mul(ch, ch), m), z);
        let d = audit(&tape_of(&nb, vec![e])).checks[0];
        assert_eq!(d.total, 4);
        assert_eq!(d.challenge, 2);
        assert_eq!(d.msg, 1);
        assert_eq!(d.z, 1);
    }

    /// A shared node is counted once and reported as shared: the gate count
    /// is the DAG's with sharing, not its tree expansion.
    #[test]
    fn sharing_is_counted_once() {
        let nb = Build::default();
        let x = nb.ch(0);
        let s = nb.add(x, nb.c(F128::ONE));
        // s appears in both factors: a tree walk would see it twice.
        let e = nb.mul(s, s);
        let a = audit(&tape_of(&nb, vec![e]));
        assert_eq!(a.muls, 1);
        assert_eq!(a.lins, 1);
        assert_eq!(a.atoms.challenges, 1, "one challenge atom, not two");
        assert_eq!(a.atoms.consts, 1);
        assert_eq!(a.nodes, 4, "x, const, add, mul");
        assert_eq!(a.shared, 1, "the sum is the shared wire");
        assert_eq!(a.checks[0].total, 2);
    }

    /// A long chain does not overflow the stack: the walk is iterative.
    #[test]
    fn a_deep_chain_does_not_recurse() {
        let nb = Build::default();
        let mut e = nb.ch(0);
        for i in 1..=4_000u32 {
            e = nb.lin(&[(e, F128::from_u128(i as u128))]);
        }
        let a = audit(&tape_of(&nb, vec![e]));
        assert_eq!(a.lins, 4_000);
        assert_eq!(a.muls, 0, "every scaling is a linear node");
        assert_eq!(a.checks[0].total, 1, "multiplying by constants adds no degree");
    }

    /// The gate count is the products; a product by a constant is a linear
    /// node, a linear row, counted apart (`docs/recursion.md` §2.2).
    #[test]
    fn a_constant_multiplication_is_not_a_gate() {
        let nb = Build::default();
        let x = nb.ch(0);
        let y = nb.ch(1);
        let a = audit(&tape_of(&nb, vec![nb.mul(x, y)]));
        assert_eq!((a.muls, a.lins), (1, 0), "witness times witness");
        let a = audit(&tape_of(&nb, vec![nb.lin(&[(x, F128::from_u128(7))])]));
        assert_eq!((a.muls, a.lins), (0, 1), "witness times constant");
        let e = nb.mul(nb.lin(&[(x, F128::from_u128(7))]), y);
        let a = audit(&tape_of(&nb, vec![e]));
        assert_eq!((a.muls, a.lins), (1, 1));
    }

    /// A `core.linear_map` call's outputs carry the worst degree of its
    /// inputs; it adds no gate, and its outputs are not degree-one atoms.
    #[test]
    fn a_linear_map_call_is_priced_as_linear() {
        let nb = Build::default();
        use crate::trace::{Arg, LeafCall};

        // x·y feeds the map; the map's output is the emitted check.
        let x = nb.ch(0);
        let y = nb.ch(1);
        let prod = nb.mul(x, y);
        let call = LeafCall {
            id: LINEAR_MAP.to_string(),
            param: vec![F128::from_u128(1), F128::from_u128(1)],
            inputs: vec![Arg::Node(prod)],
            outs: 1,
            matrix: Some(0),
        };
        let tape = Tape { calls: vec![call], checks: vec![nb.leaf(0, 0)], matrices: vec![[7u8; 32]], dag: nb.dag(), ..Tape::default() };
        let a = audit(&tape);
        assert_eq!(a.checks[0].total, 2, "the map passes its input's degree through");
        assert_eq!(a.checks[0].challenge, 2);
        assert_eq!(a.muls, 0, "the call is not a gate");
        assert_eq!(a.lins, 0);
        assert_eq!(a.nodes, 1, "the call's inputs are not the census, as for any leaf");

        // Any other id is an opaque atom.
        let mut opaque = tape;
        opaque.calls[0].id = "core.eq_table".to_string();
        let b = audit(&opaque);
        assert_eq!(b.checks[0].total, 1, "an ordinary leaf output is an atom");
    }

    /// Maps compose: a map fed by a map is still linear, and a span
    /// argument names the earlier call as surely as a node does.
    #[test]
    fn linear_maps_compose_through_a_span() {
        let nb = Build::default();
        use crate::trace::{Arg, LeafCall};

        let z = nb.z(0);
        let m = nb.msg(0);
        let prod = nb.mul(z, m);
        let map = |inputs| LeafCall { id: LINEAR_MAP.to_string(), param: vec![F128::from_u128(2), F128::from_u128(2)], inputs, outs: 2, matrix: Some(0) };
        let tape = Tape {
            calls: vec![map(vec![Arg::Node(prod), Arg::Node(prod)]), map(vec![Arg::Span { call: 0, from: 0, to: 2 }])],
            checks: vec![nb.leaf(1, 1)],
            matrices: vec![[7u8; 32]],
            dag: nb.dag(),
            ..Tape::default()
        };
        let a = audit(&tape);
        assert_eq!((a.checks[0].total, a.checks[0].msg, a.checks[0].z), (2, 1, 1));
        assert_eq!(a.muls, 0, "neither call is a gate");
        assert!(a.hidden_degree_bounds().is_ok(), "a linear map does not raise the zk-IOP degrees");
    }

    /// The bounds check reports the first violation rather than a bool.
    #[test]
    fn the_hidden_degree_bounds_name_what_broke_them() {
        let nb = Build::default();
        let z = nb.z(0);
        let ok = audit(&tape_of(&nb, vec![z]));
        assert!(ok.hidden_degree_bounds().is_ok());

        let z2 = nb.mul(z, z);
        let bad = audit(&tape_of(&nb, vec![z2]));
        let err = bad.hidden_degree_bounds().expect_err("z² is degree 2 in z");
        assert!(err.contains("z cells"), "{err}");

        let m = nb.msg(0);
        let m3 = nb.mul(nb.mul(m, m), m);
        let bad = audit(&tape_of(&nb, vec![m3]));
        let err = bad.hidden_degree_bounds().expect_err("y³ is degree 3 in messages");
        assert!(err.contains("messages"), "{err}");

        // y² and z each within its own bound, the product not.
        let zyy = nb.mul(nb.mul(m, m), nb.z(0));
        let bad = audit(&tape_of(&nb, vec![zyy]));
        assert_eq!((bad.checks[0].msg, bad.checks[0].z, bad.checks[0].msg_z), (2, 1, 3));
        let err = bad.hidden_degree_bounds().expect_err("z·y² is degree 3 in messages and z together");
        assert!(err.contains("together"), "{err}");
        let zy_plus_yy = nb.add(nb.mul(m, nb.z(0)), nb.mul(m, m));
        assert!(audit(&tape_of(&nb, vec![zy_plus_yy])).hidden_degree_bounds().is_ok(), "z·y + y² is the gate form's");
    }

    /// **Clear reads multiply freely**: a `ReadClear` element carries no
    /// pad, so a product of two clear elements with a padded one is degree 1
    /// in `y`; a true value is of class `msg`.
    #[test]
    fn clear_reads_multiply_freely() {
        let nb = Build::default();
        let tape = |events: Vec<Event>, check: NodeId| Tape { dag: nb.dag(), msgs: 3, checks: vec![check], ..Tape::default() }.scheduled(&events);
        let (m0, m1, m2) = (nb.msg(0), nb.msg(1), nb.msg(2));
        let prod = nb.mul(nb.mul(m0, m1), m2);
        let clear = audit(&tape(vec![Event::ReadClear { tag: 0x0C, arity: 2 }, Event::ReadMsg { tag: 0x0C, arity: 1 }], prod));
        assert_eq!(clear.checks[0].msg, 1, "clear × clear × padded");
        assert!(clear.hidden_degree_bounds().is_ok());
        let padded = audit(&tape(vec![Event::ReadMsg { tag: 0x0C, arity: 3 }], prod));
        assert_eq!(padded.checks[0].msg, 3);
        assert_eq!(padded.hidden_degree_bounds(), Err("check 0: degree 3 in messages, bound is 2".into()));
        let truth = audit(&tape(vec![Event::ReadMsg { tag: 0x0C, arity: 2 }], nb.mul(nb.truth(1), m1)));
        assert_eq!(truth.checks[0].msg, 2, "a true value is of class msg");
    }
}
