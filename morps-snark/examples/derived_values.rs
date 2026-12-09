//! **The derived-values audit's mechanical pass:** reads recorded verifier tapes and asks,
//! of every element the prover sends and every leaf output, what binds it.
//!
//! ```text
//! cargo run --release -p morps-snark --example derived_values -- <out-dir>
//! ```
//!
//! Tapes: every `"bytes"` in `python/fixtures/*.json`, every
//! `python/fixtures/proofs/*.morpsa` and `python/fixtures/clear/*.morpsa`,
//! and the fixed points S and S₂ through their keygen cache. For each one:
//!
//! - **reach** (a): which sink classes (check, relation, output, an
//!   output-less leaf) an element's value reaches through the DAG.
//! - **influence** (b): the element moved by two random deltas at a random
//!   assignment; which of the sinks it reaches structurally actually move.
//! - **constant directions**: per interval between squeezes, the tangent
//!   Jacobian of all sinks in that interval's elements, at three samples of
//!   the challenges drawn after it. A direction `u` whose effect is the same
//!   at all three is one a later challenge does not test: the signature of
//!   the ring-switch break. Triage is by hand (the document).
//!
//! Leaves are opaque: a leaf's value is a fixed random function of its
//! inputs, so (b) sees any dependence through one, and an element whose
//! tangent reaches one is reported "opaque" for the Jacobian.

#![allow(clippy::disallowed_methods, reason = "a test/example/bench crate: the truncating zip is allowed (clippy.toml)")]

use morps_artifact::mode::Pads;
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::fmt::Write as _;

use morps_core::testing::SplitMix;
use morps_core::testing::tamper::tag_name;
use morps_core::trace::{Arg, Event, Node, NodeId, Tape};
use morps_core::{F128, artifact};
use morps_snark::recursion::cache;
use morps_snark::recursion::chain::first;
use morps_snark::recursion::setup::ProverSetup;

#[derive(Clone, Copy, Debug)]
enum Op {
    Const(F128),
    /// An atom: its value comes from the assignment.
    Atom,
    /// A linear node: its terms in `Flat::lins`.
    Lin(u32),
    Mul(u32, u32),
    Sq(u32),
    Frob(u32, u32),
    Leaf {
        call: u32,
        out: u32,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
enum AtomId {
    Input(u32),
    Chal(u32),
    Msg(u32),
    Z(u32),
    Truth(u32),
}

/// The tape as flat arrays in topological order.
struct Flat {
    ops: Vec<Op>,
    lins: Vec<Vec<(u32, F128)>>,
    atoms: Vec<(AtomId, u32)>,
    /// For each call: the node ids of its inputs (spans expanded).
    call_args: Vec<Vec<u32>>,
    leaf_node: HashMap<(u32, u32), u32>,
    users: Vec<Vec<u32>>,
    /// For a call that is a vector MLE: `(l, len)`.
    vector_mle: Vec<Option<(usize, usize)>>,
}

fn sem_of(c: &morps_core::trace::LeafCall) -> Option<(usize, usize)> {
    if c.id == "level.sent_mle" || c.id == "level.coeff_mle" {
        let p = |i: usize| c.param[i].to_u128() as usize;
        return Some((p(0), p(1)));
    }
    None
}

/// A tape node's id in [`Flat`]: the same.
fn ix(n: NodeId) -> u32 {
    n.index() as u32
}

impl Flat {
    /// The tape's nodes by their own ids, then a leaf node for every call
    /// output the tape names none for.
    fn of(t: &Tape) -> Self {
        let dag = &t.dag;
        let mut f = Flat {
            ops: vec![],
            lins: vec![],
            atoms: vec![],
            call_args: vec![vec![]; t.calls.len()],
            leaf_node: HashMap::new(),
            users: vec![],
            vector_mle: t.calls.iter().map(sem_of).collect(),
        };
        let none = (AtomId::Input(u32::MAX), 0);
        for (id, n) in dag.iter() {
            let (op, atom) = match n {
                Node::Const(c) => (Op::Const(dag.value(c)), none),
                Node::Input(x) => (Op::Atom, (AtomId::Input(x), 1)),
                Node::Challenge(x) => (Op::Atom, (AtomId::Chal(x), 1)),
                Node::Msg(x) => (Op::Atom, (AtomId::Msg(x), 1)),
                Node::Z(x) => (Op::Atom, (AtomId::Z(x), 1)),
                Node::Truth(x) => (Op::Atom, (AtomId::Truth(x), 1)),
                Node::Leaf { call, out } => {
                    f.leaf_node.insert((call, out), ix(id));
                    (Op::Leaf { call, out }, none)
                }
                Node::Lin(t) => {
                    f.lins.push(dag.terms(t).iter().map(|&(x, c)| (ix(x), dag.value(c))).collect());
                    (Op::Lin(f.lins.len() as u32 - 1), none)
                }
                Node::Mul(a, b) => (Op::Mul(ix(a), ix(b)), none),
                Node::Sq(a) => (Op::Sq(ix(a)), none),
                Node::Frob(a, k) => (Op::Frob(ix(a), k), none),
            };
            f.ops.push(op);
            f.atoms.push(atom);
        }
        for (ci, c) in t.calls.iter().enumerate() {
            let mut args = vec![];
            for a in &c.inputs {
                match a {
                    Arg::Node(n) => args.push(ix(*n)),
                    Arg::Span { call, from, to } => {
                        for o in *from..*to {
                            args.push(f.leaf(*call, o));
                        }
                    }
                }
            }
            f.call_args[ci] = args;
        }
        // Make every output of every call a node, so a call's unread outputs
        // are visible.
        for (ci, c) in t.calls.iter().enumerate() {
            for o in 0..c.outs {
                f.leaf(ci as u32, o);
            }
        }

        let mut users = vec![vec![]; f.ops.len()];
        for (i, op) in f.ops.iter().enumerate() {
            let i = i as u32;
            match *op {
                Op::Lin(l) => f.lins[l as usize].iter().for_each(|&(a, _)| users[a as usize].push(i)),
                Op::Mul(a, b) => {
                    users[a as usize].push(i);
                    users[b as usize].push(i);
                }
                Op::Sq(a) | Op::Frob(a, _) => users[a as usize].push(i),
                Op::Leaf { call, .. } => {
                    for &a in &f.call_args[call as usize] {
                        users[a as usize].push(i);
                    }
                }
                _ => {}
            }
        }
        f.users = users;
        f
    }

    /// The node of output `out` of call `call`, made when the tape has none.
    fn leaf(&mut self, call: u32, out: u32) -> u32 {
        if let Some(&i) = self.leaf_node.get(&(call, out)) {
            return i;
        }
        let i = self.ops.len() as u32;
        self.ops.push(Op::Leaf { call, out });
        self.atoms.push((AtomId::Input(u32::MAX), 0));
        self.leaf_node.insert((call, out), i);
        i
    }

    fn is_atom(&self, n: usize) -> Option<AtomId> {
        match self.ops[n] {
            Op::Atom => Some(self.atoms[n].0),
            _ => None,
        }
    }
}

// A random function of a call's inputs, per output.
fn leaf_value(call: u32, out: u32, salt: F128, inputs: impl Iterator<Item = F128>) -> F128 {
    let c = F128::new(0x9e3779b97f4a7c15 ^ call as u64, 0xd1b54a32d192ed03 ^ out as u64);
    let mut h = salt + c;
    for x in inputs {
        h = h * (x + c) + salt;
    }
    h
}

struct Eval {
    vals: Vec<F128>,
    salt: F128,
}

fn eval(f: &Flat, base_atoms: &HashMap<AtomId, F128>, salt: F128) -> Eval {
    let mut v = vec![F128::ZERO; f.ops.len()];
    for n in 0..f.ops.len() {
        v[n] = match f.ops[n] {
            Op::Const(c) => c,
            Op::Atom => base_atoms[&f.atoms[n].0],
            Op::Lin(l) => f.lins[l as usize].iter().fold(F128::ZERO, |acc, &(a, c)| acc + c * v[a as usize]),
            Op::Mul(a, b) => v[a as usize] * v[b as usize],
            Op::Sq(a) => v[a as usize].square(),
            Op::Frob(a, k) => v[a as usize].frobenius(k),
            Op::Leaf { call, out } => leaf_value(call, out, salt, f.call_args[call as usize].iter().map(|&a| v[a as usize])),
        };
    }
    Eval { vals: v, salt }
}

/// The nodes that change when `seeds` move, with their new values.
fn perturb(f: &Flat, e: &Eval, seeds: &[(u32, F128)]) -> HashMap<u32, F128> {
    let mut new: HashMap<u32, F128> = seeds.iter().copied().collect();
    let mut heap: BinaryHeap<std::cmp::Reverse<u32>> = BinaryHeap::new();
    let mut queued = std::collections::HashSet::new();
    for (s, _) in seeds {
        for &u in &f.users[*s as usize] {
            if queued.insert(u) {
                heap.push(std::cmp::Reverse(u));
            }
        }
    }
    let val = |new: &HashMap<u32, F128>, a: u32| *new.get(&a).unwrap_or(&e.vals[a as usize]);
    while let Some(std::cmp::Reverse(n)) = heap.pop() {
        let v = match f.ops[n as usize] {
            Op::Lin(l) => f.lins[l as usize].iter().fold(F128::ZERO, |acc, &(a, c)| acc + c * val(&new, a)),
            Op::Mul(a, b) => val(&new, a) * val(&new, b),
            Op::Sq(a) => val(&new, a).square(),
            Op::Frob(a, k) => val(&new, a).frobenius(k),
            Op::Leaf { call, out } => leaf_value(call, out, e.salt, f.call_args[call as usize].iter().map(|&a| val(&new, a))),
            _ => unreachable!(),
        };
        if v == e.vals[n as usize] {
            new.remove(&n);
            continue;
        }
        new.insert(n, v);
        for &u in &f.users[n as usize] {
            if queued.insert(u) {
                heap.push(std::cmp::Reverse(u));
            }
        }
    }
    new
}

/// Tangents: `seeds` carry tangent 1; products by the chain rule, squares and
/// Frobenius tangent zero (flagged). A tangent reaching a leaf stops there and
/// flags opaque.
struct Tangent {
    d: HashMap<u32, F128>,
    opaque_leaf: bool,
    through_sq: bool,
}

/// The tangent of a `level.sent_mle`/`level.coeff_mle` output: L-linear in
/// its vector, at the `l` coordinates after it (`morps_snark::system`).
/// `None` for any other leaf or when a point coordinate moved.
fn vector_mle(f: &Flat, e: &Eval, call: u32, d: &HashMap<u32, F128>) -> Option<F128> {
    let sem = f.vector_mle[call as usize]?;
    let args = &f.call_args[call as usize];
    let (v, point) = args.split_at(sem.1);
    if point.iter().any(|a| d.contains_key(a)) {
        return None;
    }
    let mut eq = vec![F128::ONE];
    for &a in point.iter().take(sem.0) {
        let r = e.vals[a as usize];
        let mut next = vec![F128::ZERO; eq.len() * 2];
        for (i, x) in eq.iter().enumerate() {
            next[i] = *x * (r + F128::ONE);
            next[i + eq.len()] = *x * r;
        }
        eq = next;
    }
    let mut acc = F128::ZERO;
    for (i, a) in v.iter().enumerate() {
        if let Some(t) = d.get(a) {
            acc += *t * eq[i];
        }
    }
    Some(acc)
}

fn tangent(f: &Flat, e: &Eval, seed: u32) -> Tangent {
    let mut d: HashMap<u32, F128> = HashMap::new();
    d.insert(seed, F128::ONE);
    let mut heap: BinaryHeap<std::cmp::Reverse<u32>> = BinaryHeap::new();
    let mut queued = std::collections::HashSet::new();
    for &u in &f.users[seed as usize] {
        if queued.insert(u) {
            heap.push(std::cmp::Reverse(u));
        }
    }
    let (mut opaque, mut sq) = (false, false);
    while let Some(std::cmp::Reverse(n)) = heap.pop() {
        let g = |x: u32, d: &HashMap<u32, F128>| *d.get(&x).unwrap_or(&F128::ZERO);
        let t = match f.ops[n as usize] {
            Op::Lin(l) => f.lins[l as usize].iter().fold(F128::ZERO, |acc, &(a, c)| acc + c * g(a, &d)),
            Op::Mul(a, b) => g(a, &d) * e.vals[b as usize] + e.vals[a as usize] * g(b, &d),
            Op::Sq(_) | Op::Frob(..) => {
                sq = true;
                F128::ZERO
            }
            Op::Leaf { call, .. } => match vector_mle(f, e, call, &d) {
                Some(t) => t,
                None => {
                    opaque = true;
                    F128::ZERO
                }
            },
            _ => unreachable!(),
        };
        if t.is_zero() {
            continue;
        }
        d.insert(n, t);
        for &u in &f.users[n as usize] {
            if queued.insert(u) {
                heap.push(std::cmp::Reverse(u));
            }
        }
    }
    Tangent { d, opaque_leaf: opaque, through_sq: sq }
}

// Kernel of an m×k matrix over F128; returns a basis.
fn kernel(mut m: Vec<Vec<F128>>, k: usize) -> Vec<Vec<F128>> {
    let mut pivots: Vec<(usize, usize)> = vec![];
    let mut row = 0;
    for col in 0..k {
        let Some(p) = (row..m.len()).find(|&r| !m[r][col].is_zero()) else { continue };
        m.swap(row, p);
        let inv = m[row][col].inv();
        for x in m[row].iter_mut() {
            *x *= inv;
        }
        let pr = m[row].clone();
        for (r, rowv) in m.iter_mut().enumerate() {
            if r != row && !rowv[col].is_zero() {
                let c = rowv[col];
                for (x, y) in rowv.iter_mut().zip(&pr) {
                    *x += c * *y;
                }
            }
        }
        pivots.push((row, col));
        row += 1;
        if row == m.len() {
            break;
        }
    }
    let piv_cols: std::collections::HashSet<usize> = pivots.iter().map(|p| p.1).collect();
    let mut basis = vec![];
    for free in (0..k).filter(|c| !piv_cols.contains(c)) {
        let mut v = vec![F128::ZERO; k];
        v[free] = F128::ONE;
        for &(r, c) in &pivots {
            v[c] = m[r][free];
        }
        basis.push(v);
    }
    basis
}

struct Sinks {
    /// (node, kind, ordinal)
    list: Vec<(u32, &'static str, u32)>,
}

fn sinks(t: &Tape) -> Sinks {
    let id = |n: &NodeId| ix(*n);
    let mut list = vec![];
    for (i, c) in t.checks.iter().enumerate() {
        list.push((id(c), "check", i as u32));
    }
    for (i, r) in t.relations.iter().enumerate() {
        for n in r.nodes() {
            list.push((id(&n), "relation", i as u32));
        }
    }
    for (i, o) in t.outputs.iter().enumerate() {
        list.push((id(o), "output", i as u32));
    }
    Sinks { list }
}

fn atom_table(t: &Tape) -> (Vec<(usize, u8, bool)>, Vec<usize>) {
    // msgs: (event pos, tag, clear); chals: pos.
    let (mut msgs, mut chals) = (vec![], vec![]);
    for (p, e) in t.schedule().iter().enumerate() {
        match *e {
            Event::ReadMsg { tag, arity } => (0..arity).for_each(|_| msgs.push((p, tag, false))),
            Event::ReadClear { tag, arity } => (0..arity).for_each(|_| msgs.push((p, tag, true))),
            Event::Squeeze => chals.push(p),
        }
    }
    (msgs, chals)
}

fn analyse(name: &str, t: &Tape, out: &mut String) {
    let mut f = Flat::of(t);
    let (msgs, chals) = atom_table(t);
    assert_eq!(msgs.len() as u32, t.msgs, "{name}: msg table");
    let node_of_msg: HashMap<u32, u32> = (0..f.ops.len())
        .filter_map(|n| match f.is_atom(n) {
            Some(AtomId::Msg(m)) => Some((m, n as u32)),
            _ => None,
        })
        .collect();

    let s = sinks(t);
    // output-less leaves are sinks of their inputs: handled in reach below.

    // (a) structural reach, by class: 1 check, 2 relation, 4 output, 8 sinkless leaf.
    let mut reach = vec![0u8; f.ops.len()];
    for &(n, k, _) in &s.list {
        reach[n as usize] |= match k {
            "check" => 1,
            "relation" => 2,
            _ => 4,
        };
    }
    for (ci, c) in t.calls.iter().enumerate() {
        if c.outs == 0 {
            for &a in &f.call_args[ci] {
                reach[a as usize] |= 8;
            }
        }
    }
    for n in (0..f.ops.len()).rev() {
        let r = reach[n];
        if r == 0 {
            continue;
        }
        match f.ops[n] {
            Op::Lin(l) => f.lins[l as usize].iter().for_each(|&(a, _)| reach[a as usize] |= r),
            Op::Mul(a, b) => {
                reach[a as usize] |= r;
                reach[b as usize] |= r;
            }
            Op::Sq(a) | Op::Frob(a, _) => reach[a as usize] |= r,
            Op::Leaf { call, .. } => {
                for &a in &f.call_args[call as usize] {
                    reach[a as usize] |= r;
                }
            }
            _ => {}
        }
    }

    let tag_str = |m: u32| -> String { format!("{}{}", tag_name(msgs[m as usize].1), if msgs[m as usize].2 { "(clear)" } else { "" }) };

    let nops = f.ops.len();
    let _ = writeln!(
        out,
        "\n## {name}\nnodes {nops}  msgs {}  challenges {}  inputs {}  z {}  calls {}  checks {}  relations {}  outputs {}",
        t.msgs,
        t.challenges,
        t.inputs,
        t.z_cells,
        t.calls.len(),
        t.checks.len(),
        t.relations.len(),
        t.outputs.len()
    );

    // (a) dead elements: an element absent from the DAG is dead too.
    let mut dead: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    let mut reached_by_tag: BTreeMap<String, usize> = BTreeMap::new();
    for m in 0..t.msgs {
        let r = node_of_msg.get(&m).map_or(0, |&n| reach[n as usize]);
        if r == 0 {
            dead.entry(tag_str(m)).or_default().push(m);
        } else {
            *reached_by_tag.entry(tag_str(m)).or_default() += 1;
        }
    }
    let _ = writeln!(out, "elements reaching a sink, by tag: {reached_by_tag:?}");
    if dead.is_empty() {
        let _ = writeln!(out, "(a) dead elements: none");
    } else {
        for (tag, v) in &dead {
            let _ = writeln!(out, "(a) DEAD element(s) {tag}: {} at msg {:?}", v.len(), &v[..v.len().min(8)]);
        }
    }
    // Leaf outputs and call census.
    let mut leaf_census: BTreeMap<&str, (usize, usize, usize)> = BTreeMap::new();
    let mut msg_dep = vec![false; f.ops.len()];
    let mut chal_dep = vec![false; f.ops.len()];
    let mut in_msg_dep = vec![false; t.calls.len()];
    for n in 0..f.ops.len() {
        let (mut m, mut c) = (false, false);
        match f.ops[n] {
            Op::Atom => match f.atoms[n].0 {
                AtomId::Msg(_) | AtomId::Truth(_) | AtomId::Z(_) => m = true,
                AtomId::Chal(_) => c = true,
                _ => {}
            },
            Op::Lin(l) => {
                m = f.lins[l as usize].iter().any(|&(a, _)| msg_dep[a as usize]);
                c = f.lins[l as usize].iter().any(|&(a, _)| chal_dep[a as usize]);
            }
            Op::Mul(a, b) => {
                m = msg_dep[a as usize] || msg_dep[b as usize];
                c = chal_dep[a as usize] || chal_dep[b as usize];
            }
            Op::Sq(a) | Op::Frob(a, _) => {
                m = msg_dep[a as usize];
                c = chal_dep[a as usize];
            }
            Op::Leaf { call, .. } => {
                for &a in &f.call_args[call as usize] {
                    m |= msg_dep[a as usize];
                    c |= chal_dep[a as usize];
                }
                if m {
                    in_msg_dep[call as usize] = true;
                }
            }
            _ => {}
        }
        msg_dep[n] = m;
        chal_dep[n] = c;
    }
    let mut dead_outs: BTreeMap<&str, usize> = BTreeMap::new();
    for (ci, c) in t.calls.iter().enumerate() {
        let e = leaf_census.entry(c.id.as_str()).or_default();
        e.0 += 1;
        e.1 += in_msg_dep[ci] as usize;
        for o in 0..c.outs {
            let n = f.leaf_node[&(ci as u32, o)];
            if reach[n as usize] == 0 {
                *dead_outs.entry(c.id.as_str()).or_default() += 1;
            }
            e.2 += 1;
        }
    }
    let _ = writeln!(out, "leaf census (calls, calls with msg-derived input, outputs): {leaf_census:?}");
    if dead_outs.is_empty() {
        let _ = writeln!(out, "(a) dead leaf outputs: none");
    } else {
        let _ = writeln!(out, "(a) leaf outputs reaching no sink: {dead_outs:?}");
    }

    // ---- assignment
    let mut rng = SplitMix(0x5eed);
    let mut atoms: HashMap<AtomId, F128> = HashMap::new();
    for n in 0..f.ops.len() {
        if let Some(a) = f.is_atom(n) {
            atoms.entry(a).or_insert_with(|| rng.f128());
        }
    }
    let salt = rng.f128();
    let e = eval(&f, &atoms, salt);

    // (b) numeric influence, two deltas.
    let mut no_influence: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    let mut partial = 0usize;
    let sink_nodes: HashMap<u32, Vec<usize>> = {
        let mut h: HashMap<u32, Vec<usize>> = HashMap::new();
        for (i, (n, _, _)) in s.list.iter().enumerate() {
            h.entry(*n).or_default().push(i);
        }
        h
    };
    let mut sink_hits = vec![0usize; s.list.len()];
    let mut msg_sinks: Vec<u32> = vec![0; t.msgs as usize];
    let mut reaches_check_numeric = vec![false; t.msgs as usize];
    // (later) the same structural reach per (msg, sink) is approximated by
    // reach bits: an element with structural reach and no numeric change is
    // the (b) case.
    for m in 0..t.msgs {
        let Some(&n) = node_of_msg.get(&m) else { continue };
        let mut hit = std::collections::HashSet::new();
        for _ in 0..2 {
            let d = rng.f128();
            let moved = perturb(&f, &e, &[(n, e.vals[n as usize] + d)]);
            for nd in moved.keys() {
                if let Some(ss) = sink_nodes.get(nd) {
                    hit.extend(ss.iter().copied());
                }
            }
        }
        msg_sinks[m as usize] = hit.len() as u32;
        for &h in &hit {
            sink_hits[h] += 1;
            if s.list[h].1 == "check" {
                reaches_check_numeric[m as usize] = true;
            }
        }
        if hit.is_empty() && reach[n as usize] != 0 {
            no_influence.entry(tag_str(m)).or_default().push(m);
        }
        if !hit.is_empty() && reach[n as usize] & 8 != 0 {
            partial += 1;
        }
    }
    let _ = partial;
    if no_influence.is_empty() {
        let _ = writeln!(out, "(b) elements with structural reach and no numeric influence: none");
    } else {
        for (tag, v) in &no_influence {
            let _ = writeln!(out, "(b) ZERO-INFLUENCE {tag}: {} at msg {:?}", v.len(), &v[..v.len().min(8)]);
        }
    }
    let unhit: Vec<_> = s.list.iter().zip(&sink_hits).filter(|(_, h)| **h == 0).map(|(x, _)| (x.1, x.2)).collect();
    let _ = writeln!(out, "sinks no element moves: {} of {} (first: {:?})", unhit.len(), s.list.len(), &unhit[..unhit.len().min(6)]);

    // ---- constant directions
    let intervals: Vec<(usize, usize, Vec<u32>)> = {
        // Elements grouped between consecutive squeezes.
        let mut pts: Vec<usize> = chals.clone();
        pts.push(usize::MAX);
        let mut prev = 0usize;
        let mut res = vec![];
        for p in pts {
            let g: Vec<u32> = (0..t.msgs).filter(|&m| (prev..p).contains(&msgs[m as usize].0)).collect();
            if !g.is_empty() {
                res.push((prev, p, g));
            }
            prev = p;
        }
        res
    };
    let later_chals = |pos: usize| -> Vec<u32> { (0..t.challenges).filter(|&j| chals[j as usize] >= pos).collect() };

    let mut const_hits: Vec<String> = vec![];
    let mut direct = String::new();
    let mut opaque_elems: BTreeMap<String, usize> = BTreeMap::new();
    let mut sq_elems: BTreeMap<String, usize> = BTreeMap::new();
    for (_, _p, g) in &intervals {
        // Skip intervals with no later challenge.
        let later = later_chals(*_p.min(&(usize::MAX - 1)));
        // Enough samples of later challenges to separate every direction:
        // one more than the interval's elements, and a margin. (Degree in a
        // later challenge is what the difference has to expose.)
        let n_samples = g.len() + 5;
        let mut evals = vec![];
        for _ in 0..n_samples {
            let mut a2 = atoms.clone();
            for &j in &later {
                a2.insert(AtomId::Chal(j), rng.f128());
            }
            evals.push(eval(&f, &a2, salt));
        }
        // Jacobian columns.
        let mut cols: Vec<Vec<Vec<F128>>> = vec![];
        let mut usable: Vec<u32> = vec![];
        for &m in g {
            let Some(&n) = node_of_msg.get(&m) else { continue };
            let mut col: Vec<Vec<F128>> = vec![];
            let (mut op, mut sq) = (false, false);
            for e_k in &evals {
                let tg = tangent(&f, e_k, n);
                op |= tg.opaque_leaf;
                sq |= tg.through_sq;
                let mut v = vec![F128::ZERO; s.list.len()];
                for (i, (nd, _, _)) in s.list.iter().enumerate() {
                    if let Some(x) = tg.d.get(nd) {
                        v[i] = *x;
                    }
                }
                col.push(v);
            }
            if op {
                *opaque_elems.entry(tag_str(m)).or_default() += 1;
            }
            if sq {
                *sq_elems.entry(tag_str(m)).or_default() += 1;
            }
            if op || sq {
                continue;
            }
            usable.push(m);
            cols.push(col);
        }
        if usable.is_empty() {
            continue;
        }
        // Rows: (J1−J2) and (J1−J3) on all sinks where anything is nonzero.
        let k = usable.len();
        let mut rows = vec![];
        for sink in 0..s.list.len() {
            for sample in 1..n_samples {
                let r: Vec<F128> = cols.iter().map(|c| c[0][sink] + c[sample][sink]).collect();
                if r.iter().any(|x| !x.is_zero()) {
                    rows.push(r);
                }
            }
        }
        let basis = kernel(rows, k);
        for u in basis {
            // Effect at sample 1 on every sink.
            let mut effect: BTreeMap<&'static str, usize> = BTreeMap::new();
            let mut any = false;
            for sink in 0..s.list.len() {
                let mut acc = F128::ZERO;
                for (uc, col) in u.iter().zip(&cols) {
                    acc += *uc * col[0][sink];
                }
                if !acc.is_zero() {
                    any = true;
                    *effect.entry(s.list[sink].1).or_default() += 1;
                }
            }
            let support: Vec<u32> = (0..k).filter(|&c| !u[c].is_zero()).map(|c| usable[c]).collect();
            let mut tags: BTreeMap<String, usize> = BTreeMap::new();
            for m in &support {
                *tags.entry(tag_str(*m)).or_default() += 1;
            }
            let later_n = later.len();
            const_hits.push(format!(
                "support {} ({:?}) msgs {:?}.. later_challenges {} interval_size {} effect {:?}{}",
                support.len(),
                tags,
                &support[..support.len().min(4)],
                later_n,
                k,
                effect,
                if any { "" } else { " [NO EFFECT ON ANY SINK]" }
            ));
            let mut hit_sinks = vec![];
            for (sink, item) in s.list.iter().enumerate() {
                let acc = (0..k).fold(F128::ZERO, |acc, c| acc + u[c] * cols[c][0][sink]);
                if !acc.is_zero() {
                    hit_sinks.push(format!("{}#{}", item.1, item.2));
                }
            }
            let _ = writeln!(
                direct,
                "  m={:?} tags={:?} coef_ratio={} sinks={:?}",
                support,
                tags.keys(),
                u[..k].iter().filter(|x| !x.is_zero()).count(),
                hit_sinks
            );
        }
    }
    let _ = writeln!(out, "elements reaching a leaf (Jacobian opaque): {opaque_elems:?}\nelements reaching a square/Frobenius: {sq_elems:?}");
    let _ = writeln!(out, "constant directions (later challenges do not move the effect): {}", const_hits.len());
    out.push_str(&direct);
    // The schedule, run-length coded: reads by tag and squeeze counts.
    let mut sched: Vec<(String, usize)> = vec![];
    let mut m = 0usize;
    for ev in &t.schedule() {
        let lab = match ev {
            Event::ReadMsg { tag, arity } => format!("m{}:{}x{}", m, tag_name(*tag), arity),
            Event::ReadClear { tag, arity } => format!("m{}:{}!x{}", m, tag_name(*tag), arity),
            Event::Squeeze => "sq".to_string(),
        };
        if let Event::ReadMsg { arity, .. } | Event::ReadClear { arity, .. } = ev {
            m += *arity as usize;
        }
        let key = lab.split(':').nth(1).unwrap_or(&lab).to_string();
        if sched.last().is_some_and(|(l, _)| l.split(':').nth(1).unwrap_or(l) == key) {
            sched.last_mut().unwrap().1 += 1;
        } else {
            sched.push((lab, 1));
        }
    }
    let _ = writeln!(out, "schedule: {}", sched.iter().map(|(l, n)| format!("{l}*{n}")).collect::<Vec<_>>().join(" "));
    // Aggregate by shape.
    let mut agg: BTreeMap<String, (usize, String)> = BTreeMap::new();
    for h in const_hits {
        let key = h.split(" msgs ").next().unwrap().to_string() + " || " + h.split(" effect ").nth(1).unwrap_or("");
        let e = agg.entry(key).or_insert((0, h.clone()));
        e.0 += 1;
    }
    for (k, (n, ex)) in agg {
        let _ = writeln!(out, "  ×{n}: {k}\n     e.g. {ex}");
    }

    // ---- (c) values derived from messages alone, no challenge, reaching a sink
    let mut msg_only = vec![];
    for n in 0..f.ops.len() {
        let interior = !matches!(f.ops[n], Op::Atom | Op::Const(_));
        if interior && msg_dep[n] && !chal_dep[n] && reach[n] != 0 && !matches!(f.ops[n], Op::Leaf { .. }) {
            // maximal: no user is also msg-only-derived
            let maximal = f.users[n].iter().all(|&u| chal_dep[u as usize] || matches!(f.ops[u as usize], Op::Leaf { .. }));
            if maximal {
                msg_only.push(n);
            }
        }
    }
    let _ = writeln!(out, "(c) maximal message-only derived values (no challenge in support): {}", msg_only.len());
    // Their shape: the tags in the cone and the sink classes they reach.
    let tags_of = |root: usize| -> Vec<String> {
        let (mut seen, mut st) = (std::collections::HashSet::new(), vec![root]);
        let mut tags = std::collections::BTreeSet::new();
        while let Some(n) = st.pop() {
            if !seen.insert(n) {
                continue;
            }
            match f.ops[n] {
                Op::Lin(l) => st.extend(f.lins[l as usize].iter().map(|&(a, _)| a as usize)),
                Op::Mul(a, b) => st.extend([a as usize, b as usize]),
                Op::Sq(a) | Op::Frob(a, _) => st.push(a as usize),
                Op::Leaf { call, .. } => st.extend(f.call_args[call as usize].iter().map(|&a| a as usize)),
                Op::Atom => {
                    if let AtomId::Msg(m) = f.atoms[n].0 {
                        tags.insert(tag_str(m));
                    }
                }
                _ => {}
            }
        }
        tags.into_iter().collect()
    };
    let mut groups: BTreeMap<(Vec<String>, u8), usize> = BTreeMap::new();
    for &n in &msg_only {
        *groups.entry((tags_of(n), reach[n])).or_default() += 1;
    }
    for ((tags, r), c) in &groups {
        let _ = writeln!(
            out,
            "    x{c} reach={r} ({}): {tags:?}",
            ["-", "check", "relation", "check+relation", "output", "check+output", "relation+output", "check+relation+output"][*r as usize & 7]
        );
    }

    // ---- (d) outputs
    let mut by_root: BTreeMap<String, usize> = BTreeMap::new();
    for o in &t.outputs {
        let lab = match t.dag.node(*o) {
            Node::Leaf { call, .. } => format!("leaf:{}", t.calls[call as usize].id),
            Node::Msg(_) => "msg".into(),
            Node::Input(_) => "input".into(),
            Node::Challenge(_) => "challenge".into(),
            Node::Const(_) => "const".into(),
            Node::Lin(_) => "linear".into(),
            Node::Mul(..) => "mul".into(),
            _ => "other".into(),
        };
        *by_root.entry(lab).or_default() += 1;
    }
    let _ = writeln!(out, "(d) outputs by root: {by_root:?}; deferred matrices {}", t.deferred.len());
    let _ = &mut f;
}

fn hex2(b: &str) -> Vec<u8> {
    morps_field::hex::decode(b).expect("hex")
}

fn from_json(path: &std::path::Path) -> Vec<Vec<u8>> {
    let s = std::fs::read_to_string(path).unwrap();
    let mut res = vec![];
    let needle = "\"bytes\":\"";
    let mut i = 0;
    while let Some(p) = s[i..].find(needle) {
        let st = i + p + needle.len();
        let en = st + s[st..].find('"').unwrap();
        res.push(hex2(&s[st..en]));
        i = en;
    }
    res
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out_dir = std::path::PathBuf::from(args.get(1).expect("out dir"));
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let fx = root.join("python/fixtures");
    let mut tapes: Vec<(String, Tape)> = vec![];
    for de in std::fs::read_dir(&fx).unwrap() {
        let p = de.unwrap().path();
        if p.extension().is_some_and(|e| e == "json") {
            for (i, b) in from_json(&p).into_iter().enumerate() {
                if let Ok((t, _)) = artifact::decode_tape(&b) {
                    tapes.push((format!("{}#{i}", p.file_stem().unwrap().to_string_lossy()), t));
                }
            }
        }
    }
    for sub in ["proofs", "clear"] {
        for de in std::fs::read_dir(fx.join(sub)).unwrap() {
            let p = de.unwrap().path();
            if p.extension().is_some_and(|e| e == "morpsa") {
                let b = std::fs::read(&p).unwrap();
                match artifact::decode_tape(&b).or_else(|_| artifact::decode_tape_as(&b, artifact::CLEAR_MAGIC).map(|(t, _, end)| (t, end))) {
                    Ok((t, _)) => tapes.push((format!("{sub}/{}", &p.file_stem().unwrap().to_string_lossy()[..8]), t)),
                    Err(e) => eprintln!("{p:?}: {e}"),
                }
            }
        }
    }
    const LABEL: &[u8] = b"morps-chain";
    let placeholder = [0u8; 32];
    let (k1, _) = cache::keygen::<1, Pads>(LABEL, Default::default());
    let (k2, _) = cache::keygen::<2, Pads>(LABEL, Default::default());
    tapes.push(("S".into(), artifact::decode_tape(&k1.art.bytes).unwrap().0));
    tapes.push(("S2".into(), artifact::decode_tape(&k2.art.bytes).unwrap().0));
    let seed = morps_hash::prg::ProverSeed::pinned(0);
    let setup1 = ProverSetup::<1>::from_key(&k1, LABEL).expect("S's setup");
    let l1 = setup1.first(&Default::default(), seed.child("audit", 0));
    let shape1 = l1.compiled_shape();
    let setup2 = ProverSetup::<2>::from_key(&k2, LABEL).expect("S2's setup");
    let l2 = setup2.first(&Default::default(), seed.child("audit", 1));
    let shape2 = l2.compiled_shape();
    let d0 = first(LABEL, &placeholder);
    let deployed = d0.compiled_shape();
    // What each shape's row rounds and queries are worth (`docs/pcs-interface.md` §9).
    let mut grinds = String::new();
    // Each proof's PCS, as its artifact records it, priced at the deployed
    // slack and target.
    use morps_artifact::security::{DEFAULT_ETA, Proximity, Target, grind_to};
    for (name, pcs) in [("deployed", &d0.case().pcs), ("S", &l1.case().pcs), ("S2", &l2.case().pcs)] {
        let lay = pcs.layout();
        let bits = Proximity::new(lay.codeword_len(), lay.msg_len(), DEFAULT_ETA).expect("a positive radius").fold_round_bits();
        let classes = pcs.security(DEFAULT_ETA).expect("a positive radius");
        let grind = pcs.grind();
        let _ = writeln!(
            grinds,
            "{name}: target {} nu {} fold_round_bits {bits:.3} fold_grind {} query_grind {} queries {} | grind for 100: {} for 120: {} | classes {:?}",
            Target::default().bits(),
            lay.nu(),
            grind.fold,
            grind.query,
            pcs.n_queries(),
            grind_to(100.0, bits),
            grind_to(120.0, bits),
            classes.classes().iter().map(|c| (c.name, c.count, c.total)).collect::<Vec<_>>()
        );
    }
    std::fs::write(out_dir.join("derived_values_shapes.txt"), &grinds).unwrap();
    let hold = (shape1, shape2, deployed);
    let decoded = [&hold.2, &hold.0, &hold.1].map(|s| s.source.tape().expect("the source decodes"));
    let source: [(&str, &Tape); 3] = [("deployed/source", &decoded[0]), ("S/source", &decoded[1]), ("S2/source", &decoded[2])];

    let mut out = String::new();
    let _ = writeln!(out, "# derived_values: {} tapes", tapes.len());
    let tapes: Vec<(&str, &Tape)> = tapes.iter().map(|(n, t)| (n.as_str(), t)).chain(source).collect();
    for (n, t) in tapes {
        eprintln!("{n}: msgs {}", t.msgs);
        analyse(n, t, &mut out);
        std::fs::write(out_dir.join("derived_values.txt"), &out).unwrap();
    }
    eprintln!("done");
}
