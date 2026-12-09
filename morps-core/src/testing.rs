//! Deterministic generators for **tests, benches and examples only** —
//! never protocol code. The definitions live in [`morps_field::testing`]
//! (the field crate cannot depend on this one); this is the name the rest
//! of the stack imports them by. Each stream is pinned by some proof-byte
//! or trace digest (the field module's header says which): keep every one
//! byte-identical.
//!
//! With the `testing` feature, `meter` is a measurement binary's allocator,
//! clock and phase table, `tamper` the soundness harness, and `fixture` the
//! fixture emitters' toolkit.

pub use morps_field::testing::{SplitMix, Xorshift, rand_point_hi_first, rand_point_lo_first};

// Its CPU time and peak resident set are `getrusage`'s, a Unix call; on
// wasm32 it has neither, and its clock is installed (`meter::install_clock`).
#[cfg(all(feature = "testing", any(unix, target_arch = "wasm32")))]
pub mod meter;

#[cfg(any(test, feature = "testing"))]
pub mod tamper;

#[cfg(any(test, feature = "testing"))]
pub mod fixture;

// The test-only trivial PCS (`docs/pcs-interface.md` §1.2).
#[cfg(any(test, feature = "testing"))]
pub mod trivial;

/// `F128::from_u128`: a test's field literal.
pub const fn f(v: u128) -> crate::F128 {
    crate::F128::from_u128(v)
}

/// **A standalone fragment's transcript, its statement bound**: `label`,
/// then `statement`'s `Debug` text, before any challenge, so a value a test
/// hands a fragment is fixed before `λ` as a level's key fixes its own
/// (`docs/transcript.md` §4.1). Both handles open over it
/// ([`crate::channel::Prover::over`], [`crate::channel::Verifier::over`]);
/// the verifier takes the values with [`crate::sym::assume_fixed`].
#[cfg(any(test, feature = "testing"))]
pub fn bound(label: &[u8], statement: &dyn core::fmt::Debug) -> crate::transcript::Transcript {
    let mut t = crate::transcript::Transcript::new(label);
    t.absorb_bytes(format!("{statement:?}").as_bytes());
    t
}

/// **`t` rewritten without changing what it computes, or what it costs**:
/// its reachable nodes recorded in a random topological order (the
/// transcript atoms in theirs, which is the schedule, each before the other
/// atoms of its read's elements), each product's operands and each linear
/// node's terms in a random order, about one linear node of three or more
/// terms in two regrouped (its first two terms a linear node of their own,
/// which the fold takes back), and about one node in four recorded
/// twice, its readers each taking a copy at random (its sharing undone).
/// The canonical form is `t`'s ([`crate::artifact::Canonical`]), the stream
/// `SplitMix(seed)`'s.
#[cfg(any(test, feature = "testing"))]
pub fn neutral_rewrite(mut t: crate::trace::Tape, seed: u64) -> crate::trace::Tape {
    use crate::trace::{Dag, Node, NodeId};
    // Marks name the canonical table's nodes: a rewrite of the dataflow has none.
    t.marks.clear();
    let (old, mut rng) = (&t.dag, SplitMix(seed));
    let cone = old.cone(t.roots(), |_| false);
    let (mut waiting, mut readers) = (vec![0usize; old.len()], vec![Vec::new(); old.len()]);
    for &n in &cone {
        for c in old.operands(old.node(n)) {
            waiting[n.index()] += 1;
            readers[c.index()].push(n);
        }
    }
    // The transcript atoms keep their order: it is the schedule. Every other
    // node naming an element comes after its read's, which it would
    // otherwise take the place of (a read's first element has a `Msg` and a
    // `Truth` atom alike).
    let transcript: Vec<NodeId> = t.transcript().map(|(n, _)| n).collect();
    for w in transcript.windows(2) {
        waiting[w[1].index()] += 1;
        readers[w[0].index()].push(w[1]);
    }
    let reads: Vec<(u32, NodeId)> = transcript.iter().filter_map(|&n| Some((old.element(n)?, n))).collect();
    for &n in &cone {
        let Some(i) = old.element(n).and_then(|x| reads.partition_point(|&(s, _)| s <= x).checked_sub(1)) else { continue };
        let read = reads[i].1;
        if read != n {
            waiting[n.index()] += 1;
            readers[read.index()].push(n);
        }
    }
    let mut ready: Vec<NodeId> = cone.iter().copied().filter(|n| waiting[n.index()] == 0).collect();
    let (mut copies, mut dag) = (vec![Vec::<NodeId>::new(); old.len()], Dag::default());
    while !ready.is_empty() {
        let n = ready.swap_remove(rng.word() as usize % ready.len());
        let (swap, twice, split) = (rng.word() & 1 == 1, rng.word() % 4 == 0, rng.word() & 1 == 1);
        for _ in 0..=usize::from(twice) {
            let mut pick = |c: NodeId| copies[c.index()][rng.word() as usize % copies[c.index()].len()];
            let id = match old.node(n) {
                Node::Const(c) => dag.push_const(old.value(c)),
                Node::Mul(a, b) => {
                    let (a, b) = if swap { (pick(b), pick(a)) } else { (pick(a), pick(b)) };
                    dag.push(Node::Mul(a, b))
                }
                Node::Lin(lt) => {
                    let mut terms: Vec<(NodeId, crate::F128)> = old.terms(lt).iter().map(|&(x, c)| (pick(x), old.value(c))).collect();
                    for i in (1..terms.len()).rev() {
                        terms.swap(i, rng.word() as usize % (i + 1));
                    }
                    if split && terms.len() >= 3 {
                        let inner: Vec<_> = terms.drain(..2).map(|(x, c)| (x, dag.push_value(c))).collect();
                        let inner = dag.push_lin(inner);
                        terms.insert(0, (inner, crate::F128::ONE));
                    }
                    let terms: Vec<_> = terms.into_iter().map(|(x, c)| (x, dag.push_value(c))).collect();
                    dag.push_lin(terms)
                }
                Node::Sq(a) => dag.push(Node::Sq(pick(a))),
                Node::Frob(a, k) => dag.push(Node::Frob(pick(a), k)),
                atom => dag.push(atom),
            };
            copies[n.index()].push(id);
        }
        for &r in &readers[n.index()] {
            waiting[r.index()] -= 1;
            if waiting[r.index()] == 0 {
                ready.push(r);
            }
        }
    }
    // Each root takes its node's first copy.
    t.dag = dag;
    t.rename(|r| copies[r.index()][0]);
    t
}
