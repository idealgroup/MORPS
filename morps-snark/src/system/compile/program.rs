//! The `p` program (`docs/zk-pads.md` §4.3): every public value the
//! system names, computed once, as a hash-consed [`Dag`] over the run's
//! public atoms ([`Cons`]): constants, the source tape's inputs,
//! challenges and leaf outputs, and `λ`, the challenge after the source
//! tape's (`docs/zk-pads.md` §3.2 item 4). A node is named by its index.

use std::collections::{BTreeMap, HashMap};

use morps_core::F128;
use morps_core::trace::{Cons, Dag, Node, NodeId};

/// Where an operation comes from: the source tape's public cone, the
/// `λ` weights' eq table, or the reverse pass (an adjoint times a public
/// factor, or the sum of primitives such a product reads).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    /// A node of the source tape.
    Source,
    /// The eq table of `λ`'s powers, and the powers.
    Lambda,
    /// The reverse pass.
    Pass,
}

/// The `p` program: its nodes in evaluation order, evaluated by
/// [`Dag::values`], and each node's [`Origin`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Program {
    /// The nodes.
    pub dag: Dag,
    /// Each node's [`Origin`].
    pub origin: Vec<Origin>,
}

impl Program {
    /// Node `i`, by its index.
    pub fn id(&self, i: u32) -> NodeId {
        self.dag.at(i).expect("a node of the program")
    }

    /// The products the program spends to compute `targets` (their cone):
    /// multiplications of two non-constant operands, squares not counted
    /// (a parent's squares are linear, `morps_core::audit`).
    #[cfg(any(test, feature = "testing"))]
    pub fn muls_for(&self, targets: impl IntoIterator<Item = u32>) -> usize {
        self.dag.cone(targets.into_iter().map(|i| self.id(i)), |_| false).into_iter().filter(|&i| self.is_product(i)).count()
    }

    /// Whether node `i` is a product (of two non-constant operands, as
    /// every product is).
    #[cfg(any(test, feature = "testing"))]
    pub fn is_product(&self, i: NodeId) -> bool {
        matches!(self.dag.node(i), Node::Mul(..))
    }
}

/// A fixed linear combination of operations, `Σ c_k·op_k`: an adjoint of
/// the reverse pass, a gate's coefficient before layout.
pub(super) type LinComb = BTreeMap<u32, F128>;

/// Add `c·rhs` into `acc`, dropping what cancels.
pub(super) fn add_scaled(acc: &mut LinComb, rhs: &LinComb, c: F128) {
    for (&k, &v) in rhs {
        let e = acc.entry(k).or_insert(F128::ZERO);
        *e += v * c;
        if *e == F128::ZERO {
            acc.remove(&k);
        }
    }
}

/// The program as it is built: hash-consed ([`Cons`]), a node's
/// [`Origin`] the one it is first made with.
#[derive(Default)]
pub(super) struct Builder {
    cons: Cons,
    origin: Vec<Origin>,
    /// The sum operation of a [`LinComb`], once built.
    sums: HashMap<Vec<(u32, F128)>, u32>,
}

impl Builder {
    /// The node `node`, made once.
    pub fn node(&mut self, node: Node, origin: Origin) -> u32 {
        let id = self.cons.node(node);
        self.keep(id, origin)
    }

    /// The constant `v`, made once.
    pub fn const_node(&mut self, v: F128, origin: Origin) -> u32 {
        let id = self.cons.const_node(v);
        self.keep(id, origin)
    }

    /// `a + b`, `Σ c·x`, `a·b` and `a²` over nodes by index.
    pub fn add(&mut self, a: u32, b: u32, origin: Origin) -> u32 {
        self.lin(&[(a, F128::ONE), (b, F128::ONE)], origin)
    }
    pub fn lin(&mut self, terms: &[(u32, F128)], origin: Origin) -> u32 {
        let terms: Vec<(NodeId, F128)> = terms.iter().map(|&(x, c)| (self.id(x), c)).collect();
        let id = self.cons.lin(&terms);
        self.keep(id, origin)
    }
    pub fn mul(&mut self, a: u32, b: u32, origin: Origin) -> u32 {
        self.node(Node::Mul(self.id(a), self.id(b)), origin)
    }
    pub fn sq(&mut self, a: u32, origin: Origin) -> u32 {
        self.node(Node::Sq(self.id(a)), origin)
    }

    fn id(&self, i: u32) -> NodeId {
        self.cons.dag().at(i).expect("a node of the program")
    }

    /// Node `id`'s index, its origin kept when it is new.
    fn keep(&mut self, id: NodeId, origin: Origin) -> u32 {
        if id.index() == self.origin.len() {
            self.origin.push(origin);
        }
        id.index() as u32
    }

    /// The program built, its tables at their lengths: a compile keeps it.
    pub fn program(self) -> Program {
        Program { dag: self.cons.into_dag().shrunk(), origin: self.origin.into_boxed_slice().into_vec() }
    }

    /// One operation holding `Σ c_k·op_k` (sums and products by constants
    /// only, which a parent's linear rows carry).
    fn sum(&mut self, lc: &LinComb) -> u32 {
        let key: Vec<(u32, F128)> = lc.iter().map(|(&k, &c)| (k, c)).collect();
        if let Some(&i) = self.sums.get(&key) {
            return i;
        }
        assert!(!key.is_empty(), "a sum of no terms is never built");
        let i = self.lin(&key, Origin::Pass);
        self.sums.insert(key, i);
        i
    }

    /// `α·P` for an adjoint `α` and a public operation `P`: one product,
    /// a new operation (`docs/zk-pads.md` §4.3). An adjoint of one term
    /// `c·q` multiplies `q` and keeps `c` as the result's coefficient.
    pub fn times(&mut self, alpha: &LinComb, p: u32) -> LinComb {
        if alpha.len() == 1 {
            let (&k, &c) = alpha.iter().next().expect("one term");
            let m = self.mul(k, p, Origin::Pass);
            return LinComb::from([(m, c)]);
        }
        let s = self.sum(alpha);
        let m = self.mul(s, p, Origin::Pass);
        LinComb::from([(m, F128::ONE)])
    }
}
