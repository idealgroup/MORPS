//! The trace domain: run a verifier once, keep what it did.
//!
//! A run in this [`sym`](crate::sym) domain records the verifier's
//! arithmetic as a [`Tape`]: which challenges were drawn, which message
//! elements read, which [`Leaf`] functions called on what, and which
//! relations emitted, per instance shape (`docs/verifier-artifact.md` §3).
//! [`crate::artifact`] is its serialized form.
//!
//! A [`Traced`] value is concolic: a node and this run's element, so
//! [`Arith::public`] answers, except on anything built from a committed
//! cell ([`Node::Z`]). A matrix-context leaf records a content hash, never
//! the matrix (`docs/verifier-artifact.md` §4a). Each [`Trace`] folds
//! constants and hash-conses its nodes into one [`Dag`], operands first,
//! read by [`NodeId`] (`docs/tape-dag.md` §2–§3); linear nodes are normal
//! (`docs/verifier-artifact-format.md` §4).

use std::cell::RefCell;
use std::rc::Rc;

use crate::F128;
use crate::channel::{MAX_ARITY, Message, PhaseReader, Shape};
use crate::error::{StreamError, VerifyError};
use crate::fxhash::FxHashMap;
use crate::sym::seal::RawSource;
use crate::sym::{Arith, Domain, Fixed, Leaf, PaddedMessage, Ring};
use crate::transcript::Transcript;
use crate::wire::ProofReader;

/// A node of one tape: its index in that tape's [`Dag`], which alone
/// resolves it. A node's operands have lower ids.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(pub(crate) u32);

impl NodeId {
    /// Its position in the tape's node table.
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// A constant's value in its tape's [`Dag`] ([`Dag::value`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ConstId(pub(crate) u32);

/// A linear node's terms in its [`Dag`] ([`Dag::terms`]): where they start
/// and how many.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Terms {
    pub(crate) at: u32,
    pub(crate) len: u32,
}

impl Terms {
    /// How many terms.
    pub fn len(self) -> usize {
        self.len as usize
    }

    /// Whether it has none.
    pub fn is_empty(self) -> bool {
        self.len == 0
    }
}

/// One node of a verifier's arithmetic, recorded folded and hash-consed
/// (`docs/tape-dag.md` §2): a tag and at most two `u32`s, operands by [`NodeId`]; a
/// linear node's terms in its table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Node {
    /// A public constant lifted by `from_f128` (protocol constants,
    /// per-statement parameters, and arithmetic on constants alone, folded). A
    /// `Const` whose value varies across proofs of one shape is the signature
    /// of an escaped precomputation.
    Const(ConstId),
    /// The i-th external input to this run, supplied through [`Trace::input`]
    /// rather than the transcript (an incoming claim, a challenge squeezed
    /// upstream).
    Input(u32),
    /// The j-th challenge squeezed, in transcript order.
    Challenge(u32),
    /// The t-th field element sent, in transcript order (the `t` of
    /// [`Slot::Msg`](crate::sym::Slot::Msg)).
    Msg(u32),
    /// Output `out` of leaf call number `call`.
    Leaf {
        /// Index into [`Tape::calls`].
        call: u32,
        /// Which of that call's outputs.
        out: u32,
    },
    /// The k-th committed cell of the opening's z region
    /// ([`Slot::Z`](crate::sym::Slot::Z)): a value the verifier never sees
    /// (`docs/verifier-artifact.md` §3).
    Z(u32),
    /// `Σ c_i·x_i`, its `(x_i, c_i)` the table's [`Dag::terms`]: every sum and
    /// product by a constant (`docs/verifier-artifact-format.md` §4, kind 15).
    Lin(Terms),
    /// The product of two nodes, neither a constant.
    Mul(NodeId, NodeId),
    /// The square of a node, the Frobenius, linear over F₂: apart from
    /// `Mul(a, a)` so the audit prices it as a linear map (`crate::audit`).
    Sq(NodeId),
    /// `node^(2^k)`, `2 ≤ k ≤ 127`: a chain of squares as the encoding writes
    /// it (`docs/verifier-artifact-format.md` §4). A recording makes squares;
    /// a decoded tape holds this.
    Frob(NodeId, u32),
    /// `Truth(t)`, the true value `x_t + m_t` of the `t`-th field element
    /// sent, its sent value plus its pad: a source tape's hidden element
    /// (`docs/verifier-artifact-format.md` §4). No interpretation gives it a
    /// value (`docs/verifier-artifact.md` §3). A level's tape names none: its pads
    /// are the slots of its relations ([`Relation`]).
    Truth(u32),
}

/// **A tape's dataflow** (`docs/tape-dag.md` §1): its nodes, each
/// after its operands, its constants' values and its linear nodes' terms.
/// [`Dag::push`] is the only way in but the artifact's decoder, which holds
/// its records to the same rules or to its holder's word, so the table is in
/// topological order by construction, and a walk in id order visits every operand before its
/// readers. Equality is the tables' (two recordings of one shape number
/// alike).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Dag {
    pub(crate) nodes: Vec<Node>,
    consts: Vec<F128>,
    pub(crate) terms: Vec<(NodeId, ConstId)>,
}

impl Dag {
    /// Itself, its tables at their lengths: a table kept past its building.
    pub fn shrunk(self) -> Self {
        Self {
            nodes: self.nodes.into_boxed_slice().into_vec(),
            consts: self.consts.into_boxed_slice().into_vec(),
            terms: self.terms.into_boxed_slice().into_vec(),
        }
    }

    /// Append `node`: its id, the next.
    ///
    /// # Panics
    ///
    /// If an operand is not an earlier node, or a constant or a term range
    /// not this table's.
    pub fn push(&mut self, node: Node) -> NodeId {
        let next = self.nodes.len() as u32;
        if let Node::Lin(t) = node {
            assert!((t.at + t.len) as usize <= self.terms.len(), "dag: terms the table lacks");
        }
        assert!(self.operands(node).all(|c| c.0 < next), "dag: an operand at or after its node");
        if let Node::Const(c) = node {
            assert!((c.0 as usize) < self.consts.len(), "dag: a constant the table lacks");
        }
        self.nodes.push(node);
        NodeId(next)
    }

    /// Room for `n` more nodes, `k` more terms and `c` more constants,
    /// exactly: a decoder that read its totals.
    pub fn reserve(&mut self, n: usize, k: usize, c: usize) {
        self.nodes.reserve_exact(n);
        self.terms.reserve_exact(k);
        self.consts.reserve_exact(c);
    }

    /// Append the value `v` to the constants, no node naming it: a pool
    /// entry or a coefficient.
    pub fn push_value(&mut self, v: F128) -> ConstId {
        self.consts.push(v);
        ConstId(self.consts.len() as u32 - 1)
    }

    /// The constant of index `i`, when there is one: a serialization's
    /// reference resolved.
    pub fn const_at(&self, i: u32) -> Option<ConstId> {
        ((i as usize) < self.consts.len()).then_some(ConstId(i))
    }

    /// Append a [`Node::Const`] of value `v`.
    pub fn push_const(&mut self, v: F128) -> NodeId {
        let c = self.push_value(v);
        self.push(Node::Const(c))
    }

    /// Append the linear node of `terms`, as given: a caller that writes them
    /// normal (`docs/verifier-artifact-format.md` §4) writes them ascending and nonzero.
    ///
    /// # Panics
    ///
    /// As [`Self::push`].
    pub fn push_lin(&mut self, terms: impl IntoIterator<Item = (NodeId, ConstId)>) -> NodeId {
        let at = self.terms.len() as u32;
        self.terms.extend(terms);
        let len = self.terms.len() as u32 - at;
        self.push(Node::Lin(Terms { at, len }))
    }

    /// A linear node's terms: each operand and its coefficient's constant.
    pub fn terms(&self, t: Terms) -> &[(NodeId, ConstId)] {
        &self.terms[t.at as usize..][..t.len as usize]
    }

    /// **A node's operands**: a product's two, a linear node's terms' in
    /// term order, a square's or a Frobenius power's one, an atom's none.
    pub fn operands(&self, node: Node) -> impl Iterator<Item = NodeId> + Clone + '_ {
        let (pair, terms): ([Option<NodeId>; 2], &[(NodeId, ConstId)]) = match node {
            Node::Mul(a, b) => ([Some(a), Some(b)], &[]),
            Node::Sq(a) | Node::Frob(a, _) => ([Some(a), None], &[]),
            Node::Lin(t) => ([None, None], self.terms(t)),
            _ => ([None, None], &[]),
        };
        pair.into_iter().flatten().chain(terms.iter().map(|&(x, _)| x))
    }

    /// **This table with its constants a pool** (`docs/verifier-artifact-format.md`
    /// §2.2): every value once, ascending as an integer, each node and
    /// coefficient renamed to its entry.
    pub fn pooled(mut self) -> Dag {
        let mut order: Vec<u32> = (0..self.consts.len() as u32).collect();
        order.sort_unstable_by_key(|&i| self.consts[i as usize].to_u128());
        let (mut pool, mut at) = (Vec::with_capacity(order.len()), vec![0u32; order.len()]);
        for i in order {
            let v = self.consts[i as usize];
            if pool.last() != Some(&v) {
                pool.push(v);
            }
            at[i as usize] = pool.len() as u32 - 1;
        }
        for n in &mut self.nodes {
            if let Node::Const(c) = n {
                *c = ConstId(at[c.0 as usize]);
            }
        }
        for (_, c) in &mut self.terms {
            *c = ConstId(at[c.0 as usize]);
        }
        self.consts = pool;
        self
    }

    /// How many terms its linear nodes hold.
    pub fn n_terms(&self) -> usize {
        self.terms.len()
    }

    /// How many constants it holds.
    pub fn n_consts(&self) -> usize {
        self.consts.len()
    }

    /// Node `node` of `old` pushed here, its operands renamed by `at` and
    /// its constants' values copied.
    pub fn push_from(&mut self, old: &Dag, node: Node, at: impl Fn(NodeId) -> NodeId) -> NodeId {
        match node {
            Node::Const(c) => self.push_const(old.value(c)),
            Node::Lin(t) => {
                let terms: Vec<(NodeId, ConstId)> = old.terms(t).iter().map(|&(x, c)| (at(x), self.push_value(old.value(c)))).collect();
                self.push_lin(terms)
            }
            Node::Mul(a, b) => self.push(Node::Mul(at(a), at(b))),
            Node::Sq(a) => self.push(Node::Sq(at(a))),
            Node::Frob(a, k) => self.push(Node::Frob(at(a), k)),
            atom => self.push(atom),
        }
    }

    /// Node `id`.
    pub fn node(&self, id: NodeId) -> Node {
        self.nodes[id.index()]
    }

    /// The node at position `i`, when there is one: a serialization's
    /// reference resolved.
    pub fn at(&self, i: u32) -> Option<NodeId> {
        ((i as usize) < self.nodes.len()).then_some(NodeId(i))
    }

    /// A constant's value.
    pub fn value(&self, c: ConstId) -> F128 {
        self.consts[c.0 as usize]
    }

    /// Node `id`'s value, when it is a constant.
    pub fn const_value(&self, id: NodeId) -> Option<F128> {
        match self.node(id) {
            Node::Const(c) => Some(self.value(c)),
            _ => None,
        }
    }

    /// The element `t` node `id` reads, when it is `Msg(t)` or `Truth(t)`.
    pub fn element(&self, id: NodeId) -> Option<u32> {
        match self.node(id) {
            Node::Msg(t) | Node::Truth(t) => Some(t),
            _ => None,
        }
    }

    /// How many nodes it holds.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether it holds none.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Every node with its id, operands first.
    pub fn iter(&self) -> impl Iterator<Item = (NodeId, Node)> + Clone + '_ {
        self.nodes.iter().enumerate().map(|(i, &n)| (NodeId(i as u32), n))
    }

    /// **The nodes under `roots`, ascending** (operands first): every node a
    /// root reaches through nodes `stop` does not hold for; `stop`'s own are
    /// neither in it nor descended into.
    pub fn cone(&self, roots: impl IntoIterator<Item = NodeId>, stop: impl Fn(NodeId) -> bool) -> Vec<NodeId> {
        let mut seen = vec![false; self.nodes.len()];
        let mut work: Vec<NodeId> = roots.into_iter().filter(|&r| !stop(r)).collect();
        let mut out = Vec::new();
        while let Some(id) = work.pop() {
            if std::mem::replace(&mut seen[id.index()], true) {
                continue;
            }
            out.push(id);
            work.extend(self.operands(self.node(id)).filter(|&c| !seen[c.index()] && !stop(c)));
        }
        out.sort_unstable();
        out
    }

    /// **Every node's value, by id** (`docs/verifier-artifact-format.md`
    /// §9), in any value ring: one pass in id order, an operation's from its
    /// operands' and an atom's `atom(node, values so far)`, each written once.
    /// A linear node's coefficient other than one is lifted as an atom,
    /// `atom(Node::Const(c), …)`, so a constant enters where every other one
    /// does.
    ///
    /// # Errors
    ///
    /// `atom`'s.
    pub fn values<V: Arith, E>(&self, mut atom: impl FnMut(Node, &[V]) -> Result<V, E>) -> Result<Vec<V>, E> {
        let mut v: Vec<V> = Vec::with_capacity(self.nodes.len());
        for &n in &self.nodes {
            let x = match n {
                Node::Lin(t) => {
                    let mut acc: Option<V> = None;
                    for &(x, c) in self.terms(t) {
                        let term = if self.value(c) == F128::ONE { v[x.index()].clone() } else { atom(Node::Const(c), &v)?.mul(&v[x.index()]) };
                        acc = Some(match acc {
                            None => term,
                            Some(a) => a.add(&term),
                        });
                    }
                    acc.unwrap_or_else(V::zero)
                }
                Node::Mul(a, b) => v[a.index()].mul(&v[b.index()]),
                Node::Sq(a) => v[a.index()].square(),
                Node::Frob(a, k) => v[a.index()].frobenius(k),
                n => atom(n, &v)?,
            };
            v.push(x);
        }
        Ok(v)
    }
}

/// **The test builder**: a hand-built tape's nodes, pushed as written (no
/// folding, no hash-consing), through `&self` so expressions nest. A test
/// writes `b.add(b.msg(0), b.c(f(3)))` and takes the table with
/// [`Build::dag`].
#[cfg(any(test, feature = "testing"))]
#[derive(Debug, Default)]
pub struct Build(RefCell<Dag>);

#[cfg(any(test, feature = "testing"))]
#[allow(missing_docs, reason = "a test builder: each method is the node kind it pushes")]
impl Build {
    /// A builder that appends to `dag`: a test that edits a tape's nodes.
    pub fn on(dag: Dag) -> Self {
        Self(RefCell::new(dag))
    }
    pub fn node(&self, n: Node) -> NodeId {
        self.0.borrow_mut().push(n)
    }
    pub fn c(&self, v: F128) -> NodeId {
        self.0.borrow_mut().push_const(v)
    }
    /// `a + b`, the linear node of two unit terms, as written.
    pub fn add(&self, a: NodeId, b: NodeId) -> NodeId {
        self.lin(&[(a, F128::ONE), (b, F128::ONE)])
    }
    /// `Σ c·x`, as written.
    pub fn lin(&self, terms: &[(NodeId, F128)]) -> NodeId {
        let mut d = self.0.borrow_mut();
        let t: Vec<(NodeId, ConstId)> = terms.iter().map(|&(x, c)| (x, d.push_value(c))).collect();
        d.push_lin(t)
    }
    pub fn mul(&self, a: NodeId, b: NodeId) -> NodeId {
        self.node(Node::Mul(a, b))
    }
    pub fn sq(&self, a: NodeId) -> NodeId {
        self.node(Node::Sq(a))
    }
    pub fn input(&self, i: u32) -> NodeId {
        self.node(Node::Input(i))
    }
    pub fn ch(&self, j: u32) -> NodeId {
        self.node(Node::Challenge(j))
    }
    pub fn msg(&self, t: u32) -> NodeId {
        self.node(Node::Msg(t))
    }
    pub fn leaf(&self, call: u32, out: u32) -> NodeId {
        self.node(Node::Leaf { call, out })
    }
    pub fn z(&self, k: u32) -> NodeId {
        self.node(Node::Z(k))
    }
    pub fn truth(&self, t: u32) -> NodeId {
        self.node(Node::Truth(t))
    }
    /// The nodes built so far.
    pub fn dag(&self) -> Dag {
        self.0.borrow().clone()
    }
}

/// **A hash-consed [`Dag`]** (`docs/tape-dag.md` §2): each node keyed by itself, a
/// product's operands ascending (stored as first built), a product of a
/// node with itself its square, a product by a constant and a sum linear
/// nodes keyed by their normal terms ([`Self::lin`]), a constant by its
/// value. The one hash-cons of a recording and of the compile's `p`
/// program (`docs/verifier-artifact-format.md` §4).
#[derive(Debug, Default)]
pub struct Cons {
    dag: Dag,
    index: FxHashMap<Node, NodeId>,
    consts: FxHashMap<F128, NodeId>,
    values: FxHashMap<F128, ConstId>,
    lins: FxHashMap<Box<[(NodeId, F128)]>, NodeId>,
    /// A linear node's terms as they are made normal, its room kept.
    scratch: Vec<(NodeId, F128)>,
}

impl Cons {
    /// An empty table with room for `nodes` nodes, `lins` of them linear
    /// over `terms` terms in all.
    pub fn with_capacity(nodes: usize, lins: usize, terms: usize) -> Self {
        let mut cons = Self {
            index: FxHashMap::with_capacity_and_hasher(nodes - lins, Default::default()),
            lins: FxHashMap::with_capacity_and_hasher(lins, Default::default()),
            ..Self::default()
        };
        cons.dag.reserve(nodes, terms, 0);
        cons
    }

    /// The table's node equal to `node`, over its earlier nodes: an earlier
    /// one, or `node` pushed. A constant is [`Self::const_node`]'s, a linear
    /// node [`Self::lin`]'s, and a product with a constant operand the
    /// linear node of one term.
    ///
    /// # Panics
    ///
    /// On a [`Node::Lin`] or a [`Node::Const`]: their terms and values are
    /// [`Self::lin`]'s and [`Self::const_node`]'s to key.
    pub fn node(&mut self, node: Node) -> NodeId {
        assert!(!matches!(node, Node::Lin(_) | Node::Const(_)), "cons: a linear node or a constant is keyed by its terms or value");
        if let Node::Mul(a, b) = node {
            match (self.dag.const_value(a), self.dag.const_value(b)) {
                (Some(c), _) => return self.lin(&[(b, c)]),
                (_, Some(c)) => return self.lin(&[(a, c)]),
                _ => {}
            }
        }
        let key = key(node);
        let Cons { dag, index, .. } = self;
        *index.entry(key).or_insert_with(|| dag.push(if matches!(key, Node::Sq(_)) { key } else { node }))
    }

    /// The table's one node of a constant's value.
    pub fn const_node(&mut self, v: F128) -> NodeId {
        let c = self.value(v);
        let Cons { dag, consts, .. } = self;
        *consts.entry(v).or_insert_with(|| dag.push(Node::Const(c)))
    }

    /// The table's one constant of value `v`.
    fn value(&mut self, v: F128) -> ConstId {
        let Cons { dag, values, .. } = self;
        *values.entry(v).or_insert_with(|| dag.push_value(v))
    }

    /// **`terms` over its nodes made normal** (`docs/verifier-artifact-format.md` §4), in place:
    /// equal operands combined, the constant operands one term `(K, 1)` of
    /// their sum, zero terms dropped, ascending by operand; the node they
    /// are when that leaves no term (the constant zero) or one unit term.
    pub fn normalize(&mut self, t: &mut Vec<(NodeId, F128)>) -> Option<NodeId> {
        let (mut constant, dag) = (F128::ZERO, &self.dag);
        t.retain(|&(x, c)| dag.const_value(x).map(|v| constant += c * v).is_none());
        normal(t);
        if !constant.is_zero() {
            let k = self.const_node(constant);
            t.insert(t.partition_point(|&(x, _)| x < k), (k, F128::ONE));
        }
        match t[..] {
            [] => Some(self.const_node(F128::ZERO)),
            [(x, c)] if c == F128::ONE => Some(x),
            _ => None,
        }
    }

    /// **The table's node of `Σ c·x`** over its earlier nodes, its terms
    /// made normal first ([`Self::normalize`]).
    pub fn lin(&mut self, terms: &[(NodeId, F128)]) -> NodeId {
        let mut t = std::mem::take(&mut self.scratch);
        t.clear();
        t.extend_from_slice(terms);
        let id = match self.normalize(&mut t) {
            Some(id) => id,
            None => {
                // The unit terms first, then the weighted, each ascending:
                // the record's two runs (`docs/verifier-artifact-format.md` §4).
                t.sort_unstable_by_key(|&(x, c)| (c != F128::ONE, x));
                match self.lins.get(&t[..]) {
                    Some(&id) => id,
                    None => {
                        let terms: Vec<(NodeId, ConstId)> = t.iter().map(|&(x, c)| (x, self.value(c))).collect();
                        let id = self.dag.push_lin(terms);
                        self.lins.insert(t[..].into(), id);
                        id
                    }
                }
            }
        };
        self.scratch = t;
        id
    }

    /// The table's node keyed `node` (not a linear node or a constant), if
    /// it holds one; nothing is made.
    pub fn find(&self, node: Node) -> Option<NodeId> {
        self.index.get(&key(node)).copied()
    }

    /// The table's constant node of value `v`, if it holds one.
    pub fn find_const(&self, v: F128) -> Option<NodeId> {
        self.consts.get(&v).copied()
    }

    /// The table's linear node of exactly `terms` (normal: distinct
    /// operands, no constant but one `(K, 1)`, no zero), if it holds one;
    /// `terms` is left in the key's order.
    pub fn find_lin(&self, terms: &mut [(NodeId, F128)]) -> Option<NodeId> {
        terms.sort_unstable_by_key(|&(x, c)| (c != F128::ONE, x));
        self.lins.get(&terms[..]).copied()
    }

    /// **Node `id` no longer found by its key**, its record kept: a node made
    /// again over other operands (`artifact`'s step 2b), so the key a new
    /// node shares with it makes a new node. A constant stays keyed.
    pub fn forget(&mut self, id: NodeId) {
        match self.dag.node(id) {
            Node::Const(_) => {}
            Node::Lin(t) => {
                let mut key = std::mem::take(&mut self.scratch);
                key.clear();
                key.extend(self.dag.terms(t).iter().map(|&(x, c)| (x, self.dag.value(c))));
                if self.lins.get(&key[..]) == Some(&id) {
                    self.lins.remove(&key[..]);
                }
                self.scratch = key;
            }
            node => {
                let key = key(node);
                if self.index.get(&key) == Some(&id) {
                    self.index.remove(&key);
                }
            }
        }
    }

    /// The nodes so far.
    pub fn dag(&self) -> &Dag {
        &self.dag
    }

    /// Every `Truth(t)` node made `Msg(t)` in place, in the table and its
    /// key ([`Trace::into_sent`]).
    ///
    /// # Errors
    ///
    /// [`ReadAsBoth`] if the table already holds `Msg(t)` for such a `t`:
    /// the two would be one node.
    fn read_as_sent(&mut self) -> Result<(), ReadAsBoth> {
        for i in 0..self.dag.nodes.len() {
            let Node::Truth(t) = self.dag.nodes[i] else { continue };
            if self.index.contains_key(&Node::Msg(t)) {
                return Err(ReadAsBoth { element: t });
            }
            let id = self.index.remove(&Node::Truth(t)).expect("an atom is keyed");
            self.index.insert(Node::Msg(t), id);
            self.dag.nodes[i] = Node::Msg(t);
        }
        Ok(())
    }

    /// The nodes, the keys dropped.
    pub fn into_dag(self) -> Dag {
        self.dag
    }
}

/// A node's key in a [`Cons`]: a product's operands ascending, a product of
/// a node with itself its square.
fn key(node: Node) -> Node {
    match node {
        Node::Mul(a, b) if a == b => Node::Sq(a),
        Node::Mul(a, b) => Node::Mul(a.min(b), a.max(b)),
        n => n,
    }
}

/// `terms` made normal but for constants: sorted by operand, equal operands
/// combined, zero coefficients dropped. Over any operand: a tape's nodes, or
/// a parent's columns (`morps_snark::wiring::padded`).
pub fn normal<K: Ord + Copy>(terms: &mut Vec<(K, F128)>) {
    terms.sort_unstable_by_key(|&(x, _)| x);
    let mut out = 0;
    for i in 0..terms.len() {
        if out > 0 && terms[out - 1].0 == terms[i].0 {
            let c = terms[i].1;
            terms[out - 1].1 += c;
        } else {
            terms[out] = terms[i];
            out += 1;
        }
    }
    terms.truncate(out);
    terms.retain(|&(_, c)| !c.is_zero());
}

/// A handle on one recording's table, shared by the [`Trace`] and every
/// value it hands out; `None` once its tape is taken ([`Trace::take_tape`]),
/// when a value of it refuses.
#[derive(Clone)]
struct Table(Rc<RefCell<Option<Rec>>>);

/// One recording's nodes and its formulas' gates.
#[derive(Default)]
struct Rec {
    cons: Cons,
    /// Every formula's products, normalised once a recording
    /// ([`record_formula`]).
    gates: crate::forms::Prods,
    /// Each gate's product node, as a form's key.
    keys: Vec<crate::forms::Key>,
}

impl Default for Table {
    fn default() -> Self {
        Self(Rc::new(RefCell::new(Some(Rec::default()))))
    }
}

impl std::fmt::Debug for Table {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Table({:?} nodes)", self.0.borrow().as_ref().map(|c| c.cons.dag.len()))
    }
}

impl Table {
    /// `f` on the table.
    ///
    /// # Panics
    ///
    /// If its tape is taken: a value that outlived its recording.
    fn with<T>(&self, f: impl FnOnce(&mut Cons) -> T) -> T {
        self.with_rec(|r| f(&mut r.cons))
    }

    /// `f` on the recording, its gates with it.
    ///
    /// # Panics
    ///
    /// As [`Self::with`].
    fn with_rec<T>(&self, f: impl FnOnce(&mut Rec) -> T) -> T {
        f(self.0.borrow_mut().as_mut().expect("trace: a value of a recording whose tape was taken"))
    }

    /// The recording's one node equal to `node` ([`Cons::node`]).
    fn atom(&self, node: Node) -> NodeId {
        self.with(|t| t.node(node))
    }

    /// The recording's one linear node of `terms` ([`Cons::lin`]).
    fn lin(&self, terms: &[(NodeId, F128)]) -> NodeId {
        self.with(|t| t.lin(terms))
    }

    /// The node of `v`, a value of this recording or a constant.
    ///
    /// # Panics
    ///
    /// If `v` belongs to another recording.
    fn id(&self, v: &Traced) -> NodeId {
        match &v.origin {
            Origin::Constant => self.with(|t| t.const_node(v.val)),
            Origin::Recorded(t, id) => {
                assert!(Rc::ptr_eq(&t.0, &self.0), "trace: values of two recordings combined");
                *id
            }
        }
    }

    /// The nodes recorded; the table refuses every value of it from here.
    fn take(&self) -> Dag {
        self.0.borrow_mut().take().expect("trace: a value of a recording whose tape was taken").cons.into_dag()
    }
}

/// Where a traced value comes from, and so which table records what is
/// built from it.
#[derive(Clone, Debug)]
enum Origin {
    /// A constant: it belongs to no recording, and arithmetic on
    /// constants alone folds without a table.
    Constant,
    /// A node of the recording that owns this table.
    Recorded(Table, NodeId),
}

/// A value in the trace domain: the node, and this run's concrete value
/// riding along so `public()` can answer (`docs/tape-dag.md` §2).
#[derive(Clone, Debug)]
pub struct Traced {
    val: F128,
    /// Built from a committed cell: `val` is meaningless and `public()`
    /// refuses.
    secret: bool,
    /// The recording and node this value is, if it is not a constant.
    origin: Origin,
}

impl Traced {
    /// Atom `node` of the recording that owns `table`.
    fn atom(node: Node, val: F128, table: &Table) -> Self {
        Self { val, secret: false, origin: Origin::Recorded(table.clone(), table.atom(node)) }
    }

    /// A committed cell or a pad: an atom whose value no run knows.
    fn secret(node: Node, table: &Table) -> Self {
        Self { val: F128::ZERO, secret: true, origin: Origin::Recorded(table.clone(), table.atom(node)) }
    }

    /// The constant this value is, when it is one.
    pub fn constant(&self) -> Option<F128> {
        matches!(self.origin, Origin::Constant).then_some(self.val)
    }

    /// Its node, when it is not a constant.
    fn node(&self) -> Option<Node> {
        match &self.origin {
            Origin::Constant => None,
            Origin::Recorded(t, id) => Some(t.with(|c| c.dag.node(*id))),
        }
    }

    /// The element `t` this value reads, when it is `Msg(t)` or `Truth(t)`
    /// ([`Dag::element`]).
    ///
    /// # Panics
    ///
    /// If its recording's tape is taken.
    pub fn element(&self) -> Option<u32> {
        match &self.origin {
            Origin::Constant => None,
            Origin::Recorded(t, id) => t.with(|c| c.dag.element(*id)),
        }
    }

    /// The table of `self` or `rhs`, at least one not a constant.
    ///
    /// # Panics
    ///
    /// If both are constants.
    fn table<'t>(&'t self, rhs: &'t Self) -> &'t Table {
        match (&self.origin, &rhs.origin) {
            (Origin::Recorded(t, _), _) | (Origin::Constant, Origin::Recorded(t, _)) => t,
            (Origin::Constant, Origin::Constant) => unreachable!("an operation on constants alone is folded"),
        }
    }

    /// Record `self · rhs` in the table they share (neither a constant).
    ///
    /// # Panics
    ///
    /// If the two belong to different recordings, or to one whose tape is
    /// taken.
    fn record_mul(&self, rhs: &Self, val: F128) -> Self {
        let table = self.table(rhs);
        let (a, b) = (table.id(self), table.id(rhs));
        Self { val, secret: self.secret || rhs.secret, origin: Origin::Recorded(table.clone(), table.atom(Node::Mul(a, b))) }
    }

    /// Record `c·self + d·rhs` as one linear node of the table they share.
    ///
    /// # Panics
    ///
    /// As [`Self::record_mul`].
    fn record_lin(&self, c: F128, rhs: &Self, d: F128, val: F128) -> Self {
        let table = self.table(rhs);
        let terms = [(table.id(self), c), (table.id(rhs), d)];
        let take = if d.is_zero() { &terms[..1] } else { &terms[..] };
        Self { val, secret: self.secret || rhs.secret, origin: Origin::Recorded(table.clone(), table.lin(take)) }
    }

    /// This run's concrete value: what the `Native` verifier computed here.
    pub fn value(&self) -> F128 {
        self.val
    }
}

impl Default for Traced {
    fn default() -> Self {
        Self::from_f128(F128::ZERO)
    }
}

/// The arithmetic records folded and hash-consed (`docs/tape-dag.md` §2).
impl Arith for Traced {
    fn zero() -> Self {
        Self::from_f128(F128::ZERO)
    }
    fn one() -> Self {
        Self::from_f128(F128::ONE)
    }
    fn add(&self, rhs: &Self) -> Self {
        match (self.constant(), rhs.constant()) {
            (Some(a), Some(b)) => Self::from_f128(a + b),
            (Some(a), _) if a == F128::ZERO => rhs.clone(),
            (_, Some(b)) if b == F128::ZERO => self.clone(),
            _ => self.record_lin(F128::ONE, rhs, F128::ONE, self.val + rhs.val),
        }
    }
    fn mul(&self, rhs: &Self) -> Self {
        let (a, b) = (self.constant(), rhs.constant());
        match (a, b) {
            (Some(a), Some(b)) => Self::from_f128(a * b),
            _ if a == Some(F128::ZERO) || b == Some(F128::ZERO) => Self::from_f128(F128::ZERO),
            (Some(a), _) if a == F128::ONE => rhs.clone(),
            (Some(a), _) => rhs.record_lin(a, rhs, F128::ZERO, self.val * rhs.val),
            (_, Some(b)) => self.record_lin(b, self, F128::ZERO, self.val * rhs.val),
            _ => self.record_mul(rhs, self.val * rhs.val),
        }
    }
    fn square(&self) -> Self {
        match self.constant() {
            Some(a) => Self::from_f128(a.square()),
            None => self.record_mul(self, self.val.square()),
        }
    }
    /// Always false: zero-ness of a traced value is a fact about one run, and
    /// answering from `val` would let value-dependent structure into the tape.
    /// Structural questions belong to the tape, not to one run's values.
    fn is_zero(&self) -> bool {
        false
    }
    /// The concolic answer, unless the value depends on a committed cell.
    fn public(&self) -> Option<F128> {
        (!self.secret).then_some(self.val)
    }
}

impl Ring for Traced {
    fn from_f128(v: F128) -> Self {
        Self { val: v, secret: false, origin: Origin::Constant }
    }
}

/// One argument of a leaf call. A span says "outputs `from..to` of an
/// earlier call, in order" once, for tables flowing between adjacent
/// leaves. Recording is canonical: maximal ascending runs of one call's
/// outputs, two or longer, become spans; everything else stays a node, so
/// equal traces give equal tapes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Arg {
    /// One node of the dataflow.
    Node(NodeId),
    /// Outputs `from..to` (half-open) of the earlier call `call`.
    Span {
        /// Index into [`Tape::calls`], strictly earlier than this call.
        call: u32,
        /// First output taken.
        from: u32,
        /// One past the last output taken.
        to: u32,
    },
}

/// One recorded [`Source::leaf`](crate::sym::Source::leaf) call: the registry name, the arguments,
/// and the output count. The leaf's context is not recorded (`docs/verifier-artifact.md` §4a).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeafCall {
    /// The registry name ([`Leaf::id`]); owned, since a decoded artifact
    /// carries names the binary never spelled.
    pub id: String,
    /// The instance's protocol constants ([`Leaf::param`]), what
    /// distinguishes two calls of one id.
    pub param: Vec<F128>,
    /// The arguments, in the leaf's input order.
    pub inputs: Vec<Arg>,
    /// How many outputs the call produced.
    pub outs: u32,
    /// Index into [`Tape::matrices`] when the leaf declared a matrix context
    /// ([`Leaf::matrix`]).
    pub matrix: Option<u32>,
}

impl LeafCall {
    /// Its input count: one a node argument, `to − from` a span.
    pub fn n_inputs(&self) -> usize {
        self.inputs
            .iter()
            .map(|a| match a {
                Arg::Node(_) => 1,
                Arg::Span { from, to, .. } => to.saturating_sub(*from) as usize,
            })
            .sum()
    }
}

/// Compress a call's inputs into arguments (the canonical scan [`Arg`]
/// describes).
fn args_of(inputs: &[Traced], table: &Table) -> Vec<Arg> {
    let mut args = Vec::new();
    let mut i = 0;
    while i < inputs.len() {
        if let Some(Node::Leaf { call: c0, out: o0 }) = inputs[i].node() {
            let mut j = i + 1;
            let mut next = o0 + 1;
            while j < inputs.len() {
                match inputs[j].node() {
                    Some(Node::Leaf { call, out }) if call == c0 && out == next => {
                        next += 1;
                        j += 1;
                    }
                    _ => break,
                }
            }
            if j - i >= 2 {
                args.push(Arg::Span { call: c0, from: o0, to: next });
                i = j;
                continue;
            }
        }
        args.push(Arg::Node(table.id(&inputs[i])));
        i += 1;
    }
    args
}

/// One step of a tape's transcript schedule ([`Tape::schedule`]): a
/// tag-framed read or a squeeze. Their interleaving is the Fiat–Shamir
/// schedule, which the tape's node order states (a read at its first
/// element's `Msg` or `Truth` node, a squeeze at its `Challenge` node); a
/// tape holds each with its node ([`Tape::events`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// Read one message of this kind from the proof and absorb it,
    /// tag-framed; it claims the next `arity` message slots.
    ReadMsg {
        /// The kind's framing tag ([`crate::channel::Tag::is_protocol_tag`]).
        tag: u8,
        /// Field elements in the message.
        arity: u8,
    },
    /// The same read for a message that carries no pad: under the padded
    /// meaning its slots are constants of the run. An opening's messages are
    /// read this way (`docs/verifier-artifact-format.md` §3, kind 6); the plain meaning
    /// cannot tell the two apart.
    ReadClear {
        /// The kind's framing tag.
        tag: u8,
        /// Field elements in the message.
        arity: u8,
    },
    /// Squeeze one challenge: the next challenge slot.
    Squeeze,
}

impl Event {
    /// A read's `(tag, arity)`, whichever kind; `None` for a squeeze.
    pub fn read(&self) -> Option<(u8, u8)> {
        match *self {
            Event::ReadMsg { tag, arity } | Event::ReadClear { tag, arity } => Some((tag, arity)),
            Event::Squeeze => None,
        }
    }
}

/// **One relation a level's opening decides**
/// (`docs/verifier-artifact-format.md` §5): the public nodes of
/// `constant + Σ coef·pad[slot] = 0`, linear in its pads by its shape. A
/// term's slot is the element whose pad it is; the slots ascend.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Relation {
    /// The constant part.
    pub constant: NodeId,
    /// `(slot, coefficient)`, ascending in the slot.
    pub terms: Vec<(u32, NodeId)>,
}

impl Relation {
    /// Its nodes: the constant, then the coefficients in term order.
    pub fn nodes(&self) -> impl Iterator<Item = NodeId> + '_ {
        std::iter::once(self.constant).chain(self.terms.iter().map(|&(_, c)| c))
    }
}

/// What one traced run did: the counters that size it, the transcript
/// schedule, the leaf calls and the emitted relations, over one [`Dag`].
/// **Straight-line** (`docs/verifier-artifact-format.md` §4): a leaf output
/// is numbered after its call's node arguments, a span's call's among them,
/// as a recording makes it and the canonical form keeps it; a run refuses a
/// tape that breaks this ([`crate::interp`]).
/// Equality is field by field, the nodes' numbering included: two
/// recordings of one shape are equal (what the determinism tests compare).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tape {
    /// The nodes every other field names.
    pub dag: Dag,
    /// Field elements read from the proof (= pad slots a padded run of
    /// the same shape claims).
    pub msgs: u32,
    /// Challenges squeezed.
    pub challenges: u32,
    /// External inputs supplied by the caller.
    pub inputs: u32,
    /// Committed z cells the tape names ([`Node::Z`]): one past the
    /// highest index.
    pub z_cells: u32,
    /// **The schedule with its nodes** (`docs/verifier-artifact-format.md`
    /// §3), in transcript order, so ascending by node: each read at the node
    /// of its first element, each squeeze at its challenge's.
    pub events: Vec<(NodeId, Event)>,
    /// The leaf calls, in call order.
    pub calls: Vec<LeafCall>,
    /// Emitted relations, in emit order: each node vanishes.
    pub checks: Vec<NodeId>,
    /// The relations stated to a level's opening ([`Relation`]).
    pub relations: Vec<Relation>,
    /// What the run produces, the claims handed onward (to the PCS, a wrapping
    /// protocol), declared through [`Trace::output`]; an interpreter evaluates
    /// and returns these.
    pub outputs: Vec<NodeId>,
    /// The §6 matrix table: one content hash per matrix the tape's leaves
    /// consume, in first-recorded order, built while recording.
    pub matrices: Vec<[u8; 32]>,
    /// The CART content hashes of the matrices the verifier defers (one
    /// accumulator claim each), in configuration order
    /// (`docs/verifier-artifact-format.md` §6.1): the whole set, called or not,
    /// committed to by the artifact and so by the verifier key.
    pub deferred: Vec<[u8; 32]>,
    /// The query sets ([`crate::query::QuerySet`]), in the order made;
    /// empty on a tape that opens nothing.
    pub query_sets: Vec<crate::query::QuerySet>,
    /// **The committed nodes** (`docs/verifier-artifact-format.md` §4, kinds
    /// 18 and 19), ascending: the products and linear nodes a parent commits
    /// a cell for, a function of the tape a level's producer computes
    /// (`morps_snark::wiring::padded::marks`). Empty on every other tape.
    pub marks: Vec<NodeId>,
}

impl Tape {
    /// Its reads, in transcript order.
    pub fn reads(&self) -> impl Iterator<Item = Event> + Clone + '_ {
        self.events.iter().map(|&(_, e)| e).filter(|e| e.read().is_some())
    }

    /// The content hash of the matrix `call` declares ([`LeafCall::matrix`]),
    /// if it declares one [`Tape::matrices`] holds.
    pub fn matrix_of(&self, call: &LeafCall) -> Option<&[u8; 32]> {
        call.matrix.and_then(|k| self.matrices.get(k as usize))
    }

    /// The node arguments of the leaf calls, in call order (spans skipped).
    pub fn call_nodes(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.calls.iter().flat_map(|c| &c.inputs).filter_map(|a| match *a {
            Arg::Node(n) => Some(n),
            Arg::Span { .. } => None,
        })
    }

    /// The nodes of its relations, in section order.
    pub fn relation_nodes(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.relations.iter().flat_map(Relation::nodes)
    }

    /// **Its transcript atoms** (`docs/verifier-artifact-format.md` §3, §4),
    /// [`Self::events`]: in id order, each with its schedule item. Every one
    /// is a root; a read's other elements are nodes where something reads
    /// them.
    pub fn transcript(&self) -> impl Iterator<Item = (NodeId, Event)> + Clone + '_ {
        self.events.iter().copied()
    }

    /// The transcript schedule: [`Self::transcript`]'s items.
    pub fn schedule(&self) -> Vec<Event> {
        self.transcript().map(|(_, e)| e).collect()
    }

    /// **Every node it names**, in the encoding's order
    /// (`docs/verifier-artifact-format.md` §4): the transcript atoms, the
    /// relations (a level's `pcs.p_hat` reads them), the call arguments, the
    /// checks, the outputs.
    pub fn roots(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.transcript().map(|(id, _)| id).chain(self.named())
    }

    /// [`Self::roots`] but the transcript atoms: the nodes its fields name.
    pub fn named(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.relation_nodes().chain(self.call_nodes()).chain(self.checks.iter().copied()).chain(self.outputs.iter().copied())
    }

    /// **The tape over a new table**: the nodes its roots reach, in order,
    /// renumbered; the nodes no root reaches are dropped.
    pub fn compact(mut self) -> Tape {
        let roots: Vec<NodeId> = self.roots().collect();
        let old = std::mem::take(&mut self.dag);
        let mut at = vec![NodeId(u32::MAX); old.len()];
        for id in old.cone(roots, |_| false) {
            at[id.index()] = self.dag.push_from(&old, old.node(id), |c| at[c.index()]);
        }
        self.rename(|r| at[r.index()]);
        self
    }

    /// **The tape with some nodes replaced**: each node in order is what
    /// `f` pushes for it into the new table, or, where `f` answers `None`,
    /// itself over its renamed operands. Every node is kept. Test support.
    #[cfg(any(test, feature = "testing"))]
    pub fn rewrite(mut self, f: impl Fn(Node, &mut Dag) -> Option<NodeId>) -> Tape {
        let old = std::mem::take(&mut self.dag);
        let mut at: Vec<NodeId> = Vec::with_capacity(old.len());
        for (_, n) in old.iter() {
            let id = match f(n, &mut self.dag) {
                Some(id) => id,
                None => self.dag.push_from(&old, n, |c| at[c.index()]),
            };
            at.push(id);
        }
        self.rename(|r| at[r.index()]);
        self
    }

    /// Every root renamed by `at`, the transcript atoms among them.
    pub fn rename(&mut self, at: impl Fn(NodeId) -> NodeId) {
        for (n, _) in &mut self.events {
            *n = at(*n);
        }
        for r in self.roots_mut() {
            *r = at(*r);
        }
    }

    /// [`Self::roots`] but the transcript atoms, which are nodes of their
    /// own, to rename.
    pub(crate) fn roots_mut(&mut self) -> impl Iterator<Item = &mut NodeId> {
        let calls = self.calls.iter_mut().flat_map(|c| &mut c.inputs).filter_map(|a| match a {
            Arg::Node(n) => Some(n),
            Arg::Span { .. } => None,
        });
        let relations = self.relations.iter_mut().flat_map(|r| std::iter::once(&mut r.constant).chain(r.terms.iter_mut().map(|(_, c)| c)));
        relations.chain(calls).chain(&mut self.checks).chain(&mut self.outputs)
    }

    /// **This tape under the schedule `events`**, for a test that writes a
    /// tape by hand: a `Msg` node for each element and a `Challenge` node
    /// for each squeeze, first and in schedule order, its own atoms renamed
    /// to them, and [`Self::reads`] and the counters the schedule's.
    #[cfg(any(test, feature = "testing"))]
    pub fn scheduled(mut self, events: &[Event]) -> Tape {
        let old = std::mem::take(&mut self.dag);
        let (mut msg, mut ch) = (Vec::new(), Vec::new());
        self.events = Vec::with_capacity(events.len());
        for &e in events {
            match e.read() {
                Some((_, a)) => {
                    let first = NodeId(self.dag.len() as u32);
                    (0..a).for_each(|_| msg.push(self.dag.push(Node::Msg(msg.len() as u32))));
                    self.events.push((first, e));
                }
                None => {
                    ch.push(self.dag.push(Node::Challenge(ch.len() as u32)));
                    self.events.push((*ch.last().expect("just pushed"), e));
                }
            }
        }
        let mut at: Vec<NodeId> = Vec::with_capacity(old.len());
        for (_, n) in old.iter() {
            let id = match n {
                Node::Msg(x) if (x as usize) < msg.len() => msg[x as usize],
                Node::Challenge(y) if (y as usize) < ch.len() => ch[y as usize],
                n => self.dag.push_from(&old, n, |c| at[c.index()]),
            };
            at.push(id);
        }
        for r in self.roots_mut() {
            *r = at[r.index()];
        }
        (self.msgs, self.challenges) = (msg.len() as u32, ch.len() as u32);
        self
    }
}

/// Intern a matrix hash into a table, returning its index.
fn intern_matrix(table: &mut Vec<[u8; 32]>, h: Option<[u8; 32]>) -> Option<u32> {
    let h = h?;
    if let Some(i) = table.iter().position(|x| *x == h) {
        return Some(i as u32);
    }
    table.push(h);
    Some(table.len() as u32 - 1)
}

#[cfg(any(test, feature = "testing"))]
thread_local! {
    /// How far the recording on this thread has come: the schedule's reads
    /// and squeezes, and the checks, its tape holds as of the last
    /// sub-protocol it closed or the last squeeze or leaf call its driver
    /// made (`crate::probe`). Exact between sub-protocols; touches nothing a
    /// run computes.
    static PROGRESS: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

/// The phase marks a recording passed ([`with_marks`]): each mark's label
/// and the recording's progress there (`PROGRESS`).
#[cfg(any(test, feature = "testing"))]
pub type Marks = Vec<(&'static str, (usize, usize))>;

#[cfg(any(test, feature = "testing"))]
thread_local! {
    /// The phase marks [`with_marks`] is recording on this thread.
    static MARKS: std::cell::RefCell<Option<Marks>> = const { std::cell::RefCell::new(None) };
}

/// **`f` run with the phase marks it passes recorded**
/// (`crate::probe::mark`): each mark's label and the recording's
/// progress there, on this thread.
#[cfg(any(test, feature = "testing"))]
pub fn with_marks<T>(f: impl FnOnce() -> T) -> (T, Marks) {
    let outer = MARKS.with(|m| m.replace(Some(Vec::new())));
    let out = f();
    (out, MARKS.with(|m| m.replace(outer)).unwrap_or_default())
}

/// `label` recorded with the recording's progress, inside [`with_marks`].
#[cfg(any(test, feature = "testing"))]
pub(crate) fn on_mark(label: &'static str) {
    MARKS.with(|m| {
        if let Some(marks) = m.borrow_mut().as_mut() {
            marks.push((label, PROGRESS.with(|p| p.get())));
        }
    });
}

/// Run it and remember: the [`Domain`] that accumulates a [`Tape`],
/// numbering messages, challenges and leaf calls continuously across the
/// sub-protocols of one transcript. Each recording has its own hash-cons
/// table, shared by every value it hands out (`docs/tape-dag.md` §2).
#[derive(Debug, Default)]
pub struct Trace<R = Sent> {
    tape: Tape,
    table: Table,
    /// This run's concrete value of every atom recorded so far
    /// ([`Self::atom`]): the concolic values, kept by position.
    vals: crate::interp::Atoms<F128>,
    /// The inputs' values, by position.
    inputs: Vec<F128>,
    reading: std::marker::PhantomData<R>,
}

/// **What a recording writes for a padded read** (kind 0, a mode as a type):
/// [`Sent`], the element as read; [`Truth`], a source tape's true value
/// `Truth(t)` (`docs/verifier-artifact-format.md` §3).
pub trait Reading: Default + std::fmt::Debug {
    /// A padded read's atom of element `t`.
    const ATOM: fn(u32) -> Node;
}

/// A padded read is its element as read: `Msg(t)`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Sent;

impl Reading for Sent {
    const ATOM: fn(u32) -> Node = Node::Msg;
}

/// A padded read is its true value: `Truth(t)`, a level's source tape
/// (`docs/zk-pads.md` §3.1).
#[derive(Clone, Copy, Debug, Default)]
pub struct Truth;

impl Reading for Truth {
    const ATOM: fn(u32) -> Node = Node::Truth;
}

/// An atom a recording already holds, by position ([`Trace::atom`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Recorded {
    /// The `t`-th element read.
    Msg(u32),
    /// The `j`-th challenge squeezed.
    Challenge(u32),
    /// The `i`-th input.
    Input(u32),
    /// Output `out` of leaf call `call`.
    Leaf {
        /// The call.
        call: u32,
        /// Its output.
        out: u32,
    },
}

impl Trace {
    /// An empty recording of elements as read. A source tape's is
    /// `Trace::<Truth>::default()`.
    pub fn new() -> Self {
        Self::default()
    }
}

impl<R: Reading> Trace<R> {
    /// Publish how far this recording has come (`progress`, test-only:
    /// a production recording publishes nothing).
    fn note(&self) {
        #[cfg(any(test, feature = "testing"))]
        PROGRESS.with(|p| p.set((self.tape.events.len(), self.tape.checks.len())));
    }

    /// Supply an external input (an incoming claim, an upstream challenge) as
    /// a value the tape names [`Node::Input`] rather than a `Const`.
    pub fn input(&mut self, val: F128) -> Traced {
        let i = self.tape.inputs;
        self.tape.inputs += 1;
        self.inputs.push(val);
        Traced::atom(Node::Input(i), val, &self.table)
    }

    /// **An atom this recording already holds**, as a value of it with its
    /// concrete value: an element read, a challenge squeezed, an input, a
    /// leaf output. For a driver that computes over the run's atoms after
    /// the fact — a compiled tape's `p` program, evaluated over the IOP's
    /// atoms once the IOP is recorded (`docs/zk-pads.md` §3.2, §4.3).
    /// `None` for one not recorded yet.
    pub fn atom(&self, a: Recorded) -> Option<Traced> {
        let val = self.vals.get(a, &self.inputs)?;
        let node = match a {
            Recorded::Msg(t) => Node::Msg(t),
            Recorded::Challenge(j) => Node::Challenge(j),
            Recorded::Input(i) => Node::Input(i),
            Recorded::Leaf { call, out } => Node::Leaf { call, out },
        };
        Some(Traced::atom(node, val, &self.table))
    }

    /// **The concrete values of the atoms recorded so far** (the concolic
    /// values: elements read, challenges, leaf outputs), as an
    /// interpretation of the tape would resolve them
    /// ([`crate::interp::atoms`]). Test support.
    #[cfg(any(test, feature = "testing"))]
    pub fn atoms(&self) -> crate::interp::Atoms<F128> {
        self.vals.clone()
    }

    /// **Drop the relations recorded so far**, returning them: the source
    /// tape's IOP checks, which a compiled tape does not hold — the system
    /// states them (`docs/zk-pads.md` §3.2), so the committed cells only they
    /// named go too. Relations recorded after this are numbered from zero.
    pub fn drop_checks(&mut self) -> Vec<NodeId> {
        let out = std::mem::take(&mut self.tape.checks);
        self.tape.z_cells = 0;
        self.note();
        out
    }

    /// An atom this recording's nodes already name, as a value of it: its
    /// node kept. `None` for an operation or a constant.
    pub(crate) fn value_of_atom(&self, id: NodeId) -> Option<Traced> {
        let a = match self.read(|d| d.node(id)) {
            Node::Msg(t) => Recorded::Msg(t),
            Node::Challenge(j) => Recorded::Challenge(j),
            Node::Input(i) => Recorded::Input(i),
            Node::Leaf { call, out } => Recorded::Leaf { call, out },
            _ => return None,
        };
        self.atom(a)
    }

    /// `f` on the nodes recorded so far, for a pass over the live recording
    /// ([`crate::relate`]), which records between reads.
    pub(crate) fn read<T>(&self, f: impl FnOnce(&Dag) -> T) -> T {
        self.table.with(|t| f(&t.dag))
    }

    /// The node of `v`, a value of this recording or a constant.
    pub(crate) fn id(&self, v: &Traced) -> NodeId {
        self.table.id(v)
    }

    /// State `relation` to the tape: what [`crate::relate::relate`] records.
    pub(crate) fn state(&mut self, relation: Relation) {
        self.tape.relations.push(relation);
    }

    /// Declare a value the run hands onward (the claim a driver returns for
    /// the PCS or a wrapping protocol); an interpreter evaluates outputs in
    /// declaration order.
    pub fn output(&mut self, v: &Traced) {
        self.tape.outputs.push(self.table.id(v));
    }

    /// Declare the matrices the recorded verifier defers, by CART content hash
    /// in configuration order ([`Tape::deferred`]); a level's driver calls this
    /// once.
    pub fn declare(&mut self, deferred: &[[u8; 32]]) {
        self.tape.deferred = deferred.to_vec();
    }

    /// Drain the record, leaving an empty recording with a new table behind
    /// (for a driver holding the domain through a handle it does not own).
    /// The tape holds only the nodes its roots reach ([`Tape::roots`]),
    /// renumbered in order; a value of the old table refuses from here
    /// (`docs/tape-dag.md` §2).
    pub fn take_tape(&mut self) -> Tape {
        self.take_recorded().compact()
    }

    /// [`Self::take_tape`] uncompacted: its table as recorded, the nodes no
    /// root reaches kept, which the canonical form does not read
    /// ([`crate::artifact::Canonical::of`] classifies the roots' cone).
    pub fn take_recorded(&mut self) -> Tape {
        let mut tape = std::mem::take(&mut self.tape);
        tape.dag = std::mem::take(&mut self.table).take();
        self.vals = Default::default();
        self.inputs = Vec::new();
        tape
    }

    /// **The tape so far, its table as recorded** (uncompacted, as
    /// [`Self::take_recorded`]), the recording kept.
    pub fn recorded_tape(&self) -> Tape {
        Tape { dag: self.read(Dag::clone), ..self.tape.clone() }
    }
}

/// **Why a source recording does not continue as a sent one**
/// ([`Trace::into_sent`]): element `element` is in its table both as read
/// (`Msg`) and as its true value (`Truth`), which the renaming would make one
/// node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadAsBoth {
    /// The element.
    pub element: u32,
}

impl Trace<Truth> {
    /// **This source recording continued as a recording of elements as
    /// sent** (`docs/zk-pads.md` §3.5): every `Truth(t)` node is `Msg(t)` in
    /// place, so the table is the one a recording at [`Sent`] of the same
    /// walk makes; its declarations (outputs, deferred matrices) are dropped
    /// for the continuation's own; its checks stay until it drops them
    /// ([`Self::drop_checks`]). The values it handed out stay values of it.
    ///
    /// # Errors
    ///
    /// [`ReadAsBoth`].
    pub fn into_sent(self) -> Result<Trace<Sent>, ReadAsBoth> {
        self.table.with(Cons::read_as_sent)?;
        let Trace { mut tape, table, vals, inputs, .. } = self;
        tape.outputs.clear();
        tape.deferred.clear();
        Ok(Trace { tape, table, vals, inputs, reading: std::marker::PhantomData })
    }
}

/// Leaf `f` called at `inputs` as call `call`, its matrix interned into
/// `matrices`: the call's record, its outputs' values, and the outputs as
/// [`Node::Leaf`] atoms. A leaf's inputs are public in every meaning (the
/// interpreter gates on it), so a secret input is refused at the call.
fn record_leaf(f: &dyn Leaf, inputs: &[Traced], call: u32, matrices: &mut Vec<[u8; 32]>, table: &Table) -> Result<(LeafCall, Vec<F128>, Vec<Traced>), String> {
    let ins =
        inputs.iter().map(|v| v.public().ok_or_else(|| format!("leaf {}: an input depends on a committed cell", f.id()))).collect::<Result<Vec<_>, _>>()?;
    let outs = f.eval(&ins);
    let matrix = intern_matrix(matrices, f.matrix());
    let rec = LeafCall { id: f.id().to_string(), param: f.param(), inputs: args_of(inputs, table), outs: outs.len() as u32, matrix };
    let atoms = outs.iter().enumerate().map(|(k, &val)| Traced::atom(Node::Leaf { call, out: k as u32 }, val, table)).collect();
    Ok((rec, outs, atoms))
}

/// **Formula `f` recorded at `inputs`** (`docs/verifier-artifact-format.md`
/// §4.1): run over forms of the inputs' nodes, every product a gate of the
/// recording's one table ([`crate::forms::Prods`]), each new gate a product
/// node over the linear nodes of its two operands and each output the linear
/// node of its form. A secret input is refused, as [`record_leaf`] refuses
/// one. The nodes are the recorded dataflow's: they follow the formula's
/// operations in order, and no table is iterated to make them.
fn record_formula<F: crate::sym::Formula>(f: &F, inputs: &[Traced], table: &Table) -> Result<Vec<Traced>, String> {
    use crate::forms::{Form, FormOps, Key, ONE_KEY, f_const};
    use morps_field::ZipEq;
    let pubs = inputs
        .iter()
        .map(|v| v.public().ok_or_else(|| format!("formula {}: an input depends on a committed cell", f.name())))
        .collect::<Result<Vec<_>, _>>()?;
    let vals = f.eval(&morps_cart::affine::Native, &pubs);
    let key = |id: NodeId| (u64::from(id.0) + 1) << 8;
    let forms: Vec<Form> = inputs.iter().map(|v| v.constant().map_or_else(|| vec![(key(table.id(v)), F128::ONE)], f_const)).collect();
    // A form's node: one linear node of its terms, each its atom's node
    // squared as its power says, the constant one a constant term; the fold
    // makes a regrouping of it one table (`docs/verifier-artifact-format.md`
    // §4, step 2).
    fn node_of(cons: &mut Cons, form: &[(Key, F128)]) -> NodeId {
        let terms: Vec<(NodeId, F128)> = form
            .iter()
            .map(|&(k, c)| {
                if k == ONE_KEY {
                    return (cons.const_node(F128::ONE), c);
                }
                let mut x = NodeId(((k >> 8) - 1) as u32);
                for _ in 0..k & 0xFF {
                    x = cons.node(Node::Sq(x));
                }
                (x, c)
            })
            .collect();
        cons.lin(&terms)
    }
    let outs = table.with_rec(|rec| {
        let Rec { cons, gates, keys } = rec;
        let cons = RefCell::new(cons);
        let gate = |g: u32, new: bool, lo: &Form, hi: &Form| -> Key {
            if new {
                let c = &mut **cons.borrow_mut();
                let (a, b) = (node_of(c, lo), node_of(c, hi));
                keys.push(key(c.node(Node::Mul(a, b))));
            }
            keys[g as usize]
        };
        let outs = f.eval(&FormOps { prods: RefCell::new(gates), gate: RefCell::new(gate) }, &forms);
        outs.iter().map(|o| crate::forms::f_constant(o).map_or_else(|| Ok(node_of(&mut cons.borrow_mut(), o)), Err)).collect::<Vec<_>>()
    });
    Ok(outs
        .into_iter()
        .zip_eq(vals)
        .map(|(o, val)| match o {
            Ok(id) => Traced { val, secret: false, origin: Origin::Recorded(table.clone(), id) },
            Err(c) => Traced::from_f128(c),
        })
        .collect())
}

impl<R: Reading> crate::sym::seal::Sealed for Trace<R> {}

impl<R: Reading> Domain for Trace<R> {
    type Val = Fixed<Traced>;
    type Src<'a, 'r: 'a> = TraceSource<'a, 'r, R>;

    /// **A query set is recorded, not checked**: its shape checked
    /// ([`crate::query::shape`]) and its record appended. Its root, queries
    /// and message must be runs of reads (or of squeezes) of this recording,
    /// its point and grind challenges challenges, and its nonces the
    /// elements the schedule places them at ([`crate::query::QuerySet::nonces`]).
    fn query_set(&mut self, o: crate::query::Opening<'_, Traced>, _: &mut crate::query::Advice<'_>) -> Result<(), VerifyError> {
        use crate::query::{QuerySet, Target};
        crate::query::shape(o.queries.len(), o.log_domain, o.root.len(), o.rows, o.point.len(), [o.grind, o.fold_grind])?;
        let span = |vals: &[Traced], of| run(vals, of).map(|first| first..first + vals.len() as u32);
        let atoms =
            |vals: &[Traced], of: crate::query::BitsOf| vals.iter().map(|v| span(std::slice::from_ref(v), of).map(|r| r.start)).collect::<Result<Vec<_>, _>>();
        let matrix = intern_matrix(&mut self.tape.matrices, Some(o.code.matrix())).ok_or("query set: a code that names no matrix")?;
        let set = QuerySet {
            root: span(&o.root, crate::query::BitsOf::Msg)?,
            queries: span(&o.queries, crate::query::BitsOf::Challenge)?,
            log_domain: o.log_domain,
            grind: o.grind,
            rows: o.rows,
            salted: o.salted,
            point: atoms(&o.point, crate::query::BitsOf::Challenge)?,
            fold_grind: o.fold_grind,
            target: Target::Code { matrix, message: span(&o.message, crate::query::BitsOf::Msg)? },
        };
        let before = crate::query::before(self.tape.events.iter().map(|&(_, e)| e));
        let placed = set.nonces(&before)?;
        let grinds = if set.fold_grind > 0 { set.point.iter().rev().map(|&c| c + 1).collect() } else { Vec::new() };
        let nonces = (atoms(std::slice::from_ref(&o.nonce), crate::query::BitsOf::Msg)?[0], atoms(&o.fold_nonces, crate::query::BitsOf::Msg)?);
        if nonces != placed || atoms(&o.fold_grinds, crate::query::BitsOf::Challenge)? != grinds {
            return Err("query set: a nonce or a grind challenge not where the schedule places it".into());
        }
        self.tape.query_sets.push(set);
        self.note();
        Ok(())
    }

    fn open<'a, 'r: 'a>(&mut self, sponge: &'a mut Transcript, reader: &'a mut ProofReader<'r>, shape: Shape, var: usize) -> TraceSource<'a, 'r, R> {
        TraceSource {
            chan: PhaseReader::new(sponge, reader, shape, var),
            next_msg: self.tape.msgs,
            next_ch: self.tape.challenges,
            next_call: self.tape.calls.len() as u32,
            table: self.table.clone(),
            events: Vec::new(),
            calls: Vec::new(),
            matrices: Vec::new(),
            checks: Vec::new(),
            vals: Default::default(),
            reading: std::marker::PhantomData,
        }
    }

    fn close(&mut self, src: TraceSource<'_, '_, R>) -> Result<(), VerifyError> {
        self.tape.msgs = src.next_msg;
        self.tape.challenges = src.next_ch;
        self.vals.extend(src.vals);
        src.chan.finalize()?;
        self.tape.events.extend(src.events);
        // A source's matrix indices are local: re-intern them into the tape's
        // table as the calls move over.
        for mut c in src.calls {
            c.matrix = intern_matrix(&mut self.tape.matrices, c.matrix.map(|i| src.matrices[i as usize]));
            self.tape.calls.push(c);
        }
        self.tape.checks.extend(src.checks);
        self.note();
        Ok(())
    }

    /// A driver-level leaf: recorded into the tape directly, sharing the
    /// run's call numbering with the sub-protocol sources.
    fn leaf(&mut self, f: &dyn Leaf, inputs: &[Traced]) -> Result<Vec<Traced>, VerifyError> {
        let (rec, outs, atoms) = record_leaf(f, inputs, self.tape.calls.len() as u32, &mut self.tape.matrices, &self.table)?;
        self.vals.leaves.push(outs);
        self.tape.calls.push(rec);
        self.note();
        Ok(atoms)
    }

    /// A driver-level formula: its nodes, in the recording's one gate table.
    fn formula<F: crate::sym::Formula>(&mut self, f: &F, inputs: &[Traced]) -> Result<Vec<Traced>, VerifyError> {
        Ok(record_formula(f, inputs, &self.table)?)
    }

    /// A public input is named, not baked: the next [`Node::Input`].
    fn input(&mut self, v: F128) -> Traced {
        Trace::input(self, v)
    }

    /// A driver-level squeeze: the next challenge slot, recorded in
    /// the run's sequence alongside the sub-protocols' own.
    fn challenge(&mut self, sponge: &mut Transcript) -> Traced {
        let j = self.tape.challenges;
        self.tape.challenges += 1;
        let c = sponge.challenge();
        self.vals.challenges.push(c);
        let v = Traced::atom(Node::Challenge(j), c, &self.table);
        self.tape.events.push((self.table.atom(Node::Challenge(j)), Event::Squeeze));
        self.note();
        v
    }

    fn z_cell(&mut self, k: u32) -> Result<Traced, VerifyError> {
        self.tape.z_cells = self.tape.z_cells.max(k + 1);
        Ok(Traced::secret(Node::Z(k), &self.table))
    }
}

/// The first index of `vals`, a run of consecutive atoms of kind `of`
/// (read elements or challenges).
fn run(vals: &[Traced], of: crate::query::BitsOf) -> Result<u32, String> {
    use crate::query::BitsOf;
    let at = |v: &Traced| match (v.node()?, of) {
        (Node::Msg(t), BitsOf::Msg) | (Node::Challenge(t), BitsOf::Challenge) => Some(t),
        _ => None,
    };
    let first = vals.first().and_then(at).ok_or("query set: a run of no atom")?;
    if vals.iter().enumerate().any(|(k, v)| at(v) != Some(first + k as u32)) {
        return Err("query set: values that are not a run of the atoms it reads".into());
    }
    Ok(first)
}

/// The recording source: reads a real proof through the same channel as
/// every other domain, hands the relation `Traced` values, and keeps what
/// it saw.
pub struct TraceSource<'a, 'r, R = Sent> {
    chan: PhaseReader<'a, 'r>,
    next_msg: u32,
    next_ch: u32,
    next_call: u32,
    /// The recording's table, for the atoms this source makes.
    table: Table,
    /// The schedule this source made, each event at its node.
    events: Vec<(NodeId, Event)>,
    calls: Vec<LeafCall>,
    /// Local matrix table; `close` re-interns it into the tape's.
    matrices: Vec<[u8; 32]>,
    checks: Vec<NodeId>,
    /// The concrete values of the atoms this source made.
    vals: crate::interp::Atoms<F128>,
    reading: std::marker::PhantomData<R>,
}

impl<R: Reading> TraceSource<'_, '_, R> {
    /// One message read, recorded as `ev`: its slots are `atom` atoms, each
    /// carrying the element as read; the event says what they mean.
    fn read<M: Message>(&mut self, ev: Event, atom: fn(u32) -> Node) -> Result<[Traced; MAX_ARITY], StreamError> {
        let raw = self.chan.elements::<M>()?;
        self.vals.msgs.extend_from_slice(&raw[..M::ARITY]);
        let base = self.next_msg;
        self.next_msg += M::ARITY as u32;
        self.events.push((self.table.atom(atom(base)), ev));
        Ok(std::array::from_fn(|i| if i < M::ARITY { Traced::atom(atom(base + i as u32), raw[i], &self.table) } else { Traced::default() }))
    }
}

impl<R: Reading> RawSource for TraceSource<'_, '_, R> {
    type Raw = Traced;

    /// A padded read, its atoms `R`'s: on a source tape each element's true
    /// value, which as a concolic value is the element as read.
    fn message<M: Message>(&mut self) -> Result<[Traced; MAX_ARITY], StreamError> {
        self.read::<M>(Event::ReadMsg { tag: M::TAG, arity: M::ARITY as u8 }, R::ATOM)
    }

    fn clear_message<M: Message>(&mut self) -> Result<[Traced; MAX_ARITY], StreamError> {
        self.read::<M>(Event::ReadClear { tag: M::TAG, arity: M::ARITY as u8 }, Node::Msg)
    }

    /// Recorded as [`Event::ReadMsg`]: the clear value is the element's `Msg`
    /// atom, its truth [`Node::Truth`], secret as a committed cell is:
    /// [`crate::relate::relate`] writes the truths out of the relations they
    /// reach.
    fn padded_message<M: Message>(&mut self) -> Result<PaddedMessage<Traced>, StreamError> {
        let base = self.next_msg;
        let clear = self.read::<M>(Event::ReadMsg { tag: M::TAG, arity: M::ARITY as u8 }, Node::Msg)?;
        let truth = std::array::from_fn(|i| if i < M::ARITY { Traced::secret(Node::Truth(base + i as u32), &self.table) } else { clear[i].clone() });
        Ok(PaddedMessage { clear, truth })
    }

    fn challenge(&mut self) -> Traced {
        let j = self.next_ch;
        self.next_ch += 1;
        let c = self.chan.challenge();
        self.vals.challenges.push(c);
        let v = Traced::atom(Node::Challenge(j), c, &self.table);
        self.events.push((self.table.atom(Node::Challenge(j)), Event::Squeeze));
        v
    }

    fn emit(&mut self, p: Traced) {
        self.checks.push(self.table.id(&p));
    }

    fn leaf(&mut self, f: &dyn Leaf, inputs: &[Traced]) -> Result<Vec<Traced>, VerifyError> {
        let (rec, outs, atoms) = record_leaf(f, inputs, self.next_call, &mut self.matrices, &self.table)?;
        self.next_call += 1;
        self.vals.leaves.push(outs);
        self.calls.push(rec);
        Ok(atoms)
    }

    fn formula<F: crate::sym::Formula>(&mut self, f: &F, inputs: &[Traced]) -> Result<Vec<Traced>, VerifyError> {
        Ok(record_formula(f, inputs, &self.table)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(v: u128) -> F128 {
        F128::from_u128(v)
    }

    /// A recorded value's node.
    fn id(v: &Traced) -> NodeId {
        let Origin::Recorded(_, id) = v.origin else { panic!("a constant") };
        id
    }

    /// A source recording continues as a sent one with its `Truth(t)` nodes
    /// read as `Msg(t)` in place, keyed again, its declarations dropped; one
    /// that holds both atoms of an element is refused by name.
    #[test]
    fn a_source_recording_continues_as_sent() {
        let mut d = Trace::<Truth>::default();
        let (a, x) = (Traced::atom(Node::Truth(0), f(2), &d.table), d.input(f(3)));
        let p = a.mul(&x);
        d.output(&p);
        let mut s = d.into_sent().expect("no element is read twice");
        assert!(s.tape.outputs.is_empty(), "the source's declarations are dropped");
        let m = Traced::atom(Node::Msg(0), f(2), &s.table);
        assert_eq!(id(&m), id(&a), "Msg(0) is the renamed Truth(0)");
        assert_eq!(id(&m.mul(&x)), id(&p), "what was built over it is the same node");
        s.output(&p);
        assert_eq!(s.take_tape().dag.iter().filter(|(_, n)| matches!(n, Node::Truth(_))).count(), 0);

        let d = Trace::<Truth>::default();
        let _ = (Traced::atom(Node::Truth(4), f(2), &d.table), Traced::atom(Node::Msg(4), f(2), &d.table));
        assert_eq!(d.into_sent().err(), Some(ReadAsBoth { element: 4 }));
    }

    /// Arithmetic on constants alone folds to one constant, and a
    /// product with a constant-only operand is a product by a constant;
    /// the concrete value tracks the field throughout.
    #[test]
    fn constants_fold() {
        let mut d = Trace::new();
        let x = d.input(f(7));
        let (a, b) = (Traced::from_f128(f(3)), Traced::from_f128(f(5)));
        let c = a.add(&b).mul(&a).square();
        let want = ((f(3) + f(5)) * f(3)).square();
        assert_eq!(c.constant(), Some(want));
        let s = c.mul(&x);
        assert_eq!(s.value(), want * f(7));
        let Some(Node::Lin(t)) = s.node() else { panic!("a scaling") };
        let terms = d.read(|g| g.terms(t).iter().map(|&(x, k)| (g.node(x), g.value(k))).collect::<Vec<_>>());
        assert_eq!(terms, [(Node::Input(0), want)], "a product by a constant is a linear node of one term");
        // The identities: nothing is recorded for them.
        assert_eq!(id(&x.add(&Traced::zero())), id(&x));
        assert_eq!(id(&Traced::one().mul(&x)), id(&x));
        assert_eq!(x.mul(&Traced::zero()).constant(), Some(F128::ZERO));
    }

    /// An equal node is the same node — in either operand order for the
    /// commutative operations — and one table's constant is one node.
    #[test]
    fn equal_nodes_are_one_node() {
        let mut d = Trace::new();
        let (x, y) = (d.input(f(2)), d.input(f(3)));
        assert_eq!(id(&x.mul(&y)), id(&y.mul(&x)));
        assert_eq!(id(&x.add(&y)), id(&y.add(&x)));
        assert_eq!(id(&x.square()), id(&x.square()));
        assert_eq!(id(&x.mul(&x)), id(&x.square()), "x·x is the square");
        assert_ne!(id(&x.mul(&y)), id(&x.add(&y)));
        let (p, q) = (x.add(&Traced::from_f128(f(9))), y.add(&Traced::from_f128(f(9))));
        let (Some(Node::Lin(s1)), Some(Node::Lin(s2))) = (p.node(), q.node()) else { panic!("not sums") };
        let k = |t| d.read(|g| g.terms(t).iter().map(|&(x, _)| x).find(|&x| g.const_value(x).is_some()));
        assert_eq!(k(s1), k(s2), "one node per constant value");
        assert_eq!(x.add(&x).constant(), None);
        let twice = id(&x.add(&x));
        assert_eq!(d.read(|g| g.const_value(twice)), Some(F128::ZERO), "x + x is the constant zero");
        assert_eq!(id(&d.z_cell(1).unwrap()), id(&d.z_cell(1).unwrap()));
    }

    /// **A taken tape holds only what its roots reach**, renumbered in
    /// order, and a value of it refuses from then on: recording into the
    /// old table would be an orphan's nodes.
    #[test]
    fn a_taken_tape_is_compact_and_its_values_refuse() {
        let mut d = Trace::new();
        let (x, y) = (d.input(f(2)), d.input(f(3)));
        let _dead = x.mul(&y).add(&x);
        d.output(&x.add(&y));
        let tape = d.take_tape();
        let want = Build::default();
        let sum = want.add(want.input(0), want.input(1));
        assert_eq!((tape.dag, tape.outputs), (want.dag(), vec![sum]));
        let stale = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| x.mul(&y)));
        assert!(stale.is_err(), "two values of a taken tape recorded into an orphan table");
        let fresh = d.input(f(5));
        let mixed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| fresh.add(&x)));
        assert!(mixed.is_err(), "a stale value combined with the new recording's");
    }

    /// The table is the recording's: two traces in one thread share no
    /// node, and combining their values is refused.
    #[test]
    fn each_trace_has_its_own_table() {
        let (mut d1, mut d2) = (Trace::new(), Trace::new());
        let (x1, x2) = (d1.input(f(2)), d2.input(f(2)));
        let (Origin::Recorded(t1, _), Origin::Recorded(t2, _)) = (&x1.origin, &x2.origin) else { panic!("recorded") };
        assert!(!Rc::ptr_eq(&t1.0, &t2.0));
        let mixed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| x1.mul(&x2)));
        assert!(mixed.is_err(), "values of two recordings combined");
    }

    /// `public()` answers on every traced value (the concolic concession),
    /// while `is_zero` stays structural.
    #[test]
    fn public_answers_and_is_zero_does_not() {
        let z = Traced::from_f128(F128::ZERO);
        assert_eq!(z.public(), Some(F128::ZERO));
        assert!(!Arith::is_zero(&z), "zero-ness of a run is not a tape fact");
    }

    /// A committed cell is secret, and secrecy is contagious: `public()`
    /// refuses on anything built from one, and a leaf fed such a value
    /// is refused at the call.
    #[test]
    fn committed_cells_are_secret_and_refuse_to_escape() {
        let mut d = Trace::new();
        let z = d.z_cell(3).unwrap();
        assert_eq!(z.public(), None);
        let mixed = Traced::from_f128(f(5)).mul(&z).add(&Traced::from_f128(f(1)));
        assert!(mixed.secret);
        assert_eq!(mixed.public(), None);
        assert_eq!(z.node(), Some(Node::Z(3)));
        assert_eq!(d.tape.z_cells, 4, "one past the highest cell named");
        let err = d.leaf(&crate::sym::LinearMap::new(vec![vec![F128::ONE]], [0; 32]).unwrap(), &[mixed]).unwrap_err();
        assert!(matches!(&err, VerifyError::Setup(s) if s.contains("committed cell")), "{err}");
    }

    /// A test formula: the eq table of a point, each entry times the first
    /// input plus one, then the table's sum squared.
    struct EqSum;

    impl crate::sym::Formula for EqSum {
        fn name(&self) -> &'static str {
            "test.eq_sum"
        }
        fn eval<R: Clone, O: morps_cart::affine::Ops<R>>(&self, o: &O, ins: &[R]) -> Vec<R> {
            let t = crate::mle::eq_table_scaled_in(o, ins, o.one());
            let first = o.add(&ins[0], &o.one());
            let mut out: Vec<R> = t.iter().map(|e| o.mul(e, &first)).collect();
            let sum = t.iter().fold(o.zero(), |a, e| o.add(&a, e));
            out.push(o.square(&sum));
            out
        }
    }

    /// **A formula recorded is the formula evaluated**: its outputs' nodes
    /// run over the tape give its value at the field, at the inputs the run
    /// read and at others, its products each one gate however often the
    /// formula asks for them; a secret input is refused at the call.
    #[test]
    fn a_recorded_formula_is_its_evaluation() {
        use crate::sym::{Domain, Formula};
        let mut d = Trace::new();
        let xs: Vec<Traced> = (0..3).map(|k| d.input(f(0x51 + k))).collect();
        let mut with_const = xs.clone();
        with_const.push(Traced::from_f128(f(9)));
        let outs = d.formula(&EqSum, &xs).unwrap();
        let again = d.formula(&EqSum, &xs).unwrap();
        assert!(
            outs.iter().zip(&again).all(|(a, b)| a.constant().map_or_else(|| id(a) == id(b), |c| b.constant() == Some(c))),
            "the gates of one recording are made once"
        );
        assert_eq!(outs.last().and_then(Traced::constant), Some(F128::ONE), "the eq table sums to one, a constant");
        let consts = d.formula(&EqSum, &with_const).unwrap();
        for o in outs.iter().chain(&consts) {
            d.output(o);
        }
        let native = |ins: &[F128]| EqSum.eval(&morps_cart::affine::Native, ins);
        let at = |ins: &[F128]| native(ins).into_iter().chain(native(&[ins, &[f(9)]].concat())).collect::<Vec<_>>();
        let vals: Vec<F128> = outs.iter().chain(&consts).map(Traced::value).collect();
        assert_eq!(vals, at(&[f(0x51), f(0x52), f(0x53)]), "the riding values are the evaluation's");
        let tape = d.take_tape();
        for ins in [[f(0x51), f(0x52), f(0x53)], [f(2), f(0xFFFF), f(7 << 90)]] {
            let v: Vec<F128> = tape
                .dag
                .values(|n, _| match n {
                    Node::Input(i) => Ok::<_, ()>(ins[i as usize]),
                    Node::Const(c) => Ok(tape.dag.value(c)),
                    _ => Err(()),
                })
                .unwrap();
            assert_eq!(tape.outputs.iter().map(|o| v[o.index()]).collect::<Vec<_>>(), at(&ins));
        }
        let mut d = Trace::new();
        let secret = d.z_cell(0).unwrap();
        let err = d.formula(&EqSum, &[secret]).unwrap_err();
        assert!(matches!(&err, VerifyError::Setup(s) if s.contains("committed cell")), "{err}");
    }

    /// Inputs are named, not baked: two runs supplying different values
    /// through `input` produce identical nodes.
    #[test]
    fn inputs_are_symbolic() {
        let (mut d1, mut d2) = (Trace::new(), Trace::new());
        let (x1, x2) = (d1.input(f(7)), d2.input(f(9)));
        assert_eq!(x1.node(), x2.node());
        assert_ne!(x1.value(), x2.value());
    }
}
