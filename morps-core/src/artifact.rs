//! The serialized artifact: a [`Tape`] as bytes, and the way back. The
//! normative encoding is `docs/verifier-artifact-format.md`; this module is
//! the reference implementation.
//!
//! - **Determinism.** Encoding is the canonical flattening of the format's
//!   §4, so equal verifiers give equal bytes and one [`hash`], the verifier
//!   key a keyed transcript absorbs after its label (§8).
//! - **Validation on decode.** `decode` admits no artifact it cannot
//!   account for (every reference bounded, operands before their node, the
//!   schedule consistent with the counters), so `crate::interp::run`
//!   executes what it returns without re-checking structure.
//!
//! The hash is the transcript sponge under a dedicated label over the
//! canonical bytes, one absorb run, so its first squeeze is stock SHA3-256
//! (`docs/verifier-artifact-format.md` §8). Changing it is a format-version
//! bump.

use crate::F128;
use crate::bytes::{Need, Reader, Writer, ensure};
use crate::channel::MAX_ARITY;
use crate::trace::{Arg, Cons, ConstId, Dag, Event, LeafCall, Node, NodeId, Relation, Tape, Terms};
use crate::transcript::Transcript;
use morps_field::ZipEq;

/// Format magic and version of a tape-only artifact and of a padded level
/// (`morps_artifact::mode::Pads`, over `Pcs<Hiding>`); bump on any encoding
/// change. A level's artifact carries its level part after the outputs
/// (`docs/verifier-artifact-format.md` §10), exactly when its tape reads a
/// `Cap`: this module encodes and decodes the tape part ([`encode_tape`],
/// [`decode_tape`]), `morps_artifact::artifact` the level part.
pub const MAGIC: [u8; 8] = *b"MORPSA20";

/// The magic of a clear level (`morps_artifact::mode::Clear`, over `Pcs<Plain>`).
pub const CLEAR_MAGIC: [u8; 8] = *b"MORPSC20";

/// Magics of earlier series, refused by name.
const RETIRED: [[u8; 8]; 17] = [
    *b"MORPSA11",
    *b"MORPSA12",
    *b"MORPSC12",
    *b"MORPSA13",
    *b"MORPSC13",
    *b"MORPSA14",
    *b"MORPSC14",
    *b"MORPSA15",
    *b"MORPSC15",
    *b"MORPSA16",
    *b"MORPSC16",
    *b"MORPSA17",
    *b"MORPSC17",
    *b"MORPSA18",
    *b"MORPSC18",
    *b"MORPSA19",
    *b"MORPSC19",
];

/// The largest exponent of a `Frob` node, `2^127`.
const MAX_FROB: u32 = 127;

/// A call with no matrix context, on the wire: a sentinel rather than a
/// presence flag keeps the record fixed-shape.
pub const NO_MATRIX: u32 = u32::MAX;

/// Hash of an artifact's canonical bytes: the verifier key, absorbed right
/// after a run's label ([`Transcript::keyed`]): the transcript sponge under
/// its own label, one absorb run, so stock SHA3-256 of the framed layout
/// (`docs/hash-function.md` §4).
pub fn hash(bytes: &[u8]) -> [u8; 32] {
    let mut t = Transcript::new(b"morps-artifact-hash");
    t.absorb_bytes(bytes);
    let mut out = [0u8; 32];
    t.squeeze_raw(&mut out);
    out
}

/// **An artifact's bytes with their [`hash`]**, computed once, here: a
/// holder hands the key and the bytes it is the key of on together, and
/// nothing hashes them again.
#[derive(Clone, Copy, Debug)]
pub struct Hashed<'a> {
    bytes: &'a [u8],
    hash: [u8; 32],
}

impl<'a> Hashed<'a> {
    /// `bytes` and their hash.
    pub fn of(bytes: &'a [u8]) -> Self {
        Self { bytes, hash: hash(bytes) }
    }

    /// The bytes.
    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Their hash, the key.
    pub fn hash(&self) -> [u8; 32] {
        self.hash
    }
}

// ------------------------------------------------------------- header

/// The node kinds the header counts, in its order
/// (`docs/verifier-artifact-format.md` §2.1).
const KINDS: [u8; 15] = [0, 1, 2, 3, 4, 6, 8, 9, 13, 14, 15, 16, 17, 18, 19];

/// [`KINDS`]' slots of a product, a linear node and their committed kinds.
const MUL: usize = 5;
const LIN: usize = 10;
const COMMITTED_MUL: usize = 13;
const COMMITTED_LIN: usize = 14;

/// **A tape's header** (`docs/verifier-artifact-format.md` §2.1): every
/// total a reader allocates by, its fields in the spec's order, `kinds` in
/// [`KINDS`] order; made by [`Canonical::of`] and checked by the decoder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Header {
    msgs: u32,
    challenges: u32,
    inputs: u32,
    z_cells: u32,
    perms: u32,
    n_consts: u32,
    kinds: [u32; 15],
    n_terms: u32,
    n_calls: u32,
    n_params: u32,
    n_args: u32,
    n_checks: u32,
    n_rows: u32,
    n_row_terms: u32,
    n_outputs: u32,
    n_matrices: u32,
    n_deferred: u32,
    n_query_sets: u32,
    n_roots: u32,
}

impl Header {
    /// Its fields in wire order.
    fn fields(&self) -> impl Iterator<Item = u32> + '_ {
        [self.msgs, self.challenges, self.inputs, self.z_cells, self.perms, self.n_consts].into_iter().chain(self.kinds).chain([
            self.n_terms,
            self.n_calls,
            self.n_params,
            self.n_args,
            self.n_checks,
            self.n_rows,
            self.n_row_terms,
            self.n_outputs,
            self.n_matrices,
            self.n_deferred,
            self.n_query_sets,
            self.n_roots,
        ])
    }

    /// Node records, every kind.
    fn n_nodes(&self) -> u64 {
        self.kinds.iter().map(|&k| u64::from(k)).sum()
    }

    /// The reads: the kind-16 and kind-17 records.
    fn n_reads(&self) -> u32 {
        self.kinds[11].saturating_add(self.kinds[12])
    }

    /// Read off `r`, the bytes after the magic.
    fn read(r: &mut Rdr<'_>) -> Result<Self, String> {
        let mut f = [0u32; 33];
        for x in &mut f {
            *x = r.u32()?;
        }
        let mut kinds = [0u32; 15];
        kinds.copy_from_slice(&f[6..21]);
        let [msgs, challenges, inputs, z_cells, perms, n_consts] = f[..6].try_into().expect("six");
        let [n_terms, n_calls, n_params, n_args, n_checks, n_rows, n_row_terms, n_outputs, n_matrices, n_deferred, n_query_sets, n_roots] =
            f[21..].try_into().expect("twelve");
        Ok(Self {
            msgs,
            challenges,
            inputs,
            z_cells,
            perms,
            n_consts,
            kinds,
            n_terms,
            n_calls,
            n_params,
            n_args,
            n_checks,
            n_rows,
            n_row_terms,
            n_outputs,
            n_matrices,
            n_deferred,
            n_query_sets,
            n_roots,
        })
    }

    /// **Whether the totals fit `left` bytes**: each count times its record's
    /// least size, summed with checked arithmetic (§2.1), so nothing is
    /// allocated by a total the file cannot hold.
    fn fits(&self, left: usize) -> Result<(), String> {
        let least = [
            (self.n_nodes(), 4u64),
            (u64::from(self.n_terms), 1),
            (u64::from(self.n_consts), 16),
            (u64::from(self.n_calls), 20),
            (u64::from(self.n_params), 16),
            (u64::from(self.n_args), 5),
            (u64::from(self.n_checks), 4),
            (u64::from(self.n_rows), 8),
            (u64::from(self.n_row_terms), 8),
            (u64::from(self.n_outputs), 4),
            (u64::from(self.n_matrices), 32),
            (u64::from(self.n_deferred), 32),
            (u64::from(self.n_query_sets), 30),
        ];
        let need = least.iter().try_fold(0u64, |acc, &(n, s)| acc.checked_add(n.checked_mul(s)?));
        match need {
            Some(n) if n <= left as u64 => Ok(()),
            _ => Err("artifact: the header's totals exceed the bytes".into()),
        }
    }
}

/// **The permutations a schedule's transcript takes** under an opening of
/// one block (`docs/verifier-artifact-format.md` §2.1): its placement under
/// an empty label beside a key and a state.
pub fn perms(events: impl IntoIterator<Item = Event, IntoIter: Clone>) -> u32 {
    let public = [0u8; crate::transcript::public_bytes(0)];
    crate::absorb::place(events, crate::transcript::Keyed::new(b"", &public)).perms() as u32
}

/// **A tape's products and committed nodes, counted** (§2.1): the header's,
/// held to the records by [`decode_tape_as`], given to [`decode_tape_vouched`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Kinds {
    /// The products no mark commits (kind 6).
    pub products: u32,
    /// The committed products (kind 18).
    pub committed_products: u32,
    /// The committed linear nodes (kind 19).
    pub committed_lins: u32,
}

impl Kinds {
    /// Of totals by [`KINDS`] slot.
    fn of_slots(k: [u32; 15]) -> Self {
        Self { products: k[MUL], committed_products: k[COMMITTED_MUL], committed_lins: k[COMMITTED_LIN] }
    }
}

/// A node's index in [`KINDS`], `read` whether it is its read's atom,
/// `marked` whether it is committed (kinds 18, 19).
fn kind_slot(node: Node, read: bool, marked: bool) -> usize {
    match (node, read) {
        (Node::Mul(..), _) if marked => COMMITTED_MUL,
        (Node::Lin(_), _) if marked => COMMITTED_LIN,
        (Node::Const(_), _) => 0,
        (Node::Input(_), _) => 1,
        (Node::Challenge(_), _) => 2,
        (Node::Msg(_), false) => 3,
        (Node::Leaf { .. }, _) => 4,
        (Node::Mul(..), _) => 5,
        (Node::Z(_), _) => 6,
        (Node::Sq(_), _) => 7,
        (Node::Frob(..), _) => 8,
        (Node::Truth(_), false) => 9,
        (Node::Lin(_), _) => 10,
        (Node::Msg(_), true) => 11,
        (Node::Truth(_), true) => 12,
    }
}

// ------------------------------------------------------------- encode

/// A node over classes: `node`'s operands renamed by `f` (not a constant or
/// a linear node, which their table keys).
fn renamed(node: Node, mut f: impl FnMut(NodeId) -> NodeId) -> Node {
    match node {
        Node::Mul(a, b) => Node::Mul(f(a), f(b)),
        Node::Sq(a) => Node::Sq(f(a)),
        Node::Frob(a, k) => Node::Frob(f(a), k),
        atom => atom,
    }
}

/// The canonical flattening of a tape's dataflow
/// (`docs/verifier-artifact-format.md` §4, "Canonical node table", which is
/// normative): classes, the linear classes folded, the chains of squares
/// collapsed to `Frob`, ranked by height, kind byte and payload, and
/// numbered on first visit after everything it depends on, a leaf output
/// after its call's arguments (straight-line). A function of the tape
/// up to the grouping and order of its linear terms, the operand order of
/// `·` and the sharing of its nodes, so equal verifiers give equal bytes
/// however their arithmetic was built.
struct Flatten {
    /// Each node's class, by id (`u32::MAX` for a node no root reaches).
    class_of: Vec<u32>,
    /// The classes as hash-consed ([`Cons`]): a node over classes, by class.
    table: Dag,
    /// Each class's key, operands as classes, and height.
    classes: Vec<(Node, u32)>,
    /// Each class's rank (step 4).
    rank: Vec<u32>,
    /// Whether a class is written: not an interior of a `Frob` chain.
    live: Vec<bool>,
    /// Each class's record index, once numbered.
    id: Vec<Option<u32>>,
    /// Each call's arguments, a node's as its class, a span's as the call
    /// it reads (step 5: a leaf output is numbered after them).
    calls: Vec<Vec<Dep>>,
    /// Whether a call's arguments are visited.
    called: Vec<bool>,
    /// The node table, operands as record indices.
    out: Dag,
    /// Each constant of `table`'s (one a value) as `out`'s, once made
    /// (`u32::MAX` before).
    coefs: Vec<u32>,
    /// A linear record's terms as they are made.
    scratch: Vec<(NodeId, ConstId)>,
    /// The records written, by [`KINDS`] slot.
    kinds: [u32; 15],
}

/// What the numbering visits: a class, or a call's arguments.
#[derive(Clone, Copy)]
enum Dep {
    Class(u32),
    Call(u32),
}

impl Flatten {
    /// Classify everything the tape's roots reach, fold the linear classes
    /// and rank the classes.
    fn new(tape: &Tape) -> Self {
        // Steps 1 and 2 in one sweep, a node after its operands (any
        // topological order; the ranks do not read the numbering).
        let mut cl = Classing {
            cons: Cons::default(),
            class_of: vec![u32::MAX; tape.dag.len()],
            form: vec![NO_FORM; tape.dag.len()],
            arena: Vec::new(),
            terms: Vec::new(),
        };
        // The roots' cone, marked backwards: a node's operands are earlier.
        let mut reached = vec![false; tape.dag.len()];
        tape.roots().for_each(|r| reached[r.index()] = true);
        let (mut nodes, mut lins, mut terms) = (0, 0, 0);
        for n in (0..tape.dag.len() as u32).rev().map(NodeId) {
            if reached[n.index()] {
                let node = tape.dag.node(n);
                tape.dag.operands(node).for_each(|x| reached[x.index()] = true);
                nodes += 1;
                if let Node::Lin(t) = node {
                    (lins, terms) = (lins + 1, terms + t.len());
                }
            }
        }
        cl.cons = Cons::with_capacity(nodes, lins, terms);
        for n in (0..tape.dag.len() as u32).map(NodeId).filter(|n| reached[n.index()]) {
            cl.classify(&tape.dag, n);
        }
        let roots: Vec<u32> = tape.roots().map(|r| cl.class(r).0).collect();
        // A mark names its node's class, which only a mark may need made.
        for &m in &tape.marks {
            if cl.form.get(m.index()).is_some_and(|&f| f != NO_FORM) {
                cl.class(m);
            }
        }
        let Classing { mut cons, mut class_of, mut terms, .. } = cl;
        let mut roots = roots;
        // Step 2b: products one class up to a common Frobenius power, a tie
        // of least power broken by the ranks of this table (made only for
        // one), the classes they reach made again in the same table, then
        // ranked once.
        let rank = || Self::ranked(cons.dag().clone(), &roots, class_of.clone(), tape).rank;
        if let Some(merges) = frobenius_products(&cons, rank) {
            substitute(&mut cons, &mut terms, &mut roots, &mut class_of, &merges);
        }
        Self::ranked(cons.into_dag(), &roots, class_of, tape)
    }

    /// The classes of the folded `table` collapsed, ranked and ready to
    /// number (steps 3 and 4).
    fn ranked(table: Dag, roots: &[u32], class_of: Vec<u32>, tape: &Tape) -> Self {
        let mut fl = Flatten {
            class_of,
            coefs: vec![u32::MAX; table.n_consts()],
            classes: table.iter().map(|(_, n)| (n, 0)).collect(),
            table,
            rank: Vec::new(),
            live: Vec::new(),
            id: Vec::new(),
            calls: Vec::new(),
            called: vec![false; tape.calls.len()],
            out: Dag::default(),
            scratch: Vec::new(),
            kinds: [0; 15],
        };
        fl.collapse(roots);
        fl.rank_classes();
        fl.id = vec![None; fl.classes.len()];
        let deps = |a: &Arg| match *a {
            Arg::Node(n) => Dep::Class(fl.class_of[n.index()]),
            Arg::Span { call, .. } => Dep::Call(call),
        };
        fl.calls = tape.calls.iter().map(|c| c.inputs.iter().map(deps).collect()).collect();
        fl
    }

    /// The end of step 3: each maximal chain of squares becomes one `Frob`,
    /// its interior classes dropped, and the heights computed. A class's
    /// operands are earlier classes, so one forward pass is enough. Only the
    /// classes the roots reach take part: a square none reaches (one step
    /// 2b left behind) ends no chain.
    fn collapse(&mut self, roots: &[u32]) {
        let n = self.classes.len();
        let (readers, reached) = readers(&self.table, roots);
        self.live = vec![true; n];
        // Each square's chain so far: the class it starts from and its length.
        let mut chain: Vec<(NodeId, u32)> = vec![(NodeId(0), 0); n];
        for c in 0..n {
            let Node::Sq(a) = self.classes[c].0 else { continue };
            if !reached[c] {
                continue;
            }
            let below = chain[a.index()];
            chain[c] = if matches!(self.classes[a.index()].0, Node::Sq(_)) && readers[a.index()] == 1 && below.1 < MAX_FROB {
                self.live[a.index()] = false;
                (below.0, below.1 + 1)
            } else {
                (a, 1)
            };
        }
        for (c, &(base, k)) in chain.iter().enumerate() {
            if self.live[c] && k >= 2 {
                self.classes[c].0 = Node::Frob(base, k);
            }
            let h = self.table.operands(self.classes[c].0).map(|x| 1 + self.classes[x.index()].1).max().unwrap_or(0);
            self.classes[c].1 = h;
        }
    }

    /// Step 4: rank the classes, one height at a time (an operation's
    /// operands are lower, so their ranks are known when it is sorted):
    /// within a height the constants by value (kind 0), then every other
    /// class but a linear one by its packed key, then the linear classes
    /// (kind 15) by their terms.
    fn rank_classes(&mut self) {
        let n = self.classes.len();
        // The live classes by height.
        let mut order: Vec<u64> = (0..n).filter(|&c| self.live[c]).map(|c| u64::from(self.classes[c].1) << 32 | c as u64).collect();
        order.sort_unstable();
        self.rank = vec![0; n];
        let mut next = 0u32;
        let (mut consts, mut keyed, mut lins) = (Vec::new(), Vec::new(), Vec::new());
        // A linear class's terms, `(operand rank, coefficient)` ascending,
        // in one arena a height.
        let mut arena: Vec<(u32, u128)> = Vec::new();
        for group in order.chunk_by(|x, y| x >> 32 == y >> 32) {
            arena.clear();
            for c in group.iter().map(|&c| c as u32) {
                let r = |x: NodeId| self.rank[x.index()];
                // Kind byte, then two payload fields, then the class.
                let key = |kind: u128, a: u32, b: u32| kind << 96 | u128::from(a) << 64 | u128::from(b) << 32 | u128::from(c);
                keyed.push(match self.classes[c as usize].0 {
                    Node::Const(v) => {
                        consts.push((self.table.value(v).to_u128(), c));
                        continue;
                    }
                    Node::Lin(t) => {
                        let start = arena.len();
                        arena.extend(self.table.terms(t).iter().map(|&(x, k)| (r(x), self.table.value(k).to_u128())));
                        arena[start..].sort_unstable();
                        lins.push((start, arena.len(), c));
                        continue;
                    }
                    Node::Input(i) => key(1, i, 0),
                    Node::Challenge(j) => key(2, j, 0),
                    Node::Msg(t) => key(3, t, 0),
                    Node::Leaf { call, out } => key(4, call, out),
                    Node::Mul(a, b) => key(6, r(a).min(r(b)), r(a).max(r(b))),
                    Node::Z(k) => key(8, k, 0),
                    Node::Sq(a) => key(9, r(a), 0),
                    Node::Frob(a, k) => key(13, r(a), k),
                    Node::Truth(t) => key(14, t, 0),
                });
            }
            consts.sort_unstable();
            keyed.sort_unstable();
            lins.sort_unstable_by(|x, y| arena[x.0..x.1].cmp(&arena[y.0..y.1]));
            let order = consts.drain(..).map(|(_, c)| c).chain(keyed.drain(..).map(|k| k as u32)).chain(lins.drain(..).map(|(_, _, c)| c));
            for c in order {
                self.rank[c as usize] = next;
                next += 1;
            }
        }
    }

    /// Step 5 for a root: its class's record index, numbering it at its
    /// first visit after everything it depends on — its operands, the
    /// lower-ranked first, and for a leaf output its call's arguments, in
    /// order, a span's by its call's — on a work stack, since a tape's
    /// chains are long. `read` says the root is a read's atom.
    fn root(&mut self, node: NodeId, read: bool) -> u32 {
        let root = self.class_of[node.index()];
        // An item, and whether what it depends on is numbered.
        let mut work = vec![(Dep::Class(root), false)];
        while let Some((item, ready)) = work.pop() {
            let c = match item {
                Dep::Call(k) => {
                    if !std::mem::replace(&mut self.called[k as usize], true) {
                        work.extend(self.calls[k as usize].iter().rev().map(|&d| (d, false)));
                    }
                    continue;
                }
                Dep::Class(c) if self.id[c as usize].is_some() => continue,
                Dep::Class(c) => c,
            };
            let key = self.classes[c as usize].0;
            if !ready {
                work.push((Dep::Class(c), true));
                match key {
                    Node::Leaf { call, .. } => work.push((Dep::Call(call), false)),
                    node => {
                        // The lower-ranked operand popped first.
                        let from = work.len();
                        work.extend(self.table.operands(node).map(|x| (Dep::Class(x.0), false)));
                        let rank = &self.rank;
                        work[from..].sort_unstable_by_key(|&(d, _)| {
                            std::cmp::Reverse(match d {
                                Dep::Class(x) => rank[x as usize],
                                Dep::Call(_) => unreachable!("an operand is a class"),
                            })
                        });
                    }
                }
                continue;
            }
            let at = |x: NodeId| NodeId(self.id[x.index()].expect("numbered before its reader"));
            let id = match key {
                Node::Const(v) => {
                    let k = self.coef(v);
                    self.out.push(Node::Const(k))
                }
                Node::Mul(a, b) => self.out.push(Node::Mul(at(a).min(at(b)), at(a).max(at(b)))),
                Node::Lin(t) => {
                    let mut terms = std::mem::take(&mut self.scratch);
                    terms.clear();
                    terms.extend(self.table.terms(t).iter().map(|&(x, k)| (at(x), k)));
                    terms.sort_unstable_by_key(|&(x, k)| (self.table.value(k) != F128::ONE, x));
                    terms.iter_mut().for_each(|t| t.1 = self.coef(t.1));
                    let id = self.out.push_lin(terms.iter().copied());
                    self.scratch = terms;
                    id
                }
                n => self.out.push(renamed(n, at)),
            };
            self.kinds[kind_slot(key, read && c == root, false)] += 1;
            self.id[c as usize] = Some(id.0);
        }
        self.id[root as usize].expect("just numbered")
    }

    /// The out table's one constant of `table`'s constant `k`.
    fn coef(&mut self, k: ConstId) -> ConstId {
        let at = &mut self.coefs[k.0 as usize];
        if *at == u32::MAX {
            *at = self.out.push_value(self.table.value(k)).0;
        }
        ConstId(*at)
    }
}

/// A node with no form ([`Classing::form`]).
const NO_FORM: (u32, u32) = (u32::MAX, 0);

/// **Steps 1 and 2 in one sweep** (`docs/verifier-artifact-format.md` §4):
/// the classes, hash-consed, and each linear node's folded terms — its one
/// combination over classes that are not linear, constants one term — held
/// as a form, made a class only when a product, a square, a root or a mark
/// reads it ([`Self::class`]); a linear reader takes the terms. So no
/// linear class names a linear class, and a linear class that only linear
/// classes read is never made: the fold's fixed point, reached once.
struct Classing {
    /// The classes.
    cons: Cons,
    /// Each node's class (`u32::MAX`: not classified, or a form not yet made one).
    class_of: Vec<u32>,
    /// Each linear node's form, a span of `arena`, or [`NO_FORM`].
    form: Vec<(u32, u32)>,
    /// The forms' terms, each form ascending by class.
    arena: Vec<(NodeId, F128)>,
    /// The terms of the node being classified.
    terms: Vec<(NodeId, F128)>,
}

impl Classing {
    /// Classify node `n` of `dag`, its operands classified: a product by a
    /// constant and a linear node a form (or the class a normal form of no
    /// term or one unit term is), anything else its class.
    fn classify(&mut self, dag: &Dag, n: NodeId) {
        self.terms.clear();
        match dag.node(n) {
            Node::Const(k) => self.class_of[n.index()] = self.cons.const_node(dag.value(k)).0,
            Node::Lin(t) => {
                dag.terms(t).iter().for_each(|&(x, k)| self.push_term(x, dag.value(k)));
                self.settle(n);
            }
            Node::Mul(a, b) if self.const_of(a).or(self.const_of(b)).is_some() => {
                match (self.const_of(a), self.const_of(b)) {
                    (_, Some(v)) => self.push_term(a, v),
                    (Some(v), None) => self.push_term(b, v),
                    (None, None) => unreachable!("an operand is a constant"),
                }
                self.settle(n);
            }
            node => {
                let node = renamed(node, |x| self.class(x));
                self.class_of[n.index()] = self.cons.node(node).0;
            }
        }
    }

    /// Node `x`'s value when its class is a constant.
    fn const_of(&self, x: NodeId) -> Option<F128> {
        let c = self.class_of[x.index()];
        (c != u32::MAX).then(|| self.cons.dag().const_value(NodeId(c))).flatten()
    }

    /// Node `x`'s class, its form made one if it has one.
    fn class(&mut self, x: NodeId) -> NodeId {
        let c = self.class_of[x.index()];
        if c != u32::MAX {
            return NodeId(c);
        }
        let (a, b) = self.form[x.index()];
        let c = self.cons.lin(&self.arena[a as usize..b as usize]);
        self.class_of[x.index()] = c.0;
        c
    }

    /// `w·x` onto the terms: `x`'s form scaled when it has one, else its class.
    fn push_term(&mut self, x: NodeId, w: F128) {
        let (a, b) = self.form[x.index()];
        if a == NO_FORM.0 {
            self.terms.push((NodeId(self.class_of[x.index()]), w));
        } else {
            self.terms.extend(self.arena[a as usize..b as usize].iter().map(|&(y, v)| (y, v * w)));
        }
    }

    /// The terms made normal (§4 step 1) as node `n`'s form, or its class when
    /// they are no term (zero) or one unit term.
    fn settle(&mut self, n: NodeId) {
        match self.cons.normalize(&mut self.terms) {
            Some(c) => self.class_of[n.index()] = c.0,
            None => {
                let a = self.arena.len() as u32;
                self.arena.extend_from_slice(&self.terms);
                self.form[n.index()] = (a, self.arena.len() as u32);
            }
        }
    }
}

/// Each class's readers in `table` among the classes the roots reach
/// (operand and term positions, and one a root position), and whether the
/// roots reach it. A class no root reaches reads nothing.
fn readers(table: &Dag, roots: &[u32]) -> (Vec<u32>, Vec<bool>) {
    let mut count = vec![0u32; table.len()];
    let mut reached = vec![false; table.len()];
    roots.iter().for_each(|&r| reached[r as usize] = true);
    for c in (0..table.len() as u32).rev() {
        if !reached[c as usize] {
            continue;
        }
        for x in table.operands(table.node(NodeId(c))) {
            count[x.index()] += 1;
            reached[x.index()] = true;
        }
    }
    for &r in roots {
        count[r as usize] += 1;
    }
    (count, reached)
}

/// **Step 2b's products** (`docs/verifier-artifact-format.md` §4): each
/// class's Frobenius-normal identity — an atom, a product and a linear class
/// at power zero, a square or `Frob` its operand's at a power more, a linear
/// class whose non-constant terms all sit at power `m ≥ 1` its terms'
/// identities `m` lower, its coefficients by `frob^{-m}` — and the products
/// whose operands' identities agree once shifted down by their common least
/// power. Of each such group the least power, then the least `rank` (made
/// only when two share the least power), stays; each other is `(class,
/// kept, Δ)`, its value the kept one's `Δ`-th Frobenius power, unless the
/// kept one reads it. `None` when there is none.
fn frobenius_products(cons: &Cons, rank: impl FnOnce() -> Vec<u32>) -> Option<Vec<(u32, u32, u32)>> {
    #[derive(PartialEq, Eq, Hash)]
    enum Id {
        Lin(Vec<(u32, u32, u128)>, u128),
        Mul((u32, u32), (u32, u32)),
    }
    let table = cons.dag();
    let n = table.len();
    let big = n as u32;
    // A class with no Frobenius power below it is its own identity, its
    // index; another a key's, `n` past it. A key back at power zero over
    // such classes finds its class, if the table holds it, by the table's
    // own keys.
    let mut trivial = vec![false; n];
    for (c, node) in table.iter() {
        trivial[c.index()] = match node {
            Node::Lin(t) => table.terms(t).iter().all(|&(x, _)| trivial[x.index()]),
            Node::Mul(a, b) => trivial[a.index()] && trivial[b.index()],
            Node::Sq(_) | Node::Frob(..) => false,
            _ => true,
        };
    }
    if trivial.iter().all(|&t| t) {
        return None;
    }
    let mut ids: crate::fxhash::FxHashMap<Id, u32> = Default::default();
    let mut intern = |k: Id| {
        let next = ids.len() as u32;
        big + *ids.entry(k).or_insert(next)
    };
    let mut nf: Vec<(u32, u32)> = (0..big).map(|c| (c, 0)).collect();
    // Each product of a group: its identity, its power and itself.
    let mut members: Vec<(u32, u32, u32)> = Vec::new();
    let mut joined = vec![false; n];
    let mut terms: Vec<(u32, u32, F128)> = Vec::new();
    let mut want: Vec<(NodeId, F128)> = Vec::new();
    for (c, node) in table.iter().filter(|(c, _)| !trivial[c.index()]) {
        nf[c.index()] = match node {
            Node::Lin(t) => {
                let mut c0 = F128::ZERO;
                terms.clear();
                for &(x, k) in table.terms(t) {
                    match table.const_value(x) {
                        Some(v) => c0 += v * table.value(k),
                        None => terms.push((nf[x.index()].0, nf[x.index()].1, table.value(k))),
                    }
                }
                terms.sort_unstable_by_key(|t| (t.0, t.1));
                let m = terms.iter().map(|t| t.1).min().unwrap_or(0);
                let back = (128 - m) % 128;
                let shifted: Vec<(u32, u32, u128)> = terms.iter().map(|&(b, k, v)| (b, k - m, v.frobenius(back).to_u128())).collect();
                let c0 = c0.frobenius(back);
                // Back at power zero over trivial classes: the trivial linear
                // class of those terms, if the table holds it.
                let found = (m > 0 && shifted.iter().all(|t| t.1 == 0 && t.0 < big))
                    .then(|| {
                        want.clear();
                        want.extend(shifted.iter().map(|&(b, _, v)| (NodeId(b), F128::from_u128(v))));
                        if !c0.is_zero() {
                            want.push((cons.find_const(c0)?, F128::ONE));
                        }
                        cons.find_lin(&mut want)
                    })
                    .flatten();
                (found.map_or_else(|| intern(Id::Lin(shifted, c0.to_u128())), |x| x.0), m)
            }
            Node::Mul(a, b) => {
                let ((x, s), (y, t)) = (nf[a.index()], nf[b.index()]);
                let m = s.min(t);
                let (p, q) = ((x, s - m), (y, t - m));
                let (lo, hi) = (p.min(q), p.max(q));
                let g = match (lo.1, hi.1) {
                    (0, 0) if hi.0 < big && lo.0 != hi.0 => cons.find(Node::Mul(NodeId(lo.0), NodeId(hi.0))).map(|g| g.0),
                    _ => None,
                };
                let g = match g {
                    Some(g) => {
                        if !std::mem::replace(&mut joined[g as usize], true) {
                            members.push((g, 0, g));
                        }
                        g
                    }
                    None => intern(Id::Mul(lo, hi)),
                };
                members.push((g, m, c.0));
                (g, m)
            }
            Node::Sq(a) => (nf[a.index()].0, (nf[a.index()].1 + 1) % 128),
            Node::Frob(a, k) => (nf[a.index()].0, (nf[a.index()].1 + k) % 128),
            _ => unreachable!("an atom is trivial"),
        };
    }
    // Whether `from`'s cone holds `to` (operands are earlier classes).
    let reads = |from: u32, to: u32| {
        let (mut seen, mut work) = (vec![false; from.saturating_sub(to) as usize + 1], vec![from]);
        while let Some(x) = work.pop() {
            if x == to {
                return true;
            }
            if x > to && !std::mem::replace(&mut seen[(x - to) as usize], true) {
                work.extend(table.operands(table.node(NodeId(x))).map(|o| o.0));
            }
        }
        false
    };
    // The groups, each a run of `members` by power.
    members.sort_unstable();
    let mut merges = Vec::new();
    let (mut rank, mut ranks) = (Some(rank), Vec::new());
    for g in members.chunk_by_mut(|x, y| x.0 == y.0).filter(|g| g.len() > 1) {
        if g[1].1 == g[0].1 {
            if let Some(r) = rank.take() {
                ranks = r();
            }
            g.sort_unstable_by_key(|&(_, m, c)| (m, ranks[c as usize]));
        }
        let (_, m0, kept) = g[0];
        merges.extend(g[1..].iter().filter(|&&(_, _, c)| !reads(kept, c)).map(|&(_, m, c)| (c, kept, m - m0)));
    }
    merges.sort_unstable();
    (!merges.is_empty()).then_some(merges)
}

/// **Step 2b's products substituted in place**: each `(class, kept, Δ)` made
/// `Δ` squares of the kept one, and every class that reaches one made again
/// in `cons` over the new classes (their old keys forgotten first), the
/// roots and each node's class moved to them; the old classes are left
/// behind, read by none of the new, so no root reaches them. Nothing
/// changes if two of them stand for each other through their kept ones.
fn substitute(cons: &mut Cons, terms: &mut Vec<(NodeId, F128)>, roots: &mut [u32], class_of: &mut [u32], merges: &[(u32, u32, u32)]) {
    let n = cons.dag().len();
    let mut sub: Vec<Option<(u32, u32)>> = vec![None; n];
    for &(c, kept, d) in merges {
        sub[c as usize] = Some((kept, d));
    }
    let mut affected = vec![false; n];
    for (c, node) in cons.dag().iter() {
        affected[c.index()] = sub[c.index()].is_some() || cons.dag().operands(node).any(|x| affected[x.index()]);
    }
    // The affected classes in dependence order of the new table: a kept
    // product before what it stands for (it reads none of them,
    // `frobenius_products`).
    let (mut order, mut work) = (Vec::new(), Vec::new());
    let (mut open, mut done) = (vec![false; n], vec![false; n]);
    for start in (0..n as u32).filter(|&c| affected[c as usize]) {
        work.push((start, false));
        while let Some((x, ready)) = work.pop() {
            if !affected[x as usize] || done[x as usize] {
                continue;
            }
            if ready {
                done[x as usize] = true;
                order.push(x);
                continue;
            }
            if std::mem::replace(&mut open[x as usize], true) {
                return;
            }
            work.push((x, true));
            match sub[x as usize] {
                Some((kept, _)) => work.push((kept, false)),
                None => work.extend(cons.dag().operands(cons.dag().node(NodeId(x))).map(|o| (o.0, false))),
            }
        }
    }
    order.iter().for_each(|&c| cons.forget(NodeId(c)));
    let mut new: Vec<u32> = (0..n as u32).collect();
    for x in order {
        let at = |y: NodeId| NodeId(new[y.index()]);
        let id = match (sub[x as usize], cons.dag().node(NodeId(x))) {
            (Some((kept, d)), _) => (0..d).fold(NodeId(new[kept as usize]), |y, _| cons.node(Node::Sq(y))),
            (None, Node::Lin(t)) => {
                terms.clear();
                terms.extend(cons.dag().terms(t).iter().map(|&(y, k)| (at(y), cons.dag().value(k))));
                cons.lin(terms)
            }
            (None, node) => cons.node(renamed(node, at)),
        };
        new[x as usize] = id.0;
    }
    roots.iter_mut().for_each(|r| *r = new[*r as usize]);
    class_of.iter_mut().filter(|c| **c != u32::MAX).for_each(|c| *c = new[*c as usize]);
}

/// Encode a tape as canonical artifact bytes. The matrix table written is
/// the tape's own ([`Tape::matrices`], `docs/verifier-artifact-format.md`
/// §6), empty when no leaf has matrix context (the whole Keccak chain).
/// ```
/// use morps_core::artifact::{decode, encode_tape, hash};
/// use morps_core::trace::{Build, Event, Node, Tape};
///
/// // A tape that reads one message, squeezes one challenge, and checks
/// // `m0 + r·m0 + input = 0` — small, but every section is exercised. Its
/// // node order is its schedule: the message, then the challenge.
/// let b = Build::default();
/// let (m0, r, x) = (b.msg(0), b.ch(0), b.input(0));
/// let rm0 = b.mul(r, m0);
/// let check = b.add(b.add(m0, rm0), x);
/// let tape = Tape { msgs: 1, challenges: 1, inputs: 1, checks: vec![check], outputs: vec![m0], dag: b.dag(), ..Tape::default() }
///     .scheduled(&[Event::ReadMsg { tag: 0x04, arity: 1 }, Event::Squeeze]);
///
/// let bytes = encode_tape(&tape);
/// let art = decode(&bytes).expect("a canonical encoding validates");
/// // The decoded tape is this one's canonical form (§4): the two sums are
/// // one linear node of three terms — the same verifier.
/// assert_eq!(art.tape.dag.node(art.tape.outputs[0]), Node::Msg(0));
/// let Node::Lin(t) = art.tape.dag.node(art.tape.checks[0]) else { panic!("a linear node") };
/// assert_eq!(t.len(), 3);
/// assert_eq!(art.hash, hash(&bytes));
/// // Canonical: re-encoding the decoded tape is byte-identical.
/// assert_eq!(encode_tape(&art.tape), bytes);
/// ```
///
/// The tape part, and for a tape that reads no `Cap` the whole artifact
/// (`docs/verifier-artifact-format.md` §2). A level's tape (one that reads
/// a `Cap`) is followed by its level part
/// (`morps_artifact::artifact::Artifact::encode`), and `decode` refuses
/// these bytes alone.
pub fn encode_tape(tape: &Tape) -> Vec<u8> {
    encode_tape_as(tape, MAGIC)
}

/// [`encode_tape`] under `magic`: a clear level's tape part opens with its
/// own (`morps_artifact::mode::PadMode::MAGIC`,
/// `docs/verifier-artifact-format.md` §10), the rest of the encoding the same.
///
pub fn encode_tape_as(tape: &Tape, magic: [u8; 8]) -> Vec<u8> {
    Canonical::of(tape).bytes(magic)
}

/// **A tape in canonical form** (`docs/verifier-artifact-format.md` §4,
/// `docs/zk-pads.md` §4.8), made only by [`Self::of`], the one
/// canonicaliser, with its header's totals: what a producer of key or
/// artifact bytes that reads a tape's nodes takes, so a recorded tape there
/// fails to compile. Its bytes are [`Self::bytes`], with no second
/// canonicalisation.
pub struct Canonical(Tape, Header);

impl Canonical {
    /// `tape`'s canonical form: its flattening's records (§4), a new [`Dag`]
    /// in record order, its constants a pool, and its roots renamed in
    /// [`Tape::roots`] order: what [`decode_tape`] of its bytes gives back.
    /// The header's totals are counted as the records are made.
    pub fn of(tape: &Tape) -> Self {
        let mut fl = Flatten::new(tape);
        let mut out = Tape {
            dag: Dag::default(),
            events: Vec::with_capacity(tape.events.len()),
            calls: tape.calls.clone(),
            checks: tape.checks.clone(),
            relations: tape.relations.clone(),
            outputs: tape.outputs.clone(),
            matrices: tape.matrices.clone(),
            deferred: tape.deferred.clone(),
            query_sets: tape.query_sets.clone(),
            marks: Vec::new(),
            ..*tape
        };
        // The transcript atoms first, in schedule order: no node reads a
        // value the stream has not yet given.
        for &(n, e) in &tape.events {
            out.events.push((NodeId(fl.root(n, e.read().is_some())), e));
        }
        for r in out.roots_mut() {
            *r = NodeId(fl.root(*r, false));
        }
        out.dag = fl.out.pooled();
        let header = Header {
            msgs: out.msgs,
            challenges: out.challenges,
            inputs: out.inputs,
            z_cells: out.z_cells,
            perms: perms(out.events.iter().map(|&(_, e)| e)),
            n_consts: out.dag.n_consts() as u32,
            kinds: fl.kinds,
            n_terms: out.dag.n_terms() as u32,
            n_calls: out.calls.len() as u32,
            n_params: out.calls.iter().map(|c| c.param.len() as u32).sum(),
            n_args: out.calls.iter().map(|c| c.inputs.len() as u32).sum(),
            n_checks: out.checks.len() as u32,
            n_rows: out.relations.len() as u32,
            n_row_terms: out.relations.iter().map(|r| r.terms.len() as u32).sum(),
            n_outputs: out.outputs.len() as u32,
            n_matrices: out.matrices.len() as u32,
            n_deferred: out.deferred.len() as u32,
            n_query_sets: out.query_sets.len() as u32,
            n_roots: out.roots().count() as u32,
        };
        // A canonical tape's marks are its own records again; a mark that no
        // longer names a product or a linear node (a tape edited under its
        // marks) is dropped.
        let kept = |m: NodeId, dag: &Dag| m.index() < dag.len() && matches!(dag.node(m), Node::Mul(..) | Node::Lin(_));
        let marks = tape
            .marks
            .iter()
            .filter(|&&m| kept(m, &tape.dag))
            .filter_map(|m| fl.class_of.get(m.index()).and_then(|&c| fl.id.get(c as usize).copied().flatten()))
            .map(NodeId)
            .filter(|&m| kept(m, &out.dag))
            .collect();
        Self(out, header).marked(marks)
    }

    /// **This tape with `marks` its committed nodes** (kinds 18, 19): each a
    /// product or a linear node, any order; the header's kind totals moved
    /// with them. What a level's producer hands its encoder
    /// (`morps_snark::wiring::padded::marks`).
    ///
    /// # Panics
    ///
    /// If a mark names a node that is neither a product nor a linear node:
    /// a producer's bug, never a tape's.
    pub fn marked(mut self, mut marks: Vec<NodeId>) -> Self {
        marks.sort_unstable();
        marks.dedup();
        let k = &mut self.1.kinds;
        k[MUL] += std::mem::take(&mut k[COMMITTED_MUL]);
        k[LIN] += std::mem::take(&mut k[COMMITTED_LIN]);
        for &m in &marks {
            let (from, to) = match self.0.dag.node(m) {
                Node::Mul(..) => (MUL, COMMITTED_MUL),
                Node::Lin(_) => (LIN, COMMITTED_LIN),
                other => panic!("artifact: a mark on {other:?}, which is no product or linear node"),
            };
            k[from] -= 1;
            k[to] += 1;
        }
        self.0.marks = marks;
        self
    }

    /// Its header's counts: what [`decode_tape_as`] of its bytes gives.
    pub fn kinds(&self) -> Kinds {
        Kinds::of_slots(self.1.kinds)
    }

    /// Its tape, at its tables' lengths: what [`decode_tape`] of its bytes gives.
    pub fn into_tape(self) -> Tape {
        Tape { dag: self.0.dag.shrunk(), marks: self.0.marks.into_boxed_slice().into_vec(), ..self.0 }
    }

    /// **Its bytes under `magic`** (§2–§6): a plain write, every field as it
    /// is, a read's node as its read record.
    pub fn bytes(&self, magic: [u8; 8]) -> Vec<u8> {
        let tape = &self.0;
        let mut w = Writer::default();
        w.bytes(&magic);
        self.1.fields().for_each(|x| w.u32(x));
        for m in tape.matrices.iter().chain(&tape.deferred) {
            w.bytes(m);
        }
        for k in 0..tape.dag.n_consts() as u32 {
            w.f128(tape.dag.value(tape.dag.const_at(k).expect("a pool entry")));
        }
        let mut events = tape.events.iter().filter(|(_, e)| e.read().is_some()).peekable();
        let mut marks = tape.marks.iter().peekable();
        for (id, node) in tape.dag.iter() {
            match events.next_if(|(n, _)| *n == id) {
                Some(&(_, ev)) => write_read(&mut w, node, ev),
                None => write_record(&mut w, &tape.dag, id, node, marks.next_if(|&&m| m == id).is_some()),
            }
        }
        for c in &tape.calls {
            let id = c.id.as_bytes();
            w.u32(id.len() as u32);
            w.bytes(id);
            w.u32(c.param.len() as u32);
            for &p in &c.param {
                w.f128(p);
            }
            w.u32(c.inputs.len() as u32);
            for a in &c.inputs {
                match *a {
                    Arg::Node(n) => {
                        w.u8(0);
                        w.u32(n.0);
                    }
                    Arg::Span { call, from, to } => {
                        w.u8(1);
                        w.u32(call);
                        w.u32(from);
                        w.u32(to);
                    }
                }
            }
            w.u32(c.outs);
            w.u32(c.matrix.unwrap_or(NO_MATRIX));
        }
        for n in &tape.checks {
            w.u32(n.0);
        }
        for r in &tape.relations {
            w.u32(r.constant.0);
            w.u32(r.terms.len() as u32);
            for &(slot, coef) in &r.terms {
                w.u32(slot);
                w.u32(coef.0);
            }
        }
        for n in &tape.outputs {
            w.u32(n.0);
        }
        for s in &tape.query_sets {
            encode_query_set(&mut w, s);
        }
        w.into_vec()
    }
}

impl std::ops::Deref for Canonical {
    type Target = Tape;
    fn deref(&self) -> &Tape {
        &self.0
    }
}

/// A read's record (`docs/verifier-artifact-format.md` §3, §4): kind 16 for
/// a read whose node is its first element as read, 17 for its true value.
fn write_read(w: &mut Writer, node: Node, ev: Event) {
    let (read, (tag, arity)) = match ev {
        Event::ReadMsg { tag, arity } => (0, (tag, arity)),
        Event::ReadClear { tag, arity } => (6, (tag, arity)),
        Event::Squeeze => unreachable!("a read's event is a read"),
    };
    w.u8(if matches!(node, Node::Truth(_)) { 17 } else { 16 });
    w.u8(read);
    w.u8(tag);
    w.u8(arity);
}

/// A node record of `dag` (`docs/verifier-artifact-format.md` §4): its kind
/// byte, then its fields, an operand by its index, a constant and a
/// coefficient by their [`ConstId`] in `dag` (the pool's index in a
/// canonical one).
pub fn write_node(w: &mut Writer, dag: &Dag, id: NodeId, node: Node) {
    write_record(w, dag, id, node, false);
}

/// [`write_node`], a product or linear node `marked` committed written as
/// kind 18 or 19.
fn write_record(w: &mut Writer, dag: &Dag, id: NodeId, node: Node, marked: bool) {
    let (kind, fields, n) = match node {
        Node::Const(c) => (0, [c.0, 0], 1),
        Node::Input(i) => (1, [i, 0], 1),
        Node::Challenge(j) => (2, [j, 0], 1),
        Node::Msg(t) => (3, [t, 0], 1),
        Node::Leaf { call, out } => (4, [call, out], 2),
        Node::Mul(a, b) => (if marked { 18 } else { 6 }, [a.0, b.0], 2),
        Node::Z(k) => (8, [k, 0], 1),
        Node::Sq(a) => (9, [a.0, 0], 1),
        Node::Truth(t) => (14, [t, 0], 1),
        Node::Frob(a, k) => (13, [a.0, k], 2),
        Node::Lin(t) => {
            let terms = dag.terms(t);
            let units = terms.iter().take_while(|&&(_, c)| dag.value(c) == F128::ONE).count();
            w.u8(if marked { 19 } else { 15 });
            varint(w, units as u32);
            varint(w, (terms.len() - units) as u32);
            for (k, &(x, c)) in terms.iter().enumerate() {
                varint(w, id.0 - 1 - x.0);
                if k >= units {
                    varint(w, c.0);
                }
            }
            return;
        }
    };
    w.u8(kind);
    fields[..n].iter().for_each(|&x| w.u32(x));
}

/// `v` as LEB128: seven bits a byte, low first, the top bit set on every
/// byte but the last (`docs/verifier-artifact-format.md` §4, kind 15).
fn varint(w: &mut Writer, mut v: u32) {
    while v >= 0x80 {
        w.u8((v as u8) | 0x80);
        v >>= 7;
    }
    w.u8(v as u8);
}

/// A LEB128 `u32` of at most five bytes, its last byte nonzero unless it is
/// the only one: one spelling a value.
fn read_varint(r: &mut Reader<'_>) -> Option<u32> {
    let mut v = 0u64;
    for k in 0..5 {
        let b = r.u8()?;
        v |= u64::from(b & 0x7F) << (7 * k);
        if b & 0x80 == 0 {
            if k > 0 && b == 0 {
                return None;
            }
            return u32::try_from(v).ok();
        }
    }
    None
}

/// **A kind-15 record's body** (`docs/verifier-artifact-format.md` §4), as
/// node `dag.len()`: its unit run and its weighted run, each ascending, no
/// operand in both, every weighted coefficient a pool entry neither zero nor
/// one, under the rules `R`; its terms read into `dag`'s term table, the
/// node over them returned. The one reader of the record.
///
/// # Errors
///
/// A record that breaks a rule, or bytes that end inside it.
fn read_lin<R: Rules>(r: &mut Reader<'_>, dag: &mut Dag) -> Result<Node, String> {
    let cut = || "artifact: truncated".to_string();
    let i = dag.len() as u32;
    let (units, weighted) = (read_varint(r).ok_or_else(cut)?, read_varint(r).ok_or_else(cut)?);
    let n = u64::from(units) + u64::from(weighted);
    R::check(|| ensure(n > 0, || "artifact: a linear node of no term".into()))?;
    // One is the pool's least nonzero value: entry 0, or 1 after zero.
    let one = (0..dag.n_consts().min(2) as u32).find(|&k| dag.value(ConstId(k)) == F128::ONE);
    R::check(|| ensure(units == 0 || one.is_some(), || "artifact: a unit run with no one in the pool".into()))?;
    let (one, at) = (ConstId(one.unwrap_or(0)), dag.n_terms());
    for k in 0..n {
        let d = read_varint(r).ok_or_else(cut)?;
        let x = i.checked_sub(1).and_then(|j| j.checked_sub(d)).ok_or("artifact: node references a later node")?;
        let c = if k < u64::from(units) { one } else { ConstId(read_varint(r).ok_or_else(cut)?) };
        R::check(|| {
            if k >= u64::from(units) {
                ensure((c.0 as usize) < dag.n_consts(), || format!("artifact: constant {} past the pool", c.0))?;
                ensure(!dag.value(c).is_zero() && dag.value(c) != F128::ONE, || "artifact: a weighted linear term of coefficient zero or one".to_string())?;
            }
            ensure(k == 0 || k == u64::from(units) || dag.terms.last().is_some_and(|&(p, _)| p.0 < x), || {
                "artifact: a linear node's operands do not ascend".into()
            })
        })?;
        dag.terms.push((NodeId(x), c));
    }
    R::check(|| {
        let (u, wt) = dag.terms[at..].split_at(units as usize);
        let (mut a, mut b) = (u.iter().peekable(), wt.iter().peekable());
        while let (Some(&&(x, _)), Some(&&(y, _))) = (a.peek(), b.peek()) {
            ensure(x != y, || "artifact: a linear node names an operand twice".to_string())?;
            if x < y {
                a.next()
            } else {
                b.next()
            };
        }
        Ok(())
    })?;
    Ok(Node::Lin(Terms { at: at as u32, len: (dag.terms.len() - at) as u32 }))
}

/// One query set (`docs/verifier-artifact-format.md` §2): its runs as
/// start and length, its numbers, its point (a `u8` count, a challenge
/// index each), and its target (kind `0`, the matrix and the message's run).
fn encode_query_set(w: &mut Writer, s: &crate::query::QuerySet) {
    let crate::query::Target::Code { matrix, message } = &s.target;
    for r in [&s.root, &s.queries] {
        w.u32(r.start);
        w.u32(r.end - r.start);
    }
    w.u8(s.log_domain);
    w.u8(s.grind);
    w.u32(s.rows);
    w.u8(u8::from(s.salted));
    w.u8(s.point.len() as u8);
    s.point.iter().for_each(|&c| w.u32(c));
    w.u8(s.fold_grind);
    w.u8(0);
    w.u32(*matrix);
    w.u32(message.start);
    w.u32(message.end - message.start);
}

// ------------------------------------------------------------- decode

/// A [`Need`] whose read past the end is refused as "artifact: truncated".
type Rdr<'a> = Need<'a, String>;

/// A decoded, validated artifact: the tape (with its matrix table and
/// declared table, `docs/verifier-artifact-format.md` §6) and the hash of
/// the bytes it came from, the verifier key.
#[derive(Debug)]
#[cfg(any(test, feature = "testing"))]
pub struct TapeArtifact {
    /// The tape, including its matrix table ([`Tape::matrices`]) and its
    /// declared table ([`Tape::deferred`]).
    pub tape: Tape,
    /// [`hash`] of the canonical bytes this was decoded from.
    pub hash: [u8; 32],
}

/// What a verifier of an artifact reads of it: its tape and its hash. A
/// tape-only `TapeArtifact` and a level's
/// (`morps_artifact::artifact::Artifact`) are both one, so a runner of
/// tapes (the decider) takes either (`docs/verifier-artifact-format.md`
/// §9: the level part is not executed).
pub trait KeyedTape {
    /// The tape: the tape part, decoded.
    fn tape(&self) -> &Tape;
    /// [`hash`] of the whole artifact's bytes, which a proof's header names;
    /// the key is its family's (`docs/family-key.md` §3).
    fn hash(&self) -> [u8; 32];
}

#[cfg(any(test, feature = "testing"))]
impl KeyedTape for TapeArtifact {
    fn tape(&self) -> &Tape {
        &self.tape
    }
    fn hash(&self) -> [u8; 32] {
        self.hash
    }
}

/// Whether `tape` is a level's: it reads a `Cap` message (tag `0x33`), so
/// its artifact carries a level part (`docs/verifier-artifact-format.md`
/// §10, "Presence").
pub fn reads_cap(tape: &Tape) -> bool {
    let cap = crate::channel::Tag::Cap as u8;
    tape.reads().any(|e| e.read().is_some_and(|(tag, _)| tag == cap))
}

/// Decode and validate a tape-only artifact: [`decode_tape`], which must
/// end the bytes, over a tape that reads no `Cap`. A level's artifact is
/// refused here (`morps_artifact::artifact::Artifact::decode` reads it,
/// `docs/verifier-artifact-format.md` §11 L1). The interpreter executes
/// what comes back without re-checking structure.
#[cfg(any(test, feature = "testing"))]
pub fn decode(bytes: &[u8]) -> Result<TapeArtifact, String> {
    let (tape, end) = decode_tape(bytes)?;
    check_perms(bytes, &tape)?;
    if reads_cap(&tape) {
        return Err("artifact: the tape reads a Cap, so the artifact is a level's (morps_artifact::artifact::LevelArtifact)".into());
    }
    if end != bytes.len() {
        return Err("artifact: trailing bytes".into());
    }
    Ok(TapeArtifact { tape, hash: hash(bytes) })
}

/// Decode and validate the tape part of an artifact
/// (`docs/verifier-artifact-format.md` §2–§6): the magic, the header, the
/// tables, the pool, the nodes and reads, calls, checks, relations, outputs
/// and query sets, every total but `perms` ([`check_perms`]). Returns where the tape part ends (where a level part
/// begins, §10); bytes past it are the caller's.
pub fn decode_tape(bytes: &[u8]) -> Result<(Tape, usize), String> {
    decode_tape_as(bytes, MAGIC).map(|(tape, _, end)| (tape, end))
}

/// **The header's `perms` checked against the schedule** of `tape`, the
/// tape `bytes` decode to (`docs/verifier-artifact-format.md` §2.1): a
/// validating reader's check, which a holder that vouches for its bytes
/// skips ([`decode_tape`] does not run it).
///
/// # Errors
///
/// Bytes too short for a header, or a `perms` that is not the schedule's.
pub fn check_perms(bytes: &[u8], tape: &Tape) -> Result<(), String> {
    let want = bytes.get(8 + 4 * 4..8 + 5 * 4).ok_or("artifact: truncated")?;
    total("perms", u64::from(perms(tape.events.iter().map(|&(_, e)| e))), u32::from_le_bytes(want.try_into().expect("four bytes")))
}

/// `got`, the records of a total, checked against the header's `want`.
fn total(name: &str, got: u64, want: u32) -> Result<(), String> {
    if got != u64::from(want) {
        return Err(format!("artifact: header total {name} disagrees with the records"));
    }
    Ok(())
}

/// [`decode_tape`] of a tape part that opens with `magic`
/// ([`encode_tape_as`]), and its node records counted by kind.
pub fn decode_tape_as(bytes: &[u8], magic: [u8; 8]) -> Result<(Tape, Kinds, usize), String> {
    decode_in::<Admit>(bytes, magic)
}

/// **[`decode_tape_as`] as a holder vouches for the bytes** (a trusting
/// setup's, `docs/setup-phase.md` §3.2): no rule checked but what reading
/// needs, the counts the header's.
///
/// # Errors
///
/// The magic, totals the bytes cannot hold, a record cut short or of no kind.
pub fn decode_tape_vouched(bytes: &[u8], magic: [u8; 8]) -> Result<(Tape, Kinds, usize), String> {
    decode_in::<Vouched>(bytes, magic)
}

/// **What the decoder holds a tape's records to** ([`decode_in`]): every
/// rule ([`Admit`], [`decode_tape_as`]), or none ([`Vouched`]).
trait Rules {
    /// `rule`'s verdict, or none taken.
    fn check(rule: impl FnOnce() -> Result<(), String>) -> Result<(), String>;
}
enum Admit {}
enum Vouched {}
impl Rules for Admit {
    fn check(rule: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
        rule()
    }
}
impl Rules for Vouched {
    fn check(_: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
        Ok(())
    }
}

/// The tape part of `bytes` under the rules `R`, in one pass over the
/// records: its tape, its counts and where it ends.
fn decode_in<R: Rules>(bytes: &[u8], magic: [u8; 8]) -> Result<(Tape, Kinds, usize), String> {
    let mut r: Rdr = Need::new(bytes, |_| "artifact: truncated".into());
    let found: [u8; 8] = r.read(Reader::array)?;
    if RETIRED.contains(&found) {
        return Err(format!("artifact: {} is a retired format", String::from_utf8_lossy(&found)));
    }
    if found != magic {
        return Err("artifact: bad magic or version".into());
    }
    let h = Header::read(&mut r)?;
    h.fits(r.0.left())?;
    let Header { msgs, challenges, inputs, z_cells, n_rows, .. } = h;
    let n_nodes = h.n_nodes() as usize;
    // A tape with relations is no source tape: it names no committed cell.
    R::check(|| ensure(n_rows == 0 || z_cells == 0, || "artifact: a tape with relations counts no z cells".into()))?;

    let mut table = |n: u32| -> Result<Vec<[u8; 32]>, String> { (0..n).map(|_| r.read(Reader::array)).collect() };
    let matrices = table(h.n_matrices)?;
    let deferred = table(h.n_deferred)?;

    let mut dag = Dag::default();
    dag.reserve(n_nodes, h.n_terms as usize, h.n_consts as usize);
    let mut last: Option<u128> = None;
    for _ in 0..h.n_consts {
        let v = r.read(Reader::f128)?;
        R::check(|| ensure(last.is_none_or(|l| l < v.to_u128()), || "artifact: the constant pool does not ascend".into()))?;
        last = Some(v.to_u128());
        dag.push_value(v);
    }
    let pool = |dag: &Dag, i: u32| R::check(|| ensure((i as usize) < dag.n_consts(), || format!("artifact: constant {i} past the pool"))).map(|()| ConstId(i));

    // The reads (§3) and the schedule's order (§4): each read at its node,
    // each squeeze at its challenge's, in id order. `next_t` is the next
    // read's first element, `next_j` the next challenge.
    let mut events: Vec<(NodeId, Event)> = Vec::with_capacity(h.n_reads() as usize + challenges as usize);
    let (mut next_t, mut next_j) = (0u32, 0u32);
    let mut marks: Vec<NodeId> = Vec::with_capacity((h.kinds[COMMITTED_MUL] as usize).saturating_add(h.kinds[COMMITTED_LIN] as usize).min(n_nodes));
    // What a rule reads later: the elements a kind-0 read read, the records by
    // kind, the leaf refs, whether a node reaches a committed cell or a true value.
    let (mut padded, mut kinds, mut leaf_refs, mut hidden) = (Vec::new(), [0u32; 15], Vec::new(), Vec::new());
    for i in 0..n_nodes {
        // An operand: an earlier node.
        let earlier = |dag: &Dag, a: u32| R::check(|| ensure((a as usize) < dag.len(), || "artifact: node references a later node".into())).map(|()| NodeId(a));
        let kind = r.u8()?;
        let mut read = false;
        let node = match kind {
            0 => Node::Const(pool(&dag, r.u32()?)?),
            1 => {
                let x = r.u32()?;
                R::check(|| ensure(x < inputs, || format!("artifact: input {x} out of range")))?;
                Node::Input(x)
            }
            2 => {
                let x = r.u32()?;
                R::check(|| {
                    ensure(x < challenges, || format!("artifact: challenge {x} out of range"))?;
                    ensure(x <= next_j, || format!("artifact: challenge {x} is numbered before challenge {next_j}"))
                })?;
                if x == next_j {
                    next_j += 1;
                    events.push((NodeId(i as u32), Event::Squeeze));
                }
                Node::Challenge(x)
            }
            14 | 17 if n_rows > 0 => return Err(format!("artifact: node kind {kind} (a true value) on a tape with relations")),
            k @ (3 | 14) => {
                let x = r.u32()?;
                R::check(|| {
                    ensure(x < next_t, || format!("artifact: element {x} is named before its read"))?;
                    ensure(k != 14 || padded[x as usize], || format!("artifact: true value names element {x}, which no kind-0 read reads"))
                })?;
                if k == 3 { Node::Msg(x) } else { Node::Truth(x) }
            }
            k @ (16 | 17) => {
                let (rk, tag, arity) = (r.u8()?, r.u8()?, r.u8()?);
                R::check(|| {
                    ensure(crate::channel::Tag::is_protocol_tag(tag), || format!("artifact: tag {tag:#04x} outside the registry"))?;
                    ensure(arity != 0 && arity as usize <= MAX_ARITY, || format!("artifact: arity {arity} out of range"))
                })?;
                let ev = match rk {
                    0 => Event::ReadMsg { tag, arity },
                    6 if k == 16 => Event::ReadClear { tag, arity },
                    6 => return Err("artifact: a true value of an unpadded read".into()),
                    k => return Err(format!("artifact: unknown read kind {k}")),
                };
                let t = next_t;
                next_t =
                    next_t.checked_add(u32::from(arity)).filter(|&n| n <= msgs).ok_or("artifact: the reads claim more elements than the message counter")?;
                R::check(|| {
                    padded.resize(next_t as usize, rk == 0);
                    Ok(())
                })?;
                events.push((NodeId(i as u32), ev));
                read = true;
                if k == 16 { Node::Msg(t) } else { Node::Truth(t) }
            }
            4 => {
                let (call, out) = (r.u32()?, r.u32()?);
                R::check(|| {
                    leaf_refs.push((call, out));
                    ensure(call < h.n_calls, || format!("artifact: leaf ref to call {call} out of range"))
                })?;
                Node::Leaf { call, out }
            }
            5 => return Err("artifact: node kind 5 (the binary sum) is retired: a sum is kind 15".into()),
            k @ (6 | 18) => {
                if k == 18 {
                    marks.push(NodeId(i as u32));
                }
                let (a, b) = (earlier(&dag, r.u32()?)?, earlier(&dag, r.u32()?)?);
                R::check(|| {
                    ensure(a != b, || "artifact: a product of a node with itself (a square is kind 9)".to_string())?;
                    ensure(dag.const_value(a).is_none() && dag.const_value(b).is_none(), || "artifact: a product by a constant (a scaling is kind 15)".into())
                })?;
                Node::Mul(a, b)
            }
            8 if n_rows > 0 => return Err("artifact: node kind 8 (a committed cell) on a tape with relations".into()),
            8 => {
                let x = r.u32()?;
                R::check(|| ensure(x < z_cells, || format!("artifact: z cell {x} out of range")))?;
                Node::Z(x)
            }
            9 => Node::Sq(earlier(&dag, r.u32()?)?),
            k @ (10 | 11) => return Err(format!("artifact: node kind {k} (a row atom) is retired")),
            12 => return Err("artifact: node kind 12 (a pad atom) is retired".into()),
            13 => {
                let (a, k) = (earlier(&dag, r.u32()?)?, r.u32()?);
                R::check(|| ensure((2..=MAX_FROB).contains(&k), || format!("artifact: a Frobenius power 2^{k}, outside 2..=127")))?;
                Node::Frob(a, k)
            }
            k @ (15 | 19) => {
                let lin = read_lin::<R>(&mut r.0, &mut dag)?;
                R::check(|| ensure(dag.n_terms() as u64 <= u64::from(h.n_terms), || "artifact: header total n_terms disagrees with the records".into()))?;
                if k == 19 {
                    marks.push(NodeId(i as u32));
                }
                lin
            }
            k => return Err(format!("artifact: unknown node kind {k}")),
        };
        R::check(|| {
            let slot = kind_slot(node, read, marks.last() == Some(&NodeId(i as u32)));
            kinds[slot] += 1;
            ensure(kinds[slot] <= h.kinds[slot], || format!("artifact: header total of kind {} disagrees with the records", KINDS[slot]))?;
            hidden.push(matches!(node, Node::Z(_) | Node::Truth(_)) || dag.operands(node).any(|c| hidden[c.index()]));
            Ok(())
        })?;
        debug_assert_eq!(dag.len(), i);
        dag.nodes.push(node);
    }
    R::check(|| {
        for (slot, (&got, &want)) in kinds.iter().zip_eq(&h.kinds).enumerate() {
            total(&format!("of kind {}", KINDS[slot]), u64::from(got), want)?;
        }
        total("n_terms", dag.n_terms() as u64, h.n_terms)?;
        ensure(next_t == msgs, || "artifact: the message counter disagrees with the reads".into())
    })?;

    let node_at = |i: u32| R::check(|| ensure((i as usize) < dag.len(), || format!("artifact: node {i} out of range"))).map(|()| NodeId(i));

    let n_calls = h.n_calls as usize;
    let (mut n_params, mut n_args) = (0u64, 0u64);
    let mut calls: Vec<LeafCall> = Vec::with_capacity(n_calls);
    for idx in 0..n_calls {
        let id_len = r.u32()? as usize;
        let id = std::str::from_utf8(r.read(|r| r.take(id_len))?).map_err(|_| "artifact: leaf id is not utf-8".to_string())?.to_string();
        let n_param = r.u32()?;
        n_params += u64::from(n_param);
        R::check(|| ensure(n_params <= u64::from(h.n_params), || "artifact: header total n_params disagrees with the records".into()))?;
        let mut param = Vec::with_capacity((n_param as usize).min(r.0.left() / 16));
        for _ in 0..n_param {
            param.push(r.read(Reader::f128)?);
        }
        let n_arg = r.u32()?;
        n_args += u64::from(n_arg);
        R::check(|| ensure(n_args <= u64::from(h.n_args), || "artifact: header total n_args disagrees with the records".into()))?;
        let mut args = Vec::with_capacity((n_arg as usize).min(r.0.left() / 5));
        for _ in 0..n_arg {
            args.push(match r.u8()? {
                0 => {
                    let n = node_at(r.u32()?)?;
                    R::check(|| {
                        ensure(!hidden[n.index()], || format!("artifact: call {idx} reads node {}, which reaches a committed cell or a true value", n.index()))
                    })?;
                    Arg::Node(n)
                }
                1 => {
                    let (call, from, to) = (r.u32()?, r.u32()?, r.u32()?);
                    // A span may reference only an EARLIER call — calls
                    // run in schedule order — and must lie inside its
                    // outputs.
                    R::check(|| {
                        ensure((call as usize) < idx, || format!("artifact: span in call {idx} references call {call}"))?;
                        ensure(from < to && to <= calls[call as usize].outs, || format!("artifact: span {call}.{from}..{to} out of range"))
                    })?;
                    Arg::Span { call, from, to }
                }
                k => return Err(format!("artifact: unknown argument kind {k}")),
            });
        }
        let outs = r.u32()?;
        let matrix = match r.u32()? {
            NO_MATRIX => None,
            i => {
                R::check(|| ensure((i as usize) < matrices.len(), || format!("artifact: call {idx} references matrix {i}, table has {}", matrices.len())))?;
                Some(i)
            }
        };
        calls.push(LeafCall { id, param, inputs: args, outs, matrix });
    }
    R::check(|| {
        total("n_params", n_params, h.n_params)?;
        total("n_args", n_args, h.n_args)?;
        leaf_refs.iter().try_for_each(|&(call, out)| ensure(out < calls[call as usize].outs, || format!("artifact: leaf output {call}.{out} out of range")))
    })?;

    let checks = (0..h.n_checks).map(|_| node_at(r.u32()?)).collect::<Result<Vec<_>, _>>()?;
    let mut relations = Vec::with_capacity(n_rows as usize);
    let mut n_row_terms = 0u64;
    for j in 0..n_rows {
        let constant = node_at(r.u32()?)?;
        let n_terms = r.u32()?;
        n_row_terms += u64::from(n_terms);
        R::check(|| ensure(n_row_terms <= u64::from(h.n_row_terms), || "artifact: header total n_row_terms disagrees with the records".into()))?;
        let mut terms: Vec<(u32, NodeId)> = Vec::with_capacity((n_terms as usize).min(r.0.left() / 8));
        for _ in 0..n_terms {
            let (slot, coef) = (r.u32()?, node_at(r.u32()?)?);
            R::check(|| {
                ensure(terms.last().is_none_or(|(s, _)| *s < slot), || format!("artifact: relation {j}'s slots do not ascend"))?;
                ensure(padded.get(slot as usize).copied().unwrap_or(false), || {
                    format!("artifact: relation {j} names the pad of element {slot}, which no kind-0 read reads")
                })
            })?;
            terms.push((slot, coef));
        }
        relations.push(Relation { constant, terms });
    }
    R::check(|| total("n_row_terms", n_row_terms, h.n_row_terms))?;
    let outputs = (0..h.n_outputs).map(|_| node_at(r.u32()?)).collect::<Result<Vec<_>, _>>()?;
    let query_sets = decode_query_sets(&mut r, h.n_query_sets, (msgs, challenges, matrices.len() as u32))?;
    R::check(|| ensure(next_j == challenges, || "artifact: a challenge has no node: the schedule is not the nodes'".into()))?;
    let tape = Tape { dag, msgs, challenges, inputs, z_cells, events, calls, checks, relations, outputs, matrices, deferred, query_sets, marks };
    R::check(|| {
        total("n_roots", tape.roots().count() as u64, h.n_roots)?;
        crate::query::admit(&tape)
    })?;
    Ok((tape, Kinds::of_slots(h.kinds), bytes.len() - r.0.left()))
}

/// The query-set section (`docs/verifier-artifact-format.md` §2): `n` sets,
/// each set's runs inside the tape's counters (`msgs`, `challenges`), its
/// point challenges, its matrix in the table, its target kind `0`. The
/// rules are [`crate::query::admit`]'s.
fn decode_query_sets(r: &mut Rdr<'_>, n: u32, (msgs, challenges, n_matrices): (u32, u32, u32)) -> Result<Vec<crate::query::QuerySet>, String> {
    let mut out = Vec::with_capacity(n as usize);
    for i in 0..n {
        let run = |r: &mut Rdr<'_>, count: u32, what: &str| -> Result<std::ops::Range<u32>, String> {
            let (start, len) = (r.u32()?, r.u32()?);
            match start.checked_add(len) {
                Some(end) if end <= count => Ok(start..end),
                _ => Err(format!("artifact: query set {i} reads {what} {start}.. past the {count} the tape has")),
            }
        };
        let (root, queries) = (run(r, msgs, "elements")?, run(r, challenges, "challenges")?);
        let (log_domain, grind, rows) = (r.u8()?, r.u8()?, r.u32()?);
        let salted = match r.u8()? {
            0 => false,
            1 => true,
            k => return Err(format!("artifact: query set {i}'s salt flag is {k}")),
        };
        let point = (0..r.u8()?)
            .map(|_| match r.u32()? {
                c if c < challenges => Ok(c),
                c => Err(format!("artifact: query set {i}'s point reads challenge {c}, past the {challenges} the tape has")),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let fold_grind = r.u8()?;
        let target = match r.u8()? {
            0 => {
                let matrix = r.u32()?;
                if matrix >= n_matrices {
                    return Err(format!("artifact: query set {i} references matrix {matrix}, table has {n_matrices}"));
                }
                crate::query::Target::Code { matrix, message: run(r, msgs, "elements")? }
            }
            k => return Err(format!("artifact: query set {i}'s target is of unknown kind {k}")),
        };
        out.push(crate::query::QuerySet { root, queries, log_domain, grind, rows, salted, point, fold_grind, target });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::F128;
    use crate::trace::Build;

    fn f(v: u128) -> F128 {
        F128::from_u128(v)
    }

    /// Header field `i` of `bytes` (§2.1).
    fn field(bytes: &[u8], i: usize) -> u32 {
        u32::from_le_bytes(bytes[8 + 4 * i..12 + 4 * i].try_into().unwrap())
    }

    /// The node records `bytes` declare.
    fn n_nodes(bytes: &[u8]) -> u32 {
        (6..21).map(|i| field(bytes, i)).sum()
    }

    /// Where `bytes`' node table starts: after the header, the tables and
    /// the pool.
    fn nodes_at(bytes: &[u8]) -> usize {
        8 + 33 * 4 + 32 * (field(bytes, 29) + field(bytes, 30)) as usize + 16 * field(bytes, 5) as usize
    }

    fn sample() -> Tape {
        let nb = Build::default();
        let m0 = nb.msg(0);
        let r = nb.ch(0);
        let x = nb.input(0);
        let shared = nb.mul(r, m0);
        // `shared` appears in both the check and the output, so the
        // round-trip also exercises subtree sharing.
        let check = nb.add(shared, x);
        let leafed = nb.leaf(0, 0);
        // The mask's squeeze and a committed cell, appended so the earlier
        // indices stay put.
        let rho = nb.ch(1);
        let z0 = nb.z(0);
        // Written in canonical form (§4: a commutative node's operands by
        // rank, the constant first), so the decoded tape is this one.
        let row = nb.add(nb.c(f(3)), nb.mul(rho, z0));
        Tape {
            events: Vec::new(),
            marks: Vec::new(),
            msgs: 1,
            challenges: 2,
            inputs: 1,
            z_cells: 1,
            calls: vec![
                LeafCall {
                    id: "core.eq_table".into(),
                    param: vec![f(7)],
                    inputs: vec![Arg::Node(shared)],
                    outs: 2,
                    // The first call's context is the table's one matrix.
                    matrix: Some(0),
                },
                // The second call takes the first's outputs as a span —
                // the compressed table handoff.
                LeafCall { id: "core.eq_table".into(), param: vec![], inputs: vec![Arg::Span { call: 0, from: 0, to: 2 }], outs: 4, matrix: None },
            ],
            checks: vec![check, row],
            relations: Vec::new(),
            outputs: vec![shared, leafed],
            matrices: vec![[9u8; 32]],
            deferred: vec![[10u8; 32], [11u8; 32]],
            query_sets: Vec::new(),
            dag: nb.dag(),
        }
        .scheduled(&[Event::ReadMsg { tag: 0x04, arity: 1 }, Event::Squeeze, Event::Squeeze])
    }

    #[test]
    fn round_trips_and_hashes_stably() {
        let t = sample();
        let bytes = encode_tape(&t);
        let art = decode(&bytes).expect("decode");
        assert_eq!(art.tape.dag.len(), t.dag.len());
        assert_eq!(art.tape.matrices, vec![[9u8; 32]]);
        assert_eq!(art.tape.deferred, vec![[10u8; 32], [11u8; 32]]);
        assert_eq!(art.tape.calls[0].matrix, Some(0));
        assert_eq!(art.tape.calls[1].matrix, None);
        assert_eq!(art.hash, hash(&bytes));
        // Canonical: re-encoding the decoded tape is byte-identical.
        assert_eq!(encode_tape(&art.tape), bytes);
    }

    /// The canonical form is what decoding its bytes gives back, and
    /// written again it is the same bytes, on every sample.
    #[test]
    fn the_canonical_form_is_its_decoding() {
        for t in [sample(), source_sample(), relation_sample(), crate::testing::neutral_rewrite(sample(), 1)] {
            let (c, bytes) = (Canonical::of(&t), encode_tape(&t));
            assert_eq!(*c, decode_tape(&bytes).expect("decodes").0);
            assert_eq!(encode_tape(&c), bytes);
        }
    }

    /// **[pin]** The encoding sees no operand order (§4, "Canonical node
    /// table"): a verifier that builds `a·b` and then `b·a` encodes to the
    /// bytes of one that builds them the other way round, even where the
    /// product is the first thing to reach `a` and `b`, so the operands'
    /// own numbering is at stake and not just the record's order.
    #[test]
    fn the_encoding_is_independent_of_operand_construction_order() {
        let nb = Build::default();
        use crate::sym::Arith;
        use crate::trace::Trace;
        let build = |swap: bool| {
            let mut d = Trace::new();
            let (a, b, c) = (d.input(f(2)), d.input(f(3)), d.input(f(5)));
            let (x, y) = if swap { (b.mul(&a), a.mul(&b)) } else { (a.mul(&b), b.mul(&a)) };
            let s = if swap { c.add(&y) } else { y.add(&c) };
            let t = if swap { s.mul(&x.square()) } else { x.square().mul(&s) };
            d.output(&y);
            d.output(&t);
            d.output(&x);
            encode_tape(&d.take_tape())
        };
        assert_eq!(build(false), build(true));

        // Nor does it see sharing: two equal subtrees built apart are one
        // record, in either operand order.
        let m0 = || nb.msg(0);
        let r = || nb.ch(0);
        let tape = |check: NodeId, out: NodeId| {
            Tape { msgs: 1, challenges: 1, checks: vec![check], outputs: vec![out], dag: nb.dag(), ..Tape::default() }
                .scheduled(&[Event::ReadMsg { tag: 0x04, arity: 1 }, Event::Squeeze])
        };
        let one = tape(nb.add(nb.mul(m0(), r()), m0()), nb.mul(r(), m0()));
        let other = tape(nb.add(m0(), nb.mul(r(), m0())), nb.mul(m0(), r()));
        let bytes = encode_tape(&one);
        assert_eq!(bytes, encode_tape(&other));
        assert_eq!(decode(&bytes).unwrap().tape.outputs.len(), 1);
        assert_eq!(n_nodes(&bytes), 4, "m0, r, m0·r, the sum");
    }

    /// A constant is one record per value, as a root and as an operand.
    #[test]
    fn a_constant_root_is_its_class() {
        let nb = Build::default();
        let c = || nb.c(f(9));
        let tape =
            Tape { inputs: 1, checks: vec![nb.mul(c(), nb.input(0)), c()], outputs: vec![c(), nb.add(c(), nb.input(0))], dag: nb.dag(), ..Tape::default() };
        let bytes = encode_tape(&tape);
        // input 0, 9, 9·x, 9 + x.
        assert_eq!(n_nodes(&bytes), 4);
        assert_eq!(field(&bytes, 5), 2, "the pool: 1 and 9");
    }

    /// A call may only reference a matrix the table has (else the fault would
    /// surface mid-run, or as a wrong matrix once a store answers by index).
    #[test]
    fn a_call_may_not_reference_a_matrix_the_table_lacks() {
        let mut t = sample();
        t.calls[0].matrix = Some(1); // the table holds exactly one entry
        let err = decode(&encode_tape(&t)).unwrap_err();
        assert!(err.contains("references matrix 1"), "{err}");

        // And the sentinel is not an index: a table of zero matrices with
        // every call unreferenced is fine.
        let mut empty = sample();
        empty.matrices.clear();
        empty.calls[0].matrix = None;
        assert!(decode(&encode_tape(&empty)).is_ok());
    }

    #[test]
    fn the_validator_rejects_what_it_must() {
        let t = sample();
        let good = encode_tape(&t);

        // Bad magic.
        let mut bad = good.clone();
        bad[0] ^= 1;
        assert!(decode(&bad).unwrap_err().contains("magic"));

        // Truncation, everywhere.
        for cut in [good.len() - 1, good.len() / 2, 9] {
            let e = decode(&good[..cut]).unwrap_err();
            assert!(e.contains("truncated") || e.contains("totals exceed the bytes"), "cut at {cut}: {e}");
        }
        // Trailing garbage.
        let mut long = good.clone();
        long.push(0);
        assert!(decode(&long).unwrap_err().contains("trailing"));

        // A read is of kind 0 or 6: the retired event kinds (a squeeze, a
        // call, a table, 5 and 7) and any other byte are refused.
        let first = nodes_at(&good);
        assert_eq!(good[first..first + 2], [16, 0], "the nodes open with a padded read");
        for k in [1u8, 2, 3, 4, 5, 7, 8] {
            let mut retired = good.clone();
            retired[first + 1] = k;
            assert!(decode(&retired).unwrap_err().contains(&format!("unknown read kind {k}")));
        }
        // Node kinds 5 and 7 are not nodes.
        let mut kind7 = good.clone();
        kind7[first] = 7;
        assert!(decode(&kind7).unwrap_err().contains("unknown node kind 7"));
        let mut kind5 = good.clone();
        kind5[first] = 5;
        assert!(decode(&kind5).unwrap_err().contains("kind 5 (the binary sum) is retired"));

        // A message counter that disagrees with the reads.
        let mut t3 = sample();
        t3.msgs = 2;
        assert!(decode(&encode_tape(&t3)).unwrap_err().contains("counter"));

        // The schedule is the nodes' order (§4): a challenge with no node,
        // and one numbered before an earlier one (the two records swapped),
        // are refused.
        let nb = Build::default();
        let two = Tape { challenges: 2, outputs: vec![nb.ch(0), nb.ch(1)], dag: nb.dag(), ..Tape::default() };
        let nb1 = Build::default();
        let one = Tape { challenges: 2, outputs: vec![nb1.ch(0)], dag: nb1.dag(), ..Tape::default() };
        assert!(decode(&encode_tape(&one)).unwrap_err().contains("has no node"));
        let mut swapped = encode_tape(&two);
        let at = swapped.windows(10).position(|w| w == [2, 0, 0, 0, 0, 2, 1, 0, 0, 0]).expect("the two challenges");
        swapped[at + 1] = 1;
        swapped[at + 6] = 0;
        assert!(decode(&swapped).unwrap_err().contains("numbered before challenge 0"));

        // A tag outside the protocol ranges: a fresh-sponge domain byte
        // (between the two ranges) and one past the second range.
        for bad in [0x20u8, 0x40] {
            let mut t4 = sample();
            t4.events[0].1 = Event::ReadMsg { tag: bad, arity: 1 };
            assert!(decode(&encode_tape(&t4)).unwrap_err().contains("registry"), "{bad:#04x}");
        }
        // The reserved second range is inside them: a byte there loads.
        let mut t5 = sample();
        t5.events[0].1 = Event::ReadMsg { tag: 0x3F, arity: 1 };
        assert!(decode(&encode_tape(&t5)).is_ok());

        // A committed cell past the declared count.
        let mut t9 = sample();
        t9.z_cells = 0;
        assert!(decode(&encode_tape(&t9)).unwrap_err().contains("z cell 0 out of range"));

        // A span pointing forward (a call may only consume EARLIER
        // outputs), and a span past its producer's outputs.
        let mut t5 = sample();
        t5.calls[0].inputs = vec![Arg::Span { call: 1, from: 0, to: 2 }];
        assert!(decode(&encode_tape(&t5)).unwrap_err().contains("references call"));
        let mut t6 = sample();
        t6.calls[1].inputs = vec![Arg::Span { call: 0, from: 0, to: 3 }];
        assert!(decode(&encode_tape(&t6)).unwrap_err().contains("out of range"));
    }
    /// **A tape that reads a `Cap` is a level's** (§10, "Presence"; §11
    /// L1): its tape part decodes, and says where it ends, but it is not
    /// an artifact alone — the level part follows it, and [`decode`]
    /// refuses the bytes. Clear or blinded, the tag decides.
    #[test]
    fn a_tape_that_reads_a_cap_is_a_proofs() {
        let cap = crate::channel::Tag::Cap as u8;
        for ev in [Event::ReadClear { tag: cap, arity: 2 }, Event::ReadMsg { tag: cap, arity: 2 }] {
            let t = Tape { msgs: 2, ..Tape::default() }.scheduled(&[ev]);
            let bytes = encode_tape(&t);
            assert!(reads_cap(&t));
            let err = decode(&bytes).unwrap_err();
            assert!(err.contains("a level's"), "{err}");
            // The tape part ends the bytes, and anything after it is the
            // caller's to read.
            let mut more = bytes.clone();
            more.extend_from_slice(&[1, 2, 3]);
            let (tape, end) = decode_tape(&more).expect("the tape part decodes");
            assert_eq!((encode_tape(&tape), end), (bytes.clone(), bytes.len()));
        }
        assert!(!reads_cap(&sample()));
    }

    /// The committed-cell KAT: a source tape of one check, `Z(0)`, under
    /// MORPSA20 (`python/morpsa/test_kats.py`).
    const Z_CELL_KAT: &str = concat!(
        "4d4f525053413230000000000000000000000000010000000000000000000000000000000000000000000000",
        "0000000000000000000000000100000000000000000000000000000000000000000000000000000000000000",
        "0000000000000000000000000000000000000000010000000000000000000000000000000000000000000000",
        "0000000001000000080000000000000000",
    );

    /// A source tape in miniature: a cap read (kind 6), two padded reads
    /// (kind 0), a squeeze, and one check over a true value:
    /// `Truth(2) + r·Msg(1)`.
    fn source_sample() -> Tape {
        let nb = Build::default();
        let r = nb.ch(0);
        let row = nb.add(nb.truth(2), nb.mul(r, nb.msg(1)));
        Tape { msgs: 3, challenges: 1, checks: vec![row], dag: nb.dag(), ..Tape::default() }.scheduled(&[
            Event::ReadClear { tag: 0x33, arity: 1 },
            Event::ReadMsg { tag: 0x0B, arity: 2 },
            Event::Squeeze,
        ])
    }

    /// [`source_sample`] with its check as a relation: `r·Msg(1) + Msg(2)`
    /// and the pad of element 2 at coefficient one.
    fn relation_sample() -> Tape {
        let nb = Build::default();
        let r = nb.ch(0);
        let constant = nb.add(nb.msg(2), nb.mul(r, nb.msg(1)));
        let terms = vec![(2, nb.c(F128::ONE))];
        Tape { checks: Vec::new(), relations: vec![Relation { constant, terms }], dag: nb.dag(), ..source_sample() }.scheduled(&source_sample().schedule())
    }

    /// **[pin] One grammar** (`docs/verifier-artifact-format.md` §3, §4): a
    /// true value names an element a kind-0 read read, on a tape with no
    /// relations; it and a committed cell are refused on a tape with some;
    /// the earlier series' magics are refused by name; the retired pad atom
    /// is refused (the read kinds are the validator's test).
    #[test]
    fn one_grammar_round_trips_and_refuses() {
        let t = source_sample();
        for magic in [MAGIC, CLEAR_MAGIC] {
            let bytes = encode_tape_as(&t, magic);
            assert_eq!(bytes[..8], magic);
            let (back, _, end) = decode_tape_as(&bytes, magic).expect("a source tape decodes");
            assert_eq!(end, bytes.len());
            assert_eq!(encode_tape_as(&back, magic), bytes, "canonical");
        }
        for old in RETIRED {
            let err = decode_tape_as(&[&old[..], &encode_tape(&t)[8..]].concat(), MAGIC).unwrap_err();
            assert!(err.contains("retired format"), "{err}");
        }
        // A true value of the cap's element, and past the elements.
        for t_bad in [0u32, 3] {
            let mut bad = source_sample();
            let nb = Build::on(bad.dag);
            bad.checks = vec![nb.add(nb.msg(1), nb.truth(t_bad))];
            bad.dag = nb.dag();
            let err = decode_tape(&encode_tape(&bad)).unwrap_err();
            let want = if t_bad == 0 { "no kind-0 read reads" } else { "named before its read" };
            assert!(err.contains(want), "true value of element {t_bad}: {err}");
        }
        // The retired pad atom: kind 12 where the true value's record was.
        let mut bytes = encode_tape(&t);
        let at: Vec<usize> = (0..bytes.len() - 4).filter(|&i| bytes[i..i + 5] == [14, 2, 0, 0, 0]).collect();
        assert_eq!(at.len(), 1, "one kind-14 record");
        bytes[at[0]] = 12;
        assert!(decode_tape(&bytes).unwrap_err().contains("node kind 12 (a pad atom) is retired"));
        // Kinds 8 and 14 beside a relation (G2, G3, R4).
        for (atom, what) in [(Node::Truth(1), "node kind 14"), (Node::Z(0), "node kind 8")] {
            let mut bad = relation_sample();
            bad.outputs = vec![bad.dag.push(atom)];
            let err = decode_tape(&encode_tape(&bad)).unwrap_err();
            assert!(err.contains(what), "{err}");
        }
        let mut bad = relation_sample();
        bad.z_cells = 1;
        assert!(decode_tape(&encode_tape(&bad)).unwrap_err().contains("no z cells"));
        let nb = Build::default();
        let cell = Tape { z_cells: 1, checks: vec![nb.z(0)], dag: nb.dag(), ..Tape::default() };
        let src = encode_tape(&cell);
        assert_eq!(morps_field::hex::encode(&src), Z_CELL_KAT, "the committed-cell KAT");
        assert!(decode_tape(&src).is_ok(), "a committed cell on a source tape");
    }

    /// **[pin] The relations section** (`docs/verifier-artifact-format.md`
    /// §5): it round-trips, its nodes are numbered after the checks' and
    /// before the outputs', and R1, R2 and R3 are refused.
    #[test]
    fn the_relations_section_round_trips_and_refuses() {
        let t = relation_sample();
        let bytes = encode_tape(&t);
        let (back, end) = decode_tape(&bytes).expect("decodes");
        assert_eq!(end, bytes.len());
        assert_eq!(back.relations.len(), 1);
        assert_eq!(encode_tape(&back), bytes, "canonical");
        // The relations' last bytes, before no outputs and an empty table
        // section: slot 2 and its coefficient's index.
        let tail = bytes.len();
        let n_nodes = n_nodes(&bytes);
        assert_eq!(bytes[tail - 8..tail - 4], 2u32.to_le_bytes());
        assert_eq!(bytes[tail - 4..tail], back.relations[0].terms[0].1.0.to_le_bytes());
        let mut r1 = bytes.clone();
        r1[tail - 4..tail].copy_from_slice(&n_nodes.to_le_bytes());
        assert!(decode_tape(&r1).unwrap_err().contains("out of range"));
        // R3: the cap's element, a kind-6 read.
        let mut r3 = bytes.clone();
        r3[tail - 8..tail - 4].copy_from_slice(&0u32.to_le_bytes());
        assert!(decode_tape(&r3).unwrap_err().contains("no kind-0 read reads"));
        // R2: two terms on one slot.
        let mut twice = relation_sample();
        let one = twice.dag.push_const(F128::ONE);
        twice.relations[0].terms = vec![(1, one), (1, one)];
        assert!(decode_tape(&encode_tape(&twice)).unwrap_err().contains("do not ascend"));
    }

    /// **A sum regrouped through a sum something else reads** (§4 step 2):
    /// `a + b` a product reads, and `a + b + c + d + e` recorded flat
    /// and as `(a + b) + c + d + e`, and `a + b + c` both ways — one table.
    /// The cases a compiled tape's neutral rewrites met (a linear node of
    /// two terms against five, two against three).
    #[test]
    fn a_regrouping_through_a_shared_sum_is_one_table() {
        for n in [5u32, 3] {
            let bytes = |grouped: bool| {
                let nb = Build::default();
                let v: Vec<NodeId> = (0..n).map(|i| nb.input(i)).collect();
                let ab = nb.add(v[0], v[1]);
                let p = nb.mul(ab, v[2]);
                let r = if grouped { v[2..].iter().fold(ab, |s, &x| nb.add(s, x)) } else { v[1..].iter().fold(v[0], |s, &x| nb.add(s, x)) };
                encode_tape(&Tape { inputs: n, outputs: vec![r, p], dag: nb.dag(), ..Tape::default() })
            };
            assert_eq!(bytes(true), bytes(false), "{n} terms");
        }
    }

    /// **[pin] The fold** (`docs/verifier-artifact-format.md` §4 step 2): a
    /// sum or scaling a linear node reads is taken into it, a shared one
    /// staying a node only for what else reads it, equal operands combine, a
    /// cancelled sum is the constant zero; and seeded neutral rewrites (term
    /// order and grouping, sharing, recording order) encode to the same bytes.
    #[test]
    fn linear_classes_fold_to_one_node() {
        let nb = Build::default();
        let (x, y, z) = (nb.input(0), nb.input(1), nb.input(2));
        let tape = |outputs| Tape { inputs: 3, outputs, dag: nb.dag(), ..Tape::default() };
        let lin = |t: &Tape, i: usize| match t.dag.node(t.outputs[i]) {
            Node::Lin(l) => t.dag.terms(l).iter().map(|&(a, c)| (t.dag.node(a), t.dag.value(c))).collect::<Vec<_>>(),
            n => panic!("not linear: {n:?}"),
        };
        // x + (y + z): one node of three terms; 3·(5·x): one term, 15.
        let one = decode(&encode_tape(&tape(vec![nb.add(x, nb.add(y, z)), nb.lin(&[(nb.lin(&[(x, f(5))]), f(3))])]))).unwrap().tape;
        assert_eq!(lin(&one, 0), [(Node::Input(0), F128::ONE), (Node::Input(1), F128::ONE), (Node::Input(2), F128::ONE)]);
        assert_eq!(lin(&one, 1), [(Node::Input(0), f(5) * f(3))]);
        // y + z a product reads stays a node for it, and its linear reader
        // takes its terms: x + y + z.
        let s = nb.add(y, z);
        let shared = decode(&encode_tape(&tape(vec![nb.add(x, s), nb.mul(s, x)]))).unwrap().tape;
        assert_eq!(lin(&shared, 0).len(), 3, "x, y and z: no linear node reads a linear node");
        // (x + y) + (x + z) = y + z; x + x = 0.
        let both = decode(&encode_tape(&tape(vec![nb.add(nb.add(x, y), nb.add(x, z)), nb.add(x, x)]))).unwrap().tape;
        assert_eq!(lin(&both, 0), [(Node::Input(1), F128::ONE), (Node::Input(2), F128::ONE)]);
        assert_eq!(both.dag.const_value(both.outputs[1]), Some(F128::ZERO));
        // A fold that cancels: (x + y) + z + (x + y) is z, which leaves
        // x + y one linear reader, folded in turn, and the form is its own
        // canonical form.
        let s = nb.add(x, y);
        let cancel = Tape { inputs: 4, ..tape(vec![nb.add(nb.add(s, z), s), nb.add(s, nb.input(3))]) };
        let bytes = encode_tape(&cancel);
        let back = decode(&bytes).unwrap().tape;
        assert_eq!(back.dag.node(back.outputs[0]), Node::Input(2));
        assert_eq!(lin(&back, 1).len(), 3, "x + y + w: the shared sum has one reader left, and is folded");
        assert_eq!(encode_tape(&back), bytes, "canonical");
        let t = tape(vec![nb.add(nb.add(x, nb.c(f(9))), nb.mul(nb.add(y, z), nb.add(x, nb.add(y, nb.c(f(4))))))]);
        let bytes = encode_tape(&t);
        for seed in 0..32 {
            assert_eq!(encode_tape(&crate::testing::neutral_rewrite(t.clone(), seed)), bytes, "seed {seed}");
        }
    }

    /// **[pin] A wrong header total is refused** (§2.1): each total moved
    /// by one or wrapped is a refusal, never a panic or an allocation it
    /// cannot back; `inputs` and `z_cells` are declarations, not totals.
    #[test]
    fn a_wrong_header_total_is_refused() {
        for t in [sample(), source_sample(), relation_sample()] {
            let good = encode_tape(&t);
            for i in (0..33).filter(|&i| i != 2 && i != 3) {
                for d in [1u32, u32::MAX, u32::MAX / 2] {
                    let mut b = good.clone();
                    let v = field(&b, i).wrapping_add(d);
                    b[8 + 4 * i..12 + 4 * i].copy_from_slice(&v.to_le_bytes());
                    // Which rule refuses depends on the field and the move, so no one refusal is named.
                    assert!(decode_tape(&b).and_then(|(t, _)| check_perms(&b, &t)).is_err(), "header field {i} moved by {d} accepted");
                }
            }
            let mut b = good.clone();
            b[8 + 4 * 21..12 + 4 * 21].copy_from_slice(&u32::MAX.to_le_bytes());
            assert!(decode_tape(&b).unwrap_err().contains("exceed the bytes"));
        }
    }

    /// **No byte of a tape part panics its decoder**: every bit of each
    /// sample flipped decodes or is refused, the header's totals and the
    /// linear records among them.
    #[test]
    fn every_flipped_bit_decodes_or_is_refused() {
        for t in [sample(), source_sample(), relation_sample()] {
            let good = encode_tape(&t);
            for bit in 0..8 * good.len() {
                let mut b = good.clone();
                b[bit / 8] ^= 1 << (bit % 8);
                let _ = decode_tape(&b);
            }
        }
    }

    /// **A malformed linear node or product is refused** (§4, kinds 6 and
    /// 15): no term, operands out of order or later, a coefficient past the
    /// pool or zero, a product by a constant, and the retired binary sum.
    #[test]
    fn a_malformed_linear_node_is_refused() {
        let nb = Build::default();
        let (x, y) = (nb.input(0), nb.input(1));
        let outputs = vec![nb.c(F128::ZERO), nb.add(x, y), nb.lin(&[(x, F128::ONE), (y, f(7))]), nb.mul(x, y)];
        let good = encode_tape(&Tape { inputs: 2, outputs, dag: nb.dag(), ..Tape::default() });
        let back = decode_tape(&good).expect("decodes").0;
        // The pool is 0, 1 and 7; find the two linear records and the
        // product's: the sum's two unit terms, `x + 7·y`'s unit and weighted
        // runs of one, each operand its distance back.
        let at = nodes_at(&good);
        let find = |head: &[u8]| at + good[at..].windows(head.len()).position(|w| w == head).expect("the record");
        let (sum, mixed, mul) = (find(&[15, 2, 0]), find(&[15, 1, 1]), find(&[6]));
        let zero = (0..n_nodes(&good)).find(|&i| back.dag.const_value(NodeId(i)).is_some()).expect("the constant");
        let edited = |at: usize, v: u8| {
            let mut b = good.clone();
            b[at] = v;
            decode_tape(&b).unwrap_err()
        };
        assert!(edited(sum + 1, 0).contains("of no term"));
        assert!(edited(sum + 3, good[sum + 4]).contains("do not ascend"), "the operands swapped in distance");
        assert!(edited(sum + 3, 0x7F).contains("later node"));
        assert!(edited(mixed + 5, 9).contains("past the pool"));
        assert!(edited(mixed + 5, 0).contains("zero or one"));
        assert!(edited(mixed + 5, 1).contains("zero or one"));
        assert!(edited(mixed + 4, good[mixed + 3]).contains("operand twice"), "one operand in both runs");
        let mut b = good.clone();
        b[mul + 1..mul + 5].copy_from_slice(&zero.to_le_bytes());
        assert!(decode_tape(&b).unwrap_err().contains("product by a constant"));
        let mut five = good.clone();
        five[sum] = 5;
        assert!(decode_tape(&five).unwrap_err().contains("binary sum"));
    }

    /// **[pin] Squares have one spelling and a chain one node**
    /// (`docs/verifier-artifact-format.md` §4): `x·x` is written as a square,
    /// and `Mul(a, a)` refused; a chain of squares whose interior only the
    /// next square reads is one kind-13 node, and a square something else
    /// reads ends its chain; the exponent's range is refused.
    /// **Kinds 18 and 19** (§4): a committed product and a committed
    /// linear node are kind 6's and kind 15's records under their own kind
    /// byte, counted by their own header totals, decoded with their marks
    /// and encoded back byte for byte; a decoder holds them to kind 6's and
    /// 15's rules.
    #[test]
    fn committed_nodes_round_trip_and_keep_their_rules() {
        let nb = Build::default();
        let (x, y) = (nb.input(0), nb.input(1));
        let p = nb.mul(x, y);
        let s = nb.add(p, nb.mul(p, x));
        let t = Tape { inputs: 2, outputs: vec![s], dag: nb.dag(), ..Tape::default() };
        let c = Canonical::of(&t);
        let product = c.dag.iter().find(|(_, n)| matches!(n, Node::Mul(..))).map(|(i, _)| i).expect("a product");
        let linear = c.outputs[0];
        let bytes = c.marked(vec![linear, product]).bytes(MAGIC);
        assert_eq!(
            (field(&bytes, 6 + 5), field(&bytes, 6 + 13), field(&bytes, 6 + 10), field(&bytes, 6 + 14)),
            (1, 1, 0, 1),
            "a product and a committed product, a committed linear node"
        );
        let back = decode_tape(&bytes).expect("decodes").0;
        assert_eq!(back.marks, vec![product, linear], "the marks, ascending");
        assert_eq!(encode_tape(&back), bytes, "encoded back byte for byte");
        let at = nodes_at(&bytes);
        let find = |k: u8| at + bytes[at..].iter().position(|&b| b == k).expect("the record");
        let mut bad = bytes.clone();
        let m = find(18);
        let first = bad[m + 1..m + 5].to_vec();
        bad[m + 5..m + 9].copy_from_slice(&first);
        assert!(decode(&bad).unwrap_err().contains("itself"), "a committed product is kind 6's record");
        let mut bad = bytes.clone();
        let l = find(19);
        bad[l + 1] = 0;
        bad[l + 2] = 0;
        assert!(decode_tape(&bad).unwrap_err().contains("a linear node of no term"), "a committed linear node is kind 15's record");
    }

    /// **[pin] A chain counts reached classes only** (§4 step 3): step
    /// 2b leaves `x²·y²` behind as the square of `x·y`, and with it the
    /// square of `x = w²`, which no root reaches. Counted, it ended `x`'s
    /// chain from above, so `x` went unranked, tied with `y` (rank 0), and
    /// the record order followed the order `x·y` was built in.
    #[test]
    fn an_unreached_square_ends_no_chain() {
        let bytes = |swap: bool| {
            let nb = Build::default();
            let (y, w) = (nb.input(0), nb.input(1));
            let x = nb.sq(w);
            let p = if swap { nb.mul(y, x) } else { nb.mul(x, y) };
            let q = nb.mul(nb.sq(x), nb.sq(y));
            encode_tape(&Tape { inputs: 2, outputs: vec![p, q], dag: nb.dag(), ..Tape::default() })
        };
        assert_eq!(bytes(false), bytes(true), "the operand order of x·y");
    }

    /// **Step 2b** (§4): a product of two Frobenius powers at a common
    /// power is that power of the product, one class with the product
    /// itself: `x²·y²` beside `x·y` is a square of it.
    #[test]
    fn a_product_at_a_common_frobenius_power_is_one_class() {
        let nb = Build::default();
        let (x, y) = (nb.input(0), nb.input(1));
        let (p, q) = (nb.mul(x, y), nb.mul(nb.sq(x), nb.sq(y)));
        let t = Tape { inputs: 2, outputs: vec![p, q], dag: nb.dag(), ..Tape::default() };
        let c = Canonical::of(&t);
        assert_eq!(c.dag.iter().filter(|(_, n)| matches!(n, Node::Mul(..))).count(), 1, "one product");
        assert_eq!(c.dag.node(c.outputs[1]), Node::Sq(c.outputs[0]), "the other its square");
    }

    #[test]
    fn squares_collapse_and_mul_of_one_operand_is_refused() {
        let nb = Build::default();
        let x = || nb.input(0);
        let sq = |a: NodeId| nb.sq(a);
        let tape = |outputs| Tape { inputs: 1, outputs, dag: nb.dag(), ..Tape::default() };
        // `x·x`, operands of one class at two addresses.
        let product = encode_tape(&tape(vec![nb.mul(x(), x())]));
        assert_eq!(product, encode_tape(&tape(vec![sq(x())])), "one spelling");
        let mut bad = product.clone();
        let first = nodes_at(&bad) + 5;
        assert_eq!(bad[first], 9);
        bad[first] = 6;
        bad.splice(first + 5..first + 5, 0u32.to_le_bytes());
        assert!(decode(&bad).unwrap_err().contains("itself"));

        // x^(2^3) alone: one Frob of the input.
        let t3 = sq(sq(sq(x())));
        let bytes = encode_tape(&tape(vec![t3]));
        let art = decode(&bytes).unwrap();
        let node = |t: &Tape, i: usize| t.dag.node(t.outputs[i]);
        let Node::Frob(base, 3) = node(&art.tape, 0) else { panic!("one Frob") };
        assert_eq!(art.tape.dag.node(base), Node::Input(0));
        assert_eq!(encode_tape(&art.tape), bytes, "canonical");
        // The second square read too: x² ends a chain of its own, a Frob of
        // x² takes the rest.
        let s = sq(x());
        let top = sq(sq(s));
        let art = decode(&encode_tape(&tape(vec![top, s]))).unwrap();
        assert_eq!(node(&art.tape, 0), Node::Frob(art.tape.outputs[1], 2));
        assert!(matches!(node(&art.tape, 1), Node::Sq(_)));

        for k in [0u32, 1, 128] {
            let mut bad = encode_tape(&tape(vec![nb.node(Node::Frob(x(), 2))]));
            // The output's index ends the bytes.
            let n = bad.len();
            bad[n - 8..n - 4].copy_from_slice(&k.to_le_bytes());
            // The output's index follows the record; the exponent precedes it.
            let at = n - 4 - 4;
            assert_eq!(bad[at..at + 4], k.to_le_bytes());
            assert!(decode(&bad).unwrap_err().contains("Frobenius power"), "{k}");
        }
    }
}
