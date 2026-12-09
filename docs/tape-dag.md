# The tape as a flat node graph

**Status:** design, built: how
`morps_core::trace` holds a tape, builds it and lets readers walk it. The
byte format is [`verifier-artifact-format.md`](verifier-artifact-format.md)
§4.

## 1. Types

```text
pub struct NodeId(u32);            // typed: an index only a Tape resolves
pub enum Node {                    // 12 B: a tag and up to two u32s
    Const(ConstId), Input(u32), Challenge(u32), Msg(u32), Z(u32), Truth(u32),
    Leaf { call: u32, out: u32 },
    Lin(Terms), Mul(NodeId, NodeId), Sq(NodeId), Frob(NodeId, u32),
}
pub struct Dag {
    nodes: Vec<Node>,              // the graph; operands precede their node
    consts: Vec<F128>,             // Const's values, by ConstId
    terms: Vec<(NodeId, ConstId)>, // Lin's terms, by Terms span
}
pub struct Tape {
    pub dag: Dag,
    pub checks: Vec<NodeId>, pub outputs: Vec<NodeId>,
    /* reads, calls, matrices, deferred, tables */
}
```

**The invariant:** a node's operands come before it. `Dag::push(node) ->
NodeId` is the only constructor, and it checks that. So a tape is in
topological order by construction. A tape is also **straight-line**:
a leaf output comes after its call's node arguments, as a
recording makes it and the canonical form keeps it, so every reader of
values evaluates in one pass in id order (`verifier-artifact-format.md`
§4, §9).

**Reading:** a reader walks `tape.dag.node(id)` and matches
`Node::Mul(a, b)` or `Node::Lin(t)`, a linear node's operands its terms
(`Dag::terms`, `Dag::operands`). Its side tables are `Vec<T>` of
`tape.dag.len()`, indexed by `NodeId`, with no hashing. A reader that
numbers the nodes itself reads the tape's numbering instead, unless its
output reads its own order (§4).

## 2. Building it

- **The `Trace` domain** gives each recording a hash-cons table shared by
  every value it hands out (`Traced::origin`). That table owns the
  recording's `Dag`, and a `Traced` holds its table and a `NodeId`.
  Hash-consing keys a node on itself, a product's operands ascending and a
  linear node on its normal terms (`Cons::lin`): equal subexpressions are
  one `NodeId`. The program chooses those keys, so the table's maps are
  `FxHashMap`s (`morps_core::fxhash`).
- **A value outlives its recording.** After `take_tape` the old table is
  marked taken, and every later use of a value of it panics: two stale
  values cannot record into an orphan table, and a stale value cannot
  combine with the new recording's.
- **The artifact codec** decodes by pushing nodes in file order.
- **Concolic.** A `Traced` value carries its node and the run's concrete
  element, and `Arith::public` answers with the concrete value, even for a
  transcript-derived one, so every relation written against `Source` runs
  unmodified while tracing. It is a generation-time instrument, not a
  soundness-facing domain. The discipline returns as a test: arithmetic
  that escapes `Source` (a host-side fold on `public()` values, a table
  baked from challenges) re-enters as `Const` nodes whose values depend on
  the transcript, so two recordings of one shape on different proofs
  differ, and the determinism tests catch a precomputation that bypasses
  `Source::leaf`. A committed cell's concolic value is a placeholder zero.
- **Constants are protocol constants.** Every proof- or
  statement-dependent value is an indexed atom (at the chain scope even
  `tau` and `gamma` are inputs); a value the wire carries is a message read.
- **Folding.** In recursion every product becomes a committed cell of the
  parent and linear arithmetic linear rows, so a recording keeps the
  smallest honest graph: an operation on constants alone is one `Const`;
  `x + 0 = x`, `x · 1 = x`, `x · 0 = 0` are applied; a sum and a product
  by a constant are one `Lin` with normal terms. Folding reads only whether
  an operand is a `Const`, never a run's value, so equal shapes give equal
  tapes.

## 3. The recording and its compaction

- **One table a recording** (`trace::Cons`, the hash-cons the compile's
  `p` program and the artifact's flattening use too): the `Dag`, an index
  from a node's key to its id, and the constants by value. A constant
  operand enters the table when it is first combined with a recorded
  value; a constant alone carries no table.
- **Atoms are interned** with the operations. A recording names each
  message, challenge, input and leaf output once, so a product built from
  an atom `Trace::atom` hands back is the product built from the original
  atom.
- **`take_tape` compacts** (`Tape::compact`): the cone of `Tape::roots`
  (call arguments, checks, relations, outputs, tables' nodes) in id order,
  renumbered. Two recordings of one shape give equal tapes, field by
  field, and a taken tape holds only what its roots reach.
- **A taken table refuses.** Its handle holds no table; recording into it
  or reading a node through it panics, and a value of it combined with a
  value of the new table panics as values of two recordings do.

## 4. The readers

Every reader walks by id. A cone is `Dag::cone`: a stack walk from the
roots, returned ascending.

| reader | how it walks |
|---|---|
| encoder `Flatten` (`artifact.rs`) | classes by id over the roots' cone; numbered on a work stack, a leaf output after its call's arguments (`verifier-artifact-format.md` §4) |
| decoder | `Dag::push` in file order |
| audit | one cone of every root; degrees and reader counts as `Vec`s |
| interp's run, `leaves_read_inputs_but` | one pass in id order (`Dag::values`, a `Vec` written once a node), a call made at its first output |
| `relate` | parts and adjoints as `Vec`s by id; the reverse pass walks the cone descending |
| decider `undecided` | one cone an output |
| compile `Truth` | `Dag::values`, the evaluator interp uses |
| compile `Graph` | the canonical tape's ids |
| `derived_values` (example) | the tape's ids |

A dense memo is bounded by the tape, so no reader keeps a reader count.

**What the audit prices** (`morps_core::audit`). It answers statically,
with no proof, sponge or leaf, what proving the tape inside a parent
costs. Every node but a `Const` is an atom of a class, and degrees
compose (`Add` the maximum, `Mul` the sum) memoized over the DAG; a node
counts only if a check reaches it. The hidden classes `msg` and `z` are
bounded by `zk-pads.md` §3.4 and their sum `msg_z` by the gate form
(§4.2); the `challenge` degree shapes the parent's circuit. An element of
a clear read is an atom of no class, degree 0, which a parent prices as
gates; a `Truth` atom is of class `msg`. `muls` is the shared `Mul`
count, `lins` the linear nodes (`recursion.md` §2.2), `calls` the leaf
census. A `core.linear_map` call takes the maximum of its inputs'
degrees and adds no gate or atom (`zk-lincheck.md` §7.4), the one
registry id the audit reads; every other leaf's outputs are opaque atoms.
Leaf internals are not priced: work moved out of a leaf into the tape
raises `muls` without making recursion dearer, so counts compare only
between tapes with the same calls.

**The compile reads the tape's order.** `Graph`'s ids are the canonical
tape's. The order is a function of the tape's bytes, so it is canonical
(`zk-pads.md` §4.8).

**One test builder.** `trace::Build` (under `testing`) pushes nodes as
written, with no folding or hash-consing, through `&self`, so expressions
nest. `Build::on(dag)` appends to a tape's own table. `Tape::rewrite` (also
under `testing`) maps
a tape onto a new table, a closure replacing the nodes it answers for.

## 5. The canonical form

The compile takes the source tape's canonical form, a `Canonical`
(`Canonical::of`): the encoder's flattening (`zk-pads.md`
§4.8) pushed straight into a new tape, with no bytes between, and
`level.system` is a function of it. `encode_tape` is that form written
plainly, so there is one canonicaliser and one writer, and decoding the
bytes gives the form back. A taken tape is not canonical: it keeps each
operation's operand order, its recording order and one record a
constant. Compiling it directly would move `level.system`, and the type
refuses it.
