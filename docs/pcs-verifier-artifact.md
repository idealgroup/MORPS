# The PCS verifier as an artifact, and a language for business logic

**Status:** design record, partly built. Built: the selector's weights
as tape nodes recorded from the accessors (§10.9). Not built: Part III, which is
ideas only. The query half on the tape is
[`query-sets.md`](query-sets.md), and the current code is
described by `docs/verifier-artifact-format.md` §3.1,
`docs/recursion.md` §11, `docs/hash-layout.md` and `docs/lowering.md`;
where this document and they differ, they are right. Only §10.9 and
Part III are kept; the section numbers are unchanged.

---

# Part II. The query half on the tape

## 10. Format, code and staging

### 10.9 The selector's weights are tape nodes recorded from the accessors

The selector's fixed structure is read through five **expanded
evaluations** a level (`morps_core::expanded::Expanded`), each a formula
(`docs/verifier-artifact-format.md` §4.1): the call's geometry and its
blocks' `Affine` nodes, which are the accessors the selector's terms
state. No closed form of the selector is written in verifier code: the
native verifier evaluates a block by walking its nodes' programs at the
field, and a recording records the same walk as the tape's own nodes,
tidied where it is recorded. The decider, `python/morpsa` and a parent
meet those nodes; none holds a stack, a file or a walk program for them.

**A block.** Block `b` is a 0/1 matrix `M_b` over `ν_rows` row bits and
`c_b` column bits, the sum of its `Affine` nodes (each an accessor's map,
`Map` or `Pair`). At a point it is its nodes' walks summed,

$$ \mathrm{blk}_b(x, y) = \sum_{n \in b} \widetilde{M_n}(x, y), $$

and at a constant row `c` its nodes' entries on that row, each
$$ \mathrm{eq}(y, \mathrm{col}) $$, a product over the free column
coordinates (the entries sorted by row once an evaluation, a memo a
node).

**The evaluation** (`morps_core::expanded::ExpandedCall`): the blocks' row
width `ν_rows`, their column widths `c_b`, and a reading.

| reading | inputs | outputs |
| --- | --- | --- |
| blocks | `x` (`ν_rows`), then `y_0 … y_{B−1}` (`c_b` each) | `B`: $$ \mathrm{blk}_b(x, y_b) $$ |
| weight | the free points, `f_j` of `ν_rows` for each output in order, then `y_0 … y_{B−1}`, then the scales `w_0 … w_{B−1}` | `O`: $$ \sum_b w_b \Big( \sum_{i < f_j} \mathrm{blk}_b(x_{j,i}, y_b) + \sum_{c \in \mathrm{cells}_j} \mathrm{blk}_b(\mathrm{bits}(c), y_b) \Big) $$ |

**The five evaluations**, each where its value is first read:

| evaluation | where | blocks | reading |
| --- | --- | --- | --- |
| the instance halves, per run | `select::run_select`, after the rounds | one block per accessor term, `M[high(x)][x]` | blocks at `x = r` |
| the lifted pair | the same | `Pair(local, high)`, one block | blocks at `(ρ, r)` |
| the successor | the `Hashes` run's carried `Y` half | `Σ_class Pair(src, dst)`, one block | blocks at `(r_m, r)`, `r_m` the landing |
| the `Preimages` weight | `split::run_split`, after its rounds | one block per weight term, `Σ_t M[low_t(x)][x]` | weight, one output at `r_state` |
| the `Hashes` weight | the chain's output layer, after its rounds | the same, over the landed terms | weight, five lane points and `κ` |

A **weight term** (`select::WeightTerm`) is the unit both a block and a
scale are: the in-block halves that share one point and one scale (a
claim's pieces under one instance half, or a carried term). The `Hashes`
weight's five outputs are the lanes $$ \widetilde W(\mathrm{at}_x) $$, the
`x` slots constants, and its sixth is
$$ \kappa = \langle W, \mathrm{rc} \rangle $$, the cells `z` of lane
`(0, 0)` whose round-constant bit is set.

**The transcript is unchanged.** An evaluation sends nothing, absorbs
nothing and draws nothing. `κ` enters the output layer's terminal as
$$ \kappa \cdot \prod_{j<9} r_j $$ over the nine dense rounds' challenges,
its rounds starting from `γ`.

**The prover reads its own tables.** The prover's sumchecks fold the dense
instance tables (`high.table`, `lifted_table`, `successor_table`) and read
the scales off them; the terminal identity pins them to the verifier's
evaluation, and `select::tests::the_instance_tables_are_their_formulas`
holds every term's table to its evaluation over the fixtures.

**Binding.** The evaluations' nodes are bytes of the tape, bound by the
artifact's hash.

---

# Part III. A language for business logic

## 12. What the two languages share, and what they do not

| | verifier tape | application (`Cs`) |
| --- | --- | --- |
| written as | one function over `Domain` | one function over `Cs` |
| meanings | `Native`, `Trace`, `Padded` | `Fill`, `Shape` |
| value | an element; a product is a gate | a bit; an AND is a gate |
| free operations | sum, constant, Frobenius | XOR, shift, rotation, any F₂-linear map |
| hashing | implicit: the transcript | explicit: `finish_hash` |
| witness | the proof's messages | payload bits of its own hashes |
| ends as | rows $$ (Az)(Bz) + Cz $$ of the parent's zerocheck | the same rows |
| serialized | the artifact, in the key | a raw CSR in a CART file |

They end in the same rows over the same `z`, whose cells are bits, and
an element is 128 of them. The differences are three: the application
has no transcript, the verifier has no bit sort, and only one of them
has a format.

## 13. Idea A: an application is a tape with no events

After Part II the tape has `hash`, `advice`, bit tables, `mux` and
`merkle.path`. That is most of what `Cs` offers:

| `Cs` | table layer |
| --- | --- |
| `new_hash` … `finish_hash` | `hash(APPLICATION, payload)` |
| `free`, `Preimage::input` | `advice` |
| `mux`, `when_equal` | `mux`, `assert_eq` |
| `xor`, shifts, `Field` reads | F₂-linear maps and slices of bit tables, free |
| `mul` (an AND) | a cellwise product of bit tables |
| `child_is`, `own_state_is` | sources for the child's state and the public item |
| an application's Merkle `path`, `update`, `insert` | `merkle.path` |

So an application is written against the same handle, in a tape with an
empty schedule. Its `Native` run is its witness generator and its
`Trace` run is its statement, which is the `Fill` / `Shape` pair as the
`Domain` pair. It is serialized in the artifact format, hashed into the
key the same way, read by the same three interpreters, and priced by the
same audit.

The strongest single case is the Merkle gadgets. An application's tree
proofs and the opening's paths are the same computation proved two ways:
unrolled rows in one, the steering in the other. One built-in serves
both, and an application's paths get the steering's cost.

**What it costs.** The table layer needs a cellwise bit product with a
parent reading (a zerocheck over the table, which the SC consumer's
Hadamard sumcheck is). The public item and the child's state need
sources. The validity flags (`docs/business-logic.md` §2.3) and the
stacked-transition selector need a home, most likely the generic
layer that hosts an application tape.

## 14. Idea B: a lower language with explicit hashes

The owner's suggestion: compile the verifier language down to a language
with explicit hashes, and write business logic there.

That lower language exists implicitly. A parent proves a child's tape by
making its sponge explicit: `absorb::place` places every read and
squeeze as bytes of transcript-class hash blocks (`absorb::Image`),
`padded::Placement` reads messages and challenges as atoms on those blocks,
and the fixed-bytes claims pin the framing. The result is: cells, hash
instances by class, atoms that are bits of preimages and digests, rows.
`AppRows`' atoms (`Preimage`, `Digest`, `One`, `Own`) are the same
vocabulary.

The idea is to make that compile product one named type, the
**statement form**:

```text
classes   each hash class: tag, blocks, salted
hashes    each instance's class
atoms     One | a public input | a committed cell | a preimage bit | a digest bit
rows      (A, B, C) over atoms; zero rows; table claims by engine
```

A verifier tape lowers to it (read = a preimage slot of the transcript
class, squeeze = digest lanes, key and framing = fixed bytes). An
application emits it directly. The pass's input and `AppRows` become one type,
so the cell pass and the CSR compaction cover applications without being written again.

**The sponge should not become explicit in the serialized tape.** The
artifact fixes when and what is absorbed and never how Keccak permutes
(`docs/verifier-artifact.md` §6); every interpreter shares one sponge.
Unrolling it would multiply the tape's size and give each interpreter a
framing to get wrong. The explicit form is the compile's output, not the
verifier's source.

**A and B are one design.** A says what an application is written in
(the tape's table layer, no events). B says what both compile to (the
statement form). The recommendation is both: one source language with an
optional schedule, one compile target.

## 15. Idea C: uniform axes instead of row dumps

An application's row matrix is the same few gadgets (a 64-bit add, a
compare, a path step) written out once per use. The table layer's axes
are the fix that the query half needed too: a cellwise operation over a
table of `n` words is one record on the tape and one zerocheck over the
table in a parent, with the row family's matrix a Kronecker product CART
already has (`Kron`, block replication). This is the "word-level CART
descriptor" `docs/business-logic.md` §12.2 leaves open, arrived at from
the other side.

It is worth stating as the common finding of Parts II and III: **what
both languages lack is a uniform axis.** The query half is one small
check repeated over queries; an application is a few gadgets repeated
over words and tree levels.

## 16. Idea D: the surface

A typed layer over the bit tables, embedded in Rust:

- words and bytes as types (`U64`, `Bytes<N>`, `Digest`), with the cost
  model in the types: `^` and rotations free, `&` and `+` a gate a bit;
- records derived onto 128-byte preimages (today `Field { byte, len }`
  by hand), so a transition reads `old.count` and not a byte range;
- `Out<B>` kept as it is: a digest obtainable only from a hash, which is
  what makes a child's state unforgeable by a dummy.

An external textual language was considered and is not recommended: it
adds a parser and a compiler to what must be trusted or verified, and
the embedded form already gives one source with several meanings. A
disassembler from the artifact to text, for review, is cheap and worth
having.

A universal VM stays rejected (`docs/business-logic.md` §11).

## 17. Open questions

1. **A bit sort among F nodes, or bits only in tables?** Tables suffice
   for vectorised logic. Scalar control bits (a validity flag, a
   selector) may want a node of their own.
2. **Where the application sits in the key.** One artifact with an
   application section, or the application's artifact hash as a declared
   entry of the level's. The key must bind every generated matrix, which
   the Fiat–Shamir diagonalization review found applications reopen.
3. **Order.** Part II can land without Part III. Part III's Idea A needs
   Part II's steps 1 and 2.

## 18. What was not checked

- The application code was read through a survey only.
- No soundness argument for a built-in's lowering is given here; each is
  a lemma owed.
- Zero
  knowledge for advice tables under the hiding layout (the salt, the
  query padding) was not worked through beyond noting that they are
  shape data today.
