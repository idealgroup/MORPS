# The verifier artifact format, `MORPSA20` and `MORPSC20`

**Status:** normative spec. Last checked against code 2026-11-27 (the 20
series: the 19 series with the level part's group list in place of its
arity and capacity, and every key its family's, `docs/family-key.md`; the 19 series: the 18 series — one n-ary linear node, a constant pool, the
header's totals, the reads in the node table and the level's walk facts; the leaves a verifier evaluates directly recorded as nodes —
with a parent's committed nodes marked as kinds 18 and 19 (§4.2), a fold
that leaves no linear node reading one, and products one class up to a
common Frobenius power (§4, steps 2 and 2b)).

This document is **normative**: an interpreter in any language is
written against it, not against the Rust. The reference implementation
is `morps_core::artifact` (encoder, decoder, validator of the tape part)
with `morps_core::interp` as the reference interpreter, and
`morps_artifact::artifact` for a level's level part and tape rules (§10, §11). Where this document
and the code disagree, the document wins and the code is wrong. Design
rationale is in `docs/verifier-artifact.md`; none of it is needed to
implement this page.

**Versioning.** A tape-only artifact (no `Cap`, no level part: a
protocol's traced textbook verifier, such as the Keccak chain's, or the
compile's canonical form of a source tape) and a padded level's artifact
are `MORPSA20`. A clear level's (`docs/zk-pads.md` §9.1) is `MORPSC20`.
A level's artifact is its **compiled tape** and its level part (§10).
Every other magic is refused, `MORPSA11` to `MORPSA19` and `MORPSC12`
to `MORPSC19` among them. Any change to this page's encoding, or to the meaning of
anything already in it, bumps the magic.
The leaf registry (§7) is append-only within a version: a new id is
appended without a bump, an id is never renamed or reused, and a leaf's
semantics never change under its id (a change takes a new id or a bump).
Retiring an id, read kind or node kind takes it out of circulation
permanently and moves no byte, so it bumps nothing.

## 1. Model

An artifact describes one verifier of one instance shape as a
straight-line program: a table of nodes in which everything a node
depends on comes before it (§4). Its atoms include every element the
proof sends and every challenge the sponge squeezes, in transcript order,
so the node order **is the schedule**: the interleaving of tag-framed
proof reads and challenge squeezes that touches the Fiat–Shamir sponge
after the label and the key (§9). A read is itself a node record (§3),
so a reader meets every transcript event where the node table places it.
Some nodes are
declared *checks* (they must vanish), some state *relations* (§5.1: a
constant part and coefficients on committed pads, which a level's opening
decides) and some *outputs* (they are what the run produces).

A **level's** artifact carries a third part, the **level part** (§10):
its groups (each its children's role in the level's family, their count,
their mode and their `Aux` capacity), the shape of the application it
proves, the facts of its own walk a setup reads, and the geometry of the
commitment its tape opens. It is not a
program: no node names it, and no verifier reads
it — a level's verifier reads the proof and the tape alone. A setup reads
it, and the key commits to it
because it hashes the bytes (§8).

One input stream feeds a run: the **proof** (tag-framed messages, read
by the read nodes of §3). The artifact counts it and does not hold
it. The run's inputs (node kind 1) are the elements of the public item
its transcript absorbed (§8, §9), never other caller data. Statement data
that a standalone verifier binds, such as a standalone lincheck's
header, is absorbed by whoever constructs the transcript, before the
first read, as the key is (§9).

There are exactly two arithmetic operations, addition and
multiplication in $$ \mathbb{F}_{2^{128}} $$, the field of
`morps-field`: $$ \mathbb{F}_2[x]/(x^{128} + x^7 + x^2 + x + 1) $$
(the 0x87 polynomial basis), an element being 128 bits, serialized as
two little-endian `u64`s, low word first. This field definition is the
only arithmetic semantics in the format. There are no polynomials, no
protocols, and no control flow. A public precomputation the verifier
evaluates directly (an eq table, a selector's weights, the opening's orbit
derivation and its contraction of the relations) is ordinary nodes,
recorded where the tape is (§4.1); anything else intensional — a deferred
evaluation, a value per-proof context answers, a fixed map kept as data —
is a **leaf**, named in §7.

All multi-byte integers are little-endian. `u32` indices throughout.

## 2. Layout

| section | contents |
| --- | --- |
| magic | 8 bytes: `MORPSA20` for a tape-only artifact or a padded level's, `MORPSC20` for a clear level's (below) |
| header | 33 × `u32` (§2.1) |
| matrix table | `n_matrices` × 32 bytes (§6) |
| declared table | `n_deferred` × 32 bytes (§6.1) |
| constant pool | `n_consts` × 16 bytes (§2.2) |
| nodes | `n_nodes` records (§3, §4) |
| calls | `n_calls` records (§5) |
| checks | `n_checks` × `u32` node ids |
| relations | `n_rows` records (§5.1) |
| outputs | `n_outputs` × `u32` node ids |
| query sets | `n_query_sets` query-set records (§3.1) |
| level part | a level's artifact only — exactly when the tape reads a `Cap` message (§10) |

No padding, no alignment, no trailing bytes. Everything above the level
part is the **tape part**; an artifact's tape part and its tape
determine each other.

**The magic names the level's mode** (`morps_artifact::mode::PadMode::MAGIC`). `MORPSA20` is a **padded**
level's (`mode::Pads`): its pads are committed and it opens over the
hiding layout. `MORPSC20` is its **clear** twin's (`mode::Clear`): the
same schedule at zero pads, opened over the plain layout. `MORPSA20`
also covers a tape-only artifact, because nothing about one depends on a
mode: a tape says for itself whether it is a level (it reads a `Cap`,
§10). A loader accepts exactly the magics it knows, and decodes the
level part at the mode the magic names (`Artifact<M>`, which
refuses another mode's magic). A `MORPSC20` tape that reads no `Cap` is
refused (L1). A decider admits a `MORPSA20` or `MORPSC20` level,
decoding it once at the magic's mode and holding its `Content` and its
`ModeTag` (`morps_decider::Admitted`).
Relabelling one mode's artifact with the other's magic is refused by L10,
since a hiding mode salts its leaves and a plain one does not.

### 2.1 The header

Every total a reader needs to allocate each of its arrays once, before it
reads the sections, in this order:

| # | field | the total of |
| --- | --- | --- |
| 1 | `msgs` | field elements the reads claim |
| 2 | `challenges` | challenges squeezed |
| 3 | `inputs` | the run's inputs (§8, §9) |
| 4 | `z_cells` | committed cells a source tape names (§4) |
| 5 | `perms` | transcript permutations (below) |
| 6 | `n_consts` | constant pool entries (§2.2) |
| 7–21 | `n_kind[k]` | node records of each kind, for `k` in `0, 1, 2, 3, 4, 6, 8, 9, 13, 14, 15, 16, 17, 18, 19` in that order (§4); `n_nodes` is their sum, the reads are `n_kind[16] + n_kind[17]`, and a parent's `Aux` is `n_kind[18] + n_kind[19]` (§4.2) |
| 22 | `n_terms` | linear terms, over every kind-15 and kind-19 record |
| 23 | `n_calls` | calls (§5) |
| 24 | `n_params` | params, over every call |
| 25 | `n_args` | arguments, over every call |
| 26 | `n_checks` | checks |
| 27 | `n_rows` | relations (§5.1) |
| 28 | `n_row_terms` | relation terms, over every relation |
| 29 | `n_outputs` | outputs |
| 30 | `n_matrices` | matrix-table entries (§6) |
| 31 | `n_deferred` | declared-table entries (§6.1) |
| 32 | `n_query_sets` | query sets (§3.1) |
| 33 | `n_roots` | root positions (§4, step 1): the reads and challenges, then every relation's nodes, every call's node arguments, the checks and the outputs |

**`perms`** is the number of Keccak permutations the run's transcript
takes under an opening of one block (`docs/hash-function.md` §4; the
label of at most 64 bytes beside a key and a state): `absorb::place`'s
`Image::perms` of the schedule. A reader that opens with a longer label
computes its own.

**A wrong total is refused, never trusted.** A decoder first checks that
the totals fit the bytes: each count times the least size of its record
(a node 4 bytes, a term 1, a pool entry 16, a call 20, a parameter 16, an
argument 5, a check, output or relation-term id 4 or 8, a relation 8, a
matrix 32, a query set 30) summed with the header is at most the
artifact's length, with checked arithmetic, else `artifact: the header's
totals exceed the bytes`. Only then does it allocate, each array once and
exactly. Every total is then checked against what the sections hold: a
section that holds more records of a kind, terms, params, arguments or
relation terms than its total, or fewer by its end, is refused by the
total's name (`artifact: header total n_terms disagrees with the
records`); `perms` against the schedule's by a validating reader
(`artifact: header total perms`; `python/morpsa` reads it unchecked);
`n_roots` against the roots counted. No total is a reason to read past
the bytes, and none panics. A holder that vouches for its bytes (a
trusting setup, `morps_core::artifact::decode_tape_vouched`) checks the
magic and that the totals fit the bytes, and no other rule of this
document; it reads the records once and takes the header's totals as
the tape's counts.

### 2.2 The constant pool

Every field constant the tape names, as the value of a kind-0 node or as a
linear term's coefficient (§4), each 16 bytes, **strictly ascending** as
the unsigned 128-bit integers their bytes spell little-endian (a decoder
refuses a pool that does not ascend, so a value is one entry). A kind-0
node and a coefficient name an entry by its index. The canonical pool
holds exactly the values the canonical node table names.

## 3. Reads

A read is a node record (§4, kinds 16 and 17): its read kind byte,
`tag: u8` and `arity: u8`; read `k` claims the next `arity` message slots.
The reads appear in the node table in transcript order, each where the
schedule absorbs it, and each squeeze at its challenge's kind-2 node, so
**a reader walks the nodes and the events in one pass**: a kind-16 or
kind-17 record is a read, a kind-2 record naming the next challenge a
squeeze, and nothing is scanned, merged or sorted.

| read kind byte | meaning |
| --- | --- |
| 0 | a message of this kind, read from the proof and absorbed tag-framed. Its elements are **padded**: each has a committed pad in a padded level. Its kind-3 and kind-16 nodes are the elements as read, its kind-14 and kind-17 nodes their true values (§4) |
| 6 | the same for a message sent **unpadded**: its elements have no pad, so no node of kind 14 or 17 and no relation's slot may name them. The cap, the system's landing (`SystemLanding`, `0x38`) and the opening's messages are read this way |

Any other read kind byte is refused, under every magic (`MORPSA15` and
earlier held an events section, whose squeeze, call and table events, kinds
1, 2 and 8, the node order and the run now state).

Tag framing, absorption and squeezing are those of the transcript
sponge (`docs/hash-function.md` §4): a message is absorbed as
`tag ‖ elements` with no length prefix, the tag fixing the arity.

Constraints: `tag` in `0x04..=0x0F` or `0x30..=0x3F` (the protocol
ranges, `morps_core::channel::Tag::is_protocol_tag`); `1 ≤ arity ≤ 8`; the
read arities sum to `msgs`.

### 3.1 Query sets

A **query set** (`morps_core::query`, [`query-sets.md`](query-sets.md))
is one authenticated read of a committed oracle: its cap read, its
positions squeezed, its columns opened and authenticated there, folded
at a point and compared with a target. No node reads a set, so a set
makes no arithmetic. A record is, in order:

| field | encoding | meaning |
| --- | --- | --- |
| `root` | `u32` start, `u32` length | read elements: the cap, two an entry, `2^c` entries |
| `queries` | `u32` start, `u32` length | challenges: one a query, in squeeze order, repeats kept; position `j` is bits `0..log_domain` of challenge `j` |
| `log_domain` | `u8` | at most 40 |
| `grind` | `u8` | bits `64..64 + grind` of the first query challenge are zero; at most 64 |
| `rows` | `u32` | symbols in an opened column, at least one |
| `salted` | `u8`, 0 or 1 | each leaf hashed with a salt from the advice |
| `point` | `u8` count, a `u32` challenge index each | the fold point, LSB-first, `⌈log₂ rows⌉` challenges |
| `fold_grind` | `u8` | bits `64..64 + fold_grind` of the challenge after each point challenge are zero; at most 64 |
| target | `u8` kind 0, then `u32` matrix, `u32` start, `u32` length | the code `M` (a matrix-table index) and the message, read elements |

Any other target kind is refused. **Derived, not stored**: the path's
`L = log_domain − c` levels; the hash domains (`MERKLE_LEAF`,
`MERKLE_NODE`); and the nonces: the set's `PowNonce` is the last element
read before its first query squeeze, and, when `fold_grind > 0`, point
challenge `p`'s `FoldNonce` is the last element read before squeeze `p`.

**The check** (`morps_core::query::check`), in order: bits `64..128` of
the `PowNonce` zero (`pcs nonce`), then of each `FoldNonce` in round
order, the point reversed (`pcs fold nonce`, its index); the grind bits
of the first query challenge (`pcs grind`, 0), then of each point
challenge's successor (`pcs grind`, `1 + i`); the advice opened at the
positions: the columns `[q, rows]`, the salts `[q]` when salted, the
siblings `[q, L, 2]`, each in squeeze order with repeats; each column
hashed under `MERKLE_LEAF` (16 bytes an element, the salt in the side
channel) and walked up its `L` siblings by its position's bits under
`MERKLE_NODE`; each top equal to the root entry bits `L..` of its
position name (`pcs merkle`, 0); each column's fold
`Σ_r eq(point, r)·col[r]` equal to row `p` of `M` dotted with the message
zero-extended to `M`'s columns (`pcs query`, the query). A reader evaluates
`M`'s rows at the positions only and never forms `M·u`; a message longer
than `M`'s columns or a position past its rows is refused. Hashes are made
every leaf in squeeze order, then every path node, query-major, leaf level
first. A run checks the sets in order after its nodes (§9), one advice
block a set; a run that leaves advice unread refuses, as one that leaves
stream bytes. A level's tape holds one set, its opening's (§10.2).

**The rules** (`morps_core::query::admit`, and `python/morpsa`): a decoder
refuses a set that breaks one, by name, from the schedule and the node
table, nothing run. The decoder bounds every atom first.

| rule | the check |
| --- | --- |
| **query set** shape | at least one query, the shape above, the nonces placed (an element read before each squeeze they are taken at) |
| **Q1** one message | no read lies between its first and its last query squeeze |
| **Q2** messages first | its root and message are read before its first query squeeze; every point challenge is squeezed before it, and after the root is read |
| **Q3** no field use | its query challenges' kind-2 nodes are read by nothing: no node's operand, no check, relation, output or call argument |
| **D** distinct | when the fold grinds, no point challenge's successor is a query or a point challenge |

The positions are bits below 40 and the grinds bits from 64, so no grind
claim falls on a position bit by construction.

## 4. Nodes

Node `i` is the `i`-th record; operands MUST be `< i`. **The table is
straight-line:** everything a node depends on comes before it, so a run
evaluates it in one pass in id order (§9). A kind-4 node depends on its
call's node arguments, and on those of every call a span of its call reads
(§5), so they MUST be `< i`; a run refuses a tape that breaks this. A
decoder refuses a call's node argument that reaches kind 8, 14 or 17 (below).

**The transcript atoms are the schedule.** Every read is a kind-16 or
kind-17 record and every challenge has a kind-2 node, and in id
order they are the transcript's order: a challenge depends on every
message absorbed before it. A decoder refuses a tape on which they are
not: a kind-3 or kind-14 node names an element of a read already made; a
kind-2 node names a challenge squeezed already or the next one; and every
challenge has a node. A read's other elements are nodes only where
something reads them; a node naming an atom met already reads its value.

| kind byte | record | value |
| --- | --- | --- |
| 0 | `u32 < n_consts` | the constant pool's entry (§2.2) |
| 1 | `u32 < inputs` | external input, by index |
| 2 | `u32 < challenges` | squeezed challenge, by squeeze order |
| 3 | `u32` | proof field element `t`, by read order, of a read already made: the element as read, under every magic |
| 4 | `call: u32 < n_calls`, `out: u32 < calls[call].outs` | a leaf call's output |
| 6 | `a: u32, b: u32` | `node[a] · node[b]`; a decoder refuses `a = b` (a square is kind 9) and an operand of kind 0 (a product by a constant is kind 15) |
| 8 | `u32 < z_cells` | committed cell `k` of the level's `z` region (`sym::Slot::Z(k)`: the statement's block, then the committed accumulator claims, §10.3, §9). Source tapes only (below): the compile reads it as a hidden cell |
| 9 | `a: u32` | `node[a]²` — the Frobenius, and the only spelling of a square. Over F₂ it is a linear map, which is what a circuit reading the tape implements it as (`morps_core::audit` prices it as no multiplication gate and degree-preserving, and doubles the committed-cell degrees, since a squared committed value is a product cell) |
| 13 | `a: u32, k: u32` | $$ \mathrm{node}[a]^{2^k} $$, $$ 2 \le k \le 127 $$ (a decoder refuses any other `k`): `k` squarings, F₂-linear like kind 9 and priced as it is. An encoder writes it for a chain of squares (the canonical table, step 3) |
| 14 | `t: u32` | `Truth(t)`, the true value $$ x_t + m_t $$ of message element `t` of a read already made: the element as read plus its committed pad. `t` MUST be an element a kind-0 read read. Source tapes only (below) |
| 15 | `u`, `w`: varints; then `u` × `d`; then `w` × (`d`, `c < n_consts`), each a varint | the **linear node** $$ \sum_{i<u+w} c_i\cdot\mathrm{node}[x_i] $$, its terms a **unit run** of `u` terms at coefficient one and a **weighted run** of `w` terms at `pool[c]`, each operand `x = i − 1 − d` (its distance back from the record). A decoder refuses `u + w = 0`, operands that do not strictly ascend within a run, an operand in both runs, a weighted coefficient of zero or one, a unit run when the pool holds no one, and a varint of more than five bytes, of a value past `u32`, or with a zero last byte after the first. A reader holds the terms in record order, the unit run first |
| 16 | `read: u8`, `tag: u8`, `arity: u8` | **a read** (§3): the next message, read from the proof and absorbed; the node's value is its first element as read, element `t` the reads before it claimed |
| 17 | `read: u8`, `tag: u8`, `arity: u8` | the same read, the node's value its first element's true value `Truth(t)`; `read` MUST be 0. Source tapes only (below) |
| 18 | kind 6's | a **committed product**: kind 6's record, rules and value; a parent commits its value as a cell (§4.2) |
| 19 | kind 15's | a **committed linear node**: kind 15's record, rules and value; a parent commits its value as a cell (§4.2) |

Kinds 5 (the binary sum), 7, 10, 11 and 12 are retired and never
reused: a loader refuses them.

**One spelling of linear arithmetic.** A sum, a product by a constant and
any fixed linear combination of nodes is a kind-15 node, in every tape:
a recording writes `a + b` and `c·a` as one (`morps_core::trace`), and the
canonical table folds them (below). Nothing else adds, and no product
reads a constant.

**A kind-3 node is the element as read.** There is no other reading, at
any magic. A source tape writes a padded element's true value as one
atom, kind 14 or 17 (`docs/zk-pads.md` §3.1, `morps_core::trace::Truth`).

**Source tapes.** Kinds 8, 14 and 17 are legal only on a tape with
`n_rows = 0`, which is a **source tape** when it names one. A decoder
refuses any of them on a tape with `n_rows > 0`, and refuses
`z_cells ≠ 0` there. A compiled level has `n_rows = 2` (§10.1), so a level names
none and its `z_cells` is 0. Both rules are checked at decode, from the tape alone. A run
gives none of them a value (§9).

Shared subexpressions appear once and are referenced. A leaf output
referenced only through spans (§5) is not a node: it never appears in
this table.

**Canonical node table.** A decoder accepts any table that meets the
rules above, in any operand and term order. An encoder MUST write the one table
below, which is a function of the verifier's dataflow alone: of its
roots and their expressions up to the order and grouping of a linear
combination's terms and the operand order of `·`, and
not of the order in which the verifier built its arithmetic or of how
its in-memory nodes are shared. Equal verifiers are byte-equal — the
property §8 rests on.

1. *Roots and classes.* The **roots** are, in this order, the transcript
   atoms (each read's node and each challenge's kind-2 node, in schedule
   order), the relations (each `const`, then its `coef`s in term order),
   then each call's node-arguments (calls in call order, arguments in
   argument order), then the checks, then the outputs. Every expression
   reachable from a root falls in a **class**: two expressions are one
   class when they have the same kind and payload and their operands are
   the same classes — for kind 6 in either order. A kind-6 expression of
   one class with itself is that class's kind-9 square. A **linear
   class** is a combination $$ \sum c_i x_i $$ over classes, kept
   **normal**: its equal operands combined (coefficients summed), its
   constant operands combined into one term (the class of the constant
   $$ \sum c_i v_i $$ at coefficient 1), its zero terms dropped. A normal
   combination of no term is the constant 0; of one term `(x, 1)`, the
   class `x`; of one constant term, that constant. A kind-6 expression
   with a constant operand `c` is the linear class `c·x`.
2. *Folding.* A class's **readers** are the operand and term positions of
   the classes that name it, plus one for each root position that is it.
   **Every linear class takes, in place of each linear class among its
   terms, that class's terms**, scaled by its coefficient, and is made
   normal again, so its terms are the classes that are not linear (a
   constant among them): its one combination over them. A linear class
   that is not a root and that only linear classes read is then dropped;
   one a product, a square, a call or a root reads stays a node, for
   those readers alone. The result is classed again (equal combinations
   are one class), and folding repeats until no linear class names a
   linear class. *Why this is a normal form:* a linear class's value is a
   linear combination of the non-linear classes below it, and that
   combination is unique (the coefficients of a sum of distinct classes
   with distinct terms), so two tapes that differ only in how their sums
   are grouped, ordered or shared reach the same terms for every linear
   class, and so the same table. A grouping that keeps a sum some other
   reader also reads as a term (the 18 series' rule, which kept every
   shared sum) is not one: whether a regrouped partial sum met that class
   depended on the order its terms were recorded in.
2b. *Products up to a common Frobenius power.* Each class has a
   **Frobenius-normal identity**: an atom, a product and a linear class
   are at power zero; kind 9 is its operand's identity at one power more,
   kind 13 at `k` more; a linear class whose non-constant terms all sit at
   power `m ≥ 1` is the identity of the combination of its terms'
   identities `m` lower, each coefficient raised by `frob^{-m}`; a product
   is the identity of the unordered pair of its operands' identities, each
   shifted down by their common least power `m`, at power `m`. Products of
   one identity are one value at different powers: of each such group the
   one of least power, then of least rank (step 4, over the table before
   this step), is written as itself, and each other product of the group
   that it does not read as its `Δ`-th Frobenius power, `Δ` the
   difference of their powers (`Δ` squares, collapsed as step 3 says). The
   table is then classed and folded again (step 2).
3. *Chains of squares.* With the readers counted again, walking the
   classes operands first, a kind-9 class extends the chain of its
   operand when that operand is a kind-9 class with exactly one reader
   and the chain below holds fewer than 127 squarings; otherwise it starts
   a chain of one. Each chain's top is a class of kind 9 at length one
   and of kind 13, `(base, k)`, at length $$ k \ge 2 $$; the classes
   inside a chain are dropped and get no record. Every count here and in
   step 2 is on classes and roots, so the table is a function of the
   dataflow.
4. *Rank.* The classes are totally ordered by, in turn: **height** (0
   for kinds 0–4, 8, 14 and the reads; one more than the highest operand's
   for kinds 6, 9, 13 and 15); the **kind byte** (a read counts as kind 3,
   and as 14 when its node is a true value); the **payload** — a constant
   as the unsigned 128-bit integer its value spells, an atom's `u32`
   fields in record order, kind 6 as the pair of its operands' ranks in
   ascending order (compared lexicographically), kind 9 as its operand's
   rank, kind 13 as its operand's rank and then `k`, kind 15 as its terms
   `(operand rank, coefficient)` in ascending operand rank, compared
   lexicographically, a prefix first. A class's **rank** is its
   position in this order.
5. *Numbering.* The roots are visited in order. Visiting a class that
   has a record returns it. Otherwise what it depends on is visited
   first — for kind 6 the lower-ranked operand, then the other; for kind
   15 its operands in ascending rank; for kinds 9 and 13 the operand; for
   kind 4 its call's arguments — and the class takes the next record
   index. So the transcript atoms are records `0..`, in schedule order,
   before any other. A call's arguments are visited
   once, at the first visit of one of its outputs or else at their place
   among the roots: each in argument order, a span by visiting its call's
   arguments. A kind-6 record writes its operands' indices
   **ascending** (`a ≤ b`), a kind-15 record its unit terms then its
   weighted terms, each run ascending in the operands' indices. A constant is its class, as a root and as an
   operand: one record per value. The pool is the values the records name,
   ascending.

The rule binds encoders only. A decoder does not check it, and a table
it accepts means the same whether or not it is the canonical one; the
straight-line rule above is a run's, of every table. The marks (§4.2)
are written on the numbered table: they enter no rank, so a record's
index does not depend on whether it is marked.

### 4.2 The marks: a parent's committed nodes

A level's artifact marks the nodes a **parent** commits a cell for when it
reads the level's verifier as a constraint system (`docs/recursion.md`
§2.4; `morps_snark::wiring::padded::{marks, system}`): a marked product
is written as kind 18, a marked linear node as kind 19. A tape that reads
no `Cap` carries none. Every reader but a parent ignores the marks.

**Over `z`.** A node is *over `z`* when it is one of:
- an operand of a product or a Frobenius power (kinds 6, 18, 9, 13);
- a check;
- a node argument of a call whose role (§7) is a deferred evaluation, a
  parent scalar or `core.linear_map`. A linear map's arguments are over
  `z` because its outputs are linear forms of them that products read,
  and an output (kind 4) cannot be marked: committing the arguments is
  what lets every output be over `z`;
- a point argument of a vector MLE (`level.coeff_mle`, `level.sent_mle`:
  its last `param[0]` arguments);
- a vector argument of a vector MLE that names two or more products
  through nodes that are not over `z` (a parent reads an entry as one
  product and a linear part).
The relations' constants and every other vector argument are read
linearly.

**The rule.** A node's *products* are those its value names through
linear nodes and linear-map outputs that are not over `z`. A product is a
**virtual row** of the parent unless marked; a marked product is a
**product cell**; a marked linear node is a **tie cell** (its value one
cell, tied to the rows it names). The marks are the least set such that
every node over `z` names no unmarked product through nodes not over `z`
other than through a marked linear node: a node over `z` naming exactly
one unmarked product marks that product; one naming two or more is a
linear node and is marked itself. They are a function of the tape and of
the leaf registry's roles, settled once where the artifact is made, by a
worklist over each product's readers.

**What enforces them.** A parent's forward pass over the node table
(`wiring::padded::views`) refuses, by a typed error, an artifact whose
marks leave a node over `z` — a product's operand, a Frobenius operand, a
check, a call's argument read over `z` — naming a product no cell holds,
or a vector entry naming two, or mark a node no root reaches. A decoder
does not check the marks: they are inside the hashed bytes, so a key
binds the marks of the artifact it names.

**Soundness does not rest on the marks being least.** Whatever the marks,
the parent's constraints state each committed product cell's product and
each tie cell's combination, and a virtual row is a value of `z`. A
parent's system is the child's verifier exactly when every node over `z`
is a function of `z`, which is what the pass enforces; marking a further
product or linear node only commits one more value tied by its own row,
which a parent accepts (it costs a cell). Leaving out a needed mark is
refused, never accepted.

### 4.1 Formulas: a directly evaluated precomputation is nodes

A precomputation the verifier evaluates directly is a **formula**
(`morps_core::sym::Formula`): one function over the values it computes
with (`morps_cart::affine::Ops`), run at the field by a deciding verifier
and recorded as the tape's own nodes by a recording one
(`morps_core::trace`). No call names it and no reader supplies it: an
interpreter, a decider and a parent meet its nodes. The formulas are the
eq table at a point, the selector's expanded evaluations
(`morps_core::expanded::Expanded`, `docs/pcs-verifier-artifact.md` §10.9),
the opening's orbit derivation and its contraction of the relations
(`morps_artifact::leaf::{OrbitCheck, PHat}`). A formula's inputs are public
in every meaning; a secret one is refused at the recording, as a leaf's is.

**Tidied where it is recorded.** A formula runs over linear forms of its
inputs' nodes (a key per node and Frobenius power), and every product of
two forms is **normalised** (`morps_core::forms::Prods`, the one normaliser
a parent's extraction uses too): each operand's constant term split off,
$$ (a_0 + A)(b_0 + B) = a_0 b_0 + a_0 B + b_0 A + AB, $$
the two non-constant parts shifted down by their common least Frobenius
power and made monic, and the unordered pair interned in one gate table a
recording. A gate met first is written as one kind-6 node over the linear
nodes of its two operand forms; a gate met again is that node. A form's
linear node is one combination of its terms in key order, a Frobenius
power `k` a chain of `k` squares; the canonical table (§4) expands every
sum to its terms (step 2), so how a recording grouped its sums never
reaches the bytes. The nodes follow the
formula's operations in order and no table is iterated to make them, so
the bytes are a function of the recorded dataflow.

**Binding.** A formula's nodes are bytes of the tape, so the artifact's
hash (§8), and with it the key, binds them directly; nothing else does,
and nothing else needs to.

## 5. Calls and relations

Each: `id_len: u32`, `id` (UTF-8), `n_param: u32`, `param: F128 ×
n_param`, `n_args: u32`, arguments, `outs: u32`, `matrix: u32`.

An argument is one byte of kind plus its record:

| kind byte | record | meaning |
| --- | --- | --- |
| 0 | `node: u32` | the node's value, one field element |
| 1 | `call: u32, from: u32, to: u32` | outputs `from..to` (half-open) of call `call`, `to − from` field elements in order |

A span's `call` MUST be strictly earlier than the containing call
(its outputs are made first), with `from < to ≤ calls[call].outs`.
The leaf's input vector is the concatenation of the arguments'
elements, in argument order. Spans are how tables flow between leaves;
whether an encoder uses one is canonicalized at recording (maximal
ascending runs of length ≥ 2), not an encoder's choice.

`id` names a function in the registry (§7); `param` its per-call
protocol constants. An interpreter MUST refuse a call whose supplied
implementation disagrees on `id` or `param`, and MUST refuse an
evaluation that does not produce exactly `outs` values.

**`matrix`** is the call's matrix-table reference (§6): an index into
the table for a leaf whose context is a committed matrix, or
`0xFFFFFFFF` (`NO_MATRIX`) for calls that have none. A sentinel rather
than a presence flag keeps the record fixed-shape. The reference is what
makes a matrix-consuming leaf resolvable from the artifact alone, with
no code that knows the leaf's conventions.

**[pin]** A reference MUST be `0xFFFFFFFF` or less than `n_matrices`; a
loader refuses anything else, so a bad index never surfaces mid-run or
as a silently wrong matrix.

### 5.1 Relations

A **relation** is one record (`n_rows` of them, after the checks):

| field | type | meaning |
| --- | --- | --- |
| `const` | `u32` | node id: the relation's constant part |
| `n_terms` | `u32` | the number of terms |
| terms | `n_terms` × (`slot: u32`, `coef: u32`) | ascending in `slot`: the pad of message element `slot`, at the value of node `coef` |

The relation states

$$ \mathrm{node}[\mathrm{const}] + \sum_{k < n_{\mathrm{terms}}} \mathrm{node}[\mathrm{coef}_k] \cdot \mathrm{pad}[\mathrm{slot}_k] = 0 . $$

A decoder checks:

- **R1.** `const` and every `coef` are `< n_nodes`.
- **R2.** Slots are strictly ascending within a relation.
- **R3.** Every slot names an element a kind-0 read read.
- **R4.** A relation's nodes reach none of kinds 8, 14 and 17: a tape
  with relations holds none of them (§4).

A relation is public data about a verifier, linear in its pads by its
shape, so no decoder computes a degree. A compiled tape's two relations
are the system's `K₁` and `K₂`, and how their nodes are derived is
`docs/zk-pads.md` §5.5. A tape-only artifact may carry relations.

### 5.2 What a run does with them

- **A level's run** (`morps_core::interp::run_proof`) runs as §9 says,
  every relation's nodes ordinary field values. The opening's contraction
  of the relations' coefficients on their committed cells at its point is
  the tape's own nodes (§4.1).
- **A tape-only deciding run** (`morps_core::interp::run`). Each
  relation's `const` is decided as a check, and its terms are not read:
  every pad is zero on a proof no opening discharges.

The batch's `K₁`, `K₂` constraint values are `node[const]`, ordinary
node references in the row half's arithmetic. A recursive parent reads
the same section (`morps_snark::wiring::padded`), and the contraction's
nodes are its gates.

### 5.3 The clear mode

A `MORPSC20` relation has `n_terms = 0`, its pads being zero. `n_rows` is
still 2, so the schedule is one at both modes. The relation is its
constant, decided by the batch constraint whose value it is. A clear
level makes no contraction.

## 6. Matrix table

One 32-byte content hash per committed matrix the verifier's leaves
consume, in first-recorded order. The hash is a matrix's content hash
under `docs/cart-format.md` §8 — the per-matrix one, not the file
digest, because an entry names a matrix and a file holds many. An
interpreter resolves each entry against a local store and MUST verify
the hash before use.

The table is **recorded, not supplied**: a leaf declares the matrix its
evaluation closes over, and the recorder interns it, so a call's
reference (§5) cannot disagree with the table it indexes. A formula
(§4.1) names no matrix: its context is its nodes.

### 6.1 Declared table

The content hashes of the matrices the verifier **defers** — one
accumulator claim each, checked by a parent or by a decider,
never by this verifier — in the order of its configuration: the
`n_deferred` matrices of `ProofConfig::digests`, in accumulator order. A
deferred evaluation's call (`level.matrix_mle`, `keccak.fixed_contract`,
§7) may also name one — or, for a contraction, a vector (a one-column
matrix, `docs/cart-format.md` §5) — through the §6 table; this table is
the whole list of deferred matrices, called or not. They are here so the
artifact's hash (§8), and with it the verifier key, commits to them:
nothing else in a run absorbs them. A tape that defers nothing has it
empty.

## 7. Leaf registry

Ids are wire format: renaming is a format break, and the table below is
**append-only** within a version (see Versioning). The registry is the
set of types implementing `morps_core::sym::Leaf`, one id prefix per
owning crate:

| prefix | crate | where the ids are declared |
| --- | --- | --- |
| `core.` | morps-core | `morps_core::sym` (`LinearMap`) |
| `level.` | morps-core | `morps_sumcheck::accumulate` (`MatrixMleLeaf`): the deferred evaluations; `morps_core::leaf` (`CoeffMle`, `SentMle`): the system protocol's public half (`docs/zk-pads.md` §5.4) |
| `keccak.` | morps-iop | `morps_iop::keccak::leaf`, which re-exports `keccak.fixed_contract` from `morps_iop::keccak::region::fixed`, implemented beside its protocol |
| `pcs.` | morps-pcs | `morps_artifact::leaf`, whose `KINDS` constant lists them: `pcs.row_mle`, which closes over the proof's row, re-exported with the row half's other leaf by id (`RowLeaves`), which an interpreter of a level's tape supplies, its context in its param (§7.1) |

A PCS's leaves carry a prefix of their own in this table: `pcs.` is
zk-Ligero's (§10.2).

Each owning crate also declares its ids' kinds, `KINDS`
(`morps_core::leaf::KINDS` for `core.` and `level.`): an id's role in the
padded extraction (`morps_snark::wiring::padded`) and the shape the decider evaluates its matrix with
(`morps_core::leaf::LeafKind`). `morps_snark::recursion::leaf_table` joins them,
and the extraction and `Decider::new` take that
table from their caller, so none names an id another crate owns.

`morps-iop/tests/leaf_registry.rs` pins this section to the code: it
collects the ids from those modules, scans the owning crates' sources
for every `fn id` body (so a private leaf cannot hide), and fails on any
difference with the registry rows below or with the §7.1 contract
paragraphs. A new leaf is therefore an impl, a row and a contract in one
change.

Contracts state input count → output count; inputs and outputs are
field elements in tape order. Implementations MUST be pure functions
of `param` and inputs. Bit order: every point a leaf reads and every
table it builds is LSB-first — input slot `k` is bit `k` of the table
index, `morps_field::eq_table` — with no per-leaf exception
(`docs/matrix-folding.md` §8.4).

| id | param | in → out | function |
| --- | --- | --- | --- |
| `core.linear_map` | `[n_in, n_out]` | $$ n\_in \to n\_out $$ | `y = M·x` for a matrix fixed by the setup and matrix-keyed (§5, §6) by its CART content hash; the audit prices the call as linear |
| `level.matrix_mle` | `[ν_rows, ν_cols]`, or `[ν_rows, ν_cols, φ_rows, φ_cols, offset]` for a placed matrix | $$ ν_{rows} + ν_{cols} \to 1 $$ | the deferred matrix the call references (§5), evaluated at `(rows ‖ cols)` with `param[0]` the split — at its own cubes, or placed in the call's as the param declares: a deferred evaluation, whose value leaves as a claim |
| `level.coeff_mle` | `[l_p, n]` | $$ n + l_p \to 1 $$ | `p̃`: the system's primitive vector — its `n` entries the call's first arguments, the `p` program's nodes — zero-extended to `2^{l_p}`, at the last `l_p` arguments. Pure: no context. No source tape calls it: it is the system terminal's (`docs/zk-pads.md` §3.2, §11.1) |
| `level.sent_mle` | `[l_x, n]` | $$ n + l_x \to 1 $$ | `x̃`: the level's `n` padded IOP elements as sent (the call's first arguments, their kind-3 nodes), zero-extended to `2^{l_x}`, at the last `l_x` arguments. Pure. No source tape calls it (`docs/zk-pads.md` §5.4) |
| `keccak.fixed_contract` | the weight's boxes | $$ cut\_lg + high \to 1 $$ | the deferred vector the call references, contracted against a fixed-bytes weight: `eq(ρ_low)` over the cut map's pieces times `eq(ρ_high)` over one instance box |
| `pcs.row_mle` | `[ν_c, (col, elem, len)…]` | $$ \nu_c \to 1 $$ | `ũ(ξ)`: the opening's row `ū` laid on the column cube by the lane map the param states, evaluated at the column point `ξ` — the row half's terminal factor; `ū` is per-proof context, so the leaf is supplied, and a recursive verifier takes its output as a claim on the child's row rather than evaluating it |

The id names the function computed, never the algorithm: a fold entry
admits the materialized fold or the closed form alike.

### 7.1 Per-leaf contracts

The table is the index; the paragraph below for each id is the **ABI**
of that id: the function, the meaning of `param`, the inputs in slot
order, the outputs, and the matrix context if any. Any change to a
paragraph's function, param, or slot order is a semantic change and
requires a magic bump or a new id; a change to the named Rust path is a
refactor and requires nothing. Every statement is derived from the named
`impl Leaf for` block. Two input conventions recur: a **point** is
LSB-first, slot `k` ↔ bit `k` of the table index; a **fold schedule** is
a sequence of round challenges in binding order — the order the rounds
bound them, each block's top bit first — which is a point reversed
blockwise. Counts are exact: a leaf is not required to reject a wrong
input count, so an artifact with a wrong count is malformed rather than
rejected. Implementations are pure in `param` and the inputs; a leaf
whose context is an object (a matrix, a code, a cap) is pure in that
object too, and the object is named by the call's matrix reference (§5,
§6) or supplied with the leaf.

**Second implementations.** `python/morpsa` implements every id of the
table: `core.linear_map`, `level.matrix_mle`, `level.coeff_mle`,
`level.sent_mle`, `keccak.fixed_contract` and `pcs.row_mle` (`leaves.py`,
the matrix ones from CART files by content hash, `cart.py`), and the
query sets (§3.1: `query.py`'s `check`, over the trailer as advice,
`proof.TrailerAdvice`). Its `interp.Decider` runs §9 on a level's artifact
and agrees with `morps_decider`, verdict and kind of refusal, on the honest proof
and a sample of tampered ones (two random wire tampers per element class; lies at
the deployed and clear levels) of the deployed, clear, `S` and `S₂` levels
(`python/README.md`), so each id is
pinned by the differential, and so are the formulas' nodes (§4.1).

**`core.linear_map`** — a fixed matrix applied to the call's inputs,

$$ \mathrm{out}[i] = \sum_{c < n\_in} M[i][c] \cdot \mathrm{in}[c], \qquad i \in [0, n\_out), $$

`M` the matrix named by the call's §6 reference. `param = [n_in,
n_out]`, the dimensions, which must equal the resolved matrix's columns
and rows. Inputs: `n_in` — the vector `x`, in column order; **not** a
point, and no eq table is formed. Outputs: `n_out`, in row order.
Matrix context: `M`, by CART content hash. Rust:
`morps_core::sym::LinearMap` (the rows held by value, the hash supplied
by whoever emitted the matrix); file-generically, the decider's
`Linear` shape, one `Matrix::apply`.

A constant-matrix product is expressible in `Ring`, so this is a
deliberate exception to "a leaf is for what `Ring` cannot express",
made on size grounds and bounded by the semantics: `M` is a setup
constant of the field and the packing basis, never per-proof data, so
it adds no leaf closing over a proof. The audit prices such a call as
linear — the outputs take the maximum of the inputs' degrees and the
call adds no multiplication gate.

**`pcs.row_mle`** — the multilinear extension of the opening's row `ū`
at the column point `ξ`, the factor `ũ(ξ)` of the row half's terminal
`μ̃(ξ)·ũ(ξ) = g_{ν_c}(ξ_last)` (`docs/zk-lincheck.md` §3.3):

$$ \mathrm{out} = \sum_{c < 2^{\nu_c}} \mathrm{eq}(\xi, c)\cdot \mathrm{row}[c], \qquad \mathrm{row}[c] = \begin{cases} \bar u_{\mathrm{phys}(c)} & c \text{ a live cube column} \\ 0 & \text{otherwise,} \end{cases} $$

with `phys` the lane map from logical cube columns to message
coefficients, which the param states: `param = [ν_c, (col, elem, len)…]`,
one piece a run of consecutive live columns and coefficients — columns
`col .. col + len` hold `ū[elem .. elem + len]` — and every other column
(an idle alignment column, one past the last piece) zero. A writer derives
the pieces from its layout (`ligero::protocol::row_mle`, `ligero::layout::Layout::phys`);
a reader reads them (`morps_artifact::leaf::row_pieces`): ascending and
disjoint in their columns, each nonempty, inside the row the `UBar` reads
hold, and `ν_c = ⌈log₂ end⌉` of the last piece's end (§11 L11). Inputs: `ξ`,
LSB-first, `ν_c` coordinates — the column rounds' challenges reversed,
since they bind the top column bit first. Outputs: 1, not emitted: the
verifier multiplies it by `μ̃(ξ)` and emits the terminal. No matrix
context: `ū` is per-proof opening data, so the leaf is always supplied.
**Precondition: the row has exactly `2^{ν_c}` entries**, `ν_c = param[0]`.
The sum above ranges over the column cube; over a longer row
`eq(ξ, c)` would read only the low `ν_c` bits of `c` and wrap, so the
formula holds only at that length. An
implementation lays `ū` onto exactly that cube and holds no other
length. Where it is enforced: the Rust leaf lays `2^{ν_c}` cells
(`ligero::protocol::row_mle`, `RowMle::from_param`), and `eval` pairs them with the eq
table by `zip_eq`, which asserts the lengths; `morpsa.leaves.RowMle` lays
the same cube; and the interpreter refuses a supplied leaf whose `param`
differs from the call's recorded one (`morps_core::interp`), so `ν_c` and
the pieces are the tape's.
A native verifier answers it from the proof's `ū`, the same row the
transcript absorbed. **A recursive verifier never evaluates it**: the
call is a claim on the child's row, the parent scalar `U` its SC
consumer proves by its `ũ` term over the pieces of the call's param
(`docs/recursion.md` §3, §11; `morps_snark::recursion::consumer::Sc::row_map`
reads them off the extracted call). Rust:
`morps_artifact::leaf::RowMle` (`RowMle::from_param` builds it from a call's
param and a proof's `ū`). Python: `morpsa.leaves.RowMle`.

**`level.matrix_mle`** — a deferred matrix's MLE at a point made of
the calling level's own challenges:

$$ \mathrm{out} = \widetilde{M}(\mathrm{rows}, \mathrm{cols}), $$

the lincheck's claim rows' values `M̃(row, r)` and a fold's terminals
`M̃(ρ_rows, ρ_cols)`. `param = [ν_rows, ν_cols]`, the matrix's dims as
the call sees it, which are the file's; `param[0]` is the split. **A
placed matrix declares its placement** (`morps_core::claim::Placement`): a
file of `φ_rows × φ_cols` variables held in the call's larger cubes —
rows in the low corner, columns from `offset`, an aligned block
(`morps_sumcheck::matrix::OffsetLifted`; `offset = 0` is the low-corner lift)
— is `param = [ν_rows, ν_cols, φ_rows, φ_cols, offset]`, and the call's
value is

$$ \widetilde{M}(\mathrm{rows}_{low}, \mathrm{cols}_{low}) \cdot eq(\mathrm{rows}_{high}, 0) \cdot eq(\mathrm{cols}_{high}, \mathrm{offset} / 2^{φ_{cols}}). $$

A decider evaluates exactly the declaration and refuses a call whose
dims and file disagree in any way it does not account for — the file's
cubes other than `(φ_rows, φ_cols)`, a block off its alignment or past
the cube, or a two-entry param at cubes other than the file's — so a
block at another offset or a wrong matrix never passes as a low-corner
lift. A placement that moves nothing is spelled with two entries, so
every object has one param. Inputs: `ν_rows + ν_cols` — the row point
then the column point, each LSB-first. Outputs: 1. Matrix context: the
matrix, by content hash. Rust: `morps_sumcheck::accumulate::MatrixMleLeaf` (the
matrix's `mle_rows`); file-generically, the decider's `Mle` shape.
Python: `morpsa.leaves.MatrixMle`, every placed form the param declares.
Neither sent nor absorbed: a native verifier evaluates the matrix, a
decider reads the file, and in a recursion the parent commits the value
as the child's claim.

**`level.coeff_mle`** — the system protocol's `p̃`
(`docs/zk-pads.md` §11.1): `out = Σ_{i < n} eq(point, i)·p_i`.
`param = [l_p, n]`. Inputs: `p_0 … p_{n−1}`, then `point`, `l_p`
coordinates LSB-first. Outputs: 1. No context: the vector is the call's
arguments — on a compiled tape the `p` program's nodes, so every reader
of the tape computes the one `p`. Rust: `morps_core::leaf::CoeffMle`.
Role `VectorMle` (`morps_core::leaf::Role`). Called only by the system
protocol's terminal, which no source tape holds.

**`level.sent_mle`** — the system protocol's `x̃` (`docs/zk-pads.md`
§5.4): `out = Σ_{t < n} eq(point, t)·x_t`, `x` the padded IOP
elements as sent. `param = [l_x, n]`. Inputs: `x_0 … x_{n−1}` (their
kind-3 nodes), then `point`, `l_x` coordinates LSB-first. Outputs: 1. No
context. Rust: `morps_core::leaf::SentMle`. Role `VectorMle`. Called
only by the system protocol's terminal, which no source tape holds.

**`keccak.fixed_contract`** — a deferred vector contracted against one
fixed-bytes weight (`morps_iop::keccak::region::fixed`):

$$ \mathrm{out} = \sum_{(h_l, h) \in B} eq(\rho_{high}, h_l) \sum_{p} \sum_{(l, c) \in p} eq(\rho_{low}, l) \cdot f[(h \ll b) \,|\, c], $$

over the instance box `B` and the cut map's pieces `p`, `b` the pieces'
flat width. `param = [cut_lg, n_pieces]`, then each piece and then the
box, each an accessor `[bits, offset, n_fields]` followed by `[lo,
extent, lg, stride]` per field (flat index `offset + Σ stride·x`, local
index the fields' blocks, lowest first). Inputs: `ρ_low` (`cut_lg`
coordinates) then `ρ_high` (the box's local bits). Outputs: 1. Matrix
context: the vector, by content hash. A per-block vector's leaf is its
claim's value over the claim's box; a tensor vector's is its cut
constant's extension `C̃(ρ_low)`, the same contraction over a box of one
instance with no fields. Rust: `morps_iop::keccak::region::fixed::FixedLeaf`;
file-generically, the decider's `Contract` shape
(`morps_decider::Contraction`).

### 7.2 Retired ids

These ids were registered once and are retired. They are never reused,
and an artifact that names one names a leaf no conforming implementation
supplies: `core.eq_ip`, `linrows.closed_mle`, `level.vector_mle`,
`keccak.output_weights`, `keccak.layer_weights`, `keccak.v_star`,
`keccak.witness_weights`, `keccak.fold_p_witness`,
`keccak.fold_p_layer`, `keccak.recompose_weights`, `pcs.twist_weights`,
`pcs.trace_check`, `pcs.pow_check`, `pcs.weight_eval`, `pcs.encode_mle`,
`pcs.cap_mle`, `pcs.grind_check` and `pcs.queries` (the query half's
tables replaced them), and `core.eq_table`, `level.expanded_mle`,
`pcs.orbit_check` and `pcs.p_hat` (their functions are formulas, the
tape's nodes, §4.1).

## 8. Hashing, the family and the verifier key

The artifact hash is over the canonical bytes of §2, the level part
included:

$$ H(A) = \mathrm{SHA3\text{-}256}\big(\mathrm{frame}(\mathrm{run}(\texttt{"morps-artifact-hash"},\ \mathrm{bytes}(A)))\big), $$

the first 32-byte squeeze of a single-run transcript under that label
(`Transcript::new`, then `absorb_bytes` of the artifact), with `frame`
the block layout of `docs/hash-function.md` §4. A single-run first
squeeze is stock SHA3-256 of the framed string, which
`python/morpsa/artifact.py` (`hash_bytes`) computes with `hashlib`.
Changing the construction bumps the magic.

**The family.** A level artifact is a role of a **family**: a fixed list
of artifacts by role, an index (`docs/family-key.md`). The family's
**manifest** is a file of its own:

| field | bytes | contents |
| --- | --- | --- |
| magic | 8 | `MORPSF01` |
| `n` | 4 | the roles, at least 1 |
| hashes | `32·n` | `H(A_r)` for `r = 0 … n−1`, in role order |

nothing after the last hash; a manifest that is otherwise (**F1**) or
names one hash twice (**F2**) is refused. The role order is the family's
definition, never sorted. A family of one role is a level's own family.

The **verifier key** is the family's key,

$$ K = \mathrm{SHA3\text{-}256}\big(\mathrm{framed}(\mathtt{0x15},\ \mathrm{bytes}(M))\big), $$

the fresh-sponge hash of the manifest's whole bytes under the domain
`0x15` (`docs/hash-function.md` §4.1, §5), a family of one role's
included. Every run absorbs `K` as an opaque-bytes item right after the
label, before the first read (§9): the *decider* takes it from an admitted
family (§11, F7), and a *prover* absorbs the key of the family whose role
it proves. No read records it, so there is nothing circular to solve: a
tape is recorded under any key and its bytes do not depend on it. A proof
made under any other family diverges in the sponge at the first squeeze.
`K` commits to every role's `H(A_r)`, and each `H(A_r)` to its artifact's
every byte and CART digest, so every challenge of every proof of a family
depends on every verifier and generated matrix of it
(`docs/family-key.md` §3.3).

**The key commits to the level part** (§10) because `H(A)` hashes it: the
groups, the application and the geometry (§10.4). The level part does not
depend on the key either — it is a function of the shape and the roles,
recorded from the same derivation as the tape (§12) — and a group names
its children's artifact by role, never by hash, so it adds nothing
circular.

**The key is the proof's public input.** A walk that reads its own key —
a level with an SC consumer, which checks that its child absorbed the
same one — records the key's two 16-byte slots, little-endian, as inputs
`0` and `1` (node kind 1), so the artifact names its key and never holds
it; every other tape takes no key input. A run supplies them from the key
it absorbed. Inside a recursion no key is `H(A)` of its own artifact
until the shape reaches its fixed point: each level's key is its
parent's, checked in the parent's circuit, and only the outermost proof's
key is checked — the decider's (`morps_decider::Decider::run_proof`),
which refuses a key that is no admitted family's, or a family the
artifact is no role of (F7).

## 9. Execution

Given: the artifact, an implementation per call (id- and
param-checked), the proof, the run's label and its public item (the key,
or the key, the network parameters and the state, §8). Input `i` is element `i` of the public
item — the key's two 16-byte slots little-endian, the parameters' one each, then the state's two,
zero when only a key was absorbed; a tape with more inputs than the item has elements is
rejected, and a run takes no other values for them.

Start a transcript under the label, absorb the public item — the key of
an admitted family of which `A` is a role (§8) — as an opaque-bytes item (`absorb_bytes`,
`docs/hash-function.md` §4). The run is then **one pass over the nodes in
id order**, each value written once from earlier ones (§4):

- a kind-16 or kind-17 node reads the next message from the proof and
  absorbs it (§3); a kind-3 node reads an element read already;
- a kind-2 node naming the next challenge squeezes it;
- an operation is computed from its operands — a kind-15 node as the
  sum of its terms, each its coefficient times its operand's value — an
  input and a constant are what they are;
- a kind-4 node's call is made when the pass reaches its first output,
  its spans' calls first.

The sponge absorbs the key, the public item and the proof's messages,
never a computed value, so the transcript is the node order's alone. After
the pass, the calls no node reads are made in call order, the proof must
be exhausted (unread trailing elements are a rejection), and the query
sets are checked in record order (§3.1), the advice read to its end. Reject
unless every check, and every relation's constant (§5.2), is zero. The
run's result is the outputs.

**At the end of a chain the outputs are decided by the run.** A level's
outputs are the claims it hands its parent (§6.1); a decider has no
parent, so it admits a level only if every output is built of constants,
inputs, challenges and the outputs of calls naming a matrix, which it
answers from the file (`morps_decider::Error::Undecided`,
`interp.undecided`). The outgoing claims are then the files' values at
the run's challenges, and a decider's accept is the whole decision
(`docs/accumulation-soundness.md` §1.4). Every level the emitters write
meets this: its outputs are challenges and the outputs of
`level.matrix_mle` and `keccak.fixed_contract` calls.

**Committed cells and true values.** A kind-8, kind-14 or kind-17 node has no value in
any run: a tape that names one is a source tape, which the compile reads
(`docs/zk-pads.md` §4). A run that decides or reads values MUST reject a
tape that names one, and a decoder a call argument that reaches one; a
run that resolves only a tape's atoms (`morps_core::interp::atoms`)
takes either as a placeholder zero. A relation is not evaluated as a check: it is
a constant and coefficients on pads, read as §5.2 says.

**The level part is not executed**, and not read: a run of a level's tape
is the run above, its supplied leaves of the row half built from the
proof's `ū` and their params (§7.1), its query half its query set
(`morps_core::interp::run_proof`).

Error *classification* is unspecified; only accept/reject and the
output values are. A validated artifact (§2–§6 constraints, and §11
for a level's) cannot make a conforming interpreter read out of
bounds; interpreters MAY assume validation and MUST NOT skip it.

## 10. The level part

A pure-pad level (`docs/zk-pads.md`; `morps_artifact::mode::Pads` over
`Pcs<Hiding>`, `morps_artifact::mode::Clear` over `Pcs<Plain>`) carries its
**compiled tape** (`docs/zk-pads.md` §3.2) under `MORPSA20` or `MORPSC20`
(`morps_artifact::mode::PadMode::MAGIC`), then its level part
(`morps_artifact::artifact::Artifact`). **A verifier reads the tape and
nothing else**: the opening's numbers are its query half's (§10.2), the
row half's context is its leaf calls' params (§7.1), and the system, the
batch and every committed cell a check reads are the tape's arithmetic. The
level part is the groups, the application's shape and the commitment's
geometry, which only a setup reads (§10.0, §10.3, §10.5), and the family's
admission checks (§11).

**Presence.** An artifact carries a level part **exactly when its tape
reads a `Cap` message** (tag `0x33`): a tape that opens a commitment is
a level's. A chain's tape, a standalone lincheck's and every other tape
end at their outputs, under `MORPSA20`. There is no presence flag and no
kind byte: the tape says which it is, and a flag could only disagree with
it.

| section | contents |
| --- | --- |
| groups | `u32` `G`; then per group, in group order, `role`, `arity`, `mode`, `capacity`: 4 × `u32` (§10.0) |
| application | `lg_rows`, `lg_t`, `hashes`: 3 × `u32`, the shape of the application the level proves, all zero for none (§10.5) |
| walk | `eval_slot`, `n_block`: 2 × `u32`; then `block_slots`, `n_block` × `u32` (§10.6) |
| geometry record | `p_rows`, `l_rows`, `log_rows`, `log_cols`, `b`, `b'`, `n_units`: 7 × `u32`; then the pattern, `2^b` × `u16` (§10.3) |

All integers little-endian; no padding. The level part ends the artifact.

### 10.0 The groups

A **group** is the children of one artifact, in the level's slot order
(`docs/lowering.md` §5); `morps_artifact::artifact::Group`.

| field | meaning |
| --- | --- |
| `role` | the children's artifact, as its role in the level's family (§8), never its hash; `0xFFFF_FFFF` (`RoleId::NONE`) for a **stand-in** group, whose children are stand-in data and no artifact's proofs (the base child's duplex opening) |
| `arity` | `K_g`, the group's children, at least 1 |
| `mode` | the children's mode: `0` padded, `1` clear (`morps_artifact::mode::ModeTag`) |
| `capacity` | the cells the group's last child's `Aux` block is committed at; `0` exactly for a stand-in group |

The level's arity is $$ K = \sum_g K_g , $$ `G = 0` for a level with no
workload. L16 (§11) holds the record to itself; whether a role is the
family's, and its mode its role's, is the family's admission (F5, F6,
F8, §11). The emitter takes the roles from its caller and the rest from
the statement (`Statement::groups`, `morps_snark::artifact::emit`); the
audit holds `(arity, mode, capacity)` to the statement and cannot check a
role.

### 10.1 What the tape fixes

The compiled tape's schedule is the cap's reads (kind 6, `Cap`, arity
2), the IOP's padded reads with its squeezes and calls, `λ`, then the
system's schedule, then the opening's unpadded reads (`docs/zk-pads.md`
§3.2). The compiled tape's two relations are `K₁` and `K₂` (§5.1), which
the opening's contraction places (§4.1); `level.system` is the matrix of the call before
`level.coeff_mle`, the system's terminal (`Artifact::system_hash`). How the
schedule follows from the statement is the compile's (`docs/zk-pads.md`
§4); a verifier needs none of it.

### 10.2 The opening, as the tape states it

**The query half is the tape's end.** After the row half's reads the tape
reads the nonce, `(0x32, 1)` clear, squeezes `n_queries` challenges, and
states one query set (§3.1, `ligero::protocol::verify_query_half`): its
root the `Cap` reads, its queries those squeezes, `log_domain` the
codeword's, `rows` the committed rows, salted under `MORPSA20`, its point
the row rounds' `α` reversed (LSB-first), its grinds the opening's, its
target `pcs.encode` (the Encode CART matrix, `morps_core::code::OpeningCode`)
at `ū`, the `UBar` reads. So `docs/proof-format.md` §1's `S(A)` is the
tape's reads. The trailer is the set's one advice block, deduplicated and
sorted; a reader expands it to squeeze order at the set's positions
(`morps_core::query::Opened::advice`). A parent proves the set's
query-set step then its path step (`morps_snark::recursion::lower`).

**The opening's numbers are read off it** (`OpeningDims::of_set`,
`security::OpeningDims`): `n_queries`, `log_domain`, `n_rows` and the
grinds the set's, the row `ū`'s length its message's, `ν` its point's and
`ν_c` the clear `RoundPair` reads past it. They are the proof file's
opening record `O` (`docs/proof-format.md` §3.4) and what the decider
reports security at (`morps_artifact::security::Security::at`). The
packing width is 128.

**The PCS seam.** What a statement hands the commitment and what it
gets back, as the format carries it. `docs/pcs-interface.md` is the
normative statement of the boundary.

| | item | where it is carried |
| --- | --- | --- |
| in | the commitment | the `Cap` reads, kind 6, tag `0x33`, the schedule's first items (§10.1, L1) |
| in | the batch's relations | the relations section (§5.1), placed on the commitment by the contraction's nodes (§4.1) |
| in | the batch's other constraints | the witness claim, the statement's field tensors and the hidden half: the row half's arithmetic on the tape |
| in | the challenges | drawn through the handle: `λ`, `r''`, the `ν + ν_c` fold rounds, the query squeezes; the column point `ξ` is the last `ν_c` of them |
| out | the verdict | the row half's checks and the query set, on the tape |
| out | the row claim | `pcs.row_mle`'s output `ũ(ξ)`, which a native verifier evaluates from `ū` and a parent takes as a claim on the child's row (§7.1) |
| out | the batch's contraction | `P̃(y, α, ξ)`, the tape's nodes over the relations' coefficients (§4.1), evaluated by whoever runs the tape and a parent's gates (§5.2) |

**What is zk-Ligero's.** The `pcs.*` leaf id and its contract (§7,
§7.1); the opening's fragment of the schedule — the `Cap` reads at the
front, its calls and the unpadded reads after `y_hid`, and the query
half's reads, squeezes and query set at the tape's end, which the compile
classifies by position (`morps_snark::system::compile`, `Element::Cap`,
`Element::Opening`); the proof file's opening record and its trailer's
columns and sibling paths (`docs/proof-format.md` §3.4, §3.5); the
geometry record; and the parent's `Query` and `Path` consumers
(`morps_snark::recursion::consumer`), which check the query set over the
level's tiles. A statement's protocol code depends on none of it
(`AGENTS.md` §3).

### 10.3 The geometry record, for a setup

The commitment's geometry, which no verifier reads and a setup builds the
level's `Pcs` from with the opening's numbers the tape states
(`Pcs::of_artifact`, `docs/setup-phase.md`: a setup searches no shape;
the tape states this geometry only inside arithmetic constants):

| field | meaning | `ZkPcs` |
| --- | --- | --- |
| `p_rows` | committed `P`-rows, a hiding layout's pad rows included | `Layout::p_rows`, `Grid::committed` |
| `l_rows` | `L`-rows: field-valued cells, after the `P`-rows | `Grid::l_rows` |
| `log_rows` | the grid's `P`-row box: `2^log_rows` rows, of which the commitment carries the first `p_rows` and the rest are virtual zeros | `Grid::p_rows` `= 2^log_rows` |
| `log_cols` | the column box, `2^log_cols` columns, every one committed | `Grid::log_wit_cols` |
| `b` | `log₂` of a unit's committed columns, `≤ 7` (a reader refuses a larger one as truncated: no record holds its pattern); a setup refuses any but `0` | `0` |
| `b'` | `log₂` of a unit's box columns; a setup refuses any but `0` | `0` |
| `n_units` | committed units, the prefix `[0, n_units)` of the box's; a setup refuses any but `2^log_cols` | `2^log_cols` |
| `pattern` | `2^b` × `u16`: `π(t)`, the box offset of a unit's committed offset `t`; a setup refuses any but `[0]` | `[0]` |

`morps_artifact::artifact::Geometry` names the first four; the last four,
constant for every record a setup builds from, exist only in the bytes:
a reader keeps a record's other column map as read, for its setup to
refuse (`Geometry::grid`).

The `Pcs<H>` it builds is the one constructor's, `Pcs::<H>::build`, of the
recipe the record and the tape state (`PcsShape::of_artifact`):

```text
PcsShape {
    grid: Grid { p_rows: 2^log_rows, committed: p_rows, l_rows, log_wit_cols: log_cols },
    log_domain, n_queries, grind: Grind { query: grind_bits, fold: fold_grind_bits },
}
```

with `H` the mode's PCS mode (`Hiding` under `MORPSA20`, `Plain` under
`MORPSC20`) and the opening's numbers the tape's (§10.2). Every production
level's PCS is built so (`ZkShape::pcs_shape` of its searched shape), and
`pcs.shape()` is the recipe that rebuilds it. The setup refuses
(`Rule::Setup`) a geometry out of range (a column map other than the
whole row, `log_domain ≤ 40`, `log_rows + log_cols ≤ 40`) or one that builds another commitment or opening than the record's
and the tape's: other committed `P`-rows, other `OpeningDims`, another
cap, other committed rows than a column's symbols. A `ZkPcs` whose grid's
`P`-rows are no row box — a test's unboxed grid of 24 rows — has no level
part: the emitter refuses its record (`Geometry::of`, `Rule::Emit`).

### 10.4 What the key commits to

Through the tape (§8): the opening's numbers and its query half, the
system (`level.system` by its matrix-table entry, `K₁`, `K₂`), the row
half's context (`pcs.row_mle`'s lane map, §7.1, the contraction's batch
indices and cells, its nodes, §4.1), every committed cell the row half's arithmetic reads, and
the accumulator's shape (the declared table, §6.1). Through the level
part: the groups (§10.0, §13), the application's shape (§10.5), the walk's facts (§10.6) and the geometry. Outside it: the label and the
public item (the key and the state, the transcript's first absorbs), the
CART files (committed by content hash, §6), and the children's artifact
by hash — a group names it by role (§10.0), and the key it takes as public
input, its family's, commits to every role (§8).

### 10.5 The application, for a setup

The shape of the application a level proves (`docs/business-logic.md`),
which no verifier reads: the tape already is that application's verifier.
A setup reads it to read the application's rows back from the CART file
the tape names, as the parent's SC consumer reads them
(`morps_snark::recursion::cache`, `ScShape::app_terms`).

| field | meaning | `AppRows` |
| --- | --- | --- |
| `lg_rows` | `log₂` of a transition's rows | `lg_rows` |
| `lg_t` | `log₂` of the transitions, `≤ 6` (the selector is one 64-bit lane) | `lg_t` |
| `hashes` | the application's hash class, a power of two of at least 4; `0` for no application | `hashes` |

**No application has one encoding**: `hashes = 0` and `lg_rows = lg_t =
0`, and a level whose statement holds no application writes exactly that.
An application has `hashes` a power of two of at least 4 (what a
transition's rows need) and `lg_rows + lg_t < 31`, so
its block of `2^{lg_rows + lg_t + 1}` rows is a `u32` index. Everything
else about the application follows from these three: the hash class and
its three tiles (`HashLayout::with_application`), `R`'s application blocks
and the row block's base (`AppRows::base`), and the one-hot weight's first
bit, bit 0 of the last hash's payload (`AppRows::weight_at`).

**The rows are the file's.** The application's constraint entries are
`sc.rest.app` of the SC consumer's CART file (`docs/business-logic.md`
§7), which the declared table names by `sc.rest.bits`'s content hash
(§6.1), in the parent's coordinates: row `view·2^{ν} + base + j +
t·2^{lg_rows}`, column the atom's bit-form column in `R`, except that a
row's 128 entries on one element's bits, `v·β_u` on bit `u`, are written
as one entry `v` of `sc.rest`'s field form at that element's power zero
(the same bit-form matrix, `Φ`'s row zero being the packing basis):
`sc.rest`'s field-form entries in the application's rows are those, and
`sc.rest.app` holds the rest. A setup inverts that map at the shape this
record states (`ScShape::app_terms`), a bit-form entry to an atom and such
a field-form entry to the element it reads whole, and refuses a file whose
entries it does not invert — an entry past the block, a column no atom
names, a field-form entry of the application's rows at a Frobenius power
or off the tiles, an entry of the fourth view, or any entry with no
application — and the
tape and the system the setup rebuilds at that shape must be `S`'s, so a
record that disagrees with the tape is refused there (`Rule::Setup`).

### 10.6 The walk's facts, for a setup

Facts of the level's own walk that its prover reads and its tape does not
state, recorded where the level is emitted
(`morps_snark::artifact::emit`) from the shape it was proved with
(`CompiledShape`), so a setup can take them from the artifact. No verifier
reads them.

| field | meaning | where it comes from |
| --- | --- | --- |
| `eval_slot` | the message element of the lincheck's evaluation, the batch's masked claim (`docs/zk-pads.md` §5.6) | `CompiledShape::eval_slot` |
| `block_slots` | the message elements of the block claims, in claim order | `CompiledShape::block_slots` |

**The declared shape** (`docs/setup-phase.md` §3.5) is the last group's
`capacity` (§10.0) with the PCS the geometry record (§10.3) and the
opening's numbers on the tape (§10.2) state together.

## 11. Validation

A loader MUST refuse a level's artifact that breaks any rule below, and
MUST check them before a run (`Artifact::decode`). The column says
which the second implementation, `python/morpsa`, checks. Each rule is
checked at the mode the magic names (§2).

| rule | the check | Python |
| --- | --- | --- |
| **L1** presence | a level part follows the outputs iff the tape reads a `Cap` — a `MORPSC20` tape that reads none is refused, as is a level's bytes at a tape-only decoder; the `Cap` reads are the schedule's first items, kind 6, arity 2, and `cap_len` is a power of two | yes |
| **L9** the end | nothing after the geometry record | yes |
| **L10** the query set is the tape's | the tape holds one query set (§3.1); its root is exactly the `Cap` reads' elements and its message exactly the `UBar` reads'; its matrix is `pcs.encode` at `(log_domain, ⌈log₂ msg_len⌉)`; its point, reversed, is the row rounds' `α`; its `PowNonce` is the tape's one `PowNonce` read, clear, of arity 1, its last read; its fold nonces are exactly the `FoldNonce` reads' elements (none when it does not grind); it is salted exactly under `MORPSA20` (`check_query_set`). The security a decider reports and the proof file's shape are read off it (`OpeningDims::of_set`) | yes, but its matrix (Python's decider resolves it by its content hash from the encoder's CART file) |
| **L11** the row half's param | one `pcs.row_mle` call, its param's pieces (§7.1) ascending and disjoint in their columns, each nonempty and inside the row the `UBar` reads hold, `ν_c = ⌈log₂ end⌉`, `ξ` its `ν_c` inputs; no slot named by two relations (`check_row_half`, `morps_artifact::leaf::row_pieces`) | yes |
| **L13** the application | the application record (§10.5) is all zero, or has `hashes` a power of two of at least 4, `lg_t ≤ 6` and `lg_rows + lg_t < 31` | yes |
| **L14** the walk | `eval_slot` and every block slot name an element a kind-0 read reads, and no two are one element (`check_walk`) | yes |
| **L16** the groups | every group (§10.0) has `arity ≥ 1` and a `mode` of `0` or `1`, and its `role` is `0xFFFF_FFFF` exactly when its `capacity` is `0` | yes |

A **parent**'s key directory check (`ProverSetup::records`, which runs
the pass, `honest::system`) also checks §4.2's marks: its pass refuses
marks that leave a node over `z` naming a product no cell holds, a vector
entry naming two, or a marked node no root reaches. A validating setup
(`ProverSetup::over`, `VerifierSetup::new`: `cache::admitted`) checks
**L15**: every product node and every marked node (kinds 18, 19) is one a
root reaches — a check, a relation's constant or a call's argument
(`padded::reached`, over the pass's cone). A setup's plan of its children's artifact
(`honest::plan`) takes L15 as given and walks no node: it counts
its rows by kind off the header's totals (`morps_core::artifact::Kinds`),
which the validating decoder holds to the records and a trusting one
(`decode_tape_vouched`) takes as given. A loader and a
decider do not check either; the Python decider does not.

A level part that ends early — inside the groups, the application, the
walk, the geometry or the pattern — is refused as **truncated** (`morps_artifact::artifact::Rule::Truncated`),
which no rule above names. P1, L2, L3, L3′, L5 and L6′ are retired with the
records they checked, and L12 with the expanded calls; L4, L7 and L8 are not rules of this level part. The geometry has no loader rule: it is the
setup's (§10.3). The arity has no rule of its own (§13).

**Order.** Both readers check the tape part (§2–§6, the query-set rules), then L1, L10,
L11, the groups (L16), the application (L13), the walk (L14) and the geometry (each running
out truncated), then L9, so
bytes that break two rules are refused by the same name in both.

**The family's admission** (`Decider::admit_family`, `admit_dir`;
`python/morpsa/interp.py` `Decider.admit_family`, `loader.admit_dir`;
`docs/family-key.md` §7) admits a family: its manifest (§8) and exactly
the artifacts it names, each admitted as a level is, then every group of
every role held to the family. Each rule is named alike in both deciders
(`morps_decider::Error::family_rule`):

| rule | the check | refusal |
| --- | --- | --- |
| **F1**, **F2** | the manifest's bytes; no hash twice (§8) | `Error::Manifest` |
| **F3** | a directory's manifest is stored under its key in hex, `.morpsf`, as an artifact is under its hash | `Error::BadArtifact` |
| **F4** | every role's artifact is handed in, and no other | `Error::MissingRole`, `Error::NotInFamily` |
| **F5** | every group's role is `NONE` or less than `n` | `Error::GroupRole` |
| **F6** | every group's `mode` is the mode its role's artifact's magic names | `Error::GroupMode` |
| **F8** | the groups' roles' compiled systems (`Content::system_hash`, `level.system`) appear in the level's declared table (§6.1) in group order, each after the one before; a stand-in group is held to none | `Error::GroupSystem` |
| **F7** | at `decide`, before the label: the header's public key is an admitted family's, the header's artifact is a role of it, and that role is the caller's `Expected::role` | `Error::Key`, `Error::NotInFamily`, `Error::Role` |

F8 ties each group's role to the system its parent's table declares, by
hash alone: it does not tie a group's `arity` or `capacity` (a list naming
the right roles in the right order at other arities or capacities
passes), which the setup's rebuild refuses (`VerifierSetup::of_family`,
`docs/family-key.md` §9.1); no verifier reads either.

A decider's admission (`Decider::admit`) then resolves every matrix the
tape names in its store and builds each call's leaf, its param checked
against its file, before any run: a matrix the store lacks is
`Error::UnknownMatrix` at admission. Admission builds everything that is
a function of the artifact and the matrices once, the leaves holding
indices into the store; a run does only what depends on the proof (the
row leaves from `ū`, the matrix MLEs at the proof's point, the hashing,
the tape's straight-line run).
`morps_snark::testing::admission` edits a level's artifact into the
negative cases of L10, L11, L16 and the query-set rules (the nonce or the row read
after the queries, a query challenge read as a
field value, no query, a second set or none, the root, the salt, the point
or the fold grind moved, a group of no child or of no mode, a role and a
capacity that disagree), and a family into those of F1, F2, F4, F5, F6
and F8 (`family_cases`, `family_group_cases`); `emit_fixtures` writes them beside each proof
directory (`admission/`, `admission/families/`), checked refused by Rust, and
`python/morpsa/run_fixtures.py` holds Python to the same rule for each.

**Resource bounds.** The rules bound every count a reader allocates by
the artifact's bytes, but for these, which are bounded by the format and
accepted: `pcs.row_mle`'s cube, `2^{ν_c}` with `ν_c ≤ 41` (L11), is laid
when a run evaluates it, and a decider builds `pcs.encode` at `log_domain ≤ 40`
before the first Merkle check. A deployment that admits artifacts from an
untrusted source bounds them with its own limits. A proof file's trailer
length is computed with checked arithmetic and a length past `usize` is
refused (`FileError::Shape`).

## 12. Trust: the level part is the key's, and is not re-derived

A verifier uses its artifact because the key commits to it: no verifier
re-derives its tape from the statement, and it does not re-run the
compile. Everything it reads is the tape, and the rules above make the
tape one a conforming interpreter runs without reading out of bounds or
panicking: L11 keeps every piece of the row half's param inside its cube.
The contraction of the relations on committed cells is the tape's nodes
(§4.1), which the key binds as it binds every node. Whether the tape is the statement's is the artifact's
**provenance**, established once, when it is emitted.

**How the artifact is produced.**

- **The prover** derives the level's shape once (`CompiledShape::derived`: its
  source tape recorded, compiled and laid out) and proves with it; the
  tape it records writes the row half's param and its contraction from
  that shape (`ligero::protocol::{row_mle, p_hat}`).
- **The emitter** (`morps_snark::artifact::emit`) writes the groups and the
  geometry record of its PCS's grid (`Geometry::of`) and hands back the
  artifact made from what it wrote (`Artifact::emitted`). A debug build
  decodes the bytes back as a loader does, holds the artifact to them, and
  asserts that the tape and geometry build that PCS; a release build does
  not, and the tests hold every keygen fixture's key to the loader
  (`support/keygen.rs`'s `assert_loader_admits`).
- **The verifier** reads the tape (`Artifact::decode`) and runs.
- **A setup** builds the level's PCS from the geometry and the tape
  (`Pcs::of_artifact`), refusing one that is not the tape's.
- **An audit** (`morps_snark::artifact::audit(art, cfg, statement, deferred)`) derives
  the level's shape from the statement over that PCS and refuses one that
  does not shape or makes another arity. The decider does not audit: a
  holder of the statement audits the artifact the decider admitted
  (`Decider::admitted`, then `morps_snark::artifact::audit`); standing tests audit the
  deployed level and the fixed points `S` and `S₂`.

## 13. Arity

**`K`, the children a level verifies**: the number of children in the
level's workload — the child openings it holds side by side, group by
group, each group's of one shape (`HashLayout::arity`), which its SC
consumer, when it has one, verifies together (`ScShape::arity`); the sum
of its groups' arities (§10.0). `S` and the deployed level are
`K = 1`; `S₂` is `K = 2`; a level with no workload — a `NoStatement`
level — is `K = 0`. A stand-in level over `K` children's data is `K` too,
SC consumer or not. `Statement::groups` answers it, a group at a time. It is a
sum of `u32` counts, and a level of arity `K` has its own artifact: there is no
runtime arity and no optional child.

**Where it is read.** Not by a verifier of the level: the tape already
is a `K`-child verifier, straight-line, and the layout places whatever
it names. By the level's **consumers** of it as a shape: the key
cache (`recursion::cache`: a `K`-ary parent reloads `K` child files,
`docs/proof-format.md` §8, whose headers must all name one artifact), a
parent's workload builder (`workload_over([Child; K])`, which refuses
children of different schedules), and the shape finder
(`recursion::finder`), whose two copies of a filler must relabel onto
the level's own objects. The key commits to it
so that none of them takes it on trust.

**Nothing in the format assumes `K = 1`.** Every place a child count
could hide is a count or a flat list:

| where `K` shows | how the format says it |
| --- | --- |
| the SC consumer's stacked committed block | one aligned block, its claims the tape's arithmetic |
| per-child streams: `ũ`, the column folds, the owed claims | padded IOP elements, whatever their number |
| per-child transcripts and query tiles | the tape and the CART files; nothing in the level part |
| the children's key and states | the key is the public item's, one for all `K`; each child's state is committed in its block; never in the artifact |
| committed accumulators through `z` (`ProofConfig::children`) | the tape's arithmetic — a different count from `K`: the deployed level and `S` verify one child and commit none |
| the level's own commitment and evaluation claim | one each, at any `K` |
| the accumulator it leaves | the declared table (§6.1) and the tape's outputs; the contractions are the tape's calls |

**No loader rule reads `K`**, deliberately. Nothing in the bytes
determines it: the stacked block's size and the streams' count are
consequences of `K` and of the consumers' shapes together, and a rule
that inverted them would be a second copy of the consumers. A consumer
that builds a `K`-ary witness checks its inputs against `K` itself.

## 14. Sizes

The tape part's fixed costs: the header, 8 + 132 bytes; a constant, 16
once in the pool and 4 at each node or coefficient that names it; a linear
node, `3 + d` bytes for its unit run and `d + c` a weighted term, `d` and
`c` the varints' bytes (one below 128); a read, 4. The level part's size: the groups, `4 + 16·G` bytes; the application, 12; the walk, `8 + 4·n_block`; the geometry record,
`28 + 2·2^b`. The row half's param is the tape's: `pcs.row_mle`'s
`16·(1 + 3·pieces)` bytes. The formulas (§4.1) are nodes and cost what
nodes cost. The tape part dominates.

## 15. The Python decider

`python/morpsa/interp.py`'s `Decider` runs §9 on a level from its proof file
(admitting only a level whose outputs its run decides, `interp.undecided`),
its leaves from `cart.py` (CART v5) and `leaves.py` (`pcs.row_mle` over its
param), its query sets from `query.py`; it is the second implementation of
the decider contract (§9).
`python/morpsa/artifact.py` decodes `MORPSA20` and `MORPSC20`: the magic
is read once into a `Mode` value (`PADS` or `PADS_CLEAR`), carried as
`Artifact.mode`, and every mode-dependent rule reads it, as does the
proof file's salt (`proof.py`). Any other magic is refused. `decode`
returns an `Artifact` for a tape that reads no `Cap`, and a
`Artifact` (the `Artifact` plus a `level`: the groups and their arity, the application
record, the walk record and the opening record its tape states, `opening_of`) for one that does, its `hash` over
all the bytes. It checks the rules marked in §11's Python column; each
refusal is an `ArtifactError` whose `rule` is `"L1"`, `"L9"`, `"L10"`,
`"L11"`, `"L13"`, `"L14"`, `"L16"` or `"Truncated"`. `family.py` reads the
manifest and its key (F1, F2, a `ManifestError`), and `Decider.admit_family`
and `loader.admit_dir` the family's rules F3–F8 (an `interp.FamilyError`
or, at `decide`, `KeyMismatch`, `NotInFamily`, `RoleMismatch`), each by
its §11 name. Usage is `python/README.md`.

**KATs.** `morps_core::interp`'s `the_source_tape_kat` (a toy tape-only
artifact under `MORPSA20`, its proof and outputs) and
`the_padded_row_kat` (the toy's relation, a proof padded at committed
pads, its constant and coefficients) pin the tape part's bytes and
meaning, and `test_kats.test_source_tape_kat` and
`test_kats.test_padded_row_kat` check the same bytes.

