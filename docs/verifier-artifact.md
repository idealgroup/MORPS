# The verifier artifact: the IOP as data, derived rather than written

**Status:** design rationale, for the wire format in
`verifier-artifact-format.md`. Last checked against code 2026-11-07
(§2, §3, §5, §7: the padded meaning).

The verifier exists as a *data structure* — a serialized straight-line
program per instance shape — from which other things are built:
verifiers in other languages (`python/morpsa`), a decider that runs a
proof from files (`morps-decider`), a recursive verifier's constraint
system (the padded meaning of a level's compiled tape), and the target of a
formalization. This document says what that data structure is, where it
comes from, who consumes it, and what stays out of it. The bytes are
`verifier-artifact-format.md` ("MORPSA" below).

The one design decision everything else follows from:

> **The artifact is derived from the domain-generic verifier by running
> it in a trace domain. It is never hand-written.**

The generic verifier (`morps_core::sym`) is the single source of truth,
mirror-locked to the hand-written prover through `Shape` and the tag
registry. The artifact is one more output of that source, exactly as the
zk rows are.

## 1. Three roles

| role | what it is | trust status |
| --- | --- | --- |
| **generator** | the `Ring`-generic verifier, run in the trace domain (`morps_core::trace`) | produces artifacts; not deployed |
| **artifact** | a straight-line program per instance shape, serialized | validated at load; the object a proof of the verifier reasons about |
| **interpreter** | a small fixed program that walks the tape against a proof (`morps_core::interp`; `python/morpsa/interp.py`) | the verifier that runs from files, one per language |

The monomorphized `Native` verifier is the differential-test oracle. The
prover is hand-written and fast, and cannot drift from the generator
because both walk the same `Shape` tables (`morps_core::channel`).

**Why the interpreter matters.** The point of the artifact is trust
transfer. If a formal proof covers "interpreter semantics + validated
artifact ⇒ this IOP" but production ran only the monomorphized generic
code, the formal result would attach to something not deployed, and the
connection back would be a testing argument. With the interpreter and
the artifact, the verified object is the running object, and the
trusted base is one small interpreter, the leaf implementations, and a
linear-time artifact validator.

## 2. Why derivation is possible, and why hand-writing is wrong

**Possible.** `Ring` has no inverse and no equality-as-control-flow, and
`Source::emit` states checks rather than branching on them. A verifier
written against this interface is straight-line once the instance shape
is fixed: the same challenges are drawn, the same messages read, the
same relations emitted, on every transcript. That is the property that
lets one symbolic run flatten the whole verifier into a finite tape. The
only data-dependent control flow in the system is the PCS opening's
query phase (queried indices come off the sponge), and §6 says how it
is scoped.

**Hand-writing is wrong** for the reason the typed channel exists: a
data structure written independently of the prover is a second
description of the protocol, and their agreement becomes an invariant
somebody maintains. Derived from the same source the prover mirrors,
agreement is a property of the construction — the same argument
`sym.rs` makes for the padded meaning being the plain verifier read at
$$ v = x + m $$, each sent element plus its own pad (`docs/zk-pads.md`
§3.3).

## 3. The trace domain

One value domain alongside `Native` and `Padded`:

- A value is a **node id** into an append-only op tape (SSA, no
  mutation, structurally shared).
- A message read appends one node per element, numbering them across the
  whole transcript exactly as the padded domain does — the pad cursor
  and the trace cursor are the same counter.
- A squeeze appends a challenge node.
- `Arith::add` and `Arith::mul` append sum and product nodes; constants are
  inline constant nodes.
- `Source::emit(p)` records a check: *this node vanishes*.
- A committed cell (`z_cell`) is a value no one supplies; in the trace,
  anything built from one is secret and `public()` refuses it, so an
  escape fails at the escape.

**Leaves.** A generic verifier that needs a computation `Ring` cannot
express — a bit test on a challenge, a Keccak hash, an evaluation of a
matrix it does not hold — calls a **leaf** (`morps_core::sym::Leaf`,
through the handle's `leaf`): `Native` and `Padded` call the
registered function, and the trace records an opaque call node. The
registered set is exactly the list of functions every interpreter must
implement natively (MORPSA §7). The policy that decides the granularity:
a host-side computation becomes a leaf at unit granularity first, and
leaves are unified afterwards from what the tapes show. Baking a
computation into a constant is the one irreversible move, since the tape
loses it, while a leaf can later be inlined into `Ring` arithmetic or
merged without changing the walk.

The trace domain composes with the others unchanged: running a level's
compiled tape in the affine domain gives its rows over the pads, so the
padded relations are derivable from the artifact alone (§7).

### 3a. There is no univariate in the format

Round polynomials have no type in the format. *Encoding* is pinned by
the message schedule: a read event says which field elements arrive
when, tag-framed; that they are the coefficient tail of a compressed
round is a convention of the generator's protocol code, mirror-locked to
the prover by the tag. *Evaluation* is pinned extensionally: the round
updates (`morps_core::round`) are pure functions over `Ring`, so tracing
unrolls them, and the tape *contains* the arithmetic — the dropped
coefficient's recovery included — as sum and product nodes over message
and challenge slots.

So the format's arithmetic semantics are two operations in
$$ GF(2^{128}) $$ in the 0x87 polynomial basis, and everything
intensional is a leaf. A univariate primitive would smuggle basis,
coefficient-order and evaluation-order conventions into every
interpreter, each a place to diverge; unrolled arithmetic leaves no
room, which is what lets the differential test cover everything. The
structure is recoverable where needed: per-node degree in the message
slots is what the affine domain measures (its cross slots, priced by
`morps_core::audit`), and "this tape segment evaluates that univariate"
is an interpretation lemma about the tape.

## 4. The artifact

One artifact per **instance shape**, fully unrolled. Not universal, and
not per proof: two proofs of the same shape use the same artifact, and
§7 makes that a checked property. Its contents (MORPSA §2): the
schedule (reads, squeezes and leaf calls in order), the node table, the
calls, the checks, relations and outputs, the matrix and declared tables, and for a
level, the level part — the commitment the tape opens, where each slot
is committed, and the arity (MORPSA §10). Serialization follows the
CART precedent: a normative spec document is the format's definition,
the Rust generator the reference producer, and the encoding a flat,
versioned binary.

### 4a. Matrices enter by hash, never by value

The matrices a verifier's leaves evaluate do not live in the artifact.
It carries a **matrix table**: an ordered list of CART content hashes
(`docs/cart-format.md` §8), SHA3-256 over a matrix's canonical form,
which excludes names, labels and file position, so identity tracks the
matrix rather than the file it arrived in. An interpreter resolves
entries against a local store and checks each hash before use.
`docs/matrix-catalog.md` lists the matrices.

**A call names its matrix explicitly**, by an index into that table,
and the table is built while recording from what each leaf declares
(`Leaf::matrix`). So a reader needs nothing but the artifact to know
which matrix each call wants, and no code that knows a leaf's `param`
conventions — which is what lets adding a matrix be a data change
(`docs/matrix-folding.md` §8.1). The cost is four bytes a call and a
re-interning when tapes compose.

Two reasons for the indirection. Size: matrices scale with the circuit
while the tape scales with the transcript. Independence: the artifact
freezes the IOP, the matrix format freezes the statement's wiring, and
they version separately.

### 4b. The proof describes its own verifier

The artifact's hash is the **verifier key** (MORPSA §8), and every run
absorbs it right after the label, before anything the tape records
(`morps_core::transcript::Transcript::keyed`). A proof therefore commits
to the exact verifier it was proven against: transcripts under different
artifacts diverge in the sponge at the first squeeze, so a proof cannot
be replayed against a different tape. The self-reference has no fixpoint
problem because the hash is not a constant inside the artifact: the
interpreter computes it from the bytes it loaded, and the prover absorbs
the hash of the artifact it targets. Determinism (§7) is what makes the
hash meaningful: equal shapes produce byte-identical artifacts. The hash
is the sponge over the framed layout under the label
`morps-artifact-hash`, equal to SHA3-256 of that layout; replacing it
bumps the magic.

One boundary, stated honestly: this binding makes the proof and the
artifact agree with each other; it does not tell a relying party that
the artifact is the right one for the claimed statement. The relying
party pins the expected key, as it would pin any verification key. In a
recursion the key is the proof's public input, checked level by level
(MORPSA §8).

## 5. Two meanings, one walk

The interpreter is generic over the value domain exactly as the
generator is: `interp::run` decides checks at `F128`, while
`interp::run_proof` reads a level's compiled tape with every element as
sent, and returns its relations (MORPSA §5) as rows over the pads
(`docs/zk-pads.md` §3.3). The decider runs a level that way and decides
the opening natively (`Decider::run_proof`).

**Leaves are shared literally.** The interpreter's leaf table points at
the same functions the generic `Native` run calls, so the differential
test isolates exactly what the artifact adds (the flattened arithmetic
and schedule): any divergence is a generator or interpreter bug, never a
leaf discrepancy.

Performance is a non-question in the direction that matters: dispatch
over a straight-line tape of field ops is noise next to the hashing in
the PCS opening, and load-time validation is once per shape.

## 6. What a leaf is, and why the query half is a record

A leaf is for what closes over context the tape does not carry, or for a
fixed linear map the setup owns (`core.linear_map`); what the verifier
evaluates from its own values is the tape's nodes (its formulas,
`verifier-artifact-format.md` §4.1). The opening of a level splits at a
**seam**:

- **The row half is on the tape**: the λ batch, the ring switch, the
  rounds and the terminal, with one leaf, `pcs.row_mle` (a contraction
  over the proof's row, which a recursive verifier takes as a claim
  rather than evaluating), and the orbit derivation and the contraction
  of the relations as formulas, the tape's nodes.
- **The query half is on the tape too, as a query set** (MORPSA §3.1,
  [`query-sets.md`](query-sets.md)): the nonce
  and the query squeezes are events, and the grinds, the positions, the
  opened columns and paths (the proof's advice, never absorbed), the
  hashes, the paths, the cap selection, the fold and `Enc(ū)` at the
  positions are one query set. A set makes no node, so the dataflow is
  the row half's alone; a parent checks the set with its hand-written
  query consumer and steering (`docs/recursion.md` §11).

Merkle and sponge internals are never in the artifact: it fixes *when*
and *what* is absorbed (tags, arities, order), never how Keccak permutes.
The prover is never derived; its lockstep with the artifact is inherited
from its lockstep with the generator. Artifacts are fully unrolled per
shape; a compressed loop form would be a size question, not a semantic
one.

## 7. Validation and testing

**Load-time validation** (linear in the tape): the magic and the leaf
ids known; tags in the protocol ranges; arities bounded; counters equal
to what the schedule implies; node references in bounds and backward
only; matrix references inside the table; and for a level, the level
part's L rules (MORPSA §11). This is the natural first target of a
formal proof.

**Differential tests** (`morps-iop/tests/interp_differential.rs`):
for every proof in the suite, tampered ones included, the interpreted
verdict equals the `Native` verdict
(`layer_verdicts_match_native_on_honest_and_tampered_proofs`,
`chain_verdicts_match_native`); a proof is refused under any artifact
but its own (`the_proof_binds_the_artifact_it_was_proven_against`). The
Python decider reaches the same verdicts (`python/morpsa/test_decider.py`).

**Determinism**: generating the artifact twice, against different proofs
of the same shape, yields byte-identical artifacts — the check that the
trace captured shape and not transcript, on which the key (§4b) rests
(`trace_determinism` in `morps-iop` and `morps-pcs`).

**Matrix consistency**: a level's compiled verdict is the textbook
verifier's (`the_compiled_verdict_is_the_textbook_one_padded`, `_clear`,
`morps-snark/src/pads/tests.rs`), its artifact decodes
and refuses a source tape
(`the_artifact_admits_its_grammar_and_refuses_a_source_tape`), and the
padded row KAT pins the row a relation gives at its pads
(`morps_core::interp`'s `the_padded_row_kat`). A level's artifact is
audited against the statement it was emitted from by a recompile
(`morps_snark::artifact::audit`, MORPSA §12).

## 8. The formal target

The artifact is what a formalization takes: the validator first,
then the interpreter's semantics, then per-protocol statements over the
denoted IOP, with the PCS axiomatized at first. None of it is in this
repository.

## 9. Open questions

- **How much of the query half to lift into the format.** It is a record
  because its context closes over the proof (§6). A lookup formulation
  of the queries — the queried positions and values checked against the
  committed data by sumcheck rather than by indexing — would make it
  straight-line, at the cost of a format revision.
- **Whether the formal statement targets a validated-artifact class or
  one artifact per shape.** Per shape is weaker but immediate; the
  validator route is why the validator is specified as a first-class
  object.
