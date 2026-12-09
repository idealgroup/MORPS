# Zero knowledge by pure pads and a compiled verifier system

**Status:** normative spec of the deployed and only level mode, last
checked against code 2026-11-08.

**Figures.** The census of the fixed points and of the deployed level is
the code's pins (§4.4, §12.6). Other figures marked *measured* were
measured by a scratch prototype on an earlier mode's fixed-point caches
and say so; every other figure is an estimate and says so.

**Where this sits.** The opening that proves the linear constraints is
[`zk-lincheck.md`](zk-lincheck.md) (its claim type
[`pcs-interface.md`](pcs-interface.md) §2); the verifier as a tape is
[`verifier-artifact.md`](verifier-artifact.md) and
[`verifier-artifact-format.md`](verifier-artifact-format.md); the
transcript rules are [`transcript.md`](transcript.md) §2; the parent's
view of a child is [`recursion.md`](recursion.md); the accumulation and
its error table are [`matrix-folding.md`](matrix-folding.md) and
[`accumulation-soundness.md`](accumulation-soundness.md).

**Code.** `morps_snark::system`: the system protocol's `prove` and
`verify`, `Gate`, `Stack` (the stacked `[U;A;B]` as data), `ULayout` in
the part the protocol reads; the leaves `CoeffMle` (`level.coeff_mle`)
and `SentMle` (`level.sent_mle`) are `morps_core::leaf`'s, registered in
[`verifier-artifact-format.md`](verifier-artifact-format.md) §7, with no
`LeafKind` role yet. The prover reads `K₁`, `K₂` off its own stream
with the compiled verifier's system half (`pads::trace::system_walk`).
`morps_snark::system::compile`: `compile`,
`Compiled`, the `p` program `Program`, `Compiled::stack` (the
`Stack` above, read from the file the compile writes). In `morps_core::sym` the
sink `Padding`, the pad cursor `PadCursor`, the pad scale `PadScale`
(`Unit`, `Zero`) and the padded domain `Padded`; `Source::padded_message`.
A level's relations `trace::Relation` (§9.1) and their derivation
`morps_core::relate::relate` (§5.5), the level's run
`morps_core::interp::run_proof`, the recording's reading types
`trace::{Sent, Truth}` and its hooks `trace::Trace::atom` and
`drop_checks`. The CART writer
of `level.system`, `morps_snark::system::{system_file, system_artifact, system_hash}` and its
reader `system_of`. In
`morps_artifact::mode` the modes `Pads`, `Clear` (trait `PadMode`); at
`morps-snark`'s root `CompiledShape` (source tape, compile, layout),
`Layout`, `morps_snark::prove`, `morps_snark::trace`, `morps_snark::read`,
`morps_snark::verify`, `source_tape`; `morps_artifact::artifact::Artifact`;
`morps_decider::Admitted`. For a parent: the padded
meaning of a compiled tape as `V` and `R`, `morps_snark::wiring::padded::views`,
its shape `padded::plan` (`Plan::vblocks`); the direct Hadamard run and its
stripped riders `morps_sumcheck::hadamard::Prover::{direct, stripped}`,
`Stripped`, `stripped_step`; the SC consumer's direct opening
`morps_snark::recursion::consumer::Sc::of`, `morps_snark::recursion::sc::{ScShape::of,
VectorShape, Scalar::Vector}`; the middle matrix `level.system`
(`morps_snark::recursion::consumer::ScMatrices::middle`). The deployed proof
`morps_snark::recursion::proof::{prove_proof, trace_proof, verify_proof}`, a
parent's view of a child `honest::{system, fill}`, and the fixed points
`morps_snark::recursion::{finder, setup, cache}`. Protocol code names none of it
(`AGENTS.md` §3).

---

## 0. The design in brief

1. **Commit once, before any challenge:** the witness, one uniform pad
   per element the IOP sends past the cap (`m`), the committed block
   (`z`), two free cells (`d_A`, `d_B`), one pad per element the system's
   own rounds send (`h`), and the opening's pools. No `ρ`, no product
   cell, no masked extension.
2. **Every padded element goes out as `x = v + m`.** The protocols are
   textbook: no protocol crate contains zero-knowledge code. The prover's
   only zk component is a sink that adds the pad; the verifier's only zk
   component is the compile step.
3. **The compile step** turns the level's textbook verifier tape (the
   *source* tape) into a *compiled* tape. Its public arithmetic becomes
   the **primitive vector `p`**: the constant, the challenges, the leaf
   outputs, and the output of every public multiplication the system
   names, each computed once (the `p` program, recorded as tape nodes).
   Every check of hidden degree at most 2 becomes terms of one system
   over fixed matrices `U`, `A`, `B` (one CART file named by content hash):
   `U` forms each term's coefficient as a fixed linear combination of
   primitives, `A` and `B` its two operands as fixed linear forms over
   `u`.
4. **After the IOP:** squeeze `λ`, `ℓ = ⌈log₂(n + 1)⌉` coordinates for
   `n` checks; the verifier runs the `p` program
   (`λ` folded in); the system is the one batched sum
   $$ \sum_{j \in \{0,1\}^{n_g}} (U p)_j \,(A u)_j\, (B u)_j \;=\; 0, \qquad u = (p \,\|\, x \;\big\|\; m \,\|\, z \,\|\, d) . $$
5. **Phase one** (degree 3, `n_g` rounds, padded) reduces it to the
   landing `q·a·b`, sent in the clear and made uniform by the free cells;
   **phase two** (degree 2, `n_y` rounds, padded) reduces `(q, a, b)` to
   one deferred evaluation of `[U;A;B]` and `ũ` at one point, whose public
   half the verifier evaluates and whose hidden half is sent padded.
6. **The opening** receives five linear constraints (the evaluation
   claim, the block claim, the two round chains `K₁`, `K₂`, the hidden
   half's tensor claim) and proves them in zero knowledge, as today.
7. **A parent** arithmetizes the child's compiled tape: the `p` program
   becomes gates, the system's checks a few hundred more, `x̃` and `p̃` at
   the child's point become claims on blocks the parent already holds,
   and `[U;A;B]` takes `W·T`'s place among the accumulated matrices.
   `P̂` over the child's slots, `Tz`, `W`, `W·T`, `CH-11`, `ω`, `g`, the
   part bit and round, the child's `ρ` cell, the `ZCross` columns and the
   second-order coefficients are deleted. A parent's gates and `Aux` for
   a child are §12.6's.

**What is decided** (owner, 2026-11-06, restated): the compile step is
soundness-critical and that is acceptable (it already is for recursion);
the native verifier may do about twice the multiplications; no masked
hint beyond what a textbook protocol sends (the running-claim hint is
excluded); one commitment a level, every random value drawn up front
from the `ProverSeed`; zero knowledge must close; no soundness lever of
the G1 kind; simplicity first, gates incidental but not to regress; the
gate form of item 4, with `p` the primitives only (owner, 2026-11-06).

**What this design leaves to others.** How `p̃` at a point is obtained is
one interface (§11.1): by default the verifier computes `p` and
evaluates it, and a parent reads it off blocks it already holds; a
whole-program layered evaluation is being costed separately and may
replace either side. Nothing here depends on where the query padding
sits in a row (§11.2).

---

## 1. Notation

| symbol | meaning |
| --- | --- |
| `v_t` | the true value of padded element `t` (what the textbook prover would send) |
| `m_t` | its pad, a committed uniform cell |
| `x_t` | what goes on the wire, `x_t = v_t + m_t` (characteristic 2: `v_t = x_t + m_t`) |
| `z_k` | committed cell `k` of the level's block (child outputs, points, `U`) |
| `R_i` | check `i` of the source tape, a polynomial in `(v, z)` over public coefficients |
| `p` | the primitive vector: `p_0 = 1`, the challenges, the inputs and leaf outputs, and the outputs of the public multiplications and squares the system names, each once (§4.3) |
| `U`, `A`, `B` | the system's fixed matrices: gate `j`'s coefficient is `(U p)_j`, its operands `(A u)_j`, `(B u)_j` |
| `n_g`, `n_y` | log₂ of the gate box and of `u`'s index box |
| `h`, `h′`, `h_y` | the pads of phase one's coefficients, phase two's, and of `y_hid` |
| `d_A`, `d_B` | the free cells |
| `L` | the opening's list size, 23 at `S₂` |

A *hidden atom* is `v_t` for a padded IOP element `t` or `z_k`. A
*public* value is a function of the public item, the challenges, the
leaf outputs, constants and unpadded reads. Hidden degree is the degree
in hidden atoms. An **entry of `u`** is a hidden atom's columns
(`x_t + m_t` for `v_t`, `z_k`) or a primitive.

---

## 2. The committed objects and the layout

### 2.1 Inventory

All randomness is drawn from the proof's `ProverSeed` before
`pcs.commit`, on labelled sub-streams, and lies in the one grid:

| object | count at `S₂` | drawn | in the grid as |
| --- | --- | --- | --- |
| witness `w` | as today | — | the bit region |
| IOP pads `m_t`, one per padded IOP element (every element the IOP sends past the cap) | 2,779 (§12.6) | `seed.stream("level.pads")`, first | the **pad runs**: the dyadic cover of the pads' count rounded up (§2.3), the pads in transcript order, each run aligned to its size |
| system pads `h` (phase one), `h′` (phase two), `h_y` | `3n_g + 2n_y + 1` = 65 | the same stream, after `m` | the **system run**: one aligned run of `2^⌈log₂ 65⌉ = 128` element cells |
| free cells `d_A`, `d_B` | 2 | the same stream, after `h_y` | one aligned run of 2 |
| the committed block `z` | 477 used, 512 aligned (§12.6) | the child proofs (witness here) | the block run, as today (`Regions::elements_aligned`) |
| the opening's pad block, mask columns, random row, query padding, salts | as today | `pcs.pad`, `pcs.mask`, `pcs.random_row`, `pcs.query_pad`, `pcs.salt` | as today ([`zk-lincheck.md`](zk-lincheck.md) §1) |
| committed products | **none** | — | — |

The counts are functions of the shape: the IOP pads of the source tape's
read events, `n_g` and `n_y` of the compiled matrices (§4). The prover
draws them all before packing. `level.blinders` retires; `level.pads` is
drawn in the order `m, h, h′, h_y, d_A, d_B`.

### 2.3 The order of `u`

`u` is indexed by `n_y` bits: the top bit selects the public half (`0`)
or the hidden half (`1`), each a box of `2^{n_y−1}`. The box is only the
sumcheck's index space; only live cells are committed.

- **Public half** `u_pub = [p ‖ x]`, each block aligned in a box of its
  own power of two:
  - the `p` block, `2^{l_p}`: `p_0 = 1`, then every challenge the IOP
    squeezes and `λ`'s coordinates, in transcript order (all of them, so that the block
    is the contiguous run a parent holds, §11.1), then the tape's inputs,
    then the leaf outputs in call order, then the public products in `p`
    program order, then the squares. 2,355 entries at `S`, 2,612 at `S₂`
    (§12.6): `l_p = 12`;
  - the `x` block, `2^{l_x}`: the padded IOP elements in transcript order
    (element `i` of the IOP at index `i`, compact indexing): 2,178 at `S`,
    2,779 at `S₂` (§12.6), `l_x = 12`.

  With `l_p = l_x = 12` the half is `2^{13}` and `n_y = 14` at both shapes.
  In general the `x` block starts at `2^L`, `L = max(l_p, l_x)`, and
  `ũ_pub` multiplies each block's term by `eq(·, 0)` over its box's
  coordinates past its own size and over those above `L`
  (`system::ULayout::u_pub`).
- **Hidden half** `u_hid`: the runs of §2.1 that `u` reads — the pad runs
  of `m`, the block, the free cells — concatenated in **descending run
  size**, each therefore at an offset aligned to its size, with the same
  cell order inside a run as the grid's. The pad runs cover the pad
  count `n` rounded up to `n′`, a multiple of a power of two: the `n′`
  least in `48·popcount(n′) + n′ − n` among those that leave `n_y` as it
  is (the least such at a tie). The `n′ − n` cells past the pads are
  committed zeros no gate reads, as the block's run past its cells
  (`system::ULayout::new`). At `S`: `m` 2,048 (2,003 pads), `z` 256,
  `d` 2. At `S₂`: `m` 2,048, `m` 512 (2,473 pads in 2,560), `z` 512,
  `d` 2; 3,074 of 4,096. The
  system run (`h`) is not in `u`.

Then

$$ \tilde u(r) \;=\; (1 + r_{\mathrm{top}})\, \tilde u_{\mathrm{pub}}(r') \;+\; r_{\mathrm{top}}\, \tilde u_{\mathrm{hid}}(r'), \qquad r = (r', r_{\mathrm{top}}) , $$

$$ \tilde u_{\mathrm{pub}}(r') \;=\; (1 + r'_{12})\, \tilde p(r'_{<12}) \;+\; r'_{12}\, \tilde x(r'_{<12}) , $$

and `ũ_hid(r′)` is a sum over the runs of `eq` of the run's index prefix
times a field tensor over the run (§5.6).

---

## 3. The tape: source and compiled

### 3.1 Two tapes

- The **source tape** is the level's textbook verifier recorded at
  `Trace<Truth>`: protocol code generic over `Source`, every read of a
  padded element the atom `Truth(t)`, the true value
  $$ v_t = x_t + m_t $$, every check an
  `emit`, every output a declared output. It is an internal object of
  the build and of the tests; it is never a key, and it names the node
  kinds that only a source tape may (`Truth(t)`, `Z(k)`,
  [`verifier-artifact-format.md`](verifier-artifact-format.md) §4).
- The **compiled tape** is what the artifact holds and the key hashes:
  the source tape's schedule and public cone, with its IOP checks removed,
  followed by the `p` program, the system's reads, squeezes and nodes and
  relations, and the opening's (§3.2). Its meaning is defined below; it
  is the level's verifier.

A standalone fragment (a chain, a layer, a lincheck) has no level part
and no system: its tape is recorded at `Trace<Sent>`, every read of a
padded element the atom `Msg(t)`, and run in the plain meaning, on
unpadded proofs.

### 3.2 The compiled tape's schedule

In order:

1. the label and the public item (unchanged);
2. the cap: `Cap` reads, kind 6;
3. the IOP: every message read as a **padded read** (kind 0), every
   squeeze, every leaf call, exactly the source tape's;
4. `λ`: `ℓ` plain squeezes (kind 1);
5. phase one: `n_g` times a `GateRound` read (kind 0, arity 3) and a
   squeeze;
6. the landing: one `SystemLanding` read `[q, a, b]`, **unpadded**
   (kind 6);
7. `g = (g₀, g₁)`: two squeezes;
8. phase two: `n_y` times a `RoundPair` read (kind 0) and a squeeze;
9. `y_hid`: one `Scalar` read (kind 0);
10. the leaf calls `level.matrix_mle` on `level.system` at
    `(g, r_x, r_y)`, `level.coeff_mle` and `level.sent_mle` at `r_y′`,
    each a pure leaf whose arguments are its vector then the point — `p`'s
    entries as the `p` program's nodes, `x` as the IOP's padded reads — so
    the `p` program is recorded as tape nodes and every reader of the tape
    computes the one `p`;
11. the opening's row half, as today (kind 6 reads, `pcs.row_mle`, the
    duals' `core.linear_map` calls, and its formulas, the orbit
    derivation, the eq table at `r''` and the contraction of `K₁`, `K₂`,
    as the tape's nodes, `verifier-artifact-format.md` §4.1).

The system's two terminal checks are not on this schedule: they are the
tape's relations (§5.5), and the row half reads their constant nodes
through the batch.

### 3.3 Meaning (`MORPSA20`, `MORPSC20`)

- **A kind-3 node is the element as read, `x_t`, under every magic.** A
  source tape writes a padded element's true value as one atom,
  `Truth(t)`; a compiled tape names none.
- **Kind 0** reads a padded element: it claims a message slot that has a
  committed pad. **Kind 6** reads an unpadded element (the cap, the
  landing `q, a, b`, the opening's messages). Kinds 7 and 5 (the masked
  mode's masked read and nonzero squeeze) are retired, refused under every
  magic.
- **Node kind 14, `Truth(t)`** (`trace::Node::Truth`), legal for an
  element a kind-0 read read, and only on a tape with no relations: a
  source tape. It places its read as a kind-3 node does. It is the
  compile's input; no run gives it a value, and a run refuses a check,
  output or call argument that reaches one. Node kind 12 (the pad atom
  `Pad(t)`, read as `Msg(t) + Pad(t)`) is retired.
- **A relation** (`trace::Relation`,
  [`verifier-artifact-format.md`](verifier-artifact-format.md) §5) is a
  constant node and a list of `(slot, coefficient node)` in ascending
  slot. It is linear in its pads by its shape. At the clear level it has
  no term (§8).
- **A run of a level's tape** (`interp::run_proof`) evaluates every node
  as an ordinary field value. Each relation becomes a **row** over the
  pads, handed to the opening with the checks left to decide natively.
- The p program, the system's sumcheck chains, `ũ_pub` and the clear
  checks are ordinary public arithmetic.

So a compiled tape has three kinds of checks:

| class | what | decided by |
| --- | --- | --- |
| clear checks | the opening's (row half): in the compiled tape, never in a source tape | the verifier, natively, on `x` |
| system rows | `K₁`, `K₂` (§5.5), the tape's relations | the opening |
| — | the IOP's checks | **not in the compiled tape**: they are the system |

A clear check reads a padded element as `Msg(t)`, the element as sent:
the opening checks the batch's claimed values as sent (§5.6, row 0, whose
value is `x_e` with `m_e` at coefficient 1). This reinterpretation is safe
only for the opening's checks, which the compiled tape records after the
system; the source tape holds no opening, and the compile refuses a
kind-6 read past the cap and an output of hidden degree above 1 (§4.7).

### 3.4 What the source tape must satisfy

Checked by the compile step, which refuses otherwise:

1. every check of the IOP has hidden degree at most 2;
2. no formula or leaf reads a value of positive hidden degree (a
   formula's inputs are public by construction: the recording refuses a
   secret one, `verifier-artifact-format.md` §4.1; the only formula whose
   input reads a sent element is the opening's orbit derivation, whose
   input is the opening's kind-6 reads, public here);
3. every output is public or of hidden degree 1 and consumed by the
   level's batch (the lincheck's evaluation is the one such);
4. no index is data-dependent (measured: none is).

### 3.5 Generation in three passes

A level's artifact is made in three passes, each tape ordered once
.

1. **Forward: the source tape.** `CompiledShape::derive_unfitted` records
   the walk at `Trace<Truth>` and keeps the recording: it returns a
   `Derived`, the shape and a `Suspended` source (`pads::shape`), the
   tape as recorded (`Trace::recorded_tape`: the table uncompacted, which
   the canonicaliser reads only the roots' cone of), the handle it was
   recorded on and the walk's run in it. The tape is
   not compacted. A derive handed a `Prior` (the shape before and its
   source tape as recorded) whose source tape equals its own, field by
   field, takes that shape's source bytes, compile, `level.system` and
   hash, and orders nothing; otherwise it orders its tape once
   (`Canonical::of`) for its bytes and its compile.
2. **Backward: the compile writes `level.system`.** The reverse pass
   (§4.3) leaves the product terms keyed by their two forms and the
   linear terms by their entry; its memos (each node's form, each public
   node's program operation) are vectors by node, and a form's walk reuses
   one work list. Once `p` is laid out (§2.3) the writer
   (`system::compile::write`) renames each term's forms into one arena and
   its coefficient into another, puts the terms in the gate order of
   §4.4 (one stable sort of each term list), and writes `[U;A;B]`'s rows
   once, in their final columns (`u`'s pads and block cells by a table of
   the layout, a form's hidden entries merged), straight into the file's
   `Csr` body (`morps_cart::Builder::csr_normal`; `Builder::csr` is the
   normalisation of arbitrary rows in front of it). The file is validated
   and read once (`system_of`) into the `Stack` and its content hash, and
   dropped: a stack holds no copy of its file, so a setup keeps none, and
   the key's files write it again from the stack (`system_artifact`).
   `Compiled` holds no terms, only their census counts, and a reusing
   derive shares its stack.
3. **Forward: the compiled tape, continued.** `pads::record` takes the
   `Suspended` source the shape was derived with: `Trace::into_sent` makes every
   `Truth(t)` node `Msg(t)` in place, in the node table and its hash-cons
   key, and drops the source's declarations (outputs, deferred matrices);
   the IOP is ended as the re-walk ends it (its checks dropped, the walk's
   outputs declared, its element count checked); then the compiled
   verifier after its IOP (`λ`, the `p` program, the system, the batch,
   the opening, §3.2 items 4–11) records on top — the code the native
   verifier runs after its IOP walk — over a stream of zeros, on the
   source recording's own transcript. The tape is not compacted
   (`Trace::take_recorded`): the emitter orders its cone once
   (`Artifact::assemble`). `into_sent` refuses, as
   `trace::ReadAsBoth`, a table that holds `Msg(t)` for an element it
   renames. A child's schedule (`honest::schedule`) is its tape's
   transcript atoms alone, with its query sets and matrix table: an
   events-only tape names no other node, so the ordering of that table
   is the ordering of a copy of the whole one.

**Why the continuation is the re-walk.** The two recordings of the IOP
differ only in `Reading` (`Truth` against `Sent`), which changes the atom
`Source::message` pushes and nothing else; `Traced` arithmetic does not
read values (`Arith::is_zero` is false, only a `Const` origin folds); and
no IOP read is a `padded_message` (only the system's rounds are), so no
element is read as both `Msg(t)` and `Truth(t)` and the renaming is
injective. So after the IOP the two tables are equal node for node, and
what follows records the same. No protocol code changes: the walk, the
system and the opening are the functions they are, at the types they
are.

**The reference.** The re-walk (`morps_snark::trace`, the compiled
verifier at `Trace` over a proof or a zero stream; `fixtures` and
`testing` only) is the differential's reference and nothing else. A
debug build holds every record to it (`case::rewalked`, called by
`setup::record_shape`): the continued tape, compacted, equals the
re-walk's over a zero stream as a `Tape`, numbering included, and
encodes to its bytes. The named tests: `pads::tests::the_continued_tape_is_the_rewalks_{padded,clear}`
(the world level, over zeros, an honest proof and every proof with one
stream element moved), and `app.rs`'s
`every_keygen_record_is_its_rewalk` (keygen afresh at `K = 1, 2` with no
application, the counter at `K = 1` and the merge at `K = 2`, every
candidate and the stand-in; run under debug assertions).

---

## 4. The compile step

`morps_snark::system::compile::compile(source: Canonical) -> Result<Compiled, CompileError>`.
Run once per shape at build time, like the CART files. Every element the
IOP sends past the cap is padded (the textbook reading, the only one):
a source tape writes each one's true value as `Truth(t)`, the entry of
`u` on its `x` and `m` columns, the admissible form $$ x_t + m_t $$
(§4.1). The compile takes the source
tape in canonical form, `morps_core::artifact::Canonical`, which only the
encoder's canonicaliser makes (`Canonical::of`, the flattening pushed into
a new tape in memory; `encode_tape` writes it), so it sees the canonical
node table (§4.8). Its output: the `p` program (`Program`, a hash-consed
`trace::Dag` over the run's public atoms), `p`'s layout, the layout of
`u` (`ULayout`), the system checks, the hidden outputs, each check's
`λ_i` as a program operation, and `[U;A;B]` (`Compiled::stack`), its
terms — a coefficient over `p` and two forms over entries of `u` —
written on `u`'s columns as the CART file `level.system` (§3.5 pass 2).

### 4.1 Classification

Every reachable node gets a hidden degree in `{0, 1, 2}`: a padded
element's true value `Truth(t)`, one entry of `u` on its `x` and `m`
columns, and `Z(k)` are 1; constants, inputs, challenges, leaf outputs and
unpadded reads are 0; a padded element's `Msg(t)` is refused where it
reaches a form, and a `Truth(t)` of an unpadded element anywhere; `+` takes the maximum, `·` the
sum, `Sq` the double, and a `Frob` of a hidden value is past every bound.
The cap is the leading run of kind-6 reads of the schedule; a kind-6
read after it (an opening's) is refused, so every challenge is the IOP's.
A system check that reads the cap is refused.

A node is **admissible** when it is a fixed-coefficient linear form over
entries of `u` (§1): a hidden atom, a public node, a sum of admissible
nodes, or an admissible node times a constant. Its **form** is that
linear form; a public node's form is itself unless it is a constant, a
sum, or a constant multiple, which expand.

### 4.2 The gate form

The system is

$$ \sum_{j \in \{0,1\}^{n_g}} (U p)_j\,(A u)_j\,(B u)_j \;=\; \sum_{i=1}^{n} \lambda_i\, R_i(x + m, z) , \qquad \lambda_i \;=\; \mathrm{eq}\big(\lambda,\ \mathrm{bits}(i)\big), \quad \ell = \lceil \log_2 (n + 1) \rceil , $$

an identity in `(x, m, z)` for the public atoms of the run, with `U`, `A`,
`B` fixed: `U` is supported on `u`'s `p` columns, `A` and `B` on all of
`u`. There are two kinds of term:

- a **product term**: coefficient `(U p)_j`, operands two admissible
  forms;
- a **linear term**: coefficient `(U p)_j`, operand `A` an entry of `u`
  (a hidden atom or a primitive), `B = e_{p_0}`, the constant.

**Decided: linear terms are gates with a constant side**, not a second
matrix pair. A form `Σ_j [(Up)_j (Au)_j (Bu)_j + (Vp)_j (Cu)_j]` packs a
linear term into a product term's row; it would save one gate bit at `S`
(`n_g` 11 instead of 12) and give `S₂` about 1,790 more spare gates
(measured by the prototype), for two more landing elements, a third free
cell and a five-block stack. One term kind is simpler, and both shapes
fit 12 bits (§12.6); the
packed form is the fallback if a fixed point crosses `2^{12}` (§14,
U20).

**Decided: `U` stays; it is the coefficient slot, not an optional
layer.** A gate needs three factors to keep the cut's saving: a public
× admissible term `λ_i·(r_k)·(m_k)` multiplies two public values the
parent must never multiply, so the coefficient and one public operand
must be separate slots. The question is only where the coefficient's
linear algebra (a sum of primitives: 494 of 3,924 coefficients at `S₂`,
490 of 3,214 at `S`; the rest are one primitive at a constant) lives.
Measured on the census (`zkpads_proto uv`):

| | F1 (decided): `(Up)(Au)(Bu)`, `p` the primitives | F2a: no `U`; one `p` entry per gate (`P̃` closed form), `A`, `B` over all of `u` | F2b: `U` a selection; the 494 sums as extra `p` entries | F3: `(L₁u)(L₂u)(L₃u)`, no distinguished slot |
| --- | --- | --- | --- | --- |
| `n_g` at `S₂` | 12 | 12 | 12 | 12 |
| public block, `n_y` | 2,780 + `x`: 14 | 4,096 coefficients + ≈ 2,650 primitives + `x`: **15** (+2 elements, +1 challenge) | ≈ 3,150 + `x`: 14 | as F1 |
| child matrices, nonzeros at `S₂` | `[U;A;B]` ≈ 18.1k | `[A;B]` ≈ 13.5k | `[S;A;B]` ≈ 17.4k | `[L₁;L₂;L₃]` ≈ 18.1k |
| what the parent reads for `p̃` | primitives it already holds: one aligned block of its own rows and its tiles (§11.1) | each coefficient a **sum** of primitives it holds: +3,924 virtual linear rows (`A` the sum, `B` the one) and ≈ 4.6k more nonzeros in its `V`: `U`'s layer moved into the parent | +494 virtual linear rows | as F1 |
| parent gates, `Aux` | §12.5 | same gates, same `Aux`, more rows | same gates, same `Aux`, a few more rows | as F1 |
| native verifier | free additions either way | free | free | free |
| degree bound | structural: `U` reads only `p` | the compile must keep `A`, `B` at one hidden factor each | structural | the compile must bound hidden factors per gate |

`U` buys more than a shorter `p`: it keeps every coefficient sum inside
the child's own matrix, whose one claim is accumulated anyway with `A`
and `B`, so a parent never forms a sum of the child's primitives and
reads only values it already holds. Without it (F2a) the same linear
layer reappears as rows of the parent's own views, and `n_y` grows by
one; with it as a selection (F2b) nothing is gained. F3 is F1 without
the restriction that the coefficient slot reads only `p`, which is what
makes "at most two hidden factors a gate" a property of the matrices
rather than of the compile. No form makes the child's artifact depend on
a parent's layout: the row order of §11.1 is the parent's own
allocation.

**Public values inside the matrices (the "dependent" form), and `W`,
`T`.** A system whose matrices carry the public values as entries,
`(A_p u)_j (B_p u)_j`, is the same object before one factoring. Such a
matrix is linear in the values it carries,

$$ A_p \;=\; \sum_k p_k\, A_k , $$

each `A_k` a fixed 0/1 matrix: a fixed three-index tensor contracted with
`p`. A verifier needs the matrix's evaluation at a random row and column,
and only a fixed object can be owed to the accumulator by content hash;
`A_p` changes with every proof. Checking its evaluation therefore means
separating it again into the fixed tensor (owed) and an evaluation of
`p` (supplied), which is a sumcheck over the index `k`, and the result
is this section's form, a fixed matrix acting on a vector `p`. Master's
`W·T` has the same structure: `T` is the vector of public coefficients a
parent computes and `W` the fixed matrix that places them, so `W·T` is
`U·p`. What this design changes is where the contraction is proved: in
the child's own system, not in the parent as a claim on the child's
opening. The comparison (reasoned, not measured):

| | explicit `p` (decided) | public values as matrix entries |
| --- | --- | --- |
| phase one | degree 3, `n_g` rounds | degree 2, `n_g` rounds (about `n_g` fewer elements) |
| reducing the matrix evaluation | `n_y` rounds over the columns | about `n_y + n_g` rounds, over the columns and the index of `p` together |
| sent and drawn at `S₂` | 68 elements, 28 challenges | about 30 more elements and 12 more challenges |
| owed object | the stacked `[U;A;B]` | a three-index tensor of about the same nonzeros |
| two public factors in one gate | yes | yes |
| a parent's work | compute `p`, supply `p̃` | the same |
| hidden factors a gate | at most two, by `U`'s support | a public entry may sit on both sides: the compile must bound it |

### 4.3 The reverse pass and the `p` program

One reverse pass from the IOP's checks, **seeded with `λ_i` at check
`i`** (the λ weights are the `2^ℓ` entries of the eq table at `λ`'s `ℓ`
coordinates, primitives;
seeding is where `λ` is cheapest, since every adjoint then carries all
checks at once). An adjoint `α` is always a fixed linear combination of
primitives, held symbolically. At a node with adjoint `α`, in reverse
topological order:

| node | action |
| --- | --- |
| admissible (public or of degree 1) | a **linear term** for each entry of its form, coefficient `α` times the entry's constant |
| hidden `a·b`, both operands admissible (or one public non-constant, one admissible) | a **product term** with operands the two forms, coefficient `α` |
| hidden `a²`, `a` admissible | a product term `(a, a)` |
| `a + b`, not admissible | `α` to both |
| `P·h`, `P` public non-constant, `h` not admissible | `α·P` to `h`: **one multiplication**, whose output is a new primitive |
| `c·h`, `c` constant | `c·α` to `h` (a constant in `U`) |
| `l·h`, `l` admissible, `h` not | `l` distributed over `h`'s terms: each `P·l′` inside `h` becomes a product term `(l, l′)` with coefficient `α·P` |
| `h·h′`, neither admissible | each admissible part of `h` (with its public factors) distributed over `h′`: product terms `(l, l′)` with coefficient `α·P·P′` |

Terms with equal operand pairs merge: their `U` rows add. Nothing of
degree above 2 is reached (§3.4). The program hash-conses its operations
(an `α·P` built twice is one product), and an adjoint of one term `c·q`
multiplies `q` and keeps `c` in `U`; a square of a non-admissible node,
and a product of two hidden values one of which reaches a hidden
product, are refused (measured: none occurs).

The **`p` program** is the compiled tape's nodes for every primitive:
the public cone the primitives need (shared with the source tape, not
copied), the eq table of the `λ_i`, and the pass's multiplications.
Additions never make a primitive: they are rows of `U`. A square is
`F₂`-linear but not `F`-linear, so it cannot be a row of `U`: each square
the system names is its own primitive (24 at `S` and at `S₂`). The
program is written in a canonical order — nodes visited in descending
canonical rank ([`verifier-artifact-format.md`](verifier-artifact-format.md)
§4), each adjoint the sum of its contributions in ascending rank of the
contributing parent — so the compiled tape is a function of the source
tape's dataflow alone, and the encoder's canonical node table makes it a
function of the bytes. In the code the visiting order is the canonical
tape's node order (everything a node depends on before it, a leaf output
after its call's arguments; roots as the encoding visits them), which
the compile's graph reads as its own ids, and each adjoint is a map from operations to coefficients, so the
sum does not depend on the order of its contributions. `λ` is the program
node `Challenge(n)`, `n` the source tape's challenges: the compiled tape
squeezes it next (§3.2, item 4).

The pass stops at admissible operands, which is the audit's reduction
R1 stated as the gate form: a fold check `L + Σ_k m_k·(r_k + z_k)` gives
product terms with operands `m_k` and `r_k + z_k` and coefficient `λ_i`,
where expanding into monomials needs `λ_i·r_k` per round.

### 4.4 The gates, `[U;A;B]` and the census

Gate order: product terms then linear terms, each sorted by their
operand forms (entries by kind — the constant, primitives by `p` index,
`v` by element, `z` by cell — then coefficient, in `F128`'s order, its
`to_u128`), then the two
free gates, then padding to `2^{n_g}`. The rows:

| term | `U` row | `A` row | `B` row |
| --- | --- | --- | --- |
| product | its coefficient over `p` | the first form over `u` (`v_t` as `e_{x_t} + e_{m_t}`) | the second form |
| linear | its coefficient over `p` | the entry | `e_{p_0}` |
| free `j_A` | empty | `e_{d_A}` | empty |
| free `j_B` | empty | empty | `e_{d_B}` |
| padding | empty | empty | empty |

`[U;A;B]` stacks the three with a two-bit selector as the top row bits
(the fourth block empty), so its extension at `(s, r_x)` is
`Σ_{k<3} eq(s, k)·M̃_k(r_x, ·)`. It is the CART matrix `level.system`,
`2^{n_g + 2} × 2^{n_y}`, declared at its own cube (`Placed::Own`), named
by its content hash ([`cart-format.md`](cart-format.md) §8), referenced
by the `level.matrix_mle` call of §3.2 through the artifact's matrix
table. Entries are field constants (mostly 1: `U`'s are the constants of
the pass, `A`'s and `B`'s the forms' coefficients). The compile's writer
places the terms in these rows directly, in this gate order (§3.5 pass
2), with no term list or stack built between.

**Census** (pinned). The fixed points' is §12.6's table
(`morps-snark/tests/fixed_point.rs`, `s_census_is_pinned`,
`s2_census_is_pinned`). The chain's
(`ν = 3`): 2 system checks, 592 and 943 terms, 1,537 gates (`n_g` 11,
511 spare), `|p|` 1,232 (`morps-snark/tests/system_compile.rs`).

### 4.5 The cost of `p`, and what lowers it

The separate audit of `p`'s multiplications (worktree `MORPS-zk-paudit`,
2026-11-06) and this design's prototype give, in parent gates:

| step | `S₂` | `S` | status |
| --- | --- | --- | --- |
| one coefficient per hidden monomial, `λ` not folded (the study's figure) | 10,785 | 9,094 | measured, but omits `λ` |
| the same with `λ` folded in (the design as first specified) | **11,706** | **9,612** | measured: `λ_i·r_k` in every fold-stream check, +921 / +518 |
| the cut at admissible operands (R1), audit's count | 9,492 | 7,940 | measured |
| this gate form: the parent's whole system for a child (public cone, coefficient formation, clear check, leaf glue), counted by the real extraction on a synthetic compiled tape (§12.5) | **8,572** | **7,135** | measured |
| + the system's own verifier and `M` (§12.2) | ≈ 8,940 | ≈ 7,500 | estimated |

Measured reductions that are independent of this design (verifier
arithmetic; they add to the above):

- **R2, monomial CSE**: 128 / 129 exactly duplicated products (145 / 154
  up to Frobenius), 98 of them in the χ layers, built in different
  association orders: −145 / −154.
- **R3, the opening terminal's per-power waste**: hoisting the column
  tail factor `(1 + ξ_l)` out of the 128 `C_i` (−127; built,
  `morps_pcs::ligero::mu`'s rank-one cells) and seeding `L` into the
  slot-weight eq table so that `e_i` disappears (−126, a seed of
  the eq table formula; not built). Both scale with `w`.

With R2 and R3 the parent is about 8.5k gates at `S₂` and 7.1k at `S`
(estimate).

**Optional, later: R4**, deferring the split's selector weights (the
`c15` check's 43 terms, fixed accessor maps at shared points) to the
accumulator: about −1.1k at `S₂` and −0.75k at `S` (estimated), for four
owed claims and about 4 KB. A statement change, not part of this design.

**What does not help** (measured or argued by the audit): wider CSE or
a prefix-trie rebuild of the monomials (6,482 against the tape's 4,848);
merging the forward and reverse passes (they share 11 / 7 products);
structured round challenges; avoiding `r³` in degree-3 rounds; batching
the 24 map-accumulation points; Frobenius tricks on the opening's orbit
(the twist only moves between arguments); a zerocheck over the check
index instead of `λ` (≈ 1.2k and a degree-4 phase one).

**Layered evaluation.** A GKR the child appends to prove `p̃` at a point
from its challenges is sound (its input is the challenge vector, its
messages are the child's and bound by the child's transcript, its
wiring is fixed and deferrable: it meets §11.1's contract). Per-construct
delegation does not break even: `p`'s products have degree at most 26,
far under a product tree's break-even near 128 factors; the best case
(the map accumulation's 24 eq evaluations) saves about 140 gates for
about 80 elements; the opening orbit's input layer costs what it saves.
A whole-program layered variant is being costed separately; it plugs in
at the leaf `level.coeff_mle` (§11.1) and changes nothing else here.

### 4.6 The layout record

The compile emits `ULayout` (`morps_snark::system`): `l_p`, `l_x`, `n_g`,
`n_y`, the IOP pad count and its cover's dyadic runs (§2.3), the block's run, the free
cells, and the system pads' count (`ULayout::system_pads`); `Compiled`
holds it beside the primitive layout (`Compiled::p`, each entry's
operation and kind) and the block's cell count. `l_p`, `l_x` and `n_g`
are the least that hold `p`, the padded elements and the terms with the
free pair; the block's run is the cells the tape names, aligned. The
artifact does not record it: the compiled tape's arithmetic states where
the verifier's tensors and field cells read, and the contraction's nodes
where `K₁`, `K₂`'s pads are committed (§9.1). The prover's placement and the
tape's recording both read it, from one `CompiledShape`.

### 4.7 Outputs and deferred claims with hidden values

- A **deferred claim's value** that is hidden (a running claim, affine in
  messages) is not a variable: the protocol that takes the claim (a fold,
  the next layer) consumes it in checks of the same tape, and those
  checks are terms like any other. The χ interior's claim on `keccak.m`
  with its bracket as the column table is the same: the accumulation's
  closing relation multiplies the bracket by the fold's leaf output, a
  product term whose coefficient carries a leaf output.
- An **outgoing accumulator claim** has a public point and a leaf output
  as its value (rule 3), as today: nothing hidden crosses.
- The one **hidden output** is the lincheck's evaluation, of hidden
  degree 1: the level's batch takes it as the evaluation claim (§5.6).
  The compile refuses an output of hidden degree 2 and lists those of
  degree 1 (`Compiled::hidden_outputs`; a fragment's, such as the
  chain's witness claim, are its caller's); that a level has exactly the
  one the batch consumes is the level mode's check (`CompiledShape`).

### 4.8 Determinism and the two implementations

The compiled tape, `[U;A;B]` and `ULayout` are functions of the source
tape's canonical form. Rust owns the compile. The Python mirror does not
compile: it runs the compiled tape. The compile's correctness as an
algorithm is machine-checked outside this repository (§13.4). A build test recompiles every shape from a fresh trace
and compares the artifact bytes. `level.system`'s content hash is pinned
on the chain and the fragment level, beside the census; the tests compile a tape, its decoded artifact, a tape
traced on another statement's proof, and seeded cost-neutral rewrites of it
(`morps_core::testing::neutral_rewrite`: recording order, operand order and
sharing) to one `Compiled`, and check that the rewrites' encoding, and the
padded extraction of their canonical form, are the tape's. The type keeps a recorded tape out: a
`Tape` passed to the compile does not compile. The canonical form
is built in memory and is what decoding its encoding gives back; one
canonicaliser makes it and one writer writes it. A tape is
canonicalised once: the fold of its linear arithmetic into linear nodes
and its header's totals are made in that traversal, and a holder of the
canonical form writes its bytes without making it again
(`Canonical::bytes`), so a source tape's compile and its key bytes
share one canonicalisation. It is
straight-line: its node ids put everything a node depends on before it, a
leaf output after its call's arguments, the transcript atoms first (the
node order is the schedule) and the relations next
([`verifier-artifact-format.md`](verifier-artifact-format.md) §4),
so the compile, the interpreter and the padded extraction each read it in
one pass in id order.

---

## 5. The system protocol

Written once, against `Source` and `Prover<S>`, in `morps_snark::system`;
it runs after the IOP's last message (the fold's) and before the
opening. The prover holds `u`, `p` and the gate rows; the verifier holds
`p` (the `p` program's output) and reads everything else.

### 5.1 Phase one

The claim is `0`. For `k = 0 … n_g − 1`, binding the gate index from the
top bit down (`mle::fold_top`), the prover sends the round polynomial of
the degree-3 integrand `(Up)~·(Au)~·(Bu)~` compressed as
`GateRound [c₀, c₂, c₃]`, each coefficient padded by its own `h`; the
verifier recovers `c₁ = σ + c₂ + c₃` from the running claim (the sum
rule) and squeezes `r_{x,k}`. The honest coefficients depend on `u`
(hence on `m`, `z`, `d`) and not on `h`.

### 5.2 The landing and the free cells

The prover sends `SystemLanding [q, a, b]` **unpadded**:

$$ q = (Up)^\sim(r_x), \qquad a = (Au)^\sim(r_x) = \mathrm{eq}(r_x, j_A)\, d_A + (\dots), \qquad b = (Bu)^\sim(r_x) = \mathrm{eq}(r_x, j_B)\, d_B + (\dots) . $$

Gate `j_A` reads `d_A` in `A` and nothing in `B`, gate `j_B` the
reverse, so both products are zero whatever the cells hold and the sum
does not move, while `a` carries `d_A` and not `d_B`, `b` the reverse.
`q` is a function of public data; it is sent so that phase two reduces
it to the same point as `a` and `b` (§5.4). Phase one's terminal is
`σ₁ = q·a·b`, all public.

### 5.3 `g` and phase two

Squeeze the selector point `s = g = (g₀, g₁)`, two coordinates. The claim is

$$ \mathrm{eq}(s, 0)\, q + \mathrm{eq}(s, 1)\, a + \mathrm{eq}(s, 2)\, b \;=\; \sum_{y \in \{0,1\}^{n_y}} M_g(y)\, u(y), \qquad M_g(y) \;=\; \widetilde{[U;A;B]}\big((s, r_x), y\big) . $$

`n_y` rounds of the degree-2 integrand, `RoundPair [c₀, c₂]` each padded
by its own `h′`, `c₁` recovered, binding the top bit first as phase one
does; challenges `r_y` (LSB-first; the top coordinate, bound first,
is `r_top`). As a point the stacked matrix's row index is the gate
index in its low `n_g` bits and the block in its top two, so `g₀`
pairs with the block's low bit: `eq(s, 1) = g₀(1 + g₁)` weights `a`,
`eq(s, 2) = (1 + g₀)g₁` weights `b`, one product `g₀g₁` between them.

### 5.4 Phase two's terminal

The verifier needs `M_g(r_y)·ũ(r_y)`:

- `[U;A;B]~((s, r_x), r_y)` is the output of the `level.matrix_mle` call
  on `level.system`, inputs `r_x ‖ g₀ ‖ g₁ ‖ r_y` (rows LSB-first, then
  columns) — a deferred evaluation, accumulated (§12.4), never sent or
  absorbed (rule 3);
- `ũ_pub(r′)`, `r′ = r_y` without `r_top`: the outputs of
  `level.coeff_mle` (`p̃` at `r′_{<12}`) and `level.sent_mle` (`x̃` at
  `r′_{<12}`), combined by §2.3's selector;
- `ũ_hid(r′)` is hidden. The prover sends `y_hid = ũ_hid(r′) + h_y`,
  padded (`Scalar`, kind 0); its truth, `y_hid` plus its pad, enters the
  terminal, and the hidden half's evaluation goes to the opening as a
  tensor claim (§5.6).

### 5.5 The two round chains

Both phases are linear in their pads: for sum-recovery rounds the
running claim is `σ' = r·σ + c₀ + c₂(r + r²) + c₃(r + r³)` on the true
coefficients, so the verifier's chain on the sent ones differs from the
true chain by `Σ_t Λ_t·h_t`, `Λ_t` the transfer coefficients (1,
`r + r²`, `r + r³` at introduction, times every later round's `r`). In the compiled tape the system's verifier
reads each coefficient as `(clear, truth) = (Msg(t), Truth(t))` and runs
the chain on the truths, so its two terminal checks are linear in the
pads. Their slots number the system's elements in transcript order with the landing
among them: the landing's three claim slots and carry no pad, so the
system takes `3n_g + 3 + 2n_y + 1` slots for its `3n_g + 2n_y + 1` pads.

$$ K_1:\quad \sum_{t \in \text{phase one}} \Lambda^{(1)}_t\, h_t \;=\; \sigma_1(x^{(1)}) + q\,a\,b , $$

$$ K_2:\quad \sum_{t \in \text{phase two}} \Lambda^{(2)}_t\, h'_t \;+\; M_g(r_y)\, r_{\mathrm{top}}\, h_y \;=\; \sigma_2(x^{(2)}) + M_g(r_y)\big[(1 + r_{\mathrm{top}})\,\tilde u_{\mathrm{pub}}(r') + r_{\mathrm{top}}\, y_{\mathrm{hid}}\big] , $$

`σ₁(x⁽¹⁾)`, `σ₂(x⁽²⁾)` the verifier's chains on the sent coefficients.
Every coefficient is public; every slot is a system pad. The system's
own verifier is never a gate of the system: `h` is not in `u`, which is
what stops the regress.

**The checks become relations** (`morps_core::relate::relate`). The
recording takes the two checks off the tape and states them as its
relations
([`verifier-artifact-format.md`](verifier-artifact-format.md) §5). A
relation's constant node is the check with every pad replaced by zero
and the sums folded. Its coefficient nodes come from one reverse pass
from the check over the cone that carries a pad: an adjoint at each
node, multiplied by the public operand at each product, summed at each
sum. A product of two pad-bearing values, or a square of one, is
refused. At the clear mode the pass writes no coefficient, so a relation
is its constant node (§8).

### 5.6 What reaches the opening

The level's batch, in order (index `k + 1` of the opening's eq-tensor
batch, [`recursion.md`](recursion.md) §2.5):

| # | constraint | cells | value |
| --- | --- | --- | --- |
| 0 | the evaluation claim | the rank-1 eq tensor on the witness bits at the lincheck's point, plus the evaluation's pad `m_e` at coefficient 1 | `x_e`, the evaluation as sent |
| 1 | the block claim(s), one per SC consumer (a parent level) | a field tensor over the block at `s_e`, plus `φ`'s pad at 1 | `φ` as sent |
| 2 | `K₁` | the phase-one pads at `Λ⁽¹⁾` | `σ₁(x⁽¹⁾) + q a b` |
| 3 | `K₂` | the phase-two pads at `Λ⁽²⁾` and `h_y` at `M_g r_top` | its right-hand side above |
| 4 | the hidden half | per run of `u_hid`: `eq(r′_{hi}, prefix)` times a field tensor over the run at `r′_{lo}`; plus `h_y` at 1 | `y_hid` |
| — | the opening's three mask constraints | as today | 0 |

Every new constraint reads whole cells (field cells, row cells, field
tensors): the batch stays rank 1 across the cell/bit cut, with five
application constraints. A field tensor over an aligned run is the
`zk::FieldTensor` the block claim already uses, closed form at the
verifier (species S7 of `μ̃(ξ)`), so the hidden half costs a few hundred
multiplications.

### 5.7 Degree, sent, drawn

The system's checks are of degree 1 in pads; its landing multiplies
clear values; phase two's terminal multiplies public values by the
truth of one padded element. Sent: `3n_g + 3 + 2n_y + 1` = 68 elements
at `S₂` and `S` (`n_g = 12`, `n_y = 14`), 65 of them padded. Drawn:
`1 + n_g + 1 + n_y` = 28 challenges.

### 5.8 Message kinds

| kind | tag | arity | read |
| --- | --- | --- | --- |
| phase one's round | `GateRound`, `0x0B` (shared with S14) | 3 | kind 0 |
| the landing `[q, a, b]` | **`SystemLanding`, `0x38`** (new, from the reserved block) | 3 | kind 6 |
| phase two's round | `RoundPair`, `0x0C` (shared) | 2 | kind 0 |
| `y_hid` | `Scalar`, `0x0D` (shared) | 1 | kind 0 |

`0x37` and `0x39..=0x3F` are free (reserved in the PCS's block,
[`hash-function.md`](hash-function.md) §5).

---

## 6. Transcript and Fiat–Shamir

**Order.** Label and public item; the cap; the IOP's messages and
challenges, every element padded; `λ`; phase one; `[q, a, b]`; `g`; phase
two; `y_hid`; the system's leaf calls; the opening (`λ_pcs` first). No
`ρ` in either mode.

**What is absorbed.** Only messages, tag-framed, as sent. `p` is never
absorbed (it is derived, rule 2); `q` is a claimed value checked exactly
by phase two and the verifier's `p̃(r′)`, not a deferred evaluation; the
`[U;A;B]`, `x̃`, `p̃` evaluations are leaf outputs (rule 3); a child's
points stay committed cells of its parent (rule 6).

| rule ([`transcript.md`](transcript.md) §2) | under this design |
| --- | --- |
| 1 nothing from a child public | unchanged |
| 2 no statement-derived absorb | holds: `p` is computed, never absorbed (§13.5 is why absorbing it is tempting and unnecessary) |
| 3 deferred evaluations neither sent nor absorbed | holds |
| 4 one prover, one verifier; the clear mode squeezes no `ρ` | becomes "one prover, one verifier, one schedule in both modes": there is no `ρ` |
| 5 the opening reads no statement | unchanged |
| 6 child points secret | holds: the child's `(g, r_x, r_y)` are point cells of the parent |

**`λ`: independent coordinates**. With `n = 52` system checks at
`S₂`, `λ` is `ℓ = 6` coordinates, three squeezes: the batch error is
`6·L/|F|`, 120.9 bits at `L = 23`. `ℓ` grows by one when the check count
passes 63. The prover learns `ℓ` from its shape
(`LevelShape::p_challenges`, the challenges `p` reads), the verifier from
its tape.

---

## 7. The prover and the verifier

### 7.1 The prover: one sink

`Sinks` has `outgoing` and `clear_outgoing` alone. Two sinks:
`Plain` (sends `v`) and `Padding` (sends `v + m_t`, drawing `m_t` from
one cursor over the pads in transcript order, `Slot::Msg(t)` numbering
shared with the verifier; the pads are a `sym::PadCursor`). The cap and the landing go through
`clear_outgoing` (they claim slots and draw no pad). The protocols'
provers are textbook and do not see the sink.

The system's prover (`system::prove`) is the one place that reads the
level's committed vector beyond the witness: it builds `u` from the run
(`x` from the log, `p` from the `p` program on the run's public atoms; `m`, `z`, `d` from the commitment's data), the gate rows from
`[U;A;B]`, and runs §5. Its landing gives the hidden half's point, and
`y_hid` is the log's last element.

**The prover's public values** — `p`, `x`, `K₁`, `K₂` as the batch's
rows, and the deferred outputs its file carries — come from one of two
sources, each a type (`pads::OwnPublic`):

- **Its own run** (`pads::OwnRun`), for a prover that holds its compiled
  tape (a setup, [`setup-phase.md`](setup-phase.md) §3.2): the tape run by
  the interpreter in stages (`interp::Staged`) over the prover's log and
  the challenges it drew (`channel::Prover::drawn`), nothing absorbed or
  squeezed. The compiled tape numbers its transcript atoms first, in
  schedule order (`verifier-artifact-format.md` §4), so a run in one pass
  in id order would read the system's elements before any operation, so
  a stage evaluates the cone of its roots, refused if the cone reads an
  atom not yet known. After `λ` the roots are `level.coeff_mle`'s vector
  arguments, `p`; after the system the relations and the deferred calls.
  The calls are answered from the level's own files, as a parent answers
  them; no call of the opening is made. The chain's proofs, made this way,
  are held byte for byte to the same proofs made through the walk
  (`fixed_point.rs`, `s2_a_cached_proof_is_the_proof_recomputed`).
- **Its own walk** (`pads::Walked`, tests and fixtures): the IOP walked over the prover's own
  stream in the domain the native verifier starts with (§7.2), on a copy
  of its transcript, then the system's verifier over what it sent: the
  verifier's code, which re-hashes the stream. For a prover with no
  compiled tape (the test levels, the trivial PCS's, a level recorded
  from its own proof).

### 7.2 The verifier: the compiled tape

The level's verifier is the interpreter on the compiled tape: the
deciding schedule, `run_proof` for the rows, the level part for the
batch, the opening. The protocol code runs at `Trace` (to make the
source tape) and at `Native` (as the textbook reference on standalone
fragments and in tests), never at a masking domain.

- `Source::message` returns, at `Trace<Sent>`, the atom `Msg(t)`; at
  `Trace<Truth>`, the source tape's `Truth(t)`; at `Native`, the
  value read.
- `Source::emit(p)` records a check (`Trace`) or decides it (`Native`).
- Outputs are declared (`Trace::output`) or returned (`Native`).
- `Source::padded_message` (the one zk-aware read, used only by the
  system's verifier) returns `(clear, truth)`: `(Msg(t), Truth(t))`
  at `Trace`, `(y, y)` at `Native` on an unpadded proof.
**As built.** `morps_snark::verify`
runs the compiled verifier natively, in one walk over the proof:
`pads::trace::compiled_walk` (`morps-snark`; the function `morps_snark::trace` records as
the compiled tape) in the domain `sym::Padded<sym::Seen, M::Scale>`. An
element read is its value. A committed cell is `Seen::Hidden`, which only
the IOP's checks read, and those checks are dropped. A system read's truth
carries its pad. The leaves are evaluated by the walk on their inputs,
and the domain records the run's atoms. After the IOP come `λ`, the `p`
program on those atoms, the system's verifier (its rows are `K₁`, `K₂`),
the batch and the opening's row half, then the query half. The walk must
make the tape's counts of reads, squeezes and calls. Its atoms are the
compiled tape's run's, which a parent's padded extraction is filled from
(`morps_snark::read`). The outgoing accumulator is read off the walk's outputs
through the shape (`CompiledShape::accumulator_at`). The prover's `p` comes
from the IOP's walk over its own stream (§7.1). A decider interprets
the compiled tape instead, reading every matrix from its CART file. The
compiled tape is recorded by continuing the source tape's recording
(`pads::record`, §3.5); `compiled_walk` at `Trace` (`morps_snark::trace`)
is only the differential's reference.

### 7.3 The textbook reference

The differential `the_compiled_verdict_is_the_textbook_one_padded` and
`_clear` (`morps_snark::pads::tests`) re-derives the prover's pads
from its pinned seed, decides the source tape's checks — the textbook
verifier's — at `v = x + m` on the real committed cells, and compares
that verdict with the compiled tape's, honest and with each IOP element
moved (§16).

---

## 8. The clear mode

The clear mode **runs the system with zero pads**: `m = h = d = 0`,
`Pcs<Plain>`, magic `MORPSC20`. `Clear` places the witness and the block
only (no pad, free or system cell), runs the IOP and the system through
the same `Padding` sink over zero pads, and states the same five
constraints with every pad term absent: at `PadScale::Zero` the reverse
pass (§5.5) writes no coefficient, so a relation has `n_terms = 0` and
`K₁`, `K₂` carry no cell (the opening reads their constant nodes, and
contracts nothing), and
the hidden claim is the block's tensor (the only committed part of
`u_hid`) against `y_hid`. Its compiled tape has the padded mode's
schedule through the system (pinned by `every_sent_element_has_its_own_pad`);
the two tapes differ in the magic and in the opening's row half and batch
constants, which follow the PCS mode and the placement, so they are not
byte for byte one tape. One layout, one schedule, rule 4 without
exception, and a clear child as cheap for its parent as a padded one.

Not chosen: skipping the system in the clear mode (68 elements shorter,
but its parent arithmetizes the textbook verifier, about 13k gates on
the masked mode's tapes, measured).

---

## 9. Formats

### 9.1 The artifact: `MORPSA20`, `MORPSC20`

| item | what it is |
| --- | --- |
| magics | `MORPSA20` (padded level, `Pcs<Hiding>`, and every tape-only artifact), `MORPSC20` (clear level, `Pcs<Plain>`); every other magic is refused |
| event kind 0 | a padded read; its node is the element as read under every magic |
| event kinds 5, 7 | retired: refused under every magic |
| node kinds 10, 11, 12 | retired: the relations section replaces the row atoms, `Truth(t)` the pad atom |
| node kinds 8, 14 | `Z(k)` and `Truth(t)`, legal only on a tape with no relations, a source tape; a level names neither |
| checks | the clear checks only |
| relations | `K₁`, `K₂` as a constant node and `(slot, coefficient node)` pairs (§5.5), read by the opening's terminal through the contraction, the tape's nodes |
| matrix table | holds `level.system`'s content hash (recorded by the `level.matrix_mle` call after `y_hid`) |
| level part | the arity, the application's shape and the commitment's geometry, which only a setup reads |
| leaf registry | `level.sent_mle`, `level.coeff_mle` appended; the opening's contraction of the relations a formula, the tape's nodes |

The bytes are [`verifier-artifact-format.md`](verifier-artifact-format.md),
and the doc wins for the format.

### 9.2 Other files

- **CART**: `level.system`, a sparse matrix of field constants, written at the lowest
  minor it uses; `sc.w` retires with `W`.
- **Proof file** `MORPSP01`: unchanged; the system's elements are stream
  elements, the framing follows the artifact.
- **Tag registry**: `0x38 SystemLanding` added; `0x37` and `0x39..=0x3F` free.
- **Key cache**: a directory of the artifact and its CART files, named
  by arity and label (`recursion::cache`, [`recursion.md`](recursion.md)
  §9.2); no record of its own.

---

## 10. Provenance (`Fixed<V>`) of every new value

Items of [`transcript.md`](transcript.md) §4.1: (1) read, (2) squeezed,
(3) derived, (4) committed under a read cap, (5) public.

| value | item | how |
| --- | --- | --- |
| `λ`, `r_x`, `g`, `r_y` | 2 | squeezes |
| `p` | 3 | the `p` program over (2), leaf outputs and (5) |
| phase one's and two's coefficients, `y_hid` | 1 | padded reads; their truths are (1) plus (4) |
| `q`, `a`, `b` | 1 | unpadded reads |
| `Truth(t)` | 1, 4 | an element plus its pad, never read as a value |
| `[U;A;B]~`, `x̃`, `p̃` | 3 | leaf outputs |
| the gate list, `ULayout`, `level.system`'s hash | 5 | shape constants, through the key |

`Source::padded_message` mints its truth from (1) and (4) only.

---

## 11. The two hooks

### 11.1 `p̃` at a point

The design depends on `p` only through **one value**, `p̃(r′_{<12})`,
the output of the leaf `level.coeff_mle`, and through the `p` program
that defines `p` (§4.3). The contract any implementation must meet:

1. the value is the multilinear extension, at the point, of the unique
   vector the `p` program computes from the run's public atoms;
2. whatever establishes it is bound to the child's transcript: a value
   computed from it, or checked by verifier arithmetic over it. A vector
   committed by a parent after the child's challenges and constrained only
   through the child's challenges does **not** qualify (§13.5).

**What `p` is, exactly.** The primitives the system *names*: those a row
of `U` reads, or an operand form of `A` or `B` reads (2,612 at `S₂`,
§12.6; among them 24 squares). The other public products of the `p`
program are intermediates no row names; they are computed, by the
verifier and by a parent, but they are not entries of `p`, and nothing
reads them through `p̃`.

**Why the parent's side costs no cell.** Every primitive is something a
parent already holds: `p_0` is its constant; the challenges are the
child's `SC.Challenges` elements, in transcript order; the inputs are
public cells; the leaf outputs are block cells; the products are rows of
the parent's own Hadamard system for the child's `p` program (cells
where the sum-cell rule makes them cells, virtual rows otherwise); the 24
squares are conjugates of challenges. All the linear algebra from
primitives to coefficients is in the child's fixed `U`, which no parent
pays for.

**As built: `p` stays virtual.** The parent reads `p̃` and `x̃` alike as
parent scalars proved by stripped riders over rows blocks on S14's
rounds (§12.2 item 3): no cell, no copy, no owed claim, no new squeeze.
No `W·T`/`Tz`-like contraction stays alive: no matrix maps rows to `p`
(the block is the identity on an aligned range), nothing is folded for
it, and `CH-11`'s part bit and `W·T` claim do not come back.

**Not chosen: an aligned run of cells.** The named products committed as
one aligned run of `Aux` cells in program order and claimed through one
more fixed selection view of `V`: +840 / +927 cells at `S` / `S₂` over
the rows reading (measured), plus a claim row on `V`'s bit form.

| side | default | where |
| --- | --- | --- |
| a native verifier | run the `p` program, evaluate `p̃` (an eq table over `2^{12}`) | `level.coeff_mle`'s native evaluation, supplied mid-run like `pcs.row_mle` |
| a parent | the vector block's stripped rider over its own rows | §12.2 item 3 |

A layered evaluation of the `p` program run by the parent (§12.7) may
replace the parent's side, provided it keeps the contract. The only
coupling to the rest of this design is the leaf's id and point.

### 11.2 Query padding

Nothing in this design depends on the position of the query padding in
a row:

- every hidden run (pads, block, free cells, system pads) is placed by
  the PCS's allocator (`Regions::elements_aligned`) and read through the
  PCS's own constraint shapes (field cells, row cells, `FieldTensor`);
- the system reads the commitment only through those constraints; its
  matrices, `u`'s index space and the tape do not name a grid cell;
- a parent writes the child's contraction of its relations out from the
  child's tape, whose nodes the child's layout placed through the PCS's
  `committed_cell`, and it
  reads the child's `p` over its own rows and tiles (§11.1);
- the query padding is the opening's pool and no region of this design
  reads its offset.

A change of the padding offset moves cells, not anything this design
states.

Every hidden object of this design is a field-valued element cell on
the `L`-rows: the pads `m`, the system pads, the free cells, the
block. A run longer than one `L`-row (1,024 cells at `S₂`) is split at
the row's capacity (§14, U7).

---

## 12. Recursion

### 12.1 What crosses from a child

| what | in the parent |
| --- | --- |
| transcript, leaves, paths | tiles of the parent's Keccak table, the system's 68 elements among them |
| deferred outputs | `Z` cells and owed claims, among them one a child on `level.system` at `(s, r_x, r_y)` |
| `U = ũ(ξ)` | a block cell, by the `ũ` stream |
| `M = P̃(y, α, ξ)` | **computed** by the parent: the child's tape's nodes over its `y`, `α‖ξ` and the system rows' coefficients (§12.2 item 4) |
| `x̃(r′)`, `p̃(r′)` | two parent scalars (block cells) at the child's point, each proved by a stripped rider over its rows block (§12.2) |
| hidden values of the child | none: the child's commitment is seen only through its accepted opening |

### 12.2 The parent's system for a child, object by object

The SC consumer still arithmetizes the child's verifier — now its
compiled tape — as a Hadamard system with a zerocheck, ties, riders and
the short sumcheck over `V` and `R` ([`recursion.md`](recursion.md) §3),
with these objects:

1. **The `p` program** (the child's public arithmetic): the public cone
   of the primitives, the `λ` table and the reverse pass's products, plus
   the opening's terminal (a clear check, arithmetized as any other) and
   the leaf glue.
2. **The system's checks**: about four products a round for 26 rounds,
   the transfer coefficients `Λ⁽¹⁾`, `Λ⁽²⁾` (about 65 products), `q·a·b`,
   the selector weights `eq(s, ·)`: about 120 gates.
3. **`x̃(r′)` and `p̃(r′)`, as built: vector blocks and stripped
   riders.** In the padded meaning
   (`morps_snark::wiring::padded::views`) the output of each
   `level.sent_mle` and `level.coeff_mle` call is a parent scalar, a `P`
   cell of the committed block (`sc::Scalar::Vector`), and its vector —
   the entries the call reads: `x`'s `SC.Messages` elements, `p`'s
   primitives — is one aligned block of the parent's rows
   (`Plan::vblocks`, after the virtual rows, largest first; entry `e`
   at row `base + e`). An entry's row holds its product part `A·B` (a
   primitive that is one product: that product's operands) and its linear
   part `C` (a message, a challenge, a constant, a leaf output; an entry
   that sums several products is made an operand root, so its
   combination is one cell, read in `C`). The scalar is the block's rows
   at the call's point, $$ \sum_e \mathrm{eq}(r', e)\,(A_e B_e + C_e) $$,
   which the parent's witness takes from the child's run, which makes the
   vector MLE call (`Plan::gathered`), and a **stripped
   rider** proves: on every Hadamard round of S14 (the shared rounds and
   the child bits) it sends `(c₁, c₂)` of `g(X) = Σ_j w_low(j)·v(X, j)`,
   `v = A·B + C`, with `c₀ = σ + β(c₁ + c₂)` recovered
   (`hadamard::Prover::stripped_many`, `stripped_step`); its zeroizers `β` are
   the child bits (indicators), the point's coordinates (block cells) on
   the block's bits and `base`'s bits above it. Its last claim is `A·B +
   C` at S14's landing, which the landing already holds: no eq prefix, no
   new squeeze, no owed claim, no matrix. Two elements a round a vector
   (`2·(ν + lg K)` each), every update a degree-2 term of the parent's
   system. Measured on the padded base child (2026-11-06): the SC
   consumer sends 161 elements and its check costs 356 multiplications.
4. **`M` direct, as built**: the child's contraction of `K₁`, `K₂`'s
   terms on their committed cells,
   $$ \sum_k \mathrm{eq}(y, \mathrm{batch}_k)\,\mathrm{eq}(\alpha, x_k)\,\Lambda_k\,\mathrm{eq}(\xi, j_k) $$,
   factored by row and by column over sparse tries
   (`morps_artifact::leaf::PHat`), is the child's tape's nodes, which
   `padded::views` writes out as gates of the parent like any other; its
   cell point `α‖ξ` (`Plan::cell`) is read off the tape, the query
   set's fold point and `pcs.row_mle`'s point. `M` is not a block cell.
5. **The opening's row half**, decided.
6. **Formulas and leaf glue**: the eq tables, the orbit derivation and the
   selector's expanded evaluations are the child's tape's nodes,
   normalised where they were recorded by the extraction's own product
   normaliser (`morps_core::forms::Prods`,
   `verifier-artifact-format.md` §4.1), so the parent's gates for them are
   the gates the extraction makes of any node; `core.linear_map` is scaled
   term by term.
7. **The owed claim on `level.system`**: point `(g, r_x, r_y)` as block
   cells (28 a child at `n_g = 12`, `n_y = 14`), value a `Z` cell. The riders of item 3 read their
   points off the same point cells (`Plan::points`, by source).

S14 for a padded child (the SC consumer's direct opening, as built) has
no part round, no `CH-11` weight (`η_h` goes), no `ω` and no `g`. Every
Hadamard round is a `GateRound`. Its landing sends `A`, `B`, `C`,
`P = A·B` and four shares — `A`'s, `B`'s, `C`'s (a vector block's rows
read the other blocks in `C`) and the ties' view `ω_M` — eight elements
at every arity (`morps_sumcheck::hadamard::landing_relations_direct`):

$$ P + A\,B = 0 , \qquad \sigma + \mathrm{eq}(\tau_c, r_c)\,(\mathrm{prefix} + \omega_M)\,(P + C) = 0 , $$

and each vector rider lands on `σ_v + (P + C)`. Every relation is of
hidden degree at most 2 (`P·ω_M`, `A·B`): `tests/fixed_point.rs`'s
`the_hidden_degree_bounds_hold_on_s_and_s2`, and `tests/sc_consumer.rs`.

### 12.4 The accumulator, the decider, CART

- `claims` holds five matrices: unpack, round map, `V`, `R` and
  `level.system`; the SC consumer's three are `[V bits, level.system,
  R bits]` (`consumer::ScTriple`), its middle matrix
  `consumer::ScMatrices::middle`. At both fixed points: five claims, four
  owed (the Keccak contractions; §12.6).
- **Routes.** The level's own phase-two terminal is a clear claim on its
  own `level.system`; a child's owed claim on the same matrix (at the
  fixed point the child's compiled system is the level's) joins it as a
  committed stream on the statement's schedule (`Route::Fold`). For a
  child under another artifact the child's matrix is a different matrix
  with its own route, like any `Placed::Own` matrix. A child's owed claim on its
  `level.system` joins the middle matrix's fold (`Fold(0)`); keygen's
  relabelling (`finder`) carries it onto the level's own
  (role 10 onto the middle's role 4).
- **Size** (pinned, §12.6). `level.system` is `2^{14} × 2^{14}`
  (`n_g = 12`, `n_y = 14`: three blocks of `2^{12}` rows under a two-bit
  selector), a 28-round fold, with 18,189 nonzeros at `S₂` (`U` 4,564,
  `A` 6,652, `B` 6,973) and 14,655 at `S` (3,793, 5,314, 5,548).
- **Decider.** Reads `level.system` (one sparse MLE, the file
  `morps_snark::system::system_file` writes, one a padded level) instead
  of `sc.w`; its claim is evaluated at its own cube (the test oracle
  `decide_claims` checks the prover's). Every level of
  both chains is decided from its files, each moved claim refused
  (`tests/fixed_point.rs`, `the_decider_decides_the_chain`,
  `s2_decider_decides_the_chain`).
- `owed` stays the contractions (two since).

### 12.5 The parent's `Aux`

A parent's own `Aux` and gates for a child are §12.6's pins. `Aux` stays
low because no cell depends on a child's message or cell: the parent
evaluates neither the child's relations at its messages, nor their
message-dependent coefficients, nor the running claims. What it adds —
the reverse pass's chain products, each an operand of the next — are
cells of the public cone or virtual rows, and `p̃` is read over rows
blocks (§11.1), never through a copy.

**Method.** The design's estimate was measured before a level of a
shape existed, with a synthetic compiled tape built from its source tape
(the same events, leaf calls and public outputs; as checks only the
clear checks; the named primitives' products read as rows or forced into
cells) by a measurement instrument not kept in the code, and the
parent's extraction counting the gates and `Aux` the child would cost.

### 12.6 The fixed points

Pinned in `tests/fixed_point.rs` (`s_census_is_pinned`,
`s2_census_is_pinned`; `S₂`'s is its chain's proof at depth 3):

| | `S` | `S₂` |
| --- | --- | --- |
| `n_g`, `n_y` | 12, 14 | 12, 14 |
| compiled gates (of 4,096), spare | 2,967, 1,129 | 3,558, 538 |
| terms (products, linear) | 1,508, 1,457 | 1,947, 1,609 |
| `p_len` | 2,277 | 2,543 |
| IOP pads (their cover's cells, runs), system pads | 2,003 (2,048, 1), 65 | 2,473 (2,560, 2), 65 |
| committed block, used / aligned | 212 / 256 | 476 / 512 |
| grid elements, used | 18,944, 18,818 | 69,632, 68,738 |
| `level.system` nonzeros `U` / `A` / `B` | 3,539 / 5,072 / 5,274 | 4,149 / 6,167 / 6,421 |
| stream, proof bytes | 48,624, 73,912 | 64,464, 93,224 |
| accumulator (claims, owed) | 5, 2 | 5, 2 |
| own `Aux` | 5,474 | 6,114 |

Each level of both chains verifies and is decided from its files, each
moved claim refused (§12.4); a tamper
of each committed cell a parent reads of a child, and a sweep of
flipped stream bits, are refused at both arities (`a_proof_refuses_tampers`,
`…_at_arity_two`).

**Finding and verifying them.** Keygen finds them from shapes
alone ([`setup-phase.md`](setup-phase.md), `finder::keygen`): the
compile is a function of the tape, so a level's `level.system` and `p`
program are functions of its child's shape, and the finder
(`finder::shape`, with the system's counts, `recursion.md` §9.1) finds
the artifact that is its own child's; nothing is proved. A chain
starts at `ProverSetup::first` over fillers, `S`'s own prover over an
arbitrary witness; the cache holds `S` and its CART files (its
`level.system` among them), and `cache::found` validates
an entry by building a setup, which records `S` byte for byte. The
analytic prediction is pinned beside the proven shape
(`the_analytic_s_is_the_proven_s`, `s2_…`, over
`ChainProof::recorded`).

**Ragged or padded runs — OPEN, not decided** (the owner's). The pad runs, the system run and the
committed block are each placed as aligned power-of-two runs (padded);
a ragged placement would split a run into its power-of-two pieces and
pay one tensor a piece in the hidden claim and the block claim. Measured
on the `S` and `S₂` configuration layouts of 2026-11-06 (their blocks
held 201 and 465 cells then; the pins above are the current layouts):

| | `S` | `S₂` |
| --- | --- | --- |
| grid elements, witness block | 35,840, 32,768 | 69,632, 65,536 |
| used, padded | 35,352 (488 spare) | 68,962 (670 spare) |
| block: used in its run, ragged pieces | 201 in 256, 4 | 465 in 512, 5 |
| system run: used in its run, pieces | 65 in 128, 2 | 65 in 128, 2 |
| cells ragged saves (block + system) | 118 (55 + 63) | 110 (47 + 63) |
| extra tensors (hidden claim, block claim) | +3, +3 | +4, +4 |

An extra tensor costs about `ν + ν_c` (15) products and its coefficient,
about 20–25 parent gates; the unused cells of the grid are committed zeros
either way, so the saving matters only where it crosses a grid boundary,
which it does at neither fixed point. **Recommendation: padded** (what is
built), since ragged saves no committed row at `S` or `S₂` and costs
about 120–200 parent gates; revisit if a shape lands within ~120 cells
over a boundary.

### 12.7 Optional later stage: parent-run layered evaluation of `p`

**Not decided** (the owner has not chosen it); everything below is
**modelled** by the layered-evaluation study (`MORPS-zk-paudit`,
`p-layered.md`, `py/layered_model.py`), not built. It changes no
protocol, and slots in behind `level.coeff_mle` and the parent's side of
§11.1.

**The idea.** Instead of computing the child's non-opening `p` program
as gates, the parent proves `p̃_child(r′) = q` inside its own IOP by a
layered sumcheck argument over that program: each layer may read any
earlier layer (strict layer-to-layer GKR would need about 115k
pass-through slots at `S₂`); the depth (53 at `S₂`, 51 at `S`) is cut into
segments of `T` layers run in parallel as one circuit of depth `T`, and
every value crossing a segment boundary is committed by the parent as a
**hint** cell; the layers' wiring is one stacked fixed matrix, compiled
from the tape like `[U;A;B]` (generic layer code, no protocol code), with
one owed claim a level. The opening terminal stays committed-and-gated:
its Frobenius-orbit inputs cannot be layered without bit
decomposition.

| | measured or modelled | `S₂` | `S` |
| --- | --- | --- | --- |
| non-opening `p` program | measured | 6,271 multiplications, depth 53 | 5,013, depth 51 |
| this design's census of the same | measured (§4.4) | 6,224 | 4,931 |
| hints | measured (segment cut) | 832 (`T = 10`), 1,191 (`T = 8`) | 696 (`T = 10`), 822 (`T = 8`) |
| layered verifier work, messages | modelled | 1,688, 740 (`T = 10`) | 1,312, 612 (`T = 8`) |
| fixed point `X* = X_base + L(X*)` | modelled | converges in about one step, `X*` ≈ 7.9k | ≈ 6.3k |
| parent gates for a child | modelled | ≈ 3.8k + ≈ 0.8k own-system rows | ≈ 3.5k + ≈ 0.65k |
| own `Aux` | modelled | ≈ 4.1k (this design 6,723, §12.6) | ≈ 4.1k (5,819) |
| proof | modelled | +≈ 12 KB a level | +≈ 10 KB |

**Boundaries it presses** (from the study):

- `S`'s transcript class has 84 spare blocks a child: `T ≤ 8` (77 blocks)
  fits, `T = 10` (92) crosses and would add an instance bit to the Keccak
  chain;
- `S₂`'s pad cells: about 355 free by the study's count; `T = 10`'s ≈ 760 padded messages cross 4,096
  (≈ +4 `P`-rows, +2 KB, +128 opening gates); `T = 3` fits (≈ 315
  messages, `Aux` ≈ 5.8k);
- `S`'s gate rows: the study expects 12 → 13 bits; this design's census
  leaves 882 spare at `S` (§12.6), so that is to be re-checked.

**Disagreements with this design's census, flagged:** the study's direct
baseline `Aux` (≈ 6.9k / 6.2k, modelled) is above this design's pinned
6,723 / 5,819, so its "−2.8k / −2.1k" is about −2.6k / −1.7k against the
pinned baseline; and its `n_g` figures use the audit's R1 cut (4,177 at
`S₂`), not the gate form (3,956, §12.6).

**What a prototype must confirm before it is chosen:** the segment
schedule and the hint count on the compiled tape (not the source tape);
the layered verifier's real gates and cells in the parent's extraction
(the model's per-layer formula); that the hints' two roles (a segment's
output, the next one's input) are bound by one combination after the
commitment; the stacked wiring matrix's size and fold cost; the
transcript and pad-cell boundaries at the chosen `T`; and the fixed
point, by the analytic finder.

**Not worth it, per the study:** child-run layering (worse on every
axis: messages become parent cells and `S`'s transcript class crosses at
any `T ≥ 3`), layering without hints (its verifier costs more than the
program), and per-construct delegation (§4.5).

---

## 13. Closure and security

### 13.1 Closure

- **(C1) Inventory**: §2.1. Every random or committed object is drawn
  before `pcs.commit` from labelled streams; counts are shape functions.
- **(C2) Challenge order**: the IOP's challenges are squeezed from padded
  messages as in the textbook protocol; `λ` after the IOP's last message;
  `r_x` round by round; `g` after `[q, a, b]`; `r_y`; the opening's
  `λ_pcs` after everything. No challenge is needed between the commitment
  and the first message: the pads are pure.
- **(C3) After the commitment** nothing is drawn and nothing is
  committed (one grid, one cap). No hidden value is multiplied by a
  hidden value outside a gate: the IOP's products are gates; the
  landing multiplies clear values; phase two's terminal multiplies public
  values by the truth of `y_hid`; the system's own checks are rows, not
  gates.
- **(C4) The base case** is the opening: five linear constraints with
  public coefficients, proved in zero knowledge whatever the vector holds
  ([`zk-lincheck.md`](zk-lincheck.md) §4.5); it reads no statement and
  needs nothing from the level but acceptance.

### 13.2 Zero knowledge

**Lemma Z (uniformity).** Fix the witness, the block and every
challenge. Over the uniform pads and free cells, the vector of every
element the level sends before the opening is uniform conditionally on
the challenges, outside the event that `eq(r_x, j_A) = 0` or
`eq(r_x, j_B) = 0`.

*Proof.* Order the elements as sent. Each padded element is its honest
value plus its own pad at coefficient 1, and no honest value depends on
its own pad or a later one: the IOP's honest values depend on no pad
(textbook protocols); phase one's depend on `u` (`m`, `z`, `d`) and not
on `h`; phase two's on `u` and not on `h′`; `y_hid`'s on `u` and not on
`h_y`. `q` is public. `a` is its honest remainder plus
`eq(r_x, j_A)·d_A`, and `d_A` enters nothing revealed before `a` except
through padded elements, whose pads are independent of it; `b` likewise
with `d_B`, which `a` does not contain. So each element's covering cell
is independent of the past and of its own honest value. ∎

*What the constraints reveal.* Each constraint's right-hand side is
computed from the view; `K₁` reveals `Λ⁽¹⁾·c⁽¹⁾ = q·a·b` (public) and
`K₂` reveals nothing about `ũ_hid(r′)`, which `h_y` covers.

**Theorem Z.** The simulator commits to anything, samples every padded
element, `a` and `b` uniformly, computes `q` from `p`, forwards the
challenges, and runs the opening's simulator on the batch. Its view is
at statistical distance at most

$$ \frac{2 n_g}{|F|} \;+\; \frac{2\nu^2 + 2}{|F|} $$

from the real one (24/2¹²⁸ plus the opening's term at `S₂`). Nothing in
it rests on a `ζ ≠ 0`: no element is sent as a masked evaluation.

**Budget.** One covering cell per revealed scalar (a pad per padded
element, a free cell per landing view), none for a public value: no
revealed scalar shares a covering cell and none goes uncovered.

### 13.3 Soundness

**Assumption C (compile faithfulness).** The compiled tape is
`compile(source)`, and for every `(x, m, z)` and public atoms,
`Σ_j (Up)_j (Au)_j (Bu)_j = Σ_i λ_i R_i(x + m, z)`.

**Theorem S.** Assume A1–A6 of
[`accumulation-soundness.md`](accumulation-soundness.md) §2.1 and
Assumption C. From an accepting level the opening's extractor yields
`(w, m, z, d, h)`; with `v := x + m` the extracted level satisfies every
check of the textbook IOP at `v`, and every deferred claim it hands on is
the textbook verifier's, except with probability

$$ \varepsilon \;\le\; \sum_{\text{IOP challenges}} \frac{c_t L}{|F|} \;+\; \frac{(2^{\ell} - 1) L}{|F|} \;+\; \frac{3 n_g L}{|F|} \;+\; \frac{3L}{|F|} \;+\; \frac{2 n_y L}{|F|} \;+\; \varepsilon_{\mathrm{PCS}} . $$

*Proof.*

1. **Pads cannot cheat.** `m`, `h` are fixed by the commitment before
   the first challenge, so each true value `x_t + m_t` is fixed when
   `x_t` is sent; a strategy on `x` is a strategy on `v` through a
   bijection fixed in advance, and the IOP's round-by-round soundness
   applies to `v` verbatim. Nothing is committed that a lemma must
   bound: no product, no `ρ`.
2. **`K₁`, `K₂` and the hidden-half claim hold exactly** on the
   extracted vector (A2): the round chains hold on the true coefficients,
   and `y_hid`'s truth is `ũ_hid(r′)`.
3. **Phase two** binds `(q, a, b)`, fixed before `g`: a wrong triple
   survives the weights `eq(g, ·)` (a nonzero multilinear in `(g₀, g₁)`)
   with `2/|F|`. No wrong triple is invisible as a constant: errors
   `(d_q, d_a, d_b)` give
   `d_q + (d_q+d_a)g₀ + (d_q+d_b)g₁ + (d_q+d_a+d_b)g₀g₁`, and the three
   higher coefficients vanish only if `d_a = d_b = d_q` and then
   `d_q = 0`, so it has degree at least 1; only three of the cube's four
   weights are used, which is why they do not sum to 1. Its target is
   zero, and `K₁`'s `q·a·b` is a separate check that does not enter it; the rounds add `2n_y/|F|`; its terminal
   reads `[U;A;B]~` as a leaf (checked exactly by the accumulation, rule 3), `p̃`
   and `x̃` computed exactly, and `ũ_hid` by step 2.
4. **Phase one** proves `Σ_j (Up)_j (Au)_j (Bu)_j = 0` for an integrand
   fixed before `r_x` (`u` is committed or sent before `λ`; `p` is a
   function of challenges up to `λ`), with `3n_g/|F|`.
5. **The batch.** The checks `R_i(v, z)` are fixed before `λ`; the batch
   `Σ_i eq(λ, i)·R_i` is multilinear in `λ`'s `ℓ` coordinates and nonzero
   when any `R_i` is (`{eq(·, i)}` is a basis), so a nonzero check
   survives with `ℓ/|F|`; by Assumption C the gate sum is that batch.
6. **The free cells** contribute zero to the sum whatever they hold, and
   `a`, `b` are bound to `u` by phase two: choosing them is choosing
   nothing.
7. **Deferred claims** are leaves at public points, as today; the new
   one is an evaluation of a fixed matrix named by content hash and joins
   the accumulation as a route.

Each post-commitment challenge pays the list factor `L`; the protocol is
proved interactive, then made non-interactive as a whole
([`accumulation-soundness.md`](accumulation-soundness.md) §2.4). ∎

**What replaces Lemma P, Lemma R and `Honest`.** Nothing: Lemma P bounded
wrong committed products (none exist); Lemma R bounded a masked site's
raised round (the sites are textbook); `Honest`/`HonestZ`
assumed the `ZCross` cells correct (none exist). The new statements are
Theorem S's steps (a sum-recovery sumcheck of degree 3 and one of degree
2, a three-term weight, the eq-tensor batch), Assumption C and Lemma Z.

**Error table at `S₂`, `L = 23`.**

| challenge | `c` | bits |
| --- | --- | --- |
| `λ`, 52 checks, `ℓ = 6` coordinates | 6 | 120.9 |
| (`λ` as two squeezes of 3 bits) | 7 each | 120.7 |
| phase one's rounds (12) | 3 | 121.9 |
| `g = (g₀, g₁)`, the selector point | 2 | 122.5 |
| phase two's rounds (14) | 2 | 122.5 |
| χ layers' ninth round, S14's last round | 3 | 121.9 |
| S6, S10 last rounds | 2 | 122.5 |
| S7's query-axis rounds | `d + 1` (`QueryDims::axis_degree`) | `123.5 − log₂ c` |
| `μ`, the chain's accumulation batch, `ℓ = 5` | 5 | 121.2 |
| the opening's row round | as today | 99.22, plus a 1-bit grind |

Outside the opening the system's challenges are not the weakest (the
fixed-bytes point is, [`accumulation-soundness.md`](accumulation-soundness.md)
§2.5); the level's bound is the opening's, unchanged.

### 13.4 What is proved where

| statement | paper | machine-checked, outside this repository |
| --- | --- | --- |
| Assumption C as a theorem: the reverse pass computes the expansion (chain rule for degree ≤ 2 over `F₂¹²⁸` with `Sq` the Frobenius), the rows of `U`, `A`, `B` realize the terms (§4.4) | this doc §4.2–§4.4 | for a port of the compile: Assumption C, the checks read in the tape's evaluation meaning, and Theorem S over the compiled tape, run against the chain's pins at `ν = 3`; the port's well-formedness refusal, which Rust lacks, refuses no tape of fewer than `2^64` padded elements |
| the system's soundness (Theorem S steps 2–6) | this doc §13.3 | the system as a program whose tape is Rust's byte for byte; its Fiat–Shamir soundness, `(Q_p·(S + 1) + S)·3/2^128` over an unpadded proof, `ũ_pub`'s layout a hypothesis |
| the padded meaning: `v = x + m` a bijection fixed before the first challenge | this doc §13.3 step 1 | the bijection, over the random oracle against an adaptive prover, the pads a function of the proof's own cap; the map on provers an involution, every query renamed by the cap-fixed shift of the history, every event's probability equal; the traced system at the committed pads decides as the native verifier on `v`, its two checks of degree 1 in the pads; the unpadded bound over a padded proof. The bijection is generic over the verifier; its only application is the system fragment, not a whole level. The opening's handling of the rows `K₁`, `K₂` is assumed through A2 and not modelled. The padded meaning is on the tape tree form; its join to the interpreter's evaluation of the relations section (the padded-row KAT) is not proved |
| the IOP's soundness at `v` | [`accumulation-soundness.md`](accumulation-soundness.md) | the textbook protocols' |
| Lemma Z, Theorem Z | this doc §13.2 | optional |
| the opening's zero knowledge | [`zk-lincheck.md`](zk-lincheck.md) §4 | as today |

### 13.5 What does not close: letting the child prove its own `p`

Re-derived: if the child's system also held the challenges and rows
proving each `p_j` from them, and a parent committed `p` and claimed
`p̃(r′)` on its own cells, the parent's prover would choose `p` after the
child's `λ`, `r_x`, `r_y` are fixed, and the child's system constrains it
only through one evaluation and rows weighted at a point that was public
when `p` was chosen: any `p′` with the right evaluation passes. A public
input of a sumcheck must be fixed before its challenges; a derived
vector is fixed only if someone recomputes it or verifies a proof bound
to its inputs. Hence §11.1's contract. Leaf outputs do not have the
problem: the parent's `Z` cell is pinned by the owed claim, which the
accumulation checks exactly.

---

## 14. Uncertainties and risks

In priority order; a resolved item keeps its number and says where it
was settled.

| # | uncertainty | why uncertain | how to resolve |
| --- | --- | --- | --- |
| U1 | **The parent's reading of `p̃`** — resolved: vector blocks read by stripped riders (§11.1, §12.2 item 3); the parent's `Aux` is §12.6's | measured, pinned | — |
| U2 | **The committed block at `S₂`** — resolved: 477 of 512 cells, no doubling (§12.6); each child's block is padded to its own power of two, so the stack fits | measured, pinned | — |
| U3 | **Compile faithfulness and determinism.** An expansion that drops or doubles a term is a soundness bug the old value domain could not have. Determinism across Rust and Python (runs it) needs a canonical pass order | new code at the soundness boundary | §16: the differential on every fixture (gate sum = `Σ λ_i R_i` at random pads, honest and tampered; verdict = textbook verdict); recompile-twice and permuted-node-table tests. The prover, the native verifier and the parent all read the same `p` program nodes of the compiled tape (interpreted, or extracted as gates), so they agree by construction once the tape is right |
| U4 | **The native verifier's cost** (§7.2): the compiled walk runs the `p` program and evaluates `x̃`, `p̃` (≈ 27k multiplications at `S₂`, estimate) | not measured at `S`, `S₂`, natively or in wasm | measure verify time at `S` and `S₂`, native and wasm |
| U5 | **The parent's S14 for a compiled child** — resolved: `x̃` and `p̃` are stripped riders over rows blocks on every S14 round (§12.2 item 3), so they fit by construction; the landing sends eight elements (`P` on the wire), every relation of hidden degree ≤ 2 (`tests/sc_consumer.rs`) | built and measured | — |
| U6 | **Degree 2 on the textbook tapes** — resolved: every check compiles at hidden degree ≤ 2 — 34 checks at `S`, 52 at `S₂`, 26 at the deployed level (`audit::hidden_degree_bounds`: messages ≤ 2, cells ≤ 1, mixed ≤ 2). The textbook S14 landing (`P` sent, `P + A·B = 0`) is degree 2; the compile refuses degree 3 with the check's site | measured | — |
| U7 | **Runs longer than an `L`-row** — resolved: the largest pad run (2,048 cells at `S₂`) exceeds one `L`-row (1,024 cells); `Regions::elements_aligned` places a run across whole rows, and the hidden claim's tensor over it splits at the row (`morps_core::cs::regions`), tested over rows of 32 committed cells (`morps_snark::pads` tests, `every_grid`) | — | — |
| U8 | **`y_hid` as a sent padded value.** It is a claimed evaluation like `φ`, not a hint; if the owner counts it as a hint, `K₂` carries the hidden runs' tensors itself (no element, a constraint with both row cells and tensors, as the study had) | owner reading of "no additional masked hints" | owner |
| U9 | **`λ`'s coordinates.** 120.9 bits holds while the system has ≤ 63 checks (52 at `S₂`) | check counts grow with features | a census pin on `ℓ` |
| U10 | **Hiding without `ζ`** — closed: no masked evaluation remains (no `ζ`, no masked table, no masked read); every element past the cap is padded by its own pad at coefficient one and the system covers every check | — | — |
| U11 | **The source/compiled meaning flip** of `Msg(t)` — **closed**: under the 13 series a kind-3 node is the element as read under every magic, a source tape writes a true value as its own atom `Truth(t)`, and a level names none ([`verifier-artifact-format.md`](verifier-artifact-format.md) §4, L6′) | — | — |
| U12 | **Python mirror** had no CART reader | scope | closed: `python/morpsa/cart.py` answers `level.system` and every matrix leaf from its CART file, and the Python decider agrees with Rust on the honest proofs and a sample of tampered ones, two random wire tampers per element class (`python/README.md`) |
| U13 | **Compile correctness**: a general theorem over the DAG semantics (reverse mode with sharing) | closed | machine-checked outside this repository, for a port of the compile (§13.4) |
| U14 | **Tamper harness** — resolved: the decider admits the padded level (`Admitted`, `ModeTag::Pads`), and the harness's wire sweep and dishonest prover reach the system's rounds, its landing and `y_hid` (`morps_snark::pads::tests`, `the_tamper_harness_sweeps`) | — | — |
| U15 | **Prover time and memory**: phase one over `2^{12}` gates, phase two over `2^{14}` columns, `p` by the interpreter: well under a millisecond and about 1 MiB; the deleted raised rounds and products save a little | estimate | measure (`mem_phases pads`) |
| U16 | **`[U;A;B]`'s accumulation cost** — resolved: a 28-round fold of `level.system`'s nonzeros (§12.4, §12.6); the accumulator stays five claims, four owed | measured, pinned | — |
| U17 | **Levels with committed children** (`ProofConfig::children > 0`) — resolved: their incoming claims' points and values are block cells, so their folds' round updates are `v·z` gates; the decider's small level with two committed children runs end to end in both modes (`morps_snark::pads::tests`) | — | — |
| U18 | **The opening's verifier outside the system** — resolved: its checks read the lincheck's evaluation as sent, `x_e`, which is right because the evaluation claim's value is `x_e` with `m_e` at coefficient 1; moving `x_e` alone is refused (`the_opening_decides_the_evaluation_on_x`) | — | — |
| U19 | **Eq-stripped rounds, riders, streams.** The recovered `q₀ = σ + τ·Σ q_j` is linear with a challenge coefficient and the terminal has no eq prefix; a rider's scalar enters its host's claim linearly; a committed stream's update `σ ← σ + (α + β)·f` with `β` a block cell is the `v·z` gate | the expansion handles them as ordinary coefficients; checked on the chain's eq-stripped instance rounds by the prototype, not yet on a level's proof | the compile's differential (§16) on the level fixtures |
| U20 | **`n_g` headroom at `S₂`**: 3,733 of 4,096 gates, **363 spare** (§12.6); one more feature can cross | pinned (`s2_census_is_pinned`) | if it crosses, the packed `U·A·B + V·C` form (§4.2) or one more phase-one round (+3 elements, +1 challenge, a few parent gates); no cliff |
| U21 | **The study's layered-evaluation stage** (§12.7) is modelled, not built | its gains rest on a cost model calibrated on the masked mode's tapes | a prototype on the compiled tape, as §12.7 lists, before the owner decides |

Also open, outside the table: a schedule digest in the native verifier,
which ties its shape to the artifact's tape by the counts of reads,
squeezes and calls alone; a test of a layout whose tape differs
in its schedule alone (L6); and a policy for splitting the IOP pads into
runs.

---

## 16. The compile step's tests

| test | fixture | what holds |
| --- | --- | --- |
| `morps_snark::system::compile::tests` | a hand-built tape of every shape the pass meets (sums, products by constants and by public values, a square, a distribution, a product of two non-admissible values, a hidden output) | the gate sum is the source batch at random points; a free cell moves nothing; the compile is the same twice and with every operand order swapped and the sharing undone; the refusals of §3.4 (degree 3, a hidden leaf input, an output of degree 2, a system check reading the cap, a kind-6 read past the cap) |
| `morps-iop` `system_compile` | the Keccak chain (`ν = 3`, `ℓ = 3`: 991 hidden elements) | plain proofs padded inside `u`: the gate sum zero on three statements, the hidden output the witness claim; every `(segment, kind)` of the wire and of the prover's messages moved (`Plan::Sample`): the gate sum nonzero exactly where the interpreter rejects, and equal to its batch. `level.system`'s CART file applied to `u` is the gate values; census, digest and content hash pinned (592 + 943 terms, 1,537 gates, `n_g` 11) |
| `morps_snark::pads::tests`: `the_compiled_verdict_is_the_textbook_one_*`, `the_parent_extraction_is_the_row_half_*` | the decider's small level, both modes | the compiled verdict is the textbook verdict at `v = x + m` on the real committed cells, honest and with each IOP element moved (§7.3); the padded extraction holds iff the row half accepts |
| `morps-snark` `fixed_point`: `s_proof_file_from_disk_is_decided_and_section_10_is_refused` | `S`'s proof at depth 3 | the decider's relations are the native verifier's rows, honest and at a sample of moved elements |
| `morps_sumcheck::fold::tests::a_stripped_clear_claim_is_one_scalar_a_round`; `morps-snark` `fixed_point`: `a_proof_refuses_tampers`, `…_at_arity_two` | a dense matrix; `S`'s and `S₂`'s proofs at depth 3 | a clear tensor claim strips to one scalar a round and lands on its terminal, every moved scalar refused; the query check's sent `C̃ap` and `L̃`, each moved and refused at both arities |

The honest verdict at `S`, `S₂` and the deployed level is not evaluated
at their committed cells (their prover seeds and blocks are deep in the
recursion's fixtures); there the identity at random cells, together with
the opening's acceptance of the honest rows, gives it. Not covered: the
standalone χ layer and lincheck fragments (both are parts of the chain
and the levels).
