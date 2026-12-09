# The transcript

**Status:** normative spec of what a level's Fiat–Shamir transcript
absorbs, how deferred evaluations stay off it, and the two handles every
protocol reaches it through. Code wins until this doc is fixed. The
sponge, the chain and its framing are [`hash-function.md`](hash-function.md) §3–§5,
and the proof's byte stream that the verifier reads is
[`proof-format.md`](proof-format.md) §5; neither is restated here.

## 1. Terms

| term | meaning |
| --- | --- |
| **transcript** | the Fiat–Shamir sponge prover and verifier run in lockstep (`morps_core::transcript::Transcript`), carried inside the two handles `morps_core::channel::Prover` and `Verifier` (§4) |
| **absorb**, **squeeze** | feed bytes or field elements in; read a challenge out |
| **message** | a value the prover sends, inside a phase, framed by its kind's tag (`channel::Tag`, §5); in a padded level an IOP message carries its own pad ([`zk-pads.md`](zk-pads.md) §4) |
| **level** | in wire strings only (`level.*`): one accumulation step, a proof; in code the proof (`morps_snark::Proof`), proved and verified by `morps-snark`'s root (`morps_snark::prove`, `morps_snark::verify`) |
| **child**, **parent** | a proof a level verifies, and that level ([`recursion.md`](recursion.md)) |
| **verifier key** | the hash of the verifier artifact's bytes (`morps_core::artifact::hash`); the artifact commits to every CART hash its level declares |
| **shape** | everything fixed before any proof exists: dimensions, counts, layouts, labels, CART hashes |
| **deferred evaluation** | a public matrix's MLE at a point, or a public vector contracted against a fixed-bytes weight, which the verifier does not compute itself: a leaf call that declares its matrix or vector (`level.matrix_mle`, `keccak.fixed_contract`) |
| **accumulator** | the claims a level hands its parent (`morps_core::claim::Accumulator`, [`recursion.md`](recursion.md) §6) |
| **tape** | a verifier's walk as the `Trace` domain records it: the event schedule and the graph |
| **absorb image** | where every byte a tape absorbs lands in the transcript's Keccak blocks (`morps_core::absorb::Image`); a parent proves a child's transcript against it |

## 2. The rules

**Rule 1. Nothing from a child proof is public at the parent.** A child's
cap, its claimed values and its messages are the parent's witness. The
parent reaches them only as tiles a consumer reads, or as cells of its
committed block. *A value the outer statement takes as public input is
one the outer prover chooses; only a committed or derived value is
bound.*

**Rule 2. No statement-derived value is absorbed.** The code that
constructs a transcript absorbs the verifier key; no reduction absorbs
shape. *Once the key is on the transcript every challenge depends on the
whole shape; a second absorb adds nothing and costs the parent rate
bytes it must hash.*

**Rule 3. Deferred evaluations are neither absorbed nor sent.** The
lincheck's matrix evaluations, every fold's terminal (the round map's
accumulation among them) and the fixed-bytes contractions are leaf
outputs. Each leaves the level as an accumulator claim, checked exactly,
one claim at a time, by the parent's accumulation and finally by the
decider. *A deferred evaluation is a function of public data; what must
hold is that it is checked exactly, never only inside a random
combination drawn before it was fixed.*

**Rule 4. One prover and one verifier; a mode changes only the pads.**
A level's mode is a type (`morps_artifact::mode::PadMode`), never a flag, and
both modes run the same prover and verifier code
([`zk-pads.md`](zk-pads.md) §6, §8). The padded mode (`mode::Pads`,
`MORPSA20`) sends each IOP element as `x = v + m` with `m` its own
committed pad, and opens over the hiding layout (`Pcs<Hiding>`). The
clear mode (`mode::Clear`, `MORPSC20`) runs the same schedule at
zero pads, and opens over the plain layout (`Pcs<Plain>`). Both send
the IOP's messages, `λ`, the system's rounds,
its landing and `y_hid` in one order, and a clear transcript has the
padded one's challenges at the same indices.

**Rule 5. The opening reads no statement.** The opening continues its
caller's transcript, and every value it proves, with the commitment, was
bound earlier on that transcript (`Pcs::open` / `Pcs::verify`); it binds
nothing of its own and draws `λ` first. The verifier's types carry this:
its claims are `Fixed`, and its cap is the `Fixed` only `cs::read_commitment`
makes ([`pcs-interface.md`](pcs-interface.md) §3).

**Rule 6. A child's points and values live in committed cells.** They
need no transcript item ([`recursion.md`](recursion.md) §3.2).

### 2.1 What is on a level's transcript

In this order:

1. **the label, then the public item**, one opening item the
   constructor absorbs (`Transcript::keyed`,
   [`hash-function.md`](hash-function.md) §4): the label from slot 0 of
   block 0, then the verifier key's 32 bytes, the network parameters'
   sixteen an element and the state's 32 (`channel::public_item`,
   `transcript::public_bytes`, [`network-parameters.md`](network-parameters.md)
   §2.2) from the slot after the label's last, in that one block when the
   label and the item fill at most its eight slots. A transcript keyed
   with a bare key carries 32 bytes; every proof is keyed with key and
   state ([`recursion.md`](recursion.md) §7), and every call site passes
   no parameter;
2. **the commitment's cap**, one `Cap` message (tag `0x33`) per entry, as
   the prover's first messages, on the opening's call: `Cap` is a wide
   kind, so its run continues the opening's call from the block after
   it ([`hash-function.md`](hash-function.md) §4). The cap is the commitment:
   there is no Merkle root and no hash of the cap, and each query's path
   is checked up to its cap entry (the query set,
   `morps_core::query::check`);
3. **messages and challenges**, each call after the opening chained on
   the digest before it by the accumulator
   ([`hash-function.md`](hash-function.md) §3, §4).

Nothing else is absorbed, and nothing is read in the clear: there is no
public-read event, so a tape's only inputs are the public item's
$$ 4 + n_\pi $$ elements (`channel::public_elems`): the key's
(`Verifier::key`, tape inputs 0 and 1), the parameters'
(`Verifier::params(n)`, $$ 2 \ldots 1 + n_\pi $$, the count the level's
own, `Lowered::n_params`) and the state's
(`Verifier::state`). A deciding run of the interpreter takes them from
its sponge (`interp::public_inputs`; zero where a key alone was absorbed,
as `Verifier::state` reads it) and refuses any other values; the decider
supplies them itself. Only the test support's atom resolution
(`interp::atoms`, under `testing`) takes inputs from its caller.

A parent reads a child's cap where the child's transcript absorbed it,
as the tile `PCS.Caps` over the cap's blocks after the opening
([`hash-layout.md`](hash-layout.md) §7).

## 3. Deferred evaluations

**At the level that takes one, its inputs are public:** a matrix named
by its CART hash and a point made of that level's own challenges. Every
deferred evaluation a level takes is at such a point; the children's
points enter only as zeroizers of committed streams and riders, inside
the verifier's own arithmetic, never as a matrix MLE's input
([`matrix-folding.md`](matrix-folding.md) §3, §13).

**At the parent, the same challenges are the child's transcript
outputs**, so they are the parent's witness, and the child's leaf output
is a claim at a committed point: one of the child's owed claims, held in
the parent's committed block and folded onto the parent's own points
([`recursion.md`](recursion.md) §4).

**One code path, several answerers.** Every deferred evaluation is one
leaf call in every mode and every domain; the call site does not branch.

| run | who answers the call |
| --- | --- |
| a native verifier | the `Native` domain evaluates the leaf from the matrix or vector the configuration holds (`ProofContext::deferred`) |
| a native verifier at deployed shapes | the decider, from the CART file the call names |
| recording a tape | the `Trace` domain records the call with its matrix reference; the output is a graph node |
| the recursion | the parent's prover commits the value as a `Z` cell of its committed block; the parent's arithmetized copy of the child's verifier reads that cell, and the parent owes the claim |

## 4. The handles

Every protocol function takes one of two handles; none names a bare
`Transcript` (§6).

**`Prover<S: Sinks>`** owns the transcript, the sink strategy and the
**byte log**: every message a phase sends is appended as it is absorbed,
its elements after the strategy's transform, sixteen bytes apiece, no tag
and no length (`Prover::log`, the proof's stream,
[`proof-format.md`](proof-format.md) §5.4). Raw binds are not logged.

**`Verifier<'r, D: Domain>`** owns the transcript, the domain and the
proof's reader (`morps_core::wire::ProofReader`), from which every phase
pulls its messages in schedule order. A phase checks its own shape when
it closes; the stream's end is checked once (`Verifier::finish`).

The domain is the mode: `Native` decides each relation on the spot,
`Trace` records a tape, and `Padded` (`sym::Padded<C, S>`, the padded
meaning, [`zk-pads.md`](zk-pads.md) §3.3) collects each relation as a row
affine in the pads. A padded level is verified by its compiled tape,
recorded at `Trace` ([`zk-pads.md`](zk-pads.md) §7.2). The sinks are the
prover's side of the same choice: `Plain` sends what the prover
computed, and `Padding` (the padded level's) adds each element's own pad
from one cursor (`sym::PadCursor`) and squeezes nothing; a message sent
in the clear claims its slots and draws no pad. A protocol is written
once against the handle and cannot tell which it has, and no protocol
code holds any zero knowledge: every protocol is its textbook form, and
the pads are the level's. How `Padded` scales its pads is a type,
`sym::PadScale`: a padded level runs at `Unit` (pads at coefficient one),
its clear twin at `Zero` (`PadMode::Scale`), where a row names no pad.

| | prover | verifier |
| --- | --- | --- |
| a fresh transcript | `Prover::new(label, sinks)` | `Verifier::new(label, dom, reader)` |
| keyed | `Prover::keyed(label, public, sinks)` | `Verifier::keyed(label, public, dom, reader)` |
| over an advanced sponge | `Prover::over(tr, sinks)` | `Verifier::over(tr, dom, reader)` |
| a walk that only shapes | — | `Verifier::over(Transcript::shaping(label), ..)`, over a transcript that does not hash |
| one phase | `run_phase(shape, var, body)` over a `ProverPhase` (a `Sink`) | `run_phase(shape, var, body)` over a `Phase` (a `Source`) |
| squeezes | `challenge`, `challenges` | the same, in the domain |
| the public item | `key`, `params`, `state` | `key`, `params`, `state` (tape inputs) |
| leaf calls | — | `leaf(f, inputs)` |
| shape and program constants (§4.1) | — | `constant(c)`, `constants()` |
| committed cells (§4.1) | — | `read_commitment(..)`, then `z_cell(&cap, k)` |
| change the mode for a bracket | `with_sinks` | — |
| hand the sponge back | `into_parts` | `into_parts`, `into_domain` |

A phase walks a `Shape`, a table of `(Tag, Count)` whose widths are the
tags' arities, with a `PhaseCursor`; a wrong kind is a protocol bug and panics, a short or
trailing phase is a proof error. A run of round challenges leaves a
phase as a `morps_core::mle::Bound`, a binding-order schedule, and
becomes a point only through a named conversion
([`design.md`](design.md) §3, "Bit order").

**Brackets.** The level driver re-modes for its padded run
(`with_sinks`), and the PCS opening sends at `Plain` and is
checked at `Native` whatever the caller's mode, because its messages
carry no pads: the opening's mask is in the committed grid
([`zk-lincheck.md`](zk-lincheck.md)). Neither is a mode flag inside a
protocol.

**No raw absorb.** A handle absorbs only what its constructor takes
(the label and the public item) and its messages. A tape has no other
absorb event, so a raw absorb on a handle would bind the native
transcript and be missing from the tape, the interpreter's replay and the
parent's absorb image. The engines (`fold`, `linrows`, `sumcheck`)
absorb nothing: what they batch is fixed by type. A recording of a
standalone protocol is keyed with a placeholder key, or continues a
sponge the caller advanced (`Verifier::over`).

### 4.1 Fixed values

A fragment that draws a batching or sumcheck challenge is sound only if
every claim it batches was **fixed** before that challenge. A value is
fixed when it is

1. read from the proof (an absorbed message),
2. a squeezed challenge,
3. computed from (1)–(2), leaf outputs included,
4. a committed cell under a read cap, or
5. public: the key and state the constructor absorbed, or a shape or
   program constant, which the key binds through the artifact hash.

**The rule is a type.** Every domain's value type is `sym::Fixed<V>` over
its coefficient ring (`Native::Val = Fixed<F128>`,
`Padded<C, S>::Val = Fixed<Affine<C>>`, `Trace::Val = Fixed<Traced>`,
`Counting::Val = Fixed<Counted>`). `Fixed` is `#[repr(transparent)]`, its
constructor is morps-core's, and it reads out freely (`get`, `into_inner`,
`Deref`). It is `Arith` and not `Ring`: arithmetic on fixed values stays
fixed, and no field element lifts into one. `Domain` and `Source` are
sealed: a domain's hooks compute in its coefficient ring, and only the
handle and its phase wrap what reaches a caller. So every value a phase body
can obtain is fixed, and a fragment's outputs are fixed because its inputs
are.

**The handle is the only way in:**

| source | API | item |
| --- | --- | --- |
| messages, challenges, leaf outputs | `message`, `challenge`, `leaf` | (1)–(3) |
| the public item | `key()`, `params(n)`, `state()` | (5) |
| committed cells | `read_commitment()` returns the cap fixed; `z_cell(&cap, k)` | (4): no cell without a read cap |
| shape and program constants | `constant(c)`, `constants()` | (5); every site is listed in `morps-core/tests/constant_sites.rs` |

Inside a level every value is fixed by (1)–(5), so the composed protocol
absorbs nothing beyond its messages, and no handle absorbs anything else.
A fragment run on its own (a standalone lincheck, fold or sumcheck) is a
test's: the test opens both handles over a transcript that bound the
statement before any challenge (`testing::bound`, `Prover::over`,
`Verifier::over`) and hands the verifier the values through
`assume_fixed`. An opening's tests bind the claimed values the same way
before the cap (`morps_pcs::testing::{opening_prover, opening_verifier}`)
and lift the batch (`zk::lift_batch`). The prover's values are not typed:
soundness is the verifier's, and the prover-sponge-equals-verifier-sponge
checks catch a missing prover absorb.

**Tests** that run a fragment on values they hand in from outside take
them through the test-only `sym::assume_fixed` (and `MapVal::assume_fixed`
over a structure; `interp::assume_fixed` for a tape's inputs), and read
results back out with `MapVal::read_out`.

**What the type does not see.** Values cross handles freely: a value fixed
on one handle can be handed to another (a mirror into the main run), which
no code does today; values crossing levels pass through raw `F128`
(`Accumulator`) and re-enter only as committed cells. Branding a value to
its handle is the open part ([`fixed-provenance.md`](fixed-provenance.md)).

## 5. Tags and messages

**`channel::Tag`** is the one registry of protocol message kinds: the
discriminant is the framing byte `Transcript::absorb_tagged` writes into
lane 16, and each kind has one arity. `registry!` generates `Tag::ALL`,
`arity`, `name`, `from_u8` and a compile-time check that every byte is a
protocol tag. The protocol ranges are `0x04..=0x0F` and `0x30..=0x3F`
(`Tag::is_protocol_tag`, the one predicate the framing, the artifact
loader and the Python mirror check); `0x10..=0x2F` hold the fresh-sponge
domains (`morps_hash::domain`), never in a live transcript, and the
chain's accumulator tag `TAG_CHAIN = 0x16` (`morps_hash`), which the
framing writes at byte 128 of every call's first block after the
opening and no `Tag` names; `0x01..=0x03` are the generic items. Every tag is below `0x80`, which the
slot tag map's entry for slot 7 relies on
([`hash-function.md`](hash-function.md) §4 rule 2). Tags are global: two protocols on one
transcript cannot share a byte. The human copy of the table is
[`hash-function.md`](hash-function.md) §5, held equal to the enum by
`morps-snark/tests/tag_registry.rs`.

**`message!`** declares one kind where its protocol lives: a named struct
of `F128` fields in wire order, its `Message` impl (`TAG`, `ARITY`,
`encode`, `decode`), `new` from one array and `elems` back, and a
compile-time check that the field count is the registry's arity.
`RoundPair` (`c₀, c₂`) and `ClaimedSum` are the shared kinds core
declares; each kind's byte, arity and senders are in the
[`hash-function.md`](hash-function.md) §5 table. `SystemLanding`
(`0x38`, arity 3) is the system protocol's landing `[q, a, b]`
([`zk-pads.md`](zk-pads.md) §5.2), declared by `morps_snark::system` and
sent in the clear; `SampleAnswers` (`0x37`, arity 4) carries a fold
round's out-of-domain answers, declared by `morps_core::cs` and sent in
the clear, the commitment's straight after the cap
([`beep-opening.md`](beep-opening.md) §3.2); the system's rounds and `y_hid` reuse `GateRound`,
`RoundPair` and `Scalar`, read padded (`Source::padded_message`, the one
zk-aware read). A witness-dependent incoming claim is a `ClaimedSum`
message, read once inside its protocol, never a public absorb.

**Three checks, one place.** A prover and a verifier cannot drift in what
they send: the **kind** is a `Message` type, checked at compile time (the
tag fixes the arity, so no length is sent and a block holds eight
elements however they are grouped; two roles that disagree on a kind
diverge in the sponge); the **order** is the `PhaseCursor` over the
phase's `Shape`, one integer compare; the **count** is the phase view's
`close`, one check at the end. `Sink::message` takes a value and
`Source::message` returns one, so there is no closure-based single-source
form: the two roles do different work between messages, and what they
share is pure functions (`morps_core::round`).

## 6. The bare transcript

The interpreter (`morps_core::interp`) and the decider replay a tape's
events with raw absorbs and squeezes and their own meaning, dispatching
on runtime tags a `Shape` cannot express. They are the verifier-as-data,
dual to the `Trace` domain that produces their input, and keep the bare
`Transcript` by design. They receive a sponge a handle primed and
released (`Verifier::into_parts`).

**The pin.** `morps-core/tests/no_bare_transcript.rs` requires every
`mut Transcript` in the `src` of the crates `morps-core/tests/common/mod.rs`
lists (`CRATES`), test modules included, to sit in one of five files:

| files | why |
| --- | --- |
| `morps-core/src/{channel, sym, trace}.rs` | the handles' own plumbing: the phase writer and reader, the `Domain`/`Sinks` hooks |
| `morps-core/src/interp.rs`, `morps-decider/src/run.rs` | the interpreter and the decider |

The test asserts every listed file exists and names a bare transcript. Adding or removing a file is
a design change.
