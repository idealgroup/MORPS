# Rules for prover and verifier code

These rules bind anyone who changes prover or verifier code, human or
agent. Mechanics: [`CONTRIBUTING.md`](CONTRIBUTING.md). Where things are:
[`docs/code-map.md`](docs/code-map.md). Designs: [`docs/`](docs/README.md).
If a task cannot be done without breaking a rule, stop and say why.

## 1. Two kinds of code

- **Protocol code:**
  - the Keccak chain and region, lookup-encode and steering (`morps-iop`);
  - the recursion consumers and the level statement (`morps-snark`);
  - the Hadamard and fold engines.
- **Generic layers:**
  - `morps_core::{channel, sym, trace, interp, audit}`;
  - `morps_snark::system` and the level modes;
  - `morps_pcs::{ligero, zk}`;
  - the decider.

"Protocol code may not" means a generic layer does it, once.

## 2. A protocol is written once

- **One prover** (generic over `Sinks`) and **one verifier** (generic over
  `Domain`) per protocol. Every mode is the same function at another type.
  No second copy for a mode, test, benchmark or recursion.
- **A parent's constraints are compiled from the child's tape,** never
  written by hand.
- **A mode is a type** (`Mode`, `PadMode`). Never branch on a mode value.
- **Round walks go through the shared walkers** (`sum_rounds` and its
  relatives) with a protocol label. An assertion moved into shared code
  keeps its label.

*Why:* two copies drift, and the drift is a soundness bug.

## 3. No zero knowledge in protocol code

- **Protocol code is a transparent IOP.** It sends, reads and draws
  challenges through its handle, and nothing else.
- **It never names pads, blinders, the system or its mode,** and it sends
  the same messages in every mode.
- **Zero knowledge lives in the generic layers:** the sink, the compile,
  the level mode and the opening ([`docs/zk-pads.md`](docs/zk-pads.md)).

## 4. Zero knowledge closes (every generic-layer change)

- **One witness commitment per proof.** Every random value is drawn before
  the first challenge: the pads, and an opening's masks and salts. After
  that the prover sends only functions of what is fixed and the challenges.
  An opening may send further Merkle roots under its own tag.
- **No product of two hidden values outside a checked relation.**
- **A mechanism is never applied to itself.** Say where the chain ends, at
  the opening's public checks.
- **Every sent value has its own randomness,** counted against the
  committed randomness that covers it.

## 5. The transcript

- **One layout in every mode.** Prover and verifier run the same sponge.
- **Nothing from a child is public in its parent.**
- **No statement-derived absorb.** The key (the hash of the verifier
  artifact) is absorbed first. Shape constants are not absorbed.
- **Deferred evaluations are neither sent nor absorbed.** A deferred fixed
  matrix or vector is a leaf call; one the verifier evaluates directly is
  its formula's nodes.
- **Handles, tags and fixed values:**
  - a `Prover`/`Verifier` handle, never a bare transcript;
  - a message kind is a `Tag`;
  - a verifier's values are `sym::Fixed`, and constants enter through the
    handle ([`docs/transcript.md`](docs/transcript.md) §4).

## 6. Shape of the code

- **Least code, fewest changes.** Reuse what exists. No refactoring on the
  way. Say what is left ugly.
- **No flag that selects behaviour.** Split the function or use an enum.
  `Option` for a truly optional value is fine. A test's control lives in a
  test helper.
- **Structured types, not indexed arrays.** Index arithmetic lives in a
  type or at a serialization boundary. Hot loops may stay flat.
- **No IO in prover or verifier code.** A loader or harness hands data in.
- **Prover randomness is one `ProverSeed`,** expanded into labelled
  streams. No system RNG.
- **Typed refusals.**
  - Reading a proof returns `VerifyError`, and proof bytes never panic.
  - A prover check true only for a true statement is `honest_assert!`;
    otherwise it is `debug_assert!`.
- **No truncating `zip` in library code:** use `zip_eq`.
- **Dependency direction is design.**
  - The decider does not depend on `morps-iop` or `morps-snark`.
  - Leaf ids live in each crate's public `leaf` module.
  - Never add a dependency or dev-dependency cycle for a test.

## 7. Every verifier multiplication is a gate

Additions, constants and squares are free.

- **Build eq tables by doubling** (`morps_core::mle::eq_table_in`).
- **Keep structure in the type,** such as a zero point or a shared prefix.
  Hoist loop invariants.
- **Measure before and after:** `morps_core::audit` and the parent's gate
  census.
- **Commit the witness region,** never zeros to fill a power-of-two box.

## 8. Evidence

- **Negative tests use the tamper harness** (`morps_core::testing::tamper`)
  over the whole verdict. A hand-placed tamper only asserts a named refusal.
- **A second implementation is checked against the first** on every
  fixture, honest and tampered: compiled against interpreted, padded
  against native, Python against Rust.
- **A moved pin is explained.** "No wire change" is proved by the pins.
- **Never narrow a gate to pass it.**
- **Timing claims state their conditions:** load, single-thread CPU, the
  same seed. Report every regression in time, memory, proof size or gates.
- **Prover cost is counted before it is built**
  ([`docs/prover-cost.md`](docs/prover-cost.md)). A sparse pass has no map,
  sort, search or closure per entry.
- **Sumcheck, fold, matrix, consumer or accumulation work starts from the
  `sumcheck-protocol` skill** (`.claude/skills/sumcheck-protocol/`): its
  cost table (each matrix operand's fold path and the faces that give it)
  is written before the code, and its first verifying proof is measured
  beside the nearest existing proof.
- **Say what was not checked,** and what is measured, modelled or on
  paper.

## 9. Documents

- **Docs and doc comments describe the code as it is.** Reasons and history
  stay out of them.
- **The design is agreed before the code.** The PR that changes code
  changes its docs.
- **Comments cite the design, never restate it.** A comment says what the
  item is, what holds and how it fails, then `(docs/x.md §n)`.
- **A module header** is its scope, entry points and section, in about 15
  lines.
- **One paragraph lives in one place.** No comment repeats the next line.
  No history, measurements or PR numbers in comments.

## 10. Formal statements (machine-checked, and paper arguments)

A proof checks that a statement follows from its hypotheses, not that it is
the statement meant.

- **The instance comes first.**
  - The deployed instance of a theorem's hypotheses is built at the real
    shape before the proof.
  - A hypothesis structure ships with a non-trivial inhabitant, or the
    change is titled "uninstantiated".
  - A toy does not stand in for it.
- **No free field.** A field of table or function type is tied to what it
  reads: the cells, the artifact or the hashed file.
- **Stated per run.** A hypothesis over prover or transcript values holds
  at the run's values. What a later stage consumes is a function of the
  earlier stage's result.
- **Every derived value reaches a check.** "Nonzero" covers the constant
  case.
- **Top-down.** The top statement is written first, over the generated
  artifact. A lemma is proved to the statement its consumer fixed.
- **Satisfied before proved.** One honest run at the generated artifact
  meets the whole acceptance event, checked by a gate executable that takes
  the proof as untrusted input. A top statement without one does not merge.
- **Evaluate before proving.** A testable hypothesis is first run as a gate
  executable: at the generated levels, honest and tampered.
- **The statement is reviewed before the proof.**
  - A statement merges with its holes named.
  - A hole's type lives with its prover. Whoever finds it false corrects it
    and keeps the counterexample.
  - Proofs target the main branch.

*Why:* each was learned the slow way, from a forgery a proved statement
did not rule out.
