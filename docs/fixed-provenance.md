# Fixed values: what remains open

**Status:** design record, checked against code 2026-10-04. The rule and
its type are described where the code is: [`transcript.md`](transcript.md)
§4.1. This document holds what is open — the brand — and the limits of
`Fixed<V>`.

## 1. What the type does not see

`sym::Fixed<V>` says a value was fixed on *a* handle's transcript, not on
which one. Two gaps follow, neither on a production path:

- **Handles mix.** A value fixed on one handle can be handed to another
  (a mirror into the main run).
  No deciding code mixes handles today; values crossing levels pass through
  raw `F128` (`claim::Accumulator`) and re-enter only as committed cells.
- **Constants are reviewed, not typed.** `constant(c)` lifts any `F128`;
  Rust cannot tell a program constant from a runtime one. Every site is
  listed with its reason in `morps-core/tests/constant_sites.rs`, which
  fails when a site appears or disappears. Under `Trace` a constant is baked
  into the artifact, so the key binds it anyway.

Two limits of the opening's and the pads' fragments, found while typing
them:

- **An opening's test batch is lifted, not fixed.** The opening binds
  nothing of its own (`zk::Pcs::verify` takes `Fixed` claims and a cap only
  `morps_core::cs::read_commitment` makes), so a test hands its batch in through
  `morps_core::cs::lift_batch` (test-only), having absorbed the claimed values
  (`morps_pcs::testing::opening_verifier`). A test batch's cells, tensors
  and rank-1 shapes are assumed fixed; a level's are derived.
- **The pad scale is a type, not a value.** `sym::Padded<C, S>` takes
  its scale from `S: sym::PadScale` (`Padded::at_scale()`: one at
  `Unit`, zero at `Zero`, the clear level's), so no caller supplies a
  scalar the rows are linear in, and there is no challenge to fix.

## 2. The branded variant (deferred)

`Fixed<'t, V>` with an invariant lifetime tying a value to one transcript
handle, handles created with a generativity guard. Because the value type
is the domain's associated type, `Domain` becomes `type Val<'t>` with
`Src<'a, 'r, 't>`: about 250 `D::Val` sites, about 85 handle-taking
functions and about 318 test constructions change, roughly 2–3× the
unbranded diff. `over` and `shaping` each get a fresh brand;
recursion is unaffected (a child's values enter the parent only as
committed cells). It would statically reject mixing values between two
handles (§1), which no code does today. A debug-only transcript id is the
cheap middle ground.

| step | content | bytes |
|---|---|---|
| PR4 | (deferred) brand or debug transcript id | none |
