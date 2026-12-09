# Worked failure cases

Each case gives its symptom, its cause, how it was found, and the step of
SKILL.md that would have caught it before any code ran. They are recent
and in this codebase. Read the one that matches what you are about to
build.

## 1. A wrapper without its blocks' closed form: 1.08 GB

- **Symptom.** The `{A, P}` family provers peaked at about 1.08 GB, where
  the reference clear `S₂` peaks at 16 MiB. Proofs verified, and sizes
  had been measured first.
- **Cause.** One statement-fold cube at $$ (25, 23) $$ held the stacked
  `V` of the two-group role `A`
  (`Stacked<OffsetLifted<ViewsBits>>`, from `Stacked::of_blocks`), with
  3 committed claims.
  - Each block had a closed form (`PlacedMle`), but `Stacked` did not
    compose them, and it has no `apply_eq_live`.
  - So `RoundsProver::new` chose `Path::Tables`. Phase one was the
    default `apply_eq_live`, which trims `Stacked::apply_eq`: a
    $$ 2^{25} $$ `F128` table (512 MiB), plus each block's
    `OffsetLifted::apply_eq` resized to $$ 2^{25} $$.
  - Only 219,367 entries were live. Phase two was another $$ 2^{23} $$
    dense table (128 MiB), alive for 23 rounds.
- **Found by** a scratch allocation tracer: a backtrace for every
  allocation of 32 MiB or more, in `prover_memory.rs`. Phase marks
  narrowed it to the fold, and a stream hash with the old path and the
  new showed that no byte moved.
- **Fix.** `Stacked::closed_mle` (`StackedMle`, `blocks_sum`) composes the
  blocks' forms (`dca364210`). This produced the rule "a wrapper keeps its
  blocks' faces" (`docs/prover-cost.md` §5).
- **Caught at step 1** by the matrix-operand sub-row: "fold path:
  Tables; `closed_mle` on this type: none; phase one at $$ 2^{25} $$".
  Flags F1 and F2 both fire.
- **Still open.** `Stacked` forwards no `apply_eq_live`, and no type
  overrides `transpose_eq_table`. A clear claim on a stacked matrix would
  rebuild both cubes.

## 2. The same class earlier: a missing row face

- A stacked matrix's distinct-block power face (`rider_row_fixed`) was
  missing. The paths that read that face (the column riders and the
  lincheck's row face, `tools.md` §2) fell back to their defaults over
  the stack's cubes. By the owner's account the peak was 75.5 MiB. The fix was the distinct-block branch of
  `Stacked::rider_row_fixed`, which builds each block's `PowerTable` at
  its `eq(x_c, c)`.
- No doc at HEAD records this incident's figures (`docs/stacked-groups.md`
  §13 gives the stacked level's 10.9 MiB step peak after it). The lesson
  is the same as case 1: **one wrapper face missing means one dense
  table**, and the fallback is silent because the trait default is
  correct.
- **Caught at step 2** by the forwarding list: write out every face the
  blocks implement, and check each one on the wrapper.

## 3. Nobody counted: the application prover at 40× its budget

- **Symptom.** An application's step (a transition of arity two) took
  0.602 s of CPU, against 0.364 s for the same level with no application.
  Six `sc.*` phases over 1,028,447 bit-form entries took 220 ms.
- **Cause.**
  - A `BTreeMap` insert per entry in `rider_row_fixed`, computed before
    the cache was checked.
  - A million-row sort per call.
  - An `eq` table over a $$ 2^{19} $$ cube for a sparse set.
  - A closure and a product per entry for 0/1 values, run once per child
    for shares every child had in common.

  The design doc said "one linear pass, which any fold charges anyway".
  It measured only a toy with a few thousand entries and merged.
- **Found by** the phase table against the no-application baseline.
- **Caught at step 1** by counting passes × entries × ns at the deployed
  size, and by flag F3 (per-entry map, sort, closure). The rules it
  produced are `docs/prover-cost.md` §1–§6.

## 4. A second copy of a decision, and a statement change to make it build

- **Two copies.** Owed claims are joined or folded by
  `OwedPlan::of`, which tests `host_rows`. The census helper
  `chain::stats::owed_rows` (`morps-snark/src/recursion/chain/stats.rs`)
  decides "joined" by the route's call alone.
  - Once the join rule changed, the census listed the stacked `V_A` as
    joined while the proof also folded it in a cube.
  - That is the "one owed claim more than the cube objects" which
    `docs/family-setup.md` §7.5 could not attribute.
  - Finding 2 of `docs/family-sumcheck-audit.md` records it, still open
    at `dca364210`.
  - In the same work, the stacked extension was written twice
    (`StackedMle` beside `Stacked::mle_rows`) until `blocks_sum` merged
    them.
- **The statement change.** The join rule that sends such claims to a
  cube instead of refusing the level was added so that `{A, P}` would
  close ("were needed for `{A, P}` to close"). It was a change to
  the level statement, made during the build rather than agreed before
  it (`AGENTS.md` §9). It also cost a 48-round fold of 3 claims in both
  roles.
- **Caught** at step 3 (a protocol-statement change is raised before it
  is built) and step 4 (a statistic calls the real decision,
  `RegionStatement::owed_plan`).

## 5. A measured negative: the "obvious" faster rider

- The audit's finding 1 proposed riding a bit form's column half with
  the power rider (`Rider::power` via `rider_row_fixed`) instead of the
  closed evaluator in the fold's closed path. It was built on
  2026-11-28.
- Result: bytes identical, `A`'s peak +2.1 MB, CPU only −2 ms, because
  the sparse tables shrink only in the late rounds. It was reverted.
- A six-line cache of the power weights in `ViewsBitsMle::at_row`, kept
  while the slot coordinates stand, took −4 ms (`A`) and −6 ms (`P`).
- **Lesson.** An "on paper" finding is a hypothesis. Measure it before
  you build on it, and record the negative where the next agent will
  look (`tools.md` §4).

## 6. Two scalars on one chain: the apart round's forgery

- **Symptom.** None in any test: at the deployed `S₂` a child its own
  verifier refuses was carried into a parent that the native verifier,
  the verifier's setup and the decider accepted.
- **Cause.** A rider pair (`fold::RiderPair`) was formed when its two
  claims' column points agreed on more than half the coordinates
  (`RegionStatement::late_pairs`). On a round where they differed the
  pair's one chain took two scalars at two zeroizers, so the prover
  solved two unknowns against the chain's error and cancelled it at every
  challenge.
- **Found by** the shared-folds investigation, then end to end
  (`morps-snark/tests/apart_round.rs`).
- **Fix.** A pair sends one scalar every round: its claims' points
  are one, coordinate for coordinate, checked where the pair is formed;
  the two-scalar round is deleted, so it cannot be written.
- **Caught at step 1** by flag F6: a batched chain gets one prover scalar
  a round, and a partial-agreement threshold is the tell.
