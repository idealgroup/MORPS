---
name: sumcheck-protocol
description: The MORPS procedure for any sumcheck-based prover or verifier work. It covers a new or changed sumcheck or round walk, a fold, fold claim or rider, a matrix type or FoldMatrixProver/ClosedMle impl, a consumer, an owed-claim or accumulation step, or a new proof that runs through them. Load it BEFORE you write the design, the cost estimate, the code, the review or the brief for another agent, so the first draft uses the existing kernels, walkers and fold engine and has its prover cost counted against its nearest existing proof. It is not needed for docs-only, PCS-parameter or test-only work that leaves the prover and verifier alone.
---

# Building a sumcheck-based protocol in MORPS

The usual failure here is code that is correct but slow. A first draft
verifies, its proof sizes are measured, and the prover is measured last,
in review, at 40× or at a gigabyte. Every case in [`cases.md`](cases.md)
happened this way. The engines already had the fast path, and nobody wrote
down which path each operand would take. This procedure moves that
accounting before the code, and the measurement onto the first proof that
verifies.

The binding rules are in `AGENTS.md`. This skill puts §7 (verifier gates)
and §8 (evidence) into practice and assumes §2 (one prover over `Sinks`,
one verifier over `Domain`), §3 (no zk in protocol code), §6 (least code)
and §9 (design before code). Do not restate them; cite them. The prover's
rules are in `docs/prover-cost.md` and `docs/sumcheck-kernels.md` (§9 is
the "writing a new sumcheck" checklist).

Each step below produces an artefact. Write it down (in the design doc,
the PR body or your notes to the caller) **before** you start the next
step. A step whose artefact is missing has not been done.

## Step 0. The reference and the new part

Write one sentence:

> *`<new proof>` costs what `<nearest existing proof>` costs, except
> `<the one new part>`.*

- The nearest existing proof is a like-for-like that runs today. Use the
  same mode, arity and child roles where possible: `S` (`K = 1`, padded),
  `S₂` padded or clear, `A`, `P`, or a fixture level. Each of these has a
  harness in `morps-snark/tests/prover_memory.rs` (`baseline::<K, M>`).
  At arity two, use distinct children (`docs/prover-cost.md` §1).
- If no like-for-like exists (a different mode, child or PCS), name each
  difference now. Otherwise the claim cannot be tested
  (`docs/family-sumcheck-audit.md` §5). Three new parts mean three
  sentences.

## Step 1. The cost table, before any code

Fill in the template in [`cost-table.md`](cost-table.md). It has one row
per sumcheck or round walk in transcript order, and one sub-row per matrix
operand of every fold or rider. For each row it records:

- what the row proves;
- the index space ($$ \log_2 $$ size) and the degree;
- the existing walker and kernel it runs on;
- for each matrix operand: its type, how it is represented, its fold path
  and the trait methods that make that path available;
- the tables held (elements × 16 B × rounds alive) and the largest single
  allocation;
- the verifier multiplications;
- whether the nearest proof runs the same row at the same size.

In every case that went wrong, nobody computed the cost. A row that is
"same as `S₂`" costs nothing new; every other row is where a regression
will come from.

**Flag rules.** Each flag needs either a written justification or a
change of design.

- **F1.** Any allocation over a full index space of $$ 2^{20} $$ entries
  or more (16 MiB of `F128`) is a defect unless written and justified. A
  box is an index space, not storage (`AGENTS.md` §7, `prover-cost.md` §5).
- **F2.** Any matrix operand on `Path::Tables` whose type is a wrapper
  (`OffsetLifted`, `Stacked`, or anything new) needs the inner matrix's
  size, not the wrapper's cube, in its "tables held" cell. If the wrapper
  does not forward the face, the cell is the wrapper's cube. That is the
  1.08 GB case.
- **F3.** Per-entry map insert, sort, binary search, closure or `eq_at`
  (`prover-cost.md` §4). The budget is 1–5 ns an entry.
- **F4.** Any new round loop, accumulator, eq-table construction or
  engine table variant. This goes on the raise list (step 3).
- **F5.** Any verifier product that is not counted: an eq written as
  independent $$ k $$-fold products instead of `mle::eq_table_in`
  (`AGENTS.md` §7).
- **F6.** A batched chain that takes more than one prover scalar a
  round. Two claims batch only at equal points (or one a prefix of the
  other), checked where the batch is formed and unrepresentable in its
  type; a threshold such as "more than half the coordinates agree" is
  the tell of a forgery ([`cases.md`](cases.md) §6). Check it in
  review too.

**How to tell which path a matrix takes.** The fold engine decides per
matrix in `RoundsProver::new` (`morps-sumcheck/src/fold/prove.rs`):

- `Path::Closed` applies when `closed_mle()` returns `Some` **and no clear
  claim reads the matrix**. No table is built.
- Otherwise the matrix takes `Path::Tables`:
  - phase one is `apply_eq_live`, whose default trims a dense `apply_eq`
    over the whole row cube;
  - phase two is `transpose_eq_table`, whose default is a dense
    `transpose_eq` over the whole column cube.
- Riders choose in `Rider::rows_of` and `Rider::cols_of`
  (`morps-sumcheck/src/fold/rider.rs`):
  - `rider_col_fixed` gives the sparse rider and `rider_row_fixed` the
    power rider;
  - failing those, `closed_mle`;
  - failing that, a dense table.

So for every operand, name the method that keeps it off the dense default,
and check that the concrete type implements it. Reading the trait default
does not count. [`tools.md`](tools.md) §2 lists which types implement
which faces.

## Step 2. Map each need to an existing tool

For every row of the table, name the existing function. The lookup is in
[`tools.md`](tools.md): "I need X → use Y (file), not a new Z". If a row
has no entry there, the kernel doc's §9 is next. If neither covers it,
the row goes on the raise list. Hand-written closed forms and matrix types
are allowed when they compose existing ones the way `PlacedMle` and
`StackedMle` do: a block's own closed form, a row or column fixed once,
and $$ O(\nu) $$ extra per call. They are judged on their merits.

A new type must forward **every** face its blocks have (`prover-cost.md`
§5, "A wrapper keeps its blocks' faces"):

- `closed_mle`, `apply_eq_live`, `transpose_eq_table`, `rider_col_fixed`,
  `rider_row_fixed`, `mle_rows`, `placement` and `diagonal`;
- `ColumnWeight::lanes` if the lincheck reads it.

Write the forwarding list into the table.

## Step 3. The raise list: stop and ask

Stop and raise the following with the owner before building. Give the
option and its cost from the table.

- **New kernel-level code:** a round loop, a `Summand` written outside the
  kernel layer, an accumulator, an eq-table builder, a fold-engine table
  variant (for example a bit-table fold for `BitColumn`), or a new rider
  body. Everything goes through the existing kernels, walkers, fold engine
  and riders. A "small special loop" is how 30–70 ns per-entry
  passes arrive ([`cases.md`](cases.md) §3).
- **A wire, format or key change:**
  - a message, `Tag`, absorb or round order;
  - a CART node or matrix expression (it moves the content hash and the
    key, `prover-cost.md` §7);
  - an artifact or proof format.
- **A protocol-statement change:** what joins a route and what folds in a
  cube, a new owed claim, a coordinate a rider binds, or a fallback that
  makes a shape build. A join-rule fallback to a cube was once added to
  get a family to build, without the design being agreed first
  ([`cases.md`](cases.md) §4). `AGENTS.md` §9: the design is agreed
  before the code.

Raising one item does not stop the rest: build what is not blocked.

## Step 4. Build

- Write the protocol once: one prover generic over `Sinks` and one
  verifier generic over `Domain` (`AGENTS.md` §2). Drive the rounds
  through `Sink::sum_rounds`/`eq_rounds`/`phased_sum_rounds`, or
  `run_phase` with a protocol label, and their `Source` mirrors.
- Keep one implementation of every decision. A census, statistic or test
  that classifies claims must call the decision itself
  (`RegionStatement::owed_plan`), not re-derive it
  ([`cases.md`](cases.md) §3).
- **Efficiency rules** (owner's standing instructions):
  - Iterate with `--profile check-release` and one named test:
    `cargo test -p <crate> --profile check-release --test <bin> -- <name>`,
    or `--test all <module>::` (`CONTRIBUTING.md`, "Narrow first"). Never
    run whole binaries or the workspace while debugging.
  - One cargo job at a time. Do not run `cargo clean`. Do not kill a
    running build to restart it; wait for it.
  - Run `check-asserts` and the full gate once, at the end. After a late
    edit, re-run only the affected steps. Use `--release` at most once,
    at the end, and only when ratios within one profile are not enough.
  - Every timing states the profile, the thread count
    (`RAYON_NUM_THREADS=1` or the meter's own pool) and the `uptime` load.

## Step 5. Measure the first proof that verifies

Do not wait for review. As soon as the new proof verifies once, run the
prover meter and the memory budget on it, **beside its nearest proof in
the same run**. The recipe is in [`cost-table.md`](cost-table.md) §3. In
short:

1. Add the new proof to `s2_prover_is_within_its_memory_budget`
   (`morps-snark/tests/prover_memory.rs`). It is the binary's one test,
   because the counting allocator is process-wide. Run it through
   `proof_meter::single_threaded` the way `baseline` and
   `family_provers_are_within_their_memory_budgets` do. Run it with
   `--nocapture`, and compare CPU, the proof's peak, the step's peak, the
   setup's peak and what the setup keeps.
2. Get the phase table from `morps_core::probe` marks (forward the marks
   to `meter::on_mark`, then `meter::take_rows()`), so that every
   difference lands on a named phase.
3. If a peak is unexplained, find who allocated it with an
   allocation-size tracer: print a backtrace for each allocation of
   32 MiB or more. No shared tool exists for this; the recipe is in
   `cost-table.md` §3.
4. If the change claims "no byte moved", hash the proof streams with the
   old path and the new, or `cmp` the written files (`prover-cost.md` §7).
   The pins prove the wire; the hash proves this proof.
5. Against master, build a clean copy of master (`git worktree add` or
   `git archive` into the scratchpad), run the same harness, and check
   that no existing proof regresses in **any** figure: CPU (less the
   grind, `prover-cost.md` §7), proof, step or setup peak, kept bytes,
   proof bytes, and gates (`s_census_is_pinned`, `s2_census_is_pinned`,
   `morps_core::audit`).

**The standard.** The new proof costs its reference "except the new
part". Attribute every remaining difference over 1 ms or 256 KiB to a
phase mark and a named cause, and put it in one class:

- **inherent** to the new part;
- **avoidable** (a defect: fix it or raise it);
- **not the new part** (a different child, mode, PCS or grind, named).

"Unattributed" is allowed only as a listed item under "not checked".

## Step 6. Report

Use the template in [`cost-table.md`](cost-table.md) §4:

- a before/after table with its conditions (profile, threads, load, seeds,
  runs);
- the attribution table against the reference and against master;
- the engine-level code touched (it should be none; if not, the raise that
  approved it);
- the raised items;
- the moved pins and their reasons;
- what was not checked, and what is measured, modelled or on paper
  (`AGENTS.md` §8).

## Reviewing someone else's change

Run steps 1–2 on the diff: rebuild the cost table from the code, and look
for a dense default on any wrapper (`grep` the type's `impl
FoldMatrixProver` for the faces listed in step 2). Then check for the
step-5 artefacts. "Correct and tested" is not "costed". The audit
`docs/family-sumcheck-audit.md` is a worked review: its §1 is the
inventory method, §2 the criteria and §4 the findings, ranked.

## Briefing another agent

A skill only helps if it triggers. Paste these lines into any brief for
an agent that will design or build sumcheck, fold, matrix, consumer or
accumulation code:

```text
- Load the `sumcheck-protocol` skill first and follow its steps 0-6.
- Before any code: write the cost table (.claude/skills/sumcheck-protocol/cost-table.md),
  one row per round walk and one per matrix operand, with each operand's fold path
  and the trait methods that give it. Flag any allocation over 2^20 entries.
- Reference: "<new> costs what <nearest existing proof> costs except <new part>".
  On the FIRST proof that verifies, run prover_memory beside that reference in the same
  run; attribute every difference over 1 ms / 256 KiB to a phase mark, and class it as
  inherent / avoidable / not the new part. No figure of an existing proof may regress against master.
- No new kernel, round loop, accumulator, eq-table builder or fold-engine variant;
  no wire, format, key or statement change. If one seems needed: STOP and report the
  option and its cost.
- Iterate with --profile check-release and ONE named test; one cargo job at a time;
  no cargo clean; never kill a build; check-asserts and the gate once at the end;
  state profile, threads and uptime with every timing.
- Expected duration: <estimate>. Report: before/after table with conditions,
  attribution, engine code touched, raised items, pins moved, not checked.
```

When the agent reports, read its attribution table before its proof sizes.
