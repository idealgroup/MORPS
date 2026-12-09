# The `{A, P}` family's sumchecks against the kernel rules

**Status:** audit, 2026-11-28, read-only. It covers the family's code
with two prover changes: `Stacked::closed_mle` (`StackedMle`,
`morps-sumcheck/src/matrix/stack.rs`) and a selector change, one pair per
body (`select_body`, `morps-iop/src/keccak/region/select.rs`). Its criteria are `AGENTS.md` §2, §6, §7 and §8,
[`sumcheck-kernels.md`](sumcheck-kernels.md), [`prover-cost.md`](prover-cost.md),
[`matrix-folding.md`](matrix-folding.md), [`cart-format.md`](cart-format.md),
[`stacked-groups.md`](stacked-groups.md), [`family-setup.md`](family-setup.md)
§3.4, §3.10, §6 and §7.5, and the two-group stack.

No cargo command was run for this audit. Every number is one of three
kinds:

- *measured*: read from logs another session produced in this worktree's
  scratch directory, mainly peak/run6.log. That run used
  `morps-snark/tests/prover_memory.rs` at `check-release`, one thread, the pinned seeds,
  load about 13–15, with the closed form built and the selector change
  not yet made. Its per-phase CPU comes from probe marks
  (`morps_core::probe::mark`), one run each.
- *read*: taken from the code.
- *on paper*: counted from the code and not run.

`S` means the padded level at `K = 1` (`S₁`, the row `S` of
`morps-snark/tests/prover_memory.rs`). `A` is clear, so its like-for-like baseline is the
clear `S₂` measured in the same run. `S₂` padded is shown beside it.

---


> **Corrections after the audit (2026-11-28).**
> - Finding 1's power rider in the fold's closed path was tried and
>   reverted (`A`'s peak rose 2 MB for about 2 ms); a cache of the power
>   weights in `ViewsBitsMle::at_row` was kept instead.
> - Finding 2 is fixed: `chain::stats::owed_rows` reads the real plan.
> - Finding 4 and §3.1 misattribute `P`'s extra owed claim. It is `V_P`
>   at `(24, 22)`, the terminal of `A`'s cube of `V_P`, not `V_A`. In `A`
>   only one of the three claims in `V_A`'s cube is at the group
>   coordinate; the other two are cube terminals. Binding the group
>   coordinate removes neither cube ([`family-setup.md`](family-setup.md)
>   §7.5).
> - `P` is the padded role; where this audit calls `P` clear, read `A`.

## 0. In brief

- **No new sumcheck kernel.** Every round walk in an `A` or `P` proof
  goes through an engine that `S` and `S₂` already run:
  - `fold::prove_grouped` / `Schedule`;
  - `sumcheck::product_rounds` over `DensePair`;
  - `kernels::{round_sums, round_pass}` inside the Hadamard prover;
  - `linrows::prove_streamed_with_riders`;
  - the χ prover;
  - `run_phase` with a protocol label.

  The family's changes (the second group, the stacked step, steps F1–F7)
  add no round loop or accumulator. Their eq tables are built
  with `morps_field::eq_table` or `eq_table_in`. The one change to an engine is
  the Hadamard prover's `Prover::stacked`. It sums the existing
  `round_sums`/`round_pass` over groups and is a generalisation, not a
  new kernel (§2.1).
- **`StackedMle` passes on its merits.** It is the stack's version of
  `PlacedMle`, `OffsetLifted`'s closed form, built the same way:
  - it composes each block's own closed form;
  - it fixes a row or a column once per block;
  - an evaluation costs the blocks' sum plus `O(ν)` for the selector
    factors;
  - it adds no verifier gates.

  Two blemishes: it writes the stacked formula a second time beside
  `Stacked::mle_rows` in the same file, and for copies it computes
  `eq(x_c, y_c)` from two tables where `mle::eq_points` is enough. A CART
  expression of the stacked `V` would not give this closed form with
  less code, and would cost the decider more (§2.2). Recommendation:
  keep it, and merge the formula with `mle_rows`.
- **Verdict, `A` against clear `S₂`.** Same kernels.
  - The CPU excess is +49.6 ms, of which 36.5 ms is the statement folds
    (accumulation). The other 13.1 ms comes from the second group's
    consumer instances, the selector's extra terms and the lincheck
    (§3.2), all *measured* by marks.
  - Peak: +5.0 MiB in the `Preimages` selector (not accumulation) and
    +7.1 MiB in the fold phase (accumulation).
  - The fold phase's CPU is high for what it folds. *On paper*, its
    dominant cost is a closed evaluator that recomputes `Φ·eq(s)` on
    every call, where the existing power rider (`Rider::power`) would
    contract it once (finding 1).
- **Verdict, `P` against `S`.** Same kernels.
  - The CPU excess is +52.8 ms: the folds +23.0 ms (accumulation) and
    +29.8 ms outside them.
  - The +29.8 ms is not accumulation, but it is not a defect of the new
    code either. `P` verifies an `A` proof, whose verifier hashes more
    than `S`'s. `P`'s PCS commits more rows and its search's grind is
    16 bits (9.3 ms). `P` is clear and `S` padded, so the modes differ
    too.
  - No clear `S` is measured, so "the same as `S₁` except the
    accumulation" cannot be tested like for like (§5).
- **Count.** Of the 13 sumcheck kinds in a level proof:
  - 6 are the same as in `S`/`S₂`: the split, witness layer, chain
    accumulation, own-system zerocheck, PCS rounds, and the `Hashes`
    selector's code;
  - 6 run the same code at a different size: the SC consumer, short
    sumcheck, `Preimages` selector, χ layers, lincheck, and the query and
    path consumers (twice in `A`);
  - 1 is new on the family path only as instances: the statement folds'
    cubes of the other role's objects and the stacked `V_A`. It is the
    same engine, and it is the accumulation.
- **The extra owed claim at `(25, 23)` is attributed** (*read*). It is
  the stacked `V_A`, the `V` route's call at `A`'s level dims. Its claims
  split between the join and a cube under `OwedPlan::of`'s `host_rows`
  rule. The census helper `chain::stats::owed_rows` decides
  "joined" by the route's call alone, so it never lists the cube. That is
  a second copy of the join decision, and it has drifted (finding 2).

---

## 1. Inventory

Transcript order is the level's IOP: the PCS commitment, the statement
(`RegionStatementProver::prove` in `morps-snark/src/recursion/selector.rs`),
the lincheck and the level fold (`prove_iop` in `morps-snark/src/prove.rs`),
the own-system zerocheck (`morps-snark/src/pads/prove.rs`, `morps-snark/src/system.rs`),
then the opening.

The "rounds" columns are mark counts from run6.log (*measured*);
"marks" means the marks a phase opens, which for the lincheck are two a
round. Columns: `S₂` padded, clear `S₂`, `A`, `S`, `P`.

### 1.1 The rounds as run

| # | sumcheck | walker / kernel (file, function) | `S₂` | clear `S₂` | `A` | `S` | `P` | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | query consumer, query-axis sumcheck | `run_phase` with labels `OUTPUT`/`SUMS`/`OUTER`/`AXIS`/`LANDING`/`SEL` (`morps-iop/src/lookup_encode/query.rs`), driven by `Query::prove` (`morps-snark/src/recursion/consumer.rs`) | 1 run | 1 run | **2 runs** | 1 | 1 | same code; `A` runs one a group |
| 2 | path consumer | `Path::prove` (`morps-snark/src/recursion/consumer.rs`) | 1 run | 1 | **2** | 1 | 1 | same code; one a group |
| 3 | SC consumer: the Hadamard run (row rounds, then child or group round) | `phased_sum_rounds` over `hadamard::Prover` (`round_sums`, `round_pass`); `morps-snark/src/recursion/sc.rs` | 15 + 1 | 15 + 1 | 15 + 1 (group coordinate) | 15 | 15 | same code at a different size; `Prover::stacked` |
| 4 | SC consumer: landing, view rounds | `run_phase(LAND, …)`, `send_riders` (`morps-snark/src/recursion/sc.rs`) | 1 + 4 | 1 + 4 | 1 + 4 | 1 + 4 | 1 + 4 | same |
| 5 | SC consumer: the short sumcheck (`R`): bit rounds, element rounds, tiles | `run_phase(PAIR)` with `RoundPair`; `DensePair` for `w·z` (`morps-snark/src/recursion/sc.rs`) | 8 + 16 | 8 + 16 | 8 + **17** | 8 + 15 | 8 + 16 | same code; `A` has one more round for `R`'s group column |
| 6 | `Preimages` selector, ν = 13 | `product_rounds("select", …)` over one `DensePair` a term (HEAD) or a body (uncommitted); `select_body` (`morps-iop/src/keccak/region/select.rs`) | 25 terms | — | **45 terms** | — | — | same code, more terms |
| 7 | split | `product_rounds("split", STATE_VARS, …)` (`morps-iop/src/keccak/region/split.rs`) | 1 | 1 | 1 | 1 | 1 | same |
| 8 | `Hashes` selector | as 6 | 1 | 1 | 1 | 1 | 1 | same code |
| 9 | χ layers | the χ prover: trit phase, materialize, tail (`morps-iop/src/keccak/prover.rs`) | 24 | 24 | 24 | 24 | 24 | same code; the size follows the child's hashes |
| 10 | witness layer | `morps-iop/src/keccak/prover/witness_layer.rs`, the streamed kernel | 51 | 51 | 51 | 47 | 49 | same code; the size follows the child |
| 11 | chain accumulation of the map | `fold::prove(m_statement…)` (`morps-iop/src/keccak/chain.rs`) | 1 fold | 1 | 1 | 1 | 1 | same |
| 12 | statement folds: each group's `level.system`, then the owed cubes | `fold::prove_grouped` on one `Schedule` (`morps-sumcheck/src/fold/schedule.rs`, `morps-sumcheck/src/fold/prove.rs`, `morps-sumcheck/src/fold/rider.rs`) | 3 jobs | 3 | **8** (2 sys + 6 cubes) | 3 | **8** (1 sys + 7 cubes) | same engine; the cubes of other-role objects are the accumulation |
| 13 | lincheck with column riders | `linrows::prove_streamed_with_riders` (`morps-sumcheck/src/linrows.rs`) | 23 rounds | 23 | 23 | 21 | 22 | same code |
| — | level fold | `fold::prove` in `prove_iop` | none (0 CPU) | none | none | none | none | same |
| 14 | own-system zerocheck, phases one and two | `run_phase(PHASE_ONE/TWO)` with `round_pass` (`Cubic`, `Quadratic`), `morps-snark/src/system.rs` | 1 | 1 | 1 | 1 | 1 | same |
| 15 | PCS opening's row and column rounds | `morps_pcs::ligero::protocol::open` | 1 | 1 | 1 | 1 | 1 | same code; `P`'s PCS shape differs |

### 1.2 The statement folds' jobs in `A` and `P`

The cubes come from `OwedPlan::of` in `morps-snark/src/recursion/owed.rs`,
grouped by dims. Each matrix's fold path is chosen in
`RoundsProver::new` (`morps-sumcheck/src/fold/prove.rs`): `Path::Closed`
when `closed_mle()` is `Some` and no clear claim reads the matrix,
otherwise `Path::Tables`.

| object | in | prover face (type) | its closed form | fold path | tables held |
| --- | --- | --- | --- | --- | --- |
| `level.system_g` (own fold) | `S₂`, `A`, `P` | `system::Stack`'s `WeightedRows` | none | Tables | phase one `apply_eq_live` prefix; phase two `transpose_eq_table` (dense over its columns); same as `S₂` |
| six contractions (`fr_A0`, `lb_A0`, `fr_A1`, `lb_A1`, `fr_P`, `lb_P`) | `A`, `P` (two in `S₂`) | `BitColumn`, `ν_c = 0` (`morps-sumcheck/src/matrix/dense.rs`) | none | Tables | a live prefix of F₂ bits stored as `F128`, one per contraction; same code as `S₂`'s two |
| `V_P` | `A` | `OffsetLifted<ViewsBits>` (`ChildFiles::faces_of`, `morps-snark/src/recursion/honest.rs`) | `PlacedMle` over `ViewsBitsMle` (`morps-snark/src/wiring/padded/views.rs`) | Closed | none (*measured*: cube `(24, 22)`, no table; peak/progress.md) |
| `R_P` | `A` | `OffsetLifted<ViewsBits>` | `PlacedMle` | Closed | none |
| `unpack_P` | `A` | `DenseFold` (`morps-iop/src/keccak/dense.rs`) | CART's `Matrix::affine_mle` (the affine walk) | Closed | none |
| `V_A`, stacked (`(25, 23)`) | `A`, `P` | `Stacked<OffsetLifted<ViewsBits>>` from `Stacked::of_blocks` | `StackedMle` (uncommitted); before it, none | Closed (was Tables) | none (was 512 MiB phase one and 128 MiB phase two, *measured*: peak/progress.md) |
| `R_A`, `sys_P`, `unpack_A` | `P` | as above, for `A`'s and `P`'s files | `PlacedMle`, none (`sys_P`), affine walk | Closed, Tables, Closed | `sys_P`'s, as `level.system` |

The scalars sent, from §7.5 of `family-setup.md` (*measured*):
- `A`'s cubes of `P`'s matrices: 308 (`R_P` 78, `unpack_P` 92, `V_P` 138); its contractions: 359.
- `P`'s cubes of `A`'s matrices: 212 (`R_A` 40, `sys_P` 28, `V_A` 96, `unpack_A` 48); its contractions: 204.

The schedule grows from 52 to 72 round marks (*measured*). The longest
cube is `(25, 23)`, 48 rounds.

---

## 2. What is new or differs, against the criteria

### 2.1 The Hadamard run over groups

`Prover::stacked` in `morps-sumcheck/src/hadamard.rs`.

| criterion | verdict | why |
| --- | --- | --- |
| a. kernel | **pass** | `Tables::Rows { groups }` adds each group's `round_sums`/`round_pass` (`sum3`) under its own `RowTerms` and `μ` factors. No new loop over entries. `settle` stacks the landed rows once, `O(slots)`. `views_of` is an index. |
| b. matrices | n/a | dense tables only |
| c. cost | **pass**, *measured* | `sc.shared.*` CPU in `A` equals clear `S₂`'s within 0.6 ms; its peak is within 0.5 MiB. |
| d. anything new | **no** | It is the stacked dense run of `stacked-groups.md` §2, checked against the stacked dense tables by `groups_of_unequal_systems_are_the_stacked_dense_run`. |

### 2.2 The stacked `V` and its closed form

The types and functions are:
- `matrix::Stacked::of_blocks` and `StackedMle` (`morps-sumcheck/src/matrix/stack.rs`);
- `ScBits::views_lifted` (`morps-snark/src/recursion/proof.rs`);
- the stacked faces of `ChildFiles::faces_of` (`morps-snark/src/recursion/honest.rs`);
- `cart::stacked_artifact` and `cart::split_in` (`morps-snark/src/recursion/cart.rs`);
- `StackedMats::of` (`morps-snark/src/recursion/consumer.rs`).

**(i) Pattern against the existing closed forms.**
- `OffsetLifted::closed_mle` returns `PlacedMle`. It holds the inner
  closed form, fixes the inner row or column once in `at_row`/`at_col`,
  and multiplies the placement's `eq` factors per call.
- `StackedMle` does the same over `K` blocks. It holds one
  `Box<dyn ClosedMle>` per block (one for copies), fixes each block at
  the zeroed point once, and per call multiplies
  $$ \sum_c \mathrm{eq}(x_c, c)\,\mathrm{eq}(y_c, c)\,\widetilde M_c(x', y') $$
  in `blocks_sum`.
- For the stacked `V` the blocks are `OffsetLifted<ViewsBits>`, so it
  composes `PlacedMle` over `ViewsBitsMle`. It re-derives nothing a block
  computes.

It does re-derive one thing its own type already has. `Stacked::mle_rows`
(same file) writes the same distinct-block sum with its own
`eq_table`s, and `Stacked::zeroed` computes the copies' factor with
`mle::eq_points`. `StackedMle`'s copies branch gets the same scalar as
`dot(eq_table(x_c), eq_table(y_c))`. With `lg K = 1` the cost difference
is nil, but it is a second formula.

**(ii) Correctness structure.** It is written once for both forms
(`blocks.len() == 1` is copies). It reuses each block's closed form and
the shared helpers (`morps_field::eq_table`, `morps_field::dot`). It is tested
against the dense extension at random points for value, row fixed and
column fixed, both forms, and the "a block without one has none" case
(`a_stacks_closed_form_is_its_extension`). It changes no message.
*Measured* by the other session: the `A` and `P` streams and deferred
outputs hash identically with it disabled and enabled.

**(iii) Cost** (*on paper*).
- Verifier side: nothing. A distinct-block stack has no
  `FoldMatrixProver::diagonal`, so the verifier makes one deferred call
  at the full point, as before. `ClosedMle` is a prover face
  (`morps-sumcheck/src/matrix/mod.rs`, "Only the prover's cost
  changes").
- Prover side, per evaluation in a fold round:
  - one `zero_at` copy of the free point (`ν_r` or `ν_c` elements);
  - one `eq_table` over `lg K` coordinates;
  - `K` block evaluations.

  That is the blocks' sum plus `O(ν)`. Each block's `at_col` contraction
  is one pass over its entries (`ViewsBitsMle::at_col`). Each block's
  `at_row` is one pass with a `SplitEq` (`ViewsBitsMle::at_row`).
- Nothing touches $$ 2^{25} $$ or $$ 2^{23} $$. The one-group closed form
  costs the same per block.

**(iv) A CART-expressed alternative.** The stacked `V` is one CART matrix
already: one `Csr` over `(row, view, group) × (power, cell, group)`, its
bit form a `Frob` of that `Csr` (`stacked_artifact`). The block structure
is implicit in the entries. CART has no stack node. What it has:
- replication, which is the copies case (`docs/cart-format.md` §5.3);
- `Kron`, `Sum` and `Outer`.

So the distinct-block stack is expressible as
$$ \sum_g \mathrm{Kron}\big(\mathrm{Outer}(\{g\},\{g\}),\ V_g\big) $$
under one `Frob`. Against today:

| | today (`Csr` file + `Stacked` faces) | CART `Sum`/`Kron`/`Outer` |
| --- | --- | --- |
| prover closed form | `StackedMle`, about 60 lines, composing the blocks' faces | still needs code: `CartFold` has no `closed_mle`, `Matrix::affine_mle` is `None` for a non-`Affine` body, and `Matrix::mle_at` borrows the file and has no row- or column-fixed contraction (its operation 3 is dense over the columns, `cart-format.md` §5.0) |
| decider | `Frob` over a `Csr`: one pass over the entries (§5.5) | `Frob` over a composite: "the dense contraction" (§5.5), dearer |
| file size | the entries once | the entries once, plus two `Outer` nodes; about equal |
| setup | `split_in` filters the stacked entries by group | each block a `Kron`'s `lo`: no filter, about 30 lines fewer in `split_in` |
| wire | — | a new content hash for `V_A`: the key and every `A`/`P` pin move |

Recommendation: **keep the `Csr` file and `StackedMle`.** The CART form
saves a little setup code. It moves every family pin, makes the
decider's evaluation dearer, and still needs a prover closed form, which
would be `StackedMle` again over CART nodes. `DenseFold` shows the
alternative that does pay: its closed form is CART's (`affine_mle`), but
only because its body is `Affine`.

**(v) Anything fundamentally new?** No. `StackedMle` is a `ClosedMle` of
a wrapper, the same mechanism as `PlacedMle`. `Stacked::of_blocks`
reuses `Stacked`'s copies code through `block(c % len)` and adds only
the distinct-block face of `rider_row_fixed` and `placement`.

**`Stacked::of_blocks`**: **pass.**
- One type for copies and blocks.
- Its applies, `transpose_eq`, `apply_eq` and `ColumnWeight`/`lanes`
  are the copies' code.
- Its `apply_eq` builds a table over the full row cube, but since the
  closed form it is reached only off the fold's closed path. The
  lincheck uses `Stacked<LinLift>`'s `lanes`.
- Before `StackedMle`, the default `apply_eq_live` trimmed a dense
  $$ 2^{25} $$ table: the measured 1.07 GB.
  `prover-cost.md` §5 now says it: a wrapper keeps its blocks' faces.

**`cart::stacked_artifact`**: **pass.** One emitter at one group and at
several (`sc_matrices_artifact` is it at one group). It writes the
groups' `Csr` with the group above each space and the `Frob` over the
same node.

**`cart::split_in`**: **pass as a reader, with a cost of its own** (setup,
§3.2).
- It reads the stacked file back per group by filtering every entry
  once per group: `O(G·nnz)`.
- `objects_of` (`morps-snark/src/recursion/cache.rs`) then hands each
  group's `V`, `R` to `case::sc_matrices`, which emits, parses, hashes
  and checks the group's own one-group file.
- `ScStep::of` then re-stacks the groups (`StackedMats::of`): it sorts
  `R`'s entries and emits, parses and hashes the stacked file again.

The per-group `V`/`R` digests are not read past one group (*read*:
`ScStep::digests` reads the stacked ones; only `digests.middle` is read
elsewhere). So a trusting setup emits and hashes `G + 1` SC files to
rebuild the one it read (finding 5).

### 2.3 The statement folds' cubes (`family-setup.md` §3.10)

| criterion | verdict | why |
| --- | --- | --- |
| a. kernel | **pass** | `fold::prove_grouped` on `Schedule` with `OwedPlan::statements`. No loop of its own. |
| b. matrices | **pass** | Every cube matrix is the role's own face (§1.2); none is hand-built for the family. |
| c. cost, tables | **pass** since `StackedMle` | *Measured*: the fold phase's peak above the proof's start is 15.04 MiB in `A` against 7.75 MiB in clear `S₂`, +7.1 MiB, no allocation of $$ 2^{20} $$ or more. *On paper*, the +7.1 MiB is the six contractions' `BitColumn` live prefixes, F₂ bits held as `F128`: `S₂`'s two, tripled. |
| c. cost, CPU | **unclear, likely fail** | *Measured*: `fold.round` 26.9 ms in `A` against 2.1 ms in clear `S₂`; 17.0 ms in `P` against 0.9 ms in `S`. *On paper*, the phase-two closed riders on the bit forms (`V_P`, `R_P`, the stacked `V_A`) go through `ViewsBitsMle::at_row`'s evaluator. Each call recomputes `powers[k] = Σ_u Φ[k, u]·eq(s)_u` for every present power: up to $$ 128 \times 128 $$ products, plus a `SplitEq` over the cells. The slot coordinates `s` change only in the last 7 of a cube's column rounds (top bit first), so most of that is the same product again. The power rider (`Rider::power`, `PowerTable` from `rider_row_fixed`) is the existing face for a bit form's column half, and `Stacked` already implements `rider_row_fixed` for distinct blocks. The fold's closed path does not use it (`RoundsProver::send`, `morps-sumcheck/src/fold/prove.rs`, `Rider::closed(… .at_row(…))`). |
| d. anything new | **no** | A cube is the default for a claim that joins nothing (`recursion.md` §4.4). |

### 2.4 The `Preimages` selector

`select_body` in `morps-iop/src/keccak/region/select.rs`.

| criterion | verdict | why |
| --- | --- | --- |
| a. kernel | **pass** | `product_rounds` over `DensePair`. |
| c. cost at HEAD | **pass on structure, fails the memory line** | Two dense tables over $$ 2^{13} $$ a term: 45 terms in `A` (14 claims, 25 carried) against 25 in `S₂` (8, 13), +5.0 MiB (*measured*, peak/progress.md). |
| c. cost, uncommitted change | **unclear** | One pair a distinct body (a body's terms' factors summed) is linear and keeps the messages. The changed code has three costs. (1) It rebuilds each term's factor table after the rounds (`factor_table`). (2) It calls `mle::eq_dot(&rs, …)`, which builds a fresh $$ 2^{13} $$ `eq` table per term. (3) It finds bodies by a linear `position` over slices (per term, not per entry; allowed). The verifier's own factor formulas (`FactorCalls::of`, already called in the debug block) give the scales without either table. peak/run9.log (16:49, code state not recorded) shows `S₂` 0.256 s and `A` 0.33 s CPU against 0.21 and 0.24 before. If that run is this change, it is a regression. |
| d. anything new | **no** | |

### 2.5 The SC consumer's per-group parts, the short sumcheck's group round, the consumers per group

All **pass** on a and d:
- `e_sg`, `e_tau_g` and `e_r_g` are built with `eq_table_in`, so verifier
  products come by doubling;
- the group round is one more `DensePair` round;
- the per-group query and path consumers are the same `Query::prove` and
  `Path::prove`.

One debug-only re-derivation: `morps-snark/src/recursion/sc.rs` writes `eq(τ_c, r_c)` as
`dot(eq_table(τ_c), eq_table(r_c))` inside a `debug_assert`. It
costs nothing in release.

---

## 3. The accumulation, isolated

### 3.1 The extra owed claims and their cubes

`S₂` owes `(5, 2)`: two contractions. Read from `morps-snark/tests/fixed_point.rs`'s
`owed_kinds` pins and §7.5:

| | `A`: `(6, 10)` | `P`: `(5, 11)` |
| --- | --- | --- |
| joined | `R_A`, map, `sys_A`, `sys_P`, `V_A`, `unpack_A` | map, `sys_A`, `R_P`, `unpack_P`, `V_P` |
| cubes (listed) | 6 contractions, `R_P`, `unpack_P`, `V_P` | `R_A`, 6 contractions, `sys_P`, `V_A`, `unpack_A` |
| owed beyond the list | 1, at `(25, 23)` | 1, at `(25, 23)` |

**The unattributed claim.** It is attributed for `A` (*read*) and
probable for `P`:

- **`A`:** the stacked `V_A`, at the `V` route's call. That call is the
  lincheck's claim-row leaf at `A`'s level dims, `(25, 23)`
  (`RegionStatement::routes`).
- **Why it is owed:** `OwedPlan::of` keeps a claim on that call in the
  join only when its rows past the rider's are the constant zero
  (`owed_plan`'s `rows`). Claims at a cube's point, or at the
  stacked `V`'s group coordinate, fold in a cube. So the object is both
  joined (some claims) and folded (others), and `outgoing_objects` sends
  it out.
- **Measured:** this matches the `(25, 23)` statement fold over the
  stacked `V` of `A` with 3 committed claims and no clear one
  (peak/progress.md).
- **Why the census misses it:** `chain::stats::owed_rows`
  (`morps-snark/src/recursion/chain/stats.rs`) labels a call
  `Joined` whenever a route has it, without the `host_rows` test, so it
  lists `V` as joined only.
- **`P`:** the same mechanism on the same object (`V_A` at `(25, 23)`,
  from its `A` child) is the probable cause, not established here.

Each cube's fold cost, on paper. Per committed claim and round, a
Closed matrix costs one closed evaluation (`Rider::scalar`, plus one
more at round 0). A Tables matrix costs the zeroizer-weighted pass over
its table.

| cube object | rounds | committed claims | per round |
| --- | --- | --- | --- |
| stacked `V_A` (`A`, `P`) | 48 | 3 | 3 × 2 block evaluations; phase two pays `Φ·eq(s)` per call (§2.3) |
| `V_P` (`A`), `V_A` (`P`) | dims sum | `V_P` 138 scalars, `V_A` 96 scalars | one `PlacedMle` → `ViewsBitsMle` evaluation per claim |
| `R_P` (`A`), `R_A` (`P`) | dims sum | 78, 40 scalars | as `V` |
| `unpack_P` (`A`), `unpack_A` (`P`) | dims sum | 92, 48 scalars | one affine walk (CART `AffineMle`) per claim |
| `sys_P` (`P`) | dims sum | 28 scalars | `WeightedRows` tables, as `S₂`'s own `level.system` fold |
| contractions (6 each) | their rows | 359 (`A`), 204 (`P`) scalars | `BitColumn` live prefix (`F128`), as `S₂`'s two |

*Measured* fold CPU (all `fold.*` marks): `A` 40.8 ms against clear `S₂`
4.3 ms; `P` 25.8 ms against `S` 2.8 ms.

### 3.2 What is not accumulation

*Measured*, run6.log, CPU by marks:

| | `A` − clear `S₂` | `P` − `S` | cause |
| --- | --- | --- | --- |
| total | +49.6 ms | +52.8 ms | |
| statement folds | +36.5 ms | +23.0 ms | accumulation (§3.1) |
| `region.select.preimages` | +5.0 ms, +5.4 MiB peak | +1.2 ms | `A`: the second group's query and path claims are 20 more terms (6 more claims, 12 more carried). These are the second child's verification, not accumulation: one artifact's children batch into one query step (`recursion.md` §10.4), two artifacts' do not. `P`: its child's (`A`'s) larger region. |
| `region.select.hashes` | +1.7 ms | +0.8 ms | as above |
| `level.lincheck` (setup and terminal) | +3.7 ms | +1.2 ms | more claim rows and riders, partly from joined owed claims. Not split further: unattributed. |
| `lin.pair` | +1.1 ms | +0.7 ms | the same 23 rounds (`A`) or one more (`P`), more matrices' columns |
| `level.p` (pads/clear `p`) | +1.8 ms | +1.9 ms | unattributed |
| SC consumer (`sc.*`) | about +2 ms | about +1 ms | `A`: groups for children, one more element round; `P`: an `A` child's `R` and `V` |
| χ layers, witness layer | about 0 | +9.2 ms | `P`'s child is `A`, whose verifier hashes more than `S`'s (1,603 permutations to verify `A`; §7.5) |
| `pcs.commit.encode` | about 0 | +4.6 ms | `P`'s PCS: 34 committed and 6 `L`-rows, $$ 2^{9} $$ columns, domain $$ 2^{15} $$ |
| `pcs.open.grind` | 0 | +9.3 ms | `P`'s search's grind, 16 bits (§7.5) |
| `stmt.consumers` | −1.4 ms | −0.4 ms | |
| setup peak / kept | 36.1 / 12.8 MB against 4.6 / 3.7 MB (`S₂`) | 38.3 / 12.4 MB | both roles' objects, and the SC file round trip of §2.2. Not attributed by marks. |

The mode differs in both pairs: `A` and `P` are clear, `S₂` and `S`
padded. The clear `S₂` row removes that for `A`. Nothing removes it for
`P`.

---

## 4. Findings, ranked

| # | defect | the existing tool | lines | wire | the test that proves it |
| --- | --- | --- | --- | --- | --- |
| 1 | The fold's closed path rides a bit form's column half through `ViewsBitsMle::at_row`'s evaluator, recomputing `Φ·eq(s)` (up to $$ 2^{14} $$ products) every round. *On paper* this is most of `fold.round`'s +24.8 ms (`A`) and +16.1 ms (`P`). | `Rider::power` over `rider_row_fixed`'s `PowerTable` (the lincheck's and the SC consumer's face), which `Stacked` and `OffsetLifted` already implement. Or, cheaper still, cache `powers` in the evaluator while `col[..7]` is unchanged. | about −0/+15 in `morps-sumcheck/src/fold/prove.rs` (choose the power rider when `rider_row_fixed` is `Some`), or +6 in `morps-snark/src/wiring/padded/views.rs` | none (same scalars, `sumcheck-kernels.md` §6) | `morps-snark/tests/prover_memory.rs` `family_provers_are_within_their_memory_budgets` with the `fold.round` mark, before and after; the streams' hash unchanged (the other session's byte check) |
| 2 | Two copies of the join decision. `chain::stats::owed_rows` labels by route call; `OwedPlan::of` adds `host_rows`. The census lists the stacked `V_A` as joined while the proof also folds it in a cube, which is the "unattributed" claim. | `RegionStatement::owed_plan` | about −8/+6 in `morps-snark/src/recursion/chain/stats.rs` | none; the census text pin `owed_kinds` moves (explain it) | `the_family_a_p_chain_is_proved_and_decided`: the census lists `V` in `A`'s cubes, and the outgoing count equals the listed cube objects |
| 3 | The selector change (uncommitted) rebuilds every term's factor table and a $$ 2^{13} $$ `eq` table per term after the rounds. | `FactorCalls::of` (the verifier's own factor formulas) for the scales, or one `eq_table(rs)` dotted with each factor | about −4 | none | `morps-snark/tests/prover_memory.rs`: `S₂`'s CPU back to 0.21 s with `A`'s peak at the `Preimages` mark below 20.76 MiB |
| 4 | The stacked `V_A`'s `(25, 23)` cube exists because the System step's rider binds the rounds and not the group coordinate (`sc::check`'s `n_host`). Its claims at the group coordinate cannot join. It costs a 48-round fold of 3 claims in both roles and one owed claim each. | the short sumcheck already runs a group round for `R`; the same coordinate for `V`'s riders | not estimated; a protocol change (design first, AGENTS.md §9) | **moves** (fewer round scalars, one owed claim fewer); owner's decision | the chain test's accumulator: `A (6, 9)`, `P (5, 10)` if every such claim joins |
| 5 | The SC file round trip at setup past one group: read the stacked file, split it (`split_in`, `O(G·nnz)`), emit and hash each group's one-group file whose `V`/`R` digests nothing reads, re-stack (`StackedMats::of`, a sort), emit and hash the stacked file again. | hold the stacked file's `Views` and digests as read (`StackedMats` from the read file), and per group only what the consumer reads | about −20 | none | `morps-snark/tests/prover_memory.rs`'s setup peak and keep for `A` and `P`; `morps-snark/tests/fixed_point.rs`'s family setup tests unchanged |
| 6 | `StackedMle` and `Stacked::mle_rows` write the stacked extension twice; the copies factor is `dot(eq_table, eq_table)` instead of `mle::eq_points`. | `blocks_sum` from `mle_rows`; `mle::eq_points` | about −8 | none | `a_stacks_closed_form_is_its_extension` and `distinct_blocks_are_their_dense_block_diagonal` (`morps-sumcheck/src/matrix/stack.rs`) |
| 7 | Contractions' phase-one tables hold F₂ bits as `F128` (`BitColumn::apply_eq_live`). Pre-existing at `S₂`; the family triples the count (+7.1 MiB fold-phase peak in `A`, *on paper* attributed). | `fold_bits` for a bit-valued operand (`sumcheck-kernels.md` §9) | not estimated (a fold-engine change) | none | the fold-phase peak in `morps-snark/tests/prover_memory.rs` |

Nothing found needs a new kernel or a new matrix mechanism. Findings 1,
3, 5 and 6 are uses of tools that exist. Finding 4 is the only one that
moves bytes.

---

## 5. Not checked

- No code was run. Every per-phase CPU figure is one run's probe marks,
  under load about 13–15. No profile attributes `fold.round`'s time to
  the `Φ` contraction (finding 1 is on paper).
- The selector change was still being edited, and which code
  `run9.log` measured is not recorded.
- `P`'s extra owed claim is attributed by mechanism, not by printing
  `OwedPlan`'s joins and folds by call. The digest `e4…` was not checked
  against `V_A`'s.
- The membership of each cube by dims (which objects share a cube) and
  each contraction's row count were not printed, so the +7.1 MiB is
  attributed on paper.
- No clear `S` (`K = 1`) was measured. "`P` the same as `S₁` except the
  accumulation" has no like-for-like baseline: the mode, the child's
  role and the PCS all differ.
- `level.p`'s and the lincheck setup's growth are not attributed. The
  query and path consumers' internals were not re-audited beyond "same
  function, one call a group".
- The verifier side (gates) was not re-audited beyond `StackedMle`
  adding none. `A`'s 9,137 and `P`'s 7,734 verifier multiplications are
  §7.5's.
