# The cost table, the measurement recipe, the report

## 1. The cost table (SKILL.md step 1)

Write this before any code. Put one row per sumcheck or round walk in
transcript order (commitment, statement, lincheck and level fold,
own-system zerocheck, opening). Under every fold or rider, add one sub-row
per matrix operand. `docs/family-sumcheck-audit.md` §1.1–§1.2 is a filled
example of both tables.

**Rounds**

| # | what it proves | index space ($$ \log_2 $$) | degree | walker / kernel (file, function) | tables held: elements × 16 B × rounds alive | largest single allocation | verifier mults | nearest proof: same row, same size? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | | | | | | | | same / same code, other size (say which) / **new** |

**Matrix operands** (one sub-row per matrix per fold or rider)

| row # | matrix (CART name or type) | representation (CART expression, or hand-built struct and what it composes) | claims on it: committed / clear | fold path | the trait methods that give that path, implemented on **this concrete type** | tables on that path (size) |
| --- | --- | --- | --- | --- | --- | --- |
| | | | | `Closed` / `Tables` / rider: sparse, power, closed, dense | e.g. `closed_mle` → `StackedMle`; `rider_row_fixed` → distinct blocks | none / phase one `2^a` live prefix / phase two `2^b` dense |

How to fill the path column (`morps-sumcheck/src/fold/prove.rs`,
`RoundsProver::new`; `morps-sumcheck/src/fold/rider.rs`):

- `Path::Closed` is taken when `closed_mle()` is `Some` and **no clear
  claim** reads the matrix.
- Otherwise `Path::Tables`: phase one `apply_eq_live` and phase two
  `transpose_eq_table`. No production type overrides
  `transpose_eq_table`, so phase two is dense over the column cube.
- Row riders (`Rider::rows_of`) try `rider_col_fixed`, then
  `closed_mle`, then a dense `apply_eq`.
- Column riders (`Rider::cols_of`) try `rider_row_fixed`, then
  `closed_mle`, then a dense `transpose_eq`.

`tools.md` §2 lists which faces each type implements.

**Flags**, each with its justification or design change written beside it:

| flag | the row | justification / change |
| --- | --- | --- |
| F1: an allocation of $$ 2^{20} $$ entries or more over a full index space | | |
| F2: a wrapper on `Path::Tables` sized at its own cube | | |
| F3: per-entry map, sort, search, closure or `eq_at` | | |
| F4: new kernel, round loop, accumulator, eq builder or engine variant | | raised to the owner: yes/no |
| F5: an uncounted verifier product | | |

**Totals against the reference**, the expected values written now:

| | reference | new | difference | which rows |
| --- | --- | --- | --- | --- |
| prover CPU (less the grind) | | | | |
| proof peak / step peak / setup peak / setup kept | | | | |
| proof bytes / FS blocks | | | | |
| verifier multiplications (gates) | | | | |

Get the expected CPU from `prover-cost.md`'s budget, passes × entries ×
1–5 ns plus box rows × ns per row, and say which passes the reference
already makes.

## 2. A filled row: the stacked `V_A` cube in `A`

This is what the table would have said before `Stacked::closed_mle`
existed:

| row # | matrix | representation | claims | fold path | methods on this type | tables |
| --- | --- | --- | --- | --- | --- | --- |
| 12 | stacked `V_A` at $$ (25, 23) $$ | `Stacked<OffsetLifted<ViewsBits>>` from `Stacked::of_blocks` | 3 / 0 | **Tables** | `closed_mle`: **none** (blocks have `PlacedMle`, the stack did not compose it); `apply_eq_live`: **default** | phase one: `Stacked::apply_eq` over $$ 2^{25} $$ (512 MiB) plus each block's `OffsetLifted::apply_eq` resized to $$ 2^{25} $$, then trimmed to 219,367 live entries; phase two $$ 2^{23} $$ dense (128 MiB) alive for 23 rounds |

Flags F1 and F2 both fire on this row, and either would have stopped the
build. The fix composes existing faces: `StackedMle` over the blocks'
`PlacedMle`, so the path becomes `Closed` with no table. The same row in
the reference (clear `S₂`) has no such cube, so the row is **new**, and
it is accumulation.

## 3. The measurement recipe (SKILL.md step 5)

**Conditions.**

- Use `--profile check-release`, the meter's one-thread pool (or
  `RAYON_NUM_THREADS=1`, exported), and the pinned seeds (`proof_seed`).
- Make three runs. Byte figures must be identical across runs; CPU is a
  range.
- Record `uptime` before and after. Compare CPU, not wall.
- Take the baseline in the **same run, first**.

**a. Prover and memory beside the reference.**
`morps-snark/tests/prover_memory.rs` has one test,
`s2_prover_is_within_its_memory_budget`, because its counting allocator
is process-wide. It already prints `S`, clear `S₂`, `A` and `P` through
`baseline::<K, M>` and `family_provers_are_within_their_memory_budgets`.

1. Add the new proof as one more call there: keygen through its cache, a
   first proof, then `proof_meter::single_threaded(3, setup, step)` and
   the `timed` line.
2. Record its budget once it is final (`prover-cost.md` §8).
3. Run it:

```text
uptime; cargo test -p morps-snark --profile check-release --test prover_memory -- --nocapture 2>&1 | tee <scratch>/run1.log; uptime
```

**b. The phase table.** `morps_core::probe::install` takes one handler
per process, and this binary installs `proof_meter::on_mark`. For a phase
table, install a scratch handler that calls both
`proof_meter::on_mark(l)` and `morps_core::testing::meter::on_mark(l)`.
Then:

1. Call `meter::take_rows()` before the runs to clear it, and again after
   them.
2. Sum each `Row` (`name`, `peak`, `end`, `secs`, `cpu`) by name over the
   runs.
3. Subtract the proof's base (`Stages::proof.base`) from `peak` to get
   "above the proof's start".

Do this once for the reference and once for the new proof, and line the
two tables up by name. Do not commit the handler. For `S` and `S₂` alone,
`cargo run -p morps-snark --profile check-release --example mem_phases -- level 2`
prints the coarse table (`MEM_PHASES_ALL=1` prints every mark).

**c. Who allocated the peak: no shared tool exists.** The recipe that
found the 1.08 GB:

1. In the scratch copy of `prover_memory.rs`, wrap `meter::Counting` in a
   `GlobalAlloc` that forwards every call.
2. On `alloc` and `realloc` of 32 MiB or more, print the size,
   `meter::live()` and `std::backtrace::Backtrace::force_capture()`.
3. Guard the print with a `const`-initialised thread-local
   `Cell<bool>`, so the backtrace's own allocations do not recurse.

The figures of a traced run are not budget figures. The backtrace names
the face. The 1.08 GB trace read
`Stacked::apply_eq_live → Stacked::apply_eq → vec![F128::ZERO; 2^25]`
under `RoundsProver::new`.

**d. "No byte moved", proved.**

1. In the step closure, hash `p.proof().stream` and `p.proof().deferred`
   (`ProofFile`, `morps-artifact/src/file.rs`) and print the hash with the
   length.
2. Run once with the old path forced (a scratch edit, for example a face
   returning `None`) and once with the new.
3. The hashes must be equal.

On fixture levels, `cmp` the written proof files (`prover-cost.md` §7).
The pins prove the wire format; the hash proves this proof.

**e. Master, like for like.**

1. Make a clean copy of master in the scratchpad (`git worktree add
   <scratch>/master master`, or `git archive master | tar -x -C …`).
2. Copy in only the scratch harness function, as the investigation did
   with a `tmp_measure` printing CPU, setup peak, kept bytes, step peak,
   proof peak and stream bytes per run.
3. Run the same command at the same conditions.

No existing proof may be worse in any figure. A rise past 256 KiB or
1 ms is attributed, or it is fixed.

**f. Gates.** Run `s_census_is_pinned` and `s2_census_is_pinned`
(`--test fixed_point -- <name>`) and `morps_core::audit::audit(tape).muls`
on the new verifier's tape, before and after.

## 4. The report (SKILL.md step 6)

```text
Conditions: profile, threads, seeds, runs, uptime before/after, commit (and master's).

| proof | CPU (less grind) | grind | proof peak | step peak | setup peak | kept | proof B | gates |
| reference | ... |
| new       | ... |
| master S / S₂ / ... (every existing proof the change can touch) | ... |

Attribution, new against reference (every difference > 1 ms or 256 KiB):
| phase mark | Δ CPU | Δ peak | cause | class: inherent / avoidable / not the new part |

Against master: each existing proof's figures, equal or lower; any rise named.
Engine-level code touched: none | <file, function, the raise that approved it>.
Raised, not built: <option, cost, why it is the owner's call>.
Pins moved: <pin, why> | none (stream hashes equal old/new).
Not checked: <what>; measured / modelled / on paper for each figure.
```
