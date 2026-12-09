# Tool map: "I need X → use Y, not a new Z"

Each line names the existing function and the doc section that specifies
it. Paths are crate-relative to the worktree root. If a need is not listed
here, read `docs/sumcheck-kernels.md` §9 next. If neither covers it, the
need goes on the raise list (SKILL.md step 3).

## 1. Rounds, kernels, eq tables

| I need | use | not |
| --- | --- | --- |
| to drive a round walk, prover and verifier | `Sink::sum_rounds` / `eq_rounds` / `clear_sum_rounds` / `eq_rounds_wide` (`morps-core/src/channel.rs`), `phased_sum_rounds` and `run_phase` with a protocol label; their `sym::Source` mirrors (`morps-core/src/sym.rs`). Kernel doc §1, "The walkers" | a hand-written recovery or round loop (`AGENTS.md` §2) |
| an integrand with an `eq(τ, ·)` factor | `eq_rounds` (the eq-stripped round, kernel doc §1), so no eq prefix reaches the terminal | `sum_rounds` with the eq multiplied in |
| a product of two dense tables | `sumcheck::DensePair` with `sumcheck::prove_rounds`; many in one message: `sumcheck::product_rounds`; the verifier: `sumcheck::run_rounds` (`morps-sumcheck/src/sumcheck.rs`). Kernel doc §2 | a loop over `pair_sums` of your own |
| a new round shape (other terms or degree), top bit first | implement `kernels::Summand<T, D>` and call `kernels::round_sums` / `kernels::round_pass` (`morps-core/src/kernels.rs`). Kernel doc §2, the implementor table | a new pass over the tables. Whether a new `Summand` is "new kernel code" is a judgment: one in the style of `RoundTerms` or `Cubic` is fine; one that needs its own loop is a raise |
| low bit first | `sumcheck::pair_sums_low`, `sumcheck::fold_low_and_pair_sums`, `mle::fold_low_in_place`; a zeroizer as `mle::EqSuffix`. Kernel doc §2, §3 | mixing orders inside one family |
| an eq-stripped degree-1 stream over a dense table | `fold::StrippedStream` (`morps-sumcheck/src/fold/table.rs`). Kernel doc §6 | a dense eq table beside the table |
| an eq table | `morps_field::eq_table` (prover), `mle::eq_table_in` (any `Arith`: the verifier, by doubling), `morps_field::eq_table_scaled`, `mle::eq_table_bound_order`; one entry: `mle::eq_points` / `eq_at`. Kernel doc §3 | an entry-by-entry $$ k $$-fold product: $$ n \log n $$ gates where doubling pays $$ n $$ (`AGENTS.md` §7) |
| eq at a point with Boolean coordinates | `mle::eq_scatter`, `mle::eq_dot` (support only) | a full table |
| a weight over a cube of more than 12 variables | `SplitEq` (`morps-field/src/split_eq.rs`): `at`, `runs`, `dot_sorted`, `split_low`. Kernel doc §3, "The √-split" | `eq_table` over $$ 2^{19} $$ for a few thousand rows (`prover-cost.md` §5) |
| many eq terms on one matrix | `eqmat::EqSum` (`morps-sumcheck/src/eqmat.rs`): one transpose for all terms | one transpose per term |
| batching weights | `mle::tensor_weights` | fresh challenges per member |
| sums of products | `morps_field::kernels::Acc256`, reduce once | reducing per term |
| a product by one element over a run | `morps_field::kernels::{axpy, fold_halves, eq_double}` (NEON and software-table paths) | a plain loop of `*` |
| a bit-valued operand | `mle::fold_bits`, `mle::fold_words`; against packed words: `bytetab::ByteTables` + `reduce_word` / `reduce_row5` / `contract_lanes`; too large to hold: `stream::StreamPair` over `matrix::Lanes`. Kernel doc §4, §5 | lifting bits to `F128` tables (today's `BitColumn` does this, and finding 7 of the family audit prices it) |
| a parallel region | `par::min_len` / `par::worth` against `par::TASK_NS` (`morps-field/src/par.rs`). Kernel doc §9 | an unconditional `par_iter` |
| a prover-side honesty check | `honest_assert!` when it is true only for a true statement, otherwise `debug_assert!` (`AGENTS.md` §6) | `assert!` on proof data |

## 2. Matrices and the fold engine

| I need | use | not |
| --- | --- | --- |
| a claim on a fixed matrix | fold it (`fold::prove_grouped` on a `fold::Schedule`) or ride it on a sumcheck that already walks the matrix (`fold::Rider`). `matrix-folding.md` §3, §13; kernel doc §9 | a sumcheck of its own |
| a matrix the prover reads | a `FoldMatrixProver` (`morps-sumcheck/src/matrix/mod.rs`). Default: the file-generic `matrix::CartFold` (`matrix-folding.md` §6) | an entry list with its own loops |
| an explicit sparse matrix | `matrix::WeightedRows` (`morps-sumcheck/src/matrix/sparse.rs`), its index types `ReadColumns`, `Coefs`. `prover-cost.md` §3; kernel doc §6, "One sparse matrix" | a parallel tuple list beside it |
| a smaller matrix in a bigger cube | `matrix::OffsetLifted` (low corner or aligned column offset); for the lincheck `matrix::LinLift`. `matrix-folding.md` §6, "Placement" | a resized copy |
| `K` copies or distinct blocks on a diagonal | `matrix::Stacked::new` / `Stacked::of_blocks` (`morps-sumcheck/src/matrix/stack.rs`). `recursion.md` §10.2; `stacked-groups.md` §13 | a new stack type |
| a closed form for a structured matrix | `ClosedMle` (`mle`, `at_row`, `at_col`), composing the blocks' forms. Patterns: `PlacedMle` (`morps-sumcheck/src/matrix/lift.rs`), `StackedMle` (`stack.rs`), `ViewsBitsMle` (`morps-snark/src/wiring/padded/views.rs`), CART's `Matrix::affine_mle` behind `DenseFold` (`morps-iop/src/keccak/dense.rs`) | re-deriving a block's closed form |
| a bit form `M·(I⊗Φ)` | `matrix::FrobeniusExpanded`; its column half for a rider: `rider_row_fixed` → `PowerTable` → `Rider::power`; for the lincheck: `Lanes::power`. Kernel doc §5, §6 | 128 bit-form entries per element (`prover-cost.md` §2) |
| a row half riding a host | `Rider::rows_of` (sparse via `rider_col_fixed`, else closed, else dense), `Rider::sparse_presorted` when the rows already come in host order | a table over the host's whole cube |
| a column half riding the lincheck | `Rider::cols_of` (power via `rider_row_fixed`, else closed, else dense); `linrows::prove_streamed_with_riders` | — |
| two committed claims at one point on one host | `fold::RiderPair`, `ride_paired`, `ride_check_paired`. `matrix-folding.md` §13.14 | batching committed claims (never) |
| an owed claim's route or cube | `owed::OwedPlan::of` through `RegionStatement::owed_plan` (`morps-snark/src/recursion/owed.rs`, `selector.rs`). `recursion.md` §4.3, §4.4 | a second classification (`chain::stats::owed_rows` is one, and it drifted) |

**Which faces each production type implements at HEAD** (`dca364210`;
check again before relying on this). A face that is missing falls back
to the trait default, which is dense over the type's whole cube.

| type | `closed_mle` | `apply_eq_live` | `rider_col_fixed` | `rider_row_fixed` | other overrides |
| --- | --- | --- | --- | --- | --- |
| `OffsetLifted` | yes (`PlacedMle`) | yes | yes | yes | `apply_eq`, `transpose_eq`, `placement`, `mle_rows` |
| `Stacked` | yes (`StackedMle`, when every block has one) | **no**: the default trims `Stacked::apply_eq` over the full row cube | at child 0 only | yes (copies and distinct blocks) | `apply_eq`, `transpose_eq`, `placement`, `diagonal`, `mle_rows` |
| `ViewsBits` | yes (`ViewsBitsMle`) | no | yes | yes | `apply_eq`, `transpose_eq`, `mle_rows` |
| `Views` | no | no | no | no | `apply_eq` |
| `WeightedRows` (incl. `level.system`) | no | no | no | no | `apply_eq` |
| `BitColumn` | no | yes | no | no | — |
| `DenseFold` (`keccak.x_gather`) | yes (CART affine walk) | no | no | no | — |
| `FrobeniusExpanded` | no | no | no | no | `apply_eq`, `transpose_eq`, `mle_rows` |
| `KeccakMap`, `CartFold`, `DenseMatrix` | no | no | no | no | `CartFold`: `transpose_eq` |

No production type overrides `transpose_eq_table`. A matrix on
`Path::Tables` therefore always holds a dense phase-two table over its
whole column cube. **A `Stacked` matrix that a clear claim reads still
takes `Path::Tables` and builds both cubes.** `StackedMle` saves only
committed-only folds.

## 3. Measurement and evidence

| I need | use |
| --- | --- |
| prover CPU and peaks beside a baseline | `morps-snark/tests/prover_memory.rs` (one test, `s2_prover_is_within_its_memory_budget`; `baseline::<K, M>`; `RECORDED*` budgets, `HEADROOM` 256 KiB) over `proof_meter::single_threaded` / `assert_budget` (`morps-snark/tests/proof_meter.rs`); the family's and the application-shaped one's in the same test: `family_provers_are_within_their_memory_budgets` (`{A, P}`) and `synthetic_provers_are_within_their_memory_budgets` (`RECORDED_SYNTHETIC_{A,P}`, the synthetic family, `recursion::app::synthetic`). `prover-cost.md` §8 |
| a phase table | `morps_core::probe::{install, mark}` + `morps_core::testing::meter::{on_mark, take_rows}`; for `S`/`S₂`: `cargo run -p morps-snark --example mem_phases -- level 2` (or `fixed 2`, `setup 2`). `prover-cost.md` §1 |
| the scoreboard | `mem_phases score K APP DIR` (`prove.less_grind`, `prove.grind`). `code-map.md` §4 |
| verifier gates | `morps_core::audit::{audit, audit_with_calls}` (`.muls`); the pinned census `s_census_is_pinned`, `s2_census_is_pinned` (`morps-snark/tests/fixed_point.rs`) |
| proof bytes | the proof's stream length, and the `fixed_point` pins (`s_proofs_are_pinned`) |
| negative tests | `morps_core::testing::tamper::{record, sweep, lie_sweep, Cells, Plan}`, inside `morps_core::honesty::dishonest` for lies. `CONTRIBUTING.md`, "Negative tests" |
| a second implementation checked against the first | the engine's dense reference (`matrix::dense_mle`; for example `a_stacks_closed_form_is_its_extension`, `distinct_blocks_are_their_dense_block_diagonal`); `matrix-catalog.md` §5 for matrices |
| an allocation tracer, a stream hash, a master baseline | **no shared tool exists.** Recipes: `cost-table.md` §3 |

## 4. Measured negatives (do not retry without new evidence)

- **Host riders in the fold engine for a stacked bit form**
  (`Rider::rows_of` / `cols_of`: sparse rows plus the power form, instead
  of the closed rider). Tried 2026-11-28 on `A`. Bytes were identical,
  but `A`'s peak rose 2.1 MB and CPU fell only 2 ms: the sparse tables do
  not shrink until the late rounds. It was reverted, and a power-weights
  cache in `ViewsBitsMle::at_row` was kept instead (−4 ms `A`, −6 ms `P`).
  `docs/family-sumcheck-audit.md` finding 1 still recommends the reverted
  option; the commit `dca364210` and its scratch notes supersede it.
- **A CART `Sum`/`Kron`/`Outer` expression for the stacked `V`.** On
  paper it moves every family pin, makes the decider dearer and still
  needs a prover closed form (`family-sumcheck-audit.md` §2.2 (iv)).
