# Sumcheck kernels

**Status:** normative spec: the prover-side kernel layer every sumcheck
in the workspace runs on. It covers the round updates, the product and
fold kernels, the binary tricks, the streamed backend, the fold engine's
tables, the Keccak χ prover and the PCS opening's passes. A protocol doc
states what a sumcheck proves and points here for how the prover computes
it. The code follows it: `morps_core::{round, sumcheck, mle, kernels,
bytetab, stream, eqmat, fold, linrows}`, `morps_field::{cmul, f2map, kernels, split_eq}`,
`morps_iop::keccak::prover`, `morps_pcs::ligero::{protocol, fast}` and
`morps_iop::lookup_encode`.

Every kernel here changes cost and memory only. A kernel's messages are
the dense definition's, field element for field element, and each fast
path is differentially tested against a plain reference: `DensePair`
against `StreamPair`, `fold_bits` against a lift-and-fold, the NEON loops
against their portable scalar twins.

**Conventions.** The field is `F128`, characteristic 2, so `+` is XOR and
`(1 + a)·v = v + a·v`. Tables are indexed LSB-first: entry `j` of a table
over `n` variables sits at the point whose coordinate `k` is bit `k` of
`j` ([`design.md`](design.md) §3, "Bit order"). A **run** is a slice of
consecutive entries. `ν` is a sumcheck's variable count and `ℓ` the number
of its first rounds a kernel treats specially: the trit-phase depth of a χ
layer (§7) or the lane-round count of `StreamPair` (§5).

## 1. The round abstraction

A round's message is a univariate with one coefficient dropped. The
verifier recovers it from the running claim `σ`, so the round's sum
identity holds by construction and no per-round check is emitted.
`morps_core::round` holds the two recoveries as pure functions over
`Arith`: the verifier runs them to advance, and the prover runs the same
function to assert it advanced the same way.

**`eq_round`: the eq-stripped round.** The integrand carries an eq factor,
so the message is

$$ s(X) = \mathrm{eq}(\tau, X)\, q(X), $$

and the wire carries `q₁ … q_d` (`q`, not `s`). The claim tracked is
`q(r)`:

$$ q_0 = \sigma + \tau \sum_{j \ge 1} q_j, \qquad \sigma' = q(r). $$

The incoming claim reaches the outgoing one with coefficient one, so no
eq prefix accumulates and no terminal carries one. `eq_round_claim` is the
verifier's form: at `d = 1` it is the one-multiplication update

$$ \sigma' = \sigma + (\tau + r)\, q_1, $$

which is also the fold's committed-stream step `σ + (α + β)·f`
(`fold::rider_step`).

**`sum_round`: the sum-recovery round.** The wire carries `c₀, c₂ … c_d`,
and `c₁` comes from `σ = m(0) + m(1)`:

$$ c_1 = \sigma + \sum_{j \ge 2} c_j, \qquad \sigma' = m(r). $$

Here the incoming claim reaches the outgoing one with coefficient `r`. A
two-coefficient wire `(c₀, c₂)` is `channel::RoundPair`.

**`MAX_COEFFS = 4`.** The largest message any protocol sends is a cubic:
the χ bracket's degree 2 times the linear weight `P` (`DenseTail`), and the
Hadamard rows' `w·(A·B + C)` (`GateRound`).

**The walkers.** The usual driver of a run is `Sink::eq_rounds` or
`Sink::sum_rounds` (`clear_sum_rounds` for a message sent in the clear)
on the prover, and their `sym::Source` mirrors on the verifier. Each
applies `round::Update` per round, debug-asserts the prover's dropped
coefficient against the recovery, and returns the challenges as a
`mle::Bound`. `sumcheck::product_rounds` (and its one-pair case
`prove_rounds`) and `run_rounds` run on them with the caller's label. A loop that runs its own rounds (the χ layers'
lookahead tail, the Ligero row rounds) calls the same round functions and
makes the same assertion.

**`Bound`: a schedule, not a point.** Entry `i` of a `Bound` is round
`i`'s challenge. Which coordinate that round bound is the engine's
convention, so a consumer names it once: `into_point_top_first` (round `i`
of `n` bound coordinate `n−1−i`: the schedule reversed) or
`into_point_low_first` (round `i` bound coordinate `i`: the schedule
itself). Schedule kernels (`fold_bits`, `eq_table_bound_order`, the Keccak
layout's `coords_from_bound`) take `Bound::as_bound` directly.

**Binding order by engine.** Naming is LSB-first everywhere. Binding order
is per engine and moves only where each challenge lands in the point:

| engine | binds | the point |
| --- | --- | --- |
| `morps_sumcheck::sumcheck` (`DensePair`, `StreamPair`), `linrows` | top bit first (`fold_top`) | `point[ν−1−i]` is round `i`'s challenge |
| `morps_sumcheck::fold` | the row block, then the column block, each top bit first | `(ρ_rows, ρ_cols)` filled from the end |
| `morps_sumcheck::hadamard` | the row bits top bit first, then the child's (the low coordinates) | `hadamard::landing` |
| Ligero row sumcheck and column rounds (`ligero::protocol`) | top row bit first, then top column bit first | the row point and `ξ` are the challenges reversed |
| `morps_iop::keccak::region::{select, split}` (`sumcheck::product_rounds`) | top instance bit first | `into_point_top_first` |
| the SC consumer's short sumcheck (`morps_snark::recursion::sc`) | the host order `short_order`: the seven bit coordinates top first, then the element coordinates top first | mapped back through `short_order` |
| Keccak χ layers (output and interior) | instance bits low bit first, then `z` and `y` top bit first; `x` never bound | `layout::chi_point` |
| Keccak witness layer | instance bits top bit first, then `z`, `y`, `x`, each top bit first (`witness_round_order`) | `layout::witness_point` |
| `morps_iop::lookup_encode` (outer, query axis, steering, column fold) | low bit first (`fold_low_in_place`) | `into_point_low_first` |

The χ layers' low-first order is a storage choice, not a second kernel.
Each χ table holds instance `h` at `h` bit-reversed
(`layout::chi_position`) and is folded top bit first like every other
table. The first `k` rounds therefore fold runs of `2^k` consecutive
instances (§7).

## 2. Product rounds

Most rounds are a degree-2 product of two multilinear tables,

$$ S = \sum_b f(b)\, g(b), $$

bound top bit first. With the tables split `lo‖hi` at the top variable,
the round's two sent coefficients are

$$ c_0 = \sum_j f_{\mathrm{lo}}[j]\, g_{\mathrm{lo}}[j], \qquad c_2 = \sum_j \bigl(f_{\mathrm{lo}}[j] + f_{\mathrm{hi}}[j]\bigr)\bigl(g_{\mathrm{lo}}[j] + g_{\mathrm{hi}}[j]\bigr), $$

and `c₁` is `sum_round`'s.

**The seam: `PairSource`.** `morps_sumcheck::sumcheck::PairSource` is the
prover's view of one product stream: `nu`, `message` (this round's
`[c₀, c₂]`), `fold` (bind the top variable), `terminal` (`(f̃(ρ), g̃(ρ))`)
and `second` (the witness side's table at the current binding).
`product_rounds` drives a list of sources summed into one message through
a sink (`pairs_message`, `fold_pairs`), `prove_rounds` is its one-pair
case, and `run_rounds` is the verifier, generic over the value domain. There are two sources:

- `DensePair`, two dense tables. Its first message is `round_sums`. Each
  `fold` is a `round_pass`, which binds both tables and computes the next
  round's message in the same pass, held until `message` asks for it.
- `stream::StreamPair`, the streamed backend (§5).

**The round kernels: `Summand`, `round_sums`, `round_pass`.** A round over
`T` tables bound top bit first reads each table's two halves and adds `D`
sums. `kernels::Summand<T, D>` names those terms: its `add(start, lo, hi,
acc)` adds the terms of the pairs `start ..` into `D` `Acc256`
accumulators. On top of it:

- `kernels::round_sums(n, tables, s)` gives the round's `D` sums over the
  tables' current halves, cut into `PAR_CHUNK`-pair tasks when `par_cut`
  says so: at least two tasks' worth, and enough work to pay for the cut
  (`par::worth`, about 32k pairs; §9).
  Task sums XOR to the serial sum, so the cut never changes a message.
- `kernels::round_pass(n, tables, r, s)` binds the top variable of every
  table at `r` (`fold_halves`) and returns the next round's sums over the
  halved tables in one pass. It works a block of `FUSE_BLOCK` pairs at a
  time: each block of both new quarters is folded and then summed while
  it is in L1. `DensePair` and `fold::StrippedStream` (§6) call it.
- Both take the tables on an index space of `n` entries, each stored to
  one prefix `len ≤ n` and zero past it (the box is an index space). A
  pair whose high entry is past `len` reads it from the static
  `kernels::ZEROS`, the pairs past `len` are skipped (a `Summand` adds
  nothing on zero entries), and a bind leaves the tables stored to
  `min(len, n/2)`, an entry whose high half is past `len` folded to
  `(1 + r)·lo`. A dense table is the case `len = n`. The `Summand` `()`
  adds nothing, so its `round_pass` only binds.

A new round shape implements `Summand` rather than writing its own loop.
The current implementors:

| summand | tables | sums |
| --- | --- | --- |
| `sumcheck`'s `PairTerms` | `[f, g]` | the degree-2 pair `[c₀, c₂]` |
| `hadamard`'s `RoundTerms` | `[w, A, B, C]` | the degree-3 `[c₀, c₂, c₃]` of `Σ w·(A·B + C)` |
| `matrix`'s `Zeroizer` | `[T]` | the committed claim's scalar `Σ z·(T_lo + T_hi)` (§6) |
| `system`'s `Cubic` | `[t₀, t₁, t₂]` | phase one's degree-3 `[c₀, c₁, c₂, c₃]` of `Σ t₀·t₁·t₂` |
| `system`'s `Quadratic` | `[M_g, u]` | phase two's degree-2 `[c₀, c₁, c₂]` |

**The degree-2 pair: `pair_sums`.** For the common two-table product with
its own loop, `sumcheck::pair_sums(f₀, f₁, g₀, g₁)` computes the two sums
over matching chunks of the four half-tables into `Acc256`s, reduced once.
`pair_sums_par` cuts it into `PAR_CHUNK` tasks under `par_cut`. Its
low-first twin is `sumcheck::pair_sums_low(f, g)` over adjacent pairs
`(2j, 2j+1)`, and `sumcheck::fold_low_and_pair_sums(f, g, r)` binds the
low variable of both tables in place and returns the next round's
`pair_sums_low` in the same pass.

**`Acc256`.** This is the deferred-reduction accumulator for
`Σ a_i·b_i`. `mac` XOR-accumulates the unreduced 256-bit carry-less
product, and `reduce` runs once at the end; reduction commutes with XOR.
On aarch64 with the crypto extension the accumulator is two NEON registers
and `mac` is a schoolbook PMULL product. Elsewhere it is
`morps_field::F256Unreduced`. Every sum of products in a round loop uses
it: the summands above, the fold's sparse and live tables and riders
(§6), the χ layers' dense rounds (§7), the opening's `ū` pass (§8).

**The product loops by engine.**

- `morps_sumcheck::hadamard::Prover` (`Prover::direct`): it holds each
  child's `[A, B, C]` over its own rows and `μ` as its factors
  `children[c]·rows[j]`, never the stacked product, the row tables stored
  to one prefix of the rows (the SC consumer's live rows,
  [recursion.md](recursion.md) §3.4). When the rows' high half is the
  same in every child (an application's rows), `Prover::halves` holds it
  once beside each child's low half: the first round is `RoundTerms` over
  the two halves' prefixes, and its bind folds the high half into each
  child's low one, leaving the tables below. Through the row rounds
  `round` is each child's `round_sums` over `[rows, A_c, B_c, C_c]` with
  `RoundTerms`, weighted by `children[c]` (every term is linear in the
  weight); once the row bits are bound, the `K` children's landed rows and
  `μ` over them run the same `round_sums`. A pair's terms use the
  Karatsuba identity

  $$ v_1 = A_0 d_B + d_A B_0 + d_C = A_1 B_1 + A_0 B_0 + d_A d_B + d_C, $$

  `d = lo + hi`, so a pair costs three reduced products, and its four
  products by `w` go into the accumulators unreduced. `bind` folds `rows`
  once (`round_pass` with `()`), then each child's three tables by
  `round_pass`, which leaves the next round's sums. A vector's stripped rider (`hadamard::Stripped`) is
  held by its support: the block's eq tables over each prefix of its
  point, `2^{L+1}` entries, read on its child's tables at the block's
  rows.
- `morps_sumcheck::sumcheck::product_rounds`: many `DensePair`s summed
  into one message (the selector's claims, the split's one pair).
  Each pair's message is its own `round_sums` or the sums its last
  `round_pass` left, and the pairs run in parallel when their entries are
  worth a task (`par::min_len`).
- `morps_snark::recursion::sc`: the short sumcheck's seven bit rounds run
  `pair_sums` row by row over `Φ` and the bit-contracted weight, and both
  fold with `fold_rows`. The `ũ` stream is a `fold::StrippedStream` (§6).
- `morps_iop::keccak::prover::witness_layer`: the restated claims' product
  (`RestatedProduct`) runs as `DensePair`s through `pairs_message` and
  `fold_pairs`, one per claim over the instance axis and then one over
  the block's cells. Its `product_round`
  is the test-only dense reference the streamed product is checked
  against. The χ and witness layers' dense cell rounds are their own
  `Acc256` loops over the block, with `P` folding alongside (§7).
- `morps_pcs::ligero::protocol::open`: the row rounds fuse each fold with
  the next round's sums column by column (§8.1); the column rounds are
  `pair_sums` and `fold_top`.
- `morps_iop::lookup_encode` binds low first, over pairs `(2j, 2j+1)`, on
  the low-first kernels of §3 in all of its loops:
  - the outer phase is `pair_sums_low`, then `fold_low_and_pair_sums`
    each later round;
  - the query-axis sumcheck (`query::prove`, through `eq_rounds_wide`)
    folds its factor tables by `fold_low_in_place`, holds its zeroizer as
    an `EqSuffix`, and builds each pair's round polynomial a factor at a
    time from the factors' lines;
  - the eq-stripped streams (the column fold of `cols`, `steering`) fold
    their tables by `fold_low_in_place` and hold their zeroizer as an
    `EqSuffix`.

## 3. Folding and eq tables

**Folds.** Binding a variable to `r` replaces each pair `(v₀, v₁)` by

$$ v_0 + r\,(v_0 + v_1). $$

- `mle::fold_top` binds the top variable in place, pairing `t[j]` with
  `t[h + j]` and halving the table. `fold_top_par` is the same cut into
  tasks: `kernels::round_pass` with the `Summand` `()` (§2).
- `mle::fold_low` binds variable 0, pairing `(2j, 2j+1)` into a new
  table. `mle::fold_low_in_place` does the same in one buffer, entry `j`
  written after `2j` and `2j+1` are read, with `r` held in registers as in
  `fold_halves`. The lookup-encode family folds with it.
- `mle::fold_rows` runs `fold_top` on each `m`-entry row: it binds the top
  variable of a low block inside every row.
- `mle::eval_mle` evaluates by `fold_low`, one coordinate at a time. It is
  the reference evaluator for tests.

**Products by one element over a run: `morps_field::kernels`.** Three loops multiply a
run by one fixed element, and every fold and eq table goes through them:

- `fold_halves(lo, hi, r)`: `lo[j] ← lo[j] + r·(lo[j] + hi[j])`, the loop
  of `fold_top`, callable chunk by chunk;
- `eq_double(a, lo, hi)`: `hi[j] ← a·lo[j]; lo[j] ← lo[j] + hi[j]`, one
  doubling step of an eq table;
- `axpy(out, c, src)`: `out[i] += c·src[i]`, a scaled add.

On aarch64 with the crypto extension each loop holds the element as a
`morps_field::neon::MulBy`. That type precomputes `s = t·x^64`, so one
product is four independent PMULLs and one reduction PMULL. The loop runs
four indices an iteration so consecutive products overlap. On a target
with no carry-less multiply (`morps_field::cmul::SOFTWARE`, wasm among
them), the loop takes its product from `morps_field::by_constant!` by
the run's length: `cmul::MulByBytes`, the byte tables of §4.1, from
`cmul::MIN_RUN_BYTES`; `cmul::MulBy`, the nibble tables, from
`cmul::MIN_RUN`. A shorter run, and x86_64 with PCLMULQDQ, takes the plain
product, which in wasm with `simd128` is the vector kernel
(`morps_field::gf2_128`'s `wasm`: the software product's multiplies with
holes, two an `i64x2.extmul` instruction). A hot loop that is none of the three uses the plain `*`.

**Eq tables.** The definition is

$$ \mathrm{eq}(p, j) = \prod_k \bigl(j_k\ ?\ p_k : 1 + p_k\bigr). $$

- `morps_field::eq_table(p)` builds the
  whole table in place by doubling, one `eq_double` step a coordinate: one
  multiplication an entry. A step above `EQ_PAR_MIN` entries is split
  across cores.
- `mle::eq_table_in(p)` builds the same table over any `Arith`, one
  multiplication an entry. In a generic or traced domain it is the only
  way to build a tensor: writing each entry as its own `k`-fold product
  pays `n·log n` gates where this pays `n`.
- `mle::eq_table_bound_order(rs)` is `eq_table` of a binding-order
  schedule, the challenges reversed. Kernels that split an index as
  `slab ‖ suffix` use it as the slab table (`fold_bits`, the stream's
  prefix), and so does the PCS for its row-fold coefficients.
- `mle::eq_at` and `mle::eq_points` give one entry, or `eq(a, b)`, in any
  ring.
- `mle::eq_scatter(point, scale, acc)` and `mle::eq_dot(point, v)` work
  over the point's **support**. Coordinates that are exactly `0` or `1`
  fix a base index, and only the free ones are enumerated: a claim at a
  slice point costs its free coordinates. When the free coordinates are
  the low ones the support is one contiguous run.
- `morps_field::eq_table_scaled(p, s)` is `s·eq_table(p)`, seeded at `t[0] = s`,
  so the scale costs nothing per entry. The opening's field tensors are
  built with it (§8.2).
- `mle::EqSuffix` is the zeroizer table of a low-first eq-stripped
  stream: `table()` is `eq_table(point[i..])` after `i` calls of
  `advance()`. Since `eq(β₀, 0) + eq(β₀, 1) = 1`, dropping the low
  coordinate is the pair sum `t[j] ← t[2j] + t[2j+1]`, so the per-round
  tables cost one `eq_table` and additions.
- `mle::tensor_weights(μ, n)` gives the batching weights
  `eq(μ, bits(j))` at `ℓ = ⌈log₂ n⌉` squeezed coordinates: `eq_table_in`.
  Its soundness argument is in its doc comment.

**The √-split.** A weight `Σ_i s_i·eq(p_i, ·)` over a large cube is never
built as a table. Each term factors at the middle coordinate,

$$ \mathrm{eq}(p, r) = \mathrm{eq}(p_{\mathrm{lo}}, r_{\mathrm{lo}})\cdot \mathrm{eq}(p_{\mathrm{hi}}, r_{\mathrm{hi}}), $$

so it is held as two tables of `2^{n/2}` entries and an entry costs one
multiplication a term. The type is `morps_field::split_eq::SplitEq`: `at(x)` is
`lo[x & mask]·hi[x >> lo_bits]`; `runs(range)` cuts a range of
consecutive indices at the high half's boundaries and yields each run's
low slice and high factor, the one run walk; `dot_sorted` sums a sparse
vector with ascending indices, the high factor once a run; `sum_top`
sums out the top coordinate, of `hi` while it has one, then of `lo`.
Its users:

- `matrix::RowWeight::Split`: the streamed lincheck's row weight over a
  matrix's rows (`SplitRows::of`, from `SPLIT_ROWS_MIN = 12` row variables
  up), one `SplitEq` a term. `RowWeight::add_range` walks a block by
  `runs`, one `axpy` a run, and `SplitEq::split_low` cuts a term at a
  lane's six low coordinates (§5). A smaller row space stays
  `RowWeight::Dense`.
- `matrix`'s `Zeroizer::Split`, the committed claims' zeroizers (§6).
- the views matrix's evaluations (`wiring::padded::views`) and
  `PowerTable::mle`, by `dot_sorted`; the decider's sparse matrix forms
  (`morps_decider::leaf`), by `at`.

## 4. Binary tricks

The witness is bits, and a table of bits folded at field challenges is a
subset sum. Three kernels turn that into lookups and additions.

### 4.1 Subset sums by table

An F₂-linear map `φ` from bits into `F128` is fixed by the images of the
basis bits. The input is cut into chunks of `k` bits, and each chunk gets
a table of the `2^k` subset sums of its `k` images. Applying `φ` is then
one lookup a chunk plus XORs. A table is filled by doubling: the entries
whose top bit is `b` are the entries below them plus image `b`
(`morps_field::f2map::fill_byte_table`). Two properties hold for every
instance:

- a table is worth building only when it is applied often enough to repay
  the `2^k` additions;
- the lookup index is the input, so a table kernel is **not constant-time
  in its input**. The software product it replaces is.

**The shared kernels: `morps_core::bytetab`.** The common case is a
dense weight `w` read against bits packed 64 to a word,

$$ \sum_t w(t)\, \mathrm{bit}(t). $$

`ByteTables` holds, for each listed 64-cell word of `w` and each of its
eight bytes, the 256 subset sums of the byte's cells; `fill` rewrites the
set in place for a new weight. On top of it:

- `reduce_word(b, luts, base)`: one word's sum, eight lookups;
- `reduce_row5(b, luts, base)`: five words' sums, forty lookups into one
  accumulator;
- `reduce_lanes::<W>(block, luts)`: a block of `W` words, rows of five by
  `reduce_row5` and the rest word by word;
- `contract_lanes::<W>(tables, lanes, repeated)`: the weight against every
  `W`-word block of a packed table, in parallel. A block equal to
  `repeated` (a table's pad state) takes its reduction computed once, and
  an all-zero block is zero.

On aarch64 with the SHA3 extension the independent loads fold through
three-way XORs (EOR3), with no serial chain of adds; on wasm32 with
`simd128` they are 16-byte `v128` loads folded by `v128.xor` in four
accumulators (`fold_words`, which the tests run over `F128`); elsewhere a
portable tree of adds runs. Any table set of eight tables a word works with
`reduce_word`, so the fold kernels' tables of prefix eq values (§4.2,
§7.2) reduce through it too.

The instances:

| kernel | the map | chunk |
| --- | --- | --- |
| `morps_core::bytetab` | a dense weight over the cells of packed words (§7.1, §7.3) | 8 bits |
| `morps_field::f2map::F2Map` (`byte_tables`) | any F₂-linear `u128 → F128`, a domain of whole bytes | 8 bits |
| `morps_field::cmul::MulBy` | `v ↦ c·v` for a fixed `c`, on software targets | 4 bits (32 tables) |
| `morps_field::cmul::MulByBytes` | the same, for a long run | 8 bits (16 tables) |
| `morps_iop::keccak::inverse`'s `Mu` | a parity lane's cyclic convolution with one of inverse θ's 25 constants, on software targets | 8 bits (one table, a higher byte's image its rotation) |
| `mle::fold_bits` | a slab bit pattern `↦` its prefix eq values' sum (§4.2) | 8 slabs |
| `stream::StreamPair` | a lane term's slots over a witness word (`F2Map`), and the bound prefix's eq values over a prefix pattern for a `rest` lane (§5), through `mle::fold_bits`'s kernel `fold_block` | 8 bits, 8 prefixes |
| `ligero::fast::lambda_map` | the orbit projection `Λ′` as an `F2Map` (§8) | 8 bits |
| `morps_iop::keccak::prover`'s `Materialize` | a column of `2^ℓ` instance bits `↦` the sum of `eq(rs)` over them (§7.2) | 8 instances |

Every byte table fills through `fill_byte_table`. `morps_field`'s
kernels keep their own lookups: they sit below `morps_core` and cannot
call it. `MulBy`'s nibble tables are sized for a short run by a
constant, 8 KiB and quick to build; `MulByBytes` is 64 KiB and half the
lookups, for a run long enough to pay for it.

### 4.2 Four-Russians fold of a bit table

`mle::fold_bits(bits, n, rs)` binds the top `k = |rs|` variables of a
packed bit table at a binding-order schedule and returns the field table
over the low `n − k`. Write the index as `slab ‖ t`. Output entry `t` is

$$ \sum_{\mathrm{slab}} \mathrm{eq}_{\mathrm{prefix}}(\mathrm{slab}) \cdot \mathrm{bit}(\mathrm{slab} \,\|\, t), $$

the subset sum of the `2^k` prefix eq values (`eq_table_bound_order(rs)`)
over the slabs whose bit is set. The kernel works one 64-position suffix
word at a time:

1. gather the word of every slab in a group of 64 slabs;
2. `transpose64` the 64×64 bit matrix, so word `t` now holds the slab
   pattern at suffix position `t`. The transpose is LSB-first. On NEON it
   processes two independent pairs per 128-bit operation, and it is checked
   against `transpose64_scalar`;
3. look up each byte of the pattern in that byte's table
   (`CHUNK_BITS = 8`) and add: a mask word against eight tables is
   `bytetab::reduce_word`.

Each slab's `LINE = 8` consecutive words (one cache line) are staged and
consumed together, two mask groups (128 slabs) a pass, so the pass's
sixteen tables stay in L1 whatever `k` is. A suffix word that is zero in
every slab of the pass is skipped: no transpose, no lookups. That skip
covers a padded table's dead instances and ghost lanes. `FoldPlan` cuts
the suffix words into tasks, each writing its own output slice, so the
output does not depend on the cut. The kernel needs `n − k ≥ 6`, a
whole-word suffix. Its variants:

- `fold_words` reads a table given as a function of the word index
  (`ByIndex`) and applies a scale to the `2^k` prefix values, not the
  outputs;
- `eval_bits` evaluates at a point, the top variables by `fold_bits` and
  the rest by `fold_top`.

## 5. Streaming: `StreamPair`

`morps_sumcheck::stream::StreamPair` is the `PairSource` for the product
`Σ_b W(b)·w(b)` of a weight and packed witness bits. It holds no table
over the witness cube on either side. The level driver.s packed path runs its lincheck on
it (`linrows::prove_streamed_with_riders`). Its wire is `DensePair`'s,
differential-tested.

**Lanes.** A lane is the 64 columns of one witness word. The weight is a
`matrix::Lanes`: a sum of **terms**, each `outer[lane]·slot[z]` at column
`64·lane + z`, and the lanes whose weights have no such form, kept bit by
bit (`rest`). A claim row whose matrix has a power form adds its face;
every other matrix a claim row names adds its columns under its batched
`RowWeight` through `ColumnWeight::lanes`:

- The gather (`dense::DenseFold`): a lane's columns read 64 consecutive
  rows of `X` from a multiple of 64, and
  `eq(p, row) = eq(p_{<6}, z)·eq(p_{≥6}, row >> 6)`, so under a split
  weight each row term is one lane term (`SplitEq::split_low`).
- A row face in power form (`Lanes::power`, of
  `FoldMatrixProver::rider_row_fixed`: a views matrix's bit form): a cell
  is two lanes. Its entry at power `0` is one weight `w` with bit weights
  `w·x^u`, a term with slots `x^z` whose second lane carries `w·x^64`. A
  cell read at another Frobenius power keeps its bit weights
  `w[u] = Σ_k c[k]·Φ[k, u]` over its entries `c[k]` at powers `k ≠ 0`.
  These are `cᵀ·Φ` (`morps_cart::builtin::phi_combine`, the one product
  by `Φ`: a `PowerLow` rider's last cell table, a Frobenius expansion's
  transpose and the CART `Frob` node's take it too). At most 16 powers,
  or under a carry-less multiply, each adds its row of `Φ` times the
  entry (128 unreduced products). At more under the software field, it
  takes the product
  in a normal basis `θ_j = θ^(2^j)`, where the Frobenius is a cyclic
  shift: with `x^u = Σ_j N[u, j]·θ_j`, `w[u] = Σ_j N[u, j]·D[j]` and
  `D[j] = Σ_k c[k]·θ_(j+k mod 128)` a cyclic correlation, `3^7 = 2,187`
  unreduced products by Karatsuba against `128²`, then `N`'s additions.
  The hardware field keeps the rows. `θ` is the
  first normal element from `x^121` (in degree `2^7`, normal is trace
  `1`, and every `x^i` below `x^121` has trace `0` under the field's
  polynomial). The face is
  the one the row's riders ride (`linrows::RowFace`), built for the row if
  none rode it, and a stacked matrix's is added once a child at that
  child's `eq` factor, its cells' bit weights (128 products an entry read
  at a power) made once for every child.
- A lift or a stack places its inner matrix's. The default is column by
  column, every lane in `rest`.

A term is the coarse grain of [`prover-cost.md`](prover-cost.md) §2: one
product a lane, where its bit weights are 64.

**Lane rounds.** A term's sum over a lane is `outer[lane]·under[lane]`
with `under[lane] = Σ_z slot[z]·bit(lane, z)`, one `F2Map` of the word
(§4.1). The first `ℓ` rounds bind lane variables, top first, so a term is
a `DensePair` of `outer` and `under` over the `2^{ν−6}` lanes, and a
round's message is the sum of the terms' and of the lanes in `rest`. A
`rest` lane's weights fold with the rounds. Its bit side is contracted
from the words at the prefix bound so far,
`Σ_p eq(α, p)·bit(p ‖ lane, z)`, by `fold_block` (§4.2), a run of
consecutive lanes a call: the partner of a `rest` lane across a round's
variable has bits whether or not it has a weight, so no table of the
bits' folds is kept for them.

**The phase switch.** After `ℓ` rounds, capped at the `ν − 6` lane
variables, both sides are materialized over the `2^{ν−ℓ}` cube left: the
weight is each term's folded `outer` spread over its slots plus the
folded `rest`, and the bits are `fold_bits` at the rounds' challenges.
The rest of the run is `DensePair`. The lane tables, two of `2^{ν−6}`
entries a term, are freed before the switch's two of `2^{ν−ℓ}` are built.

## 6. The fold engine's prover tables

`morps_sumcheck::fold`'s prover (`fold/prove.rs`, `fold/rider.rs`, and
the tables in `matrix/table.rs`) runs the folds of [`matrix-folding.md`](matrix-folding.md)
§3. A claim on `M` at `(rows, cols)` binds the row block against the
phase-one table `M·eq(cols)`
(`FoldMatrixProver::apply_eq`), then the column block against the
phase-two table `Mᵀ·eq(ρ_rows)` (`transpose_eq_table`). Each block binds
top bit first.

- A committed claim's round scalar is `Σ_low z(low)·(T_lo + T_hi)(low)`,
  with `z = eq(β_low, ·)` its **zeroizer** over the unbound coordinates
  below the top. After each use the zeroizer sums out its top coordinate,
  since `eq(β, 0) + eq(β, 1) = 1`. Over a dense table the scalar is
  `round_sums` with the `Zeroizer` as the `Summand` (§2).
- The clear batch's pair is a weight `Σ_j λ_j·eq(row_j, ·)` against the
  table, by `pair_sums_par`.

**Per table, not per claim.** A phase-one table depends only on its matrix
and column point, so claims sharing both share one table, and a level's
published claims all sit at the lincheck's point. The clear batch's
messages are linear in each claim's weight, so clear claims sharing a
table share one weight. Committed claims keep their own messages but share
one zeroizer table per distinct point, and claims on one table at one
point share one computed scalar. None of this changes a message.

**One sparse matrix.** An explicit sparse matrix is a
`matrix::WeightedRows`: row starts, each entry's column as a slot of the
distinct columns read (`ReadColumns`), its coefficient as a slot of the
distinct values (`Coefs`, one SipHash `Interner`). A pass reads a value a
read column with one load: `row_on_read` against a weight a read column,
`transpose_on_read` into the read columns' slots (sorted as it is read
off), `apply_eq` with `eq` at the read columns alone. The level's system
(`system::Stack`) and the SC consumer's `V` and `R`
(`wiring::padded::Views`) are one each; what they add is their own: the
gates and free pair, and the views' bit-form part, conjugates,
column-major copy and host order.

**`LiveTable`.** A phase-one table is held as its live prefix
(`FoldMatrixProver::apply_eq_live`, `LiveTable::trimmed`): `2^log_len`
entries, the zero tail unstored. The tail sits in the top coordinates,
which bind first. An entry inside the prefix pairs with a zero, and binding
only scales it by `1 + α`, until the table is no longer than its prefix.
The rounds walk the prefix, not the cube.

**`FoldTable::{Dense, Sparse}`.** A phase-two table is held either way. A
matrix of few nonzeros keeps its entries sorted by index. Binding the top
variable merges the two sorted halves (no sort). The round scalars are
sums over the entries (`sparse_scalars`): beside a split zeroizer, a run
of entries that share the zeroizer's `hi` entry is summed against `lo`
into an `Acc256` and scaled once. Both forms give the same scalars because
binding and the scalars are linear in the table.

**`Zeroizer::{Dense, Split}`.** `Zeroizer::new` holds a zeroizer as one
dense eq table up to `DENSE_ZEROIZER_MAX = 12` coordinates (64 KiB) and
splits it at its middle past that (§3's √-split); beside a sparse table it
is always split, a `SplitEq`. The scalar loops read a split zeroizer a
run at a time (`Zeroizer::mac_run`, by `SplitEq::runs`): each run is
summed against its low slice and scaled once by its high factor, one
multiplication an entry and one a run; the sparse scalars by
`SplitEq::dot_sorted`.

**`StrippedStream`.** A dense table's eq-stripped degree-1 rounds, public
as `fold::StrippedStream`: the table, folded top bit first by
`fold_top_par`, beside a `Zeroizer::new` over its point. Its first
`scalar()` sums the zeroizer's top coordinate down and returns round 0's
scalar. Each `bind(r)` with a round left after it sums the zeroizer down
for that round and runs `round_pass`, which folds the table and computes
the next scalar in one pass; `scalar()` returns it. The other bodies'
binds and scalars stay two passes. It is the body of a dense rider and
the SC consumer's `ũ` stream.

**Closed forms.** A matrix with a closed form
(`FoldMatrixProver::closed_mle`) that no clear claim reads holds no
table. Each committed claim on it runs as two riders, one per block
(`Rider::rows_of`, `Rider::cols_of`): the matrix's sparse rows and its
power form, folded a round, where it offers them, else its closed form
evaluated a round. The matrix's terminal is the closed form at
`(ρ_r, ρ_c)`.

**Riders** (`fold::Rider`). A committed claim riding another sumcheck's
rounds sends one scalar a round and moves its running value by
`rider_step`. Its body holds the table one of these ways:

- **dense**: a `StrippedStream`;
- **sparse**: the nonzeros of `FoldMatrixProver::rider_col_fixed`, moved
  into the host's order and sorted (`Rider::sparse`), held weighted by the
  rider's point (`Weighted`, [weighted-riders.md](weighted-riders.md)
  §3): a round's scalar is sums over the entries and five products, a
  fold one product by a constant an entry with a high half
  (`merge_halves`). A table
  already in the host's order skips both (`Rider::sparse_presorted`): the
  SC consumer's claims on `R` come so from one pass over `R` for all of
  them (`ViewsBits::rows_in_host_order`), each entry read against a
  per-column weight, each row landing at its place in the host's order,
  which `R` keeps;
- **closed**: an evaluator `RiderEval` over the rider's own LSB-first
  variable order, called once a round, with no table;
- **power** (`PowerLow`, `PowerHigh`): a bit form `M·(I⊗Φ)`'s column half
  as a `PowerTable` (`rider_row_fixed`, a views matrix's from one pass over
  its entries into its read columns' slots, which are in column order, so
  no sort), in whichever frame the host binds the bits (`PowerFrame`). The cells' zeroizer is read once for each
  cell's run of entries, and the `Φ` rows by `mac_run`. `PowerLow`'s cell
  table is held weighted, as a sparse rider's.

All bodies send the same scalars and carry the same running value, so a
false claim's offset reaches the terminal unchanged.

**The lincheck's terminal.** Each claim row's leaf is its matrix at
`(x₀, y₀)`, the row and `r` with a stacked matrix's diagonal coordinates
zero, and its published value is the leaf times the diagonal's eq
factors, the verifier's own formula (`linrows::check_with_riders`): one
evaluation a row. A level's column riders on a statement claim row ride
the row's `PowerTable` (`morps_snark::hosting::RowFaces`, built once a row), and the
terminal reads that row's leaf off the same table (`linrows::RowFace`,
`PowerTable::mle`), since `M̃(x₀, y₀) = ⟨Mᵀ·eq(x₀), eq(y₀)⟩`. The other
rows are one `mle_rows` call per matrix.

**`eqmat`: a matrix against sums of eq tensors.** A lincheck-shaped
product's weight side `Σ_i s_i·Mᵀ·eq(p_i)` and its published side
`M̃(p_i, r)` are linear in the row weight. So `eqmat::EqSum` holds
`Σ_i s_i·eq(p_i, ·)` as its terms, and `EqSum::table` builds it by
`eq_scatter` over each point's support. `transpose_into` is then one
transpose for all terms, and `evaluations` reads every `M̃(p_i, r)` as a
dot with one apply `M·eq(r)`. `EqSum::low_corner` restricts the weight to
a lifted matrix's corner.

## 7. The Keccak χ prover

`morps_iop::keccak::prover` proves one χ layer's sum (the output layer and the
interior layers alike, [`keccak-gkr.tex`](keccak-gkr.tex) §6):

$$ \sum_b \mathrm{eq}_\nu(\tau_H, b_H)\, P(s)\, \bigl[w + w^{(2)} + w^{(1)} w^{(2)}\bigr](b) $$

over `2^{ν+12}` points. `w` is a packed bit table, given whole in the χ
order (`ChiBits::Whole`) or as its own groups (`ChiBits::Grouped`, a
stepped chain's). The run has five parts:

1. the first `ℓ` instance rounds through the trit phase;
2. a materialize;
3. the remaining instance rounds through the lookahead tail;
4. six `z` and three `y` dense rounds;
5. the five slices.

**Storage.** A χ table holds instance `h` at `chi_position(h)`, `h`
bit-reversed, and a block is `PACKED_BLOCK_WORDS = 25` words, the real
lanes only. A **group** is the `2^ℓ` consecutive instances the trit phase
folds together. Under the reversal these sit at stride `2^{ν−ℓ}` in the
table's words, one group per suffix. A stepped chain (`chain::Stepped`)
holds one live state per own group and template and walks them backward a
round a layer. It starts from the images `A_24 = Y` the region side's
tables already hold (`witness::Permuted`), one inverse round back, and
its witness table is their packed `X`, so a level permutes and packs each
input once. `inverse::inv_round_m` returns both `A_j` and the state it
passes through after undoing χ, which is the next layer's table `m(A_j)`,
so the table is packed in the same pass. The step runs inside the trit
phase (§7.1): layer `j`'s table carries the step to `A_{j−1}`
(`prover::InverseStep`), and each own group's trit task steps that
group's states into a second table buffer while layer `j` still reads the
first, so stepping costs no parallel region between the layers, for one
more buffer of the own rows. The templates step serially when their layer
is asked for.

### 7.1 The trit phase

`prover::trit::trit_phase` runs once a layer, to depth `ℓ`. Before any
instance variable is bound the operands are bits, and a bit table's value
at `∞` in a coordinate is the XOR of its two halves, still bits. So the
phase walks a tree over the first `ℓ` instance variables: children `0` and
`1` are the halves of a staged strip, and child `∞` is their XOR, built in
fixed per-level scratch. At each of the `3^ℓ` leaves it reduces the leaf's
bit words against `P`. The result is one table `T_ℓ` over `3^ℓ`, weighted
by the suffix eq table `eq_suf` (`axpy` per suffix block). A binary leaf
holds the whole bracket `w + w^{(2)} + w^{(1)} w^{(2)}`, in one reduction.
A leaf with an `∞` digit holds the product `w^{(1)} w^{(2)}` alone: the
linear part has no quadratic coefficient, so its value at `∞` is zero.

**LUT reduce.** The layer's `bytetab::ByteTables` of `P` hold, for each
of the 25 lane words (`Lane::word`, lane `x + 5y` at word `8y + x`) and
each byte, the subset sums of `P` over that byte's eight cells (§4.1). The
set lives in the `ChiTable` a chain reuses, and `ByteTables::fill`
rewrites it in place for each layer's `P`. For each `y`-row, active
non-pad, non-zero leaves are collected into per-worker buffers and
reduced word-by-word (`reduce_word`, keeping eight 4 KiB byte tables hot
in L1D per pass; `reduce_row5` reduces pad and template rows), using the
EOR3 tree on aarch64 with SHA3 and the `v128` fold on wasm. A group's rows are staged at their real width of five words a
`y`-row. The χ shifts wrap mod 5 inside the leaf's index pattern, so no
ghost duplicates are staged.

**Towers.** The `ℓ` rounds are eq-stripped (`EqTail`, through
`Sink::eq_rounds`). Round `k` needs `T` contracted in two ways:

- at `τ` over the later digits, where only the binary digits enter, since
  `eq(τ, ·)` sums over `{0, 1}`;
- at the earlier challenges, by the reconstruction weights
  `(1 + r, r, r(1 + r))` over `{0, 1, ∞}`.

The τ contraction is precomputed once as a tower,

$$ T_k[c] = (1 + \tau)\, T_{k+1}[3c] + \tau\, T_{k+1}[3c + 1], $$

and each round is then a dot of the current weights with `T_k`.

**Constant groups and pad runs.** A group whose blocks all hold one state
is **constant**. Its binary leaves are that state's, its `∞` leaves are
zero, and since `Σ_b eq_k(r, b) = 1` it folds to that state under any
challenges. `Groups` classifies the groups (`Groups::scan` for a whole
table; a grouped table arrives classified) and stores each constant state
once as a template. The trit phase adds each template's reductions once,
times the eq mass of its groups, instead of walking them. A run of pad
instances, every one the same state, is such a group: this is why the χ
layers bind low bit first, and the padding then costs the prover nothing
past the classification.

### 7.2 Materialize and the lookahead tail

**Materialize.** `ChiTable::materialize` folds the `ℓ` bound variables out
of the bit table with `Materialize`, byte tables of `eq(rs)` over the
folded axis. Only the own groups are computed: a constant group's block is
its template's bits. A materialized block is `LIVE_CELLS = 1,600` cells
(rows `y < 5`, five lane words, 64 bits). Its 320 **cycles** are the
rows of χ: cycle `(y, z)` is the five cells `320y + 64x + z`, `x < 5`,
whose views wrap inside the cycle, so `w^{(1)}`, `w^{(2)}` are never
built.

**Cycle coordinates.** On one cycle, with `a_x` its cells, the summand is

$$ F(a) = \sum_x P_x \bigl(a_x + a_{x+2} + a_{x+1} a_{x+2}\bigr), $$

a quadratic form on five variables with edge weights `α_i = P_{i−1}` on
`a_i a_{i+1}`, plus a linear part. `tail::Cycles` (built once a layer from
`P`) scales `b_i = β_i a_i` with `β_i β_{i+1} = α_i` around the cycle
(`β_0² = α_0 α_2 α_4 / (α_1 α_3)`, one square root and a batch inversion
of the weights), which puts every edge weight at one, and then

$$ F = \hat u \hat v + \hat r \hat s + t^2 + \mu t + \omega,\qquad
u = b_1 + b_4,\ v = b_0 + b_2,\ r = b_2 + b_3,\ s = b_2 + b_4,\ t = b_2, $$

where the hats add the constants that absorb the linear part's
coefficients on `u, v, r, s`, and `μ`, `ω` are what remains.
`ChiTable::materialize` fuses row-by-row coordinate encoding
(`Cycles::encode_row`) as each row is materialized, while `Cycles::encode`
transforms templates and standalone blocks in place, `(û, v̂, r̂, ŝ, t)` in the cells of
`(a_0, …, a_4)`: one product a cell. Every fold of the tail is an affine
combination (weights summing to one), so it acts on the coordinates as on
the cells, and `decode` undoes the coordinates on the one block left at
the end. A cycle with a zero weight has no unit scaling (its form is a
path or less): it keeps its cells, and its terms are the cells' own. The
first layer of a chain has them, its `P` zero on every cell no claim
reads.

**The lookahead tail.** The remaining instance rounds run two to a pass
over **quads** of blocks `(b, b + q, b + 2q, b + 3q)`, the corners of the
pass's two variables. `cycle_grid` evaluates the summand over
`{0, 1, ∞}²` on encoded blocks: a cell's five coordinates at the nine grid
points are sums of the four corners', and a cycle costs two products a
point (`ûv̂`, `r̂ŝ`). The `t` coordinates are summed over the cycles and the
sum squared once a point (squaring is additive here). The corners add
`μt` (one product a corner) and `ω`; the `∞` points take the top
coefficient, where the shifts cancel and the linear terms vanish. That is
nineteen products a cycle where the cells cost fifteen a cell. The weight
`eq_suf ⊗ P` is never materialized: a quad runs at weight `P` and its
nine sums are scaled by its eq weight once. Four further savings:

- **The `(1, 1)` cell** is recovered from `σ` when both coordinates of `τ`
  are nonzero (`skip11`), which saves its products.
- **`eq_suf` is built once.** A later pass reads its low prefix and divides
  out the bound coordinates' `(1 + τ)` factors, one running scale.
- **A constant quad** (four constant blocks of one template) is read as
  the template's terms times its eq mass (`template_terms`) and folds to
  the template without touching a cell (`fold_quads`).
- **An odd trailing round** runs on the last two blocks side by side
  (`Cycles::line`, the same sums over `{0, 1, ∞}`).

**Dense rounds.** The surviving block is expanded to the 4,096-cell layout
(`expand_packed_block`) and its `x = 5, 6` ghosts filled (`fill_ghosts`),
so the views are word-stride reads: word `(x + 5, y)` repeats lane
`(x, y)` for `x < 2`, so the views `x → x + 1, x + 2` are reads at word
offsets `+1`, `+2`, and word `x = 7` and the rows `y ≥ 5` are zero. `P`
is zero at every invalid cell, so a ghost is never summed, and the `z`
and `y` folds keep it a copy. `P` folds alongside it. The `z` then
`y` rounds accumulate `(c₀, c₁, c₂, c₃)` in `Acc256` and send `DenseTail`.
While `(b_y, b_x)` are unbound the pad lanes stay structural zeros, so the
layout's padding is paid at commitment time only.

### 7.3 The witness layer

`prover::witness_layer` reduces the layer `w_0 = m·x_wit`. It is linear,
with no shifted views, so its instance phase is binary rather than trit.
The instance axis is one vector,

$$ S(h) = \sum_{\mathrm{cell}} P(\mathrm{cell})\, x(h, \mathrm{cell}), $$

of `2^ν` entries: `bytetab::contract_lanes` of `P` against each
instance's 25 lanes, a pad's zero state zero. Every instance round's coefficient comes off its towers in
`O(2^ν)`. `prover::tail::fold_instances` then forms `x̃_wit(r_H, ·)` in one
pass over the bits: runs of 64 instances are folded by `Materialize`, and
an all-zero run is skipped. It is the one instance-axis fold of a lane
table; the region tables' `fold_instances` expands its packed block to
the 4,096 cells. The `z`, `y`, `x` rounds that follow are dense, of degree 2.
The witness table is in natural instance order and binds top bit first.

**On the phased walker.** The layer's `ν + 12` rounds are one
`Prover::phased_sum_rounds` (label `restated witness layer`), the mirror of
its verifier's. Each round takes the kernel's eq-stripped polynomial
(`Instances`, then the `DenseCube`), scales it by `eq(τ_H, r_H)` so far,
and adds the `RestatedProduct` stream's; the riders' scalars go out
between the message and the challenge. The walker asserts the combined
recovery, and the terminal asserts `(eq(τ_H, r_H)·P̃₀ + w)·leaf = σ`.

**Lane contraction.** The selector's prover contraction
(`region::contract::p_table`) computes `P[inst] = Σ_cell w(cell)·T(inst,
cell)` for a state weight `w`, a term's body
(`region::select::terms_of`). Entries sharing `rho_low` and `scale` whose
ranges are disjoint are one cut map (`groups_of`), so such a group, each
entry a single stride-1 field at `ν ≥ 6`, folds once by `fold_words` over
the minimal aligned window of their union (`add_group_folded`). Any other
group takes `p_table_dense`, a per-cell scan per instance, the oracle
every path is tested against. The contraction runs over the whole
instance axis: a round's `c₂` reads `P` outside a term's instance window.
A body of many groups (a carried claim's
landed weight, from `LANE_PATH_GROUPS` groups up) skips the per-group
folds and takes `p_table_lanes`: `w` as a dense block weight in byte
tables, contracted against every instance's 25 lanes by
`bytetab::contract_lanes`, the witness layer's `S(h)` kernel. The pads'
image is the repeated block, so an instance equal to it takes the image's
reduction, computed once, and a zero instance is zero.

## 8. The PCS opening's rounds

`morps_pcs::ligero::protocol::open::prove_committed` runs the opening of
[`zk-lincheck.md`](zk-lincheck.md) §3.

### 8.1 The row and column rounds

**Ghost rows.** The row sumcheck runs on two column-major tables, the
residual weights `w` (`residual_weight_table`) and the witness `f` of the
weighted columns. Both are laid out over the **committed** rows, not the
`2^ν` cube. The ghost rows `[n_rows, 2^ν)` are not stored:

- `round_column(f, w, half)` returns `[c₀, lead]`, the low-half product
  and the product of the sums (`pair_sums` over the stored pairs, plus the
  entries whose high partner is a ghost);
- `fold_column` binds the top row bit with the same convention: the
  stored pairs by `fold_halves`, the rest scaled by `1 + α`.

Since `n_rows > 2^{ν−1}`, only the first round and the first fold see a
ghost row. A column whose weight is identically zero is dropped before the
rounds.

**Cell rounds.** The first `CELL_ROUNDS = 2` rounds take their sums off
the committed cells instead of a witness table. The cells are row-major
and stay alive for the query phase, so a full-height `f` table would be a
second copy of them; and one fold leaves `2^{ν−1}` rows, nearly `n_rows`,
so only the second fold halves a table.

- With `Q = 2^{ν−2}`, a column's rows split into four quarter blocks
  `F_0..F_3` (and `W_0..W_3`), a ghost row zero. Round 0's sums, and
  round 1's after the fold by `α₀`, are fixed combinations of inner
  products between these blocks: round 1's pairs are
  `(1+α₀)F_0 + α₀F_2` and `(1+α₀)F_1 + α₀F_3`, so each of its sums is a
  quadratic in `α₀` over block products.
- `cell_sums` reads the cells once, in tiles of `GATHER_TILE` columns,
  parallel over tiles, against the full-height weight table, and
  accumulates those products in `Acc256` (`CellSums`). `round0` and
  `round1(α₀)` combine them. A row whose third block row is a ghost adds
  to three products only, and when `n_rows` is near `2^{ν−1}` that is
  almost every row.
- After `α₁`, `fold_weight_columns` folds each weighted column twice in
  place while it is in cache, and `compact_weight_columns` moves the
  folded columns down to `2^{ν−2}` rows each and gives the rest of the
  allocation back.
- `gather_folded` then builds `f` already folded twice, each entry a
  combination of committed rows with the fold coefficients
  `eq_table_bound_order(α₀, α₁)` (`folded_cells_row`), one tile of
  columns at a time, and takes round 2's sums from each tile while it is
  in cache.

The full-height weight table is the only full-height table the opening
holds, and it is gone before `f` exists. Below `ν = 2` the cells are
gathered unfolded and every round is a table round.

**Fused rounds.** Every round after the cell rounds takes its sums from
the fold that opens it (`fold_row_tables`): a column has no ghost entry
there, and `fold_and_round_column` folds a block of `FUSE_BLOCK` pairs of
both new quarters of both tables (`fold_halves`) and sums them
(`pair_sums`) while they are in L1. The columns run in parallel.

**The wire.** Each row round sends `[c₀, lead]` as a `RoundPair`, and the
verifier recovers `c₁` by `sum_round`. The high-half product
`g₁ = σ + c₀` is not needed to send: debug builds alone compute it, to
assert `c₀ + g₁ = σ` and the recovery. The rounds bind the top row bit
first.

**`ū` and the column rounds.** The last row challenge is folded too, and
that fold leaves the column rounds' vectors: `μ(j)` from the weights and
`ū` from the cells. A gathered column's `ū` entry is its folded table's
one entry. The other message slots (the columns the weight filter dropped
and the query block) take one coefficient pass over the rows with the
fold coefficients `eq_table_bound_order(α)`, accumulated in `Acc256`. The
row tables are then dropped, before the `ν_c` column rounds, which are
`pair_sums` and `fold_top` over the column cube, top bit first.

### 8.2 The orbit pass

`t` is accumulated per constraint (`ConstraintSource::accumulate_orbit`).
For a **rank-1** source the cell weights factor as `W(x, j, u) = a(x, j)·w_u`
(one slot vector `w`, a varying scalar `a`; eq-tensor evaluation claims
are the canonical case). The per-cell A-transform is only F₂-linear, so
`a` cannot be pulled out of it. It does decompose over the packing basis,

$$ (a\, w_u)^{2^i} = \sum_g \mathrm{bit}_g(a)\, (w_u\, x^g)^{2^i}, $$

which separates the witness-sized sums from the claim structure:

$$ t_i = \kappa_i[w] \sum_g (x^g)^{2^i}\, F_g, \qquad F_g = \sum_{x, j} \mathrm{bit}_g(a)\, f(x, j). $$

That is one XOR-only pass over the cells plus `128·w` products by
constants, independent of the witness size (`fast::orbit_from_f_acc`). Batching
weights fold into `a` before the bit decomposition.

**From a fold.** When the prover holds the rank-1 term's fold (`Folded`,
[`pcs-interface.md`](pcs-interface.md) §2.3), the XOR pass is that fold
transposed. `F` and the residual are the row- and column-readings of one
F₂ matrix,

$$ M[g][j] = \sum_{\mathrm{cells}} \mathrm{bit}_g(a)\, \mathrm{bit}_j(f), $$

and the batching power enters as one F₂ matrix multiply
(`fast::f_acc_from_residual`, through `transpose_bits`).

**Residual weights.** Each cell's residual weight is
`W′(x, j) = Σ_g bit_g(a)·G_g`, one application of the orbit projection
`Λ′(z) = Σ_i eq(r'', i)·z^{2^i}`. `fast::lambda_map` builds `Λ′` as an
`F2Map`, 16 byte lookups an application (§4.1), and `residual_weight_fast`
applies it. The map is F₂-linear, not `L`-linear, so it applies to cube
values in the prover's sumcheck tables only, never to MLE values. The
verifier's closed form is [`zk-lincheck.md`](zk-lincheck.md) §7.3.

**The other sources.** Sparse cells take the dense route and add. Field
and row cells copy their coefficient: they have no per-cell transform, no
`F_g` scatter and no `G_g` map. A field tensor's weights at batching
coefficient `pow` are its eq table seeded at `pow·g`
(`ConstraintSource::for_each_field_weight_scaled`, `eq_table_scaled`), one
product an entry. Both fast paths are differential-tested
against the dense definitions, and the prover's debug build re-checks
them on every proof.

### 8.3 The encoding matrix's products

`morps_ntt::basis` applies the additive-NTT encoding
matrix `E[j, k] = X̂_k(ω_j)` to eq vectors by its tensor structure
([`additive-encode-mle.md`](additive-encode-mle.md)), never by entries:

- `left_mult` (`Eᵀ·eq(point)`, over the message) applies the
  transposed twisted-CT operator: its butterflies `[[1,0],[w,1]]` on bit
  `i` are blocks of `axpy` (`triangular`), and each codeword variable's
  step `g ← g + p·(g + h)` is one `fold_halves`.
- `accumulate_row_tensor_in` (`lookup_encode::query`) adds a Boolean row's tensor
  `weight·⊗_i (1, c_i)` by subset doubling in a reused scratch buffer.

## 9. Writing a new sumcheck

- **Rounds.** Drive them with `Sink::sum_rounds` or `Sink::eq_rounds` on
  the prover and the `Source` mirror on the verifier. Do not write a
  recovery by hand. Send `RoundPair` for a degree-2 product. Use
  `eq_rounds` whenever the integrand carries an `eq(τ, ·)` factor, so no
  eq prefix reaches the terminal.
- **The point.** Take the challenges as a `Bound`, and convert once with
  `into_point_top_first`, the default, or `into_point_low_first` in a
  family that already binds low.
- **A round's sums, top bit first.** Implement `kernels::Summand` for the
  round's terms and call `kernels::round_sums`; to fuse each fold with the
  next round's sums, `kernels::round_pass`. A product of two dense tables
  is `DensePair` with `sumcheck::prove_rounds`, which does both. For many
  products in one message, `sumcheck::product_rounds` over the list, or
  `pairs_message`/`fold_pairs` inside another walker.
- **Low bit first.** Use `sumcheck::pair_sums_low` and
  `sumcheck::fold_low_and_pair_sums`, and `mle::fold_low_in_place` for a
  table that only folds.
- **An eq-stripped degree-1 stream over a dense table.** Use
  `fold::StrippedStream` (top bit first); low first, hold the zeroizer as
  an `mle::EqSuffix`.
- **A bit-valued operand.** Lift and fold its first variables with
  `fold_bits` or `fold_words`. To read a dense weight against packed bit
  words, build `bytetab::ByteTables` and reduce with `reduce_word`,
  `reduce_row5` or `contract_lanes`, never bit by bit. When the weight is too large to hold, use
  `StreamPair` over its `Lanes`.
- **An eq weight.** Build it with `eq_table` (or `eq_table_in` in a
  generic domain, `eq_table_scaled` with a scale), never entry by entry.
  Use `eq_scatter` and `eq_dot` for points with Boolean coordinates,
  `EqSum` for many terms on one matrix, and the √-split above twelve
  variables.
- **Products by one element over a run.** Use `morps_field::kernels::{axpy,
  fold_halves, eq_double}` so the NEON and software-table paths apply.
- **Sums of products.** Use `Acc256` and reduce once. Reduce parallel
  partial sums by XOR, so the result does not depend on the split.
- **A parallel region.** Cut it only when its work pays: `morps_field::par::min_len`
  (as a `with_min_len` or a chunk size) or `par::worth`, from the
  region's items times an item's single-thread cost measured at the
  site on a carry-less multiply. A Fiat–Shamir round runs its regions
  alone, so a region under two tasks of `par::TASK_NS` runs faster on the
  calling thread: 32 µs a task natively, 8 µs on the software field
  (wasm), whose items cost several times their estimates.
- **A claim on a fixed matrix.** Do not write a sumcheck. Fold it or ride
  it on a sumcheck that already walks the matrix (`fold::Rider`), with the
  matrix behind `FoldMatrixProver` ([`matrix-folding.md`](matrix-folding.md)
  §3, §13).
- **Batching.** Weight the members by `tensor_weights` at `⌈log₂ n⌉`
  squeezed coordinates.
