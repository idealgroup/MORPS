# Weighted sparse riders

**Status:** design, built. It removes the per-round product by the
zeroizer from the fold engine's sparse riders, by holding the rider's
table already weighted by its point; and it computes a committed
stream's scalar once per table and point. No message, tag, absorb, pin or
verifier product moves. Figures marked *measured* are from the Shielded
CSV turn workload (`scsv-turn`, 27 proofs, prover only, one thread, the
software field product), counted per proof; *modelled* ones are
arithmetic over them. The baseline is fork master `983858ee` with the χ
cycle coordinates and the table-product sparse fold applied.

---

## 0. In brief

- **What a round costs now.** A committed claim's round scalar is
  $$ f = \sum_x z(x)\,\bigl(T(0,x) + T(1,x)\bigr), \qquad z = \mathrm{eq}(\beta_{<c}, \cdot), $$
  one general product per live entry per round
  ([sumcheck-kernels.md](sumcheck-kernels.md) §6). Under the software
  product (wasm) that is 25 ns an entry, against 7.6–16 ns for the fold's
  product by the fixed challenge.
- **The change.** A sparse rider holds $$ \widetilde W = T \cdot
  \mathrm{eq}(\beta', \cdot) / s $$ instead of $$ T $$ beside a zeroizer:
  its scalar is then two plain sums and five products a round, and its
  fold stays one product by a per-round constant an entry.
- **Gain, modelled.** About 1.1M general products a proof from the riders
  and 0.35M from computing each table-and-point scalar once: about
  **−37 ms** of wasm's 918 ms `Send` (4%), about −2 ms native. Less than
  the 3.7M first estimated: the shared multi-point phase-one tables
  (§5.1) stay as they are, because weighting them would raise the proof's
  peak by up to 10.7 MiB.
- **Raised (F4).** It is a new representation inside an existing rider
  body (`RiderBody::Sparse`, and `PowerLow`'s cell table) and a second
  caller of the sparse merge; no new kernel, walker or table variant.

## 1. What the fold rounds cost now

*Measured*, general products a proof, by step (scratch counters on
`morps_field::count`, removed):

| step | general | at 25 ns |
| --- | --- | --- |
| sparse rider scalars (`ride.s.sparse`, `sparse_scalars` beside a split zeroizer) | 1.41M | 35 ms |
| `PowerLow` cell-table scalars (`ride.s.powlow`, the same kernel) | 0.32M | 8 ms |
| committed streams' scalars on phase-one and phase-two tables | ≈ 1.9M | 47 ms |
| the power riders' build at the phase boundary (`Rider::cols_of`) | 1.27M | 32 ms |
| closed riders, `power_low_done`, starts, pairs, column weights | ≈ 2M | — |

The sparse folds' 1.19M products are already by table
(`by_constant!` in `FoldTable::fold_top`).

## 2. The census

*Measured* (`FOLD_CENSUS`, a scratch print in `RoundsProver::new`, at the
phase boundary and in `Rider::start`).

**Phase-one tables**, per proof:

| tables | count | live entries | live × streams | live × distinct points |
| --- | --- | --- | --- | --- |
| read by the clear batch | 24 | 0.06M | — | — |
| one point, no clear claim | 7 | 0.09M | 0.15M | 0.09M |
| 2–4 points, no clear claim | 5 | 0.20M | 0.76M | 0.65M |

Phase two: 3 dense tables, 0.037M entries, 0.094M entries × streams,
0.080M × points. No sparse phase-two table occurs in these proofs.

Two things follow. A stream whose table and point another stream already
has computes the same scalar again (live × streams against live ×
points: about 0.2M entries in the first round). And most of the
committed streams' work is on tables that 2–4 points read.

**Riders**, per proof: 8.9 sparse riders, 0.217M entries at their start
(largest 74,284); 7.1 `PowerLow`, 0.077M cell entries (largest 18,914);
7.1 closed. **Boolean coordinates:** of 240 sparse riders over the run,
124 have 6–25 coordinates of $$ \beta $$ in $$ \{0, 1\} $$ (where
they come from is not traced here), and 76 of 192 `PowerLow`; the rest
have none.

## 3. The weighted rider

A sparse rider over $$ n $$ variables binds the top coordinate first;
round $$ c $$ binds coordinate $$ c $$, below it the unbound
$$ x = x_{<c} $$.

**Weights.** Let $$ B = \{ i : \beta_i \in \{0, 1\} \} $$, and
$$ \beta'_i = \beta_i $$ off $$ B $$ and $$ \gamma $$ on it, a fixed
public element outside $$ \{0, 1\} $$. Then every
$$ g_i(b) = \mathrm{eq}(\beta'_i, b) $$ is nonzero, and on the unbound
coordinates

$$ \mathrm{eq}(\beta_{<c}, x) = \mathrm{eq}(\beta'_{<c}, x)\cdot
\mathbf{1}\bigl[x_i = \beta_i \text{ for } i \in B,\ i < c\bigr]. $$

The rider holds $$ W(x) = T(x)\,\mathrm{eq}(\beta', x) $$ as
$$ W = s \cdot \widetilde W $$, a scale $$ s $$ and the sparse entries of
$$ \widetilde W $$, built once by `SplitEq::new(β')`: two products an
entry. The indicator is a mask test on an entry's index (`m_c`, `p_c`:
the bits of $$ B $$ below $$ c $$ and $$ \beta $$'s values there). On a
coordinate $$ i \in B $$ below $$ c $$ the weight
$$ g_i(\beta_i) $$ stays in $$ W $$ at the masked entries, a constant:
`Coord::fixed` is the product of their inverses, $$ F_c $$.

**The scalar.** With $$ \Sigma_b = \sum \widetilde W(b, x) $$ over the
entries that pass the mask,

$$ f = s F_c \Bigl(\frac{\Sigma_0}{1 + \beta'_c} + \frac{\Sigma_1}{\beta'_c}\Bigr): $$

additions over the entries and five products. The inverses of
$$ \beta'_i $$ and $$ 1 + \beta'_i $$ are one batch inversion at the
start.

**The fold.** At challenge $$ \alpha $$ the table is
$$ T' = (1 + \alpha) T_0 + \alpha T_1 $$, so

$$ \widetilde W' = \widetilde W_0 + \kappa \widetilde W_1, \quad
\kappa = \frac{\alpha (1 + \beta'_c)}{(1 + \alpha)\beta'_c}, \quad
s' = s\,\frac{1 + \alpha}{1 + \beta'_c}. $$

An entry alone in the low half takes no product; one alone in the high
half, or a pair, takes one product by $$ \kappa $$, by table. Today every
output entry takes one. The inverse $$ 1/(1 + \alpha) $$ is the host round's, one
inversion a round however many riders fold (`fold::Challenge`, computed
by the first that needs it). At $$ \alpha = 1 $$ the fold is
$$ \widetilde W' = \widetilde W_1 $$ and $$ s' = s / \beta'_c $$.

**One merge.** `FoldTable::fold_top`'s sorted-halves merge takes the three
per-entry rules (low alone, high alone, pair) from its caller: the
plain fold passes $$ (1 + \alpha) v $$, $$ \alpha v $$,
$$ v_0 + \alpha (v_0 + v_1) $$, the weighted rider $$ v $$,
$$ \kappa v $$, $$ v_0 + \kappa v_1 $$.

**What holds.** The scalar is today's scalar exactly, so every message
and the running value are unchanged, and a false claim's offset reaches
the terminal as before ([sumcheck-kernels.md](sumcheck-kernels.md) §6).
The debug check `keep_offset` reads $$ u = s F_c\,\Sigma_0/(1 + \beta'_c) $$.
The weights depend only on the claim's point and the transcript's
challenges; no prover randomness enters.

**`PowerLow`.** Its cell table `a` is a sparse table beside
`Zeroizer::split(β_cells)`; it is weighted the same way and kept so until
`power_low_done`, which reads the unweighted table at the cells' point
($$ \widetilde W $$ at the end is $$ T(\rho)\,\mathrm{eq}(\beta', \rho) / s $$,
one division).

## 4. One scalar a table and point

`RoundsProver::send` computes each committed stream's scalar on its own,
though two streams on one table (phase one: `table`; phase two: `slot`)
at one point (`eq`) send the same scalar. Computing it once per distinct
`(table, eq)` and copying it removes about 0.35M products (modelled: the
first round's 0.2M entries over the rounds). No memory, no message
change.

## 5. Out of scope, and why

### 5.1 Shared multi-point tables

Weighting a table read at $$ k $$ points needs $$ k $$ weighted copies:
*measured*, up to 10.7 MiB beside the 3.57 MiB of tables in the largest
fold job, against a fold peak of 20.5 MiB and a proof peak of 26.2 MiB.
That breaks the no-growth rule. Converting such a table only after
$$ r $$ rounds costs $$ 2^{-r} $$ of the copies and saves only
$$ 2^{-r} $$ of the products.

### 5.2 Single-point tables

7 tables, 0.09M entries: about −0.1M products, for weighting `LiveTable`
and the dense `FoldTable` (whose prefix trick changes with the scale).
Not worth the code now.

### 5.3 The power riders' build

1.27M products at the phase boundary, each by one of 128 fixed values
`Φ·eq(β_bits)`. Per-value `MulBy` tables (1 MiB) would save about 11 ms
of wasm; not part of this change.

## 6. Cost table

Rows are the bodies changed; no round walk, kernel or message is added.

| body | index space | entries (start) | products a round now | after | tables held | wire |
| --- | --- | --- | --- | --- | --- | --- |
| `RiderBody::Sparse` | rider's own, 6–25 | 0.217M a proof | one general per entry (scalar), one by table per output entry (fold) | additions (scalar) + 5 general; one by table per high or paired entry (fold) | same entries, plus $$ s $$, two inverse vectors of $$ n $$ | same |
| `RiderBody::PowerLow` cell table | cells | 0.077M | as above | as above | as above | same |
| committed streams, `RoundsProver::send` | row or column cube | — | one scalar per stream | one per distinct `(table, eq)` | none | same |

**Totals, modelled**, per proof:

| | now | after |
| --- | --- | --- |
| general products in these bodies | 1.73M + 0.35M duplicated | 0.59M (weighting, once) + ≈ 0 |
| net general products | | −1.5M |
| wasm `Send`, at 25 ns | 918 ms | ≈ 881 ms |
| native `Send` | 210 ms | ≈ 208 ms |
| peak memory | | unchanged: the weighted entries replace the rider's table; the split zeroizer is dropped |
| proof bytes, gates | | unchanged |

**Flags.** F1–F3, F5, F6: none. **F4:** a new representation in an
existing rider body and a second caller of the sparse merge; raised here.

## 7. Build and evidence

1. §4 first (small, independent): one scalar per `(table, eq)`.
2. §3: the weighted body, the merge's per-entry rules, `PowerLow`'s cell
   table.
3. Evidence:
   - the rider tests (`fold/tests.rs`, `rider.rs`) at points with and
     without Boolean coordinates, and at $$ \alpha = 1 $$;
   - the wire pins (`morps-snark --test all`, `--test fixed_point`) on
     the native and software products;
   - `prover_memory`'s recorded figures;
   - wasm and native timings by phase on the bench page, same seed, load
     stated;
   - net Rust lines reported (expected about +50 to +100, less any
     split-zeroizer path left without a caller).

## 8. Measured

Bench page, one thread, the same seed, load 6–24 (wasm), five runs each,
against the table-product sparse fold:

| phase (wasm `Send`) | before | after |
| --- | --- | --- |
| `fold.round` | 97.9 ms | 67.0 ms |
| `sc.short.riders` + `sc.shared.riders` | 17.2 ms | 7.8 ms |
| `fold.start.*` | 24.3 ms | 30.3 ms |
| `Send` total | 918.2 ms | 876.5 ms |
| peak | 26.22 MiB | 25.98 MiB |

Native `fold.round` 10.9 → 9.7 ms. The load fell during the second run,
so part of the totals' change is load; the phase sum is about −35 ms, as
modelled. `prover_memory` passes at its recorded figures.

## 9. Not checked

- The rider counts and Boolean-coordinate shares are for the Shielded CSV
  turn workload only, not `S₂` or the families' other roles.
- The fold's product count after the change (pairs against lone
  entries) is not counted; it is taken as no worse than today's.
- The gain is modelled at 25 ns a general product, the V8 microbenchmark's
  figure; additions are taken as free.
