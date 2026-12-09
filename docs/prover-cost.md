# Prover cost

**Status:** normative rules for the prover's data paths: how a feature that
adds matrix entries, rows or a consumer keeps the prover's cost in proportion
to what it adds. Read it with [`sumcheck-kernels.md`](sumcheck-kernels.md),
which says how a sumcheck's rounds are computed. This file covers what
those kernels are fed, and what a design must count before code is written.
The rules exist because an application's prover overhead can reach forty
times its budget when its data paths are not counted.

**The budget.** A pass over a sparse matrix costs 1–5 ns an entry on one
thread: one load per index, one field product at most, no branch on data
the matrix fixes. A feature's prover cost is

$$ \text{passes} \times \text{entries} \times \text{ns per entry} \;+\; \text{box rows it adds} \times \text{ns per row} , $$

and a design states both terms before it is built. A pass that runs at
30–70 ns an entry has a defect in it, and finding that defect comes before
any change to the protocol.

## 1. Count first

- **A design states its sizes:** the entries, rows and box variables it
  adds, the passes the prover makes over each, and the expected time,
  against the same level without the feature. A design that says "one linear
  pass, which any fold charges anyway" has not counted.
- **Measure at the deployed size, not at a fixture's.** A small fixture
  hides an expensive pass (a few thousand entries at 50 ns cost nothing).
  If the real instance is not built yet, scale a synthetic one to its
  entry count.
- **Phase table against the baseline.** Install
  `morps_core::probe::install(morps_core::testing::meter::on_mark)`, take
  `meter::take_rows()` over three runs on one thread
  (`RAYON_NUM_THREADS=1`, exported), with the same seed on both sides. Put
  every phase beside the level without the feature. A phase that grows by
  more than the feature's own share is explained before merging.
- **A baseline must be the like for like.** At arity two, give it two
  *distinct* children: identical children share Keccak groups and cache
  lines, and make the baseline look faster than it is.

## 2. Represent at the coarsest exact grain

- **Never lower structure the matrix keeps.** An element read whole is
  one field-form entry at power zero. It is not 128 bit-form entries
  `β_u` on its bits: those are the same bit-form matrix, because `Φ`'s row
  zero is the packing basis, at 128 times the entries.
  `Views::with_raw_folded` folds such runs, but a builder should not produce
  them in the first place, and it must not hide them: the application's
  builder packs a linear constraint at the slot of its bit so an
  element's run is whole.
- **A lowering in the authoring layer stays there.** A builder may
  think in bits (`app::Lin`), but what reaches the prover's matrix is
  the representation the generic layer reads fastest.

## 3. One structure per matrix

- **A second part of a matrix gets the first part's index.** `Views`'
  field part is a `matrix::WeightedRows` (row starts, column slots,
  coefficient slots) beside its cached nonempty rows. Its bit-form part (`Views::raw`) once held a bare tuple
  list, and each of its six consumers rolled its own loop over it. A new
  part reuses the index type (`RawIndex`, `ReadColumns`) or the part's own
  representation, never a parallel one.
- **What depends only on the matrix is built once, beside it**
  (`OnceLock` on the matrix), never per call: nonempty rows, column
  slots, column-major copies.

## 4. Per-entry work

In a loop over entries, none of these:

- an allocation, a map insert (`BTreeMap`, `HashMap`), a sort or a
  binary search per entry or per row. Walk the sorted lists in lockstep;
  re-order by a counting pass when the key is small (`Rider::power`).
- a closure dispatch or a branchy lookup per entry for a value that
  depends only on the column. Compute it once per distinct column, into
  a slot table.
- `eq(point, x)` per entry. Take it once per row run
  (`SplitEq::at`, `SplitEq::dot_sorted`), never `mle::eq_at` per entry
  (`ν` products each).
- a product by a 0/1 value. Bits add: skip a zero, add on a one.

## 5. Cubes and boxes

- **No table over a cube to read a sparse set.** Evaluating at a point
  over a few thousand nonempty rows of a `2^19` cube uses `SplitEq`, not
  `eq_table` (8 MiB and half a million products).
- **A wrapper keeps its blocks' faces.** A lift or a stack whose blocks
  have a closed form has one (`OffsetLifted`, `Stacked::closed_mle`);
  without it a fold over the wrapper builds its tables over the
  wrapper's whole cubes, not the blocks'.
- **A rider folds its nonzeros; it does not evaluate them again each
  round.** A closed form whose evaluation is a pass over the entries
  costs rounds × entries as a closed rider, twice that at a zero
  coordinate (an empty slot's claims). Such a matrix offers
  `rider_col_fixed` and `rider_row_fixed`, which the fold's riders take
  first.
- **Walk nonempty rows, not the box.** The power-of-two box is an index
  space (`AGENTS.md` §7). A pass over every row of a stacked matrix to find
  its few full ones costs the box, not the matrix.
- **A selector that zeroes most of the box is exploited, or its cost is
  stated.** If a weight is nonzero on one transition of many, either the
  layout lets the prover skip the rest (bind the selected coordinates
  last), or the design states what the unselected rows cost per level.

## 6. Invariants

- **Work that is the same for every child, round or claim is done
  once.** An application's shares are every child's: compute them once and
  add them into each child's rows. A sum of fold coefficients is one
  (`Σ_c eq(r_c, c) = 1`), so data every child shares is summed once at
  weight one.
- **Reuse what the protocol already computed.** The landing's shares are
  the views' shares at a point. Keep the sparse shares and take one dot
  product, not another pass over the entries.
- **Check the cache before computing.** A cached contraction is looked up
  first, and the cache holds everything the call returns.

## 7. Proving a prover-only change

A change that claims to touch the prover only is checked by
**byte-identical proof files** on every fixture level (`cmp` of the written
files), not only by the pins. A change that moves a representation (an
artifact's matrix) moves the key, and the change says so
(`AGENTS.md` §8).

A timing claim compares the prover **less the opening's query grind**. The
grind tries nonces until one clears its bits, about `2^bits` permutations
on average, but the count is the transcript's and moves with any change to
it: four builds of one `S₂` at one seed ground from 9,964 to 192,040
nonces, 0.8 to 13.7 ms of one thread's 218 to 248. The scoreboard, `mem_phases score`,
prints the two apart: `prove.less_grind` and `prove.grind`; so do
`prover_memory.rs`'s comparisons of `S`, `S₂` in both modes, `A` and `P`
(`proof_meter::Meter::less_grind`, the phase `pcs.open.grind` opens).

## 8. Memory budget

The prover's heap must not grow. A slow-tier binary holds it to recorded
figures: `morps-snark`'s `tests/prover_memory.rs` (`S₂`'s level at `K = 2`
over two distinct children, then `{A, P}`'s steps without and with the
synthetic family's applications, `recursion::app::synthetic`). Each builds the prover's setup as a prover
starts (`ProverSetup::new`, from the key's artifact and CART files) and
proves one level through it, and records four figures from the binary's
counting allocator: the setup's peak, what the setup keeps, the level
step's peak, and the proof's own peak (`fixed_point.prove` to
`fixed_point.proved`). Each figure is bytes above the live heap at its own
stage's start, so fixtures, children and caches built before it do not
count. Each run is on a fresh thread that is the only thread of its own
rayon pool, so the figures do not depend on thread count or scheduling. Three runs must give identical
figures, and each figure must be within 256 KiB of its record either way.
`check-asserts` has its own records, because debug assertions allocate. A
rise past the headroom fails. To move a record, the change names the phase
that grew and says why, as for a moved pin (`AGENTS.md` §8). A fall past
the headroom also fails, and the same change lowers the record.
`mem_phases level` and `mem_phases setup` show which phase moved. Without the
check, a regression of several MiB goes unseen.
