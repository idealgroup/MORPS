# The Keccak level statement

**Status:** design: the Keccak half of a level's statement
(`morps_iop::keccak::region`, run as a level statement by
`morps_snark::recursion::selector::RegionStatement`). The code follows it. Last checked
against code 2026-10-03. Section numbers are kept stable for the code
that cites them.

Four words mean one thing each. **`Aux`** is the child verifier's
auxiliary input — the cells `morps_snark::wiring` lays out — committed
beside `D` when the level has an SC consumer. A **tile** is a named piece
of `Hashes` or `Preimages` that some consumer states a claim about
(`hash-layout.md` §7). A **consumer** is the sumcheck that makes a claim
and reads its value (`morps_snark::recursion::consumer`). A **virtual column** is
a table nobody commits, whose evaluations are the only thing ever
claimed.

Facts owned elsewhere are linked, not restated: the instance axis, the
regions and their accessors are `hash-layout.md`, the message formats
`hash-function.md` §4 and §4.1, the hosting rule `matrix-folding.md` §13,
the level's columns and sumchecks `global-circuit.md`, and the SC
consumer, owed claims and the accumulator `recursion.md`.

## 1. What the statement proves

The level commits one witness: a child verifier's `Aux` block (with an SC
consumer) and the dense string `D` of the real permutation inputs
(`hash-layout.md` §8). The statement asserts that the tiles of `Hashes`
and `Preimages` its consumers read are the pieces they claim, and that
every cell the shape fixes holds what the shape fixes. The relations, all
over one commitment:

$$ X \;=\; G\cdot D + c \qquad\text{(the unpack matrix)} $$
$$ \textsf{Hashes} \;=\; Y \;=\; \mathrm{Keccak}\text{-}f(X)\quad\text{per instance} $$
$$ \textsf{Preimages} \;=\; X \;\oplus\; \mathrm{Shift}(Y) $$
$$ \textsf{Preimages}\big|_{\text{fixed cells}} \;=\; \text{the shape's constant} $$

**The transcript is not committed.** Only values not derivable from the
Keccak permutations are committed in `Aux`; the child's transcript —
its messages and challenges — *is* derivable, so it is read as virtual
columns: the `SC.Messages` and `SC.Challenges` tiles, which the SC
consumer's zerocheck reads.

## 2. The tile interface

**A claim exists because a consumer makes it.** The statement does not
decide any consumer's relation; it discharges the batch of claims its
consumers state, at their own points, against the one commitment. A
tile with no consumer needs no claim. The exception is the statement's
**own** assertions — the cells a prover could otherwise choose freely —
which are fixed-bytes claims made by nobody (`region::fixed`,
`hash-layout.md` §6).

| tile | consumer | side |
| --- | --- | --- |
| `Path.Hashes` | the query consumer's top boundary: the top level's digests, batched over the queries, a packed-point claim | `Hashes` |
| `Path.Children` | the steering (`lookup_encode::steering`), as `H`'s levels `d ≥ 1` | `Hashes` |
| `Leaf.Hashes` | the steering's level-0 child: each leaf's output digest | `Hashes` |
| `Path.Preimages.Left`, `.Right` | the steering, as `Aᴴ`, `Bᴴ` | `Preimages` |
| `PCS.Cols` | the query consumer's column fold | `Preimages` |
| `PCS.Caps` | the query consumer's top boundary: the child's cap, read from its transcript (a sent `Run`) | `Preimages` |
| `PCS.Row` | the query consumer's outer phase: `ũ` | `Preimages` |
| `PCS.Sel` | the query consumer's landing (the position bits at `β ‖ ρ`) and the steering: **bit-granular**, squeeze order, repeats included | `Hashes` |
| `SC.Messages` | the SC consumer's zerocheck: the child's message block | `Preimages` |
| `SC.Challenges` | the SC consumer's zerocheck: the child's challenge block | `Hashes` |
| `SC.Accs`, `SC.Digests` | the SC consumer's accumulator pair: lanes 0–3 of each transcript block that opens a chained call, and of the block before it, claimed at one point with one value ([`recursion.md`](recursion.md) §3.5) | `Preimages`, `Hashes` |

and the statement's own assertions (`hash-layout.md` §6): the capacity,
lane 16, the tails, the transcript's framing bytes and label, and the
grind bits.

**Who claims each tile in the deployed proof**
(`morps_snark::recursion::lower::lower`'s `Lowered::steps`). The consumer list is
`[Query, Path, Sc]` (`RegionStatement::consumers`):

| consumer | tiles it claims |
| --- | --- |
| `Query` | `PCS.Row`, `PCS.Cols`, `PCS.Caps`, `Path.Hashes`, `PCS.Sel` |
| `Path` | `Path.Preimages.Left`, `Path.Preimages.Right`, `Path.Children`, `Leaf.Hashes`, `PCS.Sel` |
| `Sc` | `SC.Challenges`, `SC.Messages`, plus claims on the views' bit form, `W` and `R`, and one on its committed block |

`Lowered::stand_in` — one stand-in consumer on every expressible
tile, claimed at squeezed points with no relation checked — is for a
level over data that is no child's opening, such as the base case's own
child (`recursion.md` §8).

**The opening's tiles.** A level's tape runs through its opening, the
query half recorded as tables, so the child's transcript image is its
tape's own (`absorb::place` over `Tape::transcript`), and `PCS.Row`, `PCS.Sel` and the grind
bits are tiles of it, at the items the query set reads
(`morps_core::query::QuerySet`, `hash-layout.md` §3.2); the query check reads its fold's
`α` off the SC consumer's committed block, not off a tile. The query consumer
checks queries in **squeeze order, repeats included** — exactly what
`PCS.Sel` yields — and maps each squeezed position to its column in the
deduplicated wire.

**The steering claims the Path tiles at its own point.** The four
`Path.*` tiles are local `(bit: 8, level, query)`, bit lowest — the
steering's layout `b + W·(d + L·q)`. The steering runs on packed
elements, two `F128` per digest, and its claims are packed-point claims
(§2.1) at `β ‖ r`, `r = (r_e, r_d, r_q)` its own point: `Aᴴ`, `Bᴴ` on
the two `Path.Preimages` tiles; `Children` on `Path.Children`; the leaf
on `Leaf.Hashes` at `β ‖ r_e ‖ r_q`; and `Sel` on `PCS.Sel` at
`(r_d, r_q)`, bit-granular, the tile's bit point `r_d ‖ 0 … 0`. `H` is
**defined** as the leaf digest at level 0 plus `Path.Children` above;
the verifier forms `H̃ = eq(0, r_d)·Leaf~ + Children~` and puts it into
the gate, so the leaf-end weld is the steering's. A sibling is in no
gate: a changed one is caught at its `Path.Preimages` claim. The gate is
`A + s·(A + B) + H = 0` (`s = 0`: the child is the left half), one
eq-factored zerocheck of degree 2 over every (element, level, query),
`log_bits + log_levels + log_queries` rounds. On packed elements it
implies every bit gate: each coefficient of `x^u` is
`a_u + s·(a_u + b_u) + h_u ∈ F₂` because `s` is a bit, and
`x^0 … x^127` is a basis of `F128` over `F₂`. Selector bit `i` steers
tree level `i` (leaf level 0, pairs `(2j, 2j+1)` on the LSB); with cap
depth `c`, the top `c` position bits select the cap entry, which is the
query check's. At a padded level or query the tables read zero, so the
gate holds whatever the selector says. Tested on an
honest Merkle witness and its tampers by
`morps-snark/tests/merkle_matrices.rs`, and in a level by
`morps-snark/tests/selector_statement.rs`.

**Over-covering is allowed.** A tile's box may include cells its consumer
does not read, because the consumer's weight is zero there: the two `SC`
tiles are the whole transcript box. On the `Hashes` side a box must stay
inside real instances, since a pad instance's output is `Keccak-f(0)`,
not zero. No tile on either side reads a pad instance: no claim pins a pad
(`hash-layout.md` §6), `HashLayout::of_query` refuses a layout whose
tiles would, and `regions_read_no_ghost_cell_and_no_pad_instance`
(`region::tables`) checks no tile reads a ghost cell or a pad.

**The framing bytes are an assertion.** They have no consumer, but a
prover free to choose them could grind challenges, so they are pinned:
lane 16 of every real transcript block against a per-block deferred
vector (`fixed::Kind::Framing`), and the label's slots against a second
(`fixed::Kind::Label`). The zero fill of every slot no item occupies is
the SC consumer's zerocheck's to pin, and the accumulator's two slots of
a chained block are its accumulator pair's: no absorbed bit is
unconstrained, and the split is that this statement owns the schedule's
bytes and the consumer the zero fill and the accumulators.

### 2.1 What a claim on a tile is

A **packed-point evaluation** (`region::tables`,
`morps_core::mle::packing_point` / `packing_scale`). The claim's point
has the seven bit coordinates fixed at the packing point

$$ \beta_k \;=\; \gamma^{2^k}, \qquad \gamma \;=\; \frac{x}{1+x} $$

and free coordinates over the rest of the tile's local index. Its value
is

$$ D \cdot \widetilde{\textsf{packed}}(\rho), \qquad D \;=\; \prod_{k<7}(1+\beta_k), $$

the MLE over elements of the packed 128-bit field elements, scaled by one
constant. So a selector run outputs evaluations of the **packed**
witness — packing costs no rounds — and a consumer owes one such claim
per tile. **`PCS.Sel` is the exception** (`TileSpec::bit_granular`): its
claim is the plain MLE at a point free on every coordinate.

### 2.2 The SC consumer's two tiles

The SC consumer's zerocheck reads the child's `Aux` (committed) and the
child's transcript cells (the `SC.Messages` and `SC.Challenges` tiles,
virtual). Its matrices split by column block,
`A·(Aux ‖ SC.Challenges ‖ SC.Messages)`; the `Aux` block rides the level
lincheck, and the two transcript blocks' share runs immediately after the
zerocheck as its own short sumcheck, so their tile claims reach the
selectors before the chain. That consumer is `recursion.md` §3.

## 3. The protocol, phase by phase, on one transcript

The statement runs after the cap, in the level's padded bracket. Writing
`k_P`, `k_H` and `k_F` for the `Preimages`, `Hashes` and fixed-bytes
claims (`region::pipeline`):

| # | phase | wire | rounds |
| --- | --- | --- | --- |
| 0 | the public item (key and state) read; then **the consumers, in list order**, each stating its points and binding its own values | each consumer's own | the consumers' |
| 1 | the `Preimages` claims arrive valued, bound by their consumers | — | — |
| 2 | the fixed-bytes claims (`fixed::prove_fixed`): one squeezed point `ρ`, every claim's point a prefix of it, the deferred vectors' values leaf outputs | — | — |
| 3 | the `Preimages` selector (`select::prove_select`), carrying the `Preimages` fixed claims | `ν` × `RoundPair` | `ν` |
| 4 | the split (`split::prove_split`): `σ_X`, then the state cube | 1 × `ClaimedSum` + 12 × `RoundPair` | 12 |
| 4b | the `X` half unscaled, `u = X̃(point)`; the verifier decides `scale·u = value` | 1 × `ClaimedSum` | — |
| 5 | the `Hashes` claims arrive valued, the same way | — | — |
| 6 | the `Hashes` selector, carrying the split's `Y` half and the grind claim | `ν` × `RoundPair` | `ν` |
| 7 | the chain from the landed claim's terms | the chain's wire | `24(ν + 9) + (ν + 12)` |
| 8 | the round map's accumulation | the chain's fold wire | `2·12` |
| 9 | the statement's folds — the child's `level.system`'s, the owed cubes' — on one schedule | `FoldScalar`s | the schedule's |

Phases 7 and 8 are one call: the chain accumulates its own map
(`keccak-gkr.tex` §7, `matrix-folding.md` §7). Phase 9 is
`recursion.md` §5.

**`σ_Y` is derived, not sent.** It comes out of the split as `γ + σ_X`
from two values already bound; re-absorbing it would be redundant, and in
a padded run it is an affine form no sponge can absorb.

**Claims arrive bound** (`region::bind`). No protocol of the statement
absorbs a value it was handed: a claim's value is either **chained**, out
of an earlier sub-protocol on the same transcript whose prefix bound it,
or **fresh**, witness-dependent and unseen, and then the caller sends it
as a phase of `ClaimedSum` messages in batching order before the protocol
squeezes its first challenge (`bind_values`). The selector squeezes its
`λ` after that, which makes the `(k−1)/|F|` union bound over its batch
sound; the split publishes its own `σ_X` inside its phase; the pipeline
binds no value, since the region values are bound by the consumers that
make them. Values cross the wire; regions and points do not: a region
comes from the layout, which the statement binds, and a point is
squeezed from this transcript.

**The `Hashes` selector replaces a merge.** Its batch brings the
`Y`-side claims at different points into the one entry the chain's output
layer consumes, in the same form — an instance point, a state weight as
terms (`hash-layout.md` §7.1), a value.

**The claims arrive valued.** Every value is bound by the consumer that
makes it, inside its own phase; the pipeline binds none of them, and
nothing about a claim's region or point is absorbed.

## 4. Where each leaving claim is discharged

**The claim on `X`.** `D` is committed and `X` is virtual, so an
evaluation claim on `X` is a claim row on the unpack matrix over the
level's witness, `X̃(p) = ⟨eq(p)ᵀG, w⟩ + c̃(p)` (`hash-layout.md` §8.2).
The split's `X` claim is discharged inside the run (phase 4b): the prover
sends `u` unscaled, the verifier decides `scale·u = value` — never
inverting a scale, which would be a leaf call undefined where the scale
vanishes — and `u` rides the chain's witness layer as a
restated claim. So **one** row leaves on `keccak.x_gather`: the chain's
witness claim at the witness layer's landing point, hosted there
(`matrix-folding.md` §13.10).

**The round map's claim** leaves from the chain's accumulation
(`region::pipeline::map_claim`).

**The fixed-bytes values.** Each deferred vector's value is its
`keccak.fixed_contract` leaf's, carried by the accumulator as an owed
claim; nothing on the proof's path evaluates the vectors. No level
declares a deferred vector.

**The tiles' claims** are consumer inputs, not outputs: they arrive bound
by the consumers that make them (phase 0) and the statement discharges
them.

## 5. `StatementHost` for this statement

`RegionStatement::host`, over the configuration
`morps_snark::recursion::lower::Lowered::config`:

```text
hosted       [ unpack (G) ]                     + [ V·(I⊗Φ) ]     with an SC consumer
  order      [ prover::witness_round_order(ν) ] + [ its rounds ]
folded       [ keccak.m ]                       + [ W, R·(I⊗Φ) ]
  dims       [ (12, 12) ]                       + their own cubes
cells, cell_claims   the SC consumer's committed block and its one claim
```

- **The unpack matrix is hosted** on the chain's witness layer, the
  sumcheck over exactly `X`'s index, which runs after the commitment.
- **The views' bit form is hosted** on the SC consumer's rounds.
- **`keccak.m` is folded** by the chain's own accumulation, at
  `(12, 12)`.
- **`W` is folded** by its own fold on the same schedule, and **`R`** is
  accumulated on the SC consumer's own rounds, each at its own cubes.
- **No shift matrix**: the `Preimages` split carries the block shift as
  `InstanceFactor::Successor`, its successor pairs' expanded evaluation, a
  formula the tape records as its nodes (`pcs-verifier-artifact.md`
  §10.9).

The per-matrix table — rows and columns, which sumcheck carries each —
is `global-circuit.md` §4.

## 7. Open

1. **A class's payload length must be shape.** `hash-function.md` §4.1's
   rule 2 zero-fills a single-block hash to byte 128, so two payloads,
   one a zero-extension of the other inside the block, hash alike unless
   the class's length is fixed. It is (`HashClass::payload_len`, a
   function of the child's shape); state it as an invariant of every
   class rather than relying on it.
2. **Who must not re-absorb a claim's value.** The selector needs a
   claim's value bound before its `λ`; the lincheck reads the same
   number as its row's value much later. Nothing may absorb it twice
   (`transcript.md` §2): each redundant element costs the recursion rate
   bytes to hash.
