# Soundness plan: from 100 to 124 bits

**Status:** plan, agreed 2026-12-01. Steps 1, 3 and 4
(the deployed target 120 bits) are built, and step 4's prerequisite
`ū` before the column rounds; nothing else below is built unless a
step says so. §1's "today" is the plan's starting point. Figures are per challenge (round by round), at `S₂` unless noted,
and are modelled from the formulas of [`pcs-interface.md`](pcs-interface.md)
§9 and [`accumulation-soundness.md`](accumulation-soundness.md) §2 unless
marked measured.

## 1. Where the bits go

Four terms set a level's soundness. The level is the least of them.

| term | set by | today | fix | ends at |
| --- | --- | --- | --- | --- |
| challenge error | round degree or batch width, over the field | 102.5 (the fixed-bytes point) | independent batching coordinates (step 1) | 124.3, the query-axis rounds |
| proximity gap | bad fold challenges | 99.2 (the [DKT26] fold round) | BEEP (eprint 2026/2930) and a fold grind (step 3) | any target up to 127 |
| list loss | `log₂ L ≈ 4.5` off every challenge after the commitment | 4.5 bits | an early out-of-domain sample (step 2) | zero, if the argument holds |
| distance | agreement to the power of the query count | 31 queries, 16-bit grind | more queries (step 4) | any target |

The field is `F_2^128`, so a degree-`d` round can never beat
`128 − log₂ d`. The degree-3 rounds stop at 126.4 and the query-axis rounds
(degree 10 at `S`, 12 at `S₂`) at 124.5 and 124.3.

## 2. Decisions

- **No grind on sumcheck or batching challenges.** The plan stops at 124.3.
- **A grind on the six fold challenges is accepted.** It is the query
  grind's mechanism on six more challenges, about a millisecond.
- **Scalar BEEP, not the affine fold.** The affine fold reaches 127 on the
  fold round without a grind, but costs about 0.8 KB more proof and about
  3,000 gates a child, and its theorem bounds the bad challenges jointly,
  so its two challenges cannot be drawn in separate rounds as stated.
- **Committed products in the query check are out of scope.** They would
  lift the last row from 124.3 to 126.4.

## 3. Targets

Every row has step 1 and scalar BEEP.

| target | also needs | fold grind |
| --- | --- | --- |
| 112 | nothing | none |
| about 120 | nothing | about 8 bits |
| 124 | the list-loss fix | about 12 bits |

The rows share one wire format; only the grind difficulty and the query
count differ.

## 4. Steps

### Step 1. Independent batching coordinates — built

A batch of `2^ℓ` claims is weighted today by one squeezed element and its
Frobenius conjugates, which costs `(2^ℓ − 1)/|F|`. The widest is the
fixed-bytes point `r` at `ℓ = 20` (`S`) and `21` (`S₂`): 108 and 107 bits,
102.5 after the list loss. Step 1 draws `ℓ` independent coordinates, two
from each digest, and weights the batch by their eq tensor: `ℓ/|F|` at
worst, above 124 for every `ℓ` in the protocol.

| site | `ℓ` (`S` / `S₂`), measured by probe |
| --- | --- |
| fixed-bytes point `r` | 20 / 21 |
| `τ_tie` | 10 |
| system `λ` | 6 |
| `μ` | 5 |
| selector batches | 3–5 |
| fold-schedule batches | 3 / 3–4 |
| χ `σ_x`, 24 layers | 3 |
| opening `λ`, `(g, g²)` | 3 |

Cost: `⌈ℓ/2⌉ − 1` more permutations a site, about 50–70 a level, no proof
bytes. The verifier builds each table by doubling
(`morps_core::mle::eq_table_in`). The transcript pins move. This step
alone does not raise the level, which stays at the fold round.

**As built** (measured with `fixed_point what_if`, `check-release`):
every site above but the opening's `λ` draws independent coordinates
(the numbers below before the system batch's amendment).
`S`: 73,912 B unchanged, FS blocks and permutations a child +44 (933 →
977, 1,336 → 1,380), own `Aux` 5,474 → 5,473, multiplications 7,357 →
7,369. `S₂`: 93,192 B unchanged, +45 (1,106 → 1,151, 1,540 → 1,585), own
`Aux` 6,117 → 6,113, multiplications 8,163 → 8,152. Both fixed points
close; the pinned declared capacities move (`S` 6,252 → 6,111, `S₂`
6,595 → 6,452; clear 5,182 → 5,553 at 26 committed rows, and 5,865 →
5,908). The clear `S` grows a committed row, 68,664 → 69,160 B; no
other proof size moves.

- **The system's own check batch** (`system::compile::pass`, `ℓ = 6`),
  which the probe missed, draws independent coordinates too (amended): `S` +2 blocks, +32 `Aux`, +57 multiplications against the
  numbers above; `S₂` +2 blocks, −6 `Aux`, −12 multiplications.
- **`ℓ/|F|` is not above 124 at every `ℓ`** taken as one challenge: the
  fixed-bytes point at `ℓ = 21` is `21/|F|`, 123.6 bits. Taken squeeze by
  squeeze, as the round-by-round analysis may take it, each squeeze fixes
  two coordinates and costs `2/|F|` (127.0); `accumulation-soundness.md`
  §2.3 states both readings.
- **The fixed-bytes claims need no union bound**: the prover escapes only
  if every false claim vanishes at the point, so the error is the widest
  claim's `m/|F|`.
- **The opening's `λ` keeps its conjugates**: at `ℓ = 3` its `7/|F|`
  (125.2) is above the plan's floor, and its zero-knowledge argument
  ([`zk-lincheck.md`](zk-lincheck.md) §2, §4.4) is stated over one `λ`.
- **`ligero/mu.rs`'s 128-conjugate chain is structural**, not a batch:
  it is the twist identity's `κ_i[w] = Sq^i(t_i)` and the effective
  coefficients `c_i·L^{2^i}` ([`zk-lincheck.md`](zk-lincheck.md) §7),
  which hold only because Frobenius is an automorphism.

### Step 2. The list loss and zero knowledge (a specification)

One document settles, before any code:

- the uniqueness argument for an early out-of-domain sample on the masked
  interleaved word, and what the sample costs on the wire (a handful of
  answers, or one a row);
- the pads for BEEP's sample answers (24 at two samples a round) and the
  opening's simulator ([`zk-lincheck.md`](zk-lincheck.md)) with them in.

### Step 3. Scalar BEEP with a fold grind — built

Two out-of-domain samples a fold round, 384 B an opening; with [DKT26]'s
count of bad challenges two samples suffice. The fold round becomes 113.2
(`S`) and 112.2 (`S₂`); the grind covers the rest. Modelled verifier
cost: about 250 multiplications and 10 transcript blocks a child.

**As built** ([`beep-opening.md`](beep-opening.md), measured with
`fixed_point what_if`, `check-release`, against): the opening prices
five classes (sample, fold round, batch, column round, queries); the
IOP's challenges lose their list loss by Lemma R
([`beep-opening.md`](beep-opening.md) §4.4, argued on paper).

| | `S` before | `S` after | `S₂` before | `S₂` after |
| --- | --- | --- | --- | --- |
| queries, grinds (query/fold) | 31, 16/0 | 32, 15/0 | 31, 15/1 | 31, 16/0 |
| proof bytes | 73,912 | 75,624 | 93,192 | 93,992 |
| FS blocks | 979 | 994 | 1,153 | 1,168 |
| permutations a child | 1,382 | 1,410 | 1,587 | 1,602 |
| own `Aux` | 5,507 | 5,696 | 6,110 | 6,412 |
| verifier multiplications | 7,423 | 7,588 | 8,137 | 8,460 |

`S₂`: +384 B of answers, +512 B of `ū` (the padding core 32 → 64, since
`t + 12 ≤ q`), −96 B of fold nonces (the fold no longer grinds at 100
bits). `S` also takes a 32nd query (the longer `ū` lowers a query's
worth to 2.674 bits): +816 B and 13 permutations of its column and path.
The samples' own verifier arithmetic is 324 / 348 multiplications, as
modelled; `S`'s total moves less because its found shape moved (its
`Aux` capacity 6,106 → 5,886, its real hashes 248 → 256).

### Step 4. The fixed points at 120 bits — built

The default target (`security::Target::Bits120`) is 120: the finder's
default search and every default admission check read it. The 100-bit
target stays deployed beside it (`Target::Bits100`): the same
opening at 32 or 31 queries and no fold grind. The query grind budget stays 16 bits; the fold
rounds grind what BEEP leaves (7 bits at `2^15`, 8 at `2^16`,
[`beep-opening.md`](beep-opening.md) §6.4); no sumcheck or batching
challenge grinds. No format changes: only query counts, grinds, shapes,
capacities and what hashes them.

**As built**, measured (`fixed_point`, `what_if`, `check-release`;
before and after on one machine):

| | `S` before | `S` after | `S₂` before | `S₂` after |
| --- | --- | --- | --- | --- |
| queries, grinds (query/fold) | 32, 15/0 | 39, 16/7 | 31, 16/0 | 39, 14/8 |
| committed rows (of the box) | 28 + 5 (32) | 31 + 5 (32) | 34 + 4 (64) | 38 + 4 (64) |
| proof bytes | 75,624 | 87,320 | 93,992 | 107,112 |
| FS blocks | 994 | 1,064 | 1,168 | 1,209 |
| permutations a child | 1,410 | 1,532 | 1,602 | 1,755 |
| own `Aux` | 5,696 | 6,155 | 6,412 | 6,557 |
| verifier multiplications | 7,588 | 8,124 | 8,460 | 8,665 |
| declared capacity | 5,886 | 6,281 | 6,533 | 7,074 |
| weakest opening class | queries, 100.15 | fold round, 120.24 | queries, 100.6 | fold round, 120.23 |
| clear: queries, grinds | 31, 14/0 | 38, 15/7 | 31, 14/0 | 38, 15/8 |
| clear: proof bytes | 69,480 | 78,680 | 90,248 | 100,632 |
| clear: FS blocks, own `Aux`, multiplications | 979, 5,403, 7,261 | 1,019, 5,463, 7,305 | 1,158, 6,116, 8,096 | 1,196, 6,120, 7,980 |
| clear: declared capacity | 5,482 | 5,571 | 6,442 | 6,532 |

The `{A, P}` family (`ρ_P = 1/64` as deployed; `A` clear at arity two,
`P` padded at arity one), measured by `fixed_point`'s family tests:

| | `A` before | `A` after | `P` before | `P` after |
| --- | --- | --- | --- | --- |
| queries, grinds (query/fold) | 31, 14/0 | 38, 15/8 | 32, 15/0 | 39, 16/7 |
| proof bytes (`A₂`, `P₃`) | 95,112 | 105,624 | 83,256 | 94,232 |
| FS blocks | 1,228 | 1,270 | 1,055 | 1,094 |
| permutations a child (the analytic report's) | 1,582 | 1,682 | 1,662 | 1,764 |
| own `Aux` | 7,042 | 7,422 | 6,121 | 6,109 |
| verifier multiplications | 9,364 | 9,826 | 8,216 | 8,087 |
| declared capacity (last group) | 6,573 | 6,127 | 7,297 | 7,627 |

Bytes: the opened columns and paths grow `S` +6,336 B and `S₂` +8,672 B
(seven and eight more queries; at `S` a query is 832 B, 816 before: a
leaf three rows longer, a path a level shorter), and the stream +5,360 B
and +4,448 B: six fold nonces (96 B) and the recursive check of a child
with more queries. The query count passes 32 at every level, so that
check's query axis doubles (`2^5 → 2^6`): most of the stream's growth,
of `S`'s +459 `Aux` and +536 multiplications, and of the prover's growth
below (attributed, not traced). `P`'s `Aux` and multiplications fall and clear `S₂`'s
multiplications fall (−12, −129, −116): not traced.

Prover (`prover_memory`, `check-release`, one thread, the pinned seeds,
three runs each, load 8–20 before and 15–21 after on ten cores; CPU
seconds less the query grind):

| | before | after |
| --- | --- | --- |
| `S` | 90–91 ms | 102–105 ms |
| `S₂` | 199–206 ms | 220–224 ms |
| clear `S₂` | 186–189 ms | 198–201 ms |
| `A`, `P` | 232–237, 134–137 ms | 245–248, 137–138 ms |
| proof peak above start, `S` / `S₂` | 6.70 / 15.79 MiB | 8.35 / 15.95 MiB |
| proof peak above start, `A` / `P` | 16.57 / 11.49 MiB | 16.71 / 11.70 MiB |

The fold grind is about 70 ns an attempt on one thread
(`grind_bench`), so its expected cost is `ν·2^{g}` attempts: 6 rounds ×
128 at `S`, 54 µs, and 6 × 256 at `S₂`, 108 µs (modelled from the
measured attempt). The query grind expects `2^{16}` attempts at `S`
(4.6 ms) and `2^{14}` at `S₂` (1.1 ms, was 4.6); at the pinned seeds it
took 0 → 4 ms at `S` and 6 → 0 ms at `S₂`.

**The level's IOP challenges at 120.** The opening's five classes reach
120 by construction. The IOP's challenges after the commitment do not
grind; by Lemma R ([`beep-opening.md`](beep-opening.md) §4.4, argued on
paper) they carry no list loss, and the weakest is the query-axis rounds:
124.5 at `S`, 124.3 at `S₂`. With the loss (`log₂ L`, 4.39 at `S`, 4.46
at `S₂`) they would be 120.15 and 119.84, and the fixed-bytes point,
taken as one challenge, 119.3 and 119.2 (taken squeeze by squeeze,
122.6 and 122.5): short of 120 by at most 0.8 bits, so the target is
120 only through Lemma R.

Before step 4 the targets were measured with `what_if` (the [DKT26]
fold, 16-bit budget): 120 bits at 39 queries, `S` 84,728 B and `S₂`
106,104 B; a 128-bit count by proxy at 42 queries, 87,800 B and 108,936
B. BEEP's 384 B were not in those sizes.

**Built: `ū` before the column rounds.** The opening sends `ū`
after its last row round and before its column rounds, so the column
rounds are a sumcheck on sent data: 127 bits a round, where the list
factor held them at 122.5 and capped every shape the finder resolves.
Same bytes; `S` and `S₂` keep their bytes, blocks and permutations (own
`Aux` +2 and +3). Measured with `what_if` at a 16-bit grind budget:

| target | `S` | `S₂` |
| --- | --- | --- |
| 124 | 41 queries, fold grind 24, 87,944 B | 40 queries, fold grind 25, 107,048 B |
| 126 | 41 queries, fold grind 26, 87,944 B | 41 queries, fold grind 27, 107,992 B |

Before it, both refused at 124.

**Unblocked:** the `{A, P}` family search refused at every setting above
31 queries ("an application class of 32 hashes fits no gap of a child's
axis") on a transient round where the leaf class grew. At arity one a
class past every gap moves nothing, and `HashLayout::with_application`
now refuses only at arity above one. Measured from shapes at target 120,
grind 16 (`the_rate_sweep`, edited locally for one run): at
`ρ_P = 1/64` `A` ≤ 106,232 B (38 queries) and `P` ≤ 94,104 B (39); at
`1/256` 105,480 B and 81,800 B; at `1/1024` 105,512 B and 78,072 B. The
fold grinds the search picks there are 20 to 28 bits, ahead of step 3.

## 5. Not checked

- No prover timing at 40–42 queries; the prover figures at 39 were taken
  under load (CPU time, one thread).
- BEEP is not zero knowledge in the paper.
- The early sample's argument (Lemma R) is on paper only, and its
  extractor is not redone.
