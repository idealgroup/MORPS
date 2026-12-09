# The family context's setup against `S + S₂`

**Status:** investigation, 2026-11-29. It accounts, object by object, for
what a client of the family `{A, P}` holds after its setup (an `A`
prover, a `P` prover and the family's verifier in one process, the
*family context*) against what `S₂` with
`A`'s application and `S` with `P`'s hold, classifies every byte of the
difference, and ranks the reductions. R1 and R4 are built (the family context's
records in `morps-snark/tests/prover_memory.rs`); the rest is not. Statements
marked *measured* are from the runs of §1, *traced* from the allocation
tracer's attribution of those runs, *modelled* are arithmetic over counted
objects, line counts are *estimates*. It follows
[`setup-memory.md`](setup-memory.md), whose steps S1–S5 and S7 are built
on the base measured here.

---

## 0. In brief

- **The family context today** keeps **20,936,991 B** (*measured*; its high-water
  22,226,851 B, 44–51 ms of setup CPU): the directory's bytes 3.76 MB, the
  family's prover objects 13.50 MB, the two roles' own sides 0.58 MB, the
  verifier 3.09 MB.
- **The same pieces at `S₂` and `S`.** `S₂` (clear, arity 2) with `A`'s
  application (class 256) keeps 7,360,559 B as a prover and 10,771,238 B
  with its directory and its verifier; `S` (padded, arity 1) with `P`'s
  (class 32) 4,394,298 B and 6,308,751 B. So:
  - against **`S + S₂` provers** (11,754,857 B) the family context is +9.18 MB:
    +2.33 MB of family in the provers, and the verifier with its files
    (6.85 MB), which a prover-only `S + S₂` does not hold;
  - against **`S + S₂` each with its verifier** (17,079,989 B) it is
    +3.86 MB.
- **The excess is representation, not the family.** Of the family context's
  9.07 MB of `V` and `R`, **4.72 MB is row-start tables padded to the whole
  row box** (one `u32` for each of $$ 2^{18} + 1 $$ rows a matrix, 7–15%
  of them nonempty); 1.81 MB is `A`'s application rows at 32 B an entry
  (8 B of it alignment padding); 0.92 MB is a second copy of the
  `P`-children `V` at its own rows. The verifier holds the decoded
  artifacts a second time (1.25 MB) and its contraction vectors at 52 B an
  entry where 4 B carries them (1.59 MB).
- **Two fixes measured** (temporary, reverted): the row table ending at the
  last nonempty row and the decider's vectors shrunk to fit take the
  family context to **18,918,851 B** (−2,018,140), `S₂` with `A`'s application to
  6,727,451 B and `S` with `P`'s to 3,690,838 B as provers; both proofs'
  bytes unchanged.
- **Reachable without a protocol change.** The ranked list of §6 (four
  changes of class A, five of class B, no format or wire change) models the
  family context at **about 11.9 MB**, within 0.2 MB of today's `S + S₂` provers.
  The floor is the same reductions at `S + S₂` (about 6.9 MB) plus the
  decider's CART files (3.33 MB), one copy of the artifacts' bytes
  (0.43 MB), the decider's own 0.18 MB and about 1.06 MB of genuinely
  family objects (§6.3).
- **Setup CPU** is 44–51 ms against 8.2 ms for the two provers at `S + S₂`
  with applications: the verifier's file hashing is 20 ms, `A`'s stacked
  SC read 10.7 ms against `S₂`'s 2.3 ms (§7).

---

## 1. Conditions

- **Base.** The setup-memory proposal's steps M0, S1–S5 and S7: one
  `FamilySetup` a family and every prover a view of it, so the post-S4
  state is measured, not modelled.
- **Harness.** A scratch copy of `morps-snark/tests/prover_memory.rs`
  (reverted): the synthetic family of `morps-snark/tests/support/synthetic.rs`
  keygen'd through its cache, and, through `cache::keygen` with
  `account_rows()` and `prepare_rows()`, the self-recursive `S₂` (clear,
  arity 2, class 256) and `S` (padded, arity 1, class 32), each a family of
  one. Every context is what the family context's record brackets: the directory
  decoded from its bytes, `FamilySetup::new`, each role's prover, the
  verifier (`Decider::new` over `cache::store_of`, `admit_family`), the
  directory less its prover keys held. "Prover-only" is
  `ProverSetup::of_family` with the directory dropped.
- **Measurement.** `--profile check-release`, every bracket on a fresh
  thread that is its rayon pool's one thread, the counting allocator, three
  runs, bytes above the bracket's start. Byte figures are the same in every
  run but the first of a process, which reads up to 1 MiB low because the
  scratch harness's mark buffer, grown before the bracket, is freed in it;
  the second and third runs are used. The family context's figures
  equal its record in `prover_memory.rs` to the byte. `uptime` load 23–87 over the session (a
  shared machine, another build running); CPU is a range of the three
  runs.
- **Attribution.** The allocation tracer of
  `.claude/skills/sumcheck-protocol/cost-table.md` §3 (each live block's
  backtrace, grouped by its first eight MORPS frames, then by the probe
  phase it was made in): its totals equal the meter's kept bytes within
  8 B in every bracket. Per-matrix figures are from a temporary print in
  `Views::assemble` and `Views::with_raw`
  (`morps-snark/src/wiring/padded/views.rs`) and in `cart::split_in`
  (`morps-snark/src/recursion/cart.rs`).

---

## 2. The account

### 2.1 By object

`W` is the family context; `S₂+A` and `S+P` the two contexts of one role; Δ is
`W` less their sum. Classes are §3's.

| object | `W` | `S₂+A` | `S+P` | Δ | why it differs | class |
| --- | --- | --- | --- | --- | --- | --- |
| directory bytes kept: CART files, with their holders | 3,326,168 | 1,473,884 | 888,527 | +963,757 | `A`'s stacked SC file (2,077,392: `V` over both groups, `R_A` over both, `A`'s rows) against `S₂`'s (1,309,168); `P`'s SC file over `A` children (909,760) against `S`'s (742,864) | D (the decider reads them) |
| directory bytes kept: artifacts, manifest | 432,648 | 195,860 | 179,041 | +57,747 | `A` and `P` verify two groups or a larger child | D (one copy; the sides' second copy is R7) |
| `V`, `R` field forms (`WeightedRows`) | 7,217,732 | 2,929,492 | 2,794,596 | +1,493,644 | five matrices against four (§2.2): the `P`-children `V` twice, `R_A` over two groups; one `V` over `A` children serves `A`'s group 0 and `P` | B (rows, the copy), D (the rest) |
| of which row-start tables | 4,718,612 | 2,097,160 | 2,097,160 | +524,292 | every matrix padded to its box; `W` has one box more | A, B |
| application rows in bit form (`Views::raw`) | 1,849,520 | 1,811,464 | 38,056 | 0 | the same 56,607 and 1,188 entries; 32 B each | B |
| lazy row indexes (`nonempty_rows`, `RawIndex`) | 1,172,616 | 849,956 | 168,540 | +154,120 | the fifth matrix's | B (with R5) |
| `level.system` decoded | 476,048 | 234,696 | 205,616 | +35,736 | both roles' systems verify larger children | D |
| artifacts decoded, provers | 1,250,095 | 569,716 | 513,652 | +166,727 | `A`'s tape verifies two groups | D |
| artifacts decoded, decider | 1,250,095 | 569,716 | 513,652 | +166,727 | the same artifacts decoded again | A (S6) |
| decider contraction vectors (`SparseColumn`) | 1,585,728 | 1,057,020 | 266,492 | +262,216 | 30,581 all-one entries at 32 B, in vectors at twice their length | A, B |
| decider leaf tables (`Tables::build`, affine MLEs) | 236,260 | 114,838 | 64,044 | +57,378 | the unpack matrices' affine MLEs, which the provers build too | B |
| decider, other admission | 14,608 | 5,912 | 5,616 | +3,080 | | D |
| lowering and hash layouts | 886,800 | 332,240 | 271,528 | +283,032 | `A`'s level is laid over two groups | D |
| own sides (level shape, the artifact's bytes copied) | 437,732 | 198,152 | 181,461 | +58,119 | 432,572 B of it is a copy of the artifacts' bytes the directory holds | A |
| unpack, dense layout, affine tables | 269,624 | 143,266 | 76,552 | +49,806 | larger dense layouts | D |
| prover keys' held objects | 190,426 | 119,630 | 56,630 | +14,166 | | D |
| contraction tables (`owed::Tables`) | 125,694 | 99,370 | 25,514 | +810 | | D |
| plans | 111,564 | 41,301 | 35,741 | +34,522 | `A` plans two groups | D |
| SC consumer shapes | 85,765 | 15,505 | 14,569 | +55,691 | the stacked consumer | D |
| PCS code, other | 17,868 | 9,228 | 8,932 | −292 | | D |
| **total** | **20,936,991** | **10,771,238** | **6,308,751** | **+3,857,002** | | |

The rows sum to the traced totals (`W` 20,936,991, `S₂+A` 10,771,246,
`S+P` 6,308,759); the table's totals are the meter's. As provers alone
(the directory and the verifier out) `W` keeps 14,106,742 B against
7,360,559 + 4,394,298 = 11,754,857 B: +2,351,885, the Δ of the provers'
rows above.

Not in the table because nothing holds it: the prover keys' bytes (the
`morps::Setup` drops them), the transcript images, the per-group
`R` (cut from the stacked one when a proof reads it,
`StackedMats::group_rest`), the one-group SC files S1 deleted, a second
copy of any CART file (S2).

### 2.2 The matrices

*Measured* (`Views::assemble`'s print). Rows are $$ 2^{2+\nu} $$, the
row-start table one `u32` more; "nonempty" is rows with a field-form
entry.

| matrix | held in | $$ \nu $$ | cells / elements | entries | nonempty rows | last nonempty | bytes | row starts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `V` over `A` children (`P`'s SC file) | `W`: `A`'s group 0 and `P` | 16 | 13 | 44,459 | 20,738 | 158,392 | 1,500,824 | 1,048,580 |
| `R_P` | `W` | 16 | 16 | 45,211 | 26,477 | 217,634 | 1,459,696 | 1,048,580 |
| `R_A`, stacked over two groups | `W` | 16 | 17 | 92,343 | 39,043 | 217,634 | 1,882,652 | 1,048,580 |
| `V` over `P` children, at the stacked rows | `W`: the stacked consumer | 16 | 13 | 38,442 | 17,440 | 153,855 | 1,448,608 | 1,048,580 |
| `V` over `P` children, at its own rows | `W`: `A`'s group 1 | 15 | 13 | 38,442 | 17,440 | 88,319 | 924,320 | 524,292 |
| `V` over `S₂` children | `S₂+A` | 16 | 13 | 38,479 | 17,249 | 153,994 | 1,448,440 | 1,048,580 |
| `R_A` | `S₂+A` | 16 | 16 | 47,958 | 28,083 | 216,608 | 1,480,708 | 1,048,580 |
| `V` over `S` children | `S+P` | 16 | 13 | 37,126 | 16,438 | 145,558 | 1,436,672 | 1,048,580 |
| `R_P` | `S+P` | 16 | 15 | 33,406 | 20,842 | 208,063 | 1,357,580 | 1,048,580 |

A matrix's bytes are its row starts, two `u32` an entry (the read slot and
the coefficient slot), a `u32` a distinct column and 16 B a distinct
coefficient (51 to 159 of them). `WeightedRows::from_csr` and
`WeightedRows::from_walk` (`morps-sumcheck/src/matrix/sparse.rs`) pad the
row starts to the box, though the type's own contract is that rows past
them are zero (`WeightedRows::span`). The CART file stores the same rows
as `(row, start)` pairs.

`A`'s application rows are 56,607 bit-form entries over 27,223 rows,
17,787 distinct columns and 71 distinct coefficients; `P`'s 1,188 over
561, 65 coefficients. Each is a `(u32, u32, F128)`, 32 B with alignment.

---

## 3. Every excess byte classified

Against the provers of `S + S₂` the family context's excess is the verifier and
its files (6.85 MB) and the family in the provers (2.35 MB); against both
contexts it is §2.1's Δ (3.86 MB). Each class below is of bytes in `W`;
the same classes apply inside `S₂+A` and `S+P` and §6 gives each fix's
saving at all three.

**(A) Removable with existing mechanisms, no wire change.**

- **Row starts padded past the last row** (1,411,580 B in `W`,
  *measured*): the two constructors stop at the last nonempty row; every
  reader already treats rows past the table as zero.
- **The decided artifacts decoded twice** (1,250,095 B): the decider's
  `Admitted` holding the setup's decoded content, [`setup-memory.md`](setup-memory.md)'s
  S6, not yet built.
- **The decider's vectors at twice their length** (606,560 B,
  *measured*): `SparseColumn::of` (`morps-decider/src/leaf.rs`) collects by
  push and dedups without shrinking.
- **The artifacts' bytes copied into each role's side** (432,572 B,
  *traced*): `setup::side` copies `family.artifact(role)` into `Recorded`
  though `morps::Setup` keeps the directory, which holds them; a trusting
  prover reads them only in `ProverSetup::records`.

**(B) Removable with a small new mechanism, no wire change.**

- **Row starts for empty rows** (after A: 3,343,356 B of row starts for
  121,138 nonempty rows; 2,990,076 B for 103,698 once the copy below is
  gone): a row table of nonempty rows only, the CART file's own pair form,
  its row ids shared with `nonempty_rows`.
- **Application rows at 32 B** (1,849,520 B): the coefficient interned
  (71 distinct), 12 B an entry; or the entries' row and column dropped,
  since `RawIndex` already holds both.
- **The `P`-children `V` held twice** (924,320 B and its 69,760 B row
  index; 823,068 B after A):
  `cart::split_in` builds the block at the stacked rows and, for a group
  narrower than the widest, the same entries again at its own rows
  (`held_or_built` over the `back` walk). One copy with a row remap.
- **The decider's vectors as values** (about 984 KB after A): every
  entry is one, so the rows alone (`u32`, the largest is 25,060,991) carry
  them in 122,324 B.
- **The unpack matrices' affine MLEs built twice** (about 195 KB,
  *traced*): `Matrix::affine_mle` (`morps-cart`) is called by the decider's
  `Tables::build` and by `UnpackMatrix::from_file`; a store-level cache by
  content hash would serve both, both crates depending on `morps-cart`.
  It makes the decider read an object the prover side built from the same
  bytes, which is the same trade as S6.
- **Folding `V` and `R` from the CART bytes** ([`setup-memory.md`](setup-memory.md)
  §3.3's deferred lever): after the items above it would save about 2 MB
  more (the coefficient slot and the row table, *modelled*), at the cost
  of every kernel reading the file's exceptions; not needed for the
  target.

**(C) Needs a protocol, format or policy change.** No memory item needs
one. The verifier's 20 ms of file hashing at every start is CPU, and only
a trusting verifier removes it, which [`setup-memory.md`](setup-memory.md)
§12 decision 5 declines.

**(D) Irreducible for the family.**

- **The decider's CART files** (3,325,376 B): the decider evaluates every
  leaf from the files by content hash, the second implementation the
  provers are checked against ([`AGENTS.md`](../AGENTS.md) §8). A client
  that accepts incoming `P` proofs must decide them, so it holds them; a
  prover-only `S + S₂` does not.
- **Both roles' matrices.** `A` folds `P`'s children's claims and `P`
  `A`'s, so each role's `V` and `R` must exist; post-S4 they exist once.
  After A and B they cost what `S₂`'s and `S`'s do in the same form, plus
  the second group: `R_A`'s columns over both groups (92,343 entries
  against 47,958), the `P`-children `V` block (38,442 entries), and `V`
  and `R` over `A` children larger than over `S₂`'s or `S`'s children (an
  `A` child's own `Aux` is 7,094 cells). One `V` over `A` children serves both `A`'s group 0 and `P`, which
  saves a matrix.
- **The two-group level's objects**: lowering and layouts (+283,032 B),
  plans (+34,522), the stacked consumer's shapes (+55,691), decoded
  artifacts (+166,727), `level.system` (+35,736).

---

## 4. Why each role is above its single-key level

### 4.1 `A` against `S₂` with `A`'s application

*Traced*, by the phase each object was built in (`objects_of` of `A`,
then its side), against the same phases of `S₂+A`:

| part | `A` in `W` | `S₂+A` | Δ |
| --- | --- | --- | --- |
| `A`'s SC read (`h.setup.vr`): `R` and its application rows, `V` blocks, their indexes | 7,088,325 | 5,606,369 | +1,481,956 |
| the `V` over its group 0 children, read in `P`'s phase and shared | 1,500,824 | (in the row above: 1,448,440) | |
| lowering and unpack (`h.setup.lower`, `h.setup.unpack`) | 615,923 | 370,353 | +245,570 |
| decoded artifact | 685,803 | 569,716 | +116,087 |
| own side | 377,821 | 309,553 | +68,268 |

Inside the SC read:

- **The second group's `V`** is the whole of it that `S₂` lacks: the
  `P`-children block at the stacked rows (1,448,608 B) **and** the same
  matrix at its own rows (924,320 B). The stacked object and the per-group
  object are both held for group 1; for group 0 the block is at the widest
  rows and is the `V` `P`'s file already holds (`held_or_built` finds it),
  so it is held once.
- **The stacked `R`** is one matrix of 92,343 entries over $$ 2^{17} $$
  element columns (1,882,652 B) against `S₂`'s 47,958 over
  $$ 2^{16} $$ (1,480,708 B): +401,944 B, of which none is row starts,
  since both share one row box. It is not a copy of per-group `R`s: no
  per-group `R` is held.
- **The application at class 256** costs the same in both: 56,607
  bit-form entries (1,811,464 B) and their `RawIndex` (559,720 B,
  `nonempty_rows` excluded). The rows live in `R`'s bit form and in the SC
  file's bytes, nowhere else: not in `AppRows` (the setup builds it from
  the shape alone) and not in `V`.
- **Clear against padded** is not a cost: clear `S₂` keeps 3,634,351 B
  and padded 3,676,830 B (*measured*, `prover_memory`).
- **The two-group layout** is the lowering's +245,570 B and the plans' and
  consumer shapes' 90 KB.

### 4.2 `P` against `S` with `P`'s application

| part | `P` in `W` | `S+P` | Δ |
| --- | --- | --- | --- |
| `P`'s SC read: `V` over its children, `R_P`, `P`'s application rows | 3,236,612 | 3,015,713 | +220,899 |
| lowering and unpack | 331,732 | 282,615 | +49,117 |
| decoded artifact | 570,268 | 516,492 | +53,776 |
| own side | 206,027 | 213,558 | −7,531 |

`P`'s children are `A` proofs, whose `Aux` is larger than `S`'s children's:
`V` has 44,459 entries against 37,126 and
`R_P` 45,211 over $$ 2^{16} $$ elements against 33,406 over
$$ 2^{15} $$. `P`'s application's 1,188 rows are the same in both. Nothing of `P`
is held twice. `P`'s fold of `A`'s matrices reads `A`'s objects, which
`W` holds once; in a prover-only `P` process they are `P`'s cost, by the
same rows as §4.1.

---

## 5. The decider in the family context

*Measured*: the verifier keeps 3,091,716 B above the setup and peaks
4,282,504 B (`store_of` 19.9 ms CPU and 2,170,012 B transient,
admission 5.0 ms). Its CART bytes are the directory's (S2), not a copy.
What it holds:

| object | bytes | the setup's copy | can the decider read the setup's? |
| --- | --- | --- | --- |
| artifacts decoded (`Admitted`) | 1,250,095 | the same content, decoded by `typed_role` | yes: S6, an `Arc<Content>` both hold; the decider still validates what it admits |
| contraction vectors (`SparseColumn`, three of 10,816, 10,816 and 8,754 entries, three of 65) | 1,585,728 | the same vectors as `FixedVector` bits in the prover key's objects and `owed::Tables` | not as a type: the decider depends on `morps-field`, `morps-core`, `morps-cart` and `morps-artifact` only; its own form shrinks to 122 KB (§3 B) |
| leaf tables: unpack affine MLEs and resolved nodes | 236,260 | `UnpackMatrix::from_file` builds the same `AffineMle` | yes, by a store cache keyed by content hash (§3 B) |
| other admission | 14,608 | | |

So a family context's decider cannot share the provers' objects entirely: its
evaluations read the files by content hash, by design. After S6 and §3's
fixes it keeps about 0.18 MB of its own beside the files (*modelled*).

---

## 6. Reductions

### 6.1 Ranked

Bytes are kept bytes in `W`, then at `S₂+A` and `S+P` as provers (or as
contexts, where the object is the decider's), each after R1 and R4 where
they overlap and after R6 for R5. None changes a byte on the wire: R1 and R4 are
*measured* with both proofs' files hashed (`bob.receive` 96,215 B and
`alice.prepare` 82,135 B, equal to the fixture's and decided by the
family context's verifier); the rest change in-memory forms only.

| # | change | class | `W` saves | `S₂+A` / `S+P` save | evidence | Rust lines | risk |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R1 | the row-start table ends at the last nonempty row (`WeightedRows::from_csr`, `from_walk`) | A | 1,411,580 | 633,108 / 703,460 | *measured* | about −2 +2 | low: the type's doc says "every row held" and must say rows past the table are zero; an output sized by `rows_held` must be sized by the box (`Views::on_cells`, a test helper) |
| R2 | the decided artifacts once (S6) | A | 1,250,095 | 569,716 / 513,652 (contexts) | *traced* object | +40 −20 ([`setup-memory.md`](setup-memory.md) §11) | low |
| R3 | the application rows' coefficient interned, 12 B an entry | B | 1,155,900 | 1,132,140 / 23,760 | *modelled* from counted entries | about 30 (`views.rs`) | low: kernels read a coefficient through a table |
| R4 | `SparseColumn` shrunk to fit | A | 606,560 | 439,168 / 12,512 (contexts) | *measured* | 1 | none |
| R5 | a row table of nonempty rows (start a nonempty row, ids shared with `nonempty_rows`) | B | about 2,313,000 | about 1,190,000 / 1,180,000 | *modelled* (§2.2's counts) | about 80 (`sparse.rs`, `views.rs`) | medium: `span(r)` for an arbitrary row becomes a search; `Views::mle_rows` and the conjugate blocks scan row ranges and must walk the pairs; prover CPU must be measured beside the proofs |
| R6 | one copy of the `P`-children `V` | B | 823,068 | 0 / 0 | *measured* object | about 40 (`cart.rs`, the group's run) | medium: the group-1 consumer reads rows at its own row bits |
| R7 | the side does not copy its artifact's bytes | A | 432,572 | 0 / 0 (a prover-only setup holds no other copy) | *traced* object | about 5 | low |
| R8 | `SparseColumn` as rows only | B | about 857,000 | about 540,000 / 220,000 (contexts) | *modelled* | about 25 | low |
| R9 | the unpack affine MLEs built once for decider and setup | B | about 195,000 | not traced | *traced* objects | about 20 | low; the decider then reads a setup-built object (as R2) |
| R10 | `V`, `R` folded from the CART bytes | B, large | about 2,000,000 more | not modelled | *modelled* | 300 and more | high: every SC kernel; not needed |

**After R1–R9** (*modelled*): the family context keeps about **11.9 MB**: the
CART files 3,326,168, one copy of the artifacts' bytes 432,648, the
provers about 7.95 MB, the decider about 0.18 MB. A high-water of about
13 MB (kept plus the verifier's `store_of` transient, 1.19 MB above its
kept). R1 and R4 alone, *measured*: kept 18,918,851 B, high-water
20,208,711 B; `S₂+A` 6,727,451 B and `S+P` 3,690,838 B as provers.
Prover CPU after R1 and R4, *measured* against the setup before them
(`check-release`, one thread, nine interleaved runs, load 15–20): `S₂`
200 → 200 ms, `S` 89 → 89, clear `S₂` 191 → 190, `A` 232 → 225,
`bob.receive` 214 → 213 (medians).

### 6.2 Is `S + S₂` reachable without class C?

Yes, on paper. Against today's `S + S₂` provers (11,754,857 B) the family context
is modelled at about 11.9 MB after R1–R9, all of class A or B and none a
wire change; R1 and R4 of them are measured. The class A changes alone
(R1, R2, R4, R7: 3,700,807 B) bring it to about 17.2 MB, the figure of
`S + S₂` each with its own verifier today (17,079,989 B).

### 6.3 The floor

The same reductions apply to `S₂` and `S`: as provers they would keep
about 4.4 MB and 2.5 MB (*modelled*), so a reduced `S + S₂` is about
6.9 MB. The family context's floor in these forms is then that plus:

| remainder | bytes | why |
| --- | --- | --- |
| the decider's CART files | 3,326,168 | the decider reads every leaf from the files (§3 D) |
| one copy of the artifacts' bytes | 432,648 | the provers' records and the decider's admission read them |
| the decider's own state | about 180,000 | leaf tables and admission |
| the family in the provers | about 1,060,000 | §3 D: `R_A` over two groups, the `P`-children `V` block, the larger `V` and `R` over `A` children, the two-group lowering, plans and shapes, larger decoded artifacts |

About 11.9 MB. Below it only R10 (about 2 MB) is left without changing
what the decider reads.

### 6.4 Left ugly

The row table and the application rows are `morps-sumcheck`'s and
`morps-snark`'s general types: R1, R3 and R5 move every proof's setup,
`S` and `S₂` included, and their records ([`prover-cost.md`](prover-cost.md)
§8) move down with them. R2 and R9 make the decider read objects the
setup built; the decider still checks each against its content hash.

---

## 7. Setup CPU and proof peaks

### 7.1 Setup CPU

*Measured*, CPU, three runs, load 46–62:

| phase | `W` | `S₂+A` | `S+P` |
| --- | --- | --- | --- |
| directory decoded | 0.14–0.16 ms | 0.07 ms | 0.05 ms |
| family setup (passes 1–2) | 16.0–18.5 ms | 4.4 ms | 2.4 ms |
| of which a role's SC read (`h.setup.vr`) | `A` 10.7–11.1, `P` 1.0 ms | 2.3 ms | 0.9 ms |
| own sides | 1.6 + 0.3 ms | 0.9 ms | 0.4 ms |
| verifier | 24.3–25.4 ms: `store_of` 19.9, admission 5.0 | 12.5–14.1 ms | 6.5–6.7 ms |
| **context** | **44–51 ms** | 19–21 ms | 10.4–10.7 ms |
| prover-only | 17.9–18.3 ms | 5.3–5.4 ms | 2.8–3.0 ms |

Without applications `S₂` (clear) takes 3.2–3.3 ms and `S` 2.2–2.3 ms.
`A`'s SC read inside `cart::split_in` (*measured*, timed prints): `R`'s
read and its application rows 2.5 ms, the bounds checks over `R`'s padded
row box 2.2 ms, one walk of the whole stacked `V` a group (1.7 and 2.9 ms
with the block's build), the own-rows copy 1.9 ms, `R`'s indexes 1.2 ms.
R6 removes the copy, one walk serving both groups the second walk, and R1
shortens the checks: about −5 ms, so the family setup near 12 ms. The
verifier's 20 ms is `store_of` hashing and validating the 3.33 MB of
files at every start (§3 C).

### 7.2 Proof peaks

From the records (`prover_memory`'s run at this base): `A` with its
application 21,372,390 B (step 25,515,595), `P` with its application 14,762,644 B
(step 17,045,621). Clear `S₂` without an application 16,120,883 B, `S` without 7,077,147 B. So `A` is
`S₂`'s within 0.6 MB; `P` is 7.7 MB above `S` without an application,
mostly `P`'s fold of `A`'s `R` with `A`'s rows (about 3.7 MB) and
its application. `S` with `P`'s application was not proved here.

---

## 8. Not measured, not checked

- **R2, R3, R5–R10 are modelled**; R1 and R4 are built, measured and
  gated, their wire held by every pin.
- **The synthetic family only**: no other application's directory is
  measured here.
- **`S` with `P`'s application**: its proof peak; its setup is
  measured.
- **Validating setups, wasm, more than one thread**: not measured.
