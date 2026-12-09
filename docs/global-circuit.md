# The global circuit

**Status:** normative overview of the statement one level proves, as the
code runs it: the committed objects, the virtual tables read off them,
every sumcheck that joins them, and which sumcheck hosts each matrix's
claims. Code wins until this doc is fixed. Each piece is specified in
the doc its row names; this one says how they fit together.

**Scope.** One level of the recursion, padded (`mode::Pads`,
`MORPSA20`): the deployed proof (`morps_snark::recursion::proof`) and every
level of the fixed point. The zero knowledge — one pad per sent element,
the compiled verifier system `[U;A;B]` and its two sumchecks — is
[`zk-pads.md`](zk-pads.md) and the opening's
[`zk-lincheck.md`](zk-lincheck.md); it adds committed cells and the
system's rounds, not tables or edges; every protocol below runs in its
textbook form. The SC consumer's internals are [`recursion.md`](recursion.md).

---

## 1. The picture

One box per table. An arrow is a sumcheck: it points from the table a
claim is *about* to the table(s) it is reduced *to*. Everything ends at
the one commitment, opened once.

```
 the consumers state claims on tiles ─────────────────────────────────────
   Query  (S6–S9)   ──▶ PCS.Row · PCS.Cols · PCS.Caps · Path.Hashes · PCS.Sel
   Path   (S10)     ──▶ Path.Preimages.{Left,Right} · Path.Children
                        · Leaf.Hashes · PCS.Sel
   Sc     (S14)     ──▶ SC.Messages · SC.Challenges
                        + V (claim row), R (own),
                          the committed block, the owed claims

 the selector pipeline discharges the tiles ──────────────────────────────
   Preimages tiles + fixed-bytes claims ──S15 Preimages selector──▶ Preimages
   Preimages = X ⊕ Shift(Y)             ──S16 split──────────────▶ X, Y
   Hashes tiles + the split's Y half    ──S17 Hashes selector────▶ Y = Hashes

 the chain walks Y down to X ─────────────────────────────────────────────
   Y ──S2 output layer──▶ w₂₃ ──S3 ×23──▶ … w₀ ──S4 witness layer──▶ X
        the 23 interior layers and the witness layer defer their
        terminals as claims on keccak.m; S5, the chain's accumulation,
        folds them into one

 the statement's folds, on one schedule (S18) ─────────────────────────────
   level.system's fold · one fold per owed cube

 everything lands on one commitment ──────────────────────────────────────
   Aux     the children's verifier cells       ◀── V's claim row
   D       the dense permutation inputs        ◀── X, through the unpack G
   block   the SC consumer's committed block   ◀── a tensor claim
   pads    one pad per sent element, the system run, the free cells
                                               ◀── K₁, K₂, the hidden half
            │  S12 level lincheck — every claim row over the witness cube;
            │  then the compiled system (λ · phase one · phase two)
            ▼
          w̃(r) + K₁, K₂, the hidden half + the block claims
            │  S13 the opening: λ · ring switch · rounds · ū · queries
            ▼
          the proof, whose transcript, columns and paths are
          its parent's workload
```

The loop at the foot is the architecture: a child's opening produces
exactly what its parent's consumers read. Its
transcript, opened columns and Merkle paths become permutation instances
of the parent's `X`; its verifier becomes the parent's `Aux`.

---

## 2. The tables

`C` = committed (a region of the one grid); `V` = virtual (no one
commits it; only evaluations of it are claimed).

**Dimensions.** `ν` instance bits (one per permutation), 12 state bits
per instance (`layout::STATE_VARS`); `K` the arity (children per level).

| table | kind | what it is | source |
| --- | --- | --- | --- |
| `D` | C | the dense string of real permutation inputs: live lanes only, class by class | `morps_iop::keccak::dense`, [`hash-layout.md`](hash-layout.md) §8 |
| `X` | V | the padded permutation-input table `X = G·D + c`: `G` the unpack matrix (`keccak.x_gather`), `c` the shape's constant | `dense::dense_gather_artifact_in`; [`keccak-gkr.tex`](keccak-gkr.tex) §3 |
| `w₂₃ … w₀` | V | the chain's layer tables, `w_i = m(χ(w_{i−1}) + rc)`, `w₀ = m·X` | [`keccak-gkr.tex`](keccak-gkr.tex) §5 |
| `Y` = `Hashes` | V | the permutation outputs | `region::tables` |
| `Preimages` | V | `X ⊕ Shift(Y)`: every hash's message, the `Y` side read one block back along the instance axis (`msg_j = X_j ⊕ Y_{j−1}`, `Y_{−1} = 0`); the shift in closed form | `region::shift`, [`hash-layout.md`](hash-layout.md) §6 |
| tiles | V | named pieces of `Hashes` and `Preimages` that a consumer claims (`region::layout::TileSpec`) | [`selector-level.md`](selector-level.md), [`recursion.md`](recursion.md) §1.1 |
| `Aux` | C | the children's verifier cells, one field cell per committed product or tie cell, 128 bits each, child `c` at an aligned block; before `D` in the witness | `proof::AuxRun`, [`recursion.md`](recursion.md) §2.4 |
| `Az │ Bz │ Cz` | V | the child verifier's views over its rows | `morps_snark::wiring::padded::Views` |
| the block | C | the SC consumer's committed block: the child's deferred outputs, parent scalars and challenges | [`recursion.md`](recursion.md) §3.2 |
| pads, the system run, free cells | C | one pad per sent element in dyadic runs, the system's pads `h`, `h′`, `h_y`, the free cells `d_A`, `d_B`; no committed product | [`zk-pads.md`](zk-pads.md) §2.1 |

**Tables that are deliberately not here.**

- **The message table.** `msg_j = X_j ⊕ perm(X_{j−1})` is a function of
  `X`, so committing it would duplicate it and make the link claims
  self-satisfying ([`recursion.md`](recursion.md) §12). It is the
  virtual `Preimages`.
- **The transcript's cells.** The child's messages and challenges are
  derivable from the permutations, so `Aux` does not commit them: the SC
  consumer reads them as the tiles `SC.Messages` and `SC.Challenges`.
- **The query selectors.** The query positions are squeezed bits, the
  tile `PCS.Sel` of `Hashes`.
- **The cap.** The child's cap is its transcript's first messages, the
  tile `PCS.Caps`; no class hashes a cap.
- **The Merkle sibling.** The unselected half of a path node is in no
  constraint of the steering; a changed sibling is caught at its
  `Path.Preimages` claim.

---

## 3. The sumchecks

Rounds per sumcheck; degree is the round polynomial's before
compression. Every round is an eq-stripped round or a sum-recovery round
([`keccak-gkr.tex`](keccak-gkr.tex) §6), so no sumcheck emits a
per-round check. The ids are stable; S1 (the merge) and S11 (a
standalone gate zerocheck) are not used.

| id | sumcheck | claim about → claim on | rounds | deg | matrices | code |
| --- | --- | --- | --- | --- | --- | --- |
| **S2** | output layer | `Y` (the `Hashes` selector's landing, weight its terms) → `w₂₃` | `ν + 9` (early termination: five slices) | 3 | none: the weight folds by one call on its terms' stack | `prover::verify::run_layer` |
| **S3** | χ layer, ×23 | `w_J` → `w_{J−1}` | `ν + 9` each | 3 | `keccak.m`: the terminal is a deferred claim on `m` with the bracket on the sent slices as the column table ([`zk-pads.md`](zk-pads.md) §4.7), with the round constant as a column term | `prover::prove_layer_in`, `run_deferred_layer` |
| **S4** | witness layer | `w₀` → `X`, plus the split's `X` half and riders | `ν + 12` | 2 | `keccak.m` (deferred tail claim); hosts the unpack matrix's rows | `prover::witness_layer`, `chain::run_witness_restated` |
| **S5** | chain accumulation | 24 claims on `keccak.m` (+ the parent's and joined owed claims, committed) → 1 | 24 | 2 | `keccak.m` at `(12, 12)` | `chain::check_m_claims`, `morps_sumcheck::fold` |
| **S6** | lookup-encode, outer | the column folds' sums + `λ·T` (the cap term joined) → `(t̃, ũ)` + `(C̃ap, L̃)`, `ũ` on `PCS.Row`, `C̃ap` on `PCS.Caps` | `n_r` (+ `lg K`) | 2 | none | `lookup_encode::query` |
| **S7** | query axis | `t̃ + μ·L̃` → the position bits at the landing `ρ`: the code's row at a position is a product of factors affine in its bits, eq-stripped at the query point | `log q` (+ `lg K`) | `1 + max(n_r, cap_depth)` (+1 over `K`); the stripped tail sent as `AxisTail` | none | `lookup_encode::query` |
| **S8** | landing | each position bit's `s_b(ρ)` and the two products' partial products, bound by degree-2 relations; after `β`, `Σ_b eq(β, b)·s_b(ρ)` → `PCS.Sel` at `β ‖ ρ` (bit-granular) | none | 2 | none | `lookup_encode::query` |
| **S9** | cap-select | the top digests → `L` | none of its own: batched into S6 with a fresh `λ` | 2 | none | `lookup_encode::query` |
| **S10** | steering zerocheck | `Aᴴ + s·(Aᴴ + Bᴴ) + H = 0` over packed elements → `Path.Preimages.{Left,Right}`, `Path.Children`, `Leaf.Hashes`, `PCS.Sel` | `1 + n_l + n_q` (+ `lg K`) | 2 | none | `lookup_encode::steering` |
| — | column fold | `PCS.Cols` at the child's committed `α`, one stream a child | `ν` (the child's row bits) | 2 | none | `lookup_encode::cols` |
| **S12** | level lincheck | every claim row over the witness cube → `w̃(r)` + one residue row | `ν_witness` | 2 | columns of the unpack matrix and `V` | `morps_sumcheck::linrows`, the driver (`morps-snark`) |
| **S13** | the opening | `w̃(r)` + `K₁`, `K₂`, the hidden half + block claims → the proof | `ν_r + ν_c` (the grid's row and column bits) after `λ`, the ring switch and `r″` | 2 | Encode (the code) | `morps_pcs::ligero::protocol` |
| **S14** | SC consumer: the Hadamard sumcheck with the vector MLEs' stripped riders, two view rounds, the short sumcheck | the child's rows (its opening's contraction among its gates), its vector MLEs `p̃`, `x̃`, the rest shares and `ũ(ξ)` → `V`, `R`, `SC.Messages`, `SC.Challenges`, the block, the owed claims (the child's `level.system` among them) | `ν_view + lg K`, then 2, then `7 +` `R`'s element bits | 3 (every Hadamard round a `GateRound`; the landing sends `A`, `B`, `C`, `P = A·B` and the four shares), the vector riders 2 / 2 | `V`, `R` | `morps_snark::recursion::sc`; [`recursion.md`](recursion.md) §3 |
| **S15** | `Preimages` selector | every `Preimages` tile claim and the fixed-bytes claims → `Preimages` at one point | `ν` | 2 | none: accessor weights in closed form | `region::select` |
| **S16** | split | `Preimages` → `X` and `Y` (the shift folded in) | 12 | 2 | none | `region::split` |
| **S17** | `Hashes` selector | every `Hashes` tile claim + the split's `Y` half + the grind bits → `Y` at one point | `ν` | 2 | none | `region::select` |
| **S18** | the statement's folds, one schedule | the claims on the child's `level.system` and on each owed cube → one claim per object | the longest fold's | 2 | `level.system`, the owed objects | `morps_sumcheck::fold::Schedule`; [`recursion.md`](recursion.md) §5 |

The **fixed-bytes claims** (`region::fixed`) run no rounds: one point a
kind, each a prefix of one squeezed point, each claim
rank-1 over its box, carried into S15 (or S17 for the grind bits), and
each deferred vector's value a `keccak.fixed_contract` leaf output
([`hash-function.md`](hash-function.md) §5.1).

**Edges that are not sumchecks.**

- `X → D` is the unpack matrix alone: S4 is the sumcheck over its row
  index, and S12 takes its columns. Its claim row carries `c̃`.
- `Preimages → X, Y` carries the block shift in closed form inside S16.
- A tile is a projection of its box under an accessor, evaluated in
  closed form by the selector that batches it.
- The split's `X` claim is discharged inside the run: the prover sends
  `u = X̃(point)` unscaled, the verifier checks `scale·u = value`, and `u`
  rides S4.

---

## 4. Where each matrix's claims are hosted

**No accumulation rounds of their own**
([`matrix-folding.md`](matrix-folding.md) §13). Every claim on a matrix
rides a sumcheck the IOP already runs over that matrix's rows, and over
its columns where the matrix acts on the witness:

| matrix | CART name | placement | rows ride | columns ride |
| --- | --- | --- | --- | --- |
| the unpack `G` | `keccak.x_gather` | the level's dims | S4 | S12 |
| `V·(I⊗Φ)`, the child's views' bit form | `sc.views.bits` | the level's low corner (stacked over `K` children) | S14's shared and view rounds | S12 |
| the round map `m` | `keccak.m` | own `(12, 12)` | S5 | S5 |
| the child's `[U;A;B]` | `level.system` | own (`Placed::Own`) | S18 (its fold) | S18 |
| `R·(I⊗Φ)` | `sc.rest.bits` | own | S14's rounds | S14's short sumcheck |

The configuration is `morps_snark::recursion::lower::Lowered::config`, in
the numbering of `lower::Matrices` (`lowering.md` §4.5, M1). A matrix at the level's
dims is read by the lincheck and lands in the low corner of
`ProofConfig::dims`; a matrix at its own cubes is accumulated entirely
by the statement (`StatementHost::folded`) and need not fit the level.
Each leaves one outgoing claim, at its claim dims: the accumulator's six
([`recursion.md`](recursion.md) §6). The matrices themselves are
[`matrix-catalog.md`](matrix-catalog.md) and
[`cart-format.md`](cart-format.md).

---

## 5. One level, in transcript order

One transcript, one commitment, one opening
(`morps_snark::recursion::proof`, the driver at `morps-snark`'s root):

1. the label, then the public item (the key, then the state),
   absorbed by the constructor;
2. commit `Aux ‖ D` (the witness block), the SC consumer's block, the
   pads, the system run and the free cells; send the cap;
3. the statement (`RegionStatement`), every element sent padded:
   1. read the key and state (tape inputs 0–3);
   2. the consumers in list order — `Query` (S6–S9 and the column fold),
      `Path` (S10), `Sc` (S14) — each binding its own values;
   3. the selector pipeline: the fixed-bytes claims, S15, S16, the `X`
      half, S17, then the chain S2–S4 and its accumulation S5
      (`region::pipeline`);
   4. S18, the statement's folds on one schedule;
4. S12, the level lincheck over every claim row;
5. the compiled system ([`zk-pads.md`](zk-pads.md) §5): `λ`, phase one
   (`n_g` `GateRound`s), its landing (`SystemLanding`), phase two
   (`n_y` `RoundPair`s), `y_hid`;
6. S13, the opening: `λ`, the ring switch, the rounds, `ū`, the
   terminal; then the nonce, the queries and the grind.

What is absorbed and what is not is [`transcript.md`](transcript.md).
The wire is [`proof-format.md`](proof-format.md); the recorded verifier,
which stops at the opening's row half, is
[`verifier-artifact-format.md`](verifier-artifact-format.md).

### 5.1 Round count

At `ν` instance bits, with the region half and the chain as above:

| block | rounds |
| --- | --- |
| region half (S15, S16, S17) | `2ν + 12` |
| chain (S2–S4) | `24(ν + 9) + (ν + 12) = 25ν + 228` |
| chain accumulation (S5) | 24 |
| level lincheck (S12) | `ν_witness` |
| the compiled system | `n_g` (phase one) + `n_y` (phase two), [`zk-pads.md`](zk-pads.md) §5 |
| opening (S13) | `ν_r + ν_c`, the committed grid's row and column bits |

The consumers' and the folds' rounds are functions of the child's shape:
the query half's and the steering's grow with the child's code and query
count, S14's with the child's row index and `R`'s element cube, S18's
with the longest of its folds.

---

## 6. What leaves a level

The accumulator `(claims, owed)`: one claim per declared matrix (§4) and
one claim per object the child's deferred evaluations read that no route
of the level takes. At the fixed point that is `(5, 2)` — the five
matrices and the two fixed-bytes contractions (framing and label) — at every proof and every
arity ([`recursion.md`](recursion.md) §6). The decider ends the
recursion by evaluating each from its CART file, inside its run of the
top proof (`morps_decider::Decider::decide`).

---

## 7. Where each piece lives

| block | crate / module | spec |
| --- | --- | --- |
| S2–S5 | `morps-iop`: `chain`, `prover`, `weight`, `map` | [`keccak-gkr.tex`](keccak-gkr.tex) |
| S6–S10, column fold | `morps-iop::lookup_encode` (`query`, `steering`, `cols`) | [`additive-encode-mle.md`](additive-encode-mle.md), [`selector-level.md`](selector-level.md) |
| S14 | `morps-snark::sc`, `consumer`; `morps-core::{hadamard, wiring::padded}` | [`recursion.md`](recursion.md) |
| S15–S17, fixed-bytes | `morps-iop::region::{select, split, shift, fixed, pipeline}` | [`selector-level.md`](selector-level.md), [`hash-layout.md`](hash-layout.md) |
| S18 | `morps-core::fold`, `morps-snark::{level, owed}` | [`recursion.md`](recursion.md) §4–§5 |
| S12 | `morps-core::linrows`, driven by `morps-snark` | [`matrix-folding.md`](matrix-folding.md) §4, §13 |
| the compiled system | `morps-snark::system` (and `system::compile`), driven by `morps-snark::pads` | [`zk-pads.md`](zk-pads.md) |
| S13 | `morps-pcs::ligero` | [`zk-lincheck.md`](zk-lincheck.md), [`pcs-interface.md`](pcs-interface.md) |
| the matrices | CART files; emitters in `morps_iop::keccak::cart`, `morps_pcs::testing`, `morps_snark::recursion::cart` | [`cart-format.md`](cart-format.md), [`matrix-catalog.md`](matrix-catalog.md) |
