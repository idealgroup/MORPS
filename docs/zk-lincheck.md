# Zero-knowledge opening of linear constraints

**Status:** normative spec of the zk-Ligero opening as the code runs it:
the committed layout and its mask region, the three mask constraints,
the ring switch in orbit form, the row and column sumchecks, zero
knowledge (the joint simulator and its mask-block theorem, §4.5), the
conditions D1–D7, and the terminal weight `μ̃(ξ)`. Code wins until this
doc is fixed. Last checked against code 2026-10-05.

**Where this sits.** [`pcs-interface.md`](pcs-interface.md) is the
caller's contract (the claim type `morps_pcs::Constraint`, the shape, the
transcript order); [`packing-field.md`](packing-field.md) defines the packing basis and the
two row alphabets; [`zk-pads.md`](zk-pads.md) is the
padded level whose system rows and claims reach this opening as
constraints; and
[`recursion.md`](recursion.md) is how a parent consumes an opening (§2.5,
§3). The Fiat–Shamir vocabulary is the typed channel's
([`hash-function.md`](hash-function.md) §5). Neither vocabulary is the
algebra, which is this doc's.

**Code.** `morps_pcs::ligero` (private): `layout` (`Layout`),
`constraints` (the batch of `morps_core::cs::Constraint`s
over `morps_core::cs::Grid` as the one constraint source), `commit` (the commitment), `protocol` (the prover
`prove_committed` and the verifier's halves `verify_row_half` /
`verify_query_half`, the leaves, the batch coefficients), `mu`
(`μ̃(ξ)`), `twist` (the twist tables), `fast` (the kernels); the packing basis's trace dual is `morps_cart::builtin::dual_basis`. The public surface is `morps_pcs::zk`.

The module commits to one bit vector and opens any transcript-derived
system of linear constraints over it in zero knowledge, by a ring switch
and a Ligero row sumcheck carried on over the columns. ("Row" always
means a row of the committed matrix, the fold dimension; the linear
equations are **constraints**.) It is generic over the constraint
source: whatever a verifier states as linear relations over the
committed cells joins one batch. Its interface to every source is
**(A)** a hiding commitment to the one bit vector, the source's witness
and pad cells together, and **(B)** an opening of the batched
constraints that reveals only that they hold.

**The zero-knowledge layer adds no messages and no challenges**: the
transcript has the shape of the non-zk protocol, which is the same code
over a layout whose mask region is empty (`Pcs<Plain>`,
[`pcs-interface.md`](pcs-interface.md) §5). It rests on three choices:
one ring-switch message for arbitrary weights (§3), masks woven in as
fixed zero-valued constraints (§2), and the fixed `(1, parity)` pair of
mask patterns (§4.4).

---

## 1. Objects and statement

**Witness.** One bit vector `b(x, j, u)`, indexed by row variables
`x ∈ {0,1}^ν` (the fold dimension), column variables `j` (the code
dimension), and packing slot `u ∈ {0,1}^7`, 128 bits a cell. The cells

```
f(x,j) = Σ_u b(x,j,u)·β_u  ∈  L = F_{2^128}
```

are what is RS-encoded (the additive NTT on §4.3's coset domain), folded
and queried. `{β_u}` is the one packing basis, shared by every
constraint source.

**The packing** ([`packing-field.md`](packing-field.md) §2):

- **The basis is `β_u = x^u`**, and its **trace dual `β_u^∨`** is taken
  with respect to the absolute trace `Tr = Tr_{L/F₂}`, so
  `bit_u(f) = Tr(β_u^∨ f)` for every `f ∈ L`.
- **The evaluation domain** is the standard coset
  `x^{64} + span(x^0 … x^{d−1})` (D2), and a committed symbol is 16
  bytes on the Merkle leaf.
- **The block length is capped**, `n ≤ 2^{64}`: the layout needs a
  *proper* coset (§4.3).

**Two row alphabets.** Rows are independent codewords over the same
points, and a leaf is the concatenation of each row's symbol, so the
committed matrix carries **`P`-rows** (the packed bit witness) and
**`L`-rows** (field-valued slots, and a hiding layout's zero pad rows
and random row), both 16-byte symbols. The `P`-rows come first.
**Isolation by alphabet**: no bit-weighted species may carry weight on
an `L`-row; the bit witness is the `P`-rows, and a claim about bits is a
claim about them ([`packing-field.md`](packing-field.md) §2). A *field*
cell is unrestricted.

**Three ways a constraint reads a cell.** A cell is read through its
bits (a rank-1 tensor, or an `Explicit` cell with a fixed slot vector),
or **whole**, as one field element at a coefficient. A whole cell is a
**field cell** (`CellShape::Field`) or a **row cell** (`CellShape::Row`,
a cell of one of the level's system rows `K₁`, `K₂`,
[`zk-pads.md`](zk-pads.md) §5.6); to the
prover the two are the same, and the verifier takes the row cells of the
whole batch as one leaf output (§3.3). A **field tensor**
(`FieldTensor`) is an aligned run of `2^k` field cells of one row read
at a point. Field-valued quantities are committed as ordinary cells and
stated whole; the bit machinery is for the claims that are about bits,
the eq-tensor evaluation of the witness.

**Statement.** Constraints `A_i·b + ⟨g_i, f⟩ = c_i` with public
transcript-derived coefficients in `T_τ = L`: a **bit-linear part**
`A_i` over the witness bits plus a **field-linear part** `g_i` over
whole cells, equal to a public value. They are batched by the
coefficients `w_i` of §2, an eq tensor in one challenge `λ` squeezed
after every value is fixed:

```
W(x,j,u) = Σ_i w_i·A_i(x,j,u),   G(x,j) = Σ_i w_i·g_i(x,j),   v = Σ_i w_i·c_i.
```

`W` is built from the **bit part alone**; the field weights batch
separately into `G`, a sparse vector over cells, from the same list
order. No structural assumption is made on `W`: constraints may couple
the packing and element coordinates freely.

**Layout.** The cube holds five disjoint regions:

- the **witness region**: the cells the constraint sources own (the
  witness proper, the sources' pads, a level's `z` cells and committed
  block);
- two **mask columns** `Z₁, Z₂`, uniform cells of `L` on the support `[0, n−1)` (the ragged-rows
  paragraph), one committed column each;
- a **pad block** of 128 cells, an **aligned `2^a × 2^{7 − a}`
  sub-grid**: position 0 holds `ζ` (below) and positions `1 … 127` the
  uniform pad cells `π_1 … π_127`, one per sent orbit value.
  The shape is load-bearing: `π_j` adds straight into orbit value `t_j`,
  so its residual weight is `eq(r'', j)`, and that weight factors along the
  same cut as `eq(α, x_j)·eq(ξ, c_j)` exactly when the block is aligned,
  which gives `μ̃(ξ)`'s pad species a closed form (§7.3).
  The block is a sub-grid of the mask columns with
  `a = min(7, ⌊log₂ n_s⌋)` over the `n_s` support rows (`= min(7, ν−1)`,
  since `2^{ν−1} < n_s ≤ 2^ν − 1`): position `j` sits at row `j mod 2^a`
  and column `c₀ + (j >> a)`, `c₀` a multiple of `2^{7−a}` in the
  **logical** cube index. The mask columns are ordered **pad first**,
  so `c₀ = wit_cols` whenever `wit_cols` is a multiple of the block's
  width; otherwise the block starts at the next multiple and the
  logical columns below it are **idle**: counted in `cube_cols`, and
  so in `ν_c`, but not committed, with no coefficient, no `ū` entry and
  no residual weight (`Layout::{pad_col0, idle_cols, live_index}`);
- the **`ζ` cell**, position 0 of the block, carrying the pad's
  inverse-Frobenius sum `ζ = Σ_{j≥1} π_j^{2^{-j}}` as a field cell (§2's
  R1′). The block and `ζ` are 128 cells in all
  (`Layout::{pad_cell, zeta_cell}`);
- one **random row**, uniform on every live column, which blinds `ū`.
  It is the last committed row, hence above the `P`-rows, hence an
  `L`-row. It carries **no
  constraint weight**: R1′–R3 do not touch it and isolation bars
  application constraints, so it is absent from `t` and from the value
  §3.2 derives off it. (Its cells appear in the sumcheck univariates
  through MLE cross-terms, like every cell's; §4.5's joint argument
  covers that.)

**Ragged row counts.** `n` rows are committed, `2^{ν−1} < n ≤ 2^ν`,
`ν = ⌈log₂ n⌉`; the ghost rows `[n, 2^ν)` are all zero and are never
encoded, committed or hashed. The mask columns and the pad block (`ζ`
with it) live on the support rows `[0, n−1)`, the random row's cells at
those columns belonging to the random row, so the support is
`[0, n−1)` and the layout requires `n − 1 > 2^{ν−1}`, i.e.
`n ≥ 2^{ν−1} + 2`. A hiding layout adds the random row and the fewest
zero pad rows that satisfy this (`ligero::layout::committed_rows`).
Convention, load-bearing in §4.4: the first sumcheck variable binds the
**most significant** row-index bit. This doc counts sumcheck variables
from `x₁`; in the LSB-first naming of the code and
[`matrix-folding.md`](matrix-folding.md) §8.4 that is the last slot,
`point[ν−1]`.

**The box is virtual: the row map.** A statement may index its witness bits over a **box** of
`2^{log_rows}` `P`-rows while the commitment carries only the
**region**'s `p_rows ≤ 2^{log_rows}` of them. The box rows
`[p_rows, 2^{log_rows})` are **virtual zeros**: they exist in the index
space the sumchecks and the claims use, and no committed row carries
them. There are two row index spaces and one map between them:

- **logical rows**: the box's `P`-rows `[0, 2^{log_rows})`, then the
  `L`-rows at `[2^{log_rows}, 2^{log_rows} + l_rows)`. This is the grid
  a caller addresses (`Grid::p_rows` is `2^{log_rows}`): the
  allocator and its `L`-row seam, every region, every claim's point (its
  row half has `⌈log₂(2^{log_rows} + l_rows)⌉` coordinates) and every
  named cell.
- **physical rows**: `[0, p_rows)` `P`-rows, the `L`-rows at
  `[p_rows, p_rows + l_rows)`, then a hiding layout's zero pad rows and
  its random row. This is the layout (`Layout::n_rows`, `Layout::p_rows`):
  the encoding, the leaves, the row sumcheck, the masks, the pad block and
  `ζ`.
- **the map** `ρ`: logical row `r` is physical `r` when `r < p_rows`,
  **nothing** when `p_rows ≤ r < 2^{log_rows}` (a virtual row), and
  physical `r − (2^{log_rows} − p_rows)` when `r ≥ 2^{log_rows}` (an
  `L`-row). Its `P`-row half is the grid's committed prefix,
  `Grid::committed = p_rows` of `Grid::p_rows = 2^{log_rows}`.
  It maps whole rows; every box column is committed, so a cell `(r, c)`
  is `(ρ(r), c)`.

What each object does with it:

1. **The commitment** takes the caller's logical packed words and
   commits the physical rows. **Every bit of a virtual row must be
   zero, and `Pcs::commit` refuses one that is not**: the statement
   defines those rows to be zero, so a witness with a nonzero bit there
   is not a witness of the statement. That check enforces the data rule,
   **every data-carrying region lies in the committed rows**, which the
   allocator cannot state itself: it bounds a bit region by the logical
   seam (`Regions::check_bits`), since the witness block's declared
   extent is the whole box.
2. **A rank-1 claim** is a weight over logical cells, and its weight on
   a virtual row is **dropped**, which is sound because a virtual row is
   zero by definition and item 1 makes it so. Over physical rows its row
   weight is `eq(p_r, y)·[y < p_rows]` on the `P`-rows and `0` on the
   `L`-rows: the ragged prefix of §7.3, with one addition. The row point
   has the **logical** cube's coordinates, which may exceed the physical
   `ν`; every committed `P`-row index is `< 2^ν`, so the coordinates past
   `ν` see only zero bits, and `R_i` takes the factor
   `Π_{l ≥ ν}(1 + p_{r,l}^{2^i})`, the zero-extension tail the column
   side takes past the box (§7.3).
3. **A named cell** (`Explicit`, `Field`, `Row`, or a field tensor's
   block) is translated by `ρ` in `Constraints::new`, where the column
   map's `γ⁻¹` is applied. A cell on a **virtual** row is refused with a
   shape error, as the column map refuses a structural-zero column: a
   statement has no reason to name a zero the commitment does not hold.
   The alphabet and mask-isolation clauses then read the **physical**
   row.
4. **The verifier changes nowhere else.** R1′–R3, the pad block and
   `ζ`, the random row, the column sumcheck and `ū`, the orbit values
   and the `κ` map are all over physical rows, and none of them assumes
   the `P`-rows are a power of two. The map is the verifier's own
   geometry (`log_rows` and `p_rows`), which a level's key fixes through
   its artifact; no transcript absorbs it
   ([`pcs-interface.md`](pcs-interface.md) §3).
5. **The identity is no map.** When `p_rows = 2^{log_rows}`, the grid
   commits every `P`-row (`Grid::committed == Grid::p_rows`) and nothing
   is translated. The map is
   opt-in (a boxed `Grid` in `Pcs::build`'s recipe), taken by a caller whose statement is over
   the box: the deployed proof (`morps_snark::recursion::proof`).
6. **A hiding layout's zero pad rows come out of the box first.** The
   half-cube condition may add all-zero rows past the `L`-rows, which are
   `L`-alphabet rows; a virtual box row is an all-zero `P`-row. So
   `Pcs::build` commits up to that many virtual rows as zero
   `P`-rows instead: the committed row count is the half-cube's either
   way, and the map's committed prefix is the region's rows plus those.
   When that fills the box, the result is the identity.

Out of the cube, each row's RS message carries a block of uniform
padding symbols at an aligned coefficient offset (§4.3), uniform in `L`,
so §4.3's GRS argument is per row.

> **Rule (mask-region isolation).** Application constraints are
> supported on the witness region only. The mask region — the two
> columns, the pad block and `ζ` — appears in exactly the three fixed
> constraints of §2 and nowhere else; `ζ` is named by R1′ alone. Any
> future check that touched a mask cell would need its own correction
> machinery; none exists, and none should. The opening's own sample
> claims ([`beep-opening.md`](beep-opening.md)) weigh every cell, the
> mask cells included; that reduction removes them before the mask block
> is used (its §5.1), and application constraints stay on the witness
> region.
>
> "The witness region" is the whole of `[0, wit_cols)`, the mask region
> lying past it.
>
> **The witness region is the region, not the box.** When the
> commitment carries a column axis map
> ([`pcs-interface.md`](pcs-interface.md) §4.4), the box columns it
> does not name are **structurally zero and uncommitted**, and a
> constraint naming one is refused rather than silently dropped. The
> **mask region is physical-only and outside the box**: the map is a
> rule about the statement's column cube, while the mask columns, the
> query padding, the pad block's columns and the random row
> are positions in the *message*, which no claim addresses. That is why
> a map and a mask region compose with nothing to prove between them.

---

## 2. The three mask constraints

Appended to the system after the application constraints, with **fixed
public coefficients and value 0**. All three read their cells **whole**:
none has a bit weight, so the masks are absent from `W`, from the
A-transform and from `Ψ` (`protocol::MaskConstraints`).

- **R1′ (pad constraint):** pad cell `π_j`, `j ≥ 1`, has **orbit
  weight** `A_i(π_j) = [i = j]` (it adds straight into orbit value `t_j`),
  and the one field cell `ζ` has coefficient 1. Value 0 is then

  ```
  R1′:   Σ_{j≥1} π_j^(2^{-j}) + ζ = 0 ,        2^{-j} = 2^{128−j}.
  ```

  The commitment samples the 127 pad cells **uniform in `L`** and sets
  `ζ := Σ_{j≥1} π_j^{2^{-j}}`, the same inverse-Frobenius sum §3.2's
  derivation runs over `t` (`leaf::orbit_check` read twice). So the
  pad's contribution to the derivation is exactly `ζ`, and the constraint
  cancels it. It is the one mixed constraint the protocol states itself,
  and the `ζ` half is there because §3.2 *reads* the bit part the message
  projects to rather than pinning it, so that value is a secret and must
  be one-time-padded.
- **R2 (ones constraint):** `Σ_x Z₁(x) = 0`, every support-row cell of
  `Z₁` named as a **field cell at coefficient 1**. One conditioned cell
  enforces the value.
- **R3 (parity constraint):** `Σ_x g_x·Z₂(x) = 0` with

  ```
  g_x = x_1 ⊕ x_2 ⊕ ⋯ ⊕ x_ν  ∈ {0,1},
  ```

  the **odd-parity** support rows of `Z₂` named as field cells at
  coefficient 1. One conditioned cell enforces the value.

**The conditioned cell is the mask column's cell on row 0 for R2 and on
row 1 for R3** (`R2_ADJUST_ROW = 0`, `R3_ADJUST_ROW = 1`, row 1 having
the odd parity R3's support needs): the commitment adds the correction
`δ ∈ L` to that one cell. The layout asks only that the support contain
rows 0 and 1. Adjusting one cell of each column is what §4.4's theorem assumes.

**The batching coefficients** are an eq tensor: batch index `i ≥ 1` takes
`w_i = eq(y, bits(i))` over `y = (λ, λ², λ⁴, …)`, application constraint
`k` is index `k + 1`, and for `n` application constraints the masks take

```
R1′ ↦ 1 ,        R2 ↦ w_{n+1} ,        R3 ↦ w_{n+2}
```

(`protocol::batch_coefficients`, the one place the rule lives, read by
the prover's walk, the verifier and the references). **R1′ is at 1 and
not at a batch weight**, and has to be: at orbit weight `L` the pad's
contribution to the derivation would be `Σ_{j≥1} (L·π_j)^{2^{-j}}`, in which `λ`
does not factor out, and an honest prover, who commits `ζ` before `λ`
exists, could not cancel it. No index `i ≥ 1` has a constant term, so
R1′ is alone on `λ^0`; §3.3 says why the batch is still sound term by
term. Each of `w_{n+1}` and `w_{n+2}` is a product of `λ^{2^b}` and
`(1 + λ)^{2^b}` factors, so both are nonzero exactly when
`λ ∉ {0, 1}`.

That is the entire zero-knowledge delta: three constraints, five
commitment regions, no messages, no challenges. Zero-valued constraints
are ordinary constraints: the batching that pins the application
constraints pins them identically. Constraints are statement-level
objects, coefficient vectors that are never encoded or committed; their
only physical effect is on the batched residual weights of the mask
cells: the coefficient on `ζ` and the two mask columns, `eq(r'', j)` on
the pad.

**The patterns `1` and `g_x`.** As field constraints the residual
weight of a mask cell is its coefficient times the batching weight, so
the pattern *is* the coefficient and no transform stands between the
pattern and the sumcheck. What the staircase theorem of §4.4 needs is
that the two patterns are `1` and `g_x`, the complementary pair, which
is a choice the layout makes (D4).

---

## 3. The protocol

### 3.1 Ring switch: one orbit for any weights

Define, from the batched **bit** weight `W` as a single object (the
transform is F₂-linear, not `T_τ`-linear, so it is applied after
batching, never per constraint then scaled),

```
A_i(x,j) = Σ_u β_u^∨·W(x,j,u)^(2^i)            (i < 128),
```

the cell's **orbit weight** at Frobenius power `i`, over the trace-dual
basis (`ligero::twist::kappa_of` of the cell's
slot vector). The prover forms the **orbit values**, one element of
`T_τ` each,

```
t_i = Σ_{x,j} f(x,j)·A_i(x,j)  ∈  T_τ,
```

and sends the 127 of them with `i ≥ 1`. Index 0 is `L`-linear
(`2^{-0} = 1`), so it needs no ring switch: `A_0` joins the residual
weight at 1 and `t_0` is not on the wire.

The field weights `G` are **not** part of this: a field cell has no bit
form, so it is absent from `W`, from `A_i`, from `t` and from the
transform, and reaches the residual claim directly (§3.2). **Nor is the
pad**: R1′'s cells have orbit weights but no bit weights,
`A_i(π_j) = [i = j]` declared rather than transformed, so
`t_j = t_j^{bit} + π_j`. After `r''` every species is a residual weight
on a cell: `eq(r'', j)` for a pad cell, the coefficient for a field
cell, `A_0 + Σ_{i≥1} eq(r'', i)·A_i` for a bit-weighted one.

The bit matrix `Ŝ⟨c⟩` of the ring-switching literature is one invertible
map away, `Ŝ⟨c⟩ = Σ_i (β_c^∨)^{2^i}·t_i` (`morps_cart::builtin::untwisted_duals`, a
Moore matrix on a basis, `L`-linear), so the two messages carry the
same information. The wire is one `SHatHead` (arity 7, `t_1 … t_7`) and
15 `SHat` messages, which keep the bit
matrix's name and arity ([`pcs-interface.md`](pcs-interface.md) §3.3).

### 3.2 The two verifier sums

- **The derivation** (a fixed functional, no challenge), the formula
  `leaf::OrbitCheck`, the tape's nodes:

  ```
  V_field := v + Σ_{i≥1} t_i^(2^{-i})   (char 2),
  ```

  with `2^{-i} = 2^{128−i}`, `L`'s inverse Frobenius. Over all 128
  indices the sum would reconstruct
  `Σ_u W(x,j,u)·bit_u(f(x,j))`, the batch's **bit part** `B`:

  ```
  Σ_{i<128} (t*_i)^(2^{-i}) = Σ_{x,j,u} W(x,j,u)·Σ_{i<128} (β_u^∨ f(x,j))^(2^{-i})
                            = Σ_{x,j,u} W(x,j,u)·Tr(β_u^∨ f(x,j)),
  ```

  since `{2^{-i} : i < 128}` is the Galois group of `L`, and
  `Tr(β_u^∨ z) = z_u` is the dual-basis identity. The batch says `B + F = v` with `F = Σ_{x,j} f·G` its field
  part, and `t*_0` is not sent, so an honest `t` gives
  `V_field = F + t*_0`.

  **Nothing is checked here.** With a field part the functional is not
  an identity: the field cells' weights are not in `t` while their values
  are in `v`. It is the value the residual claim below is raised by, and
  `t` is bound by `r''` through that residual target (§3.3).

  **It is a leaf.** The sum is F₂-linear in the *bits* of the messages
  and not `T_τ`-linear in them, so `Ring` cannot express it; and
  `Arith::square`, which could, doubles a message's degree under
  `morps_core::audit`, which `morps-pcs/tests/degree_audit.rs` bounds at
  2. The leaf is a Horner chain of 127 (add, square) steps.
- **Batching:** squeeze `r'' ∈ T_τ^7`, form

  ```
  s₀ + V_field = Σ_{x,j} f(x,j)·W′(x,j),
  s₀ = Σ_{i≥1} eq(r'',i)·t_i,
  W′(x,j) = A_0(x,j) + Σ_{i≥1} eq(r'',i)·A_i(x,j) + G(x,j),
  ```

  an `L`-lincheck on the cells: the residual weight of a field cell is
  its coefficient outright, and `G` is what the two sides add to the
  `r''`-projection of `t`. `eq(r'')` is the formula `sym::EqTable`, its
  weights not renormalized over `i ≥ 1`; the table's entry 0 is replaced
  by 1 only inside `W′` and `μ̃(ξ)`. The projection `s₀` stays in the
  verifier's domain. The sum over `r''` binds every sent orbit value
  (§3.3, "Soundness of the derivation"); the derivation then forces `v`
  through that target.

### 3.3 The opening

The residual lincheck is proved by the classic Ligero shape **carried on
over the column variables**: a sumcheck over the row variables (`ν`
rounds of `[c₀, c₂]`, `c₁` recovered from the running claim), starting
from `s₀ + V_field` and ending at the row point `α`; then `ν_c` further
degree-2 rounds of the same kind over the column variables, ending at the
column point `ξ`. Both runs bind the top bit first, so the points are the
challenges reversed. The terminal is one product,

```
μ̃(ξ)·ũ(ξ) = g_{ν_c}(ξ_last),
```

where `μ(j) = W̃′_j(α)` is cube column `j`'s batched residual weight at
`α`, `u(j) = ū_{phys(j)}` its entry of the row combination
`ū = Σ_x eq(α, x)·f(x, ·)`, and `μ̃`, `ũ` their MLEs at `ξ`, both
multilinear in the `ν_c` column bits once zero-extended to `2^{ν_c}`.
`ν_c = ⌈log₂ cube_cols⌉` is the **column cube**: every column a claim can
address (the witness columns and, under a mask region, the pad block,
`Z₁` and `Z₂`, with the pad block's idle columns where it has any), the
out-of-cube padding block excluded on both sides. An idle column is zero
on both sides. `ū` is sent in the clear after the row rounds and before
the column rounds, and `t` queried positions check it against the
encoding.

- **`ũ(ξ)`** is the leaf `pcs.row_mle`: the row laid on the column cube
  (live column `c` holds `ū_{phys(c)}`, idle and past-the-end columns
  zero) and evaluated at `ξ`. Its context is the proof's `ū`: a native
  verifier answers it from the proof, and a recursive verifier takes it
  as a claim on the child's row ([`recursion.md`](recursion.md) §3.5).
- **`μ̃(ξ)`** is closed-form arithmetic in the verifier's own domain,
  species by species (§7.3), plus one formula for the batch's row
  cells: `leaf::PHat`, `P̂`'s rows contracted at `(y, α, ξ)` with `y` the
  batch point, `P̃(y, α, ξ) = Σ_{i,x,j} eq(y, i)·eq(α, x)·eq(ξ, j)·P[i,x,j]`
  over the coefficients row-cell constraint `i` puts on cell `(x, j)`. A
  batch with no row cell contracts nothing. A rank-1 claim's species calls
  `core.linear_map` once (§7.4).

The prover folds the last row challenge into its two column-major tables,
which leaves `μ(j)` (the folded residual table) and `ū` restricted to
the weighted columns, and runs the column rounds on them: `3·K·ν_c`
more multiplications.

**Soundness** is the standard argument, unchanged by the masks:
proximity and consistency bind `ū` and the queried columns to the
commitment — the row fold's round-by-round error and the queries' are
priced, and the row rounds ground, in
[`pcs-interface.md`](pcs-interface.md) §9; `r''`-multilinearity binds `t` (§3.2); and `λ`-separation
pins each constraint individually, so the mask cells, which carry weight
only in R1′–R3 by isolation, cannot compensate a violated application
constraint. The column rounds are a degree-2 sumcheck over `ν_c`
variables on two multilinears the verifier evaluates exactly (`μ̃(ξ)`
from public data, `ũ(ξ)` from the sent `ū`, absorbed before the first
column challenge): error `2·ν_c/|T_τ|` on top of the row half's, with no
list factor.

**λ-separation with R1′ at coefficient 1** (§2). The batch is

```
e_pad + Σ_{i≥1} w_i·e_i = 0,        w_i = eq(y, bits(i)) = Σ_{S ⊇ i} λ^S
```

with `e_pad` R1′'s residue and `e_i` constraint `i`'s. Every `e` is a
fixed element of `T_τ` **before `λ` is squeezed**: the claimed values are
bound by the caller's transcript (D6) and the cells by the commitment. The weights
are a unitriangular (Möbius) change of basis of the monomials `λ^S`,
`S < 2^ℓ`, and no `i ≥ 1` has a constant term, so the left side is a
polynomial in `λ` of degree `< 2^ℓ` whose constant term is `e_pad` and
whose `λ^S` coefficient is `Σ_{1 ≤ i ⊆ S} e_i`. It vanishes at a uniform
`λ` with probability at most `(2^ℓ − 1)/|T_τ|` unless every coefficient
is zero, and Möbius inversion makes every coefficient zero exactly when
every `e` is. What λ-separation needs is that the `e` are λ-free, not
that each sits at a distinct positive power, so each of the `n + 3`
constraints is forced individually. The constant case is the one where
`e_pad ≠ 0` and every `e_i = 0`: the left side is then the nonzero
constant `e_pad`, which has no root, so the false batch fails at every
`λ`. A constant can only be cancelled by another term of the same
equation, and this identity has none: its target is zero and no `e_i`
with `i ≥ 1` has a constant term.

**Soundness of the derivation.** Write `t*` for the honest orbit
values, `B = Σ_{i<w} (t*_i)^{2^{-i}}` for the bit part and
`F = Σ_{x,j} f·G`; the batch holds iff `Res := B + F + v` is zero. Let
`d_i = t_i + t*_i` for the sent `i ≥ 1`. The residual lincheck is sound,
so the verifier accepts only if its starting claim equals the true
residual `t*_0 + Σ_{i≥1} eq(r'',i)·t*_i + F`, which by additivity of the
inverse Frobenius is

```
Q(r'') := Σ_{i≥1} eq(r'',i)·d_i + C = 0,      C := Σ_{i≥1} d_i^{2^{-i}} + Res.
```

`t` is sent before `r''` is squeezed (D6), so this is a polynomial
identity test on a multilinear `Q`. The set
`{1} ∪ {eq(·,i)}_{i≥1}` is a basis of the multilinear polynomials in `κ`
variables: `1 = Σ_i eq(·,i)` has coefficient 1 on `eq(·,0)`, so replacing
`eq(·,0)` by 1 keeps a basis. Hence `Q ≡ 0` exactly when every `d_i = 0`
and `C = 0`, and then `C = Res`. So a false batch has `Q ≢ 0`, and passes
with probability at most `κ/|T_τ|`. There is no constant direction, and
no sent element is free. The λ-separation above is untouched, `G` being
batched in the same sequence as `W`.

---

## 4. Zero knowledge

Four transcript surfaces, four dedicated and mutually independent
randomness pools: the pad block → `t` **and, through `ζ`, the derived
`V_field`** (§3.2; one pool covering both, because `ζ` is the pad's own
inverse-Frobenius sum and `V_field` is the only other place it is
spent); the mask columns → the row-round univariates; the random row →
`ū` and the column rounds; the per-row padding → the queries. Cells of
one pool appear in other pools' surfaces (the pad cells, `ζ` and the
random row in the univariates through MLE cross-terms, the mask columns'
folds `Z̃_k(α)` in `ū`, every row's padding in `ū`'s padding coordinates
and in the query openings), and the surfaces are tied by the verifier's
own relations: `ū` must satisfy the row rounds' terminal (§3.3). So
per-surface full rank (§4.1–§4.4) does not by itself give the joint
distribution. §4.5 composes the pools block-triangularly against the
public set of transcripts the verifier's relations allow, and that is
where the simulator is, with its one rank step, the mask block, a
theorem.

**Every pool is exactly padded**: the pad is 127 uniform `L` cells
against the 127 sent orbit values, the random row, the query padding and
the mask columns are uniform in `L`. The statistical distance is the
probability of the challenge events §4.5 lists.

### 4.1 `t`: exact one-time pad, and `V_field` (proved)

The message is the 127 orbit values `t_1 … t_127`, each in
`T_τ = L`, and the pad is 127 cells `π_1 … π_127` uniform in `L`. Pad cell `π_j` has orbit weight
`A_i(π_j) = [i = j]` (§2), so the pad's reach into the message is a
**translation**:

```
(π_j)_{1≤j<128}  ⟼  t_j = t_j^{app} + π_j .
```

The `π_j` are uniform and independent, and nothing conditions them (`ζ`
is absent from `t`, a field cell having no orbit weight, and no
functional of `t` is pinned to a public value), so **`t` is the true
message plus a uniform element of `T_τ^{127}`, hence exactly uniform on
`T_τ^{127}`**. Conditioning on `t` consumes the pad cells bijectively and
touches nothing else.

**The derived value is a public function of `t` and `v`.** The verifier learns
`V_field = v + Σ_{j≥1} t_j^{2^{-j}}`, which for an honest prover is the
secret `F + t*_0`, a random combination of the true, unmasked values.
The sum picks up the pad's own contribution
`Σ_{j≥1} π_j^{2^{-j}} = ζ`, uniform (the inverse-Frobenius sum of a uniform
vector is uniform) and spent on no other surface, so `V_field` reveals
nothing beyond `t`, which is exactly uniform: `ζ` is determined by `π`,
which `t` exposes. `ζ` itself is a committed cell with public
residual weight `1`, and enters the univariates only through MLE
cross-terms, covered by §4.5's joint argument.

(The pad cells do carry nonzero residual weight, `W′(π_j) = eq(r'', j)`,
so they appear in every round's univariate. Harmless: their values are
consumed by the `t`-conditioning, and §4.4's theorem is stated on the
mask columns' cells alone.)

### 4.2 `ū`: the random row (proved)

`ū_j = (fold) + φ_R·R_j` with `φ_R = eq(α, x_R) ≠ 0` w.h.p. (`α` the
row point): uniform entrywise, and on any set of entries the random row
reaches with nothing else. It is **not** independent of the row rounds:
every honest transcript has `Σ_j μ(j)·ū_j = g_ν(α_ν)` (§3.3), and the
random row's own cells move the row rounds through cross-terms, so `ū`
and the univariates are uniform jointly, on the set §4.5 describes. The
row is **spent** on `ū`: conditioned
on `ū` it carries no residual entropy, and it must not be counted for
any other surface (which is why the mask columns and the pad exist
separately). The same holds above the opening: a constraint source's pads
are spent on its own padded messages and cannot cover this module's
transcript.

**The column rounds are covered here, not in §4.4.** Each column round's
univariate `h_k(X) = Σ_{j'} μ(ξ_{<k}, X, j')·u(ξ_{<k}, X, j')` is a
*public* function of `ū` (`μ` is public, `u` is the fold of `ū`), so the
column rounds reveal nothing `ū` does not.
This is why §4.4's theorem is stated for the row rounds alone.

### 4.3 Queries: coset-domain GRS padding (proved)

The masking subcode, the span of the `q` padding generators, must have
dual distance `> t`. On the additive-NTT **principal subspace** domain
this *fails structurally*: padding slots at degrees `≥ 2^a` share the
factor `Ŵ_a`, which vanishes on all of `V_a`, so a query landing there
returns a pure message combination. The fix: evaluate on a **proper
coset** `u₀ + V` (a per-layer XOR in the twiddle table, since subspace
polynomials are linearized) and reserve an **aligned** block of
`q = 2^s` padding slots sharing their high bits. The masking subcode is
then

```
{ M(x)·g(x) : deg g < q },     M = the common Ŵ-multiplier,
```

a unit multiple of RS on the coset: generalized RS, dual distance
`q + 1`. **Any `t ≤ q` queried positions are jointly uniform, for
worst-case query sets** (`diag(M(ω))·Vandermonde` is nonsingular at
distinct points). Alignment is the only requirement: the block may sit
at any multiple of `q` in the coefficient index, so the message length
need not be a power of two and the rate is arbitrary (D1).

**The block is `q_len ≥ q` wide, and the argument needs only its
core.** The row `ū` goes on the wire as `UBar` messages of eight, so
`K` is a multiple of eight: `q_len = q + ((−(live_cols + q)) mod 8)`, at
most seven more uniform coefficients contiguous after the aligned core
(`Layout::q_len`). Any `t ≤ q` opened positions are jointly uniform
because the block **contains** the aligned `q`-run, and the extra
coefficients are independent uniform noise on the same positions. So `q`
is a **lower bound** on the block (the hiding budget `t ≤ q`), not its
width.

**Where the block sits.** Alignment leaves the offset free, and the
layout spends that freedom on the consumer: the block sits **immediately
after the witness columns**, `q_block_start = wit_cols`, so the witness
is an aligned block of `ū` at physical offset 0 at every shape and a
point-evaluation claim on `ū` over the physical index is an eq tensor
on that block plus individually addressed cells. When `wit_cols` is not a
multiple of `q` (tiny shapes only; under a mask region both are powers
of two, so this is `q > wit_cols`) the block falls back to
`⌊live_cols/q⌋·q`, aligned too. Nothing in this subsection depends on
which.

**D2 is necessary at that offset.** A block at offset 0 would have
`M = 1` and need no coset; a block at any *nonzero* aligned offset
`2^a·k` carries a `Ŵ_i` (`i ≥ a`) that vanishes on `V_i ⊇ V_a`, so on
the principal subspace its padding contributes nothing at the positions
in `V_a`. Both halves are pinned against the real encoder by
`the_padding_subcode_hides_the_queries_at_the_new_offset`
(`ligero/commit/tests.rs`): full rank `t` on the coset, rank-deficient on
the subspace inside `V_a`.

**The padding is per row.** The argument is stated for one row's
message against that row's opened symbols, uniform in `L`, so
`diag(M(ω))·Vandermonde` is nonsingular over `L` row by row.

**Corroboration.** The upstream non-zk Binius encoder evaluates on
linear subspaces containing zero, the trapped configuration. Binius's
zero-knowledge note (Diamond, ePrint 2025/1015) makes the same two
moves independently: high-end padding in the novel basis, whose block is
`Z_H(X)·r(X) = Ŵ_ℓ·r` (this `{M·g}`), and an RS domain disjoint from the
fundamental subspace, with the `diag·Vandermonde` argument as its
Lemma 4.4.

### 4.4 Univariates: the `(1, parity)` staircase (proved)

By §2 the mask columns enter the row sumcheck with effective weights

```
w₁^eff(x) = w_{n+1},        w₂^eff(x) = w_{n+2}·(x₁ ⊕ ⋯ ⊕ x_ν),
```

nonzero scalars times the designed patterns: each of `w_{n+1}`,
`w_{n+2}` is a product of `λ^{2^b}` and `(1 + λ)^{2^b}` factors, nonzero
exactly when `λ ∉ {0, 1}`.

**The mask cells.** The theorem below is stated for *two mask columns
with uniform cells on the support rows*, with scalars `κ₁ = w_{n+1}`,
`κ₂ = w_{n+2}` and patterns `1` and `g_x`. `Z₁` and `Z₂` are disjoint
columns, drawn independently, and the conditioning (§2) determines one
cell of each: `Z₁`'s cells are `n_s − 1` independent uniform elements of
`L` and one determined by them through the zero-valued constraint,
uniform on the hyperplane, whichever coordinate is solved for. The same
for `Z₂` on its odd-parity support.

**Everything else in the univariates is absorbed.** The pad cells,
`ζ`, the field-valued slots and the random row carry residual weight and
appear in every round's univariate through MLE cross-terms only; the
mask columns pad the univariates by their own pool, which is what the
theorem establishes. The `L`-rows change nothing: the support `[0, n−1)`
is rows, not alphabets.

The two patterns have **complementary degeneracies**:

- A constant weight contributes only linear-in-`X` univariates (the
  char-2 tail sum keeps the top coefficient): a free 2-dimensional family
  inside `{quadratics with zero leading coefficient}`.
- The parity weight's slice is `(Σα_i + Σy_i) + X`: an `X`-term in
  *every* round (parity depends on every variable; `w₂ = x_ν`, for
  instance, goes constant in middle rounds), slices in two classes with
  distinct roots (full per-round span in middle rounds), and at the
  terminal round a single product pinned to vanish at the public root
  `X₀ = Σ_{i<ν} α_i`.
- At the **terminal round**, where every masking object is pinned,
  `{leading coeff 0} + {vanish at X₀}` is everything: the two
  2-dimensional subspaces of the 3-dimensional quadratic space meet in
  dimension 1. One masking object can never blind the terminal round;
  these two are the cheapest complementary pair.

**Closed forms and value patterns.** Write `Z_k`'s multilinear extension
in coefficient form, `Z_k = Σ_S c_S·x^S` (`S ⊆ [ν]`), and let
`T_r := {r+1,…,ν}` be round `r`'s tail; in characteristic 2 a cube sum
keeps only the top coefficient. With

```
D_r(x_{≤r}) := Σ_{U⊆[r]} c_{U∪T_r}·x^U,
G_r(x_{≤r}) := Σ_{U⊆[r]} ( Σ_{j∈T_r} c_{U∪(T_r∖{j})} + ε_r·c_{U∪T_r} )·x^U,
ε_r := (ν−r) mod 2,       A_r := α_1 + ⋯ + α_{r−1},
```

the round contributions are

```
h_r⁽¹⁾(X) = κ₁·D_r(α_{<r}, X)                                (ones),
h_r⁽²⁾(X) = κ₂·[ (A_r + X)·D_r(α_{<r}, X) + G_r(α_{<r}, X) ] (parity),
```

and the sent pair is the constant and linear `X`-coefficients. (`κ₁`,
`κ₂` are the two effective scalars; the proof uses nothing about them
but that they are nonzero.) For the proof we use **value patterns**: a
functional `Φ(Z) = Σ_x ω(x)·Z(x)` is named by its pattern `ω`, and the
coefficient functional `c_S` has the subset-indicator pattern
`x ↦ [x ⊆ S]` (char-2 Möbius). Writing `E_r(x) := Π_{i<r} eq(α_i, x_i)`
and `π_r(x) := Σ_{i>r} x_i`, the pair patterns are, directly from the
cell-coefficient formula `E_r(x)·eq(X,x_r)·w̃(α_{<r},X,x_{>r})`:

```
ones:    F_r⁰ ~ E_r·(1+x_r),                F_r¹ ~ E_r,
parity:  F_r⁰ ~ E_r·(1+x_r)(A_r+π_r),       F_r¹ ~ E_r·((1+x_r)+A_r+π_r),
```

with the dictionary entries `pat(D_r¹) = E_r`, `pat(D_r⁰) = (1+x_r)·E_r`,
`pat(G_1¹) = π_1`.

> **Theorem (staircase coverage, ragged rows).** Let `ν ≥ 3`, let the
> mask columns be uniform on the committed rows `[0, n)` with
> `2^{ν−1} < n ≤ 2^ν` and zero on the ghost rows, under the
> top-bit-first binding convention (`x₁` binds the most significant
> row-index bit, so `{x₁ = 0}` is the real subcube `[0, 2^{ν−1})`).
> Assume `λ ∉ {0, 1}` (so both effective scalars are nonzero) and
> `α₁ ≠ 1`. Then the joint image of the two columns' pair functionals,
> on the R2/R3-constrained cell space (constraints summed over committed
> cells), is the full `2ν`-dimensional space of free univariate
> coordinates. Full support is the case `n = 2^ν`.

*Proof.* A joint dependency `(λ, μ)` must make each column's combined
pattern proportional, **on the real region**, to its zero-valued
constraint's pattern: `ω₁ ≡ γ₁·1` and `ω₂ ≡ γ₂·g` there, where

```
ω₁(x) = Σ_r E_r(x)·(λ_r(1+x_r) + μ_r),
ω₂(x) = Σ_r E_r(x)·(λ_r(1+x_r)(A_r+π_r) + μ_r((1+x_r)+A_r+π_r)).
```

(Here `(λ_r, μ_r)` are the dependency's coefficients, not the batching
challenge.)

**(1) Column 1 pins `(λ,μ)` to the chaining span.** On the real
subcube `{x₁=0}`, `ω₁|₀ = (λ₁+μ₁) + (1+α₁)·ω₁′` with `ω₁′` the
`(ν−1)`-variable staircase in `(λ,μ)_{2..ν}`; a multilinear constant on
a full cube is constant as a polynomial, so (`α₁ ≠ 1`) `ω₁′ ≡ γ′`.
Peeling variables top-down, "staircase ≡ constant" has unit pivots: the
`x_m`-coefficient forces `λ_m = 0`; merging the `E_m μ_m` term into round
`m−1` and extracting `x_{m−1}` forces `μ_m = λ_{m−1}`; the residue
re-enters the same shape with `μ_{m−1} ↦ μ_{m−1} + α_{m−1}λ_{m−1}`,
exactly the chaining relations. On the `{x₁=1}` real part (nonempty
since `n > 2^{ν−1}`), `ω₁|₁ ≡ μ₁ + α₁γ′` is automatically constant; the
two constant-matching equations subtract to `λ₁ = γ′`. The solution
space is exactly `span{v₀, v₁..v_{ν−1}}`, the same kernel as full
support, dimension `ν`.

**(2) Transfer to the parity column.** For `w = a₀v₀ + Σ a_r v_r`, a
direct pattern computation (using `E_{r+1} = E_r·eq(α_r,x_r)`,
`π_r = x_{r+1} + π_{r+1}`, `A_{r+1} = A_r + α_r`) collapses the
`v_r`-combination of the parity patterns to

```
pat(v_r · col 2) = α_r²·E_r + E_{r+1},        pat(v₀ · col 2) = 1 + g,
```

so the transferred pattern is
`T^w = a₀·(1+g) + Σ_{r<ν} a_r·(α_r²E_r + E_{r+1})`, and the dependency
condition reads, for all real `x`,

```
a₀ + δ·g(x) + Σ_{r<ν} a_r·(α_r²E_r + E_{r+1})(x) = 0,      δ := a₀ + γ₂.
```

**(3) Elimination.** Restrict to the real subcube `{x₁=0}`, a polynomial
identity in `x₂..x_ν`:

- the `x_ν`-coefficient is `δ` alone (`g|₀ = π₁ ∋ x_ν`; every `E`-term
  stops at `x_{ν−1}`): `δ = 0`;
- the top monomial `x₂⋯x_r` appears in `E_{r+1}|₀ = (1+α₁)E′_{r+1}` with
  unit coefficient and otherwise only in already-eliminated higher terms:
  downward, `(1+α₁)·a_r = 0`, so `a_r = 0` for `r = ν−1, …, 2`;
- what remains is the constant identity `a₀ + a₁(α₁²+1+α₁) = 0`.
  Evaluate the original condition at **one** real point with `x₁ = 1`
  (it exists): `a₀ + a₁(α₁²+α₁) = 0`. Subtracting, `a₁ = 0` (the two
  brackets differ by exactly 1 in characteristic 2), then `a₀ = 0`, then
  `γ₂ = δ + a₀ = 0`. ∎

Beyond full support, ragged rows cost exactly one negligible event
(`α₁ ≠ 1`) and one convention (the top row bit bound first, which makes
the real region a full subcube plus at least one point of the other
half, all the proof uses about `n`).

**`ν ≥ 3` is enforced, not assumed** (D3). The half-cube condition
alone admits `ν = 2` with `n = 4` (two or three witness rows), a
support of three rows over which the mask columns cover only 3 of the 4
free coordinates (a rank computation at random challenges; with full
support, `n_s = 4`, it is 4, but the layout never has that). Which step
of the proof above uses `ν ≥ 3` is not identified; §4.5's mask-block
theorem, which is what the simulator needs, holds at `ν = 2` too, and
says which direction the support alone lacks there. The geometry refuses
it: `Layout::validate` panics on a hand-built mask region below
`ligero::layout::MIN_MASK_NU`, and the fallible constructors
(`zk::Pcs`'s, `Shape::ligero` under `Hiding`, the shape search) return
their shape error or skip the candidate. No deployed or fixed-point
opening was at `ν = 2` when the refusal landed.

**Simulator.** §4.5: the row rounds and `ū` are not independent, so
the simulator samples them jointly.

### 4.5 The joint distribution and the simulator (proved)

**Why the surfaces cannot be sampled one by one.** The column rounds
start from the row rounds' terminal (§3.3), so every honest transcript
satisfies

$$
\sum_j \mu(j)\,\bar u_j \;=\; g_\nu(\alpha_\nu),
$$

`μ` public. A simulator that samples the row-round univariates and then
`ū` uniformly and independently produces a transcript whose column
rounds start from the wrong claim, rejected with probability
`1 − 1/|T_τ|` (whenever `μ ≠ 0`). The pools also cross surfaces: the
random row enters the row rounds through cross-terms, the mask columns
enter `ū` through `Z̃_k(α)`, the pad and `ζ` enter both, and every row's
padding enters `ū`'s padding coordinates. What follows replaces
surface-by-surface padding with one rank statement.

**Setting.** Fix the challenges `(λ, r'', α, ξ, Q)`. The verifier is
honest, so they are independent of the prover's randomness, and each
message depends only on the challenges before it. The transcript's free
coordinates are

- `t ∈ T_τ^{127}`;
- the row-round pairs `U = (c₀, c₂)_{r ≤ ν}` (each `c₁` is recovered
  from the running claim, so chaining holds by construction);
- `ū ∈ L^K`, `K = live_cols + q_len`: `ū_live` at the live cube
  columns and `ū_pad` at the padding coordinates (where `μ` is zero);
- the queried symbols `Q`: every committed row's codeword at the queried
  points.

The column rounds, `s₀`, `V_field`, the grind nonces and the terminal
are public functions of these. With the challenges fixed, the
coordinates are an `F₂`-affine function of the randomness
`ρ = (π, Z₁, Z₂, R, P)` (pad, mask columns on the R2/R3 kernel, random
row, every row's padding; `ζ` is a function of `π`):
`transcript = c(witness) + M·ρ`, where `M` does not depend on the
witness. Let `C` be the set of coordinate tuples that satisfy the
verifier's linear relations at these challenges: the hyperplane above,
whose right side is an affine function of `t` and `U`, one fold
consistency relation per query point `ω`,

$$
\mathrm{Enc}(\bar u)(\omega) \;=\; \sum_x \mathrm{eq}(\alpha, x)\,\hat f_x(\omega),
$$

and nothing else. Nothing constrains
`t` (§3.2 derives `V_field` and checks nothing), and nothing constrains
`U` beyond the chaining the wire already encodes. `C` is computable from
the public data, the honest transcript lies in it for every `ρ`
(completeness: R1′ holds because `ζ` moves with `π`, R2/R3 because `ρ`
stays in their kernel), so `c + Im M ⊆ C`.

> **Lemma.** If `Im M` is the whole direction space of `C`, the honest
> transcript is exactly uniform on `C`, whatever the witness.

*Proof.* A uniform `ρ` pushed through an affine map is uniform on the
affine image, and an affine subspace of `C` with `C`'s direction space
is `C`. ∎

**`Im M` covers `C`: three blocks.** Order the surfaces `S₁ = t`,
`S₂ = (U, ū_live)`, `S₃ = (ū_pad, Q)`. `P` touches `S₃` alone (out of
the cube, no residual weight); `Z` and `R` touch `S₂` and `S₃` and not
`t` (no orbit weight); `π` touches everything. Given a target direction
of `C`, pick `δπ` for `S₁`, then `(δZ, δR)` for what `S₂` still needs,
then `δP` for what `S₃` still needs. Each earlier move is an honest
transcript change, so it stays in `C`'s direction space, and the
residual target at each step lies in that block's relative direction
space. Three steps:

1. **`S₁` by `π` (proved).** `δt = δπ` (§4.1).
2. **`S₂` by `(Z, R)` (proved).** With
   the start claim held fixed, the relative target is every
   `(δU, δū_live)` with `Σ_j μ(j)·δū_j = δg_ν(α_ν)`, the right side
   linear in `δU`. A random-row cell at a live column `j` that is not a
   mask column moves `ū_j` by `φ_R·δR_j` and no other entry of
   `ū_live`, so those cells hit `ū_live` off the mask columns exactly
   (`φ_R ≠ 0`). Their cross-terms move `U` too; what is left is a target
   `(δU′, a)`, `a` the `ū` entries at the two mask columns,
   satisfying `δg_ν(α_ν)(δU′) = Σ_c μ(c)·a_c` over those columns. That
   is the image of the **mask block**: on the R2/R3 kernel, the
   `F₂`-linear map taking the mask cells and the random row's cells at
   the mask columns, `(δZ, δR_mask)`, to the `ν` row-round pairs and the
   `ū` entries at the two mask columns. The mask-block theorem
   below says its image is all of that hyperplane, of `F₂`-dimension
   `128·(2ν + 1)`, outside a challenge set of probability
   `≤ (2ν² + 2)/2^{128}`.
3. **`S₃` by `P` (proved).** Let `G` be the matrix taking a row's
   padding coefficients to its symbols at the queried points; it has
   full row rank `|Q|` for `|Q| ≤ q` (§4.3). The relative target is
   `(δū_pad, δQ)` with `Σ_x eq(α, x)·δQ_x = G·δū_pad`. Give every row
   `x` the padding `G⁺δQ_x`, `G⁺` a right inverse. Then add to the random row's padding
   `φ_R^{-1}·(δū_pad − Σ_x eq(α, x)·G⁺δQ_x)`, which lies in `ker G` by the
   target's consistency: it moves `ū_pad` onto its target and no queried
   symbol. With the opening's samples ([`beep-opening.md`](beep-opening.md)
   §5.2) `G` grows to `A`, `t + 12` rows: the queried symbols and each
   row's 12 values `E_y(z)`, whose relations
   `Σ_x eq(α, x)·E_x(z) = Σ_c ū_c·z^{π(c)}` join the target's; the step is
   the same with `A` for `G` (Lemma A, its §5.3, gives the rank).

**Simulator.** Sample the challenges, then a uniform point of `C` in
flow order: `t` uniform on `T_τ^{127}`, with `V_field` and `s₀` from it;
the `ν` pairs uniform; `ū` uniform on the hyperplane the pairs fix; the
column rounds from `ū`; each row's queried symbols and row values
uniform except the random row's, which are solved from the consistency
relations (`φ_R ≠ 0`), then the samples' answers and the row rounds'
sample terms computed from the row values
([`beep-opening.md`](beep-opening.md) §5.2); the grind
nonces by search. Under the lemma this is the honest distribution
exactly. The distance is the probability that the lemma's hypothesis
fails, which by the three steps and the theorem below is contained in
`φ_R = 0` (`≤ ν/2^{128}`), `λ ∈ {0, 1}` (`≤ 2/2^{128}`) and
`Δ_{ν,n}(α) = 0` (`≤ (2ν² − ν)/2^{128}`):

$$
\varepsilon \;\le\; \frac{2\nu^2 + 2}{2^{128}}.
$$

Honest-verifier statistical zero knowledge follows at
every layout the code admits.

#### The mask-block theorem

**The map.** Fix a hiding layout: `ν`, `n` committed rows
(`2^{ν−1} + 2 ≤ n ≤ 2^ν`), support `S = [0, n_s)` with `n_s = n − 1`, the
random row `n_s`. Rows are integers
`x ∈ [0, 2^ν)`, `x₁` the most significant bit (bound first), and
`g(x)` the parity of `x`. The mask block's domain is the cells
`z_k(x) ∈ L` of mask column `Z_k` (`k ∈ {1, 2}`) on the rows `x < n`,
subject to R2 and R3,

$$
\sum_{x} \omega_1(x)\, z_1(x) = 0,\qquad
\sum_{x} \omega_2(x)\, z_2(x) = 0,\qquad
\omega_1(x) = [x < n_s],\quad \omega_2(x) = g(x)\,[x < n_s].
$$

The residual weight of `Z_k` is
`κ_k·ω_k(x)`, zero on the random row; `κ₁`, `κ₂` are the batch
weights R2 and R3 take (§2), both nonzero exactly when `λ ∉ {0, 1}`. The map `Φ_{λ,α}` sends the cells to the `ν` row-round pairs
`(c₀^{(r)}, c₂^{(r)})`, the constant and `X²` coefficients of

$$
h_r(X) = \sum_{k} \sum_{y \in \{0,1\}^{\nu-r}} \tilde z_k(\alpha_{<r}, X, y)\cdot \kappa_k\,\tilde\omega_k(\alpha_{<r}, X, y),
$$

and to the folds `ū_k = Σ_x eq(α, x)·z_k(x)`. It depends on `λ`
(through `κ`) and `α` only: the mask cells carry no orbit weight, so
`r''` does not enter, and `ξ`, `Q` come later. This is the map
`mask_block_rank_at` builds through the prover's own code.

> **Theorem (mask block).** For every `ν ≥ 2`, every
> `n ∈ [2^{ν−1} + 2, 2^ν]` and every split of
> the rows into `P`-rows then `L`-rows with the random row an `L`-row,
> there is a nonzero polynomial `Δ_{ν,n} ∈ F₂[α₁, …, α_ν]` of total
> degree at most `2ν² − ν` such that, whenever `λ ∉ {0, 1}`,
> and `Δ_{ν,n}(α) ≠ 0`,
>
> $$
> \dim_{\mathbb F_2} \operatorname{Im}\Phi_{\lambda,\alpha} \;=\; 128\,(2\nu + 1),
> $$
>
> the whole hyperplane `Σ_c μ(c)·ū_c = g_ν(α_ν)` of step 2. For `λ` and
> `α₁, …, α_ν` uniform and independent in `L`, the hypotheses fail with
> probability at most `(2ν² − ν + 2)/2^{128}`.

Every layout the code admits is covered: the layout enforces `ν ≥ 3`
(D3), the half-cube condition gives the range of `n`, and the random row
is the last committed row, above the `P`-rows. The theorem itself needs
only `ν ≥ 2`.

*Proof.* Four steps: the upper bound, the polynomial form, full rank at
`α = 0`, and Schwartz–Zippel.

**(i) Upper bound.** Every image satisfies the hyperplane relation
(§3.3's terminal on the mask cells, whose start-claim contribution
`Σ_x κ_k ω_k z_k` is zero on the kernel). As a functional on the
`2ν + 2` output coordinates it is nonzero: `c₁^{(ν)}` is recovered as
the running claim plus `c₂^{(ν)}`, so `g_ν(α_ν)` is `c₀^{(ν)}` plus
terms in `c₂^{(ν)}` and the earlier pairs, with coefficient 1 on
`c₀^{(ν)}`. So the image has
`F₂`-codimension at least 128 in `L^{2ν + 2}`, and the theorem is the
matching lower bound.

**(ii) The polynomial form.** The map is `L`-linear, so `F₂`-dimension is 128 times `L`-rank and the
claim is `L`-rank `≥ 2ν + 1`. The constraints do not involve `κ`, so
substituting `z_k ↦ κ_k^{-1} z_k` (an automorphism of the kernel when
`κ_k ≠ 0`, i.e. `λ ∉ {0, 1}`, §2) turns the pairs into those at
`κ = 1` and multiplies each fold by a nonzero constant; rank is
unchanged, so take `κ = 1`. The coefficient of cell `z_k(x)` in
`h_r(X)` is

$$
\mathrm{eq}(\alpha_{<r}, x_{<r})\cdot \mathrm{eq}(X, x_r)\cdot \tilde\omega_k(\alpha_{<r}, X, x_{>r}),
$$

and `ω̃_k` is a fixed multilinear polynomial over `F₂`, so each pair
entry is in `F₂[α₁, …, α_{r−1}]` of total degree `≤ 2(r − 1)`, and each
fold entry `eq(α, x)` has degree `≤ ν`. The kernel is cut out by
`F₂`-valued patterns, so it has an `F₂`-basis that does not depend on the
challenges. Let `M(α)` be the matrix of the `2ν + 1` functionals
`c₀^{(r)}, c₂^{(r)}` (`r ≤ ν`) and `ū₂` on that basis (the fold `ū₁` is
left out). Step (iii) shows `M(0)` has full row rank, so some
`(2ν + 1)`-minor `Δ_{ν,n}` of `M` is nonzero at `α = 0`, hence a nonzero
polynomial, of total degree at most the sum of its rows' degrees,

$$
\deg \Delta_{\nu,n} \;\le\; \sum_{r=1}^{\nu} 2\cdot 2(r-1) + \nu \;=\; 2\nu^2 - \nu .
$$

Wherever `Δ_{ν,n}(α) ≠ 0`, `M(α)` has rank `2ν + 1` and so does
`Φ_{λ,α}`.

**(iii) Full rank at `α = 0`.** Write `H = 2^{ν−1}` and
`t = n_s − H`, so `1 ≤ t ≤ H − 1` (this is where `ν ≥ 2` enters) and
the random row is `n_s = H + t`. Number the rounds by
`m = ν − r + 1`, the variables still free. At `α = 0`,
`eq(0, x_{<r}) = [x < 2^m]` and every fold keeps the lower half, so

$$
c_0^{(r)} = \sum_{x < 2^{m-1}} \big(\omega_1(x) z_1(x) + \omega_2(x) z_2(x)\big),\qquad
c_2^{(r)} = \sum_{x < 2^m} \sum_k \big(\omega_k(x) + \omega_k(x \oplus 2^{m-1})\big) z_k(x),\qquad
\bar u_k = z_k(0).
$$

For `r ≥ 2` every row involved is below `H < n_s`, so `ω₁ = 1`,
`ω₂ = g`, and `g(x) + g(x ⊕ 2^{m−1}) = 1`: `c₂^{(r)}` reads `Z₂` alone,
as `Σ_{x < 2^m} z₂(x)`. For `r = 1` the `Z₁` coefficient of `c₂^{(1)}` is
`[x < n_s] + [x ⊕ H < n_s]`, which is `[t ≤ x < H]` below `H` and
`[x = n_s]` from `H` up: **the random row's `Z₁` cell enters
`c₂^{(1)}` and no other functional** (it carries no weight, and every
other functional's support on `Z₁` is below `H`).

A combination of the `2ν + 1` functionals that vanishes on the kernel
equals `d₁K₁ + d₂K₂` on all cells, `K_k = Σ_x ω_k(x) z_k(x)` the
constraints. Write it as
`Σ_r (a_r c₀^{(r)} + b_r c₂^{(r)}) + c·ū₂ + d₁K₁ + d₂K₂ = 0` and read it
cell by cell, every cell named below being committed:

- **`Z₁`, the random row**: only `c₂^{(1)}` is there, so `b₁ = 0`.
- **`Z₁`, a row in `[H, n_s)`** (nonempty, `t ≥ 1`): only `K₁` is
  there (`c₂^{(1)}`'s coefficient is zero below `n_s`), so `d₁ = 0`.
- **`Z₁`, a row `x < H`**: what is left is `Σ_{r : x < 2^{ν−r}} a_r = 0`.
  On `x ∈ [2^j, 2^{j+1})` this is `Σ_{r ≤ ν−j−1} a_r = 0`; taking
  `j = ν − 2, …, 0` gives `a₁ = ⋯ = a_{ν−1} = 0` in turn, and `x = 0`
  gives `a_ν = 0`.
- **`Z₂`, row `H`** (in the support, odd parity): `H ≥ 2^{ν−r+1}` for
  every `r ≥ 2`, so with the coefficients already zero only `K₂` is
  left there, and `d₂ = 0`.
- **`Z₂`, a row `x < H`**: what is left is `Σ_{r ≥ 2 : x < 2^{ν−r+1}} b_r + c·[x = 0] = 0`.
  On `x ∈ [2^j, 2^{j+1})` this is `Σ_{2 ≤ r ≤ ν−j} b_r = 0`; `j = ν − 2,
  …, 0` gives `b₂ = ⋯ = b_ν = 0`, and `x = 0` gives `c = 0`.

So the `2ν + 1` functionals are independent modulo the constraints, and
`M(0)` has full row rank. (`ū₁` is the dependent one here: at `α = 0`
the hyperplane relation reads `ū₁ = c₀^{(ν)}`, `g(0)` being 0.)

**(iv) Schwartz–Zippel.** `Δ_{ν,n}` is a nonzero polynomial over
`F₂ ⊂ L` of total degree `≤ 2ν² − ν`, so for `α` uniform in `L^ν` it
vanishes with probability `≤ (2ν² − ν)/2^{128}`. With `λ ∈ {0, 1}`
(`≤ 2/2^{128}`), the union is `(2ν² − ν + 2)/2^{128}`. ∎

The simulator's `ε` adds the event `φ_R = 0` (`φ_R = Π_i eq(α_i, x_i)`
for `x = n_s`, one bad value per coordinate, `≤ ν/2^{128}`), which steps
2 and 3 use to reach `ū` and the queries through the random row.

**`ν = 2`.** The theorem holds there (step (iii) needs only `H ≥ 2`).
What fails at `ν = 2` is the stronger statement of §4.4, the pairs
reached by the support's mask cells alone: the support has `n_s = 3`
rows, so the kernel on it has `2·(3 − 1) = 4 = 2ν` dimensions, and the
four pair functionals have a one-dimensional dependency there (rank 3,
by a rank computation over `F₂(α₁, α₂)`). In the proof's terms, the
direction the support cannot supply is the one the first bullet of
(iii) takes from the random row's `Z₁` cell, the only cell that sees
`c₂^{(1)}` alone. The layout's `ν ≥ 3` (D3) is the staircase's
hypothesis; this theorem, which is what the simulator uses, does not need
it.

**Pinned in code.** `mask_block_rank_at`
(`ligero/protocol/mask_rank.rs`, re-exported from `morps_pcs::testing`
with `mask_block_rank`, which draws the challenges from a seed) builds
`Φ_{λ,α}` through the prover's own residual table and row-round kernel
(`fold_column`, `round_column`) and `ū`'s coefficient table. It spans the
domain by sampling: each sample is the mask cells as `commit_from` draws
them (uniform in `L`, then the R2/R3 corrections on rows
`R2_ADJUST_ROW` and `R3_ADJUST_ROW`), a uniform kernel element, and the random row's mask
cells uniform in `L`; reaching the target is a lower bound met, and (i)
is the matching upper bound.

- `the_mask_block_is_full_at_the_origin` (`ligero/protocol/tests.rs`,
  fast tier) runs it at `α = 0` for **every** admitted `n` at
  `ν = 3 … 7` and at three supports at `ν = 8`: step (iii)'s point, through the code, so the nonzero
  minor (iv) needs is checked where the proof names it. It also asserts
  the rank drops at `α = (1, 0, …, 0)` on `ν = 4`, `n = 10`, so the check
  can fail.
- At random challenges, which the theorem covers outside the `ε` set:
  `the_mask_block_has_full_rank` (fast tier: `test_layout()` and
  `n_rows ∈ {6, 7, 10, 15, 18, 31, 34, 63}`) and
  `the_mask_block_has_full_rank_at_s_and_s2` (`fixed_point`: `S` at
  `ν = 6`, `n = 50`; `S₂` at `ν = 6`, `n = 56`).

Not in code: a test on a tiny layout checking the lemma's hypothesis
whole, the rank of `M` over all of `ρ` against the dimension of `C`.

---

## 5. Conditions

- **D1** `q = 2^s ≥ t + m·ν` (`m = 2` samples a round, so `t + 12` at
  `ν = 6`: the padding hides the queried symbols and the samples' row
  values, [`beep-opening.md`](beep-opening.md) §3.4, §5.3), an aligned
  padding block containing it, out of the live columns and placed past
  them on the column cube, `cube_cols + q_len ≤ 2^{ν_c}`, a layout that
  does not fit refused. **The message length is `K = live_cols + q_len`, a multiple
  of eight**: the block is `q` rounded up by at most seven so that `ū`
  fills whole `UBar` messages (§4.3), and a **plain** layout, which has
  no block to round, must have a committed width that is a multiple of
  eight (`Layout::validate` refuses anything else and the shape search
  never proposes it). Soundness reads neither `q` nor `q_len`: proximity
  is priced at the rate `K/2^d`, and the search prices the rounded `K`.
  Otherwise any length: the block sits at an aligned offset with the live
  cube columns split around it, so no alignment zeros exist and the rate
  is arbitrary. **The offset is `wit_cols`**, falling back to
  `⌊live_cols/q⌋·q` on the tiny shapes where `wit_cols` is not a
  multiple of `q`; both are aligned. `live_cols`, not `cube_cols`: the
  pad block's alignment slack is logical only (§1, D3).
- **D2** The evaluation domain is a proper coset (`u₀ ∉ V`), necessary at
  any nonzero block offset (§4.3). It is `x^64 + span(x^0 … x^{d−1})`,
  proper exactly when `d ≤ 64`, the block-length cap of §1, one
  condition read twice (`code::AdditiveNtt::standard_coset`,
  `shape::DOMAIN_CAP`).
- **D3** Mask-region isolation (§1's rule) and layout capacity: two mask columns of the support rows, the pad block and `ζ`, and one row
  beyond the witness region, plus `q_len` out-of-cube message symbols a
  row. The mask region is **physical-only and outside the box**, so a
  column axis map never reaches it and the two compose in either mode;
  the region's complement in the box is structurally zero and
  uncommitted, and a constraint naming it is refused. **The pad block is an aligned `2^a × 2^{7 − a}` sub-grid.**
  - The block is in the mask columns,
    `a = min(7, ν−1)`, so it is `2^{7−a}` columns (one at `ν ≥ 8`, two at
    `ν = 7`) and its offset is a multiple of that width in the logical
    index. Where the witness is narrower than the alignment requires, the
    slack is **idle logical columns**, which widen the column cube (and
    `ν_c`) and are not committed.
  - Under a mask region, `ν ≥ 3` (`ligero::layout::MIN_MASK_NU`): the
    staircase theorem's hypothesis (§4.4). `Layout::validate` refuses a
    smaller cube; the fallible constructors and the shape search refuse
    the shape rather than pad it to eight rows.
  
- **D4** The patterns of R2/R3 are `1` and `g_x`, `F₂`-valued. As field
  constraints the pattern is the coefficient, so this is a design fact
  the layout supplies, not a condition on a source. One fixed packing
  basis shared by all sources.
- **D5** Negligible challenge events, all explicit: `φ_R ≠ 0`,
  `λ ∉ {0, 1}`, and `Δ_{ν,n}(α) ≠ 0`, the mask-block theorem's minor
  (§4.5), the complete list, of total probability
  `≤ (2ν² + 2)/2^{128}`. The staircase's hypotheses (`α₁ ≠ 1`, `ν ≥ 3`)
  are §4.4's and not the simulator's; `ν ≥ 3` is not an event: the
  layout enforces it (D3).
- **D6** `λ` squeezed after every constraint value; `r''` after `t`
  (seven challenges); the row and column challenges after `r''`, each
  row round's grind nonce after its pair and before its `α_i`
  ([`pcs-interface.md`](pcs-interface.md) §9); `ū` after the last row
  challenge and before the column rounds; the query-phase grind after
  the column rounds and before the query positions; both requirements bound into
  the statement. The grinds are on the transcript
  ([`hash-function.md`](hash-function.md) §5.1): a nonce is absorbed as a
  message, and the first query challenge's lane 1 — for a row round, the
  lane 1 of the challenge after `α_i` — must have its low bits zero.
- **D7** The row alphabets ([`packing-field.md`](packing-field.md) §2):
  the `P`-rows precede the `L`-rows, and no bit-weighted species carries
  weight on an `L`-row.

---

## 6. Costs and integration

**Wire:** zero overhead in kind. The `ν_c` column rounds are the
opening's in both modes, `2·ν_c` field elements; what a mask region adds
is its columns inside the column cube, which can lift `ν_c` by one over
the plain value of the same witness grid, and the `q_len` padding
coefficients of every row, which lengthen `ū`.

**Commitment:** two mask columns, the pad block's columns
(`2^{7−a}` of them, one from `ν = 8`) with `ζ` among them, one random
row and `q_len` coefficients a row. A witness narrower than the
alignment pays idle *logical* columns, which cost `ν_c` and no bytes.

**Prover:** one pass to form `t`; the mask fill with two conditioning
adjustments and `ζ` derived from the pad by one inverse-Frobenius sum;
the row and column rounds; one row combination for `ū`. The passes and
their kernels are [`sumcheck-kernels.md`](sumcheck-kernels.md) §8.

**Verifier:** the derivation (one formula), the `r''`-projection (the eq
table formula and 128 products); the rounds; and the terminal: `ũ(ξ)` from
`pcs.row_mle`, `P̂`'s row cells from their contraction's formula, and `μ̃(ξ)` by §7.3, about `128·(ν + ν_c)` multiplications per rank-1 claim plus one
`core.linear_map` call and `128·127/2` squarings
(§7.4), `O(ν + ν_c)` per field cell, per bit-weighted cell and per field
tensor, `O(ν + ν_c)` for the three mask species; then the query half
behind `pcs.grind_check` and `pcs.queries`. The squarings and the
products by constants are wiring in a circuit, not gates.

**Rank-1 sources.** A source whose cell weights factor as
`W(x,j,u) = a(x,j)·w_u` (one slot vector `w`, a varying scalar `a`;
eq-tensor evaluation claims are the canonical case) pays no per-cell
A-transforms: its orbit values come off one XOR-only pass over the cells
and its residual weights off one precomputed F₂-linear map
([`sumcheck-kernels.md`](sumcheck-kernels.md) §8.2). That map is
F₂-linear, not `L`-linear, so it applies to cube values and never to MLE
values (§7.2's forbidden shortcut; §7.3 gives the correct closed form).

**What a whole cell costs here: nothing.** A field-linear row stated as
field or row cells contributes to neither pass: it is absent from `W`,
so it has no per-cell transform, no `F_g` scatter and no `G_g` map, and
its residual weight is the coefficient copied. A source's **rank across
the cell/slot cut is the rank of its bit part alone**
([`zk-pads.md`](zk-pads.md) §5.6).

**Verifier equivalence.** The zk verifier is the non-zk algorithm with
different public parameters: no mode flag, no extra branches, rounds or
checks. The delta is in constants:
three extra structured weight terms in the batch (S4–S6 of §7.3, each
`O(ν + ν_c)`), one more row per opened column, the column rounds a wider
cube can add, and longer `ū`. The two modes share the coset domain, and
the recursive verifier is one circuit for both.

**Composition.** A level hands its opening one batch
(`morps_snark::pads::opening_batch`, [`pcs-interface.md`](pcs-interface.md)
§2.2, [`zk-pads.md`](zk-pads.md) §5.6): the witness's evaluation claim, a
`Constraint::masked` (the rank-1 eq tensor plus the evaluation's pad as a
field cell at coefficient 1); the statement's claims on its committed
block, each a field tensor plus its value's pad; the system's `K₁`,
`K₂` as row-cell constraints (`Constraint::from_row_by`); and the hidden
half, a field tensor a run plus `h_y`. Only the rank-1 part reaches `t`; the field
cells and tensors reach §7.3's direct species, and the row cells the
contraction. R1′–R3 join the same batch. Any future verifier check is
more constraints in the same batch, subject only to §1's isolation rule.

---

## 7. Weight evaluation: the twist identity

This section owns the residual map, the identity and the terminal
weight. `morps_pcs::ligero::twist` holds the tables and the identity's
references, `ligero::mu` the terminal. [`matrix-folding.md`](matrix-folding.md)
§9 cites it. Name correspondence: this doc's residual map `Ψ` is
matrix-folding's `Λ`; `Λ′` here is the orbit batching map below.

### 7.1 The residual map is a linearized polynomial

For a rank-1 row `W(x,j,u) = a(x,j)·w_u`, the residual weight is
`W′(x,j) = Ψ(a(x,j))` with

```
Ψ(t) = Σ_i eq(r'',i)·A_i = Σ_u β_u^∨·Λ′(w_u·t),
Λ′(z) = Σ_i eq(r'',i)·z^(2^i)
```

(§3.1's `A_i` at the cell; `Λ′` is F₂-linear because Frobenius is
additive and fixes F₂). The orbit weight of a rank-1 cell collapses,
`A_i = Σ_u β_u^∨·(t·w_u)^{2^i} = κ_i[w]·t^{2^i}`, so

```
Ψ(t) = Σ_{i<w} c_i·t^(2^i),      c_i = κ_i[w]·eq(r'', i),
κ_i[w] = Σ_u β_u^∨·w_u^(2^i)
```

and `Ψ` and its `c_i` are **λ-free**. A row batched with weight `L`
(folded into `a`) applies `Ψ` to `L`-scaled arguments, and Frobenius
moves the scalar through: the row's **effective coefficients** are
`c̄_i = c_i·L^{2^i}`, a squaring chain at application time. For a plain
cell-value claim (`w = β`) the `κ_i` are setup constants of the packing
basis, with `κ_0 = Σ_u β_u^∨·β_u = 1`; a transcript-derived slot vector
(the level's evaluation claim, `w = eq(intra, ·)`) forms its `κ_i[w]` per
claim through one linear map (§7.4). The identity covers both.

### 7.2 The identity

In characteristic 2, `eq(p, x) = Π_l (1 + p_l + x_l)`. Frobenius is a
ring homomorphism fixing F₂, and fixes Boolean coordinates, so on the
cube the twisted table **is** the table at the twisted point:
`eq(p,·)^(2^i)` restricted to the cube equals `eq(p^(i),·)` with
`p^(i) = (p_l^(2^i))_l`; both sides are multilinear, so their MLEs are
equal. Hence, for any evaluation point `ρ`:

```
Σ_x eq(ρ,x)·Ψ(eq(p,x)) = Σ_{i<w} c_i·Π_l (1 + p_l^(2^i) + ρ_l)
```

— a closed form: `w` eq evaluations at the Frobenius orbit of `p`, the
twisted coordinates fixed F₂-linear transforms of `p`'s bits.

> **[pin] The forbidden shortcut.** The right-hand side is **not**
> `Ψ(eq(p,ρ))`: Frobenius of the single evaluation twists `ρ` too,
> `eq(p,ρ)^(2^i) = Π_l (1 + p_l^(2^i) + ρ_l^(2^i))`, and the two agree
> only on the cube, where Frobenius fixes coordinates. `Ψ` and the
> per-cell `G_g` maps apply to **cube values only**, never to MLE
> values.

Per row, the ring-switched claim value takes the orbit form
`Σ_i c̄_i·f̃(p^(i))`, the anchor for tests.

### 7.3 The terminal pass

The terminal needs **one scalar**,

```
μ̃(ξ) = Σ_{x<n_rows} Σ_{j<cube_cols} eq(α, x)·eq(ξ, j)·W′(x, j),
```

the MLE of the batched residual-weight table at `(α ‖ ξ)`, a non-Boolean
argument on both axes. It decomposes λ-linearly by species, and every
species is an **evaluation** in the verifier's domain: additions,
multiplications, squarings (`Arith::square`, priced as wiring), constants,
the claim's public atoms, the challenges `λ, r'', α, ξ`, and the `w`
entries of the eq table at `r''` that the projection of §3.2 already
made (`mu::mu_at`). Write `L` for a constraint's batching weight
and

```
e_i(L) = eq(r'', i)·L^{2^i},        Ψ_w(L) = Σ_i κ_i[w]·e_i(L),
```

the per-power half every twisted species shares (`L^{2^i}` by a chain of
squarings). Only S1 and S3 are twisted; the masks have no bit weights.

| | species | form |
|---|---|---|
| S1 | an application constraint's rank-1 tensor | `Σ_i κ_i[w]·e_i(L)·R_i·C_i` |
| S2 | an application field cell `(y, g)` at `(x, j)` | `L·g·eq(α,x)·eq(ξ,j)` |
| S3 | a bit-weighted sparse cell (`Explicit`), coefficient `c` | `Ψ_{w_y}(L·c)·eq(α,x)·eq(ξ,j)` |
| S4 | R2, the `Z₁` column | `L·P(α, n_s)·eq(ξ, z1_col)` |
| S5 | R3, `Z₂` on the odd-parity rows | `L·P_g(α, n_s)·eq(ξ, z2_col)` |
| S6 | R1′, the pad block with `ζ` at its position 0, **at coefficient 1** | `B(r'', α, ξ)` |
| S7 | a field tensor: `2^k` field cells of one row at a point `p` | `L·g·eq(α,x)·Π_{l<k}(1 + p_l + ξ_l)·eq(ξ_{≥k}, j₀ >> k)` |
| S8 | the opening's samples (`B̃(ξ)`, [`beep-opening.md`](beep-opening.md) §3.1), every round `j`, sample `s` | `γ_{j,s}·Π_{b<ν−j}(1 + α_{j+1+b}(1 + z^{2^{ν_c+ν−j−1−b}}))·Π_{b<ν_c}(1 + ξ_b(1 + z^{2^b}))`, `z = z_{j,s}`, over the whole message at the positions `π` (padding at `cube_cols + p`); `ligero::protocol::b_tilde` |

The batch's **row cells** are not a species: their whole contraction is
the one contraction (§3.3), added to `μ̃(ξ)` before the product
with `ũ(ξ)`. The species add because the residual-weight map is
F₂-linear in the slot weights: at one point a constraint's tensor (S1)
and its scatter (S3) are separate summands, so a bit-weighted cell
beside a rank-1 part costs nothing extra.

**The shared pieces.**

- **Boolean eq factors.** For a fixed cell `(x, j)`,
  `eq(α, x)·eq(ξ, j) = Π_l (α_l or 1 + α_l)·Π_l (ξ_l or 1 + ξ_l)`:
  `ν + ν_c` products, the `(a, 1 + a)` pairs built once.
- **Prefix sums over a ragged range**, `P(a, n) = Σ_{x<n} eq(a, x)` and
  `P_g(a, n) = Σ_{x<n} g(x)·eq(a, x)`, `g` the parity: split `[0, n)`
  into its dyadic blocks `[h·2^k, (h+1)·2^k)`; on a block
  `Σ_x eq(a, x) = eq(a_{≥k}, h)` and
  `Σ_x g(x)·eq(a, x) = eq(a_{≥k}, h)·(g(h) + Σ_{l<k} a_l)` (in
  characteristic 2 the MLE of parity is the coordinate sum). `O(ν)` each.

**S1, the rank-1 species** (point `p = p_c ‖ p_r`, slot weights `w`,
rows truncated to the claim's `n` committed `P`-rows):

```
μ̃₁(ξ) = Σ_{i<w} c̄_i·R_i·C_i,
R_i = Σ_{x<n} eq(α, x)·eq(p_r^(i), x),
C_i = Σ_{j<2^{cbits}} eq(ξ, j)·eq(p_c^(i), j),
```

on a full block each factor a product of `(1 + a_l + p_l^{2^i})` over the
point's coordinates times `(1 + a_l)` over the ones it does not reach (`a`
the axis's point, `α` or `ξ`): about `w·(ν + ν_c)` multiplications. The
`p^(i)` are squaring chains of the claim's atoms, walked a power at a
time. The forbidden shortcut is not taken: both factors are the
truncated tensors' MLEs.

**S1's ragged rows: the full cube and a multiplication a block**
(`mu::PairPrefix`). Cover `[0, n)`
by aligned dyadic blocks `[h·2^k, (h+1)·2^k)`. On a block the
coordinates `≥ k` are fixed to `h`'s bits, which are **Boolean**, so

```
Σ_{x in block} eq(α, x)·eq(p^(i), x) = eq(α_{≥k}, h) · eq(p_{≥k}, h)^{2^i} · Π_{l<k} s_l,     s_l = 1 + α_l + p_l^{2^i}
```

since Frobenius fixes `0` and `1`. The point's half `eq(p_{≥k}, h)` is
computed once per claim and squared per power (no gate); the `α` half
once outright; their product, the block's monomial `M`, is one
multiplication a power. The free products nest, so the blocks are summed
by Horner from the widest level down,

```
R_i = (…((M^(K)·s_{K−1} + M^(K−1))·s_{K−2} + …)·s_0 + M^(0),
```

the full product's own steps plus a monomial a block. Two covers, the
cheaper taken: `n`'s digits (a block per set bit), or the whole `2^ρ`
cube, `ρ = ⌈log₂ n⌉`, plus the blocks of `[n, 2^ρ)`, **added**
(subtraction is addition in characteristic 2). A row point longer than
`ν` (the row map of §1) and one shorter (the subcube lift) are the same
case: the coordinates past the cover are zero bits of every block,
factors `1 + α_l` and `1 + p_l` of its two halves, squared with it.
`protocol::reference::orbit_pair_prefix` is the per-digit reference it is
pinned against.

**S1's column factor.** Every box column is committed
(`pcs-interface.md` §4.4), so `C_i = Σ_{c<2^{cbits}} eq(ξ, c)·eq(p_c^(i), c)`
is the ragged pair prefix the rows use at the whole column cube: the
ordinary eq product `Π_{l<cbits}(1 + ξ_l + p_{c,l}^(i))·Π_{l≥cbits}(1 + ξ_l)`,
its point squared from power to power and its `ξ` tail built once
(`mu::PairPrefix`).

> **[pin] Region alignment.** §1's isolation rule zeroes every
> application row on the mask columns, the pad block and the random row,
> so a witness row's weights are **not** the full cube tensor. The layout
> places each claim-bearing region as an aligned power-of-two block (or a
> ragged prefix of one) whose lifted tensor vanishes off-region for free;
> raggedness is harmless because ghost rows carry zero data. The
> constraint is only that the secret-data regions (mask columns, pad
> block, random row) sit outside the claim blocks; the random row is the
> tight case, a committed row outside every claim block. A claim that
> broke this would have to be written as the tensor minus its
> restriction to the mask regions, a sum of a few tensor terms each
> twist-evaluable; no claim does.

**S2, field cells:** `L·g·eq(α, x)·eq(ξ, j)`, `ν + ν_c + 2` products a
cell, `g` in the verifier's value ring (a public atom, or a node on a
tape). No `Ψ`, no orbit, no leaf: this is the species that keeps the
succinct terminal for a constraint carrying both a tensor and field
cells.

**S3, bit-weighted sparse cells:** each cell's fixed slot vector `w_y`
enters through its `κ_i[w_y]`, constants of the shape, and its
coefficient folds into `L`: `Ψ` is F₂-linear in the weights and **not**
`T`-linear, so the coefficient cannot be pulled through `κ`. For a basis
vector, `κ_i[e_t] = β_t^∨`.

**S4, S5 (R2, R3):** field constraints, so products of three scalars
with no `Ψ`: the ragged prefix `P(α, n_s)` or `P_g(α, n_s)` over the
support rows, the weight, and the column's factor `eq(ξ, c₀)`.

**S6 (R1′):** the pad cells are **orbit cells** of weight `eq(r'', j)`,
so on §1's aligned block

```
B = Σ_{j<128} ω_j·eq(α, x_j)·eq(ξ, c_j)      (ω_0 = 1, ω_j = eq(r'', j) for j ≥ 1)
  = S · ( Π_l (1 + r''_l + a_l) + (1 + eq(r'', 0))·Π_l (1 + a_l) ),
```

with `a_l` the free coordinates of `α` and `ξ` below the cut and
`S = eq(α_{≥a}, x₀ >> a)·eq(ξ_{≥7−a}, c₀ >> (7−a))` the Boolean tails
above it, using `Σ_{b∈{0,1}} eq(r,b)·eq(α,b) = 1 + r + α` for each free
coordinate; no constant map. Position 0 is `ζ` at coefficient 1, and the
`(1 + eq(r'', 0))` factor turns its `eq(r'', 0)` into 1; `eq(r'', 0)` is
read off the leaf before entry 0 is replaced. The block's alignment is what makes this a product at
all: `eq(r'', j)` splits along the same cut as `eq(α, x_j)·eq(ξ, c_j)`
exactly when the low `a` bits of `j` are the row and the rest the column
offset.

**S7, field tensors** (`FieldTensor`, a level's claim on its committed
block, [`recursion.md`](recursion.md) §3.6): `2^k` field cells of one
row, cell `j₀ + c` at coefficient `g·eq(p, c)`. Over the aligned run
`Σ_c eq(p, c)·eq(ξ_{<k}, c) = Π_{l<k}(1 + p_l + ξ_l)`, and the row and
the columns above the run are one Boolean prefix: `ν + ν_c` products,
no table. `Constraints::new` refuses a block that is not `2^k`-aligned
inside one row of committed columns.

**Degree.** Every species is in the domain, `ζ`'s included, so the
opening's longest challenge path is a species' and not the round
recovery chain's: it is R3's, `w_{n+2}·P_g(α, n_s)·eq(ξ, z2_col)`.
`morps-pcs/tests/degree_audit.rs` pins the opening tape's
`(total, challenge)` degree and checks the zk-IOP bounds as a property:
degree at most 2 in messages, at most 1 in committed cells.

**In recursion** the same check is the opening's own column rounds plus
circuit arithmetic: the circuit computes `μ̃(ξ)` directly (every species
above is `Ring` arithmetic on values the verifier holds, and the
products by constants and the squarings are wiring, so there is no `128²` gate term), and what is left for the consumer is `ũ(ξ)`, a claim on the
child's committed row, while the contraction of the child's relations is
its tape's nodes, which the parent writes out as gates ([`recursion.md`](recursion.md) §2.5, §3.5). The
column rounds' messages are evaluation-form like every sumcheck's: the
chained `c₁` recovery is the char-2 sum rule
([`sumcheck-kernels.md`](sumcheck-kernels.md) §1).

### 7.4 The `κ` coefficients through one linear map

S1's `κ_i[w] = Σ_u β_u^∨·w_u^{2^i}`, for a transcript-derived `w`, is
128 squaring chains of the slot vector and a `128 × 128` contraction
against `β^∨` per power. Frobenius is a field automorphism, so

```
κ_i[w] = (Σ_u (β_u^∨)^{2^{128−i}}·w_u)^{2^i} = Sq^i(t_i),      t = M·w,
M[i][u] = (β_u^∨)^{2^{128−i}},
```

one map on the 128 weights, then `i` squarings for output `i`,
`128·127/2` in all. `M` is the CART matrix **`pcs.untwisted_duals`**, a
dense `128 × 128` setup constant of the field and the packing basis
([`matrix-catalog.md`](matrix-catalog.md) §4.12), and the
verifier applies it through the leaf **`core.linear_map`**: `y = M·x`
for a fixed matrix named by content hash, `param = [n_in, n_out]`
([`verifier-artifact-format.md`](verifier-artifact-format.md) §7). The
call is made once per rank-1 species (`mu::mu_at`'s `MapOracle`, bound to
`Source::leaf`), so native and traced agree by construction; a decider
resolves the hash against its store. It is the only matrix an opening
tape names, and it is a setup constant, not a committed one.

**Why a leaf and not `Ring` arithmetic.** The registry's criterion is
that a leaf is for what `Ring` cannot express. A constant-matrix product
is expressible, so `core.linear_map` is a deliberate exception, taken on
size grounds and bounded by its semantics: the matrix is never per-proof
data, so it adds no per-proof context, and the audit prices the call as
the linear thing it is (each output's degrees the maximum over the
inputs, no gate).

### 7.5 Tests

- §7.1/§7.2 at small `ν` (`ligero::twist`): `Ψ` and the eq table
  materialized, the MLE evaluations against the closed forms at random
  points; `c_i` against interpolation of `Ψ` on a basis; `κ_0 = 1`; the
  orbit coefficients against the weight definition
  (`the_orbit_coefficients_are_the_eq_outputs`).
- **The forbidden-shortcut regression**: `Ψ(eq(p, ρ))` differs from the
  correct value at random non-Boolean `ρ`.
- §7.3 (`ligero::mu`): the dyadic prefix sums against cube sums, the
  row factor against `orbit_pair_prefix` at every power and every `n`,
  the column factor against the truncated tensor with the forbidden
  shortcut asserted *different*, the pad block's closed form against the
  direct 128-term sum at every `a` and offset, `Ψ_w` against the cell's
  residual weight with and without a coefficient, the axis-map column
  factor against the gathered cube sum, and the rank-1 species assembled
  through the `core.linear_map` oracle against the direct power sum
  (`the_rank_one_species_is_the_kappa_sum`).
- End to end (`ligero/protocol/tests.rs`):
  `mu_in_domain_matches_the_dense_contraction` (on real transcripts, both
  modes, ragged rows, several layouts, a batch carrying every
  species, `μ̃(ξ)` equals `Σ_j eq(ξ, j)·w_j` from the dense reference);
  `the_column_rounds_end_in_one_evaluation`;
  `masks_engage_exactly_when_the_layout_hides`;
  `the_opening_tape_decides_what_native_decides`.

---

## 8. Status

| item | status |
|---|---|
| `t` uniform on `T_τ^{127}`, and `V_field` a public function of `t` and `v` (§4.1) | proved, exact: a direct one-time pad |
| `ū` and the column rounds (§4.2) | proved, short argument |
| query masking (§4.3) | proved, worst-case query sets |
| staircase coverage theorem (§4.4) | proved, ragged rows, one `α`-event; hypotheses `λ ∉ {0, 1}` and `ν ≥ 3`, the latter enforced by the layout (D3) |

| joint distribution and simulator (§4.5) | proved: lemma, `t` block, padding block, and the mask-block theorem for every `ν ≥ 2`, every admitted `n`, `ε ≤ (2ν² + 2)/2^{128}` (full rank at `α = 0` by elimination, Schwartz–Zippel on a minor of degree `≤ 2ν² − ν`); the specialization pinned by `the_mask_block_is_full_at_the_origin` (every `n` at `ν = 3 … 7`), random challenges by `the_mask_block_has_full_rank` and the deployed, `S` and `S₂` checks; not in code: the lemma's hypothesis checked whole on a tiny layout |
| twist identity (§7.2) and linearized form (§7.1) | proved, short arguments; implemented and pinned |
| column sumcheck (§3.3): `ν_c` rounds, terminal `μ̃(ξ)·ũ(ξ)` | implemented and pinned; soundness `2·ν_c/|T_τ|` on top of the row half's; zero knowledge from `ū` being sent |
| every species of `μ̃(ξ)` as arithmetic in the verifier's domain (§7.3) | implemented and pinned, axis maps included |

Three design facts every formulation of this module has kept: a single
masking object cannot blind the terminal round (§4.4); randomness is
spent on the first surface it covers (§4.2); a mask *blinds* only
through coefficients the protocol gives it (§1's rule, §2), however
widely its cells appear through MLEs.
