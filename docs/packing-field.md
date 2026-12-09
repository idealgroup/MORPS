# The packing field

**Status:** normative definition of how a committed cell's 128 bits are
coordinates of an element of the challenge field `L = F_{2^128}`: the
packing basis `x^u` and its trace dual, the two row alphabets, the ring
switch's orbit form, and where the packing meets the commitment. Code
wins until this doc is fixed.

**Where this sits.** The opening that uses the packing is
[`zk-lincheck.md`](zk-lincheck.md) (the mask region is its §1–§2); the
caller's view of the grid, the search and the axis maps are
[`pcs-interface.md`](pcs-interface.md) §1 and §4.

**Code.** `morps_cart::builtin::{trace, dual_basis, packing_basis}`, `morps_field::{PACKING, LOG_PACKING}`, `leaf::orbit_check`,
`ligero::twist::kappa_of`, `morps_ntt`
(`AdditiveNttF128`, `basis`), and the row
alphabets in `morps_core::cs::{Grid, regions}` and `ligero::layout`.

---

## 1. What is fixed

- The **challenge field** `L = F_{2^128}` (`morps_field::F128`, GHASH's
  polynomial basis): the transcript, every sumcheck, `ū`, the field-cell
  species and the column sumcheck. Every committed cell is an `F128`;
  there is no second field type.
- The **bit axis**: the witness is a packed bit vector, 128 bits a cell
  (`morps_core::cs::regions`: a bit region's cell `c` is bit `c`, cell
  `c/128`, slot `c%128`), so a CART matrix that indexes bits names bits,
  not cells.
- The **commitment**: one zk-Ligero instance, rows encoded, columns
  hashed, one batch, the claim-level ring switch, the derivation
  `V_field = v + Σ_{i≥1} t_i^{2^{-i}}` ([`zk-lincheck.md`](zk-lincheck.md) §3).

---

## 2. The packing basis and its encoding

**Definition.** The encoding of a 128-bit vector is

```
b  ↦  Σ_{u<128} b_u·x^u  ∈  L,
```

so the **packing basis** is `β_u = x^u` (`morps_cart::builtin::packing_basis`), and in the
GHASH basis the encoding is the identity on the `u128` bit pattern: a
cell's bit `u` is bit `u` of its word. Its **trace dual** `β_u^∨ ∈ L` is
taken with respect to the absolute trace `Tr = Tr_{L/F₂}`
(`morps_cart::builtin::trace`): `Tr(β_u^∨·β_v) = [u = v]`, so

```
bit_u(f) = Tr(β_u^∨·f)        for every f ∈ L.
```

The dual is not the identity; `morps_cart::builtin::dual_basis` builds it once by
inverting the trace's Gram matrix `G[u][v] = Tr(β_u·β_v)`, which is
nonsingular because the trace form of a separable extension is
nondegenerate (`the_dual_basis_is_dual`).

The power basis is a product basis, `β_u = Π_i (x^{2^i})^{u_i}`, so
packing is the multilinear extension of a cell's bits at
`(x, x², x⁴, …)` and reading a bit back is the trace against the dual.

**Two row alphabets: `P`-rows and `L`-rows.** Rows are independent codewords
over the same evaluation points, and a Merkle leaf is the concatenation
of each row's symbol at one position. The committed matrix has

- **`P`-rows** `[0, n_P)`: the packed bit witness, and the mask columns'
  cells on those rows;
- **`L`-rows** `[n_P, n_P + n_L)`: every field-valued slot (a padded
  level's pads, its free cells and system pads, `z` cells, a statement's
  committed block), then a hiding layout's zero pad rows and, last, the
  random row.

Both are 16-byte `F128` symbols on one domain (§4.2), so the two
alphabets are one symbol; what separates them is the role of a row, and
the partition is kept for the two things below that read it: isolation
by alphabet and the allocator's seam (`Grid::{p_rows, l_rows}`,
`Layout::p_rows`).

**What acts on what.** A constraint decides how a cell is read, not the
row it sits in. Bit-weighted species (a rank-1 claim, `Explicit` cells)
go through the ring switch. Cells read whole skip the ring switch and are
how every cell of an `L`-row is addressed; one may also sit in a `P`-row
(R2 and R3 do this). After `r''` the protocol does not distinguish them:
the residual lincheck is `Σ_y f(y)·[W′(y) + G(y)]` over all cells as
elements of `L`.

**Isolation by alphabet.** No bit-weighted species may carry weight on
an `L`-row. The `bit_u` identity of §3 holds for every cell, so this is
a rule of the layout, not of the field: the bit witness is the `P`-rows,
and a claim about bits is a claim about them. It is asserted where the
batch is built (`Constraints::new`, whose rank-1 row table stops at the
`P`-rows), in the residual table's window, in `μ̃(ξ)`'s species
(`mu::constraint`) and in the prover's debug checks
([`zk-lincheck.md`](zk-lincheck.md) §1, D7; `isolation_by_alphabet`).

**Addressing is piecewise.** The flat bit axis runs through the
`P`-rows and then the `L`-rows, joined at `Grid::l_base_bits`
(`p_rows·wit_cols·128`). A statement's bit regions must lie in the
`P`-rows and its element regions in the `L`-rows, so one allocator
cursor crosses the seam once: a proof places all its bit regions, then
all its element regions (`element_regions_start_at_the_l_row_offset`,
`the_allocator_places_slots_in_the_l_rows`). An element index is a cell
index.

---

## 3. The ring switch in orbit form

Let the batched bit weights be `W(y, u) ∈ L` for cell `y` and slot
`u < 128`, and `f(y) ∈ L` the cell. Since `{2^{-i} : i < 128}` is the
whole Galois group of `L`,

```
bit_u(f) = Tr(β_u^∨ f) = Σ_{i<128} (β_u^∨ f)^{2^{-i}}.
```

Define the **orbit values**, each an `L`-linear functional of the cells:

```
t_i = Σ_y f(y)·A_i(y),      A_i(y) = Σ_{u<128} β_u^∨·W(y, u)^{2^i},      i < 128.
```

Then the batch's bit part is

```
B = Σ_{y,u} W(y, u)·bit_u(f(y)) = Σ_{i<128} t_i^{2^{-i}},
```

with `2^{-i}` `L`'s inverse Frobenius, `128 − i` squarings. The prover
sends `t_1 … t_127` (index 0 is `L`-linear, so `A_0` joins the residual
weight directly and `t_0` is not sent); the verifier computes
`Σ_{i≥1} t_i^{2^{-i}}` by one formula (`leaf::OrbitCheck`, 127 inputs to
one output, `leaf::orbit_check`, recorded as the tape's nodes), sets
`V_field = v + Σ_{i≥1} t_i^{2^{-i}}`, squeezes the seven challenges
`r'' ∈ L^7`, and starts the sumcheck at

```
σ₀ = Σ_{i≥1} eq(r'', i)·t_i + V_field,      W′(y) = A_0(y) + Σ_{i≥1} eq(r'', i)·A_i(y) + G(y).
```

On the wire `t` is one `SHatHead` (`t_1 … t_7`) and 15 `SHat`
(`msg::OPENING_SWITCH`). The protocol around this is
[`zk-lincheck.md`](zk-lincheck.md) §3.

**Relation to the bit matrix.** `Ŝ⟨c⟩ = Σ_i (β_c^∨)^{2^i}·t_i`
(`morps_cart::builtin::untwisted_duals`), a Moore matrix on a basis, invertible and
`L`-linear, so the two messages carry the same information; the verifier
reads the derivation off `t` and never needs `Ŝ`.
`pcs.untwisted_duals` is built from the same table
([`matrix-catalog.md`](matrix-catalog.md) §4.12).

**The prover.** For a rank-1 claim `t_i = κ_i[w]·Σ_g β_g^{2^i}·F_g`
(`twist::kappa_of`), with `F_g = Σ_y bit_g(a(y))·f(y)`: the XOR-only
witness pass (`fast::f_acc_from_residual`) and a `128 × 128` product by
constants (`fast::orbit_from_f_acc`). `g` runs over the `L` basis (the
eq scalar and the batched weights are elements of `L`), `i` over the
Frobenius powers.

### 3.1 The pad, restated

The message is 127 elements of `L`, so it is padded by 127 elements of
`L` directly: 127 uniform pad cells `π_j`, `j ≥ 1` (`layout::PAD_CELLS`),
laid out with `ζ` at position 0 as an **aligned `2^a × 2^{7 − a}`
block** (`Layout::{pad_cell, zeta_cell}`), each pad cell with orbit
weights `A_i(π_j) = [i = j]`, so

```
t_j = t_j^{app} + π_j,      W′(π_j) = eq(r'', j),      ζ := Σ_{1≤j<128} π_j^{2^{-j}},
```

and R1′ is `Σ_{j≥1} π_j^{2^{-j}} + ζ = 0` with `ζ` a field cell of
coefficient 1, entering the batch at coefficient 1 and not at a batch
weight, since `λ` does not factor out of `(λ^a π_j)^{2^{-j}}`. `t` is the true message plus a
uniform element of `L^{127}`, an exact one-time pad; `V_field` is padded
by `ζ`; and on the aligned block the pad's species of `μ̃(ξ)` factors
into two chains of `1 + r''_l + (α or ξ)_l`. The normative statement,
the placement and the proofs are [`zk-lincheck.md`](zk-lincheck.md) §1,
§2, §4.1 and §7.3 (S6).

---

## 4. Where the packing meets the commitment

### 4.1 Shape and the domain cap

A cell is 128 bits, so a witness of `2^m` bits is `2^{n0}` cells with
`n0 = m − 7` (`Shape::n0`, `morps_field::LOG_PACKING`); the `P`-rows hold them and the
`L`-rows are as many as the field-valued slots need. The aligned-witness
layout needs a proper coset ([`zk-lincheck.md`](zk-lincheck.md) §4.3,
D2), and the standard coset's basis is `x^0 … x^{63}` with offset
`x^{64}`, so `log_domain ≤ 64` (`shape::DOMAIN_CAP`); the search's own
ceiling, `log_domain ≤ 40`, is lower.

### 4.2 The code

The evaluation domain is the standard coset
`x^{64} + span(x^0, …, x^{d−1})` (`AdditiveNttF128::standard_coset(d)`,
re-exported as `code::AdditiveNtt`), for every row of both alphabets
(`codewords_are_coset_encodings`). `commit` reaches the code through its
transform and `lookup_encode` through the matrix's basis tables
(`morps_ntt::basis::Tables`, `row` and `offset`), so they are
basis-agnostic.

### 4.3 Serialization

A Merkle leaf is `salt ‖` one 16-byte symbol per committed row, `P`-rows
then `L`-rows, an opened column likewise (`Layout::leaf_symbol_bytes`,
`16·n_rows`; `lo ‖ hi` little-endian). Every 16-byte string is an `F128`,
so every leaf decodes and nothing is canonicalised.

### 4.4 The mask region

The mask region's cells are ordinary 128-bit cells: the mask columns
`Z₁` and `Z₂` are physical columns after the pad block
(`Layout::{z1_col, z2_col}`), every mask cell is uniform in `L`, and the
two conditioned cells are `Z₁`'s on row 0 and `Z₂`'s on row 1
(`R2_ADJUST_ROW`, `R3_ADJUST_ROW`). The normative layout is
[`zk-lincheck.md`](zk-lincheck.md) §1, §2.

### 4.5 The statement side

The Keccak statement writes the caller's 128-bit words (`pack_states`),
and the commitment reads cells out of them. The bit index inside a
state's `2^{12}`-bit block is
`layout::cell(x, y, z) = (y << 9) | (x << 6) | z`, so a cell is two
lanes and the bit MLE through the grid is the committed MLE
(`the_bit_mle_is_the_committed_mle`). A point's seven in-cell
coordinates come first, so a claim's slot weights are 128 long
(`morps_field::eq_table` of them).

### 4.6 Format and registry

- **CART.** The NTT descriptor's domain is the standard coset or the
  subspace ([`cart-format.md`](cart-format.md) §6).
- **Catalog.** `pcs.encode` is per shape: the child's `OpeningStatement`,
  `OpeningCode` and the query check encode on its domain, and the CART
  file names it; `pcs.untwisted_duals` is one `128 × 128` matrix
  ([`matrix-catalog.md`](matrix-catalog.md) §4.1, §4.12).
- **Formulas.** The orbit derivation takes 127 inputs to one output, a
  Horner chain of 127 (add, square) steps.
- **Wire.** One `SHatHead` (arity 7), then 15 `SHat` of arity 8
  (`msg::OPENING_SWITCH`, `msg::shat_msgs`)
  ([`pcs-interface.md`](pcs-interface.md) §3.3).

---

## 5. Pins

- `morps-cart/src/builtin.rs`: `the_dual_basis_is_the_trace_dual`,
  `duals_untwist_to_the_dual_basis` (the one dual basis and untwisted
  duals table).
- `ligero.rs`: `orbit_check_is_the_inverse_frobenius_sum`,
  `orbit_check_kat`, `usum_identities`, `pad_constraint_is_one_time_pad`.
- `ligero/twist.rs`: `kappa_zero_is_one`,
  `the_orbit_coefficients_are_the_eq_outputs`,
  `s0_anchor_against_the_real_ring_switch`.
- `ligero/fast.rs`: `f_acc_from_a_residual_matches_the_cell_scatter`,
  `orbit_from_f_acc_matches_the_dense_orbit_values`.
- `ligero/commit/tests.rs`: `codewords_are_coset_encodings`,
  `the_pad_block_is_an_aligned_sub_grid_at_every_row_count`.
- `zk/tests.rs`: `isolation_by_alphabet`, `the_allocator_places_slots_in_the_l_rows`,
  `the_orbit_message_is_uniform`; `regions.rs`:
  `element_regions_start_at_the_l_row_offset`.
- `zk/tests.rs` (`cart`): `the_untwisted_map_and_a_frobenius_chain_are_kappa`, and
  `pcs.untwisted_duals`' hash in `the_maps_hashes_are_pinned`.
- `ligero/grid.rs`: `the_bit_mle_is_the_committed_mle`.
