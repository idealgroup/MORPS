# The matrix catalog

**Status:** normative spec. Last checked against code 2026-10-03.

This is the catalog of the **fixed matrices** the recursion statement and
its tests name: what each one is, which CART construction expresses it,
where it is emitted, and what pins it to the code that computes it.
Several consumers must agree on these objects byte for byte:

1. **The verifier artifact**: a matrix-carrying leaf (`core.linear_map`,
   `level.matrix_mle`, `keccak.fixed_contract`) declares its matrix
   through `Leaf::matrix`, and the artifact's matrix and declared tables
   list content hashes (`verifier-artifact-format.md` §6). Those are CART
   hashes (§3) of §4's entries.
2. **The decider**: the deferred evaluations a level leaves are
   evaluations of these matrices, which it reads from files
   (`morps_cart::store::MatrixStore`) rather than re-deriving index
   arithmetic on its own side.
3. **The accumulator**: a deferred claim binds *which* matrix it is about
   by this hash.

**Entry numbers are stable.** An entry that is retired keeps its number,
which is never reused (§7 lists them), so a citation of an entry never
silently names another.

## 1. What is (and is not) a matrix here

A **matrix** is a fixed linear object over the statement's index spaces:
determined entirely by public parameters (dimensions, layout geometry,
the LCH basis, the hash's byte layout), independent of any witness,
proof, or challenge (`cart-format.md` §1). It gets a CART record and a
content hash. Three neighbouring kinds of object are not matrices, and
belong elsewhere:

- **Challenge-dependent weights** — an eq tensor at a challenge, a
  selector's terms. These are computed by the verifier (in `Ring`
  arithmetic, or by a leaf when `Ring` cannot express them). A leaf may
  have a matrix as its context (`level.matrix_mle` over `level.system`),
  but the leaf is computation and the matrix is data, and the two are
  named separately.
- **Claim algebra** — message extraction, `msg_{t+1} = rate(in_{t+1}) ⊕
  rate(out_t)` (`hash-function.md` §3): the same weight applied to two
  cells and a characteristic-2 sum of two scalars. No fixed matrix.
- **Per-proof data** — the Merkle cap, the query indices, the one-hot
  lookup they select. A cap is absorbed transcript data that differs per
  proof; a level reads it through a tile (`selector-level.md` §2).

## 2. How a matrix is expressed

Canonical: `cart-format.md` §5. A matrix is a row space, a column space, a
replication, and a body: a node of an expression over its local blocks
(`Kron`, `Sum`, `Relabel`, `Frob`) ending in terminals (`Id`, `Outer`,
`RunList`, `Rot`, `Csr`, `Affine`, the builtins `Ntt`, `Phi`,
`UntwistedDuals`). Spaces
are ordered blocks of bit widths, block 0 in the low bits — which is why every
space below declares its fastest-varying axis first.

**Each entry below states its expression and pins it (`[pin]`)**: across
kinds and across composite expressions the content hash is not a function of
the map alone (`cart-format.md` §8), so the catalog is the rule a second
writer follows. Within a terminal kind, the loader's normal forms
leave one encoding per map, and the terminal's contents come off the map.

## 3. Identity

A matrix's identity is its **CART content hash**:
`Matrix::content_hash` = SHA3-256 over `canonical_bytes` under the
domain `CART/matrix/v5\0` (`morps_cart::canon`, `cart-format.md` §8).
The canonical form replaces pool ids with the contents they name and
excludes names and file position, so identity tracks the matrix, not the
file it arrived in. A `Frob` node's identity is its child's hash on the same
spaces (`cart-format.md` §5.5, §8).

### 3.1 Dimensions are parameters, not constants

Every entry's dimensions are functions of the statement or the shape,
read off it, never passed by hand. The same entry at two shapes is two
matrices and two hashes: the entry is the family, the hash is the
member. Two shapes that commit with the same code hash the same
`pcs.encode`, and every dimension of the code moves the hash, its
evaluation domain among them.

### 3.2 Emission is shape-driven

Each emitter takes the object it describes (a shape, a layout, a child
system) and returns bytes; nothing about a matrix is supplied
independently of what it describes.

## 4. The catalog

**Bit order.** Every matrix is read LSB-first — variable $$k$$ is bit
$$k$$ of the index, the one eq table `morps_field::eq_table` — in the
chain, the folds, the PCS and the decider alike. The rule is
`matrix-folding.md` §8.4.

**Tier.** Every entry a level declares is **deferred**: one accumulator
claim each, checked by a parent or by a decider from its file
(`matrix-folding.md` §1, §13). `production` marks an entry a deployed or
fixed-point proof names; `test` one only tests emit.

### 4.1 `pcs.encode` — the encoding matrix (production)

- **Object**: `E[col, x] = X̂_x(ω_col)`, `2^{log_code} × 2^{log_msg}`
  per lane, with `ω_col` a point of the commitment's evaluation domain:
  the standard coset `x^{64} + V` (`StandardCoset`; `cart-format.md` §6,
  `packing-field.md` §4.2).
- **Role**: an opening's code: its content hash is the code a query set
  records (`query::Code::matrix`, `OpeningCode::artifact`), and its rows at
  the queried positions are what the set's `code.at` reads
  (`morps_core::code::OpeningCode`). No level declares it or leaves a
  claim on it.
- **Expression** `[pin]`: `Ntt(log_msg, log_code, StandardCoset)`, one
  row's code. Blocks: message `("coefficient", log_msg)`, codeword
  `("position", log_code)`.
- **Where**: `morps_core::code::{encode_matrix_artifact, encode_matrix_hash}`, at explicit dimensions `(log_msg, log_code)`.
- **Differential**: `the_emitted_encoder_reproduces_the_committed_codeword`
  (`morps-pcs` `zk/tests.rs`) and `encoding_matches_the_committed_codeword`
  (`morps_iop::lookup_encode`) against a real committed codeword; the
  decider's evaluation from the file against the closed-form MLE
  (`morps-decider` tests).

### 4.9 `lincheck.identity` — the lifted identity (test)

- **Object**: `M[i][i] = 1` for `i < 2^{ν_inner}`, zero elsewhere, in a
  `2^{ν_rows} × 2^{ν_cols}` frame — the identity in the low corner,
  which is where the low-corner lift puts it (LSB-first: the extra,
  trailing variables are zero exactly on the low indices).
- **Role**: a test matrix a level may declare like any other; the
  decider evaluates it from its file (`morps-decider/tests/artifact_tape.rs`,
  `linear_map.rs`), and the Python fixtures' standalone lincheck calls
  `level.matrix_mle` on it.
- **Expression** `[pin]`: `RunList` of the one aligned run
  `(0, 2^{ν_inner}, 0)`; no replication.
- **Where**: `morps_pcs::testing::{identity_artifact, identity_hash}`,
  under the `testing` feature.

### 4.10 `keccak.m` — the linear round map (production)

- **Object**: $$m = \pi \circ \rho \circ \theta$$, Keccak's fixed linear
  round part, as a $$2^{12} \times 2^{12}$$ matrix over one block's
  cube. Rows are **out**-cells, columns **in**-cells.
- **Role**: the object every interior χ layer's claim is about: layer
  $$J$$'s terminal is $$\widetilde m(p_J, p_{J+1})$$, so 24 layers make
  24 claims about **one** matrix, which the chain accumulates
  (`matrix-folding.md` §7) into one deferred `level.matrix_mle` claim.
  A level declares it second (`morps_snark::recursion::lower::Matrices`).
- **Expression** `[pin]`, over the blocks `z` (6), `x` (3), `y` (3), low to
  high (cell `z + 64x + 512y`):
  $$ m = \mathrm{Relabel}(\pi,\ \mathrm{Relabel}(\rho,\ \theta)), $$
  $$ \theta = \mathrm{Sum}\big(\mathrm{Kron}(\mathrm{live}_{xy}, I_z),\ \mathrm{Sum}(\mathrm{Kron}(\mathbf{1}_5\mathbf{1}_5^{\top},\ \mathrm{Kron}(C_{-1}, I_z)),\ \mathrm{Kron}(\mathbf{1}_5\mathbf{1}_5^{\top},\ \mathrm{Kron}(C_{+1}, \mathrm{Rot}_z(1))))\big), $$
  with $$\mathrm{live}_{xy}$$ the `RunList` of the five runs $$8y + [0,5) \to 8y + [0,5)$$,
  $$\mathbf{1}_5\mathbf{1}_5^{\top}$$ `Outer([0,5),[0,5))` on `y`, $$C_{-1}$$ the
  `RunList` on `x` reading $$(x + 4) \bmod 5$$, $$C_{+1}$$ reading $$(x+1) \bmod 5$$,
  $$\rho$$ `Rot` on `z` with the 64 lane rotations over $$(x,y)$$ (ghost lanes 0),
  and $$\pi$$ the `RunList` on `(x,y)` sending word $$x + 8y$$ to word
  $$u + 8v$$, $$(u,v) = ((x+3y) \bmod 5, x)$$. `Kron` splits (rows, cols):
  $$(1, 1)$$ for the two lanes' `Kron` with `I_z` and `Rot_z(1)`, $$(2, 2)$$
  for the `y` factor. **11-regular both ways**, asserted.
- **Rows**: `m[a][b] = 1` when out-cell `a` reads in-cell `b`. For
  out-cell `(x, y, z)`, with `u = (x+3y) mod 5`, `v = x`, `r = ρ(u, v)`,
  the row reads `(u, v, z−r)` (the `ρ∘π` source lane), `((u+4) mod 5, y',
  z−r)` for every `y' < 5` (θ's left column) and `((u+1) mod 5, y',
  z−r−1)` for every `y' < 5` (θ's right column, rotated), `z` mod 64. Rows
  at invalid cells (`x ≥ 5` or `y ≥ 5`) are zero.
- **Where**: `morps_iop::keccak::cart::{keccak_m_artifact, KECCAK_M_HASH}`,
  over `morps_iop::keccak::map::row_sources`, the definition the file is held to.
- **Orientation**: `map::apply` is $$m \cdot w$$ and
  `weight::pullback` is $$m^{T} \cdot v$$; both are the file's operations
  (`KeccakMap` is the handle a fold takes on the file).
- **Differential**: `morps-iop/tests/keccak_map.rs` compares the file to
  `map::row_sources` entry for entry, both applies against that dense
  matrix and the prover's pullback, and pins the content hash
  (`0b9c3498b5ddfca4d053e8158ed4abf990ec99ada81e473cc73a9f1cbb3a5ff7`).

### 4.12 `pcs.untwisted_duals` — the inverse-Frobenius duals (production)

- **Object**: `M[i][u] = (β_u^∨)^{2^{128−i}}`, dense `128 × 128`
  (`packing-field.md` §2, §4.6). Row 0 is the dual basis itself; the
  exponent is `L`'s inverse Frobenius.
- **Role**: **the `κ` trick.** Frobenius is an automorphism, so
  `κ_i[w] = Σ_u β_u^∨·w_u^{2^i} = (Σ_u (β_u^∨)^{2^{128−i}}·w_u)^{2^i}`:
  applied to a claim's `w` transcript-derived slot weights this map
  yields `t` with `κ_i = Sq^i(t_i)`, so one `core.linear_map` call and
  `Σ_i i` square nodes replace 128 contractions — and a square is free of
  degree and of gates. The opening's rank-1 species applies it once per
  rank-1 claim; it is the only matrix an opening tape names.
- **Expression** `[pin]`: the builtin `UntwistedDuals` (its `width`
  field 128, `cart-format.md` §6.1), blocks `("index", 7)` on both sides;
  no replication.
- **Where**: `morps_artifact::leaf::{untwisted_duals_artifact, untwisted_duals_hash, untwisted_duals_leaf}`;
  `morps-iop/examples/emit_matrices.rs` writes
  `pcs-untwisted-duals.cart`.
- **Differential**: `the_untwisted_map_and_a_frobenius_chain_are_kappa`
  pins `Sq^i(M[i]·w) = twist::kappa_of(w)[i]` on random `w`, and
  `the_rank_one_species_is_the_kappa_sum` (`ligero::mu`) pins the
  assembled species against the same reference, which catches a map
  wired in the wrong orientation.
- **Hash** (`morps_artifact::leaf`, `the_maps_hashes_are_pinned`):
  `c3c97cf9682b3e2423a9740791e28857d4592586c9b71a0220536ebe7cf79282`.

### 4.14 `keccak.x_gather` — the unpack matrix `G` (production)

- **Object**: the unpack `G` of `X = G·D + c` (`hash-layout.md` §8):
  from the committed region's box bits to `X`'s `2^{ν + 12}` cells, one 1
  per dense bit. Rows are `z + 64·(lane slot + 64·instance)` over the
  `2^ν` padded instances — the index every claim on `X` uses — and
  columns `z + 64·box lane` over the region's box.
- **Role**: a level's first declared matrix (`morps_snark::recursion::lower::Lowered::config`):
  the claims on `X` reach the commitment through it, so better than half
  of the padded instance axis is never committed.
- **Expression** `[pin]`: `Repl(z)` over a balanced `Sum` of one
  `Affine::Pair` node per piece (`hash-layout.md` §8.4: the full and
  partial lane rows of each stretch, a period's stretches one piece set
  with the repetition as a field), each pair the piece's lane slots and
  box lanes over one box; rows `("z", 6), ("lane", 6), ("instance", ν)`,
  columns `("z", 6), ("lane", box lanes)`. CART minor 1. The piece counts
  at `S` and `S₂` are `hash-layout.md` §8.4's. A reader lowers the body to its
  maximal runs once for the applies (`cart-format.md` §7), and the
  prover's closed form and the decider's MLE walk the nodes.
- **Where**: `morps_iop::keccak::dense::dense_gather_artifact_in`, named
  `morps_iop::keccak::cart::X_GATHER`. It has no literal hash pin: it is a
  function of the layout and the region, and the deployed transcript
  pins cover it.
- **Differential**: `morps-snark/tests/dense_packing.rs`
  (`the_artifact_is_the_unpack_matrix`, `the_closed_form_is_the_unpack_matrix`):
  `G·D + c` rebuilds `X` from the dense bits, and the walks agree
  with the lowered applies; `cart_slice_path`'s
  `the_gather_agrees_with_the_walk` runs the slice path on it; the
  `fixed_point` binary's v4 differential compares its entries at `S` and
  `S₂` with a lane-at-a-time reference.

### 4.16 `field.frobenius` — the Frobenius-encode matrix `Φ` (production)

- **Object**: `Φ[k][u] = β_u^{2^k} = x^{u·2^k}`, dense `2^7 × 2^7`, row
  `k` a Frobenius power, column `u` a packing slot. Row 0 is the packing
  basis `β`. `x^{2^k} = Σ_u bit_u(x)·Φ[k][u]`: it is what a cell's
  Frobenius power is over the cell's bits.
- **Role**: the bit form of a field-form matrix whose entries read cells
  at Frobenius powers, `V_bits = V · (I_cells ⊗ Φ)`
  (`morps_sumcheck::matrix::FrobeniusExpanded`) — the SC consumer's views of a
  child verifier's `Aux` (§4.17). A claim on `V_bits` splits by a
  seven-round sumcheck over `k` into one on `V` and one on `Φ`; the claim
  on `Φ` is deferred like every fixed matrix's.
- **Expression** `[pin]`: the builtin `Phi(128)`, blocks `("power", 7)` by
  `("slot", 7)`.
- **Where**: `morps_cart::builtin::phi`, the one table, which
  `morps_sumcheck::matrix::frobenius_encode` and the opening's rank-1 fast
  paths read; `morps_snark::recursion::cart::{frobenius_artifact, frobenius_hash}`.
- **Hash**: `143b5ff6a1881b94ea9a09336bdf6316a12e8fc18edf01992f14376a58f913b5`
  (`the_frobenius_file_is_phi_and_its_hash_is_pinned`).

### 4.17 `sc.views`, `sc.rest` and the bit forms — a child verifier's matrices (production)

- **Object**: written by the pass over a child verifier's compiled tape
  (`morps_snark::wiring::padded::views`).
  - `sc.views` is `V`: the `Aux` block of the four views `A`, `B`, `C`,
    `T`, stacked (view in the two high row bits), in **field form** over
    columns `(power, cell)` — an entry `coef·x_c^{2^k}` at column
    `k + 128·c`.
  - `sc.rest` is `R`: the same views over every block but `Aux` —
    columns the transcript's tiles and the field block, `(power, elem)`
    — in field form likewise.
  - `sc.views.bits` and `sc.rest.bits` are the bit forms `V·(I⊗Φ)` and
    `R·(I⊗Φ)`: `Frob` nodes (`cart-format.md` §5.5) over the field forms'
    `Csr` nodes, with `Φ` the builtin.
- **Role**: what the SC consumer claims on. A parent commits the child's
  `Aux` as bits and reads it through `V·(I⊗Φ)`, one more claim row of
  its lincheck; `R·(I⊗Φ)` reads the transcript's tiles and the field
  block. A level with an SC consumer declares `sc.views.bits`, the
  child's `level.system` (§4.19) and `sc.rest.bits`, in that order
  (`morps_snark::recursion::lower::Lowered::config`, `cart::sc_digests`).
- **Expression** `[pin]`: one file, `morps_snark::recursion::cart::sc_matrices_artifact`,
  of four matrices: `sc.views` and `sc.rest` as `Csr`, and the two bit forms
  as `Frob` over those same nodes, on a slot block where the field form has
  its powers. The child's `level.system` is a file of its own (§4.19).
- **Differential**: the decider's evaluation from the file against
  `Views`; `V`'s bit form against `z`'s `Aux` shares; the split
  `Σ_k Ṽ(r,(k,c))·Φ̃(k,s)` closes on the two files
  (`morps-snark/tests/aux_witness.rs`).

### 4.18 `region.fixed.*` — the fixed-bytes vectors (production)

- **Object**: `region::fixed`'s deferred constants, one one-column
  matrix per vector, in `region::fixed::vectors`' order: for a layout
  that carries its transcript's schedule, `region.fixed.framing` and
  `region.fixed.label`. No vector covers a pad hash slot
  (`hash-layout.md` §6). Rows are `X`'s index `cell + 2^12·instance`
  (blocks `cell`, 12 bits, and `instance`, `ν` bits); the column space
  is one column.
- **Role**: a `keccak.fixed_contract` call's matrix reference is the
  content hash of one of these (`FixedVector::digest`). The framing
  vector is read by two calls a level: the framing claim's, and the
  witness layer's `c̃`, whose transcript part is the framing vector's
  extension at the X claim's point with the framing claim's param
  (`hash-layout.md` §8.2, `DenseLayout::framing_point`); the decider
  resolves it through its store and contracts the file's column. No
  level declares them in its declared table (`selector-level.md` §5).
- **Expression** `[pin]`: blocks `("cell", 12), ("instance", ν)` by
  `("value", 0)`; a tensor shape `Kron(Outer(instances, {0}), Outer(block,
  {0}))` (`lo` on `cell`, `hi` on `instance` and the column, split_rows = 1,
  split_cols = 0); a `Rows` shape the right-nested `Sum` over its distinct
  non-empty cell patterns, sorted by their ranges, of such products with the
  instances carrying that pattern; a vector with no one the empty `Csr`.
- **Where**: `morps_iop::keccak::cart::fixed_vectors_artifact`,
  `morps_iop::keccak::region::fixed::{vectors, FixedVector}`.
- **Differential**: `region::fixed`'s tests
  `the_deferred_vectors_are_the_keccak_f_zero_constants`,
  `a_deferred_vector_is_its_cart_matrix` and
  `the_decider_checks_the_contractions`.

### 4.19 `level.system` — a padded level's `[U;A;B]` (production)

- **Object**: `morps_snark::system::Stack`, the compile step's output for
  a level's source tape ([`zk-pads.md`](zk-pads.md) §4.4): the blocks
  `U` (coefficients over `p`), `A` and `B` (operands over `u`) stacked
  under a two-bit selector, block `k`'s gate `j` at row `k·2^{n_g} + j`
  (the fourth block empty), `2^{n_g + 2} × 2^{n_y}`, field constants.
  At the fixed points `n_g = 12`, `n_y = 14`, with 14,319 nonzeros at
  `S` and 18,017 at `S₂` (measured in PR D).
- **Role**: the level's own system protocol's phase-two terminal is a
  `level.matrix_mle` claim on it; a parent's SC consumer takes the
  child's `level.system` as its middle matrix
  (`morps_snark::recursion::consumer::ScMatrices::middle`), declared between
  `sc.views.bits` and `sc.rest.bits` (`morps_snark::recursion::cart::sc_digests`),
  and the child's owed claim on it joins that matrix's fold; the consumer
  leaves no claim of its own on it.
- **Expression** `[pin]`: one file, `morps_snark::system::system_artifact`, a
  `Csr` body over rows `("gate", n_g), ("block", 2)`, columns `("u", n_y)` —
  and its content hash `system_hash`, which the `level.matrix_mle` call
  names. A padded level's files carry it (`honest::ChildFiles::system`).
- **Differential**: the decider decides every claim on it from the file
  at both fixed points (`morps-snark/tests/fixed_point.rs`,
  `the_decider_decides_the_chain`, `s2_decider_decides_the_chain`); the system
  protocol's terminal reads it through `MatrixMleLeaf` over the `Stack`.

### 4.20 `selector.*` — the selector's fixed structure (test)

- **Object**: the 0/1 matrices whose extensions the selector pipeline's
  verifier evaluates in closed form (`morps_iop::keccak::region`): each tile
  piece's in-block and instance halves `M[idx(x)][x]` (`Accessor::eval`),
  a lifted tile's pair `M[local(x)][high(x)]` (`Path.Children`,
  `Accessor::eval_pair`), and the block successor, one pair per class
  (`region::shift::successor_eval`).
- **Expression** `[pin]`: a half is one `Affine::Map` whose fields are the
  accessor's, in its order; a lifted pair is one `Affine::Pair` (rows the
  lifted local side, columns the instance half); the successor is a
  balanced `Sum` of one `Affine::Pair` per class (rows the source, columns
  the target), in `successor_pairs`' order. One row block and one column
  block; no replication.
- **Role**: none in a level. No artifact's matrix table names them and the
  verifier evaluates the closed forms; the files exist to show the node is
  the same matrix at the same cost (the closed form *is* the node's
  operation 4, `morps_cart::affine`).
- **Where**: `morps-snark/tests/selector_cart.rs`, at `S` and `S₂`.

## 5. Differential-test obligations

Every entry is pinned to code that computes the same object — against
the *real* object where one exists, never a re-derivation:

| entry | pinned against |
| --- | --- |
| `pcs.encode` | a real committed codeword, every row |
| `lincheck.identity` | the decider's evaluation from the file; the slice path |
| `keccak.m` | both directions against the code, on random cubes: `apply` is the gather and `witness::m_state` on bit vectors, `apply_transpose` is `weight::pullback`'s independent scatter; the content hash |
| `pcs.untwisted_duals` | `Sq^i(M[i]·w)` against `twist::kappa_of(w)[i]`; the assembled species; the hash |
| `keccak.x_gather` | `G·D + c` rebuilds `X` from the dense bits; the slice path |
| `field.frobenius` | row `k` on a cell's bits is its `2^k`-th power, through the file's own reader; `FrobeniusExpanded` against the written-out `V·(I⊗Φ)`; the hash |
| `sc.views`, `sc.rest`, `sc.*.bits` | the decider's evaluation from the file against `Views`; `V`'s bit form against `z`'s `Aux` shares; the split closes on the two files |
| `level.system` | the decider's evaluation from the file at both fixed points |
| `region.fixed.*` | each matrix's content hash is its `FixedVector::digest` and its MLE is the column's; the decider answers each contraction from the file and refuses a moved value |
| `selector.*` | the file's entries are the accessor's cells; its MLE (`mle_at`, the generic `mle_in`, the decider's `matrix_mle`) is the closed form at random and structured points; over `Traced`, its parent gates are the closed form's, matrix by matrix |

The pattern that makes these worth having: tie the matrix to the
prover's actual output, so a change to the thing it describes that the
emitter did not follow fails here rather than in a recursion.

## 6. Open pins

None. (The interleaving seam closed with v5: `pcs.encode` declares the
grid's own block order, §4.1.)

## 7. Retired entries

These names and numbers are out of circulation; nothing emits them, and
their numbers are not reused.

| entry | name | replaced by |
| --- | --- | --- |
| §4.2 | `pcs.lane_gather` | nothing: the zero-drop shapes left with the one dense, full-width search |
| §4.3 | `merkle.parent_left`, `merkle.parent_right` | the `Path.Preimages` tiles |
| §4.4 | `merkle.child` | the `Path.Children` tile |
| §4.5, §4.5.1 | `merkle.sel_tile`; the L0 path file | the `PCS.Sel` tile; no path file |
| §4.6 | `keccak.recompose` | nothing |
| §4.7 | `selector.steer`, `selector.cap` | `Sel` is a tile of the hash table |
| §4.8 | `gkr.tile` | nothing: the query check claims the position bits at its own point |
| §4.11 | `pcs.twisted_duals` | the orbit-form ring switch |
| §4.13 | `pcs.pad_twists` | the masks restated |
| §4.15 | `keccak.shift` | the successor in closed form |
| §4.14 (per-state members) | `gather_artifact`, `gather_artifact_in` | dense packing's `G` replaced them |
