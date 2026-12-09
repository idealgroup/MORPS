# The encoding-matrix MLE over the additive NTT

**Status:** design rationale and derivation note for the structured
products with the Reed–Solomon encoding matrix of the LCH additive NTT
on the coset domain: the code's rows the query check evaluates at the
queried positions (§5), and the closed forms the CART `Ntt` builtin
evaluates the matrix by. Code wins until this doc is fixed.

**Where this sits.** The code is the commitment's
([`pcs-interface.md`](pcs-interface.md) §4.3); the query check that
consumes these products is `morps_iop::lookup_encode::query`
([`selector-level.md`](selector-level.md) §2, the `Query` consumer); the
Encode matrix as a CART entry is
[`matrix-catalog.md`](matrix-catalog.md) §4.1, and why no level
accumulates it [`matrix-folding.md`](matrix-folding.md) §8.3.

**Code.** `morps_ntt::basis` (the tables, the rows and the closed forms,
through `morps_cart::AdditiveNtt`), `morps_core::code::OpeningCode` (the
opening's code), `lookup_encode::query`; the transform the commitment
runs is `morps_ntt::AdditiveNttF128`, over the same tables.

## Setup, and the one structural fact

The encoding matrix is `E ∈ F^{N×M}`, `N = 2^{n_e}` codeword positions,
`M = 2^{n_r}` message indices, with

```
E[j, k] = X̂_k(ω_j)
```

where `ω_j = u₀ + Σ_b j_b·β_b` enumerates the **coset** domain
`u₀ + V` the commitment encodes on (D2 of
[`zk-lincheck.md`](zk-lincheck.md) §5) and `X̂_k` is the LCH novel-basis
polynomial. Two facts:

1. **The novel basis is multiplicative over index bits:**
   `X̂_k = Π_{i : k_i = 1} Ŵ̂_i`, the normalized subspace vanishing
   polynomials.
2. **`Ŵ̂_i` is F₂-linear and kills `β_0 … β_{i−1}`**, so on the domain

   ```
   Ŵ̂_i(ω_j) = Ŵ̂_i(u₀) + Σ_{b ≥ i} j_b·w_{i,b},     w_{i,b} = Ŵ̂_i(β_b),   w_{i,i} = 1.
   ```

   The `w_{i,b}` are the transform's own twiddle values,
   `basis::Tables::row(i)`, and the coset constant `Ŵ̂_i(u₀)` is
   `basis::Tables::offset(i)`, zero on the principal subspace. Every
   function below carries the offset; without it the result is the
   subspace matrix, not the one the commitment encodes with.

So each entry is a product over message-index bits of values that are
*affine* in the codeword-index bits. Unlike the multiplicative DFT,
`E[j,k] = ω^{jk}`, the matrix is **not symmetric**, which is why left
and right multiplication are different algorithms. In characteristic 2,
`1 − p = 1 + p` throughout.

## 1. Right multiplication `E·eq(p)`: `O(N)`

For `p ∈ F^{n_r}` (the message variables), `eq(p)` is the coefficient
vector of the tensor polynomial, so

```
(E·eq(p))[j] = Σ_k eq(p)[k]·Π_{i : k_i = 1} Ŵ̂_i(ω_j)
             = Π_{i < n_r} ( (1 + p_i) + p_i·Ŵ̂_i(ω_j) ),
```

a per-output product. Factor `i` depends only on the bits `j_{≥i}`, and
the value table of `Ŵ̂_i(ω_j)` over its `2^{n_e−i}` relevant indices is
built by XOR-doubling from the coset constant,
`v[x + 2^t] = v[x] + w_{i,i+t}`; the partial-product table doubles in size
per level, `≈ 2N` multiplications in all. This is `Encode(·, c)`, the
encoding of an eq vector without running an NTT. At a Boolean `j` it is the code's row
there evaluated at `p`, the product §5 sums over the queries.

## 2. Boolean rows `E[j*, ·]`: a pure tensor

For a Boolean codeword index `j*` (a queried position),

```
E[j*, k] = Π_{i : k_i = 1} c_i,      c_i = Ŵ̂_i(ω_{j*})
```

(`basis::Tables::w_hat`, a span of `row(i)` plus the offset):
the row is the tensor `⊗_{i<n_r} (1, c_i)`. A batch of looked-up rows
`t = Σ_q w_q·E(idx_q, ·)` is a sum of `q` tensors, `O(q·n_r)` to describe
(`basis::Matrix::row_factors`) and `O(q·2^{n_r})` to materialize
(`accumulate_row_tensor_in`). The prover never encodes anything. Each
`c_i` is affine in the bits of `j*` (fact 2), so a row is a product of
factors affine in its position's bits: §5 needs no lookup into the
codeword.

## 3. Left multiplication `eq(α)ᵀ·E`

The DFT's left multiplication is its right multiplication with roles
swapped, by symmetry. Here the symmetry is gone:

```
u[k] = Σ_j eq(α)[j]·Π_{i ∈ k} Ŵ̂_i(ω_j),      k < 2^{n_r}.
```

Read `eq(α)` as a product measure: bit `j_b` "independent" with weight
`α_b` (formally; all algebra, no probability). Then `u[k]` is the
`k`-subset moment `E[Π_{i∈k} L_i]` of the affine forms
`L_i = Ŵ̂_i(u₀) + Σ_{b≥i} X_b·w_{i,b}`. Maintain the vector
`G ∈ F^{2^{n_r}}` of all subset moments of the partial sums. Start from
the offsets, one triangular factor applied unconditionally,

```
G ← ( ⊗_{i<n_r} [[1, 0], [Ŵ̂_i(u₀), 1]] )·e_∅ ,
```

then absorb the codeword bits one at a time (`X_b ← 0` with weight
`1 + α_b`, `X_b ← 1` with `α_b`, adding `w_{i,b}` to each open `L_i`,
`i ≤ b`):

```
G ← (1 + α_b)·G  +  α_b·( ⊗_{i ≤ min(b, n_r−1)} [[1, 0], [w_{i,b}, 1]] )·G .
```

The tensor factor is a sequence of elementary per-dimension passes
(`G[S ∪ {i}] += w_{i,b}·G[S]`), which commute and compose by adding
their `w` vectors (`[[1,0],[a,1]]·[[1,0],[b,1]] = [[1,0],[a+b,1]]`, which
is why the offset factor can go first); the `α`-mixture is one more scan.
Per bit `O(2^{n_r}·min(b+1, n_r))`, in total

```
O( 2^{n_r}·n_r·n_e )      (≈ 2^{n_r}·(n_r²/2 + (n_e − n_r)·n_r)),
```

linear in the output `2^{n_r}` up to the `n_r·n_e` factor
(`basis::Matrix::left_mult`). The verifier's

```
Ê(α, β) = Σ_k eq(β)[k]·u[k]
```

is one final contraction (`basis::Matrix::mle_eval`).

### 3b. The same algorithm from the twisted tensor factorization

The additive NTT factors as a twisted Cooley–Tukey (split at bit `m`, no
permutation):

```
F = (I ⊗ F_{V_m}) · (⊕_z U_z) · (F_{V/V_m} ⊗ I),
U_z = ⊗_{i<m} [[1, Ŵ̂_i(z)], [0, 1]]
```

where `F_{V/V_m}` is the quotient-space transform (basis
`γ_j = Ŵ_m(β_{m+j})`, self-similar only for Cantor bases) and `z ↦ U_z`
is a group homomorphism into the abelian unipotent tensor group
(`U_{z+z'} = U_z·U_{z'}`, by F₂-linearity of the `Ŵ̂_i`), the additive
analogue of the DFT's character map into the diagonal torus.

Transpose, split at the truncation boundary `m = n_r`, feed a rank-1
`eq(α) = v_high ⊗ v_low`, and three collapses happen: the inner factor
gives one shared square problem `w = F_{n_r}ᵀ·v_low`; the `k_high = 0`
output truncation kills the quotient transform (`X̂'_0 = 1`, a plain
coset sum); and the homomorphism with the product measure turns the coset
sum into a product of local operators:

```
Eᵀ·eq(α) = Π_{b ≥ n_r} ( (1 + α_b)·I + α_b·U_{β_b}ᵀ ) · ( F_{n_r}ᵀ·eq(α_low) ),
```

which is §3's recursion derived structurally. Its base case, the dense
transposed network below the boundary, costs `(n_r/2)·2^{n_r}`
multiplications, cheaper than bit-by-bit there, for a total of
`≈ 2^{n_r}·(n_r/2)·(n_e − n_r + 2)`. The code runs §3's bit-by-bit form
over every codeword bit; the transposed network is not written (open,
below). Sub-`n_r` per coset factor looks unreachable: the factors live in
the abelian nilpotent algebra and composing them symbolically is a subset
convolution, and the moments `u[k]` have no per-`k` closed form (the
forms are correlated).

## 4. The decoder is the wrong operator

- In the multiplicative world `F⁻¹ = (1/N)·F̄`: inverse, transpose and
  forward are one matrix up to conjugation, which is what lets "decode"
  and "transpose" be conflated. The additive NTT has **no such
  symmetry**: `F⁻¹` (`AdditiveNtt::inverse_transform`, the interpolation
  map) and `Fᵀ` are different matrices, and `Eᵀ·v` is a *truncated
  transposed NTT*, `[I_M 0]·Fᵀ·v`, not `truncate(F⁻¹ v)`. Using the
  decoder here would be incorrect.
- `Eᵀ·w` for an unstructured `w` is `basis::Matrix::transpose_mult`: factor
  `m` depends only on `j_{≥m}`, so the codeword bits are summed out from
  the low end as the message bits come in,
  `s_{m+1}[k_{≤m}, j_{>m}] = Σ_{j_m} s_m[k_{<m}, j_{≥m}]·Ŵ̂_m(ω_j)^{k_m}`,
  `O(n_r·2^{n_e})`.
- For the query check nothing runs at prover scale: Boolean rows are
  `O(q·n_r)` factors by §2, and §5 evaluates them from the positions'
  bits. The decoder has no role there.

## 5. The query check

A child opening's query half checks, for every query `q` at position
`p_q`, that the column folded by the row weights equals `Enc(ū)[p_q]`,
and that the query's top path digest is the cap entry `p_q`'s high bits
select (`lookup_encode::query`). The Merkle paths are the steering's
(`lookup_encode::steering`). The check covers every query at once, in
squeeze order, repeats included, over these tables, all LSB-first:

| table | what it is |
| --- | --- |
| `α` | the child's opening's row challenges, `ν` of them, over the column's rows: the fold's weights. Not a table: the caller holds them, as committed cells ([`recursion.md`](recursion.md) §3.2) |
| `ū` | the row, zero past `K`, `2^{n_r}` entries |
| `p` | the query positions, padding at position 0 |
| `Cols` | the queried columns at `x + 2^ν·q`, zero past the rows and on the padding |
| `Cap` | the cap, packed, at `e + E·j` |
| `Top` | each query's top path digest, packed, at `e + E·q`, zero on the padding |

with `E` the elements a digest (two, for a 256-bit digest). The check
sends and claims nothing about `α`. The verifier squeezes the query point
`α_q` and the digest point `τ_e`; the prover sends `T = T̃op(τ_e, α_q)`
and each child's column-fold sum `σ_c`; the verifier squeezes `λ`.
With `w_q = eq(α_q, q)` over the live queries, the outer phase runs `n_r`
rounds over the message index from `σ + λ·T`,

$$ \sum_x \bar u(x)\,t(x) + \lambda\, V(x_{lo})\, L(x), \qquad t = \sum_q w_q\, E(p_q, \cdot), $$

the cap `V = C̃ap(τ_e, ·)` read at the low `cap_depth` bits of `x` and `L`
the queries' cap indices (`cap_depth ≤ n_r`, `L` zero past them), and
lands at `r` on `(t̃(r), ũ(r))` and `(C̃ap(τ_e, r'), L̃(r))`, `r'` the
first `cap_depth` coordinates, with terminal `t̃·ũ + λ·C̃ap·L̃`. By §1, `t̃(r)` is a sum over the queries of a
product of `n_r` factors affine in the position bits, and `L̃(r)` one of
`cap_depth` factors affine in the cap bits. After `μ`, one sumcheck over
the query axis, eq-stripped at `α_q`, proves `t̃ + μ·L̃`:

$$ \sum_q eq(\alpha_q, q)\Big( \prod_{i < n_r} F_i(q) + \mu P \prod_{b < cap\_depth} G_b(q) \Big), $$
$$ F_i(q) = 1 + r_i\big(1 + \hat W_i(\omega_{p_q})\big), \qquad G_b(q) = 1 + r_b + bit_{path\_levels + b}(p_q), \qquad P = \prod_{i \ge cap\_depth} (1 + r_i), $$

the padded queries, all at position 0, added to the claim as a constant
of `r` (`tail_mass`). A round's polynomial has degree `n_r` once
stripped, sent as `AxisTail` messages. At the landing `ρ` every factor
is affine in the position bits' evaluations `s_b(ρ)`, so the prover
sends those and the two products' partial products, each bound by a
relation of degree two; then, after `β` over a position's bits,
`Σ_b eq(β, b)·s_b(ρ)`, bound by a relation, is the claim on `PCS.Sel` at
`β ‖ ρ`; the last partial-product relation is the sumcheck's terminal.
The column fold (`lookup_encode::cols`) reduces each `σ_c` to a claim on
`Cols` at `(r_x, α_q)`, where `α` enters, each coordinate times one round
message. Every outgoing value is a claim on a table (`QueryClaims`):
`ũ(r)`, the cap at `(τ_e, r')`, `T` at `(τ_e, α_q)`, the position bits at
`β ‖ ρ` and `Cols` at `(r_x, α_q)`; every relation is of degree at most
two in the messages. `E` enters only through its public tables `row(i)`
and `offset(i)`: no claim on the matrix leaves the check. Over `K`
children the tables sit side by side ([`recursion.md`](recursion.md)
§10.4).

**The column fold.** Batched over the queries at `α_q`, the fold's sum is

$$ \sigma = \sum_x eq(\alpha, x)\, C(x), \qquad C(x) = \widetilde{Cols}(x, \alpha_q) = \sum_q eq(\alpha_q, q)\, Cols(x, q). $$

In a recursive verifier `α` is child data, so `lookup_encode::cols`
proves it with a sumcheck over `x`, `ν` eq-stripped rounds: round `i`
binds bit `i` of `x`, its polynomial is `eq(α_i, X)·q_i(X)` with `q_i`
linear (`morps_core::round::eq_round` at `τ = α_i`), the prover sends
`q_i(1) − q_i(0)`, and the verifier recovers `q_i(0)` from
`σ_i = q_i(0) + α_i·(q_i(1) − q_i(0))` and moves to `σ_{i+1} = q_i(r_i)`.
It ends on `C̃(r)`, the claim on `Cols` at `(r, α_q)`. No relation is
emitted: the outgoing value is `σ + Σ_i (α_i + r_i)·(q_i(1) − q_i(0))`,
each term `α_i` times one message, within the zk-IOP degree bounds
whether `α` arrives as messages or as committed cells. Coordinate `i` of
`α` names bit `i` of `x`; the child's challenges come in binding order
(`morps_core::mle::eq_table_bound_order`), so `α` is that list reversed.

## Where each piece is used

| piece | function | used by |
|---|---|---|
| §1 `E·eq(p)` | no function: the identity §5's factors come from | `lookup_encode::query`'s `F_i` |
| §2 rows | `basis::Matrix::row_factors`, `accumulate_row_tensor_in` (`lookup_encode::query`); one row against a message, `basis::Matrix::code_at` (`code.at`) | the query check's outer phase (`t = Σ_q w_q·E(p_q, ·)`) and query axis (§5); `code.at` in the native verifier and the decider |
| §3 `eq(α)ᵀ·E` | `basis::Matrix::left_mult` | the CART `Ntt` builtin's factored apply |
| the MLE `Ê(α, β)` | `basis::Matrix::mle_eval` | the CART `Ntt` builtin's `mle`, a decider evaluating a `pcs.encode` file |
| §4 `Eᵀ·w` | `basis::Matrix::transpose_mult` | the CART `Ntt` builtin's transpose |
| `E·w` | the forward transform | the commitment |

`OpeningCode` (`morps_core::code`) is the Encode matrix as an opening's
code: `2^{n_e} × 2^{n_r}` on the commitment's evaluation domain
(`AdditiveNtt::standard_coset(n_e)`), the matrix
`code::encode_matrix_hash` names, which a query set records as its code,
never dense; its rows at the queried positions are `code.at`. Differential
tests: `morps_ntt::basis`'s `the_transform_matches_the_entry_formula`
(the product formula against the encoder), `code_at_is_the_codeword_at_its_positions`,
`transpose_is_the_adjoint`, `the_closed_forms_match_the_entry_formula`;
`morps_core::code`'s `encode_fold_declares_its_file`; the query check's
own in `lookup_encode::query` (`an_honest_check_verifies_and_every_claim_is_true`,
`two_children_are_checked_at_once`, `every_lie_is_refused`).

**Open:** §3b's base case, the dense transposed network below the
truncation boundary, which would take `basis::Matrix::left_mult` from
`≈ 2^{n_r}·n_r·n_e` to `≈ 2^{n_r}·(n_r/2)·(n_e − n_r + 2)`.
