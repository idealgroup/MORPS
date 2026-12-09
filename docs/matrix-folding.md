# Accumulating matrix-MLE claims across recursion

**Status:** normative spec: how a level defers its matrix evaluations and
accumulates them through the recursion instead of evaluating them. The
code follows it (`morps_sumcheck::fold`, `morps_sumcheck::linrows`,
`morps_sumcheck::accumulate`, the driver at `morps-snark`'s root). Last checked against code
2026-10-03. Section numbers are kept stable for the code that cites them.

Which matrices a level declares, and which sumcheck hosts each, is
`global-circuit.md` §4; the statement's folds on one schedule and the
accumulator's shape are `recursion.md` §5–§6; the matrices themselves are
`matrix-catalog.md`, in the file format `cart-format.md`.

## 1. The accumulator relation

A **claim** on a fixed matrix `M` asserts, at a point `(rows, cols)`,

$$ \widetilde{M}(\text{rows}, \text{cols}) = \text{value}, \qquad
\widetilde M(x, y) = \textstyle\sum_{r,c} \mathrm{eq}(x, r)\, M(r, c)\, \mathrm{eq}(y, c), $$

`M` named by its CART content hash (`morps_core::claim::MatClaim`,
`MatPoint`). A level's **accumulator** (`morps_core::claim::Accumulator`)
holds one claim per declared matrix — every matrix a level declares is
deferred — plus its owed contraction claims (`recursion.md` §4, §6).

**[pin] Values are leaf outputs, never sent.** Every claim a level
*emits* is at that level's own challenges, so its value is a
deterministic public quantity of the level: the verifier takes it as the
output of one leaf per matrix (`level.matrix_mle`,
`morps_sumcheck::accumulate::MatrixMleLeaf`), answered natively, by a decider from
the matrix's file, or — in the parent, where the emitting transcript is
witness — by the parent's committed cells. Nothing is sent or absorbed
for it (`transcript.md` §3).

**The defining invariant is closure under recursion**: the children's
accumulators and the current level's own claims → one accumulator of the
same shape. Nobody along the chain evaluates a matrix; the **decider**
evaluates each accumulated claim once, generically (§8.2), and every
intermediate prover pays only matrix–vector applies (§6).

**[pin] Same matrix only.** A fold merges claims naming the same matrix
(the same content hash, at the same placement). A per-instance
combination — a batched weight `Σ λ^i A_i` — is not a foldable object:
what folds is the fixed structural layer, and transcript scalars ride
beside it.

## 2. Where claims live

A claim arrives in one of two forms, and the form decides its cost:

- **Committed.** An incoming claim from a child — its point and value
  are cells of the child's proof, so of this level's witness: committed
  `Slot::Z` cells of the level's `z` region, or, for a child the SC
  consumer verifies, cells of the statement's committed block
  (`recursion.md` §3.2). Its verification equations are linear in the
  committed cells with public, transcript-derived coefficients, and are
  enforced at this level: the fold's telescoped row joins the opening's
  λ-batch as a **field-cell** constraint (`pcs-interface.md` §2), outside
  the cell/slot cut.
- **Clear.** A claim the level makes itself — public points, a value the
  verifier computes or takes from a leaf — has no committed unknowns: no
  rows; the verifier checks it natively, and that check is what the next
  level arithmetizes.

**Where a matrix's claims are accumulated** is fixed by its role:
`StatementHost` (`morps_snark`) lists the **hosted** matrices
(`hosted`: each has one claim row, at its host sumcheck's landing
point) and the **folded** ones (`folded`, each at its own cubes `dims`:
accumulated entirely by the statement, no claim row). Each
matrix's placement is `morps_core::claim::Placed`: `Level` (lifted into
the level's master dims at the low corner) or `Own(rows, cols)`. §13 is
the rule that decides which.

## 3. The fold engine

The one mechanism, `morps_sumcheck::fold`: parallel zerocheck-style
sumchecks that consume claims and unify them at this level's challenge
point — shared round challenges, separate univariate streams, one
terminal per matrix.

A claim `value = Σ eq(rows, r)·M(r, c)·eq(cols, c)` folds over the row
block, then the column block. Its eq factor is stripped from every round,
so each round sends **one scalar per claim**, and with `β_i` the claim's
point coordinate the round binds, the recovery chain is

```text
σ_{i+1} = σ_i + (α_i + β_i)·f_i        (char 2),   σ_0 = value,
```

ending in `σ = M̃(ρ_rows, ρ_cols)`, the **terminal**. Every claim about
`M` exits at the same point and must land on the same scalar: the
terminal is the outgoing claim, a leaf output (§1). The binding order and
the prover's tables are [`sumcheck-kernels.md`](sumcheck-kernels.md) §1
and §6.

1. **Separate univariates are forced.** One batched univariate breaks
   per-claim sum recovery: each claim needs its own `β_i f_i(1)`, and the
   zeroizers differ.
2. **Factored eq keeps each point coordinate to one linear appearance per
   round.** No terminal forms an eq product.
3. **One check per claim.** The recovery chain is affine, so it
   telescopes into a single check per committed claim,

   ```text
   e + t + Σ_i (α_i + β_i)·f_i  =  0,
   ```

   `f` the stream's scalars (each sent padded), `β` the claim's point
   (committed cells), `e` its committed value and `t` the terminal: the
   relation `σ_ν + t = 0` that `fold::check` emits.

**[pin] Secret zeroizers cost gates.** `β_i` is a committed cell and
`f_i` a padded message, so the round's term `β_i·f_i` is a product of
two hidden values, of hidden degree 2: one gate of the level's compiled
system a round ([`zk-pads.md`](zk-pads.md) §4.3, §14 U17). Nothing is
committed for it. A product of two committed `z` cells never arises.

**[pin] Clear claims batch; committed claims never do**.
Claims at public points share one sum-rule stream with an explicit
folded weight — the batch weights the eq tensor at squeezed coordinates
 — so a clear batch sends one pair a round however many
claims it holds. A committed claim is not batched that way: batching
pre-multiplies its secret point into a prover message, which removes the
only place the point is bound (its cross cell). Committed streams whose
claims share a point go as one stream at that point, which the verifier's
step still multiplies in (§13.14, [`recursion.md`](recursion.md) §5).

**One clear tensor claim is its own stream**
(`fold::PublicStream::Stripped`). A batch pays two scalars a round because
its folded weight is not a tensor. A fold whose clear part is exactly one
tensor claim has the weight `eq(rows)·eq(cols)`, so it sends that claim
eq-stripped like a committed one: one scalar a round, its chain
`σ + (α + β)·f` landing on its matrix's terminal, and no batching weight.
Its point is public, so the step multiplies a message by a constant and
names no product cell. The variant is part of the fold statement
(`FoldStatement::clear`), and `fold_scalars_per_round` reads it.

**Riders.** A committed claim can ride another sumcheck's rounds instead
of a fold of its own (`fold::Rider`): each round it sends one scalar
after the host's message and before the host's challenge, and binds the
host's variable with the host's challenge. A claim rides in two stages —
its row variables in the sumcheck that walks the matrix's rows (table
`M·eq(β_col)`), then its column variables in the lincheck (table
`Mᵀ·eq(r)`) (§13). A rider's step moves its running value by exactly
what the binding moves the table's value, so a false claim's offset is
carried unchanged to the terminal, where the verifier (the decider, for a
deferred claim) refuses it.

**One schedule.** Several folds of one level share one round schedule
(`fold::Schedule`, `recursion.md` §5): each keeps its claims, streams and
terminals, and only the challenge each round is shared.

**The pads' obligations** ([`zk-pads.md`](zk-pads.md) §6): every pad
and every incoming point and value committed before the first challenge
(F1, F2).

## 4. The level lincheck

`morps_sumcheck::linrows`: one batched degree-2 sumcheck over the witness
cube that merges every linear claim of the level before the PCS, so the
opening receives a single evaluation claim plus one sparse residue row.

Its rows are **claim rows** (`RowClaim`),
`scale·⟨eq(row)ᵀ·M_j, w⟩ = v`, each the output of a sumcheck that ran
earlier on the same transcript (a host's landing claim, §13); their
values arrive in the verifier's domain and are never read in the clear.
The lincheck has no rows of its own. The rows are batched by the eq
tensor at squeezed coordinates, squeezed after every row is
fixed (F6). A scaled row enters the batch at `λ_i·scale`; it is never
divided.

**The terminal factors** as `W̃(r)·w̃(r)`:

- the **weight side** leaves one claim per claim row at `(row, r)`: the
  fixed matrix at two public points, a `level.matrix_mle` leaf output —
  the matrix's outgoing claim when the row is its only one, or one more
  claim its column-stage riders land on (§13);
- the **witness side** `w̃(r)` is sent padded, one `Scalar`, and becomes
  the opening's evaluation claim: its value as sent, its pad at
  coefficient 1 in the opening's batch ([`zk-pads.md`](zk-pads.md) §5.6).

**[pin] No bilinear trap.** Every product in the terminal pairs a public
quantity (a leaf output, a challenge) with a committed cell. No product
is committed anywhere: a slot is a pad or a `z` cell (`sym::Slot`), and
a product of two hidden values — §3's `β_i·f_i` in the streams, riders
and column folds — is a gate of the compiled system
([`zk-pads.md`](zk-pads.md) §4.2). The compile refuses any check of
hidden degree above 2 (`audit::hidden_degree_bounds`: messages ≤ 2,
`z` cells ≤ 1, their products ≤ 2).

**Backends.** The stream runs on a dense or a streamed backend with the
same wire: [`sumcheck-kernels.md`](sumcheck-kernels.md) §2, §5.

## 5. The level's order

The ordering rules, normative:

- **F1** every pad committed (the cap) before the first challenge.
- **F2** every incoming point and value committed before any challenge
  that touches it.
- **F3** a round's challenge after *all* parallel univariates of the
  round — every fold's, rider's and host's.
- **F4** the opening's batching challenge after every constraint value
  is fixed; then the opening's own rounds and queries.
- **F5** [pin] **One bit-to-variable naming, LSB-first, everywhere**
  (§8.4).
- **F6** the lincheck's batching challenge after every host terminal and
  every padded scalar carrying a challenge-dependent value, before the
  lincheck's first round.

The level's walk in full is `global-circuit.md` §5.

## 6. The prover interface: two applies

Every fold reduces to matrix–vector applies against eq tables. The whole
per-matrix interface is `morps_sumcheck::matrix::FoldMatrixProver`:

```text
fn nu_rows(&self) -> usize;
fn nu_cols(&self) -> usize;
fn apply(&self, w: &[F]) -> Vec<F>;            // M·w
fn apply_transpose(&self, w: &[F]) -> Vec<F>;  // Mᵀ·w
```

plus optional closed forms a matrix may supply for speed (`mle_rows`,
`closed_mle`, the rider-row contractions). No entry access, no
materialization — and these are exactly CART's right and left
multiplications (`cart-format.md` §7), so **the default for every matrix
is the file-generic runtime** (`morps_iop::keccak::cart::CartFold`). Fast
kernels belong to the matrix:

| matrix | apply / applyᵀ |
| --- | --- |
| `Csr`, `RunList` and composite matrices | the file's applies and the factored transpose (`CartFold::transpose_eq`, `cart-format.md` §5.0) |
| `keccak.m` | the file's operations over its expression (`map::KeccakMap` is the handle) |
| `keccak.x_gather` | the file's applies on its `Affine` body lowered to runs, the closed MLE its nodes walked (`morps_cart::AffineMle`, read once a file), the column face arithmetic on the dense layout (`dense::DenseFold`) |
| bit forms `M·(I⊗Φ)` | the field form's applies through `Φ` (`matrix::FrobeniusExpanded`) |
| `sc.views`, `sc.rest` and their bit forms | the entries of their CART files, read into `wiring::padded::Views` (`morps_snark::recursion::cart::views_of`, `setup-phase.md` §3.1) |
| `level.system` | at `S` and `S₂`, the entries of its CART file, read at setup into `system::Stack` (`morps_snark::system::system_of`); at any other level, the compile's `Stack` |

Claims about one matrix at shared points share tables, so extra claims
cost table contractions, not applies.

**Placement — the low-corner lift.** A fold run has one master schedule;
a matrix with smaller dims joins it **lifted**: embedded at the low
corner of the master cube (extra coordinates zero), its claims' points
zero-extended in the trailing coordinates with values unchanged
(`matrix::OffsetLifted` at offset zero); a block at a non-zero aligned
column offset is the same wrapper at that offset. The placement is declared, not inferred: a call's
`level.matrix_mle` param states it (`claim::Placement`,
`verifier-artifact-format.md` §7.1), and the decider evaluates exactly
the declaration, `M̃_lift(ρ) = Π_{extra l}(1 + ρ_l)·M̃(ρ_rest)` at the
low corner.

## 7. The Keccak round map

`keccak.m` — Keccak's linear round part `π ∘ ρ ∘ θ` as a `2^12 × 2^12`
matrix — is the one matrix the level's witness never meets, and the
chain accumulates its claims itself: 23 interior χ layers and the
witness tail each defer their terminal as a claim on `m` at the chain's
own points (the χ bracket and the round-constant offset as two column
terms of one claim, `MatClaim::extra`), and one batched sumcheck over
`m`'s two cubes, 12 + 12 rounds, accumulates them into one evaluation,
the chain's outgoing claim. Inside a level the children's claims on `m`
join that sumcheck as **committed** streams ahead of the chain's 24
clear, batched ones, so the level adds scalars and no rounds. The full
protocol is `keccak-gkr.tex` §7; the matrix is `matrix-catalog.md` §4.10.

## 8. The matrix file

Matrices are specified in a file read by the verifier; the prover may
hold custom per-matrix structure; the verifier depends on matrix
structure nowhere except through the file. The file is CART — no second
format.

### 8.1 What the verifier reads

From the artifact, never entries: each matrix's identity (its CART
content hash in the declared table, `verifier-artifact-format.md` §6.1),
its dims and placement (`level.matrix_mle`'s param), and the bit-order
rule (§8.4). Every count — claims per matrix, `z` cells, products — is
derived by the level from the configuration and the statement's host
(`morps_snark::CompiledShape::claim_dims`, the layout), never stored. **Adding a matrix is a
data change**: no verifier code, no re-audit, and the recursive circuit
regenerates from the declared shapes.

### 8.2 The decider

$$ \widetilde M(x, y) = \mathrm{eq}(x)^\top M\, \mathrm{eq}(y), $$

one call on the file's own expression (`morps_cart::Matrix::mle_at`,
`morps_decider`; the decider's `Mle` shape). Zero per-matrix code: each
kind's cheapest evaluation (`cart-format.md` §5), a bit form through its
`Frob` node (§5.5), a fixed-bytes contraction by the `Contract` shape. The
verifier's whole structural dependence is one fixed interpreter of CART's
expression grammar, audited once.

### 8.3 `Encode`

`pcs.encode` is dense, `2^{n_e + n_r}`. It is the CART **`Ntt` builtin**
(`cart-format.md` §6) — two sizes and a domain determine it — and an
opening's code, named by its content hash. It is not in the
accumulation: no level leaves a claim on it, since a parent's query
check evaluates the code's rows at the queried positions from the
positions' bits ([`additive-encode-mle.md`](additive-encode-mle.md)).
Eq-structured matrices are not in the accumulation either: they are
closed forms the verifier evaluates itself.

### 8.4 Bit order

**[pin] F5: one bit-to-variable naming, LSB-first, everywhere.** A CART
descriptor fixes `M` on integer row and column indices; the MLE needs a
bit-to-variable map, and that is this one convention: slot `k` of a point
vector is bit `k` of the integer index (bit 0 = adjacent entries; the
instance and high bits are the last coordinates), for every consumer
alike — the level that emits a claim, the folds, the decider, the PCS's
own matrices, the leaves — matching the index code, the catalog and the
NTT (`ω_j = Σ_t bit_t(j)·β_t`). Every eq table is
`morps_field::eq_table`, built one way.

**Binding order** is a separate fact, fixed per engine
([`sumcheck-kernels.md`](sumcheck-kernels.md) §1). The round walkers hand
challenges back as a `Bound`, whose `into_point_top_first` /
`into_point_low_first` names where each lands. Naming touches neither
binding order, transcript order, memory layout nor proof bytes — only
where each challenge lands in the vector.

Ghost rows (padding to a power of two) are all-zero, MLE-harmless.

### 8.5 Kernels: tested, not audited

Soundness anchors to the file: a wrong kernel breaks completeness only.
Each fast kernel is differentially tested against the file's runtime
(and the file against the code that defines the matrix,
`matrix-catalog.md` §5).

## 9. Incoming openings

A child's opening reaches its parent through the SC consumer: the
child's row half is in its tape, and the parent proves `pcs.row_mle` as a
claim and the contraction of the child's relations as its gates
(`recursion.md` §2.5, §11). The opening's own
terminal — the twist identity and the column sumcheck that evaluates
`μ̃(ξ)` — is `zk-lincheck.md` §3.3 and §7.

## 12. Open

1. **Riding the χ layers.** `keccak.m`'s claims could ride the χ layers
   that *apply* `m` rather than the chain's own accumulation sumcheck;
   assessed and not built.

The soundness of the accumulation across a chain — the theorem, the
non-exploitability argument for the committed streams, the
parallel-soundness bound and the degree bound on `P̂` — is
[`accumulation-soundness.md`](accumulation-soundness.md).

## 13. Accumulation inside the level's own sumchecks

### 13.1 The observation

A claim row is a statement about a matrix applied to the witness at a
row point, `y(r) = Σ_b Ã(r, b)·x̃(b)`, and `r` is not an arbitrary
challenge: it is where some IOP sumcheck over `A`'s row index landed. An
incoming claim `Ã(r_0, s_0) = Σ_b eq(r_0, b)·Ã(b, s_0)` run alongside
that sumcheck, sharing its round challenges, lands where it lands:
`Ã(r, s_0)`, at the same `r` as `y(r)`. Then every claim about `A` shares
one row point, and one column sumcheck merges them:

$$ y(r) + \ell_0 \widetilde A(r, s_0) + \ell_1 \widetilde A(r, s_1)
   \;=\; \sum_b \widetilde A(r, b)\,\big[\,\widetilde x(b) + \ell_0\,
   \mathrm{eq}(b, s_0) + \ell_1\, \mathrm{eq}(b, s_1)\big], $$

leaving one claim `Ã(r, s)` and the witness claim `x̃(s)`. Accumulation
costs no rounds of its own: the incoming claims are extra streams in
sumchecks the level runs anyway.

### 13.3 The two stages

Every hosted matrix `M` reaches the lincheck with **one row point `r_M`**
and leaves it with **one claim `M̃(r_M, s)`**, `s` the lincheck's point.

**Stage R — rows, in the host.** The sumcheck that walks `M`'s rows —
its **host**, the one whose landing point makes `M`'s claim row — carries
every other claim on `M` to `r_M`: each committed claim as a rider over
`M`'s row index (table `M·eq(β_col)`, secret zeroizers, one padded
scalar a round), its running value after the row rounds
`M̃(r_M, β_col)`, affine in committed cells and not published.
`Hosted::order` names, per hosted matrix, the row coordinate each
round of its host binds.

**Stage C — columns, in the lincheck.** Its row for `M` is
`⟨eq(r_M)ᵀ M, x⟩` at the stage-R point; alongside the lincheck's stream
run the riders' column halves (table `Mᵀ·eq(r_M)`, zeroizers `β_col`).
At the terminal the weight side's leaf is `M̃(r_M, s)` — the outgoing
claim — and every rider must land on it.

A matrix that acts on nothing of the level's witness has no claim row
and no stage C: the statement accumulates it **entirely**
(`StatementHost::folded`, at its own cubes) — in a fold of the
statement's schedule (`W`), on a sumcheck of its own protocol
that already walks it (`keccak.m` in the chain's accumulation, §7; `R` on
the SC consumer's rounds), and its outgoing claim comes from there.

### 13.4 Pins

**[pin] No accumulation rounds of their own.** Every round that
accumulates a matrix claim runs in parallel with an IOP sumcheck that
uses that matrix, under that sumcheck's challenges. A matrix whose
arithmetization leaves it without one is restated until it has one, not
given a sumcheck of its own.

**[pin] Claim dims are the host's.** A hosted matrix's claims are at its
host's rows and the witness cube; a folded matrix's at its own cubes
(`morps_snark::CompiledShape::claim_dims`). A claim is stated at exactly the point the
accumulation reads, with no coordinate above it for a prover to set; a
claim on an object at other dims or placement never merges.

The deployed level's matrices and their hosts are the table of
`global-circuit.md` §4.

### 13.10 The unpack matrix's host: the chain's witness layer

`keccak.x_gather` is hosted on the Keccak chain's witness layer, the
sumcheck over `X`'s index: its landing claim `X̃(p) = v` becomes the claim
row on the unpack matrix, `(G·D)~(p) = v − c̃(p)` (`hash-layout.md` §8.2),
and the children's claims on `G` ride the witness layer's rounds in the
order it binds `X`'s coordinates (`prover::witness_round_order`,
`morps_core::claim::coords_in_host_order`), then the lincheck.

### 13.12 The round map: the chain accumulates its own

`keccak.m` is declared like any other matrix and the statement folds it
entirely, at `(12, 12)`: the children's claims on `m` are committed
streams of the chain's accumulation (§7), whose terminal is the level's
outgoing claim on `m`. Nothing in a level's verification evaluates a
deferred matrix.

### 13.14 Riders that share a point

A committed claim's stream sends one scalar a round, and the verifier's
step multiplies it by the round's zeroizer alone:

$$ \sigma' \;=\; \sigma + (\alpha + \beta)\, f . $$

Two riders of one host whose claims have the same coordinate `β` on a
round therefore go as one: the pair sends `f₁ + w·f₂`, its chain is
`σ₁ + w·σ₂`, and it lands on `t₁ + w·t₂`, the two riders' landings
(`morps_sumcheck::fold::RiderPair`, `ride_paired`, `ride_check_paired`).
The committed coordinate still multiplies the message, so the pair keeps
one cross cell a round. **On every round a chain receives exactly one
prover scalar**: every member active on the round shares its
zeroizer, and a member whose function lacks the round's variable is
inactive and sends nothing (it has landed, or has not started; the
statement folds' groups, [`recursion.md`](recursion.md) §5, are such
prefixes). A round on which one chain took two scalars at two zeroizers
lets the prover cancel any error at every challenge. A rider pair spans its host's
every variable, so its two points are one.

**A stack's claim keeps its column child coordinate**. A claim
row on the copies `I_K ⊗ V` (`Stacked`) is one deferred call at the row
with its row child coordinates zero and the lincheck's point `r` as it
is: `L = Ṽ(x′, r′)·Π_c (1 + r_c)`, `r′` the point with the column child
coordinates zero (`linrows::zeroed`). That is the claim a level owes on
`V` and what a rider on `V` lands on, so a child's claim on `V` is at
the column point of its claim on the unpack matrix and the two pair. The
row's own weight is `Ṽ(x′, r′)·Π eq(x_c, r_c) = L·Π eq(x_c, r_c) /
Π (1 + r_c)`, so the lincheck's terminal relation is stated times the
public `Π_c (1 + r_c)` (`linrows::terminal_scale`): the stack's row at
`L·Π eq(x_c, r_c)`, every other row's leaf and the final claim times the
scale ([`accumulation-soundness.md`](accumulation-soundness.md) §3.4).

**Which riders pair is shape.** The verifier's step reads the first
rider's zeroizer for both, so a pair is sound only when the two
coordinates are one committed cell. The statement says so from the owed
claims' points as their shape names them (`sc::Owed::point`, a point
cell's index or a constant): two coordinates are one exactly when the
child and the `Coord` are equal. No value is compared.

**The weight** is squeezed after both claims are committed and costs no
squeeze of its own:

| host | pairs | weight |
| --- | --- | --- |
| the level lincheck | a child's claim on the unpack matrix with its claim on `V`, both at the child's lincheck point (`RegionStatement::late_pairs`, `StatementOut::late_pairs`): the claim on a stacked `V` keeps its column child coordinate (below) | the lincheck's second batch weight (`linrows::pair_weight`) |
| the SC consumer's shared and view rounds | a child's claim on `V` with its claim on `R`, both at the child's landing (`sc::row_pairs`) | `τ`'s first row coordinate (`sc::pair_weight`) |

The SC consumer's pair must come apart at the landing, since `V`'s half
goes on to the lincheck and `R`'s to the short sumcheck: the prover sends
`R`'s half `ρ` after the view rounds and the verifier takes `V`'s as the
chain's end less `w·ρ`. Each half is then checked by its own column
rider. The statement's folds group streams the same way
([`recursion.md`](recursion.md) §5).
