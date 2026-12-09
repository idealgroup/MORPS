# The recursion

**Status:** normative spec of the recursion as the code runs it: how a
level verifies `K` children of its own shape inside its own proof, what
it owes for them, and the one level every step of a recursion is. Code
wins until this doc is fixed.

**Where this sits.** [`global-circuit.md`](global-circuit.md) is the
statement one level proves, sumcheck by sumcheck; this doc is the part of
it that verifies a child (the SC consumer, S14 there) and everything that
follows from a level having children: owed claims, the accumulator, the
public input, the base case, the fixed point and arity. The chain is
[`keccak-gkr.tex`](keccak-gkr.tex); the tiles and the selector pipeline
are [`selector-level.md`](selector-level.md) and
[`hash-layout.md`](hash-layout.md); the transcript rules are
[`transcript.md`](transcript.md); matrix accumulation in general is
[`matrix-folding.md`](matrix-folding.md).

**Code.** `morps-snark` holds the recursion: `sc` (the SC consumer's
sumcheck), `consumer` (who claims each tile), `selector` (`RegionStatement`, the
statement), `lower` (the lowering, [`lowering.md`](lowering.md)), `owed`
(the child's owed claims), `cart` (the SC consumer's matrices), `proof`
(the deployed proof), `honest` (a child's opening read back from its
proof), `finder` (the analytic shape finder and `keygen`), `setup`
(`ProverSetup`, `VerifierSetup`, `Key`), `cache` (the key directory) and
`chain` (the test chain, feature `testing`). The child's verifier as a constraint system is
`morps_snark::wiring::padded` (`system`, under the artifact's marks); the Hadamard sumcheck's
arithmetic is `morps_sumcheck::hadamard`; the fold engine and its schedule are
`morps_sumcheck::fold`; the driver is `morps-snark`'s root (`morps_snark::prove`,
`morps_snark::verify`).

---

## 1. Overview

A **level** is one proof: one commitment, one transcript, one opening.
Its statement (`RegionStatement`) asserts that the committed witness is one
Keccak table over the hashes its children's proofs computed, and that
those children verify. A **child** is a proof of a level of the same
shape; the level that verifies it is its **parent**. The parent holds
nothing of the child in the clear ([`transcript.md`](transcript.md) rule
1): the child's transcript, its opened columns and its Merkle paths are
permutation instances of the parent's committed table, and the child's
verifier is a constraint system the parent proves over that table.

**Every level is in one mode**, a type parameter
`M: recursion::LevelMode` of the recursion's code:
padded (`morps_artifact::mode::Pads`, `MORPSA20`, opened over
`Pcs<Hiding>`, [`zk-pads.md`](zk-pads.md)) or clear (`mode::Clear`,
`MORPSC20`, opened over `Pcs<Plain>`, [`zk-pads.md`](zk-pads.md) §8). Both
have a fixed point at arity 1 and 2, each pinned at its own declared shape
(`LevelMode::deployed`); the consumers below are the same in both. Only the
padded level hides its witness. A child's mode need not be its parent's:
past its decoding a child is data (`honest::Child` names no mode), and
everything of its mode a parent reads is on its tape
([`mixed-modes.md`](mixed-modes.md)).

The deployed level runs three **consumers**, in this order
(`lower::lower`, `lowering.md` §13); a level over children of two
artifacts runs every group's `Query`, then every group's `Path`, then
one `Sc` over every group ([`lowering.md`](lowering.md) §5,
[`stacked-groups.md`](stacked-groups.md)):

| consumer | what it checks of the child | doc |
| --- | --- | --- |
| `Query` (S6–S9) | the child opening's query half: column folds, lookup-encode, the cap | [`global-circuit.md`](global-circuit.md) §3 |
| `Path` (S10) | the child's Merkle paths, by the steering zerocheck | [`global-circuit.md`](global-circuit.md) §3 |
| `Sc` (S14) | the child's verifier: every gate, every relation its opening batches, its row half's terminal, and that every value it read is its transcript's | §3 here |

Each consumer states claims on **tiles** of the parent's table, at its
own points, and binds their values in its own phase; the selector
pipeline discharges them against the one commitment
([`selector-level.md`](selector-level.md)).

What crosses from a child into its parent, all of it committed or
derived:

1. the child's **hashes** — its Fiat–Shamir transcript, its leaf hashes, its
   path nodes — as instances of the parent's `X` (`honest`);
2. the child's **verifier cells**, `Aux`, as a committed run of the
   parent's witness (`proof::AuxRun`);
3. the child's **committed block**: its deferred outputs, its parent
   scalars and every one of its challenges the parent reads (§3.2);
4. the child's **accumulator**, which arrives as the claims it owes
   (§4), not as public data.

### 1.1 Vocabulary

| term | meaning |
| --- | --- |
| `X` | the padded table of permutation inputs, virtual: read through the unpack matrix from the committed dense string (`X = G·D + c`, [`hash-layout.md`](hash-layout.md) §8) |
| `Hashes` | `Y = Keccak-f(X)`, the permutation outputs, per instance; virtual |
| `Preimages` | `X ⊕ Shift(Y)`, every hash's message, the `Y` side read one block back along the instance axis on a block that continues a call; virtual |
| **tile** | a selected piece of `Hashes` or `Preimages` that some consumer claims (`morps_iop::keccak::region::layout::TileSpec`, named by `Reads`). Names carry a prefix: `SC.` the child's sumcheck wire, `PCS.` its commitment, `Path.` its Merkle nodes, `App.` an application's hashes and each child's state |
| **segment** | a named union of pieces that nobody claims: `FS.Absorb` (where the transcript absorbs) and `FS.Squeeze` (where it is squeezed). The transcript's cells are claimed as the tiles `SC.Messages` (on `Preimages`), `SC.Challenges` (on `Hashes`) and the accumulator pair `SC.Accs` / `SC.Digests` |
| **packed-point claim** | the claim form on a tile: the seven bit coordinates at the packing point `β_k = γ^{2^k}`, `γ = x/(1+x)`, the value `D` times the MLE over packed 128-bit elements, `D = Π_k(1 + β_k)` (`region::tables::packing_point`, `packing_scale`). `PCS.Sel` alone is bit-granular |
| `Aux` | the cells of the child's verifier the parent commits (§2.4) |
| **object** | what a deferred evaluation reads: a matrix at its dims, or a vector through a contraction, named by a `DeferredCall` (§4.1) |
| **owed claim** | a claim the parent takes over from the child it verified: the child's deferred output is its object's value at the child's point (§4) |
| **route** | an object the level takes itself, and where a claim on it joins (§4.3) |
| `S`, `S₂` | the fixed-point level at arity one and two (§9, §10) |

---

## 2. The child's verifier as a constraint system

A child's verifier is its compiled tape (`MORPSA20`,
[`verifier-artifact.md`](verifier-artifact.md), [`zk-pads.md`](zk-pads.md)
§3). The parent proves it in its **padded meaning**, the meaning
`morps_core::interp::run_proof` computes: a padded child's pads are its
own committed cells, which the parent does not hold, so the tape's plain
meaning is no statement the parent can prove.
`morps_snark::wiring::padded::views` writes the tape as the parent's
matrices `V` and `R` (§3.5, [`zk-pads.md`](zk-pads.md) §12.2), in one pass
over its nodes. What the verifier computes
directly is the tape's nodes (its formulas, recorded and normalised where
the tape is, `docs/verifier-artifact-format.md` §4.1), which the parent
writes out as it writes any node; the one leaf it computes itself,
`core.linear_map`, is scaled term by term.

### 2.1 What a relation becomes

Every element read is the element as sent, `x_t`, a value of the child's
transcript. A relation is affine in the child's committed slots, and the
tape states it as public nodes
([`verifier-artifact-format.md`](verifier-artifact-format.md) §5):

- its **constant** is a node, the relation at the sent elements with
  every child slot zero;
- a slot's **coefficient** is a node, the relation's derivative in it,
  written only for the slots the relation names.

The parent cannot decide such a relation (the slots are the child's). It
computes the constant of each relation, a linear form of the system's
rows (§2.4; a root of the pass, `wiring::padded::pass`); no parent reads a
coefficient, and none is computed. Only the
relations the tape exports — the system's `K₁`, `K₂` and the opening's
batch — carry pads, and their contraction is written out as gates (§2.5),
so no parent reads a pad's coefficient: there is no `P̂` matrix and no
`W`. The coefficients are derivatives, computed by one reverse-mode pass
from the relations toward the atoms.

### 2.2 The witness `z`

`z` is six blocks (`padded::Block`):

| block | holds |
| --- | --- |
| `One` | the constant one |
| `Aux` | the committed cells (§2.4) |
| `Ch` | the child's challenges, at their `SC.Challenges` elements |
| `Msg` | the child's sent messages, at their `SC.Messages` slots, every slot a cell |
| `Z` | the outputs of the child's deferred evaluations |
| `P` | the tape's inputs (the child's key and state), then the parent scalars (`U` and one a vector MLE, §3.2), the validity flag, and the point cells, as `PBlock` lays them out |

The extraction emits `Msg` and `Ch` cells on the tiles (`Placement`,
computed from the image before it runs): message `t` sits at
`slot + 8·block` of the image that places it, and a challenge at
`half + 2·(block − 1)`, a `Hashes` block being the state after its
permutation. A row of `A`, `B` or `C` is `F₁₂₈`-weighted; a constant or a
product by a constant is a coefficient, never a gate.

**A square is not a gate.** `z` is committed as bits, 128 a cell, and
Frobenius is `F₂`-linear on them, so a row term may name a Frobenius
power of a cell (`Term::frob`); the bit form writes it out as a row over
the 128 bits (`Views`).

### 2.3 Rows that must vanish

Some linear forms over `z` must be zero. Each is one row of the gate
system, `A` the form, `C` zero and `B` the one (`padded::views`), or the
child's validity flag `v_c` or one plus it (§8), so the zerocheck that
checks the gates checks them too with no cell of their own:

| kind | the row | built by |
| --- | --- | --- |
| a decided relation's constant | `form·v_c`: `B` is the flag (§8) | `padded::views` |
| the transcript's zero fill | `e_slot` for each `Msg` slot no element and no fixed byte fills, but the two accumulator slots of a block that opens a chained call, which the accumulator pair binds (§3.5) | `Placement::of` |
| the key and the state | `Msg[slot_i] + P[i]`, `i < 4`, the four payload slots after the label's in the opening; the state's two zero rows, the key's two gated by the flag (§7.2) | `Placement::of` |
| a dummy's state | `(1 + v_c)·P[2 + i]`, `i < 2`: `B` is one plus the flag (§8) | `Placement::of` (`Placement::nulled`) |
| an owed point coordinate | `cell + row`: one `P` point cell per distinct non-constant argument of a deferred call | `padded::plan`, `padded::views` |
| a challenge the parent reads | `cell + row` for `α‖ξ` and the vector MLEs' points (§3.2), after the owed points' | `padded::plan`, `padded::views` |

The point cells are the child's **plan**'s (`padded::plan`): one
scan of the artifact gives each distinct source a parent reads one cell,
by identity (a challenge, a call's output, else a node; the canonical
form makes equal forms one node), first appearance first; the pass
writes each one's zero row from the form its source reads, and a debug
build checks no two copy one row. The plan refuses a read that is no
challenge of the child: every challenge the parent reads is a `Ch` atom,
so its one path to the transcript is the short sumcheck's `SC.Challenges`
claim (§3.5).

### 2.4 The Hadamard form

The builder makes every product of the verifier a gate. The system does
not commit them all. A product is a **row** of the parent's sumcheck,

$$ v_j = (A_j z)(B_j z) + C_j z , $$

and whatever reads it linearly — a relation's constant, a tie — reads the row. Where a
cell is needed is decided where the child's artifact is made, as its
**marks** (`docs/verifier-artifact-format.md` §4.2), and a parent
reads them in one forward pass over the node table
(`wiring::padded::views`):

1. **Over `z`.** A node an operand of a product or a Frobenius power, a
   check, or an argument a call reads over `z` (every call's but a vector
   MLE's vector) must name no row.
2. **Cells.** A product the artifact marks (kind 18) is a **product
   cell**, its row constrained (`A·B + cell = 0`); a linear node it marks
   (kind 19) a **tie cell**, its row `cell + lin` virtual and one tie
   `row + Σ c·v = 0` stating it. Every other product is a virtual row. The
   marks are the rule's least fixed point (`wiring::padded::marks`): a node
   over `z` naming one product no cell holds commits it, one naming two or
   more is committed itself.
3. **Rows.** The constrained rows come first, padded with empty rows to a
   power of two (`RowCounts::constrained_cube`), then the virtual rows
   (`RowCounts::vrows`). The padding makes the landing's closed form read
   only the cube's size, not the exact count, so a parent's `Aux` does
   not move with its child's count.

`C` is the unit row on a product cell's cell and empty elsewhere. The
ties `M_tie` are the only non-diagonal constraints. A virtual product is
never a value the prover picks: it is `(A_j z)(B_j z) + C_j z` of the
committed `z`. What stays a cell is a product read as another product's
operand — eq tables, selector factors, running round claims, suffix
products — since a product of products is degree three.

### 2.5 Where the child's opening reads its relations

The child's opening batches its relations and contracts their
coefficients at its terminal into one scalar, `M = P̃(y, α, ξ)` — a
formula, the tape's nodes (`morps_artifact::leaf::PHat`) — with `y` the
batch point and `(α, ξ)` the committed grid's point.

**The batch is an eq tensor.** Batch index `i ≥ 1` takes
`w_i = eq(y, bits(i))`, `y = (λ, λ², λ⁴, …)` the batch challenge's
Frobenius powers (`mle::tensor_weights`); index 0 is the first mask
constraint R1′'s, at the literal 1. Application constraint `k` is index
`k + 1`, R2 and R3 the two after. `w_i = Σ_{S ⊇ i} λ^S` is a unitriangular
change of basis, so the batch of errors is a polynomial of degree
`< 2^ℓ` whose coefficients vanish only if every error does; the error is
`(2^ℓ − 1)/|F|`, and the staircase argument's `κ₁, κ₂ ≠ 0` needs
`λ ∉ {0, 1}`.

**The contraction is gates.** A slot sits in the child's committed cell
`x + 2^ν·j` (`ν + ν_c` bits, the low `ν` the row). The child's tape holds

$$ M \;=\; \sum_i \mathrm{eq}(y, i) \sum_x \mathrm{eq}(\alpha, x) \sum_{s \text{ at row } x} \mathrm{coef}_{i,s}\, \mathrm{eq}(\xi, j_s) $$

as its nodes, one product a sparse trie node and the sums by committed row
and by batch index, and the extraction writes them out as gates of the
parent's system, the cell point `α‖ξ` kept as point cells
(`Plan::points`: the query set's fold point and `pcs.row_mle`'s
point, read off the tape).
So `M` is no parent scalar, the parent proves no contraction of its own,
and nothing is read through a matrix of `P̂`'s entries: the child's
compiled system `[U;A;B]` (`level.system`) is the matrix the parent
accumulates for the child's verifier (§3.7). Each vector MLE the tape
calls (`level.coeff_mle`'s `p̃`, `level.sent_mle`'s `x̃`) is a parent
scalar whose vector is a block of the parent's rows (`Plan::vblocks`),
read linearly, proved by a stripped rider (§3.4).

### 2.6 The relations after the seam

A level's tape exports its relations' constants and coefficients as row
atoms (§11). The parent reads a relation by whether the tape exports it:

- a relation the tape **exports** is one the child's opening batches:
  its contraction is gates of the parent's system (§2.5);
- a relation it does **not** export — the row half's terminal
  `μ̃(ξ)·ũ(ξ) = g(ξ_last)` — is **decided** in the parent on its
  constant: the relation at the sent messages with every slot zero, the
  native verifier's reading. Its constant's row is a gated zero row
  (§2.3) and its coefficients are read by nothing.

The terminal carries one slot term the native verifier does not have:
the lincheck's evaluation is named as sent, `x_e`, and the padded meaning
reads it as `x_e` plus its pad. Reading by the constant reads `x_e` as
sent, which is the verdict ([`zk-pads.md`](zk-pads.md) §14 U18).

---

## 3. The SC consumer

`consumer::ScConsumer` over `sc`: one sumcheck run that checks the
child's verifier, its vector MLEs riding it, and a short sumcheck that
pays what it owes. A child of either mode has one opening, the direct one
(`Sc::of`, `ScShape::of`), its pad terms (none for a clear child) on its
tape.

### 3.1 What it proves

The child's verifier accepts when:

1. every gate holds, and every constrained row and tie vanishes;
2. every relation the child's opening batches holds at the committed
   slots — the opening's contraction `M = P̃(y, α, ξ)`, which is gates of
   the system (§2.5), so 1 covers it;
3. the relations it does not batch hold (§2.6);
4. every value it read is its transcript's: the challenges and messages
   are the committed table's tiles, `ũ(ξ)` is the committed row's, each
   vector MLE's value is its rows block's at its point, and the deferred
   outputs are what its accumulator claims.

`Sc` states 1–3 as one zerocheck (§3.4), the vector values as stripped
riders on its rounds (§3.4), and the rest of 4 as claims on the two `SC`
tiles (the short sumcheck, §3.5), on its committed block (§3.6) and as
owed claims (§4).

### 3.2 The committed block

Every value of the child the parent reads is a function of the child's
proof alone, or, for the flag, the prover's choice of real child or dummy,
so the parent's prover commits it before its own cap, as
the first cells of its `z` numbering, `Slot::Z(0..cells)`
(`StatementProver::cells`, `StatementHost::cells`), and never sends
it:

| value | what it is |
| --- | --- |
| `Z_k` | the child's deferred outputs (§4) |
| `σ_c` | the child's public state, two elements, tied to what its transcript absorbed (§7.2) |
| `U` | `ũ(ξ)`, `pcs.row_mle`'s output |
| vector values | `p̃` and `x̃` at their points, `level.coeff_mle`'s and `level.sent_mle`'s outputs (`Scalar::Vector`) |
| `v_c` | the child's validity flag (§8) |
| point cells | each distinct input row of the child's deferred calls (§2.3), and the vector MLEs' points |
| `α‖ξ` | the child's opening's round challenges, the cell point of its contraction (§2.5) |

The block's order is `R`'s committed order: `Z`, then the `P` cells that
are not public, which are the state, the parent scalars, the flag and the
point cells (`Widths::field_cell`, `ScPoint`). None depends on a parent
challenge. The only public `P` cells are the child's key, the parent's
own (`PBlock::public`), which is the parent's public input and is not
committed (§7).

**One copy.** The block holds the only copy of each value. The child's
constraint system reads it through `R`'s committed block; every sumcheck
that needs a value reads the same cell by slot as a committed-point
stream — the owed folds and joins read the point cells, the vector
riders read their points, the `ũ` stream starts at `U` and reads its
zeroizers `ξ_c`, and the query consumer's column fold reads its `α` by
challenge index, at the point cells that copy the fold's challenges
(`ScShape::challenges_of`; a level with no SC consumer has no `α` and the
query consumer refuses). No claim ties copies, since there are none.

**Placement.** The layout places the block as one run of
`2^⌈log₂ cells⌉` field cells, aligned in one row's committed columns
(`Regions::elements_aligned`). These are field cells; nothing reads them through bits.

### 3.3 The run

`Sc` runs after the query check and the steering, before the selector
pipeline. With `ν = ν_view` the row index's bits and `n_c` the
constrained cube:

1. **Squeezes.** `τ` (`ν` coordinates) and the ties' point `τ_tie`,
   `lg_tie` coordinates (`sc::tie_points`; the batch argument of §2.5 at
   independent coordinates, [`hash-function.md`](hash-function.md) §5.1). Nothing is sent first: the committed block holds every head
   value.
2. **`ν` shared rounds**, a `GateRound` `(c₀, c₂, c₃)` each, then the
   riders' scalars (§3.7), then each vector rider's pair `(c₁, c₂)`
   (`RoundPair`), then one challenge. The first `ν_c` rounds also carry
   the **`ũ` stream** (§3.5). (Over `K` children `lg K` child rounds
   follow, §10.3.)
3. **Landing** at `r`: `A(r), B(r), C(r)`, their product `P = A·B`,
   then the shares off `Aux` of `A`, `B`, `C` (`C`'s because a vector
   block's rows read the other blocks in `C`) and the ties' view,
   `ω_M = Σ_t eq(τ_tie, t)·M̃_tie(t, r)`: eight elements at every arity
   (`sc::LANDING`), and a ninth, `E` (`ScLanding::weight`, §3.5), with an
   application of more than one transition.
4. **Two view rounds**: each rider sends its scalar, one challenge each;
   the two challenges are `v*`. On these and the shared rounds a child's
   claim on `V` and its claim on `R` go as a pair, one scalar a round,
   and after the view rounds the prover sends each pair's `R` half at the
   landing ([`matrix-folding.md`](matrix-folding.md) §13.14).
5. **`η`**, then the **short sumcheck** over `R`'s columns, the seven bit
   coordinates first, then the elements; at its landing `s`, the two tile
   values `t_msg`, `t_ch`, the block's extension `φ` and the accumulator
   value `t_acc`, and with an application its three tile values (§3.5).

Every message goes through the level's sinks, so a padded parent pads
each one ([`zk-pads.md`](zk-pads.md) §4), and every relation is of
degree at most two in the messages: `P` is sent so that none multiplies
three.

### 3.4 The Hadamard sumcheck and the vector riders

`morps_sumcheck::hadamard` is the arithmetic both sides share
(`Prover::direct`). With `μ` the constrained rows' and ties' weight,

$$ \sum_j \mu(j)\, v_j \;=\; 0, \qquad \mu(j) = \mathrm{eq}(\tau, j)\,[\,j < n_c\,] + \sum_t \mathrm{eq}(\tau_{\mathrm{tie}}, t)\, M_{\mathrm{tie}}[t, j] . $$

Each round has degree 3 (`μ`, `A`, `B`, `C` each multilinear) and sends
`(c₀, c₂, c₃)`, `c₁` recovered from the running claim. The opening's
contraction is gates of the system (§2.5), so this one zerocheck covers
the gates, the ties, the decided rows and the child's opening; nothing
else is contracted.

**The vector riders.** Each vector scalar `σ_v` (§3.2) is
`Σ_{j ∈ block} W_v(j)·v_j`, its rows block's entries at its point, `W_v`
a product of one factor a coordinate (`hadamard::Stripped`: `(1 + β, β)`
for a point coordinate `β`, a block bit's indicator above it). It is a
**stripped rider** on the same rounds: each round sends `(c₁, c₂)` of
`g(X) = Σ_j W_low(j)·v(X, j)`, the weight's own factor in `X` stripped,
and the verifier recovers `c₀ = σ + β·(c₁ + c₂)`
(`hadamard::stripped_step`); its last claim is the rows' `P + C` at the
landing.

At the landing the verifier has the weight's two parts: the constrained
rows' `Σ_{j<n_c} eq(τ, j)·eq(r, j)` in closed form (`prefix_eq`, about
`3ν` products), and `ω_M`, sent and proved by `R` (§3.5). The relations
(`landing_relations_direct`) are

$$ P + A B = 0, \qquad \sigma + \mathrm{eq}(\tau_c, r_c)\,(\mathrm{prefix} + \omega_M)(P + C) = 0 , $$

(`eq(τ_c, r_c) = 1` at one child), and each vector rider's
`σ_v + (P + C) = 0`. Each is of degree at most two in the sent values.
The views' claim row (§3.7) reads `[A + sh_A, B + sh_B, C + sh_C, 0]`,
and the short sumcheck (§3.5) starts from the shares alone.

**An application's rows** are more rows of this zerocheck (`AppRows`,
[`business-logic.md`](business-logic.md) §3): a block at the next power of
two past the child's rows (`AppRows::base`), so the row variables are the
child's cube's plus one. `μ` gains a term on that block, `eq(τ, ·)` over
a transition's rows times the transition weight, and the landing relation
adds its value (`app_weight`) beside `prefix` and `ω_M`.

**The prover's tables.** Without an application each child's views and
`μ`'s row factor fill the row index. With one, the top row bit splits the
child verifier's rows from the application's, and the application's rows
read nothing of a child: each child's views and `μ`'s row factor are held
over the low half, and one table set over the high half, every child's
(`hadamard::Prover::halves`). Each is stored to one prefix of its half,
zero past it (`ScShape::live_rows`): the longer of the child verifier's
rows and the application's block. The first round pairs the two halves and its bind leaves
each child's tables over the low half's index
([sumcheck-kernels.md](sumcheck-kernels.md) §2). No message changes.

### 3.5 `R` and the short sumcheck

**`R`** (`wiring::padded::views`, CART `sc.rest`, its bit form `sc.rest.bits`) is
the views' blocks other than `Aux`, with the ties' view `M_tieᵀ`, over a
column cube of **elements** with a seven-bit power axis below it, as `V`
is over `Aux`'s cells. Its element cube has `lg_msg + 1` bits holding
five aligned blocks (`RestShape`):

| block | elements | `ẑ` there |
| --- | --- | --- |
| `Msg` | `[0, 2^{lg_msg})` | `SC.Messages`' bits |
| `Ch` | `2^{lg_msg} + [0, 2^{lg_ch})` | `SC.Challenges`' bits |
| committed | `2^{lg_msg} + 2^{lg_ch} + [0, 2^{lg_f})` | the committed block, at bit 0 |
| public | after the committed block, `2^{lg_g}` | the one, the key, the proof's own state, at bit 0 |
| tie | `2^{lg_msg} + 2^{lg_ch+1} + [0, 2^{lg_tie})` | `eq(τ_tie, ·)`, at bit 0 |

A field block's terms carry no Frobenius power, so an entry `coef·x`
meets a nonzero `ẑ` only at bit 0.

With an application (`RestShape::app`) the element cube has `lg_msg + 2`
bits: the blocks above keep their places and a new top half holds the
three tiles `App.Preimages`, `App.Digests` and `App.ChildState`
([`hash-layout.md`](hash-layout.md) §7). The application's entries are
written directly in bit form (`Views::raw`), so the bit form is
`sc.rest.bits = Sum(Frob(sc.rest), Csr(sc.rest.app))` and `V` and `Aux`
are untouched.

**The short sumcheck** proves the rest shares and the row term at once.
With `S = Σ_v eq(v*, v)·rest_v(r)` (the three shares and `ω_M`) and
`ū(a)` the `ũ` stream's landing, it is one degree-2 sumcheck over
`R_bits`' columns of

$$ S + \eta\, \bar u(a) \;=\; \sum_{s} \big(\tilde R_{\mathrm{bits}}(r\|v^*, s) + \eta\, w_u(s)\big)\, \hat z(s), $$

landing at `s = (s_u ‖ s_e)`. There the prover sends
`t_msg = SC.Messages~(s_u ‖ s_e[..lg_msg])`, `t_ch` likewise, and
`φ = B̃(s_e[..lg_f])`, the block's extension, then `t_acc`, the
accumulator pair's value. The verifier forms `ẑ(s)`
block by block (`short_value`): each block's indicator times its value —
`t_msg`, `t_ch`, `φ`, the public block's eq table over its public values,
and the tie block's `eq(τ_tie, s)` in closed form — and checks the
landing with `R̃_bits` a leaf. With an application the prover also sends
the three tiles' values, and `short_value` adds their three blocks under
the top element bit.

**The accumulator pair.** `t_acc` is `SC.Accs` at
`s_u ‖ s_e[0] ‖ s_e[3..lg_msg]` (and `r_c`): the seven bit coordinates,
the low slot coordinate as the digest's half, and `SC.Messages`' block
coordinates ([`hash-layout.md`](hash-layout.md) §7). No relation reads
it: it leaves as two claims at that point and value, one on `SC.Accs`
(`Preimages`) and one on `SC.Digests` (`Hashes`), so the selectors prove
that every block that opens a call holds the previous block's digest
([`hash-layout.md`](hash-layout.md) §7). The point
is drawn after the commitment; the consumer refuses a layout whose pair
is not on `SC.Messages`' block axis (`Sc::of`). The child's system has
no zero row on those two slots (§2.3).

**The transition weight rides it too.** An application of more than one
transition selects one by a one-hot vector `e`, bits of a payload in
`App.Preimages` ([`business-logic.md`](business-logic.md) §4). `Sc` sends
`E = ẽ(r_t)` at the landing, `r_t` the row coordinates over the
transitions; the short sumcheck's sum gains `η²·E` and its weight
`η²·eq(r_t, t)` on the column of bit `t` of `e` (`weight_at_s`). No
separate tensor claim is made.

**`ũ(ξ)` rides the short sumcheck.** `ũ(ξ) = Σ_c eq(ξ, c)·ū[phys(c)]`
over the child's live columns (`RowMap`, pieces of the column map). The
row is the child's messages: element `i` is `SC.Messages`' element
`at + i`, `at` eight times the row's first transcript block. Two steps:

1. **The stream.** `ξ` is committed cells, and no slot holds a product
   of two committed cells (a slot is a pad or a cell), so the weight
   cannot be read at `ξ`. `U` is reduced eq-stripped over the column cube, zeroizers
   `ξ_c`, one scalar a round, riding `Sc`'s first `ν_c` shared rounds; it
   lands at a public point `a`, the top `ν_c` coordinates of `r`.
2. **The term.** `w_u(s) = Φ̃₀(s_u)·(1 + s_e[lg_msg])·w̃_a(s_e[..lg_msg])`:
   `Φ̃₀(s_u) = Π_{t<7}(1 + s_t·(1 + x^{2^t}))` reads an element off its
   bits (`element_weight`), the middle factor is `Msg`'s indicator, and
   `w̃_a(e) = Σ_c eq(a, c)·eq(e, at + phys(c))` is the row's weight
   re-indexed onto the message axis (`row_weight`: each piece split into
   blocks aligned in its columns, each block's tensor a two-state carry
   chain, suffix products memoized). `w_u` is multilinear in `s`, so the
   rounds stay degree two, and the one `SC.Messages` claim covers the
   row: `Sc` makes no `PCS.Row` claim.

### 3.6 The block claim

`φ` leaves as one constraint of the parent's opening batch, after the
relations (`BlockClaim`, `opening_batch`): a **field tensor**
(`zk::FieldTensor`) over the block at `s_e[..lg_f]`, beside one field
cell, `φ`'s pad at coefficient one, equal to the sent value — the
evaluation claim's shape without the ring switch. The prover reads it as
`2^lg` field cells at their `eq` weights; the verifier takes it in closed
form as species S7 of `μ̃(ξ)` (`ligero::mu`), `ν + ν_c` products.

### 3.7 What it leaves, and the hosts

| claim | point | host |
| --- | --- | --- |
| one claim row on `V = [A; B; C]`'s bit form `V·(I⊗Φ)` (`sc.views.bits`) | `r ‖ v*` | rows: `Sc`'s shared rounds and two view rounds; columns: the level lincheck |
| the vector riders' values | each vector's point | `Sc`'s rounds (§3.4); nothing leaves |
| one claim on `R_bits` | `r ‖ v* × s` | `Sc` itself: rows on its rounds, columns on the short sumcheck |
| `SC.Messages`, `SC.Challenges` | `s` (and the child coordinate, §10) | the selectors |
| `SC.Accs`, `SC.Digests`, one value | `s_u ‖ s_e[0] ‖ s_e[3..lg_msg]` (and the child coordinate) | the selectors |
| `App.Preimages`, `App.Digests`, `App.ChildState`, with an application | `s` | the selectors |
| the block | `s_e[..lg_f]` | the opening (§3.6) |
| one owed claim a `Z` cell | the point cells | §4 |

The consumer leaves no claim of its own on the child's `level.system`:
the child's owed claim on it joins the level's fold of that matrix (§4.3).

**Hosting.** `V` is a hosted matrix of the level: its incoming claims'
row halves ride `Sc`'s shared rounds and the two view rounds, its column
halves the lincheck, and its outgoing claim is the lincheck's at
`(r ‖ v*, s_lin)` (`Hosted::order`, one order a hosted matrix).
`R` is accumulated entirely by the statement at its own cubes
(`StatementHost::folded`): an incoming claim on `R` rides `Sc`'s rounds
with its row half and the short sumcheck with its column half and lands
on `Sc`'s own claim. The child's `level.system` (`ScMatrices::middle`, a
`morps_snark::system::Stack`) is folded by the statement on its schedule
(§5); its claims are the children's owed claims on it.

**Configuration** (`lower::Lowered::config`): the level declares the three after
its own (unpack, map): the views' bit form at the level's low
corner (`Placed::Master`, the lincheck reads it), and the child's
`level.system` and `R`'s bit form at their own cubes (`Placed::Own`),
which need not fit the level. The matrices are CART files
(`cart::sc_matrices_artifact` writes `V`, `R` and their bit forms;
`level.system` is its own file, `morps_snark::system::system_artifact`; `Φ`
is `field.frobenius`). A level with an SC consumer takes no committed
children (`ProofConfig::children = 0`): its child's accumulator arrives
through the block and the owed claims.

### 3.8 Soundness

- **The zerocheck.** `z` — the cells, the block — is committed before
  `τ` and `τ_tie`. A nonzero constrained row makes
  `Σ_{j<n_c} eq(X, j)·v_j` a nonzero multilinear, which vanishes at `τ`
  with probability at most `ν/|F|`; a false tie survives `τ_tie` with
  `(2^{lg_tie} − 1)/|F|`. The child's opening contraction is gates of
  the system (§2.5), so a false contraction is a false constrained row.
  The argument needs `n_c < 2^ν`: with `n_c = 2^ν` and ties present, a
  constant nonzero row value could cancel against the tie batch, whose
  weights sum to 1. `ScShape::of` refuses a shape without it.
- **The rounds.** Degree 3: `3(ν + lg K)/|F|`; every challenge is
  squeezed after its round's messages. A stripped rider is a degree-2
  sumcheck of its own on the same challenges.
- **The landing.** `A(r)`, `B(r)`, `C(r)` are bound to `z` by `V`'s
  claim row and `R`'s shares; `P` is bound to them by `P + A·B = 0`;
  `ω_M` is proved by the short sumcheck, whose tie column is public;
  each vector value is bound to its rows block by its rider's last
  claim.
- **Distribution** is an identity of the extraction and changes no
  statement.
- **zk.** Nothing is sent in the clear: the block is committed, every
  message is padded by its own pad ([`zk-pads.md`](zk-pads.md) §13.2),
  and every relation is a row of the compiled system.
- **No product cell.** The landing commits no product (no slot can name
  one): the one product, `A·B`, is sent as `P` and checked.

### 3.9 A child's mode

A child is padded or clear, whatever its parent's mode
([`zk-pads.md`](zk-pads.md) §8, §12; [`mixed-modes.md`](mixed-modes.md)): its
extraction is §2, the direct opening §3.3–§3.4, and the middle matrix
the child's `level.system` (§3.7). A parent's witness for a child is
`honest::filled`: the child's plan gathered from the node values of its
compiled tape's run over its proof (`Plan::gathered`), every vector
scalar the run's own call; a debug build checks it against every
constrained row and tie of `V` and `R` (`honest::filled`,
`ScConsumer::holds`), the application's rows not checked.
[`zk-pads.md`](zk-pads.md) §12 has the accounting.

---

## 4. Owed claims

### 4.1 The object a claim is on

The child's deferred evaluations are leaf calls whose outputs are its
`Z` cells. A claim names its object the way the call does
(`morps_core::claim::DeferredCall`): **the leaf's id, its param and the
CART content hash it declares**. Equal triples read the same multilinear
function at the same cubes. Every object folds like a matrix, its
`(ν_r, ν_c)` read off the param:

| leaf | the object as a fold's matrix |
| --- | --- |
| `level.matrix_mle` | the matrix at the dims (and placement) the call names, `param[0]`, `param[1]` |
| `keccak.fixed_contract` | the vector pulled back through the call's accessors: `g(l ‖ h) = Σ_p f(box(h) ‖ piece_p(l))`, over the cut axis then the box's local bits (`FixedLeaf::table`); the contraction is `g̃(ρ_low ‖ ρ_high)` |

The fold's terminal is the object's own leaf at the fold's point: a
native verifier evaluates it, the decider reads the file, and a parent
owes it in turn. No new leaf and no new file.

### 4.2 The claim flow

1. **The point.** The plan gives each distinct non-constant argument of a
   deferred call one point cell (`padded::plan`) and the pass a zero
   row tying it to that argument's row; the call's point is over the point
   cells (a constant argument stays a constant, `Coord`). The point cells
   are committed in the block; the zero rows reach `SC.Challenges` through
   `R`'s `Ch` columns.
2. **The value** is the `Z` cell, the same committed cell the child's
   gates read through `R`. A prover cannot give the arithmetic one value
   and the accumulator another.
3. **The claims.** `Sc` leaves one committed-point claim per `Z` cell
   (`ScClaims::owed`, `owed_claims`).
4. **The level takes them** (`owed::OwedPlan::of`): each claim joins a route
   or folds in a cube.

A child hands a level owed claims only through the SC consumer that
verified it; a committed child carries none (`ProofConfig::check_child`).

### 4.3 Routes and joins

The level names the objects it takes itself, one `owed::Route` each
(`RegionStatement::routes`): the object's name, the level's own call on it,
and where a claim on it is absorbed (`owed::Absorb`):

| route | `Absorb` | the joined claim |
| --- | --- | --- |
| the round map `keccak.m` | `Chain` | a committed stream of the chain's accumulation, after the parent's claims |
| the child's `level.system` | `Fold(0)` | a committed stream of `level.system`'s fold |
| `R` | `Short` | a rider on `Sc`'s rounds (rows) and its short sumcheck (columns), built after the block is read (`sc::Joins`) |
| the unpack matrix | `Rows { host }` | a **late rider**: rows on the witness layer, columns on the lincheck |
| `V` | `Rows { host }` | a late rider: rows on `Sc`'s rounds, columns on the lincheck |

**The join rule.** An owed claim joins a route exactly when its call
equals the route's: the same id, the same param (so the same dims and
placement) and the same digest. A digest match at other dims is another
function and does not join. A claim on a hosted matrix joins only when
its rows past the rows its rider binds are `Coord::Const(0)`, the zero
padding a claim row carries — the unpack matrix's host's, `V`'s the
System step's rounds — and otherwise, a cube's claim or one at a stacked
`V`'s group coordinate, folds in a cube ([`family-setup.md`](family-setup.md) §3.10).

**The late rider** (`morps_snark::LateRider`). An incoming claim's
row rider is built before the statement runs; an owed claim exists only
inside it. So the statement rides the row half on its own host and
returns the column point and the landing value; the level rides the
column half on the lincheck and lands it on the same claim row.
The padded layout places their elements from the walk traced at `Trace`
(`rows`) like any other message's.

**Soundness of a join.** A joined claim is a stream of its own — one
scalar and one cross cell `β·f` a round, in each half — never batched
with another committed claim or with a clear batch. Batching a committed
claim pre-multiplies its secret point into the prover's message, which
drops the cross cell that binds the point. The point
and the value are the block's cells as before; the join moves where the
claim is folded, not what it is.

### 4.4 Cubes

An owed claim that no route takes — at the fixed point, the four
contractions — folds in a fold of its own: the claims grouped by object,
the objects by cube, one fold per cube (`owed::Cube`), every claim a
committed stream. Its terminals are the level's **outgoing owed claims**
(`OwedClaim { call, point, value }`), one per object, in first-claim
order: `Accumulator::owed`. The level folds no contraction of its own,
so a contraction never joins.

### 4.5 The decider

Every outgoing owed claim is a deferred call at a public point, and its
value is the output of that call in the top proof's tape, which
`Decider::decide` answers from the file the digest names (the leaf the
id's shape selects, `EvalShape`, with the call's param); admission refuses
an artifact whose outputs read anything else (`Error::Undecided`). A
matrix is read at the placement its call declares; nothing is inferred
from a size. `Decider::decide_owed`, a test oracle, decides an
accumulator built elsewhere the same way.

---

## 5. The statement's folds on one schedule

After the pipeline the statement runs two kinds of fold: the child's
`level.system`'s (the parent's claims and the joined owed claims, all
committed) and one fold per owed cube. A level without an SC consumer
runs none. They share **one round schedule** (`morps_sumcheck::fold::Schedule`,
`RegionStatement::fold_schedule`):

- the schedule is as long as the longest fold; each fold runs its own
  rounds, consecutively and unpadded, somewhere inside it;
- round `t` sends every live fold's scalars, in fold order, then squeezes
  **one** challenge, which each live fold binds as its own round's; each
  fold's batching weights are squeezed before round 0;
- each fold keeps its claims, its clear batch and its terminals;
- committed streams whose claims share their points go as one
  (`Schedule::grouped`, below); every other committed stream is its
  fold's own;
- a fold whose clear part is one tensor claim sends it as a stream of its
  own, one scalar a round (`fold::PublicStream::Stripped`).

**Stream groups.** A group is committed streams of several folds whose
claims agree on every joint coordinate the shorter has
(`RegionStatement::stream_groups`, from the owed claims' points as their
shape names them, [`matrix-folding.md`](matrix-folding.md) §13.14). A
fold with a grouped stream ends with the schedule, so those folds bind
joint coordinate `v` in one round and a group's members share that
round's zeroizer. The group sends one scalar a round, its members' under
weights squeezed before the rounds; a member's weighted claim
joins the group's chain at its fold's first round, and the chain lands on
its members' terminals under the same weights, one relation a group. At
`S` a child brings two groups: its accumulator claims on `level.system`
and on the two contractions, which are at the child's own schedule's
challenges, and its two contraction calls, which are at prefixes of the
fixed-bytes point.

**Placement.** A round of `k` single-element messages costs
`⌈k/6⌉` blocks (`fold::round_blocks`): a step has the six payload slots
past the accumulator's two ([`hash-function.md`](hash-function.md)
§3–§4), and a run that fits them closes in its block
([`hash-function.md`](hash-function.md) §4 rule 4). The folds with a
grouped stream end with the schedule; the others are placed after them,
longest first, each at the offset that adds the fewest blocks, the
latest such. The placement is a function of the folds' shapes and
groups, computed by both sides.

**Soundness.** Every challenge is squeezed after all of its round's
messages, so each fold's challenge is independent of its own message as
when it ran alone, and its batching weights come after every claim it
batches is fixed. What the folds share is only the challenge's value,
which lands in each fold's point at its own coordinate. A group's
weights come after every claim it batches is committed, its members
share each round's committed zeroizer, which still multiplies the
group's message, and every member's terminal is a leaf output no stream
defines: the group is the random combination of its members' relations
([`accumulation-soundness.md`](accumulation-soundness.md)).

The chain's accumulation of the round map is the chain's own and runs at
the pipeline's end ([`keccak-gkr.tex`](keccak-gkr.tex) §7).

---

## 6. The accumulator

`morps_core::claim::Accumulator { claims, owed }`:

- **`claims`**: one claim per declared matrix, in configuration order,
  each at its claim dims (the level's hosting: a hosted
  matrix's own rows and the witness cube, a statement-folded matrix's
  own cubes). At `S` and `S₂` that is five: the unpack matrix, the round
  map, `V`, the child's `level.system` and `R`.
- **`owed`**: the outgoing owed claims (§4.4). At the fixed point every
  object but the contractions joins its route, so this is the two
  fixed-bytes contractions, the framing's and the label's.

The count is written `(5, 2)` (`chain::ProofStats::acc`). A level
declares no deferred vector: each fixed-bytes value is checked by its
`keccak.fixed_contract` leaf alone, which certifies the vector's column
against the claim's weight at the claim's own coordinates.

**Why the count is fixed.** A child of a proof of `S` is a proof of `S`,
so its objects are its parent's own (§9). A route reduces any number of claims on its object
— each a committed stream, or the clear batch — to one terminal, and a
cube does the same for a contraction. So each object leaves one claim
however many claims the children bring, and the count is `|O| + |C|`
at every proof, `O` the five matrices and `C` the two contractions.
What would break it: a claim on an object at other dims or placement (it
never merges, §4.3), a child under another artifact (it brings its own
objects),
or, at arity `K`, per-child vectors or per-child calls where one call
serves all (§10.6).

---

## 7. The public input: key, parameters and state

### 7.1 The key

The **verifier key** is the key of the level's family: the hash of the
manifest of its roles' artifact hashes, each of which commits to every
CART hash ([`family-key.md`](family-key.md) §3,
[`verifier-artifact-format.md`](verifier-artifact-format.md) §8). `S`'s
family is `S` alone. It is the proof's **public input**, not a constant
of the artifact: an artifact that held its child's key would, at the fixed
point, hold its own hash.

A proof's transcript constructor absorbs, in the slots after the label,
one public item: the key's 32 bytes, the network parameters' sixteen an
element (`n_π` of them, the family's count, [`network-parameters.md`](network-parameters.md) §2.2), then the state's 32
(`Transcript::keyed`, `channel::public_item`, `transcript::public_bytes`), the
label and the item one opening ([`hash-function.md`](hash-function.md)
§4).
Every proof's walk reads its key, its parameters and its state first,
whatever its consumers (`Verifier::key`, `Verifier::params`,
`Verifier::state`): in the recording domain they are tape inputs 0 to
$$ 3 + n_\pi $$ (`Domain::input`), so an artifact names them and never
holds them. A level reads its children's count (`Lowered::n_params`, one
count at every group), a stand-in its family's
(`finder::FamilySpec::of_params`). Tapes that are not proofs of a
recursion read no input.

### 7.2 The child's inputs

The child's tape reads its public item too, so its system has
$$ 4 + n_\pi $$ input cells at the head of its `P` block. The parent
supplies the first $$ 2 + n_\pi $$ as public values: its own key and its
own parameters (`ScPoint::key`, `ScPoint::params`; `PBlock::public`). The
last two are the child's state, committed in its block (`ScPoint::state`).
The child's rows `Msg[slot_i] + P[i]` tie what the child absorbed to
those cells — `slot_i` the flat payload slots `⌈len/16⌉ + i` after the
child's label of `len` bytes, in its opening (`Image::public_item`,
`wiring::padded` `Placement::public_cells`). The state's two are zero
rows; the key's two and the parameters' are gated by the child's flag
(§8), so for a real child the statement says *my child ran under my key
and my parameters, at the state I committed*, and a dummy, whose
transcript is zero, absorbed none of them. Its nulled rows
`(1 + v_c)·P[2 + n_π + i]` force a dummy's state to zero (§8).
`ScShape::of` refuses a child that does not read its key and state, and
`ScPoint::of_block` a parent whose public input is not as long as the
child's inputs ([`network-parameters.md`](network-parameters.md) §3.1).

For a proof of `S` the key is `S`'s family's, and the child's verifier
`S`'s own, so the check reads *my child ran the same verifier as me,
under my family's key*. A child under another artifact (§9) is still
forced onto the parent's key, its family's, which names that artifact as
a role, and since each artifact fixes its child's verifier by content
hash, every challenge in a chain depends on every verifier in it.

### 7.3 The decider's outermost check

`Decider::run_proof` takes the proof's public item beside the artifact:
it refuses a key that is no admitted family's (`Error::Key`) and an
artifact that is no role of that family (`Error::NotInFamily`) before
anything runs, keys the sponge with the item, and supplies it as the
tape's inputs ([`family-key.md`](family-key.md) §7). A family of one
role is keyed by its artifact's hash, so for `S` the check reads "the key
is `S`'s hash". A native verifier holds no artifact and checks nothing
about the key beyond absorbing it.

The caller of `run_proof` states the public item, so it states the
state. `Decider::decide` reads the label and the public item from the
proof file's header, which the prover writes, so it takes the caller's
`Expected { label, params, state, role }` beside the bytes, `params` the
parameters' bytes (empty for a family of none), `state` one of
`State::KeyOnly` (a public item that is the key alone), `State::Is(σ)`
and `State::Any` (the caller reads it off the header), `role` the role of
the family the proof must be of, and refuses a header that does not meet
it before anything runs (`Error::Role`, `Error::Label`, `Error::Params`,
`Error::State`).

### 7.4 The shape sees neither the key nor the parameters

The extraction's zero fill counts an opaque item's slots by its length,
not by whether a byte is nonzero, so the parent's artifact is a function
of the shapes alone. That lets a chain be recorded under a placeholder
(`channel::placeholder`: a zero key, zero parameters, the null state) and
proved under the hash of the artifact it recorded and any network's
parameters.

---

## 8. The base case

**The validity flag.** Each child `c` has one committed cell `v_c` in its
block (§3.2; `ScPoint::live`, `PBlock::flag`): a real child has `v_c = 1`,
a **dummy** has `v_c = 0`. A proof has no public count of the proofs below
it: its public input is its key and state and nothing else, so a proof
reveals no history length.

**What the flag gates.** Every relation the child's opening batches is
proved *through* that opening (its contraction is gates, §2.5), and what decides the
opening is its row half's terminal — the child's **decided rows**
(§2.6). The flag gates those, each the row `form·v_c`, its `B` the flag,
and with them the key's two ties `(Msg[slot_i] + P[i])·v_c` (§7.2), so a
dummy absorbs no key. The gates, the zero fill, the point copies, the
contraction, the vector riders and `ũ` are computations a prover carries
out on any transcript, a dummy's zero one among them.

**The flag scales the child's hash constants**
(§8). The round constants of
child `c`'s instances, its lane-16 bytes and its fixed vectors are each
times `v_c` (`morps_iop::keccak::live::Live`, the flags' extension along
the child axis of [`hash-layout.md`](hash-layout.md) §3; an
application's class keeps the constant one). At `v_c = 1` they are
themselves. At `v_c = 0` Keccak-f without its round constants takes zero
to zero, so a dummy's hashes are zero in and out and every tie between a
hash input and a hash output holds as `0 = 0`.

**A dummy's state, and its flag.** Two product rows
`(1 + v_c)·σ_{c,i} = 0`, `i < 2`, force a dummy's state to `NULL_STATE`,
and a third, `(1 + v_c)·v_c = 0`, the flag to a bit: a flag off
`{0, 1}` would scale the round constants to another permutation. So any
child with `σ_c ≠ 0` has `v_c = 1`, and with it the child's
verification.

**Soundness.** A child with `v_c ≠ 0` has its terminal hold, so its
opening accepts under `(K, σ_c)`. A child with `v_c = 0` is a leaf of the
tree of proofs, with `σ_c = 0`, and its statement about its own children is
not asked. The tree is finite because a child's transcript is a hash input
of its parent, so a cycle in it would be a hash cycle. A dummy's owed
claims are still true claims on `S`'s objects, at the points its challenges
give, and the decider decides them as any other. The induction over the
tree, with its error and the extraction of every node, is
[`accumulation-soundness.md`](accumulation-soundness.md) §3.10, Theorem 1
there.

**What a proof says.** Only that `σ` was reached by valid transitions
([`business-logic.md`](business-logic.md) §2). Children may have unrelated
histories, and a proof may be a one-child transition or stand over one real
child and a dummy. A proof with no application and dummy children is a
valid proof of nothing.

**The dummy.** An empty slot holds the child whose transcript is zero
(`honest::dummy`): its witness is the child's plan filled at flag zero
from its tape's values at zero elements and zero challenges
(`interp::values_at`), every call made, so its deferred outputs are its
objects' true values at the origin and the claims it owes hold; its
hashes are zero to zero. No sponge runs and nothing is hashed to make
it. The prover steps a group of instances with one input and one scale
as one state, so a dummy's copy of the instance axis costs the χ layers
a template. A child of flag zero whose transcript is not zero is
refused: its hashes are not Keccak's with the constants scaled by zero.

---

## 9. The fixed point

**One artifact.** There is one artifact `S` and one key `K = hash(S)`.
The first proof of a chain is a proof of `S` over dummy children
(§8); every later proof is a proof of `S` verifying the one before it.
`S`'s configuration holds its own verifier's matrices (`V`,
`level.system`, `R` of its own tape) and owes claims on its own objects,
so `S = level(S)`: a fixed point. Every component but the finder takes
`S` as given ([`setup-phase.md`](setup-phase.md)): the setups
(`setup::{ProverSetup, VerifierSetup}`) are built from `S` and its CART
files, and `ProverSetup::prove` proves `S` over proofs of `S`, and does
nothing else.

**A proof over a child under another artifact.** A proof owes a claim on
every deferred call of its child's tape, and that tape's owed folds end
in calls on the grandchild's objects. A child under another artifact
brings its own objects, so its parent's artifact is another again: the
test harness's `chain::proof_in` proves one at a shape its caller states,
and `chain::first` is the deployed proof over the duplex-base workload,
under its own artifact, with its own pins and tamper sweeps. Neither is a
way to reach `S`.

**The first proof.** `S` does not move with the key it is proved under
(§7.4). A chain starts from `S` alone ([`setup-phase.md`](setup-phase.md)):
`S`'s prover setup fills its `K` slots with **the dummy child** — the
child of zero transcript, built for the proof and kept by no setup, one a
group over the group's child shape, consumer and classes, a group's later
slots copying its first (§8, [`family-setup.md`](family-setup.md) §2.2) —
and makes the first proof over them under its family's key (`hash(S)`'s
family of one at the fixed point). No proof under another artifact is made
to start a chain.

**A chain's proofs are of one mode**, the artifact's (§3.9). A dummy is filled at flag zero
(`v_c = 0`): the rows the flag gates need not vanish, and their vector
scalars are their rows blocks', not their runs' outputs.
[`zk-pads.md`](zk-pads.md) §12.6 has the shapes.

### 9.1 The analytic shape finder

`S` is built by keygen at a declared shape, and that shape is searched
for by the finder (`finder`):

```text
finder::keygen::<K>(label: &[u8], app: Arc<AppRows>, declared: &Declared) -> Result<Key<K>, KeygenError>
finder::build::<K>(search, label, app, declared: &Declared) -> Result<Analytic<K>, KeygenError>
finder::find::<K>(label, app, search) -> Declared
finder::keygen_family(spec: &mut FamilySpec, declared: &FamilyDeclared) -> Result<FamilyKey, KeygenError>
finder::build_family(spec: &mut FamilySpec, declared: &FamilyDeclared) -> Result<Walked, KeygenError>
finder::find_family(spec: &mut FamilySpec) -> FamilyDeclared
```

The three one-role functions are the family ones at the family of one
role whose one group is itself (`RoleSpec::<K, M>`, `FamilySpec::with`):
one walk ([`family-setup.md`](family-setup.md) §3.2, §3.5). A family's
roles are built in reverse role order each round, each over the newest
candidate of each of its groups' roles, until every role's artifact
repeats; errors name the role (`KeygenError::{Build, Aux, Pcs, Cycle}`).

`keygen` outputs an artifact and its CART files (`setup::Key`,
[`setup-phase.md`](setup-phase.md) §3.5), and only keygen's cache
(`cache::keygen`, §9.2) calls it. `build` makes `S` (or `S₂`) from shapes
alone: no workload value is hashed, nothing is committed, nothing is
proved. An artifact and everything its parent reads of it are functions
of its filler's *shape* — `honest::ChildShape`, a `Child` less its proof,
`z` and last challenge — so a candidate (`finder::step`) runs a proof's
own code over it: the workload layout (`HashLayout::of` over its filler's
tape), the case (at the declared shape, or searched by `find`), the
relabelling and its settling loop, the declaration
(`setup::with_declaration`), `CompiledShape::derived` (the recording and
the compile), `Artifact`'s emission, `honest::plan`, `honest::views` and the files.
Traced rather than modelled: the verifier tape, its extraction, the
configuration and every digest.

Each candidate derives an artifact over a dummy filler of the candidate
before's shape, with every owed call of the filler **relabelled** onto
the artifact's own object of the same kind (unpack, map, `V`,
`level.system`, `R`, each vector's contraction), its point padded with
zero coordinates or cut to the own object's dims (`relabel`), so every
candidate owes claims only on its own objects. A candidate is over a
list of groups (`finder::Group`), and an object of another role than the
candidate's is relabelled onto that role's filler instead
([`family-setup.md`](family-setup.md) §3.4: a contraction at its place in
that role's newest file and parameters, a group's `level.system` onto the
level's group of its role); `S` is the case of one group of its own role. When a candidate's
artifact equals its filler's, byte for byte, it is `S`: its filler has
tape `S`, so the relabelling is the identity.

**The declared shape** (`finder::Declared`) is what of `S` feeds back
into `S`: its PCS record and the capacities its children's `Aux` is
committed at, one a group (`Declared::capacities`): the last group's
searched, an earlier group's the gap to the next group's block
([`family-setup.md`](family-setup.md) §4). `build` makes candidates at it, the first over a
stand-in committed at the declared PCS (`stand_in_shape`), each over the
one before until one repeats the one before it
([`setup-phase.md`](setup-phase.md) §3.5), and checks that `S` holds the
shape: every
filler's `Aux` within the capacity, and the PCS search over `S`'s
witness at its slot census the declared PCS. Otherwise it refuses with
`KeygenError`. The capacity is recorded in
`S`'s unpack matrix, which is where the setups read it.

**The search** (`finder::find`) walks candidates from keygen's seed
(`BaseSize::KEYGEN_SEED`, the stand-in proof's shape, committed by
`BaseSize::pcs()`): each case searched at its filler's own `Aux`
(`finder::find_case`, the slot count and the PCS), then built at the
widest capacity that keeps that PCS (`finder::widest`), until two
consecutive candidates declare one shape; the shape is returned at a
capacity keygen's builds hold (`finder::held_family`): the found one or,
by bisection of the last capacity of the role a refusal names, a narrower
one, a build that stepped off counted as a refusal; only when no
capacity holds without stepping off, the first tried that holds with it
. Each candidate's capacity is a
function of its PCS, not of its filler's count, so the walk does not
chase that count. `Declared::deployed` pins its result at arities 1
and 2 (`the_deployed_records_are_found`); `cache::keygen` builds there,
and an application's key is searched first.

**The recording is over a proof of the shape whose values are
arbitrary** (`crate::record`, continuing the source recording over a reader of zeros, [`zk-pads.md`](zk-pads.md) §3.5),
with no generator drawn. A relation's nodes do not depend on the values: the reverse pass
([`zk-pads.md`](zk-pads.md) §5.5) reads the shape of the tape, so a
coefficient that is zero on the recorded stream (a message's value, on a
zero stream) is still a node, at value 0. No size depends on data.

**Cross-checked** (`the_analytic_s_is_the_proven_s`, and its `S₂` twin):
`S`'s artifact is, byte for byte, the one the verifier records over real
proofs of the chain (`ChainProof::recorded`); and its own `Aux`, verifier
multiplications and FS blocks are the first proof's; the first proof is
within `finder::Stats::proof_bytes_max`.

**What-ifs.** `find` and `build` take the case's PCS search (a
`SearchOpts`, `finder::dense_search_opts` deployed). The
`#[ignore]`d test `what_if` reads `WHAT_IF_K`, `WHAT_IF_RATE0`,
`WHAT_IF_TARGET` and `WHAT_IF_GRIND`, and prints the declared shape,
`S`, its own `Aux`, verifier multiplications, FS blocks, permutations a
child and the proof's size bound:

```text
WHAT_IF_K=2 cargo test --release -p morps-snark --test fixed_point what_if -- --ignored --nocapture
```

### 9.2 The cache

`cache` keeps keygen's output as files; every setup built from an entry
re-checks it (the proof over `S`'s children records `S` byte for byte).

**Keygen's entry** (`cache::kept`) is `S` under its hash and the CART
files of its objects each under its SHA3-256, in a key directory under
`target/fixed-point-cache` named by the arity and the label
(`cache::keygen`), and for an application by its shape and a digest of its
rows. It holds no proof: keygen makes none, and a chain's
first proof is made over dummy children from `S`'s setup
([`setup-phase.md`](setup-phase.md) §3.3).

**A child** reaches a parent's prover as its proof file (`MORPSP01`)
alone: `ProverSetup::prove_step_files` parses it at its group's role's
mode and rebuilds it over that group's objects ([`proof-format.md`](proof-format.md)
§8, [`family-setup.md`](family-setup.md) §6.3); a proof of another role in
the slot is refused by the parse. Nothing else is
persisted: no `Vec<Constraint>`, no typed proof. Keygen's
entry with a real child's proof file decides from its directory
(`a_reloaded_child_is_the_live_one`).

**The API** (`recursion::cache`):

- `cache::Files` is a directory in memory, its files' bytes by name;
  `cache::{read, write}` move it to and from disk, and nothing else in the
  module does IO. `cache::carts(files)` is the CART files of a child's
  objects, each under its SHA3-256.
- `cache::{kept_family, found_family, keygen_family_in, key_dir}` run a
  family's keygen through a directory, and `cache::{kept, found,
  keygen_in}` are them at the family of one: `kept_family` is keygen's
  entry (`Family::with_carts`); `found_family` validates one (the manifest
  and every role's artifact under its hash, no artifact it does not name,
  and each role's validating setup built and recording its artifact, at
  the role's type through `cache::Validate`); `keygen_family_in` reloads a
  valid entry whose every role proves its application
  (`ProverSetup::proves`), and otherwise runs keygen afresh and writes
  the entry over the directory. `key_dir` names a directory under
  `target/fixed-point-cache` by each role's arity and a digest of each
  role's arity, label, application shape, mode magic, search and groups,
  and with an application a digest of its rows
  ([`family-setup.md`](family-setup.md) §5.2).

---

## 10. Arity `K`

A level of **arity `K`** verifies `K` children of its own shape. `K` is
a constant of the shape, not a mode: `DeployedWorkload<K>` holds
`children: [Child; K]`, `ScShape::arity` is `K`, and a level of arity `K`
cannot take `K − 1` children (an unused slot holds a dummy, §8). `K = 1`
is `S`, `K = 2` is `S₂`, each with its own artifact
(`Statement::arity`; [`verifier-artifact-format.md`](verifier-artifact-format.md)).

### 10.1 The workload

The workload is the `K` children's openings side by side
(`HashLayout::of`, `HashLayout::arity`): `K` copies of one child's
instance axis, the child the top `⌈lg K⌉` bits of the instance index
([`hash-layout.md`](hash-layout.md) §3). So in every class the child is
one clean coordinate at one stride, one child's axis:

- **every tile** (`SC.*`, `PCS.*`, `Path.*`, `Leaf.Hashes`) is one
  child's with a child coordinate on top of its local index, so a
  consumer sees a clean `(…, child)`;
- **the fixed-bytes claims** and the shift are one child's boxes with the
  child as one more axis, and the vectors over the transcript (label,
  framing, the pads) are one vector each, a tensor over every child's
  instances, so each kind keeps one contraction.

`PCS.Sel`'s bit axis is `⌈lg(log n + lg K)⌉` wide.

### 10.2 The stacked witness

The parent commits each child's `Aux` at an aligned block, child `c` at
`c·2^{ν_cells}` cells (`proof::AuxRun`), so the child is one column
bit of the witness. `V`'s bit form is stacked block-diagonally
(`morps_sumcheck::matrix::Stacked`, `I_K ⊗ M` over a low-corner lift): its
extension is the placed matrix at the point with the child coordinates
zero times `Π eq(x_c, y_c)`, so the lincheck makes **one** deferred call
on `V`, at the row child coordinates zero and its own column point, and
multiplies the row's factor in its tape ([`matrix-folding.md`](matrix-folding.md) §13.14). The committed blocks are
stacked the same way, child `c`'s at `c·2^{lg_f}` (`stacked_len`,
`child_block`), and claimed as one tensor. Over two groups each group's
run, views and block sit at a block of their own
([`lowering.md`](lowering.md) §5.3, §5.4).

### 10.3 The batched SC consumer

One run for all `K` children, who share one system, one `level.system`,
one `R` and one row map:

- the Hadamard rows are the children's stacked with the child as the
  **low** `lg K` coordinates of the row index; `τ` gains the child's
  coordinates, the constrained rows' and ties' weight is the same for
  every child, scaled by `eq(τ_c, c)` on child `c`'s rows, and each
  child's vectors have their own stripped riders;
- the shared rounds bind the row bits, carrying the riders and one `ũ`
  stream a child; then `lg K` **child rounds** bind the child and carry
  nothing but the vector riders; every round, shared or child, is a
  `GateRound`;
- the landing sends eight elements, as at one child (§3.3);
- from the landing `(r, r_c)` on, the children are one vector folded at
  `r_c`: the views' claim row is one row of the stacked views at
  `r ‖ v* ‖ r_c`, the short sumcheck runs on `ẑ` folded at `r_c` over
  `R`'s columns with no round more, and its tile, block and stream
  landings are the children's at `r_c`:
  `S + η·Σ_c eq(r_c, c)·ū_c(a)`.

**The child is bound last.** Each stream's landing `ū_c(a)` is the
verifier's own number, and the short sumcheck checks their fold. With
`r_c` drawn before the streams ran, a prover lying about two children's
`U` could choose each round's scalars so that the two errors cancel in
the fold (the zeroizers `ξ_c` differ, so two equations in two unknowns
solve). Drawn after every stream has landed, the fold's coefficients are
fixed after the errors, and a nonzero error survives with probability
`(K − 1)/|F|`.

Each child's opening contraction is gates of its own rows (§2.5), so no
contraction needs a weight of its own per child.

**Children of unequal systems** (groups, `sc::Stack`) are the same run
with a row factor a group, the group the top child coordinate, bound in
the child rounds after every stream has landed, and one short-sumcheck
round more for `R`'s group column: [`stacked-groups.md`](stacked-groups.md)
§13.

### 10.4 The batched query check and steering

**`Path`** is child-agnostic: the steering runs over the query axis
`(q, c)`, one round more.

**`Query`** (`lookup_encode::query` at `QueryDims::lg_k`):

- **each child's column fold is its own stream** at its own committed
  `α_c`, from its own sum `σ_c`, sent (`cols::prove_children`), to its
  own claim on `PCS.Cols`; checked only through their sum, two streams
  with different zeroizers would let one child's error cancel the
  other's;
- the outer phase runs over `(r, c)` from `Σ_c eq(α_c, c)·σ_c` and lands
  on the stacked row;
- the query point gains the child's coordinates, and the query-axis
  sumcheck's summand carries the outer landing's `eq(c*, c)`; the
  position bits' claim is at the child's coordinates too.

The code is evaluated at each position from its bits, so no claim on
the children's Encode matrix leaves.

### 10.5 Base case and validity flags

The public item is the key and the proof's **one** state. The one, the
key and that state are one public block shared by all children (after
the fold at `r_c` it is the same block). Each child has its own flag
`v_c` and its own state `σ_c`, in its own committed block, so each
child's decided rows are gated by its own flag. Trees need not be
balanced: a proof's children may have unrelated histories and any of
them may be a dummy, and an accepted proof implies the tree of accepted
proofs of `S₂` the flags mark (§8).

Keygen and the setup generalize by the arity alone: the finder's iterate
is a proof over `K` copies of one dummy filler, relabelled by one
map; a setup's first proof is over `K` copies of one dummy child, built for
the proof (§8), and the chain's later proofs are over distinct children.

### 10.6 The accumulator at arity `K`

Each child brings the same claims on the same objects, so every route
and cube takes `K` times the streams and still leaves one claim: the
accumulator is `(5, 2)` at `S₂` as at `S`. It would grow if `V` were
stated as `K` lifted calls (one call with the eq factor in the tape is
what keeps it at five), if the fixed-bytes vectors were per child (each
contraction `K` times), or if a child under another artifact took part:
a level over a proof of `S` and the base child is `(8, 7)`
([`lowering.md`](lowering.md) §5.6).

---

## 11. The opening seam

A level's tape records the whole opening, in two halves on one handle:

- **the row half** (`ligero::protocol::verify_row_half`): the λ batch,
  the ring switch and its orbit check, the `r″` projection, the
  `ν + ν_c` rounds (a row round's grind nonce read after its pair), the
  row `ū` and the terminal `μ̃(ξ)·ũ(ξ)`. Its orbit derivation and the eq
  table at `r″` are formulas, the tape's nodes; its one leaf beside the
  duals is `pcs.row_mle` (`ũ(ξ)`, whose context is the proof's `ū`);
- **the query half** (`verify_query_half`): the nonce and the query
  squeezes, then one **query set** (`morps_core::query`,
  [`query-sets.md`](query-sets.md) §4): its root the cap's reads, its
  positions the squeezes, its grinds and nonces, the opened columns,
  salts and paths as advice, the salted leaves up their paths to the cap,
  and the columns folded at `α` against `pcs.encode` at `ū`. A set draws
  no challenge and makes no node, so the dataflow a parent extracts is
  the row half's alone.

The advice is the proof's trailer in squeeze order with repeats; the
trailer holds the distinct columns once, ascending, and the reader
expands it when the set opens it
(`morps_core::query::Opened::advice`).

**The batch on the tape.** The opening's batch is the pure-pad level's
five application constraints ([`zk-pads.md`](zk-pads.md) §5.6,
`morps-snark/src/pads/batch.rs`, `opening_batch`): the evaluation claim (its point the
lincheck's, its value `x_e` as sent, its pad at coefficient one), one
block claim a statement claim, the system's `K₁` and `K₂`, and the
hidden half. `K₁` and `K₂` are the batch's only row cells, stated in the
tape's relations section (`trace::Relation`,
`docs/verifier-artifact-format.md` §5); the contraction's nodes contract
them at `(y, α, ξ)`.

**In a recursion** a native verifier answers `pcs.row_mle` itself; a
parent takes it as the child's parent scalar `U`, proved by the `ũ` term
(§3.5), and writes the contraction's nodes out as gates (§2.5). The query set
makes no row, gate or committed cell in the parent's extraction
(`wiring::padded::views`) or in the compile; a parent checks
them with the query consumer and the steering over the child's tiles
(`consumer::{Query, Path}`), each one engine call, composed by the plan
(`morps_snark::recursion::lower::of`): read off the child's query set
(`QuerySet`), the query set's step (its lookup of the cap entry, the
code's rows at the positions, its fold and the two comparisons, which
share the set's query point) then the path's (the steering), each at the dimensions the set
gives; the deployed list is
that, then the SC consumer (`lower::lower`). A cap at the leaves, a one-level path and
dimensions the query engine refuses are setup errors (`LowerError`). The
one element the tape reads
under two meanings — `x_e` as sent — is read by its constant (§2.6).

**The schedule.** The opening has a row half and a query half (the
nonce, then the query squeezes), and a level's tape ends on both, the
query half recorded as a query set, so the child's transcript image is
its tape's own (`absorb::place` over `Tape::transcript`). The parent's layout is read off that
tape (`HashLayout::of`): the hash classes from the set's leaves and
paths, and `PCS.Row`, `PCS.Sel` and `PCS.Caps` from the items the set
reads, placed on the image (`region::layout::Run`); each of its zero
claims (`QuerySet::zeros`) — the nonces' high halves, the grind bits, the
row rounds' among them — is a zero claim of the parent's fixed bytes ([`hash-function.md`](hash-function.md) §5.1). The
parent's hashes of the child's leaves and path nodes are the ones the
child's own verifying run over its proof made, the run its witness is
filled from (`honest::ChildRun`): the parent runs none of it again.

---

## 12. Why the messages are the statement

Every message block is a function of the committed table:
`msg_j = X_j ⊕ perm(X_{j−1})`. So a claim that links a block to its
message is **self-satisfying**: given any committed table, read the
message off by that identity and every link claim holds. A link claim
says nothing about *what* was hashed; only a statement about the
messages does, which is why the messages cannot be moved onto a
commitment that already determines them.

Under recursion the public data splits three ways:

1. **fixed by the shape** — class and block counts, labels, matrix
   content hashes, round constants: constants of the circuit, bound by
   the verifier key;
2. **per proof and public** — the key and state, and nothing else
   (§7);
3. **per proof and not public** — the child's body: its transcript, its
   Merkle nodes and leaves, its cap. The parent's statement says a
   verifying child exists; these are its witness.

What binds the third kind is not a public term but the SC consumer: the
child's verifier reads its challenges and messages as the `SC.Challenges`
and `SC.Messages` tiles of the parent's table, its query consumer reads
the cap, row and columns as `PCS.*` tiles, and the steering reads the
paths as `Path.*` tiles — one Keccak table, so the Fiat–Shamir transcript the
child's verifier replays is the one the parent proved.
