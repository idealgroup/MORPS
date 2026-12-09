# One `V` and one `R` across groups

**Status: built.** §13 is the build as it is, where it differs
from §1–§10 and what it measured; §1–§12 are the proposal as agreed. A
level over two groups
([`lowering.md`](lowering.md) §5) runs one `System` step a group and
declares `V_g`, `R_g` and `level.system_g` for each: eight own claims at
two groups. This proposal makes the views and the rest **one object each**
across groups: the level declares the unpack matrix, the map, `V`, `R`
and `level.system_g` a group, six own claims at two.

Statements marked *read* are from the code at the time of writing;
*reasoned* ones are arguments not yet run; *estimate* numbers are not
counted from a schedule.

## 0. In brief

- **Verdict: it works, as one stacked run, not as two runs in lockstep.**
  The groups' children are the children of one `System` step whose
  systems differ: the batched run of `K` children
  ([`recursion.md`](recursion.md) §10.3) generalized to children of
  unequal shapes, the group the top child coordinate, bound last.
- **No new protocol, three generalizations.** The run is today's
  zerocheck over a bigger, block-diagonal system. What is new in the code:
  the Hadamard weight per child (`Mu` is a product today), rows of unequal
  count zero-padded inside the stacked index, and one more round in the
  short sumcheck for the group's column coordinate.
- **Lockstep** (two runs, one challenge a round, the claims merged at a
  last group challenge) is also sound, but it needs a multi-run walker,
  sends both runs' round messages, two landings and two short sumchecks,
  and still needs the stacked objects. It is dominated (§6).
- **What it buys at the stage-1 test shape** (*estimate*, §7): about 45–55
  fewer FS blocks, about 120–150 less own `Aux`, about 90 fewer stream
  elements (about 1.4 KB), and an accumulator of `(6, 7)` in place of
  `(8, 7)`. A parent carries two fewer foreign claims (`V` 48 scalars, `R`
  39, *measured*).

## 1. The stacked index

Group `g` has `K_g` children, `ν_g` row bits (`ScShape::nu`, which counts
an application's half) and a column cube of `n_g` bits for `R`
(`RestShape::nu_cols`). The stacked run is over

$$ (j, c, g), \qquad j < 2^{\nu}, \quad c < 2^{\kappa}, \quad g < 2^{\gamma}, $$

with $$ \nu = \max_g \nu_g $$, $$ \kappa = \max_g \lceil \log_2 K_g \rceil $$
and $$ \gamma = \lceil \log_2 G \rceil $$. Group `g`'s child `c` fills its
own rows `j < 2^{ν_g}`; every row above, and every child slot past `K_g`,
is zero in all three views. The child and the group are the low
coordinates of the stored index, as the child is today (`hadamard::Prover`,
row `(j, c)` at `(j ≪ lg K) | c`, *read*), and both are bound after the
row bits.

At one group `γ = 0` and the index is today's.

## 2. The run, phase by phase (A)

The phases are `sc::prove` / `sc::check`'s (*read*). "Shared" means one
value for the whole stacked run.

| phase | today | stacked | challenge |
| --- | --- | --- | --- |
| `τ` | `ν + lg K` challenges before any message | `ν + κ + γ`: the row bits, then the child and the group coordinates | shared; drawn first, as now |
| `τ_tie` | `lg_tie` squeezed coordinates | the widest group's `lg_tie_g` coordinates, each group's ties over its own prefix | shared; a tie batch a group, separated by `eq(τ_g, g)` |
| shared rounds | `ν` `GateRound`s, top row bit first; riders' scalars; `ũ` on the first `ν_c` rounds; vector pairs | `ν` rounds; group `g`'s live coordinates are its low `ν_g`, bound in the last `ν_g` rounds, so its `ũ` streams ride rounds `ν − ν_g … ν − ν_g + ν_{c,g}` and its vector riders every round | one a round |
| child rounds | `lg K` rounds, vector pairs only | `κ` rounds, then `γ` group rounds, vector pairs only | one a round; the group coordinate after every `ũ` stream has landed |
| landing | eight elements (nine with a transition weight) | eight, at `(r, r_c, r_g)` | — |
| view rounds | two rounds, riders only | the same two | shared |
| `η` | one challenge | one challenge | shared |
| short sumcheck | `n` rounds over `R`'s columns, `ẑ` folded at `r_c` | `max_g n_g + γ` rounds over the stacked columns (§4) | one a round |
| tiles | four values (seven with an application) | four a group | — |

**What stays per child or per group.** Every committed value: the blocks,
the zeroizers `ξ_c` of each child's `ũ` stream, the fold `α` the query
steps read, the vector scalars. Every stream: one `ũ` stream a child, one
stripped rider a vector a child, one rider a claim. The constrained rows'
count `n_{c,g}`, the tie matrix and the row map: per group.

**No challenge must stay per run** (*reasoned*). `τ` and `λ` weight a
zerocheck over the stacked vector; `η` combines the short sumcheck's
terms; the round challenges bind one sum. The one ordering obligation
that is not already in today's run: the group coordinate is drawn after
every `ũ` stream of every group has landed, the argument of
[`recursion.md`](recursion.md) §10.3 ("the child is bound last") with the
group as a child.

**The weight is no longer a product.** Today
$$ \mu(j, c) = \mathrm{eq}(\tau_c, c)\,\mu_{\mathrm{rows}}(j) $$
(`hadamard::Mu { rows, children }`, *read*), because the children share
one system. Stacked,

$$ \mu(j, c, g) = \mathrm{eq}(\tau_{cg}, (c, g))\,\big(\mathrm{eq}(\tau_j, j)\,[\,j < n_{c,g}\,] + \textstyle\sum_t \mathrm{eq}(\tau_{\mathrm{tie}}, t)\, M_{\mathrm{tie},g}[t, j]\big) , $$

a row factor per group. The verifier's closed form at the landing is
$$ \sum_g \mathrm{eq}(\tau_{cg}, \cdot)\,\mathrm{eq}(r_{cg}, \cdot)\,(\mathrm{prefix}_g + \omega_{M,g}) $$,
one `prefix_eq` a group (about `3ν` products each, *read* in
`hadamard::prefix_eq`); `ω_M` is a share the short sumcheck proves (§4).
The landing relations keep their degree: `P + A·B = 0` at the stacked
point, and `σ + (weight)(P + C) = 0`.

## 3. The merged `V` claim (B)

**The object.** One matrix over the stacked rows and the `Aux` run:

$$ V(x \Vert x_{cg},\, y \Vert y_{cg}) = \sum_{g} \mathrm{eq}(x_g, g)\,\mathrm{eq}(y_g, g)\,\big(I_{K_g} \otimes \tilde V_g\big)(x \Vert x_c,\, y \Vert y_c) , $$

`Ṽ_g` group `g`'s views' bit form with its rows re-indexed into the
`2 + ν` row bits (zero rows between `ν_g` and `ν`, below the two view
bits) and its columns into the widest group's `7 + nu_cells` bits. One CART
file holds it (`Sum` of `Kron`s of an `Outer` over the group bit and the
re-indexed `Csr`, or one `Csr` of all entries, `docs/cart-format.md`
§5.2–§5.4, *read*): one digest, one `level.matrix_mle` call.

**The point.** The run leaves one claim row at
$$ r \Vert v^{*} \Vert r_c \Vert r_g $$
in host order (`sc::host_order`: the row bits top first, the two view
bits, then the child and group coordinates as `matrix::Stacked` places
the child, *read*). Its value is the landing's
`[A + sh_A, B + sh_B, C + sh_C, 0]`, as today.

**The columns.** For the group coordinate to be a column bit, group `g`'s
`Aux` block sits at cell `g · K_max · 2^{nu_cells_max}`: the `Aux` run
becomes a stack, the last group's last child at its capacity. The views
are then at the low corner of the level's columns (`Placed::Master`), and
the column half is the lincheck's own point, nothing more. **`Placed::Offset`
is not needed** for the views. It may stay for a later use or be deleted
(decision 3).

At the stage-1 test shape the run is the one stage 1 committed: `S` at
cell 0, `B` at 8,192 = `2^{13}` (*measured* `Aux` 12,186 cells).

## 4. The merged `R` claim and the one short sumcheck (C)

**The object.** As `V`, over the rows `(r, v*, r_c, r_g)` and stacked
columns $$ (s, s_g) $$: group `g`'s column cube (`RestShape`: bits, then
its `Msg`, `Ch`, committed, public and tie blocks) zero-padded to
$$ n = \max_g n_g $$ in its low element coordinates, the group a top
column coordinate.

**The sum.** With $$ S = \sum_v \mathrm{eq}(v^{*}, v)\,\mathrm{rest}_v(r, r_c, r_g) $$
the landing's shares, the one short sumcheck proves

$$ S + \eta\,U + \eta^{2} E \;=\; \sum_{s,\, s_g} \Big( \tilde R(r \Vert v^{*} \Vert r_{cg},\, s \Vert s_g) + \eta\, w_u(s, s_g) \Big)\, \hat z(s, s_g) , $$

$$ U = \sum_{c, g} \mathrm{eq}(r_{cg}, (c, g))\, \bar u_{c,g}(a_{c,g}), \qquad w_u(s, s_g) = \sum_g \mathrm{eq}(s_g, g)\, \mathrm{eq}(r_g, g)\, w_{u,g}(s), $$

each `w_{u,g}` group `g`'s row weight (`sc::u_weight`, *read*), each
stream landing `a_{c,g}` its own truncation of `r`.

**The rounds.** `n + γ` rounds, the group coordinate bound first among the
elements (the order `sc::short_order` uses, top first). One round more
than the widest group's, where `K` children of one system need none
(§10.3: there `R` is shared, so `ẑ` folds at `r_c` before the sum). Here
`R_g` differ, so the group coordinate must be summed for `R` to be one
leaf at the landing.

**The landings.** At $$ (s, s_g) $$:

| value | point | how many |
| --- | --- | --- |
| `R̃` | `r ‖ v* ‖ r_cg × s ‖ s_g` | one leaf call, the level's outgoing claim on `R` |
| `t_msg`, `t_ch` | group `g`'s `SC.Messages` / `SC.Challenges` at `s` truncated to its bits and elements, and its child coordinates | one each a group |
| `t_link` | its `SC.Accs` / `SC.Digests` at `link_point` of its truncation | one a group |
| `φ` | its committed block at `s_e[..lg_f,g]` and `r_c` | one a group; one block claim on the stacked statement block at `(s_e, r_c, s_g)` when the block windows sit on the group bit (§5) |
| `ẑ(s, s_g)` | the verifier's: $$ \sum_g \mathrm{eq}(s_g, g)\, \hat z_g(s_{<n_g})\, \mathrm{eq}(s_{\ge n_g}, 0) $$ | each `ẑ_g` by `sc::short_value` over its own blocks |

The relation at the landing is today's, summed over groups: `σ_s` equals
the weight at `(s, s_g)` times `ẑ(s, s_g)`, and every claim on `R` lands
on `R̃`.

## 5. The rest of the level

- **The committed block**: group `g`'s window at `g · 2^{w_max}`, the group
  coordinate its bit. One block claim, as `K` children's are one tensor
  today (`ScShape::stacked_len`, `child_block`, *read*). At the test shape
  stage 1's windows already sit there (`S` 212 cells in 256, `B` at 256,
  *measured*).
- **Numbering (M1)**: unpack 0, map 1, `V` 2, `level.system_g` at `3 + g`,
  `R` at `3 + G`. At one group `(2, 3, 4)`, as today, so no key moves.
- **Routes (M2)**: `V` hosted on the one run's rows; `R` on its rounds and
  short sumcheck (`Absorb::Short`, one again); `level.system_g` by fold
  `g`. `Route::group` goes (§8).
- **Query and Path steps** stay one a group; each reads its own children's
  `α` off their windows of the block.
- **The scale** (`Live::stacked`) and the hash layout are stage 1's.

## 6. Two formulations of the engine (F)

| | stacked run | lockstep |
| --- | --- | --- |
| shape | one `ScShape` over children of unequal systems | two `ScShape`s, one schedule |
| walker | today's `phased_sum_rounds` for both sumchecks | a new walker for several running sums under one challenge a round, as `fold::check_grouped` is for folds |
| Hadamard engine | `Mu` a row factor per child; per-child live prefix (the application's `halves` precedent) | unchanged |
| `sc.rs` | per-child fields where it has per-shape ones (plan, widths, `n_c`, ties, row map, `RestShape`) | prove and check split into per-round steps for both runs |
| messages a Hadamard round | one `GateRound` | one per live run |
| landings | one (8) | two (16), then a merge |
| short sumcheck | one, `n + γ` rounds | two in lockstep, then a merge at a group point |
| merge | none: one run lands on one point | a claim on `V` at `(r, v*, r_g)` with value $$ \sum_g \mathrm{eq}(r_g, g)\, c_g\, \pi_g $$ (`π_g` the padding factor $$ \prod_{i \in [\nu_g, \nu)} (1 + r_i) $$), and the same for `R` at `x_g = y_g = r_g` |
| no sumcheck trait | untouched | pulls toward one: a walker over "a run that sends and binds" |

**The stacked run is the smaller and the sounder change** (*reasoned*).
It adds no walker and no merge argument, sends fewer elements, and its
soundness is today's argument for a bigger constraint system (§9). It is
one prover and one verifier (AGENTS.md §2): one group is the case `γ = 0`.

## 7. What it buys, at the stage-1 test shape (G)

Stage 1's two-group level (*measured*): 1,103 FS blocks, own `Aux` 6,835,
proof 96,376 B, stream 56,704 B, accumulator `(8, 7)`. By segment, blocks
/ `Aux`: Sc rounds 78 / 45, short sumcheck 44 / 338, statement folds 60 /
2, lincheck 23 / 762. The single-group runs: `S` 41 / 24 and 22 / 184;
over `B` alone 38 / 21 and 22 / 189.

| item | stage 1 | stacked | basis |
| --- | --- | --- | --- |
| Sc rounds, blocks | 78 | 50–60 | *estimate*: the rounds are the widest group's plus `γ = 1`; each round carries both groups' riders, vector pairs and `ũ` scalars but one `GateRound`, `⌈k/6⌉` blocks a round (`fold::round_blocks`); one landing instead of two |
| Sc rounds, `Aux` | 45 | 30–35 | *estimate*: one landing's relations, two `prefix_eq`s |
| short sumcheck, blocks | 44 | 23–26 | *estimate*: `n + 1` rounds of one `RoundPair` and the riders, plus eight tile values |
| short sumcheck, `Aux` | 338 | 310–330 | *estimate*: `short_value` and `u_weight` stay a group; `R` is one deferred call either way |
| lincheck, `Aux` | 762 | 650–700 | *estimate*: one claim row fewer (three to two: unpack and `V`); `S` alone is 641 with two |
| statement folds | 60 | 60 | *counted*: the same folds (two `level.system`s, the same cubes) |
| block claims | 2 | 1 | *counted* (§5) |
| FS blocks | 1,103 | 1,050–1,060 | the sum of the rows above |
| own `Aux` | 6,835 | 6,690–6,720 | the sum of the rows above |
| stream elements | 3,544 | about 3,450 | *estimate*: about 3 × 15 `GateRound` elements, 8 landing elements and about 2 × 20 short-round elements fewer, plus 3 and 2 for the two new rounds |
| accumulator | `(8, 7)` | `(6, 7)` | *counted*: the owed side does not change here, since `V_S` and `unpack_S` cube for dims either way |

What it costs: one Hadamard round (a `GateRound` and the vector pairs),
one short round (a `RoundPair` and the riders), a group's share of the
merged weight (a few products), and the padding in the prover's tables,
stored to each child's live prefix as an application's half is today
(*reasoned*: no new pass over zeros).

These are estimates on purpose: step 1 of §11 counts them from the
schedule before anything is built (`docs/prover-cost.md`).

## 8. Joins (E)

With one `V` and one `R`, a child's owed claim on either joins whichever
group's child brings it, provided its call is the level's own: the same
digest (the stacked file) and the same param (`V` at the level's master
dims, `R` at its own cubes). That happens at a fixed point of a family
whose parent declares the same stacked objects, for example an `A` child
of `A`. The group restriction of stage 1 (`Route::group`, needed because
each group's run took only its own block's claims) goes: one run reads
every child's block, so its joins index the one owed list.
`level.system_g` stays a fold a group and takes any group's claims, as in
stage 1.

**When a child's claim on `R` or `V` joins, and when it folds apart**
(as built). A claim joins the stacked object only if its call is the
level's own: the stacked file's digest at the level's dims. A child that
is a proof of a one-group artifact owes its claims on that artifact's own
`R` and `V`, which are not the stacked objects, so they fold in cubes of
their own: at the test shape group 0's child, a proof of `S`, owes a claim
on `R_S`, which stage 1 joined only because its `R_0` happened to be
`R_S`. That is the eighth owed object of the measured `(6, 8)`, a
property of the test shape, not of stacking. At a fixed point of a
two-group artifact the child is a proof of that artifact and owes claims
on its parent's own stacked `R` and `V`, the same objects, and they join.
**Not checked:** that join; no two-group fixed point exists.

## 9. Soundness (D)

| what | must hold | why it holds |
| --- | --- | --- |
| the zerocheck | a nonzero constrained row or tie of any child of any group fails except with small probability | the stacked `z` (every child's block, every `Aux`) is committed before `τ`; the stacked constrained rows give a nonzero multilinear that vanishes at `τ` with probability at most $$ (\nu + \kappa + \gamma)/\lvert F \rvert $$ (§3.8 of `recursion.md`, the system block-diagonal). A false tie in group `g` survives `λ` with $$ (2^{\mathrm{lg\_tie}_g} - 1)/\lvert F \rvert $$, and the groups' batches are separated by the `τ` weight on the group coordinate (*reasoned*) |
| `n_c < 2^ν` | no constant row value cancels against a tie batch | per group: $$ n_{c,g} < 2^{\nu_g} $$, `ScShape::of`'s refusal, kept per group; padded rows are zero rows of the views, not constrained rows |
| the rounds | every challenge after all of its round's messages | one run, one walker, as today: $$ 3(\nu + \kappa + \gamma)/\lvert F \rvert $$ |
| the `ũ` streams | no two children's `U` errors cancel | the child and group coordinates are drawn after every stream of every group has landed, so the fold's coefficients are fixed after the errors; a nonzero error survives with $$ (K_{\mathrm{tot}} - 1)/\lvert F \rvert $$ (§10.3's argument over all children) |
| the short sumcheck | its landing implies the stacked `R` relation | degree 2, `n + γ` rounds; `ẑ` at the landing is each group's committed or sent values under public eq factors |
| the block | `φ` is the stacked block's MLE | one tensor over the windows on the group bit (stage 1's §5.3 identity, at a group bit) |
| zero knowledge | nothing sent in the clear; no product of two hidden values outside a checked relation; no pad reused | every message goes through the sink with its own pad as today; the stacked run sends fewer messages, each its own; the only products are `P = A·B`, sent and checked, and the weight terms, public (*reasoned*) |

For lockstep the folds' argument covers the shared challenges
(`recursion.md` §5 "Soundness": each run's challenge is independent of its
own messages), and the merges need the group challenge drawn after both
landings and both short-sumcheck landings, an error of `1/|F|` for `V`'s
linear merge and `2/|F|` for `R`'s at `x_g = y_g` (*reasoned*). It is sound
too; §6 is why it is not proposed.

## 10. Applications and modes

- **An application** (`AppRows`) is group 0's
  ([`business-logic.md`](business-logic.md) §5.4, G8): its rows are the high half of group 0's rows, held once for group
  0's children beside the other groups' rows
  (`hadamard::Prover::stacked` with a high half); its weight terms carry
  group 0's `eq(τ_g, 0)` and `eq(r_g, 0)`; each group has its own
  `App.ChildState` tile, read in slot order. `Stack::of` refuses an
  application on another group, or a group whose rows reach group 0's
  application base.
- **A child of another mode** enters only through its plan and fill,
  which read its tape (`lowering.md` §5.7): the stacked run reads each
  child's plan, and its groups may be of different modes
  ([`mixed-modes.md`](mixed-modes.md)).

## 11. Plan (H)

| step | change | tests | lines (*estimate*) |
| --- | --- | --- | --- |
| 1 | count the schedule: blocks, elements and `Aux` of the stacked run at the test shape, from the shapes, before building | a counting test against §7 | 60 |
| 2 | `hadamard::Mu` a row factor per child; per-child live prefix | the engine's tests at one shape unchanged; a two-system case against a dense reference | 80 |
| 3 | `ScShape` over children of unequal systems: per-child plan, widths, `n_c`, ties, row map, `RestShape`; the stacked index; the group rounds; one landing | `sc_consumer` tests unchanged at one shape; a two-system run honest and swept | 350 |
| 4 | the short sumcheck's group round, per-group tile and block landings | as step 3 | 120 |
| 5 | the stacked `V` and `R` files (one `Csr` each, re-indexed), their digests, `ViewsBits` over them | the files equal their parts' blocks entry by entry | 100 |
| 6 | the level: one `System` step over the groups, the numbering of §5, the `Aux` run and the block windows on the group bit, `Route::group` gone; stage 1's per-group `System` steps deleted | every pin at one group unchanged; the two-group test at `(6, 7)`, its census pinned again (it moves) | 150, about −200 |
| 7 | docs: `lowering.md` §5, `recursion.md` §10 | docs-guard | — |

About +860 and −200 lines of Rust, *estimate*. At one group every changed
function computes today's values in today's order (`γ = 0`, one row
factor, `n + 0` short rounds), which the pins prove.

## 12. Not settled (at the proposal)

- **The per-round counts** in §7 are estimates: the riders' and vector
  pairs' scalars a round per group are not read off a schedule here.
- **The Hadamard prover's cost** with per-child row factors: the round
  kernel (`kernels::round_sums`) takes one weight table for every child
  today (*read*); a weight a child means one table a child, and its
  memory is not measured.
- **The `V` file's row re-indexing** puts zero rows between a group's row
  bits and the two view bits. Whether `ViewsBits` and the lincheck's row
  faces (`RowFaces`) handle that layout without a copy is not checked.
- **The family's counts**: with stacking, `A` declares one `V` and one `R`
  over its two groups and `P` its own over one, so the family's objects
  are unchanged in number; that a
  child's claims join them at a family fixed point needs the family's dims
  equal, which is not checked.
- **Arity above one in a group**: the stacked index allows it; no test
  shape has one.

## 13. As built

**Where it lives.** `morps_sumcheck::hadamard::Prover::stacked` (a row
factor and live prefix a group); `morps_snark::recursion::sc::Stack` and
`sc::{prove, check}` over it; `consumer::{ScStep, StackedMats}`;
`cart::stacked_artifact`; `matrix::Stacked::of_blocks` (distinct blocks,
their faces combined); `lower::Matrices` (V 2, `level.system_g` 3 + g,
R 3 + G); `proof::{AuxRun, ScBits}`. Stage 1's per-group `System` steps,
`Absorb::Short(g)`, `Route::group` and `Placed::Offset` (its codec tag 2,
hosting check and tests) are deleted.

**Where it differs from §1–§10, and the obligation of §9 each touches:**

- **One block claim a group**, not one on the stacked block: a block
  claim's value must be one sent element (`pads::shape::record_source`).
  Each is group `g`'s window `g·2^w` with its bits above as constants
  (`lowering.md` §5.3), its value the `φ_g` the group's tiles send.
  §9's block row holds per window, as at stage 1.
- **`R`'s group coordinate is in its columns only.** `R` is
  $$ R(x, y \Vert y_g) = \sum_g \mathrm{eq}(y_g, g)\, R_g(x, y) $$
  with `R_g`'s rows at the widest group's row bits, and the short
  sumcheck's vector is
  $$ \hat z(s, s_g) = \sum_g \mathrm{eq}(s_g, g)\, \mathrm{eq}(r_g, g)\, \hat z_g(s) , $$
  the weight `eq(r_g, g)` public. The landing's shares are `R` against
  the children's elements folded at `eq(r_{cg}, ·)`, so the claimed sum is
  §4's; `R`'s riders ride the shared and view rounds as at one group.
- **Each group's tie block in `ẑ` carries `eq(τ_g, g)`**, and the landing
  sends one tie share. Then the share is
  $$ \textstyle\sum_g \mathrm{eq}(r_g, g)\, \mathrm{eq}(\tau_g, g)\, \omega_g(r) $$
  and the landing weight is
  $$ E_c\big(\textstyle\sum_g \mathrm{eq}(\tau_g, g)\, \mathrm{eq}(r_g, g)\, \mathrm{prefix}_g + \mathrm{share}_3\big) , $$
  which is `μ`'s at the landing: group `g`'s row factor is
  `eq(τ_g, g)·prefix_g + vm_g`, `vm_g` its ties' view at its scaled tie
  block. *Why `eq(τ_g, g)` separates the groups' tie batches:* the
  zerocheck's vector is the stacked rows' and ties' values, and `τ`'s
  group coordinates weigh group `g`'s whole batch, rows and ties alike,
  by `eq(τ_g, g)`. A false tie of group `g` is a nonzero entry of a
  multilinear in `(τ_j, τ_c, τ_g, λ)` that `λ` fixes inside its group
  (`(2^{lg_tie_g} − 1)/|F|`) and `τ_g` keeps apart from the other
  group's, so the two batches cannot cancel except with the zerocheck's
  `(ν + κ + γ)/|F|`. No share is sent a group.
- **The `ũ` streams ride each group's first `ν_{c,g}` shared rounds**
  (start-aligned), their landings `a_g` the top `ν_{c,g}` coordinates of
  `r`. *Obligation:* no two children's `U` errors cancel. `U` is
  `Σ eq(r_{cg}, (c, g))·ū_{c,g}(a_g)`; every stream lands within the
  shared rounds and `r_{cg}` is drawn in the child and group rounds after
  them, so the fold's coefficients are fixed after every error, as §9
  states; where a stream rides does not reach it.
- **One child a group past one group**: `V`'s group coordinate sits above
  the child's (`sc::Stack::of` refuses otherwise). The group is the top
  child coordinate of the run's index, bound first of the child rounds.
- **Faces**: a stacked level's `V` and `R` faces come from
  `Below::Groups(_, Some(stacked))`; `V`'s claim row's face is its
  blocks' faces at `eq(x_g, g)`.
- **`V`'s claim rows** as the level hosts them are the host order and the
  group's rows (`ScStep::claim_order`); no rider rides the group's.

**Measured at the test shape** (check-release, the level's
`a_level_of_two_groups_verifies_and_is_decided`; the estimates of §7
beside):

| item | stage 1 | stacked | §7 estimate |
| --- | --- | --- | --- |
| FS blocks | 1,103 | 1,067 | 1,050–1,060 |
| own `Aux` | 6,835 | 6,604 | 6,690–6,720 |
| verifier muls | 9,219 | 8,932 | — |
| proof B | 96,376 | 95,176 | — |
| stream B | 56,704 | 55,504 | about 55,200 |
| Sc rounds, blocks / `Aux` | 78 / 45 | 52 / 30 | 50–60 / 30–35 |
| short sumcheck, blocks / `Aux` | 44 / 338 | 24 / 285 | 23–26 / 310–330 |
| statement folds, blocks | 60 | 70 | 60 |
| lincheck `Aux` | 762 | 732 | 650–700 |
| block claims | 2 | 2 | 1 |
| accumulator | `(8, 7)` | `(6, 8)` | `(6, 7)` |

The statement folds take ten blocks more and the accumulator one owed
object more than §7: the claim on `R_S` folds apart (§8). Committed
cells and `D` are stage 1's (the `Aux` run is 12,186 cells, `B` at
8,192, the windows at 0 and 256): the layout of §3 and §5 costs no
padding here. The prover past one group holds the stacked `V` and `R`
(`StackedMats`, 2,985,880 B by the process meter) and a child's element
vector on `R`'s stacked columns (`2^{n_e + γ}` elements, 524,288 B); the
level's step peak is 10.9 MiB above its start, stage 1's 11.1.

**Evidence.** The two-group level verifies natively, records the
artifact its shape derives, is decided from files and refuses its
sampled tamper sweep. `fixed_point::the_stacked_run_refuses_a_lie_in_either_group`
runs the `System` step alone over the two groups and refuses, over the
whole verdict: a pair of lies on the two groups' `U` and on their
streams' first scalars that would cancel at a group coordinate drawn
early; the smaller group's deferred output, cell point and an `Aux` cell
of its rows; and every message of the run moved by a dishonest prover.
The engine's dense reference (`hadamard`'s
`groups_of_unequal_systems_are_the_stacked_dense_run`, `matrix::stack`'s
`distinct_blocks_are_their_dense_block_diagonal`) checks the two new
engines. At one group no pin moved.

**Not checked:** a join on the stacked `V` or `R` at a two-group fixed
point (§8); a group of several children beside another; the Python
mirror, which knows no stacked run.

