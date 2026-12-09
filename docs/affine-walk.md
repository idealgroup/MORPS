# The affine walk

**Status:** design, built. The walk
(`morps-cart/src/affine/walk.rs`) is the one evaluator of an `Affine`
node's extension, traced and native: the CART node, a stack's blocks and
the Keccak region's accessors and pairs (`morps_iop::keccak::region`). The
walk's exploration is kept once as the node's transition table, which a
traced evaluation and the field's both read (§2.9). Nothing is
serialised, and the prover key holds no plan.

**Scope.** Evaluating an `Affine` node's multilinear extension straight
from its description: the algorithm and its canonical order, the bounds
a reader enforces, and the parent's cost model.

## 1. The object

An `Affine` node is a box of fields and one or two affine maps into flat
indices; its matrix has a one at `(a(x), b(x))` for every `x` in the box.
The node, its words and its pins are [`cart-format.md`](cart-format.md)
§5.2; the argument that a read-once program evaluates its extension is
[`hash-layout.md`](hash-layout.md) §7.2. The value computed is

$$ \widetilde M(r, c) = \sum_{x \in \text{box}} \mathrm{eq}\big(r, a(x)\big)\,\mathrm{eq}\big(c, b(x)\big) $$

with `eq(p, 0) = 1 + p` and `eq(p, 1) = p` per coordinate. This document
fixes how the sum is computed, and so which products are formed and in
which order: the walk explores the states while it evaluates.

## 2. The algorithm

Everything in this section is a function of the node's words alone. Where
an order is stated it is part of the definition: two implementations form
the same products with the same operands in the same order (§2.8).

### 2.1 Two sides, and the bits read

The walk has two sides, side 0 with point `r` and side 1 with point `c`. A
`Pair` gives them directly. A `Map` is the pair of its map (side 0) against
the box's own local index (side 1): the same fields with
`stride_f = 2^{base_f}`, `base_f` the sum of the earlier fields' `lg`,
offset zero, `bits = Σ lg`.

Per side `s` and field `f`, `stride = odd · 2^t` with `odd` odd; bit `j` of
field `f` **lands** at position `t_{s,f} + j` of side `s`. Field `f` has
`e_f` bits read:

$$ e_f = \begin{cases} \mathrm{bitlen}(\mathrm{extent}_f - 1) & \text{a Pair} \\ \max\big(\mathrm{bitlen}(\mathrm{extent}_f - 1),\ \min(\mathrm{lg}_f,\ \mathrm{bits}_0 - t_{0,f})\big) & \text{a Map.} \end{cases} $$

A Map reads its whole padded axis as far as it lands inside the index: a
bit above the extent is pruned to zero at once (§2.5), and its `1 + ρ`
factor is then formed at its own position rather than at the end.

### 2.2 Barriers and registers

Position `q` of a side is a **barrier** when nothing landing below it can
carry into it:

$$ (\mathrm{off} \bmod 2^q) + \sum_f \mathrm{stride}_f \cdot \min\!\big(\mathrm{extent}_f - 1,\ 2^{\max(0,\, q - t_f)} - 1\big) < 2^q , $$

and position 0 always is. Barriers cut a side's positions into
**registers**, each from a barrier up to the next, numbered side 0 first
and each side from position 0 upward. A register holds a **pending value**:
the part of the index, from its cursor up, that the bits read and the
offset bits emitted so far determine. It is zero at the register's end.

A register is **free** when no read bit lands in it (offset-only
positions). A side is **direct** when every read bit lands in a
one-position register.

### 2.3 The schedule

The **reads** are the bits `(f, j)`, `j < e_f`, sorted by `(key, f, j)`:

$$ \mathrm{key}(f, j) = \lambda(f, j) - [\,\mathrm{extent}_f - \mathrm{lo}_f \le 16\,]\cdot j, \qquad \lambda(f,j) = \begin{cases} t_{1,f} + j & \text{side 0 direct, side 1 not} \\ \min_s (t_{s,f} + j) & \text{neither side direct} \\ t_{0,f} + j & \text{otherwise.} \end{cases} $$

The reads follow the side that carries (a Map: the index). A field of at
most 16 values is read whole, at its first bit's place.

A register may **emit** its cursor position once no unread bit lands at it
(positions below the cursor are emitted already). The steps are:

1. each register that is not free, in number order, emits what it can;
2. for each read in order: first each waiting free register, in number
   order, whose start is below the read's landing on that register's side
   emits all its positions; then the read, with what its side-0 register
   and then its side-1 register can now emit;
3. the free registers still waiting, in number order.

Every emitted position is a step of its own, except that the first
position each of a read's two registers emits is **fused** with the read
into one step (side 0's first). A step is thus one optional read and at
most two emissions; its variables are its emissions' point coordinates, in
that order.

### 2.4 The state

A state is each register's pending value and, per field, two comparator
flags over the bits read so far: `g` (the low part is at least `lo`'s low
part) and `l` (the low part is below `extent`'s). It packs into one
`u128`: bits `2f` and `2f + 1` are field `f`'s `g` and `l`; from bit 32 up
each register in number order takes its length in positions, and a free
register none (its pending value is always zero). A pending value is below
`2^{end − cursor}` by the barrier at the register's end, so it fits; the
widths do not change the integer order of the states held.
The walk holds a list of `(state, value)` sorted by the packed state as an
integer, starting from the zero state with value one.

### 2.5 A read, and exact pruning

Reading `(f, j)` branches each state on the bit `β`, zero first. With
`ℓ_j, u_j` bit `j` of `lo_f` and `extent_f`, and `(g, l) = (1, 0)` before
bit 0:

$$ g' = \begin{cases} \beta > \ell_j & \beta \ne \ell_j \\ g & \text{else} \end{cases} \qquad l' = \begin{cases} \beta < u_j & \beta \ne u_j \\ l & \text{else.} \end{cases} $$

Let `k = j + 1`. The high part `h` of a completion satisfies
`h ≥ h_min = (lo_f >> k) + [¬g']`, `h ≤ h_max = (extent_f >> k) + [l'] − 1`
and `h < 2^{e_f − k}`. The branch is **dropped** when `h_max < 0` or
`h_min > min(h_max, 2^{e_f − k} − 1)`. Otherwise the flags are stored
(cleared when `k = e_f`), and if `β = 1` each side's register receives
`odd_{s,f} · 2^{t_{s,f} + j − cursor}`.

*Why this is exact.* `x ≥ lo` holds iff `h > lo >> k`, or `h = lo >> k`
and the low part is at least `lo`'s; likewise for `x < extent`. So a
completion inside the range exists iff `[h_min, h_max]` meets
`[0, 2^{e_f − k})`. A kept state extends to a box point and a box point's
prefix is never dropped; with the barrier rule every state held lies on a
path to acceptance, and no backward pruning pass is needed.

### 2.6 An emission

Emitting position `q` of register `ρ` on a state: `v = pending_ρ +
bit_q(off)`, the emitted bit is `v mod 2`, and `pending_ρ ← v >> 1`. The
transition's weight is `eq(p, v mod 2)`, `p` the side's coordinate `q`.

### 2.7 The step's arithmetic

An **edge** is `(target, source index, pattern)`, the pattern the emitted
bits in variable order; edges are sorted by that triple. A step with no
emission is free: a target's value is the sum of its sources' values.

Otherwise a weight `Π_k eq(p_k, β_k)` is the sum of the monomials
`Π_{k ∈ T} p_k` over `T ⊇ \{k : β_k = 1\}`, a monomial indexed by `T` as a
bitmask. Per target, a source's **row** is the XOR of its edges' monomial
sets; zero rows are dropped; sources are in ascending index. A target's
value is the sum of its sources whose row holds the constant monomial,
plus products formed by one of two rules, chosen for the whole step:

- **Group rule.** For each source with a non-constant row, ascending:
  `value · (sum of the row's non-constant monomials)`.
- **Rank rule.** The non-constant rows are reduced in source order against
  pivots kept in descending order as integers: a row with a pivot's
  leading bit set is XORed with it and the source joins that pivot's set;
  a nonzero remainder is a new pivot whose set is the source. Then, for
  pivots in descending order: `(sum of the set's values, sources
  ascending) · (sum of the pivot's monomials)`.

**The choice.** Let `C_g` be the number of distinct sources with a
non-constant row and `P_g` the number of such rows over all targets; let
`C_r` be the number of distinct pivot sets over all targets and `P_r` the
number of pivots. The step takes the group rule when `C_g < C_r`, or
`C_g = C_r` and `P_g ≤ P_r`; else the rank rule. `C` counts the operand
combinations the parent would commit (§5), `P` the products.

A sum of monomials adds them in ascending `T`. The two-variable monomial
is formed on first demand in the step, as the first variable times the
second. Targets are computed in ascending state order. The result is the
sum of the final states' values.

### 2.8 What is canonical

The schedule, the state order, the branch order, the edge order, the
choice and each rule's operand order fix the sequence of products and the
operands of each. None depends on `r` or `c`: the walk is an oblivious
arithmetic program fixed by the node's words. The choice works on bitmasks
of at most four monomials and on small lists of source indices compared
as sequences; nothing is hashed and nothing iterates a map. Additions are
not gates, but their orders are stated too.

### 2.9 The table

The walk's exploration is done once, with no values, by the dry walk of
§4 (the schedule, the state order and §2.5–§2.6's edges), and kept as the
node's **transition table** (`affine::Table`): per step, its emitted
coordinates and its target count, and per target, in ascending state
order, its edges `(source, pattern)`, sorted. A source index takes 12
bits, so the live-state bound of §4 is what lets it fit. Both evaluations
read their edges off it:

- **The walk's arithmetic** (`Table::run`), in any dictionary: §2.7's
  rows, the choice and either rule over each step's edges. Since the walk
  is oblivious, this makes exactly the walk's operations on the walk's
  operands in the walk's order, so a traced verifier records what the
  walk would. A dictionary evaluates a node so by default (`Ops::affine`),
  and so does a one-off evaluation (`affine::eval`, the region's
  accessors), which builds the table first.
- **At the field** (`Table::eval`, what `affine::Native` takes), where the
  products' grouping does not matter, only the sum (§3): one value a live
  state, in two buffers swapped a step, a target's value

$$ v_t = \sum_{(s,\, \beta) \in E_t} v_s \prod_k \mathrm{eq}(p_k, \beta_k) , $$

  the weights a step's four (one product for a two-emission step), and the
  result the sum of the final values. A node of at most 64 live states
  evaluates with no heap allocation.

The table is held, unserialised, by what holds the node
(`affine::AffineNode`, shared by its clones): built when a matrix is read
as an `AffineMle` (a decider at admission, a prover at its setup), or else
at its first evaluation (a stack's blocks, an expanded call).

### 2.10 A held evaluation

A caller that evaluates one node at a run of nearby points (a rider: one
or two coordinates move a round) holds the walk's state values
(`affine::Held`) at the point last evaluated: the values forward from the
start at every fourth boundary between steps, and the values to go backward from
the end at one boundary. `Table::eval_after` takes the coordinates that
moved and meets the two just above the last step that emits one of them:
it walks the forward values up to there from the kept boundary at or
below the first such step, the values to go down to there, and returns
their dot. It is §2.9's sum
regrouped, at the field only; a traced evaluation never holds one.

- **Cost.** The first evaluation walks every step once. One after it
  costs the steps between the moved coordinates' steps, the steps the
  values to go come down, and a dot over one boundary's states. A rider
  binds from the top, so its values to go only come down: a walk in all.
  A point that moves a coordinate above them starts them from the end
  again, at most a walk each way.
- **Memory.** A holder keeps, a node, one buffer: a field element a
  state at every fourth boundary, and one slot of the table's peak for
  the values to go; and two scratch buffers for all its nodes. Once a
  table, twelve bytes a kept boundary and two a coordinate
  (`affine::Index`), made at the first held evaluation.
- **Who holds one.** `matrix::AffineMle::mle_after`'s `LocalSum`: the
  unpack matrix's riders (`morps_iop::keccak::dense`). `AffineMle::mle`
  evaluates each table whole and keeps its last point's sum.

Checked: against `Table::eval` over runs of points on 300 random shapes
(`a_held_evaluation_is_the_tables`: the same point, rows bound from the
top, columns from the bottom, a fresh point).

## 3. Correctness

- **The walk is the entry sum.** Each box bit is read once and each index
  position emitted once, so the walk is a read-once branching program
  over the bits of `x`, layered by the schedule, whose accepting paths are
  the box points and whose path weight is `eq(r, a(x)) eq(c, b(x))`. A
  forward pass summing path weights evaluates that program's extension
  (Holmgren and Rothblum, §6; the argument of
  [`hash-layout.md`](hash-layout.md) §7.2). Merging edges and either rule
  are regroupings of that sum.
- **An emitted bit is final.** A position is emitted only when no unread
  bit lands at or below it in its register, and barriers stop carries
  from other registers.
- **Pruning is exact** (§2.5), and **control depends only on the shape**
  (§2.8).

Checked: the walk's arithmetic at the field (`affine::eval`) and the
field's evaluation of the table, against the sum over `Affine::entries`
on 3,000 random rounds of small shapes (`the_walk_is_the_entry_sum`: maps,
pairs of one map and of two, odd and power-of-two strides, lower bounds);
the two against each other on every node of the `S` and `S₂` files
(`fixed_point`'s `the_affine_tables_are_the_walk_at_s_and_s2`); and
through the region's accessors against brute force
(`morps_iop::keccak::region`'s `walk` tests). Not proved.

## 4. Reader bounds

A reader refuses (`BadNode`) a node the walk cannot run in bounded work,
before running it ([`cart-format.md`](cart-format.md) §5.2,
`morps_cart::affine::check`); the map's own pins (`AffineMap::new`) stay.

| bound | value | why |
| --- | --- | --- |
| fields | at most 16 | two flags a field in 32 bits |
| packed state | the registers some read bit lands in, at most 96 positions in all | the `u128` of §2.4 |
| live states at any step | at most `2^{12}` | the walk's work and memory |

The live-state bound is checked by a dry walk (the walk's states alone,
its edges with no values: the table's build, `affine::Table::new`) that
stops at the cap. The deployed and application maximum is 28 live
states.

A validated file cannot make the walk panic: every bit of an `Affine`
node's words and record flipped is refused or read and walked
(`morps-cart/tests/affine.rs`). The dry walk's peak (`affine::live`) is also
what the dense gather's piece choice prices a piece by
([`hash-layout.md`](hash-layout.md) §8.4).

## 5. Cost

### 5.1 The parent's cost model

The parent does not pay per product. Its builder makes each product once,
keyed by its two operands as monic forms, and the cell pass
(`morps_snark::wiring::padded::cells`, [`recursion.md`](recursion.md)
§2.4) commits a cell only where a product is read as an operand of
another product: one cell per distinct combination of products an operand
names, a combination of already committed single cells being free. So own
`Aux` counts **distinct operand combinations**, and what is equal across
evaluations is paid once. Three consequences shaped §2:

- A factor specific to one node must not be multiplied in before the
  factors common to its siblings: the pieces of a tile at one point share
  the low-position chain `Π (1 + r_j + c_j)` only if every piece forms it
  first, in the same order (the free registers' place, §2.3).
- Reads follow the index, so sibling nodes that differ in a high field
  share everything below it (the key, §2.3).
- A step's rule is chosen by operand combinations, not products (§2.7).

A counting dictionary (products of two non-constants at a fresh point)
does not predict the census.

### 5.2 Measured

Own `Aux` at the fixed point (keygen's, profile `check-release`), with the
walk and the opening terminal's column-tail hoist
([`zk-pads.md`](zk-pads.md) §4.5 R3): `S` 5,542, `S₂` 6,238.

## 6. Prior work

None was checked against the paper itself: the bibliographic data on the
publisher's or ePrint's page, the content through secondary sources.

- Holmgren, Rothblum, *Delegating Computations with (almost) Minimal Time
  and Space Overhead*, FOCS 2018, ePrint 2018/861: the low-degree
  extension of a read-once branching program is computed in time linear
  in its size. The source of §3's first point.
- Hemo, Jue, Rabinovich, Roh, Rothblum, *Jagged Polynomial Commitments*,
  ePrint 2025/917: the verifier evaluates the extension of "`b = a + c`
  and `b < d`" by a width-4 read-once program with state (carry,
  less-than). The stride-1 map with one comparator; no fewer states.
- Diamond, Posen, *Succinct Arguments over Towers of Binary Fields*,
  ePrint 2023/1784, §4.3: shift indicators as an arithmetised carry adder.
- Thaler, *Time-Optimal Interactive Proofs for Circuit Evaluation*,
  CRYPTO 2013: "regular" wiring, the carry-free case only.
- Boudet, Comon, *Diophantine Equations, Presburger Arithmetic and Finite
  Automata*, CAAP 1996; Klaedtke, *Bounds on the Automata Size for
  Presburger Arithmetic*, arXiv cs/0506008: LSB-first automata for linear
  constraints have about as many states as the sum of the coefficients,
  and no fewer. Why a carry block's width is not expected to shrink.
- Schützenberger, *On the definition of a family of automata*,
  Information and Control 4, 1961: weighted automata and their minimal
  linear representations; §2.7's rank rule is a per-step instance.
