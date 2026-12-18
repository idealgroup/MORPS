# Business logic in a proof

**Status:** implemented. Figures marked *measured*
are the fixed points of `morps-snark/tests/app.rs`'s
`the_cost_of_an_application` and `morps-snark/tests/fixed_point.rs`.

**The goal.** A proof of `S` proves that its `K` children verify. An
application adds a state transition chosen from a fixed set, so a proof
proves

$$ \sigma = F_t(\sigma_0, \dots, \sigma_{K-1};\ w) \quad \text{for some } t < T, \qquad \text{and every child marked valid verifies,} $$

with `σ` the proof's public state, `σ_c` child `c`'s state, `w` private
witness and `F_t` a binary circuit that can read hash preimages and
digests. One commitment, one transcript, one opening and a bounded
accumulator stay as they are. Each application has its own key and its own
fixed point `S`.

**The design in one paragraph.** The application's constraints are more
rows of the SC consumer's Hadamard zerocheck. Their private bits are the
payloads of one hash class of the instance axis, read through three new
tiles by the SC consumer's short sumcheck, so `V` and `Aux` are unchanged
and only `R` grows. The transitions are stacked row blocks of `R`, selected
by a one-hot weight held in a payload, and the transition coordinates are
bound by sumcheck rounds, so every proof's claim on `R` lands at a random
point and accumulation still merges. A proof has no public depth: each
child carries a hidden validity flag, and a child flagged as a dummy has
its state forced to zero. The design adds no sumcheck, no fold and no
accumulator claim.

**Choices.** The application's rows merge into the SC zerocheck. The
transition index is private. There is no public depth; each child has a
validity flag. Application hashes use MORPS's own fresh-sponge format, in
one class.

---

## 1. What is reused

| the recursion has | the application needs | reuse |
| --- | --- | --- |
| `SC.Messages`, `SC.Challenges`: virtual tiles read through `R` by the short sumcheck | hash preimages, digests, children's states; every private bit | three more tiles, same path (§5.3) |
| the committed block, stacked per child, claimed as tensors | the validity flag and the child's state | cells of the same block (§2) |
| the public block of `R` | the proof's own `σ` | one more entry (§2.1) |
| the Hadamard zerocheck, `v_j = (A_j z)(B_j z) + C_j z` | AND constraints over bits | more rows (§3) |
| `R` accumulated on `Sc`'s rounds, the lincheck and the short sumcheck | the application's matrix accumulated | the same object, by CART's `Sum` (§7) |
| a parent's constraints lowered from a child's artifact | a parent checking a child's application | nothing to write: the steps the application adds to a proof's verifier are on its tape |

---

## 2. Public state and validity flags

### 2.1 The public item

The public item is `key ‖ π ‖ σ` (`64 + 16 n_π` bytes): the key's 32
bytes first, then the family's `n_π` network parameter elements (none for
most families, [`network-parameters.md`](network-parameters.md) §2.2),
then a 32-byte state, in the payload slots after the label's, in the
transcript's opening (`hash-function.md` §4). There is no public depth.

The state is what the application defines, normally the digest of a
state record. There is one public-item format and one base-case mechanism.
Only an application's rows name `σ`: a proof with no application proves
nothing about it, so its `σ` is whatever its prover states, and `NULL_STATE`
by convention.

The proof's own `σ` is a public `P` cell: it enters `R`'s public block
(`RestShape`), whose value the verifier forms in closed form at the short
sumcheck's landing. The application ties it to its output with two packed
zero rows (§6.1). `Verifier::state` reads it as the tape inputs after the
key's and the parameters', so an artifact names its state and never holds
it (`recursion.md` §7.4). The parameters are public cells of the same
block, which a row reads as `Atom::Param` (§6.1).

The decider's caller states what it accepts as `Expected { label, params, state, role }`.

### 2.2 A child's state

A child's tape reads its `σ_c` as an input, so the extraction has two
more input cells. The parent doesn't know `σ_c` publicly, so these become
non-public `P` cells, committed in the block per child (`PBlock::public`
counts the key's cells only). The child's absorbed copy is tied to
them as the key is tied today (`recursion.md` §2.3):

| row | built by |
| --- | --- |
| `Msg[σ_i] + P[σ_c,i]`, `i < 2`, ungated | `Placement::of`, beside the key's |

The application doesn't read those block cells. `R` is folded across the
children at `r_c`, so a row of the application can't name child 1's block
cell. It reads each child's absorbed state through the tile
`App.ChildState` (§5.3), which has the child as an ordinary coordinate.

### 2.3 The validity flag

Each child has one committed cell `v_c` in its block. It gates the child's
decided rows (`recursion.md` §8), and it forces the state of a dummy:

$$ \mathrm{form} \cdot v_c = 0 \quad \text{(each decided row)}, \qquad (1 + v_c) \cdot \sigma_{c,i} = 0, \quad i < 2 . $$

So `v_c = 0` skips the child's verification and forces `σ_c = 0`, and
`σ_c ≠ 0` forces `v_c = 1` and with it the child's verification. No
booleanity row is needed: a value other than 0 or 1 forces both, which
gives the prover nothing. The cost is two product rows a child, ungated,
in the child's rows of the system.

**The rule for applications.** A transition that reads a child's state
must open it as a hash output. No preimage hashes to zero, so a dummy child
can't be opened as a state. A transition that reads no child, such as a
genesis transition, can run over dummies.

A dummy is the child of zero transcript (`honest::dummy`,
[`recursion.md`](recursion.md) §8): flag zero and `σ = 0`, the claims it
owes true at the origin, and no proof file. A one-child transition sets
its unused child to a dummy.

Children may have unrelated histories. Nothing relates a child's position
in its tree to its sibling's, and nothing public reveals how long a
history is.

**What a proof now says.** A proof says only that `σ` was reached by valid
transitions. A proof with no application and dummy children is a valid
proof of nothing, so only `σ` carries meaning.

---

## 3. Where the constraints live

### 3.1 Rows

The block of application rows sits at the power of two past the child
verifier's rows (`AppRows::base`), so the row cube grows from `ν` to
`ν′ = 1 + max(ν, lg_block)` whatever the child's rows fill of their cube:
keygen's steps would otherwise oscillate across a cube boundary and leave a
parent with fewer row variables than the claims it hosts. The block is
`T = 2^{lg T}` slots of `2^{n_a}` rows, `lg_block = n_a + lg T`, and row `j`
of slot `t` is `base + j + t·2^{n_a}`. With more than one transition the
last slot, `T − 1`, is the header's (§4.3), so `T − 1` slots are left for
transitions. The header's `H` rows are its slot's first, and a transition's
rows start at `j = H`: no row index `j` holds a header row and another
slot's (`AppRows::header_alone`, which keygen checks; §10 says why). One
row index holds no row in any slot.

These are rows of the per-child system, so at arity `K` they are replicated
like every other row. The application's tiles are not per child, so the
same values serve every child's copy and the rows hold at every child
coordinate.

The weight (`recursion.md` §3.4) gains one term, at every child:

$$ \mu(j') \;=\; \mathrm{eq}(\tau, j')\,[\,j' < n_c\,] \;+\; \sum_t \mathrm{eq}(\tau_{\mathrm{tie}}, t)\, M_{\mathrm{tie}}[t, j'] \;+\; [\,j' = \mathrm{base} + j + t\,2^{n_a}\,]\ \mathrm{eq}(\tau_{<n_a}, j)\, e'(t) , $$

with `e'(t) = e(t)` below the header's slot and `e'(T − 1) = 1`, whatever
the selector's bit there. At the landing the verifier computes the third
term in closed form from `E = Σ_{t < T−1} e(t)·eq(r_t, t)` and the header's
`eq(r_t, T − 1) = Π r_t` (`sc::app_weight`). `E` is linear in the sent value
with public coefficients, so the relation stays of hidden degree 2 and no
product message is added. Protocol code sends `E` as one more message; the
pad and the compiled check come from the generic layers (`AGENTS.md` §3).

### 3.2 The witness

The application commits no new cell. Every private bit is a bit of an
application hash's payload, so it is Boolean by construction and read
through `App.Preimages`; `V`, `Aux` and the lincheck are unchanged. An
application needing more private bits uses more hashes (1,024 bits each).

### 3.3 Rows are authored in bit form

An `F₂`-linear read of a tile bit, written in `R`'s field form, costs its
128 Frobenius powers. So the application's entries are stored directly in
bit form: `Views.raw`, entries `(row, 128·element + bit, value)` beside the
field-form entries, serialised as a `Csr` in CART (§7). A packed row
carries `F₁₂₈` entries, a plain row `F₂` entries.

The converse holds for a whole element. A row's entries on all 128 bits of
one element, `v·β_u` on bit `u`, read the element itself, because `Φ`'s row
zero is the packing basis `β_u`. `Views::with_raw_folded`, which builds
`R`, holds such a run as one field-form entry `v` at power zero, and the
bit form is the same matrix. An
equality of two aligned 128-bit words, or a state read, is then two entries,
not 256, when the row packs it at the slots of its bits (§6.1). The
prover reads the application's tiles' elements for them (`ScTables::with_app`).

---

## 4. Multiple transitions

### 4.1 Stacked, selected by a weight

The `T` transitions are row blocks of one matrix, each padded to
`2^{n_a}` rows, over one column space. The zerocheck's weight `e` is the
one-hot vector of the chosen `t*`, so

$$ \sum_{j,t} \mathrm{eq}(\tau, j)\, e(t)\, v_{j,t} \;=\; \sum_j \mathrm{eq}(\tau, j)\, v_{j,t^*} , $$

the ordinary zerocheck on `t*`'s rows. The other transitions' rows have
weight zero and need not hold.

### 4.2 Why `t` is bound by rounds

Claiming the matrix at a fixed `(r_j ‖ t*)` would break accumulation: a
child's claim arrives at its own `t*_c`, the row rounds can't move it to
`t*`, the two never merge, and the accumulator grows every time a proof
chooses differently from its child. Binding `t` by `lg T` rounds lands
every claim on the same random point, whichever transitions ran.

### 4.3 The one-hot weight

`e` is a run of `T` payload bits of the application's last hash, and the
index `b` and the interior nodes of the tree are bits of the same payload
(`app::Builder::build`), so all of them are Boolean by construction. The
header's rows run under a weight of one, whichever transition ran:

$$ n_{d+1, i \Vert 1} = n_{d, i}\, b_d, \qquad n_{d+1, i \Vert 0} = n_{d, i} + n_{d+1, i \Vert 1}, \qquad n_{0} = 1, \qquad n_{\lg T} = e, \qquad e(T-1) = 0 . $$

The last says the selector cannot name the header's own slot, whose rows
are no transition's.

A free 0/1 vector would not do: with two ones the zerocheck enforces only
the sum of two transitions' rows, with none it enforces nothing, and in
characteristic 2 a sum-to-one row fixes only the parity.

The selector can name any index below `T − 1`. When an application has
fewer transitions, the slots between them and the header hold one
unsatisfiable row, so no state can be proved through a padding index.

`E` is sent at the landing. It reads the tile, not a per-child cell, so it
rides the short sumcheck as a weight `η²·Σ_{t < T−1} eq(r_t, t)` on `e`'s
columns (`sc::weight_at_s`: every slot's sum less the last's term), with no
second tensor claim and no new opening constraint. The weight leaves the
column of `e(T − 1)` out; a weight that read it, `1 + e(T − 1)` on the
header's slot, would let a prover switch the header off by setting that
bit.

### 4.4 Prover cost

Every transition's rows are in the box, so the Hadamard rounds are dense
over all blocks; only `μ` is selected. The prover holds each child's views
over its own rows and `μ` as its two factors, never the stacked box, and a
vector rider's weight by its block (`hadamard::Prover`,
`hadamard::Stripped`). The bit-form
entries are read in one index (`Views::raw_shares`, `rows_in_host_order`,
`rider_row_fixed`, `mle_rows`), each pass at a few ns an entry; a
coefficient of one, most of `R`'s, adds its weight without a product. The shares
are taken once for every child, because the tiles are every child's.
Measured costs are in §9; what the box still costs, and how the selection
could remove it, is in §12.

---

## 5. Hashes

### 5.1 The class

One hash class of the instance axis, in MORPS's fresh-sponge format
(`hash-function.md` §4.1):

```text
HashClass { hashes: n, payload_len: 128, tag: 0x14, salt: Unsalted }
```

with `0x14` registered as `morps_hash::domain::APPLICATION`. Each hash is
one permutation and a genuine SHA3-256 output of the framed string. Lanes
0–15 are payload. Lane 16 and the capacity are pinned by the fixed-bytes
kinds that pin every fresh-sponge class, and `c` (`hash-layout.md` §8.2)
holds the tag and padding, so no new fixed-bytes kind is needed.

`n` is a power of two, because a `Hashes`-side box must hold real
instances only (`selector-level.md` §2). Unused slots hold dummy payloads.
Object types are told apart inside the payload.

A preimage is exactly 128 bytes. An application that needs a longer message
builds a tree of these.

### 5.2 Placement

Every instance of the `2^ν` axis is computed whether real or pad, and
classes are aligned windows. The application class is placed first-fit in
the aligned free gaps of the axis (`morps_iop::keccak::sponge::layout`,
`HashLayout::with_application`) and costs no chain work
when one is free; only `D` grows. An application of 128 hashes at arity
two (not in this repository) adds 150,272 bits to `D`, about 1,174 a hash
against the payload's 1,024. The class indices
(`PATH_NODES`, `LEAVES`, `TRANSCRIPT`) don't change. At arity one a class
too large for any gap lengthens the axis, and no other class moves; at a
higher arity it would lengthen one child's axis and move every child's
copy, and `with_application` refuses it.

### 5.3 The three tiles

| tile | side | coordinates | box |
| --- | --- | --- | --- |
| `App.Preimages` | `Preimages` | `(bit, hash)`, `bit < 2^{10}` | the 128 bytes of each hash's rate, lanes 0–15 |
| `App.Digests` | `Hashes` | `(bit, hash)` | lanes 0–3 of each hash |
| `App.ChildState` | `Preimages` | `(bit, child)` | the two payload slots after the key's in each child's transcript's opening; at several groups one tile a group, their values in slot order in one block (§5.4) |

`App.Preimages` is four pieces (the grid's three rows and lane 15), since a
tile may only name valid cells of the state; `App.Digests` is one;
`App.ChildState` is cut where its lanes cross the grid's rows. All
three are claimed at the short sumcheck's landing point, as `SC.Messages`
is.

These are columns of `R`. The blocks go in a new top half of its element
cube, one more short-sumcheck round, so the existing blocks don't move:
`RestShape` gains their sizes and `nu_elems` is `lg_msg + 2` with an
application, `lg_msg + 1` without. At the short sumcheck's landing the
prover sends the three tile values and `short_value` adds three block
terms; the selectors batch the three claims with the rest. At `G` groups
the application is group 0's and there are `2 + G` tiles: each later
group sends its own `App.ChildState` value with its tiles, and the
child-state block's term is the groups' values under the block's top
coordinates (§5.4).

### 5.4 An application at two groups

A level of several groups ([`stacked-groups.md`](stacked-groups.md)) carries
at most one application, and it is group 0's. No format records which
group: the level part's `Application { lg_rows, lg_t, hashes }` is one
record a level ([`verifier-artifact-format.md`](verifier-artifact-format.md)
§10.5), and the group is this rule.

**G8. The application is group 0's.**

- Its class is in group 0's window, placed first fit in group 0's gaps
  (`sponge::layout`).
- Its `App.Preimages` and `App.Digests` tiles are group 0's.
- There is **one `App.ChildState` tile a group**, each over that group's
  transcript class and child axis, at its framing's state slots
  (`HashLayout::child_state`). No tile crosses a group.
- Its rows are the high half of group 0's rows. The stack's row index is
  group 0's, so every other group's rows fit the low half.
- In `R`, its column blocks are group 0's application half. The
  child-state block has `lg_child = lg_tile + γ` element bits: the groups'
  tiles in slot order, which is group order (`HashLayout::slots`).
  `Stack::of` requires equal arities.

At one group every item reduces to §5.3.

**Why group 0, not a stack-wide half.** A stack-wide high half would need
the application's entries in every group's `R_g`, since the stacked `R` is
$$ R(x, y \Vert y_g) = \sum_g \mathrm{eq}(y_g, g)\, R_g(x, y) $$
([`stacked-groups.md`](stacked-groups.md) §13), or a column block outside
the group coordinate. The first doubles the rows in the SC file; the second
is another `RestShape` layout. Group 0 is where the setup
(`setup::first_sc`), the statement and the workload already look.

**Where it lives.**

- `HashLayout::stacked` takes an application on its first part only, added
  there by `HashLayout::with_application` before the stack (`finder::step`,
  `cache::layout_of`), and gives each later part its own `App.ChildState`
  tile from its framing alone (`HashLayout::child_state_spec`). Each
  group's `Reads::app` is a `GroupApp`: `Host` on group 0 (the
  application's tiles, its own `App.ChildState` among them), `State` on a
  later group (its own `App.ChildState`). `ScStep::app_tiles` lists them in
  group order.
- `sc::Stack::of` refuses an application past group 0 and a group whose
  rows reach group 0's application base.
- `hadamard::Prover::stacked(n, groups, hi)` takes group 0's application
  rows as the high half. `StackedMats::of` and `cart::split_in` carry group
  0's bit-form rows into and out of the stacked SC file. `Live::stacked`
  keeps group 0's application window clear on the stacked axis.
- The tiles' phases: group 0 sends its tile values and the application's
  three as at one group; each later group sends its own and its
  `App.ChildState`, one element more a group.
- Two terms are weighted by group 0. The application's bit-form shares of
  the landing are group 0's children's, at weight $$ \mathrm{eq}(r_g, 0) $$,
  and the short sumcheck's transition term is
  $$ \eta^2\, \mathrm{eq}(r_g, 0)\, E $$, since the one-hot weight reads
  group 0's elements of the stacked $$ \hat z $$. With `short_value`'s
  child-state term $$ \sum_g \mathrm{eq}(s_\gamma, g)\, t_{\mathrm{child},g} $$
  this is three verifier multiplications at `G = 2`.
- `recursion::app` is unchanged at several groups: a class an artifact,
  children a slice in slot order. Its `merge` module (a leaf, and the sum
  of two children's values) is the application of the two-group test.

**Soundness obligations of G8** (*reasoned*, on paper):

| what | must hold | why |
| --- | --- | --- |
| a state the application reads is the state a group verified | `App.ChildState`'s bits at slot `k` are the absorbed state of the child that group `g(k)`'s `System` step ties to its `P` cells | the tile reads the same instances of group `g`'s transcript class that group `g`'s `SC.Messages` reads, so both are claims on `D`; the tile is per group, and slot order is group order (`HashLayout::slots`) |
| slots cannot be swapped | the `R` block's child coordinate `k` is group `k`'s tile at arity 1 | `short_value`'s sum is over `eq(s_γ, g)`; the two-group test feeds swapped states and is refused |
| the zerocheck covers the application's rows | a false selected row of the application fails except with small probability | its rows are group 0's high half, under the weight `eq(τ_g, 0)·eq(τ_j, ·)` of the stacked run; [`stacked-groups.md`](stacked-groups.md) §9's error $$ (\nu + \kappa + \gamma)/\lvert F \rvert $$ |
| a dummy in any group cannot be opened | `v_c = 0 ⇒ σ_c = 0` in every group | each group's flag rows are in its own system rows; with the first row above, the application reads that zero |

**Cost** (*measured*, `fixed_point::an_application_at_two_groups` and its
one-group reference; `check-release`, one thread, load 33–53; CPU the
median of 9 and 6 runs less the grind; `A` padded over `(A₀, P₁)`):

| | `A` | `A` + merge | Δ | `S₂` | `S₂` + merge | Δ |
| --- | --- | --- | --- | --- | --- | --- |
| prover CPU less grind | 245.5 ms | 250.3 ms | +4.8 ms | 204.5 ms | 208.6 ms | +4.1 ms |
| proof peak | 17,222,095 B | 18,507,034 B | +1,284,939 | 16,385,799 B | 17,491,666 B | +1,105,867 |
| proof bytes | 97,944 | 98,296 | +352 | 93,224 | 93,560 | +336 |
| verifier multiplications | 9,698 | 10,078 | +380 | 8,160 | 8,527 | +367 |
| own `Aux` | 7,256 | 7,582 | +326 | 6,114 | 6,431 | +317 |

The verifier's 13 multiplications past the one-group delta are the three
above and the second `App.ChildState` claim's selector terms (*inferred*).
The prover's excess at two groups, a few ms, is mostly group 1 run at the
stack's row bits: with the application on group 0, `ν` and `n_e` grow by
one, so group 1, which has no application, pays the application's row bit
in the Hadamard rounds and the folds of the stacked `V` and `R`. The
setup's excess over `S₂`'s delta is group 0's `V`, no longer shared with
`P`'s level once its rows gain a bit (about 1.4 MB), group 1's own `V`
held beside its stacked block (about 1.0 MB, avoidable, not built) and the
stacked `R`'s extra rows (+532,680 B). Only a stack in which each group
keeps its own row bits avoids the row-bit cost; that layout is not built.

---

## 6. Binary circuits

### 6.1 Rows

An atom is a tile bit, an element of the proof's own state, a network
parameter element or the one (`Atom`). A row is

$$ (A_j z)(B_j z) = C_j z . $$

- **Linear rows pack 128 to 1.** For `F₂`-linear forms `L_0 … L_127`, the
  row `Σ_u x^u·L_u(z) = 0` holds exactly when every `L_u(z) = 0`, since
  the `x^u` are an `F₂`-basis. A 256-bit equality is two rows.
- **Linear rows are packed aligned** (`Transition::finish`). Each
  constraint takes the slot `u` of its anchor's bit within its 128-bit
  element: the bit written (a record's, a child's state) for an equality,
  else its first atom. The constraints anchored on one element share a
  row, a second where a slot repeats. A full set of 128 is a row of its
  own, and smaller sets share rows whose slots they leave free, largest
  first, each in the first row that fits; a slot left empty reads
  nothing. So a whole-element equality is `v·β_u` on bit `u` of both its
  elements, two field-form entries (§3.3). The assignment of constraints
  to slots is all that alignment chooses. Every constraint is in exactly
  one slot of exactly one row, none is dropped and none merged, and the
  row holds exactly when each of its constraints does, by the bullet
  above: the same relation as any other packing.
- **Boolean-scaled packed rows.** When one factor is a bit `s`,

$$ s \cdot \sum_u x^u (a_u + b_u) = 0 \iff s = 0 \ \text{or}\ a = b , $$

  so a conditional 128-bit equality is one row, `A = s`, `B` the packed
  difference with `F₁₂₈` coefficients. This is what makes tree selection
  cheap.
- **AND rows are one a bit.** Products of two general forms do not pack.
- **A parameter read is one row.** `Cs::param(i, n)` takes `n ≤ 128`
  fresh pool bits and states
  $$ \mathit{Param}_i + \sum_{u < n} \beta_u\, b_u = 0 $$
  (`Transition::param_is`), `own_state_is`'s row at the parameter's
  element: it holds exactly when bit `u` of `π_i` is `b_u` below `n` and
  zero above, so the read bounds `π_i < 2^n`. It is a row of its own, not
  packed with others ([`network-parameters.md`](network-parameters.md)
  §2.4).

XOR, NOT, shifts and rotations are linear forms, never a row and never
committed. A range check is free: an integer is its committed bits. An
amount below `2^51` is a linear check on its top bits.

### 6.2 Gadgets

| gadget, 64-bit words | committed bits | AND rows | packed rows |
| --- | --- | --- | --- |
| XOR, NOT, shift, rotate | 0 | 0 | 0 |
| equality | 0 | 0 | 1/2 |
| 256-bit equality | 0 | 0 | 2 |
| conditional 128-bit equality | 0 | 0 | 1 |
| AND, OR | 64 | 64 | 0 |
| mux by one bit | 64 | 0 | 2 |
| add | 64 (carries) | 64 | 0 |
| subtract, unsigned or signed compare | 64 (borrows) | 64 | 0 |
| multiply, low word | about 4,000 | about 4,000 | 0 |

**Addition.** With `c` the carry-out word and `c′ = (c ≪ 1) ⊕ c_in` the
carry-in,

$$ (a_i + c'_i)(b_i + c'_i) = c_i + c'_i, \qquad s = a \oplus b \oplus c' , $$

so the sum is a linear form. **Comparison** is the same chain on
`a + ¬b + 1`, with `a < b` iff the final carry is 0. **Integers in
hashes:** a Keccak lane is a little-endian `u64`, so a lane-aligned field
of a preimage is directly its tile's 64 bits.

`morps_snark::recursion::app::gadget` holds these over
[`Cs`](#63-one-definition): equality, `add`, `sub`, `lt`, `le`, and
constants. Its test checks each at four bits exhaustively: the satisfying
assignments of a gadget's committed bits are the honest one when its
relation holds, and none when it fails. An application's own gadgets, such
as Merkle paths, are built on them.

### 6.3 One definition

A transition is one function generic over `app::cs::Cs`, run under two
backends, so its rows and its witness cannot drift:

- `Shape` states rows into the `Transition` a `Builder` hands it. It holds
  no values, so a transition cannot branch on a witness.
- `Fill` computes a `Step`'s payloads from a plain witness under the
  application's `Class` (hashes and selector bits) and the network
  parameters' words, and reports a constraint that fails on it as a typed
  `Refused`, before any proving: a parameter wider than its read is
  `"a parameter wider than its read"`, one the step does not hold
  `"a parameter the step does not hold"`. `Shape` sees no parameter, so
  rows and the key do not depend on one.

Both allocate the same way because they run the same code: hash slots from 0
upward, pool bits (carries, indices, anything not in a preimage) from the
second-to-last slot downward, 1,024 a slot, and the selector in the last.
`Preimage` is the only way to hash. A `Preimage::node` names every byte; a
`Preimage::record` pins every byte no field names to zero, and `Fill` keeps
its payload under the record's label (`Filled::of`). `child_is` and `output`
take only a hash's digest, so a dummy child cannot be opened and a
transition that never binds its state does not compile.
`app::transition_holds` evaluates the rows entry by entry under their
weights (§4.1, §4.3) at the step, its children's states and the network
parameters, the check a prover over files makes before it proves
([setup-phase.md](setup-phase.md) §3.2); `app::rows_hold` (behind `testing`) is the
same evaluation at a named transition, the reference tests hold a `Fill`
against.

---

## 7. Matrix accumulation

**The objects don't change.** `sc.rest.bits` becomes

```text
sc.rest.bits = Sum(Frob(sc.rest), Csr(sc.rest.app))
```

and `sc.views.bits` is unchanged. A `Frob` may be the first term of a root
`Sum` (`cart-format.md` §5). The accumulator stays `(5, 2)`: each object
leaves one claim per proof, whatever transitions ran (§4.2), and the routes
in `RegionStatement::routes` are untouched.

The prover folds `R` from in-memory `Views`, so `Views.raw` carries the
entries through `ViewsBits` and the rider paths (`RiderBody::Both`), and
only the short sumcheck's `BitsHigh` frame reads them.

**Claim-count traps.** Each of these would grow the accumulator:

- a claim at a fixed `t*` (§4.2);
- one object per transition;
- the application's rows as a separate object, which adds two claims per proof.

---

### 7.1 Where the rows are kept

The key holds the application: `S`'s level part records its shape,
`lg_rows`, `lg_t` and `hashes`
([`verifier-artifact-format.md`](verifier-artifact-format.md) §10.5), and
`sc.rest.app` holds its entries, in the parent's coordinates. A setup
reads the shape off `S`, lays out the application's class and tiles from
it (`HashLayout::with_application`) and checks that every entry of the
application's rows in `R` places (`ScShape::app_terms`): a bit-form entry
on an atom, a field-form entry on a tile element at power zero (§3.3), in
the application's block of view `A`, `B` or `C`. It refuses an entry that
does not. It keeps the rows as `R` holds them and no other copy: the
setup's `AppRows` is the shape alone. A prover's check that a step
holds (`ProverSetup::step_holds`, `app::transition_holds`) reads them
there, a bit-form entry as its atom's bit and a field-form entry as its
element's value, `Σ_u β_u·bit_u`. One evaluator (`app::rows_at`) reads
keygen's bit-form rows in the tests (`app::rows_hold`) and `R`'s in the
setup. Keygen's cache reloads an entry when `R` rebuilt with the caller's
rows is the file's (`ProverSetup::proves`). No application
data travels beside the key; the witness of a step, its fill code, stays
with the application.

## 8. Transcript order

`global-circuit.md` §5 is unchanged except:

1. the public item is `key ‖ σ`;
2. the block holds the flags and `σ_c`;
3. `Sc` runs as today over the larger cube; the landing also sends `E` with
   more than one transition, and the short sumcheck's landing the three tile
   values;
4. the selectors batch the three tile claims; the chain proves the
   application's instances with every other.

There is no new phase, fold or grind. Values are absorbed as
`transcript.md` says: bound by the consumer that makes them, never
re-absorbed.

---

## 9. Costs

*Measured* at arity 1 (`the_cost_of_an_application`), the counter (two
transitions, four hashes) against no application, each at its key's fixed
point under the counter's label:

| | no application | the counter |
| --- | --- | --- |
| Own-verifier `Aux` | 5,697 | 5,898 |
| Transcript blocks | 968 | 972 |
| Proof bytes | 82,712 | 83,960 |
| Verifier multiplications | 5,709 | 5,944 |
| Parent gates | 7,347 | 7,725 |
| Permutations to verify | 1,402 | 1,437 |
| `D`, bits | 1,955,008 | 2,015,104 |
| Committed rows (`p_rows`) | 41 | 43 |
| Accumulator | (6, 2) | (6, 2) |

Most of the proof bytes and permutations are a threshold: the counter's
witness takes the commitment from 41 to 43 rows, so each of the 31 opened
columns carries two more symbols and each leaf hash one more block. The
prover time was 0.45 s against 0.08 s, wall, one run, machine not idle:
indicative only.

---

## 10. Soundness

This section is a paper argument; nothing here is machine-checked.
`accumulation-soundness.md`
§3.10 states the validity flags' part.

**The relation.** `R_S(K, σ; w)`:
R-child holds for each child with its decided rows gated by `v_c`, and
`(1 + v_c)·σ_c = 0`; R-table and R-owed are unchanged; and `σ = F_{t*}`
holds of the application's rows.

**The induction.** It runs over the tree of proofs the extractor recovers,
not over a public depth. From an accepted proof, Lemma L gives the
relation. For each child with `v_c ≠ 0`, the child's verifier accepts under
a truthful oracle, and A2 and A3 extract its witness as they do today. A
child with `v_c = 0` is a leaf of the tree with `σ_c = 0`.

**Termination.** A child's transcript is a hash input of its parent, so a
cycle in the tree is a hash cycle, and the tree is finite within the
adversary's queries. A5 (the depth generator's order) is retired.

**The error.** It is the sum of `ε^FS` over the extracted tree's nodes,
so the bound weakens with the tree's size, as it does today with `k`.

**The state.** By induction every state with `σ ≠ 0` in the tree is the
output of a valid transition from its children's states, because a
transition that reads a child opens it as a hash output and zero is not
one (`A1`).

**The other pieces.**

- **The rows and the weight.** The argument is below, under "The
  application's rows". `E` is a sum over `e`'s columns checked by the short
  sumcheck, where it is batched at `η²` with `R`'s and the `ũ` term's.
- **The tiles.** They are claims on the one Keccak table, so the bytes read
  are the bytes the chain hashed.
- **The state's tie.** `σ_c` is tied by an ungated row to what the child
  absorbed, and the tile reads the same cells.
- **Accumulation.** Every claim on `V` and `R` lands at the proof's own
  random point, as today.
- **zk.** Every new message is sent through the sinks. The index, the
  flags, `σ_c` and the payloads are committed. Only `σ` and the
  key are public. Removing the depth removes the history-length leak.

**The application's rows.** Claim: if the zerocheck holds, the header's
rows hold, exactly one `t* < T − 1` has `e(t*) = 1`, and every row of slot
`t*` holds; so `t*` is a transition, not a padding slot.

1. *What the zerocheck gives.* The payloads, and so `e` and every row
   value `v_{j,t} = (A z)(B z) + C z`, are committed before `τ`. Write
   `S_j = Σ_t e'(t)·v_{j,t}` for the weighted sum of the rows at row index
   `j`. The application's weight is `eq(τ_{<n_a}, j)` on every row of index
   `j`, whatever its slot, and `eq(τ_{<n_a}, j) = Σ_h eq(τ, (j, h))` over
   the row coordinates above `n_a`. So the zerocheck's sum, a multilinear
   polynomial in `τ` that is zero at a random `τ`, is zero identically
   (Schwartz–Zippel, as `recursion.md` §3.8), and its coefficient at each
   row `j' = (j, h)` is

   $$ [\,j' < n_c\,]\,v_{j'} \;+\; S_j \;+\; \mathrm{Tie} \;=\; 0 , $$

   `Tie` the ties' term, which has no `τ`. **The zerocheck sees the rows at
   one index only through `S_j`:** two false rows at one index in two
   weighted slots cancel.
2. *`S_j = 0` for every `j`.* Some row index `j₀` holds no row of any slot
   (`AppRows::header_alone`), and some row `(j₀, h)` is past the constrained
   cube (`n_c < 2^{ν′}`, checked by `ScShape::of`), so its coefficient is
   `Tie = 0`. Every `j` has a row `(j, h)` past the constrained cube, so
   `S_j = 0`; and then `v_{j'} = 0` on the constrained rows, as without an
   application.
3. *The header holds.* For `j < H` only the header's slot has a row, at
   weight `e'(T − 1) = 1`, so `S_j = v_{j,T−1} = 0`. An AND row's value is
   a bit. A packed row's value is `Σ_u β_u·l_u` over bits `l_u` and the
   packing basis `β`, zero only if every `l_u` is. So each header
   constraint holds.
4. *One transition is chosen.* By the header's constraints `e` is the
   tensor of the Boolean `b`, one-hot at the index `b` names, and
   `e(T − 1) = 0`, so the one index is some `t* < T − 1`.
5. *It holds.* For `j ≥ H` the header's slot has no row, so
   `S_j = Σ_{t < T−1} e(t)·v_{j,t} = v_{j,t*} = 0`: every row of slot `t*`
   holds, constraint by constraint as in step 3. A padding slot's one row
   has value 1, so `t*` is a transition.

Step 3 is why the header's rows share no index with a transition's. Were
the header a block of its own at `t = T` with rows from `j = 0`, like every
transition's, then `S_j = v_{j,t*} + v_{j,T}` for small `j`, and a prover
could break a header row and the chosen transition's row at the same index
by the same amount: a counter moved from 0 to 3 by one "increment" with a
false first carry. `tests/app.rs`,
`a_false_header_row_does_not_cancel_a_transitions`, holds the layout and
refuses that step.

What this does not cover: rows of an application built without
`app::Builder` are held to `header_alone` at keygen and to nothing else
(an author whose transitions' own rows are wrong proves the wrong
relation); the argument is on paper.

**`AGENTS.md` §4.** One commitment holds everything above; the chain of
reductions ends at the opening, as today; `E` is sent through the sinks like
every other message; no new product of two hidden values is left unchecked.

---

## 11. Alternatives set aside

- **A separate application consumer:** untouched `sc.rs`, but about 250
  more `Aux`, about 35 more blocks and two more accumulator claims (*est.*).
  It remains the escape route for an application far larger than the
  child verifier, where a dedicated AND kernel would pay.
- **A public depth of one more than the deeper child:** keeps the theorem
  nearer its current form but reveals history length.
- **Applications as foreign leaf proofs:** a child of another shape brings
  its own objects and breaks the fixed accumulator.
- **A universal VM:** one matrix for any program, a much larger fixed
  circuit. Stacking covers a transition set fixed at key time.
- **Stock SHA3 with all 17 rate lanes as payload:** a new fixed-bytes kind
  and a break of the lane rule, for no gain the applications need.

---

## 12. Open

1. **Security budget for large trees.** The error sums over the tree's
   nodes (§10); what history size should the parameters assume?
2. **Bit-level kernels** and word-level CART descriptors, if a large
   application makes the prover's rows matter.
3. **Machine-checked soundness.** No machine-checked theorem covers the
   validity flags or applications.
4. **The unselected transitions are still folded.**
   - *Today.* The Hadamard prover binds the top row coordinate first
     (`hadamard::Prover::bind`). The top coordinate splits the child
     verifier's half from the application's, so round one pairs child row
     `i`, weighted for `i < n_c`, with application row `i` of whatever
     transition sits there. Every transition's rows enter the rounds
     although `μ` is zero on all but the selected one and the header's.
     Putting the transition bits low inside the region would not help: the
     coordinates above them bind first.
   - *Done, prover only.* The prover no longer builds the stacked
     box or `μ` multiplied out over it: each child's views stay over its
     own rows, `μ` is kept as its factors (`hadamard::Mu`, the child factor
     constant through the row rounds), and a vector rider's weight is its
     block's eq tables (`hadamard::Stripped`) instead of tables over the
     rows. The proofs are byte for byte the same. The tables are
     stored to the block's rows, and the rounds skip the
     box's tail past them, and the application's rows, the same
     in every child, are held once until the first bind; the
     rounds still visit every transition's rows.
   - *Proposal, deferred.* Bind the low row coordinates first and the
     transition-selecting ones last (the host order of the SC rounds, the
     `ũ` term, the vector riders and the joins of owed claims on `V`'s rows
     follow it). Every pair in the early rounds then lies inside one
     transition. A transition with `μ = 0`, unselected or padding, is
     skipped, and is needed in the last rounds only as one folded value per
     view, from the sparse shares. The rounds' cost then follows the
     selected transition, whatever the others hold.
   - *What changes.* The SC consumer's binding order (recursion.md §3).
     This is a wire change: every recursion level's proof and pin moves,
     and the Python KAT `PROOF_FILE_KATS["deployed-w128"]` is edited by hand.
   - *Why deferred.* It buys only the dead pairs' round and bind work,
     which grows with the application's box. A skip must be keyed on
     structure alone (padding, rows with no entries, `μ`'s structural
     zeros, every application block live): a skip keyed on the selected
     transition would make the prover's time follow the private transition
     index.
5. **The application's rows in every child's slot.**
   - *Today.* At arity `K` the application's rows are replicated in each
     child's coordinate (§3.1). Their values are now computed once, so what
     remains is only their `K` copies in the box.
   - *Proposal.* Weight them `eq(τ_c, 0)`, child zero alone, so they are
     checked once.
   - *Cost and benefit.* It changes `μ`'s child factor for the app block and
     the landing weight's closed form. The saving is `(K − 1)/K` of the
     app's box share, so it is worth doing after item 4, measured then.
6. **Pool bits ride in hash payloads.**
   - *Today.* A bit that is in no preimage (a carry, a digit AND, an
     index, a value used across steps) is a payload bit of a pool slot of
     the application's class (§6.3): a Keccak instance the region proves
     like every other, whose digest no row reads. It is committed by the
     witness commitment, not by the hash. A slot is about 1,174 bits of
     `D` for its 1,024 (§5.2) and one permutation, free only while the
     class fits a gap of the axis. The synthetic family's transitions
     (`morps-snark/src/recursion/app/synthetic.rs`) spend one to three
     pool slots each.
   - *Proposal.* A bit-form region of the witness's `F₂` block, read by
     the rows through a tile of its own, so a bit that is not hashed is
     not run through a permutation.
   - *Also.* The class is sized to the largest transition, since the
     transition index is private: the synthetic `A`'s 256 slots against
     its largest transition's 162 and its smallest's 7, the rest dummy
     payloads committed in every proof. Fitting `A`'s transitions to 128
     slots (three of six exceed it) is the larger lever.
   - *Why deferred.* For an application of that shape the pool is at most
     three slots a proof; the region is a new tile, claim and layout. It pays for an
     application with heavy intermediate state (a 64-bit multiply is
     about 4,000 pool bits). The class size is to be measured (proof
     bytes and prover time at 128 against 256) before it is proposed.

---

## 13. What is checked

- `morps-snark/tests/app.rs`: a counter through keygen, a first proof,
  a chain, the setup's verifier and the Rust decider; six false steps; a
  sweep of the proof file with the tamper harness; a merge at arity two;
  the key's `R` built from keygen's rows, and an SC file or a recorded
  shape that disagree refused (`the_rows_are_the_keys`); the setup's
  verdict on a step from `R`, refused row included, equal to the bit-form
  rows' for two honest steps and six lies
  (`the_setup_judges_a_step_as_the_rows_do`).
- `app.rs`'s unit tests: a guarded equality and the selector rows,
  satisfied and not; `app::gadget`'s, every gadget exact at four bits.
- `a_raw_part_rides_as_its_closed_form`: `Views.raw` against the closed
  MLE on the riders.
- `python/morpsa/test_decider.py`: the `Counter` shape of
  `emit_decider_proofs`, honest and tampered, agreeing with Rust.

- `morps-snark/tests/synthetic_family.rs`: the synthetic family `{A, P}`
  (`recursion::app::synthetic`), its worked history proved end to end and
  held by each verifier, with tamper sweeps over a proof of each role.
- `morps-snark/tests/fixed_point.rs`, `an_application_at_two_groups`: the
  merge on `A` at a level of two groups (§5.4), swapped states and a false
  sum refused.

Measured: the counter (§9) and the merge at two groups (§5.4). Not
measured: multi-threaded prover time.
