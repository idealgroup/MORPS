# The Keccak commitment layout

**Status:** normative design: where every hash of a recursion level lives
in the Keccak statement's tables, where each region a consumer reads
sits inside them, and how the permutation inputs are committed. The code
follows it (`morps_iop::keccak::sponge`, `classes`, `region`, `dense`). Last
checked against code 2026-11-22.

A level proves every Keccak-f[1600] permutation its child's verifier
evaluated — the child's Fiat–Shamir transcript, its Merkle path nodes and
its column leaves — as one batch of permutation instances. This document
fixes the **instance axis** those permutations are laid out on (§3),
where each message item sits inside a block (§4), which **tiles** of the
input and output tables the consumers read (§5–§7), and the **committed
form** of the input table (§8). The byte formats are
`docs/hash-function.md` (§4 the transcript, §4.1 the fresh-sponge
format); the claims made on these tables and how they reach the
commitment are `docs/selector-level.md`.

## 0. The lane rule

**Hash inputs are 64-bit aligned, and nothing finer.** Every item a hash
absorbs — a field element, a PCS symbol, a digest, a tag — starts on a
lane boundary. A 128-bit element is any two lanes: its read-out is two
accessor pieces over one 7-bit slot field, `[0, 64)` and `[64, 128)`,
and the high piece picks up its `x^{64}` from the packing point's seventh
coordinate. So the read-out width is a property of a region claim's slot
point.

**Sixteen lanes of a block carry message items; the seventeenth
carries fixed bytes.** On a fresh-sponge hash items occupy lanes 0–15
in index order, eight elements or sixteen lanes per block, on every
block, so item `c` is at `(c ≫ 3, 2·(c mod 8))` — a bit split; so do a
transcript wide call's items on its blocks after its first. A transcript
call's first block holds the accumulator in lanes 0–3 (slots 0–1) and a
step's items in slots 2–7 (`hash-function.md` §4). Lane 16 (rate bytes
`[128, 136)`) is a side channel addressed by block: on a fresh-sponge
hash the domain tag on block 0, a hiding leaf's salt on blocks `B−3` and
`B−2`, and `pad10*1` on the closing block (`hash-function.md` §4.1); on
the transcript the slot tag map (the accumulator's `0x16` among it), item
lengths, continuation markers and each call's close (`hash-function.md`
§4). Every lane-16 byte but the salt is a public constant of the shape
and schedule, pinned by the fixed-bytes claims (§6); the salt is witness.

## 1. Fixed geometry

```
cell(x, y, z) = (y << 9) | (x << 6) | z            morps_iop::keccak::layout
```

A state is a `2^12`-cell grid: lane `l = x + 5y` is the aligned 64-cell
block at word `8y + x`, and the cells with `x ≥ 5` or `y ≥ 5` are
**ghosts**, zero in every table. Three consequences:

- **A digest is lanes 0–3**, rate bytes `[0, 32)`: the first 256 cells of
  `y = 0`. A digest claim is a claim on two adjacent aligned elements.
- **The rate is lanes 0–16, the capacity lanes 17–24.** They are
  disjoint, so a capacity check is a fixed pattern on the lane index.
- **A challenge is lanes 0–1 or 2–3** of the state it is squeezed from
  (`hash-function.md` §4 rule 5): a permutation yields one digest, two
  challenges.

## 2. Parameters

Nothing below is a free parameter: each is fixed by the child's shape.

| symbol | value | |
| --- | --- | --- |
| `N_q` | the child's query count `n_queries` | |
| `n_e` | `log₂` of the child's codeword length | a query position's bits |
| `n_c` | the child's cap depth (`hash-function.md` §4.2) | |
| `path_levels` | `n_e − n_c` | node hashes per query, one per level below the cap |
| `K` | the row `ū`'s length, a multiple of 8 | |
| leaf payload | `p_rows·w/8 + (n_rows − p_rows)·16` bytes | the opened column's symbols (`proof-format.md` §3.4) |

and the per-hash permutation counts follow from the fresh-sponge format:

```
path node     1 block                         payload left ‖ right, 64 bytes
leaf          max(1, ⌈payload / 128⌉)         raised to 4 for a salted leaf under 385 bytes
transcript    the schedule's own count        (hash-function.md §6)
```

The transcript's count is not a formula: it is the child's own transcript
— its tape's reads and squeezes, then the opening's query half — read off
the transcript's **image** (`morps_core::absorb::place` over `Tape::transcript`), the tape
ending on the opening's query half.

## 3. The instance axis

`instance(c, j, h) = base_c + (j ≪ lg_h) + h`, with `h` the hash index
inside class `c`, `j` the block index inside the hash, and `2^{lg_h}` the
class's hash count rounded up:

```
size_c = 2^lg_h · 2^⌈lg blocks_c⌉      base_c = cursor.next_multiple_of(size_c)      cursor = base_c + size_c
```

— the **align-to-own-size** rule (`morps_iop::keccak::sponge::layout`), which
makes every class an aligned power-of-two window. The axis is `2^ν`
instances, `ν = ⌈log₂ cursor⌉`. Pad hash slots (`h ≥ real`) and pad
blocks (`j ≥ blocks`) hold the zero state as input; a pad instance's
output is `Keccak-f(0)` (the chain does not zero its round constants).

With `K > 1` children (the level's arity, `HashLayout::arity`) the axis
is `K` copies of one child's axis side by side
(`sponge::Layout::copies`): the classes above are one child's (one
transcript, `N_q` queries on the path and leaf classes), child `c`'s copy
of a class is the class moved by `c ≪ ν₁` instances, `ν₁` one child's
`ν`, and `ν = ν₁ + ⌈lg K⌉`. The child is the top `⌈lg K⌉` bits of the
instance index, so every instance of a child, its pads among them, is in
one aligned box. A copy is a region of its own (`Layout::region`), after
the classes of the first child. A box on the instance index (a fixed
claim's, the shift's) is one child's with the child as one more axis,
the lowest of a fixed claim's box: the children's rows of a deferred
vector are equal, so a fold that binds the low coordinates first keeps
its table in bits. In `D` a stretch's copies are side by side (§8.1). An application's class is no child's: it takes a gap of the
first copy and is not copied.

### 3.1 Classes

The classes are read off the child's tape: its query set is the
opening's query half, recorded (`verifier-artifact-format.md` §10), and
`morps_iop::keccak::classes::of` reads each class from it — its `N_q`
leaves of `16·rows` bytes, salted exactly when the set is; its paths'
`N_q · path_levels` nodes of two digests. The class order is a layout
choice, stated once in `morps_iop::keccak::classes`, and every consumer
addresses a region by class index:

| # | class | hashes | blocks each | what it holds |
| --- | --- | --- | --- | --- |
| 0 | `PATH_NODES` | `N_q · path_levels` (a child) | 1 | node preimages and digests |
| 1 | `LEAVES` | `N_q` (a child) | the leaf's | the opened columns and the level-0 digests |
| 2 | `TRANSCRIPT` | one a child | the schedule's | the cap, the messages, the challenges, `ū`, the round and query challenges, the grind bits, the accumulators: a chain of SHA3-256 calls ([`hash-function.md`](hash-function.md) §3–§4), one block a step, a wide call's items on its blocks after its first |

`CLASS_COUNT = 3`. An application adds one class at index `CLASS_COUNT`
(`classes::APPLICATION`, `HashLayout::with_application`): one-block
hashes of a 128-byte payload, tag `0x14`, placed first-fit in the aligned
free gaps of the instance axis (`morps_iop::keccak::sponge::layout`,
[`business-logic.md`](business-logic.md) §5). A path node is hash `path_levels·q + d` of its query
`q` and level `d`, `d` fastest — the steering's own order. The cap has no
class: it is the child's commitment, sent as the child's first transcript
messages (`hash-function.md` §4.2), so the transcript class absorbs it.

### 3.2 The transcript's runs

The transcript is one hash a child, so its instance index *is* its block
index offset by the base. Its runs stay where the schedule puts them. A
tile of a transcript operand (`morps_core::query::QuerySet`: its root, its
message and its positions) is cut from
its operand's placement on the image of the child's tape, which runs
through its opening, by one of two generic placements
(`region::layout::Run`, `docs/lowering.md` §4.2), recorded on the tile
(`TileSpec::run`):

| placement | side | where |
| --- | --- | --- |
| sent (T1, `Run::sent`) | `Preimages` | a run of items of `per` elements from slot 0 of block `first`, `8 / per` a block, none across a block: the cap (`per = 2`, on the opening's call after block 0) and the row `ū` (`per = 1`, on its wide call after the accumulator's block, filling its last block) |
| squeezed (T2, `Run::squeezed`) | `Hashes` | a run of challenges two a state from one state: challenge `k` is lanes 0–1 (`k` even) or 2–3 (`k` odd) of `Y` at block `first + k/2`; the positions are its low `log₂ n` bits |

Each of the set's zero claims is boxed (`ZeroRun::boxes`, rule Z1): the
same rate bits of consecutive blocks on one side are one box. The fold's
point is read by challenge index off the SC consumer's block (rule S6),
not off a placement.

A tile's accessor takes **any** block offset (its closed form carries an
adder, §7.2), so a run that starts at an unaligned block costs the same
pieces as one that starts at zero and nothing is padded. `HashLayout::of`
is the constructor over a recorded tape, and refuses an image that does not
place an operand the way its placement reads it. A shape no verifier recorded (a
fixture's) states its `QuerySet` by hand (`region::opening::schedule`) and
is placed by `HashLayout::of_query`.

At the deployed tapes the zero claims are the query nonce's high half
(`Preimages`, rate bits `[64, 128)` of its slot), the grind bits (lane 1's
low `g` on `Hashes`) and, when the fold grinds, the row rounds' nonces'
high halves and their grind bits (lane 3's low `g_fold`), one box over
the rounds' blocks each.

**The image** (`morps_core::absorb::Image`) says where each byte of block
`j`'s absorbed delta comes from, in `X_j = S_j ⊕ delta_j`. Two kinds of
byte, `recursion.md` §12's first two categories: bytes **fixed by the
relation** (the label and the key with their framing, each message's
kind tag, the accumulator's tag, each call's `0x06` and `0x80`), which
the schedule fixes and `Image::fixed` carries per block, XOR-accumulated,
all but the label's and the key's own bytes in lane 16; and **cell
values**, sixteen little-endian bytes an element, witness, whose source
cell and landing `Image::values` records. A challenge is read out of a
state, not absorbed: `Image::squeezed` records its block. The framing cuts
the calls from the event schedule alone, so the placement never depends
on a value; `Image::chained` records the blocks that open a chained call.
Every item starts on a payload slot, so an element covers two whole lanes
and the weight carrying a state cell onto a witness cell is one shared
tensor scaled by two lane values.

## 4. Inside a block: where the items sit

Per class, from §0's rule and the formats:

- **`PATH_NODES`** — one block: `left` at rate bytes `[0, 32)` (lanes
  0–3), `right` at `[32, 64)` (lanes 4–7), lanes 8–15 zero fill, the tag
  `0x11` at byte 128 with `0x06` at 129 and `0x80` at 135
  (`morps_hash::hash_node`; the payload is `NODE_ABSORBED = 64` bytes).
  The digest is lanes 0–3 of `Y`.
- **`LEAVES`** — symbol `e` of the leaf at payload slot `e mod 8` of
  block `e/8`, from slot 0 of block 0, each symbol 16 bytes; the tag on block 0's lane 16, a hiding leaf's salt on the
  lanes of blocks `B−3` and `B−2`, the padding on the closing block. The
  digest is lanes 0–3 of `Y` at block `B − 1`.
- **`TRANSCRIPT`** — every block is eight 16-byte payload slots and lane
  16 (`hash-function.md` §4), with all framing in lane 16. A step holds
  the accumulator in slots 0–1 and its items in slots 2–7; a wide call's
  first block holds the accumulator alone, and item `c` of its run is at
  `(first + 1 + (c ≫ 3), c mod 8)`; the opening's call holds the label
  and the public item in block 0 and, at a level, the cap from slot 0 of
  the block after the opening's last. A run of messages is a block range times a slot range.

## 5. Query positions: `PCS.Sel`

A query's position is the low `n_e` bits of its challenge's low lane
(`hash-function.md` §5.1), split at the cap boundary into `n_c` cap bits
and `path_levels` path bits. `PCS.Sel` is the tile of `Hashes` those bits
are: coordinates `(bit, query)`, `bit` over a position's `n_e` bits and
the child's `⌈log₂ K⌉` (the bit axis `⌈log₂(n_e + ⌈log₂ K⌉)⌉` wide, the
stacked query check's position axis, `lookup_encode::query::QueryDims::period_lg`),
`query` over the `t = n_queries` squeezes in
squeeze order, repeats included. It is the one tile whose claims stay at
**bit granularity**: its consumers — the query check's landing and the steering — read
one bit per (level, query), and packing would have to be undone
immediately. The region itself is an ordinary §7.2 accessor, with the
slot axis left free instead of bound at the packing point. Nothing about
the selectors is committed: `Sel` is read out of the squeezes.

## 6. The tables, the shift and the fixed bytes

The statement's tables are bit tables over the flat index
`cell + 2^{12}·instance` (`morps_iop::keccak::region::tables`):

- **`X`**: the permutation inputs, every instance of the axis, pads zero.
- **`Y = Keccak-f(X)`** per instance, so a pad instance's `Y` is
  `Keccak-f(0)`. Its alias is `Hashes`.
- **`Preimages = X ⊕ Shift(Y)`**: at instance
  `(c, j, h) = base_c + j·2^{lg_h} + h` it is `X ⊕ Y[instance − 2^{lg_h}]`
  at a **shifted** block `j` (one whose input continues the block
  before), and `X` elsewhere — block `j`'s absorbed delta, the message
  extraction of `hash-function.md` §3. The shifted blocks are class data
  (`ClassRegion::shifted`): every `j ≥ 1` of a fresh-sponge class, pads
  included; on `TRANSCRIPT` the blocks of a wide call past its first,
  read off the image (`Layout::with_calls`, `absorb::Image::chained`). At
  a block that opens a call `Preimages = X`, its lanes 0–3 the
  accumulator. Outside the class windows `Preimages = X = 0`; at a
  fresh-sponge pad slot it is `0` at `j = 0` and `Keccak-f(0)` at every
  `j ≥ 1`; at a transcript pad block it is `0`.

**The shift acts on whole instances**, never inside one: on the index
`(instance, cell)` it is `Shift = S ⊗ I`, with `S` the successor on the
block field `j` restricted to the class's shifted ranges, tensored with
the identity on its `lg_h` hash bits. For `PATH_NODES` there is no
shift. No matrix carries it: the verifier evaluates the successor's
transpose `S̃ᵀ(r, h) = eq(r, succ(h))` in closed form
(`morps_iop::keccak::region::shift::successor_eval`, generic over the domain,
one `Accessor::eval_pair` a shifted range) and the prover builds its dense
side (`successor_table`). That a block opening a call holds the previous
digest is not the shift's: the tile pair `SC.Accs` / `SC.Digests` (§7)
carries it as a claim (§7).

**The fixed bytes.** `Preimages = X ⊕ Shift(Y)` says block `j`'s input is
the previous output plus whatever was absorbed; the fixed-bytes claims
(`morps_iop::keccak::region::fixed`) say that what was absorbed is a rate-only
XOR of the format's bytes. One claim per class, kind and span, each over
an in-block cell list and a box of instances, pins the cells to a public
constant:

| kind | cells | constant |
| --- | --- | --- |
| capacity | lanes 17–24 | 0 |
| lane 16 | lane 16 of a fresh-sponge class | the tag on block 0, zero inside (less the salt's blocks), the padding on the closing block |
| tail | the payload lanes past a message's end | the zero fill and the `0x06` |
| framing | lane 16 of the transcript | the schedule's framing bytes, per block (a deferred vector) |
| label | the label's payload slots | the label's bytes, per block (a deferred vector) |
| zero | a zero claim's bits (§3.2), on its side | 0 |

Each claim's exact cells and instance box, in the class's local `(h, j)`
(hash slot, block), always real hashes, `h < real`, follow. Write `B` for
the class's block count (`Salt::blocks`), `m_j` for the payload bytes
block `j` carries, `e` for the block the message ends in, and `S` for the
salt's blocks (`Salt::lanes`: `B−3` and `B−2` for a salted class). Only a
salted message shorter than 385 bytes has `e < B−1`. Lane 16's constant
depends on the block's position in the hash (the span), the capacity's
does not.

| kind, span | in-block cells | instance box | constant |
| --- | --- | --- | --- |
| capacity | lanes 17..24, the 512 capacity bits in lane order | `j ∈ [0, B)` | 0 |
| lane 16, block 0 | rate bytes `128..136`, lane 16 | `j ∈ [0, 1)` | `tag ‖ 0⁷`, or `tag ‖ 0x06 ‖ 0⁵ ‖ 0x80` when `B = 1` |
| lane 16, interior | the same | `j ∈ [1, B−1)` less `S` | 0 |
| lane 16, closing | the same | `j ∈ [B−1, B)`, `B > 1` | `0x06 ‖ 0⁵ ‖ 0x80` when `m_{B−1} = 128`, else `0⁷ ‖ 0x80` |
| tail, end | rate bits `[8m_e, 1024)` | `j ∈ [e, e+1)`, `e < B−1`, `m_e < 128` | 0 |
| tail, extension | rate bits `[0, 1024)`, every payload lane | `j ∈ [e+1, B−1)` | 0 |
| tail, closing | rate bits `[8m, 1024)`, `m = m_{B−1}` | `j ∈ [B−1, B)`, `m < 128` | `0x06` at byte `m` when `B > 1`, else 0 |
| framing | lane 16 | the transcript, `j ∈ [0, B)` | lane 16 of `Image::fixed[j]`, per block, deferred |
| label | the label's slots, rate bits `[0, 128·s)`, `s = Framing::slots` | the transcript, `j ∈ Framing::payload` | those slots of `Image::fixed[j]`, per block, deferred |
| zero | inside one lane: a nonce's high half `[128s + 64, 128s + 128)` on `Preimages`, a grind's `[64, 64 + g)` on `Hashes` | the transcript, the box's blocks (`ZeroRun`) | 0 |

The constants are read out of the format's own bytes:
`ClassRegion::shape_blocks` runs the sponge's block builder over an
all-zero payload of the class's length and salt. The capacity kind covers
every class, `TRANSCRIPT` included (the transcript XORs into the rate
only, and a call's first block has a zero capacity); the lane-16 and tail
kinds are the fresh-sponge classes'. For the transcript, `Preimages_j` is
the absorbed delta, so a claim at lane 16 is a claim on the framing
(`hash-function.md` §4's rules 1–5); every other payload slot is an item
the inner verifier's zerocheck reads, or zero fill it pins
(`selector-level.md` §2). The transcript's claims are capacity, framing,
label and the zero claims of the child's query set
(`morps_core::query::QuerySet::zeros`: the nonces' high halves, which the
native verifier refuses nonzero, and the grind bits). Not claimed: a
hiding leaf's salt lanes (witness), a real hash's pad blocks `j ≥ B`
(witness, unread), and every pad hash slot. A single-block class has no
closing lane-16 claim, and a class whose payload fills its closing block
no closing tail claim.

Every claim's point is a prefix of one squeezed point `ρ`: `ρ_low` the
first `cut_lg` coordinates, `ρ_high` the next `high_bits`, and the claims
of one kind share `ρ_low` (their instance sets are disjoint). A claim
with in-block constant bits `C` over the cut axis and instance box `B`
has

$$ \mathrm{value} = \tilde C(\rho_{low}) \cdot \mathrm{mass}_B(\rho_{high}), \qquad \mathrm{mass}_B(\rho) = \sum_{(h, j) \in B} eq(\rho, (h, j)), $$

the mass always the verifier's own number (`Accessor::mass`), the
constant's extension the verifier's where it is a tag or a `pad10*1`, and
an all-zero constant the zero claim. A per-block constant's value
`Σ_{(h, j) ∈ B} eq(ρ_high, (h, j))·C̃_j(ρ_low)` is the leaf itself, which
contracts the column over its distinct instance rows (`FixedVector::rows`):
the box's mass summed per row, each row's cut map contracted once. The
claim enters the selector as a `Carried` on the `Preimages` side
(instance factor the box's accessor at `ρ_high`, state weight the cut
map's pieces at `ρ_low`) and rides the split and the chain unchanged. A
zero claim on a challenge's bits (a grind's on `Hashes`: lane 1 of the
transcript output the first query challenge is squeezed from, lane 3 of
the one each row round's `α_i` is) is a `Hashes` claim, handed to the
`Hashes` selector after the split's carried `Y` half; one on a read
element's bits (a nonce's high half) is a `Preimages` claim. A deferred vector's
value is a `keccak.fixed_contract` leaf (`verifier-artifact-format.md`
§7.1, `matrix-catalog.md` §4.18); the framing and the label are the only
deferred vectors, and every other constant is the verifier's own number.
The points are prefixes of one squeezed point (`hash-function.md` §5.1).

**A pad slot carries no claim.** A fresh-sponge pad's `Preimages` past
block 0 is `Keccak-f(0)`, but nothing needs to say so. At a level its input has no
committed bit and no constant (`X = G·D + c`, §8), so it is zero whatever
the prover does, and the chain makes its `Y` and its `Preimages`
`Keccak-f(0)`. Outside a level (the bare statement over its own tables) a
pad input is free, and nothing reads it: **no tile on either side reads a
pad instance**. `HashLayout::of_query` refuses a layout whose tiles
would (`HashLayout::tiles_read_no_pad`), and
`regions_read_no_ghost_cell_and_no_pad_instance` (`region::tables`) checks
the same cell by cell on the fixtures. A filled pad moves no tile claim
and no fixed claim (`a_pad_input_is_free_and_moves_no_tile_claim`,
`morps-iop/tests/select_chain.rs`).

## 7. Regions

A **region** (a tile) is a set of cells of `X`, `Y` or `Preimages` a
consumer reads, addressed by local coordinates
(`morps_iop::keccak::region::layout::TileSpec`, each named by a `Reads` field):

| region | side | coordinates | extents |
| --- | --- | --- | --- |
| `Path.Hashes` | `Hashes` | `(bit, level, query)` | `256`, `path_levels`, `N_q` |
| `Path.Children` | `Hashes` | `(bit, level, query)` | `256`, levels `[1, path_levels)`, `N_q` — `Path.Hashes` one hash back along the level axis, lifted |
| `Path.Preimages.left`, `Path.Preimages.right` | `Preimages` | `(bit, level, query)` | `256`, `path_levels`, `N_q` — rate bytes `[0, 32)` and `[32, 64)` |
| `SC.Messages` | `Preimages` | `(bit, element, block)` | `128`, `8`, transcript blocks — over-covers |
| `SC.Challenges` | `Hashes` | `(bit, block)` | `256`, transcript blocks — over-covers |
| `SC.Accs` | `Preimages` | `(bit, block)` | `256`, the blocks `j ≥ 1` that open a call, one part a stretch of them — lanes 0–3 of block `j`, the accumulator |
| `SC.Digests` | `Hashes` | `(bit, block)` | as `SC.Accs` — lanes 0–3 of block `j − 1`, lifted one block |
| `PCS.Cols` | `Preimages` | `(bit, element, query)` | `128`, committed rows, `N_q` |
| `PCS.Caps` | `Preimages` | `(bit, entry)` | `256`, `2^{n_c}` |
| `PCS.Row` | `Preimages` | `(bit, element)` | `128`, `K` |
| `PCS.Sel` | `Hashes` | `(bit, query)` | position and child bits, `t` (§5) |
| `Leaf.Hashes` | `Hashes` | `(bit, query)` | `256`, `N_q` — lanes 0–3 of each leaf's last block |
| `App.Preimages` | `Preimages` | `(bit, hash)` | `2^10`, application hashes — each hash's 128-byte payload, local index `bit + 2^10·hash` |
| `App.Digests` | `Hashes` | `(bit, hash)` | `256`, application hashes — lanes 0–3 of each output, local index `bit + 2^8·hash` |
| `App.ChildState` | `Preimages` | `(bit, child)` | `256`, `K` — the two payload slots after the key's in each child's transcript's opening, local index `bit + 2^8·child` |

With `K > 1` children every tile but the application's two hash tiles
(an application is not per child) gains the child as its top `⌈log₂ K⌉`
coordinates. `SC.Messages` and `SC.Challenges` are the whole transcript
box: the consumer's weight is zero on the cells it does not read.
`Path.Children` and `SC.Digests` are the lifted tiles: node `(0, 0)` is
flat instance 0, so `Path.Children`'s piece is `Path.Hashes`' box over
levels `[0, path_levels − 1)` and the local index sits one level above it
(`Accessor::eval_pair`); `SC.Digests`' pieces are `SC.Accs`' boxes one
block back, and the local index one block above them. The two share one
local space, so a consumer claims both at one point.
`HashLayout::cells` is the specification of each tile's map and
`HashLayout::pieces` the derived accessors; `HashLayout::expressible`
decides the tiles a layout can be missing (`Path.Children` on a one-level
path). A leaf is one 16-byte symbol per committed row, `P`-rows then
`L`-rows, from byte 0 (the `hash` record's payload), so `PCS.Cols` is
every row, row `x` at payload slot `x`.

A region's map is affine in stretches, broken only where a run of rate
bits crosses a lane boundary the grid skips (lane 4 to 5, 9 to 10, 14 to
15); a ragged item count adds a second range on the block axis. So a tile
is a sum of parts over one local space and one in-block cell map.

### 7.1 One batch for all of them

The regions are read at different evaluation points — each consumer
brings its own — and are discharged by one λ-batch per side
(`morps_iop::keccak::region::select`): a batching sumcheck over the instance
axis alone, `ν` rounds, degree 2. Every piece of every region stays
inside one `2^{12}`-cell block, so a piece's weight factors as
`w(inst, cell) = f(inst)·π(cell)`; summing over the cells first leaves
one product of two multilinears in `inst` per claim. The batch stops at
the instance axis on purpose: a state weight handed to the Keccak chain
must vanish at the ghost cells, and an `eq` weight over a bound state
cube is supported on all 4,096, while a region's in-block `π` vanishes
there. So the landed claim leaves as the *terms* that define its weight,
and the chain's output layer reads them in closed form. A claim already
in landed form — the `Y` half of a `Preimages` split (§7.3), a
fixed-bytes claim — joins the next batch as a carried term.

### 7.2 The canonical accessor

Every region is an instance of one form, `morps_iop::keccak::region::Accessor`:
a list of **fields** (local coordinates), each with a padded width `lg`, a
range `[lo, L)` inside `2^{lg}` and a constant stride `c ≥ 1`, landing at

```
idx(x) = offset + Σ_f stride_f · x_f
```

over a table of `2^{bits}` entries; the region is the image of the box
`Π_f [lo_f, L_f)`, and `Accessor::new` checks the map is injective on it
and fits `bits`. A consumer's point `ρ` carries `lg_f` coordinates per
field, blocks in field order and LSB-first inside a block. The weight
and its extension at a
landing point `r` are

```text
w[idx]   = Σ_{x in the box, idx(x) = idx} Π_f eq(ρ_f, x_f)
w̃(ρ, r) = Σ_{x in the box} Π_f eq(ρ_f, x_f) · eq(r, idx(x))
```

**The closed form, for any constant stride.** `Accessor::eval` evaluates
the extension as a read-once branching program over the box's bits whose
state is the addition's pending value plus comparison flags per field, so
every local bit is read once and substituting the claim's point is exact
(the affine walk, [`affine-walk.md`](affine-walk.md), the CART `Affine`
node's operation 4, `docs/cart-format.md` §5.2). The program is a function
of the accessor alone, recorded and replayed at each evaluation
([`affine-walk.md`](affine-walk.md) §2.9). Its
product-form special case is: for a dyadic accessor — width `2^a`, stride `2^s`, length `2^m`,
offset `q·2^{s+m}` on an `n`-bit index —

$$\widetilde w(r) \;=\; \prod_{k=0}^{n-1}\phi_k(r_k),
\qquad
\phi_k(r)=\begin{cases}
\mathrm{eq}(\rho_{w,k},\,r) & 0\le k<a & \text{width}\\
1+r & a\le k<s & \text{gap}\\
\mathrm{eq}(\rho_{t,\,k-s},\,r) & s\le k<s+m & \text{length}\\
\mathrm{eq}(q_{k-s-m},\,r) & s+m\le k<n & \text{offset}
\end{cases}$$

`n` multiplications, with `eq(a, b) = ab + (1+a)(1+b)` in characteristic
2. A misaligned offset is a carry and a ragged extent a comparison bit;
a non-dyadic stride (such as a hash axis at its natural count) is a carry
of up to the stride. `Accessor::mass` is the box's eq mass at a point,
`Accessor::table` the prover's dense side, and `Accessor::eval_pair` the
extension of the 0/1 matrix `M[idx_self(x)][idx_other(x)] = 1` of two
accessors sharing a box — a shift (§6), a lifted tile, or the dense
unpack's pieces (§8.4).

### 7.3 The `Preimages` side

`Hashes = Y` is an object; `Preimages` is a relation, so a claim on a
`Preimages` region `R` splits by F₂-linearity:

$$\pi_R \cdot \textsf{Preimages} \;=\; \pi_R \cdot X \;\;\oplus\;\; (\pi_R \!\circ\! S)\cdot Y$$

with `S` §6's block shift — **on `Y`, not on `X`**. The split runs on the
*landed* claim, not per region (`morps_iop::keccak::region::split`): it takes
the one `(r, W, γ)` the `Preimages` batch produced, publishes a single
scalar `σ_X`, and the verifier takes `σ_Y = γ + σ_X`. Linearity commutes
with the batch, so the whole `Preimages` set costs one sumcheck, one sent
scalar and twelve rounds over the state cube that land the `X` half on a
point the commitment answers. The `Y` half must not bind the state cube
(§7.1's ghost-cell reason), so it keeps the landed weight's terms and
joins the next `Hashes` batch with the successor as its instance factor.

## 8. The committed layout

The level commits the permutation inputs `X` — but not as `X`. More than
half of the padded instance axis is pad slots and pad blocks, and most of
a block-0 state is zero fill, the tag and the zero capacity. The
committed witness is the dense string `D` of the **live lanes** of the
**real** instances, and

$$ X = G \cdot D + c $$

with `G` the unpack matrix (CART name `keccak.x_gather`,
`matrix-catalog.md` §4.14) and `c` a public constant
(`morps_iop::keccak::dense`).

### 8.1 The dense string `D`

**Order**: classes in index order, then a class's stretches in block
order, then each child's copy of the stretch, then block `j`, then real
hash `h < real`; pad hashes and pad blocks contribute nothing. A stretch
and its copies are one run of `D`, so the unpack matrix takes the child
as one more digit of one piece set (§8.4). Instance
`(class, j, h)` is padded instance `base + j·2^{lg_h} + h` of `X`. Within
one instance the live lanes are a prefix `0 ≤ l < L` of `l = x + 5y`,
lane `l` at dense offset `64·l`, bit `z` at `+z`
(`DenseLayout::lanes`), and `D` holds `X + c` there. A class's blocks
are cut into stretches of one `L` (`DenseClass::stretches`), the exact
runs of the live counts below merged by the rule after the table:

| instance | `L` | why the rest is not live |
|---|---|---|
| a shifted block (§6) | 25 | all 1,600 bits depend on the previous output |
| block 0 of a fresh-sponge class | `⌈min(payload_len, 128) / 8⌉` | lanes past the payload are zero fill, lane 16 is the tag (and on a one-block hash the padding), lanes 17–24 are the zero capacity |
| a `TRANSCRIPT` block that opens a call: block 0, and every chained block | `2·s`, `s` its filled payload slots (`absorb::Image::blocks`): block 0's the label's and the public item's, a chained block's the accumulator's two and its items' | the slots past the last item are zero fill, lane 16 is the schedule's framing (in `c`), lanes 17–24 are the zero capacity |

A transcript block's `s` is read off the placed image, so it is a
function of the schedule: the last slot an element fills, at least the
accumulator's two on a chained block, and on block 0 the label's and the
public item's slots whatever their bytes. A block inside a wide call
(the shifted ones) keeps all 25 lanes: its lane 16 is the previous
output's plus the framing.

**The merge rule** (`dense::merge`). Two neighbouring stretches, neither
holding block 0 nor of `L = 25`, merge at the larger `L` when the zero
lanes that adds cost one hash at most `MERGE_BITS = 64·10` bits,
`64·|ΔL|·blocks` of the smaller side; while any pair qualifies, the
cheapest merges first, the leftmost on a tie. The rule reads no hash
count, so a level's children cut alike and `D` at arity two is twice one
child's. The lanes a merge adds are zero in `X` and in `c` (an opening
block's `L` is at most 16, so lane 16 stays out), and `D` commits them.
The constant is swept: at 22 lanes every χ layer pays its cheapest merge
(the 8-lane run into the 10-lane one) and `S` loses a row; at 16 and 20
the counter application's keygen is refused, its second build's `Aux`
past the capacity the merged lanes leave. At `S` the 162 exact runs
of a child's transcript become 98 stretches for 12,160 zero bits (95
cells); at `S₂` 191 become 99 for 17,408 a child (136 cells).

**Self-check.** The packer (`dense::pack`) asserts, for every real
instance, that every bit it drops equals the corresponding bit of `c`.

### 8.2 The constant `c`

`c` is zero everywhere except lane 16, at two kinds of instance:

- block 0 of each real hash of each fresh-sponge class, holding that
  class's constant bytes: the tag at rate byte 128, and on a class with
  one block also `0x06` at byte 129 and `0x80` at byte 135;
- every real `TRANSCRIPT` block, holding the schedule's framing for that
  block (`absorb::Block::side`, lane 16 of `Image::fixed`): the rows of
  the framing vector (§6). At a block that opens a call lane 16 is not
  committed, so `X`'s lane 16 is the framing; inside a wide call it is
  committed and `D` holds `X + c` there, the previous output's lane 16.

Its multilinear extension at a point `(p_inst, p_cell)` has two parts
(`dense::constant_mle`, generic over `Ring` so the verifier traces it):

- per fresh-sponge class, the eq mass of the class's block-0 real
  instances times the eq sum of the set bits of that lane pattern, a
  closed form in a few dozen multiplications;
- the transcript's, the framing vector's extension: one
  `keccak.fixed_contract` call on the framing vector with the framing
  claim's own param (its box `h < real, j < B` and lane 16's cut map,
  `region::fixed::framing_leaf`), at `p_z ‖ p_inst`'s low
  `lg_h + ⌈lg B⌉` bits (`DenseLayout::framing_point`), times `eq` of the
  instance bits above them at the transcript's base. The box's local
  index is the instance index less the base, which the transcript's
  region is aligned to. The call is deferred: neither sent nor absorbed.

A claim `X̃(p) = v` becomes the claim row `(G·D)~(p) = v − c̃(p)` on the
unpack matrix, at the one place a claim on `X` becomes a claim row:
`RegionStatement::row` (`morps_snark::recursion::selector`), in the
claim's own ring, so the prover, the verifier and the recording all
apply it. There is one such claim a level, the witness layer's landing,
so one framing call more than the framing claim's own.

The framing claim (§6) still covers every real transcript block. At a
block that opens a call it is true by the commitment's form
(`Preimages = X`, lane 16 `c`'s); inside a wide call it binds the
committed lane.

### 8.3 Placement in the commitment

The committed bits are one contiguous run with no pattern
(`DenseLayout::witness`): a child verifier's `Aux` block first, when the
level has an SC consumer (128 bits per cell, cell `c`'s bit `u` at run bit
`128·c + u`, `DenseLayout::after_aux`), then `D` from run bit
`s = DenseLayout::start`. Run bit `i` is the region's `i`-th committed bit
in row-major order (`DenseBox`), and the region commits its box's whole
rows of `w·2^{log_cols}` bits, so run bit `i` is box bit `i`: dense bit
`d` at box bit `s + d`. `s` is a multiple of 64, so a dense lane is a box
lane.

**Why `Aux` first.** A parent reads its child's `Aux` through the views'
bit form lifted into the witness cube (`FrobeniusExpanded` under
`LinLift`), and a lift places a block at a multiple of its own width; at
the low corner, `D` sits on the block's unused columns.

**The box is virtual.** The power-of-two box is only the sumcheck's index
space: the commitment carries the region's committed rows (the first
`p_rows` of `2^{log_rows}`), and the box's rows past them are virtual
zeros (`ZkShape::pcs_shape`, `Pcs::build`). Nothing selector-shaped is
committed: `Sel` is a tile of `Hashes` (§5).

### 8.4 The unpack matrix `G`

`G` is a 0/1 matrix, rows over `X`'s `2^{ν + 12}` cells, columns over the
box bits, one 1 per dense bit. The verifier never evaluates it: its claims
are deferred and accumulated (`matrix-folding.md`), and the decider reads
its CART file (`dense::dense_gather_artifact_in`: the `z` axis a
replicated 6-bit block pair, the body a balanced `Sum` of one
`Affine::Pair` node per **piece**). A piece is a pair of accessors over
the same local coordinates with a stride per side —

| piece, per stretch of `n` blocks from `first` | local coordinates | row side (into `X`) | column side (into `D`) |
|---|---|---|---|
| full lane rows | `z < 64, x < 5, y < ⌊L/5⌋, h < real, j − first < n` | strides `1, 64, 512, 4096, 4096·2^{lg_h}` | strides `1, 64, 320, 64L, 64L·real` |
| partial lane row | `z, x < L mod 5, h, j − first` | as above, offset `512⌊L/5⌋` | offset `320⌊L/5⌋` |

plus each piece's base offsets; the `z` axis is the replication, so the
nodes are over lanes. A stretch of `L = 25` is one piece of full rows, a
transcript step's (`L = 2s ≤ 16`) at most two.

**Periods** (`dense::periods`). From each stretch in order, the group of
`k` consecutive stretches that repeats most often back to back (same `L`
and blocks; the most stretches covered, the shortest group on a tie) is a
period of `r` repetitions, and each of its stretches is one piece set with
the repetition `t < r` as one more field: row stride `4096·2^{lg_h}·P`
(`P` the period's blocks), column stride the period's dense lanes. `D`'s
order is unchanged, so the offset is affine in `t`. The Keccak chain's
χ layers are one period, 23 repetitions of three stretches
(`10×9, 14×1, 8×11` at `S`, `8×13` at `S₂`).

A field (`j − first` or `t`) is kept while the pieces' walks hold at
most `BLOCK_FIELD_CAP = 2^12` live states in all
(`morps_cart::affine::live`) and no more than one piece set a value would
walk in all, else cut one piece set a value. `G` is 54 pieces at `S` (a 6,608-byte file), 71 at
`S₂` (9,664 B). The prover
touches `G` in three places, and none may build a table over either
index: riders evaluate `G̃` at a point every round, a claim row evaluates
it at one point, and the streamed lincheck holds one weight a lane of 64
columns ([`sumcheck-kernels.md`](sumcheck-kernels.md) §5). Its
fold object `dense::DenseFold` takes the first two from the file's nodes
walked (`morps_cart::AffineMle`, read once a file and shared), the
applies from the file's body lowered to runs, and the column weight from
the dense layout's arithmetic. The nodes' sum depends on the local
coordinates alone, so a rider keeps it at its last local point and a round
that binds a replicated coordinate evaluates no node; the shared
evaluator keeps one too, for a claim row read twice
(`morps_cart::AffineMle::mle_after`).

### 8.5 The shape

The commitment's shape is searched over the dense witness
(`morps_snark::recursion::finder::dense_search_opts`): the rate pinned at 1/64
(`DEPLOYED_LOG_INV_RATE = 6`, so no encode cap), the default objective
(verifier permutations), full-width regions only (a region short of the
box's width would cut `G`'s pieces at every row), each priced at the
rows it commits. `D` is handed to the search as a patternless run, unit
128 (`DenseLayout::witness`), with `D` zero-padded to a multiple of the
unit.

**Checks.** The packer's self-check on every deployed test's states;
`G·D + c` against `X`, the column face against the transpose, and the
walks against the lowered applies
(`morps-snark/tests/dense_packing.rs`), and on a chained transcript
(`the_stretches_pack_and_unpack_a_chained_transcript`, `dense`); `c̃` against the dense table of
`c`; the deployed proof proved, verified, traced and
decided.

## 9. Open

1. **The tail stream.** Packing a fresh-sponge class's closing block
   without its zero tail would recover the permutations the sixteen-lane
   rule spends and the stranded lanes of the capacity; it needs a signed
   accessor offset. Build when the permutations matter.
