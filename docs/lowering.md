# The lowering: one pass from a child's artifact to its parent's statement

**Status: partly built.** Built: steps 1–6, the generic transcript
placement and the routing read off the numbering's roles, described in
§0–§4 and §8 as the code runs them, and a second group (§5, step 8). Not
built: the class-order move (step 7), the row's table on the tape (step
9), and the pieces of §2 still written by hand; §9 and §10–§12 are the
agreed design for those (`AGENTS.md` §9).

## 0. In brief

A parent proves "this child's artifact accepts this proof" by running
engines over claims on tiles of one Keccak table. **The lowering** reads
what those engines are, which tiles they claim, where each tile sits in
the table, and which matrices the parent declares, off the child's
artifact: its one query set (`morps_core::query::QuerySet`,
`docs/query-sets.md`) and the child's transcript image (`absorb::place` over `Tape::transcript`).
Its entry point is `morps_snark::recursion::lower::lower`, which returns
`Lowered`; the parent's prover and verifier both walk it. Every rule of
the walk is stated over the set (§4). The arithmetic half of the child's verifier
is the pass and the compile (`wiring::padded::views`,
`system::compile`), already a pass over the tape, and is not part of this
module.

## 1. What the pass takes and gives

```rust
// morps-snark/src/recursion/lower.rs
pub fn lower(hashes: &HashLayout, systems: &[&ScConsumer]) -> Result<Lowered, LowerError>;
```

**Input.** The children's layout, one walk a group (`HashLayout::of`,
`arity` children of one artifact, stacked over groups,
`HashLayout::stacked`, §5), and each group's verifier as the System step
that checks it (`ScConsumer`, built by the caller over the group's walk:
`consumer::Sc::of`, its `V` and `R` from a store at setup — past one
group the stacked SC file split by group, `cart::split_in` — or from the
extraction in the case and the finder). Another count of System steps is refused
(`LowerError::Groups`). The child's key cells take the
parent's own key; the child's state inputs are committed cells of its
block, tied to what it absorbed and nulled by its validity flag
(`docs/recursion.md` §7.2, §8); the pass reads neither.

**Output.** `Lowered` (§3): the Keccak table's layout with every tile the
steps claim, the steps in order, the table's deferred vectors, and the
parent's matrices numbered. The parent's transcript is a function of it:
the public item, the steps in list order, then the selector pipeline's
fixed phases (`docs/selector-level.md` §3), then the statement's folds.

`lower` plans each group's walk (`of`, §4.3), checks that every query
step's fold `α` is copied by its group's System step's block (S6,
`LowerError::Alphas`), lists the steps (§5.5), keeps the layout's
deferred vectors (`region::fixed::vectors`) and numbers the matrices
(`Matrices::of(G)`, M1). The setup (`cache::objects`), the case (`with_case_of`) and the finder each call it
once; a case (`case::CaseShape`) holds its `Lowered`, and
`deployed_statement` reads the statement's layout, steps, numbering and
vectors off it. A stand-in (the base child, the selector fixtures) holds
`Lowered::stand_in`: one stand-in on every expressible tile, not lowered.

## 2. What is still written by hand

About 190 code lines encode a child's verifier without reading it off
the artifact:

| piece | where | why it is still by hand |
| --- | --- | --- |
| the operands' binding to their placements, with the row's fill rule (`docs/zk-lincheck.md` §5 D1) | `morps-iop/src/keccak/region/layout.rs`, `read_tiles` | §8 item 1: the walk lives in `morps-iop` |
| the hash-record tile builders (T3–T5) and `dims` | `layout.rs` (`pcs_cols`, `leaf_hashes`, `leaf_queries`, `path`, `path_children`) | written per tile; their query axis is the query count |
| each matrix role's call, own cubes, host order and fold statement (M2–M4) | `morps-snark/src/recursion/selector.rs` (`route`, `own_dims`, `host_order`, `fold_statements`) | the orders are read off the numbering's roles (§8 item 7); what a role's object is stays a `match` on the role |
| `Sc::row_map` (A3), `claimed`, `fold_alphas` | `consumer.rs`, `selector.rs` | A3 is a rule by decision (§11 Q2) |
| the class-index rules H4 and F1 (`PATH_NODES`, `LEAVES`, `TRANSCRIPT`) | `morps-iop/src/keccak/classes.rs`; `region/fixed/{framing, spec}.rs` | rule H4 kept by the owner (§6 choice 1); `ClassKind` not built |

## 3. The output type

```rust
// morps-snark/src/recursion/lower.rs
pub struct Lowered {
    pub hashes: Arc<HashLayout>,     // the Keccak table: classes and every tile
    pub fixed: Arc<[FixedVector]>,   // the table's deferred vectors
    pub steps: Vec<Consumer>,        // the plan's steps, then the System step (S3)
    pub matrices: Matrices,          // the parent's numbering (M1)
}
impl Lowered {
    pub fn stand_in(hashes: Arc<HashLayout>) -> Self;
    pub fn config(&self, unpack: &UnpackMatrix) -> Result<ProofConfig, String>;
    pub fn systems(&self) -> Vec<&ScConsumer>;
}
pub struct Matrices { pub params: Params, pub systems: Vec<ScTriple<usize>> }
impl Matrices {
    pub fn roles(&self) -> Vec<(usize, Role)>;   // M1, numbering order
    pub fn routed(&self) -> Vec<(usize, Role)>;  // M2: taken, then hosted
}
pub enum Role { Unpack, Map, Views(usize), System(usize), Rest(usize) }
impl Role { pub fn hosted(self) -> bool; pub fn absorb(self, at: usize) -> Absorb; }
pub enum LowerError { Groups(usize), Alphas(String), NoPath, OneLevel, Dims(String) }
pub fn of(layout: &HashLayout) -> Result<Vec<Consumer>, LowerError>;    // S3
pub fn path(layout: &HashLayout) -> Result<PathDims, LowerError>;      // S2
pub fn set(layout: &HashLayout) -> Result<SetStep, LowerError>;        // S1, S6
```

A step is a `Consumer` (`Query(SetStep)`, `Path(PathDims)`,
`Sc(ScConsumer)`, `StandIn`); its tiles are not carried on the step: the
adapters read the walk's ids off the layout (`HashLayout::reads`), which
is the same thing at one group.

**The layout** (`morps-iop/src/keccak/region/layout.rs`). A layout holds
its tiles as a list of `TileSpec` (name, side, class, bit granularity,
the cut-map `Tile` built once with the child axis, and the transcript
`run` it was cut from, if any). `TileId` indexes the list;
`HashLayout::{cells, pieces, lift, local_bits, expressible, spec}` take
it, and so do `HashTables`, `ClaimSet`, the selector and the consumer
adapters. `Reads` names each tile by the set's operand it is:
`node_digest`, `node_child`, `node_left`, `node_right` (the paths, T5),
`duplex_msgs`, `duplex_challenges`, `duplex_accs`, `duplex_digests`
(the child's transcript, T6),
`payload` and `digest` (the leaves, T3, T4), `cap` (the root, T1), `u`
(the message, T1) and `positions` (T2). The list is in figure order,
which the stand-in's list and the census read. The layout keeps the set
it was walked from (`HashLayout::query`).

```rust
pub struct Run { pub first: usize, pub items: usize, pub per_block: usize }
impl Run {
    pub fn sent(image: &Image, elems: &Range<usize>, per: usize) -> Result<Self, String>;  // T1
    pub fn squeezed(image: &Image, chals: &Range<usize>) -> Result<Self, String>;          // T2
}
impl ZeroRun { fn boxes(image: &Image, zeros: &[ZeroBits]) -> Result<Vec<Self>, String>; } // Z1
```

`HashLayout::of(tape)` is `of_query` over the tape's one query set. A
fixture writes its `QuerySet` by hand (`region::opening::schedule`) and is
planned by the same `of`.

**The witness** is `honest::hashes(layout, children)`: every class in
class order, each child's in its own copy of the axis
(`sponge::Layout::region`); a fresh-sponge class is
the run's recorded hashes of its tag in the order made
(`ChildRun::classes`), the transcript class each child's sponge as its run
recorded it (`ChildRun::transcript`), every one its permutations' inputs
and images ([`setup-phase.md`](setup-phase.md) §3.2);
each class's counts are checked against the layout.

## 4. The rules of the pass

The walk reads the child's one query set and its image. Each rule says
what a part of the set becomes.

**W0. Refuse what no rule takes.** A child of other than one query set is
refused (`HashLayout::of`); a set has no part without a rule.

### 4.1 Hash classes

| rule | statement | code |
| --- | --- | --- |
| H1 | A set's leaves are a fresh-sponge class: `MERKLE_LEAF`, payload `16·rows` bytes, salted iff the set is, one instance a query, in each child's copy of the axis | `classes::of` |
| H2 | A set's paths are a fresh-sponge class of the node hash: `MERKLE_NODE`, `left ‖ right`, 64 bytes, unsalted, `q·L` instances, node `(d, q)` at `d + L·q`, times the arity | `classes::of` |
| H3 | Each child's transcript is one instance of the transcript class: `image.perms()` blocks, tag 0, unsalted; its shifted blocks and its calls are read off the image (`Layout::with_calls`) | `classes::of` |
| H4 | **Class order**: path nodes, then leaves, then the transcript (`PATH_NODES`, `LEAVES`, `TRANSCRIPT`) | the class constants |
| H5 | Classes with equal `(kind, tag, payload, salt)` merge across the children of one artifact (the child axis) | `classes::of` |
| H6 | Padding: each class and the axis to powers of two, aligned to own size | `sponge::layout` |

### 4.2 Tiles

A tile is an operand of the set that some step reads, placed where the
hashes put it, built by `Tile::rate_bits` or `item_tile` from numbers the
set and the image give.

| rule | operand | tile |
| --- | --- | --- |
| T1 | the root or the message, a run of read elements | `Preimages`, the transcript class: a run of items of `per` elements from slot 0 of its first block, `8 / per` a block, none across one (`Run::sent`); refused if the image places it otherwise |
| T2 | the positions, bits `0..log_domain` of the query challenges | `Hashes`, bit-granular, `(bit, query)`: challenges two a state from one state (`Run::squeezed`), bits `0..len` of the low lane, the bit axis padded to the width the consuming engine declares (`QueryDims::period_lg(len, lg K)`); refused if the image places it otherwise |
| T3 | the columns | `Preimages`, the leaf class, payload slot `e` of instance `q` |
| T3′ | the siblings, or the salts | no tile: the unselected half of the node preimage, or lane 16; bound by the hash (§10) |
| T4 | the leaves' digests | `Hashes`, lanes 0–3 of `Y` at the hash's last block, `(bit, query)` |
| T5 | the paths | four tiles on its node class: the digest and the preimage halves at bytes 0 and 32 over `(bit, level, query)`, and the digest one tree level back, lifted (`Path.Children`, needs two tree levels) |
| T6 | a child's transcript, read by its System step | `SC.Messages`: every slot of every block on `Preimages`; `SC.Challenges`: lanes 0–3 of every block on `Hashes`; whole box. `SC.Accs` / `SC.Digests`: lanes 0–3 of each block that opens a chained call on `Preimages`, and of the block before on `Hashes` |
| T7 | any tile at arity `K > 1` | the child as the top `⌈lg K⌉` coordinates, stride one child's instances in the tile's class |
| T8 | one operand read by two steps | one tile, two claims (`PCS.Sel`) |

The fold's point is not placed: rule S6 reads it by challenge index, so
the layout holds no round run.

### 4.3 Steps

| rule | statement | code |
| --- | --- | --- |
| S1 | **One query-set step a set**: the cap entry and the code at the positions, the fold and the two comparisons, at the dimensions the set gives | `lower::set` |
| S2 | A set's paths are one `Path` step; refused at one tree level (`OneLevel`); a cap at the leaves is refused (`NoPath`) | `lower::path` |
| S3 | **Step order**: the query-set step, the path step, then the System step | `lower::of`, `lower` |
| S4 | **An engine's claims are in the engine's order** (`Query`: row, cols a child, cap, top, sel; `Path`: left, right, children, leaf, sel; `System`: challenges, messages): the order belongs to the adapter | `Path::tiles`, `Query::tiles`, `Sc::tiles` |
| S5 | A comparison's side no engine claims (the path's top) is a tile claim at the check's point, made by the step that owns the check | `Query::claims` |
| S6 | The set's point, the child's challenges, is read at the System step's block cells that copy them, by index; refused at setup if no cell copies one | `fold_alphas`, `ScShape::challenges_of`, `LowerError::Alphas` |
| S7 | The System step is `ScShape::of` over the child's plan, its tiles T6 | `case::sc_consumer` |

### 4.4 Zero and fixed claims

| rule | statement | code |
| --- | --- | --- |
| Z1 | Each of the set's zero claims (`QuerySet::zeros`: its nonces' high halves, its grinds' bits) is a claim on `Preimages` for a read element and `Hashes` for a challenge, at the image's placement; claims on the same rate bits of consecutive blocks on one side are one box, boxes in check order | `ZeroRun::boxes` |
| F1 | Fixed-bytes claims per class: capacity on every class; lane 16 and the tail on fresh-sponge classes; framing and label on the transcript class; then the zero boxes; kind-major, then class, then span | `Kind::applies`, `try_specs` (`region/fixed`) |

### 4.5 Matrices and the arithmetic

| rule | statement | code |
| --- | --- | --- |
| M1 | **Numbering**: the statement's own (the unpack matrix 0, the map 1), then System step `g`'s three at `2 + 3g` (its views' bit form, its `level.system`, its `R`'s bit form); each entry carries its `Role` | `Matrices::{of, system, roles}`; `Lowered::config` builds the configuration in that numbering |
| M2 | **Routes** of owed claims: the matrices the statement takes entirely (map, `level.system`, `R`), in numbering order, then the hosted ones (unpack, views); each absorbs by its role (`Role::absorb`: the map the chain, step `g`'s `level.system` fold `g`, `R` the step's short sumcheck, a hosted matrix its host's rows) | `Matrices::routed`, `RegionStatement::{routes, route}` |
| M3 | **Folds**: one fold a folded matrix (each `level.system`) in numbering order, then one an owed cube (`owed::OwedPlan`) | `RegionStatement::fold_statements` |
| M4 | **Hosts**: the hosted matrices in numbering order, each with its host's order (the witness layer's for the unpack matrix, the step's for its views); the folded set the taken ones at their own cubes, in numbering order | `RegionStatement::{hosted, per_host, host}` |
| A1 | The dataflow and relations: `padded::views`, then `system::compile` | `morps_snark::{wiring, system}` |
| A2 | A deferred leaf call is an owed claim, routed by M2 or folded by cube; an expanded call is gates in the parent (`Role::Expanded`) | `owed::OwedPlan::of`, `wiring::padded` |
| A3 | **`pcs.row_mle`** (`Role::Parent`): the parent scalar `U`, proved by the `ũ` term on the System step's `SC.Messages` at the element where the set's message starts | `Sc::row_map` (a rule: the link from the call to the table is not on the tape, §11 Q2) |

`Lowered::config` refuses a views matrix that does not fit
the parent's cubes and a System step whose index is not the numbering's;
`level.system` and `R` sit at their own cubes (`Placed::Own`). A parent
with a System step commits no child; one without takes two.

## 5. Several children, and a child under another artifact

Built; §5.11 says what is left.

A **group** is the children of one artifact. Arity `K` of one artifact is
the built case: one group. A child under another artifact is a second
group. This section is the design of one
level over `G` groups, each with its own walk and tiles, verified by
one `System` step whose `V` and `R` are one object each across groups
([`stacked-groups.md`](stacked-groups.md)).

**Per child, per group, shared:**

| object | one per | why |
| --- | --- | --- |
| a transcript class instance, its framing fixed claims | child | each child's transcript is its own hash |
| a fresh-sponge class, the transcript class, the framing and label vectors | group (G3) | `K` children of one artifact have one query set and one schedule |
| tiles | group, with the group's child axis (T7) | |
| query-set and `Path` steps | group | each runs one child shape (`docs/recursion.md` §10.3, §10.4) |
| `level.system_g` | group | its children's compiled system |
| the `System` step, `V` and `R` (stacked, §5.4) | the parent | one run over every group's children (`stacked-groups.md` §1) |
| the `Aux` run's block and the statement block's window | group (§5.3) | |
| the unpack matrix, the map, the selector pipeline, the chain, the statement's folds | the parent | one Keccak table |
| the key | the parent (§5.7) | |

At `G` groups the level declares `3 + G` matrices: the unpack matrix,
the map, `V`, `level.system_g` at `3 + g` and `R` at `3 + G`; 6 at two,
and at one group today's `(2, 3, 4)`.

### 5.1 Groups in the workload and the lowering

The children stay one list in **slot order**, group by group; the layout
says which slots are which group's.

```rust
// morps-iop/src/keccak/sponge.rs: one group's copies on the instance axis (built)
pub struct Axis { pub base: usize, pub lg: usize, pub first: usize, pub one: usize, pub copies: usize, pub lg_copy: usize }
pub struct Layout { pub nu: usize, pub instances: usize, pub classes: Vec<ClassRegion>, pub groups: Vec<Axis> }
impl Layout {
    pub fn stacked(parts: Vec<Layout>) -> Self;                         // G1
    pub fn region(&self, g: usize, class: usize, child: usize) -> usize;
    pub fn group_of(&self, region: usize) -> usize;
}

// morps-iop/src/keccak/region/layout.rs: what one group's walk read (built)
pub struct Walk { pub query: QuerySet, pub transcript_blocks: usize, pub framing: Framing, pub zeros: Vec<ZeroRun>, pub arity: usize, pub reads: Reads }
pub struct HashLayout { pub lay: Layout, pub bits: usize, pub groups: Vec<Walk>, /* tiles, halves, successor, fixed: every group's */ }
impl HashLayout {
    pub fn of(tape: &Tape, keyed: Keyed<'_>, arity: usize) -> Result<Self, String>;   // one group, as before
    pub fn stacked(parts: Vec<HashLayout>) -> Result<Self, String>;                    // G1, G2
    pub fn slots(&self, g: usize) -> Range<usize>;                                     // group g's children in slot order
}

// morps-snark/src/recursion/lower.rs
pub fn lower(hashes: &HashLayout, systems: &[&ScConsumer]) -> Result<Lowered, LowerError>;
// morps-snark/src/recursion/consumer.rs
pub fn groups_of(consumers: &[Consumer]) -> Vec<usize>;   // a step's group: its kind's rank (S3)
```

- `Layout`'s `copies`, `lg_copy` and `one` are each group's `Axis`'s;
  `Axis::lg` is the group's window and `Axis::first` its first region.
  `HashLayout`'s per-child facts (`query`, `framing`, `zeros`, `arity`,
  `reads`, `transcript_blocks`, and `lg_k` and `dims` with them) are each
  group's `Walk`'s. Tile ids are global, `HashLayout::groups[g].reads`
  names group `g`'s, and a tile's `class` is its region in the stacked
  list. A layout is built from one walk (`HashLayout::of`, `Layout::copies`
  and `with_calls` refuse two groups) and then stacked.
- `DeployedWorkload<K>` keeps `children: [Child; K]`, `K` the
  total, and its `layout` is the stacked one; `group_files` are each
  group's first child's files. A fixture builds it with
  `workload_grouped(children, arities, ..)`: one `HashLayout::of` a group
  over its first child, then `HashLayout::stacked` (a stack of one layout
  is that layout). `workload_over` is `workload_grouped` at one group.
- The caller builds group `g`'s `System` step over the stacked layout's
  walk `g` (`Sc::of(layout, g, ..)`, index `Matrices::system(g)`).
  `lower` takes one a group, in group order, and refuses another count
  (`LowerError::Groups`).
- A list holds one step of each kind a group, in group order, so a step's
  group is its rank among its kind (`groups_of`); the adapters read
  `layout.groups[g].reads`, and each step gets its group's context
  (`ScProving`, `ScChecking`, one a group). `claimed` refuses a second
  step of a kind in a group.

### 5.2 The hash layout

| rule | statement |
| --- | --- |
| G1 | **Groups on the instance axis**: each group's window (its classes, `K_g` copies, `2^{nu_g}` instances) is placed whole, in group order, at the next multiple of its own size past the window before. Every class region and every tile of group `g` moves by `base_g` instances; nothing inside a group moves. `nu` is the last window's end's `log₂`. One group sits at 0 (`Layout::stacked`, `HashLayout::stacked`). |
| G2 | **No tile crosses a group**: every instance a tile of group `g` reads is a real one of group `g`'s regions (`tiles_read_no_pad`, which `HashLayout::stacked` runs). |
| G3 | **Classes stop merging at the group** (H5): each group keeps its own path, leaf and transcript classes, even when two agree on `(kind, tag, payload, salt)`. The class constants (H4) are indices inside a group: group `g`'s transcript is region `Axis::regions.start + TRANSCRIPT`. |
| G4 | **Fixed claims a group** (F1): each group's list as before over its own classes, framing and zero boxes, groups in group order (`FixedClaimSpec::group`). A per-block kind's vector is keyed by `(group, kind)`, so each group has its own framing and label vectors, and `framing_leaf` takes the group. |
| G5 | **The scale** (`Live`, `docs/recursion.md` §8) keeps each group's own scale over its copies (`Live::group`), which a box of group `g` is scaled by. The axis's scale (`Live::at`, `Live::on`) is the table of every copy slot's flag at the finest copy, $$ 2^{\min_g lg\_copy_g} $$ instances, a group's flag repeated over its copy's slots, zero outside every group, one on group 0's application class (G8) (`Live::stacked`). At one group the table is the group's flags, so the code and its nodes are as before. |
| G6 | **`c̃`** (`dense::constant_mle`) is the sum of each group's part times $$ \mathrm{eq}(\rho_{\ge nu_g},\ base_g \gg nu_g) $$, each part with its own framing leaf at its own `framing_point(g, ·)` and its own group's scale. A group that fills the axis has no factor and no sum, so at one group the expression is the previous one, node for node. The statement makes one framing leaf call a group. |
| G7 | **`D`'s order** (`docs/hash-layout.md` §8.1) is group by group, each as today. |
| G8 | **The application is group 0's** ([`business-logic.md`](business-logic.md) §5.4): its class is added to group 0's layout before the stack (`HashLayout::with_application`), its rows are the high half of group 0's rows in the `System` step, and every group has its own `App.ChildState` tile (`HashLayout::stacked`, `GroupApp`), the tiles in slot order in `R`'s child-state block. An application on another group is refused. |

### 5.3 The witness and the committed block

**The `Aux` run.** Group `g`'s children's `Aux` is today's stacked run
(child `c` at `c·2^{nu_cells_g}`, the last at `capacity_g` cells), placed at
cell `a_g = g·K·2^{nu_cells}`, `nu_cells` the widest group's, so the
group is the top coordinate of `V`'s columns (`stacked-groups.md` §3); a
group's run past `a_{g+1}` is refused. `D` starts after the last group's
run. One type holds it:

```rust
// morps-snark/src/recursion/proof.rs
pub struct AuxRun { pub groups: Vec<AuxBlock> }
pub struct AuxBlock { pub at: usize, pub nu_cells: usize, pub arity: usize, pub capacity: usize }
```

`capacity_g` is per group, and only the last group's is free: an
earlier group's is the gap to the next group's block,

$$ c_g = a_{g+1} - a_g - (K_g - 1)\, 2^{nu\_cells_g} , \qquad g < G - 1 , $$

the widest `AuxRun::of` admits (`AuxRun::capacities`). The case takes the
last (`case_shape(of, pcs, capacity)`, `Lowered::aux_run(lens, capacity)`,
`CaseShape::aux`), and so does the finder (`find_case`, and `widest`,
which searches the last group's); the setups hold every recorded one to
the run (`setup::capacities_recorded`,
[`family-setup.md`](family-setup.md) §4).

**The statement block** is the groups' stacked blocks
(`ScShape::stacked_len`) laid out the same way: group `g`'s at cell
`o_g = g·2^w`, `w` the widest group's `lg_f + lg K`
(`sc::Stack::lg_window`). `StatementHost::cells` is the end, and
`cell_claims` is `G`: one block claim a group, since a block claim's
value is one sent element (`pads::shape::record_source`).

**Each block claim covers the whole block from `z_cell(0)`**, as the
opening batch requires (`pads::batch::opening_batch`). The `System`
step leaves group `g`'s claim at its point `s_g` (`w_g = lg_f_g + lg K`
coordinates); the statement extends it with the bits of `o_g ≫ w_g` as
constants over the coordinates above:

$$ \tilde B(s_g \,\Vert\, \mathrm{bits}(o_g \gg w_g)) = \tilde B_g(s_g) . $$

The block's MLE at Boolean high coordinates is the aligned window's, so
the batch, the opening and its verifier are unchanged. At one group there
are no coordinates above.

### 5.4 Placement

`V` is at the level's low corner (`Placed::Master`): past one group it is
the groups' views on a block diagonal of distinct blocks
(`matrix::Stacked::of_blocks`), each group's `V` re-indexed to the widest
group's row bits, the group coordinate above the view bits and above the
widest group's cell bits, one CART file (`cart::stacked_artifact`, one
digest). `R` is carried at its own cubes, the groups' columns stacked by
element (`consumer::StackedMats`). `ScBits::{lifted, lin}` hand them in
numbering order. `Placed` is `Master` or `Own(r, c)`: stage 1's column
block placement is deleted, with its prover-key codec tag and its
hosting check. A group of several children past one group is refused
(`sc::Stack::of`), since `V`'s group sits above the child.

### 5.5 The steps

**S3 at `G` groups**: every group's query-set step, in group order, then
every group's `Path` step, then the one `System` step over every group
(`consumer::ScStep`). At one group this is today's order. Each query step
reads its group's tiles and its group's `α` (S6) off its group's window;
the `System` step reads every window, every group's tiles, and the
level's riders, `R` claims and joins (the `ScChecking` of group 0, the
step's rank; the others carry their query step's `α`).

| what | must hold | why it holds |
| --- | --- | --- |
| every step's challenge | squeezed after all of its own messages; no step's check reads another step's messages or challenges | each step is today's engine call; a group's values come from its own committed window or from this step's wire. Two public-coin steps on one transcript compose with their errors summed. |
| group `g`'s `α` (S6) | the cells of group `g`'s block that copy its child's challenges | the block is committed before the cap, so the order of the steps does not reach it |
| child and group bound last (`docs/recursion.md` §10.3) | `r_c` and `r_g` after every `ũ` stream of every group | the child and group rounds follow the shared rounds, on which every stream lands (`stacked-groups.md` §13) |
| the selectors' points | after every tile claim of every group | every step runs before the pipeline |
| the folds' weights | after every owed claim of every group | every `System` step runs before the pipeline, and the folds run after it |
| a joined claim on `R` or `V`'s rows | rides the `System` step, from its child's window | §5.6's route rule |
| G2, G5 | group `g`'s tiles and scale read only group `g`'s instances | the stacked layout's refusal; a scale test at two windows |
| §5.3 block claims | group `g`'s claim is its window's MLE | the identity above; a statement test at two groups |

### 5.6 Routes and joins

| role | `Absorb` | takes |
| --- | --- | --- |
| `Rest` | `Short` | any group's children's claims on the stacked `R`, on the `System` step's rounds and short sumcheck |
| `Views` | `Rows { host: V }` | any group's children's claims on the stacked `V`, a late rider on the step's rounds and the lincheck |
| `System(g)` | `Fold(g)` | any group's claims on `level.system_g`, a committed stream of fold `g` |
| `Map` | `Chain` | any group's claims on the round map |
| `Unpack` | `Rows { host: unpack }` | any group's claims on the parent's unpack matrix |

The step's joins are indices into the level's one owed list (group by
group, child by child, call by call; `sc::Stack::owed`). A claim on an
object a route takes joins whichever group's child makes it. Stream
groups and late-rider pairs agree on `(group, child)`. The folds (M3) are
each group's `level.system_g` in numbering order, then the cubes.

**The test shape's accumulator** (§5.10), from objects by group:

| group | child's objects | joins | cube |
| --- | --- | --- | --- |
| 0: a proof of `S` | `unpack_S`, map, `V_S`, `sys_S`, `R_S`, `fr_S`, `lb_S` | map (`Chain`), `sys_S` (`Fold(0)`) | `unpack_S`, `V_S`, `R_S`, `fr_S`, `lb_S` |
| 1: the base child `B` | `unpack_B`, map, `sys_B`, `fr_B`, `lb_B` | map, `sys_B` (`Fold(1)`) | `unpack_B`, `fr_B`, `lb_B` |

Measured: **(6, 8)**. `R_S` folds apart because group 0's child is a
proof of the one-group `S`, whose own `R` is not this level's stacked
`R` (stage 1, `(8, 7)`, joined it only because its `R_0` was `R_S`;
`stacked-groups.md` §8).

### 5.7 The key source

Every child is proved under the parent's key, its family's
(`docs/recursion.md` §7.2, [`family-key.md`](family-key.md) §3): both
groups' key rows tie the child's absorbed key to the parent's public
input. The test records the parent once under a placeholder key, takes
the key `K` of its family `{S, B, the level}`, and proves both children
again under `K` (the proof of `S` through `S`'s setup `under(K)`, the base
child with `base_child(label, &K, ..)`), as
`a_proof_verifies_a_deployed_proof_and_the_decider_decides_it` does over
`{B, D, L₂}`. No row of the statement changes.

**The child's mode** does not enter the lowering: a child is data
(`honest::Child` names no mode), and its plan, views and fill
(`honest::plan`, `case::deployed_sc_over`, `honest::filled`) read its tape,
on which its salted leaves and pad terms are. The groups may be of
different modes ([`mixed-modes.md`](mixed-modes.md)). The statement reads
the `ScConsumer` alone.

### 5.8 The artifact and the decider

The level part records the groups ([`verifier-artifact-format.md`](verifier-artifact-format.md) §10.0): each
group's role in the level's family, its arity, its children's mode and
its capacity, and `G` block slots in the walk. A decider runs the tape,
whose calls name every object by digest and placement, and holds the
groups to the family at admission (F5, F6, F8); a setup reads them to
load each group's children from its role's artifact, at any group list
([`family-key.md`](family-key.md) §9, [`family-setup.md`](family-setup.md)
§6).

The parent's files hold one entry a group (`Below::Groups`, each a
`BelowGroup`: its group's matrices and its first child's files, and past
one group the stacked `V` and `R`, `consumer::StackedMats`),
and the walks over them (`ChildFiles::faces_of`, `with_all`,
`cache::store_files`) walk the tree depth first. The contractions' tables
(`owed::Tables`) are made per call on first use, so one set serves
several roots.

### 5.9 What does not move at one group

At one group every function above computes today's values in today's
order: the layout is the group's (base 0, no tile or class moves); the
fixed list is the group's, its vectors keyed `(0, kind)`; the scale's
table is the group's flags and `c̃` has no indicator; the steps are `[Query, Path, Sc]`; `Matrices::of(1)`;
the views are `Master`; the `Aux` run and the block start at 0 with no
coordinate above; the stacked run has no group coordinate (`γ = 0`, one
row factor, the shape's own columns, no scaled tie block) and reads
today's tables in today's order. So no tape node,
artifact byte, key or proof byte moves, which the pins of `S`, `S₂`, the
clear chains, the deployed proof and the Python KATs prove.

### 5.10 The test shape

A level of two groups, arity 1 each, padded, at a shape its caller
states and the finder finds over it (pinned beside it, as
`over_deployed_shape` is):

- group 0: a proof of `S`;
- group 1: the base child `B` (`fixtures::base_child`), the smallest
  honest child under another artifact: its workload is the `ν = 6`
  duplex, it has no `System` step, and the deployed proof already lowers
  it. A proof of `S₂` would need `S₂`'s keygen and an arity-2 group at an
  offset (§5.4). A proof of `S` under another label is not another
  artifact.

It is proved through the harness at
`PcsShape { n_rows: 63, p_rows: 55, log_domain: 15, n_queries: 31, grind_bits: 16, l_rows: 7, log_rows: 6, log_cols: 9, .. }`,
the finder's over it; verified natively; its artifact recorded again over
its proof is the one its shape derived; it is decided from files; and a
sampled tamper sweep over its proof file is refused
(`fixed_point::a_level_of_two_groups_verifies_and_is_decided`, its census
pinned). An unused slot of either group holds that group's dummy
(`honest::dummy(shape, sc, (lay, g), ..)`, over the group's own classes,
its flag zero in its group's scale); the test does not exercise it.

| level | own Aux | verifier muls | FS blocks | proof B | stream B | D bits | committed rows |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `S` | 5,474 | 7,357 | 933 | 73,912 | 48,624 | 1,034,688 | 34 |
| over `B` alone (`chain::first`) | 5,218 | 7,088 | 936 | 70,040 | — | 953,728 | 29 |
| two groups, stage 1 | 6,835 | 9,219 | 1,103 | 96,376 | 56,704 | 1,988,288 | 63 |
| two groups, stacked | 6,604 | 8,932 | 1,067 | 95,176 | 55,504 | 1,988,288 | 63 |

### 5.11 Left

- `chain::stats` reports group 0's System step's `sc` and `lg_f`.
- The level part records no group list (§5.8).
- An application at two groups and a group of several children beside a
  second group (`sc::Stack::of`) are refused. A child of another mode is
  built ([`mixed-modes.md`](mixed-modes.md)). A join on the stacked `V` or `R` at a two-group fixed point
  is not checked: no such fixed point exists (`stacked-groups.md` §8).
- The Python mirror has no two-group fixture.

## 6. The layout choices the rules state

Each place where a layout makes a choice a generic rule would not make by
itself is a stated rule:

| # | choice | rule |
| --- | --- | --- |
| 1 | Class order: path nodes, leaves, transcript | H4 (a move to descending aligned size is step 7, §11 Q1) |
| 2 | Each engine's claim order | S4 |
| 3 | Step order: query set, path, then the System step | S3 |
| 4 | Zero-claim boxing: same bits, consecutive blocks, one side, tape order | Z1 |
| 5 | Matrix numbering and route order | M1, M2 |
| 6 | Dense packing order: classes in index order, then block, then hash (`docs/hash-layout.md` §8.1) | follows H4 |
| 7 | Stand-in tile order: `Preimages` first, figure order | the fixtures' (`Lowered::stand_in`) |
| 8 | `PCS.Sel`'s bit axis widened to the engine's `period_lg(log n, lg K)` | T2 |

## 7. Efficiency

Each batching the parent does is yielded by a rule:

| batching | rule |
| --- | --- |
| one query point shared by the cap lookup, the fold's binding of the columns, the checks and the query-axis sumcheck | S1 |
| the cap term joined to the outer phase by `λ`, the code at every query in one query-axis sumcheck, one claim on the position bits | S1, inside the engine |
| one steering zerocheck over every tree level and query, children by lengthening the query axis | S2 (the engine's `lg_k` form) |
| one selector run a side for every tile claim, the fixed-bytes claims carried | the pipeline takes all claims of all steps |
| the successor: one carried `Y` half a class with blocks | per class (`docs/hash-layout.md` §6) |
| the dense packing of live lanes of real instances (`X = G·D + c`) | per class kind and payload (`docs/hash-layout.md` §8.1) |
| `PCS.Sel` bit-granular, never packed | T2 |
| `α` read off the SC block's point cells, no new committed cell | S6 |
| owed claims joined to the parent's own host or fold of the same call, else one fold a cube | M2 with `owed::OwedPlan::of` |
| `SC.*` tiles over the whole transcript box | T6 |

A second group (§5) would pay its own `System` step, its own vectors and
its own accumulator entries.

## 8. Where it lives

1. **The walk lives in `morps-iop`.** The region tests and fixtures of
   `morps-iop` build layouts, and the dependency runs that way
   (`AGENTS.md` §6), so the walk (`HashLayout::of_query`, the tile
   builders, `read_tiles`) is `morps_iop::keccak::region::layout`, and
   `layout.rs` still names the opening's tiles (`PCS.*`, `Leaf.Hashes`,
   `Path.*`). No transcript run is named: a run is kept on its
   operand's tile.
2. **The walk reads the `QuerySet`**, which admission also reads; a
   fixture writes one by hand.
3. **`Reads` is a struct of eleven fields**, one id an operand of one
   set. A second set or group needs a list.
4. **Steps do not carry their tile ids** (§3).
5. **`ClassKind` is not built**: the class constants state H4, and F1
   reads them.
6. **A slot is a walked layout and a built System step**, not an artifact
   and its files: the System step's shape depends on the system's own
   dimensions (the SC file's, `cart::views_in`), so its construction stays with the caller.
7. **The routes, hosts and fold order (M2–M4)** iterate the numbering's
   roles (`Matrices::{roles, routed}`). The statement holds the
   numbering in two pieces (`params`, each System step's `index`) and reassembles it (`RegionStatement::numbering`); what a
   role's object is (its call, cubes, host order, fold statement) is a
   `match` on the role. `per_host` and the fold counts still take one
   System step's values.
8. **The witness fill keeps the class constants**: `honest::hashes` tells
   the transcript class by `TRANSCRIPT`.
9. **A fixture's leaf count is its query count.**

## 9. Staging of what is not built

| step | change | evidence | pins | depends on |
| --- | --- | --- | --- | --- |
| 7 | *(owner decision, §11 Q1)* class order by descending aligned size | proof bytes and blocks equal (expected); census measured before and after; every moved pin named | class bases, `G`'s hash, keys, artifact and proof-file pins | — |
| 8 | *(new capability)* a second group: two `System` steps, a key source | a fixture parent over its own artifact and one other (a small tape with a query set); the tamper harness over both; `S`, `S₂` pins unmoved (one group) | none at `S`, `S₂` | — |
| 9 | *(optional, §11 Q2)* `pcs.row_mle` names its `ū` table on the tape | admission rule, Rust and Python; A3 becomes derivable | keys move once | — |

## 10. Soundness obligations

The pass runs at setup on artifacts; it reads no proof byte and derives
no value from a prover message. Its obligations are that the structure it
emits makes the parent check exactly what the child's verifier checks.

| rule | what must hold | what shows it | owed |
| --- | --- | --- | --- |
| W0 | **No check left behind**: the child's query set and every arithmetic relation is lowered | `HashLayout::of` refuses other than one set; `padded::views` covers the dataflow | — |
| H1–H3 | every instance a step's tile reads is a real instance of a class whose fixed bytes are pinned (tag, lane 16, tail, capacity, framing, label) | `tiles_read_no_pad`, `docs/hash-layout.md` §6 | checked per `TileSpec` |
| T1–T7 | **tile = placement**: a tile's cells are exactly where the child's verifier's hashes put the table's values | `HashLayout::cells`; `Run::{sent, squeezed}` and `ZeroRun::boxes` refusals; the honest workload's claims (`ClaimSet`) against the tables (`HashTables`) | a statement per rule that `cells(tile)` is the placement of its operand; today only tested, at `S`, `S₂` and the fixtures |
| T3′ | **advice is bound only by the hash it flows into** | the record has no unhashed advice | — |
| T2 | the positions are squeeze bits, a `Hashes` tile bound by the chain; one query set is one message drawn after the commitment | the query-set rules at admission | — |
| S1–S2 | each engine's accepted claims imply the set's check (`morps_core::query::check`) | engine tests and tamper sweeps | one refinement lemma an engine |
| S4–S5 | each engine claim lands on the tile of the operand it is about | the adapters; the consumers' tamper sweeps | the adapters' role map stated once a step type |
| S6 | `α` is the child's challenges: the block cells that copy them are tied to `SC.Challenges` by the child's zero rows | `challenges_of`, `docs/recursion.md` §3.2 | — |
| Z1, F1 | every bit a zero claim names is in exactly one zero box; every fixed byte of every class is claimed | `region/fixed` tests | — |
| M1–M4 | every claim on a matrix is taken by exactly one host, fold, chain or round set, at the matrix the key names | `owed::OwedPlan::of` refusals; `RegionStatement::owed_plan`'s rows check | — |
| A3 | `U` is `ũ(ξ)` of the row the child's set's message is | `docs/recursion.md` §3.5 | while the link is a rule, a setup check that the run A3 picks is the set's message |
| H5, T7 | at arity `K`, child `c`'s data is at child `c`'s coordinates in every class, tile and stacked block | the arity-two tests | the children's artifacts byte-equal, checked by `lower` |
| §5 | every group's key cells are the parent's key; group `g`'s tiles, scale, block window and joins are group `g`'s | the child's key rows (`docs/recursion.md` §7.2); G2's refusal; the two-group region pipeline and level tests, honest and swept | the statement over a typed tree of artifacts (stage 2's family key) |
| all | the shape is a function of the artifacts alone: placements depend on the key's length, not its bytes | `docs/recursion.md` §7.4 | — |

## 11. Open questions for the owner

1. **Class order.** Keep the kind order as rule H4, or move once to
   descending aligned size, the order a generic rule would choose? The
   move changes bases, `G`'s hash and the keys, not proof bytes at `S` or
   `S₂`.
2. **`pcs.row_mle`'s row.** Keep A3 as a rule of the pass, or record the
   table on the call, a format change that moves every key once?
3. **Children under another artifact.** One `System` step a group, each
   hosting its own views, and the child's key as a constant of the
   parent's artifact: is that the intended form, or should the child's
   key be a public input of the parent?

## 12. What was not checked

- Whether the parent's host takes two hosted views matrices (§5 item 1),
  and the cost of a second `System` step.
- The class-order move's effect on the gate census.
- `T2` at `lo > 0` or over read elements, a cap at the leaves, `K > 2`,
  and Ligerito-shaped sections: no instance exists; the rules are
  written, not exercised.

## 13. As built

Folded into §0–§5 and §8. Step 8, the second group, and its stacked
`System` step are [`stacked-groups.md`](stacked-groups.md) §13.
