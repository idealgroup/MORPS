# Structured types for indexed data: what remains

**Status:** proposal, mostly built. This file keeps the rule (§0) and
the sections whose types the code does not have (§1, §8), under their
original numbers. Line numbers in them are not maintained. "alt-zk" in
the kept text is the zero-knowledge mode of [`zk-pads.md`](zk-pads.md);
the waits it states no longer hold.

**Where each section stands**, checked on 2026-11-14 by looking for the
proposed type or function by name (not by reading each site):

| § | change | in the code |
| --- | --- | --- |
| 1 | point types from `Bound` (`LayerBound`, `ChildPoint`, …) | **not found**: kept below |
| 2 | one Keccak `State`, `Lane` | found: `morps_iop::keccak::{State, Lane}` |
| 3 | `Bits` | found: `morps_core::bits::Bits` |
| 4 | `BitCol`, `BitPoint`, `ColWeights` | `ColWeights` and `cell_runs` found (`morps_sumcheck::matrix::frobenius`); `BitCol`, `BitPoint` not taken (no smaller than the decodes they name) |
| 5 | proof-file `Header` | found: `morps_artifact::file::Header` |
| 6 | `SplitEq` | found: `morps_field::split_eq::SplitEq` (`morps_core::mle` re-exports it; `morps-cart` reads the same one) |
| 7 | SC landing, named matrix ids | found: `ScLanding` (`recursion::sc`), `ScTriple` (`recursion::consumer`) |
| 8 | `ChildBlocks`, `ChildRows` | **not found**: kept below |
| 9 | the rest of the indexing clusters | not checked site by site; `PathTable` and `MapView` not found, `DenseMatrix` found |
| 10.1 | the phased round walker | found: `phased_sum_rounds`, which the lincheck always takes |
| 10.2 | `UnpackMatrix` | found (`recursion::{cache, honest, case}`) |
| 10.3 | `Deferred::answer` | not settled by name (`answer` functions exist in `recursion::{owed, honest}`) |
| 10.4 | one byte `Reader`/`Writer` | found: `morps_core::bytes::{Reader, Writer}` |
| 10.5 | `matrix_named`, shared CART rules | `Artifact::matrix_named` found; the shared rules not checked |
| 10.6 | `Proof` holds `Opened` | not settled by name |
| 10.7 | `Source::scalar`/`array` | not checked on `sym::Source` |
| 10.8 | chain and region-half outputs | found: `ChainOutput`, `Riding` (`keccak::chain`), `RegionHalf` (`region::pipeline`) |
| 10.9 | decider leaf enum, placement param | `Placement`'s `to_param`/`from_param` found (`morps_core::claim`); the leaf enum not found |
| 10.10 | `one_matrix`, `Event::read`, run builder | `FoldStatement::one_matrix` found (`morps_sumcheck::fold::statement`) |

The rows "not settled by name" and §9 need a reading of the sites before
they are built or closed.

## 0. The rule and how this doc applies it

The owner's rule (2026-11-07):

- Prefer a structured type to a plain array read by complex index
  arithmetic. The goal is clearer code. An accessor that wraps the same
  arithmetic at every call site is not the goal.
- Index arithmetic lives in two places only: a type's own
  implementation, and a serialization boundary. Everywhere else, code
  iterates or names a field.
- Performance: only a negligible regression is allowed. Flat arrays in hot
  loops are fine and stay. Their layout is computed in one place.
- Wire and pins: no byte moves, unless a convention is unified on purpose.
  Then the change says so.


## 1. The bound point from the round walkers

### 1.1 What is there

The walkers (`Sink::{eq_rounds, sum_rounds, clear_sum_rounds}`,
`morps-core/src/channel.rs:526-570`, and their `Source` mirrors,
`sym.rs:919-990`) return `mle::Bound<V>` (`mle.rs:37`): the challenges in
binding order. A protocol turns it into a point with
`into_point_top_first` or `into_point_low_first`. That part is right.
The problem comes after: the point is a `Vec`, and callers slice it at
offsets that only the protocol knows. Each slice is written once in the
prover and again in the verifier.

Sites:

- Keccak, two schedules:
  - χ layer: `h ‖ z ‖ y`, with `x` drawn after as three squeezed
    coordinates. `prover/verify.rs:113-121` (concat the 8 dense rounds and
    the `y₀` round, read `rs_zy[8]`), `:141`
    (`point_from_bound(rs_h, &rs_zy[6..], &sx, &rs_zy[..6])`);
    `prover.rs:451-455` (`rs_dense[7]`, `[..6]`, `[6..]`), `:519`.
  - witness layer: `h ‖ z ‖ y ‖ x`. `chain.rs:852`
    (`point_from_bound(&rs[..nu], &rs[nu+6..nu+9], &rs[nu+9..nu+12], &rs[nu..nu+6])`),
    `:863` (`&rs[..nu]`); `prover/witness_layer.rs:274`.
  - the χ fold schedule read as coordinates: `weight.rs:201`
    (`coords_from_bound(&rho_zy[..6])`), `:208` (`rho_zy[6 + (2 - b)]`);
    `region/select.rs:606-611` (`lane_point`: `rho_zy[5 - k]`,
    `rho_zy[6 + (2 - b)]`); test `select.rs:1117-1127`.
- PCS lookup-encode:
  - steering `(e, d, q)`: `steering.rs:204-211` (`claims_at`, shared by
    both sides), `:354-357` (prover), `:403` (verifier).
  - query `(q, c)` and the outer phase's `(local, child)`: `query.rs`'s
    `alpha_qc.split_at(k)` and `c_rc.split_at(n_r)` in the prover and the
    verifier, and the cap's point `c_rc[..cap_depth] ‖ c_rc[n_r..]`.
- Recursion (alt-zk files): `consumer.rs:505, 676-686, 1030`;
  `sc.rs:987, 1122, 1788` (`s.split_at(7)`, the bit-form column point,
  see §4), `:1182, 1864` (`tau.split_at(lg_k)`), `:1248`, `:1778-1790`
  (`w_point = cell ‖ y ‖ r_p ‖ r_lsb`).

### 1.2 Decision

`Bound` stays the walker's return type. The walkers do not learn about
protocol blocks: a walker runs `n` rounds and knows nothing else, and a
schedule type parameter on `Source`/`Sink` would change the handle
trait signatures in `sym.rs` and `channel.rs`, which alt-zk also edits.
Instead each protocol has a point type built from `Bound` blocks by a
constructor. The type owns the offsets, and the prover and the verifier
both call it. That turns AGENTS.md §2 ("written once") into code for the
index arithmetic too.

`Bound` gains two methods, both length-checked:

```rust
impl<V> Bound<V> {
    /// Cut the schedule into consecutive runs of the given lengths.
    /// Panics (debug) or refuses (verifier callers wrap it) on a length mismatch.
    pub fn split<const N: usize>(self, lens: [usize; N]) -> [Bound<V>; N];
    /// This schedule, then `next`'s: one run bound in two walker calls.
    pub fn then(self, next: Bound<V>) -> Bound<V>;
}
```

`as_bound`, `into_point_top_first` and `into_point_low_first` stay as
they are. `as_bound` stays for schedule kernels (`fold_bits`,
`eq_table_bound_order`), which want binding order.

Keccak (`morps-iop/src/keccak/layout.rs`):

```rust
/// A layer's rounds, block by block, each in binding order.
pub struct LayerBound<V> { h: Bound<V>, z: Bound<V>, y: Bound<V>, x: Bound<V> }

impl<V: Clone> LayerBound<V> {
    /// The χ layer: `nu` instance rounds, then z (6) and y (3) bound as one
    /// run of 9 (8 dense rounds `then` the masked y₀ round), then x from the
    /// three squeezed coordinates, top bit first.
    pub fn chi(h: Bound<V>, zy: Bound<V>, x: [V; 3]) -> Self;
    /// The witness layer: one run of `nu + 12` rounds, `h ‖ z ‖ y ‖ x`.
    pub fn witness(rs: Bound<V>, nu: usize) -> Self;
    /// The landing point, LSB-first: `z ‖ x ‖ y ‖ instance`
    /// (what `point_from_bound` returns today).
    pub fn point(&self) -> Vec<V>;
    /// The instance block in binding order (`eq(τ_H, r_H)` reads it so).
    pub fn h(&self) -> &[V];
    /// The z and y coordinates, for the fold weights.
    pub fn state_fold(&self) -> StateFold<V>;
}

/// The χ fold's z and y coordinates, LSB-first within each block:
/// what `rho_zy[5 − k]` and `rho_zy[6 + (2 − b)]` spell today.
pub struct StateFold<V> { pub z: [V; 6], pub y: [V; 3] }

impl<V: Arith> StateFold<V> {
    /// The 12 state coordinates with the x slots set to the bits of lane `x`.
    pub fn at_lane(&self, x: usize) -> [V; 12];
}
```

PCS (`morps-iop/src/lookup_encode`):

```rust
/// A point over a stacked table (§8): the local coordinates low, the
/// child's on top. Query `(q, c)`, outer `(r, c*)`.
pub struct ChildPoint<V> { local: Vec<V>, child: Vec<V> }
impl<V: Clone> ChildPoint<V> {
    pub fn split(point: Vec<V>, n_local: usize) -> Self;
    pub fn local(&self) -> &[V];
    pub fn child(&self) -> &[V];
    /// `local[..to] ‖ child`: the cap's point.
    pub fn below(&self, to: usize) -> Vec<V>;
    pub fn joined(&self) -> Vec<V>;
}

/// The steering point `e ‖ d ‖ q`.
pub struct PathPoint<V> { e: Vec<V>, d: Vec<V>, q: Vec<V> }
impl<V: Clone> PathPoint<V> {
    pub fn split(point: Vec<V>, log_bits: usize, log_levels: usize) -> Self;
    pub fn leaf(&self) -> Vec<V>;      // e ‖ q
    pub fn selector(&self) -> Vec<V>;  // d ‖ q
    pub fn levels(&self) -> &[V];      // d, for eq(r_d, 0)
    pub fn joined(&self) -> Vec<V>;
}
```

`ChildPoint` is the point type of §8's `ChildBlocks`. Both live in
`morps_core` (the recursion SC uses them too).

### 1.3 Invariant

Each type owns its block widths and their order. A point is LSB-first in
every block (`docs/matrix-folding.md` §8.4). The only place a block
is reversed is `LayerBound::point` and `StateFold`, through
`into_point_top_first` on each block. Binding order, transcript order and
proof bytes do not change: these types move challenges between named
fields, never between rounds.

### 1.4 Call sites after

- `prover/verify.rs:113-141`: `let b = LayerBound::chi(rs_h, rs_zy.then(r_y0), sx);`
  then `b.point()`; `rs_zy[8]` becomes `b.last_y()` (or `r_y0.last()`
  read before the merge).
- `chain.rs:852-863`: `let b = LayerBound::witness(rs.into(), nu);`
  `out_point = b.point()`, `eq(&tau_h[..nu], b.h())`.
- `weight.rs:197-224`, `select.rs:606-636`: `output_fold(tau_s, &fold)`
  and `fold_terms(terms, &fold)` take a `StateFold`. `lane_point` becomes
  `fold.at_lane(x)`. The brute test oracle keeps its own spelling
  (AGENTS.md §8).
- `steering.rs:204-211`: `let p = PathPoint::split(point, log_bits, log_levels);`
  `leaf_coords` becomes `p.leaf()`, `point[log_bits..]` becomes
  `p.selector()`. `:354-357` and `:403` call the same constructor.
- `query.rs`: each `split_at` pair becomes `ChildPoint::split`, in the
  prover and the verifier alike; the cap's point becomes `c_rc.below(cap_depth)`.

`point_from_bound`, `layout::bound_index` and the private `cell_point`
stay: `bound_index` is the prover's table layout (a type's own layout), and
`point_from_bound` becomes the body of `LayerBound::point`.
`coords_from_bound` stays for tests and examples that build `τ_H`.

### 1.5 LOC, hot path, wire

- Net LOC: about +60 (types ≈ 170 with docs, ≈ 110 deleted). This
  section adds lines. What it buys is one split per protocol, shared by
  prover and verifier, in place of two.
- Hot path: none. These are terminal arithmetic and round bookkeeping.
- Wire: none. Tape: the verifier code moves values, never multiplies
  them, so the hash-consed tape should not change. Each PR proves it:
  `morps_core::audit` on the χ layer, chain, select and lookup-encode
  tapes (mul count, depth) before and after, and the artifact pins
  (`morps-iop/tests/{wire_stability,artifact_kat}.rs`,
  `morps-snark/tests/wire_stability.rs`, `morps-snark/tests/proof_format`).
- Depends on: §8 shares `ChildPoint`. §4 provides the SC bit-form point
  (`BitPoint`) for the `s.split_at(7)` sites.

## 8. Stacked child tables

### 8.1 Two conventions

- **Child on top** (`local + 2^m·c`): the query tiles
  (`query.rs:404, 432, 434, 461, 466, 482`, the layouts the
  `QueryInstance` docs state at `query.rs:306-332`), the column table
  (`cols.rs:101-103`), the SC message and challenge tables
  (`sc.rs:1248, 1618-1623`), the SC committed block (`ScShape::child_block`/`stack`,
  `sc.rs:470-502`), `proof::stacked_aux` (`proof.rs:335-348`, a second
  `stack` with a free stride) and the path tile (`consumer.rs:634`).
- **Child low** (`(j << lg_k) | c`): the SC Hadamard views and `G`
  (`sc.rs:1209, 1228`; `hadamard.rs:244, 251, 276, 278`).

`QueryInstance::dims` (`query.rs:336-347`) recovers `k`, `ν` and `lg K`
from table lengths by `trailing_zeros`.

### 8.2 Types

`morps_core::stacked` (the name `Stacked` is taken by the matrix type in
`matrix/stack.rs`):

```rust
/// Children's tables, child `c` at `[c·stride, c·stride + len)`.
/// The child is the high coordinate when `stride` is a power of two.
pub struct ChildBlocks<S> { data: S, stride: usize, len: usize, children: usize }
impl<T, S: AsRef<[T]>> ChildBlocks<S> {
    pub fn new(data: S, children: usize, stride: usize, len: usize) -> Result<Self, String>;
    pub fn child(&self, c: usize) -> &[T];
    pub fn children(&self) -> impl ExactSizeIterator<Item = &[T]>;
    pub fn at(&self, c: usize, i: usize) -> &T;
    pub fn lg_local(&self) -> usize;   // when stride is 2^m
}
impl<T: Clone + Default> ChildBlocks<Vec<T>> {
    /// Stack blocks, zero between them (`ScShape::stack`, `stacked_aux`).
    pub fn stack(blocks: &[Vec<T>], stride: usize) -> Result<Self, String>;
    pub fn child_mut(&mut self, c: usize) -> &mut [T];
}
/// Rows of `K` children interleaved: entry `(j, c)` at `j·K + c`.
pub struct ChildRows<S> { data: S, lg_k: usize }
impl<T, S: AsRef<[T]>> ChildRows<S> {
    pub fn row(&self, j: usize) -> &[T];          // the K children of row j
    pub fn at(&self, c: usize, j: usize) -> &T;
    pub fn index(c: usize, j: usize, lg_k: usize) -> usize;  // for G's sparse keys
}
```

`QueryInstance` holds `ChildBlocks<&[F128]>` for `row`, `positions`,
`cols`, `cap` and `top`, and stores its dimensions, so `dims` stops
reading lengths. A point over a `ChildBlocks` table is §1's `ChildPoint`.

### 8.3 Unify the convention?

No. The child is low in the SC Hadamard rows because those rounds bind
the row bits first, sharing them with the `ũ` streams and the riders,
and the child bits last (landing at `(r, r_c)`). Putting the child on
top would make the first rounds bind the child, or require a low-first
Hadamard engine. Either way these move: the SC round order and its
transcript, the SC tape and artifact hash, the landing relation's
`eq(r_c, ·)` placement, the proof bytes, and every pinned key from S up.
For a convention that one type can name, that is not worth it. Both
orders stay, each with its own type, and neither is spelled inline.

### 8.4 Sites after, LOC, wire

- `query.rs:404-482`: `inst.positions.child(c)[q]`, `t.child_mut(c)`,
  `cap.at(c, b >> pl)`. `cols.rs:101-103`: `cols.children()`.
  `ScShape::child_block`/`stack` and `proof::stacked_aux` become one
  `ChildBlocks::stack`. `sc.rs:1209, 1228`: `ChildRows`.
- Eq by doubling (AGENTS.md §7): `Σ_c eq(r_c, c)·x_c` is written per
  index at `hadamard.rs:149-153`, `sc.rs:1993-1995` and `query.rs:555-557`.
  `ChildPoint::child_weights() -> Vec<V>` (by `eq_table_in`) serves all
  three. At K = 2 (deployed) the tape is unchanged (one coordinate, no
  products). At K ≥ 4 it drops about half the products. Report `audit`
  at K = 2 and K = 4.
- Net LOC: about +40 (≈ 70 deleted, ≈ 110 for the types).
- Hot path: `query.rs:432-434, 466` and `sc.rs:1209` are setup before the
  kernels. No kernel loop changes.
- Wire: none at K = 2.
- Depends on: §1 (`ChildPoint`). The `sc.rs`, `proof.rs`, `consumer.rs`
  and `hadamard.rs` sites wait for alt-zk; `query.rs` and `cols.rs` do not.

## 13. Open questions still open

From the proposal's §13, the ones about the sections kept here:

2. **Bound:** per-protocol point types built from `Bound` (proposed), or
   a schedule type parameter on the walkers (touches the `Source`/`Sink`
   traits that alt-zk edits)?
8. **Stacking convention:** confirm both orders stay (§8.3), each named
   by its own type.
11. **`Child`/`ChildShape` (§10.11):** nest the shape, accepting the churn
    in tests?
