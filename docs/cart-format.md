# CART: the matrix artifact format (v5)

**Status:** normative spec, v5 (minor 1: the `Affine` node, §5.2); the document wins over the code. Implemented 2026-11-09 (`morps-cart`), minor 1 2026-11-12.

A CART artifact is a single binary file describing a set of **matrices** over
$$ \mathbb{F}_{2^{128}} $$. A prover writes one; a verifier, a decider, or a
recursion statement reads it. It carries nothing else — no witness, no circuit,
no protocol, no control flow.

The file exists so that matrix structure lives in **data** rather than in code:
a file is the expression that defines a matrix, node for node, and every
consumer reads it through the same operations.

Three rules govern the design:

- **A body is an expression over index blocks.** Kronecker products, sums,
  relabellings, and a small set of terminals (§5.2) say what the matrix *is*.
- **Repeated structure is never flattened.** A block used `N` times is stored
  once and replicated by declaration (§5.3).
- **Dense matrices are named, never stored.** The additive-FFT encoder, the
  Frobenius-encode matrix and the untwisted duals are builtins (§6): the
  format names them and pins their construction. A bit form is the `Frob` node
  over its field form (§5.5).

**Normative status.** Everything marked *MUST* / *MUST NOT* / *rejected* is
checked by the loader. Rules that exist only to keep writer and loader in step
are marked **[pin]**.

**Majors 1–4 are taken.** 1–3 by an earlier circuit format, 4 by the row-group
matrix format; §3.2's major check
keeps each reader to its own.

---

## 1. What is and is not a matrix here

A **matrix** is a fixed linear map, determined entirely by public parameters:
dimensions, index-space geometry, a basis. It does not depend on a witness, a
proof, or a challenge. Challenge-dependent functions such as
`eq(p, ·)` are not matrices; a one-hot selection matrix whose indices are
witness values belongs to whatever argument proves those indices; which
sumcheck consumes a matrix is the consumer's business.

## 2. Algebra

One field: $$ \mathbb{F}_{2^{128}} = \mathbb{F}_2[x]/(x^{128}+x^7+x^2+x+1) $$,
the field of `morps-field`. An element is 128 bits, stored as a `u128` whose bit
`i` is the coefficient of $$ x^i $$, serialized little-endian.

## 3. File structure

Little-endian throughout. All integer fields are `u32` unless stated. All ids
are 0-based indices into the corresponding pool.

### 3.1 Section framing

**[pin]** Every section begins on a 16-byte boundary with a 16-byte header:

```
tag     u32   four ASCII bytes
flags   u32   MUST be 0
len     u64   payload bytes, excluding this header and trailing padding
```

The payload starts immediately after the header — hence 16-byte aligned, so a
`u128` pool can be viewed without copying — and the next section starts at
`align_up(payload_end, 16)`, with the padding bytes zero. Unknown tags are
skipped. Sections appear in this order, each exactly once:

| tag | name | payload |
|---|---|---|
| `HDR ` | Header | fixed record, §3.2 |
| `STRS` | Strings | string table, §3.3 |
| `TWR ` | Field identification | §3.4 |
| `U32S` | u32 pool | flat `[u32]`, every array a node names |
| `CNST` | Constants | flat `[u128]`, id 0 is the field's one |
| `BLKS` | Blocks | `[BlockRec]`, §4 |
| `SPCE` | Spaces | `[SpaceRec]`, §4 |
| `REPL` | Replications | `[ReplRec]`, §5.3 |
| `NODE` | Nodes | `[NodeRec]`, §5.1 |
| `MTRX` | Matrices | `[MatrixRec]`, §5 |

### 3.2 Header

```
magic          u32   "CART" read little-endian
version_major  u16   5
version_minor  u16   the least minor covering the file's node kinds
n_matrices     u32   redundant with MTRX, checked
_reserved      u32   MUST be 0
```

A loader refuses any other major (1–4 included). A minor is additive: a new
node kind is a minor bump. Minor 0 is v5's first grammar (kinds 1–12);
minor 1 adds `Affine` (kind 13). **A file is written at the least minor
that covers the node kinds it uses**: a file with no `Affine` node is
written at minor 0, byte for byte the file it was before minor 1, so its
file digest and every content hash in it are unchanged; a file with one is
written at minor 1. A reader accepts a higher minor than it implements, and
refuses a kind it does not know (`Reserved`) and a kind newer than the
file's own minor (`BadNode`): a minor-0 file holding kind 13 is malformed.

### 3.3 Strings

`count u32, _reserved u32, offsets [count + 1] u32, blob`. Id 0 is the empty
string. Offsets are ascending, the first is 0, the last within the blob.
Names (of matrices, spaces and blocks) are metadata, never semantics.

### 3.4 Field identification

`f128_modulus u128 = 0x87`, then 16 reserved bytes, all zero. The loader
compares the record verbatim.

## 4. Index spaces

A space is a named list of **blocks**, `BlockRec { name, log_size }`, block 0
in the low bits: a space's index is its blocks' bits concatenated. A space's
total width is at most 63 bits. A block of width 0 is legal and has the one
index 0. `SpaceRec { name, block_start, block_len, _reserved }`.

## 5. Matrices

```
MatrixRec { name, row_space, col_space, root, repl_start, repl_len, _reserved u64 }   32 bytes
```

A matrix's **body** is a node over its **local** blocks: the blocks no
replication names, in block order (§5.3). Every node has a row group and a
column group, each a contiguous range of the local blocks, assigned top-down
from the root (§5.6).

### 5.0 Factored vectors and the five operations

Every kind specifies, with its cost as a function of its sizes, five
operations:

1. `apply(v)`: $$M v$$, $$v$$ over the column group.
2. `apply_transpose(w)`: $$M^{\top} w$$.
3. `apply_transpose_factored(F)`: $$M^{\top} F$$ for a **factored vector**
   $$F$$, without materializing the tensor. A node may materialize over the
   blocks it touches and MUST NOT materialize over blocks it does not touch.
4. `mle_at(x, y)`: $$\widetilde M(x, y)$$, default
   $$\langle M^{\top}\mathrm{eq}(x),\ \mathrm{eq}(y)\rangle$$ through
   operation 3.
5. `entry(i, j)`: one entry, the reference every other operation is checked
   against (`morps-cart/tests/kinds.rs`).

A **factored vector** over a block group is a list of factors, each over a
contiguous sub-range of the group's blocks, the ranges partitioning the group,
low blocks first; the vector is the Kronecker product of the factors.
$$\mathrm{eq}(r)$$ in the finest form is one eq factor per block, built only
when a node reads it. `morps_cart::Factored`.

### 5.1 Node records

```
NodeRec { kind, a, b, c, d, e, f, flags }   32 bytes
```

| kind | node | `a` `b` `c` `d` `e` `f` | `flags` |
| --- | --- | --- | --- |
| 1 | `Ntt` | `log_msg`, `log_code`, `domain` | 0 |
| 2 | `Frob` | child node | 0 |
| 3 | `Csr` | `rows_start`, `n_rows`, `entries_start`, `nnz`, `exc_start`, `n_exc` | bit 0 `DENSE_ROWS` |
| 4 | `RunList` | `runs_start`, `n_runs` | 0 |
| 5 | `Outer` | `row_set_start`, `n_row_ranges`, `col_set_start`, `n_col_ranges` | 0 |
| 6 | `Rot` | `block` (within the group), `amount` or `table_start` | bit 0 `TABLE` |
| 7 | `Id` | | 0 |
| 8 | `Phi` | `width` (128, §6.1) | 0 |
| 9 | `UntwistedDuals` | `width` (128, §6.1) | 0 |
| 10 | `Kron` | `hi`, `lo`, `split_rows`, `split_cols` | 0 |
| 11 | `Sum` | left, right | 0 |
| 12 | `Relabel` | `perm`, `body`, `group_start`, `group_len` | 0 |
| 13 | `Affine` (minor 1) | `words_start`, `n_fields` | bit 0 `PAIR` |

Kind 0 (v4's row groups) is retired and never reused. Unused fields MUST be 0.
Every array a node names is a range of `U32S`; every value is a `u32` id into
`CNST`. A **set** over a group is `n` ascending, disjoint, non-adjacent,
non-empty half-open ranges `(lo, hi)` of the group's values, 8 bytes a range.

### 5.2 Terminals

`r`, `c` are the node's row and column widths in bits; `N` its stored entries.

**`Id`** (7). The identity on a square group (block widths equal). apply,
transpose: a copy. factored: the factors unchanged. mle: $$\mathrm{eq}(x, y)$$.

**`Outer`** (5). The rank-one 0/1 matrix $$\mathbf{1}_S \mathbf{1}_T^{\top}$$
for a row set $$S$$ and column set $$T$$. apply: $$s = \sum_{j \in T} v_j$$,
then $$s$$ at every $$i \in S$$. factored: the scalar
$$\langle F, \mathbf{1}_S\rangle$$ (a prefix sum per factor, one digit of each
factor per boundary) times $$\mathbf{1}_T$$. mle: the two prefix sums
$$\widetilde{\mathbf{1}_S}(x)\,\widetilde{\mathbf{1}_T}(y)$$. **[pin]** both
sets non-empty; the zero matrix is the empty `Csr`.

**`RunList`** (4). A map by runs: run $$t$$ `(row0, n, col0)` puts a one at
$$(\mathrm{row}_0 + i, \mathrm{col}_0 + i)$$ for $$i < n$$, 12 bytes a run.
apply: slice copies, `N` moves. transpose: slice adds (two rows MAY read one
column). factored: `N` lookups across the factors, a dense output over the
columns. mle: $$3N$$ with split tables; a run list whose runs are all aligned
($$n = 2^m$$, both starts multiples of $$n$$) is
$$\mathrm{eq}(x_{\ge m}, \mathrm{row}_0/n)\,\mathrm{eq}(y_{\ge m}, \mathrm{col}_0/n)\,\mathrm{eq}(x_{<m}, y_{<m})$$
per run. **[pin]** runs ascending by `row0`, disjoint, maximal (a run starting
where the previous one ends in both coordinates is refused).

**`Rot`** (6). A cyclic shift on block $$b$$ of a square group:
$$\mathrm{out}[(t, z)] = \mathrm{in}[(t, z - s_t \bmod 2^{w_b})]$$, with $$t$$
the other blocks and $$s_t$$ a constant, or under `TABLE` a table of
$$2^{r - w_b}$$ amounts indexed by $$t$$. apply: rotated copies. factored,
constant, $$b$$ alone on its factor: rotate that factor, $$2^{w_b}$$;
otherwise merge and rotate. mle: $$\sum_{z} \mathrm{eq}(x_b, z)\,\mathrm{eq}(y_b, z - s)$$
by a two-state carry automaton over the bits of $$z$$, $$O(w_b)$$, times
$$\mathrm{eq}$$ on the other blocks; a table is $$\sum_t$$ over them.
**[pin]** every amount below $$2^{w_b}$$; a `TABLE` holds at least two
distinct amounts.

**`Affine`** (13, minor 1). A 0/1 partial injection given by an affine map
over a box of local coordinates: `n_fields` fields, field `f` a padded axis
of `lg_f` bits with range `[lo_f, extent_f)`, the box their product, its
local index the fields' bits concatenated (field 0 low). A map is
$$\mathrm{idx}(x) = \mathrm{offset} + \sum_f \mathrm{stride}_f\, x_f$$
into a group of `bits` bits, `bits` the width of the group it lands in.
Two forms, by `PAIR`:

- **Map** (`PAIR` clear): $$M[\mathrm{idx}(x)][x] = 1$$, rows the flat
  index (`r = bits`), columns the box's local index (`c = Σ lg`). Words:
  `offset, (lg, lo, extent, stride) × n_fields`.
- **Pair** (`PAIR` set): two maps over one box,
  $$M[a(x)][b(x)] = 1$$, rows `a`'s flat index (`r`), columns `b`'s (`c`).
  Words: `offset_a, offset_b, (lg, lo, extent, stride_a, stride_b) × n_fields`.

Every word is a `u32`. apply, transpose: `N` moves over the box's cells.
factored: `N` lookups across the factors, a dense output over the columns.
As a matrix's whole body (one `Affine`, or a `Sum` of them, under the
replication) these three are a `RunList`'s, on the body's maximal runs
lowered once on first use (§7).
mle: the affine walk ([`affine-walk.md`](affine-walk.md) §2), a read-once
branching program over the box's bits explored from the words at each
evaluation (`docs/hash-layout.md` §7.2 for why it is exact): each side's
index split at carry barriers into registers, a state the registers'
pending values and two comparator flags a field, pruned exactly to the
paths that reach a box point; a step joining states costs one product a
source or a pivot of its rule (§2.7 there). Its products, their operands
and their order are fixed by the words alone, so a reader records the
walk once in memory and replays it at the field (§2.9 there); nothing of
it is stored in a file.
entry: Map `O(n_fields)`, Pair `O(N)`.
**[pin]** each map is one `morps_cart::affine::AffineMap::new` accepts on
its group: strides at least one, ranges non-empty, `extent ≤ 2^lg`, the top
corner inside `bits`, injective on the box (by the nesting test, else by
enumerating at most $$2^{22}$$ cells, past which the node is refused); a
Map's column group is exactly `Σ lg` bits. The reader's bounds are the
walk's ([`affine-walk.md`](affine-walk.md) §4), all functions of the words:
at most 16 fields; the walk's registers that some read bit lands in at most
96 positions long in all (a Map's two sides are its map and its box's
local index); and at most $$2^{12}$$ states at every step of the walk, decided
by running it without values and stopping past the cap. A node past any of
these is refused (`BadNode`), and a node inside them is walked without a
panic. No bound depends on the point or on the stride's size alone: a
Pair of one map with an odd stride near $$2^{29}$$ is read; the Map
$$x \mapsto (2^{13} + 1)\,x$$ over 13 bits (a carry of up to $$2^{13}$$ states) is
refused.

**`Csr`** (3). The unstructured remainder. Rows: under `DENSE_ROWS` a pointer
per local row ($$4(2^r + 1)$$ bytes), otherwise $$R$$ pairs `(row, start)` and
a final start ($$8R + 4$$). **[pin]** `DENSE_ROWS` is set exactly when
$$R > 2^{r-1}$$. Entries: $$N$$ columns, every entry one unless listed in the
**exception list**, $$n_{exc}$$ ascending `(entry index, value id)` pairs.
apply: $$N$$ gathers, $$n_{exc}$$ multiplications. factored: `N` lookups and a
dense output. mle: `N` lookups, $$n_{exc}$$ products, $$2R$$, plus the split
tables. **[pin]** rows ascending; within a row columns ascending; no referenced
constant zero or one; a body with no entries has no rows.

### 5.3 Replication

`ReplRec { row_block, col_block, _reserved u64 }` pairs a row block with a
column block of equal width; the body describes one instance and the matrix is
the block-diagonal replication over the pairs. The local blocks are every block
no replication names, in block order; the replicated blocks pack in replication
order on both sides.

Operation 3 under replication passes the instance factors through to the
paired column blocks and hands the body the local ones (a factor straddling a
replicated block falls back to `apply_transpose` on the merged vector).
Operation 4 factors out as $$\prod \mathrm{eq}(x_a, y_a)$$ over the pairs.

### 5.4 Composites

**`Kron`** (10). $$A \otimes B$$ with $$B$$ (`lo`) on the low `split_rows` row
blocks and `split_cols` column blocks and $$A$$ (`hi`) on the rest. A side may
give a child an empty group. apply: $$B$$ along the low index, $$A$$ along the
high. factored: no factor straddling the split: the children's results
concatenated; otherwise the merged transpose. mle: the product. entry: the
product.

**`Sum`** (11). $$A + B$$ on equal groups. apply, transpose, mle, entry: the
sum. factored: the children's results, each merged over the group and added;
a sum of two tensor products is not a tensor product in general, so the
factors do not add factor-wise.

**`Relabel`** (12). $$P \cdot B$$ with $$P$$ a `RunList` or `Rot` on
`group_len` row blocks of $$B$$ from `group_start`: $$B$$ with its rows
relabelled. apply: $$B$$, then $$P$$. transpose: $$P^{\top}$$, then $$B^{\top}$$.
factored: $$P$$'s operation 3 on the group's factors, then $$B$$'s. mle: the
default (operation 3 against $$\mathrm{eq}(y)$$). entry: $$B$$ at the row
$$P$$ reads.

### 5.5 `Frob`

**`Frob`** (2). $$B \cdot (I \otimes \Phi_{128})$$: a bit form. The child's
column block 0 MUST be seven bits wide, the power axis, read as the slot axis
in the result **[pin]**. apply: $$(I \otimes \Phi) v$$ on the cells $$B$$
reads, then $$B$$. transpose: $$B^{\top} w$$, then $$\Phi^{\top}$$ per nonzero
cell. mle over a `Csr` child: one pass with weight
$$\mathrm{eq}(c)\,(\Phi\,\mathrm{eq}(s))_k$$ on column $$128c + k$$; otherwise
the dense contraction. entry: 128 of the child's.

### 5.6 Validation

**[pin]** The loader assigns groups top-down from each root and checks every
terminal's sizes against its groups, `Kron` splits within their groups, `Sum`
children on equal groups, `Relabel`'s `perm` square on its group and of a
permutation-like kind, `Frob`'s child's column block 0, builtin parameters,
every terminal's normal form, node references acyclic, and every `U32S` and
`CNST` range in bounds. A shared node is validated once with the groups of its
first reference and every later reference MUST assign the same groups (node
sharing is storage, not identity: the canonical form expands the tree).

A body MUST NOT nest past depth 256, and the tree it expands to MUST NOT exceed
$$2^{16}$$ nodes or $$2^{22}$$ `U32S` words, each counted once per reference (the
catalog's largest body is under 200 nodes and about 170,000 words). Every node
MUST be reached from some matrix's root. A `Frob` MUST be a matrix's root, or the
first term of a `Sum` that is, on whose spaces its child's hash is taken (§8).
`Rot` with `TABLE` MUST NOT hold one amount: that map is the constant
rotation's. An `Affine` node's rules and bounds are §5.2's.

## 6. The builtins

**`Ntt`** (1). `(log_msg, log_code, domain)`, the encoding matrix
`E[j, i] = X̂_i(ω_j)`, two domains: standard coset `x^64 + span(x^0 … x^{n-1})`
(0) and the principal subspace (1). Discriminants 2 and 3 are **reserved**:
they named the subfield cosets of widths 32 and 64, retired with the
narrow packing widths,
and a reader refuses them as an unknown domain (`BadNode`). Bounds:
`log_msg ≤ log_code ≤ 64`. apply: the forward transform. transpose: the
transposed network. factored: `left_mult` on an all-eq input,
`O(2^k · k · n)`. mle: `left_mult` dotted with `eq(y)`. A row (`code.at`):
row `j` is the tensor of `(1, Ŵ_t(ω_j))` over the message bits, dotted with
the message in `O(2^k)`. The operations are `morps_ntt`'s, the workspace's
one NTT (`basis` for the entry formula, the rows and the closed forms, the
same a query set's `code.at` reads through `OpeningCode`; `transform` for apply);
`morps_cart::ntt` holds the descriptor and its bounds.

### 6.1 `Phi` and `UntwistedDuals`

Builtin matrices, both sides 7 bits. The node's `width` field MUST be 128;
any other value is refused (`BadNode`; 32 and 64 were defined before the
narrow packing widths were retired).
**[pin] Denotation.** The packing basis is $$\beta_u = x^{u}$$ for
$$u < 128$$ and $$\beta_u^{\vee}$$ its dual under the absolute trace
$$\mathrm{Tr}_{\mathbb{F}_{2^{128}}/\mathbb{F}_2}$$:

$$ \Phi[k, u] = \beta_u^{2^k}, \qquad D[i, u] = \left(\beta_u^{\vee}\right)^{2^{128 - i}}, \qquad k, i, u < 128. $$

`morps_cart::builtin` builds each table once per process from `morps-field`
arithmetic; every operation is dense on it. `morps-pcs` and `morps-core` keep
their own constructions and pin them against these
(`morps-pcs/src/zk/tests.rs`, `morps-snark/src/recursion/cart.rs`).

## 7. Operations

The five operations of §5.0 per kind, with the replication of §5.3.
`morps_cart::Matrix` exposes `apply`, `apply_transpose`,
`apply_transpose_factored`, `mle_at`, `entry`, the stored entries through
`walk_local` (refused for generated and derived bodies), and a composite whose
local groups fit $$2^{16}$$ applies through a flat list of its entries, built
once from the expression (a speed decision, never a semantic one: the expression
is what the differential tests check). A body of `Affine` nodes and their
`Sum`s with at most one entry a local row is a run list: on the first
`apply`, `apply_transpose`, `apply_transpose_factored` or `runs` the matrix
lowers it to its maximal runs (`O(N log N)`, `16N` bytes while it runs, the
runs kept), and those three run the `RunList` paths on them, the slice path
of the low-block replication included; the MLE and the entry stay the
node's own. A body with a row hit twice keeps the node's operations. For a body of `Affine` nodes and their
`Sum`s on an unreplicated matrix, `Matrix::mle_in` is operation 4 in any value
domain, through a dictionary (`morps_cart::affine::Ops`): the walk runs
in the consumer's values, so a traced verifier records it; any other body is
refused (`NotAffine`). `Matrix::affine_mle` is `mle_at` of such a body, the
replicated matrix included, held without the file (`morps_cart::AffineMle`):
the nodes with their walks' transition tables, which a prover hands on as
a closed form.

## 8. Identity

**The file digest** is plain SHA3-256 over the whole file, reproducible with
any SHA3 tool. It covers names.

**The content hash** is SHA3-256 over `"CART/matrix/v5\0"` then the canonical
bytes (`morps_cart::canon::HASH_DOMAIN`, `CANON_VERSION` 2):

```
canonical := ver(u8 = 2) space(rows) space(cols) n_repls(u32) repl*   -- repls sorted
             node
space     := n_blocks(u32) log_size(u32)*
repl      := row_block(u32) col_block(u32)
set       := n_ranges(u32) [lo(u32) hi(u32)]*
node      := 0x01 log_msg(u32) log_code(u32) domain(u32)              -- Ntt
           | 0x02 content_hash(32)                                    -- Frob: the child's hash as a matrix
           | 0x03 n_rows(u32) [row(u32) n(u32) [col(u32) value(16)]*]*   -- Csr
           | 0x04 n_runs(u32) [row0(u32) n(u32) col0(u32)]*            -- RunList
           | 0x05 set set                                             -- Outer: rows, cols
           | 0x06 block(u32) (0x00 amount(u32) | 0x01 amount(u32) × 2^(r - w_b))   -- Rot
           | 0x07                                                     -- Id
           | 0x08 width(u32)                                          -- Phi
           | 0x09 width(u32)                                          -- UntwistedDuals
           | 0x0a split_rows(u32) split_cols(u32) node node           -- Kron: hi, lo
           | 0x0b node node                                           -- Sum, operands sorted by bytes
           | 0x0c group_start(u32) group_len(u32) node node           -- Relabel: perm, body
           | 0x0d 0x00 offset(u32) n(u32) [lg lo extent stride]*       -- Affine Map
           | 0x0d 0x01 offset_a(u32) offset_b(u32) n(u32) [lg lo extent stride_a stride_b]*   -- Affine Pair
```

A `Csr` writes every value inline, `DENSE_ROWS` and the exception list being
storage. A `Frob` node writes the content hash its child would have as a matrix
on the same spaces with the same replication, so a bit form's digest is a
function of its field form's (`morps_cart::Matrix::content_hash_over`).

Within a terminal kind other than `Affine` the hash is a function of the
linear map on the declared index spaces: the loader's normal forms leave one
encoding per map. An `Affine` node's hash is a function of its description:
one map has several (a full field split in two, a field of one value, and
for a Pair the order of the box's fields), and the catalog pins the
description per matrix class. Across
kinds and across composite expressions it is not (`A + B` has many splittings,
the identity is an `Id`, a `RunList` and a `Csr`); `docs/matrix-catalog.md`
pins the expression per matrix class.

## 9. What the format deliberately omits

- **Matrix products.** $$(A \cdot B)^{\sim}$$ is a sum over a cube, a sumcheck
  and not a leaf; `Relabel` and `Frob` are the two products the inventory has.
- **Dense storage.** Every dense production matrix is generated (§6); a random
  dense test matrix is a `Csr`.
- **Row groups, `Compose`, the permutation flag, labels.** Retired with v4.
