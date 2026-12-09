# Query sets: the opening's query phase as typed records

**Status:** design, stage 1 built (§10): the record, its codec,
the one check and Ligero as a list of one; stages 2 and 3 are not built.
Where it and the code differ, the code is right. Stage 1 omits `Target::Sent`,
which has no reader before stage 2: the codec refuses any target kind but 0. Protocol statements are checked against the
text of ePrint 2025/1187 (Novakovic, Angeris; `2025/1187 §n`), and
§7's terms against its rendered equations (17) and (18).

## 1. Premise and scope

A tape holds two kinds of thing, and a parent proves them differently.

- **Arithmetic**: reads, squeezes, nodes and leaf calls, straight-line,
  the node order the schedule. A parent proves it as gates and
  owed claims (`docs/lowering.md` §4.5).
- **Query sets**: the opening's authenticated reads of committed
  oracles. A parent never turns one into gates: it proves one by the
  Keccak statement over the child's hashes and the selection and
  steering sumchecks (`docs/recursion.md` §10.4, §11). So a query set
  must be visible on the tape as one structured unit.

Before stage 1 the second kind was a **table language** (`morps-core`'s `table.rs`, deleted in stage 1;
`docs/verifier-artifact-format.md` §3.1): ten record kinds, shapes, shape inference and generic checks. It
has one program, `verify_query_half`
(`morps-pcs/src/ligero/protocol/verify.rs:348`), and every reader takes
that program's fixed shape through the recognizer `QueryHalf::of`
(`morps-core/src/query.rs:100`): admission, security, the proof file,
the parent's layout and its plan.

**This design replaces it by a list of typed query-set records.** A
record is one authenticated query set: read an oracle's cap, squeeze
positions, open and authenticate columns there (leaf hash, Merkle path,
cap entry), fold them at a point, compare with a target. Each reader runs
one function a record. Ligero is a list of one; Ligerito is one record a
committed oracle (§5). Arithmetic is untouched.

## 2. The record

```rust
/// One authenticated query set (the tape's form: atoms by index).
pub struct QuerySet {
    pub root: Range<u32>,     // read elements: the oracle's cap, two an entry
    pub queries: Range<u32>,  // challenges: one a query, squeeze order, repeats kept
    pub log_domain: u8,       // a position is bits 0..log_domain of its challenge
    pub grind: u8,            // bits 64..64+grind of the first query challenge are zero
    pub rows: u32,            // symbols in an opened column: the oracle's committed rows
    pub salted: bool,         // each leaf hashed with a salt read from the advice
    pub point: Vec<u32>,      // challenges: the fold point, LSB-first
    pub fold_grind: u8,       // bits 64..64+fold_grind of the challenge after each point challenge
    pub target: Target,
}
pub enum Target {
    Code { matrix: u32, message: Range<u32> }, // E·message at the positions; read elements
    Sent { symbols: Range<u32> },              // the prover's claimed folds, one a query
}
```

At the handle (§3.2) the type holds the domain's values in place of atom
indices, and the derived nonce atoms below.

**Wire encoding** (replacing the `tables` section,
`docs/verifier-artifact-format.md` §2): a `u32` count, then each record
as `root.start`, `root.len`, `queries.start`, `queries.len` (`u32`),
`log_domain`, `grind` (`u8`), `rows` (`u32`), `salted` (`u8`), the point
(`u8` count, a `u32` challenge index each), `fold_grind` (`u8`), and the
target: kind `u8` 0 then `matrix`, `message.start`, `message.len`, or
kind 1 then `symbols.start` (`u32`s; its length is `queries.len`).

**What it replaces** (`QueryHalf`, `morps-core/src/query.rs:35`): `cap`
is `root`; `row` and `code` are `Target::Code`; `log_n` is `log_domain`;
`alphas` is `point` reversed; `leaf_elems` is `rows`. `zeros` (today's
`Vec<ZeroBits>`, which the parent's zero boxes take, `docs/lowering.md`
§4.4), `path_levels` and `leaves` are derived; `digest_elems` is two;
`records` goes, as a record has no parts to order.

**Derived, so not stored**: the cap's `root.len / 2` entries and the
path's levels below it,
$$ L = \mathrm{log\_domain} - \log_2(\mathrm{root.len}/2) , $$
as `docs/proof-format.md` §3.4 derives them; the hash domains,
`MERKLE_LEAF` and `MERKLE_NODE` for every oracle (distinct trees under
distinct roots); and **the nonces**: the set's `PowNonce` is the last
read before its first squeeze, and when `fold_grind > 0` point challenge
`c`'s `FoldNonce` is the last read before squeeze `c` and its grind
challenge is `c + 1` (`docs/pcs-interface.md` §3.4). The decoder derives
these from the schedule; the recorder refuses a set not so placed.

**Stored though derivable**: `salted` follows from the magic, but it is
the leaf class's shape (H1, §8), and L10 checking it against the mode
refuses a relabelled magic; `matrix` names the code through the tape's
matrix table, which the key commits.

**The fold point is challenge indices, not nodes**: every fold point
Ligero and Ligerito need is sumcheck challenges (§5), the parent reads
it by challenge index (`docs/lowering.md` §4.3, S6), and today's
recognizer already refuses any other node (`morps-core/src/query.rs:159`).

## 3. Semantics

### 3.1 The check

`query_set::check(set, advice, code, hashes)` is the one function every
reader runs. Its refusals keep today's labels (`AGENTS.md` §2):

1. **Shape** (`shape`): a query at least; `log_domain ≤ 40`; a power of
   two of cap entries, at most `2^{log_domain}`; a point of
   `⌈log₂ rows⌉` challenges; grinds `≤ 64`; a `Code` message within the
   code's columns.
2. **Nonces**: bits `64..128` zero, of the `PowNonce` (`pcs nonce`), then
   of each `FoldNonce` (`pcs fold nonce`, its index).
3. **Grinds**: bits `64..64 + grind` of the first query challenge
   (`pcs grind`, 0), then `64..64 + fold_grind` of each point challenge's
   successor (`pcs grind`, `1 + i`).
4. **Advice** at the positions `p_j` (bits `0..log_domain`): columns
   `[q, rows]`, salts `[q]` when salted, siblings `[q, L, 2]`, each in
   squeeze order with repeats (§3.3).
5. **Leaves** `h_j`: `col_j` hashed, salted by `salt_j`.
6. **Fold and target**: `f_j = Σ_r eq(point, r)·col_j[r]`; `t_j` is
   `(E·message)[p_j]` for `Code` (`Code::at`, `table.rs`'s `Code::at`)
   or `symbols_j` for `Sent`.
7. **Paths**: each `h_j` up its `L` siblings by `p_j`'s side bits.
8. **`pcs merkle`**: each top is the root entry bits `L..` of `p_j` name.
9. **`pcs query`**: `f_j = t_j` for every `j`, index `j`.

This is today's table records' order (`verify.rs:377-415`), so hashes
reach the sink as today: every leaf in squeeze order, then every path
node, query-major, leaf level first (`classes.rs:14`).

### 3.2 Three readings, one handle method

The ten handle methods (`morps-core/src/channel.rs:1101-1194`) become
`Verifier::query_set(&mut self, set: QuerySet<D::Val>) -> Result<(),
VerifyError>`, and `Domain::table` (`morps-core/src/sym.rs:1006`) becomes
`Domain::query_set`. `Native` and `Counting` check, hashing into
`PlainHash`; `Padded` checks, hashing into its `RecordHash`
(`morps-core/src/sym.rs:1214`), the parent's witness; `Trace` checks the
shape and that the atoms are runs (`morps-core/src/trace.rs:1171`) and
appends the record. The interpreter's table arm (`morps-core/src/interp.rs:251`, `:360`)
becomes a loop calling `check`. `Op`, `shape`, `shapes`, `apply`,
`Record` and `Table` go (`table.rs`); `HashSink`,
`PlainHash`, `RecordHash` and `Code` stay.

### 3.3 Where in the run, and the advice

**Every record is checked after the node loop, in list order**, as the
tables are today (`docs/verifier-artifact-format.md` §9). That stays
right with several rounds: a record's reads and squeezes are ordinary
schedule items, a record touches no sponge, and no record output
is an arithmetic value (§5.4). A record's place in the list, which is
oracle order (§6), fixes only the order of its advice, of its hashes in
the witness sink, and of the parent's steps (§8).

**The trailer for several sets** is one block a record, in list order,
each today's trailer (`docs/proof-format.md` §3.5): its count of
distinct positions, those columns ascending, then their siblings. The
`Advice` type (`morps-core/src/query.rs`) holds today's one block; for
several it holds the blocks and a cursor, and `open(at, salted)`,
called once a record, takes the next block, refuses a count other than
`at`'s distinct positions, and expands it to squeeze order with repeats,
as it does today. A list of one reads today's bytes.

## 4. Ligero as a list of one

`verify_query_half` keeps its signature and its shape checks, the zk
bound `n_queries ≤ q` among them (`verify.rs:361`, §9), and replaces its
tables by one call:

```text
v.query_set(QuerySet { root: cap, queries: squeezes, log_domain, grind: g, rows: n_rows,
                       salted, point: α reversed, fold_grind: g_fold,
                       target: Code { matrix: pcs.encode, message: ū } })
```

The transcript is unchanged (the row half and the query `run_phase` are
untouched); the stream is unchanged and the trailer is one block in
today's encoding, so under a fixed key a proof is today's byte for byte;
the hash-witness order is today's (§3.1), so the filler
(`morps-snark/src/recursion/honest.rs`) reads what it reads now; and one
record gives the parent today's two steps, the query set then the path,
in the order `lower::of` emits now (`lower.rs:270`).

**Pins that move**: the artifact magics, every artifact
hash and key, the fixed point (once), artifact sizes (the section
shrinks), and proofs' byte values through the absorbed key; the
admission fixtures lose the cases a record cannot express (a check made
vacuous, dropped or added; a column or salt not advice; a ground
position bit). **Pins that must not move**: proof sizes, transcript
blocks, the parent's gate and multiplication census and proof size,
prover time and memory, shown by proving under the old key and comparing
bytes (`AGENTS.md` §8).

## 5. Ligerito on this design

### 5.1 Notation

The paper's `ℓ` counts rounds; `m = ℓ − 1` oracles are committed
(`2025/1187 §6.2`). Oracle `i` is a matrix `M_i` of `rows_i ≤ 2^{a_i}`
rows by `2^{b_i}` message columns, each row encoded by
`E_i = pcs.encode` at `(d_i, b_i)`, committed column by column under a
cap; oracle 1 is today's grid. Its fold point `r_i` is the `a_i` sumcheck
challenges binding its rows (`α = r_1`); its fold `u_i` has `2^{b_i}`
entries; the next oracle is `u_i` reshaped, with
$$ a_{i+1} + b_{i+1} = b_i , $$
and `y = u_m` is sent in the clear. The paper's `X̃_i` is our `M_i`
transposed, its `k'_i` our `a_i` and its `k_i` our `b_i` (prover step
1.4.3 writes `r_i` in `F^{k_i}`, verifier step 1.4.2 in `F^{k'_i}`; only
the latter fits `X̃_i r_i`). Reshaping puts `M_{i+1}`'s row index on the
high bits of `u_i`'s index, so oracle `i + 1`'s rounds are the next
column rounds, top bit first (`verify.rs:240`).

### 5.2 The verifier as tape content

Verifier steps 1.1–5 of `2025/1187 §6.2`. *Items* are reads, squeezes,
nodes and leaf calls; a *record* is §2's.

| step | items | record |
| --- | --- | --- |
| commit | `Cap` reads of oracle 1 (L1) | |
| head | today's row half up to its rounds: `λ`, the ring switch (the orbit derivation), `r''` (the eq table), formulas | |
| oracle 1's rounds | `a_1 = ν` × (`RoundPair`, `FoldNonce`, `α_i`, grind squeeze) | |
| `i = 2 … m` | oracle `i`'s root: `RoundCap` reads (a new tag, arity 2, unpadded; step 1.1) | |
| | set `i − 1`: `PowNonce`, `q_{i−1}` query squeezes (step 1.3.1) | |
| | `core.position_bits` on them (leaf (a), §5.3) | |
| | `v_{i−1}`: `q_{i−1}` symbols, `Symbols` reads (new tag `0x37`, arity 8, unpadded; step 1.3.2) | |
| | `β_{i−1}`: `q_{i−1}` squeezes; `c ← c + Σ_j β_{i−1,j} v_{i−1,j}` (step 1.4.1) | |
| | `a_i` rounds on oracle `i`'s rows: (`RoundPair`, `FoldNonce`, `r_{i,k}`, grind squeeze) (step 1.4.2) | |
| | | oracle `i − 1`: point `r_{i−1}`, `Sent { v_{i−1} }` (step 1.3.3) |
| last | `y`: `UBar` reads (step 2) | |
| | the `b_m` column rounds of `y`, ending at `ξ` | |
| | set `m`: `PowNonce`, the tape's last read, then `q_m` squeezes (step 3) | |
| | | oracle `m`: point `r_m`, `Code { E_m, y }` (step 4) |
| | the terminal (§5.3): arithmetic, `pcs.row_mle` on `y` at `ξ`, and the contraction when a relation names a pad (step 5) | |

The paper's step 5 takes the batched weight's inner product with all of
`y`, the weight partially evaluated at `2^{b_m}` points; this design runs
the column rounds to the end, as today, which the paper allows: "the
final check (14) can itself be reduced via the sumcheck protocol"
(`2025/1187 §4.3`). Every weight is then needed at one point. The
batching takes the paper's uniform `β_j` (`2025/1187 §4.3`), the running
claim at coefficient one (§12 Q1).

### 5.3 The two leaves

**(a) `core.position_bits`.** Inputs: one set's `q` query challenges, in
squeeze order. Param: the bit range `(0, log_domain)`. Outputs:
`q · log_domain` elements, query-major, each `0` or `1`, bit `b` of
`p_j`. It knows no code; the generator row is arithmetic. On the coset
domain `ω_p = u_0 + Σ_b p_b γ_b` (`docs/zk-lincheck.md` §4.3, `γ_b` the
domain's basis), row `p` of `E_i` is `⊗_k (1, Ŵ_k(ω_p))` over its `b_i`
message bits (`morps-ntt/src/basis.rs:178`), and `Ŵ_k` is F₂-linear:
$$ \hat W_k(\omega_p) = \hat W_k(u_0) + \sum_{b < d_i} p_b \, \hat W_k(\gamma_b) , $$
the outputs combined with constant coefficients, free in a parent
(`AGENTS.md` §7), the constants on the tape so the key fixes the basis.
The row's multilinear extension at `ζ`, LSB-first, in characteristic 2,
costs `2 b_i − 1` products a query:
$$ \widetilde E_i(p, \zeta) = \prod_{k < b_i} \big( 1 + \zeta_k + \zeta_k \, \hat W_k(\omega_p) \big) . $$

**How they enter the weight.** The weight on oracle 1's column index is
today's residual `μ̃` plus the batched rows. Let `ζ_i` be the point of
`u_i`'s index, LSB-first: the challenges of every round after oracle
`i`'s own (`r_{i+1}`, …, `r_m`, then `ξ`), reversed. The terminal is
$$ \Big( \widetilde\mu(\alpha, \zeta_1) + \hat P(\bar\lambda, \alpha, \zeta_1) + \sum_{i=1}^{m-1} \sum_{j} \beta_{i,j} \, \widetilde E_i(p_{i,j}, \zeta_i) \Big) \cdot \widetilde y(\xi) + c_{\mathrm{last}} = 0 , $$
`μ̃` written by `mu::mu_at` at `ζ_1` where today it takes `ξ`
(`verify.rs:315`), `λ̄` the batch's point (`batch_point`), `P̂` absent
when no relation names a pad (`verify.rs:296`), and `c_last` the last
round's claim, as today's `emit` (`verify.rs:320`).

**(b) The row contraction at other points** is the contraction formula
and `pcs.row_mle`, its id and param unchanged
(`docs/verifier-artifact-format.md` §4.1, §7.1). The contraction is one
formula at one point, `(λ̄, α, ζ_1)`, its column part assembled from
several rounds; L11's "`ξ` its `ν_c` inputs" becomes "its column point is
every round's challenges after `α`, in order". `pcs.row_mle` is on `y` at
`ξ`. A clear level contracts nothing (`docs/verifier-artifact-format.md`
§5.3), so the first Ligerito, which is clear (§9), changes neither.

### 5.4 What crosses between the two kinds

Every datum is made by a read or a squeeze and read by both sides: the
query challenges by the record's `queries` and by leaf (a) only (Q3);
`v_i` by `Target::Sent` and the claim update; `y` by `Target::Code` and
`pcs.row_mle`'s context; the fold points by `point` and the rounds, `μ̃`
and the rows' MLE; the roots by `root` alone. **Nothing computed inside
a record is needed as an arithmetic value.**
The record's fold is compared with `v_i`, which arithmetic reads as
sent, and the generator rows come from leaf (a). No `eval`, no record
output and no new node kind is needed.

## 6. Admission for a list

Each rule protects the claim that a set's positions are one verifier
message of full entropy, spent once, drawn after everything they must
bind; today they are `check_query_half` (`pads.rs:159`) and
`query_sets` (`table.rs:752`). Records `1 … m` are in list order.

| rule | protects against | statement | true by construction |
| --- | --- | --- | --- |
| **L10a** roots | a cap not the commitment's | record 1's `root` is exactly the `Cap` reads; record `k ≥ 2`'s a run of `RoundCap` reads; every `RoundCap` read is one record's | the leaf class, the path's levels |
| **L10b** targets | the last fold checked against a claim; a stray message | the last target is `Code`, every other `Sent`; `Code.message` is exactly the `UBar` reads, `matrix` is `pcs.encode` at `(log_domain, ⌈log₂ len⌉)`; each `Sent` run is `Symbols` reads, every `Symbols` read one record's | the two checks, one fold, one `code.at` |
| **L10c** points | a fold at prover-chosen values | each point is round challenges; record 1's the first `ν`; the points disjoint and in list order | a point is challenges |
| **L10d** nonces | an unchecked nonce | each derived `PowNonce` a clear read of arity 1; every `PowNonce` and `FoldNonce` read one record's; the last record's nonce the tape's last read | the zero claims are exactly the nonces' halves and the grinds |
| **L10e** salt | a relabelled magic | `salted` exactly under a hiding mode | |
| **L10f** count | Ligerito where zk is undesigned | more than one record only under the clear magic | |
| **Q1** one message | a read between squeezes | as today, per record | |
| **Q2** order | positions known before what they bind | for record `k`: its root before its point, both before its first query squeeze; a `Code` message before it; a `Sent` record's queries after record `k + 1`'s root, and its symbols after its last query squeeze and before record `k + 1`'s point | |
| **Q3** no field use | the positions' entropy spent twice | no node, check, relation, output or call argument reads a query challenge, but one `core.position_bits` call a set: all its challenges in order, param `(0, log_domain)` | no node reads a record |
| **Q4** grind apart | ground position bits | — | positions are bits below 40, grinds bits from 64; the sweep (`table.rs:808`) goes |
| **D** distinct | a squeeze in two roles | the query ranges pairwise disjoint, and disjoint from every point and grind challenge | |

**Why Q2's order.** Oracle `k + 1` is committed before `S_k` (prover
step 1.1 precedes 1.2), or the prover fits `M_{k+1}` to false symbols at
known positions; the symbols precede the next point, whose rounds reduce
their claim; a point after its root is the proximity-gap condition.

**Q3's exemption, and why it is sound.** An artifact reading a query
challenge as a field value can spend the squeeze twice, as a position
and as another challenge (a batching coefficient, a round challenge), so
a prover grinding the nonce for good positions also picks that
challenge; and it can read bits past the positions. The exemption is
exact on the input side: one call a set, its challenges only, its
position bits only, so the outputs are a function of the positions
alone, which is what verifier step 1.4.1 consumes. **Admission cannot
see how arithmetic uses the outputs**: arithmetic checking a position
bit against zero would let a prover grind positions into a subdomain.
That is the trust every level already places in its arithmetic (no rule
checks the row half's rounds), resting on the tape being the generated
verifier the key names. §12 Q3 asks whether to add a rule.

## 7. Security accounting

**Today** `OpeningDims::of_set` (`security.rs:372`) reads one set's
numbers, `challenge_classes_at` (`security.rs:292`) prices fold rounds,
column rounds and queries beyond Johnson (`docs/pcs-interface.md` §9),
and `Security::reaches` (`security.rs:272`) compares the weakest class
with the target. **Generalised**, `OpeningDims` is a list of per-set
dims read off the records, and the rounds no point holds. The classes,
in transcript order: per set its fold rounds, its queries and, for
`Sent`, its batching; then `y`'s column rounds. `reaches` is unchanged:
a multi-round opening meets the target class by class.

**Pricing.** A list of one keeps today's classes and numbers. A longer
list prices every set `k` at unique decoding, `ρ_k` its code's rate:

- a fold round, plus `fold_grind` ([DG24] per challenge,
  `2025/1187` eq. (4)):
  $$ 128 - d_k \ \text{bits} ; $$
- the set's queries together, plus `grind` (`2025/1187 §6.4`):
  $$ -q_k \log_2 \frac{1 + \rho_k}{2} \ \text{bits} ; $$
- a batching 128 bits (uniform `β`, `2025/1187 §4.3`) and a sumcheck
  round 127 (degree 2, `2025/1187` eq. (12)).

**From the paper, ours, unproved.** The paper proves soundness at the
unique-decoding radius only, a unique close `X̃_i` at every round
(`2025/1187 §6.3`), with a total error (17) summed over rounds and the
query count
$$ |S_i| = \Big\lceil \frac{\lambda + \log_2 \ell}{-\log_2((1 + \rho)/2)} \Big\rceil . $$
Its per-round terms, checked against the rendered (17) for
Reed–Solomon codes, are `2k/|F|` for the sumcheck, `(|S_i| + 1)/|F|` for
the batching, `m_i k_i/|F|` for the fold and a query term. **(17) prints
the query term's base as `(m_i − 2^{k_i} − 1)/(2 m_i)`**, which is
`(1 − ρ)/2`; the count above (`2025/1187 §6.4`) and unique decoding give
`(1 + ρ)/2`, which this document prices, the larger error. (18)'s sum
and tail differ the same way. The batching term is `q + 1` over the
field, so a set's batching is priced at `128 − log₂(q_k + 1)` bits, not
128. **Ours**: pricing per class,
round-by-round soundness, the model `Security` uses today; the paper's
bound is a total, whose `log₂ ℓ` our model does not pay. Round-by-round
soundness of Ligerito is **not proved**, here or in the paper. Pricing
beyond Johnson rests on a query reaching a word sent in the clear; an
intermediate oracle is checked against a committed one, with no
list-decoding argument (no out-of-domain samples), so a longer list is
priced at unique decoding throughout, the last set too, as the paper's
induction asks uniqueness of every oracle. Ligerito's dimensions are a
convex program (`2025/1187` Appendix A), not `Shape::search_for`'s sweep
of one code, so stage 3 prices a specified shape.

## 8. The parent

**Hash layout.** `HashLayout::of_query` (`layout.rs:367`) takes the list; H1–H2
(`docs/lowering.md` §4.1) become per record (a node class of
`q_k · L_k` instances, a leaf class of `q_k` of `16 · rows_k` bytes).
**H4**: each record's nodes then leaves, in list order, then the
transcript and the application (`classes.rs:46-60`); for one record,
today's order. Merging the node classes (H5) is §12 Q4.

**Tiles.** `Reads` (`layout.rs:134`) splits into a shared part and one
`SetReads` a record: its path's four tiles, `PCS.Cols`, `Leaf.Hashes`,
`PCS.Sel`, `PCS.Caps`, and its target's run (`PCS.Row`, or a new T1 tile
`PCS.Symbols`). Zero boxes come from each record's derived zeros.

**The plan** (`lower.rs:270`): per record in list order its query-set
step then its path step, then the System step (S3). A `Code` record's
step is today's `SetStep`. A `Sent` record's is the same engine with its
code side (the code's rows at the positions, from their bits) replaced
by a lookup on `PCS.Symbols`. S6 holds per record: the System step's block must copy every
point challenge (`LowerError::Alphas`). A new rule **A4**:
`core.position_bits`'s outputs are parent scalars of the System step's
block, proved by a second claim on that set's `PCS.Sel` at the block's
point (T8), as A3 proves `pcs.row_mle` by the `ũ` term.

**The witness filler** reads `RecordHash` keyed by record and tag, so
leaves of two widths under one tag do not merge.

**Cost, broadly**, per `Sent` set `k`: `q_k` leaf hashes of
`⌈16 · rows_k / 128⌉` blocks and `q_k · L_k` node hashes; on the child's
transcript the root, `q_k / 8` symbol messages, `q_k` batching
challenges and `a_{k+1}` rounds; in the parent one query-engine and one
steering run, and about `2 b_k q_k` gates. All grow linearly in `m`. **A
census is needed** before stage 3 (`AGENTS.md` §8): a unique-decoding
Ligerito is estimated to enlarge the deployed proof, which is why every
shape is Ligero today (`docs/pcs-interface.md`).

## 9. Zero knowledge

The paper is silent. Today's zk opening touches the query phase three
ways: salted leaves (`docs/proof-format.md` §3.5); `q` uniform padding
symbols a row on a coset, so any `n_queries ≤ q` opened positions are
jointly uniform (`docs/zk-lincheck.md` §4.3, enforced at `verify.rs:361`);
and the random row masking `ū` (`docs/zk-lincheck.md` §4.2). A list of
one keeps all three; the `q` bound stays the PCS's.

**Open for Ligerito**, not answered here:

- Each intermediate oracle's columns reveal `q_i · rows_i` symbols of a
  fold of the witness, and `v_i` reveals `q_i` more: what covering
  randomness each oracle needs, and whether the count closes
  (`AGENTS.md` §4).
- Every random value is drawn before the first challenge (`AGENTS.md`
  §4), so an intermediate oracle's masks are drawn in `commit` and
  committed under a later root; how they enter later claims is unstated.
- zk-Ligero's mask constraints hold for one fold and one sent row
  (`docs/zk-lincheck.md` §2); what a masked reshape must satisfy, and
  whether intermediate leaves need salts, is open.

Until then L10f refuses a longer list under a hiding magic.

## 10. What is built now, and later

**Stage 1: the record, and Ligero as a list of one.** About −400 to
−500 Rust library lines and −290 Python (a read-only count, not redone
here; consistent with `table.rs`'s 847 non-test lines, `query.rs`'s 204
and `table.py`'s 256 mostly going). **Ligerito forces on
stage 1**: the list and a per-record trailer block with its count;
`root` as an element run; the point as explicit challenges, `fold_grind`
per record; both target kinds in the codec (`Sent` refused by L10b in a
list of one), so stage 2 needs no second magic; `RecordHash` keyed by
record; L10's order stated per record. Files:

`morps-core/src/{table, query, channel, sym, trace, interp,
artifact}.rs`; `morps-artifact/src/{artifact/pads, security, file}.rs`;
`verify.rs`; `morps-iop/src/keccak/{classes, region/layout,
region/opening}.rs`; `morps-snark/src/recursion/{lower, honest,
chain/stats}.rs`, `morps-snark/src/pads/{verify, tests}.rs`, the
admission harness and the tests that build tables;
`python/morpsa/{table, interp, artifact, proof, run_fixtures}.py`; the
docs (`verifier-artifact-format.md` §2, §3.1, §9–§11, `proof-format.md`
§3.4–§3.5, `lowering.md` §4, `recursion.md` §11, `hash-layout.md` §3.1,
a D-entry).

**Stage 2: several sets.** L10a–L10f for `m > 1`, the trailer's
blocks, per-record classes, tiles and steps, the `Sent` engine variant,
`OpeningDims` as a list, the unique-decoding classes; no pin moves; a
hand-recorded two-set tape run, each new clause refused by mutation.

**Stage 3: Ligerito's rounds.** `RoundCap`, `Symbols`,
`core.position_bits`, Q3's exemption, A4, and the PCS: what
`docs/pcs-interface.md` §1.1 lists as each PCS's own (construction, a
specified `Shape` and its pricing, `open` sending later roots under
their own tag per `AGENTS.md` §4, `of_artifact` rebuilding
oracles `2 … m` from the records). The
geometry record keeps describing oracle 1 only; the trait's signatures
do not change.

## 11. Alternatives considered

- **Keep the table language.** Its generality is paid for and unused:
  one program, whose shape every reader re-derives. Ligerito would add a
  second positions table, `code.mle` and `eval`, and a longer shape to recognise.
- **Each operation as a leaf call** (about −150 lines). Two holes: a
  column's advice depends on the positions, which a leaf's context
  cannot express, and the checks become gates in a parent unless such
  leaves are exempted from extraction, which is the record renamed.
- **One hard-coded Ligero record, no target enum**: a second magic at
  stage 2.
- **Generator rows by a leaf with the code as param** (outputs
  `Ŵ_k(ω_p)`, `morps-ntt/src/basis.rs:178`): its parent claim is a fixed
  matrix along `PCS.Sel`'s bit axis, a short sumcheck more.
- **Generator rows as a claim on `E_i`** (`code.mle`): saves `2 b q`
  gates a set, costs an engine an Encode matrix (§12 Q2). **Fold point
  as nodes**, as today: §2.

## 12. Open questions, and what was not checked

1. **Batching**: the paper's `q` uniform `β` a set, or an eq tensor over
   `⌈log₂ q⌉` challenges (about `q` fewer squeezes, error `⌈log₂ q⌉`-fold)?
2. **Generator rows**: arithmetic (about `2 b q` gates a set), or a
   claim on `E_i` (an engine)?
3. **Q3's output side**: accept §6's trust argument, or add a structural
   rule on the readers of `core.position_bits`'s outputs?
4. **Node classes**: one a record, or merged across records?
5. **Pricing a list**: unique decoding for every set, the last included?
6. **Whether to build past stage 1**, given that every shape is Ligero
   today and §8's cost.

**Not checked.** The paper's equations other than (17) and (18); the
line counts; Python beyond its file list; whether a `Sent`
target is a small change to `lookup_encode::query`; the admission
harness's mutations; whether the paper draws `S` without repetition
(squeezes keep repeats, priced as today).
