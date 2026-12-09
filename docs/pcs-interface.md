# The linear-query PCS interface

**Status:** normative spec of the contract between a statement and the
commitment: what a caller hands `morps-pcs`, what it gets back, what the
opening puts on the transcript, how a shape is chosen, what the
prover holds, and what the opening's challenges are worth (§9), and the
trait a driver proves over (§1.1). Last checked against code 2026-11-14.
Code wins until this doc is fixed. A level's artifact carries this contract
on its tape ([`verifier-artifact-format.md`](verifier-artifact-format.md)
§10.2: the opening's numbers its query half, the row half's context its
leaves' params) and the commitment's geometry, for a setup, in its level
part (§10.3): nothing outside them, the
`pcs.*` leaves and the opening's fragment of the schedule may depend on
the identifier.

**Where this sits.** The algebra of the opening (the mask region, the
ring switch, the sumchecks, zero knowledge, `μ̃(ξ)`) is
[`zk-lincheck.md`](zk-lincheck.md); the packing basis and the two row alphabets are
[`packing-field.md`](packing-field.md); the padded level
whose system rows and claims arrive here as constraints is
[`zk-pads.md`](zk-pads.md) (§5.6 the batch);
a level's use of the commitment is [`matrix-folding.md`](matrix-folding.md)
§5 and [`global-circuit.md`](global-circuit.md); the transcript's rules
are [`transcript.md`](transcript.md) and its sponge
[`hash-function.md`](hash-function.md); the proof file is
[`proof-format.md`](proof-format.md).

**Code.** `morps-core/src/cs.rs` (the `Pcs` trait, `Witness`,
`LinearClaim`, the commitment's messages) and `cs/` (`grid`, `constraint`,
`eval`: `evaluate` and `check`, `regions`: the allocator);
`morps-core/src/testing/trivial.rs` (the trivial PCS);
`morps-pcs/src/zk.rs` (Ligero's `Pcs`, its `cs::Pcs` impl, `ZkProof`),
`ligero/` (the protocol: `constraints`, `layout`, `commit`, `protocol`,
`mu`, `fast`, `twist`), `mode.rs`, `shape.rs`, `geometry.rs`, `msg.rs`;
`morps-artifact/src/leaf.rs` and `file.rs`.

The commitment is a **linear-query oracle** over a committed bit vector.
It has no evaluation API: a point evaluation is the linear query whose
slot weights are an eq tensor (`morps_field::eq_table`). A statement
reduces what it proves about the committed bits to constraints of one
type (§2) and hands them over; the code, the encoding, the Merkle tree,
the queries and the grind are the protocol's and invisible to it.

**One protocol, two modes, one level.** Every shape is Ligero, and an opening has one level. The mode
is a zero-sized marker at the *construction* boundary (`mode::Plain`,
`mode::Hiding`) that picks a `Layout` and is never consulted again: the
prover and verifier bodies read the layout and name no marker
(`tests/mode_stays_at_the_boundary.rs`), and the two modes run the same
verifier (`plain_and_hiding_share_one_verifier`). There is one claim
type, one constraint source, one `open` and one `verify`.

---

## 1. Objects

**The witness.** A bit vector, handed over *packed*: the caller's
`F128` words, `packed_len()` of them, bit `j` of a word at polynomial
coordinate `j`. The commitment reads **cells** out of the words, one
word a cell: a cell of a `P`-row is 128 consecutive bits read in the
packing basis `x^u` ([`packing-field.md`](packing-field.md) §2); a cell
of an `L`-row is one whole field element.

**The grid.** `morps_core::cs::Grid { p_rows, l_rows, log_wit_cols }` is
**the witness's box**: the geometry every constraint addresses, and
**all a constraint ever reads of the PCS**. It is not the PCS's matrix:
the factoring is the layout's tiling, and a PCS commits the cells as its
own matrix (Ligero happens to commit these rows). `p_rows` **`P`-rows** of the packed bit witness, then
`l_rows` **`L`-rows** of field-valued cells, all `2^{log_wit_cols}`
columns of 128-bit cells wide. A cell's flat index is
`y = x·wit_cols + c`, so a claim's point over cells is `[cols ‖ rows]`,
LSB-first. The caller's words are

```
packed_len() = (p_rows + l_rows)·wit_cols
```

and the **flat bit axis** is the two runs concatenated: the `P`-rows'
bits, then the `L`-rows' from `Grid::l_base_bits() = p_rows·wit_cols·128`.
`Grid::committed_cell` is the one reading of words as cells and
`Grid::packed_bit` reads a bit straight off the words. An allocator
element is a cell.

**The packing** is 128 bits a cell: `morps_field::PACKING = 128`
(`LOG_PACKING = 7`) is the
length of every slot-weight vector, the ring-switch message's 127 sent
values and the seven `r''` challenges
([`packing-field.md`](packing-field.md) §3).

**Isolation by alphabet**: no bit-weighted
species may carry weight on an `L`-row ([`packing-field.md`](packing-field.md)
§2; [`zk-lincheck.md`](zk-lincheck.md) §1, D7). A rank-1 term's row table is truncated to the `P`-rows, and an
`Explicit` cell above them is refused when the batch is built. A cell
read whole is exempt and is how every `L`-row cell is addressed.

**The allocator.** `morps_core::cs::regions::Regions` places a
statement's regions on the flat bit axis: bit regions below the `L`-row
seam, element regions (anything a `Slot` names, 128 bits each) above it,
one cursor, so a statement places all its bit regions before its element
regions. `Regions::for_grid(&grid)`
is the allocator over a box. A padded level's slots are placed by its
layout (`Layout`, [`zk-pads.md`](zk-pads.md) §2.1).

**What the caller gets back.**

```rust
// cs::Pcs (§1.1), and the commitment's messages in morps_core::cs
commit(&[F128], ProverSeed)                                 -> (Vec<Digest>, ProverData)
send_commitment(&[Digest], &mut Prover<S>)
read_commitment(n, &mut Verifier<D>)                        -> Result<Fixed<Vec<Digest>>, VerifyError>
sample      (&ProverData, &mut Prover<S>)                   -> Sampled
read_sample (SampleShape, &mut Verifier<D>)                 -> Result<Sample<D::Val>, VerifyError>
open        (&ProverData, &Sampled, &[Constraint], &[Folded], &mut Prover<S>) -> Opened
advice      (&Opened)                                       -> Advice
verify      (&[D::Val], &Sample<D::Val>, &[Constraint<D::Val>], &mut Verifier<D>) -> Result<(), VerifyError>
// Ligero's own, feature `testing`
proof_of    (&[u8], &query::Opened)                          -> Result<ZkProof, VerifyError>
```

There is one opening, and it runs on its caller's transcript (§3):
`open` and `verify` bind nothing of their own. The caller's handle must
have sent the commitment (`send_commitment`) and bound every claimed
value before `open`; on the verifier the claims are the domain's `Fixed`
values, the commitment the elements of what `read_commitment` read, and
the trailer the handle's advice (`Pcs::advice`). `proof_of` reads a
`ZkProof` off an opening's messages and its trailer; both are test code
(feature `testing`). Tests open on
`morps_pcs::testing::{opening_prover, opening_verifier}`, which send the
cap and absorb the claimed values, and verify through Ligero's
test-only inherent `verify`, which sets the advice and calls the trait's.

Ligero's commitment is the Merkle cap, the tree's `2^c` digests at the
cap depth `c` and no root, which is what a transcript absorbs. The seed
(`morps_hash::prg::ProverSeed`) is the caller's in both modes, taken by value and spent on the one
commitment: `Plain` draws nothing from it (`plain_is_not_hiding`), but a
hiding commitment must be *given* its randomness, and is hiding exactly
when the seed is secret. Each purpose reads its own labelled stream of
the seed — `pcs.mask`, `pcs.pad`, `pcs.random_row`, `pcs.query_pad`,
`pcs.salt` (`ligero::commit::commit_from`, `docs/hash-function.md`
§5.2). `ZkProof` is the opening as decoded from the prover's log
(`orbit`, `rounds`, `u_bar`, `pow_nonce`, and the trailer `opened`);
`size_bytes` and `breakdown` (`ProofBreakdown`) are accounting. A
function that reads a proof returns `morps_core::VerifyError`: a refusal is a `Reject { at,
index }` naming the check (`"pcs merkle"`, `"pcs query"` with the query
number, `"pcs nonce"`; a level names its opening `"opening"`), a stream
that does not walk the shape is `Stream`, and the verifier's own inputs
disagreeing is `Setup`, a batch that does not fit the grid included.
Constructors and shape code (`Pcs::with_*`,
`Shape::search_for`, the batch's validation) return a `String`, a shape
error for a person to read.

`ZkPcs = Pcs<Hiding>` and `PlainPcs = Pcs<mode::Plain>` are the two
instantiations, `ZkShape = Shape<Hiding>`; `ZkProof` and `ZkProverData`
serve both. There is no second implementation behind the
names.

**Invariants.** Constraints are verified in the order the prover passed
them: the batching coefficients are assigned in list order, so the order
is part of the wire. A batch shares one opening. `ZkProverData` is
opaque. An empty batch is an error, not a vacuous accept. Under `Plain`
the commitment is binding and not hiding.

### 1.1 The `Pcs` trait

A driver (`snark::prove`, `snark::verify`) proves over any
`P: morps_core::cs::Pcs<Mode = M::Pcs>`, `M` its pad mode, and names no
PCS type: the protocol code (`morps-snark/src/{pads/, walk.rs, prove.rs}`)
reads `grid`, `commitment_len`, `commit`, `sample_shape`, `sample`,
`open`, `advice` and `verify` and nothing else; `sample`'s points go to
`open` by value, never held in the prover data.

```rust
pub trait Pcs {
    type Mode: Copy + 'static;   // the hiding marker a pad mode names
    type ProverData;             // what commit keeps: every random value of the opening
    type Sampled;                // what sample returns for open: the sample's points
    type Opened;                 // the proof file's trailer
    fn grid(&self) -> Grid;      // the witness's box; its own matrix is private
    fn commitment_len(&self) -> usize;   // Cap messages, the proof's first
    fn commit(&self, cells: &[F128], seed: ProverSeed) -> (Vec<Digest>, Self::ProverData);
    fn sample_shape(&self) -> SampleShape;   // none by default
    fn sample<S: Sinks>(&self, pd: &Self::ProverData, p: &mut Prover<S>) -> Self::Sampled;
    fn open<S: Sinks>(&self, pd: &Self::ProverData, sampled: &Self::Sampled, batch: &[Constraint],
                      hints: &[Folded<'_>], p: &mut Prover<S>) -> Self::Opened;
    fn advice<'a>(&self, opened: &'a Self::Opened) -> Advice<'a>;
    fn verify<D: Domain>(&self, commitment: &[D::Val], sample: &Sample<D::Val>,
                         batch: &[Constraint<D::Val>], v: &mut Verifier<D>) -> Result<(), VerifyError>;
}
```

- **The commitment** is `Cap` messages, clear, at every mode, the
  proof's first (`send_commitment`, `read_commitment`); the `Cap` tag means
  "the commitment, before the first challenge". A PCS's later roots, if it
  sends any, are its own messages under its own tag.
- **The opening** is last on both sides and interleaves with nothing:
  `open` sends at `sym::Plain` whatever `S` is, and `verify` draws its own
  challenges, reads its own messages and the handle's advice. Its checks
  on hidden values become the domain's relations, as every verifier's do
  (`Compiled<M>` collects rows, `Native` decides); that split, hidden
  against public, is the one the driver needs, and the tape records it.
- **One `verify`.** Ligero's is its row half (`verify_rows`) then its query
  half (`verify_queries`) on the same handle, the query half's refusals
  at "the opening's query half"; the halves stay Ligero's own, public for
  the tests that record the row half alone. A PCS whose rounds alternate
  arithmetic and table checks (Ligerito, `2025/1187` §6.2) has no row half.
  The driver holds the opening's verdict across its count check, so a
  parent reading a child's run gets its atoms whatever the opening decided.
- **`Folded`** is a prover hint a PCS may ignore (§2.3).
- **Inherent to each PCS**: construction, the shape search and pricing
  (`OpeningDims`, `Shape`), `of_artifact`, the typed opening a test reads (`ZkProof`), and recursion's
  consumers of a Ligero child. Of a PCS's numbers the driver reads `grid`
  and `commitment_len` only.

### 1.2 The trivial PCS

`morps_core::testing::trivial::TrivialPcs<M>` is the test-only second
PCS: its commitment is the cells, two to a digest; `open` sends nothing;
`verify` evaluates each constraint on the cells in the domain's
arithmetic and states its difference as a relation, refusing a
commitment it cannot read in the clear. It verifies at `Native` and,
through the driver's walk, at `Compiled<Clear>`
(`the_driver_proves_and_verifies_over_the_trivial_pcs`); a recording
domain hides the cells, so it records no tape and makes no admitted
artifact. `M` is the plain marker (`morps_artifact::mode::Plain`): it
hides nothing.

**The definition.** `morps_core::cs::{evaluate, check}` are what "the
batch holds" means: each species evaluated on the cells (§2.1), the
batch's shape checked by `Constraint::fits`. They are the oracle every
opening is tested against and the level prover's debug check. Ligero's
`Constraints` is not a second evaluator: it lowers a batch into the
opening's streams and takes its shape checks (`Constraint::fits`) and
rank-1 tables (`Grid::rank1_tables`) from `cs`.

### 1.3 Zero knowledge, as a driver needs it

The driver's pads cover the IOP and the system, sized from the layout
([`zk-pads.md`](zk-pads.md) §2.1); the commitment's slots carry no pad.
It needs no number of a PCS, only three properties: the hiding mode is
the type the pad mode names (`P: Pcs<Mode = M::Pcs>`), all of the PCS's
randomness is drawn in `commit` from the proof's seed, and the opening is
zero knowledge for any batch with public coefficients and values. Each
PCS accounts its revealed scalars against its own covering randomness
(Ligero's: [`zk-lincheck.md`](zk-lincheck.md) §4); the account is the
PCS's test, not a trait item. AGENTS §4's "one commitment a level" binds
the witness, the pads and every random value to before the first
challenge; an opening's later Merkle roots are messages, functions of
what was fixed and of the challenges.

### 1.4 The region handed down

The driver owns the layout (`Layout::laid` places the witness block,
the pads, the free cells and the system run); a statement owns its layout
inside its block (Keccak's `DenseBox::new(&cs::Grid)`); the PCS sees
`cells: &[F128]` and maps them to its own matrix. The `cs::Grid` is read
off the artifact's geometry record (`Geometry::grid`): the box's
`2^log_rows` `P`-rows of `2^log_cols` cells, the first `p_rows`
committed (`Grid::committed`), the `l_rows` `L`-rows after them; a
prover holding its Ligero instance reads the same grid off it
(`cs::Pcs::grid`). The column map the record carries is always the
whole row (§4.4). The lookup-encode statement a child's opening implies
is read off the opening's numbers (`OpeningStatement::of(&OpeningDims)`), as
the tape states them. Ligero's own rows (pad rows, the random row) come
from its mode, not the record.

---

## 2. The claim

### 2.1 `Constraint`

Every claim on a committed grid has one shape: a **rank-1 part**, a
**sparse part** of named cells, **field tensors**, and a value. It is
generic over the value ring `V` (`F128`, or a verifier's domain under
`cs::lift_batch`). The types are `morps_core::cs`'s; `cs::evaluate` is
the meaning below, written once (§1.2).

```rust
pub struct Rank1<V = F128> { pub point: Vec<V>, pub weights: Vec<V> }   // 128 slots
pub enum CellShape {
    Explicit(Box<[F128]>),   // a fixed 128-long bit-weight vector, scaled by the coefficient; P-rows only
    Field,                   // the cell read whole, at the coefficient
    Row,                     // a Field cell of one of P̂'s rows; the verifier contracts them in one leaf
}
pub struct FieldTensor<V = F128> { pub first: usize, pub point: Vec<V>, pub coeff: V }
pub struct Constraint<V = F128> {
    pub rank1: Option<Rank1<V>>,
    pub cells: Vec<(usize, CellShape, V)>,   // (flat cell index, how it is read, coefficient)
    pub value: V,
    pub tensors: Vec<FieldTensor<V>>,
}
```

meaning

```
  Σ_{x,c,u} eq(point[cbits..], x)·eq(point[..cbits], c)·weights[u]·bit_u(cell(x, c))
+ Σ_{(y, Explicit(v), g)} Σ_u g·v[u]·bit_u(cell y)
+ Σ_{(y, Field|Row, g)}   g·cell y
+ Σ_{tensors}             coeff·Σ_{c<2^k} eq(point, c)·cell(first + c)       =   value
```

with `cbits = grid.log_wit_cols` and the rank-1 row table truncated to
the `P`-rows (the claim's MLE semantics are the zero-extended grid's).
Slot `u` is packing-basis coordinate `u`, `β_u = x^u`, and a slot
vector is 128 long. Cells may repeat; every consumer
accumulates.

- **A rank-1 part** is the eq-tensor claim on the bits; with slot weights
  `eq_table(intra)` it is a point evaluation of the bit MLE at
  `intra ‖ point`.
- **A field cell** says `g·cell(y)`: it has no slot weights, so it is
  absent from the batched bit weight, from the ring-switch message and
  from the residual map, and its residual weight is its batched
  coefficient ([`zk-lincheck.md`](zk-lincheck.md) §3.2). It is the idiom
  of a field-linear row: `Σ g·cell = value` is the row (`row = 0` ⇔ that,
  in characteristic 2).
- **A row cell** is a field cell to the prover. The verifier does not
  evaluate row cells one by one: their whole contraction at `(y, α, ξ)`
  is one formula, the tape's nodes (`leaf::PHat`, §6).
- **A field tensor** is an aligned block of `2^k` field cells of one row,
  read at a point (a level's claim on its committed block). The verifier
  takes its share of the terminal in closed form, `ν + ν_c` products
  ([`zk-lincheck.md`](zk-lincheck.md) §7.3, S7).

**Refused when the batch is built** (`Constraint::fits`, a shape error,
for every PCS and the evaluator): a point of the wrong length, a slot
vector or `Explicit` vector of the wrong length, an `Explicit` cell on an
`L`-row, a cell or a tensor block outside the box. Ligero refuses besides
(`Constraints::new`) a cell on a virtual row of a row map (§4.4) and a
field tensor whose block is not `2^k`-aligned inside one box row: its
own matrix's refusal, not the claim's.

### 2.2 The constructors, and a level's batch

The constructors are the only place a species' mapping is written:

| constructor | rank-1 part | cells |
|---|---|---|
| `Constraint::linear(&LinearClaim, &Grid)` | the claim | none |
| `Constraint::masked(point, weights, &[(cell, coeff)], value, &Grid)` | the evaluation claim | one `Field` cell per named cell (the evaluation's pad), zero coefficients dropped |
| `Constraint::from_row_by(&Grid, &Affine<V>, element)` | none | one `Row` cell per slot the row names, at its coefficient, at the element `element` places it; the value is the row's constant |

`LinearClaim { point, weights, value }` is the spelling of what a
lincheck ends in, not a second claim type. `Constraint::masked` is what
a padded evaluation hands over: its cells have no slot weights, so the
constraint is rank 1 for the ring switch however many cells it names.
`Constraint::from_row_by` refuses a row naming a slot the layout does
not place (B1).

**A level's batch** (`morps_snark::pads::opening_batch`, the one place
the order is written, [`zk-pads.md`](zk-pads.md) §5.6), in wire order:

1. the witness's evaluation claim `w̃(r)`: a `Constraint::masked` whose
   rank-1 part is the lincheck point lifted over the grid and split after its seven in-cell coordinates, and whose one field cell is the evaluation's pad
   at coefficient 1, its value the evaluation as sent;
2. the statement's claims on its committed block, each a field tensor
   at the claim's point plus its value's pad, equal to the value as sent
   ([`recursion.md`](recursion.md) §3.6);
3. the system's `K₁` and `K₂`, each a `Constraint::from_row_by`: row
   cells on the system pads;
4. the hidden half: a field tensor a placed run of `u`'s hidden half,
   plus `h_y`, equal to `y_hid` as sent.

Under the clear twin every pad term is gone.

The protocol appends its three mask constraints after them (§5).

**Bit order.** LSB-first, no reversal at this boundary: `point[k]` is
the coordinate of cell-index bit `k`, `intra[b]` of in-cell bit `b`, and
a point over the whole bit cube is `intra ‖ cols ‖ rows`, `intra` the
seven in-cell coordinates.

### 2.3 `Folded`: the prover's fold of a rank-1 term

`Folded { at, residual }` hands the opening, as a **prover input**, the
fold of batch constraint `at`'s rank-1 term against the witness:

```
residual[j] = Σ_{x,c} eq(point[cbits..], x)·eq(point[..cbits], c)·bit_j(cell(x, c))
```

over the committed grid, one entry per packing slot: what a lincheck
computes on its way to the claim. It says **nothing about the
statement**: `verify` never sees it and it never reaches the wire. What
it buys is the opening's one witness-sized pass, since the rank-1 orbit
pass and `residual` are the two readings of one `128 × 128` matrix over
`F₂` (§7), so the opening bit-transposes it instead of scanning the
cells (`fast::f_acc_from_residual`). `Pcs::open` takes the folds; an
empty list is the same opening without them. A level's lincheck supplies
its evaluation claim's fold (`morps_sumcheck::linrows::Kept`). A fold for a
constraint with no rank-1 part, or of the wrong length, is refused; a
wrong fold yields a wrong message, so a rejected proof.

---

## 3. The transcript

**One stream.** The opening runs on the **caller's** duplex sponge,
through `morps_core::channel`'s two handles: `open` takes `&mut
Prover<S>` and `verify` `&mut Verifier<D>`, `open` re-moding for its
own bracket (`Prover::with_sinks(Plain, ..)`) because the opening's
messages carry no pads whatever the caller's mode: the mask is in the committed grid, not on the wire
([`zk-lincheck.md`](zk-lincheck.md) §4). There is no second transcript
and no seed handoff. After `open`/`verify` both sponges are in the same
state and the caller keeps composing; the crate-doc examples end in
`assert_eq!(tp.snapshot().challenge(), tv.challenge())`.

**The protocol reads no statement of its own.** Its schedule starts at
`λ`: the handle must bind every value the batch proves and the
commitment ([`transcript.md`](transcript.md) §2) before it, as a level's
transcript does (§3.2); nothing checks this at run time. The claimed
values precede `λ`, as D6 requires
([`zk-lincheck.md`](zk-lincheck.md) §5). The geometry, the grinds and
the axis maps are the verifier's own shape, fixed by a level's key
through its artifact; no transcript absorbs them.

### 3.2 Inside a level

A level's transcript is keyed by its verifier key; the level sends the
cap as its first messages (`channel::Cap`, tag `0x33`, one per entry), then
the commitment's sample (`Pcs::sample`: two points squeezed, one
`SampleAnswers`, tag `0x37`, the evader on the commitment's two halves,
[`beep-opening.md`](beep-opening.md) §3.2 rows 1–2), then
its statement, lincheck, fold and system run; the opening
continues on that transcript with no statement bind, since the level's
own transcript fixes the batch ([`transcript.md`](transcript.md) §2). A level's tape records the opening
after its own events, the query half's checks as tables, so a recursion
reads the opening off the child's tape.

### 3.3 What the opening absorbs

In order (`ligero::protocol::prove_committed`, `verify_row_half`,
`verify_query_half`; `morps_pcs::msg`):

| phase | messages and squeezes |
|---|---|
| — | squeeze `λ` |
| `msg::OPENING_SWITCH` | one `SHatHead` (tag `0x35`, arity 7) then 15 `SHat` messages (tag `0x30`, arity 8), carrying the 127 orbit values `t_1 … t_127`; seven squeezes of `r''` |
| `msg::ROW_ROUND` × `ν`, `var = [g_fold > 0]` | a `RoundPair` (`0x0C`, `[c₀, c₂]`); when the fold grinds, a `FoldNonce` (`0x34`, one element); the squeeze of `α_i`; when the fold grinds, the squeeze of the challenge carrying the round's grind bits |
| `cs::SAMPLE` after each row round but the last, `var = 1` | the squeezes of the next round's two points `z_{j+1}`; one `SampleAnswers` (`0x37`, arity 4); the squeezes of this round's two batches `γ_j` ([`beep-opening.md`](beep-opening.md) §3.2) |
| `msg::OPENING_ROW`, `var = K/8` | `K/8` `UBar` messages (`0x31`, arity 8), every one full; the squeezes of `γ_ν` |
| `msg::COLUMN_ROUNDS`, `var = ν_c` | `ν_c` `RoundPair` messages, a challenge squeezed after each; then the terminal `(μ̃(ξ) + B̃(ξ))·ũ(ξ)` |
| `msg::OPENING_QUERY` | one `PowNonce` (`0x32`); then `n_queries` query squeezes |

The first `ν` rounds bind the row variables and end at the row point
`α`; then `ū` is sent, the fold of the committed rows at `α`; the next
`ν_c = ⌈log₂ cube_cols⌉` rounds bind the column variables and end at
`ξ`. The rounds are one message kind with one `c₁` recovery
(`morps_core::round::sum_round`), and nothing is absorbed between them
but a row round's nonce, the samples' answers and `ū`
([`zk-lincheck.md`](zk-lincheck.md) §3.3). Round 1's samples are the
commitment's, read by the level after its cap (§3.2); round `j`'s claims,
reduced at `α_j`, join the running claim at `γ_j`, and their weight
reaches the terminal as `B̃(ξ)` ([`beep-opening.md`](beep-opening.md)
§3.1). Because `ū` precedes them, the column rounds are a sumcheck on
public data (§9). The verifier derives `V_field` from the orbit values
(the formula `leaf::OrbitCheck`) and raises the initial claim by it;
nothing is checked there. The row half ends with the column rounds and
the terminal `(μ̃(ξ) + B̃(ξ))·ũ(ξ)`; the query half starts with the nonce. Nothing is absorbed
between phases: a `Shape` is a run of one-kind phases, and a row round
interleaves two kinds, so the opening is `2ν + 3` phases, which are
framing and cost no byte. Whether the row rounds carry nonces is a
function of the shape alone (`OpeningDims::fold_grind_bits`), so every
domain — native, padded, traced — walks the same layout.

Each message is framed by its `channel::Tag`
([`hash-function.md`](hash-function.md) §5); there are no byte labels.
`t` and `ū` are prover data the domain-generic verifier computes on, so
they are messages and not raw absorbs (a raw absorb is invisible to a
recording domain); both are longer than `MAX_ARITY`, and an arity is
fixed per tag, so each is a run of eight-element messages. **The
queried columns, the cap and the sibling paths are never absorbed**:
they are checked against the cap inside the proof and travel in the
proof file's trailer ([`proof-format.md`](proof-format.md) §3.5).

### 3.4 The grind and the query positions

**The grinds** are on the transcript
([`hash-function.md`](hash-function.md) §5.1): a nonce is a message absorbed
*before* it is judged. The query phase's (`Transcript::grind`) wins when
the low `grind` bits of lane 1 of the next challenge, the first query
squeeze, are zero. A row round's (`Transcript::grind_second`, §9) wins
when the low `g_fold` bits of lane 1 of the *second* challenge after it
are zero: the first is `α_i`, all 128 bits of it, and the second is the
other half of the same digest, so the grind bits are disjoint from `α_i`
and cost no permutation. Each scan takes the minimum winner of the first
chunk holding one, so the proof does not depend on the thread count. The
verifier's checks are all the query half's: each nonce a widened `u64`
(its high half zero, [`proof-format.md`](proof-format.md) §3.3), and each
grind a check of the query set (the challenge's bits `64..64 + g` zero),
the query phase's first, then the row rounds' in round order. The row
half only reads the row rounds' nonces and squeezes their challenges; the
query half's tables decide on them ([`recursion.md`](recursion.md) §11).

**Query positions** come from the transcript with no hash of their own:
`n_queries` challenges are squeezed and each one's low lane, masked to
the low `log_domain` bits, is a position (`squeezed_positions`, squeeze
order, repeats included, the order the recursive query consumer
checks). The wire opens them sorted and deduplicated (`wire_positions`),
one column each. The cap depth is fixed by the statement's `n_queries`,
not by how many distinct positions survived
(`merkle::optimal_cap_depth`), so a colliding squeeze cannot move the
tree shape.

---

## 4. Shape and search

### 4.1 `Shape`, the schedule and the costs

`Shape<M: Mode> { m, k0, rows, log_domain, grind, target, eta,
n_queries, query_grind, fold_grind, q, grid }` (`shape.rs`, `M = Hiding` by
default): a geometry plus the soundness numbers its rate implies (§9). The message is
`K = layout.msg_len()` symbols a row (the committed columns, then under
`Hiding` the mask columns and the query padding,
[`zk-lincheck.md`](zk-lincheck.md) §4.3), encoded into the
`2^{log_domain}` **coset** domain at rate `ρ = K/2^{log_domain}`. The
coset is not optional: the padding block sits at a nonzero aligned
offset, so its masking subcode has a common multiplier that vanishes on
the principal subspace ([`zk-lincheck.md`](zk-lincheck.md) §5 D2). `Shape::layout()` is the crossing from the
shape to the object the protocol reads. `Shape::pcs_shape()` is its PCS's
recipe, `PcsShape { grid, log_domain, n_queries, grind }`
(`morps_pcs::geometry`), and `Pcs::build(&PcsShape)` the one constructor
(§5): `ligero`'s grid is unboxed (`committed == p_rows`), a searched one
boxed (§4.2).

**The query count** is a fixed point under `Hiding` (the count sets
`q = t.next_power_of_two()`, `q` sets `K`, `K` sets the rate): each query
closes `Proximity::per_query_bits()` bits at the true rate (§9), and
`t = ⌈(target − grind)/per_query_bits⌉`, where `grind` is the
**requested** query grind: a budget, the input that picks `t`. Under
`Plain`, `K` is the committed width and the iteration settles at once.
The fixed point then sets the two grinds the protocol runs: the query
grind is what the chosen `t` leaves, `query_grind = max(0, ⌈target −
t·per_query_bits⌉)`, never more than the request, and the fold grind is
`fold_grind = max(0, ⌈target − fold_round_bits⌉)`. Both roundings take
the difference `shape::BITS_TOLERANCE` (`10^{−9}`) low, so a whole
number does not round up through floating-point noise, and the class
check admits the same slack. A shape whose domain cannot hold the
message at a positive radius, whose grind passes 64 bits, or one of
whose challenge classes misses the target (`Shape::challenge_classes`)
does not resolve. `SearchOpts` defaults to the default deployed target (`Target::default()`, 120 bits; `Target::Bits100` is the other), a 16-bit query grind budget
(`DEFAULT_QUERY_GRIND`) and `η = √ρ₋/6` (`DEFAULT_ETA`, an `Eta`).

**The domain cap** is `shape::DOMAIN_CAP = 64`: the coset must be
proper, and the domain's basis is `x^0 … x^{63}` with offset `x^{64}`
([`packing-field.md`](packing-field.md) §4.1); the search's own ceiling
is `artifact::MAX_LOG = 40`, below it, and `Pcs::build` refuses a
domain past `MAX_LOG`.

**`Costs`** prices a shape from its layout: `proof_bytes` (the ring switch `16·127`, `32(ν + ν_c)` for the rounds, `16K` for `ū`, the nonces —
eight bytes each, the query phase's and, when the fold grinds, `ν` more —
the opened columns at their leaf bytes plus a salt each, the cap and the
paths), `leaf_hashes`, `node_hashes`, `verifier_perms` (the leaves,
the paths, the cap's and the messages' absorbs, one squeeze a round — a
row round's nonce shares its round's block and its grind its round's
digest — the nonce's block) and `encode_ratio` (encoded symbols per witness cell). A
plain layout is the same expressions over a shorter message.
`Shape::describe()` is a one-line summary, `L0 k0@1/2^r | clear 2^c`, or
under a region `R×C in 2^r×2^c +lL | 1/2^r`.

A caller may **specify** a shape (`Shape::ligero(m, k0, rate0, grind, target)`,
`M::preferred_rows(k0)` rows) or **search** for
one from its witness (§4.2).

### 4.2 The search

The caller states what it has, not a shape:
`Witness { n_bits, unit_bits, n_slots }`: the bit length on the box
axis, the replication unit in bits (a power of two; a row boundary may
not split one; a Keccak state is `2^{12}` bits), and the field-valued
element count. `Shape::search_for(&Witness, &SearchOpts)` returns
the **bit box**, the **region** in it, the `L`-row block and the
Ligero numbers, the box and region as `Shape::grid`:

```rust
Grid { p_rows: 2^log_rows, committed: p_rows /* the region's */, l_rows, log_wit_cols: log_cols }
```

The box is `2^{log_rows} × 2^{log_cols}` cells, powers of two so a
claim's weight is a tensor; the bit MLE over it has
`7 + log_cols + log_rows` variables, in-cell first. The region is
`[0, p_rows) × [0, 2^{log_cols})`: **full box width** (`n_units` units a
row, a power of two, so the row is `2^{log_cols}` cells) and ragged in
its rows, `p_rows = ⌈units / n_units⌉`, the witness's rows before a
hiding layout's pad rows. Above it sit
`l_rows = ⌈n_slots/2^{log_cols}⌉` `L`-rows for the slots. The box rows past
the region are virtual zeros: `Pcs::build(&shape.pcs_shape())` states the
grid over the box (§4.4).

The sweep is over `(n_units, log_domain)`: the powers of two up to the
unit count, and the domains from the smallest that holds the message to
eight above it (or the one `rate0` or `log_domain` pins). A unit that a
128-bit cell does not divide, or that is more than 128 cells (the
allocator's limit), has no shape; a candidate whose committed columns
`Mode::admits_cols` refuses (a plain `ū` fills whole `UBar` messages,
[`zk-lincheck.md`](zk-lincheck.md) §5 D1) is skipped. Each candidate is resolved (§4.1), capped by
`SearchOpts::max_encode` when set, and scored by the objective
(`VerifierPerms` or `ProofBytes`) at the rows it commits; a strict `<`
keeps the incumbent, so a tie goes to the fewest units a row. Gates are not in the objective.

**The deployed options** are the deployed proof's (`morps_snark::recursion::finder`):
`dense_search_opts()` pins the rate,
`rate0 = DEPLOYED_LOG_INV_RATE = 6`, so the domain is 64 times the
committed columns;
`deployed_shape_with` searches the dense witness at it, and
`ZkPcs::build(&shape.pcs_shape())` builds the instance over the row box. At the deployed workload the
region is 512 columns (34 `P`-rows and 5 `L`-rows), the domain `2^{15}`, the query count 31 and `K = 552`,
under `Hiding` a true rate of `552/32768`; `tests/deployed_rate.rs`
(`morps-snark`) holds the rate across 90–110% of the workload.

### 4.3 The leaf, the code and the domain

**The Merkle leaf is `salt ‖ n_rows symbols of 16 bytes`**
(`Layout::leaf_symbol_bytes`), the salt in the hash's side channel
([`hash-function.md`](hash-function.md) §4.1, rule 4): every symbol, on
a `P`-row or an `L`-row, is a whole `F128`, `lo ‖ hi` little-endian
([`packing-field.md`](packing-field.md) §4.3). Every 16-byte string is a
symbol, so nothing is rejected. `Layout::leaf_symbol_bytes` is the one number the leaf hasher, `Costs`,
`ZkProof::size_bytes` and the recursion's workload all read.

**The code** is the LCH additive NTT, `morps_ntt::AdditiveNttF128`
(re-exported as `code::AdditiveNtt`), for every row. A row's `K`
coefficients are placed at the low end of a `2^{d−s}`-position block,
`s = ⌊log₂(2^d/K)⌋`; the first `s` transform layers replicate the block
into the codeword's `2^s` coset blocks, so the transform starts at layer
`s` (`commit::encode_row`). No backend type appears in the crate's API.

**The evaluation domain** is `AdditiveNtt::standard_coset(d)`, the
coset `x^{64} + span(x^0 … x^{d−1})` ([`packing-field.md`](packing-field.md)
§4.2).

### 4.4 The committed columns and rows

**The columns.** The commitment carries the box's whole row:
`Layout::wit_cols = 2^{log_wit_cols}`, which is what `K`, the rate, the
query count and `ū` follow, and a claim's column point spans exactly that
cube. A searched region fills its box's width. The geometry record keeps
its column-map fields (`log_cols`, `b`, `b'`, `n_units`, the pattern;
[`verifier-artifact-format.md`](verifier-artifact-format.md) §10.2), and
a setup refuses any but the whole row, `b = b' = 0`, `2^log_cols` units,
the pattern `[0]` (`Geometry::grid`, `Rule::Setup`).

**The row map.** A boxed grid (`Grid { p_rows: 2^{log_rows}, committed, .. }`,
`committed < p_rows`) states a box of `2^{log_rows}` `P`-rows of which the
commitment carries its own: `Pcs::build` sets the built grid's
`committed` to the layout's `p_rows`, the rows past them virtual zeros. `commit` refuses a nonzero bit on a virtual row,
a rank-1 weight there is dropped, and a named cell there is refused; the
box and the committed count are the verifier's geometry, which a level's
key fixes. A hiding layout's zero
pad rows are taken from the virtual rows first
(`Grid::committed`), and a box the committed rows fill is no map
([`zk-lincheck.md`](zk-lincheck.md) §1).

---

## 5. The two modes

`Pcs<Plain>` and `Pcs<Hiding>` are one struct at two markers
(`mode.rs`). The marker gates **construction** (which `Layout` a caller
may build and what the schedule computes for it) and survives as a
`PhantomData`, so a caller's signature states which commitment it holds:
a function taking `&Pcs<Plain>` does not accept a hiding instance.
`Mode` has `layout(..)`, `preferred_rows(k0)`, `MIN_NU` (the least row
cube a shape may fold to: `MIN_MASK_NU` under `Hiding`, 0 under `Plain`)
and `admits_cols(n)` (a plain layout's committed width is a multiple of
`ROW_CHUNK`; a hiding one rounds its query padding), and the protocol
calls none of them. Two more hooks state what a level's artifact and
proof file read off the layout without building it, each pinned against
the layout constructors (`the_hooks_are_the_layouts`):

| hook | `Hiding` | `Plain` | read by |
| --- | --- | --- | --- |
| `SALT_BYTES` | 16 | 0 | L10's check of the tape's `QuerySet::salted` against the magic, which a proof file column's salt is read off (`file::FileShape::salt_bytes`, [`proof-format.md`](proof-format.md) §3.4) |
| `extra_rows()` | `1..=MAX`: the random row and any pad rows | `0..=0` | a layout's `n_rows − (p_rows + l_rows)` (`mode`'s tests) |


**`Hiding` is the mask region** ([`zk-lincheck.md`](zk-lincheck.md) §1,
§2): the mask columns `Z₁`/`Z₂`, the 128-cell pad block with `ζ` at its
head (an aligned sub-grid of the mask columns), the uniform random row, an aligned query-padding block
of `n_queries.next_power_of_two()` symbols a row (rounded up so `K` is a
multiple of eight), and a 16-byte salt per Merkle leaf. The protocol
appends its **three** zero-valued mask constraints (R1′, R2, R3) after
the caller's, at batching coefficients `(1, w_{n+1}, w_{n+2})`
(`protocol::batch_coefficients`); `masks_engage_exactly_when_the_layout_hides`
pins both halves.

**`Plain` is the same layout with that region empty**, opened and
verified by the same code and tested beside `Hiding` on a level-shaped
batch (`a_proof_shaped_batch_opens_in_both_modes`): no masks, no pad,
no random row, no query padding, no salts, and `MaskConstraints::len()`
is 0. In the PCS, hiding is extra committed cells multiplied by no
challenge.
`preferred_rows` follows: `Hiding` prefers `2^{k0} − 1` witness rows so
the random row brings the count to `2^{k0}`, `Plain` prefers `2^{k0}`.
**Salts** are their own field, `salt_bytes ∈ {0, SALT_BYTES}`, because a
salt is not a cell; `Layout::validate` requires them under a mask region.
A level opens over the layout its mode names (`mode::PadMode::Pcs`,
[`zk-pads.md`](zk-pads.md) §8): a
padded level (`mode::Pads`) over `Pcs<Hiding>`, a clear one
(`mode::Clear`) over `Pcs<Plain>`. A level's geometry record and its
tape's opening numbers rebuild `Pcs<H>` at the mode its artifact's magic
names (`Pcs::of_artifact`, `Pcs::<H>::build`).

**Construction.** `Pcs::build(&PcsShape)` is the one constructor: the
recipe's grid (any row count ≥ 2, both alphabets, boxed or not), domain,
query count and grinds. A shape's recipe is `Shape::pcs_shape()`, a
level's `PcsShape::of_artifact`, and a built PCS's `pcs.shape()`, which
rebuilds it. Under `Hiding` the committed rows are the witness rows plus the random
row plus the fewest zero pad rows that keep the mask support above the
half-cube ([`zk-lincheck.md`](zk-lincheck.md) §1).

---

## 6. The verifier

**The verifier is generic over `morps_core::sym::Domain`**: `Native` decides each relation as
it is emitted, `Trace` records the same walk as a tape. It is the trait's
`verify` (§1.1), two functions of Ligero's own called in order on one
handle:

- **the row half**, `Pcs::verify_rows` → `protocol::verify_row_half`:
  `λ`, the ring switch and its derivation, `r''`, the `ν` row rounds, `ū`,
  the `ν_c` column rounds and the terminal. It returns `RowHalf { alphas, fold_nonces,
  fold_grinds, u_bar }`, private to Ligero.
- **the query half**, `Pcs::verify_queries` →
  `protocol::verify_query_half`: the nonce, the nonces' high halves, the
  query squeezes, the grinds (the query phase's, then each row round's)
  and the query phase. A level's tape records it as the handle's tables. The stream ends at the nonce,
  and the trailer (`query::Opened`, the columns and paths) is the handle's
  advice.

A commitment of the wrong length is refused.

**The leaf and the formulas.** `morps-pcs` registers one leaf
(`leaf::KINDS`), under the `pcs.` prefix, which is PCS identifier 0's
([`verifier-artifact-format.md`](verifier-artifact-format.md) §7), for what
closes over per-proof context, and evaluates three formulas, which the
tape records as its nodes (§4.1 there):

| | computes | context |
|---|---|---|
| `pcs.row_mle`, a leaf | `ũ(ξ)`, the row `ū` on the column cube at `ξ` | the proof's `ū` |
| `leaf::OrbitCheck`, a formula | `Σ_{i≥1} t_i^{2^{-i}}`, 127 inputs → 1 | none (the map is the field's) |
| `sym::EqTable`, a formula | the eq table at `r''` | none |
| `leaf::PHat`, a formula | `P̃(y, α, ξ)`, the batch's row cells contracted | the batch's row-cell coefficients, its inputs |

and the opening also calls `core.linear_map` (once per rank-1 constraint,
on `pcs.untwisted_duals`; [`zk-lincheck.md`](zk-lincheck.md) §7.4). An
opening's census is, in order: `pcs.row_mle`, then `core.linear_map` per
rank-1 constraint, pinned on the row half by
`trace_determinism.rs`'s `opening_tape_is_per_shape` and
`wire_stability.rs`'s `plain_and_hiding_share_one_verifier`. The query
half calls no leaf: it is one query set, its target
`pcs.encode` (`morps_core::code::OpeningCode`) by its CART hash. The criterion, stated once: **a
leaf is for what closes over context the tape does not carry**;
everything the verifier evaluates from its own values is nodes. The orbit
derivation is F₂-linear in the bits of its inputs, not `L`-linear, a
chain of squares of clear reads, so no message's hidden degree rises
(`tests/degree_audit.rs` bounds it at 2); `pcs.row_mle` closes over
per-proof data a parent holds as a claim ([`recursion.md`](recursion.md)
§2.5, §3.5). `core.linear_map` is the one deliberate exception, a fixed
matrix taken on size grounds.
Everything else, `μ̃(ξ)` included, is `Ring` arithmetic in the verifier's
domain. The leaf contracts are
[`verifier-artifact-format.md`](verifier-artifact-format.md) §7.
`ligero::protocol::row_mle` and `Pcs::p_hat` build the
row half's leaves for an interpreter of a level's tape.

A level opens through the trait (§1.1): its entry points take
`P: Pcs<Mode = M::Pcs>` for the pure-pad mode `M`, so a mismatched pair
is refused at compile time.

**The proof file.** An opening's messages are the stream of the proof
file and its columns and sibling paths the trailer
(`morps_artifact::file`, `MORPSP01`, [`proof-format.md`](proof-format.md));
the verifier reads the stream through its handle's `ProofReader`.
`ZkProof` is decoded from the prover's log (`encode(decode(bytes)) ==
bytes`).
`morps_artifact::artifact::u_bar_of` reads `ū` off a stream.

---

## 7. The prover

**The orbit pass and the rounds.** How the prover forms `t` and the
residual weights, and runs the row and column rounds, is
[`sumcheck-kernels.md`](sumcheck-kernels.md) §8.

**What the commit holds.** `ligero::commit::commit_from` reads each cell
once from the caller's words (`Grid::committed_cell`, one word a cell) into `Committed::cells`,
`n_rows × K` message cells of 16 bytes. There is no witness copy and **no
codeword is held**:

- the codeword is cut into **chunks** (`Chunks`): the message's
  `2^{d−s}`-position block is replicated into `2^s` coset blocks, and
  from layer `s` on a block depends on itself alone, so a chunk is one
  coset block, or the fewest blocks that reach `2^{12}` positions
  (`CHUNK_LOG_FLOOR`, below which a tile's transform runs serial);
- per chunk, one `LeafHasher` per position is opened (salted), the rows
  are encoded on the chunk in **tiles** of at most `TILE_ROWS = 16`
  lanes (the lanes of one interleaved transform; 64 off a carry-less
  multiply, `morps_field::cmul::SOFTWARE`, so a twiddle's run is long
  enough for its product tables), grouped into groups of
  `GROUP_ROWS = 64` rows transformed concurrently, rows past the last
  full group that make less than one whole tile joining it, so a group
  holds at most 79 (127 off a carry-less multiply; `morps_ntt`'s block
  entry,
  `forward_transform_interleaved_block_from_layer`), each group absorbed
  in row order, and the chunk's leaves finished into one chunk-sized
  buffer and folded into the roots of their aligned `2^b`-leaf
  subtrees, `b` three levels (`UNHELD_LEVELS`) or fewer where the cap
  sits lower, written straight into the held tree's bottom level
  (`morps_hash::merkle::tree_with_leaves`);
- the salts are read from the `pcs.salt` stream a chunk at a time, in
  position order, into one chunk-sized buffer;
- the held tree is folded once, after the last chunk, and the cap read
  off it.

So the commit's transient, the open hashers, one tile group and the
chunk's leaves and salts, is at most
`(H + 48 + 16·79)·max(2^{d−s}, 2^{12})` bytes, `H` a `LeafHasher`'s size,
and `(H + 48 + 16·R)` a chunk position when the `R` committed rows fit one
group. What the commitment keeps is the cells, the tile list, the
`pcs.salt` stream unread (`Committed::salt`, one sponge state), the tree
from depth `b` above the leaves up (`Committed::tree`, `2^{d+1−b}`
digests) and the cap: no salt and no leaf.

**What the opening holds.** The row sumcheck's two column-major tables,
the residual weights and the cells of the weighted columns, are laid out
over the **committed** rows, not the `2^ν` cube: a ghost row is read as
zero, never stored ([`sumcheck-kernels.md`](sumcheck-kernels.md) §8.1).
After the last row fold they hold `μ` and the gathered columns' `ū`, and
they are dropped before the column rounds, which hold only the two
column-cube vectors. The queried columns are **re-encoded** from the cells
(`Committed::columns`): the tiles on each chunk holding a queried
position, computing those positions only
(`forward_transform_interleaved_block_at_from_layer`). The positions
re-encoded are every one of the aligned `2^b`-position blocks the queries
fall in (`Committed::open_columns`): their leaves are hashed again, salt
and column, each block's subtree is rebuilt, and a query's path is its
subtree's `b` siblings followed by the held tree's up to the cap. The
salts are the `pcs.salt` stream read again from its start
(`Committed::salts_at`): the values the commit drew, re-derived, so the
opening draws no randomness (`AGENTS.md` §4). With `salt_bytes = 0`
nothing is drawn at either end and the salts are zero. The probe marks
(`pcs.commit.*`, `pcs.open.*`, `morps_core::probe`) are where
`morps-pcs/examples/pcs_mem.rs` and `morps-snark/examples/mem_phases.rs`
measure phase by phase.

---

## 8. Pins

The interface's pins are `morps-pcs`'s own tests and doctests, by file
(the test names are in the files):

- `src/lib.rs`: the runnable crate-doc examples (a `PlainPcs` and a
  `ZkPcs` round trip on one stream) and the compiled construction
  example.
- `src/zk.rs`: the claim, isolation by alphabet, field cells, the shape search's
  box and region, and the hiding round trips. Tests build a PCS through
  `testing::pcs` (feature `testing`): the recipe of a grid as given, at a
  domain and query count, with no grind.
- `src/shape.rs`: the schedule and the shape search; the deployed
  shapes' schedules are `morps-snark`'s `tests/deployed_rate.rs` and
  (slow) `tests/fixed_point.rs`.
- the trace dual: `morps_cart::builtin::{trace, dual_basis}`
  ([`packing-field.md`](packing-field.md) §5).
- `src/ligero/protocol/tests.rs` and `src/ligero/mu.rs`: the terminal
  and the masks ([`zk-lincheck.md`](zk-lincheck.md) §7.5).
- `src/ligero/commit/tests.rs`: the mask constraints, the mask and
  padding regions, and the commitment's column hashing.
- `src/ligero.rs`: the pad constraint, the `u`-sum identities and the
  orbit check, with `orbit_check_kat` the anchor for the orbit
  derivation.
- `src/cart.rs`: the `pcs.untwisted_duals` content hash and
  the maps against the matrices they name.
- `tests/wire_stability.rs`: the opening's and the level fold's wire
  formats, and one verifier for both modes.
- `tests/trace_determinism.rs`, `tests/degree_audit.rs`: the census and
  the degree property.
- `tests/mode_stays_at_the_boundary.rs`: no mode marker below the entry
  points.
- `tests/residual_port.rs`: the ported residuals against the direct
  route.
- The seam onto the transform: `src/lookup_encode/mod.rs`'s
  `encoding_matches_the_committed_codeword`, and the transform against
  the entry formula in `morps_ntt::basis`'s tests.

---

## 9. Soundness

**What is proved.** An opening's soundness is round by round: every
challenge after the commitment is priced on its own, and one grind does
not cover a later challenge. The bounds below are those of
[DKT26] (Dao, Kominers, Thaler, *Reed–Solomon codes beyond Johnson*,
eprint 2026/2056) and [Jo26a] (Jo, *Interleaving stability for mutual
correlated agreement*, eprint 2026/891).
`shape.rs` implements each formula (`Proximity`) and prices each class of
challenge (`challenge_classes_at`, which `Shape::challenge_classes` calls at
its own numbers). A PCS handed to a consumer, not searched by it, is
priced the same way (`Pcs::security`: one evaluation at its layout, domain,
query count and grinds, giving `security::Security`, every class's bits and
the weakest class). It is a report: the decider admits and decides an
artifact whatever it reports (`decider::Admitted::security`), and its
callers show it beside the verdict ("accepts; 120.24 bits, weakest class
fold round"). `Pcs::reaches` is the report compared with a target; the
setups require the deployed one of `S`'s record (`docs/setup-phase.md`
§3.1). An artifact declares no target of its own.

**Notation.** `n = 2^{log_domain}` the codeword length, `K =
layout.msg_len()` the message length (the true one: under `Hiding` the
mask columns are in it), the code `RS[n, K]` on the additive coset,
challenges in `L = F_{2^128}`, and

$$ \rho_- = \frac{K-1}{n}, \qquad \eta = \frac{\sqrt{\rho_-}}{6} \ \text{(default; `SearchOpts::eta`)}, \qquad A = \lceil (\sqrt{\rho_-} + \eta)\, n \rceil, $$

$$ m = \max\Big(\Big\lceil \frac{\sqrt{\rho_-}}{2\eta} \Big\rceil,\ 3\Big), \qquad t = m + \tfrac12 . $$

At the default slack `m = 3` and `t = 3.5`.

**The row fold** is a line through two words of the interleaved code at
every round: round `i` binds the top row bit by `α_i`, `W' = W_0 + α_i
(W_0 + W_1)`. [DKT26] Thm 5.12 (line mutual correlated agreement up to
the Johnson radius, in every characteristic, over any evaluation set;
its bounds are reported Lean-checked) gives an exceptional set of size

$$ |\mathcal{E}| < \frac{8}{3} \cdot \frac{n\, t^3}{\rho_-}, $$

outside which every codeword agreeing with the fold on at least `A`
columns is the fold of two codewords agreeing with the two words on the
same columns. [Jo26a] Thm 4.4 ([DKT26] Lemma 7.6) keeps the same count
for the interleaved code at any number of rows, so no factor in the row
count enters. Read round by round, as in the proof of [DKT26] Cor 7.8, a
round leaves a doomed sumcheck state with probability at most

$$ \frac{|\mathcal{E}| + 2 B_{\mathrm{jet}}}{|L|}, \qquad B_{\mathrm{jet}} = \lceil t/\sqrt{\rho_-} \rceil - 1, $$

the `2B_jet` term being the degree-2 round polynomial meeting one of the
`B_jet` list elements' honest ones (`B_jet` is [DKT26]'s list bound at
`A`, its Lemma 7.4 and Cor 7.5; see below for what is proved). That
count now enters only the samples' price: the opening is BEEP's
(Bloemen–Garreta, eprint 2026/2930, [`beep-opening.md`](beep-opening.md)),
two out-of-domain samples a round, so Theorem 4.3 prices a row round's
challenge at its second error, `(δn + 1 + 2L)/|L|` with `δn = n − A`,
and the samples at its first, `κ₁ = (|E|·L)³·ε_ev²/(δn + 1)²` with
`ε_ev = (2^{N_1} − 1)/|L|`, `N_1 = ν − 1 + ν_c`, together with the
list's uniqueness `L²/2·ε_ev²` (§4.1 there). A row round is therefore worth
`fold_round_bits = 128 − log₂(δn + 1 + 2L)` bits
(`Proximity::fold_round_bits`), the same at every round, and grinding
`g_fold` bits on it adds `g_fold`; a sample is worth
`−log₂(κ₁ + ε_uniq)` (`Proximity::sample_bits`), and a shape whose
samples miss the target is refused, as any short class is (two samples
are not enough there). The schedule grinds every round

$$ g_{\mathrm{fold}} = \max\big(0,\ \lceil \mathrm{target} - \mathrm{fold\_round\_bits} \rceil\big). $$

The closed form of `|E|` is used; the theorem's exact count (its eq.
(88)) is about one bit smaller. **Not proved**: BEEP's composition with
the level's IOP between round 1's sample and `α_1`, and with each `γ_j`
after round `j + 1`'s answers (Lemma R, [`beep-opening.md`](beep-opening.md)
§10).

**Which list bound is proved, and which prices.** `B_jet` is the
paper's claim, taken as [DKT26] states it, and is not machine-checked.
What is machine-checked, in a Lean development that is not part of this
repository, is the pairwise (Cauchy–Schwarz) agreement bound,

$$ L \;\le\; \Big\lfloor \frac{n\,(n - K + 1)}{A^2 - n\,(K - 1)} \Big\rfloor $$

161 at the deployed proof's shape and 167 at `S₂`; it prices the
deployed row round — the [DKT26] round the code priced before BEEP — at
`|E| + 2·161 ≤ 2^28`, so a round costs at most `2^{−100}`. The code prices the BEEP round with
`L = min(B_jet, Johnson)` (`Proximity::list_size`); under the proved
bound the samples' class falls from 159.4 to 150.6 bits at `S`
([`beep-opening.md`](beep-opening.md) §6.2) and a fold round moves by
under 0.01 bit. No machine-checked statement covers BEEP.

**The queries.** Once the fold after round `ν` is doomed, each query
accepts with probability below `A/n`: a query is worth `−log₂(A/n)` bits
(`Proximity::per_query_bits`), and `t` queries over a `g`-bit query
grind are worth `t·(−log₂(A/n)) + g`. The requested grind picks `t`
(§4.1); the schedule then grinds

$$ g = \max\big(0,\ \lceil \mathrm{target} - t\cdot(-\log_2(A/n)) \rceil\big), $$

so the query class reaches the target by less than one bit.

**The column rounds** are degree-2 sumcheck rounds on public data: `ū`
is absorbed before the first of them (§3.3), so the sum they prove,
`Σ_j μ(j)·ū_{phys(j)}`, and the terminal's `ũ(ξ)` are functions of
sent values, and no list of committed witnesses enters their doom. A
column round is worth `128 − log₂ 2 = 127` bits; none grinds. Whether
the sent `ū` is the fold of the committed rows is the queries' check,
priced above.

**The batches** `γ_j` are drawn after round `j + 1`'s answers fixed the
folded word's list to one element, so each is worth `128` bits
([`beep-opening.md`](beep-opening.md) §4.2).

**The classes**, as `Shape::challenge_classes` reports them (exceptional
bits `e`, grind `g`, worth `128 − e + g`), in transcript order:

| class | count | `e` | `g` |
| --- | --- | --- | --- |
| sample | `ν` | `128 + log₂(κ₁ + ε_uniq)` | 0 |
| fold round | `ν` | `log₂(δn + 1 + 2L)` | `g_fold` |
| batch | `ν` | 0 | 0 |
| column round | `ν_c` | `1` (degree 2) | 0 |
| queries | `t`, one class | `128 − t·(−log₂(A/n))` | `query_grind` |

A resolved shape has every class at or above its `target`, the queries
by less than one bit. `every_challenge_class_reaches_the_target` holds
that at rates 1/16 to 1/64 and targets 100 to 120, each class
recomputed from the closed forms.

**The deployed numbers** (120 bits, `security::Target::Bits120`; rate 1/64,
width 128, a 16-bit query grind budget, `η = √ρ₋/6`), at the true rate:

| shape | `n` | `K` | samples | fold round | `g_fold` | query | queries | query grind | queries worth |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| the deployed proof | `2^15` | 584 | 161.44 bits | 113.24 bits | 7 | 2.674 bits | 39 | 16 | 120.29 bits |
| `S₂` | `2^16` | 1096 | 155.9 bits | 112.23 bits | 8 | 2.729 bits | 39 | 14 | 120.43 bits |

`S` is at the deployed proof's domain and takes the same 39 queries and
grinds; the fold round, ground, is every shape's weakest class (120.24
and 120.23 bits). `K` grew by 32 from the [DKT26] opening's: the query
padding covers the 12 row values beside the queries, `t + 12 ≤ q`, so its
core doubled to 64 ([`beep-opening.md`](beep-opening.md) §3.4). (The
analysis record's §1.1 table prices at the nominal rate, `K − 1 = n/64`,
a query 2.778 bits; the mask columns and the padding put the true rate a
little above it.)

**What is not priced here.** The opening's other challenges — `λ`, `r''`
— and the IOP's challenges after the commitment (the GKR and zerocheck
rounds, the accumulation and restated batches) lose `log₂ L_list` bits
each to the list the commitment fixes unless round 1's samples are
counted: they make that list unique ([`beep-opening.md`](beep-opening.md)
§4.1) through Lemma R (§4.4 there, argued on paper, its extractor not
redone) — `L_list = min(B_jet, ⌊n(A − K +
1)/(A² − n(K − 1))⌋)` (`Proximity::list_size`, 21 at the deployed
proof's shape, 22 at `S₂`'s). The column rounds do not: they follow `ū`.
None of them grinds. By Lemma R the weakest is the query-axis rounds,
124.5 bits at `S` and 124.3 at `S₂`; with the loss they would be 120.15
and 119.84, and the fixed-bytes point, taken as one challenge, 119.3 and
119.2 ([`soundness-plan.md`](soundness-plan.md) step 4). Under the proved
list bound (161) the loss is 7.33 bits a challenge.

---

## 10. Open

- **Other targets and rates.** The deployed target is 120 bits; other
  targets and rates other than 1/64 are the same formulas with other
  query counts and grinds; 124 needs the list-loss fix
  ([`soundness-plan.md`](soundness-plan.md) §3).

- **The query half's tables have no parent reading yet.** A level's
  tape records them, and a recursive verifier still checks the query half
  through its hand-written query consumer and steering
  ([`recursion.md`](recursion.md) §11).
