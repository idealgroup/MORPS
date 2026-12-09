# Accumulation soundness

**Status:** normative spec: the knowledge-soundness theorem of a tree of
proofs — if the decider accepts the top proof, every proof below it that
its parent flagged valid held and every deferred claim is true, except
with probability the sum of the proofs' errors — with its proof, its per-challenge error budget, the
zero-knowledge ledger, and the code facts the proof leans on. Last checked against code 2026-11-07. Where
this doc and the code disagree the code wins and §6 records the gap.

**Where this sits.** The objects are specified elsewhere and only named
here: the fold engine, the lincheck, the order rules F1–F6 and the host
rule are [`matrix-folding.md`](matrix-folding.md); the SC consumer, owed
claims, joins, the accumulator, the key and state, the base case, the
fixed point and arity are [`recursion.md`](recursion.md); zero
knowledge by pads and the compiled verifier system are
[`zk-pads.md`](zk-pads.md) and the zero-knowledge opening
[`zk-lincheck.md`](zk-lincheck.md); the chain is
[`keccak-gkr.tex`](keccak-gkr.tex); the transcript rules are
[`transcript.md`](transcript.md); the statement one level proves, sumcheck
by sumcheck, is [`global-circuit.md`](global-circuit.md). The opening's
own proximity-gap bounds are [`pcs-interface.md`](pcs-interface.md) §9;
this doc takes the opening as an axiom (§2.1, A2) and uses those bounds
only for numbers.

**The padded level.** The level is the pure-pad mode of
[`zk-pads.md`](zk-pads.md) (`MORPSA20`): every sub-protocol runs in its
textbook form, every element the IOP sends past the cap goes on the wire
as `x = v + m` with `v` its textbook value and `m` its own uniform pad at
coefficient one, nothing is squeezed between the commitment and the first
message, no product is committed, and the verifier is the compiled system
`[U;A;B]` (`level.system`) into which the compile turns every check of
the IOP. Its soundness is this doc's argument applied to the textbook IOP
at `v := x + m`, plus the system's own challenges
([`zk-pads.md`](zk-pads.md) §13.3, Theorem S); its zero knowledge is
[`zk-pads.md`](zk-pads.md) §13.2.

**How to read it.** §1 defines the objects, §2 states the theorem and its
error, §3 proves it, §4 is the zero-knowledge ledger, §5 lists every
assumption and code fact the proof depends on, §6 the gaps between the
code and what the proof needs, §7 what is still unproven.

---

## 1. Definitions

### 1.1 Notation

| symbol | meaning |
| --- | --- |
| `F` | `F_{2^128}` in GHASH form (`morps_field::gf2_128`); every challenge is in `F`, which has `2^128` elements |
| `S`, `K` | the fixed-point level artifact and its key `K = hash(S)` ([`recursion.md`](recursion.md) §9, §7.1) |
| `σ`, `v_c`, `σ_c` | a proof's public state, two elements (`channel::NULL_STATE` is zero); child `c`'s committed validity flag and its state ([`recursion.md`](recursion.md) §7, §8). In §3.2–§3.6, `σ` is a running sumcheck claim instead |
| `π` | a level proof: the bytes of a `MORPSP01` file under `S` |
| `w` | the vector a level commits: `Aux ‖ D`, the committed block `B`, the IOP pads `m`, the system pads `h`, `h′`, `h_y` and the free cells `d_A`, `d_B`; no product cell ([`zk-pads.md`](zk-pads.md) §2.1, [`global-circuit.md`](global-circuit.md) §5 step 2) |
| `X`, `Y` | the virtual permutation-input and output tables, `X = G·D + v ⊙ c`, `Y = Keccak-f_s(X)` instance by instance, each child's constants scaled by its flag (§1.6) |
| `L` | the list size of the opening at its proximity radius (23 at rate 1/64, the record's §4.3); `L = 1` under the ideal-PCS axiom |
| `Q` | the number of sponge queries an adversary makes |

A sumcheck round's *degree* is the degree of the polynomial whose
evaluation at the challenge is compared: the stripped polynomial `q` for
an eq-stripped round, the full round polynomial for a sum-recovery round
([`keccak-gkr.tex`](keccak-gkr.tex) §6).

### 1.2 Objects and deferred claims

An **object** `o` is what a deferred call reads, named by its
`DeferredCall`: the leaf id, the param, and the CART content hash
(`morps_core::claim::DeferredCall`, [`recursion.md`](recursion.md) §4.1).
Its **evaluation** `ev(o, p)` is what the decider computes from the CART
file the digest names with the shape the id selects (`EvalShape::Mle`:
the matrix's multilinear extension at the placement the param declares;
`EvalShape::Contract`: the fixed-bytes contraction). Two calls with equal
triples have the same `ev`.

A **deferred claim** is a triple `(o, p, v)`; it is **true** when
`ev(o, p) = v`.

### 1.3 A level's verifier relative to a leaf oracle

`V_S` is the level's verifier: the tape of `S` replayed over the proof's
stream, then the opening's row half and query half
(`morps_decider::Decider::run_proof`). It makes **deferred calls**: every
leaf call whose leaf has role `Role::Deferred` (`morps_core::leaf`). A
**leaf oracle** `Λ` answers each deferred call `(o, p)` with a value. We
write

$$ V_S^{\Lambda}(K, \sigma, \pi) \in \{0, 1\} $$

for the verifier with its deferred calls answered by `Λ`, and
`Calls(π)` for the calls it makes, each at a point made of `π`'s own
challenges. The **honest oracle** `Λ*` answers `ev(o, p)`. A run's
**deferred claims** are `{(o, p, Λ(o, p)) : (o, p) ∈ Calls(π)}`; they are
all true exactly when `Λ` agrees with `Λ*` on `Calls(π)`.

### 1.4 The accumulator

Semantically, a level's accumulator is its set of deferred claims. The
code carries it in a compressed form, `Accumulator { claims, owed }`
(`morps_sumcheck::accumulate`): one claim per declared matrix (five at `S` and `S₂`:
the unpack matrix, `keccak.m`, `V`, the child's `level.system`, `R`) and the outgoing
owed claims (the two fixed-bytes contractions), the `(5, 2)` of
[`recursion.md`](recursion.md) §6, built by
`morps_snark::ProofRun::accumulator_at` from the tape's declared
outputs. Every call in `Calls(π)` is either one of those claims or a
deferred call at the same level's points; the proof below works with the
semantic set and does not need the compression, because:

- a **parent** owes *every* deferred call of its child: each call's
  outputs are `Z` cells of the child's system (`Role::Deferred → Block::Z`,
  `wiring/padded/pass.rs`), and the SC consumer leaves one owed claim
  per `Z` cell ([`recursion.md`](recursion.md) §4.2);
- the **decider** answers *every* deferred call of the top proof from
  files (`Answer::File` for every call that names a matrix,
  `Decider::run_in`), so the top's deferred claims are true
  by construction. It also refuses, at admission, an artifact one of
  whose outputs (the outgoing accumulator's points and values) reads
  anything but constants, inputs, challenges and those calls' outputs
  (`morps_decider::Error::Undecided`): the outgoing claims are then the
  files' values at the run's challenges, and `Decider::decide`'s `Ok`
  leaves nothing to check.

`Decider::decide_claims` and `decide_owed` decide the compressed form
against the files: test oracles (the `testing` feature) for an
accumulator a prover or the native verifier built.

### 1.5 The decider's predicate

$$ \mathsf{Dec}(\pi, \mathsf{Expected}) = 1 \iff \texttt{Decider::decide}(\pi, \mathsf{Expected}) = \texttt{Ok} , $$

with `Expected = { label, state }` and `state ∈ {Is(σ), Any}`.
`Dec` checks, in order: at admission, that every output is one the run
computes (`Error::Undecided`, §1.4); the header's label and that
`state.admits` the header's public item (`Decider::decide`); that the key
is `hash(S)`
(`Decider::run_in`); the tape over the stream with every deferred call answered
from files; the opening's row-half relations by their constants
(`Decider::run_in`); the query half. So `Dec(π, Expected) = 1` is
`V_S^{Λ*}(K, σ, π) = 1` with `σ` admitted by `Expected`.

### 1.6 The level relation: what "a level held" means

Fix `(K, σ)`. A committed vector `w` determines `X`, `Y`, the tiles, the
**child proofs** `π′_c` read off them, each by its transcript
(`SC.Messages`, `SC.Challenges`), cap (`PCS.Caps`), opened columns
(`PCS.Cols`) and paths (`Path.*`) ([`recursion.md`](recursion.md) §1), and
each child's flag `v_c` and state `σ_c`, cells of the block `B`. Let
`Z ⊂ B` be a child's deferred outputs and `Λ_Z` the oracle answering its
calls with them.

**Definition (level relation).** `R_S(K, σ; w)` holds when

1. **(R-table)** the committed dense string unpacks to a table `X` whose
   every class, run and fixed byte is the layout's
   ([`hash-layout.md`](hash-layout.md)), and `Y = Keccak-f_s(X)`: on
   child `c`'s instances every constant of the permutation (the round
   constants, the lane-16 bytes, the fixed vectors) is scaled by `v_c`,
   on every other instance by one (`morps_iop::keccak::live::Live`,
   [`recursion.md`](recursion.md) §8). At `v_c = 1` child `c`'s
   instances are Keccak-f; at `v_c = 0` they are Keccak-f without its
   constants, which maps zero to zero;
2. **(R-child)** for each child `c`, every check of
   `V_S^{Λ_Z}(K, σ_c, π′_c)` holds — the gates, the relations the child's
   opening batches, the opening's row half, its query half, and that every
   value the child's verifier read is its transcript's — except the
   child's **decided rows** (its opening's row-half terminal), each
   `form·v_c = 0`, and its key's two ties, each
   `(Msg[slot_i] + K_i)·v_c = 0`; and `(1 + v_c)·σ_{c,i} = 0` for `i < 2`
   and `(1 + v_c)·v_c = 0` ([`recursion.md`](recursion.md) §8);
3. **(R-owed)** every owed claim `(o, p, Z_k)` — a child's call, at its
   point cells, with its `Z` cell — is true;
4. **(R-app)** with an application, its rows hold at `σ` and at the tiles
   ([`business-logic.md`](business-logic.md) §3–§5).

A **level held** at `(K, σ)` when the extracted `w` satisfies
`R_S(K, σ; w)`. R-child and R-owed range over all `K_a` children of a
level of arity `K_a`.

R-child is stated as the IOP checks it: as a system of polynomial
identities over the committed cells and the virtual tables (the child's
verifier as a constraint system, [`recursion.md`](recursion.md) §2). That
this system holds exactly when the native child verifier accepts is a
property of the arithmetization (§5, O1).

### 1.7 Trees

A **tree of proofs** at key `K` is a finite rooted tree `T`. A node `n`
carries a state `σ_n` and a committed vector `w_n` with
`R_S(K, σ_n; w_n)`. Each child `c` of `n` is either a node of `T`, when
`v_c ≠ 0` at `w_n`, with state `σ_c` and with `π′_c` a proof whose committed
vector is `w_c`; or, when `v_c = 0`, a leaf with `σ_c = 0` that carries no
witness. Nothing relates two children's subtrees, so `T` is not balanced
and no public value names its size ([`recursion.md`](recursion.md) §10.5).

---

## 2. The theorem

### 2.1 Assumptions

- **A1 (random oracle).** The Keccak duplex of
  [`hash-function.md`](hash-function.md) is a random oracle for the top
  level's Fiat–Shamir transform; its 512-bit capacity makes the sponge's
  own distinguishing and collision terms `ε_sponge(Q) ≤ Q²/2^{256}`.
- **A2 (ideal opening).** The opening is a
  linear-query commitment with straight-line extraction: from any
  accepting opening of a batch of constraints, an extractor outputs the
  committed vector `w`, and every constraint of the batch holds on `w`,
  except with probability `ε_PCS` (the opening's own samples, fold
  rounds, batches, column rounds, ring switch, batch and queries;
  [`zk-lincheck.md`](zk-lincheck.md), the record's §3–§4). At the
  proximity radius the commitment fixes a list of up to `L` candidates;
  this argument takes `L = 1`, and §2.4 states what `L > 1` costs.
- **A3 (in-circuit Fiat–Shamir).** A child proof found inside an
  accepting parent is treated as the output of an efficient Fiat–Shamir
  prover: its challenges, which are Keccak outputs the parent proves as
  instances of its table, behave as random-oracle answers to it. This is
  the standard heuristic of every recursive SNARK over a hash-based
  argument; it is not provable in the ROM (the parent evaluates the
  oracle's code).
- **A4 (fixed point).** `S` is a fixed point: the child verifier its SC
  consumer arithmetizes (its `V`, `level.system`, `R`) is the verifier of `S`'s own
  tape, and its owed objects are its own ([`recursion.md`](recursion.md)
  §9). `finder::keygen` finds it (an artifact equal to its
  predecessor byte for byte), and every `setup::ProverSetup::new`
  re-checks it (the level over `S`'s children records `S` byte for byte);
  the decider does not check it (§5, O20).
- **A6 (files).** The decider's store hashes every matrix of every CART
  file when it indexes it, and a table entry resolves only to a matrix
  that hashed to it (`MatrixStore::add`; the store cannot change a file
  afterwards), so `ev` is the function the artifact's hashes commit to.
- **A7 (compile faithfulness, [`zk-pads.md`](zk-pads.md) §13.3
  Assumption C).** The compiled tape is `compile(source)`, and for every
  `(x, m, z)` and public atoms the system's gate sum is the batch of the
  source tape's checks at the true values,
  `Σ_j (Up)_j (Au)_j (Bu)_j = Σ_i λ_i R_i(x + m, z)` (§5, O9).

### 2.2 Statement

**Theorem 1 (knowledge soundness of a tree).** Assume A1–A4, A6 and A7. Let
`P*` be an adversary making at most `Q` sponge queries that outputs a proof
file `π`. There is a straight-line extractor `E`, given `P*`'s queries and
the opening extractor of A2, that outputs a tree `T` such that

$$ \Pr\Big[\, \mathsf{Dec}(\pi, \{\ell, \texttt{Is}(\sigma)\}) = 1 \ \wedge\ \neg\big( T \text{ is a tree at } K \text{ rooted at } \pi \text{ with state } \sigma \ \wedge\ \text{every deferred claim of every node is true} \big) \Big] \;\le\; \sum_{n \in T} \varepsilon^{\mathrm{FS}}_{n}(Q) , $$

with `ε^FS_n` the Fiat–Shamir error of one level (§2.4). `T` is the
extractor's output, so the sum is read for a bound on its nodes: at most
`N` nodes cost at most `N` times the largest `ε^FS_n(Q)`. Which history
size the parameters should assume is open. Under `State::Any` the same
holds with `σ` the state the header names.

The theorem is a statement about `S` at `K`: a proof under another key is
refused before anything runs (`Decider::run_in`), and a proof of another
state than the caller's is refused by the state check
([`recursion.md`](recursion.md) §7.3). Nothing public says how long the
history below a proof is; only its state carries meaning.

### 2.3 The error of one level, challenge by challenge

One level's interactive error is a sum over its challenges, each term a
numerator `c` over `|F|`:

$$ \varepsilon_{\mathrm{level}} \;=\; \sum_{\text{challenges } t} \frac{c_t \cdot L}{|F|} \;+\; \varepsilon_{\mathrm{PCS}} , $$

the factor `L` on every post-commitment challenge whose doom is about the
committed witness (all of them, §2.4). The families, in transcript order
([`global-circuit.md`](global-circuit.md) §5):

| challenge | count | numerator `c` | why | §3 |
| --- | --- | --- | --- | --- |
| the system (after the IOP): `λ` (`ℓ` coordinates), phase one, `(g₀, g₁)`, phase two | 1, `n_g`, 1, `n_y` | `ℓ` (the index bits of the system's checks); 3 (`GateRound`); 2; 2 (`RoundPair`) | the eq-tensor batch of the checks, the degree-3 gate sumcheck, the selector point, the degree-2 sumcheck ([`zk-pads.md`](zk-pads.md) §5, §13.3 steps 3–5) | — |
| query consumer, steering (S6–S10), column folds | `n_r + log q + 1 + n_l + n_q + …` (+ `lg K_a` each) | 2 per round of S6, S10 and the column folds, the last included; `d + 1` per S7 round (`d = QueryDims::axis_degree`, the stripped degree); `ℓ` per batch | degree-2 `RoundPair`-family rounds, the query axis's eq-stripped rounds of degree `d + 1`, eq-tensor batches | 3.6 |
| SC consumer (S14): `τ` | `ν_view` | 1 each | a nonzero multilinear at `τ` | 3.6 |
| S14: `τ_tie`, `η` | 1 each | `lg_tie`, 1 (2 when an application's transition weight rides at `η²`) | the ties' batch, the short sumcheck's `η` | 3.6 |
| S14 rounds: shared, child, view, short | `ν_view + lg K_a + 2 + 7 + lg_R` | 3, 3, 2, 2; every Hadamard round a degree-3 `GateRound`, the last included (the vector riders at degree 2, the other riders and the `ũ` stream at degree 1) | parallel streams, Lemma U | 3.4 |
| selectors and split (S15–S17), the fixed-bytes point | `2ν + 12` rounds + the batches + 1 | 2 per round; `ℓ` per batch; `span` (20 at `S`, 21 at `S₂`) for the fixed-bytes point | [`hash-function.md`](hash-function.md) §5.1 | 3.6 |
| chain (S2–S4) | `24(ν + 9) + (ν + 12)` rounds, 24 outgoing `x` points, 1 restated batch | 2 for the `24ν` eq-stripped instance rounds (`EqTail`), 3 for the `24·9` dense rounds (`DenseTail`: six `z`-rounds and three `y`-rounds a layer) (S2, S3), 2 (S4); 3 per outgoing `x` point; `ℓ` | [`keccak-gkr.tex`](keccak-gkr.tex) §8 | 3.6 |
| chain accumulation (S5) | 1 batch `μ` + 24 rounds | 5; 2 | 24 clear claims, `ℓ = 5`; committed streams at degree 1 | 3.2 |
| statement folds (S18) | one batch per fold with a clear batch + the schedule's rounds | `ℓ`; 2 (1 without a clear batch) | Lemma F, Lemma U | 3.2, 3.4 |
| level lincheck (S12) | 1 batch + `ν_witness` rounds | `ℓ`; 2 | F6; riders at degree 1 | 3.4 |
| opening (S13) | `λ`, ring switch, `r″`, `ν_r + ν_c` rounds, queries | inside `ε_PCS` | A2 | — |

`ℓ` in a batch row is the batch's index bits, each its own squeezed
coordinate but in the opening's ([`hash-function.md`](hash-function.md)
§5.1); a batch
of one member squeezes nothing. Counted squeeze by squeeze instead, as
§2.4 allows, a batch's numerator is at most 2 a squeeze. Every round's
numerator is its textbook degree: no round is raised, and the pads add
no term (§2.4).

### 2.4 The Fiat–Shamir form

Every bound above is a **per-challenge** bound in the round-by-round
sense: there is a doom predicate on partial transcripts (§3.1) such that
the transcript starts doomed when the statement is false, a doomed
transcript is rejected at the end, and each challenge `t` leaves a doomed
state with probability at most `c_t·L/|F|`. Round-by-round soundness
gives state-restoration soundness, so for an adversary making `Q`
queries

$$ \varepsilon^{\mathrm{FS}}_{\mathrm{level}}(Q) \;\le\; Q \cdot \max_{t} \frac{c_t \cdot L}{|F|} \;+\; \varepsilon^{\mathrm{FS}}_{\mathrm{PCS}}(Q) \;+\; \varepsilon_{\mathrm{sponge}}(Q) , $$

where `ε^FS_PCS` prices the opening's fold rounds, each with its own
grind, and its query phase, `Q·2^{−g}·(A/n)^t`, as the record does. The
**bits** of a challenge are `128 − log₂ c_t − log₂ L`; each challenge is
ground on its own if it falls short of the target, and one grind does not
cover a later challenge.

**The list loss.** At the opening's proximity radius the commitment fixes
up to `L` candidate witnesses. A doom predicate about the committed
witness must be doomed for all of them, so each post-commitment challenge
whose doom is about the witness pays `log₂ L` bits (the record's §4.3).
In this proof that is every challenge after the cap, the system's
included: every doom predicate of §3 is a statement about `w`. The
opening's own classes are BEEP's ([`beep-opening.md`](beep-opening.md)
§4.3): its samples and fold rounds price their list terms, its batches
follow the next round's samples and its column rounds follow `ū`, so
neither pays one ([`pcs-interface.md`](pcs-interface.md) §9). Round 1's
samples, read right after the cap, make the commitment's list unique
(§4.1 there), which takes this loss to zero through Lemma R (§4.4
there), argued on paper with its extractor not redone; the figures above
still carry the loss.

**What the pads change.** Nothing. The pads `m`, `h` are fixed by the
commitment before the first challenge, so each true value `x_t + m_t` is
fixed when `x_t` is sent: a strategy on the sent `x` is a strategy on
`v = x + m` through a bijection fixed in advance, and the textbook IOP's
doom transitions apply to `v` verbatim ([`zk-pads.md`](zk-pads.md) §13.3
step 1). The compiled system's challenges are per-challenge bounds of the
same kind (§2.3's first row). The argument is made per challenge on the
interactive protocol and then transformed once
([`zk-pads.md`](zk-pads.md) §13.3).

### 2.5 The numbers at `S₂`

At `S₂` (arity 2, width 128, rate 1/64, `L = 23`, `log₂ L = 4.52`), with
`ν ≈ 12` instance bits (two children of about 1,600–1,950 permutations
each, the record's §1.1):

| challenge | `c` | bits, `L = 1` | bits, `L = 23` |
| --- | --- | --- | --- |
| a degree-3 round (the χ layers' nine dense rounds; S14's shared rounds and every Hadamard round, the last included; the system's phase one) | 3 | 126.4 | 121.9 |
| `(g₀, g₁)`, the system's selector point | 2 | 127.0 | 122.5 |
| a degree-2 round (everything else: the S6 and S10 last rounds included; the system's phase two) | 2 | 127.0 | 122.5 |
| a query-axis round (S7, `d + 1` with `d = max(n_r, cap_depth) + 1` at `K = 2`) | `d + 1` | `128 − log₂ c` | `123.5 − log₂ c` |
| an outgoing `x` point of a χ layer | 3 | 126.4 | 121.9 |
| `μ`, the chain's accumulation batch, `ℓ = 5` | 5 | 125.7 | 121.2 |
| `λ`, the system's batch, `ℓ = 6` (§2.3) | 6 | 125.4 | 120.9 |
| `τ_tie`, `lg_tie = 10` | 10 | 124.7 | 120.2 |
| the fixed-bytes point, `span = 21` | 21 | 123.6 | 119.1 |
| a batch of `ℓ` index bits | `ℓ` | `128 − log₂ ℓ` | `123.5 − log₂ ℓ` |
| the opening's row round (`η = √ρ₋/6`, the true rate) | `δn + 1 + 2L` ≈ `2^{15.77}` (BEEP's second error, [`beep-opening.md`](beep-opening.md) §4.3) | 112.23 | 112.23 (list term included) |
| the opening's samples, batches | `2^{128}·(κ₁ + ε_uniq)`; `1` | 155.9; 128.0 | the same (§4.1, §4.2 there) |

The level has roughly 700 round and batch challenges outside the
opening, plus the system's 28; their interactive sum is below
`2^{−112}`. The interactive
`ε_level` is dominated by the opening's queries. Per challenge, the
opening's weakest is a row round at 112.23 bits with no grind
([`pcs-interface.md`](pcs-interface.md) §9; the deployed first level's
are 113.24, its queries 32 to `S₂`'s 31); outside the opening it is the
fixed-bytes point, at 119.1 bits counted as one challenge, or 122.5
counted a squeeze at a time (§2.3).

---

## 3. The proof

### 3.1 Structure

The proof has one lemma per level and an induction over the tree the extractor recovers.

**Lemma L (one level).** Let `π` be a level proof at `(K, σ)` and `Λ` a
leaf oracle that answers every call in `Calls(π)` truly. If
`V_S^Λ(K, σ, π) = 1` then, except with probability `ε_level` over the
post-commitment challenges (§2.3), the vector `w` the opening extractor
outputs satisfies `R_S(K, σ; w)`.

The doom predicate is "the current set of claims is not all true for
`w`": at the commitment `R_S(K, σ; w)` fails (at `v = x + m` for a
padded level, [`zk-pads.md`](zk-pads.md) §13.3 step 1); during the IOP, some claim in flight — a
running sumcheck claim, a stream's running value, a claim row, a
pending terminal — is false for `w`. At the end every claim in flight is
one of two kinds:

- an **emitted relation**: the system's `K₁` or `K₂`, the hidden-half
  claim, the lincheck's evaluation claim, or a block claim. All of them are constraints of the
  opening's batch ([`zk-pads.md`](zk-pads.md) §5.6,
  [`pcs-interface.md`](pcs-interface.md) §2.2), so by A2 a false one
  makes the opening reject except with `ε_PCS`;
- a **deferred claim** `(o, p, Λ(o, p))`, which is true by hypothesis on
  `Λ`.

So an accepted doomed transcript costs a bad event at some challenge, and
the per-challenge bounds of §3.2–§3.10 sum to `ε_level`. Lemma L's
hypothesis "Λ answers truly" is what makes the accumulation an
accumulation: the level does not check its own deferred claims, it
**reduces** the truth of the child's (R-owed) to the truth of its own.

**The induction** (§3.10) runs from the top: `Dec` answers with `Λ*`, so
Lemma L holds for the top; R-owed makes each child's oracle `Λ_Z` truthful
and R-child, at `v_c ≠ 0`, makes that child's verifier accept under it, so
Lemma L holds for the child; and so on down to the leaves, the children
with `v_c = 0`.

### 3.2 Lemma F: a fold is correct given claims fixed before its challenges

A fold ([`matrix-folding.md`](matrix-folding.md) §3) runs three kinds of
stream over one matrix `M` at dims `(ν_r, ν_c)`, `ν = ν_r + ν_c`, round
`i` binding joint variable `v = ν − 1 − i` with challenge `α_i`
(`RoundsCheck::bind`, `fold/check.rs`).

**(F-a) A committed or stripped stream.** The claim is
`e = Σ_x eq(β, x)·M(x)` at a point `β`. Round `i` sends one scalar `f_i`
and the running value moves by

$$ \sigma_{i+1} \;=\; \sigma_i + (\alpha_i + \beta_v)\, f_i , \qquad \sigma_0 = e \qquad (\texttt{fold::rider\_step}), $$

and the stream's terminal emits `σ_ν + t = 0` with `t` the matrix's leaf
at the landing (`fold::schedule::land`). *Per round: if `σ_i` is false,
`σ_{i+1}` is true with probability at most `1/|F|`.* Write the honest
round function as a line `h(X) = h(0) + X·s` (the eq factor stripped;
`M` multilinear). The true running value is
`T_i = eq(β_v, 0)h(0) + eq(β_v, 1)h(1) = h(0) + β_v·s`. The prover's
scalar `f` determines the line `h_f(X) = (σ_i + β_v f) + X f`, so
`σ_{i+1} = h_f(α_i)`. The difference `d = h_f − h` is a line with
`d(β_v) = σ_i − T_i ≠ 0`, so `d` is nonzero and vanishes at one point at
most; `σ_{i+1} = T_{i+1}` exactly when `d(α_i) = 0`. No division occurs,
and the argument holds for every `β_v`, `0` and `1` included. After the
last round the true value is `M̃(ρ_rows, ρ_cols)`, the leaf's answer.

**(F-b) The clear batch.** Claims `(p_j, W_j, v_j)`, `j < n`, at public
points with column weights `W_j` (a tensor, or a table on a block with
extra column terms, `MatClaim`), batched by `l_j = eq(μ⃗, bits(j))`,
`μ⃗` of `ℓ` squeezed coordinates (`mle::tensor_weights`). The batch of errors `Σ_j l_j·(v_j − v_j^true)` is multilinear in
`μ⃗`, and nonzero when any error is (`{eq(·, j)}` is a basis); a false
claim survives with probability at most `ℓ/|F|`. The batched stream is
then a sum-recovery sumcheck of degree 2 (`round::sum_round`) over the
folded weight, `2/|F|` a round, closed by one relation
(`fold::schedule::land`).

**Fixed before the challenge that batches them.** (F-b) needs every
batched claim's point, weight and value fixed before `m`; (F-a) needs a
stream's `e` and `β` fixed before `α_0`. For a fold of the statement's
schedule every fold's batching weights are squeezed before the first
round (`Schedule::check`), after the pipeline that produced the claims.
A clear claim's value is either a leaf output — a deterministic function
of challenges already drawn, fixed *by derivation*, never absorbed
([`transcript.md`](transcript.md) rule 3) — or an expression in messages
already absorbed. A committed claim's `e` and `β` are cells of `w`, fixed
*by commitment* before the first challenge (F2). These are the two ways the transcript
rules allow a deferred claim to be fixed.

**(F-c) Lifted claims.** A matrix lifted to the low corner, and a claim
at dims below its matrix's, are read zero-extended, where the lift's
factor `Π(1 + ρ_l)` is the declared placement, as the decider's leaf
reads it (`Placement`, and the test oracle `Decider::decide_claims`). The claim is about the
lifted multilinear function; equal `DeferredCall`s name equal functions,
so nothing is inferred from a size.

### 3.3 Committed claims: binding through the `v·z` gate

A committed claim's point `β` is secret: it is a block cell, never on the
wire. What ties the stream to it is the step `(α_i + β_v)·f_i`: at the
true values the scalar is `f_i = x_i + m_i`, sent padded, and `β_v` is a
`Z` cell, so the step's `β_v·f_i` is a product of a sent element and a
committed cell, of hidden degree 2 (1 in the cells). The compile makes it
a `v·z` gate of the level's system ([`zk-pads.md`](zk-pads.md) §4.3,
§14 U19); phase one proves every gate holds, and by A2 the cells it reads
are the extracted `β`. That is the binding.

**Why committed claims are never batched.** A batch of
committed claims would send one univariate
`Σ_k λ_k·eq(β^{(k)}, X)·h_k(X)` whose coefficients are polynomials in the
secret points. Its terminal needs `eq(β^{(k)}, ρ)`, a degree-`ν` product
of committed cells, which no check may hold: `Affine::mul` refuses a
product of two slot-carrying values (`morps-core/src/sym.rs`), and the
compile refuses a check of hidden degree above 2
(`CompileError::Degree`, `morps-snark/src/system/compile/mod.rs`);
dropped, nothing binds `β^{(k)}` and the prover may claim any point. A
**joined** owed claim is a stream of its own for the same reason
([`recursion.md`](recursion.md) §4.3). A *clear* tensor claim may run as
a stripped stream: its point is public, so `β_v·f_i` is a constant
times a message and reads no committed cell.

### 3.4 Lemma U: parallel streams

**Lemma U.** Let one challenge `α` be shared by a host sumcheck of round
degree `d_0` and streams `k = 1..s` of degrees `d_k`, each with its own
claim, zeroizers and table, every one of whose messages is absorbed
before `α` (F3). Call the joint state doomed when any component's running
claim is false. Then

$$ \Pr_\alpha[\text{leave doom}] \;\le\; \min_{k\ \text{false}} \frac{d_k}{|F|} \;\le\; \max_k \frac{d_k}{|F|} \;\le\; \sum_k \frac{d_k}{|F|} . $$

*Proof.* Leaving doom requires every false component to become true. For
one fixed false component `k`, its message was fixed before `α`, so by
its own round argument (§3.2 for a stream, the sumcheck's for the host)
it becomes true for at most `d_k` values of `α`. ∎

The union bound (the last form) is the simple one; the round-by-round
error is the maximum. What the lemma needs from the code:

- **F3**: a round's challenge after every parallel univariate of the
  round. In a schedule, every live fold's scalars are read, then one
  challenge is squeezed and bound by each (`Schedule::check`); a
  rider's scalars sit between its host's message and the host's challenge
  (`fold::send_rider_scalars`).
- **No cross-component message.** No component's message is an input of
  another's claim. A rider never enters its host's running claim; what
  the folds of a schedule share is only the challenge's value
  ([`recursion.md`](recursion.md) §5).
- **Each component's claim fixed before its first challenge** (§3.2).

**Degree-1 streams on a degree-2 eq-stripped host.** The level's
zerocheck rounds are eq-stripped of degree 2 and a §3 stream is degree 1;
the round's error is `2/|F|`, the host's. The stream's zeroizers are its
own committed `β`, the host's its `τ`; the two eq factors never meet.

**Chains spanning two sumchecks.** A rider rides its row variables in
its matrix's host (stage R) and its column variables in the lincheck
(stage C) ([`matrix-folding.md`](matrix-folding.md) §13.3; a late rider,
[`recursion.md`](recursion.md) §4.3, the same). At the hand-off its claim
is

$$ \widetilde M(r_M, \beta_{\mathrm{col}}) \;=\; \sigma_R , $$

at the host's public landing `r_M` and the committed column point, with
`σ_R` the stage-R running value, affine in committed cells, not
published. Between the two stages the transcript draws other challenges
(the host's terminal ones, the lincheck's batch `λ` under F6); none
touches the rider's state, so a doomed rider stays doomed through them
with probability one. Stage C starts from exactly `σ_R` on the table
`Mᵀ·eq(r_M)` with zeroizers `β_col` (`r_M` fixed at the end of stage R),
so its first round's argument is §3.2(F-a)'s with `T_0 = M̃(r_M, β_col)`.
It lands on the lincheck's weight-side leaf `M̃(r_M, s)` — a deferred
claim of the level.

**Streams at one point go as one.** Let streams `k = 1..m` be live on a
round with one zeroizer `β`, the same committed cell for each
([`matrix-folding.md`](matrix-folding.md) §13.14,
[`recursion.md`](recursion.md) §5), and let weights `w_k` be drawn after
every one of their claims `σ_k` is committed. The stream's step is linear
in its claim and its message,

$$ \sigma_k' \;=\; \sigma_k + (\alpha + \beta)\, f_k , $$

so the combination `Σ_k w_k σ_k` is itself a §3.2 stream with message
`Σ_k w_k f_k`, the one scalar the group sends, on the table
`Σ_k w_k T_k`. A member that starts on a later round adds `w_k σ_k` to
the chain there. **The argument needs one prover scalar a chain a round**:
every member active on a round shares its zeroizer, and a member
whose function lacks the round's variable is inactive and sends nothing
(it has landed, or has not started). A round on which one chain took two
scalars at two zeroizers is no §3.2 stream, and a prover cancels any
error on it at every challenge.
A child's claims on the unpack matrix and on a stacked `V` are at one
point because the claim on `V` keeps its column child coordinate `r_c`
([`matrix-folding.md`](matrix-folding.md) §13.14), and the child's
lincheck states its terminal relation `R` times `1 + r_c`. **This is an
equivalence, not a batch:** for every transcript with `1 + r_c ≠ 0` the
scaled relation holds exactly when `R` does, so when `r_c` is drawn does
not matter. Its one bad event, the constant case of "nonzero" (AGENTS.md
§10), is `r_c = 1`: a single Fiat–Shamir challenge of the child's
transcript taking one value, `1/|F|` an attempt. It is a round-by-round
bad event of the lincheck round that binds the child coordinate, counted
once beside that round's own `2/|F|` in Lemma U's sum, and covered by
this term, not by a check. A refusal of `r_c = 1` in the parent's compiled
system would need an inverse witness of a point cell, a product of two
hidden cells, so none is made. In the parent the factor is a challenge
of the child's tape multiplying the relation's terms, the class of the
existing challenge-times-leaf products: no hidden degree rises
(`fixed_point`'s hidden-degree and zero-knowledge checks at `S₂`). If some `σ_k` is
false, the combined claim is false except when `Σ_k w_k ε_k = 0` for the
members' errors `ε_k`, fixed before the weights: probability at most
`D/|F|`, `D` the weights' degree in their one challenge (the tensor
weights' `2^{⌈\log_2 m⌉}`; the lincheck's second batch weight, the same
bound for its batch; `τ`'s first coordinate, 1). A false combined claim
is one doomed component of Lemma U. The chain lands on
`Σ_k w_k t_k`, each `t_k` the member's landing: a leaf output, or for a
pair of the SC consumer the two values that go on.

**The SC consumer's pair comes apart.** Its chain ends on
`G = v + w·ρ`, `v` and `ρ` the two riders' true landings when the
combined claim is true. The prover sends `ρ'` and the verifier takes
`v' = G + w·ρ'`. Each goes on as the head of its own column chain
(`V`'s on the lincheck, `R`'s on the short sumcheck), which lands on its
matrix's leaf, so `ρ' ≠ ρ` leaves `R`'s column chain doomed and
`v' ≠ v` leaves `V`'s: no shift of one into the other passes both.

### 3.5 Lemma J: owed claims join the level's own accumulation

**Lemma J.** Let the level's statement verify a child with deferred
outputs `Z`. If every deferred claim of the level is true and the level's
streams hit no bad challenge, every owed claim `(o, p, Z_k)` is true.

*Proof.* `owed::OwedPlan::of` sends every owed claim to exactly one place
(`owed.rs`): to the **route** whose call equals the claim's call
(the same id, param and digest), or to the **cube** of its object's dims.
The plan is total — a claim whose call no route has goes to a cube — and
a level that holds objects of a child no SC consumer verifies is refused
(`RegionStatement::owed_plan`). Each claim runs as a committed stream:

| route ([`recursion.md`](recursion.md) §4.3) | where the stream runs | its terminal |
| --- | --- | --- |
| `keccak.m` | the chain's accumulation S5 | the chain's outgoing claim on `m` |
| the child's `level.system` | its fold in S18 | the fold's terminal |
| `R` | `Sc`'s rounds (rows), the short sumcheck (columns) | `Sc`'s own claim on `R` |
| the unpack matrix, `V` | late riders: host rows, lincheck columns | the lincheck's weight-side leaf |
| a cube | an S18 fold of its own | the cube's terminal, an outgoing owed claim |

Every terminal is a deferred call of the level, at the level's own
points, so true by hypothesis. By Lemma F and Lemma U, a stream whose
initial claim `(o, p, Z_k)` is false reaches a true terminal only through
a bad challenge. The point `p` is the child's: the claim's coordinates
are the block's point cells, each tied to the child's `Ch` cell by a zero
row (`padded::plan`'s point cells, `padded::views`' zero rows), checked by `Sc`'s zerocheck;
its value is the `Z` cell the child's gates read, the only copy
(`ScPoint`, [`recursion.md`](recursion.md) §3.2). For a hosted matrix the
claim's rows past the host's are the constant zero, checked from the
shape (`RegionStatement::owed_plan`, `sc::check`), so the
claim is one on the host's rows and nothing is left for a prover to set.
∎

A **committed child** (a level with `children > 0`) carries no owed
claims (`ProofConfig::check_child`); the
deployed levels and the fixed point have none.

### 3.6 Lemma L's remaining components

The sub-protocols whose soundness this doc cites rather than re-proves,
each a contribution to the table of §2.3:

- **The chain** (S2–S5): per layer `ν` eq-stripped rounds at `2/|F|`,
  nine dense rounds of degree 3 (`DenseTail`), the terminal on the five
  boolean-`x` slices sent as ordinary messages (one product of two sent
  elements a lane, hidden degree 2), and the outgoing claim's `7/|F|`; the
  witness layer's `ν + 12` rounds of degree 2 and the restated batch;
  the accumulation's batch and rounds
  ([`keccak-gkr.tex`](keccak-gkr.tex) §8). Each interior layer *defers*
  its terminal as a claim on `m`. Given a false incoming claim and no
  lucky round, true slices make that claim false, which the accumulation
  catches through Lemma F; other slices may keep it true, but then the
  outgoing claim is false except with `7/|F|`, and the layer below starts
  false. That bound covers the constant case. With `d_c` the slices'
  errors, the outgoing error is `D(a) = Σ_{c<5} eq((a,a²,a⁴), c)·d_c`,
  and `eq((a,a²,a⁴), c) = Σ_{S ⊇ c} a^S` over `S < 8`, so the coefficient
  of `a^S` is `Σ_{c ⊆ S} d_c`. By Möbius inversion they all vanish only
  if every `d_c` does. `D` is never a nonzero constant either: a constant
  `k` forces `d_c = k` at all eight indices, and the slices stop at five,
  so `d_5 = 0` gives `k = 0`. The target is zero, and the bracket reads
  the slices in the layer's terminal, an equation fixed before `a`.
- **The SC consumer** (S14): the zerocheck's `ν/|F|` (the child's
  opening contraction is gates of its system, so the zerocheck covers
  it), the tie batch, the rounds with the vector MLEs' stripped riders,
  every Hadamard round a degree-3 `GateRound`, the short sumcheck and
  `ũ`'s stream; the child bound last, so two children's stream errors
  cannot cancel (`(K_a − 1)/|F|`) ([`recursion.md`](recursion.md) §3.8,
  §10.3). The landing sends `A(r)`, `B(r)`, `C(r)`, `P = A·B` and the
  four shares off `Aux` as ordinary messages, and its relations
  (`hadamard::landing_relations_direct`) are `P + A·B = 0` and
  `σ + eq(τ_c, r_c)·(prefix + ω_M)·(P + C) = 0`, each vector rider
  landing on `σ_v + (P + C)`: every one of hidden degree at most 2, a
  check of the system. The zerocheck is the one equation in which two
  independent batches meet, `D(τ) + E(λ) = 0` with
  `D = Σ_{j<n_c} eq(τ, j)·v_j` and `E = Σ_t eq(τ_tie, t)·e_t`, and each
  has an all-ones direction on a full cube, so a constant row error could
  cancel a constant tie error. `ScShape::of` refuses `n_c ≥ 2^ν`, and
  `n_c` is a power of two, so `D` carries the factor
  `Π_{b ≥ lg n_c}(1 + τ_b)` and is identically zero or non-constant in
  `τ`. A false row therefore makes `D + E` a non-constant polynomial in
  `τ` for every `λ`, `ν/|F|`. With every row true, `E = 0` is homogeneous:
  a nonzero constant `E` has no root, and otherwise `(2^{lg_tie} − 1)/|F|`.
- **The query consumer and the steering** (S6–S10) and **the selector
  pipeline** (S15–S17): degree-2 rounds and eq-tensor batches, every
  round an ordinary `RoundPair`-family round, the last ones of S6
  and S10 included, except S7's query-axis rounds, eq-stripped of degree
  `d + 1` (`AxisTail`); their evaluations (`Evals`, the query check's
  landing and the steering's selector `Scalar`s) are ordinary messages and
  their terminals and the landing's relations (`e₀·e₁`, each partial
  product times its next factor, and the like) products of two sent
  elements, of hidden degree 2, which the compile makes gates of the
  system, so no product is committed
  ([`global-circuit.md`](global-circuit.md) §3,
  [`selector-level.md`](selector-level.md)).
- **The lincheck** (S12): one degree-2 sumcheck over the witness
  cube, its batch squeezed after every row is fixed (F6); its weight side
  leaves one deferred claim per claim row, its witness side the opening's
  evaluation claim ([`matrix-folding.md`](matrix-folding.md) §4).

### 3.7 Extraction across hiding commitments

The opening extractor (A2) outputs the whole committed vector: `Aux ‖ D`,
the block `B`, the IOP pads `m`, the system pads `h`, `h′`, `h_y`, the
free cells `d_A`, `d_B`, and the opening's own mask rows. The witness of
`R_S` is `(Aux, D, B)`; the pads, free cells and mask rows are discarded.

**Why the extracted witness satisfies the textbook relation.** Each
element the IOP sent past the cap went on the wire as `x_t = v_t + m_t`.
Define the **true values** from the extracted pads,

$$ v \;:=\; x + m , $$

computable once `m` is extracted, and fixed when each `x_t` is sent,
since every pad is drawn and committed before the cap and nothing is
squeezed between the commitment and the IOP's first message (F1;
[`zk-pads.md`](zk-pads.md) §2.1, §13.1 (C2)). By A7 the compiled
system's gate sum at `(x, m, z)` is the eq-tensor batch of the source
tape's checks at `(v, z)`; Theorem S ([`zk-pads.md`](zk-pads.md) §13.3)
turns an accepting system into every check of the textbook IOP holding
at `v` on the extracted cells, except with the system's rows of §2.3. So
the padded run is the textbook protocol's run on `v`, and this doc's
argument applies to it verbatim. No committed value is trusted to be a
product (§3.8), and the free cells contribute zero to the gate sum
whatever they hold ([`zk-pads.md`](zk-pads.md) §13.3 step 6).

**The opening's mask region** is the opening's own: its three mask
constraints and pad cells are constraints of the same batch, and A2's
extraction covers them; nothing of the level's relation reads them
([`zk-lincheck.md`](zk-lincheck.md) §2).

**The child's hiding commitment.** The parent never opens the child's
commitment. It proves, inside its own table, that the child's opening
accepted (the row half by the gates of its contraction and the decided rows, the query half by
the query consumer and the steering). Extraction of `w_{j−1}` is then A2
applied to the child's opening, under A3.

### 3.8 No product is committed

A level commits no product cell ([`zk-pads.md`](zk-pads.md) §2.1), so no
lemma has to bound a wrong one. The code makes it structural: a `Slot` is
`Msg(t)`, the pad of sent element `t`, or `Z(k)`, a committed block cell,
and nothing else; `Affine::mul` refuses a product of two slot-carrying
values in every build (`morps-core/src/sym.rs`), as the derivation of a
relation's coefficients does (`morps_core::relate::relate`); and the
compile refuses a system
check of hidden degree above 2 and a hidden output of degree above 1
(`CompileError::{Degree, HiddenOutput}`,
`morps-snark/src/system/compile/mod.rs`). Every product of two hidden
values the IOP's checks contain — a χ terminal's product of two sent
slices, a `RoundPair`-family terminal `e₀·e₁`, S14's `P + A·B`, a
committed stream's `β_v·f_i` — is a gate of the system, which phase one
checks ([`zk-pads.md`](zk-pads.md) §13.1 (C3), §13.3 step 4).

### 3.9 The degree bound on the checks

The compile needs each system check to be of hidden degree at most 2 —
at most 2 in the sent elements and the committed cells together, at most
1 in the cells — at any degree in the challenges and in the values read
clear ([`zk-pads.md`](zk-pads.md) §3.4). The proof uses it three times:

1. **The gate form.** A check of hidden degree at most 2 is a sum of
   gates `(Up)_j (Au)_j (Bu)_j` over `u` (§3.7, A7;
   [`zk-pads.md`](zk-pads.md) §4.2), and the compiled rows are of degree
   at most 1 in the pads; the compile refuses a check above the bound
   rather than leave it outside the system.
2. **The parent's arithmetization of the child** reads each child
   relation as a row of `A`, `B`, `C` over the child's slots
   ([`recursion.md`](recursion.md) §2.1), which presumes degree at most 2
   in them.
3. **Zero knowledge:** with the rows of degree 1 in the pads, each
   padded element is covered by its own pad at coefficient one
   ([`zk-pads.md`](zk-pads.md) §13.2, Lemma Z).

**What is measured.** `morps_core::audit::Audit::hidden_degree_bounds`
checks `msg ≤ 2` (the degree in the sent elements), `z ≤ 1` and
`msg_z ≤ 2` on every check and output of a tape. It runs on the opening's
tape (`morps-pcs/tests/degree_audit.rs`), the chain's
(`morps-iop/tests/degree_audit.rs`), the lookup-encode phases
(`morps-iop/src/lookup_encode/cols.rs`, `query.rs`), the steering
(`morps-iop/tests/trace_determinism.rs`), the selector level
(`morps-snark/tests/selector_statement.rs`) and the two fixed points' level
tapes, `S`'s and `S₂`'s (`morps-snark/tests/fixed_point.rs`,
`the_hidden_degree_bounds_hold_on_s_and_s2`); the compile enforces it on
every system check it builds (34 at `S`, 52 at `S₂`, 27 at the deployed
level). The message bound is tight at 2 (the χ terminals, the
`RoundPair`-family terminals, S14's landing), and the joint bound at 2
(the committed streams' `v·z` round updates). The challenge
degree is not bounded and is not small — at least 4 on the opening, a
path of 12 to `R3`'s coefficient there, and longer on the chain, where
the recovery chain multiplies the running claim by each round's
challenge. Challenge degree costs the recursion gates, not soundness:
it enters no Schwartz–Zippel count here, since every challenge-dependent
coefficient is evaluated at challenges already drawn.

### 3.10 The base case and the induction over the tree

**The public item.** `Dec` checks the header's state against `Expected`
(`Decider::decide`, `State::admits`), and the key and state are the public
item the transcript absorbs first ([`recursion.md`](recursion.md) §7.1), so
every challenge depends on them. A parent supplies its child's key from
its own public input (`ScPoint::key`) and commits the child's state and
flag in the child's block (`ScPoint::{state, live}`). The child's state
ties `Msg[slot_i] + P[i]` are zero rows, ungated (`Placement::zeros`);
its key's two ties are gated by the flag, `(Msg[slot_i] + P[i])·v_c`
(`Placement::keyed`), so a child with `v_c = 0` absorbs no key.

**The gate.** The decided rows — the child opening's row-half terminal,
the only relation saying the child's opening accepts — are rows
`form·v_c`, their `B` the flag (`padded::views`), and so are the key's
ties. The rows `(1 + v_c)·σ_{c,i}` and `(1 + v_c)·v_c` (`Placement::nulled`)
make the flag a bit and force `σ_c = 0` at `v_c = 0`. So each child is in
one of two cases: at `v_c = 1` every row of R-child holds, decided rows and
key included, and its instances are Keccak-f; at `v_c = 0` the gated rows
say nothing and `σ_c = 0`. The booleanity row is needed: the flag scales
the child's hash constants (R-table), and at a flag off `{0, 1}` the
child's instances would be a permutation this argument does not cover
([`recursion.md`](recursion.md) §8).

**Lemma B (a dummy).** At `v_c = 0`, `σ_c = 0`, and R-child holds of child
`c` without its decided rows and its key's ties: its cells are a
solution of its ungated rows over instances that are Keccak-f without
constants. The honest one is `honest::dummy`, the child's plan filled at
the zero transcript, whose hashes are zero to zero
([`recursion.md`](recursion.md) §8); any other solution serves as well,
since nothing of it reaches the parent's state, which reads `σ_c`, and
an application cannot open a zero state
([`business-logic.md`](business-logic.md) §2.3). The child need not be
keyed by `K`: no statement about it is extracted. R-owed is unaffected:
the owed claims' streams are not gated, so a dummy's deferred values must
be true at its points (the origin, for the honest dummy) and the decider
decides them as any other.

**Termination.** A live child's transcript is permutation instances of its
parent's committed table ([`recursion.md`](recursion.md) §1), so it is a
hash input of the parent's commitment and precedes every challenge the
parent draws. A cycle in the tree is a hash cycle, which A1 prices in
`ε_sponge(Q)`, and every node's transcript is among `P*`'s queries, so the
extractor's recursion stops within them.

**Induction.** Let `Dec(π, {ℓ, Is(σ)}) = 1`.

1. *Top.* `Dec` runs `V_S^{Λ*}`. Lemma L with `Λ = Λ*` (true by
   definition) gives `R_S(K, σ; w)` except with that proof's error.
2. *Step.* Suppose `R_S(K, σ_n; w_n)` at a node `n`. R-owed says each
   child's oracle `Λ_Z` is truthful on its calls. For a child with
   `v_c = 1`, R-child says every check of `V_S^{Λ_Z}(K, σ_c, π′_c)` holds,
   decided rows included, so the child's verifier accepts under a truthful
   oracle. Under A3 and A4, `π′_c` is a proof of `S` produced by an
   efficient prover, and A2 extracts `w_c` from its opening. Lemma L at the
   child gives `R_S(K, σ_c; w_c)` except with its error.
3. *Leaves.* A child with `v_c = 0` is a leaf of `T`, by Lemma B: `σ_c = 0`
   and it need not verify.

Every deferred claim is true: the top's by `Λ*`, each lower node's
because its parent's R-owed says so. The union over the applications of
Lemma L, one per node of `T` (a proof repeated in `T` needs one), gives
the sum, and the Fiat–Shamir form of each is §2.4's; this is Theorem 1. ∎

### 3.11 Arity `K_a`

At arity `K_a` the step of §3.10 applies to each child: R-child and
R-owed range over the children, the key and the proof's state are shared,
and each child's decided rows are gated by its own flag
([`recursion.md`](recursion.md) §10.5). The extractor recurses into every
child with `v_c ≠ 0` and outputs `T`, each node of at most `K_a` children;
the error is a sum over its nodes. Inside one
level, the batched consumers keep the children apart where a shared
check would let their errors cancel: one stream a child in the column
fold, each child's vectors their own stripped riders, and the child coordinate
`r_c` drawn after every child's `ũ` stream has landed
([`recursion.md`](recursion.md) §10.3–§10.4).

---

## 4. The zero-knowledge ledger

A chain's view is the top proof's: every child proof is witness inside
its parent's table, and every value of it the parent reads is a committed
cell or a tile ([`transcript.md`](transcript.md) rule 1). So the chain is
zero-knowledge when one level is. One level's view and what covers each
part:

| surface | revealed | covered by | where proved |
| --- | --- | --- | --- |
| the public item | `K`, `σ` | public | — |
| the cap | Merkle cap entries over salted leaves | the leaf salts | [`hash-function.md`](hash-function.md) |
| every element after the cap (statement, consumers, pipeline, chain, folds, lincheck, the evaluation `x_e`, the system's rounds and `y_hid`) | `x = v + m` | one uniform pad each, at coefficient one | [`zk-pads.md`](zk-pads.md) §13.2, Lemma Z |
| the system's landing `a`, `b` | the views at `r_x` | the free cells `d_A`, `d_B` | [`zk-pads.md`](zk-pads.md) §13.2 |
| recovered coefficients, running claims | public linear functions of the sent elements | induced | [`zk-pads.md`](zk-pads.md) §13.2 |
| deferred values (leaf outputs) | `ev(o, p)` at the level's own challenges | nothing needed: public functions of the view | [`transcript.md`](transcript.md) §3 |
| the opening's `t` and `V_field` | orbit values, one scalar | the pad block and `ζ` (exact one-time pad) | [`zk-lincheck.md`](zk-lincheck.md) §4.1 |
| the opening's row rounds | univariates | the mask columns' `(1, parity)` pair, with the random row's mask cells | [`zk-lincheck.md`](zk-lincheck.md) §4.5's mask-block theorem, jointly with `ū` (§4.4 the pairs alone) |
| `ū` and the column rounds | the random row's fold, on the hyperplane the row rounds fix; public functions of `ū` | the random row | [`zk-lincheck.md`](zk-lincheck.md) §4.2, §4.5 |
| opened columns and paths, the samples' 24 answers | `t` columns; public functions of each row's 12 values `E_y(z)` | the coset-domain GRS padding, `t + 12 ≤ q` | [`zk-lincheck.md`](zk-lincheck.md) §4.3; [`beep-opening.md`](beep-opening.md) §5 |
| the grind nonce | a function of the transcript | — | — |
| **not revealed** | `Aux`, `D`, the block (`Z`, `U`, the vector values, each child's state and flag, its points and challenges), every child proof | the hiding commitment | — |

The simulator commits to anything, samples every padded element and the
system's landing views uniformly, forwards the challenges, computes the
leaf outputs and `q` from them, and runs the opening's simulator
([`zk-pads.md`](zk-pads.md) §13.2, Theorem Z). The statistical distance
is the opening's ([`zk-lincheck.md`](zk-lincheck.md) §4.5) plus
`2n_g/|F|`, the chance that `eq(r_x, j_A)` or `eq(r_x, j_B)` is zero.
Hiding relies on no nonzero challenge anywhere else: every padded element
is covered by its own pad at coefficient one, the system covers every
check, and the opening hides its own messages.

**Caveats, as they stand.**

- **The opening's joint simulator** ([`zk-lincheck.md`](zk-lincheck.md)
  §4.5) samples `ū` on the hyperplane the row rounds fix; the honest
  transcript is uniform on the verifier's set outside a challenge set of
  probability `≤ (2ν² + 2)/2^{128}`, the mask-block theorem's bound, at
  every layout the code admits.
- **Pad sampling** is the prover's and is not modelled: the honest
  prover's pads and free cells are uniform (`level.pads`, drawn from the
  `ProverSeed`).
- **Honest-verifier to Fiat–Shamir.** The above is honest-verifier
  statistical zero knowledge; the non-interactive proof is
  zero-knowledge in the programmable random-oracle model.
- **The clear mode hides nothing of its own** (`mode::Clear`,
  [`zk-pads.md`](zk-pads.md) §8). A clear child of a padded parent is
  witness, covered by the row above; a clear parent's view holds its padded
  child's proof and flag and nothing else of it
  ([`mixed-modes.md`](mixed-modes.md) §4).

---

## 5. Assumptions and code facts

Each row is a fact the proof uses and does not prove. A1–A3 are
axioms; every `O` row is an obligation.

| id | fact | used in | where |
| --- | --- | --- | --- |
| A1 | the sponge is a random oracle | §2.4 | [`hash-function.md`](hash-function.md) |
| A2 | the opening extracts `w` and every batched constraint holds on it | §3.1, §3.7 | [`zk-lincheck.md`](zk-lincheck.md); the record |
| A3 | in-circuit Fiat–Shamir | §3.10 | — |
| A4 | `S` is a fixed point | §3.10 | `finder::keygen`; `setup::ProverSetup::new` |
| A7 | compile faithfulness ([`zk-pads.md`](zk-pads.md) §13.3, Assumption C) | §3.7, §3.9 | `morps_snark::system::compile`; tested by O9 |
| O1 | **the arithmetization is faithful**: the parent's system of `S`'s tape (`wiring::padded::{plan, views, Placement}`) holds exactly when `S`'s verifier accepts, with the seam's relations read by their constants | R-child | `morps-snark/src/wiring/padded/`; [`recursion.md`](recursion.md) §2, §11 |
| O2 | F1: every pad and free cell (`m`, `h`, `h′`, `h_y`, `d_A`, `d_B`) is drawn from the `ProverSeed` and committed before the cap; nothing is squeezed between the commitment and the IOP's first message | §3.7 | `seed.stream("level.pads")` (`morps-snark/src/pads/prove.rs`); [`zk-pads.md`](zk-pads.md) §2.1, §13.1 (C2) |
| O3 | F2: the block (points, values, `Z`, `U`, `M`) committed before the cap | §3.2, §3.5 | `StatementProver::cells` (`morps-snark/src/recursion/selector.rs`); [`recursion.md`](recursion.md) §3.2 |
| O4 | F3: one challenge after all of a round's messages, folds and riders | §3.4 | `Schedule::check`; `fold::send_rider_scalars` |
| O5 | every fold's batching weights squeezed before the schedule's first round | §3.2 | `Schedule::check`; `fold::check::check_weights` |
| O6 | the committed step `σ + (α + β)f` and its terminal `σ + t = 0`; the batch's one closing relation | §3.2, §3.3 | `fold::rider_step`; `RoundsCheck::bind`; `fold::schedule::land` |
| O7 | terminals are leaf calls at the landing point, never read from the wire | §3.2 | `fold::schedule::land` |
| O8 | **no product slot**: `Slot` is `Msg(t)` (a pad) and `Z(k)` (a committed block cell); `Affine::mul` refuses a product of two slot-carrying values in every build, `relate::relate` refuses one, and the compile refuses a system check of hidden degree above 2 and a hidden output of degree above 1 | §3.3, §3.8, §3.9 | `morps-core/src/sym.rs` (`Slot`, `Affine::mul`); `morps-core/src/relate.rs`; `morps-snark/src/system/compile/mod.rs` (`CompileError::{Degree, HiddenOutput}`) |
| O9 | the compiled system's gate sum is the batch of the source tape's checks at `v = x + m` (A7 in code), and the compiled verdict the textbook verdict | §3.7 | the compile's differential on every fixture, honest and tampered, at random pads (`morps-snark/src/system/compile/tests.rs`, `morps-snark/tests/system_compile.rs`); [`zk-pads.md`](zk-pads.md) §14 U3, §16 |
| O10 | `msg ≤ 2` in the sent elements, `z ≤ 1`, `msg_z ≤ 2` on the tape that runs | §3.9 | `Audit::hidden_degree_bounds`; `fixed_point.rs`, `the_hidden_degree_bounds_hold_on_s_and_s2` |
| O11 | `Dec` checks label and state before running, the key against the artifact, answers every matrix call from a verified file, decides the seam's rows by their constants | §1.5 | `Decider::decide`, `Decider::run_proof` |
| O12 | every `Role::Deferred` call's outputs are `Z` cells; every `Z` cell leaves one owed claim | §1.4, §3.5 | `morps_core::leaf::Role`; `wiring::padded::views`' `Calls::of`; `ScClaims::owed` |
| O13 | owed point cells and zero rows; the parent reads only `Ch` rows | §3.5 | `padded::plan`, `padded::views` |
| O14 | `OwedPlan::of` is total: each owed claim joins exactly one route or cube | §3.5 | `owed::OwedPlan::of` |
| O15 | a hosted matrix's owed claim has constant-zero rows past its host's | §3.5 | `RegionStatement::owed_plan`; `sc::check` |
| O16 | the late riders' row-half values and claims are paired one to one | §3.4 | `RegionStatement::late` (`zip_eq`, §6 G3) |
| O17 | decided rows and the key's two ties gated by the child's flag; the state's ties ungated; `(1 + v_c)·σ_{c,i}` and `(1 + v_c)·v_c` rows on every child | §3.10 | `padded::views`, `Placement::{keyed, zeros, nulled}` |
| O18 | a live child's key is the parent's own public key; its state and flag are committed in its block | §3.10 | `ScPoint::{key, state, live}`; `PBlock::public` |
| O26 | each child's hash constants (round constants, lane-16 bytes, fixed vectors) are scaled by its flag, and every other instance's by one | §1.6, §3.10 | `morps_iop::keccak::live::Live`; `dense::constant_mle`; `fixed::carried_claims` |
| O19 | a child's transcript is permutation instances of its parent's committed table | §3.10 | `honest`; `SC.Messages`, `SC.Challenges` ([`recursion.md`](recursion.md) §1) |
| O20 | the decider trusts the admitted artifact; it is audited only on request | A4 | `morps_snark::artifact::audit` (of `Decider::admitted`) |
| O21 | a committed child carries no owed claims | §3.5 | `ProofConfig::check_child` |
| O22 | the outgoing accumulator is built from the declared outputs alone | §1.4 | `ProofRun::accumulator_at`, `morps_snark::walk::outgoing` |
| O23 | the eq tensor at `ℓ` coordinates is a basis of the multilinears, so a nonzero batch of errors survives with probability at most `ℓ/|F|` | §3.2 | `mle::tensor_weights` |
| O24 | **the formats name no product and no masked read**: event kinds 5 and 7 are refused under every magic; node kinds 8 and 12 are legal only on a tape with no relations; a level's relations are linear in their pads by their shape; every magic but `MORPSA20` and `MORPSC20` is refused | §3.8, §3.9 | `morps-core/src/trace.rs`; `python/morpsa`; `morps-snark/tests/proof_format/morpsa13.rs` (`every_rule_refuses`); [`zk-pads.md`](zk-pads.md) §9.1, §14 U11 |

---

## 6. Gaps found

No attack was found. Three places where the code, or the bound it
supports, fell short of what the proof needs or what the docs claimed;
G1 and G2 are closed:

**G1. The χ brackets' product slack (closed).** G1's lever was a
committed cell the χ bracket trusted to be a product of two slice
values: committing it wrong perturbed a round constant, an error the
level had to catch at the commitment's later challenges. No level
commits a product now (§3.8, O8): the textbook χ layer sends its five
boolean-`x` slices as ordinary messages, and its terminal's product of
two of them is a gate of the system. The attack's one remaining form,
the honest chain on a perturbed round constant, is refused at the
accumulation: one of the chain's claims about `m` names the true
constant.

**G2. The degree bounds on `S` and `S₂` (closed).** The fixed-point
tapes' arity-1 and arity-2 consumers add relations the deployed tape does
not have. `fixed_point.rs`'s `the_hidden_degree_bounds_hold_on_s_and_s2`
runs §3.9's `hidden_degree_bounds` on both level tapes, which asserts
`msg ≤ 2`, `z ≤ 1` and `msg + z ≤ 2` on every check and output, and the
compile refuses a system check above them (O8).

**G3. One pairing (closed).** The late riders pair each joined claim
with its row half's landed value by `zip_eq` (`RegionStatement::late`), which asserts the two lengths equal. Prover and verifier
build both lists from the same plan, so the lengths agree; the proof
(O16) needs them equal, and the assertion says so.

---

## 7. What remains unproven

1. **A3**, in-circuit Fiat–Shamir. Inherent to the design.
2. **A2 as a theorem.** The opening is an axiom here. The record's
   DKT26-based bound gives the per-round numbers; turning it into the
   extraction statement A2 uses, including how the extractor picks the
   right one of `L` candidates (mutual correlated agreement), is the
   opening's theorem, not written.
3. **O1, the arithmetization's faithfulness**, the largest obligation:
   that the parent's system extracted from `S`'s tape, with the seam, holds
   exactly when `S`'s verifier accepts.
4. **A7, the compile's faithfulness, as a theorem**: that the reverse
   pass computes the expansion and the rows of `U`, `A`, `B` realize the
   terms ([`zk-pads.md`](zk-pads.md) §4.2–§4.4, §13.4); tested by the
   differential (O9), its formal proof not written.
5. **The sub-protocols cited in §3.6**: the chain's per-layer soundness
   ([`keccak-gkr.tex`](keccak-gkr.tex) §8), the query consumer, the
   steering and the selectors, each argued in its own doc, none
   re-proved here.
6. **The tree induction and the application's rows.** §2.2 and §3.10, and
   [`business-logic.md`](business-logic.md) §10, are arguments on paper,
   none of it machine-checked. The flags and the application are tested
   (`morps-snark/tests/fixed_point.rs`, `morps-snark/tests/app.rs`);
   those tests are evidence, not proof.
7. **The size budget.** §2.2's error grows with the extracted tree, and no
   parameter here bounds it.
