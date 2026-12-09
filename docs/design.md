# MORPS

**Status:** design rationale, the roof: what the system is, how the crates
and documents fit, the vocabulary the rest of `docs/` assumes, and the
contracts between layers. Not a spec: every claim here is owned by a
document linked from it.

MORPS (Minimal Overhead Recursive Proof System) proves batches of
Keccak-f[1600] permutations — and, through them, SHA3-256 hashes — with a
GKR-style chain of sumchecks over $$\mathbb{F}_{2^{128}}$$, commits the
witness bits with a zero-knowledge Ligero polynomial commitment, and is
built so that its own verifier is *derived as data* and run by an
interpreter: the shape recursion needs. A proof verifies its children's
proofs inside itself, each under the artifact it is given.

## 1. The layers

Each crate, its entry points and the doc that owns each area are
[`code-map.md`](code-map.md) §1 and §3.

**Hash.** One Keccak-f[1600] duplex sponge serves the Fiat–Shamir
transcript, Merkle trees and grinding. Fresh-sponge digests are SHA3-256
of their payload; the transcript is the same sponge with its framing in
lane 16, so a recursive verifier arithmetizes one permutation. Protocol
message tags occupy `0x04..=0x0F` and `0x30..=0x3F`
(`morps_core::channel::Tag`); the fresh-sponge domains are `0x10..=0x2F`
(`morps_hash::domain`).

**Field and engines.** `morps-field` is $$\mathbb{F}_{2^{128}}$$ in the
polynomial basis modulo $$x^{128}+x^7+x^2+x+1$$ (`F128`). `morps-core` holds the transcript, the
two Fiat–Shamir handles and the message registry
([`transcript.md`](transcript.md)) and the packed-bit MLE toolkit;
`morps-sumcheck` holds the engines: the product sumcheck (`sumcheck`), the fold that telescopes
matrix-MLE claims (`fold`, with several folds on one round schedule),
the level lincheck (`linrows`) and the Hadamard sumcheck a parent runs
over a child verifier (`hadamard`). The kernels under every engine (the
round updates, the product and fold loops, the binary tricks, the
streamed backend) are [`sumcheck-kernels.md`](sumcheck-kernels.md).
Every engine has one prover against a
`Prover<S: Sinks>` and one verifier generic over the value domain behind
a `Verifier<'r, D: Domain>`, which is how the same verifier code runs
natively, padded for zero knowledge, or recorded into a tape.

**Statement.** `morps-iop` proves $$2^\nu$$ permutations as 25 chained
sumchecks — an output layer, 23 interior χ layers, a witness layer —
each χ layer's prover opening with one trit phase over its bit tables
(`morps_iop::keccak::prover::trit`). Every layer below the output layer
defers its terminal as a claim about the round map `m`, and the chain
folds those claims itself ([`keccak-gkr.tex`](keccak-gkr.tex)). The
selector level statement (`morps_iop::keccak::region`, driven by
`morps_snark::recursion::selector`) asserts that the committed witness is one
Keccak table, reads every hash's message as `X ⊕ Shift(Y)` and batches
the consumers' claims on its tiles into the chain
([`selector-level.md`](selector-level.md)).

**Commitment.** `morps-pcs` is a linear-query PCS: commit bits, open a
batch of constraints reduced by the caller's own lincheck. One Ligero
protocol at two modes, `Pcs<Plain>` and `Pcs<Hiding>`, the mode a marker
at the construction boundary that the protocol never sees. The code is
the LCH additive NTT, `morps_ntt::AdditiveNttF128` (re-exported as
`code::AdditiveNtt`); the Merkle hash is the sponge above. The hiding opening adds fixed
zero-valued mask rows with $$\mathbb{F}_2$$-valued weights and closes the
ring-switch residual with the twist identity; a field-linear row's slots
are **field cells**, read whole; its rounds carry on over the columns, so
the terminal is one product $$\tilde\mu(\xi)\,\tilde u(\xi)$$ with
$$\tilde\mu(\xi)$$ arithmetic in the verifier's domain
([`zk-lincheck.md`](zk-lincheck.md)). The constraint evaluator
(`morps_core::cs::evaluate`, not a PCS) evaluates a batch directly
on the cells: the tests' oracle and the driver's honesty check.

**Matrices.** Every fixed matrix the verifier consumes — the encoding,
the round map, the unpack, a child verifier's views — is a CART file
([`cart-format.md`](cart-format.md)): matrix data and content hashes,
nothing else. A matrix-consuming leaf declares the matrix it closes
over, and the recorder interns its hash into the artifact's matrix
table.

**Verifier as data.** Running a verifier over the recording domain
produces a *tape*: the schedule of reads, squeezes and leaf calls, and the
expression graph of every check. Encoded (magic `MORPSA20` for a padded level
or a tape with no level part, `MORPSC20` for a clear level) it is the
verifier, and its hash is the verifier key the transcript absorbs. The
Rust interpreter (`morps_core::interp`), the decider (`morps-decider`,
which resolves the matrix table against CART files and decides a level's
proof from the artifact and the `MORPSP01` proof file alone) and the
Python interpreter (`python/morpsa`) execute the same bytes. Leaves —
the primitives a tape calls out to — are declared per crate in a public
`leaf` module.

**Recursion.** A level is one proof over one commitment, transcript and
opening (`morps_snark::recursion::proof`). Its consumers — the query check, the
path steering and the SC consumer — check its children's openings,
Merkle paths and verifiers against the committed table, and matrix
evaluations are never computed by a verifier: they are deferred, folded
from child to parent as one claim per matrix, and decided once from files
([`matrix-folding.md`](matrix-folding.md)). The verifier key and a state
are each proof's public input; a proof under the artifact `S` verifies a
child proved under `S`, or a dummy, and `S₂` verifies two
([`recursion.md`](recursion.md)). The level driver is
`morps-snark/src/`, generic over the mode
(`morps_artifact::mode::PadMode`) and over the PCS (`morps_core::cs::Pcs`
of the mode's marker, `pcs-interface.md` §1.1): a recursive proof is
`Pads` over Ligero's `Pcs<Hiding>`; the clear mode `Clear`, over which
nothing recurses, opens over `Pcs<Plain>`.

## 3. Vocabulary

Names the documents and the code share. Where the code has two words for
one thing, the preferred one is first; where one word means two things,
both are listed.

**Sizes.**
- **ν** (`nu`) — log₂ of the number of instances, or of an MLE's domain:
  the number of sumcheck variables. The PCS crate says `m` for log₂ of
  the *witness bits* and `k` for variables folded per step;
  `m − morps_field::LOG_PACKING` is then log₂ of the packed `F128`
  count (`morps-pcs/src/shape.rs`).
- **ℓ** (`ell`) — the trit-phase depth of a χ layer: how many instance
  variables its one trit phase binds. Also the lane-round count of
  `morps_sumcheck::stream::StreamPair`: how many rounds run before its phase
  switch ([`sumcheck-kernels.md`](sumcheck-kernels.md) §5, §7).
- **F128**, $$\mathbb{F}_{2^{128}}$$ — the field of challenges and claims.
  **F₂** — the bit field the witness lives in.
- **packing** — 128 bits a committed cell, read in the basis $$x^u$$ of
  $$L = \mathbb{F}_{2^{128}}$$ (`morps_field::{LOG_PACKING = 7, PACKING = 128}`;
  [`packing-field.md`](packing-field.md)).
- **`K`** — a level's arity: the children it verifies, all of its own
  shape ([`recursion.md`](recursion.md) §10).

**Structure.**
- **`P`-row** / **`L`-row** — the committed matrix's two row alphabets.
  A `P`-row's symbols are `w` bits and carry the packed bit witness; an
  `L`-row's are 128 bits and its cells are field-valued — pads, `z`
  cells, the free cells. `L`-rows come after the `P`-rows. No bit-weighted
  species may carry weight on an `L`-row; a field cell may sit in
  either ([`pcs-interface.md`](pcs-interface.md)).
- **layer** — one Keccak round's χ in the chain (24, plus the witness
  layer). Not a software layer.
- **level** — in wire strings only (the `level.*` leaf ids and labels,
  `level.system`; no Rust name: the artifact is `Artifact`, the proof a
  `ProofFile` and the driver `morps_snark::{prove, verify}`): a proof, its artifact or its shape, by
  context; prose says which. With an adjective, a Merkle *tree level*.
- **round** — one sumcheck round; also one of Keccak's 24 rounds, always
  qualified.
- **phase** — the trit phase of a χ layer (exactly one a layer,
  `morps_iop::keccak::prover::trit`); also a transcript phase (`PhaseCursor`),
  a lookup-encode sub-protocol, and `StreamPair`'s lane and dense
  phases.
- **chain** — the 25 sumchecks of the Keccak statement and its
  accumulation.
- **region** — a class of bit positions in the committed grid
  (`morps_core::cs::regions`); **class** — the same partition seen from the
  statement (`morps_iop::keccak::classes`: `PATH_NODES`, `LEAVES`,
  `TRANSCRIPT`); **tile** — a named piece of the `Hashes` or `Preimages`
  table that a consumer claims (`morps_iop::keccak::region::layout::TileSpec`, named by `Reads`).
- **`Aux`** — the committed cells of a child's verifier.

**Verifier as data.**
- **tape** — the recorded verifier: events, nodes, calls, checks,
  outputs, matrix table. **trace** — the recording that produces it
  (`morps_core::trace`; not the field trace $$\mathrm{Tr}$$ of the PCS).
- **event** — read / squeeze / call / bind. **node** — one expression in
  the graph. **check** — a node that must be zero.
- **leaf** — a registered primitive the tape calls out to
  (`morps_core::sym::Leaf`, ids like `level.matrix_mle`, `pcs.row_mle`); a
  precomputation the verifier evaluates directly is a formula, the tape's
  own nodes (`morps_core::sym::Formula`).
  Not a Merkle leaf, and not `morps_iop::keccak::msg::WitnessLeaf`.
- **artifact** — the encoded tape plus its level part
  (`morps_core::artifact`, `morps_artifact::artifact::Artifact`). A CART
  *file* is also an artifact; qualify.
- **decider** — the interpreter that resolves the matrix table against
  CART files and ends the recursion.

**Claims.**
- **claim** — an asserted evaluation $$\widetilde f(r) = v$$ in flight
  between engines. A claim on a matrix is a `morps_core::claim::MatClaim`;
  the PCS states one as a `morps_pcs::Constraint`; an **opening** is the
  PCS proof of a batch of them.
- **deferred evaluation** — a matrix's MLE, or a vector's contraction,
  that no verifier computes: a leaf output that becomes an accumulator
  claim ([`transcript.md`](transcript.md) rule 3).
- **owed claim** — a claim a parent takes over from the child it
  verified ([`recursion.md`](recursion.md) §4).
- **residual** — what the lincheck leaves for the ring switch.
- **field cell** — a cell a constraint reads as one whole field element
  at a plain coefficient (`morps_pcs::CellShape::Field`), absent from the
  bit machinery.
- **species** — a kind of constraint the opening's terminal treats
  differently: the rank-1 tensor, the mask constraints' patterns,
  bit-weighted sparse cells, field cells, field tensors. Not a type.
- **fold** — telescoping several matrix-MLE claims into one
  (`morps_sumcheck::fold`); **lincheck** — the level's linear check
  (`morps_sumcheck::linrows`); **lookup-encode** — the sumcheck that
  arithmetizes the PCS's own encoding (`morps_iop::lookup_encode`).

**Modes.**
- The non-zk side is `Plain` (sinks) and `Native` (domain); a padded
  level's prover is the `Padding` sink, its verifier the compiled tape
  interpreted in the padded meaning (`interp::run_proof`). A level's mode
  is a type, `morps_artifact::mode::PadMode`: `Pads` (one pad per sent
  element, opened over `Pcs<Hiding>`), or `Clear`, the same level at
  zero pads, opened over `Pcs<Plain>` ([`zk-pads.md`](zk-pads.md) §8).
  Every protocol runs in its textbook form; the pads are the level's.
  **sink** — where a prover's messages go; **domain** — the value type a
  verifier computes over (native, padded, recording).
- **`Plain`** names two unrelated things: the PCS mode
  `morps_artifact::mode::Plain` (the empty mask region) and the clear
  sinks `morps_core::sym::Plain`. Every opening sends through
  `sym::Plain`, whichever PCS mode it holds
  ([`pcs-interface.md`](pcs-interface.md) §1.1). **`Padded`** is the value
  domain `morps_core::sym::Padded`, the padded meaning; the level's modes
  are `Pads` and `Clear`.
- **pad** — a committed uniform element added to a sent element at
  coefficient one, `x = v + m`; the prover draws them in transcript
  order through `sym::PadCursor`; **mask row** — a fixed zero-valued row
  of the zk opening.

**Bit order.** One convention: *LSB-first* — slot $$k$$ of a point
vector is bit $$k$$ of the table index (bit 0 = adjacent entries; the
instance bits are the last coordinates). One eq table,
`morps_field::eq_table`, built one way everywhere: the engines, the
Keccak statement, the Python leaves, the eq table formula, the PCS, CART
matrices and the decider. Binding order is a separate, per-engine fact
that moves only where a challenge lands: a run of round challenges is a
`morps_core::mle::Bound` — a schedule, not a point — and becomes one only
through `into_point_top_first` or `into_point_low_first`. Which engine
binds which way is [`sumcheck-kernels.md`](sumcheck-kernels.md) §1. Byte
order (little-endian lanes, little-endian `F128` on the wire) is
uniform.

**Transcript.** The handles, the phases, `Statement` and the tag
registry are [`transcript.md`](transcript.md).

## 4. Boundary contracts

Every crossing between two layers is a contract with three parts: the
spec that states it, the code that is its source of truth, and the test
that pins the two together.

| crossing (producer → consumer) | what crosses | spec | code source of truth | pin |
| --- | --- | --- | --- | --- |
| matrix file → any consumer (decider, catalog tests, PCS encoder) | `morps_cart::Artifact` bytes | [`cart-format.md`](cart-format.md) (doc wins) | `morps-cart/src/format/{write,read}.rs` | morps-cart/tests: `file_io.rs` (`a_matrix_survives_the_round_trip_through_a_file`), `roundtrip.rs` (`an_affine_row_group_is_the_matrix_it_describes`, `the_file_is_deterministic_and_self_describing`), `digest.rs` (`an_independent_sha3_agrees`) |
| recorded verifier → interpreters (Rust `interp`, decider, `python/morpsa`) | artifact bytes, magic `MORPSA20` for a padded level or a tape with no level part (`morps_core::artifact::MAGIC`), `MORPSC20` for a clear level (`morps_core::artifact::CLEAR_MAGIC`), a level's by `morps_artifact::mode::PadMode::MAGIC` | [`verifier-artifact-format.md`](verifier-artifact-format.md) (doc wins) | `morps_core::artifact::{encode, decode, hash}` | the two-decider agreement (`morps-snark/examples/emit_decider_proofs.rs` → `python/morpsa/agree.py`, `test_decider.py`); `morps-iop/tests/interp_differential.rs` (`chain_verdicts_match_native`, `the_proof_binds_the_artifact_it_was_proven_against`) |
| leaf ids: supplier crates → any tape reader | the 6 registered ids: `core.linear_map`, `level.matrix_mle`, `level.coeff_mle`, `level.sent_mle`, `keccak.fixed_contract`, `pcs.row_mle` | `verifier-artifact-format.md` §7 | the `KINDS` of `morps_core::leaf`, `morps_artifact::leaf`, `morps_iop::keccak::leaf` (joined by `morps_snark::recursion::leaf_table`) | `morps-iop/tests/leaf_registry.rs` (`the_registry_table_equals_the_code`) |
| leaf semantics (function, params, input order) | one call per id | `verifier-artifact-format.md` §7 | the `Leaf` impls: `morps_core::sym::LinearMap`, `morps_sumcheck::accumulate::MatrixMleLeaf`, `morps_core::leaf::{CoeffMle, SentMle}`, `morps_iop::keccak::region::fixed::FixedLeaf`, and `morps_artifact::leaf::RowMle` | `python/morpsa/leaves.py` implements all six; `python/morpsa/agree.py` holds them to the Rust decider on the honest proofs and a sample of tampered ones |
| protocol message tags: every prover → the transcript | which byte names which kind, and its arity | [`hash-function.md`](hash-function.md) §5 | `morps_core::channel::Tag` (the enum is the registry); each kind a `message!` struct beside its protocol | `morps-snark/tests/tag_registry.rs` (`the_doc_table_equals_the_code_registry`, `from_u8_accepts_exactly_the_registered_bytes`) |
| the protocol tag range: framing and `artifact::decode` → the Python mirror | which bytes may frame a message: `0x04..=0x0F ∪ 0x30..=0x3F` | `verifier-artifact-format.md` §3, `hash-function.md` §5 | `Tag::is_protocol_tag`; `python/morpsa/sponge.py` (`is_protocol_tag`) | `tag_registry.rs` (`is_protocol_tag_is_exactly_the_documented_ranges`) and the fixtures differential |
| transcript framing and challenges: `Transcript` → `Sponge` | lane-16 framing, squeeze-time padding | `hash-function.md` §4 | `morps_hash::Sponge`, `morps_core::transcript::Transcript` | `padded_duplex_challenges_are_sha3` (`morps-core/src/transcript.rs`); `python/morpsa/test_kats.py` (`test_transcript_kats`) |
| fresh-sponge domains: Merkle, artifact hash → `Sponge` | domain tag ‖ payload = SHA3-256 | `hash-function.md` §5 | `morps_hash::domain` | `fresh_sponge_hashes_are_fips202`, `permutation_kat` (`morps-hash/src/lib.rs`); `test_fresh_sponge_hash_format` (python) |
| statement → PCS claim | `Constraint`, the `Grid`, 128 slot weights a cell, the batch order | [`pcs-interface.md`](pcs-interface.md) | `morps_pcs::{Constraint, LinearClaim}`, `morps_pcs::zk::Grid`, `morps_pcs::shape::Shape` | the tests `pcs-interface.md` names (`zk_point_evaluation`, `residual_port.rs`, …) |
| PCS, CART → `morps-ntt` (the code) | `AdditiveNttF128` (re-exported as `code::AdditiveNtt`): one transform on two named domains (`standard`, `standard_coset`); `basis::Matrix`, the same matrix by its basis tables, for the CART `Ntt` builtin; no protocol and no hash | `morps-ntt`'s crate doc | `morps-pcs/src/lib.rs` (`pub mod code`), `morps-cart/src/ntt.rs`, `morps-ntt` | `encoding_matches_the_committed_codeword` (`morps_iop::lookup_encode`), `the_transform_matches_the_entry_formula` (`morps_ntt::basis`) |
| Keccak point layout: statement ↔ leaves, PCS, CART | (instance, y, x, z) ↔ point slots, `STATE_VARS = 12` | [`keccak-gkr.tex`](keccak-gkr.tex) §3 | `morps_iop::keccak::layout::{point, split, chi_point, witness_point, chi_position}` | the two-decider agreement: `python/morpsa/leaves.py` reimplements the layout and the decider holds it to the Rust tape |
| child → parent: a child's verifier, opening and accumulator | the child's system in its padded meaning (`V` and `R`, `padded::views` under the artifact's marks), its tiles and its owed claims | [`recursion.md`](recursion.md) | `morps_snark::wiring::padded`, `morps_snark::recursion::{sc, consumer, owed}` | `morps-snark/tests/sc_consumer.rs`, `fixed_point.rs` (tampers on committed cells, point cells and joined claims) |
| engines ↔ value domains | one verifier body over `Native`, `Padded` or the recording domain; one prover over `Plain` or `Padding`, reached only through the handles | [`transcript.md`](transcript.md) §4, [`zk-pads.md`](zk-pads.md) §7 | `morps_core::channel::{Prover, Verifier}` over `morps_core::sym::{Sinks, Domain}` | `morps-core/tests/no_bare_transcript.rs`; `morps-iop/tests/interp_differential.rs` (`chain_verdicts_match_native`); `the_compiled_verdict_is_the_textbook_one_padded` (`morps-snark/src/pads/tests.rs`) |
| fold prover interface: matrix owner → fold engine | the two applies | `matrix-folding.md` §6 | `morps_sumcheck::matrix::FoldMatrixProver` | `differential_against_direct_mle`, `prover_and_verifier_agree_on_the_point` (`morps-sumcheck/src/fold/tests.rs`) |

A crossing is specified only when all three cells are filled; a pin
marked **partial** is a known gap. The gate runs locally before a branch
merges (`CONTRIBUTING.md`, "The gate"): the release suite, the same suite
in debug, rustdoc with broken intra-doc links denied, the Python
differential, and a clippy ratchet.

## 5. Reading further

The index [`README.md`](README.md) lists every document with its role.
The root `README.md` has the crate graph and build notes;
`CONTRIBUTING.md` the conventions, including the rule that a fact lives
in one place.
