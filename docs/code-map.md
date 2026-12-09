# Code map

**Status:** map of the Rust workspace, for whoever changes it: per crate
the file to open first, the public entry points and what never goes there;
the data path; each area's files, types, constants, pins and owning doc;
recipes for common changes. It names and does not explain: reasons are in
the docs it links. Formats are
named by their constants, not their values; `git grep -n` any name.
The rules every change obeys are [`../AGENTS.md`](../AGENTS.md).

## 1. Crates

Bottom up; the edges and what they guarantee are
[`module-hierarchy.md`](module-hierarchy.md) §1.

| crate | open this file first | public entry points | what never goes here |
| --- | --- | --- | --- |
| `morps-field` | `morps-field/src/lib.rs` | `F128`, `ZipEq` (`zip_eq`), `eq_table`, `split_eq::SplitEq` | anything but the field and its kernels |
| `morps-hash` | `morps-hash/src/lib.rs` | `Sponge`, `merkle`, `grind`, `prg::ProverSeed`, `domain` | a second permutation or sponge; big-endian code |
| `morps-ntt` | `morps-ntt/src/basis.rs` | `basis` (what a verifier reads), `transform` (what the PCS commits under) | a second NTT anywhere in the workspace |
| `morps-cart` | `morps-cart/src/lib.rs` | `Builder`, `Artifact::parse`, `store::MatrixStore`, `affine::eval`, the `cart` binary | what a matrix means: catalogs live in each owner's `cart` module |
| `morps-core` | `morps-core/src/channel.rs` | `channel::{Prover, Verifier, Tag}`, `sym::{Domain, Sinks, Fixed, Leaf}`, `trace`, `artifact`, `interp`, `query`, `cs::Pcs`, `testing::tamper` | a statement, a pad, IO |
| `morps-sumcheck` | `morps-sumcheck/src/lib.rs` | `fold`, `linrows`, `sumcheck`, `stream`, `hadamard`, `matrix`, `accumulate` | zero knowledge, a PCS type, a mode branch |
| `morps-artifact` | `morps-artifact/src/artifact.rs` | `Artifact::<M>::{decode, decode_hashed}`, `mode::{Pads, Clear, PadMode}`, `family::{Manifest, RoleId}`, `calls`, `file::ProofFile`, `security` | proving code |
| `morps-pcs` | `morps-pcs/src/zk.rs` | `zk::Pcs<M>` (`Pcs::build`), `shape`, `geometry::PcsShape`, `testing::{tamper, pcs}` | a statement; a `shape` search outside the finder |
| `morps-iop` | `morps-iop/src/keccak.rs` | `keccak::{chain, prover, region}`, `lookup_encode::{query, steering, cols}`, `keccak::leaf` | a PCS type; a pad, a blinder or a mode (`AGENTS.md` §3) |
| `morps-snark` | `morps-snark/src/lib.rs` | `prove`, `verify`, `record`, `CompiledShape`, `system`, `wiring`, `artifact::{emit, audit}`, `recursion` | IO outside `recursion::cache`; a second prover for a mode |
| `morps-snark::recursion` | `morps-snark/src/recursion/setup.rs` | `setup::{FamilySetup, ProverSetup, VerifierSetup, Key, ChainProof}`, `cache::keygen`, `finder`, `app` | a search outside `finder`; a re-verify of a child in release |
| `morps-decider` | `morps-decider/src/run.rs` | `Dir::read`, `Decider::{new, admit, admit_family, admit_dir, decide}` | a `morps-iop` or `morps-snark` dependency (dev only) |
| `morps` | `morps/src/lib.rs` | `app` (an application's authoring layer and `Rows`; a row reads a network parameter through `Cs::param`, `Atom::Param`), `Family`, `Group`, `Search`, `KeyDir`, `Setup` (a family's setup, every prover and the verifier a view of it), `Params` (a network's parameters, bound in each prover and the verifier), `Prover<K, M>`, `Verifier`, `Mode`, `Error`; `testing::{holds, fill_selector, Unproved, Forged}` | IO, a clock, randomness of its own; protocol code |
| `morps-bench` | `morps-bench/src/lib.rs` | `main` (a bench binary's `main` over its `Workload`s), `Workload`, `Plan`, `Role`, `Case`, `Stage`; `generic::WORKLOADS` (`S`, `S₂`, `{A, P}` without an application); `page` (the same bench for a browser page: `cells`, `cell`, `report`); the binary `morps-bench` (README.md, "Bench"); `morps-bench/wasm`, the page, a workspace of its own | prover or verifier code; an application's workloads; a pin |
| `python/morpsa` | `python/README.md` | the second decider | a format change Rust does not make in the same PR |

## 2. Data path, end to end

1. **Keygen**: `recursion::cache::keygen_family` (or `cache::keygen`, a family of one) reloads the key directory or runs `recursion::finder::keygen_family` (each role a `finder::RoleSpec` behind `finder::Role`, gathered in a `finder::FamilySpec` at its one count of network parameters, `FamilySpec::of_params`; the family built at a declared shape, `finder::build_family`; searched, `finder::find_family`, `find_case`; each candidate `finder::step` over a list of groups, `finder::Group`) → `finder::FamilyKey`, or `setup::Key<K>` at one role.
2. **Files**: `cache::kept` → `cache::Files` (a directory under `cache::DIRECTORY_MAGIC`: `S` under its hash, its CART files, the prover key `prover_key::name`); `cache::write`/`read` do the IO.
3. **Setup**: `ProverSetup::{new, over, from_key}`, or a role of a family `ProverSetup::{of_family, over_family}` (load, assemble in three passes over the roles, construct: [`setup-phase.md`](setup-phase.md) §3.9, [`family-setup.md`](family-setup.md) §6), each role's prover key read by `prover_key`, `V` and `R` read from the SC file; `VerifierSetup::{new, of_family}` for the native verifier.
4. **Prove**: `ProverSetup::{prove, prove_step_file}` → `ChainProof<K>`; inside, `recursion::proof::{prove_proof, deployed_statement}` over `morps_snark::prove` (`pads/prove.rs`) with the `RegionStatement` statement.
5. **Proof file**: `ChainProof::file` / `prove_step_file` → `morps_artifact::file::ProofFile::write`, under `file::MAGIC`.
6. **Decide**: `morps_decider::Dir::read` → `MatrixStore::from_files` → `Decider::admit`/`admit_dir` → `Decider::decide`; natively `VerifierSetup::verify`.
7. **Library**: `morps::Prover::<K, M>::new(&KeyDir, role, label, &Params)` / `morps::Verifier::new(&KeyDir, label, &Params)` wrap 3–6 over `KeyDir::decode` (`docs/public-api.md`), at a network's parameters (`docs/network-parameters.md` §4.3).

Owner: [`setup-phase.md`](setup-phase.md) §3, [`recursion.md`](recursion.md) §9, [`proof-format.md`](proof-format.md) §3.6–§3.7.

## 3. Areas

### 3.1 The tape (`morps-core`)

- *Files:* `morps-core/src/{trace, artifact, interp, query, absorb, wire, audit, relate, expanded, leaf, sym, channel}.rs`.
- *Key types:* `trace::{Tape, Dag, Node, Event, Relation, LeafCall}`, `artifact::{Hashed, TapeArtifact, Canonical}`, `query::{QuerySet, Target, Opening, check, admit}`, `interp::{Instance, Queries, ProofWalk}`, `leaf::{LeafKind, LeafTable, Role}`.
- *Constants:* `artifact::{MAGIC, CLEAR_MAGIC, RETIRED}`; `channel::Tag`.
- *Pinned by:* `morps-iop/tests/{artifact_kat, interp_differential, trace_determinism, degree_audit}.rs`, `morps-decider/tests/artifact_tape.rs`, `morps-pcs/tests/trace_determinism.rs`, `morps-core/tests/{no_bare_transcript, constant_sites}.rs`.
- *Doc:* [`verifier-artifact-format.md`](verifier-artifact-format.md) §2–§9; [`tape-dag.md`](tape-dag.md); [`verifier-artifact.md`](verifier-artifact.md) §3–§5; [`transcript.md`](transcript.md) §4–§6; [`hash-function.md`](hash-function.md) §3–§5 (the sponge and the framing).
- *Also in:* `python/morpsa/{artifact, interp, query, sponge}.py`.

### 3.2 Artifact formats and admission (`morps-artifact`)

- *Files:* `morps-artifact/src/{artifact.rs, artifact/pads.rs, calls.rs, family.rs, file.rs, leaf.rs, mode.rs, security.rs}`; the writer is `morps_snark::artifact::{emit, audit}`.
- *Key types:* `artifact::{Rule, ArtifactError, Geometry, Application, Group, Content}`, `family::Manifest`, `mode::{Plain, Hiding}`, `file::{Header, FileShape, Opened}`, `calls::{Call, Answers}`.
- *Constants:* `file::MAGIC`; `security::{Target, DEFAULT_ETA}`; the level part's rules `Rule::{L1, L9, L10, L11, L12, L13, Truncated}`, tape refusals `Rule::Tape`.
- *Pinned by:* `morps_snark::testing::admission` (negative cases), `morps-artifact/src/leaf.rs` (`expect!`), `morps-snark/tests/proof_format/`, `python/morpsa/run_fixtures.py`.
- *Doc:* [`verifier-artifact-format.md`](verifier-artifact-format.md) §10–§13 (§11 the rules and admission); [`family-key.md`](family-key.md) (the family); [`proof-format.md`](proof-format.md); [`zk-pads.md`](zk-pads.md) §9.
- *Also in:* `python/morpsa/{artifact, family, proof, pcs}.py`.

### 3.3 CART matrices (`morps-cart`)

- *Files:* `morps-cart/src/{node, matrix, canon, factored, builtin, ntt, affine, store}.rs`, `format/{types, read, write, validate}.rs`.
- *Key types:* `Matrix`, `CartFile`, `MatrixId`, `Factored`, `AffineMle`, `AdditiveNtt`, `AlignedBytes`.
- *Constants:* `format::types::VERSION_MAJOR`, the section tags and kind constants beside it; catalogs `morps_pcs::testing`, `morps_iop::keccak::cart` (`KECCAK_M`, `KECCAK_M_HASH`), `morps_snark::recursion::cart`.
- *Pinned by:* `morps-cart/tests/{digest, canonical, kinds, rejects, affine, frobenius, slice_path, file_io}.rs`; `morps-iop/tests/keccak_map.rs`; `morps-snark/src/recursion/cart.rs`; `morps-snark/tests/{selector_cart, merkle_matrices, cart_slice_path}.rs`.
- *Doc:* [`cart-format.md`](cart-format.md) (doc wins); [`matrix-catalog.md`](matrix-catalog.md); [`affine-walk.md`](affine-walk.md).
- *Also in:* `python/morpsa/cart.py`.

### 3.4 Sumcheck engines (`morps-sumcheck`)

- *Files:* `morps-sumcheck/src/{fold/, linrows.rs, sumcheck.rs, stream.rs, hadamard.rs, eqmat.rs, matrix/, accumulate.rs}`; the round walkers are `morps_core::channel::Sink::sum_rounds` and `morps_core::sym::Source::sum_rounds` (and `eq_rounds`, `phased_sum_rounds`), round updates `morps_core::round`, eq tables `morps_core::mle::eq_table_in`, χ kernels `morps_iop::keccak::prover`.
- *Key types:* `morps_core::claim::MatClaim`, `matrix::{FoldMatrixProver, ClosedMle, WeightedRows}`, `sumcheck::PairSource`.
- *Pinned by:* `morps-sumcheck/src/fold/tests.rs`; the level pins in `morps-snark/tests/wire_stability.rs`.
- *Doc:* [`sumcheck-kernels.md`](sumcheck-kernels.md) (§9 a new sumcheck); [`matrix-folding.md`](matrix-folding.md); [`prover-cost.md`](prover-cost.md).

### 3.5 The PCS (`morps-pcs`)

- *Files:* `morps-pcs/src/{zk.rs, shape.rs, geometry.rs, mode.rs, msg.rs, testing.rs}`, `ligero/{commit, layout, constraints, fast, mu, twist}.rs`, `ligero/protocol/`.
- *Key types:* `ZkShape`, `ZkProverData`; the opening's leaves are `morps_artifact::leaf`, its pricing `morps_artifact::security`.
- *Pinned by:* `morps-pcs/src/{zk/tests.rs, ligero/protocol/tests.rs, ligero/commit/tests.rs}`, `morps-pcs/tests/mode_stays_at_the_boundary.rs`, `morps-snark/tests/{opening_layout, deployed_rate}.rs`.
- *Doc:* [`pcs-interface.md`](pcs-interface.md); [`zk-lincheck.md`](zk-lincheck.md); [`packing-field.md`](packing-field.md); [`query-sets.md`](query-sets.md); [`pcs-verifier-artifact.md`](pcs-verifier-artifact.md).
- *Also in:* `python/morpsa/leaves.py` (`RowMle`, the `pcs.row_mle` leaf).

### 3.6 Keccak chain, region, lookup-encode (`morps-iop`)

- *Files:* `morps-iop/src/keccak/` (`chain`, `prover`, `layout`, `dense`, `witness`, `sponge`, `live`, `map`, `cart`, `leaf`, `msg`, `region/`), `morps-iop/src/lookup_encode/`.
- *Key types:* `keccak::{State, Lane}`, `dense::DenseLayout`, `region::layout::HashLayout`, `region::Accessor`, `live::Live`, `lookup_encode::OpeningStatement`.
- *Pinned by:* `morps-iop/tests/{chain_reduction, layer_reduction, witness_layer, select_chain, statement, wire_stability, leaf_registry, keccak_map, map_column_weight}.rs`.
- *Doc:* [`keccak-gkr.tex`](keccak-gkr.tex); [`hash-layout.md`](hash-layout.md); [`selector-level.md`](selector-level.md); [`additive-encode-mle.md`](additive-encode-mle.md).

### 3.7 Level driver, compiled system, wiring (`morps-snark`)

- *Files:* `morps-snark/src/{pads/, system.rs, system/compile/{graph, pass, program}.rs, wiring/padded/{pass, plan, placement, views, app}.rs, statement.rs, hosting.rs, walk.rs, input.rs}`.
- *Key types:* `statement::{Statement, StatementProver, StatementHost}`, `pads::{Layout, CompiledShape, LevelShape, Derived, Suspended, Prior, ProofContext}`, `system::compile::Compiled`, `system::{Stack, ULayout}`, `wiring::padded::{Plan, PBlock, Placement, Views, AppRows}`.
- *Pinned by:* `morps-snark/tests/{system_compile, wire_stability, aux_witness, degree_audit}.rs` and the unit tests beside each module.
- *Doc:* [`zk-pads.md`](zk-pads.md) (§4 compile, §5 system); [`recursion.md`](recursion.md) §2; [`lowering.md`](lowering.md).

### 3.8 Recursion (`morps-snark::recursion`)

- *Files:* `morps-snark/src/recursion/` (`setup`, `cache`, `prover_key`, `finder`, `case`, `honest`, `lower`, `consumer`, `selector`, `sc`, `owed`, `proof`, `app/`; `chain.rs` the test harness); `recursion::leaf_table` joins every crate's leaf kinds.
- *Key types:* `cache::{Files, Family, LoadError}`, `prover_key::KeyRefusal`, `consumer::ScConsumer`, `lower::Lowered`, `case::CaseShape`, `honest::Child`; inside the setups `cache::{Decoded, Objects}` and `setup::GroupSide`.
- *Constants:* `prover_key::MAGIC` (private), `cache::DIRECTORY_MAGIC`.
- *Pinned by:* `morps-snark/tests/fixed_point.rs` (`s_proofs_are_pinned`, `s_census_is_pinned`, `s2_census_is_pinned`, `a_family_of_two_modes_loads_and_proves_at_every_role`, `the_family_a_p_is_found_and_its_setups_load_every_role`, `the_family_a_p_chain_is_proved_and_decided`, `an_application_at_two_groups`), `morps-snark/tests/{prover_memory, sc_consumer, selector_statement, two_to_one, app, dense_packing}.rs`.
- *Doc:* [`recursion.md`](recursion.md); [`setup-phase.md`](setup-phase.md); [`global-circuit.md`](global-circuit.md); [`accumulation-soundness.md`](accumulation-soundness.md).

### 3.9 The decider (`morps-decider`)

- *Files:* `morps-decider/src/{run, leaf, dir, error}.rs`.
- *Key types:* `Admitted`, `Decided`, `Expected`, `State`, `Error`, `leaf::{matrix_mle, Contraction, SparseColumn}`.
- *Pinned by:* `morps-decider/tests/{end_to_end, artifact_tape, linear_map, placement, sparse_mle, store}.rs`.
- *Doc:* [`verifier-artifact-format.md`](verifier-artifact-format.md) §9–§12; [`matrix-folding.md`](matrix-folding.md) §8.
- *Also in:* `python/morpsa/{interp, leaves, loader}.py`; `python/morpsa/agree.py`.

### 3.10 Library, wasm, applications

- *Files:* `morps/src/{lib, app, testing}.rs`, `morps-snark/src/recursion/app/`. wasm is a compile target of `morps`, built by gate step 7; the vector kernels' tests are `all_vector_variants_agree` (`morps-field/src/gf2_128.rs`) and the byte tables' (`morps-core/src/bytetab.rs`).
- *Pinned by:* `morps/tests/{library, app, params}.rs` (`params`: a counter adding `π₀`, one key at two networks); `morps-snark/tests/app.rs`; the synthetic family of a two-role application's shape, `morps-snark/src/recursion/app/synthetic.rs`, at one network parameter, in `morps-snark/tests/{synthetic_family, prover_memory}.rs`.
- *Doc:* [`business-logic.md`](business-logic.md); [`../morps/README.md`](../morps/README.md).

## 4. Recipes

- **Measure a change** (same seed, one thread, a quiet machine, `AGENTS.md` §8; iterate under `--profile check-release`, time under `--release`): `cargo run --release -p morps-snark --example mem_phases score 2 none DIR` is the scoreboard (key bytes by role, library lines, setup and proof cold and warm; its `//!` header lists the modes); the `prover_memory` binary (`morps-snark/tests/prover_memory.rs`, with the synthetic family) holds the peak, which must not grow ([`prover-cost.md`](prover-cost.md) §8); `s_census_is_pinned` and `s2_census_is_pinned` in `fixed_point` the gates, `morps_core::audit` one tape's; `keygen_time` keygen; `morps-bench` (README.md, "Bench") every stage of a family through `morps`, by thread count. A prover change is counted before it is built ([`prover-cost.md`](prover-cost.md)).
- **Add a sumcheck:** the prover over `channel::Sink::sum_rounds`, the verifier over `sym::Source::sum_rounds` (or `eq_rounds`, `phased_sum_rounds`), both with one protocol label; one function each, generic over `Sinks` and `Domain`; its kernel by [`sumcheck-kernels.md`](sumcheck-kernels.md) §9.
- **Add a message:** a `Tag` variant in `morps_core::channel` and its struct by `message!` beside its protocol; `morps-snark/tests/tag_registry.rs`; [`transcript.md`](transcript.md) §5, [`hash-function.md`](hash-function.md) §5.
- **Add a leaf:** a `Leaf` impl (`morps_core::sym::Leaf`) whose `id()` is a literal, in the owning crate's public `leaf` module and its `KINDS` (`recursion::leaf_table` joins them), a decider leaf if it reads a matrix; `morps-iop/tests/leaf_registry.rs`, `python/morpsa/leaves.py`; [`verifier-artifact-format.md`](verifier-artifact-format.md) §7.
- **Change a format:** the tape in `morps_core::artifact` (bump `MAGIC` or `CLEAR_MAGIC`, the old one into `RETIRED`), the level part in `morps_artifact::artifact`, `morps_snark::testing::admission`, Python `artifact.py`/`interp.py` and its KATs; a family rule in `morps_artifact::family`, `Decider::admit_family` and Python `family.py`/`loader.py`; a CART node in `morps-cart/src/{node.rs, format/types.rs, format/validate.rs}` and `python/morpsa/cart.py`; the proof file's `file::MAGIC`. Every byte pin moves; the format's doc wins.
- **Change the prover key:** its codec in `morps-snark/src/recursion/prover_key.rs` (bump its `MAGIC`) and the reader in `setup.rs`; `support::keygen::assert_decoded_proves_as_keygen`, `prover_memory`; [`setup-phase.md`](setup-phase.md) §3.6.
- **Move a pin:** `UPDATE_EXPECT=1` on the pinning test (`CONTRIBUTING.md`, "Pins"), the hand copies by hand (`python/morpsa/{run_fixtures, test_decider}.py`, `KECCAK_M_HASH`), read the `git diff`, and name each pin and why in the commit. Byte pins: `morps-artifact/src/leaf.rs`, `morps-cart/tests/{canonical, digest}.rs`, `morps-decider/tests/artifact_tape.rs`, `morps-iop/tests/{artifact_kat, keccak_map, wire_stability}.rs`, `morps-snark/src/recursion/cart.rs`, `morps-snark/tests/{fixed_point, system_compile, wire_stability}.rs`.
- **Add a refusal test:** `morps_core::testing::tamper`: `record` the honest proof, `sweep` its bytes, `lie_sweep` as the dishonest prover (inside `morps_core::honesty::dishonest`, where `honest_assert!` stands down); the verify closure is the whole verdict; files and trailers by `morps_pcs::testing::tamper` (`CONTRIBUTING.md`, "Negative tests").
- **Where zero knowledge lives:** never in protocol code (`AGENTS.md` §3); in the sinks (`morps_core::sym`), the compile and the system (`morps_snark::system`), the level modes (`morps_artifact::mode`, `morps-snark/src/pads/`) and the opening (`morps_pcs::{zk, ligero}`): [`zk-pads.md`](zk-pads.md), then [`zk-lincheck.md`](zk-lincheck.md).
- **Which doc owns an area:** its *Doc* line in §3; across areas [`transcript.md`](transcript.md) (absorbs, handles, tags), [`prover-cost.md`](prover-cost.md), [`accumulation-soundness.md`](accumulation-soundness.md), and the index [`README.md`](README.md).

## 5. Tests and gates

- **Layout:** one integration binary per crate (`tests/all.rs`, a `mod` line per file); shared helpers `morps-iop/tests/{scratch, support}.rs`, `morps-snark/tests/support/` (`toy.rs`, `keygen.rs`, `chain_file.rs`).
- **Slow binaries (`test = false`), run by name:** `morps-snark` `fixed_point`, `prover_memory`, `synthetic_family`; `morps-hash` `permutation_counts`. `#[ignore = "measurement"]` runs with `--ignored`.
- **Profiles** (root `Cargo.toml`): `check-release` to iterate, `check-asserts` for debug assertions, `--release` for timing.
- **Gate:** steps 0–6 in `CONTRIBUTING.md`, "The gate"; step 0 is `scripts/docs-guard.py`.
- **Python:** `cargo run -p morps-snark --example emit_fixtures --release`, then from `python/`: `python3 -m morpsa.test_kats`, `python3 -m morpsa.run_fixtures` ([`../python/README.md`](../python/README.md)).
