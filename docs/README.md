# MORPS documentation index

**Status:** index of `docs/` and its conventions.

**Reading order.** The root `README.md` (what MORPS is, build and test),
[`code-map.md`](code-map.md) (where the code is), then [`design.md`](design.md), the roof. Then the level:
[`global-circuit.md`](global-circuit.md) (what one level proves),
[`keccak-gkr.tex`](keccak-gkr.tex) (the chain),
[`selector-level.md`](selector-level.md) (the tiles and the selector
pipeline) and [`recursion.md`](recursion.md) (how a level verifies its
children). Then the transcript ([`transcript.md`](transcript.md),
[`hash-function.md`](hash-function.md)), the commitment
([`pcs-interface.md`](pcs-interface.md),
[`packing-field.md`](packing-field.md), and the zero-knowledge pair
[`zk-pads.md`](zk-pads.md) → [`zk-lincheck.md`](zk-lincheck.md)), the
chain's soundness ([`accumulation-soundness.md`](accumulation-soundness.md)),
the prover's kernels under every sumcheck
([`sumcheck-kernels.md`](sumcheck-kernels.md)), and the formats
([`verifier-artifact.md`](verifier-artifact.md),
[`verifier-artifact-format.md`](verifier-artifact-format.md),
[`proof-format.md`](proof-format.md), [`cart-format.md`](cart-format.md)).

## Current documents

| file | role | scope |
| --- | --- | --- |
| [`design.md`](design.md) | design rationale | the roof: the layers, the vocabulary, the boundary contracts |
| [`global-circuit.md`](global-circuit.md) | normative overview | the statement one level proves: tables, sumchecks S2–S18, where each matrix's claims are hosted, the level in transcript order |
| [`recursion.md`](recursion.md) | normative spec | the SC consumer, owed claims and joins, the fold schedule, the accumulator, the key and state, the base case, the fixed point, arity `K`, the opening seam |
| [`keccak-gkr.tex`](keccak-gkr.tex) | normative spec | the Keccak chain: layout, round matrix, layer sumchecks with deferred terminals, the chain's accumulation |
| [`selector-level.md`](selector-level.md) | design | the Keccak level statement: what it proves, the tiles and their consumers, packed-point claims, the pipeline's phases, what leaves, its host |
| [`hash-layout.md`](hash-layout.md) | normative design | the Keccak commitment layout: the lane rule, the instance axis and its classes, the transcript's runs, the tables and the shift, the fixed bytes, the tiles and the accessor, and the committed dense witness `X = G·D + c` |
| [`hash-function.md`](hash-function.md) | normative spec | the one sponge: permutation, the transcript's chain of SHA3-256 calls, message extraction, the transcript's framing, the fresh-sponge format, the Merkle trees, the domain and tag tables, challenges and the grind |
| [`transcript.md`](transcript.md) | normative spec | what a level's transcript absorbs, deferred evaluations, the two handles, fixed values (`Fixed<V>`), the tag registry |
| [`fixed-provenance.md`](fixed-provenance.md) | design record | what `Fixed<V>` does not see (handle mixing, constants, an opening test's lifted batch) and the deferred brand |
| [`matrix-folding.md`](matrix-folding.md) | normative spec | accumulating matrix-MLE claims through the recursion: the fold engine, the level lincheck, the ordering rules, the two applies, the matrix file and decider, the bit order, the host rule |
| [`accumulation-soundness.md`](accumulation-soundness.md) | normative spec | the knowledge-soundness theorem of a tree of proofs: definitions, the per-challenge error, the proof (folds, parallel streams, joins, product non-exploitability, the base case), the zero-knowledge ledger, the assumptions and code facts, the gaps |
| [`prover-cost.md`](prover-cost.md) | normative rules | the prover's data paths: the per-entry budget, counting a feature's passes before building it, one structure per matrix, no cube tables or per-entry maps, invariants once, proving a prover-only change |
| [`sumcheck-kernels.md`](sumcheck-kernels.md) | normative spec | the prover's kernel layer under every sumcheck: the round updates and binding orders, product rounds, folds and eq tables, the binary tricks, the streamed backend, the fold engine's tables, the Keccak χ prover, the PCS opening's passes, which kernel a new sumcheck takes |
| [`matrix-catalog.md`](matrix-catalog.md) | normative spec | the fixed matrices, each as a CART construction with its content hash; retired entries keep their numbers |
| [`cart-format.md`](cart-format.md) | normative spec (doc wins) | the CART matrix file |
| [`verifier-artifact.md`](verifier-artifact.md) | design rationale | why the verifier is data derived from the generic verifier |
| [`verifier-artifact-format.md`](verifier-artifact-format.md) | normative spec (doc wins) | the artifact `MORPSA20` (a padded proof's compiled verifier and its level part, or a tape with no level part) and `MORPSC20` (the clear mode): header, constant pool, nodes, query sets, relations, leaf registry, verifier key, level part |
| [`proof-format.md`](proof-format.md) | normative spec | the `MORPSP01` proof file and the stream the verifier reads |
| [`pcs-interface.md`](pcs-interface.md) | normative spec | the PCS a driver proves over (`morps_core::cs::Pcs`, the trivial PCS) and Ligero's: the box, the claim type, the transcript, the shape and its search, the two modes, the verifier and its leaves, what the prover holds |
| [`packing-field.md`](packing-field.md) | normative spec | the packing basis `x^u` of `L = F_{2^128}` and its trace dual, the two row alphabets, the ring switch's orbit form, where the packing meets the commitment |
| [`zk-lincheck.md`](zk-lincheck.md) | normative spec | the zk opening: the layout and mask region, the mask constraints, the ring switch, the row and column sumchecks, ZK proofs, the conditions D1–D7, `μ̃(ξ)` |
| [`zk-pads.md`](zk-pads.md) | normative spec | zero knowledge by pure pads and a compiled verifier system: the committed objects and layout, the compile step from tape to `p` and `[U;A;B]`, the system's two sumchecks and the opening's constraints, formats, the parent's view of a compiled child, the fixed points' census, closure, zero knowledge and soundness, the open items, the compile's tests |
| [`business-logic.md`](business-logic.md) | design, implemented | state transitions in a proof: the application's rows in the SC zerocheck, stacked transitions, one application hash class and its tiles, the public state and the per-child validity flags, gadgets, one definition of a transition over `app::cs` |
| [`public-api.md`](public-api.md) | design, built | a public interface for MORPS in the crate `morps` (the authoring layer, families of roles as types, keygen to a key directory as bytes, a prover a role, one verifier a family, errors, stability, `testing`) |
| [`setup-phase.md`](setup-phase.md) | design | keygen, setup and prove as three phases of the fixed point `S`: `keygen`, `Key`, `ProverSetup`, the dummy child and a chain's first proof, the verifier's setup, the prover key, one store a process, load / assemble / construct |
| [`setup-memory.md`](setup-memory.md) | proposal | a family's setups and their memory: the account of an application's `A` prover, `P` prover and verifier, one setup a family with per-role views, the setup peak's transients, the key directory's unread files and size, trusting and validating loads, wasm as one more target and `morps-wasm`'s removal, targets and the build plan |
| [`setup-floor.md`](setup-floor.md) | investigation | a two-role family's setup against `S + S₂`: the kept account object by object beside `S₂` with `A`'s application and `S` with `P`'s, every excess byte classified, why each role is above its single-key level, the decider's duplication, the ranked reductions and the floor, setup CPU |
| [`mixed-modes.md`](mixed-modes.md) | proposal | a child of another mode: what a parent reads of a child's mode, the child as mode-free data, zero knowledge and soundness per mode, the two test levels, the build plan and site inventory |
| [`network-parameters.md`](network-parameters.md) | design, built | network parameters as a public input: a family's parameter count, the public item `key ‖ π ‖ σ`, how rows read a parameter, the child's ties that make every proof of a tree share the root's parameters, the decider's and `morps`'s API, the refusals, range and soundness, costs, formats and pins, the tests |
| [`family-key.md`](family-key.md) | proposal | the family: a manifest of artifacts by role and its key, the level part's group list, family admission in the deciders, loading a two-group artifact, the (X)/(Y) decision, build plan and site inventory |
| [`family-setup.md`](family-setup.md) | proposal | stage 3 of the families: how a chain starts from dummies of real roles, the joint fixed point over groups, capacities per group, family keygen and its directory, family prover and verifier setups, the measurement and go/no-go, build plan |
| [`affine-walk.md`](affine-walk.md) | design | an `Affine` node's extension evaluated from its description, the walk recorded once in memory and replayed: registers and barriers, the canonical step order, the reader bounds, the parent's cost model and the measured census |
| [`tape-dag.md`](tape-dag.md) | design, built | the tape as a flat node graph: `Node`, `Dag`, the hash-cons recording and its compaction, how each reader walks it, the canonical form |
| [`refactoring.md`](refactoring.md) | working method | how a cleanup pass is run: survey, collision map, design, small gated PRs, dependency-ordered merging; the lessons learned once |
| [`weighted-riders.md`](weighted-riders.md) | design, built | the fold engine's sparse riders held weighted by their point, so a round's scalar is additions; one scalar a table and point; the census, the cost table, what is out and why |
| [`structured-indexing.md`](structured-indexing.md) | proposal, mostly built | structured types for indexed data: the rule (index arithmetic in a type's implementation or a serialization boundary), where each proposed type stands, and the two sections not built (point types from `Bound`, stacked child tables) |
| [`additive-encode-mle.md`](additive-encode-mle.md) | design rationale | the encoding matrix's products and MLE over the additive NTT on the coset, and the query check that evaluates the code's rows from the positions' bits |
| [`lowering.md`](lowering.md) | design, partly built | the one pass from a child's artifact to its parent's statement: what it takes and gives, the rules (H, T, S, Z, F, M, A), what is still by hand, and the unbuilt steps (a second group, the class order, the row's table) |
| [`pcs-verifier-artifact.md`](pcs-verifier-artifact.md) | design record, partly built | the selector's weights as calls on stacked matrices; not built: the business-logic ideas. |
| [`query-sets.md`](query-sets.md) | design, stage 1 built | the opening's query phase as a list of typed query-set records in place of the table language: the record and its wire encoding, the one check and its three readings, Ligero as a list of one, Ligerito's rounds and its two leaves, admission and pricing for a list, the parent, the staging |
| [`code-map.md`](code-map.md) | map | the agent's entry point: per crate the file to open first, its entry points and what never goes in it; the data path; each area's files, types, constants, pins and owning doc; recipes (measure, a sumcheck, a message, a leaf, a format, the prover key, a pin, a refusal test, where zk lives); tests and gates |
| [`module-hierarchy.md`](module-hierarchy.md) | design | the crate graph as the manifests have it and what it guarantees, what remains of the reorganisation, and the table of functionality implemented twice |
| [`../python/README.md`](../python/README.md) | usage reference | the Python decider: the `MORPSA20`/`MORPSC20` artifacts, CART v5, `MORPSP01`, its API, agreement fixtures, KATs |

## Conventions

Every doc carries a `**Status:**` line in its first three lines naming
its role: normative spec (or overview, definition, design), design,
design rationale, design record, proposal, plan, audit, investigation,
survey or working method. A normative doc may add the date it was last
checked against code. Docs describe the code as it is now. Where a
normative doc and the code disagree, the doc wins for the wire formats
(`verifier-artifact-format.md`, `cart-format.md`) and the code wins
elsewhere until the doc is fixed.
