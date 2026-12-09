# python/morpsa

A **second decider** of the MORPS verifier artifact: a Python implementation
of the §9 decider contract, reading only the documented formats — the artifact
(`docs/verifier-artifact-format.md`, magics `MORPSA20` and `MORPSC20`), CART v5
files (`docs/cart-format.md`) and `MORPSP01` proofs (`docs/proof-format.md`). It
exists so that the one trusted piece of the plan, the decider running §9 of the
format, has two independent implementations whose agreement is evidence
(`docs/verifier-artifact-format.md` §9). Its hash of an artifact (the verifier
key) is the transcript's first squeeze under the artifact-hash label
(`artifact.hash_bytes`).

```python
from morpsa import cart, interp, loader
decider, _keys = loader.decider_for(directory)   # the loader reads files, the rest is pure
decided = decider.decide(proof_bytes, label, role)   # state_kind, state_value, params: optional
# raises a proof.FileError or an interp.Reject subclass
```

`loader.py` is the one module that reads files: `cart.MatrixStore` and
`interp.Decider` take bytes and decoded structures, so deciding is pure
(AGENTS.md, no IO in deciding code). `decider_for` admits every family of the
directory (`loader.admit_dir`, `interp.Decider.admit_family`, `family.py`;
`docs/family-key.md` §7): each manifest under its key, each artifact under its
hash and some manifest's. `decide` is `morps_decider::Decider::decide`:
the header selects an admitted artifact, the file parses against its shape, its
key is an admitted family's with the artifact the caller's `role` in it, its
public item has the role's length, the
label, the network parameters (`params`, sixteen bytes an element, empty by
default; another is `ParamsMismatch`, rule `"Params"`) and the state are the
caller's, the tape runs (every matrix call from its CART
file by content hash, `level.coeff_mle` and `level.sent_mle` from their params,
`pcs.row_mle` from the proof's ū; every directly evaluated precomputation is
the tape's own nodes),
the query half's tables (the nonces, the grinds, the positions, the Merkle cap
paths, each column's fold against Enc(ū), over the trailer as advice) must accept,
and the row half's checks must vanish. `admit` refuses (`ArtifactError`, rule
`"Undecided"`) a level whose outputs, the claims it hands on, read anything but
constants, inputs, challenges and calls answered from a CART file
(`interp.undecided`, Rust's `Error::Undecided`), so an accepted proof leaves
nothing to check.
The transcript is a chain of stock SHA3-256 calls (`sponge.Transcript`,
`docs/hash-function.md` §3–§4), each call hashed with `hashlib`;
the Keccak duplex exists only in Rust, and Python implements no permutation.

**The inputs are the public item.** A tape's input nodes read the public
item the transcript's keyed constructor absorbed and nothing else
(`docs/verifier-artifact-format.md` §2, §9; `docs/transcript.md` §4.1):
the key's two elements, then the depth, zero where none was absorbed, cut
to the tape's input count, and `interp.run` refuses any other list.

`proof.decode` splits a proof file against the artifact that reads it;
`proof.verify_transcript` checks every hash in it by a second route. The
opening record `art.level.opening` (`docs/proof-format.md` §3.4) is the
artifact's tape's (`artifact.opening_of`). The mode is the magic: `artifact.decode` reads it into
`artifact.PADS` or `artifact.PADS_CLEAR`, carried as `art.mode`, and every
mode-dependent rule reads that value.

**One grammar.** Under either magic a kind-3 node is the element as read.
Node kinds 8 and 12 are a source tape's; a tape with relations refuses them.
`interp.run` decides each relation's constant as a check, its terms not read;
`interp.run_level` and `Decider` decide nothing about the relations, handing them
to the batch through the contraction's nodes.

## Running

Standard library only (`--math galois` routes `f128.mul` through the optional
[`galois`](https://pypi.org/project/galois/) package). From `python/`:

```bash
python3 -m morpsa.test_kats                  # primitives and leaf identities, no fixtures needed
python3 -m morpsa.test_cart                  # the CART reader, on dense references and the emitted files
```

The agreement with Rust's decider, from the repo root:

```bash
cargo run --release -p morps-snark --example emit_fixtures
cargo run --release -p morps-snark --example emit_decider_proofs
python3 -m morpsa.test_decider               # from python/; add --no-sweep for the named tests alone
python3 -m morpsa.agree python/fixtures/decider/S2   # one shape's sweep
```

**`Affine` (CART kind 13).** `cart.py` reads both forms, a kind-13 node only
in a minor ≥ 1 file. Its MLE is the sum over the node's cells, `O(N)`, not a
port of Rust's walk (`morps_cart::affine`, `docs/affine-walk.md`), so a
decider here pays `N` products where Rust pays the walk; on the unpack matrix
`keccak.x_gather`, the production file of this kind, that is what its run
list cost here before. The loader makes Rust's refusals on the node
(`validate.rs`): the field count, the unused words and the flag, each map as
`AffineMap::new` checks it (strides, ranges, extents, the widths and the top
corner, injectivity by the nesting test or at most `2^22` cells
enumerated), a Map's box as its column group, and the walk's packed state
(the registers a read bit lands in at most 96 positions). **One refusal is
not reproduced:** a node whose walk holds more than `2^12` states, a bound
only the walk decides; such a file loads here and Rust refuses it
(`rust_only_live.cart` below).

```bash
cargo run --release -p morps-cart --example emit_affine_fixtures   # python/fixtures/affine/
```

writes kind-13 files (a Map, a Pair of one map, a Pair of two, a Sum, one
under a Kron, one replicated), malformed ones, and `expected.tsv`, Rust's
content hash, local entries and MLE values on each and its refusal on each
malformed one; `test_cart` checks them when present.

`test_kats` pins the transcript's and the grind's byte-level KATs, the
fresh-sponge digests, the closed forms against their tables, and the level part's
rules on a toy level. `test_cart` holds every CART body kind against a dense table built from
its definition, and the production files' content hashes against the hashes their
artifacts name.

## The proofs of the agreement: `python/fixtures/decider/` (gitignored)

Written by `morps-snark/examples/emit_decider_proofs.rs`; one directory a
shape (`Deployed128`, `Clear`, `S`, `S2`, `Counter`, and the family `{A, P}`'s
chain proofs `AP-A0`, `AP-P1`, `AP-A2`, `AP-P3`, each under both roles'
artifacts and the manifest):

```
index.tsv        label<TAB><hex><TAB>depth<TAB><kind><TAB><k><TAB>after<TAB><hex>
                 <file><TAB><group><TAB><Rust verdict><TAB><Rust refusal kind>   one line a proof
honest.morpsp    the honest proof
t<NNNN>.morpsp   the sampled sweep: wire mutations (two random per element class,
                 and each class's first and last) and, at the deployed and clear
                 levels, the prover's lies and one lie only the fold refuses
<hex H(A)>.morpsa, <hex SHA3>.cart   the artifact and files the proofs run under
```

The sweep is the harness's, each proof's Rust verdict recorded through its
`verify` closure, so each tampered proof's verdict is a run of the Rust decider on
it, and a refusal's kind (which layer said no, `agree.kind_of`) is compared too.
`--decide <dir> <files>` asks the example for the Rust verdicts under
another directory's artifact and files; `morpsa.agree` is the Python side.

The `fixtures/` directory's other contents (`fixtures.json`, `fixtures/proofs/`,
`fixtures/clear/`, `fixtures/family/`) are `emit_fixtures`'; the Python decider
reads the proof directories' files through the agreement directories only.
`fixtures/family/` is the family `{A, P}` (`docs/family-setup.md` §2.5): `A`
clear over the groups `(A, 1), (P, 1)`, `P` padded over `(A, 1)`, and the
chain's first four proofs (`A₀` over two dummies, `P₁` over `A₀`, `A₂` over
`(A₀, P₁)`, the two-group level of two modes with both children real, `P₃`
over `A₂`; `morps_snark::testing::family`), with `A`'s admission cases and
`P`'s family group cases under `admission/`. `test_decider` holds each `AP-`
shape to §11's directory refusals of `docs/family-key.md` (the other role,
the artifact's hash as the key, a role's artifact missing, an artifact no
manifest names, the manifest misnamed).

## Modules

| file | what |
|---|---|
| `__init__.py` | `verify(...)`: decode, validate, interpret one tape-only proof |
| `artifact.py` | `MORPSA20` / `MORPSC20` decoder and validator (spec §2–§6 MUSTs, the relations section, and the level part's rules of §11 in its Python column: L1, L9, L11, L13 and L10's salt; `Mode`, `PADS`, `PADS_CLEAR`, `opening_of`, `row_pieces`, `application`); nodes as tuples, calls carry their matrix reference |
| `proof.py` | `MORPSP01` proof files (`proof-format.md` §3–4, §9): `decode`/`encode`, `schedule` (`S(A)`), `FileShape` (the opening record its tape states and the mode's salt), one `FileError` subclass a §4 rule; the deferred outputs (§3.8) framed and kept, their values read by nothing here; `verify_transcript` (lockstep with `after`, the grinds — the query phase's and each row round's, `fold_grinds` — the positions, the Merkle paths); every nonce, the row rounds' (`0x34`) too, refused with a high half |
| `interp.py` | the interpreter, spec §9: walk the schedule against a proof, memoized node evaluation, `Reject`; `run` decides, `run_level` evaluates a level's relations; `Decider` decides a level from its proof file; `public_inputs` the inputs a run takes off its transcript's public item; `ListReplay` is a proof as its read stream |
| `cart.py` | CART v5 (`docs/cart-format.md`): `load` validates a file (typed refusals, the expansion bound), `Matrix` answers `apply`, `apply_transpose`, `mle_at`, `entry` and `content_hash` per kind, the builtins `Ntt`, `Phi`, `UntwistedDuals` generated from the field, `Frob`, replication; `MatrixStore` by content hash |
| `query.py` | query sets (`docs/query-sets.md`), the mirror of `morps_core::query`: `QuerySet`, the one `check` every reader runs over a run's values, `QueryReject` under Rust's label and index |
| `loader.py` | the one module that reads files, for the deciders |
| `agree.py` | the two-decider agreement: a shape directory's proofs decided by Python, compared with the Rust verdicts |
| `dump_run.py` | what `accept_check` reads of a proof (its label, public item, reads, each matrix call's inputs and outputs), written to a file: `python3 -m morpsa.dump_run FILES_DIR PROOF LABEL_HEX OUT` |
| `leaves.py` | the leaf registry, spec §7.1: `core.linear_map`, `level.matrix_mle`, `level.coeff_mle`, `level.sent_mle`, `keccak.fixed_contract` from their files and params, and `pcs.row_mle` |
| `sponge.py` | the transcript as a chain of SHA3-256 calls (`hash-function.md` §3–§5): `Sponge`, `Framing` and `Transcript`, method for method `morps_hash::Sponge` and `morps_core::transcript`'s; and the **fresh-sponge message format** (`hash-function.md` §4.1) as `framed`/`fresh_hash`. `hashlib` only, no permutation |
| `f128.py` | GF(2^128) in the 0x87 basis: pure-Python carry-less multiply, `use_galois()` |
| `test_kats.py` | known-answer tests for the primitives, the closed-form leaf identities (`pcs.row_mle`), the proof-file codec on a toy shape at both modes, the modes (`test_modes`), the inputs as the public item, the node and relation refusals (`test_one_grammar_refusals`), `Frob` and the seam (`test_interp_nodes`), the level part's L1, L9, L11, L13 and truncation on a hand-built level (`test_level_part`) |
| `run_fixtures.py` | the older differential against `fixtures.json` and the proof directories, still the workflow's step 4; `test_decider.py` covers its proof-file and level-part tables |
| `test_cart.py` | the CART reader against dense references, its refusals one rule at a time, and the production files' hashes |
| `test_decider.py` | the agreement with Rust's decider per shape, the proof-format §10 and artifact §11 refusal tables on the real files, the decider's own refusals, a two-role family's directory refusals |
