# A setup phase for the prover and the verifier

**Status:** design, agreed. §3.1–§3.8 describe the code
(`morps_snark::recursion::{finder::keygen, cache::keygen, prover_key, setup::{Key, ProverSetup, VerifierSetup}}`),
and §5 lists what is open. The proofs are padded ([`zk-pads.md`](zk-pads.md)): `S` is a
`MORPSA20` artifact, its children's middle matrix is their `level.system`,
and its native verifier is its compiled tape's walk ([`zk-pads.md`](zk-pads.md)
§7.2).

## 1. Goal

The artifact `S` is used in three explicit phases:

0. **Keygen**, offline, once per circuit: the analytic finder computes `S` and
   its CART files from shapes alone. Its output is the key material (`Key`:
   the artifact and its CART files); the key is `hash(S)`. It is the one
   entry point to the finder, and only keygen's cache (`cache::keygen`)
   calls it.
1. **Setup**, once per key per party, for the prover and for the verifier
   alike: built from `S` and the CART files it names, and nothing else. No
   proof is made or needed.
2. **Prove** or **verify**, once per proof: only the work that depends on that
   proof's data.

And one rule: **everything but keygen takes the artifact as given.** `S` is
found from shapes alone, by the finder; no other component searches a
shape or proves anything to reach `S`. A chain's first proof is made over
dummies constructed from `S`, not over proofs under other artifacts.
The prover and the decider only decode and run: a party that lacks a file
it needs refuses with a typed error (`LoadError::Missing`) and does
not derive the file.

## 2. Terms

- **`S`**: the artifact (the verifier as data).
- **The key**: `hash(S)`.
- **A proof of state `σ`**: a proof of `S` whose public item is `key ‖ σ`.
- **The first proof**: a proof over dummies, every child's validity flag
  `v_c` zero.
- **A dummy**: what an empty slot holds, the child of zero transcript,
  `v_c = 0` and `NULL_STATE` (§3.3).

There is one kind of proof per key. Tests name a chain's positions where
a position is what they test.

## 3. The design

### 3.1 `ProverSetup`

```text
ProverSetup::<K>::new(artifact: &[u8], carts: &cache::Files, label: &[u8])
    -> Result<ProverSetup<K>, LoadError>                      // trusting
ProverSetup::<K>::over(artifact: Hashed<'_>, store: impl Borrow<MatrixStore>, carts: &cache::Files, label: &[u8])
    -> Result<ProverSetup<K>, LoadError>                      // validating
ProverSetup::<K>::checked(artifact: &[u8], carts: &cache::Files, label: &[u8])
    -> Result<ProverSetup<K>, LoadError>                      // `over` the store of `carts`
ProverSetup::<K>::from_key(key: &Key<K>, label: &[u8]) -> Result<ProverSetup<K>, LoadError>
ProverSetup::<K>::of_family(family: &cache::Family, role: RoleId, carts: &cache::Files, label: &[u8])
    -> Result<ProverSetup<K>, LoadError>                      // trusting, a role of a family
ProverSetup::<K>::over_family(family: &cache::Family, role: RoleId, store: &MatrixStore, carts: &cache::Files, label: &[u8])
    -> Result<ProverSetup<K>, LoadError>                      // validating, a role of a family
```

- `carts` holds the CART files `S` names, by file name: plain data a loader
  read. No IO happens here (AGENTS.md §6).
- `new`, `over` and `checked` are `of_family` and `over_family` at `S`'s
  family of one; over a family a setup reads every reached role's prover
  key ([`family-setup.md`](family-setup.md) §6.8).
- The children's `Aux` capacity is `S`'s: its unpack matrix starts `D`
  after the children's `Aux` run (`cache::objects` reads it off the
  store's file or the prover key), which is each group's blocks and the
  last child's capacity.
  Every group's recorded capacity is held to that run
  (`setup::capacities_recorded`): the last group's is what `D`'s start
  leaves, an earlier group's the gap to the next group's block
  ([`family-setup.md`](family-setup.md) §4).
- The width is `S`'s own.
- `from_key` is `new` over a `Key`: an artifact and its CART files.

**Two entries, one construction**. A key directory is validated
where it is generated or accepted — keygen, `cache::found` and
`cache::entry` (`over` the hashed store, then `records`), and
`morps::Prover::checked` or `morps::Family::check` — and a production
prover then takes it as valid. Both entries end in one construction (`ProverSetup::keyed`: `S`
decoded, the store, the prover key's payload), which checks nothing but
that each object decodes and rebuilds:

| | validating (`over`, `checked`) | trusting (`new`) |
|---|---|---|
| `hash(S)` | `S`'s bytes hashed (`Hashed::of`, `cache::parts`) | the prover key's, of the one key of `label` (`prover_key::read`, `cache::held_parts`) |
| `S` | `Artifact::decode_hashed`: the L rules | `Artifact::decode_held`: the tape and level parts read, no rule of either (`decode_tape_vouched`) |
| the prover key | its header and its payload's checksum (`prover_key::read_checked`) | its header |
| the CART files | each hashed against its name and validated (`cache::store_of`), and the key's record of each — length, checksum, content hashes — the file's (`cache::vouched`) | framed under the key's content hashes (`cache::held_store`, `CartFile::held`) |
| the built objects | `cache::admitted`: `S`'s opening reaches the deployed target, `R`'s application rows place, the configuration declares `S`'s table, every contracted vector is rebuilt, no leaf but a vector MLE reads an input (`honest::own_inputs`) | taken as keygen's |

A directory the validating entry refuses may still build a trusting setup
(an edited byte keygen's checksum would catch, say); what it then proves
no verifier of `S` accepts. Every refusal below is the validating
entry's.

A proof of `S` verifies proofs of its groups' roles, at `S`'s family of
one proofs of `S`, so the proof's side and each group's children's side
come from the roles `S`'s groups reach, each built once
([`family-setup.md`](family-setup.md) §6.2), at the fixed point from `S`
alone:

| object | from |
|---|---|
| the artifact, decoded; its one tape | `artifact` (`Artifact::decode`) |
| the child's plan (its `z`'s layout, calls, point cells and rows' counts) | one scan of the role's tape under its marks, at its seam (`honest::plan_in`, `setup::decode_roles`); no constraint system is built |
| each role's `level.system`, a group's children's and the level's own (`S`'s at the fixed point, the same matrix) | the store's file of the hash the role's tape's system call names (`Artifact::system_hash`), read once a role (`system_of`, `cache::objects`) |
| each group's SC consumer's `V`, `R` and their bit-form digests | the store's file holding the level's declared `V` entry: one group's own (`ScMatrices::read`), past one group the stacked file split by group, its stacked `V` and `R` and their digests as the file holds them, nothing written or hashed (`cart::split_in`, [`family-setup.md`](family-setup.md) §6.5, §6.8); a `V` two roles read is held once (`cart::held_or_built`), and a group's `R` past one group is cut from the stacked `R` only when read (`consumer::GroupRest`) (`cache::objects`) |
| a role's other files (unpack closed form) | the unpack matrix read off the store's file, the configuration derived over it or the prover key's (`cache::objects`, `Lowered::config`) |
| the proof's PCS | `S`'s geometry record and its tape's opening numbers (`Pcs::of_artifact`), built once, in pass 1, its code (`pcs.encode`) with it: every proof's case and its own child's run read that one; a group's reload reads its role's code (`setup::GroupSide`) |
| the case shape (`CaseShape`: layout of every group, dense layout, configuration, tiles, vectors, capacities) | the own role's objects moved into it (`setup::assembled`), at `S`'s shape (`PcsShape::of_artifact(art)`) and the capacities `S`'s unpack matrix and level part state, the PCS not built again; nothing searched |
| the level shape (its compiled system and layout) | the declaration's `shape` (`setup::with_declaration`); a setup from a prover key builds its prover part from `S` instead (`LevelShape::of`, §3.6) and keeps it; the walk's whole shape is derived only where a test asks for it (`ChainProof::compiled_shape`) |
| the compiled tape and its phase marks | `S`'s own tape, decoded (the key's check proves it the recording over a zero-valued stream, `crate::record` continuing the source recording, as the analytic finder makes it) |

The prover's copies of `level.system`, `V` and `R` are the files' — what
`S`'s content hashes name and the gate's byte equality covers — and the
compile (`morps_snark::system::compile`) and the pass
(`morps_snark::wiring::padded::views`) stay only as their writers:
`keygen` and a proof over any other child (`case::deployed_sc_over`)
write the files first and read them back. The pass still gives the
consumer its shape (§3.4), which no file holds.

**A setup searches no shape.** The shape is `S`'s geometry, tape and
unpack matrix; the only search is the finder's (§3.5, `finder::find`).
The equation is the key's check (`ProverSetup::records`, which
`cache::found` makes wherever a key directory is generated or reloaded): it derives the level's shape from the case alone, once, and
refuses `S` if that shape's prover part is not the one the setup built
from `S` (`LevelShape::of`; `LoadError::LevelShape`: the shape the
prover proves at), if the proof
over its children, built at that shape, does not record `S`, byte for
byte, under the label given, or if its unpack matrix's file is not the
one its dense layout writes (a key made under another dense rule records
the same tape). It also holds the SC file to `S`: the forward pass
over `S`'s node table under its marks (`honest::views`, which refuses
marks that leave a node over `z` reading a product no cell holds, §4.2 of
[`verifier-artifact-format.md`](verifier-artifact-format.md)) writes `V`
and the child verifier's rows of `R`, the application's rows the file's
own; the SC file they make must have the bit forms' digests `S` declares
and read back as the setup's `V` and `R` (`LoadError::ScRows`). This is
the one place a setup's `V` and `R`, and `S`'s marks, are checked: a
trusting setup, `over` alone and the verifier's setup build no rows.
Neither setup entry makes it. A setup whose level does not
record `S` makes proofs no verifier of `S` accepts, so the check guards
the prover's time, not soundness. Another label is refused before it
either way: the label enters the children's vectors, which then do not
rebuild. It does not check that the shape is the one the finder would
choose; a finder test does (`the_finders_case_at_s_is_the_one_s_records`).
The validating setup checks `S`'s opening against
the lowest deployed security target (`ZkPcs::reaches` at
`morps_artifact::security::{Target::ALL[0], DEFAULT_ETA}`; a verifier
holds a key to the target it names, `morps::Verifier::at`: every challenge
class of `docs/pcs-interface.md` §9 priced at the PCS's own layout,
domain, query count and grinds; one evaluation). The hiding condition needs
no separate check: the setup builds `S`'s PCS under `Hiding` from its
geometry record and its tape's opening numbers (`Pcs::of_artifact`,
`Pcs::build` of `PcsShape::of_artifact`), whose layout derives the mask rows and the query
padding from the tape's own query count, and refuses a geometry that
cannot hide or builds another opening than the tape's (`Rule::Setup`). Both setups report what `S` reaches
(`ProverSetup::security`, `VerifierSetup::security`: every class's bits and
the weakest, `docs/pcs-interface.md` §9) for their callers to show. At
the time of writing `S` reaches 100.27 bits and `S₂` 100.22, the fold
round weakest in both, as `tests/fixed_point.rs`' keygen-cache line prints them
(`keygen_cached`, run by any test of the chain, e.g.
`keygens_entry_is_s_and_its_files`). The key `hash(S)` covers every byte
of `S`, the geometry among them, and the decoder refuses trailing bytes
(L9), so a verifier that checks `setup.key()` against the key it holds
cannot be handed another shape. A geometry that is not the proof's own is
refused with a typed error: by the setup's build (`Rule::Setup`), or by
the configuration's check against `S`'s declared table
(`a_setup_at_another_shape_is_refused`). The key's check records the
level over a zero-valued stream, so no proof is made. The validating setup also refuses if
`cache::admitted`'s checks fail (the configuration's digests are `S`'s
declared table, every vector is rebuilt), and either setup if a matrix does
not resolve, `V` and `R` are not of the dimensions of `S`'s verifier (and,
for the verifier's setup, if a bit form does not name its field form and
`Φ`), or if the children's `Aux` does not fit the capacity `S`'s
unpack matrix states. The digests bind the entries of `V` and `R` to `S`'s
table. What a release setup does not check is the SC half of
`S = level(S)`: that the `V` and `R` `S`
declares are the pass's of `S`'s own verifier; an `S` that broke it
would fail when a proof is made, and keygen's equality test
(`support::keygen::assert_decoded_proves_as_keygen`) holds the files to keygen's
objects. The SC file is required: a setup over
CART files without it is `LoadError::Missing`.

### 3.2 `prove`

```text
ProverSetup::prove(&self, children: [Child; K], step: &app::Step, seed: ProverSeed) -> ChainProof<K>
ProverSetup::prove_step_files(&self, proofs: [Option<&[u8]>; K], step: &app::Step, seed: ProverSeed) -> Result<ChainProof<K>, LoadError>
ProverSetup::prove_step_file(&self, proofs: [Option<&[u8]>; K], step: &app::Step, seed: ProverSeed) -> Result<Vec<u8>, LoadError>
ChainProof::file(&self) -> Result<Vec<u8>, FileError>
```

`step` holds the proof's public state, beside the key in its public item
([`recursion.md`](recursion.md) §7.1), and the application's payloads
([`business-logic.md`](business-logic.md)), the chosen transition's
selector among them. With no application it holds no payloads and nothing
constrains the state: the chain proves at `NULL_STATE` (`Step::default()`).

`prove_step_files` takes the children's proof files (`MORPSP01`,
header included): what a parent receives over the wire, and what
`ChainProof::file` writes; an empty slot is a dummy (§3.3), so all empty
is a first proof. `check_step_files` is its judge alone, in every build
(`morps::Prover::check`); a refused file names its slot
(`LoadError::Child`). `prove_step_file` is it for a caller that takes only
the file, the library's prover (`morps::Prover::prove`): it stops after
step 3's prove and writes the file, the proof's own child neither read
nor filled. Each file is parsed under
`S`'s file shape, its header checked against the key and the label, and
reloaded (`cache::reload`): one run of `S`'s compiled tape over its proof
(`honest::child_run`) gives `z` and every permutation the run computed,
recorded — its sponge's (`Transcript<Record>`) and its query set's leaves
and path nodes (`query::RecordStates`) — which the parent's tables copy
(§3.2). `prove`
then:
1. lays out the workload over the children (`case::workload_in`): each
   class's hashes are the records, shared, the application's payloads
   hashed once into a record of their own;
2. fills the case's values at the setup's PCS (`CaseShape::over`): the hashes and the dense
   inputs `D`, copied from the records;
3. proves at the proof shape (`proof_of`), its public values read off a
   staged run of `S`'s compiled tape over its own stream
   ([`zk-pads.md`](zk-pads.md) §7.1, `setup::prove_own`), reloads its own
   file as its parent does (`setup::run_atoms`, `honest::child_run`) and
   fills the proof's own child from it.

The output is the proved proof, whose `proof()` is its proof file. A
parent takes that file as its child. Nothing else passes between proofs. The chain proves through a setup built from keygen's
output (`ProverSetup::from_key`, then `prove`); a proof over any other
child, at a shape its caller states, is the test harness's
`chain::proof_in`.

A child's bytes never panic the parent: a file that does not parse, a
header that names another artifact, label or key (the level's statement
ties a child's key to its own, which no gate of the child's checks), and a
reload whose run refuses its bytes are each a `cache::LoadError`. The
children are otherwise taken as valid: the reload decides
neither the child's opening (its query set runs into
`query::Undecided`, which hashes the leaves and paths the parent's
witness needs and checks no nonce, grind, top or fold) nor its gates
(`honest::filled`). The run keeps its node values
(`morps_artifact::calls::values`) and makes every call but those below,
and the child's `z` is gathered from them by its plan (`Plan::gathered`):
each `Aux` cell the value at its mark (kinds 18 and 19, which the pass
numbers in node order), each call's outputs at its `Z` or `P` cell, the
challenges, messages, inputs and flag copied in, the public item's cells,
and each point cell its source's value (`Plan::points`, a node, a
call's output or a challenge). No cell is computed again from rows;
a debug build checks the gathered `z` against `V` and `R`
(`ScConsumer::holds`). It does not evaluate the deferred calls whose
outputs the child's file carries ([`proof-format.md`](proof-format.md)
§3.8, `honest::deferred_calls`, the setup's: the read `level.matrix_mle`
and `keccak.fixed_contract` calls, eleven outputs at every key): it
takes the file's values as their outputs; a file that carries none, or
whose count is not those calls' outputs', is a `LoadError`. The setup's proofs carry them, written from the prover's
own run (`CompiledShape::deferred_calls`).
In a build with debug assertions all four run — the deferred calls
evaluated and compared with the file's values — and a child that fails
one is a `LoadError`; in a release build it reaches the prover, which
makes a proof no verifier accepts. Nor does the prover decide a step:
`prove_step_file`, the production prover's, checks the step's transition
at the children's states (`app::transition_holds`,
[`business-logic.md`](business-logic.md) §4.1, §4.3; a selected row that
fails, a rejection at `the step's transition`) only with debug
assertions, and `prove_step_files`, which returns the proof for a test,
always. A payload count that is not the application's hashes is refused
either way. So over children and a step its caller's decider and
application accepted the prover proper runs only on a true statement,
and its `honest_assert!`s are its own invariants. `prove`
takes children already in hand and does not check the
step: a test proving a false statement through it reaches the
prover's own check.

**Each permutation once.** A proof computes every Keccak permutation of
its children's once, in their reloads, and copies the inputs and images
into its tables (`keccak::witness::Permuted::from_records`); a pad's image
is the one `Keccak-f(0)`. The level's own transcript is hashed once, by its
prover: the prover reads its own public values off its compiled tape's run
over its log and its draws (`channel::Prover::drawn`), not off a walk that
hashes its stream again. The sponge's challenge after a reload's whole
level (`ChildRun::after`) is drawn only under `testing`, where a test reads
it. In a build with debug assertions every record is held to the
derivation it replaces (`honest::check_records`: the placement's chain,
the payloads' hashes).

### 3.3 Empty slots

```text
ProverSetup::first(&self, step: &app::Step, seed: ProverSeed) -> ChainProof<K>   // the first proof, over K dummies
ProverSetup::filler(&self) -> Child                                   // feature `testing`: the dummy child
ProverSetup::forged_child(&self, seed: ProverSeed, state: [u8; 32], live: F128) -> Child   // feature `testing`: a child claiming `state` at flag `live` that proves nothing
ProverSetup::under(&self, key: [u8; 32]) -> ProverSetup<K>            // feature `testing`
```

An empty slot holds **the dummy child** (`honest::dummy`,
[`recursion.md`](recursion.md) §8): the child whose transcript is
zero. Its witness is `S`'s plan filled at validity flag zero from the
tape's values at zero elements and zero challenges, every call made, so
the claims it owes are true at the origin; its hashes are zero to zero,
which the parent proves with the child's hash constants scaled by its
flag. No file is written, no sponge runs and nothing is hashed or
ground. A setup makes it at its first empty slot and clones it into each
after; a proof over real children never makes it. It is a function of
`S` and the key, so one dummy in every slot of every proof reveals
nothing a parent's proof does not hide anyway. Nothing of it is stored:
keygen makes none and the prover key holds none.

`first` is `prove` over `K` dummies at `NULL_STATE`, and
`prove_step_files` fills an empty slot with one. A dummy is not a
protocol object: it never leaves a prover and has no proof file. A child
of flag zero whose transcript is not zero is refused by the parent's
statement, so `forged_child`'s child is
for the tests that expect a refusal. Outside the `testing` feature the
crate hands out no dummy: a caller gets one only as the child of
a proof over an empty slot. Nor can a caller edit a child: a `Child`'s
proof, witness and run, and a `ChainProof`'s parts, are read through
accessors and written only by the crate (a test moves a cell with the
`testing` feature's `Child::z_mut`). Nor can it hand the raw prover a
witness of its own: `proof::{prove_proof, ProofWitness}`,
`consumer::ScWitness` and `selector::RegionStatementProver` are public only
under `testing`, so outside tests a proof of `S` is proved by the
setup, over children it filled and checked.

`under(key)` is the same setup keyed with another key: its proofs are of
`S`'s shape and refused by a verifier or a parent of `hash(S)`. It is how
a foreign proof of `S`'s shape is made for the tests that refuse one.

### 3.4 `VerifierSetup` and `verify`

```text
VerifierSetup::<K>::new(artifact: &[u8], carts: &cache::Files, label: &[u8]) -> Result<VerifierSetup<K>, LoadError>
VerifierSetup::<K>::from_key(key: &Key<K>, label: &[u8]) -> Result<VerifierSetup<K>, LoadError>
VerifierSetup::<K>::of_family(family: &cache::Family, role: RoleId, carts: &cache::Files, label: &[u8]) -> Result<VerifierSetup<K>, LoadError>
VerifierSetup::verify(&self, proof: &[u8], state: &[u8; 32]) -> Result<Accumulator, LoadError>
```

`new` is `of_family` at the family of `S` alone. Over a family
([`family-key.md`](family-key.md) §9.1, §16, [`family-setup.md`](family-setup.md)
§6) it loads a level of any group list whose roles are artifacts, each
decoded at the mode a group naming it records; its proofs are keyed with
the family's key. It refuses a stand-in group.

**Setup: one pass.**
- It admits the artifact (`Artifact::decode`: the L rules).
- It makes the children's plan once, by one scan of `S`'s node table under
  its marks (`setup::decode_roles`, `honest::plan_in`), and builds the
  native verifier's declaration from it:
  the case shape and the level's PCS at `S`'s geometry and tape, as
  `ProverSetup::new` builds them (§3.1, no search), the children's files,
  and the level shape, derived once. It refuses `S` if the level's
  `level.system` is not the one `S` records.

**Why it runs the pass at all.** The native verifier's SC consumer needs V, R
and the children's `level.system`, which are key material in the CART files. It also needs the child's
SC shape (`sc::ScShape`): its committed and public cell counts, its
tie and constrained-row cubes, and where its inputs, parent scalars,
validity flag, owed claims and the `α‖ξ` point cells sit. `ScShape::of`
computes that shape from the child's `Plan`, and no file holds it.
Computing it another way would be a second implementation of part of the
pass (AGENTS.md §2). The decider needs no shape per proof, since its
tape already encodes the consumer. So a verifier that admits `S` runs the
pass once, and the pass's own cost is the lever.

**Verify:** per proof, from the file's bytes alone. The header must name
`S`, the setup's label and the public item of `S`'s key and `state`; then the native verifier,
the interpreter on `S`'s compiled tape (`morps_snark::verify`), decides it and
returns the accumulator it hands on.

The native verifier stays as the second implementation, checked against the
decider on every fixture (AGENTS.md §8).

### 3.5 Keygen: building `S` at a declared shape

```text
finder::keygen::<K>(label: &[u8], app: Arc<AppRows>, declared: &Declared) -> Result<Key<K>, KeygenError>
finder::find::<K>(label: &[u8], app: &Arc<AppRows>, search: &SearchOpts) -> Result<Declared, KeygenError>
cache::keygen::<K>(label: &[u8], app: Arc<AppRows>) -> (Key<K>, cache::Outcome)
```

`finder::keygen` builds `S` from shapes alone (`finder::build`,
[`recursion.md`](recursion.md) §9.1), under a placeholder key (the
artifact does not see the key, `recursion.md` §7.4), at a **declared
shape** (`finder::Declared`): what of `S` feeds back into `S` and a
build reads — its PCS recipe (`PcsShape`: the grid, domain, query
count and grinds, `Pcs::build` of which is its PCS) and the capacity its
children's `Aux` is committed at. The slot count is not declared: no
build reads it. The record names no hash. It is an offline
tool, run when the circuit changes, and proves nothing.

Keygen does not search. It makes candidates until one repeats the one
before it, at most `finder::MAX_BUILDS`: the first over a stand-in
committed at the declared PCS (`stand_in_shape`), each over the one
before, every case built at the declared PCS and capacity
(`case::case_shape`). A build before `S` whose candidate is refused at
the declared PCS **steps off**: it takes the case the search finds
for its witness at the declared capacity (`finder::find_case`), and the
result names it (`Analytic::stepped_off`); a walk that stepped off and is
then refused is refused for that refusal's own reason, and the
closing build may not step off (`Pcs`, at the PCS it took). The build that repeats is `S` over itself. How many
builds that takes is not a constant of the design: a candidate reads
coarse quantities of the one below (its transcript's layout, its
system's constrained cube), each settled only once the one below it has.
Keygen
refuses (`KeygenError`) when the declared shape does not hold: a filler's
`Aux` past the capacity (`Aux`), a build that does not lay out, record or
extract (`Build`), no build repeating the one before within the limit
(`Open`), a build repeating an earlier one and not the one before
(`Cycle`, with its period), or the
PCS search over `S`'s witness at `S`'s slot census
(`finder::slot_census`) another PCS than the declared one (`Pcs`) —
which is also where the security target is checked, the search meeting
it. Minimality
is the search's: keygen checks that the declared PCS is the one the
search returns at `S`'s witness, not that no smaller PCS would do. A
candidate (`finder::step`, over a list of groups, each a role's filler
at an arity, `finder::Group`; [`family-setup.md`](family-setup.md) §3.3)
relabels first and derives once: the case built over its fillers'
plans names the objects the fillers' owed calls are relabelled onto
(`finder::relabel`), and the case is built again over the relabelled
plans until relabelling moves no call. Neither the case nor the
relabelling reads the level's own `level.system` (a relabelled call
names its parent's middle matrix, kind 4, never kind 10), so group 0's
filler's stands in until the derive. `find` and `build` call it at one
group of role 0 and arity `K`. The level is then derived once over
the settled case (a searched case derives for its slot census besides,
`find_case`), unfitted (`CompiledShape::derive_unfitted`), taking the
compile, `level.system` and its hash from the candidate before when its
source tape records unchanged (the compile is a function of the tape
alone), and laid on the settled case's PCS. A candidate whose artifact is
the one before's (the closing build) takes the one before's verifier and
schedule, its extraction under the same key, and extracts nothing
.

A derive hands the finder its shape and its suspended source recording
together (`crate::Derived`; `Found` and a candidate keep the source tape
as recorded beside the shape), and `setup::record_shape` takes the
recording, not a key: the candidate's compiled tape continues it
([`zk-pads.md`](zk-pads.md) §3.5), so a candidate walks its
verifier once and never again to record. A derive's
comparison with the shape before (`Prior`) is of the source tapes as
recorded, field by field, before any ordering. `ProverSetup::records`
derives once and continues that derive. The compile writes
`level.system`'s file once and reads it once for its stack and hash;
the key's files write it again from the stack, which holds no
copy, so a setup keeps none after its store is dropped.

Over a family ([`family-setup.md`](family-setup.md) §3) the same
holds a role at a time: `finder::build_family` walks every role from a
stand-in, a round building each in reverse role order over the newest
candidate of each of its groups' roles, until every role's artifact
repeats, and checks each role's shape; `find_family` and `held_family`
search and hold a family's `FamilyDeclared`, one `Declared` a role;
`keygen_family` writes each role's key files and the family's manifest
(`FamilyKey`). `build`, `find` and `keygen` are them at the family of
one role.

`finder::find` is the only code that searches for a shape. From
keygen's seed (`BaseSize::KEYGEN_SEED`) it walks candidates, each case
searched (`finder::find_case`: a slot count guessed, the PCS searched for
it, `finder::deployed_shape_with`, the slots counted, until they agree)
at its filler's own `Aux`, and built at the widest capacity that keeps
the PCS found (`finder::widest`), until two consecutive candidates
declare one shape, or a candidate declares an earlier one's, a cycle
whose candidates are each tried, the latest first ([`family-setup.md`](family-setup.md)
§3.6). A build before `S` can be larger than `S`, because
its child's claims do not yet share their points, so the shape is
returned at a capacity keygen's builds hold (`finder::held_family`): the
found one when `finder::build` holds it with no build stepping off, else
by bisection between the last candidate's own `Aux` and it, narrower when
a build is refused for any reason but `Aux` or steps off and wider when a
filler's `Aux` is past it, past the found capacity when the widest tried
is; when no capacity holds without stepping off, the first tried that
holds with it; when none holds with it and the walk closed at
another PCS, at that PCS. A search that closes on no shape is
refused with a `KeygenError`, never a panic. `finder::Declared::deployed` pins the shapes it finds
at arities 1 and 2 with no application (`the_deployed_records_are_found`).
`cache::keygen` builds at the pinned shape with no application
(`AppRows::default()`), and searches an application's first, since its rows change `S`. Everything else is
built at a shape it is given: the setups at `S`'s record (§3.1), the
deployed proof at its stated shape (`fixtures::deployed_shape`, which the
finder's test `the_deployed_schedule_reaches_the_target` holds to the
finder's), and a proof over any other child at its caller's
(`fixtures::deployed_case_in`).

Its output, `Key<K>`, is the published key material: `S` (`art`) and the
CART files of `S`'s objects (`carts`). An application
([`business-logic.md`](business-logic.md)) is in them: `S`'s level part
records its shape and `S`'s SC file holds its rows as `sc.rest.app`
([`verifier-artifact-format.md`](verifier-artifact-format.md) §10.5).
Keygen is the one place the rows are an input (its `app`), since it
is where `S` and its files are made; a setup checks they place and keeps
them as `R` holds them (`cache::objects`, `ScShape::app_terms`,
`ProverSetup::step_holds`).
`cache::keygen` keeps a key in a key directory under `target` named by
the arity and the label (`recursion.md` §9.2), and an
application's named by its rows' digest too, and reloaded only when
`R` rebuilt with the caller's rows is its setup's (`ProverSetup::proves`); `cache::found` validates an entry by building a setup from it and
checking that its level records `S` (`ProverSetup::records`).
Every other caller (tests, examples) obtains `S` through them.

The deployed proof over the duplex workload (`fixtures::deployed_case`,
`chain::first`) is a proof under its own artifact over a child under
another: its own pins, its tamper sweeps, and the child of the test of a
proof over a heterogeneous child.

### 3.6 The prover key

**Status: built** (`morps_snark::recursion::prover_key`; required
since).

A **prover key** is the part of a `ProverSetup` that is costly to derive,
written by keygen beside `S` and its CART files, and read back in place of
deriving it. It is a cache: a function of `(S, label)`, soundness-neutral,
and shipped with a deployment's key (a website's bundle) so that a cold
prover does not derive it.

**What it holds** (`MORPSK18`):
- each CART file of the key directory (`prover_key::HeldCart`): its name,
  length, checksum (`prover_key::checksum`) and its matrices' content
  hashes, so `ProverSetup::new` builds its store without hashing
  (`cache::held_store`, `MatrixStore::add_held`: each file framed, nothing
  checked; the validating setup checks the record against the hashed
  store, `cache::vouched`);
- what `S`'s own objects would derive from its files (`cache::Held`):
  the `Aux` cells before `D`, the deferred vectors (their parts, the
  column left to its first read), the `ProofConfig` and the schedule's
  bytes (`ChildShape::schedule`).

It does not hold the children's verifier as a constraint system: a
setup makes its plan by one scan of `S`'s node table under its marks
(`ChildShape::plan`, [`honest::plan`]) and builds no rows; `V` and
`R` are the SC file's. So a setup neither compiles nor walks the level. An `Affine`
node's walk is recorded in memory where the setup reads its matrix
([`affine-walk.md`](affine-walk.md) §2.9: 1.3 ms for the 127 nodes of the
`K = 1` key's files, 1.7 ms for the 148 at `K = 2`), so the key holds
nothing of it.
What it still does from `S` and its files: decode `S`, build the matrix
store (§3.1: framed under the key's hashes, or, validating, handed one
`cache::store_of` built), read the children's `level.system`, `V` and `R`
out of the store's files by the reader every setup runs
(`system::system_of`, `ScMatrices::read`, `cache::objects`: each one
`Csr` body, its row table, columns and exceptions read in place,
`WeightedRows::from_csr`, with no map, sort or search an entry; their
dimensions and entries checked, a refusal a `LoadError`, the SC digests
the key's content hashes, no hash computed), the hash layout
(`HashLayout::of`, a walk of the tape's transcript), the SC consumer's
shape, the lowering's plan over the held vectors, and the case, whose
unpack matrix and configuration are `S`'s own objects (`setup::assembled`;
keygen refuses to write a key for an `S` that is not its fixed point). A
setup of a role of a family reads every reached role's key, by its hash
(`prover_key::read_at`, [`family-setup.md`](family-setup.md) §6.2), and
builds that role's objects from it. The validating setup also places `R`'s
application rows, and refuses a CART file not of the length, checksum and
content hashes the key records (`KeyRefusal::Cart`).
It does not check that the SC file's bit forms are its field forms'
expansions (`cart::bit_forms_in`, which hashes): a file the key vouches
for is keygen's. The verifier, the decider, keygen and `cache::store_of`
still hash every file and check the bit forms. The prover key's own
sizes are in the table below.

**Format.** One file in the key directory (`cache::Files`, §3.5, and the
library's `MORPSD01` bundle, `docs/proof-format.md` §3.7), named
`{hash(S)}.{SHA3-256(label)}.morpsk` in lowercase hex
(`prover_key::name`):

| field | bytes |
|---|---|
| magic `MORPSK18` | 8 |
| `hash(S)` | 32 |
| label | `u32` length, then the label |
| payload checksum (`prover_key::checksum`, Fx in four lanes) | 8 |
| CART files | a list of (name, length, checksum, content hashes) |
| held | the `Aux` cells, the deferred vectors, `ProofConfig`, the schedule |

Within the payload a struct is its fields in order, an enum a tag byte
then its fields, a count or index a `u32`, an `F128` 16 bytes
([`morps_core::bytes`]), a list its length then its items, an `Option` a
byte then its value. The codec is one trait (`prover_key::Codec`)
implemented field by field for each type the two objects hold and for no
others, most through one macro (`prover_key::codec!`); a type with private
fields states its own beside its definition. There are no pointers and no
shared objects in the file: the `Arc`s a setup shares (`level.system`, the
SC matrices, the files) are the ones read from the files, so sharing is as
before.

**Loading** (§3.9).
- `ProverSetup::new(artifact, carts, label)` keeps its signature. It
  requires the prover key of `label` in `carts`, whose name and header
  give `hash(S)` (`prover_key::read`: its header read, `LoadError::Missing`
  without one; the validating setup's `prover_key::read_checked`
  checks the header against `S`'s hash and the payload's checksum) and
  decodes the held objects before the roles' objects, whose verifiers the
  pass makes from their artifacts (`cache::objects`,
  `cache::Read::Key`), which reads `level.system`, `V` and `R` from the
  store's files, then builds the level's prover shape from `S`
  (`LevelShape::of`: `u`'s layout from `level.system`'s gate box and the
  vector calls' parameters, the grid laid as a derive lays it, the walk
  facts' slots). Nothing is derived in their place.
- `cache::held_parts` (trusting) or `cache::parts` (hashed) hands a setup
  the directory's artifact, and the setup borrows the directory itself as
  its CART files and prover keys.
  The store and the decider read only the CART files (`cache::store_of`,
  `morps_decider::Dir::read`); the verifier's setup and the library's
  verifier load no prover key, and the decider's store is the bundle's
  CART files as they are.
- The shape is kept as this thread's (`setup::keep`), as a derived one
  is.

**Refusals.** These are the validating setup's (§3.1), typed
(`LoadError::ProverKey`, one `prover_key::KeyRefusal` each), never
panics: the file's bytes are a caller's. The trusting setup refuses a
`Format` and a `Payload` it meets while decoding.
- `Format`: a magic or format version this build does not read, or a
  header cut short.
- `Artifact`: a `hash(S)` that is not the artifact's. `Label`: a label
  that is not the setup's.
- `Digest`: a payload whose checksum does not match.
- `Payload`: a payload that is truncated, does not decode, or has
  trailing bytes.

A refused prover key is an error, not a fall back to deriving the
objects: a wrong file in a deployment should be seen. A payload that
decodes to other objects of a matching checksum is not refused by a
setup, and such an object makes proofs that do not verify (below); the
key holds no level shape to be wrong.

**What keygen does.** `cache::keygen*` writes the prover key of its label
into the key directory with `S` and the CART files, from the finder's own
objects (`finder::Analytic::key`: the level's compiled system its last step
holds), each CART file's record from the bytes
it emitted, framed and its matrices hashed once, and its setup over the
artifact the last step decoded. A key
directory without the prover key of its label is stale: `cache::found`
refuses it and keygen runs afresh. The self-check that the setup records
`S` byte for byte (`ProverSetup::records`) runs there, and not when a
setup is loaded.

**Soundness.** The verifier and the decider never read the file. A wrong
prover key only makes the prover's own proofs fail to verify, so the
file needs integrity (the checksum), not authenticity. Whoever serves a
website's wasm already controls its prover.

**Correctness, as tests.**
- A setup decoded from keygen's files proves the same bytes as a setup of
  keygen's own objects (`support::keygen::assert_decoded_proves_as_keygen`, the
  finder run afresh, `ProverSetup::of_keygen`): at `K = 1` and 2 with no
  application (`tests/fixed_point.rs`,
  `a_setup_from_its_files_proves_as_keygens_objects`), and with one
  (`tests/app.rs`: the counter at `K = 1`, `two_children_merge` at
  `K = 2`).
- Each refusal above, as its named error
  (`a_refused_prover_key_is_a_named_error`).
- A build whose derivation changed without a format version is caught by
  that equality, not by a re-derivation in the setup, which derives
  nothing.

**No level shape in the key**, **and no filler**. A
`MORPSK18` key holds the CART files' list and the held objects: 30,602
bytes at `K = 1` and 58,233 at `K = 2` with no application. A setup builds the prover's `LevelShape` from
`S`, its `level.system` and its configuration (`LevelShape::of`), and
`records` holds it to the derivation (`LoadError::LevelShape`).

**The verifier.** It has no prover key. Its setup is the layout plus files
it already holds by digest.

### 3.7 The cross-checks, as tests

In `morps-snark/tests/fixed_point.rs`:
- **`S` is the proven `S`** (`the_analytic_s_is_the_proven_s`, and
  `s2_the_analytic_s_is_the_proven_s` at `K = 2`): the finder run again
  gives, byte for byte, the artifact the verifier records over real proofs
  of the chain (`ChainProof::recorded`).
- **A setup from a saved entry proves what keygen's setup proves**, byte
  for byte (`s2_a_setup_from_a_saved_entry_proves_the_chains_proof`, from
  the children in memory and from their proof files; it refuses another
  label and a tampered unpack matrix's file).
- **A first proof over dummies verifies**
  (`s2_a_first_proof_over_fillers_verifies`): the first proof over two
  dummies verifies, is `S₂`'s, and
  the decider decides it; the proof over it verifies.
- **The verifier's setup agrees with the decider**
  (`s2_a_verifier_setup_verifies_what_the_decider_decides`): every proof of
  the arity-two chain is verified natively, with its prover's accumulator,
  and decided by the decider; a moved byte is refused by both; another
  state and a foreign key (`under`) are refused.

### 3.8 One store a process

**Status: built**.

```text
cache::store_of(dir: &cache::Files) -> Result<MatrixStore, LoadError>
ProverSetup::<K>::over(artifact: Hashed<'_>, store: impl Borrow<MatrixStore>, carts: &cache::Files, label: &[u8]) -> Result<ProverSetup<K>, LoadError>
morps::Setup::{checked(keys: KeyDir, label: &[u8]), verifier(&self)}
```

A key's CART files are checked once a process, in one `MatrixStore`, and
held once: `cache::Files` holds each file in aligned storage, and a store
shares it (`MatrixStore::add` takes any `Into<Arc<AlignedBytes>>`), so a
directory, its stores and a decider's hold one copy of a file.
`cache::store_of` is the loader's constructor of a store over a key
directory (`morps_cart::store::MatrixStore::add`: each file's digest
against its name, parsed and validated, each matrix's content hash;
§3.9). A trusting setup builds its own over the files its prover keys
record that a role's tape names a matrix of (`cache::held_store`: each
file framed, its content hashes taken as given, §3.6).
`ProverSetup::over` takes a store lent or owned, reads `carts` for the
prover key and the files it records (`prover_key::read_checked`,
`cache::vouched`). `VerifierSetup::new` builds its own store: no caller
holds a decider beside it.

A store is cheap to clone (its files are shared), so a setup and a decider
share one by value: `morps::Setup::checked` validates the directory's
store once, builds every role's objects over it, and hands a clone to the
decider of `Setup::verifier`. A trusting `Setup`'s verifier makes the
store once, every file hashed and validated, over the setup's bytes: a
verdict rests on the matrices being the ones the artifacts name, which a
trusting setup does not check ([`setup-memory.md`](setup-memory.md) §7).

A setup over a borrowed store makes every check it makes over its own
(`cache::objects`, the security target,
`level.system`'s hash); the decider makes none of them. Only the store's
own checks are shared.

A release build's reload does not check a child's gates (§3.2):
the decider's verdict is the only one.

**Memory.** A store holds its files by `Arc`: the bytes live as long as
any holder, and none is copied.

**Tests.** `s2_a_setup_from_a_saved_entry_proves_the_chains_proof`
(`tests/fixed_point.rs`) builds a decider and a setup over one store
each: each decider decides the two children and each setup proves the
chain's proof over their files, byte for byte.
`a_bundle_is_refused_without_a_file_it_needs` (`morps/tests/library.rs`)
holds a `Setup::checked`'s prover and verifier, and a trusting `Setup`'s
verifier, to the same proofs and verdicts as `Prover::new` and
`Verifier::new`, and the refusals of a bundle without its SC file or its
prover key.

### 3.9 Load, assemble, construct

**Status: built.** A setup is three layers. Only
the first sees `Files`; only the second chooses between a file and a
derivation; the third takes built objects, with no presence check and no
mode `Option`.

- **Load** (`cache.rs`, `prover_key.rs`): `cache::read` (the one IO),
  `Files::decode`, `cache::parts` / `cache::held_parts` (`S`, hashed or
  vouched), `cache::store_of` / `cache::held_store` (§3.8),
  `prover_key::read` / `read_checked` (§3.6). The loader borrows the
  directory; the store reads only the CART files, `prover_key::read` only
  its own name.
- **Assemble**, in three passes over the roles `S`'s groups reach
  ([`family-setup.md`](family-setup.md) §6.2): decode each once, the own
  at its type and the others at a group's mode (`setup::decode_roles`,
  `setup::role_child`); build each role's own objects
  (`cache::objects`: its `level.system`, its hash layout over its groups'
  tapes, each group's SC consumer, the lowering, the `Aux` run, the unpack
  matrix, the configuration and the schedule); and assemble each group's
  child shape (`cache::child_shape`) and the own case
  (`setup::assembled`). The two setups differ only in the `cache::Read`
  they hand pass 2: `Read::Key` takes the `Aux` cells, deferred vectors,
  configuration and schedule from the prover key and leaves the SC bit
  forms unchecked; `Read::Files` derives them and checks the bit forms.
- **Construct**: `ProverSetup::keyed`, or a struct literal for
  `VerifierSetup`; a validating entry checks after it (`cache::admitted`).

No registry is process-global. `Kept` owns the compiled shape and the tape
by value and is shared through an `Arc`; the case's unpack matrix shares
the children's file and nodes when the bytes agree
(`UnpackMatrix::sharing`, at the one site where the two meet); the SC
matrices are emitted by the caller that derives them
(`case::deployed_sc_over`). A compile-time assertion in
`recursion/setup.rs` holds `ProverSetup` and `VerifierSetup` `Send + Sync`;
production needs neither, the tests' `static` fixtures need both.

## 4. Wire and pins

- **`S`, the key, and every proof format** are functions of shapes alone
  (`recursion.md` §7.4). The deployed proof's pins do not depend on the
  setup.
- **The chain pins** (`s_proofs_are_pinned`) pin the first proof's
  stream, whose children are dummies.
- **The key directory** (`target/fixed-point-cache`) holds keygen's output
  and no proof.
  It is a local cache, not a format anyone else reads.

## 5. Open items (2026-11-07)

The figures below are an earlier mode's `S₂` and are not re-measured
for the padded one. S1–S3 are built.

| id | item | status |
|---|---|---|
| S4 | the decider admits an artifact once per store and keeps the verdict, by hash | to check what repeats across runs |
| C2 | the tape as a typed node graph: compact operands, a constant table | built: a flat `Dag` ([`tape-dag.md`](tape-dag.md)) |
| C3 | the unpack CART regenerated on demand, `ChildFiles` keeping its digest | rebuild measured |
| C4 | V/R column-major copy per proof, not per `Arc` | rebuild measured |
| C5 | sparse `row_starts` for V/R | modelled |
| C6 | one tape held, not two (the cached decoded tape and the prover's mirror) | measured: two different tapes, both read by the prover — `S`'s compiled tape (0.93 MiB at `K = 2`, `ChainProof::tape`) and its source tape (1.02 MiB, `CompiledShape::source`); one held means deriving one from the other |
| C7 | the case search: statement builds, the vectors | gone from the setups: they build the case once, at `S`'s record |
| F1 | CART format: no LBL section without a label, a deduplicated CNST pool, a replicated row descriptor for the unpack matrix | modelled; moves every digest, the key and every pin |
| P1 | the prover's own working memory: the SC consumer's setup peak | to investigate |
| P2 | the verifier's remaining transients (`v.sc.short`, `v.stmt.folds`, `v.level.lincheck`) | to investigate |
| P3 | the case's padded inputs beside the dense ones | to check that only the box needs them |

A PR for one of these reports `mem_phases level 2
2` and `mem_phases fixed 2` at one thread, `decide_dir`, the timing
conditions, and the pins.

## 6. Decisions

1. **Empty slots (§3.3):** the dummy child of zero transcript, made by
   the setup and stored nowhere.
2. **The duplex-base deployed proof:** kept as a proof over a child under
   another artifact (its pins, tamper sweeps, Python fixtures), never a
   way to reach `S`.
3. **The prover key's key:** `(hash(S), label)`. The children's `Aux`
   capacity is derived from `S` (its unpack matrix's first lane), so it is
   no setup input.
4. **Keygen's output:** regenerated in tests with `hash(S)` pinned per arity,
   and published as files beside the decider's store for deployments.
   `target/fixed-point-cache` stays a local speed cache.

## 7. Not checked

- The setups' costs on the padded `S₂`: the plan's figures are the masked
  levels'.
