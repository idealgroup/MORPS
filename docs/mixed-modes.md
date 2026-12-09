# A child of another mode

**Status:** built; §16 is the build as it is and what it measured. How a level of one mode
verifies children of another: a padded level over a clear child (the shape
of `P` over `A`), and a clear level over a clear and a padded group (the
shape of `A` over `A` and `P`), with a site inventory and a build plan.
Statements marked *read* are from the code; *reasoned* ones
are arguments not yet run; *predicted* numbers are the proposal's, and §16
sets them against the measured ones.

**Where this sits.** It lets a child's mode differ from its
parent's ([`recursion.md`](recursion.md) §1), on top of the two groups of [`lowering.md`](lowering.md) §5 and
the one `System` step of [`stacked-groups.md`](stacked-groups.md). The
pure-pad modes are [`zk-pads.md`](zk-pads.md) §8; the parent's view of a
child is §12 there.

---

## 0. In brief

- **The parent already reads a child as data.** Every function that
  builds a parent's statement over a child reads the child's tape, its
  plan, its files, its witness and its run. None reads the child's mode
  (§1). The mode reaches the parent only as a phantom type parameter on
  the child's types, `Child<M>`, `ChildShape<M>` and `DeployedWorkload<K, M>`,
  and one PCS object nobody in the parent reads.
- **Recommendation: drop the child's mode from the child's types**
  (option (b), §2). A child's mode stays a type in three places: where its
  artifact is decoded (the magic), where its proof file is parsed (the salt
  length), and where its own prover or verifier runs. Past those a `Child`
  is mode-free data. The parent's mode stays the one type parameter `M`.
- **No protocol design.** The parent's `Query`, `Path` and `System` steps
  are compiled from the child's tape (AGENTS.md §2) and read its query
  set. So a clear child's unsalted leaves, its missing pad terms and its
  shorter opening reach the parent as shape data, exactly as they do in a
  clear chain today.
- **Zero knowledge.** A padded parent hides every value of a clear child
  as it hides a padded child's: all of it is witness under the parent's
  commitment. A clear parent hides nothing, and reveals of a padded child
  only functions of the child's proof bytes and its flag. No row of the
  zero-knowledge ledger is added (§4).
- **Built** with no wire change and no pin moved; two test levels, each
  pinned (§16).
- **Accumulators** (§11, measured in §16): `(5, 3)` for the padded level
  over a clear `S`, and `(6, 8)` for the clear level over a clear `S` and
  the padded base child, both as predicted.

---

## 1. What a parent reads of a child's mode today

The child's mode today is a type parameter `M: LevelMode` on the child's
types. Site by site, what each use of it is (*read*):

| what the parent uses | typed by the child's mode | what the parent reads of it |
| --- | --- | --- |
| `ChildShape::artifact: Arc<Artifact<M>>` | `Artifact<M>`'s phantom marker | `tape`, `kinds`, `query.point` (`honest::plan_in`); `tape` (`views`, `gates`, `dummy`, `child_run`). `M` is read only by `decode` (the magic), `encode`, `admit` (L10's salt check) and `file_shape` (`FileShape<M::Pcs>`), none of which a parent calls on a child |
| `ChildShape::pcs: Arc<Pcs<M::Pcs>>` | the PCS marker | nothing in the parent. Read as the **setup's own** PCS at a fixed point (`setup.rs:160, 174, 255, 390, 443, 525, 574, 650, 752`), the finder's own (`finder.rs:211`), the cache's own code and security (`cache.rs:403, 553`), and one debug check between siblings (`case.rs:167`) |
| `Child<M>` (proof, `z`, run) | through its shape | the run's records (`honest::hashes`), `z` and `aux` (`CaseShape::over`, `setup::prove_by`) |
| `DeployedWorkload<K, M>` | its children's | the children above, the layout, the hashes |
| `honest::{plan, plan_in, views, own_views, gates, reloaded, child_run, dummy, transcript, hashes}` | a type parameter `M` | the tape only; no body names `M` |
| `morps_artifact::calls::{code, run, values}` | a type parameter `M` | `art.dims` and `art.tape` only |
| `case::{deployed_sc_over, with_case_of}` | the child's artifact type | the tape (views, plan); `CaseOf` is already mode-free |
| the hash layout's leaf class | **data** | `QuerySet::salted` off the child's tape (`morps_iop::keccak::classes`, line 75), per group (G3) |
| the query step's dims and code | **data** | the query set and `ChildFiles::code` (`OpeningStatement` of the child's opening dims) |
| the `System` step (`sc`, `wiring::padded`, `consumer`, `lower`, `owed`, `selector`) | **none** | the plan and the tape's nodes: pad slots, `K₁`, `K₂` and the batch constants as the child's compile wrote them |
| the parent's own level (`proof.rs`, `pads`) | the **parent's** `M` | its own sinks, layout, batch and opening |

The couplings that tie the parent's mode to the children's are four
signatures, each a function of both:

- `CaseShape::over(w: &DeployedWorkload<K, M>, pcs: &Pcs<M::Pcs>) -> DeployedCase<M>` (`case.rs:579`);
- `fixtures::deployed_case_in(w: &DeployedWorkload<K, M>, ..) -> DeployedCase<M>` (`fixtures.rs:276`);
- `finder::find_case_over(w: &DeployedWorkload<K, M>, ..) -> Found<M>` (`finder.rs:576`);
- `ProofParts<K, M>`, `ChainProof<K, M>` and `chain::proof_in`, which hold a workload and a case of one `M` (`setup.rs:901, 954`, `chain.rs:90`).

---

## 2. The options

A level of goal 2 holds a clear group and a padded group at once, so one
extra child-mode parameter `C` on the level does not fit.

| option | what it is | size (*estimate*) | rules it strains |
| --- | --- | --- | --- |
| (a) a type per group | the workload generic over a type-level list of groups, `(Child<Clear>, Child<Pads>)`; every walk over the children (`hashes`, `over`, `prove_by`, `with_case_of`, `group_files`, the harness, the tests) a trait visit | +400 to +600 | §6 least code; a second, visitor-shaped way to iterate children beside the slot list |
| **(b) the child as data** | `Child`, `ChildShape` and `DeployedWorkload<K>` lose `M`; the artifact's mode-free content is a type of its own; the setups and the finder hold their own PCS | +60, −90 | none. The child's mode stays a type where it is decoded, parsed and proved; nothing branches on it |
| (c) an enum at the workload | `enum AnyChild { Pads(Child<Pads>), Clear(Child<Clear>) }`, one two-arm match an accessor, each arm the same generic call | +80 to +120 | §2 "never branch on a mode value": a match on a mode enum, even with equal arms. The decider's `Admitted` is at the one boundary where the mode is a value in bytes, the magic; the workload has no such boundary |

**(b) is recommended.** It is the smallest change, it deletes code, and it
writes down what is already true: a parent's constraints are compiled from
the child's tape (AGENTS.md §2), and the tape carries everything of the
child's mode a parent reads. (c) would carry a type distinction that no
reader uses; (a) would make the type system track it at great cost.

**What (b) gives up.** `ProverSetup::<K, M>::prove(children: [Child<M>; K])`
statically refuses a child of the other mode today. After (b) it does
not. That check is weaker than it looks: a child of another artifact of
the same mode is not refused either, and either one makes a proof no
verifier accepts. §3.3 restores it as a stronger runtime check.

---

## 3. The design

### 3.1 The types after

```rust
// morps-artifact/src/artifact/pads.rs
/// An artifact's content, whatever its mode: what a parent reads of a child.
#[derive(Clone, Debug)]
pub struct Content { pub tape: Tape, pub arity: usize, pub application: Application, pub walk: WalkFacts,
                     pub geometry: Geometry, pub kinds: Kinds, pub query: QuerySet, pub dims: OpeningDims, pub hash: [u8; 32] }
/// `Content` read under `M`'s magic: decode, encode and admission; the file shape is `Content::file_shape`.
pub struct Artifact<M: PadMode> { content: Arc<Content>, mode: PhantomData<M> }
impl<M: PadMode> Deref for Artifact<M> { type Target = Content; }   // and DerefMut (Arc::make_mut), for the tests that edit one
impl<M: PadMode> Artifact<M> { pub fn content(&self) -> Arc<Content>; /* decode, encode as today */ }

// morps-artifact/src/calls.rs: code, run, values take `&Content`

// morps-snark/src/recursion/honest.rs
pub struct ChildShape { schedule, artifact: Arc<Content>, plan, middle, files, public }   // no `pcs`
pub struct Child { shape: Arc<ChildShape>, proof, z, run }
// plan, plan_in, views, own_views, gates, reloaded, child_run, dummy, transcript, hashes: no `M`

// morps-snark/src/recursion/case.rs
pub struct DeployedWorkload<const K: usize = 1> { .., children: [Child; K] }
impl CaseShape { pub fn over<const K: usize, M: LevelMode>(&self, w: &DeployedWorkload<K>, pcs: &Pcs<M::Pcs>) -> DeployedCase<M>; }

// morps-snark/src/recursion/setup.rs
pub struct ProofParts<'a, const K: usize, M> { w: &'a DeployedWorkload<K>, c: &'a DeployedCase<M>, .. }
pub struct ChainProof<const K: usize, M> { w: DeployedWorkload<K>, case: DeployedCase<M>, child: Child, .. }
struct Kept<M> { artifact: Arc<Artifact<M>>, pcs: Arc<Pcs<M::Pcs>>, art: Recorded<M>, .. }   // its content shared with its child shape
```

`DeployedCase<M>`, `CaseView<M>`, `Recorded<M>`, `Key<K, M>`,
`ProverSetup<K, M>`, `VerifierSetup<K, M>`, `Analytic<K, M>` and
`Found<M>` keep `M`: each is the level's own. `stand_in_proof::<M>` and
`stand_in_shape::<M>` keep it too: they prove or shape a level at `M`, and
return a mode-free `Child` or `ChildShape`.

### 3.2 Where the child's mode survives

| where | why it is a type there |
| --- | --- |
| `Artifact::<M>::decode` of the child's bytes | the magic, and L10's check that its leaves are salted exactly under a hiding mode |
| the child's own prover and verifier: `ChainProof<K, Mc>`, `ProverSetup<K, Mc>`, `stand_in_proof::<Mc>` | its sinks, its layout, its batch and its opening |

A child's proof file is parsed at the salt width its tape states
(`QuerySet::salted`: 16 bytes before each opened column, or none), the
fact §3.4 reads for its leaf class, which L10 binds to the magic.
So `FileShape` and `ProofFile::parse` name no mode. The decider likewise
holds an admitted artifact as its `Content` and its `ModeTag`: the magic is
read once, at admission, and nothing after it is generic in the mode.

A setup that loads a child of another mode from files decodes its artifact
at that mode and parses its proof at its content's file shape: the family
setups' `setup::role_child` ([`family-setup.md`](family-setup.md) §6.7).

### 3.3 The setup's own PCS, and the guard

At a fixed point the setup's child shape is its own artifact's, so
`child.pcs` doubled as the setup's own PCS. After (b) the setup holds it in
`Kept::pcs`, built where it is built today (`Pcs::of_artifact(art)` in
pass 1 of a setup, `setup::decode_roles`, or keygen's `Found::pcs`). `cache::reload` takes the
code from the setup's PCS, and `cache::admitted` checks the setup's PCS's
security, as today. The same object moves to another field; nothing it
computes changes.

`ProverSetup`'s one proving path (`prove`, `prove_step_files`) then checks, once a child, that the child's artifact is
the one the setup holds for its children
(`honest_assert!(child.artifact.hash == self.child.artifact.hash)`, a
32-byte comparison; a filler and a dummy carry the setup's child shape, so
theirs is). This replaces the
type check (b) removes, and also refuses a child of another artifact of the
same mode.

### 3.4 Why nothing branches on a mode

The one place a parent's code reads anything of a child's mode as a value
is the leaf class's `Salt`, read from `QuerySet::salted` off the child's
tape (`classes.rs:75`). It is a hash class's shape, like its payload
length, and it lays out a clear chain's leaves today. The child's
admission binds it to the mode: L10 refuses a tape whose leaves are salted
otherwise than its magic's PCS mode. So it is the child's tape describing
its hashes, not a mode flag.

---

## 4. Zero knowledge, per run and per value

### 4.1 A padded parent over a clear child

Every value of a child that a parent reads is a function of the child's
proof alone, or, for the flag, the prover's choice of real child or dummy
([`recursion.md`](recursion.md) §3.2). Each one enters the padded parent as
it does for a padded child:

| value of the clear child | where it sits in the padded parent | covered by |
| --- | --- | --- |
| its transcript, cap, leaves (unsalted) and path nodes | instances of the parent's Keccak table, inside `D` | the parent's hiding commitment |
| its `Aux` (its verifier's cells, among them its landing views `a`, `b`, which no free cell hides in the child) | the parent's `Aux` run | the parent's hiding commitment |
| its block: `Z`, its state, `U`, the vector values, the flag, the point cells | the parent's statement block | the parent's hiding commitment |
| its zero pads, its `K₁` and `K₂` with no cell, its hidden claim being the block's tensor | constant nodes of the child's tape, so public gates of the parent's `System` step; nothing of them is a cell | public: shape |
| its accumulator | owed claims folded at the parent's own challenges | public functions of public objects at the parent's points, as for a padded child |
| that it is clear | the parent's artifact: the group's leaf class is unsalted, its transcript shorter | public: shape |

- **Nothing of the child goes on the parent's wire.** The parent sends only
  its own schedule's messages, each with its own pad
  ([`zk-pads.md`](zk-pads.md) §13.2, Lemma Z); its schedule is a function
  of the child's shape, never of the child's values.
- **No product of two hidden values outside a checked relation.** The
  `System` step's products are the same at every child: `P = A·B`, sent
  and checked, and public weights ([`recursion.md`](recursion.md) §3.8).
- **The closure (AGENTS.md §4) is the parent's own** and does not read the
  child's mode: one commitment, every pad drawn before the first
  challenge, one pad a sent element.

So a clear child is as hidden inside a padded parent as a padded child is.
What the clear child's own proof would reveal standing alone does not
matter: it never stands alone, it is witness.

### 4.2 A clear parent over a padded child

A clear parent hides nothing. What it reveals of a padded child is its
witness for that child: the child's hashes, `Aux` and block, each a
function of the child's proof bytes ([`recursion.md`](recursion.md) §3.2),
and the child's flag. So a clear parent reveals no more about the padded
child's witness than the padded child's proof does, which is zero
knowledge on its own. It also reveals the flag, so whether the slot holds a
real child or a dummy; for `A`, whose proofs are never sent, that is
accepted.

**What the parent's statement must still do for the child's pads.** Only
what it does today. The padded child's pads are its own committed cells,
seen by the parent only through the child's accepted opening. The child's
compiled system carries the pad terms ([`zk-pads.md`](zk-pads.md) §12.2):
its relations' coefficients on pad slots, `K₁` and `K₂` with cells, the
evaluation, block and hidden-half claims each with a pad at coefficient
one, and the opening's mask constraints. All of it is the child's tape, so
the parent's `System` step arithmetizes it at either parent mode. Nothing
is added.

### 4.3 The ledger

[`accumulation-soundness.md`](accumulation-soundness.md) §4 gains no row.
Its row "not revealed … every child proof — the hiding commitment" covers a
child of either mode in a padded parent. Its caveat on the clear mode is that
the clear mode hides nothing of its own; a clear child
of a padded parent is witness, covered by the row above; a clear parent's
view holds its padded child's proof and flag and nothing else of it.

---

## 5. Soundness

### 5.1 What the `System` step checks of each child

The `System` step is one run over every child, its rows compiled from each
child's tape ([`recursion.md`](recursion.md) §3). What it checks of a
child's opening batch ([`recursion.md`](recursion.md) §11; `pads::batch`):

| constraint of the child's batch | padded child | clear child |
| --- | --- | --- |
| the evaluation claim | `x_e` as sent, its pad at coefficient one | `x_e` as sent, no pad term |
| a block claim a statement claim | `φ` and its pad | `φ`, no pad term |
| `K₁`, `K₂` | row cells on the system pads | no cell: their constant nodes |
| the hidden half | `u_hid`'s tensors and `h_y`, against `y_hid` | the block's tensor, against `y_hid` |
| the opening's mask constraints | present ([`zk-lincheck.md`](zk-lincheck.md) §2) | absent: no mask region |
| the row half's terminal, the decided rows | gated by the flag | gated by the flag |

Each row is gates of the child's tape. **Nothing a padded child needs is
skipped for a clear one, or the reverse,** because no step is chosen by
mode: what the parent checks is what the child's verifier checks, read off
the child's tape. Neither mode has a part round, and neither squeezes `ρ`.

### 5.2 The query half

The `Query` and `Path` steps read the child's query set
([`recursion.md`](recursion.md) §11): its dims, its leaf rows, whether its
leaves are salted, its paths. For a clear child the opened column is the
witness rows alone and the leaf unsalted; for a padded one the column
holds the mask and query-padding rows and the leaf carries its salt in
lane 16. Both are one query set each, one step a group.

### 5.3 The induction

[`accumulation-soundness.md`](accumulation-soundness.md) §3.10 runs over
the tree of proofs. With mixed modes the tree is typed: each node's
relation is its own mode's (Theorem S of [`zk-pads.md`](zk-pads.md) §13.3,
whose pad terms vanish at the clear mode). A node's relation says that its
child's verifier accepts, which is the child's tape at either mode, so no
node's argument reads its neighbour's mode (*reasoned*). Extraction of a
clear child is A2 on a plain opening, the easier case of §3.7 there.

---

## 6. The hash layout

Per mode, inside a group, everything is the child's tape's, and the groups
are separate already ([`lowering.md`](lowering.md) §5.2):

| item | clear child | padded child | per group already |
| --- | --- | --- | --- |
| leaf class | unsalted, shorter column | salted, salt in lane 16 | G3 |
| transcript class | the clear schedule: through the system the same, then the opening's shorter row half | the padded schedule | G3 |
| fixed-bytes claims, framing and label vectors | the clear schedule's | the padded schedule's | G4 |
| zero claims (`QuerySet::zeros`) | its nonces' and grinds' | the same kinds | G4 |
| the flag's scale | `Live::group` | `Live::group` | G5 |
| `ρ`, challenge indices | no `ρ`; indices from the tape | no `ρ`; indices from the tape | — |

Nothing else in the region is per mode.

---

## 7. The validity flag and the dummy

A child of either mode has its flag `v_c` in the parent's block, and the
flag gates its decided rows and its key's ties and scales its hash
constants ([`recursion.md`](recursion.md) §8). The clear mode keeps
the flag as a committed cell with the same rows.

The dummy of a group is `honest::dummy(shape, sc, (lay, g), keyed)` over
that group's child shape: a zero transcript, its classes the group's own.
After (b) it is mode-free, so a clear group's dummy in a padded parent and a
padded group's dummy in a clear parent are the same function. Neither test
level of §11 holds a dummy unless §14 decision 4 asks for it.

---

## 8. Keys

Nothing changes. Both children are proved under the parent's key by the
placeholder harness ([`recursion.md`](recursion.md) §7.4,
[`lowering.md`](lowering.md) §5.7): the level is recorded once under the
zero key, `K` is its artifact's hash, and the children are proved again
under `K`. A clear `S` child comes from
`ProverSetup::<1, Clear>::from_key(..).under(K).first(seed)`; the padded
base child from `fixtures::base_child(LABEL, &K, ..)`.

---

## 9. What does not move

For every existing key, at either mode, no artifact, CART file, prover key,
proof or key byte moves:

- (b) deletes a phantom type parameter from the child-side types and from
  ten functions; no body read it;
- the setup's own PCS moves from `ChildShape::pcs` to `Kept::pcs`; at a
  fixed point it is the same object, built by the same call;
- the guard of §3.3 holds for every proof a setup makes today.

Proved by the pins: `S`, `S₂`, clear `S` and `S₂`, the deployed proof, the
two-group level, the Python KATs, and the `prover_memory` budgets (the
content stays shared between a setup and its child shape through
`Arc<Content>`).

`LevelMode::deployed` and the finder's search are untouched: the test
levels are not fixed points. The finder changes only mechanically:
`find_case_over` takes a mode-free workload, and `Analytic` and `Planned`
hold their own PCS (§3.3).

---

## 10. Families

(b) is also the shape stage 2 needs. A family setup holds child sides of
another artifact and another mode (`P`'s setup holds an `A` child side);
today's `ProverSetup<K, M>` cannot, since its child shape is its own
artifact's at its own mode. After (b) a child side is a `ChildShape`, and
only its loader is typed by its mode (§3.2).

---

## 11. The test levels

Both are proved through the harness (`chain::proof_in`) at a stated shape,
the finder's over their children (`find_case_over::<K, M>`), as
`a_level_of_two_groups_verifies_and_is_decided` is.

| level | mode | groups | children |
| --- | --- | --- | --- |
| `P` over `A` | padded | one, arity 1 | a proof of clear `S` |
| `A` over `A`, `P` | clear | two, arity 1 each | a proof of clear `S`; the padded base child `B` |

Each is proved, verified natively, recorded again over its proof (the
recorded artifact the derived one), decided from files under its key, and
its proof file swept for tampers by the decider. Beside that:

- the padded level: its layout's zero-knowledge facts
  (`Layout::check_zk::<Pads>`), its tape's hidden-degree bounds
  (`audit::hidden_degree_bounds`), and `tampers` (each committed value of
  its child moved, refused);
- the clear level: `the_stacked_run_refuses_a_lie_in_either_group` run
  again over its mixed workload.

**Predicted accumulators.**

| level | own claims | owed objects | predicted |
| --- | --- | --- | --- |
| padded over clear `S` | unpack, map, `V`, `level.system_0` (clear `S`'s), `R` | `unpack_{S_c}`, `fr_{S_c}`, `lb_{S_c}` | `(5, 3)` |
| clear over clear `S` and `B` | unpack, map, stacked `V`, `sys_{S_c}`, `sys_B`, stacked `R` | group 0: `unpack_{S_c}`, `V_{S_c}`, `R_{S_c}`, `fr_{S_c}`, `lb_{S_c}`; group 1: `unpack_B`, `fr_B`, `lb_B` | `(6, 8)` |

- **The padded level.** The child's claims on the map and on its own
  `level.system` join (`Chain`, `Fold(0)`). Its claim on `R_{S_c}` joins:
  `R`'s content and cube are functions of the child's tape alone, which is
  why stage 1's `R_0` was `R_S` ([`stacked-groups.md`](stacked-groups.md)
  §8). Its claim on `V_{S_c}` joins only if the level's master dims are
  clear `S`'s (box `2^5 × 2^9`; *predicted* to hold, since the level's
  child is smaller than padded `S`'s and padded `S` fits that box). If they
  differ the count is `(5, 4)`. The unpack matrix never joins at a test
  shape: the level's `Aux` capacity is its child's `Aux`, not clear `S`'s
  declared 5,182, so `D` sits elsewhere.
- **The clear level.** The same objects by group as the measured padded
  two-group level ([`lowering.md`](lowering.md) §5.6): the modes move no
  object.

**Pins.** For each level its stated PCS shape (asserted to be the
finder's), its accumulator, and its census line (`census_line`: gates,
terms, `p_len`, `level.system` dims and nonzeros, cells, block, pads,
stream and proof bytes, `Aux` as a child). Each is a new pin; none moves.

---

## 12. Build plan

Each step compiles and passes its tests alone.

| step | change | tests it adds or keeps green | lines (*estimate*) |
| --- | --- | --- | --- |
| 1 | `morps-artifact`: `Content` split out of `Artifact<M>`, `Deref`, `DerefMut`, `into_content`; `calls::{code, run, values}` over `&Content` | the workspace's fast tier; every artifact pin (no byte moves) | +35, −15 |
| 2 | the child as data: `ChildShape`, `Child`, `DeployedWorkload<K>` without `M`; `ChildShape::pcs` deleted; `Kept::pcs`, `Analytic::pcs`, `Planned::pcs`; `cache::reload` and `admitted` on the setup's PCS; `CaseShape::over`, `deployed_case_in`, `find_case_over`, `ProofParts`, `ChainProof`, `proof_in` with the workload mode-free; the sibling PCS check of `case.rs:167` deleted (the schedule check beside it remains); the guard of §3.3; turbofish where the parent's `M` was inferred from the workload | the full tier: fast tier, `fixed_point`, both `prover_memory`, `end_to_end`, doc tests; every pin unchanged | +25, −75 |
| 3 | the padded level over a clear `S` (`fixed_point::a_padded_level_over_a_clear_child_verifies_and_is_decided`, its shape and census pinned) | the new test; `fixed_point` | +90 (tests) |
| 4 | the clear level over a clear `S` and the padded base child (`fixed_point::a_clear_level_over_two_modes_verifies_and_is_decided`); the stacked-run lie test's body taking its workload, run over both two-group workloads | the new test, the stacked-run test at both workloads; `fixed_point` | +80, −10 (tests) |
| 5 | docs: this doc to "built" with its measurements; [`recursion.md`](recursion.md) §1, §3's opening, §3.9 and §9 ("every child is padded", "every proof is padded", stale since); [`lowering.md`](lowering.md) §5.7's last paragraph and §5.11; [`stacked-groups.md`](stacked-groups.md) §10; [`accumulation-soundness.md`](accumulation-soundness.md) §4's caveat and §3.10's typed tree; [`code-map.md`](code-map.md) if it names the types | docs build, intra-doc links | — |

About +60 and −90 lines of library Rust (steps 1–2), and +160 of tests.
Steps 1 and 2 could be one PR; 3 and 4 each prove one shape and can land
in either order.

**Prover cost.** No prover algorithm changes; the test levels are new
shapes of the existing prover. Nothing to count before building
(AGENTS.md §8).

---

## 13. Site inventory, by build step

`file:line` — what it assumes about the child's mode — what it becomes.

**Step 1 (`morps-artifact`).**

- `morps-artifact/src/artifact/pads.rs:24–44` — `Artifact<M>` holds its
  content beside `PhantomData<M>` — `Artifact<M> { content: Content, mode }`.
- `pads.rs:55–200` — `encode`, `decode*`, `emitted`, `file_shape`,
  `system_hash` on `Artifact<M>` — unchanged on `Artifact<M>`
  (`system_hash` moves to `Content`, mode-free).
- `morps-artifact/src/calls.rs:95, 109, 127` — `code`, `run`, `values` take
  `&Artifact<M>` and read `dims` and `tape` — take `&Content`; callers
  holding `&Artifact<M>` coerce.

**Step 2 (`morps-snark::recursion`).**

- `honest.rs:66, 101, 108` — `Child<M>` — `Child`.
- `honest.rs:149–160` — `ChildShape<M>` with `pcs: Arc<Pcs<M::Pcs>>` and
  `artifact: Arc<Artifact<M>>` — `ChildShape` with `artifact: Arc<Content>`,
  no `pcs`.
- `honest.rs:665, 694, 909, 919, 941, 955, 968, 1016, 1216, 1237` —
  `reloaded`, `child_run`, `plan`, `plan_in`, `views`, `own_views`, `gates`,
  `dummy`, `transcript`, `hashes` generic over `M`, reading only the tape —
  no `M`; `&Content` or `&ChildShape`.
- `case.rs:44, 61, 64` — `DeployedWorkload<K, M>`, `children: [Child<M>; K]`
  — `DeployedWorkload<K>`, `[Child; K]`.
- `case.rs:149` — `workload_in<K, M>` — `workload_in<K>`.
- `case.rs:167` — debug check that siblings' PCS layouts agree — deleted
  (the schedule check at `case.rs:164` covers what a parent reads).
- `case.rs:215–240` — `stand_in_shape<M>` returns `ChildShape<M>` with its
  PCS — returns `ChildShape`; its caller keeps the PCS.
- `case.rs:484` — `deployed_sc_over<M>` takes `&Artifact<M>` — takes
  `&Content`.
- `case.rs:579` — `CaseShape::over` ties `w`'s mode to the parent's PCS —
  `over<K, M>(w: &DeployedWorkload<K>, pcs: &Pcs<M::Pcs>) -> DeployedCase<M>`:
  **the coupling removed**.
- `case.rs:614` — `with_case_of<K, T, M>` — no `M`.
- `fixtures.rs:66, 84` — `workload_over`, `workload_grouped` generic over
  the children's `M` — no `M`.
- `fixtures.rs:121` — `base_child` returns `Child<Pads>` by default —
  returns `Child`, calls `stand_in_proof::<Pads>`.
- `fixtures.rs:147, 196` — `stand_in_proof<M>` builds `ChildShape<M>` with
  its PCS — keeps `M` for its own proof, returns `Child`.
- `fixtures.rs:276` — `deployed_case_in` ties the workload's mode to the
  case's — the case's `M` alone: **the coupling removed**.
- `finder.rs:189, 211` — `Analytic::child: ChildShape<M>`, `stats` reads
  `child.pcs` as `S`'s own — `child: ChildShape`, `Analytic::pcs`.
- `finder.rs:398–405, 475` — `Planned<M>::child` built with `proof_pcs` —
  `Planned::pcs` beside a mode-free child.
- `finder.rs:576` — `find_case_over` ties the workload's mode to the
  found case's — **the coupling removed**.
- `finder.rs:713` — `base_shape<M>` returns `ChildShape<M>` — returns
  `ChildShape` and its PCS.
- `setup.rs:62–74, 160, 174, 185, 255, 390, 443, 525, 574, 650` —
  `ProverSetup` reads `child.pcs` as its own PCS — reads `kept.pcs`.
- `setup.rs:418, 429, 468–531, 606–697` — `prove`, `prove_step`,
  `empty_slot(s)`, `filler`, `forged_child`, `children_of`, `states` over
  `Child<M>` — over `Child`; `prove` and `prove_step` gain the guard of
  §3.3.
- `setup.rs:752` — `VerifierSetup` takes its PCS from `child.pcs` — from
  `assembled`, which returns the PCS `child_side` built.
- `setup.rs:901–931` — `ProofParts<K, M>`, `with_proof_parts` with
  `w: &DeployedWorkload<K, M>` — `w: &DeployedWorkload<K>`.
- `setup.rs:954–966` — `ChainProof<K, M>`: `w: DeployedWorkload<K, M>`,
  `child: Child<M>` — `w: DeployedWorkload<K>`, `child: Child`.
- `setup.rs:1094–1104` — `Kept<M>::artifact: Arc<Artifact<M>>`, shared with
  the child shape — `artifact: Arc<Content>`, and `pcs: Arc<Pcs<M::Pcs>>`.
- `setup.rs:1143, 1165, 1184, 1220, 1230, 1238, 1270, 1288` — `run_atoms`,
  `proof_of`, `proved_in`, `prove*`, `assemble` over the workload's `M`;
  `assemble` puts the parent's PCS in the produced child — the workload
  mode-free; the produced child has no PCS.
- `cache.rs:391–405` — `reload<M>` reads `shape.pcs.code()` — takes the
  setup's code.
- `cache.rs:552–553` — `admitted` checks `child.pcs.reaches` — checks the
  setup's PCS.
- `cache.rs:608–642` — `child_side<M>` builds `ChildShape<M>` with `pcs` —
  returns the PCS beside a mode-free shape.
- `chain.rs:90, 139, 164` — `proof_in`, `record`, `filled` with the
  workload's `M` — the workload mode-free.
- Callers that inferred the parent's `M` from the workload
  (`tests/deployed_rate.rs:62–63, 139–141`, `examples/mem_phases.rs:580`,
  any `.over(..)` whose result type does not name `M`) — a turbofish.

**Steps 3–4 (tests only).**

- `tests/fixed_point.rs:3820–3851` — `two_groups`, `two_groups_workload`,
  `two_groups_shape` at one mode — two siblings per new level: its
  workload (a clear `S` child from `keygen_cached::<1, Clear>()`, with `B`
  for the clear level), its stated shape.
- `tests/fixed_point.rs:3928` — `the_stacked_run_refuses_a_lie_in_either_group`
  builds its own workload — its body takes the workload; run at both.

---

## 14. Risks and open questions

**Decisions wanted.**

1. Option (b), the child as data, over (a) and (c) (§2).
2. The name `Content` for the artifact's mode-free part, and `DerefMut`
   on `Artifact<M>` for the tests that edit one (else those tests edit
   `into_content()` and re-encode through `Artifact::<M>`).
3. The guard of §3.3 as `honest_assert!` in `ProverSetup::prove` and
   `prove_step`.
4. The children of goal 2: a clear `S` proof and the padded base child `B`
   (cheapest, the existing two-group level with group 0's mode and the
   parent's flipped), or a clear `S` and a padded `S` (both with a `System`
   step of their own, a larger level). Whether either test also holds a
   dummy slot, which no two-group test exercises yet.
5. One PR for steps 1–2, or two.

**Risks.**

- **A coupling not read.** The inventory is from reading; a site that
  assumes a child's PCS equals its parent's may surface at build. Steps 1–2
  are type-level, so a miss is a compile error or a moved pin, not a
  silent change.
- **The `V` join of §11** is predicted, not computed. A different count is
  explained and pinned, not fitted.
- **The Python mirror** has no two-group fixture and gains no mixed-mode
  one.

**No new protocol design** is needed for either goal (§4, §5): every
difference between the modes that a parent sees is in the child's tape,
and the parent's steps are already compiled from it.

---

## 15. Not checked

- The typed-tree induction of §5.3 beyond the argument given.
- A child of another mode loaded from files by a setup (§3.2): stage 2's.
- A dummy in a padded parent of a clear group, and a dummy of the clear
  group in either parent; the only dummy tried is §16's.
- That a clear level's flag must be a committed cell rather than a
  constant.
- The Python mirror, which knows no mixed level.
- Prover time and memory of the two test levels beyond the meter's print.

---

## 16. As built

**Where it lives.** `morps_artifact::artifact::Content`, held by
`Artifact<M>` as an `Arc` (`Artifact::content`), with `Deref` and
`DerefMut` (`Arc::make_mut`): `DerefMut` was kept because about fifteen
tests edit a decoded artifact's tape, walk or application in place and
re-encode it, and a method would have touched each of them for the same
capability. `morps_artifact::calls::{code, run, values}` take `&Content`.
`honest::{Child, ChildShape}` and `case::DeployedWorkload<K>` name no mode;
`setup::Kept::pcs`, `finder::Analytic::pcs` and the finder's candidate's
`pcs` hold each level's own PCS; `cache::admitted` takes it, and a group's
reload its role's code (`setup::GroupSide`). The guard of §3.3 is in `ProverSetup`'s one proving path.

**Where it differs from §3 and §12.**

- `Artifact<M>` holds its content in an `Arc`, so a setup keeps its typed
  `Arc<Artifact<M>>` (for its file shape) and its child shape the same
  content; no `into_content`.
- `fixed_point`'s tamper sweep helper (`proof_format::tamper::sweep`) learned
  the clear mode: its file shape is the admitted mode's, without salts.
- The stacked-run lie test's body is `stacked_run_refuses_lies`, run over
  the padded and the mixed two-group workloads.
- Callers whose level's mode was inferred from the workload name it:
  `find_case_over::<K, M>`, `deployed_case_in::<K, M>`,
  `CaseShape::over::<K, M>` in two tests and an example.

**Pins.** No existing pin moved: after the type change the workspace's
tests and `fixed_point` passed with no literal rewritten. New, in
`fixed_point`: each level's stated shape (asserted to be the finder's),
its accumulator and its census line.

| level | stated shape `(n_rows, p_rows, l_rows, log_rows, log_cols, grind)` | census |
| --- | --- | --- |
| padded over clear `S` | `(31, 25, 5, 5, 9, 16)`, `2^15` domain, 31 queries | gates `(2983, 12, 1113)`, `p_len` 2308, pads `(2019, 65)`, acc `(5, 3)` |
| clear over clear `S` and `B` | `(55, 54, 1, 6, 9, 14)`, `2^15` domain, 31 queries | gates `(3534, 12, 562)`, `p_len` 2665, acc `(6, 8)` |

**What verifying a clear child costs a padded parent** (*measured*,
`check-release`, the levels' own prints):

| level | own `Aux` | verifier muls | FS blocks | proof B | stream B | `D` bits | committed rows | acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| padded over padded `S` (`S` at depth 3) | 5,474 | 7,357 | 933 | 73,912 | 48,624 | 1,034,688 | 34 | `(5, 2)` |
| padded over clear `S` | 5,437 | 7,338 | 947 | 72,776 | 48,976 | 975,040 | 31 | `(5, 3)` |
| padded over padded `S` and `B` (pinned) | 6,604 | 8,932 | 1,067 | 95,176 | 55,504 | 1,988,288 | 63 | `(6, 8)` |
| clear over clear `S` and `B` | 6,247 | 8,505 | 1,059 | 89,960 | 54,752 | 1,928,640 | 55 | `(6, 8)` |
| clear over clear `S` and a dummy `B` | 6,247 | 8,505 | 1,059 | 89,960 | 54,752 | 1,928,640 | 55 | `(6, 8)` |

- A clear child costs a padded parent 37 fewer `Aux`, 19 fewer
  multiplications, 1,136 fewer proof bytes, 59,648 fewer `D` bits and three
  fewer committed rows than a padded `S` child: its transcript, leaves and
  `Aux` are smaller. It costs 14 more FS blocks and 352 more stream bytes,
  all in the statement folds (44 blocks against 28): its claim on the
  unpack matrix does not join (below), one more fold.
- The clear two-group level against the padded one changes the parent's
  mode and group 0's child's at once, so its differences are not one
  child's cost.

**Owed objects against the prediction.**

- Padded over clear `S`, `(5, 3)` as predicted: joined `R`, `V`, the map and
  `level.system`; owed the unpack matrix (folded on its own) and the
  framing and label contractions. `V` joined: the level's master dims are
  clear `S`'s, `(23, 21)`. Against `S` at depth 3, `(5, 2)`, the one more
  owed object is the unpack matrix, which joins at the fixed point.
- Clear over clear `S` and `B`, `(6, 8)` as predicted: joined the map and
  both `level.system`s; owed group 0's `unpack`, `V`, `R` and its two
  contractions, and group 1's `unpack` and two contractions, as the padded
  two-group level owes.

**Zero knowledge, as tested.** On the padded level over a clear child the
layout's zero-knowledge facts (`Layout::check_zk::<Pads>`: the pads, the
block, the free cells, the system run and the witness disjoint and in the
grid, with the random row) and its tape's hidden-degree bounds
(`audit::hidden_degree_bounds`) hold. They are the parent's own checks; that
every value of §4.1's table sits where the table says is the code read,
not a test of its own.

**Soundness, as tested.** Both levels verify natively, record the
artifact their shape derives, are decided from files under their keys and
refuse a sampled tamper sweep over their proof files (359 and 354 files).
The padded level refuses each committed value of its clear child moved
(`tampers`, 15 cells). The stacked run of the mixed workload refuses the
lies of `the_stacked_run_refuses_a_lie_in_either_group` over the whole
verdict (`the_stacked_run_of_two_modes_refuses_a_lie_in_either_group`).

**The dummy at two groups.** The clear level over a clear `S` and group 1's
dummy (`honest::dummy` of the base child's shape, flag zero) is the same
artifact, proves, verifies natively and is decided from files. No tamper
sweep is run over it.
