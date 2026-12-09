# The family key: a manifest, a group list and family admission

**Status: design agreed, (Y) chosen; built through Y4
(2026-11-27), §16 says where the build differs.** Built: the manifest and
its key (§2, §3), the group list (§4, `MORPSA20`/`MORPSC20`), family
admission in both deciders (§7, F1–F8), `Expected::role`, manifests in
every directory (§8), and `VerifierSetup::of_family` for a level whose
groups name its own role or one group over a fixed point of another role
(§9.1). This document covers the family
manifest and its key, the level part's group list, family admission in the
Rust and Python deciders, and enough of the setups to load a two-group
artifact from a family directory. The joint keygen and a family
`ProverSetup` are stage 3; the types here are shaped for them (§9.3). §10
is the decision this proposal puts to the owner, (X) or (Y). Statements
marked *read* are from the code; *reasoned* ones are arguments not yet
run.

---

## 0. In brief

- **A family** is a fixed list of artifacts by **role**, an index. Its
  **manifest** is a small file, `MORPSF01`, listing each role's artifact
  hash in role order. The **family key** is the fresh-sponge hash of the
  manifest's bytes under a new domain, `0x15`.
- **The key is absorbed where the key is absorbed today**: the public
  item's first 32 bytes. No tape node, transcript layout, circuit row or
  CART file moves for it ([`recursion.md`](recursion.md) §7.4: the shape
  does not see the key).
- **The level part gains a group list**: per group its role, its arity,
  its children's mode and its `Aux` capacity. It replaces the arity and
  the walk's capacity. A group names its children's artifact by role,
  never by hash, so mutual recursion has no hash cycle.
- **The decider admits a family**: the manifest, every role's artifact,
  the union of their CART files. Before anything runs it checks that the
  proof's key is an admitted family's, that the header's artifact is a
  role of it, and that it is the role the caller expects.
- **A setup loads a group's children from its role's artifact**, not from
  its own artifact. That is what lets `VerifierSetup` load the two-group
  test level.
- **Recommended: (Y), one encoding for all** (§10). Every artifact moves
  to `MORPSA20`/`MORPSC20` and every key is a manifest hash; every key and
  proof pin moves once, in one commit, after two commits that move none.
  (X) keeps the bytes of the self-verifying artifacts only, at the cost of
  two level-part layouts and a key defined by cases, forever.

---

## 1. Terms

| term | meaning |
| --- | --- |
| **role** | an index `r` into a family, `0 ≤ r < n`; `RoleId(u32)` |
| **manifest** | the list `H(A_0), …, H(A_{n−1})`, role `r`'s artifact hash at position `r` |
| **family key** `K` | the hash of the manifest's bytes (§3) |
| **group** | the children of one artifact in a level's slot order ([`lowering.md`](lowering.md) §5) |
| **stand-in group** | a group whose children are stand-in data, not proofs of an artifact: the base child's duplex opening. It has no `System` step and its role is `NONE` |
| **family directory** | the manifest, every role's artifact, the union of their CART files, and for a prover each role's prover key |

`H(A)` is the artifact hash of [`verifier-artifact-format.md`](verifier-artifact-format.md)
§8, unchanged. A family of one role is `S` or `S₂`: one artifact whose one
group names role 0, itself.

The index's type is `morps_artifact::family::RoleId`, a name distinct
from `morps_snark::recursion::lower::Role`, the role of a numbered matrix.

---

## 2. The manifest

### 2.1 Format

`MORPSF01`, all integers little-endian, no padding:

| field | bytes | contents |
| --- | --- | --- |
| magic | 8 | `MORPSF01` |
| `n` | 4 | roles, at least 1 |
| hashes | `32·n` | `H(A_r)` for `r = 0 … n−1` |

Nothing follows the last hash. The file is `12 + 32n` bytes.

### 2.2 Rules

| rule | the check |
| --- | --- |
| **F1** the bytes | the magic; `n ≥ 1`; exactly `32n` bytes after `n`, nothing after them |
| **F2** one artifact a role | no hash twice: two roles of one artifact would be one verifier under two names |

A decoder refuses a manifest that breaks either, by its name
(`FamilyError::{Bytes, Twice}`, Python `ManifestError(rule)`).

### 2.3 Role order is the family's, not sorted

The role order is part of the family's definition, fixed by whoever
defines the family (for an application's family, `A = 0`, `P = 1`).
It cannot be sorted by hash: a group names its role by index, so sorting
would make each artifact's bytes depend on the order of the hashes, which
depend on the bytes. That is the cycle the index exists to avoid.

### 2.4 No names and no labels

A role's name (`A`, `P`) is the application's constant, not the
manifest's: a name hashed into the key and checked by nobody is a free
field (`AGENTS.md` §10). A role's transcript label is not in the manifest
either. It is bound where it is bound today: a parent's label vector,
a CART file its declared table names, fixes its children's label (§5);
the outermost proof's label is the caller's (`Expected::label`). §15 asks
whether the manifest should carry labels.

---

## 3. The family key

### 3.1 Definition

$$ K = \mathrm{SHA3\text{-}256}\big(\mathrm{framed}(\mathtt{0x15},\ \mathrm{bytes}(M))\big) $$

the fresh-sponge hash of [`hash-function.md`](hash-function.md) §4.1 over
the manifest's whole bytes, magic and count included, under the new domain
`0x15`, `morps_hash::domain::FAMILY` (free today; `0x10`–`0x14` and `0x16`
are taken). In code, `Framed::new(domain::FAMILY)`, `absorb`, `finish`; in
Python, `sponge.fresh_hash(0x15, data)`. §4.1's single-block zero-fill
loss does not reach it: the count fixes the length, so no valid manifest
is a zero-extension of another.

Under (X) the definition is by cases at `n = 1` (§10.1).

### 3.2 Where it is absorbed

In the public item's key slot (`channel::public_item(K, π, σ)`,
`Transcript::keyed`, [`transcript.md`](transcript.md) §2.1), exactly where
`H(A)` is today. Nothing else is absorbed. The tape reads it as inputs 0
and 1, as today. Every proof of every role of a family runs under `K`;
its header names its own role's artifact hash beside it
([`proof-format.md`](proof-format.md) §3.1 already carries both).

### 3.3 What it binds (the soundness obligation)

The threat is Fiat–Shamir diagonalization: a prover who picks the circuit
after seeing challenges. Today's argument ([`recursion.md`](recursion.md)
§7.1, [`verifier-artifact-format.md`](verifier-artifact-format.md) §8,
§10.4) is that every challenge depends on `H(A)`, which commits to every
byte of `A`, every CART digest its tables name and so every generated
matrix.

The family argument is that chain extended by one link, *reasoned*:

1. `K` determines the manifest (SHA3 collision resistance; the count and
   the magic are hashed).
2. The manifest determines each role's `H(A_r)`, which determines `A_r`'s
   bytes, its tape, its declared and matrix tables, and so every CART file
   of every role by content hash.
3. Every proof under `K` absorbs `K` before its first message, so every
   challenge of every proof of every role depends on every verifier and
   every generated matrix of the family.
4. A child's verifier is fixed by its parent's content (§5), and the
   child's key rows force the child onto the parent's `K`. So every proof
   in a tree under `K` ran a verifier `K` names, at challenges that depend
   on all of them.

A diagonalizing prover needs a second manifest of the same key. What is
not bound: the outermost label (the caller's, as today) and the group
list's roles, which no verifier reads (§4.4).

**Domain separation from the artifact hash.** `H(A)` is a transcript
call: its first block carries `0x03` (an opaque-bytes item) at rate byte
128; `K` carries `0x15` there. No fresh-sponge domain collides with a
transcript call ([`hash-function.md`](hash-function.md) §5), so no key
equals an artifact hash but by a SHA3 collision. That is what makes (X)'s
case split sound (§10.1).

---

## 4. The group list in the level part

### 4.1 Format

The level part's first field, `arity`, becomes the group list, and the
walk loses `capacity`:

| section | contents |
| --- | --- |
| **groups** | `u32` `G`; then per group, in group order: `role`, `arity`, `mode`, `capacity`, 4 × `u32` |
| application | `lg_rows`, `lg_t`, `hashes`: 3 × `u32` (unchanged) |
| walk | `eval_slot`, `n_block`: 2 × `u32`; then `block_slots`, `n_block` × `u32` |
| geometry record | unchanged |

| field | meaning |
| --- | --- |
| `role` | the group's children's artifact, an index into the family; `NONE = 0xFFFF_FFFF` for a stand-in group |
| `arity` | `K_g`, the group's children, at least 1 |
| `mode` | the children's mode: `0` padded, `1` clear |
| `capacity` | the cells the group's last child's `Aux` block is committed at (`AuxBlock::capacity`, [`lowering.md`](lowering.md) §5.3); `0` exactly for a stand-in group |

The level's arity is derived, $$ K = \sum_g K_g , $$ and `G = 0` is a
level with no workload (`NoStatement`). Size: `4 + 16G` bytes against
today's 8 (arity and capacity), so 12 more at one group.

### 4.2 Rule L16, the groups

| rule | the check | Python |
| --- | --- | --- |
| **L16** the groups | every group's `arity ≥ 1`; `mode ∈ {0, 1}`; `role = NONE` exactly when `capacity = 0`; a list that runs past the bytes is `Truncated` | yes |

L16 is checked where the arity is today in §11's order: L1, L10, L11,
L16, L13, L14, the geometry, L9. It needs nothing outside the artifact.
Whether a role is in the family is admission's (F5, §7).

### 4.3 Who writes it

`morps_snark::artifact::emit` writes it from the statement and the roles
it is handed:

- `Statement::groups() -> Vec<GroupShape { arity, capacity, mode }>`
  replaces `Statement::arity` and `Statement::capacity`. `RegionStatement`
  answers from its layout's walks (`HashLayout::groups[g].arity`, the
  walk's query set's `salted` for the mode) and each group's `Aux` block;
  `NoStatement` answers `[]`. Protocol code names no family.
- The roles are the caller's: `emit(tape, pcs, ctx, roles: &[RoleId])`,
  `zip_eq` with the statement's groups. The fixed point's callers pass
  `[RoleId(0)]`, the stand-in level `[RoleId::NONE]`, a setup re-recording a
  loaded artifact the artifact's own roles.
- The audit (`morps_snark::artifact::audit`) holds the list's
  `(arity, capacity, mode)` to the statement's, as it holds the arity
  today. It cannot check a role: roles are the family's.

### 4.4 Who reads it

No verifier: the tape is the verifier, at any group count
([`verifier-artifact-format.md`](verifier-artifact-format.md) §13). A
setup reads every field (§9). Family admission reads `role` and `mode`
(§7). A wrong role is caught by the setup's rebuild, not by the decider;
the decider's verdict does not depend on it.

---

## 5. The child's slot

**The key rows are unchanged** ([`recursion.md`](recursion.md) §7.2):
"my child ran under my key" now reads "under my family's key". No row,
tape node or matrix moves.

**What pins a child to its role's artifact** (*read*, at `d8739d7d0`):

| what | where | what it fixes |
| --- | --- | --- |
| `level.system_g` | the parent's declared table at `3 + g` (`lower::Matrices::system`), which is the child's own `system_hash()` (`cache::child_of` refuses a store whose `level.system` is not the artifact's) | the child's compiled verifier |
| `V`, `R` | one stacked object each, rebuilt from each group's plan (`honest::plan` of the child's artifact) | how the child's verifier reads its committed block |
| the framing and label vectors | `fr_g`, `lb_g`, CART files in the parent's declared table (`morps_iop::keccak::region::fixed`, `Kind::Label`, `Kind::Framing`), keyed `(group, kind)` (G4) | the child's transcript's layout and its label bytes |
| the hash layout | the group's walk (`HashLayout::of_placed` over the child's tape) | the child's schedule: classes, blocks, query set |

So a proof is accepted in group `g`'s slot exactly when it is an accepting
transcript of role `r_g`'s verifier, at the label `lb_g` fixes and the key
`K`. **An `A` proof is not accepted in a `P` slot** unless it is also an
accepting `P` transcript at `P`'s label: two roles with different
schedules or systems cannot. Two artifacts with equal tapes and different
level parts would be one verifier under two names; F2 does not refuse
them, and it is harmless, the verifier being the same.

The label alone does not keep an `A` proof out of a `P` slot: the label
vector pins the label, but the two-group test runs both groups under one
label (`LABEL`), so the label does not separate them; the system, the
views and the framing do.

---

## 6. The proof header and `Expected`

**The header does not change**: `MORPSP01`, `artifact = H(A_r)`, `public =
K ‖ π ‖ σ` (the family's `n_π` parameter elements,
[`network-parameters.md`](network-parameters.md) §2.2), `label`. Under a family of more than one role the two hashes
differ; under (Y) they differ at every proof.

**`Expected` gains the role**:

```rust
pub struct Expected<'a> { pub label: &'a [u8], pub params: &'a [u8], pub state: State, pub role: RoleId }
```

A caller states which role's proof it accepts, because a state means
different things at different roles. Without it a decider admitting
`{A, P}` would accept an `A` proof where its caller wanted a `P`. The header's key selects the family among the admitted ones,
as the header's artifact hash selects the artifact today; a deployment
admits one family (`morps::Verifier`). A family of one is `RoleId(0)`.

---

## 7. Admission and the decider

### 7.1 The API

```rust
impl Decider {
    pub fn admit_family(&mut self, manifest: &[u8], artifacts: &[&[u8]]) -> Result<[u8; 32]>; // K
    pub fn admit_dir(&mut self, dir: &Dir) -> Result<Vec<[u8; 32]>>;                       // every family of a directory
    pub fn admit(&mut self, bytes: &[u8]) -> Result<[u8; 32]>;                            // admit_family of a manifest of one; the artifact's hash
    pub fn family(&self, key: &[u8; 32]) -> Result<&Manifest>;
}
```

`admit` stays, as `admit_family(Manifest::one(H(bytes)).encode(), [bytes])`:
one implementation (`AGENTS.md` §2), and the many tests that admit one
artifact keep their call. It returns the artifact's hash, which
`admitted` takes, as it does today; `admit_family` returns the key. `admit_stored` becomes `admit_dir`. The decider
holds `artifacts: H(A) → (Admitted, Prepared)` as today and
`families: K → Manifest`. An artifact in two families is admitted once.

**Every role is admitted.** Family admission admits each role's artifact
as `admit` does today (decode at its magic's mode, the `undecided` rule,
every matrix resolved). A family whose member does not admit is refused
whole: the key commits to every role, and a decider of `P` reads `A`'s
files anyway. R1 (§15) is the one risk this rule carries.

### 7.2 The rules, in order

| rule | refused | Rust | Python |
| --- | --- | --- | --- |
| F1, F2 | the manifest's bytes, a hash twice | `Error::Manifest(FamilyError)` | `ManifestError` |
| **F3** stored under its key | a directory's manifest not named `<hex K>.morpsf` | `Error::BadArtifact` (as an artifact under another name today) | `BadName` |
| **F4** the roles are the artifacts | a role whose artifact is not handed in; an artifact handed in that is no role | `Error::MissingRole(r)`, `Error::NotInFamily(h)` | `MissingRole`, `NotInFamily` |
| each role admits | as `admit` today | `Error::Artifact`, `Undecided`, `UnknownMatrix` | as today |
| **F9** one parameter count | a role whose tape reads another count of network parameters than role 0's ([`network-parameters.md`](network-parameters.md) §3.4), before the groups | `Error::ParamCount { artifact, expected, found }` | `FamilyError` rule `F9` |
| **F5** a group's role is the family's | `role ≥ n`, `role ≠ NONE` | `Error::GroupRole { artifact, group }` | `GroupRole` |
| **F6** a group's mode is its role's | `mode` is not the mode of role `r`'s magic | `Error::GroupMode { artifact, group }` | `GroupMode` |
| **F8** a group's role is its children's verifier | the roles' `system_hash()`es are not in the parent's declared table in group order (below) | `Error::GroupSystem { artifact, group }` | `GroupSystem` |
| **F7** the proof is the family's | at `decide`, before the label: the header's key is no admitted family's; the header's artifact is not a role of that family; the role is not `Expected::role` | `Error::Key { found }`, `Error::NotInFamily(h)`, `Error::Role { expected, found }` | `KeyMismatch`, `NotInFamily`, `RoleMismatch` |

Then, as today, the label, the state and the run. F7's key check replaces
"the key is the artifact's hash" in `walk_in` (`run.rs:637`) and Python's
`_run` (`interp.py:388`); `Error::Key` loses its `expected` field, since no
single key is expected.

**F8, a group's role is its children's verifier** (built).
Each group `g` with a role names, in the parent's declared table, the
compiled system of its children (`level.system_g`); role `r_g`'s artifact
exposes its own as `Content::system_hash()`. *Read* at the deployed level
over `B` (a probe, 2026-11-27): the parent's declared table holds `B`'s
`system_hash()` at index 3 (`lower::Matrices::system(0, 1)`), and the
parent's own system is not in its own table. F8 is a comparison of those
hashes and needs no matrix: **the roles' systems appear in the parent's
declared table in group order**, each after the one before. It does not
name index `3 + g`, which is the recursion's numbering, so the decider
stays free of it (`AGENTS.md` §6). It refuses a swap of two roles of one
mode (§11 test 7, `Error::GroupSystem`). What it leaves is a parent whose
table holds two roles' systems and whose list names them in the right
order but at the wrong groups' arities or capacities. No verifier reads
either; the setup does, and refuses them: an arity other than its `K`,
and a last capacity other than the one the unpack matrix's `D` start
leaves (`setup::shaped`). A group's capacity before the last one has no
check yet: it moves no byte of the tape, and the two-group setup that
would read it is stage 3's (§16).

### 7.3 What it decides

Any proof of any role of an admitted family, from that role's artifact,
with every call answered from the store, which holds the union of the
roles' CART files. So the decider decides owed claims on any family
object: `P`'s claims on `V_A` resolve because `A`'s files are in the store.

### 7.4 Python

`python/morpsa` mirrors every rule: `family.py` (the manifest's codec and
key, F1, F2), `artifact.py` (the group list and L16; the magics),
`interp.Decider.admit_family` and `decide(data, label, role, …)` (F3–F7),
`loader.decider_for` (reads `.morpsf`), `sponge.py` (domain `0x15`). Each
refusal is an exception whose `rule` is the table's name, so
`run_fixtures` holds Python to Rust's names as it does for the L rules.

---

## 8. Directories

| directory | holds | read by |
| --- | --- | --- |
| **key directory** (`cache::kept`, `target/fixed-point-cache/…`) | `<hex K>.morpsf`; each role's `<hex H(A_r)>.morpsa`; the union of the roles' CART files; each role's prover key `<hex H(A_r)>.<sha3(label)>.morpsk` | setups, the decider |
| **decider directory** (`Dir::read`) | one or more manifests, their families' artifacts, the CART files; no artifact outside every manifest | the decider |
| **a key bundle** (`MORPSD01`, [`proof-format.md`](proof-format.md) §3.7) | a key directory as bytes; the encoding is unchanged, it carries one more file | `morps` |

Every directory carries its manifest, a family of one included: one path,
no implicit family. `Dir` gains `manifests`; `cache::parts` becomes
`cache::family_parts(dir) -> Family { manifest, artifacts by role }`; the
prover key stays one a role, named by its artifact's hash, and its format
(`MORPSK18`) does not change.

---

## 9. Loading a two-group artifact

### 9.1 `VerifierSetup` over a family

```rust
impl<const K: usize, M: LevelMode> VerifierSetup<K, M> {
    pub fn of_family(family: &Family, role: RoleId, carts: &cache::Files, label: &[u8]) -> Result<Self, LoadError>;
}
```

`VerifierSetup::new(artifact, carts, label)` becomes `of_family` at a
family of one, role 0. What changes inside `assembled` and `shaped`
(`setup.rs:833–895`):

| today (one group, the child is the artifact itself) | over a family |
| --- | --- |
| `art.arity != K` refused | `Σ_g K_g != K` refused |
| one `layout_of(art, …)` at `art.arity` copies (`cache.rs:421`) | one a group: `layout_of(A_{r_g}, …)` at the group's `K_g`, then `HashLayout::stacked` |
| one `child_of(art, …)` | one a group over `A_{r_g}`, each its `ChildShape` and `ScConsumer`, then one `lower` over every group's step |
| the capacity inferred from the unpack matrix's `D` start less `K − 1` strides (`setup.rs:884–890`) | each group's capacity read off the group list, and the last group's end checked against the unpack matrix's `D` start, so the field reaches a check (`AGENTS.md` §10) |
| `case_shape(…, &[capacity])` | `case_shape(…, &capacities)` |
| `cache::admitted`: the child's rebuilt configuration declares the artifact's table ("the child's artifact is its parent's") | the parent's rebuilt configuration declares the parent's table; each child's declares its role's |

The children's mode is the group's `mode`, and it is the only
place a setup learns it ([`mixed-modes.md`](mixed-modes.md) §3.2): a
parent's types name no child mode, and a `ChildShape` holds the child's
`Arc<Content>` and no PCS. So `of_family` decodes role `r_g`'s artifact
with `Artifact::<Mc>::decode` at the group's mode (a `match` on the field
into the two typed decoders, the one place the mode is data, as
`Admitted::admit` is the decider's), keeps its `Content`, and builds the
group's child side from that. A role whose magic is not the group's mode
is refused there as at admission (F6). The setup's own PCS is its own
artifact's (`Kept::pcs`), never a child's.

### 9.2 The decider's admission and `cache`

`cache::{kept, found, family_parts}` read and write the manifest, and
`cache::{kept_family, found_family, keygen_family}` a family's
([`family-setup.md`](family-setup.md) §5.2): `found_family` validates
each role at its type (`cache::Validate`); `found` is it at a family of
one. `family_parts` refuses an artifact the manifest does not name. The test's family directory
(§11) is written by the test and read back through `Dir::read` (the one
IO), `Decider::admit_dir` and `VerifierSetup::of_family`.

### 9.3 What stage 3 adds, and why the types fit it

- **`Family`** holds the manifest and the artifacts' bytes by role,
  undecoded: roles differ in mode, so a typed `Recorded<M>` cannot sit in
  one list. Each consumer decodes the role it needs at that role's magic.
- **Keygen** outputs a `Family` and its key directory (`finder::FamilyKey`,
  built in F5 of [`family-setup.md`](family-setup.md)); a family `ProverSetup` is
  `ProverSetup::of_family(family, role, …)` (built), the same
  per-group child side as §9.1, each reached role's objects from that
  role's prover key.
- **`ProverSetup::key`** today is `hash(S)` (`setup.rs:190`; `under`
  overrides it); it becomes the family's `K` read from the directory,
  which `under` still overrides for a test.

---

## 10. The decision: (X) or (Y)

### 10.1 (X): a family of one role keeps today's bytes

**The key, by cases.**

$$ K(M) = \begin{cases} H(A_0) & n = 1 \\ \mathrm{SHA3}\big(\mathrm{framed}(\mathtt{0x15}, \mathrm{bytes}(M))\big) & n > 1 \end{cases} $$

One manifest has one key: a definition by cases, not a second encoding of
the manifest. Sound by §3.3's domain separation.

**The level part, two layouts.** Today's layout stays under
the `19` magics (A and C) and means the *implicit group list*

$$ I(K, c) = \begin{cases} [\,] & K = 0 \\ [(\mathtt{NONE}, K, M, 0)] & c = 0 \\ [(0, K, M, c)] & \text{otherwise} \end{cases} $$

with `M` the artifact's own mode. §4.1's layout is new under
`MORPSA20`/`MORPSC20`, and a `20` artifact whose list is `I(K, c)` for
some `K` and `c` is refused (L16). That is a **canonical-form rule over two
encodings of the level part**: one layout admissible for each value, two
layouts in the format, the magic saying which. The magic then names the
mode *and* the layout: four level magics, two modes.

**What it constrains.** A `19` artifact's one group is role 0, so in any
family it joins, a self-verifying artifact must be role 0, and a level
over another artifact keeps its `19` bytes only if that artifact is
role 0.

**Which pins move anyway** (*read*): every level whose children are
another artifact's needs a family of two roles, so its key is a manifest
hash and its proofs move. The deployed proof over the base child `D` is
the family `{B, D}`: `D` keeps its `19` bytes, but its key moves, and with
it Python's `run_fixtures` `deployed-w128` and `test_decider`
`Deployed128`. The two-group level moves to `20`; its census line's proof
bytes can move with the opened-column count. `S`, `S₂`, their clear
twins, the decider's clear level (`G = 0`) and every tape-only artifact
keep their bytes, keys and proofs. **So the brief's "then no existing pin
moves" does not quite hold**: two Python KATs and possibly one census
line move under (X).

### 10.2 (Y): one encoding for all

Every artifact moves to `MORPSA20`/`MORPSC20` (the tape-only ones by
their magic alone, as at `14 → 15`); the `19` magics go to
`RETIRED`.
Every level part carries §4.1's list, and every key is §3.1's, `n = 1`
included. No case split anywhere.

**Every pin that moves**, once, in one commit (*read*):

| pin | where | how it is re-recorded |
| --- | --- | --- |
| `s_proofs_are_pinned` (2) | `morps-snark/tests/fixed_point.rs:357–358` | `UPDATE_EXPECT=1` over `fixed_point` |
| `S_PROOF_FILE_KAT` | `fixed_point.rs:3525` | same |
| the census lines (`proof N B` can move with the opened columns) | `fixed_point.rs:3665, 3672, 3678, 3684, 3904` | same |
| `CLEAR_ARTIFACT_KAT`, `CLEAR_PROOF_FILE_KAT` | `morps-decider/tests/artifact_tape.rs:209, 211` | `UPDATE_EXPECT=1` over the workspace |
| the chain tape's digest | `morps-iop/tests/artifact_kat.rs:52` | same (its magic) |
| the small level's keys | `morps-snark/src/pads/tests.rs:573–574` | by hand (`assert_eq!`) |
| `SOURCE_KAT_ARTIFACT`, `PADDED_KAT_ARTIFACT` | `morps-core/src/interp.rs` (the consts after `:984` and `:1021`) | by hand: the magic's 8 bytes; their proofs run unkeyed and do not move |
| `Z_CELL_KAT` | `morps-core/src/artifact.rs:2009` | by hand: the magic |
| `SOURCE_KAT_ARTIFACT`, `PADDED_KAT_ARTIFACT`, `Z_CELL_KAT`, `MODES` | `python/morpsa/test_kats.py:350, 464, 479, 498` | by hand, the same bytes as Rust |
| `PROOF_FILE_KATS` (2), `ARTIFACT_KATS` | `python/morpsa/run_fixtures.py:50–56` | by hand from `emit_fixtures`' printout |
| `PROOF_FILE_KATS` (2), `ARTIFACT_KATS` | `python/morpsa/test_decider.py:31–36` | by hand from `emit_decider_proofs` |

**What does not move**: `KECCAK_M_HASH` and every CART digest, every tape
part but its magic, the row-half context pins (`fixed_point.rs:419–426`,
functions of the plan and of `V`, `R`), the fold and clear transcript
pins (`morps-snark/tests/wire_stability.rs`, keyed by literal keys), the
compile census (`system_compile.rs`), the PCS and chain wire pins, the
prover memory budgets.

**Re-recording** is `CONTRIBUTING.md`'s two `UPDATE_EXPECT=1` runs, the
hand copies above, `emit_fixtures` and `emit_decider_proofs` for the
Python KATs, and a magic sweep: 64 mentions in 13 current docs, 50 in 19
Rust files, 35 in Python, 4 in `README.md` and `scripts/` (the docs guard
checks each). The keygen cache rebuilds once: its directory names carry
the magic.

### 10.3 Side by side

| | (X) | (Y) |
| --- | --- | --- |
| format text | two level-part layouts, four level magics, the implicit list `I`, a canonical refusal in L16 | one layout, two magics, §4.1 |
| the key | by cases at `n = 1` | one formula |
| what the transcript absorbs | `K` in the key slot | the same |
| what the decider checks | F1–F7, and decodes two layouts | F1–F7 |
| Python | both layouts, `I`, the case split, four magics | one layout, two magics |
| role order | a `19` artifact's group is role 0: a constraint on every family | free |
| pins | two Python KATs, possibly one census line | every key, proof and artifact pin, once (§10.2) |
| evidence of no wire change at `n = 1` | the unmoved pins, permanently | the unmoved pins through Y1 and Y2, before the one move (§12) |
| diff, Rust and Python, tests included | Y's plus about 120 lines (the second layout, `I`, the case split and their tests) | about 1,600 lines, plus the pin and magic sweep, which is mechanical |
| soundness obligation | §3.3, and the case split's separation | §3.3 |

### 10.4 Recommendation: (Y)

- (X) does not keep every pin, only those of artifacts that verify
  themselves; the levels the family exists for move under both.
- (X)'s special case is permanent: two layouts in Rust and Python,
  a key defined by cases and a role-0 rule on every family. (Y)'s cost is
  one commit of re-pinning.
- (Y)'s evidence is as good where it matters. Steps Y1 and Y2 (§12) build
  the manifest, the key and family admission with the `n = 1` key equal
  to `H(A_0)`, so the pins prove that plumbing moves no byte. Y3 then
  removes that case and bumps the format, and every moved pin is that one
  change.
- It has a precedent: `14 → 15` added a level-part field the same way.

[`lowering.md`](lowering.md) §5.8 expects "a new magic".

---

## 11. The test shape

**The two-group test level becomes a family of three roles**: `S` at 0,
the base child's artifact `B` at 1, the level `L` at 2.

| role | artifact | its groups |
| --- | --- | --- |
| 0 | `S` | `(0, 1, padded, c_S)` |
| 1 | `B`, the stand-in level (`fixtures::base_child`) | `(NONE, 1, padded, 0)` |
| 2 | `L` | `(0, 1, padded, c_0)`, `(1, 1, padded, c_1)` |

The order puts children first and also suits (X) (`S` at 0). No smaller
honest fixture exists: `B` is already the smallest honest child under
another artifact ([`lowering.md`](lowering.md) §5.10). The deployed proof
`D` over `B` is the family `{B, D}`, which the Python fixtures exercise at
two roles.

**The flow.** Record `L` under a placeholder key (the shape does not see
the key). Take `H(S)`, `H(B)` (the base child's artifact, also
key-independent) and `H(L)`, and let `K` be the key of `[H(S), H(B),
H(L)]`. Prove the `S` child through `S`'s setup `under(K)`, `B` under
`K`, and `L` under `K`, as the harness does today with `L`'s hash. Write
the family directory and read it back. Then:

1. `VerifierSetup::of_family(dir, RoleId(2))` verifies `L`'s proof;
2. `Decider::admit_dir` admits the family, and `decide` decides `L`'s
   proof at `RoleId(2)`, the `S` child's at `RoleId(0)` and, if `B` admits
   (R1), `B`'s;
3. the existing sampled tamper sweep runs over `L`'s file through the
   family decider.

**Negative tests**, each refusal named:

| # | edit | refused by |
| --- | --- | --- |
| 1 | `Expected::role = RoleId(0)` for `L`'s proof | `Error::Role` |
| 2 | `L`'s file with its header key replaced by `H(L)` | `Error::Key` |
| 3 | the family of `L` alone | `Error::GroupRole` (its groups name roles 0 and 1) |
| 4 | the directory without `B` | `Error::MissingRole(1)` |
| 5 | the directory with an artifact no manifest names | `Error::NotInFamily` |
| 6 | the manifest under another name | `Error::BadArtifact` |
| 7 | the manifest `[H(B), H(S), H(L)]`: `L`'s group 0 now names `B`, of the same mode | `Error::GroupSystem` (F8) |
| 8 | `L`'s group 0 mode set to clear, under a manifest over the edited `L` | `Error::GroupMode` |
| 9 | the L16 cases: an arity of 0, a mode of 2, `NONE` with a capacity, a role with none, the list cut short | L16, `Truncated` |
| 10 | a manifest of two equal hashes; cut short; one byte after | F2, F1 |

Tests 9 and 10 are `morps_snark::testing::admission` cases (the level's
`Case` list, and a new `FamilyCase { name, manifest, artifacts, rule }`
list), which `emit_fixtures` writes for Python under `admission/` as it
does the L rules. Tests 1–8 run in Rust over the family directory, and
1, 2 and 4–6 in Python over `{B, D}` written by `emit_fixtures`.

---

## 12. Build plans

Each step compiles and passes the fast tier alone. Lines are Rust and
Python, tests included, *estimates*.

### 12.1 Plan (Y), recommended

| step | what | tests | moved pins | lines |
| --- | --- | --- | --- | --- |
| **Y1** the manifest and the key | `morps_hash::domain::FAMILY`; `morps_artifact::family::{Manifest, RoleId, FamilyError}` (codec, F1, F2, `key()` with `n = 1` giving `H(A_0)` for now); Python `family.py`, `sponge.py` | round trip, every refusal; a two-role manifest KAT pinned in Rust and in `test_kats.py` | none | 250 |
| **Y2** family admission, no wire change | `Decider::{admit_family, admit_dir, family}`, `admit` over a manifest of one, F3, F4, F7, `Expected::role` (19 sites), `Dir::manifests`; `cache::{kept, found, family_parts}` write and read the manifest; `ProverSetup`, `VerifierSetup` take `K` from it; `morps::Verifier`; Python `interp`, `loader`; `emit_fixtures` writes manifests | refusals 1, 2 and 4–6 over `{D}` and the clear level; Python's family cases; R1's probe (`B` admitted alone) | none | 500 |
| **Y3** the format bump and the group list | magics `MORPSA20`/`MORPSC20`, `19` retired; §4.1's layout, L16, F5, F6; `Statement::groups`, `emit(…, roles)`, the audit; `K` one formula; `{B, D}` in `emit_fixtures` with `B`'s artifact and files; Python `artifact.py`; docs: the format, the sweep, `retired-ids`, a D-number | L16, F5 and F6 cases in Rust and Python; every pin re-recorded (§10.2) | all of §10.2 | 450, and the sweep |
| **Y4** loading two groups | `VerifierSetup::of_family` (§9.1), `cache` per group, the capacities checked; the two-group test as a family (§11) | §11's flow and tests 1–8 | none further | 400 |

### 12.2 Plan (X)

| step | what | moved pins | lines |
| --- | --- | --- | --- |
| **X1** | Y1, the `n = 1` case permanent | none | 250 |
| **X2** | Y2 | none | 500 |
| **X3** | §4.1's layout under new magics `MORPSA20`/`MORPSC20` beside today's; the implicit list `I`; L16's canonical refusal; `Admitted` and Python over four magics; `{B, D}` | `deployed-w128`, `Deployed128`, possibly the two-group census | 570 |
| **X4** | Y4 | none further | 400 |

---

## 13. What does not change

- The proof file `MORPSP01` and its header; the public item, `K ‖ σ`, 64
  bytes; the transcript's layout.
- Every tape part but its magic; every CART file and digest
  (`KECCAK_M_HASH` among them); every circuit row: the key rows, the
  label and framing vectors, the System step, the stacked `V` and `R`.
- The native verifier: it absorbs the key it is handed and checks nothing
  about it ([`recursion.md`](recursion.md) §7.3).
- The prover key's format (`MORPSK18`), one a role.
- Protocol code: it names no role, family or manifest (`AGENTS.md` §3).
  The roles enter at `emit`, the setups and the decider.
- No IO in prover or verifier code: `Dir::read` and `cache::read` stay the
  only readers, and a `Family` is handed in (`AGENTS.md` §6).

---

## 14. What goes stale, and where

- **Docs**, changed in the PRs that change the code: the format
  ([`verifier-artifact-format.md`](verifier-artifact-format.md) §2, §8,
  §10, §10.4, §10.6, §11, §13, §15), [`proof-format.md`](proof-format.md)
  §3.6, §3.7, §4, §8, [`recursion.md`](recursion.md) §7.1, §7.3, §9.2,
  [`setup-phase.md`](setup-phase.md) §3, [`lowering.md`](lowering.md) §5.7,
  §5.8, §5.11, [`transcript.md`](transcript.md) §2.1,
  [`hash-function.md`](hash-function.md) §5's table, [`code-map.md`](code-map.md)
  §4 and `python/README.md`.

---

## 15. Risks and open questions

**Risks.**

- **R1, closed.** The base child's artifact `B` admits at the decider
  from its own files, `undecided` included
  (`two_to_one::the_base_childs_artifact_admits_at_the_decider`).
- **R2, the mixed-modes branch** has landed underneath: `Child`,
  `ChildShape` and `DeployedWorkload<K>` name no mode, and each setup holds
  its own PCS. Y4 builds on that; nothing here conflicts with it.
- **R3, the emitter's roles.** `emit` gains an argument at its call sites
  (`chain.rs:157`, `fixtures.rs:182`, `setup.rs:1133`, `on_disk.rs:262`;
  the finder reaches it through `record_shape`). The roles a chain proof
  passes come from its caller. If threading them through
  `chain::proof_in` would touch `case.rs`, they go on `proof_in`'s
  arguments instead.
- **R4, per-group capacity.** `RegionStatement::capacity` gives only the
  last group's (`selector.rs:891`). `Statement::groups` needs each
  group's, from the case's `AuxRun` or from the System step's shape; Y3
  checks which one the statement holds.
- **R5, the fixtures' directories.** `{B, D}` needs `B`'s artifact and
  every CART file `B`'s tape names in `fixtures/proofs/`; today that
  directory holds only what `D`'s tape names.

**Open questions for the owner.**

1. (X) or (Y) (§10). Recommended: (Y).
2. `Expected::role`, mandatory as proposed, or the role reported in
   `Decided` for the caller to check.
3. Every role admitted at family admission (§7.1), or only the role a
   proof names (R1).
4. Decided: F8 (§7.2), the roles' systems in the parent's declared table
   in group order.
5. Role labels in the manifest, so that `K` binds each role's label and a
   caller need not state it.
6. The index's name: `RoleId` (decided).
7. The stand-in role `NONE`, or a group list that omits stand-in groups.
   The base child's level part would then say `G = 0` beside a workload
   of arity 1, which the audit could not check.

---

## Appendix A. Site inventory

`file:line` at `d8739d7d0` — what it assumes — what it becomes, by build
step. "One key" means "the key is the artifact's hash".

### A.1 Y1 / X1, the manifest and the key

| site | assumes | becomes |
| --- | --- | --- |
| `morps-hash/src/lib.rs:109–123` (`domain`) | five fresh-sponge domains | `FAMILY = 0x15`; `domains_are_separated` lists it |
| `morps-artifact/src/lib.rs` | no family | `pub mod family` |
| `python/morpsa/sponge.py` | no family domain | `FAMILY = 0x15` |
| new `python/morpsa/family.py` | — | the manifest codec, F1, F2, `key` |

### A.2 Y2 / X2, family admission

| site | assumes | becomes |
| --- | --- | --- |
| `morps-core/src/artifact.rs:1310–1315` (`KeyedTape::key`) | one key: "the hash … the verifier key" | `hash()`: the artifact's hash, not the key |
| `morps-artifact/src/artifact/pads.rs:41, 46–53` | `hash` "the key"; `KeyedTape::key` is the hash | the artifact's hash |
| `morps-decider/src/run.rs:221–227` (`Expected`) | label and state | and `role` |
| `morps-decider/src/run.rs:322–328` | `Admitted::key` is the hash | `hash` |
| `morps-decider/src/run.rs:341` | artifacts by hash only | and `families: K → Manifest` |
| `morps-decider/src/run.rs:372` (`admit`) | returns the artifact's hash as its key | `admit_family` of a manifest of one; returns `K` |
| `morps-decider/src/run.rs:414` (`admit_stored`) | a directory of artifacts | `admit_dir`: manifests, F3, F4 |
| `morps-decider/src/run.rs:608` (`run_proof`), `:631–639` (`walk_in`) | refuses a key that is not `art.hash` | F7: a family's key, the artifact in it |
| `morps-decider/src/run.rs:724–745` (`decide`, `decide_in`) | the header selects the artifact; the key is its hash | F7 before the label, and the role |
| `morps-decider/src/error.rs:79–84` (`Error::Key`) | `expected`: the artifact's hash | `found` only; new `Manifest`, `MissingRole`, `NotInFamily`, `Role` |
| `morps-decider/src/dir.rs:17–39` (`Dir`) | `.cart`, `.morpsa` | and `.morpsf` |
| `morps-artifact/src/file.rs:9–10, 59–66` | the public item's key; artifacts named by hash | doc: the family's key; `MANIFEST_EXT`, `manifest_file_name(K)` |
| `morps-snark/src/recursion/cache.rs:701–703` (`kept`) | one artifact under its hash | and the manifest |
| `morps-snark/src/recursion/cache.rs:720–770` (`found`, `parts`, `held_parts`, `one_artifact`) | exactly one artifact | `family_parts`: the manifest and its roles; `found` over a family of one |
| `morps-snark/src/recursion/setup.rs:66–68, 190, 401–403` (`ProverSetup::key`) | `hash(S)` | the family's `K` |
| `morps-snark/src/recursion/setup.rs:654, 1054` (headers) | `artifact: hash`, public from `key` | unchanged in shape; `key` is `K` |
| `morps-snark/src/recursion/setup.rs:772–774, 798–812` (`VerifierSetup::key`, `verify`) | `public_item(&self.art.hash, …)` | `K` |
| `morps-snark/src/testing/on_disk.rs:273, 300–305` | proves and heads under `art.hash` | under the manifest of one's `K` |
| `morps/src/lib.rs:157–175` (`Verifier::over`, `verify`) | `admit(art)`; `Expected { label, state }` | `admit_dir` of the bundle; `role: RoleId(0)` |
| `morps-snark/tests/fixed_point.rs:2123–2128` (`decide`) | "runs under its artifact's hash" | under its family's key |
| `morps-snark/tests/fixed_point.rs:1268, 1827` | `setup.key() == hash(S)` | `== K` |
| the 19 `Expected { … }` sites (`morps`, `morps-decider/tests`, `morps-snark/{tests, examples}`) | no role | `role: RoleId(0)` |
| `morps-snark/examples/{emit_fixtures.rs:340–377, emit_decider_proofs.rs, decide_dir.rs}` | the key is `D`'s hash; no manifest | write and read manifests |
| `python/morpsa/interp.py:264` (`KeyMismatch`), `:335–357` (`Decider.admit`, `decide`), `:383–392` (`_run`) | the key is `art.hash` | `admit_family`, F3–F7, `decide(…, role, …)` |
| `python/morpsa/loader.py:29–35` (`decider_for`) | admits every artifact | admits every manifest's family |
| `python/morpsa/{run_fixtures.py, test_decider.py}` | single artifacts | families; the family admission cases |

### A.3 Y3 / X3, the format and the group list

| site | assumes | becomes |
| --- | --- | --- |
| `morps-core/src/artifact.rs:33, 36, 40` (`MAGIC`, `CLEAR_MAGIC`, `RETIRED`) | `19` | (Y) `20`, `19` retired; (X) unchanged, `20` beside them |
| `morps-artifact/src/mode.rs:59–90` (`PadMode::MAGIC`) | one magic a mode | (Y) the `20`s; (X) and a `GROUPS_MAGIC` |
| `morps-artifact/src/artifact/pads.rs:1–16, 27–28` | the level part's `arity` | the group list; `arity()` derived |
| `pads.rs:57–106` (`encode`, `assemble_canonical`, `emitted`) | writes `arity` and `walk.capacity` | writes the groups (X: or the `19` layout for `I`) |
| `pads.rs:154–162` (`level_part`) | reads `arity` | reads the groups, L16 |
| `pads.rs:337–371` (`WalkFacts`) | `capacity`, the last child's | no capacity |
| `morps-artifact/src/artifact.rs:24–55` (`Rule`) | L1–L14 | and `L16` |
| `morps-decider/src/run.rs:283–306` (`Admitted::admit`) | two magics | (Y) the `20`s; (X) four |
| `morps-snark/src/statement.rs:209, 218, 248–256` (`arity`, `capacity`) | one arity, the last capacity | `groups()` |
| `morps-snark/src/recursion/selector.rs:867–901` | the same | `groups()` from the walks and the `Aux` blocks |
| `morps-snark/src/artifact.rs:26, 34, 40, 73` (`emit`, `audit`) | the arity and capacity from the statement | the groups, and `roles` from the caller |
| `chain.rs:157`, `fixtures.rs:182`, `setup.rs:1133`, `on_disk.rs:262` | `emit` with no roles | with roles |
| `morps-snark/src/testing/admission.rs:55–108` | L10 and L11 cases | and L16; `FamilyCase` (F1, F2, F5, F6) |
| `python/morpsa/artifact.py:1–9, 70, 97–111` | `19`, `MODES` | the `20`s (X: four magics) |
| `python/morpsa/artifact.py:650–696` (`_pads_level`, `_walk`) | `arity`, the walk's `capacity` | the groups, L16 |
| `python/morpsa/test_kats.py:350, 463–500, 850` | `19` bytes, `_toy_level`'s arity | (Y) re-recorded |

### A.4 Y4 / X4, loading two groups

Line numbers at `bf27f798d`: `ChildShape` holds the child's
`Arc<Content>` and no PCS, each setup its own (`Kept::pcs`), so a group's
child side is built from its role's `Content`, decoded at the group's mode.

| site | assumes | becomes |
| --- | --- | --- |
| `morps-snark/src/recursion/setup.rs:62, 723` (`ProverSetup`, `VerifierSetup`) | "a proof of `S` verifies proofs of `S`" | `VerifierSetup::of_family(family, role, …)`; `new` is it at one role |
| `setup.rs:839–870` (`assembled`) | `art.arity == K`; the child is `art` | per group, the child is role `r_g`'s `Content`, decoded at the group's mode |
| `setup.rs:877–905` (`shaped`) | "`S`'s one group"; the capacity inferred from the unpack matrix | per group, the capacities from the list, checked against the unpack matrix |
| `setup.rs:180` (`built`) | "a proof of `S` is a child of `S`" | unchanged at a family of one; stage 3 for a family `ProverSetup` |
| `morps-snark/src/recursion/cache.rs:416–420` (`layout_of`) | `HashLayout::of_placed(…, art.arity)`: the child's copies are the artifact's own arity | the copies are the parent's group's `K_g` |
| `cache.rs:497` (`child_of`), `:612` (`child_side`) | one group, the child's artifact the setup's own | one call a group over that group's role's `Content`; one lowering over the stack |
| `cache.rs:551` (`admitted`) | "the child's artifact is its parent's" | the parent's configuration against the parent's table, each child's against its role's |
| `cache.rs:650` (`sc_declared`) | `Matrices::system(0, 1)` | `Matrices::system(g, G)` |
| `morps-snark/tests/fixed_point.rs:3826–3910` | `L` under its own hash | the family `{S, B, L}` (§11) |
| `docs/proof-format.md` §8 | "a child of a proof of `S` is a proof of `S`" | a group's children are its role's |

---

## 16. As built (Y1–Y4)

- **Names.** `morps_artifact::family::{Manifest, RoleId, FamilyError}`,
  `morps_artifact::mode::ModeTag`, `morps_artifact::artifact::Group`,
  `morps_snark::GroupShape`, `cache::{Family, family_parts}`,
  `VerifierSetup::of_family`; F1–F8 named alike in Rust
  (`morps_decider::Error::family_rule`) and Python.
- **`admit` returns the artifact's hash**, `admit_family` the key.
- **Emit's roles** are the caller's, one a group with an SC consumer
  (`emit(…, roles)`); `chain::proof_in` takes them, `record_shape` too,
  the finder's candidate from its group list (`finder::step`,
  [`family-setup.md`](family-setup.md) §3.3), and a re-recording reads them
  off the artifact. A level's files carry each group's role
  (`honest::BelowGroup::role`). A stand-in group's is `NONE`
  by its capacity.
- **F8 is in both deciders**, by hash and in group order; the family of
  a level alone is refused by its first group's rule (F5, F6 or F8).
- **`VerifierSetup::of_family` and `ProverSetup::of_family` load** a role
  of a family at any group list ([`family-setup.md`](family-setup.md)
  §6): each role its groups reach decoded once, at the mode a group naming
  it records (`role_child`, the one place the setup reads a mode as a
  value), its own objects built once, and each group's child shape
  assembled from its role's objects and its children's bare ones. `S` and
  `S₂` (`new` at a family of one), the padded level over the clear `S`
  (`a_padded_level_over_a_clear_child_verifies_and_is_decided`) and the
  two-group level of the test family `{S, S°, L}`
  (`a_family_of_two_modes_loads_and_proves_at_every_role`) load from their
  family directories. Both setups hold every group's recorded capacity to
  its run (`setup::capacities_recorded`, [`family-setup.md`](family-setup.md) §4).
  **They refuse a stand-in group.** Its children are no artifact's: the
  base child `B`'s own files (its unpack matrix and framing vectors over
  the duplex stand-in) are a function of the stand-in's walk, which no
  artifact records. So `{S, B, L}` and `{clear S, B, L}` are decided from
  their family directories, with §11's refusals, but no setup loads `L`.
- **Test 3** (the level alone) is refused by F5, F6 or F8, whichever its
  first group meets; test 7 (`S` and `B` swapped) by F8, not by a setup.
- **Python** has `{B, D}` and every refusal of §7.2 as fixtures, and the
  family `{A, P}` (`python/fixtures/family/`, `emit_fixtures`; F7 of
  [`family-setup.md`](family-setup.md) §7.6): its first two-group fixture,
  `A₂` over `(A₀, P₁)` at two modes. Each of the chain's four proofs is
  decided from the family directory as Rust decides it, its sampled tamper
  sweep at Rust's verdict and refusal kind; §11's tests 1, 2 and 4–6 run
  on each, and `A`'s level-part cases and `P`'s group cases (F5, F6, the
  roles reversed) under `admission/`. The interpreter needed nothing new
  for two groups.

