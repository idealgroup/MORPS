# Family setup: the joint fixed point, family keygen and family setups

**Status:** proposal (2026-11-28); steps F1 (§3.7), F2 (§3.3,
§3.4), F3 (§4), F4 (§6.8), F5 (§3.10), F6 (§7.5) and F7
(§7.6) built. The generic level: the family `{A, P}` with `A` clear
over the groups `(A, 1), (P, 1)` and `P` padded over `(A, 1)`, with no
application rows (an application at two groups is
[`business-logic.md`](business-logic.md) §5.4). It extends [`family-key.md`](family-key.md) §9 and
§16, [`setup-phase.md`](setup-phase.md) §3 and
[`recursion.md`](recursion.md) §8–§9 from one self-recursive artifact to a
family. Statements marked *read* are from the code; *reasoned* ones are
arguments not yet run. Numbers are marked *measured* (with where),
*modelled* or *on paper*.

---

## 0. In brief

- **A chain starts from dummies of real roles.** Every group of `{A, P}`
  names a role whose artifact exists, so no group is a stand-in and the
  duplex base child `B` is not needed. What is missing is in the prover
  setup, not the protocol: its dummy, its file parser and its reload are
  one-group (§2).
- **One fixed point, solved by the existing loop over groups.** The
  finder's candidate (`finder::step`) takes a list of groups, each a filler
  of a role, instead of one filler at arity `K`. The family walk is
  $$ A_{n+1} = \mathrm{build}_A\big(A_n,\ \mathrm{build}_P(A_n)\big) , $$
  roles built in reverse role order over the newest candidate of each
  child role, until every role's bytes repeat. Nothing is proved. `S` is
  the family of one role through the same code (§3).
- **`Declared` becomes per role, with a capacity a group.** A group before
  the last gets a canonical capacity, the gap to the next group's block,
  which the setup checks; that closes the field nothing checks today (§4).
- **The overshoot of `finder::held`** (built): a build whose
  intermediate candidates may step off the declared PCS and report it, and
  a `held` that prefers a capacity no candidate steps off at. No pin moved;
  a clear key of arity 2 is reached (§3.7).
- **A search that cycles, a walk that closes elsewhere** (built):
  `find_family` detects a cycle of any period and keeps its latest round
  that keygen's builds hold; `held_family` moves a capacity both ways and
  re-declares a role at the PCS its walk closed at; every failure is a
  typed `KeygenError`. All six sweep points close (§3.6, §3.7, §7.5).
- **Family keygen** writes one family directory: the manifest, two
  artifacts, two prover keys (`MORPSK18`, unchanged, one a role) and the
  union of the CART files: 19 files and 3,947,214 B without an
  application (*measured*, F5), against 11 files and 1,188,317 B for
  `S₂` (§5).
- **Family setups** build every role's own objects once, then each role's
  child shape from its own objects and the *bare* files of its children's
  roles. A child shape needs nothing from a grandchild, so mutual
  recursion has no regress (§6).
- **No format change** is expected. No new place matches a recorded
  `ModeTag` (§6.7).
- **Stage 3 exists for a measurement** (built, §7.5): `A` 94,328 B and
  `P` 80,920 B at ρ = 1/64 against today's 94,056 B sent proof and `S₂`'s
  93,224 B; the size, time and memory criteria are all met: go as §7.3
  is written.
- **Two changes beyond the plan**: three relabel corrections the
  walk needed (§3.4), and a claim a host's rider cannot ride folds in a
  cube instead of refusing the level (§3.10).

---

## 1. Terms

| term | meaning |
| --- | --- |
| **role graph** | the family's roles, an edge `r → r_g` for each group `g` of `r`. `{A, P}`: `A → A`, `A → P`, `P → A` |
| **role's own objects** | what a role's artifact and the store determine of its own level: its decoded content, plan, schedule, `level.system`, unpack matrix, configuration, deferred vectors, opening code, and its SC matrices per group |
| **bare files** | `ChildFiles::bare`: a role's unpack matrix, configuration, vectors, code and `level.system`, nothing below them (`morps-snark/src/recursion/honest.rs`, `ChildFiles::bare`) |
| **group side** | what a setup holds for one of its groups: the child shape of the group's role, its opening code and its deferred calls; its file parser is the role's content's file shape |
| **newest candidate** | in the walk, the candidate of a role built most recently: this round's if the role was built already this round, else last round's |
| **`S°`** | the clear `S` recorded with its one group naming role 1 instead of 0: a test role (§2.5) |

---

## 2. How a chain starts

### 2.1 What a dummy is today (*read*)

`honest::dummy(shape, sc, (lay, g), keyed)` (`morps-snark/src/recursion/honest.rs`)
fills the group's child shape's plan at validity flag zero from the
tape's values at zero elements and challenges, every call made from the
shape's files, takes its hash counts from group `g`'s classes of the
layout, and checks `sc`'s rows in a debug build. It names no mode
([`mixed-modes.md`](mixed-modes.md) §7). Its inputs are three: **the
group's child shape**, **the group's `System` step consumer** and **the
group index into the stacked layout**.

`ProverSetup::empty_slot` (`morps-snark/src/recursion/setup.rs`) calls it
with `self.child` (the one child shape), `self.kept.case.sc()` and
`(lay, 0)`. `CaseShape::sc` (`morps-snark/src/recursion/case.rs`) panics
at more than one `System` group. `empty_slots` copies one dummy into all
`K` slots.

### 2.2 What each case needs

| case | needs | today |
| --- | --- | --- |
| (a) a clear group (`A`'s slot 0 holding a dummy `A`) | the group's child shape and consumer; the child is clear, the dummy mode-free | **built**: the clear `S` and `S₂` chains start over dummies (`fixed_point`'s clear chain tests) |
| (b) a padded parent over a clear group (`P`'s slot 0 holding a dummy `A`) | the same function, over a clear child's shape in a padded parent's consumer | **built** (F4): the padded `L` of `{S, S°, L}` over a dummy `S°`, and the padded level over the clear `S` over a dummy, prove and verify (§6.8) |
| (c) a dummy in a two-group level (`A`'s slot 1 holding a dummy `P`) | group `g`'s child shape, `lowered.systems()[g]`, `(lay, g)` | **built** (F4): `ProverSetup::empty_slot(g)`; `L` over a dummy in each group, and over two (§6.8). `two_modes_with_a_dummy` still makes one by hand |

Nothing in the protocol is missing. The setup is: a group side per group
(§6.3), `empty_slot(g)` over group `g`'s side and consumer, and each slot
filled with its own group's dummy.

### 2.3 Zero knowledge of (b)

`P`'s pads cover its whole witness, a dummy `A`'s zero witness included;
the dummy changes values, not which cells are committed or sent
(*on paper*, as [`mixed-modes.md`](mixed-modes.md) §4.1 for a real clear
child). The argument: a dummy is a value assignment to the cells a real
child of the group occupies (its `z` in the group's `Aux` block, its
hashes' zero states in `D`), made by `honest::dummy` over the same child
shape and consumer; the parent's tape — its sends, its products of hidden
values and their degrees — is the artifact's, which no witness value
chooses (a proof over a dummy is a proof of the same artifact, asserted
byte for byte in F4's test); and the pads are drawn from the one
`ProverSeed` before the first challenge whatever the values. So a dummy
clear child adds no product of two hidden values and no unpadded send.
`Layout::check_zk::<Pads>` and `audit::hidden_degree_bounds`, functions of
the layout and the tape alone, hold on `L` (*measured*, F4's test); no
test distinguishes a dummy's proof from a real child's.

### 2.4 Does `B` disappear?

**Yes, for the real family.** `B` is a stand-in *group*: its children are
the duplex opening, which no artifact records, so no setup can rebuild its
files (`setup::role_child` refuses it; [`family-key.md`](family-key.md)
§16). In `{A, P}` every group names `A` or `P`, both artifacts whose own
groups name `A` or `P`. The finder's seed is a stand-in
(`case::stand_in_shape`), but it is analytic, internal to the walk, and
never a group of a recorded artifact: the closing candidates' groups are
the family's roles (§3.5).

The first proofs of the family are `A` over a dummy `A` and a dummy `P`
(genesis), then `P` over that `A`. `P` over a dummy `A` is a valid proof
of nothing; an application decides whether its rows admit it.

### 2.5 What the tests use

- **Before the family finder (step F4, built)**: a two-group level over two real
  fixed points, the family `{S, S°, L}`: role 0 the padded `S`, role 1
  `S°`, role 2 `L` over `(0, 1, padded)` and `(1, 1, clear)`. `S°` is
  needed because a self-recursive artifact records its own role index in
  its group: the cached clear `S` names role 0, which in this family is
  the padded `S`, and F8 would refuse it. `S°` is the clear `S` built by
  the same finder with its group's role passed as 1 (step F2 threads the
  roles), a different artifact only in its level part's role field. `S°`
  admits only inside a family where role 1 is itself. Built in F4 by
  `finder::candidate` over a proof of the clear `S`, at the clear `S`'s
  declared shape (the test asserts it is the clear `S` with its group's
  role word moved); `L` is the candidate over a proof of each (§6.8).
- **After it (F5, F6)**: `{A, P}` itself, no application, as a chain to
  depth 4: `A₀` over two dummies, `P₁` over `A₀`, `A₂` over `(A₀, P₁)`,
  `P₃` over `A₂`, `A₄` over `(A₂, P₃)`. That covers a real and a dummy
  child in every slot kind of §2.2.
- **The `{S, B, L}` and `{clear S, B, L}` tests stay** as the decider's
  coverage of a stand-in group (L16's `NONE`, F5–F8), with their census
  pins. Their assertion that a two-group setup refuses as "stage 3's" is
  now that it refuses `B`'s stand-in group (F4); whether the tests go
  once `{A, P}` is pinned is open decision 6.

---

## 3. The joint fixed point

### 3.1 What feeds back: `Declared` per role

Today (*read*, `morps-snark/src/recursion/finder.rs`):
`Declared { pcs: PcsShape, capacity: usize }`, the capacity the last
child's `Aux` block is committed at.

Proposed:

```rust
/// One role's declared shape: its PCS record and one capacity a group.
pub struct Declared { pub pcs: PcsShape, pub capacities: Vec<usize> }
/// A family's: one a role, in role order.
pub struct FamilyDeclared(pub Vec<Declared>);
```

Only the last group's capacity is free; the others are fixed by §4.
`Declared::deployed::<K, M>()` keeps its values, written with one entry.

**Built (F3):** `Declared { pcs, capacities }` and `Declared::capacity()`,
the last. `build` holds the closing case's run to every declared entry
(`KeygenError::Build` otherwise); `find` declares the run's capacities;
`held` bisects the last. `FamilyDeclared` is F5's.

### 3.2 The family spec: modes as types, groups as data

A role's mode is a type (AGENTS.md §2), and two roles of one family differ
in mode, so the finder cannot be one generic function over `M`. It takes
the roles as trait objects, each built at its type by the application:

```rust
/// One role as keygen builds it: arity and mode its type, groups data.
pub struct RoleSpec<const K: usize, M: LevelMode> {
    pub groups: Vec<GroupSpec>,          // (role, arity) a group, arities summing to K
    pub search: SearchOpts,              // its rate, grind, target
    pub app: Arc<AppRows>,               // AppRows::default() in stage 3
    pub label: Vec<u8>,
}
pub struct GroupSpec { pub role: RoleId, pub arity: usize }

/// What the family walk calls on a role (object safe; one impl, for every RoleSpec<K, M>).
pub trait Role {
    fn step(&mut self, groups: &[&ChildShape], at: Case<'_>) -> Result<Candidate, String>;
}
pub struct FamilySpec<'a> { pub roles: Vec<&'a mut dyn Role> }
```

The trait has the one method that needs the mode. The role's previous
candidate, which `step` builds on, is typed by the mode, so the role's
walk state holds it and nothing is downcast; what `step` returns
(`Candidate`: the artifact's bytes and the child shape) is mode-free, as
child shapes are. Validating a kept family reads artifacts as
bytes and is a function over the family, not a method of a role.

A group records no mode: its children's mode is the child role's type,
and `emit` reads it off the walk's salt as today
(`RegionStatement::groups`, `ModeTag::of_salted`). Dispatch through
`dyn Role` selects an implementation chosen by a type at the
application's construction site; nothing branches on a mode value.

`S` is `FamilySpec { roles: vec![&RoleSpec::<K, M> { groups: vec![(RoleId(0), K)], .. }] }`.
`finder::{find, build, keygen}` keep their signatures as the one-role
spec over the family functions: a wrapper that builds the spec, not a
second walk.

**Built (F5)**, differing in four places (*read* from
`morps-snark/src/recursion/finder.rs`):

- **The step's signature** is `step(&mut self, role, newest: &[&Candidate], at: Case<'_>) -> Result<Candidate, KeygenError>`:
  the newest candidate of every role in role order (the role reads its
  groups' off its `GroupSpec`s), its own family role, and how the case is
  built (`Case::{Seed, StandIn, Declared, SteppedOff, Searched}`). The
  walk's start is a step too: `Seed` and `StandIn` make the role's
  stand-in at its type, over no group, and clear the role's previous
  candidate. A refusal is a `KeygenError` naming the role, so the walk
  tells a filler past its capacity (`Aux`) from a case that does not hold
  (`Build`, which steps off).
- **`Candidate` is `{ child, built: Option<Built> }`**: a stand-in is not
  built; a built one carries its hash, bytes, its own vectors'
  contraction parameters (§3.4), the shape it was built at, its last
  group's children's `Aux` and the PCS its search finds at its slot
  census, which the closing round checks against the declared one.
- **`FamilySpec` is made by `FamilySpec::new().with(&mut role)`**, one call
  a role at its type, which records beside the `&mut dyn Role` what of it
  is mode-free: its arity, label, application, its key directory's
  description, and its validating check as a function pointer
  instantiated at its type (`cache::Validate`, `cache::validate::<K, M>`).
  A walk dispatches only through `Role::step`.
- **`RoleSpec::analytic`** takes the closing candidate out of the walk
  state at its type (`Analytic<K, M>`), after the walk.

### 3.3 A candidate over groups

`finder::step` today (*read*) takes one filler and `K`: one
`HashLayout::of(filler.tape, .., K)`, one `deployed_sc_over(&layout, 0, ..)`,
`lower(&layout, &[&sc])`, `CaseOf { files: vec![files], aux: vec![aux; K] }`,
and emits with `roles = [RoleId(0)]`. Generalized:

| today | over groups |
| --- | --- |
| `HashLayout::of(filler, K)` | one `HashLayout::of` a group over its filler at `K_g`, then `HashLayout::stacked` (as `fixtures::workload_grouped` does) |
| `deployed_sc_over(&layout, 0, ..)` | one a group at `g`, over the group filler's content, plan and `level.system` (as `case::with_case_of` does) |
| `CaseOf { files: [filler], aux: [aux; K] }` | the groups' fillers' files, each group's `Aux` repeated `K_g` times |
| `below = filler.files.bare()` | one bare entry a group |
| `case_shape(of, pcs, &[capacity])` | `case_shape(of, pcs, &capacities)` |
| `record_shape(.., &[RoleId(0)])` | the spec's group roles |
| `widest` (asserts one group) | the last group's bisection; the others the gap (§4) |

At one group of arity `K` every row computes today's values, so `S` and
`S₂` record byte for byte (proved by the pins of §8).

**Built (F2)** as the table says, in `finder::step(groups, role, …)` over
`finder::Group { role, arity, filler }`; `find` and `build` call it at
one group of role 0. `finder::candidate` (feature `testing`) records one
candidate at a given PCS and capacity: over the shapes of `S` (role 0)
and `B` (role 1) as role 2 it records the artifact of the hand-declared
level `{S, B, L}` byte for byte, and over the clear `S` and `B` the clear
level of two modes (`a_level_of_two_groups_verifies_and_is_decided`,
`a_clear_level_over_two_modes_verifies_and_is_decided`). `find` and
`build` pass role 0, and F5 passes the role; F4's test makes `S°` with
`candidate` at role 1, which since F4 also returns the candidate's key
files (its CART files and prover key, `finder::key_files`, shared with
`Analytic::key`).

### 3.4 Relabelling across roles

A candidate relabels its filler's owed calls onto objects "of the same
role" (`finder::relabel`, matching `(generation 0, face role)`). Two
things break at a family (*read*):

- **A face role is not unique at two groups.** `ChildFiles::faces_of`
  gives one face of role 4 (`level.system` at its own cube) a group and
  one of role 7 a group of a stacked level; `relabel` takes the first.
- **The target is not always the candidate itself.** At the fixed point a
  claim on an `A` object made inside `P` is on `A*`, which is not built
  when `P_n` is.

The rule: **an object of role `r` relabels onto the face of its kind in
the newest candidate of role `r`**: generation 0 when `r` is the role
being built, else generation 1 in group `g` with `r_g = r` (the child
role's newest candidate, whose bare files are that group's below entry).
So in `P_n`'s step, `A`-objects stay on `A_n` and `P`-objects go to
`P_n`; in `A_{n+1}`'s step, `A`-objects go to `A_{n+1}` and `P`-objects
to `P_n`. At the fixed point every target is the role's artifact. The
role-10-to-4 rule becomes "a filler's own `level.system` relabels onto
the `level.system` of the group whose role is the filler's".

To find a face by role, `BelowGroup` gains its group's `role: RoleId`
(data the level part already records) and `Faces` keys a matrix face by
`(role, group, kind)`, a vector by `(role, group, name)`. Generation 0's
role is the step's own.

**Built (F2)**, differing from the above in three places (*read* from
`finder::relabel`, `honest::ChildFiles::faces`):

- **A face is keyed by `(Level { generation, role }, group, kind)`**,
  `group` its group within its own level (0 for a face of the whole
  level), and a vector by `(Level, name)`: the role alone does not tell
  generation 0 from generation 1 in a group of the own role.
- **Another role's group's below entry is not bare.** A parent owes
  claims on its child role's own `V` and `R` (`{S, B, L}` owes `V_S`,
  [`lowering.md`](lowering.md) §5.10), which the bare files do not hold,
  so such a group's entry is `ChildFiles::shallow`: the filler's own
  objects and its System step's, its own groups' files bare. A group of
  the own role keeps the bare files, as today.
- **A contraction on another role's vector** moves only onto the vector
  it already names: the target's parameters
  (`fixed::contraction_params`) are a function of that role's layout,
  which its files do not hold, and a call onto a different vector is
  refused. In one step every other-role object is its filler's own, so
  nothing is refused; F5's walk, where a child's owed call on its own
  child's vector moves onto the child's, needs the newest candidate's
  parameters there (a seam left for F5).

**Built (F5)**, three corrections the walk of `{A, P}` needed (*measured*:
without each, the walk does not close or does not record what the setups
derive):

- **The seam is closed.** A built candidate carries its own vectors'
  contraction parameters (`Built::params`), and a group of the walk its
  filler's (`Group::params`, `None` for a proof's shape). A contraction on
  another role's vector that is not the newest one moves onto the vector
  at its place in that role's newest file, at its parameters.
- **A vector is found by its place in its level's file, not by its
  name.** A level of two groups has a framing and a label vector a group,
  two of each name (`Faces::vectors` carries each vector's index in its
  level's file); moving by name sent group 1's onto group 0's.
- **A group's `level.system` at its own cube (kind 4) is its role's.** It
  moves onto the level's group of that role, if the level has one
  (`Faces::groups` carries each level's groups' roles): in `P`'s step the
  claim of an `A` child on its group 0's `level.system` is on `sys_A`, the
  middle matrix of `P`'s group 0, not on the previous `A`'s. Without it the
  walk entered a three-round cycle of byte-distinct candidates (`A`'s
  own `Aux` 6,887, 6,893, 6,912): `P` joined that claim only after two
  rounds of equal `A` systems, and the join shrank the next `A`. A
  `level.system` at a level's dims (kind 7) is that level's and keeps the
  old rule.

At the fixed point every relabel is the identity (*measured*: the closing
round moves no call of either filler), which is what makes the setups,
which plan each child from its artifact unrelabelled, record the same
artifacts.

### 3.5 The walk Ψ, termination and cycles

```text
build_family(spec, declared):
  newest[r] = stand_in_shape at declared[r].pcs, every role r
  repeat at most MAX_BUILDS:
    for r in reverse role order:                       // {A=0, P=1}: P, then A
      cand[r] = step(r, [newest[r_g] for g in groups(r)], prior[r], declared[r])
      newest[r] = cand[r].child
    if every role's hash equals its previous: closed
    if the round's hashes equal an earlier round's, not the previous: Cycle { role, period }
  a closing build that stepped off, or a role's searched PCS at its slot census
  other than declared[r].pcs: Pcs { role, pcs }
```

- **Reverse role order** is Gauss–Seidel on the role graph, and at
  `{A, P}` it is the map Ψ: `P_n` over `A_n`, then `A_{n+1}`
  over `(A_n, P_n)`. Any fixed order closes on the same fixed point; this
  one is deterministic and the family's definition fixes the role order.
- **Termination** is detected as today, by bytes: a role is closed when
  its candidate's hash equals its previous one. `P` closes when `A` does
  (`build_P` reads only `A`); the check is made anyway.
- **Errors** name the role and keep their own cause:
  `KeygenError::{Aux, Pcs, Build, Cycle, Unheld}` carry `role: RoleId`,
  `Aux` and `Unheld` the `group`, `Cycle` its `period`. A walk that stepped
  off and is then refused is refused for that refusal's reason.
  A cycle is the round's, every role's hash together: one role's artifact
  can come back while another's has moved, and the walk goes on.
- **Convergence** (*measured*, F5, at the deployed search, no
  application): `find_family` declares one shape in two consecutive
  rounds, and `build_family` at it closes in 7 rounds (6 and the repeat),
  no build stepping off, `A`'s own `Aux` 6,620, 6,881, then 6,916 and `P`'s
  5,706, 5,836, then 5,847 (the stand-ins' children's in round 0). A cycle
  of period three without stepping off was met before §3.4's third
  correction; `KeygenError::Cycle` now catches any period. At three of the
  six points of §7.2's sweep the search's declared shapes cycle, and the
  family closes through §3.6's rule (§7.5).

### 3.6 The search

`find_family` is `find`'s loop over the same schedule: each role's case
searched by `find_case` at its own `search` and its fillers' own `Aux`,
its last capacity by `widest`, until every role's `Declared` repeats its
previous; then `held_family`. It is the one place a family's shape is
searched.

**Cycles**. Every round's declared shapes are kept. A round that
declares an earlier round's shapes, not the previous one's, closes a
cycle of `period` rounds; each round of the cycle, the latest first, is
handed to `held_family`, and the first held is the found shape. When none
is held, `find_family` refuses with `KeygenError::Cycle { role, period }`,
`role` the first role whose shape moves in the cycle. A candidate refused
in the search is refused with its `KeygenError`; `find_family` and `find`
return a `Result`.

A cycle is not a tie of the search (*measured*, §7.5's points): at
$$ 
ho_A = 1/64, 
ho_P = 1/256 $$ `A` at 63 rows over $$ 2^{9} $$ has
6,735 `Aux`, so `P` is 34 rows and its `Aux` 5,544, at which `A`'s search
prices 32 rows over $$ 2^{10} $$ at 627 permutations against 656; `A`
there has 6,662, `P` is 33 rows at 5,868 `Aux`, and `A`'s search prices
63 rows over $$ 2^{9} $$ at 624. Each round's choice is strict, so a
tie-break or a rule keeping the previous shape when it is priced no worse
changes nothing; keeping it whenever it still fits would declare a PCS
the search does not find at the role's own witness, which `build_family`
refuses (`Pcs`). What breaks the cycle is the build's criterion, weaker
than the search's: the search takes the PCS at the fillers' own `Aux`,
the build checks its search at the declared capacity, so a cycle's round
whose capacity admits both rounds' fillers can hold.

The declared fixed point stays the walk's: `build_family` from the
stand-ins at the declared shape, as for a pinned shape that no search
reached. Seeding the walk from the search's candidates was rejected: the
key would depend on the search's path, which `validate` and `records`
(they re-derive the closing level from the files) do not re-run.

### 3.7 `held` and the overshoot

**The problem** (*measured* on a clear key of arity 2 and an application
of class 128, not in this repository): `build`'s walk from the stand-in
at that key's declared shape makes fillers of 5,230, 5,930, then 6,053 `Aux`
against `S`'s 5,993; the candidate over 6,053 does not fit the declared
clear region (one spare row where padded has four or five), `build`
refuses with `Build`, and `held` (*read*: it narrows `hi` on `Build`,
widens `lo` on `Aux`) runs out of capacities. The intermediate
candidate is never kept: only the closing one must hold the declared
shape. `A` is clear and of arity 2, so the family walk will meet the same
overshoot.

| option | what | cost |
| --- | --- | --- |
| 1. a lenient build | an intermediate candidate that does not fit the declared PCS takes the PCS the search finds for its witness; the closing one must be at the declared shape | reaches the key, but `held` then stops narrowing and the padded `S₂`'s found capacity moves 6,591 → 7,069 (*measured*, spike): every `S₂` pin moves, and the level commits about 478 more zero `Aux` cells |
| **2. a build that reports stepping off** | option 1, and the result says which candidates stepped off (data, not a flag) | `held` keeps its bisection, counting a stepped-off build as it counts `Build` today, so it returns the same capacity wherever today's build holds; only when no capacity holds without stepping off does it take the found one with stepping off |
| 3. a walk seeded nearer `S` | seed the build's walk with a larger stand-in | a heuristic; nothing bounds the overshoot of a later candidate |
| 4. more spare rows in the clear search | widen the clear commitment | every clear proof (`A`, at every step) pays rows to fix a keygen artifact |

**Built: option 2** (*read* from `finder::build` and `finder::held`).

- A candidate whose step at the declared PCS is refused steps off: it
  takes the case `find_case` finds for its witness at the declared
  capacity. `Analytic::stepped_off` lists the builds that did (from 0, the
  one over the stand-in). A walk that stepped off and is then refused is
  refused for that refusal's own reason (`Build`); the closing build may not step off, and one that does is
  refused as `Pcs` at the PCS it took.
- `held` counts a build that stepped off as it counts any refusal but
  `Aux`: the capacity is too wide. When its bisection closes with no
  capacity held without stepping off, it takes the first capacity tried
  that held with it (the found one, when that held).
- Where today's build holds, no candidate steps off and the walk is
  today's, so the build's result is byte-identical: `S`, `S₂` and their
  clear twins keep every pin (*measured*: `the_deployed_records_are_found`
  and every census and KAT of `fixed_point.rs` unchanged).
- It reaches that clear key and, by the same rule, the family's clear
  `A`.
- Preferring a narrower capacity at which no candidate steps off is a
  reason of its own beyond the pins: a narrower last capacity commits
  fewer zero cells (AGENTS.md §7). `held` returns the first capacity its
  bisection holds, not the narrowest: the padded `S₂`'s 6,591 is the
  midpoint of 6,114 (its own `Aux`) and the found 7,069, which does not
  hold without stepping off, while 6,159 (its first filler's `Aux`), 6,300, 6,500 and 6,590 hold too
  (*measured*, `held_moves_a_capacity_both_ways`); taking the narrowest
  would move every `S₂` pin.
- A key is defined by its closing build alone, which is at the declared
  shape under every option; stepping off changes only how the walk gets
  there.

**Built (F5):** `held_family` bisects the last capacity of the role
a refusal names (the role that stepped off, or the role the refusal
names), the others kept, each role's bracket its own; at one role it is
`held`. The bracket moves both ways:

- an `Aux` refusal of the last group raises the narrow end; one at the
  widest capacity tried drops the wide end, and the next probe is the
  filler's own `Aux`, past the found capacity (a capacity past the role's
  box is refused as `Build`);
- any other refusal, or a build that stepped off, lowers the wide end;
- when the bracket closes: the first shape held with stepping off; else,
  if the role's walk closed at another PCS (`Pcs`), the role is declared
  at that PCS at the capacity where it was met and bisected again (a
  shape so declared twice is `Cycle`); else `KeygenError::Unheld { role,
  group, last }`. An `Aux` refusal of an earlier group, whose capacity
  §4 fixes, and `Open` are returned as they are.

At one role the probes are `held`'s, a walk that stepped off and then met
an `Aux` refusal counting as `Build` and narrowing; no pin moved
(`the_deployed_records_are_found` padded and clear, `{A, P}`). At `{A, P}` the found shape holds on
the first probe. *Measured* on the join-`V` experiment of §7.5 (a patch
that shrank `A`, applied and discarded): the search found `A` at 32 rows,
and the walk from the stand-ins closed at a second fixed point at 33;
`held_family` widened `P`'s capacity past its found 6,782 to 6,869 and
6,885, re-declared `A` at 33 rows and then `P` at 34, and closed in 17
walks, where the one-role `held` cannot close.

### 3.8 What is analytic and what is built

Every candidate is analytic, as today ([`setup-phase.md`](setup-phase.md)
§3.5, the owner's rule: never prove levels to reach the fixed point): a
proof's own code run over a filler's shape, recorded over a zero-valued
stream, emitted. Searched: each role's PCS (`find_case`) and last
capacity (`widest`). Fixed by rule: earlier groups' capacities (§4).
Built and kept: only the closing artifacts and their files. Proved: nothing.
Checked: each role's searched PCS at its closing slot census against its
declared one, and each role's `Aux` against its capacities.

### 3.9 `S` through the same code

`S` is one role whose one group names itself: reverse role order is that
role, `newest` is the previous candidate, the relabel targets are all at
generation 0, the group is the last so §4 adds nothing. `step`, `find`,
`build`, `held`, `keygen`, `relabel` and `widest` each exist once.

### 3.10 A claim a host cannot ride folds in a cube (built, F5)

The join rule of [`recursion.md`](recursion.md) §4.3 joins an owed claim on
a hosted matrix (the unpack matrix, `V`) to its route when its call is the
route's, and required its rows past the host's to be the constant zero.
`{A, P}` brings two claims whose call is the route's and whose rows are
not (*measured*, the walk's first rounds):

- **a cube's claim.** `A` folds a `P` child's claims on `V_P` in a cube,
  at a point over the whole cube; in the `P` above, that call is `P`'s own
  `V`'s, and its rows past `V`'s host are challenges, not zero.
- **a claim at a stacked `V`'s group coordinate.** An `A` child's claim
  on the stacked `V_A` lands at the System step's rounds and the group
  coordinate; the run's rider binds the rounds alone (`sc::check`'s
  `n_host`), while the statement's host order counts the group coordinate
  too (`ScStep::claim_order`).

**The rule as built:** a claim joins a hosted route only when its rows
past the rows its rider binds are the constant zero — the unpack matrix's
host's, `V`'s the System step's rounds — and otherwise folds in a cube
of its own (`OwedPlan::of`'s `host_rows`, `RegionStatement::owed_plan`).
A cube is the default for any claim that joins nothing, so nothing new is
claimed; the error the old rule raised never fired at `S` or `S₂` (*measured*:
no pin moved). What it costs is §7.5's: a fold a cube, its rounds the
cube's. Each such matrix holds no table over its cubes: its claims ride
its sparse rows and power form, a two-group child's stacked `V` its
blocks' own, or, the unpack matrix's, its closed form by a held walk
([`sumcheck-kernels.md`](sumcheck-kernels.md) "Closed forms").

---

## 4. The capacity of a group before the last

**Today** (*read*): `AuxRun::of` (`morps-snark/src/recursion/proof.rs`)
places group `g`'s block at `g·K_g·2^w`, `w` the widest group's
`nu_cells`, independent of any capacity; it refuses a last child wider
than its capacity and a block past the next one's start. `AuxRun::len`
reads the last group's capacity only, so `D`'s start, the tape and the
commitment do not depend on an earlier group's capacity. The level part
records it (L16 checks only `NONE ⇔ 0`), and `setup::shaped` checks only
the last group's against the unpack matrix's `D` start. A field no check
reads is a free field (AGENTS.md §10).

**Proposed:** an earlier group's capacity is canonical, the cells to the
next group's block,

$$ c_g = a_{g+1} - a_g - (K_g - 1)\, 2^{\nu_g} , \qquad g < G - 1 , $$

the widest value `AuxRun::of` admits, which is also what `widest` would
find (it moves no PCS). `Lowered::aux_run` takes the last capacity alone
and computes the others; the setups recompute every `c_g` from the
lowered views' `nu_cells` and refuse a recorded one that differs (a
`LoadError`, beside today's last-capacity check). No format change: the
field keeps its place and its rule, its value is now determined.

**Built (F3).** `AuxRun::capacities(shapes, capacity)` computes them,
`Lowered::aux_run(lens, capacity)` and every case builder
(`case_shape`, `find_case`, `find_case_over`,
`fixtures::deployed_case_in`) take the last alone, and
`setup::capacities_recorded` holds every recorded capacity to its run in
both setups (since F4 in `cache::objects`, for every role a setup builds,
the last capacity what `D`'s start leaves). The two-group test levels
record group 0 at its gap (8,192 cells, against 5,474 and 5,172 before,
*measured*), and their level parts with group 0's capacity one cell short
are refused by the check called directly (`capacities_are_the_runs` in
`morps-snark/tests/fixed_point.rs`) and, since F4, by `L`'s verifier
setup end to end (§6.8). Their census lines did not move; their artifact
hashes and keys, computed in the tests, did.

**Left ugly, and a finding.** The cells between a group's last child's
`Aux` and the next group's block are committed zeros, because the
stacked `V`'s group coordinate aligns every group to the widest stride
. At the stage-1 test level this is about 8,192 − 5,474 = 2,718
cells; at `A` about 8,192 − 6,247 ≈ 1,900 cells, about 0.25 Mbit of
`D` (*on paper* from `AuxRun::of`, `A`'s child `Aux` *modelled* from the
clear two-group level's 6,247). Open decision 8.

---

## 5. Family keygen and the key directory

### 5.1 What is kept

| kept | one a | file |
| --- | --- | --- |
| the manifest `MORPSF01` | family | `<hex K>.morpsf`, `12 + 32n` bytes |
| the artifact `MORPSA20` / `MORPSC20` | role | `<hex H(A_r)>.morpsa` |
| the prover key `MORPSK18` | role | `<hex H(A_r)>.<sha3(label)>.morpsk` |
| CART files | object, by content | the union: one file however many roles' tables name it |

**Shared** (one file): `keccak.m` (one digest whatever the level's size),
`field.frobenius`, `pcs.untwisted_duals` (the same file in `S`'s and
`S₂`'s directories, *measured* below), and each role's `level.system`,
named by both its own children's parents: `sys_A` in `A`'s table (group
0) and `P`'s (group 0), `sys_P` in `A`'s (group 1).

**Per role**: the unpack matrix (`keccak.x_gather`), the framing and
label vectors, the SC file (`A`'s holds the stacked `V_A`, `R_A` over two
groups, one file, `cart::stacked_artifact`), and `pcs.encode` (its dims
are the role's PCS's; *read*: `S` and `S₂` have different ones).

**The prover key stays one a role and keeps its format** (*read*,
`prover_key::objects`): it holds the role's own CART checksums, its
`Aux` cells before `D`, its deferred vectors, its configuration and its
schedule, which at a fixed point are both the level's own side and its
children's. Over a family they are the role's own; a group's child side
is read from *its* role's key (§6.2). A trusting setup of `A` reads both
keys, as does `P`'s. `prover_key::read` finds "the one key of `label`";
with two under one label it reads the role's by its hash
(`read_checked` already does).

### 5.2 `cache::Family` and the directory

- `cache::Family { manifest, artifacts }` (*read*) is unchanged; the
  family keygen returns `FamilyKey { family: cache::Family, carts: cache::Files }`,
  `carts` holding every role's prover key. `setup::Key<K, M>` becomes role
  `r` of a family key, typed, for the setups' existing `from_key`.
- `cache::kept` writes a family through `Family::with_carts` (*read*:
  each artifact under its hash, the manifest under its key).
- `cache::family_parts` (*read*) already reads one manifest and every
  role's artifact. `cache::found` over a family validates each role by
  `Role::validate`: the validating `ProverSetup` of that role at its type,
  then `records` (its level records its artifact byte for byte).
- The key directory's name digests the family spec: each role's arity,
  label, application shape, mode magic, search options and group list in
  role order. `S`'s directory name changes once; a cache, not a pin.

### 5.3 Sizes

*Measured* (the key directories under this worktree's
`target/fixed-point-cache`, written 2026-11-27, summed 2026-11-28, not
re-validated against `6bd7b6acf`):

| file | `S` | `S₂` |
| --- | --- | --- |
| SC file (`sc.views`, `sc.rest` and bit forms) | 697,872 | 772,016 |
| artifact | 168,050 | 195,016 |
| `level.system` | 125,200 | 137,776 |
| prover key | 30,354 | 58,233 |
| framing and label vectors | 9,408 | 12,720 |
| unpack matrix | 6,528 | 9,664 |
| `keccak.m`, `pcs.encode`, `field.frobenius`, `pcs.untwisted_duals`, manifest | 2,892 | 2,892 |
| **total, 11 files** | **1,040,304** | **1,188,317** |

**Built (F5)** as §5.1 and §5.2 say: `finder::FamilyKey { family,
carts }` and `finder::keygen_family`; `cache::{kept_family, found_family,
keygen_family, keygen_family_in}`, and `cache::{kept, found, keygen,
keygen_in}` are them at the family of one (`Key::of_family` types role
0). `found_family` validates each role through its `cache::Validate` and
`family_parts` now refuses an artifact the manifest does not name (so a
family of one's directory with a second artifact is refused as before).
The key directory's name is each role's `k{K}` joined by dots and a
digest of the roles' descriptions (`S`'s became `k1-…` of another
digest; `{A, P}`'s is `k2.k1-…`).

*Measured* for `{A, P}` (`check-release`, the directory keygen wrote,
2026-11-28): **19 files, 3,947,214 B**.

| file | bytes |
| --- | --- |
| SC files: `A`'s stacked (both groups), and two one-group files | 1,478,432 + 870,080 + 747,504 |
| artifacts `A`, `P` | 227,429 + 188,864 |
| `level.system` `sys_A`, `sys_P` | 148,704 + 131,248 |
| prover keys `A`, `P` | 60,802 + 37,611 |
| framing and label vectors (two files) | 18,592 + 11,216 |
| unpack matrices (two) | 14,880 + 8,512 |
| `keccak.m`, two `pcs.encode`, `field.frobenius`, `pcs.untwisted_duals`, manifest | 1,632 + 832 + 400 + 400 + 76 |

Every CART file is reached from both roles' files (each role's child
shape holds the other's), so by role: `A`'s artifact and prover key
288,231 B, `P`'s 226,475 B, the 14 CART files 3,432,432 B shared. Which
role's objects the two one-group SC files are is not attributed here.
The model's 18 files and 2.3–3.0 MB (below) were short by one SC file
and by 0.9–1.6 MB.

*Modelled* for `{A, P}` without an application: 18 files (the manifest,
2 artifacts, 2 prover keys, 13 CART files: 3 shared constants, 2
`level.system`, and per role an SC file, unpack matrix, vector file and
`pcs.encode`). About 2.3–3.0 MB, the range set by `A`'s stacked SC file
(0.8–1.5 MB: two groups' views on a block diagonal). An application adds
its rows to `A`'s SC file. This is far past the 500 KB cache bound
`mem_phases score` prints.

---

## 6. Family setups

### 6.1 What a child shape needs, and why there is no regress

A `ChildShape` (*read*, `honest::ChildShape`) is its role's schedule,
content, plan, `level.system` (`middle`), files and public item. Its
files (`ChildFiles`) are the role's unpack matrix, configuration,
vectors, code and `level.system`, and `below`: one `BelowGroup` a group
of the role, each its SC matrices and **its children's bare files**,
plus the stacked `V`, `R` past one group.

So the child shape of role `r` needs:

| from | what |
| --- | --- |
| `r`'s artifact and the store | its own objects (§1) |
| each child role `r_g` | its bare files only: unpack matrix, configuration, vectors, code, `level.system` |
| a grandchild role | nothing as files; its **tape and plan**, which `r_g`'s own lowering reads to derive `r_g`'s configuration and vectors |

Every item is a function of one role's artifact and the store, or of a
role's lowering over its groups' roles' tapes and plans. The role set is
finite, so building every role's own objects once, then every child shape
from them, terminates. (`setup::role_child`'s refusal, "a child of a child
of another role is stage 3's", guarded exactly this.)

### 6.2 Three passes over the roles

1. **Decode**: each role reachable from the setup's role (for `{A, P}`
   both, from either), at its group's mode (§6.7): content, plan
   (`honest::plan_in` under the label), schedule.
2. **Own objects**, each role once: its hash layout over its groups'
   roles' tapes (`cache::layout_of` a group, stacked), one SC consumer a
   group over that group's role's plan and `level.system`, the lowering,
   unpack matrix, configuration, vectors, code. A trusting setup takes the
   held objects from the role's prover key (`cache::Read::Key`), a
   validating one derives them (`cache::Read::Files`).
3. **Assemble**: each role's `ChildShape` from its own objects and its
   groups' roles' bare files; the setup's own side (`Kept`) from its own
   role's objects; one group side a group.

`P`'s setup builds `A`'s and `P`'s objects; `A`'s builds both too. So
does a `VerifierSetup` of `P` alone: `P`'s owed claims are on
`A`'s objects. Its cost is counted in §7.

### 6.3 `ProverSetup`

```rust
pub struct ProverSetup<const K: usize, M: LevelMode = Pads> {
    label: Vec<u8>,
    key: [u8; 32],              // the family's K (today: family_key(hash) of a family of one)
    kept: Arc<Kept<M>>,         // the role's own side
    groups: Vec<GroupSide>,     // in group order
}
pub(crate) struct GroupSide {
    role: RoleId,
    slots: Range<usize>,
    child: Arc<ChildShape>,     // role r_g as a child; one Arc a role, shared by its groups and, at S, by kept
    code: OpeningCode,          // r_g's PCS's code, for the reload
    calls: Vec<u32>,            // honest::deferred_calls of r_g's tape
}
```

| entry point | change |
| --- | --- |
| `new(artifact, carts, label)`, `over`, `checked` | each the family form at a family of one, role 0, as `VerifierSetup::new` already is |
| `of_family(family, role, carts, label)` (trusting), `over_family`, `checked_family` (validating) | new; §6.2 |
| `prove(children: [Child; K], ..)` | the guard per slot: `children[c]` is a proof of its group's role's artifact |
| `first`, `empty_slots` | each slot its group's dummy (§2.2) |
| `prove_step_files`, `prove_step_file` | slot `c` parsed at its group's role's file shape (`child.artifact.file_shape()`), its header checked against the family key and label, reloaded with its group's code, calls and consumer (`cache::reload` already takes the code and consumer) |
| `records`, `rows_are_s`, `with_sc` | per group: the stacked SC file's rows rebuilt from every group's plan |
| `ChainProof::child` | filled as its own child only when the role has a group of its own role (`A`, `S`: that group's consumer); `P`'s proofs reach `A` as files (open decision 5) |

Today's `proof_of` fills a proof as its own child with `kept.case.sc()`,
and `built` asserts that a level's own vectors are its children's: both
are fixed-point facts and hold at `S`; at a family they are the group of
the own role's.

### 6.4 `VerifierSetup`

`VerifierSetup::of_family` (*read*) loads a level over its own role
(`assembled`) or one group over a fixed point of another role
(`over_role`, `role_child`), and refuses two groups, a stand-in group and
a role of a third role's children. Proposed: one path, §6.2's, for every
group list; `over_role` and the `own_role` branch go. It keeps the
stand-in refusal (a stand-in's files are no artifact's). Its own PCS is
its own artifact's (`Kept::pcs`).

### 6.5 Stacked `V`, `R` and `level.system` at two groups

- **`level.system_g`** at index `3 + g` (`lower::Matrices::system(g, G)`),
  read from the store by role `r_g`'s `system_hash()`, the hash F8 already
  ties to that index's group order. `cache::sc_declared` reads
  `Matrices::system(0, 1)` today; it takes `(g, G)`.
- **The SC file** past one group is one stacked file
  (`cart::stacked_artifact`, `consumer::StackedMats`). `ScMatrices::read`
  reads a one-group file (`cart::views_in`). Unbuilt: a reader that
  splits the stacked file into each group's `V` block and `R` columns, or
  the validating setup's rebuild of each group's rows from its plan
  (`honest::views`) checked against the stacked digests. Proposed: the
  reader, since the trusting setup must not rebuild.
- **The per-group check** of `cache::child_of`, "the store's
  `level.system` is the children's", runs per group.

### 6.6 The `ChildShape` hybrid

`cache::child_of` and `child_side` (*read*) return one `ChildShape` whose
`schedule`, `artifact` and `files` are the **parent's** and whose `plan`
and `middle` are the **children's**. At a fixed point the two are one
role, so it is a true child shape. `over_role` uses it as `own`, the
level's own side, beside the real child shape: a value that is neither.

Proposed: `child_side` returns the role's own objects (§6.2 pass 2), and
a `ChildShape` is only ever assembled from one role's objects (pass 3).
`Kept` holds the own side; a `GroupSide` holds a role's `ChildShape`. At
`S` both come from the same objects and share one `Arc`, so nothing is
built twice.

### 6.7 Where a mode is a value

Matches on a recorded mode today (*read*):

| site | what |
| --- | --- |
| `setup::role_child` (`morps-snark/src/recursion/setup.rs`) | `match g.mode` into `Artifact::<Pads>` / `Artifact::<Clear>` decoding: the one place in the recursion |
| `Content::bytes_at` (`morps-artifact/src/artifact/pads.rs`) | the bytes of a content at a mode, for a family-directory writer |
| `Admitted::admit`, `Admitted::mode` (`morps-decider/src/run.rs`) | the magic to the typed decode, and back to a tag |

`RegionStatement::groups` builds a tag from the walk's salt; it matches
nothing.

**No new site.** The setups decode every group's role through
`role_child`; its arm, now at the role's type, also builds the group
side's `code` (`Pcs::<Mc::Pcs>::of_artifact`), so the reload needs no
second match, and a proof file's shape is its content's, its salt its
tape's, so the parser needs no mode. The family finder and keygen
take modes as types from `RoleSpec<K, M>` and write each role's bytes
from its typed `Recorded<M>`; `found` validates through `Role::validate`
at the role's type. The decider is unchanged.

### 6.8 Built (F4)

*Read* from `morps-snark/src/recursion/{setup,cache}.rs`; numbers
*measured* (`check-release`, sizes deterministic) by
`a_family_of_two_modes_loads_and_proves_at_every_role` in
`morps-snark/tests/fixed_point.rs`.

**The passes.** Pass 1, `setup::decode_roles`: the own role at the
setup's `M`, every role its groups reach once, each other role through
`role_child`'s arm at the mode the first group naming it records (a later
group recording another mode for it is refused), into `cache::Decoded`
(content, plan, opening code, opening statement, and the mode tag its query set's salt names). Pass
2, `cache::objects`: each role's `level.system` read once, each role's
hash layout over its groups' roles' tapes (the images then dropped), and
`cache::Objects` a role (`objects_of`: each group's SC consumer, read
from the SC file holding both the `V` and the `R` bit forms the level
declares, since two levels over one role's children with different
applications share `V`; the lowering, the `Aux` run whose last capacity `D`'s start leaves, every
recorded capacity checked, the unpack matrix, the configuration and the
schedule, and its files with nothing below them). Pass 3,
`cache::child_shape` and `setup::assembled`: a role's child shape from its
objects, below a group of its own role its own bare files and below
another's that role's files with its groups' bare below them (§3.4's
shallow form, built from objects, so no regress); the own role's case is
its own objects moved in.

**What differs from §6.2–§6.7.**

- **The hybrid split (§6.6) is a deletion.** `cache::{child_of,
  child_side, layout_of}`' one-group forms, `setup::{assembled, shaped,
  over_role, extract}`, the `CaseShaper` choice and
  `case::case_at_fixed_point` are gone; the case is never re-derived
  through `case_shape` by a setup. `Kept` holds the own side, a
  `GroupSide` a role's `ChildShape`; at `S` both come from the one role's
  objects and share their `Arc`s.
- **`GroupSide` is `{ child, opening, calls, parse }`.** No `role` and no
  `slots`: the role is the level part's and the slots the layout's
  (`ProverSetup::slot_groups`). `opening` is an `Arc<OpeningCode>`
  (`Pcs::shared_code`, three lines in `morps-pcs`); `parse` is
  `fn(&[u8], &Content)`, the file shape made from the content at each
  call.
- **The validating prover setup reads every reached role's prover key**
  (`ProverSetup::over_family`: each checked and vouched for), not the own
  role's alone; the trusting one reads each by its hash
  (`prover_key::read_at`) and builds one store from their CART lists
  (`cache::held_store`, a file two keys name once), of the files a reached
  role's tape names a matrix of. Past one group keygen writes the stacked
  SC file and no group's own, which no tape names. The own role's key is read before anything is decoded,
  so a setup of an `S` the directory has no key for is refused as
  `Missing`, as before.
- **The stacked SC reader** is `cart::split_in`: the stacked `V`'s
  blocks walked off the file at the widest group's rows, `R` read once,
  each group's `V` and `R` columns back at the group's rows, and the
  step's `StackedMats` as the file holds them, its digests the store's
  content hashes. Nothing is written or hashed; a group's `ScMatrices`
  carries the stacked file's digests (`ScMatrices::in_stack`), which the
  level declares (`ScStep::digests`), and its `R` is cut from the stacked
  `R` only when read (`consumer::GroupRest`): no proving step reads it. A
  group at the widest rows holds its block as its own `V`. Pass 2 builds the roles of one group first and
  holds one `V` and one `R` of each content (`cart::held_or_built`): `A`'s
  group of `A` children and `P`'s level verify the same children, so both
  setups hold the one file's matrices once. The key's check re-stacks the
  groups' rows and compares (`ProverSetup::records`). At one group nothing
  changes (`ScMatrices::read`).
- **`cache::admitted`** checks a contraction's vector among the level's
  own and every descendant's in its groups' files: `L` contracts `S`'s
  vectors (§3.4: another role's vector stays where it is).
- **Filling a proof as its own child** uses its own-role group's consumer
  (`Kept::own`); a role without one (`L`) is filled by
  `honest::witness_of`, unchecked, as §6.3 and open decision 5 propose.
- **Entry points.** `ProverSetup::{of_family, over_family}` beside
  `VerifierSetup::of_family`; `new`, `over` and `checked` are them at a
  family of one (`cache::Family::held`, the hash the key names, or the
  hashed artifact's). `checked_family` was not needed.
- **One setup a family** ([`setup-memory.md`](setup-memory.md) §4):
  passes 1 and 2 are `setup::FamilySetup`'s, once for every role it
  holds, each role behind a type-erased `TypedRole` at its mode (pass 1
  decodes a role no group names at its magic's mode,
  `ModeTag::of_magic`); pass 3 (`assembled`, the level shape) runs on a
  role's first `FamilySetup::prover::<K, M>` and is shared after, a role
  of another mode or arity refused. A `ProverSetup` holds `Arc`s of the
  objects it reads, so it outlives the family setup. `ProverSetup::of_family`
  and `over_family` are a family setup of the roles `role` reaches, given
  up for the one prover (`into_prover`, which drops the other roles'
  objects before the level shape); a validating one checks a role
  (`cache::admitted`, `records`) as its side is built.
- **The prover-key risk did not materialise.** Every group side is built
  from its role's own key: no object of a child side differs from the
  role's own. `MORPSK18` is unchanged.

**`{S, S°, L}`** (§2.5): `S°` is the clear `S` but for its group's role
word, `L` (padded, two groups) is at 29 committed rows and 4 `L`-rows in a
box of $$ 2^{5} $$, $$ 2^{10} $$ columns, domain $$ 2^{16} $$, 31 queries,
grinds 15 and 1, the finder's over a proof of each. Both setups of every
role load from the family directory (written and read back); the
validating setup of `L` records `L` (`ProverSetup::records`, its rows
each group's). `L` proves and verifies (its own verifier and the
verifier's setup, the same accumulator) over a proof of each role, over
the dummies of both groups, over two proof files, and over a file with a
dummy in the other group each way; the decider decides it from the
family's files, a sampled tamper sweep over its file finds nothing (386
files refused), and its layout's zero-knowledge facts and hidden-degree
bounds hold. A proof of `S°` in `S`'s slot is refused by the slot's parser
(`LoadError::File`); the family with `L`'s group 0 one cell short is
refused by `L`'s verifier setup (`capacities`). The padded level over the
clear `S` (one group over another role) proves through
`ProverSetup::of_family` over a dummy and over a proof file.

| `L` | value |
| --- | --- |
| proof | 92,088 B (stream 65,808 B) |
| own `Aux` (as a child) | 6,672 |
| verifier multiplications | 9,112 |
| FS blocks | 1,142 |
| `D` | 2,009,728 bits; `Aux` run 13,364 cells |
| accumulator | `(6, 9)`: joined the map and both groups' `level.system`; owed each group's `unpack`, `V`, `R` and framing contraction, and group 0's label contraction |

The nine owed objects are the test family's, as the eighth of `{S, B,
L}` is (`lowering.md` §5.10): each child is a proof of a one-group
artifact, whose own `R` is not `L`'s stacked one, so each child's claim on
its `R` folds in a cube of its own. That a child's claims on the stacked
`R` join at a two-group fixed point is F6's (§10).


---

## 7. The measurement stage 3 exists for

### 7.1 What is measured

At the family's closing artifacts, no application, for `A` and `P` each:
proof bytes (the bound `Stats::proof_bytes_max` and a proved proof's
file), stream bytes, own `Aux`, verifier multiplications, FS blocks,
permutations a child, `D` bits, committed rows, the accumulator
`(own, owed)` with each owed object's handling (joined or cube) printed,
the zero cells of §4; the family's cold keygen time; the family
directory's bytes by role (`mem_phases score`); the prover's CPU, wall and
peak heap above its start for `A` and `P` (`morps-snark/tests/proof_meter.rs`'s
bracket); and each setup's peak and build time.

**Conditions** (AGENTS.md §8): sizes are deterministic and need none.
Timing and memory: `--release` for the final figures (`check-release`
while iterating), `RAYON_NUM_THREADS=1`, the machine's load stated
(`uptime`), CPU beside wall, the pinned seed, and `S₂` measured in the
same run as the baseline. `S₂`'s recorded prover budget is
`proof_peak` 16,596,159 B, `step_peak` 18,986,247 B, `setup_peak`
4,783,011 B (*measured*, `morps-snark/tests/prover_memory.rs`).

**Baselines** (*measured*, the pins): `S₂` padded without
an application 93,224 B, own `Aux` 6,114, 1,540 permutations a child;
`S` padded 73,912 B. The like-for-like comparison for `P` without an
application is `S₂` without one.

### 7.2 The sweep

`what_if` per role: `ρ_P ∈ {1/64, 1/256, 1/1024}`, `ρ_A ∈ {1/16, 1/64}`,
six family keygens, each role's grind the search's. At `S₂` a cold
keygen is 2.5 s (*measured*); a family keygen walks two
roles a round, so minutes for the grid (*modelled*).

### 7.3 Go / no-go for an application

Recommended criterion (open decision 7):

- **Go** if, at a swept point, `P` without an application is at most
  83,900 B (10% under `S₂`'s 93,224 B, like for like), `A`'s prover CPU per
  step is at most 1.25 times `S₂`'s in the same run, `A`'s proof peak is
  within 10% of `S₂`'s recorded 16,596,159 B, and `P`'s prover is no
  slower than `S₂`'s.
- **No-go** otherwise: the family saves nothing over `S₂`.
- The accumulator counts are reported, not fitted: a count other than
  `(6, 7)` and `(5, 8)` is explained before the go.

### 7.5 Measured (F6)

*Measured* 2026-11-28 by `the_family_a_p_chain_is_proved_and_decided`,
`the_family_rate_sweep` (`morps-snark/tests/fixed_point.rs`) and
`prover_memory.rs`, all at `--profile check-release` (no `--release` run);
sizes are deterministic.

**The family at the declared point** (ρ = 1/64 both; `A` 33 committed
rows and 1 `L`-row in a box of $$ 2^{6} $$, $$ 2^{10} $$ columns, domain
$$ 2^{16} $$, 31 queries, grinds 14 and 1, capacities `[8192, 6209]`; `P`
34 and 6 in a box of $$ 2^{6} $$, $$ 2^{9} $$ columns, domain $$ 2^{15} $$,
31 queries, grinds 16 and 0, capacity `[6946]`), at the chain's steady
proofs `A₂` and `P₃`; every proof of the chain has its role's numbers:

| | `A` | `P` | `S₂` padded, no app | sent today |
| --- | --- | --- | --- | --- |
| proof | 94,328 B | 80,920 B | 93,224 B | 94,056 B |
| stream | 68,544 B | 52,160 B | 64,464 B | |
| own `Aux` | 6,838 | 5,806 | 6,114 | |
| verifier multiplications | 9,137 | 7,734 | | |
| FS blocks | 1,169 | 992 | | |
| permutations a child (analytic) | 1,514 | 1,603 | 1,540 | |
| permutations to verify | 1,603 | 1,426 | | |
| `D` | 2,430,336 bits | 1,297,664 bits | | |
| committed rows (with `L`-rows) | 34 | 40 | | |
| accumulator `(own, owed)` | `(6, 10)` | `(5, 11)` | `(5, 2)` | |

**The accumulator against `(6, 7)` and `(5, 8)`.** The owed objects are
15 at each role. `A` joins `R_A`, the map, `sys_A`, `sys_P`, `V_A` and
`unpack_A` and folds in cubes `R_P`, `unpack_P`, `V_P` and six
contractions; `P` joins the map, `sys_A`, `R_P`, `unpack_P` and `V_P` and
folds `R_A`, `sys_P`, `V_A`, `unpack_A` and six contractions. The foreign
matrices are the model's (3 and 4); the contractions are six, not four,
because the stacked `A` has a framing and a label vector a group
(`fr_A0`, `lb_A0`, `fr_A1`, `lb_A1`) beside `P`'s pair. Each outgoing
accumulator carries one owed claim more than the model's cube objects
(*measured*, the printed owed plan). In `A` it is `V_A` at
$$ (25, 23) $$, a cube of three claims: the `A` child's own `V_A` claim
at the group coordinate, and two cube terminals, the `A` child's and the
`P` child's cubes of `V_A`. In `P` it is `V_P` at $$ (24, 22) $$, the
terminal of `A`'s cube of `V_P`. A cube's terminal is at a point of
challenges in every row, so no route's rider binds it: binding the group
coordinate in the System step would take one of `A`'s three claims out
of its cube and leave the cube, the owed claim and `P`'s cube (tried;
nothing was kept).

**What the foreign claims cost**: `A`'s cubes
of `P`'s matrices are 308 scalars (`R_P` 78, `unpack_P` 92, `V_P` 138,
about 71 FS blocks), its contractions 359 scalars (about 83 blocks); `P`'s
cubes of `A`'s are 212 (`R_A` 40, `sys_P` 28, `V_A` 96, `unpack_A` 48, about
54 blocks), its contractions 204 (about 52 blocks). Each cube is its own
stream on the statement folds' schedule (6 cubes in `A`, 7 in `P`).

**The rate sweep** (§7.2; proof bounds `Stats::proof_bytes_max`, the
grinds the search's):

| ρ_A | ρ_P | `A` proof | `P` proof | `A` own `Aux` | `P` own `Aux` | rounds, stepped off |
| --- | --- | --- | --- | --- | --- | --- |
| 1/16 | 1/64 | 108,776 B | 82,056 B | 6,733 | 5,602 | 8, round 2 of each |
| 1/64 | 1/64 | 94,328 B | 80,920 B | 6,838 | 5,806 | 7, none |
| 1/16 | 1/256 | 108,072 B | 76,312 B | 6,890 | 5,664 | 9, rounds 2 and 3 of each |
| 1/64 | 1/256 | 93,784 B | 75,016 B | 6,832 | 5,809 | 7, round 2 of `P` |
| 1/16 | 1/1024 | 108,104 B | 72,264 B | 6,828 | 5,668 | 8, none |
| 1/64 | 1/1024 | 93,256 B | 70,904 B | 6,504 | 5,704 | 7, none |

The last three close through a cycle of the search's declared shapes
(§3.6; before it `find_family` panicked after 16 rounds there), each
at the cycle's latest round and the capacities `held_family` reached:

| ρ_A | ρ_P | cycle | `A` declared | `P` declared |
| --- | --- | --- | --- | --- |
| 1/64 | 1/256 | 2 rounds: `A` 63 rows over $$ 2^{9} $$ and 32 over $$ 2^{10} $$, `P` 33 and 34 rows | 32 rows and 1 `L`-row over $$ 2^{10} $$, domain $$ 2^{16} $$, 31 queries, `[8192, 5895]` | 34 rows and 6 over $$ 2^{9} $$, domain $$ 2^{17} $$, 23 queries, `[7059]` (widened past the found 7,045) |
| 1/16 | 1/1024 | 2 rounds: `A` fixed, `P` 36 and 37 rows | 33 rows and 1 over $$ 2^{10} $$, domain $$ 2^{14} $$, 48 queries, `[8192, 5928]` | 37 rows and 6 over $$ 2^{9} $$, domain $$ 2^{19} $$, 18 queries, `[7088]` |
| 1/64 | 1/1024 | 3 rounds: `A` 31 rows, `P` 32, 33 and 33 rows | 31 rows and 1 over $$ 2^{10} $$, domain $$ 2^{16} $$, 31 queries, `[8192, 5951]` | 33 rows and 6 over $$ 2^{9} $$, domain $$ 2^{19} $$, 18 queries, `[6864]` |

Nothing was tuned.

**The prover** (`prover_memory.rs`, `check-release`, one thread of its
own rayon pool, load averages 16.2, 20.0 and 23.8 by `uptime`, the pinned
seeds, the baselines in the same run first; three runs each, identical
byte figures, CPU the prover's bracket). Each role beside the
self-recursive level of its own mode and arity: `P` (padded, one child)
beside `S`, `A` (clear, two children) beside the clear `S₂`:

| | prover CPU | proof peak | step peak |
| --- | --- | --- | --- |
| `S₂` (padded) | 0.205–0.206 s | 16,384,623 B | 18,879,025 B |
| `S` (padded) | 0.092–0.093 s | 7,077,243 B | 8,318,093 B |
| `P` (padded) | 0.140–0.141 s | 11,737,902 B | 14,021,455 B |
| `S₂` (clear) | 0.191–0.195 s | 16,120,783 B | 18,624,481 B |
| `A` (clear) | 0.229–0.232 s | 16,659,991 B | 20,713,081 B |

The setups' figures are in **The setups** below. Each statement fold of a cube on a child's
`V` folds from its closed form (a two-group child's stacked `V` from its
blocks', `Stacked::closed_mle`), so no table over the parent's cubes is
built; each selector holds one pair a distinct body, not a term
(`select_body`).

What is left, by phase mark against the baseline (*measured*, the marks'
CPU and peaks above the proof's start):

- **`A` against the clear `S₂`**, +0.04 s:
  - the statement folds, +0.033 s (accumulation): 43 owed claims against
    22, cubes of `V_A` at its group coordinate (3 claims, 13 ms, the cube
    of §3.10's second bullet), of `P`'s unpack matrix and `V` (5 claims,
    9 ms), of `R_P` (2 claims, 3 ms) and of 21 contraction claims. A
    closed rider evaluated its contraction twice a round, claims × about
    20,000 entries × 2 × 48 rounds;
  - the level's own run, +0.002 s (accumulation): it evaluates the owed
    objects' leaves again, 22 matrix calls (2.2 ms) against 12 (0.7 ms)
    and 24 contractions against 10;
  - the selectors, +0.005 s, the lincheck, +0.003 s, and the SC consumer,
    +0.0035 s (the groups, not accumulation): 45 and 26 selector terms
    against 25 and 14, both groups' claims; the stacked `V`, `R` and two
    `level.system`s. The peak, 15.89 MiB above the start against 15.37, is
    the SC consumer's shared rounds over both groups' riders.
- **`P` against `S`**, +0.05 s and +4.6 MiB:
  - the statement folds, +0.022 s, and the peak, 11.2 MiB above the start
    (accumulation): 23 owed claims against 11, the closed cubes of `A`'s
    `V`, unpack matrix and `R` and of `P`'s `level.system`, and 12
    contraction claims whose tables (two of 74,816 entries and one of
    63,488, a bit each, held as field elements) are live across the joint
    schedule;
  - the level's own run's leaves, +0.0023 s (accumulation), as `A`'s;
  - a larger level (the child, not accumulation): `P` verifies `A`, a
    two-child level whose transcript is 1,169 blocks against `S`'s 933,
    so its `D` is 1,297,664 bits against 1,034,688 and its box
    $$ 2^{24} \times 2^{22} $$ against $$ 2^{23} \times 2^{21} $$ (χ +0.011 s,
    about 1–2 MiB more in every phase). Of those blocks 70 are `A`'s own
    cubes (against the clear `S₂`'s 1,099) and the rest `A`'s arity;
  - the opening's grind, +0.010 s: a nonce count the transcript sets
    ([`prover-cost.md`](prover-cost.md) §7), not work.

**The setups** (*measured* 2026-11-28 by `prover_memory.rs`'s
bracket and a scratch copy of it, `check-release`, one thread of its own
rayon pool, the pinned seeds, three runs of identical bytes; setup CPU the
least of three runs at load about 18; before is `35df40422`, after this
change, in one harness). The trusting setup of each role from the family
directory beside the self-recursive level of its mode:

| setup | peak before | peak after | kept before | kept after | CPU before | CPU after |
| --- | --- | --- | --- | --- | --- | --- |
| `S` | 4,012,565 B | 3,997,207 B | 3,218,087 B | 3,218,023 B | 2.5 ms | 2.4 ms |
| `S₂` padded | 4,487,088 B | 4,485,291 B | 3,692,303 B | 3,692,239 B | 3.7 ms | 3.5 ms |
| `S₂` clear | 4,447,268 B | 4,445,471 B | 3,648,717 B | 3,648,653 B | 3.6 ms | 3.5 ms |
| `A` | 36,078,377 B | 10,552,006 B | 12,717,504 B | 7,685,828 B | 70.6 ms | 14.4 ms |
| `P` | 38,257,701 B | 10,552,006 B | 12,411,954 B | 7,380,490 B | 69.3 ms | 11.4 ms |
| `A`, `P` validating | 36.1, 38.3 MB | 11,299,896 B | 12.7, 12.4 MB | as trusting | 90, 94 ms | 32, 32 ms |
| `A` verifier's | 36,031,691 B | 21,098,442 B | 13,465,923 B | 8,434,367 B | 140 ms | 70 ms |
| `P` verifier's | 38,315,989 B | 15,796,876 B | 12,655,214 B | 7,623,834 B | 117 ms | 60 ms |

The one-group setups' validating and verifier's figures fall by 24 to
14,585 B (peak) and 24 to 64 B (kept). Every proof's stream and deferred
outputs hash the same before and after (`S`, `S₂` both modes, `A`, `P`
over each, the validating `A`).

**What each setup holds** (*measured* by an allocation tracer over every
allocation, by its backtrace; each column sums to the bracket's figure
plus the tracer's 1,536 B). Kept at the end:

| object | clear `S₂` | `A` | `A` − `S₂` | `S` | `P` | `P` − `S` |
| --- | --- | --- | --- | --- | --- | --- |
| one-group SC `V` and `R` (`ScMatrices::read`) | 1,932,108 | 2,067,376 | +135,268 | 1,872,200 | 2,067,376 | +195,176 |
| stacked `R` | | 1,366,704 | +1,366,704 | | 1,366,704 | +1,366,704 |
| stacked `V`'s block of `P` children | | 982,084 | +982,084 | | 982,084 | +982,084 |
| `level.system`, each role's | 232,688 | 472,256 | +239,568 | 204,404 | 472,256 | +267,852 |
| the other role's artifact, decoded | | 547,488 | +547,488 | | 666,979 | +666,979 |
| the own artifact, decoded | 553,764 | 664,027 | +110,263 | 498,384 | 544,832 | +46,448 |
| the own artifact's bytes | 189,676 | 227,429 | +37,753 | 173,494 | 188,864 | +15,370 |
| the lowering (`HashLayout` copy, steps) | 221,120 | 430,856 | +209,736 | 194,912 | 228,736 | +33,824 |
| hash layout pieces (`layout_of`) | 89,200 | 147,296 | +58,096 | 55,464 | 114,240 | +58,776 |
| deferred vectors, each role's | 107,470 | 165,346 | +57,876 | 46,694 | 165,346 | +118,652 |
| unpack closed forms, each role's, and their files | 148,708 | 289,400 | +140,692 | 81,036 | 284,232 | +203,196 |
| contraction tables (`owed::Tables`) | 99,402 | 125,758 | +26,356 | 25,546 | 125,758 | +100,212 |
| child plans (`plan_in`) | 41,125 | 111,068 | +69,943 | 35,577 | 111,068 | +75,491 |
| SC consumer shapes | 14,209 | 53,257 | +39,048 | 13,273 | 28,100 | +14,827 |
| setup shell, PCS code, tracer row | 20,719 | 37,019 | +16,300 | 18,575 | 35,451 | +16,876 |
| **total** | **3,650,189** | **7,687,364** | **+4,037,175** | **3,219,559** | **7,382,026** | **+4,162,467** |

Every extra is read by a proving step (*read* from the code), each held
once and in the one-group objects' form (`Views` over CSR, `WeightedRows`,
the unpack matrix's affine closed form):

- one-group SC `V` and `R`: `P`'s level's, over `A` children (the file
  `15df…`). `A`'s group 0 runs on its `V` (`ScChildren`) and folds the
  stacked block that is the same `Arc`; the `P` child's cubes of `V_P`
  and `R_P` fold its bit forms (`ViewsBits`' closed rider, which walks the
  entries). In `P` the same objects are `P`'s own level's.
- stacked `R`: the level's `R`, the SC consumer's short sumcheck and the
  fold of `R` (`ScBits::rest`). A group's own `R` past one group is not
  held: it is cut from this one only when read (`GroupRest`, by the key's
  checks, a debug build's row check and `cache::store_files`).
- stacked `V`'s block of `P` children: group 1's run (`ScChildren`) and
  the stacked `V`'s fold (`Stacked::of_blocks`).
- the other role's `level.system`: that child's owed claim on it, joined
  into the fold of the hosted `level.system`s (`WeightedRows`).
- the other role's artifact, decoded: reloading that child's proof runs
  its compiled tape (`honest::reloaded`); decoding it at each proof
  instead would cost each proof its decode.
- the other role's deferred vectors and unpack closed form: that child's
  contraction claims (`FixedLeaf` tables) and its cube of `unpack_P`
  (`AffineMle`), whose CART file is held as the unpack matrix's.
- plans, consumer shapes and contraction tables: one a role, a group or a
  contraction (`A` has two groups and six contractions against `S₂`'s one
  and two).
- `A`'s own artifact and lowering are larger than `S₂`'s: its tape and its
  `HashLayout` hold two groups' walks. Not the family's.

So `A` keeps clear `S₂`'s 3,650,189 B, plus 3,889,159 B the other role's
objects and the second group need (every row but the own artifact's two),
plus 148,016 B of its own larger artifact and its bytes: 7,687,364 B. `P`
keeps `S`'s 3,219,559 B, plus 4,100,649 B the same way, plus 61,818 B of
its own artifact: 7,382,026 B. Nothing is unattributed.

At the peak, both 10,552,774 B (tracer) during pass 2's second role:

| object | clear `S₂` | `A` | `A` − `S₂` | `S` | `P` | `P` − `S` |
| --- | --- | --- | --- | --- | --- | --- |
| store CART bytes | 923,448 | 2,688,240 | +1,764,792 | 859,384 | 2,688,240 | +1,828,856 |
| the lowering and hash layout (both roles') | 317,056 | 1,282,528 | +965,472 | 451,496 | 1,282,528 | +831,032 |
| every kept object above, as far as built | 3,205,735 | 6,582,006 | +3,376,271 | 2,687,095 | 6,582,006 | +3,894,911 |
| **total** | **4,446,239** | **10,552,774** | **+6,106,535** | **3,997,975** | **10,552,774** | **+6,554,799** |

The store holds the bytes of the CART files the setup reads until pass 2
ends, as at one group: `A`'s stacked SC file (1,478,432 B) and `P`'s
(870,080 B) are read by the setup and their bytes are dead once decoded,
which `MatrixStore` cannot free file by file (§9 item 10). The lowering
copies the own role's `HashLayout` while the layout is live (430,856 B
for `A`, `lower_with`'s clone); taking it by value instead leaves the
layout's construction slack (+7 KB kept in `S`), and the first role's
lowering lives until pass 3 though a child role reads only its matrices
and vectors (228,736 B).

**As built** ([`setup-memory.md`](setup-memory.md) §10, *measured* in
the same bracket): the store shares the directory's bytes rather than
copying them, the lowering takes its layout over with its tables remade
at their lengths (no slack kept), and keygen writes no group's own SC
file past one group. Setup peaks `S` 3,211,354, `S₂` padded 3,676,897,
clear 3,634,418, `A` 8,177,949, `P` 7,820,526 B; kept within 72 B of the
table above less the small CART files a setup holds by `Arc`, which are
now the directory's (`S₂` 3,676,830 B).

Family keygen cold, through its cache: 10.2 s (`check-release`, the
search included).

**The go/no-go of §7.3, as written:**

| criterion | measured | |
| --- | --- | --- |
| `P` without an application ≤ 83,900 B at a swept point | 80,920 B at ρ = 1/64 (76,312 B at ρ_A = 1/16, ρ_P = 1/256) | met |
| `A`'s prover CPU ≤ 1.25 × `S₂`'s | 0.229–0.232 s against 0.205–0.206 s: at most 1.13 × | met |
| `A`'s proof peak within 10% of 16,596,159 B | 16,659,991 B: 1.004 × | met |
| `P`'s prover no slower than `S₂`'s | 0.140–0.141 s against 0.205–0.206 s | met |

**Go** as written.

### 7.6 The Python decider (F7)

*Measured* 2026-11-29. `emit_fixtures` writes `{A, P}` to
`python/fixtures/family/` (gitignored: no bytes in the repo): both roles'
artifacts (`A` 227,429 B, `P` 188,864 B), the manifest, the CART files the
chain's proofs reach (9.9 MB in all), and the chain's first four proofs
(`A₀` and `A₂` 94,835 B a file, `P₁` and `P₃` 81,379 B), built once in
`morps_snark::testing::family` (`ap_key`, `ap_chain`), which
`the_family_a_p_chain_is_proved_and_decided` uses too. Each is decided
from the directory by Rust (`decide_dir`) and by Python, ending on the
same sponge (`run_fixtures`; about 10 s of CPU a proof in Python, 5 ms in
Rust), and pinned there and in `test_decider` (the four files' and both
artifacts' SHA3-256). `emit_decider_proofs` writes each as a shape
(`AP-A0` … `AP-P3`) with its sampled wire sweep.

| | proofs | accepted | refused | disagree |
| --- | --- | --- | --- | --- |
| `AP-A0` | 112 | 5 | 107 | 0 |
| `AP-P1` | 111 | 5 | 106 | 0 |
| `AP-A2` | 111 | 5 | 106 | 0 |
| `AP-P3` | 111 | 4 | 107 | 0 |

Each line holds the honest proof; the other accepted proofs move only the
deferred outputs, which are not authenticated
([`proof-format.md`](proof-format.md) §3.8), at both deciders. Verdicts
and refusal kinds are compared (`morpsa.agree`). The family's refusals,
each by both deciders under its name: [`family-key.md`](family-key.md)
§11's tests 1, 2 and 4–6 on each shape (`test_family_dir`; Rust's
`decided_from_its_family_dir` over the same files at `A₂` and `P₃`); under
`admission/`, `A`'s level-part cases (L10, L16, the query-set rules), its
manifest cases (F1, F2, `MissingRole`, `NotInFamily`), and `P`'s group cases (a
role past the family F5, the other mode F6, the roles reversed F6).

**The interpreter needed nothing new** for a two-group level of two
modes: its tape's leaves, the stacked objects and the deferred calls are
the ones the one-group shapes already exercise. One test helper changed:
`proof_cases`' exchanged-messages case passes over a pair whose exchange
leaves the bytes (two zero messages, in `A₀`), where it asserted.

---

## 8. Build plan

Each step compiles and passes the fast tier alone. Lines are Rust,
*estimates*, net of deletions; tests separate.

| step | what | src | tests | pins | format |
| --- | --- | --- | --- | --- | --- |
| **F1** the overshoot (**built**) | `build` reports candidates that stepped off; `held` prefers a capacity none steps off at, else the first that holds with it (§3.7) | +70 | +40 | none moved: `the_deployed_records_are_found`, `s_proofs_are_pinned`, the clear twins; none new | no |
| **F2** a candidate over groups (**built**) | `step` over a group list with roles (§3.3), role-tagged faces and relabel (§3.4), `BelowGroup::role`, `emit` roles from the spec | +180 (built +116) | +20 (built +13) | none moved: `S`, `S₂`, clear twins record byte for byte | no |
| **F3** capacities per group (**built**) | `Declared::capacities`; earlier groups' canonical (§4); `Lowered::aux_run` from the last; both setups check every group's | +60 (built +52) | +60 (built +30: a level part with an edited earlier capacity refused by the setups' check) | no pinned literal: the two-group test levels' recorded group-0 capacity moved to the gap, so their artifact hashes and keys moved, all computed in the tests; their census lines did not | no |
| **F4** family setups (**built**) | §6: three passes, `GroupSide`, `of_family` for both setups at any group list, per-group dummies, parse and reload, the stacked SC reader, the hybrid split; `over_role`, `case_at_fixed_point`'s one-group form and two refusals deleted (§6.8) | +330 (built +317) | +200 (built +171: `{S, S°, L}`: both setups load `L` from its family directory; prove over real, dummy and file children in each group; decided; tamper sweep; refusals of a wrong role's file in a slot and of an edited capacity) | none moved; new: `L`'s census line and accumulator | no |
| **F5** family finder and keygen (**built**) | `RoleSpec`, `Role`, `FamilySpec`; `find`, `build`, `held`, `keygen` over a family (§3.5–§3.7), one-role wrappers; `FamilyKey`; `cache::{kept, found, keygen}` over a family (§5); §3.4's three relabel corrections and §3.10's join rule | +260 (built +513 net, +283 of code and +199 of doc comments: §3.4 and §3.10 were not in the estimate) | +150 (built +116: `{A, P}` keygen; analytic is proven for both roles; `Declared` of both pinned) | none moved; new: `A`'s and `P`'s `Declared`; `S`'s cache directory renamed (not a pin) | no |
| **F6** the family chain and the measurement (**built**) | §2.5's chain to depth 4; family-directory decide; tamper sweeps over `A` and `P`; census lines; the rate sweep; prover meter over the family | +20 (built 0) | +250 (built +165 in `fixed_point.rs`, +64 in `prover_memory.rs`) | none moved; new: `A`'s and `P`'s census lines and owed handling, prover budgets (§7.5) | no |
| **F7** the Python decider (**built**) | `emit_fixtures` writes `{A, P}`; Python decides `A` and `P` (its first two-group fixture) | +40 (emitter), Python +80 (built: emitters +56, `testing::family` +59, `fixed_point.rs` −8; Python +55) | KATs (built: §7.6's sweeps and refusals) | none moved; new Python KATs: the four chain files and both artifacts | no |

About +960 src and +720 tests in Rust, the docs aside. The docs change
with the code: [`recursion.md`](recursion.md) §8–§9, [`setup-phase.md`](setup-phase.md)
§3, [`family-key.md`](family-key.md) §9 and §16, [`lowering.md`](lowering.md)
§5.3, [`code-map.md`](code-map.md).

**Format changes: none expected.** `MORPSA20`/`MORPSC20` keep their level
part (§4 fixes a value, not a layout), `MORPSF01` is unchanged,
`MORPSK18` stays one a role holding the role's own objects (§5.1). The
risk: if a group side cannot be rebuilt from its role's own key (F4
finds a child-side object that differs from the role's own), the prover
key would need a per-group entry, a new prover-key magic; F4 says so before it adds
one.

---

## 9. Open decisions for the owner

1. **The overshoot** (§3.7). Decided: option 2, built in F1.
2. **An earlier group's capacity** (§4). Recommended: canonical, the gap,
   checked by the setups, no format change. Alternatives: the child role's
   own `Aux` (tight, but a filler larger than it would need its own
   check), or removing the field (a format change).
3. **The walk's order** (§3.5). Recommended: reverse role order over the
   newest candidates (Gauss–Seidel, the map Ψ). Alternative:
   every role over last round's (Jacobi), about twice the rounds.
4. **Labels.** Recommended for stage 3: one label for the family, as
   every test level has. One label a role separates the roles'
   transcripts further, but F7 and F8 already separate them
   ([`family-key.md`](family-key.md) §5).
5. **A proof as its own child where its role has no group of its role**
   (`P`). Recommended: such a proof reaches its parent as its file,
   reloaded by the parent's setup (`prove_step_files`, the production
   path); `ChainProof::child` stays where a group of the own role exists.
   Alternative: `P`'s setup holds `A`'s group-1 consumer.
6. **The `B` tests** (§2.5). Recommended: keep `{S, B, L}` and
   `{clear S, B, L}` until `{A, P}` is pinned, then delete them and keep
   the deployed proof `D` over `B` as the stand-in group's coverage.
7. **The go/no-go criterion** (§7.3), recommended as written.
8. **The zero cells of a stacked group's alignment** (§4). Recommended:
   accept for stage 3 and measure; a change to the stacked `V`'s
   placement is a design of its own.
9. **The sweep grid** (§7.2), recommended as written.
10. **The setup's transients past one group** (§7.5). The store
    holds every CART file's bytes until pass 2 ends, the SC files' among
    them once decoded (2.35 MB of `A`'s and `P`'s 10.55 MB peak); freeing a
    file once read needs `MatrixStore` to drop one, which it cannot. The
    lowering clones the own `HashLayout` (430,856 B at `A`'s peak); moving
    it keeps its construction's slack (+7 KB in `S`'s kept) unless the
    layout shrinks its parts. Neither is built.

---

## 10. Not checked

- That the family walk converges with an application, or at rates off
  §7.2's grid (all six points close, three through a cycle, §7.5); that
  `held_family` always finds a held point (it refuses with a typed error
  when it does not: `Unheld`, `Cycle`); that a search cycle none of whose
  rounds is held ends in `Cycle` (no such point is known); the re-declaring
  branch of `held_family` was met only on the discarded join-`V`
  experiment (§3.7).
- That option 2's walk is byte-identical wherever today's build holds:
  *reasoned* (no candidate steps off, so the walk is today's), and
  *measured* only at the pinned shapes.
- Which object the one owed claim past the cube objects is (§7.5), and
  which role's the two one-group SC files of the directory are (§5.3).
- That the cube claims of §3.10 are the only claims a host cannot ride:
  measured only at `{A, P}`'s chain.
- Where the prover's CPU goes in `A` and `P` (only the peak's phase was
  measured, §7.5); a `--release` timing; the `check-asserts` prover
  budgets of `A` and `P` (not recorded).
- That a dummy clear child in a padded parent adds no hidden-value
  product or unpadded send: *on paper* (§2.3); the layout's facts are
  *measured* on `L`, and are a function of its tape and layout alone.
- The Python decider at `A₄` (a dummy in either group) and over `{A, P}`'s
  lie sweep: only the four chain proofs and their wire sweeps are fixtures.
- `finder::relabel`'s moves are the identity at `{A, P}`'s fixed point
  (*measured*); that they are at every family's is not checked.
- A setup of a role whose groups name two roles of two modes is tested
  only at `L`; over a stand-in group it stays refused.
- The trusting setup's time at two groups is measured at `{A, P}` only
  (§7.5); `cart::split_in` walks the stacked `V` once a group.
- Every *modelled* figure of §4, §5.3 and §7.2; the key-directory sizes of
  §5.3 are from a cache not re-validated since.
- No capacity rule breaks 2-cycles in `morps-snark/src/recursion/finder.rs`:
  the code refuses a 2-cycle (`KeygenError::Cycle`) and gets its capacity
  from `widest`.
- [`family-key.md`](family-key.md) §16 calls the role whose children are
  another role's a "third role"; at `{A, P}` it is the second (`P`'s child
  `A` has `P` children). The guard is §6.1's.
