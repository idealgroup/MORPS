# A family's setups and their memory

**Status:** **built for M0 and S1–S8** (S6 skipped, §10). It designs one setup a family a process holds, from
which each role's prover and the family's verifier are views; the fixes
to the setup's peak; what the key directory ships; the trusting and
validating loads for a client; wasm as one more compile target of the
Rust library; and a build plan. §10 holds each step's *measured* figures
(`prover_memory`'s family-context bracket); §1–§9 are the account before
the build, as proposed: statements marked *read* are from the code before
the build, *measured* figures are from
the runs of §1 unless a doc is cited, and *modelled* ones are arithmetic
over measured objects.

---

## 0. In brief

- **A client of the family needs three things in one long-lived
  process**: a prover of `A`, a prover of `P` and the family's verifier
  (the check of an incoming `P` proof). Today they
  are three independent loads over one `KeyDir`, and each prover's setup
  builds **every** role's objects, so the two provers hold the same
  12.4 MB twice and the verifier holds a third copy of the decoded
  artifacts and a copy of every CART file's bytes.
- **The account today** (the synthetic family,
  `check-release`, one thread, §2): kept 35.5 MB (`A` 13.58, `P` 13.27,
  verifier 8.61), 41.5 MB with the `KeyDir` the caller must hold while
  building them; a high-water of 42.7 MB while loading; 73.5 ms of setup
  CPU; 6,053,621 B of key directory to load. In wasm the high-water is
  permanent, and the first `A` step adds 26.7 MB on top of what is kept:
  about 62–68 MB of linear memory before any second proof.
- **The proposal** (§4–§6): one `morps::Setup` a family, built once from a
  `KeyDir` it takes by value; `Setup::prover::<K, M>(role)` and
  `Setup::verifier()` are views over it; every role's objects exist once
  in the process; the CART bytes are held once and shared by the store,
  the verifier and the setup (no copy); keygen stops writing the two SC
  files no level reads. **Target** (*modelled*): kept **19.6 MB**, setup
  high-water **about 21 MB**, setup CPU **about 45 ms**, key bytes
  **3,855,045 B**. Every byte of it is an object a proving or deciding
  step reads; the floor in today's object forms is about 19.4 MB (§3.3).
- **Against the baseline**: `A`'s setup is clear `S₂`'s with `A`'s
  application (8.08 MB kept, 10.14 MB peak, *measured* on an application
  of `A`'s class not in this repository) plus 5.5 MB of `P`'s objects and
  the second group; the family context adds to
  that `P`'s own side (0.86 MB) and the verifier (5.2–6.4 MB: CART bytes
  3.33 MB, admission 1.63 MB). Nothing else.
- **The key directory** (§6): of its 20 files, two SC files (2,198,576 B,
  36%) are read by no level and no decider; dropping them is a
  three-line keygen change, no format change, no key change. The
  verifier-only bundle is then 3.75 MB, 7.5 times the 500 KB goal at rest,
  because a verifier of `P` reads `A`'s 2.07 MB stacked SC file; with
  `xz` at transport it is about 448 KB (*measured* on the synthetic rows).
- **wasm** (§8): `cargo check --target wasm32-unknown-unknown -p morps`
  passes today. Recommended: delete `morps-wasm` (its JS shell, page,
  worker and benchmark), move its kernel self-check into `morps-field`'s
  and `morps-core`'s tests, and gate `cargo build --target
  wasm32-unknown-unknown -p morps` (with and without
  `+simd128`).
- **Build plan** (§11): nine steps; the public `morps` API changes
  additively (`Setup`, `KeyDir::from_files`); `Prover::with_verifier`
  becomes redundant. No format, magic, pin of proof bytes or family key
  moves; the setup-peak records of `S`, `S₂`, `A` and `P` move down.

---

## 1. Terms and conditions

- **A setup** is what a role's `ProverSetup` (`morps-snark/src/recursion/setup.rs`)
  or the decider (`morps_decider::Decider`, `morps-decider/src/run.rs`)
  holds between proofs. **Kept** is the live heap a setup leaves; its
  **peak** is the high-water above its start; both as
  `morps-snark/tests/proof_meter.rs` defines them.
- **The verifier** of the public interface is the decider
  (`morps::Verifier`, `morps/src/prove.rs`: `Decider::new` over
  `cache::store_of`, then `admit_family`), not the native
  `VerifierSetup`, which is MORPS's second implementation for its own
  tests ([`public-api.md`](public-api.md) §2.6). The "verifier setup"
  figures of [`family-setup.md`](family-setup.md) §7.5 (21.1 MB peak at
  `A`) are `VerifierSetup`'s and are not on a client's path.
- **The family context**: a `KeyDir`, a `Prover<2, Clear>` of `A`, a
  `Prover<1, Pads>` of `P` and a `Verifier`, built once and held.
- **Measurement.** *Measured* 2026-11-29 in this worktree with a scratch
  copy of `morps-snark/tests/prover_memory.rs` (reverted): the synthetic
  family of `morps-snark/tests/support/synthetic.rs` (the family
  [`public-api.md`](public-api.md) §3.5 builds in MORPS), keygen through
  its cache, `--profile check-release`, every stage on a fresh thread
  that is the one thread of its own rayon pool, the counting allocator
  (`dlmalloc`), three runs, byte figures identical in every run, CPU
  the range; `uptime` load averages 9.4–20.8 over the session. Each
  figure is bytes above the stage's start. The allocation tracer of the
  skill's recipe (`.claude/skills/sumcheck-protocol/cost-table.md` §3)
  attributed what is kept by backtrace; its totals equal the bracket's
  (`A` kept 13,576,451 B both ways, the recorded `RECORDED_SYNTHETIC_A`).
  Without applications the figures are [`family-setup.md`](family-setup.md)
  §7.5's.

---

## 2. The account today

### 2.1 The key directory

*Measured*, the synthetic family's directory (`cache::kept_family`), each
file's reader *read* from the code and checked by a scratch pass that
lists, for each CART file of the store, how many of its matrices a
role's tape names (`Tape::matrices`, `Tape::deferred`):

| file | bytes | read by |
| --- | --- | --- |
| `A`'s stacked SC file (`V` of both groups, `R` with `A`'s rows) | 2,073,152 | `A`'s setups (`cart::split_in`); the decider, for `A` proofs and `P`'s owed claims on `A`'s matrices |
| `P`'s SC file (`V` over `A` children, `R_P` with `P`'s application rows) | 909,760 | both setups (`ScMatrices::read`: `P`'s level, and the same `V` as `A`'s group 0); the decider |
| `A`'s group 0 one-group SC file | 1,427,760 | **nothing**: 1 of its 5 matrices is named, its `V`, which is `P`'s file's `V` and resolves there; its `R` is named by no tape |
| `A`'s group 1 one-group SC file | 770,816 | **nothing**: none of its 4 matrices is named |
| artifacts `A`, `P` | 235,876 + 196,696 | every setup and the decider |
| `level.system` `sys_A`, `sys_P` (by size against [`family-setup.md`](family-setup.md) §5.3) | 149,792 + 131,888 | every setup and the decider |
| prover keys `A`, `P` (`MORPSK18`) | 61,422 + 38,067 | the provers |
| framing and label vectors, unpack matrices | 18,544 + 11,312, 14,880 + 8,544 | every setup and the decider |
| `keccak.m`, two `pcs.encode`, `field.frobenius`, `pcs.untwisted_duals` | 3,264 | as named |
| the manifest `MORPSF01` | 76 | every party |
| **total, 20 files** | **6,051,849** (`MORPSD01`: 6,053,621) | |

The prover keys with applications are 99,489 B (the figure
[`public-api.md`](public-api.md) §2.4 left unmeasured). A verifier's
directory (`KeyDir::for_verifier`) is 18 files, 5,952,360 B. Without applications the directory is 19 files,
3,947,214 B, and only the group 1 file (747,504 B) is unread, since the
group 0 file and `P`'s are then one file ([`family-setup.md`](family-setup.md) §5.3).

Why the two files exist (*read*): `cache::store_files`
(`morps-snark/src/recursion/cache.rs`) emits each group's own SC file
(`sc_matrices_artifact(&b.sc.views, &b.sc.rest)`) and, past one group,
the stacked file beside them; a prover key lists every file keygen
emitted. The trusting store keeps a file if any of its matrices is named
(`ProverSetup::trusting`'s filter), so the group 0 file, which shares
`P`'s `V`, is copied into every prover setup's store and read for
nothing.

### 2.2 A prover of `A`

*Measured*, `ProverSetup::<2, Clear>::of_family` (what `morps::Prover::new`
calls): **peak 18,541,771 B, kept 13,576,451 B, 18.1–18.8 ms CPU**. What
it keeps, by the tracer (grouped by the reader that allocated it; the
grouping differs from [`family-setup.md`](family-setup.md) §7.5's table,
which is by object without applications):

| kept object | bytes | read by |
| --- | --- | --- |
| stacked SC objects (`cart::split_in`: `P`-children `V` block, stacked `R` with `A`'s rows, bit forms) | 6,058,636 | group 1's run, the short sumcheck, the fold of `R` ([`family-setup.md`](family-setup.md) §7.5) |
| one-group SC objects (`cart::views_in`: `V` over `A` children, `R_P` with `P`'s application rows) | 2,998,920 | group 0's run; `P` children's cubes of `V_P`, `R_P` |
| lazy indexes over `Views` (`Views::nonempty_rows`, `RawIndex`, `OnceLock`s filled during setup) | 1,169,976 | the SC rounds |
| `A`'s and `P`'s artifacts decoded (`Artifact::decode_held`) | 685,803 + 564,292 | the own level; reloading a child (`honest::reloaded`) |
| `level.system`, both roles' (`system::system_of`) | 476,048 | the hosted `level.system` fold, the children's owed claims |
| the lowering's `HashLayout` copy and steps (`lower::lower_with`) | 450,136 | the level |
| unpack closed forms, affine tables, dense layout | 263,848 | contractions, cubes of `unpack` |
| the own artifact's bytes (`ProverSetup::keyed`'s copy) | 244,875 | `records`, the proof file's header |
| the prover keys' held objects (deferred vectors) | 190,426 | contraction claims |
| hash layout pieces (`cache::layout_of`) | 153,464 | the level |
| contraction tables (`owed::Tables`) | 125,694 | owed contractions |
| plans (`honest::plan_in`) | 111,564 | reloads, the SC consumers |
| SC consumer shapes, PCS code, the store's residue (unpack files by `Arc`) | 82,769 | as named |
| **total** | **13,576,451** | |

At its peak (*measured*, a tracer snapshot at the second
`h.setup.lower` mark, 18,091,571 B live, 0.45 MB below the run's peak,
which the lowering's clone adds next): every object above as far as
built, plus **the store's CART bytes, 4,752,256 B** (`cache::held_store`
copies each file with `AlignedBytes::from_slice`: `A`'s stacked file,
`P`'s file, the unread group 0 file, both `level.system`s and the small
files) and both
roles' hash layouts (0.5 MB above what is kept). The phase marks put the
growth there: +4.76 MB in `h.setup.pcs` (the store), +7.08 MB and 10.6 ms
in `A`'s `h.setup.vr` (the stacked file read), −4.56 MB at
`h.setup.unpack` (the store and layouts dropped). The transcript images
(+2.84 MB in `h.setup.child`) are freed before the peak.

### 2.3 A prover of `P`

*Measured*, `ProverSetup::<1, Pads>::of_family`, alone and with `A`'s
held: **peak 18,541,771 B, kept 13,266,386 B, 17.6–18.9 ms**, the same
figures either way: a second setup in the process shares nothing with
the first. Of its kept bytes 12,410,487 B are the same objects, of the
same content, as `A`'s setup holds (the first five rows above, the
prover keys' objects, the tables, the plans, the PCS code and the
residue);
855,899 B are `P`'s own side (its lowering 244,624, its artifact's bytes
204,479, unpack and dense 258,680, hash layout 119,864, SC shapes 28,228).
`A`'s own side, by the same subtraction, is 1,165,964 B.

### 2.4 The verifier

*Measured*, `Decider::new(cache::store_of(dir))` and `admit_family`, as
`morps::Verifier::new` builds it: **peak 9,805,554 B, kept 8,614,798 B,
37.8–39.2 ms**, of which `store_of` alone is 7,519,710 B peak, 5,527,915 B
kept and 32.9–33.8 ms (each file's digest, parse, validation and every
matrix's content hash, `MatrixStore::add`). Kept: the CART bytes
5,527,915 B (all 15 CART files, the two unread ones 2,198,576 B of it),
admission 1,632,404 B (the leaves admission builds), both artifacts
decoded again 1,250,095 B, unpack tables 204,192 B.

A verdict (*measured*): a `P` proof (an incoming proof's check) 4.3–4.6 ms and
1,138,303 B peak; an `A` proof 4.8–5.2 ms and 1,231,375 B; 1,248 B kept
after the first, nothing after.

Without applications the decider is not measured; *modelled* at
6.4 MB kept (its CART bytes 3,432,432 B, [`family-setup.md`](family-setup.md)
§5.3, plus admission and decoded artifacts as above).

### 2.5 The `KeyDir` while a setup is built

*Read* (`morps/src/family.rs`, `morps/src/prove.rs`): `KeyDir` is a
`cache::Files`, a `BTreeMap<String, Vec<u8>>` of every file's bytes,
6,055,641 B live once decoded (*measured*). `Prover::new`, `checked` and
`Verifier::new` borrow it and return values with no lifetime: the setup
copies its own artifact's bytes and its store copies the CART files it
keeps, the decider copies every CART file into its store. So **the caller
may drop the `KeyDir` once its provers and verifier are built**, but must
hold it through all three loads, and the public docs do not say it may
drop it. `KeyDir::clone` and `for_verifier` copy every byte. Reading one
`MORPSD01` file and decoding it holds both, 12.1 MB, for a moment.

### 2.6 The three users of a key

| | `A` prover | `P` prover | verifier (decider) |
| --- | --- | --- | --- |
| kept, with applications (*measured*) | 13,576,451 | 13,266,386 | 8,614,798 |
| setup peak, with applications | 18,541,771 | 18,541,771 | 9,805,554 |
| setup CPU, with applications | 18.1–18.8 ms | 17.6–18.9 ms | 37.8–39.2 ms |
| proof peak / step peak, with applications ([`prover-cost.md`](prover-cost.md) §8 records) | 21,345,742 / 25,543,668 | 14,754,836 / 17,066,705 | verdict 1,138,303 (`P`) |
| kept / peak / CPU without applications ([`family-setup.md`](family-setup.md) §7.5) | 7,685,828 / 10,552,006 / 14.4 ms | 7,380,490 / 10,552,006 / 11.4 ms | about 6.4 MB *modelled* |
| key bytes it loads, with applications | 6,051,849 (all 20 files) | 6,051,849 | 5,952,360 (18 files) |
| of which no reader reads | 2,198,576 | 2,198,576 | 2,198,576 |

The family context holds all three: **35,457,635 B kept** (41,513,276 B with the
`KeyDir`), a load high-water of **42,704,032 B** (the `KeyDir`, both
provers and the decider's peak), **73.5 ms** of setup CPU (the least of
three runs of each). The validating loads are in §7.

---

## 3. What a client needs, and the target

### 3.1 The context

One process, started once a session: prove `A` steps, prove `P` steps
and decide incoming `P` proofs at a state. It
does not need the native verifier, keygen or any validation at a start
(§7). It may run its provers on a pool or on one thread, and its
verifier beside them.

### 3.2 The target

The cost of the context is clear `S₂`'s setup with `A`'s application plus
itemized extras (*modelled* from §2's measured objects, after steps S1–S6
of §11):

| part | bytes kept | why it is there |
| --- | --- | --- |
| clear `S₂` with `A`'s application, one group (*measured* on an application of `A`'s class not in this repository) | 8,080,806 | the baseline |
| `A` beyond it: `P`'s objects and the second group | 5,495,645 | `A`'s level verifies a `P` child and folds its claims ([`family-setup.md`](family-setup.md) §7.5 splits the same +4.04 MB without applications) |
| `P`'s own side | 855,899 | `P`'s case, lowering, level shape, artifact bytes |
| the verifier's CART bytes, shared with the setup | 3,329,339 | the decider evaluates every leaf from the files |
| the verifier's admission and unpack tables | 1,836,596 | admission's leaves |
| **family context** | **19,598,285** | |

| figure | today (*measured*) | target (*modelled*) |
| --- | --- | --- |
| kept | 35,457,635 B (+6,055,641 `KeyDir`) | 19.6 MB |
| setup high-water | 42,704,032 B | about 21 MB (kept, plus the layouts' 0.5 MB, or the decider's 1.2 MB admission transient if it is built last) |
| setup CPU | 73.5 ms | about 45 ms: the shared pass 18.4 ms, `P`'s own side about 2 ms (its phase marks), the decider about 25 ms over 3.33 MB of files |
| key bytes | 6,053,621 B | 3,855,045 B |

Without applications the same steps give about 12.6 MB kept (*modelled*:
the provers 8.28 MB, [`family-setup.md`](family-setup.md) §7.5's `A`
kept plus `P`'s 0.60 MB own side; the verifier's 2,684,928 B of CART
files and about 1.6 MB of admission) against about 21.5 MB today.

The cold-start target, under 10 ms of non-prover work at `S₂`, is met at `S₂` (3.5 ms) and is not met by this context: the
shared pass's stacked SC read alone is 10.6 ms (§2.2), and the decider
hashes its files at every start (§7).

### 3.3 The floor

Without a protocol change, every row of §3.2 is read by a proving or
deciding step in the form the provers fold it (§2.2's "read by"). The
irreducible set, held once: each role's `V`, `R` and their indexes
(10.2 MB), both `level.system`s (0.48 MB), both artifacts decoded
(1.25 MB), the plans, vectors and tables (0.43 MB), each role's own side
(2.0 MB), and the decider's files and admission (4.96 MB): **about
19.4 MB**. The target is at it.

Below it, by representation, not protocol: the provers hold `V` and `R`
as `WeightedRows` (`morps-sumcheck/src/matrix/sparse.rs`: a `u32` row
start for every row of the box, a `u32` column and a `u32` coefficient
slot an entry), 9.06 MB from 2,982,912 B of the two SC files that are
read. Folding them from the CART bytes the decider already holds would
save about 7 MB (*on paper*; a kernel change under
[`prover-cost.md`](prover-cost.md) §2 and the open item C5 of
[`setup-phase.md`](setup-phase.md) §5, not proposed here). Below that, a
protocol change: `A`'s application rows in `R` are what a verifier of
`P` must read.

---

## 4. One setup a family

### 4.1 What two setups duplicate

| object | `A`'s setup | `P`'s setup | in a shared setup |
| --- | --- | --- | --- |
| both roles' SC objects, indexes, `level.system`s, decoded artifacts, vectors, tables, plans | 12,410,487 | 12,410,487 | once |
| `A`'s own side | 1,165,964 | | once |
| `P`'s own side | | 855,899 | once |
| the decoded artifacts, a third time, in the decider | | | 1,250,095 shared (S6) |
| CART bytes, in the stores and the `KeyDir` | 4,752,256 at the peak, then 23,520 | the same | the `KeyDir`'s, once (S2) |

Sharing removes **12,410,487 B** of kept memory and one 18 ms pass; the
verifier's sharing removes 1,250,095 B more and its copy of the files.
*Read*: within one setup the objects are already `Arc`s (`cache::Objects`,
`GroupSide`, `ChildShape`); what is missing is a value that outlives one
role's `ProverSetup`.

### 4.2 The public API

In `morps/src/lib.rs`:

```rust
/// **A family's setup**, built once a process from its key directory:
/// every role's objects (decoded artifacts, plans, `level.system`s, SC
/// matrices, vectors), shared by every prover and the verifier made from
/// it. Mode-free data: a role's mode and arity are its prover's types.
#[derive(Clone)]
pub struct Setup(/* Arc<morps_snark::recursion::setup::FamilySetup> */);

impl Setup {
    /// The trusting setup of every role over `keys` under `label`, the
    /// directory taken as valid. Takes the directory: the CART files
    /// the verifier reads are kept, every other byte dropped once decoded.
    ///
    /// # Errors
    ///
    /// Error::Key, as Prover::new.
    pub fn new(keys: KeyDir, label: &[u8]) -> Result<Self, Error>;

    /// The validating setup: every file hashed, every role's objects
    /// checked and its level shown to record its artifact (§7).
    pub fn checked(keys: KeyDir, label: &[u8]) -> Result<Self, Error>;

    /// The family key.
    pub fn key(&self) -> [u8; 32];

    /// **A prover of `role`**: a view of this setup and the role's own side
    /// (its case and level shape), built on the first call for the role and
    /// shared by later ones.
    ///
    /// # Errors
    ///
    /// Error::Key for a role whose recorded mode is not M's or whose arity
    /// is not K.
    pub fn prover<const K: usize, M: Mode>(&self, role: RoleId) -> Result<Prover<K, M>, Error>;

    /// **The family's verifier** over this setup's CART files, the family
    /// admitted at the deployed target; its store is the setup's.
    pub fn verifier(&self) -> Result<Verifier, Error>;
}

impl KeyDir {
    /// The directory of files handed in one at a time, each copied once
    /// into aligned storage (§5.3); no MORPSD01 container.
    pub fn from_files(files: impl IntoIterator<Item = (String, Vec<u8>)>) -> Result<Self, Error>;
}
```

`Prover::new(&keys, role, label, &params)` stays as
`Setup::new(keys.clone(), label)?.prover(role, &params)` (one
implementation; the clone is cheap after S2), `Verifier::new` stays the
verifier-only path (§4.7), and `Prover::checked` is
`Setup::checked(..)?.prover(role, &params)`.
`Prover::with_verifier`, `Setup::checked` then both views, is removed
(open decision 2).

### 4.3 Inside

*Read* (`setup.rs`, `cache.rs`): a setup is three passes
([`family-setup.md`](family-setup.md) §6.2): decode every reached role
(`setup::decode_roles`), every role's objects (`cache::objects`), then
the own role's case and level shape and each group's child shape
(`setup::assembled`, `ProverSetup::keyed`). For `{A, P}` passes 1 and 2
are the same whichever role is the own one; only pass 3 differs. So:

- `FamilySetup` (in `morps_snark::recursion::setup`) holds pass 1 and 2's
  results for every role of the family (`Vec<cache::Objects>`, each with
  its `Decoded`), the label, the family key and the store, and one
  `OnceLock` a role for that role's pass-3 side.
- `ProverSetup<K, M>` becomes `{ family: Arc<FamilySetup>, own: Arc<RoleSide<M>> }`,
  `RoleSide` being today's `kept` and `groups`. Its proving methods are
  unchanged: they read the same objects through one more `Arc`.
- `ProverSetup::of_family` is `FamilySetup::of_family(..)?.role::<K, M>(r)`,
  so `S` and `S₂` (a family of one) go through the same code; their
  setups hold the same objects, plus one `Arc` (*reasoned*: within the
  sub-kilobyte noise; S4's test holds them to their records).
- A setup today keeps its own role's lowering and drops the other's
  (§2.2, §2.3: `A`'s 450,136 B, `P`'s 244,624 B); `FamilySetup` keeps each
  role's, which that role's side holds, so it is counted once, in the own
  sides above.

### 4.4 Modes stay types

The shared setup is mode-free: each role's content is decoded once at
the mode its groups record, through `setup::role_child`'s one match
([`family-setup.md`](family-setup.md) §6.7), into a `cache::Decoded`
carrying its `ModeTag`. `Setup::prover::<K, M>` builds `RoleSide<M>`
from it and refuses a role whose tag is not `M`'s or whose arity is not
`K`, as decoding at `M` refuses another magic today; that is an equality
against a type's constant, not a branch on a mode value, so no new site
of §6.7's table. `Prover<K, M>` and the per-mode code it calls are
unchanged ([`AGENTS.md`](../AGENTS.md) §2).

### 4.5 Ownership and threads

- `Setup` is `Arc`-backed; `Prover` and `Verifier` hold `Arc`s into it and
  outlive any `Setup` handle. Dropping every view frees the setup.
- *Read*: `ProverSetup` and `VerifierSetup` are asserted `Send + Sync`
  (`setup.rs`'s `send_sync`); `Decider` is `Send + Sync` (*checked* by a
  scratch compile-time bound). `FamilySetup` holds `Arc`s, `OnceLock`s and
  plain data, so it is too. Two proofs on two threads read the same
  objects; the `OnceLock` indexes are filled once whoever first reads.
- Two proofs at once cost two proof peaks; nothing in the setup is
  per-proof.
- wasm without threads: nothing changes; `Arc` and `OnceLock` work on one
  thread.

### 4.6 What stays lazy

Each role's objects are read by the other role's proofs (each role's
child shape holds the other's files, [`family-setup.md`](family-setup.md)
§6.1), so a process that proves only `A` still needs every pass-2
object. What can wait:

| lazy | built on | latency moved (*modelled* from §2's phase marks) |
| --- | --- | --- |
| a role's own side (pass 3, `LevelShape::of`) | its first `prover` call | about 2 ms a role |
| the verifier (store hashing, admission) | `verifier()` | about 25 ms after S1 |
| the views' indexes (`Views::nonempty_rows`, `RawIndex`) | today filled during setup | not moved: a first proof would pay 1.17 MB and its CPU |

### 4.7 The verifier-only path

`Verifier::new(&keys, label, &params)` stays for a process that only decides (a
receiver without an account, a server): it reads the manifest, the
artifacts and the CART files, no prover key, and builds no pass-2
object. After S1 it loads 3,753,784 B and keeps about 6.4 MB
(*modelled*: §2.4 less the unread files); with S2 its store is the
`KeyDir`'s bytes, not a copy.

---

## 5. The setup peak

### 5.1 The transients

| transient | bytes at the peak (*measured*) | fix | saving | touches |
| --- | --- | --- | --- | --- |
| the unread group 0 SC file in the trusting store | 1,427,760 | keygen does not write it (S1, §6.2) | 1.43 MB of every prover setup's peak | `cache::store_files` |
| every other CART file's bytes copied into the store, held until pass 2 ends | 3,324,496 | the store shares the `KeyDir`'s aligned bytes (S2): a named small addition, `MatrixStore::add_shared` over the `Arc<AlignedBytes>` `CartFile` already holds (`morps-cart/src/format/read.rs`) | the copy, 3.32 MB (`S₂` 0.92, `S` 0.86 MB, [`family-setup.md`](family-setup.md) §7.5) | `morps-cart/src/store.rs`, `cache::{Files, held_store, store_of}` |
| the lowering's `HashLayout` clone | 430,856 (`A`) | `lower_with` takes the layout by value (S3) | 0.43 MB | `lower::lower_with`, `cache::Built::lower` |
| both roles' hash layouts live together | about 500,000 | pass 2 drops a role's layout after its lowering (already) and builds the one-group role first (already); nothing further without reordering | none proposed | |
| the transcript images (`h.setup.child`) | 2,837,824, freed before the peak | none needed: they are not at the peak | | |
| a group's own `R` past one group, cut from the stacked `R` | 1,803,616, only in the validating setup (`GroupRest`, §7) | none: install-time | | |

A group 1 holding its own `V` beside the stacked block when it is not at
the widest rows does not occur in the synthetic family, whose group
1 is at the widest rows (*read*: `cart::split_in` holds the block as the
group's `V` there); it is not measured here.

### 5.2 After the fixes

*Modelled*: a prover setup's peak is its kept bytes plus about 0.5 MB of
layouts, once the store holds no copy; the family context's high-water is about
21 MB (§3.2). In a prover-only process that drops the `KeyDir`, the SC
files' bytes could also be dropped one by one once decoded
(`MatrixStore::remove`, a second small addition), so the stacked file's
2.07 MB would be the only file live at the peak; in the family context the
verifier keeps them, so it saves nothing there and is not in the plan.

### 5.3 Streaming load

No IO in the library: the embedder reads its files. Two copies are
avoidable:

- **The container.** `KeyDir::decode` copies each file out of the
  `MORPSD01` buffer (`Files::decode`, `body.to_vec()`), so the buffer and
  the directory are both live (12.1 MB at the start). `KeyDir::from_files`
  takes `(name, bytes)` pairs one at a time, each copied once into aligned
  storage and dropped by the caller; the embedder may store the files
  separately or keep one `MORPSD01` file and drop the buffer after
  `decode`. The container format is unchanged.
- **The store.** S2: the store, the setup and the verifier hold the same
  `Arc<AlignedBytes>`; `Setup::new` takes the `KeyDir` by value, drops the
  artifacts' and prover keys' bytes once decoded and keeps the CART files
  the verifier reads.

Decoding while files arrive (an SC file decoded before the artifacts are
in) would need the passes reordered around arrival; it buys nothing once
the bytes are not copied, and is not proposed.

---

## 6. The key directory

### 6.1 What each party needs

| file | prover of either role | verifier |
| --- | --- | --- |
| manifest, both artifacts | yes | yes |
| both prover keys | yes | no |
| `A`'s stacked SC file, `P`'s SC file, both `level.system`s, vectors, unpack matrices, constants | yes | yes |
| the two one-group SC files of `A`'s groups | no | no |

Each role reaches both ([`family-setup.md`](family-setup.md) §5.3), so a
prover of either needs everything a verifier needs plus 99,489 B of keys.

### 6.2 The redundant files

Keygen writes, past one group, each group's own SC file beside the
stacked one (`cache::store_files`), and the prover keys list them. Stop
writing them: in `store_files`, emit `b.sc`'s file only when the level
has no stacked file. Effects (*read* and *modelled*):

- no artifact, no matrix a tape names and so no family key moves (the
  files are named by no tape, §2.1); `MORPSK18` is unchanged, each key's
  CART list two entries shorter;
- the directory 20 → 18 files, 6,053,621 → 3,855,045 B (−36%); without
  applications 19 → 18 files, −747,504 B;
- every prover setup's peak −1.43 MB with applications; the decider
  −2.2 MB kept and about −13 ms of hashing;
- the debug row check and the key's check read a group's `R` through
  `GroupRest`, not a file (*read*), so neither needs them; S1's
  test is the check that nothing else does.

### 6.3 Decode-only

*Read*: the trusting setup derives nothing ([`setup-phase.md`](setup-phase.md)
§3.6) but converts: `WeightedRows::from_csr` and `from_walk` build the
in-memory rows from the CART CSR, 10.6 ms for `A`'s stacked file (its
`h.setup.vr`), and the `Views` indexes are filled at setup (1.17 MB).
Storing `R` in the prover's form would be a new prover-key payload or a
new CART layout; both are formats, and §3.3's in-place kernel would remove
the conversion instead. Not proposed; it is the floor of §3.2's 45 ms.

### 6.4 Size against the 500 KB goal

| bundle | raw (*measured*, after S1 *modelled*) | `xz -9` (*measured*, per file, summed) |
| --- | --- | --- |
| family context (everything) | 6,051,849 → 3,853,273 | 471,616 B for the whole of today's directory as one `tar` |
| verifier only | 5,952,360 → 3,753,784 | about 448 KB |

The goal (`mem_phases score`'s bound) is not reachable at rest: a verifier of
`P` reads `A`'s stacked SC file (2,073,152 B), which holds `A`'s
application rows. Transport compression is the embedder's and needs no
format: the files compress 8 to 13 times under `xz` (synthetic rows;
`gzip -9` gives 2,125,367 B). Decompression time and memory
are not measured.

Structural options without a format change: none beyond S1. The
remaining ones each move a format: the CART items F1 of
[`setup-phase.md`](setup-phase.md) §5 (a deduplicated constant pool,
moving every digest and the key), or a word-level descriptor for the
application's rows (a CART and decider change). Not proposed.

---

## 7. Trusting and validating

*Measured* (synthetic, as §1):

| load | peak | kept | CPU |
| --- | --- | --- | --- |
| `A` trusting (`Prover::new`) | 18,541,771 | 13,576,451 | 18.1–18.8 ms |
| `A` validating and `records` (`Prover::checked`) | 64,021,991 | 19,366,919 | 200–206 ms |
| `P` trusting | 18,541,771 | 13,266,386 | 17.6–18.9 ms |
| `P` validating and `records` | 34,574,864 | 13,769,332 | 118–123 ms |
| the verifier (`Verifier::new`, always hashed) | 9,805,554 | 8,614,798 | 37.8–39.2 ms |

A validating `A` keeps 4.14 MB more before `records` (each group's own
`R` cut from the stacked one by the checks, `GroupRest`, 1.80 MB; the
application's rows placed, 1.27 MB; the lazy indexes filled further,
0.79 MB) and 1.65 MB more after (the derived level's vector rows and
rows). Its 64 MB peak is not attributed here. `Family::check`
(`cache::entry_family`) validates both roles, about 0.32 s (*modelled*,
the sum).

**Recommended for a client:**

- **At install**, once a key directory arrives: `Family::check` (or
  `Setup::checked`), in a process or wasm instance that is then
  discarded, because its 64 MB peak would otherwise become the
  instance's permanent size (§8.3). Then store the directory.
- **At every start**: `Setup::new`, trusting. The library does no
  IO, so it returns nothing to remember: the embedder stores its own
  "checked" mark beside the files. If it wants the mark bound to the
  bytes, a one-line `KeyDir::digest` (SHA3-256 of `KeyDir::encode`) would
  give it a value to store; hashing 3.9 MB at each start costs about as
  much as the verifier's store does (open decision 4).
- **The verifier** hashes its files at every start (`cache::store_of`):
  its soundness rests on the matrices being the ones the artifacts name.
  After S1 that is about 20 ms. A trusting verifier is possible
  (`MatrixStore::add_held` exists) but would make the verifier's
  soundness depend on the embedder's storage; recommended against (open
  decision 5).

---

## 8. wasm as one more target

### 8.1 What the library assumes

*Read* and *checked* (`cargo check --target wasm32-unknown-unknown -p morps`,
dev profile, no `simd128`, 2026-11-29: **passes**, 10 s):

| assumption | where | in wasm32 |
| --- | --- | --- |
| threads | `rayon` in ten crates' manifests | compiles; without atomics `rayon-core` 1.13 runs its pool on the calling thread (*reasoned* from its documented fallback; not run) |
| 64-bit `usize` | sizes and offsets: `Files::decode` and the CART reader convert with `usize::try_from` (*read*) | `S₂`'s prover and verifier ran in wasm32 with the native digest (in browser runs); the family's paths (`A`, `P`, two groups, applications) never ran at 32 bits: not checked |
| a filesystem | `cache::read`, `cache::kept_in`, `cache::key_dir`, `morps_decider::Dir::read`, `AlignedBytes::read_file`: loaders, none reached from `morps` (*read*) | `std::fs` returns `Unsupported` |
| time | `SystemTime::now` in `cache.rs`'s keygen-cache write; `Instant` only in `morps_core::testing::meter` (*read*) | `SystemTime::now` panics on `wasm32-unknown-unknown`; not reached from `morps` |
| randomness | none: `ProverSeed` is the caller's; `getrandom` only in `morps-wasm` | nothing to configure |
| stacks | a worker's deepest stack 19 KiB at one thread, 33 KiB at eight (in a browser) | well inside a 1 MiB main stack; a threaded embedder sets its workers' size |
| memory | the embedder's allocator (`dlmalloc` is wasm's default) | grows, never returns (§8.3) |

### 8.2 `morps-wasm`

Recommended: **delete the crate.** Its parts (*read*, 458 lines):
`src/web.rs` (the wasm-bindgen shell), `www/` (page and worker),
`build.sh` and `serve.py` go with the JS; `src/bench.rs` and
`examples/key_bundle.rs` duplicate what `mem_phases score` and
`Family::keygen` do natively; `src/selfcheck.rs` is the one part worth
keeping.

- **The kernel self-check** moves into the crates whose kernels it checks:
  the field product against the software kernel into `morps-field`'s
  tests, `bytetab::reduce_word` and `reduce_row5` into `morps-core`'s.
  Natively they run in the ordinary suite, as the self-check already
  does as a unit test. The `simd128` paths run only when the tests run in
  wasm: `cargo test --target wasm32-wasip1 -p morps-field -p morps-core --lib`
  with `RUSTFLAGS="-C target-feature=+simd128"` under a WASI runner
  (`wasmtime`). Neither the target nor a runner is in this checkout, so
  until one is the vector kernels go unexecuted by the gate, as they are
  today outside a browser run.
- **The gate's step 7** (CONTRIBUTING.md) becomes
  `cargo build --target wasm32-unknown-unknown -p morps`,
  once plain and once with `+simd128`. For it to pass: no dependency that
  refuses the target (true today for `morps`: no `getrandom`, `libc` and
  `dlmalloc` only behind `morps-core`'s `testing` feature). A threaded build (`+atomics`,
  `-Z build-std` on nightly) is the embedder's toolchain choice and leaves
  MORPS's gate.
- **What goes stale**: [`public-api.md`](public-api.md) §2.10 and its step
  P7 (a JS class a role), the crate's README, the code map's rows.
- **What becomes unmeasured**: wasm timings and linear memory. They are
  an embedder's to measure in its own build; MORPS keeps the native
  scoreboard.

### 8.3 The peak becomes permanent

Linear memory grows to the high-water and is never returned. *Modelled*
from §2 and the `A` step's peak above its start (26,726,820 B,
*measured*, `prove_step_file` over `bob.receive`'s two files):

| sequence in one instance | today | proposed |
| --- | --- | --- |
| load the context | 42.7 MB | about 21 MB |
| then one `A` step | about 62.2 MB (35.5 kept + 26.7) | about 46.3 MB (19.6 + 26.7) |
| a validating load in the same instance | at least 64.0 MB more at its peak | discard the instance (§7) |

Allocator overhead and fragmentation are not counted. After the
proposal the instance's size is set by the proof, not the setup.

---

## 9. Proving-time memory

*Measured* (records of `prover_memory.rs` and an `A` step over files): `A`'s proof peak
21,345,742 B and step peak 25,543,668 B (26,726,820 B through
`prove_step_file`); `P`'s 14,754,836 and 17,066,705 B. By phase above the
step's start (the `A` step over files): `sc.shared.bind`, `sc.views` and
the shared rounds 26.7 MB (the application's rows in group 0's high
half, inherent); `region.select.*` 22.2 MB; `fold.start.*` 21.4 MB;
`lin.pair` 21.4 MB; the `χ` layers 15.7 MB; before the proof, the
children's parse and reload 3.0 MB and the statement's parts 5.4 MB.

Setup-shaped levers (listed, not designed here):

| lever | size | status |
| --- | --- | --- |
| the per-proof copies of `V` and `R` the SC rounds build (item C4, [`setup-phase.md`](setup-phase.md) §5) | not measured here; `sc.rest_rows` alone +3.2 MB | open |
| `P`'s owed fold of `A`'s `R` (`fold.start.1`, +6.0 MB transient) | 6.0 MB | depends on the challenges: not a setup object |

The proof is not redesigned here; nothing in §11 moves a proof peak.

---

## 10. Targets and acceptance

*Measured* by `prover_memory.rs`'s family-context bracket: the synthetic
family's key directory decoded from its `MORPSD01` bytes, then, held
together, two provers (`A` and `P`) and the family's verifier (the
decider over the directory's CART files, the family admitted); from S4
the family's setup and its provers of both roles, with the directory
less its prover keys, as `morps::Setup` holds them. `check-release`, each
run on a fresh thread that is the one thread of its own rayon pool, the
counting allocator, three runs of identical bytes, CPU the range of the
three (process CPU, the harness's other threads idle); `uptime` load
averages 6–48 over the session. Bytes are above the bracket's start
(the encoded directory is the base).

| after step | kept (family context) | setup high-water | setup CPU | key bytes | verifier alone, kept / peak | target (§3.2) |
| --- | --- | --- | --- | --- | --- | --- |
| M0 (today) | 35,490,787 B | 42,745,696 B | 72.1–76.3 ms | 6,062,101 B, 20 files | 8,623,278 / 9,814,066 B, 37.0–38.7 ms | |
| S1 | 33,285,225 B | 38,335,704 B | 57.6–58.2 ms | 3,858,191 B, 18 files | 6,417,716 / 7,608,504 B, 24.6–24.9 ms | 33.3 MB, 38.3 MB, 61 ms, 3,855,045 B |
| S2 | 33,238,185 B | 34,963,043 B | 59.1–59.6 ms | as S1 | 3,091,716 / 4,282,504 B (its CART bytes are the directory's) | 33.3 MB, 35.5 MB |
| S3 | as S2 | as S2 | 56.2 ms | as S1 | as S2 | as S2 |
| S4 | **20,936,991 B** | **22,226,851 B** | **41.9–42.7 ms** | as S1 | as S2 | 20.8 MB, 23 MB, 45 ms |
| S5 | as S4 | as S4 | as S4 | as S1 | as S2 | 20.8 MB, 22 MB |
| S6 | skipped | | | | | 19.6 MB, 21 MB |
| S7 | as S4 | as S4 | 42.4–43.1 ms | as S1 | as S2 | as S6 |

The key directory is 2,203,910 B smaller than at M0 (§6.2 modelled
2,198,576 B; the directory is 8,480 B above §2.1's, for the window this
build follows). Every CART file of it is read by a role's tape but
`field.frobenius`'s (400 B), which keygen writes for every level and no
tape of the family names (`every_cart_file_of_the_directory_is_read`).

**Per role** (the same bracket, each role's trusting setup alone over the
directory held; the records of `prover_memory.rs`):

| setup | M0 peak / kept | S7 peak / kept | M0 → S7 setup CPU |
| --- | --- | --- | --- |
| synthetic `A` | 18,562,587 / 13,588,787 B | 14,073,453 / 13,565,227 B | 23.4–23.9 → 16.7–17.5 ms |
| synthetic `P` | 18,562,587 / 13,278,722 B | 13,652,078 / 13,255,130 B | 17.3–17.5 → 17.5–17.8 ms |
| the verifier | 9,814,066 / 8,623,278 B | 4,282,504 / 3,091,716 B | 37.0–38.7 → 24.3–24.7 ms |
| `{A, P}` `A`, no application | 10,551,974 / 7,685,812 B | 8,177,949 / 7,662,284 B | 14.7–14.9 → 11.2–11.4 ms |
| `{A, P}` `P`, no application | 10,551,974 / 7,380,482 B | 7,820,526 / 7,356,922 B | 11.5–11.8 → 11.0–11.3 ms |
| `S` | 3,997,191 / 3,218,015 B | 3,211,354 / 3,211,287 B | 2.2–2.4 ms either |
| `S₂` padded | 4,484,439 / 3,685,894 B | 3,676,897 / 3,676,830 B | 3.2–3.5 ms either |
| `S₂` clear | 4,443,991 / 3,643,911 B | 3,634,418 / 3,634,351 B | 3.1–3.5 ms either |

A setup's kept falls by the small CART files it holds by `Arc` (its
unpack matrices), which since S2 are the directory's, not a copy: the
caller's directory holds them. The proof and step peaks did not rise
(`S₂`'s step 18,850,537 → 18,835,640 B, synthetic `A`'s 25,570,316 →
25,515,595 B: a case's lowering is now shared, not cloned); no proof
byte, artifact, family key or format moved (every pin, §11).

**Where the build falls short of §3.2.** Kept is 20.9 MB against the
19.6 MB target: S6 (1.25 MB) is not built, and the family context holds its
directory's artifacts (432 KB) beside each prover's copy of its own
artifact's bytes. The high-water is 22.2 MB against about 21 MB, for the
same reasons. Setup CPU, 42 ms, meets the 45 ms target.

**S6 is skipped.** The decider must validate what it admits: a trusting
setup decodes its roles as held (`Artifact::decode_held`, no level rule
checked), so sharing that decoding with the verifier would make the
verifier's verdict rest on bytes nothing validated. Sharing is sound only
for a validating setup, which is an install step, not a client's start
(§7). The verifier keeps its own admission (decoded artifacts and
leaves, about 3.1 MB with its tables, beside the shared files).

**S3** after S2 moves only `P`'s peaks (−47 KB, synthetic −153 KB): S2
moved the other setups' peak off the lowering. Taking the layout by
value kept its construction's slack (+2 to +4 KB kept), so the layout's
tables are remade at their lengths one at a time
(`HashLayout::shrink_to_fit`), which keeps every kept figure equal.

## 11. Build plan

| step | what changes | Rust lines src / tests | saving | records and pins that move | format | the one test | after | public `morps` API |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 | a family-context bracket: `A`, `P` and the decider of the synthetic family built in one thread, kept, high-water and CPU recorded | 0 / +40 (`prover_memory.rs`) | measures | a new record | no | `prover_memory` | first | no |
| S1 | keygen writes no per-group SC file past one group | −3 / +20 (a test that every CART file of a family directory is read) | −2,198,576 B key bytes; −1.43 MB each prover setup's peak; −2.2 MB and −13 ms verifier | `RECORDED_SYNTHETIC_*` setup peaks down; any pin of a prover key's bytes (two entries fewer, explained); directory counts printed by `fixed_point.rs` | no (MORPSK18 content only) | `synthetic_family` | M0 | no |
| S2 | the CART bytes shared, not copied: `cache::Files` holds `Arc<AlignedBytes>`; `MatrixStore::add_shared`, `add_held_shared`; `held_store`, `store_of` share | +25 −10 / +10 | −3.32 MB each prover setup's peak (`S₂` −0.92, `S` −0.86 MB); no second copy in the verifier | every setup-peak record down | no | `prover_memory` | M0; with S1 | no (`KeyDir` is opaque) |
| S3 | `lower_with` takes the `HashLayout` by value, its walks shrunk to fit | +4 −3 / 0 | −0.43 MB `A`'s peak | `A`, synthetic `A` setup peaks down; `S` kept must not rise (the construction slack, [`family-setup.md`](family-setup.md) §7.5) | no | `prover_memory` | M0; parallel to S1, S2 | no |
| S4 | `FamilySetup`: passes 1–2 once a family, `ProverSetup` a view (`setup.rs`, `cache.rs`); `morps::Setup::{new, checked, key, prover}` | +150 −80 / +60 | −12.4 MB kept, −18 ms, `P`'s setup peak gone | the family-context record down; `S`, `S₂`, `A`, `P` unchanged | no | `prover_memory` (family context) | S1–S3 | additive: `Setup` |
| S5 | `Setup::verifier`: the decider over the setup's store | +30 −10 / +20 | the verifier's copy of the files | the family-context record | no | `morps/tests/library.rs` | S4 | additive; `Prover::with_verifier` removed (breaking) |
| S6 | the decoded artifacts once: the decider's admitted content shared by pass 1 (`Admitted` holds an `Arc<Content>`) | +40 −20 / +10 | −1.25 MB | the family-context record | no | `morps/tests/library.rs` | S5 | no |
| S7 | `KeyDir::from_files` | +20 / +10 | the 6 MB container buffer at the start | none | no | `morps/tests/library.rs` | S2 | additive |
| S8 | `morps-wasm` deleted; its self-check into `morps-field` and `morps-core` tests; gate step 7 the wasm32 build of `morps`; docs of §8.2 | −458 (crate) / +90 (moved tests) | | none | no | the wasm32 build | any time | no |

Net Rust lines (*estimate*): about +290 src and +260 tests before S8,
−458 with it. S1, S3 and S8 can run in parallel; S2 after S1 (both touch
the store's file list); S4 needs S1–S3 to measure against; S5 to S7
follow S4. Nothing here changes `S`'s or `S₂`'s proof, artifact or key.

**As built**: one commit a step. M0 is the family-context bracket and
`proof_meter`'s setup CPU. S1 is `cache::store_files`. S2 is
`cache::Files(BTreeMap<String, Arc<AlignedBytes>>)`, with `CartFile`,
`MatrixStore::{add, add_held, from_files}` taking any
`Into<Arc<AlignedBytes>>` (no new `add_shared`) and `MatrixStore: Clone`.
S3 is `lower_with(HashLayout, ..)` and `HashLayout::shrink_to_fit`. S4 is
`setup::FamilySetup::{new, checked, prover, key, label}` and
`morps::Setup::{new, checked, key, prover}`, `LevelMode: Send + Sync`,
`CaseShape::lowered: Arc<Lowered>`, `ModeTag::of_magic`; the one-role
`ProverSetup::{of_family, over_family}` are a family setup given up for
one prover (`into_prover`), and `over_family` now includes `records`.
S5 is `morps::Setup::verifier`. S7 is `KeyDir::from_files` over
`cache::Files::add`.

**Left ugly.** The trusting store's filter (any named hash keeps a file)
stays: after S1 nothing unread matches it, but a future file sharing a
matrix with a read one would be copied again; S1's test is the guard.
`VerifierSetup` keeps its own load (MORPS's second implementation; its
21 MB peak is not a client's).

---

## 12. Open decisions for the owner

1. **One setup a family, `morps::Setup`** (§4). Recommended: yes, with
   the per-role provers as views and `Prover::new` kept as the setup of
   one use. The alternative, sharing only inside `with_verifier`, leaves
   the 12.4 MB duplicate.
2. **`Prover::with_verifier`** (§4.2). Recommended: remove it;
   `Setup::checked` then `prover` and `verifier` say the
   same thing. Keeping it is harmless but is a second door.
3. **Drop the unread SC files** (§6.2). Recommended: yes; no key or
   format moves, 36% of the directory.
4. **What a validated directory returns** (§7). Recommended: nothing new;
   the embedder stores its own mark. `KeyDir::digest` only if an
   embedder asks for it.
5. **A trusting verifier** (§7). Recommended: no; the verifier keeps
   hashing its files (about 20 ms after S1). The 10 ms cold start is then
   out of reach for the family context, and §3.2 says so.
6. **`morps-wasm`** (§8.2). Recommended: delete it, move the self-check,
   gate the wasm32 build of `morps`. The alternative is
   a no-JS benchmark crate under a WASI runner, which this checkout
   cannot run.
7. **Shared decoded artifacts (S6)** (§4.1). Recommended: build it last
   and only if M0 shows the 1.25 MB; it touches the decider, which must
   still validate what it admits.
8. **`V` and `R` folded from the CART bytes** (§3.3). Recommended: not
   now; it is a kernel change worth about 7 MB and the 10.6 ms read, and
   wants its own cost table ([`prover-cost.md`](prover-cost.md) §1).

---

## 13. Not checked

- **Every target is modelled**, from objects measured in separate
  setups; sharing is reasoned from equal object classes, not from a
  shared build.
- **Another application's figures** for this account: all of §2 is the
  synthetic family's.
- **The validating `A` setup's 64 MB peak** is measured, not attributed.
- **The decider without applications** is modelled, not measured.
- **wasm**: only `cargo check --target wasm32-unknown-unknown -p morps`
  ran (dev profile, no `simd128`); the `simd128` build, a
  run in a wasm runtime, rayon's single-thread fallback and every family
  path at 32 bits are not checked. The linear-memory figures of §8.3 are
  modelled without allocator overhead.
- **Decompression** of an `xz` bundle: time and memory not measured;
  `xz` sizes are per file on the synthetic rows.
- **The two-group `V` held twice** (a group 1 narrower than the widest)
  does not arise in the synthetic family and is not measured.
- **Times** were taken at load 9–21 on a shared machine; CPU, not wall.
