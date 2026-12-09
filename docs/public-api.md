# The public interface of MORPS

**Status:** built. The crate `morps` (§2) is the one interface an
application depends on; §4 lists where the code differs from §2's
sketches and what tests each part. Not designed: moving a deployed family
key to a MORPS revision of another key (§2.8). Statements marked *read*
are from the code; *reasoned* ones are arguments, not runs; sizes and
times are *measured* where a doc or a test is cited for them.

---

## 0. In brief

- **MORPS is a proof system; an application is a set of state transitions
  proved by it.** MORPS proves families of recursive proofs whose steps
  carry an application's state transition. An application depends on the
  crate `morps` and on nothing else of MORPS, and nothing in MORPS depends
  on an application (§1).
- **The interface** (§2) has six parts, all in `morps`:
  `morps::app` (the authoring layer `app::cs` and `app::gadget` re-exported
  as they are, and an opaque `Rows`); `Family` and `Group` (roles declared
  at their arity and mode, as types); `KeyDir` (the key directory as bytes,
  produced by `Family::keygen`); `Setup` (a family's objects, built once a
  process); `Prover<K, M>` (one role, trusting or validating, over proof
  files and empty slots); `Verifier` (the decider over the family,
  deciding a proof at a role and a state). One `Error`, no IO, no
  randomness of its own.
- **Modes stay types** (§2.3): `Prover<2, Clear>`, `Prover<1, Pads>`. The
  verifier needs no mode, because the decider reads the mode from the
  artifact's magic. A JS boundary exports one concrete class a role.
- **Tests** (§3): an application's tests use `morps` with the feature
  `testing` and check its rows and the verdict. The proof-system tests
  (tamper sweeps, `check_zk`, hidden-degree bounds, the census, `Declared`
  and memory pins, the rate sweep) are MORPS's and run over a **synthetic
  family** of two roles and seven transitions (§3.5), so the performance
  pins keep a realistic workload.

---

## 1. The principle

### 1.1 What is MORPS and what is an application

| | MORPS | an application |
| --- | --- | --- |
| what it is | a proof system for families of recursive proofs: roles, each an artifact of an arity and a mode, whose groups name the roles of their children ([`family-key.md`](family-key.md), [`family-setup.md`](family-setup.md)) | a set of state transitions per role, written once over `app::cs::Cs` ([`business-logic.md`](business-logic.md) §6.3) |
| what it owns | keygen, the formats, the prover, the verifier and decider, zero knowledge, the cost model, the tamper harness | its objects and their hashes, its transitions, its witnesses, the wire formats of its own messages, its client types |
| what it pins | proof bytes, census, memory budgets, format KATs, on its own workloads | its rows' budgets and refusals, its family key, the digests of its rows |

An application states rows; MORPS turns rows into a family key and proves
and decides steps. The application never names a pad, a matrix, a CART
file, a tape or an accumulator.

### 1.2 The dependency rule

1. **An application depends on `morps` and nothing else of MORPS**, in its
   normal and its dev dependencies. Its tests use `morps` with the feature
   `testing` (§2.9).
2. **MORPS depends on no application** (*read*: no manifest of the
   workspace names one).
3. **`morps` holds no protocol code and no IO** (`AGENTS.md` §1, §6).
   It is the generic layer's front: each function is a call of
   `morps_snark::recursion::{setup, cache, finder, app}` or of the decider
   (`morps/src/lib.rs`).
4. **What `morps` does not export cannot be needed by an application.**
   A test that needs more is a proof-system test and lives in MORPS
   (§3.4).

---

## 2. The public interface of `morps`

### 2.1 The crate

```text
morps
├── app          the authoring layer: cs, gadgets, Builder, Rows, Step, digest
├── Family, Group, Search, RoleId        declaring a family; keygen
├── KeyDir                                the key directory as bytes
├── Setup                                 a family's objects, once a process
├── Prover<K, M>, Verifier                proving one role; deciding any role
├── Params                                a network's parameters
├── Mode, Pads, Clear                     the two modes, as types
├── Target                                the security target a role is held to
├── Error                                 every refusal
├── ProverSeed                            the caller's randomness
└── testing      (feature "testing")      the rows evaluator, a selector writer, forged children
```

`morps/Cargo.toml` depends on `morps-snark`, `morps-decider`,
`morps-cart`, `morps-artifact`, `morps-hash` and `morps-core` (for
`VerifyError::Reject`'s `at` and a forged child's flag, which no public
path re-exports). Its `testing` feature enables `morps-snark`'s (§4.1).

### 2.2 Defining an application: `morps::app`

**The authoring layer is re-exported, the rows wrapped.** The
`app::cs` and `app::gadget` modules are the authoring
surface: one transition generic over `Cs`, run under `Shape` to state
rows and under `Fill` to fill a step ([`business-logic.md`](business-logic.md)
§6.3, `morps-snark/src/recursion/app/cs.rs`). Re-exporting them keeps one
implementation and one name per item. The rows type is the exception:
`wiring::padded::AppRows` has public fields of wiring types (`AppEntry`
with a `View`, an `Atom` and an `F128` coefficient,
`morps-snark/src/wiring/padded/app.rs`), which an application must not
read. It is wrapped as an opaque `Rows`. So are the transition and the
rows backend (§4.6): `Transition` has no method, and `Shape` is a
newtype over the recursion's whose bit `Bit` is opaque, so rows are
stated only through `Cs`.

```rust
pub mod app {
    // The authoring layer, as it is (morps_snark::recursion::app::{cs, gadget}).
    pub use morps_snark::recursion::app::cs::{B, Bit, Class, Cs, Field, Fill, Filled, Kind, Out, Preimage, Refused, Usage};
    pub use morps_snark::recursion::app::gadget::{add, all_zero, eq, le, le_bits, lits, lt, not, sub, word};
    pub use morps_snark::recursion::app::{PAYLOAD_BYTES, Step, digest};

    /// A transition's rows under construction; only Shape::new reads it.
    pub struct Transition(/* recursion::app::Transition */);

    /// The backend that states rows: Cs forwarded to the recursion's Shape.
    pub struct Shape<'t, W>(/* cs::Shape<'t, W> */);
    impl<'t, W> Shape<'t, W> { pub fn new(t: &'t mut Transition) -> Self; }
    impl<W> Cs for Shape<'_, W> { type Bit = Bit; /* … */ }

    /// An application under construction: the recursion's builder, its
    /// result wrapped as Rows.
    pub struct Builder(/* morps_snark::recursion::app::Builder */);

    impl Builder {
        /// An application of `hashes` hashes, a power of two of at least 4.
        ///
        /// # Panics
        ///
        /// On another class, as the recursion's builder does.
        pub fn new(hashes: u32) -> Self;

        /// Add a transition, stated by `build` over the transition's rows
        /// (`Shape::new(t)`); returns its index.
        pub fn transition(&mut self, build: impl FnOnce(&mut Transition)) -> usize;

        /// The rows: the transitions stacked, the selector's header last.
        ///
        /// # Panics
        ///
        /// With no transition, or more than 63.
        pub fn build(self) -> Rows;
    }

    /// An application's rows: keygen's input and what a key proves. Opaque.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Rows(/* Arc<AppRows> */);

    /// The rows' shape, as the artifact records it.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct RowsShape {
        /// log2 of a transition's rows.
        pub lg_rows: u32,
        /// log2 of the stacked slots.
        pub lg_t: u32,
        /// The class's hashes.
        pub hashes: u32,
    }

    impl Rows {
        /// Its shape.
        pub fn shape(&self) -> RowsShape;
        /// The rows transition `t`'s slot holds.
        pub fn rows_of(&self, t: usize) -> usize;
        /// Whether the header's rows are checked alone (keygen refuses rows
        /// whose are not).
        pub fn header_alone(&self) -> bool;
        /// SHA3-256 of the entries, the digest the key directory's name
        /// carries: an application pins it.
        pub fn digest(&self) -> [u8; 32];
    }
}
```

`Step::{encode, decode}` (the 32-byte state, then one 128-byte payload a
hash) are in `morps-snark/src/recursion/app.rs`, where `Step` is.
`Rows::digest` is `cache::rows_digest`.

**Item by item.** Every item of `recursion::app`, and the rows type of
`wiring::padded`:

| item | in `morps` | why |
| --- | --- | --- |
| `app::Builder` (`new`, `transition`, `build`) | public, wrapped | its `build` returns `Rows` |
| `app::Transition` | public, wrapped, no method | only `Shape::new` reads it (§4.6) |
| `cs::Shape`, its `Cs::Bit` | public, wrapped; `Bit` opaque | a bit reaches no raw method (§4.6) |
| `cs::{Cs, B, Out, Preimage, Field, Kind}` | public | the authoring layer |
| `cs::Fill` | public | the backend that fills a step; its bit is `bool`; `Fill::new(class, witness, children, params, index)` takes the network parameters' words |
| `cs::{Class, Filled, Refused, Usage}` | public | a step's class, result and refusal |
| `gadget::{lits, word, le_bits, eq, all_zero, not, add, sub, lt, le}` | public | the gadgets |
| `app::{PAYLOAD_BYTES, digest}` | public | the one application hash |
| `app::Step` | public | what a prover proves |
| `wiring::padded::AppRows` | public as `app::Rows`, opaque | its fields are wiring internals |
| `AppRows::{shape, entries[].row, header_alone}` | `Rows::{shape, rows_of, header_alone}` | what a budget test reads |
| `app::rows_hold` | public under `testing` (`morps::testing::holds`) | the reference evaluator |
| `app::fill_selector` | public under `testing` | only a forged step writes a selector by hand |
| `app::{Lin, preimage_bit, digest_bit, child_bit}`, `Transition::{and, zero, equal, when_equal, own_state_is}` | internal | the bit-level rows API; `morps-snark/tests/app.rs` uses it |
| `app::transition_holds` | internal | the prover's own check, reached by `Prover::check` |
| `app::{counter, merge, synthetic}` | internal (`testing`) | MORPS's test applications |
| `wiring::padded::{AppEntry, Block}` | internal | used only by proof-system tests (§3.3) |

### 2.3 Declaring a family, and how modes appear

A role is its arity `K`, its mode `M`, its groups (a child role and an
arity each, arities summing to `K`), its application's rows, and its PCS
search (*read*: `finder::RoleSpec<K, M>`, `finder::GroupSpec`,
`morps-snark/src/recursion/finder.rs`). The label is the family's, not
the role's: a role's setup reads the prover key of every role its groups
reach under its own label (`ProverSetup::trusting` reads
`prover_key::read_at(carts, hash, label)` for each,
`morps-snark/src/recursion/setup.rs`), so two labels in one family would
not load (*read*; `RoleSpec` carries one each, always equal).

**Three ways for modes to appear:**

| | (a) type parameters | (b) an enum mapped to types inside | (c) "zero knowledge: yes / no" |
| --- | --- | --- | --- |
| `AGENTS.md` §2 (a mode is a type; never branch on its value) | holds: `Family::role::<K, M>` builds `RoleSpec<K, M>` at its type, as `FamilySpec::with` already does | breaks it: `match mode { Pads => …::<Pads>, Clear => …::<Clear> }` in `morps`, a new mode-value site beside the three [`family-setup.md`](family-setup.md) §6.7 lists | breaks §2 and §6 (a flag that selects behaviour) |
| an application author | writes `Prover<1, Pads>` once, in a type alias | writes `Mode::Pads` | writes `zk: true` |
| a wrong mode at load | `Error::Key` (the artifact's magic is not `M`'s, refused at decode) | the same, later | the same |
| arity | a const parameter, as `[Option<&[u8]>; K]` needs | a runtime length check | a runtime length check |
| an embedder's JS boundary | one exported class a role, each a concrete instance: the binding layer names the roles it ships | one class for every role | one class for every role |
| what it adds to `morps` | nothing | a match per entry point, generic code instantiated for every (arity, mode) pair the enum allows | as (b) |

**`morps` takes (a).** It is what the setups and the finder already
are; it adds no mode-value site; and the JS cost is the binding layer's,
which knows its application's roles anyway. The verifier takes no mode
and no arity (`Verifier`, §2.6): the decider reads each role's mode from
its magic (`Admitted::admit`, `morps-decider/src/run.rs`), a site that
exists. So a page that only verifies needs one class.

```rust
pub use morps_artifact::family::RoleId;
pub use morps_artifact::mode::{Clear, Pads};

/// A level mode: Pads (zero knowledge, padded) or Clear. Sealed: these two only.
pub trait Mode: morps_snark::recursion::LevelMode + sealed::Sealed {}
impl Mode for Pads {}
impl Mode for Clear {}

/// One group of a role: `arity` children, each a proof of role `role`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Group {
    pub role: RoleId,
    pub arity: usize,
}

/// A role's opening search.
#[derive(Clone, Debug)]
pub struct Search(/* morps_pcs::SearchOpts */);

impl Search {
    /// The deployed search: rate 1/2^6 (finder::dense_search_opts).
    pub fn deployed() -> Self;
    /// The deployed search at rate 1/2^log_inv_rate.
    pub fn at_rate(log_inv_rate: usize) -> Self;
    /// This search at the security target `target` (the default is 120 bits).
    pub fn target(self, target: Target) -> Self;
}

/// A family as declared: its label and its roles, role r the r-th added.
pub struct Family { /* label, its count of network parameters, and one boxed RoleSpec<K, M> a role */ }

impl Family {
    /// The family of no role, its transcripts opening with `label`, of no
    /// network parameters.
    pub fn new(label: &[u8]) -> Self;

    /// This family with `n` network parameter elements, every role's
    /// (docs/network-parameters.md §2.1, F9); keygen refuses n past
    /// MAX_PARAMS (Error::Keygen).
    pub fn params(self, n: usize) -> Self;

    /// This family with a next role of arity K and mode M over `groups`,
    /// proving `rows` (None: no application).
    ///
    /// # Errors
    ///
    /// Error::Keygen if the groups' arities do not sum to K.
    pub fn role<const K: usize, M: Mode>(self, groups: &[Group], rows: Option<&app::Rows>, search: Search) -> Result<Self, Error>;

    /// Its label.
    pub fn label(&self) -> &[u8];

    /// Family keygen: the shape searched and the family built at it
    /// (finder::{find_family, keygen_family}), from shapes alone, as a key
    /// directory (cache::kept_family). Nothing is proved.
    ///
    /// # Errors
    ///
    /// Error::Keygen naming the role refused: a search that does not
    /// close, a role that does not hold its shape, header rows not alone.
    pub fn keygen(&mut self) -> Result<KeyDir, Error>;

    /// Whether `keys` is this family's key directory: every role validated
    /// at its type (its validating setup builds and its level records its
    /// artifact) and every role's key proving its rows (cache::found_family).
    ///
    /// # Errors
    ///
    /// As the validating setups, and a role reading another count of
    /// network parameters; Ok(false) for a directory of this family's
    /// shape proving other rows.
    pub fn check(&mut self, keys: &KeyDir) -> Result<bool, Error>;
}
```

`Family` holds its roles as boxed trait objects, one object-safe method
adding the role to a `finder::FamilySpec` at its type (about 15 lines);
`keygen` and `check` take `&mut self` because a role's walk state is
mutable (`RoleSpec::prior`). `RoleSpec::new` panics on arities that do
not sum to `K`; `Family::role` checks first and refuses.

A family of two roles, the synthetic family's shape (§3.5), on this:

```rust
const A: RoleId = RoleId(0);
const P: RoleId = RoleId(1);
pub type AProver = morps::Prover<2, Clear>;
pub type PProver = morps::Prover<1, Pads>;

let family = Family::new(b"an-application")
    .params(1)
    .role::<2, Clear>(&[Group { role: A, arity: 1 }, Group { role: P, arity: 1 }], Some(&a_rows), Search::deployed())?
    .role::<1, Pads>(&[Group { role: A, arity: 1 }], Some(&p_rows), Search::deployed())?;
```

### 2.4 Keygen and the key directory

```rust
/// A family's key directory, in memory: the manifest, each role's
/// artifact, the CART files every role's tape names and each role's
/// prover key (cache::Files), each file held once in aligned storage that
/// a setup's and a verifier's stores share; a clone copies no file. It
/// travels as one string of bytes.
#[derive(Clone)]
pub struct KeyDir(/* cache::Files */);

impl KeyDir {
    /// The directory of `bytes` (MORPSD01).
    ///
    /// # Errors
    ///
    /// Error::Key for bytes the encoding refuses. No file is checked here.
    pub fn decode(bytes: &[u8]) -> Result<Self, Error>;
    /// The directory of files handed in one at a time, each copied once into
    /// aligned storage and dropped (setup-memory.md §5.3); no MORPSD01
    /// container.
    ///
    /// # Errors
    ///
    /// Error::Key for a name that is not a plain file name, or one twice.
    pub fn from_files(files: impl IntoIterator<Item = (String, Vec<u8>)>) -> Result<Self, Error>;
    /// Its bytes.
    pub fn encode(&self) -> Vec<u8>;
    /// The family key: the manifest's.
    ///
    /// # Errors
    ///
    /// No manifest, two, or one under another name than its key.
    pub fn family_key(&self) -> Result<[u8; 32], Error>;
    /// The directory a verifier needs: this one without the prover keys.
    pub fn for_verifier(&self) -> KeyDir;
}
```

**What a party needs** (*read*: the trusting store keeps only the files a
reached role's tape names, `ProverSetup::trusting`; the decider admits
every role of the family and refuses a family with one role missing,
[`family-key.md`](family-key.md) §7.1):

| file | a prover of role `r` | a verifier |
| --- | --- | --- |
| the manifest `MORPSF01` | yes | yes |
| each role's artifact (`MORPSA20` or `MORPSC20`) | the roles `r`'s groups reach | every role |
| each role's prover key `MORPSK18` | the roles `r`'s groups reach | no |
| CART files | those the reached roles' tapes name | every one any role names |

At `{A, P}` each role reaches both, so a prover of either needs the whole
directory, and a verifier needs all of it but the two prover keys
(*read*, [`family-setup.md`](family-setup.md) §5.3: "every CART file is
reached from both roles' files"). Keygen writes, past one group, the
stacked SC file and no group's own, which no tape names. *Measured*
on the synthetic family (§3.5,
[`setup-memory.md`](setup-memory.md) §10): **18 files, 3,858,191 B**
(`MORPSD01`), every CART file read by a role's tape but `field.frobenius`'s
(400 B), which keygen writes for every level.

**No IO in `morps`.** A key directory is bytes in and bytes out. The
application ships the encoded `KeyDir` as one file, reads it with its own
`std::fs::read` (or the browser's fetch) and hands the bytes in. The
on-disk directory of [`proof-format.md`](proof-format.md) §3.6 stays the
form MORPS's tests, `morps_decider::Dir::read` and the Python decider
use; no application needs it.

**Cache behaviour** is the application's harness's, about ten lines:
read the stored bundle; `Family::check` it; on `Ok(true)` use it; else
`Family::keygen` and store the new bytes. That is
`cache::keygen_family_in` (`morps-snark/src/recursion/cache.rs`) without
its two pieces of IO: the `CARGO_TARGET_DIR` lookup in `key_dir` and the
directory write. Keygen is a function of the MORPS revision, the declaration and
the rows (*reasoned*: it is built from shapes alone, nothing drawn), so
two runs at one revision give one family key.

### 2.5 Proving

A process builds one `Setup` a family and takes each role's prover, and
the family's verifier, from it ([`setup-memory.md`](setup-memory.md) §4): every role's objects exist once in the process.

```rust
/// A family's setup, built once a process from its key directory: every
/// role's objects, shared by every prover and the verifier made from it.
/// Mode-free data: a role's mode and arity are its prover's types.
/// Arc-backed: a clone shares it, a prover outlives it. Send + Sync.
#[derive(Clone)]
pub struct Setup(/* Arc<{ FamilySetup, KeyDir less its prover keys } > */);

impl Setup {
    /// The trusting setup of every role of `keys` under `label`, the
    /// directory taken as valid. Takes the directory: it keeps its
    /// files less the prover keys.
    ///
    /// # Errors
    ///
    /// Error::Key: no manifest, no prover key of `label` for a role, a file
    /// a role names missing.
    pub fn new(keys: KeyDir, label: &[u8]) -> Result<Self, Error>;

    /// The validating setup: every file hashed and checked, and each role,
    /// as its prover is first built, its case checked and its level shown to
    /// record its artifact byte for byte. Where a directory is accepted from
    /// elsewhere.
    pub fn checked(keys: KeyDir, label: &[u8]) -> Result<Self, Error>;

    /// The family key.
    pub fn key(&self) -> [u8; 32];

    /// A prover of `role` under the network parameters `params`: a view of
    /// this setup and the role's own side (its case and level shape), built
    /// on the first call for the role and shared by later ones, at any
    /// network (docs/network-parameters.md §4.3).
    ///
    /// # Errors
    ///
    /// Error::Key for a role past the family, one whose mode is not M's or
    /// whose arity is not K, parameters of another count than the family's,
    /// and a validating setup's check of the role.
    pub fn prover<const K: usize, M: Mode>(&self, role: RoleId, params: &Params) -> Result<Prover<K, M>, Error>;

    /// The family's verifier under `params` over this setup's CART files
    /// (§2.6), its store the setup's bytes: a validating setup's store
    /// reused, a trusting one's made once, every file hashed (no trusting
    /// verifier).
    pub fn verifier(&self, params: &Params) -> Result<Verifier, Error>;

    /// `verifier` holding every role to `target`.
    pub fn verifier_at(&self, target: Target, params: &Params) -> Result<Verifier, Error>;
}

/// A network's parameters (docs/network-parameters.md §2.1): one 64-bit
/// word an element, as many as the family declares (Family::params).
/// Values, not shape: no key holds them.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Params(/* Vec<u64> */);

impl Params {
    /// The parameters `words`, element i word i.
    pub fn new(words: impl Into<Vec<u64>>) -> Self;
    /// Its words.
    pub fn words(&self) -> &[u64];
}

/// A prover for one role of a family: a view of its Setup.
pub struct Prover<const K: usize, M: Mode>(/* ProverSetup<K, M> */);

impl<const K: usize, M: Mode> Prover<K, M> {
    /// Setup::new(keys.clone(), label)?.prover(role, params): for a process
    /// that proves one role (the clone copies no file).
    pub fn new(keys: &KeyDir, role: RoleId, label: &[u8], params: &Params) -> Result<Self, Error>;

    /// Setup::checked(keys.clone(), label)?.prover(role, params).
    pub fn checked(keys: &KeyDir, role: RoleId, label: &[u8], params: &Params) -> Result<Self, Error>;

    /// Whether this role's key proves `rows` (ProverSetup::proves).
    pub fn proves(&self, rows: &app::Rows) -> bool;

    /// The family key its proofs run under.
    pub fn key(&self) -> [u8; 32];

    /// The step judged before a proof: each child's file parsed, its header
    /// checked against the key, the label and the network parameters,
    /// reloaded; then the step's transition checked at the children's
    /// states and the parameters.
    ///
    /// # Errors
    ///
    /// Error::Child for a file refused (not a proof of its group's role,
    /// another key, label or network, bytes its run refuses); Error::Step
    /// for a payload count not the key's or a selected row that fails (a
    /// step filled under other parameters among them).
    pub fn check(&self, children: [Option<&[u8]>; K], step: &app::Step) -> Result<(), Error>;

    /// A proof of `step` over `children`, each a proof file of its slot's
    /// group's role or None for an empty slot, its randomness from `seed`
    /// (ProverSeed::child per proof, the caller's). Returns the proof file
    /// (MORPSP01).
    ///
    /// The children and the step are taken as valid: a child
    /// is not decided and, without debug assertions, the transition is not
    /// checked; over a false one the result is a proof no verifier accepts.
    /// A caller that wants a false step refused calls check first.
    ///
    /// # Errors
    ///
    /// As check's parse of the children, and with debug assertions its
    /// transition check.
    pub fn prove(&self, children: [Option<&[u8]>; K], step: &app::Step, seed: ProverSeed) -> Result<Vec<u8>, Error>;
}
```

- **Children** are proof files in slot order (the groups' slots, group 0
  first) or `None`. An empty slot is filled with its group's dummy inside
  the setup (`ProverSetup::empty_slot`); the dummy is never a value
  the application sees, names or can make. A transition that opens a slot
  cannot open a dummy, whose state is zero (`Cs::child_is`,
  `morps-snark/src/recursion/app/cs.rs`).
- **The public statement** of a proof is `key ‖ π ‖ σ`: the family key,
  the prover's network parameters, then the 32-byte state `σ = step.state`
  ([`family-key.md`](family-key.md) §3.2,
  [`business-logic.md`](business-logic.md) §2.1). Its header also names
  the role's artifact and the label ([`family-key.md`](family-key.md) §6).
- **`check` judges, `prove` trusts.** `check` is the setup's
  `check_step_files` (the children reloaded, then `step_holds`), in every
  build; `prove` (`prove_step_file`, the production prover's) checks the
  step only with debug assertions (*read*,
  `morps-snark/src/recursion/setup.rs`). A caller that wants a false step
  refused before the prover runs calls `check`.
- **Cost** on the synthetic family (§3.5): `A`'s proof 107,224 B and
  `P`'s 95,112 B (the census pins of
  `morps-snark/tests/synthetic_family.rs`); proof peak 21.9 MB and
  13.1 MB (`RECORDED_SYNTHETIC_A`, `RECORDED_SYNTHETIC_P` in
  `morps-snark/tests/prover_memory.rs`).

### 2.6 Verifying

```rust
/// The verifier of a family: the decider over the family's files, the
/// family admitted, built once. It decides a proof of any role.
pub struct Verifier { /* Decider, label, key, params */ }

impl Verifier {
    /// The decider over `keys`' CART files with the family admitted
    /// (Decider::admit_family), each role's opening held to the default
    /// security target (120 bits), deciding proofs under the network parameters
    /// `params`.
    ///
    /// # Errors
    ///
    /// Error::Key for a file refused, a role not admitted (F1-F9,
    /// docs/family-key.md §7.2) or short of the target, and parameters of
    /// another count than the family's.
    pub fn new(keys: &KeyDir, label: &[u8], params: &Params) -> Result<Self, Error>;

    /// `new` holding every role's opening to `target`: a key found at a
    /// lower target is refused (Target::Bits100 admits a 100-bit key).
    pub fn at(target: Target, keys: &KeyDir, label: &[u8], params: &Params) -> Result<Self, Error>;

    /// The family key.
    pub fn key(&self) -> [u8; 32];

    /// The network parameters it decides proofs under.
    pub fn params(&self) -> &Params;

    /// Whether `proof` is a proof of role `role` of this family at state
    /// `state` (Decider::decide with Expected { label, params, State::Is(state), role },
    /// the parameters' sixteen bytes an element).
    ///
    /// # Errors
    ///
    /// Error::Proof for bytes off the role's file shape; Error::Role for a
    /// proof of another role; Error::Header for another family, label,
    /// network or state; Error::Rejected for a run the tape, the opening or
    /// the query half refuses.
    pub fn verify(&self, proof: &[u8], role: RoleId, state: &[u8; 32]) -> Result<(), Error>;
}
```

**What `Ok` asserts.** `verify(π, r, σ)` returns `Ok` exactly when

$$ \mathsf{Dec}(\pi, \{\mathit{label}, \mathsf{Is}(\sigma), r\}) = 1 $$

([`accumulation-soundness.md`](accumulation-soundness.md) §1.5, with the
role of [`family-key.md`](family-key.md) §6): the header names role `r`'s
artifact of the one admitted family, its public item is `K ‖ π ‖ σ`
(`π` the verifier's network parameters) and its label the verifier's, and the run of role `r`'s tape over the stream, with
every deferred call answered from the family's files, the opening's row
half and its query half accept. By the knowledge-soundness theorem of
[`accumulation-soundness.md`](accumulation-soundness.md) (with the gaps
it names) this means *reasoned*: there is a tree of steps rooted at a
step of role `r` with state `σ`, each step's children in its groups'
slots being steps of the roles its groups name, or dummies of state zero
that no transition opened, and at every step its role's application's
selected transition holds over its state, its payloads and its children's
states ([`business-logic.md`](business-logic.md) §2.3, §10). Every proof
in the tree ran under `K`, which names every role's verifier and every
matrix ([`family-key.md`](family-key.md) §3.3). What it does not assert:
that `σ` means anything beyond the rows (the application's), and that
the label is unique (the caller's).

**The decider and the accumulator stay hidden.** The verdict is the
decider's, whose `Ok` leaves nothing to check; the accumulator is what a
parent consumes, and an application's parent consumes its children only
through `Prover::prove`. The native verifier (`VerifierSetup::verify`,
which returns the accumulator) is a second implementation MORPS checks
against the decider in its own tests (§3.4). Exposing either would put
formats an application cannot use into the stable surface.

### 2.7 Errors

```rust
/// Every refusal. A caller's bytes never panic.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// A key directory refused: bytes, a missing or refused file, a role
    /// not admitted, at another mode or arity, or short of the target.
    Key(String),
    /// Keygen refused, naming the role when one is at fault.
    Keygen { role: Option<RoleId>, why: String },
    /// A child's proof file refused before proving, naming its slot.
    Child { slot: usize, why: String },
    /// A step refused: its length, its payload count or a selected row.
    Step(String),
    /// A proof's bytes are off its role's file shape.
    Proof(String),
    /// A proof of another role than the one expected.
    Role { expected: RoleId, found: RoleId },
    /// A proof under another family, label, network parameters or state.
    Header(String),
    /// The verdict refuses, at the sub-protocol named (VerifyError::Reject's).
    Rejected { at: &'static str },
}
```

Each variant is a mapping of `cache::LoadError`, `finder::KeygenError`
or `morps_decider::Error` (§4.3), holding the refusing layer's message.
The variants are what an application branches on; the inner enums, whose
variants name CART files and SC rows, stay MORPS's. `Child::slot` is read
from where `children_of` refuses (`LoadError::Child { slot, err }`).

### 2.8 Stability

| | what is promised | how it is noticed |
| --- | --- | --- |
| the Rust API of `morps` (§2.2–§2.7) | semver of the `morps` crate: a breaking change bumps its minor version (0.x) | `morps/tests/library.rs` compiles against it; the application's build |
| the formats `MORPSP01`, `MORPSD01`, `MORPSF01`, `MORPSA20`, `MORPSC20`, `MORPSK18`, CART | a wire change bumps the format's magic and moves its KATs ([`code-map.md`](code-map.md) §4, "Change a format") | MORPS's byte pins |
| the family key | **not stable across revisions**: it is a hash of every role's artifact, so any change to a role's circuit, the opening, the transcript or a fixed matrix moves it, with no format change | MORPS pins the synthetic family's key (§3.5); an application pins its own |
| proof bytes | a function of the directory, the children, the step and the seed at one revision | MORPS's proof pins (`s_proofs_are_pinned` in `morps-snark/tests/fixed_point.rs`) |
| the application row format | `Rows::digest` of a transition program is a function of `app::cs`'s allocation and the builder's stacking: a change to either moves MORPS's rows-digest pins | MORPS pins the synthetic rows' digests; the application pins its own |
| the key directory's layout | the bundle is an opaque container: an application encodes, decodes and ships it and never reads a name inside | not promised beyond the format docs |

**A deployed family key does not survive a MORPS upgrade that moves it.**
A step's child must be a proof under the parent's family key (the key
rows, [`family-key.md`](family-key.md) §3.3), so a chain whose last
proof is under `K` can take its next step only under `K`. A deployment
pins one MORPS revision per key; moving to a revision of another key is a
migration of every chain, which MORPS does not design.

### 2.9 The `testing` feature

For an application's tests and MORPS's own; never in a release
dependency. A filler or a forged child is a false statement and leaves
MORPS only as a test's.

```rust
#[cfg(feature = "testing")]
pub mod testing {
    /// Whether transition `t`'s rows, and the header's, hold at `step` over
    /// these children's states under the network parameters `params`, one
    /// word an element: the reference evaluator (app::rows_hold).
    pub fn holds(rows: &app::Rows, t: usize, step: &app::Step, children: &[[u8; 32]], params: &[u64]) -> bool;

    /// Write transition `index`'s selector into the last payload.
    pub use morps_snark::recursion::app::fill_selector;

    /// An unproved child of a role, claiming `state`, its validity flag
    /// on or off (ProverSetup::forged_child).
    pub struct Unproved(/* honest::Child */);

    /// What a forged step's slot holds.
    pub enum Forged<'a> {
        /// A proof file, reloaded as a real child.
        File(&'a [u8]),
        /// The slot's dummy.
        Empty,
        /// An unproved child.
        Unproved(&'a Unproved),
    }

    impl<const K: usize, M: Mode> Prover<K, M> {
        /// An unproved child of this role at `state`.
        pub fn unproved(&self, state: [u8; 32], flag: bool, seed: ProverSeed) -> Unproved;
        /// A proof of `step` over `children`, nothing checked
        /// (ProverSetup::forged_step): the file a verifier must refuse.
        pub fn forge(&self, children: [Forged<'_>; K], step: &app::Step, seed: ProverSeed) -> Vec<u8>;
    }
}
```

**Not exposed:** the tamper harness (`morps_core::testing::tamper`,
`morps_pcs::testing::tamper`), the allocation meter and probe marks
(`morps_core::testing::meter`, `morps_core::probe`), proof statistics and
census (`chain::ProofStats`, `census_line`), the layout's `check_zk`, the
tape audit, the native verifier, a corrupted child's witness. Each is a
proof-system test's, and those tests are MORPS's (§3.4). The feature
is additive: it adds items and changes no behaviour (`AGENTS.md` §6).

### 2.10 wasm is a compile target

MORPS ships no JavaScript: `morps` compiles for `wasm32-unknown-unknown`
as it is, plain and with `+simd128`, and the gate builds it
(`CONTRIBUTING.md`, step 7). An embedder links it as a Rust crate in its
own wasm module; the seed draw, the threads, the worker stack size and
the memory maximum are the embedder's. There is no MORPS shell and no
MORPS benchmark in wasm: the native scoreboard is `mem_phases`
([`code-map.md`](code-map.md) §4).

- **An application's browser bindings** are its own: exported browser
  types cannot be generic, so it exports one class a role, each a line
  over a type alias of §2.3, and one `Verifier` class.

---

## 3. An application's tests, and the synthetic workload

### 3.1 An application's dependencies

```toml
[dependencies]
morps = { git = "…MORPS", rev = "…" }

[dev-dependencies]
morps = { git = "…MORPS", rev = "…", features = ["testing"] }
```

The check of §1.2's rule is
`cargo tree -p <application> -e normal,dev --depth 1`, which lists `morps`
and no other MORPS crate. A plain `cargo tree` lists every MORPS crate
*through* `morps`, which depends on `morps-snark` and the rest (*read*,
`morps/Cargo.toml`), so depth one is the rule.

### 3.2 Every authoring item has its `morps` path

The internal names an application's source needs live in
`morps_snark::recursion::app` and `morps_snark::wiring::padded`. Each has
a path in `morps`, which `morps/tests/app.rs` checks at compile time:

| internal item | `morps` path |
| --- | --- |
| `recursion::app::Builder` | `morps::app::Builder` |
| `app::cs::{B, Class, Cs, Field, Fill, Filled, Out, Preimage, Refused, Usage}` | `morps::app::{…}` |
| `app::cs::Shape` | `morps::app::Shape`, wrapped (§4.6) |
| `app::gadget::{add, all_zero, eq, le, le_bits, lits, lt, not, sub, word}` | `morps::app::{…}` |
| `app::{PAYLOAD_BYTES, Step, digest}` | `morps::app::{…}` |
| `wiring::padded::AppRows` | `morps::app::Rows`, opaque |
| `AppRows::{shape, entries[].row, header_alone}` | `Rows::{shape, rows_of, header_alone}` |
| `app::rows_hold` | `morps::testing::holds` |
| `app::fill_selector` | `morps::testing::fill_selector` |

### 3.3 What an application's tests reach

An application's tests declare, keygen, prove and decide through `morps`
alone:

| internal item | `morps` |
| --- | --- |
| `morps_artifact::family::RoleId`, `morps_artifact::mode::{Clear, Pads}`, `morps_hash::prg::ProverSeed` | `morps::{RoleId, Clear, Pads, ProverSeed}` |
| `finder::{FamilySpec, RoleSpec, GroupSpec}` | `Family`, `Family::role`, `Group` |
| `finder::dense_search_opts` | `Search::deployed` (`Search::at_rate` for another rate) |
| `finder::find_family`, `cache::keygen_family` | `Family::keygen`; the cache is the harness's (§2.4) |
| `cache::{kept_family, Files, family_parts}` | `KeyDir`, `KeyDir::family_key` |
| `cache::LoadError`, `morps_decider::Error` | `morps::Error` |
| `setup::ProverSetup::{of_family, over_family, proves}` | `Prover::{new, checked, proves}` |
| `setup::ProverSetup::prove_step_files` | `Prover::check`, then `Prover::prove` |
| `setup::ProverSetup::{forged_step, forged_child}` | under `testing`: `Prover::{forge, unproved}` |
| `setup::ChainProof` | the proof file's bytes; a child is the file |
| `morps_decider::{Decider, Dir, Expected, State}`, `recursion::leaf_table`, `morps_cart::store::MatrixStore` | `Verifier::new`, `Verifier::verify(proof, role, state)` |
| `morps_core::VerifyError::Reject { at }` | `Error::Rejected { at }` |

The rest is a proof-system test's and is not exported: the native
verifier (`VerifierSetup`) and its accumulator, `chain::ProofStats` and
census lines, the tamper harnesses, the allocation meter, `check_zk`, the
tape audit, `Declared` and the analytic build, a corrupted child's
witness, and the wiring's `Block` and `AppEntry`. Those tests are MORPS's
(§3.4).

### 3.4 The tests, classified

| class | what it checks | where it runs |
| --- | --- | --- |
| (a) relation | the rows: an honest step satisfies them (`testing::holds`), a moved bit or a broken rule is refused (`Refused::rule`), the budgets hold (`Rows::{shape, rows_of, header_alone}`), the header's slot holds of nothing (`testing::fill_selector`) | the application, through `morps` |
| (b) the verdict | every proof decided at its role and state by `Verifier::verify`, refused with `Error::Role` at another role and `Error::Header` at another state; a false step refused by `Prover::check`; a forged proof (`Prover::forge` over `Forged::{File, Empty, Unproved}`) refused with `Error::Rejected`; the family key and each role's `Rows::{shape, digest}` pinned | the application, through `morps` |
| (c) the proof system | the native verifier, the verifier setup and the decider against each other; tamper sweeps; `check_zk` and the tape's hidden-degree bounds; the bounded accumulator; `Declared` and the census; a corrupted child; a wrong role's proof forged into a slot; memory budgets; the rate sweep | MORPS, on the synthetic family (§3.5) |

`morps/tests/app.rs` runs classes (a) and (b) on a toy application
through `morps` alone. Class (c) runs on the synthetic family: the slow
binary `morps-snark/tests/synthetic_family.rs`, named by the gate, and
`synthetic_provers_are_within_their_memory_budgets` in
`morps-snark/tests/prover_memory.rs`, beside `{A, P}`'s steps; their
fixture is `morps-snark/tests/support/synthetic.rs` (§4.5). An
application's own rows run classes (a) and (b) only: a proof-system bug
that only its rows trigger surfaces as a refused honest proof, not as a
passed tamper.

### 3.5 The synthetic workload

`morps-snark/src/recursion/app/synthetic.rs` (feature `testing`), beside
`counter` and `merge`, generates an application with no application code
of its own: two roles and seven transitions, each with the hashes, pool
slots, rows and opened slots of an application not in this repository,
so MORPS's proof-system tests and pins carry a realistic load.

| role | mode | `K` | groups | class (hashes, `lg_t`) | `lg_rows` |
| --- | --- | --- | --- | --- | --- |
| `A` | `Clear` | 2 | `(A, 1)`, `(P, 1)` | 256, 3 | 12 |
| `P` | `Pads` | 1 | `(A, 1)` | 32, 0 | 9 |

| role | transition | hashes | pool slots | rows | opens |
| --- | --- | --- | --- | --- | --- |
| `A` | 0 | 5 | 2 | 106 | none |
| `A` | 1 | 136 | 3 | 3,670 | slot 0 |
| `A` | 2 | 33 | 3 | 1,993 | slot 0 |
| `A` | 3 | 93 | 1 | 1,445 | slot 1 |
| `A` | 4 | 159 | 3 | 3,045 | slots 0 and 1 |
| `A` | 5 | 132 | 2 | 2,425 | slot 0 |
| `P` | 0 | 18 | 1 | 276 | slot 0 |

**A transition of the generator** opens each listed slot (a record
preimage holding the child's state's payload as witness, then
`Cs::child_is`), chains its hashes (each a `Preimage::node` over the
previous digest and witness bytes), fills its rows with `Cs::mul` rows
over two-bit forms and with wide re-checks of its links, spends the rest
of its pool slots on free bits, and outputs a record of its index and a
counter as its state (§4.5). Its honest history is 15 steps: a chain five
deep and a merge of a depth-1 and a depth-5 child.

The family's pins are its own: the census lines, `Declared`, the
recorded memory, the family key and the rows digests
(`the_family_is_found_and_its_census_is_pinned`, `RECORDED_SYNTHETIC_A`
and `RECORDED_SYNTHETIC_P` in `morps-snark/tests/prover_memory.rs`).

---

## 4. Notes on the code

Where the code differs from §2's sketches, and the test of each part.

### 4.1 The authoring layer

`morps::app` (`morps/src/app.rs`) and `morps::testing`
(`morps/src/testing.rs`, feature `testing`) are §2.2 and the first two
items of §2.9; `Mode`, `Pads` and `Clear` are at the crate's root as §2.3
writes them. Every item of §3.2 has its `morps` path, checked at compile
time by `morps/tests/app.rs`, which defines a two-transition application
through `morps::app` alone and pins its rows' digest. Where the code
differs from §2:

- **`Step::decode` returns `Option<Step>`** (`None` for a length no step
  has); `morps::Prover::prove` takes a `Step`, which an embedder holding
  bytes decodes. `Step::encode` writes the state, then each payload.
- **`Rows::rows_of(t)`** counts the row indices of slot `t` that hold an
  entry.
- **`Builder` derives `Clone` and `Debug`**, as the recursion's does.
- **The test** is `morps/tests/app.rs` (a balance: a hash, a comparison on
  pool bits, a child's state), which names no other MORPS crate. `morps`
  has the dev dependency `expect-test` for its pin.

### 4.2 Declaring a family and keygen

`Family`, `Group`, `Search` and `KeyDir` (`morps/src/family.rs`) are §2.3
and §2.4; `RoleId` is at the crate's root. `Family::keygen` is
`finder::find_family` then `finder::keygen_family` and
`cache::kept_family`, the pure layer under `cache::keygen_family`, so no
cache directory is read or written and no environment variable is
consulted. `Family::check` is `cache::entry_family` (the check
`cache::keygen_family_in` reloads an entry by). Where the code differs
from §2:

- **`Search` holds the rate alone**, the deployed options at that rate
  built where a role is declared (`finder::dense_search_opts` with
  `rate0` set): `morps` names no `morps_pcs` type.
- **Keygen always searches.** `cache::keygen` of one role without an
  application takes the pinned `Declared::deployed` shape; `Family::keygen`
  runs the search, which finds that shape
  (`the_deployed_records_are_found`). *Measured*: `S₂` through `Family`
  in 2.4 s (`check-release`, load 50), its directory byte-identical to
  `cache::kept`'s (`morps/tests/library.rs`).
- **The test** is `a_family_is_generated_and_checked` in
  `morps/tests/app.rs` (the balance on a clear `A` over `(A, 1)`,
  `(P, 1)` and a padded `P` over `(A, 1)`), which names no other MORPS
  crate; `library` asserts the one-role directory's bytes and family key
  against the internal keygen's. *Measured*: keygen of that family 19.3 s
  cold, its directory 4,998,488 B; `Family::check` 0.4 s.

### 4.3 The prover and the verifier

`Prover<K, M>` and `Verifier` (`morps/src/prove.rs`), `Error`
(`morps/src/lib.rs`) and `testing::{Unproved, Forged, Prover::{unproved,
forge}}` (`morps/src/testing.rs`) are §2.5–§2.7 and §2.9. `S₂` is a
family of one (`morps/tests/library.rs`). In the setup
(`morps-snark/src/recursion/setup.rs`): `check_step_files` is the judge of
`prove_step_files` alone (the children reloaded, then `step_holds`), in
every build; a child's refusal is `LoadError::Child { slot, err }`, from
where `children_of` refuses (`reloaded`); `forged_slots` (feature
`testing`) is `forged_step` over `Slot::{File, Empty, Child}`, refusing a
child of another role than its slot's. Where the code differs from §2:

- **`Error` holds messages, not sources**: each variant's `String` is the
  refusing layer's `Display`; `std::error::Error::source` is `None`.
  `Error` derives `Clone` and `PartialEq` so a test can compare it.
- **`Error`'s mapping** at the verifier: the decider's `Role` to `Role`;
  `Key`, `Label`, `Params`, `State`, `NotInFamily`, `UnknownArtifact` to `Header`;
  `Verify(Reject { at })` to `Rejected { at }`; every other refusal of a
  proof to `Proof`. At a prover, `LoadError::Child` to `Child`, every
  other refusal of children and a step to `Step`; at a load, every
  refusal to `Key`.
- **`Prover::forge` returns `Result<Vec<u8>, Error>`**, not `Vec<u8>`:
  a slot's file that does not reload, or an `Unproved` of another role
  in a slot, is `Error::Child`, not a panic. The internal `forged_step`
  panics on such a child ("the children's openings read back: class 4
  holds 279 hashes, the layout 248" for an `A` in `P`'s slot); the public
  path never reaches it. Over files, `check` and `prove` refuse a wrong
  role's file at its parse, typed by slot.
- **The setups borrow the directory.** `ProverSetup::{of_family,
  over_family}` take `impl Into<cache::View>`, and `cache::family_view`
  is `family_parts` borrowed: `Prover::new` copies no artifact
  (*measured*: its setup peak is `ProverSetup::new`'s plus 48 B, where
  `family_parts` then `of_family` is 195 KB more).
- **`verify` takes `&[u8; 32]`** and `prove` an `&app::Step`: a state or
  step of the wrong length is a type error, or `Step::decode`'s `None`.
- **The tests** are `a_chain_is_proved_and_decided_by_role`,
  `a_false_step_is_refused_by_check` and `forged_proofs_are_refused` in
  `morps/tests/app.rs` (through `morps` alone), and
  `the_public_prover_proves_the_internal_bytes` in `morps/tests/library.rs`,
  which may name `morps_snark`.

*Measured* (`check-release`, one thread through
`proof_meter::single_threaded`, three runs each twice, load 35–50, `S₂`
over two distinct first proofs' files, seed `pinned(7)`): `Prover::new`
then `prove`, against `ProverSetup::of_family` (after `family_parts`) and
`ProverSetup::new`, then `prove_step_file`. Proof peak 16,384,623 B,
step peak 20,908,439 B and kept 3,692,225 B in all three; setup peak
4,485,211 / 4,680,235 / 4,485,163 B; prover CPU 0.207–0.255 s in all
three (noise); the proof files byte-identical.

### 4.4 The shared setup

`morps::Setup` (§2.5) is over
`morps_snark::recursion::setup::FamilySetup`, with `Setup::verifier` and
`KeyDir::from_files` (§2.4) ([`setup-memory.md`](setup-memory.md)). A
caller that pairs a validating prover with a verifier takes both from
one `Setup::checked`. `Prover::new` and `Prover::checked` are each a
`Setup`'s prover over a copy of the directory (a copy shares every file).
The figures are [`setup-memory.md`](setup-memory.md) §10's.

### 4.5 The synthetic family's tests

The class (c) tests of §3.4 are `morps-snark`'s, on the synthetic family
(`recursion::app::synthetic`, §3.5): the slow binary
`tests/synthetic_family.rs` (native verifier, verifier setup and decider
against each other, the two tamper sweeps, `check_zk` and the
hidden-degree bounds on `P`, the bounded accumulator, `Declared`, the
census lines, the family key and rows digests, a corrupted child, an `A`
in `P`'s slot, the rate sweep; at its one network parameter, a child
under another network refused, a proof decided at another network
refused, F9, and the zero placeholder's plan), and its memory budgets in
`tests/prover_memory.rs`'s one test, after `{A, P}`'s
(`synthetic_provers_are_within_their_memory_budgets`). Its fixture is
`tests/support/synthetic.rs`.

- **The generator's rows** are products of two-bit forms over the
  nodes' witness bits and *wide rows*, a `when_equal` of 128 link bits
  with the digest they copy, cycling over the links; each transition's
  count of wide rows is set so its slot's bit-form entries are within 1%
  of the modelled application's (`A` 1,435,679, `P` 33,572). A wide row
  repeats a link's check, so the rows are real constraints of the real
  sizes but not all distinct.
- **The family declares one network parameter** (`n_π = 1`,
  `FamilySpec::of_params`, [`network-parameters.md`](network-parameters.md)
  §2.1) and proves its history under `π_0 = 10,000`. Its rows read no
  parameter.
- **The synthetic history's steps are named**, and the tests and pins
  cite a step by its name.

### 4.6 The application surface

`morps::app` (`morps/src/app.rs`) wraps the transition and the rows
backend, so that an application states rows only through `Cs`, whose
every method keeps `Shape` and `Fill` in step:

- **`Transition`** is a newtype over the recursion's with no method;
  `Builder::transition` moves the recursion's transition into it and back
  around the application's function, and `Shape::new` is its one reader.
- **`Shape<'t, W>`** is a newtype over `cs::Shape` with `new` and `Cs`,
  each method forwarded (`#[inline]`).
- **`Bit`**, `cs::Shape`'s `Cs::Bit`, is an opaque newtype over `Lin` in
  `morps-snark/src/recursion/app/cs.rs`, with `Clone` and `Debug` only.
  It sits there, not in `morps`, because `Out`'s bits are private to that
  module: `Cs::{child_is, output}` take an `Out<Bit>`, which only the
  recursion's `Shape` can open. To pass a bit's form without a copy,
  `Transition::{equal, when_equal}` take iterators of `&Lin`.
- **`Fill`** is re-exported as it is: its bit is `bool`.

**The supported set** is all of `Cs`, `Preimage`, `Out::bits`,
`Field::new` and the gadgets; `Shape` implements all of `Cs`, since
`Preimage` and the gadgets call the rest. **Hidden:** `Lin`,
`preimage_bit`, `digest_bit`, `child_bit`,
`Transition::{and, zero, equal, when_equal, own_state_is, hashes}` and
`Lin::{xor, not}` through a bit. Twelve `compile_fail` doc-tests in
`morps::app`'s module docs refuse each (the route
`Shape::<()>::new(&mut *t).read(0, 0, 1)` then `t.zero(x)` among them),
each checked to fail for its own reason (no method, private field,
unresolved import), beside one doc-test that compiles and runs the
supported route; `cargo doc -p morps` lists no raw method on
`Transition`, `Shape` or `Bit`.

The wrappers run only where rows are stated (`Builder::transition`, an
application's definition and keygen's input), never while proving: a
step is filled by `Fill` and proved by `Prover`, neither of which
touches them.

---

## 5. Not checked

- **The raw rows API is unreachable from outside `morps`** by the
  compile-fail doc-tests of `morps::app` (§4.6); a dependency on
  `morps-snark` itself reaches it, as it reaches every internal item.
- **Keygen's determinism** across machines and toolchains (the search
  uses `f64` targets, `morps-pcs/src/shape.rs`) is not checked; at one
  machine it is reasoned.
- **The prover keys' sizes with applications**, and so the exact bytes a
  verifier-only directory saves, are not measured.
