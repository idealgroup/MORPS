# morps

MORPS as a plain Rust library: an application declares a family of
recursive proofs, keygens its key directory, proves each role's steps
and decides any role's proofs, over bytes. An application depends on
this crate alone ([`docs/public-api.md`](../docs/public-api.md)).
The library is thin: each function is a call of
`morps_snark::recursion::{finder, cache, setup}` or of the decider
(`morps_decider`), with no protocol code here. It reads no
file, environment, clock or randomness, so it compiles for wasm32 as it
is: wasm is a target of this crate, with no JavaScript in MORPS.

## API

```text
app::{Builder, Rows, Step, Cs, Shape, Fill, …}       an application's transitions and rows
Family::new(label).params(n).role::<K, M>(groups, rows, search) -> Result<Family, Error>
Family::keygen(&mut self) -> Result<KeyDir, Error>
Family::check(&mut self, &KeyDir) -> Result<bool, Error>
KeyDir::{decode, from_files, encode, family_key, for_verifier}
Setup::{new, checked}(KeyDir, label) -> Result<Setup, Error>
Setup::{key, prover::<K, M>(role, &Params), verifier(&Params)}
Params::{new(words), words}                            a network's parameters, n words
Prover::<K, M>::{new, checked}(&KeyDir, role, label, &Params) -> Result<…, Error>
Prover::{key, proves, check(children, &Step), prove(children, &Step, ProverSeed)}
Verifier::new(&KeyDir, label, &Params) -> Result<Verifier, Error>
Verifier::{key, params, verify(proof, role, &state)} -> Result<(), Error>
testing::{holds, fill_selector, Unproved, Forged, Prover::{unproved, forge}}   (feature "testing")
```

```rust,ignore
use morps::{Clear, Family, Group, Pads, Params, Prover, RoleId, Search, Setup};

const A: RoleId = RoleId(0);
const P: RoleId = RoleId(1);
let (a, p) = (Group { role: A, arity: 1 }, Group { role: P, arity: 1 });
let mut family = Family::new(b"my-app")
    .role::<2, Clear>(&[a, p], Some(&account_rows), Search::deployed())?
    .role::<1, Pads>(&[a], None, Search::deployed())?;
let keys = family.keygen()?; // ship keys.encode(); a receiver KeyDir::decode()s it

// One setup a process: every role's objects once, each prover and the
// verifier a view of it (docs/setup-memory.md).
let setup = Setup::new(keys, b"my-app")?;
let net = Params::default(); // a family of no network parameter
let prover: Prover<2, Clear> = setup.prover(A, &net)?;
let prepare: Prover<1, Pads> = setup.prover(P, &net)?;
prover.check([Some(&account), None], &step)?; // the step judged first
let proof = prover.prove([Some(&account), None], &step, seed)?;
setup.verifier(&net)?.verify(&proof, A, &step.state)?;
```

- **A family** is a label and its roles, role `r` the `r`-th declared.
  A role's arity `K` and mode `M` (`Pads`, zero knowledge, or `Clear`)
  are types; its groups name the roles of its children, their arities
  summing to `K`. The label is the family's.
- **The key directory** (`KeyDir`) is the manifest, each role's artifact,
  the CART files they name and each role's prover key, one string of
  bytes on the wire (`MORPSD01`, `docs/proof-format.md` §3.7). Keygen is
  a function of the MORPS revision, the declaration and the rows: nothing
  is drawn. Caching it is the caller's: read the stored bytes,
  `Family::check` them, keygen on a refusal. A verifier needs the
  directory without the prover keys (`for_verifier`). `from_files` takes
  the files one at a time, for a caller that stores them apart.
- **A setup** (`Setup`) is the family's, built once a process from the
  directory it takes: `new` trusts it (one `check` or keygen accepted),
  `checked` validates it. Each `prover::<K, M>(role)` is a view of it, its
  role's side built on the first call; `verifier()` decides over its
  files. A clone shares it, and its provers and verifier outlive it.
  `Prover::new` is a setup's prover, for a process that proves one role.
- **A proof** is its `MORPSP01` file. A child is a proof file of its
  slot's group's role, or `None` for an empty slot, which the setup fills
  with the group's dummy; the dummy is never the caller's.
- **A step** (`app::Step`) is the proof's 32-byte state and one 128-byte
  payload per application hash, filled by the application's transitions
  (`app::Fill`); `Step::{encode, decode}` are its bytes.
- **`check` judges, `prove` trusts.** `check` parses each child's file at
  its slot's role's shape, checks its header against the key and the
  label, reloads it, then checks the step's transition at the children's
  states, in every build. `prove` parses and reloads the children but
  takes the step as valid: without debug assertions a false
  step makes a proof no verifier accepts. A caller that wants a false
  step refused calls `check` first. Neither decides a child: a caller
  that does not trust a child's file verifies it first.
- **Randomness** is the caller's: `prove` takes a `ProverSeed`, which a
  harness draws per proof from the OS and a test pins.
- **A refusal** is one `Error`: `Key`, `Keygen`, `Child { slot }`, `Step`,
  `Proof`, `Role`, `Header`, `Rejected { at }`. Bytes from a caller never
  panic.

## Verdict

The verdict is the decider's (`Decider::decide`): the family admitted
once from the directory (each role held to the family and to the
deployed security target), then per proof the header's role, label and
state, the family key, the role's tape over the stream with every call
answered from the CART files, the opening's row half and its query half.
Its `Ok` is the whole verdict (`docs/public-api.md` §2.6,
`docs/accumulation-soundness.md` §1.5). The native verifier
(`VerifierSetup::verify`) and the accumulator stay MORPS's.

## Test

```bash
cargo test --profile check-release -p morps --features testing
```

`tests/app.rs` defines an application, keygens its family `{A, P}`,
proves a chain by role and decides it, and refuses lying steps, wrong
roles' children and forged proofs, through `morps` alone.
`tests/library.rs` proves and decides `S₂`, a family of one role,
refuses corrupted directories, children, proofs and steps, and checks
that the public prover writes the internal setup's bytes.
