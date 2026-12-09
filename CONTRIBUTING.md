# Contributing

The rules are in [`AGENTS.md`](AGENTS.md), and where things are is in
[`docs/code-map.md`](docs/code-map.md). This file is the mechanics. How a
cleanup pass runs is in [`docs/refactoring.md`](docs/refactoring.md).

## Branches

- **One branch per task,** with PRs to `main`. A stacked PR branches off
  an open PR and merges after it.
- **Parallel work runs in git worktrees.** Agent worktrees live under
  `.claude/worktrees/`.
- **Never `git add -A` or `git add .`.** Stage by path: other tasks share
  the repository.

## Code conventions

- **Formatting is rustfmt's,** with `rustfmt.toml` (width 160, `Max`
  heuristics). Run `cargo fmt --all` before committing.

- **Handles and tags.**
  - Protocol code takes `morps_core::channel::Prover<S>` or `Verifier<D>`,
    never a bare `&mut Transcript`.
  - A message kind is a `Tag` declared with `message!` beside its protocol.
  - `morps-core/tests/no_bare_transcript.rs` lists the files allowed a bare
    transcript (`docs/transcript.md` §4, §6).
- **Fixed values.**
  - A verifier's values are `sym::Fixed`, and the handle is the only way
    in: the public item through `key()`/`state()`, a shape or program
    constant through `constant` (`docs/transcript.md` §4.1).
  - `morps-core/tests/constant_sites.rs` lists every constant site.
  - Tests use `assume_fixed`.
- **`zip_eq`, never a truncating zip.**
  - `clippy.toml` disallows std's and rayon's `zip` in library code, code
    behind `feature = "testing"` included.
  - Use `morps_field::ZipEq`: `.zip_eq` for exact-size iterators,
    `.zip_eq_lazy` for any iterators, and rayon's `.zip_eq`.
  - A pairing meant to stop early slices the longer side, or carries a
    local `#[allow(clippy::disallowed_methods)]` with its reason.
  - Test, example and bench crates allow `zip` at their root.

## Documentation conventions

- **Every `docs/*.md` has a `**Status:**` line** of a role listed in
  [`docs/README.md`](docs/README.md), which also indexes the docs.
- **A fact lives in one place,** and every other mention links to it.
- **Wire tables are source of truth in code:**
  - message tags in `morps_core::channel::Tag`;
  - leaf ids in each crate's `leaf` module;
  - CART names in each crate's `cart` module.

  For the two wire formats (`docs/verifier-artifact-format.md`,
  `docs/cart-format.md`), the document wins over the code.
- **Work state** (open items, "done" marks) goes in issues or a dated
  table, not in a spec.
- **History stays out of comments;** `git blame` owns it.
- **Math** goes in `$$ … $$` display blocks.

## Before opening a PR

- **Toolchain:** edition 2024. `rust-toolchain.toml` pins 1.98.1, because
  clippy's and rustfmt's output depend on it.
- **Profiles.**
  - Iterate with `--profile check-release`. It is release with incremental
    codegen, so a `morps-core` edit rebuilds in about 12 s instead of 50.
  - `--profile check-asserts` adds debug assertions and overflow checks.
  - Keep `--release` for timing benches and the gate.
- **The fast tier**, after every change:

  ```bash
  cargo test --workspace --profile check-release --lib --tests
  ```

- **Narrow first.** `cargo check -p <crate>`, then `cargo test -p <crate>`
  on the lowest crate you changed. Each crate's integration tests are one
  binary, `tests/all.rs` (`morps-hash`'s `permutation_counts` is a
  binary of its own), so filter by module:

  ```bash
  cargo test --profile check-release -p morps-snark --test all selector_statement::
  ```

  A new test file needs a `mod` line in `tests/all.rs`.
- **The slow binaries** are `test = false`, so only a `--test` that names
  them runs them:
  `morps-snark`'s `fixed_point`, `prover_memory` and `synthetic_family`
  (the proof system on a family of an application's shape).

  They measure the process, so they run alone. The `prover_memory`
  binaries hold the prover's heap to recorded budgets
  ([`docs/prover-cost.md`](docs/prover-cost.md) §8). A record moves only
  with the phase that moved, and the reason why.
- **Measurement tests** are `#[ignore = "measurement"]`. Run them by name
  with `--ignored`.
- **The full tier**, before a PR:

  ```bash
  cargo test --workspace --profile check-release --lib --tests
  cargo test -p morps-snark --profile check-release --test fixed_point --test prover_memory --test synthetic_family
  cargo test --workspace --profile check-release --doc
  RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --workspace
  ```

## Pins

- **Byte pins are `expect!` literals.** A deliberate change re-pins all of
  them in place:

  ```bash
  UPDATE_EXPECT=1 cargo test --workspace --profile check-release --lib --tests
  UPDATE_EXPECT=1 cargo test -p morps-snark --profile check-release --test fixed_point
  ```

  Every literal in the diff is a moved pin. The commit says which pins
  moved and why. `.cargo/config.toml` points expect-test at each
  checkout's own root, so a worktree rewrites its own files.
- **Some copies are edited by hand:**
  - `python/morpsa/run_fixtures.py` and `test_decider.py` (each its own `PROOF_FILE_KATS`, `ARTIFACT_KATS`);
  - `morps_iop::keccak::cart::KECCAK_M_HASH`.

## Negative tests: the tamper harness

A protocol's soundness tests run `morps_core::testing::tamper` (feature
`testing`):

```rust
use morps_core::testing::tamper::{lie_sweep, record, sweep, Cells, Plan};
let (log, rec) = record(|| prove_it());
sweep("it wire", &log, &Cells::sent(&rec, 0), Plan::Full, |b| verify_it(b)).assert_sound();
lie_sweep("it lies", Plan::Full, &[], || prove_it(), |p| verify_it(p)).assert_sound();
```

- **`sweep`** flips every bit of the proof and cuts and extends the stream.
  It requires an `Err`; a panic is a finding.
- **`lie_sweep`** moves message `k` as it is sent, keeps every later message
  honest, and requires a refusal and a moved next challenge.
- **The verify closure is the whole verdict:** the walk, `finish`, and
  every claim handed on, discharged.
- **Files and trailers:** sweep these with
  `morps_pcs::testing::tamper::{proof_file, file_sweep}`.
- **Plans.**
  - `Plan::Full` for small proofs, in the fast tier.
  - `Plan::Sample` where a verification costs milliseconds, with the heavy
    sweeps in the slow binaries.
  - A group the sweep never tried fails the sweep.
- **`free`** names what a lie may pass: a nonce at a zero grind, or a cap
  entry.
- **`dishonest` scopes.** A lie runs inside a `morps_core::honesty::dishonest`
  scope, where `honest_assert!` stands down. Any test that proves a false
  statement on purpose uses the same scope. The scope is thread-local, so
  read `honesty::honest()` on the driving thread before entering rayon.

## The gate

The gate runs locally on Apple Silicon before a merge. Its steps are in
`.github/workflows/ci.yml`, which is run by hand.

0. **Formatting and the docs guard:** `cargo fmt --all -- --check`
   (`rustfmt.toml`), then `python3 scripts/docs-guard.py`: every relative
   link resolves, every backticked workspace path exists, and every format
   magic a doc or comment names is the code's.
1. **Release, all tests:**
   - `cargo test --workspace --release --lib --tests`;
   - the slow binaries (`-p morps-snark --test fixed_point
     --test prover_memory --test synthetic_family`);
   - `--doc`.
2. **The same three under `--profile check-asserts`.**
3. **Rustdoc:** every rustdoc warning is denied, a public item without
   docs among them (`missing_docs`, a workspace lint in `Cargo.toml`, which
   step 5's clippy denies too).
4. **The Python differential** (`python/README.md`): run
   `cargo run -p morps-snark --example emit_fixtures --release`, then, in
   `python/`, `python3 -m morpsa.test_kats` and
   `python3 -m morpsa.run_fixtures`.
5. **Clippy, no warnings:** `cargo clippy --workspace --all-targets -- -D warnings`,
   and the same over the slow binaries (`ci.yml` step 5). A lint that must
   stay quiet at one site carries a local `#[allow(..., reason = "...")]`.
6. **Other targets:**
   - `cargo build --release --target wasm32-unknown-unknown -p morps`,
     then the same with `RUSTFLAGS="-C target-feature=+simd128"`: the
     libraries an embedder links, compiled for wasm32 with the portable
     and the vector kernels. It needs the target
     (`rustup target add wasm32-unknown-unknown`). It compiles the
     `simd128` kernels but does not run them: their tests
     (`all_vector_variants_agree` in `morps-field`, the byte tables' in
     `morps-core`) run only under a wasm32 test runner, such as
     `wasm32-wasip1` and `wasmtime`, which the gate does not carry;
   - `RUSTFLAGS="-C target-feature=+pclmulqdq" cargo test --release --target x86_64-apple-darwin -p morps-field -p morps-ntt --lib`:
     the field's CLMUL and the NTT's x86_64 and portable kernels, which
     the aarch64 steps never run. Locally it needs Rosetta 2
     (`softwareupdate --install-rosetta`); `ci.yml` runs it on an Intel
     runner.

## Commit messages

A lowercase prefix, a colon, and one lowercase clause saying what the
change *is*. The prefix is a change type (`feat`, `refactor`, `fix`,
`perf`, `test`, `docs`, `chore`) or the area touched (`decider`, `pcs`,
`keccak`, `cart`, `artifact`):

```
decider: run an artifact with its matrices read from disk
```
