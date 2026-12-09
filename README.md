# MORPS

MORPS (Minimal Overhead Recursive Proof System) is a Rust workspace for a
proof system over F_{2^128}, built to be recursed cheaply: one field type,
one hash, and a verifier that is data.

- **Statement.** A Keccak-f[1600] GKR prover: the layered statement of
  [`docs/keccak-gkr.tex`](docs/keccak-gkr.tex) — one output layer, 23
  interior χ layers, one witness layer, 25 sumchecks chained through
  early-termination points — over the pattern-sumcheck trit engine, with a
  streaming inverse-permutation witness walk and a compressed transcript
  (sum recovery + Gruen eq-factor drop). SHA3 compatibility above the
  permutation is [`docs/hash-function.md`](docs/hash-function.md) §3; zero
  knowledge — one pad per sent element and a compiled verifier system — is
  [`docs/zk-pads.md`](docs/zk-pads.md), and the opening's own is
  [`docs/zk-lincheck.md`](docs/zk-lincheck.md).
- **Commitment.** A polynomial commitment exposed as a linear-query oracle
  (`morps-pcs`): one zk-Ligero protocol at two modes (`Pcs<Plain>` and
  `Pcs<Hiding>`) over the LCH additive-NTT code (`morps-ntt`). No backend
  type is in the API and there is no backend crate: Flock's NTT is
  vendored in `morps-ntt` and its field kernel in `morps-field`.
- **Hash.** One Keccak sponge (`morps-hash`) for the Fiat-Shamir transcript,
  the Merkle trees and proof-of-work, so a recursive verifier arithmetizes a
  single primitive; fresh-sponge digests are genuine SHA3-256
  ([`docs/hash-function.md`](docs/hash-function.md)).
- **Verifier as data.** The IOP verifier is recorded as a tape — the
  `MORPSA20` artifact, a proof's compiled verifier or a tape with no level
  part (`MORPSC20` for the clear mode;
  [`docs/verifier-artifact-format.md`](docs/verifier-artifact-format.md)) —
  whose matrix-context calls name fixed matrices by content hash in the
  CART file format ([`docs/cart-format.md`](docs/cart-format.md)). A generic
  decider (`morps-decider`) runs the tape with matrices read from disk; a
  Python interpreter ([`python/`](python/README.md)) reproduces it with
  stock SHA3.

## Build and test

Stable Rust, edition 2024; the version is pinned in `rust-toolchain.toml`
(1.98.1), so `cargo` installs it for you. The workspace uses no nightly
features. wasm is a compile target of the same crates, not a crate of its
own: an embedder links `morps`. The one exception is the bench's
browser page (`morps-bench/wasm`), a workspace of its own on a
pinned nightly, which nothing here depends on.

```bash
cargo build --release
cargo test  --workspace --release
```

Every crate is a default member, so bare `cargo build` / `cargo test` and
their `--workspace` forms cover the same set.

## Platform

The workspace targets aarch64 and checks on x86_64 (`cargo check
--workspace --all-targets --target x86_64-apple-darwin`):

- **The prover builds wherever the field has a portable path**: every
  aarch64 site in `morps-iop` (EOR3 trit leaf, quarter-fold, inverse
  walk, chi grid) carries a scalar fallback, and the library compiles for
  wasm (`wasm32-unknown-unknown`, plain and with `+simd128`; CONTRIBUTING.md,
  gate step 6). On aarch64 the NEON/PMULL paths
  need `aes`, which `aarch64-apple-darwin` enables by default; building
  with `-C target-feature=-aes` runs the portable kernels natively, which
  is how the wasm path is tested. That build still has NEON and the SHA3
  extension (EOR3), so it under-states wasm's cost for the byte-table and
  Keccak kernels and can mis-rank a change (it ranked a χ grid change
  that wasm measured slower). `-C target-feature=-aes,-sha3` is closer;
  only a measurement in the embedder's wasm build decides.
- **Everything compiles for x86_64**, benches and tests included. Only the
  field and NTT kernel tests *run* there (CONTRIBUTING.md, gate step 6).
- **Field kernels.** `morps-field` selects PMULL on `aarch64 + aes`,
  CLMUL on `x86_64 + pclmulqdq`, and a software multiply otherwise. The
  `x86_64-apple-darwin` baseline does not enable `pclmulqdq`, so pass
  `-C target-feature=+pclmulqdq` (or `-C target-cpu=native`) to get the
  fast kernel there. `morps_field::neon` (register-level kernels) and the
  NEON path of `morps_core::kernels` exist only on `aarch64 + aes`.
- **Endianness.** `morps-hash` is little-endian only (`compile_error!`
  otherwise: the sponge state is kept as Keccak lanes).
- On Apple Silicon no flags are needed: `aarch64-apple-darwin` enables
  `aes` and `sha3` by default.

## Crates

Thirteen workspace crates and the Python decider; each crate's file to
open first, its entry points and what never goes in it are
[`docs/code-map.md`](docs/code-map.md) §1, and the dependency edges
[`docs/module-hierarchy.md`](docs/module-hierarchy.md) §1.

## Bench

`morps-bench` times and meters a family through the public `morps` crate:
keygen, the prover's and the verifier's setup, `check`, `prove` and the
decider's verdict, at each thread count.

```text
cargo run --release -p morps-bench                              # every workload, 1 and all threads
cargo run --release -p morps-bench -- s2 --threads 1,2,4,8      # one workload, a thread sweep
cargo run --release -p morps-bench -- ap --stage keygen,prove   # chosen stages
cargo run --release -p morps-bench -- s2 --stage prove --phases # a proof by the prover's phases
cargo run --release -p morps-bench -- --format json             # every figure, for a script
```

- **Workloads** are families without an application, at the deployed
  search (100-bit): `s` (`S`, padded, arity 1), `s2` (`S₂`, padded,
  arity 2) and `ap` (`{A, P}`: `A` clear of arity 2 over `(A, P)`, `P`
  padded of arity 1 over `A`). Each proves a first proof over empty slots
  and a step over real children. An application's workloads are its own
  binary over `morps_bench::main`.
- **Stages** (`--stage`): `keygen`, `setup`, `check`, `prove`, `decide`;
  all but `keygen` by default. The key directory is kept in the system's
  temporary directory and re-keygen'd when the family's check refuses it.
- **A cell** is one stage at one thread count, in a process of its own.
  Each thing runs once cold under a counting allocator, then `--reps`
  times (default 3) uncounted. The table gives the median wall time of
  the uncounted runs and the cold run's peak heap above its own start;
  `--format detail` adds the cold and fastest runs, CPU time and what a
  run keeps. What a stage needs first (the setup before a proof) runs in
  the same process before it and is not counted.
- **`--phases`** adds each cold run's phases by the prover's
  `morps_core::probe` marks. Its timed runs carry the marks' handler.
- **`--pin fastest`** (Linux, Android) pins a cell's thread `i` to the
  `i`-th fastest core by its top frequency, the first thread the one that
  runs a proof's serial work; `--pin 7,6,5,4` names the cores. With more
  threads than cores listed the list repeats. On a phone of mixed cores
  an unpinned thread may run on a slow one.
- **`--task-ns N`** sets the least single-thread work a parallel region's
  task is cut to, in place of the build's (`morps_field::par::TASK_NS`), to find where threads pay on a machine. It reaches only the
  regions cut by that rule, about a third of the prover's parallel sites;
  the rest split by their own rules. The report says both.
- **Conditions.** The report prints the machine's load; compare runs at a
  low one, and CPU time rather than wall time on a shared machine. The
  allocator is `dlmalloc` and the build has `morps-core`'s `testing`
  feature, as the other measurement binaries do.
- **In a browser**: [`morps-bench/wasm`](morps-bench/wasm/README.md) is
  the same bench as a page, in threaded wasm: the same workloads, stages
  and report from the same arguments, a cell in a Web Worker of its own.
  It reads the key directories the command keeps, and has wall time only.

## Reading order

Code: `morps-core/src/lib.rs` → `morps-artifact` → `morps-decider` →
`morps-sumcheck` → `morps-pcs` → `morps-iop` → `morps-snark`. Tests and benches carry `//!` headers citing the spec
section they pin; [`morps-iop/README.md`](morps-iop/README.md) lists
the benches and their knobs.

Docs: [`docs/README.md`](docs/README.md) holds the index and the reading
order.

## Python

[`python/morpsa`](python/README.md) is a conforming foreign interpreter of
the verifier artifact: it decodes `MORPSA20` and `MORPSC20`, runs the tape, and
computes every challenge with stock `hashlib` SHA3-256 (optionally the
field multiply with the `galois` package too), so a verdict can be
reproduced with no crypto from this repository. `cargo run -p
morps-snark --example emit_fixtures --release` then `python3 -m morpsa.run_fixtures` is
the differential test against the Rust interpreter.

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md): worktrees, staging by path,
documentation conventions, the rustdoc gate, and commit-message style.

## License

MIT; see [`LICENSE`](LICENSE). Vendored files keep their upstream notices:
`morps-ntt` and the field kernel in `morps-field` are Apache-2.0 OR MIT,
as their headers say.
