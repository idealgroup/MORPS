# morps-iop

The IOP layer. `keccak`: the Keccak-f[1600] GKR prover, the layered
statement of [`docs/keccak-gkr.tex`](../docs/keccak-gkr.tex) — one output
layer, 23 interior χ layers, one witness layer, 25 sumchecks chained
through early-termination points — over the pattern-sumcheck trit engine,
with layer tables stepped backward by the inverse permutation and a
compressed transcript (sum-recovery + Gruen eq-factor drop), and its
selector statement. `lookup_encode`: the proof-side engines for the
artifact's opening tables (the query check, the column fold, the Merkle
steering). No PCS is named here: a statement is handed the region
its witness sits in. On the one `F128` type the whole stack shares.

**Platform**: every aarch64-gated site here (EOR3 trit leaf,
quarter-fold, inverse walk, the fused chi-grid pass) has a scalar path,
so the crate builds off aarch64 too (`cargo check -p morps-iop
--target x86_64-apple-darwin` passes) and runs in wasm; see the root
[`README.md`](../README.md) for field-kernel selection per target. On
Apple Silicon no flags are needed (`aarch64-apple-darwin` enables the
`sha3`/`aes` target features by default).

## Build and test

From the workspace root (the tiers are in
[`CONTRIBUTING.md`](../CONTRIBUTING.md), "Before opening a PR"):

```bash
cargo build --release -p morps-iop
cargo test -p morps-iop --profile check-release --lib --tests
```

## Benches

The measurement programs live in `benches/` as plain mains
(`harness = false`, no criterion: multi-second cells with custom tables,
phase meters and peak-alloc columns), configured by environment
variables. Witness generation and the statement-side output claim are
outside every timed region. The deployed proof and the fixed point's
levels are measured by `morps-snark`'s `examples/mem_phases`.

The `[[bench]]` entries, with the knobs each file reads:

| program | what it measures | knobs |
|---|---|---|
| `benches/layer_bench` | one interior b_H-first layer sumcheck, phase meters | `NU` `ELL` `RUNS` `CHECK` |
| `benches/field_bench` | kernel selection for `F128`: library `Mul` / `F256Unreduced` MAC, `*` / `Acc256`, every aarch64 kernel variant; latency, throughput, dot-product MAC | — |

Examples (`cargo run --release -p morps-iop --example <name>`):

| program | purpose | knobs |
|---|---|---|
| `examples/emit_matrices` | write the CART matrices a recursive verifier of one L0 opening needs, as files `morps_cart::store::MatrixStore` reads, and print their content hashes | argument `[outdir]`, default `artifacts/` |

In `morps-snark` (`cargo run --release -p morps-snark --example <name>`):

| program | purpose | knobs |
|---|---|---|
| `examples/mem_phases` | lives in `morps-snark`: the scoreboard (`score`) and the per-phase modes; its `//!` header is the one list of modes and env vars | — |
| `examples/emit_fixtures` | write `python/fixtures/fixtures.json` — field KATs, the level-lincheck artifact, per-case proof read-streams with the Rust verdict — for the Python differential ([`python/README.md`](../python/README.md)) | — |

Run any bench with `cargo bench -p morps-iop --bench <name>`
(a bare `cargo bench -p morps-iop` runs them all back to back —
usually not what you want). Knob meanings: `NU` = log2 batch size (2^NU
permutations), `MS`/`RS` = space-separated lists, `ELL` = trit-phase
depth, `RUNS` = best-of-n, `REPS` = repeats averaged, `CHECK=1` = verify
after proving, `GRIND` = proof-of-work bits, `TARGET` = security target
in bits. Single-threaded numbers: prefix `RAYON_NUM_THREADS=1`.
