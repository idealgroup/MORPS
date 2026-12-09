# morps-bench/wasm

[`morps-bench`](../../README.md#bench) as a browser page, in threaded
wasm: the same workloads, stages, arguments and report. It is a bench, not an API: it
exports no prover or verifier, and an embedder calls the library `morps`.
`src/lib.rs` is three wasm-bindgen functions over
`morps_bench::page`; `www/` is the page and its worker.

## Build and run

Outside the root workspace, on its own nightly (`rust-toolchain.toml`):
threads need the standard library rebuilt with `+atomics`
(`-Z build-std`), which only nightly does. `.cargo/config.toml` carries
the target, the flags and `build-std`, so a plain `cargo build` here is
the threaded wasm build.

```bash
cargo install wasm-bindgen-cli --version 0.2.129 --locked
```

```bash
morps-bench/wasm/build.sh
```

The page reads the key directories the command keeps, so run the command
once for each workload the page is to run (any stage does):

```bash
cargo run --release -p morps-bench -- s2 --stage setup --reps 1
```

```bash
python3 morps-bench/wasm/serve.py 8766
```

Then open `http://localhost:8766/index.html?args=s2 --threads 1,2,4`.
`args` is the command's command line (`--help` for it); the default
thread counts are 1 and `navigator.hardwareConcurrency`.

## What differs from the command

- **A cell is a Web Worker** with a module of its own, where the command
  has a process: each stage at each thread count starts with fresh
  memory. The page prints each cell's linear memory at its end, which
  wasm never gives back; the report's MiB are the counted heap, as the
  command's.
- **Wall time only.** A page has no CPU time or load figure; the CPU
  columns of `--format detail` are zero.
- **The software field.** wasm has no carry-less multiply, so the field
  product is the `simd128` one and the times are several times the native
  ones.
- **Keys are fetched**, not generated: `serve.py` serves the command's
  kept directories under `keys/`. The `keygen` stage still times keygen
  in the page.

## What a page needs to run it

- **Cross-origin isolation.** The page must be served with
  `Cross-Origin-Opener-Policy: same-origin` and
  `Cross-Origin-Embedder-Policy: require-corp`, or the browser withholds
  `SharedArrayBuffer` and the pool cannot start (`serve.py` sends both).
- **A worker, not the main thread.** The pool's threads block in
  `Atomics.wait`, which the main thread may not; the main thread only
  lists the cells and writes the report.
- **The bundler-style import.** `wasm-bindgen-rayon`'s worker helper
  imports the package directory; without a bundler, `serve.py` answers
  that URL with the entry module.
- **A modest memory maximum.** The module declares 1 GiB of shared memory
  (`--max-memory`): the prover peaks in tens of MiB, and iOS refuses to
  reserve 4 GiB.

## Not checked

The gate does not build this crate (it needs nightly); it runs
`morps_bench::page` natively (`the_page_measures_a_cell_and_reports_it`).
It has been run in Chromium only.
