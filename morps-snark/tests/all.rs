//! **This crate's integration tests, as one binary** (`CONTRIBUTING.md`,
//! "Before opening a PR"): each file under `tests/` is a module here. A
//! targeted run filters on the file's name:
//!
//! ```text
//! cargo test --release -p morps-snark --test all wire_stability::
//! ```
//!
//! `scratch.rs` and `support.rs` are `morps-iop`'s test helpers, shared by
//! path; `workload.rs` builds the deployed workload once for every file.
//!
//! **Two binaries stay apart** (declared in `Cargo.toml`) because they
//! measure the process: `fixed_point.rs` (a counting global allocator,
//! process CPU time, the global permutation counter and the phase handler,
//! each of which other tests would disturb) and `prover_memory.rs` (the
//! prover's peak heap under a counting allocator).

#![allow(clippy::disallowed_methods, reason = "a test/example/bench crate: the truncating zip is allowed (clippy.toml)")]

mod app;
mod aux_witness;
mod cart_slice_path;
#[allow(dead_code, reason = "shared by path: the census line is `fixed_point.rs`'s and `synthetic_family.rs`'s")]
#[path = "support/chain_file.rs"]
mod chain_file;
mod dense_packing;
mod deployed_rate;
#[path = "support/keygen.rs"]
mod keygen;
mod merkle_matrices;
mod opening_layout;
mod sc_consumer;
mod sc_file;
#[path = "../../morps-iop/tests/scratch.rs"]
mod scratch;
mod selector_cart;
mod selector_statement;
#[allow(dead_code, reason = "shared by path: this crate calls part of `morps-iop`'s test support")]
#[path = "../../morps-iop/tests/support.rs"]
mod support;
mod system_compile;
mod tag_registry;
mod two_to_one;
mod wire_stability;
mod workload;
