//! **This crate's integration tests, as one binary** (`CONTRIBUTING.md`,
//! "Before opening a PR"): each file under `tests/` is a module here. A
//! targeted run filters on the file's name:
//!
//! ```text
//! cargo test --release -p morps-iop --test all select_chain::
//! cargo test --release -p morps-iop --test all wire_stability:: -- --nocapture
//! ```

#![allow(clippy::disallowed_methods, reason = "a test/example/bench crate: the truncating zip is allowed (clippy.toml)")]

mod artifact_kat;
mod chain_reduction;
#[allow(dead_code, reason = "shared by path: this crate calls part of `morps-core`'s source scan")]
#[path = "../../morps-core/tests/common/mod.rs"]
mod common;
mod degree_audit;
mod interp_differential;
mod keccak_map;
mod layer_reduction;
mod leaf_registry;
mod map_column_weight;
mod scratch;
mod select_chain;
mod statement;
mod support;
mod trace_determinism;
mod wire_stability;
mod witness_layer;
