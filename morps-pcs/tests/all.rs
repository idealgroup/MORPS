//! **This crate's integration tests, as one binary** (`CONTRIBUTING.md`,
//! "Before opening a PR"): each file under `tests/` is a module here. A
//! targeted run filters on the file's name:
//!
//! ```text
//! cargo test --release -p morps-pcs --test all mode_stays_at_the_boundary::
//! ```

#![allow(clippy::disallowed_methods, reason = "a test/example/bench crate: the truncating zip is allowed (clippy.toml)")]

#[allow(dead_code, reason = "shared by path: this crate calls part of `morps-core`'s source scan")]
#[path = "../../morps-core/tests/common/mod.rs"]
mod common;
mod degree_audit;
mod mode_stays_at_the_boundary;
mod residual_port;
mod trace_determinism;
mod wire_stability;
