//! **This crate's integration tests, as one binary** (`CONTRIBUTING.md`,
//! "Before opening a PR"): each file under `tests/` is a module here. A
//! targeted run filters on the file's name:
//!
//! ```text
//! cargo test --release -p morps-decider --test all artifact_tape::
//! ```

#![allow(clippy::disallowed_methods, reason = "a test/example/bench crate: the truncating zip is allowed (clippy.toml)")]

mod artifact_tape;
mod end_to_end;
mod linear_map;
mod placement;
#[path = "../../morps-iop/tests/scratch.rs"]
mod scratch;
mod sparse_mle;
mod store;
mod support;
