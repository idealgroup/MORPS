//! **This crate's integration tests, as one binary** (`CONTRIBUTING.md`,
//! "Before opening a PR"): each file under `tests/` is a module here. A
//! targeted run filters on the file's name:
//!
//! ```text
//! cargo test --release -p morps-cart --test all rejects::
//! ```

#![allow(clippy::disallowed_methods, reason = "a test/example/bench crate: the truncating zip is allowed (clippy.toml)")]

mod affine;
mod canonical;
mod digest;
mod file_io;
mod frobenius;
mod kinds;
mod rejects;
#[path = "../../morps-iop/tests/scratch.rs"]
mod scratch;
mod slice_path;
mod support;
