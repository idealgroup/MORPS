//! **This crate's integration tests, as one binary** (`CONTRIBUTING.md`,
//! "Before opening a PR"): each file under `tests/` is a module here. A
//! targeted run filters on the file's name:
//!
//! ```text
//! cargo test --release -p morps-core --test all constant_sites::
//! ```

#![allow(clippy::disallowed_methods, reason = "a test/example/bench crate: the truncating zip is allowed (clippy.toml)")]

mod common;
mod constant_sites;
mod no_bare_transcript;
