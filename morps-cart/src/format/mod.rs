//! The on-disk format: records, writer, reader, validation.
//!
//! [`types`] is the single source of truth for the bytes — section tags,
//! discriminants, `repr(C)` record layouts — and everything else is a view
//! of it. [`mod@write`] is the builder: it interns shared values, flattens the
//! nested description a caller gives it into the pooled ranges the format
//! stores, and applies the loader's rules early (the same functions, from
//! [`validate`]) so a rejection can name the matrix being described. [`read`] parses zero-copy — every field of
//! [`read::Artifact`] borrows the buffer — doing structural work only, and
//! hands off to [`validate`] for every cross-pool rule (ids in range,
//! bounds, permutations, coverage), because each of those corruptions
//! would otherwise decode into a *plausible* matrix rather than fail.
//! Canonical bytes and the content hash live outside this module, in
//! [`crate::canon`], since identity is a property of a matrix and not of
//! the file that carries it.

pub mod read;
pub mod types;
pub mod validate;
pub mod write;
