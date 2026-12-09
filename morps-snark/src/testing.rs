//! The driver's test harnesses: a level proved, written to disk and read
//! back ([`on_disk`]), the admission sweep over its artifact
//! ([`admission`]), a live child opening as a parent reads it
//! ([`opening`]), and the family `{A, P}`'s chain ([`family`]). Never
//! protocol code.

pub mod admission;
pub mod family;
pub mod on_disk;
pub mod opening;
