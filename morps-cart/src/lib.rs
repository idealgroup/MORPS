//! Reader and writer for the CART matrix artifact format.
//!
//! A CART artifact describes a set of **matrices** over `F_{2^128}` and
//! nothing else: no witness, no circuit, no protocol. A prover writes one to
//! say what its fixed matrices *are*; a verifier, a decider or a recursion
//! statement reads it and applies them without per-matrix code. The format
//! is `docs/cart-format.md`, which is normative: where it says `[pin]`, the
//! writer and the loader here are two sides of one contract, held together
//! by the round-trip and differential tests.
//!
//! ```
//! use morps_cart::{AlignedBytes, Artifact, Builder, NttDomain};
//!
//! let mut b = Builder::new();
//! // 2^15 codeword positions by 2^11 message coefficients, one lane.
//! let code = b.space("codeword", &[("position", 15)])?;
//! let msg = b.space("message", &[("coefficient", 11)])?;
//! let ntt = b.ntt(11, 15, NttDomain::Subspace)?;
//! b.matrix("enc.encode", code, msg, &[], ntt)?;
//!
//! let bytes = AlignedBytes::from_slice(&b.build());
//! let artifact = Artifact::parse(&bytes)?;
//! assert_eq!(artifact.matrices.len(), 1);
//! # Ok::<(), morps_cart::Error>(())
//! ```

#![cfg_attr(test, allow(clippy::disallowed_methods, reason = "unit tests may zip unequal lengths; library code may not (clippy.toml)"))]

pub mod affine;
pub mod builtin;
pub mod canon;
pub mod error;
pub mod factored;
pub mod format;
pub mod matrix;
mod node;
pub mod ntt;
pub mod store;

pub use canon::{CANON_VERSION, HASH_DOMAIN};
pub use error::{Error, Result};
pub use factored::{Factor, Factored};
pub use format::read::{Artifact, CartFile, file_digest};
pub use format::write::{Builder, MatrixId, NodeId, NttDomain, Repl, SpaceId};
pub use matrix::{AffineMle, BitLayout, LocalSum, Matrix, Run, content_hash_of};
pub use node::Csr;
pub use ntt::AdditiveNtt;

/// The extension of a CART file on disk (`docs/cart-format.md`).
pub const FILE_EXT: &str = "cart";

use std::ops::Deref;
use std::path::{Path, PathBuf};

/// **The paths directly inside `dir`**, in path order; an entry that fails
/// to list is an error, never skipped (`docs/proof-format.md` §3.6).
pub fn list_dir(dir: &Path) -> std::io::Result<std::collections::BTreeSet<PathBuf>> {
    std::fs::read_dir(dir)?.map(|e| Ok(e?.path())).collect()
}

/// A 16-byte-aligned byte buffer.
///
/// Section payloads are 16-byte aligned within the file so the `u128` pool can
/// be viewed without copying, but that only helps if the file's own base
/// address is aligned too — and `std::fs::read` gives no such guarantee.
/// Backing the buffer with a `Vec<u128>` does.
pub struct AlignedBytes {
    words: Vec<u128>,
    len: usize,
}

impl AlignedBytes {
    /// Copy `bytes` into aligned storage (one copy; the parse that follows
    /// is zero-copy).
    pub fn from_slice(bytes: &[u8]) -> Self {
        let mut words = vec![0u128; bytes.len().div_ceil(16)];
        // SAFETY: `words` owns at least `bytes.len()` bytes of initialized
        // storage, and `u128` accepts any bit pattern.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), words.as_mut_ptr().cast::<u8>(), bytes.len());
        }
        Self { words, len: bytes.len() }
    }

    /// Read a whole file into aligned storage — the way to load an artifact
    /// from disk, since `std::fs::read` makes no alignment promise. See the
    /// example on [`Artifact::parse`].
    pub fn read_file(path: impl AsRef<Path>) -> std::io::Result<Self> {
        Ok(Self::from_slice(&std::fs::read(path)?))
    }
}

/// Equal as bytes.
impl PartialEq for AlignedBytes {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl Eq for AlignedBytes {}

/// Its length, never its contents.
impl std::fmt::Debug for AlignedBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "AlignedBytes({} B)", self.len)
    }
}

impl Deref for AlignedBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        // SAFETY: `words` is at least `len` bytes and `u8` has no alignment or
        // validity requirements.
        unsafe { core::slice::from_raw_parts(self.words.as_ptr().cast::<u8>(), self.len) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_buffer_is_aligned_and_exact() {
        for len in [0usize, 1, 15, 16, 17, 1000] {
            let src: Vec<u8> = (0..len).map(|i| i as u8).collect();
            let a = AlignedBytes::from_slice(&src);
            assert_eq!(&*a, &src[..]);
            assert_eq!(a.as_ptr().addr() % 16, 0);
        }
    }
}
