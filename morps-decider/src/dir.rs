//! **A decider directory read from disk** (`docs/proof-format.md` §3.6,
//! `docs/family-key.md` §8): the crate's one IO. [`Dir::read`] loads a
//! directory's matrix files, family manifests and stored artifacts into
//! memory; [`MatrixStore::from_files`](morps_cart::store::MatrixStore::from_files) indexes the first and
//! [`crate::Decider::admit_dir`] admits the families, neither touching the
//! disk. Proofs are not read here: hand each
//! one's bytes to [`crate::Decider::decide`].

use std::path::{Path, PathBuf};

use morps_artifact::file::ARTIFACT_EXT;
use morps_cart::AlignedBytes;

use crate::error::{Error, Result};

/// **A directory's decider files**, in memory, each by its path, in path
/// order ([`morps_cart::list_dir`]): a duplicate matrix resolves to one file.
pub struct Dir {
    /// Its `.cart` files.
    pub carts: Vec<(PathBuf, AlignedBytes)>,
    /// Its `.morpsf` family manifests, each stored under its key.
    pub manifests: Vec<(PathBuf, Vec<u8>)>,
    /// Its `.morpsa` artifacts, each stored under its hash.
    pub artifacts: Vec<(PathBuf, Vec<u8>)>,
}

impl Dir {
    /// Read the `.cart`, `.morpsf` and `.morpsa` files directly inside `dir`.
    ///
    /// # Errors
    ///
    /// [`Error::Io`] if the directory or an entry of it does not list, or a
    /// file does not read.
    pub fn read(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let io = |path: &Path, e: std::io::Error| Error::Io { path: path.to_path_buf(), what: e.to_string() };
        let paths = morps_cart::list_dir(dir).map_err(|e| io(dir, e))?;
        let with_ext = |ext: &'static str| paths.iter().filter(move |p| p.extension().is_some_and(|x| x == ext));
        let carts = with_ext(morps_cart::FILE_EXT).map(|p| Ok((p.clone(), AlignedBytes::read_file(p).map_err(|e| io(p, e))?))).collect::<Result<_>>()?;
        let read = |ext: &'static str| with_ext(ext).map(|p| Ok((p.clone(), std::fs::read(p).map_err(|e| io(p, e))?))).collect::<Result<Vec<_>>>();
        Ok(Self { carts, manifests: read(morps_artifact::family::EXT)?, artifacts: read(ARTIFACT_EXT)? })
    }
}
