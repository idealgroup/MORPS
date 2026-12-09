//! **A store of CART files by matrix content hash**: what resolves a
//! verifier artifact's matrix table to matrices
//! (`docs/verifier-artifact-format.md` §6: an interpreter "resolves each
//! entry against a local store and MUST verify the blob's hash before
//! use"), for the decider and for the setups that reload a key directory.
//!
//! A file holds many matrices while a table entry names one, so the index
//! is by per-matrix content hash. A file is parsed, which validates it, and
//! each matrix's hash is recomputed from the parsed form, so an entry only
//! resolves to a matrix that hashes to it. A file whose name is a digest is
//! checked against it first, on the raw bytes (`docs/cart-format.md` §8);
//! any other name states no digest. A file a holder vouches for (a prover
//! key, [`MatrixStore::add_held`]) is framed, not validated nor hashed.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::{AlignedBytes, CartFile, file_digest};

/// Why a store refuses a file or a lookup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StoreError {
    /// The file does not parse or validate.
    BadFile {
        /// The file.
        path: PathBuf,
        /// Why.
        err: crate::Error,
    },
    /// The file's name is a digest its bytes do not hash to.
    MisnamedFile {
        /// The file.
        path: PathBuf,
        /// The digest its name states.
        expected: [u8; 32],
        /// What its bytes hash to.
        found: [u8; 32],
    },
    /// The file's bytes are an indexed file's.
    DuplicateFile {
        /// The file.
        path: PathBuf,
        /// The file indexed first.
        first: PathBuf,
    },
    /// No indexed matrix has this content hash.
    UnknownMatrix([u8; 32]),
}

/// §8's check on the raw bytes, where a file's name states its digest: a
/// stem of 64 hex digits must be the file's SHA3-256, in either case.
fn check_name(path: &Path, digest: &[u8; 32]) -> Result<(), StoreError> {
    let stem = path.file_stem().and_then(|s| s.to_str()).filter(|s| s.len() == 64);
    match stem.and_then(morps_field::hex::decode) {
        Some(named) if named != digest => {
            Err(StoreError::MisnamedFile { path: path.to_path_buf(), expected: named.try_into().expect("32 bytes"), found: *digest })
        }
        _ => Ok(()),
    }
}

/// **Matrices indexed by content hash**, over validated files: a parsed
/// [`crate::Artifact`] borrows its buffer, so a matrix is handed out inside a
/// closure ([`MatrixStore::with_matrix`]) or with its file
/// ([`MatrixStore::file_for`]). A file's bytes are shared, not copied: by
/// the caller that hands them in and by the store's clones.
#[derive(Clone, Default)]
pub struct MatrixStore {
    /// Each file, beside its matrices' content hashes in matrix order.
    files: Vec<(PathBuf, CartFile, Vec<[u8; 32]>)>,
    /// content hash → (file index, matrix index)
    by_matrix: HashMap<[u8; 32], (usize, u32)>,
    /// file digest → file index
    by_file: HashMap<[u8; 32], usize>,
}

/// Counts and paths, never contents.
impl std::fmt::Debug for MatrixStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MatrixStore").field("files", &self.files.iter().map(|(p, ..)| p).collect::<Vec<_>>()).field("matrices", &self.by_matrix.len()).finish()
    }
}

impl MatrixStore {
    /// An empty store.
    pub fn new() -> Self {
        Self::default()
    }

    /// Index every file of `files`, in order. A file that does not parse is
    /// an error, not a skip: a store that ignored it would report a matrix
    /// missing when the fault was a corrupt delivery.
    ///
    /// # Errors
    ///
    /// As [`Self::add`].
    pub fn from_files<B: Into<Arc<AlignedBytes>>>(files: impl IntoIterator<Item = (PathBuf, B)>) -> Result<Self, StoreError> {
        let mut store = Self::new();
        for (path, bytes) in files {
            store.add(path, bytes)?;
        }
        Ok(store)
    }

    /// Index a file: its digest checked against a name that is one, then
    /// parsed and validated once, every matrix hashed once. Of two files
    /// carrying one matrix, the first indexed answers for it.
    ///
    /// # Errors
    ///
    /// [`StoreError::MisnamedFile`] before anything is read out of the
    /// file, [`StoreError::BadFile`] or [`StoreError::DuplicateFile`].
    pub fn add(&mut self, path: PathBuf, bytes: impl Into<Arc<AlignedBytes>>) -> Result<&mut Self, StoreError> {
        let bytes = bytes.into();
        let digest = file_digest(&bytes);
        check_name(&path, &digest)?;
        let bad = |err| StoreError::BadFile { path: path.clone(), err };
        let file = CartFile::new(bytes).map_err(bad)?;
        let hashes = crate::canon::content_hashes(&file.artifact()).map_err(bad)?;
        self.index(path, file, digest, hashes)
    }

    /// **Index a file whose digest and content hashes a holder vouches
    /// for** (a prover key, whose directory was validated when it was
    /// accepted): framed ([`CartFile::held`]), nothing validated or hashed.
    ///
    /// # Errors
    ///
    /// [`StoreError::BadFile`] for bytes that do not frame or a hash count
    /// that is not the file's matrix count, or [`StoreError::DuplicateFile`].
    pub fn add_held(&mut self, path: PathBuf, bytes: impl Into<Arc<AlignedBytes>>, digest: [u8; 32], hashes: Vec<[u8; 32]>) -> Result<&mut Self, StoreError> {
        let file = CartFile::held(bytes).map_err(|err| StoreError::BadFile { path: path.clone(), err })?;
        let n = file.artifact().matrices.len() as u32;
        if hashes.len() as u32 != n {
            return Err(StoreError::BadFile { path, err: crate::Error::MatrixCountMismatch { header: hashes.len() as u32, section: n } });
        }
        self.index(path, file, digest, hashes)
    }

    /// Index a validated `file` of digest `digest` and content hashes `hashes`.
    fn index(&mut self, path: PathBuf, file: CartFile, digest: [u8; 32], hashes: Vec<[u8; 32]>) -> Result<&mut Self, StoreError> {
        if let Some(&prev) = self.by_file.get(&digest) {
            return Err(StoreError::DuplicateFile { path, first: self.files[prev].0.clone() });
        }
        let file_index = self.files.len();
        for (id, &h) in hashes.iter().enumerate() {
            self.by_matrix.entry(h).or_insert((file_index, id as u32));
        }
        self.by_file.insert(digest, file_index);
        self.files.push((path, file, hashes));
        Ok(self)
    }

    /// Each file and its matrices' content hashes, in order.
    pub fn files(&self) -> impl Iterator<Item = (&Path, &CartFile, &[[u8; 32]])> {
        self.files.iter().map(|(p, f, h)| (p.as_path(), f, h.as_slice()))
    }

    /// How many distinct matrices are indexed.
    pub fn len(&self) -> usize {
        self.by_matrix.len()
    }

    /// No matrix is indexed.
    pub fn is_empty(&self) -> bool {
        self.by_matrix.is_empty()
    }

    /// Hand the matrix of content hash `h` to `f`, its file viewed and not
    /// parsed again. §6's "MUST verify before use" is discharged at
    /// [`Self::add`]: the key found here is the hash the matrix computed
    /// there.
    ///
    /// # Errors
    ///
    /// [`StoreError::UnknownMatrix`].
    pub fn with_matrix<T>(&self, h: &[u8; 32], f: impl FnOnce(&crate::Matrix<'_>) -> T) -> Result<T, StoreError> {
        let &(file, matrix) = self.by_matrix.get(h).ok_or(StoreError::UnknownMatrix(*h))?;
        let (path, file, _) = &self.files[file];
        let artifact = file.artifact();
        Ok(f(&artifact.matrix(matrix).map_err(|err| StoreError::BadFile { path: path.clone(), err })?))
    }

    /// The file holding the matrix of content hash `h`, which matrix in it
    /// and the file's content hashes ([`Self::add`]'s), for a caller that
    /// needs the matrix to outlive a closure or the hashes again.
    ///
    /// # Errors
    ///
    /// [`StoreError::UnknownMatrix`].
    pub fn file_for(&self, h: &[u8; 32]) -> Result<(&CartFile, u32, &[[u8; 32]]), StoreError> {
        let &(file, matrix) = self.by_matrix.get(h).ok_or(StoreError::UnknownMatrix(*h))?;
        Ok((&self.files[file].1, matrix, &self.files[file].2))
    }
}
