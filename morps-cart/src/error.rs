//! Loader and writer errors.
//!
//! Every variant corresponds to a rule in `docs/cart-format.md`. The reason
//! each check exists is that the corresponding corruption would otherwise
//! decode into a *plausible* matrix — not a parse failure, a different matrix —
//! so each one carries enough context to say which record was at fault.

use std::fmt;

/// `Result` with this crate's [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

/// Why a file was refused (by the loader) or a description rejected (by the
/// writer, which runs the same rules early so the diagnostic can name the
/// matrix rather than a record index).
///
/// The section-level variants (§3.1) come first, then the header and field
/// checks (§3.2, §3.4), then the cross-pool rules of §4–§6, then the digest
/// check of §8.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The buffer's base address is not 16-byte aligned, so `u128` pools
    /// cannot be viewed in place. Use [`crate::AlignedBytes`].
    Unaligned,
    /// The file ends inside a section header (§3.1).
    Truncated {
        /// Byte offset of the header that could not be read.
        at: usize,
        /// Bytes the header needs.
        need: usize,
    },
    /// A section's declared `len` runs past the end of the file (§3.1).
    SectionOverrun {
        /// The section's tag.
        tag: [u8; 4],
        /// Its declared payload length.
        len: u64,
    },
    /// A required section is absent (§3.1's table).
    MissingSection {
        /// The missing section's tag.
        tag: [u8; 4],
    },
    /// A section appears twice; every section is at most once (§3.1).
    DuplicateSection {
        /// The repeated section's tag.
        tag: [u8; 4],
    },
    /// Required sections are not in the order §3.1 lists.
    SectionOutOfOrder {
        /// The tag that was found.
        tag: [u8; 4],
        /// The tag that should have come next.
        expected: [u8; 4],
    },
    /// A section's payload is not a whole number of records.
    BadSectionLength {
        /// The section's tag.
        tag: [u8; 4],
        /// Its payload length.
        len: u64,
    },
    /// The header's magic is not `"CART"` (§3.2); the found value.
    BadMagic(u32),
    /// The header's major version is not the one this reader implements
    /// (§3.2: a different major means bytes mean something else).
    UnsupportedVersion {
        /// The file's major.
        major: u16,
        /// This reader's major.
        supported: u16,
    },
    /// Reserved bytes were not zero, or an enum discriminant is unknown.
    Reserved {
        /// Which field.
        what: &'static str,
    },
    /// The file was built for different field arithmetic (§3.4).
    FieldMismatch,
    /// A string-table entry is not UTF-8 (§3.3).
    BadUtf8 {
        /// The offending string id.
        string_id: u32,
    },
    /// An id past the end of its pool.
    OutOfRange {
        /// Which pool.
        what: &'static str,
        /// The id.
        id: u32,
        /// The pool's length.
        bound: u32,
    },
    /// A `(start, len)` range that leaves its pool.
    BadRange {
        /// Which pool.
        what: &'static str,
        /// The range's start.
        start: u32,
        /// The range's length.
        len: u32,
        /// The pool's length.
        pool: u32,
    },
    /// `HeaderRec.n_matrices` disagrees with the `MTRX` section (§3.2).
    MatrixCountMismatch {
        /// The header's count.
        header: u32,
        /// The section's record count.
        section: u32,
    },
    /// A space's blocks sum past [`crate::format::types::MAX_SPACE_WIDTH`]
    /// (§4).
    SpaceTooWide {
        /// The space id.
        space: u32,
        /// Its total width in bits.
        width: u64,
    },
    /// A replication pairing that §5.3 rejects.
    BadRepl {
        /// The matrix id.
        matrix: u32,
        /// The rule violated.
        what: &'static str,
    },
    /// A node §5 rejects: a field out of bounds, a group that does not fit
    /// its kind, a terminal not in normal form, or a shared node assigned
    /// two groups.
    BadNode {
        /// The node id.
        node: u32,
        /// The rule violated.
        what: &'static str,
    },
    /// **A derived matrix's entries asked for as stored ones** (§5.5): a
    /// `Frob` node's entries are its child's and `Φ`'s, not stored.
    Derived {
        /// The matrix id.
        matrix: u32,
    },
    /// **A generated matrix's entries asked for as stored ones** (§6): a
    /// builtin's entries are derived from its parameters, and walking them
    /// one by one would be the dense matrix the descriptor exists to avoid.
    Generated {
        /// The matrix id.
        matrix: u32,
    },
    /// The file's SHA3-256 is not the one the caller expected (§8).
    DigestMismatch {
        /// The reference digest.
        expected: [u8; 32],
        /// The file's digest.
        found: [u8; 32],
    },
    /// The file holds no matrix of this name ([`crate::Artifact::matrix_named`]).
    NoMatrix(String),
    /// **A value-generic MLE asked of a body it does not cover**
    /// ([`crate::Matrix::mle_in`]): only `Affine` nodes and their sums, on
    /// a matrix with no replication.
    NotAffine {
        /// The matrix id.
        matrix: u32,
    },
}

impl std::error::Error for Error {}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let t = |tag: &[u8; 4]| String::from_utf8_lossy(tag).trim_end().to_string();
        match self {
            Error::Unaligned => write!(f, "the artifact buffer must be 16-byte aligned; use AlignedBytes"),
            Error::Truncated { at, need } => {
                write!(f, "truncated at byte {at}: need {need} more bytes")
            }
            Error::SectionOverrun { tag, len } => {
                write!(f, "section {} claims {len} bytes, past the end of file", t(tag))
            }
            Error::MissingSection { tag } => write!(f, "missing required section {}", t(tag)),
            Error::DuplicateSection { tag } => write!(f, "section {} appears twice", t(tag)),
            Error::SectionOutOfOrder { tag, expected } => write!(f, "section {} is out of order; expected {} next", t(tag), t(expected)),
            Error::BadSectionLength { tag, len } => write!(f, "section {} has {len} bytes, not a whole number of records", t(tag)),
            Error::BadMagic(m) => write!(f, "not a CART artifact (magic {m:#010x})"),
            Error::UnsupportedVersion { major, supported } => write!(f, "artifact major version {major}, this reader implements {supported}"),
            Error::Reserved { what } => write!(f, "reserved or unknown value in {what}"),
            Error::FieldMismatch => write!(f, "artifact was built for different field arithmetic than this build implements"),
            Error::BadUtf8 { string_id } => write!(f, "string {string_id} is not valid UTF-8"),
            Error::OutOfRange { what, id, bound } => {
                write!(f, "{what} id {id} is past the end of its pool ({bound})")
            }
            Error::BadRange { what, start, len, pool } => write!(f, "{what} range {start}..{} leaves its pool of {pool}", *start as u64 + *len as u64),
            Error::MatrixCountMismatch { header, section } => write!(f, "header claims {header} matrices, the MTRX section holds {section}"),
            Error::SpaceTooWide { space, width } => {
                write!(f, "space {space} is {width} bits wide, past the 63-bit limit")
            }
            Error::BadRepl { matrix, what } => write!(f, "matrix {matrix}: {what}"),
            Error::BadNode { node, what } => write!(f, "node {node}: {what}"),
            Error::Derived { matrix } => write!(f, "matrix {matrix} is a Frobenius expansion: its entries are its child's and Φ's"),
            Error::Generated { matrix } => write!(f, "matrix {matrix} is a builtin: its entries are generated, not stored"),
            Error::DigestMismatch { expected, found } => {
                let hex = |b: &[u8; 32]| morps_field::hex::encode(b);
                write!(f, "this is not the expected matrix file: SHA3-256 is {}, expected {}", hex(found), hex(expected))
            }
            Error::NoMatrix(name) => write!(f, "the file holds no matrix named {name}"),
            Error::NotAffine { matrix } => write!(f, "matrix {matrix}: a value-generic MLE covers Affine nodes and their sums, unreplicated"),
        }
    }
}
