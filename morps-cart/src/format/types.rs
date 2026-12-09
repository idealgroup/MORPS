//! On-disk record layout.
//!
//! This module is the single source of truth for every numeric encoding in the
//! format: section tags, enum discriminants, record field order, record sizes.
//! `docs/cart-format.md` is normative and every `[pin]` in it that concerns
//! bytes is realized here.
//!
//! Conventions: little-endian throughout; every record is `repr(C)` with
//! padding made explicit as integer fields, so `size_of` is the on-disk size
//! and a byte slice can be viewed as a record slice without copying.

#[cfg(target_endian = "big")]
compile_error!("CART is little-endian; a big-endian host would need byte-swapping reads");

// ---------------------------------------------------------------------------
// Zero-copy casting
// ---------------------------------------------------------------------------

/// Types whose every bit pattern is a valid value and which contain no padding
/// bytes that could expose uninitialized memory.
///
/// # Safety
/// Implementors must be `repr(C)`, contain only integer fields (padding made
/// explicit as integer fields), and have no invalid bit patterns.
pub unsafe trait Pod: Copy + 'static {}

// The pools themselves are plain integers.
unsafe impl Pod for u32 {}
unsafe impl Pod for u128 {}

/// View `bytes` as a slice of records. Fails if the length is not a whole
/// number of records or the pointer is not sufficiently aligned.
pub fn cast_slice<T: Pod>(bytes: &[u8]) -> Option<&[T]> {
    let size = size_of::<T>();
    if size == 0 || !bytes.len().is_multiple_of(size) {
        return None;
    }
    if !bytes.as_ptr().addr().is_multiple_of(align_of::<T>()) {
        return None;
    }
    // SAFETY: `T: Pod` has no invalid bit patterns and no implicit padding;
    // length and alignment are checked above; the lifetime is inherited.
    Some(unsafe { core::slice::from_raw_parts(bytes.as_ptr().cast::<T>(), bytes.len() / size) })
}

/// Reinterpret a record as its bytes, for the writer and for canonical forms.
pub fn as_bytes<T: Pod>(value: &T) -> &[u8] {
    // SAFETY: `T: Pod` is plain data with no padding.
    unsafe { core::slice::from_raw_parts((value as *const T).cast::<u8>(), size_of::<T>()) }
}

// ---------------------------------------------------------------------------
// Section framing (§3.1)
// ---------------------------------------------------------------------------

/// Every section starts on a 16-byte boundary so a `u128` payload can be
/// viewed zero-copy (`u128` has alignment 16 on aarch64).
pub const SECTION_ALIGN: usize = 16;

/// `tag`, `flags`, `len`.
pub const SECTION_HEADER_BYTES: usize = 16;

/// Section tags, in file order (§3.1's table). Every section appears exactly
/// once; an unknown tag is skipped.
pub mod tag {
    /// Header: one [`HeaderRec`](super::HeaderRec) (§3.2).
    pub const HEADER: [u8; 4] = *b"HDR ";
    /// String table: count, offsets, UTF-8 blob (§3.3).
    pub const STRINGS: [u8; 4] = *b"STRS";
    /// Field identification: one [`FieldIdRec`](super::FieldIdRec) (§3.4).
    pub const FIELD: [u8; 4] = *b"TWR ";
    /// The `u32` pool: flat `[u32]`, every array a node names (§5.2).
    pub const U32S: [u8; 4] = *b"U32S";
    /// The constant pool: flat `[u128]`; id 0 is the field's one (§5.2).
    pub const CONSTS: [u8; 4] = *b"CNST";
    /// Blocks: `[BlockRec]`, the bit fields spaces are made of (§4).
    pub const BLOCKS: [u8; 4] = *b"BLKS";
    /// Spaces: `[SpaceRec]`, each a range of blocks (§4).
    pub const SPACES: [u8; 4] = *b"SPCE";
    /// Replications: `[ReplRec]`, paired row/column blocks (§5.3).
    pub const REPLS: [u8; 4] = *b"REPL";
    /// Nodes: `[NodeRec]`, the expression pool (§5.1).
    pub const NODES: [u8; 4] = *b"NODE";
    /// Matrices: `[MatrixRec]` (§5).
    pub const MATRICES: [u8; 4] = *b"MTRX";

    /// Required sections in file order.
    pub const REQUIRED_ORDER: [[u8; 4]; 10] = [HEADER, STRINGS, FIELD, U32S, CONSTS, BLOCKS, SPACES, REPLS, NODES, MATRICES];
}

// ---------------------------------------------------------------------------
// Header and field identification (§3.2, §3.4)
// ---------------------------------------------------------------------------

/// The header's magic: the bytes `"CART"` read as a little-endian `u32`
/// (§3.2).
pub const MAGIC: u32 = u32::from_le_bytes(*b"CART");

/// Majors 1–3 belong to the CART *circuit* format (templates, a witness
/// program, gates, R1CS), which shares none of these bytes; major 4 is the
/// row-group matrix format. The
/// major check keeps each reader to its own.
pub const VERSION_MAJOR: u16 = 5;

/// The minor a file is written at when it uses no node kind newer than
/// v5.0's (§3.2). A new node kind is a minor bump: a file is written at the
/// least minor that covers the kinds it uses ([`node_kind::minor`]), so a
/// file without them keeps its bytes; a reader accepts a higher minor and
/// refuses a kind it does not know, or one newer than the file's minor.
pub const VERSION_MINOR: u16 = 0;

/// `x^128 ≡ x^7 + x^2 + x + 1`.
pub const F128_MODULUS: u128 = 0x87;

/// A space's total width may not exceed this: an index is computed in `u64`,
/// and leaving a bit of headroom means `1 << width` never overflows.
pub const MAX_SPACE_WIDTH: u32 = 63;

/// The `HDR ` record (§3.2), 16 bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct HeaderRec {
    /// [`MAGIC`].
    pub magic: u32,
    /// [`VERSION_MAJOR`]; a loader refuses any other.
    pub version_major: u16,
    /// [`VERSION_MINOR`]; a loader accepts a higher one.
    pub version_minor: u16,
    /// Redundant with the `MTRX` section length, on purpose: a truncated or
    /// mis-framed file that still parses is caught here rather than yielding
    /// fewer matrices than it claims.
    pub n_matrices: u32,
    /// MUST be 0.
    pub _reserved: u32,
}
unsafe impl Pod for HeaderRec {}

/// The `TWR ` record (§3.4), 32 bytes: the field, stated as the bytes the
/// loader compares verbatim rather than a polynomial it might parse
/// differently.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct FieldIdRec {
    /// [`F128_MODULUS`].
    pub f128_modulus: u128,
    /// MUST be zero.
    pub _reserved: [u8; 16],
}
unsafe impl Pod for FieldIdRec {}

// ---------------------------------------------------------------------------
// Index spaces (§4)
// ---------------------------------------------------------------------------

/// One block of an index space (§4): a named bit field of width
/// `log_size`. A space's index is its blocks concatenated, block 0 in the
/// low bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct BlockRec {
    /// String id.
    pub name: u32,
    /// Width in bits; the axis has exactly `2^log_size` positions.
    pub log_size: u32,
}
unsafe impl Pod for BlockRec {}

/// One index space (§4): a named range of blocks. An empty range is legal
/// and is the width-0 space with one index (a `1 × n` weight row's row
/// space).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct SpaceRec {
    /// String id.
    pub name: u32,
    /// Range start into `BLKS`.
    pub block_start: u32,
    /// Range length; the widths sum to at most [`MAX_SPACE_WIDTH`].
    pub block_len: u32,
    /// MUST be 0.
    pub _reserved: u32,
}
unsafe impl Pod for SpaceRec {}

// ---------------------------------------------------------------------------
// Replication (§5.3)
// ---------------------------------------------------------------------------

/// One replication axis: a block of the row space paired with a block of the
/// column space. The body describes one instance; the matrix is the
/// block-diagonal replication over the pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct ReplRec {
    /// Block index within the row space.
    pub row_block: u32,
    /// Block index within the column space; equal `log_size` to the row
    /// block.
    pub col_block: u32,
    /// MUST be 0.
    pub _reserved: u64,
}
unsafe impl Pod for ReplRec {}

// ---------------------------------------------------------------------------
// The builtins' format constants (§6)
// ---------------------------------------------------------------------------

/// `Ntt` node `domain` discriminants (§6): which evaluation set the matrix
/// is over. Both are live at the same dimensions and are different
/// matrices, so a descriptor must say which.
pub mod ntt_domain {
    /// Evaluation points `x^64 + span(x^0 … x^{n-1})`: the proper coset the
    /// zk path commits on.
    pub const STANDARD_COSET: u32 = 0;
    /// Evaluation points `span(x^0 … x^{n-1})`: the principal subspace.
    /// A different matrix from [`STANDARD_COSET`] at the same dimensions.
    /// No shipped MORPS consumer names it (both PCS modes encode on the
    /// coset); the format keeps it.
    pub const SUBSPACE: u32 = 1;
    // 2 and 3 are reserved: they were the subfield cosets of widths 32 and
    // 64 (`docs/cart-format.md` §6), which a reader refuses as an unknown
    // domain.
}

/// `log_code` may not exceed this. The basis is `x^0 … x^63`, and the coset
/// offset `x^64` has to lie outside its span.
pub const MAX_NTT_DIM: u32 = 64;

// ---------------------------------------------------------------------------
// Nodes (§5.1)
// ---------------------------------------------------------------------------

/// `NodeRec.kind` discriminants (§5.1). Kind 0 was v4's row groups and is
/// retired, never reused.
pub mod node_kind {
    /// The additive-FFT encoder (§6).
    pub const NTT: u32 = 1;
    /// The Frobenius expansion `B·(I ⊗ Φ)` of a child (§5.5).
    pub const FROB: u32 = 2;
    /// Unstructured sparse rows (§5.2).
    pub const CSR: u32 = 3;
    /// A partial map by runs (§5.2).
    pub const RUN_LIST: u32 = 4;
    /// The rank-one 0/1 matrix `1_S 1_Tᵀ` (§5.2).
    pub const OUTER: u32 = 5;
    /// A cyclic shift on one block (§5.2).
    pub const ROT: u32 = 6;
    /// The identity (§5.2).
    pub const ID: u32 = 7;
    /// The builtin Frobenius-encode matrix `Φ` (§6.1).
    pub const PHI: u32 = 8;
    /// The builtin untwisted-duals matrix `D` (§6.1).
    pub const UNTWISTED_DUALS: u32 = 9;
    /// A Kronecker product (§5.4).
    pub const KRON: u32 = 10;
    /// A sum on equal groups (§5.4).
    pub const SUM: u32 = 11;
    /// `P·B`: a body's rows relabelled (§5.4).
    pub const RELABEL: u32 = 12;
    /// An affine map over a box, or two over one box (§5.2). Minor 1.
    pub const AFFINE: u32 = 13;

    /// The least minor (§3.2) whose grammar has the kind: 1 for
    /// [`AFFINE`], 0 for the rest.
    pub fn minor(kind: u32) -> u16 {
        if kind == AFFINE { 1 } else { super::VERSION_MINOR }
    }
}

/// `NodeRec.flags` bits (§5.1); every other bit MUST be 0.
pub mod node_flags {
    /// `Csr`: a row pointer per local row, not `(row, start)` pairs.
    pub const DENSE_ROWS: u32 = 1;
    /// `Rot`: an amount per value of the other blocks, not one constant.
    pub const TABLE: u32 = 1;
    /// `Affine`: two maps over one box, rows the first, columns the second.
    pub const PAIR: u32 = 1;
}

/// One node of a matrix's body (§5.1), 32 bytes. The meaning of `a` to `f`
/// depends on [`node_kind`]; unused fields MUST be 0. Every array a node
/// names is a range of `U32S`.
///
/// | kind | `a` `b` `c` `d` `e` `f` | `flags` |
/// | --- | --- | --- |
/// | `Ntt` | `log_msg`, `log_code`, `domain` | 0 |
/// | `Frob` | child node | 0 |
/// | `Csr` | `rows_start`, `n_rows`, `entries_start`, `nnz`, `exc_start`, `n_exc` | [`node_flags::DENSE_ROWS`] |
/// | `RunList` | `runs_start`, `n_runs` | 0 |
/// | `Outer` | `row_set_start`, `n_row_ranges`, `col_set_start`, `n_col_ranges` | 0 |
/// | `Rot` | `block`, `amount` or `table_start` | [`node_flags::TABLE`] |
/// | `Id` | | 0 |
/// | `Phi`, `UntwistedDuals` | `width` | 0 |
/// | `Kron` | `hi`, `lo`, `split_rows`, `split_cols` | 0 |
/// | `Sum` | left, right | 0 |
/// | `Relabel` | `perm`, `body`, `group_start`, `group_len` | 0 |
/// | `Affine` | `words_start`, `n_fields` | [`node_flags::PAIR`] |
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct NodeRec {
    /// A [`node_kind`] discriminant.
    pub kind: u32,
    /// By kind; see the table.
    pub a: u32,
    /// By kind.
    pub b: u32,
    /// By kind.
    pub c: u32,
    /// By kind.
    pub d: u32,
    /// By kind.
    pub e: u32,
    /// By kind.
    pub f: u32,
    /// By kind; see [`node_flags`].
    pub flags: u32,
}
unsafe impl Pod for NodeRec {}

// ---------------------------------------------------------------------------
// Matrices (§5)
// ---------------------------------------------------------------------------

/// One matrix (§5), 32 bytes: a name, both spaces (always, even when a
/// side is empty), a root node, and its replication axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct MatrixRec {
    /// String id.
    pub name: u32,
    /// Space id of the row side.
    pub row_space: u32,
    /// Space id of the column side.
    pub col_space: u32,
    /// The body's root node.
    pub root: u32,
    /// Range start into `REPL`.
    pub repl_start: u32,
    /// Range length; 0 for an unreplicated matrix.
    pub repl_len: u32,
    /// MUST be 0.
    pub _reserved: u64,
}
unsafe impl Pod for MatrixRec {}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sizes the spec's tables state. A record that grows silently would
    /// shift every following record in the pool.
    #[test]
    fn record_sizes_are_pinned() {
        assert_eq!(size_of::<HeaderRec>(), 16);
        assert_eq!(size_of::<FieldIdRec>(), 32);
        assert_eq!(size_of::<BlockRec>(), 8);
        assert_eq!(size_of::<SpaceRec>(), 16);
        assert_eq!(size_of::<ReplRec>(), 16);
        assert_eq!(size_of::<NodeRec>(), 32);
        assert_eq!(size_of::<MatrixRec>(), 32);
    }

    /// Section payloads start 16-byte aligned, so no record may need more.
    #[test]
    fn no_record_needs_more_than_section_alignment() {
        for a in [
            align_of::<HeaderRec>(),
            align_of::<FieldIdRec>(),
            align_of::<BlockRec>(),
            align_of::<SpaceRec>(),
            align_of::<NodeRec>(),
            align_of::<MatrixRec>(),
            align_of::<u128>(),
        ] {
            assert!(a <= SECTION_ALIGN, "alignment {a} exceeds the section alignment");
        }
    }

    /// Tags are distinct and the required list is in the spec's order.
    #[test]
    fn tags_are_distinct() {
        let all = tag::REQUIRED_ORDER.to_vec();
        let mut sorted = all.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), all.len(), "duplicate section tag");
        assert_eq!(tag::REQUIRED_ORDER[0], tag::HEADER);
        assert_eq!(*tag::REQUIRED_ORDER.last().unwrap(), tag::MATRICES);
    }
}
