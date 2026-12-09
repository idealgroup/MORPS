//! Zero-copy parsing: walk the section table, view each payload as a record
//! slice.
//!
//! Parsing does structural work only — framing, sizes, magic, field
//! identification, UTF-8. Everything that requires cross-referencing pools
//! (ids in range, bounds, groups, normal forms) lives in
//! [`crate::format::validate`], which [`Artifact::parse`] runs immediately
//! after.
//!
//! Nothing here allocates: every field of [`Artifact`] borrows the input
//! buffer, which must be 16-byte aligned so the `u128` pool can be viewed
//! directly. [`crate::AlignedBytes`] provides such a buffer.

use crate::error::{Error, Result};
use crate::format::types::*;

/// Plain SHA3-256 over a file's bytes — the file digest of §8.
///
/// Free-standing on purpose: a corrupt or unparseable file still has a
/// digest, and a tool that only needs to identify a file should not have to
/// validate it first.
pub fn file_digest(bytes: &[u8]) -> [u8; 32] {
    morps_hash::sha3_256(bytes)
}

/// The string table of §3.3. Ids index it; id 0 is the empty string.
#[derive(Clone, Copy, Debug)]
pub struct StrTable<'a> {
    offsets: &'a [u32],
    blob: &'a [u8],
}

impl<'a> StrTable<'a> {
    /// Number of strings (ids are `0..len()`).
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// Whether the table holds no strings at all (a valid file always has
    /// at least the reserved empty string, so this is `false` after parse).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The string with this id; an error if the id is out of range or the
    /// bytes are not UTF-8.
    pub fn get(&self, id: u32) -> Result<&'a str> {
        let i = id as usize;
        if i >= self.len() {
            return Err(Error::OutOfRange { what: "string", id, bound: self.len() as u32 });
        }
        let (lo, hi) = (self.offsets[i] as usize, self.offsets[i + 1] as usize);
        std::str::from_utf8(&self.blob[lo..hi]).map_err(|_| Error::BadUtf8 { string_id: id })
    }

    /// Look a name up by value, for a consumer that resolves a matrix by name
    /// rather than by index.
    pub fn find(&self, name: &str) -> Option<u32> {
        (0..self.len() as u32).find(|&i| self.get(i).map(|s| s == name).unwrap_or(false))
    }
}

/// **A CART file that [`Artifact::parse`] has accepted**, or whose holder
/// vouches for it ([`CartFile::held`]), owning its bytes, shared by its
/// clones: viewed without validating again as often as a reader asks, since
/// the bytes cannot change.
#[derive(Clone)]
pub struct CartFile {
    bytes: std::sync::Arc<crate::AlignedBytes>,
}

impl CartFile {
    /// Parse and validate `bytes`.
    ///
    /// # Errors
    ///
    /// As [`Artifact::parse`].
    pub fn new(bytes: impl Into<std::sync::Arc<crate::AlignedBytes>>) -> Result<Self> {
        let bytes = bytes.into();
        Artifact::parse(&bytes)?;
        Ok(Self { bytes })
    }

    /// **`bytes` a holder vouches for** (a prover key over its key
    /// directory, `docs/setup-phase.md` §3.2): framed, not validated. A
    /// matrix of a file that does not validate may read as nonsense; that is
    /// the holder's to have refused.
    ///
    /// # Errors
    ///
    /// As [`Artifact::parse`]'s framing.
    pub fn held(bytes: impl Into<std::sync::Arc<crate::AlignedBytes>>) -> Result<Self> {
        let bytes = bytes.into();
        Artifact::view(&bytes)?;
        Ok(Self { bytes })
    }

    /// The file's records, not validated again.
    pub fn artifact(&self) -> Artifact<'_> {
        Artifact::view(&self.bytes).expect("the framing passed when the file was made, over these bytes")
    }

    /// The file's bytes.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// A parsed, validated artifact. Every field borrows the input buffer.
#[derive(Clone, Debug)]
pub struct Artifact<'a> {
    /// The whole file, kept so a consumer can bind the statement with one
    /// absorb (§8).
    pub bytes: &'a [u8],
    /// The `HDR ` record (§3.2).
    pub header: HeaderRec,
    /// The `TWR ` record (§3.4), already checked against this build.
    pub field_id: FieldIdRec,
    /// The `STRS` table (§3.3).
    pub strings: StrTable<'a>,
    /// The `U32S` pool: every array a node names.
    pub u32s: &'a [u32],
    /// The `CNST` pool: the values of `Csr` exceptions; `[0]` is one.
    pub consts: &'a [u128],
    /// The `BLKS` records (§4).
    pub blocks: &'a [BlockRec],
    /// The `SPCE` records (§4).
    pub spaces: &'a [SpaceRec],
    /// The `REPL` records (§5.3).
    pub repls: &'a [ReplRec],
    /// The `NODE` records (§5.1).
    pub nodes: &'a [NodeRec],
    /// The `MTRX` records (§5); ids index this slice.
    pub matrices: &'a [MatrixRec],
}

struct Section<'a> {
    tag: [u8; 4],
    payload: &'a [u8],
}

fn walk_sections(bytes: &[u8]) -> Result<Vec<Section<'_>>> {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off < bytes.len() {
        if bytes.len() - off < SECTION_HEADER_BYTES {
            return Err(Error::Truncated { at: off, need: SECTION_HEADER_BYTES });
        }
        let tag: [u8; 4] = bytes[off..off + 4].try_into().unwrap();
        if u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()) != 0 {
            return Err(Error::Reserved { what: "section flags" });
        }
        let len = u64::from_le_bytes(bytes[off + 8..off + 16].try_into().unwrap());
        let start = off + SECTION_HEADER_BYTES;
        let end = start.checked_add(usize::try_from(len).map_err(|_| Error::SectionOverrun { tag, len })?).ok_or(Error::SectionOverrun { tag, len })?;
        if end > bytes.len() {
            return Err(Error::SectionOverrun { tag, len });
        }
        out.push(Section { tag, payload: &bytes[start..end] });
        // Trailing padding to the next boundary is not counted in `len`, and
        // is zero (§3), up to the file's end.
        off = end.next_multiple_of(SECTION_ALIGN);
        if bytes[end..off.min(bytes.len())].iter().any(|&b| b != 0) {
            return Err(Error::Reserved { what: "a section's padding" });
        }
    }
    Ok(out)
}

fn records<'a, T: Pod>(sec: &Section<'a>) -> Result<&'a [T]> {
    cast_slice::<T>(sec.payload).ok_or(Error::BadSectionLength { tag: sec.tag, len: sec.payload.len() as u64 })
}

fn single<T: Pod>(sec: &Section<'_>) -> Result<T> {
    let r: &[T] = records(sec)?;
    if r.len() != 1 {
        return Err(Error::BadSectionLength { tag: sec.tag, len: sec.payload.len() as u64 });
    }
    Ok(r[0])
}

fn parse_strings<'a>(sec: &Section<'a>) -> Result<StrTable<'a>> {
    let bad = || Error::BadSectionLength { tag: sec.tag, len: sec.payload.len() as u64 };
    if sec.payload.len() < 8 {
        return Err(bad());
    }
    let count = u32::from_le_bytes(sec.payload[0..4].try_into().unwrap()) as usize;
    if u32::from_le_bytes(sec.payload[4..8].try_into().unwrap()) != 0 {
        return Err(Error::Reserved { what: "string table reserved word" });
    }
    let table_bytes = (count + 1).checked_mul(4).and_then(|n| n.checked_add(8)).ok_or_else(bad)?;
    if sec.payload.len() < table_bytes {
        return Err(bad());
    }
    let offsets = cast_slice::<u32>(&sec.payload[8..table_bytes]).ok_or_else(bad)?;
    let blob = &sec.payload[table_bytes..];
    if offsets[0] != 0 || offsets.windows(2).any(|w| w[0] > w[1]) {
        return Err(bad());
    }
    if *offsets.last().unwrap() as usize > blob.len() {
        return Err(bad());
    }
    Ok(StrTable { offsets, blob })
}

impl<'a> Artifact<'a> {
    /// Parse and validate. `bytes` must be 16-byte aligned — see
    /// [`crate::AlignedBytes`].
    ///
    /// The path a consumer actually takes is a file on disk, written by one
    /// process and read by another; [`crate::AlignedBytes::read_file`] is
    /// the aligned read, and the parsed artifact resolves matrices by name
    /// or by id:
    ///
    /// ```
    /// use morps_cart::{AlignedBytes, Artifact, Builder};
    /// use morps_field::F128;
    ///
    /// // An 8 × 16 matrix with a single 1 per row, at column i + 1.
    /// let mut b = Builder::new();
    /// let rows = b.space("rows", &[("i", 3)])?;
    /// let cols = b.space("cols", &[("j", 4)])?;
    /// let shift = b.run_list(&[(0, 8, 1)]);
    /// b.matrix("shift", rows, cols, &[], shift)?;
    ///
    /// let path = std::env::temp_dir().join(format!("cart-doc-{}.cart", std::process::id()));
    /// std::fs::write(&path, b.build())?;
    ///
    /// let bytes = AlignedBytes::read_file(&path)?;
    /// let artifact = Artifact::parse(&bytes)?;
    /// let m = artifact.matrix_named("shift")?;
    /// assert_eq!((m.num_rows(), m.num_cols()), (8, 16));
    /// // Row i of M·v is v[i + 1].
    /// let v: Vec<F128> = (0..16).map(|j| F128::new(j, 0)).collect();
    /// assert_eq!(m.apply(&v)?[3], F128::new(4, 0));
    /// std::fs::remove_file(&path)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        let artifact = Self::view(bytes)?;
        crate::format::validate::validate(&artifact)?;
        Ok(artifact)
    }

    /// The file's sections as records, with [`Artifact::parse`]'s framing
    /// checks and none of its validation: only for bytes that have been
    /// parsed already ([`CartFile`]).
    fn view(bytes: &'a [u8]) -> Result<Self> {
        if !bytes.as_ptr().addr().is_multiple_of(SECTION_ALIGN) {
            return Err(Error::Unaligned);
        }
        let sections = walk_sections(bytes)?;

        let mut by_tag: Vec<Option<&Section<'a>>> = vec![None; tag::REQUIRED_ORDER.len()];
        let mut next_required = 0usize;
        for sec in &sections {
            match tag::REQUIRED_ORDER.iter().position(|t| *t == sec.tag) {
                // Unknown tags are skippable by design, so the format can grow.
                None => continue,
                Some(idx) => {
                    if by_tag[idx].is_some() {
                        return Err(Error::DuplicateSection { tag: sec.tag });
                    }
                    if idx != next_required {
                        return Err(Error::SectionOutOfOrder { tag: sec.tag, expected: tag::REQUIRED_ORDER[next_required] });
                    }
                    by_tag[idx] = Some(sec);
                    next_required += 1;
                }
            }
        }
        let need = |i: usize| -> Result<&Section<'a>> { by_tag[i].ok_or(Error::MissingSection { tag: tag::REQUIRED_ORDER[i] }) };

        let header: HeaderRec = single(need(0)?)?;
        if header.magic != MAGIC {
            return Err(Error::BadMagic(header.magic));
        }
        // A higher minor is accepted on purpose: additive changes go into new
        // sections and unknown sections are skipped. A different major means
        // bytes this reader thinks it understands mean something else.
        if header.version_major != VERSION_MAJOR {
            return Err(Error::UnsupportedVersion { major: header.version_major, supported: VERSION_MAJOR });
        }
        if header._reserved != 0 {
            return Err(Error::Reserved { what: "header reserved word" });
        }

        let strings = parse_strings(need(1)?)?;
        let field_id: FieldIdRec = single(need(2)?)?;
        if field_id.f128_modulus != F128_MODULUS || field_id._reserved != [0; 16] {
            return Err(Error::FieldMismatch);
        }

        Ok(Artifact {
            bytes,
            header,
            field_id,
            strings,
            u32s: records(need(3)?)?,
            consts: records(need(4)?)?,
            blocks: records(need(5)?)?,
            spaces: records(need(6)?)?,
            repls: records(need(7)?)?,
            nodes: records(need(8)?)?,
            matrices: records(need(9)?)?,
        })
    }

    /// Plain SHA3-256 over the whole file (§8).
    ///
    /// Deliberately *bare*: no domain prefix, no length framing, nothing but
    /// the file's bytes, so that `sha3sum -a 256 f.cart` and
    /// `openssl dgst -sha3-256 f.cart` and `hashlib.sha3_256(open(...).read())`
    /// all produce this same value. A consumer holding a 32-byte reference to
    /// a matrix file can therefore check it with tools it already has, and
    /// does not need this crate to decide whether two files are the same file.
    ///
    /// The cost of hashing raw bytes is that it covers the names too, so two
    /// files of the same matrices under other names digest differently —
    /// both sides must be given the same file. Use
    /// [`crate::Matrix::content_hash`] when the identity wanted is the
    /// matrix's rather than the file's.
    pub fn digest(&self) -> [u8; 32] {
        file_digest(self.bytes)
    }

    /// Check this file against a 32-byte reference, e.g. a verifier artifact's
    /// matrix-table entry.
    #[cfg(any(test, feature = "testing"))]
    pub fn verify_digest(&self, expected: &[u8; 32]) -> Result<()> {
        let found = self.digest();
        if found != *expected {
            return Err(Error::DigestMismatch { expected: *expected, found });
        }
        Ok(())
    }

    /// Parse a file and check its digest in one step.
    ///
    /// A consumer that resolves a matrix reference against a local store MUST
    /// verify the blob before using anything out of it. Making that a
    /// constructor rather than a method a caller has to remember is the
    /// difference between a rule and an enforced one.
    #[cfg(any(test, feature = "testing"))]
    pub fn parse_verified(bytes: &'a [u8], expected: &[u8; 32]) -> Result<Self> {
        // Digest first: a file that fails the check should not have its
        // contents interpreted at all, not even to be rejected for some other
        // reason further in.
        let found = file_digest(bytes);
        if found != *expected {
            return Err(Error::DigestMismatch { expected: *expected, found });
        }
        Self::parse(bytes)
    }

    /// The blocks of a space, low bits first.
    pub fn space_blocks(&self, space: u32) -> &'a [BlockRec] {
        let rec = self.spaces[space as usize];
        &self.blocks[rec.block_start as usize..(rec.block_start + rec.block_len) as usize]
    }

    /// A space's total width in bits.
    pub fn space_width(&self, space: u32) -> u64 {
        self.space_blocks(space).iter().map(|b| b.log_size as u64).sum()
    }

    /// Find a matrix by name.
    pub fn matrix_by_name(&self, name: &str) -> Option<u32> {
        let id = self.strings.find(name)?;
        self.matrices.iter().position(|m| m.name == id).map(|i| i as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AlignedBytes, Builder};

    /// **A view reads the framing and validates nothing**, which is what
    /// makes [`CartFile`] parse once: a header count `validate` refuses
    /// still views, and only [`Artifact::parse`] and [`CartFile::new`]
    /// refuse it.
    #[test]
    fn a_view_does_not_validate() {
        let mut b = Builder::new();
        let rows = b.space("rows", &[("i", 1)]).unwrap();
        let cols = b.space("cols", &[("j", 1)]).unwrap();
        let body = b.id();
        b.matrix("m", rows, cols, &[], body).unwrap();
        let mut file = b.build();
        // `HDR ` is the first section; its record's `n_matrices` is at byte 8.
        file[SECTION_HEADER_BYTES + 8] = 9;
        let bytes = AlignedBytes::from_slice(&file);
        let refused = Error::MatrixCountMismatch { header: 9, section: 1 };
        assert_eq!(Artifact::parse(&bytes).unwrap_err(), refused);
        assert_eq!(Artifact::view(&bytes).unwrap().header.n_matrices, 9);
        assert_eq!(CartFile::new(bytes).err(), Some(refused));
    }
}
