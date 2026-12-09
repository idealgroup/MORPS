//! The proof file, `MORPSP01`: a header naming the run, the stream of
//! every message the verifier reads in order ([`morps_core::wire`]), a
//! trailer of the opened columns and their Merkle siblings, and, for a
//! parent's prover only, the child's deferred outputs (docs/proof-format.md
//! §3.1 the layout, §3.5 the trailer, §3.8 the deferred outputs, §4 the
//! canonical rules).
//!
//! A [`ProofFile`] is the stream and the decoded trailer
//! ([`morps_core::query::Opened`]); the [`Header`] is the caller's, and
//! [`ProofFile::write`] writes the two together. The per-proof lengths are
//! read against the shape's [`FileShape`], the salt's length its
//! [`FileShape::salt_bytes`]. A reader peeks [`Header::artifact_of`] and
//! names files by [`artifact_file_name`] (§3.6); nothing here opens a path.

use morps_core::F128;
use morps_core::bytes::{Reader, Writer};
use morps_core::channel::Message;
use morps_core::wire;
use morps_field::ELEM_BYTES;
use morps_hash::{Digest, SALT_BYTES};

use morps_core::trace::Tape;

use crate::security::OpeningDims;
use morps_core::channel::{Cap, Tag};
use morps_core::query::{ColumnData, Opened, QuerySet};

/// The file's first eight bytes.
pub const MAGIC: [u8; 8] = *b"MORPSP01";

/// A proof file's extension (§3.6): `<name>.morpsp`; the header, not the
/// name, says which artifact reads it.
pub const PROOF_EXT: &str = "morpsp";

/// A verifier artifact's extension (§3.6), stored as [`artifact_file_name`].
pub const ARTIFACT_EXT: &str = "morpsa";

/// The name an artifact is stored under (§3.6): `H(A)` in lowercase hex,
/// then `.morpsa`. Content-addressed: children of one shape name one file.
pub fn artifact_file_name(hash: &Digest) -> String {
    format!("{}.{ARTIFACT_EXT}", morps_field::hex::encode(hash))
}

// ------------------------------------------------------------ the errors

/// Why a file is refused, by the rule of `docs/proof-format.md` §4, or why
/// a proof has no byte form.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FileError {
    /// §4 step 1: not a `MORPSP01` file.
    Magic,
    /// §4 step 2: the header names another artifact (refused before the stream).
    Artifact,
    /// §4 step 3: a public item of another length than a key's 32, or a
    /// key, its role's parameters and a state (`morps_core::transcript::is_public_len`).
    Public(usize),
    /// A section, or a length prefix, runs past the end of the file.
    Truncated(&'static str),
    /// §4 step 4, §3.3: a nonce element's high eight bytes are not zero
    /// (the query phase's, or a row round's).
    Nonce,
    /// §4 step 5: `n = 0` or `n > n_queries`.
    Count(usize),
    /// §4 step 6: the trailer is not exactly `n` columns and `n·L`
    /// siblings long.
    Tail {
        /// The length `n` and the shape give.
        expected: usize,
        /// The bytes left after the count.
        got: usize,
    },
    /// §4 step 7, §3.8: the deferred outputs' count is zero, or the bytes
    /// after it are not that many elements.
    Deferred {
        /// The count the file states.
        count: u32,
        /// The bytes left after the count.
        got: usize,
    },
    /// Writing, or building a [`FileShape`]: a value that is not the shape's (a
    /// stream, column or path of another length, a schedule without its nonce,
    /// a label too long for its prefix).
    Shape(String),
}

impl std::fmt::Display for FileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FileError::Magic => write!(f, "proof file: not MORPSP01"),
            FileError::Artifact => write!(f, "proof file: the header names another artifact"),
            FileError::Public(n) => write!(f, "proof file: a public item of {n} bytes"),
            FileError::Truncated(what) => write!(f, "proof file: truncated in the {what}"),
            FileError::Nonce => write!(f, "proof file: a nonce element's high half is not zero"),
            FileError::Count(n) => write!(f, "proof file: {n} columns"),
            FileError::Tail { expected, got } => {
                write!(f, "proof file: the trailer is {got} bytes after the count, the shape gives {expected}")
            }
            FileError::Deferred { count, got } => write!(f, "proof file: {count} deferred outputs, and {got} bytes after their count"),
            FileError::Shape(s) => write!(f, "proof file: {s}"),
        }
    }
}

impl std::error::Error for FileError {}

// ------------------------------------------------------ the shape it reads

/// What a reader holds before it reads a byte (`docs/proof-format.md` §4):
/// the artifact's hash, the schedule `S(A)`, the cap's length and the
/// opening record `O` — a column's symbols, the codeword's `log₂` and the
/// queries, the tape's (§3.4) — and the salt each column carries. Every
/// length but `n` follows from it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileShape {
    /// `H(A)`: the header must name it.
    pub artifact: Digest,
    /// `S(A)`, the `(tag, arity)` of each of the tape's reads, the query
    /// half's nonce last.
    pub schedule: Vec<(u8, u8)>,
    /// The cap's entries: the count of `Cap` reads in `A`.
    pub cap_len: usize,
    /// Committed rows: one symbol each in a column (the tape's leaf).
    pub n_rows: usize,
    /// The codeword's `log₂` (the tape's position bits).
    pub log_domain: usize,
    /// The query squeezes.
    pub n_queries: usize,
    /// Bytes of salt before each column's payload: 0, or [`SALT_BYTES`]
    /// when the tape's leaves are salted ([`QuerySet::salted`]).
    pub salt_bytes: usize,
}

impl FileShape {
    /// The shape of a proof read by the verifier `tape` of the artifact
    /// whose hash is `artifact` (`docs/zk-pads.md` §9.2: the system's
    /// elements stream elements): the stream off the tape, which ends on the
    /// opening's nonce, and `O` off its query set (`query`, and `dims` read
    /// off it, [`crate::security::OpeningDims::of_set`]), a column's salt
    /// present exactly when the query set's leaves are salted.
    ///
    /// # Errors
    ///
    /// If the schedule does not end on the nonce.
    pub fn of_tape(artifact: Digest, tape: &Tape, query: &QuerySet, dims: &OpeningDims) -> Result<Self, FileError> {
        let schedule: Vec<(u8, u8)> = tape.reads().filter_map(|e| e.read()).collect();
        let cap_len = schedule.iter().filter(|&&(t, _)| t == Cap::TAG).count();
        if schedule.last() != Some(&((Tag::PowNonce as u8), 1)) {
            return Err(FileError::Shape("the schedule does not end on the nonce".into()));
        }
        let salt_bytes = if query.salted { SALT_BYTES } else { 0 };
        Ok(Self::new(artifact, schedule, cap_len, salt_bytes, FileDims { n_rows: query.rows as usize, log_domain: dims.log_domain, n_queries: dims.n_queries }))
    }

    /// A shape from its parts, `salt_bytes` 0 or [`SALT_BYTES`].
    pub fn new(artifact: Digest, schedule: Vec<(u8, u8)>, cap_len: usize, salt_bytes: usize, FileDims { n_rows, log_domain, n_queries }: FileDims) -> Self {
        Self { artifact, schedule, cap_len, n_rows, log_domain, n_queries, salt_bytes }
    }

    /// Bytes of one column's leaf payload: sixteen a row.
    pub fn payload_bytes(&self) -> usize {
        16 * self.n_rows
    }

    /// The stream's bytes: sixteen an element of `S(A)`.
    pub fn stream_bytes(&self) -> usize {
        wire::stream_bytes(&self.schedule)
    }

    /// `L`, a column's sibling digests: `log_domain − log₂ cap_len`.
    pub fn path_len(&self) -> usize {
        self.log_domain - self.cap_len.trailing_zeros() as usize
    }

    /// **A proof's bytes** at `n` opened columns: its stream, sixteen bytes
    /// an element as the file stores it — each row round's grind nonce one
    /// element, a message like any other — less the query nonce's widening
    /// to an element (its eight high bytes, framing, §6), and its trailer's
    /// columns and paths. The file's framing — the header, the column
    /// count's four bytes and the query nonce's widening — is not counted.
    /// `None` past `usize`, or for a stream that ends on no nonce.
    #[cfg(any(test, feature = "testing"))]
    pub fn proof_bytes(&self, n: usize) -> Option<usize> {
        self.stream_bytes().checked_sub(8)?.checked_add(self.tail_bytes(n)?)
    }

    /// **The file's sections** (§3.1) at `n` columns and `d` deferred
    /// outputs, each `(segment, kind, bytes)`, in the order
    /// [`ProofFile::write`] writes and [`ProofFile::parse`] reads.
    pub fn sections(&self, header: &Header, n: usize, d: usize) -> impl Iterator<Item = (&'static str, &'static str, usize)> {
        use std::iter::{once, repeat_n};
        let column = once(("trailer", "salt", self.salt_bytes)).chain(repeat_n(("trailer", "symbol", ELEM_BYTES), self.n_rows));
        header
            .fields()
            .into_iter()
            .map(|(kind, len)| ("header", kind, len))
            .chain([("stream", "stream", self.stream_bytes()), ("trailer", "count", 4)])
            .chain(repeat_n(column, n).flatten())
            .chain(repeat_n(("trailer", "sibling", 32), n * self.path_len()))
            .chain((d > 0).then_some(("deferred", "count", 4)))
            .chain(repeat_n(("deferred", "output", ELEM_BYTES), d))
    }

    /// The trailer after the count, at `n` columns: `None` past `usize`
    /// (the artifact's numbers bound no product).
    fn tail_bytes(&self, n: usize) -> Option<usize> {
        let column = self.n_rows.checked_mul(16)?.checked_add(self.salt_bytes)?;
        let path = self.log_domain.checked_sub(self.cap_len.trailing_zeros() as usize)?;
        n.checked_mul(column)?.checked_add(n.checked_mul(path)?.checked_mul(32)?)
    }
}

/// The opening record `O` a [`FileShape`] is built from (§3.4), as its
/// fields of the same names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileDims {
    /// Committed rows.
    pub n_rows: usize,
    /// The codeword's `log₂`.
    pub log_domain: usize,
    /// The query squeezes.
    pub n_queries: usize,
}

// --------------------------------------------------------- the header

/// The run a file names (§3.1): the artifact whose verifier reads it, the
/// public item, and the label. The artifact's hash selects; the other two
/// are the transcript's first two absorbs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Header {
    /// `H(A)`.
    pub artifact: Digest,
    /// The key, or the key, the parameters and the state: 32 or 64 + 16 n_π bytes
    /// (`morps_core::channel::public_item`).
    pub public: Vec<u8>,
    /// The label.
    pub label: Vec<u8>,
}

/// A field of the [`Header`], in file order ([`Header::fields`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeaderField {
    /// The 8-byte magic, `MORPSP01`.
    Magic,
    /// The 32-byte hash of the artifact the proof is for.
    Artifact,
    /// The public item's length, a `u32`.
    PublicLength,
    /// The public item.
    Public,
    /// The label's length, a `u32`.
    LabelLength,
    /// The label.
    Label,
}

impl Header {
    /// The header's fields in file order (§3.1), each with its byte length.
    pub fn fields(&self) -> [(&'static str, usize); 6] {
        [("magic", MAGIC.len()), ("artifact", 32), ("public length", 4), ("public", self.public.len()), ("label length", 4), ("label", self.label.len())]
    }

    /// The header's bytes, the stream's offset: the sum of [`Header::fields`].
    pub fn byte_len(&self) -> usize {
        self.fields().iter().map(|&(_, n)| n).sum()
    }

    /// Where `field` starts.
    pub fn offset(&self, field: HeaderField) -> usize {
        self.fields()[..field as usize].iter().map(|&(_, n)| n).sum()
    }

    /// Append the header (§3.1) to `out`.
    ///
    /// # Errors
    ///
    /// A public item of no admitted length ([`FileError::Public`]), or a
    /// label too long for its prefix.
    pub fn encode(&self, out: &mut Writer) -> Result<(), FileError> {
        if !morps_core::transcript::is_public_len(self.public.len()) {
            return Err(FileError::Public(self.public.len()));
        }
        let label_len = u32::try_from(self.label.len()).map_err(|_| FileError::Shape("a label over 4 GiB".into()))?;
        out.bytes(&MAGIC);
        out.bytes(&self.artifact);
        out.u32(self.public.len() as u32);
        out.bytes(&self.public);
        out.u32(label_len);
        out.bytes(&self.label);
        Ok(())
    }

    /// Read a header naming `artifact`, by §4's steps 1–3: the magic, the
    /// artifact's hash, then the two lengths, each checked against what
    /// remains.
    fn decode(r: &mut Reader<'_>, artifact: &Digest) -> Result<Self, FileError> {
        if Self::read_artifact(r)? != *artifact {
            return Err(FileError::Artifact);
        }
        let public_len = r.u32().ok_or(FileError::Truncated("public item's length"))? as usize;
        if !morps_core::transcript::is_public_len(public_len) {
            return Err(FileError::Public(public_len));
        }
        let public = r.take(public_len).ok_or(FileError::Truncated("public item"))?.to_vec();
        let label_len = r.u32().ok_or(FileError::Truncated("label's length"))? as usize;
        let label = r.take(label_len).ok_or(FileError::Truncated("label"))?.to_vec();
        Ok(Header { artifact: *artifact, public, label })
    }

    /// §4 steps 1–2 up to the comparison: the magic, then the hash.
    fn read_artifact(r: &mut Reader<'_>) -> Result<Digest, FileError> {
        if r.take(MAGIC.len()).ok_or(FileError::Magic)? != MAGIC {
            return Err(FileError::Magic);
        }
        r.array().ok_or(FileError::Truncated("artifact hash"))
    }

    /// Which artifact reads `bytes` (§4 steps 1–2): the magic, then the header's
    /// artifact hash, by which a reader holding many artifacts picks one.
    /// [`ProofFile::parse`] checks it again.
    ///
    /// # Errors
    ///
    /// [`FileError::Magic`], or [`FileError::Truncated`] in the hash.
    pub fn artifact_of(bytes: &[u8]) -> Result<Digest, FileError> {
        Self::read_artifact(&mut Reader::new(bytes))
    }
}

// ------------------------------------------------------------ the file

/// A proof as its file carries it: the stream of every element the
/// verifier's schedule reads, the decoded trailer (`O` the PCS's trailer
/// type), and the deferred outputs a parent's prover reads in place of
/// evaluating them (§3.8). The header is the caller's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProofFile<O = Opened> {
    /// `S(A)`'s elements, sixteen bytes apiece, in order.
    pub stream: Vec<u8>,
    /// The trailer.
    pub opened: O,
    /// The deferred outputs (§3.8), unauthenticated and read by no
    /// verifier: empty when the file carries none.
    pub deferred: Vec<F128>,
}

impl ProofFile<Opened> {
    /// Write the file (§3.1): `header`, then the stream and the trailer, under
    /// `shape`, each column's salt its first [`FileShape::salt_bytes`].
    ///
    /// # Errors
    ///
    /// Anything not the shape's: a stream, column or path of another length, `n` out of range, a
    /// nonce with a high half, a public item of another length, a header naming
    /// another artifact, a salt the shape does not carry (a nonzero one in an
    /// unsalted shape).
    pub fn write(&self, header: &Header, shape: &FileShape) -> Result<Vec<u8>, FileError> {
        if header.artifact != shape.artifact {
            return Err(FileError::Artifact);
        }
        let n = self.opened.columns.len();
        let tail = shape.tail_bytes(n).ok_or_else(|| FileError::Shape("a trailer past usize".into()))?;
        let deferred = u32::try_from(self.deferred.len()).map_err(|_| FileError::Shape("over 2^32 deferred outputs".into()))?;
        let mut out = Writer::with_capacity(header.byte_len() + self.stream.len() + 4 + tail + 4 + ELEM_BYTES * self.deferred.len());
        header.encode(&mut out)?;
        if self.stream.len() != shape.stream_bytes() {
            return Err(FileError::Shape(format!("a stream of {} bytes, the schedule reads {}", self.stream.len(), shape.stream_bytes())));
        }
        check_nonces(&self.stream, &shape.schedule)?;
        if n == 0 || n > shape.n_queries {
            return Err(FileError::Count(n));
        }
        if self.opened.siblings.len() != n * shape.path_len() {
            return Err(FileError::Shape(format!("{} siblings for {n} columns of {} levels", self.opened.siblings.len(), shape.path_len())));
        }
        out.bytes(&self.stream);
        out.u32(n as u32);
        for (i, c) in self.opened.columns.iter().enumerate() {
            if c.symbols.len() != shape.n_rows {
                return Err(FileError::Shape(format!("column {i} holds {} symbols, not {}", c.symbols.len(), shape.n_rows)));
            }
            let (salt, unsent) = c.salt.split_at(shape.salt_bytes);
            if unsent.iter().any(|&b| b != 0) {
                return Err(FileError::Shape(format!("column {i} carries a salt this mode's file has no room for")));
            }
            out.bytes(salt);
            out.bytes(F128::as_bytes(&c.symbols));
        }
        for d in &self.opened.siblings {
            out.bytes(d);
        }
        if deferred > 0 {
            out.u32(deferred);
            self.deferred.iter().for_each(|&v| out.f128(v));
        }
        Ok(out.into_vec())
    }

    /// Read a file under `shape` by §4's steps: the magic; the artifact's hash,
    /// before the stream; the header's two lengths, each checked against what
    /// remains; the stream, exactly `S(A)`'s length, its nonce's high half
    /// zero; `n`; the trailer, `n` columns and `n·L` siblings, decoded
    /// with each `P`-row symbol embedded from its `w` bits, each salt the
    /// shape's (zero-filled past [`FileShape::salt_bytes`]); then the end of the
    /// file, or the deferred outputs, a count `d ≥ 1` and exactly `d`
    /// elements (§3.8). The stream is not decoded.
    ///
    /// # Errors
    ///
    /// The first rule the bytes break ([`FileError`]).
    pub fn parse(bytes: &[u8], shape: &FileShape) -> Result<(Header, Self), FileError> {
        let mut b = Reader::new(bytes);
        let header = Header::decode(&mut b, &shape.artifact)?;
        let stream = b.take(shape.stream_bytes()).ok_or(FileError::Truncated("stream"))?.to_vec();
        check_nonces(&stream, &shape.schedule)?;
        let n = b.u32().ok_or(FileError::Truncated("column count"))? as usize;
        if n == 0 || n > shape.n_queries {
            return Err(FileError::Count(n));
        }
        let expected = shape.tail_bytes(n).ok_or_else(|| FileError::Shape(format!("a trailer of {n} columns past usize")))?;
        if b.left() < expected {
            return Err(FileError::Tail { expected, got: b.left() });
        }
        let mut columns = Vec::with_capacity(n);
        for _ in 0..n {
            let mut salt = [0u8; SALT_BYTES];
            salt[..shape.salt_bytes].copy_from_slice(b.take(shape.salt_bytes).ok_or(FileError::Truncated("columns"))?);
            let payload = b.take(shape.payload_bytes()).ok_or(FileError::Truncated("columns"))?;
            columns.push(ColumnData { salt, symbols: decode_symbols(shape.n_rows, payload) });
        }
        let siblings = (0..n * shape.path_len()).map(|_| b.array().ok_or(FileError::Truncated("siblings"))).collect::<Result<Vec<Digest>, FileError>>()?;
        let deferred = decode_deferred(&mut b)?;
        Ok((header, Self { stream, opened: Opened { columns, siblings }, deferred }))
    }
}

/// §3.8: the deferred outputs, what is left of the file: none, or a count
/// `d ≥ 1` and exactly `d` elements.
fn decode_deferred(b: &mut Reader<'_>) -> Result<Vec<F128>, FileError> {
    if b.left() == 0 {
        return Ok(Vec::new());
    }
    let count = b.u32().ok_or(FileError::Truncated("deferred outputs' count"))?;
    let got = b.left();
    if count == 0 || (count as usize).checked_mul(ELEM_BYTES) != Some(got) {
        return Err(FileError::Deferred { count, got });
    }
    Ok((0..count).map(|_| b.f128().expect("the count's elements are there")).collect())
}

/// §3.3: every nonce — the query phase's, the stream's last element, and
/// each row round's (`FoldNonce`) — is a widened `u64`, so its high eight
/// bytes are zero. The schedule says which elements they are.
fn check_nonces(stream: &[u8], schedule: &[(u8, u8)]) -> Result<(), FileError> {
    stream.len().checked_sub(ELEM_BYTES).ok_or(FileError::Shape("a stream with no nonce".into()))?;
    let mut at = 0usize;
    for &(tag, arity) in schedule {
        if (tag == (Tag::PowNonce as u8) || tag == (Tag::FoldNonce as u8)) && stream[at + 8..at + ELEM_BYTES].iter().any(|&x| x != 0) {
            return Err(FileError::Nonce);
        }
        at += ELEM_BYTES * arity as usize;
    }
    Ok(())
}

/// A column's leaf payload of `n_rows` symbols, decoded: each symbol read as
/// its sixteen bytes. Every byte string of that length decodes.
fn decode_symbols(n_rows: usize, payload: &[u8]) -> Vec<F128> {
    let mut b = Reader::new(payload);
    (0..n_rows).map(|_| b.f128()).collect::<Option<Vec<F128>>>().expect("the payload is the record's length")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(salt_bytes: usize) -> FileShape {
        let schedule = vec![(Cap::TAG, 2), (Cap::TAG, 2), (0x0C, 2), ((Tag::PowNonce as u8), 1)];
        FileShape::new([7; 32], schedule, 2, salt_bytes, FileDims { n_rows: 4, log_domain: 4, n_queries: 3 })
    }

    fn file() -> ProofFile {
        let p = F128::from_u128;
        let l = |k: u128| F128::from_u128(k << 70 | k);
        let cols = vec![([1u8; 16], vec![p(3), p(5), l(7), l(9)]), ([2u8; 16], vec![p(11), p(13), l(15), l(17)])];
        let siblings = (0..2 * 3).map(|k| [k as u8; 32]).collect();
        let stream = (0..7u128).flat_map(|k| F128::from_u128(k + 1).to_le_bytes()).collect();
        ProofFile { stream, opened: Opened::from_parts(cols, siblings), deferred: Vec::new() }
    }

    fn header() -> Header {
        Header { artifact: [7; 32], public: vec![9; 64], label: b"toy".to_vec() }
    }

    /// Both ways round, with §3.1's sizes.
    #[test]
    fn a_file_round_trips() {
        let (f, sh) = (file(), shape(SALT_BYTES));
        let bytes = f.write(&header(), &sh).expect("writes");
        let payload = 4 * 16;
        assert_eq!(bytes.len(), 8 + 32 + 4 + 64 + 4 + 3 + 7 * 16 + 4 + 2 * (16 + payload) + 2 * 3 * 32);
        assert_eq!(sh.sections(&header(), 2, 0).map(|(_, _, len)| len).sum::<usize>(), bytes.len(), "the sections are the file");
        let (h, g) = ProofFile::parse(&bytes, &sh).expect("parses");
        assert_eq!((&h, &g), (&header(), &f));
        assert_eq!(Header::artifact_of(&bytes), Ok(sh.artifact), "the header names its artifact");
        assert_eq!(g.write(&h, &sh).expect("writes"), bytes);
    }

    /// A plain layout's file (a clear level's): the same framing with no
    /// salt, so 16 bytes shorter a column; its columns parse with zero salts,
    /// and a column that carries one has no byte form.
    #[test]
    fn a_plain_file_carries_no_salt() {
        let unsalted = |mut f: ProofFile| {
            f.opened.columns.iter_mut().for_each(|c| c.salt = [0; SALT_BYTES]);
            f
        };
        let (f, sh) = (unsalted(file()), shape(0));
        let bytes = f.write(&header(), &sh).expect("writes");
        let salted = f.write(&header(), &shape(SALT_BYTES)).expect("writes salted");
        assert_eq!(salted.len() - bytes.len(), 2 * SALT_BYTES, "one salt a column");
        let (h, g) = ProofFile::parse(&bytes, &sh).expect("parses");
        assert_eq!((&h, &g), (&header(), &f));
        assert_eq!(g.write(&h, &sh).expect("writes"), bytes);
        assert!(matches!(ProofFile::parse(&salted, &sh), Err(FileError::Deferred { .. })), "a salted file under Plain");
        assert_eq!(ProofFile::parse(&bytes, &shape(SALT_BYTES)), Err(FileError::Tail { expected: 352, got: 320 }), "an unsalted file under Hiding");
        assert!(matches!(file().write(&header(), &sh), Err(FileError::Shape(_))), "a salted column under Plain");
    }

    /// **The writer refuses what is off the shape**, each by its rule: a
    /// header naming another artifact, a public item of another length, a
    /// stream of another length, no column and more columns than queries,
    /// siblings for another count, a column of another height.
    #[test]
    fn the_writer_refuses_what_is_off_its_shape() {
        let (f, sh) = (file(), shape(SALT_BYTES));
        let other = Header { artifact: [8; 32], ..header() };
        assert_eq!(f.write(&other, &sh), Err(FileError::Artifact));
        assert_eq!(f.write(&Header { public: vec![9; 40], ..header() }, &sh), Err(FileError::Public(40)));
        let edited = |edit: &dyn Fn(&mut ProofFile)| {
            let mut g = file();
            edit(&mut g);
            g.write(&header(), &sh)
        };
        assert!(matches!(edited(&|g| g.stream.truncate(6 * 16)), Err(FileError::Shape(s)) if s.starts_with("a stream of")));
        assert_eq!(edited(&|g| g.opened = Opened::from_parts(Vec::new(), Vec::new())), Err(FileError::Count(0)));
        // The shape's three queries, and four columns.
        let four = |g: &mut ProofFile| {
            let c = g.opened.columns().map(|(s, y)| (*s, y.to_vec())).chain([([3u8; 16], vec![F128::ONE; 4]), ([4u8; 16], vec![F128::ONE; 4])]);
            g.opened = Opened::from_parts(c.collect(), vec![[0; 32]; 12]);
        };
        assert_eq!(edited(&four), Err(FileError::Count(4)));
        assert!(matches!(edited(&|g| g.opened.siblings.pop().map(drop).unwrap_or_default()), Err(FileError::Shape(s)) if s.contains("siblings for")));
        assert!(matches!(edited(&|g| g.opened.columns[0].symbols.pop().map(drop).unwrap_or_default()), Err(FileError::Shape(s)) if s.contains("symbols, not")));
    }

    /// **The deferred outputs** (§3.8): a count and that many elements
    /// after the siblings, both ways round; the file without them is the
    /// same file cut there; a count of zero, a cut and a byte more are each
    /// refused by their rule, never a panic.
    #[test]
    fn the_deferred_outputs_follow_the_siblings() {
        let (mut f, sh) = (file(), shape(SALT_BYTES));
        let bare = f.write(&header(), &sh).expect("writes");
        f.deferred = vec![F128::from_u128(5), F128::from_u128(1 << 127)];
        let bytes = f.write(&header(), &sh).expect("writes");
        assert_eq!((bytes.len(), &bytes[..bare.len()]), (bare.len() + 4 + 2 * 16, &bare[..]));
        assert_eq!(sh.sections(&header(), 2, 2).map(|(_, _, len)| len).sum::<usize>(), bytes.len(), "the sections are the file");
        let (h, g) = ProofFile::parse(&bytes, &sh).expect("parses");
        assert_eq!((&h, &g), (&header(), &f));
        assert_eq!(g.write(&h, &sh).expect("writes"), bytes);
        for cut in bare.len() + 1..bytes.len() {
            assert!(matches!(ProofFile::parse(&bytes[..cut], &sh), Err(FileError::Truncated(_) | FileError::Deferred { .. })), "cut at {cut}");
        }
        assert_eq!(ProofFile::parse(&[&bytes[..], &[0]].concat(), &sh), Err(FileError::Deferred { count: 2, got: 33 }));
        assert_eq!(ProofFile::parse(&[&bare[..], &[0; 4]].concat(), &sh), Err(FileError::Deferred { count: 0, got: 0 }));
    }

    /// An artifact is stored under its hash.
    #[test]
    fn an_artifact_is_named_by_its_hash() {
        let mut h = [0u8; 32];
        h[0] = 0xAB;
        h[31] = 0x05;
        let name = artifact_file_name(&h);
        assert_eq!(name.len(), 64 + 1 + ARTIFACT_EXT.len());
        assert!(name.starts_with("ab00") && name.ends_with("05.morpsa"), "{name}");
    }

    /// Every length is checked, the nonce's high half, the count, and the
    /// artifact before the stream.
    #[test]
    fn a_file_off_its_shape_is_refused() {
        let (f, sh) = (file(), shape(SALT_BYTES));
        let bytes = f.write(&header(), &sh).expect("writes");
        for cut in 0..bytes.len() {
            let r = ProofFile::parse(&bytes[..cut], &sh);
            assert!(matches!(r, Err(FileError::Magic | FileError::Truncated(_) | FileError::Tail { .. })), "cut at {cut}: {r:?}");
        }
        // The peek reads the magic and the hash, and no further.
        let hash_end = header().offset(HeaderField::PublicLength);
        assert_eq!(Header::artifact_of(&bytes[..hash_end]), Ok(sh.artifact));
        assert_eq!(Header::artifact_of(&bytes[..hash_end - 1]), Err(FileError::Truncated("artifact hash")));
        assert_eq!(Header::artifact_of(&bytes[..MAGIC.len() - 1]), Err(FileError::Magic));
        let mut magic = bytes.clone();
        magic[7] ^= 1;
        assert_eq!(Header::artifact_of(&magic), Err(FileError::Magic));
        let mut long = bytes.clone();
        long.push(0);
        assert_eq!(ProofFile::parse(&long, &sh), Err(FileError::Truncated("deferred outputs' count")));
        let mut other = sh.clone();
        other.artifact[0] ^= 1;
        assert_eq!(ProofFile::parse(&bytes, &other), Err(FileError::Artifact));
        // A public item of 33 bytes, neither a key nor a key and a state (as
        // Python's `public-of-33`).
        let mut public = bytes.clone();
        let at = header().offset(HeaderField::PublicLength);
        public[at..at + 4].copy_from_slice(&33u32.to_le_bytes());
        assert_eq!(ProofFile::parse(&public, &sh), Err(FileError::Public(33)));
        let stream_at = header().byte_len();
        let mut nonce = bytes.clone();
        nonce[stream_at + 6 * 16 + 8] = 1;
        assert_eq!(ProofFile::parse(&nonce, &sh), Err(FileError::Nonce));
        let mut zero = bytes.clone();
        zero[stream_at + 7 * 16..stream_at + 7 * 16 + 4].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(ProofFile::parse(&zero, &sh), Err(FileError::Count(0)));
        zero[stream_at + 7 * 16..stream_at + 7 * 16 + 4].copy_from_slice(&4u32.to_le_bytes());
        assert_eq!(ProofFile::parse(&zero, &sh), Err(FileError::Count(4)));
    }

    /// **A trailer whose length is past `usize` is refused, not a panic**: a
    /// shape of `2^43` rows a column and `2^20` queries, which the table
    /// layer admits (`[q, rows]` fits), at a count of `2^20` columns.
    #[test]
    fn a_trailer_past_usize_is_refused() {
        let sh = FileShape::new(
            [7; 32],
            vec![(Cap::TAG, 2), ((Tag::PowNonce as u8), 1)],
            1,
            SALT_BYTES,
            FileDims { n_rows: 1 << 43, log_domain: 21, n_queries: 1 << 20 },
        );
        let mut w = Writer::with_capacity(0);
        header().encode(&mut w).expect("the header");
        let mut bytes = w.into_vec();
        bytes.extend([0u8; 3 * 16]);
        bytes.extend((1u32 << 20).to_le_bytes());
        assert!(matches!(ProofFile::parse(&bytes, &sh), Err(FileError::Shape(_))), "{:?}", ProofFile::parse(&bytes, &sh));
    }
}
