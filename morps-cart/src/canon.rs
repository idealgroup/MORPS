//! Canonical bytes and content hashing (§8).
//!
//! A matrix's identity has to survive being moved between files. The same
//! matrix emitted twice lands on different pool ids, different string ids, and
//! a different position in the `MTRX` section, so the record itself is not an
//! identity. The canonical form is the expression tree with pool ids replaced
//! by values (§5.1): names are metadata, and the loader has already refused
//! anything not in normal form, so serializing a node is its canonical
//! encoding. There is no sort but `Sum`'s, no folding and no truncation.

use morps_field::ZipEq;
use morps_hash::Sponge;

use crate::affine::Affine;
use crate::matrix::Matrix;
use crate::node::{Amounts, Kind, Node};

/// Version of the canonical encoding itself, first byte of every canonical
/// form. Distinct from the file's format version: the encoding could change
/// without the file changing, and a consumer that stored a hash needs to know
/// which encoding produced it.
pub const CANON_VERSION: u8 = 2;

/// Domain separation for [`Matrix::content_hash`].
pub const HASH_DOMAIN: &[u8] = b"CART/matrix/v5\x00";

/// **Where canonical bytes go**: a vector ([`Matrix::canonical_bytes`]) or
/// straight into the hash ([`Matrix::content_hash`]), so hashing a matrix
/// never holds its canonical form.
trait Sink {
    fn put(&mut self, bytes: &[u8]);
}

impl Sink for Vec<u8> {
    fn put(&mut self, bytes: &[u8]) {
        self.extend_from_slice(bytes);
    }
}

/// SHA3-256 fed through a buffer: the encoding writes a few bytes at a
/// time, and the hasher's per-call overhead would otherwise dominate.
struct Hashing {
    hash: Sponge,
    buf: Vec<u8>,
}

impl Hashing {
    const FLUSH: usize = 1 << 16;

    fn new(domain: &[u8]) -> Self {
        let mut hash = Sponge::new();
        hash.absorb(domain);
        Self { hash, buf: Vec::with_capacity(Self::FLUSH) }
    }

    fn finish(mut self) -> [u8; 32] {
        self.hash.absorb(&self.buf);
        self.hash.finalize_sha3()
    }
}

impl Sink for Hashing {
    fn put(&mut self, bytes: &[u8]) {
        if self.buf.len() + bytes.len() > Self::FLUSH {
            self.hash.absorb(&self.buf);
            self.buf.clear();
            if bytes.len() > Self::FLUSH {
                self.hash.absorb(bytes);
                return;
            }
        }
        self.buf.extend_from_slice(bytes);
    }
}

fn put_u32(out: &mut impl Sink, v: u32) {
    out.put(&v.to_le_bytes());
}

/// What every node's encoding shares: the matrix's canonical header, for a
/// `Frob` child's "as a matrix on the same spaces", and that child's hash
/// where it is known, which the `Frob` writes. A matrix has at most one
/// `Frob` ([`top_frob`], `docs/cart-format.md` §5.5).
struct Header<'b>(&'b [u8], Option<&'b [u8; 32]>);

fn put_set(out: &mut impl Sink, ranges: &[u32]) {
    put_u32(out, (ranges.len() / 2) as u32);
    for &x in ranges {
        put_u32(out, x);
    }
}

fn put_node(out: &mut impl Sink, n: &Node<'_>, h: &Header<'_>) {
    match &n.kind {
        Kind::Ntt(e) => {
            let d = e.desc();
            out.put(&[0x01]);
            put_u32(out, d.log_msg);
            put_u32(out, d.log_code);
            put_u32(out, d.domain);
        }
        Kind::Frob(child, _) => {
            debug_assert_eq!(child.cols.first(), Some(&(morps_field::LOG_PACKING as u32)));
            out.put(&[0x02]);
            out.put(&h.1.copied().unwrap_or_else(|| hash_of(h.0, child, None)));
        }
        Kind::Csr(c) => {
            // Row by row, every value inline: the row table's encoding and
            // the exception list are storage.
            out.put(&[0x03]);
            put_u32(out, c.n_rows());
            let mut cursor = 0usize;
            c.for_rows(|row, s, e| {
                put_u32(out, row as u32);
                put_u32(out, (e - s) as u32);
                for k in s..e {
                    let (col, value) = c.column_value(k, &mut cursor);
                    put_u32(out, col);
                    out.put(&value.to_le_bytes());
                }
            });
        }
        Kind::RunList(runs) => {
            out.put(&[0x04]);
            put_u32(out, (runs.len() / 3) as u32);
            for &x in *runs {
                put_u32(out, x);
            }
        }
        Kind::Outer { rows, cols } => {
            out.put(&[0x05]);
            put_set(out, rows.0);
            put_set(out, cols.0);
        }
        Kind::Rot { block, amounts, .. } => {
            out.put(&[0x06]);
            put_u32(out, *block);
            match amounts {
                Amounts::Constant(s) => {
                    out.put(&[0x00]);
                    put_u32(out, *s);
                }
                Amounts::Table(t) => {
                    out.put(&[0x01]);
                    for &s in *t {
                        put_u32(out, s);
                    }
                }
            }
        }
        Kind::Id => out.put(&[0x07]),
        Kind::Phi => {
            out.put(&[0x08]);
            put_u32(out, morps_field::PACKING as u32);
        }
        Kind::UntwistedDuals => {
            out.put(&[0x09]);
            put_u32(out, morps_field::PACKING as u32);
        }
        Kind::Kron { hi, lo, split_rows, split_cols, .. } => {
            out.put(&[0x0a]);
            put_u32(out, *split_rows);
            put_u32(out, *split_cols);
            put_node(out, hi, h);
            put_node(out, lo, h);
        }
        Kind::Sum(a, b) => {
            // Operands sorted by bytes: `A + B` and `B + A` are one node.
            let (mut x, mut y) = (Vec::new(), Vec::new());
            put_node(&mut x, a, h);
            put_node(&mut y, b, h);
            let (first, second) = if x <= y { (x, y) } else { (y, x) };
            out.put(&[0x0b]);
            out.put(&first);
            out.put(&second);
        }
        Kind::Affine(n) => {
            // The map's description, every value a `u32`; `bits` is the
            // spaces'.
            out.put(&[0x0d]);
            match &n.map {
                Affine::Map(m) => {
                    out.put(&[0x00]);
                    put_u32(out, m.offset as u32);
                    put_u32(out, m.fields.len() as u32);
                    for f in &m.fields {
                        for v in [f.lg, f.lo, f.extent, f.stride] {
                            put_u32(out, v as u32);
                        }
                    }
                }
                Affine::Pair(a, b) => {
                    out.put(&[0x01]);
                    put_u32(out, a.offset as u32);
                    put_u32(out, b.offset as u32);
                    put_u32(out, a.fields.len() as u32);
                    for (f, g) in a.fields.iter().zip_eq(&b.fields) {
                        for v in [f.lg, f.lo, f.extent, f.stride, g.stride] {
                            put_u32(out, v as u32);
                        }
                    }
                }
            }
        }
        Kind::Relabel { perm, body, group_start, group_len, .. } => {
            out.put(&[0x0c]);
            put_u32(out, *group_start);
            put_u32(out, *group_len);
            put_node(out, perm, h);
            put_node(out, body, h);
        }
    }
}

/// The content hash of `node` as a matrix whose canonical header is
/// `header`, its top `Frob`'s child hashing to `frob` where given.
fn hash_of(header: &[u8], node: &Node<'_>, frob: Option<&[u8; 32]>) -> [u8; 32] {
    let mut h = Hashing::new(HASH_DOMAIN);
    h.put(header);
    put_node(&mut h, node, &Header(header, frob));
    h.finish()
}

/// A matrix's **top `Frob`**, its root or a root `Sum`'s first term, as
/// the child's node and record: the `Frob` whose child's hash a file can
/// already hold ([`content_hashes`]).
fn top_frob<'n, 'a>(m: &'n Matrix<'a>) -> Option<(&'n Node<'a>, u32)> {
    let (nodes, root) = (m.artifact().nodes, m.rec().root as usize);
    let (frob, rec) = if let Kind::Sum(first, _) = &m.root().kind { (&**first, nodes[root].a as usize) } else { (m.root(), root) };
    let Kind::Frob(child, _) = &frob.kind else { return None };
    Some((child, nodes[rec].a))
}

/// **Every matrix's content hash** of a file, in matrix order: each
/// [`Matrix::content_hash`], with a top `Frob`'s child (`top_frob`)
/// hashed once where another matrix of the file is that child as a matrix
/// — its root the child's node, its canonical header the `Frob`'s — since
/// the `Frob` writes that matrix's hash (`docs/cart-format.md` §8).
///
/// # Errors
///
/// A matrix of the file that does not resolve ([`crate::Artifact::matrix`]).
pub fn content_hashes(a: &crate::Artifact<'_>) -> crate::Result<Vec<[u8; 32]>> {
    let ms = (0..a.matrices.len() as u32).map(|id| a.matrix(id)).collect::<crate::Result<Vec<_>>>()?;
    let headers: Vec<Vec<u8>> = ms.iter().map(Matrix::header).collect();
    let tops: Vec<_> = ms.iter().map(top_frob).collect();
    let plain: Vec<Option<[u8; 32]>> = ms.iter().zip_eq(&headers).zip_eq(&tops).map(|((m, h), t)| t.is_none().then(|| hash_of(h, m.root(), None))).collect();
    let field = |h: &[u8], (node, k): (&Node<'_>, u32)| {
        let same = ms.iter().zip_eq(&headers).zip_eq(&plain).find_map(|((n, g), f)| f.filter(|_| n.rec().root == k && g.as_slice() == h));
        same.unwrap_or_else(|| hash_of(h, node, None))
    };
    let each = ms.iter().zip_eq(&headers).zip_eq(tops.iter().zip_eq(&plain));
    Ok(each.map(|((m, h), (top, plain))| plain.unwrap_or_else(|| hash_of(h, m.root(), Some(&field(h, top.expect("a top Frob")))))).collect())
}

impl Matrix<'_> {
    fn header(&self) -> Vec<u8> {
        let a = self.artifact();
        let rec = self.rec();
        let mut out = Vec::new();
        out.put(&[CANON_VERSION]);
        // Both spaces, as their block widths in declaration order — the
        // order is the bit layout, so it is structure, not presentation.
        for space in [rec.row_space, rec.col_space] {
            let blocks = a.space_blocks(space);
            put_u32(&mut out, blocks.len() as u32);
            for b in blocks {
                put_u32(&mut out, b.log_size);
            }
        }
        // Replication pairs, sorted: which block pairs with which is a set.
        let mut repls: Vec<(u32, u32)> = self.repls().iter().map(|r| (r.row_block, r.col_block)).collect();
        repls.sort_unstable();
        put_u32(&mut out, repls.len() as u32);
        for (r, c) in repls {
            put_u32(&mut out, r);
            put_u32(&mut out, c);
        }
        out
    }

    /// The bytes a consumer hashes to pin this matrix (§5.1).
    ///
    /// **\[pin\] What this guarantees.** Within a terminal kind the bytes are
    /// a function of the linear map on the declared index spaces; across
    /// kinds and across expressions they are not, and the catalog
    /// (`docs/matrix-catalog.md`) pins the expression per matrix class. The
    /// encoding is versioned by its first byte ([`CANON_VERSION`]).
    #[cfg(any(test, feature = "testing"))]
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let header = self.header();
        let mut out = header.clone();
        put_node(&mut out, self.root(), &Header(&header, None));
        out
    }

    /// For a `Frob` root, or a root `Sum` whose first term is a `Frob`
    /// (`top_frob`), the content hash this matrix would have were that
    /// `Frob`'s field form, as a matrix on the same spaces, to hash to
    /// `child` (`docs/cart-format.md` §5.5): [`Self::content_hash`] exactly
    /// when it does, the field form not hashed. `None` for any other root.
    pub fn content_hash_over(&self, child: &[u8; 32]) -> Option<[u8; 32]> {
        top_frob(self).map(|_| hash_of(&self.header(), self.root(), Some(child)))
    }

    /// For a root `Sum`, the content hash its second term would have as a
    /// matrix on the same spaces; `None` for any other root.
    pub fn sum_tail_hash(&self) -> Option<[u8; 32]> {
        let Kind::Sum(_, tail) = &self.root().kind else { return None };
        Some(hash_of(&self.header(), tail, None))
    }

    /// SHA3-256 over [`HASH_DOMAIN`] followed by `Matrix::canonical_bytes`,
    /// written straight into the hash, never held.
    pub fn content_hash(&self) -> [u8; 32] {
        hash_of(&self.header(), self.root(), None)
    }
}
