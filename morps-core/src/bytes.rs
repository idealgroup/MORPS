//! A little-endian byte cursor and its writer, for a byte format's codec
//! (the proof file's, `morps_artifact::file`, and the artifacts',
//! [`crate::artifact`] and `morps_artifact::artifact`). The [`Reader`] returns `None`
//! past the end and never reads part of a value; each format maps that to
//! its own typed refusal, through a [`Need`] or by hand, and checks its rules
//! with [`ensure`]. Elements are sixteen bytes in [`F128::to_le_bytes`]'s
//! order.

use crate::F128;
use morps_field::ELEM_BYTES;

/// Bytes appended in order, integers little-endian.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Writer(Vec<u8>);

impl Writer {
    /// An empty writer with room for `n` bytes.
    pub fn with_capacity(n: usize) -> Self {
        Self(Vec::with_capacity(n))
    }

    /// One byte.
    pub fn u8(&mut self, v: u8) {
        self.0.push(v);
    }

    /// Two bytes.
    pub fn u16(&mut self, v: u16) {
        self.bytes(&v.to_le_bytes());
    }

    /// Four bytes.
    pub fn u32(&mut self, v: u32) {
        self.bytes(&v.to_le_bytes());
    }

    /// Sixteen bytes ([`F128::to_le_bytes`]).
    pub fn f128(&mut self, v: F128) {
        self.bytes(&v.to_le_bytes());
    }

    /// `b` as it is.
    pub fn bytes(&mut self, b: &[u8]) {
        self.0.extend_from_slice(b);
    }

    /// The bytes written.
    pub fn into_vec(self) -> Vec<u8> {
        self.0
    }
}

/// A cursor over `b`: each read takes the next bytes, or `None` and moves
/// nothing if fewer are left.
#[derive(Clone, Debug)]
pub struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    /// A cursor at the start of `b`.
    pub fn new(b: &'a [u8]) -> Self {
        Self { b, at: 0 }
    }

    /// The next `n` bytes; `None` past the end, never a panic and never a
    /// partial read.
    pub fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.at.checked_add(n)?;
        let out = self.b.get(self.at..end)?;
        self.at = end;
        Some(out)
    }

    /// The next `N` bytes as an array.
    pub fn array<const N: usize>(&mut self) -> Option<[u8; N]> {
        self.take(N).map(|s| s.try_into().expect("N bytes"))
    }

    /// One byte.
    pub fn u8(&mut self) -> Option<u8> {
        self.array::<1>().map(|[v]| v)
    }

    /// Two bytes.
    pub fn u16(&mut self) -> Option<u16> {
        self.array().map(u16::from_le_bytes)
    }

    /// Four bytes.
    pub fn u32(&mut self) -> Option<u32> {
        self.array().map(u32::from_le_bytes)
    }

    /// Sixteen bytes ([`F128::from_le_bytes`]).
    pub fn f128(&mut self) -> Option<F128> {
        self.array::<ELEM_BYTES>().map(F128::from_le_bytes)
    }

    /// The bytes not yet read.
    pub fn left(&self) -> usize {
        self.b.len() - self.at
    }
}

/// `ok`, else the refusal `err()`.
pub fn ensure<E>(ok: bool, err: impl FnOnce() -> E) -> Result<(), E> {
    if ok { Ok(()) } else { Err(err()) }
}

/// A [`Reader`] whose read past the end is the refusal `short(what)`, `what`
/// the part last named by [`Need::at`] (empty before any).
pub struct Need<'a, E>(pub Reader<'a>, fn(&str) -> E, &'static str);

impl<'a, E> Need<'a, E> {
    /// A cursor at the start of `b`, refusing a short read with `short`.
    pub fn new(b: &'a [u8], short: fn(&str) -> E) -> Self {
        Self(Reader::new(b), short, "")
    }

    /// The next reads are of `what`.
    pub fn at(&mut self, what: &'static str) -> &mut Self {
        self.2 = what;
        self
    }

    /// `f`'s read, or the refusal.
    pub fn read<T>(&mut self, f: impl FnOnce(&mut Reader<'a>) -> Option<T>) -> Result<T, E> {
        f(&mut self.0).ok_or_else(|| (self.1)(self.2))
    }

    /// One byte, or the refusal.
    pub fn u8(&mut self) -> Result<u8, E> {
        self.read(Reader::u8)
    }

    /// Four bytes, or the refusal.
    pub fn u32(&mut self) -> Result<u32, E> {
        self.read(Reader::u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the writer writes the reader reads back, and a read past the
    /// end moves nothing.
    #[test]
    fn a_reader_reads_what_a_writer_wrote() {
        let x = F128::from_u128(0x0123_4567_89ab_cdef_fedc_ba98_7654_3210);
        let mut w = Writer::default();
        w.u8(7);
        w.u16(0x0102);
        w.u32(0x0304_0506);
        w.f128(x);
        w.bytes(b"ab");
        let b = w.into_vec();
        assert_eq!(&b[..7], &[7, 2, 1, 6, 5, 4, 3]);
        let mut r = Reader::new(&b);
        assert_eq!((r.u8(), r.u16(), r.u32(), r.f128()), (Some(7), Some(0x0102), Some(0x0304_0506), Some(x)));
        assert_eq!(r.left(), 2);
        assert_eq!(r.u32(), None);
        assert_eq!(r.take(usize::MAX), None);
        assert_eq!(r.left(), 2, "a refused read moves nothing");
        assert_eq!(r.take(2), Some(&b"ab"[..]));
        assert_eq!((r.u8(), r.left()), (None, 0));
    }
}
