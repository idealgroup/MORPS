//! **The proof's byte stream** (`docs/proof-format.md`, `MORPSP01`): the
//! elements of every message a level's verifier reads, in the order it
//! reads them, sixteen bytes apiece, with no tag and no length.
//!
//! - [`stream_bytes`] is §1's `S(A)` on the wire, from each read's `(tag,
//!   arity)` ([`Event::read`](crate::trace::Event::read)).
//! - [`ProofReader`] is §5.2's cursor and a [`Replay`]: the next `arity`
//!   elements whatever the tag; [`ProofReader::zeros`] serves zeros, for a
//!   walk that only shapes.
//! - `Locator` (test-only, `testing::tamper`) is §5.5's: each read's byte
//!   offset by tag and segment, and `add` moves one element in place.
//!
//! The prover's half is [`crate::channel::Prover::log`]. Nothing here knows
//! a tag's meaning: a stream for another schedule is refused by the sponge,
//! not by the reader (§4).

use crate::F128;
use crate::channel::{MAX_ARITY, Replay};
#[cfg(any(test, feature = "testing"))]
use crate::trace::Event;
use morps_field::{ELEM_BYTES, ZipEq};

/// **The stream's length in bytes** under `schedule`: sixteen an element.
pub fn stream_bytes(schedule: &[(u8, u8)]) -> usize {
    ELEM_BYTES * schedule.iter().map(|&(_, a)| a as usize).sum::<usize>()
}

// ------------------------------------------------------------- the reader

/// Where a [`ProofReader`] takes its elements from.
#[derive(Clone, Debug)]
enum Source<'a> {
    /// A proof's stream, read from `at`.
    Bytes { bytes: &'a [u8], at: usize },
    /// Zeros, without end: a shaping walk's.
    Zeros,
}

/// **The cursor over a proof's stream** (§5.2): [`Self::next`] returns
/// the next `arity` elements, or fails if the stream holds fewer. It is
/// `Clone` — a copy is a second cursor at the same position, which is how
/// a walk that reads one proof twice from one point reads the same bytes
/// twice.
///
/// As a [`Replay`] it takes the next `16·len` bytes for any tag: the
/// schedule, not the reader, says what each read is.
#[derive(Clone, Debug)]
pub struct ProofReader<'a> {
    src: Source<'a>,
    served: usize,
}

impl<'a> ProofReader<'a> {
    /// A cursor at the start of `stream`.
    pub fn new(stream: &'a [u8]) -> Self {
        Self { src: Source::Bytes { bytes: stream, at: 0 }, served: 0 }
    }

    /// **The next `arity` elements**, or `None` — the cursor unmoved — if
    /// the stream holds fewer. `arity` is at most [`MAX_ARITY`]; the
    /// elements are the first `arity` of the array.
    pub fn next(&mut self, arity: usize) -> Option<[F128; MAX_ARITY]> {
        assert!(arity <= MAX_ARITY, "a message is at most {MAX_ARITY} elements");
        let mut out = [F128::ZERO; MAX_ARITY];
        if let Source::Bytes { bytes, at } = &mut self.src {
            let end = *at + ELEM_BYTES * arity;
            let taken = bytes.get(*at..end)?;
            for (o, b) in out[..arity].iter_mut().zip_eq(taken.as_chunks::<ELEM_BYTES>().0) {
                *o = F128::from_le_bytes(*b);
            }
            *at = end;
        }
        self.served += arity;
        Some(out)
    }

    /// Elements served so far: what a shaping walk over
    /// [`Self::zeros`] measures.
    pub fn served(&self) -> usize {
        self.served
    }

    /// Bytes not yet read; none for [`Self::zeros`].
    pub fn remaining(&self) -> usize {
        match &self.src {
            Source::Bytes { bytes, at } => bytes.len() - at,
            Source::Zeros => 0,
        }
    }
}

impl ProofReader<'static> {
    /// **A reader that serves zeros without end** and counts what it
    /// served ([`Self::served`]): the source of a walk whose outcome is
    /// its shape alone (§5.2, a level's shape walk). It is never exhausted and
    /// never holds anything unread.
    pub fn zeros() -> Self {
        Self { src: Source::Zeros, served: 0 }
    }
}

impl Replay for ProofReader<'_> {
    fn get(&mut self, _tag: u8, out: &mut [F128]) -> bool {
        match self.next(out.len()) {
            Some(v) => {
                out.copy_from_slice(&v[..out.len()]);
                true
            }
            None => false,
        }
    }
    fn is_eof(&self) -> bool {
        self.remaining() == 0
    }
}

// ------------------------------------------------------------ the locator

/// One read of a schedule, placed on the stream.
#[cfg(any(test, feature = "testing"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Read {
    /// The kind's framing tag.
    pub tag: u8,
    /// The message's elements.
    pub arity: u8,
    /// The byte offset of its first element in the stream.
    pub at: usize,
}

/// **Every read of a schedule, at its byte offset** (§5.5): what a test
/// that changes a proof's bytes addresses them by, where a typed tamper
/// named a struct field.
///
/// A segment is the reads from a probe mark (`crate::probe`) to the next
/// one, as a recording walk passed them: `marks` pairs each mark's label
/// with the count of the tape's events recorded when it fired
/// (the first number of a mark's progress, `crate::trace::with_marks`). A label a walk passed more
/// than once names its **last** passing, the recorded walk's.
#[cfg(any(test, feature = "testing"))]
#[derive(Clone, Debug)]
pub struct Locator {
    reads: Vec<Read>,
    /// Each mark's label and the index of the first read at or after it.
    marks: Vec<(&'static str, usize)>,
    len: usize,
}

#[cfg(any(test, feature = "testing"))]
impl Locator {
    /// The reads of `events` ([`Event::read`]), and the segments `marks` cut
    /// among them (`&[]` for none).
    pub fn new(events: &[Event], marks: &[(&'static str, usize)]) -> Self {
        let mut reads = Vec::new();
        // The read index at each event: reads before it.
        let mut before = Vec::with_capacity(events.len() + 1);
        let mut at = 0usize;
        for e in events {
            before.push(reads.len());
            if let Some((tag, arity)) = e.read() {
                reads.push(Read { tag, arity, at });
                at += ELEM_BYTES * arity as usize;
            }
        }
        before.push(reads.len());
        let marks = marks.iter().map(|&(l, e)| (l, before[e.min(events.len())])).collect();
        Self { reads, marks, len: at }
    }

    /// Every read, in schedule order.
    pub fn reads(&self) -> &[Read] {
        &self.reads
    }

    /// The stream's length in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True when the schedule reads nothing.
    pub fn is_empty(&self) -> bool {
        self.reads.is_empty()
    }

    /// **The byte offset of the `j`-th read of `tag`**, counting from 0,
    /// or `None` if the schedule has fewer.
    pub fn locate(&self, tag: u8, j: usize) -> Option<usize> {
        self.reads.iter().filter(|r| r.tag == tag).nth(j).map(|r| r.at)
    }

    /// **The segment read `i` falls in**: the label of the mark whose
    /// segment opens at or before it, the latest such (a mark passed twice
    /// counts at each passing), or `None` before the first mark.
    pub fn segment(&self, i: usize) -> Option<&'static str> {
        let mut best: Option<(usize, &'static str)> = None;
        for &(l, from) in &self.marks {
            if from <= i && best.is_none_or(|(b, _)| from >= b) {
                best = Some((from, l));
            }
        }
        best.map(|(_, l)| l)
    }

    /// **[`Self::locate`] inside the segment `mark` opens**: the `j`-th
    /// read of `tag` from the mark's last passing to the next mark (or
    /// the schedule's end). `None` if the mark was never passed or the
    /// segment has fewer.
    pub fn locate_in(&self, mark: &str, tag: u8, j: usize) -> Option<usize> {
        self.segment_reads(mark)?.iter().filter(|r| r.tag == tag).nth(j).map(|r| r.at)
    }

    /// **The reads of `tag`**: how many the schedule has.
    pub fn count(&self, tag: u8) -> usize {
        self.reads.iter().filter(|r| r.tag == tag).count()
    }

    /// [`Self::count`] inside the segment `mark` opens (0 if it was never
    /// passed).
    pub fn count_in(&self, mark: &str, tag: u8) -> usize {
        self.segment_reads(mark).map_or(0, |rs| rs.iter().filter(|r| r.tag == tag).count())
    }

    /// **The elements the segment `mark` opens reads** (0 if it was never
    /// passed).
    pub fn elements_in(&self, mark: &str) -> usize {
        self.segment_reads(mark).map_or(0, |rs| rs.iter().map(|r| r.arity as usize).sum())
    }

    /// **The byte offset the segment `mark` opens at**, its last passing:
    /// the stream's length if no read follows it, `None` if it was never
    /// passed.
    pub fn mark_at(&self, mark: &str) -> Option<usize> {
        let k = self.marks.iter().rposition(|&(l, _)| l == mark)?;
        Some(self.reads.get(self.marks[k].1).map_or(self.len, |r| r.at))
    }

    /// The reads of the segment `mark` opens, from its last passing to the
    /// next mark (or the schedule's end).
    fn segment_reads(&self, mark: &str) -> Option<&[Read]> {
        let k = self.marks.iter().rposition(|&(l, _)| l == mark)?;
        let to = self.marks.get(k + 1).map_or(self.reads.len(), |m| m.1);
        Some(&self.reads[self.marks[k].1..to])
    }
}

/// **The element at byte offset `at`** of `bytes` ([`Locator::locate`]).
///
/// # Panics
///
/// If sixteen bytes from `at` are not inside `bytes`.
#[cfg(any(test, feature = "testing"))]
pub fn element_at(bytes: &[u8], at: usize) -> F128 {
    F128::from_le_bytes(bytes[at..at + ELEM_BYTES].try_into().expect("sixteen bytes"))
}

/// **Move one element of a message in place**: add `by` to element
/// `element` of the message at byte offset `at` ([`Locator::locate`]).
/// In characteristic 2 that is XOR on its sixteen bytes.
///
/// # Panics
///
/// If the element is not inside `bytes`.
#[cfg(any(test, feature = "testing"))]
pub fn add(bytes: &mut [u8], at: usize, element: usize, by: F128) {
    let from = at + ELEM_BYTES * element;
    for (b, d) in bytes[from..from + ELEM_BYTES].iter_mut().zip_eq(by.to_le_bytes()) {
        *b ^= d;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::f;

    fn stream(vals: &[u128]) -> Vec<u8> {
        vals.iter().flat_map(|&v| f(v).to_le_bytes()).collect()
    }

    /// An element is its `u128`, little-endian: bytes 0–7 the low word.
    #[test]
    fn an_element_is_its_u128_little_endian() {
        let v = f(0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10);
        let b = v.to_le_bytes();
        assert_eq!(b[0], 0x10);
        assert_eq!(b[15], 0x01);
        assert_eq!(F128::from_le_bytes(b), v);
    }

    /// The reader serves elements in order, whatever the tag, refuses a
    /// read the stream cannot fill without moving, and ends at the end.
    #[test]
    fn the_reader_serves_in_order_and_refuses_a_short_read() {
        let bytes = stream(&[1, 2, 3]);
        let mut r = ProofReader::new(&bytes);
        let mut out = [F128::ZERO; 2];
        assert!(r.get(0x0C, &mut out));
        assert_eq!(out, [f(1), f(2)]);
        let copy = r.clone();
        assert!(!r.get(0x0C, &mut out), "two elements from one");
        assert!(!r.is_eof());
        assert!(r.get(0x0D, &mut out[..1]));
        assert_eq!(out[0], f(3));
        assert!(r.is_eof());
        assert_eq!(r.served(), 3);
        // The copy is a second cursor at the same place.
        let mut c = copy;
        assert_eq!(c.next(1).map(|v| v[0]), Some(f(3)));
        // A ragged tail is left unread, never served.
        let mut ragged = bytes.clone();
        ragged.push(0);
        let mut r = ProofReader::new(&ragged);
        assert!(r.next(3).is_some());
        assert!(r.next(1).is_none());
        assert!(!r.is_eof());
    }

    /// The zero reader serves zeros without end and counts them.
    #[test]
    fn the_zero_reader_serves_zeros_and_counts() {
        let mut r = ProofReader::zeros();
        for _ in 0..1000 {
            assert_eq!(r.next(8), Some([F128::ZERO; MAX_ARITY]));
        }
        assert_eq!(r.served(), 8000);
        assert!(r.is_eof());
    }

    /// Offsets by tag, by segment, and an element moved in place.
    #[test]
    fn the_locator_places_each_read() {
        let events = [
            Event::ReadMsg { tag: 0x0C, arity: 2 }, // 0: 0
            Event::Squeeze,
            Event::ReadMsg { tag: 0x0E, arity: 1 },   // 2: 32
            Event::ReadMsg { tag: 0x0C, arity: 2 },   // 3: 48
            Event::ReadMsg { tag: 0x0E, arity: 1 },   // 4: 80
            Event::ReadClear { tag: 0x32, arity: 1 }, // 5: 96
        ];
        // "b" passed twice: a mirror at event 0, the walk at event 3.
        let marks = [("a", 0), ("b", 0), ("a", 2), ("b", 3)];
        let l = Locator::new(&events, &marks);
        assert_eq!(l.len(), 112);
        assert_eq!(l.locate(0x0C, 1), Some(48));
        assert_eq!(l.locate(0x32, 0), Some(96));
        assert_eq!(l.locate(0x0C, 2), None);
        assert_eq!(l.locate_in("a", 0x0E, 0), Some(32));
        assert_eq!(l.locate_in("a", 0x0C, 0), None, "a's last segment ends where b's opens");
        assert_eq!(l.locate_in("b", 0x0C, 0), Some(48));
        assert_eq!(l.locate_in("b", 0x32, 0), Some(96), "the last segment runs to the end");
        assert_eq!(l.locate_in("c", 0x0C, 0), None);
        let segs: Vec<_> = (0..l.reads().len()).map(|i| l.segment(i)).collect();
        assert_eq!(segs, [Some("b"), Some("a"), Some("b"), Some("b"), Some("b")]);

        let mut bytes = stream(&[1, 2, 3, 4, 5, 6, 7]);
        add(&mut bytes, l.locate(0x0C, 1).unwrap(), 1, f(0xff));
        let mut r = ProofReader::new(&bytes);
        let got: Vec<F128> = (0..7).map(|_| r.next(1).unwrap()[0]).collect();
        assert_eq!(got[4], f(5) + f(0xff));
        assert_eq!(got[3], f(4));
    }
}
