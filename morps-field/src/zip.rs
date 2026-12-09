//! Length-checked zips: pairing two sequences that must have the same
//! length, panicking when they do not (`AGENTS.md` §6).
//!
//! `Iterator::zip` stops at the shorter side, which in verifier code is a
//! check that silently never runs; `clippy.toml` disallows it (and
//! `core::iter::zip`, rayon's `IndexedParallelIterator::zip`) in library
//! code, and this module replaces it (rayon's `zip_eq` is the parallel one).
//!
//! - [`ZipEq::zip_eq`] / [`zip_eq`]: both sides [`ExactSizeIterator`]. The
//!   lengths are compared once, up front, and the result *is* std's [`Zip`],
//!   so slice loops keep the trusted-random-access path.
//! - [`ZipEq::zip_eq_lazy`] / [`zip_eq_lazy`]: any two iterators; panics at
//!   the step where one side ends and the other does not, so a consumer that
//!   stops early checks only what it consumed.
//!
//! A pairing *meant* to stop early says so: a `take(n)`, an `enumerate`, or
//! a local `#[allow(clippy::disallowed_methods)]` with the reason beside it.

use core::iter::{FusedIterator, Zip};
use core::panic::Location;

/// Length-checked zips on every iterator; see the [module docs](self).
pub trait ZipEq: Iterator + Sized {
    /// `self.zip(other)` after asserting both sides have the same length.
    ///
    /// # Panics
    /// If `self.len() != other.len()`, at the caller's location.
    #[track_caller]
    #[inline]
    fn zip_eq<U>(self, other: U) -> Zip<Self, U::IntoIter>
    where
        Self: ExactSizeIterator,
        U: IntoIterator,
        U::IntoIter: ExactSizeIterator,
    {
        zip_eq(self, other)
    }

    /// Pairs `self` with `other`, panicking at the step where one side
    /// ends before the other.
    ///
    /// # Panics
    /// When one side returns `None` and the other `Some`; the message
    /// names the location of this call.
    #[track_caller]
    #[inline]
    fn zip_eq_lazy<U: IntoIterator>(self, other: U) -> ZipEqLazy<Self, U::IntoIter> {
        zip_eq_lazy(self, other)
    }
}

impl<I: Iterator> ZipEq for I {}

/// [`ZipEq::zip_eq`] as a free function, the length-checked
/// `core::iter::zip`.
///
/// # Panics
/// If the two sides' lengths differ, at the caller's location.
#[track_caller]
#[inline]
pub fn zip_eq<A, B>(a: A, b: B) -> Zip<A::IntoIter, B::IntoIter>
where
    A: IntoIterator,
    A::IntoIter: ExactSizeIterator,
    B: IntoIterator,
    B::IntoIter: ExactSizeIterator,
{
    let (a, b) = (a.into_iter(), b.into_iter());
    let (la, lb) = (a.len(), b.len());
    if la != lb {
        unequal(la, lb);
    }
    #[allow(clippy::disallowed_methods, reason = "the one std zip, behind the check above")]
    a.zip(b)
}

/// [`ZipEq::zip_eq_lazy`] as a free function.
#[track_caller]
#[inline]
pub fn zip_eq_lazy<A: IntoIterator, B: IntoIterator>(a: A, b: B) -> ZipEqLazy<A::IntoIter, B::IntoIter> {
    ZipEqLazy { a: a.into_iter(), b: b.into_iter(), at: Location::caller() }
}

#[cold]
#[inline(never)]
#[track_caller]
fn unequal(a: usize, b: usize) -> ! {
    panic!("zip_eq: the two sides have different lengths ({a} vs {b})")
}

/// The iterator of [`ZipEq::zip_eq_lazy`].
#[derive(Clone, Debug)]
pub struct ZipEqLazy<A, B> {
    a: A,
    b: B,
    at: &'static Location<'static>,
}

impl<A: Iterator, B: Iterator> Iterator for ZipEqLazy<A, B> {
    type Item = (A::Item, B::Item);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match (self.a.next(), self.b.next()) {
            (Some(x), Some(y)) => Some((x, y)),
            (None, None) => None,
            (Some(_), None) => self.ended("second"),
            (None, Some(_)) => self.ended("first"),
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let (al, ah) = self.a.size_hint();
        let (bl, bh) = self.b.size_hint();
        let hi = match (ah, bh) {
            (Some(x), Some(y)) => Some(x.min(y)),
            (x, None) => x,
            (None, y) => y,
        };
        (al.min(bl), hi)
    }
}

impl<A, B> ZipEqLazy<A, B> {
    #[cold]
    #[inline(never)]
    fn ended(&self, side: &str) -> ! {
        panic!("zip_eq_lazy at {}: the {side} side ended before the other", self.at)
    }
}

impl<A: ExactSizeIterator, B: ExactSizeIterator> ExactSizeIterator for ZipEqLazy<A, B> {}
impl<A: FusedIterator, B: FusedIterator> FusedIterator for ZipEqLazy<A, B> {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_lengths_pair_every_element() {
        let a = [1, 2, 3];
        let b = vec![10, 20, 30];
        let got: Vec<_> = a.iter().zip_eq(&b).map(|(x, y)| x + y).collect();
        assert_eq!(got, [11, 22, 33]);
        let got: Vec<_> = zip_eq(&a, b.iter()).map(|(x, y)| x * y).collect();
        assert_eq!(got, [10, 40, 90]);
        let got: Vec<_> = a.iter().filter(|_| true).zip_eq_lazy(b.iter().filter(|_| true)).collect();
        assert_eq!(got, [(&1, &10), (&2, &20), (&3, &30)]);
        let got: Vec<_> = zip_eq_lazy(0u64..3, &a).collect();
        assert_eq!(got, [(0, &1), (1, &2), (2, &3)]);
        let empty: [u8; 0] = [];
        assert_eq!(empty.iter().zip_eq(empty.iter()).count(), 0);
        assert_eq!(empty.iter().zip_eq_lazy(empty.iter()).count(), 0);
    }

    #[test]
    fn mutable_pairs_write_through() {
        let mut a = [1u64, 2, 3];
        let b = [4u64, 5, 6];
        for (x, y) in a.iter_mut().zip_eq(&b) {
            *x ^= y;
        }
        assert_eq!(a, [5, 7, 5]);
    }

    #[test]
    #[should_panic(expected = "different lengths (3 vs 2)")]
    fn exact_size_panics_up_front() {
        let a = [1, 2, 3];
        let _ = a.iter().zip_eq([1, 2].iter());
    }

    #[test]
    #[should_panic(expected = "different lengths (1 vs 2)")]
    fn free_function_panics_up_front() {
        let _ = zip_eq([1], [1, 2]);
    }

    #[test]
    #[should_panic(expected = "the second side ended before the other")]
    fn lazy_panics_when_the_second_side_is_shorter() {
        let _ = (0u64..3).zip_eq_lazy((0u64..2).filter(|_| true)).count();
    }

    #[test]
    #[should_panic(expected = "the first side ended before the other")]
    fn lazy_panics_when_the_first_side_is_shorter() {
        let _ = zip_eq_lazy([1].iter().filter(|_| true), 0u64..).count();
    }

    #[test]
    fn the_lazy_panic_names_where_the_zip_was_made() {
        let err = std::panic::catch_unwind(|| zip_eq_lazy([1, 2], [1]).count()).unwrap_err();
        let msg = err.downcast_ref::<String>().cloned().unwrap_or_default();
        assert!(msg.contains(file!()), "{msg}");
    }
}
