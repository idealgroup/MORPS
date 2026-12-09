//! **Defining an application** (`docs/public-api.md` §2.2,
//! `docs/business-logic.md` §6.3): a proof's state transitions as rows.
//!
//! A transition is one function generic over [`Cs`]: run under [`Shape`]
//! inside [`Builder::transition`] it states the transition's rows, and run
//! under [`Fill`] it computes a [`Step`]'s payloads from a witness, or
//! [`Refused`] names the rule the witness breaks. Its words are built from
//! the gadgets ([`add`], [`sub`], [`le`], …), its hashes only through
//! [`Preimage`], whose digest is [`digest`]. [`Builder::build`] stacks the
//! transitions as [`Rows`], keygen's input, whose [`Rows::digest`] an
//! application pins.
//!
//! The authoring layer is `morps_snark::recursion::app`'s, re-exported as
//! it is, but for three wrappers (`docs/public-api.md` §4.6): the
//! rows, whose entries are the wiring's; [`Transition`], which has no
//! method; and [`Shape`], whose [`Bit`] is opaque. So rows are stated only
//! through [`Cs`], which keeps `Shape` and `Fill` in step; the bit-level
//! rows API (`Lin`, `Transition::{and, zero, equal, when_equal,
//! own_state_is}`) is not reachable. The wrappers run when rows are built,
//! never while proving.
//!
//! ```
//! use morps::app::{Builder, Cs, Shape};
//! let mut b = Builder::new(4);
//! b.transition(|t| {
//!     let mut cs = Shape::<()>::new(t);
//!     let x = cs.read(0, 0, 1).remove(0);
//!     cs.zero(&x);
//! });
//! ```
//!
//! None of the raw forms compiles from outside, a bit read through
//! `Shape` then handed to a raw method of the transition included:
//!
//! ```compile_fail
//! # use morps::app::{Builder, Cs, Shape};
//! # let mut b = Builder::new(4);
//! b.transition(|t| {
//!     let x = Shape::<()>::new(&mut *t).read(0, 0, 1).remove(0);
//!     t.zero(x);
//! });
//! ```
//! ```compile_fail
//! # use morps::app::{Builder, Cs, Shape};
//! # let mut b = Builder::new(4);
//! b.transition(|t| {
//!     let x = Shape::<()>::new(&mut *t).read(0, 0, 1).remove(0);
//!     t.and(&x, &x, &x);
//! });
//! ```
//! ```compile_fail
//! # use morps::app::{Builder, Cs, Shape};
//! # let mut b = Builder::new(4);
//! b.transition(|t| {
//!     let x = Shape::<()>::new(&mut *t).read(0, 0, 1);
//!     t.equal(&x, &x);
//! });
//! ```
//! ```compile_fail
//! # use morps::app::{Builder, Cs, Shape};
//! # let mut b = Builder::new(4);
//! b.transition(|t| {
//!     let x = Shape::<()>::new(&mut *t).read(0, 0, 1);
//!     t.when_equal(&x[0], &x, &x);
//! });
//! ```
//! ```compile_fail
//! # use morps::app::{Builder, Cs, Shape};
//! # let mut b = Builder::new(4);
//! b.transition(|t| {
//!     let x = Shape::<()>::new(&mut *t).read(0, 0, 256);
//!     t.own_state_is(&x);
//! });
//! ```
//! ```compile_fail
//! # use morps::app::{Builder, Cs, Shape};
//! # let mut b = Builder::new(4);
//! b.transition(|t| {
//!     let x = Shape::<()>::new(&mut *t).read(0, 0, 1).remove(0);
//!     let _ = x.xor(&x);
//! });
//! ```
//! ```compile_fail
//! # use morps::app::{Builder, Cs, Shape};
//! # let mut b = Builder::new(4);
//! b.transition(|t| {
//!     let x = Shape::<()>::new(&mut *t).read(0, 0, 1).remove(0);
//!     let _ = x.0;
//! });
//! ```
//! ```compile_fail
//! # use morps::app::Builder;
//! # let mut b = Builder::new(4);
//! b.transition(|t| _ = t.hashes());
//! ```
//! ```compile_fail
//! use morps::app::Lin;
//! ```
//! ```compile_fail
//! use morps::app::preimage_bit;
//! ```
//! ```compile_fail
//! use morps::app::digest_bit;
//! ```
//! ```compile_fail
//! use morps::app::child_bit;
//! ```

use std::collections::BTreeSet;
use std::sync::Arc;

use morps_snark::recursion::app as rec;
use morps_snark::recursion::app::cs;
use morps_snark::wiring::padded::AppRows;

pub use morps_snark::recursion::app::cs::{B, Bit, Class, Cs, Field, Fill, Filled, Kind, Out, Preimage, Refused, Usage};
pub use morps_snark::recursion::app::gadget::{add, all_zero, eq, le, le_bits, lits, lt, not, sub, word};
pub use morps_snark::recursion::app::{PAYLOAD_BYTES, Step, digest};

/// **A transition's rows under construction**, as [`Builder::transition`]
/// hands it to its function: only [`Shape::new`] reads it.
#[derive(Debug)]
pub struct Transition(rec::Transition);

/// **The backend that states rows**: the recursion's, over a [`Transition`].
pub struct Shape<'t, W>(cs::Shape<'t, W>);

impl<'t, W> Shape<'t, W> {
    /// Rows into `t`.
    pub fn new(t: &'t mut Transition) -> Self {
        Self(cs::Shape::new(&mut t.0))
    }
}

impl<W> Cs for Shape<'_, W> {
    type Bit = Bit;
    type Witness = W;
    type Done = Usage;

    #[inline]
    fn lit(&self, v: bool) -> Bit {
        self.0.lit(v)
    }

    #[inline]
    fn xor(&self, a: &Bit, b: &Bit) -> Bit {
        self.0.xor(a, b)
    }

    #[inline]
    fn rule(&mut self, name: &'static str) {
        self.0.rule(name);
    }

    #[inline]
    fn mul(&mut self, a: &Bit, b: &Bit, x: &Bit) -> Bit {
        self.0.mul(a, b, x)
    }

    #[inline]
    fn commit(&mut self, a: &Bit) -> Bit {
        self.0.commit(a)
    }

    #[inline]
    fn free(&mut self, n: usize, f: impl FnOnce(&W) -> Vec<bool>) -> Vec<Bit> {
        self.0.free(n, f)
    }

    #[inline]
    fn param(&mut self, i: usize, n: usize) -> Vec<Bit> {
        self.0.param(i, n)
    }

    #[inline]
    fn zero(&mut self, a: &Bit) {
        self.0.zero(a);
    }

    #[inline]
    fn when_equal(&mut self, s: &Bit, a: &[Bit], b: &[Bit]) {
        self.0.when_equal(s, a, b);
    }

    #[inline]
    fn mux(&mut self, s: &Bit, a: &[Bit], b: &[Bit]) -> Vec<Bit> {
        self.0.mux(s, a, b)
    }

    #[inline]
    fn new_hash(&mut self) -> u32 {
        self.0.new_hash()
    }

    #[inline]
    fn read(&self, hash: u32, start: usize, n: usize) -> Vec<Bit> {
        self.0.read(hash, start, n)
    }

    #[inline]
    fn bind(&mut self, hash: u32, start: usize, v: &[Bit]) {
        self.0.bind(hash, start, v);
    }

    #[inline]
    fn bind_when(&mut self, s: &Bit, hash: u32, start: usize, v: &[Bit]) {
        self.0.bind_when(s, hash, start, v);
    }

    #[inline]
    fn provide(&mut self, hash: u32, start: usize, f: impl FnOnce(&W) -> Vec<u8>) {
        self.0.provide(hash, start, f);
    }

    #[inline]
    fn finish_hash(&mut self, hash: u32, kind: Kind) -> Vec<Bit> {
        self.0.finish_hash(hash, kind)
    }

    #[inline]
    fn child_is(&mut self, child: u32, opened: &Out<Bit>) {
        self.0.child_is(child, opened);
    }

    #[inline]
    fn output(self, state: &Out<Bit>) -> Usage {
        self.0.output(state)
    }
}

/// **An application under construction**: its transitions, in index order.
#[derive(Clone, Debug)]
pub struct Builder(rec::Builder);

impl Builder {
    /// An application of `hashes` hashes, a power of two of at least 4.
    ///
    /// # Panics
    ///
    /// On another class.
    pub fn new(hashes: u32) -> Self {
        Self(rec::Builder::new(hashes))
    }

    /// Add a transition, stated by `build` over its rows (`Shape::new(t)`
    /// and the transition's function); returns its index.
    pub fn transition(&mut self, build: impl FnOnce(&mut Transition)) -> usize {
        self.0.transition(|t| {
            let mut own = Transition(std::mem::take(t));
            build(&mut own);
            *t = own.0;
        })
    }

    /// The rows: the transitions stacked, the selector's header last
    /// (`docs/business-logic.md` §3.1, §4.3).
    ///
    /// # Panics
    ///
    /// With no transition, or more than 63.
    pub fn build(self) -> Rows {
        Rows(self.0.build())
    }
}

/// **An application's rows**: keygen's input and what a key proves. Opaque.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rows(pub(crate) Arc<AppRows>);

/// The rows' shape, as the artifact records it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowsShape {
    /// `log₂` of a transition's rows.
    pub lg_rows: u32,
    /// `log₂` of the stacked slots.
    pub lg_t: u32,
    /// The class's hashes.
    pub hashes: u32,
}

impl Rows {
    /// Its shape.
    pub fn shape(&self) -> RowsShape {
        let s = self.0.shape;
        RowsShape { lg_rows: s.lg_rows, lg_t: s.lg_t, hashes: s.hashes }
    }

    /// The rows transition `t`'s slot holds: its row indices with an entry.
    pub fn rows_of(&self, t: usize) -> usize {
        let lg = self.0.shape.lg_rows;
        self.0.entries.iter().filter(|e| (e.row >> lg) as usize == t).map(|e| e.row).collect::<BTreeSet<_>>().len()
    }

    /// Whether the header's rows are checked alone (`docs/business-logic.md`
    /// §10); keygen refuses rows whose are not.
    pub fn header_alone(&self) -> bool {
        self.0.header_alone()
    }

    /// SHA3-256 of the entries, the digest the key directory names the rows
    /// by: an application pins it (`docs/public-api.md` §2.8).
    pub fn digest(&self) -> [u8; 32] {
        morps_snark::recursion::cache::rows_digest(&self.0)
    }
}
