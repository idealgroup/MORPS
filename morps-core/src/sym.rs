//! One verifier, several meanings: the value domain a verifier's
//! arithmetic is written against. A verifier generic over [`Arith`] runs in
//! each domain, and each yields a different artifact from the same source:
//!
//! | domain | what a message is | what falls out |
//! | --- | --- | --- |
//! | [`F128`] | the sent value | the executable verifier |
//! | `Trace` | a symbol | the verifier tape (`crate::trace`) |
//! | [`Affine<F128>`] | `x + m` (a pad slot) | the system protocol's rows over the pads (`morps_snark::system`) |
//! | `Counted` (under `testing`) | the sent value, tallied | the verifier's cost as circuit gates |
//!
//! Every value is wrapped in [`Fixed`]: only the handle mints one
//! (`docs/transcript.md` §4.1). A protocol verifier runs at `F128`, `Trace`
//! and `Counted` only (`AGENTS.md` §3); the affine domain ([`Padded`]) is
//! the padded meaning of the system protocol's own rounds, affine in the
//! pads [`Slot::Msg`], and [`Affine::mul`] refuses a product of two
//! pad-carrying values (`docs/zk-pads.md` §5).

use morps_field::ZipEq;
use std::marker::PhantomData;

use crate::F128;
use crate::channel::{MAX_ARITY, Message};
use crate::error::{StreamError, VerifyError};
use crate::mle::Bound;
use crate::round::Update;

/// The arithmetic a verifier is allowed to do: no inverse (a value carrying
/// slots cannot be inverted in [`Affine`]; the protocols are division-free,
/// `round`'s char-2 recovery) and no equality as control flow (a verifier
/// states its checks by [`Source::emit`]). No lift of an arbitrary field
/// element either: that is [`Ring::from_f128`], and code generic over
/// `Arith` alone produces only what its inputs, `0` and `1` generate.
pub trait Arith: Clone + Default {
    /// The additive identity.
    fn zero() -> Self;
    /// The multiplicative identity.
    fn one() -> Self;
    /// `self + rhs`.
    fn add(&self, rhs: &Self) -> Self;
    /// `self · rhs`.
    fn mul(&self, rhs: &Self) -> Self;
    /// `self²`, the Frobenius. Linear over F₂, so a recording domain records
    /// it as its own node ([`crate::trace::Node::Sq`]) and the audit prices it
    /// as no multiplication gate; elsewhere it is the product.
    fn square(&self) -> Self {
        self.mul(self)
    }
    /// `self^(2^k)` ([`crate::trace::Node::Frob`]): `k` squares.
    fn frobenius(&self, k: u32) -> Self {
        (0..k).fold(self.clone(), |x, _| x.square())
    }
    /// Whether the value is structurally zero: a fact about the
    /// representation, never a branch on a run's data
    /// ([`crate::trace::Traced`]).
    fn is_zero(&self) -> bool;

    /// The value as a concrete field element, when it carries no unknown.
    ///
    /// The one escape hatch, for a public precomputation only (a sub-protocol's
    /// own weight at the challenges drawn so far, a leaf). Field-backed domains answer it; a circuit domain
    /// returns `None`, so a verifier that folds a table there fails, as it must:
    /// a recursive verifier receives such values as inputs.
    fn public(&self) -> Option<F128>;
}

/// [`Arith`] with a lift of any field element: the coefficient rings a
/// domain is built over, and code that takes public `F128` data into one.
pub trait Ring: Arith {
    /// Lift a public constant. Public inputs stay `F128` on every path; only
    /// messages and challenges change meaning between domains.
    fn from_f128(v: F128) -> Self;
    /// The `k`-th committed cell of the opening's z region, as a [`Padded`]
    /// walk over this ring holds it: refused in a ring of values, which has
    /// none to give; [`Seen::Hidden`] in [`Seen`].
    ///
    /// # Errors
    ///
    /// In every ring but [`Seen`].
    fn z_cell(k: u32) -> Result<Self, VerifyError> {
        Err(format!("z cell {k}: this domain has no committed cells").into())
    }
}

/// **[`Arith`] as a dictionary** ([`morps_cart::affine::Ops`]): what a
/// function written once over `Ops` runs in at a value domain. Zero-size,
/// so every run is monomorphised at `R`.
#[derive(Clone, Copy, Debug, Default)]
pub struct ArithOps;

impl<R: Arith> morps_cart::affine::Ops<R> for ArithOps {
    #[inline]
    fn zero(&self) -> R {
        R::zero()
    }
    #[inline]
    fn one(&self) -> R {
        R::one()
    }
    #[inline]
    fn add(&self, a: &R, b: &R) -> R {
        a.add(b)
    }
    #[inline]
    fn mul(&self, a: &R, b: &R) -> R {
        a.mul(b)
    }
    #[inline]
    fn square(&self, a: &R) -> R {
        a.square()
    }
}

impl Arith for F128 {
    #[inline]
    fn zero() -> Self {
        F128::ZERO
    }
    #[inline]
    fn one() -> Self {
        F128::ONE
    }
    #[inline]
    fn add(&self, rhs: &Self) -> Self {
        *self + *rhs
    }
    #[inline]
    fn mul(&self, rhs: &Self) -> Self {
        *self * *rhs
    }
    #[inline]
    fn is_zero(&self) -> bool {
        F128::is_zero(*self)
    }
    #[inline]
    fn public(&self) -> Option<F128> {
        Some(*self)
    }
    fn square(&self) -> Self {
        F128::square(*self)
    }
    fn frobenius(&self, k: u32) -> Self {
        F128::frobenius(*self, k)
    }
}

impl Ring for F128 {
    #[inline]
    fn from_f128(v: F128) -> Self {
        v
    }
}

/// **A value as the compiled verifier sees it** (`docs/zk-pads.md` §7.2):
/// its value, or hidden — a committed cell's, or computed from one. The
/// ring a [`Padded`] walk of the textbook protocol runs in when its checks
/// are the system's: what the protocol computes from committed cells only
/// feeds the checks it drops, and a hidden value that reaches anything
/// public (a leaf's input, an output, a row's coefficient) is not
/// [`Arith::public`], so it is refused there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seen {
    /// A value the walk computed.
    Value(F128),
    /// A value that depends on a committed cell.
    Hidden,
}

impl Default for Seen {
    fn default() -> Self {
        Seen::Value(F128::ZERO)
    }
}

impl Seen {
    fn both(a: &Self, b: &Self, f: impl Fn(F128, F128) -> F128) -> Self {
        match (a, b) {
            (Seen::Value(x), Seen::Value(y)) => Seen::Value(f(*x, *y)),
            _ => Seen::Hidden,
        }
    }
}

impl Arith for Seen {
    fn zero() -> Self {
        Seen::Value(F128::ZERO)
    }
    fn one() -> Self {
        Seen::Value(F128::ONE)
    }
    fn add(&self, rhs: &Self) -> Self {
        Seen::both(self, rhs, |x, y| x + y)
    }
    fn mul(&self, rhs: &Self) -> Self {
        Seen::both(self, rhs, |x, y| x * y)
    }
    fn square(&self) -> Self {
        Seen::both(self, self, |x, _| F128::square(x))
    }
    fn is_zero(&self) -> bool {
        matches!(self, Seen::Value(x) if x.is_zero())
    }
    fn public(&self) -> Option<F128> {
        match self {
            Seen::Value(x) => Some(*x),
            Seen::Hidden => None,
        }
    }
}

impl Ring for Seen {
    fn from_f128(v: F128) -> Self {
        Seen::Value(v)
    }
    fn z_cell(_: u32) -> Result<Self, VerifyError> {
        Ok(Seen::Hidden)
    }
}

// ------------------------------------------------------------ slots

/// A committed unknown that a verifier's arithmetic can be linear in: the
/// pad of the `t`-th field element sent, or a committed block cell. Slot
/// identity is structural, never
/// allocated, so the prover needs no layout table to agree with the
/// verifier (both walk the same `Shape`), and [`Affine::mul`] is a pure
/// function.
///
/// **No slot holds a product of two slots**: a committed cell trusted to
/// hold a product nothing checks (`AGENTS.md` §4); [`Affine::mul`] refuses
/// to form one. The padded meaning is of degree one in its slots.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Slot {
    /// The pad of the `t`-th field element sent, in transcript order.
    Msg(u32),
    /// A committed cell of the block read as an unknown (an incoming
    /// claim's point coordinate or value, secret because the child proof it
    /// came from is witness here), as a parent's extraction of a child's
    /// tape names it (`morps_snark::wiring::padded`). Numbered by the caller.
    Z(u32),
}

// ------------------------------------------------------------ affine

/// A value affine in the [`Slot`]s, with coefficients in `C`. Terms are
/// sorted by slot with no duplicates and no zero coefficients, so equality
/// is structural.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Affine<C> {
    c0: C,
    terms: Vec<(Slot, C)>,
}

impl<C: Arith> Affine<C> {
    /// A form with no slot part.
    pub fn constant(c0: C) -> Self {
        Self { c0, terms: Vec::new() }
    }

    /// `coeff · slot`, with no constant part.
    pub fn slot(s: Slot, coeff: C) -> Self {
        let terms = if coeff.is_zero() { Vec::new() } else { vec![(s, coeff)] };
        Self { c0: C::zero(), terms }
    }

    /// A form from its parts: the constant and one `(slot, coeff)` per term,
    /// the slots strictly ascending ([`Self::linear_part`]'s order). Nothing is
    /// merged or dropped.
    ///
    /// # Panics
    ///
    /// In a debug build, if the slots are not strictly ascending.
    pub fn from_parts(c0: C, terms: Vec<(Slot, C)>) -> Self {
        debug_assert!(terms.windows(2).all(|w| w[0].0 < w[1].0), "Affine::from_parts: slots not ascending");
        Self { c0, terms }
    }

    /// The part carrying no unknown: for an emitted row, its right-hand side,
    /// computed from public values alone.
    pub fn constant_part(&self) -> &C {
        &self.c0
    }

    /// The linear part: the row's coefficients, i.e. one row of `P̂`
    /// together with the sparsity that is `U` and `V`.
    pub fn linear_part(&self) -> &[(Slot, C)] {
        &self.terms
    }

    /// Substitute values for the slots. A padded run evaluated here at the
    /// true pads reproduces the concrete verifier exactly.
    pub fn eval(&self, mut assign: impl FnMut(&Slot) -> C) -> C {
        let mut acc = self.c0.clone();
        for (s, c) in &self.terms {
            acc = acc.add(&c.mul(&assign(s)));
        }
        acc
    }
}

/// Every coefficient mapped, the constant's first, the slots kept.
impl<C> crate::claim::MapVal for Affine<C> {
    type V = C;
    type Out<W> = Affine<W>;
    fn try_map<W, E>(&self, f: &mut impl FnMut(&C) -> Result<W, E>) -> Result<Affine<W>, E> {
        let c0 = f(&self.c0)?;
        Ok(Affine { c0, terms: self.terms.iter().map(|(s, c)| Ok((s.clone(), f(c)?))).collect::<Result<_, E>>()? })
    }
}

impl<C: Arith> Arith for Affine<C> {
    fn zero() -> Self {
        Self::constant(C::zero())
    }
    fn one() -> Self {
        Self::constant(C::one())
    }

    /// One merge of the two sorted term lists (what `push`ing `rhs`'s
    /// terms into `self`'s would leave, without the insertions).
    fn add(&self, rhs: &Self) -> Self {
        let (a, b) = (&self.terms, &rhs.terms);
        let mut terms = Vec::with_capacity(a.len() + b.len());
        let (mut i, mut j) = (0, 0);
        while j < b.len() {
            let (s, c) = &b[j];
            if c.is_zero() {
                j += 1;
                continue;
            }
            match a.get(i).map(|t| t.0.cmp(s)) {
                Some(std::cmp::Ordering::Less) => {
                    terms.push(a[i].clone());
                    i += 1;
                }
                Some(std::cmp::Ordering::Equal) => {
                    let merged = a[i].1.add(c);
                    if !merged.is_zero() {
                        terms.push((s.clone(), merged));
                    }
                    i += 1;
                    j += 1;
                }
                Some(std::cmp::Ordering::Greater) | None => {
                    terms.push((s.clone(), c.clone()));
                    j += 1;
                }
            }
        }
        terms.extend_from_slice(&a[i..]);
        Self { c0: self.c0.add(&rhs.c0), terms }
    }

    /// A product with a constant factor: the other's terms scaled, in place.
    ///
    /// # Panics
    ///
    /// In every build, on two slot-carrying factors, whatever the
    /// coefficients: no slot holds a product of two pads.
    fn mul(&self, rhs: &Self) -> Self {
        let kept = |s: &Slot, c: C| (!c.is_zero()).then(|| (s.clone(), c));
        if rhs.terms.is_empty() {
            let terms = self.terms.iter().filter_map(|(s, c)| kept(s, c.mul(&rhs.c0))).collect();
            return Self { c0: self.c0.mul(&rhs.c0), terms };
        }
        if self.terms.is_empty() {
            let terms = rhs.terms.iter().filter_map(|(s, c)| kept(s, self.c0.mul(c))).collect();
            return Self { c0: self.c0.mul(&rhs.c0), terms };
        }
        let (a, b) = (&self.terms[0].0, &rhs.terms[0].0);
        panic!("sym: {a:?} times {b:?}: no slot holds a product of two pads or cells")
    }

    fn is_zero(&self) -> bool {
        self.c0.is_zero() && self.terms.is_empty()
    }

    fn public(&self) -> Option<F128> {
        self.terms.is_empty().then(|| self.c0.public()).flatten()
    }
}

impl<C: Ring> Ring for Affine<C> {
    fn from_f128(v: F128) -> Self {
        Self::constant(C::from_f128(v))
    }
}

// ------------------------------------------------------------ fixed

/// A value fixed on its handle's transcript before anything batches it
/// (`docs/transcript.md` §4.1): read from the proof, squeezed, computed from
/// those (leaf outputs included), a committed cell under a read cap, a public
/// input, a shape or program constant, or an outside value absorbed. Every
/// domain's value type is one ([`Domain::Val`]), so a phase body can obtain
/// no other, and a fragment's outputs are fixed because its inputs are.
///
/// The constructor is morps-core's: only a handle mints one
/// ([`crate::channel::Verifier`]'s reads, squeezes, leaves, `key`, `state`,
/// `z_cell` and `constant`). Reading one out is free
/// ([`Self::get`], [`Self::into_inner`], `Deref`). `Fixed<V>` is [`Arith`]
/// and not [`Ring`]: no field element lifts into it, and arithmetic on fixed
/// values stays fixed.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fixed<V>(V);

impl<V> Fixed<V> {
    /// Mint: morps-core's alone.
    pub(crate) const fn new(v: V) -> Self {
        Self(v)
    }

    /// The value.
    pub fn get(&self) -> &V {
        &self.0
    }

    /// The value, unwrapped.
    pub fn into_inner(self) -> V {
        self.0
    }
}

/// A value taken as fixed with nothing fixing it: test-only and grep-able
/// (`docs/transcript.md` §4.1). For a test that runs a
/// fragment on values it hands in from outside, standing for a claim its
/// caller would have fixed (a test's statement is bound by
/// [`crate::testing::bound`]).
#[cfg(any(test, feature = "testing"))]
pub fn assume_fixed<V>(v: V) -> Fixed<V> {
    Fixed(v)
}

/// [`assume_fixed`] at a domain: `x` as one of `dom`'s inputs, taken as fixed.
#[cfg(any(test, feature = "testing"))]
pub fn assume_input<D: Domain>(dom: &mut D, x: F128) -> D::Val {
    seal::Wrap::wrap(dom.input(x))
}

/// A read-out comparison: a fixed field element against a raw one.
impl PartialEq<F128> for Fixed<F128> {
    fn eq(&self, other: &F128) -> bool {
        self.0 == *other
    }
}

/// A read-out comparison: a raw field element against a fixed one.
impl PartialEq<Fixed<F128>> for F128 {
    fn eq(&self, other: &Fixed<F128>) -> bool {
        *self == other.0
    }
}

impl<V> std::ops::Deref for Fixed<V> {
    type Target = V;
    fn deref(&self) -> &V {
        &self.0
    }
}

impl<V: Arith> Arith for Fixed<V> {
    fn zero() -> Self {
        Self(V::zero())
    }
    fn one() -> Self {
        Self(V::one())
    }
    fn add(&self, rhs: &Self) -> Self {
        Self(self.0.add(&rhs.0))
    }
    fn mul(&self, rhs: &Self) -> Self {
        Self(self.0.mul(&rhs.0))
    }
    fn square(&self) -> Self {
        Self(self.0.square())
    }
    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }
    fn public(&self) -> Option<F128> {
        self.0.public()
    }
}

impl<C: Arith> Fixed<Affine<C>> {
    /// The form's constant part ([`Affine::constant_part`]), fixed as the
    /// form is.
    pub fn constant_part(&self) -> Fixed<C> {
        Fixed(self.0.c0.clone())
    }

    /// The form's terms ([`Affine::linear_part`]), each coefficient fixed as
    /// the form is.
    pub fn terms(&self) -> impl Iterator<Item = (&Slot, Fixed<C>)> + '_ {
        self.0.terms.iter().map(|(s, c)| (s, Fixed(c.clone())))
    }

    /// The form over fixed coefficients: [`Self::constant_part`] and
    /// [`Self::terms`] as one [`Affine`], for a driver that states the
    /// relation to an opening in another domain.
    pub fn split(&self) -> Affine<Fixed<C>> {
        crate::claim::MapVal::map(&self.0, |c| Fixed(c.clone()))
    }
}

impl<C: Ring> Fixed<C> {
    /// The value as a form with no slot, fixed as it is: a row's coefficient
    /// stated in the [`Padded`] domain it was read in.
    pub fn form(self) -> Fixed<Affine<C>> {
        Fixed(Affine::constant(self.0))
    }
}

/// The handle's door for shape and program constants (`docs/transcript.md`
/// §4.1, item 5), as a value a helper can carry: `constant(c)` lifts `c`
/// into `V`. For a verifier's value type it comes from its handle
/// ([`crate::channel::Verifier::constants`], [`Source::constants`]); for a
/// coefficient ring, which carries no provenance (the prover's `F128`), from
/// [`Self::ring`]. Rust cannot tell a program constant from a runtime field
/// element, so every call that mints one is a site
/// `morps-core/tests/constant_sites.rs` lists.
pub struct Constants<V>(fn(F128) -> V);

impl<V> Clone for Constants<V> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<V> Copy for Constants<V> {}

impl<V> std::fmt::Debug for Constants<V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Constants")
    }
}

impl<V> Constants<V> {
    /// `c` as a constant of `V`.
    pub fn constant(&self, c: F128) -> V {
        (self.0)(c)
    }
}

impl<V: Ring> Constants<V> {
    /// A coefficient ring's constants: [`Ring::from_f128`].
    pub fn ring() -> Self {
        Self(V::from_f128)
    }
}

impl<V: seal::Wrap> Constants<V> {
    /// A domain's constants: a handle's.
    pub(crate) fn fixed() -> Self {
        Self(|c| V::wrap(<V::Raw as Ring>::from_f128(c)))
    }
}

/// The seal on [`Domain`] and [`Source`] (every impl is morps-core's), and
/// the raw side a domain's hooks work in: a domain computes in its
/// coefficient ring (`seal::Wrap::Raw`); the handle and its phase wrap
/// what reaches a caller.
pub(crate) mod seal {
    use super::{Fixed, Formula, Leaf, Ring};
    use crate::F128;
    use crate::channel::{MAX_ARITY, Message};
    use crate::error::{StreamError, VerifyError};

    /// Implemented by morps-core's domains and the handle's phase only.
    pub trait Sealed {}

    /// A domain's value type over its coefficient ring: [`Fixed`] only.
    pub trait Wrap: Sized + Clone {
        /// The coefficient ring the domain computes in.
        type Raw: Ring;
        /// Mint.
        fn wrap(r: Self::Raw) -> Self;
        /// The raw value.
        fn raw(&self) -> &Self::Raw;
        /// The raw value, unwrapped.
        fn into_raw(self) -> Self::Raw;
    }

    impl<V: Ring> Wrap for Fixed<V> {
        type Raw = V;
        fn wrap(r: V) -> Self {
            Fixed(r)
        }
        fn raw(&self) -> &V {
            &self.0
        }
        fn into_raw(self) -> V {
            self.0
        }
    }

    /// A domain's source, in its coefficient ring: what the handle's phase
    /// ([`crate::channel::Phase`]) forwards to and wraps.
    pub trait RawSource {
        /// The coefficient ring.
        type Raw: Ring;
        /// As [`super::Source::message`].
        fn message<M: Message>(&mut self) -> Result<[Self::Raw; MAX_ARITY], StreamError>;
        /// As [`super::Source::clear_message`].
        fn clear_message<M: Message>(&mut self) -> Result<[Self::Raw; MAX_ARITY], StreamError> {
            self.message::<M>()
        }
        /// As [`super::Source::padded_message`]. No default: a source that
        /// read it as [`Self::message`] would hand out the padded meaning's
        /// `x + m` as the clear value.
        fn padded_message<M: Message>(&mut self) -> Result<super::PaddedMessage<Self::Raw>, StreamError>;
        /// As [`super::Source::challenge`].
        fn challenge(&mut self) -> Self::Raw;
        /// As [`super::Source::emit`].
        fn emit(&mut self, p: Self::Raw);
        /// As [`super::Source::leaf`]: the default evaluates now, via
        /// [`super::Arith::public`] (every field-backed domain); a recording
        /// domain overrides it.
        fn leaf(&mut self, f: &dyn Leaf, inputs: &[Self::Raw]) -> Result<Vec<Self::Raw>, VerifyError> {
            evaluate(f, inputs)
        }
        /// As [`super::Source::formula`]: the default evaluates now, as
        /// [`Self::leaf`] does; a recording domain overrides it.
        fn formula<F: Formula>(&mut self, f: &F, inputs: &[Self::Raw]) -> Result<Vec<Self::Raw>, VerifyError> {
            evaluate_formula(f, inputs)
        }
    }

    /// A leaf evaluated on public inputs, its outputs lifted.
    pub fn evaluate<R: Ring>(f: &dyn Leaf, inputs: &[R]) -> Result<Vec<R>, VerifyError> {
        let mut pubs: Vec<F128> = Vec::with_capacity(inputs.len());
        for v in inputs {
            pubs.push(v.public().ok_or_else(|| format!("leaf {}: inputs are not public in this domain", f.id()))?);
        }
        Ok(f.eval(&pubs).into_iter().map(R::from_f128).collect())
    }

    /// A formula evaluated at the field on public inputs, its outputs
    /// lifted.
    pub fn evaluate_formula<F: Formula, R: Ring>(f: &F, inputs: &[R]) -> Result<Vec<R>, VerifyError> {
        let pubs = inputs
            .iter()
            .map(|v| v.public().ok_or_else(|| format!("formula {}: inputs are not public in this domain", f.name())))
            .collect::<Result<Vec<F128>, _>>()?;
        Ok(f.eval(&morps_cart::affine::Native, &pubs).into_iter().map(R::from_f128).collect())
    }
}

// ------------------------------------------------------------ leaves

/// A named public precomputation: a **leaf** (`docs/verifier-artifact.md`).
/// The public host-side `F128` work a verifier does around its [`Arith`]
/// arithmetic (folding a weight table at the challenges, building an eq
/// table) is routed through [`Source::leaf`] under a stable name: concrete
/// on every field-backed domain (the default method), recorded as the name
/// and inputs by a trace domain. The implementing types are the leaf
/// registry every interpreter must supply.
///
/// Context a leaf closes over (a table, an oracle) is public data the
/// artifact references by other means (`docs/verifier-artifact.md` §4a);
/// `eval` must be a pure function of its context and `inputs`.
pub trait Leaf {
    /// Stable registry name, e.g. `"core.eq_table"`: wire format, carried by
    /// the artifact.
    fn id(&self) -> &'static str;
    /// The concrete function, on public inputs.
    fn eval(&self, inputs: &[F128]) -> Vec<F128>;
    /// The protocol constants this instance closes over (a round constant, a
    /// size) as field elements, recorded per call in the artifact; an
    /// interpreter's supplied leaf must match. Two calls of one `id` differ
    /// only here.
    fn param(&self) -> Vec<F128> {
        Vec::new()
    }
    /// The content hash of the matrix `eval` closes over, for a leaf whose
    /// context is a committed matrix (`docs/verifier-artifact-format.md` §6).
    /// A recorder interns it into the tape's matrix table and stores the index
    /// on the call. `None` for every other leaf.
    fn matrix(&self) -> Option<[u8; 32]> {
        None
    }
}

/// The one output of a leaf or formula, `what` its id or name; another count
/// is refused.
pub fn one_output<V>(outs: Vec<V>, what: &str) -> Result<V, VerifyError> {
    <[V; 1]>::try_from(outs).map(|[o]| o).map_err(|o| format!("{what} returned {} outputs, not one", o.len()).into())
}

/// **A formula**: a public precomputation a verifier evaluates directly
/// (`docs/verifier-artifact-format.md` §4.1), written once over the values
/// it computes with ([`morps_cart::affine::Ops`]): at the field on every
/// deciding domain, and recorded as the tape's own nodes by a recording one
/// ([`Source::formula`]). Unlike a [`Leaf`] it has no id and no call: a
/// reader of the tape meets its nodes, never it.
pub trait Formula {
    /// What it computes, for a refusal's message.
    fn name(&self) -> &'static str;
    /// Its outputs at `inputs`, in `o`'s values.
    fn eval<R: Clone, O: morps_cart::affine::Ops<R>>(&self, o: &O, inputs: &[R]) -> Vec<R>;
}

/// The multilinear eq table over the input point: `2^n` values for `n`
/// inputs, entry `j` being `eq(point, j)` with bit `k` of `j` read against
/// `point[k]`, by doubling ([`crate::mle::eq_table_scaled_in`]).
pub struct EqTable;

impl Formula for EqTable {
    fn name(&self) -> &'static str {
        "core.eq_table"
    }
    fn eval<R: Clone, O: morps_cart::affine::Ops<R>>(&self, o: &O, inputs: &[R]) -> Vec<R> {
        crate::mle::eq_table_scaled_in(o, inputs, o.one())
    }
}

/// `y = M·x` for a setup-constant matrix `M ∈ F128^{n_out × n_in}`, named
/// by content hash through [`Leaf::matrix`].
///
/// A constant-matrix product is expressible in [`Arith`], so this leaf is an
/// exception on size grounds (`docs/zk-lincheck.md` §7.4): the PCS's
/// terminal weight's three fixed 128×128 maps are three calls, which
/// `crate::audit` prices as linear. The matrix is fixed by the field and
/// the packing basis, never per-proof data.
///
/// The hash is supplied, not computed: a matrix's identity is its CART
/// content hash (`docs/cart-format.md` §8), which morps-core cannot compute;
/// the equality is pinned by `morps_artifact::leaf`'s
/// `the_maps_are_the_matrices_they_name`.
pub struct LinearMap {
    /// `M`'s rows, `n_out` of them, each `n_in` long.
    rows: Vec<Vec<F128>>,
    /// Columns of `M`; kept apart so an `n_out = 0` map still has one.
    n_in: usize,
    /// The CART content hash of the same matrix.
    hash: [u8; 32],
}

/// Dimensions and hash, never the entries.
impl std::fmt::Debug for LinearMap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LinearMap")
            .field("n_in", &self.n_in)
            .field("n_out", &self.rows.len())
            .field("hash", &format_args!("{:02x}{:02x}..", self.hash[0], self.hash[1]))
            .finish()
    }
}

impl LinearMap {
    /// `M` from its rows, with the content hash of the matrix they describe.
    /// Errors unless there is at least one row and all are `n_in` long.
    pub fn new(rows: Vec<Vec<F128>>, hash: [u8; 32]) -> Result<Self, String> {
        let n_in = match rows.first() {
            Some(r) => r.len(),
            None => return Err("core.linear_map: a map with no rows names no matrix".into()),
        };
        if let Some(i) = rows.iter().position(|r| r.len() != n_in) {
            return Err(format!("core.linear_map: row {i} has {} entries, row 0 has {n_in}", rows[i].len()));
        }
        Ok(Self { rows, n_in, hash })
    }

    /// Columns of `M`: the input count.
    pub fn n_in(&self) -> usize {
        self.n_in
    }

    /// Rows of `M`: the output count.
    pub fn n_out(&self) -> usize {
        self.rows.len()
    }

    /// `M`'s rows.
    pub fn rows(&self) -> &[Vec<F128>] {
        &self.rows
    }

    /// The matrix's CART content hash (the tape's §6 table entry).
    pub fn hash(&self) -> [u8; 32] {
        self.hash
    }
}

impl Leaf for LinearMap {
    fn id(&self) -> &'static str {
        "core.linear_map"
    }
    /// `[n_in, n_out]`: two calls of this id differ in their matrix, and an
    /// interpreter checks the matrix it resolved against the param.
    fn param(&self) -> Vec<F128> {
        vec![F128::from_u128(self.n_in as u128), F128::from_u128(self.rows.len() as u128)]
    }
    fn matrix(&self) -> Option<[u8; 32]> {
        Some(self.hash)
    }
    fn eval(&self, inputs: &[F128]) -> Vec<F128> {
        assert_eq!(inputs.len(), self.n_in, "core.linear_map: one input per column of the matrix");
        self.rows.iter().map(|row| morps_field::dot(row, inputs)).collect()
    }
}

// ------------------------------------------------------------ source

/// Where a verifier's inputs come from and where its checks go: `message`
/// decides what a sent element means (its value, or `x + m`), `emit`
/// what a check becomes (a comparison, a PCS query, a row), and `leaf`
/// whether a public precomputation is performed or recorded. Sealed: the
/// one implementation is the handle's phase ([`crate::channel::Phase`]),
/// and its values are [`Fixed`].
pub trait Source: seal::Sealed {
    /// The value domain this source hands out: [`Fixed`] over a coefficient
    /// ring.
    type Val: Arith + seal::Wrap;

    /// The next prover message, its elements lifted into the value domain.
    /// Only `..M::ARITY` is meaningful.
    fn message<M: Message>(&mut self) -> Result<[Self::Val; MAX_ARITY], StreamError>;

    /// The next prover message, sent without a pad: the same read and
    /// absorb as [`Self::message`], but under the padded meaning its elements
    /// are constants, and a recording domain records it as
    /// [`crate::trace::Event::ReadClear`]. An opening's messages come this way
    /// (the mask is in the committed grid, `docs/verifier-artifact-format.md` §3). A
    /// forwarding source must forward it.
    fn clear_message<M: Message>(&mut self) -> Result<[Self::Val; MAX_ARITY], StreamError> {
        self.message::<M>()
    }

    /// The next prover message read as **padded** elements
    /// (`docs/zk-pads.md` §7.2): each element `t` went out as `x_t = v_t +
    /// m_t`, `m_t` its own committed pad ([`Slot::Msg`]`(t)` at coefficient
    /// one), and the read returns, per element, the value as sent and the
    /// true value. The read, the absorb and the slots claimed are
    /// [`Self::message`]'s. The one zk-aware read, used by the system
    /// protocol's verifier alone (`morps_snark::system`):
    ///
    /// - **clear**, `x_t` as sent, a constant in every meaning;
    /// - **truth**, `x_t + m_t`: under the padded meaning ([`Padded`] at
    ///   [`Unit`]) the pad slot at coefficient one, none at scale zero
    ///   ([`Zero`]); at `Native` on an unpadded proof the value itself; a
    ///   recording domain records [`crate::trace::Event::ReadMsg`] and builds
    ///   [`crate::trace::Node::Truth`]`(t)`.
    ///
    /// Both are fixed (`docs/transcript.md` §4.1): the clear value is an
    /// absorbed message (item 1) and the pad a committed cell (item 4),
    /// committed before the first challenge. Only `..M::ARITY` is
    /// meaningful.
    fn padded_message<M: Message>(&mut self) -> Result<PaddedMessage<Self::Val>, StreamError>;

    /// The one element of an arity-one message of kind `M` (what
    /// [`Self::message`] reads, its first element).
    fn scalar<M: Message>(&mut self) -> Result<Self::Val, StreamError> {
        debug_assert_eq!(M::ARITY, 1, "a scalar read of a message of arity {}", M::ARITY);
        let [x, ..] = self.message::<M>()?;
        Ok(x)
    }

    /// The next challenge, in the domain.
    fn challenge(&mut self) -> Self::Val;

    /// State one relation: this form vanishes. The plain verifier decides
    /// it on the spot, a recording domain records a check, the padded meaning
    /// collects a row.
    fn emit(&mut self, p: Self::Val);

    /// `n` challenges, in order.
    fn challenges(&mut self, n: usize) -> Vec<Self::Val> {
        (0..n).map(|_| self.challenge()).collect()
    }

    /// Read a run of eq-factored rounds: one message, one challenge and one
    /// [`crate::round::eq_round`] per entry of `taus` (round `i`'s zeroizer
    /// `taus[i]`). Returns the challenges in binding order ([`Bound`]) and the
    /// claim they leave. Which variable a round binds is the protocol's:
    /// [`Bound::into_point_top_first`] for an engine that folds the top variable
    /// first (`morps_sumcheck::fold`, `morps_sumcheck::sumcheck`, the PCS lincheck),
    /// [`Bound::into_point_low_first`] for the lookup-encode family. The
    /// prover's mirror is [`crate::channel::Sink::eq_rounds`]; `label` is
    /// carried for symmetry with it and not read (the verifier recovers no
    /// dropped coefficient to assert on).
    fn eq_rounds<M: Message>(&mut self, _label: &'static str, taus: &[Self::Val], sigma: Self::Val) -> Result<(Bound<Self::Val>, Self::Val), StreamError> {
        read_rounds::<_, M, _, _>(self, Update::Eq(taus), sigma, |s, _| Ok((s.message::<M>()?, s.challenge())))
    }

    /// Read a run of eq-factored rounds of a long tail: per entry of `taus`,
    /// `⌈degree / M::ARITY⌉` messages of kind `M` holding `q₁ … q_degree`,
    /// one challenge and one [`crate::round::eq_round_wide`]. An element
    /// past the degree is stated zero. Mirror
    /// [`crate::channel::Sink::eq_rounds_wide`].
    fn eq_rounds_wide<M: Message>(
        &mut self,
        _label: &'static str,
        taus: &[Self::Val],
        sigma: Self::Val,
        degree: usize,
    ) -> Result<(Bound<Self::Val>, Self::Val), StreamError> {
        let mut sigma = sigma;
        let mut rs = Bound::with_capacity(taus.len());
        for tau in taus {
            let mut tail = Vec::with_capacity(degree + M::ARITY);
            for _ in 0..degree.div_ceil(M::ARITY) {
                let wire = self.message::<M>()?;
                tail.extend(wire[..M::ARITY].iter().cloned());
            }
            for pad in tail.drain(degree..) {
                self.emit(pad);
            }
            let r = self.challenge();
            sigma = crate::round::eq_round_wide(tau, &sigma, &tail, &r).1;
            rs.push(r);
        }
        Ok((rs, sigma))
    }

    /// Read a run of sum rounds: one message, one challenge and one
    /// [`crate::round::sum_round`] each, as [`Self::eq_rounds`]; mirror
    /// [`crate::channel::Sink::sum_rounds`].
    fn sum_rounds<M: Message>(&mut self, _label: &'static str, n: usize, sigma: Self::Val) -> Result<(Bound<Self::Val>, Self::Val), StreamError> {
        read_rounds::<_, M, _, _>(self, Update::Sum(n), sigma, |s, _| Ok((s.message::<M>()?, s.challenge())))
    }

    /// [`Self::sum_rounds`] over [`Self::clear_message`] reads (an opening's
    /// rounds).
    fn clear_sum_rounds<M: Message>(&mut self, _label: &'static str, n: usize, sigma: Self::Val) -> Result<(Bound<Self::Val>, Self::Val), StreamError> {
        read_rounds::<_, M, _, _>(self, Update::Sum(n), sigma, |s, _| Ok((s.clear_message::<M>()?, s.challenge())))
    }

    /// [`Self::sum_rounds`] over [`Self::padded_message`] reads, the claim
    /// advanced on the truths (the system protocol's rounds).
    fn padded_sum_rounds<M: Message>(&mut self, _label: &'static str, n: usize, sigma: Self::Val) -> Result<(Bound<Self::Val>, Self::Val), StreamError> {
        read_rounds::<_, M, _, _>(self, Update::Sum(n), sigma, |s, _| Ok((s.padded_message::<M>()?.truth, s.challenge())))
    }

    /// A named public precomputation on challenge-derived inputs. The default
    /// evaluates now, via [`Arith::public`] (every field-backed domain); a domain
    /// whose values do not answer `public()` overrides it to record
    /// `(f.id(), inputs)`. Route every public precomputation through here.
    fn leaf(&mut self, f: &dyn Leaf, inputs: &[Self::Val]) -> Result<Vec<Self::Val>, VerifyError>;

    /// A public precomputation the verifier evaluates directly
    /// ([`Formula`]): evaluated now on public inputs by every deciding
    /// domain, recorded as its nodes by a recording one. A secret input is
    /// refused, as a leaf's is.
    fn formula<F: Formula>(&mut self, f: &F, inputs: &[Self::Val]) -> Result<Vec<Self::Val>, VerifyError>;

    /// A shape or program constant ([`Constants`]): `c` lifted into the
    /// domain. Never a value from outside the program.
    fn constant(&self, c: F128) -> Self::Val {
        self.constants().constant(c)
    }

    /// The domain's [`Constants`], for a helper that lifts program constants.
    fn constants(&self) -> Constants<Self::Val> {
        Constants::fixed()
    }
}

/// The loop under [`Source::eq_rounds`], [`Source::sum_rounds`],
/// [`Source::clear_sum_rounds`], [`Source::padded_sum_rounds`] and
/// [`crate::channel::Verifier::phased_sum_rounds`]: per round, a message and
/// its challenge from `read`, and the claim advanced by `update`.
pub(crate) fn read_rounds<K: ?Sized, M: Message, V: Arith, E>(
    k: &mut K,
    update: Update<'_, V>,
    sigma: V,
    mut read: impl FnMut(&mut K, usize) -> Result<([V; MAX_ARITY], V), E>,
) -> Result<(Bound<V>, V), E> {
    let n = update.rounds();
    let mut sigma = sigma;
    let mut rs = Bound::with_capacity(n);
    for i in 0..n {
        let (wire, r) = read(k, i)?;
        sigma = update.next(i, &sigma, &wire[..M::ARITY], &r);
        rs.push(r);
    }
    Ok((rs, sigma))
}

/// A claim in a domain: a point and the value taken there (what the
/// lookup-encode phases, the keccak layers and the chain's witness tail end
/// with). A field element on a native run, an [`Affine`] form on a padded
/// one.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
#[must_use = "a claim: discharge it or hand it on"]
pub struct Claim<V = F128> {
    /// The point.
    pub point: Vec<V>,
    /// The value claimed there.
    pub eval: V,
}

/// One message read as padded elements ([`Source::padded_message`]): per
/// element, the value as sent and the true value. Only `..M::ARITY` of
/// each is meaningful; the rest are zero.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PaddedMessage<V> {
    /// `x_t` as sent, a constant in every meaning, free to multiply.
    pub clear: [V; MAX_ARITY],
    /// `x_t + m_t`, the clear value plus its pad (equal to `clear` at
    /// `Native` and at scale zero).
    pub truth: [V; MAX_ARITY],
}

impl<V> PaddedMessage<V> {
    /// Apply `f` to every value, keeping which side it is on.
    pub fn map<W>(self, mut f: impl FnMut(V) -> W) -> PaddedMessage<W> {
        PaddedMessage { clear: self.clear.map(&mut f), truth: self.truth.map(&mut f) }
    }
}

/// A choice of meaning for a protocol run, as a value. [`Source`] is what
/// one sub-protocol reads from; `Domain` hands out sources and collects
/// what they produced, the run's state across sub-protocols (a padded run
/// numbers pad slots continuously and gathers every row). A protocol
/// needs two items: the domain-generic arithmetic and one wrapper that
/// opens a source, runs it and closes it.
///
/// **\[pin\] One verifier per protocol; the domain is the mode.** `Native`
/// decides each relation on the spot, `Padded` records it as a row, `Trace`
/// records it as an artifact instruction ([`Source::emit`] is the one
/// primitive). A `verify_*` function is an adapter that names one domain
/// and shapes its output (a claim, rows, a tape), never a second verifier.
/// Two walks differing only in domain are a regression: the mode belongs in
/// the caller's type, never in a function name or a statement field.
///
/// Sealed: every domain is morps-core's. Its hooks compute in the
/// coefficient ring (`seal::Wrap::Raw`); only the handle
/// ([`crate::channel::Verifier`]) and its phase wrap what they return into
/// [`Self::Val`], so a hook called on a bare domain mints nothing.
pub trait Domain: seal::Sealed {
    /// The value domain every source of this domain hands out: [`Fixed`]
    /// over the coefficient ring.
    type Val: Arith + seal::Wrap;
    /// The source one sub-protocol reads from: a phase over the proof's
    /// stream (`'r`), borrowed for the phase (`'a`).
    type Src<'a, 'r: 'a>: seal::RawSource<Raw = <Self::Val as seal::Wrap>::Raw>;
    /// One query set ([`crate::query::Opening`]), its values raw, its
    /// advice the handle's: checked ([`crate::query::check`]) at a deciding
    /// domain, recorded at a recording one.
    fn query_set(&mut self, set: crate::query::Opening<'_, <Self::Val as seal::Wrap>::Raw>, advice: &mut crate::query::Advice<'_>) -> Result<(), VerifyError>;

    /// Begin one sub-protocol, reading its messages from `reader`, the
    /// handle's cursor over the proof's stream
    /// (`docs/proof-format.md` §5.2).
    fn open<'a, 'r: 'a>(&mut self, sponge: &'a mut Transcript, reader: &'a mut ProofReader<'r>, shape: Shape, var: usize) -> Self::Src<'a, 'r>;

    /// End it: check the walk, and take back whatever the run accumulates.
    fn close(&mut self, src: Self::Src<'_, '_>) -> Result<(), VerifyError>;

    /// Lift a value into the domain as a public constant. Test-only
    /// (`docs/transcript.md` §4.1): a value lifted from outside is fixed
    /// by nothing, so only a test may hand one to a verifier; protocol code
    /// takes program constants through its handle ([`Constants`]).
    #[cfg(any(test, feature = "testing"))]
    fn lift(&self, v: F128) -> Self::Val {
        seal::Wrap::wrap(<<Self::Val as seal::Wrap>::Raw as Ring>::from_f128(v))
    }

    /// A public input of the run: a value the verifier is given rather than
    /// reads off the proof, such as its verifier key
    /// (`docs/recursion.md` §7.1). Deciding domains lift it like a
    /// constant; a recording domain names it as a tape input.
    fn input(&mut self, v: F128) -> <Self::Val as seal::Wrap>::Raw {
        Ring::from_f128(v)
    }

    /// A challenge drawn by a driver between sub-protocols (a row challenge, a
    /// batching scalar): the same squeeze as [`Source::challenge`], numbered in
    /// the same sequence by a recording domain. A driver that squeezes the
    /// transcript directly produces a value no tape can name.
    fn challenge(&mut self, sponge: &mut Transcript) -> <Self::Val as seal::Wrap>::Raw {
        Ring::from_f128(sponge.challenge())
    }

    /// The `k`-th committed cell of the opening's z region ([`Slot::Z`]) as a
    /// value: an incoming claim to a verifier that never sees it. The default
    /// refuses; only a domain whose values carry slots has one.
    fn z_cell(&mut self, k: u32) -> Result<<Self::Val as seal::Wrap>::Raw, VerifyError> {
        Err(format!("z cell {k}: this domain has no committed cells").into())
    }

    /// A named public precomputation performed by a driver between
    /// sub-protocols (where no [`Source`] is open). Same contract and default
    /// as [`Source::leaf`]; a recording domain overrides both, sharing one
    /// leaf-call numbering.
    fn leaf(&mut self, f: &dyn Leaf, inputs: &[<Self::Val as seal::Wrap>::Raw]) -> Result<Vec<<Self::Val as seal::Wrap>::Raw>, VerifyError> {
        seal::evaluate(f, inputs)
    }

    /// A formula evaluated by a driver between sub-protocols. Same contract
    /// and default as [`Source::formula`]; a recording domain overrides both,
    /// sharing one gate table.
    fn formula<F: Formula>(&mut self, f: &F, inputs: &[<Self::Val as seal::Wrap>::Raw]) -> Result<Vec<<Self::Val as seal::Wrap>::Raw>, VerifyError> {
        seal::evaluate_formula(f, inputs)
    }
}

/// Run it for real: relations are decided as they are emitted. Test
/// support: a deployed proof is decided by the decider.
#[derive(Clone, Copy, Debug, Default)]
pub struct Native;

impl seal::Sealed for Native {}

impl Domain for Native {
    type Val = Fixed<F128>;
    type Src<'a, 'r: 'a> = NativeSource<'a, 'r>;

    fn query_set(&mut self, set: crate::query::Opening<'_, F128>, advice: &mut crate::query::Advice<'_>) -> Result<(), VerifyError> {
        crate::query::decide(set, advice, &mut crate::query::PlainHash)
    }

    fn open<'a, 'r: 'a>(&mut self, sponge: &'a mut Transcript, reader: &'a mut ProofReader<'r>, shape: Shape, var: usize) -> NativeSource<'a, 'r> {
        NativeSource::new(sponge, reader, shape, var)
    }

    fn close(&mut self, src: NativeSource<'_, '_>) -> Result<(), VerifyError> {
        src.finish()
    }
}

// ------------------------------------------------------------- the pad scale

/// The coefficient a padded element's pad carries in the padded meaning
/// (`docs/zk-pads.md` §3.3): [`Unit`] (the pad at coefficient one: the
/// padded mode) or [`Zero`] (no pad term: the clear mode). The choice is a
/// type, never a test of a value.
pub trait PadScale: Copy + Default + std::fmt::Debug + 'static {
    /// What a pad contributes, `term()`: its term, run or coefficients at
    /// [`Unit`], none at [`Zero`] (where the mode commits no pads).
    fn pad<T>(term: impl FnOnce() -> T) -> Option<T>;
}

/// No pad term: the clear mode's pad scale.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Zero;

impl PadScale for Zero {
    fn pad<T>(_: impl FnOnce() -> T) -> Option<T> {
        None
    }
}

/// Every pad at coefficient one: the padded mode's pad scale. A [`Padded`]
/// domain at `Unit` reads a padded element's truth as `x + m_t` and collects
/// the system protocol's round chains (`morps_snark::system`) as rows over the
/// pads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Unit;

impl PadScale for Unit {
    fn pad<T>(term: impl FnOnce() -> T) -> Option<T> {
        Some(term())
    }
}

/// The padded meaning (`docs/zk-pads.md` §5): relations become rows affine
/// in the pads; the slot cursor and the rows live here. `R` is the pad
/// scale ([`PadScale`]).
#[derive(Clone, Debug)]
pub struct Padded<C: Ring = F128, R: PadScale = Unit> {
    next: u32,
    rows: Vec<Affine<C>>,
    atoms: crate::interp::Atoms<F128>,
    inputs: Vec<F128>,
    at: PhantomData<R>,
}

impl<C: Ring, R: PadScale> Padded<C, R> {
    /// The domain at the scale its type fixes: one at [`Unit`], zero at
    /// [`Zero`].
    pub fn at_scale() -> Self {
        Self { next: 0, rows: Vec::new(), atoms: Default::default(), inputs: Vec::new(), at: PhantomData }
    }

    /// An atom of the run so far, as this domain holds it (a constant
    /// form): an element as sent, a challenge, an input, a leaf's output.
    /// `None` for one the run has not made.
    pub(crate) fn atom(&self, a: crate::trace::Recorded) -> Option<Affine<C>> {
        self.atoms.get(a, &self.inputs).map(|v| Affine::constant(C::from_f128(v)))
    }

    /// The run's atoms so far ([`crate::interp::Atoms`]): every element read
    /// as sent, every challenge, every leaf's outputs, in order — what the
    /// compiled tape's run over the same stream resolves.
    pub fn atoms(&self) -> &crate::interp::Atoms<F128> {
        &self.atoms
    }

    /// Rows emitted so far, in the order the run emitted them.
    pub fn rows(&self) -> &[Affine<C>] {
        &self.rows
    }

    /// Drain the rows, keeping the domain (its scale and slot cursor), for a driver
    /// that continues (the level's opening): fixed, as every value the walk
    /// emitted was.
    pub fn take_rows(&mut self) -> Vec<Fixed<Affine<C>>> {
        std::mem::take(&mut self.rows).into_iter().map(Fixed).collect()
    }

    /// Field elements read so far, hence pad slots claimed.
    pub fn slots(&self) -> u32 {
        self.next
    }
}

impl<C: Ring, R: PadScale> seal::Sealed for Padded<C, R> {}

impl<C: Ring, R: PadScale> Domain for Padded<C, R> {
    type Val = Fixed<Affine<C>>;
    type Src<'a, 'r: 'a> = PaddedSource<'a, 'r, C, R>;

    fn query_set(&mut self, set: crate::query::Opening<'_, Affine<C>>, advice: &mut crate::query::Advice<'_>) -> Result<(), VerifyError> {
        crate::query::decide(set, advice, &mut crate::query::PlainHash)
    }

    fn open<'a, 'r: 'a>(&mut self, sponge: &'a mut Transcript, reader: &'a mut ProofReader<'r>, shape: Shape, var: usize) -> PaddedSource<'a, 'r, C, R> {
        PaddedSource::new(sponge, reader, shape, var, self.next)
    }

    fn close(&mut self, mut src: PaddedSource<'_, '_, C, R>) -> Result<(), VerifyError> {
        self.next = src.next_slot();
        self.atoms.extend(std::mem::take(&mut src.atoms));
        self.rows.extend(src.finish()?);
        Ok(())
    }

    fn challenge(&mut self, sponge: &mut Transcript) -> Affine<C> {
        let c = sponge.challenge();
        self.atoms.challenges.push(c);
        Affine::constant(C::from_f128(c))
    }

    fn z_cell(&mut self, k: u32) -> Result<Affine<C>, VerifyError> {
        C::z_cell(k).map(Affine::constant)
    }

    fn input(&mut self, v: F128) -> Affine<C> {
        self.inputs.push(v);
        Affine::constant(C::from_f128(v))
    }

    fn leaf(&mut self, f: &dyn Leaf, inputs: &[Affine<C>]) -> Result<Vec<Affine<C>>, VerifyError> {
        record_leaf(&mut self.atoms, f, inputs)
    }
}

// ------------------------------------------------------ two sources

use crate::channel::{PhaseReader, Shape};
use crate::transcript::Transcript;
use crate::wire::ProofReader;

/// The executable verifier: messages mean their own value, and an emitted
/// relation is checked on the spot.
pub struct NativeSource<'a, 'r> {
    chan: PhaseReader<'a, 'r>,
    failed: Option<usize>,
    emitted: usize,
}

impl<'a, 'r> NativeSource<'a, 'r> {
    /// Open the source over one sub-protocol's `shape`: the phase reader with
    /// a verdict attached.
    pub fn new(sponge: &'a mut Transcript, reader: &'a mut ProofReader<'r>, shape: Shape, var: usize) -> Self {
        Self { chan: PhaseReader::new(sponge, reader, shape, var), failed: None, emitted: 0 }
    }

    /// The walk and count checks, plus the verdict on every relation emitted.
    pub fn finish(self) -> Result<(), VerifyError> {
        if let Some(i) = self.failed {
            return Err(VerifyError::reject(i));
        }
        Ok(self.chan.finalize()?)
    }
}

impl seal::RawSource for NativeSource<'_, '_> {
    type Raw = F128;

    fn message<M: Message>(&mut self) -> Result<[F128; MAX_ARITY], StreamError> {
        self.chan.elements::<M>()
    }

    /// No pad here: the value read is both (an unpadded proof).
    fn padded_message<M: Message>(&mut self) -> Result<PaddedMessage<F128>, StreamError> {
        let v = self.chan.elements::<M>()?;
        Ok(PaddedMessage { clear: v, truth: v })
    }

    fn challenge(&mut self) -> F128 {
        self.chan.challenge()
    }

    fn emit(&mut self, p: F128) {
        // Nothing is secret here, so a relation with an empty oracle part is
        // decided now.
        if !p.is_zero() && self.failed.is_none() {
            self.failed = Some(self.emitted);
        }
        self.emitted += 1;
    }
}

/// The padded verifier: the `t`-th element sent means its value, and a
/// padded read's truth is `x_t + s·m_t`, `s` the pad scale ([`PadScale`]);
/// an emitted relation becomes a row over the committed unknowns. `t` counts field elements across the whole
/// transcript ([`Slot::Msg`] is defined by transcript position), resumed
/// across sub-protocols so slots match a prover that drew pads in send
/// order.
pub struct PaddedSource<'a, 'r, C: Ring = F128, R: PadScale = Unit> {
    chan: PhaseReader<'a, 'r>,
    next: u32,
    rows: Vec<Affine<C>>,
    atoms: crate::interp::Atoms<F128>,
    at: PhantomData<R>,
}

/// A leaf evaluated on public inputs ([`seal::evaluate`]), its outputs kept
/// among `atoms`.
fn record_leaf<C: Ring>(atoms: &mut crate::interp::Atoms<F128>, f: &dyn Leaf, inputs: &[Affine<C>]) -> Result<Vec<Affine<C>>, VerifyError> {
    let outs = seal::evaluate::<Affine<C>>(f, inputs)?;
    atoms.leaves.push(outs.iter().map(|o| o.public().expect("a leaf's outputs are public")).collect());
    Ok(outs)
}

impl<'a, 'r, C: Ring, R: PadScale> PaddedSource<'a, 'r, C, R> {
    /// Open the source over one sub-protocol's `shape`, with the slot index
    /// its first element will claim.
    pub fn new(sponge: &'a mut Transcript, reader: &'a mut ProofReader<'r>, shape: Shape, var: usize, first_slot: u32) -> Self {
        Self { chan: PhaseReader::new(sponge, reader, shape, var), next: first_slot, rows: Vec::new(), atoms: Default::default(), at: PhantomData }
    }

    /// The slot index the next element sent will claim.
    pub fn next_slot(&self) -> u32 {
        self.next
    }

    /// The emitted relations and the walk check. Each row is one row of `P̂`
    /// (its coefficients) with its right-hand side (its constant part); the
    /// slots across the rows are `U` and `V`.
    pub fn finish(self) -> Result<Vec<Affine<C>>, VerifyError> {
        self.chan.finalize()?;
        Ok(self.rows)
    }
}

impl<C: Ring, R: PadScale> seal::RawSource for PaddedSource<'_, '_, C, R> {
    type Raw = Affine<C>;

    /// The element as sent, a constant (`docs/zk-pads.md` §3.3: a compiled
    /// tape's read means its value; a pad enters only where the system reads
    /// it, [`Self::padded_message`]). The slot numbering advances.
    fn message<M: Message>(&mut self) -> Result<[Affine<C>; MAX_ARITY], StreamError> {
        let raw = self.chan.elements::<M>()?;
        self.next += M::ARITY as u32;
        self.atoms.msgs.extend_from_slice(&raw[..M::ARITY]);
        Ok(std::array::from_fn(|i| if i < M::ARITY { Affine::constant(C::from_f128(raw[i])) } else { Affine::zero() }))
    }

    /// The clear value is the constant sent; the truth adds the element's
    /// pad, `m_t` at [`Unit`] and none at [`Zero`] ([`PadScale::pad`]). The
    /// slots are claimed as [`Self::message`] claims them.
    fn padded_message<M: Message>(&mut self) -> Result<PaddedMessage<Affine<C>>, StreamError> {
        let raw = self.chan.elements::<M>()?;
        let base = self.next;
        self.next += M::ARITY as u32;
        self.atoms.msgs.extend_from_slice(&raw[..M::ARITY]);
        let clear: [Affine<C>; MAX_ARITY] = std::array::from_fn(|i| if i < M::ARITY { Affine::constant(C::from_f128(raw[i])) } else { Affine::zero() });
        let pad = |i: usize| R::pad(|| Affine::slot(Slot::Msg(base + i as u32), C::one())).filter(|_| i < M::ARITY);
        let truth = std::array::from_fn(|i| pad(i).map_or_else(|| clear[i].clone(), |m| clear[i].add(&m)));
        Ok(PaddedMessage { clear, truth })
    }

    fn challenge(&mut self) -> Affine<C> {
        let c = self.chan.challenge();
        self.atoms.challenges.push(c);
        Affine::constant(C::from_f128(c))
    }

    fn emit(&mut self, p: Affine<C>) {
        self.rows.push(p);
    }

    fn leaf(&mut self, f: &dyn Leaf, inputs: &[Affine<C>]) -> Result<Vec<Affine<C>>, VerifyError> {
        record_leaf(&mut self.atoms, f, inputs)
    }
}

// ----------------------------------------------------- counting domain

#[cfg(any(test, feature = "testing"))]
pub use counting::{Counted, Counting, CountingSource};

/// The counting domain, for a census: tests and the measurement binaries
/// (`testing`).
#[cfg(any(test, feature = "testing"))]
mod counting {
    use super::*;

    thread_local! {
        /// Multiplications [`Counted`] has performed on this thread since
        /// the last [`Counting::reset`].
        static COUNTED_MULS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    /// `F128` that counts its own multiplications: a verifier's arithmetic
    /// cost as circuit gates, measured by doing it. The value rides along, so a
    /// run in this ring is the real run ([`Arith::public`] answers, a leaf
    /// evaluates). The tally is thread-local because [`Arith::zero`],
    /// [`Arith::one`] and [`Ring::from_f128`] mint values with no counter to
    /// point at. A square is not counted: it is the Frobenius, priced as no
    /// gate everywhere ([`Arith::square`]).
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Counted(pub F128);

    impl Arith for Counted {
        fn zero() -> Self {
            Counted(F128::ZERO)
        }
        fn one() -> Self {
            Counted(F128::ONE)
        }
        fn add(&self, rhs: &Self) -> Self {
            Counted(self.0 + rhs.0)
        }
        fn mul(&self, rhs: &Self) -> Self {
            COUNTED_MULS.with(|c| c.set(c.get() + 1));
            Counted(self.0 * rhs.0)
        }
        /// Uncounted: the Frobenius is no multiplication gate.
        fn square(&self) -> Self {
            Counted(F128::square(self.0))
        }
        fn is_zero(&self) -> bool {
            self.0.is_zero()
        }
        fn public(&self) -> Option<F128> {
            Some(self.0)
        }
    }

    impl Ring for Counted {
        fn from_f128(v: F128) -> Self {
            Counted(v)
        }
    }

    /// Run it for real and count the multiplications: [`Native`] over
    /// [`Counted`], so a census is a run of the protocol, shared round walkers
    /// included. Relations are decided as at `Native`. [`Counting::reset`] and
    /// [`Counting::total`] bracket the part being priced; the counter is per
    /// thread (parallel test threads do not see each other).
    ///
    /// It is in `morps-core` because [`Domain::open`] names the bare sponge,
    /// which `morps-core/tests/no_bare_transcript.rs` allows in this file and a
    /// few others only.
    #[derive(Clone, Copy, Debug, Default)]
    pub struct Counting;

    impl Counting {
        /// Start a fresh count on this thread.
        pub fn reset() {
            COUNTED_MULS.with(|c| c.set(0));
        }

        /// Multiplications since the last [`Counting::reset`].
        pub fn total() -> usize {
            COUNTED_MULS.with(std::cell::Cell::get)
        }
    }

    impl seal::Sealed for Counting {}

    impl Domain for Counting {
        type Val = Fixed<Counted>;
        type Src<'a, 'r: 'a> = CountingSource<'a, 'r>;

        fn query_set(&mut self, set: crate::query::Opening<'_, Counted>, advice: &mut crate::query::Advice<'_>) -> Result<(), VerifyError> {
            crate::query::decide(set, advice, &mut crate::query::PlainHash)
        }

        fn open<'a, 'r: 'a>(&mut self, sponge: &'a mut Transcript, reader: &'a mut ProofReader<'r>, shape: Shape, var: usize) -> CountingSource<'a, 'r> {
            CountingSource { inner: NativeSource::new(sponge, reader, shape, var) }
        }

        fn close(&mut self, src: CountingSource<'_, '_>) -> Result<(), VerifyError> {
            src.inner.finish()
        }
    }

    /// [`Counting`]'s source: [`NativeSource`] with its values lifted into
    /// [`Counted`], adding no arithmetic of its own.
    pub struct CountingSource<'a, 'r> {
        inner: NativeSource<'a, 'r>,
    }

    impl seal::RawSource for CountingSource<'_, '_> {
        type Raw = Counted;

        fn message<M: Message>(&mut self) -> Result<[Counted; MAX_ARITY], StreamError> {
            Ok(self.inner.message::<M>()?.map(Counted))
        }

        fn clear_message<M: Message>(&mut self) -> Result<[Counted; MAX_ARITY], StreamError> {
            Ok(self.inner.clear_message::<M>()?.map(Counted))
        }

        fn padded_message<M: Message>(&mut self) -> Result<PaddedMessage<Counted>, StreamError> {
            Ok(self.inner.padded_message::<M>()?.map(Counted))
        }

        fn challenge(&mut self) -> Counted {
            Counted(self.inner.challenge())
        }

        /// Decided on the spot, as [`Native`] decides it: a census run is also a
        /// verifying run.
        fn emit(&mut self, p: Counted) {
            self.inner.emit(p.0)
        }
    }
}

// ------------------------------------------------------- padded prover

/// The pads a padded prover committed to, and how far through them it is.
/// One `PadCursor` is threaded across every sub-protocol of a run ([`Slot::Msg`]
/// is defined by position in the whole transcript), so the cursor keeps
/// slot numbering in step with the verifier's [`PaddedSource`].
pub struct PadCursor {
    pads: Vec<F128>,
    next: usize,
}

impl PadCursor {
    /// Pure pads (`docs/zk-pads.md` §7.1): `pads[t]` is the pad of the
    /// `t`-th field element sent, at coefficient one, committed before the
    /// first challenge. What a [`Padding`] prover sends through. A slot an
    /// unpadded message claims (the cap, the system's landing) is passed
    /// over, its entry never read.
    pub fn new(pads: Vec<F128>) -> Self {
        Self { pads, next: 0 }
    }

    /// The slot index the next element sent will claim.
    pub fn next_slot(&self) -> u32 {
        self.next as u32
    }

    /// The value of a pad slot, for checking an emitted row.
    pub fn value(&self, s: &Slot) -> F128 {
        match s {
            Slot::Msg(t) => self.pads[*t as usize],
            Slot::Z(_) => panic!("sym: a z cell is not a pad"),
        }
    }

    /// Pass over `n` slots without drawing their pads (a message sent in
    /// the clear).
    fn skip(&mut self, n: usize) {
        assert!(self.next + n <= self.pads.len(), "pads exhausted at slot {}", self.next);
        self.next += n;
    }

    fn draw(&mut self, n: usize) -> &[F128] {
        let (a, b) = (self.next, self.next + n);
        assert!(b <= self.pads.len(), "pads exhausted at slot {a}");
        self.next = b;
        &self.pads[a..b]
    }
}

/// How a prover's messages reach the transcript: the prover side's
/// [`Domain`]. The pad of an element is fixed by its position in the whole
/// transcript, so the strategy lives in the
/// [`Prover`](crate::channel::Prover) handle for the whole proof, and the
/// phase writer ([`ProverPhase`](crate::channel::ProverPhase)) asks it one
/// question per message: what goes on the wire. [`Plain`] sends what the
/// prover computed; [`Padding`] sends `v + m`. Not polymorphism over a
/// value type: both write `F128` into the same sponge, record and cursor,
/// differing only in [`Sinks::outgoing`] (`docs/transcript.md` §4).
///
/// **\[pin\] The mode is the type.** No `Option<&mut PadCursor>`, no `_padded`
/// twin: a caller names `Plain` or `Padding`, as a verifier names
/// `Native`, `Padded` or `Trace`.
pub trait Sinks {
    /// Transform one message's elements on the way out, in place: `vals`
    /// arrives holding what the prover computed (`M::ARITY` elements of kind
    /// `tag`) and leaves holding what the sponge, the record and the verifier
    /// see. The default sends them unchanged. Called before the phase cursor
    /// advances and before the absorb.
    fn outgoing(&mut self, tag: u8, vals: &mut [F128]) {
        let _ = (tag, vals);
    }

    /// A message sent without a pad
    /// ([`crate::channel::Sink::clear_message`]) still claims its slots: a
    /// strategy with a per-slot cursor advances it by `n`.
    fn clear_outgoing(&mut self, tag: u8, n: usize) {
        let _ = (tag, n);
    }
}

/// Send what the prover computed.
#[derive(Clone, Copy, Debug, Default)]
pub struct Plain;

impl Sinks for Plain {}

/// Send `v + m_t` (`docs/zk-pads.md` §7.1), `m_t` the pad of the element's
/// slot, drawn from one cursor over a [`PadCursor::new`] in transcript order:
/// the pure-pad prover. Slot numbering is the verifier's ([`Slot::Msg`]);
/// a message sent in the clear claims its slots and draws no pad.
pub struct Padding<'m> {
    pads: &'m mut PadCursor,
}

impl<'m> Padding<'m> {
    /// Pad through `pads`, from its current cursor.
    pub fn new(pads: &'m mut PadCursor) -> Self {
        Self { pads }
    }
}

impl Sinks for Padding<'_> {
    /// Add each element's own pad, from the cursor.
    fn outgoing(&mut self, _tag: u8, vals: &mut [F128]) {
        let n = vals.len();
        for (v, &m) in vals.iter_mut().zip_eq(self.pads.draw(n)) {
            *v += m;
        }
    }

    /// The slots are claimed and their pads left undrawn.
    fn clear_outgoing(&mut self, _tag: u8, n: usize) {
        self.pads.skip(n);
    }
}

#[cfg(test)]
mod tests {
    use super::seal::RawSource;
    use super::*;

    fn f(v: u128) -> F128 {
        F128::from_u128(v)
    }
    fn k(v: u128) -> Affine<F128> {
        Affine::constant(f(v))
    }
    fn b(t: u32) -> Affine<F128> {
        Affine::slot(Slot::Msg(t), F128::ONE)
    }

    /// With no slots in play the affine domain is the field.
    #[test]
    fn constants_behave_like_the_field() {
        let (x, y) = (k(3), k(5));
        assert_eq!(*x.add(&y).constant_part(), f(3) + f(5));
        assert_eq!(*x.mul(&y).constant_part(), f(3) * f(5));
        assert!(x.add(&y).linear_part().is_empty());
        assert!(x.mul(&y).linear_part().is_empty());
    }

    /// Char 2: a term added to itself disappears from the representation.
    #[test]
    fn cancellation_removes_the_term() {
        let s = b(7);
        assert!(s.add(&s).is_zero());
        assert!(s.add(&s).linear_part().is_empty());
    }

    /// **No product of two pads**: two padded values multiplied is refused,
    /// in every build, whatever their coefficients — no slot would hold
    /// `m₀·m₁`.
    #[test]
    #[should_panic(expected = "no slot holds a product of two pads")]
    fn a_product_of_two_padded_values_is_refused() {
        let rho = f(0x9e37_79b9);
        let m0 = k(0x1111).add(&Affine::slot(Slot::Msg(0), rho));
        let m1 = k(0x2222).add(&Affine::slot(Slot::Msg(1), rho));
        let _ = m0.mul(&m1);
    }

    /// A pad squared is a product of two pads too.
    #[test]
    #[should_panic(expected = "no slot holds a product of two pads")]
    fn a_squared_pad_is_refused() {
        let _ = b(4).square();
    }

    /// A clear value times a padded one stays linear: no product slot.
    #[test]
    fn a_clear_times_a_padded_value_is_linear() {
        let rho = f(0x77);
        let p = k(0x1111).mul(&k(0x2222).add(&Affine::slot(Slot::Msg(3), rho)));
        assert_eq!(*p.constant_part(), f(0x1111) * f(0x2222));
        assert_eq!(p.linear_part(), &[(Slot::Msg(3), f(0x1111) * rho)]);
    }

    /// The default `leaf` evaluates the concrete function on `public()` inputs
    /// and lifts the outputs.
    #[test]
    fn default_leaf_evaluates_concretely() {
        struct Stub;
        impl seal::RawSource for Stub {
            type Raw = F128;
            fn message<M: Message>(&mut self) -> Result<[F128; MAX_ARITY], StreamError> {
                unreachable!("leaf needs no messages")
            }
            fn padded_message<M: Message>(&mut self) -> Result<PaddedMessage<F128>, StreamError> {
                unreachable!("leaf needs no messages")
            }
            fn challenge(&mut self) -> F128 {
                unreachable!("leaf needs no challenges")
            }
            fn emit(&mut self, _p: F128) {
                unreachable!("leaf emits nothing")
            }
        }
        let point = [f(0x1111), f(0x2222), f(0x3333)];
        let m = LinearMap::new(vec![vec![f(1), f(2), f(3)], vec![f(5), f(0), f(7)]], [0; 32]).unwrap();
        let got = Stub.leaf(&m, &point).unwrap();
        assert_eq!(got, m.eval(&point));
    }

    /// The linear map is `M·x` read row by row, its `param` is the two
    /// dimensions, and its matrix context is the hash it was built with.
    #[test]
    fn the_linear_map_is_the_matrix_product() {
        // A 3 x 2 map, worked out by hand.
        let rows = vec![vec![f(1), f(0)], vec![f(0), f(1)], vec![f(2), f(3)]];
        let m = LinearMap::new(rows, [0xABu8; 32]).unwrap();
        assert_eq!((m.n_in(), m.n_out()), (2, 3));
        assert_eq!(m.id(), crate::leaf::LINEAR_MAP, "the id constant and the impl agree");
        assert_eq!(m.param(), vec![f(2), f(3)], "param is [n_in, n_out]");
        assert_eq!(m.matrix(), Some([0xABu8; 32]));

        let x = [f(5), f(7)];
        assert_eq!(m.eval(&x), vec![f(5), f(7), f(2) * f(5) + f(3) * f(7)]);
    }

    /// The counting ring prices a product, leaves the Frobenius alone, and
    /// carries the real value.
    #[test]
    fn counting_prices_a_product_and_not_a_square() {
        Counting::reset();
        let (a, b) = (Counted(f(3)), Counted(f(5)));
        let p = a.mul(&b);
        assert_eq!(Counting::total(), 1, "one product, one gate");
        let s = a.square();
        assert_eq!(Counting::total(), 1, "the Frobenius is no gate");
        assert_eq!(p.0, f(3) * f(5), "the value rides along");
        assert_eq!(s.0, F128::square(f(3)));
        Counting::reset();
        assert_eq!(Counting::total(), 0);
    }

    /// A ragged or empty row list is refused at construction, where the
    /// caller still knows what it was describing.
    #[test]
    fn a_map_that_is_not_a_matrix_is_refused() {
        assert!(matches!(LinearMap::new(Vec::new(), [0u8; 32]), Err(e) if e.contains("no rows")), "no rows");
        let ragged = vec![vec![f(1), f(2)], vec![f(3)]];
        let err = LinearMap::new(ragged, [0u8; 32]).unwrap_err();
        assert!(err.contains("row 1"), "{err}");
    }

    /// A plain read is its constant at every scale and the slot cursor
    /// advances (a compiled tape's read means its value, `docs/zk-pads.md`
    /// §3.3; only a padded read's truth names a pad).
    #[test]
    fn a_plain_read_is_its_constant_at_every_scale() {
        fn read<R: PadScale>(mut dom: Padded<F128, R>) -> (Vec<Affine<F128>>, u32) {
            let mut bytes = vec![0u8; 2 * morps_field::ELEM_BYTES];
            crate::wire::add(&mut bytes, 0, 0, f(9));
            crate::wire::add(&mut bytes, 0, 1, f(11));
            let mut sponge = Transcript::new(b"sym-test");
            let mut reader = ProofReader::new(&bytes);
            let mut src = dom.open(&mut sponge, &mut reader, crate::channel::SUM_SHAPE, 1);
            let m = src.message::<crate::channel::RoundPair>().expect("reads");
            dom.close(src).expect("closes");
            (m[..2].to_vec(), dom.slots())
        }
        assert_eq!(read(Padded::<F128, Unit>::at_scale()), (vec![k(9), k(11)], 2));
        assert_eq!(read(Padded::<F128, Zero>::at_scale()), (vec![k(9), k(11)], 2));
    }

    /// **A padded read** ([`Source::padded_message`], `docs/zk-pads.md`
    /// §7.2): the absorb and the slots are `message`'s; the clear value is
    /// the element sent in every domain, the truth `x + m_t` at unit scale,
    /// `x` at `Native` and at scale zero, `Truth(t)` (secret) on a
    /// tape, recorded as a kind-0 read.
    #[test]
    fn a_padded_read_reads_clear_and_true_in_every_domain() {
        use crate::channel::RoundPair;
        use crate::trace::{Event, Node, Trace};
        let mut bytes = vec![0u8; 2 * morps_field::ELEM_BYTES];
        crate::wire::add(&mut bytes, 0, 0, f(9));
        crate::wire::add(&mut bytes, 0, 1, f(11));
        type Read<D> = (F128, PaddedMessage<<<D as Domain>::Val as seal::Wrap>::Raw>, D);
        fn read<D: Domain>(mut dom: D, bytes: &[u8]) -> Read<D> {
            let mut sponge = Transcript::new(b"sym-padded");
            let mut reader = ProofReader::new(bytes);
            let mut src = dom.open(&mut sponge, &mut reader, crate::channel::SUM_SHAPE, 1);
            let got = src.padded_message::<RoundPair>().expect("reads");
            dom.close(src).expect("closes");
            (sponge.challenge(), got, dom)
        }
        let plain_sponge = {
            let mut sponge = Transcript::new(b"sym-padded");
            let mut reader = ProofReader::new(&bytes);
            let mut src = Native.open(&mut sponge, &mut reader, crate::channel::SUM_SHAPE, 1);
            src.message::<RoundPair>().expect("reads");
            Native.close(src).expect("closes");
            sponge.challenge()
        };

        let (after, got, _) = read(Native, &bytes);
        assert_eq!(after, plain_sponge, "the absorb is `message`'s");
        assert_eq!((got.clear[..2].to_vec(), got.truth[..2].to_vec()), (vec![f(9), f(11)], vec![f(9), f(11)]));

        let (after, got, dom) = read(Padded::<F128, Unit>::at_scale(), &bytes);
        assert_eq!(after, plain_sponge);
        assert_eq!(dom.slots(), 2, "the slots are claimed");
        assert_eq!(got.clear[..2].to_vec(), vec![k(9), k(11)], "the clear value carries no slot");
        assert_eq!(got.truth[0], k(9).add(&Affine::slot(Slot::Msg(0), F128::ONE)), "the truth carries its pad at one");
        assert_eq!(got.truth[1], k(11).add(&Affine::slot(Slot::Msg(1), F128::ONE)));

        let (_, got, dom) = read(Padded::<F128, Zero>::at_scale(), &bytes);
        assert_eq!(dom.slots(), 2);
        assert_eq!(got.truth, got.clear, "no pad at scale zero");

        let (after, got, mut tr) = read(Trace::new(), &bytes);
        assert_eq!(after, plain_sponge);
        assert_eq!(got.clear[1].public(), Some(f(11)));
        assert_eq!(got.truth[1].public(), None, "the truth depends on a committed pad");
        tr.output(&got.clear[1]);
        tr.output(&got.truth[1]);
        let tape = tr.take_tape();
        assert_eq!(tape.reads().collect::<Vec<_>>(), vec![Event::ReadMsg { tag: 0x0C, arity: 2 }], "a kind-0 read");
        assert_eq!(tape.dag.node(tape.outputs[0]), Node::Msg(1));
        assert_eq!(tape.dag.node(tape.outputs[1]), Node::Truth(1), "the truth is its atom");
        assert_eq!(tape.dag.element(tape.outputs[1]), Some(1));
    }

    /// **The pure-pad prover** ([`Padding`]): `v + m_t` from one cursor in
    /// slot order, a clear message claiming its slots and drawing no pad.
    #[test]
    fn a_padding_sink_adds_each_element_s_own_pad() {
        let pads = vec![f(3), f(5), f(7), f(11), f(13)];
        let mut mask = PadCursor::new(pads.clone());
        let mut s = Padding::new(&mut mask);
        let mut v = [f(0x10), f(0x20)];
        s.outgoing(0x0C, &mut v);
        assert_eq!(v, [f(0x10) + f(3), f(0x20) + f(5)]);
        s.clear_outgoing(0x38, 1);
        let mut w = [f(0x40), f(0x50)];
        s.outgoing(0x0C, &mut w);
        assert_eq!(w, [f(0x40) + f(11), f(0x50) + f(13)]);
        assert_eq!(mask.next_slot(), 5);
    }
}
