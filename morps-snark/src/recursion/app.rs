//! **An application**: a proof's state transition as constraints
//! (`docs/business-logic.md`).
//!
//! An application is a set of transitions over one shape: `2^lg_rows` rows
//! each, one class of `hashes` hashes whose 128-byte payloads hold every
//! private bit. A [`Builder`] states the rows; a prover states a [`Step`]: the
//! proof's public state and the payloads, the chosen transition's selector
//! bits among them. A transition is written once over [`cs::Cs`], which
//! states its rows and fills its steps, from the gadgets of [`gadget`].

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::wiring::padded::{AppEntry, AppRead, AppRows, AppTerm, Atom, View};
use morps_artifact::artifact::Application;
use morps_cart::builtin::packing_basis;
use morps_core::F128;
use morps_field::ZipEq;
use morps_iop::keccak::region::layout::APP_BIT_LG;
use morps_iop::keccak::sponge::Absorbed;

pub mod cs;
pub mod gadget;
#[cfg(any(test, feature = "testing"))]
pub mod synthetic;

/// Bytes of one application hash's payload.
pub const PAYLOAD_BYTES: usize = morps_iop::keccak::classes::APP_PAYLOAD;

/// An application hash's digest: `SHA3-256` of the payload framed under
/// [`morps_hash::domain::APPLICATION`] (`docs/business-logic.md` §5.1).
pub fn digest(payload: &[u8; PAYLOAD_BYTES]) -> [u8; 32] {
    Absorbed::payload(morps_hash::domain::APPLICATION, payload.to_vec()).digest()
}

/// One step's witness: the proof's public state and every hash's payload
/// (none with no application; `default()` is a first proof's, at
/// [`morps_core::channel::NULL_STATE`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Step {
    /// The proof's public state.
    pub state: [u8; 32],
    /// One payload a hash of the application.
    pub payloads: Vec<[u8; PAYLOAD_BYTES]>,
}

impl Step {
    /// Its bytes: the 32-byte state, then each payload in hash order.
    pub fn encode(&self) -> Vec<u8> {
        [&self.state[..], self.payloads.as_flattened()].concat()
    }

    /// The step of `bytes` as [`Self::encode`] writes it; `None` for a
    /// length no step has (under 32, or 32 and a part payload).
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let (state, rest) = bytes.split_first_chunk::<32>()?;
        let (payloads, tail) = rest.as_chunks::<PAYLOAD_BYTES>();
        tail.is_empty().then(|| Self { state: *state, payloads: payloads.to_vec() })
    }
}

/// An `F₂`-linear form over an application's atoms.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Lin {
    atoms: BTreeSet<Atom>,
}

impl Lin {
    /// The form `0`.
    pub fn zero() -> Self {
        Self::default()
    }

    /// The form `1`.
    pub fn one() -> Self {
        Self::atom(Atom::One)
    }

    /// One atom.
    pub fn atom(a: Atom) -> Self {
        Self { atoms: BTreeSet::from([a]) }
    }

    /// This form plus `other`.
    #[must_use]
    pub fn xor(&self, other: &Lin) -> Lin {
        Self { atoms: self.atoms.symmetric_difference(&other.atoms).copied().collect() }
    }

    /// This form plus one.
    #[must_use]
    pub fn not(&self) -> Lin {
        self.xor(&Self::one())
    }
}

/// Bit `z` of lane `lane` of hash `hash`'s payload.
pub fn preimage_bit(hash: u32, lane: usize, z: usize) -> Lin {
    Lin::atom(Atom::Preimage((64 * lane + z) as u32 + (hash << APP_BIT_LG)))
}

/// Bit `i < 256` of hash `hash`'s digest.
pub fn digest_bit(hash: u32, i: u32) -> Lin {
    Lin::atom(Atom::Digest(i + (hash << 8)))
}

/// Bit `i < 256` of child `child`'s public state.
pub fn child_bit(child: u32, i: u32) -> Lin {
    Lin::atom(Atom::ChildState(i + (child << 8)))
}

/// A row: `(A z)(B z) + C z = 0`, each form weighted.
#[derive(Clone, Debug, Default)]
struct Row {
    a: Vec<(Atom, F128)>,
    b: Vec<(Atom, F128)>,
    c: Vec<(Atom, F128)>,
}

fn unit(l: &Lin) -> Vec<(Atom, F128)> {
    l.atoms.iter().map(|&a| (a, F128::ONE)).collect()
}

/// One transition's rows, as a [`Builder`] collects them.
#[derive(Clone, Debug, Default)]
pub struct Transition {
    rows: Vec<Row>,
    /// Linear constraints waiting to be packed 128 to a row, each with the
    /// atom it is anchored on ([`Self::finish`]).
    pending: Vec<(Lin, Atom)>,
    /// The application's hashes, which [`Builder::transition`] sets.
    hashes: u32,
}

impl Transition {
    /// The hashes of the application this transition is a part of.
    pub fn hashes(&self) -> u32 {
        self.hashes
    }

    /// `a·b = c`, over bits.
    pub fn and(&mut self, a: &Lin, b: &Lin, c: &Lin) {
        self.rows.push(Row { a: unit(a), b: unit(b), c: unit(c) });
    }

    /// `l = 0`: 128 such constraints pack into one row
    /// (`docs/business-logic.md` §6.1), anchored on `l`'s first atom.
    pub fn zero(&mut self, l: Lin) {
        let anchor = anchor(&l);
        self.zero_at(l, anchor);
    }

    /// `l = 0`, anchored on `anchor`.
    fn zero_at(&mut self, l: Lin, anchor: Atom) {
        if !l.atoms.is_empty() {
            self.pending.push((l, anchor));
        }
    }

    /// `a = b`, bit by bit: each bit's constraint anchored on `a`'s, the
    /// bit written (a record's, a child's state).
    pub fn equal<'b>(&mut self, a: &[Lin], b: impl IntoIterator<Item = &'b Lin, IntoIter: ExactSizeIterator>) {
        let b = b.into_iter();
        assert_eq!(a.len(), b.len(), "an equality of unequal widths");
        for (x, y) in a.iter().zip_eq(b) {
            self.zero_at(x.xor(y), anchor(x));
        }
    }

    /// If `s` then `a = b`: one row per 128 bits (`docs/business-logic.md`
    /// §6.1). `s` must be a bit.
    pub fn when_equal<'a, 'b>(
        &mut self,
        s: &Lin,
        a: impl IntoIterator<Item = &'a Lin, IntoIter: ExactSizeIterator>,
        b: impl IntoIterator<Item = &'b Lin, IntoIter: ExactSizeIterator>,
    ) {
        let (a, b) = (a.into_iter(), b.into_iter());
        assert_eq!(a.len(), b.len(), "an equality of unequal widths");
        let rows = a.len().div_ceil(128);
        let mut pairs = a.zip_eq(b);
        for _ in 0..rows {
            let mut packed: Vec<(Atom, F128)> = Vec::new();
            for (u, (x, y)) in pairs.by_ref().take(128).enumerate() {
                packed.extend(x.xor(y).atoms.iter().map(|&at| (at, packing_basis(u))));
            }
            self.rows.push(Row { a: unit(s), b: packed, c: Vec::new() });
        }
    }

    /// The proof's public state is these 256 forms, little-endian as its
    /// bytes are: a state a transition opens as a hash output reads a digest
    /// here (`docs/business-logic.md` §5.2).
    pub fn own_state_is(&mut self, bits: &[Lin]) {
        assert_eq!(bits.len(), 256, "a state of {} bits", bits.len());
        for (e, half) in bits.chunks(128).enumerate() {
            self.element_is(Atom::Own(e as u8), half);
        }
    }

    /// Network parameter `i` is these `n ≤ 128` forms, its low bits, and
    /// zero above them: one row, so the read bounds it below `2^n`
    /// (`docs/network-parameters.md` §2.4).
    pub fn param_is(&mut self, i: u8, bits: &[Lin]) {
        assert!(bits.len() <= 128, "a parameter read of {} bits", bits.len());
        self.element_is(Atom::Param(i), bits);
    }

    /// The element `element` is `Σ_u β_u·bits_u`: one packed row.
    fn element_is(&mut self, element: Atom, bits: &[Lin]) {
        let mut packed: Vec<(Atom, F128)> = vec![(element, F128::ONE)];
        for (u, l) in bits.iter().enumerate() {
            packed.extend(l.atoms.iter().map(|&at| (at, packing_basis(u))));
        }
        self.rows.push(Row { a: packed, b: vec![(Atom::One, F128::ONE)], c: Vec::new() });
    }

    /// The rows, the linear constraints packed **aligned**
    /// (`docs/business-logic.md` §6.1): each at slot `u`, the bit of its
    /// anchor's 128-bit element. The constraints anchored on one element
    /// fill slots of one row, a second where a slot repeats; such a set of
    /// all 128 slots is a row of its own, and smaller ones share rows whose
    /// slots they leave free, largest first, each in the first that fits.
    /// So a whole-element equality lands as `v·β_u` on bit `u` of both its
    /// elements, which `R` holds as two field-form entries
    /// ([`Views::with_raw_folded`](crate::wiring::padded::Views::with_raw_folded)).
    /// Every constraint is in exactly one slot of one row.
    fn finish(mut self) -> Vec<Row> {
        type Slots = (u128, Vec<(usize, Lin)>);
        let mut by_element: BTreeMap<Atom, Vec<Slots>> = BTreeMap::new();
        for (l, at) in self.pending {
            let (element, u) = element_bit(at);
            let sets = by_element.entry(element).or_default();
            match sets.iter_mut().find(|(used, _)| (*used >> u) & 1 == 0) {
                Some((used, set)) => {
                    *used |= 1 << u;
                    set.push((u, l));
                }
                None => sets.push((1 << u, vec![(u, l)])),
            }
        }
        let mut sets: Vec<Slots> = by_element.into_values().flatten().collect();
        sets.sort_by_key(|(used, _)| std::cmp::Reverse(used.count_ones()));
        let mut packed: Vec<Slots> = Vec::new();
        for (used, set) in sets {
            match packed.iter_mut().find(|(taken, _)| taken & used == 0) {
                Some((taken, row)) => {
                    *taken |= used;
                    row.extend(set);
                }
                None => packed.push((used, set)),
            }
        }
        for (_, row) in packed {
            let a = row.iter().flat_map(|(u, l)| l.atoms.iter().map(|&at| (at, packing_basis(*u)))).collect();
            self.rows.push(Row { a, b: vec![(Atom::One, F128::ONE)], c: Vec::new() });
        }
        self.rows
    }
}

/// The atom a linear constraint is anchored on by default: its first other
/// than the constant.
fn anchor(l: &Lin) -> Atom {
    l.atoms.iter().copied().find(|&a| a != Atom::One).unwrap_or(Atom::One)
}

/// An atom's 128-bit element of `R`'s columns, named by its bit zero, and
/// its bit there; the one and the own state's elements are bit zero of
/// their own, as are the parameters'.
fn element_bit(a: Atom) -> (Atom, usize) {
    match a {
        Atom::One | Atom::Own(_) | Atom::Param(_) => (a, 0),
        Atom::Preimage(i) => (Atom::Preimage(i & !127), (i & 127) as usize),
        Atom::Digest(i) => (Atom::Digest(i & !127), (i & 127) as usize),
        Atom::ChildState(i) => (Atom::ChildState(i & !127), (i & 127) as usize),
    }
}

/// The one-hot selector's lanes of the last hash's payload.
const SEL_LANE: usize = 0;
const IDX_LANE: usize = 1;
const NODE_LANE: usize = 2;

/// **An application under construction** (`docs/business-logic.md` §4).
#[derive(Clone, Debug)]
pub struct Builder {
    hashes: u32,
    transitions: Vec<Transition>,
}

impl Builder {
    /// An application of `hashes` hashes, a power of two.
    pub fn new(hashes: u32) -> Self {
        assert!(hashes.is_power_of_two() && hashes >= 4, "an application class of {hashes} hashes");
        Self { hashes, transitions: Vec::new() }
    }

    /// The hash whose payload holds the transition selector.
    pub fn selector_hash(&self) -> u32 {
        self.hashes - 1
    }

    /// Add a transition; returns its index.
    pub fn transition(&mut self, build: impl FnOnce(&mut Transition)) -> usize {
        let mut t = Transition { hashes: self.hashes, ..Transition::default() };
        build(&mut t);
        self.transitions.push(t);
        self.transitions.len() - 1
    }

    /// The rows (`docs/business-logic.md` §3.1, §4.3): `2^lg_t` slots of
    /// `2^lg_rows` rows. With more than one transition the last slot is the
    /// header's, binding the selector's bits to one index below it, and its
    /// rows are the slot's first; a transition's rows start past them, so no
    /// row index holds a header row and another slot's, and the slots between
    /// the transitions and the header hold one unsatisfiable row. One row
    /// index is left with no row in any slot.
    ///
    /// # Panics
    ///
    /// With no transition, or more than 63.
    pub fn build(self) -> Arc<AppRows> {
        assert!(!self.transitions.is_empty(), "an application with no transition");
        let n = self.transitions.len();
        assert!(n <= 63, "{n} transitions: the selector and the header's slot are one lane");
        let lg_t = if n == 1 { 0 } else { (n + 1).next_power_of_two().trailing_zeros() };
        let hash = self.hashes - 1;
        let mut blocks: Vec<Vec<Row>> = self.transitions.into_iter().map(Transition::finish).collect();
        // The selector can name every index below the header's: an empty
        // slot there would hold of any state, so a padding slot holds of
        // none.
        blocks.resize_with((1usize << lg_t).saturating_sub(1).max(1), || {
            let mut padding = Transition::default();
            padding.zero(Lin::one());
            padding.finish()
        });
        let head = if lg_t > 0 {
            let mut head = Transition::default();
            selector_rows(&mut head, hash, lg_t);
            head.finish()
        } else {
            Vec::new()
        };
        let longest = blocks.iter().map(Vec::len).max().expect("a block");
        let lg_rows = (head.len() + longest + 1).next_power_of_two().trailing_zeros();
        // Each slot's rows and the row index of its first.
        let slots = blocks.iter().map(|b| (head.len(), b)).chain((lg_t > 0).then_some((0, &head)));
        let mut merged: BTreeMap<(u8, u32, Atom), F128> = BTreeMap::new();
        for (t, (first, rows)) in slots.enumerate() {
            for (j, row) in rows.iter().enumerate() {
                let at = (first + j + (t << lg_rows)) as u32;
                for (v, form) in [&row.a, &row.b, &row.c].into_iter().enumerate() {
                    for &(atom, coef) in form {
                        *merged.entry((v as u8, at, atom)).or_insert(F128::ZERO) += coef;
                    }
                }
            }
        }
        let views = [View::A, View::B, View::C];
        let entries = merged
            .into_iter()
            .filter(|&(_, coef)| coef != F128::ZERO)
            .map(|((v, row, atom), coef)| AppEntry { view: views[v as usize], row, atom, coef })
            .collect();
        let app = AppRows { shape: Application { lg_rows, lg_t, hashes: self.hashes }, entries };
        debug_assert_eq!(app.weight_at(), (64 * SEL_LANE as u32) + (hash << APP_BIT_LG), "the selector lane is the weight's");
        Arc::new(app)
    }
}

/// The header's rows: the `2^lg_t` selector bits are the tensor of `lg_t`
/// index bits, through the tree's interior nodes, so exactly one is set;
/// and the last, the header's own slot's, is not.
fn selector_rows(t: &mut Transition, hash: u32, lg_t: u32) {
    t.zero(preimage_bit(hash, SEL_LANE, (1 << lg_t) - 1));
    let node = |depth: u32, i: u32| -> Lin {
        if depth == 0 {
            return Lin::one();
        }
        if depth == lg_t {
            return preimage_bit(hash, SEL_LANE, i as usize);
        }
        preimage_bit(hash, NODE_LANE + (depth as usize - 1), i as usize)
    };
    for depth in 0..lg_t {
        let b = preimage_bit(hash, IDX_LANE, depth as usize);
        for i in 0..1u32 << depth {
            let (hi, lo) = (node(depth + 1, i | (1 << depth)), node(depth + 1, i));
            t.and(&node(depth, i), &b, &hi);
            t.zero(node(depth, i).xor(&lo).xor(&hi));
        }
    }
}

/// Write transition `index`'s selector into the last hash's payload.
pub fn fill_selector(payload: &mut [u8; PAYLOAD_BYTES], index: usize, lg_t: u32) {
    let mut lane = |l: usize, v: u64| payload[8 * l..8 * l + 8].copy_from_slice(&v.to_le_bytes());
    lane(IDX_LANE, index as u64);
    lane(SEL_LANE, 1u64 << index);
    for depth in 1..lg_t {
        let low = index & ((1 << depth) - 1);
        lane(NODE_LANE + (depth as usize - 1), 1u64 << low);
    }
}

/// Whether transition `index`'s rows, and the selector header's, hold at
/// `step` over these children's states under the network parameters
/// `params`, one word an element ([`rows_at`] on `app`'s entries), the
/// reference the tests hold a [`cs::Fill`] against.
#[cfg(any(test, feature = "testing"))]
pub fn rows_hold(app: &AppRows, index: usize, step: &Step, children: &[[u8; 32]], params: &[u64]) -> bool {
    let header = (app.shape.lg_t > 0).then_some((1usize << app.shape.lg_t) - 1);
    let params: Vec<F128> = params.iter().map(|&w| F128::from_le_bytes(u128::from(w).to_le_bytes())).collect();
    let keep = |_: &dyn Fn(Atom) -> F128, block: usize| block == index || Some(block) == header;
    rows_at(app.shape.lg_rows, app.terms(), (step, children, &params), &keep) == Ok(None)
}

/// **The step's transition holds** (`docs/business-logic.md` §4.1, §4.3):
/// every row of the application of shape `app` its weight selects, its
/// entries `terms` ([`ScShape::app_terms`](crate::recursion::sc::ScShape::app_terms)
/// on `R`, or [`AppRows::terms`]), holds at `step` over the children's
/// states `children` under the network parameters' elements `params`
/// (`rows_at`) — the header's under a weight of one,
/// transition `t`'s under the selector's bit `t`, the one transition's
/// under one. The relation the level's zerocheck proves, so a prover checks
/// it before it proves.
///
/// # Errors
///
/// A step of another number of payloads than `app` has hashes, an entry
/// `terms` refuses, or a selected row that fails (a rejection at `"the
/// step's transition"`, by the row).
pub fn transition_holds(
    app: Application,
    terms: impl IntoIterator<Item = Result<AppTerm, String>>,
    step: &Step,
    children: &[[u8; 32]],
    params: &[F128],
) -> Result<(), morps_core::VerifyError> {
    let app = AppRows::of_shape(app);
    if step.payloads.len() != app.shape.hashes as usize {
        return Err(format!("{} application payloads, the key's application has {} hashes", step.payloads.len(), app.shape.hashes).into());
    }
    let header = (1usize << app.shape.lg_t) - 1;
    let selected = |value: &dyn Fn(Atom) -> F128, block: usize| match block.cmp(&header) {
        std::cmp::Ordering::Less => value(Atom::Preimage(app.weight_at() + block as u32)) == F128::ONE,
        std::cmp::Ordering::Equal => true,
        std::cmp::Ordering::Greater => false,
    };
    match rows_at(app.shape.lg_rows, terms, (step, children, params), &selected)? {
        None => Ok(()),
        Some(row) => Err(morps_core::VerifyError::reject(row as usize).at("the step's transition")),
    }
}

/// Which rows [`rows_at`] evaluates: by an atom's value and the row's block.
type Selects<'a> = dyn Fn(&dyn Fn(Atom) -> F128, usize) -> bool + 'a;

/// What [`rows_at`] evaluates at: the step, the children's states and the
/// network parameters' elements.
type At<'a> = (&'a Step, &'a [[u8; 32]], &'a [F128]);

/// **The first row of `terms` that `keep` selects and that fails** at
/// `step` over the children's states `children` under the parameters
/// `params`, the rows evaluated entry by entry, a whole element as its
/// value; `keep` reads an atom's value and the row's block, of `2^lg_rows`
/// rows. `None` when every selected row holds. The one evaluator of an
/// application's rows.
///
/// # Errors
///
/// An entry `terms` refuses, or one reading a parameter past `params`.
fn rows_at(
    lg_rows: u32,
    terms: impl IntoIterator<Item = Result<AppTerm, String>>,
    (step, children, params): At<'_>,
    keep: &Selects<'_>,
) -> Result<Option<u32>, String> {
    let bit = |bytes: &[u8], i: usize| if (bytes[i / 8] >> (i % 8)) & 1 == 1 { F128::ONE } else { F128::ZERO };
    let own = |e: usize| (0..128).fold(F128::ZERO, |a, u| a + bit(&step.state, 128 * e + u) * packing_basis(u));
    let digests: Vec<[u8; 32]> = step.payloads.iter().map(digest).collect();
    let value = |a: Atom| match a {
        Atom::One => F128::ONE,
        Atom::Own(e) => own(e as usize),
        Atom::Preimage(i) => bit(&step.payloads[(i >> APP_BIT_LG) as usize], (i & ((1 << APP_BIT_LG) - 1)) as usize),
        Atom::Digest(i) => bit(&digests[(i >> 8) as usize], (i & 255) as usize),
        Atom::ChildState(i) => bit(&children[(i >> 8) as usize], (i & 255) as usize),
        Atom::Param(i) => params.get(usize::from(i)).copied().unwrap_or(F128::ZERO),
    };
    // A tile element from its bit zero: `Σ_u β_u·bit_u`.
    let element = |a: Atom| {
        let at = |u: u32| match a {
            Atom::Preimage(i) => Atom::Preimage(i + u),
            Atom::Digest(i) => Atom::Digest(i + u),
            Atom::ChildState(i) => Atom::ChildState(i + u),
            other => other,
        };
        (0..128u32).filter(|&u| value(at(u)) == F128::ONE).fold(F128::ZERO, |acc, u| acc + packing_basis(u as usize))
    };
    let mut forms: BTreeMap<u32, [F128; 3]> = BTreeMap::new();
    for term in terms {
        let e = term?;
        if !keep(&value, (e.row >> lg_rows) as usize) {
            continue;
        }
        let at = match e.view {
            View::A => 0,
            View::B => 1,
            View::C => 2,
            other => return Err(format!("{other:?} is not an application's view")),
        };
        let v = match e.read {
            AppRead::Atom(Atom::Param(i)) if usize::from(i) >= params.len() => {
                return Err(format!("a row reads network parameter {i} of {}", params.len()));
            }
            AppRead::Atom(a) => value(a),
            AppRead::Element(a) => element(a),
        };
        forms.entry(e.row).or_insert([F128::ZERO; 3])[at] += e.coef * v;
    }
    Ok(forms.into_iter().find(|(_, [a, b, c])| *a * *b + *c != F128::ZERO).map(|(row, _)| row))
}

/// **A counter**, the worked application (`docs/business-logic.md` §6): the
/// state is the digest of the value's record, under `Genesis`, which sets it
/// to zero and reads no child, and `Increment`, which opens its child's state
/// as the record of the old value and adds one. The tests' and the decider
/// fixtures' application.
#[cfg(any(test, feature = "testing"))]
pub mod counter {
    use super::cs::{Class, Cs, Field, Fill, Preimage, Shape};
    use super::gadget::{add, word};
    use super::{Builder, PAYLOAD_BYTES, Step, digest};
    use crate::wiring::padded::AppRows;
    use std::sync::Arc;

    /// `h₀`: the value; `h₁`: the old value; `h₂`: the carries; `h₃`: the
    /// selector.
    pub const HASHES: u32 = 4;
    /// The transition reading no child.
    pub const GENESIS: usize = 0;
    /// The transition reading child 0.
    pub const INCREMENT: usize = 1;
    /// The class a step fills.
    pub const CLASS: Class = Class { hashes: HASHES, lg_t: 2 };
    /// The value, the record's first lane.
    const VALUE: Field = Field::new(0, 8);

    /// The value is zero.
    fn genesis<C: Cs<Witness = u64>>(mut cs: C) -> C::Done {
        let c = &mut cs;
        let mut value = Preimage::record(c, 0);
        let zero = word(c, 0);
        value.set(c, VALUE, &zero);
        let state = value.finish(c);
        cs.output(&state)
    }

    /// The value is one more than child 0's, the witness.
    fn increment<C: Cs<Witness = u64>>(mut cs: C) -> C::Done {
        let c = &mut cs;
        let mut value = Preimage::record(c, 0);
        let mut old = Preimage::record(c, 0);
        let v = old.input(c, VALUE, |w| w.to_le_bytes().to_vec());
        let opened = old.finish(c);
        c.child_is(0, &opened);
        let one = word(c, 1);
        let sum = add(c, &v, &one);
        value.set(c, VALUE, &sum);
        let state = value.finish(c);
        cs.output(&state)
    }

    /// The application's rows.
    pub fn rows() -> Arc<AppRows> {
        let mut b = Builder::new(HASHES);
        b.transition(|t| {
            genesis::<Shape<u64>>(Shape::new(t));
        });
        b.transition(|t| {
            increment::<Shape<u64>>(Shape::new(t));
        });
        b.build()
    }

    /// A payload holding `v` in its first lane.
    pub fn lane0(v: u64) -> [u8; PAYLOAD_BYTES] {
        let mut p = [0u8; PAYLOAD_BYTES];
        p[..8].copy_from_slice(&v.to_le_bytes());
        p
    }

    /// The state of the value `v`.
    pub fn state(v: u64) -> [u8; 32] {
        digest(&lane0(v))
    }

    /// The honest step of transition `index` from `old`, whose state is the
    /// child's.
    ///
    /// # Panics
    ///
    /// At an index past the transitions, or an increment that overflows.
    pub fn step(index: usize, old: u64) -> Step {
        let children = [state(old)];
        let fill = Fill::new(CLASS, &old, &children, &[], index);
        let filled = match index {
            GENESIS => genesis(fill),
            INCREMENT => increment(fill),
            _ => panic!("the counter has no transition {index}"),
        };
        filled.unwrap_or_else(|e| panic!("a counter step: {e}")).step
    }
}

/// **A merge of two children**: a leaf whose value is its witness, reading
/// no child, and the sum of child 0's and child 1's values, opening both
/// states as [`counter`] opens one. The tests' application at arity two.
#[cfg(any(test, feature = "testing"))]
pub mod merge {
    use super::cs::{Class, Cs, Field, Fill, Preimage, Shape};
    use super::gadget::add;
    use super::{Builder, Step};
    use crate::wiring::padded::AppRows;
    use std::sync::Arc;

    /// The transition reading no child.
    pub const LEAF: usize = 0;
    /// The transition reading both children.
    pub const MERGE: usize = 1;
    /// The class a step fills.
    pub const CLASS: Class = Class { hashes: 8, lg_t: 2 };
    /// The value, the record's first lane.
    const VALUE: Field = Field::new(0, 8);

    /// A leaf's value, unconstrained: the witness's first.
    fn leaf<C: Cs<Witness = (u64, u64)>>(mut cs: C) -> C::Done {
        let c = &mut cs;
        let mut value = Preimage::record(c, 0);
        value.input(c, VALUE, |w| w.0.to_le_bytes().to_vec());
        let state = value.finish(c);
        cs.output(&state)
    }

    /// The sum of the two children's values, the witness.
    fn merge<C: Cs<Witness = (u64, u64)>>(mut cs: C) -> C::Done {
        let c = &mut cs;
        let mut value = Preimage::record(c, 0);
        let open = |c: &mut C, child: u32, v: fn(&(u64, u64)) -> u64| {
            let mut p = Preimage::record(c, 0);
            let bits = p.input(c, VALUE, move |w| v(w).to_le_bytes().to_vec());
            let opened = p.finish(c);
            c.child_is(child, &opened);
            bits
        };
        let a = open(c, 0, |w| w.0);
        let b = open(c, 1, |w| w.1);
        let sum = add(c, &a, &b);
        value.set(c, VALUE, &sum);
        let state = value.finish(c);
        cs.output(&state)
    }

    /// The application's rows.
    pub fn rows() -> Arc<AppRows> {
        let mut b = Builder::new(CLASS.hashes);
        b.transition(|t| {
            leaf::<Shape<(u64, u64)>>(Shape::new(t));
        });
        b.transition(|t| {
            merge::<Shape<(u64, u64)>>(Shape::new(t));
        });
        b.build()
    }

    /// The honest leaf of value `v`.
    ///
    /// # Panics
    ///
    /// If the leaf does not fill.
    pub fn leaf_step(v: u64) -> Step {
        leaf(Fill::new(CLASS, &(v, 0), &[], &[], LEAF)).expect("a leaf").step
    }

    /// The honest merge of children whose values are `a` and `b`
    /// ([`super::counter::state`] their states).
    ///
    /// # Panics
    ///
    /// If the sum overflows.
    pub fn merge_step(a: u64, b: u64) -> Step {
        let children = [super::counter::state(a), super::counter::state(b)];
        merge(Fill::new(CLASS, &(a, b), &children, &[], MERGE)).expect("a merge").step
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether `t`'s rows hold at the bits `z`.
    fn holds(t: Transition, z: &dyn Fn(Atom) -> bool) -> bool {
        let form = |f: &[(Atom, F128)]| f.iter().fold(F128::ZERO, |a, &(at, c)| if z(at) { a + c } else { a });
        t.finish().iter().all(|r| form(&r.a) * form(&r.b) + form(&r.c) == F128::ZERO)
    }

    /// `lanes[l]`'s bits, lane `l` of hash zero's payload.
    fn bits(lanes: [u64; 3]) -> impl Fn(Atom) -> bool {
        move |at| match at {
            Atom::One => true,
            Atom::Preimage(i) => (lanes[i as usize >> 6] >> (i & 63)) & 1 == 1,
            other => panic!("{other:?} is not of this test"),
        }
    }

    /// Lane `lane` of hash 0's payload.
    fn lane(lane: usize) -> Vec<Lin> {
        (0..64).map(|z| preimage_bit(0, lane, z)).collect()
    }

    #[test]
    fn an_equality_binds_only_when_selected() {
        let (x, y) = (lane(0), lane(1));
        let s = preimage_bit(0, 2, 0);
        let mut t = Transition::default();
        t.when_equal(&s, &x, &y);
        assert!(holds(t.clone(), &bits([5, 5, 1])));
        assert!(holds(t.clone(), &bits([5, 6, 0])), "not selected: no constraint");
        assert!(!holds(t, &bits([5, 6, 1])));
    }

    /// **The packing is aligned**: after a constraint that took slot 0, a
    /// 128-bit equality of a payload element and a digest element lands bit
    /// `u` of both at slot `u`, one row, every constraint in one slot.
    #[test]
    fn a_whole_element_equality_is_packed_aligned() {
        let mut t = Transition::default();
        t.zero(preimage_bit(0, 0, 0));
        let record: Vec<Lin> = (0..128).map(|u| preimage_bit(1, 2 + u / 64, u % 64)).collect();
        let digest: Vec<Lin> = (0..128).map(|u| digest_bit(0, u as u32)).collect();
        t.equal(&record, &digest);
        let rows = t.finish();
        assert_eq!(rows.len(), 2, "the element's row and the lone constraint's");
        let whole = rows.iter().find(|r| r.a.len() == 256).expect("the element's row");
        for (u, (r, d)) in record.iter().zip_eq(&digest).enumerate() {
            let at = |l: &Lin| *l.atoms.first().expect("an atom");
            assert!(whole.a.contains(&(at(r), packing_basis(u))) && whole.a.contains(&(at(d), packing_basis(u))), "bit {u} at slot {u}");
        }
        let entries: usize = rows.iter().map(|r| r.a.len()).sum();
        assert_eq!(entries, 257, "each constraint's atoms once");
    }

    #[test]
    fn a_padding_transition_is_unsatisfiable() {
        // Two transitions of four slots: the third is padding, the last the
        // header's.
        let mut b = Builder::new(4);
        for _ in 0..2 {
            b.transition(|t| t.zero(preimage_bit(0, 0, 0)));
        }
        let app = b.build();
        assert_eq!(app.shape.lg_t, 2);
        assert!(app.header_alone(), "the header's rows share no index");
        let slot: Vec<_> = app.entries.iter().filter(|e| e.row >> app.shape.lg_rows == 2).collect();
        let at = slot[0].row;
        let view = |v: View| slot.iter().filter(|e| e.view == v).fold(F128::ZERO, |a, e| a + e.coef);
        assert!(slot.iter().all(|e| e.row == at && e.atom == Atom::One), "a padding slot is one row, which reads only the constant");
        assert_ne!(view(View::A) * view(View::B) + view(View::C), F128::ZERO, "the padding row holds");
    }

    #[test]
    fn the_selector_rows_force_one_hot() {
        for lg_t in 1..=3u32 {
            let hash_bits = |index: usize, edit: u64| {
                let mut p = [0u8; PAYLOAD_BYTES];
                fill_selector(&mut p, index, lg_t);
                let lane = |l: usize| u64::from_le_bytes(p[8 * l..8 * l + 8].try_into().expect("a lane"));
                let (sel, idx, n0, n1) = (lane(SEL_LANE) ^ edit, lane(IDX_LANE), lane(NODE_LANE), lane(NODE_LANE + 1));
                move |at| match at {
                    Atom::One => true,
                    Atom::Preimage(i) => [sel, idx, n0, n1][i as usize >> 6] >> (i & 63) & 1 == 1,
                    other => panic!("{other:?} is not of this test"),
                }
            };
            let rows = || {
                let mut t = Transition::default();
                selector_rows(&mut t, 0, lg_t);
                t
            };
            for index in 0..1usize << lg_t {
                assert_eq!(holds(rows(), &hash_bits(index, 0)), index + 1 < 1 << lg_t, "index {index} at {lg_t}: every index but the header's slot's");
                assert!(!holds(rows(), &hash_bits(index, 1 << ((index + 1) % (1 << lg_t)))), "two set");
                assert!(!holds(rows(), &hash_bits(index, 1 << index)), "none set");
            }
        }
    }
}
