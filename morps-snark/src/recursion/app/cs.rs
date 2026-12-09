//! **One definition of a transition** (`docs/business-logic.md` §6.3): a
//! transition is one function generic over [`Cs`]. Run under [`Shape`] it
//! states rows; run under [`Fill`] it computes a step's payloads. They
//! allocate hash slots and pool bits identically because they run the same
//! code, and neither exposes a way to hash other than [`Preimage`].

use std::collections::BTreeMap;
use std::marker::PhantomData;

use morps_field::ZipEq;

use super::{Lin, PAYLOAD_BYTES, Step, Transition, child_bit, digest, digest_bit, fill_selector, preimage_bit};

const PAYLOAD_BITS: usize = PAYLOAD_BYTES * 8;

/// A system's bit.
pub type B<C> = <C as Cs>::Bit;

/// A constraint system: a transition is a function generic over this.
pub trait Cs: Sized {
    /// A linear form under [`Shape`], a value under [`Fill`].
    type Bit: Clone;
    /// The transition's witness; only [`Fill`] reads it.
    type Witness;
    /// What a finished transition returns.
    type Done;

    /// A constant.
    fn lit(&self, v: bool) -> Self::Bit;
    /// `a + b` over `F₂`.
    fn xor(&self, a: &Self::Bit, b: &Self::Bit) -> Self::Bit;
    /// Names the rule the following constraints enforce.
    fn rule(&mut self, name: &'static str);
    /// A new bit `c` with `a·b = c + x`.
    fn mul(&mut self, a: &Self::Bit, b: &Self::Bit, x: &Self::Bit) -> Self::Bit;
    /// A new bit equal to `a`: stops a linear form's growth.
    fn commit(&mut self, a: &Self::Bit) -> Self::Bit;
    /// `n` new unconstrained bits.
    fn free(&mut self, n: usize, f: impl FnOnce(&Self::Witness) -> Vec<bool>) -> Vec<Self::Bit>;
    /// `n ≤ 128` new bits, network parameter `i`'s low bits, tied to it by a
    /// row that also bounds it below `2^n` (`docs/network-parameters.md`
    /// §2.4). Rows state the tie and see no value; a step whose parameter
    /// is wider than the read is refused.
    fn param(&mut self, i: usize, n: usize) -> Vec<Self::Bit>;
    /// `a = 0`.
    fn zero(&mut self, a: &Self::Bit);
    /// If `s` then `a = b`; `s` must be a bit.
    fn when_equal(&mut self, s: &Self::Bit, a: &[Self::Bit], b: &[Self::Bit]);
    /// New bits equal to `a` if `s`, else `b`.
    fn mux(&mut self, s: &Self::Bit, a: &[Self::Bit], b: &[Self::Bit]) -> Vec<Self::Bit>;

    /// The next hash slot.
    fn new_hash(&mut self) -> u32;
    /// `n` bits of slot `hash`'s payload from bit `start`.
    fn read(&self, hash: u32, start: usize, n: usize) -> Vec<Self::Bit>;
    /// Assign and constrain payload bits to `v`.
    fn bind(&mut self, hash: u32, start: usize, v: &[Self::Bit]);
    /// If `s`, assign and constrain payload bits to `v`.
    fn bind_when(&mut self, s: &Self::Bit, hash: u32, start: usize, v: &[Self::Bit]);
    /// Payload bytes taken from the witness, unconstrained.
    fn provide(&mut self, hash: u32, start: usize, f: impl FnOnce(&Self::Witness) -> Vec<u8>);
    /// The digest of slot `hash`, whose payload is complete.
    fn finish_hash(&mut self, hash: u32, kind: Kind) -> Vec<Self::Bit>;
    /// Child `child`'s state is this digest. Only a digest can be named, so a
    /// dummy child, whose state is zero, cannot be opened.
    fn child_is(&mut self, child: u32, opened: &Out<Self::Bit>);
    /// The proof's state is this digest; every transition ends here.
    fn output(self, state: &Out<Self::Bit>) -> Self::Done;
}

/// The digest of a hash: only [`Preimage::finish`] makes one.
#[derive(Clone, Debug)]
pub struct Out<B> {
    bits: Vec<B>,
}

impl<B> Out<B> {
    /// The 256 bits.
    pub fn bits(&self) -> &[B] {
        &self.bits
    }
}

/// A named byte range of a payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Field {
    /// First byte.
    pub byte: usize,
    /// Bytes.
    pub len: usize,
}

impl Field {
    /// The range of `len` bytes from `byte`.
    pub const fn new(byte: usize, len: usize) -> Self {
        Self { byte, len }
    }

    /// Its first bit: a payload's bits are little-endian, byte by byte.
    pub const fn start(self) -> usize {
        self.byte * 8
    }

    /// Its bits.
    pub const fn bits(self) -> usize {
        self.len * 8
    }
}

/// What a hash's payload is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Every byte is named by the transition, such as a tree node's children:
    /// nothing is pinned.
    Node,
    /// A record: every byte no field names is pinned to zero, and [`Fill`]
    /// keeps the payload under this label ([`Filled::of`]).
    Record(u8),
}

/// A hash slot being filled.
#[derive(Clone, Debug)]
pub struct Preimage {
    hash: u32,
    kind: Kind,
    assigned: Vec<bool>,
}

impl Preimage {
    /// A tree node, or any payload whose every byte the transition names.
    pub fn node<C: Cs>(cs: &mut C) -> Self {
        Self { hash: cs.new_hash(), kind: Kind::Node, assigned: vec![false; PAYLOAD_BITS] }
    }

    /// A record under `label`: [`Self::finish`] pins every byte no field
    /// names to zero.
    pub fn record<C: Cs>(cs: &mut C, label: u8) -> Self {
        Self { hash: cs.new_hash(), kind: Kind::Record(label), assigned: vec![false; PAYLOAD_BITS] }
    }

    fn mark(&mut self, f: Field) {
        self.assigned[f.start()..f.start() + f.bits()].fill(true);
    }

    /// Field `f`'s bits.
    pub fn read<C: Cs>(&self, cs: &C, f: Field) -> Vec<C::Bit> {
        cs.read(self.hash, f.start(), f.bits())
    }

    /// Field `f` is `v`.
    pub fn set<C: Cs>(&mut self, cs: &mut C, f: Field, v: &[C::Bit]) {
        assert_eq!(v.len(), f.bits(), "a field of {} bits set to {}", f.bits(), v.len());
        self.mark(f);
        cs.bind(self.hash, f.start(), v);
    }

    /// If `s`, field `f` is `v`.
    pub fn set_when<C: Cs>(&mut self, cs: &mut C, s: &C::Bit, f: Field, v: &[C::Bit]) {
        assert_eq!(v.len(), f.bits(), "a field of {} bits set to {}", f.bits(), v.len());
        self.mark(f);
        cs.bind_when(s, self.hash, f.start(), v);
    }

    /// Field `f` from the witness, unconstrained.
    pub fn input<C: Cs>(&mut self, cs: &mut C, f: Field, v: impl FnOnce(&C::Witness) -> Vec<u8>) -> Vec<C::Bit> {
        self.mark(f);
        cs.provide(self.hash, f.start(), move |w| {
            let bytes = v(w);
            assert_eq!(bytes.len(), f.len, "a witness of the wrong length");
            bytes
        });
        self.read(cs, f)
    }

    /// The digest. A record's unnamed bytes are pinned to zero first.
    pub fn finish<C: Cs>(&mut self, cs: &mut C) -> Out<C::Bit> {
        if let Kind::Record(_) = self.kind {
            for bit in (0..PAYLOAD_BITS).filter(|&b| !self.assigned[b]) {
                let v = cs.read(self.hash, bit, 1).remove(0);
                cs.zero(&v);
            }
        }
        Out { bits: cs.finish_hash(self.hash, self.kind) }
    }
}

/// An application's class as a step fills it: its hashes and the selector's
/// bits (`AppRows::hashes`, `AppRows::lg_t`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Class {
    /// The application's hashes.
    pub hashes: u32,
    /// `log₂` of its stacked transitions.
    pub lg_t: u32,
}

/// Slots from zero upward, pool bits from the top down; the last slot holds
/// the selector.
#[derive(Clone, Copy, Debug)]
struct Alloc {
    hashes: u32,
    next_hash: u32,
    pool_hash: u32,
    pool_bit: usize,
}

impl Alloc {
    fn new(hashes: u32) -> Self {
        assert!(hashes >= 4, "an application class of {hashes} hashes");
        Self { hashes, next_hash: 0, pool_hash: hashes - 2, pool_bit: 0 }
    }

    fn check(&self) {
        assert!(self.next_hash <= self.pool_hash, "a transition's hashes and pool bits meet at slot {}", self.next_hash);
    }

    fn hash(&mut self) -> u32 {
        let h = self.next_hash;
        self.next_hash += 1;
        self.check();
        h
    }

    fn bit(&mut self) -> (u32, usize) {
        if self.pool_bit == PAYLOAD_BITS {
            self.pool_hash -= 1;
            self.pool_bit = 0;
            self.check();
        }
        self.pool_bit += 1;
        (self.pool_hash, self.pool_bit - 1)
    }

    fn usage(&self) -> Usage {
        let pool_slots = (self.hashes - 2 - self.pool_hash) + u32::from(self.pool_bit > 0);
        Usage { hashes: self.next_hash, pool_slots }
    }
}

/// What a transition took of the class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Usage {
    /// Hashes it computes.
    pub hashes: u32,
    /// Slots of pool bits.
    pub pool_slots: u32,
}

fn atom(hash: u32, bit: usize) -> Lin {
    preimage_bit(hash, bit / 64, bit % 64)
}

/// A bit of [`Shape`]: a linear form over the transition's atoms. Opaque,
/// so rows are stated only through [`Cs`] (`docs/public-api.md` §4.6).
#[derive(Clone, Debug)]
pub struct Bit(Lin);

/// The forms of `v`.
fn lins(v: &[Bit]) -> impl ExactSizeIterator<Item = &Lin> {
    v.iter().map(|b| &b.0)
}

/// `n` bits of slot `hash`'s payload from bit `start`.
fn payload(hash: u32, start: usize, n: usize) -> Vec<Lin> {
    (start..start + n).map(|b| atom(hash, b)).collect()
}

/// The backend that states rows.
pub struct Shape<'t, W> {
    t: &'t mut Transition,
    alloc: Alloc,
    _witness: PhantomData<W>,
}

impl<'t, W> Shape<'t, W> {
    /// Rows into `t`, a transition of a [`super::Builder`].
    pub fn new(t: &'t mut Transition) -> Self {
        let alloc = Alloc::new(t.hashes());
        Self { t, alloc, _witness: PhantomData }
    }

    fn fresh(&mut self) -> Lin {
        let (h, b) = self.alloc.bit();
        atom(h, b)
    }
}

impl<W> Cs for Shape<'_, W> {
    type Bit = Bit;
    type Witness = W;
    type Done = Usage;

    fn lit(&self, v: bool) -> Bit {
        Bit(if v { Lin::one() } else { Lin::zero() })
    }

    fn xor(&self, a: &Bit, b: &Bit) -> Bit {
        Bit(a.0.xor(&b.0))
    }

    fn rule(&mut self, _name: &'static str) {}

    fn mul(&mut self, a: &Bit, b: &Bit, x: &Bit) -> Bit {
        let c = self.fresh();
        self.t.and(&a.0, &b.0, &c.xor(&x.0));
        Bit(c)
    }

    fn commit(&mut self, a: &Bit) -> Bit {
        let c = self.fresh();
        self.t.zero(c.xor(&a.0));
        Bit(c)
    }

    fn free(&mut self, n: usize, _f: impl FnOnce(&W) -> Vec<bool>) -> Vec<Bit> {
        (0..n).map(|_| Bit(self.fresh())).collect()
    }

    fn param(&mut self, i: usize, n: usize) -> Vec<Bit> {
        let bits: Vec<Lin> = (0..n).map(|_| self.fresh()).collect();
        self.t.param_is(u8::try_from(i).expect("a parameter's index is below 256"), &bits);
        bits.into_iter().map(Bit).collect()
    }

    fn zero(&mut self, a: &Bit) {
        self.t.zero(a.0.clone());
    }

    fn when_equal(&mut self, s: &Bit, a: &[Bit], b: &[Bit]) {
        self.t.when_equal(&s.0, lins(a), lins(b));
    }

    fn mux(&mut self, s: &Bit, a: &[Bit], b: &[Bit]) -> Vec<Bit> {
        let out: Vec<Lin> = (0..a.len()).map(|_| self.fresh()).collect();
        self.t.when_equal(&s.0, &out, lins(a));
        self.t.when_equal(&s.0.not(), &out, lins(b));
        out.into_iter().map(Bit).collect()
    }

    fn new_hash(&mut self) -> u32 {
        self.alloc.hash()
    }

    fn read(&self, hash: u32, start: usize, n: usize) -> Vec<Bit> {
        payload(hash, start, n).into_iter().map(Bit).collect()
    }

    fn bind(&mut self, hash: u32, start: usize, v: &[Bit]) {
        self.t.equal(&payload(hash, start, v.len()), lins(v));
    }

    fn bind_when(&mut self, s: &Bit, hash: u32, start: usize, v: &[Bit]) {
        self.t.when_equal(&s.0, &payload(hash, start, v.len()), lins(v));
    }

    fn provide(&mut self, _hash: u32, _start: usize, _f: impl FnOnce(&W) -> Vec<u8>) {}

    fn finish_hash(&mut self, hash: u32, _kind: Kind) -> Vec<Bit> {
        (0..256).map(|i| Bit(digest_bit(hash, i))).collect()
    }

    fn child_is(&mut self, child: u32, opened: &Out<Bit>) {
        let state: Vec<Lin> = (0..256).map(|i| child_bit(child, i)).collect();
        self.t.equal(&state, lins(opened.bits()));
    }

    fn output(self, state: &Out<Bit>) -> Usage {
        self.t.own_state_is(&lins(state.bits()).cloned().collect::<Vec<_>>());
        self.alloc.usage()
    }
}

/// A witness that breaks a rule of its transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refused {
    /// The rule.
    pub rule: &'static str,
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the witness breaks {}", self.rule)
    }
}

impl std::error::Error for Refused {}

/// A filled step.
#[derive(Clone, Debug)]
pub struct Filled {
    /// The step to prove.
    pub step: Step,
    /// The last payload hashed of each record label: a transition's new
    /// records.
    pub last: BTreeMap<u8, [u8; PAYLOAD_BYTES]>,
    /// What the transition took of the class.
    pub usage: Usage,
}

impl Filled {
    /// The last payload hashed under `label`.
    ///
    /// # Panics
    ///
    /// If the transition hashed none.
    pub fn of(&self, label: u8) -> [u8; PAYLOAD_BYTES] {
        self.last[&label]
    }
}

/// The backend that computes payloads.
pub struct Fill<'w, W> {
    class: Class,
    witness: &'w W,
    payloads: Vec<[u8; PAYLOAD_BYTES]>,
    alloc: Alloc,
    children: &'w [[u8; 32]],
    params: &'w [u64],
    index: usize,
    rule: &'static str,
    refused: Option<&'static str>,
    last: BTreeMap<u8, [u8; PAYLOAD_BYTES]>,
}

impl<'w, W> Fill<'w, W> {
    /// A step of transition `index` of `class` over `witness`, these
    /// children's states and the network parameters `params`, one word an
    /// element (`docs/network-parameters.md` §2.4).
    pub fn new(class: Class, witness: &'w W, children: &'w [[u8; 32]], params: &'w [u64], index: usize) -> Self {
        Self {
            class,
            witness,
            payloads: vec![[0; PAYLOAD_BYTES]; class.hashes as usize],
            alloc: Alloc::new(class.hashes),
            children,
            params,
            index,
            rule: "the transition's first rule",
            refused: None,
            last: BTreeMap::new(),
        }
    }

    fn refuse(&mut self) {
        self.refused.get_or_insert(self.rule);
    }

    fn write(&mut self, hash: u32, bit: usize, v: bool) {
        let byte = &mut self.payloads[hash as usize][bit / 8];
        *byte = (*byte & !(1 << (bit % 8))) | (u8::from(v) << (bit % 8));
    }

    fn fresh(&mut self, v: bool) -> bool {
        let (h, b) = self.alloc.bit();
        self.write(h, b, v);
        v
    }
}

fn digest_bits(d: &[u8; 32]) -> Vec<bool> {
    d.iter().flat_map(|b| (0..8).map(move |i| (b >> i) & 1 == 1)).collect()
}

impl<W> Cs for Fill<'_, W> {
    type Bit = bool;
    type Witness = W;
    type Done = Result<Filled, Refused>;

    fn lit(&self, v: bool) -> bool {
        v
    }

    fn xor(&self, a: &bool, b: &bool) -> bool {
        a ^ b
    }

    fn rule(&mut self, name: &'static str) {
        self.rule = name;
    }

    fn mul(&mut self, a: &bool, b: &bool, x: &bool) -> bool {
        self.fresh((a & b) ^ x)
    }

    fn commit(&mut self, a: &bool) -> bool {
        self.fresh(*a)
    }

    fn free(&mut self, n: usize, f: impl FnOnce(&W) -> Vec<bool>) -> Vec<bool> {
        let v = f(self.witness);
        assert_eq!(v.len(), n, "a free witness of the wrong length");
        v.into_iter().map(|b| self.fresh(b)).collect()
    }

    fn param(&mut self, i: usize, n: usize) -> Vec<bool> {
        let word = self.params.get(i).copied();
        if word.is_none_or(|w| n < 64 && w >> n != 0) {
            self.refused.get_or_insert(if word.is_none() { "a parameter the step does not hold" } else { "a parameter wider than its read" });
        }
        let w = word.unwrap_or(0);
        (0..n).map(|u| self.fresh(u < 64 && (w >> u) & 1 == 1)).collect()
    }

    fn zero(&mut self, a: &bool) {
        if *a {
            self.refuse();
        }
    }

    fn when_equal(&mut self, s: &bool, a: &[bool], b: &[bool]) {
        assert_eq!(a.len(), b.len(), "an equality of unequal widths");
        if *s && a != b {
            self.refuse();
        }
    }

    fn mux(&mut self, s: &bool, a: &[bool], b: &[bool]) -> Vec<bool> {
        let chosen = if *s { a } else { b };
        chosen.iter().map(|&v| self.fresh(v)).collect()
    }

    fn new_hash(&mut self) -> u32 {
        self.alloc.hash()
    }

    fn read(&self, hash: u32, start: usize, n: usize) -> Vec<bool> {
        let p = &self.payloads[hash as usize];
        (start..start + n).map(|b| (p[b / 8] >> (b % 8)) & 1 == 1).collect()
    }

    fn bind(&mut self, hash: u32, start: usize, v: &[bool]) {
        for (i, &b) in v.iter().enumerate() {
            self.write(hash, start + i, b);
        }
    }

    fn bind_when(&mut self, s: &bool, hash: u32, start: usize, v: &[bool]) {
        if *s {
            self.bind(hash, start, v);
        }
    }

    fn provide(&mut self, hash: u32, start: usize, f: impl FnOnce(&W) -> Vec<u8>) {
        let bytes = f(self.witness);
        self.payloads[hash as usize][start / 8..start / 8 + bytes.len()].copy_from_slice(&bytes);
    }

    fn finish_hash(&mut self, hash: u32, kind: Kind) -> Vec<bool> {
        let p = self.payloads[hash as usize];
        if let Kind::Record(label) = kind {
            self.last.insert(label, p);
        }
        digest_bits(&digest(&p))
    }

    fn child_is(&mut self, child: u32, opened: &Out<bool>) {
        if digest_bits(&self.children[child as usize]).iter().zip_eq(opened.bits()).any(|(a, b)| a != b) {
            self.refuse();
        }
    }

    fn output(mut self, state: &Out<bool>) -> Result<Filled, Refused> {
        if let Some(rule) = self.refused {
            return Err(Refused { rule });
        }
        let mut bytes = [0u8; 32];
        for (i, &b) in state.bits().iter().enumerate() {
            bytes[i / 8] |= u8::from(b) << (i % 8);
        }
        let selector = &mut self.payloads[self.class.hashes as usize - 1];
        fill_selector(selector, self.index, self.class.lg_t);
        let usage = self.alloc.usage();
        Ok(Filled { step: Step { state: bytes, payloads: self.payloads }, last: self.last, usage })
    }
}
