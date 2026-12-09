//! **Linear forms and their products, normalised once**
//! (`docs/verifier-artifact-format.md` §4.1, `docs/recursion.md` §2.4 rule
//! 6): a form is sorted `(key, coefficient)` terms, a key an atom and its
//! Frobenius power (the low 8 bits), key 0 the constant one. [`Prods`] makes
//! every product of two forms one normalised gate: the constant split, the
//! common Frobenius shift, monic operands, the unordered pair interned.
//!
//! The one gate table of a tape's formula recording (`crate::trace`) and of
//! a parent's extraction (`morps_snark::wiring::padded`), whose atoms differ
//! (a tape's nodes, a parent's columns) and whose gates are named by the
//! caller ([`Prods::product`]).

use std::collections::HashMap;
use std::hash::BuildHasher;

use crate::F128;
use crate::fxhash::FxHashMap;

/// A packed term key: an atom above bit 8, its Frobenius power below.
pub type Key = u64;

/// A linear form: sorted keys, nonzero coefficients.
pub type Form = Vec<(Key, F128)>;

/// The constant one's key.
pub const ONE_KEY: Key = 0;

/// The constant `c`.
pub fn f_const(c: F128) -> Form {
    if c.is_zero() { Vec::new() } else { vec![(ONE_KEY, c)] }
}

/// The form's value when it names no atom.
pub fn f_constant(a: &[(Key, F128)]) -> Option<F128> {
    match a {
        [] => Some(F128::ZERO),
        [(ONE_KEY, c)] => Some(*c),
        _ => None,
    }
}

/// `a + b`.
pub fn f_add(a: &[(Key, F128)], b: &[(Key, F128)]) -> Form {
    let mut out = Vec::with_capacity(a.len() + b.len());
    f_add_into(&mut out, a, b);
    out
}

/// `out` set to `a + b`, its room reused.
pub fn f_add_into(out: &mut Form, a: &[(Key, F128)], b: &[(Key, F128)]) {
    out.clear();
    merge_into(out, a, |v| v, b, |v| v);
}

/// `out` extended by `fa(a) + fb(b)`, each map applied to the coefficients:
/// one merge by key, a sum of zero dropped. A map takes no nonzero
/// coefficient to zero.
pub fn merge_into<K: Ord + Copy>(out: &mut Vec<(K, F128)>, a: &[(K, F128)], fa: impl Fn(F128) -> F128, b: &[(K, F128)], fb: impl Fn(F128) -> F128) {
    let (mut i, mut j) = (0, 0);
    while i < a.len() || j < b.len() {
        if j == b.len() || (i < a.len() && a[i].0 < b[j].0) {
            out.push((a[i].0, fa(a[i].1)));
            i += 1;
        } else if i == a.len() || b[j].0 < a[i].0 {
            out.push((b[j].0, fb(b[j].1)));
            j += 1;
        } else {
            let c = fa(a[i].1) + fb(b[j].1);
            if !c.is_zero() {
                out.push((a[i].0, c));
            }
            i += 1;
            j += 1;
        }
    }
}

/// `c·a`.
pub fn f_scale(a: &[(Key, F128)], c: F128) -> Form {
    if c.is_zero() {
        return Vec::new();
    }
    a.iter().map(|&(k, v)| (k, v * c)).collect()
}

/// The form raised to the power `2^m`, term by term (additive): the
/// coefficient is raised and the atom's power moves by `m`; the constant
/// one stays one.
pub fn f_frob(a: &[(Key, F128)], m: u32) -> Form {
    let mut out = Vec::with_capacity(a.len());
    frob_into(&mut out, a, m);
    out
}

/// `out` set to [`f_frob`]`(a, m)`, its room reused.
pub fn frob_into(out: &mut Form, a: &[(Key, F128)], m: u32) {
    let m = m % 128;
    out.clear();
    out.extend(a.iter().map(|&(k, c)| if k == ONE_KEY { (k, c.frobenius(m)) } else { ((k & !0xFF) | (((k & 0xFF) + u64::from(m)) % 128), c.frobenius(m)) }));
    out.sort_unstable_by_key(|t| t.0);
}

/// The nonzero form divided by its leading coefficient in place, and that
/// coefficient.
pub fn make_monic(f: &mut Form) -> F128 {
    let c = f[0].1;
    if c != F128::ONE {
        let ci = c.inv();
        f.iter_mut().for_each(|t| t.1 *= ci);
    }
    c
}

/// `out` set to `frob^(−s)(p)` made monic (`s = 0`: `p` made monic), and
/// the coefficient it was divided by, its
/// room reused.
pub fn monic_into(out: &mut Form, p: &[(Key, F128)], s: u32) -> F128 {
    if s == 0 {
        out.clear();
        out.extend_from_slice(p);
    } else {
        frob_into(out, p, 128 - s);
    }
    make_monic(out)
}

/// `f_add(f, &[t])` in place: `t` added at its key, a sum of zero dropped.
pub fn add_term(f: &mut Form, t: (Key, F128)) {
    match f.binary_search_by_key(&t.0, |e| e.0) {
        Ok(i) => {
            let c = f[i].1 + t.1;
            if c.is_zero() {
                f.remove(i);
            } else {
                f[i].1 = c;
            }
        }
        Err(i) => f.insert(i, t),
    }
}

/// The affine part of `(a₀ + A)(b₀ + B)`, `a₀b₀ + a₀·B + b₀·A` (`A` and `B`
/// hold no constant term, so the constant leads), with room for `spare`
/// more terms.
pub fn affine(a0: F128, ap: &[(Key, F128)], b0: F128, bp: &[(Key, F128)], spare: usize) -> Form {
    // `f_scale` by zero is empty; by a nonzero scalar no term vanishes.
    let sb: &[(Key, F128)] = if a0.is_zero() { &[] } else { bp };
    let sa: &[(Key, F128)] = if b0.is_zero() { &[] } else { ap };
    let c = a0 * b0;
    let mut out: Form = Vec::with_capacity(usize::from(!c.is_zero()) + sa.len() + sb.len() + spare);
    if !c.is_zero() {
        out.push((ONE_KEY, c));
    }
    merge_into(&mut out, sb, |v| v * a0, sa, |v| v * b0);
    out
}

/// **Distinct pairs of forms, numbered as first pushed** (the gates; a
/// parent's virtual rows and sum cells), each held once, in [`Self::list`]:
/// the index maps a pair's hash to the first pair of that hash, and keys a
/// second pair of one hash by the pair. The hash is SipHash under a random
/// key: an artifact chooses these forms ([`crate::fxhash`]). Lookups only:
/// nothing is emitted in the index's order.
#[derive(Default)]
pub struct Pairs {
    /// The pairs, in first-pushed order.
    pub list: Vec<(Form, Form)>,
    state: std::hash::RandomState,
    at: FxHashMap<u64, u32>,
    clash: HashMap<(Form, Form), u32>,
}

impl Pairs {
    /// `(a, b)`'s number if it was pushed, else its hash.
    fn lookup(&self, a: &[(Key, F128)], b: &[(Key, F128)]) -> Result<u32, u64> {
        let h = self.state.hash_one((a, b));
        match self.at.get(&h) {
            Some(&i) if self.list[i as usize].0 == a && self.list[i as usize].1 == b => Ok(i),
            Some(_) => self.clash.get(&(a.to_vec(), b.to_vec())).copied().ok_or(h),
            None => Err(h),
        }
    }

    /// `(a, b)`'s number, pushed if it is new, and whether it was.
    pub fn of(&mut self, a: &[(Key, F128)], b: &[(Key, F128)]) -> (u32, bool) {
        let h = match self.lookup(a, b) {
            Ok(i) => return (i, false),
            Err(h) => h,
        };
        let (i, pair) = (self.list.len() as u32, (a.to_vec(), b.to_vec()));
        if let std::collections::hash_map::Entry::Vacant(e) = self.at.entry(h) {
            e.insert(i);
        } else {
            self.clash.insert(pair.clone(), i);
        }
        self.list.push(pair);
        (i, true)
    }
}

/// **The gates, each made once**: every product of two forms.
#[derive(Default)]
pub struct Prods {
    /// The gates' operand pairs, monic, constant-free and shifted down,
    /// the lower first.
    pub gates: Pairs,
    /// How many products split a constant term off an operand.
    pub split: usize,
    /// Two forms' worth of space, reused by [`Self::product`].
    scratch: (Form, Form),
}

impl Prods {
    /// **`a·b` as a form**: scaled when either is a constant, else one gate.
    ///
    /// The gate is normalised: each operand's constant term is split off,
    /// `(a₀+A)(b₀+B) = a₀b₀ + a₀B + b₀A + AB`, the gate being `A·B`'s; `A` and
    /// `B` are shifted down by their common least Frobenius power `s`, the
    /// product reading the gate as `frob^s(gate)`; and each operand is made
    /// monic and the unordered pair looked up. So `(1+a)·b`, `a·b` and
    /// `(1+a)(1+b)` share one gate, as do `x^(2^s)·y^(2^s)` and `x·y`. A
    /// square is linear over the bits, no gate. `gate(g, new, lo, hi)` names
    /// gate `g`, of operands `lo` and `hi`, by its key at power zero.
    pub fn product(&mut self, a: &[(Key, F128)], b: &[(Key, F128)], gate: impl FnOnce(u32, bool, &Form, &Form) -> Key) -> Form {
        if a.is_empty() || b.is_empty() {
            return Vec::new();
        }
        if let Some(c) = f_constant(a) {
            return f_scale(b, c);
        }
        if let Some(c) = f_constant(b) {
            return f_scale(a, c);
        }
        fn split(f: &[(Key, F128)]) -> (F128, &[(Key, F128)]) {
            match f.first() {
                Some(&(ONE_KEY, c)) => (c, &f[1..]),
                _ => (F128::ZERO, f),
            }
        }
        let ((a0, ap), (b0, bp)) = (split(a), split(b));
        let s = ap.iter().chain(bp).map(|(k, _)| (k & 0xFF) as u32).min().unwrap_or(0);
        let (mut ma, mut mb) = (std::mem::take(&mut self.scratch.0), std::mem::take(&mut self.scratch.1));
        let (ca, cb) = (monic_into(&mut ma, ap, s), monic_into(&mut mb, bp, s));
        let out = if ma == mb {
            let sq = f_scale(&f_frob(&ma, 1), ca * cb);
            let prod = if s == 0 { sq } else { f_frob(&sq, s) };
            f_add(&affine(a0, ap, b0, bp, 0), &prod)
        } else {
            let (lo, hi) = if ma > mb { (&mb, &ma) } else { (&ma, &mb) };
            let (g, new) = self.gates.of(lo, hi);
            let k = gate(g, new, lo, hi);
            // `frob^s` of the one term `cd·g`, added to the affine part.
            let mut out = affine(a0, ap, b0, bp, 1);
            add_term(&mut out, (k | u64::from(s), (ca * cb).frobenius(s)));
            out
        };
        self.scratch = (ma, mb);
        out
    }
}

/// [`Prods`] as the arithmetic of [`morps_cart::affine::Ops`] over forms, its
/// gates named by `gate`: what a formula runs in when it is recorded or
/// written out.
pub struct FormOps<'p, G> {
    /// The gates.
    pub prods: std::cell::RefCell<&'p mut Prods>,
    /// Names a gate ([`Prods::product`]).
    pub gate: std::cell::RefCell<G>,
}

impl<G: FnMut(u32, bool, &Form, &Form) -> Key> morps_cart::affine::Ops<Form> for FormOps<'_, G> {
    fn zero(&self) -> Form {
        Vec::new()
    }
    fn one(&self) -> Form {
        f_const(F128::ONE)
    }
    fn add(&self, a: &Form, b: &Form) -> Form {
        f_add(a, b)
    }
    fn mul(&self, a: &Form, b: &Form) -> Form {
        let gate = &mut *self.gate.borrow_mut();
        self.prods.borrow_mut().product(a, b, |g, new, lo, hi| gate(g, new, lo, hi))
    }
    fn square(&self, a: &Form) -> Form {
        f_frob(a, 1)
    }
}
