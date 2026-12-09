//! **Word gadgets over [`Cs`]** (`docs/business-logic.md` §6.2): constants,
//! equality, and the ripple-carry adder with the subtraction and comparisons
//! built on it. Every carry is a committed bit with one AND row; sums and
//! differences are linear forms.

use morps_field::ZipEq;

use super::cs::{B, Cs};

/// Bits of bytes, little-endian, as constants.
pub fn lits<C: Cs>(cs: &C, bytes: &[u8]) -> Vec<B<C>> {
    bytes.iter().flat_map(|b| (0..8).map(move |i| (b >> i) & 1 == 1)).map(|v| cs.lit(v)).collect()
}

/// A `u64` as constants.
pub fn word<C: Cs>(cs: &C, v: u64) -> Vec<B<C>> {
    lits(cs, &v.to_le_bytes())
}

/// The low `n` bits of `v`.
pub fn le_bits(v: u64, n: usize) -> Vec<bool> {
    (0..n).map(|i| (v >> i) & 1 == 1).collect()
}

/// `a = b`, bit by bit.
pub fn eq<C: Cs>(cs: &mut C, a: &[B<C>], b: &[B<C>]) {
    for (x, y) in a.iter().zip_eq(b) {
        let d = cs.xor(x, y);
        cs.zero(&d);
    }
}

/// Every bit of `a` is zero.
pub fn all_zero<C: Cs>(cs: &mut C, a: &[B<C>]) {
    for x in a {
        cs.zero(x);
    }
}

/// The complement of a bit.
pub fn not<C: Cs>(cs: &C, a: &B<C>) -> B<C> {
    cs.xor(a, &cs.lit(true))
}

/// `a + b + carry_in` over equal widths: the sum's forms and the carry out.
/// Carry `i` is committed, with `(a_i + c_i)(b_i + c_i) = c_{i+1} + c_i`.
fn adder<C: Cs>(cs: &mut C, a: &[B<C>], b: &[B<C>], carry_in: bool) -> (Vec<B<C>>, B<C>) {
    let mut c = cs.lit(carry_in);
    let mut sum = Vec::with_capacity(a.len());
    for (ai, bi) in a.iter().zip_eq(b) {
        let x = cs.xor(ai, &c);
        let y = cs.xor(bi, &c);
        sum.push(cs.xor(&x, bi));
        c = cs.mul(&x, &y, &c);
    }
    (sum, c)
}

fn complement<C: Cs>(cs: &C, a: &[B<C>]) -> Vec<B<C>> {
    a.iter().map(|x| not(cs, x)).collect()
}

/// `a + b`, which must not overflow the width.
pub fn add<C: Cs>(cs: &mut C, a: &[B<C>], b: &[B<C>]) -> Vec<B<C>> {
    let (sum, carry) = adder(cs, a, b, false);
    cs.zero(&carry);
    sum
}

/// `a − b`, which must not borrow: `a + ¬b + 1` carries out.
pub fn sub<C: Cs>(cs: &mut C, a: &[B<C>], b: &[B<C>]) -> Vec<B<C>> {
    let flipped = complement(cs, b);
    let (diff, carry) = adder(cs, a, &flipped, true);
    let borrow = not(cs, &carry);
    cs.zero(&borrow);
    diff
}

/// `a < b`, unsigned: `a + ¬b + 1` does not carry out.
pub fn lt<C: Cs>(cs: &mut C, a: &[B<C>], b: &[B<C>]) {
    let flipped = complement(cs, b);
    let (_, carry) = adder(cs, a, &flipped, true);
    cs.zero(&carry);
}

/// `a ≤ b`, unsigned: `b − a` does not borrow.
pub fn le<C: Cs>(cs: &mut C, a: &[B<C>], b: &[B<C>]) {
    sub(cs, b, a);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recursion::app::cs::{Class, Field, Fill, Preimage, Shape};
    use crate::recursion::app::{Builder, Step, digest, fill_selector, rows_hold};

    #[derive(Clone, Copy, Debug)]
    enum Op {
        Add,
        Sub,
        Lt,
        Le,
        Mux,
    }

    const W: usize = 4;
    const CLASS: Class = Class { hashes: 4, lg_t: 0 };
    const OUT: Field = Field::new(0, 1);

    /// `a` and `b` from the pool, the gadget, its output in hash 0's first
    /// byte.
    fn circuit<C: Cs<Witness = (u64, u64)>>(mut cs: C, op: Op) -> C::Done {
        let c = &mut cs;
        let a = c.free(W, |w| le_bits(w.0, W));
        let b = c.free(W, |w| le_bits(w.1, W));
        let out = match op {
            Op::Add => add(c, &a, &b),
            Op::Sub => sub(c, &a, &b),
            Op::Lt => {
                lt(c, &a, &b);
                Vec::new()
            }
            Op::Le => {
                le(c, &a, &b);
                Vec::new()
            }
            Op::Mux => c.mux(&a[0].clone(), &b, &a),
        };
        let mut n = Preimage::node(c);
        let mut v = out;
        v.resize(8, c.lit(false));
        n.set(c, OUT, &v);
        let d = n.finish(c);
        cs.output(&d)
    }

    /// Committed bits past `a` and `b`, and the output's width.
    fn extra(op: Op) -> (usize, usize) {
        match op {
            Op::Add | Op::Sub | Op::Mux => (W, W),
            Op::Lt | Op::Le => (W, 0),
        }
    }

    fn truth(op: Op, a: u64, b: u64) -> Option<u64> {
        match op {
            Op::Add => (a + b < 1 << W).then_some(a + b),
            Op::Sub => (a >= b).then(|| a - b),
            Op::Lt => (a < b).then_some(0),
            Op::Le => (a <= b).then_some(0),
            Op::Mux => Some(if a & 1 == 1 { b } else { a }),
        }
    }

    fn set(p: &mut [u8], i: usize, v: bool) {
        p[i / 8] = (p[i / 8] & !(1 << (i % 8))) | (u8::from(v) << (i % 8));
    }

    /// **Each gadget is exact at 4 bits**: for every input, the assignments
    /// of its committed bits and output that satisfy the rows are the
    /// honest one when the relation holds, and none when it fails; and the
    /// honest one is what `Fill` writes.
    #[test]
    fn each_gadget_is_exact_at_four_bits() {
        for op in [Op::Add, Op::Sub, Op::Lt, Op::Le, Op::Mux] {
            let mut b = Builder::new(CLASS.hashes);
            b.transition(|t| {
                circuit::<Shape<(u64, u64)>>(Shape::new(t), op);
            });
            let app = b.build();
            let (k, r) = extra(op);
            let pool = CLASS.hashes as usize - 2;
            for a in 0..1u64 << W {
                for bv in 0..1u64 << W {
                    let honest = circuit(Fill::new(CLASS, &(a, bv), &[], &[], 0), op);
                    let want = truth(op, a, bv);
                    assert_eq!(honest.is_ok(), want.is_some(), "{op:?} {a} {bv}: the fill's verdict");
                    let mut sat = Vec::new();
                    for x in 0..1u64 << (k + r) {
                        let mut pl = vec![[0u8; 128]; CLASS.hashes as usize];
                        for i in 0..W {
                            set(&mut pl[pool], i, a >> i & 1 == 1);
                            set(&mut pl[pool], W + i, bv >> i & 1 == 1);
                        }
                        for i in 0..k {
                            set(&mut pl[pool], 2 * W + i, x >> i & 1 == 1);
                        }
                        for i in 0..r {
                            set(&mut pl[0], i, x >> (k + i) & 1 == 1);
                        }
                        fill_selector(&mut pl[CLASS.hashes as usize - 1], 0, CLASS.lg_t);
                        let step = Step { state: digest(&pl[0]), payloads: pl };
                        if rows_hold(&app, 0, &step, &[], &[]) {
                            sat.push((x, step));
                        }
                    }
                    match (want, honest) {
                        (None, _) => assert!(sat.is_empty(), "{op:?} {a} {bv}: a false relation holds"),
                        (Some(v), Ok(f)) => {
                            assert_eq!(sat.len(), 1, "{op:?} {a} {bv}: satisfying assignments");
                            assert_eq!(sat[0].0 >> k, v, "{op:?} {a} {bv}: the output");
                            assert_eq!(sat[0].1, f.step, "{op:?} {a} {bv}: the fill");
                        }
                        (Some(_), Err(e)) => panic!("{op:?} {a} {bv}: {e}"),
                    }
                }
            }
        }
    }
}
