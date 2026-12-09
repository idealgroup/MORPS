//! **A synthetic family of a deployed application's shape**
//! (`docs/public-api.md` §3.5): `A` (six transitions, class 256) and `P`
//! (one, class 32), each transition with a real transition's hashes, pool
//! slots, rows and opened slots and no application code, so MORPS's
//! proof-system tests carry an application's load. A transition opens each listed slot as a record of the
//! child's state, chains its other hashes (each node's first 32 bytes the
//! previous digest, the rest witness bytes), spends its rows on products of
//! two-bit forms over the nodes' bits and on wide re-checks of the links,
//! its pool on free bits, and outputs the record of its index and a counter.
//! [`history`] is the worked history's slot pattern: 15 steps, a chain five
//! deep and a merge of a depth-1 and a depth-5 child.

use std::sync::Arc;

use morps_artifact::family::RoleId;

use super::cs::{B, Class, Cs, Field, Fill, Out, Preimage, Shape, Usage};
use super::gadget::{le_bits, word};
use super::{Builder, PAYLOAD_BYTES, Step, digest};
use crate::wiring::padded::AppRows;

/// `A`'s class: six transitions stacked in eight slots.
pub const A_CLASS: Class = Class { hashes: 256, lg_t: 3 };
/// `P`'s class: one transition.
pub const P_CLASS: Class = Class { hashes: 32, lg_t: 0 };
/// `A`'s role in the family.
pub const A: RoleId = RoleId(0);
/// `P`'s.
pub const P: RoleId = RoleId(1);

/// One transition's budget: its hashes, pool slots, rows and opened
/// slots, and how many of its rows are wide re-checks, which sets its
/// bit-form entries.
struct Spec {
    hashes: usize,
    pool_slots: usize,
    rows: usize,
    opens: &'static [u32],
    wide: usize,
}

/// `A`'s six transitions; `P`'s one.
const A_SPECS: [Spec; 6] = [
    Spec { hashes: 5, pool_slots: 2, rows: 106, opens: &[], wide: 20 },
    Spec { hashes: 136, pool_slots: 3, rows: 3670, opens: &[0], wide: 914 },
    Spec { hashes: 33, pool_slots: 3, rows: 1993, opens: &[0], wide: 120 },
    Spec { hashes: 93, pool_slots: 1, rows: 1445, opens: &[1], wide: 741 },
    Spec { hashes: 159, pool_slots: 3, rows: 3045, opens: &[0, 1], wide: 1374 },
    Spec { hashes: 132, pool_slots: 2, rows: 2425, opens: &[0], wide: 1065 },
];
const P_SPECS: [Spec; 1] = [Spec { hashes: 18, pool_slots: 1, rows: 276, opens: &[0], wide: 84 }];

/// Every state is a record of [`STATE`]: the transition's index, then the
/// counter, as two little-endian words.
const RECORD: u8 = 1;
const STATE: Field = Field::new(0, 16);
/// A node's link to the previous digest, and its witness bytes after it.
const LINK: Field = Field::new(0, 32);
const REST: Field = Field::new(32, 96);
const WHOLE: Field = Field::new(0, 128);
/// Bits in each form of a product row.
const WIDTH: usize = 2;
/// Rows each part takes: an opened record (seven pinned elements, two of
/// the child's state), a link, the output (one bound element, seven
/// pinned, two of the own state).
const OPEN_ROWS: usize = 9;
const LINK_ROWS: usize = 2;
const OUTPUT_ROWS: usize = 10;

/// A step's witness: each opened child's state record, in the spec's
/// order, and the counter.
struct Witness {
    opened: Vec<[u8; 16]>,
    counter: u64,
}

/// `len` witness bytes for node `node`.
fn filler(w: &Witness, node: usize, len: usize) -> Vec<u8> {
    let block = |k: usize| {
        let mut p = [0u8; PAYLOAD_BYTES];
        p[..8].copy_from_slice(&w.counter.to_le_bytes());
        p[8..16].copy_from_slice(&(node as u64).to_le_bytes());
        p[16..24].copy_from_slice(&(k as u64).to_le_bytes());
        digest(&p)
    };
    (0..len.div_ceil(32)).flat_map(block).take(len).collect()
}

/// Transition `index` of budget `s`.
fn transition<C: Cs<Witness = Witness>>(mut cs: C, s: &Spec, index: usize) -> C::Done {
    let c = &mut cs;
    let one = c.lit(true);
    let mut prev: Option<Out<B<C>>> = None;
    for (k, &slot) in s.opens.iter().enumerate() {
        let mut record = Preimage::record(c, RECORD);
        record.input(c, STATE, move |w| w.opened[k].to_vec());
        let opened = record.finish(c);
        c.rule("an opened child's state is its record");
        c.child_is(slot, &opened);
        prev = Some(opened);
    }
    let (mut links, mut bits) = (Vec::new(), Vec::new());
    for node in 0..s.hashes - s.opens.len() - 1 {
        let mut h = Preimage::node(c);
        if let Some(d) = &prev {
            h.set_when(c, &one, LINK, d.bits());
            links.push((h.read(c, LINK), d.bits().to_vec()));
            bits.extend(h.input(c, REST, move |w| filler(w, node, REST.len)));
        } else {
            bits.extend(h.input(c, WHOLE, move |w| filler(w, node, WHOLE.len)));
        }
        prev = Some(h.finish(c));
    }
    let counter = c.free(64, |w| le_bits(w.counter, 64));
    let products = s.rows - OPEN_ROWS * s.opens.len() - LINK_ROWS * links.len() - OUTPUT_ROWS - s.wide;
    for i in 0..products {
        let form = |c: &C, f: usize| (0..WIDTH).fold(c.lit(false), |l, k| c.xor(&l, &bits[((3 * i + f) * WIDTH + k) % bits.len()]));
        let (a, b, x) = (form(c, 0), form(c, 1), form(c, 2));
        c.mul(&a, &b, &x);
    }
    for i in 0..s.wide {
        let (bound, d) = &links[i / 2 % links.len()];
        let half = 128 * (i % 2);
        c.when_equal(&one, &bound[half..half + 128], &d[half..half + 128]);
    }
    let spare = (1024 * (s.pool_slots - 1) + 1).saturating_sub(64 + products);
    c.free(spare, move |_| (0..spare).map(|i| i % 3 == 0).collect());
    let mut out = Preimage::record(c, RECORD);
    let mut v = word(c, index as u64);
    v.extend(counter);
    out.set(c, STATE, &v);
    let state = out.finish(c);
    cs.output(&state)
}

/// The rows of `specs`, stacked.
fn rows(class: Class, specs: &[Spec]) -> Arc<AppRows> {
    let mut b = Builder::new(class.hashes);
    for (t, s) in specs.iter().enumerate() {
        b.transition(|r| {
            transition::<Shape<Witness>>(Shape::new(r), s, t);
        });
    }
    b.build()
}

/// `A`'s rows.
pub fn account_rows() -> Arc<AppRows> {
    rows(A_CLASS, &A_SPECS)
}

/// `P`'s rows.
pub fn prepare_rows() -> Arc<AppRows> {
    rows(P_CLASS, &P_SPECS)
}

/// One step of [`history`].
#[derive(Clone, Debug)]
pub struct Case {
    /// The worked history's step whose slots it copies.
    pub name: &'static str,
    /// Its role.
    pub role: RoleId,
    /// Its transition.
    pub index: usize,
    /// The cases whose proofs are its children; `None` is a dummy.
    pub children: Vec<Option<usize>>,
    /// Its children's states.
    pub states: Vec<[u8; 32]>,
    /// Its step.
    pub step: Step,
}

/// The worked history's slots: name, role, transition and children.
const HISTORY: [(&str, RoleId, usize, &[Option<usize>]); 15] = [
    ("alice.genesis", A, 0, &[None, None]),
    ("alice.deposit", A, 5, &[Some(0), None]),
    ("alice.send", A, 2, &[Some(1), None]),
    ("alice.exclude", A, 1, &[Some(2), None]),
    ("alice.prepare", P, 0, &[Some(3)]),
    ("bob.genesis", A, 0, &[None, None]),
    ("bob.receive", A, 4, &[Some(5), Some(4)]),
    ("alice.ratchet", A, 3, &[None, Some(4)]),
    ("alice.final", P, 0, &[Some(7)]),
    ("bob.receive2", A, 4, &[Some(6), Some(8)]),
    ("bob.exclude", A, 1, &[Some(9), None]),
    ("alice.deposit2", A, 5, &[Some(7), None]),
    ("alice.exclude2", A, 1, &[Some(11), None]),
    ("alice.prepare2", P, 0, &[Some(12)]),
    ("alice.ratchet2", A, 3, &[None, Some(13)]),
];

/// **The honest history**: each step's counter is its case's number.
///
/// # Panics
///
/// If a step does not fill, or fills another budget than its spec's.
pub fn history() -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    let mut records: Vec<[u8; 16]> = Vec::new();
    for (n, &(name, role, index, children)) in HISTORY.iter().enumerate() {
        let (class, s) = if role == A { (A_CLASS, &A_SPECS[index]) } else { (P_CLASS, &P_SPECS[index]) };
        let states: Vec<[u8; 32]> = children.iter().map(|c| c.map_or([0; 32], |i| cases[i].step.state)).collect();
        let opened = s.opens.iter().map(|&k| records[children[k as usize].expect("an opened slot holds a child")]).collect();
        let w = Witness { opened, counter: n as u64 };
        let filled = transition(Fill::new(class, &w, &states, &[], index), s, index).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(filled.usage, Usage { hashes: s.hashes as u32, pool_slots: s.pool_slots as u32 }, "{name}: its budget");
        let mut record = [0u8; 16];
        record[..8].copy_from_slice(&(index as u64).to_le_bytes());
        record[8..].copy_from_slice(&w.counter.to_le_bytes());
        records.push(record);
        cases.push(Case { name, role, index, children: children.to_vec(), states, step: filled.step });
    }
    cases
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recursion::app::rows_hold;

    /// Every budget is its spec's, every step of the history holds,
    /// and a moved link, own state or opened child's state does not.
    #[test]
    fn the_synthetic_family_has_its_shape() {
        let (a, p) = (account_rows(), prepare_rows());
        assert_eq!((a.shape.lg_rows, a.shape.lg_t, a.shape.hashes), (12, 3, 256));
        assert_eq!((p.shape.lg_rows, p.shape.lg_t, p.shape.hashes), (9, 0, 32));
        assert!(a.header_alone());
        let cases = history();
        for c in &cases {
            let (rows, s) = if c.role == A { (&a, &A_SPECS[c.index]) } else { (&p, &P_SPECS[c.index]) };
            let lg = rows.shape.lg_rows;
            let slot: std::collections::BTreeSet<u32> = rows.entries.iter().filter(|e| (e.row >> lg) as usize == c.index).map(|e| e.row).collect();
            assert_eq!(slot.len(), s.rows, "{}: rows", c.name);
            assert!(rows_hold(rows, c.index, &c.step, &c.states, &[]), "{}", c.name);
            let mut lie = c.step.clone();
            lie.payloads[s.opens.len() + 1][0] ^= 1;
            assert!(!rows_hold(rows, c.index, &lie, &c.states, &[]), "{}: a moved link", c.name);
            let mut lie = c.step.clone();
            lie.state[0] ^= 1;
            assert!(!rows_hold(rows, c.index, &lie, &c.states, &[]), "{}: another state", c.name);
            if let Some(&k) = s.opens.first() {
                let mut states = c.states.clone();
                states[k as usize][0] ^= 1;
                assert!(!rows_hold(rows, c.index, &c.step, &states, &[]), "{}: another child", c.name);
            }
        }
        eprintln!("bit-form entries: A {}, P {}", a.entries.len(), p.entries.len());
    }
}
