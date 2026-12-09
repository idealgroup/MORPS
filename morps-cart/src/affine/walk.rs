//! **The affine walk**: an [`Affine`] node's extension evaluated straight
//! from its words, with no stored automaton (`docs/affine-walk.md` §2).
//!
//! Each side's index positions split at carry barriers into registers; a
//! box bit is read once, and a register emits a position once no unread
//! bit lands at or below it. The states (a pending value a register, two
//! comparator flags a field) are explored as the walk goes, pruned exactly
//! to those on a path to a box point. Every product, its operands and its
//! order are fixed by the node's words alone (§2.8).
//!
//! Entry points: [`Table::new`], the dry walk (the states and edges, no
//! values) kept as the node's transition table; [`Table::run`], the walk's
//! arithmetic off it in the values an [`Ops`] computes with, every product
//! in the walk's order; [`Table::eval`], the same sum at the field, grouped
//! freely; and [`eval`], a table built and run at once (§2.9).

use morps_field::{F128, ZipEq};

use super::{Affine, AffineMap, Field, Ops};
use crate::format::validate::{MAX_AFFINE_FIELDS, MAX_AFFINE_LIVE};

/// A field of at most this many values is read whole, at its first bit's
/// place (§2.3).
const SMALL: usize = 16;

/// A packed state: two comparator flags a field in the low 32 bits, then
/// each register's pending value (§2.4).
type Key = u128;

/// The low bits of a [`Key`] the flags take.
const FLAG_BITS: u32 = 32;

/// A run of positions of one side, from a barrier up to the next (§2.2).
struct Reg {
    side: usize,
    start: usize,
    end: usize,
    /// Where its pending value sits in a [`Key`], and its width: its length,
    /// or none for a free register, whose pending value is always zero.
    shift: u32,
    width: u32,
}

impl Reg {
    fn mask(&self) -> u128 {
        (1u128 << self.width) - 1
    }

    fn pend(&self, k: Key) -> u128 {
        (k >> self.shift) & self.mask()
    }

    fn set(&self, k: &mut Key, v: u128) {
        *k = (*k & !(self.mask() << self.shift)) | (v << self.shift);
    }
}

/// One side's landing data: per field `stride = odd · 2^t`, and per
/// position its register.
struct Side {
    off: usize,
    t: Vec<usize>,
    odd: Vec<usize>,
    reg: Vec<usize>,
}

/// One step: an optional read `(field, bit)` and at most two emissions
/// `(register, position)`, side 0's first (§2.3).
struct Step {
    read: Option<(usize, usize)>,
    emit: [(usize, usize); 2],
    n_emit: usize,
}

impl Step {
    fn new(read: Option<(usize, usize)>) -> Self {
        Step { read, emit: [(0, 0); 2], n_emit: 0 }
    }

    fn emit(mut self, e: (usize, usize)) -> Self {
        self.emit[self.n_emit] = e;
        self.n_emit += 1;
        self
    }

    fn emits(&self) -> &[(usize, usize)] {
        &self.emit[..self.n_emit]
    }
}

/// A node's schedule: its two sides, the bits read, the registers and the
/// steps, all a function of the words; [`Table::new`] walks it.
struct Walk {
    maps: [AffineMap; 2],
    /// Per field, the bits read (`e_f`, §2.1).
    e: Vec<usize>,
    sides: Vec<Side>,
    regs: Vec<Reg>,
    steps: Vec<Step>,
}

/// **Why a node cannot be walked in bounded work**: the reader's bounds of
/// `docs/affine-walk.md` §4, refused as `BadNode` with [`Over::what`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Over {
    /// More than [`MAX_AFFINE_FIELDS`] fields.
    Fields,
    /// The packed state past 128 bits: the registers some bit lands in
    /// longer than 96 positions in all.
    State,
    /// More than [`MAX_AFFINE_LIVE`] states at some step.
    Live,
}

impl Over {
    /// The refusal's text.
    pub fn what(self) -> &'static str {
        match self {
            Over::Fields => "an affine map with more fields than the format's bound",
            Over::State => "an affine node whose walk state is past the format's bound",
            Over::Live => "an affine node whose walk holds more states than the format's bound",
        }
    }
}

fn bitlen(v: usize) -> usize {
    (usize::BITS - v.leading_zeros()) as usize
}

impl Walk {
    /// The walk of `a`: its sides (a `Map` against its box's local index),
    /// the bits read and the schedule.
    fn new(a: &Affine) -> Result<Self, Over> {
        let maps = match a {
            Affine::Pair(x, y) => [x.clone(), y.clone()],
            Affine::Map(m) => {
                let mut base = 0;
                let fields = m
                    .fields
                    .iter()
                    .map(|f| {
                        let g = Field::range(f.lg, f.lo, f.extent, 1usize << base);
                        base += f.lg;
                        g
                    })
                    .collect();
                [m.clone(), AffineMap { bits: base, offset: 0, fields }]
            }
        };
        if maps[0].fields.len() > MAX_AFFINE_FIELDS as usize {
            return Err(Over::Fields);
        }
        let e = maps[0]
            .fields
            .iter()
            .map(|f| {
                let b = bitlen(f.extent - 1);
                match a {
                    Affine::Map(m) => b.max(f.lg.min(m.bits.saturating_sub(f.stride.trailing_zeros() as usize))),
                    Affine::Pair(..) => b,
                }
            })
            .collect();
        let mut w = Walk { maps, e, sides: Vec::new(), regs: Vec::new(), steps: Vec::new() };
        w.schedule()?;
        Ok(w)
    }

    /// Where bit `j` of field `f` lands on side `s`.
    fn land(&self, s: usize, f: usize, j: usize) -> usize {
        self.sides[s].t[f] + j
    }

    /// The registers and the steps in order (§2.2, §2.3).
    fn schedule(&mut self) -> Result<(), Over> {
        let nf = self.e.len();
        for (s, m) in self.maps.iter().enumerate() {
            let t: Vec<usize> = m.fields.iter().map(|f| f.stride.trailing_zeros() as usize).collect();
            let odd = m.fields.iter().zip_eq(&t).map(|(f, &t)| f.stride >> t).collect();
            let mut reg = Vec::with_capacity(m.bits);
            for q in 0..m.bits {
                // A barrier: what lands below `q` sums below `2^q`.
                let low = (m.offset & ((1usize << q) - 1))
                    + m.fields.iter().zip_eq(&t).map(|(f, &t)| if q > t { f.stride * (f.extent - 1).min((1usize << (q - t)) - 1) } else { 0 }).sum::<usize>();
                if q == 0 || low < 1usize << q {
                    if let Some(r) = self.regs.last_mut().filter(|_| q > 0) {
                        r.end = q;
                    }
                    self.regs.push(Reg { side: s, start: q, end: m.bits, shift: 0, width: 0 });
                }
                reg.push(self.regs.len() - 1);
            }
            self.sides.push(Side { off: m.offset, t, odd, reg });
        }
        // Unread bits landing at each position, a side.
        let mut cnt: Vec<Vec<u32>> = self.maps.iter().map(|m| vec![0; m.bits + 1]).collect();
        for f in 0..nf {
            for j in 0..self.e[f] {
                for (s, c) in cnt.iter_mut().enumerate() {
                    c[self.land(s, f, j)] += 1;
                }
            }
        }
        let mut free: Vec<bool> = self.regs.iter().map(|r| (r.start..r.end).all(|q| cnt[r.side][q] == 0)).collect();
        let mut shift = FLAG_BITS;
        for (r, &free) in self.regs.iter_mut().zip_eq(&free) {
            r.shift = shift;
            r.width = if free { 0 } else { (r.end - r.start) as u32 };
            shift += r.width;
        }
        if shift > Key::BITS {
            return Err(Over::State);
        }
        // A side is direct when every bit lands in a one-position register;
        // the reads follow the side that is not, side 0 when neither or both
        // are.
        let direct = |s: usize| {
            (0..nf).all(|f| {
                (0..self.e[f]).all(|j| {
                    let r = &self.regs[self.sides[s].reg[self.land(s, f, j)]];
                    r.end - r.start == 1
                })
            })
        };
        let (d0, d1) = (direct(0), direct(1));
        let mut reads: Vec<(usize, usize, usize)> = Vec::new();
        for f in 0..nf {
            let small = self.maps[0].fields[f].count() <= SMALL;
            for j in 0..self.e[f] {
                let k = match (d0, d1) {
                    (true, false) => self.land(1, f, j),
                    (false, false) => self.land(0, f, j).min(self.land(1, f, j)),
                    _ => self.land(0, f, j),
                };
                reads.push((if small { k - j } else { k }, f, j));
            }
        }
        reads.sort_unstable();
        let mut steps: Vec<Step> = Vec::new();
        let mut cursor: Vec<usize> = self.regs.iter().map(|r| r.start).collect();
        let regs = &self.regs;
        // What the registers `which` can emit now: each one's first position
        // fused with the read, the rest a step of their own.
        let mut flush = |steps: &mut Vec<Step>, cnt: &[Vec<u32>], read: Option<(usize, usize)>, which: &[usize]| {
            let mut first = Step::new(read);
            let at = steps.len();
            for &g in which {
                let s = regs[g].side;
                let mut n = 0;
                while cursor[g] < regs[g].end && cnt[s][cursor[g]] == 0 {
                    if n == 0 {
                        first = first.emit((g, cursor[g]));
                    } else {
                        steps.push(Step::new(None).emit((g, cursor[g])));
                    }
                    cursor[g] += 1;
                    n += 1;
                }
            }
            if first.read.is_some() || first.n_emit > 0 {
                steps.insert(at, first);
            }
        };
        // A register no bit lands in waits for its place in its side's
        // position order; any other emits what it can at once.
        for g in (0..regs.len()).filter(|&g| !free[g]) {
            flush(&mut steps, &cnt, None, &[g]);
        }
        for &(_, f, j) in &reads {
            for g in 0..regs.len() {
                if free[g] && regs[g].start < self.sides[regs[g].side].t[f] + j {
                    free[g] = false;
                    flush(&mut steps, &cnt, None, &[g]);
                }
            }
            let (q0, q1) = (self.sides[0].t[f] + j, self.sides[1].t[f] + j);
            cnt[0][q0] -= 1;
            cnt[1][q1] -= 1;
            flush(&mut steps, &cnt, Some((f, j)), &[self.sides[0].reg[q0], self.sides[1].reg[q1]]);
        }
        for g in (0..regs.len()).filter(|&g| free[g]) {
            flush(&mut steps, &cnt, None, &[g]);
        }
        self.steps = steps;
        Ok(())
    }

    /// The edge from state `key` reading `bit` at step `st`, the registers'
    /// next positions `cursor`: its target and emitted bits, or none when no
    /// completion of the read field's high bits is in range (§2.5).
    fn edge(&self, st: &Step, cursor: &[usize], key: Key, bit: usize) -> Option<(Key, u32)> {
        let (fields, regs, sd) = (&self.maps[0].fields, &self.regs, &self.sides);
        let mut k = key;
        if let Some((f, j)) = st.read {
            // The comparator flags, and whether some completion of the high
            // bits is inside the range.
            let (fl, kk, ef) = (&fields[f], j + 1, self.e[f]);
            let (g0, l0) = if j == 0 { (true, false) } else { ((k >> (2 * f)) & 1 == 1, (k >> (2 * f + 1)) & 1 == 1) };
            let (lob, exb) = ((fl.lo >> j) & 1, (fl.extent >> j) & 1);
            let g = if bit != lob { bit > lob } else { g0 };
            let l = if bit != exb { bit < exb } else { l0 };
            let hmin = (fl.lo >> kk) + usize::from(!g);
            let hmax = ((fl.extent >> kk) + usize::from(l)).checked_sub(1);
            if hmax.is_none_or(|hm| hmin > hm.min((1usize << (ef - kk)) - 1)) {
                return None;
            }
            k &= !(3u128 << (2 * f));
            if kk < ef {
                k |= (u128::from(g) | (u128::from(l) << 1)) << (2 * f);
            }
            if bit == 1 {
                for side in sd {
                    let q = side.t[f] + j;
                    let r = &regs[side.reg[q]];
                    let v = r.pend(k) + ((side.odd[f] as u128) << (q - cursor[side.reg[q]]));
                    debug_assert!(v <= r.mask(), "a pending value inside its register (§2.2)");
                    r.set(&mut k, v);
                }
            }
        }
        let mut pat = 0u32;
        for (n, &(gi, q)) in st.emits().iter().enumerate() {
            let v = regs[gi].pend(k) + ((sd[regs[gi].side].off >> q) & 1) as u128;
            pat |= ((v & 1) as u32) << n;
            regs[gi].set(&mut k, v >> 1);
        }
        Some((k, pat))
    }
}

/// The bits of a [`Table`] edge its source takes: every source index is
/// below the live-state cap.
const SRC_BITS: u32 = 12;
const _: () = assert!(MAX_AFFINE_LIVE <= 1 << SRC_BITS, "a table's source index holds every live state");

/// The live states a [`Table`] evaluation holds on the stack; a node past
/// it takes its two buffers from the heap.
const STACK_LIVE: usize = 64;

/// One step of a [`Table`]: its emitted point coordinates (side in bit 7,
/// position below), how many, and the targets it makes.
#[derive(Clone, Copy, Debug)]
struct TableStep {
    emit: [u8; 2],
    n_emit: u8,
    targets: u16,
}

impl TableStep {
    /// Its edges' weights by pattern, `Π eq(p, β)` over its emitted
    /// coordinates, `point` a coordinate's value.
    #[inline]
    fn weights(&self, point: impl Fn(u8) -> F128) -> [F128; 4] {
        match self.n_emit {
            0 => [F128::ONE; 4],
            1 => {
                let p = point(self.emit[0]);
                [F128::ONE + p, p, F128::ZERO, F128::ZERO]
            }
            _ => {
                let (p, q) = (point(self.emit[0]), point(self.emit[1]));
                let pq = p * q;
                [F128::ONE + p + q + pq, p + pq, q + pq, pq]
            }
        }
    }
}

/// The boundaries between steps a [`Held`] keeps its forward values at:
/// every this many, so an evaluation walks at most this many steps less
/// one more than the moved coordinates span.
const KEPT_EVERY: usize = 4;

/// **A [`Table`]'s evaluation held across points** ([`Table::eval_after`],
/// `docs/affine-walk.md` §2.10), at the point last evaluated, which its
/// holder keeps, in one buffer: the state values forward from the start at
/// every fourth boundary between steps (standing up to boundary
/// `at`), then the values to go backward from the end at boundary `at`
/// alone (`back` of them, in a slot of the table's peak; none before the
/// first evaluation).
#[derive(Clone, Debug)]
pub struct Held {
    buf: Vec<F128>,
    back: u32,
    at: u32,
    /// Boundary `at`'s first target and edge.
    edge: [u32; 2],
}

/// The two buffers a step of [`Table::eval_after`] reads and writes, a
/// holder's one pair for all its nodes.
pub type Scratch = [Vec<F128>; 2];

/// **A node's walk as its transition table** (`docs/affine-walk.md` §2.9):
/// per step the emitted coordinates, per target state (ascending, as the
/// walk holds them) its edges `(source, pattern)`. It is the one statement
/// of the walk's exploration: the traced walk ([`Table::run`]) and the
/// field's ([`Table::eval`]) both read their edges off it.
#[derive(Debug)]
pub struct Table {
    steps: Vec<TableStep>,
    /// Per target, in step order: how many edges it has.
    counts: Vec<u16>,
    /// Per edge: the source's index in the low [`SRC_BITS`], the pattern
    /// above.
    edges: Vec<u16>,
    bits: (usize, usize),
    /// The most states a step holds.
    peak: usize,
    /// What a held evaluation reads ([`Index`]), made at the first one.
    index: std::sync::OnceLock<Box<Index>>,
}

/// **A [`Table`]'s steps by number** ([`Held`]): each kept boundary's
/// first state among the kept ones', first target and first edge; the kept
/// states' count; the end's target and edge; and the step that emits each
/// coordinate, side 0's positions then side 1's, none past the steps.
#[derive(Debug)]
struct Index {
    kept: Vec<[u32; 3]>,
    states: u32,
    end: [u32; 2],
    step_of: Vec<u16>,
}

impl Table {
    /// `a`'s table, by the dry walk: its states and edges with no values,
    /// stopped at [`Over::Live`] once a step holds more than
    /// [`MAX_AFFINE_LIVE`].
    ///
    /// # Errors
    ///
    /// The reader's bound `a` passes ([`check`]).
    pub fn new(a: &Affine) -> Result<Self, Over> {
        let w = Walk::new(a)?;
        let (mut cur, mut next): (Vec<Key>, Vec<Key>) = (vec![0], Vec::with_capacity(64));
        let mut out: Vec<(Key, u16, u16)> = Vec::with_capacity(64);
        let mut cursor: Vec<usize> = w.regs.iter().map(|r| r.start).collect();
        let mut t = Table {
            steps: Vec::with_capacity(w.steps.len()),
            counts: Vec::new(),
            edges: Vec::new(),
            bits: (w.maps[0].bits, w.maps[1].bits),
            peak: 1,
            index: std::sync::OnceLock::new(),
        };
        for st in &w.steps {
            out.clear();
            for (i, &key) in cur.iter().enumerate() {
                for bit in 0..if st.read.is_some() { 2 } else { 1 } {
                    if let Some((k, pat)) = w.edge(st, &cursor, key, bit) {
                        // `i` is below the cap the step before held to.
                        out.push((k, i as u16, pat as u16));
                    }
                }
            }
            for &(gi, _) in st.emits() {
                cursor[gi] += 1;
            }
            out.sort_unstable();
            next.clear();
            for run in out.chunk_by(|p, q| p.0 == q.0) {
                next.push(run[0].0);
                t.counts.push(run.len() as u16);
                t.edges.extend(run.iter().map(|e| e.1 | e.2 << SRC_BITS));
            }
            if next.len() > MAX_AFFINE_LIVE {
                return Err(Over::Live);
            }
            t.peak = t.peak.max(next.len());
            // A side's positions are below 64 (`AffineMap::new`).
            let coord = |n: usize| ((w.regs[st.emit[n].0].side as u8) << 7) | st.emit[n].1 as u8;
            t.steps.push(TableStep { emit: [coord(0), coord(1)], n_emit: st.n_emit as u8, targets: next.len() as u16 });
            std::mem::swap(&mut cur, &mut next);
        }
        Ok(t)
    }

    /// Its [`Index`].
    fn index(&self) -> &Index {
        self.index.get_or_init(|| {
            let (n, mut target, mut edge, mut states) = (self.steps.len(), 0u32, 0u32, 0u32);
            let (mut kept, mut step_of) = (Vec::with_capacity(n / KEPT_EVERY + 1), vec![u16::MAX; self.bits.0 + self.bits.1]);
            for b in 0..=n {
                if b % KEPT_EVERY == 0 {
                    kept.push([states, target, edge]);
                    states += self.states(b) as u32;
                }
                let Some(st) = self.steps.get(b) else { break };
                for &c in &st.emit[..usize::from(st.n_emit)] {
                    step_of[self.coord(c)] = b as u16;
                }
                for _ in 0..st.targets {
                    edge += u32::from(self.counts[target as usize]);
                    target += 1;
                }
            }
            Box::new(Index { kept, states, end: [target, edge], step_of })
        })
    }

    /// The states at boundary `b`, before step `b`.
    fn states(&self, b: usize) -> usize {
        if b == 0 { 1 } else { usize::from(self.steps[b - 1].targets) }
    }

    /// A coordinate (side in bit 7, position below) among both sides',
    /// side 0's first.
    fn coord(&self, c: u8) -> usize {
        usize::from(c & 0x7F) + if c >> 7 == 0 { 0 } else { self.bits.0 }
    }

    /// **The walk at `(x, y)`** (side 0, side 1) in the values `o` computes
    /// with: §2.7's arithmetic over the table's edges, the group or rank
    /// rule a step, so a dictionary that records sees the walk's products in
    /// the walk's order (§2.8).
    ///
    /// # Panics
    ///
    /// If a point is not its side's width.
    pub fn run<R: Clone, O: Ops<R> + ?Sized>(&self, o: &O, x: &[R], y: &[R]) -> R {
        assert_eq!((x.len(), y.len()), self.bits, "affine walk: a point over each side's index");
        let point = |c: u8| -> &R { if c >> 7 == 0 { &x[usize::from(c & 0x7F)] } else { &y[usize::from(c & 0x7F)] } };
        let mut cur: Vec<R> = vec![o.one()];
        let (mut at, mut ei) = (0usize, 0usize);
        // Buffers kept across steps.
        let mut edges: Vec<(u16, u32, u32)> = Vec::with_capacity(64);
        let mut next: Vec<R> = Vec::with_capacity(64);
        let mut rows: Vec<(u32, u32)> = Vec::with_capacity(64);
        let mut targets: Vec<(usize, usize)> = Vec::with_capacity(64);
        // The rank rule's pivots: `(row, first source in sets, count)`.
        let mut pivots: Vec<(u32, usize, usize)> = Vec::with_capacity(64);
        let mut tpiv: Vec<(usize, usize)> = Vec::with_capacity(64);
        let mut sets: Vec<u32> = Vec::with_capacity(64);
        let mut order: Vec<usize> = Vec::with_capacity(64);
        let mut seen: Vec<bool> = Vec::with_capacity(64);
        let mut sums: Vec<R> = Vec::with_capacity(64);
        for st in &self.steps {
            // The edges: (target, source, emitted bits), the target its rank.
            edges.clear();
            for t in 0..st.targets {
                let c = usize::from(self.counts[at]);
                at += 1;
                edges.extend(self.edges[ei..ei + c].iter().map(|&e| (t, u32::from(e & ((1 << SRC_BITS) - 1)), u32::from(e >> SRC_BITS))));
                ei += c;
            }
            next.clear();
            let m = usize::from(st.n_emit);
            if m == 0 {
                for run in edges.chunk_by(|p, q| p.0 == q.0) {
                    next.push(run.iter().fold(o.zero(), |s, e| o.add(&s, &cur[e.1 as usize])));
                }
                std::mem::swap(&mut cur, &mut next);
                continue;
            }
            // A weight is the sum of the monomials T ⊇ ones(pattern); a
            // source's row at a target is its edges' monomial sets, XORed.
            let full = (1u32 << m) - 1;
            let row = |pat: u32| -> u32 { (0..=full).filter(|t| t & pat == pat).fold(0, |r, t| r | 1 << t) };
            targets.clear();
            rows.clear();
            for run in edges.chunk_by(|p, q| p.0 == q.0) {
                let start = rows.len();
                for e in run {
                    match rows[start..].last_mut().filter(|x| x.0 == e.1) {
                        Some(x) => x.1 ^= row(e.2),
                        None => rows.push((e.1, row(e.2))),
                    }
                }
                let mut w = start;
                for i in start..rows.len() {
                    if rows[i].1 != 0 {
                        rows[w] = rows[i];
                        w += 1;
                    }
                }
                rows.truncate(w);
                targets.push((start, w));
            }
            // The rank rule's pivots: rows reduced in source order against
            // the pivots kept descending, a source joining each pivot it
            // reduces by.
            pivots.clear();
            tpiv.clear();
            sets.clear();
            for &(a, b) in &targets {
                let (p0, s0) = (pivots.len(), sets.len());
                for &(src, r) in &rows[a..b] {
                    let mut r = r & !1;
                    let mut joined = [usize::MAX; 4];
                    let mut nj = 0;
                    for (pi, p) in pivots[p0..].iter().enumerate() {
                        if r & (1 << (31 - p.0.leading_zeros())) != 0 {
                            r ^= p.0;
                            joined[nj] = p0 + pi;
                            nj += 1;
                        }
                    }
                    // `(pivot, source)` pairs, gathered per pivot below.
                    for &pi in &joined[..nj] {
                        sets.push(pi as u32);
                        sets.push(src);
                    }
                    if r != 0 {
                        let at = pivots[p0..].iter().position(|p| p.0 < r).map_or(pivots.len(), |i| p0 + i);
                        // Inserting shifts this target's later pivots: renumber
                        // the pairs that name them, all this target's.
                        for pair in sets[s0..].as_chunks_mut::<2>().0 {
                            if pair[0] as usize >= at {
                                pair[0] += 1;
                            }
                        }
                        pivots.insert(at, (r, 0, 0));
                        sets.push(at as u32);
                        sets.push(src);
                    }
                }
                tpiv.push((p0, pivots.len()));
            }
            // Each pivot's sources, ascending, appended after the pairs.
            order.clear();
            order.extend(0..sets.len() / 2);
            order.sort_unstable_by_key(|&i| (sets[2 * i], sets[2 * i + 1]));
            for i in 0..sets.len() / 2 {
                let (pi, src) = (sets[2 * order[i]] as usize, sets[2 * order[i] + 1]);
                if pivots[pi].2 == 0 {
                    pivots[pi].1 = sets.len();
                }
                pivots[pi].2 += 1;
                sets.push(src);
            }
            // The choice: the group rule when it needs fewer distinct operand
            // combinations, or as many and no more products (§2.7).
            let set_of = |p: &(u32, usize, usize)| &sets[p.1..p.1 + p.2];
            order.clear();
            order.extend(0..pivots.len());
            order.sort_unstable_by(|&i, &j| set_of(&pivots[i]).cmp(set_of(&pivots[j])));
            order.dedup_by(|i, j| set_of(&pivots[*i]) == set_of(&pivots[*j]));
            let (cells_rank, gates_rank) = (order.len(), pivots.len());
            seen.clear();
            seen.resize(cur.len(), false);
            let (mut cells_group, mut gates_group) = (0, 0);
            for &(s, r) in &rows {
                if r & !1 != 0 {
                    gates_group += 1;
                    cells_group += usize::from(!std::mem::replace(&mut seen[s as usize], true));
                }
            }
            let group = cells_group < cells_rank || (cells_group == cells_rank && gates_group <= gates_rank);
            // The step's monomials, made on first demand; the two-variable
            // one as the first variable times the second.
            let mut mono: [Option<R>; 4] = [Some(o.one()), None, None, None];
            let mut msum = |mask: u32| -> R {
                (1..=full).filter(|t| (mask >> t) & 1 == 1).fold(o.zero(), |s, t| {
                    let t = t as usize;
                    let var = |n: usize| point(st.emit[n]);
                    let v = mono[t].get_or_insert_with(|| match t {
                        1 => var(0).clone(),
                        2 => var(1).clone(),
                        _ => o.mul(var(0), var(1)),
                    });
                    o.add(&s, v)
                })
            };
            for (ti, &(a, b)) in targets.iter().enumerate() {
                // The sources whose weight has a constant term pass through.
                let mut v = rows[a..b].iter().filter(|x| x.1 & 1 == 1).fold(o.zero(), |s, x| o.add(&s, &cur[x.0 as usize]));
                if group {
                    for &(s, r) in &rows[a..b] {
                        if r & !1 != 0 {
                            v = o.add(&v, &o.mul(&cur[s as usize], &msum(r)));
                        }
                    }
                } else {
                    let ps = &pivots[tpiv[ti].0..tpiv[ti].1];
                    sums.clear();
                    sums.extend(ps.iter().map(|p| set_of(p).iter().fold(o.zero(), |s, &src| o.add(&s, &cur[src as usize]))));
                    for (p, s) in ps.iter().zip_eq(&sums) {
                        v = o.add(&v, &o.mul(s, &msum(p.0)));
                    }
                }
                next.push(v);
            }
            std::mem::swap(&mut cur, &mut next);
        }
        cur.iter().fold(o.zero(), |s, v| o.add(&s, v))
    }

    /// **`M̃(x, y)` at the field**, `x` over the rows and `y` over the
    /// columns: each step's targets the sum of their sources' values times
    /// the edges' weights `Π eq(p, β)`, the walk's sum regrouped (§3). No
    /// heap allocation for a node of at most 64 live states.
    ///
    /// # Panics
    ///
    /// If a point is not its side's width.
    pub fn eval(&self, x: &[F128], y: &[F128]) -> F128 {
        assert_eq!((x.len(), y.len()), self.bits, "affine table: a point over each side's index");
        let mut stack = [F128::ZERO; 2 * STACK_LIVE];
        let mut heap = Vec::new();
        let buf: &mut [F128] = if self.peak <= STACK_LIVE {
            &mut stack
        } else {
            heap.resize(2 * self.peak, F128::ZERO);
            &mut heap
        };
        let (mut cur, mut next) = buf.split_at_mut(buf.len() / 2);
        cur[0] = F128::ONE;
        let point = |c: u8| if c >> 7 == 0 { x[usize::from(c & 0x7F)] } else { y[usize::from(c & 0x7F)] };
        let (mut n, mut at, mut e) = (1, 0, 0);
        for st in &self.steps {
            let wt = st.weights(point);
            n = usize::from(st.targets);
            for v in &mut next[..n] {
                let c = usize::from(self.counts[at]);
                at += 1;
                let es = &self.edges[e..e + c];
                e += c;
                let src = |x: u16| cur[usize::from(x & ((1 << SRC_BITS) - 1))];
                *v = if st.n_emit == 0 {
                    es.iter().fold(F128::ZERO, |s, &x| s + src(x))
                } else {
                    es.iter().fold(F128::ZERO, |s, &x| s + src(x) * wt[usize::from(x >> SRC_BITS)])
                };
            }
            std::mem::swap(&mut cur, &mut next);
        }
        cur[..n].iter().fold(F128::ZERO, |s, v| s + *v)
    }

    /// Its evaluation with nothing held: the first [`Self::eval_after`]
    /// walks every step.
    pub fn held(&self) -> Held {
        let mut buf = vec![F128::ZERO; self.index().states as usize + self.peak];
        buf[0] = F128::ONE;
        Held { buf, back: 0, at: 0, edge: [0, 0] }
    }

    /// **[`Self::eval`] at `(x, y)` from `h`**, which is left at this point,
    /// `changed` the coordinates (side in bit 7, position below) that
    /// differ from the point `h` was left at (an `h` with nothing held
    /// walks every step whatever they are). The two meet just above the last
    /// step that emits a changed coordinate: the forward values are walked
    /// up to there from the kept boundary at or below the first such step,
    /// and the values to go down to there, from the end again when a
    /// coordinate above them moved. So a point that moves in a few
    /// neighbouring coordinates, the later ones below the earlier (a
    /// rider's rounds, top first), costs the steps between them, and any
    /// other at most a walk each way.
    ///
    /// # Panics
    ///
    /// If a point is not its side's width, or `h` is another table's.
    pub fn eval_after(&self, h: &mut Held, [cur, next]: &mut Scratch, x: &[F128], y: &[F128], changed: &[u8]) -> F128 {
        assert_eq!((x.len(), y.len()), self.bits, "affine table: a point over each side's index");
        let (n, ix) = (self.steps.len(), self.index());
        assert_eq!(h.buf.len(), ix.states as usize + self.peak, "an evaluation held for this table");
        let (held, back) = h.buf.split_at_mut(ix.states as usize);
        let (mut lo, mut hi) = (n, 0);
        for s in changed.iter().map(|&c| usize::from(ix.step_of[self.coord(c)])).filter(|&s| s < n) {
            (lo, hi) = (lo.min(s), hi.max(s + 1));
        }
        // The values to go stand at `from`, the end's when none do or a
        // coordinate above them moved; `above` is that boundary's first
        // target and edge.
        let (mut from, mut n_back, mut above) = (h.at as usize, h.back as usize, h.edge);
        if n_back == 0 || hi > from {
            (from, n_back, above) = (n, self.states(n), ix.end);
            back[..n_back].fill(F128::ONE);
        }
        let good = (h.at as usize).min(lo);
        let (start, meet) = (good - good % KEPT_EVERY, hi.max(good));
        let point = |c: u8| if c >> 7 == 0 { x[usize::from(c & 0x7F)] } else { y[usize::from(c & 0x7F)] };
        let src = |e: u16| usize::from(e & ((1 << SRC_BITS) - 1));
        let edges = |t: &mut u32, e: &mut u32| {
            let es = &self.edges[*e as usize..*e as usize + usize::from(self.counts[*t as usize])];
            (*t, *e) = (*t + 1, *e + es.len() as u32);
            es
        };
        let kept_at = |b: usize| ix.kept[b / KEPT_EVERY][0] as usize..ix.kept[b / KEPT_EVERY][0] as usize + self.states(b);
        let [_, mut t, mut e] = ix.kept[start / KEPT_EVERY];
        cur.clear();
        cur.extend_from_slice(&held[kept_at(start)]);
        for s in start..meet {
            let wt = self.steps[s].weights(point);
            next.clear();
            next.extend(
                (0..self.states(s + 1)).map(|_| edges(&mut t, &mut e).iter().fold(F128::ZERO, |a, &x| a + cur[src(x)] * wt[usize::from(x >> SRC_BITS)])),
            );
            std::mem::swap(cur, next);
            if (s + 1) % KEPT_EVERY == 0 {
                held[kept_at(s + 1)].copy_from_slice(cur);
            }
        }
        for s in (meet..from).rev() {
            // The step's targets end where the boundary above starts.
            let targets = above[0] as usize - self.states(s + 1)..above[0] as usize;
            above = [targets.start as u32, above[1] - self.counts[targets].iter().map(|&c| u32::from(c)).sum::<u32>()];
            let (wt, [mut t, mut e]) = (self.steps[s].weights(point), above);
            next.clear();
            next.resize(self.states(s), F128::ZERO);
            for v in &back[..n_back] {
                for &x in edges(&mut t, &mut e) {
                    next[src(x)] += *v * wt[usize::from(x >> SRC_BITS)];
                }
            }
            n_back = next.len();
            back[..n_back].copy_from_slice(next);
        }
        debug_assert_eq!(above, [t, e], "the two walks meet at one boundary");
        (h.at, h.back, h.edge) = (meet as u32, n_back as u32, [t, e]);
        cur.iter().zip_eq(&back[..n_back]).fold(F128::ZERO, |a, (f, g)| a + *f * *g)
    }
}

/// **`M̃(x, y)`** of `a`, `x` over the rows and `y` over the columns, in the
/// values `o` computes with: the walk of `docs/affine-walk.md` §2 off its
/// table ([`Table::run`]).
///
/// # Panics
///
/// If a point is not its side's width, or `a` is past the reader's bounds
/// ([`check`]): a validated file's node never is.
pub fn eval<R: Clone, O: Ops<R> + ?Sized>(o: &O, a: &Affine, x: &[R], y: &[R]) -> R {
    Table::new(a).unwrap_or_else(|over| panic!("{}", over.what())).run(o, x, y)
}

/// **The reader's bounds on `a`** (`docs/affine-walk.md` §4): the field
/// count, the packed state, and the dry walk ([`Table::new`]) that stops
/// past [`MAX_AFFINE_LIVE`] states.
///
/// # Errors
///
/// The bound `a` passes.
pub fn check(a: &Affine) -> Result<(), Over> {
    live(a).map(drop)
}

/// **The most states `a`'s walk holds at a step**, by the dry walk of
/// [`check`]: the walk's work a step is linear in it.
///
/// # Errors
///
/// The bound `a` passes.
pub fn live(a: &Affine) -> Result<usize, Over> {
    Table::new(a).map(|t| t.peak)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::affine::Native;
    use morps_field::F128;
    use morps_field::testing::Xorshift;

    fn brute(a: &Affine, x: &[F128], y: &[F128]) -> F128 {
        let eq = |p: &[F128], i: u64| -> F128 { p.iter().enumerate().fold(F128::ONE, |acc, (k, v)| acc * if (i >> k) & 1 == 1 { *v } else { F128::ONE + *v }) };
        a.entries().fold(F128::ZERO, |s, (i, j)| s + eq(x, i) * eq(y, j))
    }

    /// Random small shapes sharing a box: maps and pairs, odd and
    /// power-of-two strides, ranges with lower bounds, two index widths.
    pub(crate) fn shapes(seed: u64, rounds: usize) -> Vec<Affine> {
        let mut rng = Xorshift::seeded(seed);
        let mut out = Vec::new();
        for _ in 0..rounds {
            let bits = 6 + (rng.word() % 5) as usize;
            let lgs: Vec<usize> = (0..1 + rng.word() % 3).map(|_| (rng.word() % 4) as usize).collect();
            let fields = |rng: &mut Xorshift| -> Vec<Field> {
                lgs.iter()
                    .map(|&lg| {
                        let extent = 1 + (rng.word() % (1 << lg)) as usize;
                        let stride = if rng.word().is_multiple_of(3) { 1 << (rng.word() % 6) } else { 1 + (rng.word() % 40) as usize };
                        Field::range(lg, (rng.word() % extent as u64) as usize, extent, stride)
                    })
                    .collect()
            };
            let fa = fields(&mut rng);
            let mut fb = fields(&mut rng);
            for (p, q) in fa.iter().zip(fb.iter_mut()) {
                (q.lo, q.extent) = (p.lo, p.extent);
            }
            let (oa, ob) = ((rng.word() % 64) as usize, (rng.word() % 64) as usize);
            let (Ok(a), Ok(b)) = (AffineMap::new(bits, oa, fa), AffineMap::new(bits + 1, ob, fb)) else { continue };
            if let Ok(s) = AffineMap::new(a.bits, ob, a.fields.clone()) {
                out.push(Affine::Pair(a.clone(), s));
            }
            out.extend([Affine::Pair(a.clone(), b.clone()), Affine::Map(a), Affine::Map(b)]);
        }
        out
    }

    pub(crate) fn sizes(a: &Affine) -> (usize, usize) {
        match a {
            Affine::Map(m) => (m.bits, m.local_bits()),
            Affine::Pair(x, y) => (x.bits, y.bits),
        }
    }

    /// **The walk is the entry sum** on random small shapes, its program
    /// replayed and its table evaluated.
    #[test]
    fn the_walk_is_the_entry_sum() {
        let mut rng = Xorshift::seeded(0x1A2B);
        let (mut pairs, mut maps) = (0, 0);
        for a in shapes(0x1A2B, 3000) {
            let (r, c) = sizes(&a);
            let (x, y) = (rng.point(r), rng.point(c));
            let want = brute(&a, &x, &y);
            assert_eq!(eval(&Native, &a, &x, &y), want, "{a:?}: the walk");
            assert_eq!(Table::new(&a).expect("inside the bounds").eval(&x, &y), want, "{a:?}: its table");
            match a {
                Affine::Pair(..) => pairs += 1,
                Affine::Map(_) => maps += 1,
            }
        }
        assert!(pairs > 500 && maps > 500, "{pairs} pairs, {maps} maps");
    }

    /// A held evaluation is the table's at every point of a walk of points:
    /// the same again, one coordinate moved, a rider's rounds from the top
    /// and from the bottom, and a fresh point.
    #[test]
    fn a_held_evaluation_is_the_tables() {
        let mut rng = Xorshift::seeded(0x4E1D);
        for a in shapes(0x4E1D, 300) {
            let (r, c) = sizes(&a);
            let t = Table::new(&a).expect("inside the bounds");
            let (mut h, mut walk) = (t.held(), Scratch::default());
            let (mut x, mut y) = (rng.point(r), rng.point(c));
            let (mut x0, mut y0) = (Vec::new(), Vec::new());
            let mut step = |x: &[F128], y: &[F128], what: &str| {
                let moved = |p: &[F128], p0: &[F128], side: u8| {
                    (0..p.len() as u8).filter(|&q| p0.get(usize::from(q)) != Some(&p[usize::from(q)])).map(|q| side | q).collect::<Vec<u8>>()
                };
                let changed = [moved(x, &x0, 0), moved(y, &y0, 0x80)].concat();
                (x0, y0) = (x.to_vec(), y.to_vec());
                assert_eq!(t.eval_after(&mut h, &mut walk, x, y, &changed), t.eval(x, y), "{a:?}: {what}");
            };
            step(&x, &y, "the first point");
            step(&x, &y, "the same point");
            for k in (0..r).rev() {
                x[k] = F128::ZERO;
                step(&x, &y, "a row zeroed, from the top");
                x[k] = rng.point(1)[0];
                step(&x, &y, "a row bound, from the top");
            }
            for k in 0..c {
                y[k] = F128::ONE;
                step(&x, &y, "a column set, from the bottom");
                y[k] = rng.point(1)[0];
                step(&x, &y, "a column bound, from the bottom");
            }
            (x, y) = (rng.point(r), rng.point(c));
            step(&x, &y, "a fresh point");
            let q = (rng.word() % r.max(1) as u64) as usize;
            if r > 0 {
                x[q] = rng.point(1)[0];
                step(&x, &y, "one row moved");
            }
        }
    }
}
