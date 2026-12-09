//! The grammar's nodes and their five operations (§5).
//!
//! Each kind answers `apply`, `apply_transpose`, the factored transpose, the
//! MLE and the entry over its own **local** groups: replication is
//! [`crate::Matrix`]'s business, and a node only ever sees the blocks its
//! parent gave it. Costs are stated per kind in field operations, `r` and `c`
//! the node's row and column widths in bits, `N` its stored entries; §5 is the
//! normative list.

use std::sync::OnceLock;

use morps_field::{F128, ZipEq, split_eq::SplitEq};

use crate::affine::{Affine, AffineNode, Native, decode_map, decode_pair};
use crate::factored::{Factor, Lookup, dot_eq, eq_points, eq_ranges, merge, split_at_block, sum_ranges};
use crate::format::read::Artifact;
use crate::format::types::*;
use crate::ntt::{AdditiveNtt, NttDesc};
use morps_field::eq_table;

/// A set as its flat `(lo, hi)` ranges (§5.2).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Set<'a>(pub &'a [u32]);

impl Set<'_> {
    fn contains(&self, i: u64) -> bool {
        let ranges = self.0.as_chunks::<2>().0;
        let k = ranges.partition_point(|r| (r[0] as u64) <= i);
        k > 0 && i < ranges[k - 1][1] as u64
    }

    fn sum(&self, v: &[F128]) -> F128 {
        self.0.as_chunks::<2>().0.iter().fold(F128::ZERO, |acc, r| v[r[0] as usize..r[1] as usize].iter().fold(acc, |a, &x| a + x))
    }

    fn fill(&self, out: &mut [F128], s: F128) {
        for r in self.0.as_chunks::<2>().0.iter() {
            out[r[0] as usize..r[1] as usize].fill(s);
        }
    }

    /// The set as a table over `2^bits` indices, scaled by `s`.
    fn indicator(&self, bits: usize, s: F128) -> Vec<F128> {
        let mut t = vec![F128::ZERO; 1usize << bits];
        self.fill(&mut t, s);
        t
    }
}

/// **A `Csr` body's arrays** (§5.2), in the file's bytes: what a reader
/// building its own sparse form reads in place ([`crate::Matrix::csr`]).
#[derive(Clone, Copy, Debug)]
pub struct Csr<'a> {
    /// Row table: `2^r + 1` pointers, or `R` pairs and a final start.
    rows: &'a [u32],
    dense_rows: bool,
    n_rows: u32,
    entries: &'a [u32],
    exceptions: &'a [u32],
    consts: &'a [u128],
}

impl<'a> Csr<'a> {
    /// Every nonempty row, ascending: `f(row, entries_start, entries_end)`.
    pub fn for_rows(&self, mut f: impl FnMut(u64, usize, usize)) {
        if self.dense_rows {
            for (i, w) in self.rows.windows(2).enumerate() {
                if w[0] < w[1] {
                    f(i as u64, w[0] as usize, w[1] as usize);
                }
            }
        } else {
            let n = self.n_rows as usize;
            for i in 0..n {
                let end = if i + 1 < n { self.rows[2 * i + 3] } else { self.rows[2 * n] };
                f(self.rows[2 * i] as u64, self.rows[2 * i + 1] as usize, end as usize);
            }
        }
    }

    /// Every entry as `f(row, col, value)`, rows ascending, columns ascending
    /// within a row: `O(N)`, one comparison against the next exception each.
    pub(crate) fn walk(&self, mut f: impl FnMut(u64, u64, F128)) {
        let mut cursor = 0usize;
        self.for_rows(|row, s, e| {
            for k in s..e {
                let (col, v) = self.column_value(k, &mut cursor);
                f(row, col as u64, v);
            }
        });
    }

    /// Entry `k`'s column, and its value given `cursor`, the index of the
    /// next exception not yet passed: `k` must not go backwards.
    pub(crate) fn column_value(&self, k: usize, cursor: &mut usize) -> (u32, F128) {
        let v = if self.exceptions.get(2 * *cursor).copied() == Some(k as u32) {
            let id = self.exceptions[2 * *cursor + 1] as usize;
            *cursor += 1;
            F128::from_u128(self.consts[id])
        } else {
            F128::ONE
        };
        (self.entries[k], v)
    }

    /// The nonempty rows.
    pub(crate) fn n_rows(&self) -> u32 {
        self.n_rows
    }

    /// Every entry's column, row-major.
    pub fn columns(&self) -> &'a [u32] {
        self.entries
    }

    /// The entries other than one, `[entry, constant]` by ascending entry.
    pub fn exceptions(&self) -> &'a [[u32; 2]] {
        self.exceptions.as_chunks::<2>().0
    }

    /// The file's constant `id`, `None` past its pool.
    pub fn value(&self, id: u32) -> Option<F128> {
        self.consts.get(id as usize).map(|&c| F128::from_u128(c))
    }

    /// The constants the file holds: an exception names one below it.
    pub fn n_constants(&self) -> usize {
        self.consts.len()
    }

    fn entry(&self, i: u64, j: u64) -> F128 {
        let span = if self.dense_rows {
            let (s, e) = (self.rows[i as usize] as usize, self.rows[i as usize + 1] as usize);
            Some((s, e))
        } else {
            let n = self.n_rows as usize;
            let pairs = self.rows[..2 * n].as_chunks::<2>().0;
            let k = pairs.partition_point(|p| (p[0] as u64) < i);
            (k < n && pairs[k][0] as u64 == i)
                .then(|| (self.rows[2 * k + 1] as usize, if k + 1 < n { self.rows[2 * k + 3] } else { self.rows[2 * n] } as usize))
        };
        let Some((s, e)) = span else { return F128::ZERO };
        match self.entries[s..e].binary_search(&(j as u32)) {
            Err(_) => F128::ZERO,
            Ok(k) => {
                let idx = (s + k) as u32;
                let exc = self.exceptions.as_chunks::<2>().0;
                let q = exc.partition_point(|e| e[0] < idx);
                if q < exc.len() && exc[q][0] == idx { F128::from_u128(self.consts[exc[q][1] as usize]) } else { F128::ONE }
            }
        }
    }
}

/// A rotation's amounts (§5.2).
#[derive(Clone, Copy, Debug)]
pub(crate) enum Amounts<'a> {
    Constant(u32),
    Table(&'a [u32]),
}

/// The rotation's block, placed in its group.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RotAxis {
    /// Bit offset of the block in the group.
    offset: usize,
    /// The block's width.
    width: usize,
    /// The group's total width.
    total: usize,
}

impl RotAxis {
    /// The index of "the other blocks" of a group index.
    #[inline]
    fn other(&self, i: u64) -> u64 {
        let low = i & ((1u64 << self.offset) - 1);
        let high = i >> (self.offset + self.width);
        low | (high << self.offset)
    }

    #[inline]
    fn z(&self, i: u64) -> u64 {
        (i >> self.offset) & ((1u64 << self.width) - 1)
    }

    #[inline]
    fn with_z(&self, i: u64, z: u64) -> u64 {
        (i & !(((1u64 << self.width) - 1) << self.offset)) | (z << self.offset)
    }
}

/// What a node is.
pub(crate) enum Kind<'a> {
    /// `O(1)` bytes; see the operations.
    Id,
    Outer {
        rows: Set<'a>,
        cols: Set<'a>,
    },
    RunList(&'a [u32]),
    Rot {
        block: u32,
        axis: RotAxis,
        amounts: Amounts<'a>,
    },
    Csr(Csr<'a>),
    Ntt(AdditiveNtt),
    Phi,
    UntwistedDuals,
    Kron {
        hi: Box<Node<'a>>,
        lo: Box<Node<'a>>,
        split_rows: u32,
        split_cols: u32,
        lo_row_bits: usize,
        lo_col_bits: usize,
    },
    Sum(Box<Node<'a>>, Box<Node<'a>>),
    Relabel {
        perm: Box<Node<'a>>,
        body: Box<Node<'a>>,
        group_start: u32,
        group_len: u32,
        offset: usize,
        width: usize,
    },
    Frob(Box<Node<'a>>, OnceLock<Vec<u32>>),
    Affine(Box<AffineNode>),
}

/// The body's entries, in row order, built once from a composite expression
/// small enough to hold them ([`Node::lower`]): a composite's generic applies
/// reshape and allocate at every level, which is the expression, and these
/// are the same matrix flat. `vals` empty means every entry is one.
#[derive(Debug)]
pub(crate) struct Flat {
    /// `2^r + 1` row pointers.
    ptr: Vec<u32>,
    cols: Vec<u32>,
    vals: Vec<F128>,
}

impl Flat {
    /// `M·v`, `N` gathers.
    pub(crate) fn apply(&self, v: &[F128], out: &mut [F128]) {
        for (row, o) in self.ptr.windows(2).zip_eq(out.iter_mut()) {
            let (s, e) = (row[0] as usize, row[1] as usize);
            *o = if self.vals.is_empty() {
                self.cols[s..e].iter().fold(F128::ZERO, |acc, &c| acc + v[c as usize])
            } else {
                (s..e).fold(F128::ZERO, |acc, k| acc + self.vals[k] * v[self.cols[k] as usize])
            };
        }
    }

    /// `Mᵀ·w`, `N` scatter-adds.
    pub(crate) fn transpose(&self, w: &[F128], out: &mut [F128]) {
        for (row, &x) in self.ptr.windows(2).zip_eq(w) {
            let (s, e) = (row[0] as usize, row[1] as usize);
            if self.vals.is_empty() {
                for &c in &self.cols[s..e] {
                    out[c as usize] += x;
                }
            } else {
                for (&c, &v) in self.cols[s..e].iter().zip_eq(&self.vals[s..e]) {
                    out[c as usize] += v * x;
                }
            }
        }
    }
}

/// One node resolved against its groups.
pub(crate) struct Node<'a> {
    pub rows: Vec<u32>,
    pub cols: Vec<u32>,
    pub r: usize,
    pub c: usize,
    pub kind: Kind<'a>,
}

/// `eq(x, b)` for one bit.
#[inline]
fn eq_bit(x: F128, b: bool) -> F128 {
    if b { x } else { F128::ONE + x }
}

/// The carry-automaton MLE of a rotation: `Σ_{z'} eq(y, z')·eq(x, z' + s)`,
/// the extension of the matrix with a one at `(z' + s, z')`. `O(w)`.
fn rot_mle(x: &[F128], y: &[F128], s: u64) -> F128 {
    let (mut c0, mut c1) = (F128::ONE, F128::ZERO);
    for k in 0..x.len() {
        let sb = (s >> k) & 1 == 1;
        let (mut n0, mut n1) = (F128::ZERO, F128::ZERO);
        // z'_k = 0 or 1, carry-in 0 or 1.
        for zb in [false, true] {
            let wy = eq_bit(y[k], zb);
            for (carry, weight) in [(false, c0), (true, c1)] {
                let bit = zb ^ sb ^ carry;
                let term = weight * wy * eq_bit(x[k], bit);
                if (zb && sb) || (zb && carry) || (sb && carry) {
                    n1 += term;
                } else {
                    n0 += term;
                }
            }
        }
        c0 = n0;
        c1 = n1;
    }
    c0 + c1
}

/// One group split at the bits a sub-group owns: `(low bits, tail bits)` of
/// the indices around `width` bits at `offset`.
fn apply_on_bits(v: &[F128], offset: usize, width: usize, op: impl Fn(&[F128]) -> Vec<F128>) -> Vec<F128> {
    let mut out = vec![F128::ZERO; v.len()];
    let size = 1usize << width;
    let stride = 1usize << offset;
    let tails = v.len() >> (offset + width);
    let mut local = vec![F128::ZERO; size];
    for t in 0..tails {
        let base = t << (offset + width);
        for low in 0..stride {
            for (k, slot) in local.iter_mut().enumerate() {
                *slot = v[base + low + (k << offset)];
            }
            for (k, x) in op(&local).into_iter().enumerate() {
                out[base + low + (k << offset)] = x;
            }
        }
    }
    out
}

impl<'a> Node<'a> {
    /// Resolve the node `id` of `a` over these groups. The loader has
    /// checked it.
    pub(crate) fn resolve(a: &'a Artifact<'a>, id: u32, rows: &[u32], cols: &[u32]) -> Self {
        let rec = a.nodes[id as usize];
        let (r, c) = (rows.iter().sum::<u32>() as usize, cols.iter().sum::<u32>() as usize);
        let us = |start: u32, len: u32| &a.u32s[start as usize..(start + len) as usize];
        let kind = match rec.kind {
            node_kind::ID => Kind::Id,
            node_kind::OUTER => Kind::Outer { rows: Set(us(rec.a, rec.b * 2)), cols: Set(us(rec.c, rec.d * 2)) },
            node_kind::RUN_LIST => Kind::RunList(us(rec.a, rec.b * 3)),
            node_kind::ROT => {
                let block = rec.a;
                let offset: usize = rows[..block as usize].iter().map(|&w| w as usize).sum();
                let width = rows[block as usize] as usize;
                let axis = RotAxis { offset, width, total: r };
                let amounts = if rec.flags & node_flags::TABLE != 0 { Amounts::Table(us(rec.b, 1u32 << (r - width))) } else { Amounts::Constant(rec.b) };
                Kind::Rot { block, axis, amounts }
            }
            node_kind::CSR => {
                let dense_rows = rec.flags & node_flags::DENSE_ROWS != 0;
                let row_words = if dense_rows { (1u32 << r) + 1 } else { 2 * rec.b + 1 };
                Kind::Csr(Csr {
                    rows: us(rec.a, row_words),
                    dense_rows,
                    n_rows: rec.b,
                    entries: us(rec.c, rec.d),
                    exceptions: us(rec.e, rec.f * 2),
                    consts: a.consts,
                })
            }
            node_kind::NTT => Kind::Ntt(AdditiveNtt::from_desc(&NttDesc { log_msg: rec.a, log_code: rec.b, domain: rec.c }, id).expect("validated")),
            node_kind::PHI => Kind::Phi,
            node_kind::UNTWISTED_DUALS => Kind::UntwistedDuals,
            node_kind::KRON => {
                let (sr, sc) = (rec.c as usize, rec.d as usize);
                let lo = Box::new(Self::resolve(a, rec.b, &rows[..sr], &cols[..sc]));
                let hi = Box::new(Self::resolve(a, rec.a, &rows[sr..], &cols[sc..]));
                let (lo_row_bits, lo_col_bits) = (lo.r, lo.c);
                Kind::Kron { hi, lo, split_rows: rec.c, split_cols: rec.d, lo_row_bits, lo_col_bits }
            }
            node_kind::SUM => Kind::Sum(Box::new(Self::resolve(a, rec.a, rows, cols)), Box::new(Self::resolve(a, rec.b, rows, cols))),
            node_kind::RELABEL => {
                let (s, l) = (rec.c as usize, rec.d as usize);
                let group = &rows[s..s + l];
                let perm = Box::new(Self::resolve(a, rec.a, group, group));
                let body = Box::new(Self::resolve(a, rec.b, rows, cols));
                let offset = rows[..s].iter().map(|&w| w as usize).sum();
                let width = group.iter().map(|&w| w as usize).sum();
                Kind::Relabel { perm, body, group_start: rec.c, group_len: rec.d, offset, width }
            }
            node_kind::FROB => Kind::Frob(Box::new(Self::resolve(a, rec.a, rows, cols)), OnceLock::new()),
            node_kind::AFFINE => Kind::Affine(Box::new(AffineNode::new(match rec.flags {
                node_flags::PAIR => {
                    let (x, y) = decode_pair(us(rec.a, 2 + 5 * rec.b), r, c);
                    Affine::Pair(x, y)
                }
                _ => Affine::Map(decode_map(us(rec.a, 1 + 4 * rec.b), r)),
            }))),
            _ => unreachable!("validated"),
        };
        Self { rows: rows.to_vec(), cols: cols.to_vec(), r, c, kind }
    }

    /// The body flat, for a composite whose rows and columns both fit
    /// `2^16`; `None` for a terminal (already flat, or a generated map) and
    /// for a composite too large to hold.
    pub(crate) fn lower(&self) -> Option<Flat> {
        const WIDEST: usize = 16;
        if !matches!(self.kind, Kind::Kron { .. } | Kind::Sum(..) | Kind::Relabel { .. }) || self.r > WIDEST || self.c > WIDEST {
            return None;
        }
        let mut by_row: Vec<Vec<(u32, F128)>> = vec![Vec::new(); 1usize << self.r];
        self.walk((0, 0), F128::ONE, &mut |r, c, v| by_row[r as usize].push((c as u32, v))).ok()?;
        let (mut ptr, mut cols, mut vals) = (vec![0u32], Vec::new(), Vec::new());
        for row in &mut by_row {
            row.sort_unstable_by_key(|e| e.0);
            let mut i = 0;
            while i < row.len() {
                let c = row[i].0;
                let mut v = F128::ZERO;
                while i < row.len() && row[i].0 == c {
                    v += row[i].1;
                    i += 1;
                }
                if v != F128::ZERO {
                    cols.push(c);
                    vals.push(v);
                }
            }
            ptr.push(cols.len() as u32);
        }
        if vals.iter().all(|&v| v == F128::ONE) {
            vals.clear();
        }
        Some(Flat { ptr, cols, vals })
    }

    /// The table a builtin is dense on, rows then columns, `w²` flat.
    fn builtin_table(&self) -> Option<(usize, &'static [F128])> {
        match self.kind {
            Kind::Phi => Some((morps_field::PACKING, crate::builtin::phi())),
            Kind::UntwistedDuals => Some((morps_field::PACKING, crate::builtin::untwisted_duals())),
            _ => None,
        }
    }

    /// Operation 1: `M·v`, `v` over the column group.
    ///
    /// Costs: `Id` a copy; `Outer` `|T| + |S|` additions; `RunList` `N` moves;
    /// `Rot` `2^r` moves; `Csr` `N` gathers and `n_exc` products; `Ntt` the
    /// forward butterfly `O(n·2^n)`; `Phi`/`UntwistedDuals` `w²`; `Kron`
    /// `2^{c_A}·cost_B + 2^{r_B}·cost_A`; `Sum` the children's; `Relabel` the
    /// body's plus `2^r` moves; `Frob` `O(128·N)` on the cells the child
    /// reads; `Affine` `N` moves over its box's cells.
    pub(crate) fn apply(&self, v: &[F128]) -> Vec<F128> {
        debug_assert_eq!(v.len(), 1usize << self.c);
        match &self.kind {
            Kind::Id => v.to_vec(),
            Kind::Outer { rows, cols } => rows.indicator(self.r, cols.sum(v)),
            Kind::RunList(runs) => {
                let mut out = vec![F128::ZERO; 1usize << self.r];
                for run in runs.as_chunks::<3>().0.iter() {
                    let (row0, n, col0) = (run[0] as usize, run[1] as usize, run[2] as usize);
                    out[row0..row0 + n].copy_from_slice(&v[col0..col0 + n]);
                }
                out
            }
            Kind::Rot { axis, amounts, .. } => {
                let mut out = vec![F128::ZERO; v.len()];
                let mask = (1u64 << axis.width) - 1;
                for i in 0..v.len() as u64 {
                    let s = rot_amount(amounts, axis, i);
                    let src = axis.with_z(i, (axis.z(i) + mask + 1 - s) & mask);
                    out[i as usize] = v[src as usize];
                }
                out
            }
            Kind::Csr(c) => {
                let mut out = vec![F128::ZERO; 1usize << self.r];
                c.walk(|r, col, val| out[r as usize] += val * v[col as usize]);
                out
            }
            Kind::Ntt(e) => e.apply(v),
            Kind::Phi | Kind::UntwistedDuals => {
                let (w, t) = self.builtin_table().expect("a builtin");
                t.chunks_exact(w).map(|row| row.iter().zip_eq(v).fold(F128::ZERO, |a, (&m, &x)| a + m * x)).collect()
            }
            Kind::Kron { hi, lo, lo_row_bits, lo_col_bits, .. } => kron_lines(v, (hi.c, hi.r), (*lo_col_bits, *lo_row_bits), |x| lo.apply(x), |x| hi.apply(x)),
            Kind::Sum(a, b) => {
                let mut out = a.apply(v);
                for (o, x) in out.iter_mut().zip_eq(b.apply(v)) {
                    *o += x;
                }
                out
            }
            Kind::Relabel { perm, body, offset, width, .. } => apply_on_bits(&body.apply(v), *offset, *width, |x| perm.apply(x)),
            Kind::Frob(child, cells) => {
                let powers = self.frob_powers_of_slots(child, cells, v);
                child.apply(&powers)
            }
            Kind::Affine(n) => {
                let mut out = vec![F128::ZERO; 1usize << self.r];
                for (row, col) in n.map.entries() {
                    out[row as usize] += v[col as usize];
                }
                out
            }
        }
    }

    /// Operation 2: `Mᵀ·w`, `w` over the row group. The mirror of
    /// [`Self::apply`] at the same cost but for `Ntt`, `O(k·2^n)`
    /// ([`AdditiveNtt::transpose_mult`]), `Frob` the child's transpose then a
    /// `w²` per cell the child wrote.
    pub(crate) fn apply_transpose(&self, w: &[F128]) -> Vec<F128> {
        debug_assert_eq!(w.len(), 1usize << self.r);
        match &self.kind {
            Kind::Id => w.to_vec(),
            Kind::Outer { rows, cols } => cols.indicator(self.c, rows.sum(w)),
            Kind::RunList(runs) => {
                let mut out = vec![F128::ZERO; 1usize << self.c];
                for run in runs.as_chunks::<3>().0.iter() {
                    let (row0, n, col0) = (run[0] as usize, run[1] as usize, run[2] as usize);
                    for (o, &x) in out[col0..col0 + n].iter_mut().zip_eq(&w[row0..row0 + n]) {
                        *o += x;
                    }
                }
                out
            }
            Kind::Rot { axis, amounts, .. } => {
                let mut out = vec![F128::ZERO; w.len()];
                let mask = (1u64 << axis.width) - 1;
                for i in 0..w.len() as u64 {
                    let s = rot_amount(amounts, axis, i);
                    let dst = axis.with_z(i, (axis.z(i) + mask + 1 - s) & mask);
                    out[dst as usize] += w[i as usize];
                }
                out
            }
            Kind::Csr(c) => {
                let mut out = vec![F128::ZERO; 1usize << self.c];
                c.walk(|r, col, val| out[col as usize] += val * w[r as usize]);
                out
            }
            Kind::Ntt(e) => e.transpose_mult(w),
            Kind::Phi | Kind::UntwistedDuals => {
                let (n, t) = self.builtin_table().expect("a builtin");
                let mut out = vec![F128::ZERO; n];
                for (row, &x) in t.chunks_exact(n).zip_eq(w) {
                    for (o, &m) in out.iter_mut().zip_eq(row) {
                        *o += m * x;
                    }
                }
                out
            }
            Kind::Kron { hi, lo, lo_row_bits, lo_col_bits, .. } => {
                kron_lines(w, (hi.r, hi.c), (*lo_row_bits, *lo_col_bits), |x| lo.apply_transpose(x), |x| hi.apply_transpose(x))
            }
            Kind::Sum(a, b) => {
                let mut out = a.apply_transpose(w);
                for (o, x) in out.iter_mut().zip_eq(b.apply_transpose(w)) {
                    *o += x;
                }
                out
            }
            Kind::Relabel { perm, body, offset, width, .. } => body.apply_transpose(&apply_on_bits(w, *offset, *width, |x| perm.apply_transpose(x))),
            Kind::Frob(child, _) => spread_powers(&child.apply_transpose(w)),
            Kind::Affine(n) => {
                let mut out = vec![F128::ZERO; 1usize << self.c];
                for (row, col) in n.map.entries() {
                    out[col as usize] += w[row as usize];
                }
                out
            }
        }
    }

    /// Operation 3: `Mᵀ·F`, `F` over the row group as factors, the result
    /// over the column group. Factors over blocks the node does not touch
    /// pass through.
    ///
    /// Costs: `Id` the factors unchanged; `Outer` `O(Σ 2^factor + ranges)` for
    /// the scalar, `2^c` for the output; `RunList` and `Csr` `N` lookups and
    /// `2^c` for the output; `Rot` `2^w` for a constant amount on an isolated
    /// factor, `2^r` otherwise; `Ntt` `O(2^k·k·n)` on an all-eq input,
    /// otherwise the transpose; `Phi`/`UntwistedDuals` `w²`; `Kron` the
    /// children's when no factor straddles the split, otherwise a merge;
    /// `Sum` a merge of both results; `Relabel` `P`'s then the body's;
    /// `Frob` as [`Self::apply_transpose`]; `Affine` `N` lookups and `2^c`.
    pub(crate) fn transpose_factored(&self, f: &[Factor]) -> Vec<Factor> {
        match &self.kind {
            Kind::Id => f.to_vec(),
            Kind::Outer { rows, cols } => {
                vec![Factor::Table { blocks: self.cols.len(), table: cols.indicator(self.c, sum_ranges(f, rows.0)) }]
            }
            Kind::RunList(runs) => self.runs_transpose_factored(runs, f),
            Kind::Rot { block, axis, amounts: Amounts::Constant(s) } => {
                // Isolated on its own factor: rotate that table.
                match split_at_block(f, *block as usize)
                    .and_then(|(below, rest)| split_at_block(rest, 1).filter(|(mid, _)| mid.len() == 1).map(|(mid, above)| (below, &mid[0], above)))
                {
                    Some((below, mid, above)) => {
                        let t = mid.table();
                        let (mask, s) = ((1usize << axis.width) - 1, *s as usize);
                        // (Rot^T F)[y] = F[y + s].
                        let table: Vec<F128> = (0..=mask).map(|y| t[(y + s) & mask]).collect();
                        below.iter().cloned().chain(std::iter::once(Factor::Table { blocks: 1, table })).chain(above.iter().cloned()).collect()
                    }
                    None => vec![Factor::Table { blocks: self.cols.len(), table: self.apply_transpose(&merge(f)) }],
                }
            }
            Kind::Affine(n) => {
                let at = Lookup::new(f);
                let mut out = vec![F128::ZERO; 1usize << self.c];
                for (row, col) in n.map.entries() {
                    out[col as usize] += at.at(row);
                }
                vec![Factor::Table { blocks: self.cols.len(), table: out }]
            }
            Kind::Csr(c) => {
                let at = Lookup::new(f);
                let mut out = vec![F128::ZERO; 1usize << self.c];
                let (mut row, mut w) = (u64::MAX, F128::ZERO);
                c.walk(|r, col, val| {
                    if r != row {
                        (row, w) = (r, at.at(r));
                    }
                    out[col as usize] += val * w;
                });
                vec![Factor::Table { blocks: self.cols.len(), table: out }]
            }
            Kind::Ntt(e) => {
                let table = match all_eq_point(f) {
                    Some(point) => e.left_mult(&point),
                    None => e.transpose_mult(&merge(f)),
                };
                vec![Factor::Table { blocks: self.cols.len(), table }]
            }
            Kind::Kron { hi, lo, split_rows, split_cols, .. } => match split_at_block(f, *split_rows as usize) {
                Some((below, above)) => {
                    let mut out = lo.transpose_factored(below);
                    debug_assert_eq!(out.iter().map(Factor::blocks).sum::<usize>(), *split_cols as usize);
                    out.extend(hi.transpose_factored(above));
                    out
                }
                None => vec![Factor::Table { blocks: self.cols.len(), table: self.apply_transpose(&merge(f)) }],
            },
            Kind::Sum(a, b) => {
                // A product of sums is not a sum of products: the two results
                // add only as tables.
                let mut table = merge(&a.transpose_factored(f));
                for (o, x) in table.iter_mut().zip_eq(merge(&b.transpose_factored(f))) {
                    *o += x;
                }
                vec![Factor::Table { blocks: self.cols.len(), table }]
            }
            Kind::Relabel { perm, body, group_start, group_len, offset, width } => {
                match split_at_block(f, *group_start as usize)
                    .and_then(|(below, rest)| split_at_block(rest, *group_len as usize).map(|(mid, above)| (below, mid, above)))
                {
                    Some((below, mid, above)) => {
                        let mut input = below.to_vec();
                        input.extend(perm.transpose_factored(mid));
                        input.extend_from_slice(above);
                        body.transpose_factored(&input)
                    }
                    None => {
                        let dense = apply_on_bits(&merge(f), *offset, *width, |x| perm.apply_transpose(x));
                        vec![Factor::Table { blocks: self.cols.len(), table: body.apply_transpose(&dense) }]
                    }
                }
            }
            Kind::Phi | Kind::UntwistedDuals | Kind::Rot { .. } | Kind::Frob(..) => {
                vec![Factor::Table { blocks: self.cols.len(), table: self.apply_transpose(&merge(f)) }]
            }
        }
    }

    /// [`Self::transpose_factored`] of a run list over this node's groups:
    /// a `RunList`'s own runs, or the runs [`Self::lower_runs`] gave an
    /// all-`Affine` body ([`crate::Matrix`]).
    pub(crate) fn runs_transpose_factored(&self, runs: &[u32], f: &[Factor]) -> Vec<Factor> {
        let at = Lookup::new(f);
        let mut out = vec![F128::ZERO; 1usize << self.c];
        for run in runs.as_chunks::<3>().0.iter() {
            let (row0, n, col0) = (run[0] as u64, run[1] as usize, run[2] as usize);
            for (i, o) in out[col0..col0 + n].iter_mut().enumerate() {
                *o += at.at(row0 + i as u64);
            }
        }
        vec![Factor::Table { blocks: self.cols.len(), table: out }]
    }

    /// **An all-`Affine` body as its maximal runs**: an `Affine` node or a
    /// `Sum` of them whose rows carry at most one entry each (a run list's
    /// shape), as `RunList` words `(row0, n, col0)*` ascending by row, every
    /// run maximal. `None` for any other body, for one with a row hit twice
    /// (a `Sum`'s entries add, so its cells are not then a run list's), and
    /// for groups past the `u32` words a run list holds. A speed decision,
    /// never a semantic one: the runs are the body's entries. `O(N log N)`
    /// and `16·N` bytes while it runs, `N ≤ 2^r` checked before any is
    /// walked.
    pub(crate) fn lower_runs(&self) -> Option<Vec<u32>> {
        if self.r > 32 || self.c > 32 || self.affine_cells()? > 1u64 << self.r {
            return None;
        }
        let mut cells: Vec<(u64, u64)> = Vec::new();
        self.walk((0, 0), F128::ONE, &mut |r, c, _| cells.push((r, c))).ok()?;
        cells.sort_unstable();
        let mut runs: Vec<[u64; 3]> = Vec::new();
        for (i, j) in cells {
            match runs.last_mut() {
                Some(run) if run[0] + run[1] > i => return None,
                Some(run) if run[0] + run[1] == i && run[2] + run[1] == j => run[1] += 1,
                _ => runs.push([i, 1, j]),
            }
        }
        runs.into_iter().flatten().map(|w| u32::try_from(w).ok()).collect()
    }

    /// The entries of an `Affine` node or a `Sum` of them, counted from the
    /// fields; `None` for any other node.
    fn affine_cells(&self) -> Option<u64> {
        let count = |m: &crate::affine::AffineMap| m.fields.iter().try_fold(1u64, |n, f| n.checked_mul(f.count() as u64));
        match &self.kind {
            Kind::Affine(n) => match &n.map {
                Affine::Map(m) | Affine::Pair(m, _) => count(m),
            },
            Kind::Sum(a, b) => a.affine_cells()?.checked_add(b.affine_cells()?),
            _ => None,
        }
    }

    /// Operation 4: `M̃(x, y)`.
    ///
    /// Costs: `Id` `r − 1`; `Outer` two prefix sums per range; `RunList`
    /// `O(runs·(r+c))` when every run is aligned, `3N` otherwise; `Rot`
    /// `O(w)` constant, `2^{r−w}·O(w)` table; `Csr` `N` lookups, `n_exc`
    /// products, `2R`; `Ntt` `O(2^k·k·n)`; `Phi`/`UntwistedDuals` `w² + 2w`;
    /// `Kron` the two costs plus one; `Sum` the sum; `Relabel` the factored
    /// default; `Frob` `O(N) + 2^14`; `Affine` its walk's
    /// transition table (`crate::affine::Table`), built once.
    pub(crate) fn mle(&self, x: &[F128], y: &[F128]) -> F128 {
        debug_assert_eq!((x.len(), y.len()), (self.r, self.c));
        match &self.kind {
            Kind::Id => eq_points(x, y),
            Kind::Outer { rows, cols } => eq_ranges(x, rows.0) * eq_ranges(y, cols.0),
            Kind::RunList(runs) => {
                let aligned = |run: &[u32; 3]| run[1].is_power_of_two() && run[0].is_multiple_of(run[1]) && run[2].is_multiple_of(run[1]);
                if runs.as_chunks::<3>().0.iter().all(aligned) {
                    return runs.as_chunks::<3>().0.iter().fold(F128::ZERO, |acc, run| {
                        let m = run[1].trailing_zeros() as usize;
                        let hi = |p: &[F128], base: u32| {
                            let base = (base as u64) >> m;
                            p[m..].iter().enumerate().fold(F128::ONE, |a, (k, &q)| a * eq_bit(q, (base >> k) & 1 == 1))
                        };
                        acc + hi(x, run[0]) * hi(y, run[2]) * eq_points(&x[..m], &y[..m])
                    });
                }
                let (rows, cols) = (SplitEq::new(x), SplitEq::new(y));
                runs.as_chunks::<3>()
                    .0
                    .iter()
                    .fold(F128::ZERO, |acc, run| (0..run[1] as usize).fold(acc, |a, i| a + rows.at(run[0] as usize + i) * cols.at(run[2] as usize + i)))
            }
            Kind::Rot { axis, amounts, .. } => {
                let (o, w) = (axis.offset, axis.width);
                let split = |p: &'_ [F128]| -> (Vec<F128>, Vec<F128>) { (p[o..o + w].to_vec(), p[..o].iter().chain(&p[o + w..]).copied().collect()) };
                let ((xb, xt), (yb, yt)) = (split(x), split(y));
                match amounts {
                    Amounts::Constant(s) => rot_mle(&xb, &yb, *s as u64) * eq_points(&xt, &yt),
                    Amounts::Table(t) => {
                        let (ex, ey) = (eq_table(&xt), eq_table(&yt));
                        t.iter().zip_eq(ex.iter().zip_eq(&ey)).fold(F128::ZERO, |acc, (&s, (&a, &b))| acc + a * b * rot_mle(&xb, &yb, s as u64))
                    }
                }
            }
            Kind::Csr(c) => {
                let cols = SplitEq::new(y);
                csr_weighted(c, x, |col| cols.at(col as usize))
            }
            Kind::Ntt(e) => e.mle_eval(x, y),
            Kind::Phi | Kind::UntwistedDuals => {
                let (n, t) = self.builtin_table().expect("a builtin");
                let (ex, ey) = (eq_table(x), eq_table(y));
                t.chunks_exact(n).zip_eq(ex).fold(F128::ZERO, |acc, (row, a)| acc + a * row.iter().zip_eq(&ey).fold(F128::ZERO, |s, (&m, &b)| s + m * b))
            }
            Kind::Kron { hi, lo, lo_row_bits, lo_col_bits, .. } => {
                lo.mle(&x[..*lo_row_bits], &y[..*lo_col_bits]) * hi.mle(&x[*lo_row_bits..], &y[*lo_col_bits..])
            }
            Kind::Sum(a, b) => a.mle(x, y) + b.mle(x, y),
            Kind::Relabel { .. } => {
                let f = crate::factored::Factored::eq(x, &self.rows);
                dot_eq(&self.transpose_factored(&f.0), y)
            }
            Kind::Frob(child, _) => self.frob_mle(child, x, y),
            Kind::Affine(n) => n.mle_in(&Native, x, y),
        }
    }

    /// Operation 5: one entry, the reference the others are checked against.
    /// `Outer`, `RunList`, `Csr`: a search or two; `Ntt`: the table formula;
    /// `Kron`: the product; `Sum`: the sum; `Relabel`: `B[π⁻¹(i), j]`;
    /// `Frob`: 128 of the child's.
    pub(crate) fn entry(&self, i: u64, j: u64) -> F128 {
        match &self.kind {
            Kind::Id => {
                if i == j {
                    F128::ONE
                } else {
                    F128::ZERO
                }
            }
            Kind::Outer { rows, cols } => {
                if rows.contains(i) && cols.contains(j) {
                    F128::ONE
                } else {
                    F128::ZERO
                }
            }
            Kind::RunList(runs) => match run_of(runs, i) {
                Some(col) if col == j => F128::ONE,
                _ => F128::ZERO,
            },
            Kind::Rot { axis, amounts, .. } => {
                let mask = (1u64 << axis.width) - 1;
                let s = rot_amount(amounts, axis, i);
                let want = axis.with_z(i, (axis.z(i) + mask + 1 - s) & mask);
                if want == j { F128::ONE } else { F128::ZERO }
            }
            Kind::Csr(c) => c.entry(i, j),
            Kind::Ntt(e) => e.entry(i, j),
            Kind::Phi | Kind::UntwistedDuals => {
                let (n, t) = self.builtin_table().expect("a builtin");
                t[i as usize * n + j as usize]
            }
            Kind::Kron { hi, lo, lo_row_bits, lo_col_bits, .. } => {
                let (ml, mc) = ((1u64 << lo_row_bits) - 1, (1u64 << lo_col_bits) - 1);
                lo.entry(i & ml, j & mc) * hi.entry(i >> lo_row_bits, j >> lo_col_bits)
            }
            Kind::Sum(a, b) => a.entry(i, j) + b.entry(i, j),
            Kind::Relabel { perm, body, offset, width, .. } => {
                let mask = (1u64 << width) - 1;
                let sub = (i >> offset) & mask;
                let base = i & !(mask << offset);
                match perm_source(perm, sub) {
                    Some(k) => body.entry(base | (k << offset), j),
                    None => F128::ZERO,
                }
            }
            Kind::Frob(child, _) => {
                let (cell, slot) = (j >> 7, (j & 127) as usize);
                let t = crate::builtin::phi();
                (0..128u64).fold(F128::ZERO, |acc, k| {
                    let m = child.entry(i, (cell << 7) | k);
                    if m == F128::ZERO { acc } else { acc + m * t[k as usize * 128 + slot] }
                })
            }
            Kind::Affine(n) => n.map.entry(i, j),
        }
    }

    /// [`crate::Matrix::mle_in`]'s body: `Affine` nodes and their `Sum`s,
    /// `None` for any other kind.
    pub(crate) fn affine_mle_in<R: Clone, O: crate::affine::Ops<R> + ?Sized>(&self, o: &O, x: &[R], y: &[R]) -> Option<R> {
        match &self.kind {
            Kind::Affine(n) => Some(n.mle_in(o, x, y)),
            Kind::Sum(a, b) => Some(o.add(&a.affine_mle_in(o, x, y)?, &b.affine_mle_in(o, x, y)?)),
            _ => None,
        }
    }

    /// The `Affine` nodes of an `Affine` node or a `Sum` of them, in body
    /// order ([`crate::matrix::AffineMle`], [`crate::stack::StackMle`]);
    /// `None` for any other kind.
    pub(crate) fn affine_nodes<'s>(&'s self, out: &mut Vec<&'s AffineNode>) -> Option<()> {
        match &self.kind {
            Kind::Affine(n) => out.push(n),
            Kind::Sum(a, b) => {
                a.affine_nodes(out)?;
                b.affine_nodes(out)?;
            }
            _ => return None,
        }
        Some(())
    }

    /// One local entry at a time, for bodies that store them: every entry as
    /// `f(row, col, scale · value)`; a child walked inside a closure takes a
    /// `dyn` sink, so the instances stay finite. `Err(true)` for a builtin,
    /// `Err(false)` for a derived matrix.
    pub(crate) fn walk<F: FnMut(u64, u64, F128) + ?Sized>(&self, base: (u64, u64), scale: F128, f: &mut F) -> Result<(), bool> {
        match &self.kind {
            Kind::Id => {
                for i in 0..1u64 << self.r {
                    f(base.0 + i, base.1 + i, scale);
                }
            }
            Kind::Outer { rows, cols } => {
                for i in rows.0.as_chunks::<2>().0.iter().flat_map(|r| r[0] as u64..r[1] as u64) {
                    for j in cols.0.as_chunks::<2>().0.iter().flat_map(|c| c[0] as u64..c[1] as u64) {
                        f(base.0 + i, base.1 + j, scale);
                    }
                }
            }
            Kind::RunList(runs) => {
                for run in runs.as_chunks::<3>().0.iter() {
                    for i in 0..run[1] as u64 {
                        f(base.0 + run[0] as u64 + i, base.1 + run[2] as u64 + i, scale);
                    }
                }
            }
            Kind::Rot { axis, amounts, .. } => {
                let mask = (1u64 << axis.width) - 1;
                for i in 0..1u64 << axis.total {
                    let s = rot_amount(amounts, axis, i);
                    f(base.0 + i, base.1 + axis.with_z(i, (axis.z(i) + mask + 1 - s) & mask), scale);
                }
            }
            Kind::Csr(c) => c.walk(|r, col, v| f(base.0 + r, base.1 + col, scale * v)),
            Kind::Affine(n) => {
                for (r, c) in n.map.entries() {
                    f(base.0 + r, base.1 + c, scale);
                }
            }
            Kind::Ntt(_) | Kind::Phi | Kind::UntwistedDuals => return Err(true),
            Kind::Frob(..) => return Err(false),
            Kind::Kron { hi, lo, lo_row_bits, lo_col_bits, .. } => {
                let mut lo_walk = Ok(());
                hi.walk::<dyn FnMut(u64, u64, F128)>((0, 0), scale, &mut |r, c, v| {
                    lo_walk = lo_walk.and_then(|()| lo.walk((base.0 + (r << lo_row_bits), base.1 + (c << lo_col_bits)), v, f))
                })?;
                lo_walk?;
            }
            Kind::Sum(a, b) => {
                a.walk(base, scale, f)?;
                b.walk(base, scale, f)?;
            }
            Kind::Relabel { perm, body, offset, width, .. } => {
                let mut by_row: Vec<Vec<(u64, F128)>> = vec![Vec::new(); 1usize << self.r];
                body.walk::<dyn FnMut(u64, u64, F128)>((0, 0), scale, &mut |r, c, v| by_row[r as usize].push((c, v)))?;
                let mask = (1u64 << width) - 1;
                for i in 0..1u64 << self.r {
                    let held = i & !(mask << offset);
                    if let Some(k) = perm_source(perm, (i >> offset) & mask) {
                        for &(c, v) in &by_row[(held | (k << offset)) as usize] {
                            f(base.0 + i, base.1 + c, v);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// The expression, one node per clause, for `cart show`.
    pub(crate) fn describe(&self) -> String {
        match &self.kind {
            Kind::Id => "Id".into(),
            Kind::Outer { rows, cols } => format!("Outer({} ranges, {} ranges)", rows.0.len() / 2, cols.0.len() / 2),
            Kind::RunList(runs) => format!("RunList({} runs)", runs.len() / 3),
            Kind::Rot { block, amounts: Amounts::Constant(s), .. } => format!("Rot(block {block}, {s})"),
            Kind::Rot { block, amounts: Amounts::Table(t), .. } => format!("Rot(block {block}, table of {})", t.len()),
            Kind::Csr(c) => format!("Csr({} rows, {} entries, {} exceptions)", c.n_rows, c.entries.len(), c.exceptions.len() / 2),
            Kind::Ntt(e) => {
                let d = e.desc();
                format!("Ntt(log_msg {}, log_code {}, domain {})", d.log_msg, d.log_code, d.domain)
            }
            Kind::Phi => "Phi".to_string(),
            Kind::UntwistedDuals => "UntwistedDuals".to_string(),
            Kind::Kron { hi, lo, .. } => format!("Kron({}, {})", hi.describe(), lo.describe()),
            Kind::Sum(a, b) => format!("Sum({}, {})", a.describe(), b.describe()),
            Kind::Relabel { perm, body, .. } => format!("Relabel({}, {})", perm.describe(), body.describe()),
            Kind::Frob(child, _) => format!("Frob({})", child.describe()),
            Kind::Affine(n) => match &n.map {
                Affine::Map(m) => format!("Affine::Map({} fields)", m.fields.len()),
                Affine::Pair(a, _) => format!("Affine::Pair({} fields)", a.fields.len()),
            },
        }
    }

    /// `(I ⊗ Φ)·v`, over the cells the child reads (every cell for a child
    /// that is not sparse): the powers `Frob`'s child reads.
    fn frob_powers_of_slots(&self, child: &Node<'_>, cells: &OnceLock<Vec<u32>>, v: &[F128]) -> Vec<F128> {
        let t = crate::builtin::phi();
        let mut out = vec![F128::ZERO; v.len()];
        let mut phi_cell = |cell: usize| {
            let slots = &v[cell * 128..(cell + 1) * 128];
            let dst = &mut out[cell * 128..(cell + 1) * 128];
            for (k, slot) in dst.iter_mut().enumerate() {
                *slot = t[k * 128..(k + 1) * 128].iter().zip_eq(slots).fold(F128::ZERO, |a, (&m, &s)| a + m * s);
            }
        };
        match &child.kind {
            Kind::Csr(c) => {
                let read = cells.get_or_init(|| {
                    let mut out: Vec<u32> = c.entries.iter().map(|&col| col >> 7).collect();
                    out.sort_unstable();
                    out.dedup();
                    out
                });
                for &cell in read {
                    phi_cell(cell as usize);
                }
            }
            _ => {
                for cell in 0..v.len() >> 7 {
                    phi_cell(cell);
                }
            }
        }
        out
    }

    /// `Frob`'s MLE: one pass over a sparse child with the weight
    /// `eq(c)·(Φ·eq(s))_k` on column `128c + k`, or the dense contraction.
    fn frob_mle(&self, child: &Node<'_>, x: &[F128], y: &[F128]) -> F128 {
        let (s, c) = y.split_at(7);
        let t = crate::builtin::phi();
        let es = eq_table(s);
        let powers: Vec<F128> = t.as_chunks::<128>().0.iter().map(|row| row.iter().zip_eq(&es).fold(F128::ZERO, |a, (&m, &e)| a + m * e)).collect();
        if let Kind::Csr(csr) = &child.kind {
            let cells = SplitEq::new(c);
            return csr_weighted(csr, x, |col| cells.at((col >> 7) as usize) * powers[(col & 127) as usize]);
        }
        let left = child.apply_transpose(&eq_table(x));
        let cells = eq_table(c);
        left.as_chunks::<128>()
            .0
            .iter()
            .zip_eq(&cells)
            .fold(F128::ZERO, |acc, (ks, &ec)| acc + ec * ks.iter().zip_eq(&powers).fold(F128::ZERO, |a, (&m, &p)| a + m * p))
    }
}

/// `(I ⊗ Φᵀ)·y`: a vector over `(k, c)` spread to `(u, c)`, skipping zero
/// powers.
fn spread_powers(y: &[F128]) -> Vec<F128> {
    let t = crate::builtin::phi();
    let mut out = vec![F128::ZERO; y.len()];
    for (cell, ys) in y.as_chunks::<128>().0.iter().enumerate() {
        if ys.iter().all(|&v| v == F128::ZERO) {
            continue;
        }
        let dst = &mut out[cell * 128..(cell + 1) * 128];
        for (k, &v) in ys.iter().enumerate() {
            if v != F128::ZERO {
                for (o, &m) in dst.iter_mut().zip_eq(&t[k * 128..(k + 1) * 128]) {
                    *o += v * m;
                }
            }
        }
    }
    out
}

/// One amount: the constant's, or the table's at the other blocks' index.
#[inline]
fn rot_amount(amounts: &Amounts<'_>, axis: &RotAxis, i: u64) -> u64 {
    match amounts {
        Amounts::Constant(s) => *s as u64,
        Amounts::Table(t) => t[axis.other(i) as usize] as u64,
    }
}

/// The column run-list row `i` reads, or `None` for a zero row.
fn run_of(runs: &[u32], i: u64) -> Option<u64> {
    let runs = runs.as_chunks::<3>().0;
    let k = runs.partition_point(|r| r[0] as u64 <= i);
    (k > 0)
        .then(|| {
            let r = &runs[k - 1];
            (i < r[0] as u64 + r[1] as u64).then(|| r[2] as u64 + i - r[0] as u64)
        })
        .flatten()
}

/// The source row `P` reads at row `sub`: the permutation-like node's one
/// entry on that row.
fn perm_source(perm: &Node<'_>, sub: u64) -> Option<u64> {
    match &perm.kind {
        Kind::RunList(runs) => run_of(runs, sub),
        Kind::Rot { axis, amounts, .. } => {
            let mask = (1u64 << axis.width) - 1;
            let s = rot_amount(amounts, axis, sub);
            Some(axis.with_z(sub, (axis.z(sub) + mask + 1 - s) & mask))
        }
        _ => unreachable!("validated: a permutation-like node"),
    }
}

/// `Some(point)` when every factor is an [`Factor::Eq`].
fn all_eq_point(f: &[Factor]) -> Option<Vec<F128>> {
    let mut out = Vec::new();
    for x in f {
        match x {
            Factor::Eq { point, .. } => out.extend_from_slice(point),
            Factor::Table { .. } => return None,
        }
    }
    Some(out)
}

/// `op_hi ⊗ op_lo` on `v`: `op_lo` along the low index of each high slice,
/// then `op_hi` along the high index of each low line. `hi` and `lo` are
/// `(in, out)` widths in bits.
fn kron_lines(
    v: &[F128],
    (hi_in, hi_out): (usize, usize),
    (lo_in, lo_out): (usize, usize),
    op_lo: impl Fn(&[F128]) -> Vec<F128>,
    op_hi: impl Fn(&[F128]) -> Vec<F128>,
) -> Vec<F128> {
    let mut mid = vec![F128::ZERO; 1usize << (hi_in + lo_out)];
    for (slice, dst) in v.chunks_exact(1usize << lo_in).zip_eq(mid.chunks_exact_mut(1usize << lo_out)) {
        dst.copy_from_slice(&op_lo(slice));
    }
    let mut out = vec![F128::ZERO; 1usize << (hi_out + lo_out)];
    let mut line = vec![F128::ZERO; 1usize << hi_in];
    for low in 0..1usize << lo_out {
        for (h, slot) in line.iter_mut().enumerate() {
            *slot = mid[(h << lo_out) | low];
        }
        for (h, x) in op_hi(&line).into_iter().enumerate() {
            out[(h << lo_out) | low] = x;
        }
    }
    out
}

/// `Σ d·eq(x, r)·weight(c)` over a sparse body's entries, the row's weights
/// summed before its one `eq(x, r)`.
fn csr_weighted(c: &Csr<'_>, x: &[F128], weight: impl Fn(u64) -> F128) -> F128 {
    let rows = SplitEq::new(x);
    let (mut acc, mut row, mut row_acc) = (F128::ZERO, None, F128::ZERO);
    c.walk(|r, col, d| {
        if row != Some(r) {
            if let Some(prev) = row {
                acc += rows.at(prev as usize) * row_acc;
            }
            (row, row_acc) = (Some(r), F128::ZERO);
        }
        let wc = weight(col);
        row_acc += if d == F128::ONE { wc } else { d * wc };
    });
    if let Some(prev) = row {
        acc += rows.at(prev as usize) * row_acc;
    }
    acc
}
