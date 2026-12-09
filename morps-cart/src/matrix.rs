//! A matrix: its spaces, its replication, and its body
//! (`docs/cart-format.md` §5).
//!
//! The body is an expression (`crate::node`) that sees only its local
//! blocks; this module is the one place replication is read, splitting a
//! full index into its replicated and local halves by shift-and-mask (§4).
//! The instance walk gathers one local vector per instance, applies the body
//! and scatters the result (`Matrix::apply_reference`,
//! `Matrix::apply_transpose_reference`, feature `testing`). A run list on
//! the low blocks takes the slice path instead: the index is
//! `instance | (local << shift)` on each side, so a run is one slice of the
//! output. The choice is speed only, never semantics; `tests/slice_path.rs`
//! holds the two together.

use morps_field::{F128, ZipEq};
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::factored::{Factor, Factored};
use crate::format::read::Artifact;
use crate::format::types::*;
use crate::node::{Flat, Kind, Node};
use crate::ntt::AdditiveNtt;

/// One side of a matrix, split into the blocks replication names and the
/// blocks the body addresses.
///
/// Both lists carry `(bit offset in the full index, width)`. The replicated
/// list is in *replication* order, because that is the order the two sides
/// agree on; the local list is in block order.
#[derive(Clone, Debug)]
struct Axis {
    repl: Vec<(u32, u32)>,
    local: Vec<(u32, u32)>,
}

impl Axis {
    fn build(a: &Artifact<'_>, space: u32, replicated: &[u32]) -> Self {
        let blocks = a.space_blocks(space);
        let mut offset = 0u32;
        let mut offsets = Vec::with_capacity(blocks.len());
        for b in blocks {
            offsets.push(offset);
            offset += b.log_size;
        }
        // Replication order, not block order: the paired sides must agree.
        let repl = replicated.iter().map(|&k| (offsets[k as usize], blocks[k as usize].log_size)).collect();
        let local = (0..blocks.len() as u32).filter(|k| !replicated.contains(k)).map(|k| (offsets[k as usize], blocks[k as usize].log_size)).collect();
        Self { repl, local }
    }

    fn width(list: &[(u32, u32)]) -> u32 {
        list.iter().map(|(_, w)| *w).sum()
    }

    fn local_width(&self) -> u32 {
        Self::width(&self.local)
    }

    fn repl_width(&self) -> u32 {
        Self::width(&self.repl)
    }

    /// Scatter a packed instance coordinate and a packed local index into the
    /// full index they name.
    fn compose(&self, instance: u64, local: u64) -> u64 {
        let mut out = 0u64;
        let mut p = 0u32;
        for &(off, w) in &self.repl {
            let mask = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
            out |= ((instance >> p) & mask) << off;
            p += w;
        }
        let mut q = 0u32;
        for &(off, w) in &self.local {
            let mask = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
            out |= ((local >> q) & mask) << off;
            q += w;
        }
        out
    }

    /// The inverse of [`Axis::compose`]: `(instance, local)`.
    fn split(&self, full: u64) -> (u64, u64) {
        let (mut instance, mut local) = (0u64, 0u64);
        let mut p = 0u32;
        for &(off, w) in &self.repl {
            let mask = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
            instance |= ((full >> off) & mask) << p;
            p += w;
        }
        let mut q = 0u32;
        for &(off, w) in &self.local {
            let mask = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
            local |= ((full >> off) & mask) << q;
            q += w;
        }
        (instance, local)
    }

    /// `Some(shift)` exactly when [`Axis::compose`] is
    /// `instance | (local << shift)`: the replicated blocks are the low ones,
    /// taken in replication order, and the local blocks fill the rest.
    fn low_packed(&self) -> Option<u32> {
        let mut off = 0u32;
        for &(o, w) in &self.repl {
            if o != off {
                return None;
            }
            off += w;
        }
        let shift = off;
        for &(o, w) in &self.local {
            if o != off {
                return None;
            }
            off += w;
        }
        Some(shift)
    }
}

/// **One side's index bits** ([`Matrix::row_bits`], [`Matrix::col_bits`]):
/// each block as `(bit offset in the full index, width)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitLayout<'m> {
    /// The replicated blocks, in replication order: block `k` here pairs
    /// with block `k` of the other side's (§5.3).
    pub repl: &'m [(u32, u32)],
    /// The local blocks, in block order.
    pub local: &'m [(u32, u32)],
}

/// **One run of a `Kind::RunList` body**, in local indices: local row
/// `row0 + i`, for `i` in `0..n`, carries a one at local column `col0 + i`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    /// The first local row.
    pub row0: u64,
    /// How many local rows the run covers.
    pub n: u64,
    /// The local column of the first row.
    pub col0: u64,
}

/// **An all-`Affine` matrix's extension, owned** ([`Matrix::affine_mle`]):
/// what a prover hands on as a closed form after the file is dropped.
pub struct AffineMle {
    rows: Axis,
    cols: Axis,
    /// The row and column points' lengths.
    bits: (usize, usize),
    /// The nodes, in body order, their tables shared with the matrix's.
    nodes: Vec<crate::affine::AffineNode>,
    /// [`Self::mle`]'s last local point: the lincheck's claim rows and a
    /// prover's own run of its leaf read one point twice.
    last: std::sync::Mutex<LocalSum>,
}

impl AffineMle {
    /// `M̃(x, y)`, as [`Matrix::mle_at`]: the replication's `eq` times the
    /// nodes' tables evaluated and summed; the last local point's sum is
    /// kept, for the lincheck's claim rows and a prover's own run of its
    /// leaf, which read one point twice.
    ///
    /// # Panics
    ///
    /// If a point's length is not its side's width.
    pub fn mle(&self, x: &[F128], y: &[F128]) -> F128 {
        let [xi, xl, yi, yl] = self.split(x, y);
        // Taken out while it runs: a call beside it starts from none.
        let lock = || self.last.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let last = std::mem::take(&mut *lock());
        let sum = last.sum.filter(|_| last.x == xl && last.y == yl).unwrap_or_else(|| self.nodes.iter().fold(F128::ZERO, |s, a| s + a.table().eval(&xl, &yl)));
        *lock() = LocalSum { x: xl, y: yl, sum: Some(sum), ..Default::default() };
        crate::factored::eq_points(&xi, &yi) * sum
    }

    /// A point's replicated and local coordinates, the rows' then the
    /// columns'.
    fn split(&self, x: &[F128], y: &[F128]) -> [Vec<F128>; 4] {
        assert_eq!((x.len(), y.len()), self.bits, "AffineMle::mle: a point over each of the matrix's two spaces");
        [coords(x, &self.rows.repl), coords(x, &self.rows.local), coords(y, &self.cols.repl), coords(y, &self.cols.local)]
    }

    /// [`Self::mle`], each node's walk taken up from `last`, its walk at the
    /// point before, and `last` left at this point: a caller whose next
    /// point differs in a few coordinates (a rider's rounds) holds one and
    /// pays the steps between them (`docs/affine-walk.md` §2.10).
    ///
    /// # Panics
    ///
    /// As [`Self::mle`].
    pub fn mle_after(&self, last: &mut LocalSum, x: &[F128], y: &[F128]) -> F128 {
        let [xi, xl, yi, yl] = self.split(x, y);
        // The local coordinates that moved, side 1's above side 0's; every
        // one from no point.
        let mut changed: Vec<u8> = Vec::new();
        for (new, old, side) in [(&xl, &last.x, 0u8), (&yl, &last.y, 0x80)] {
            changed.extend((0..new.len()).filter(|&q| old.get(q) != Some(&new[q])).map(|q| side | q as u8));
        }
        let sum = match last.sum.filter(|_| changed.is_empty()) {
            Some(s) => s,
            None => {
                if last.held.is_empty() {
                    last.held = self.nodes.iter().map(|a| a.table().held()).collect();
                }
                let s = self.nodes.iter().zip_eq(&mut last.held).fold(F128::ZERO, |s, (a, h)| s + a.table().eval_after(h, &mut last.walk, &xl, &yl, &changed));
                (last.x, last.y, last.sum) = (xl, yl, Some(s));
                s
            }
        };
        crate::factored::eq_points(&xi, &yi) * sum
    }

    /// The nodes, in body order: the tables [`Self::mle`] evaluates.
    pub fn nodes(&self) -> &[crate::affine::AffineNode] {
        &self.nodes
    }
}

/// **The local point an [`AffineMle`] was last evaluated at**, its nodes'
/// sum there and their walks ([`AffineMle::mle_after`],
/// [`crate::affine::Held`]); none at first.
#[derive(Clone, Debug, Default)]
pub struct LocalSum {
    x: Vec<F128>,
    y: Vec<F128>,
    sum: Option<F128>,
    held: Vec<crate::affine::Held>,
    walk: crate::affine::Scratch,
}

/// A matrix resolved against its artifact.
pub struct Matrix<'a> {
    artifact: &'a Artifact<'a>,
    id: u32,
    rec: MatrixRec,
    rows: Axis,
    cols: Axis,
    root: Node<'a>,
    /// [`Node::lower`], built the first time an apply needs it.
    flat: std::sync::OnceLock<Option<Flat>>,
    /// [`Node::lower_runs`], built the first time an operation asks for the
    /// body's runs ([`Matrix::runs`]).
    lowered: std::sync::OnceLock<Option<Vec<u32>>>,
}

impl std::fmt::Debug for Matrix<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Matrix {{ id: {}, {} x {} }}", self.id, self.num_rows(), self.num_cols())
    }
}

/// The content hash (§8) of the matrix named `name` in the file `bytes`.
pub fn content_hash_of(bytes: &[u8], name: &str) -> Result<[u8; 32]> {
    let aligned = crate::AlignedBytes::from_slice(bytes);
    let a = Artifact::parse(&aligned)?;
    a.matrix_named(name).map(|m| m.content_hash())
}

impl<'a> Artifact<'a> {
    /// Resolve a matrix by name.
    pub fn matrix_named(&'a self, name: &str) -> Result<Matrix<'a>> {
        self.matrix(self.matrix_by_name(name).ok_or_else(|| Error::NoMatrix(name.to_string()))?)
    }

    /// Resolve a matrix by index.
    pub fn matrix(&'a self, id: u32) -> Result<Matrix<'a>> {
        let rec = *self.matrices.get(id as usize).ok_or(Error::OutOfRange { what: "matrix", id, bound: self.matrices.len() as u32 })?;
        let repls = &self.repls[rec.repl_start as usize..(rec.repl_start + rec.repl_len) as usize];
        let rrepl: Vec<u32> = repls.iter().map(|r| r.row_block).collect();
        let crepl: Vec<u32> = repls.iter().map(|r| r.col_block).collect();
        let (rows, cols) = (Axis::build(self, rec.row_space, &rrepl), Axis::build(self, rec.col_space, &crepl));
        let r_groups: Vec<u32> = rows.local.iter().map(|&(_, w)| w).collect();
        let c_groups: Vec<u32> = cols.local.iter().map(|&(_, w)| w).collect();
        let root = Node::resolve(self, rec.root, &r_groups, &c_groups);
        Ok(Matrix { artifact: self, id, rec, rows, cols, root, flat: std::sync::OnceLock::new(), lowered: std::sync::OnceLock::new() })
    }
}

impl<'a> Matrix<'a> {
    /// The matrix's index in the `MTRX` section.
    pub fn id(&self) -> u32 {
        self.id
    }

    /// The matrix's name (§3.3: for humans and for lookup, never semantics).
    pub fn name(&self) -> Result<&'a str> {
        self.artifact.strings.get(self.rec.name)
    }

    /// Rows of the full matrix: `2^width` of the row space.
    pub fn num_rows(&self) -> u64 {
        1u64 << self.artifact.space_width(self.rec.row_space)
    }

    /// Columns of the full matrix: `2^width` of the column space.
    pub fn num_cols(&self) -> u64 {
        1u64 << self.artifact.space_width(self.rec.col_space)
    }

    /// Rows of one instance — what the body describes.
    pub fn local_rows(&self) -> u64 {
        1u64 << self.rows.local_width()
    }

    /// Columns of one instance.
    pub fn local_cols(&self) -> u64 {
        1u64 << self.cols.local_width()
    }

    /// How many times the body repeats. Both sides agree by construction:
    /// §5.3 pairs blocks of equal width.
    pub fn instances(&self) -> u64 {
        1u64 << self.rows.repl_width()
    }

    /// The artifact this matrix was resolved against.
    pub(crate) fn artifact(&self) -> &'a Artifact<'a> {
        self.artifact
    }

    pub(crate) fn rec(&self) -> MatrixRec {
        self.rec
    }

    pub(crate) fn root(&self) -> &Node<'a> {
        &self.root
    }

    /// **One instance's body as its `Csr` arrays** (§5.2), when the body is
    /// a `Csr` and nothing replicates; `None` otherwise.
    pub fn csr(&self) -> Option<&crate::node::Csr<'a>> {
        match &self.root.kind {
            Kind::Csr(c) if self.instances() == 1 => Some(c),
            _ => None,
        }
    }

    /// This matrix's replication axes (§5.3).
    pub(crate) fn repls(&self) -> &'a [ReplRec] {
        &self.artifact.repls[self.rec.repl_start as usize..(self.rec.repl_start + self.rec.repl_len) as usize]
    }

    /// The NTT builtin, when this matrix's body is one.
    pub fn ntt(&self) -> Option<&AdditiveNtt> {
        match &self.root.kind {
            Kind::Ntt(e) => Some(e),
            _ => None,
        }
    }

    /// The body's expression, as text: what `cart show` prints.
    pub fn describe(&self) -> String {
        self.root.describe()
    }

    /// The runs of a run-list body, or of an all-`Affine` body lowered to
    /// its maximal runs, ascending by row; `None` for any other body.
    pub fn runs(&self) -> Option<Vec<Run>> {
        let runs = self.run_words()?;
        Some(runs.as_chunks::<3>().0.iter().map(|r| Run { row0: r[0] as u64, n: r[1] as u64, col0: r[2] as u64 }).collect())
    }

    /// **The body as run-list words**: a `RunList`'s own, or an `Affine`
    /// body's (an `Affine` node or a `Sum` of them, one entry a row at
    /// most) lowered once on first use and kept ([`Node::lower_runs`]). What
    /// the slice path and the factored transpose move; the MLE and the
    /// entry stay the node's own.
    fn run_words(&self) -> Option<&[u32]> {
        match &self.root.kind {
            Kind::RunList(runs) => Some(runs),
            _ => self.lowered.get_or_init(|| self.root.lower_runs()).as_deref(),
        }
    }

    /// **One instance's stored entries**, in local indices:
    /// `f(local_row, local_col, coeff)`, once per stored entry. Rows come
    /// ascending for a `Csr` or `RunList` body, and a `Sum`'s entries add.
    /// The format's walk of a body, handed out so a consumer can evaluate a
    /// form over the entries a body stores in `O(entries)`.
    ///
    /// # Errors
    ///
    /// [`Error::Generated`] for a builtin, whose entries are generated rather
    /// than stored, and [`Error::Derived`] for a Frobenius expansion, whose
    /// entries are its child's and `Φ`'s.
    pub fn walk_local(&self, mut f: impl FnMut(u64, u64, F128)) -> Result<()> {
        self.root
            .walk((0, 0), F128::ONE, &mut f)
            .map_err(|generated| if generated { Error::Generated { matrix: self.id } } else { Error::Derived { matrix: self.id } })
    }

    /// **Where the row index's bits sit** (§4, §5.3): the replicated
    /// blocks as `(bit offset in the full index, width)` in replication
    /// order — the order the two sides pair them in — then the local
    /// blocks in block order, local bit `0` the first local block's
    /// lowest. What a consumer of [`Matrix::walk_local`] needs to place a
    /// local index, or a point's coordinates, in the full one.
    pub fn row_bits(&self) -> BitLayout<'_> {
        BitLayout { repl: &self.rows.repl, local: &self.rows.local }
    }

    /// The column index's bits, as [`Matrix::row_bits`] gives the rows'.
    pub fn col_bits(&self) -> BitLayout<'_> {
        BitLayout { repl: &self.cols.repl, local: &self.cols.local }
    }

    /// `(unit, runs)` when the body is runs ([`Self::run_words`]) and
    /// replication is on the low blocks of both sides, the condition that
    /// turns a run into a slice.
    fn slice_path(&self) -> Option<(usize, &[u32])> {
        let runs = self.run_words()?;
        let (r, c) = (self.rows.low_packed()?, self.cols.low_packed()?);
        (r == c).then_some((1usize << r, runs))
    }

    /// `M · v`.
    ///
    /// Identical in every entry to the instance walk; the shapes it
    /// recognizes only decide how fast it gets there.
    ///
    /// # Errors
    ///
    /// [`Error::BadRange`] for a `v` of another length.
    pub fn apply(&self, v: &[F128]) -> Result<Vec<F128>> {
        self.check_len(v.len() as u64, self.num_cols(), "input vector length")?;
        let mut out = vec![F128::ZERO; self.num_rows() as usize];
        match self.slice_path() {
            Some((unit, runs)) => apply_runs(runs, unit, v, &mut out),
            None => self.apply_walk(v, &mut out),
        }
        Ok(out)
    }

    /// `rᵀ · M`, as a vector over the columns.
    ///
    /// # Errors
    ///
    /// [`Error::BadRange`] for a `r` of another length.
    pub fn apply_transpose(&self, r: &[F128]) -> Result<Vec<F128>> {
        self.check_len(r.len() as u64, self.num_rows(), "row vector length")?;
        let mut out = vec![F128::ZERO; self.num_cols() as usize];
        match self.slice_path() {
            Some((unit, runs)) => transpose_runs(runs, unit, r, &mut out),
            None => self.transpose_walk(r, &mut out),
        }
        Ok(out)
    }

    /// `M · v` by the instance walk alone, the slice path's differential.
    ///
    /// # Errors
    ///
    /// As [`Matrix::apply`].
    #[cfg(feature = "testing")]
    pub fn apply_reference(&self, v: &[F128]) -> Result<Vec<F128>> {
        self.check_len(v.len() as u64, self.num_cols(), "input vector length")?;
        let mut out = vec![F128::ZERO; self.num_rows() as usize];
        self.apply_walk(v, &mut out);
        Ok(out)
    }

    /// `rᵀ · M` by the instance walk alone, as [`Matrix::apply_reference`]
    /// is in the other direction.
    ///
    /// # Errors
    ///
    /// As [`Matrix::apply_transpose`].
    #[cfg(feature = "testing")]
    pub fn apply_transpose_reference(&self, r: &[F128]) -> Result<Vec<F128>> {
        self.check_len(r.len() as u64, self.num_rows(), "row vector length")?;
        let mut out = vec![F128::ZERO; self.num_cols() as usize];
        self.transpose_walk(r, &mut out);
        Ok(out)
    }

    fn flat(&self) -> Option<&Flat> {
        self.flat.get_or_init(|| self.root.lower()).as_ref()
    }

    /// The body over one instance, flat when lowered.
    fn local_apply(&self, v: &[F128]) -> Vec<F128> {
        match self.flat() {
            Some(f) => {
                let mut out = vec![F128::ZERO; self.local_rows() as usize];
                f.apply(v, &mut out);
                out
            }
            None => self.root.apply(v),
        }
    }

    /// [`Self::local_apply`]'s transpose.
    fn local_transpose(&self, r: &[F128]) -> Vec<F128> {
        match self.flat() {
            Some(f) => {
                let mut out = vec![F128::ZERO; self.local_cols() as usize];
                f.transpose(r, &mut out);
                out
            }
            None => self.root.apply_transpose(r),
        }
    }

    fn apply_walk(&self, v: &[F128], out: &mut [F128]) {
        if self.instances() == 1 {
            // One instance: the vectors are the local ones, no gather.
            match self.flat() {
                Some(f) => f.apply(v, out),
                None => out.copy_from_slice(&self.root.apply(v)),
            }
            return;
        }
        let lc = self.local_cols();
        for inst in 0..self.instances() {
            let local: Vec<F128> = (0..lc).map(|i| v[self.cols.compose(inst, i) as usize]).collect();
            for (j, x) in self.local_apply(&local).into_iter().enumerate() {
                out[self.rows.compose(inst, j as u64) as usize] += x;
            }
        }
    }

    fn transpose_walk(&self, r: &[F128], out: &mut [F128]) {
        if self.instances() == 1 {
            match self.flat() {
                Some(f) => f.transpose(r, out),
                None => out.copy_from_slice(&self.root.apply_transpose(r)),
            }
            return;
        }
        let lr = self.local_rows();
        for inst in 0..self.instances() {
            let local: Vec<F128> = (0..lr).map(|j| r[self.rows.compose(inst, j) as usize]).collect();
            for (i, x) in self.local_transpose(&local).into_iter().enumerate() {
                out[self.cols.compose(inst, i as u64) as usize] += x;
            }
        }
    }

    /// Operation 3 on the matrix (§3.5): `Mᵀ·F`, `F` over the row space's
    /// blocks. Factors over replicated blocks pass through to the paired
    /// column block, the local factors go to the body, and a factor that
    /// straddles the two falls back to [`Matrix::apply_transpose`] on the
    /// merged vector.
    ///
    /// # Errors
    ///
    /// [`Error::BadRange`] for an `F` that is not over the row space.
    pub fn apply_transpose_factored(&self, f: &Factored) -> Result<Factored> {
        let blocks = self.artifact.space_blocks(self.rec.row_space).len();
        let total_bits: usize = f.0.iter().map(Factor::bits).sum();
        let covered: usize = f.0.iter().map(Factor::blocks).sum();
        self.check_len(covered as u64, blocks as u64, "factored vector's blocks")?;
        self.check_len(total_bits as u64, self.artifact.space_width(self.rec.row_space), "factored vector's bits")?;
        let col_blocks = self.artifact.space_blocks(self.rec.col_space).len();
        match self.split_factors(f) {
            Some((local, passed)) => {
                let body = match self.run_words() {
                    Some(runs) => self.root.runs_transpose_factored(runs, &local),
                    None => self.root.transpose_factored(&local),
                };
                match self.place_col_factors(body, passed, col_blocks) {
                    Some(out) => Ok(Factored(out)),
                    None => Ok(Factored::dense(col_blocks, self.apply_transpose(&f.to_dense())?)),
                }
            }
            None => Ok(Factored::dense(col_blocks, self.apply_transpose(&f.to_dense())?)),
        }
    }

    /// `F`'s factors sorted into the local ones and, per replication pair,
    /// the one factor over its row block: `None` when a factor straddles a
    /// replicated block.
    fn split_factors(&self, f: &Factored) -> Option<(Vec<Factor>, Vec<Factor>)> {
        let repls = self.repls();
        let is_repl = |b: usize| repls.iter().any(|r| r.row_block as usize == b);
        let (mut local, mut passed): (Vec<Factor>, Vec<(usize, Factor)>) = (Vec::new(), Vec::new());
        let mut at = 0usize;
        for x in &f.0 {
            let end = at + x.blocks();
            if (at..end).any(is_repl) {
                if x.blocks() != 1 {
                    return None;
                }
                passed.push((at, x.clone()));
            } else {
                local.push(x.clone());
            }
            at = end;
        }
        // Replication order, the order the column side reads them in.
        let ordered: Vec<Factor> =
            repls.iter().map(|r| passed.iter().find(|(b, _)| *b == r.row_block as usize).map(|(_, x)| x.clone())).collect::<Option<_>>()?;
        Some((local, ordered))
    }

    /// Reassemble the column factors in block order: the body's local
    /// factors and the passed-through instance factors. `None` when a body
    /// factor would straddle a replicated column block.
    fn place_col_factors(&self, body: Vec<Factor>, passed: Vec<Factor>, col_blocks: usize) -> Option<Vec<Factor>> {
        let repls = self.repls();
        let is_repl = |b: usize| repls.iter().any(|r| r.col_block as usize == b);
        let mut pass: Vec<Option<Factor>> = passed.into_iter().map(Some).collect();
        let mut body = body.into_iter();
        let (mut out, mut block) = (Vec::with_capacity(col_blocks), 0usize);
        while block < col_blocks {
            if let Some(k) = repls.iter().position(|r| r.col_block as usize == block) {
                out.push(pass[k].take()?);
                block += 1;
                continue;
            }
            let next = body.next()?;
            let width = next.blocks();
            if (block..block + width).any(is_repl) {
                return None;
            }
            out.push(next);
            block += width;
        }
        body.next().is_none().then_some(out)
    }

    /// `M̃(x, y)`, the multilinear extension at a point of the matrix's two
    /// cubes (§5 operation 4): `x[k]` carries row bit `k`, `y[k]` column bit
    /// `k`. Replication factors out as `Π eq(x_a, y_a)` over the paired
    /// instance coordinates, times the body's extension at the local ones.
    ///
    /// # Errors
    ///
    /// [`Error::BadRange`] for a point of another width.
    pub fn mle_at(&self, x: &[F128], y: &[F128]) -> Result<F128> {
        self.check_len(x.len() as u64, self.artifact.space_width(self.rec.row_space), "row point length")?;
        self.check_len(y.len() as u64, self.artifact.space_width(self.rec.col_space), "column point length")?;
        let (xi, xl) = (coords(x, &self.rows.repl), coords(x, &self.rows.local));
        let (yi, yl) = (coords(y, &self.cols.repl), coords(y, &self.cols.local));
        Ok(crate::factored::eq_points(&xi, &yi) * self.root.mle(&xl, &yl))
    }

    /// **`M̃(x, y)` in any value domain** (§5 operation 4), for a body of
    /// `Affine` nodes and their `Sum`s on a matrix with no replication: the
    /// nodes walked in the values `o` computes with, so a consumer
    /// can record the arithmetic (a traced verifier) or price it. At the
    /// field ([`crate::affine::Native`]) it is [`Matrix::mle_at`].
    ///
    /// # Errors
    ///
    /// [`Error::BadRange`] for a point of another width; [`Error::NotAffine`]
    /// for any other body or a replicated matrix.
    pub fn mle_in<R: Clone, O: crate::affine::Ops<R> + ?Sized>(&self, o: &O, x: &[R], y: &[R]) -> Result<R> {
        self.check_len(x.len() as u64, self.artifact.space_width(self.rec.row_space), "row point length")?;
        self.check_len(y.len() as u64, self.artifact.space_width(self.rec.col_space), "column point length")?;
        if !self.repls().is_empty() {
            return Err(Error::NotAffine { matrix: self.id });
        }
        self.root.affine_mle_in(o, x, y).ok_or(Error::NotAffine { matrix: self.id })
    }

    /// **[`Matrix::mle_at`] owned**, for a body of `Affine` nodes and their
    /// `Sum`s: the replication's split and the nodes, their tables built
    /// here and shared with this matrix, held without the file. `None` for
    /// any other body.
    pub fn affine_mle(&self) -> Option<AffineMle> {
        let mut nodes = Vec::new();
        self.root.affine_nodes(&mut nodes)?;
        let nodes = nodes
            .into_iter()
            .inspect(|n| {
                n.table();
            })
            .cloned()
            .collect();
        let bits = |space| self.artifact.space_width(space) as usize;
        Some(AffineMle {
            rows: self.rows.clone(),
            cols: self.cols.clone(),
            bits: (bits(self.rec.row_space), bits(self.rec.col_space)),
            nodes,
            last: Default::default(),
        })
    }

    /// A single entry: the reference every other operation is checked
    /// against.
    ///
    /// Entries of one instance never reach another's rows, so an index pair
    /// whose instance coordinates differ is zero by construction (§5.3).
    pub fn entry(&self, row: u64, col: u64) -> F128 {
        let (r_inst, y) = self.rows.split(row);
        let (c_inst, x) = self.cols.split(col);
        if r_inst != c_inst {
            return F128::ZERO;
        }
        self.root.entry(y, x)
    }

    fn check_len(&self, got: u64, want: u64, what: &'static str) -> Result<()> {
        if got != want {
            return Err(Error::BadRange { what, start: 0, len: got.min(u32::MAX as u64) as u32, pool: want.min(u32::MAX as u64) as u32 });
        }
        Ok(())
    }
}

/// A point's coordinates at the given blocks' bits, block by block.
fn coords(p: &[F128], blocks: &[(u32, u32)]) -> Vec<F128> {
    blocks.iter().flat_map(|&(off, w)| p[off as usize..(off + w) as usize].iter().copied()).collect()
}

/// `M · v` for a run list with replication on the low blocks: `unit` is the
/// stride one local row occupies, so a run owns the output range
/// `[row0·unit, (row0+n)·unit)`, and runs (disjoint in rows) are disjoint
/// output slices, which run at once with an ordinary `&mut` split.
fn apply_runs(runs: &[u32], unit: usize, v: &[F128], out: &mut [F128]) {
    let mut chunks: Vec<(&mut [F128], usize)> = Vec::with_capacity(runs.len() / 3);
    let mut rest: &mut [F128] = out;
    let mut at = 0usize;
    for run in runs.as_chunks::<3>().0.iter() {
        let (row0, n, col0) = (run[0] as usize, run[1] as usize, run[2] as usize);
        let (_, tail) = rest.split_at_mut((row0 - at) * unit);
        let (head, tail) = tail.split_at_mut(n * unit);
        chunks.push((head, col0 * unit));
        rest = tail;
        at = row0 + n;
    }
    chunks.into_par_iter().for_each(|(chunk, src)| chunk.copy_from_slice(&v[src..src + chunk.len()]));
}

/// `rᵀ · M` for a run list with replication on the low blocks. Runs may share
/// columns, so the cut is on the output: each task owns a slice of the column
/// space, walks every run, and writes only what lands in its slice.
fn transpose_runs(runs: &[u32], unit: usize, r: &[F128], out: &mut [F128]) {
    let cols = out.len() / unit;
    let tasks = rayon::current_num_threads().max(1);
    let per = if cols >= 2 * tasks { cols.div_ceil(tasks) } else { cols };
    out.par_chunks_mut(per * unit).enumerate().for_each(|(k, part)| {
        let (lo, hi) = (k * per, k * per + part.len() / unit);
        for run in runs.as_chunks::<3>().0.iter() {
            let (row0, n, col0) = (run[0] as usize, run[1] as usize, run[2] as usize);
            let (a, b) = (col0.max(lo), (col0 + n).min(hi));
            if a < b {
                let src = &r[(row0 + a - col0) * unit..(row0 + b - col0) * unit];
                for (d, s) in part[(a - lo) * unit..(b - lo) * unit].iter_mut().zip_eq(src) {
                    *d += *s;
                }
            }
        }
    });
}
