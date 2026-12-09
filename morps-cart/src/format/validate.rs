//! Cross-pool validation, run by [`crate::Artifact::parse`].
//!
//! Every check here exists because the corresponding corruption would
//! otherwise decode into a *plausible* matrix rather than a parse error — a
//! different matrix, silently. `tests/rejects.rs` corrupts a real artifact one
//! field at a time so that each check has a test which actually triggers it.
//!
//! The body is an expression (§5). Groups are assigned top-down from a
//! matrix's root, every node checked against the groups it is given and every
//! terminal against its normal form, so that the content hash of a terminal is
//! a function of its map. A shared node is checked once; every later reference
//! must assign it the same groups.

use crate::affine::{self, Affine, AffineMap};
use crate::error::{Error, Result};
use crate::format::read::Artifact;
use crate::format::types::*;
use crate::ntt::NttDesc;

/// Deepest node a body may nest. Past it a crafted chain of `Sum`s would run
/// a reader out of stack; no matrix the catalog names nests past 64.
pub const MAX_NODE_DEPTH: u32 = 256;

/// The most nodes a body may expand to, a shared node once per reference.
/// Sharing is storage, not identity (§5.1): a reader resolves and hashes the
/// tree, so a tiny file of shared `Sum`s is refused rather than expanded. The
/// largest body the catalog names is under 200 nodes.
pub const MAX_EXPANDED_NODES: u64 = 1 << 16;

/// The most `U32S` words a body may expand to, counted the same way. The
/// largest body the catalog names, `sc.rest`, is about `170,000` words.
pub const MAX_EXPANDED_WORDS: u64 = 1 << 22;

/// The most fields an `Affine` node may have: two comparator flags a
/// field in the walk's 32 flag bits (`docs/affine-walk.md` §2.4, §4).
pub const MAX_AFFINE_FIELDS: u32 = 16;

/// The most states the walk of an `Affine` node may hold at any step
/// (`docs/affine-walk.md` §4): its work and memory a step are linear in
/// it. The deployed and application maximum is 28.
pub const MAX_AFFINE_LIVE: usize = 1 << 12;

/// Every cross-pool rule of §3–§6, in pool order (a later check may index
/// what an earlier one bounded). [`Artifact::parse`] runs this before
/// returning, so a consumer holding an `Artifact` never has to.
pub fn validate(a: &Artifact<'_>) -> Result<()> {
    if a.header.n_matrices as usize != a.matrices.len() {
        return Err(Error::MatrixCountMismatch { header: a.header.n_matrices, section: a.matrices.len() as u32 });
    }
    check_spaces(a)?;
    // A kind newer than the file's minor is one a reader of that minor
    // would not know (§3.2): the file is not what its header says.
    if let Some(node) = a.nodes.iter().position(|n| node_kind::minor(n.kind) > a.header.version_minor) {
        return Err(Error::BadNode { node: node as u32, what: "a node kind newer than the file's minor" });
    }
    let mut checker = Checker::new(Pools { nodes: a.nodes, u32s: a.u32s, consts: a.consts });
    for (id, m) in a.matrices.iter().enumerate() {
        check_matrix(a, id as u32, m, &mut checker)?;
    }
    if a.matrices.is_empty() && !a.nodes.is_empty() {
        return Err(Error::BadNode { node: 0, what: "a node no matrix reaches" });
    }
    checker.all_reached()
}

fn range_ok(start: u32, len: u32, pool: usize) -> bool {
    (start as u64).checked_add(len as u64).is_some_and(|end| end <= pool as u64)
}

fn check_spaces(a: &Artifact<'_>) -> Result<()> {
    for (id, s) in a.spaces.iter().enumerate() {
        if s._reserved != 0 {
            return Err(Error::Reserved { what: "space reserved word" });
        }
        if !range_ok(s.block_start, s.block_len, a.blocks.len()) {
            return Err(Error::BadRange { what: "space blocks", start: s.block_start, len: s.block_len, pool: a.blocks.len() as u32 });
        }
        for b in a.space_blocks(id as u32) {
            a.strings.get(b.name)?;
        }
        check_space_width(id as u32, a.space_width(id as u32))?;
        a.strings.get(s.name)?;
    }
    Ok(())
}

fn check_matrix(a: &Artifact<'_>, id: u32, m: &MatrixRec, checker: &mut Checker<'_>) -> Result<()> {
    a.strings.get(m.name)?;
    if m._reserved != 0 {
        return Err(Error::Reserved { what: "matrix reserved word" });
    }
    for (what, s) in [("row space", m.row_space), ("column space", m.col_space)] {
        if s as usize >= a.spaces.len() {
            return Err(Error::OutOfRange { what, id: s, bound: a.spaces.len() as u32 });
        }
    }
    if !range_ok(m.repl_start, m.repl_len, a.repls.len()) {
        return Err(Error::BadRange { what: "replications", start: m.repl_start, len: m.repl_len, pool: a.repls.len() as u32 });
    }
    let repls = &a.repls[m.repl_start as usize..(m.repl_start + m.repl_len) as usize];
    let (row_blocks, col_blocks) = (a.space_blocks(m.row_space), a.space_blocks(m.col_space));
    check_repls(id, row_blocks, col_blocks, repls)?;
    let (rows, cols) = local_groups(row_blocks, col_blocks, repls);
    checker.root(m.root, &rows, &cols)
}

// --- the rules the builder applies too, before there is a file ------------

/// The widths of a matrix's local blocks on each side: the blocks no
/// replication names (§5.3), in block order. These are the root's groups.
pub(crate) fn local_groups(row_blocks: &[BlockRec], col_blocks: &[BlockRec], repls: &[ReplRec]) -> (Vec<u32>, Vec<u32>) {
    let local = |blocks: &[BlockRec], named: &dyn Fn(&ReplRec) -> u32| -> Vec<u32> {
        (0..blocks.len() as u32).filter(|&k| !repls.iter().any(|r| named(r) == k)).map(|k| blocks[k as usize].log_size).collect()
    };
    (local(row_blocks, &|r| r.row_block), local(col_blocks, &|r| r.col_block))
}

/// Replication (§5.3): paired blocks exist, have equal width, and no block is
/// named twice on either side.
pub(crate) fn check_repls(matrix: u32, row_blocks: &[BlockRec], col_blocks: &[BlockRec], repls: &[ReplRec]) -> Result<()> {
    let bad = |what| Err(Error::BadRepl { matrix, what });
    for (i, r) in repls.iter().enumerate() {
        if r._reserved != 0 {
            return Err(Error::Reserved { what: "replication reserved word" });
        }
        let (rb, cb) = (r.row_block as usize, r.col_block as usize);
        if rb >= row_blocks.len() || cb >= col_blocks.len() {
            return bad("replication names a block the space does not have");
        }
        if repls[..i].iter().any(|p| p.row_block == r.row_block || p.col_block == r.col_block) {
            return bad("a block may be replicated at most once per side");
        }
        if row_blocks[rb].log_size != col_blocks[cb].log_size {
            return bad("paired replication blocks must have equal log_size");
        }
    }
    Ok(())
}

/// A space's blocks sum to at most [`MAX_SPACE_WIDTH`] bits (§4).
pub(crate) fn check_space_width(space: u32, width: u64) -> Result<()> {
    if width > MAX_SPACE_WIDTH as u64 {
        return Err(Error::SpaceTooWide { space, width });
    }
    Ok(())
}

/// The pools a node reads: a file's, or the builder's before there is a file.
#[derive(Clone, Copy)]
pub(crate) struct Pools<'a> {
    pub nodes: &'a [NodeRec],
    pub u32s: &'a [u32],
    pub consts: &'a [u128],
}

fn widths_sum(group: &[u32]) -> u64 {
    group.iter().map(|&w| w as u64).sum()
}

/// A shared node's first assignment, and what its body expands to.
struct Seen {
    rows: Vec<u32>,
    cols: Vec<u32>,
    expanded: Expanded,
}

/// What a body expands to: nodes and `U32S` words, each saturating.
#[derive(Clone, Copy)]
struct Expanded {
    nodes: u64,
    words: u64,
}

impl Expanded {
    const ONE: Self = Self { nodes: 1, words: 0 };

    fn words(words: usize) -> Self {
        Self { nodes: 1, words: words as u64 }
    }

    fn plus(self, other: Self) -> Self {
        Self { nodes: self.nodes.saturating_add(other.nodes), words: self.words.saturating_add(other.words) }
    }
}

/// Top-down group assignment and every node's rule (§5.6).
pub(crate) struct Checker<'a> {
    p: Pools<'a>,
    /// What each node was first assigned; `None` until visited.
    seen: Vec<Option<Seen>>,
    /// Marks the nodes on the current path, for the cycle check.
    open: Vec<bool>,
}

impl<'a> Checker<'a> {
    pub(crate) fn new(p: Pools<'a>) -> Self {
        Self { p, seen: Vec::new(), open: Vec::new() }
    }

    /// Every node reached from some root: an unreachable record is bytes the
    /// content hash does not cover.
    pub(crate) fn all_reached(&self) -> Result<()> {
        match self.seen.iter().position(Option::is_none) {
            Some(node) => Err(Error::BadNode { node: node as u32, what: "a node no matrix reaches" }),
            None => Ok(()),
        }
    }

    /// Check the body rooted at `root` on the groups a matrix gives it.
    pub(crate) fn root(&mut self, root: u32, rows: &[u32], cols: &[u32]) -> Result<()> {
        if self.seen.len() < self.p.nodes.len() {
            self.seen.resize_with(self.p.nodes.len(), || None);
            self.open.resize(self.p.nodes.len(), false);
        }
        self.node(root, rows, cols, 0).map(|_| ())
    }

    fn word(&self, start: u32, len: u32) -> Result<&'a [u32]> {
        if !range_ok(start, len, self.p.u32s.len()) {
            return Err(Error::BadRange { what: "a node's array", start, len, pool: self.p.u32s.len() as u32 });
        }
        Ok(&self.p.u32s[start as usize..start as usize + len as usize])
    }

    /// Check `id` on these groups; what its body expands to.
    fn node(&mut self, id: u32, rows: &[u32], cols: &[u32], depth: u32) -> Result<Expanded> {
        let bad = |what| Err(Error::BadNode { node: id, what });
        let Some(&rec) = self.p.nodes.get(id as usize) else {
            return Err(Error::OutOfRange { what: "node", id, bound: self.p.nodes.len() as u32 });
        };
        if depth > MAX_NODE_DEPTH {
            return bad("a body nested past the format's bound");
        }
        if self.open[id as usize] {
            return bad("a node is its own descendant");
        }
        if let Some(s) = &self.seen[id as usize] {
            // Nothing is checked twice, but a second reference must agree.
            if s.rows != rows || s.cols != cols {
                return bad("a shared node assigned two different groups");
            }
            return Ok(s.expanded);
        }
        self.open[id as usize] = true;
        let expanded = self.kind(id, rec, rows, cols, depth)?;
        if expanded.nodes > MAX_EXPANDED_NODES || expanded.words > MAX_EXPANDED_WORDS {
            return bad("a body that expands past the format's bound");
        }
        self.open[id as usize] = false;
        self.seen[id as usize] = Some(Seen { rows: rows.to_vec(), cols: cols.to_vec(), expanded });
        Ok(expanded)
    }

    fn kind(&mut self, id: u32, r: NodeRec, rows: &[u32], cols: &[u32], depth: u32) -> Result<Expanded> {
        let bad = |what| Err(Error::BadNode { node: id, what });
        let (rw, cw) = (widths_sum(rows), widths_sum(cols));
        let unused = |fields: &[u32]| -> Result<()> {
            if fields.iter().any(|&f| f != 0) {
                return Err(Error::BadNode { node: id, what: "an unused field is not zero" });
            }
            Ok(())
        };
        let no_flags = |flags: u32| -> Result<()> {
            if flags != 0 {
                return Err(Error::BadNode { node: id, what: "a flag the kind does not define" });
            }
            Ok(())
        };
        let next = depth + 1;
        let body: Expanded = match r.kind {
            node_kind::NTT => {
                unused(&[r.d, r.e, r.f])?;
                no_flags(r.flags)?;
                let d = NttDesc { log_msg: r.a, log_code: r.b, domain: r.c };
                crate::ntt::check_desc(&d, id)?;
                if rw != d.log_code as u64 || cw != d.log_msg as u64 {
                    return bad("an NTT whose groups are not its log_code by log_msg");
                }
                Expanded::ONE
            }
            node_kind::FROB => {
                unused(&[r.b, r.c, r.d, r.e, r.f])?;
                no_flags(r.flags)?;
                if depth != 0 {
                    return bad("a Frobenius expansion below a matrix's root");
                }
                if cols.first() != Some(&(morps_field::LOG_PACKING as u32)) {
                    return bad("a Frobenius expansion's column block 0 must be seven bits");
                }
                self.node(r.a, rows, cols, next)?.plus(Expanded::ONE)
            }
            node_kind::CSR => self.csr(id, r, rw, cw)?,
            node_kind::RUN_LIST => {
                unused(&[r.c, r.d, r.e, r.f])?;
                no_flags(r.flags)?;
                let runs = self.word(r.a, r.b.checked_mul(3).ok_or(Error::BadNode { node: id, what: "a run count past the pool" })?)?;
                check_runs(id, runs, rw, cw)?;
                Expanded::words(runs.len())
            }
            node_kind::OUTER => {
                unused(&[r.e, r.f])?;
                no_flags(r.flags)?;
                let rs = self.word(r.a, r.b.checked_mul(2).ok_or(Error::BadNode { node: id, what: "a set past the pool" })?)?;
                let cs = self.word(r.c, r.d.checked_mul(2).ok_or(Error::BadNode { node: id, what: "a set past the pool" })?)?;
                check_set(id, rs, rw)?;
                check_set(id, cs, cw)?;
                Expanded::words(rs.len() + cs.len())
            }
            node_kind::ROT => self.rot(id, r, rows, cols)?,
            node_kind::ID => {
                unused(&[r.a, r.b, r.c, r.d, r.e, r.f])?;
                no_flags(r.flags)?;
                if rows != cols {
                    return bad("an identity on a group that is not square");
                }
                Expanded::ONE
            }
            node_kind::PHI | node_kind::UNTWISTED_DUALS => {
                unused(&[r.b, r.c, r.d, r.e, r.f])?;
                no_flags(r.flags)?;
                if r.a != morps_field::PACKING as u32 {
                    return bad("a builtin at a width the format does not define");
                }
                let log = r.a.trailing_zeros() as u64;
                if rw != log || cw != log {
                    return bad("a builtin whose groups are not log2 of its width");
                }
                Expanded::ONE
            }
            node_kind::KRON => {
                unused(&[r.e, r.f])?;
                no_flags(r.flags)?;
                let (sr, sc) = (r.c as usize, r.d as usize);
                if sr > rows.len() || sc > cols.len() {
                    return bad("a Kronecker split past its groups");
                }
                self.node(r.a, &rows[sr..], &cols[sc..], next)?.plus(self.node(r.b, &rows[..sr], &cols[..sc], next)?).plus(Expanded::ONE)
            }
            node_kind::SUM => {
                unused(&[r.c, r.d, r.e, r.f])?;
                no_flags(r.flags)?;
                // A root's first term may be a `Frob` (§5.6): at its root's depth.
                let first_frob = self.p.nodes.get(r.a as usize).is_some_and(|c| c.kind == node_kind::FROB);
                let first = if depth == 0 && first_frob { depth } else { next };
                self.node(r.a, rows, cols, first)?.plus(self.node(r.b, rows, cols, next)?).plus(Expanded::ONE)
            }
            node_kind::RELABEL => {
                unused(&[r.e, r.f])?;
                no_flags(r.flags)?;
                let (start, len) = (r.c as usize, r.d as usize);
                if start.checked_add(len).is_none_or(|end| end > rows.len()) {
                    return bad("a relabelling past its row group");
                }
                let Some(perm) = self.p.nodes.get(r.a as usize) else {
                    return Err(Error::OutOfRange { what: "node", id: r.a, bound: self.p.nodes.len() as u32 });
                };
                if perm.kind != node_kind::RUN_LIST && perm.kind != node_kind::ROT {
                    return bad("a relabelling by a node that is not permutation-like");
                }
                let group = &rows[start..start + len];
                self.node(r.a, group, group, next)?.plus(self.node(r.b, rows, cols, next)?).plus(Expanded::ONE)
            }
            node_kind::AFFINE => {
                unused(&[r.c, r.d, r.e, r.f])?;
                self.affine(id, r, rw, cw)?
            }
            _ => return Err(Error::Reserved { what: "node kind" }),
        };
        Ok(body)
    }

    /// An `Affine` node (§5.2): its words, each map checked as
    /// [`AffineMap::new`] checks one on its group's width, a `Map`'s box as
    /// wide as its column group, and the walk within the reader's bounds
    /// ([`MAX_AFFINE_FIELDS`], the packed state, [`MAX_AFFINE_LIVE`]).
    fn affine(&self, id: u32, r: NodeRec, rw: u64, cw: u64) -> Result<Expanded> {
        let bad = |what| Err(Error::BadNode { node: id, what });
        if r.b > MAX_AFFINE_FIELDS {
            return bad("an affine map with more fields than the format's bound");
        }
        // Each map is checked as `AffineMap::new` checks one, on the width
        // of the group it lands in.
        let checked = |m: AffineMap| {
            AffineMap::new(m.bits, m.offset, m.fields)
                .map_err(|_| Error::BadNode { node: id, what: "an affine map that is not an injective box map into its group" })
        };
        let (words, map) = match r.flags {
            0 => {
                let words = self.word(r.a, 1 + 4 * r.b)?;
                (words, Affine::Map(checked(affine::decode_map(words, rw as usize))?))
            }
            node_flags::PAIR => {
                let words = self.word(r.a, 2 + 5 * r.b)?;
                let (a, b) = affine::decode_pair(words, rw as usize, cw as usize);
                (words, Affine::Pair(checked(a)?, checked(b)?))
            }
            _ => return bad("a flag the kind does not define"),
        };
        if let Affine::Map(m) = &map
            && m.local_bits() as u64 != cw
        {
            return bad("an affine map whose column group is not its box");
        }
        affine::check(&map).map_err(|over| Error::BadNode { node: id, what: over.what() })?;
        Ok(Expanded::words(words.len()))
    }

    fn rot(&self, id: u32, r: NodeRec, rows: &[u32], cols: &[u32]) -> Result<Expanded> {
        let bad = |what| Err(Error::BadNode { node: id, what });
        if r.c != 0 || r.d != 0 || r.e != 0 || r.f != 0 {
            return bad("an unused field is not zero");
        }
        if rows != cols {
            return bad("a rotation on a group that is not square");
        }
        let Some(&w) = rows.get(r.a as usize) else {
            return bad("a rotation of a block outside its group");
        };
        if w >= 32 {
            return bad("a rotation of a block wider than an amount");
        }
        match r.flags {
            0 => {
                if r.b as u64 >= 1u64 << w {
                    return bad("a rotation amount not below the block's size");
                }
                Ok(Expanded::ONE)
            }
            node_flags::TABLE => {
                let others = widths_sum(rows) - w as u64;
                if others >= 32 {
                    return bad("a rotation table wider than the pool");
                }
                let table = self.word(r.b, 1u32 << others)?;
                if table.iter().any(|&s| s as u64 >= 1u64 << w) {
                    return bad("a rotation amount not below the block's size");
                }
                // One amount is the constant kind's map: a table would give
                // it a second encoding.
                if table.iter().all(|&s| s == table[0]) {
                    return bad("a rotation table of one amount");
                }
                Ok(Expanded::words(table.len()))
            }
            _ => bad("a flag the kind does not define"),
        }
    }

    fn csr(&self, id: u32, r: NodeRec, rw: u64, cw: u64) -> Result<Expanded> {
        let bad = |what| Err(Error::BadNode { node: id, what });
        if rw >= 32 {
            return bad("a sparse body over more rows than a u32 indexes");
        }
        let dense_rows = match r.flags {
            0 => false,
            node_flags::DENSE_ROWS => true,
            _ => return bad("a flag the kind does not define"),
        };
        let (n_rows, nnz, n_exc) = (r.b, r.d, r.f);
        if n_rows == 0 && nnz != 0 {
            return bad("a sparse body with entries and no rows");
        }
        // [pin] DENSE_ROWS is set exactly when R > 2^(r-1).
        if dense_rows != (2 * n_rows as u64 > 1u64 << rw) {
            return bad("the row encoding is not the one the row count forces");
        }
        let entries = self.word(r.c, nnz)?;
        let overflow = Error::BadNode { node: id, what: "a sparse body's array past the pool" };
        let exceptions = self.word(r.e, n_exc.checked_mul(2).ok_or_else(|| overflow.clone())?)?;
        let rows = if dense_rows {
            let ptrs = self.word(r.a, u32::try_from((1u64 << rw) + 1).map_err(|_| overflow.clone())?)?;
            if ptrs[0] != 0 || *ptrs.last().expect("nonempty") != nnz || ptrs.windows(2).any(|w| w[0] > w[1]) {
                return bad("the row pointers are not ascending over the entries");
            }
            if ptrs.windows(2).filter(|w| w[0] < w[1]).count() != n_rows as usize {
                return bad("the row count is not the number of nonempty rows");
            }
            check_row_columns(id, ptrs.windows(2).map(|w| (w[0], w[1])), entries, cw)?;
            ptrs
        } else {
            let pairs = self.word(r.a, n_rows.checked_mul(2).and_then(|n| n.checked_add(1)).ok_or_else(|| overflow.clone())?)?;
            let last = pairs[n_rows as usize * 2];
            if last != nnz {
                return bad("the row table's final start is not the entry count");
            }
            let spans = (0..n_rows as usize).map(|i| {
                let end = if i + 1 < n_rows as usize { pairs[2 * i + 3] } else { last };
                (pairs[2 * i], pairs[2 * i + 1], end)
            });
            let mut prev: Option<u32> = None;
            let mut expect = 0u32;
            for (row, start, end) in spans.clone() {
                if row as u64 >= 1u64 << rw {
                    return bad("a row past its group");
                }
                if prev.is_some_and(|p| p >= row) {
                    return bad("rows not ascending");
                }
                if start != expect || start >= end {
                    return bad("row starts not ascending over the entries");
                }
                prev = Some(row);
                expect = end;
            }
            check_row_columns(id, spans.map(|(_, s, e)| (s, e)), entries, cw)?;
            pairs
        };
        let mut prev: Option<u32> = None;
        for e in exceptions.as_chunks::<2>().0.iter() {
            if e[0] >= nnz {
                return bad("an exception past the entries");
            }
            if prev.is_some_and(|p| p >= e[0]) {
                return bad("exceptions not ascending");
            }
            prev = Some(e[0]);
            match self.p.consts.get(e[1] as usize) {
                None => return Err(Error::OutOfRange { what: "constant", id: e[1], bound: self.p.consts.len() as u32 }),
                Some(0) | Some(1) => return bad("an exception holds the constant zero or one"),
                Some(_) => {}
            }
        }
        Ok(Expanded::words(rows.len() + entries.len() + exceptions.len()))
    }
}

/// Within a row, columns ascending and inside the group: no duplicates, so a
/// map has one encoding.
fn check_row_columns(id: u32, spans: impl Iterator<Item = (u32, u32)>, entries: &[u32], cw: u64) -> Result<()> {
    let bad = |what| Err(Error::BadNode { node: id, what });
    for (s, e) in spans {
        let row = &entries[s as usize..e as usize];
        if row.windows(2).any(|w| w[0] >= w[1]) {
            return bad("a row's columns are not ascending");
        }
        if row.last().is_some_and(|&c| c as u64 >= 1u64 << cw) {
            return bad("a column past its group");
        }
    }
    Ok(())
}

/// [pin] Runs ascending by `row0`, disjoint, maximal, within the groups.
fn check_runs(id: u32, runs: &[u32], rw: u64, cw: u64) -> Result<()> {
    let bad = |what| Err(Error::BadNode { node: id, what });
    let mut prev: Option<(u64, u64)> = None;
    for run in runs.as_chunks::<3>().0.iter() {
        let (row0, n, col0) = (run[0] as u64, run[1] as u64, run[2] as u64);
        if n == 0 {
            return bad("an empty run");
        }
        if row0 + n > 1u64 << rw || col0 + n > 1u64 << cw {
            return bad("a run past its groups");
        }
        if let Some((end, col_end)) = prev {
            if row0 < end {
                return bad("runs not ascending and disjoint");
            }
            if row0 == end && col0 == col_end {
                return bad("a run that continues the one before it");
            }
        }
        prev = Some((row0 + n, col0 + n));
    }
    Ok(())
}

/// [pin] A nonempty set: ranges ascending, disjoint, non-adjacent, nonempty,
/// within the group. An empty set would give the zero matrix a second name.
fn check_set(id: u32, ranges: &[u32], width: u64) -> Result<()> {
    let bad = |what| Err(Error::BadNode { node: id, what });
    if ranges.is_empty() {
        return bad("an empty set");
    }
    let mut prev: Option<u64> = None;
    for r in ranges.as_chunks::<2>().0.iter() {
        let (lo, hi) = (r[0] as u64, r[1] as u64);
        if lo >= hi || hi > 1u64 << width {
            return bad("a range empty or past its group");
        }
        if prev.is_some_and(|p| lo <= p) {
            return bad("ranges not ascending and non-adjacent");
        }
        prev = Some(hi);
    }
    Ok(())
}
