//! Building an artifact (`docs/cart-format.md`).
//!
//! A caller declares spaces, builds an expression out of nodes
//! ([`Builder::csr`], [`Builder::run_list`], [`Builder::kron`] and the rest),
//! hands its root to [`Builder::matrix`], and calls [`Builder::build`].
//! Terminals are normalized as they arrive (a sparse row sorted and summed, a
//! run list and a set made maximal), so the file is in the loader's normal
//! form; shared values (strings, constants, `U32S` arrays) are interned.
//! What the loader would reject is rejected here, where the diagnostic knows
//! the matrix and not only a record index: the group, normal-form and
//! replication rules are the loader's own functions in [`super::validate`].

use std::collections::HashMap;
use std::hash::Hash;

use morps_field::{F128, ZipEq};

use crate::affine::Affine;
use crate::error::{Error, Result};
use crate::format::types::*;
use crate::format::validate;

/// A space, returned by [`Builder::space`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpaceId(pub u32);

/// A node of the expression pool, returned by the node methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodeId(pub u32);

/// A matrix, returned by [`Builder::matrix`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatrixId(pub u32);

/// Which evaluation domain a [`Builder::ntt`] node names (§6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NttDomain {
    /// `x^64 + span(x^0 … x^{n-1})` — the zk path's proper coset.
    StandardCoset,
    /// `span(x^0 … x^{n-1})` — the principal subspace. A different matrix
    /// from [`NttDomain::StandardCoset`] at the same dimensions; no shipped
    /// MORPS consumer names it.
    Subspace,
}

impl NttDomain {
    /// The on-disk discriminant ([`ntt_domain`]).
    pub fn code(self) -> u32 {
        match self {
            NttDomain::StandardCoset => ntt_domain::STANDARD_COSET,
            NttDomain::Subspace => ntt_domain::SUBSPACE,
        }
    }
}

/// One replication axis, by block index within each side's space (§5.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Repl {
    /// Block index within the row space.
    pub row_block: u32,
    /// Block index within the column space, of equal width.
    pub col_block: u32,
}

/// Value → id, preserving insertion order.
struct Interner<K: Eq + Hash, V> {
    ids: HashMap<K, u32>,
    items: Vec<V>,
}

impl<K: Eq + Hash, V> Interner<K, V> {
    fn new() -> Self {
        Self { ids: HashMap::new(), items: Vec::new() }
    }
    fn intern(&mut self, key: K, make: impl FnOnce() -> V) -> u32 {
        if let Some(&id) = self.ids.get(&key) {
            return id;
        }
        let id = self.items.len() as u32;
        self.items.push(make());
        self.ids.insert(key, id);
        id
    }
}

/// Builds an artifact. See the module docs.
pub struct Builder {
    strings: Interner<String, String>,
    consts: Interner<u128, u128>,
    u32s: Vec<u32>,
    arrays: HashMap<Vec<u32>, u32>,
    blocks: Vec<BlockRec>,
    spaces: Vec<SpaceRec>,
    repls: Vec<ReplRec>,
    nodes: Vec<NodeRec>,
    matrices: Vec<MatrixRec>,
    checked: Vec<(u32, Vec<u32>, Vec<u32>)>,
}

impl Default for Builder {
    fn default() -> Self {
        Self::new()
    }
}

/// `(lo, hi)` ranges sorted, adjacent ones merged, empty ones dropped.
fn normal_set(ranges: &[(u32, u32)]) -> Vec<u32> {
    let mut sorted: Vec<(u32, u32)> = ranges.iter().copied().filter(|(lo, hi)| lo < hi).collect();
    sorted.sort_unstable();
    let mut out: Vec<(u32, u32)> = Vec::with_capacity(sorted.len());
    for (lo, hi) in sorted {
        match out.last_mut() {
            Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
            _ => out.push((lo, hi)),
        }
    }
    out.into_iter().flat_map(|(lo, hi)| [lo, hi]).collect()
}

impl Builder {
    /// An empty artifact with the two reserved pool entries in place:
    /// string 0 is `""` and constant 0 is the field's one.
    pub fn new() -> Self {
        let mut strings = Interner::new();
        strings.intern(String::new(), String::new); // id 0 = ""
        let mut consts = Interner::new();
        consts.intern(1u128, || 1u128); // id 0 = the field's one
        Self {
            strings,
            consts,
            u32s: Vec::new(),
            arrays: HashMap::new(),
            blocks: Vec::new(),
            spaces: Vec::new(),
            repls: Vec::new(),
            nodes: Vec::new(),
            matrices: Vec::new(),
            checked: Vec::new(),
        }
    }

    fn string(&mut self, s: &str) -> u32 {
        self.strings.intern(s.to_string(), || s.to_string())
    }

    /// Declare an index space as an ordered list of `(name, log_size)` blocks,
    /// block 0 in the low bits (§4).
    pub fn space(&mut self, name: &str, blocks: &[(&str, u32)]) -> Result<SpaceId> {
        let id = self.spaces.len() as u32;
        validate::check_space_width(id, blocks.iter().map(|(_, w)| *w as u64).sum())?;
        let name_id = self.string(name);
        let block_start = self.blocks.len() as u32;
        for (bn, log_size) in blocks {
            let bn = self.string(bn);
            self.blocks.push(BlockRec { name: bn, log_size: *log_size });
        }
        self.spaces.push(SpaceRec { name: name_id, block_start, block_len: blocks.len() as u32, _reserved: 0 });
        Ok(SpaceId(id))
    }

    fn blocks_of(&self, s: SpaceId) -> &[BlockRec] {
        let rec = self.spaces[s.0 as usize];
        &self.blocks[rec.block_start as usize..(rec.block_start + rec.block_len) as usize]
    }

    /// Append an array to `U32S`, once however many nodes name it.
    fn array(&mut self, data: &[u32]) -> u32 {
        if data.is_empty() {
            return 0;
        }
        if let Some(&start) = self.arrays.get(data) {
            return start;
        }
        let start = self.u32s.len() as u32;
        self.u32s.extend_from_slice(data);
        self.arrays.insert(data.to_vec(), start);
        start
    }

    /// Add a node. Not interned: a node has one assignment of groups
    /// (§5.6), so a shared node is one the caller reuses by [`NodeId`], not
    /// two equal records that may sit on different groups.
    fn node(&mut self, rec: NodeRec) -> NodeId {
        self.nodes.push(rec);
        NodeId(self.nodes.len() as u32 - 1)
    }

    fn rec(kind: u32, f: [u32; 6], flags: u32) -> NodeRec {
        NodeRec { kind, a: f[0], b: f[1], c: f[2], d: f[3], e: f[4], f: f[5], flags }
    }

    /// The additive-FFT builtin (§6).
    pub fn ntt(&mut self, log_msg: u32, log_code: u32, domain: NttDomain) -> Result<NodeId> {
        let d = crate::ntt::NttDesc { log_msg, log_code, domain: domain.code() };
        crate::ntt::check_desc(&d, self.nodes.len() as u32)?;
        Ok(self.node(Self::rec(node_kind::NTT, [log_msg, log_code, d.domain, 0, 0, 0], 0)))
    }

    /// The Frobenius expansion `B·(I ⊗ Φ_128)` of a child (§5.5).
    pub fn frob(&mut self, child: NodeId) -> NodeId {
        self.node(Self::rec(node_kind::FROB, [child.0, 0, 0, 0, 0, 0], 0))
    }

    /// The identity on a square group (§5.2).
    pub fn id(&mut self) -> NodeId {
        self.node(Self::rec(node_kind::ID, [0; 6], 0))
    }

    /// The builtin `Φ` (§6.1), its `width` field 128.
    pub fn phi(&mut self) -> NodeId {
        self.node(Self::rec(node_kind::PHI, [morps_field::PACKING as u32, 0, 0, 0, 0, 0], 0))
    }

    /// The builtin untwisted duals `D` (§6.1), its `width` field 128.
    pub fn untwisted_duals(&mut self) -> NodeId {
        self.node(Self::rec(node_kind::UNTWISTED_DUALS, [morps_field::PACKING as u32, 0, 0, 0, 0, 0], 0))
    }

    /// `1_S 1_Tᵀ` (§5.2): the row set and the column set as half-open
    /// ranges, normalized here. An empty set is refused at
    /// [`Builder::matrix`]: the zero matrix is an empty [`Builder::csr`].
    pub fn outer(&mut self, rows: &[(u32, u32)], cols: &[(u32, u32)]) -> NodeId {
        let (r, c) = (normal_set(rows), normal_set(cols));
        let (rs, cs) = (self.array(&r), self.array(&c));
        self.node(Self::rec(node_kind::OUTER, [rs, (r.len() / 2) as u32, cs, (c.len() / 2) as u32, 0, 0], 0))
    }

    /// A partial map by runs (§5.2): run `(row0, n, col0)` puts a one at
    /// `(row0 + i, col0 + i)` for `i < n`. Sorted and merged to maximal runs
    /// here.
    pub fn run_list(&mut self, runs: &[(u32, u32, u32)]) -> NodeId {
        let mut sorted: Vec<(u32, u32, u32)> = runs.iter().copied().filter(|r| r.1 != 0).collect();
        sorted.sort_unstable();
        let mut out: Vec<(u32, u32, u32)> = Vec::with_capacity(sorted.len());
        for (row0, n, col0) in sorted {
            match out.last_mut() {
                Some(last) if last.0 + last.1 == row0 && last.2 + last.1 == col0 => last.1 += n,
                _ => out.push((row0, n, col0)),
            }
        }
        let flat: Vec<u32> = out.iter().flat_map(|&(r, n, c)| [r, n, c]).collect();
        let start = self.array(&flat);
        self.node(Self::rec(node_kind::RUN_LIST, [start, out.len() as u32, 0, 0, 0, 0], 0))
    }

    /// A cyclic shift by one amount on block `block` of a square group
    /// (§5.2): `out[(t, z)] = in[(t, z − amount)]`.
    pub fn rot(&mut self, block: u32, amount: u32) -> NodeId {
        self.node(Self::rec(node_kind::ROT, [block, amount, 0, 0, 0, 0], 0))
    }

    /// A cyclic shift by a table of amounts over the group's other blocks
    /// (§5.2). A table of one amount is that amount's constant rotation, the
    /// map's one encoding.
    pub fn rot_table(&mut self, block: u32, amounts: &[u32]) -> NodeId {
        if let [first, rest @ ..] = amounts
            && rest.iter().all(|a| a == first)
        {
            return self.rot(block, *first);
        }
        let start = self.array(amounts);
        self.node(Self::rec(node_kind::ROT, [block, start, 0, 0, 0, 0], node_flags::TABLE))
    }

    /// `A ⊗ B` (§5.4): `lo` (`B`) on the low `split_rows` row blocks and
    /// `split_cols` column blocks of the node's groups, `hi` (`A`) on the
    /// rest.
    pub fn kron(&mut self, hi: NodeId, lo: NodeId, split_rows: u32, split_cols: u32) -> NodeId {
        self.node(Self::rec(node_kind::KRON, [hi.0, lo.0, split_rows, split_cols, 0, 0], 0))
    }

    /// `A + B` on equal groups (§5.4).
    pub fn sum(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.node(Self::rec(node_kind::SUM, [a.0, b.0, 0, 0, 0, 0], 0))
    }

    /// The `Sum` of `nodes` as a balanced tree, adjacent pairs first, so its
    /// depth is `⌈log₂ n⌉` (§5.6 bounds a body's depth); `None` for no
    /// nodes.
    pub fn sum_all(&mut self, nodes: &[NodeId]) -> Option<NodeId> {
        let mut level = nodes.to_vec();
        while level.len() > 1 {
            level = level.chunks(2).map(|p| if let [a, b] = p { self.sum(*a, *b) } else { p[0] }).collect();
        }
        level.first().copied()
    }

    /// `P·B` (§5.4): `P` on the `group_len` row blocks of `body` from
    /// `group_start`.
    pub fn relabel(&mut self, perm: NodeId, body: NodeId, group_start: u32, group_len: u32) -> NodeId {
        self.node(Self::rec(node_kind::RELABEL, [perm.0, body.0, group_start, group_len, 0, 0], 0))
    }

    /// An affine map over a box, or two over one box (§5.2). The node's
    /// `bits` come from the row (and, for a pair, column) group it is
    /// placed on, so a map's `bits` is not stored; every other field is, as
    /// a `u32`.
    ///
    /// # Errors
    ///
    /// [`Error::BadNode`] for a value past a `u32` or a pair whose two
    /// maps do not share a box.
    pub fn affine(&mut self, map: &Affine) -> Result<NodeId> {
        let id = self.nodes.len() as u32;
        let bad = |what| Error::BadNode { node: id, what };
        let w = |v: usize| u32::try_from(v).map_err(|_| bad("an affine field past a u32"));
        let mut words = Vec::new();
        let (fields, flags) = match map {
            Affine::Map(m) => {
                words.push(w(m.offset)?);
                for f in &m.fields {
                    words.extend([w(f.lg)?, w(f.lo)?, w(f.extent)?, w(f.stride)?]);
                }
                (m.fields.len(), 0)
            }
            Affine::Pair(a, b) => {
                if !a.shares_box(b) {
                    return Err(bad("an affine pair whose maps do not share a box"));
                }
                words.extend([w(a.offset)?, w(b.offset)?]);
                for (f, g) in a.fields.iter().zip_eq(&b.fields) {
                    words.extend([w(f.lg)?, w(f.lo)?, w(f.extent)?, w(f.stride)?, w(g.stride)?]);
                }
                (a.fields.len(), node_flags::PAIR)
            }
        };
        let start = self.array(&words);
        Ok(self.node(Self::rec(node_kind::AFFINE, [start, w(fields)?, 0, 0, 0, 0], flags)))
    }

    fn const_id(&mut self, v: F128) -> u32 {
        let raw = v.to_u128();
        self.consts.intern(raw, || raw)
    }

    /// Unstructured sparse rows (§5.2) over a row group of `nu_rows` bits:
    /// `rows[i]` is local row `i`'s `(column, value)` entries, in any order;
    /// duplicates add, zeros drop, and rows past the slice are empty: put in
    /// the file's normal form and written by [`Self::csr_normal`].
    ///
    /// # Panics
    ///
    /// If `rows` holds more than `2^nu_rows` rows.
    pub fn csr(&mut self, nu_rows: u32, rows: &[Vec<(u32, F128)>]) -> NodeId {
        let (mut starts, mut entries) = (vec![0u32], Vec::new());
        for row in rows {
            let mut sorted = row.clone();
            sorted.sort_unstable_by_key(|e| e.0);
            let mut at = 0;
            while at < sorted.len() {
                let (col, mut value) = (sorted[at].0, F128::ZERO);
                while at < sorted.len() && sorted[at].0 == col {
                    value += sorted[at].1;
                    at += 1;
                }
                if value != F128::ZERO {
                    entries.push((col, value));
                }
            }
            starts.push(entries.len() as u32);
        }
        self.csr_normal(nu_rows, &starts, &entries)
    }

    /// **Sparse rows already in the file's normal form** (§5.2): row `i`'s
    /// entries are `entries[starts[i]..starts[i + 1]]`, columns strictly
    /// ascending, values nonzero, rows past `starts` empty. The exception
    /// list and the forced row encoding are produced here.
    ///
    /// # Panics
    ///
    /// If `starts` names more than `2^nu_rows` rows.
    pub fn csr_normal(&mut self, nu_rows: u32, starts: &[u32], entries: &[(u32, F128)]) -> NodeId {
        assert!(starts.len() as u64 <= (1u64 << nu_rows) + 1, "a sparse body with more rows than its group");
        let spans: Vec<(u32, u32)> = starts.windows(2).enumerate().filter(|(_, w)| w[1] > w[0]).map(|(i, w)| (i as u32, w[0])).collect();
        let mut exceptions = Vec::new();
        for (k, &(_, value)) in entries.iter().enumerate().filter(|(_, e)| e.1 != F128::ONE) {
            exceptions.extend([k as u32, self.const_id(value)]);
        }
        let entries: Vec<u32> = entries.iter().map(|e| e.0).collect();
        let n_rows = spans.len() as u32;
        let dense = 2 * n_rows as u64 > 1u64 << nu_rows;
        let row_words: Vec<u32> = if dense {
            let mut ptrs = vec![0u32; (1usize << nu_rows) + 1];
            let mut next = entries.len() as u32;
            let mut s = spans.iter().rev().peekable();
            for i in (0..1usize << nu_rows).rev() {
                if s.peek().is_some_and(|&&(row, _)| row as usize == i) {
                    next = s.next().expect("peeked").1;
                }
                ptrs[i] = next;
            }
            ptrs[1usize << nu_rows] = entries.len() as u32;
            ptrs
        } else {
            let mut out: Vec<u32> = spans.iter().flat_map(|&(row, start)| [row, start]).collect();
            out.push(entries.len() as u32);
            out
        };
        let (rs, es, xs) = (self.array(&row_words), self.array(&entries), self.array(&exceptions));
        let flags = if dense { node_flags::DENSE_ROWS } else { 0 };
        self.node(Self::rec(node_kind::CSR, [rs, n_rows, es, entries.len() as u32, xs, (exceptions.len() / 2) as u32], flags))
    }

    /// A vector as a one-column matrix (§5): the `(row, value)` entries as
    /// an empty-column [`Builder::csr`]. Zeros drop.
    pub fn vector(&mut self, name: &str, rows: SpaceId, values: &[F128]) -> Result<MatrixId> {
        let cols = self.space("column", &[("value", 0)])?;
        let by_row: Vec<Vec<(u32, F128)>> = values.iter().map(|&v| vec![(0, v)]).collect();
        let nu = self.blocks_of(rows).iter().map(|b| b.log_size).sum();
        let body = self.csr(nu, &by_row);
        self.matrix(name, rows, cols, &[], body)
    }

    /// A matrix: its two spaces, its replication axes, and the root of its
    /// body. The body's groups are assigned from the root and every rule of
    /// §5.6 checked here.
    pub fn matrix(&mut self, name: &str, rows: SpaceId, cols: SpaceId, repls: &[Repl], root: NodeId) -> Result<MatrixId> {
        let id = self.matrices.len() as u32;
        let recs: Vec<ReplRec> = repls.iter().map(|r| ReplRec { row_block: r.row_block, col_block: r.col_block, _reserved: 0 }).collect();
        let (row_blocks, col_blocks) = (self.blocks_of(rows), self.blocks_of(cols));
        validate::check_repls(id, row_blocks, col_blocks, &recs)?;
        let (r, c) = validate::local_groups(row_blocks, col_blocks, &recs);
        // One checker over everything built so far, so a shared node's two
        // references are compared across matrices.
        let pools = validate::Pools { nodes: &self.nodes, u32s: &self.u32s, consts: &self.consts.items };
        let mut checker = validate::Checker::new(pools);
        for (node, rows, cols) in &self.checked {
            checker.root(*node, rows, cols)?;
        }
        checker.root(root.0, &r, &c)?;
        self.checked.push((root.0, r, c));
        let repl_start = self.repls.len() as u32;
        self.repls.extend_from_slice(&recs);
        let name = self.string(name);
        self.matrices.push(MatrixRec { name, row_space: rows.0, col_space: cols.0, root: root.0, repl_start, repl_len: repls.len() as u32, _reserved: 0 });
        Ok(MatrixId(id))
    }

    /// Serialize. The result is 16-byte-alignable and parses with
    /// [`crate::Artifact::parse`].
    pub fn build(&self) -> Vec<u8> {
        let mut out: Vec<u8> = Vec::new();
        let section = |out: &mut Vec<u8>, tag: [u8; 4], payload: &[u8]| {
            out.extend_from_slice(&tag);
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
            out.extend_from_slice(payload);
            let pad = payload.len().next_multiple_of(SECTION_ALIGN) - payload.len();
            out.extend(std::iter::repeat_n(0u8, pad));
        };

        let header = HeaderRec {
            magic: MAGIC,
            version_major: VERSION_MAJOR,
            // The least minor that covers the kinds the file uses (§3.2):
            // a file of v5.0 kinds keeps v5.0's bytes.
            version_minor: self.nodes.iter().map(|n| node_kind::minor(n.kind)).max().unwrap_or(VERSION_MINOR),
            n_matrices: self.matrices.len() as u32,
            _reserved: 0,
        };
        section(&mut out, tag::HEADER, as_bytes(&header));

        // The string table: count, reserved, offsets[count + 1], blob.
        let mut strs: Vec<u8> = Vec::new();
        strs.extend_from_slice(&(self.strings.items.len() as u32).to_le_bytes());
        strs.extend_from_slice(&0u32.to_le_bytes());
        let mut offset = 0u32;
        let mut offsets = vec![0u32];
        for s in &self.strings.items {
            offset += s.len() as u32;
            offsets.push(offset);
        }
        for o in &offsets {
            strs.extend_from_slice(&o.to_le_bytes());
        }
        for s in &self.strings.items {
            strs.extend_from_slice(s.as_bytes());
        }
        section(&mut out, tag::STRINGS, &strs);

        let field = FieldIdRec { f128_modulus: F128_MODULUS, _reserved: [0; 16] };
        section(&mut out, tag::FIELD, as_bytes(&field));

        section(&mut out, tag::U32S, &pack(&self.u32s));
        section(&mut out, tag::CONSTS, &pack(&self.consts.items));
        section(&mut out, tag::BLOCKS, &pack(&self.blocks));
        section(&mut out, tag::SPACES, &pack(&self.spaces));
        section(&mut out, tag::REPLS, &pack(&self.repls));
        section(&mut out, tag::NODES, &pack(&self.nodes));
        section(&mut out, tag::MATRICES, &pack(&self.matrices));
        out
    }
}

fn pack<T: Pod>(items: &[T]) -> Vec<u8> {
    let mut out = Vec::with_capacity(size_of_val(items));
    for it in items {
        out.extend_from_slice(as_bytes(it));
    }
    out
}
