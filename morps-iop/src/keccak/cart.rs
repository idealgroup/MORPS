//! Fixed matrices as CART artifacts — Keccak's round map ([`KECCAK_M`])
//! and the fixed-bytes claims' vectors — and the level configurations
//! that declare them, each a function of a shape or of Keccak alone, emitted so a
//! consumer applies the matrix the prover used. The unpack matrix's
//! emitter is [`crate::keccak::dense::dense_gather_artifact_in`] ([`X_GATHER`]).
//!
//! The opening's Merkle path has no matrix: the steering zerocheck
//! (`crate::lookup_encode::steering`) reduces `Aᴴ + s·(Aᴴ + Bᴴ) + H = 0`
//! to claims on hash-table tiles at its terminal point
//! (`Path.Preimages.Left` / `.Right`, `PCS.Sel`, `Path.Children` lifted one
//! level, and the leaf row on `Leaf.Hashes`; `crate::keccak::region::layout`).
//! [`MerkleDims`] sizes those tiles.
//!
//! The SC consumer's matrices are `morps_snark::recursion::cart`'s.

use morps_cart::{Builder, NodeId};
use morps_field::ZipEq;

use crate::keccak::layout::STATE_VARS;
use morps_core::bits::CellSet;
use morps_core::mle::log2_ceil;
use morps_hash::DIGEST_BITS;

/// Keccak's linear round map `m = π ∘ ρ ∘ θ`, as a matrix
/// ([`crate::keccak::map`]).
pub const KECCAK_M: &str = "keccak.m";
/// The CART content hash of [`KECCAK_M`] as [`keccak_m_artifact`] emits it:
/// what a chain's accumulation binds so its terminal names the matrix a
/// decider reads (`docs/keccak-gkr.tex` §7). Pinned by
/// `tests/keccak_map.rs`.
pub const KECCAK_M_HASH: [u8; 32] = [
    0x0b, 0x9c, 0x34, 0x98, 0xb5, 0xdd, 0xfc, 0xa4, 0xd0, 0x53, 0xe8, 0x15, 0x8e, 0xd4, 0xab, 0xf9, 0x90, 0xec, 0x99, 0xad, 0xa8, 0x1e, 0x47, 0x3c, 0xc7, 0x3a,
    0x9f, 0x1c, 0xbb, 0x3a, 0x5f, 0xf7,
];

/// The dimensions of the opening's Merkle path, derived from a shape: what sizes
/// the `Path` tiles (`crate::keccak::region::layout`). `log_levels` and
/// `log_queries` are the padded cube widths (spare levels and queries
/// carry zero rows); `path_levels` and `queries` the real counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MerkleDims {
    /// Bits of a digest half — 8, fixed by SHA3-256, not by the shape.
    pub log_bits: u32,
    /// Padded width of the level axis: `⌈log2 path_levels⌉`.
    pub log_levels: u32,
    /// Padded width of the query axis: `⌈log2 queries⌉`.
    pub log_queries: u32,
    /// Cap depth of the opening's tree (the top `cap_depth` index bits select a
    /// cap entry; the rest steer the path).
    pub cap_depth: u32,
    /// Path steps below the cap: `log_encode_len − cap_depth`.
    pub path_levels: u32,
    /// Queries the opening actually samples.
    pub queries: u32,
}

impl MerkleDims {
    /// A path of `path_levels` steps below a cap of depth `cap_depth`,
    /// opened at `queries` positions, each axis padded to its `⌈log₂⌉`. A
    /// recorded child's numbers are read off its tape
    /// (`crate::keccak::region::layout::HashLayout::dims`); the cap depth is the PCS's
    /// choice, never derived here.
    pub fn new(cap_depth: usize, path_levels: usize, queries: usize) -> Self {
        MerkleDims {
            log_bits: log2_ceil(DIGEST_BITS) as u32,
            log_levels: log2_ceil(path_levels) as u32,
            log_queries: log2_ceil(queries) as u32,
            cap_depth: cap_depth as u32,
            path_levels: path_levels as u32,
            queries: queries as u32,
        }
    }
}

/// `keccak.m` as a CART file: the linear round map of [`crate::keccak::map`], one
/// $$2^{12} \times 2^{12}$$ instance, no replication, written as the
/// expression that defines it (`docs/matrix-catalog.md` §4.10 holds the
/// expression, `docs/cart-format.md` §5.4 the node kinds), over the blocks
/// `z` (6), `x` (3), `y` (3), low to high ([`crate::keccak::layout::cell`]). It is
/// checked against `crate::keccak::map::row_sources`.
pub fn keccak_m_artifact() -> Result<Vec<u8>, String> {
    use crate::keccak::Lane;
    let err = |e: morps_cart::Error| e.to_string();
    let mut b = Builder::new();
    let blocks = [("z", 6), ("x", 3), ("y", 3)];
    let out = b.space("out_cell", &blocks).map_err(err)?;
    let inp = b.space("in_cell", &blocks).map_err(err)?;

    let live = b.run_list(&(0..5u32).map(|y| (8 * y, 5, 8 * y)).collect::<Vec<_>>());
    let iz = b.id();
    let identity = b.kron(live, iz, 1, 1);
    let ones_y = b.outer(&[(0, 5)], &[(0, 5)]);
    let c_minus = b.run_list(&[(0, 1, 4), (1, 4, 0)]);
    let c_plus = b.run_list(&[(0, 4, 1), (4, 1, 0)]);
    let rot_z = b.rot(0, 1);
    let left = b.kron(c_minus, iz, 1, 1);
    let left = b.kron(ones_y, left, 2, 2);
    let right = b.kron(c_plus, rot_z, 1, 1);
    let right = b.kron(ones_y, right, 2, 2);
    let columns = b.sum(left, right);
    let theta = b.sum(identity, columns);

    let amounts: Vec<u32> = (0..64)
        .map(|word| {
            let (x, y) = (word & 7, word >> 3);
            if x < 5 && y < 5 { Lane::xy(x, y).rho() } else { 0 }
        })
        .collect();
    let rho = b.rot_table(0, &amounts);
    let rho_theta = b.relabel(rho, theta, 0, 3);
    let pi_runs: Vec<(u32, u32, u32)> = (0..5u32)
        .flat_map(|y| {
            (0..5u32).map(move |x| {
                let u = (x + 3 * y) % 5;
                (x + 8 * y, 1, u + 8 * x)
            })
        })
        .collect();
    let pi = b.run_list(&pi_runs);
    let root = b.relabel(pi, rho_theta, 1, 2);

    b.matrix(KECCAK_M, out, inp, &[], root).map_err(err)?;
    Ok(b.build())
}

// ------------------------------------------ the deferred constants

/// `region::fixed`'s deferred constants as CART vectors: one one-column
/// matrix per vector, in [`crate::keccak::region::fixed::vectors`]' order: for a
/// layout carrying its transcript's schedule, `region.fixed.framing` and
/// `region.fixed.label`.
///
/// A vector's identity is the CART content hash of the matrix emitted here
/// ([`crate::keccak::region::fixed::FixedVector::digest`]): a decider resolves a
/// `keccak.fixed_contract` call's hash through its matrix store
/// (`docs/recursion.md` §4.5). The row space is `X`'s index,
/// `("cell", 12), ("instance", ν)` (a row is `cell + 4096·instance`,
/// `docs/selector-level.md` §5); the column space is one wide
/// ([`morps_cart::Builder::vector`]).
#[cfg(any(test, feature = "testing"))]
pub fn fixed_vectors_artifact(layout: &crate::keccak::region::layout::HashLayout) -> Result<Vec<u8>, String> {
    file_vectors_artifact(&crate::keccak::region::fixed::vectors(layout))
}

/// `fixed_vectors_artifact` over vectors already built: a child's, whose
/// layout the parent does not hold (`docs/recursion.md`
/// §4.1).
pub fn file_vectors_artifact(file: &[crate::keccak::region::fixed::FixedVector]) -> Result<Vec<u8>, String> {
    let items: Vec<VectorColumn<'_>> = file.iter().map(VectorColumn::of).collect();
    vectors_artifact(&items)
}

/// One deferred vector as the factors its column is
/// (`docs/recursion.md` §4.1, [`crate::keccak::region::fixed::VectorShape`]);
/// the emitter walks the factors, never the `2^(ν + 12)` column.
#[derive(Clone, Copy, Debug)]
pub(crate) struct VectorColumn<'a> {
    /// The matrix's name, which is the vector's.
    pub name: &'a str,
    /// The instance axis's width; the column has `2^(nu + 12)` rows.
    pub nu: usize,
    /// The factors.
    pub shape: &'a crate::keccak::region::fixed::VectorShape,
}

impl<'a> VectorColumn<'a> {
    /// A [`crate::keccak::region::fixed::FixedVector`]'s factors, borrowed.
    pub(crate) fn of(v: &'a crate::keccak::region::fixed::FixedVector) -> Self {
        Self { name: &v.name, nu: v.lg - STATE_VARS, shape: &v.shape }
    }
}

/// [`fixed_vectors_artifact`] from the factored form (what
/// [`crate::keccak::region::fixed::vectors`] calls to compute the digests). Each
/// vector is one matrix whose body is the factors: per-instance rows, a
/// `Sum` over the distinct in-block patterns of products
/// `Kron(Outer(instances, {0}), Outer(pattern, {0}))`
/// (`docs/matrix-catalog.md`).
pub(crate) fn vectors_artifact(items: &[VectorColumn<'_>]) -> Result<Vec<u8>, String> {
    let err = |e: morps_cart::Error| e.to_string();
    let mut b = Builder::new();
    for it in items {
        let sv = STATE_VARS as u32;
        if it.nu + STATE_VARS > 31 {
            return Err(format!("a vector over 2^{} rows does not fit a u32 index", it.nu + STATE_VARS));
        }
        // Block 0 is the low bits: a row is `cell + 2^12 · instance`.
        let rows = b.space(it.name, &[("cell", sv), ("instance", it.nu as u32)]).map_err(err)?;
        let cols = b.space("column", &[("value", 0)]).map_err(err)?;
        let body = column_expression(&mut b, it);
        b.matrix(it.name, rows, cols, &[], body).map_err(err)?;
    }
    Ok(b.build())
}

/// Half-open ranges, of cells or of instances.
type Ranges = Vec<(u32, u32)>;

/// The cells of an in-block table, as ascending half-open ranges.
fn cell_ranges(block: &CellSet) -> Vec<(u32, u32)> {
    let mut out: Vec<(u32, u32)> = Vec::new();
    for c in block.ones() {
        match out.last_mut() {
            Some((_, hi)) if *hi == c as u32 => *hi += 1,
            _ => out.push((c as u32, c as u32 + 1)),
        }
    }
    out
}

/// One product `Kron(Outer(H, {0}), Outer(p, {0}))`: `lo` on the cell block,
/// `hi` on the instance block and the one column.
fn product(b: &mut Builder, instances: &[(u32, u32)], pattern: &[(u32, u32)]) -> NodeId {
    let lo = b.outer(pattern, &[(0, 1)]);
    let hi = b.outer(instances, &[(0, 1)]);
    b.kron(hi, lo, 1, 0)
}

/// [`vectors_artifact`]'s body for one vector.
///
/// Patterns are sorted by their ranges and the `Sum` is right-nested, which
/// is the expression the catalog pins; a vector with no one is the empty
/// `Csr`, the zero matrix's one encoding.
fn column_expression(b: &mut Builder, it: &VectorColumn<'_>) -> NodeId {
    use crate::keccak::region::fixed::VectorShape;
    let VectorShape { window, instances, rows } = it.shape;
    let mut by_pattern: std::collections::BTreeMap<Ranges, Ranges> = Default::default();
    for (&h, row) in instances.iter().zip_eq(rows) {
        let pattern = cell_ranges(&crate::keccak::region::fixed::row_block(window, row));
        if pattern.is_empty() {
            continue;
        }
        by_pattern.entry(pattern).or_default().push((h as u32, h as u32 + 1));
    }
    let terms: Vec<(Ranges, Ranges)> = by_pattern.into_iter().collect();
    let mut products: Vec<NodeId> = terms.iter().map(|(pattern, instances)| product(b, instances, pattern)).collect();
    let Some(mut acc) = products.pop() else {
        return b.csr(STATE_VARS as u32 + it.nu as u32, &[]);
    };
    while let Some(next) = products.pop() {
        acc = b.sum(next, acc);
    }
    acc
}

/// The content hashes of [`vectors_artifact`]'s matrices, in the same
/// order: a deferred vector's identity, read off the one encoding.
pub(crate) fn vector_digests(items: &[VectorColumn<'_>]) -> Vec<[u8; 32]> {
    let bytes = morps_cart::AlignedBytes::from_slice(&vectors_artifact(items).expect("fixed vectors: the shape's constants are a CART file"));
    let artifact = morps_cart::Artifact::parse(&bytes).expect("what we just emitted parses");
    (0..items.len() as u32).map(|id| artifact.matrix(id).expect("one matrix per vector").content_hash()).collect()
}

// ------------------------------------------------ the unpack matrix

/// The CART name of the unpack matrix that makes `X` virtual
/// ([`crate::keccak::dense::dense_gather_artifact_in`]).
pub const X_GATHER: &str = "keccak.x_gather";
