//! The zk-Ligero salted commitment: `n_rows × K` message cells, row-major,
//! `K = live_cols + q_len`.
//!
//! The logical columns are the witness region then the mask region (empty
//! in a [`Layout::plain`]): the pad block with `ζ` at its position 0, after
//! any idle columns, then `Z₁`, `Z₂`, on the support rows, and the random
//! row last (`docs/zk-lincheck.md` §1). They map to coefficient positions
//! around the aligned query-padding block that follows the witness
//! ([`Layout::phys`], [`Layout::q_block_start`]; `docs/zk-lincheck.md`
//! §4.3). Rows are encoded with the coset-domain additive NTT; the leaf at
//! position `p` hashes column `p` with its salt in the side channel
//! (`column_leaf_hash`), and the commitment is the cap at
//! [`Layout::cap_depth`] (`docs/pcs-interface.md` §4.3). What the commit
//! holds, chunk by chunk, is `docs/pcs-interface.md` §7.

use morps_field::F128;
use morps_field::ZipEq;
use morps_hash::Digest as Hash;
use morps_hash::merkle as mkl;
use morps_hash::prg::{PrgStream, ProverSeed};
use morps_ntt::{AdditiveNttF128 as AdditiveNtt, Block};

use super::layout::{Layout, R2_ADJUST_ROW, R3_ADJUST_ROW};
use morps_artifact::leaf::orbit_check;
use morps_core::query::ColumnData;
use morps_hash::SALT_BYTES;

/// Allocate a `Vec<T>` of length `n` whose contents are not
/// zero-initialized; the caller must write every slot before reading it.
///
/// SAFETY contract: reading uninitialized memory is UB regardless of valid
/// bit patterns; every slot is written before any read (see the call site).
/// `T: Copy` implies no Drop, so leaked uninit elements are a no-op.
#[allow(clippy::uninit_vec, reason = "the commit writes every slot before reading; zeroing first costs a pass")]
fn alloc_uninit_vec<T: Copy>(n: usize) -> Vec<T> {
    let mut v: Vec<T> = Vec::with_capacity(n);
    // SAFETY: capacity == n just allocated; T: Copy (no Drop); caller
    // upholds write-before-read.
    unsafe {
        v.set_len(n);
    }
    v
}

/// The committed message cells, `n_rows × msg_len`, row-major.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cells {
    msg_len: usize,
    cells: Vec<F128>,
}

impl Cells {
    /// All zero, for the layout's `n_rows × msg_len` grid.
    fn zeroed(layout: &Layout) -> Self {
        let k = layout.msg_len();
        Cells { msg_len: k, cells: vec![F128::ZERO; layout.n_rows * k] }
    }

    /// Row `r`.
    #[inline]
    pub fn row(&self, r: usize) -> &[F128] {
        let k = self.msg_len;
        &self.cells[r * k..(r + 1) * k]
    }

    /// Cell `(r, j)`.
    #[inline]
    pub fn get(&self, r: usize, j: usize) -> F128 {
        self.cells[r * self.msg_len + j]
    }

    /// Set cell `(r, j)` to `v`.
    fn set(&mut self, r: usize, j: usize, v: F128) {
        self.cells[r * self.msg_len + j] = v;
    }

    /// Add `v` into cell `(r, j)`.
    fn add(&mut self, r: usize, j: usize, v: F128) {
        self.cells[r * self.msg_len + j] += v;
    }
}

/// Prover-side state after commit.
pub struct Committed {
    pub layout: Layout,
    /// Cap depth the commitment was formed at.
    pub cap_depth: usize,
    /// Row-major message cells, `n_rows × msg_len` ([`Cells`]). No codeword is
    /// held (`docs/pcs-interface.md` §7): the commit encodes a chunk of
    /// coset blocks at a time ([`Chunks`]) and on it a tile of rows at a time
    /// ([`TILE_ROWS`]) into the chunk's open leaf hashers, and the opening
    /// re-encodes the same tiles on the chunks holding its positions
    /// ([`Committed::columns`]).
    pub cells: Cells,
    /// `(row_start, lanes)` per encoding tile, ascending, in descending
    /// power-of-two lane counts of at most [`TILE_ROWS`].
    pub tiles: Vec<(usize, usize)>,
    /// The `pcs.salt` stream unread: the leaf salts, position by position,
    /// are its bytes, drawn at the commit and re-read at the opening
    /// ([`Committed::salts_at`], `docs/pcs-interface.md` §7).
    salt: PrgStream,
    /// The flat tree from depth [`Committed::held`] above the leaves up, the
    /// tree over the roots of the aligned `2^held`-leaf subtrees; the
    /// opening rebuilds the subtrees it reaches (`docs/pcs-interface.md` §7).
    pub tree: Vec<Hash>,
    /// The commitment: the `2^cap_depth` digests at the cap depth, left to
    /// right.
    pub cap: Vec<Hash>,
}

/// Absorb a symbol slice into a streaming leaf hash, zero-copy
/// ([`F128::as_bytes`]).
fn absorb_symbols(h: &mut mkl::LeafHasher, symbols: &[F128]) {
    h.absorb(F128::as_bytes(symbols));
}

/// The leaf hash of a column: the symbols as payload ([`absorb_symbols`]),
/// with the salt in the hash's side
/// channel ([`mkl::LeafHasher::new_salted`], `docs/hash-function.md` §4.1),
/// so a hiding leaf costs the plain leaf's blocks. With
/// [`Layout::salt_bytes`] zero there is no salt: binding, not hiding. The
/// commitment's tests' reference; the verifier hashes a column in its query set
/// (`morps_core::query::check`).
#[cfg(test)]
pub(crate) fn column_leaf_hash(layout: &Layout, salt: &[u8; SALT_BYTES], symbols: &[F128]) -> Hash {
    let mut h = leaf_hasher(layout, salt);
    absorb_symbols(&mut h, symbols);
    h.finish()
}

/// A leaf hasher for this layout, salted with a mask region, declaring the
/// symbols' byte count.
fn leaf_hasher(layout: &Layout, salt: &[u8; SALT_BYTES]) -> mkl::LeafHasher {
    let len = layout.leaf_symbol_bytes();
    if layout.salt_bytes == 0 { mkl::LeafHasher::new(len) } else { mkl::LeafHasher::new_salted(len, salt) }
}

/// Encode one message row (any length `K < N`) into a zeroed length-`N`
/// buffer, skipping the leading NTT layers: with the high half of a
/// (sub-)block zero, the butterfly `(u, 0) ↦ (u, u)` is a copy independent
/// of the twiddle (so it holds on the coset), for the first `⌊log₂(N/K)⌋`
/// layers; the `[msg ‖ zeros]` block is replicated that many times and the
/// transform starts at that layer. The commitment's tests' reference, and
/// Lemma A's (`protocol::mask_rank::sample_padding_rank`); the verifier
/// encodes through `pcs.encode` (`morps_core::code::OpeningCode`).
#[cfg(any(test, feature = "testing"))]
pub fn encode_row(ntt: &AdditiveNtt, msg: &[F128], buf: &mut [F128]) {
    let (k_len, n_len) = (msg.len(), buf.len());
    debug_assert!(k_len < n_len && n_len.is_power_of_two());
    let skip = (n_len / k_len).ilog2() as usize;
    if skip == 0 {
        buf[..k_len].copy_from_slice(msg);
        for slot in buf[k_len..].iter_mut() {
            *slot = F128::ZERO;
        }
        ntt.forward_transform(buf);
        return;
    }
    let block = n_len >> skip;
    for b in 0..(1usize << skip) {
        let chunk = &mut buf[b * block..(b + 1) * block];
        chunk[..k_len].copy_from_slice(msg);
        for slot in chunk[k_len..].iter_mut() {
            *slot = F128::ZERO;
        }
    }
    ntt.forward_transform_interleaved_block_from_layer(buf, 1, Block::WHOLE, skip);
}

/// Row parity `g_x` (order-invariant popcount parity of the row index).
pub fn row_parity(x: usize) -> bool {
    (x.count_ones() & 1) == 1
}

/// Commit. `witness` is row-major `support_rows() × wit_cols`; every mask
/// region cell is sampled from a stream of `seed` ([`commit_from`]).
#[cfg(test)]
pub fn commit(layout: &Layout, witness: &[F128], n_queries: usize, seed: &ProverSeed) -> Committed {
    assert_eq!(witness.len(), layout.support_rows() * layout.wit_cols, "witness shape");
    commit_from(layout, |r, c| witness[r * layout.wit_cols + c], n_queries, seed)
}

/// [`commit`] with the witness read rather than handed over
/// (`docs/pcs-interface.md` §7): `witness(r, c)` is support row
/// `r`'s cell at column `c`, read once into [`Committed::cells`].
///
/// **The randomness**: each purpose reads its own labelled stream of
/// `seed` (`morps_hash::prg`) — `pcs.mask` the mask columns `Z₁, Z₂`,
/// `pcs.pad` the pad block `π`, `pcs.random_row` the random row `R`,
/// `pcs.query_pad` the query padding, `pcs.salt` the leaf salts — so no
/// purpose's draws move another's.
pub fn commit_from(layout: &Layout, witness: impl Fn(usize, usize) -> F128 + Sync, n_queries: usize, seed: &ProverSeed) -> Committed {
    layout.validate();
    assert!(n_queries >= 1, "query count (D1)");
    // The `q` budget is the mask region's: `q` uniform symbols per row
    // are what let `n_queries` columns be opened without leaking. With
    // no region there is nothing to spend and no ceiling.
    assert!(!layout.masks() || n_queries + layout.sample_values() <= layout.q, "query count and the samples' row values (D1)");
    let n = layout.n_rows;
    let support = layout.support_rows();

    let msg_len = layout.msg_len();
    let cw_len = layout.codeword_len();
    morps_core::probe::mark("pcs.commit.grid");
    let mut cells = Cells::zeroed(layout);

    // Witness region. The q-block sits just past it, so `phys` is the
    // identity here at every ordinary shape (and everywhere when there
    // is no block); only the tiny fallback shapes make it skip.
    {
        use rayon::prelude::*;
        cells.cells.par_chunks_mut(msg_len).take(support).enumerate().for_each(|(r, row)| {
            for c in 0..layout.wit_cols {
                row[layout.phys(c)] = witness(r, c);
            }
        });
    }

    // The mask region, all of it or none of it. What follows is the
    // only randomness the commitment draws into the grid, so an empty
    // region makes `commit` a deterministic function of the witness —
    // which is what `plain_is_not_hiding` asserts out loud.
    if layout.masks() {
        // **The mask columns**: every support-row cell of `Z₁` and `Z₂`
        // uniform in `L`, the hypothesis the staircase theorem asks for on
        // every support row (`docs/zk-lincheck.md` §4.4).
        let (z1, z2) = (layout.phys(layout.z1_col()), layout.phys(layout.z2_col()));
        let mut rng = seed.stream("pcs.mask");
        for r in 0..support {
            cells.set(r, z1, rng.f128());
            cells.set(r, z2, rng.f128());
        }
        // **The conditioning, one cell per constraint.** R2 is
        // `Σ_x Z₁(x) = 0` and R3 is `Σ_x g_x·Z₂(x) = 0`; each is enforced
        // on the cell of one support row of that constraint's own support
        // — row 0 for R2 and row 1 for R3, which has odd parity. The
        // correction `δ` is the sum the constraint must cancel, and adding
        // it to the cell sets that cell to everything else in the sum.
        let (r2, r3) = (R2_ADJUST_ROW, R3_ADJUST_ROW);
        debug_assert!(row_parity(r3), "R3's row must be in R3's support");
        let mut delta_z1 = F128::ZERO;
        let mut delta_gz2 = F128::ZERO;
        for r in 0..support {
            delta_z1 += cells.get(r, z1);
            if row_parity(r) {
                delta_gz2 += cells.get(r, z2);
            }
        }
        // ⇒ Σ_x Z₁(x) = 0 and Σ_x g_x·Z₂(x) = 0.
        cells.add(r2, z1, delta_z1);
        cells.add(r3, z2, delta_gz2);

        // The pad block: 127 **uniform `L`-valued** cells `π_j`,
        // `j ≥ 1`, and at position 0 ζ carrying their inverse-Frobenius
        // sum (`docs/packing-field.md` §3.1). `π_j` adds straight into
        // orbit value `t_j`, so the block is a one-time pad of the sent
        // `t` outright — nothing conditions it, and the pad's own
        // contribution to `Σ_{j≥1} t_j^{2^{-j}}` is exactly
        // `Σ_{j≥1} π_j^{2^{-j}}`, which is what ζ cancels. R1′,
        // `Σ_{j≥1} π_j^{2^{-j}} + ζ = 0`, holds by this construction.
        //
        // The block is the aligned `2^a × 2^{7−a}` sub-grid of the mask
        // columns ([`Layout::pad_cell`], [`Layout::zeta_cell`]).
        let mut pad = vec![F128::ZERO; layout.pad_cells_count()];
        let mut rng = seed.stream("pcs.pad");
        for (j, pj) in pad.iter_mut().enumerate().map(|(i, p)| (i + 1, p)) {
            let (r, c) = layout.pad_cell(j);
            *pj = rng.f128();
            cells.set(r, layout.phys(c), *pj);
        }
        let (zr, zc) = layout.zeta_cell();
        // `orbit_check` *is* `Σ_{j≥1} π_j^{2^{-j}}`, the same Horner chain
        // the verifier's derivation runs — one implementation, read here
        // over the pad and there over `t`.
        cells.set(zr, layout.phys(zc), orbit_check(&morps_cart::affine::Native, &pad));

        // The random row: uniform on every **live** cube column (an idle
        // alignment column has no coefficient to fill). It is the last
        // committed row, hence above the `P`-rows, an `L`-row
        // (`docs/packing-field.md` §2).
        let rr = layout.random_row().expect("a mask region has a random row");
        debug_assert!(rr >= layout.p_rows(), "the random row is an L-row");
        let mut rng = seed.stream("pcs.random_row");
        for c in 0..layout.cube_cols() {
            if layout.is_live(c) {
                cells.set(rr, layout.phys(c), rng.f128());
            }
        }

        // Query padding: `q_len` uniform symbols per row in the block —
        // its aligned core of `q` and the rounding after it
        // (`docs/zk-lincheck.md` §4.3). The GRS argument is per row; the
        // rounding's coefficients are more independent uniform noise,
        // which it is indifferent to.
        let qb = layout.q_block_start();
        let mut rng = seed.stream("pcs.query_pad");
        for r in 0..n {
            for c in qb..qb + layout.q_len() {
                cells.set(r, c, rng.f128());
            }
        }
    }

    // Coset-domain encoding with the interleaved NTT, a chunk of the
    // codeword at a time ([`Chunks`]) and on it a tile of rows at a time
    // ([`TILE_ROWS`], [`TileEncoder`]): each tile position-major so twiddle
    // loads amortize across its lanes; the leading ⌊log₂(N/K)⌋ layers are
    // replicated copies as in [`encode_row`].
    morps_core::probe::mark("pcs.commit.encode");

    // Salted leaves: leaf p = salt_p ‖ column p (one symbol per row), the
    // salts read from their own stream (`pcs.salt`) a chunk at a time, in
    // position order ([`draw_salts`]).
    let salt = seed.stream("pcs.salt");
    let mut rng = salt.clone();
    let cap_depth = layout.cap_depth(n_queries);
    let held = held_depth(layout, cap_depth);

    // **A chunk at a time, a group of tiles at a time, absorbed and
    // forgotten** (`docs/pcs-interface.md` §7): for each chunk of the
    // codeword, one leaf hasher per position of the chunk stays open across
    // the tile groups, and a group's symbols at a position are the next
    // runs of that leaf's preimage — the rows in order, and a leaf hash is
    // segmentation-invariant (`mkl::LeafHasher`), so the digests are those
    // of the whole column hashed at once. After the last group the chunk's
    // leaves are finished straight into the tree's leaf level and the next
    // chunk starts. No codeword outlives its group, and no hasher its
    // chunk.
    //
    // **The declared length is the symbols'.** A salt is not payload:
    // it is scheduled into the leaf's side channel at construction
    // ([`leaf_hasher`], `column_leaf_hash`), which costs no block.
    //
    // Rayon's GLOBAL pool, not a private one: one pool, no size threshold,
    // no `install`. The chunks run one
    // after another; the parallelism is inside each: a group's tiles are
    // encoded concurrently (and each tile's transform splits further when
    // it is large), and its hashers run in parallel.
    use rayon::prelude::*;
    let tiles = row_tiles(n);
    let mut enc = TileEncoder::new(layout, &cells, &tiles);
    let len = enc.chunks.len();
    let (mut leaves, mut salts) = (vec![[0u8; 32]; len], vec![[0u8; SALT_BYTES]; len]);
    let tree = mkl::tree_with_leaves(cw_len >> held, |roots| {
        for (c, roots) in roots.chunks_mut(len >> held).enumerate() {
            draw_salts(layout, &mut rng, &mut salts);
            // Two neighbouring positions a hasher, fed in lockstep, so their
            // permutations run as pairs (`mkl::LeafPair`); an odd last
            // position alone.
            let mut pairs: Vec<mkl::LeafPair> =
                salts.as_chunks::<2>().0.iter().map(|[a, b]| mkl::LeafPair::new(leaf_hasher(layout, a), leaf_hasher(layout, b))).collect();
            let mut lone = (len % 2 == 1).then(|| leaf_hasher(layout, &salts[len - 1]));
            enc.chunk(c, Reach::Every, |group| {
                pairs.par_iter_mut().with_min_len(64).enumerate().for_each(|(q, h)| {
                    for &(_, lanes, b) in group {
                        let (x, y) = (2 * q * lanes..(2 * q + 1) * lanes, (2 * q + 1) * lanes..(2 * q + 2) * lanes);
                        h.absorb(F128::as_bytes(&b[x]), F128::as_bytes(&b[y]));
                    }
                });
                if let Some(h) = lone.as_mut() {
                    let p = len - 1;
                    for &(_, lanes, b) in group {
                        absorb_symbols(h, &b[p * lanes..(p + 1) * lanes]);
                    }
                }
            });
            pairs.into_par_iter().zip_eq(leaves.par_chunks_mut(2)).with_min_len(64).for_each(|(h, leaf)| leaf.copy_from_slice(&h.finish()));
            if let Some(h) = lone {
                leaves[len - 1] = h.finish();
            }
            roots.par_iter_mut().zip_eq(leaves.par_chunks(1 << held)).with_min_len(64).for_each(|(root, sub)| {
                // The subtree on the stack: one a root, in a pool's task.
                let mut tree = [[0u8; 32]; (2 << UNHELD_LEVELS) - 1];
                let tree = &mut tree[..2 * sub.len() - 1];
                tree[..sub.len()].copy_from_slice(sub);
                mkl::fold_levels(tree);
                *root = *tree.last().expect("a subtree has a root");
            });
        }
        morps_core::probe::mark("pcs.commit.merkle");
    });
    drop((enc, leaves, salts));
    // The commitment is the cap itself, at the depth pinned by the query
    // count: no binary root, and no hash of the cap.
    let cap = mkl::merkle_cap(&tree, cw_len >> held, cap_depth);

    Committed { layout: layout.clone(), cap_depth, cells, tiles, salt, tree, cap }
}

/// Levels of the Merkle tree above the leaves that the commitment does not
/// hold ([`Committed::tree`]) (`docs/pcs-interface.md` §7). A tree whose cap sits lower holds
/// from the cap.
const UNHELD_LEVELS: usize = 3;

/// The depth above the leaves [`Committed::tree`] starts at.
fn held_depth(layout: &Layout, cap_depth: usize) -> usize {
    UNHELD_LEVELS.min(layout.log_domain - cap_depth)
}

/// The next `out.len()` leaf salts from the `pcs.salt` stream `rng`. With
/// `salt_bytes = 0` they are zero and nothing is drawn: not drawn, not
/// hashed, not sent.
fn draw_salts(layout: &Layout, rng: &mut PrgStream, out: &mut [[u8; SALT_BYTES]]) {
    if layout.salt_bytes != 0 {
        out.iter_mut().for_each(|s| rng.fill_bytes(s));
    }
}

/// Rows per encoding tile (`docs/pcs-interface.md` §7): the lanes of
/// one interleaved transform. The commit encodes a group of tiles
/// ([`GROUP_ROWS`]) at once on one chunk of the codeword ([`Chunks`]) into
/// that chunk's open leaf hashers, and the opening re-encodes the same
/// tiles. A power of two, as the interleaved transform's lane count must
/// be. Off a carry-less multiply a tile is a whole group, so a twiddle's
/// run is long enough for its product tables (`morps_field::cmul`).
pub const TILE_ROWS: usize = if morps_field::cmul::SOFTWARE { 64 } else { 16 };

/// Rows a tile group closes at (`docs/pcs-interface.md` §7): the tiles
/// encoded concurrently on a chunk, in row order, before their symbols are
/// absorbed. Rows left over after a full group that make less than a
/// whole tile join it rather than run as a group of their own, so a group
/// holds at most `GROUP_ROWS + TILE_ROWS − 1` rows and costs 16 bytes a
/// row a chunk position; concurrency across a group's tiles is what keeps
/// a chunk's small transforms busy at many threads.
const GROUP_ROWS: usize = 64;

/// Log₂ of the fewest positions an encoding chunk holds ([`Chunks`]): below
/// `2^12` positions a 16-row tile's interleaved transform runs serial
/// (`morps_ntt`'s parallel floor), so a smaller chunk would trade the
/// commit's thread scaling for memory that is already small.
const CHUNK_LOG_FLOOR: usize = 12;

/// **How the codeword is cut for encoding** (`docs/pcs-interface.md` §4.3,
/// §7): the message (`K` symbols) fills a `2^{d−s}`-position block,
/// `s = ⌊log₂(2^d/K)⌋`, which the first `s` layers replicate into the codeword's
/// `2^s` coset blocks ([`encode_row`]); from layer `s` on each block's
/// symbols depend on that block alone. A chunk is `2^{s−layer}` of those
/// blocks, block `c` of transform layer `layer`, and the commit encodes and
/// hashes one chunk entirely before the next.
///
/// `layer` is `s`, one coset block a chunk, unless that block is under
/// `2^CHUNK_LOG_FLOOR` positions, when a chunk is the fewest blocks that
/// reach it (`layer = max(0, d − CHUNK_LOG_FLOOR)`). With `H` the size of
/// a `mkl::LeafHasher` (288 bytes), the commit's transient — a chunk's leaf
/// hashers and one tile group — is then at most
/// `(H + 16·GROUP_ROWS)·max(2^{d−s}, 2^CHUNK_LOG_FLOOR)` bytes, and
/// `(H + 16·R)` a chunk position when the `R` committed rows fit one group;
/// the whole codeword at once would take `(H + 16·TILE_ROWS)·2^d`.
#[derive(Clone, Copy, Debug)]
struct Chunks {
    /// `s`: the replicated layers, where every transform starts.
    skip: usize,
    /// The transform layer a chunk is a block of: `2^layer` chunks.
    layer: usize,
    /// `d`: the codeword's log length.
    log_domain: usize,
}

impl Chunks {
    fn of(layout: &Layout) -> Self {
        let skip = (layout.codeword_len() / layout.msg_len()).ilog2() as usize;
        let log_domain = layout.log_domain;
        Chunks { skip, layer: skip.min(log_domain.saturating_sub(CHUNK_LOG_FLOOR)), log_domain }
    }

    /// Positions a chunk.
    fn len(&self) -> usize {
        1usize << (self.log_domain - self.layer)
    }

    fn count(&self) -> usize {
        1usize << self.layer
    }

    /// Chunk `c` as the transform's block.
    fn block(&self, c: usize) -> Block {
        Block { layer: self.layer, index: c }
    }
}

/// The rows split into descending power-of-two lane counts of at most
/// [`TILE_ROWS`], `(row_start, lanes)`, in row order. A row's codeword does
/// not depend on its tile.
fn row_tiles(n: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let (mut start, mut rem) = (0usize, n);
    while rem > 0 {
        let lanes = (1usize << (usize::BITS - 1 - rem.leading_zeros())).min(TILE_ROWS);
        out.push((start, lanes));
        start += lanes;
        rem -= lanes;
    }
    out
}

/// The tiles cut into groups of consecutive tiles of at most [`GROUP_ROWS`]
/// rows, as ranges of `tiles` — except that the rows after the last full
/// group, when they make less than one whole tile ([`TILE_ROWS`]), join it:
/// alone they would be a group of a tile or two, whose transform would
/// run with the pool idle (73 rows are 64 + 9, not a group of 9).
fn tile_groups(tiles: &[(usize, usize)]) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let (mut first, mut rows) = (0, 0);
    let mut left: usize = tiles.iter().map(|t| t.1).sum();
    for (i, t) in tiles.iter().enumerate() {
        if rows + t.1 > GROUP_ROWS && left >= TILE_ROWS {
            out.push(first..i);
            (first, rows) = (i, 0);
        }
        rows += t.1;
        left -= t.1;
    }
    if first < tiles.len() {
        out.push(first..tiles.len());
    }
    out
}

/// **The tiles' codewords a chunk and a group at a time** ([`Chunks`],
/// [`GROUP_ROWS`]): a group's tiles are encoded on one chunk concurrently
/// and handed to the visitor together, in row order. It holds one buffer,
/// the widest group's rows times a chunk.
struct TileEncoder<'a> {
    cells: &'a Cells,
    tiles: &'a [(usize, usize)],
    groups: Vec<std::ops::Range<usize>>,
    msg_len: usize,
    chunks: Chunks,
    ntt: AdditiveNtt,
    buf: Vec<F128>,
}

impl<'a> TileEncoder<'a> {
    fn new(layout: &Layout, cells: &'a Cells, tiles: &'a [(usize, usize)]) -> Self {
        let chunks = Chunks::of(layout);
        let groups = tile_groups(tiles);
        // The most rows any one group holds.
        let widest = groups.iter().map(|g| tiles[g.clone()].iter().map(|t| t.1).sum::<usize>()).max().unwrap_or(0);
        TileEncoder {
            cells,
            tiles,
            groups,
            msg_len: layout.msg_len(),
            chunks,
            ntt: AdditiveNtt::standard_coset(layout.log_domain),
            // Uninitialized: [`fill_tile`] and the transform write every
            // element of a tile's region before any read.
            buf: alloc_uninit_vec(widest * chunks.len()),
        }
    }

    /// Every tile's symbols on chunk `c`, a group at a time in row order,
    /// each group handed to `visit` as its tiles' `(row_start, lanes,
    /// symbols)`: `lanes·len` symbols, position-major over the chunk's own
    /// positions (symbol `(start + l, c·len + p)` at `p·lanes + l`). `reach`
    /// says which of the chunk's positions `visit` may read.
    fn chunk(&mut self, c: usize, reach: Reach<'_>, mut visit: impl FnMut(&[(usize, usize, &[F128])])) {
        use rayon::prelude::*;
        let (k, ch) = (self.msg_len, self.chunks);
        let (at, len, rep) = (ch.block(c), ch.len(), ch.skip - ch.layer);
        let (cells, ntt) = (self.cells, &self.ntt);
        for g in &self.groups {
            let mut fb = &mut self.buf[..];
            let mut jobs: Vec<(usize, usize, &mut [F128])> = Vec::with_capacity(g.len());
            for &(start, lanes) in &self.tiles[g.clone()] {
                let (b, rest) = std::mem::take(&mut fb).split_at_mut(lanes * len);
                fb = rest;
                jobs.push((start, lanes, b));
            }
            jobs.par_iter_mut().for_each(|(start, lanes, b)| {
                let (start, lanes) = (*start, *lanes);
                let rows = &cells.cells[start * k..(start + lanes) * k];
                fill_tile(k, rows, lanes, rep, b);
                match reach {
                    Reach::Every => ntt.forward_transform_interleaved_block_from_layer(b, lanes, at, ch.skip),
                    Reach::At(ps) => ntt.forward_transform_interleaved_block_at_from_layer(b, lanes, at, ch.skip, ps),
                }
            });
            let group: Vec<(usize, usize, &[F128])> = jobs.iter().map(|(start, lanes, b)| (*start, *lanes, &b[..])).collect();
            visit(&group);
        }
    }
}

/// Which of a chunk's symbols a [`TileEncoder::chunk`] pass computes.
#[derive(Clone, Copy)]
enum Reach<'a> {
    /// Every position: the commit hashes them all.
    Every,
    /// The chunk's positions given (ascending, its own indices) and no
    /// other: the opening's columns. A transform for a few positions skips
    /// most of the deep layers' blocks, and the other symbols are left
    /// part-way.
    At(&'a [usize]),
}

/// One tile's transform input on a chunk: `lanes` row-major message rows of
/// `msg_len` cells (`rows`), zero-extended to the first `2^{d−s}`-point
/// coset block position-major, and that block replicated over the chunk's
/// `rep` layers the transform then skips ([`encode_row`]; the chunk is
/// `2^rep` coset blocks, each holding the same message). Every element of
/// `buf` is written.
fn fill_tile(msg_len: usize, rows: &[F128], lanes: usize, rep: usize, buf: &mut [F128]) {
    use rayon::prelude::*;
    debug_assert_eq!(rows.len(), lanes * msg_len);
    let block = (buf.len() / lanes) >> rep;
    // First block, position-major fill from the row-major cells.
    buf[..block * lanes].par_chunks_mut(lanes).with_min_len(256).enumerate().for_each(|(p, slot)| {
        for (l, cell) in slot.iter_mut().enumerate() {
            *cell = if p < msg_len { rows[l * msg_len + p] } else { F128::ZERO };
        }
    });
    // Replicate the block over the chunk's other coset blocks — in
    // parallel: the copies were a serial memcpy sitting mid-pipeline.
    let blk = block * lanes;
    let (first, rest) = buf.split_at_mut(blk);
    if !rest.is_empty() {
        rest.par_chunks_mut(blk).for_each(|dst| dst.copy_from_slice(first));
    }
}

impl Committed {
    /// The committed rows' symbols at `positions` (ascending), one `Vec` per
    /// position, rows in order: every tile re-encoded from the cells on each
    /// chunk holding a wanted position ([`TileEncoder`]), computing only
    /// those positions ([`Reach::At`]).
    pub fn columns(&self, positions: &[usize]) -> Vec<Vec<F128>> {
        let layout = &self.layout;
        let cw_len = layout.codeword_len();
        debug_assert!(positions.iter().all(|&p| p < cw_len));
        let mut out = vec![vec![F128::ZERO; layout.n_rows]; positions.len()];
        let mut enc = TileEncoder::new(layout, &self.cells, &self.tiles);
        let len = enc.chunks.len();
        let (mut rest, mut cols) = (positions, &mut out[..]);
        for c in 0..enc.chunks.count() {
            let n = rest.partition_point(|&p| p < (c + 1) * len);
            let (mine, later) = rest.split_at(n);
            let (mine_cols, later_cols) = std::mem::take(&mut cols).split_at_mut(n);
            (rest, cols) = (later, later_cols);
            if mine.is_empty() {
                continue;
            }
            let local: Vec<usize> = mine.iter().map(|&p| p - c * len).collect();
            enc.chunk(c, Reach::At(&local), |group| {
                for &(start, lanes, b) in group {
                    for (col, &p) in mine_cols.iter_mut().zip_eq(&local) {
                        col[start..start + lanes].copy_from_slice(&b[p * lanes..(p + 1) * lanes]);
                    }
                }
            });
        }
        out
    }

    /// The depth above the leaves [`Committed::tree`] starts at.
    fn held(&self) -> usize {
        held_depth(&self.layout, self.cap_depth)
    }

    /// The salts at `positions` (ascending), re-read from the `pcs.salt`
    /// stream: the values the commit drew, not new randomness.
    pub(crate) fn salts_at(&self, positions: &[usize]) -> Vec<[u8; SALT_BYTES]> {
        let (mut rng, mut at, mut s) = (self.salt.clone(), 0, [[0u8; SALT_BYTES]]);
        positions
            .iter()
            .map(|&p| {
                for _ in at..=p {
                    draw_salts(&self.layout, &mut rng, &mut s);
                }
                at = p + 1;
                s[0]
            })
            .collect()
    }

    /// Open a batch of positions (strictly ascending, deduplicated) under
    /// the cap convention: columns aligned with the given positions, and
    /// fixed-shape per-query paths up to the cap. The aligned `2^held`-leaf
    /// subtree under each position is rebuilt from its re-encoded columns,
    /// and its path continues in [`Committed::tree`].
    pub fn open_columns(&self, sorted_positions: &[usize]) -> (Vec<ColumnData>, Vec<Hash>) {
        let (layout, held) = (&self.layout, self.held());
        let (cw_len, width) = (layout.codeword_len(), 1usize << held);
        assert!(sorted_positions.iter().all(|&p| p < cw_len));
        let mut blocks: Vec<usize> = sorted_positions.iter().map(|&p| p >> held).collect();
        blocks.dedup();
        let wide: Vec<usize> = blocks.iter().flat_map(|&b| b * width..(b + 1) * width).collect();
        let (salts, mut symbols) = (self.salts_at(&wide), self.columns(&wide));
        let leaves: Vec<Hash> = salts
            .iter()
            .zip_eq(&symbols)
            .map(|(salt, col)| {
                let mut h = leaf_hasher(layout, salt);
                absorb_symbols(&mut h, col);
                h.finish()
            })
            .collect();
        let subtrees: Vec<Vec<Hash>> = leaves.chunks(width).map(mkl::tree_from_leaf_hashes).collect();
        let (mut columns, mut paths) = (Vec::with_capacity(sorted_positions.len()), Vec::new());
        for &p in sorted_positions {
            let (b, at) = (blocks.partition_point(|&b| b < p >> held), p % width);
            paths.extend(mkl::merkle_cap_paths(&subtrees[b], width, 0, &[at]));
            paths.extend(mkl::merkle_cap_paths(&self.tree, cw_len >> held, self.cap_depth, &[p >> held]));
            let i = b * width + at;
            columns.push(ColumnData { salt: salts[i], symbols: std::mem::take(&mut symbols[i]) });
        }
        (columns, paths)
    }
}

#[cfg(test)]
mod tests;
