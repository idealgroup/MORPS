//! The witness-side tables the regions are read from: `X`, `Y` and
//! `Preimages` over the flat index `cell + 4096 · instance`, and the
//! claims a consumer states about a tile ([`TileId`]) of one of them. The
//! prover's and the tests' view: the verifier's side of a region is
//! [`super::Accessor::eval`], and it receives a [`RegionClaim`]'s point and
//! value.
//!
//! All three are bit tables of [`HashLayout::bits`] bits, one bit per
//! `(cell, instance)` of `docs/hash-layout.md` §3's padded instance axis:
//! `X` the permutation inputs (`witness_states`' table,
//! pads zero), `Y = Keccak-f(X)` per instance, and
//! `Preimages = X ⊕ Shift(Y)` (§7.3, the shift [`super::shift`]; its value
//! at pad slots, which no claim pins, §6).
//!
//! Ghost cells (`x ≥ 5` or `y ≥ 5`) are zero in all three tables and are
//! not stored: each table holds the 25 live lanes of an instance
//! ([`PACKED_BLOCK_WORDS`] words in [`Lane`] order, `x + 5y`,
//! [`State::lanes`](crate::keccak::State::lanes)). Every read is of the
//! 64-word table those words stand for, ghosts zero ([`HashTables::bit`],
//! [`HashTables::bits`], [`HashTables::cell_major`],
//! [`HashTables::fold_inputs`]); `HashTables::side_dense` and
//! [`HashTables::inputs_dense`] write it out. [`HashTables::packed`] reads
//! a region as 128-bit field elements
//! ([`morps_core::mle::packing_point`], [`morps_core::mle::packing_scale`];
//! `docs/recursion.md` §1.1).

use morps_field::ZipEq;
use std::sync::OnceLock;

use rayon::prelude::*;

use morps_core::F128;
use morps_core::bits::Bits;
use morps_core::mle::{eval_bits, transpose64};

use super::layout::{HashLayout, Side, TileId};
use crate::keccak::Lane;
use crate::keccak::layout::{BLOCK_CELLS, BLOCK_WORDS, LIVE_CELLS, PACKED_BLOCK_WORDS};
use crate::keccak::sponge::Layout;
use crate::keccak::witness::Permuted;
use morps_cart::affine::Field;

/// Bits of one packed field element — the chunk [`HashTables::packed`]
/// reads and the width the packing point `β` is stated at
/// (`docs/recursion.md` §1.1).
const PACK_BITS: usize = 128;

/// `X`, `Y` and `Preimages` over one layout's instance axis, built once from
/// the padded input table (`witness_states`' first
/// result). `X` and `Y` are a [`Permuted`], which the chain takes over once
/// the region side is done ([`HashTables::into_permuted`]).
#[derive(Clone)]
pub struct HashTables {
    /// Where the regions are — the instance axis and the byte placement.
    pub layout: std::sync::Arc<HashLayout>,
    /// The permutation inputs and their images, live lanes only: bit `flat`
    /// of the 64-word table is [`packed_bit`]`(x, flat)`, lane `l` of
    /// instance `i` at word `25·i + l`. Its zero inputs
    /// are the instances whose `Y` block is [`Self::image_of_zero`]'s.
    perm: Permuted,
    /// `X ⊕ Shift(Y)`, same storage.
    preimages: Vec<u64>,
    /// `Y` transposed to cell-major order, its live cell rows and one
    /// zero row, built on first use by [`HashTables::cell_major`].
    y_cells: OnceLock<Vec<u64>>,
    /// `Preimages` transposed the same way.
    preimages_cells: OnceLock<Vec<u64>>,
    /// `Keccak-f(0)`, a pad's image, as one instance's block.
    image_of_zero: Bits,
    /// The instances whose `Preimages` block is it: at a shifted block, a
    /// zero input after a zero input.
    preimages_at_image: Bits,
}

/// Where one side's table holds a pad's image ([`HashTables::at_image`]):
/// the marked instances (one bit an instance) and the block.
/// A contraction that subtracts the image at the marked instances and adds
/// it back as a constant ([`super::select::p_table`]) is exact for any
/// marked subset.
#[derive(Clone, Copy, Debug)]
pub struct AtImage<'a> {
    /// The marked instances.
    pub instances: &'a Bits,
    /// `Keccak-f(0)` as one instance's block, ghost lanes zero.
    pub block: &'a Bits,
}

impl HashTables {
    /// The three tables of one layout, from its inputs and their images
    /// over the padded axis ([`Permuted::from_records`], the records copied;
    /// `Permuted::new`, each nonzero input permuted once; a pad instance's
    /// input is zero and its image the one constant `Keccak-f(0)`: 640 /
    /// 4,904 of the fixed point's 2,048 / 8,192 instances at `S` / `S₂`).
    ///
    /// # Panics
    ///
    /// If `perm` is not `2^{layout.lay.nu}` instances (every instance of the
    /// padded axis, as `witness_states` returns).
    pub fn new(layout: std::sync::Arc<HashLayout>, perm: Permuted) -> Self {
        let instances = 1usize << layout.lay.nu;
        assert_eq!(perm.nu(), layout.lay.nu, "HashTables: the padded axis is 2^{} instances", layout.lay.nu);
        let (x, y) = (perm.inputs(), perm.images());
        // `Preimages_j = X_j ⊕ Y_{j−1}` at a shifted block, one hash axis
        // back; every other instance keeps `X`.
        let mut preimages = x.to_vec();
        let mut preimages_at_image = Bits::zeros(instances);
        let zero_input = |i: usize| perm.zero_inputs().get(i);
        for (i, prev) in shifted(&layout.lay) {
            let (dst, src) = (i * PACKED_BLOCK_WORDS, prev * PACKED_BLOCK_WORDS);
            for w in 0..PACKED_BLOCK_WORDS {
                preimages[dst + w] ^= y[src + w];
            }
            if zero_input(i) && zero_input(prev) {
                preimages_at_image.set(i);
            }
        }
        let block = crate::keccak::layout::expand_packed_plain(perm.image_of_zero().lanes());
        Self {
            layout,
            perm,
            preimages,
            y_cells: OnceLock::new(),
            preimages_cells: OnceLock::new(),
            image_of_zero: Bits::from_words(block, BLOCK_CELLS),
            preimages_at_image,
        }
    }

    /// The scale of each instance's hash constants, the tables'
    /// ([`Permuted::live`]).
    pub fn live(&self) -> &crate::keccak::live::Live<F128> {
        self.perm.live()
    }

    /// `X` and `Y`, the rest dropped: what the chain steps from once the
    /// region side is done ([`crate::keccak::chain::Stepped::new`]), so neither is
    /// permuted nor packed a second time.
    pub fn into_permuted(self) -> Permuted {
        self.perm
    }

    /// `X` and `Y` as these tables hold them.
    #[cfg(any(test, feature = "testing"))]
    pub fn permuted(&self) -> &Permuted {
        &self.perm
    }

    /// The permutation inputs written out as the 64-word table (ghosts zero),
    /// a copy for an oracle; the prover folds them with
    /// [`HashTables::fold_inputs`]. Not a [`Side`]: no tile is cut out of `X`
    /// directly (`docs/recursion.md` §1.1); the split's `X` half
    /// (`docs/hash-layout.md` §7.3) is read off it.
    pub fn inputs_dense(&self) -> Vec<u64> {
        crate::keccak::layout::expand_packed_plain(self.perm.inputs())
    }

    /// The table a region's side reads, written out as the 64-word table
    /// (ghosts zero): `Y` for [`Side::Hashes`], `Preimages` for
    /// [`Side::Preimages`]. A copy, for an oracle.
    #[cfg(any(test, feature = "testing"))]
    pub fn side_dense(&self, side: Side) -> Vec<u64> {
        crate::keccak::layout::expand_packed_plain(self.side(side))
    }

    /// One side's stored lanes.
    pub(super) fn side(&self, side: Side) -> &[u64] {
        match side {
            Side::Hashes => self.perm.images(),
            Side::Preimages => &self.preimages,
        }
    }

    /// `X` with its whole instance axis bound at `rs` (binding order,
    /// [`fold_bits`](morps_core::mle::fold_bits)'s convention: `rs[0]` the top
    /// instance bit): the 4,096 in-block cells' values, ghosts zero.
    pub fn fold_inputs(&self, rs: &[F128]) -> Vec<F128> {
        fold_instances(self.perm.inputs(), self.layout.lay.nu, rs)
    }

    /// Where `side` holds a pad's image ([`AtImage`]): for `Y` every zero
    /// input's instance, for `Preimages` every shifted one whose input and
    /// predecessor's input are zero.
    pub fn at_image(&self, side: Side) -> AtImage<'_> {
        let instances = match side {
            Side::Hashes => self.perm.zero_inputs(),
            Side::Preimages => &self.preimages_at_image,
        };
        AtImage { instances, block: &self.image_of_zero }
    }

    /// These tables with `side`'s [`AtImage`] set marked as `mark` says,
    /// for a test that the contraction is exact whatever the set.
    #[cfg(test)]
    pub(crate) fn marked(&self, side: Side, mark: impl Fn(usize) -> bool) -> Self {
        let mut t = self.clone();
        let set = match side {
            Side::Hashes => t.perm.zero_inputs_mut(),
            Side::Preimages => &mut t.preimages_at_image,
        };
        *set = Bits::from_fn(set.len(), mark);
        t
    }

    /// One bit of one side's table, at a flat index.
    pub fn bit(&self, side: Side, flat: usize) -> bool {
        packed_bit(self.side(side), flat)
    }

    /// One side's bits in cell-major order: the same `4096 · 2^ν` bits as
    /// `HashTables::side_dense`, cell slowest, only the live cells' rows
    /// stored. Row [`Lane::packed_cell`]`(z)` of lane `l` is cell
    /// `l.cell(z)`'s bits over the instance axis, `2^ν / 64` words (the 1,600
    /// live rows in lane order, then row [`LIVE_CELLS`], zero, which every
    /// ghost cell reads):
    ///
    /// ```text
    /// cell_major(side)[l.packed_cell(z) · (2^ν / 64) + (i >> 6)] >> (i & 63)
    /// ```
    ///
    /// is [`HashTables::bit`]`(side, l.cell(z) + 4096·i)`. This is the shape
    /// [`morps_core::mle::fold_words`] folds the cell axis of
    /// ([`super::select::p_table`]). Built on first use, one side at a time.
    ///
    /// # Panics
    ///
    /// If `ν < 6`.
    pub fn cell_major(&self, side: Side) -> &[u64] {
        let slot = match side {
            Side::Hashes => &self.y_cells,
            Side::Preimages => &self.preimages_cells,
        };
        slot.get_or_init(|| cell_major_of(self.side(side), self.layout.lay.nu))
    }

    /// The region's bits in local order: `2^local_bits` of them, zero at a
    /// padded local coordinate. Built from [`HashLayout::pieces`], walked
    /// by [`super::Accessor::rows`], so only the answer is allocated.
    ///
    /// `Err` for a region with no accessor decomposition on this layout
    /// ([`HashLayout::expressible`]).
    pub fn bits(&self, region: TileId) -> Result<Bits, String> {
        let pieces = self.layout.pieces(region)?;
        // A lifted tile's local index sits above its pieces' packing
        // (`HashLayout::lift`), so every local coordinate moves by it.
        let lift = self.layout.lift(region)?;
        let table = self.side(self.layout.spec(region).side);
        let mut out = Bits::zeros(1 << pieces[0].local_bits());
        // The 64-word table's words, each read off its lane ([`packed_word`]).
        let words = table.len() / PACKED_BLOCK_WORDS * BLOCK_WORDS;
        for p in &pieces {
            match p.rows() {
                // A run is consecutive local indices at consecutive flat
                // cells, so it is one bit-range copy, a word at a time.
                Some((run, tuples)) => {
                    for (base_local, base_flat) in tuples {
                        let to = base_local + run.start + lift;
                        out.or_run(to, base_flat + run.start, run.len(), words, |w| packed_word(table, w));
                    }
                }
                // No unit-stride cut axis, so there are no runs to walk;
                // the general per-cell form is still correct.
                None => {
                    for (local, flat) in p.cells() {
                        if packed_bit(table, flat) {
                            out.set(local + lift);
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// The region's 128-bit packed values: the bit field chunked into 128-bit
    /// words, each the element `Σ_{u<128} x^u b_u`, one per
    /// `(word, higher coordinates)`, word fastest and the higher coordinates in
    /// local order over their real extents.
    ///
    /// `Err` if the bit field's extent is not a multiple of 128 (the digests'
    /// 256, `PCS.Cols`' 128 and `SC.Messages`' 1,024-bit
    /// `(bit, element)` axis all are).
    pub fn packed(&self, region: TileId) -> Result<Vec<F128>, String> {
        let (cut_lg, extent, higher) = self.shape(region)?;
        if !extent.is_multiple_of(PACK_BITS) {
            return Err(format!("{}: the bit field's extent is {extent}, not a multiple of {PACK_BITS}", self.layout.spec(region).name));
        }
        let words = extent / PACK_BITS;
        let bits = self.bits(region)?;
        let total: usize = higher.iter().map(Field::count).product();
        let mut out = Vec::with_capacity(words * total);
        for i in 0..total {
            let base = higher_local(&higher, cut_lg, i);
            for w in 0..words {
                // The chunk is 128-aligned inside the local index, so it
                // is two whole words of the bit vector.
                let x = bits.words_from(base | (w << 7));
                out.push(F128::new(x[0], x[1]));
            }
        }
        Ok(out)
    }

    /// The honest claim about a region: `Σ_local eq(ρ, local) · bit(local)`,
    /// the extension of [`HashTables::bits`] at `ρ`. `point` carries
    /// [`HashLayout::local_bits`] coordinates, blocks in field order and
    /// LSB-first inside a block, as [`super::Accessor::eval`] takes them.
    pub fn claim(&self, region: TileId, point: &[F128]) -> Result<RegionClaim, String> {
        let bits = self.bits(region)?;
        let local = self.layout.local_bits(region)?;
        if point.len() != local {
            return Err(format!("{}: a point of {} coordinates, not {}", self.layout.spec(region).name, local, point.len()));
        }
        let value = eval_bits(bits.words(), local, point);
        Ok(RegionClaim { region, point: point.to_vec(), value })
    }

    /// A region's coordinate shape, read back off its pieces: the cut axis's
    /// padded width and real extent, and the axes above it — over the union of
    /// the pieces' ranges (smallest `lo`, largest `extent`), which over-covers
    /// a ragged tile (the extra coordinates read zero). A lifted tile's ranges
    /// are its local ones ([`HashLayout::lift`]).
    fn shape(&self, region: TileId) -> Result<(usize, usize, Vec<Field>), String> {
        let pieces = self.layout.pieces(region)?;
        let lift = self.layout.lift(region)?;
        let mut higher = pieces[0].fields[1..].to_vec();
        let mut extent = 0usize;
        for p in &pieces {
            extent = extent.max(p.fields[0].extent);
            for (f, g) in higher.iter_mut().zip_eq(&p.fields[1..]) {
                f.lo = f.lo.min(g.lo);
                f.extent = f.extent.max(g.extent);
            }
        }
        let cut_lg = pieces[0].fields[0].lg;
        debug_assert_eq!(lift & ((1usize << cut_lg) - 1), 0, "a lift never moves the cut axis");
        let mut pos = cut_lg;
        for f in &mut higher {
            let add = (lift >> pos) & ((1usize << f.lg) - 1);
            f.lo += add;
            f.extent += add;
            pos += f.lg;
        }
        Ok((cut_lg, extent, higher))
    }
}

/// One claim about one region: the point over its local coordinates and the
/// value claimed there, the unit [`super::select`] batches. `V` is the
/// value domain ([`Domain`](morps_core::sym::Domain)): `F128` for a holder
/// of the tables, a node in a recording.
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use = "a region claim: discharge it or hand it on"]
pub struct RegionClaim<V = F128> {
    /// Which tile of the figure the claim is about.
    pub region: TileId,
    /// The point, [`HashLayout::local_bits`] coordinates in the region's
    /// own local order.
    pub point: Vec<V>,
    /// The claimed value.
    pub value: V,
}

morps_core::map_val!(RegionClaim { copy region, vec point, val value });

morps_core::map_val!(ClaimSet { copy side, nested claims });

/// A batch of region claims on one side, in batching order. It holds no
/// weights: the layout derives each region's accessors.
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use = "a batch of region claims: discharge them or hand them on"]
pub struct ClaimSet<V = F128> {
    /// The table every claim in the set is about.
    pub side: Side,
    /// The claims, in batching order.
    pub claims: Vec<RegionClaim<V>>,
}

impl<V> ClaimSet<V> {
    /// An empty set for one side.
    pub fn new(side: Side) -> Self {
        Self { side, claims: Vec::new() }
    }

    /// Push a claim, refusing one on the other side, one on a region with no
    /// accessor decomposition ([`HashLayout::local_bits`]), and one whose point
    /// is not the region's `local_bits` long.
    pub fn push(&mut self, layout: &HashLayout, claim: RegionClaim<V>) -> Result<(), String> {
        let spec = layout.spec(claim.region);
        if spec.side != self.side {
            return Err(format!("{} is on the {:?} side, not {:?}", spec.name, spec.side, self.side));
        }
        let local = layout.local_bits(claim.region)?;
        if claim.point.len() != local {
            return Err(format!("{}: a point of {local} coordinates, not {}", spec.name, claim.point.len()));
        }
        self.claims.push(claim);
        Ok(())
    }
}

#[cfg(any(test, feature = "testing"))]
impl ClaimSet<F128> {
    /// Every claim's value recomputed against the tables: the honest check.
    pub fn verify_against(&self, tables: &HashTables) -> Result<(), morps_core::VerifyError> {
        for (i, c) in self.claims.iter().enumerate() {
            if tables.claim(c.region, &c.point)?.value != c.value {
                return Err(morps_core::VerifyError::Reject { at: "region claim", index: i });
            }
        }
        Ok(())
    }
}

/// The instance-major table transposed to cell-major order
/// ([`HashTables::cell_major`]'s layout). For a group `g` of 64 consecutive
/// instances and one slot `l`, the 64 source words `lanes[(64g + s)·25 + l]`
/// form a bit matrix (row `s` instance `64g + s`, column `z` cell row
/// `64l + z`); [`transpose64`] turns it into 64 rows, row `z` that cell's
/// 64 instance bits. The ghost row stays zero.
fn cell_major_of(lanes: &[u64], nu: usize) -> Vec<u64> {
    assert!(nu >= 6, "cell_major: an instance axis of 2^{nu} is narrower than a word");
    let groups = (1usize << nu) / 64;
    let mut out = vec![0u64; (LIVE_CELLS + 1) * groups];
    // One task a slot: its 64 rows of every group; the ghost row, past
    // the live ones, is left zero.
    let (live, _ghost) = out.split_at_mut(LIVE_CELLS * groups);
    live.par_chunks_mut(64 * groups).enumerate().for_each(|(l, rows)| {
        let mut arr = [0u64; 64];
        for g in 0..groups {
            for (s, a) in arr.iter_mut().enumerate() {
                *a = lanes[(64 * g + s) * PACKED_BLOCK_WORDS + l];
            }
            transpose64(&mut arr);
            for (z, &v) in arr.iter().enumerate() {
                rows[z * groups + g] = v;
            }
        }
    });
    out
}

/// Bind a lane table's whole instance axis at `rs` (binding order): the
/// 4,096 in-block cells' values, ghosts zero — the witness layer's fold
/// ([`crate::keccak::prover::fold_instances`], byte tables of `eq` over runs
/// of 64 instances) scattered back to the cells.
fn fold_instances(lanes: &[u64], nu: usize, rs: &[F128]) -> Vec<F128> {
    crate::keccak::prover::expand_packed_block(&crate::keccak::prover::fold_instances(lanes, nu, rs))
}

/// One bit of a packed bit table.
#[cfg(test)]
#[inline]
fn bit_of(table: &[u64], flat: usize) -> bool {
    (table[flat >> 6] >> (flat & 63)) & 1 == 1
}

/// One word of a lane table at a word index of the 64-word table it stands
/// for: zero at a ghost word.
#[inline]
fn packed_word(lanes: &[u64], word: usize) -> u64 {
    match Lane::of_word(word % BLOCK_WORDS) {
        Some(l) => lanes[(word / BLOCK_WORDS) * PACKED_BLOCK_WORDS + l.index()],
        None => 0,
    }
}

/// One bit of a lane table at a flat index of the 64-word table it stands
/// for: zero at a ghost cell.
#[inline]
fn packed_bit(lanes: &[u64], flat: usize) -> bool {
    match Lane::of_cell(flat % BLOCK_CELLS) {
        Some((l, z)) => (lanes[(flat / BLOCK_CELLS) * PACKED_BLOCK_WORDS + l.index()] >> z) & 1 == 1,
        None => false,
    }
}

/// Every instance whose `Preimages` takes the shift term, and the instance
/// it takes `Y` from: block `j` of each shifted range
/// ([`crate::keccak::sponge::ClassRegion::shifted`], `docs/hash-layout.md`
/// §6), every hash slot, and block `j − 1` of the same slot.
fn shifted(lay: &Layout) -> impl Iterator<Item = (usize, usize)> + '_ {
    lay.classes.iter().flat_map(|c| c.shifted.iter().cloned().flatten().flat_map(move |j| (0..c.hashes).map(move |h| (c.instance(j, h), c.instance(j - 1, h)))))
}

/// The local index of the `i`-th higher-coordinate tuple, mixed-radix
/// over the real extents with the first higher field fastest, packed
/// above the cut axis's `cut_lg` bits.
fn higher_local(higher: &[Field], cut_lg: usize, i: usize) -> usize {
    let (mut rest, mut local, mut shift) = (i, 0usize, cut_lg);
    for f in higher {
        local |= (f.lo + rest % f.count()) << shift;
        rest /= f.count();
        shift += f.lg;
    }
    local
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keccak::State;
    use crate::keccak::classes::{LEAVES, TRANSCRIPT};
    use crate::keccak::keccak_f;
    use crate::keccak::layout::rate_bit_cell;
    use crate::keccak::region::fixtures::{
        duplex, duplex_opening, duplex_workload, expressible, expressible_on, hiding_workload_with, measured, merkle_workload, small,
    };
    use crate::keccak::region::layout::piece_table;
    use crate::keccak::sponge::Absorbed;
    use morps_core::mle::{eval_mle, packing_point, packing_scale};
    use morps_core::testing::SplitMix;
    use morps_field::eq_table;
    use morps_hash::{DIGEST_BITS, RATE};
    use std::collections::BTreeSet;

    /// The row of [`HashTables::cell_major`] holding grid cell `c`.
    fn cell_major_row(c: usize) -> usize {
        Lane::of_cell(c).map_or(LIVE_CELLS, |(l, z)| l.packed_cell(z))
    }

    /// The rate bytes of one instance of one table.
    fn rate_bytes(t: &HashTables, side: Side, instance: usize) -> Vec<u8> {
        (0..RATE)
            .map(|b| {
                (0..8).fold(0u8, |acc, i| {
                    let flat = instance * BLOCK_CELLS + rate_bit_cell(b, i);
                    acc | u8::from(t.bit(side, flat)) << i
                })
            })
            .collect()
    }

    /// One instance's capacity lanes (17..25) of one table.
    fn capacity_lanes(t: &HashTables, side: Side, instance: usize) -> [u64; 8] {
        let mut out = [0u64; 8];
        for (o, l) in out.iter_mut().zip_eq(&Lane::ALL[crate::keccak::CAPACITY_LANE..]) {
            for z in 0..64 {
                *o |= u64::from(t.bit(side, instance * BLOCK_CELLS + l.cell(z))) << z;
            }
        }
        out
    }

    /// `Keccak-f(0)`, the whole of what a pad slot's `Y` is.
    fn perm_zero() -> State {
        keccak_f(State::default())
    }

    /// The bits a region's local order holds, read back as bytes from a
    /// base local index.
    fn local_bytes(bits: &Bits, base: usize, n: usize) -> Vec<u8> {
        (0..n).map(|b| (0..8).fold(0u8, |acc, i| acc | u8::from(bits.get(base + 8 * b + i)) << i)).collect()
    }

    /// **Test 1.** `Preimages` is the absorbed message: at transcript
    /// block `j` its rate is the delta the duplex absorbed there, plus the
    /// accumulator in lanes 0–3 at a block that opens a call, and its
    /// capacity vanishes (`CH-3`). At a fresh-sponge pad slot it is zero at
    /// block 0 and `Keccak-f(0)` past it, which no claim carries; at a
    /// transcript pad block it is zero (`docs/hash-layout.md` §6).
    #[test]
    fn preimages_are_the_absorbed_message() {
        let s = small();
        let t = &s.tables;
        let r = &t.layout.lay.classes[TRANSCRIPT];
        assert!(r.blocks > 1, "the transcript class is a multi-block one");
        let d = &s.transcript;
        let states = morps_core::absorb::chain(&d.image, &d.z).states;
        assert!(d.image.chained[1..r.blocks].contains(&true) && d.image.chained[1..r.blocks].contains(&false), "both kinds of block");
        for (j, delta) in d.image.deltas(&d.z).iter().take(r.blocks).enumerate() {
            let mut want = delta.to_vec();
            if d.image.chained[j] {
                for (w, a) in want.iter_mut().zip_eq(&states[j][..RATE]) {
                    *w ^= a;
                }
            }
            assert_eq!(rate_bytes(t, Side::Preimages, r.instance(j, 0)), want, "transcript block {j}");
        }
        for j in r.blocks..r.blocks.next_power_of_two() {
            assert_eq!(instance_bits(t, Side::Preimages, r.instance(j, 0)), state_bits(&State::default()), "transcript pad block {j}");
        }
        // CH-3: the capacity of the message vanishes, at every real
        // instance of every class.
        for (ci, c) in t.layout.lay.classes.iter().enumerate() {
            for j in 0..c.blocks {
                for h in 0..c.real {
                    let inst = c.instance(j, h);
                    assert_eq!(capacity_lanes(t, Side::Preimages, inst), [0u64; 8], "class {ci} block {j} hash {h}");
                }
            }
        }
        // **The pad-slot constants.** `LEAVES` has three real hashes in
        // a four-slot axis over three blocks, so slot 3 is a pad at
        // every block: `X = 0`, hence `Preimages = 0` at `j = 0` and
        // `Keccak-f(0)` at every `j ≥ 1`.
        let l = &t.layout.lay.classes[LEAVES];
        assert!((l.real, l.hashes, l.blocks) == (3, 4, 3), "the ragged multi-block class");
        let zero_block = state_bits(&State::default());
        let perm_zero_block = state_bits(&perm_zero());
        for j in 0..l.blocks.next_power_of_two() {
            let inst = l.instance(j, 3);
            let got = instance_bits(t, Side::Preimages, inst);
            let want = if j == 0 { &zero_block } else { &perm_zero_block };
            assert_eq!(&got, want, "pad slot at block {j}");
            assert_eq!(instance_bits(t, Side::Hashes, inst), perm_zero_block, "its Y");
        }
    }

    /// **The accumulator link** (`docs/hash-layout.md` §7): on an
    /// honest transcript `SC.Accs` and `SC.Digests` are one table — each
    /// block that opens a call holds the previous block's digest in lanes
    /// 0–3 — and one claim value at a shared point; with one accumulator bit
    /// of the input states flipped they differ, at the flipped cell alone.
    /// On the duplex fixture (three wide calls), at two children, and at the
    /// measured shape.
    #[test]
    fn the_accumulators_are_the_previous_digests() {
        let link = |t: &HashTables| {
            let r = &t.layout.groups[0].reads;
            let (accs, digests) = (t.bits(r.duplex_accs).unwrap(), t.bits(r.duplex_digests).unwrap());
            assert_eq!(t.layout.local_bits(r.duplex_accs), t.layout.local_bits(r.duplex_digests), "one local space");
            let rho = SplitMix(0xACC).point(t.layout.local_bits(r.duplex_accs).unwrap());
            let same = t.claim(r.duplex_accs, &rho).unwrap().value == t.claim(r.duplex_digests, &rho).unwrap().value;
            (accs, digests, same)
        };
        let (accs, digests, same) = link(&measured());
        assert!(accs == digests && same, "the measured shape's link");
        for w in [duplex_workload(), crate::keccak::region::fixtures::duplex_children_workload(2, |_, _| {})] {
            let (accs, digests, same) = link(&w.tables);
            assert!(accs == digests && same, "the honest link");
            assert!(accs.ones().count() > 0, "the accumulators are not all zero");
            let layout = w.tables.layout.as_ref().clone();
            // The last block that opens a call, its last child: bit 77 of
            // its accumulator.
            let c = &layout.lay.classes[TRANSCRIPT];
            let chained = duplex().image.chained;
            let j = (1..c.blocks).rev().find(|&j| chained[j]).expect("a chained block");
            let (inst, lg_t) = (((layout.groups[0].arity - 1) << layout.lay.groups[0].lg_copy) + c.instance(j, 0), morps_core::mle::log2_ceil(c.blocks));
            let bad = crate::keccak::region::fixtures::workload_of(layout, w.absorbed, |states, _| {
                states[inst][Lane::new(77 / 64)] ^= 1 << (77 % 64);
            });
            let (accs, digests, same) = link(&bad.tables);
            assert!(!same, "a flipped accumulator bit moves the claim");
            let differ: Vec<usize> = (0..accs.len()).filter(|&i| accs.get(i) != digests.get(i)).collect();
            assert_eq!(differ, [77 | (j << 8) | ((bad.tables.layout.groups[0].arity - 1) << (8 + lg_t))], "the flipped cell alone");
        }
    }

    /// A state as the 64 words of a block, ghosts zero — the form the
    /// tables hold it in.
    fn state_bits(st: &State) -> Vec<u64> {
        crate::keccak::layout::expand_packed_plain(st.lanes())
    }

    /// One instance's words of one table, as the 64-word block.
    fn instance_bits(t: &HashTables, side: Side, instance: usize) -> Vec<u64> {
        let lanes = &t.side(side)[instance * PACKED_BLOCK_WORDS..(instance + 1) * PACKED_BLOCK_WORDS];
        crate::keccak::layout::expand_packed_plain(lanes)
    }

    /// **Test 2.** `Path.Hashes` is the node digest, and the two
    /// preimage halves are the children it was built from — at node
    /// `(d, q)`, which is hash `path_levels·q + d`.
    #[test]
    fn path_hashes_is_the_node_digest() {
        let s = small();
        let t = &s.tables;
        let (levels, queries) = (t.layout.groups[0].dims().path_levels as usize, t.layout.groups[0].dims().queries as usize);
        let lg_level = t.layout.groups[0].dims().log_levels as usize;
        let hashes = t.bits(t.layout.groups[0].reads.node_digest).unwrap();
        let left = t.bits(t.layout.groups[0].reads.node_left).unwrap();
        let right = t.bits(t.layout.groups[0].reads.node_right).unwrap();
        for q in 0..queries {
            for d in 0..levels {
                let (l, r) = &s.nodes[levels * q + d];
                let base = (d << 8) | (q << (8 + lg_level));
                assert_eq!(local_bytes(&hashes, base, 32), morps_hash::hash_node(l, r).to_vec(), "node ({d}, {q})");
                assert_eq!(local_bytes(&left, base, 32), l.to_vec(), "left of ({d}, {q})");
                assert_eq!(local_bytes(&right, base, 32), r.to_vec(), "right of ({d}, {q})");
            }
        }
        assert_eq!(DIGEST_BITS, 256);
    }

    /// **`PCS.Caps` is the cap the transcript absorbed**: entry `i` is
    /// the bytes of elements `2i` and `2i + 1`, the level's first
    /// messages, which the duplex fixture numbers from zero.
    #[test]
    fn pcs_caps_is_the_absorbed_cap() {
        let s = small();
        let t = &s.tables;
        let bits = t.bits(t.layout.groups[0].reads.cap).unwrap();
        let z = &s.transcript.z;
        let entries = t.layout.spec(t.layout.groups[0].reads.cap).run.expect("the cap's run").items;
        assert_eq!(entries, 2, "the duplex cap");
        for i in 0..entries {
            let want: Vec<u8> = z[2 * i..2 * i + 2].iter().flat_map(|e| e.to_le_bytes()).collect();
            assert_eq!(local_bytes(&bits, i << 8, 32), want, "cap entry {i}");
        }
    }

    /// **The honest Merkle fixture's cap is its tree's top**: each
    /// query's top path node hashes to the cap entry that its position's
    /// high bits select, read from `PCS.Caps` on the transcript and the
    /// position from `PCS.Sel`.
    #[test]
    fn the_merkle_fixtures_cap_is_its_trees_top() {
        let w = merkle_workload();
        let t = &w.tables;
        let dims = t.layout.groups[0].dims();
        let (levels, lg_l) = (dims.path_levels as usize, dims.log_levels as usize);
        let caps = t.bits(t.layout.groups[0].reads.cap).unwrap();
        let hashes = t.bits(t.layout.groups[0].reads.node_digest).unwrap();
        let sel = t.bits(t.layout.groups[0].reads.positions).unwrap();
        let r = &t.layout.groups[0].query;
        let lg_b = morps_core::mle::log2_ceil(r.log_domain as usize);
        let mut entries = BTreeSet::new();
        for q in 0..dims.queries as usize {
            let position = (0..r.log_domain as usize).filter(|&b| sel.get(b | (q << lg_b))).fold(0usize, |p, b| p | (1 << b));
            let top = local_bytes(&hashes, ((levels - 1) << 8) | (q << (8 + lg_l)), 32);
            assert_eq!(local_bytes(&caps, (position >> levels) << 8, 32), top, "query {q}");
            entries.insert(position >> levels);
        }
        println!("the Merkle fixture's queries reach cap entries {entries:?}");
    }

    /// **Test 3.** `SC.Challenges` is the output digest: the first
    /// thirty-two bytes of `Keccak-f(X_j)` at transcript block `j`.
    #[test]
    fn sc_challenges_is_the_output_digest() {
        let s = small();
        let t = &s.tables;
        let r = &t.layout.lay.classes[TRANSCRIPT];
        let bits = t.bits(t.layout.groups[0].reads.duplex_challenges).unwrap();
        for j in 0..t.layout.groups[0].transcript_blocks {
            let out = keccak_f(s.states[r.instance(j, 0)]);
            let want = out.to_le_bytes()[..32].to_vec();
            assert_eq!(local_bytes(&bits, j << 8, 32), want, "transcript block {j}");
        }
    }

    /// Test 4. `packed` is the partial evaluation: at a point carrying the packing
    /// point `β` on the bit field's low seven coordinates and booleans above
    /// (`β_0..β_6 ‖ the word's bits ‖ the higher coordinates' bits`), the claim
    /// is `D` times packed entry `word + words · higher`.
    #[test]
    fn packed_is_the_partial_evaluation() {
        let d = packing_scale(7);
        for t in [small().tables, measured(), duplex_workload().tables] {
            for region in expressible_on(&t.layout).into_iter().filter(|&r| !t.layout.spec(r).bit_granular) {
                let (cut_lg, extent, higher) = t.shape(region).unwrap();
                assert!(extent.is_multiple_of(PACK_BITS), "{}", t.layout.spec(region).name);
                let words = extent / PACK_BITS;
                let packed = t.packed(region).unwrap();
                let mut rng = SplitMix(0x9ACE ^ extent as u64);
                for trial in 0..4 {
                    // A word of the bit field, and a real value on every
                    // higher axis.
                    let w = (rng.word() as usize) % words;
                    let hs: Vec<usize> = higher.iter().map(|f| f.lo + (rng.word() as usize) % f.count()).collect();
                    let mut rho = packing_point(7);
                    for k in 7..cut_lg {
                        rho.push(boolean((w >> (k - 7)) & 1));
                    }
                    for (f, &v) in higher.iter().zip(&hs) {
                        for k in 0..f.lg {
                            rho.push(boolean((v >> k) & 1));
                        }
                    }
                    assert_eq!(rho.len(), t.layout.local_bits(region).unwrap());
                    // The entry: word fastest, then the higher
                    // coordinates in mixed-radix local order.
                    let (mut idx, mut radix) = (0usize, 1usize);
                    for (f, &v) in higher.iter().zip(&hs) {
                        idx += (v - f.lo) * radix;
                        radix *= f.count();
                    }
                    let got = t.claim(region, &rho).unwrap().value;
                    assert_eq!(got, d * packed[w + words * idx], "{} trial {trial}", t.layout.spec(region).name);
                }
            }
        }
    }

    fn boolean(b: usize) -> F128 {
        if b == 1 { F128::ONE } else { F128::ZERO }
    }

    /// **Test 5.** A claim is what the accessor pieces induce: the
    /// region's dense weight from [`HashLayout::pieces`], applied to the
    /// actual table, is the claim's value. This is what ties the tables
    /// to the layout.
    #[test]
    fn a_claim_is_what_the_pieces_induce() {
        let s = small();
        let t = &s.tables;
        let d = duplex_workload().tables;
        for (seed, (t, region)) in expressible(&t.layout.groups[0].reads)
            .into_iter()
            .map(|r| (t, r))
            .chain([(&d, d.layout.groups[0].reads.u), (&d, d.layout.groups[0].reads.positions)])
            .enumerate()
        {
            let mut rng = SplitMix(seed as u64 + 0x5E1);
            let rho = rng.point(t.layout.local_bits(region).unwrap());
            let mut weight = vec![F128::ZERO; 1usize << t.layout.bits];
            let lift = t.layout.lift(region).unwrap();
            for p in t.layout.pieces(region).unwrap() {
                for (i, v) in piece_table(&p, lift, &rho).into_iter().enumerate() {
                    weight[i] += v;
                }
            }
            let table = t.side_dense(t.layout.spec(region).side);
            let want = weight.iter().enumerate().filter(|&(flat, _)| bit_of(&table, flat)).fold(F128::ZERO, |a, (_, &w)| a + w);
            assert_eq!(t.claim(region, &rho).unwrap().value, want, "{}", t.layout.spec(region).name);
        }
        // And the same object read the other way: the MLE of the
        // region's own bit vector is what `eval_mle` gives on it.
        let region = t.layout.groups[0].reads.duplex_challenges;
        let mut rng = SplitMix(0x5E1F);
        let rho = rng.point(t.layout.local_bits(region).unwrap());
        let bits = t.bits(region).unwrap();
        let dense: Vec<F128> = (0..1usize << t.layout.local_bits(region).unwrap()).map(|i| boolean(bits.get(i).into())).collect();
        assert_eq!(t.claim(region, &rho).unwrap().value, eval_mle(&dense, &rho));
    }

    /// [`HashTables::bits`] is the map [`HashLayout::cells`] defines, computed
    /// from the spec on `small()` only (the spec is a `2^local_bits`
    /// `Vec<usize>`).
    #[test]
    fn bits_are_the_layouts_cells() {
        let (s, d) = (small().tables, duplex_workload().tables);
        for (t, region) in expressible(&s.layout.groups[0].reads).into_iter().map(|r| (&s, r)).chain(expressible_on(&d.layout).into_iter().map(|r| (&d, r))) {
            let cells = t.layout.cells(region).unwrap();
            let want = Bits::from_fn(cells.len(), |l| cells[l] != usize::MAX && t.bit(t.layout.spec(region).side, cells[l]));
            assert_eq!(t.bits(region).unwrap(), want, "{}", t.layout.spec(region).name);
        }
    }

    /// **Test 6.** No region reads a ghost cell, and none reads a pad
    /// instance.
    #[test]
    fn regions_read_no_ghost_cell_and_no_pad_instance() {
        for t in [small().tables, measured(), duplex_workload().tables] {
            let real = real_instances(&t.layout.lay);
            for region in expressible_on(&t.layout) {
                let mut touched_pad = false;
                for &flat in t.layout.cells(region).unwrap().iter() {
                    if flat == usize::MAX {
                        continue;
                    }
                    let (c, inst) = (flat % BLOCK_CELLS, flat / BLOCK_CELLS);
                    assert!(crate::keccak::layout::is_live_cell(c), "{} reads ghost cell {c}", t.layout.spec(region).name);
                    touched_pad |= !real[inst];
                }
                assert!(!touched_pad, "{} reads a pad instance", t.layout.spec(region).name);
            }
            // And the ghosts really are zero in all three tables.
            for st in [t.inputs_dense(), t.side_dense(Side::Hashes), t.side_dense(Side::Preimages)] {
                for inst in 0..1usize << t.layout.lay.nu {
                    for c in (0..BLOCK_CELLS).filter(|&c| !crate::keccak::layout::is_live_cell(c)) {
                        assert!(!bit_of(&st, inst * BLOCK_CELLS + c), "ghost {c} is set");
                    }
                }
            }
        }
    }

    /// **The opening's tiles read the opening**: on the duplex fixture,
    /// `PCS.Row`'s element `e` is the `e`-th element of the row the
    /// transcript absorbed, and `PCS.Sel`'s bit `b` of query `k` is bit
    /// `b` of the `k`-th query challenge the duplex squeezed — its low
    /// word's, which is what `query_positions` masks — read straight off
    /// the run's states rather than through any layout.
    #[test]
    fn the_opening_tiles_read_the_opening() {
        let t = duplex_workload().tables;
        let d = duplex();
        let chain = d.chain(&d.image.fixed);
        let op = duplex_opening().opening;
        let r = &t.layout.groups[0].query;

        let row = t.bits(t.layout.groups[0].reads.u).unwrap();
        for e in 0..r.message().len() {
            let want = d.z[op.message().start as usize + e];
            for bit in 0..128 {
                assert_eq!(row.get(bit | (e << 7)), want.bit(bit), "row element {e} bit {bit}");
            }
        }

        let sel = t.bits(t.layout.groups[0].reads.positions).unwrap();
        let lg_b = morps_core::mle::log2_ceil(r.log_domain as usize);
        for k in 0..r.queries.len() {
            let s = d.image.challenge(op.queries.start as usize + k).expect("a query");
            let b = &chain.states[s.block as usize][s.byte as usize..s.byte as usize + 16];
            let c = F128::from_le_bytes(b.try_into().expect("sixteen"));
            let position = (c.lo as usize) & ((1usize << r.log_domain as usize) - 1);
            for bit in 0..r.log_domain as usize {
                assert_eq!(sel.get(bit | (k << lg_b)), (position >> bit) & 1 == 1, "query {k} bit {bit}");
            }
            // The bit past the position's is a challenge bit the tile
            // does not read.
            assert!(!sel.get(r.log_domain as usize | (k << lg_b)) || r.log_domain as usize == 1usize << lg_b);
        }
    }

    /// **`Leaf.Hashes`' packed values are the leaves' digests**, as the
    /// hash stack computes them: `hash_leaf` of a plain leaf's payload,
    /// `hash_leaf_salted` of a hiding one's — below the salted floor
    /// (16 bytes, four blocks) and above it (400 bytes). Two words a
    /// leaf, low half first.
    #[test]
    fn leaf_hashes_pack_the_leaf_digests() {
        let workloads = [duplex_workload(), hiding_workload_with(16, |_, _| {}), hiding_workload_with(400, |_, _| {})];
        for w in workloads {
            let packed = w.tables.packed(w.tables.layout.groups[0].reads.digest).unwrap();
            let leaves = &w.absorbed[LEAVES];
            assert_eq!(packed.len(), 2 * leaves.len());
            for (q, a) in leaves.iter().enumerate() {
                let digest = match a {
                    Absorbed::Payload { bytes, .. } => morps_hash::hash_leaf(bytes),
                    Absorbed::Salted { bytes, salt, .. } => morps_hash::hash_leaf_salted(salt, bytes),
                    Absorbed::States(_) | Absorbed::Recorded { .. } => panic!("leaf {q} is a chain"),
                };
                for h in 0..2 {
                    let word = u128::from_le_bytes(digest[16 * h..16 * h + 16].try_into().expect("sixteen"));
                    assert_eq!(packed[2 * q + h], F128::from_u128(word), "leaf {q} half {h}");
                }
            }
        }
    }

    /// Which instances hold a real hash: inside a class window, a real
    /// block of a real hash.
    fn real_instances(lay: &Layout) -> Vec<bool> {
        let mut out = vec![false; 1usize << lay.nu];
        for r in &lay.classes {
            for j in 0..r.blocks {
                for h in 0..r.real {
                    out[r.instance(j, h)] = true;
                }
            }
        }
        out
    }

    /// **Test 7.** The claim set refuses a claim it cannot batch, and
    /// its honest check is honest.
    #[test]
    fn claim_sets_refuse_and_verify() {
        let s = small();
        let t = &s.tables;
        let mut rng = SplitMix(0xC1A1);
        let mut set = ClaimSet::new(Side::Hashes);
        for region in [t.layout.groups[0].reads.node_digest, t.layout.groups[0].reads.duplex_challenges] {
            let rho = rng.point(t.layout.local_bits(region).unwrap());
            set.push(&t.layout, t.claim(region, &rho).unwrap()).unwrap();
        }
        set.verify_against(t).unwrap();

        // The other side's region.
        let wrong_side = t.claim(t.layout.groups[0].reads.node_left, &rng.point(t.layout.local_bits(t.layout.groups[0].reads.node_left).unwrap())).unwrap();
        let err = set.push(&t.layout, wrong_side.clone()).unwrap_err();
        assert!(err.contains("Path.Preimages.left"), "{err}");
        // A point of the wrong length.
        let mut short = set.claims[0].clone();
        short.point.pop();
        let err = set.push(&t.layout, short).unwrap_err();
        assert!(err.contains("a point of 11 coordinates, not 10"), "{err}");
        // A region with no decomposition: `Path.Children` on a path of one
        // level (every tile of this layout has one).
        let one = crate::keccak::region::fixtures::one_level_layout();
        let child = RegionClaim { region: one.groups[0].reads.node_child, point: Vec::new(), value: F128::ZERO };
        let err = ClaimSet::new(Side::Hashes).push(&one, child).unwrap_err();
        assert!(err.starts_with("Path.Children"), "{err}");
        let mut pre = ClaimSet::new(Side::Preimages);
        pre.push(&t.layout, wrong_side).unwrap();
        pre.verify_against(t).unwrap();

        // An altered value fails.
        set.claims[1].value += F128::ONE;
        assert_eq!(set.verify_against(t), Err(morps_core::VerifyError::Reject { at: "region claim", index: 1 }));
    }

    /// The packed-point identity (`docs/recursion.md` §1.1)
    /// and its constants: `eq(β, u) = D · x^u` for every `u < 128`, with
    /// `D = Π_k (1 + β_k)` the inverse of `(1 + x)^127`.
    #[test]
    fn packing_matches_ch21() {
        let x = F128::from_u128(2);
        let beta = packing_point(7);
        let d = packing_scale(7);
        let eqt = eq_table(&beta);
        let mut pow = F128::ONE;
        for (u, &e) in eqt.iter().enumerate().take(128) {
            assert_eq!(e, d * pow, "eq(beta, {u})");
            pow *= x;
        }
        // The document's constants: `γ = β_0`, `D_{CH21} = (1+x)^127` is
        // every bit set, and this module's `D` is its inverse.
        assert_eq!(beta[0], F128::from_u128(0xffffffffffffffffffffffffffffff83));
        assert_eq!(beta[6], F128::from_u128(0xfe08629e8e4b766afe08629e8e4b7616));
        let ch21 = F128::from_u128(u128::MAX);
        assert_eq!(d * ch21, F128::ONE, "this D is CH-21's inverted");
        assert_eq!(d, F128::new(0xfc10c53d1c96eca8, 0xfe08629e8e4b766a));
        // `D_{CH21} = Σ_{u<128} x^u`, the sum the document derives.
        let mut sum = F128::ZERO;
        let mut p = F128::ONE;
        for _ in 0..128 {
            sum += p;
            p *= x;
        }
        assert_eq!(sum, ch21);
        // A narrower field: `D = (1+x)^{-(2^lg - 1)}` at every width.
        for lg in 1..=7 {
            let e = eq_table(&packing_point(lg));
            let s = packing_scale(lg);
            let mut q = F128::ONE;
            for (u, &v) in e.iter().enumerate() {
                assert_eq!(v, s * q, "lg = {lg}, u = {u}");
                q *= x;
            }
        }
    }

    /// The tables against their definitions, cell by cell, on the whole
    /// padded axis: `X` is the input table, `Y` is its permutation, and
    /// `Preimages` is `X ⊕ Shift(Y)` with the shift on the block field.
    #[test]
    fn the_three_tables_are_their_definitions() {
        let s = small();
        let t = &s.tables;
        let prev: std::collections::BTreeMap<usize, usize> = shifted(&t.layout.lay).collect();
        // Pads among them: their `Y` is the image of zero computed once.
        assert!(s.states.iter().any(|st| *st == State::default()), "the fixture has pad instances");
        let inputs = t.inputs_dense();
        for (inst, st) in s.states.iter().enumerate() {
            assert_eq!(instance_bits(t, Side::Hashes, inst), state_bits(&keccak_f(*st)));
            assert_eq!(inputs[inst * BLOCK_WORDS..(inst + 1) * BLOCK_WORDS], state_bits(st)[..]);
            let mut want = state_bits(st);
            if let Some(&p) = prev.get(&inst) {
                let y = state_bits(&keccak_f(s.states[p]));
                for (a, b) in want.iter_mut().zip(&y) {
                    *a ^= b;
                }
            }
            assert_eq!(instance_bits(t, Side::Preimages, inst), want, "instance {inst}");
        }
        // Block 0 of every hash takes no shift term, and the tail past
        // the last class is `X`, which is zero.
        let c = &t.layout.lay.classes[TRANSCRIPT];
        assert_eq!(instance_bits(t, Side::Preimages, c.base), state_bits(&s.states[c.base]), "the transcript's first block's preimage is its input");
        let occupied: BTreeSet<usize> = t.layout.lay.classes.iter().flat_map(|c| c.base..c.base + c.blocks.next_power_of_two() * c.hashes).collect();
        for inst in 0..1usize << t.layout.lay.nu {
            if !occupied.contains(&inst) {
                assert_eq!(instance_bits(t, Side::Preimages, inst), vec![0u64; BLOCK_WORDS]);
            }
        }
    }

    /// Test 8. [`HashTables::cell_major`] is the side read the other way round:
    /// exhaustive on the small fixture, a sample on the measured one that must
    /// see set bits.
    #[test]
    fn cell_major_is_the_side_transposed() {
        let s = small();
        for (fixture, t) in [("small", &s.tables), ("measured", &measured())] {
            let nu = t.layout.lay.nu;
            assert!(nu >= 6, "{fixture}: nu = {nu} is below the kernel's floor");
            let (instances, groups) = (1usize << nu, (1usize << nu) / 64);
            for side in [Side::Hashes, Side::Preimages] {
                let cm = t.cell_major(side);
                assert_eq!(cm.len(), (LIVE_CELLS + 1) * groups, "{fixture}: the live rows and the ghost row");
                let mut set = 0usize;
                let mut check = |c: usize, inst: usize| {
                    let got = (cm[cell_major_row(c) * groups + (inst >> 6)] >> (inst & 63)) & 1 == 1;
                    assert_eq!(got, t.bit(side, c + BLOCK_CELLS * inst), "{fixture} {side:?}: cell {c}, instance {inst}");
                    set += usize::from(got);
                };
                if fixture == "small" {
                    for c in 0..BLOCK_CELLS {
                        for inst in 0..instances {
                            check(c, inst);
                        }
                    }
                } else {
                    let mut rng = SplitMix(0xCE11 ^ (side as u64));
                    for _ in 0..1 << 14 {
                        check((rng.word() as usize) % BLOCK_CELLS, (rng.word() as usize) % instances);
                    }
                }
                assert!(set > 0, "{fixture} {side:?}: every bit read was zero");
            }
        }
    }

    /// The lane tables are the 64-word tables: every read of the stored lanes
    /// ([`HashTables::bit`], [`HashTables::cell_major`],
    /// [`HashTables::fold_inputs`]) is the same read of
    /// [`HashTables::side_dense`]'s table; exhaustive on the small fixture, a
    /// sample on the measured one.
    #[test]
    fn the_lane_tables_are_the_dense_tables() {
        let s = small();
        for (fixture, t) in [("small", &s.tables), ("measured", &measured())] {
            let nu = t.layout.lay.nu;
            let (instances, groups) = (1usize << nu, (1usize << nu) / 64);
            let mut rng = SplitMix(0x1A7E);
            let rs = rng.point(nu);
            assert_eq!(t.fold_inputs(&rs), morps_core::mle::fold_bits(&t.inputs_dense(), t.layout.bits, &rs), "{fixture}: X folded");
            for side in [Side::Hashes, Side::Preimages] {
                let dense = t.side_dense(side);
                assert_eq!(dense.len(), instances * BLOCK_WORDS, "{fixture}: the 64-word table");
                assert_eq!(fold_instances(t.side(side), nu, &rs), morps_core::mle::fold_bits(&dense, t.layout.bits, &rs), "{fixture} {side:?}: folded");
                let flats: Vec<usize> = if fixture == "small" {
                    (0..instances * BLOCK_CELLS).collect()
                } else {
                    (0..1 << 16).map(|_| (rng.word() as usize) % (instances * BLOCK_CELLS)).collect()
                };
                for flat in flats {
                    assert_eq!(t.bit(side, flat), bit_of(&dense, flat), "{fixture} {side:?}: bit {flat}");
                }
                let cm = t.cell_major(side);
                for c in 0..BLOCK_CELLS {
                    let row = &cm[cell_major_row(c) * groups..(cell_major_row(c) + 1) * groups];
                    for (g, &word) in row.iter().enumerate() {
                        let want = (0..64).fold(0u64, |a, s| a | u64::from(bit_of(&dense, c + BLOCK_CELLS * (64 * g + s))) << s);
                        assert_eq!(word, want, "{fixture} {side:?}: cell {c}, group {g}");
                    }
                }
            }
        }
    }

    /// `HashTables::new` wants the padded axis, not the occupied prefix.
    #[test]
    #[should_panic(expected = "the padded axis")]
    fn new_wants_every_instance() {
        let h = crate::keccak::region::fixtures::duplex_layout();
        HashTables::new(h.into(), Permuted::new(&[State::default()]));
    }
}
