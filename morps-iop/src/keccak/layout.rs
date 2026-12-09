//! Bit layout for the Keccak GKR layers: one invocation's state is a
//! 4096-bit block, [`cell`]`(x, y, z) = (y << 9) | (x << 6) | z`, the
//! instance index above the [`STATE_VARS`] state bits; as words, word
//! `y*8 + x` holds lane `(x, y)`. A point is LSB-first in index layout, the
//! reverse of the document's tuple (`docs/keccak-gkr.tex` §3).
//!
//! [`point`] and [`split`] are the one place that knows the slot map;
//! [`coords_from_bound`] turns a binding-order block (bound top bit first)
//! into coordinates, and [`chi_point`] and [`witness_point`] compose it for
//! the two layer schedules ([`StateFold`] for the χ fold's z and y). The χ
//! tables hold their instances bit-reversed ([`chi_position`]); a block's
//! ghost words are `docs/sumcheck-kernels.md` §7.2.

/// log2 state variables per invocation.
pub const STATE_VARS: usize = 12;
/// Words (u64 lanes) per invocation block.
pub const BLOCK_WORDS: usize = 64;
/// Cells per invocation block.
pub const BLOCK_CELLS: usize = 1 << STATE_VARS;
/// The live cells of a block, 25 lanes of 64: a packed block's cells.
pub const LIVE_CELLS: usize = LANES * LANE_BITS;

/// Cell index of bit `A[x][y][z]`.
#[inline]
pub const fn cell(x: usize, y: usize, z: usize) -> usize {
    (y << 9) | (x << 6) | z
}

/// `(x, y, z)` of a block cell: the inverse of [`cell`].
#[inline]
pub fn cell_xyz(c: usize) -> (usize, usize, usize) {
    ((c >> 6) & 7, c >> 9, c & 63)
}

/// Whether block cell `c` holds a state bit: its lane is one of the 25
/// (`x, y < 5`), not a ghost or a padding word of the 8×8 grid.
#[inline]
pub fn is_live_cell(c: usize) -> bool {
    let (x, y, _) = cell_xyz(c);
    x < 5 && y < 5
}

use morps_field::ZipEq;

#[cfg(any(test, feature = "testing"))]
use crate::keccak::State;
use crate::keccak::{LANE_BITS, LANES, Lane};

// ---------------------------------------------------------- points

/// A point over the layer cube, sliced into its blocks ([`split`]). Every
/// block is in coordinate order; `state` is the 12 state coordinates,
/// `z ‖ x ‖ y`.
#[derive(Clone, Copy, Debug)]
pub struct Coords<'a, T> {
    /// The 6 z coordinates, z's low bit first.
    pub z: &'a [T],
    /// The 3 x coordinates, x's low bit first.
    pub x: &'a [T],
    /// The 3 y coordinates, y's low bit first.
    pub y: &'a [T],
    /// The 12 state coordinates, `z ‖ x ‖ y` — the point's first
    /// [`STATE_VARS`] slots.
    pub state: &'a [T],
    /// The `nu` instance coordinates, the instance index's low bit
    /// first — the point's last `nu` slots.
    pub instance: &'a [T],
}

/// Assemble a point from its blocks, each in coordinate order (LSB-first
/// within the block): the result is `z ‖ x ‖ y ‖ instance`. Generic over
/// the value type.
pub fn point<T: Clone>(instance: &[T], y: &[T], x: &[T], z: &[T]) -> Vec<T> {
    assert_eq!((y.len(), x.len(), z.len()), (3, 3, 6), "state block widths");
    let mut p = Vec::with_capacity(STATE_VARS + instance.len());
    p.extend_from_slice(z);
    p.extend_from_slice(x);
    p.extend_from_slice(y);
    p.extend_from_slice(instance);
    p
}

/// Slice a point back into its blocks: the inverse of [`point`].
pub fn split<T>(point: &[T], nu: usize) -> Coords<'_, T> {
    assert_eq!(point.len(), STATE_VARS + nu, "point width");
    let (state, instance) = point.split_at(STATE_VARS);
    Coords { z: &state[..6], x: &state[6..9], y: &state[9..], state, instance }
}

/// The witness layer's round order as one index: instance bits, then `z`,
/// `y`, `x`, the first-bound bit most significant, so every round folds
/// the top bit. Entry `((h·64 + z)·8 + y)·8 + x`.
#[inline]
pub(crate) fn bound_index(h: usize, x: usize, y: usize, z: usize) -> usize {
    (((h << 6) | z) << 6) | (y << 3) | x
}

/// A block's binding-order challenges → its coordinates: round `i` of a
/// `k`-round block binds bit `k−1−i`, so the coordinates are the
/// challenges reversed. An involution.
pub fn coords_from_bound<T: Clone>(rs: &[T]) -> Vec<T> {
    rs.iter().rev().cloned().collect()
}

/// Where a χ layer table holds instance `h`: at `h` bit-reversed over the
/// `nu` instance bits (an involution). The χ layers bind the instance
/// bits low bit first, so the first `k` rounds fold groups of `2^k`
/// consecutive instances, and a run of identical pads folds to its state
/// (the prover collapses it). Only the χ layer tables are stored so; the
/// chain driver ([`crate::keccak::chain::prove_chain_with`]) converts points
/// between the two orders.
pub fn chi_position(h: usize, nu: usize) -> usize {
    debug_assert!(nu < usize::BITS as usize && h >> nu == 0);
    if nu == 0 { 0 } else { h.reverse_bits() >> (usize::BITS as usize - nu) }
}

/// A packed layer table (`[h][PACKED_BLOCK_WORDS]`, `2^nu` blocks in
/// instance order) re-laid in the χ layers' order: block `h` at
/// [`chi_position`]`(h, nu)`.
#[cfg(any(test, feature = "testing"))]
pub fn to_chi_order(bits: &[u64]) -> Vec<u64> {
    let blocks = bits.len() / PACKED_BLOCK_WORDS;
    let (whole, rest) = bits.as_chunks::<PACKED_BLOCK_WORDS>();
    assert!(blocks.is_power_of_two() && rest.is_empty(), "a whole power-of-two instance axis");
    let nu = blocks.trailing_zeros() as usize;
    let mut out = vec![0u64; bits.len()];
    for (h, src) in whole.iter().enumerate() {
        let d = chi_position(h, nu) * PACKED_BLOCK_WORDS;
        out[d..d + PACKED_BLOCK_WORDS].copy_from_slice(src);
    }
    out
}

/// [`point`] from the four blocks a layer's rounds emit, each in binding
/// order (`rs_h`, `rs_y`, `rs_x`, `rs_z`): [`coords_from_bound`] on each,
/// then [`point`].
fn point_from_bound<T: Clone>(rs_h: &[T], rs_y: &[T], rs_x: &[T], rs_z: &[T]) -> Vec<T> {
    point(&coords_from_bound(rs_h), &coords_from_bound(rs_y), &coords_from_bound(rs_x), &coords_from_bound(rs_z))
}

/// A χ layer's landing point from its rounds, each block in binding
/// order: the instance rounds `h`, the nine dense rounds `zy` (z (6), then
/// y (3)) and `x`, three squeezed coordinates.
pub fn chi_point<T: Clone>(h: &[T], zy: &[T], x: &[T]) -> Vec<T> {
    assert_eq!(zy.len(), 9, "a χ layer's dense rounds: z (6), then y (3)");
    point_from_bound(h, &zy[6..], x, &zy[..6])
}

/// The witness layer's landing point from its one run of `nu + 12`
/// rounds in binding order, `h ‖ z ‖ y ‖ x`.
pub fn witness_point<T: Clone>(rs: &[T], nu: usize) -> Vec<T> {
    point_from_bound(&rs[..nu], &rs[nu + 6..nu + 9], &rs[nu + 9..nu + 12], &rs[nu..nu + 6])
}

/// A χ layer's z and y coordinates, LSB-first within each block: the
/// fold its output weight is contracted at
/// ([`crate::keccak::region::select::Landed::output_call`])
/// and its claim about `m` is made at ([`crate::keccak::chain`]).
#[derive(Clone, Debug)]
pub struct StateFold<V> {
    /// The 6 z coordinates, z's low bit first.
    pub z: [V; 6],
    /// The 3 y coordinates, y's low bit first.
    pub y: [V; 3],
}

impl<V: Clone> StateFold<V> {
    /// From the χ layer's nine dense rounds, z (6) then y (3), in binding
    /// order.
    pub fn chi(zy: &[V]) -> Self {
        assert_eq!(zy.len(), 9, "a χ layer's dense rounds: z (6), then y (3)");
        Self { z: std::array::from_fn(|k| zy[5 - k].clone()), y: std::array::from_fn(|b| zy[8 - b].clone()) }
    }

    /// A point's z and y blocks ([`split`]).
    pub fn of(c: Coords<'_, V>) -> Self {
        Self { z: std::array::from_fn(|k| c.z[k].clone()), y: std::array::from_fn(|b| c.y[b].clone()) }
    }
}

impl<V: morps_core::sym::Arith> StateFold<V> {
    /// The 12 state coordinates (`z ‖ x ‖ y`, [`Coords::state`]) with the
    /// `x` slots the bits of lane `x`.
    pub fn at_lane(&self, x: usize) -> [V; STATE_VARS] {
        let x = morps_core::mle::index_point::<V>(x, 3);
        std::array::from_fn(|i| match i {
            0..6 => self.z[i].clone(),
            6..9 => x[i - 6].clone(),
            _ => self.y[i - 9].clone(),
        })
    }
}

/// The state cell holding bit `bit` (0..8) of rate byte `byte`: rate byte
/// `k` is byte `k % 8` of lane `k / 8` (the sponge framing,
/// [`State::from_le_bytes`](crate::keccak::State::from_le_bytes)), and bit `j` of that byte is
/// `z = 8·(k % 8) + j`. The one composition of the sponge's byte view and
/// the state's cell view.
pub fn rate_bit_cell(byte: usize, bit: usize) -> usize {
    debug_assert!(bit < 8);
    Lane::new(byte / 8).cell(8 * (byte % 8) + bit)
}

/// Packed storage: the 25 real lanes in [`Lane`] order, `l = x + 5y`
/// ([`State::lanes`](crate::keccak::State::lanes)). Ghost duplicates and the x = 7 zero word are
/// reconstructed by the staging loops.
pub const PACKED_BLOCK_WORDS: usize = LANES;

/// Expand packed blocks to the full padded-zero 64-word layout with no
/// ghosts: the committed / evaluated polynomial (zeros at invalid cells).
pub fn expand_packed_plain(packed: &[u64]) -> Vec<u64> {
    let (blocks, rest) = packed.as_chunks::<PACKED_BLOCK_WORDS>();
    assert!(rest.is_empty(), "whole packed blocks");
    let mut out = vec![0u64; blocks.len() * BLOCK_WORDS];
    for (src, dst) in blocks.iter().zip_eq(out.as_chunks_mut::<BLOCK_WORDS>().0) {
        for l in Lane::ALL {
            dst[l.word()] = src[l.index()];
        }
    }
    out
}

/// A state as a 64-word block, ghosts written: word `(x + 5, y)` repeats
/// lane `(x, y)` for `x < 2`.
#[cfg(any(test, feature = "testing"))]
pub fn state_to_block(a: &State) -> [u64; BLOCK_WORDS] {
    let mut b = [0u64; BLOCK_WORDS];
    for l in Lane::ALL {
        b[l.word()] = a[l];
        if l.x() < 2 {
            b[cell(l.x() + 5, l.y(), 0) / LANE_BITS] = a[l];
        }
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rate's bytes land where [`rate_bit_cell`] says: a random rate laid
    /// as a state and stored as a block holds bit `j` of byte `k` at cell
    /// `rate_bit_cell(k, j)`, for every byte of the rate.
    #[test]
    fn rate_bit_cell_is_the_sponges_byte_view() {
        const RATE: usize = morps_hash::RATE;
        let mut s = morps_core::testing::Xorshift(0xF1E1_D001);
        let bytes: Vec<u8> = (0..RATE).map(|_| s.word() as u8).collect();
        let block = state_to_block(&State::from_le_bytes(&bytes));
        for (k, &byte) in bytes.iter().enumerate() {
            for j in 0..8 {
                let c = rate_bit_cell(k, j);
                assert_eq!((block[c / 64] >> (c % 64)) & 1, u64::from((byte >> j) & 1), "byte {k} bit {j}");
            }
        }
    }

    #[test]
    fn roundtrip_and_ghosts() {
        let mut s = 1u64;
        let a = State::from_lanes(std::array::from_fn(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            s
        }));
        let b = state_to_block(&a);
        for y in 0..5 {
            for x in 0..5 {
                assert_eq!(b[y * 8 + x], a[Lane::xy(x, y)]);
                // chi reads: +1 and +2 words are lanes (x+1 mod 5, y), (x+2 mod 5, y)
                assert_eq!(b[y * 8 + x + 1], a[Lane::xy((x + 1) % 5, y)]);
                assert_eq!(b[y * 8 + x + 2], a[Lane::xy((x + 2) % 5, y)]);
            }
            assert_eq!(b[y * 8 + 7], 0);
        }
        assert!(b[40..64].iter().all(|&w| w == 0));
    }

    /// The slot-map pin: a boolean point assembled by `point` is the indicator
    /// of `(h << STATE_VARS) | cell(x, y, z)` under `eq_table`, `split` inverts
    /// `point`, and a block's binding-order challenges land on the coordinates
    /// the rounds bound.
    #[test]
    fn point_is_the_index_in_slot_order() {
        use morps_core::F128;
        use morps_field::eq_table;
        let bits = morps_core::mle::index_point::<F128>;
        let nu = 3usize;
        for &(h, x, y, z) in &[(0usize, 0usize, 0usize, 0usize), (5, 4, 3, 63), (2, 1, 4, 8), (7, 3, 0, 1)] {
            let p = point(&bits(h, nu), &bits(y, 3), &bits(x, 3), &bits(z, 6));
            let tab = eq_table(&p);
            let idx = (h << STATE_VARS) | cell(x, y, z);
            for (j, &e) in tab.iter().enumerate() {
                assert_eq!(e == F128::ONE, j == idx, "h={h} x={x} y={y} z={z} at {j}");
            }
            let c = split(&p, nu);
            assert_eq!((c.z, c.x, c.y), (&bits(z, 6)[..], &bits(x, 3)[..], &bits(y, 3)[..]));
            assert_eq!(c.instance, &bits(h, nu)[..]);
            assert_eq!(c.state, &p[..STATE_VARS]);
            // Binding order is top bit first: the challenge bound at
            // round 0 of the z block is z's bit 5, slot 5 of the block.
            let rs_z: Vec<F128> = (0..6).map(|i| F128::from_u128(10 + i)).collect();
            let from_bound = point_from_bound(&bits(h, nu), &bits(y, 3), &bits(x, 3), &rs_z);
            assert_eq!(from_bound[5], rs_z[0]);
            assert_eq!(from_bound[0], rs_z[5]);
            assert_eq!(coords_from_bound(&coords_from_bound(&rs_z)), rs_z);
        }
    }
}
