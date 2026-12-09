//! The Keccak-f\[1600\] GKR prover and the selector statement: one output
//! layer, 23 interior χ layers and one witness layer, chained on one
//! transcript (`docs/keccak-gkr.tex` §5–§6); the statement over the
//! committed hash tables is [`region`] (`docs/selector-level.md`). This
//! module itself is the state in FIPS lane order ([`State`], [`Lane`]) and
//! its round decomposition; the permutation is `morps_hash`'s.
//!
//! Modules, in the order a proof uses them (listed here, where rustdoc
//! resolves the links): [`layout`] and [`witness`] (a state's cells and the
//! layer tables), [`inverse`] (the stepped tables), [`weight`] and [`map`]
//! (the weight side and `keccak.m`), [`msg`], [`prover`] (a χ layer and the
//! witness layer; kernels `docs/sumcheck-kernels.md` §7), [`chain`] (the
//! layers' prover, accumulation and verifier walk), [`sponge`], [`classes`],
//! [`live`] and [`dense`] (the hashes a proof lays out,
//! `docs/hash-layout.md`), [`region`], and the Keccak halves of [`cart`] and
//! [`leaf`]. The deployed proof over it is `morps_snark::recursion`'s.

pub mod cart;
pub mod chain;
pub mod classes;
pub mod dense;
pub mod inverse;
pub mod layout;
pub mod leaf;
pub mod live;
pub mod map;
pub mod msg;
pub mod prover;
pub mod region;
pub mod sponge;
pub mod weight;
pub mod witness;

use std::ops::{BitXorAssign, Index, IndexMut, Range};

use morps_field::ZipEq;

use morps_hash::batch::RHO;

use crate::keccak::layout::{BLOCK_WORDS, cell};

/// Lanes of a Keccak state.
pub const LANES: usize = 25;
/// Bits of one lane.
pub const LANE_BITS: usize = 64;
/// Rate lanes (`morps_hash::RATE / 8`): lanes `0..17`.
pub const RATE_LANES: usize = morps_hash::RATE / 8;
/// The first capacity lane, just past the rate.
pub const CAPACITY_LANE: usize = RATE_LANES;
/// The side-channel lane, rate bytes `[MESSAGE_RATE, RATE)` (`x = 1,
/// y = 3`), which carries no payload byte (`docs/hash-function.md` §4.1).
pub const SIDE_LANE: usize = morps_hash::MESSAGE_RATE / 8;

/// A lane of the state in FIPS-202 order, `l = x + 5y`: the order of
/// [`State`], of the sponge bytes (lane `l` is bytes `8l..8l+8`) and of
/// the 25-word packed block. Its place in the committed grid is
/// [`Lane::word`] (word `8y + x`, [`crate::keccak::layout`]).
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct Lane(u8);

impl Lane {
    /// The 25 lanes in order.
    pub const ALL: [Lane; LANES] = {
        let mut a = [Lane(0); LANES];
        let mut l = 0;
        while l < LANES {
            a[l] = Lane(l as u8);
            l += 1;
        }
        a
    };

    /// Lane `l`.
    #[inline]
    pub const fn new(l: usize) -> Lane {
        assert!(l < LANES, "a lane is 0..25");
        Lane(l as u8)
    }

    /// Lane `(x, y)`.
    #[inline]
    pub const fn xy(x: usize, y: usize) -> Lane {
        assert!(x < 5 && y < 5, "a lane's x and y are 0..5");
        Lane((x + 5 * y) as u8)
    }

    /// Its column `x`.
    #[inline]
    pub const fn x(self) -> usize {
        self.0 as usize % 5
    }

    /// Its row `y`.
    #[inline]
    pub const fn y(self) -> usize {
        self.0 as usize / 5
    }

    /// `l`, its slot in the packed block.
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Its ρ rotation offset.
    #[inline]
    pub const fn rho(self) -> u32 {
        RHO[self.0 as usize]
    }

    /// Its word of the committed grid, `8y + x` (`cell(x, y, 0) >> 6`).
    #[inline]
    pub const fn word(self) -> usize {
        cell(self.x(), self.y(), 0) / LANE_BITS
    }

    /// The lane grid word `w` holds, `None` for a ghost or padding word.
    #[inline]
    pub const fn of_word(w: usize) -> Option<Lane> {
        let (x, y) = (w % 8, w / 8);
        if w < BLOCK_WORDS && x < 5 && y < 5 { Some(Lane::xy(x, y)) } else { None }
    }

    /// The lane and bit `z` grid cell `c` holds, `None` for a ghost or
    /// padding cell.
    #[inline]
    pub const fn of_cell(c: usize) -> Option<(Lane, usize)> {
        match Lane::of_word(c / LANE_BITS) {
            Some(l) => Some((l, c % LANE_BITS)),
            None => None,
        }
    }

    /// The grid cell of its bit `z`, `cell(x, y, z)`.
    #[inline]
    pub const fn cell(self, z: usize) -> usize {
        cell(self.x(), self.y(), z)
    }

    /// Its 64 grid cells.
    #[inline]
    pub const fn cells(self) -> Range<usize> {
        self.cell(0)..self.cell(0) + LANE_BITS
    }

    /// The packed cell of its bit `z`, `64·l + z`.
    #[inline]
    pub const fn packed_cell(self, z: usize) -> usize {
        LANE_BITS * self.index() + z
    }

    /// Its 64 packed cells.
    #[inline]
    pub const fn packed_cells(self) -> Range<usize> {
        self.packed_cell(0)..self.packed_cell(0) + LANE_BITS
    }
}

/// A Keccak state: 25 lanes in FIPS-202 order, indexed by [`Lane`] (bit
/// `z` of lane `(x, y)` is bit `z` of the `u64`, FIPS-202's `A[x][y][z]`).
/// The array is the packed block and `f1600`'s input as it is.
#[derive(Copy, Clone, Default, Eq, PartialEq, Debug)]
pub struct State([u64; LANES]);

impl Index<Lane> for State {
    type Output = u64;
    #[inline(always)]
    fn index(&self, l: Lane) -> &u64 {
        &self.0[l.index()]
    }
}

impl IndexMut<Lane> for State {
    #[inline(always)]
    fn index_mut(&mut self, l: Lane) -> &mut u64 {
        &mut self.0[l.index()]
    }
}

impl BitXorAssign for State {
    /// Lane by lane: the sponge's absorb.
    #[inline]
    fn bitxor_assign(&mut self, m: State) {
        for (a, b) in self.0.iter_mut().zip_eq(m.0) {
            *a ^= b;
        }
    }
}

impl State {
    /// The lanes, `l = x + 5y`: also the 25-word packed block.
    #[inline]
    pub const fn lanes(&self) -> &[u64; LANES] {
        &self.0
    }

    /// The state of these lanes, `l = x + 5y`.
    #[inline]
    pub const fn from_lanes(l: [u64; LANES]) -> Self {
        Self(l)
    }

    /// The state of one packed block ([`State::lanes`]' order).
    ///
    /// # Panics
    ///
    /// If `b` is not 25 words.
    pub fn from_packed(b: &[u64]) -> Self {
        Self(b.try_into().expect("a packed block is 25 words"))
    }

    /// Sponge framing: lane `l` is bytes `8l..8l+8`, little-endian. A
    /// 200-byte state fills all 25 lanes; a 136-byte rate block fills the
    /// rate lanes and leaves the capacity zero.
    ///
    /// # Panics
    ///
    /// If `b` is longer than 200 bytes or not whole lanes.
    pub fn from_le_bytes(b: &[u8]) -> Self {
        let (words, rest) = b.as_chunks::<8>();
        assert!(words.len() <= LANES && rest.is_empty(), "a state is at most 25 whole lanes");
        let mut a = Self::default();
        for (lane, w) in a.0[..words.len()].iter_mut().zip_eq(words) {
            *lane = u64::from_le_bytes(*w);
        }
        a
    }

    /// The sponge bytes of the state: [`State::from_le_bytes`]' inverse.
    pub fn to_le_bytes(&self) -> [u8; 8 * LANES] {
        let mut b = [0u8; 8 * LANES];
        for (d, lane) in b.as_chunks_mut::<8>().0.iter_mut().zip_eq(&self.0) {
            *d = lane.to_le_bytes();
        }
        b
    }

    /// The parity plane: `c[x]` is the XOR of column `x`'s five lanes.
    #[inline(always)]
    pub fn parities(&self) -> [u64; 5] {
        let a = |x, y| self[Lane::xy(x, y)];
        std::array::from_fn(|x| a(x, 0) ^ a(x, 1) ^ a(x, 2) ^ a(x, 3) ^ a(x, 4))
    }

    /// θ: every lane XORs `c[x−1] ⊕ rot(c[x+1], 1)` of the parity plane.
    #[inline(always)]
    pub fn theta(&self) -> State {
        let c = self.parities();
        let mut t = *self;
        for x in 0..5 {
            let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
            for y in 0..5 {
                t[Lane::xy(x, y)] ^= d;
            }
        }
        t
    }

    /// ρ then π: `b[y][(2x+3y) mod 5] = rot(t[x][y], ρ(x, y))`.
    #[inline(always)]
    pub fn rho_pi(&self) -> State {
        let mut b = State::default();
        for x in 0..5 {
            for y in 0..5 {
                let l = Lane::xy(x, y);
                b[Lane::xy(y, (2 * x + 3 * y) % 5)] = self[l].rotate_left(l.rho());
            }
        }
        b
    }

    /// χ, per row of five lanes (no ι).
    #[inline(always)]
    pub fn chi(&self) -> State {
        let mut out = State::default();
        for x in 0..5 {
            for y in 0..5 {
                let a = |x, y| self[Lane::xy(x, y)];
                out[Lane::xy(x, y)] = a(x, y) ^ (!a((x + 1) % 5, y) & a((x + 2) % 5, y));
            }
        }
        out
    }

    /// One full round: θ, ρπ, χ, ι.
    #[inline]
    pub fn round(&self, rc: u64) -> State {
        let mut out = self.theta().rho_pi().chi();
        out[Lane::xy(0, 0)] ^= rc;
        out
    }
}

/// Keccak-f\[1600\] on a state: `morps_hash`'s permutation, counted by
/// `morps_hash::perm_count`. The rounds above are its decomposition for the
/// witness, not a second permutation.
pub fn keccak_f(mut a: State) -> State {
    morps_hash::permute_lanes(&mut a.0);
    a
}

#[cfg(test)]
mod tests {
    use super::*;
    use morps_hash::batch::RC;

    /// The 24 rounds the witness steps through compose to the permutation:
    /// the zero state and a run of states each the last one's image with a
    /// lane flipped.
    #[test]
    fn the_rounds_are_the_permutation() {
        let mut st = State::default();
        for i in 0..64 {
            assert_eq!(RC.iter().fold(st, |a, &rc| a.round(rc)), keccak_f(st), "state {i}");
            st = keccak_f(st);
            st[Lane::xy(i % 5, (i / 5) % 5)] ^= 0x9E37_79B9_7F4A_7C15u64.rotate_left(i as u32);
        }
    }

    /// FIPS-202 test vector: Keccak-f[1600] applied to the zero state.
    #[test]
    fn zero_state_vector() {
        let out = keccak_f(State::default());
        // First plane of the known result (XKCP reference, lane order
        // A[x][y], x fastest).
        assert_eq!(out[Lane::xy(0, 0)], 0xF1258F7940E1DDE7);
        assert_eq!(out[Lane::xy(1, 0)], 0x84D5CCF933C0478A);
        assert_eq!(out[Lane::xy(2, 0)], 0xD598261EA65AA9EE);
        assert_eq!(out[Lane::xy(3, 0)], 0xBD1547306F80494D);
        assert_eq!(out[Lane::xy(4, 0)], 0x8B284E056253D057);
        // Applying it twice must match the reference chain property:
        let out2 = keccak_f(out);
        assert_ne!(out2, out);
    }
}
