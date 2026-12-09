//! Inverse Keccak-f round, for the chain's stepped layer tables
//! ([`crate::keccak::chain::Stepped`]): the layer walk consumes tables in the
//! order the inverse permutation produces them, so one live state per
//! instance replaces the 24 stored layer tables.
//!
//! Iota is self-inverse; rho/pi invert directly; chi (row length 5)
//! inverts by the fixed-point iteration a <- b ^ (~a<<1 & a<<2), three
//! iterations (degree 3), checked against the 32-entry row S-box. Theta's
//! inverse is B + M(parities(B)) with M = D . T^{-1} one fixed F2-linear
//! map on the 320-bit parity plane; M commutes with lane rotation, so each
//! output parity lane is an XOR of five cyclic 64-bit carry-less
//! convolutions (one PMULL plus one fold each, z^64 = 1). The 25 lane
//! constants are extracted by probing T^{-1} (320-bit Gauss-Jordan) with
//! z-impulses ([`InvTheta::new`]).

use crate::keccak::{Lane, State};
use morps_field::ZipEq;

// ---------------------------------------------------------------- chi

/// Bitsliced chi^{-1}: three fixed-point iterations (degree 3).
#[inline]
pub fn inv_chi(b: &State) -> State {
    let mut a = *b;
    for _ in 0..3 {
        let prev = a;
        for y in 0..5 {
            for x in 0..5 {
                a[Lane::xy(x, y)] = b[Lane::xy(x, y)] ^ (!prev[Lane::xy((x + 1) % 5, y)] & prev[Lane::xy((x + 2) % 5, y)]);
            }
        }
    }
    a
}

// -------------------------------------------------------------- theta

/// A lane constant as [`cconv`] takes it: itself where the target has
/// PMULL; elsewhere (wasm) its convolutions with every byte, since a
/// product by a fixed constant is cheaper by table there.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
type Mu = u64;
#[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
type Mu = [u64; 256];

/// [`Mu`] of the constant `b`.
fn mu_of(b: u64) -> Mu {
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    {
        b
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
    {
        // Entry `e` is the sum of `b`'s rotations at `e`'s bits.
        let mut t = [0u64; 256];
        for bit in 0..8 {
            let h = 1 << bit;
            for e in 0..h {
                t[h + e] = t[e] ^ b.rotate_left(bit as u32);
            }
        }
        t
    }
}

/// Cyclic 64-bit carry-less convolution of `a` with a constant, mod
/// z^64 + 1: one 64×64 carry-less product folded at z^64 where the target
/// has PMULL; elsewhere one lookup a byte of `a`, byte `k`'s rotated by
/// `8k` (the convolution commutes with rotation).
#[inline]
fn cconv(a: u64, b: &Mu) -> u64 {
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    unsafe {
        use std::arch::aarch64::*;
        let p: u128 = vmull_p64(a, *b);
        (p as u64) ^ ((p >> 64) as u64)
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
    {
        (0..8).fold(0, |r, k| r ^ b[(a >> (8 * k)) as usize & 255].rotate_left(8 * k))
    }
}

/// [`cconv`] bit by bit: the reference it is checked against.
#[cfg(test)]
fn cconv_scalar(a: u64, b: u64) -> u64 {
    let (mut lo, mut hi) = (0u64, 0u64);
    for i in 0..64 {
        if (b >> i) & 1 == 1 {
            lo ^= a << i;
            if i > 0 {
                hi ^= a >> (64 - i);
            }
        }
    }
    lo ^ hi
}

/// theta's action on the parity plane: T(C)[x] = C[x] + C[x-1] + rot(C[x+1], 1).
#[inline]
fn t_map(c: &[u64; 5]) -> [u64; 5] {
    let mut out = [0u64; 5];
    for x in 0..5 {
        out[x] = c[x] ^ c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
    }
    out
}

/// theta's lane correction from ORIGINAL parities: D(C)[x] = C[x-1] + rot(C[x+1], 1).
#[inline]
fn d_map(c: &[u64; 5]) -> [u64; 5] {
    let mut out = [0u64; 5];
    for x in 0..5 {
        out[x] = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
    }
    out
}

/// Precomputed inverse-theta: `mu[out][in]` = the z-impulse response of
/// the correction map M = D . T^{-1}.
pub struct InvTheta {
    mu: Box<[[Mu; 5]; 5]>,
}

impl InvTheta {
    /// Derive the 25 lane constants: build `T` as a 320×320 bit matrix,
    /// invert it by Gauss–Jordan, probe `D · T⁻¹` with z-impulses, and
    /// self-check `inv_theta ∘ theta` on pseudorandom states.
    pub fn new() -> Self {
        // Build T as a 320x320 bit matrix (columns = T(basis vector)),
        // invert by Gauss-Jordan on [u64; 5] rows, extract impulse
        // responses of D . T^{-1}.
        let idx = |x: usize, z: usize| x * 64 + z;
        let mut cols: Vec<[u64; 5]> = Vec::with_capacity(320);
        for x in 0..5 {
            for z in 0..64 {
                let mut e = [0u64; 5];
                e[x] = 1u64 << z;
                cols.push(t_map(&e));
            }
        }
        // rows[j] = bitset over column index i of cols[i] bit j.
        let mut rows = vec![[0u64; 5]; 320];
        for (i, col) in cols.iter().enumerate() {
            for x in 0..5 {
                let mut w = col[x];
                while w != 0 {
                    let z = w.trailing_zeros() as usize;
                    rows[idx(x, z)][i / 64] |= 1u64 << (i % 64);
                    w &= w - 1;
                }
            }
        }
        let mut aug = vec![[0u64; 5]; 320];
        for (j, a) in aug.iter_mut().enumerate() {
            a[j / 64] = 1u64 << (j % 64);
        }
        for col in 0..320usize {
            let piv = (col..320).find(|&r| (rows[r][col / 64] >> (col % 64)) & 1 == 1).expect("T is invertible");
            rows.swap(col, piv);
            aug.swap(col, piv);
            let (prow, paug) = (rows[col], aug[col]);
            for r in 0..320 {
                if r != col && (rows[r][col / 64] >> (col % 64)) & 1 == 1 {
                    for k in 0..5 {
                        rows[r][k] ^= prow[k];
                        aug[r][k] ^= paug[k];
                    }
                }
            }
        }
        // aug rows now express T^{-1}: output bit j = <aug[j], input>.
        // Apply T^{-1} to the 5 z-impulses e_{in,z=0}, then D, to get mu.
        let mut mu = [[0u64; 5]; 5];
        for xin in 0..5 {
            // T^{-1}(e_{xin,0}): output bit j set iff aug[j] has bit idx(xin,0).
            let (w, bit) = (idx(xin, 0) / 64, idx(xin, 0) % 64);
            let mut v = [0u64; 5];
            for j in 0..320 {
                if (aug[j][w] >> bit) & 1 == 1 {
                    v[j / 64] |= 1u64 << (j % 64);
                }
            }
            let d = d_map(&v);
            for (row, dx) in mu.iter_mut().zip_eq(d) {
                row[xin] = dx;
            }
        }
        let it = Self { mu: Box::new(mu.map(|row| row.map(mu_of))) };
        // Self-check: inv_theta(theta(A)) == A on every one-bit state, which
        // spans the states: both maps are linear.
        #[cfg(debug_assertions)]
        for bit in 0..25 * 64 {
            let a = State::from_lanes(std::array::from_fn(|l| if l == bit / 64 { 1 << (bit % 64) } else { 0 }));
            let mut b = a.theta();
            it.apply_inv(&mut b);
            debug_assert_eq!(a, b, "InvTheta self-check failed");
        }
        it
    }

    /// In-place theta^{-1}: B -> B + M(parities(B)) broadcast per column.
    #[inline]
    pub fn apply_inv(&self, b: &mut State) {
        let c = b.parities();
        for xout in 0..5 {
            let mut d = 0u64;
            for (cx, m) in c.iter().zip_eq(&self.mu[xout]) {
                d ^= cconv(*cx, m);
            }
            for y in 0..5 {
                b[Lane::xy(xout, y)] ^= d;
            }
        }
    }
}

impl Default for InvTheta {
    fn default() -> Self {
        Self::new()
    }
}

// -------------------------------------------------------------- round

/// Inverse of [`State::round`]: undo iota, chi, rho+pi, theta.
pub fn inv_round(b: &State, rc: u64, it: &InvTheta) -> State {
    inv_round_m(b, rc, it).0
}

/// [`inv_round`] and the state it passes through after undoing chi:
/// `(A, m(A))` for `b = round(A, rc)`, `m = pi . rho . theta`
/// ([`crate::keccak::witness::m_state`]) — the χ layer table of `A`, which a
/// caller stepping backward packs without recomputing it.
pub fn inv_round_m(b: &State, rc: u64, it: &InvTheta) -> (State, State) {
    let mut s = *b;
    s[Lane::xy(0, 0)] ^= rc;
    let s = inv_chi(&s);
    // forward: b[y][(2x+3y)%5] = t[x][y] <<< ρ(x, y)
    let mut t = State::default();
    for y in 0..5 {
        for x in 0..5 {
            let l = Lane::xy(x, y);
            t[l] = s[Lane::xy(y, (2 * x + 3 * y) % 5)].rotate_right(l.rho());
        }
    }
    let mut a = t;
    it.apply_inv(&mut a);
    (a, s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use morps_core::testing::Xorshift;
    use morps_hash::batch::RC;

    fn rand_state(r: &mut Xorshift) -> State {
        State::from_lanes(std::array::from_fn(|_| r.word()))
    }

    /// chi^{-1} against the brute-force 32-entry row S-box.
    #[test]
    fn inv_chi_matches_sbox() {
        // Ground-truth inverse via the row S-box.
        let chi_row = |r: u32| -> u32 {
            let mut o = 0;
            for x in 0..5u32 {
                let b = (r >> x) & 1;
                let b1 = (r >> ((x + 1) % 5)) & 1;
                let b2 = (r >> ((x + 2) % 5)) & 1;
                o |= (b ^ ((b1 ^ 1) & b2)) << x;
            }
            o
        };
        let mut inv = [0u32; 32];
        for r in 0..32u32 {
            inv[chi_row(r) as usize] = r;
        }
        let mut s = Xorshift(7);
        for _ in 0..8 {
            let a = rand_state(&mut s);
            let b = a.chi();
            // bitsliced inverse
            assert_eq!(inv_chi(&b), a);
            // spot-check row semantics against the S-box on plane y=0, z=0..64
            for z in 0..64 {
                let mut row = 0u32;
                for x in 0..5 {
                    row |= (((b[Lane::xy(x, 0)] >> z) & 1) as u32) << x;
                }
                let mut arow = 0u32;
                for x in 0..5 {
                    arow |= (((a[Lane::xy(x, 0)] >> z) & 1) as u32) << x;
                }
                assert_eq!(inv[row as usize], arow);
            }
        }
    }

    #[test]
    fn cconv_matches_scalar() {
        let mut s = Xorshift(3);
        for _ in 0..64 {
            let (a, b) = (s.word(), s.word());
            assert_eq!(cconv(a, &mu_of(b)), cconv_scalar(a, b));
        }
    }

    #[test]
    fn inv_round_roundtrip_and_full_permutation() {
        let it = InvTheta::new();
        let mut s = Xorshift(42);
        for _ in 0..4 {
            let a = rand_state(&mut s);
            for (i, &rc) in RC.iter().enumerate() {
                let b = a.round(rc);
                assert_eq!(inv_round(&b, rc, &it), a, "round {i}");
            }
            // full permutation forward then 24 inverse steps back.
            let mut cur = a;
            for &rc in RC.iter() {
                cur = cur.round(rc);
            }
            for &rc in RC.iter().rev() {
                cur = inv_round(&cur, rc, &it);
            }
            assert_eq!(cur, a);
            // The state after undoing chi is the layer table m(A).
            let b = a.round(RC[5]);
            assert_eq!(inv_round_m(&b, RC[5], &it), (a, crate::keccak::witness::m_state(&a)));
        }
    }
}
