//! **Several Keccak-f\[1600\] states per call**: for work that runs many
//! independent permutations (the grinds [`crate::grind`]'s own kernel does
//! not take, and two hashes in lockstep, [`crate::Framed::absorb_pair`]),
//! not for one duplex, whose permutations are sequential.
//!
//! [`permute_batch`] (and [`permute_pair`], on two states held apart)
//! permutes [`BATCH`] = 2 states: on aarch64 with the SHA3 extension in the
//! two halves of each NEON register (`EOR3`/`RAX1`/`XAR`/`BCAX`); on wasm
//! with `simd128` in the two `i64x2` lanes of a `v128` (rotations as two
//! shifts and an OR, χ by `andnot`); elsewhere as two `keccak::f1600` calls.
//! Nothing here counts permutations (`perm_count`); the caller adds what it ran.

/// States per [`permute_batch`] call.
pub const BATCH: usize = 2;

/// Keccak-f\[1600\]'s 24 round constants (FIPS 202 §3.2.5). Not gated
/// with the kernels below: `morps-iop`'s witness rounds read them on
/// every target.
pub const RC: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808A,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808B,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008A,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000A,
    0x0000_0000_8000_808B,
    0x8000_0000_0000_008B,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800A,
    0x8000_0000_8000_000A,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

/// ρ's left rotation of lane `x + 5y` (FIPS 202 §3.2.2); on every
/// target, as [`RC`].
pub const RHO: [u32; 25] = [0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14];

/// π's destination of lane `x + 5y`: lane `y + 5((2x + 3y) mod 5)`
/// (FIPS 202 §3.2.3, read forwards).
#[cfg(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128")))]
pub(crate) const PI: [usize; 25] = {
    let mut pi = [0; 25];
    let mut i = 0;
    while i < 25 {
        let (x, y) = (i % 5, i / 5);
        pi[i] = y + 5 * ((2 * x + 3 * y) % 5);
        i += 1;
    }
    pi
};

/// Permute [`BATCH`] independent states.
pub fn permute_batch(states: &mut [[u64; 25]; BATCH]) {
    let [a, b] = states;
    permute_pair(a, b);
}

/// Permute two independent states held apart (two sponges' lanes): the
/// pair kernel of [`permute_batch`].
pub fn permute_pair(a: &mut [u64; 25], b: &mut [u64; 25]) {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("sha3") {
        // SAFETY: the `sha3` feature (and with it NEON) was detected just above.
        unsafe { neon::f1600_x2(a, b) };
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        simd128::f1600_x2(a, b);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        keccak::f1600(a);
        keccak::f1600(b);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod simd128 {
    //! The pair on wasm `simd128`: state `a` in lane 0, `b` in lane 1. The
    //! feature is a compile-time one on wasm, so nothing here is unsafe.

    use super::{PI, RC, RHO};
    use core::arch::wasm32::*;

    /// Left rotation of both lanes by `N` (`0 < N < 64`).
    #[inline(always)]
    fn rotl<const N: u32>(x: v128) -> v128 {
        v128_or(i64x2_shl(x, N), u64x2_shr(x, 64 - N))
    }

    /// One round on both lanes, unrolled by hand: every index and rotation
    /// a constant. Left as loops, the rotations were by a variable count
    /// behind a branch and the pair ran at 2.5× the cost of two scalar
    /// permutations.
    #[inline(always)]
    fn round(a: &mut [v128; 25], rc: u64) {
        macro_rules! theta_c {
            ($($x:literal)*) => {[$(
                v128_xor(v128_xor(v128_xor(a[$x], a[$x + 5]), v128_xor(a[$x + 10], a[$x + 15])), a[$x + 20])
            ),*]};
        }
        let c: [v128; 5] = theta_c!(0 1 2 3 4);
        macro_rules! theta_d {
            ($($x:literal)*) => {[$(v128_xor(c[($x + 4) % 5], rotl::<1>(c[($x + 1) % 5]))),*]};
        }
        let d: [v128; 5] = theta_d!(0 1 2 3 4);
        let mut b = [u64x2_splat(0); 25];
        b[0] = v128_xor(a[0], d[0]);
        macro_rules! rho_pi {
            ($($i:literal)*) => {$(
                b[PI[$i]] = rotl::<{ RHO[$i] }>(v128_xor(a[$i], d[$i % 5]));
            )*};
        }
        rho_pi!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24);
        macro_rules! chi {
            ($($i:literal)*) => {$(
                // b[x] ⊕ (¬b[x+1] ∧ b[x+2]); `andnot(m, n)` is `m ∧ ¬n`.
                a[$i] = v128_xor(b[$i], v128_andnot(b[$i - $i % 5 + ($i + 2) % 5], b[$i - $i % 5 + ($i + 1) % 5]));
            )*};
        }
        chi!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24);
        a[0] = v128_xor(a[0], u64x2_splat(rc));
    }

    pub(super) fn f1600_x2(a: &mut [u64; 25], b: &mut [u64; 25]) {
        let mut s: [v128; 25] = core::array::from_fn(|i| u64x2(a[i], b[i]));
        for rc in RC {
            round(&mut s, rc);
        }
        for i in 0..25 {
            a[i] = u64x2_extract_lane::<0>(s[i]);
            b[i] = u64x2_extract_lane::<1>(s[i]);
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    //! The vector rounds. Every function is `#[target_feature(enable =
    //! "sha3")]`, so the intrinsics are safe to call inside it and calling
    //! it is the one unsafe step, taken by the dispatcher above after
    //! runtime detection.

    use super::{PI, RC, RHO};
    use core::arch::aarch64::*;

    type Pair = [uint64x2_t; 25];

    /// Lane `i` of `a` in the low half, of `b` in the high half.
    #[inline]
    #[target_feature(enable = "sha3")]
    fn load(a: &[u64; 25], b: &[u64; 25]) -> Pair {
        let mut s = [vdupq_n_u64(0); 25];
        for i in 0..25 {
            s[i] = vcombine_u64(vcreate_u64(a[i]), vcreate_u64(b[i]));
        }
        s
    }

    #[inline]
    #[target_feature(enable = "sha3")]
    fn store(s: &Pair, a: &mut [u64; 25], b: &mut [u64; 25]) {
        for i in 0..25 {
            a[i] = vgetq_lane_u64::<0>(s[i]);
            b[i] = vgetq_lane_u64::<1>(s[i]);
        }
    }

    /// One round on both halves: θ by `EOR3` and `RAX1`, ρ and π by `XAR`
    /// (θ's column parity folded into the rotation), χ by `BCAX`, ι by `EOR`.
    #[inline]
    #[target_feature(enable = "sha3")]
    fn round(a: &mut Pair, rc: u64) {
        let mut c = [vdupq_n_u64(0); 5];
        for x in 0..5 {
            c[x] = veor3q_u64(veor3q_u64(a[x], a[x + 5], a[x + 10]), a[x + 15], a[x + 20]);
        }
        // D[x] = C[x − 1] ⊕ rotl(C[x + 1], 1).
        let mut d = [vdupq_n_u64(0); 5];
        for x in 0..5 {
            d[x] = vrax1q_u64(c[(x + 4) % 5], c[(x + 1) % 5]);
        }
        let mut b = [vdupq_n_u64(0); 25];
        // `XAR` rotates right by an immediate, so ρ's left rotation by `r`
        // is a right rotation by `(64 − r) mod 64`.
        macro_rules! rho_pi {
            ($($i:literal)*) => {$(
                b[PI[$i]] = vxarq_u64::<{ ((64 - RHO[$i]) % 64) as i32 }>(a[$i], d[$i % 5]);
            )*};
        }
        rho_pi!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24);
        for y in (0..25).step_by(5) {
            for x in 0..5 {
                // BCAX(n, m, a) = n ⊕ (m ∧ ¬a): χ's b[x] ⊕ (¬b[x+1] ∧ b[x+2]).
                a[y + x] = vbcaxq_u64(b[y + x], b[y + (x + 2) % 5], b[y + (x + 1) % 5]);
            }
        }
        a[0] = veorq_u64(a[0], vdupq_n_u64(rc));
    }

    #[target_feature(enable = "sha3")]
    pub(super) fn f1600_x2(a: &mut [u64; 25], b: &mut [u64; 25]) {
        let mut s = load(a, b);
        for rc in RC {
            round(&mut s, rc);
        }
        store(&s, a, b);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Random lanes, by SplitMix64.
    fn states<const N: usize>(seed: u64) -> [[u64; 25]; N] {
        let mut x = morps_field::testing::SplitMix(seed);
        core::array::from_fn(|_| core::array::from_fn(|_| x.word()))
    }

    fn reference<const N: usize>(mut s: [[u64; 25]; N]) -> [[u64; 25]; N] {
        for s in &mut s {
            keccak::f1600(s);
        }
        s
    }

    /// The batch is `keccak::f1600` on each of its states, every
    /// lane of every state (so both halves of every vector register), over
    /// random states and the all-zero one.
    #[test]
    fn every_batch_is_keccak_on_each_state() {
        for seed in 0..500u64 {
            let s = if seed == 0 { [[0u64; 25]; BATCH] } else { states::<BATCH>(seed) };
            let mut b = s;
            permute_batch(&mut b);
            assert_eq!(b, reference(s), "batch, seed {seed}");
        }
    }
}
