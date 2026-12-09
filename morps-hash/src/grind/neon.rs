//! The grind's kernel on aarch64 with the SHA3 extension
//! (`docs/hash-function.md` §5.1): two attempts, nonces `n` and `n + 1`, in
//! the two 64-bit halves of each NEON register, the nonce-zero template
//! prepared once per search ([`Prep`]).
//!
//! - **round 1, partial** ([`first`]): the nonce moves column parity `C[x₀]`
//!   only, hence `D[x₀ ± 1]`, so it reaches 11 lanes after π, each one `XAR`
//!   of the precomputed lane with the nonce vector; the other lanes, and
//!   χ outputs of nonce-free inputs, are loaded.
//! - **rounds 2–23** ([`rounds`]): the XKCP ARMv8-SHA3 round loop in inline
//!   assembly, the state in `v0`–`v24`, ρπ through `v25`–`v31`, no stack.
//! - **round 24, partial** ([`last`]): θ's five parities, then χ of the
//!   tested lane (1 or 3) alone; its low bits are checked, low half first.
//!
//! Monomorphised on the nonce lane (`2·slot`, the even lanes below 16) and
//! the tested lane; any other shape takes the portable path.

use crate::batch::{PI, RC, RHO};
use core::arch::aarch64::*;

/// A pair of states, lane `i` of each in the two halves of `s[i]`.
type State = [uint64x2_t; 25];

/// The scan of one shape: the smallest winner in `lo..hi` (`hi − lo` even),
/// given the template's [`Prep`] and the tested bits' mask. Unsafe to call
/// only because it needs the `sha3` feature, which [`kernel`]'s caller
/// detects.
pub(super) type ScanFn = unsafe fn(&Prep, u64, u64, u64) -> Option<u64>;

/// `SRC[j]`: the lane π moves to lane `j`.
const SRC: [usize; 25] = {
    let mut s = [0; 25];
    let mut i = 0;
    while i < 25 {
        s[PI[i]] = i;
        i += 1;
    }
    s
};

/// `XAR`'s immediate for ρπ's destination `j`: `XAR` rotates right, ρ left.
const fn xr(j: usize) -> i32 {
    ((64 - RHO[SRC[j]]) % 64) as i32
}

/// How the nonce in lane `l` reaches lane `i` after round 1's θ: `0` not at
/// all, `1` as itself (lane `l`, and column `x₀ + 1` through `D[x₀ + 1]`),
/// `2` rotated left by one (column `x₀ − 1` through `D[x₀ − 1]`).
const fn kind(l: usize, i: usize) -> u8 {
    let (x0, x) = (l % 5, i % 5);
    if i == l || x == (x0 + 1) % 5 {
        1
    } else if x == (x0 + 4) % 5 {
        2
    } else {
        0
    }
}

/// The lane `k` steps along lane `j`'s row (χ's neighbours).
const fn nb(j: usize, k: usize) -> usize {
    j - j % 5 + (j % 5 + k) % 5
}

/// Whether round 1's χ output `j` depends on the nonce in lane `l`.
const fn hit(l: usize, j: usize) -> bool {
    kind(l, SRC[j]) != 0 || kind(l, SRC[nb(j, 1)]) != 0 || kind(l, SRC[nb(j, 2)]) != 0
}

/// The nonce-free part of round 1 per destination lane `j` after π, for
/// the template with the nonce zero.
pub(super) struct Prep {
    /// The template after θ, before ρ: what the nonce's `XAR` starts from.
    pre: [u64; 25],
    /// The template after θ, ρ and π.
    b0: [u64; 25],
    /// The template after round 1, ι included.
    a1: [u64; 25],
}

impl Prep {
    pub(super) fn new(t: &[u64; 25]) -> Self {
        let c: [u64; 5] = core::array::from_fn(|x| t[x] ^ t[x + 5] ^ t[x + 10] ^ t[x + 15] ^ t[x + 20]);
        let d: [u64; 5] = core::array::from_fn(|x| c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1));
        let pre: [u64; 25] = core::array::from_fn(|j| t[SRC[j]] ^ d[SRC[j] % 5]);
        let b0: [u64; 25] = core::array::from_fn(|j| pre[j].rotate_left(RHO[SRC[j]]));
        let mut a1: [u64; 25] = core::array::from_fn(|j| b0[j] ^ (!b0[nb(j, 1)] & b0[nb(j, 2)]));
        a1[0] ^= RC[0];
        Self { pre, b0, a1 }
    }
}

/// `x` in both halves.
#[inline]
#[target_feature(enable = "sha3")]
fn dup(x: &u64) -> uint64x2_t {
    // SAFETY: `x` is a valid `u64` reference.
    unsafe { vld1q_dup_u64(x) }
}

/// Round 1 of the template with the nonce vector `nv` in lane `L`.
#[inline]
#[target_feature(enable = "sha3")]
fn first<const L: usize>(p: &Prep, nv: uint64x2_t) -> State {
    // `RAX1(0, n)` is `n` rotated left by one.
    let nv1 = vrax1q_u64(vdupq_n_u64(0), nv);
    let mut b = [vdupq_n_u64(0); 25];
    macro_rules! rho_pi {
        ($($j:literal)*) => {$(
            b[$j] = match kind(L, SRC[$j]) {
                0 => dup(&p.b0[$j]),
                1 => vxarq_u64::<{ xr($j) }>(dup(&p.pre[$j]), nv),
                _ => vxarq_u64::<{ xr($j) }>(dup(&p.pre[$j]), nv1),
            };
        )*};
    }
    rho_pi!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24);
    let mut a = [vdupq_n_u64(0); 25];
    macro_rules! chi {
        ($($j:literal)*) => {$(
            // BCAX(n, m, a) = n ⊕ (m ∧ ¬a): χ's b[x] ⊕ (¬b[x+1] ∧ b[x+2]).
            a[$j] = if hit(L, $j) {
                vbcaxq_u64(b[$j], b[nb($j, 2)], b[nb($j, 1)])
            } else {
                dup(&p.a1[$j])
            };
        )*};
    }
    chi!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24);
    if hit(L, 0) {
        a[0] = veorq_u64(a[0], vdupq_n_u64(RC[0]));
    }
    a
}

/// The full rounds whose constants are `rc` (at least one), on the state in
/// place: the XKCP loop with the state pinned to `v0`–`v24`.
#[inline]
#[target_feature(enable = "sha3")]
fn rounds(s: &mut State, rc: &[u64]) {
    debug_assert!(!rc.is_empty());
    // SAFETY: the `sha3` feature is enabled on this function. The assembly
    // reads `rc.len()` constants from `rc`, touches no other memory and no
    // register it does not name, and leaves the stack alone.
    unsafe {
        core::arch::asm!(
            "2:",
            "sub x8, x8, #1",
            // θ: column parities by EOR3, D by RAX1.
            "eor3 v25.16b, v20.16b, v15.16b, v10.16b",
            "eor3 v26.16b, v21.16b, v16.16b, v11.16b",
            "eor3 v27.16b, v22.16b, v17.16b, v12.16b",
            "eor3 v28.16b, v23.16b, v18.16b, v13.16b",
            "eor3 v29.16b, v24.16b, v19.16b, v14.16b",
            "eor3 v25.16b, v25.16b, v5.16b, v0.16b",
            "eor3 v26.16b, v26.16b, v6.16b, v1.16b",
            "eor3 v27.16b, v27.16b, v7.16b, v2.16b",
            "eor3 v28.16b, v28.16b, v8.16b, v3.16b",
            "eor3 v29.16b, v29.16b, v9.16b, v4.16b",
            "rax1 v30.2d, v25.2d, v27.2d",
            "rax1 v31.2d, v26.2d, v28.2d",
            "rax1 v27.2d, v27.2d, v29.2d",
            "rax1 v28.2d, v28.2d, v25.2d",
            "rax1 v29.2d, v29.2d, v26.2d",
            // ρ and π in place by XAR, θ's D folded in.
            "eor v0.16b, v0.16b, v29.16b",
            "xar v25.2d, v1.2d, v30.2d, #64 - 1",
            "xar v1.2d, v6.2d, v30.2d, #64 - 44",
            "xar v6.2d, v9.2d, v28.2d, #64 - 20",
            "xar v9.2d, v22.2d, v31.2d, #64 - 61",
            "xar v22.2d, v14.2d, v28.2d, #64 - 39",
            "xar v14.2d, v20.2d, v29.2d, #64 - 18",
            "xar v26.2d, v2.2d, v31.2d, #64 - 62",
            "xar v2.2d, v12.2d, v31.2d, #64 - 43",
            "xar v12.2d, v13.2d, v27.2d, #64 - 25",
            "xar v13.2d, v19.2d, v28.2d, #64 - 8",
            "xar v19.2d, v23.2d, v27.2d, #64 - 56",
            "xar v23.2d, v15.2d, v29.2d, #64 - 41",
            "xar v15.2d, v4.2d, v28.2d, #64 - 27",
            "xar v28.2d, v24.2d, v28.2d, #64 - 14",
            "xar v24.2d, v21.2d, v30.2d, #64 - 2",
            "xar v8.2d, v8.2d, v27.2d, #64 - 55",
            "xar v4.2d, v16.2d, v30.2d, #64 - 45",
            "xar v16.2d, v5.2d, v29.2d, #64 - 36",
            "xar v5.2d, v3.2d, v27.2d, #64 - 28",
            "xar v27.2d, v18.2d, v27.2d, #64 - 21",
            "xar v3.2d, v17.2d, v31.2d, #64 - 15",
            "xar v30.2d, v11.2d, v30.2d, #64 - 10",
            "xar v31.2d, v7.2d, v31.2d, #64 - 6",
            "xar v29.2d, v10.2d, v29.2d, #64 - 3",
            // χ by BCAX, ι by EOR.
            "bcax v20.16b, v26.16b, v22.16b, v8.16b",
            "bcax v21.16b, v8.16b, v23.16b, v22.16b",
            "bcax v22.16b, v22.16b, v24.16b, v23.16b",
            "bcax v23.16b, v23.16b, v26.16b, v24.16b",
            "bcax v24.16b, v24.16b, v8.16b, v26.16b",
            "ld1r {{v26.2d}}, [x1], #8",
            "bcax v17.16b, v30.16b, v19.16b, v3.16b",
            "bcax v18.16b, v3.16b, v15.16b, v19.16b",
            "bcax v19.16b, v19.16b, v16.16b, v15.16b",
            "bcax v15.16b, v15.16b, v30.16b, v16.16b",
            "bcax v16.16b, v16.16b, v3.16b, v30.16b",
            "bcax v10.16b, v25.16b, v12.16b, v31.16b",
            "bcax v11.16b, v31.16b, v13.16b, v12.16b",
            "bcax v12.16b, v12.16b, v14.16b, v13.16b",
            "bcax v13.16b, v13.16b, v25.16b, v14.16b",
            "bcax v14.16b, v14.16b, v31.16b, v25.16b",
            "bcax v7.16b, v29.16b, v9.16b, v4.16b",
            "bcax v8.16b, v4.16b, v5.16b, v9.16b",
            "bcax v9.16b, v9.16b, v6.16b, v5.16b",
            "bcax v5.16b, v5.16b, v29.16b, v6.16b",
            "bcax v6.16b, v6.16b, v4.16b, v29.16b",
            "bcax v3.16b, v27.16b, v0.16b, v28.16b",
            "bcax v4.16b, v28.16b, v1.16b, v0.16b",
            "bcax v0.16b, v0.16b, v2.16b, v1.16b",
            "bcax v1.16b, v1.16b, v27.16b, v2.16b",
            "bcax v2.16b, v2.16b, v28.16b, v27.16b",
            "eor v0.16b, v0.16b, v26.16b",
            "cbnz x8, 2b",
            inout("v0") s[0], inout("v1") s[1], inout("v2") s[2], inout("v3") s[3], inout("v4") s[4],
            inout("v5") s[5], inout("v6") s[6], inout("v7") s[7], inout("v8") s[8], inout("v9") s[9],
            inout("v10") s[10], inout("v11") s[11], inout("v12") s[12], inout("v13") s[13], inout("v14") s[14],
            inout("v15") s[15], inout("v16") s[16], inout("v17") s[17], inout("v18") s[18], inout("v19") s[19],
            inout("v20") s[20], inout("v21") s[21], inout("v22") s[22], inout("v23") s[23], inout("v24") s[24],
            out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            inout("x1") rc.as_ptr() => _,
            inout("x8") rc.len() => _,
            options(nostack, readonly),
        );
    }
}

/// Lane `R` (1 or 3) of round 24 applied to `s`: all of θ's parities, the
/// three ρπ lanes χ reads for lane `R`, one `BCAX`; no ι, which touches
/// lane 0 only.
#[inline]
#[target_feature(enable = "sha3")]
fn last<const R: usize>(s: &State) -> uint64x2_t {
    let c: [uint64x2_t; 5] = core::array::from_fn(|x| veor3q_u64(veor3q_u64(s[x], s[x + 5], s[x + 10]), s[x + 15], s[x + 20]));
    let d: [uint64x2_t; 5] = core::array::from_fn(|x| vrax1q_u64(c[(x + 4) % 5], c[(x + 1) % 5]));
    macro_rules! b {
        ($j:literal) => {
            vxarq_u64::<{ xr($j) }>(s[SRC[$j]], d[SRC[$j] % 5])
        };
    }
    match R {
        1 => vbcaxq_u64(b!(1), b!(3), b!(2)),
        3 => vbcaxq_u64(b!(3), b!(0), b!(4)),
        _ => unreachable!("the kernels test lane 1 or 3"),
    }
}

/// The scan of nonce lane `L`, tested lane `R`: round 1 by [`first`],
/// rounds 2–23 by [`rounds`], lane `R` of round 24 by [`last`].
#[target_feature(enable = "sha3")]
fn scan<const L: usize, const R: usize>(p: &Prep, mask: u64, lo: u64, hi: u64) -> Option<u64> {
    debug_assert_eq!((hi - lo) % 2, 0);
    let maskv = vdupq_n_u64(mask);
    let two = vdupq_n_u64(2);
    let mut nv = vcombine_u64(vcreate_u64(lo), vcreate_u64(lo.wrapping_add(1)));
    let mut n = lo;
    while n < hi {
        let mut s = first::<L>(p, nv);
        rounds(&mut s, &RC[1..23]);
        let out = vandq_u64(last::<R>(&s), maskv);
        if vgetq_lane_u64::<0>(out) == 0 {
            return Some(n);
        }
        if vgetq_lane_u64::<1>(out) == 0 {
            return Some(n + 1);
        }
        nv = vaddq_u64(nv, two);
        n += 2;
    }
    None
}

/// The kernel for nonce lane `lane` and tested lane `read`, `None` for a
/// shape it is not monomorphised on.
pub(super) fn kernel(lane: usize, read: usize) -> Option<ScanFn> {
    macro_rules! pick {
        ($($l:literal)*) => {
            match (lane, read) {
                $(
                    ($l, 1) => Some(scan::<$l, 1> as ScanFn),
                    ($l, 3) => Some(scan::<$l, 3> as ScanFn),
                )*
                _ => None,
            }
        };
    }
    pick!(0 2 4 6 8 10 12 14)
}

/// For the tests: the states the kernel's rounds give for nonces `n` and
/// `n + 1` in lane `L` (round 1 by [`first`], rounds 2–24 full), both
/// halves unpacked; and lane `R` from [`last`].
#[cfg(test)]
pub(super) fn states<const L: usize, const R: usize>(t: &[u64; 25], n: u64) -> ([[u64; 25]; 2], [u64; 2]) {
    #[target_feature(enable = "sha3")]
    fn go<const L: usize, const R: usize>(t: &[u64; 25], n: u64) -> ([[u64; 25]; 2], [u64; 2]) {
        let nv = vcombine_u64(vcreate_u64(n), vcreate_u64(n.wrapping_add(1)));
        let mut s = first::<L>(&Prep::new(t), nv);
        rounds(&mut s, &RC[1..23]);
        let lane = last::<R>(&s);
        let partial = [vgetq_lane_u64::<0>(lane), vgetq_lane_u64::<1>(lane)];
        rounds(&mut s, &RC[23..]);
        let full = [core::array::from_fn(|i| vgetq_lane_u64::<0>(s[i])), core::array::from_fn(|i| vgetq_lane_u64::<1>(s[i]))];
        (full, partial)
    }
    assert!(std::arch::is_aarch64_feature_detected!("sha3"));
    // SAFETY: the `sha3` feature was detected just above.
    unsafe { go::<L, R>(t, n) }
}
