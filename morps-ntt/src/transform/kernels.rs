//! Compile-time-selected leaf kernels for the F128 additive NTT.
//!
//! Transform scheduling and cache-blocking policy stay in the parent module;
//! this module owns the architecture-specific operations on blocks of data.

use morps_field::F128;

mod portable;

#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
mod aarch64;

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
mod x86_64;

#[inline]
pub(super) fn butterfly_row_pair(top: &mut [F128], bot: &mut [F128], twiddle: F128) {
    debug_assert_eq!(top.len(), bot.len());

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
    // SAFETY: the cfg gate guarantees the required target features.
    unsafe {
        x86_64::butterfly_row_pair(top, bot, twiddle);
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    aarch64::butterfly_halves(top, bot, twiddle);

    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq"),
        all(target_arch = "aarch64", target_feature = "aes"),
    )))]
    portable::butterfly_row_pair(top, bot, twiddle);
}

#[cfg(any(all(target_arch = "aarch64", target_feature = "aes"), all(target_arch = "x86_64", target_feature = "pclmulqdq"),))]
#[inline]
pub(super) fn butterfly_fused_2layer(a: &mut [F128], b: &mut [F128], c: &mut [F128], d: &mut [F128], t_outer: F128, t_inner_a: F128, t_inner_b: F128) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), c.len());
    debug_assert_eq!(a.len(), d.len());

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
    // SAFETY: the cfg gate guarantees the required target features.
    unsafe {
        x86_64::butterfly_fused_2layer(a, b, c, d, t_outer, t_inner_a, t_inner_b);
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    aarch64::butterfly_fused_2layer(a, b, c, d, t_outer, t_inner_a, t_inner_b);

    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq"),
        all(target_arch = "aarch64", target_feature = "aes"),
    )))]
    portable::butterfly_fused_2layer(a, b, c, d, t_outer, t_inner_a, t_inner_b);
}

/// Process one fused-four-layer row group across every interleaved NTT lane
/// (x86 AVX-512 only: on aarch64 a 16-point kernel is no faster than fused
/// pairs).
///
/// # Safety
/// The caller must ensure the 16 row slices selected by `r` are valid and
/// disjoint from any row group being processed concurrently.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[inline]
pub(super) unsafe fn butterfly_fused_4layer_row(ptr: *mut F128, sixteenth: usize, num_ntts: usize, r: usize, twiddles: &[F128; 15]) {
    // SAFETY: target features are guaranteed by cfg; the caller owns the row
    // geometry and disjointness contract.
    unsafe { x86_64::butterfly_fused_4layer_row(ptr, sixteenth, num_ntts, r, twiddles) }
}
