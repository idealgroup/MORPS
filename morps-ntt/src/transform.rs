// Copyright 2024-2025 Irreducible, Inc.
// Modifications copyright 2026 Succinct Labs, Benedikt Bunz, William Wang
// SPDX-License-Identifier: Apache-2.0 OR MIT
//
// The algorithm skeleton (iterative LCH NTT, neighbors-last ordering) is
// derived from binius64's `NeighborsLastReference`
// (https://github.com/binius-zk/binius64, `crates/math/src/ntt/reference.rs`).
// The interleaved SoA layout, fused 2-layer butterfly, and parallelization
// strategy are original to Flock.

//! Additive NTT over F_{2^128} using the LCH novel polynomial basis.
//!
//! Iterative LCH NTT skeleton derived from binius64's `NeighborsLastReference`,
//! with an interleaved SoA layout, a fused 2-layer butterfly, and rayon-based
//! parallelization added on top. The forward transform maps polynomial
//! coefficients (in the novel polynomial basis) to evaluations over an
//! F_2-affine subspace; the inverse reverses this. Used by the PCS commit
//! (its encoding) and arithmetized by the lookup-encode sumcheck.
//!
//! ## Convention
//!
//! Given a basis `{β_0, …, β_{ℓ-1}}` of an F_2-subspace V ⊂ F_{2^128}, define
//! the subspace polynomials W_i recursively:
//! ```text
//!     W_0(z) = z
//!     W_i(z) = W_{i-1}(z) · (W_{i-1}(z) + W_{i-1}(β_{i-1}))     (for i ≥ 1)
//! ```
//! and the *normalized* forms `Ŵ_i(z) = W_i(z) / W_i(β_i)` so that
//! `Ŵ_i(β_i) = 1`. The "twiddle" at layer `l` and block `b` is then
//! `Ŵ_{ℓ-l-1}(z)` evaluated at the `b`-th element of the F_2-span of
//! `{β_{ℓ-l}, β_{ℓ-l+1}, …, β_{ℓ-1}}`.
//!
//! At forward-transform layer `l` (`l = 0, …, log_d − 1`):
//! - There are `2^l` blocks, each of size `2^(log_d − l)`.
//! - Within each block, pairs `(idx0, idx0 | block_size_half)` are
//!   butterflied with the block's twiddle.
//! - **Pairing at layer `l`**: positions differ by `block_size_half =
//!   2^(log_d − l − 1)`. So at layer 0 pairs are far (N/2 apart), and at the
//!   deepest layer pairs are adjacent (1 apart) — this is "neighbors-last."

use morps_field::{F128, ZipEq};

use crate::Block;
use crate::basis;

mod kernels;

/// Additive NTT over F_{2^128} with the standard polynomial-basis subspace.
///
/// The basis is `{1, x, x², …, x^(ℓ-1)}` in F_{2^128} = F_2\[x\]/(GHASH-poly).
/// This makes the F_2-subspace V = `{0, 1, …, 2^ℓ-1}` (under the natural
/// integer encoding of F_{2^128} elements).
#[derive(Clone, Debug)]
pub struct AdditiveNttF128 {
    /// MORPS: the normalized subspace-polynomial values and the coset
    /// offsets are [`basis::Tables`]'s (`row(i)` of length `ℓ − i`,
    /// `offset(i) = Ŵ_i(u₀)`), the one recurrence the verifier's closed
    /// forms read too. Subspace polynomials are F₂-linearized, so shifting
    /// the domain by `u₀` shifts every layer's twiddles by the constant
    /// `Ŵ_i(u₀)` (see [`Self::twiddle`]); on the principal subspace the
    /// offsets are zero.
    tables: basis::Tables,
    /// `spans[i]`: row `i`'s twiddles by table — for each byte `c` of the
    /// block index, the 256 subset sums of `row(i)[1 + 8c ..][..8]` — so
    /// [`Self::twiddle`] is one lookup a byte of the block index. A span
    /// sum (one conditional XOR a basis element) would dominate the deep
    /// layers of a single transform, which fetch a twiddle a butterfly.
    spans: Vec<Vec<F128>>,
}

impl AdditiveNttF128 {
    /// MORPS: the transform over a domain's [`basis::Tables`]: upstream's
    /// constructor from an explicit basis and offset ran the same
    /// recurrence, which now lives in [`basis::Tables::new`] alone.
    pub fn from_tables(tables: basis::Tables) -> Self {
        let spans = (0..tables.dim())
            .map(|i| {
                let span = &tables.row(i)[1..];
                let mut tab = vec![F128::ZERO; span.len().div_ceil(8) * 256];
                for (c, byte) in span.chunks(8).enumerate() {
                    let t = &mut tab[c * 256..(c + 1) * 256];
                    for (j, &b) in byte.iter().enumerate() {
                        for e in 0..1usize << j {
                            t[(1 << j) + e] = t[e] + b;
                        }
                    }
                }
                tab
            })
            .collect();
        Self { tables, spans }
    }

    /// Standard NTT with basis `{1, x, x², …, x^(dim-1)}`. Requires `dim ≤ 64`
    /// (the low 64 bits of F_{2^128} hold these basis vectors).
    pub fn standard(dim: usize) -> Self {
        Self::from_tables(basis::Tables::new(dim, basis::Domain::Subspace))
    }

    /// Standard basis, evaluated over the proper coset `x^64 + V` (the
    /// offset `x^64` lies outside the ≤64-dim standard span). This is the
    /// zk-mode domain of docs/zk-lincheck.md D2.
    pub fn standard_coset(dim: usize) -> Self {
        Self::from_tables(basis::Tables::new(dim, basis::Domain::StandardCoset))
    }

    /// log₂ of the evaluation domain this instance was built for: the
    /// dimension of the subspace `V`, and the largest `log_d` any transform
    /// on this instance may be given.
    pub fn log_domain_size(&self) -> usize {
        self.tables.dim()
    }

    /// Twiddle at `(layer, block)` for the forward and inverse NTT.
    ///
    /// At layer `l` ∈ `[0, ℓ)`, block index `b` ∈ `[0, 2^l)`:
    /// `twiddle(l, b) = Σ_j bit_j(b) · Ŵ_{ℓ-l-1}(β_{ℓ-l+j})`
    ///
    /// (The 0-th element of the row corresponds to `Ŵ_{ℓ-l-1}(β_{ℓ-l-1}) = 1`,
    /// which is "absorbed" into the butterfly and not in the twiddle.)
    /// On a coset domain the per-layer constant `Ŵ_{ℓ-l-1}(u₀)` is added
    /// (an XOR with zero on the plain domain). It is [`basis::Tables::w_hat`]
    /// at the block's first position, by byte tables. Every transform variant
    /// fetches twiddles through here, so coset support is inherited by all
    /// of them.
    pub fn twiddle(&self, layer: usize, block: usize) -> F128 {
        let row = self.log_domain_size() - layer - 1;
        debug_assert!(block < 1usize << layer, "block index past its layer");
        let tab = &self.spans[row];
        let (mut acc, mut b, mut c) = (self.tables.offset(row), block, 0);
        while b != 0 {
            acc += tab[c + (b & 255)];
            b >>= 8;
            c += 256;
        }
        acc
    }

    /// [`Self::twiddle`] at local layer `layer`, local block `block` of `at`.
    #[inline]
    fn twiddle_in(&self, at: Block, layer: usize, block: usize) -> F128 {
        let (l, b) = at.global(layer, block);
        self.twiddle(l, b)
    }

    /// Forward additive NTT of one row in place:
    /// [`Self::forward_transform_interleaved_block_from_layer`] at one lane,
    /// on the whole transform, from layer 0. `data.len()` must be `2^log_d`
    /// for some `log_d ≤ log_domain_size()`.
    pub fn forward_transform(&self, data: &mut [F128]) {
        self.forward_transform_interleaved_block_from_layer(data, 1, Block::WHOLE, 0)
    }

    /// **The forward transform**, of `num_ntts` rows interleaved, on block
    /// `at` of a larger transform, from layer `start_layer`.
    ///
    /// `data` layout: `data[pos * num_ntts + lane]` for `pos ∈ 0..2^log_d`,
    /// `lane ∈ 0..num_ntts`. Each lane is an independent transform over the
    /// same domain, and every lane of a butterfly takes the same
    /// `self.twiddle(layer, block)`. The SoA layout is what makes each
    /// Merkle leaf one position across all lanes (a contiguous slice of
    /// `num_ntts` elements). `num_ntts` must be a positive power of 2.
    ///
    /// `data` holds block `at` (`num_ntts` lanes) as it stands after
    /// transform layer `start_layer` (`≥ at.layer`), and leaves as that
    /// block's slice of the transform's output; [`Block::WHOLE`] is the
    /// whole transform, of `2^log_d ≤ 2^log_domain_size()` positions. The
    /// kernels are the whole transform's, with the block's twiddles.
    ///
    /// The RS-encoding use case: with `log_inv_rate = r` the upper
    /// `(2^r − 1)/2^r` of the coefficient buffer is zero, so each of the first
    /// `r` layers degenerates to a copy (butterfly with `v = 0` gives
    /// `(u, u)`). The caller replicates the message into all `2^r` sub-blocks
    /// — which IS the exact post-layer-`r` state — and starts here at
    /// layer `r`.
    pub fn forward_transform_interleaved_block_from_layer(&self, data: &mut [F128], num_ntts: usize, at: Block, start_layer: usize) {
        assert!(num_ntts.is_power_of_two() && num_ntts > 0);
        assert_eq!(data.len() % num_ntts, 0);
        let local = at.check(data.len() / num_ntts, self.log_domain_size(), start_layer);
        let start = start_layer - at.layer;

        // The parallel variant on targets with a carry-less multiply, the
        // scalar one elsewhere.
        #[cfg(any(all(target_arch = "aarch64", target_feature = "aes"), all(target_arch = "x86_64", target_feature = "pclmulqdq"),))]
        self.interleaved_parallel_layers(data, num_ntts, at, start, local);
        #[cfg(not(any(all(target_arch = "aarch64", target_feature = "aes"), all(target_arch = "x86_64", target_feature = "pclmulqdq"),)))]
        self.interleaved_table_layers(data, num_ntts, at, start, local);
    }

    /// Layers `start_layer..end_layer` of the interleaved transform off a
    /// carry-less multiply: one twiddle a block, so each block (or each
    /// piece of a large one) multiplies through that twiddle's tables
    /// ([`morps_field::cmul`]); parallel over blocks, and over pieces of a
    /// block when there are few. The butterflies are the scalar
    /// transform's, so the output is bit for bit
    /// [`Self::interleaved_scalar_layers`]'.
    #[cfg(not(any(all(target_arch = "aarch64", target_feature = "aes"), all(target_arch = "x86_64", target_feature = "pclmulqdq"),)))]
    fn interleaved_table_layers(&self, data: &mut [F128], num_ntts: usize, at: Block, start_layer: usize, end_layer: usize) {
        use rayon::prelude::*;
        // Elements a task: enough to amortize a table and a rayon job.
        const PIECE: usize = 1 << 12;
        let log_d = log2_pow2(data.len() / num_ntts);
        for layer in start_layer..end_layer {
            let block_len = num_ntts << (log_d - layer);
            let half = block_len / 2;
            data.par_chunks_mut(block_len).with_min_len((PIECE / block_len).max(1)).enumerate().for_each(|(block, blk)| {
                let tw = self.twiddle_in(at, layer, block);
                let (top, bot) = blk.split_at_mut(half);
                if half <= PIECE {
                    butterfly_halves(top, bot, tw);
                } else {
                    top.par_chunks_mut(PIECE).zip_eq(bot.par_chunks_mut(PIECE)).for_each(|(t, b)| butterfly_halves(t, b, tw));
                }
            });
        }
    }

    /// **The transform at `positions` only**: as
    /// [`Self::forward_transform_interleaved_block_from_layer`], but only the
    /// symbols at `positions` (the block's own, ascending, below its
    /// length) are the transform's on return —
    /// the rest of `data` is left part-way. A layer-`l` block's outputs
    /// depend on that block alone, so each layer runs only the blocks
    /// holding a wanted position: every block of the top layers, which the
    /// positions cover, and at most one a position below them, so a
    /// transform for `q` positions saves roughly the layers below `log₂ q`.
    /// What a query opening needs: a few columns of a codeword it does not
    /// keep. The wanted symbols are bit for bit the full transform's — a
    /// block's butterflies are the same whichever other blocks run.
    pub fn forward_transform_interleaved_block_at_from_layer(&self, data: &mut [F128], num_ntts: usize, at: Block, start_layer: usize, positions: &[usize]) {
        use rayon::prelude::*;
        assert!(num_ntts.is_power_of_two() && num_ntts > 0);
        assert_eq!(data.len() % num_ntts, 0);
        // In the block's own layers from here on.
        let log_d = at.check(data.len() / num_ntts, self.log_domain_size(), start_layer);
        let start_layer = start_layer - at.layer;
        assert!(positions.windows(2).all(|w| w[0] < w[1]), "positions ascending");
        assert!(positions.last().is_none_or(|&p| p < 1usize << log_d));
        // The layers whose every block holds a wanted position are the
        // full transform's own, and run as it runs them (fused,
        // cache-blocked); the pruning starts at the first layer that
        // skips a block.
        let mut full = start_layer;
        while full < log_d {
            let shift = log_d - full;
            let mut seen = positions.iter().map(|&p| p >> shift).collect::<Vec<_>>();
            seen.dedup();
            if seen.len() < 1usize << full {
                break;
            }
            full += 1;
        }
        #[cfg(any(all(target_arch = "aarch64", target_feature = "aes"), all(target_arch = "x86_64", target_feature = "pclmulqdq"),))]
        self.interleaved_parallel_layers(data, num_ntts, at, start_layer, full);
        #[cfg(not(any(all(target_arch = "aarch64", target_feature = "aes"), all(target_arch = "x86_64", target_feature = "pclmulqdq"),)))]
        self.interleaved_table_layers(data, num_ntts, at, start_layer, full);
        if full == log_d {
            return;
        }
        // Below the full layers, each block of layer `full` holding a
        // wanted position is its own subtree: one task runs its remaining
        // layers, each on the sub-blocks holding a position.
        let top_len = num_ntts << (log_d - full);
        let mut rest = positions;
        let picked: Vec<(usize, &mut [F128], &[usize])> = data
            .chunks_exact_mut(top_len)
            .enumerate()
            .filter_map(|(b, blk)| {
                let n = rest.partition_point(|&p| p >> (log_d - full) == b);
                let (mine, later) = rest.split_at(n);
                rest = later;
                (n > 0).then_some((b, blk, mine))
            })
            .collect();
        picked.into_par_iter().for_each(|(b, blk, mine)| {
            let mut subs: Vec<usize> = Vec::with_capacity(mine.len());
            for layer in full..log_d {
                let shift = log_d - layer;
                let half = 1usize << (shift - 1);
                let sub_len = 2 * half * num_ntts;
                let base = b << (layer - full);
                subs.clear();
                subs.extend(mine.iter().map(|&p| (p >> shift) - base));
                subs.dedup();
                for &k in &subs {
                    let sub = &mut blk[k * sub_len..(k + 1) * sub_len];
                    butterfly_interleaved_block(sub, self.twiddle_in(at, layer, base | k), half, num_ntts);
                }
            }
        });
    }

    /// Layers `start_layer..end_layer` of the parallel interleaved
    /// transform, counted from the top of block `at`, which `data` holds:
    /// the whole of it at `end_layer = log_d`, and the top layers a
    /// transform at positions shares with it
    /// ([`Self::forward_transform_interleaved_block_at_from_layer`]). Every
    /// size heuristic below reads the block's own length.
    #[cfg(any(all(target_arch = "aarch64", target_feature = "aes"), all(target_arch = "x86_64", target_feature = "pclmulqdq"),))]
    fn interleaved_parallel_layers(&self, data: &mut [F128], num_ntts: usize, at: Block, start_layer: usize, end_layer: usize) {
        use rayon::prelude::*;
        let n_total = data.len();
        let log_d = log2_pow2(n_total / num_ntts);

        // Target sub-group size = 2 MB total bytes. Each position is
        // `num_ntts × 16` bytes, so positions per sub-group =
        // 2^21 / (num_ntts · 16). With num_ntts=1: 2^17 positions. With
        // num_ntts=32: 2^12 positions. (Without this scaling, sub-groups at
        // num_ntts=32 would be 64 MB and overflow L2 cache.)
        const TARGET_SUBGROUP_LOG_BYTES: usize = 21;
        let log_bytes_per_position = 4 + log2_pow2(num_ntts);
        let target_log_positions = TARGET_SUBGROUP_LOG_BYTES.saturating_sub(log_bytes_per_position);
        let cache_n_top = log_d.saturating_sub(target_log_positions);

        // Parallelism floor. The cache heuristic keeps each sub-NTT ~2 MB, but
        // for a mid-size transform whose whole codeword already fits that
        // budget it yields `cache_n_top == 0` and the transform runs fully
        // serial. When the transform is big enough to
        // amortize rayon overhead, raise `n_top` so the deep-layer split
        // produces ~one sub-NTT per worker thread (capped to keep each sub-NTT
        // ≥ 2^MIN_SUB_LOG positions). The large initial PCS commit is unaffected:
        // its `cache_n_top` already exceeds this floor.
        //
        // The floor (log_d ≥ 12) is the dispatch-vs-compute crossover at
        // num_ntts ≈ 8: below it the rayon dispatch costs more than the work,
        // so those transforms stay scalar.
        const PARALLEL_FLOOR_LOG_D: usize = 12;
        const MIN_SUB_LOG: usize = 8;
        let n_top = if log_d >= PARALLEL_FLOOR_LOG_D {
            let want_subs_log = log2_pow2(rayon::current_num_threads().next_power_of_two());
            let max_n_top = log_d.saturating_sub(MIN_SUB_LOG);
            cache_n_top.max(want_subs_log.min(max_n_top))
        } else {
            cache_n_top
        };
        // Top layers: full-buffer sweep. Parallelize **rows within each
        // block** so even layer 0 (1 huge block) gets rayon parallelism.
        //
        // Layer fusion: at top layers each layer is a separate full-buffer
        // sweep (read 512 MB + write 512 MB at m=31). Fusing two consecutive
        // layers in one pass loads each row once, applies both butterflies
        // in registers, stores once — halving memory traffic on the fused
        // layers. Each "outer block" at layer L has 4 contributing rows per
        // quarter-row; layer L butterflies (a,c) and (b,d) (distance =
        // block_size/2), layer L+1 butterflies (a,b) and (c,d) (distance =
        // block_size/4).
        // Fuse FOUR layers per pass only on x86 AVX-512. On aarch64 a NEON
        // 16-point kernel (products by fixed twiddles, registers end to end)
        // measured no faster than fused pairs (M1 Max, 2^14 at 256 lanes:
        // 102.3 vs 102.5 µs a row), so fused-2 is kept.
        let top_end = n_top.min(end_layer);
        let mut layer = start_layer.min(top_end);
        while layer < top_end {
            let block_size = 1usize << (log_d - layer);
            let block_bytes = block_size * num_ntts;
            // Blocks a task when blocks run in parallel.
            let min_blocks = (PAR_BLOCKS / block_bytes).max(1);

            #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
            if layer + 3 < top_end && block_size >= 16 {
                // Fuse four layers (layer..layer+4): one read+write per block
                // instead of four. Each block contributes a 16-point butterfly.
                let sixteenth = block_size >> 4;
                for block in 0..1usize << layer {
                    let mut tw = [F128 { lo: 0, hi: 0 }; 15];
                    let (gl, gb) = at.global(layer, block);
                    tw[0] = self.twiddle(gl, gb);
                    for s in 0..2 {
                        tw[1 + s] = self.twiddle(gl + 1, 2 * gb + s);
                    }
                    for s in 0..4 {
                        tw[3 + s] = self.twiddle(gl + 2, 4 * gb + s);
                    }
                    for s in 0..8 {
                        tw[7 + s] = self.twiddle(gl + 3, 8 * gb + s);
                    }
                    let start = block * block_bytes;
                    butterfly_interleaved_fused_4layer_par_rows(&mut data[start..start + block_bytes], &tw, sixteenth, num_ntts);
                }
                layer += 4;
                continue;
            }
            if layer + 1 < top_end && block_size >= 4 {
                // Fuse layers (layer, layer+1).
                // Parallel over blocks, and over rows within a large one.
                let quarter = block_size >> 2;
                data.par_chunks_mut(block_bytes).with_min_len(min_blocks).enumerate().for_each(|(block, blk)| {
                    let (gl, gb) = at.global(layer, block);
                    butterfly_interleaved_fused_2layer_par_rows(blk, FusedTwiddles::fetch(self, gl, gb), quarter, num_ntts);
                });
                layer += 2;
            } else {
                let block_size_half = block_size >> 1;
                data.par_chunks_mut(block_bytes).with_min_len(min_blocks).enumerate().for_each(|(block, blk)| {
                    butterfly_interleaved_block_par_rows(blk, self.twiddle_in(at, layer, block), block_size_half, num_ntts);
                });
                layer += 1;
            }
        }

        // Deep layers: each sub-group of `2^n_top` is a block of its own
        // ([`Block`]), run cache-resident on one thread; one sub-group (the
        // serial sizes) runs on the caller's.
        let deep = |(index, sub): (usize, &mut [F128])| {
            let sub_at = Block { layer: at.layer + n_top, index: (at.index << n_top) | index };
            self.serial_layers(sub, num_ntts, sub_at, start_layer.max(n_top) - n_top, end_layer.max(n_top) - n_top);
        };
        if n_top == 0 {
            deep((0, data));
        } else {
            data.par_chunks_mut(num_ntts << (log_d - n_top)).enumerate().for_each(deep);
        }
    }

    /// Layers `start_layer..end_layer` of block `at`, which `data` holds,
    /// on the caller's thread. Consecutive general-width layer pairs fuse
    /// into one sweep (halving the block's in-cache traffic and its
    /// butterfly loads and stores for those layers: this pass is
    /// compute-bound, not DRAM-bound) once the pair's four runs are
    /// `FUSE_MIN_RUN` elements long: below that a block's setup outweighs
    /// the traffic saved. The three deepest layers stay single-layer: their
    /// twiddles are all half-width on the subspace (`MulByHalf` in the
    /// kernels) and the fast path in `butterfly_interleaved_block` beats
    /// fusion's general products.
    #[cfg(any(all(target_arch = "aarch64", target_feature = "aes"), all(target_arch = "x86_64", target_feature = "pclmulqdq"),))]
    fn serial_layers(&self, data: &mut [F128], num_ntts: usize, at: Block, start_layer: usize, end_layer: usize) {
        const FUSE_MIN_RUN: usize = 16;
        let log_d = log2_pow2(data.len() / num_ntts);
        let fused_end = log_d.saturating_sub(3).min(end_layer);
        let mut layer = start_layer;
        while layer < end_layer {
            let positions = 1usize << (log_d - layer);
            let blocks = data.chunks_exact_mut(positions * num_ntts).enumerate();
            if layer + 2 <= fused_end && (positions / 4) * num_ntts >= FUSE_MIN_RUN {
                for (b, block) in blocks {
                    let (gl, gb) = at.global(layer, b);
                    butterfly_interleaved_fused_2layer_serial(block, FusedTwiddles::fetch(self, gl, gb), positions / 4, num_ntts);
                }
                layer += 2;
            } else {
                for (b, block) in blocks {
                    butterfly_interleaved_block(block, self.twiddle_in(at, layer, b), positions / 2, num_ntts);
                }
                layer += 1;
            }
        }
    }

    /// The scalar forward transform from layer `start` on: the tests'
    /// per-element oracle, whose products are the general `F128` multiply.
    #[cfg(test)]
    fn forward_transform_scalar(&self, data: &mut [F128], start: usize) {
        let log_d = log2_pow2(data.len());
        assert!(log_d <= self.log_domain_size());

        for layer in start..log_d {
            let num_blocks = 1usize << layer;
            let block_size_half = 1usize << (log_d - layer - 1);
            for block in 0..num_blocks {
                let twiddle = self.twiddle(layer, block);
                let block_start = block << (log_d - layer);
                for idx0 in block_start..(block_start + block_size_half) {
                    let idx1 = idx0 | block_size_half;
                    // Forward butterfly: u += v·twiddle; v += u.
                    let v = data[idx1];
                    let new_u = data[idx0] + v * twiddle;
                    data[idx0] = new_u;
                    data[idx1] = v + new_u;
                }
            }
        }
    }

    /// Inverse additive NTT in place. Exact inverse of `forward_transform`.
    #[cfg(any(test, feature = "testing"))]
    pub fn inverse_transform(&self, data: &mut [F128]) {
        let log_d = log2_pow2(data.len());
        assert!(log_d <= self.log_domain_size());

        for layer in (0..log_d).rev() {
            let num_blocks = 1usize << layer;
            let block_size_half = 1usize << (log_d - layer - 1);
            for block in 0..num_blocks {
                let twiddle = self.twiddle(layer, block);
                let block_start = block << (log_d - layer);
                for idx0 in block_start..(block_start + block_size_half) {
                    let idx1 = idx0 | block_size_half;
                    // Inverse butterfly: v += u; u += v·twiddle.
                    let u = data[idx0];
                    let new_v = data[idx1] + u;
                    data[idx1] = new_v;
                    data[idx0] = u + new_v * twiddle;
                }
            }
        }
    }
}

/// Like [`butterfly_interleaved_block`] but parallelizes across rows via
/// rayon. Used at top layers where the block is large (≥ 1024 rows) and only
/// 1-2 blocks exist (so block-level parallelism would be too coarse).
///
/// Falls back to sequential when the row count is small.
#[cfg(any(all(target_arch = "aarch64", target_feature = "aes"), all(target_arch = "x86_64", target_feature = "pclmulqdq"),))]
#[inline]
fn butterfly_interleaved_block_par_rows(block: &mut [F128], twiddle: F128, block_size_half: usize, num_ntts: usize) {
    use rayon::prelude::*;
    const PARALLEL_ROW_THRESHOLD: usize = 512;
    if block_size_half < PARALLEL_ROW_THRESHOLD {
        butterfly_interleaved_block(block, twiddle, block_size_half, num_ntts);
        return;
    }
    let half_offset = block_size_half * num_ntts;
    let (top, bot) = block.split_at_mut(half_offset);
    // Zero-twiddle fast path (see `butterfly_interleaved_block`).
    if twiddle == F128::ZERO {
        top.par_chunks_mut(num_ntts).zip_eq(bot.par_chunks_mut(num_ntts)).for_each(|(top_row, bot_row)| {
            for lane in 0..num_ntts {
                bot_row[lane] += top_row[lane];
            }
        });
        return;
    }
    top.par_chunks_mut(PAR_PIECE).zip_eq(bot.par_chunks_mut(PAR_PIECE)).for_each(|(top_piece, bot_piece)| {
        kernels::butterfly_row_pair(top_piece, bot_piece, twiddle);
    });
}

/// The three twiddles one fused 2-layer butterfly consumes, bundled because
/// they are always fetched, passed and tested together: layer L's `outer`
/// (shared by the whole outer block) and layer L+1's `inner_a` / `inner_b`
/// (its top and bottom sub-blocks).
#[cfg(any(all(target_arch = "aarch64", target_feature = "aes"), all(target_arch = "x86_64", target_feature = "pclmulqdq"),))]
#[derive(Clone, Copy)]
struct FusedTwiddles {
    outer: F128,
    inner_a: F128,
    inner_b: F128,
}

#[cfg(any(all(target_arch = "aarch64", target_feature = "aes"), all(target_arch = "x86_64", target_feature = "pclmulqdq"),))]
impl FusedTwiddles {
    /// The pair of layers `(layer, layer + 1)` at outer block `block`.
    #[inline]
    fn fetch(ntt: &AdditiveNttF128, layer: usize, block: usize) -> Self {
        Self { outer: ntt.twiddle(layer, block), inner_a: ntt.twiddle(layer + 1, 2 * block), inner_b: ntt.twiddle(layer + 1, 2 * block + 1) }
    }

    /// Outer block 0: `outer = inner_a = 0`, so only the `(c,d)` inner
    /// butterfly multiplies.
    #[inline]
    fn is_zero_block(&self) -> bool {
        self.outer == F128::ZERO && self.inner_a == F128::ZERO
    }
}

/// One quarter-row of the fused 2-layer butterfly, with the zero-twiddle
/// short-circuit for outer block 0 (`outer = inner_a = 0` — only the
/// (c,d) inner butterfly multiplies; the branch is per-row, not per-lane).
/// The general case delegates to the arch-dispatched
/// [`kernels::butterfly_fused_2layer`].
#[cfg(any(all(target_arch = "aarch64", target_feature = "aes"), all(target_arch = "x86_64", target_feature = "pclmulqdq"),))]
#[inline(always)]
fn fused_2layer_row_op(a: &mut [F128], b: &mut [F128], c: &mut [F128], d: &mut [F128], tw: FusedTwiddles, zero_block: bool) {
    if zero_block {
        // Layer L with outer = 0: c += a, d += b; layer L+1's (a, b) with
        // inner_a = 0: b += a; then (c, d) by the real inner_b.
        for (((a, b), c), d) in a.iter().zip_eq(b.iter_mut()).zip_eq(c.iter_mut()).zip_eq(d.iter_mut()) {
            *c += *a;
            *d += *b;
            *b += *a;
        }
        kernels::butterfly_row_pair(c, d, tw.inner_b);
        return;
    }
    kernels::butterfly_fused_2layer(a, b, c, d, tw.outer, tw.inner_a, tw.inner_b);
}

/// Forced-serial fused 2-layer butterfly for use INSIDE the deep pass's
/// per-sub-group workers (already running one task per pool worker — nested
/// row-parallelism would only add dispatch overhead). Same math as
/// [`butterfly_interleaved_fused_2layer_par_rows`].
#[cfg(any(all(target_arch = "aarch64", target_feature = "aes"), all(target_arch = "x86_64", target_feature = "pclmulqdq"),))]
fn butterfly_interleaved_fused_2layer_serial(block: &mut [F128], tw: FusedTwiddles, quarter: usize, num_ntts: usize) {
    let stride = quarter * num_ntts;
    debug_assert_eq!(block.len(), 4 * stride);
    let zero_block = tw.is_zero_block();
    let (top_half, bot_half) = block.split_at_mut(2 * stride);
    let (q1, q2) = top_half.split_at_mut(stride);
    let (q3, q4) = bot_half.split_at_mut(stride);
    fused_2layer_row_op(q1, q2, q3, q4, tw, zero_block);
}

/// Fused 2-layer butterfly: combines layer L (twiddle `tw.outer`, shared by
/// the whole outer block) with layer L+1 (twiddles `tw.inner_a` for the top
/// half, `tw.inner_b` for the bottom half). Reads each row of the outer
/// block once and writes once — halving memory traffic vs running the two
/// layers as separate sweeps.
///
/// `block` has length `4 * quarter * num_ntts` (= one layer-L block of
/// `4*quarter` rows). For each `r ∈ 0..quarter`, four rows participate:
/// `a=r`, `b=r+quarter`, `c=r+2*quarter`, `d=r+3*quarter`. Layer L
/// butterflies `(a,c)` and `(b,d)`; layer L+1 then butterflies `(a,b)` (in
/// the new top sub-block) and `(c,d)` (in the new bottom sub-block).
#[cfg(any(all(target_arch = "aarch64", target_feature = "aes"), all(target_arch = "x86_64", target_feature = "pclmulqdq"),))]
#[inline]
fn butterfly_interleaved_fused_2layer_par_rows(block: &mut [F128], tw: FusedTwiddles, quarter: usize, num_ntts: usize) {
    use rayon::prelude::*;
    const PARALLEL_ROW_THRESHOLD: usize = 256;
    let stride = quarter * num_ntts;
    debug_assert_eq!(block.len(), 4 * stride);

    // Block 0 of the outer layer has outer = 0 AND inner_a =
    // twiddle(L+1, 0) = 0 — only the (c,d) inner butterfly multiplies. The
    // branch is per-row, not per-lane.
    let zero_block = tw.is_zero_block();
    let do_one = |a: &mut [F128], b: &mut [F128], c: &mut [F128], d: &mut [F128]| {
        fused_2layer_row_op(a, b, c, d, tw, zero_block);
    };

    // The four quarters pair position for position (row `r` of each, lane
    // for lane), so they go to the kernel whole, or in pieces in parallel.
    let (top_half, bot_half) = block.split_at_mut(2 * stride);
    let (q1, q2) = top_half.split_at_mut(stride);
    let (q3, q4) = bot_half.split_at_mut(stride);

    if quarter < PARALLEL_ROW_THRESHOLD {
        do_one(q1, q2, q3, q4);
    } else {
        q1.par_chunks_mut(PAR_PIECE)
            .zip_eq(q2.par_chunks_mut(PAR_PIECE))
            .zip_eq(q3.par_chunks_mut(PAR_PIECE))
            .zip_eq(q4.par_chunks_mut(PAR_PIECE))
            .for_each(|(((a, b), c), d)| do_one(a, b, c, d));
    }
}

/// The forward butterfly `u += v·tw; v += u` over two equal halves sharing
/// one twiddle; off a carry-less multiply, through the twiddle's tables
/// when the run is long enough ([`morps_field::by_constant`]).
#[cfg_attr(
    any(all(target_arch = "aarch64", target_feature = "aes"), all(target_arch = "x86_64", target_feature = "pclmulqdq")),
    allow(dead_code, reason = "the carry-less-multiply butterflies replace it on this target")
)]
#[inline]
fn butterfly_halves(top: &mut [F128], bot: &mut [F128], tw: F128) {
    if tw == F128::ZERO {
        for (u, v) in top.iter_mut().zip_eq(bot.iter_mut()) {
            *v += *u;
        }
    } else {
        morps_field::by_constant!(tw, top.len(), |mul| for (u, v) in top.iter_mut().zip_eq(bot.iter_mut()) {
            *u += mul(*v);
            *v += *u;
        });
    }
}

/// Butterfly one block of an interleaved (SoA) buffer with shared twiddle.
///
/// `block` has length `(2 * block_size_half) * num_ntts` and is laid out as
/// `num_ntts` lanes interleaved per row, `2 * block_size_half` rows total.
/// Row `r` pairs with row `r + block_size_half`, lane for lane, so the two
/// halves of `block` pair position for position: one run for the kernel.
fn butterfly_interleaved_block(block: &mut [F128], twiddle: F128, block_size_half: usize, num_ntts: usize) {
    let (top, bot) = block.split_at_mut(block_size_half * num_ntts);
    if morps_field::cmul::SOFTWARE {
        butterfly_halves(top, bot, twiddle);
        return;
    }
    // Zero-twiddle fast path: block 0 of EVERY layer has twiddle 0
    // (`twiddle(l, 0)` is the empty span sum), so its butterfly degenerates to
    // (u, v + u) — no multiply. Σ_l 2^-l ≈ 1 layer-equivalent ≈ 6% of all NTT
    // mults, and the NTT is mult-throughput-bound.
    if twiddle == F128::ZERO {
        for (u, v) in top.iter().zip_eq(bot.iter_mut()) {
            *v += *u;
        }
        return;
    }
    kernels::butterfly_row_pair(top, bot, twiddle);
}

/// Butterfly one top-layer block, fusing four layers `(L..L+4)`. `block` holds
/// `16 * sixteenth` rows of `num_ntts` lanes; `t` carries the 15 twiddles for
/// the sub-butterflies ([`kernels::butterfly_fused_4layer_row`]). Parallel
/// over row groups.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[inline]
fn butterfly_interleaved_fused_4layer_par_rows(block: &mut [F128], t: &[F128; 15], sixteenth: usize, num_ntts: usize) {
    use rayon::prelude::*;
    const PARALLEL_ROW_THRESHOLD: usize = 256;
    debug_assert_eq!(block.len(), 16 * sixteenth * num_ntts);
    // Carry the base as `usize` (Send+Sync) so rayon's per-`r` closure can hold
    // it without a raw-pointer `Sync` shim. Each `r` writes the disjoint rows
    // `{i*sixteenth + r : i ∈ 0..16}`, so concurrent writes never alias.
    let base = block.as_mut_ptr() as usize;
    if sixteenth < PARALLEL_ROW_THRESHOLD {
        for r in 0..sixteenth {
            // SAFETY: row group r writes disjoint rows of this block.
            unsafe { kernels::butterfly_fused_4layer_row(base as *mut F128, sixteenth, num_ntts, r, t) };
        }
    } else {
        (0..sixteenth).into_par_iter().for_each(|r| {
            // SAFETY: distinct r → disjoint row groups → no aliasing.
            unsafe { kernels::butterfly_fused_4layer_row(base as *mut F128, sixteenth, num_ntts, r, t) };
        });
    }
}

/// The piece of a run one rayon task takes in the row-parallel butterflies
/// (positions, 16 KiB): the runs pair position for position, so any split
/// works, and a piece amortises the twiddle's product setup.
#[cfg(any(all(target_arch = "aarch64", target_feature = "aes"), all(target_arch = "x86_64", target_feature = "pclmulqdq"),))]
const PAR_PIECE: usize = 1024;

/// The fewest elements a rayon task takes when the top layers run blocks
/// in parallel (128 KiB): smaller blocks go several to a task.
#[cfg(any(all(target_arch = "aarch64", target_feature = "aes"), all(target_arch = "x86_64", target_feature = "pclmulqdq"),))]
const PAR_BLOCKS: usize = 1 << 13;

/// MORPS: **`E·m`, the codeword of `m`** under [`basis::Matrix`] `e`: `m`
/// (at most `2^log_msg`) zero-extended to the codeword and run through the
/// forward transform over `e`'s tables. What a matrix format's `apply` and
/// the fold prover's `E·w` call; a verifier asks for rows instead
/// ([`basis::Matrix::code_at`]).
pub fn encode(e: &basis::Matrix, m: &[F128]) -> Vec<F128> {
    assert!(m.len() <= e.num_cols(), "a message longer than the code's columns");
    let mut buf = vec![F128::ZERO; e.num_rows()];
    buf[..m.len()].copy_from_slice(m);
    AdditiveNttF128::from_tables(e.tables().clone()).forward_transform(&mut buf);
    buf
}

#[inline]
fn log2_pow2(n: usize) -> usize {
    assert!(n.is_power_of_two() && n > 0, "length must be a positive power of 2");
    n.trailing_zeros() as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use morps_field::testing::SplitMix;

    #[test]
    fn forward_inverse_roundtrip() {
        let mut rng = SplitMix(0xAB1);
        for log_d in [1usize, 2, 3, 4, 6, 8] {
            let ntt = AdditiveNttF128::standard(log_d);
            let original = rng.point(1 << log_d);
            let mut v = original.clone();
            ntt.forward_transform(&mut v);
            ntt.inverse_transform(&mut v);
            assert_eq!(v, original, "roundtrip failed at log_d={log_d}");
        }
    }

    #[test]
    fn inverse_forward_roundtrip() {
        let mut rng = SplitMix(0xAB2);
        for log_d in [1usize, 2, 3, 4, 6, 8] {
            let ntt = AdditiveNttF128::standard(log_d);
            let original = rng.point(1 << log_d);
            let mut v = original.clone();
            ntt.inverse_transform(&mut v);
            ntt.forward_transform(&mut v);
            assert_eq!(v, original, "inverse∘forward roundtrip failed at log_d={log_d}");
        }
    }

    #[test]
    fn forward_is_linear() {
        let mut rng = SplitMix(0xAB3);
        for log_d in [1usize, 2, 3, 5] {
            let ntt = AdditiveNttF128::standard(log_d);
            let n = 1 << log_d;
            let a = rng.point(n);
            let b = rng.point(n);
            let ab: Vec<F128> = a.iter().zip(&b).map(|(x, y)| *x + *y).collect();

            let mut fa = a.clone();
            ntt.forward_transform(&mut fa);
            let mut fb = b.clone();
            ntt.forward_transform(&mut fb);
            let mut fab = ab.clone();
            ntt.forward_transform(&mut fab);

            for i in 0..n {
                assert_eq!(fa[i] + fb[i], fab[i], "linearity fails at i={i}, log_d={log_d}");
            }
        }
    }

    #[test]
    fn ntt_of_zero_is_zero() {
        for log_d in [1usize, 2, 3, 6] {
            let ntt = AdditiveNttF128::standard(log_d);
            let mut v = vec![F128::ZERO; 1 << log_d];
            ntt.forward_transform(&mut v);
            assert!(v.iter().all(|&x| x == F128::ZERO));
        }
    }

    #[test]
    fn twiddle_at_layer_0_uses_full_basis_minus_one() {
        // At layer 0 (topmost forward butterfly), there's 1 block.
        // twiddle(0, 0) = 0 (no bits set in block index 0).
        let ntt = AdditiveNttF128::standard(4);
        assert_eq!(ntt.twiddle(0, 0), F128::ZERO);
    }

    /// The twiddle tables give [`basis::Tables::w_hat`] at each block's first
    /// position, every row and block, on the subspace and a coset, at a
    /// dimension whose rows span several bytes.
    #[test]
    fn twiddles_are_span_sums() {
        for ntt in [AdditiveNttF128::standard(20), AdditiveNttF128::standard_coset(20)] {
            let l = ntt.log_domain_size();
            for layer in 0..l {
                let row = l - layer - 1;
                let blocks = (1usize << layer).min(1 << 12);
                for b in (0..blocks).chain([(1usize << layer) - 1]) {
                    let want = ntt.tables.w_hat(row, (b as u64) << (row + 1));
                    assert_eq!(ntt.twiddle(layer, b), want, "layer {layer}, block {b}");
                }
            }
        }
    }

    /// The oracle from layer `start`, lane by lane: the layers before it
    /// run on the input as well, so the oracle applies them too.
    fn oracle(ntt: &AdditiveNttF128, data: &[F128], num_ntts: usize, start: usize) -> Vec<F128> {
        let mut want = data.to_vec();
        for lane in 0..num_ntts {
            let mut sub: Vec<F128> = want.iter().skip(lane).step_by(num_ntts).copied().collect();
            ntt.forward_transform_scalar(&mut sub, start);
            for (p, &v) in sub.iter().enumerate() {
                want[p * num_ntts + lane] = v;
            }
        }
        want
    }

    /// **The transform against the per-element oracle**: each lane against
    /// [`AdditiveNttF128::forward_transform_scalar`], whose products are the
    /// general `F128` multiply, not the kernels' products by a fixed
    /// element. Every size `2^1 … 2^16` at one lane and several, and sizes
    /// whose cache-blocked split is past the thread count's, so every path
    /// runs: the serial layers below the parallel floor, the row-parallel
    /// top layers, fused pairs and single layers, the cache-blocked deep
    /// pass (and on AVX-512 the fused four layers). On the subspace and the coset
    /// (whose twiddles are full width on every layer), from layer 0 and
    /// past it, and the one-row entry point beside the general one.
    #[test]
    fn the_transform_matches_the_per_element_oracle() {
        let mut rng = SplitMix(0xCC9);
        let small = (1..=16usize).flat_map(|l| [1usize, 2, 4, 16, 32].map(move |n| (l, n))).filter(|&(l, n)| n << l <= 1 << 18);
        for (log_d, num_ntts) in small.chain([(17, 2), (17, 32), (18, 1), (20, 1)]) {
            for coset in [false, true] {
                let ntt = if coset { AdditiveNttF128::standard_coset(log_d) } else { AdditiveNttF128::standard(log_d) };
                let starts: &[usize] = if log_d <= 16 { &[0, 3, 5] } else { &[0] };
                for &start in starts.iter().filter(|&&s| s <= log_d) {
                    let original = rng.point(num_ntts << log_d);
                    let want = oracle(&ntt, &original, num_ntts, start);
                    let mut got = original.clone();
                    ntt.forward_transform_interleaved_block_from_layer(&mut got, num_ntts, Block::WHOLE, start);
                    assert!(got == want, "log_d={log_d}, num_ntts={num_ntts}, coset={coset}, start={start}");
                    if num_ntts == 1 && start == 0 {
                        let mut got = original.clone();
                        ntt.forward_transform(&mut got);
                        assert!(got == want, "one row: log_d={log_d}, coset={coset}");
                    }
                }
            }
        }
    }

    /// **The commit's blocks against the oracle**: a `2^16` coset codeword
    /// from layer 5, by blocks of layers 3 and 4, at the lane counts the
    /// commit's row tiles take (`morps_pcs::ligero::commit`), in full and at
    /// positions.
    #[test]
    fn the_commits_blocks_match_the_per_element_oracle() {
        let mut rng = SplitMix(0xCCD);
        let (log_d, start) = (16usize, 5usize);
        let ntt = AdditiveNttF128::standard_coset(log_d);
        for num_ntts in [1usize, 2, 4, 16] {
            let original = rng.point(num_ntts << log_d);
            let want = oracle(&ntt, &original, num_ntts, start);
            for layer in [3usize, 4] {
                let len = num_ntts << (log_d - layer);
                for index in [0, 1, (1usize << layer) - 1] {
                    let at = Block { layer, index };
                    let range = index * len..(index + 1) * len;
                    let mut blk = original[range.clone()].to_vec();
                    ntt.forward_transform_interleaved_block_from_layer(&mut blk, num_ntts, at, start);
                    assert!(blk == want[range.clone()], "num_ntts={num_ntts}, {at:?}");
                    let ps = [0usize, 5, 1000, (len / num_ntts) - 1];
                    let mut part = original[range.clone()].to_vec();
                    ntt.forward_transform_interleaved_block_at_from_layer(&mut part, num_ntts, at, start, &ps);
                    for &p in &ps {
                        assert_eq!(part[p * num_ntts..(p + 1) * num_ntts], blk[p * num_ntts..(p + 1) * num_ntts]);
                    }
                }
            }
        }
    }

    /// **The transform at positions only** against the full one: at every
    /// wanted position the symbols are the full transform's, for position
    /// sets from none to all, starting layers past zero, blocks split by
    /// rows and blocks run whole.
    #[test]
    fn transform_at_positions_matches_the_full_one() {
        let mut rng = SplitMix(0xCC7);
        for (log_d, num_ntts) in [(3usize, 1usize), (8, 4), (11, 2), (12, 8), (15, 4)] {
            let ntt = AdditiveNttF128::standard_coset(log_d);
            let n = 1usize << log_d;
            for start in [0usize, 2] {
                let original = rng.point(n * num_ntts);
                let mut full = original.clone();
                ntt.forward_transform_interleaved_block_from_layer(&mut full, num_ntts, Block::WHOLE, start);
                let sets: Vec<Vec<usize>> =
                    vec![vec![], vec![n - 1], (0..n).step_by(7).collect(), (0..40).map(|_| (rng.word() as usize) % n).collect(), (0..n).collect()];
                for mut ps in sets {
                    ps.sort_unstable();
                    ps.dedup();
                    let mut at = original.clone();
                    ntt.forward_transform_interleaved_block_at_from_layer(&mut at, num_ntts, Block::WHOLE, start, &ps);
                    for &p in &ps {
                        assert_eq!(
                            at[p * num_ntts..(p + 1) * num_ntts],
                            full[p * num_ntts..(p + 1) * num_ntts],
                            "log_d={log_d}, num_ntts={num_ntts}, start={start}, position {p}"
                        );
                    }
                }
            }
        }
    }

    /// **A block is its slice of the whole transform**: every block of
    /// every layer up to the starting one, transformed on its own
    /// ([`AdditiveNttF128::forward_transform_interleaved_block_from_layer`]),
    /// equals the whole transform's symbols there — at sizes that run
    /// scalar, through the row-parallel top layers and the fused deep
    /// pass — and the block transform at positions matches at its
    /// positions.
    #[test]
    fn a_block_is_its_slice_of_the_whole_transform() {
        let mut rng = SplitMix(0xCCB);
        for (log_d, num_ntts) in [(4usize, 1usize), (9, 2), (12, 8), (14, 16), (16, 4)] {
            let ntt = AdditiveNttF128::standard_coset(log_d);
            for start in [0usize, 2, 3] {
                let original = rng.point(num_ntts << log_d);
                let mut full = original.clone();
                ntt.forward_transform_interleaved_block_from_layer(&mut full, num_ntts, Block::WHOLE, start);
                for layer in 0..=start {
                    let len = num_ntts << (log_d - layer);
                    for index in 0..(1usize << layer) {
                        let at = Block { layer, index };
                        let range = index * len..(index + 1) * len;
                        let mut blk = original[range.clone()].to_vec();
                        ntt.forward_transform_interleaved_block_from_layer(&mut blk, num_ntts, at, start);
                        assert!(blk == full[range.clone()], "log_d={log_d}, num_ntts={num_ntts}, start={start}, {at:?}");
                        let ps: Vec<usize> = (0..len / num_ntts).step_by(3).collect();
                        let mut part = original[range.clone()].to_vec();
                        ntt.forward_transform_interleaved_block_at_from_layer(&mut part, num_ntts, at, start, &ps);
                        for &p in &ps {
                            assert_eq!(part[p * num_ntts..(p + 1) * num_ntts], blk[p * num_ntts..(p + 1) * num_ntts]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn deepest_layer_twiddle_count() {
        let log_d = 4;
        let ntt = AdditiveNttF128::standard(log_d);
        // At layer log_d - 1 = 3, there are 2^3 = 8 blocks. twiddle(3, b) for b ∈ 0..8.
        for b in 0..8 {
            let _t = ntt.twiddle(log_d - 1, b);
        }
    }
}
