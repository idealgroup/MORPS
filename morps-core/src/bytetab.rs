//! Byte tables of a field weight over packed bit words, and the kernels
//! that read them: `Σ_t w(t)·bit(t)` for a dense weight `w` against bits
//! packed 64 to a `u64`, LSB-first (`docs/sumcheck-kernels.md` §4.1).
//!
//! - [`ByteTables`]: per listed 64-cell word of `w` and per byte, the 256
//!   subset sums of its eight cells
//!   ([`morps_field::f2map::fill_byte_table`]), refilled in place.
//! - [`reduce_word`] (one word), [`reduce_row5`] (five words, one
//!   accumulator), [`reduce_lanes`] (a block of `W` words).
//! - [`contract_lanes`]: the weight against every block of a packed lane
//!   table, `out[i] = Σ_t w(t)·bit(block_i, t)`, in parallel.
//!
//! On aarch64 with SHA3 the lookups fold through EOR3, elsewhere a portable
//! tree of adds. A lookup's index is the input word: not constant-time.

use crate::F128;
use morps_field::ZipEq;
use rayon::prelude::*;

/// Subset-sum tables of a weight over the bytes of a list of its 64-cell
/// words: table `8k + b` holds, at index `m`, the sum of the weight over
/// the set bits of `m` among the cells `64·word_k + 8b .. + 8`.
#[derive(Default)]
pub struct ByteTables {
    tables: Vec<[F128; 256]>,
}

impl ByteTables {
    /// The tables of `w` over its words `words` (word `k` of the list
    /// reads cells `64·words[k] ..`).
    pub fn new(w: &[F128], words: impl ExactSizeIterator<Item = usize>) -> Self {
        let mut t = Self::default();
        t.fill(w, words);
        t
    }

    /// Rewrite the tables for `w` over `words` in place, reusing the
    /// allocation.
    pub fn fill(&mut self, w: &[F128], words: impl ExactSizeIterator<Item = usize>) {
        self.tables.resize(8 * words.len(), [F128::ZERO; 256]);
        for (t, word) in self.tables.as_chunks_mut::<8>().0.iter_mut().zip_eq(words) {
            for (b, t) in t.iter_mut().enumerate() {
                let c = 64 * word + 8 * b;
                morps_field::f2map::fill_byte_table(t, &w[c..c + 8]);
            }
        }
    }

    /// The tables, eight a listed word, in list order: what
    /// [`reduce_word`] and [`reduce_row5`] read.
    pub fn tables(&self) -> &[[F128; 256]] {
        &self.tables
    }
}

/// One word's sum against eight byte tables from `base`: the sum of
/// `luts[base + i][byte i of b]`. Dense data, no zero checks.
#[cfg(not(any(all(target_arch = "aarch64", target_feature = "sha3"), all(target_arch = "wasm32", target_feature = "simd128"))))]
#[inline(always)]
pub fn reduce_word(b: u64, luts: &[[F128; 256]], base: usize) -> F128 {
    // A tree of adds, not a serial chain.
    let l = |i: usize, idx: u64| luts[base + i][idx as usize];
    let a = l(0, b & 255) + l(1, (b >> 8) & 255);
    let c = l(2, (b >> 16) & 255) + l(3, (b >> 24) & 255);
    let d = l(4, (b >> 32) & 255) + l(5, (b >> 40) & 255);
    let e = l(6, (b >> 48) & 255) + l(7, b >> 56);
    (a + c) + (d + e)
}

/// [`reduce_word`] on EOR3: eight independent loads folded by three
/// three-way XORs and one plain XOR.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
pub fn reduce_word(b: u64, luts: &[[F128; 256]], base: usize) -> F128 {
    use std::arch::aarch64::*;
    assert!(base + 8 <= luts.len(), "eight tables from base");
    // SAFETY: every load is inside table `base + i < luts.len()` at an
    // index below 256; `F128` is 16 bytes.
    unsafe {
        let p = luts.as_ptr() as *const u8;
        let ld = |i: usize, idx: u64| vld1q_u8(p.add(((base + i) * 256 + idx as usize) * 16));
        let a = veor3q_u8(ld(0, b & 255), ld(1, (b >> 8) & 255), ld(2, (b >> 16) & 255));
        let c = veor3q_u8(ld(3, (b >> 24) & 255), ld(4, (b >> 32) & 255), ld(5, (b >> 40) & 255));
        let d = veor3q_u8(ld(6, (b >> 48) & 255), ld(7, b >> 56), a);
        let r = veorq_u8(c, d);
        std::mem::transmute::<uint8x16_t, F128>(r)
    }
}

/// Five words' sums against the forty byte tables from `base` (word `k`
/// against tables `base + 8k ..`), one accumulator. On EOR3 the forty
/// independent loads fold through a 19-operation tree.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
pub fn reduce_row5(b: &[u64; 5], luts: &[[F128; 256]], base: usize) -> F128 {
    use std::arch::aarch64::*;
    assert!(base + 40 <= luts.len(), "forty tables from base");
    // SAFETY: as in `reduce_word`, every table index below `base + 40`.
    unsafe {
        let p = luts.as_ptr() as *const u8;
        let ld = |wi: usize, i: usize, idx: u64| vld1q_u8(p.add(((base + wi * 8 + i) * 256 + idx as usize) * 16));
        let mut hi = [vdupq_n_u8(0); 5];
        let mut lo = [vdupq_n_u8(0); 5];
        for k in 0..5usize {
            let w = b[k];
            let a = veor3q_u8(ld(k, 0, w & 255), ld(k, 1, (w >> 8) & 255), ld(k, 2, (w >> 16) & 255));
            let c = veor3q_u8(ld(k, 3, (w >> 24) & 255), ld(k, 4, (w >> 32) & 255), ld(k, 5, (w >> 40) & 255));
            hi[k] = veor3q_u8(ld(k, 6, (w >> 48) & 255), ld(k, 7, w >> 56), a);
            lo[k] = c;
        }
        let x = veor3q_u8(hi[0], hi[1], hi[2]);
        let y = veor3q_u8(hi[3], hi[4], lo[0]);
        let z = veor3q_u8(lo[1], lo[2], lo[3]);
        let r = veor3q_u8(x, y, veorq_u8(z, lo[4]));
        std::mem::transmute::<uint8x16_t, F128>(r)
    }
}

/// [`reduce_row5`], portable: five [`reduce_word`]s.
#[cfg(not(any(all(target_arch = "aarch64", target_feature = "sha3"), all(target_arch = "wasm32", target_feature = "simd128"))))]
#[inline(always)]
pub fn reduce_row5(b: &[u64; 5], luts: &[[F128; 256]], base: usize) -> F128 {
    let mut acc = reduce_word(b[0], luts, base);
    for (k, &w) in b.iter().enumerate().skip(1) {
        acc += reduce_word(w, luts, base + k * 8);
    }
    acc
}

/// [`reduce_word`] on simd128: eight independent 16-byte loads, folded by
/// `v128.xor` in four accumulators ([`fold_words`]).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
pub fn reduce_word(b: u64, luts: &[[F128; 256]], base: usize) -> F128 {
    simd_fold(&[b], luts, base)
}

/// [`reduce_row5`] on simd128: the forty loads in four accumulators.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
pub fn reduce_row5(b: &[u64; 5], luts: &[[F128; 256]], base: usize) -> F128 {
    simd_fold(b, luts, base)
}

/// [`fold_words`] over `v128` lanes: the simd128 kernels' body.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn simd_fold<const N: usize>(b: &[u64; N], luts: &[[F128; 256]], base: usize) -> F128 {
    use std::arch::wasm32::*;
    assert!(base + 8 * N <= luts.len(), "eight tables a word from base");
    let p = luts.as_ptr() as *const u8;
    // SAFETY: every load is inside table `t < base + 8N <= luts.len()` at
    // an index below 256; `F128` is 16 bytes and `v128_load` reads unaligned.
    let r = fold_words(b, base, i64x2_splat(0), |t, i| unsafe { v128_load(p.add((t * 256 + i) * 16) as *const v128) }, |a, c| v128_xor(a, c));
    // SAFETY: `v128` and `F128` are both 16 plain bytes.
    unsafe { std::mem::transmute::<v128, F128>(r) }
}

/// The sum of `load(base + 8k + j, byte j of word k)` over `N` words, in
/// four accumulators of any 16-byte lane `V` (`zero`, `xor`): the
/// simd128 kernels' fold, which the tests run over `F128`.
#[cfg(any(test, all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn fold_words<V: Copy, const N: usize>(b: &[u64; N], base: usize, zero: V, load: impl Fn(usize, usize) -> V, xor: impl Fn(V, V) -> V) -> V {
    let mut acc = [zero; 4];
    for (k, &w) in b.iter().enumerate() {
        for j in 0..8 {
            acc[j & 3] = xor(acc[j & 3], load(base + 8 * k + j, ((w >> (8 * j)) & 255) as usize));
        }
    }
    xor(xor(acc[0], acc[1]), xor(acc[2], acc[3]))
}

/// A block of `W` words against the tables from zero (word `k` against
/// tables `8k ..`): rows of five by [`reduce_row5`], the rest word by word.
#[inline(always)]
pub fn reduce_lanes<const W: usize>(l: &[u64; W], luts: &[[F128; 256]]) -> F128 {
    let mut acc = F128::ZERO;
    for y in 0..W / 5 {
        let row: &[u64; 5] = l[5 * y..5 * y + 5].try_into().expect("a row of five words");
        acc += reduce_row5(row, luts, 40 * y);
    }
    for (k, &w) in l.iter().enumerate().skip(W / 5 * 5) {
        acc += reduce_word(w, luts, 8 * k);
    }
    acc
}

/// Blocks a task of [`contract_lanes`] reduces.
const CONTRACT_CHUNK: usize = 256;

/// The weight of `t` against every `W`-word block of `lanes`:
/// `out[i] = reduce_lanes(block_i)`, the tables covering `W` words. A
/// block equal to `repeated` (a table's pad state) takes its reduction,
/// computed once; an all-zero block is zero. Parallel over blocks.
pub fn contract_lanes<const W: usize>(t: &ByteTables, lanes: &[u64], repeated: &[u64; W]) -> Vec<F128> {
    let luts = t.tables();
    assert_eq!(luts.len(), 8 * W, "tables for the block's {W} words");
    let (blocks, rest) = lanes.as_chunks::<W>();
    assert!(rest.is_empty(), "whole blocks of {W} words");
    let kappa = reduce_lanes(repeated, luts);
    let mut out = vec![F128::ZERO; blocks.len()];
    out.par_chunks_mut(CONTRACT_CHUNK).zip_eq(blocks.par_chunks(CONTRACT_CHUNK)).for_each(|(out, blocks)| {
        for (o, l) in out.iter_mut().zip_eq(blocks) {
            *o = if l == repeated {
                kappa
            } else if l.iter().all(|&v| v == 0) {
                F128::ZERO
            } else {
                reduce_lanes(l, luts)
            };
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::SplitMix;

    /// `Σ_t w(64·word + t)·bit(x, t)`, bit by bit.
    fn naive_word(w: &[F128], word: usize, x: u64) -> F128 {
        (0..64).filter(|&t| (x >> t) & 1 == 1).fold(F128::ZERO, |a, t| a + w[64 * word + t])
    }

    /// The tables, word, row and block reductions and the contraction are
    /// the bitwise subset sums, on a scattered word list, through a refill
    /// to a new weight, with repeated, zero and random blocks.
    #[test]
    fn byte_tables_reduce_to_the_subset_sums() {
        let mut s = SplitMix(0xB17E_7AB5);
        // 25 words picked out of 64, as the Keccak lanes are.
        let words: Vec<usize> = (0..25).map(|k| 8 * (k / 5) + k % 5).collect();
        let mut t = ByteTables::default();
        for _ in 0..2 {
            let w: Vec<F128> = (0..64 * 64).map(|_| s.f128()).collect();
            t.fill(&w, words.iter().copied());
            let luts = t.tables();
            for (k, &word) in words.iter().enumerate() {
                for x in [0u64, u64::MAX, 1 << 63, s.word()] {
                    assert_eq!(reduce_word(x, luts, 8 * k), naive_word(&w, word, x), "word {k}");
                }
            }
            let block: [u64; 25] = std::array::from_fn(|_| s.word());
            let want = (0..25).fold(F128::ZERO, |a, k| a + naive_word(&w, words[k], block[k]));
            let rows = (0..5).fold(F128::ZERO, |a, y| a + reduce_row5(block[5 * y..5 * y + 5].try_into().unwrap(), luts, 40 * y));
            assert_eq!(rows, want, "rows");
            // Random rows: on wasm32 with simd128 these are the vector kernels.
            for _ in 0..1024 {
                let row: [u64; 5] = std::array::from_fn(|_| s.word());
                let want = (0..5).fold(F128::ZERO, |a, k| a + naive_word(&w, words[5 + k], row[k]));
                assert_eq!(reduce_row5(&row, luts, 40), want, "row {row:?}");
            }
            // The simd128 kernels' fold, over `F128` lanes.
            let fold = |b: &[u64; 5], base: usize| fold_words(b, base, F128::ZERO, |t, i| luts[t][i], |a, c| a + c);
            assert_eq!((0..5).fold(F128::ZERO, |a, y| a + fold(block[5 * y..5 * y + 5].try_into().unwrap(), 40 * y)), want, "the simd128 fold");
            assert_eq!(fold_words(&[block[3]], 24, F128::ZERO, |t, i| luts[t][i], |a, c| a + c), naive_word(&w, words[3], block[3]), "the simd128 word");
            assert_eq!(reduce_lanes(&block, luts), want, "block");

            let repeated: [u64; 25] = std::array::from_fn(|_| s.word());
            let mut lanes: Vec<u64> = (0..25 * 600).map(|_| s.word()).collect();
            lanes[25 * 3..25 * 4].fill(0);
            lanes[25 * 7..25 * 8].copy_from_slice(&repeated);
            lanes[25 * 300 + 4] = 0;
            let got = contract_lanes(&t, &lanes, &repeated);
            for (i, l) in lanes.chunks(25).enumerate() {
                let want = (0..25).fold(F128::ZERO, |a, k| a + naive_word(&w, words[k], l[k]));
                assert_eq!(got[i], want, "block {i}");
            }
        }
        // A block width not a multiple of five: rows, then words.
        let w: Vec<F128> = (0..64 * 7).map(|_| s.f128()).collect();
        let t = ByteTables::new(&w, 0..7);
        let block: [u64; 7] = std::array::from_fn(|_| s.word());
        let want = (0..7).fold(F128::ZERO, |a, k| a + naive_word(&w, k, block[k]));
        assert_eq!(reduce_lanes(&block, t.tables()), want, "seven words");
    }
}
