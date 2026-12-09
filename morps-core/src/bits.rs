//! **One bit set**: `len` bits, bit `i` at word `i / 64`, position
//! `i % 64`. A caller names a bit, iterates the set bits, or hands the
//! words to a kernel ([`Bits::words`], [`Bits::words_from`]). The storage
//! is owned ([`Bits`]), borrowed ([`BitsRef`]) or one Keccak block's
//! ([`CellSet`]). Reads ignore the bits past `len`; an owned set keeps
//! them zero.

/// `len` bits, LSB-first in each word (the module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Bits<W = Vec<u64>> {
    words: W,
    len: usize,
}

/// A borrowed bit set.
pub type BitsRef<'a> = Bits<&'a [u64]>;

/// One Keccak block's in-block cell set: `2^12` bits in 64 words.
pub type CellSet = Bits<[u64; 64]>;

impl Bits {
    /// `len` zero bits.
    pub fn zeros(len: usize) -> Self {
        Self { words: vec![0; len.div_ceil(64)], len }
    }

    /// Bit `i` is `f(i)`, for `i < len`.
    pub fn from_fn(len: usize, mut f: impl FnMut(usize) -> bool) -> Self {
        let mut out = Self::zeros(len);
        for (k, w) in out.words.iter_mut().enumerate() {
            let n = (len - 64 * k).min(64);
            *w = (0..n).fold(0, |a, j| a | u64::from(f(64 * k + j)) << j);
        }
        out
    }

    /// `len` bits held as `words`; panics unless `words` is `⌈len / 64⌉`
    /// long with no bit set past `len`.
    pub fn from_words(words: Vec<u64>, len: usize) -> Self {
        assert_eq!(words.len(), len.div_ceil(64), "Bits: {} words for {len} bits", words.len());
        let out = Self { words, len };
        assert!(out.words.last().is_none_or(|&w| w == out.word(out.words.len() - 1)), "Bits: a bit set past {len}");
        out
    }

    /// The words, for a caller that stores them.
    pub fn into_words(self) -> Vec<u64> {
        self.words
    }
}

impl<const N: usize> Bits<[u64; N]> {
    /// `64·N` zero bits.
    pub const EMPTY: Self = Self { words: [0; N], len: 64 * N };
}

impl<'a> Bits<&'a [u64]> {
    /// The first `len` bits of `words`, which must hold them.
    pub fn view(words: &'a [u64], len: usize) -> Self {
        assert!(words.len() * 64 >= len, "Bits: {} words do not hold {len} bits", words.len());
        Self { words: &words[..len.div_ceil(64)], len }
    }
}

impl<W: AsRef<[u64]>> Bits<W> {
    /// Bit `i`.
    #[inline]
    pub fn get(&self, i: usize) -> bool {
        debug_assert!(i < self.len, "Bits: bit {i} of {}", self.len);
        (self.words.as_ref()[i >> 6] >> (i & 63)) & 1 == 1
    }

    /// How many bits there are, set or not.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether there are no bits at all.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Word `k` with the bits at and past `len` cleared.
    #[inline]
    fn word(&self, k: usize) -> u64 {
        let w = self.words.as_ref()[k];
        let live = self.len - 64 * k;
        if live >= 64 { w } else { w & ((1u64 << live) - 1) }
    }

    /// How many bits are set.
    pub fn count(&self) -> usize {
        (0..self.words.as_ref().len()).map(|k| self.word(k).count_ones() as usize).sum()
    }

    /// The set bits, ascending.
    pub fn ones(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.words.as_ref().len()).flat_map(move |k| {
            let mut m = self.word(k);
            std::iter::from_fn(move || {
                (m != 0).then(|| {
                    let j = m.trailing_zeros() as usize;
                    m &= m - 1;
                    64 * k + j
                })
            })
        })
    }

    /// One past the last set bit; zero when none is.
    pub fn live_len(&self) -> usize {
        (0..self.words.as_ref().len())
            .rev()
            .find_map(|k| match self.word(k) {
                0 => None,
                w => Some(64 * k + 64 - w.leading_zeros() as usize),
            })
            .unwrap_or(0)
    }

    /// The words, for a kernel.
    pub fn words(&self) -> &[u64] {
        self.words.as_ref()
    }

    /// The words from bit `base` on, `base` a multiple of 64.
    #[inline]
    pub fn words_from(&self, base: usize) -> &[u64] {
        debug_assert!(base.is_multiple_of(64), "Bits: words from bit {base}");
        &self.words.as_ref()[base >> 6..]
    }

    /// Row `k` of the set cut into `64·N`-bit rows.
    pub fn slab<const N: usize>(&self, k: usize) -> Bits<[u64; N]> {
        Bits { words: self.words.as_ref()[k * N..][..N].try_into().expect("a slab's words"), len: 64 * N }
    }
}

impl<W: AsMut<[u64]>> Bits<W> {
    /// Set bit `i`.
    #[inline]
    pub fn set(&mut self, i: usize) {
        debug_assert!(i < self.len, "Bits: bit {i} of {}", self.len);
        self.words.as_mut()[i >> 6] |= 1 << (i & 63);
    }

    /// Flip bit `i`.
    #[inline]
    pub fn flip(&mut self, i: usize) {
        debug_assert!(i < self.len, "Bits: bit {i} of {}", self.len);
        self.words.as_mut()[i >> 6] ^= 1 << (i & 63);
    }

    /// OR `len` bits of a word source into `[to, to + len)`: source bits
    /// `from..from + len`, source word `w` read as `src(w)`, zero from word
    /// `src_words` on. At most two word operations per 64 bits.
    pub fn or_run(&mut self, to: usize, from: usize, len: usize, src_words: usize, src: impl Fn(usize) -> u64) {
        debug_assert!(to + len <= self.len, "Bits: a run to {} of {}", to + len, self.len);
        // The 64 source bits from bit `at`.
        let read = |at: usize| -> u64 {
            let (w, s) = (at >> 6, at & 63);
            let lo = src(w) >> s;
            if s == 0 || w + 1 >= src_words { lo } else { lo | (src(w + 1) << (64 - s)) }
        };
        let words = self.words.as_mut();
        let mut done = 0;
        while done < len {
            let at = to + done;
            let take = (64 - (at & 63)).min(len - done);
            let mask = if take == 64 { !0 } else { (1u64 << take) - 1 };
            words[at >> 6] |= (read(from + done) & mask) << (at & 63);
            done += take;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::SplitMix;

    /// Every read against the bit-by-bit definition, over lengths inside a
    /// word, at a word and across words, with a dirty tail on a view.
    #[test]
    fn reads_are_the_bits() {
        let mut s = SplitMix(0xB175);
        for len in [0usize, 1, 5, 63, 64, 65, 127, 128, 200] {
            let raw: Vec<u64> = (0..len.div_ceil(64) + 1).map(|_| s.word()).collect();
            let bit = |i: usize| (raw[i / 64] >> (i % 64)) & 1 == 1;
            let v = Bits::view(&raw, len);
            let owned = Bits::from_fn(len, bit);
            let want: Vec<usize> = (0..len).filter(|&i| bit(i)).collect();
            for b in [v.ones().collect::<Vec<_>>(), owned.ones().collect()] {
                assert_eq!(b, want, "ones at {len}");
            }
            assert_eq!((v.count(), owned.count()), (want.len(), want.len()), "count at {len}");
            let live = want.last().map_or(0, |&i| i + 1);
            assert_eq!((v.live_len(), owned.live_len()), (live, live), "live_len at {len}");
            assert!((0..len).all(|i| v.get(i) == bit(i) && owned.get(i) == bit(i)), "get at {len}");
            assert_eq!(Bits::from_words(owned.clone().into_words(), len), owned);
        }
    }

    /// **A run's word copy is the bit-by-bit copy**: [`Bits::or_run`]
    /// against a per-bit loop over every alignment of source and
    /// destination within a word, lengths from one bit to past three words,
    /// into a destination already holding bits outside the range, and a
    /// source read up to its last word.
    #[test]
    fn a_run_is_copied_as_its_bits() {
        let mut rng = SplitMix(0x0B17_5C09);
        let src: Vec<u64> = (0..6).map(|_| rng.word()).collect();
        let src_bit = |i: usize| (src[i / 64] >> (i % 64)) & 1 == 1;
        for from in (0..64).chain([100, 191]) {
            for to in 0..64 {
                for len in [1, 7, 63, 64, 65, 128, 130, 193] {
                    if from + len > 64 * src.len() {
                        continue;
                    }
                    let mut want = Bits::zeros(320);
                    want.set((to + 63) % 64);
                    want.set(319);
                    let mut got = want.clone();
                    for i in (0..len).filter(|&i| src_bit(from + i)) {
                        want.set(to + i);
                    }
                    got.or_run(to, from, len, src.len(), |w| src[w]);
                    assert_eq!(got, want, "from {from}, to {to}, len {len}");
                }
            }
        }
    }
}
