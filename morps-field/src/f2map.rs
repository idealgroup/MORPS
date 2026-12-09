//! Byte-sliced F₂-linear maps into [`F128`]: a map is fixed by the
//! images of its domain's bits, and applying it is one table lookup per
//! input byte plus XORs.

use crate::F128;
use crate::ZipEq;

/// **Subset sums over one byte**, written into `t`: entry `b` is the
/// sum of `images[i]` over the set bits `i` of `b`. A bit at or past
/// `images.len()` (at most eight) has image zero.
#[inline]
pub fn fill_byte_table(t: &mut [F128; 256], images: &[F128]) {
    debug_assert!(images.len() <= 8);
    t[0] = F128::ZERO;
    // Doubling: the entries with top bit `bit` are those below it plus
    // that bit's image.
    for bit in 0..8 {
        let v = images.get(bit).copied().unwrap_or(F128::ZERO);
        let (lo, hi) = t.split_at_mut(1 << bit);
        for (h, &l) in hi[..1 << bit].iter_mut().zip_eq(lo.iter()) {
            *h = l + v;
        }
    }
}

/// One byte table per eight images: table `k` covers bits
/// `8k..8k + 8`, the last one padded with zero images
/// ([`fill_byte_table`]).
pub fn byte_tables(images: &[F128]) -> Vec<[F128; 256]> {
    let mut tables = vec![[F128::ZERO; 256]; images.len().div_ceil(8)];
    for (t, chunk) in tables.iter_mut().zip_eq(images.chunks(8)) {
        fill_byte_table(t, chunk);
    }
    tables
}

/// A byte-sliced F₂-linear map `u128 → F128`, defined by the images of
/// its domain's basis.
///
/// **The table count is the domain's F₂-dimension**, taken from the
/// images given, not 128: [`Self::apply`] reads only as many low bytes
/// as it has tables, so a shorter domain ignores the rest.
pub struct F2Map {
    tables: Vec<[F128; 256]>,
}

impl F2Map {
    /// `bit_images[u]` is the image of input bit `u`; the slice's length
    /// is the domain's F₂-dimension, a multiple of 8 and at most 128.
    pub fn new(bit_images: &[F128]) -> Self {
        let dim = bit_images.len();
        assert!(dim.is_multiple_of(8) && dim <= 128, "a domain of whole bytes");
        Self { tables: byte_tables(bit_images) }
    }

    /// The map at `x`: the sum of the images of `x`'s set bits.
    #[inline]
    pub fn apply(&self, x: u128) -> F128 {
        // Zipped, not indexed: the table count is only a `Vec` length to
        // the compiler, so `tables[k]` would cost a bounds check per
        // byte. A shorter domain reads only its own low bytes, the
        // prefix `bytes` is cut to.
        let bytes = x.to_le_bytes();
        let mut acc = F128::ZERO;
        for (table, &b) in self.tables.iter().zip_eq(&bytes[..self.tables.len()]) {
            acc += table[b as usize];
        }
        acc
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Xorshift;

    /// A map applies as the sum of its images over the set bits, at a
    /// full and a short domain, and a byte table pads missing bits with
    /// zero images.
    #[test]
    fn a_map_is_the_sum_of_its_images() {
        let mut rng = Xorshift(0x5EED);
        for dim in [128usize, 64, 8] {
            let images = rng.point(dim);
            let map = F2Map::new(&images);
            for _ in 0..32 {
                let x = rng.word() as u128 | (rng.word() as u128) << 64;
                let want = (0..dim).filter(|&u| (x >> u) & 1 == 1).fold(F128::ZERO, |a, u| a + images[u]);
                assert_eq!(map.apply(x), want, "dim {dim}");
            }
        }
        let images = rng.point(3);
        let t = &byte_tables(&images)[0];
        for (b, tb) in t.iter().enumerate() {
            let want = (0..3).filter(|&i| (b >> i) & 1 == 1).fold(F128::ZERO, |a, i| a + images[i]);
            assert_eq!(*tb, want, "byte {b}");
        }
    }
}
