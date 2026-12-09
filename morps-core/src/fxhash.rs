//! A fast, non-cryptographic hasher for the maps the interpreter and the
//! padded wiring key by node address or by a small index, and for maps
//! keyed by what the program builds (a recording's nodes, a layout's cells).
//!
//! `RandomState` (SipHash-1-3) resists chosen keys at several times the
//! cost per word. No artifact chooses an address (the allocator does), so
//! the address-keyed memos lose nothing by this hasher. A map keyed by
//! content an artifact does choose, a form, keeps SipHash: Fx is trivially
//! inverted, and colliding forms would make a crafted tape's admission
//! quadratic.
//!
//! This is the Fx scheme `rustc` uses: one rotate, xor and multiply per
//! word, with `rustc-hash` 2's final rotate so an aligned address's zero
//! low bits do not all land in one bucket group. Every such map is a memo
//! or an index read by key, so the hasher changes no output.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// The Fx word hasher.
#[derive(Default, Clone, Copy)]
pub struct FxHasher {
    hash: u64,
}

const K: u64 = 0xf135_7aea_2e62_a9c5;

impl FxHasher {
    #[inline]
    fn word(&mut self, w: u64) {
        self.hash = (self.hash.rotate_left(5) ^ w).wrapping_mul(K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rest) = bytes.as_chunks::<8>();
        for c in chunks {
            self.word(u64::from_le_bytes(*c));
        }
        if !rest.is_empty() {
            let mut w = [0u8; 8];
            w[..rest.len()].copy_from_slice(rest);
            self.word(u64::from_le_bytes(w));
        }
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.word(u64::from(i));
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.word(i);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.word(i as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.hash.rotate_left(26)
    }
}

/// A `HashMap` under [`FxHasher`].
pub type FxHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;
