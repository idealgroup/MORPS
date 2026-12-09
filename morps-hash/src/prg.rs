//! **The prover's randomness** (`docs/hash-function.md` §5.2): one 256-bit
//! [`ProverSeed`] per proof, expanded by the Keccak sponge as an XOF into
//! **labelled sub-streams** ([`ProverSeed::stream`]) and labelled child
//! seeds ([`ProverSeed::child`]). Every pad, mask cell, query-padding
//! symbol and leaf salt a proof commits to is drawn from a stream of its
//! seed, so the proof hides the witness exactly when the seed is secret.
//!
//! A production proof's seed is fresh OS randomness, handed in by the
//! harness ([`ProverSeed::from_bytes`]); prover code never draws one
//! itself. Tests, fixtures and the fixed-point chain use the public pinned
//! seed ([`ProverSeed::pinned`]), so their proofs are reproducible and hide
//! nothing. The key message is the fresh-sponge format under domain
//! [`domain::PROVER_PRG`]; a stream squeezes at the full rate, and its
//! permutations are counted by `perm_count` (feature `testing`) like any
//! other.

use crate::{Framed, RATE, domain, permute_lanes};
use morps_field::{ELEM_BYTES, F128};

/// **One proof's secret randomness**: 256 bits, expanded by
/// [`ProverSeed::stream`] and [`ProverSeed::child`]. Neither `Clone` nor
/// `Copy`, and the prover's entry points take it by value, so a seed is
/// spent on one proof; `Debug` prints no bytes.
pub struct ProverSeed([u8; 32]);

impl std::fmt::Debug for ProverSeed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ProverSeed(..)")
    }
}

/// The pinned test seed's bytes ([`ProverSeed::pinned`]). Public: a
/// proof made from it is reproducible and hides nothing.
const PINNED: [u8; 32] = *b"MORPS pinned test seed: public!!";

/// The key message's `kind` byte.
const KIND_STREAM: u8 = 0;
const KIND_CHILD: u8 = 1;

impl ProverSeed {
    /// A seed from 32 bytes. A production proof's are fresh OS
    /// randomness, drawn per proof by the harness.
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// **The pinned test seed**, child `index` of it: for tests,
    /// fixtures, benches and the fixed-point chain, whose proof bytes are
    /// pinned. Public, so a proof made from it hides nothing.
    pub fn pinned(index: u64) -> Self {
        Self(PINNED).child("pinned", index)
    }

    /// The key message for (`kind`, `index`, `label`), open.
    fn key(&self, kind: u8, index: u64, label: &str) -> Framed {
        let mut f = Framed::new(domain::PROVER_PRG);
        f.absorb(&self.0);
        f.absorb(&[kind]);
        f.absorb(&index.to_le_bytes());
        f.absorb(&(label.len() as u64).to_le_bytes());
        f.absorb(label.as_bytes());
        f
    }

    /// **Child seed `index` under `label`**: independent of the parent's
    /// streams and of every other (`label`, `index`). For a seed that
    /// covers several proofs, one child each.
    pub fn child(&self, label: &str, index: u64) -> ProverSeed {
        ProverSeed(self.key(KIND_CHILD, index, label).finish())
    }

    /// **The sub-stream for `label`**: one purpose's randomness. Two
    /// calls with one label read the same bytes, so a purpose reads its
    /// stream once.
    pub fn stream(&self, label: &str) -> PrgStream {
        PrgStream { lanes: self.key(KIND_STREAM, 0, label).finish_sponge().lanes, pos: 0 }
    }
}

/// **One labelled sub-stream** of a [`ProverSeed`] ([`ProverSeed::stream`]):
/// the keyed sponge squeezed at the full rate. A clone reads the bytes the
/// stream has yet to read.
#[derive(Clone)]
pub struct PrgStream {
    lanes: [u64; 25],
    /// Rate bytes of the current state already read.
    pos: usize,
}

impl PrgStream {
    /// Fill `out` with the stream's next bytes.
    pub fn fill_bytes(&mut self, mut out: &mut [u8]) {
        while !out.is_empty() {
            if self.pos == RATE {
                permute_lanes(&mut self.lanes);
                self.pos = 0;
            }
            // SAFETY: `[u64; 25]` is 200 initialized, 8-aligned bytes;
            // the crate is little-endian only (Keccak's lane order).
            let state: &[u8; 200] = unsafe { &*(self.lanes.as_ptr() as *const [u8; 200]) };
            let n = out.len().min(RATE - self.pos);
            let (chunk, rest) = out.split_at_mut(n);
            chunk.copy_from_slice(&state[self.pos..self.pos + n]);
            self.pos += n;
            out = rest;
        }
    }

    /// The stream's next 8 bytes, little-endian.
    pub fn next_u64(&mut self) -> u64 {
        let mut b = [0u8; 8];
        self.fill_bytes(&mut b);
        u64::from_le_bytes(b)
    }

    /// The stream's next element: its next [`ELEM_BYTES`] bytes
    /// ([`F128::from_le_bytes`]).
    pub fn f128(&mut self) -> F128 {
        let mut b = [0u8; ELEM_BYTES];
        self.fill_bytes(&mut b);
        F128::from_le_bytes(b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{framed, sha3_256};

    fn read(mut s: PrgStream, n: usize) -> Vec<u8> {
        let mut out = vec![0u8; n];
        s.fill_bytes(&mut out);
        out
    }

    fn key_payload(seed: &[u8; 32], kind: u8, index: u64, label: &str) -> Vec<u8> {
        let mut m = seed.to_vec();
        m.push(kind);
        m.extend_from_slice(&index.to_le_bytes());
        m.extend_from_slice(&(label.len() as u64).to_le_bytes());
        m.extend_from_slice(label.as_bytes());
        m
    }

    /// The construction as documented: a child is SHA3-256 of the framed
    /// key message, a stream's first 32 bytes are the same digest of its
    /// own key message, and the stream past the rate is the next
    /// permutation's rate.
    #[test]
    fn the_construction_is_the_documented_one() {
        let _serial = crate::perm_test_read();
        let seed = [0x5Au8; 32];
        let s = ProverSeed::from_bytes(seed);
        let child = s.child("level", 7);
        assert_eq!(child.0, sha3_256(&framed(domain::PROVER_PRG, &key_payload(&seed, KIND_CHILD, 7, "level"), None)));
        let bytes = read(s.stream("mask"), 3 * RATE + 5);
        assert_eq!(bytes[..32], sha3_256(&framed(domain::PROVER_PRG, &key_payload(&seed, KIND_STREAM, 0, "mask"), None)));
        let mut lanes = s.stream("mask").lanes;
        permute_lanes(&mut lanes);
        let next: Vec<u8> = lanes.iter().flat_map(|l| l.to_le_bytes()).take(RATE).collect();
        assert_eq!(bytes[RATE..2 * RATE], next[..]);
    }

    /// Labels, kinds, indices and seeds separate; a read split across
    /// calls is the read in one call.
    #[test]
    fn streams_are_separated_and_segmentation_invariant() {
        let _serial = crate::perm_test_read();
        let s = ProverSeed::pinned(0);
        let a = read(s.stream("a"), 300);
        assert_ne!(a, read(s.stream("b"), 300));
        assert_ne!(a, read(ProverSeed::pinned(1).stream("a"), 300));
        assert_ne!(s.child("a", 0).0, s.child("a", 1).0);
        assert_ne!(s.child("a", 0).0[..], a[..32]);
        let mut st = s.stream("a");
        let mut split = vec![0u8; 300];
        let (x, y) = split.split_at_mut(137);
        st.fill_bytes(x);
        st.fill_bytes(y);
        assert_eq!(a, split);
    }
}
