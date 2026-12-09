//! **The grind's search kernel** (`docs/hash-function.md` §5.1): the
//! smallest nonce whose permuted state has the low `bits` bits of lane 1
//! clear (lane 3 for a grind on the second challenge, [`Grind::reading`]),
//! with everything independent of the nonce done once.
//!
//! The transcript (`morps_core::transcript::Transcript::grind`) states the
//! search as lanes: the state the squeeze after the nonce permutes, nonce
//! zero, and the nonce's lane; an attempt XORs the nonce in and permutes
//! once. Attempts run two at a time: on aarch64 with the SHA3 extension a
//! nonce lane `2·slot` testing lane 1 or 3 runs the `neon` kernel (private),
//! every other grind [`permute_batch`]. [`Grind::search`] is serial for
//! small grinds and otherwise hands pieces out in order to one worker per
//! thread; the result is the smallest winner whatever the threads (the
//! argument is at `Grind::search_parallel`, private).

#[cfg(target_arch = "aarch64")]
mod neon;

use crate::batch::{BATCH, permute_batch};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// One grind: the nonce-free lanes, where the nonce goes, and the bits.
#[derive(Clone, Debug)]
pub struct Grind {
    /// The lanes the first permutation of an attempt reads, nonce zero.
    state: [u64; 25],
    /// The lane the nonce's `u64` is XORed into.
    lane: usize,
    /// The lane whose low bits are tested: 1, or 3 for the second challenge.
    read: usize,
    /// The tested lane's bits that must be zero.
    mask: u64,
    /// `bits`, for choosing the serial or the parallel search.
    bits: u32,
}

/// How a search scans a range: the dedicated kernel with its template
/// prepared, or whole states through [`permute_batch`]. One per search,
/// on its stack: the size difference costs nothing.
#[allow(clippy::large_enum_variant, reason = "one per search, on its stack")]
enum Kernel {
    #[cfg(target_arch = "aarch64")]
    Neon(neon::Prep, neon::ScanFn),
    Portable,
}

impl Grind {
    /// An attempt is one permutation: `state` (the nonce zero, the run's
    /// close in place) with the nonce XORed into `lane`; the low `bits` of
    /// lane 1 are tested. `bits` in `1..=64`.
    pub fn new(state: [u64; 25], lane: usize, bits: u32) -> Self {
        assert!((1..=64).contains(&bits), "grinding {bits} bits: 1..=64");
        assert!(lane < 25);
        Self { state, lane, read: 1, mask: u64::MAX >> (64 - bits), bits }
    }

    /// The same grind testing lane `read`'s low bits instead of lane 1's:
    /// lane 3 for the challenge squeezed second, the other half of the
    /// digest (`Transcript::grind_second`). `read` within the rate.
    pub fn reading(self, read: usize) -> Self {
        assert!(read < 17, "lane {read} is past the rate");
        Self { read, ..self }
    }

    /// Whether `n` wins, one state through `keccak::f1600`: the reference the
    /// scans are tested against.
    pub fn wins(&self, n: u64) -> bool {
        let mut s = self.state;
        s[self.lane] ^= n;
        keccak::f1600(&mut s);
        s[self.read] & self.mask == 0
    }

    /// The kernel this grind's scans run.
    fn kernel(&self) -> Kernel {
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("sha3")
            && let Some(scan) = neon::kernel(self.lane, self.read)
        {
            return Kernel::Neon(neon::Prep::new(&self.state), scan);
        }
        Kernel::Portable
    }

    /// The smallest winner in `lo..hi` and the permutations it ran (the
    /// whole range, or up to the end of the winner's pair). `hi − lo` is a
    /// multiple of [`BATCH`].
    fn scan(&self, kernel: &Kernel, lo: u64, hi: u64) -> (Option<u64>, u64) {
        debug_assert_eq!((hi - lo) % BATCH as u64, 0);
        let won = match kernel {
            #[cfg(target_arch = "aarch64")]
            // SAFETY: a `Neon` kernel is built only once the `sha3`
            // feature is detected (`Grind::kernel`).
            Kernel::Neon(prep, scan) => unsafe { scan(prep, self.mask, lo, hi) },
            Kernel::Portable => self.scan_portable(lo, hi),
        };
        let end = won.map_or(hi, |w| w - (w - lo) % BATCH as u64 + BATCH as u64);
        (won, end - lo)
    }

    /// [`Grind::scan`] by whole states through [`permute_batch`]: the
    /// shapes the kernel is not monomorphised on, and targets
    /// without it.
    fn scan_portable(&self, lo: u64, hi: u64) -> Option<u64> {
        let mut n = lo;
        while n < hi {
            let mut s = [self.state; BATCH];
            for (k, s) in s.iter_mut().enumerate() {
                s[self.lane] ^= n + k as u64;
            }
            permute_batch(&mut s);
            if let Some(k) = s.iter().position(|s| s[self.read] & self.mask == 0) {
                return Some(n + k as u64);
            }
            n += BATCH as u64;
        }
        None
    }

    /// The smallest winning nonce: serially on this thread for a grind of
    /// at most eight bits (or a one-thread pool), where waking the pool
    /// would cost more than the scan; otherwise pieces of nonces taken in
    /// order from a shared counter by one worker per thread of the current
    /// pool, with no barrier between them (the argument that the result is
    /// still the smallest winner is at the private `search_parallel`).
    /// Every piece adds the permutations it ran to `perm_count` (feature `testing`).
    pub fn search(&self) -> u64 {
        if self.bits <= SERIAL_BITS || rayon::current_num_threads() == 1 { self.search_serial() } else { self.search_parallel() }
    }

    /// Nonces one scan of a search covers: `2^(bits − 6)` clamped to
    /// `[2^6, 2^9]` ([`PIECE_LG`]), so a grind of a dozen bits is not one
    /// round of pieces across the pool and a long one does not take the
    /// shared counter every few microseconds. A multiple of [`BATCH`].
    fn piece(&self) -> u64 {
        1 << self.bits.saturating_sub(6).clamp(PIECE_LG.0, PIECE_LG.1)
    }

    /// Pieces in order on this thread until one holds a winner: its
    /// smallest is the smallest.
    fn search_serial(&self) -> u64 {
        let (kernel, piece) = (self.kernel(), self.piece());
        let mut lo = 0u64;
        loop {
            let (won, ran) = self.scan(&kernel, lo, lo + piece);
            crate::add_perm_count(ran);
            if let Some(n) = won {
                return n;
            }
            lo += piece;
        }
    }

    /// One worker per thread of the current pool, each taking the next
    /// piece ([`Grind::piece`] nonces) from a shared counter, scanning it
    /// to its first winner and lowering `best` to that winner, until the
    /// piece it takes starts at or past `best`.
    ///
    /// **The result is the smallest winner `W`, whatever the thread count
    /// and timing.** `best` starts at `u64::MAX` and only ever takes its
    /// minimum with a winner, so it is never below `W`. Let `P` be the
    /// piece holding `W`. The counter's `fetch_add`s are totally ordered,
    /// so the pieces are taken in increasing order, each once. A worker
    /// stops only on taking a piece `q` with `start(q) ≥ best ≥ W ≥
    /// start(P)`, so no worker stops on a piece before `P`: `P` is taken.
    /// Its worker either stopped on it — then `best ≤ start(P) ≤ W`, so
    /// `best = W` already — or scanned it to its first winner, which is
    /// `W` (nothing in `P` below `W` wins), and lowered `best` to `W`.
    /// Every worker returns before the join, so `best` read after it is
    /// `W`. Relaxed ordering suffices: the argument uses only the counter's
    /// and `best`'s own modification orders (a stale read of `best` is a
    /// larger value, which only keeps a worker scanning) and the join's
    /// happens-before for the final read.
    fn search_parallel(&self) -> u64 {
        use rayon::prelude::*;
        let (kernel, piece) = (self.kernel(), self.piece());
        let next = AtomicU64::new(0);
        let best = AtomicU64::new(u64::MAX);
        (0..rayon::current_num_threads()).into_par_iter().with_max_len(1).for_each(|_| {
            loop {
                let lo = next.fetch_add(piece, Relaxed);
                if lo >= best.load(Relaxed) {
                    return;
                }
                let (won, ran) = self.scan(&kernel, lo, lo + piece);
                crate::add_perm_count(ran);
                if let Some(n) = won {
                    best.fetch_min(n, Relaxed);
                }
            }
        });
        best.into_inner()
    }
}

/// The least and the most `log₂` of [`Grind::piece`].
const PIECE_LG: (u32, u32) = (6, 9);

const _: () = assert!((1u64 << PIECE_LG.0).is_multiple_of(BATCH as u64));

/// The largest grind [`Grind::search`] scans serially: up to it, waking
/// the pool costs more than the scan it would split.
const SERIAL_BITS: u32 = 8;

#[cfg(test)]
mod tests {
    use super::*;
    use morps_field::testing::SplitMix;

    fn reference(g: &Grind) -> u64 {
        (0..).find(|&n| g.wins(n)).expect("a winner")
    }

    /// The search is the first winner by [`Grind::wins`] (one state
    /// through `keccak::f1600`), reading lane 1 and lane 3, across bit counts and nonce lanes.
    #[test]
    fn the_search_is_the_first_reference_winner() {
        let _serial = crate::perm_test_read();
        let mut state = [0u64; 25];
        for (i, l) in state.iter_mut().enumerate() {
            *l = (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        for bits in [1u32, 3, 7, 11, 13] {
            for lane in [0usize, 2, 8, 14] {
                let g = Grind::new(state, lane, bits);
                for g in [g.clone(), g.reading(3)] {
                    let n = g.search();
                    assert!(g.wins(n), "{bits} bits, lane {lane}");
                    assert!((0..n).all(|m| !g.wins(m)), "a smaller nonce wins: {bits} bits, lane {lane}");
                }
            }
        }
    }

    /// The serial and the parallel search, the latter on pools of 1, 2, 7
    /// and 10 threads, all equal the reference's first winner: random
    /// templates, every nonce lane the kernel takes and one it does not,
    /// lanes 1 and 3, 1 to 16 bits.
    #[test]
    fn every_search_is_the_reference_on_random_grinds() {
        let _serial = crate::perm_test_read();
        let pools: Vec<_> = [1, 2, 7, 10].map(|t| rayon::ThreadPoolBuilder::new().num_threads(t).build().expect("pool")).into();
        let mut x = SplitMix(7);
        for bits in 1..=16u32 {
            for k in 0..if bits > 12 { 3 } else { 6 } {
                let state: [u64; 25] = core::array::from_fn(|_| x.word());
                let lane = [0, 2, 4, 6, 8, 10, 12, 14, 1][(bits as usize + k) % 9];
                let read = [1, 3][k % 2];
                let g = Grind::new(state, lane, bits).reading(read);
                let want = reference(&g);
                let at = format!("{bits} bits, lane {lane}, read {read}");
                assert_eq!(g.search_serial(), want, "serial: {at}");
                for pool in &pools {
                    let t = pool.current_num_threads();
                    // Repeated where winners are dense, so the race between
                    // a hit and the other workers' next pieces runs often.
                    for _ in 0..if bits <= 10 { 8 } else { 1 } {
                        assert_eq!(pool.install(|| g.search_parallel()), want, "{t} threads: {at}");
                    }
                    assert_eq!(pool.install(|| g.search()), want, "search, {t} threads: {at}");
                }
            }
        }
    }

    /// The kernel's and the portable scan of a range are the reference's:
    /// the first winner, or none, from an arbitrary even start, for every
    /// nonce lane the kernel takes and both tested lanes.
    #[test]
    fn every_scan_of_a_range_is_the_reference() {
        let _serial = crate::perm_test_read();
        let mut x = SplitMix(11);
        for k in 0..64usize {
            let state: [u64; 25] = core::array::from_fn(|_| x.word());
            let (lane, read, bits) = (2 * (k % 8), [1, 3][(k / 8) % 2], 1 + (k as u32 % 11));
            let g = Grind::new(state, lane, bits).reading(read);
            let lo = 2 * (x.word() % 1000);
            let want = (lo..lo + 512).find(|&n| g.wins(n));
            let at = format!("lane {lane}, read {read}, {bits} bits");
            assert_eq!(g.scan(&g.kernel(), lo, lo + 512).0, want, "kernel: {at}");
            assert_eq!(g.scan_portable(lo, lo + 512), want, "portable: {at}");
        }
    }

    /// The kernel's rounds are `keccak::f1600` on both halves: every lane of
    /// the state after round 1 (partial) and rounds 2–24, and round 24's
    /// partial output on the tested lane.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn the_kernel_permutation_is_keccak() {
        if !std::arch::is_aarch64_feature_detected!("sha3") {
            return;
        }
        fn check<const L: usize, const R: usize>(t: &[u64; 25], n: u64) {
            let (full, partial) = neon::states::<L, R>(t, n);
            for h in 0..2 {
                let mut s = *t;
                s[L] ^= n.wrapping_add(h as u64);
                keccak::f1600(&mut s);
                assert_eq!(full[h], s, "lane {L}, half {h}");
                assert_eq!(partial[h], s[R], "lane {L}, read {R}, half {h}");
            }
        }
        let mut x = SplitMix(3);
        for k in 0..500 {
            let t: [u64; 25] = if k == 0 { [0; 25] } else { core::array::from_fn(|_| x.word()) };
            let n = x.word();
            check::<0, 1>(&t, n);
            check::<0, 3>(&t, n);
            check::<2, 1>(&t, n);
            check::<2, 3>(&t, n);
            check::<4, 1>(&t, n);
            check::<4, 3>(&t, n);
            check::<6, 1>(&t, n);
            check::<6, 3>(&t, n);
            check::<8, 1>(&t, n);
            check::<8, 3>(&t, n);
            check::<10, 1>(&t, n);
            check::<10, 3>(&t, n);
            check::<12, 1>(&t, n);
            check::<12, 3>(&t, n);
            check::<14, 1>(&t, n);
            check::<14, 3>(&t, n);
        }
    }
}
