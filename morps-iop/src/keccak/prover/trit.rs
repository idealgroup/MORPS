//! The trit phase of a χ layer: the byte tables of `P` over the lanes
//! ([`Lane::word`], read by `morps_core::bytetab`),
//! the L1-blocked DFS over the first `ell` instance variables
//! (`trit_phase`) and the parallel chunking rule (`par_chunk`) the tail
//! shares, which runs a region under a task's work serially
//! (`morps_field::par`).

use super::*;
use morps_field::ZipEq;

/// One own group's share of a step ([`InverseStep`]): its states, their
/// round constants' masks and its rows of the next table.
type Share<'a> = (&'a mut [crate::keccak::State], &'a [u64], &'a mut [u64]);

/// L1-blocked trit phase. For each suffix block b and each y-row: stage the
/// group's words across all 2^ell h_pre values, walk the trit tree in L1
/// (fixed per-level scratch), collect active non-pad/non-zero leaves into
/// per-worker buffers ([`LeafBuf`]), and reduce them word-by-word against
/// eight 4 KiB byte tables at a time so each reduction pass stays L1D-resident.
/// One deferred-MAC pass per block folds in eq_suf[b]. Returns `T` over 3^ell:
/// a binary leaf holds the whole bracket `w + w2 + w1 w2`, a leaf with an ∞
/// digit the product alone, since the linear part has no quadratic coefficient.
///
/// Constant groups ([`Groups`]) are not walked: the phase sums the eq mass
/// of each template's groups and adds mass × the template's reduction
/// once.
///
/// Parallel over the own groups, cut into four runs a thread: each run
/// walks its groups on its own tables of `accs` ([`TritAcc`]), which the
/// layers reuse, while each active worker thread holds a temporary
/// [`LeafBuf`] for the duration of `trit_phase` and drops it on return so
/// it does not persist into `materialize` and `tail_rounds`. The runs'
/// tables merge by field addition, so the result is independent of the
/// thread schedule.
///
/// With a `step` (a stepped chain's, [`InverseStep`]), each own group's
/// task also takes that group's states one inverse round back into the
/// next layer's table beside its walk: the stepping rides the walk's tasks
/// instead of running as a parallel region between the layers. The
/// groups' rows must then be laid out one group after another
/// (`own[i].first = i·2^ell`, stride 1), as the step's states are.
pub(crate) fn trit_phase(bits: &[u64], eq_suf: &[F128], pl: &ByteTables, groups: &Groups, step: Option<InverseStep<'_>>, accs: &mut Vec<TritAcc>) -> Vec<F128> {
    let (nu, ell) = (groups.nu, groups.ell);
    let n3 = 3usize.pow(ell as u32);
    let hpre = 1usize << ell;
    let bsuf = 1usize << (nu - ell);
    // The pad row of each y and its binary leaf's reduction, once a
    // layer: every pad instance holds the one state, which is the first
    // template when any group is all pads, and the padded axis's top
    // instance — the table's last block, in either layout — otherwise. A
    // binary leaf whose row matches adds these; a key that is no pad only
    // caches one real row, so the sums are exact either way.
    let key: &[u64] = match groups.templates.first() {
        Some(t) => t,
        None => &bits[bits.len() - PACKED_BLOCK_WORDS..],
    };
    let pads: [PadLeaf; 5] = std::array::from_fn(|y| {
        let row: [u64; 5] = key[y * 5..y * 5 + 5].try_into().unwrap();
        PadLeaf { row, sum: reduce_row5(&chi_row(&row), pl.tables(), y * 5 * 8) }
    });

    debug_assert_eq!(groups.slots.len(), bsuf);
    // Each own group's share of the step: its states and its rows of the
    // next table, in the order of `groups.own`.
    let (rc, it, mut done) = match &step {
        Some(st) => (st.rc, Some(st.it), None),
        None => (0, None, None),
    };
    let mut shares: Vec<Option<Share<'_>>> = match step {
        Some(InverseStep { states, masks, next, done: d, .. }) => {
            assert!(groups.stride == 1 && groups.own.iter().enumerate().all(|(i, o)| o.first == i << ell), "a stepped table's groups lie one after another");
            assert_eq!(states.len(), groups.own.len() << ell, "one state a row");
            done = Some(d);
            states.chunks_mut(hpre).zip_eq(masks.chunks(hpre)).zip_eq(next.chunks_mut(hpre * PACKED_BLOCK_WORDS)).map(|((s, m), n)| Some((s, m, n))).collect()
        }
        None => groups.own.iter().map(|_| None).collect(),
    };
    // Four runs a thread, so a thread that falls behind is relieved of
    // its later runs, and one set of tables a run.
    let per = groups.own.len().div_ceil(4 * rayon::current_num_threads()).max(1);
    accs.resize_with(groups.own.len().div_ceil(per), TritAcc::default);
    groups.own.par_chunks(per).zip_eq(shares.par_chunks_mut(per)).zip_eq(accs.par_iter_mut()).for_each_init(
        || LeafBuf::new(n3),
        |buf, ((own, shares), s)| {
            s.shape(ell);
            for (&o, share) in own.iter().zip_eq(shares) {
                if let (Some((states, masks, next)), Some(it)) = (share.take(), it) {
                    InverseStep::group(rc, it, states, masks, next);
                }
                for v in s.vacc.iter_mut() {
                    *v = F128::ZERO;
                }
                for (y, pad) in pads.iter().enumerate() {
                    // Stage the row at its real width 5 -- the chi shifts
                    // wrap mod 5 INSIDE the leaf's index pattern, so no
                    // ghost duplicates are staged and every interior XOR
                    // of the walk combines 5 words instead of 7.
                    const W: usize = 5;
                    for hp in 0..hpre {
                        let src = groups.row(o, hp) * PACKED_BLOCK_WORDS + y * 5;
                        s.st[hp * W..hp * W + W].copy_from_slice(&bits[src..src + 5]);
                    }
                    // Collect active non-pad/non-zero leaves, then reduce
                    // word-by-word so only 8 × 4 KiB = 32 KiB of LUTs stay
                    // hot in L1D per pass (docs/sumcheck-kernels.md §7.1).
                    let mut ctx = WalkCtx { pad, vacc: &mut s.vacc, leaf_t: &mut buf.t, leaf_w: &mut buf.w, stride: n3, count: 0 };
                    walk_group(&mut ctx, &s.st[..hpre * W], ell, 0, true, &mut s.scratch);
                    let nleaves = ctx.count;
                    let lt = &buf.t[..nleaves];
                    let luts = pl.tables();
                    for k in 0..W {
                        let word_luts = &luts[y * 40 + k * 8..y * 40 + k * 8 + 8];
                        let ws = &buf.w[k * n3..k * n3 + nleaves];
                        for (&t, &w) in lt.iter().zip_eq(ws) {
                            s.vacc[t as usize] += reduce_word(w, word_luts, 0);
                        }
                    }
                }
                let e = eq_suf[o.suffix];
                morps_field::kernels::axpy(&mut s.acc3, e, &s.vacc);
            }
        },
    );
    let mut acc3 = vec![F128::ZERO; n3];
    for s in accs.iter() {
        for (a, b) in acc3.iter_mut().zip_eq(&s.acc3) {
            *a += *b;
        }
    }
    if let Some(d) = done {
        *d = true;
    }
    // The constant groups: one eq mass a template, its five rows'
    // reductions once (a pad template's off the memo).
    let mut mass = vec![F128::ZERO; groups.templates.len()];
    for (b, slot) in groups.slots.iter().enumerate() {
        if let Slot::Const(t) = *slot {
            mass[t as usize] += eq_suf[b];
        }
    }
    let mut sum = F128::ZERO;
    for (words, m) in groups.templates.iter().zip_eq(mass) {
        let mut p = F128::ZERO;
        for (y, pad) in pads.iter().enumerate() {
            let row: [u64; 5] = words[y * 5..y * 5 + 5].try_into().unwrap();
            p += if row == pad.row { pad.sum } else { reduce_row5(&chi_row(&row), pl.tables(), y * 5 * 8) };
        }
        sum += m * p;
    }
    if !groups.templates.is_empty() {
        // Binary index `bin`'s trit index: its base-2 digits read in base 3.
        for bin in 0..hpre {
            let t = (0..ell).filter(|k| (bin >> k) & 1 == 1).map(|k| 3usize.pow(k as u32)).sum::<usize>();
            acc3[t] += sum;
        }
    }
    acc3
}

/// **One run's tables for the trit phase** ([`trit_phase`]), kept in the
/// layers' [`ChiTable`]: its share of `T`, a group's leaf sums, the
/// group's staged rows (`st[hp·5 + k]`) and the walk's scratch a level,
/// halving.
#[derive(Default)]
pub(crate) struct TritAcc {
    acc3: Vec<F128>,
    vacc: Vec<F128>,
    st: Vec<u64>,
    scratch: Vec<Vec<u64>>,
}

impl TritAcc {
    /// Sized for `ell` trit digits, its share of `T` zero.
    fn shape(&mut self, ell: usize) {
        let (n3, hpre) = (3usize.pow(ell as u32), 1usize << ell);
        self.acc3.clear();
        self.acc3.resize(n3, F128::ZERO);
        self.vacc.resize(n3, F128::ZERO);
        self.st.resize(hpre * 5, 0);
        self.scratch.resize_with(ell, Vec::new);
        for (j, s) in self.scratch.iter_mut().enumerate() {
            s.resize((hpre >> (j + 1)) * 5, 0);
        }
    }
}

/// Per-worker SoA scratch holding one `y`-row's active non-pad/non-zero leaves
/// between the tree walk and word-split LUT reduction; freed when `trit_phase` returns.
struct LeafBuf {
    t: Vec<u32>,
    w: Vec<u64>,
}

impl LeafBuf {
    fn new(n3: usize) -> Self {
        Self { t: vec![0; n3], w: vec![0; 5 * n3] }
    }
}

/// Chunk size for `nitems` items of `item_ns` single-thread nanoseconds
/// each: [`morps_field::par::min_len`], so a region under a task's work runs
/// as one chunk on the calling thread.
pub(crate) fn par_chunk(nitems: usize, item_ns: usize) -> usize {
    morps_field::par::min_len(nitems, nitems.saturating_mul(item_ns))
}

/// Group-walk context: everything invariant across the recursion, so the
/// recursive frame stays small.
struct WalkCtx<'a> {
    vacc: &'a mut [F128],
    pad: &'a PadLeaf,
    leaf_t: &'a mut [u32],
    leaf_w: &'a mut [u64],
    stride: usize,
    count: usize,
}

/// A y-row's pad state and its binary leaf's reduction ([`trit_phase`]).
struct PadLeaf {
    row: [u64; 5],
    sum: F128,
}

// chi's shifted views wrap mod 5 here, in the index pattern: the product
// w(x+1) & w(x+2), and the whole bracket w(x) ^ w(x+2) ^ w(x+1) & w(x+2).
#[inline(always)]
fn prod_row(s: &[u64]) -> [u64; 5] {
    [s[1] & s[2], s[2] & s[3], s[3] & s[4], s[4] & s[0], s[0] & s[1]]
}

#[inline(always)]
fn chi_row(s: &[u64]) -> [u64; 5] {
    let p = prod_row(s);
    [s[0] ^ s[2] ^ p[0], s[1] ^ s[3] ^ p[1], s[2] ^ s[4] ^ p[2], s[3] ^ s[0] ^ p[3], s[4] ^ s[1] ^ p[4]]
}

#[inline(always)]
fn leaf(ctx: &mut WalkCtx, s: &[u64], t: usize, binary: bool) {
    // A zero ∞ leaf adds the LUTs' empty subset sums: zero. They are
    // common: every pad instance holds the same state, so an ∞ leaf over
    // pads only is an XOR of equal rows.
    if !binary && (s[0] | s[1] | s[2] | s[3] | s[4]) == 0 {
        return;
    }
    // A pad row's binary leaf: the layer's one value, reduced once.
    let r = &ctx.pad.row;
    if binary && ((s[0] ^ r[0]) | (s[1] ^ r[1]) | (s[2] ^ r[2]) | (s[3] ^ r[3]) | (s[4] ^ r[4])) == 0 {
        ctx.vacc[t] += ctx.pad.sum;
        return;
    }
    let row = if binary { chi_row(s) } else { prod_row(s) };
    let idx = ctx.count;
    ctx.leaf_t[idx] = t as u32;
    for (k, &w) in row.iter().enumerate() {
        ctx.leaf_w[k * ctx.stride + idx] = w;
    }
    ctx.count = idx + 1;
}

/// Recursive tree walk over one staged group strip; the last two levels
/// are unrolled (9 leaves per call). `strip` holds rows of `w` words;
/// children 0/1 are the halves, the ∞ child their XOR (per-level scratch).
fn walk_group(ctx: &mut WalkCtx, strip: &[u64], levels: usize, t: usize, binary: bool, scratch: &mut [Vec<u64>]) {
    if levels == 2 {
        // rows r0..r3; leaf index = 9t + 3*d1 + d2 with d1 over row
        // pairs {(r0,r1), (r2,r3), (r0^r2, r1^r3)} and d2 over
        // {u, v, u^v} inside the pair.
        let w = 5usize;
        debug_assert_eq!(strip.len(), 4 * w);
        let (r0, rest) = strip.split_at(w);
        let (r1, rest) = rest.split_at(w);
        let (r2, r3) = rest.split_at(w);
        let mut c0 = [0u64; 5];
        let mut c1 = [0u64; 5];
        let mut sx = [0u64; 5];
        for i in 0..w {
            c0[i] = r0[i] ^ r2[i];
            c1[i] = r1[i] ^ r3[i];
        }
        let t9 = 9 * t;
        leaf(ctx, r0, t9, binary);
        leaf(ctx, r1, t9 + 1, binary);
        for i in 0..w {
            sx[i] = r0[i] ^ r1[i];
        }
        leaf(ctx, &sx[..w], t9 + 2, false);
        leaf(ctx, r2, t9 + 3, binary);
        leaf(ctx, r3, t9 + 4, binary);
        for i in 0..w {
            sx[i] = r2[i] ^ r3[i];
        }
        leaf(ctx, &sx[..w], t9 + 5, false);
        leaf(ctx, &c0[..w], t9 + 6, false);
        leaf(ctx, &c1[..w], t9 + 7, false);
        for i in 0..w {
            sx[i] = c0[i] ^ c1[i];
        }
        leaf(ctx, &sx[..w], t9 + 8, false);
        return;
    }
    if levels == 0 {
        leaf(ctx, strip, t, binary);
        return;
    }
    let half = strip.len() / 2;
    let (cur, rest) = scratch.split_at_mut(1);
    walk_group(ctx, &strip[..half], levels - 1, 3 * t, binary, rest);
    walk_group(ctx, &strip[half..], levels - 1, 3 * t + 1, binary, rest);
    let sx = &mut cur[0][..half];
    for i in 0..half {
        sx[i] = strip[i] ^ strip[half + i];
    }
    let sx = &cur[0][..half];
    // The ∞ child of two equal strips (all-pad subtrees: 56–62% of the
    // fixed-point levels' instances are pads, all one state) is zero,
    // and so is every leaf under it (see `leaf`).
    if sx.iter().all(|&w| w == 0) {
        return;
    }
    walk_group(ctx, sx, levels - 1, 3 * t + 2, false, rest);
}
