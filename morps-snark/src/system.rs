//! **The system protocol** (`docs/zk-pads.md` §5): a level's compiled
//! verifier system, one batched sum
//! `Σ_{j ∈ {0,1}^{n_g}} (U·p)_j · (A·u)_j · (B·u)_j = 0`, `u = (p ‖ x ‖ m ‖ z ‖ d)`,
//! proved by two padded sum-recovery sumchecks: phase one ([`GateRound`]s)
//! down to the clear landing ([`SystemLanding`]), then phase two
//! ([`RoundPair`]s) over `u`'s index, ending in the stacked matrix as a
//! deferred leaf and `y_hid` sent padded ([`Scalar`]) (§5.1–§5.4). The
//! verifier runs both chains on the padded truths ([`Source::padded_message`],
//! §5.5) and hands the hidden half on ([`Landed::hidden`],
//! [`ULayout::hidden_tensors`]); [`morps_core::relate::relate`] states its two
//! checks as relations.
//!
//! The caller supplies the compiled system (`docs/zk-pads.md` §4): the stacked
//! matrix ([`Stack`]), `u`'s layout ([`ULayout`]) and, to the verifier, the
//! matrix's extension and `p`, `x` ([`Terminal`]). The system begins at phase
//! one's claim `0`: it neither squeezes `λ` nor computes `p`.

use morps_cart::{Builder, CartFile, NodeId, content_hash_of};
use morps_field::{ZipEq, eq_table};

use morps_core::channel::{Count, Prover, RoundPair, Shape, Sink, Tag, Verifier};
use morps_core::error::VerifyError;
use morps_core::kernels::{Summand, round_pass, round_sums};
use morps_core::leaf::{CoeffMle, SentMle};
use morps_core::mle::{eq_at, fold_top, product};
use morps_core::sym::{Arith, Claim, Domain, Leaf, Sinks, Source, one_output};
use morps_core::{F128, message};
use morps_field::kernels::Acc256;
use morps_sumcheck::hadamard::GateRound;
use morps_sumcheck::linrows::Scalar;
use morps_sumcheck::matrix::{FoldMatrixProver, WeightedRows};

pub mod compile;
// -------------------------------------------- the compiled verifier system

/// The compiled verifier system's stacked matrix `[U;A;B]`
/// (`docs/zk-pads.md` §4.4): a level's matrix, named by its content hash.
pub const LEVEL_SYSTEM: &str = "level.system";

/// **`[U;A;B]` as a CART file**: one matrix named [`LEVEL_SYSTEM`], rows
/// `("gate", n_g), ("block", 2)` (block 0 the low bits: `U`'s gate `j` at
/// row `j`, `A`'s at `2^{n_g} + j`, `B`'s at `2^{n_g + 1} + j`, the fourth
/// block empty), columns `("u", n_y)`, `u`'s index ([`ULayout`]), its
/// sparse field constants one `Csr` body, which `body` writes: the file a
/// [`Stack`] is read from ([`system_of`]).
pub fn system_file(n_g: usize, n_y: usize, body: impl FnOnce(&mut Builder) -> NodeId) -> Result<Vec<u8>, String> {
    let err = |e: morps_cart::Error| e.to_string();
    let mut b = Builder::new();
    let rows = b.space("system.rows", &[("gate", n_g as u32), ("block", 2)]).map_err(err)?;
    let cols = b.space("system.cols", &[("u", n_y as u32)]).map_err(err)?;
    let body = body(&mut b);
    b.matrix(LEVEL_SYSTEM, rows, cols, &[], body).map_err(err)?;
    Ok(b.build())
}

/// **`m`'s CART file**, its rows written again ([`system_file`]): what a
/// level's files carry, a setup's stack holding no copy of the file it
/// was read from.
///
/// # Errors
///
/// If the matrix does not build.
pub fn system_artifact(m: &Stack) -> Result<Vec<u8>, String> {
    let by_row: Vec<Vec<(u32, F128)>> = (0..3 << m.n_g).map(|r| m.rows.row(r).collect()).collect();
    system_file(m.n_g, m.rows.nu_cols(), |b| b.csr(m.n_g as u32 + 2, &by_row))
}

/// **`level.system` read from its CART file** (`file`, [`system_file`]'s):
/// the stack and the matrix's id in it, whose content hash a store holds.
///
/// # Errors
///
/// If the file holds no `level.system` ([`SystemFileError::Shape`]), its
/// matrix does not resolve ([`SystemFileError::Cart`]), or its entries are
/// not a stack's ([`SystemFileError::Shape`]).
pub fn system_of(file: &CartFile) -> Result<(Stack, u32), SystemFileError> {
    let shape = |s: &str| SystemFileError::Shape(s.to_string());
    let a = file.artifact();
    let id = a.matrix_by_name(LEVEL_SYSTEM).ok_or_else(|| shape("the file holds no level.system"))?;
    let m = a.matrix(id).map_err(SystemFileError::Cart)?;
    let (rows, cols) = (m.local_rows(), m.local_cols());
    let (n_y, n_g) = (cols.trailing_zeros() as usize, (rows.trailing_zeros() as usize).checked_sub(2).ok_or_else(|| shape("level.system: too few rows"))?);
    let csr = m.csr().ok_or_else(|| shape("level.system: not a Csr body"))?;
    Ok((Stack::from_csr(n_g, n_y, csr).map_err(SystemFileError::Shape)?, id))
}

/// Why [`system_of`], or a reader of a level's other matrices
/// (`morps_snark::recursion::cart::views_of`), refuses a file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SystemFileError {
    /// The file, or its matrix, does not parse.
    Cart(morps_cart::Error),
    /// The file holds no such matrix, or its entries are not the reader's.
    Shape(String),
}

impl std::fmt::Display for SystemFileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cart(e) => e.fmt(f),
            Self::Shape(s) => f.write_str(s),
        }
    }
}

/// The content hash of [`system_artifact`]'s matrix: what the
/// `level.matrix_mle` call on `level.system` declares.
///
/// # Errors
///
/// If the matrix does not build or parse.
pub fn system_hash(m: &Stack) -> Result<[u8; 32], String> {
    content_hash_of(&system_artifact(m)?, LEVEL_SYSTEM).map_err(|e| e.to_string())
}

// -------------------------------------------- the terminal weight's maps

#[cfg(test)]
mod tests;

message!(
    /// The system protocol's landing `[q, a, b]` (`docs/zk-pads.md` §5.2):
    /// `q = (U·p)~(r_x)`, `a = (A·u)~(r_x)`, `b = (B·u)~(r_x)`, sent in the
    /// clear (`a`, `b` uniform through the free cells, `q` public).
    SystemLanding, Tag::SystemLanding, { q, a, b }
);

/// Phase one's shape: `n_g` rounds (the variable count), then the landing.
pub const PHASE_ONE: Shape = Shape::new(&[(Tag::GateRound, Count::Var), (Tag::SystemLanding, Count::Fixed(1))]);

/// Phase two's shape: `n_y` rounds (the variable count), then `y_hid`.
pub const PHASE_TWO: Shape = Shape::new(&[(Tag::RoundPair, Count::Var), (Tag::Scalar, Count::Fixed(1))]);

// ------------------------------------------------------------ the layout

/// Why [`ULayout::new`] refuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ULayoutError {
    /// `n_g = 0`: no room for the free gates.
    NoGates,
    /// `n_pads` pads overflow the `x` box of `2^l_x`.
    PadsOverflow {
        /// The pads.
        n_pads: usize,
        /// The box's `log₂`.
        l_x: usize,
    },
}

impl std::fmt::Display for ULayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoGates => write!(f, "system layout: n_g = 0 leaves no room for the free gates"),
            Self::PadsOverflow { n_pads, l_x } => write!(f, "system layout: {n_pads} pads overflow the x box of 2^{l_x}"),
        }
    }
}

/// What a run of `u`'s hidden half holds (`docs/zk-pads.md` §2.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunOf {
    /// The IOP pads `m_first ..`, in transcript order: one run of their
    /// dyadic cover.
    Pads {
        /// The pad index of the run's first cell.
        first: usize,
    },
    /// The committed block's cells `0 ..` (its aligned run).
    Block,
    /// The two free cells `d_A`, `d_B`, in that order.
    Free,
}

/// One aligned run of `u_hid`: `2^log_len` cells at `at`, a multiple of its
/// size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    /// What it holds.
    pub of: RunOf,
    /// `log₂` of its length.
    pub log_len: usize,
    /// Its offset in the hidden half.
    pub at: usize,
}

/// `u`'s layout (`docs/zk-pads.md` §2.3, §4.6), the part the system
/// protocol reads: the top of `u`'s `n_y` index bits selects the public
/// half (`0`: `p` at offset `0`, `x` at `2^L`, `L = max(l_p, l_x)`, the rest
/// zero) or the hidden half (`1`: the [`Run`]s in descending size, each at
/// an offset aligned to its size). A minimal version of the compile step's
/// record: no primitive layout, no system run (the level places those).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ULayout {
    /// `log₂` of the gate box.
    pub n_g: usize,
    /// `log₂` of `u`'s index box.
    pub n_y: usize,
    /// `log₂` of the `p` block's box.
    pub l_p: usize,
    /// `log₂` of the `x` block's box.
    pub l_x: usize,
    /// The IOP pads (`x`'s length).
    pub n_pads: usize,
    /// The hidden half's runs, in offset order.
    pub runs: Vec<Run>,
}

/// **Blocks of `2^log_len` packed from `start`** in descending size, ties
/// in the order given (a stable sort), each at an offset aligned to its
/// size: each block's offset, in the order given, and the offset past the
/// last. From an aligned `start` no block wastes a cell to align.
pub fn pack_descending(start: usize, log_lens: &[usize]) -> (Vec<usize>, usize) {
    let mut order: Vec<usize> = (0..log_lens.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(log_lens[i]));
    let mut offsets = vec![0; log_lens.len()];
    let mut at = start;
    for i in order {
        at = at.next_multiple_of(1 << log_lens[i]);
        offsets[i] = at;
        at += 1 << log_lens[i];
    }
    (offsets, at)
}

impl ULayout {
    /// The landing's slots: its three claimed values (`docs/zk-pads.md` §5.7).
    pub const LANDING: usize = 3;

    /// The layout of a system with `2^n_g` gates, a `p` block of `2^l_p`,
    /// `n_pads ≤ 2^l_x` padded IOP elements and a committed block of
    /// `2^log_block` cells (none at `None`). `n_y` is the least that holds
    /// both halves.
    ///
    /// # Errors
    ///
    /// [`ULayoutError`]: `n_g` zero (the free gates need two rows) or the
    /// pads overflowing the `x` box.
    pub fn new(n_g: usize, l_p: usize, l_x: usize, n_pads: usize, log_block: Option<usize>) -> Result<Self, ULayoutError> {
        if n_g == 0 {
            return Err(ULayoutError::NoGates);
        }
        if n_pads > 1usize << l_x {
            return Err(ULayoutError::PadsOverflow { n_pads, l_x });
        }
        // The dyadic cover of the pads' count rounded up to the multiple of a
        // power of two that is cheapest at 48 cells a run and leaves `n_y` as
        // it is (the cells past the pads committed zeros no gate reads, §2.3),
        // largest first, then the block, then the free cells; a stable sort
        // keeps that order between equal sizes.
        let half = |pads: usize| morps_core::mle::log2_ceil(pads + log_block.map_or(0, |b| 1 << b) + 2).max(l_p.max(l_x) + 1);
        let rounded = (0..=l_x).map(|g| n_pads.div_ceil(1 << g) << g).filter(|&c| half(c) == half(n_pads));
        let cover = rounded.min_by_key(|c| 48 * c.count_ones() as usize + c - n_pads).unwrap_or(n_pads);
        let mut runs = Vec::new();
        let mut first = 0;
        for k in (0..usize::BITS as usize).rev() {
            if cover >> k & 1 == 1 {
                runs.push(Run { of: RunOf::Pads { first }, log_len: k, at: 0 });
                first += 1 << k;
            }
        }
        if let Some(b) = log_block {
            runs.push(Run { of: RunOf::Block, log_len: b, at: 0 });
        }
        runs.push(Run { of: RunOf::Free, log_len: 1, at: 0 });
        let (offsets, at) = pack_descending(0, &runs.iter().map(|r| r.log_len).collect::<Vec<_>>());
        runs.iter_mut().zip_eq(offsets).for_each(|(r, o)| r.at = o);
        runs.sort_by_key(|r| r.at);
        let hidden = morps_core::mle::log2_ceil(at);
        let n_y = (l_p.max(l_x) + 2).max(hidden + 1);
        Ok(Self { n_g, n_y, l_p, l_x, n_pads, runs })
    }

    /// `L = max(l_p, l_x)`: the public half's two boxes are each `2^L`.
    fn l_pub(&self) -> usize {
        self.l_p.max(self.l_x)
    }

    /// Entries in each half, `2^{n_y − 1}`.
    pub fn half(&self) -> usize {
        1 << (self.n_y - 1)
    }

    /// The column of padded IOP element `t` as sent, `x_t`.
    pub fn col_x(&self, t: usize) -> usize {
        assert!(t < self.n_pads, "system layout: element {t} past the x block");
        (1 << self.l_pub()) + t
    }

    fn run(&self, of: impl Fn(&RunOf) -> bool) -> Option<&Run> {
        self.runs.iter().find(|r| of(&r.of))
    }

    /// The run holding IOP pad `m_t`, and `t`'s offset in it.
    pub fn run_of_pad(&self, t: usize) -> Option<(&Run, usize)> {
        self.runs.iter().find_map(|r| match r.of {
            RunOf::Pads { first } if (first..first + (1 << r.log_len)).contains(&t) => Some((r, t - first)),
            _ => None,
        })
    }

    /// The column of IOP pad `m_t`.
    pub fn col_m(&self, t: usize) -> usize {
        let (r, k) = self.run_of_pad(t).unwrap_or_else(|| panic!("system layout: pad {t} past the pads"));
        self.half() + r.at + k
    }

    /// The column of block cell `z_k`.
    pub fn col_z(&self, k: usize) -> usize {
        let r = self.run(|o| *o == RunOf::Block).expect("system layout: no committed block");
        assert!(k < 1 << r.log_len, "system layout: block cell {k} past the block's run");
        self.half() + r.at + k
    }

    /// The column of free cell `d_A` (`0`) or `d_B` (`1`).
    pub fn col_d(&self, which: usize) -> usize {
        assert!(which < 2, "system layout: two free cells");
        let r = self.run(|o| *o == RunOf::Free).expect("system layout: the free run");
        self.half() + r.at + which
    }

    /// The system's own sent elements, from its first slot: `3n_g` round
    /// coefficients, the landing's three, `2n_y` round coefficients and
    /// `y_hid` (`docs/zk-pads.md` §5.7).
    pub fn slots(&self) -> usize {
        3 * self.n_g + Self::LANDING + 2 * self.n_y + 1
    }

    /// The landing's slots, from the system's first: claimed and unpadded.
    pub fn landing_slots(&self) -> std::ops::Range<usize> {
        3 * self.n_g..3 * self.n_g + Self::LANDING
    }

    /// The system pads, `3n_g + 2n_y + 1`: every slot but the landing's.
    pub fn system_pads(&self) -> usize {
        self.slots() - Self::LANDING
    }

    /// `u` as the prover holds it: `p`, `x` (the IOP's elements as sent),
    /// the IOP pads `m`, the block `z` (up to its run) and the free cells.
    ///
    /// # Panics
    ///
    /// On a vector longer than its box, or a block given to a layout with
    /// none.
    pub fn u(&self, p: &[F128], x: &[F128], m: &[F128], z: &[F128], d: [F128; 2]) -> Vec<F128> {
        assert!(p.len() <= 1 << self.l_p, "system layout: p overflows its box");
        assert_eq!(x.len(), self.n_pads, "system layout: one sent element a pad");
        assert_eq!(m.len(), self.n_pads, "system layout: one pad an element");
        let mut u = vec![F128::ZERO; 1 << self.n_y];
        u[..p.len()].copy_from_slice(p);
        let at = 1 << self.l_pub();
        u[at..at + x.len()].copy_from_slice(x);
        for (t, &v) in m.iter().enumerate() {
            u[self.col_m(t)] = v;
        }
        for (k, &v) in z.iter().enumerate() {
            u[self.col_z(k)] = v;
        }
        u[self.col_d(0)] = d[0];
        u[self.col_d(1)] = d[1];
        u
    }

    /// `ũ_pub(r′)` from `p̃(r′_{<l_p})` and `x̃(r′_{<l_x})`, `r′` the
    /// `n_y − 1` low coordinates of phase two's point (`docs/zk-pads.md`
    /// §2.3): coordinate `L` selects the box, the coordinates of a box past
    /// its block and those above `L` read zero.
    pub fn u_pub<V: Arith>(&self, r: &[V], p_at: &V, x_at: &V) -> V {
        assert_eq!(r.len(), self.n_y - 1, "system layout: ũ_pub reads n_y − 1 coordinates");
        let l = self.l_pub();
        let zero_from = |from: usize, to: usize| product(r[from..to].iter().map(|c| V::one().add(c)));
        let sel = &r[l];
        let p_part = V::one().add(sel).mul(&zero_from(self.l_p, l).mul(p_at));
        let x_part = sel.mul(&zero_from(self.l_x, l).mul(x_at));
        let above = zero_from(l + 1, r.len());
        above.mul(&p_part.add(&x_part))
    }

    /// The hidden half's evaluation at `r′` as one field tensor a run
    /// (`docs/zk-pads.md` §5.6, constraint 4): run `i` contributes
    /// `eq(r′_{≥k}, at >> k) · Σ_c eq(r′_{<k}, c)·cell(at + c)`, `k` its
    /// `log_len`, so `ũ_hid(r′)` is the sum over the runs. The coefficient is
    /// public arithmetic (`n_y − 1 − k` products); the tensor is the PCS's
    /// `FieldTensor` over the run's committed cells.
    pub fn hidden_tensors<V: Arith>(&self, r: &[V]) -> Vec<HiddenTensor<V>> {
        assert_eq!(r.len(), self.n_y - 1, "system layout: ũ_hid reads n_y − 1 coordinates");
        self.runs
            .iter()
            .map(|run| {
                let k = run.log_len;
                HiddenTensor { run: *run, coeff: eq_at(&r[k..], (run.at >> k) as u64), point: r[..k].to_vec() }
            })
            .collect()
    }
}

/// One run's share of the hidden half's claim ([`ULayout::hidden_tensors`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HiddenTensor<V> {
    /// The run.
    pub run: Run,
    /// `eq(r′_{≥k}, at >> k)`.
    pub coeff: V,
    /// `r′_{<k}`, LSB-first over the run's cells.
    pub point: Vec<V>,
}

// ------------------------------------------------------------ the matrix

/// `[U;A;B]`: the three blocks stacked under a two-bit selector, block `k`
/// in rows `k·2^{n_g} + j` (the fourth empty), `2^{n_g + 2} × 2^{n_y}`
/// (`docs/zk-pads.md` §4.4, the CART matrix `level.system`). The gates in
/// order, then the free gates `j_A` (`A = e_{d_A}`) and `j_B`
/// (`B = e_{d_B}`), then empty rows.
///
/// The data the system protocol reads: the stacked rows as one
/// [`WeightedRows`], and how many of each block's are live. The compile
/// step builds it, and it is the matrix the `level.matrix_mle` leaf on
/// `level.system` evaluates ([`morps_sumcheck::accumulate::MatrixMleLeaf`]
/// over [`Self::matrix`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stack {
    n_g: usize,
    /// Each block's live rows, the free pair last.
    live: usize,
    rows: WeightedRows,
}

impl Stack {
    /// `log₂` of its gate box.
    pub fn n_g(&self) -> usize {
        self.n_g
    }

    /// **The stack a CART file holds** ([`system_of`]): `n_g`, `n_y` and
    /// its `Csr` body, row `block·2^{n_g} + gate`
    /// ([`WeightedRows::from_csr`]). The live rows run through `B`'s last
    /// nonempty row, its free gate `j_B`.
    ///
    /// # Errors
    ///
    /// As [`WeightedRows::from_csr`], an entry past the three blocks, or no
    /// free gate.
    fn from_csr(n_g: usize, n_y: usize, csr: &morps_cart::Csr<'_>) -> Result<Self, String> {
        let rows = WeightedRows::from_csr(n_g + 2, n_y, csr).map_err(|e| format!("system stack: {e}"))?;
        if rows.nonempty().any(|r| r >> n_g > 2) {
            return Err("system stack: an entry past its three blocks".into());
        }
        let gate = |r: usize| r & ((1 << n_g) - 1);
        let live = rows.nonempty().filter(|&r| r >> n_g == 2).last().map_or(0, |r| gate(r) + 1);
        if live < 2 || rows.nonempty().any(|r| gate(r) >= live) {
            return Err("system stack: no free gate closes the live rows".into());
        }
        Ok(Self { n_g, live, rows })
    }

    /// `log₂` of the gate box and of `u`'s.
    pub fn dims(&self) -> (usize, usize) {
        (self.n_g, self.rows.nu_cols())
    }

    /// The stacked matrix.
    pub fn matrix(&self) -> &WeightedRows {
        &self.rows
    }

    /// Block `k`'s live rows in the stacked row space.
    fn block(&self, k: usize) -> std::ops::Range<usize> {
        k << self.n_g..(k << self.n_g) + self.live
    }

    /// The free gates `[j_A, j_B]`.
    #[cfg(test)]
    pub fn free_gates(&self) -> [usize; 2] {
        [self.live - 2, self.live - 1]
    }

    /// Nonzeros of each block, `[U, A, B]`.
    pub fn nonzeros(&self) -> [usize; 3] {
        [0, 1, 2].map(|k| self.block(k).map(|r| self.rows.span(r).len()).sum())
    }

    /// Block `k` applied to `u`, over the gate box: `(U·p)`, `(A·u)`,
    /// `(B·u)` for `k = 0, 1, 2`.
    pub fn apply_block(&self, k: usize, u: &[F128]) -> Vec<F128> {
        assert_eq!(u.len(), 1 << self.rows.nu_cols(), "system stack: u over 2^n_y");
        let mut out = vec![F128::ZERO; 1 << self.n_g];
        for (o, r) in out[..self.live].iter_mut().zip_eq(self.block(k)) {
            *o = self.rows.row_dot(r, u);
        }
        out
    }

    /// `Σ_j (U·p)_j·(A·u)_j·(B·u)_j`: the system's sum, zero on a satisfied
    /// one.
    pub fn gate_sum(&self, u: &[F128]) -> F128 {
        let [p, a, b] = [0, 1, 2].map(|k| self.apply_block(k, u));
        p.iter().zip_eq(&a).zip_eq(&b).fold(F128::ZERO, |s, ((x, y), z)| s + *x * *y * *z)
    }

    /// `M_g(y) = Σ_k w_k · Σ_j ex_j · M_k(j, y)`: phase two's weight over
    /// `u`'s index, `ex` the eq table at `r_x`, `w` the selector weights.
    fn weight(&self, ex: &[F128], w: [F128; 3]) -> Vec<F128> {
        let mut out = vec![F128::ZERO; 1 << self.rows.nu_cols()];
        for (k, &wk) in w.iter().enumerate() {
            for (r, &e) in self.block(k).zip_eq(&ex[..self.live]) {
                self.rows.add_row(r, wk * e, &mut out);
            }
        }
        out
    }
}

// ------------------------------------------------------------ the leaves

// ------------------------------------------------------------ the prover

/// The selector weights `eq((g₀, g₁), k)` for `k = 0, 1, 2`:
/// `1 + g₀ + g₁ + g₀g₁`, `g₀ + g₀g₁` and `g₁ + g₀g₁`, one product.
fn selector<V: Arith>([g0, g1]: &[V; 2]) -> [V; 3] {
    let g01 = g0.mul(g1);
    let (a, b) = (g0.add(&g01), g1.add(&g01));
    [V::one().add(g0).add(&b), a, b]
}

/// Run the system protocol over `u` on `stack` (`docs/zk-pads.md` §5).
/// The prover is textbook: padding is its sink's ([`morps_core::sym::Padding`]
/// in a padded run, [`morps_core::sym::Plain`] in the clear mode).
/// It reaches the verifier's [`Landed`], at the field.
pub fn prove<S: Sinks>(pr: &mut Prover<S>, stack: &Stack, layout: &ULayout, u: &[F128]) -> Landed<F128> {
    let tables = [0, 1, 2].map(|k| stack.apply_block(k, u));
    let (r_x, landing) = phase_one(pr, layout, tables);
    phase_two(pr, stack, layout, u, r_x, landing)
}

/// Phase one over the three gate tables, from claim `0`, and the landing.
fn phase_one<S: Sinks>(pr: &mut Prover<S>, layout: &ULayout, mut t: [Vec<F128>; 3]) -> (Vec<F128>, [F128; 3]) {
    let n_g = layout.n_g;
    pr.run_phase(PHASE_ONE, n_g, |ph| {
        let (rs, sigma) = ph.sum_rounds::<GateRound>("system: phase one", n_g, F128::ZERO, |_, prev, _| {
            let [k0, k1, k2, k3] = match prev {
                None => round_sums(t[0].len(), t.each_ref().map(Vec::as_slice), &Cubic),
                Some(r) => round_pass(t[0].len(), t.each_mut(), r, &Cubic),
            };
            (GateRound::new([k0, k2, k3]), Some(k1))
        });
        let r = *rs.last().expect("system: n_g ≥ 1");
        t.iter_mut().for_each(|x| fold_top(x, r));
        let landing = [t[0][0], t[1][0], t[2][0]];
        morps_core::honest_assert_eq!(landing[0] * landing[1] * landing[2], sigma, "system: phase one's terminal");
        ph.clear_message(SystemLanding::new(landing));
        (rs.into_point_top_first(), landing)
    })
}

/// `g`, phase two over `M_g·u` and `y_hid`.
fn phase_two<S: Sinks>(pr: &mut Prover<S>, stack: &Stack, layout: &ULayout, u: &[F128], r_x: Vec<F128>, landing: [F128; 3]) -> Landed<F128> {
    let n_y = layout.n_y;
    let g = [pr.challenge(), pr.challenge()];
    let w = selector(&g);
    let mut m = stack.weight(&eq_table(&r_x), w);
    let claim = w[0] * landing[0] + w[1] * landing[1] + w[2] * landing[2];
    pr.run_phase(PHASE_TWO, n_y, |ph| {
        let mut uu = u.to_vec();
        let (rs, sigma) = ph.sum_rounds::<RoundPair>("system: phase two", n_y, claim, |_, prev, _| {
            let [k0, k1, k2] = match prev {
                None => round_sums(m.len(), [&m, &uu], &Quadratic),
                Some(r) => round_pass(m.len(), [&mut m, &mut uu], r, &Quadratic),
            };
            (RoundPair::new([k0, k2]), Some(k1))
        });
        let r = *rs.last().expect("system: n_y ≥ 1");
        fold_top(&mut m, r);
        fold_top(&mut uu, r);
        morps_core::honest_assert_eq!(m[0] * uu[0], sigma, "system: phase two's terminal");
        let r_y = rs.into_point_top_first();
        let point = r_y[..n_y - 1].to_vec();
        let mut hid = u[layout.half()..].to_vec();
        debug_assert_eq!(hid.len(), 1 << point.len(), "system: u's hidden half is the box of r′");
        point.iter().for_each(|&c| morps_core::mle::fold_low_in_place(&mut hid, c));
        let y_hid = hid[0];
        ph.message(Scalar::new([y_hid]));
        Landed { r_x, g, r_y, landing, matrix: m[0], hidden: Claim { point, eval: y_hid } }
    })
}

/// One degree-3 round of `Σ_j t₀(X, j)·t₁(X, j)·t₂(X, j)` in the top
/// remaining variable `X`: its four coefficients, ascending. With each
/// table `t(X) = t(0) + X·δ`, a pair's three reduced products are
/// `b₀c₀`, `δ_b·δ_c` and the cross term `b₀δ_c + δ_b·c₀` (Karatsuba), the
/// six products by `a₀`, `δ_a` accumulated unreduced.
struct Cubic;

impl Summand<3, 4> for Cubic {
    fn add(&self, _: usize, lo: [&[F128]; 3], hi: [&[F128]; 3], acc: &mut [Acc256; 4]) {
        let n = lo[0].len();
        let ([a0, b0, c0], [a1, b1, c1]) = (lo.map(|t| &t[..n]), hi.map(|t| &t[..n]));
        for j in 0..n {
            let (da, db, dc) = (a0[j] + a1[j], b0[j] + b1[j], c0[j] + c1[j]);
            let (x, y) = (b0[j] * c0[j], db * dc);
            let z = (b0[j] + db) * (c0[j] + dc) + x + y;
            acc[0].mac(a0[j], x);
            acc[1].mac(da, x);
            acc[1].mac(a0[j], z);
            acc[2].mac(a0[j], y);
            acc[2].mac(da, z);
            acc[3].mac(da, y);
        }
    }
}

/// One degree-2 round of `Σ_y m(X, y)·u(X, y)`: its three coefficients,
/// accumulated unreduced.
struct Quadratic;

impl Summand<2, 3> for Quadratic {
    fn add(&self, _: usize, lo: [&[F128]; 2], hi: [&[F128]; 2], acc: &mut [Acc256; 3]) {
        let n = lo[0].len();
        let ([m0, u0], [m1, u1]) = (lo.map(|t| &t[..n]), hi.map(|t| &t[..n]));
        for j in 0..n {
            let (dm, du) = (m0[j] + m1[j], u0[j] + u1[j]);
            acc[0].mac(m0[j], u0[j]);
            acc[1].mac(m0[j], du);
            acc[1].mac(dm, u0[j]);
            acc[2].mac(dm, du);
        }
    }
}

// ------------------------------------------------------------ the verifier

/// What the system's terminal reads besides the stream (`docs/zk-pads.md`
/// §3.2 step 10): the stacked matrix's extension (`level.matrix_mle` on
/// `level.system`, inputs `r_x ‖ g ‖ r_y`), and the public half's two
/// vectors, `p` (the `p` program's output) and `x` (the IOP's padded
/// elements as sent), which the terminal reads through the pure leaves
/// [`CoeffMle`] and [`SentMle`] at its block's low coordinates of `r′`.
#[derive(Clone, Copy)]
pub struct Terminal<'a, V> {
    /// `[U;A;B]~(rows, cols)`.
    pub system: &'a dyn Leaf,
    /// `p`, as laid out.
    pub p: &'a [V],
    /// `x`, by compact index.
    pub x: &'a [V],
}

/// What the system's verifier hands on, and its prover reaches at the
/// field: the points, the landing, the deferred evaluation
/// (`[U;A;B]~((r_x, g), r_y)`) and the hidden half's claim. The
/// verifier emitted its two round chains as checks (`K₁`, `K₂`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use = "the system's landing and deferred claims: discharge them or hand them on"]
pub struct Landed<V> {
    /// Phase one's point, LSB-first.
    pub r_x: Vec<V>,
    /// The selector point, two squeezed coordinates.
    pub g: [V; 2],
    /// Phase two's point, LSB-first.
    pub r_y: Vec<V>,
    /// `[q, a, b]` as read.
    pub landing: [V; 3],
    /// The `level.matrix_mle` output: never sent, never absorbed
    /// (`docs/transcript.md` rule 3).
    pub matrix: V,
    /// `ũ_hid(r′) = y_hid + h_y`: the point `r′` and the truth of `y_hid`,
    /// for the opening as field tensors over the runs
    /// ([`ULayout::hidden_tensors`]) plus `h_y` at coefficient one, equal to
    /// `y_hid` as sent.
    pub hidden: Claim<V>,
}

/// Verify the system protocol (`docs/zk-pads.md` §5) in the domain `v`
/// names: read phase one's padded rounds and the clear landing, emit
/// `K₁`; squeeze `g`; read phase two's padded rounds and `y_hid`, call the
/// three leaves, emit `K₂`. Returns what the opening and the accumulation
/// take ([`Landed`]).
///
/// # Errors
///
/// A short stream, a leaf's refusal, or (at a deciding domain) `K₁` or
/// `K₂` failing, at `system: phase one` or `system: phase two`.
pub fn verify<D: Domain>(v: &mut Verifier<'_, D>, layout: &ULayout, leaves: &Terminal<'_, D::Val>) -> Result<Landed<D::Val>, VerifyError> {
    let (n_g, n_y) = (layout.n_g, layout.n_y);
    let one = v.run_phase(PHASE_ONE, n_g, |src| {
        let (rs, sigma) = src.padded_sum_rounds::<GateRound>("system: phase one", n_g, D::Val::zero())?;
        let l = src.clear_message::<SystemLanding>()?;
        let [q, a, b] = [l[0].clone(), l[1].clone(), l[2].clone()];
        // K₁: the chain on the truths lands on q·a·b.
        src.emit(sigma.add(&q.mul(&a).mul(&b)));
        Ok((rs.into_point_top_first(), [q, a, b]))
    });
    let (r_x, landing) = one.map_err(morps_core::error::at("system: phase one"))?;
    let g = [v.challenge(), v.challenge()];
    let w = selector(&g);
    let claim = w[0].mul(&landing[0]).add(&w[1].mul(&landing[1])).add(&w[2].mul(&landing[2]));
    let two = v.run_phase(PHASE_TWO, n_y, |src| {
        let (rs, sigma) = src.padded_sum_rounds::<RoundPair>("system: phase two", n_y, claim)?;
        let y = src.padded_message::<Scalar>()?;
        let r_y = rs.into_point_top_first();
        let (r_pub, r_top) = (&r_y[..n_y - 1], &r_y[n_y - 1]);
        let inputs: Vec<D::Val> = r_x.iter().chain(&g).chain(&r_y).cloned().collect();
        let matrix = one_output(src.leaf(leaves.system, &inputs)?, leaves.system.id())?;
        let coeff = CoeffMle { l_p: layout.l_p, len: leaves.p.len() };
        let sent = SentMle { l_x: layout.l_x, len: leaves.x.len() };
        let args = |v: &[D::Val], l: usize| -> Vec<D::Val> { v.iter().chain(&r_pub[..l]).cloned().collect() };
        let p_at = one_output(src.leaf(&coeff, &args(leaves.p, layout.l_p))?, coeff.id())?;
        let x_at = one_output(src.leaf(&sent, &args(leaves.x, layout.l_x))?, sent.id())?;
        let u_pub = layout.u_pub(r_pub, &p_at, &x_at);
        let truth = y.truth[0].clone();
        let u_at = D::Val::one().add(r_top).mul(&u_pub).add(&r_top.mul(&truth));
        // K₂: the chain on the truths lands on M_g(r_y)·ũ(r_y).
        src.emit(sigma.add(&matrix.mul(&u_at)));
        let hidden = Claim { point: r_pub.to_vec(), eval: truth };
        Ok(Landed { r_x, g, r_y, landing, matrix, hidden })
    });
    two.map_err(morps_core::error::at("system: phase two"))
}
