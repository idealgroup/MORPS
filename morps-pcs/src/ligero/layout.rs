//! The commitment's geometry: the `Layout` and the committed row count.

use morps_hash::merkle as mkl;

#[cfg(any(test, feature = "testing"))]
use morps_field::F128;
use morps_field::PACKING;
use morps_hash::SALT_BYTES;

/// The row `ū`'s message width: `K` is a multiple of this, so `ū` goes on
/// the wire as whole [`crate::msg::UBar`] messages ([`Layout::msg_len`]).
pub const ROW_CHUNK: usize = <crate::msg::UBar as morps_core::channel::Message>::ARITY;

/// Pad cells: R1′'s `π_j`, one per sent orbit value, `127`
/// (`docs/packing-field.md` §3.1). `π_j` adds straight into `t_j`, a
/// one-time pad of the ring-switch message.
pub const PAD_CELLS: usize = PACKING - 1;
/// The smallest row cube a mask region runs over: `ν ≥ 3`, the staircase
/// theorem's hypothesis (`docs/zk-lincheck.md` §4.4). [`Layout::validate`]
/// refuses a hiding layout below it, and the constructors that can fail
/// (`crate::zk::Pcs`'s, the shape search) return their shape error instead
/// of building one. [`Layout::hiding`] over two or three witness rows
/// commits four rows, `ν = 2`, and is refused there.
pub const MIN_MASK_NU: usize = 3;
/// Out-of-domain samples a fold round, `m`: a hiding layout's query padding
/// covers `t + m·ν` row values ([`Layout::sample_values`]).
pub use morps_artifact::security::SAMPLES;
/// The support row whose `Z₁` cell the commitment determines so that
/// `Σ_x Z₁(x) = 0` (R2): row 0.
pub const R2_ADJUST_ROW: usize = 0;
/// The support row whose `Z₂` cell the commitment determines so that
/// `Σ_x g_x·Z₂(x) = 0` (R3): row 1, the first odd-parity row.
/// [`Layout::validate`] keeps the support at two rows or more.
pub const R3_ADJUST_ROW: usize = 1;

/// Public geometry of a zk-Ligero commitment. The message length is
/// `K = live_cols + q_len`, generally not a power of two, encoded into a
/// `2^log_domain`-point coset domain at rate `K/2^log_domain`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    /// Committed rows, the random row included when there is one. With a mask
    /// region, any `n_rows` with `2^{ν−1} + 2 ≤ n_rows ≤ 2^ν` (the support
    /// `[0, n_rows−1)` must strictly contain the half-cube) and `ν ≥ 3`
    /// (`MIN_MASK_NU`); without, the witness row count.
    pub n_rows: usize,
    /// Witness columns, the box's whole row (`docs/pcs-interface.md` §4.4).
    /// `K`, the rate, the query count and `ū` follow it.
    pub wit_cols: usize,
    /// The query-padding block's aligned core: a power of two `≥` the query
    /// count, the `q` of `docs/zk-lincheck.md` §4.3/D1. A hiding budget and a
    /// lower bound: any `t ≤ q` opened positions of a row are jointly uniform
    /// because the block contains an aligned run of `q` uniform coefficients.
    /// The block as committed is [`Layout::q_len`] wide. Soundness does not read
    /// `q` (proximity is priced at `K / 2^log_domain`).
    ///
    /// `q = 0` is the empty mask region ([`Layout::masks`]).
    pub q: usize,
    /// log₂ of the evaluation domain (the codeword length).
    pub log_domain: usize,
    /// Bytes of salt per Merkle leaf: 0 or [`SALT_BYTES`]. Its own field
    /// (`docs/pcs-interface.md` §5) because the salt is not a cell
    /// of the grid. A masked layout must carry salts ([`Layout::validate`]):
    /// they make an unqueried leaf's hash hiding.
    pub salt_bytes: usize,
    /// `P`-rows: how many committed rows, from 0, carry the packed bit witness
    /// (`docs/packing-field.md` §2). The `L`-rows follow, then a hiding
    /// layout's zero pad rows and random row; the `L` offset on the flat bit
    /// axis is `p_rows·wit_cols·128` ([`morps_core::cs::Grid::l_base_bits`]).
    /// Every bit-weighted species is confined to `[0, p_rows)`
    /// (`docs/packing-field.md` §2).
    pub p_rows: usize,
}

impl Layout {
    /// The counts of an opening over this layout with `n_queries` query
    /// squeezes and `grind` of proof-of-work.
    pub fn opening_dims(&self, n_queries: usize, grind: morps_artifact::security::Grind) -> morps_artifact::security::OpeningDims {
        morps_artifact::security::OpeningDims {
            width: PACKING,
            rounds: self.nu() + self.nu_cols(),
            row_rounds: self.nu(),
            row: self.msg_len(),
            log_domain: self.log_domain,
            n_queries,
            grind_bits: grind.query,
            fold_grind_bits: grind.fold,
        }
    }

    /// The hiding layout: the 128-cell pad block (127 uniform cells and
    /// `ζ`), the mask columns `Z₁`/`Z₂`, the uniform random row, an aligned
    /// query-padding block of `n_queries.next_power_of_two()` symbols per
    /// row, and a [`SALT_BYTES`] salt per leaf.
    ///
    /// The pad block is an aligned `2^a × 2^{7−a}` sub-grid of the mask
    /// columns with `ζ` below it, pad-first so its column offset is
    /// `wit_cols` whenever that is a multiple of its width
    /// ([`Layout::pad_col0`], [`Layout::idle_cols`]).
    ///
    /// `rows` is the witness row count; the committed count adds the random row
    /// and the minimum zero pad rows keeping the support above the half-cube.
    /// The core covers the queries and the samples' row values, `t + m·ν`
    /// (`docs/beep-opening.md` §3.4 item 1).
    pub fn hiding(rows: usize, wit_cols: usize, log_domain: usize, n_queries: usize) -> Layout {
        let n_rows = committed_rows(rows);
        Layout {
            n_rows,
            wit_cols,
            q: (n_queries.max(1) + SAMPLES * morps_core::mle::log2_ceil(n_rows)).next_power_of_two(),
            log_domain,
            salt_bytes: SALT_BYTES,
            p_rows: n_rows,
        }
    }

    /// The plain layout: the empty mask region. `n_rows == rows`, `K ==
    /// wit_cols`, and ν never rounds up. The query count does not enter: with
    /// nothing to leak there is no padding to size.
    pub fn plain(rows: usize, wit_cols: usize, log_domain: usize) -> Layout {
        Layout { n_rows: rows, wit_cols, q: 0, log_domain, salt_bytes: 0, p_rows: rows }
    }

    /// The same layout with its leading `p_rows` rows declared `P`-rows
    /// ([`Layout::p_rows`]).
    pub fn with_p_rows(mut self, p_rows: usize) -> Layout {
        self.p_rows = p_rows;
        self
    }

    /// Bytes of symbols on one Merkle leaf (`docs/packing-field.md` §4.3):
    /// `16·n_rows`. The leaf preimage, the opened-column wire and the cost
    /// model read it.
    pub fn leaf_symbol_bytes(&self) -> usize {
        self.n_rows * (PACKING / 8)
    }

    /// A column's leaf payload: the bytes its leaf hash absorbs, 16 a symbol;
    /// [`Self::leaf_symbol_bytes`] long for a whole column. The salt is not in
    /// it (`column_leaf_hash`).
    #[cfg(any(test, feature = "testing"))]
    pub fn leaf_payload(&self, symbols: &[F128]) -> Vec<u8> {
        F128::as_bytes(symbols).to_vec()
    }

    /// Whether this layout carries a mask region: `q ≠ 0`, a property of the
    /// numbers.
    pub fn masks(&self) -> bool {
        self.q != 0
    }
    /// ν = ⌈log₂ n_rows⌉: the sumcheck runs over this cube.
    pub fn nu(&self) -> usize {
        morps_core::mle::log2_ceil(self.n_rows)
    }
    /// Rows carrying mask-column and pad cells: all but the random row, or
    /// every row without one.
    pub fn support_rows(&self) -> usize {
        self.n_rows - usize::from(self.masks())
    }
    /// `P`-rows: the support rows whose cells carry the packed bit witness
    /// (`docs/packing-field.md` §2); the `L`-rows
    /// are the support's tail. Every bit-weighted species must have zero weight
    /// above this (`docs/packing-field.md` §2); field cells are unrestricted.
    pub fn p_rows(&self) -> usize {
        self.p_rows.min(self.support_rows())
    }
    /// Pad cells: one per sent orbit value, at block positions `1 … 127`
    /// (`docs/packing-field.md` §3.1); `ζ` holds position 0.
    pub fn pad_cells_count(&self) -> usize {
        PAD_CELLS
    }
    /// The random row's index (the last committed row), if there is one.
    pub fn random_row(&self) -> Option<usize> {
        self.masks().then(|| self.n_rows - 1)
    }
    /// `a`, the pad block's row exponent: `min(7, ⌊log₂ n_s⌋)` over the support
    /// rows `n_s`, the tallest aligned block the support admits
    /// (`docs/packing-field.md` §3.1). With a mask region
    /// it equals `min(7, ν − 1)`, and the strict half-cube condition leaves row
    /// `2^a` free for `ζ`. Meaningful only with a mask region.
    pub fn pad_log_rows(&self) -> usize {
        debug_assert!(self.masks(), "no pad block without a mask region");
        let n_s = self.support_rows();
        debug_assert!(n_s >= 1);
        let k = morps_field::LOG_PACKING;
        let a = k.min(n_s.ilog2() as usize);
        debug_assert_eq!(a, k.min(self.nu() - 1), "⌊log₂ n_s⌋ = ν − 1");
        a
    }
    /// The pad block's column count, `2^{7 − a}`, none without a mask
    /// region: one column for `ν ≥ 8`, two at `ν = 7`.
    pub fn pad_cols(&self) -> usize {
        if self.masks() { 1usize << (morps_field::LOG_PACKING - self.pad_log_rows()) } else { 0 }
    }
    /// Column of the first pad column: the least multiple of
    /// [`Layout::pad_cols`] at or after `wit_cols`, the alignment `μ̃(ξ)`'s
    /// closed form needs (`docs/packing-field.md` §3.1,
    /// `docs/zk-lincheck.md` §1). Meaningful only with a mask region.
    pub fn pad_col0(&self) -> usize {
        debug_assert!(self.masks(), "no pad block without a mask region");
        self.wit_cols.next_multiple_of(self.pad_cols())
    }
    /// Idle logical columns: the pad block's alignment slack
    /// `[wit_cols, pad_col0)`. Zero whenever `wit_cols` is a multiple of
    /// [`Layout::pad_cols`]. They widen the column cube and are not committed
    /// ([`Layout::live_index`]).
    pub fn idle_cols(&self) -> usize {
        if self.masks() { self.pad_col0() - self.wit_cols } else { 0 }
    }
    /// Column of `Z₁`, the mask column R2 names. Meaningful only with a mask
    /// region.
    pub fn z1_col(&self) -> usize {
        debug_assert!(self.masks(), "no Z₁ without a mask region");
        self.pad_col0() + self.pad_cols()
    }
    /// Column of `Z₂`. Meaningful only with a mask region.
    pub fn z2_col(&self) -> usize {
        debug_assert!(self.masks(), "no Z₂ without a mask region");
        self.z1_col() + 1
    }
    /// Cube columns: every column a claim can address, idle ones included; the
    /// width `ν_c` is taken over.
    pub fn cube_cols(&self) -> usize {
        if self.masks() { self.z2_col() + 1 } else { self.wit_cols }
    }
    /// Live cube columns, those with a coefficient: the witness, the pad block
    /// and the mask columns ([`Layout::cube_cols`] minus [`Layout::idle_cols`]).
    pub fn live_cols(&self) -> usize {
        if self.masks() { self.wit_cols + self.pad_cols() + 2 } else { self.wit_cols }
    }
    /// ν_c = ⌈log₂ cube_cols⌉: the column sumcheck's cube
    /// (`docs/zk-lincheck.md` §3.3). Idle columns and columns past
    /// `cube_cols` have zero weight `μ`; the `q` block's `ū` entries sit at
    /// `cube_cols + p` ([`Layout::position`]), every other entry there zero.
    pub fn nu_cols(&self) -> usize {
        morps_core::mle::log2_ceil(self.cube_cols())
    }
    /// Per-row message length `K = live_cols + q_len`, with the query-padding
    /// block at [`Layout::q_block_start`] and no alignment zeros. A multiple of
    /// eight (`ROW_CHUNK`) under a mask region ([`Layout::q_len`] rounds the
    /// block); without one, [`Layout::validate`] refuses a witness width that
    /// is not (`docs/zk-lincheck.md` §5 D1). Idle columns cost `ν_c`, not `K`.
    pub fn msg_len(&self) -> usize {
        self.live_cols() + self.q_len()
    }
    /// The query-padding block as committed: [`Layout::q`] rounded up so that
    /// `K = live_cols + q_len` is a multiple of `ROW_CHUNK` (at most seven
    /// more uniform coefficients); zero without a mask region. The padding
    /// rounds because its width is free: its hiding argument needs an aligned
    /// core of `q`.
    pub fn q_len(&self) -> usize {
        if !self.masks() {
            return 0;
        }
        let k = self.live_cols() + self.q;
        self.q + (k.next_multiple_of(ROW_CHUNK) - k)
    }
    /// Coefficient offset of the query-padding block: the end of the witness
    /// columns, so the witness is an aligned block at physical offset 0
    /// (`docs/zk-lincheck.md` §4.3, D1). A point-evaluation claim on `ū` then
    /// has weight `eq(ξ_{<cbits}, p)·Π_{l ≥ cbits}(1 + ξ_l)` on the witness and
    /// single cells for the pad and mask columns (§7.3).
    ///
    /// When `wit_cols` is not a multiple of `q` (tiny shapes only), the block
    /// falls back to `⌊live_cols/q⌋·q`, still aligned (D1), giving up only the
    /// tensor shape. With no block the offset is the end of the message, which
    /// makes [`Layout::phys`] the identity. An offset in the live index space.
    pub fn q_block_start(&self) -> usize {
        if !self.masks() {
            self.live_cols()
        } else if self.wit_cols.is_multiple_of(self.q) {
            self.wit_cols
        } else {
            (self.live_cols() / self.q) * self.q
        }
    }
    /// The live index of logical cube column `c`, or `None` for an idle
    /// alignment column ([`Layout::idle_cols`]): the logical index with the
    /// slack squeezed out.
    #[inline]
    pub fn live_index(&self, c: usize) -> Option<usize> {
        debug_assert!(c < self.cube_cols());
        if !self.masks() || c < self.wit_cols {
            return Some(c);
        }
        let c0 = self.pad_col0();
        (c >= c0).then(|| self.wit_cols + (c - c0))
    }
    /// Whether logical cube column `c` is committed (false only for idle
    /// columns).
    #[inline]
    pub fn is_live(&self, c: usize) -> bool {
        self.live_index(c).is_some()
    }
    /// The row values the query padding hides beside the queries, `m·ν`
    /// (`docs/beep-opening.md` §5.3): an opening of `t` queries needs
    /// `t + m·ν ≤ q`; zero without a mask region.
    pub fn sample_values(&self) -> usize {
        if self.masks() { SAMPLES * self.nu() } else { 0 }
    }
    /// **The evader's position of physical coefficient `pc`**
    /// (`docs/beep-opening.md` §2): a live column's logical index, padding
    /// coefficient `p`'s `cube_cols + p`. Injective into `[0, 2^{ν_c})`
    /// when [`Layout::validate`] holds.
    #[inline]
    pub fn position(&self, pc: usize) -> usize {
        let (qs, ql) = (self.q_block_start(), self.q_len());
        let i = match pc.checked_sub(qs) {
            Some(p) if p < ql => return self.cube_cols() + p,
            Some(_) => pc - ql,
            None => pc,
        };
        if !self.masks() || i < self.wit_cols { i } else { i - self.wit_cols + self.pad_col0() }
    }
    /// Whether the query padding fits the column cube past its live
    /// columns, `cube_cols + q_len ≤ 2^{ν_c}` (`docs/beep-opening.md` §3.4
    /// item 2): what keeps [`Layout::position`] injective.
    pub fn padding_fits_the_cube(&self) -> bool {
        self.cube_cols() + self.q_len() <= 1usize << self.nu_cols()
    }
    /// Physical (coefficient) index of live logical cube column `c`: live
    /// columns keep their order and skip over the q-block.
    ///
    /// # Panics
    ///
    /// On an idle column ([`Layout::is_live`]), which has no coefficient.
    #[inline]
    pub fn phys(&self, c: usize) -> usize {
        let i = self.live_index(c).expect("an idle logical column has no coefficient of its own");
        if i < self.q_block_start() { i } else { i + self.q_len() }
    }
    /// The codeword length `2^log_domain`.
    pub fn codeword_len(&self) -> usize {
        1 << self.log_domain
    }
    /// Merkle cap depth (root = depth 0): the verifier-hash optimum for this
    /// tree opened at `n_queries` positions. The query count is part of the
    /// statement, so both sides derive the same depth.
    pub fn cap_depth(&self, n_queries: usize) -> usize {
        mkl::optimal_cap_depth(self.codeword_len(), n_queries)
    }
    /// Entries in the cap at [`Self::cap_depth`]: `2^cap_depth`.
    pub fn cap_len(&self, n_queries: usize) -> usize {
        1 << self.cap_depth(n_queries)
    }
    /// The (row, col) of block position `j`, `j = 0` holding `ζ` and `j ≥ 1`
    /// the pad cell `π_j` (`docs/packing-field.md` §3.1): the low `a` bits of
    /// `j` are the row, the high `7 − a` bits the column offset from
    /// [`Layout::pad_col0`], the cut along which `μ̃(ξ)`'s pad species factors.
    pub fn pad_cell(&self, j: usize) -> (usize, usize) {
        debug_assert!(j < PACKING, "pad cell {j} past the block");
        let a = self.pad_log_rows();
        (j & ((1usize << a) - 1), self.pad_col0() + (j >> a))
    }
    /// The (row, col) of `ζ`, the mask region's field cell: position 0 of the
    /// pad block, at weight 1 like the rest of it (`docs/zk-lincheck.md` §7.3).
    /// Meaningful only with a mask region.
    pub fn zeta_cell(&self) -> (usize, usize) {
        debug_assert!(self.masks(), "no ζ without a mask region");
        self.pad_cell(0)
    }

    /// Check the geometry: three conditions on the mask region, which lapse
    /// with it, and three on the code.
    ///
    /// # Panics
    ///
    /// On a geometry that fails one.
    pub fn validate(&self) {
        let nu = self.nu();
        // **The two row alphabets** (`docs/packing-field.md` §2).
        assert!(self.p_rows <= self.n_rows, "{} P-rows do not fit the {} committed rows", self.p_rows, self.n_rows);
        // The code: a sumcheck over at least a 4-row cube, and a
        // positive rate margin. Neither is about masking.
        assert!(nu >= 2, "need at least a 4-row cube");
        assert!(
            self.msg_len() < self.codeword_len(),
            "message length {} must be below the domain {} (positive rate margin)",
            self.msg_len(),
            self.codeword_len()
        );
        // **The row fills whole `UBar` messages** (`docs/zk-lincheck.md`
        // §5 D1). Under a mask region `q_len` rounds to make it so; a
        // plain layout has no block to round, and a witness width that
        // is not a multiple of eight is refused here rather than padded
        // on the wire, since a pad is absorbed bits nothing constrains.
        assert!(
            self.msg_len().is_multiple_of(ROW_CHUNK),
            "the row ū's {} elements do not fill whole UBar messages of {ROW_CHUNK}: \
             a plain layout needs a committed width that is a multiple of {ROW_CHUNK} \
             (docs/zk-lincheck.md §5 D1)",
            self.msg_len()
        );
        // The salts: a length, and 0 only where nothing is being
        // hidden. An unqueried leaf's hash is hiding *because* of the
        // salt, so a mask region without salts would be a mask region
        // that does not mask.
        assert!(self.salt_bytes == 0 || self.salt_bytes == SALT_BYTES, "salt_bytes must be 0 or {SALT_BYTES} (got {})", self.salt_bytes);
        if !self.masks() {
            // The empty mask region. `q = 0` is what says so, and the
            // conditions below are the ones it retires.
            return;
        }
        assert!(self.salt_bytes == SALT_BYTES, "a mask region must carry leaf salts");
        // **`ν ≥ 3`** (`docs/zk-lincheck.md` §4.4, §5 D3): the staircase
        // theorem's hypothesis, which the mask columns' coverage of the
        // row rounds rests on. At `ν = 2` they reach only 3 of the 4 free
        // coordinates.
        assert!(
            nu >= MIN_MASK_NU,
            "a mask region needs ν ≥ {MIN_MASK_NU} (got {} committed rows, ν = {nu}; \
             docs/zk-lincheck.md §4.4)",
            self.n_rows
        );
        assert!(
            self.support_rows() > (1usize << (nu - 1)),
            "mask support [0, n_rows-1) must strictly contain the half-cube: \
             n_rows ≥ 2^(ν−1) + 2 (got n_rows = {}, ν = {nu})",
            self.n_rows
        );
        assert!(self.q.is_power_of_two(), "q must be a power of two (D1)");
        // Alignment is the whole of what §4.3 asks of the block's
        // offset, and it is what both the ordinary rule (`wit_cols`,
        // taken only when it divides) and the fallback
        // (`⌊live_cols/q⌋·q`) deliver. Asserted rather than trusted: the
        // offset is a *choice* now, so a future rule that breaks
        // alignment breaks query hiding silently.
        assert_eq!(self.q_block_start() % self.q, 0, "the query-padding block must be aligned to q (D1)");
        assert!(self.q_block_start() + self.q_len() <= self.msg_len(), "the query-padding block must fit the message");
        assert!(self.q_len() >= self.q && self.q_len() < self.q + ROW_CHUNK, "the committed block is the aligned core rounded up to fill a UBar message");
        assert!(
            self.padding_fits_the_cube(),
            "the query padding's {} coefficients do not fit the column cube past its {} columns (docs/beep-opening.md §3.4)",
            self.q_len(),
            self.cube_cols()
        );
        // **The two conditioned cells**: rows [`R2_ADJUST_ROW`] and
        // [`R3_ADJUST_ROW`]. The support has to contain them, and that is
        // the whole of the condition — R3's row needs only its parity,
        // which row 1 has by construction.
        assert!(
            self.support_rows() > R3_ADJUST_ROW,
            "the conditioned cells of R2 and R3 need support rows {R2_ADJUST_ROW} \
             and {R3_ADJUST_ROW} (got {} support rows)",
            self.support_rows()
        );
        // **The pad block** (`docs/packing-field.md` §3.1). Its column
        // offset must be a multiple of its width in the LOGICAL cube
        // index — that is what makes `eq(ξ, c_j)` factor — and row `2^a`
        // must be a free support row, which is where `ζ` sits. Both follow
        // from the half-cube condition above and from `pad_col0`'s own
        // definition; asserted because `μ̃(ξ)`'s closed form would go
        // silently wrong without either.
        let (a, p) = (self.pad_log_rows(), self.pad_cols());
        assert_eq!(self.pad_col0() % p, 0, "the pad block's column offset must be a multiple of its {p} columns");
        assert!((1usize << a) < self.support_rows(), "ζ needs the free support row {} below the pad block (support {})", 1usize << a, self.support_rows());
        assert!(
            self.pad_cells_count() < p * self.support_rows(),
            "the {}-cell pad block and ζ must fit the {p} pad columns \
             over {} support rows (D3)",
            self.pad_cells_count(),
            self.support_rows()
        );
        assert_eq!(self.cube_cols(), self.live_cols() + self.idle_cols(), "every cube column is live or idle");
        // **The mask region beside a map** (`docs/zk-lincheck.md` §1).
        // The map is a rule about the *box*'s columns and the region is
        // physical-only, so the region has to sit past the committed
        // witness width whatever the map committed — and the witness has
        // to keep the aligned block at physical offset 0 that the
        // recursion's `ũ(ξ)` tensor needs. Asserted rather than trusted:
        // both follow from the offsets above, and a map that moved either
        // would break query hiding or the tensor silently.
        assert!(self.z1_col() >= self.wit_cols, "the mask columns must follow the {} committed witness columns (got Z₁ at {})", self.wit_cols, self.z1_col());
        assert_eq!(
            self.q_block_start(),
            if self.wit_cols.is_multiple_of(self.q) { self.wit_cols } else { (self.live_cols() / self.q) * self.q },
            "the query-padding block sits at the committed width when q divides it, \
             and at the aligned fallback otherwise (docs/zk-lincheck.md §1)"
        );
        assert_eq!(
            self.cube_cols(),
            self.wit_cols + self.pad_cols() + 2 + self.idle_cols(),
            "the logical cube is the committed witness, the pad block, \
             the two mask columns and the pad block's alignment slack"
        );
    }
}

/// Committed rows for `rows` witness rows under a mask region: the random
/// row plus the minimum zero pad rows keeping the support strictly above the
/// half-cube. [`Layout::plain`] does not call it. Two or three witness rows
/// give four, a `ν = 2` cube [`Layout::validate`] refuses
/// (`MIN_MASK_NU`): the count is not padded up to eight rows, the shape
/// is refused.
pub fn committed_rows(rows: usize) -> usize {
    let mut n = rows + 1;
    loop {
        let nu = morps_core::mle::log2_ceil(n);
        if nu >= 2 && (n - 1) > (1usize << (nu - 1)) {
            return n;
        }
        n += 1;
    }
}
