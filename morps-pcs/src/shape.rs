//! Commitment shape: the geometry of an opening, the soundness schedule
//! derived from it, the cost model that prices it, and the search that picks
//! one (`docs/pcs-interface.md` §4.1–§4.2, the schedule's bounds §9).
//!
//! A shape is one Ligero level: one query count and grind, and no
//! out-of-domain sample. [`Shape<M>`] carries [`crate::zk::Pcs`]'s mode
//! marker, which picks the [`Layout`]; the schedule is computed on
//! `K = layout.msg_len()`, so an empty mask region is a shorter message and
//! a different query count. Callers specify a shape ([`Shape::ligero`]) or
//! search for one ([`Shape::search_for`]); the cost model is [`Costs`], and
//! the PCS is [`crate::zk::Pcs::build`] of [`Shape::pcs_shape`].

use crate::mode::Mode;
use crate::zk::Layout;
use morps_artifact::artifact::MAX_LOG;
use morps_artifact::mode::Hiding;
use morps_artifact::security::{BITS_TOLERANCE, ChallengeClass, DEFAULT_ETA, DEFAULT_QUERY_GRIND, Eta, Proximity, Target, challenge_classes_at, grind_to};
use morps_core::cs::{Grid, Witness};
use morps_core::mle::log2_ceil;
use morps_field::LOG_PACKING;
use std::marker::PhantomData;

/// The domain cap (`docs/packing-field.md` §4.1, §4.2): the aligned-witness
/// layout needs a proper coset (`docs/zk-lincheck.md` §4.3), and the standard
/// coset's basis is `x^0 … x^{63}`, offset `x^64`
/// ([`morps_ntt::AdditiveNttF128::standard_coset`]), so `log_domain ≤ 64`. The
/// search's own ceiling is `log_domain ≤ MAX_LOG`.
pub const DOMAIN_CAP: usize = 64;

// ------------------------------------------------------------------ shape

/// What a shape costs, from its layout (a plain layout is the same
/// expressions over a shorter message, no query padding and no random row).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Costs {
    /// Bytes of the commitment's cap and the opening (excludes the rest
    /// of the caller's own transcript).
    pub proof_bytes: f64,
    /// Verifier leaf hashes: one per opened column.
    pub leaf_hashes: u64,
    /// Verifier internal (pair) hashes: Merkle path folds.
    pub node_hashes: u64,
    /// Total Keccak-f\[1600\] permutations the verifier evaluates: leaf hashes,
    /// path hashes, the cap's transcript absorb, the ring-switch and `ū`
    /// absorbs, the round messages, and the nonce's block, whose squeeze carries
    /// the grind bits and the first query (`docs/hash-function.md` §5.1).
    pub verifier_perms: u64,
    /// Prover encode volume: encoded field elements per committed message
    /// element (`n_rows · 2^log_domain / 2^{n0}`), what the commit's NTT and
    /// Merkle work is proportional to; [`SearchOpts::max_encode`] caps it. A
    /// dense plain Ligero at rate `1/2^r` costs `~2^r`.
    pub encode_ratio: f64,
}

/// One replication unit: `log₂` of its cells, or why the witness has no
/// shape (`docs/pcs-interface.md` §4.2).
fn unit_cells(wit: &Witness) -> Result<usize, String> {
    let width = morps_field::PACKING;
    if !wit.unit_bits.is_multiple_of(width) {
        return Err(format!("a {width}-bit cell does not divide the {}-bit replication unit", wit.unit_bits));
    }
    let unit = wit.unit_bits / width;
    // **The allocator walks a unit's committed cells** and carries the
    // pattern in a `u128` mask, so a unit is at most 128 box columns
    // wide (`morps_core::cs::regions`, `docs/pcs-interface.md` §4.2).
    if unit > morps_field::PACKING {
        return Err(format!(
            "a {}-bit unit is {unit} cells, past the allocator's \
             128-column limit (docs/pcs-interface.md §4.4)",
            wit.unit_bits
        ));
    }
    Ok(unit.trailing_zeros() as usize)
}

/// The `n_units` the region search tries: every power of two up to
/// `total_units`, so a committed row is a whole box row.
fn unit_candidates(total_units: usize) -> Vec<usize> {
    let hi = total_units.max(1);
    std::iter::successors(Some(1usize), |&p| (p <= hi / 2).then_some(p << 1)).collect()
}

/// Objective for [`Shape::search_for`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Objective {
    /// Minimize [`Costs::verifier_perms`], the recursion-facing cost.
    VerifierPerms,
    /// Minimize [`Costs::proof_bytes`].
    ProofBytes,
}

/// Search knobs. `rate0` and `log_domain` may be pinned; anything `None` is
/// searched.
#[derive(Clone, Debug)]
pub struct SearchOpts {
    /// Round-by-round security target in bits.
    pub target: f64,
    /// Query-phase proof-of-work budget (default [`DEFAULT_QUERY_GRIND`]):
    /// picks the query count ([`Shape::grind`]); the schedule grinds what that
    /// count leaves ([`Shape::query_grind`]).
    pub grind: u32,
    /// Johnson slack (default [`DEFAULT_ETA`]).
    pub eta: Eta,
    /// What to minimize.
    pub objective: Objective,
    /// Pin the domain relative to the message width:
    /// `log_domain = log₂ C + rate0`. The rate `1/2^rate0` under
    /// [`morps_artifact::mode::Plain`]; under [`morps_artifact::mode::Hiding`] the mask region
    /// makes the true rate slightly higher, which the query fixed point prices.
    pub rate0: Option<usize>,
    /// Pin the domain absolutely (else search the feasible range per
    /// candidate). Takes precedence over [`SearchOpts::rate0`].
    pub log_domain: Option<usize>,
    /// Reject shapes whose [`Costs::encode_ratio`] exceeds this. Both objectives
    /// need a budget: queries trade against rate, so an uncapped search drives
    /// the domain up without bound.
    pub max_encode: Option<f64>,
}

impl Default for SearchOpts {
    fn default() -> Self {
        Self {
            target: Target::default().bits(),
            grind: DEFAULT_QUERY_GRIND,
            eta: DEFAULT_ETA,
            objective: Objective::VerifierPerms,
            rate0: None,
            log_domain: None,
            max_encode: None,
        }
    }
}

/// The opening shape: geometry plus the soundness numbers derived from the
/// actual rate. `K = layout.msg_len()`, domain `2^log_domain`, and the query
/// count from the Johnson per-query bits at `ρ = K/2^log_domain`: a fixed
/// point under [`morps_artifact::mode::Hiding`] (the query count sets `q = 2^s ≥ t`,
/// and `q` sets `K`), one pass under [`morps_artifact::mode::Plain`]. `M` picks the
/// layout, so a resolved shape cannot be read through the wrong geometry.
#[derive(Clone, Debug, PartialEq)]
pub struct Shape<M: Mode = Hiding> {
    /// log₂ of the witness size in bits.
    pub m: usize,
    /// log₂ of the row cube (`wit_cols = 2^{m−7−k0}`): the interleaving.
    pub k0: usize,
    /// Witness rows committed: `2^k0` under [`morps_artifact::mode::Plain`]; `2^k0 − 1`
    /// under [`morps_artifact::mode::Hiding`], so the committed rows, random row
    /// included, are `2^k0` with no pad row.
    pub rows: usize,
    /// log₂ of the evaluation domain.
    pub log_domain: usize,
    /// The requested query-phase PoW bits: the budget that picks the query
    /// count, `t = ⌈(target − grind)/per_query⌉`. The protocol grinds
    /// [`Shape::query_grind`], at most this.
    pub grind: u32,
    /// Round-by-round security target in bits.
    pub target: f64,
    /// Johnson slack.
    pub eta: Eta,
    /// Resolved query count (covers `target − grind` bits at the true rate).
    pub n_queries: usize,
    /// Resolved query-phase PoW bits: what the chosen
    /// query count leaves to reach `target`,
    /// `max(0, ⌈target − n_queries·per_query⌉)`, never more than the requested
    /// [`Shape::grind`].
    pub query_grind: u32,
    /// Resolved per-round fold grind: what lifts a row-sumcheck round to
    /// `target`, the same for each: a nonce after the round's message,
    /// before its challenge `α_i` (`docs/pcs-interface.md` §9). `0` sends no
    /// nonce.
    pub fold_grind: u32,
    /// Resolved padding block: `n_queries.next_power_of_two()` under a mask
    /// region, `0` without one.
    pub q: usize,
    /// The grid (`docs/pcs-interface.md` §4.2): [`Shape::search_for`]'s box
    /// `2^log_rows × 2^log_cols` with the witness's `P`-rows committed in it,
    /// before a hiding layout's pad rows, and the `L`-row block after them;
    /// [`Shape::ligero`]'s `rows × 2^{n0−k0}` unboxed, every row a `P`-row.
    pub grid: Grid,
    /// The cells of the witness itself, which `encode_ratio` is measured per.
    cells: usize,
    _mode: PhantomData<M>,
}

impl<M: Mode> Shape<M> {
    /// A shape at an explicit rate: `log_domain = log_wit_cols + rate0`, this
    /// mode's preferred row count, everything else resolved.
    pub fn ligero(m: usize, k0: usize, rate0: usize, grind: u32, target: f64) -> Result<Shape<M>, String> {
        let n0 = m.checked_sub(LOG_PACKING).ok_or("m < 7")?;
        if k0 >= n0 {
            return Err(format!("k0 = {k0} folds all {n0} element variables"));
        }
        if k0 < M::MIN_NU {
            return Err(format!("k0 = {k0}: a hiding layout needs ν ≥ {} (docs/zk-lincheck.md §4.4)", M::MIN_NU));
        }
        Self::geometry(m, k0, M::preferred_rows(k0), n0 - k0 + rate0, grind, target, DEFAULT_ETA)
            .and_then(Self::resolved)
            .ok_or_else(|| format!("no workable rate at k0 = {k0}, rate0 = {rate0}"))
    }

    /// The geometry alone, `n_queries` and `q` placeholders until
    /// [`Shape::resolved`] runs the query fixed point. The rate is
    /// `K = layout.msg_len()` over the domain (`docs/pcs-interface.md` §4.1).
    fn geometry(m: usize, k0: usize, rows: usize, log_domain: usize, grind: u32, target: f64, eta: Eta) -> Option<Shape<M>> {
        let n0 = m.checked_sub(LOG_PACKING)?;
        if k0 < 1 || k0 > n0 || log_domain > MAX_LOG || rows < 2 {
            return None;
        }
        let (grid, cells) = (Grid::new(rows, n0 - k0), 1usize << n0);
        Some(Shape { m, k0, rows, log_domain, grind, target, eta, n_queries: 0, query_grind: 0, fold_grind: 0, q: 0, grid, cells, _mode: PhantomData })
    }

    /// Run the query fixed point over this shape's committed geometry. `None` if
    /// the domain cannot fit the message at a workable rate.
    fn resolved(mut self) -> Option<Self> {
        let wit_cols = self.committed_cols();
        let domain = 1usize << self.log_domain;
        let mut t = 1usize;
        // t ↦ K ↦ ρ ↦ t is monotone nondecreasing: iterate until `K` stops
        // moving or the domain runs out. With no mask region the layout
        // ignores the query count, so `K` is constant and the iteration
        // settles on the second pass.
        for _ in 0..self.log_domain + 2 {
            let layout = M::layout(self.rows, wit_cols, self.log_domain, t);
            if layout.nu() < 2 {
                return None; // the row sumcheck needs a 4-row cube
            }
            if layout.masks() && (layout.nu() < crate::ligero::layout::MIN_MASK_NU || !layout.padding_fits_the_cube()) {
                // A mask region needs ν ≥ 3 (docs/zk-lincheck.md §4.4) and
                // its padding past the cube (docs/beep-opening.md §3.4).
                return None;
            }
            let prox = Proximity::new(domain, layout.msg_len(), self.eta)?;
            let t_new = (((self.target - self.grind as f64).max(1.0)) / prox.per_query_bits()).ceil() as usize;
            let settled = M::layout(self.rows, wit_cols, self.log_domain, t_new).msg_len() == layout.msg_len();
            t = t_new;
            if settled {
                self.n_queries = t;
                self.q = layout.q;
                // The requested grind picked `t`; the schedule grinds only
                // what `t` queries leave, at most the request.
                self.query_grind = grind_to(self.target, t as f64 * prox.per_query_bits());
                debug_assert!(self.query_grind <= self.grind, "the trim never grinds more than the request");
                self.fold_grind = grind_to(self.target, prox.fold_round_bits());
                // A grind lives in lane 1 of a challenge, 64 bits; and a
                // shape whose priced classes miss the target is no shape.
                if self.fold_grind > 64 || self.query_grind > 64 {
                    return None;
                }
                return self.challenge_classes().iter().all(|c| c.total >= self.target - BITS_TOLERANCE).then_some(self);
            }
        }
        None
    }

    /// The backend layout this shape denotes, before a box gives a hiding
    /// layout's pad rows (`docs/pcs-interface.md` §4.2): the committed width
    /// the grid's whole row, its committed `P`-rows leading, the `L`-row
    /// block after them.
    pub fn layout(&self) -> Layout {
        M::layout(self.rows, self.committed_cols(), self.log_domain, self.n_queries).with_p_rows(self.grid.committed)
    }

    /// **The recipe of this shape's PCS** ([`crate::zk::Pcs::build`]): its
    /// grid — boxed for a searched shape, unboxed for [`Shape::ligero`] —
    /// at its domain, query count and grinds.
    pub fn pcs_shape(&self) -> crate::geometry::PcsShape {
        let grind = morps_artifact::security::Grind::new(self.query_grind, self.fold_grind);
        crate::geometry::PcsShape { grid: self.grid, log_domain: self.log_domain, n_queries: self.n_queries, grind }
    }

    /// log₂ of the committed cell count of the full witness: `m − 7`
    /// (`docs/packing-field.md` §4.1).
    pub fn n0(&self) -> usize {
        self.m - LOG_PACKING
    }
    /// log₂ of the witness columns per row as the caller addresses them: the
    /// `n0 − k0` cube, or a searched box's column side.
    pub fn log_wit_cols(&self) -> usize {
        self.grid.log_wit_cols
    }
    /// Witness columns per row, the caller's full count.
    pub fn wit_cols(&self) -> usize {
        1usize << self.log_wit_cols()
    }
    /// Columns physically committed: the message width the rate is measured
    /// against, every witness column.
    pub fn committed_cols(&self) -> usize {
        self.wit_cols()
    }
    /// `⌈log₂` [`Shape::committed_cols`]`⌉`.
    pub fn log_committed_cols(&self) -> usize {
        log2_ceil(self.committed_cols())
    }
    /// `log_domain − log_committed_cols`: the log inverse rate under
    /// [`morps_artifact::mode::Plain`], an upper bound on it under
    /// [`morps_artifact::mode::Hiding`].
    pub fn rate0(&self) -> usize {
        self.log_domain - self.log_committed_cols()
    }

    /// Every class of the opening's challenges with its price
    /// (`docs/pcs-interface.md` §9), in transcript order:
    ///
    /// | class | count | bad events per challenge |
    /// | --- | --- | --- |
    /// | `sample` | `ν` | `2^128·(κ₁ + ε_uniq)`, round 1's (`docs/beep-opening.md` §6.2, §4.1) |
    /// | `fold round` | `ν` | `δn + 1 + 2L`, BEEP's second error (§4.3) |
    /// | `batch` | `ν` | `1` (§4.2) |
    /// | `column round` | `ν_c` | `2`: a degree-2 round on the sent `ū` |
    /// | `queries` | `t` (one class) | `2^128·(A/n)^t` |
    ///
    /// Each carries its grind: the fold rounds [`Self::fold_grind`] each, the
    /// queries [`Self::query_grind`], the rest none; a sample class short of
    /// the target refuses the shape (`m = 2` is not enough there). The resolved
    /// shape's every class reaches [`Self::target`] (up to
    /// [`BITS_TOLERANCE`]), the queries by less than one bit. Empty when the rate leaves no
    /// positive radius (an unresolved shape).
    pub fn challenge_classes(&self) -> Vec<ChallengeClass> {
        let grind = morps_artifact::security::Grind::new(self.query_grind, self.fold_grind);
        challenge_classes_at(&self.layout().opening_dims(self.n_queries, grind), self.eta)
    }

    /// Cells of the witness itself, which `encode_ratio` is measured per: `2^n0`
    /// for [`Shape::ligero`], `⌈n_bits / 128⌉` for a searched shape.
    pub fn witness_cells(&self) -> usize {
        self.cells
    }

    /// Modeled costs (see [`Costs`]).
    pub fn costs(&self) -> Costs {
        let l = self.layout();
        // `nu_c` is the column sumcheck's variable count
        // (`docs/zk-lincheck.md` §3.3): the opening's round run is
        // `ν + ν_c`, so it enters the byte count and the squeeze count
        // everywhere ν does and nowhere else.
        let (n_rows, nu, nu_c) = (l.n_rows, l.nu(), l.nu_cols());
        let t = self.n_queries;
        let u_live = l.msg_len();
        // Cap opening: the 2^c cap entries, which are the commitment and
        // go on the caller's transcript, + t fixed-shape paths of (d − c)
        // siblings each (t = upper bound; repeats dedup).
        let cap_depth = l.cap_depth(t);
        let path = (t * (self.log_domain - cap_depth)) as u64;
        let cap = 1u64 << cap_depth;
        // A leaf's symbols, 16 bytes a row (`docs/packing-field.md` §4.3).
        let sym_bytes = l.leaf_symbol_bytes();
        let proof_bytes = 16.0 * (morps_field::PACKING - 1) as f64   // the ring switch
            + 32.0 * (nu + nu_c) as f64              // rounds (ν rows + ν_c columns)
            + 16.0 * u_live as f64                   // ū
            + 8.0                                    // PoW nonce
            + if self.fold_grind > 0 { 16.0 * nu as f64 } else { 0.0 } // fold nonces, one element each
            + t as f64 * (16.0 + sym_bytes as f64)
            + 32.0 * (cap + path) as f64;
        // **The salt is not in the leaf's length.** Under
        // `docs/hash-function.md` §4.1 a hiding leaf's 16 bytes of salt
        // ride the hash's side channel, so a leaf costs what its
        // symbols cost and a hiding commitment prices exactly as a
        // plain one of the same geometry does — above the floor a
        // salted message's two free lanes need
        // (`morps_hash::MIN_SALTED_BLOCKS`, 385 payload bytes), which
        // only a toy shape is below.
        let leaf_perms = if l.salt_bytes == 0 { morps_hash::hash_permutations(sym_bytes) } else { morps_hash::salted_permutations(sym_bytes) };
        let verifier_perms = t as u64 * leaf_perms
            + path
            + morps_hash::hash_permutations((cap * 32) as usize)
            + morps_hash::hash_permutations(16 * u_live)
            + morps_hash::hash_permutations(16 * (morps_field::PACKING - 1))
            + (nu + nu_c) as u64
            + 1;
        let encode_ratio = (n_rows as f64) * (l.codeword_len() as f64) / self.witness_cells() as f64;
        Costs { proof_bytes, leaf_hashes: t as u64, node_hashes: path, verifier_perms, encode_ratio }
    }

    /// The search that takes the witness (`docs/pcs-interface.md` §4.2). The
    /// caller states the bit length, the replication unit and the slot count
    /// ([`Witness`]) and gets back the bit box `(7, log_cols, log_rows)`, the
    /// region `[0, R) × [0, C)` in it (`C = 2^log_cols`, a whole number of
    /// units), the `L`-row block for the slots, and the domain, rate, query
    /// count and grind ([`Shape::grid`]).
    ///
    /// Two knobs, `(n_units, log_domain)`: `n_units`, units per committed row
    /// and a power of two, fixes `R = ⌈units / n_units⌉`. The objective is
    /// [`Costs`] at the candidate's `(C, R, l_rows, domain)` (leaf bytes
    /// `16·(R + l_rows)` plus the salt, `ū` at 16 bytes a column, the ring
    /// switch at `16·127`, the paths and the cap); gates are not in it. Ties
    /// keep the first candidate (`docs/pcs-interface.md` §4.2). A
    /// candidate is priced and capped ([`SearchOpts::max_encode`]) at the
    /// rows it commits; the box rows past the region are virtual
    /// (`docs/zk-lincheck.md` §1).
    pub fn search_for(wit: &Witness, opts: &SearchOpts) -> Result<Shape<M>, String> {
        if wit.n_bits == 0 {
            return Err("a witness of no bits has no shape".into());
        }
        if wit.unit_bits == 0 || !wit.unit_bits.is_power_of_two() {
            return Err(format!(
                "the replication unit is {} bits; it must be a power of two \
                 (docs/pcs-interface.md §4.2)",
                wit.unit_bits
            ));
        }
        let total_units = wit.units();
        let log_unit = unit_cells(wit)?;
        let mut best: Option<(f64, Shape<M>)> = None;
        for n_units in unit_candidates(total_units) {
            let Some(cand) = Self::region_candidate(wit, log_unit, n_units, total_units) else {
                continue;
            };
            Self::score_region(wit, cand, opts, &mut best);
        }
        best.map(|(_, s)| s).ok_or_else(|| "no feasible shape in the search space".into())
    }

    /// One `n_units` candidate's grid, or `None` when the geometry is
    /// not constructible (too few rows).
    fn region_candidate(wit: &Witness, log_unit: usize, n_units: usize, total_units: usize) -> Option<Grid> {
        let n_cols = n_units.checked_mul(1usize << log_unit)?;
        // **The row `ū` fills whole `UBar` messages** ([`Mode::admits_cols`]);
        // `Layout::validate` would refuse a width that does not.
        if !M::admits_cols(n_cols) {
            return None;
        }
        let p_rows = total_units.div_ceil(n_units);
        let log_cols = log2_ceil(n_units) + log_unit;
        if log_cols >= MAX_LOG {
            // Past the search's own domain ceiling, so no domain could
            // hold the message; bounded here so the shift below cannot
            // overflow on a pathological witness.
            return None;
        }
        // **The `L`-row block** (`docs/pcs-interface.md` §4.2):
        // `⌈n_slots / C⌉` rows.
        let l_rows = wit.n_slots.div_ceil(n_cols);
        // The row sumcheck needs a 4-row cube, and under `Hiding` the
        // mask support must strictly contain the half-cube — which
        // `ligero::layout::committed_rows` pads for, so a candidate
        // never *violates* it; what it can fail is having too few rows
        // to pad from.
        if p_rows + l_rows < 2 {
            return None;
        }
        debug_assert_eq!(n_cols, 1usize << log_cols, "a power-of-two unit count fills the box row");
        Some(Grid { p_rows: p_rows.next_power_of_two(), committed: p_rows, l_rows, log_wit_cols: log_cols })
    }

    /// Resolve a region candidate over the domain range and keep it if it
    /// scores best. Ties keep the incumbent (`docs/pcs-interface.md` §4.2).
    fn score_region(wit: &Witness, grid: Grid, opts: &SearchOpts, best: &mut Option<(f64, Shape<M>)>) {
        let (rows, n_cols) = (grid.committed + grid.l_rows, grid.wit_cols());
        // Search-range floor only (`resolved` recomputes the real
        // geometry): the smallest domain that could hold the cube at the
        // COMMITTED width, which is what the message is.
        let cube = M::layout(rows, n_cols, MAX_LOG, 1).cube_cols();
        let ld_min = log2_ceil(cube + 2);
        let ld_max = MAX_LOG.min(DOMAIN_CAP);
        let lds: Vec<usize> = match (opts.log_domain, opts.rate0) {
            (Some(ld), _) => vec![ld],
            (None, Some(r)) => vec![grid.log_wit_cols + r],
            (None, None) => (ld_min..=(ld_min + 8).min(ld_max)).collect(),
        };
        for ld in lds {
            if ld > ld_max {
                continue;
            }
            let shape = Shape::<M> {
                // `m` is the box-axis witness length rounded up, so
                // `n0()` stays "the cell cube's log"; the exact count
                // `encode_ratio` divides by is `witness_cells()`.
                m: log2_ceil(wit.n_bits),
                // The display cube; the row sumcheck's round count is
                // `layout().nu()`.
                k0: log2_ceil(rows),
                rows,
                log_domain: ld,
                grind: opts.grind,
                target: opts.target,
                eta: opts.eta,
                n_queries: 0,
                query_grind: 0,
                fold_grind: 0,
                q: 0,
                grid,
                cells: wit.n_bits.div_ceil(morps_field::PACKING),
                _mode: PhantomData,
            };
            let Some(shape) = shape.resolved() else {
                continue;
            };
            let costs = shape.costs();
            if let Some(cap) = opts.max_encode
                && costs.encode_ratio > cap
            {
                continue;
            }
            let base = match opts.objective {
                Objective::ProofBytes => costs.proof_bytes,
                Objective::VerifierPerms => costs.verifier_perms as f64,
            };
            if best.as_ref().is_none_or(|(b, _)| base < *b) {
                *best = Some((base, shape));
            }
        }
    }

    /// One-line summary, e.g. `512x2048 in 2^9x2^11 +2L | 1/4`: the
    /// committed `P`-rows and columns, the box, the `L`-row block and the
    /// rate.
    pub fn describe(&self) -> String {
        let g = &self.grid;
        format!("{}x{} in 2^{}x2^{} +{}L | 1/{}", g.committed, g.wit_cols(), log2_ceil(g.p_rows), g.log_wit_cols, g.l_rows, 1usize << self.rate0())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use morps_artifact::mode::Plain;

    /// **Every challenge class reaches the target** (`docs/pcs-interface.md`
    /// §9), at each rate, target and mode the analysis tabulates — and each
    /// class's price is recomputed here from the closed forms, so a term
    /// dropped from [`Shape::challenge_classes`] (the fold grind, the list
    /// term, the query grind) fails one of the two. The query class is
    /// tight: its grind is trimmed to what the chosen count leaves, so it
    /// passes the target by less than one bit.
    #[test]
    fn every_challenge_class_reaches_the_target() {
        let wit = keccak_like(1760 * 4096, 4096);
        for rate0 in [4usize, 5, 6] {
            for target in [100.0, 110.0, 120.0] {
                let opts = SearchOpts { rate0: Some(rate0), target, ..Default::default() };
                let h = Shape::<Hiding>::search_for(&wit, &opts).expect("a hiding shape");
                let p = Shape::<Plain>::search_for(&wit, &opts).expect("a plain shape");
                for (classes, (query_grind, fold_grind)) in
                    [(h.challenge_classes(), (h.query_grind, h.fold_grind)), (p.challenge_classes(), (p.query_grind, p.fold_grind))]
                {
                    let what = format!("1/{} at {target}", 1 << rate0);
                    assert_eq!(classes.len(), 5, "{what}: sample, fold, batch, column, queries");
                    for c in &classes {
                        assert!(c.total >= target - BITS_TOLERANCE, "{what}: {} is worth {:.2} bits", c.name, c.total);
                        assert!((c.total - (128.0 - c.exceptional_bits + c.grind as f64)).abs() < 1e-9);
                    }
                    assert_eq!(classes[1].grind, fold_grind, "{what}: the fold class carries the fold grind");
                    assert_eq!(classes[4].grind, query_grind, "{what}: the queries carry the query grind");
                    assert!(classes[4].total - target < 1.0, "{what}: the queries pass the target by {:.3} bits", classes[4].total - target);
                    assert!(query_grind <= opts.grind, "{what}: the schedule grinds at most the request");
                }
                // The closed forms, written out again.
                let l = h.layout();
                let (n, k) = (1usize << h.log_domain, l.msg_len());
                let rho = (k - 1) as f64 / n as f64;
                let eta = rho.sqrt() / 6.0;
                let t: f64 = 3.5;
                let b_jet = (t / rho.sqrt()).ceil() - 1.0;
                let a = ((rho.sqrt() + eta) * n as f64).ceil();
                let johnson = (n as f64 * (a - k as f64 + 1.0) / (a * a - n as f64 * (k as f64 - 1.0))).floor();
                let list = b_jet.min(johnson).max(1.0);
                let fold = 128.0 - (n as f64 - a + 1.0 + 2.0 * list).log2();
                let per_q = -(a / n as f64).log2();
                let c = h.challenge_classes();
                assert!((c[1].total - fold - h.fold_grind as f64).abs() < 1e-9, "the fold round's bits");
                assert_eq!(h.fold_grind, (target - fold - 1e-9).ceil().max(0.0) as u32, "the fold grind");
                let q_bits = h.n_queries as f64 * per_q;
                assert_eq!(h.query_grind, (target - q_bits - 1e-9).ceil().max(0.0) as u32, "the query grind");
                assert!((c[4].total - q_bits - h.query_grind as f64).abs() < 1e-9, "the queries' bits");
                let budget = DEFAULT_QUERY_GRIND as f64;
                assert_eq!(h.n_queries, ((target - budget) / per_q).ceil() as usize, "the query count, at the requested grind");
            }
        }
    }

    /// **The proximity-gap analysis's numbers:** at `n = 2^16`, rate 1/64 and `η = √ρ/6`, `log₂|E|` is 28.84, a query
    /// 2.778 bits; the 16-bit grind budget picks 31 queries, 86.12 bits, which
    /// leave a 14-bit query grind. Then `docs/beep-opening.md` §6's table at
    /// `S` (`n = 2^15`, `K = 584`, `N_1 = 15`) and `S₂` (`2^16`, `1096`, `16`):
    /// the samples 159.4 and 155.9 bits, a BEEP fold round
    /// `128 − log₂(δn + 1 + 2L)` 113.24 and 112.23, so the fold grinds 0, 7
    /// and 11 bits at targets 112, 120 and 124 at `S`, and 0, 8 and 12 at
    /// `S₂`.
    #[test]
    fn the_rate_one_sixty_fourth_numbers() {
        let p = Proximity::new(1 << 16, 1025, DEFAULT_ETA).unwrap();
        assert_eq!((p.m, p.t()), (3, 3.5));
        assert!((p.log_exceptional() - 28.84).abs() < 0.01, "{}", p.log_exceptional());
        assert_eq!(p.b_jet(), 27);

        assert!((p.per_query_bits() - 2.778).abs() < 0.001, "{}", p.per_query_bits());
        assert_eq!(p.list_size(), 23, "the Johnson form is the smaller");
        for (log_n, k, n_1, sample, fold, grinds) in [(15, 584, 15, 159.4, 113.24, (0, 7, 11)), (16, 1096, 16, 155.9, 112.23, (0, 8, 12))] {
            let b = Proximity::new(1 << log_n, k, DEFAULT_ETA).unwrap();
            assert!((b.sample_bits(n_1) - sample).abs() < 0.05, "{log_n}: the samples {}", b.sample_bits(n_1));
            assert!((b.fold_round_bits() - fold).abs() < 0.005, "{log_n}: the fold round {}", b.fold_round_bits());
            let g = |t: f64| grind_to(t, b.fold_round_bits());
            assert_eq!((g(112.0), g(120.0), g(124.0)), grinds, "{log_n}: the fold grinds");
        }
        assert_eq!(((100.0 - DEFAULT_QUERY_GRIND as f64) / p.per_query_bits()).ceil(), 31.0);
        assert_eq!(grind_to(100.0, 31.0 * p.per_query_bits()), 14, "31 queries are 86.12 bits");
        // A fixed slack is still a parameter: η = 0.02 prices the query at
        // −log₂(A/n) at that slack.
        let f = Proximity::new(1 << 16, 1025, Eta::Fixed(0.02)).unwrap();
        assert!(f.per_query_bits() > p.per_query_bits());
    }

    #[test]
    fn ligero_shape_is_consistent() {
        let sh = Shape::<Plain>::ligero(24, 6, 4, 16, 100.0).unwrap();
        assert_eq!(sh.n0(), 17);
        assert_eq!(sh.log_wit_cols(), 11);
        assert_eq!(sh.rate0(), 4);
        assert_eq!(sh.q, 0, "a plain shape has no query-padding block");
        assert_eq!(sh.rows, 64, "plain commits the full row cube");
        // Johnson at rate 1/16 with 16 bits of grinding: ~48 queries.
        assert!((40..=50).contains(&sh.n_queries), "queries {}", sh.n_queries);
    }

    /// The hiding layout's message is longer at the same domain, so it buys the
    /// same target with more queries.
    #[test]
    fn the_layout_moves_the_schedule() {
        let p = Shape::<Plain>::ligero(24, 6, 4, 16, 100.0).unwrap();
        let h = Shape::<Hiding>::ligero(24, 6, 4, 16, 100.0).unwrap();
        assert!(h.n_queries >= p.n_queries, "{} vs {}", h.n_queries, p.n_queries);
        assert_eq!(p.q, 0);
        assert!(h.q > 0);
    }

    /// A Keccak-like witness: states of `2^12` box bits, plus a slot
    /// count.
    fn keccak_like(n_bits: usize, n_slots: usize) -> Witness {
        Witness::new(n_bits, 4096).with_slots(n_slots)
    }

    /// The region geometry: `C` a whole number of units and the whole box row,
    /// the `L`-row block big enough for the slots, the box the
    /// smallest power of two around the region, the rows covering the witness.
    /// `zk/tests.rs`'s `the_search_returns_a_box_and_a_region` opens one.
    #[test]
    fn a_searched_region_covers_its_witness() {
        for n_states in [1_000usize, 13_000, 16_384] {
            let wit = keccak_like(n_states * 4096, 4096);
            let opts = SearchOpts { rate0: Some(2), ..Default::default() };
            let s = Shape::<Hiding>::search_for(&wit, &opts).unwrap();
            let r = s.grid;
            let what = format!("{n_states} states");
            let per_unit = 4096 / 128; // cells in a state
            let n_cols = r.wit_cols();
            let n_units = n_cols / per_unit;
            assert_eq!(n_cols, n_units * per_unit, "{what}: C is whole units and the whole box row");
            assert!(n_units.is_power_of_two(), "{what}: a power-of-two unit count");
            assert!(n_units * r.committed >= n_states, "{what}: the region covers it");
            assert!((n_units * (r.committed - 1)) < n_states, "{what}: and not by a whole row");
            assert_eq!(r.p_rows, r.committed.next_power_of_two(), "{what}: the box is tight");
            assert!(r.l_rows * n_cols >= 4096, "{what}: the slots fit");
            assert!((r.l_rows - 1) * n_cols < 4096, "{what}: tightly");
            // The layout the shape denotes is the one the region says.
            let l = s.layout();
            assert_eq!(l.p_rows(), r.committed);
            assert_eq!(l.wit_cols, n_cols);
            l.validate();
        }
    }
}
