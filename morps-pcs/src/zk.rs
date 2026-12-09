//! The linear-query PCS: zk-Ligero with in-protocol ring switching (the
//! private `ligero` module, `docs/zk-lincheck.md`), at either mode
//! (`docs/pcs-interface.md` §5).
//!
//! [`Pcs::build`] of a [`PcsShape`] is the one constructor; [`Pcs::open`]
//! and [`Pcs::verify`] take a `&[Constraint]` in λ order
//! (`docs/pcs-interface.md` §2), which `Constraints` presents to the backend
//! as its one constraint source. The prover states the same constraints as
//! the verifier, since the ring-switch message `t` needs the full weight
//! structure; a rank-1 term's fold ([`Folded`]) is a prover input, never on
//! the wire (§2.3). `commit` takes the proof's [`ProverSeed`], from which
//! only [`Hiding`] draws. The grid and the committed rows are §4.4; the
//! orbit pass's fast paths are `docs/sumcheck-kernels.md` §8.2.

pub use crate::ligero::layout::Layout;
use crate::mode::Mode;
use morps_artifact::mode::Hiding;

use crate::ligero::commit::{Committed, commit_from as zk_commit};
pub(crate) use crate::ligero::constraints::Constraints;
use crate::ligero::protocol;
pub use crate::ligero::protocol::{batch_size, mask_count};
use morps_core::F128;
use morps_core::channel::{Prover, Verifier};
use morps_core::cs::{self, Constraint, Folded, Grid};
use morps_core::sym::{Plain, Sinks};
use morps_hash::prg::ProverSeed;

use morps_artifact::artifact::MAX_LOG;
use morps_core::VerifyError;
use morps_core::cs::Pcs as _;
use std::marker::PhantomData;

/// Prover state retained between commit and open: the cells, the salt
/// stream and the held Merkle tree (`docs/pcs-interface.md` §7).
pub struct ZkProverData(pub(crate) Committed);

impl ZkProverData {
    /// The committed codeword, every position's column (`[pos][row]`),
    /// re-encoded from the cells (no codeword is held). Test-only: it lets a
    /// test check the prover's output against the additive NTT and the CART
    /// encoder.
    #[cfg(any(test, feature = "testing"))]
    pub fn codeword_columns(&self) -> Vec<Vec<F128>> {
        let cw_len = self.0.layout.codeword_len();
        self.0.columns(&(0..cw_len).collect::<Vec<_>>())
    }
}

/// Where an opening's bytes go. The parts sum to [`ZkProof::size_bytes`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg(any(test, feature = "testing"))]
pub struct ProofBreakdown {
    /// The whole opening; the sum of the parts below.
    pub total: usize,
    /// The ring-switch message `t`.
    pub ring_switch: usize,
    /// The sumcheck's `[c₀, c₂]` pairs: `ν + ν_c` of them, the row rounds then
    /// the column rounds (`docs/zk-lincheck.md` §3.3).
    pub rounds: usize,
    /// The samples' answers of rounds `2 … ν` (`docs/beep-opening.md` §2;
    /// round 1's are the commitment's).
    pub answers: usize,
    /// The row RLC `ū`, `K` field elements.
    pub u_bar: usize,
    /// The opened columns: a salt and one symbol per committed row each.
    pub columns: usize,
    /// The Merkle paths. The cap is the commitment, not part of the
    /// opening (32 bytes a digest).
    pub merkle: usize,
    /// The grinding nonces: the query phase's and each ground row round's.
    pub pow: usize,
}

/// An opening proof: its messages as the stream carried them and its
/// trailer ([`protocol::Proof`]'s fields).
#[cfg(any(test, feature = "testing"))]
pub use protocol::Proof as ZkProof;

#[cfg(any(test, feature = "testing"))]
impl ZkProof {
    /// Wire size in field bytes: the query nonce at eight, each row round's
    /// nonce a sixteen-byte element as the proof file stores it
    /// (`morps_artifact::file::FileShape::proof_bytes`). Positions are not sent
    /// (they are squeezed), and the cap is the commitment's (32 bytes a
    /// digest). The proof file's framing is
    /// [`morps_artifact::file`]'s (`docs/proof-format.md` §6).
    pub fn size_bytes(&self) -> usize {
        self.breakdown().total
    }

    /// [`Self::size_bytes`] split by component; see [`ProofBreakdown`].
    pub fn breakdown(&self) -> ProofBreakdown {
        let ring_switch = 16 * self.orbit.len(); // t, the sent orbit values (127 of them)
        let rounds = 32 * self.rounds.len(); // (c₀, c₂) per sumcheck round (ν + ν_c)
        let answers = 64 * self.answers.len(); // four a sampled round
        let u_bar = 16 * self.u_bar.len();
        // A column is a salt and one 16-byte symbol per committed row
        // (`docs/packing-field.md` §4.3).
        let columns = self.opened.columns.len() * (16 + self.leaf_symbol_bytes);
        let merkle = 32 * self.opened.siblings.len();
        let pow = 8 + 16 * self.fold_nonces.len(); // the query's nonce, the rounds' (an element each)
        let total = ring_switch + rounds + answers + u_bar + columns + merkle + pow;
        ProofBreakdown { total, ring_switch, rounds, answers, u_bar, columns, merkle, pow }
    }

    /// The opening read off `r`, its columns and siblings `opened`'s: the
    /// reads of [`morps_artifact::security::OpeningDims::events`] in stream
    /// order. `dims` and `leaf_symbol_bytes` are the verifier's, from its
    /// artifact ([`morps_artifact::security::OpeningDims::of_set`],
    /// [`Pcs::opening_dims`]); only the stream is the proof's. Proof bytes
    /// never panic it: a short stream or a malformed nonce is a
    /// [`VerifyError`]. It checks no value; that is [`Pcs::verify`]'s.
    ///
    /// # Errors
    ///
    /// If the stream ends early, or a nonce's element has a nonzero high
    /// half (`docs/proof-format.md` §3.3).
    pub fn decode(
        r: &mut morps_core::wire::ProofReader<'_>,
        dims: &morps_artifact::security::OpeningDims,
        leaf_symbol_bytes: usize,
        opened: &morps_core::query::Opened,
    ) -> Result<Self, VerifyError> {
        use morps_artifact::security::OpeningEvent;
        use morps_core::StreamError;
        use morps_core::channel::Tag;
        let nonce = |e: F128, at: &'static str, index: usize| u64::try_from(e.to_u128()).map_err(|_| VerifyError::Reject { at, index });
        let (mut orbit, mut rounds, mut u_bar, mut fold_nonces, mut pow_nonce) = (Vec::new(), Vec::with_capacity(dims.rounds), Vec::new(), Vec::new(), 0);
        let mut answers = Vec::new();
        for e in dims.events() {
            let OpeningEvent::Read(tag) = e else { continue };
            let m = r.next(tag.arity()).ok_or(StreamError::Exhausted { tag: tag as u8 })?;
            let m = &m[..tag.arity()];
            match tag {
                Tag::SHatHead | Tag::SHat => orbit.extend_from_slice(m),
                Tag::RoundPair => rounds.push([m[0], m[1]]),
                // The row rounds come first, so a fold nonce's round is its index.
                Tag::FoldNonce => fold_nonces.push(nonce(m[0], "pcs fold nonce", fold_nonces.len())?),
                Tag::UBar => u_bar.extend_from_slice(m),
                Tag::SampleAnswers => answers.push([m[0], m[1], m[2], m[3]]),
                Tag::PowNonce => pow_nonce = nonce(m[0], "pcs nonce", 0)?,
                _ => unreachable!("an opening reads no {tag:?}"),
            }
        }
        Ok(Self { orbit, rounds, answers, u_bar, pow_nonce, fold_nonces, opened: opened.clone(), leaf_symbol_bytes })
    }
}

/// A Ligero PCS instance bound to one geometry and one mode.
///
/// `M` ([`crate::mode`]) picks the [`Layout`] constructor at
/// [`Pcs::build`] and reaches no body: `commit`, `open` and `verify`
/// read the `Layout` (`docs/pcs-interface.md` §5,
/// `morps-pcs/tests/mode_stays_at_the_boundary.rs`). A function taking
/// `&Pcs<Hiding>` cannot be handed a plain instance.
#[derive(Clone, Debug)]
pub struct Pcs<M: Mode> {
    /// The recipe it was built by, its grid's committed rows the layout's.
    shape: PcsShape,
    layout: Layout,
    /// The opening's encoder at the layout's dimensions, built once and
    /// shared by its clones.
    code: std::sync::Arc<morps_core::code::OpeningCode>,
    /// The mode, carried for the caller's types and read by nothing.
    _mode: PhantomData<M>,
}

/// The hiding instantiation.
pub type ZkPcs = Pcs<Hiding>;

/// The empty-mask instantiation: binding, not hiding.
pub type PlainPcs = Pcs<morps_artifact::mode::Plain>;

use crate::geometry::PcsShape;
use crate::shape::Shape;

/// The hiding instantiation of [`Shape`]. A default type parameter does not
/// apply in expression position, so this saves writing
/// `Shape::<Hiding>::search_for(..)`.
pub type ZkShape = Shape<Hiding>;

impl<M: Mode> Pcs<M> {
    /// **The one constructor** (`docs/pcs-interface.md` §4.1): the PCS of
    /// `shape` in mode `M`. `M` picks the [`Layout`] over the grid's
    /// committed `P`-rows and its `L`-rows, last among the support rows
    /// (before a hiding layout's random row): under [`Hiding`] the committed
    /// rows add the random row and, when the mask support needs them, zero
    /// pad rows; [`morps_artifact::mode::Plain`] commits the rows as they
    /// stand. Every bit-weighted species is confined to the `P`-rows
    /// (`docs/packing-field.md` §2); field cells are unrestricted.
    ///
    /// A boxed grid (`committed < p_rows`, `docs/zk-lincheck.md` §1) states
    /// the box: its rows past the committed ones are zeros — [`Self::commit`]
    /// refuses a nonzero bit there, a rank-1 weight there is dropped, and a
    /// named cell there is refused — and a hiding layout's zero pad rows are
    /// taken from them first. The built grid's `committed` is the rows the
    /// layout commits, so the shape [`Self::shape`] returns rebuilds this PCS.
    ///
    /// # Errors
    ///
    /// A grid or a domain past `2^MAX_LOG`, fewer than 2 witness rows or a
    /// box smaller than its committed rows, no query, a cube under 4 rows
    /// (under 8 for a hiding layout), or a domain that does not fit the
    /// message.
    pub fn build(shape: &PcsShape) -> Result<Self, String> {
        let PcsShape { grid, log_domain, n_queries, .. } = *shape;
        let Grid { p_rows: box_rows, committed: p_rows, l_rows, log_wit_cols } = grid;
        if morps_core::mle::log2_ceil(box_rows) + log_wit_cols > MAX_LOG {
            return Err(format!("a grid of {box_rows} P-rows of 2^{log_wit_cols} columns, past 2^{MAX_LOG}"));
        }
        let wit_cols = 1usize << log_wit_cols;
        let rows = p_rows + l_rows;
        if rows < 2 {
            return Err("need at least 2 witness rows".into());
        }
        if p_rows > box_rows {
            return Err(format!("{p_rows} committed P-rows do not fit a {box_rows}-row box"));
        }
        if n_queries < 1 {
            return Err("need at least one query".into());
        }
        let layout = M::layout(rows, wit_cols, log_domain, n_queries);
        if layout.nu() < 2 {
            return Err(format!("need at least a 4-row cube (got {} committed rows)", layout.n_rows));
        }
        // **A mask region needs `ν ≥ 3`**: the staircase theorem's
        // hypothesis (`docs/zk-lincheck.md` §4.4), held by the geometry
        // rather than assumed (`ligero::layout::MIN_MASK_NU`).
        if layout.masks() && layout.nu() < crate::ligero::layout::MIN_MASK_NU {
            return Err(format!(
                "a hiding layout needs an 8-row cube or larger (ν ≥ {}, docs/zk-lincheck.md \
                 §4.4); {rows} witness rows commit {} rows, ν = {}",
                crate::ligero::layout::MIN_MASK_NU,
                layout.n_rows,
                layout.nu()
            ));
        }
        // **The padding sits past the cube** (`docs/beep-opening.md` §3.4
        // item 2): the evader's positions must be injective in it.
        if layout.masks() && !layout.padding_fits_the_cube() {
            return Err(format!(
                "the query padding's {} coefficients do not fit the 2^{} column cube past its {} columns (docs/beep-opening.md §3.4)",
                layout.q_len(),
                layout.nu_cols(),
                layout.cube_cols()
            ));
        }
        if log_domain > MAX_LOG || layout.msg_len() >= (1usize << log_domain) {
            return Err(format!("domain 2^{log_domain} does not fit message length {}", layout.msg_len()));
        }
        // **A hiding layout's zero pad rows come out of the box first.**
        // The mask support must strictly contain the half-cube, so a
        // hiding layout may commit a few all-zero rows past its `L`-rows
        // ([`crate::ligero::layout::committed_rows`]) — and a box row
        // past the region is an all-zero row too, a `P`-row, `w` bits a
        // symbol where a pad row past the `L`-rows is 128. So the pad
        // rows are taken from the box's virtual rows while it has any:
        // the committed row count is the half-cube's either way, and no
        // row the layout did not already have to commit is committed.
        // An unboxed grid has none to give.
        let pads = layout.support_rows() - rows;
        let kept = p_rows + pads.min(box_rows - p_rows);
        // The layout's `L`-rows are the grid's: the support's tail, so
        // `p_rows()` is the head and every bit-weighted species is
        // confined to it (`docs/packing-field.md` §2). A hiding layout
        // adds pad rows and the random row *after* them, which is where
        // §2 puts the random row too.
        let layout = layout.with_p_rows(kept);
        debug_assert!(kept <= layout.support_rows(), "the committed P-rows are support rows");
        layout.validate();
        let code = std::sync::Arc::new(morps_core::code::OpeningCode::new(layout.log_domain, morps_core::mle::log2_ceil(layout.msg_len()))?);
        Ok(Self { shape: PcsShape { grid: Grid { committed: kept, ..grid }, ..*shape }, layout, code, _mode: PhantomData })
    }

    /// The recipe this instance was built by, its grid's `committed` the
    /// rows its layout commits: [`Self::build`] of it is this PCS.
    pub fn shape(&self) -> &PcsShape {
        &self.shape
    }

    /// The opening's proof-of-work ([`morps_artifact::security::Grind`]).
    pub fn grind(&self) -> morps_artifact::security::Grind {
        self.shape.grind
    }

    /// The backend layout (geometry including the mask region).
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// The soundness schedule's query count. Not derivable from
    /// [`Self::layout`]: `Layout::q` is the hiding query-padding budget, `0` at
    /// [`morps_artifact::mode::Plain`].
    pub fn n_queries(&self) -> usize {
        self.shape.n_queries
    }

    /// **What this opening's challenges are worth** at Johnson slack `eta`
    /// ([`morps_artifact::security::Security`]): every class priced at its own layout,
    /// domain, query count and grinds ([`morps_artifact::security::challenge_classes_at`]).
    /// One evaluation, no search.
    ///
    /// # Errors
    ///
    /// [`morps_artifact::security::Insecure::NoRadius`] for a rate with no positive
    /// radius.
    pub fn security(&self, eta: morps_artifact::security::Eta) -> Result<morps_artifact::security::Security, morps_artifact::security::Insecure> {
        morps_artifact::security::Security::at(&self.opening_dims(), eta)
    }

    /// **Whether this opening reaches `target` bits** round by round
    /// (`docs/pcs-interface.md` §9): its report ([`Self::security`])
    /// compared with `target` ([`morps_artifact::security::Security::reaches`]). What a
    /// consumer that requires a target checks; the decider reports instead.
    ///
    /// # Errors
    ///
    /// [`morps_artifact::security::Insecure::Short`] naming the weakest class if it falls
    /// short, [`morps_artifact::security::Insecure::NoRadius`] for a rate with no
    /// positive radius.
    pub fn reaches(&self, target: f64, eta: morps_artifact::security::Eta) -> Result<(), morps_artifact::security::Insecure> {
        self.security(eta)?.reaches(target)
    }

    /// **The `Pcs` a level's artifact opens, for a setup** ([`Self::build`]
    /// of [`PcsShape::of_artifact`] at the mode's PCS mode), which must be
    /// the one its record and its tape state: the committed rows the
    /// record's, the rows, the opening's numbers and the cap the tape's.
    ///
    /// # Errors
    ///
    /// [`morps_artifact::artifact::Rule::Setup`] if the geometry does not build, or builds another
    /// commitment or opening than the record's and the tape's.
    pub fn of_artifact<P: morps_artifact::mode::PadMode<Pcs = M>>(
        art: &morps_artifact::artifact::Artifact<P>,
    ) -> Result<Self, morps_artifact::artifact::ArtifactError> {
        let setup = |msg: String| morps_artifact::artifact::ArtifactError { rule: morps_artifact::artifact::Rule::Setup, msg };
        let shape = PcsShape::of_artifact(art)?;
        let pcs = Self::build(&shape).map_err(|e| setup(format!("the shape does not build its PCS: {e}")))?;
        let (l, rows) = (pcs.layout(), art.query.rows as usize);
        if pcs.shape != shape || l.n_rows != rows {
            return Err(setup(format!(
                "the record says {} P-rows and the tape {rows} rows; the PCS it builds commits {} and {}",
                shape.grid.committed,
                l.p_rows(),
                l.n_rows
            )));
        }
        if pcs.opening_dims() != art.dims || pcs.commitment_len() != morps_artifact::artifact::cap_reads(&art.tape) {
            return Err(setup("the geometry builds another opening than the tape's".into()));
        }
        Ok(pcs)
    }

    /// The numbers the opening's transcript depends on
    /// ([`morps_artifact::security::OpeningDims`]): the PCS's shape and nothing of the batch.
    pub fn opening_dims(&self) -> morps_artifact::security::OpeningDims {
        self.layout.opening_dims(self.shape.n_queries, self.shape.grind)
    }

    /// The encoder its opening's query set names (`pcs.encode`), built with
    /// the instance and shared by its clones.
    pub fn code(&self) -> &morps_core::code::OpeningCode {
        &self.code
    }

    /// [`Self::code`], shared: for a holder that keeps the code and not the
    /// PCS, such as a parent's setup of a child of another mode.
    pub fn shared_code(&self) -> std::sync::Arc<morps_core::code::OpeningCode> {
        self.code.clone()
    }

    /// The opening read off `stream`, exactly its messages (`t`, the rounds,
    /// `ū`, the nonce: `docs/proof-format.md` §2.1), with `opened`'s columns
    /// and siblings beside them: the typed view of an opening sent on a
    /// handle ([`cs::Pcs::open`]).
    ///
    /// # Errors
    ///
    /// If the stream ends early or runs past the nonce, or the nonce's
    /// element has a nonzero high half.
    #[cfg(any(test, feature = "testing"))]
    pub fn proof_of(&self, stream: &[u8], opened: &morps_core::query::Opened) -> Result<ZkProof, VerifyError> {
        let mut r = morps_core::wire::ProofReader::new(stream);
        let proof = ZkProof::decode(&mut r, &self.opening_dims(), self.layout.leaf_symbol_bytes(), opened)?;
        match r.remaining() {
            0 => Ok(proof),
            _ => Err(morps_core::StreamError::Trailing.into()),
        }
    }

    /// The prover's batch as the opening's constraint source.
    fn prover_batch<'a>(&'a self, constraints: &'a [Constraint], folded: &'a [Folded<'a>]) -> Constraints<'a> {
        assert!(!constraints.is_empty(), "at least one constraint");
        self.source(constraints).and_then(|c| c.with_folded(folded)).expect("prover-side batch shape")
    }

    /// **The whole opening, for a test** that holds its trailer
    /// (`docs/pcs-interface.md` §1.1): `opened` set as the handle's advice and
    /// [`cs::Pcs::verify`] over `cap`'s elements. `cap` is a
    /// [`morps_core::cs::read_commitment`] result, so the commitment was read
    /// off the stream before `λ` (`docs/transcript.md` rule 5). Test-only, as
    /// the batch a test hands in is lifted (`morps_core::cs::lift_batch`).
    ///
    /// # Errors
    ///
    /// As [`cs::Pcs::verify`].
    #[cfg(any(test, feature = "testing"))]
    pub fn verify<'r, D: morps_core::sym::Domain>(
        &self,
        (cap, sample): &(morps_core::sym::Fixed<Vec<morps_hash::Digest>>, cs::Sample<D::Val>),
        constraints: &[Constraint<D::Val>],
        opened: &'r morps_core::query::Opened,
        v: &mut Verifier<'r, D>,
    ) -> Result<(), VerifyError> {
        v.set_advice(opened.advice());
        let k = v.constants();
        let cap: Vec<D::Val> = cap.get().iter().flat_map(|d| morps_core::channel::bytes_as_elements(d)).map(|x| k.constant(x)).collect();
        cs::Pcs::verify(self, &cap, sample, constraints, v)
    }

    /// The opening's row half (`ligero::protocol::verify_row_half`): the
    /// batch, the rounds and the terminal `μ̃(ξ)·ũ(ξ)`, which a test records
    /// alone; [`cs::Pcs::verify`] runs it, then [`Self::verify_queries`].
    pub fn verify_rows<D: morps_core::sym::Domain>(
        &self,
        sample: &cs::Sample<D::Val>,
        constraints: &[Constraint<D::Val>],
        v: &mut Verifier<D>,
    ) -> Result<protocol::RowHalf<D::Val>, VerifyError> {
        let src = self.verifier_batch(constraints)?;
        protocol::verify_row_half(&self.layout, sample, &[&src], self.shape.grind.fold, v)
    }

    /// The opening's query half (`ligero::protocol::verify_query_half`): the
    /// nonce, the grinds and the queries, continuing where
    /// [`Self::verify_rows`] left the handle, `cap` the commitment's two
    /// elements an entry and the trailer the handle's advice. The stream ends
    /// at the nonce.
    pub fn verify_queries<D: morps_core::sym::Domain>(&self, cap: &[D::Val], rows: &protocol::RowHalf<D::Val>, v: &mut Verifier<D>) -> Result<(), VerifyError> {
        if cap.len() != 2 * cs::Pcs::commitment_len(self) {
            return Err(format!("a cap of {} elements, this PCS commits with {} entries", cap.len(), cs::Pcs::commitment_len(self)).into());
        }
        protocol::verify_query_half(&self.layout, &self.code, cap, self.shape.n_queries, self.shape.grind, rows, v)
    }

    /// The verifier's batch as the opening's constraint source, and the check
    /// that the commitment is a cap of this PCS's size.
    fn verifier_batch<'a, V: morps_core::sym::Arith>(&'a self, constraints: &'a [Constraint<V>]) -> Result<Constraints<'a, V>, String> {
        if constraints.is_empty() {
            // An opening of nothing proves nothing about the caller's
            // statement (only the backend's own mask constraints), so it
            // is a shape error rather than a vacuous accept.
            return Err("at least one constraint".into());
        }
        self.source(constraints)
    }

    /// `cs` as the opening's constraint source on this PCS's grid, moved
    /// onto its committed rows.
    fn source<'a, V: morps_core::sym::Arith>(&'a self, cs: &'a [Constraint<V>]) -> Result<Constraints<'a, V>, String> {
        Constraints::new(&self.shape.grid, cs)?.with_row_map(&self.shape.grid)
    }
}

/// **Ligero as the driver's PCS** (`docs/pcs-interface.md` §1.1): the
/// commitment is the Merkle cap, the opening the ring switch, the row and
/// column sumchecks and the queries, the trailer the opened columns.
impl<M: Mode> cs::Pcs for Pcs<M> {
    type Mode = M;
    type ProverData = ZkProverData;
    type Sampled = [F128; crate::ligero::layout::SAMPLES];
    type Opened = morps_core::query::Opened;

    /// The witness grid: what the sources address.
    fn grid(&self) -> Grid {
        self.shape.grid
    }

    /// Entries in the cap: `2^c`, `c` the cap depth the geometry and query
    /// count fix.
    fn commitment_len(&self) -> usize {
        self.layout.cap_len(self.shape.n_queries)
    }

    /// Commit to the packed witness: hiding under [`morps_artifact::mode::Hiding`],
    /// binding-only under [`morps_artifact::mode::Plain`], which draws nothing from
    /// `seed`. Under [`Hiding`] the commitment is hiding exactly when
    /// `seed` is secret; it is spent here.
    fn commit(&self, packed_bits: &[F128], seed: ProverSeed) -> (Vec<morps_hash::Digest>, ZkProverData) {
        assert_eq!(packed_bits.len(), self.shape.grid.packed_len(), "packed witness size");
        morps_core::probe::mark("pcs.commit.cells");
        // **The caller's packed words read as cells**
        // (`docs/packing-field.md` §2): every cell is a word.
        //
        // **Committed rows only** (`docs/zk-lincheck.md` §1, "the box is
        // virtual"): the box's rows past the region are virtual zeros, so
        // they are checked zero here and read no further — the one place a
        // nonzero bit there could be let in.
        let (kept, (from, to)) = (self.shape.grid.committed, self.shape.grid.virtual_words());
        if let Some(k) = packed_bits[from..to].iter().position(|w| !w.is_zero()) {
            panic!(
                "packed word {} is on virtual row {} of the {}-row box, and a virtual \
                 row is zero by definition: only the {kept} committed P-rows carry data \
                 (docs/zk-lincheck.md §1, the box is virtual)",
                from + k,
                (from + k) / self.shape.grid.wit_cols(),
                self.shape.grid.p_rows,
            );
        }
        // Zero pad rows (support rows past the real grid, no weight). A
        // plain layout pads nothing. The cells are read in place
        // ([`Grid::committed_cell`]), so the commitment builds its cells
        // with no witness copy beside them.
        let real = kept + self.shape.grid.l_rows;
        debug_assert!(real <= self.layout.support_rows());
        let grid = &self.shape.grid;
        let read = |r: usize, c: usize| {
            if r < real { grid.committed_cell(packed_bits, r, c) } else { F128::ZERO }
        };
        let cmt = zk_commit(&self.layout, read, self.shape.n_queries, &seed);
        (cmt.cap.clone(), ZkProverData(cmt))
    }

    /// Two points and their answers on the commitment's halves
    /// (`docs/beep-opening.md` §3.2 rows 1–2).
    fn sample_shape(&self) -> cs::SampleShape {
        protocol::sample_shape()
    }

    /// The commitment's sample (`protocol::send_sample`): its points, for
    /// the opening.
    fn sample<S: Sinks>(&self, pd: &ZkProverData, p: &mut Prover<S>) -> Self::Sampled {
        protocol::send_sample(&pd.0, p)
    }

    /// The opening: one λ-batch over the constraint list in the order given
    /// (the powers λ, λ², … are assigned in it, so the order is on the
    /// wire), with the prover's folds of rank-1 terms ([`Folded`]). The
    /// constraints must hold on the committed grid and reach
    /// [`cs::Pcs::verify`] in the same order. A batch that does not fit the grid panics (the
    /// verifier returns the error).
    ///
    /// **The caller's transcript binds the statement**: the handle has sent
    /// the commitment ([`morps_core::cs::send_commitment`]) and bound every value the batch
    /// claims before the opening, which binds nothing of its own and draws
    /// `λ` first (`docs/transcript.md` rule 5), as a level does. It sends at
    /// [`Plain`] whatever `S` is, through [`Prover::with_sinks`]: its messages
    /// carry no pads (`docs/zk-lincheck.md` §4). The messages go on the
    /// handle's log (`Pcs::proof_of`, test-only, reads them back); returns the proof
    /// file's trailer.
    fn open<S: Sinks>(
        &self,
        prover_data: &ZkProverData,
        sample: &Self::Sampled,
        constraints: &[Constraint],
        folded: &[Folded<'_>],
        p: &mut Prover<S>,
    ) -> morps_core::query::Opened {
        let src = self.prover_batch(constraints, folded);
        p.with_sinks(Plain, |p| protocol::prove_committed(&prover_data.0, sample, &[&src], self.shape.n_queries, self.shape.grind, p))
    }

    /// The trailer read under this mode's salt
    /// ([`morps_core::query::Opened::advice`]).
    fn advice<'a>(&self, opened: &'a morps_core::query::Opened) -> morps_core::query::Advice<'a> {
        opened.advice()
    }

    /// [`Pcs::verify_rows`] then [`Pcs::verify_queries`] on the same handle,
    /// over the batch [`cs::Pcs::open`] proved, in the same order; the query
    /// half's refusals at "the opening's query half".
    fn verify<D: morps_core::sym::Domain>(
        &self,
        commitment: &[D::Val],
        sample: &cs::Sample<D::Val>,
        batch: &[Constraint<D::Val>],
        v: &mut Verifier<D>,
    ) -> Result<(), VerifyError> {
        let rows = self.verify_rows(sample, batch, v)?;
        self.verify_queries(commitment, &rows, v).map_err(|e| e.at("the opening's query half"))
    }
}

#[cfg(test)]
mod tests;
