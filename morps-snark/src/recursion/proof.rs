//! One deployed proof: the selector level statement ([`RegionStatement`],
//! `docs/selector-level.md`) and its level over one commitment, one
//! transcript, one λ order and one opening (`docs/global-circuit.md` §5),
//! on the region its shape fixes.
//!
//! It proves that the committed witness is one Keccak table and that its
//! children's openings in it check. The level commits the dense permutation
//! inputs `D` of its children's openings ([`morps_iop::keccak::region::layout::HashLayout::of`], read off a
//! child's tape); the statement asserts that `X`, `Hashes`
//! and `Preimages` are one Keccak table over them, that every fixed cell
//! holds its constant, and that the tiles its consumers read
//! ([`Lowered::steps`]: the query check, the path steering, the SC
//! consumer) are that table's. The verifier key is the proof's public input
//! (`docs/recursion.md` §7), and the SC consumer states that
//! the child absorbed the same key. The level's configuration commits no
//! child; the children's accumulators arrive in the SC consumer's committed
//! block (§3.2).
//!
//! ## What is committed, and what is virtual
//!
//! 1. `X` is read through the level's witness block: the commitment holds
//!    the dense layout's bit string `D` ([`morps_iop::keccak::dense::pack`], placed by
//!    [`morps_iop::keccak::dense::DenseBox`]), and `X = G·D + c` is read back through
//!    the unpack matrix `G` ([`morps_iop::keccak::dense::dense_gather_artifact_in`]);
//!    the claim row on `G` carries `c̃` ([`RegionStatement::dense`]).
//! 2. Before `D`, the child verifier's committed cells `Aux`, 128
//!    bits each ([`DenseLayout::after_aux`], [`deployed_words`]), read by
//!    the SC consumer through its views' bit form ([`ScBits`]).
//! 3. The level's cursor starts at zero over
//!    [`morps_core::cs::regions::Regions::for_grid`], so the block is box bits
//!    `[0, 2^ν_wit)`: exactly the `P`-rows.
//! 4. Every element the level sends past the cap carries its own pad, in
//!    the level's pad runs (`docs/zk-pads.md` §2.1,
//!    `crate::Layout`).
//! 5. The box is virtual: the unpack matrix's column space is the box's
//!    `2^log_rows` rows, the region commits `p_rows` of them
//!    (`docs/zk-lincheck.md` §1, [`morps_pcs::ZkShape::pcs_shape`]).
//!
//! The statement's tables live only inside its run (`RegionStatementProver`).
//!
//! ## Order
//!
//! One transcript (`docs/matrix-folding.md` §5, `docs/zk-pads.md` §6):
//! the label and the verifier key; commit `(witness ‖ the SC consumer's
//! block ‖ the pads ‖ the free cells ‖ the system run)`; the cap; the
//! statement, the lincheck and the fold, every element padded; λ; the
//! system; the opening. Nothing past the cap but the system's landing is
//! read in the clear (`docs/transcript.md` §2).

use crate::recursion::LevelMode;
use crate::wiring::padded::ViewsBits;
use crate::{CompiledShape, PackedWitness, ProofContext, ProveIn, ProveOut};
use morps_artifact::file::ProofFile;
use morps_core::F128;
use morps_core::channel::Prover;
use morps_core::claim::{Accumulator, ProofConfig};
use morps_core::trace::Tape;
use morps_field::ZipEq;
use morps_hash::prg::ProverSeed;
use morps_sumcheck::matrix::{ColumnWeight, LinLift};
use morps_sumcheck::matrix::{FoldMatrixProver, OffsetLifted, Stacked};

use crate::recursion::consumer::{Consumer, ScStep, ScTriple, ScWitness};
use crate::recursion::lower::Lowered;
use crate::recursion::owed::OwedObject;
use crate::recursion::selector::{RegionStatement, RegionStatementProver};
use morps_core::cs::Pcs as _;
use morps_iop::keccak::State;
use morps_iop::keccak::dense::{DenseBox, DenseLayout};

/// The trit-phase depth the deployed prover's chain runs at; it moves the
/// prover's time and memory, never the wire. One deeper where the field's
/// products are the software kernel ([`morps_field::cmul::SOFTWARE`]: wasm),
/// since a trit round trades products for table work: there 7 is ~8% faster
/// than 6 over the deployed proof, and with PMULL ~6% slower.
pub const ELL: usize = if morps_field::cmul::SOFTWARE { 7 } else { 6 };

/// The statement a deployed proof runs: [`RegionStatement`] over `lowered`
/// (its layout, steps, numbering and deferred vectors, [`Lowered`]),
/// committing `dense`, with `owed` the
/// objects the SC consumer's child owes claims on and `config` the level's
/// configuration, `aux` the children's `Aux` run.
pub fn deployed_statement<'a>(
    lowered: &'a Lowered,
    dense: &'a DenseLayout,
    aux: &'a AuxRun,
    owed: &'a [OwedObject<'a>],
    config: &'a ProofConfig,
) -> RegionStatement<'a> {
    let (m, file) = (&lowered.matrices, &lowered.fixed);
    RegionStatement { layout: &lowered.hashes, consumers: &lowered.steps, params: m.params, dense, file, owed, config, aux, n_params: lowered.n_params }
}

/// What both sides of a deployed proof agree on before any proof exists:
/// the statement, the level's configuration and its deferred matrices.
/// The artifact's hash keys both handles
/// (`morps_core::channel::Prover::keyed`). The level's shape
/// ([`CompiledShape`], `docs/zk-pads.md` §9) is derived by
/// the prover ([`Self::derived`]) and by the verifier from the same
/// configuration and statement, and handed to
/// `prove_proof`, [`verify_proof`] or `trace_proof` beside this.
///
/// The level's five matrices are numbered by [`crate::recursion::lower::Matrices`]: the unpack
/// matrix, the Keccak round map and the SC
/// consumer's views, the child's `level.system` and `R`
/// ([`Lowered::config`]).
#[derive(Clone, Copy)]
pub struct Deployed<'a> {
    /// The statement's verifier half ([`deployed_statement`]).
    pub check: &'a RegionStatement<'a>,
    /// The level's configuration ([`Lowered::config`]).
    pub cfg: &'a ProofConfig,
    /// The level's deferred matrices at its master dims, in configuration
    /// order (the unpack matrix, [`lifted_map`] and
    /// [`ScBits::lifted`]'s three): what a native verifier answers the level's
    /// deferred leaves from (`crate::ProofContext::deferred`).
    pub deferred: &'a [&'a dyn FoldMatrixProver],
}

impl<'a> Deployed<'a> {
    /// **The level's shape** over `pcs` (`docs/zk-pads.md` §4, §2) with its
    /// source recording ([`CompiledShape::derived`]): its source tape
    /// recorded over zeros, compiled, and the grid laid out on the PCS's own
    /// allocator, which places the level's bits and cells on the right sides
    /// of the `L`-row seam. Derived once per shape; the artifact records it.
    ///
    /// # Errors
    ///
    /// The walk's, the compile's or the layout's refusal.
    pub fn derived<M: LevelMode>(&self, pcs: &morps_pcs::zk::Pcs<M::Pcs>) -> Result<crate::Derived, String> {
        CompiledShape::derived::<M, _, _>(pcs, self.cfg, self.check, self.deferred, morps_core::cs::regions::Regions::for_grid(&pcs.grid()))
    }

    /// The level context this proof is one of, at `shape`
    /// (`morps_snark`).
    pub fn context<'s, Sh>(&self, shape: &'s Sh) -> ProofContext<'s, RegionStatement<'a>, Sh>
    where
        'a: 's,
    {
        ProofContext { cfg: self.cfg, deferred: self.deferred, shape, statement: self.check }
    }
}

testing_pub! {
    /// What only the prover holds.
    #[derive(Clone, Copy)]
    struct ProofWitness<'a> {
        /// Every hash of every class ([`crate::recursion::case::DeployedCase::inputs`]),
        /// from which the statement builds its tables ([`RegionStatementProver`]).
        pub inputs: &'a [Vec<morps_iop::keccak::sponge::Absorbed>],
        /// The dense permutation inputs, class-major
        /// ([`morps_iop::keccak::sponge::dense_inputs`]), whose live lanes are committed
        /// ([`deployed_words`]).
        pub dense: &'a [State],
        /// The child verifier's `Aux` block, one field element per gate
        /// ([`crate::recursion::honest::Child::aux`]), committed as bits before `D`
        /// ([`DenseLayout::after_aux`]); [`DenseLayout::aux_cells`] long.
        pub aux: &'a [F128],
        /// The children the SC consumer proves: each one's verifier and witness,
        /// whose `Aux` blocks [`Self::aux`] stacks.
        pub sc: &'a [ScWitness<'a>],
    }
}

/// The System step's matrices at a level's dims, for a native verifier
/// ([`Deployed::deferred`]) and a prover's lincheck, in numbering order:
/// the views' bit form with its closed form ([`ViewsBits`]), each group's
/// `level.system`, and the rest's bit form.
pub struct ScBits<'a> {
    /// `V·(I⊗Φ)`: each group's `V`, at the widest group's rows past one
    /// group ([`crate::recursion::consumer::StackedMats::views`]).
    pub views: Vec<ViewsBits<'a>>,
    /// `R·(I⊗Φ)`, every group's.
    pub rest: ViewsBits<'a>,
    /// Each group's `level.system`, as the level accumulates it.
    pub middle: Vec<&'a crate::system::Stack>,
    /// The children a group's run verifies
    /// ([`crate::recursion::sc::ScShape::arity`]).
    pub arity: usize,
    /// The level's indices of `V`, each group's `level.system` and `R`.
    pub index: Vec<ScTriple<usize>>,
}

impl<'a> ScBits<'a> {
    /// The bit forms of `step`'s matrices.
    pub fn of(step: &'a ScStep) -> Self {
        let views = match &step.stacked {
            Some(s) => s.views.iter().map(|v| ViewsBits::new(v)).collect(),
            None => vec![ViewsBits::new(&step.groups[0].mats.views)],
        };
        Self {
            views,
            rest: ViewsBits::new(step.rest()),
            middle: step.groups.iter().map(|c| &*c.mats.middle).collect(),
            arity: step.groups[0].sc.shape.arity,
            index: step.groups.iter().map(|c| c.index).collect(),
        }
    }

    /// **`V` at the dims the configuration carries it at**
    /// (`ProofConfig::matrix_dims`): one group's views' bit form lifted
    /// into the level's cubes from its low corner (`docs/lowering.md`
    /// §5.4), one copy per child's `Aux` block on a block diagonal past one
    /// child ([`Stacked`], `docs/recursion.md` §10.2); past one group the
    /// groups' on a block diagonal of distinct blocks, the group above
    /// their rows and the widest group's cells (`docs/stacked-groups.md`
    /// §3).
    ///
    /// # Panics
    ///
    /// If the views' lift has no room for the child's or group's
    /// coordinates.
    pub fn views_lifted(&self, cfg: &ProofConfig) -> Box<dyn FoldMatrixProver + '_> {
        let (vr, vc) = cfg.matrix_dims(self.index[0].views);
        let mut lifts: Vec<OffsetLifted<'_>> = self.views.iter().map(|v| OffsetLifted::new(v, vr, vc, 0)).collect();
        match (lifts.len(), self.arity) {
            (1, 1) => Box::new(lifts.pop().expect("one group")),
            (1, k) => Box::new(Stacked::new(lifts.pop().expect("one group"), k).expect("the views' stack")),
            _ => Box::new(Stacked::of_blocks(lifts, self.views[0].nu_rows(), self.nu_cols()).expect("the groups' views")),
        }
    }

    /// The widest group's views' bit-form columns.
    fn nu_cols(&self) -> usize {
        self.views.iter().map(FoldMatrixProver::nu_cols).max().expect("a group")
    }

    /// The step's matrices at the dims the configuration carries them at,
    /// in numbering order: `V` ([`Self::views_lifted`]), each group's
    /// `level.system` and `R`'s bit form at their own.
    pub fn lifted(&self, cfg: &ProofConfig) -> Vec<Box<dyn FoldMatrixProver + '_>> {
        let mut out = vec![self.views_lifted(cfg)];
        for (m, ix) in self.middle.iter().zip_eq(&self.index) {
            let (mr, mc) = cfg.matrix_dims(ix.middle);
            out.push(Box::new(OffsetLifted::new(m.matrix(), mr, mc, 0)));
        }
        let (rr, rc) = cfg.matrix_dims(self.index[0].rest);
        out.push(Box::new(OffsetLifted::new(&self.rest, rr, rc, 0)));
        out
    }

    /// The same with their column faces, for a lincheck.
    ///
    /// # Panics
    ///
    /// As [`Self::views_lifted`].
    pub fn lin(&self, cfg: &ProofConfig) -> Vec<Box<dyn ColumnWeight + '_>> {
        let (vr, vc) = cfg.matrix_dims(self.index[0].views);
        let mut lifts: Vec<LinLift<'_>> = self.views.iter().map(|v| LinLift::low(v, vr, vc)).collect();
        let views: Box<dyn ColumnWeight + '_> = match (lifts.len(), self.arity) {
            (1, 1) => Box::new(lifts.pop().expect("one group")),
            (1, k) => Box::new(Stacked::new(lifts.pop().expect("one group"), k).expect("the views' stack")),
            _ => Box::new(Stacked::of_blocks(lifts, self.views[0].nu_rows(), self.nu_cols()).expect("the groups' views")),
        };
        let mut out = vec![views];
        for (m, ix) in self.middle.iter().zip_eq(&self.index) {
            let (mr, mc) = cfg.matrix_dims(ix.middle);
            out.push(Box::new(LinLift::low(m.matrix(), mr, mc)));
        }
        let (rr, rc) = cfg.matrix_dims(self.index[0].rest);
        out.push(Box::new(LinLift::low(&self.rest, rr, rc)));
        out
    }
}

/// The committed run as the level's witness: the child verifier's `Aux`
/// cells `aux`, 128 bits each in the packing basis (cell `c`'s bit `u` at
/// run bit `128·c + u`), then `D` ([`morps_iop::keccak::dense::pack`]) from
/// [`DenseLayout::start`], placed in the region's box
/// ([`DenseBox::words`]), as packed bits (box bit `i` at word
/// `i / 64`, bit `i % 64`; [`morps_core::bits::Bits`]' words).
/// What the level's packed path
/// ([`crate::WitnessIn::Packed`]) commits and streams.
///
/// # Errors
///
/// [`morps_iop::keccak::dense::pack`]'s, and an `aux` of another length than the
/// layout's `Aux` block.
pub fn deployed_words(
    dense: &DenseLayout,
    grid: &morps_core::cs::Grid,
    states: &[State],
    aux: &[F128],
    live: &morps_iop::keccak::live::Live<F128>,
) -> Result<Vec<u64>, String> {
    if aux.len() != dense.aux_cells() {
        return Err(format!("{} Aux cells, the dense layout places {}", aux.len(), dense.aux_cells()));
    }
    let mut run: Vec<u64> = aux.iter().flat_map(|x| [x.lo, x.hi]).collect();
    run.extend(morps_iop::keccak::dense::pack(dense, states, live)?);
    Ok(DenseBox::new(grid).words(&run))
}

/// **The committed `Aux` run** (`docs/recursion.md` §10.2,
/// `docs/lowering.md` §5.3): each group's children's `Aux`, child `c` at
/// `c·2^nu_cells` cells of its group's block, the last at its group's
/// capacity, zeros after its own, so one claim row on the views reads
/// every child ([`ScBits::views_lifted`]); group `g`'s block at
/// `g·K·2^{nu_cells}` of the widest group's cells, the group the top
/// coordinate of `V`'s columns (`docs/stacked-groups.md` §3). `D` follows
/// the last group's run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuxRun {
    /// Each group's block, in group order.
    pub groups: Vec<AuxBlock>,
}

/// One group's block of the [`AuxRun`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuxBlock {
    /// Its first cell.
    pub at: usize,
    /// `log₂` of a child's stride (`crate::wiring::padded::Views::nu_cells`).
    pub nu_cells: usize,
    /// Its children.
    pub arity: usize,
    /// The cells its last child's block is committed at.
    pub capacity: usize,
}

/// The run of no child: a level with no SC consumer's.
pub static NO_AUX: AuxRun = AuxRun { groups: Vec::new() };

impl AuxRun {
    /// The run of groups of `(nu_cells, arity)` each, every child's `Aux` of
    /// `lens` cells (slot order, group by group), group `g`'s last at
    /// `capacities[g]`.
    ///
    /// # Errors
    ///
    /// If the counts disagree, a child's `Aux` is wider than its block, a
    /// last block's capacity is below its child's cells or, beside other
    /// children, above the stride, or a group of several children is past
    /// the first (`matrix::Stacked` is over a low-corner lift).
    pub fn of(shapes: &[(usize, usize)], lens: &[usize], capacities: &[usize]) -> Result<Self, String> {
        if shapes.len() != capacities.len() || shapes.iter().map(|s| s.1).sum::<usize>() != lens.len() {
            return Err(format!("an Aux run of {} groups, {} capacities and {} children", shapes.len(), capacities.len(), lens.len()));
        }
        let (mut groups, mut end, mut first) = (Vec::new(), 0usize, 0usize);
        for (g, (&(nu_cells, arity), &capacity)) in shapes.iter().zip_eq(capacities).enumerate() {
            let stride = 1usize << nu_cells;
            let own = &lens[first..first + arity];
            first += arity;
            let (last, rest) = own.split_last().ok_or("an Aux run of no child")?;
            if rest.iter().any(|&n| n > stride) || *last > capacity || (!rest.is_empty() && capacity > stride) {
                return Err(format!("{} children's Aux of {own:?} cells in blocks of {stride}, the last at {capacity}", own.len()));
            }
            if g > 0 && arity > 1 {
                return Err(format!("group {g} of {arity} children: a stack of views is over the low corner alone"));
            }
            let at = Self::block_at(shapes, g);
            if end > at {
                return Err(format!("group {g}'s Aux block at {at} is past group {}'s end at {end}", g - 1));
            }
            end = at + rest.len() * stride + capacity;
            groups.push(AuxBlock { at, nu_cells, arity, capacity });
        }
        Ok(Self { groups })
    }

    /// Group `g`'s first cell in a run of groups `shapes` ([`Self::of`]):
    /// `g·K·2^{nu_cells}` of the widest group's cells, the group the top
    /// coordinate of `V`'s columns (`docs/stacked-groups.md` §3).
    fn block_at(shapes: &[(usize, usize)], g: usize) -> usize {
        (g * shapes[g].1) << shapes.iter().map(|s| s.0).max().unwrap_or(0)
    }

    /// **Every group's capacity in a run of groups `shapes` whose last
    /// group's last child is at `capacity`** (`docs/family-setup.md` §4): an
    /// earlier group's the cells from its last child's block to the next
    /// group's, the widest [`Self::of`] admits; zero where the next block
    /// leaves none, which [`Self::of`] refuses.
    pub fn capacities(shapes: &[(usize, usize)], capacity: usize) -> Vec<usize> {
        let gap = |g: usize| Self::block_at(shapes, g + 1).saturating_sub(Self::block_at(shapes, g) + ((shapes[g].1 - 1) << shapes[g].0));
        (0..shapes.len()).map(|g| if g + 1 < shapes.len() { gap(g) } else { capacity }).collect()
    }

    /// The run's cells: to the last group's last block's capacity.
    pub fn len(&self) -> usize {
        self.groups.last().map_or(0, |b| b.at + (b.arity - 1) * (1 << b.nu_cells) + b.capacity)
    }

    /// Whether the run holds no cell.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The last group's last child's capacity: the walk's fact
    /// (`morps_artifact::artifact::WalkFacts::capacity`).
    pub fn capacity(&self) -> usize {
        self.groups.last().map_or(0, |b| b.capacity)
    }

    /// **The run of `children`'s `Aux`**, slot order, each at its block.
    ///
    /// # Errors
    ///
    /// If `children` is not one a child of the run, or one is wider than
    /// its block.
    pub fn place(&self, children: &[&[F128]]) -> Result<Vec<F128>, String> {
        let lens: Vec<usize> = children.iter().map(|a| a.len()).collect();
        let shapes: Vec<(usize, usize)> = self.groups.iter().map(|b| (b.nu_cells, b.arity)).collect();
        if Self::of(&shapes, &lens, &self.groups.iter().map(|b| b.capacity).collect::<Vec<_>>())? != *self {
            return Err("the children's Aux is not this run's".into());
        }
        let mut out = vec![F128::ZERO; self.len()];
        let mut slot = children.iter();
        for b in &self.groups {
            for c in 0..b.arity {
                let a = slot.next().expect("one a child");
                let at = b.at + (c << b.nu_cells);
                out[at..at + a.len()].copy_from_slice(a);
            }
        }
        Ok(out)
    }
}

/// The level's matrices in configuration order ([`crate::recursion::lower::Matrices`]), each with
/// its column face for the streamed lincheck ([`ColumnWeight`]): the unpack matrix
/// ([`morps_iop::keccak::dense::DenseFold`]), then the round map lifted into
/// the level's cubes at offset zero
/// ([`morps_iop::keccak::map::lifted_map_lin`]; `docs/matrix-folding.md`
/// §13.12).
fn matrices<'a>(
    cfg: &ProofConfig,
    gather: &'a dyn ColumnWeight,
    map: &'a LinLift<'a>,
    sc: &'a [Box<dyn ColumnWeight + 'a>],
) -> Result<Vec<&'a dyn ColumnWeight>, String> {
    let mut mats: Vec<&dyn ColumnWeight> = vec![gather, map];
    mats.extend(sc.iter().map(|m| &**m));
    if cfg.digests.len() != mats.len() {
        return Err(format!("a deployed proof declares {} matrices, not {}", mats.len(), cfg.digests.len()));
    }
    Ok(mats)
}

/// The round map lifted into a level's cubes at offset zero, as
/// [`OffsetLifted`]: what a native verifier holds for it. Claims on it stay
/// at the map's own cubes (`crate::CompiledShape::claim_dims`).
pub fn lifted_map(cfg: &ProofConfig) -> OffsetLifted<'static> {
    OffsetLifted::new(&morps_iop::keccak::map::KeccakMap, cfg.dims.0, cfg.dims.1, 0)
}

/// **A level's first two matrices** at `cfg`, handed to `body` beside
/// `unpack`'s fold object: it and the round map lifted. Panics if
/// `unpack`'s file does not parse or fold.
pub(crate) fn with_base<T>(
    unpack: &super::honest::UnpackMatrix,
    cfg: &ProofConfig,
    body: impl FnOnce(&morps_iop::keccak::dense::DenseFold<'_>, [&dyn FoldMatrixProver; 2]) -> T,
) -> T {
    let a = unpack.artifact();
    let fold = unpack.fold(&a).expect("the unpack matrix's fold object");
    body(&fold, [&fold, &lifted_map(cfg)])
}

testing_pub! {
    /// **Prove one deployed proof** (`docs/zk-pads.md` §7.1): one commitment
    /// over `(the dense table ‖ the SC consumer's committed block ‖ the pads ‖
    /// the free cells ‖ the system run)`, one transcript, the statement, the
    /// lincheck and the fold through the padding sink, `λ`, the system, and one
    /// opening. The outgoing accumulator carries one claim on the unpack
    /// matrix, one on the round map, one on
    /// each of the SC consumer's three, and one owed claim on each object the
    /// SC consumer's child reads that no fold of the level takes
    /// (`docs/recursion.md` §4.4).
    ///
    /// `gather` is the unpack matrix with every face: a
    /// [`morps_iop::keccak::dense::DenseFold`] over the file
    /// [`morps_iop::keccak::dense::dense_gather_artifact_in`] emitted for this layout
    /// and region, read back through the file's reader. The level runs
    /// on its packed path ([`crate::WitnessIn::Packed`]). `shape` is
    /// the level's ([`Deployed::derived`]).
    ///
    /// Returns the outgoing accumulator and the proof's file
    /// ([`morps_artifact::file::ProofFile`], `docs/proof-format.md` §5.4).
    ///
    /// # Errors
    ///
    /// A deployed proof with no SC consumer or another matrix count, a witness
    /// the region does not pack, or the level's refusal.
    #[cfg(any(test, feature = "testing"))]
    fn prove_proof<M: LevelMode>(
        pcs: &morps_pcs::zk::Pcs<M::Pcs>,
        d: &Deployed<'_>,
        shape: &CompiledShape,
        gather: &dyn ColumnWeight,
        w: &ProofWitness<'_>,
        seed: ProverSeed,
        p: &mut Prover<morps_core::sym::Plain>,
    ) -> Result<ProveOut, String> {
        prove_proof_with::<_, M>(pcs, d, &shape.level, gather, w, (seed, p), &crate::pads::Walked(shape))
    }
}

/// [`prove_proof`], its public values read from `public`
/// (`crate::pads::OwnPublic`).
///
/// # Errors
///
/// As [`prove_proof`].
pub(crate) fn prove_proof_with<Pv: crate::pads::OwnPublic, M: LevelMode>(
    pcs: &morps_pcs::zk::Pcs<M::Pcs>,
    d: &Deployed<'_>,
    shape: &crate::LevelShape,
    gather: &dyn ColumnWeight,
    w: &ProofWitness<'_>,
    (seed, p): (ProverSeed, &mut Prover<morps_core::sym::Plain>),
    public: &Pv,
) -> Result<ProveOut, String> {
    let ctx = d.context(shape);
    with_packed::<_, M>(pcs, d, gather, w, |prover, packed| {
        let wit = ProveIn { statement: prover, bits: crate::WitnessIn::Packed(*packed), children: &[] };
        crate::pads::prove_with::<M, _, _, _, Pv>(pcs, &ctx, &wit, seed, p, public)
    })
}

/// **The deployed proof's prover inputs, whatever its mode**: the
/// statement's prover over `w` and the packed witness (the matrices with
/// their column faces, the committed words), handed to `body`.
///
/// # Errors
///
/// A deployed proof with no SC consumer or another matrix count, a witness
/// the region does not pack, a box that is not the level's witness cube, or
/// `body`'s refusal.
fn with_packed<'a, T, M: LevelMode>(
    pcs: &morps_pcs::zk::Pcs<M::Pcs>,
    d: &Deployed<'a>,
    gather: &dyn ColumnWeight,
    w: &ProofWitness<'_>,
    body: impl FnOnce(&RegionStatementProver<'_>, &PackedWitness<'_>) -> Result<T, String>,
) -> Result<T, String> {
    // Phase marks (`morps_core::probe`), names only: a measurement
    // binary attributes allocation and time to them, and nothing here
    // reads or writes any data through them.
    morps_core::probe::mark("keccak.matrices");
    let map = morps_iop::keccak::map::lifted_map_lin(d.cfg.dims);
    let bits = ScBits::of(d.check.consumers.iter().find_map(Consumer::system).ok_or("a deployed proof runs the SC consumer")?);
    let sc_lin = bits.lin(d.cfg);
    let mats = matrices(d.cfg, gather, &map, &sc_lin)?;
    // The statement's prover holds the inputs and nothing built from
    // them: its tables live inside its own run.
    let prover = RegionStatementProver { check: *d.check, inputs: w.inputs, ell: ELL, sc: w.sc };
    morps_core::probe::mark("keccak.witness");
    let words = deployed_words(d.check.dense, &pcs.grid(), w.dense, w.aux, &prover.live()?)?;
    if words.len() * 64 != 1usize << d.cfg.dims.1 {
        return Err(format!(
            "the region's box is {} bits, the level's witness cube is 2^{} \
             (the PCS is not stated over the region's box — see ZkShape::pcs_shape)",
            words.len() * 64,
            d.cfg.dims.1
        ));
    }
    let packed = PackedWitness { matrices: &mats, words: &words, ell: PackedWitness::ell_for(d.cfg.dims.1) };
    body(&prover, &packed)
}

/// **A deployed proof's compiled tape** (`docs/zk-pads.md` §3.2, the
/// verifier key's tape), recorded over `file`
/// ([`crate::trace`]). The tape is the shape's: a second
/// proof of the same workload over the same region records the same bytes.
///
/// # Errors
///
/// The recording's refusals.
#[cfg(any(test, feature = "fixtures"))]
pub fn trace_proof<M: LevelMode>(
    pcs: &morps_pcs::zk::Pcs<M::Pcs>,
    d: &Deployed<'_>,
    shape: &CompiledShape,
    file: &ProofFile,
    v: &mut morps_core::channel::Verifier<morps_core::trace::Trace>,
) -> Result<Tape, morps_core::VerifyError> {
    crate::trace::<M, _, _>(pcs, &d.context(shape), file, v)
}

/// **Verify one deployed proof** from its file (`docs/proof-format.md`
/// §5): its compiled verifier walked over `file`
/// ([`crate::verify`]) under `key`, the hash of `tape`'s
/// artifact (`docs/recursion.md` §7.1), ending in the opening.
///
/// # Errors
///
/// The verifier's refusals.
pub fn verify_proof<M: LevelMode>(
    pcs: &morps_pcs::zk::Pcs<M::Pcs>,
    d: &Deployed<'_>,
    shape: &CompiledShape,
    (tape, key): (&Tape, &[u8; 32]),
    keyed: morps_core::transcript::Keyed<'_>,
    file: &ProofFile,
) -> Result<Accumulator, morps_core::VerifyError> {
    crate::verify::<M, _, _>(pcs, &d.context(shape), (tape, key), keyed, file).map(|v| v.acc)
}
