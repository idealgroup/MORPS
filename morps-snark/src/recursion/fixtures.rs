//! The canned inputs a proof's case is built over: the deployed proof's
//! workload (`deployed_workload`, a real hiding child's opening, `ν = 11`)
//! and its test keys, the stand-in children at the base of a recursion
//! (`base_child`, `stand_in_proof`), the deployed case at its shape
//! ([`deployed_case`]) and the child's PCS shape ([`deployed_child_shape`]).
//! Every input proves at a pinned seed
//! (`docs/hash-function.md` §5.2). Test code: the module is behind the
//! `fixtures` feature, for tests and examples. The case
//! and shape builders they fill are [`super::case`]'s; the duplex workload
//! below them is `morps_iop::keccak::region::fixtures`'.

use super::case::{DeployedCase, DeployedWorkload, StandIn, StandInDecl, case_shape, recipe_pcs, with_case_of, workload_in};
use crate::recursion::LevelMode;
use morps_core::F128;
use morps_core::testing::SplitMix;
use morps_core::transcript::Keyed;

use morps_iop::keccak::State;
use morps_iop::keccak::classes::TRANSCRIPT;
use morps_iop::keccak::sponge::Absorbed;

use morps_iop::keccak::region::fixtures::duplex_workload;
use morps_iop::keccak::region::layout::HashLayout;
use morps_pcs::geometry::PcsShape;

/// The label the deployed workload's child transcript opens with.
pub const DEPLOYED_CHILD_LABEL: &[u8] = b"morps-deployed-child";

/// The key the deployed tests run under, the deployed proof's and so its
/// child's (`docs/recursion.md` §7.1). A stand-in; a run the
/// decider checks uses the artifact's hash (`deployed_workload_keyed`).
pub const DEPLOYED_KEY: [u8; 32] = [0xC4; 32];

/// The deployed workload: a real child's opening, filled with what the
/// child computed ([`super::honest::hashes`]); the child is [`base_child`]
/// over [`duplex_workload`].
///
/// # Panics
///
/// If the child does not prove or verify, or its opening cannot be read
/// back into its own layout.
pub fn deployed_workload() -> DeployedWorkload {
    deployed_workload_keyed(&DEPLOYED_KEY)
}

/// [`deployed_workload`] with the child keyed with `key`
/// (`docs/recursion.md` §7).
///
/// # Panics
///
/// As [`deployed_workload`].
pub fn deployed_workload_keyed(key: &[u8; 32]) -> DeployedWorkload {
    workload_over([base_child(DEPLOYED_CHILD_LABEL, key, F128::ONE, 0)], DEPLOYED_CHILD_LABEL, key, morps_core::channel::NULL_STATE)
}

/// The workload of a parent of `children`: their openings side by side,
/// under `label` and their public item ([`super::honest::ChildShape::public`]),
/// filled with what each computed ([`super::honest::hashes`]), for a parent
/// under `key` of state `state`. The `K` children are of one shape
/// (`docs/recursion.md` §10.1): one group ([`workload_grouped`]).
///
/// # Panics
///
/// If the children are not of one shape, a transcript does not place, or
/// an opening cannot be read back into the layout.
pub fn workload_over<const K: usize>(children: [super::honest::Child; K], label: &[u8], key: &[u8; 32], state: [u8; 32]) -> DeployedWorkload<K> {
    workload_grouped(children, &[K], label, key, state)
}

/// **The workload of a parent of groups of `children`**
/// (`docs/lowering.md` §5.1): the children in slot order, `arities[g]` of
/// group `g`, each group's of one shape; one layout a group
/// ([`HashLayout::of`] over its first child), stacked
/// ([`HashLayout::stacked`]).
///
/// # Panics
///
/// As [`workload_over`], and if the arities are not the children's.
pub fn workload_grouped<const K: usize>(
    children: [super::honest::Child; K],
    arities: &[usize],
    label: &[u8],
    key: &[u8; 32],
    state: [u8; 32],
) -> DeployedWorkload<K> {
    assert_eq!(arities.iter().sum::<usize>(), K, "the groups' arities are the children's");
    morps_core::probe::mark("h.wl.layout");
    let mut first = 0;
    let parts: Vec<HashLayout> = arities
        .iter()
        .map(|&k| {
            let child = &children[first];
            first += k;
            HashLayout::of(&child.tape(), Keyed::new(label, &child.public), k).expect("the children's transcripts place")
        })
        .collect();
    let layout = HashLayout::stacked(parts).expect("the groups stack");
    workload_in(children, layout.into(), label, (key, &[]), state, &[]).unwrap_or_else(|e| panic!("the children's openings read back: {e}"))
}

/// The deployed workload's child, proved, recorded and verified: a padded
/// level ([`stand_in_proof`]) with the selector statement over the small
/// duplex workload ([`duplex_workload`], `ν = 6`) committed at
/// [`deployed_child_shape`], under
/// `label` and its public item (`key` and the null state, `docs/recursion.md`
/// §7.2), its system
/// filled with validity flag `live`; [`super::honest::Child::after`]
/// from its native verifier. Every expressible tile is claimed by the
/// stand-in consumer ([`Lowered::stand_in`](crate::recursion::lower::Lowered::stand_in)), with two
/// honest children's claims on its two matrices; `seed` draws the prover's
/// randomness.
///
/// # Panics
///
/// If the child does not prove, record or verify.
pub fn base_child(label: &[u8], key: &[u8; 32], live: F128, seed: u64) -> super::honest::Child {
    let pcs = recipe_pcs(&deployed_child_shape());
    let w = duplex_workload();
    stand_in_proof::<morps_artifact::mode::Pads>(pcs, &w.tables.layout, &w.absorbed, w.ell, (label, key), live, seed)
        .unwrap_or_else(|e| panic!("the base child: {e}"))
}

/// **The stand-in level**, the base of a recursion: the selector statement
/// over the workload `layout`, `absorbed`, every expressible tile claimed by
/// the stand-in consumer ([`Lowered::stand_in`](crate::recursion::lower::Lowered::stand_in)), with
/// two honest committed children's claims on its two matrices; committed
/// with `pcs` ([`recipe_pcs`](super::case::recipe_pcs)), `seed` its
/// prover's randomness. Proved in its mode `M`, its compiled
/// tape recorded and emitted (`MORPSA20` or `MORPSC20`), verified by the interpreter
/// under `key` and its public item (`key` and the null state,
/// `docs/recursion.md` §7.2), and read as a parent reads a child: its system
/// in the padded meaning ([`super::honest::gates`]) filled from the run's
/// atoms with validity flag `live`, its middle matrix its own
/// `level.system` (`docs/zk-pads.md` §12).
///
/// # Errors
///
/// If the level does not prove, or its verifier refuses it.
///
/// # Panics
///
/// If the level does not lay out, record or extract.
pub fn stand_in_proof<M: LevelMode>(
    pcs: morps_pcs::zk::Pcs<M::Pcs>,
    layout: &HashLayout,
    absorbed: &[Vec<Absorbed>],
    ell: usize,
    (label, key): (&[u8], &[u8; 32]),
    live: F128,
    seed: u64,
) -> Result<super::honest::Child, morps_core::VerifyError> {
    use crate::ProveIn;
    use morps_core::channel::{Prover, Verifier};
    use morps_core::sym::Plain;

    let public = morps_core::channel::placeholder(key, 0);
    let keyed = Keyed::new(label, &public);
    let own = StandIn::over(layout, 0);
    let dense = morps_iop::keccak::sponge::dense_inputs(&layout.lay, absorbed);
    let bits = committed_bits(&own.unpack.dense, &own.unpack.grid, &dense, own.cfg.dims.1);
    type Out<M> =
        (morps_artifact::artifact::Artifact<M>, morps_artifact::file::ProofFile, crate::wiring::padded::Plan, std::sync::Arc<crate::system::Stack>, [u8; 32]);
    let (art, pf, plan, stack, digest) = own.with_declaration::<_, _, M>(&pcs, |decl, _| -> Result<Out<M>, morps_core::VerifyError> {
        let StandInDecl { check, matrices, ctx, fold } = decl;
        let prover = super::selector::RegionStatementProver { check: **check, inputs: absorbed, ell, sc: &[] };
        let mut r = SplitMix(0xC41D + (seed << 32));
        let (ca, cb) = (honest_child(&own.cfg, *fold, &mut r), honest_child(&own.cfg, *fold, &mut r));
        let wit = ProveIn { statement: &prover, bits: crate::WitnessIn::Dense { matrices, witness: &bits }, children: &[&ca, &cb] };
        let mut p = Prover::keyed(keyed, Plain);
        let (acc, pf) = crate::prove::<M, _, _, _>(&pcs, ctx, &wit, morps_hash::prg::ProverSeed::pinned(0xC41D_0001 + (seed << 32)), &mut p)
            .map_err(|e| format!("the level proves: {e}"))?;
        let tape = crate::trace::<M, _, _>(
            &pcs,
            ctx,
            &pf,
            &mut Verifier::keyed(keyed, morps_core::trace::Trace::new(), morps_core::wire::ProofReader::new(&pf.stream)),
        )?;
        let (_, art) = crate::artifact::emit::<M, _>(&tape, &pcs, ctx, &[]).map_err(|e| format!("the child's artifact: {e}"))?;
        let read = crate::verify::<M, _, _>(&pcs, ctx, (&art.tape, key), keyed, &pf)?;
        if read.acc != acc {
            return Err("the verifier's accumulator is not the prover's".into());
        }
        let plan = super::honest::plan(&art, keyed)?;
        Ok((art, pf, plan, ctx.shape.level.stack.clone(), ctx.shape.level.system_hash))
    })?;
    let files = own.files(morps_iop::lookup_encode::OpeningStatement::of(&pcs.opening_dims()), (stack.clone(), digest));
    // Its run as a parent reloads it, every call evaluated.
    let (run, vals) = files.with_answers(|d| super::honest::child_run((&art, pcs.code()), &pf, d, keyed, super::honest::Calls { given: &[] }))??;
    // Its gates held to its own rows: no parent's consumer is made yet.
    let z = super::honest::witness_of(&plan, &art.tape, &vals, &run.atoms, keyed, live)?;
    super::honest::gates(&art, &plan, &z).map_err(|_| morps_core::VerifyError::reject(0).at("the child's gates"))?;
    let shape = super::honest::ChildShape {
        schedule: super::honest::schedule(&art.tape),
        artifact: art.content(),
        plan: plan.into(),
        middle: stack,
        files: files.into(),
        public: public.to_vec(),
    };
    Ok(super::honest::Child { shape: shape.into(), proof: pf, z, run })
}

/// **The committed witness of `dense`**, one field element a bit over a
/// `2^nu`-bit cube: `D` placed in `region`'s box
/// ([`crate::recursion::proof::deployed_words`], the deployed proof's own packing).
///
/// # Panics
///
/// If `D` does not pack, or overflows the cube.
pub fn committed_bits(dl: &morps_iop::keccak::dense::DenseLayout, grid: &morps_core::cs::Grid, dense: &[State], nu: usize) -> Vec<F128> {
    let words = crate::recursion::proof::deployed_words(dl, grid, dense, &[], &morps_iop::keccak::live::Live::ones(1, 0)).expect("D packs");
    assert!(words.len() * 64 <= 1usize << nu, "the witness overflows its cube");
    let mut bits = vec![F128::ZERO; 1 << nu];
    for c in morps_core::bits::Bits::view(&words, 64 * words.len()).ones() {
        bits[c] = F128::ONE;
    }
    bits
}

/// A child's accumulator with honest claims: one each on `unpack` and the
/// round map, at random points of their claim dims
/// (`crate::CompiledShape::claim_dims`). The unpack matrix's value uses a row
/// `eq` table (128 MiB at `2^23` rows).
pub fn honest_child(
    cfg: &morps_core::claim::ProofConfig,
    unpack: &dyn morps_sumcheck::matrix::FoldMatrixProver,
    r: &mut SplitMix,
) -> morps_core::claim::Accumulator {
    use morps_core::claim::Accumulator;
    use morps_core::claim::{MatClaim, MatPoint};
    use morps_sumcheck::matrix::dense_mle as mle;
    let (rp, cp) = (r.point(cfg.dims.0), r.point(cfg.dims.1));
    let value = mle(unpack, &rp, &cp);
    let unpack = MatClaim::tensor(MatPoint::new(&rp, &cp), value);
    let (row_point, col_point) = (r.point(12), r.point(12));
    let value = mle(&morps_iop::keccak::map::KeccakMap, &row_point, &col_point);
    let map = MatClaim::tensor(MatPoint::new(&row_point, &col_point), value);
    Accumulator { claims: vec![unpack, map], owed: Vec::new() }
}

/// **The deployed proof's PCS shape**, the commitment record its artifact
/// holds: `2^9` full columns, 30 committed rows (24 `P`-rows in a box of
/// `2^5`, 5 `L`-rows, and the hiding layout's), a `2^15` domain, 39
/// queries at a 16-bit query grind, a 7-bit fold grind. The finder
/// finds it for the deployed workload (`tests/deployed_rate.rs`), and the
/// deployed proof's pins hold it.
pub fn deployed_shape() -> PcsShape {
    PcsShape {
        grid: morps_core::cs::Grid { p_rows: 1 << 5, committed: 24, l_rows: 5, log_wit_cols: 9 },
        log_domain: 15,
        n_queries: 39,
        grind: morps_artifact::security::Grind::new(16, 7),
    }
}

/// [`DeployedCase`] of a workload over the deployed proof's child, at the
/// deployed proof's shape ([`deployed_shape`]), the child's `Aux` at its
/// own width.
///
/// # Panics
///
/// If the case does not build at that shape ([`deployed_case_in`]).
pub fn deployed_case(w: &DeployedWorkload) -> DeployedCase {
    deployed_case_in(w, &deployed_shape(), w.children[0].aux().len())
}

/// [`DeployedCase`] of `w` at a given shape ([`case_shape`]): the level's PCS
/// the record `pcs` builds, the last group's last child's `Aux` committed at
/// `capacity` cells (an earlier group's at its gap), so the shape is the same over any child whose verifier fits
/// (`docs/recursion.md` §9).
///
/// # Panics
///
/// If the case does not build at the shape, a child's `Aux` block is wider
/// than `capacity`, or the children's `level.system`s differ.
pub fn deployed_case_in<const K: usize, M: LevelMode>(w: &DeployedWorkload<K>, pcs: &PcsShape, capacity: usize) -> DeployedCase<M> {
    let built = morps_pcs::zk::Pcs::<M::Pcs>::build(pcs).unwrap_or_else(|e| panic!("{e}"));
    with_case_of(w, |of| case_shape(of, pcs, capacity)).unwrap_or_else(|e| panic!("{e}")).over(w, &built)
}

/// The child's fixed PCS shape: Ligero in the opening mode `H` at width 128
/// over `2^20` witness bits (`Shape::ligero`, `k0 = 5`, `rate0 = 4`), sixteen grind
/// bits, 100-bit security.
pub fn deployed_child_shape<H: morps_pcs::mode::Mode>() -> morps_pcs::shape::Shape<H> {
    morps_pcs::shape::Shape::ligero(20, 5, 4, 16, 100.0).expect("the deployed child's shape resolves")
}

impl<const K: usize> DeployedWorkload<K> {
    /// The workload's hashes with child `c`'s transcript reframed: the same
    /// elements over the schedule's bytes after `edit` ([`Duplex::chain`](morps_iop::keccak::region::opening::Duplex::chain)); a
    /// consistent sponge, every other hash unchanged.
    pub fn absorbed_reframed(&self, c: usize, edit: impl FnOnce(&mut [[u8; morps_hash::RATE]])) -> Vec<Vec<Absorbed>> {
        let transcript = self.transcript(c);
        let mut fixed = transcript.image.fixed.clone();
        edit(&mut fixed);
        let mut out = self.absorbed.clone();
        out[self.layout.lay.region(0, TRANSCRIPT, c)][0] = Absorbed::from_chain(&transcript.chain(&fixed));
        out
    }
}

impl DeployedCase {
    /// The SC consumer's matrices as one CART file
    /// ([`crate::recursion::cart::sc_matrices_artifact`]), emitted from the
    /// case's for a decider's store.
    pub fn sc_bytes(&self) -> Vec<u8> {
        let mats = &self.sc().mats;
        let bytes = crate::recursion::cart::sc_matrices_artifact(&mats.views, &mats.rest).expect("the SC file");
        debug_assert_eq!(crate::recursion::cart::sc_digests(&bytes, &self.sc().mats.middle).ok(), Some(self.sc().mats.digests.into_array()), "the same file");
        bytes
    }
}
