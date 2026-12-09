//! The level fold's wire format is pinned, in both modes. The openings'
//! pins are `morps-pcs`'s (`tests/wire_stability.rs`).
//!
//! The differential tests prove the prover and verifier agree with each
//! other, so a change that moves both — a different sponge framing, an
//! extra prefix, a reordered absorb — passes them silently while
//! invalidating every proof. These tests pin the bytes. Moving them is a
//! deliberate protocol change: re-pin them in the same commit (each pin is
//! an `expect!` literal, rewritten by a run under `UPDATE_EXPECT=1`) and
//! say so in the message.

use expect_test::expect;
use morps_core::F128;
use morps_core::channel::Verifier;
use morps_core::transcript::Keyed;

/// The level world the pins below share, modelled on
/// `morps-decider/tests/artifact_tape.rs`'s: two matrices at the level's dims
/// (one lifted), two children of one claim on each, a witness, and the rng
/// they were drawn from.
mod fold_world {
    use super::*;
    use morps_artifact::file::ProofFile;
    use morps_core::channel::Prover;
    use morps_core::claim::{Accumulator, ProofConfig};
    use morps_core::claim::{MatClaim, MatPoint};
    use morps_core::cs::regions::Regions;
    use morps_core::sym::Plain;
    use morps_core::testing::SplitMix;
    use morps_pcs::zk::Pcs;
    use morps_snark::Draw;
    use morps_snark::{CompiledShape, NoStatement, ProofContext, ProveIn};
    use morps_sumcheck::fold::lift_claim;
    use morps_sumcheck::matrix::{DenseMatrix, FoldMatrixProver, OffsetLifted};

    pub const LABEL: &[u8] = b"level-fold-wire";

    /// The level fold's scalars in `file`'s stream: the elements the walk
    /// `shape` recorded reads after the cap, the statement and the lincheck
    /// ([`CompiledShape::spans`]).
    pub fn fold_scalars(file: &ProofFile, shape: &CompiledShape) -> Vec<F128> {
        let [cap, statement, lin, fold] = shape.spans();
        let from = cap + statement + lin;
        (from..from + fold).map(|e| morps_core::wire::element_at(&file.stream, 16 * e)).collect()
    }
    pub const KEY: [u8; 32] = [7u8; 32];

    pub struct World {
        m0: DenseMatrix,
        m1: DenseMatrix,
        pub cfg: ProofConfig,
        children: [Accumulator; 2],
        witness: Vec<F128>,
        /// The rng after the children and the witness.
        pub rng: SplitMix,
    }

    pub fn world() -> World {
        let mut r = SplitMix(0xDEC1);
        let m0 = DenseMatrix { nu_rows: 2, nu_cols: 10, entries: r.point(1 << 12) };
        let m1 = DenseMatrix { nu_rows: 1, nu_cols: 3, entries: r.point(1 << 4) };
        let cfg = ProofConfig::at_master_dims(vec![[31u8; 32], [32u8; 32]], (2, 10));
        let leaf = |r: &mut SplitMix| {
            let c0 = {
                let (rp, cp) = (r.point(2), r.point(10));
                let value = m0.mle(&rp, &cp);
                MatClaim::tensor(MatPoint::new(&rp, &cp), value)
            };
            let c1 = {
                let (rp, cp) = (r.point(1), r.point(3));
                let value = m1.mle(&rp, &cp);
                lift_claim(&MatClaim::tensor(MatPoint::new(&rp, &cp), value), cfg.dims)
            };
            Accumulator { claims: vec![c0, c1], owed: Vec::new() }
        };
        let mut rng = SplitMix(0x5EED_F01D);
        let children = [leaf(&mut rng), leaf(&mut rng)];
        let witness = rng.bits(1 << 10);
        World { m0, m1, cfg, children, witness, rng }
    }

    impl World {
        /// The pure-pad level at `M` over `pcs`, proved from `rng` under
        /// [`LABEL`] and [`KEY`] (its compiled tape recorded from a proof
        /// under a placeholder key), its shape, and, verified at `M` on that
        /// tape, the verifier's sponge's next challenge.
        pub fn proof<M: Draw<Pcs: morps_pcs::mode::Mode>>(&self, pcs: &Pcs<M::Pcs>, rng: &mut SplitMix) -> (ProofFile, CompiledShape, F128) {
            let (rows, cols) = self.cfg.dims;
            let l1 = OffsetLifted::new(&self.m1, rows, cols, 0);
            let all: Vec<&dyn FoldMatrixProver> = vec![&self.m0, &l1];
            let shape = CompiledShape::derived::<M, _, _>(pcs, &self.cfg, &NoStatement, &all, Regions::new()).map(|d| d.shape).expect("the level's shape");
            let ctx = ProofContext { statement: &NoStatement, cfg: &self.cfg, deferred: &all, shape: &shape };
            let [a, b] = &self.children;
            let wit = ProveIn { statement: &NoStatement, bits: morps_snark::WitnessIn::Dense { matrices: &all, witness: &self.witness }, children: &[a, b] };
            let prove = |key: &[u8; 32], seed: u64| {
                let mut tp = Prover::keyed(Keyed::new(LABEL, key), Plain);
                morps_snark::prove::<M, _, _, _>(pcs, &ctx, &wit, morps_hash::prg::ProverSeed::pinned(seed), &mut tp).expect("proves").1
            };
            let seed = rng.word();
            let f0 = prove(&[0u8; 32], seed);
            let mut tt = Verifier::keyed(Keyed::new(LABEL, &[0u8; 32]), morps_core::trace::Trace::new(), morps_core::wire::ProofReader::new(&f0.stream));
            let tape = morps_snark::trace::<M, _, _>(pcs, &ctx, &f0, &mut tt).expect("traces");
            let file = prove(&KEY, seed);
            let after = morps_snark::verify::<M, _, _>(pcs, &ctx, (&tape, &KEY), Keyed::new(LABEL, &KEY), &file).expect("verifies").after;
            (file, shape, after)
        }
    }
}

/// **The level's fold wire.** Two children of two claims each, one on
/// each of two matrices ([`fold_world`]): the accumulation's round scalars,
/// digested. It commits through a `ZkPcs`, so a move of that commitment
/// moves this transcript too.
#[test]
fn proof_fold_wire_format_is_stable() {
    use morps_artifact::mode::Pads;

    let mult = F128::from_u128(0x9E37_79B9_7F4A_7C15);
    let horner = |vals: &[F128]| vals.iter().fold(F128::ZERO, |a, &v| a * mult + v).to_u128();

    let pcs = morps_pcs::testing::pcs::<morps_artifact::mode::Hiding>(morps_core::cs::Grid::new(4, 7), 8, 4).unwrap();
    let w = fold_world::world();
    let (file, shape, _) = w.proof::<Pads>(&pcs, &mut w.rng.clone());
    let scalars = fold_world::fold_scalars(&file, &shape);

    // The scalars and their digest: 12 rounds × 4 committed streams — the
    // children's claims, one per matrix each — and nothing batched.
    let got = format!("{} scalars, digest {:#034x}", scalars.len(), horner(&scalars));
    expect!["48 scalars, digest 0xbd43868b1e8ae165de4af3bdbfe68dd1"].assert_eq(&got);
}

/// **The clear level's transcript** (`mode::Clear`,
/// `docs/zk-pads.md` §8): [`fold_world`]'s level at zero pads over
/// `Pcs<Plain>` of the same grid. No blinder, salt or random row is drawn, so the proof is a function
/// of the statement and the witness alone: two prover rngs give one file.
/// Pinned: the stream's length, the trailer's columns and siblings, a digest
/// of the fold's scalars, and the verifier's sponge after the opening.
#[test]
fn clear_proof_transcript_is_stable() {
    use morps_artifact::mode::Clear;
    use morps_core::testing::SplitMix;

    let mult = F128::from_u128(0x9E37_79B9_7F4A_7C15);
    let horner = |vals: &[F128]| vals.iter().fold(F128::ZERO, |a, &v| a * mult + v).to_u128();

    let pcs = morps_pcs::testing::pcs::<morps_artifact::mode::Plain>(morps_core::cs::Grid::new(4, 7), 8, 4).unwrap();
    let w = fold_world::world();
    let (file, shape, after) = w.proof::<Clear>(&pcs, &mut w.rng.clone());
    let (again, _, _) = w.proof::<Clear>(&pcs, &mut SplitMix(0x0DD));
    assert!(again == file, "a clear proof draws nothing from its rng");

    let got = format!(
        "stream {} B, {} columns, {} siblings, scalars {:#034x}, sponge {:#034x}",
        file.stream.len(),
        file.opened.columns().len(),
        file.opened.siblings().len(),
        horner(&fold_world::fold_scalars(&file, &shape)),
        after.to_u128(),
    );
    expect!["stream 6816 B, 4 columns, 16 siblings, scalars 0xf7d7da8582f473e4c8048f5678156ea3, sponge 0x21e8a1ec34f9995f06e6e2b38da9e56f"].assert_eq(&got);
}
