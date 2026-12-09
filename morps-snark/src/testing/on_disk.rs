//! **A fold-only pure-pad level at either mode, as the files a decider
//! reads** ([`on_disk_pads`]): its matrices' CART files, its artifact and one
//! proof file bound to it. The decider's tests decide it from a directory at
//! both modes, and `emit_fixtures` writes the clear one for
//! `python/morpsa`'s differential; both pin the clear files' digests.

use morps_cart::format::write::Builder;
use morps_cart::{AlignedBytes, Artifact as CartArtifact};
use morps_core::F128;
use morps_core::channel::{Prover, Verifier};
use morps_core::claim::{Accumulator, ProofConfig};
use morps_core::claim::{MatClaim, MatPoint};
use morps_core::sym::Plain;
use morps_core::testing::SplitMix;
use morps_core::trace::Trace;
use morps_core::transcript::Keyed;
use morps_core::wire::ProofReader;
use morps_sumcheck::fold::lift_claim;
use morps_sumcheck::matrix::{DenseMatrix, FoldMatrixProver, OffsetLifted};

use morps_core::error::VerifyError;
use morps_core::trace::Tape;
use morps_hash::prg::ProverSeed;

use crate::{CompiledShape, NoStatement, ProofContext, ProveIn};
use morps_artifact::artifact::Artifact;
use morps_artifact::file::{Header, ProofFile};
use morps_artifact::leaf::untwisted_duals_artifact;
use morps_core::cs::Pcs as _;
use morps_pcs::mode::Mode;
use morps_pcs::testing::{identity_artifact, identity_hash};
use morps_pcs::zk::Pcs;

/// The label [`on_disk_pads`]'s proofs run under.
pub const LABEL: &[u8] = b"decider-level-file";

/// The [`world`] seed whose clear files the decider's test and the
/// fixtures pin.
pub const SEED: u64 = 0xDEC1;

/// A matrix as a CART file, written out entry by entry as a `Csr`, and its
/// content hash: what a level's
/// configuration names a deferred matrix by, and what a store resolves.
///
/// # Panics
///
/// If the builder refuses the matrix.
pub fn cart_of(name: &str, m: &dyn FoldMatrixProver) -> (Vec<u8>, [u8; 32]) {
    let (nr, nc) = (m.nu_rows(), m.nu_cols());
    let mut rows: Vec<Vec<(u32, F128)>> = vec![Vec::new(); 1 << nr];
    for c in 0..1usize << nc {
        let mut e = vec![F128::ZERO; 1 << nc];
        e[c] = F128::ONE;
        for (r, v) in m.apply(&e).into_iter().enumerate() {
            if v != F128::ZERO {
                rows[r].push((c as u32, v));
            }
        }
    }
    let mut b = Builder::new();
    let rs = b.space("row", &[("row", nr as u32)]).unwrap();
    let cs = b.space("col", &[("col", nc as u32)]).unwrap();
    let body = b.csr(nr as u32, &rows);
    b.matrix(name, rs, cs, &[], body).unwrap();
    let bytes = b.build();
    let aligned = AlignedBytes::from_slice(&bytes);
    let hash = CartArtifact::parse(&aligned).unwrap().matrix(0).unwrap().content_hash();
    (bytes, hash)
}

/// A fold-only level over three matrices — a native one, a ragged one
/// and the lifted identity, both of the last two lifted — over a 2^10
/// witness. Every matrix is named by the content hash of its file at its
/// own dims ([`World::files`], the identity's [`identity_artifact`]),
/// which is what lets a decider answer its leaves; a lifted one's calls
/// declare the lift.
pub struct World {
    /// The level's configuration: the three matrices' hashes at dims (2, 10).
    pub cfg: ProofConfig,
    /// The native matrix, 2^2 × 2^10.
    pub m0: DenseMatrix,
    /// The ragged matrix, 2^1 × 2^3, held lifted.
    pub m1: DenseMatrix,
    /// The identity, 2^2 × 2^2, held lifted.
    pub id: DenseMatrix,
    /// The two random matrices' files, each at its own dims: the level
    /// holds the second lifted, and its calls declare the lift.
    pub files: [Vec<u8>; 2],
}

/// [`World`]'s matrices drawn from `seed`.
pub fn world(seed: u64) -> World {
    let mut r = SplitMix(seed);
    let m0 = DenseMatrix { nu_rows: 2, nu_cols: 10, entries: r.point(1 << 12) };
    let m1 = DenseMatrix { nu_rows: 1, nu_cols: 3, entries: r.point(1 << 4) };
    let id = DenseMatrix { nu_rows: 2, nu_cols: 2, entries: (0..16).map(|i| if i >> 2 == i & 3 { F128::ONE } else { F128::ZERO }).collect() };
    let (f0, d0) = cart_of("m0", &m0);
    let (f1, d1) = cart_of("m1", &m1);
    let cfg = ProofConfig::at_master_dims(vec![d0, d1, identity_hash(2, 2, 2).unwrap()], (2, 10));
    World { cfg, m0, m1, id, files: [f0, f1] }
}

/// A child: a claim on each matrix (`Accumulator::claims`).
pub fn child(w: &World, r: &mut SplitMix) -> Accumulator {
    let (rp, cp) = (r.point(2), r.point(10));
    let value = w.m0.mle(&rp, &cp);
    let a0 = MatClaim::tensor(MatPoint::new(&rp, &cp), value);
    let lifted = |r: &mut SplitMix, m: &DenseMatrix| {
        let (rp, cp) = (r.point(m.nu_rows), r.point(m.nu_cols));
        let value = m.mle(&rp, &cp);
        lift_claim(&MatClaim::tensor(MatPoint::new(&rp, &cp), value), w.cfg.dims)
    };
    let a1 = lifted(r, &w.m1);
    let a2 = lifted(r, &w.id);
    Accumulator { claims: vec![a0, a1, a2], owed: Vec::new() }
}

/// One unboxed grid of the small level, a PCS over it
/// ([`morps_pcs::testing::pcs`]) at four queries.
///
/// # Panics
///
/// On parameters no PCS builds.
pub fn grid_pcs<H: Mode>(p_rows: usize, l_rows: usize, log_cols: usize, log_domain: usize) -> Pcs<H> {
    morps_pcs::testing::pcs(morps_core::cs::Grid::split(p_rows, l_rows, log_cols), log_domain, 4).expect("the test's PCS")
}

/// The level's PCS in mode `H`: four `P`-rows of 2^7 columns, a 2^8
/// domain, four queries ([`grid_pcs`]). Its `P`-rows are a row box, so the
/// level has a level part.
///
/// # Panics
///
/// Never for these numbers.
pub fn record_pcs<H: Mode>() -> Pcs<H> {
    grid_pcs(4, 0, 7, 8)
}

/// What [`on_disk_pads`] leaves: the artifact, its family of one's manifest
/// and key (`docs/family-key.md` §2), one proof file bound to it, the header
/// that file names, the native verifier's sponge after it, and the CART
/// files the artifact's tape names.
pub struct OnDisk {
    /// The artifact's bytes, its magic the mode's.
    pub artifact: Vec<u8>,
    /// `H(A)`.
    pub hash: [u8; 32],
    /// The manifest of the artifact's family of one.
    pub manifest: Vec<u8>,
    /// Its key, which the proof is keyed with.
    pub key: [u8; 32],
    /// The `MORPSP01` file.
    pub proof: Vec<u8>,
    /// The run the file names: `H(A)`, the public item (the family's key), [`LABEL`].
    pub header: Header,
    /// The challenge the native verifier squeezes after the whole proof.
    pub after: F128,
    /// The matrices' CART files: the identity, `m0`, `m1`, then the
    /// opening's untwisted duals.
    pub carts: Vec<Vec<u8>>,
}

/// What [`on_disk_pads`] leaves: [`OnDisk`]'s files for a pure-pad level,
/// the prover's outgoing accumulator beside them.
pub struct OnDiskPads {
    /// The files, `level.system`'s CART file among the carts.
    pub files: OnDisk,
    /// The accumulator the proof's prover handed on.
    pub acc: Accumulator,
    /// The level's shape.
    pub shape: CompiledShape,
}

/// [`World`]'s level in a pure-pad mode `M` over a PCS: the PCS and the
/// level's shape.
pub struct WorldProof<M: crate::Draw<Pcs: Mode>> {
    /// The level's PCS.
    pub pcs: Pcs<M::Pcs>,
    /// The level's shape.
    pub shape: CompiledShape,
}

/// A proof's inputs: the children and the witness, and the prover's seed.
pub struct Inputs {
    /// The two children's accumulators.
    pub children: [Accumulator; 2],
    /// The level's witness, 2^10 bits.
    pub witness: Vec<F128>,
    /// The prover's seed ([`ProverSeed::pinned`]).
    pub seed: u64,
}

impl Inputs {
    /// Two children, the witness and the prover's seed, drawn from `seed`.
    pub fn of(w: &World, seed: u64) -> Self {
        let mut rng = SplitMix(seed);
        let (a, b) = (child(w, &mut rng), child(w, &mut rng));
        let witness = rng.bits(1 << 10);
        Self { children: [a, b], witness, seed: rng.word() }
    }
}

/// `f` over the world's matrices, the native one and the two lifted.
pub fn with_matrices<R>(w: &World, f: impl FnOnce(&[&dyn FoldMatrixProver]) -> R) -> R {
    let (r, c) = w.cfg.dims;
    let (l1, lid) = (OffsetLifted::new(&w.m1, r, c, 0), OffsetLifted::new(&w.id, r, c, 0));
    f(&[&w.m0, &l1, &lid])
}

impl<M: crate::Draw<Pcs: Mode>> WorldProof<M> {
    /// The level over [`record_pcs`].
    pub fn new(w: &World) -> Self {
        Self::over(w, record_pcs::<M::Pcs>())
    }

    /// The level over `pcs`.
    pub fn over(w: &World, pcs: Pcs<M::Pcs>) -> Self {
        let shape = with_matrices(w, |all| {
            CompiledShape::derived::<M, _, _>(&pcs, &w.cfg, &NoStatement, all, morps_core::cs::regions::Regions::for_grid(&pcs.grid())).map(|d| d.shape)
        })
        .expect("the level's pure-pad shape");
        Self { pcs, shape }
    }

    /// `f` over the level's context.
    pub fn with_ctx<R>(&self, w: &World, f: impl FnOnce(&ProofContext<'_, NoStatement>) -> R) -> R {
        with_matrices(w, |all| f(&ProofContext { cfg: &w.cfg, deferred: all, shape: &self.shape, statement: &NoStatement }))
    }

    /// Prove `inp` keyed with `key`: the accumulator and the file.
    pub fn prove(&self, w: &World, inp: &Inputs, key: &[u8; 32]) -> (Accumulator, ProofFile) {
        self.prove_at(w, inp, key, ProverSeed::pinned(inp.seed))
    }

    /// [`Self::prove`], its randomness drawn from `seed` rather than `inp`'s.
    pub fn prove_at(&self, w: &World, inp: &Inputs, key: &[u8; 32], seed: ProverSeed) -> (Accumulator, ProofFile) {
        self.with_ctx(w, |ctx| {
            let [a, b] = &inp.children;
            let wit = ProveIn { statement: &NoStatement, bits: crate::WitnessIn::Dense { matrices: ctx.deferred, witness: &inp.witness }, children: &[a, b] };
            let mut p = Prover::keyed(Keyed::new(LABEL, key), Plain);
            crate::prove::<M, _, _, _>(&self.pcs, ctx, &wit, seed, &mut p).expect("the level proves")
        })
    }

    /// The CART files the level's tape names: the identity, `m0`, `m1`, the
    /// opening's untwisted duals, `level.system`'s, and the code the query
    /// half's `code.at` reads (`pcs.encode`).
    pub fn carts(&self, w: &World) -> Vec<Vec<u8>> {
        let l = self.pcs.layout();
        let code = morps_core::code::OpeningCode::new(l.log_domain, morps_core::mle::log2_ceil(l.msg_len())).expect("the code");
        vec![
            identity_artifact(2, 2, 2).expect("the identity's file"),
            w.files[0].clone(),
            w.files[1].clone(),
            untwisted_duals_artifact(),
            crate::system::system_artifact(&self.shape.level.stack).expect("level.system's file"),
            code.artifact().expect("the code's file"),
        ]
    }

    /// The artifact's bytes: the compiled tape recorded from a proof of
    /// [`Inputs::of`] seed 1 under a placeholder key.
    pub fn artifact(&self, w: &World) -> Vec<u8> {
        let (_, file) = self.prove(w, &Inputs::of(w, 1), &[0u8; 32]);
        self.with_ctx(w, |ctx| {
            let mut v = Verifier::keyed(Keyed::new(LABEL, &[0u8; 32]), Trace::new(), ProofReader::new(&file.stream));
            let tape = crate::trace::<M, _, _>(&self.pcs, ctx, &file, &mut v).expect("the compiled tape records");
            crate::artifact::emit::<M, _>(&tape, &self.pcs, ctx, &[]).expect("the artifact emits").0
        })
    }

    /// The compiled tape ([`Self::artifact`]) and its key (the hash of its
    /// `MORPSA20`/`MORPSC20` bytes).
    pub fn compiled(&self, w: &World) -> (Tape, [u8; 32]) {
        let bytes = self.artifact(w);
        assert_eq!(bytes[..8], M::MAGIC, "the artifact names its mode");
        let mut art = Artifact::<M>::decode(&bytes).expect("the artifact decodes");
        assert!(art.encode() == bytes, "encode(decode(a)) is not a");
        (std::mem::take(&mut art.tape), art.hash)
    }

    /// The verdict on `file` under `key`, and the accumulator.
    ///
    /// # Errors
    ///
    /// The verifier's refusal.
    pub fn verify(&self, w: &World, (tape, key): (&Tape, &[u8; 32]), file: &ProofFile) -> Result<Accumulator, VerifyError> {
        self.with_ctx(w, |ctx| crate::verify::<M, _, _>(&self.pcs, ctx, (tape, key), Keyed::new(LABEL, key), file).map(|v| v.acc))
    }
}

/// [`World`]'s level in a pure-pad mode `M` (`docs/zk-pads.md`) over
/// [`record_pcs`], as files: the compiled tape recorded from a proof under a
/// placeholder key, the artifact emitted (`MORPSA20`/`MORPSC20`), a proof
/// bound to its hash as a `MORPSP01` file, verified natively, and the CART
/// files its tape names — the identity, `m0`, `m1`, the opening's untwisted
/// duals, and `level.system`'s.
///
/// # Panics
///
/// If any step refuses: these are a test's preconditions.
pub fn on_disk_pads<M: crate::Draw<Pcs: Mode>>(w: &World) -> OnDiskPads {
    let lv = WorldProof::<M>::new(w);
    let artifact = lv.artifact(w);
    let art = Artifact::<M>::decode(&artifact).expect("the artifact decodes");
    let family = morps_artifact::family::Manifest::one(art.hash);
    let key = family.key();
    let (acc, file) = lv.prove(w, &Inputs::of(w, 2), &key);
    let read =
        lv.with_ctx(w, |ctx| crate::verify::<M, _, _>(&lv.pcs, ctx, (&art.tape, &key), Keyed::new(LABEL, &key), &file)).expect("the native verifier accepts");
    assert_eq!(read.acc, acc, "the native verifier's accumulator is the prover's");
    let header = Header { artifact: art.hash, public: key.to_vec(), label: LABEL.to_vec() };
    let fshape = art.file_shape().expect("the file's shape");
    let proof = file.write(&header, &fshape).expect("the proof writes");
    let carts = lv.carts(w);
    let after = read.after;
    OnDiskPads { files: OnDisk { artifact, hash: art.hash, manifest: family.encode(), key, proof, header, after, carts }, acc, shape: lv.shape }
}
