//! **The test harness**: proofs over any child, proved, recorded and
//! extracted one at a time ([`proof_in`]), the first over the deployed
//! proof's stand-in child ([`first`]), and what a proof measures
//! ([`ProofStats`]). Tests, benches and examples prove several proofs in a row
//! with it; production proves through [`super::setup::ProverSetup`].
//!
//! A proof here is recorded from its own proof file and its artifact
//! emitted, so a proof over a child under another artifact (a
//! heterogeneous child) is proved, recorded and verified like any other.

use crate::recursion::LevelMode;
use std::sync::Arc;

use crate::CompiledShape;
use morps_artifact::artifact::Artifact;
use morps_artifact::family::RoleId;
use morps_artifact::file::ProofFile;
use morps_core::F128;
use morps_core::channel::Verifier;
use morps_core::trace::{Tape, Trace};
use morps_core::transcript::Keyed;
use morps_hash::prg::ProverSeed;

use super::case::{DeployedCase, DeployedWorkload};
use super::fixtures::{deployed_case, deployed_workload_keyed};
use super::setup::{ChainProof, Kept, ProofParts, Recorded, assemble, prove, run_atoms, with_proof_parts};
use crate::recursion::proof::trace_proof;

/// What a proof of the chain measures ([`ChainProof::stats`]): for tests,
/// benches and examples, so feature `testing` only, like the permutation
/// counter it reads.
#[cfg(feature = "testing")]
mod stats;

#[cfg(feature = "testing")]
pub use stats::{Breakdown, Handling, OwedRow, ProofStats, Segment};

impl<const K: usize, M: LevelMode> ChainProof<K, M> {
    /// **Its artifact re-recorded from its proof** (`docs/setup-phase.md`
    /// §3.7): its compiled tape traced over its proof file at its level
    /// shape, and emitted with its own groups' roles. Keygen records `S` over a zero-valued stream;
    /// this is the check that a real proof's verifier is that `S`, byte for
    /// byte.
    pub fn recorded(&self) -> Vec<u8> {
        let public = self.w.public();
        let keyed = Keyed::new(&self.label, &public);
        let shape = self.compiled_shape();
        let roles: Vec<RoleId> = self.art().artifact().groups.iter().map(|g| g.role).filter(|r| *r != RoleId::NONE).collect();
        with_proof_parts(&self.w, &self.case, |pt| record(pt, shape, self.proof(), keyed, &roles, 0).1)
    }
}

/// **The deployed proof over its stand-in child, keyed with `key`**: the
/// proof over the duplex-workload child, at the deployed proof's shape
/// ([`deployed_case`]), under `label`, `key` and the null state; its child
/// filled as a real one. A proof under its own
/// artifact, whose child's artifact is another: a heterogeneous child to
/// prove over, which its families hold at role 0 (`docs/family-key.md` §11).
///
/// # Panics
///
/// If any step of [`proof_in`] fails.
pub fn first(label: &[u8], key: &[u8; 32]) -> ChainProof {
    let w = deployed_workload_keyed(key);
    let case = deployed_case(&w);
    verified(proof_in(w, case, (label, &[RoleId(0)]), F128::ONE, 1))
}

/// `l`, which its native verifier accepted.
///
/// # Panics
///
/// If it did not ([`ChainProof::verify`]).
fn verified<const K: usize, M: LevelMode>(l: ChainProof<K, M>) -> ChainProof<K, M> {
    if let Err(e) = l.verify() {
        panic!("{e}");
    }
    l
}

/// **A proof over `w` at the case `case`**, its groups with an SC consumer
/// of the family `roles` ([`crate::artifact::emit`]), under `label` and the key
/// and state `w` was built for ([`DeployedWorkload::public`]), its
/// prover's seed drawn from `k`: its shape derived
/// ([`crate::recursion::proof::Deployed::derived`]: the source tape recorded, compiled and laid out),
/// proved, its compiled tape recorded and emitted in its mode `M`, extracted
/// in its padded meaning, its run read over its proof
/// (`recursion::honest::child_run`: the row half is its parent's to gate), and its child filled with validity flag `live`.
///
/// # Panics
///
/// If the level does not lay out, prove, record, extract or read.
pub fn proof_in<const K: usize, M: LevelMode>(
    w: DeployedWorkload<K>,
    case: DeployedCase<M>,
    (label, roles): (&[u8], &[RoleId]),
    live: F128,
    k: u64,
) -> ChainProof<K, M> {
    let public = w.public();
    let keyed = Keyed::new(label, &public);
    // The level as its parent's child: its files first, since its own
    // calls are answered from them.
    morps_core::probe::mark("h.own_files");
    let below = w.group_files_arc();
    morps_core::probe::mark("h.parts");
    let (proved, kept, run) = with_proof_parts(&w, &case, |pt| {
        let c = pt.c;
        morps_core::probe::mark("h.shape");
        let shape = pt.d.derived::<M>(&c.pcs).map(|d| d.shape).unwrap_or_else(|e| panic!("level {k} lays out: {e}"));
        let proved = prove(pt, &shape, keyed, proof_seed(k), k);
        let (tape, bytes) = record(pt, &shape, &proved.file, keyed, roles, k);
        let art = Artifact::<M>::decode(&bytes).unwrap_or_else(|e| panic!("level {k}'s artifact decodes: {e}"));
        // The artifact's tape is the recorded one with the marks its
        // producer settles, which the recording does not hold.
        debug_assert!(!art.tape.marks.is_empty(), "the artifact's tape is marked");
        debug_assert_eq!(
            morps_core::artifact::encode_tape(&Tape { marks: Vec::new(), ..art.tape.clone() }),
            morps_core::artifact::encode_tape(&tape),
            "the artifact's tape is the recorded one, up to the canonical node table"
        );
        // The artifact's tape, the canonical form of the recorded one
        // (`docs/verifier-artifact-format.md` §4): what a reloaded child
        // is planned by, and whose `V` and `R` its gates are held to.
        morps_core::probe::mark("h.system");
        let plan = crate::recursion::honest::plan(&art, keyed).unwrap_or_else(|e| panic!("level {k}'s verifier plans: {e}"));
        let files = case
            .view()
            .own_files(morps_field::ZipEq::zip_eq(roles.iter().copied(), below.clone()).collect(), (shape.level.stack.clone(), shape.level.system_hash));
        let run = run_atoms((&art, c.pcs.code()), &files, keyed, &proved, crate::recursion::honest::Calls { given: &shape.level.deferred_calls }, k);
        // The artifact's tape, the canonical form of the recorded one (which
        // can hold a node twice): what its child fills over.
        let kept = Kept {
            case: case.case.clone(),
            shape: shape.level.clone(),
            compiled: shape.into(),
            art: Recorded { hash: art.hash, bytes, mode: std::marker::PhantomData },
            artifact: Arc::new(art),
            pcs: Arc::new(c.pcs.clone()),
            plan: Arc::new(plan),
            files: Arc::new(files),
            schedule: crate::recursion::honest::schedule(&tape),
            // Its child is filled by `checked` below, not by a group's consumer.
            own: None,
        };
        (proved, kept, run)
    });
    // Its gates checked in every build, against its own rows.
    let art = kept.artifact.clone();
    let checked = |p: &crate::wiring::padded::Plan, t: &Tape, v: &[F128], a: &morps_core::interp::Atoms<F128>, keyed: Keyed<'_>, live: F128| {
        let z = crate::recursion::honest::witness_of(p, t, v, a, keyed, live)?;
        crate::recursion::honest::gates(&art, p, &z).map_err(|_| morps_core::VerifyError::reject(0).at("the child's gates"))?;
        Ok(z)
    };
    assemble(w, case, (proved, run), Arc::new(kept), label, live, &checked)
}

/// The level of `pt`'s proof `file`, its compiled tape recorded at `level`
/// under `keyed` ([`crate::recursion::proof::trace_proof`]), and its
/// artifact's bytes.
///
/// # Panics
///
/// If the level does not record or its artifact does not emit.
fn record<const K: usize, M: LevelMode>(
    pt: &ProofParts<'_, K, M>,
    shape: &CompiledShape,
    file: &ProofFile,
    keyed: Keyed<'_>,
    roles: &[RoleId],
    k: u64,
) -> (Tape, Vec<u8>) {
    let c = pt.c;
    morps_core::probe::mark("h.record");
    let mut tv = Verifier::keyed(keyed, Trace::new(), morps_core::wire::ProofReader::new(&file.stream));
    let tape = trace_proof::<M>(&c.pcs, &pt.d, shape, file, &mut tv).unwrap_or_else(|e| panic!("level {k} records: {e}"));
    morps_core::probe::mark("h.art_encode");
    let (bytes, _) = crate::artifact::emit::<M, _>(&tape, &c.pcs, &pt.d.context(shape), roles).unwrap_or_else(|e| panic!("level {k}'s artifact emits: {e}"));
    (tape, bytes)
}

/// The prover seed the harness's proof `k` draws: the pinned seed's
/// `fixed_point.level` stream `k`.
pub fn proof_seed(k: u64) -> ProverSeed {
    ProverSeed::pinned(0).child("fixed_point.level", k)
}

/// `l`'s child's witness at validity flag `live` (the gather sets nothing
/// else by it, [`crate::wiring::padded::Plan::gathered`]), gates checked.
///
/// # Panics
///
/// If the witness does not fill, or fails a gate (as a dummy's does when
/// its state is not zero).
pub fn filled<const K: usize, M: LevelMode>(l: &ChainProof<K, M>, live: F128) -> Vec<F128> {
    let w = &l.child.plan.widths;
    let mut z = l.child.z.clone();
    z[w.at(crate::wiring::padded::Col::new(crate::wiring::padded::Block::P, w.p.flag())) as usize] = live;
    l.child.gates(&z).unwrap_or_else(|e| panic!("the level's verifier fills again: the child's gates: {e}"));
    z
}
