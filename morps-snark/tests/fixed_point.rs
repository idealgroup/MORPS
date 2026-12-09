//! **`S`** (`docs/recursion.md` §9): the artifact whose proof verifies a
//! proof of `S`, or at depth 0 nothing, taken from keygen's cache
//! (`cache::keygen`), and a chain of its proofs at depths 0 to 3, each
//! under the same artifact with the same claims, decided from files under
//! its key and depth. Beside it `S₂`, whose proof verifies two proofs of
//! `S₂` (`docs/recursion.md` §10), and its chain over distinct children
//! ([`chain2`]). The finder's own tests here check that keygen's `S` is
//! the proven one.
//!
//! The artifact is read once a process, the chain built on it shared by
//! the tests that check it ([`chain`]). Run it with
//!
//! ```text
//! cargo test --release -p morps-snark --test fixed_point -- --nocapture
//! ```

#![allow(clippy::disallowed_methods, reason = "a test/example/bench crate: the truncating zip is allowed (clippy.toml)")]

use std::sync::OnceLock;
use std::time::Instant;

use expect_test::expect;
use morps_artifact::family::RoleId;
use morps_artifact::file::{HeaderField, ProofFile};
use morps_artifact::mode::{Clear, Pads};
use morps_artifact::security::Target;
use morps_cart::AlignedBytes;
use morps_cart::store::MatrixStore;
use morps_core::channel::{Message as _, Prover, Verifier};
use morps_core::channel::{NULL_STATE, public_item};
use morps_core::claim::Accumulator;
use morps_core::cs::Pcs as _;
use morps_core::sym::Plain;
use morps_core::testing::meter::{self, mib};
use morps_core::transcript::Keyed;
use morps_core::wire::ProofReader;
use morps_core::{F128, StreamError, VerifyError};
use morps_decider::{Decider, Error as DeciderError, Expected, State};
use morps_iop::keccak::sponge::{Absorbed, Salt, dense_inputs, witness_states};
use morps_snark::recursion::LevelMode;
use morps_snark::recursion::cache::{self, LoadError};
use morps_snark::recursion::case::{DeployedWorkload, Shape};
use morps_snark::recursion::chain::{ProofStats, filled, first, proof_in, proof_seed};
use morps_snark::recursion::consumer::ScWitness;
use morps_snark::recursion::finder::{
    Analytic, Declared, FamilySpec, GroupSpec, KeygenError, RoleSpec, build, build_family, dense_search_opts, find, find_family, search_at, shape,
};
use morps_snark::recursion::fixtures::{deployed_case_in, workload_over};
use morps_snark::recursion::honest::{Below, Calls, Child, ChildFiles};
use morps_snark::recursion::proof::{ProofWitness, prove_proof, verify_proof};
use morps_snark::recursion::setup::family_key;
use morps_snark::recursion::setup::{ChainProof, Key, ProofParts, ProverSetup, with_proof_parts};
use morps_snark::wiring::padded::AppRows;
use morps_snark::wiring::padded::{Block, Col};

mod apart_round;
#[allow(dead_code, reason = "shared by path: its file and refusal helpers are `all.rs`'s")]
#[path = "support/chain_file.rs"]
mod chain_file;
mod derived_directions;
#[path = "support/keygen.rs"]
mod keygen;
mod proof_format;
mod sc_file;
#[path = "../../morps-iop/tests/scratch.rs"]
mod scratch;

use chain_file::census_line;
use scratch::Scratch;

// ------------------------------------------------ the prover's peak heap

#[global_allocator]
static ALLOC: meter::Counting = meter::Counting;

#[allow(dead_code, reason = "shared by path: the budget helpers are `prover_memory.rs`'s")]
mod proof_meter;

use proof_meter::{Meter, on_mark};

/// A refusal's verifier error: bare, the setup's ([`LoadError::Proof`]) or
/// the decider's ([`DeciderError::Verify`]).
trait Refusal {
    fn verify_error(self) -> Option<VerifyError>;
}
impl Refusal for VerifyError {
    fn verify_error(self) -> Option<VerifyError> {
        Some(self)
    }
}
impl Refusal for LoadError {
    fn verify_error(self) -> Option<VerifyError> {
        if let LoadError::Proof { err, .. } = self { Some(err) } else { None }
    }
}
impl Refusal for DeciderError {
    fn verify_error(self) -> Option<VerifyError> {
        if let DeciderError::Verify(e) = self { Some(e) } else { None }
    }
}

/// Whether `r` is a rejection by the sub-protocol `at`.
fn rejected_at<T>(r: Result<T, impl Refusal>, at: &str) -> bool {
    matches!(r.err().and_then(Refusal::verify_error), Some(VerifyError::Reject { at: a, .. }) if a == at)
}

// ------------------------------------------------------------ the chain

const LABEL: &[u8] = b"morps-chain";

/// One level's row: its shape, its stats and its prover's meter.
struct Row {
    shape: Shape,
    stats: ProofStats,
    meter: Meter,
}

fn row<const K: usize, M: LevelMode>(l: &ChainProof<K, M>) -> Row {
    Row { shape: l.shape(), stats: l.stats(), meter: proof_meter::last() }
}

fn print(k: usize, r: &Row) {
    let (s, t, m) = (&r.shape, &r.stats, &r.meter);
    eprintln!(
        "step {k}: workload {:?} (transcript {} blocks), D {} bits, Aux {} cells, dims {:?}, PCS (rows, log_domain, queries, \
         p_rows, cols) {:?}, key {:02x}{:02x}{:02x}{:02x}…\n     \
         verifier {} muls, own Aux {} cells, {} FS blocks, proof {} bytes, {} perms to verify; accumulator {:?} \
         (claims, owed); {} owed objects, joined {:?}; its level.system {:?}; prover {:.2} s wall, {:.2} s CPU, peak {:.1} MiB \
         ({:.1} MiB above its {:.1} MiB start)",
        s.workload,
        s.transcript_blocks,
        s.dense_bits,
        s.aux,
        s.dims,
        s.pcs,
        s.key[0],
        s.key[1],
        s.key[2],
        s.key[3],
        t.verifier_muls,
        t.own_aux,
        t.fs_blocks,
        t.proof_bytes,
        t.verify_perms,
        t.acc,
        t.owed_objects,
        t.joined,
        t.middle_dims,
        m.wall,
        m.cpu,
        mib(m.peak),
        mib(m.above()),
        mib(m.base),
    );
}

/// One level's row, its breakdown, its owed objects and their cost by
/// how each is handled (`docs/recursion.md` §9).
fn report(k: usize, r: &Row) {
    use morps_snark::recursion::chain::{Handling, OwedRow};
    print(k, r);
    let t = &r.stats;
    let (fs, aux) = (t.fs_blocks, t.own_aux);
    eprintln!("  step {k} breakdown (transcript blocks / own-verifier Aux gates / challenges squeezed):");
    for s in &t.breakdown.segments {
        eprintln!("    {:<42} {:>6} {:>7} {:>6}", s.name, s.blocks, s.aux, s.challenges);
    }
    let (bsum, asum): (usize, usize) = t.breakdown.segments.iter().fold((0, 0), |(b, a), s| (b + s.blocks, a + s.aux));
    eprintln!("    {:<42} {:>6} {:>7}   (measured {fs} / {aux})", "total", bsum, asum);
    eprintln!(
        "  step {k} Sc wire {} elements; committed block {} cells ({} Z, {} point cells); separate owed folds: {} cubes, {} \
         rounds, {} scalars; the statement folds' one schedule: {} folds, {} rounds, {} scalars, {} blocks",
        t.sc.0, t.sc.1, t.sc.2, t.sc.3, t.separate.0, t.separate.1, t.separate.2, t.schedule.0, t.schedule.1, t.schedule.2, t.schedule.3
    );
    let group = |h: &Handling| match h {
        Handling::Joined(_) => 0,
        Handling::Contraction => 1,
        Handling::Separate => 2,
    };
    let groups = ["joined", "contractions", "separate"];
    eprintln!("  step {k} owed objects ({}):", t.owed.len());
    for o in &t.owed {
        let why = match &o.handling {
            Handling::Joined(h) => format!("joined {h}"),
            Handling::Contraction => "not joined: a contraction, no proof folds one".into(),
            Handling::Separate => "not joined: folded on its own".into(),
        };
        eprintln!(
            "    {:<22} {:<40} {:?} ×{} claims, {:>3} scalars, points {:?}{}: {why}",
            o.call.id,
            o.kind,
            o.dims,
            o.claims,
            o.scalars(),
            o.points,
            if o.own { ", the level's own call" } else { "" },
        );
    }
    // Per group: claims, scalars, exclusive point cells; and their share
    // of the separate folds' blocks and Aux, by scalars, and of the SC
    // consumer's setup segment's, by the cells they commit there. The
    // separate folds run on the statement folds' one schedule
    // (`docs/recursion.md` §5), whose segment they share by
    // their scalars.
    let (b_all, a_all) = t.breakdown.get("statement folds, one schedule");
    let of_schedule = t.separate.2 as f64 / t.schedule.2.max(1) as f64;
    let (b_sep, a_sep) = (b_all as f64 * of_schedule, a_all as f64 * of_schedule);
    let (b_head, a_head) = t.breakdown.get("Sc head");
    let sep_scalars: usize = t.owed.iter().filter(|o| group(&o.handling) != 0).map(OwedRow::scalars).sum();
    let head_elems = t.sc.1.max(1);
    let mut cost = [(0usize, 0usize, 0usize, 0.0f64, 0.0f64); 3];
    for o in &t.owed {
        let g = group(&o.handling);
        cost[g].0 += o.claims;
        cost[g].1 += o.scalars();
        cost[g].2 += o.points.1;
        if g != 0 {
            let share = o.scalars() as f64 / sep_scalars.max(1) as f64;
            let head = (o.claims + o.points.1) as f64 / head_elems as f64;
            cost[g].3 += share * b_sep + head * b_head as f64;
            cost[g].4 += share * a_sep + head * a_head as f64;
        }
    }
    eprintln!("  step {k} owed cost by group (claims, scalars, exclusive point cells, ≈blocks, ≈Aux):");
    for (g, name) in groups.iter().enumerate() {
        let c = cost[g];
        if c.0 == 0 {
            continue;
        }
        eprintln!("    {name:<40} {:>4} {:>6} {:>5} {:>8.0} {:>8.0}", c.0, c.1, c.2, c.3, c.4);
    }
    eprintln!("  step {k} the SC committed block: 2^{} cells, claimed as one tensor", t.lg_f);
}

/// `S` of arity `K` under the chain's label and its CART files, through
/// keygen's cache ([`cache::keygen`]), reported with its time.
fn keygen_cached<const K: usize, M: LevelMode>() -> Key<K, M> {
    let t0 = std::time::Instant::now();
    let (found, outcome) = cache::keygen::<K, M>(LABEL, Default::default());
    keygen::assert_loader_admits(&found);
    let security = morps_pcs::zk::Pcs::of_artifact(&found.art.artifact())
        .expect("S's PCS")
        .security(morps_artifact::security::DEFAULT_ETA)
        .map_or_else(|e| e.to_string(), |s| s.to_string());
    eprintln!("keygen's cache (K = {K}): {outcome}, {:.1} s; {security}", t0.elapsed().as_secs_f64());
    found
}

/// **The chain of `S`, built once a process**: `S` from keygen's cache, the
/// first proof under `S`'s key, and the proofs at depths 1, 2 and 3 each
/// over the one before, with every proof's row. The tests below share it,
/// each checking one thing of it, so the artifact is read once however
/// many of them run.
struct Chain<M: LevelMode = Pads> {
    /// `K`, the key of `S`'s family of one.
    key: [u8; 32],
    /// Each proof's row, the first proof's first.
    rows: Vec<Row>,
    /// Each proof's files, the first proof's first: from depth 1 on, the
    /// setup's.
    files: Vec<std::sync::Arc<ChildFiles>>,
    /// SHA3-256 of each proof's stream, the first proof's first
    /// ([`s_proofs_are_pinned`]).
    streams: Vec<[u8; 32]>,
    /// The proof at depth 3.
    proof: ChainProof<1, M>,
}

static CHAIN: OnceLock<Chain> = OnceLock::new();

/// [`Chain`] in the clear mode ([`proved_chain`]).
static CLEAR_CHAIN: OnceLock<Chain<Clear>> = OnceLock::new();

/// [`Chain`], proved on first use (`docs/recursion.md` §9): one artifact
/// `S`, its key `K = hash(S)`. The first proof is `S`'s at depth 0, its
/// setup's first proof (`docs/setup-phase.md` §3.3) — its child slot holds
/// a filler, `S`'s zero proof written at keygen, whose terminal its gate
/// does not ask — and the proofs at depths 1, 2 and 3 are `S`'s over
/// the one before, each proved through `S`'s setup. `S`'s artifact does
/// not depend on the key it is proved under; every proof of the chain is
/// made under `S`'s hash.
fn chain() -> &'static Chain {
    CHAIN.get_or_init(proved_chain)
}

/// [`chain`] in the clear mode (`docs/zk-pads.md` §8).
fn clear_chain() -> &'static Chain<Clear> {
    CLEAR_CHAIN.get_or_init(proved_chain)
}

/// [`Chain`] in the mode `M`, proved.
fn proved_chain<M: LevelMode>() -> Chain<M> {
    {
        morps_core::probe::install(on_mark);
        let found = keygen_cached::<1, M>();
        let key = family_key(found.art.hash);
        // The chain's first proof: `S`'s setup over fillers, at depth 0.
        let setup = ProverSetup::from_key(&found, LABEL).expect("S's setup");
        drop(found);
        let [mut proof] = setup.firsts("chain.first");
        proof.verify().unwrap_or_else(|e| panic!("the first proof: {e}"));
        let mut rows = vec![row(&proof)];
        let mut files = vec![proof.child().files.clone()];
        let mut streams = vec![morps_hash::sha3_256(&proof.proof().stream)];
        report(1, &rows[0]);
        for k in 2..=4u64 {
            proof = setup.prove([proof.child().clone()], &Default::default(), proof_seed(0x100 + k));
            proof.verify().unwrap_or_else(|e| panic!("step {k}: {e}"));
            rows.push(row(&proof));
            files.push(proof.child().files.clone());
            streams.push(morps_hash::sha3_256(&proof.proof().stream));
            report(k as usize, &rows[k as usize - 1]);
        }
        Chain { key, rows, files, streams, proof }
    }
}

/// **Every proof of the chain is `S`'s, with a fixed number of claims**
/// ([`chain`]): every proof has `S`'s artifact, the same claim counts
/// (matrix, vector, owed), and verifies; the last is at depth 3.
#[test]
fn every_proof_of_the_chain_is_s() {
    let Chain { rows, proof, .. } = chain();
    for (k, r) in rows.iter().enumerate() {
        assert_eq!(r.shape, rows[0].shape, "step {}: the proof is S's", k + 1);
        assert_eq!(r.stats.acc, rows[0].stats.acc, "step {}: the claim counts are S's", k + 1);
        assert_eq!(r.stats.owed_objects, rows[0].stats.owed_objects, "step {}: the owed objects are S's", k + 1);
    }
    // **The hosted joins** (`docs/recursion.md` §4.3): every
    // object the child owes claims on but its contractions joins a host of
    // the level's own, so the owed claims out are the contractions' alone,
    // one an object, and the separate owed folds hold nothing else.
    use morps_snark::recursion::chain::Handling;
    let t = &rows[0].stats;
    let contraction = |o: &&morps_snark::recursion::chain::OwedRow| o.call.id == morps_iop::keccak::leaf::FIXED_CONTRACT;
    for o in &t.owed {
        let joined = matches!(o.handling, Handling::Joined(_));
        assert!(joined != contraction(&o), "{} ({}): {:?}", o.kind, o.call.id, o.handling);
    }
    // No vector claim: a deferred vector's value is its contraction
    // leaf's alone (`docs/recursion.md` §6).
    assert_eq!(t.acc, (5, 2), "five matrix claims and the two contractions owed");
    assert_eq!(t.owed.iter().filter(contraction).count(), t.acc.1, "one owed claim a contraction");
    let mut cubes: Vec<(usize, usize)> = t.owed.iter().filter(contraction).map(|o| o.dims).collect();
    cubes.sort_unstable();
    cubes.dedup();
    assert_eq!(t.separate.0, cubes.len(), "the separate owed folds are the contractions' cubes alone");
    // **The statement's folds on one round schedule** (`docs/recursion.md`
    // §5): `level.system`'s and one a cube, as long as the longest, and the blocks the
    // schedule prices are the ones the transcript spends.
    assert_eq!(t.schedule.0, 1 + cubes.len(), "level.system's fold and one a cube");
    assert_eq!(t.breakdown.get("statement folds, one schedule").0, t.schedule.3, "the schedule's blocks are not the transcript's");
    artifact_holds(proof, "S");
}

/// **`S`'s proofs are pinned**: SHA3-256 of the proof stream of the first
/// proof, at depth 0, and of the proof at depth 3 ([`chain`]). The
/// depth-0 proof's filler is `S`'s zero proof, a false statement
/// (`docs/setup-phase.md` §3.3), so a change to the filler's writer moves
/// the first pin; the proof at depth 3 adds a child that is a proof, every
/// claim true. [`S_PROOF_FILE_KAT`] pins the depth-3 proof's whole file.
///
/// A move is a deliberate change, re-pinned under `UPDATE_EXPECT=1` and
/// called out in the commit that makes it.
#[test]
fn s_proofs_are_pinned() {
    let want = [
        expect!["ceee33b58ccd364db6a658f76d6cbc40d082875264c7959d457add9426c09612"],
        expect!["7aedb5a0307ca73889604e6139c9bc5d509bbeb0e930763949f27f9e2e9d0ea9"],
    ];
    let Chain { streams, .. } = chain();
    for (w, h) in want.iter().zip([streams[0], streams[3]]) {
        w.assert_eq(&morps_field::hex::encode(&h));
    }
}

/// **A level's artifact, `MORPSA20`** (`docs/verifier-artifact-format.md`
/// §11): it round-trips and every rule of the pure-pad decoder refuses it
/// with one field moved, and the audit re-derives its level part from the
/// level's statement and its matrices and finds it — and refuses one whose
/// arity the statement does not make, which every loader rule accepts. A
/// PCS the shape does not rebuild has no level part. Its sizes by section
/// are printed (§14).
fn artifact_holds<const K: usize>(proof: &ChainProof<K>, name: &str) {
    let bytes = &proof.art().bytes;
    let art = proof.art().artifact();
    eprintln!("{name}'s artifact:\n{}", proof_format::morpsa13::census(bytes));
    assert_eq!(art.arity(), K, "{name}: the arity is the workload's");
    proof_format::morpsa13::every_rule_refuses(bytes);
    with_proof_parts(proof.workload(), proof.case(), |pt| {
        let audit = |a: &morps_artifact::artifact::Artifact<morps_artifact::mode::Pads>| morps_snark::artifact::audit(a, pt.d.cfg, pt.d.check, pt.d.deferred);
        audit(&art).unwrap_or_else(|e| panic!("{name}: {e}"));
        // An arity the statement does not make: every loader rule holds and
        // the audit refuses it.
        let (_, _, tape_end) =
            morps_core::artifact::decode_tape_as(bytes, <morps_artifact::mode::Pads as morps_artifact::mode::PadMode>::MAGIC).expect("the tape part");
        let mut other = bytes.to_vec();
        // Group 0's arity, after the group count and its role.
        other[tape_end + 8..tape_end + 12].copy_from_slice(&(K as u32 + 1).to_le_bytes());
        let other = morps_artifact::artifact::Artifact::<morps_artifact::mode::Pads>::decode(&other).expect("another arity loads");
        assert_eq!(audit(&other).unwrap_err().rule, morps_artifact::artifact::Rule::Audit, "{name}: another arity");
    });
    // A PCS the shape does not rebuild (its P-rows no row box) has no level
    // part (§10.2).
    let hand = morps_pcs::testing::pcs::<morps_artifact::mode::Hiding>(morps_core::cs::Grid::new(24, 8), 15, 4).expect("a hand-built PCS");
    let refused = morps_artifact::artifact::Geometry::of(&morps_core::cs::Pcs::grid(&hand)).unwrap_err();
    assert_eq!(refused.rule, morps_artifact::artifact::Rule::Emit, "a hand-built PCS");
}

/// **What a parent reads of its child's row half is pinned at `S` and
/// `S₂`**: the cell point (`Plan::cell`'s point cells' sources, the query
/// set's fold point and `pcs.row_mle`'s point), the row map
/// (`pcs.row_mle`'s lane map, `morps_snark::recursion::sc::RowMap`), each
/// as the SHA3-256 of its debug form, and the parent's gates for the child,
/// its own `V` and `R` (`honest::own_views`), as the SHA3-256 of their SC
/// file. The parent's gates cannot move while these do not.
#[test]
fn the_row_halfs_context_is_pinned_at_s_and_s2() {
    fn digest<const K: usize>(l: &ChainProof<K>) -> [String; 3] {
        let art = l.art().artifact();
        let keyed = Keyed::new(LABEL, &l.child().public);
        let plan = morps_snark::recursion::honest::plan(&art, keyed).expect("the verifier plans");
        let (_, [v, r]) = morps_snark::recursion::honest::own_views(&art, &plan).expect("the pass");
        let cell = format!("{:?}", plan.cell.iter().map(|&j| plan.points[j as usize]).collect::<Vec<_>>());
        let row = morps_snark::recursion::consumer::Sc::row_map(&plan, &l.workload().layout, 0).expect("the row map");
        let file = morps_snark::recursion::cart::sc_matrices_artifact(&v, &r).expect("the SC file");
        let hex = |s: &[u8]| morps_field::hex::encode(&morps_hash::sha3_256(s));
        [hex(cell.as_bytes()), hex(format!("{row:?}").as_bytes()), hex(&file)]
    }
    let want = [
        [
            expect!["ef8fdfeb7f73af6cb0df0f183ed9d8e58250a93b9b3c40af5cbc2c4ddec22f82"],
            expect!["19b48df07b250494ea211e89bf648091f763752dda90c63721c0339ab0a4a4eb"],
            expect!["024ad23bb54006333cfb7dbf581ebe72c12ac655e392e2dd5ef90d034cc6467d"],
        ],
        [
            expect!["3750a0e85c610faab94cc64fc63d98d595b8a4e9c375a33b411eed2504faa22d"],
            expect!["ad521957d43e50f8a883786882c9754ecbe0cacd737318af07c6d0e277801e12"],
            expect!["d6ab13122003aaef550b1b01283c9ea4f6ba5f76edd778376c3ff536efa42db7"],
        ],
    ];
    for (w, got) in want.iter().zip([digest(&chain().proof), digest(&chain2().proofs[3][0])]) {
        for (w, g) in w.iter().zip(got) {
            w.assert_eq(&g);
        }
    }
}

/// **The compiled tapes' degree bounds hold on `S` and `S₂`**
/// (`docs/zk-pads.md` §3.3, §5.7): every relation of each fixed point's
/// compiled tape — `K₁`, `K₂` and the opening's row half — is of degree at
/// most one in the pads and in the committed cells. A property, never
/// re-pinned.
#[test]
fn the_hidden_degree_bounds_hold_on_s_and_s2() {
    let s2 = &chain2().proofs[3][0];
    for (name, tape) in [("S", chain().proof.tape()), ("S₂", s2.tape())] {
        let audit = morps_core::audit::audit(tape);
        audit.hidden_degree_bounds().unwrap_or_else(|e| panic!("{name}: the zk-IOP degree bounds: {e}"));
        let w = audit.worst();
        eprintln!("{name}: {} checks, {} outputs; worst degree msg {}, z {}, msg+z {}", audit.checks.len(), audit.outputs.len(), w.msg, w.z, w.msg_z);
    }
}

/// **The layouts' zero-knowledge facts hold on `S` and `S₂`**
/// (`morps_snark::Layout::check_zk`): each fixed point's random
/// row, and its pads, block, free cells, system run and witness `u`'s,
/// disjoint and in the grid.
#[test]
fn the_layouts_zero_knowledge_facts_hold_on_s_and_s2() {
    let s2 = &chain2().proofs[3][0];
    let (s, s2) = ((chain().proof.compiled_shape(), &chain().proof.case().pcs), (s2.compiled_shape(), &s2.case().pcs));
    for (name, (shape, pcs)) in [("S", s), ("S₂", s2)] {
        shape.level.layout.check_zk::<morps_artifact::mode::Pads>(pcs.grid()).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

/// **The proof at depth 3 is the proof computed afresh**: the proofs at
/// depths 1 to 3 took `S`'s shape from its setup — the case, the compile,
/// the recording, the extraction, the files — their files the setup's own.
/// The proof at depth 3 proved again over its children with none of it
/// kept ([`recomputed`]) is the same proof byte for byte: its
/// artifact, its proof's file, its accumulator, its verifier, its
/// `level.system` and witness as its parent's child.
#[test]
fn a_cached_proof_is_the_proof_recomputed() {
    let Chain { files, proof, .. } = chain();
    assert!(std::sync::Arc::ptr_eq(&files[1], &files[2]) && std::sync::Arc::ptr_eq(&files[2], &files[3]), "the proofs at depths 1 to 3 took the setup's shape");
    let again = recomputed(proof, 0x104);
    same_proof(proof, &again, "S at depth 3");
}

/// [`a_cached_proof_is_the_proof_recomputed`] at `S₂`: both proofs at
/// depth 3, over the two at depth 2 in either order.
#[test]
fn s2_a_cached_proof_is_the_proof_recomputed() {
    let Chain2 { proofs, .. } = chain2();
    let (l3, l4) = (&proofs[2], &proofs[3]);
    for j in 0..2 {
        assert!(std::sync::Arc::ptr_eq(&l3[j].child().files, &l4[j].child().files), "the proofs at depths 2 and 3 took the setup's shape");
    }
    same_proof(&l4[0], &recomputed(&l4[0], 0x208), "S₂ at depth 3");
    same_proof(&l4[1], &recomputed(&l4[1], 0x209), "S₂'s other proof at depth 3");
}

/// **`l` computed afresh**: its workload laid out, its case found, its
/// verifier recorded, extracted and filled again ([`proof_in`]), over its
/// own children, under its prover's seed `k`.
fn recomputed<const K: usize>(l: &ChainProof<K>, k: u64) -> ChainProof<K> {
    let w = workload_over(l.workload().children.clone(), LABEL, &l.workload().key, l.workload().state);
    let case = deployed_case_in(&w, &l.case().case.pcs, l.case().case.aux.capacity());
    proof_in(w, case, (LABEL, &roles_of(l)), l.live(), k)
}

/// **`a` and `b` are one level**: the case's shape and the workload's
/// values, the artifact, the proof's file, the accumulator, and the child
/// — its schedule, its verifier, its `level.system`, its
/// witness, its sponge — and the objects of its files (the fresh one's
/// reach one generation further, to objects of the same digests).
fn same_proof<const K: usize>(a: &ChainProof<K>, b: &ChainProof<K>, what: &str) {
    let (ca, cb) = (a.case(), b.case());
    assert!(
        ca.case.pcs == cb.case.pcs && ca.case.unpack.dense == cb.case.unpack.dense && ca.case.lowered.steps == cb.case.lowered.steps,
        "{what}: the case's shape"
    );
    assert!(
        ca.case.cfg.dims == cb.case.cfg.dims && ca.case.cfg.digests == cb.case.cfg.digests && ca.case.unpack.file.bytes() == cb.case.unpack.file.bytes(),
        "{what}: the configuration"
    );
    assert!(ca.aux == cb.aux && ca.inputs == cb.inputs && ca.dense == cb.dense, "{what}: the workload's values");
    assert!(a.art().hash == b.art().hash && a.art().bytes == b.art().bytes, "{what}: the artifact");
    // The deferred outputs are no part of the proof (`docs/proof-format.md`
    // §3.8): a recomputed level, whose artifact is recorded after it
    // proves, carries none.
    assert!(a.proof().stream == b.proof().stream && a.proof().opened == b.proof().opened, "{what}: the proof file");
    assert_eq!(format!("{:?}", a.acc()), format!("{:?}", b.acc()), "{what}: the accumulator");
    let (x, y) = (a.child(), b.child());
    assert!(x.schedule == y.schedule && x.after() == y.after() && x.public == y.public, "{what}: the child's schedule and sponge");
    assert!(x.plan == y.plan, "{what}: the child's plan");
    assert!(x.middle == y.middle, "{what}: the child's level.system");
    assert!(x.z() == y.z(), "{what}: the child's witness");
    let (fa, fb) = (&x.files, &y.files);
    assert!(
        fa.unpack.file.bytes() == fb.unpack.file.bytes() && fa.unpack.dense == fb.unpack.dense && fa.cfg.digests == fb.cfg.digests,
        "{what}: the files' own objects"
    );
    let digests = |f: &ChildFiles| f.file.iter().map(|v| v.digest).collect::<Vec<_>>();
    assert_eq!(digests(fa), digests(fb), "{what}: the files' vectors");
    match (&fa.below, &fb.below) {
        (Below::Groups(ga, _), Below::Groups(gb, _)) if ga.len() == 1 && gb.len() == 1 => {
            let ((sa, ba), (sb, bb)) = ((&ga[0].sc, &ga[0].files), (&gb[0].sc, &gb[0].files));
            assert!(sa.digests == sb.digests, "{what}: the SC consumer's matrices");
            assert!(ba.unpack.file.bytes() == bb.unpack.file.bytes() && ba.cfg.digests == bb.cfg.digests, "{what}: the child's files' own objects");
        }
        _ => panic!("{what}: a level of the chain verifies a child"),
    }
}

/// **The decider decides the proof at depth 3 from files under `K` and its
/// depth**, and
/// refuses another key or depth ([`decide`]).
#[test]
fn the_decider_decides_the_chain() {
    let Chain { proof, .. } = chain();
    decide(proof, &[proof.art().bytes.clone()], 4);
}

/// **[`the_decider_decides_the_chain`] in the clear mode**: `S`'s clear
/// proof at depth 3, decided from its `MORPSC20` artifact and files.
#[test]
fn the_decider_decides_the_clear_chain() {
    let Chain { proof, .. } = clear_chain();
    decide(proof, &[proof.art().bytes.clone()], 4);
}

/// **Every hash the store indexes `S`'s and `S₂`'s files under is the
/// matrix's own** ([`morps_cart::canon::content_hashes`] against each
/// [`morps_cart::Matrix::content_hash`]), the two files whose bit forms
/// take their field forms' hashes among them.
#[test]
fn the_files_hashes_are_their_matrices_at_s_and_s2() {
    let (k1, k2) = (keygen_cached::<1, Pads>(), keygen_cached::<2, Pads>());
    let mut frobs = 0;
    for (name, bytes) in k1.carts.0.iter().chain(&k2.carts.0).filter(|(n, _)| n.ends_with(".cart")) {
        let bytes = AlignedBytes::from_slice(bytes);
        let a = morps_cart::Artifact::parse(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        let each: Vec<[u8; 32]> = (0..a.matrices.len() as u32).map(|id| a.matrix(id).unwrap().content_hash()).collect();
        assert_eq!(morps_cart::canon::content_hashes(&a).unwrap(), each, "{name}");
        frobs += (0..a.matrices.len() as u32).filter(|&id| each.iter().any(|h| a.matrix(id).unwrap().content_hash_over(h) == Some(each[id as usize]))).count();
    }
    assert!(frobs > 0, "a bit form whose field form is in its file");
}

/// **An `Affine` node's table is its walk** at `S` and `S₂`
/// (`docs/affine-walk.md` §2.9): every node of every all-`Affine` matrix in
/// the files (the unpack matrix's pieces), its table's evaluation against
/// the traced walk replayed at the field, at random points.
#[test]
fn the_affine_tables_are_the_walk_at_s_and_s2() {
    let (k1, k2) = (keygen_cached::<1, Pads>(), keygen_cached::<2, Pads>());
    let mut rng = morps_core::testing::SplitMix(0x7AB1);
    let mut nodes = 0;
    for (name, bytes) in k1.carts.0.iter().chain(&k2.carts.0).filter(|(n, _)| n.ends_with(".cart")) {
        let bytes = AlignedBytes::from_slice(bytes);
        let a = morps_cart::Artifact::parse(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        for mle in (0..a.matrices.len() as u32).filter_map(|id| a.matrix(id).unwrap().affine_mle()) {
            for n in mle.nodes() {
                let (r, c) = match &n.map {
                    morps_cart::affine::Affine::Map(m) => (m.bits, m.local_bits()),
                    morps_cart::affine::Affine::Pair(x, y) => (x.bits, y.bits),
                };
                for _ in 0..4 {
                    let (x, y) = (rng.point(r), rng.point(c));
                    let walk = morps_cart::affine::eval(&morps_cart::affine::Native, &n.map, &x, &y);
                    assert_eq!(n.table().eval(&x, &y), walk, "{name}: {:?}", n.map);
                }
                nodes += 1;
            }
        }
    }
    assert!(nodes > 0, "the unpack matrices' pieces at both shapes");
}

/// **The proof at depth 3 as its parent's child, from its artifact and its
/// proof alone**
/// (`docs/verifier-artifact-format.md` §10; `docs/proof-format.md` §8): its
/// verifier extracted from the artifact's compiled tape in its padded
/// meaning (`honest::own_views`) and its witness filled from one run of the
/// tape over its proof file (`honest::reloaded`: the matrices from its
/// files, every call made but the file's deferred outputs, its cells
/// gathered from the run's values) — no statement and no `ProofContext` —
/// are the live child's, its sponge after the opening too.
#[test]
fn a_child_from_its_artifact_and_proof_is_the_live_one() {
    let Chain { proof, .. } = chain();
    let art = proof.art().artifact();
    let child = proof.child();
    let keyed = Keyed::new(LABEL, &child.public);
    let plan = morps_snark::recursion::honest::plan(&art, keyed).expect("the verifier plans");
    let own = morps_snark::recursion::honest::own_views(&art, &plan).expect("the pass");
    // Its gates checked against its own rows.
    let fill = |p: &morps_snark::wiring::padded::Plan, t: &morps_core::trace::Tape, v: &[F128], a: &morps_core::interp::Atoms<F128>, k: Keyed<'_>, l: F128| {
        let z = morps_snark::recursion::honest::witness_of(p, t, v, a, k, l)?;
        morps_snark::recursion::honest::gates(&art, p, &z).map_err(morps_core::VerifyError::from)?;
        Ok::<_, morps_core::VerifyError>(z)
    };
    // Its deferred outputs (`docs/proof-format.md` §3.8): the six matrix
    // claims' and the five contractions', one each, which its file
    // carries; a reload from them, or one that is given none of them and
    // evaluates their calls, is the live child. A file without them is
    // refused where they are asked of it.
    let given = morps_snark::recursion::honest::deferred_calls(&art.tape);
    let ids = |id: &str| given.iter().filter(|&&k| art.tape.calls[k as usize].id == id).count();
    assert_eq!((ids(morps_core::leaf::MATRIX_MLE), ids(morps_iop::keccak::leaf::FIXED_CONTRACT), given.len()), (6, 5, 11), "{given:?}");
    assert_eq!(proof.proof().deferred.len(), 11, "the file carries one output a deferred call");
    let stripped = morps_artifact::file::ProofFile { deferred: Vec::new(), ..proof.proof().clone() };
    let reload = |file: &morps_artifact::file::ProofFile, given: &[u32]| {
        child
            .files
            .with_answers(|deferred| {
                let (run, vals) = morps_snark::recursion::honest::child_run((&art, proof.case().pcs.code()), file, deferred, keyed, Calls { given })?;
                Ok::<_, morps_core::VerifyError>((fill(&plan, &art.tape, &vals, &run.atoms, keyed, proof.live())?, run))
            })
            .unwrap_or_else(|e| panic!("the depth-3 proof's child's objects: {e}"))
    };
    assert!(matches!(reload(&stripped, &given), Err(e) if e.to_string().contains("0 deferred outputs")), "a file without its deferred outputs is refused");
    for (file, given) in [(proof.proof(), &given[..]), (&stripped, &[][..])] {
        let (z, run) = reload(file, given).unwrap_or_else(|e| panic!("the depth-3 proof's child from its artifact: {e}"));
        assert!(plan == *child.plan && own == child.own_views(), "the child's plan, V and R");
        assert!(z == child.z(), "the child's witness, {} deferred outputs given", file.deferred.len());
        assert_eq!(run.after, child.after(), "the child's sponge after its opening");
    }
}

/// **A cost-neutral rewrite of `S`'s and `S₂`'s tapes is their `V` and
/// `R`**: four seeds of `neutral_rewrite` over each
/// artifact's tape, canonicalised and marked as the producer marks them,
/// give the artifact's own table, marks and the parent's `V` and `R`.
#[test]
fn a_rewrite_of_s_and_s2_is_their_system() {
    fn one<const K: usize>() {
        let key = keygen_cached::<K, Pads>();
        let art = morps_artifact::artifact::Artifact::<morps_artifact::mode::Pads>::decode(&key.art.bytes).expect("decodes");
        let tape = &art.tape;
        let maps = morps_snark::wiring::padded::linear_maps(tape);
        let kinds = morps_snark::recursion::leaf_table();
        let public = morps_core::channel::public_item(&art.hash, &[], &NULL_STATE);
        let keyed = Keyed::new(LABEL, &public);
        let plan = morps_snark::recursion::honest::plan(&art, keyed).expect("the plan");
        let (rest, own) = morps_snark::recursion::honest::own_views(&art, &plan).expect("the pass");
        let none = AppRows::default();
        for seed in 0..4 {
            let c = morps_core::artifact::Canonical::of(&morps_core::testing::neutral_rewrite(tape.clone(), seed));
            let (marks, _) = morps_snark::wiring::padded::marks(&c, &maps, &kinds).expect("the marks");
            let c = c.marked(marks);
            assert!(c.dag == tape.dag && c.marks == tape.marks, "K = {K}, seed {seed}: the table and its marks");
            let got = morps_snark::wiring::padded::views(&c, &maps, &kinds, &plan, &rest, &none).expect("the pass");
            assert!(got == own, "K = {K}, seed {seed}: the parent's V and R");
        }
    }
    one::<1>();
    one::<2>();
}

/// **The marks and the pass, timed**: at `S` and `S₂`, the marks
/// settled over the artifact's tape and their worklist's visits, the pass
/// writing `V` and `R` alone and its heap above its start, the whole
/// child's (`honest::own_views`) and the canonicaliser over the artifact's
/// tape, each the median of 21 on this thread.
#[test]
#[ignore = "measurement"]
fn the_marks_and_the_pass_timed() {
    fn one<const K: usize>() {
        let key = keygen_cached::<K, Pads>();
        let art = morps_artifact::artifact::Artifact::<morps_artifact::mode::Pads>::decode(&key.art.bytes).expect("decodes");
        let tape = &art.tape;
        let maps = morps_snark::wiring::padded::linear_maps(tape);
        let kinds = morps_snark::recursion::leaf_table();
        let public = morps_core::channel::public_item(&art.hash, &[], &NULL_STATE);
        let keyed = Keyed::new(LABEL, &public);
        let med = |f: &mut dyn FnMut()| {
            let mut v: Vec<f64> = (0..21)
                .map(|_| {
                    let t = std::time::Instant::now();
                    f();
                    t.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            v.sort_by(f64::total_cmp);
            v[10]
        };
        let (marks, settled) = morps_snark::wiring::padded::marks(tape, &maps, &kinds).expect("the marks");
        assert_eq!(marks, tape.marks, "the artifact's marks are the settled ones");
        let t_marks = med(&mut || drop(morps_snark::wiring::padded::marks(tape, &maps, &kinds).unwrap()));
        let plan = morps_snark::recursion::honest::plan(&art, keyed).unwrap();
        let (rest, none) = (morps_snark::recursion::honest::own_views(&art, &plan).unwrap().0, AppRows::default());
        let t_pass = med(&mut || drop(morps_snark::wiring::padded::views(tape, &maps, &kinds, &plan, &rest, &none).unwrap()));
        let start = meter::start_run();
        let vr = morps_snark::wiring::padded::views(tape, &maps, &kinds, &plan, &rest, &none).unwrap();
        let heap = meter::run_peak().saturating_sub(start);
        let out = meter::live().saturating_sub(start);
        drop(vr);
        let t_plan = med(&mut || drop(morps_snark::recursion::honest::plan(&art, keyed).unwrap()));
        let t_sys = med(&mut || drop(morps_snark::recursion::honest::own_views(&art, &plan).unwrap()));
        let t_canon = med(&mut || drop(morps_core::artifact::Canonical::of(tape)));
        eprintln!(
            "MARKS K={K}: marks {t_marks:.2} ms ({} marks; {} nodes over z naming {} products, {} visits); pass {t_pass:.2} ms, heap above its start {:.2} MiB peak, {:.2} MiB its output; honest::plan {t_plan:.2} ms; honest::own_views {t_sys:.2} ms; Canonical::of(artifact tape) {t_canon:.2} ms",
            marks.len(),
            settled.nodes,
            settled.pairs,
            settled.visits,
            mib(heap),
            mib(out)
        );
    }
    one::<1>();
    one::<2>();
}

/// **A child whose vector MLE claims a box larger than its vector is
/// refused, not evaluated** (`morps_artifact::calls::calls`): the
/// depth-3 proof's
/// artifact with its `level.coeff_mle` call's params `[l, n]` moved to
/// `[40, n + l − 40]` keeps the call's arguments and is admitted again from
/// its bytes, and `honest::reloaded` refuses it before building a `2^40` eq
/// table.
#[test]
fn a_child_vector_mle_in_too_large_a_box_is_refused() {
    let Chain { proof, .. } = chain();
    let mut art = proof.art().artifact();
    let call = art.tape.calls.iter_mut().find(|c| c.id == morps_core::leaf::COEFF_MLE).expect("a level.coeff_mle call");
    let n = call.inputs.len() as u128;
    call.param = vec![F128::from_u128(40), F128::from_u128(n - 40)];
    let art = morps_artifact::artifact::Artifact::<morps_artifact::mode::Pads>::decode(&art.encode()).expect("the moved params are admitted");
    let child = proof.child();
    let keyed = Keyed::new(LABEL, &child.public);
    let got = child
        .files
        .with_answers(|deferred| {
            morps_snark::recursion::honest::child_run((&art, proof.case().pcs.code()), proof.proof(), deferred, keyed, Calls { given: &[] })
        })
        .unwrap_or_else(|e| panic!("the depth-3 proof's child's objects: {e}"));
    let Err(e) = got else { panic!("a vector MLE in a box of 2^40 is refused") };
    assert!(e.to_string().contains("level.coeff_mle") && e.to_string().contains("a box of 2^40"), "the refusal names the call: {e}");
}

/// **Keygen's `S` is the proven `S`** (`docs/setup-phase.md` §3.7,
/// `docs/recursion.md` §9.1): keygen runs from shapes alone — every
/// level's compiled tape recorded over a zero-valued stream, nothing
/// hashed, committed or proved — and the chain is proved from its output.
/// Its artifact is, byte for byte, the one the verifier records over a real
/// proof of the chain ([`ChainProof::recorded`] over the proof at depth
/// 3); its shape, own `Aux`, verifier multiplications and FS blocks are the
/// first proof's, and the first proof's
/// proof is no longer than the analytic bound.
#[test]
fn the_analytic_s_is_the_proven_s() {
    analytic_s_is_proven(chain());
}

/// **[`the_analytic_s_is_the_proven_s`] in the clear mode.**
#[test]
fn clear_the_analytic_s_is_the_proven_s() {
    analytic_s_is_proven(clear_chain());
}

/// [`the_analytic_s_is_the_proven_s`] over `chain`, in its mode.
fn analytic_s_is_proven<M: LevelMode>(Chain { rows, proof, .. }: &Chain<M>) {
    let t0 = Instant::now();
    let a = shape::<1, M>(LABEL);
    eprintln!("{}keygen took {:.2} s", a.report(), t0.elapsed().as_secs_f64());
    same_as_proven(&a, &rows[0], &proof.recorded(), "S");
}

/// **[`the_analytic_s_is_the_proven_s`] at arity two**: `S₂`.
#[test]
fn s2_the_analytic_s_is_the_proven_s() {
    s2_analytic_s_is_proven(chain2());
}

/// **[`s2_the_analytic_s_is_the_proven_s`] in the clear mode.**
#[test]
fn clear_s2_the_analytic_s_is_the_proven_s() {
    s2_analytic_s_is_proven(clear_chain2());
}

/// [`s2_the_analytic_s_is_the_proven_s`] over `chain`, in its mode.
fn s2_analytic_s_is_proven<M: LevelMode>(Chain2 { rows, proofs, .. }: &Chain2<M>) {
    let t0 = Instant::now();
    let a = shape::<2, M>(LABEL);
    eprintln!("{}keygen took {:.2} s", a.report(), t0.elapsed().as_secs_f64());
    same_as_proven(&a, &rows[0][0], &proofs[0][0].recorded(), "S₂");
    assert!(proofs[3][0].recorded() == proofs[0][0].art().bytes, "S₂: the depth-3 proof's verifier, re-recorded from its proof, is S₂");
}

/// **`S₂`'s opening schedule is the soundness record's**
/// (`docs/pcs-interface.md` §9, at the deployed 120 bits): `S₂`'s domain
/// is `2^16`, where a BEEP row-sumcheck round is worth 112.23 bits
/// (`docs/beep-opening.md` §4.3), so each row round grinds the 8 bits the
/// target still needs (§6.4). Everything is priced at the true rate: the
/// mask region's columns and the query padding are in the message
/// (`K = 1096` over 1024 committed columns, the padding covering the
/// samples' row values), `ρ₋ = (K − 1)/n` sits a little above 1/64, a query
/// is worth 2.729 bits rather than the record's 2.778 at the nominal rate,
/// and 104 bits over the 16-bit query grind budget take 39 queries (38.1
/// rounded up). Those 39 are worth 106.4 bits, so the schedule grinds the
/// 14 the target still needs.
/// From shapes alone ([`shape`]), in seconds.
#[test]
fn s2_the_schedule_is_the_soundness_records() {
    let a = shape::<2, Pads>(LABEL);
    let pcs = &a.pcs;
    let (n, k) = (pcs.layout().codeword_len(), pcs.layout().msg_len());
    let p = morps_artifact::security::Proximity::new(n, k, morps_artifact::security::DEFAULT_ETA).expect("a positive radius");
    eprintln!(
        "S₂: K = {k}, n = {n}, a fold round {:.2} bits, a query {:.3} bits, {} queries, {:?}",
        p.fold_round_bits(),
        p.per_query_bits(),
        pcs.n_queries(),
        pcs.grind()
    );
    assert_eq!(n, 1 << 16, "S₂'s domain");
    assert_eq!((pcs.n_queries(), pcs.grind()), (39, morps_artifact::security::Grind::new(14, 8)), "39 queries, a 14-bit query grind, an 8-bit fold grind");
    let q_bits = 39.0 * p.per_query_bits();
    assert!(q_bits + 14.0 >= 120.0 && q_bits + 13.0 < 120.0, "14 bits of query grind, and no less");
    let fold = p.fold_round_bits();
    assert!(fold + 8.0 >= 120.0 && fold + 7.0 < 120.0, "a BEEP fold round grinds 8 bits at 120 (docs/beep-opening.md §6.4)");
}

/// Keygen's `a` against a proved chain's first proof's row and its
/// artifact.
fn same_as_proven<const K: usize, M: LevelMode>(a: &Analytic<K, M>, l1: &Row, art: &[u8], name: &str) {
    assert!(a.art.bytes == art, "{name}: the analytic artifact is the proven one, byte for byte");
    assert_eq!(a.shape, l1.shape, "{name}: the analytic shape is the first proof's");
    let st = a.stats();
    let t = &l1.stats;
    assert_eq!((st.own_aux, st.verifier_muls, st.fs_blocks), (t.own_aux, t.verifier_muls, t.fs_blocks), "{name}: own Aux, verifier muls, FS blocks");
    assert!(t.proof_bytes <= st.proof_bytes_max, "{name}: the first proof is within the analytic bound");
}

/// **The pinned shapes are the ones the search finds**
/// ([`Declared::deployed`], [`find`]), and keygen refuses a shape `S` does
/// not hold, with what it found ([`KeygenError`]).
#[test]
fn the_deployed_records_are_found() {
    deployed_records_are_found::<Pads>();
}

/// **[`the_deployed_records_are_found`] in the clear mode.**
#[test]
fn clear_the_deployed_records_are_found() {
    deployed_records_are_found::<Clear>();
}

/// [`the_deployed_records_are_found`] in the mode `M`.
fn deployed_records_are_found<M: LevelMode>() {
    let (search, none) = (dense_search_opts(), std::sync::Arc::new(AppRows::default()));
    for target in Target::ALL {
        let search = search_at(target);
        assert_eq!(find::<1, M>(LABEL, &none, &search).ok(), Declared::deployed::<1, M>(target), "S's pinned shape at {target:?}");
        assert_eq!(find::<2, M>(LABEL, &none, &search).ok(), Declared::deployed::<2, M>(target), "S₂'s pinned shape at {target:?}");
    }
    let declared = Declared::deployed::<2, M>(Target::default()).expect("S₂'s pinned shape");
    let refused = |d: Declared| build::<2, M>(&search, LABEL, none.clone(), &d).err().expect("refused");
    let own = shape::<2, M>(LABEL).child.aux_len();
    // A capacity one under `S₂`'s own `Aux` is refused at the first filler
    // past it: a build before `S`, whose `Aux` is larger than `S`'s.
    assert!(
        matches!(refused(Declared { capacities: vec![own - 1], ..declared.clone() }), KeygenError::Aux { own: filler, capacity, .. } if capacity == own - 1 && filler >= own)
    );
    let grind = morps_artifact::security::Grind { query: declared.pcs.grind.query + 1, ..declared.pcs.grind };
    let pcs = morps_pcs::geometry::PcsShape { grind, ..declared.pcs.clone() };
    assert_eq!(refused(Declared { pcs, capacities: declared.capacities.clone() }), KeygenError::Pcs { role: RoleId(0), pcs: Box::new(declared.pcs) });
}

/// **WHAT-IF**: the `S` of another design, from shapes alone
/// ([`find`] then [`build`] under another search), in seconds. The
/// design is read from the environment — `WHAT_IF_K` (1 or 2, default 1),
/// `WHAT_IF_RATE0` (`log₂` inverse rate, default the deployed
/// `DEPLOYED_LOG_INV_RATE`), `WHAT_IF_TARGET` (security bits),
/// `WHAT_IF_GRIND` (grind bits) — every other knob the deployed search's
/// (`morps_snark::recursion::finder::dense_search_opts`). Prints the declared shape, `S`, its
/// own `Aux` (gates), verifier multiplications, FS blocks, permutations a
/// child and proof size.
///
/// ```text
/// WHAT_IF_K=2 cargo test --release -p morps-snark --test fixed_point what_if -- --ignored --nocapture
/// ```
#[test]
#[ignore = "measurement"]
fn what_if() {
    let var = |name: &str| std::env::var(name).ok().map(|v| v.parse::<f64>().unwrap_or_else(|e| panic!("{name}={v}: {e}")));
    let mut search = dense_search_opts();
    if let Some(r) = var("WHAT_IF_RATE0") {
        search.rate0 = Some(r as usize);
    }
    if let Some(t) = var("WHAT_IF_TARGET") {
        search.target = t;
    }
    if let Some(g) = var("WHAT_IF_GRIND") {
        search.grind = g as u32;
    }
    let t0 = Instant::now();
    let none = std::sync::Arc::new(AppRows::default());
    let report = match var("WHAT_IF_K").map_or(1, |k| k as usize) {
        1 => build::<1, Pads>(&search, LABEL, none.clone(), &find::<1, Pads>(LABEL, &none, &search).expect("S's shape")).expect("S").report(),
        2 => build::<2, Pads>(&search, LABEL, none.clone(), &find::<2, Pads>(LABEL, &none, &search).expect("S₂'s shape")).expect("S₂").report(),
        k => panic!("WHAT_IF_K={k}: arity 1 or 2"),
    };
    eprintln!("{report}keygen took {:.2} s", t0.elapsed().as_secs_f64());
}

/// **A joined owed claim of the depth-3 proof's moved is refused**
/// ([`joined_tampers`]).
#[test]
fn a_joined_owed_claim_moved_is_refused() {
    let Chain { key, proof, .. } = chain();
    joined_tampers(proof, &public_item(key, &[], &proof.state()));
}

/// **A level over children it does not fit is refused by its own
/// verifier**: `run`, the level proved over them on purpose
/// ([`proof_in_verified`]), either assembles and its native verifier
/// refuses it, or its assembly stops where it fills the level's own
/// compiled verifier from its run over its proof
/// ([`morps_snark::recursion::honest::checked`]) and that system does not hold
/// (`the child's gates`). A panic anywhere else fails the test: before this
/// helper, any panic counted as the refusal. Which of the system's rows
/// fails is not said: these runs are refused with the opening's key and
/// state ties deleted too, by the rows of the children below; the
/// state tie alone is the child's own gates in
/// [`a_childs_state_is_the_one_it_absorbed`].
fn refused_by_its_verifier<const K: usize, M: LevelMode>(what: &str, run: &dyn Fn() -> ChainProof<K, M>) {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| morps_core::honesty::dishonest(run))) {
        Ok(l) => {
            let verdict = l.verify();
            assert!(matches!(verdict, Err(morps_core::VerifyError::Reject { .. })), "{what}: {verdict:?}");
        }
        Err(p) => {
            let msg = panic_text(&*p);
            assert!(msg.starts_with("the level's verifier fills: the child's gates"), "{what}: stopped elsewhere: {msg}");
        }
    }
}

/// A caught panic's message.
fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_string())).unwrap_or_default()
}

/// **A dummy with a state, and a parent under another key, are refused**
/// (`docs/recursion.md` §7.2, §8): a proof of a nonzero public state
/// verifies and fills as a real child, but filled as a dummy it fails its
/// nulled rows; and a parent under another key than its child absorbed is
/// refused by its own verifier ([`refused_by_its_verifier`]).
#[test]
fn a_false_flag_or_a_foreign_key_is_refused() {
    let Chain { key, proof, .. } = chain();
    let state = [7u8; 32];
    let stated = proof_in_verified(workload_over([child_again(proof)], LABEL, key, state), proof, F128::ONE);
    stated.verify().expect("a proof of a public state");
    filled(&stated, F128::ONE);
    let dummy = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| filled(&stated, F128::ZERO)));
    let msg = panic_text(&*dummy.expect_err("a dummy with a nonzero state was filled"));
    assert!(msg.starts_with("the level's verifier fills again: the child's gates"), "the filler stopped elsewhere: {msg}");
    let other = [0x3Du8; 32];
    refused_by_its_verifier("a proof under another key over the depth-3 proof", &|| {
        proof_in_verified(workload_over([child_again(proof)], LABEL, &other, NULL_STATE), proof, F128::ONE)
    });
}

// ------------------------------------------------- S₂: the chain of arity two

/// **The key a child of the arity-two chain is keyed otherwise with**.
const OTHER: [u8; 32] = [0x2B; 32];

/// **The chain of `S₂`, built once a process** (`docs/recursion.md`
/// §10.5): `S₂` from keygen's cache, then **two** first proofs under
/// `S₂`'s key — distinct proofs over two distinct fillers — and at each
/// depth after, two proofs over the pair below, in either order and under
/// their own seeds: the pair `(a, b)` at depth `d` gives `S₂(a, b)` and
/// `S₂(b, a)` at depth `d + 1`. Every proof's children are two distinct
/// proofs, so a mixing of one child's cells with the other's does not
/// hide. Beside them, a first proof keyed otherwise: `S₂`'s setup's first
/// proof under [`OTHER`] ([`ProverSetup::under`]) — its artifact is
/// `S₂`'s, and at depth 0 its fillers are asked nothing.
struct Chain2<M: LevelMode = Pads> {
    /// `K`, the key of `S₂`'s family of one.
    key: [u8; 32],
    /// Each depth's two proofs, the first proofs first.
    proofs: Vec<[ChainProof<2, M>; 2]>,
    /// Each depth's two rows.
    rows: Vec<[Row; 2]>,
    /// A first proof under [`OTHER`], its child filled for depth 1.
    other: ChainProof<2, M>,
}

static CHAIN2: OnceLock<Chain2> = OnceLock::new();

/// [`Chain2`] in the clear mode ([`proved_chain2`]).
static CLEAR_CHAIN2: OnceLock<Chain2<Clear>> = OnceLock::new();

/// [`Chain2`], generated and proved on first use.
fn chain2() -> &'static Chain2 {
    CHAIN2.get_or_init(proved_chain2)
}

/// [`chain2`] in the clear mode (`docs/zk-pads.md` §8).
fn clear_chain2() -> &'static Chain2<Clear> {
    CLEAR_CHAIN2.get_or_init(proved_chain2)
}

/// [`Chain2`] in the mode `M`, proved.
fn proved_chain2<M: LevelMode>() -> Chain2<M> {
    {
        morps_core::probe::install(on_mark);
        let found = keygen_cached::<2, M>();
        let key = family_key(found.art.hash);
        // The chain's first two proofs: `S₂`'s setup over fillers, at
        // depth 0, under two seeds.
        let setup = ProverSetup::from_key(&found, LABEL).expect("S₂'s setup");
        drop(found);
        let pair = setup.firsts("chain2.first");
        for (i, l) in pair.iter().enumerate() {
            l.verify().unwrap_or_else(|e| panic!("first proof #{i}: {e}"));
        }
        // A first proof under another key: `S₂`'s setup proving under it, over
        // fillers keyed with it too.
        let other = setup.under(OTHER).first(&Default::default(), morps_hash::prg::ProverSeed::pinned(0).child("chain2.other", 0));
        assert_eq!(family_key(other.art().hash), key, "S₂'s artifact moved with the key");
        let row_of = |l: &ChainProof<2, M>| row(l);
        let mut rows = vec![[row_of(&pair[0]), row_of(&pair[1])]];
        report(1, &rows[0][0]);
        let mut proofs = vec![pair];
        for k in 2..=4u64 {
            let pair = {
                let [a, b] = &proofs[proofs.len() - 1];
                let first = setup.prove([a.child().clone(), b.child().clone()], &Default::default(), proof_seed(0x200 + 2 * k));
                first.verify().unwrap_or_else(|e| panic!("step {k}: {e}"));
                let r0 = row_of(&first);
                let second = setup.prove([b.child().clone(), a.child().clone()], &Default::default(), proof_seed(0x201 + 2 * k));
                second.verify().unwrap_or_else(|e| panic!("step {k}': {e}"));
                rows.push([r0, row_of(&second)]);
                [first, second]
            };
            report(k as usize, &rows[k as usize - 1][0]);
            proofs.push(pair);
        }
        Chain2 { key, proofs, rows, other }
    }
}

/// **The derived-values audit's directions at `S₂`:** the deployed level's list at arity
/// two, the children's sums along all-ones among them. A run that passes
/// with another accumulator than the honest one is a false claim handed on,
/// and fails too.
#[test]
fn s2_derived_value_directions_are_refused() {
    use morps_core::channel::Prover;
    use morps_core::sym::Plain;
    use morps_core::testing::tamper::{lies, record};
    use morps_snark::recursion::consumer::ScWitness;
    use morps_snark::recursion::proof::{ProofWitness, prove_proof, verify_proof};
    use morps_snark::recursion::setup::with_proof_parts;
    let l = &chain2().proofs[1][0];
    let shape = l.compiled_shape();
    let tape = l.tape();
    let public = l.workload().public();
    with_proof_parts(l.workload(), l.case(), |pt| {
        let sc = [
            ScWitness { widths: &l.workload().children[0].plan.widths, z: l.workload().children[0].z() },
            ScWitness { widths: &l.workload().children[1].plan.widths, z: l.workload().children[1].z() },
        ];
        let witness = ProofWitness { inputs: &l.case().inputs, dense: &l.case().dense, aux: &l.case().aux, sc: &sc };
        let prove = || {
            let mut p = Prover::keyed(Keyed::new(LABEL, &public), Plain);
            prove_proof::<Pads>(&pt.c.pcs, &pt.d, shape, pt.fold, &witness, morps_hash::prg::ProverSeed::pinned(0x51), &mut p).expect("the proof proves")
        };
        let verify =
            |f: &morps_artifact::file::ProofFile| verify_proof::<Pads>(&pt.c.pcs, &pt.d, shape, (tape, &l.workload().key), Keyed::new(LABEL, &public), f);
        let ((acc, file), rec) = record(prove);
        let _ = verify(&file).expect("the honest proof verifies");
        for (name, moved) in derived_directions::directions(&rec, &file.stream, 2) {
            let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| lies(&moved, prove).0.1));
            let verdict = match run {
                Err(_) => "the prover stopped".to_string(),
                Ok(bad) => match verify(&bad) {
                    Err(e) => format!("refused: {e}"),
                    Ok(a) if a != acc => "the run passed with other outgoing claims".to_string(),
                    Ok(_) => "ACCEPTED".to_string(),
                },
            };
            eprintln!("S₂: {name}: {verdict}");
            assert!(verdict.starts_with("refused"), "S₂: {name}: {verdict}");
        }
    });
}

/// **An accumulator that is not the previous digest is refused**
/// (`docs/hash-layout.md` §7): the depth-3 proof of `S`'s chain
/// proved again over its witness with one bit of a child's accumulator
/// moved — lanes 0–3 of a transcript block that opens a call, in the
/// padded inputs and in `D` alike, everything else honest — is refused by
/// the whole verdict, the decider's over its file. The bytes swept are the
/// accumulators, 32 a block, one group, sampled; the prover runs in a
/// dishonest scope.
#[test]
fn a_false_accumulator_is_refused() {
    use morps_core::channel::Prover;
    use morps_core::sym::Plain;
    use morps_core::testing::tamper::{Cells, Plan, sweep};
    use morps_iop::keccak::Lane;
    use morps_iop::keccak::classes::TRANSCRIPT;
    use morps_snark::recursion::consumer::ScWitness;
    use morps_snark::recursion::proof::{ProofWitness, prove_proof};
    let Chain { proof: l, .. } = chain();
    let shape = l.compiled_shape();
    let public = l.workload().public();
    let c = &l.workload().layout.lay.classes[TRANSCRIPT];
    let opens: Vec<usize> = (1..c.blocks).filter(|j| !c.shifted.iter().any(|r| r.contains(j))).collect();
    assert!(opens.len() > 2, "the child's transcript chains");
    let (inputs, dense) = (&l.case().inputs, &l.case().dense);
    // Child 0's transcript's chain, one state a block.
    let chain = inputs[TRANSCRIPT][0].resolve().0;
    // Each accumulator's state in `D`, found by its value.
    let at_dense: Vec<usize> = opens
        .iter()
        .map(|&j| {
            let st = &chain[j];
            let at: Vec<usize> = (0..dense.len()).filter(|&d| dense[d] == *st).collect();
            assert_eq!(at.len(), 1, "block {j}'s state is once in D");
            at[0]
        })
        .collect();
    let honest: Vec<u8> = opens.iter().flat_map(|&j| (0..4).flat_map(|w| chain[j][Lane::new(w)].to_le_bytes()).collect::<Vec<u8>>()).collect();
    let mut cells = Cells::new();
    for (k, _) in opens.iter().enumerate() {
        cells.push("SC.Accs", "accumulator", 32 * k, 32);
    }
    let mut decider = Decider::new(store_for(&l.child().files), morps_snark::recursion::leaf_table());
    decider.admit(&l.art().bytes).expect("the decider admits S");
    let file_shape = l.art().artifact().file_shape().expect("S's file shape");
    let header = morps_artifact::file::Header { artifact: l.art().hash, public: public.to_vec(), label: LABEL.to_vec() };
    with_proof_parts(l.workload(), l.case(), |pt| {
        let sc = [ScWitness { widths: &l.workload().children[0].plan.widths, z: l.workload().children[0].z() }];
        let verdict = |accs: &[u8]| -> Result<(), String> {
            if accs.len() != honest.len() {
                return Err("not one accumulator a block".into());
            }
            let (mut inputs, mut chain, mut dense) = (inputs.clone(), chain.clone(), dense.clone());
            for (k, (&j, &d)) in opens.iter().zip(&at_dense).enumerate() {
                for w in 0..4 {
                    let at = 32 * k + 8 * w;
                    let delta =
                        u64::from_le_bytes(accs[at..at + 8].try_into().expect("a lane")) ^ u64::from_le_bytes(honest[at..at + 8].try_into().expect("a lane"));
                    chain[j][Lane::new(w)] ^= delta;
                    dense[d][Lane::new(w)] ^= delta;
                }
            }
            inputs[TRANSCRIPT][0] = morps_iop::keccak::sponge::Absorbed::States(chain);
            let witness = ProofWitness { inputs: &inputs, dense: &dense, aux: &l.case().aux, sc: &sc };
            let mut p = Prover::keyed(Keyed::new(LABEL, &public), Plain);
            let (_, file) = morps_core::honesty::dishonest(|| {
                prove_proof::<Pads>(&pt.c.pcs, &pt.d, shape, pt.fold, &witness, morps_hash::prg::ProverSeed::pinned(0xACC), &mut p)
            })?;
            let bytes = file.write(&header, &file_shape).map_err(|e| e.to_string())?;
            decider
                .decide(&bytes, Expected { label: LABEL, params: &[], state: State::Is(l.state()), role: morps_decider::RoleId(0) })
                .map(drop)
                .map_err(|e| format!("{e:?}"))
        };
        // One accumulator bit moved by hand: the refusal named.
        let mut one = honest.clone();
        one[32 * (opens.len() / 2) + 5] ^= 1 << 3;
        let refused = verdict(&one).expect_err("a false accumulator is refused");
        eprintln!("one accumulator bit moved: {refused}");
        sweep("S's accumulators", &honest, &cells, Plan::Sample { random: 3, seed: 0xACC5 }, verdict).assert_sound();
    });
}

/// **Every proof of `S₂`'s chain is `S₂`'s, with (5, 2)**
/// (`docs/recursion.md` §10.6): every proof of both columns has `S₂`'s
/// shape and artifact, the claim counts (5, 2) — five matrix claims, two
/// contractions owed — whatever the children bring; every owed object but
/// the contractions joins a host; a first proof's two children are the
/// dummy child and every later proof's are distinct proofs;
/// the last is at depth 3.
#[test]
fn s2_every_proof_of_the_chain_is_s2() {
    let Chain2 { proofs, rows, .. } = chain2();
    let s = &rows[0][0];
    for (k, pair) in rows.iter().enumerate() {
        for (j, r) in pair.iter().enumerate() {
            assert_eq!(r.shape, s.shape, "step {}{}: the proof is S₂'s", k + 1, ["", "'"][j]);
            assert_eq!(r.stats.acc, (5, 2), "step {}{}: five matrix claims and the two contractions owed", k + 1, ["", "'"][j]);
            assert_eq!(r.stats.owed_objects, s.stats.owed_objects, "step {}: the owed objects are S₂'s", k + 1);
        }
    }
    use morps_snark::recursion::chain::Handling;
    let contraction = |o: &&morps_snark::recursion::chain::OwedRow| o.call.id == morps_iop::keccak::leaf::FIXED_CONTRACT;
    for o in &s.stats.owed {
        let joined = matches!(o.handling, Handling::Joined(_));
        assert!(joined != contraction(&o), "{} ({}): {:?}", o.kind, o.call.id, o.handling);
    }
    for (k, pair) in proofs.iter().enumerate() {
        for l in pair {
            let [c0, c1] = &l.workload().children;
            let distinct =
                c0.z() != c1.z() && c0.proof().stream[..32 * l.case().pcs.commitment_len()] != c1.proof().stream[..32 * l.case().pcs.commitment_len()];
            assert_eq!(distinct, k > 0, "step {}: one filler twice, then two distinct children", k + 1);
        }
        assert!(pair[0].child().z() != pair[1].child().z(), "step {}: the two proofs are distinct", k + 1);
    }
    artifact_holds(&proofs[3][0], "S₂");
}

/// **The decider decides `S₂`'s proof at depth 3 from files under `K` and
/// its depth**,
/// and refuses another key or depth ([`decide`]).
#[test]
fn s2_decider_decides_the_chain() {
    let Chain2 { proofs, .. } = chain2();
    decide(&proofs[3][0], &[proofs[3][0].art().bytes.clone()], 4);
}

/// **A setup from keygen's key directory proves what keygen's setup proves**
/// (`docs/setup-phase.md` §3.1–§3.2): `S₂`'s setup built from its artifact,
/// its CART files and its prover key, nothing else, and its proof over
/// the chain's first two proofs, at their depth and under the seed the
/// chain drew, is the chain's proof at depth 1 byte for byte — both from
/// the children
/// in memory and from their proof files reloaded. A setup under another
/// label is refused by the validating setup (its children's vectors, which
/// the label enters, do not rebuild), and so is one over a tampered unpack
/// matrix's file, which states the children's `Aux` capacity.
#[test]
fn s2_a_setup_from_a_saved_entry_proves_the_chains_proof() {
    use morps_snark::recursion::setup::{ProverSetup, VerifierSetup};
    let Chain2 { key, proofs, .. } = chain2();
    let ([a, b], want) = (&proofs[0], &proofs[1][0]);
    let dir = cache::kept(&keygen_cached::<2, Pads>());
    let setup = ProverSetup::<2>::new(&a.art().bytes, &dir, LABEL).expect("the setup builds from S");
    assert_eq!(setup.key(), *key, "the setup's key is S's family's");
    // `chain2` proves the proof at depth 1 over `[a, b]` under
    // `proof_seed(0x204)`.
    let seed = || proof_seed(0x204);
    let got = setup.prove([a.child().clone(), b.child().clone()], &Default::default(), seed());
    assert!(got.proof() == want.proof(), "the setup's proof is the chain's");
    assert!(got.child().z() == want.child().z(), "the setup's child is filled as the chain's");
    assert_eq!(got.art().hash, want.art().hash, "the setup's level is S's");
    let art = a.art().artifact();
    let shape = art.file_shape().expect("S's file shape");
    let file = |l: &ChainProof<2>| {
        let header = morps_artifact::file::Header { artifact: l.art().hash, public: l.child().public.clone(), label: LABEL.to_vec() };
        l.child().proof().write(&header, &shape).expect("the child's proof writes")
    };
    let (fa, fb) = (file(a), file(b));
    let reloaded = prove_files(&setup, [&fa, &fb], seed()).expect("the children reload from their files");
    assert!(reloaded.proof() == want.proof(), "the setup's proof over reloaded children is the chain's");
    // One store a process (`docs/setup-phase.md` §3.8), in either order: a
    // setup's store handed on to its decider, and a decider's lent to a
    // setup. Each decider decides the children; each setup proves the
    // chain's proof over their files.
    let store = cache::store_of(&dir).expect("the entry's store");
    let setup_first = ProverSetup::<2>::over(morps_core::artifact::Hashed::of(&a.art().bytes), &store, &dir, LABEL).expect("a setup over a borrowed store");
    let mut deciders = [store, cache::store_of(&dir).expect("the entry's store")].map(|store| Decider::new(store, morps_snark::recursion::leaf_table()));
    let decider_first =
        ProverSetup::<2>::over(morps_core::artifact::Hashed::of(&a.art().bytes), deciders[1].store(), &dir, LABEL).expect("a setup over the decider's store");
    for (setup, decider) in [&setup_first, &decider_first].into_iter().zip(&mut deciders) {
        assert_eq!(decider.admit(&a.art().bytes).expect("the decider admits S"), a.art().hash);
        for (f, l) in [(&fa, a), (&fb, b)] {
            decider
                .decide(f, Expected { label: LABEL, params: &[], state: State::Is(l.state()), role: morps_decider::RoleId(0) })
                .expect("the decider decides the child");
        }
        let got = prove_files(setup, [&fa, &fb], seed()).expect("the children reload from their files");
        assert!(got.proof() == want.proof(), "a setup over one store proves the chain's proof");
    }
    assert!(
        matches!(ProverSetup::<2>::checked(&a.art().bytes, &dir, b"another-label-of-another-length"), Err(LoadError::Missing(_))),
        "another label's layout is not S's"
    );
    // The children's `Aux` capacity is read off `S`'s unpack matrix: its file
    // with a byte of its body moved no longer holds the matrix `S` names.
    let unpack = art.tape.deferred[0];
    let holds = |bytes: &[u8]| {
        let bytes = morps_cart::AlignedBytes::from_slice(bytes);
        morps_cart::Artifact::parse(&bytes).is_ok_and(|c| (0..c.matrices.len() as u32).any(|i| c.matrix(i).is_ok_and(|m| m.content_hash() == unpack)))
    };
    let name = dir.0.iter().find(|(_, b)| holds(b)).map(|(n, _)| n.clone()).expect("the entry holds the unpack matrix's file");
    let mut tampered = dir.clone();
    let body = tampered.0[&name].len() - 1;
    edited(&mut tampered, &name, |b| b[body] ^= 1);
    let digest = |r| matches!(r, Err(LoadError::Cart { err: morps_cart::Error::DigestMismatch { .. }, .. }));
    assert!(
        digest(ProverSetup::<2>::checked(&a.art().bytes, &tampered, LABEL).map(drop)),
        "a validating setup over a tampered unpack matrix's file is refused"
    );
    assert!(digest(VerifierSetup::<2>::new(&a.art().bytes, &tampered, LABEL).map(drop)), "so is the verifier's");
}

/// **A parent's prover takes its children's deferred outputs from their
/// files and refuses a file without them** (`docs/proof-format.md` §3.8),
/// at `S` and `S₂`: each first proof's file is the file without them, then
/// their count and eleven elements; the production prover
/// (`prove_step_file`) proves over the files as written and refuses the
/// files cut at the siblings.
#[test]
fn a_parent_refuses_a_child_without_its_deferred_outputs() {
    fn at<const K: usize>(what: &str) {
        let found = keygen_cached::<K, Pads>();
        let setup = ProverSetup::<K>::from_key(&found, LABEL).expect("the setup");
        let shape = found.art.artifact().file_shape().expect("the file shape");
        let files = setup.firsts("deferred.first").map(|l| l.file().expect("the first proof writes"));
        let bare = files.each_ref().map(|f| {
            let (header, file) = ProofFile::parse(f, &shape).expect("the file parses");
            ProofFile { deferred: Vec::new(), ..file }.write(&header, &shape).expect("the bare file writes")
        });
        for (f, b) in files.iter().zip(&bare) {
            assert_eq!((f.len(), &f[..b.len()]), (b.len() + 4 + 11 * 16, &b[..]), "{what}: the file is the bare one and eleven outputs");
        }
        let step = morps_snark::recursion::app::Step::default();
        let seed = || morps_hash::prg::ProverSeed::pinned(0).child("deferred.parent", K as u64);
        let over = |fs: &[Vec<u8>; K]| setup.prove_step_file(fs.each_ref().map(|f| Some(&f[..])), &step, seed());
        over(&files).unwrap_or_else(|e| panic!("{what}: the parent proves: {e}"));
        assert!(matches!(over(&bare), Err(e) if e.to_string().contains("0 deferred outputs")), "{what}: a child without its deferred outputs is refused");
    }
    at::<1>("S");
    at::<2>("S₂");
}

/// **Keccak permutations a production proof computes** (reported, not
/// pinned): `prove_step_file` over two first proofs' files at `S` and
/// `S₂`, every permutation counted (`morps_hash::perm_count`) and charged
/// to the phase mark it falls after (`morps_core::probe`), the marks
/// summed by label: the children's reloads (`start`, `h.reload`), the
/// prover's randomness (`level.grid`, `pcs.commit.grid`), the commitment's
/// encoding and tree (`pcs.commit.encode`, `.merkle`), the opening's query
/// grind (`pcs.open.grind`), the level's own transcript in the rest. The
/// counter
/// is process-wide, so run it alone:
///
/// ```text
/// cargo test --release -p morps-snark --test fixed_point permutations_per_proof -- --ignored --nocapture
/// ```
#[test]
#[ignore = "measurement"]
fn permutations_per_proof() {
    static AT: std::sync::Mutex<Vec<(&'static str, u64)>> = std::sync::Mutex::new(Vec::new());
    fn count(label: &'static str) {
        AT.lock().expect("the marks").push((label, morps_hash::perm_count()));
    }
    fn at<const K: usize>(what: &str) {
        let found = keygen_cached::<K, Pads>();
        let setup = ProverSetup::<K>::from_key(&found, LABEL).expect("the setup");
        let files = setup.firsts("perms.first").map(|l| l.file().expect("the first proof writes"));
        let step = morps_snark::recursion::app::Step::default();
        AT.lock().expect("the marks").clear();
        count("start");
        setup
            .prove_step_file(files.each_ref().map(|f| Some(&f[..])), &step, morps_hash::prg::ProverSeed::pinned(0).child("perms", K as u64))
            .expect("the step proves");
        count("end");
        let marks = std::mem::take(&mut *AT.lock().expect("the marks"));
        let mut by: Vec<(&str, u64)> = Vec::new();
        for w in marks.windows(2).filter(|w| w[1].1 > w[0].1) {
            match by.iter_mut().find(|(p, _)| *p == w[0].0) {
                Some((_, n)) => *n += w[1].1 - w[0].1,
                None => by.push((w[0].0, w[1].1 - w[0].1)),
            }
        }
        let total = marks.last().expect("end").1 - marks[0].1;
        eprintln!("{what}: {total} permutations a proof: {by:?}");
    }
    assert!(morps_core::probe::install(count), "run alone: another test installed the probe");
    at::<1>("S");
    at::<2>("S₂");
}

/// `setup`'s step over the children's files `proofs` at the null state,
/// with no application's payloads.
fn prove_files<const K: usize>(setup: &ProverSetup<K>, proofs: [&[u8]; K], seed: morps_hash::prg::ProverSeed) -> Result<ChainProof<K>, cache::LoadError> {
    setup.prove_step_files(proofs.map(Some), &morps_snark::recursion::app::Step::default(), seed)
}

/// **A setup decoded from keygen's files proves what keygen's own objects
/// prove** (`docs/setup-phase.md` §3.6), at `S` and at `S₂`: a first proof
/// over fillers ([`keygen::assert_decoded_proves_as_keygen`]).
#[test]
fn a_setup_from_its_files_proves_as_keygens_objects() {
    let seed = || morps_hash::prg::ProverSeed::pinned(0).child("prover-key", 0);
    let none = || std::sync::Arc::new(morps_snark::wiring::padded::AppRows::default());
    keygen::assert_decoded_proves_as_keygen::<1>(LABEL, none(), |s| s.first(&Default::default(), seed()));
    keygen::assert_decoded_proves_as_keygen::<2>(LABEL, none(), |s| s.first(&Default::default(), seed()));
}

/// `files` with the file `name` edited by `edit`.
///
/// # Panics
///
/// If `files` holds no file `name`.
fn edited(files: &mut cache::Files, name: &str, edit: impl FnOnce(&mut Vec<u8>)) {
    let mut bytes = files.0.get(name).expect("the file").to_vec();
    edit(&mut bytes);
    files.insert(name.to_string(), &bytes);
}

/// `f`, a prover key under [`LABEL`], with its payload edited by `edit` and
/// its digest made the edited payload's.
fn resigned(f: &mut Vec<u8>, edit: impl FnOnce(&mut Vec<u8>)) {
    let at = 8 + 32 + 4 + LABEL.len();
    let mut payload = f.split_off(at + 8);
    edit(&mut payload);
    f.truncate(at);
    f.extend(morps_snark::recursion::prover_key::checksum(&payload));
    f.extend(payload);
}

/// **A refused prover key is a named error, never a derivation**
/// (`docs/setup-phase.md` §3.6): `S`'s prover key edited, one refusal a
/// case, by the validating setup (`ProverSetup::checked`).
#[test]
fn a_refused_prover_key_is_a_named_error() {
    use morps_snark::recursion::prover_key::{KeyRefusal, name};
    let key = keygen_cached::<1, Pads>();
    type Edit = fn(&mut Vec<u8>);
    let cases: [(&str, Edit, KeyRefusal); 6] = [
        ("another format version", |f| f[7] ^= 1, KeyRefusal::Format),
        ("another S", |f| f[8] ^= 1, KeyRefusal::Artifact),
        ("another label", |f| f[8 + 32 + 4] ^= 1, KeyRefusal::Label),
        ("a payload byte moved", |f| *f.last_mut().expect("a payload") ^= 1, KeyRefusal::Digest),
        ("a payload cut short", |f| resigned(f, |p| p.truncate(p.len() - 1)), KeyRefusal::Payload),
        ("a byte after the payload", |f| resigned(f, |p| p.push(0)), KeyRefusal::Payload),
        // The filler's eleven deferred outputs, the payload's end.
    ];
    for (what, edit, want) in cases {
        let mut carts = key.carts.clone();
        edited(&mut carts, &name(&key.art.hash, LABEL), edit);
        let got = ProverSetup::<1>::checked(&key.art.bytes, &carts, LABEL).err();
        assert_eq!(got, Some(cache::LoadError::ProverKey(want)), "{what}");
    }
    // A CART file the key vouches for, one byte moved: refused by its
    // digest, before the key's record of it is read.
    let mut carts = key.carts.clone();
    let cart = carts.0.keys().find(|n| n.ends_with(".cart")).expect("a CART file").clone();
    edited(&mut carts, &cart, |b| *b.last_mut().expect("a byte") ^= 1);
    let got = ProverSetup::<1>::checked(&key.art.bytes, &carts, LABEL).err();
    assert!(matches!(got, Some(cache::LoadError::Cart { err: morps_cart::Error::DigestMismatch { .. }, .. })), "a CART file edited: {got:?}");
    // A key whose record of a CART file is not the file's: its checksum.
    let mut carts = key.carts.clone();
    edited(&mut carts, &name(&key.art.hash, LABEL), |f| {
        resigned(f, |p| {
            // The first record's checksum, after the list's count, the name's
            // length and bytes, and the length (`prover_key::HeldCart`).
            let n = u32::from_le_bytes(p[4..8].try_into().expect("four bytes")) as usize;
            p[8 + n + 4] ^= 1;
        })
    });
    let got = ProverSetup::<1>::checked(&key.art.bytes, &carts, LABEL).err();
    assert_eq!(got, Some(cache::LoadError::ProverKey(KeyRefusal::Cart)), "a key's record of a CART file edited");
    // The key holds no level shape: a setup builds it from `S`, and
    // the key directory's check holds it to the derivation. One built other
    // than the derived one is refused by that check, by name.
    let setup = ProverSetup::<1>::checked(&key.art.bytes, &key.carts, LABEL).expect("the setup");
    setup.records().expect("the built shape is the derived one");
    let edited = setup.with_level(|l| l.eval_slot += 1);
    assert_eq!(edited.records().err(), Some(cache::LoadError::LevelShape), "a level shape built other than the derived one");
}

/// **The key directory's check holds the SC file's `V` and `R` to `S`'s
/// pass, and refuses `S` with a mark dropped**: a setup whose `V`
/// has one coefficient moved is refused by name, and one over `S` decoded
/// with its last mark dropped is refused by the pass. Each passes the
/// checks before it.
#[test]
fn the_key_check_holds_the_sc_rows_to_s() {
    use morps_snark::recursion::consumer::ScMatrices;
    let key = keygen_cached::<1, Pads>();
    let setup = || ProverSetup::<1>::checked(&key.art.bytes, &key.carts, LABEL).expect("the setup");
    setup().records().expect("V and R are S's rows");
    let moved = setup().with_sc(|m| {
        let mut entries: Vec<(u64, u64, F128)> = m.views.entries().map(|(r, c, v)| (r as u64, c as u64, v)).collect();
        entries[0].2 += F128::ONE;
        let views = morps_snark::wiring::padded::Views::from_entries(m.views.nu_view, m.views.nu_cells, entries).expect("V, one coefficient moved");
        ScMatrices { views: std::sync::Arc::new(views), middle: m.middle.clone(), rest: m.rest.clone(), digests: m.digests }
    });
    assert_eq!(moved.records().err(), Some(cache::LoadError::ScRows), "V with one coefficient moved");
    let mut art = morps_artifact::artifact::Artifact::<morps_artifact::mode::Pads>::decode(&key.art.bytes).expect("S decodes");
    art.tape.marks.pop();
    let got = setup().with_artifact(art).records().err();
    assert!(matches!(&got, Some(cache::LoadError::Setup(e)) if e.contains("marks are wrong")), "S with a mark dropped: {got:?}");
}

/// **A setup builds at the shape `S` states, and refuses another**
/// (`docs/setup-phase.md` §3.1): `S`'s and `S₂`'s keygen entries with their
/// geometry record moved — one `L`-row fewer, one `P`-row fewer, the row box
/// doubled — are refused with a typed error, not a panic: by the prover's validating
/// setup for want of that `S`'s prover key, and by the verifier's because
/// the geometry no longer builds the PCS the tape opens (`Rule::Setup`), or,
/// a row box's virtual rows moving no opening number, rebuilds a
/// configuration that does not declare `S`'s table (`LoadError::Setup`). No
/// setup searches a shape: the geometry and the tape are the shape.
#[test]
fn a_setup_at_another_shape_is_refused() {
    refused_at_another_shape(&keygen_cached::<1, Pads>());
    refused_at_another_shape(&keygen_cached::<2, Pads>());
}

fn refused_at_another_shape<const K: usize>(key: &Key<K>) {
    use morps_snark::recursion::setup::VerifierSetup;
    // The geometry record follows the tape part, the groups (`S`'s one:
    // its count and four words), the application
    // (`morps_artifact::artifact::Application`) and the walk's
    // facts (`morps_artifact::artifact::WalkFacts`), one `u32` a
    // field (`morps_artifact::artifact::Geometry`): fields 0, 1 and 2, the
    // P-rows, the L-rows and the row box's log. No verifier reads them; the
    // setup builds S's PCS from them and the tape's numbers, and refuses one
    // that is not the tape's.
    let (_, tape_end) = morps_core::artifact::decode_tape(&key.art.bytes).expect("S's tape part");
    let n_block = u32::from_le_bytes(key.art.bytes[tape_end + 36..tape_end + 40].try_into().expect("four bytes")) as usize;
    let end = tape_end + 24 + 4 * n_block;
    let tampers: [(&str, &[(usize, i64)]); 3] = [("one L-row fewer", &[(1, -1)]), ("one P-row fewer", &[(0, -1)]), ("the row box doubled", &[(2, 1)])];
    for (what, moves) in tampers {
        let mut bytes = key.art.bytes.clone();
        for &(field, delta) in moves {
            let at = end + 16 + 4 * field;
            let v = i64::from(u32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes"))) + delta;
            bytes[at..at + 4].copy_from_slice(&u32::try_from(v).expect("a u32").to_le_bytes());
        }
        let p = ProverSetup::<K>::checked(&bytes, &key.carts, LABEL).err().unwrap_or_else(|| panic!("K = {K}, {what}: a prover's setup built"));
        let v = VerifierSetup::<K>::new(&bytes, &key.carts, LABEL).err().unwrap_or_else(|| panic!("K = {K}, {what}: a verifier's setup built"));
        eprintln!("K = {K}, {what}: prover's setup refused ({p}); verifier's ({v})");
        // Another `S` has no prover key here; the verifier's setup, which
        // derives, reaches the shape's check.
        assert!(matches!(p, cache::LoadError::Missing(_)), "K = {K}, {what}: the prover refused for its key, not {p:?}");
        let setups = matches!(&v, cache::LoadError::Artifact(a) if a.rule == morps_artifact::artifact::Rule::Setup) || matches!(v, cache::LoadError::Setup(_));
        assert!(setups, "K = {K}, {what}: refused as the setup's, not {v:?}");
    }
}

/// **`S` records its walk's facts** (`docs/verifier-artifact-format.md`
/// §10.6): the capacity its artifact states is the one its case commits the
/// children's `Aux` at, at `S` and at `S₂`.
#[test]
fn s_records_the_capacity_its_case_commits_at() {
    fn check<const K: usize>(l: &ChainProof<K>) {
        assert_eq!(l.art().artifact().groups.last().map(|g| g.capacity as usize), Some(l.case().case.aux.capacity()), "K = {K}");
    }
    check(&chain().proof);
    check(&chain2().proofs[1][0]);
}

/// **The finder's case at `S` is the one `S` records**: the case search
/// ([`find_case_over`](morps_snark::recursion::finder::find_case_over)),
/// over a level of `S`'s and of `S₂`'s chain at its capacity, finds the PCS
/// `S` records. The setups take that record and search nothing; this is the
/// one place outside keygen the search runs, so a cached `S` of an older
/// search is caught here.
#[test]
fn the_finders_case_at_s_is_the_one_s_records() {
    use morps_snark::recursion::finder::find_case_over;
    fn check<const K: usize>(l: &ChainProof<K>) {
        let found = find_case_over::<K, Pads>(l.workload(), l.case().case.aux.capacity()).unwrap_or_else(|e| panic!("K = {K}: {e}"));
        assert_eq!(
            found.case.pcs,
            morps_pcs::geometry::PcsShape::of_artifact(&l.art().artifact()).expect("S's shape"),
            "K = {K}: the finder's PCS is not the one S states"
        );
        assert_eq!(found.case.pcs, l.case().case.pcs, "K = {K}: the level's case is not at S's PCS");
    }
    check(&chain().proof);
    check(&chain2().proofs[1][0]);
    // The proof over the deployed proof, whose child is under another
    // artifact, is made at a shape stated beside it ([`over_deployed`]); it
    // is the one the finder finds there.
    let child = first(LABEL, &[0u8; 32]);
    let (w, capacity) = over_deployed_workload(&child, &[0u8; 32]);
    let found = find_case_over::<1, Pads>(&w, capacity).unwrap_or_else(|e| panic!("over the deployed proof: {e}"));
    assert_eq!(found.case.pcs, over_deployed_shape(), "the finder's PCS over the deployed proof is not the stated one");
}

/// **`S`'s and `S₂`'s setups read `V`, `R` and `level.system` from their
/// files, and they are the writers'** (`docs/setup-phase.md` §3.1): a
/// level's SC consumer's matrices against a fresh extraction of its
/// children's verifier. A setup without the SC file is refused; one with it
/// corrupted, or with a file holding the declared bit form over the wrong
/// field form, is refused by name.
#[test]
fn the_setups_copy_of_the_sc_file_is_the_extraction() {
    use morps_snark::recursion::setup::ProverSetup;
    let check = |sc: &morps_snark::recursion::consumer::ScConsumer, c: &morps_snark::recursion::honest::Child, seed| {
        let [v, r] = child_views(c, &sc.sc.shape.rest);
        sc_file::agrees(&sc.mats, &v, &r, seed)
    };
    let proof = &chain().proof;
    check(proof.case().sc(), &proof.workload().children[0], 0x5C31);
    let Chain2 { proofs, .. } = chain2();
    let [a, _] = &proofs[0];
    check(a.case().sc(), &a.workload().children[0], 0x5C32);

    let dir = cache::kept(&keygen_cached::<2, Pads>());
    let holds_sc = |bytes: &[u8]| {
        let bytes = morps_cart::AlignedBytes::from_slice(bytes);
        // The entry holds the artifact too, which is no CART file.
        morps_cart::Artifact::parse(&bytes).is_ok_and(|a| a.matrix_by_name(morps_snark::recursion::cart::SC_VIEWS).is_some())
    };
    let name = dir.0.iter().filter(|(n, _)| n.ends_with(".cart")).find(|(_, b)| holds_sc(b)).map(|(n, _)| n.clone()).expect("the entry holds the SC file");
    let mut without = dir.clone();
    without.0.remove(&name);
    // A setup derives nothing: without the SC file it is refused (`docs/setup-phase.md` §3.1).
    for missing in [ProverSetup::<2>::new(&a.art().bytes, &without, LABEL).map(drop), ProverSetup::<2>::checked(&a.art().bytes, &without, LABEL).map(drop)] {
        assert!(matches!(missing, Err(cache::LoadError::Missing(_))), "no SC file: {missing:?}");
    }
    let mut corrupt = dir.clone();
    edited(&mut corrupt, &name, |b| b[0] ^= 1);
    assert!(
        matches!(ProverSetup::<2>::checked(&a.art().bytes, &corrupt, LABEL), Err(cache::LoadError::Cart { err: morps_cart::Error::DigestMismatch { .. }, .. })),
        "a corrupted SC file is not its digest's"
    );

    // A file that parses and resolves the artifact's declared `V` and `R`,
    // ordered ahead of the real one: its field form is what `views_in` reads.
    let (mats, deferred) = (&a.case().sc().mats, a.art().artifact().tape.deferred.clone());
    let (nu_view, nu_cells) = (mats.views.nu_view as u32, mats.views.nu_cells as u32);
    // The real `V`'s entries, so the forged file's `Frob` hashes as declared
    // (a bit form's digest is its child's).
    let real = morps_cart::AlignedBytes::from_slice(&dir.0[&name]);
    let real = morps_cart::Artifact::parse(&real).expect("the SC file");
    let mut by_row: Vec<Vec<(u32, morps_core::F128)>> = vec![Vec::new(); 4usize << nu_view];
    real.matrix_named(morps_snark::recursion::cart::SC_VIEWS).expect("V").walk_local(|r, c, v| by_row[r as usize].push((c as u32, v))).expect("V's entries");
    // And the real `R`'s, so the file holds the declared `R` too: a level's SC
    // file is the one holding both.
    let mut rest_rows: Vec<Vec<(u32, morps_core::F128)>> = vec![Vec::new(); 4usize << nu_view];
    real.matrix_named(morps_snark::recursion::cart::SC_REST).expect("R").walk_local(|r, c, v| rest_rows[r as usize].push((c as u32, v))).expect("R's entries");
    let forged_file = |field: Option<(u32, u32)>| {
        use morps_cart::Builder;
        use morps_snark::recursion::cart::{SC_VIEWS, SC_VIEWS_BITS};
        let mut c = Builder::new();
        let rows = c.space("views", &[("row", nu_view), ("view", 2)]).expect("space");
        let slots = c.space("views.slots", &[("slot", 7), ("cell", nu_cells)]).expect("space");
        let child = c.csr(nu_view + 2, &by_row);
        let bits = c.frob(child);
        c.matrix(SC_VIEWS_BITS, rows, slots, &[], bits).expect("the bit form");
        if let Some((view, cells)) = field {
            let r = c.space("forged", &[("row", nu_view), ("view", view)]).expect("space");
            let k = c.space("forged.powers", &[("power", 7), ("cell", cells)]).expect("space");
            let empty = c.csr(nu_view + view, &[]);
            c.matrix(SC_VIEWS, r, k, &[], empty).expect("the field form");
        }
        // The real `R`, so a reader reads both views before it checks the bit
        // forms (`cart::bit_forms_in`).
        let r = c.space("rest", &[("row", nu_view), ("view", 2)]).expect("space");
        let k = c.space("rest.powers", &[("power", 7), ("elem", mats.rest.nu_cells as u32)]).expect("space");
        let rest = c.csr(nu_view + 2, &rest_rows);
        c.matrix(morps_snark::recursion::cart::SC_REST, r, k, &[], rest).expect("R");
        let bits = c.frob(rest);
        c.matrix(morps_snark::recursion::cart::SC_REST_BITS, r, k, &[], bits).expect("R's bit form");
        let bytes = c.build();
        assert_eq!(
            morps_cart::content_hash_of(&bytes, SC_VIEWS_BITS).expect("the bit form's hash"),
            deferred[morps_snark::recursion::lower::Matrices::system(0, 1).views],
            "the declared V resolves"
        );
        assert_eq!(
            morps_cart::content_hash_of(&bytes, morps_snark::recursion::cart::SC_REST_BITS).expect("R's bit form's hash"),
            deferred[morps_snark::recursion::lower::Matrices::system(0, 1).rest],
            "the declared R resolves"
        );
        bytes
    };
    let forged = |field: Option<(u32, u32)>| {
        let mut store = dir.clone();
        store.insert("0-forged.cart".into(), &forged_file(field));
        morps_snark::recursion::setup::VerifierSetup::<2>::new(&a.art().bytes, &store, LABEL).err().expect("refused")
    };
    let sc_file = |e: cache::LoadError| match e {
        cache::LoadError::ScFile(e) => e,
        e => panic!("not refused as the SC file: {e}"),
    };
    use morps_snark::system::SystemFileError as E;
    assert!(matches!(sc_file(forged(None)), E::Cart(morps_cart::Error::NoMatrix(_))), "no field form");
    let says = |e: E, what: &str| assert!(matches!(&e, E::Shape(s) if s.contains(what)), "{e}");
    says(sc_file(forged(Some((1, nu_cells)))), "not of");
    says(sc_file(forged(Some((2, nu_cells + 1)))), "not of");
    says(sc_file(forged(Some((2, nu_cells)))), "expansion");

    // The trusting prover's setup reads `V` and `R` from the SC file by the
    // same reader, its hashes the key's and its bit forms unchecked
    // (`docs/setup-phase.md` §3.2): a file the key vouches for that is not of
    // `V`'s dimensions is refused as the SC file, not a panic. The key says
    // its `R` is the declared one, which the store then finds in it; the
    // validating setup refuses the file, which is not its name's digest.
    let file = forged_file(Some((1, nu_cells)));
    let parsed = morps_cart::AlignedBytes::from_slice(&file);
    let parsed = morps_cart::Artifact::parse(&parsed).expect("parses");
    let mut hashes = morps_cart::canon::content_hashes(&parsed).expect("hashes");
    let r_bits = parsed.matrix_by_name(morps_snark::recursion::cart::SC_REST_BITS).expect("R's bit form");
    hashes[r_bits as usize] = deferred[morps_snark::recursion::lower::Matrices::system(0, 1).rest];
    let mut vouched = dir.clone();
    let pk = morps_snark::recursion::prover_key::name(&a.art().hash, LABEL);
    edited(&mut vouched, &pk, |f| resigned(f, |p| held_as(p, &name, &file, &hashes)));
    vouched.insert(name.clone(), &file);
    says(sc_file(ProverSetup::<2>::new(&a.art().bytes, &vouched, LABEL).err().expect("refused")), "not of");
    let validated = ProverSetup::<2>::checked(&a.art().bytes, &vouched, LABEL).err();
    assert!(
        matches!(validated, Some(cache::LoadError::Cart { err: morps_cart::Error::DigestMismatch { .. }, .. })),
        "the file is not its name's digest: {validated:?}"
    );
}

/// `payload`, a prover key's, its CART file `name` recorded as `file` of
/// content hashes `hashes` (`prover_key::HeldCart`: the payload's first
/// list, each a name, a length, a checksum and the hashes).
fn held_as(payload: &mut Vec<u8>, name: &str, file: &[u8], hashes: &[[u8; 32]]) {
    let u32_at = |p: &[u8], at: usize| u32::from_le_bytes(p[at..at + 4].try_into().expect("four bytes")) as usize;
    let mut at = 4;
    for _ in 0..u32_at(payload, 0) {
        let n = u32_at(payload, at);
        let end = at + 4 + n + 12;
        let end = end + 4 + 32 * u32_at(payload, end);
        if &payload[at + 4..at + 4 + n] == name.as_bytes() {
            let mut held = payload[at..at + 4 + n].to_vec();
            held.extend((file.len() as u32).to_le_bytes());
            held.extend(morps_snark::recursion::prover_key::checksum(file));
            held.extend((hashes.len() as u32).to_le_bytes());
            hashes.iter().for_each(|h| held.extend(h));
            payload.splice(at..end, held);
            return;
        }
        at = end;
    }
    panic!("the key records no {name}");
}

/// A workload child's `V` and `R` under [`LABEL`], over a parent's `R`
/// columns `rest`, no application ([`morps_snark::recursion::honest::views`]).
fn child_views(c: &morps_snark::recursion::honest::Child, rest: &morps_snark::wiring::padded::RestShape) -> [morps_snark::wiring::padded::Views; 2] {
    morps_snark::recursion::honest::views(&c.artifact, &c.plan, rest, &AppRows::default()).expect("V and R")
}

/// **A parent refuses a tampered child file, and never panics**
/// (`AGENTS.md` §6, §8): `S₂`'s first proof as a proof file swept by the
/// tamper
/// harness ([`morps_pcs::testing::tamper::file_sweep`], sampled: each
/// header, stream and trailer group's first, last and seeded others, and
/// the cuts and extensions), each tampered file handed to
/// [`ProverSetup::prove_files`] beside the honest other first proof. The
/// verdict is the
/// whole one: `prove_files` refuses, or the decider refuses the parent it
/// proves (its prover in a dishonest scope, as it is over a false child).
#[test]
fn s2_a_tampered_child_file_is_refused() {
    use morps_core::testing::tamper::Plan;
    let Chain2 { proofs, .. } = chain2();
    let ([a, b], l2) = (&proofs[0], &proofs[1][0]);
    let dir = cache::kept(&keygen_cached::<2, Pads>());
    let setup = ProverSetup::<2>::new(&a.art().bytes, &dir, LABEL).expect("the setup builds from S₂");
    let art = a.art().artifact();
    let shape = art.file_shape().expect("S₂'s file shape");
    let file = |l: &ChainProof<2>| {
        let header = morps_artifact::file::Header { artifact: l.art().hash, public: l.child().public.clone(), label: LABEL.to_vec() };
        l.child().proof().write(&header, &shape).expect("the proof writes")
    };
    let (fa, fb) = (file(a), file(b));
    let mut decider = Decider::new(store_for(&a.child().files), morps_snark::recursion::leaf_table());
    decider.admit(&a.art().bytes).expect("the decider admits S₂");
    let expected = Expected { label: LABEL, params: &[], state: State::Is(l2.state()), role: morps_decider::RoleId(0) };
    let parent = |child: &[u8]| -> Result<(), String> {
        let seed = morps_hash::prg::ProverSeed::pinned(0).child("s2_tampered_child", 0);
        let proof = morps_core::honesty::dishonest(|| prove_files(&setup, [child, &fb], seed)).map_err(|e| e.to_string())?;
        decider.decide(&file(&proof), expected).map(drop).map_err(|e| format!("{e:?}"))
    };
    let loc = morps_pcs::testing::tamper::schedule_locator(&shape);
    morps_pcs::testing::tamper::file_sweep(
        "S₂'s first proof through a parent",
        &fa,
        &shape,
        &loc,
        Plan::Sample { random: 2, seed: 0xC41D },
        morps_pcs::testing::tamper::Judge::Parent,
        parent,
    )
    .assert_sound();
}

/// **A chain starts over fillers, with no proof of another shape**
/// (`docs/setup-phase.md` §3.3, `docs/recursion.md` §8): `S₂`'s setup from
/// `S₂` alone makes a filler — its own prover over an arbitrary witness of
/// `S₂`'s shape — which the native verifier refuses; the first proof over
/// two fillers verifies, is `S₂`'s, and the decider decides it at depth 0;
/// and the proof over it verifies.
#[test]
fn s2_a_first_proof_over_fillers_verifies() {
    use morps_snark::recursion::setup::ProverSetup;
    let Chain2 { key, proofs, .. } = chain2();
    let [a, _] = &proofs[0];
    let dir = cache::kept(&keygen_cached::<2, Pads>());
    let setup = ProverSetup::<2>::new(&a.art().bytes, &dir, LABEL).expect("the setup builds from S");
    let seed = |k| morps_hash::prg::ProverSeed::pinned(0).child("s2_first_over_fillers", k);
    let first = setup.first(&Default::default(), seed(1));
    first.verify().unwrap_or_else(|e| panic!("the first proof over fillers: {e}"));
    assert_eq!(family_key(first.art().hash), *key, "the first proof is S₂'s");
    decide(&first, &[first.art().bytes.clone()], 1);
    let second = setup.prove([first.child().clone(), first.child().clone()], &Default::default(), seed(2));
    second.verify().unwrap_or_else(|e| panic!("the proof over the first: {e}"));
}

/// **A verifier's setup from `S₂` alone verifies the chain as the decider
/// does** (`docs/setup-phase.md` §3.4): one setup, built from `S₂` and its
/// CART files (its admission the artifact's decode), verifies every proof of
/// the arity-two chain from its file's bytes — and hands on the accumulator
/// its prover derived — where the decider decides the same bytes; a proof
/// with a stream byte moved is refused by both, at the grind: the move
/// shifts every later challenge, and the level's relations are decided
/// after the opening, whose first check on a squeeze is the grind's zero
/// bits (`pcs grind`); a header at another depth, or the proof keyed
/// otherwise, is refused by the native verifier.
#[test]
fn s2_a_verifier_setup_verifies_what_the_decider_decides() {
    use morps_snark::recursion::setup::VerifierSetup;
    let Chain2 { key, proofs, other, .. } = chain2();
    let first = &proofs[0][0];
    let carts = cache::carts(&first.child().files).expect("S₂'s files");
    let t0 = std::time::Instant::now();
    let setup = VerifierSetup::<2>::new(&first.art().bytes, &carts, LABEL).expect("the verifier's setup builds from S₂");
    eprintln!("S₂'s verifier setup: {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    assert_eq!(setup.key(), *key, "the setup's key is S₂'s family's");
    let art = first.art().artifact();
    let shape = art.file_shape().expect("S₂'s file shape");
    let header = |l: &ChainProof<2>| morps_artifact::file::Header { artifact: l.art().hash, public: l.child().public.clone(), label: LABEL.to_vec() };
    let file = |l: &ChainProof<2>| l.child().proof().write(&header(l), &shape).expect("the proof writes");
    let mut decider = Decider::new(store_for(&first.child().files), morps_snark::recursion::leaf_table());
    assert_eq!(decider.admit(&first.art().bytes).expect("the decider admits S₂"), first.art().hash);
    for (i, l) in proofs.iter().flatten().enumerate() {
        let bytes = file(l);
        let t0 = std::time::Instant::now();
        let acc = setup.verify(&bytes, &l.state()).unwrap_or_else(|e| panic!("proof {i}: {e}"));
        let native = t0.elapsed();
        let same = acc.owed == l.acc().owed
            && acc.claims.len() == l.acc().claims.len()
            && acc.claims.iter().zip(&l.acc().claims).all(|(a, b)| (a.value, a.at.rows(), a.at.cols()) == (b.value, b.at.rows(), b.at.cols()));
        assert!(same, "proof {i}: the native verifier hands on its prover's accumulator");
        let expected = Expected { label: LABEL, params: &[], state: State::Is(l.state()), role: morps_decider::RoleId(0) };
        decider.decide(&bytes, expected).unwrap_or_else(|e| panic!("proof {i}: the decider: {e:?}"));
        if i == 0 {
            eprintln!("a proof of S₂ verified natively in {:.1} ms", native.as_secs_f64() * 1e3);
            let mut moved = bytes.clone();
            // A message two thousand elements in, past the header.
            moved[header(l).byte_len() + 16 * 2000] ^= 1;
            assert!(rejected_at(setup.verify(&moved, &l.state()), "pcs grind"), "a moved byte: the native verifier refuses");
            assert!(rejected_at(decider.decide(&moved, expected), "pcs grind"), "a moved byte: the decider refuses");
            assert!(matches!(setup.verify(&bytes, &[1; 32]), Err(LoadError::Header(_))), "another state is refused");
        }
    }
    assert!(matches!(setup.verify(&file(other), &other.state()), Err(LoadError::Header(_))), "a proof keyed otherwise is refused");
}

/// **Each child's joined owed claim moved is refused**, at `S₂`'s proof at
/// depth 3
/// ([`joined_tampers`] at arity two).
#[test]
fn s2_joined_owed_claims_moved_are_refused() {
    let Chain2 { key, proofs, .. } = chain2();
    let l = &proofs[3][0];
    joined_tampers(l, &public_item(key, &[], &l.state()));
}

/// **Children of unrelated histories verify, foreign ones are refused,
/// each child alone** (`docs/recursion.md` §10.5): nothing relates one
/// child's place in its tree to its sibling's, so a proof over a first
/// proof and a later one verifies in either order; a proof over a first
/// proof and a first proof keyed otherwise — the foreign one first, then
/// second — supplies the foreign child a key it did not absorb. The proof's
/// own verifier refuses each ([`refused_by_its_verifier`]); not the
/// workload.
#[test]
fn s2_children_of_unrelated_histories_verify_and_foreign_ones_do_not() {
    let Chain2 { key, proofs, other, .. } = chain2();
    let refused = |what: &str, run: &dyn Fn() -> ChainProof<2>| refused_by_its_verifier(what, run);
    let (l1, l2) = (&proofs[0][0], &proofs[1][0]);
    for children in [[child_again(l1), child_again(l2)], [child_again(l2), child_again(l1)]] {
        let mixed = proof_in_verified(workload_over(children, LABEL, key, NULL_STATE), l2, F128::ONE);
        mixed.verify().unwrap_or_else(|e| panic!("a proof over children of unrelated histories: {e}"));
    }
    for (what, children) in [
        ("a proof over a first proof keyed otherwise and one not", [child_again(other), child_again(l1)]),
        ("a proof over a first proof and one keyed otherwise", [child_again(l1), child_again(other)]),
    ] {
        refused(what, &|| proof_in_verified(workload_over(children.clone(), LABEL, key, NULL_STATE), l1, F128::ONE));
    }
}

/// **A joined owed claim moved is refused**, for every host that joins
/// one past the level's own folds — `R` on the SC consumer's rounds, the
/// unpack matrix and `V` on their hosts and the lincheck
/// (`docs/recursion.md` §4.3):
///
/// - **its point**: a verifier whose SC consumer reads one coordinate of
///   the claim off another point cell. Nothing but the join reads an owed
///   claim's point — the child's gates read the cells, and the zero rows
///   tie each cell to its challenge — so only the join can refuse it;
/// - **its value**: the claim's `Z` cell committed off the child's value,
///   which the child's arithmetic reads too
///   (`docs/recursion.md` §3.2);
/// - **its value, to the join alone**: a verifier that swaps the claim
///   with another claim of as many coordinates, joined elsewhere — each
///   then claims its object at its own point is the other's value.
///
/// And once, **a point cell committed off the child's challenge**: the
/// child's zero row `cell − Ch_e` does not hold, so `Sc`'s zerocheck
/// refuses it.
///
/// **At arity `K`** (`docs/recursion.md` §10.3) every
/// tamper of a child's witness — a committed value, a point cell, `U`,
/// `ξ` — runs once a child, that child's cells moved and the others'
/// honest; the verifier's edits (a point read off another cell, two claims
/// swapped) are the shape's, every child's at once, and run once.
fn joined_tampers<const K: usize>(proof: &ChainProof<K>, public: &[u8]) {
    use morps_core::channel::Prover;
    use morps_snark::recursion::consumer::{Consumer, ScWitness};
    use morps_snark::recursion::selector::RegionStatement;
    use morps_snark::wiring::padded::Coord;
    use morps_snark::wiring::padded::{Block, Col};
    let tape = proof.tape();
    let shape = proof.compiled_shape();
    with_proof_parts(proof.workload(), proof.case(), |pt| {
        let c = pt.c;
        let children = &proof.workload().children;
        // **The level proved again over child `at`'s witness moved at one
        // cell**, the others' as they are: what the prover commits is the
        // children's, so a committed cell off a child's value is a prover
        // that lies about that child.
        let refused_moved_by = |at: usize, col: Col, by: F128| -> bool {
            let mut z = children[at].z().to_vec();
            z[children[at].plan.widths.at(col) as usize] += by;
            let sc: Vec<ScWitness<'_>> =
                children.iter().enumerate().map(|(i, ch)| ScWitness { widths: &ch.plan.widths, z: if i == at { &z } else { ch.z() } }).collect();
            let witness = morps_snark::recursion::proof::ProofWitness { inputs: &c.inputs, dense: &c.dense, aux: &c.aux, sc: &sc };
            let mut p = Prover::keyed(Keyed::new(LABEL, public), morps_core::sym::Plain);
            let proved = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                morps_core::honesty::dishonest(|| {
                    morps_snark::recursion::proof::prove_proof::<Pads>(
                        &c.pcs,
                        &pt.d,
                        shape,
                        pt.fold,
                        &witness,
                        morps_hash::prg::ProverSeed::pinned(0x7A3E),
                        &mut p,
                    )
                })
            }));
            match proved {
                Ok(Ok((_, file))) => matches!(
                    morps_snark::recursion::proof::verify_proof::<Pads>(&c.pcs, &pt.d, shape, (tape, &proof.workload().key), Keyed::new(LABEL, public), &file),
                    Err(morps_core::VerifyError::Reject { .. })
                ),
                Ok(Err(e)) => panic!("the prover over child {at}'s {col:?} moved stopped: {e}"),
                Err(_) => panic!("the prover over child {at}'s {col:?} moved panicked"),
            }
        };
        let refused_moved = |at: usize, col: Col| refused_moved_by(at, col, F128::ONE);
        let verify = |consumers: &[Consumer], file: &morps_artifact::file::ProofFile| {
            let check = RegionStatement { consumers, ..*pt.d.check };
            let d = morps_snark::recursion::proof::Deployed { check: &check, ..pt.d };
            // The edited statement is another verifier, whose artifact is
            // the compiled tape of the shape it derives.
            d.derived::<Pads>(&c.pcs).map(|d| d.shape).map_err(morps_core::VerifyError::Setup).and_then(|shape| {
                let tape = compiled_of(&d, &c.pcs, &shape);
                morps_snark::recursion::proof::verify_proof::<Pads>(&c.pcs, &d, &shape, (&tape, &proof.workload().key), Keyed::new(LABEL, public), file)
            })
        };
        assert!(verify(pt.d.check.consumers, proof.proof()).is_ok(), "the honest level verifies");
        let (hosts, names): (Vec<_>, Vec<String>) = pt.d.check.routes().expect("the level's routes").into_iter().map(|r| (r.call, r.name.to_string())).unzip();
        let sc_at = pt.d.check.consumers.iter().position(|x| matches!(x, Consumer::Sc(_))).expect("an SC consumer");
        let shape = &c.sc().sc.shape;
        let owed_of = |h: usize| shape.owed.iter().position(|o| o.call == hosts[h]);
        let with_owed = |edit: &dyn Fn(&mut Vec<morps_snark::recursion::sc::Owed>)| {
            let mut consumers = pt.d.check.consumers.to_vec();
            let Consumer::Sc(sc) = &mut consumers[sc_at] else { unreachable!() };
            edit(&mut sc.groups[0].sc.shape.owed);
            consumers
        };
        let first_point = shape.plan.widths.p.point(0);
        for (at, child) in children.iter().enumerate() {
            assert!(refused_moved(at, Col::new(Block::P, first_point)), "child {at}: a point cell committed off the child's challenge");
            // **`U` off `ũ(ξ)`** (`docs/recursion.md` §3.5): the
            // committed `U` moved by one, and by `eq(ξ_c, c)` — the `U` of a row
            // moved at one element, a witness column's and the last mask
            // cell's, which the transcript does not hold; and `ξ`'s top
            // coordinate committed off the child's challenge.
            use morps_snark::recursion::sc::Scalar;
            let cell = |j: u32| Col::new(Block::P, first_point + j);
            let u = Col::new(Block::P, shape.plan.widths.p.scalar(shape.p.iter().position(|s| *s == Scalar::RowMle).expect("U") as u32));
            let nc = shape.row.nu_c;
            let xi: Vec<F128> = shape.plan.cell[shape.plan.cell.len() - nc..].iter().map(|&j| child.z()[child.plan.widths.at(cell(j)) as usize]).collect();
            let eq_xi = morps_field::eq_table(&xi);
            let last = shape.row.pieces.last().expect("a live column");
            for (by, what) in [
                (F128::ONE, "U moved by one"),
                (eq_xi[shape.row.pieces[0].col as usize + 1], "U of the row moved at a witness element"),
                (eq_xi[(last.col + last.len - 1) as usize], "U of the row moved at its last mask cell"),
            ] {
                assert!(refused_moved_by(at, u, by), "child {at}: {what}");
            }
            assert!(refused_moved(at, cell(*shape.plan.cell.last().expect("ξ"))), "child {at}: ξ's top coordinate committed off the child's challenge");
        }
        let mut tampered = 0;
        for (h, name) in names.iter().enumerate().skip(3) {
            let k = owed_of(h).unwrap_or_else(|| panic!("no owed claim joins {name}"));
            // Its point: one coordinate read off the next point cell.
            let i = shape.owed[k].point.iter().position(|x| matches!(x, Coord::Cell(_))).expect("a point cell");
            let moved = with_owed(&|o| {
                let Coord::Cell(j) = o[k].point[i] else { unreachable!() };
                o[k].point[i] = Coord::Cell((j + 1) % shape.plan.widths.p.points);
            });
            // The moved point fails the opening, or shortens the stream the schedule reads.
            let r = verify(&moved, proof.proof());
            let short = matches!(r, Err(VerifyError::Stream(StreamError::Exhausted { .. })));
            assert!(short || rejected_at(r, "opening"), "the owed claim joined to {name}: its point moved");
            // Its value, committed off the child's: each child alone.
            for at in 0..K {
                assert!(refused_moved(at, Col::new(Block::Z, k as u32)), "child {at}'s owed claim joined to {name}: its value committed off the child's");
            }
            // Its value, to the join alone: swapped with a claim of as many
            // coordinates on another object, where there is one.
            let n = shape.owed[k].point.len();
            if let Some(k2) = (0..shape.owed.len()).find(|&x| shape.owed[x].call != shape.owed[k].call && shape.owed[x].point.len() == n) {
                let swapped = with_owed(&|o| o.swap(k, k2));
                let r = verify(&swapped, proof.proof());
                assert!(matches!(r, Err(VerifyError::Setup(s)) if s.contains("in another order")), "the owed claim joined to {name}: swapped with claim {k2}");
            }
            tampered += 1;
        }
        eprintln!(
            "joined tampers, {K} children: {tampered} hosted joins, each refused with its point moved and each child's \
             committed value moved; each child's committed point cell off its challenge refused; each child's U off \
             ũ(ξ) three ways and ξ off its challenge refused"
        );
    });
}

/// **A level's compiled tape** (`docs/zk-pads.md` §3) at `shape`, recorded
/// continued from the source recording of a derive of `d` and read back
/// through its artifact, its canonical form.
fn compiled_of(d: &morps_snark::recursion::proof::Deployed<'_>, pcs: &morps_pcs::ZkPcs, shape: &morps_snark::CompiledShape) -> morps_core::trace::Tape {
    let source = d.derived::<Pads>(pcs).expect("the level derives").source;
    morps_snark::recursion::setup::record_shape::<Pads>(pcs, &d.context(shape), source, &[morps_artifact::family::RoleId(0)])
        .expect("the level records")
        .2
        .tape
        .clone()
}

/// **`l`'s child once more**: its proof, tape and files, its witness as
/// filled — for a tamper that consumes one.
fn child_again<const K: usize>(l: &ChainProof<K>) -> Child {
    l.child().clone()
}

/// **The shape the proof over the deployed proof is made at**: `2^9` full
/// columns, 29 `P`-rows in a box of `2^5`, 5 `L`-rows, a `2^15` domain,
/// 39 queries at a 16-bit query grind, a 7-bit fold grind. The finder finds it
/// ([`the_finders_case_at_s_is_the_one_s_records`]).
fn over_deployed_shape() -> morps_pcs::geometry::PcsShape {
    morps_pcs::geometry::PcsShape {
        grid: morps_core::cs::Grid { p_rows: 1 << 5, committed: 29, l_rows: 5, log_wit_cols: 9 },
        log_domain: 15,
        n_queries: 39,
        grind: morps_artifact::security::Grind::new(16, 7),
    }
}

/// The workload of a proof over `child` (the deployed proof, [`first`])
/// under `key`, one depth deeper, and the capacity its child's `Aux` is
/// committed at: the deployed proof's own capacity, or its child's `Aux`
/// if wider.
fn over_deployed_workload(child: &ChainProof, key: &[u8; 32]) -> (DeployedWorkload, usize) {
    let capacity = child.case().case.aux.capacity().max(child.child().aux().len());
    (workload_over([child.child().clone()], LABEL, key, NULL_STATE), capacity)
}

/// **A proof over the deployed proof** `child` under `key`, at
/// [`over_deployed_shape`], its own child filled as a real one: a proof
/// whose child is under another artifact.
fn over_deployed(child: &ChainProof, key: &[u8; 32]) -> ChainProof {
    let (w, capacity) = over_deployed_workload(child, key);
    let case = deployed_case_in(&w, &over_deployed_shape(), capacity);
    // Its family is `{B, D, this}`: its child the deployed proof, at role 1.
    proof_in(w, case, (LABEL, &[RoleId(1)]), F128::ONE, 2)
}

/// A proof over `w` at `prev`'s capacity, its child filled with validity
/// flag `live`.
fn proof_in_verified<const K: usize>(w: DeployedWorkload<K>, prev: &ChainProof<K>, live: F128) -> ChainProof<K> {
    let case = deployed_case_in(&w, &prev.case().case.pcs, prev.case().case.aux.capacity());
    proof_in(w, case, (LABEL, &roles_of(prev)), live, 0x7A)
}

/// **The decider's store for a level**: every file its accumulator's
/// claims can name — its own matrices and vectors and, through the
/// descendants its files reach ([`Below`]), each one's — the SC consumers' two bit
/// forms among them as `Frob` nodes (`docs/cart-format.md` §5.5), and the
/// opening's constant
/// map. A file two levels share (the round map, `Φ`, a converged level's
/// own) is indexed once.
fn store_for(files: &ChildFiles) -> MatrixStore {
    let dir = cache::carts(files).expect("the files emit");
    MatrixStore::from_files(dir.0.into_iter().map(|(name, bytes)| (name.into(), AlignedBytes::from_slice(&bytes)))).expect("every bit form resolves")
}

/// The roles `l`'s groups with an SC consumer name, off its artifact.
fn roles_of<const K: usize, M: LevelMode>(l: &ChainProof<K, M>) -> Vec<RoleId> {
    l.art().artifact().groups.iter().map(|g| g.role).filter(|r| *r != RoleId::NONE).collect()
}

/// **`l`'s family as the harness builds it, `l` last** (`docs/family-key.md`
/// §11): group `g`'s children's artifact at role `g`, at the mode the group
/// records, then `l`'s own; and its key. A level is recorded under any key
/// (`docs/recursion.md` §7.4), so `l` proved under a placeholder names the
/// family it is then proved under.
fn family_of<const K: usize, M: LevelMode>(l: &ChainProof<K, M>) -> (Vec<Vec<u8>>, [u8; 32]) {
    let art = l.art().artifact();
    let w = l.workload();
    let mut arts: Vec<Vec<u8>> = art.groups.iter().enumerate().map(|(g, grp)| w.children[w.layout.slots(g).start].artifact.bytes_at(grp.mode)).collect();
    arts.push(l.art().bytes.clone());
    let key = morps_artifact::family::Manifest::new(arts.iter().map(|b| morps_core::artifact::hash(b)).collect()).expect("a family").key();
    (arts, key)
}

/// A decider over `l`'s files with the family `arts` admitted.
fn family_decider<const K: usize, M: LevelMode>(l: &ChainProof<K, M>, arts: &[Vec<u8>]) -> Decider {
    let mut decider = Decider::new(store_for(&l.child().files), morps_snark::recursion::leaf_table());
    let manifest = morps_artifact::family::Manifest::new(arts.iter().map(|b| morps_core::artifact::hash(b)).collect()).expect("a family");
    decider.admit_family(&manifest.encode(), &arts.iter().map(Vec::as_slice).collect::<Vec<_>>()).expect("the decider admits the family");
    decider
}

/// **`l`'s family `arts` as a directory** (`docs/family-key.md` §8): each
/// role's artifact under its hash, the manifest under its key, and every
/// CART file `l`'s files reach, written to `dir` and read back.
fn family_dir<const K: usize, M: LevelMode>(l: &ChainProof<K, M>, arts: &[Vec<u8>], dir: &Scratch) -> cache::Files {
    let files = cache::Family::of(arts.to_vec()).expect("a family").with_carts(&cache::carts(&l.child().files).expect("the files emit"));
    cache::write(dir.dir(), &files).expect("the family writes");
    cache::read(dir.dir()).expect("the family reads")
}

/// **A level's family directory decides it, and each refusal is named**
/// (`docs/family-key.md` §11): a decider over nothing but `dir` admits the
/// family and decides `l`'s proof file at its role `role`; and refuses
/// another role (`Role`), the header's key replaced by the artifact's hash
/// (`Key`), the level's family of its own artifact alone (F5, F6 or F8, by
/// its first group: a role the family of one has not, or itself, at
/// another mode or with a system its own table does not name), a directory without role 0's artifact
/// (`MissingRole`), one with an artifact no manifest names
/// (`NotInFamily`), a manifest under another name than its key
/// (`BadArtifact`), and the family's group cases (F5, F6, F8).
fn decided_from_its_family_dir<const K: usize, M: LevelMode>(l: &ChainProof<K, M>, arts: &[Vec<u8>], role: RoleId, name: &str) {
    use morps_decider::Error;
    let dir = Scratch::new(name);
    family_dir(l, arts, &dir);
    let read = || morps_decider::Dir::read(dir.dir()).expect("the directory reads");
    let decider = |d: &morps_decider::Dir| {
        Decider::new(MatrixStore::from_files(read().carts).expect("the store"), morps_snark::recursion::leaf_table()).admit_dir(d).map(drop)
    };
    decider(&read()).unwrap_or_else(|e| panic!("{name}: the family admits: {e}"));
    let mut d = Decider::new(MatrixStore::from_files(read().carts).expect("the store"), morps_snark::recursion::leaf_table());
    d.admit_dir(&read()).expect("the family admits");
    let bytes = l.file().expect("the proof writes");
    let at = Expected { label: LABEL, params: &[], state: State::Is(l.state()), role };
    let mut decided = d.decide(&bytes, at).unwrap_or_else(|e| panic!("{name}: decided from its family directory: {e}"));
    assert_eq!(decided.sponge.challenge(), l.child().after(), "{name}: from the directory, on the prover's sponge");
    assert!(matches!(d.decide(&bytes, Expected { role: RoleId(role.0 + 1), ..at }), Err(Error::Role { .. })), "{name}: another role");
    let mut other = bytes.clone();
    other[44..76].copy_from_slice(&l.art().hash);
    assert!(matches!(d.decide(&other, at), Err(Error::Key { .. })), "{name}: the artifact's hash as the key");
    let alone = morps_artifact::family::Manifest::one(l.art().hash);
    let mut d1 = Decider::new(MatrixStore::from_files(read().carts).expect("the store"), morps_snark::recursion::leaf_table());
    let got = d1.admit_family(&alone.encode(), &[&l.art().bytes]).map(drop);
    assert!(matches!(got.as_ref().err().and_then(Error::family_rule), Some("F5" | "F6" | "F8")), "{name}: the level alone: {got:?}");
    let without = morps_decider::Dir {
        artifacts: read()
            .artifacts
            .into_iter()
            .filter(|(p, _)| !p.ends_with(morps_artifact::file::artifact_file_name(&morps_core::artifact::hash(&arts[0]))))
            .collect(),
        ..read()
    };
    assert_eq!(decider(&without), Err(Error::MissingRole(RoleId(0))), "{name}: a directory without role 0");
    let mut extra = read();
    let foreign = keygen_cached::<2, Pads>().art.bytes;
    extra.artifacts.push((morps_artifact::file::artifact_file_name(&morps_core::artifact::hash(&foreign)).into(), foreign));
    assert!(matches!(decider(&extra), Err(Error::NotInFamily(_))), "{name}: an artifact no manifest names");
    let mut misnamed = read();
    misnamed.manifests[0].0 = "0000.morpsf".into();
    assert!(matches!(decider(&misnamed), Err(Error::BadArtifact(_))), "{name}: a manifest under another name");
    if l.art().bytes[..8] == <Pads as morps_artifact::mode::PadMode>::MAGIC {
        for c in morps_snark::testing::admission::family_group_cases(arts, role.0 as usize) {
            let mut dc = Decider::new(MatrixStore::from_files(read().carts).expect("the store"), morps_snark::recursion::leaf_table());
            let got = dc.admit_family(&c.manifest, &c.artifacts.iter().map(Vec::as_slice).collect::<Vec<_>>()).map(drop);
            assert_eq!(got.as_ref().err().and_then(Error::family_rule), Some(c.rule), "{name}: {}: {got:?}", c.name);
        }
    }
}

/// **The decider decides a proof from its artifact, its
/// proof and the files, under its key** (`docs/verifier-artifact-format.md`
/// §10): it admits the artifact to its store and, handed the statement,
/// audits it; the recursion's outermost check — the level's key is its
/// artifact's hash, and any other is refused — then the level's tape run
/// against its proof with every leaf the decider's own, its terminal and
/// its query half holding; then every outgoing claim decided from the
/// files: the matrix claims (the owed claims a level joined ride its own
/// folds' terminals, so they are among them) and the separate owed
/// claims — each moved, refused.
fn decide<const K: usize, M: LevelMode>(proof: &ChainProof<K, M>, family: &[Vec<u8>], k: usize) {
    let manifest = morps_artifact::family::Manifest::new(family.iter().map(|b| morps_core::artifact::hash(b)).collect()).expect("a family");
    let role = manifest.role_of(&proof.art().hash).expect("the decided level is a role of its family");
    let (fkey, key) = (manifest.key(), &proof.art().hash);
    let public = public_item(&fkey, &[], &proof.state());
    let mut decider = Decider::new(store_for(&proof.child().files), morps_snark::recursion::leaf_table());
    let arts: Vec<&[u8]> = family.iter().map(Vec::as_slice).collect();
    let admitted = decider.admit_family(&manifest.encode(), &arts).unwrap_or_else(|e| panic!("step {k}: the store admits the family: {e}"));
    assert_eq!(admitted, fkey, "step {k}: admitted under its key");
    // Holding the statement and its matrices, the test audits the admitted
    // artifact (`docs/verifier-artifact-format.md` §12).
    with_proof_parts(proof.workload(), proof.case(), |pt| {
        morps_snark::artifact::audit(&proof.art().artifact(), pt.d.cfg, pt.d.check, pt.d.deferred).unwrap_or_else(|e| panic!("step {k}: the audit: {e}"));
    });
    // The level's shape, whose walk says where each declared output's
    // claim is (`CompiledShape::accumulator_at`).
    let walked = proof.compiled_shape();
    let wrong = public_item(&[0x5Au8; 32], &[], &proof.state());
    assert!(
        matches!(decider.run_proof(key, Keyed::new(LABEL, &wrong), proof.proof()), Err(morps_decider::Error::Key { .. })),
        "step {k}: a public key that is no family's was run"
    );
    // A state other than the one the proof ran at: its sponge moves, so the
    // first check on a squeeze, the opening's grind, refuses it before the
    // relations are decided.
    let elsewhere = public_item(&fkey, &[], &[9u8; 32]);
    assert!(rejected_at(decider.run_proof(key, Keyed::new(LABEL, &elsewhere), proof.proof()), "pcs grind"), "step {k}: the proof ran at another state");
    let t0 = std::time::Instant::now();
    let (run, mut sponge) =
        decider.run_proof(key, Keyed::new(LABEL, &public), proof.proof()).unwrap_or_else(|e| panic!("step {k}: the decider decides the level: {e}"));
    let took = t0.elapsed();
    assert!(run.checks.iter().all(|c| c.is_zero()), "step {k}: the row half's relations hold");
    assert_eq!(sponge.challenge(), proof.child().after(), "step {k}: the decider ends on the prover's sponge");
    // **From the file, at the state the caller states**
    // (`docs/recursion.md` §7.3): the header is the prover's, so the caller
    // says which state it accepts, and another is refused before anything
    // runs.
    let art = proof.art().artifact();
    let header = morps_artifact::file::Header { artifact: *key, public: public.to_vec(), label: LABEL.to_vec() };
    let bytes = proof.proof().write(&header, &art.file_shape().expect("the file's shape")).expect("the proof writes");
    let at = |state| Expected { label: LABEL, params: &[], state, role };
    let mut from_file = decider.decide(&bytes, at(State::Is(proof.state()))).unwrap_or_else(|e| panic!("step {k}: the decider decides the file: {e}"));
    assert_eq!(from_file.sponge.challenge(), proof.child().after(), "step {k}: from the file, on the prover's sponge");
    assert!(decider.decide(&bytes, at(State::Any)).is_ok(), "step {k}: at any state");
    for state in [State::Is([9u8; 32]), State::KeyOnly] {
        assert!(matches!(decider.decide(&bytes, at(state)), Err(morps_decider::Error::State { .. })), "step {k}: decided as {state:?}");
    }
    let (cfg, acc) = (&proof.case().case.cfg, proof.acc());
    // **The decider decides the outgoing accumulator**: its run's declared
    // outputs are constants, and the claims built from them alone are the
    // prover's, so the claims below are decided on what the run decided.
    let values: Vec<F128> = run.outputs.clone();
    assert_eq!(&walked.accumulator_at(cfg, &values).expect("the outputs fit the walk"), acc, "step {k}: the decider's outputs are the prover's accumulator");
    decider.decide_claims(cfg, acc).expect("the files decide the matrix claims");
    decider.decide_owed(acc).expect("the files decide the owed claims");
    for j in 0..acc.owed.len() {
        let mut bad = acc.clone();
        bad.owed[j].value += F128::ONE;
        assert!(rejected_at(decider.decide_owed(&bad), "owed claim"), "step {k}: owed claim {j} moved and still decided");
    }
    for j in 0..acc.claims.len() {
        let mut bad = acc.clone();
        bad.claims[j].value += F128::ONE;
        let refusal = Err(DeciderError::Verify(VerifyError::Reject { at: "matrix claim", index: j }));
        assert_eq!(decider.decide_claims(cfg, &bad), refusal, "step {k}: matrix claim {j} moved and still decided");
    }
    eprintln!(
        "step {k}: decided from {} files in {:.1} ms (the level and its opening); {} matrix claims, {} owed claims",
        decider.store().len(),
        took.as_secs_f64() * 1e3,
        acc.claims.len(),
        acc.owed.len()
    );
}

/// **A proof over a child under another artifact, and the decider decides
/// it** (`docs/recursion.md` §9): a proof over the deployed proof
/// ([`first`]), which verifies the duplex-workload proof, each with the
/// query check, the path steering and the SC consumer — so its child reads
/// its own key and depth (three tape inputs, which the parent supplies as
/// its key and the depth below its own) and owes claims on objects of its
/// own and of its child. Run twice: once under a placeholder key, to record
/// the parent's artifact, and once under that artifact's hash, which no
/// artifact changes with; the decider then decides the parent under it,
/// with every file of the parent and its descendants.
#[test]
fn a_proof_verifies_a_deployed_proof_and_the_decider_decides_it() {
    morps_core::probe::install(on_mark);
    let placeholder = [0u8; 32];
    let l1 = first(LABEL, &placeholder);
    let a1 = l1.art().hash;
    // A proof over a proof under another artifact, at the shape stated for
    // it ([`over_deployed`]).
    let l2 = over_deployed(&l1, &placeholder);
    // The family `{B, D, L₂}`: the base child, the deployed proof, this.
    let arts = vec![l1.workload().children[0].artifact.bytes_at(l1.art().artifact().groups[0].mode), l1.art().bytes.clone(), l2.art().bytes.clone()];
    let a2 = l2.art().hash;
    let key = morps_artifact::family::Manifest::new(arts.iter().map(|b| morps_core::artifact::hash(b)).collect()).expect("a family").key();
    drop(l2);
    let l1 = first(LABEL, &key);
    assert_eq!(l1.art().hash, a1, "the deployed proof's artifact moved with the key");
    print(1, &row(&l1));
    let l2 = over_deployed(&l1, &key);
    assert_eq!(l2.art().hash, a2, "the proof over it: its artifact moved with the key");
    print(2, &row(&l2));
    assert_eq!(l2.art().artifact().tape.inputs, 4, "a proof reads its key and state");
    assert!(matches!(l2.child().files.below, Below::Groups(..)), "the level's files reach its child's");
    decide(&l2, &arts, 2);
    // F5, F6 and F8 on the deployed level's family `{B, D}`, each by its
    // name (`docs/family-key.md` §7.2).
    for c in morps_snark::testing::admission::family_group_cases(&arts[..2], 1) {
        let mut d = Decider::new(store_for(&l1.child().files), morps_snark::recursion::leaf_table());
        let got = d.admit_family(&c.manifest, &c.artifacts.iter().map(Vec::as_slice).collect::<Vec<_>>()).map(drop);
        assert_eq!(got.as_ref().err().and_then(DeciderError::family_rule), Some(c.rule), "{}: {got:?}", c.name);
    }
}

/// **`S`'s proof file** (`docs/proof-format.md` §5.4, §10): the proof at
/// depth 3 proved
/// again under its public item. Its handle's byte log is the stream of
/// the file `prove_proof` returns, and `S`'s schedule — its tape, then
/// the opening's query half — reads all of it and no more
/// ([`proof_format::census`], standing: every section counted, the
/// framing the header and 12 bytes); the file round-trips
/// both ways, at §6's size: 76,575 B at 31 distinct columns, each column
/// fewer 816 B less (its salt, its 544-byte payload and eight siblings).
/// Each wire column is its Merkle leaf's preimage, and the native verifier
/// reads the parsed file under its header's label and public item and
/// refuses a byte of the label or of the public item (the sponge), a salt,
/// payload or sibling byte (the Merkle check), and a count one below the
/// derived one with the file cut to match (the query phase's shape).
#[test]
fn s_proof_file_is_its_schedule_walk_and_round_trips() {
    use morps_artifact::file::{Header, ProofFile};
    use morps_core::channel::Prover;
    use morps_snark::recursion::consumer::ScWitness;
    let Chain { proof, .. } = chain();
    let public = proof.workload().public();
    let events = proof.art().artifact().tape.schedule();
    let compiled_shape = proof.compiled_shape();
    with_proof_parts(proof.workload(), proof.case(), |pt| {
        let c = pt.c;
        let child = &proof.workload().children[0];
        let witness = morps_snark::recursion::proof::ProofWitness {
            inputs: &c.inputs,
            dense: &c.dense,
            aux: &c.aux,
            sc: &[ScWitness { widths: &child.plan.widths, z: child.z() }],
        };
        let mut p = Prover::keyed(Keyed::new(LABEL, &public), morps_core::sym::Plain);
        let (_, file) = morps_snark::recursion::proof::prove_proof::<Pads>(
            &c.pcs,
            &pt.d,
            compiled_shape,
            pt.fold,
            &witness,
            morps_hash::prg::ProverSeed::pinned(0x5EED),
            &mut p,
        )
        .expect("S proves again");
        assert!(file.stream == p.log(), "the file's stream is not the log");
        // **The census, standing** (§6): the schedule walked over the
        // stream, every section counted.
        let header = Header { artifact: proof.art().hash, public: public.to_vec(), label: LABEL.to_vec() };
        let census = proof_format::census(&events, &c.pcs, &file, &header);
        eprintln!("fixed point S (artifact {} B):\n{}", proof.art().bytes.len(), census.text);

        let shape = proof.art().artifact().file_shape().expect("S's file shape");
        assert_eq!(morps_core::wire::stream_bytes(&shape.schedule), file.stream.len(), "S's file shape's schedule is not the stream");
        let bytes = file.write(&header, &shape).expect("S's proof writes");
        let (h, parsed) = ProofFile::parse(&bytes, &shape).expect("S's file parses");
        assert!(h == header && parsed == file, "parse(write(f)) is not f");
        assert!(parsed.write(&h, &shape).expect("writes again") == bytes, "write(parse(b)) is not b");
        let n = file.opened.columns().len();
        let t = c.pcs.n_queries();
        assert_eq!((t, shape.path_len(), c.pcs.layout().leaf_symbol_bytes()), (39, 7, 592), "S's column shape");
        assert_eq!(
            (bytes.len() + (t - n) * (16 + 592 + 7 * 32), census.deferred),
            (87_635, 4 + 11 * 16),
            "S's file at {t} columns, its eleven deferred outputs"
        );
        assert_eq!(census.total, bytes.len(), "§6's census counts the file");
        assert_eq!(census.total - census.internal, header.byte_len() + 12 + census.deferred, "the framing is the header, 12 bytes and the deferred outputs");
        assert_eq!(shape.proof_bytes(n), Some(census.internal), "the internal count is the file shape's");
        // Each wire column is the Merkle leaf's preimage, byte for byte.
        let count = h.byte_len() + shape.stream_bytes();
        assert_eq!(u32::from_le_bytes(bytes[count..count + 4].try_into().expect("four bytes")) as usize, n);
        let payload = c.pcs.layout().leaf_symbol_bytes();
        for (k, (salt, symbols)) in file.opened.columns().enumerate() {
            let at = count + 4 + k * (16 + payload);
            assert_eq!(&bytes[at..at + 16], salt, "column {k}'s salt");
            assert_eq!(bytes[at + 16..at + 16 + payload], c.pcs.layout().leaf_payload(symbols)[..], "column {k} is not its leaf's preimage");
        }
        // **The native verifier, from the bytes** (§5, §10): parsed, keyed
        // with the header's label and public item. A file the parser refuses
        // is the outer error, one the verifier refuses the inner.
        let verified = |b: &[u8]| -> Result<Result<(), morps_core::VerifyError>, morps_artifact::file::FileError> {
            let (h, f) = ProofFile::parse(b, &shape)?;
            Ok(verify_proof::<Pads>(&c.pcs, &pt.d, compiled_shape, (proof.tape(), &proof.workload().key), Keyed::new(&h.label, &h.public), &f).map(drop))
        };
        assert_eq!(verified(&bytes), Ok(Ok(())), "the file verifies");
        let flipped = |at: usize| {
            let mut b = bytes.clone();
            b[at] ^= 1;
            b
        };
        let (public_at, salt_at, l) = (h.offset(HeaderField::Public), count + 4, shape.path_len());
        let siblings = count + 4 + n * (16 + payload);
        for (at, what) in [
            (h.offset(HeaderField::Label), "a label byte"),
            (public_at, "a key byte of the public item"),
            (public_at + 32, "a state byte of the public item"),
            (salt_at, "a salt byte"),
            (salt_at + 16 + payload / 2, "a payload byte"),
            (siblings, "a sibling byte"),
            (siblings + 32 * n * l - 1, "the last sibling's last byte"),
        ] {
            assert_ne!(verified(&flipped(at)), Ok(Ok(())), "{what} flipped and the file verified");
        }
        // `n` one below the derived count, the file cut to match: it parses,
        // and the query half's advice runs out.
        let fewer = ProofFile {
            stream: file.stream.clone(),
            opened: morps_core::query::Opened::from_parts(
                file.opened.columns().take(n - 1).map(|(salt, sym)| (*salt, sym.to_vec())).collect(),
                file.opened.siblings()[..(n - 1) * l].to_vec(),
            ),
            deferred: file.deferred.clone(),
        };
        let cut = fewer.write(&header, &shape).expect("a count one below writes");
        assert_eq!(cut.len(), bytes.len() - (16 + payload) - 32 * l, "one column and its path fewer");
        assert_eq!(
            verified(&cut),
            Ok(Err(morps_core::VerifyError::Stream(morps_core::StreamError::Exhausted { tag: 0 }))),
            "a count one below the derived one"
        );
        eprintln!("S: the proof file is {} B, {n} columns", bytes.len());
    });
}

/// **The mask block has full rank at `S`'s and `S₂`'s openings**
/// (`docs/zk-lincheck.md` §4.5, step 2): `128·(2ν + 1)` at fixed
/// challenges ([`morps_pcs::testing::mask_block_rank`]): the theorem there
/// at `S`'s and `S₂`'s shapes, checked through the code at random challenges.
#[test]
fn the_mask_block_has_full_rank_at_s_and_s2() {
    fn check<const K: usize>(l: &ChainProof<K>, what: &str) {
        with_proof_parts(l.workload(), l.case(), |pt| {
            let layout = pt.c.pcs.layout();
            assert!(layout.masks(), "{what}: a hiding opening");
            let t = std::time::Instant::now();
            let r = morps_pcs::testing::mask_block_rank(layout, 0x5A5C_0001);
            eprintln!(
                "{what}: ν = {}, n_rows = {}, p_rows = {}: rank {} of {} from {} samples in {:?}",
                layout.nu(),
                layout.n_rows,
                layout.p_rows(),
                r.rank,
                r.target,
                r.samples,
                t.elapsed()
            );
            assert_eq!(r.rank, r.target, "{what}: the mask block's rank");
        });
    }
    check(&chain().proof, "S");
    check(&chain2().proofs[0][0], "S₂");
}

// ------------------------------------------- G: the on-disk keygen cache

/// **G: a child reloaded from its proof file is the live one**
/// (`docs/proof-format.md` §8): the depth-3 proof's file, beside keygen's
/// key directory, reloaded by `S`'s setup for a parent at depth 4
/// (`ProverSetup::prove_step_files`), gives the proof the live child gives,
/// byte for byte. The directory with the proof file is also a decider's:
/// its store resolves every matrix the tape names — the bit forms among
/// them, from their descriptors — and the decider decides the proof from
/// its bytes under its key, ending on the child's sponge, and refuses the
/// proof tampered at sampled positions without a panic
/// ([`proof_format::tamper::sweep`]). A file whose header names another
/// label is refused.
#[test]
fn a_reloaded_child_is_the_live_one() {
    let Chain { key, proof: last, .. } = chain();
    let dir = Scratch::new("reload-1");
    let mut files = cache::kept(&keygen_cached::<1, Pads>());
    let proof = last.file().expect("the proof writes");
    files.insert(format!("depth-3.{}", morps_artifact::file::PROOF_EXT), &proof);
    cache::write(dir.dir(), &files).expect("the entry writes");
    let files = cache::read(dir.dir()).expect("the entry reads");
    let setup = ProverSetup::<1>::new(&last.art().bytes, &files, LABEL).expect("S's setup");
    let seed = || proof_seed(0x304);
    let t0 = std::time::Instant::now();
    let got = prove_files(&setup, [&proof], seed()).expect("the child reloads from its file");
    eprintln!("the depth-3 proof's child: reloaded and proved over in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    let want = setup.prove([last.child().clone()], &Default::default(), seed());
    assert!(got.proof() == want.proof(), "the proof over the reloaded child is the live child's");
    // The directory decides it alone.
    let mut read = morps_decider::Dir::read(dir.dir()).expect("the directory reads");
    let mut decider = Decider::new(
        MatrixStore::from_files(std::mem::take(&mut read.carts)).expect("the entry's store, every expansion resolved"),
        morps_snark::recursion::leaf_table(),
    );
    assert_eq!(decider.admit_dir(&read).expect("the entry's family admits"), vec![*key]);
    let expected = Expected { label: LABEL, params: &[], state: State::Is(last.state()), role: morps_decider::RoleId(0) };
    let mut decided = decider.decide(&proof, expected).expect("the decider decides the entry's proof");
    assert_eq!(decided.sponge.challenge(), last.child().after(), "the decider ends on the child's sponge");
    // Tampered at sampled positions, refused and never a panic.
    proof_format::tamper::sweep("the depth-3 proof's child", &decider, &proof, expected, None, 24, 0x5C4A);
    let header = morps_artifact::file::Header { artifact: last.art().hash, public: last.child().public.clone(), label: b"another label".to_vec() };
    let relabelled = last.child().proof().write(&header, &last.art().artifact().file_shape().expect("S's file shape")).expect("the proof writes");
    assert!(
        matches!(prove_files(&setup, [&relabelled], seed()), Err(LoadError::Child { slot: 0, err }) if matches!(*err, LoadError::Header(_))),
        "another label"
    );
}

/// **G at arity two**: `S₂`'s two proofs at depth 3, reloaded from their
/// files by `S₂`'s setup, give the proof the live children give, byte for
/// byte.
#[test]
fn s2_reloaded_children_are_the_live_ones() {
    let Chain2 { proofs, .. } = chain2();
    let [a, b] = &proofs[3];
    assert!(a.child().z() != b.child().z(), "two distinct proofs");
    let setup = ProverSetup::<2>::new(&a.art().bytes, &cache::kept(&keygen_cached::<2, Pads>()), LABEL).expect("S₂'s setup");
    let (fa, fb) = (a.file().expect("the proof writes"), b.file().expect("the proof writes"));
    let seed = || proof_seed(0x404);
    let t0 = std::time::Instant::now();
    let got = prove_files(&setup, [&fa, &fb], seed()).expect("the children reload from their files");
    eprintln!("S₂'s two depth-3 children reloaded and proved over in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    let want = setup.prove([a.child().clone(), b.child().clone()], &Default::default(), seed());
    assert!(got.proof() == want.proof(), "the proof over the reloaded children is the live children's");
}

/// **Keygen's entry is `S` and its files, no proof**
/// (`docs/setup-phase.md` §3.5): the cache directory keygen wrote holds
/// `S` under its hash, the CART files of its objects (its `level.system`
/// among them) and the record — and no proof file — and a decider over it
/// admits `S` from the directory alone, every matrix it names resolving.
#[test]
fn keygens_entry_is_s_and_its_files() {
    let Chain { key, .. } = chain();
    let dir = Scratch::new("keygen-entry");
    cache::write(dir.dir(), &cache::kept(&keygen_cached::<1, Pads>())).expect("the entry writes");
    let mut read = morps_decider::Dir::read(dir.dir()).expect("the directory reads");
    let mut decider = Decider::new(
        MatrixStore::from_files(std::mem::take(&mut read.carts)).expect("the entry's store, every expansion resolved"),
        morps_snark::recursion::leaf_table(),
    );
    assert_eq!(decider.admit_dir(&read).expect("the entry's family admits"), vec![*key]);
    let files = cache::read(dir.dir()).expect("the entry reads");
    assert!(!files.0.keys().any(|n| n.ends_with(&format!(".{}", morps_artifact::file::PROOF_EXT))), "keygen made no proof, and its entry holds none");
}

/// **G: a tampered cache entry is refused**: `S`'s keygen entry, copied,
/// validates (`cache::found`: a prover's setup builds from it, recording
/// `S` byte for byte), and keygen through it reloads it. With the
/// artifact's bytes moved, a store file's coefficient moved or the file
/// gone (any but the SC file, which a setup derives), a second artifact beside it, or the artifact under another name
/// than its hash, each is refused (and keygen over it would run afresh).
#[test]
fn a_tampered_cache_entry_is_refused() {
    let Chain { key, .. } = chain();
    let real = cache::kept(&keygen_cached::<1, Pads>());
    let with_ext = |d: &cache::Files, ext: &str| -> Vec<String> {
        d.0.keys().filter(|n| std::path::Path::new(n).extension().is_some_and(|x| x == ext)).cloned().collect()
    };
    let flip = |d: &mut cache::Files, name: &str, at: usize| {
        edited(d, name, |b| b[at] ^= 1);
    };

    // A valid entry, through a directory: keygen reloads it, running nothing
    // else — `S`.
    let good = Scratch::new("good");
    cache::write(good.dir(), &real).expect("the copy writes");
    let (found, outcome) = cache::keygen_in::<1, Pads>(good.dir(), LABEL, Default::default());
    assert!(matches!(outcome, cache::Outcome::Reloaded), "the copy is reloaded: {outcome}");
    assert_eq!(family_key(found.art.hash), *key, "the entry is S");

    let refused = |d: &cache::Files, what: &str| match cache::found::<1, Pads>(d, LABEL) {
        Ok(_) => panic!("{what}: the entry was accepted"),
        Err(e) => eprintln!("{what}: refused: {e}"),
    };
    let mut art = real.clone();
    let name = with_ext(&art, morps_artifact::file::ARTIFACT_EXT)[0].clone();
    flip(&mut art, &name, 100);
    refused(&art, "the artifact's bytes");
    // The largest store file but `S`'s SC file, which a setup requires.
    let sc = |n: &String| morps_cart::content_hash_of(&real.0[n], morps_snark::recursion::cart::SC_VIEWS).is_ok();
    let biggest = with_ext(&real, "cart").into_iter().filter(|n| !sc(n)).max_by_key(|n| real.0[n].len()).expect("a file");
    let mut gone = real.clone();
    gone.0.remove(&biggest).expect("the largest file");
    refused(&gone, "a store file gone");
    let mut moved = real.clone();
    // A coefficient of that file — its constant pool's second entry
    // (`docs/cart-format.md` §3.1) — so one of its matrices is another.
    let cnst = {
        let b = &moved.0[&biggest];
        let mut off = 0usize;
        loop {
            let len = u64::from_le_bytes(b[off + 8..off + 16].try_into().expect("8 bytes")) as usize;
            if &b[off..off + 4] == b"CNST" {
                break off + 16;
            }
            off = (off + 16 + len).next_multiple_of(16);
        }
    };
    flip(&mut moved, &biggest, cnst + 16);
    refused(&moved, "a store file's coefficient");
    // Two artifacts: which one is `S` is not the directory's to say.
    let mut two = real.clone();
    two.0.insert(morps_artifact::file::artifact_file_name(&[0x5A; 32]), real.0[&name].clone());
    refused(&two, "a second artifact");
    // The artifact under another name than its hash.
    let mut renamed = real.clone();
    let bytes = renamed.0.remove(&name).expect("the artifact");
    renamed.0.insert(morps_artifact::file::artifact_file_name(&[0x5A; 32]), bytes);
    refused(&renamed, "the artifact under another hash");
}

// ------------------------------------- S's depth-3 proof, proved again

/// **`S`'s depth-3 proof as a test proves it again** ([`chain`]): the
/// proof and its declaration ([`with_proof_parts`]), for the tests that
/// prove it over an edited witness or verify an edited file, under
/// [`LABEL`] and its own public item.
struct Again<'a> {
    l: &'a ChainProof,
    pt: &'a ProofParts<'a>,
}

/// Run `body` on [`Again`] over `S`'s depth-3 proof.
fn with_again<T>(body: impl FnOnce(&Again<'_>) -> T) -> T {
    let l = &chain().proof;
    with_proof_parts(l.workload(), l.case(), |pt| body(&Again { l, pt }))
}

impl Again<'_> {
    /// The public item it runs under: `K = hash(S)` and its state.
    fn key(&self) -> Vec<u8> {
        self.l.workload().public()
    }

    /// Its child as the SC consumer proves it.
    fn sc(&self) -> [ScWitness<'_>; 1] {
        let ch = &self.l.workload().children[0];
        [ScWitness { widths: &ch.plan.widths, z: ch.z() }]
    }

    /// Prove over `w` at prover seed `seed` (an edited witness is the
    /// caller's to prove in a dishonest scope).
    fn prove_with(&self, w: &ProofWitness<'_>, seed: u64) -> Result<(Accumulator, ProofFile), String> {
        let mut p = Prover::keyed(Keyed::new(LABEL, &self.key()), Plain);
        prove_proof::<Pads>(&self.pt.c.pcs, &self.pt.d, self.l.compiled_shape(), self.pt.fold, w, morps_hash::prg::ProverSeed::pinned(seed), &mut p)
    }

    /// Prove the honest witness again at prover seed `seed`.
    fn prove(&self, seed: u64) -> (Accumulator, ProofFile) {
        let (c, sc) = (self.pt.c, self.sc());
        self.prove_with(&ProofWitness { inputs: &c.inputs, dense: &c.dense, aux: &c.aux, sc: &sc }, seed).expect("S proves again")
    }

    /// The native verifier over `file`, the key's tape walked.
    fn verify(&self, file: &ProofFile) -> Result<Accumulator, morps_core::VerifyError> {
        verify_proof::<Pads>(&self.pt.c.pcs, &self.pt.d, self.l.compiled_shape(), (self.l.tape(), &self.l.workload().key), Keyed::new(LABEL, &self.key()), file)
    }

    /// **Where each message of `file`'s stream sits** (`docs/proof-format.md`
    /// §5.5): the level's tape recorded again over it with the verifier's
    /// phase marks, what a tamper addresses a message by.
    fn locator(&self, file: &ProofFile) -> morps_core::wire::Locator {
        let mut tt = Verifier::keyed(Keyed::new(LABEL, &self.key()), morps_core::trace::Trace::new(), ProofReader::new(&file.stream));
        let (tape, marks) = morps_core::trace::with_marks(|| {
            morps_snark::recursion::proof::trace_proof::<Pads>(&self.pt.c.pcs, &self.pt.d, self.l.compiled_shape(), file, &mut tt)
        });
        drop(tt);
        let tape = tape.expect("the proof records");
        let marks: Vec<(&str, usize)> = marks.into_iter().map(|(l, (events, _))| (l, events)).collect();
        let loc = morps_core::wire::Locator::new(&tape.schedule(), &marks);
        assert_eq!(loc.len(), file.stream.len(), "the schedule is the stream");
        loc
    }

    /// **Whether a prover over the child's witness moved at one cell is
    /// refused by a relation** (`docs/recursion.md` §3.2): the prover proves
    /// it on purpose (one that stops is a panic here, not a refusal).
    fn refused_over(&self, col: Col) -> bool {
        let ch = &self.l.workload().children[0];
        let mut z = ch.z().to_vec();
        z[ch.plan.widths.at(col) as usize] += F128::ONE;
        let (c, moved) = (self.pt.c, [ScWitness { widths: &ch.plan.widths, z: &z }]);
        let w = ProofWitness { inputs: &c.inputs, dense: &c.dense, aux: &c.aux, sc: &moved };
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| morps_core::honesty::dishonest(|| self.prove_with(&w, 0x7C0)))) {
            Ok(Ok((_, file))) => matches!(self.verify(&file), Err(morps_core::VerifyError::Reject { .. })),
            Ok(Err(e)) => panic!("the prover over {col:?} moved stopped: {e}"),
            Err(_) => panic!("the prover over {col:?} moved panicked"),
        }
    }
}

/// `file` with element `element` of the message at byte `at` moved by
/// `F128::ONE` (`morps_core::wire::add`).
fn moved(file: &ProofFile, at: usize, element: usize) -> ProofFile {
    let mut bad = file.clone();
    morps_core::wire::add(&mut bad.stream, at, element, F128::ONE);
    bad
}

/// **`S`'s workload is a real child, and the fixed-bytes claims hold of
/// it**: every tile is expressible, the leaves are salted, and the
/// transcript class is the child's whole duplex. The fixed-bytes claims —
/// the framing and label among them, and the grind bits the nonce was
/// ground for — are true of the tables built from the workload, stated at
/// the points a run would squeeze, and every tile's claim at a random point
/// is the tables' own value there (`ClaimSet::verify_against`).
#[test]
fn s_workload_is_a_real_child_and_its_claims_hold() {
    use morps_iop::keccak::classes::{LEAVES, TRANSCRIPT};
    use morps_iop::keccak::region::fixed::{Kind, prove_fixed, specs, vectors};
    use morps_iop::keccak::region::layout::Side;
    use morps_iop::keccak::region::tables::{ClaimSet, HashTables};

    let w = chain().proof.workload();
    let h = &w.layout;
    let tiles: Vec<_> = h.ids().collect();
    for &region in &tiles {
        assert!(h.expressible(region), "{} is not expressible on the child", h.spec(region).name);
    }
    assert_eq!(h.lay.classes[LEAVES].salt, Salt::Salted, "the child is hiding");
    assert_eq!(h.lay.classes[TRANSCRIPT].blocks, h.groups[0].transcript_blocks);
    assert_eq!(h.groups[0].query.point.len(), chain().proof.case().pcs.layout().nu(), "the child's row rounds");
    let (cap, sel) = (h.spec(h.groups[0].reads.cap).run.expect("the cap's run"), h.spec(h.groups[0].reads.positions).run.expect("the queries' run"));
    let grind = h.groups[0].zeros.iter().find(|z| z.side == Side::Hashes && z.blocks.start == sel.first).expect("the child grinds");

    let (states, _) = witness_states(&h.lay, &w.absorbed);
    let tables = HashTables::new(h.clone(), morps_iop::keccak::witness::Permuted::new(&states));
    let all = specs(h);
    let mut p = Prover::new(b"s-workload-fixed", Plain);
    let carried = prove_fixed(&mut p, h, &vectors(h), &morps_iop::keccak::live::Live::ones_of(&h.lay));
    for (s, claim) in all.iter().zip(&carried) {
        claim.check(&tables).unwrap_or_else(|e| panic!("{}: {e}", s.name()));
    }
    for kind in [Kind::Framing, Kind::Label] {
        assert!(all.iter().any(|s| s.kind == kind), "no {kind:?} claim on the child");
    }
    assert!(all.iter().any(|s| matches!(s.kind, Kind::Zero { side: Side::Hashes, .. })), "no grind claim on the child");
    for side in [Side::Preimages, Side::Hashes] {
        let mut set = ClaimSet::new(side);
        for (i, &region) in tiles.iter().filter(|&&r| h.spec(r).side == side).enumerate() {
            let point = morps_core::testing::SplitMix(0x7115 + i as u64).point(h.local_bits(region).expect("expressible"));
            set.push(h, tables.claim(region, &point).expect("a claim")).expect("the claim fits");
        }
        set.verify_against(&tables).unwrap_or_else(|e| panic!("{side:?}: {e}"));
    }
    // The cap is on the transcript: its entries fill the blocks after the
    // key's, and no class hashes it.
    assert_eq!(h.lay.classes.len(), 3, "path nodes, leaves and the transcript");
    assert_eq!(cap.items, 1 << h.groups[0].dims().cap_depth, "the child's cap");
    assert_eq!(cap.first, h.groups[0].framing.key + 1, "the cap follows the key");
    eprintln!(
        "S's workload: {} real permutations on a 2^{} axis, a transcript of {} blocks whose blocks {:?} are the {}-entry cap, {} grind bits",
        h.lay.classes.iter().map(|c| c.real * c.blocks).sum::<usize>(),
        h.lay.nu,
        h.groups[0].transcript_blocks,
        cap.blocks(),
        cap.items,
        grind.bits.len(),
    );
}

/// **`S`'s workload is its child's own opening** (`morps_snark::recursion::honest`).
///
/// * The transcript is the stream the child's sponge absorbed, the cap
///   first, and the transcript class is its chain as the run recorded it.
/// * The positions `PCS.Sel` reads are the child's query squeezes, in
///   squeeze order.
/// * Every leaf is the child's opened column at its position, salted as
///   the commitment salted it: its digest is `hash_leaf_salted` of the
///   column's bytes, and `Leaf.Hashes` packs it.
/// * Every path node is `hash_node` of its pair, each pair holds the
///   digest of the level below, and every path's top is the cap entry its
///   position selects.
#[test]
fn s_workload_is_the_childs_own_opening() {
    use morps_iop::keccak::classes::{LEAVES, PATH_NODES, TRANSCRIPT};
    use morps_iop::keccak::region::tables::HashTables;

    let w = chain().proof.workload();
    let h = &w.layout;
    let child = &w.children[0];
    // The child is a proof of `S`, so its PCS is `S`'s own.
    let pcs = &chain().proof.case().pcs;
    let op = opening(w);
    let n_q = h.groups[0].query.queries.len();
    let levels = h.groups[0].dims().path_levels as usize;
    let cap: Vec<morps_hash::Digest> =
        child.proof().stream.get(..32 * pcs.commitment_len()).expect("the child's stream opens with its cap").as_chunks::<32>().0.to_vec();

    let atoms = &child.run().atoms;
    let transcript = w.transcript(0);
    assert_eq!(transcript.z, atoms.msgs, "the transcript's elements are the child's run's stream");
    let chain = transcript.chain(&transcript.image.fixed);
    let recorded: Vec<_> = w.absorbed[TRANSCRIPT].iter().map(|a| a.resolve().0).collect();
    assert_eq!(recorded, vec![Absorbed::from_chain(&chain).resolve().0], "the transcript class is that chain, as the run recorded it");
    let cap_elems: Vec<F128> = cap.iter().flat_map(|d| morps_core::channel::bytes_as_elements(d)).collect();
    assert_eq!(&atoms.msgs[..cap_elems.len()], &cap_elems[..], "the cap is the first thing absorbed");

    let (states, digests) = witness_states(&h.lay, &w.absorbed);
    let tables = HashTables::new(h.clone(), morps_iop::keccak::witness::Permuted::new(&states));
    let lg_q = morps_core::mle::log2_ceil(n_q);
    let sel_bits = h.local_bits(h.groups[0].reads.positions).expect("PCS.Sel") - lg_q;
    let bits = tables.bits(tables.layout.groups[0].reads.positions).expect("PCS.Sel");
    let from_tile: Vec<usize> =
        (0..n_q).map(|q| (0..h.groups[0].query.log_domain as usize).filter(|&b| bits.get(b | (q << sel_bits))).fold(0, |p, b| p | (1 << b))).collect();
    assert_eq!(from_tile, op.positions, "PCS.Sel reads the child's query squeezes");

    let columns: Vec<_> = child.proof().opened.columns().collect();
    let mut wire = op.positions.clone();
    wire.sort_unstable();
    wire.dedup();
    assert_eq!(wire.len(), columns.len(), "one opened column a distinct position");
    assert_eq!(w.absorbed[LEAVES].len(), n_q, "one leaf hash a squeeze, repeats included");
    let pack = |d: &[u8; 32]| -> [F128; 2] { [0, 1].map(|e| F128::from_le_bytes(d[16 * e..16 * e + 16].try_into().expect("sixteen"))) };
    let leaf_words = tables.packed(tables.layout.groups[0].reads.digest).expect("Leaf.Hashes");
    for (q, &pos) in op.positions.iter().enumerate() {
        let (salt, symbols) = columns[wire.binary_search(&pos).expect("on the wire")];
        let payload = pcs.layout().leaf_payload(symbols);
        let Absorbed::Salted { bytes, salt: s, .. } = &op.leaves[q] else { panic!("leaf {q} is not salted") };
        assert_eq!((bytes, s), (&payload, salt), "leaf {q} is its column, salted as committed");
        assert_eq!(digests[LEAVES][q], morps_hash::hash_leaf_salted(salt, &payload), "leaf {q}'s digest");
        assert_eq!(&leaf_words[2 * q..2 * q + 2], &pack(&digests[LEAVES][q]), "Leaf.Hashes packs leaf {q}");
    }

    assert_eq!(w.absorbed[PATH_NODES].len(), n_q * levels, "one node a level a squeeze");
    for (q, &pos) in op.positions.iter().enumerate() {
        let mut below = digests[LEAVES][q];
        for d in 0..levels {
            let i = levels * q + d;
            let (l, r) = op.nodes[i];
            assert_eq!(if (pos >> d) & 1 == 0 { l } else { r }, below, "node ({d}, {q}) holds the digest below");
            assert_eq!(digests[PATH_NODES][i], morps_hash::hash_node(&l, &r), "node ({d}, {q}) is hash_node");
            below = digests[PATH_NODES][i];
        }
        assert_eq!(below, cap[pos >> levels], "query {q}'s path tops out at its cap entry");
    }
}

/// **Child 0's opening as the witness holds it**: its positions (the
/// run's query squeezes), its leaves and its path nodes `(left, right)`,
/// node `(d, q)` at `path_levels · q + d`.
struct Opening {
    positions: Vec<usize>,
    leaves: Vec<Absorbed>,
    nodes: Vec<([u8; 32], [u8; 32])>,
}

/// [`Opening`] of `w`'s child 0.
fn opening(w: &DeployedWorkload) -> Opening {
    use morps_iop::keccak::classes::{LEAVES, PATH_NODES};
    let (q, at) = (&w.layout.groups[0].query, &w.children[0].run().atoms.challenges);
    let positions = q.queries.clone().map(|k| at[k as usize].to_u128() as usize & ((1 << q.log_domain) - 1)).collect();
    let node = |a: &Absorbed| match a {
        Absorbed::Payload { bytes, .. } => (bytes[..32].try_into().expect("left"), bytes[32..].try_into().expect("right")),
        _ => panic!("a node is a plain payload"),
    };
    let classes = &w.layout.lay.classes;
    let payloads = |c: usize| w.absorbed[c].iter().map(|a| unrecorded(a, &classes[c])).collect::<Vec<_>>();
    Opening { positions, leaves: payloads(LEAVES), nodes: payloads(PATH_NODES).iter().map(node).collect() }
}

/// **The payload hash a recorded hash of class `r` is**: each block's rate
/// its input less the image before it, the payload the blocks' first 128
/// bytes cut at the class's length, the salt the side lanes `Salt::lanes`
/// names.
fn unrecorded(a: &Absorbed, r: &morps_iop::keccak::sponge::ClassRegion) -> Absorbed {
    use morps_iop::keccak::State;
    let Absorbed::Recorded { record, perms } = a else { return a.clone() };
    let (mut payload, mut side) = (Vec::new(), Vec::new());
    for k in perms.start as usize..perms.end as usize {
        let mut rate = State::from_lanes(record.inputs[k]);
        if k > perms.start as usize {
            rate ^= State::from_lanes(record.outputs[k - 1]);
        }
        let bytes = rate.to_le_bytes();
        payload.extend_from_slice(&bytes[..128]);
        side.push(bytes[128..136].to_vec());
    }
    payload.truncate(r.payload_len);
    match r.salt {
        Salt::Unsalted => Absorbed::payload(r.tag, payload),
        Salt::Salted => {
            Absorbed::salted(r.tag, payload, r.salt.lanes(r.blocks).flat_map(|b| side[b].clone()).collect::<Vec<u8>>().try_into().expect("two side lanes"))
        }
    }
}

/// **The workload's hashes with the child's opening edited**: `edit`
/// changes the opening's leaves and path nodes, and the leaf and path
/// classes are rebuilt from it. The transcript is unchanged.
fn absorbed_with(w: &DeployedWorkload, edit: impl FnOnce(&mut Opening)) -> Vec<Vec<Absorbed>> {
    use morps_iop::keccak::classes::{LEAVES, PATH_NODES};
    let mut o = opening(w);
    edit(&mut o);
    let tag = w.layout.lay.classes[PATH_NODES].tag;
    let mut out = w.absorbed.clone();
    out[PATH_NODES] = o.nodes.iter().map(|(l, r)| Absorbed::payload(tag, [l.as_slice(), r.as_slice()].concat())).collect();
    out[LEAVES] = o.leaves;
    out
}

/// **Query `q`'s path rehashed above level 0**: each node from level 1 up
/// holds the digest of the node below it, on the side the position's bit
/// selects.
fn rehash_path(o: &mut Opening, q: usize, levels: usize) {
    let pos = o.positions[q];
    for d in 1..levels {
        let (l, r) = o.nodes[levels * q + d - 1];
        let below = morps_hash::hash_node(&l, &r);
        let node = &mut o.nodes[levels * q + d];
        if (pos >> d) & 1 == 0 { node.0 = below } else { node.1 = below }
    }
}

/// **`S` refuses the harness's sampled tampers, and a child's opening
/// changed with every hash kept consistent.**
///
/// * **The box is virtual** (`docs/zk-lincheck.md` §1): the grid's
///   `P`-rows are the box's, the commitment the region's rows of them.
/// * **Both tamper sweeps, sampled** (`morps_core::testing::tamper`): each
///   `(segment, kind)` of the stream moved at its first and last element and
///   one more, and a dishonest prover lying at each one's first and last
///   message. The verdict is the verifier's and the outgoing accumulator's:
///   a run that passes with another accumulator than the honest one hands
///   on a false claim.
/// * **A lied fold message, of each kind** (`docs/recursion.md` §5): one
///   scalar of the middle matrix's own fold and one of each stream group,
///   at its first round and its last, sent moved by a prover that grinds
///   on: the fold's landing relation fails, refused by the opening's rows.
/// * **A committed `α` off the child's challenge**: its first and its top
///   row coordinate, which the query check folds by.
/// * **A changed framing byte**: the child's transcript absorbed another
///   close byte on the first block that closes a run, a consistent sponge
///   that is not the schedule's; the framing claim is false of it.
/// * **A changed opened column** (a payload byte of query 0's leaf, its
///   digest and path rehashed to the top) and **a path steered by a flipped
///   position bit** (query 0's level-0 pair swapped, the path above
///   rehashed): every Keccak computation in them is correct, and only the
///   real consumers refuse them.
#[test]
fn s_refuses_sampled_tampers_and_consistent_opening_edits() {
    use morps_core::testing::tamper::{Cells, Plan, lie, lie_sweep, sweep};
    with_again(|a| {
        let c = a.pt.c;
        let grid = c.pcs.grid();
        assert!(grid.l_rows > 0, "no L-row block for the slots");
        assert!(grid.committed <= grid.p_rows, "the region is past its box");
        assert!(grid.p_rows.is_power_of_two(), "the grid is not the box");
        assert_eq!(c.pcs.layout().p_rows(), grid.committed, "the commitment is not the region");
        assert_eq!(1usize << c.case.cfg.dims.1, grid.l_base_bits(), "the witness cube is not the box's P-rows");

        let (pacc, file) = a.prove(0x0001);
        let loc = a.locator(&file);
        let check = |f: &ProofFile| -> Result<(), String> {
            let acc = a.verify(f).map_err(|e| e.to_string())?;
            if acc == pacc { Ok(()) } else { Err("another outgoing accumulator".into()) }
        };
        check(&file).expect("the honest proof verifies");
        let t0 = Instant::now();
        let cov = sweep("S's stream", &file.stream, &Cells::stream(&loc, 0), Plan::Sample { random: 1, seed: 0xDE9 }, |b| {
            check(&ProofFile { stream: b.to_vec(), opened: file.opened.clone(), deferred: file.deferred.clone() })
        });
        cov.assert_sound();
        eprintln!("{} stream tampers refused in {:.1} s", cov.tried(), t0.elapsed().as_secs_f64());
        let t0 = Instant::now();
        // The nonce is the prover's at the grind's odds; one cap entry is
        // caught only when a query lands under it.
        let free = [morps_pcs::msg::PowNonce::TAG, morps_core::channel::Cap::TAG];
        let cov = lie_sweep("S's prover's lies", Plan::Sample { random: 0, seed: 0xDEA }, &free, || a.prove(0x0001).1, check);
        cov.assert_sound();
        eprintln!("{} lies refused in {:.1} s", cov.tried(), t0.elapsed().as_secs_f64());

        {
            let sched = a.pt.d.check.fold_schedule(0).expect("the folds' schedule");
            let scalar = morps_core::channel::Tag::FoldScalar as u8;
            assert_eq!(loc.count_in("v.stmt.folds", scalar), sched.scalars(), "the folds' segment is their schedule");
            assert!(!sched.groups().is_empty(), "no stream group");
            let own = [0, sched.rounds(0) - 1].map(|i| (sched.index(0, i, 0), "the level.system's fold"));
            let grouped = (0..sched.groups().len()).flat_map(|g| {
                let r = sched.group_rounds(g);
                [r.start, r.end - 1].map(|t| (sched.group_index(g, t), "a stream group"))
            });
            for (k, what) in own.into_iter().chain(grouped) {
                let at = loc.locate_in("v.stmt.folds", scalar, k).expect("the fold's scalar");
                let m = loc.reads().iter().position(|r| r.at == at).expect("the scalar's read");
                let (lied, sent) = lie(m, 0, F128::ONE, || a.prove(0x0001).1);
                assert_eq!(sent.locator().reads(), loc.reads(), "the prover's sends are the stream's reads");
                assert!(rejected_at(a.verify(&lied), "opening"), "{what}'s scalar {k}, lied, verified");
            }
        }
        {
            let shape = &c.sc().sc.shape;
            let first_point = shape.plan.widths.p.point(0);
            let nu = c.case.lowered.hashes.groups[0].query.point.len();
            for (j, what) in [(0, "α's first coordinate"), (nu - 1, "α's top coordinate")] {
                assert!(a.refused_over(Col::new(Block::P, first_point + shape.plan.cell[j])), "{what} committed off the child's challenge verified");
            }
        }

        let w = a.l.workload();
        let proved_over = |absorbed: &[Vec<Absorbed>], seed: u64| {
            let dense = dense_inputs(&c.case.lowered.hashes.lay, absorbed);
            let sc = a.sc();
            let bad = ProofWitness { inputs: absorbed, dense: &dense, aux: &c.aux, sc: &sc };
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| morps_core::honesty::dishonest(|| a.prove_with(&bad, seed)))) {
                Err(_) | Ok(Err(_)) => true,
                Ok(Ok((_, bad))) => rejected_at(a.verify(&bad), "opening"),
            }
        };
        let j = w.transcript(0).image.fixed.iter().position(|b| b[135] == 0x80).expect("some block closes a run");
        assert!(proved_over(&w.absorbed_reframed(0, |fixed| fixed[j][135] ^= 0x80), 0xF4A3), "a transcript with a changed framing byte (block {j}) verified");
        let levels = w.layout.groups[0].dims().path_levels as usize;
        let column = absorbed_with(w, |o| {
            let tag = w.layout.lay.classes[morps_iop::keccak::classes::LEAVES].tag;
            let Absorbed::Salted { bytes, salt, .. } = &o.leaves[0] else { panic!("leaf 0 is not salted") };
            let mut changed = bytes.clone();
            changed[0] ^= 1;
            o.leaves[0] = Absorbed::salted(tag, changed, *salt);
            let (pos, leaf) = (o.positions[0], o.leaves[0].digest());
            let node = &mut o.nodes[0];
            if pos & 1 == 0 {
                node.0 = leaf
            } else {
                node.1 = leaf
            }
            rehash_path(o, 0, levels);
        });
        let flipped = absorbed_with(w, |o| {
            let (l, r) = o.nodes[0];
            o.nodes[0] = (r, l);
            rehash_path(o, 0, levels);
        });
        for (absorbed, what) in [(column, "a changed opened column"), (flipped, "a flipped position bit")] {
            assert!(proved_over(&absorbed, 0x0FE2), "{what} verified");
        }
    });
}

/// **A child's deferred outputs answer to the objects its calls name**
/// (`docs/recursion.md` §4): a level whose object is not the one the
/// child's output was the value of — one bit of a deferred vector the child
/// contracts, flipped — refuses, whichever side holds the wrong one: a
/// verifier holding it refuses the honest proof, and a prover holding it
/// makes a proof the honest verifier refuses.
#[test]
fn a_childs_output_that_is_not_its_objects_value_is_refused() {
    use morps_iop::keccak::region::fixed::FixedLeaf;
    with_again(|a| {
        let c = a.pt.c;
        let (_, file) = a.prove(0x0E1);
        let _ = a.verify(&file).expect("the honest proof verifies");
        // The child's files with the first bit the first contraction reads
        // flipped, so the contraction moves and nothing else does.
        let f = &a.l.workload().children[0].files;
        let calls = c.owed_calls();
        let call = calls.iter().find(|x| x.id == morps_iop::keccak::leaf::FIXED_CONTRACT).expect("the child contracts a vector");
        let k = f.file.iter().position(|v| v.digest == call.digest).expect("its vector");
        let leaf = FixedLeaf::of_call(&f.file[k], &call.param).expect("its accessors");
        let (_, h) = leaf.high.cells().next().expect("a box");
        let (_, cell) = leaf.pieces[0].cells().next().expect("a piece");
        let mut vectors = f.file.to_vec();
        vectors[k].bits_mut().flip((h << 12) | cell);
        let below = match &f.below {
            Below::Base => Below::Base,
            Below::Groups(groups, stacked) => Below::Groups(
                groups.iter().map(|b| morps_snark::recursion::honest::BelowGroup { role: b.role, sc: b.sc.clone(), files: b.files.clone() }).collect(),
                stacked.clone(),
            ),
        };
        let off = ChildFiles {
            unpack: f.unpack.clone(),
            cfg: f.cfg.clone(),
            file: vectors.into(),
            code: f.code,
            system: f.system.clone(),
            below,
            tables: Default::default(),
        };
        off.with(&calls, |owed| {
            let check = c.statement(owed);
            let d = morps_snark::recursion::proof::Deployed { check: &check, ..a.pt.d };
            let dshape = d.derived::<Pads>(&c.pcs).map(|d| d.shape).expect("the level lays out");
            let tape = compiled_of(&d, &c.pcs, &dshape);
            let verdict = verify_proof::<Pads>(&c.pcs, &d, &dshape, (&tape, &a.l.workload().key), Keyed::new(LABEL, &a.key()), &file);
            assert!(rejected_at(verdict, "opening"), "a verifier whose contracted vector is one bit off accepts the child's output");
            let mut p = Prover::keyed(Keyed::new(LABEL, &a.key()), Plain);
            let (cc, sc) = (a.pt.c, a.sc());
            let w = ProofWitness { inputs: &cc.inputs, dense: &cc.dense, aux: &cc.aux, sc: &sc };
            let (_, bad) =
                morps_core::honesty::dishonest(|| prove_proof::<Pads>(&c.pcs, &d, &dshape, a.pt.fold, &w, morps_hash::prg::ProverSeed::pinned(0x0E2), &mut p))
                    .expect("a prover over the wrong object still proves");
            assert!(rejected_at(a.verify(&bad), "opening"), "a proof over the wrong object is accepted");
        })
        .expect("the child's objects");
    });
}

/// **A child's committed state is the one it absorbed** (`docs/recursion.md`
/// §7.2, §8): the child's state cells, committed in its parent's block, are
/// tied by zero rows to the state its transcript absorbed, and scaled by
/// `1 + v` by its nulled rows. `S`'s depth-3 proof, which absorbed the null
/// state, fills as a real child and as a dummy; with a state cell moved its
/// witness holds neither way, and a parent over it is refused by its own
/// verifier ([`refused_by_its_verifier`]).
#[test]
fn a_childs_state_is_the_one_it_absorbed() {
    let Chain { key, proof, .. } = chain();
    let mut child = child_again(proof);
    let widths = child.plan.widths;
    let fill = |child: &Child, live| {
        let mut z = child.z().to_vec();
        z[widths.at(Col::new(Block::P, widths.p.flag())) as usize] = live;
        child.gates(&z)
    };
    fill(&child, F128::ONE).expect("the child fills as a real one");
    fill(&child, F128::ZERO).expect("the child of the null state fills as a dummy");
    let at = widths.at(Col::new(Block::P, morps_core::channel::KEY_ELEMS as u32)) as usize;
    child.z_mut()[at] += F128::ONE;
    assert!(matches!(child.gates(child.z()), Err(e) if e.ends_with("does not vanish")), "a committed state that is not the absorbed one holds");
    refused_by_its_verifier("a child whose committed state is not its absorbed one", &|| {
        proof_in_verified(workload_over([child.clone()], LABEL, key, NULL_STATE), proof, F128::ONE)
    });
}

/// **`S`'s verifier never contracts the Keccak map**, nor the child's
/// Encode matrix — the rule that the recursive verifier must not evaluate
/// the 4,096-cell map `m` or the encoder, enforced on the key's tape.
///
/// Every leaf call that names `keccak.m` is a deferred evaluation of the
/// map — `level.matrix_mle` on a matrix the tape declares deferred, the map's
/// own accumulation's terminal, which the SC consumer's child's owed claim
/// on the map joins (`docs/recursion.md` §4.3) — and no call reads the
/// child's code as a matrix. That check rules out a contraction. The
/// verifier's multiplications are then held to a budget, [`MUL_BOUND`],
/// printed with each consumer's own walk beside it ([`consumer_muls`]).
#[test]
fn s_verifier_never_contracts_the_keccak_map() {
    use morps_iop::keccak::cart::KECCAK_M_HASH;
    let measured = with_again(|a| {
        let tape = a.l.tape();
        let on_map: Vec<&str> = tape.calls.iter().filter(|call| tape.matrix_of(call) == Some(&KECCAK_M_HASH)).map(|call| call.id.as_str()).collect();
        assert_eq!(on_map, ["level.matrix_mle"; 1], "the calls on keccak.m");
        assert!(tape.deferred.contains(&KECCAK_M_HASH), "the map is not deferred");
        let child = &a.l.workload().children[0].files.code;
        let code = morps_core::code::OpeningCode::new(child.log_encode_len, child.log_row_len).expect("the child's code");
        assert!(!tape.deferred.contains(&morps_core::query::Code::matrix(&code)), "the child's code is deferred");
        let audit = morps_core::audit::audit_with_calls(tape);
        let file = a.l.proof();
        let own = consumer_muls(a, &a.locator(file), file);
        assert!(own.iter().sum::<usize>() <= audit.muls, "the consumers cost more than the level");
        eprintln!(
            "S's verifier: {} multiplications, {} squares, {} nodes, {} leaf calls; the consumers' own walks {:?} (query, path, SC), the rest {}",
            audit.muls,
            audit.sqs,
            audit.nodes,
            tape.calls.len(),
            own,
            audit.muls - own.iter().sum::<usize>(),
        );
        audit.muls
    });
    assert!(measured <= MUL_BOUND, "{measured} multiplications, over the bound of {MUL_BOUND}");
}

/// **`S`'s verifier's multiplication budget**: the whole compiled tape's
/// multiplications — the `p` program, the system's verifier and the
/// opening's row half (`morps_core::audit::audit_with_calls`). A budget, not
/// a guard: [`s_verifier_never_contracts_the_keccak_map`]'s leaf-call check
/// rules out a contraction; the bound catches a change that makes the
/// verifier cost more without saying so.
const MUL_BOUND: usize = 8_500;

/// **The SC consumer's riders as `loc` reads them**: the scalars a shared
/// round carries (the last Hadamard round's, which carries no `ũ` scalar:
/// one child, so it is a shared round past the first `ν_c`), and the short
/// sumcheck's, a round.
fn sc_riders(a: &Again<'_>, loc: &morps_core::wire::Locator) -> (usize, usize) {
    let shape = &a.pt.c.sc().sc.shape;
    assert!(shape.arity == 1 && shape.row.nu_c < shape.nu, "one child, and a shared round without ũ scalars");
    let (rounds, short) = (loc.mark_at("v.sc.rounds").expect("the SC rounds"), loc.mark_at("v.sc.short").expect("the short sumcheck"));
    let reads: Vec<_> = loc.reads().iter().filter(|r| (rounds..short).contains(&r.at)).collect();
    let landing = reads.iter().position(|r| r.tag == morps_core::channel::Tag::ClaimedSum as u8).expect("the landing");
    let last = reads[..landing].iter().rposition(|r| r.tag == morps_core::channel::Tag::GateRound as u8).expect("a Hadamard round");
    let scalar = morps_core::channel::Tag::FoldScalar as u8;
    let per_round = reads[last..landing].iter().filter(|r| r.tag == scalar).count();
    let short_rounds = loc.count_in("v.sc.short", morps_core::channel::Tag::RoundPair as u8);
    (per_round, loc.count_in("v.sc.short", scalar) / short_rounds)
}

/// **Each consumer's own walk, traced**: the multiplications its check
/// costs the verifier, reading `file`'s stream from the consumers' first
/// message — the level's first after its cap — in consumer order. It counts
/// the consumer's own relations only.
fn consumer_muls(a: &Again<'_>, loc: &morps_core::wire::Locator, file: &ProofFile) -> Vec<usize> {
    use morps_core::sym::Arith;
    use morps_core::trace::{Trace, Traced};
    use morps_snark::recursion::consumer::{Consumer, check_consumers};
    use morps_sumcheck::fold::RiderIn;
    let consumers = &a.pt.c.case.lowered.steps;
    // The claims riding the SC consumer, as many as its wire carries
    // scalars for, at stand-in points: only their count moves the cost.
    let shape = &a.pt.c.sc().sc.shape;
    let (n_all, n_rest) = sc_riders(a, loc);
    type Tf = morps_core::sym::Fixed<Traced>;
    let riders: Vec<RiderIn<Tf>> = (0..n_all - n_rest).map(|_| RiderIn { betas: vec![Tf::zero(); 2 + shape.nu], sigma: Tf::zero() }).collect();
    let rest: Vec<morps_core::claim::MatClaim<Tf>> = (0..n_rest)
        .map(|_| {
            let betas = vec![Tf::zero(); 2 + shape.nu + shape.rest.nu_cols()];
            morps_core::claim::MatClaim::tensor(morps_core::claim::MatPoint::from_betas(betas, shape.rest.nu_cols()), Tf::zero())
        })
        .collect();
    // A consumer's cost is its prefix's less the prefix before it: the SC
    // consumer reads the query check's ξ, so it only runs after it.
    let prefix = |k: usize| -> usize {
        let consumers_at = 2 * 16 * a.pt.c.pcs.commitment_len();
        let mut tv = Verifier::new(b"s-consumer-cost", Trace::new(), ProofReader::new(&file.stream[consumers_at..]));
        // The SC consumer's committed block as the level's recording reads
        // it: committed cells. No cap read on this suffix of the stream.
        let block: Vec<Tf> = (0..shape.block_len() as u32)
            .map(|k| morps_core::sym::assume_fixed(morps_core::sym::Domain::z_cell(tv.domain_mut(), k).expect("a z cell")))
            .collect();
        let step = consumers.iter().find_map(|c| match c {
            Consumer::Query(s) => Some(s),
            _ => None,
        });
        let alphas = vec![shape.challenges_of(&block, &step.expect("a query step").alphas).expect("the fold's α are point cells")];
        let joins = Default::default();
        let public: Vec<Tf> = tv.key().into_iter().chain(tv.state()).collect();
        let sc = morps_snark::recursion::consumer::ScChecking { block: &block, public: &public, alphas: &alphas, riders: &riders, rest: &rest, joins: &joins };
        let got = check_consumers(&mut tv, &a.pt.c.case.lowered.hashes, &consumers[..k], std::slice::from_ref(&sc)).expect("the consumers record");
        let dom = tv.domain_mut();
        for cl in got.preimages.claims.iter().chain(&got.hashes.claims) {
            dom.output(cl.value.get());
        }
        for m in &got.sc {
            dom.output(m.views.value.get());
            dom.output(m.rest.eval.get());
        }
        morps_core::audit::audit(&tv.into_domain().take_tape()).muls
    };
    let totals: Vec<usize> = (0..=consumers.len()).map(prefix).collect();
    totals.windows(2).map(|w| w[1] - w[0]).collect()
}

/// **A named message moved is refused** (`docs/proof-format.md` §5.5):
/// `S`'s depth-3 proof proved again, one element of one message moved by one
/// — in each consumer's wire, the pipeline's, the statement's folds, the
/// lincheck's, the system's — each message found by its tag in the segment
/// the verifier's phase mark opens, and rejected by a relation.
#[test]
fn a_named_message_moved_is_refused() {
    use morps_core::channel::Tag;
    with_again(|a| {
        let (_, file) = a.prove(0x0001);
        let loc = a.locator(&file);
        let tail = morps_core::channel::RoundPair::TAG;
        let at_in = |mark: &str, tag: u8, j: usize| loc.locate_in(mark, tag, j).unwrap_or_else(|| panic!("{mark} reads no message {j} of {tag:#04x}"));
        let at = |tag: u8, j: usize| loc.locate(tag, j).unwrap_or_else(|| panic!("no message {j} of {tag:#04x}"));
        // `y_hid`, the system's last message; phase two's last round before it.
        let y_hid = at_in("v.level.end", Tag::Scalar as u8, 0);
        // (what, the message's byte offset, the element moved)
        let edits: [(&str, usize, usize); 17] = [
            ("the query consumer's first sum", at_in("v.consumer.query", Tag::ClaimedSum as u8, 1), 0),
            ("the path consumer's first round", at_in("v.consumer.path", tail, 0), 1),
            ("the SC consumer's landing A", at_in("v.sc.rounds", Tag::ClaimedSum as u8, 0), 0),
            ("the SC consumer's landing C", at_in("v.sc.rounds", Tag::ClaimedSum as u8, 2), 0),
            ("the SC consumer's landing P", at_in("v.sc.rounds", Tag::ClaimedSum as u8, 3), 0),
            ("the split's σ_X", at_in("region.split", Tag::ClaimedSum as u8, 0), 0),
            ("the X value", at_in("region.x_value", Tag::ClaimedSum as u8, 0), 0),
            ("a χ layer's slices", at(Tag::Slices as u8, 3), 2),
            ("a χ layer's ninth dense round", at(Tag::DenseTail as u8, 7 * 9 + 8), 2),
            ("the output layer's slice", at(Tag::Slices as u8, 0), 0),
            ("the witness layer's leaf", at(Tag::WitnessLeaf as u8, 0), 0),
            ("a statement fold's scalar", at_in("v.stmt.folds", Tag::FoldScalar as u8, 0), 0),
            ("the lincheck's evaluation", at_in("v.level.lincheck", Tag::Scalar as u8, 0), 0),
            ("the system's first round", at_in("v.level.end", Tag::GateRound as u8, 0), 1),
            ("the system's landing a", at_in("v.level.end", Tag::SystemLanding as u8, 0), 1),
            ("the system's last round", y_hid - 32, 0),
            ("the system's y_hid", y_hid, 0),
        ];
        assert_eq!(
            loc.locate_in("v.level.end", Tag::RoundPair as u8, a.l.compiled_shape().level.layout.u.n_y - 1),
            Some(y_hid - 32),
            "phase two's last round is before y_hid"
        );
        for (what, at, element) in edits {
            let verdict = a.verify(&moved(&file, at, element));
            assert!(matches!(verdict, Err(morps_core::VerifyError::Reject { .. })), "{what}: moved: {verdict:?}");
        }
    });
}

/// **A real hiding child's salted leaves are laid out as the hash salts
/// them, byte for byte**: the child is `S`'s depth-3 proof, its layout read
/// off the key's tape (`HashLayout::of`). The leaf is the PCS's: it commits
/// over the region's row box, so the leaf the commitment hashes can be
/// shorter than the shape's layout says; the layout's leaf class must count
/// the blocks the hash runs, and its tree must be the shape's. The short
/// case is `region::fixed`'s
/// `a_short_salted_leaf_is_claimed_as_the_hash_extends_it`.
///
/// The leaves are then hashed as the child's commitment hashes them,
/// [`Absorbed::salted`] with random payloads and salts, and checked three
/// ways against the layout:
///
/// * the absorbed bytes are the hash stack's own salted leaf
///   (`morps_hash::framed` with the FIPS close) and the digest is
///   `morps_hash::hash_leaf_salted`'s;
/// * every fixed-bytes cell the layout claims about a real leaf holds its
///   constant on the real witness's `Preimages`, and the claimed cells are
///   exactly the leaf's cells less its payload bytes and its two salt
///   lanes;
/// * the fixed claims about the leaves, stated at random points, are true
///   of the tables built from that witness.
#[test]
fn a_hiding_childs_salted_leaves_are_laid_out_as_the_hash_salts_them() {
    use morps_iop::keccak::classes::LEAVES;
    use morps_iop::keccak::keccak_f;
    use morps_iop::keccak::layout::{STATE_VARS, rate_bit_cell};
    use morps_iop::keccak::region::fixed::{prove_fixed, specs, vectors};
    use morps_iop::keccak::region::layout::{HashLayout, Side};
    use morps_iop::keccak::region::tables::HashTables;

    const RATE: usize = morps_hash::RATE;
    const MESSAGE_RATE: usize = morps_hash::MESSAGE_RATE;

    let l = &chain().proof;
    let c = l.case();
    let layout = c.pcs.layout();
    assert_eq!(layout.salt_bytes, morps_hash::SALT_BYTES, "the child is hiding");
    let h = HashLayout::of(l.tape(), Keyed::new(LABEL, &l.workload().public()), 1).expect("the child's transcript places");
    assert_eq!(h.groups[0].dims(), morps_snark::recursion::case::opening_commitment(&c.pcs).dims, "the tree is the shape's");
    let leaf = &h.lay.classes[LEAVES];
    assert_eq!(leaf.salt, Salt::Salted, "the leaf class is salted");
    assert_eq!(leaf.payload_len, layout.leaf_symbol_bytes(), "the leaf is the committed symbols");
    assert_eq!(leaf.real, c.pcs.n_queries(), "one leaf a query");
    assert_eq!(leaf.blocks as u64, morps_hash::salted_permutations(leaf.payload_len), "the hash's count");
    eprintln!(
        "S's leaf is {} bytes over {} blocks, {} leaves; {} path levels; nu = {}",
        leaf.payload_len,
        leaf.blocks,
        leaf.real,
        h.groups[0].dims().path_levels,
        h.lay.nu
    );
    for region in h.ids() {
        assert_eq!(h.expressible(region), h.local_bits(region).is_ok(), "{}", h.spec(region).name);
    }
    assert!(h.expressible(h.groups[0].reads.payload), "PCS.Cols");

    // The real witness: salted leaves, and random payloads elsewhere. The
    // transcript is a stand-in chain of the placed calls (a block that
    // opens one: the previous digest past the opening, random filled
    // slots, the framing in lane 16, zero capacity; a block inside one: a
    // random payload and the framing XORed in); nothing below reads it.
    let bytes = |seed: u64, n: usize| -> Vec<u8> {
        let mut s = morps_core::testing::Xorshift(seed | 1);
        (0..n).map(|_| (s.word() >> 24) as u8).collect()
    };
    let tr = &h.lay.classes[morps_iop::keccak::classes::TRANSCRIPT];
    let stand_in = {
        use morps_core::absorb::Input;
        let mut r = morps_core::testing::SplitMix(0xC41D);
        let mut st = morps_iop::keccak::State::default();
        let mut out = Vec::with_capacity(tr.blocks);
        for (j, b) in tr.calls.iter().enumerate() {
            let fresh = match b.input {
                Input::Opens { slots } => {
                    let digest = st;
                    st = morps_iop::keccak::State::default();
                    let from = if j == 0 { 0 } else { 4 };
                    for &l in &morps_iop::keccak::Lane::ALL[..from] {
                        st[l] = digest[l];
                    }
                    from..2 * slots
                }
                Input::Continues => 0..16,
            };
            for l in fresh {
                st[morps_iop::keccak::Lane::ALL[l]] ^= r.word();
            }
            st[morps_iop::keccak::Lane::ALL[16]] ^= b.side;
            out.push(st);
            st = keccak_f(st);
        }
        out
    };
    let salt_of = |i: usize| -> [u8; 16] { bytes(0x5A17 ^ i as u64, 16).try_into().expect("sixteen bytes") };
    let absorbed: Vec<Vec<Absorbed>> = h
        .lay
        .classes
        .iter()
        .enumerate()
        .map(|(ci, r)| {
            (0..r.real)
                .map(|i| {
                    if ci == morps_iop::keccak::classes::TRANSCRIPT {
                        return Absorbed::States(stand_in.clone());
                    }
                    let body = bytes(0xC41D ^ ((ci as u64) << 16) ^ i as u64, r.payload_len);
                    match r.salt {
                        Salt::Salted => Absorbed::salted(r.tag, body, salt_of(i)),
                        Salt::Unsalted => Absorbed::payload(r.tag, body),
                    }
                })
                .collect()
        })
        .collect();
    let (states, digests) = witness_states(&h.lay, &absorbed);

    // 1. The absorbed bytes are the hash stack's salted leaf.
    for (i, a) in absorbed[LEAVES].iter().enumerate() {
        let Absorbed::Salted { bytes: body, salt, .. } = a else { panic!("leaf {i} is not salted") };
        let mut want = morps_hash::framed(leaf.tag, body, Some(salt));
        let off = want.len() % RATE;
        want.resize(leaf.blocks * RATE, 0);
        want[(leaf.blocks - 1) * RATE + off] ^= 0x06;
        want[leaf.blocks * RATE - 1] ^= 0x80;
        let got: Vec<u8> = a.rate_blocks().expect("a payload hash").concat();
        assert_eq!(got, want, "leaf {i}'s absorbed bytes");
        assert_eq!(digests[LEAVES][i], morps_hash::hash_leaf_salted(salt, body), "leaf {i}'s digest");
    }

    // 2. Every claimed leaf cell holds its constant on the witness, and the
    //    claimed cells are the leaf's cells less payload and salt.
    let tables = HashTables::new(h.clone().into(), morps_iop::keccak::witness::Permuted::new(&states));
    let pre = |inst: usize, cell: usize| tables.bit(Side::Preimages, (inst << STATE_VARS) | cell);
    for (i, a) in absorbed[LEAVES].iter().enumerate() {
        for (j, block) in a.rate_blocks().expect("a payload hash").iter().enumerate() {
            let inst = leaf.base + j * leaf.hashes + i;
            let x = states[inst];
            let prev = if j == 0 { Default::default() } else { keccak_f(states[inst - leaf.hashes]) };
            for l in 0..17 {
                let want = u64::from_le_bytes(block[8 * l..8 * l + 8].try_into().expect("a lane"));
                assert_eq!(x.lanes()[l] ^ prev.lanes()[l], want, "leaf {i} block {j} lane {l}");
            }
            for p in 0..8 * RATE {
                assert_eq!(pre(inst, rate_bit_cell(p / 8, p % 8)), (block[p / 8] >> (p % 8)) & 1 == 1);
            }
        }
    }
    let all = specs(&h);
    let mut claimed = vec![std::collections::BTreeSet::new(); leaf.blocks];
    for s in all.iter().filter(|s| s.class == LEAVES) {
        for (_, inst) in s.high.cells() {
            let (i, j) = ((inst - leaf.base) % leaf.hashes, (inst - leaf.base) / leaf.hashes);
            assert!(i < leaf.real && j < leaf.blocks, "{}: a real leaf's block", s.name());
            for piece in &s.pieces {
                for (local, cell) in piece.cells() {
                    assert_eq!(pre(inst, cell), s.constant.get(local), "{} at leaf {i} block {j} cell {cell}", s.name());
                    claimed[j].insert(cell);
                }
            }
        }
    }
    let salt_lanes = leaf.salt.lanes(leaf.blocks);
    for (j, cells) in claimed.iter().enumerate() {
        let payload_bytes = leaf.payload_len.saturating_sub(j * MESSAGE_RATE).min(MESSAGE_RATE);
        let mut want = std::collections::BTreeSet::new();
        for p in 0..8 * 200 {
            let (byte, bit) = (p / 8, p % 8);
            let is_payload = byte < payload_bytes;
            let is_salt = salt_lanes.contains(&j) && (MESSAGE_RATE..RATE).contains(&byte);
            if !is_payload && !is_salt {
                want.insert(rate_bit_cell(byte, bit));
            }
        }
        let missing: Vec<usize> = want.difference(cells).copied().collect();
        let extra: Vec<usize> = cells.difference(&want).copied().collect();
        assert!(
            missing.is_empty() && extra.is_empty(),
            "leaf block {j}: {} cells unclaimed (from {:?}), {} claimed past the shape (from {:?})",
            missing.len(),
            missing.first(),
            extra.len(),
            extra.first()
        );
    }

    // The dense layout drops what the class says is fixed; packing checks
    // the real witness against that.
    let dl = morps_iop::keccak::dense::DenseLayout::with_transcript(&h.lay, morps_iop::keccak::classes::TRANSCRIPT);
    morps_iop::keccak::dense::pack(&dl, &dense_inputs(&h.lay, &absorbed), &morps_iop::keccak::live::Live::ones(1, 0))
        .unwrap_or_else(|e| panic!("the dense layout of the child: {e}"));

    // 3. The claims themselves, at the points a run would squeeze.
    let mut pf = Prover::new(b"s-child-fixed", Plain);
    let carried = prove_fixed(&mut pf, &h, &vectors(&h), &morps_iop::keccak::live::Live::ones_of(&h.lay));
    let mut names = Vec::new();
    for (s, claim) in all.iter().zip(&carried) {
        if s.class == LEAVES {
            claim.check(&tables).unwrap_or_else(|e| panic!("{}: {e}", s.name()));
            names.push(s.name());
        }
    }
    // At least the capacity, block 0's side lane and the closing block's.
    eprintln!("the leaf claims: {names:?}");
    assert!(names.len() >= 3, "{} leaf claims", names.len());
}

/// **`S`'s proof file from disk, decided, and §10's negative table
/// refused** (`docs/proof-format.md` §3.6, §4, §10;
/// `docs/verifier-artifact-format.md` §10): the depth-3 proof's file beside
/// keygen's entry in a directory. Every deferred evaluation of the key's
/// tape declares its matrix; a decider over the directory alone refuses a
/// key it never admitted and a public item neither a key nor a key and a
/// state; its relations are the native verifier's rows, honest and at a
/// sample of moved elements; one of its outputs moved moves the
/// accumulator; the views' claim, read as an undeclared lift, is refused;
/// an artifact stored under another name than its hash is refused; the
/// file's digest is the KAT ([`S_PROOF_FILE_KAT`]); and §10's table is
/// refused on the bytes ([`disk_negatives`]).
#[test]
fn s_proof_file_from_disk_is_decided_and_section_10_is_refused() {
    use morps_artifact::leaf::ROW_HALF_IDS;
    let Chain { key, proof: l, .. } = chain();
    let art = l.art().artifact();
    for call in &art.tape.calls {
        if !ROW_HALF_IDS.contains(&call.id.as_str()) && ![morps_core::leaf::COEFF_MLE, morps_core::leaf::SENT_MLE].contains(&call.id.as_str()) {
            assert!(call.matrix.is_some(), "{} declares no matrix", call.id);
        }
    }
    // The table is the level's matrices, its own `level.system`, its
    // vectors, the opening's constant map, the code its query half reads
    // and the objects its child owes claims on.
    let c = l.case();
    let pl = c.pcs.layout();
    let code = morps_core::code::OpeningCode::new(pl.log_domain, morps_core::mle::log2_ceil(pl.msg_len())).expect("the level's code");
    let mut declared: Vec<[u8; 32]> = c.case.cfg.digests.clone();
    declared.push(morps_core::query::Code::matrix(&code));
    declared.push(l.compiled_shape().level.system_hash);
    declared.extend(c.case.lowered.fixed.iter().map(|v| v.digest));
    declared.push(morps_artifact::leaf::untwisted_duals_hash());
    declared.extend(c.owed_calls().iter().map(|call| call.digest));
    declared.sort();
    declared.dedup();
    let mut table = art.tape.matrices.clone();
    table.sort();
    assert_eq!(table, declared, "the table is the level's matrices, vectors and system, the duals, the code and the child's objects");
    let dir = Scratch::new("s-from-disk");
    let mut files = cache::kept(&keygen_cached::<1, Pads>());
    let bytes = l.file().expect("the proof writes");
    files.insert(format!("depth-3.{}", morps_artifact::file::PROOF_EXT), &bytes);
    cache::write(dir.dir(), &files).expect("the entry writes");
    let mut read = morps_decider::Dir::read(dir.dir()).expect("the directory reads");
    let mut disk = Decider::new(MatrixStore::from_files(std::mem::take(&mut read.carts)).expect("the entry's store"), morps_snark::recursion::leaf_table());
    assert_eq!(disk.admit_dir(&read).expect("the entry's family admits"), vec![*key]);
    let public = l.workload().public();
    assert!(
        matches!(disk.run_proof(&[0x5A; 32], Keyed::new(LABEL, &public), l.proof()), Err(morps_decider::Error::UnknownArtifact(_))),
        "an artifact the decider never admitted was run"
    );
    assert_eq!(
        disk.run_proof(&l.art().hash, Keyed::new(LABEL, &public[..40]), l.proof()).err(),
        Some(morps_decider::Error::File(morps_artifact::file::FileError::Public(40))),
        "a public item neither a key nor a key and a state"
    );
    let (decided, _) = disk.run_proof(&l.art().hash, Keyed::new(LABEL, &public), l.proof()).expect("the decider decides S");
    // The relations section is the native verifier's rows (`docs/zk-pads.md`
    // §5.5), honest and at a sample of moved elements.
    with_proof_parts(l.workload(), l.case(), |pt| {
        let ctx = pt.d.context(l.compiled_shape());
        let native =
            |f: &ProofFile| morps_snark::native_relations::<morps_artifact::mode::Pads, _, _>(&pt.c.pcs, &ctx, (&art.tape, key), Keyed::new(LABEL, &public), f);
        assert!(decided.rows == native(l.proof()).expect("the native walk"), "the relations are the native rows");
        for i in (0..l.proof().stream.len() / 16).step_by(47) {
            let mut bad = l.proof().clone();
            bad.stream[i * 16] ^= 1;
            match (disk.walk(&l.art().hash, Keyed::new(LABEL, &public), &bad), native(&bad)) {
                (Ok((run, _)), Ok(rows)) => assert!(run.rows == rows, "element {i} moved: the relations are the native rows"),
                (Err(_), Err(_)) => {}
                _ => panic!("element {i} moved: the two walks disagree on running"),
            }
        }
    });
    let (cfg, acc, walked) = (&l.case().case.cfg, l.acc(), l.compiled_shape());
    for j in [0, walked.source.tape().expect("the source decodes").outputs.len() - 2] {
        let mut moved = decided.outputs.clone();
        moved[j] += F128::ONE;
        assert_ne!(&walked.accumulator_at(cfg, &moved).expect("the outputs fit the run"), acc, "output {j} moved");
    }
    // The views' claim is the one wider than its file; read at its own
    // cubes it is refused, not re-read as a lift.
    let views_at = l.case().sc().index.views;
    let views = &acc.claims[views_at];
    let file = morps_decider::leaf::cubes(disk.store(), &cfg.digests[views_at]).expect("the store holds V");
    assert!(views.at.cols().len() > file.1, "the views' claim is at the witness cube");
    let own = morps_decider::leaf::mle(disk.store(), &cfg.digests[views_at], morps_core::claim::Placement::Own, views.at.rows(), views.at.cols());
    assert!(matches!(own, Err(morps_decider::Error::Shape { .. })), "an undeclared lift is refused");
    // An artifact stored under another name than its hash.
    let name = morps_artifact::file::artifact_file_name(&l.art().hash);
    dir.put(&format!("misnamed.{}", morps_artifact::file::ARTIFACT_EXT), &files.0[&name]);
    assert!(
        matches!(disk.admit_dir(&morps_decider::Dir::read(dir.dir()).expect("the directory reads")), Err(morps_decider::Error::BadArtifact(_))),
        "an artifact under another name than its hash was admitted"
    );
    let got = morps_field::hex::encode(&morps_cart::file_digest(&bytes));
    eprintln!("S's depth-3 proof file KAT: {got} ({} B)", bytes.len());
    S_PROOF_FILE_KAT.assert_eq(&got);
    disk_negatives(
        &disk,
        Expected { label: LABEL, params: &[], state: State::Is(l.state()), role: morps_decider::RoleId(0) },
        &art,
        l.case().pcs.commitment_len(),
        &bytes,
    );
}

/// **`S`'s proof file's KAT** (`docs/proof-format.md` §10): the SHA3-256 of
/// the depth-3 proof's file. It moves when the wire moves;
/// [`s_proofs_are_pinned`] moves when the stream does, so a trailer-only
/// change moves this and not that.
const S_PROOF_FILE_KAT: expect_test::Expect = expect!["c36e9260408a4c3c06818e0f72261ec10f8013bff1e0ac422a80b3262b547818"];

/// **§10's negative table, on a file's bytes, through the decider**
/// (`docs/proof-format.md` §4, §10): each mutation of `bytes` refused, by
/// the rule the table names. The file's own refusals come back as
/// [`morps_decider::Error::File`] before anything runs; an artifact the
/// decider never admitted, as `UnknownArtifact`; the rest, which parse, by
/// the run — the sponge, the Merkle check, the query phase's shape. (A
/// `P`-row symbol off `P` has no byte form, so it never reaches a disk.)
fn disk_negatives(disk: &Decider, expected: Expected<'_>, art: &morps_artifact::artifact::Artifact<morps_artifact::mode::Pads>, cap_len: usize, bytes: &[u8]) {
    use morps_artifact::file::FileError;
    use morps_decider::Error;
    let shape = art.file_shape().expect("the shape");
    let (header, file) = ProofFile::parse(bytes, &shape).expect("the file parses");
    let head = header.byte_len();
    let count = head + shape.stream_bytes();
    let n = file.opened.columns().len();
    let column = 16 + shape.payload_bytes();
    let siblings = count + 4 + n * column;
    let refused = |b: &[u8]| disk.decide(b, expected).err();
    // Cut at every section boundary and inside each section: the header's
    // fields, the stream, the count, a column and the siblings.
    let mut at = 0;
    let header_cuts = header.fields().map(|(_, len)| {
        at += len;
        [at - len, at - len + 2]
    });
    let cuts = [head - 1, head, head + 17, count - 1, count, count + 2, count + 4, count + 4 + column / 2, siblings, siblings + 31, bytes.len() - 1];
    for cut in header_cuts.into_iter().flatten().chain(cuts) {
        let got = refused(&bytes[..cut]);
        assert!(
            matches!(got, Some(Error::File(FileError::Magic | FileError::Truncated(_) | FileError::Tail { .. } | FileError::Deferred { .. }))),
            "cut at {cut} of {}: {got:?}",
            bytes.len()
        );
    }
    let mut long = bytes.to_vec();
    long.push(0);
    assert!(matches!(refused(&long), Some(Error::File(FileError::Deferred { count, got })) if got == 16 * count as usize + 1), "a trailing byte");
    let mut other = bytes.to_vec();
    other[header.offset(HeaderField::Artifact)] ^= 1;
    assert!(matches!(refused(&other), Some(Error::UnknownArtifact(_))), "another artifact");
    let flipped = |at: usize| {
        let mut b = bytes.to_vec();
        b[at] ^= 1;
        b
    };
    assert_eq!(refused(&flipped(count - 8)), Some(Error::File(FileError::Nonce)), "the nonce's high half");
    for bad in [0, shape.n_queries + 1] {
        let mut b = bytes.to_vec();
        b[count..count + 4].copy_from_slice(&(bad as u32).to_le_bytes());
        assert_eq!(refused(&b), Some(Error::File(FileError::Count(bad))), "n = {bad}");
    }
    // `n` one below the derived count, the file cut to match: it parses,
    // and the query phase refuses its shape.
    let l = shape.path_len();
    let fewer = ProofFile {
        stream: file.stream.clone(),
        opened: morps_core::query::Opened::from_parts(
            file.opened.columns().take(n - 1).map(|(salt, sym)| (*salt, sym.to_vec())).collect(),
            file.opened.siblings()[..(n - 1) * l].to_vec(),
        ),
        deferred: file.deferred.clone(),
    };
    let cut = fewer.write(&header, &shape).expect("a count one below writes");
    assert!(matches!(refused(&cut), Some(Error::Verify(_))), "a count one below the derived one");
    assert!(matches!(refused(&flipped(header.offset(HeaderField::Public))), Some(Error::Key { .. })), "a key byte of the public item");
    // **Two adjacent messages of different kinds exchanged**: the same
    // length, so the file still parses — the first such pair after the cap
    // whose bytes differ. The verifier absorbs each under the tag its own
    // schedule names, the challenges move, and the decider refuses.
    let loc = morps_core::wire::Locator::new(&art.tape.schedule(), &[]);
    let reads = loc.reads();
    let end = |r: &morps_core::wire::Read| r.at + 16 * r.arity as usize;
    let stream = &bytes[head..count];
    let i = (cap_len..reads.len() - 1)
        .find(|&i| reads[i].tag != reads[i + 1].tag && stream[reads[i].at..end(&reads[i])] != stream[reads[i + 1].at..end(&reads[i + 1])])
        .expect("two adjacent messages of different kinds");
    let mut swapped = bytes.to_vec();
    swapped[head + reads[i].at..head + end(&reads[i + 1])].rotate_left(16 * reads[i].arity as usize);
    for (b, what) in [
        (swapped, "two adjacent messages of different kinds exchanged"),
        (flipped(head + reads[cap_len].at + 3), "the first stream element after the cap"),
        (flipped(head + 16 * cap_len / 2), "a cap element"),
        (flipped(count + 4), "a salt byte"),
        (flipped(count + 4 + 16 + column / 2), "a payload byte"),
        (flipped(siblings), "a sibling byte"),
        (flipped(siblings + 32 * n * l - 1), "the last sibling's last byte"),
    ] {
        assert!(matches!(refused(&b), Some(Error::Verify(_))), "{what}, and the file decided");
    }
    // A label or state byte moved: not the caller's, so refused before the
    // run; and, asked for as the header names it, refused by the run.
    let label = flipped(head - 1);
    assert!(matches!(refused(&label), Some(Error::Label { .. })), "a label byte, and the label expected");
    let moved = ProofFile::parse(&label, &shape).expect("the file parses").0.label;
    assert!(matches!(disk.decide(&label, Expected { label: &moved, ..expected }).err(), Some(Error::Verify(_))), "a label byte, and the file decided under it");
    let state = flipped(header.offset(HeaderField::Public) + 32);
    assert!(matches!(refused(&state), Some(Error::State { .. })), "a state byte, and the state expected");
    assert!(
        matches!(disk.decide(&state, Expected { state: State::Any, ..expected }).err(), Some(Error::Verify(_))),
        "a state byte, and the file decided at any state"
    );
}

// ------------------------------------------ the fixed points' census

/// **`S`'s census, pinned** (`docs/zk-pads.md` §12.6, §14 U20): its
/// compiled system, its grid, its block and pads, its proof, and what its
/// parent spends on it.
#[test]
fn s_census_is_pinned() {
    expect!["gates (3076, 12, 1020) terms (1611, 1463) p_len 2447 u (2076, 14); level.system (12, 14) nonzeros [3649, 5237, 5519]; cells (18944, 18850) witness 16384; block (215, 256); pads (2076, 65); stream 54880 B proof 87320 B; as a child: Aux 6155; acc (5, 2)"].assert_eq(&census_line(&chain().proof));
}

/// **`S₂`'s census, pinned**: as [`s_census_is_pinned`]; `n_g`'s headroom in
/// the gates' third entry (§14 U20).
#[test]
fn s2_census_is_pinned() {
    expect!["gates (3571, 12, 525) terms (1986, 1583) p_len 2621 u (2487, 14); level.system (12, 14) nonzeros [4197, 6190, 6494]; cells (69632, 68738) witness 65536; block (476, 512); pads (2487, 65); stream 69680 B proof 107112 B; as a child: Aux 6557; acc (5, 2)"].assert_eq(&census_line(&chain2().proofs[3][0]));
}

/// **[`s_census_is_pinned`] in the clear mode.**
#[test]
fn clear_s_census_is_pinned() {
    expect!["gates (2978, 12, 1118) terms (1543, 1433) p_len 2378 u (2011, 14); level.system (12, 14) nonzeros [3550, 5086, 5294]; cells (16896, 16640) witness 16384; block (210, 256); pads (2011, 65); stream 52544 B proof 78680 B; as a child: Aux 5463; acc (5, 2)"].assert_eq(&census_line(&clear_chain().proof));
}

/// **[`s2_census_is_pinned`] in the clear mode.**
#[test]
fn clear_s2_census_is_pinned() {
    expect!["gates (3563, 12, 533) terms (1974, 1587) p_len 2616 u (2482, 14); level.system (12, 14) nonzeros [4189, 6172, 6460]; cells (66560, 66048) witness 65536; block (475, 512); pads (2482, 65); stream 68416 B proof 100632 B; as a child: Aux 6120; acc (5, 2)"].assert_eq(&census_line(&clear_chain2().proofs[3][0]));
}

/// **The plan at `S` and `S₂`** (`docs/lowering.md` §4.3): read off the walk of the
/// child's query set (its layout's is the child's own), it is the query set
/// then the path, its query step's `α` the fold's challenges; the list the
/// level runs is it then the SC consumer. A cap at the leaves, a one-level
/// path and a fold with no row round are refused, each by name.
#[test]
fn the_plan_is_read_off_the_childs_set_at_s_and_s2() {
    use morps_snark::recursion::consumer::Consumer;
    use morps_snark::recursion::lower::{self, LowerError};
    fn at<const K: usize>(l: &ChainProof<K>) {
        let layout = &l.case().case.lowered.hashes;
        assert_eq!(l.child().tape().query_sets, std::slice::from_ref(&layout.groups[0].query), "the layout is walked from the child's set");
        let steps = lower::of(layout, 0).expect("the plan");
        let [Consumer::Query(set), Consumer::Path(_)] = &steps[..] else { panic!("the query set, then the path: {steps:?}") };
        assert!(set.alphas.iter().map(|&c| c as u32).eq(layout.groups[0].query.point.iter().copied()), "the fold's point, LSB-first");
        assert_eq!(&l.case().case.lowered.steps[..2], &steps[..], "the level runs the plan, then the SC consumer");
        let edited = |edit: &dyn Fn(&mut morps_core::query::QuerySet)| {
            let mut h = layout.as_ref().clone();
            edit(&mut h.groups[0].query);
            lower::of(&h, 0)
        };
        // The cap at the leaves, then one level below them.
        let cap_at = |levels: u8| move |q: &mut morps_core::query::QuerySet| q.root.end = q.root.start + (2u32 << (q.log_domain - levels));
        assert_eq!(edited(&cap_at(0)).unwrap_err(), LowerError::NoPath);
        assert_eq!(edited(&cap_at(1)).unwrap_err(), LowerError::OneLevel);
        assert!(matches!(edited(&|q| q.point.clear()).unwrap_err(), LowerError::Dims(e) if e.contains("no row rounds")));
    }
    at(&chain().proof);
    at(&chain2().proofs[3][0]);
}

/// **A level refuses a lie about its child, and a moved
/// byte of its own proof** (`docs/zk-pads.md` §12.2): the level proved
/// again with one child's committed witness moved at one cell, the others
/// honest — each vector extension (`p̃`, `x̃`, which its stripped rider
/// proves against the rows block), `U`, the first point cell, every owed
/// value — is refused by the level's native verifier; and the query
/// check's sent `C̃ap` and `L̂cap`, each moved, are rejected by a relation.
/// The stream's sweeps are the harness's, on the same proofs
/// ([`a_reloaded_child_is_the_live_one`], [`s_refuses_sampled_tampers_and_consistent_opening_edits`],
/// [`s2_a_tampered_child_file_is_refused`]).
fn tampers<const K: usize, M: LevelMode>(proof: &ChainProof<K, M>) {
    use morps_core::channel::Prover;
    use morps_snark::recursion::consumer::ScWitness;
    use morps_snark::recursion::proof::{ProofWitness, prove_proof, verify_proof};
    use morps_snark::recursion::sc::Scalar;
    use morps_snark::wiring::padded::{Block, Col};
    let public = proof.workload().public();
    let keyed = Keyed::new(LABEL, &public);
    let tape = proof.tape();
    assert!(proof.verify().is_ok(), "the honest level verifies");
    let shape = proof.compiled_shape();
    morps_snark::recursion::setup::with_proof_parts(proof.workload(), proof.case(), |pt| {
        let c = pt.c;
        let verify = |file: &morps_artifact::file::ProofFile| verify_proof::<M>(&c.pcs, &pt.d, shape, (tape, &proof.workload().key), keyed, file);
        let children = &proof.workload().children;
        let refused_moved = |at: usize, col: Col| -> bool {
            let mut z = children[at].z().to_vec();
            z[children[at].plan.widths.at(col) as usize] += F128::ONE;
            let sc: Vec<ScWitness<'_>> =
                children.iter().enumerate().map(|(i, ch)| ScWitness { widths: &ch.plan.widths, z: if i == at { &z } else { ch.z() } }).collect();
            let witness = ProofWitness { inputs: &c.inputs, dense: &c.dense, aux: &c.aux, sc: &sc };
            let mut p = Prover::keyed(keyed, morps_core::sym::Plain);
            let proved = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                morps_core::honesty::dishonest(|| {
                    prove_proof::<M>(&c.pcs, &pt.d, shape, pt.fold, &witness, morps_hash::prg::ProverSeed::pinned(0x7A3F), &mut p)
                })
            }));
            match proved {
                Ok(Ok((_, file))) => matches!(verify(&file), Err(morps_core::VerifyError::Reject { .. })),
                Ok(Err(e)) => panic!("the prover over child {at}'s {col:?} moved stopped: {e}"),
                Err(_) => panic!("the prover over child {at}'s {col:?} moved panicked"),
            }
        };
        let sc = &c.sc().sc.shape;
        let mut moved = Vec::new();
        for (j, s) in sc.p.iter().enumerate() {
            let what = match s {
                Scalar::Vector(i) => format!("vector extension {i}"),
                Scalar::RowMle => "U".into(),
            };
            moved.push((Col::new(Block::P, sc.plan.widths.p.scalar(j as u32)), what));
        }
        let first_point = sc.plan.widths.p.point(0);
        moved.push((Col::new(Block::P, first_point), "the first point cell".into()));
        for k in 0..sc.plan.widths.z {
            moved.push((Col::new(Block::Z, k), format!("owed value {k}")));
        }
        for at in 0..K {
            for (col, what) in &moved {
                assert!(refused_moved(at, *col), "child {at}: {what} committed off the child's, and accepted");
            }
        }
        // The query check's sent `C̃ap` and `L̃`, its outer phase's second
        // pair (the first consumer's: the steering's pairs come after it),
        // each moved: refused.
        let loc = morps_core::wire::Locator::new(&proof.art().artifact().tape.schedule(), &[]);
        assert_eq!(loc.len(), proof.proof().stream.len(), "the artifact's schedule is the stream");
        let evals = <morps_iop::lookup_encode::msg::Evals as morps_core::channel::Message>::TAG;
        let pair = loc.locate(evals, 1).expect("the query check's second pair");
        for (j, what) in ["C̃ap", "L̂cap"].into_iter().enumerate() {
            let mut file = proof.proof().clone();
            file.stream[pair + 16 * j] ^= 1;
            let verdict = verify(&file);
            assert!(matches!(verdict, Err(morps_core::VerifyError::Reject { .. })), "the sent {what} moved: {verdict:?}");
        }
        eprintln!("pure-pad tampers, {K} children: {} cells moved a child, each refused", moved.len());
    });
}

/// **[`tampers`] on `S`'s proof at depth 3.**
#[test]
fn a_proof_refuses_tampers() {
    tampers(&chain().proof);
}

/// **[`tampers`] on `S`'s clear proof at depth 3.**
#[test]
fn a_clear_proof_refuses_tampers() {
    tampers(&clear_chain().proof);
}

/// **[`tampers`] on `S₂`'s proof at depth 3**: each child's witness moved
/// alone.
#[test]
fn a_proof_refuses_tampers_at_arity_two() {
    tampers(&chain2().proofs[3][0]);
}

// ------------------------------------------------- a level of two groups

/// **A level of two groups** (`docs/lowering.md` §5.10): group 0 one proof
/// of `S`, group 1 the base child `B`, arity 1 each, padded, both proved
/// under the level's own key — its artifact's hash, recorded first under a
/// placeholder key (`docs/recursion.md` §7.4). Its last child at the
/// capacity of its own `Aux`, group 0's at its gap (`docs/family-setup.md`
/// §4), the level at [`two_groups_shape`], the one the finder finds over
/// them.
fn two_groups(key: &[u8; 32]) -> ChainProof<2> {
    let (w, capacity) = two_groups_workload(key);
    let case = deployed_case_in(&w, &two_groups_shape(), capacity);
    // Its family is `{S, B, this}` (`docs/family-key.md` §11).
    proof_in(w, case, (LABEL, &[RoleId(0), RoleId(1)]), F128::ONE, 0x26A2)
}

/// [`two_groups`]' workload and its last group's capacity.
fn two_groups_workload(key: &[u8; 32]) -> (DeployedWorkload<2>, usize) {
    let found = keygen_cached::<1, Pads>();
    let setup = ProverSetup::from_key(&found, LABEL).expect("S's setup").under(*key);
    drop(found);
    let s = setup.first(&Default::default(), proof_seed(0x26A0)).child().clone();
    let b = morps_snark::recursion::fixtures::base_child(LABEL, key, F128::ONE, 0x26A1);
    let w = morps_snark::recursion::fixtures::workload_grouped([s, b], &[1, 1], LABEL, key, NULL_STATE);
    let capacity = w.children[1].aux().len();
    (w, capacity)
}

/// **The candidate over `w`'s two groups** (`finder::candidate`,
/// `docs/family-setup.md` §3.3): its artifact, of role 2 over its children's
/// shapes alone, of roles 0 and 1, at `pcs` and `capacity`.
fn candidate_of<M: LevelMode>(w: &DeployedWorkload<2>, pcs: &morps_pcs::geometry::PcsShape, capacity: usize) -> Vec<u8> {
    use morps_snark::recursion::finder::{Group, candidate};
    let groups =
        [Group { role: RoleId(0), arity: 1, filler: &w.children[0], params: None }, Group { role: RoleId(1), arity: 1, filler: &w.children[1], params: None }];
    candidate::<M>(&groups, RoleId(2), &Default::default(), LABEL, pcs, capacity).unwrap_or_else(|e| panic!("the candidate over two groups: {e}")).0
}

/// **A level part records its run's capacities** (`docs/family-setup.md`
/// §4): `l`'s group 0 at its gap to group 1's block, which the setups'
/// check (`setup::capacities_recorded`) holds, and its level part with
/// group 0's capacity one cell short refused by it. No setup loads two
/// groups yet, so the check is called directly, as the setups call it.
fn capacities_are_the_runs<const K: usize, M: LevelMode>(l: &ChainProof<K, M>) {
    use morps_artifact::artifact::Artifact;
    let run = &l.case().case.aux;
    let lens: Vec<usize> = l.workload().children.iter().map(|c| c.aux().len()).collect();
    let check = |bytes: &[u8]| {
        let art = Artifact::<M>::decode(bytes).expect("the level part decodes");
        morps_snark::recursion::setup::capacities_recorded(&art, &l.case().case.lowered, &lens, run.capacity())
    };
    check(&l.art().bytes).unwrap_or_else(|e| panic!("the recorded capacities are the run's: {e}"));
    let [g0, g1] = &run.groups[..] else { panic!("a run of two groups") };
    assert_eq!(g0.at + g0.capacity, g1.at, "group 0's capacity is its gap to group 1's block");
    // Group 0's four words in the level part (`Group::write_all`), its
    // capacity one cell short.
    let g = &l.art().artifact().groups[0];
    let words: Vec<u8> = [g.role.0, g.arity as u32, g.mode.word(), g.capacity].iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut edited = l.art().bytes.clone();
    let at: Vec<usize> = (0..edited.len() - words.len()).filter(|&i| edited[i..i + words.len()] == words[..]).collect();
    let [at] = at[..] else { panic!("group 0's words at {at:?}") };
    edited[at + 12..at + 16].copy_from_slice(&(g.capacity - 1).to_le_bytes());
    assert!(check(&edited).is_err_and(|e| e.to_string().contains("capacities")), "group 0's capacity edited is refused");
}

/// The level of two groups' PCS shape, the finder's over its children
/// ([`a_level_of_two_groups_verifies_and_is_decided`] checks it).
fn two_groups_shape() -> morps_pcs::geometry::PcsShape {
    morps_pcs::geometry::PcsShape {
        grid: morps_core::cs::Grid { p_rows: 1 << 5, committed: 29, l_rows: 4, log_wit_cols: 10 },
        log_domain: 16,
        n_queries: 39,
        grind: morps_artifact::security::Grind::new(14, 8),
    }
}

/// **A level of two groups proves, verifies, records and is decided**
/// (`docs/lowering.md` §5): [`two_groups`] at its stated shape, the one
/// the finder finds; its native verifier accepts it; its artifact, recorded
/// again over its proof, is the one its shape derived; the decider decides
/// it from files under its key and refuses a sampled tamper sweep over its
/// proof file; its accumulator is the eight own claims and the seven owed
/// objects §5.6 predicts — group 0's `unpack_S`, `V_S` and two contractions,
/// group 1's `unpack_B` and two contractions — every other owed object
/// joining a route. Its census is pinned; beside it, `S`'s and the
/// deployed proof's (a one-group level over `B`) figures are printed.
#[test]
fn a_level_of_two_groups_verifies_and_is_decided() {
    use morps_snark::recursion::chain::Handling;
    morps_core::probe::install(on_mark);
    let placeholder = [0u8; 32];
    let analytic = {
        let (w, capacity) = two_groups_workload(&placeholder);
        let found = morps_snark::recursion::finder::find_case_over::<2, Pads>(&w, capacity).expect("the finder over two groups");
        assert_eq!(found.case.pcs, two_groups_shape(), "the stated shape is the finder's: {:?}", found.case.pcs);
        candidate_of::<Pads>(&w, &two_groups_shape(), capacity)
    };
    let l1 = two_groups(&placeholder);
    let (arts, key) = family_of(&l1);
    drop(l1);
    assert!(analytic == arts[2], "the candidate over S and B records the level of two groups");
    let l = two_groups(&key);
    assert_eq!(morps_core::artifact::hash(&arts[2]), l.art().hash, "the level's artifact moved with the key");
    assert_eq!(l.art().artifact().arity(), 2, "the level part's arity: every group's children");
    l.verify().unwrap_or_else(|e| panic!("the level of two groups: {e}"));
    assert!(l.recorded() == l.art().bytes, "the artifact recorded over the proof is the one the shape derived");
    capacities_are_the_runs(&l);
    decide(&l, &arts, 2);
    decided_from_its_family_dir(&l, &arts, RoleId(2), "two-groups-family");
    // The family `[B, S, L]`: group 0 names `B`, of `S`'s mode; F8 refuses
    // it, `B`'s system not first in `L`'s table (§11 test 7).
    let swapped = [arts[1].clone(), arts[0].clone(), arts[2].clone()];
    let mut ds = Decider::new(store_for(&l.child().files), morps_snark::recursion::leaf_table());
    let manifest = morps_artifact::family::Manifest::new(swapped.iter().map(|b| morps_core::artifact::hash(b)).collect()).expect("a family");
    let got = ds.admit_family(&manifest.encode(), &swapped.iter().map(Vec::as_slice).collect::<Vec<_>>()).map(drop);
    assert_eq!(got.as_ref().err().and_then(DeciderError::family_rule), Some("F8"), "S and B swapped: {got:?}");
    // `B`'s own group is a stand-in's, whose children no setup loads
    // (`docs/family-setup.md` §6.4).
    let fam = cache::Family::of(arts.clone()).expect("a family");
    let carts = cache::carts(&l.child().files).expect("the files emit");
    let refused = morps_snark::recursion::setup::VerifierSetup::<2, Pads>::of_family(&fam, RoleId(2), &carts, LABEL).err();
    assert!(refused.is_some_and(|e| e.to_string().contains("stand-in")), "a setup over B is refused: its group is a stand-in's");
    let decider = family_decider(&l, &arts);
    let bytes = l.file().expect("the proof writes");
    proof_format::tamper::sweep(
        "the level of two groups",
        &decider,
        &bytes,
        Expected { label: LABEL, params: &[], state: State::Is(l.state()), role: RoleId(2) },
        None,
        16,
        0x26A3,
    );
    let r = row(&l);
    report(2, &r);
    let t = &r.stats;
    let kinds = |h: fn(&Handling) -> bool| t.owed.iter().filter(|o| h(&o.handling)).map(|o| o.kind.clone()).collect::<Vec<_>>();
    eprintln!("joined: {:?}\ncubes: {:?}", kinds(|h| matches!(h, Handling::Joined(_))), kinds(|h| !matches!(h, Handling::Joined(_))));
    // The eighth owed object is the test shape's, not stacking's: group 0's
    // child is a proof of the one-group `S`, whose own `R_S` is not this
    // level's stacked `R`, so its claim on `R_S` folds in a cube of its own
    // (stage 1 joined it only because its `R_0` happened to be `R_S`). At a
    // fixed point of a two-group artifact the child owes a claim on the
    // parent's own stacked `R`, the same object, and it joins
    // (`docs/stacked-groups.md` §8; not checked: no such fixed point exists).
    assert_eq!(t.acc, (6, 8), "six own claims (unpack, map, V, two level.systems, R), eight owed objects");
    expect!["gates (3650, 12, 446) terms (2040, 1608) p_len 2852 u (2507, 14); level.system (12, 14) nonzeros [4307, 6395, 6720]; cells (36864, 35970) witness 32768; block (378, 512); pads (2507, 65); stream 70000 B proof 101816 B; as a child: Aux 7533; acc (6, 8)"].assert_eq(&census_line(&l));
    // For pricing a second group: `S`'s and the deployed proof's figures.
    report(1, chain().rows.last().expect("S's chain"));
    report(0, &row(&first(LABEL, &key)));
}

/// **The stacked run refuses a lie in either group** (`docs/stacked-groups.md`
/// §9), the System step of [`two_groups`]' level run alone over its two
/// groups' children (a proof of `S`, `ν = 15`, and the base child,
/// `ν = 14`), every refusal over the whole verdict: the check and its
/// stream, each group's block claim against its window, each group's tile
/// claims against the tables, and the claim row on the stacked `V` against
/// its blocks' `Aux`. Refused:
///
/// - (i) the two groups' `U` moved by `δ·ρ` and `δ·(1 + ρ)`, a lie the
///   group coordinate would cancel were it drawn at `ρ` before the
///   streams land, and the same pair on the two `ũ` streams' first scalars;
/// - (ii) the smaller group's deferred output, cell point and an `Aux`
///   cell of its rows (a nonzero constrained row);
/// - (iii) every message of the run moved by a dishonest prover
///   ([`morps_core::testing::tamper::lie_sweep`]): among them the
///   landing's views and shares, which the claim row on the stacked `V`
///   and the short sumcheck's claim on the stacked `R` are made of.
#[test]
fn the_stacked_run_refuses_a_lie_in_either_group() {
    let (w, _) = two_groups_workload(&[0u8; 32]);
    stacked_run_refuses_lies(&w, (15, 1, 14));
}

/// **[`the_stacked_run_refuses_a_lie_in_either_group`] over two modes**
/// (`docs/mixed-modes.md` §11): the System step of the clear level over a
/// clear `S` and the padded base child, its groups' children of the two
/// modes.
#[test]
fn the_stacked_run_of_two_modes_refuses_a_lie_in_either_group() {
    let (w, _) = two_modes_workload(&[0u8; 32]);
    stacked_run_refuses_lies(&w, (15, 1, 14));
}

/// The body of [`the_stacked_run_refuses_a_lie_in_either_group`] over the
/// two-group workload `w`, its stacked run's `(ν, γ, ν_1)` `nus`.
fn stacked_run_refuses_lies(w: &DeployedWorkload<2>, nus: (usize, usize, usize)) {
    use morps_core::sym::{Native, assume_fixed};
    use morps_core::testing::tamper::{Plan, lie_sweep, lies, record};
    use morps_iop::keccak::region::tables::HashTables;
    use morps_snark::recursion::consumer::{ScChecking, ScProving};
    use morps_snark::recursion::sc::{self, ScChildren, ScPoint, ScTables};
    use morps_snark::wiring::padded::ViewsBits;
    use morps_sumcheck::accumulate::MatrixMleLeaf;
    let (inputs, _) = witness_states(&w.layout.lay, &w.absorbed);
    let tables = HashTables::new(w.layout.clone(), morps_iop::keccak::witness::Permuted::new(&inputs));
    morps_snark::recursion::case::with_case_of(w, |of| {
        let step = of.lowered.step().expect("the System step");
        let stack = step.stack();
        let stacked = step.stacked.as_ref().expect("two groups stack");
        assert_eq!((stack.nu, stack.gamma, step.groups[1].sc.shape.nu), nus, "a narrower second group");
        // What the prover holds past one group, by the process meter: the
        // stacked `V`'s re-indexed blocks and `R` (`StackedMats`, built
        // again here to count it), and a child's element vector on `R`'s
        // stacked columns, `2^{n_e + γ}` elements. The meter is the
        // process's: the count is this test's only when it runs alone.
        let before = meter::live();
        let again = morps_snark::recursion::consumer::StackedMats::of(&step.groups.iter().map(|c| &*c.mats).collect::<Vec<_>>()).expect("the stacked matrices");
        let held = meter::live() as i64 - before as i64;
        assert!(again == **stacked, "the stacked matrices are a function of the groups'");
        eprintln!(
            "past one group: StackedMats {held} B (V blocks nnz {:?}, R nnz {}); element vector {} B a child",
            again.views.iter().map(|v| v.nnz()).collect::<Vec<_>>(),
            again.rest.nnz(),
            16usize << (stack.n_e + stack.gamma)
        );
        drop(again);
        let rb = ViewsBits::new(step.rest());
        let leaf = MatrixMleLeaf { matrix: &rb, digest: step.digests()[1] };
        let key = morps_core::channel::key_elements(&w.key);
        let state = morps_core::channel::state_elements(&w.state);
        let public: Vec<F128> = key.iter().chain(&state).copied().collect();
        let zs: Vec<Vec<F128>> = w.children.iter().map(|c| c.z().to_vec()).collect();
        let honest: Vec<ScPoint<F128>> =
            step.groups.iter().zip(&w.children).map(|(g, c)| g.sc.point(&c.plan.widths, c.z(), &public).expect("a child's point")).collect();
        let bits: Vec<_> = step
            .groups
            .iter()
            .map(|g| {
                {
                    let t = &g.sc.tiles;
                    [t.ch, t.msg, t.accs, t.digests]
                }
                .into_iter()
                .map(|t| tables.bits(t).expect("a tile"))
                .collect::<Vec<_>>()
            })
            .collect();
        let t: Vec<ScTables<'_>> =
            bits.iter().map(|b| ScTables { msg: b[1].words(), ch: b[0].words(), link: [b[2].words(), b[3].words()], app: [&[]; 3] }).collect();
        let prove = |points: &[ScPoint<F128>], zs: &[Vec<F128>]| {
            let mut p = Prover::keyed(Keyed::new(LABEL, &w.public()), Plain);
            let zr: Vec<[&[F128]; 1]> = zs.iter().map(|z| [&z[..]]).collect();
            let children: Vec<ScChildren<'_>> =
                step.groups.iter().zip(&w.children).zip(&zr).map(|((g, c), z)| ScChildren { widths: &c.plan.widths, z, views: &g.mats.views }).collect();
            let made = morps_core::honesty::dishonest(|| sc::prove(&mut p, &stack, &children, step.rest(), &t, &mut ScProving { points, ..ScProving::none() }));
            made.map(|_| p.log().to_vec())
        };
        // The whole verdict over a stream and the committed blocks.
        let verdict = |stream: &[u8], points: &[ScPoint<F128>]| -> Result<(), String> {
            let mut block = vec![F128::ZERO; stack.stacked_len()];
            for (g, (grp, q)) in step.groups.iter().zip(points).enumerate() {
                let own = grp.sc.shape.stack(&[q.block(&grp.sc.shape)])?;
                let at = g << stack.lg_window();
                block[at..at + own.len()].copy_from_slice(&own);
            }
            let (bv, pv): (Vec<_>, Vec<_>) = (block.iter().map(|x| assume_fixed(*x)).collect(), public.iter().map(|x| assume_fixed(*x)).collect());
            let mut v = Verifier::keyed(Keyed::new(LABEL, &w.public()), Native, ProofReader::new(stream));
            let ctx = ScChecking { block: &bv, public: &pv, alphas: &[], riders: &[], rest: &[], joins: &Default::default() };
            let got = sc::check(&mut v, &stack, &ctx, &leaf).map_err(|e| e.to_string())?;
            v.finish().map_err(|e| e.to_string())?;
            let got = morps_core::claim::MapVal::map(&got, |x| *x.get());
            let mle = |v: &[F128], p: &[F128]| {
                let mut v = v.to_vec();
                v.resize(1 << p.len(), F128::ZERO);
                morps_core::mle::eq_dot(p, &v)
            };
            for (g, (grp, b)) in step.groups.iter().zip(&got.block).enumerate() {
                let at = g << stack.lg_window();
                if mle(&block[at..at + grp.sc.shape.stacked_len()], &b.point) != b.eval {
                    return Err(format!("group {g}'s block claim"));
                }
                let r = &grp.sc.tiles;
                for (claim, region) in [(&got.msg[g], r.msg), (&got.ch[g], r.ch), (&got.link[g], r.accs), (&got.link[g], r.digests)] {
                    let tb = tables.bits(region)?;
                    if morps_core::mle::eval_bits(tb.words(), claim.point.len(), &claim.point) != claim.eval {
                        return Err(format!("group {g}'s tile claim on {}", tables.layout.spec(region).name));
                    }
                }
            }
            // The claim row on the stacked `V`: each group's `Aux` through its
            // block at `eq(r_g, g)`.
            let (x, r_g) = got.views.point.split_at(2 + stack.nu);
            let e_g = morps_field::eq_table(r_g);
            let want = stacked.views.iter().zip(&zs).zip(step.groups.iter().zip(&w.children)).enumerate().fold(F128::ZERO, |s, (g, ((v, z), (_, c)))| {
                let wd = &c.plan.widths;
                let at = wd.offset(Block::Aux) as usize;
                s + e_g[g] * mle(&v.on_cells(&z[at..at + wd.aux as usize]), x)
            });
            if want != got.views.eval {
                return Err("the claim row on the stacked V".into());
            }
            Ok(())
        };
        let stream = prove(&honest, &zs).expect("the honest run proves");
        verdict(&stream, &honest).expect("the honest run's verdict");
        let refused = |points: &[ScPoint<F128>], zs: &[Vec<F128>], what: &str| {
            let stream = prove(points, zs).expect("a lying prover still runs");
            assert!(verdict(&stream, points).is_err(), "{what} is accepted");
        };
        // (i) A cancelling pair on the two groups' `U`.
        let (delta, rho) = (F128::from_u128(0xD17A), F128::from_u128(0x5EED));
        let mut pair = honest.clone();
        pair[0].u += delta * rho;
        pair[1].u += delta * (F128::ONE + rho);
        refused(&pair, &zs, "the two groups' U moved to cancel at ρ");
        // ... and on the two `ũ` streams' first scalars, one phase.
        let ((), rec) = record(|| drop(prove(&honest, &zs)));
        let scalar = morps_sumcheck::fold::FoldScalar::TAG;
        let first: Vec<usize> =
            rec.sent.iter().enumerate().filter(|(_, s)| s.tag == scalar && s.segment == "sc.shared.riders").map(|(k, _)| k).take(2).collect();
        assert_eq!(first.len(), 2, "the two streams' first scalars");
        let (lied, _) = lies(&[(first[0], 0, delta * rho), (first[1], 0, delta * (F128::ONE + rho))], || prove(&honest, &zs));
        assert!(verdict(&lied.expect("a lying prover still runs"), &honest).is_err(), "the two streams' scalars moved to cancel at ρ");
        // (ii) The smaller group's block and rows.
        let mut out = honest.clone();
        out[1].z[0] += F128::ONE;
        refused(&out, &zs, "the smaller group's deferred output");
        let mut cell = honest.clone();
        cell[1].cell[0] += F128::ONE;
        let sh = &step.groups[1].sc.shape;
        let mut b = cell[1].block(sh);
        let at = sh.block_len() - sh.plan.widths.p.points as usize + sh.plan.cell[0] as usize;
        b[at] = honest[1].block(sh)[at] + F128::ONE;
        cell[1] = ScPoint::of_block(sh, &b, &[cell[1].key, cell[1].own].concat()).expect("the block");
        refused(&cell, &zs, "the smaller group's cell point");
        let mut rows = zs.clone();
        let wd = &w.children[1].plan.widths;
        rows[1][wd.offset(Block::Aux) as usize] += F128::ONE;
        refused(&honest, &rows, "an Aux cell of the smaller group's rows");
        // (iii) Every message of the run, a dishonest prover's.
        let cov = lie_sweep("the stacked run", Plan::Full, &[], || prove(&honest, &zs).expect("the prover runs"), |s| verdict(s, &honest));
        cov.assert_sound();
    });
}

// ------------------------------------------- children of another mode

/// **A proof of the clear `S` under `key`**, its setup's first
/// (`docs/mixed-modes.md` §8): a clear child for a level of another mode.
fn clear_s_child(key: &[u8; 32], seed: u64) -> Child {
    let found = keygen_cached::<1, Clear>();
    let setup = ProverSetup::from_key(&found, LABEL).expect("clear S's setup").under(*key);
    drop(found);
    setup.first(&Default::default(), proof_seed(seed)).child().clone()
}

/// The seven numbers a level's cost is compared by
/// (`docs/mixed-modes.md` §11), printed under `name`.
fn measured(name: &str, r: &Row) {
    let (s, t) = (&r.shape, &r.stats);
    eprintln!(
        "{name}: own Aux {}, verifier muls {}, FS blocks {}, proof {} B, stream {} B, D {} bits, committed rows {}; acc {:?}",
        t.own_aux,
        t.verifier_muls,
        t.fs_blocks,
        t.proof_bytes,
        t.stream_bytes,
        s.dense_bits,
        s.pcs.grid.committed + s.pcs.grid.l_rows,
        t.acc
    );
}

/// **A padded level over a clear child** (`docs/mixed-modes.md` §11): one
/// group, a proof of the clear `S`, proved under the level's key, at
/// [`padded_over_clear_shape`], its child's `Aux` at its own width.
fn padded_over_clear(key: &[u8; 32]) -> ChainProof<1> {
    let (w, capacity) = padded_over_clear_workload(key);
    let case = deployed_case_in::<1, Pads>(&w, &padded_over_clear_shape(), capacity);
    // Its family is `{clear S, this}`.
    proof_in(w, case, (LABEL, &[RoleId(0)]), F128::ONE, 0x27A2)
}

/// [`padded_over_clear`]'s workload and its capacity.
fn padded_over_clear_workload(key: &[u8; 32]) -> (DeployedWorkload, usize) {
    let w = workload_over([clear_s_child(key, 0x27A0)], LABEL, key, NULL_STATE);
    let capacity = w.children[0].aux().len();
    (w, capacity)
}

/// The padded level over a clear child's PCS shape, the finder's over its
/// child ([`a_padded_level_over_a_clear_child_verifies_and_is_decided`]
/// checks it).
fn padded_over_clear_shape() -> morps_pcs::geometry::PcsShape {
    morps_pcs::geometry::PcsShape {
        grid: morps_core::cs::Grid { p_rows: 1 << 5, committed: 28, l_rows: 5, log_wit_cols: 9 },
        log_domain: 15,
        n_queries: 39,
        grind: morps_artifact::security::Grind::new(16, 7),
    }
}

/// **A padded level over a clear child proves, verifies, records and is
/// decided** (`docs/mixed-modes.md` §11): at its stated shape, the
/// finder's; its native verifier accepts it; its artifact, recorded again
/// over its proof, is the one its shape derived; the decider decides it
/// from files under its key and refuses a sampled tamper sweep over its
/// proof file; each committed value of its child moved is refused
/// ([`tampers`]); its layout's zero-knowledge facts and its tape's
/// hidden-degree bounds hold. Its accumulator and census are pinned, and
/// its cost printed beside `S`'s, the padded level over a padded `S`.
#[test]
fn a_padded_level_over_a_clear_child_verifies_and_is_decided() {
    morps_core::probe::install(on_mark);
    let placeholder = [0u8; 32];
    {
        let (w, capacity) = padded_over_clear_workload(&placeholder);
        assert_eq!(w.layout.lay.classes[morps_iop::keccak::classes::LEAVES].salt, Salt::Unsalted, "the clear child's leaves are unsalted");
        let found = morps_snark::recursion::finder::find_case_over::<1, Pads>(&w, capacity).expect("the finder over a clear child");
        assert_eq!(found.case.pcs, padded_over_clear_shape(), "the stated shape is the finder's: {:?}", found.case.pcs);
    }
    let l1 = padded_over_clear(&placeholder);
    let (arts, key) = family_of(&l1);
    drop(l1);
    let l = padded_over_clear(&key);
    assert_eq!(morps_core::artifact::hash(&arts[1]), l.art().hash, "the level's artifact moved with the key");
    assert_eq!(&l.art().bytes[..8], &<Pads as morps_artifact::mode::PadMode>::MAGIC, "the level is padded");
    l.verify().unwrap_or_else(|e| panic!("the padded level over a clear child: {e}"));
    assert!(l.recorded() == l.art().bytes, "the artifact recorded over the proof is the one the shape derived");
    l.compiled_shape().level.layout.check_zk::<Pads>(l.case().pcs.grid()).unwrap_or_else(|e| panic!("its layout's zero-knowledge facts: {e}"));
    morps_core::audit::audit(l.tape()).hidden_degree_bounds().unwrap_or_else(|e| panic!("its hidden-degree bounds: {e}"));
    decide(&l, &arts, 1);
    decided_from_its_family_dir(&l, &arts, RoleId(1), "padded-over-clear-family");
    // **Loaded from its family directory** (`docs/family-key.md` §9.1): the
    // verifier's setup of role 1, its group's role (the clear `S`) decoded
    // at the clear mode the group records, verifies the proof file and
    // hands on the prover's accumulator.
    let dir = Scratch::new("padded-over-clear-setup");
    let files = family_dir(&l, &arts, &dir);
    let fam = cache::family_parts(&files).expect("the directory's family");
    let setup = morps_snark::recursion::setup::VerifierSetup::<1, Pads>::of_family(&fam, RoleId(1), &files, LABEL)
        .unwrap_or_else(|e| panic!("the padded level over a clear child loads from its family: {e}"));
    assert_eq!(setup.key(), key, "the setup's key is the family's");
    let acc = setup.verify(&l.file().expect("the proof writes"), &l.state()).unwrap_or_else(|e| panic!("its setup verifies it: {e}"));
    assert!(&acc == l.acc(), "the setup's accumulator is the prover's");
    // **Its prover's setup from the directory** (`docs/family-setup.md`
    // §6.3), its key files the finder's candidate over the clear `S`
    // writes: one group over another role, it proves over the group's dummy
    // (a padded parent over a dummy clear child, §2.2 (b)) and over a proof
    // file of the clear `S`, each verified by the verifier's setup.
    use morps_snark::recursion::finder::{Group, candidate};
    let filler = &l.workload().children[0];
    let (cand, mut keys) = candidate::<Pads>(
        &[Group { role: RoleId(0), arity: 1, filler, params: None }],
        RoleId(1),
        &Default::default(),
        LABEL,
        &padded_over_clear_shape(),
        filler.aux().len(),
    )
    .expect("the candidate over the clear S");
    assert!(cand == arts[1], "the candidate is the level");
    keys.0.extend(files.0.clone());
    keys.0.extend(keygen_cached::<1, Clear>().carts.0);
    let prover = ProverSetup::<1, Pads>::of_family(&fam, RoleId(1), &keys, LABEL).expect("the level's prover's setup");
    let child = ProverSetup::<1, Clear>::of_family(&fam, RoleId(0), &keys, LABEL).expect("the clear S's setup").first(&Default::default(), proof_seed(0x27A4));
    let child = child.file().expect("the clear S's proof writes");
    for (proofs, what) in [([None], "over a dummy clear child"), ([Some(&child[..])], "over a clear child's file")] {
        let p = prover.prove_step_files(proofs, &Default::default(), proof_seed(0x27A5)).unwrap_or_else(|e| panic!("{what}: {e}"));
        let acc = setup.verify(&p.file().expect("the proof writes"), &p.state()).unwrap_or_else(|e| panic!("{what}: {e}"));
        assert!(&acc == p.acc(), "{what}: the setup's accumulator is the prover's");
    }
    // **F6 with a real mismatch**: the padded `S` at role 0, where the group
    // records a clear child. The decider refuses the family (`GroupMode`),
    // and the setup the artifact at the group's mode (its magic).
    let padded = vec![keygen_cached::<1, Pads>().art.bytes, arts[1].clone()];
    let m6 = morps_artifact::family::Manifest::new(padded.iter().map(|b| morps_core::artifact::hash(b)).collect()).expect("a family");
    let mut both = cache::carts(&l.child().files).expect("the files emit");
    both.0.extend(cache::kept(&keygen_cached::<1, Pads>()).0);
    let mut d6 = Decider::new(cache::store_of(&both).expect("the store"), morps_snark::recursion::leaf_table());
    let got = d6.admit_family(&m6.encode(), &padded.iter().map(Vec::as_slice).collect::<Vec<_>>()).map(drop);
    assert_eq!(got.as_ref().err().and_then(DeciderError::family_rule), Some("F6"), "a padded S where the group records a clear one: {got:?}");
    let refused =
        morps_snark::recursion::setup::VerifierSetup::<1, Pads>::of_family(&cache::Family::of(padded).expect("a family"), RoleId(1), &files, LABEL).err();
    assert!(matches!(refused, Some(cache::LoadError::Artifact(_))), "the setup decodes the role at the group's mode: {refused:?}");
    let decider = family_decider(&l, &arts);
    let bytes = l.file().expect("the proof writes");
    proof_format::tamper::sweep(
        "the padded level over a clear child",
        &decider,
        &bytes,
        Expected { label: LABEL, params: &[], state: State::Is(l.state()), role: RoleId(1) },
        None,
        16,
        0x27A3,
    );
    tampers(&l);
    let r = row(&l);
    report(1, &r);
    measured("padded over clear S", &r);
    measured("padded over padded S (S at depth 3)", chain().rows.last().expect("S's chain"));
    assert_eq!(r.stats.acc, (5, 3), "its accumulator: R, V, the map and its level.system joined; unpack and the two contractions owed");
    expect!["gates (2999, 12, 1097) terms (1564, 1433) p_len 2395 u (2032, 14); level.system (12, 14) nonzeros [3571, 5128, 5336]; cells (18944, 18818) witness 16384; block (210, 256); pads (2032, 65); stream 54176 B proof 84744 B; as a child: Aux 5950; acc (5, 3)"].assert_eq(&census_line(&l));
}

/// **A clear level over two groups of two modes** (`docs/mixed-modes.md`
/// §11): group 0 a proof of the clear `S`, group 1 the padded base child
/// `B`, arity 1 each, both under `key`.
fn two_modes_workload(key: &[u8; 32]) -> (DeployedWorkload<2>, usize) {
    let a = clear_s_child(key, 0x27B0);
    let b = morps_snark::recursion::fixtures::base_child(LABEL, key, F128::ONE, 0x27B1);
    let w = morps_snark::recursion::fixtures::workload_grouped([a, b], &[1, 1], LABEL, key, NULL_STATE);
    let capacity = w.children[1].aux().len();
    (w, capacity)
}

/// The clear level over `w` (a [`two_modes_workload`] or its dummy twin) at
/// [`two_modes_shape`].
fn two_modes(w: DeployedWorkload<2>, capacity: usize) -> ChainProof<2, Clear> {
    let case = deployed_case_in::<2, Clear>(&w, &two_modes_shape(), capacity);
    // Its family is `{clear S, B, this}`.
    proof_in(w, case, (LABEL, &[RoleId(0), RoleId(1)]), F128::ONE, 0x27B2)
}

/// [`two_modes_workload`] with group 1's slot holding its dummy
/// (`honest::dummy`, `docs/recursion.md` §8): the base child's shape at
/// flag zero, over the group's own classes.
fn two_modes_with_a_dummy(key: &[u8; 32]) -> (DeployedWorkload<2>, usize) {
    let (w, capacity) = two_modes_workload(key);
    let sc = morps_snark::recursion::case::with_case_of(&w, |of| of.lowered.systems()[1].clone());
    let public = public_item(key, &[], &NULL_STATE);
    let dummy = morps_snark::recursion::honest::dummy(
        &w.children[1],
        &sc,
        (&w.layout.lay, 1),
        Keyed::new(LABEL, &public),
        (morps_snark::recursion::honest::Calls { given: &[] }, &[]),
    )
    .expect("group 1's dummy");
    let [a, _] = w.children;
    let w = morps_snark::recursion::fixtures::workload_grouped([a, dummy], &[1, 1], LABEL, key, NULL_STATE);
    (w, capacity)
}

/// The clear level of two modes' PCS shape, the finder's over its children
/// ([`a_clear_level_over_two_modes_verifies_and_is_decided`] checks it).
fn two_modes_shape() -> morps_pcs::geometry::PcsShape {
    morps_pcs::geometry::PcsShape {
        grid: morps_core::cs::Grid { p_rows: 1 << 5, committed: 29, l_rows: 1, log_wit_cols: 10 },
        log_domain: 16,
        n_queries: 38,
        grind: morps_artifact::security::Grind::new(15, 8),
    }
}

/// **A clear level over a clear and a padded group proves, verifies,
/// records and is decided** (`docs/mixed-modes.md` §11), as
/// [`a_level_of_two_groups_verifies_and_is_decided`] is at one mode; then
/// the same level with group 1's slot holding its dummy proves, verifies
/// and is decided. Its accumulator and census are pinned, and its cost
/// printed beside the padded two-group level's pins.
#[test]
fn a_clear_level_over_two_modes_verifies_and_is_decided() {
    morps_core::probe::install(on_mark);
    let placeholder = [0u8; 32];
    let analytic = {
        let (w, capacity) = two_modes_workload(&placeholder);
        let found = morps_snark::recursion::finder::find_case_over::<2, Clear>(&w, capacity).expect("the finder over two modes");
        assert_eq!(found.case.pcs, two_modes_shape(), "the stated shape is the finder's: {:?}", found.case.pcs);
        candidate_of::<Clear>(&w, &two_modes_shape(), capacity)
    };
    let (w, capacity) = two_modes_workload(&placeholder);
    let (arts, key) = family_of(&two_modes(w, capacity));
    assert!(analytic == arts[2], "the candidate over the clear S and B records the clear level of two modes");
    let (w, capacity) = two_modes_workload(&key);
    let l = two_modes(w, capacity);
    let hash = l.art().hash;
    assert_eq!(morps_core::artifact::hash(&arts[2]), hash, "the level's artifact moved with the key");
    assert_eq!(&l.art().bytes[..8], &<Clear as morps_artifact::mode::PadMode>::MAGIC, "the level is clear");
    l.verify().unwrap_or_else(|e| panic!("the clear level over two modes: {e}"));
    assert!(l.recorded() == l.art().bytes, "the artifact recorded over the proof is the one the shape derived");
    capacities_are_the_runs(&l);
    decide(&l, &arts, 2);
    decided_from_its_family_dir(&l, &arts, RoleId(2), "two-modes-family");
    let decider = family_decider(&l, &arts);
    let bytes = l.file().expect("the proof writes");
    proof_format::tamper::sweep(
        "the clear level over two modes",
        &decider,
        &bytes,
        Expected { label: LABEL, params: &[], state: State::Is(l.state()), role: RoleId(2) },
        None,
        16,
        0x27B3,
    );
    let r = row(&l);
    report(2, &r);
    measured("clear over clear S and padded B", &r);
    eprintln!(
        "padded over padded S and padded B (pinned, lowering.md §5.10): own Aux 6604, verifier muls 8932, FS blocks 1067, proof 95176 B, stream 55504 B, D 1988288 bits, committed rows 63; acc (6, 8)"
    );
    assert_eq!(
        r.stats.acc,
        (6, 8),
        "its accumulator: the map and both level.systems joined; group 0's unpack, V, R and two contractions and group 1's unpack and two contractions owed"
    );
    expect!["gates (3550, 12, 546) terms (1971, 1577) p_len 2757 u (2441, 14); level.system (12, 14) nonzeros [4159, 6242, 6516]; cells (33792, 33280) witness 32768; block (378, 512); pads (2441, 65); stream 67648 B proof 95608 B; as a child: Aux 6716; acc (6, 8)"].assert_eq(&census_line(&l));
    drop(l);
    // Group 1's slot a dummy: the same shape, so the same artifact.
    let (w, capacity) = two_modes_with_a_dummy(&key);
    assert_eq!(
        w.children[1].z()[w.children[1].plan.widths.at(Col::new(Block::P, w.children[1].plan.widths.p.flag())) as usize],
        F128::ZERO,
        "the dummy's flag"
    );
    let d = two_modes(w, capacity);
    assert_eq!(d.art().hash, hash, "a dummy slot is the level's own artifact");
    d.verify().unwrap_or_else(|e| panic!("the clear level over two modes, group 1 a dummy: {e}"));
    decide(&d, &arts, 3);
    measured("clear over clear S and a dummy B", &row(&d));
}

// ------------------------------------------- a family of three roles

/// **`bytes` with group `g`'s word at `at` (0 role, 3 capacity) moved by
/// `edit`** (`Group::write_all`'s four words in the level part of `art`).
fn group_word_edited<M: LevelMode>(bytes: &[u8], g: usize, at: usize, edit: impl FnOnce(u32) -> u32) -> Vec<u8> {
    let grp = morps_artifact::artifact::Artifact::<M>::decode(bytes).expect("the level part decodes").groups[g];
    let old = [grp.role.0, grp.arity as u32, grp.mode.word(), grp.capacity];
    let words: Vec<u8> = old.iter().flat_map(|w| w.to_le_bytes()).collect();
    let found: Vec<usize> = (0..bytes.len() - words.len()).filter(|&i| bytes[i..i + words.len()] == words[..]).collect();
    let [i] = found[..] else { panic!("group {g}'s words at {found:?}") };
    let mut out = bytes.to_vec();
    out[i + 4 * at..i + 4 * at + 4].copy_from_slice(&edit(old[at]).to_le_bytes());
    out
}

/// **The family `{S, S°, L}`** (`docs/family-setup.md` §2.5): role 0 the
/// padded `S`, role 1 `S°` — the clear `S` recorded by the finder with its
/// group naming role 1 — and role 2 `L`, padded, over a group of each at
/// arity 1, recorded by the finder over a proof of each
/// (`finder::candidate`) at [`family_level_shape`], its last group at its
/// child's own `Aux`; and the family's directory: its manifest, its three
/// artifacts, every CART file and the three prover keys.
fn family3() -> (Vec<Vec<u8>>, cache::Files) {
    use morps_snark::recursion::finder::{Group, candidate};
    let (s, clear) = (keygen_cached::<1, Pads>(), keygen_cached::<1, Clear>());
    let declared = Declared::deployed::<1, Clear>(Default::default()).expect("the clear S's shape");
    let filler = clear_s_child(&[0u8; 32], 0x28A0);
    let (circ, mut carts) = candidate::<Clear>(
        &[Group { role: RoleId(1), arity: 1, filler: &filler, params: None }],
        RoleId(1),
        &Default::default(),
        LABEL,
        &declared.pcs,
        declared.capacity(),
    )
    .expect("S°");
    assert!(group_word_edited::<Clear>(&clear.art.bytes, 0, 0, |_| 1) == circ, "S° is the clear S but for its group's role");
    carts.0.extend(s.carts.0.clone());
    // `L`'s children, under the family of the two.
    let pair = cache::Family::of(vec![s.art.bytes.clone(), circ.clone()]).expect("a family");
    let dir = pair.with_carts(&carts);
    let sp =
        ProverSetup::<1, Pads>::of_family(&pair, RoleId(0), &dir, LABEL).expect("S's setup").first(&Default::default(), proof_seed(0x28A1)).child().clone();
    let cp =
        ProverSetup::<1, Clear>::of_family(&pair, RoleId(1), &dir, LABEL).expect("S°'s setup").first(&Default::default(), proof_seed(0x28A2)).child().clone();
    let w = morps_snark::recursion::fixtures::workload_grouped([sp, cp], &[1, 1], LABEL, &pair.manifest.key(), NULL_STATE);
    let capacity = w.children[1].aux().len();
    let found = morps_snark::recursion::finder::find_case_over::<2, Pads>(&w, capacity).expect("the finder over S and S°");
    assert_eq!(found.case.pcs, family_level_shape(), "the stated shape is the finder's: {:?}", found.case.pcs);
    let groups =
        [Group { role: RoleId(0), arity: 1, filler: &w.children[0], params: None }, Group { role: RoleId(1), arity: 1, filler: &w.children[1], params: None }];
    let (l, l_files) = candidate::<Pads>(&groups, RoleId(2), &Default::default(), LABEL, &family_level_shape(), capacity).expect("L");
    carts.0.extend(l_files.0);
    let arts = vec![s.art.bytes, circ, l];
    let files = cache::Family::of(arts.clone()).expect("a family").with_carts(&carts);
    (arts, files)
}

/// `L`'s PCS shape, the finder's over its children ([`family3`] checks
/// it): `2^10` columns, 32 committed rows and 4 `L`-rows in a box of `2^5`,
/// a `2^16` domain, 39 queries at a 14-bit query grind, an 8-bit fold grind.
fn family_level_shape() -> morps_pcs::geometry::PcsShape {
    morps_pcs::geometry::PcsShape {
        grid: morps_core::cs::Grid { p_rows: 1 << 5, committed: 32, l_rows: 4, log_wit_cols: 10 },
        log_domain: 16,
        n_queries: 39,
        grind: morps_artifact::security::Grind::new(14, 8),
    }
}

/// **Both setups load every role of `{S, S°, L}` from its family directory,
/// and `L` proves over real, dummy and file children in each group**
/// (`docs/family-setup.md` §6, F4): the directory written and read back;
/// the verifier's setup of `L` (two groups, two modes) verifies each proof
/// and hands on the prover's accumulator; `L` proved over a proof of each
/// role, over the dummies of both groups (§2.2 (b): a padded parent over a
/// dummy clear child, and (c)), and over each mix of a proof file and a
/// dummy; the decider decides them from the family's files, refuses a
/// sampled tamper sweep, and the layout's zero-knowledge facts and the
/// tape's hidden-degree bounds hold. Refused: a proof of the other role in
/// a slot (a typed refusal), and the family with `L`'s group 0 capacity
/// one cell short (the setups' check of §4, end to end). The validating
/// setup of `L` records `L`, its stacked SC file's rows its groups'.
#[test]
fn a_family_of_two_modes_loads_and_proves_at_every_role() {
    use morps_snark::recursion::setup::VerifierSetup;
    morps_core::probe::install(on_mark);
    let (arts, files) = family3();
    let dir = Scratch::new("family3");
    cache::write(dir.dir(), &files).expect("the family writes");
    let files = cache::read(dir.dir()).expect("the family reads");
    let fam = cache::family_parts(&files).expect("the directory's family");
    let key = fam.manifest.key();
    let s = ProverSetup::<1, Pads>::of_family(&fam, RoleId(0), &files, LABEL).expect("S's setup");
    let circ = ProverSetup::<1, Clear>::of_family(&fam, RoleId(1), &files, LABEL).expect("S°'s setup");
    let setup = ProverSetup::<2, Pads>::of_family(&fam, RoleId(2), &files, LABEL).expect("L's trusting setup");
    let checked =
        ProverSetup::<2, Pads>::over_family(&fam, RoleId(2), cache::store_of(&files).expect("the store"), &files, LABEL).expect("L's validating setup");
    checked.records().unwrap_or_else(|e| panic!("L's level records L: {e}"));
    let verifier = VerifierSetup::<2, Pads>::of_family(&fam, RoleId(2), &files, LABEL).expect("L's verifier setup");
    assert_eq!((setup.key(), verifier.key(), s.key()), (key, key, key), "every setup's key is the family's");
    let (sp, cp) = (s.first(&Default::default(), proof_seed(0x28B0)), circ.first(&Default::default(), proof_seed(0x28B1)));
    let (sf, cf) = (sp.file().expect("S's proof writes"), cp.file().expect("S°'s proof writes"));
    let verified = |l: &ChainProof<2>, what: &str| {
        assert_eq!(l.art().bytes, arts[2], "{what}: a proof of L");
        l.verify().unwrap_or_else(|e| panic!("{what}: {e}"));
        let acc = verifier.verify(&l.file().expect("the proof writes"), &l.state()).unwrap_or_else(|e| panic!("{what}: its setup verifies it: {e}"));
        assert!(&acc == l.acc(), "{what}: the setup's accumulator is the prover's");
    };
    let l = setup.prove([sp.child().clone(), cp.child().clone()], &Default::default(), proof_seed(0x28B2));
    verified(&l, "L over real children");
    assert!(l.recorded() == l.art().bytes, "the artifact recorded over the proof is the one the shape derived");
    l.compiled_shape().level.layout.check_zk::<Pads>(l.case().pcs.grid()).unwrap_or_else(|e| panic!("its layout's zero-knowledge facts: {e}"));
    morps_core::audit::audit(l.tape()).hidden_degree_bounds().unwrap_or_else(|e| panic!("its hidden-degree bounds: {e}"));
    capacities_are_the_runs(&l);
    decide(&l, &arts, 2);
    decided_from_its_family_dir(&l, &arts, RoleId(2), "family3-dir");
    let decider = family_decider(&l, &arts);
    proof_format::tamper::sweep(
        "L over S and S°",
        &decider,
        &l.file().expect("the proof writes"),
        Expected { label: LABEL, params: &[], state: State::Is(l.state()), role: RoleId(2) },
        None,
        16,
        0x28B3,
    );
    let r = row(&l);
    report(2, &r);
    measured("L: padded over padded S and clear S°", &r);
    use morps_snark::recursion::chain::Handling;
    let kinds = |h: fn(&Handling) -> bool| r.stats.owed.iter().filter(|o| h(&o.handling)).map(|o| o.kind.clone()).collect::<Vec<_>>();
    eprintln!("joined: {:?}\ncubes: {:?}", kinds(|h| matches!(h, Handling::Joined(_))), kinds(|h| !matches!(h, Handling::Joined(_))));
    assert_eq!(r.stats.acc, (6, 10), "its accumulator: six own claims, ten owed objects");
    expect!["gates (3799, 12, 297) terms (2182, 1615) p_len 2881 u (2644, 14); level.system (12, 14) nonzeros [4455, 6736, 7026]; cells (36864, 36098) witness 32768; block (466, 512); pads (2644, 65); stream 72192 B proof 105880 B; as a child: Aux 7759; acc (6, 10)"].assert_eq(&census_line(&l));
    drop(l);
    // Each group's dummy, and each mix of a file and a dummy.
    let d = setup.first(&Default::default(), proof_seed(0x28B4));
    verified(&d, "L over two dummies");
    decide(&d, &arts, 3);
    for (proofs, what) in [
        ([Some(&sf[..]), Some(&cf[..])], "L over two files"),
        ([Some(&sf[..]), None], "L over a file and a dummy clear child"),
        ([None, Some(&cf[..])], "L over a dummy padded child and a file"),
    ] {
        let l = setup.prove_step_files(proofs, &Default::default(), proof_seed(0x28B5)).unwrap_or_else(|e| panic!("{what}: {e}"));
        verified(&l, what);
    }
    // A proof of the other role in a slot: refused by its group's parser.
    let swapped = setup.prove_step_files([Some(&cf[..]), Some(&sf[..])], &Default::default(), proof_seed(0x28B6)).err();
    assert!(matches!(&swapped, Some(LoadError::Child { slot: 0, err }) if matches!(**err, LoadError::File { .. })), "S°'s proof in S's slot: {swapped:?}");
    // `L`'s group 0 one cell short: the setups refuse the family.
    let edited = vec![arts[0].clone(), arts[1].clone(), group_word_edited::<Pads>(&arts[2], 0, 3, |c| c - 1)];
    let short = cache::Family::of(edited).expect("a family");
    let refused = VerifierSetup::<2, Pads>::of_family(&short, RoleId(2), &files, LABEL).err();
    assert!(refused.as_ref().is_some_and(|e| e.to_string().contains("capacities")), "group 0's capacity edited: {refused:?}");
}

// ------------------------------------------ an application at two groups

/// **An application at a level of two groups** (`docs/business-logic.md`
/// §5.4): `{A, P}` at the deployed modes, `A` clear and `P` padded, with
/// the merge on `A`, found by the
/// family finder and keyed through keygen's cache, its directory written
/// and read back; both setups of `A` from it, the validating one recording
/// `A`. `A₀` is a leaf over two dummies, reading neither slot; `P₁` over
/// `A₀` states a value's state, as a level of no application may; `A₂`
/// merges `A₀` and `P₁`, over proofs and over files, verified by its setup,
/// decided from the family's files and its directory, swept by sampled
/// tampers, its census pinned and its layout's zero-knowledge facts and
/// hidden-degree bounds holding. Refused, by the setup's judge and, proved
/// regardless, by `A`'s verifier: the two states swapped between the
/// groups' slots, a `P` of validity flag zero stating a state in the slot
/// the merge opens (a dummy, for the judge), and a false sum.
#[test]
fn an_application_at_two_groups() {
    use morps_snark::recursion::app::{Step, counter, digest, merge};
    use morps_snark::recursion::setup::VerifierSetup;
    morps_core::probe::install(on_mark);
    let g = |role: u32, arity: usize| GroupSpec { role: RoleId(role), arity };
    let mut a = RoleSpec::<2, Clear>::new(vec![g(0, 1), g(1, 1)], dense_search_opts(), merge::rows(), LABEL);
    let mut p = RoleSpec::<1, Pads>::new(vec![g(0, 1)], dense_search_opts(), Default::default(), LABEL);
    let t0 = Instant::now();
    let (key, outcome) = cache::keygen_family(&mut FamilySpec::new().with(&mut a).with(&mut p), find_family);
    eprintln!("{{A, P}} with the merge on A: keygen's cache: {outcome}, {:.1} s", t0.elapsed().as_secs_f64());
    let dir = Scratch::new("family-ap-app");
    cache::write(dir.dir(), &cache::kept_family(&key)).expect("the family writes");
    let files = cache::read(dir.dir()).expect("the family reads");
    let fam = cache::family_parts(&files).expect("the directory's family");
    let arts = &fam.artifacts;
    let sa = ProverSetup::<2, Clear>::of_family(&fam, RoleId(0), &files, LABEL).expect("A's trusting setup");
    let sp = ProverSetup::<1, Pads>::of_family(&fam, RoleId(1), &files, LABEL).expect("P's setup");
    let store = cache::store_of(&files).expect("the store");
    ProverSetup::<2, Clear>::over_family(&fam, RoleId(0), &store, &files, LABEL).expect("A's validating setup").records().expect("A's level records A");
    assert!(sa.proves(&merge::rows()), "A's rows are the merge's");
    let va = VerifierSetup::<2, Clear>::of_family(&fam, RoleId(0), &files, LABEL).expect("A's verifier setup");
    let verified = |l: &ChainProof<2, Clear>, what: &str| {
        l.verify().unwrap_or_else(|e| panic!("{what}: {e}"));
        let acc = va.verify(&l.file().expect("the proof writes"), &l.state()).unwrap_or_else(|e| panic!("{what}: its setup verifies it: {e}"));
        assert!(&acc == l.acc(), "{what}: the setup's accumulator is the prover's");
    };
    let a0 = sa.first(&merge::leaf_step(3), proof_seed(0x2C00));
    verified(&a0, "A₀, a leaf over two dummies");
    let p1 = sp.prove([a0.child().clone()], &Step { state: counter::state(4), payloads: Vec::new() }, proof_seed(0x2C01));
    let (a0f, p1f) = (a0.file().expect("A₀ writes"), p1.file().expect("P₁ writes"));
    let children = || [a0.child().clone(), p1.child().clone()];
    let a2 = sa.prove(children(), &merge::merge_step(3, 4), proof_seed(0x2C02));
    verified(&a2, "A₂, the merge of A₀ and P₁");
    assert_eq!(a2.state(), counter::state(7), "the merge's state is the sum's");
    assert!(a2.recorded() == a2.art().bytes, "the artifact recorded over the proof is the one the shape derived");
    a2.compiled_shape().level.layout.check_zk::<Clear>(a2.case().pcs.grid()).unwrap_or_else(|e| panic!("its layout's zero-knowledge facts: {e}"));
    morps_core::audit::audit(a2.tape()).hidden_degree_bounds().unwrap_or_else(|e| panic!("its hidden-degree bounds: {e}"));
    decide(&a2, arts, 2);
    decided_from_its_family_dir(&a2, arts, RoleId(0), "family-ap-app-dir");
    let expected = Expected { label: LABEL, params: &[], state: State::Is(a2.state()), role: RoleId(0) };
    proof_format::tamper::sweep("A₂'s merge", &family_decider(&a2, arts), &a2.file().expect("A₂ writes"), expected, None, 16, 0x2C03);
    let r = row(&a2);
    report(2, &r);
    measured("A₂: the merge over A₀ and P₁", &r);
    expect!["gates (4052, 12, 44) terms (2403, 1647) p_len 2957 u (2816, 14); level.system (12, 14) nonzeros [4667, 7237, 7503]; cells (66560, 66048) witness 65536; block (501, 512); pads (2816, 65); stream 73760 B proof 105976 B; as a child: Aux 7748; acc (6, 10)"].assert_eq(&census_line(&a2));
    let over = sa.prove_step_files([Some(&a0f[..]), Some(&p1f[..])], &merge::merge_step(3, 4), proof_seed(0x2C02)).expect("the merge over files");
    assert!(over.proof() == a2.proof(), "A₂ over its children's files is A₂ over the proofs");
    drop((a2, over));
    // Each lie refused by the setup's judge, and proved regardless, by `A`'s verifier.
    let mut wrong = merge::merge_step(3, 4);
    wrong.payloads[0] = counter::lane0(8);
    wrong.state = digest(&wrong.payloads[0]);
    let unflagged = || [a0.child().clone(), sp.forged_child(proof_seed(0x2C04), counter::state(4), F128::ZERO)];
    for (what, step, slot1, child) in [
        ("the states swapped between the groups", merge::merge_step(4, 3), Some(&p1f[..]), children()),
        ("a P of flag zero in the slot the merge opens", merge::merge_step(3, 4), None, unflagged()),
        ("a false sum", wrong, Some(&p1f[..]), children()),
    ] {
        let judged = sa.prove_step_files([Some(&a0f[..]), slot1], &step, proof_seed(0x2C05));
        assert!(judged.is_err(), "{what}: the setup's judge proved it");
        refused_by_its_verifier(what, &|| sa.prove(child.clone(), &step, proof_seed(0x2C06)));
    }
}

// ------------------------------------------------------ the family {A, P}

/// **`{A, P}`'s roles** under [`LABEL`] ([`morps_snark::testing::family::ap_roles`]).
fn ap_roles(search_a: morps_pcs::SearchOpts, search_p: morps_pcs::SearchOpts) -> (RoleSpec<2, Clear>, RoleSpec<1, Pads>) {
    morps_snark::testing::family::ap_roles(search_a, search_p, LABEL)
}

/// **`{A, P}`'s key, through keygen's cache** ([`cache::keygen_family`]),
/// its directory written and read back, built once a process.
struct Ap {
    /// The family.
    fam: cache::Family,
    /// Its directory, read back.
    files: cache::Files,
}

static AP: OnceLock<Ap> = OnceLock::new();

/// [`Ap`], made on first use: keygen's cache at the shape [`find_family`]
/// finds, timed.
fn ap() -> &'static Ap {
    AP.get_or_init(|| {
        let t0 = Instant::now();
        let (key, outcome) = morps_snark::testing::family::ap_key(LABEL);
        eprintln!("{{A, P}}: keygen's cache: {outcome}, {:.1} s", t0.elapsed().as_secs_f64());
        let dir = Scratch::new("family-ap");
        cache::write(dir.dir(), &cache::kept_family(&key)).expect("the family writes");
        let files = cache::read(dir.dir()).expect("the family reads");
        let fam = cache::family_parts(&files).expect("the directory's family");
        assert!(fam.artifacts == key.family.artifacts, "the directory's family is keygen's");
        // Each role's artifact and prover key, and the CART files the two share.
        let named = |r: usize| {
            let h = morps_field::hex::encode(&fam.manifest.hashes()[r]);
            files.0.iter().filter(|(n, _)| n.starts_with(&h)).map(|(n, b)| format!("{n}: {} B", b.len())).collect::<Vec<_>>()
        };
        let carts: Vec<usize> = files.0.iter().filter(|(n, _)| n.ends_with(".cart")).map(|(_, b)| b.len()).collect();
        eprintln!(
            "{{A, P}}: directory {} files, {} B; A {:?}; P {:?}; {} CART files, {} B",
            files.0.len(),
            files.0.values().map(|b| b.len()).sum::<usize>(),
            named(0),
            named(1),
            carts.len(),
            carts.iter().sum::<usize>()
        );
        Ap { fam, files }
    })
}

/// **`{A, P}`'s keygen converges, and both setups load each role from its
/// directory** (`docs/family-setup.md` §3, §5, F5): the family's shape
/// found ([`find_family`], each role's `Declared` pinned), built at it
/// ([`build_family`], the rounds and the builds that stepped off printed),
/// keygen's family the build's; from the family directory, written and
/// read back, the trusting and the validating prover setup and the
/// verifier's setup of each role, the validating ones recording their
/// role; and a proof of `A` over two dummies and one of `P` over it, whose
/// shapes and artifacts are the analytic ones, each verified by its
/// role's verifier setup.
#[test]
fn the_family_a_p_is_found_and_its_setups_load_every_role() {
    use morps_snark::recursion::setup::VerifierSetup;
    morps_core::probe::install(on_mark);
    let (mut a, mut p) = ap_roles(dense_search_opts(), dense_search_opts());
    let t0 = Instant::now();
    let declared = find_family(&mut FamilySpec::new().with(&mut a).with(&mut p)).expect("{A, P}'s shape");
    eprintln!("{{A, P}}: found in {:.1} s: {declared:?}", t0.elapsed().as_secs_f64());
    expect!["Declared { pcs: PcsShape { grid: Grid { p_rows: 64, committed: 36, l_rows: 1, log_wit_cols: 10 }, log_domain: 16, n_queries: 38, grind: Grind { query: 15, fold: 8 } }, capacities: [8192, 6127] }"].assert_eq(&format!("{:?}", declared.0[0]));
    expect!["Declared { pcs: PcsShape { grid: Grid { p_rows: 64, committed: 37, l_rows: 6, log_wit_cols: 9 }, log_domain: 15, n_queries: 39, grind: Grind { query: 16, fold: 7 } }, capacities: [7627] }"].assert_eq(&format!("{:?}", declared.0[1]));
    let t0 = Instant::now();
    let walked = build_family(&mut FamilySpec::new().with(&mut a).with(&mut p), &declared).expect("{A, P} at its found shape");
    eprintln!("{{A, P}}: built in {} rounds, {:.1} s; stepped off {:?}", walked.rounds, t0.elapsed().as_secs_f64(), walked.stepped_off);
    let (aa, pa) = (a.analytic(&walked, RoleId(0)), p.analytic(&walked, RoleId(1)));
    eprintln!("A: {}P: {}", aa.report(), pa.report());
    let Ap { fam, files } = ap();
    assert!(fam.artifacts == [aa.art.bytes.clone(), pa.art.bytes.clone()], "keygen's family is the build's");
    let key = fam.manifest.key();
    let store = cache::store_of(files).expect("the store");
    let sa = ProverSetup::<2, Clear>::of_family(fam, RoleId(0), files, LABEL).expect("A's trusting setup");
    let sp = ProverSetup::<1, Pads>::of_family(fam, RoleId(1), files, LABEL).expect("P's trusting setup");
    ProverSetup::<2, Clear>::over_family(fam, RoleId(0), &store, files, LABEL).expect("A's validating setup").records().expect("A's level records A");
    ProverSetup::<1, Pads>::over_family(fam, RoleId(1), &store, files, LABEL).expect("P's validating setup").records().expect("P's level records P");
    let va = VerifierSetup::<2, Clear>::of_family(fam, RoleId(0), files, LABEL).expect("A's verifier setup");
    let vp = VerifierSetup::<1, Pads>::of_family(fam, RoleId(1), files, LABEL).expect("P's verifier setup");
    assert_eq!((sa.key(), sp.key(), va.key(), vp.key()), (key, key, key, key), "every setup's key is the family's");
    let a0 = sa.first(&Default::default(), proof_seed(0x2900));
    let ra = row(&a0);
    let a0f = a0.file().expect("A's proof writes");
    let p1 = sp.prove_step_files([Some(&a0f[..])], &Default::default(), proof_seed(0x2901)).expect("P over A's proof");
    let rp = row(&p1);
    same_as_proven(&aa, &ra, &a0.recorded(), "A");
    same_as_proven(&pa, &rp, &p1.recorded(), "P");
    for (acc, l, what) in [(va.verify(&a0f, &a0.state()), a0.acc(), "A"), (vp.verify(&p1.file().expect("P's proof writes"), &p1.state()), p1.acc(), "P")] {
        assert!(&acc.unwrap_or_else(|e| panic!("{what}: its verifier setup verifies it: {e}")) == l, "{what}: the setup's accumulator is the prover's");
    }
}

/// **`{A, P}`'s owed objects, as text**: each owed object's kind, joined or
/// in a cube.
fn owed_kinds(r: &Row) -> String {
    use morps_snark::recursion::chain::Handling;
    let kinds = |joined: bool| r.stats.owed.iter().filter(|o| matches!(o.handling, Handling::Joined(_)) == joined).map(|o| o.kind.clone()).collect::<Vec<_>>();
    format!("joined {:?}; cubes {:?}", kinds(true), kinds(false))
}

/// **`{A, P}`'s chain to depth 4, every slot kind real and dummy**
/// (`docs/family-setup.md` §2.5, F6): from the family directory, `A₀` over
/// two dummies, `P₁` over `A₀`, `A₂` over `(A₀, P₁)`, `P₃` over `A₂`, and
/// `A₄` over `(A₂, dummy)` and over `(dummy, P₃)`, each over its children's
/// proof files; each verified by its role's verifier setup (the prover's
/// accumulator), decided from the family's files; `A₂` and `P₃` decided
/// from their family directory with its refusals, swept by sampled tampers,
/// and their census pinned; `P`'s layout's zero-knowledge facts and its
/// tape's hidden-degree bounds hold. `A₂` over its children as proofs
/// (`ProverSetup::prove`) is the proof over their files. The family
/// directory's bytes by role are printed.
#[test]
fn the_family_a_p_chain_is_proved_and_decided() {
    use morps_snark::recursion::setup::VerifierSetup;
    morps_core::probe::install(on_mark);
    let Ap { fam, files } = ap();
    let arts = &fam.artifacts;
    let sa = ProverSetup::<2, Clear>::of_family(fam, RoleId(0), files, LABEL).expect("A's setup");
    let sp = ProverSetup::<1, Pads>::of_family(fam, RoleId(1), files, LABEL).expect("P's setup");
    let va = VerifierSetup::<2, Clear>::of_family(fam, RoleId(0), files, LABEL).expect("A's verifier setup");
    let vp = VerifierSetup::<1, Pads>::of_family(fam, RoleId(1), files, LABEL).expect("P's verifier setup");
    fn checked<const K: usize, M: LevelMode>(l: &ChainProof<K, M>, v: &VerifierSetup<K, M>, arts: &[Vec<u8>], k: usize, what: &str) -> (Vec<u8>, Row) {
        l.verify().unwrap_or_else(|e| panic!("{what}: {e}"));
        let file = l.file().expect("the proof writes");
        let acc = v.verify(&file, &l.state()).unwrap_or_else(|e| panic!("{what}: its verifier setup verifies it: {e}"));
        assert!(&acc == l.acc(), "{what}: the setup's accumulator is the prover's");
        decide(l, arts, k);
        let r = row(l);
        report(k, &r);
        measured(what, &r);
        eprintln!("{what}: {}", owed_kinds(&r));
        let out: Vec<String> = l.acc().owed.iter().map(|o| format!("{} {:02x}{:?}", o.call.id, o.call.digest[0], o.call.matrix_dims())).collect();
        eprintln!("{what}: its outgoing owed claims {out:?}");
        (file, r)
    }
    let morps_snark::testing::family::ApChain { a0, p1, a2, p3 } = morps_snark::testing::family::ap_chain(&sa, &sp);
    checked(&a0, &va, arts, 0, "A₀ over two dummies");
    checked(&p1, &vp, arts, 1, "P₁ over A₀");
    let (a2f, ra) = checked(&a2, &va, arts, 2, "A₂ over (A₀, P₁)");
    let again = sa.prove([a0.child().clone(), p1.child().clone()], &Default::default(), proof_seed(0x2A02));
    assert!(again.proof() == a2.proof(), "A₂ over its children as proofs is A₂ over their files");
    let (p3f, rp) = checked(&p3, &vp, arts, 3, "P₃ over A₂");
    p3.compiled_shape().level.layout.check_zk::<Pads>(p3.case().pcs.grid()).unwrap_or_else(|e| panic!("P's layout's zero-knowledge facts: {e}"));
    morps_core::audit::audit(p3.tape()).hidden_degree_bounds().unwrap_or_else(|e| panic!("P's hidden-degree bounds: {e}"));
    for (proofs, what) in [([Some(&a2f[..]), None], "A₄ over (A₂, a dummy P)"), ([None, Some(&p3f[..])], "A₄ over (a dummy A, P₃)")] {
        let a4 = sa.prove_step_files(proofs, &Default::default(), proof_seed(0x2A04)).unwrap_or_else(|e| panic!("{what}: {e}"));
        checked(&a4, &va, arts, 4, what);
    }
    decided_from_its_family_dir(&a2, arts, RoleId(0), "family-ap-a");
    decided_from_its_family_dir(&p3, arts, RoleId(1), "family-ap-p");
    let (da, dp) = (family_decider(&a2, arts), family_decider(&p3, arts));
    for (decider, file, l, role, seed) in [(&da, &a2f, a2.state(), RoleId(0), 0x2A05u64), (&dp, &p3f, p3.state(), RoleId(1), 0x2A06)] {
        let expected = Expected { label: LABEL, params: &[], state: State::Is(l), role };
        proof_format::tamper::sweep(&format!("{{A, P}} role {}", role.0), decider, file, expected, None, 16, seed);
    }
    // The directory's bytes by role: each role's artifact, prover key and
    // the CART files its proofs' files reach, those both reach shared.
    let carts = |c: &Child| cache::carts(&c.files).expect("the files emit").0.into_keys().collect::<std::collections::BTreeSet<_>>();
    let (ca, cp) = (carts(a2.child()), carts(p3.child()));
    let bytes = |names: &mut dyn Iterator<Item = &String>| names.map(|n| files.0[n].len()).sum::<usize>();
    let own = |r: usize| {
        let h = morps_field::hex::encode(&fam.manifest.hashes()[r]);
        files.0.iter().filter(|(n, _)| n.starts_with(&h)).map(|(_, b)| b.len()).sum::<usize>()
    };
    eprintln!(
        "{{A, P}}'s directory: A's artifact and prover key {} B, its own CART files {} B ({}); P's {} B, {} B ({}); shared CART files {} B ({}); all {} B in {} files",
        own(0),
        bytes(&mut ca.difference(&cp)),
        ca.difference(&cp).count(),
        own(1),
        bytes(&mut cp.difference(&ca)),
        cp.difference(&ca).count(),
        bytes(&mut ca.intersection(&cp)),
        ca.intersection(&cp).count(),
        files.0.values().map(|b| b.len()).sum::<usize>(),
        files.0.len()
    );
    eprintln!("A: {}\nP: {}", census_line(&a2), census_line(&p3));
    let (sa2, sp3) = (&ra.stats, &rp.stats);
    eprintln!(
        "census: A proof {} B stream {} B own Aux {} muls {} FS {} perms {} D {} rows {} acc {:?}; P proof {} B stream {} B own Aux {} muls {} FS {} perms {} D {} rows {} acc {:?}",
        sa2.proof_bytes,
        sa2.stream_bytes,
        sa2.own_aux,
        sa2.verifier_muls,
        sa2.fs_blocks,
        sa2.verify_perms,
        ra.shape.dense_bits,
        ra.shape.pcs.grid.committed + ra.shape.pcs.grid.l_rows,
        sa2.acc,
        sp3.proof_bytes,
        sp3.stream_bytes,
        sp3.own_aux,
        sp3.verifier_muls,
        sp3.fs_blocks,
        sp3.verify_perms,
        rp.shape.dense_bits,
        rp.shape.pcs.grid.committed + rp.shape.pcs.grid.l_rows,
        sp3.acc
    );
    expect!["gates (3994, 12, 102) terms (2358, 1634) p_len 2901 u (2794, 14); level.system (12, 14) nonzeros [4608, 7125, 7418]; cells (66560, 66048) witness 65536; block (501, 512); pads (2794, 65); stream 73408 B proof 105624 B; as a child: Aux 7422; acc (6, 10)"].assert_eq(&census_line(&a2));
    expect!["gates (3260, 12, 836) terms (1779, 1479) p_len 2493 u (2235, 14); level.system (12, 14) nonzeros [3834, 5598, 5867]; cells (35840, 35394) witness 32768; block (252, 256); pads (2235, 65); stream 57424 B proof 94232 B; as a child: Aux 6109; acc (5, 11)"].assert_eq(&census_line(&p3));
    expect![[r#"joined ["R", "map", "level.system", "level.system", "unpack"]; cubes ["contraction of region.fixed.framing", "contraction of region.fixed.label", "contraction of region.fixed.framing", "contraction of region.fixed.label", "contraction of region.fixed.framing", "contraction of region.fixed.label", "R", "unpack", "V", "V"]"#]].assert_eq(&owed_kinds(&ra));
    expect![[r#"joined ["map", "level.system", "R", "unpack"]; cubes ["R", "contraction of region.fixed.framing", "contraction of region.fixed.label", "contraction of region.fixed.framing", "contraction of region.fixed.label", "level.system", "contraction of region.fixed.framing", "contraction of region.fixed.label", "V", "V", "unpack"]"#]].assert_eq(&owed_kinds(&rp));
}

/// **`{A, P}`'s search closes through a cycle** (`docs/family-setup.md`
/// §3.6): at `ρ_A = 1/64`, `ρ_P = 1/256` and a 100-bit target (at
/// the deployed 120 this pair closes without a cycle) the search's
/// declared shapes turn in a cycle of two rounds, `A` between 32 rows over $$ 2^{10} $$
/// columns and 63 over $$ 2^{9} $$; its latest round is held at the
/// capacities pinned here, and the family builds there. From shapes alone.
#[test]
fn the_family_search_closes_through_its_cycle() {
    let at = |r: usize| morps_pcs::SearchOpts { rate0: Some(r), target: 100.0, ..dense_search_opts() };
    let (mut a, mut p) = ap_roles(at(6), at(8));
    let declared = find_family(&mut FamilySpec::new().with(&mut a).with(&mut p)).expect("the cycle's latest round, held");
    expect!["FamilyDeclared([Declared { pcs: PcsShape { grid: Grid { p_rows: 64, committed: 33, l_rows: 1, log_wit_cols: 10 }, log_domain: 16, n_queries: 31, grind: Grind { query: 14, fold: 0 } }, capacities: [8192, 6423] }, Declared { pcs: PcsShape { grid: Grid { p_rows: 64, committed: 35, l_rows: 6, log_wit_cols: 9 }, log_domain: 17, n_queries: 23, grind: Grind { query: 16, fold: 0 } }, capacities: [7300] }])"].assert_eq(&format!("{declared:?}"));
    let walked = build_family(&mut FamilySpec::new().with(&mut a).with(&mut p), &declared).expect("{A, P} at its found shape");
    assert_eq!((walked.rounds, walked.stepped_off), (7, vec![vec![], vec![]]), "the walk's rounds and the builds that stepped off");
}

/// **WHAT-IF over `{A, P}`'s rates** (`docs/family-setup.md` §7.2): the
/// family found and built at `ρ_P ∈ {1/64, 1/256, 1/1024}` × `ρ_A ∈ {1/16,
/// 1/64}`, each role's grind the search's, and each role's shape, own
/// `Aux`, permutations a child and proof bound printed, or that its search
/// does not close. From shapes alone.
///
/// ```text
/// cargo test --profile check-release -p morps-snark --test fixed_point the_family_rate_sweep -- --ignored --nocapture
/// ```
#[test]
#[ignore = "measurement"]
fn the_family_rate_sweep() {
    for rho_p in [6usize, 8, 10] {
        for rho_a in [4usize, 6] {
            let at = |r: usize| morps_pcs::SearchOpts { rate0: Some(r), ..dense_search_opts() };
            let (mut a, mut p) = ap_roles(at(rho_a), at(rho_p));
            let t0 = Instant::now();
            // A point whose search does not close is reported, not fitted.
            let declared = match find_family(&mut FamilySpec::new().with(&mut a).with(&mut p)) {
                Ok(declared) => declared,
                Err(e) => {
                    eprintln!("sweep rho_A 1/2^{rho_a} rho_P 1/2^{rho_p}: refused, {e:?} ({:.1} s)", t0.elapsed().as_secs_f64());
                    continue;
                }
            };
            let walked = build_family(&mut FamilySpec::new().with(&mut a).with(&mut p), &declared).expect("{A, P} at its found shape");
            let (sa, sp) = (a.analytic(&walked, RoleId(0)).stats(), p.analytic(&walked, RoleId(1)).stats());
            let grid = |d: &Declared| (d.pcs.grid.committed + d.pcs.grid.l_rows, d.pcs.log_domain, d.pcs.n_queries, d.pcs.grind.query);
            eprintln!(
                "sweep rho_A 1/2^{rho_a} rho_P 1/2^{rho_p}: A proof <= {} B (Aux {}, perms {}, PCS {:?}), P proof <= {} B (Aux {}, perms {}, PCS {:?}); {} rounds, stepped off {:?}, {:.1} s",
                sa.proof_bytes_max,
                sa.own_aux,
                sa.child_perms,
                grid(&declared.0[0]),
                sp.proof_bytes_max,
                sp.own_aux,
                sp.child_perms,
                grid(&declared.0[1]),
                walked.rounds,
                walked.stepped_off,
                t0.elapsed().as_secs_f64()
            );
        }
    }
}
