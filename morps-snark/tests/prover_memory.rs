//! **The prover's peak heap, held to a budget** (`docs/prover-cost.md`
//! §8): `S₂`'s level at `K = 2`, over two distinct children — the level
//! `mem_phases setup 2` builds and proves — its setup's and its proof's
//! peaks ([`proof_meter`]) recorded, and the test failing when it moves by
//! more than the headroom. A binary of its own, with one test: the
//! counting allocator is process-wide, so any test beside it would
//! allocate inside the bracket. Run it with
//!
//! ```text
//! cargo test -p morps-snark --profile check-release --test prover_memory -- --nocapture
//! ```

#![allow(clippy::disallowed_methods, reason = "a test/example/bench crate: the truncating zip is allowed (clippy.toml)")]

use morps_artifact::mode::Pads;
use morps_core::testing::meter;
use morps_snark::recursion::cache;
use morps_snark::recursion::chain::proof_seed;
use morps_snark::recursion::setup::{FamilySetup, ProverSetup};

mod proof_meter;
#[allow(dead_code, reason = "shared by path with `synthetic_family.rs`")]
#[path = "support/synthetic.rs"]
mod synthetic;

use proof_meter::Budget;

#[global_allocator]
static ALLOC: meter::Counting = meter::Counting;

/// The chain's label, `fixed_point.rs`'s, so keygen's cache entry is that
/// binary's.
const LABEL: &[u8] = b"morps-chain";

/// **The recorded figures**, bytes above each stage's start, single
/// thread. Debug assertions allocate more, so `check-asserts` has its own.
/// `setup_kept` includes the decoded tape and level shape the setup owns,
/// and the selector's stacks, which keygen no longer warms for it,
/// and its own unpack matrix, which keygen's proofs no longer lend it.
const RECORDED: Budget = if cfg!(debug_assertions) {
    Budget { setup_peak: 3_590_373, setup_kept: 3_580_791, step_peak: 26_082_715, proof_peak: 23_436_906 }
} else {
    Budget { setup_peak: 3_435_801, setup_kept: 3_435_734, step_peak: 19_363_660, proof_peak: 16_727_147 }
};
/// How far a figure may move either way before its record must.
const HEADROOM: usize = 1 << 18;

/// **`S₂`'s prover stays within its memory budget**: keygen (through its
/// cache) and two distinct first proofs over fillers; then, three times in
/// one thread, the setup built from `S₂` and keygen's key directory
/// (`ProverSetup::new`, as a prover starts) and the next
/// proof made through it over the two. Each figure is the same every run
/// and within the headroom of [`RECORDED`].
#[test]
fn s2_prover_is_within_its_memory_budget() {
    morps_core::probe::install(proof_meter::on_mark);
    let (found, _) = cache::keygen::<2, Pads>(LABEL, Default::default());
    let firsts = ProverSetup::<2>::from_key(&found, LABEL).expect("S₂'s setup").firsts("first");
    let entry = cache::kept(&found);
    drop(found);
    let children = [firsts[0].child().clone(), firsts[1].child().clone()];
    let art = firsts[0].art().bytes.clone();
    drop(firsts);
    let runs = proof_meter::single_threaded(
        3,
        || ProverSetup::<2>::new(&art, &entry, LABEL).expect("the setup"),
        |setup| setup.prove(children.clone(), &Default::default(), proof_seed(0x100)),
    );
    proof_meter::assert_budget("S₂'s level at K = 2", &runs, &RECORDED, HEADROOM);
    timed("S₂", &runs);
    baseline::<1, Pads>("S");
    baseline::<2, morps_artifact::mode::Clear>("clear S₂");
    family_provers_are_within_their_memory_budgets();
    synthetic_provers_are_within_their_memory_budgets();
    the_family_context_is_within_its_memory_budget();
}

/// **A baseline, printed, not held**: the self-recursive level of arity
/// `K` at mode `M` (`docs/family-setup.md` §7.5), its step over its first
/// proofs, as [`s2_prover_is_within_its_memory_budget`]'s.
fn baseline<const K: usize, M: morps_snark::recursion::LevelMode + Send + Sync>(what: &str) {
    let (found, _) = cache::keygen::<K, M>(LABEL, Default::default());
    let firsts = ProverSetup::<K, M>::from_key(&found, LABEL).expect("the setup").firsts("first");
    let children: [_; K] = std::array::from_fn(|i| firsts[i].child().clone());
    drop(firsts);
    let runs = proof_meter::single_threaded(
        3,
        || ProverSetup::<K, M>::from_key(&found, LABEL).expect("the setup"),
        |setup| setup.prove(children.clone(), &Default::default(), proof_seed(0x100)),
    );
    for r in &runs {
        eprintln!(
            "{what}: prover {:.3} s CPU, {:.3} s less the grind, proof peak {} B, step peak {} B, setup peak {} B, kept {} B, setup {:.1} ms CPU",
            r.proof.cpu,
            r.proof.less_grind(),
            r.proof.above(),
            r.step_peak,
            r.setup_peak,
            r.setup_kept,
            r.setup_cpu * 1e3
        );
    }
}

/// **`A`'s recorded figures** (`docs/family-setup.md` §7), as
/// [`RECORDED`] without debug assertions: `A`'s step over a proof of each
/// role. A `check-asserts` build's figures are not recorded, and not
/// held.
const RECORDED_A: Budget = Budget { setup_peak: 8_166_987, setup_kept: 7_533_026, step_peak: 21_966_900, proof_peak: 17_525_667 };
/// [`RECORDED_A`] for `P`'s step over a proof of `A`.
const RECORDED_P: Budget = Budget { setup_peak: 7_642_432, setup_kept: 7_192_987, step_peak: 14_535_989, proof_peak: 12_013_784 };

/// Each run's prover CPU, less its grind (whose nonce count is the
/// transcript's, `docs/prover-cost.md` §7), and wall seconds, single
/// thread.
fn timed(what: &str, runs: &[proof_meter::Stages]) {
    for (i, r) in runs.iter().enumerate() {
        eprintln!(
            "{what} run {i}: prover {:.3} s CPU, {:.3} s less the grind, {:.3} s wall, proof peak {} B",
            r.proof.cpu,
            r.proof.less_grind(),
            r.proof.wall,
            r.proof.above()
        );
    }
}

/// **`{A, P}`'s provers stay within their memory budgets**, in
/// [`s2_prover_is_within_its_memory_budget`]'s thread after `S₂`'s: the
/// family's key through keygen's cache (`fixed_point.rs`'s `{A, P}`), a
/// first proof of `A` and one of `P` over it; then three times each, the
/// trusting setup of the role from the family directory and its step: `A`
/// over the two, `P` over the proof of `A`.
fn family_provers_are_within_their_memory_budgets() {
    use morps_artifact::family::RoleId;
    use morps_artifact::mode::Clear;
    use morps_snark::recursion::finder::{FamilySpec, GroupSpec, RoleSpec, dense_search_opts, find_family};
    let g = |role: u32, arity: usize| GroupSpec { role: RoleId(role), arity };
    let mut a = RoleSpec::<2, Clear>::new(vec![g(0, 1), g(1, 1)], dense_search_opts(), Default::default(), LABEL);
    let mut p = RoleSpec::<1, Pads>::new(vec![g(0, 1)], dense_search_opts(), Default::default(), LABEL);
    let (key, _) = cache::keygen_family(&mut FamilySpec::new().with(&mut a).with(&mut p), find_family);
    let dir = cache::kept_family(&key);
    let fam = key.family;
    let a0 = ProverSetup::<2, Clear>::of_family(&fam, RoleId(0), &dir, LABEL).expect("A's setup").first(&Default::default(), proof_seed(0x2B00));
    let p1 = ProverSetup::<1, Pads>::of_family(&fam, RoleId(1), &dir, LABEL).expect("P's setup").prove(
        [a0.child().clone()],
        &Default::default(),
        proof_seed(0x2B01),
    );
    let (ca, cp) = (a0.child().clone(), p1.child().clone());
    drop((a0, p1));

    let runs = proof_meter::single_threaded(
        3,
        || ProverSetup::<2, Clear>::of_family(&fam, RoleId(0), &dir, LABEL).expect("A's setup"),
        |setup| setup.prove([ca.clone(), cp.clone()], &Default::default(), proof_seed(0x2B02)),
    );
    timed("A", &runs);
    if !cfg!(debug_assertions) {
        proof_meter::assert_budget("A's level", &runs, &RECORDED_A, HEADROOM);
    }
    let runs = proof_meter::single_threaded(
        3,
        || ProverSetup::<1, Pads>::of_family(&fam, RoleId(1), &dir, LABEL).expect("P's setup"),
        |setup| setup.prove([ca.clone()], &Default::default(), proof_seed(0x2B03)),
    );
    timed("P", &runs);
    if !cfg!(debug_assertions) {
        proof_meter::assert_budget("P's level", &runs, &RECORDED_P, HEADROOM);
    }
}

/// **The synthetic family's recorded figures** (`docs/public-api.md`
/// §3.5), as [`RECORDED_A`]: `bob.receive` (`A` over its real children,
/// `bob.genesis` and `alice.prepare`).
const RECORDED_SYNTHETIC_A: Budget = Budget { setup_peak: 13_150_885, setup_kept: 12_507_779, step_peak: 26_520_867, proof_peak: 21_880_398 };
/// [`RECORDED_SYNTHETIC_A`] for `alice.prepare` (`P` over `alice.exclude`).
const RECORDED_SYNTHETIC_P: Budget = Budget { setup_peak: 12_593_462, setup_kept: 12_160_669, step_peak: 15_704_513, proof_peak: 13_126_544 };

/// **The synthetic family's provers stay within their memory budgets**,
/// after `{A, P}`'s: its history proved; then three times each, the role's
/// trusting setup from the family directory and its case proved through it
/// over its real children: `bob.receive` by `A`, `alice.prepare` by `P`.
/// Each setup keeps less than its application's rows in bit form would take.
fn synthetic_provers_are_within_their_memory_budgets() {
    use morps_artifact::mode::Clear;
    use morps_snark::recursion::app::synthetic::{A, P, account_rows};
    use synthetic::{LABEL, PARAMS, at, fixture, seed};
    let f = fixture();
    let child = |n: Option<usize>| f.proofs[n.expect("a real child")].child().clone();
    let (r, p) = (at("bob.receive"), at("alice.prepare"));
    let (cr, cp) = (&f.cases[r], &f.cases[p]);
    let receive = [child(cr.children[0]), child(cr.children[1])];
    let runs = proof_meter::single_threaded(
        3,
        || ProverSetup::<2, Clear>::of_family(&f.fam, A, &f.files, LABEL).and_then(|s| s.at_params(&PARAMS)).expect("A's setup"),
        |s| s.prove(receive.clone(), &cr.step, seed(r as u64)),
    );
    timed("synthetic bob.receive (A)", &runs);
    if !cfg!(debug_assertions) {
        proof_meter::assert_budget("synthetic bob.receive (A)", &runs, &RECORDED_SYNTHETIC_A, HEADROOM);
    }
    // A setup holds its application's rows as `R` does, not in keygen's
    // bit form, which alone would outweigh all it keeps.
    let bit_form = account_rows().entries.len() * std::mem::size_of::<morps_snark::wiring::padded::AppEntry>();
    assert!(runs.iter().all(|r| r.setup_kept < bit_form), "A's setup keeps {} bytes, the bit-form rows are {bit_form}", runs[0].setup_kept);
    let prepare = [child(cp.children[0])];
    let runs = proof_meter::single_threaded(
        3,
        || ProverSetup::<1, Pads>::of_family(&f.fam, P, &f.files, LABEL).and_then(|s| s.at_params(&PARAMS)).expect("P's setup"),
        |s| s.prove(prepare.clone(), &cp.step, seed(p as u64)),
    );
    timed("synthetic alice.prepare (P)", &runs);
    if !cfg!(debug_assertions) {
        proof_meter::assert_budget("synthetic alice.prepare (P)", &runs, &RECORDED_SYNTHETIC_P, HEADROOM);
    }
}

/// **The family context's recorded figures** (`docs/setup-memory.md` §1,
/// §10), bytes above the stage's start, single thread, without debug
/// assertions: the synthetic family's key directory decoded from its bytes
/// and, held together, the family's setup, a prover of `A` and one of `P`
/// from it and the family's verifier, with the directory less its prover
/// keys, as `morps::Setup` holds them. The peak is the load's
/// high-water; kept is the whole context.
const RECORDED_CONTEXT: Context = Context { peak: 21_179_518, kept: 19_621_418 };
/// The family's verifier alone over the directory decoded, as
/// [`RECORDED_CONTEXT`].
const RECORDED_CONTEXT_VERIFIER: Context = Context { peak: 3_938_580, kept: 2_562_192 };
/// The bytes of the synthetic family's key directory (`MORPSD01`): what a
/// prover loads.
const RECORDED_CONTEXT_KEY_BYTES: usize = 4_004_329;

/// What a load is held to: its peak and what it keeps.
struct Context {
    peak: usize,
    kept: usize,
}

/// **The family's verifier over `dir`**, as `morps::Verifier::new` builds
/// it: the decider over the directory's CART files, the family admitted,
/// every role at the deployed target.
fn verifier_of(dir: &cache::Files) -> morps_decider::Decider {
    let family = cache::family_view(dir).expect("the family");
    let mut decider = morps_decider::Decider::new(cache::store_of(dir).expect("the store"), morps_snark::recursion::leaf_table());
    decider.admit_family(&family.manifest.encode(), &family.artifacts).expect("the family admits");
    for hash in family.manifest.hashes() {
        let admitted = decider.admitted(hash).expect("admitted");
        admitted.security().and_then(|s| s.reaches(morps_artifact::security::Target::default().bits())).expect("the deployed target");
    }
    decider
}

/// **The family context stays within its memory budget**
/// (`docs/setup-memory.md` §1), after the synthetic family's provers: three
/// times, the family's key directory decoded from its bytes, the family's
/// setup and its provers of `A` and `P`, and the verifier built over it and
/// held; then the verifier alone over the directory decoded.
/// The step decides `alice.prepare`'s proof (the child check).
fn the_family_context_is_within_its_memory_budget() {
    use morps_artifact::mode::Clear;
    use morps_snark::recursion::app::synthetic::{A, P};
    use synthetic::{LABEL, at, fixture};
    let f = fixture();
    let bytes = f.files.encode();
    let p = at("alice.prepare");
    let decide = |d: &morps_decider::Decider| d.decide(&f.bytes[p], f.expected(p)).map(drop).expect("the child check");
    let runs = proof_meter::single_threaded(
        3,
        || {
            let dir = cache::Files::decode(&bytes).expect("the directory");
            let family = cache::family_view(&dir).expect("the family");
            let setup = FamilySetup::new(&family, &dir, LABEL).expect("the family's setup");
            let a = setup.prover::<2, Clear>(&family, A).expect("A's prover");
            let p = setup.prover::<1, Pads>(&family, P).expect("P's prover");
            let v = verifier_of(&dir);
            // What `morps::Setup` keeps of the directory: all but the prover keys.
            let ext = format!(".{}", morps_snark::recursion::prover_key::EXT);
            let kept = cache::Files(dir.0.iter().filter(|(n, _)| !n.ends_with(&ext)).map(|(n, b)| (n.clone(), b.clone())).collect());
            (setup, kept, a, p, v)
        },
        |(.., v)| decide(v),
    );
    context("the family context", &runs, &RECORDED_CONTEXT);
    let dir = cache::Files::decode(&bytes).expect("the directory");
    let runs = proof_meter::single_threaded(3, || verifier_of(&dir), decide);
    context("the family context's verifier", &runs, &RECORDED_CONTEXT_VERIFIER);
    eprintln!("the family's key directory: {} files, {} B", dir.0.len(), bytes.len());
    assert_eq!(bytes.len(), RECORDED_CONTEXT_KEY_BYTES, "the synthetic family's key directory moved");
}

/// `runs` printed and, without debug assertions, held to `recorded`: each
/// figure the same every run and within the headroom of its record.
fn context(what: &str, runs: &[proof_meter::Stages], recorded: &Context) {
    for (i, r) in runs.iter().enumerate() {
        eprintln!(
            "{what} run {i}: setup peak {} B, kept {} B, setup {:.1} ms CPU; a verdict's peak {} B",
            r.setup_peak,
            r.setup_kept,
            r.setup_cpu * 1e3,
            r.step_peak
        );
    }
    let figures = |r: &proof_meter::Stages| (r.setup_peak, r.setup_kept);
    assert!(runs.iter().all(|r| figures(r) == figures(&runs[0])), "{what}: the figures are not reproducible");
    let (peak, kept) = figures(&runs[0]);
    if !cfg!(debug_assertions) {
        assert!(peak.abs_diff(recorded.peak) <= HEADROOM, "{what}: the peak moved: measured {peak}, recorded {}", recorded.peak);
        assert!(kept.abs_diff(recorded.kept) <= HEADROOM, "{what}: what it keeps moved: measured {kept}, recorded {}", recorded.kept);
    }
}
