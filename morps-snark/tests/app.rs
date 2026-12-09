//! **An application end to end** (`docs/business-logic.md`): a counter whose
//! state is a hash of its value, under two transitions: `Genesis`, which
//! reads no child, and `Increment`, which opens its child's state.
//!
//! ```text
//! cargo test --release -p morps-snark --test all app:: -- --nocapture
//! ```

use morps_artifact::mode::Pads;
use std::sync::OnceLock;

use morps_decider::{Expected, State};
use morps_hash::prg::ProverSeed;
use morps_snark::recursion::app::{Builder, Lin, PAYLOAD_BYTES, Step, counter, digest, digest_bit, fill_selector, merge};
use morps_snark::recursion::cache::{self, LoadError};
use morps_snark::recursion::setup::{ChainProof, Key, ProverSetup, VerifierSetup};

use crate::chain_file::{decider_for, file, refused};

const LABEL: &[u8] = b"morps-app-counter";
const GENESIS: usize = counter::GENESIS;
const INCREMENT: usize = counter::INCREMENT;
use counter::{lane0, state, step};

fn digest_bits(hash: u32) -> Vec<Lin> {
    (0..256).map(|i| digest_bit(hash, i)).collect()
}

struct Fixture {
    key: Key<1>,
    prover: ProverSetup<1>,
}

fn fixture() -> &'static Fixture {
    static F: OnceLock<Fixture> = OnceLock::new();
    F.get_or_init(|| {
        let app = counter::rows();
        assert_eq!(app.shape.lg_t, counter::CLASS.lg_t, "the rows and the steps' class");
        let t0 = std::time::Instant::now();
        let (key, outcome) = cache::keygen::<1, Pads>(LABEL, app);
        eprintln!("keygen: {outcome}, {:.1} s", t0.elapsed().as_secs_f64());
        crate::keygen::assert_loader_admits(&key);
        let prover = ProverSetup::<1>::from_key(&key, LABEL).expect("the setup");
        Fixture { key, prover }
    })
}

fn seed(n: u64) -> ProverSeed {
    ProverSeed::pinned(0xa990).child("app.level", n)
}

/// `bytes`, a proof file of `S`'s, without its deferred outputs
/// (`docs/proof-format.md` §3.8): cut at its siblings.
fn bare<const K: usize>(level: &ChainProof<K>, bytes: &[u8]) -> Vec<u8> {
    let shape = level.art().artifact().file_shape().expect("the file shape");
    let (header, file) = morps_artifact::file::ProofFile::parse(bytes, &shape).expect("the file parses");
    assert_eq!(file.deferred.len(), 11, "the file carries its eleven deferred outputs");
    morps_artifact::file::ProofFile { deferred: Vec::new(), ..file }.write(&header, &shape).expect("the bare file writes")
}

fn chain() -> &'static [ChainProof<1>] {
    static C: OnceLock<Vec<ChainProof<1>>> = OnceLock::new();
    C.get_or_init(|| {
        let f = fixture();
        let l1 = f.prover.first(&step(GENESIS, 0), seed(1));
        let l2 = f.prover.prove([l1.child().clone()], &step(INCREMENT, 0), seed(2));
        let l3 = f.prover.prove([l2.child().clone()], &step(INCREMENT, 1), seed(3));
        vec![l1, l2, l3]
    })
}

/// **A counter counts**: a genesis and two increments, each a proof the
/// native verifier, the setup's verifier and the decider accept, at the
/// state that is the hash of its value and no other.
#[test]
fn a_counter_counts() {
    let f = fixture();
    let verifier = VerifierSetup::<1>::from_key(&f.key, LABEL).expect("the verifier");
    for (v, level) in chain().iter().enumerate() {
        level.verify().unwrap_or_else(|e| panic!("step {v}: {e}"));
        assert_eq!(level.art().hash, f.key.art.hash, "step {v} is a proof of the key's artifact");
        let bytes = file(level, LABEL);
        let at = state(v as u64);
        let _accumulator = verifier.verify(&bytes, &at).unwrap_or_else(|e| panic!("step {v}: the setup's verifier: {e}"));
        assert!(matches!(verifier.verify(&bytes, &state(99)), Err(LoadError::Header(_))), "step {v}: another state");
        decider_for(level)
            .decide(&bytes, Expected { label: LABEL, params: &[], state: State::Is(at), role: morps_decider::RoleId(0) })
            .unwrap_or_else(|e| panic!("step {v}: the decider: {e:?}"));
    }
}

/// **The rows are the key's** (`docs/verifier-artifact-format.md` §10.5):
/// `S`'s SC file holds the rows keygen took, both setups load it, and a key
/// directory loads with no rows beside it. An SC
/// file whose application matrix holds an entry no atom names, and an `S`
/// whose recorded application disagrees with its matrix, are refused by
/// typed errors.
#[test]
fn the_rows_are_the_keys() {
    use morps_artifact::artifact::Artifact;

    let f = fixture();
    assert!(f.prover.proves(&counter::rows()), "the key's rows are keygen's");
    let dir = cache::kept(&f.key);
    assert_eq!(cache::found::<1, Pads>(&dir, LABEL).expect("the directory is found").art.hash, f.key.art.hash);
    VerifierSetup::<1>::from_key(&f.key, LABEL).expect("the verifier's setup reads the rows");
    // `S` and its files with `edit` applied to `S` and `files` to the CART
    // files, `S` stored under its new hash.
    // A prover key names `S`'s hash, so an edited `S` reaches the SC
    // file's checks through the verifier's setup, which derives.
    let edited = |edit: &dyn Fn(&mut Artifact<Pads>), files: &dyn Fn(&mut cache::Files)| -> Result<VerifierSetup<1>, LoadError> {
        let mut art = Artifact::<Pads>::decode(&f.key.art.bytes).expect("S decodes");
        edit(&mut art);
        let mut carts = f.key.carts.clone();
        files(&mut carts);
        VerifierSetup::<1>::new(&art.encode(), &carts, LABEL)
    };
    // The application's shape off by one row bit: the rows past its block.
    let shrunk = edited(&|a| a.application.lg_rows -= 1, &|_| ()).err().expect("an application of half the rows is refused");
    eprintln!("half the rows: {shrunk}");
    assert!(matches!(shrunk, LoadError::ScFile(_)), "{shrunk}");
    // The SC file rebuilt with one more application entry, at a column of no
    // atom, `S` declaring the new file's `R`: the reader refuses it.
    let mats = &f.prover.case().sc().mats;
    let mut raw = mats.rest.raw().to_vec();
    let (r, _, v) = raw[0];
    raw.push((r, 1, v));
    let rest = (*mats.rest).clone().with_raw(raw).expect("the entry fits R");
    let sc = morps_snark::recursion::cart::sc_matrices_artifact(&mats.views, &rest).expect("the SC file");
    let old = morps_cart::content_hash_of(&sc_file(&f.key.carts), morps_snark::recursion::cart::SC_REST_BITS).expect("R's bit form");
    let new = morps_cart::content_hash_of(&sc, morps_snark::recursion::cart::SC_REST_BITS).expect("R's bit form");
    let swap = |h: &mut [u8; 32]| {
        if *h == old {
            *h = new;
        }
    };
    let tampered = edited(
        &|a| {
            let tape = &mut a.tape;
            tape.deferred.iter_mut().chain(tape.matrices.iter_mut()).for_each(swap)
        },
        &|carts| {
            carts.0.retain(|_, b| morps_cart::content_hash_of(b, morps_snark::recursion::cart::SC_REST_APP).is_err());
            carts.insert(format!("{}.{}", morps_field::hex::encode(&morps_cart::file_digest(&sc)), morps_cart::FILE_EXT), &sc);
        },
    )
    .err()
    .expect("an application entry at no atom's column is refused");
    eprintln!("an entry at no atom: {tampered}");
    assert!(matches!(tampered, LoadError::ScFile(_)), "{tampered}");
}

/// The CART file among `carts` that holds the application's rows.
fn sc_file(carts: &cache::Files) -> Vec<u8> {
    carts.0.values().find(|b| morps_cart::content_hash_of(b, morps_snark::recursion::cart::SC_REST_APP).is_ok()).expect("the SC file").to_vec()
}

/// **A false step is refused**, each rule its own lie: the sum, the child's
/// opening, the public state, the selector unset, two selected, and
/// a transition reading a dummy child.
#[test]
fn a_false_step_is_refused() {
    let f = fixture();
    let child = || [chain()[1].child().clone()];
    let at = |k: u64| seed(0x100 + k);
    let good = step(INCREMENT, 1);
    let edited = |e: &dyn Fn(&mut Step)| {
        let mut s = good.clone();
        e(&mut s);
        s
    };
    refused("a wrong sum", || {
        f.prover.prove(
            child(),
            &edited(&|s| {
                s.payloads[0] = lane0(5);
                s.state = digest(&s.payloads[0]);
            }),
            at(1),
        )
    });
    refused("a child opened to another value", || f.prover.prove(child(), &step(INCREMENT, 4), at(2)));
    refused("another state", || f.prover.prove(child(), &edited(&|s| s.state = state(7)), at(3)));
    refused("no transition selected", || f.prover.prove(child(), &edited(&|s| s.payloads[3] = [0; PAYLOAD_BYTES]), at(4)));
    refused("two transitions selected", || f.prover.prove(child(), &edited(&|s| s.payloads[3][0] = 3), at(5)));
    let filler = || [f.prover.filler()];
    refused("an increment of a dummy child", || f.prover.prove(filler(), &step(INCREMENT, 0), at(7)));
}

/// **A false step over files is an error, not a panic**
/// (`ProverSetup::prove_step_files`): the same lies as
/// [`a_false_step_is_refused`], each refused before the prover runs, outside
/// any dishonest scope; the honest step over the same file proves.
#[test]
fn a_false_step_over_files_is_an_error() {
    let f = fixture();
    let child = file(&chain()[1], LABEL);
    let at = |k: u64| seed(0x400 + k);
    let good = step(INCREMENT, 1);
    let prove = |s: &Step, n: u64| f.prover.prove_step_files([Some(&child)], s, at(n));
    let edited = |e: &dyn Fn(&mut Step)| {
        let mut s = good.clone();
        e(&mut s);
        s
    };
    prove(&good, 0).expect("the honest step over its child's file").verify().expect("it verifies");
    // The production prover reads the child's deferred outputs and refuses
    // its file without them (`docs/proof-format.md` §3.8).
    let over = |c: &[u8]| f.prover.prove_step_file([Some(c)], &good, at(0));
    over(&child).expect("the step over a file");
    assert!(
        matches!(over(&bare(&chain()[1], &child)), Err(LoadError::Child { err, .. }) if matches!(&*err, LoadError::Proof { err: morps_core::VerifyError::Setup(s), .. } if s.contains("0 deferred outputs"))),
        "the counter's child without its deferred outputs is refused"
    );
    let refused = |what: &str, r: Result<ChainProof<1>, cache::LoadError>| match r {
        Err(e) => eprintln!("{what}: {e}"),
        Ok(_) => panic!("{what} was proved"),
    };
    refused(
        "a wrong sum",
        prove(
            &edited(&|s| {
                s.payloads[0] = lane0(5);
                s.state = digest(&s.payloads[0]);
            }),
            1,
        ),
    );
    refused("a child opened to another value", prove(&step(INCREMENT, 4), 2));
    refused("another state", prove(&edited(&|s| s.state = state(7)), 3));
    refused("no transition selected", prove(&edited(&|s| s.payloads[3] = [0; PAYLOAD_BYTES]), 4));
    refused("two transitions selected", prove(&edited(&|s| s.payloads[3][0] = 3), 5));
    refused(
        "a payload short",
        prove(
            &edited(&|s| {
                s.payloads.pop();
            }),
            6,
        ),
    );
    refused("an increment of a dummy child", f.prover.prove_step_files([None], &step(INCREMENT, 0), at(7)));
}

/// **The setup's evaluation is keygen's rows'** (`ProverSetup::step_holds`):
/// on `R`'s entries as the SC file holds them, whole elements in field form
/// among them, it gives the verdict, and refuses at the row, that
/// `app::transition_holds` gives on the bit-form rows keygen took, for the
/// honest steps and each lie.
#[test]
fn the_setup_judges_a_step_as_the_rows_do() {
    use morps_snark::recursion::app::transition_holds;
    let f = fixture();
    let rows = counter::rows();
    let good = step(INCREMENT, 1);
    let edited = |e: &dyn Fn(&mut Step)| {
        let mut s = good.clone();
        e(&mut s);
        s
    };
    let cases = [
        ("a genesis", step(GENESIS, 0), [[0u8; 32]]),
        ("an increment", good.clone(), [state(1)]),
        (
            "a wrong sum",
            edited(&|s| {
                s.payloads[0] = lane0(5);
                s.state = digest(&s.payloads[0]);
            }),
            [state(1)],
        ),
        ("a child opened to another value", good.clone(), [state(4)]),
        ("another state", edited(&|s| s.state = state(7)), [state(1)]),
        ("no transition selected", edited(&|s| s.payloads[3] = [0; PAYLOAD_BYTES]), [state(1)]),
        ("two transitions selected", edited(&|s| s.payloads[3][0] = 3), [state(1)]),
        ("an increment of a dummy child", step(INCREMENT, 0), [[0u8; 32]]),
    ];
    for (what, s, children) in &cases {
        let setup = f.prover.step_holds(s, children).map_err(|e| e.to_string());
        let authored = transition_holds(rows.shape, rows.terms(), s, children, &[]).map_err(|e| e.to_string());
        assert_eq!(setup, authored, "{what}");
        assert_eq!(setup.is_ok(), matches!(*what, "a genesis" | "an increment"), "{what}: {setup:?}");
    }
}

/// **An index past the transitions is refused**: two transitions fill two of
/// four slots, and the selector can name the third, a padding slot, and the
/// fourth, the header's, whatever state a prover states there.
#[test]
fn a_padding_transition_is_refused() {
    let mut b = Builder::new(4);
    for _ in 0..2 {
        b.transition(|t| t.own_state_is(&digest_bits(0)));
    }
    let app = b.build();
    let lg_t = app.shape.lg_t;
    assert_eq!(lg_t, 2);
    // Keygen's cache over the counter's entry: under the same label, another
    // application's rows are no reason to reload it.
    let dir = std::env::temp_dir().join(format!("morps-app-cache-{}", std::process::id()));
    cache::write(&dir, &cache::kept(&fixture().key)).expect("the counter's entry writes");
    let (key, outcome) = cache::keygen_in::<1, Pads>(&dir, LABEL, app.clone());
    let _ = std::fs::remove_dir_all(&dir);
    assert!(matches!(&outcome, cache::Outcome::Generated { why, .. } if why.contains("another application")), "{outcome}");
    let prover = ProverSetup::<1>::from_key(&key, LABEL).expect("the setup");
    assert!(prover.proves(&app), "the key's rows are keygen's");
    let step = |index: usize, state: [u8; 32]| {
        let mut payloads = vec![[0u8; PAYLOAD_BYTES]; 4];
        fill_selector(&mut payloads[3], index, lg_t);
        Step { state, payloads }
    };
    let honest = digest(&[0u8; PAYLOAD_BYTES]);
    prover.first(&step(1, honest), seed(0x300)).verify().expect("the last transition");
    refused("a padding transition", || prover.first(&step(2, [0x41; 32]), seed(0x301)));
    refused("the header's slot", || prover.first(&step(3, [0x41; 32]), seed(0x302)));
}

/// **A setup decoded from the counter's key files proves what keygen's own
/// objects prove** (`docs/setup-phase.md` §3.6; arity two in
/// [`two_children_merge`]).
#[test]
fn a_setup_from_its_files_proves_as_keygens_objects() {
    crate::keygen::assert_decoded_proves_as_keygen::<1>(LABEL, counter::rows(), |p| p.first(&step(GENESIS, 0), seed(0x400)));
}

/// **Two applications of one shape keep two keys** (`cache::keygen`):
/// under one label, rows that differ name different key
/// directories, so each reloads its own entry after the other's keygen.
#[test]
fn two_applications_of_one_shape_keep_two_keys() {
    const LABEL: &[u8] = b"morps-app-two-keys";
    let app = |hash: u32| {
        let mut b = Builder::new(4);
        b.transition(|t| t.own_state_is(&digest_bits(hash)));
        b.build()
    };
    let (a, b) = (app(0), app(1));
    assert_eq!(a.shape, b.shape, "one shape");
    assert_ne!(a, b, "two applications");
    let (ka, _) = cache::keygen::<1, Pads>(LABEL, a.clone());
    let (kb, _) = cache::keygen::<1, Pads>(LABEL, b.clone());
    assert_ne!(ka.art.hash, kb.art.hash, "two keys");
    for (app, key) in [(a, ka), (b, kb)] {
        let (again, outcome) = cache::keygen::<1, Pads>(LABEL, app);
        assert!(matches!(outcome, cache::Outcome::Reloaded), "{outcome}");
        assert_eq!(again.art.hash, key.art.hash, "its own entry");
    }
}

/// **A moved byte of a proof is refused** by the setup's verifier, which
/// never panics (`AGENTS.md` §6, §8).
#[test]
fn a_tampered_proof_is_refused() {
    use morps_core::testing::tamper::Plan;
    let f = fixture();
    let level = &chain()[1];
    let shape = level.art().artifact().file_shape().expect("the file shape");
    let verifier = VerifierSetup::<1>::from_key(&f.key, LABEL).expect("the verifier");
    let state = level.state();
    let loc = morps_pcs::testing::tamper::schedule_locator(&shape);
    morps_pcs::testing::tamper::file_sweep(
        "an application's proof",
        &file(level, LABEL),
        &shape,
        &loc,
        Plan::Sample { random: 8, seed: 0xA991 },
        morps_pcs::testing::tamper::Judge::Verifier,
        |bytes: &[u8]| verifier.verify(bytes, &state).map(drop).map_err(|e| e.to_string()),
    )
    .assert_sound();
}

/// **Every compiled tape keygen records continues its source recording as
/// the re-walk would record it** (`docs/zk-pads.md` §3.5): keygen run afresh
/// at `K = 1` and `2` with no application, with the counter at `K = 1` and
/// the merge at `K = 2`, every candidate's and the stand-in's record held to
/// its re-walk by `record_shape` under debug assertions.
#[test]
#[cfg_attr(not(debug_assertions), ignore = "record_shape holds its tape to the re-walk under debug assertions")]
fn every_keygen_record_is_its_rewalk() {
    use morps_snark::recursion::finder::{Declared, dense_search_opts, find, keygen};
    // The declared shapes are found under the deployed label, not this file's.
    keygen::<1, Pads>(b"morps-chain", Default::default(), &Declared::deployed::<1, Pads>(Default::default()).expect("declared")).expect("K = 1 keygen");
    keygen::<2, Pads>(b"morps-chain", Default::default(), &Declared::deployed::<2, Pads>(Default::default()).expect("declared")).expect("K = 2 keygen");
    let app = counter::rows();
    keygen::<1, Pads>(LABEL, app.clone(), &find::<1, Pads>(LABEL, &app, &dense_search_opts()).expect("the counter's shape")).expect("the counter's keygen");
    let app = merge::rows();
    keygen::<2, Pads>(LABEL, app.clone(), &find::<2, Pads>(LABEL, &app, &dense_search_opts()).expect("the merge's shape")).expect("the merge's keygen");
}

/// **Two children merge**: at arity two a transition opens both children's
/// states, and a leaf transition reads neither; a setup decoded from the key's
/// files proves a leaf as keygen's own objects do.
#[test]
fn two_children_merge() {
    use merge::{CLASS, leaf_step, merge_step};
    let app = merge::rows();
    assert_eq!(app.shape.lg_t, CLASS.lg_t);
    let (key, _) = cache::keygen::<2, Pads>(LABEL, app.clone());
    crate::keygen::assert_loader_admits(&key);
    let prover = ProverSetup::<2>::from_key(&key, LABEL).expect("the setup");
    let s = |n| ProverSeed::pinned(0xa992).child("app.merge", n);
    crate::keygen::assert_decoded_proves_as_keygen::<2>(LABEL, app, |p| p.first(&leaf_step(3), s(1)));
    let (l, r) = (prover.first(&leaf_step(3), s(1)), prover.first(&leaf_step(4), s(2)));
    l.verify().expect("a leaf");
    let merged = prover.prove([l.child().clone(), r.child().clone()], &merge_step(3, 4), s(3));
    merged.verify().expect("the merge verifies");
    assert_eq!(merged.state(), state(7));
    // The production prover reads the children's deferred outputs and
    // refuses their files without them (`docs/proof-format.md` §3.8).
    let files = [&l, &r].map(|c| c.file().expect("a leaf writes"));
    let bares = [bare(&l, &files[0]), bare(&r, &files[1])];
    let over = |fs: [&[u8]; 2]| prover.prove_step_file(fs.map(Some), &merge_step(3, 4), s(3));
    over([&files[0], &files[1]]).expect("the merge over files");
    assert!(
        matches!(over([&bares[0], &bares[1]]), Err(LoadError::Child { err, .. }) if matches!(&*err, LoadError::Proof { err: morps_core::VerifyError::Setup(s), .. } if s.contains("0 deferred outputs"))),
        "the merge's children without their deferred outputs are refused"
    );
    let filler = prover.filler();
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        morps_core::honesty::dishonest(|| prover.prove([l.child().clone(), filler.clone()], &merge_step(3, 0), s(5)))
    }));
    assert!(caught.map_or(true, |l| matches!(l.verify(), Err(morps_core::VerifyError::Reject { at: "opening", .. }))), "a merge of a dummy child was accepted");
}

/// **What an application costs**: the counter's proof beside the proof of no
/// application, each its key's fixed point at arity one.
#[test]
#[ignore = "measurement"]
fn the_cost_of_an_application() {
    let row = |name: &str, l: &ChainProof<1>, t: f64| {
        let (sh, st) = (l.shape(), l.stats());
        eprintln!(
            "{name}: transcript {} blocks, D {} bits, Aux {} cells, own Aux {}, verifier {} muls, {} FS blocks, proof {} bytes, {} perms; acc {:?}; prove {t:.3} s",
            sh.transcript_blocks, sh.dense_bits, sh.aux, st.own_aux, st.verifier_muls, st.fs_blocks, st.proof_bytes, st.verify_perms, st.acc,
        );
    };
    let f = fixture();
    let t0 = std::time::Instant::now();
    let l = f.prover.prove([chain()[0].child().clone()], &step(INCREMENT, 0), seed(0x200));
    row("the counter", &l, t0.elapsed().as_secs_f64());
    let (key, _) = cache::keygen::<1, Pads>(LABEL, Default::default());
    let prover = ProverSetup::<1>::from_key(&key, LABEL).expect("the setup");
    let first = prover.first(&Default::default(), seed(0x201));
    let t0 = std::time::Instant::now();
    let l = prover.prove([first.child().clone()], &Default::default(), seed(0x202));
    row("no application", &l, t0.elapsed().as_secs_f64());
}

/// **A false header row does not cancel a false transition row**
/// (`docs/business-logic.md` §10): rows at one row index are checked in
/// their weighted sum, so the header's rows share an index with no
/// transition's. The step moves the counter from 0 to 3 by a false first
/// carry and breaks the header's row on the index's low bit by as much; the
/// rows stay apart ([`AppRows::header_alone`](morps_snark::wiring::padded::AppRows::header_alone)),
/// keygen refuses rows that do not, and the step is refused.
#[test]
fn a_false_header_row_does_not_cancel_a_transitions() {
    let f = fixture();
    let app = counter::rows();
    assert!(app.header_alone(), "the counter's header rows are alone");
    let mut shared = (*app).clone();
    let first = shared.entries[0];
    shared.entries.insert(0, morps_snark::wiring::padded::AppEntry { row: 0, ..first });
    assert!(first.row > 0 && !shared.header_alone(), "a transition's row at a header row's index");
    let declared = morps_snark::recursion::finder::Declared::deployed::<1, Pads>(Default::default()).expect("the declared shape");
    assert!(
        matches!(
            morps_snark::recursion::finder::keygen::<1, Pads>(LABEL, std::sync::Arc::new(shared), &declared),
            Err(morps_snark::recursion::finder::KeygenError::Build { .. })
        ),
        "keygen takes rows whose header is not alone"
    );
    let mut s = step(INCREMENT, 0);
    s.payloads[0] = lane0(3);
    s.state = digest(&s.payloads[0]);
    s.payloads[2][0] ^= 1; // the first carry
    s.payloads[3][8] ^= 1; // the index's low bit
    let child = || [chain()[0].child().clone()];
    refused("a false carry under a false header row", || f.prover.prove(child(), &s, seed(0x777)));
}
