//! **The library end to end** (README.md, "Test") on `S₂`, the padded
//! family of one role of arity 2 over itself: its key directory's bytes, a
//! first proof, a proof over that proof's bytes, and the decider's
//! verdicts on both; bad directories, children, proofs and steps refused
//! with an error, never a panic (the browser build aborts on one). Bad
//! inputs are made with `morps_snark`'s internals, which this test may
//! name; so is the check that the public prover's proofs are the internal
//! setup's, byte for byte. The family `{A, P}` through `morps` alone is
//! `tests/app.rs`'s.
//!
//! ```text
//! cargo test --profile check-release -p morps --test library -- --nocapture
//! ```

use std::sync::OnceLock;
use std::time::Instant;

use morps::app::Step;
use morps::{Error, Family, Group, KeyDir, Pads, Params, Prover, ProverSeed, RoleId, Search, Setup, Verifier};
use morps_artifact::artifact::Artifact;
use morps_artifact::file::ProofFile;
use morps_core::channel::NULL_STATE;
use morps_snark::recursion::cache;
use morps_snark::recursion::setup::{Key, ProverSetup};

/// The label of the test's key without an application.
const LABEL: &[u8] = b"morps";
/// `S₂`'s one role.
const S: RoleId = RoleId(0);

/// `S₂`'s prover.
type S2 = Prover<2, Pads>;

fn seed(n: u64) -> ProverSeed {
    ProverSeed::pinned(0x3a5).child("library", n)
}

/// A step of `state` and no payload.
fn at(state: [u8; 32]) -> Step {
    Step { state, payloads: Vec::new() }
}

/// Whether `r` is the decider's rejection by the sub-protocol `at`.
fn rejected_at<T>(r: Result<T, Error>, at: &str) -> bool {
    matches!(r, Err(Error::Rejected { at: a }) if a == at)
}

/// Whether `r` is a key directory's refusal saying `what`.
fn key_refused<T>(r: Result<T, Error>, what: &str) -> bool {
    matches!(r, Err(Error::Key(s)) if s.contains(what))
}

/// `bytes` with one byte moved, at `at` from the end.
fn moved(bytes: &[u8], at: usize) -> Vec<u8> {
    let mut b = bytes.to_vec();
    let i = b.len() - at;
    b[i] ^= 1;
    b
}

/// `r` is a refusal of slot `slot`'s child, not a proof: printed.
fn child_refused(what: &str, slot: usize, r: Result<Vec<u8>, Error>) {
    match r {
        Err(e @ Error::Child { slot: s, .. }) if s == slot => eprintln!("{what}: {e}"),
        r => panic!("{what}: {:?}", r.map(drop)),
    }
}

/// The proof of `step` over `children` is refused, or is a proof `verifier`
/// refuses at `step`'s state: a production prover takes its children and its
/// step as valid, so without debug assertions it proves over a false
/// one and the verdict refuses it.
fn refused_or_decided(what: &str, prover: &S2, verifier: &Verifier, children: [Option<&[u8]>; 2], step: &Step, seed: ProverSeed) {
    match prover.prove(children, step, seed) {
        Err(e) => eprintln!("{what}: {e}"),
        Ok(p) => {
            assert!(rejected_at(verifier.verify(&p, S, &step.state), "opening"), "{what} was proved and decided");
            eprintln!("{what}: proved, and refused by the decider");
        }
    }
}

/// `proof`, a file of `key`'s, with its header's state moved: a state its
/// proof does not prove.
fn state_moved<const K: usize>(key: &Key<K>, proof: &[u8]) -> Vec<u8> {
    let shape = Artifact::<Pads>::decode(&key.art.bytes).expect("S decodes").file_shape().expect("S's file shape");
    let (mut header, file): (_, ProofFile) = ProofFile::parse(proof, &shape).expect("the proof parses");
    header.public[40] ^= 1;
    file.write(&header, &shape).expect("the proof writes")
}

/// `dir` with the digest its artifact `S` declares for `V`'s bit form
/// moved, `S` stored under its new hash and named by the manifest: an `S`
/// whose SC file is not the one its verifier derives.
fn sc_digest_moved(dir: &cache::Files) -> cache::Files {
    let art = cache::parts(dir).expect("the directory's parts").bytes();
    let views = Artifact::<Pads>::decode(art).expect("S decodes").tape.deferred[morps_snark::recursion::lower::Matrices::system(0, 1).views];
    let mut other = views;
    other[0] ^= 1;
    let mut bytes = art.to_vec();
    let at: Vec<usize> = bytes.windows(32).enumerate().filter(|(_, w)| *w == views).map(|(i, _)| i).collect();
    for i in at {
        bytes[i..i + 32].copy_from_slice(&other);
    }
    let kept = |n: &str| !n.ends_with(morps_artifact::file::ARTIFACT_EXT) && !n.ends_with(morps_artifact::family::EXT);
    let carts = cache::Files(dir.0.iter().filter(|(n, _)| kept(n)).map(|(n, b)| (n.clone(), b.clone())).collect());
    cache::Family::of(vec![bytes]).expect("a family of one").with_carts(&carts)
}

/// The key without an application, its directory, the prover and the
/// decider over it and the first proof, built once for every test that
/// reads them.
struct Chain {
    key: Key<2>,
    keys: KeyDir,
    prover: S2,
    verifier: Verifier,
    first: Vec<u8>,
}

fn chain() -> &'static Chain {
    static CHAIN: OnceLock<Chain> = OnceLock::new();
    CHAIN.get_or_init(|| {
        let t0 = Instant::now();
        let (key, outcome) = cache::keygen::<2, Pads>(LABEL, Default::default());
        eprintln!("keygen: {outcome}, {:.1} s", t0.elapsed().as_secs_f64());
        let t = Instant::now();
        let mut one = Family::new(LABEL).role::<2, Pads>(&[Group { role: S, arity: 2 }], None, Search::deployed()).expect("a role of arity 2");
        let keys = one.keygen().expect("the family of one keygens");
        eprintln!("keygen through morps::Family: {:.1} s", t.elapsed().as_secs_f64());
        assert!(keys.encode() == cache::kept(&key).encode(), "the family of one's directory is keygen's");
        assert_eq!(keys.family_key().expect("its family key"), ProverSetup::<2>::from_key(&key, LABEL).expect("the setup").key(), "its family key");
        let t = Instant::now();
        let prover = S2::new(&keys, S, LABEL, &Params::default()).expect("the prover's setup");
        eprintln!("prover setup {:.2} s", t.elapsed().as_secs_f64());
        let t = Instant::now();
        let verifier = Verifier::new(&keys, LABEL, &Params::default()).expect("the decider admits the key");
        eprintln!("decider admit {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
        let t = Instant::now();
        let first = prover.prove([None, None], &at(NULL_STATE), seed(0)).expect("the first proof");
        eprintln!("first proof {:.2} s", t.elapsed().as_secs_f64());
        Chain { key, keys, prover, verifier, first }
    })
}

/// **The public prover is the internal setup** (`docs/public-api.md`
/// §4.3): [`Prover::new`] and [`Prover::prove`] write the bytes
/// [`ProverSetup::of_family`] and [`ProverSetup::prove_step_file`] write,
/// and those [`ProverSetup::new`]'s, over files and over empty slots, at
/// the same seeds.
#[test]
fn the_public_prover_proves_the_internal_bytes() {
    let Chain { key, prover, first, .. } = chain();
    let files = cache::kept(key);
    let family = cache::family_parts(&files).expect("the family");
    let of_family = ProverSetup::<2, Pads>::of_family(&family, S, &files, LABEL).expect("the family setup");
    let one = ProverSetup::<2, Pads>::new(&key.art.bytes, &files, LABEL).expect("the one-role setup");
    for (what, children, n) in [
        ("over two empty slots", [None, None], 0),
        ("over two files", [Some(&first[..]), Some(&first[..])], 1),
        ("over a file and an empty slot", [Some(&first[..]), None], 2),
    ] {
        let public = prover.prove(children, &at(NULL_STATE), seed(n)).expect("the public proof");
        assert!(public == of_family.prove_step_file(children, &at(NULL_STATE), seed(n)).expect("the family setup's proof"), "{what}: the family setup's bytes");
        assert!(public == one.prove_step_file(children, &at(NULL_STATE), seed(n)).expect("the one-role setup's proof"), "{what}: the one-role setup's bytes");
    }
}

/// **A directory holds every file its parties read** (`docs/setup-phase.md`
/// §3.1): the validating setup's prover and verifier, and a trusting
/// setup's verifier, prove and decide what [`Prover::new`] and
/// [`Verifier::new`] do; a directory without its SC
/// file is refused by both, one without its prover key by the prover, and
/// an `S` whose declared SC digest is moved by both. A step with a stream
/// byte moved is refused at the opening's grind (`pcs grind`): the move
/// shifts every later challenge, and the grind's zero bits are the first
/// check on a squeeze.
#[test]
fn a_bundle_is_refused_without_a_file_it_needs() {
    let Chain { key, keys, prover, verifier, first } = chain();
    let full = cache::kept(key);
    let t = Instant::now();
    let setup = Setup::checked(keys.clone(), LABEL).expect("the validating setup");
    let paired: S2 = setup.prover(S, &Params::default()).expect("the prover of the validating setup");
    let beside = setup.verifier(&Params::default()).expect("the decider over the setup's store");
    eprintln!("the validating setup, its prover and its verifier {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    let trusting = Setup::new(keys.clone(), LABEL).expect("the trusting setup").verifier(&Params::default()).expect("its verifier, the files hashed");
    let step = prover.prove([Some(first), Some(first)], &at(NULL_STATE), seed(1)).expect("a proof over the first's bytes");
    for v in [verifier, &beside, &trusting] {
        v.verify(first, S, &NULL_STATE).expect("the first proof is decided");
        v.verify(&step, S, &NULL_STATE).expect("the step is decided");
        assert!(rejected_at(v.verify(&moved(&step, step.len() / 2), S, &NULL_STATE), "pcs grind"), "a corrupted step");
        assert!(matches!(v.verify(&step, S, &[7; 32]), Err(Error::Header(_))), "a step at another state");
    }
    let again = paired.prove([Some(first), Some(first)], &at(NULL_STATE), seed(1)).expect("a proof over one store");
    assert!(again == step, "the prover over one store proves the same bytes");

    let without = |keep: &dyn Fn(&str, &[u8]) -> bool| {
        KeyDir::decode(&cache::Files(full.0.iter().filter(|(n, b)| keep(n, b)).map(|(n, b)| (n.clone(), b.clone())).collect()).encode()).expect("decodes")
    };
    let views = morps_snark::recursion::cart::SC_VIEWS_BITS;
    let no_sc = without(&|_, b| morps_cart::content_hash_of(b, views).is_err());
    let p = S2::new(&no_sc, S, LABEL, &Params::default()).map(drop);
    assert!(key_refused(p.clone(), "no such file"), "a directory without its SC file, proved: {p:?}");
    assert!(key_refused(Verifier::new(&no_sc, LABEL, &Params::default()), "no matrix in the store"), "a directory without its SC file, admitted");
    let no_key = keys.for_verifier();
    assert!(key_refused(S2::new(&no_key, S, LABEL, &Params::default()), "no such file"), "a directory without its prover key");
    Verifier::new(&no_key, LABEL, &Params::default()).expect("the decider reads no prover key");

    let b = KeyDir::decode(&sc_digest_moved(&full).encode()).expect("decodes");
    for (what, refused) in [("proved", S2::new(&b, S, LABEL, &Params::default()).map(drop)), ("validated", Setup::checked(b.clone(), LABEL).map(drop))] {
        assert!(key_refused(refused.clone(), "no such file"), "a moved SC digest names another S, whose prover key is missing, {what}: {refused:?}");
    }
    assert!(key_refused(Verifier::new(&b, LABEL, &Params::default()), "no matrix in the store"), "a moved SC digest, admitted");
}

#[test]
fn a_chain_over_bytes_proves_and_verifies() {
    let t0 = Instant::now();
    let Chain { key, keys, prover, verifier, first } = chain();
    let (bytes, first) = (keys.encode(), &first[..]);
    assert_eq!(cache::Files::decode(&bytes).expect("the directory decodes").0, cache::kept(key).0, "the directory round-trips");
    // The directory handed in a file at a time is the same directory, and a
    // bad name or a name twice is refused.
    let one_by_one = || cache::kept(key).0.into_iter().map(|(n, b)| (n, b.to_vec()));
    assert!(KeyDir::from_files(one_by_one()).expect("the files").encode() == bytes, "file by file, the directory's bytes");
    assert!(key_refused(KeyDir::from_files(one_by_one().chain(one_by_one().take(1))), "a name held twice"), "a file twice");
    assert!(key_refused(KeyDir::from_files([("a/b".to_string(), Vec::new())]), "not a plain file name"), "a path for a name");

    let t = Instant::now();
    verifier.verify(first, S, &NULL_STATE).expect("the first proof is decided");
    eprintln!("decide {:.1} ms", t.elapsed().as_secs_f64() * 1e3);

    let t = Instant::now();
    let state = [7u8; 32];
    let step = prover.prove([Some(first), Some(first)], &at(state), seed(1)).expect("a proof over the first's bytes");
    eprintln!("step over two files {:.2} s", t.elapsed().as_secs_f64());
    verifier.verify(&step, S, &state).expect("the step is decided");
    let mixed = prover.prove([Some(&step), None], &at(NULL_STATE), seed(2)).expect("a proof over a file and a filler");
    verifier.verify(&mixed, S, &NULL_STATE).expect("the proof over a file and a filler is decided");

    // The verdict's refusals. A moved stream byte shifts every later
    // challenge, so the first check on a squeeze, the opening's grind,
    // refuses it.
    let corrupt = moved(&step, step.len() / 2);
    assert!(rejected_at(verifier.verify(&corrupt, S, &state), "pcs grind"), "a corrupted proof is decided");
    assert!(matches!(verifier.verify(&step, S, &NULL_STATE), Err(Error::Header(_))), "a proof is decided at another state");
    assert!(
        matches!(verifier.verify(&step[..step.len() - 1], S, &state), Err(Error::Proof(s)) if s.contains("deferred outputs")),
        "a truncated proof is decided"
    );
    assert_eq!(verifier.verify(&step, RoleId(1), &state), Err(Error::Role { expected: RoleId(1), found: S }), "a proof at a role past the family");
    let other_label = Verifier::new(keys, b"another label", &Params::default()).expect("a key admits under any label");
    assert!(matches!(other_label.verify(&step, S, &state), Err(Error::Header(s)) if s.contains("label")), "a proof under another label");
    assert!(key_refused(KeyDir::decode(&bytes[..bytes.len() - 1]), "the directory's bytes"), "a truncated directory");
    let cart_moved = KeyDir::decode(&moved(&bytes, 1000)).expect("decodes");
    assert!(key_refused(Verifier::new(&cart_moved, LABEL, &Params::default()), "not the expected matrix file"), "a directory with a CART byte moved");

    // The prover's refusals, each found before the prover runs; over a child
    // that parses, the verdict's in a release build.
    refused_or_decided("a corrupted child", prover, verifier, [Some(&corrupt), Some(first)], &at(NULL_STATE), seed(3));
    child_refused("a truncated child", 0, prover.prove([Some(&first[..100]), None], &at(NULL_STATE), seed(4)));
    // A child's deferred outputs (`docs/proof-format.md` §3.8) are no
    // verifier's to read: one moved, the child is decided as before; a
    // parent's prover takes them as valid, so a release build
    // proves a parent no verifier accepts, and one with debug assertions
    // refuses the child by name. Outputs of another count are a file
    // that does not parse.
    let output_moved = moved(&step, 1);
    verifier.verify(&output_moved, S, &state).expect("a moved deferred output, decided");
    match prover.prove([Some(&output_moved), Some(first)], &at(NULL_STATE), seed(22)) {
        Err(e) => assert!(cfg!(debug_assertions) && e.to_string().contains("deferred outputs"), "a moved deferred output, refused: {e}"),
        Ok(p) => {
            assert!(!cfg!(debug_assertions) && rejected_at(verifier.verify(&p, S, &NULL_STATE), "opening"), "a parent over a moved deferred output was decided")
        }
    }
    let longer = [&step[..], &[0; 16]].concat();
    assert!(matches!(verifier.verify(&longer, S, &state), Err(Error::Proof(s)) if s.contains("deferred outputs")), "a child with an output too many, decided");
    child_refused("a child with an output too many", 0, prover.prove([Some(&longer), None], &at(NULL_STATE), seed(23)));
    let payload = Step { state: NULL_STATE, payloads: vec![[0; morps::app::PAYLOAD_BYTES]] };
    assert!(matches!(prover.prove([None, None], &payload, seed(6)), Err(Error::Step(_))), "a step with a payload the key has no hash for");
    assert!(matches!(prover.check([None, None], &payload), Err(Error::Step(_))), "a step with a payload the key has no hash for, checked");
    refused_or_decided(
        "a child whose header's state its proof does not prove",
        prover,
        verifier,
        [Some(&state_moved(key, &step)), None],
        &at(NULL_STATE),
        seed(7),
    );
    let setup = ProverSetup::<2>::from_key(key, LABEL).expect("the setup");
    let foreign = setup.under([9; 32]).first(&Default::default(), seed(8)).file().expect("a proof under another key writes");
    child_refused("a child of S's shape under another key", 0, prover.prove([Some(&foreign), None], &at(NULL_STATE), seed(9)));
    assert!(key_refused(S2::new(keys, S, b"another label", &Params::default()), "no such file"), "another label");
    assert!(key_refused(S2::checked(keys, S, b"another label", &Params::default()), "no such file"), "another label, validated");
    assert!(
        key_refused(S2::checked(&cart_moved, S, LABEL, &Params::default()), "not the expected matrix file"),
        "a directory with a CART byte moved, validated"
    );
    S2::checked(keys, S, LABEL, &Params::default()).expect("the directory validates");
    eprintln!("total {:.1} s", t0.elapsed().as_secs_f64());
}

/// **A key at the 100-bit target** (`docs/soundness-plan.md` §3): `S₂`
/// searched at [`Target::Bits100`] is the pinned shape of that target, its
/// prover proves a first proof and a step over it, a verifier holding the
/// key to 100 bits decides both, and the default verifier, holding it to
/// 120, refuses the key; the 120-bit key is admitted at either.
#[test]
fn a_key_at_100_bits_is_held_to_its_target() {
    use morps::Target;
    let search = Search::deployed().target(Target::Bits100);
    let keys =
        Family::new(LABEL).role::<2, Pads>(&[Group { role: S, arity: 2 }], None, search).expect("a role of arity 2").keygen().expect("the key at 100 bits");
    let prover = S2::new(&keys, S, LABEL, &Params::default()).expect("the prover's setup");
    let first = prover.prove([None, None], &at(NULL_STATE), seed(0)).expect("the first proof");
    let step = prover.prove([Some(&first[..]), Some(&first[..])], &at(NULL_STATE), seed(1)).expect("a step over two files");
    eprintln!("at 100 bits: first proof {} B, step {} B", first.len(), step.len());
    assert!(first.len() < chain().first.len(), "a first proof at 100 bits is shorter than one at 120");
    let verifier = Verifier::at(Target::Bits100, &keys, LABEL, &Params::default()).expect("held to 100 bits");
    verifier.verify(&first, S, &NULL_STATE).expect("the first proof is decided");
    verifier.verify(&step, S, &NULL_STATE).expect("the step is decided");
    assert!(key_refused(Verifier::new(&keys, LABEL, &Params::default()), "short of 120"), "a 100-bit key, held to 120");
    Verifier::at(Target::Bits100, &chain().keys, LABEL, &Params::default()).expect("a 120-bit key, held to 100");
}
