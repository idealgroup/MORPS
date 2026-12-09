//! **The proof system on a workload of an application's shape**
//! (`docs/public-api.md` §3.4, §3.5): the history of
//! `recursion::app::synthetic` proved on its family `{A, P}`, each proof
//! held by the native verifier, its role's verifier setup and the decider
//! against each other; tamper sweeps over a proof of each role; `P`'s
//! zero-knowledge facts and hidden-degree bounds; the accumulator along the
//! chain; the family's `Declared` shapes and census; a corrupted child and
//! a wrong role's proof in a slot. The slow tier, named by the gate.
//!
//! ```text
//! cargo test --profile check-release -p morps-snark --test synthetic_family -- --nocapture
//! ```

#![allow(clippy::disallowed_methods, reason = "a test crate: the truncating zip is allowed (clippy.toml)")]

use morps_core::cs::Pcs as _;
use morps_core::testing::tamper::Plan;
use morps_core::{F128, VerifyError};
use morps_decider::Expected;
use morps_snark::recursion::LevelMode;
use morps_snark::recursion::app::synthetic::{A, P, account_rows, prepare_rows};
use morps_snark::recursion::cache::{self, LoadError};
use morps_snark::recursion::finder::{build_family, dense_search_opts, find_family};
use morps_snark::recursion::setup::{ChainProof, VerifierSetup};
use morps_snark::wiring::padded::Block;

#[allow(dead_code, reason = "shared by path: its file and decider helpers are other binaries'")]
#[path = "support/chain_file.rs"]
mod chain_file;
#[allow(dead_code, reason = "shared by path with `prover_memory.rs`")]
#[path = "support/synthetic.rs"]
mod synthetic;

use chain_file::census_line;
use expect_test::expect;
use synthetic::{Proof, at, fixture, seed};

/// `l`'s file swept by sampled tampers, each judged by `v` at `l`'s state.
fn sweep<const K: usize, M: LevelMode>(what: &str, l: &ChainProof<K, M>, bytes: &[u8], v: &VerifierSetup<K, M>, seed: u64) {
    let shape = l.art().artifact().file_shape().expect("the file shape");
    let state = l.state();
    let loc = morps_pcs::testing::tamper::schedule_locator(&shape);
    let judge = |b: &[u8]| v.verify(b, &state).map(drop).map_err(|e| e.to_string());
    morps_pcs::testing::tamper::file_sweep(what, bytes, &shape, &loc, Plan::Sample { random: 8, seed }, morps_pcs::testing::tamper::Judge::Verifier, judge)
        .assert_sound();
}

/// `l` verifies natively and by `v` at its state, to the prover's
/// accumulator, and `v` refuses it at another state.
fn verified<const K: usize, M: LevelMode>(what: &str, l: &ChainProof<K, M>, bytes: &[u8], v: &VerifierSetup<K, M>) {
    l.verify().unwrap_or_else(|e| panic!("{what}: {e}"));
    let acc = v.verify(bytes, &l.state()).unwrap_or_else(|e| panic!("{what}: its verifier setup: {e}"));
    assert!(&acc == l.acc(), "{what}: the setup's accumulator is the prover's");
    assert!(matches!(v.verify(bytes, &[7; 32]), Err(LoadError::Header(_))), "{what}: another state");
}

/// **Every proof is held by each verifier**: every proof of the history
/// verified natively, by its role's verifier setup and by the decider over
/// the family directory, which refuses it as the other role; a tamper
/// sweep over `bob.receive` (an `A` over two real children) and
/// `alice.prepare` (a `P`); `P`'s layout's zero-knowledge facts and its
/// tape's hidden-degree bounds.
#[test]
fn every_proof_is_held_by_each_verifier() {
    let f = fixture();
    let decider = f.decider();
    for (n, (c, proof)) in f.cases.iter().zip(&f.proofs).enumerate() {
        let bytes = &f.bytes[n];
        match proof {
            Proof::A(l) => verified(c.name, l, bytes, &f.va),
            Proof::P(l) => verified(c.name, l, bytes, &f.vp),
        }
        let expected = f.expected(n);
        decider.decide(bytes, expected).unwrap_or_else(|e| panic!("{}: the decider: {e:?}", c.name));
        let other = Expected { role: morps_artifact::family::RoleId(1 - expected.role.0), ..expected };
        assert!(matches!(decider.decide(bytes, other), Err(morps_decider::Error::Role { .. })), "{}: decided as the other role", c.name);
    }

    let (r, p) = (at("bob.receive"), at("alice.prepare"));
    sweep("bob.receive's proof", f.proofs[r].a(), &f.bytes[r], &f.va, 0x5c60);
    sweep("alice.prepare's proof", f.proofs[p].p(), &f.bytes[p], &f.vp, 0x5c61);
    for name in ["alice.prepare", "alice.final"] {
        let l = f.proofs[at(name)].p();
        l.compiled_shape()
            .level
            .layout
            .check_zk::<morps_artifact::mode::Pads>(l.case().pcs.grid())
            .unwrap_or_else(|e| panic!("{name}: P's zero-knowledge facts: {e}"));
        morps_core::audit::audit(l.tape()).hidden_degree_bounds().unwrap_or_else(|e| panic!("{name}: P's hidden-degree bounds: {e}"));
    }
}

/// **The accumulator does not grow with the history**: every proof of a
/// role, at every depth and whichever transition it ran, owes the same
/// claims, has one stream size and costs its parent the same `Aux`, through
/// a chain five deep and a merge of unequal depths. A file's trailer is one
/// column a distinct queried position, so a proof whose squeezes collide is
/// smaller (`docs/proof-format.md` §3.5): it is held to its role's size at
/// `n_queries` positions.
#[test]
fn the_accumulator_stays_bounded() {
    let f = fixture();
    let depth = |mut i: usize| {
        let mut d = 1;
        while let Some(parent) = f.cases[i].children[0] {
            d += 1;
            i = parent;
        }
        d
    };
    assert_eq!(depth(at("alice.prepare")), 5);
    assert_eq!(f.cases[at("bob.receive")].children, [Some(at("bob.genesis")), Some(at("alice.prepare"))], "a merge of a depth-1 and a depth-5 child");
    let (a, p) = (f.proofs[0].a(), f.proofs[at("alice.prepare")].p());
    let most_a = a.art().artifact().file_shape().expect("A's file shape").proof_bytes(a.case().pcs.n_queries()).expect("A's proof size");
    let most_p = p.art().artifact().file_shape().expect("P's file shape").proof_bytes(p.case().pcs.n_queries()).expect("P's proof size");
    let (first_a, first_p) = (a.stats(), p.stats());
    for (c, proof) in f.cases.iter().zip(&f.proofs) {
        let st = proof.stats();
        let (first, most, acc) = match proof {
            Proof::A(_) => (&first_a, most_a, (6, 10)),
            Proof::P(_) => (&first_p, most_p, (5, 11)),
        };
        assert_eq!(st.acc, acc, "{}: the accumulator's shape", c.name);
        assert_eq!(st.stream_bytes, first.stream_bytes, "{}: the proof's stream", c.name);
        assert!(st.proof_bytes <= most, "{}: the proof's size {} past {most}, its size at n_queries positions", c.name, st.proof_bytes);
        assert_eq!(st.own_aux, first.own_aux, "{}: the parent's Aux cells for it", c.name);
    }
}

/// **The family is found at its pinned shape, and its census is pinned**:
/// each role's `Declared` from the family search with both applications,
/// the family built there (its rounds and the builds that stepped off) and
/// keygen's the build's; the family key and each role's rows digest; the
/// census of `bob.receive` (`A`) and `alice.prepare` (`P`).
#[test]
fn the_family_is_found_and_its_census_is_pinned() {
    let f = fixture();
    let (mut a, mut p) = synthetic::roles(dense_search_opts(), dense_search_opts());
    let t0 = std::time::Instant::now();
    let declared = find_family(&mut synthetic::spec(&mut a, &mut p)).expect("{A, P}'s shape with the applications");
    eprintln!("found in {:.1} s", t0.elapsed().as_secs_f64());
    expect!["Declared { pcs: PcsShape { grid: Grid { p_rows: 64, committed: 38, l_rows: 1, log_wit_cols: 10 }, log_domain: 16, n_queries: 38, grind: Grind { query: 15, fold: 8 } }, capacities: [8192, 6725] }"].assert_eq(&format!("{:?}", declared.0[0]));
    expect!["Declared { pcs: PcsShape { grid: Grid { p_rows: 64, committed: 38, l_rows: 6, log_wit_cols: 9 }, log_domain: 15, n_queries: 39, grind: Grind { query: 16, fold: 7 } }, capacities: [7767] }"].assert_eq(&format!("{:?}", declared.0[1]));
    let walked = build_family(&mut synthetic::spec(&mut a, &mut p), &declared).expect("{A, P} at its found shape");
    eprintln!("built in {} rounds; stepped off {:?}", walked.rounds, walked.stepped_off);
    let (aa, pa) = (a.analytic(&walked, A), p.analytic(&walked, P));
    assert!(f.fam.artifacts == [aa.art.bytes.clone(), pa.art.bytes.clone()], "keygen's family is the build's");
    eprintln!("A: {}P: {}", aa.report(), pa.report());
    let hex = |b: [u8; 32]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
    let (rows_a, rows_p) = (cache::rows_digest(&account_rows()), cache::rows_digest(&prepare_rows()));
    expect![[r#"
        key 8c2780d7f91e43feba7df664ca2b6c885ca7afe8e2063e598c722f3f610e934e
        rows A fe86ee2d498886f0a637f54ec48088fe5701d7ad79dc65fade652558e499fdc2
        rows P cec63dfa43ae5c3031f0c24e4ece0a7bd255cc5d6c8c670d95a22f11717dfcfa"#]]
    .assert_eq(&format!("key {}\nrows A {}\nrows P {}", hex(f.fam.manifest.key()), hex(rows_a), hex(rows_p)));
    expect!["gates (4054, 12, 42) terms (2405, 1647) p_len 2958 u (2818, 14); level.system (12, 14) nonzeros [4669, 7242, 7507]; cells (66560, 66048) witness 65536; block (503, 512); pads (2818, 65); stream 73792 B proof 107224 B; as a child: Aux 7686; acc (6, 10)"].assert_eq(&census_line(f.proofs[at("bob.receive")].a()));
    expect!["gates (3284, 12, 812) terms (1793, 1489) p_len 2520 u (2251, 14); level.system (12, 14) nonzeros [3882, 5668, 5905]; cells (35840, 35458) witness 32768; block (254, 256); pads (2251, 65); stream 57680 B proof 95112 B; as a child: Aux 6393; acc (5, 11)"].assert_eq(&census_line(f.proofs[at("alice.prepare")].p()));
}

/// **Every CART file of the family's key directory is read**: each
/// holds a matrix a role's tape names, but `Φ`'s, which keygen writes for
/// every level and no tape of this family names. Past one group keygen
/// writes the stacked SC file and no group's own.
#[test]
fn every_cart_file_of_the_directory_is_read() {
    let f = fixture();
    let tapes = [f.proofs[at("bob.receive")].a().tape(), f.proofs[at("alice.prepare")].p().tape()];
    let named: std::collections::BTreeSet<&[u8; 32]> = tapes.iter().flat_map(|t| t.matrices.iter().chain(&t.deferred)).collect();
    let store = cache::store_of(&f.files).expect("the store");
    let unread: Vec<String> = store.files().filter(|(_, _, hs)| !hs.iter().any(|h| named.contains(h))).map(|(p, ..)| p.display().to_string()).collect();
    let phi = morps_cart::file_digest(&morps_snark::recursion::cart::frobenius_artifact().expect("Φ emits"));
    assert_eq!(unread, [format!("{}.{}", morps_field::hex::encode(&phi), morps_cart::FILE_EXT)], "CART files no tape reads");
    eprintln!("{} CART files, every one read but Φ's", store.files().count());
}

/// A false parent's refusal: its opening's terminal relation.
const OPENING: VerifyError = VerifyError::Reject { at: "opening", index: 0 };

/// **A false child is refused**, in `bob.receive`'s slot 1 beside the
/// account's real proof: a corrupted `P` (an `Aux` cell bent), proved
/// regardless, is refused by the native verifier, `A`'s verifier setup and
/// the decider; an `A`'s proof there is not even placed by the parent's
/// workload, its transcript being no `P`'s.
#[test]
fn a_false_child_is_refused() {
    let f = fixture();
    let r = at("bob.receive");
    let c = &f.cases[r];
    let child = |n: Option<usize>| f.proofs[n.expect("a real child")].child().clone();
    let (account, prepared) = (child(c.children[0]), child(c.children[1]));
    f.sa.prove([account.clone(), prepared.clone()], &c.step, seed(200)).verify().expect("the honest step");

    let mut bent = prepared;
    let aux = bent.plan.widths.offset(Block::Aux) as usize;
    bent.z_mut()[aux + 17] += F128::ONE;
    let proof = f.sa.forged_step([account.clone(), bent], &c.step, seed(205));
    assert_eq!(proof.verify(), Err(OPENING), "a corrupted child: the native verifier accepted it");
    let bytes = proof.file().expect("the proof writes");
    assert!(matches!(f.va.verify(&bytes, &c.step.state), Err(LoadError::Proof { err: OPENING, .. })), "a corrupted child: the setup's verifier accepted it");
    assert_eq!(f.decider().decide(&bytes, f.expected(r)).map(drop), Err(morps_decider::Error::Verify(OPENING)), "a corrupted child: the decider accepted it");

    let wrong = child(Some(at("alice.exclude")));
    let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f.sa.forged_step([account.clone(), wrong.clone()], &c.step, seed(211))));
    let msg = made.map(drop).err().and_then(|p| p.downcast_ref::<String>().cloned()).unwrap_or_default();
    assert!(msg.starts_with("the children's openings read back: class"), "an A in the P slot: {msg}");
}

/// The header's parameter bytes: the public item's after the key's 32, from
/// byte 44 of a `MORPSP01` file (`docs/proof-format.md` §3.1).
const PARAMS_AT: std::ops::Range<usize> = 76..92;

/// **A child under another network is refused** (`docs/network-parameters.md`
/// §4.5): `bob.genesis` proved honestly under [`synthetic::OTHER_PARAMS`]
/// and placed by hand in `bob.receive`'s slot 0, beside the `P` child's real
/// file, is refused by the native verifier, `A`'s verifier setup and the
/// decider; the same step over `bob.genesis`'s own proof, placed the same
/// way, is held by all three. A prover's file check refuses the other
/// network's file by its slot.
#[test]
fn a_child_under_another_network_is_refused() {
    use morps_snark::recursion::setup::Slot;
    let f = fixture();
    let (r, g, p) = (at("bob.receive"), at("bob.genesis"), at("alice.prepare"));
    let step = &f.cases[r].step;
    let other = f.sa.clone().at_params(&synthetic::OTHER_PARAMS).expect("A at another network");
    let genesis = other.prove_step_files([None, None], &f.cases[g].step, seed(300)).expect("bob.genesis under another network");
    assert_eq!(genesis.state(), f.cases[g].step.state, "the same step, another network");
    let other_file = genesis.file().expect("the file");
    assert_eq!(&other_file[PARAMS_AT], &synthetic::OTHER_PARAMS, "its header names its network");
    let verdict = |proof: &ChainProof<2, morps_artifact::mode::Clear>| -> [Result<(), String>; 3] {
        let bytes = proof.file().expect("the proof writes");
        [
            proof.verify().map_err(|e| e.to_string()),
            f.va.verify(&bytes, &step.state).map(drop).map_err(|e| e.to_string()),
            f.decider().decide(&bytes, f.expected(r)).map(drop).map_err(|e| e.to_string()),
        ]
    };
    let honest = f.sa.forged_slots([Slot::Child(f.proofs[g].child()), Slot::File(&f.bytes[p])], step, seed(301)).expect("placed");
    assert_eq!(verdict(&honest), [Ok(()), Ok(()), Ok(())], "the step over its own child, placed by hand");
    let foreign = f.sa.forged_slots([Slot::Child(genesis.child()), Slot::File(&f.bytes[p])], step, seed(302)).expect("placed");
    for (who, v) in ["the native verifier", "A's verifier setup", "the decider"].iter().zip(verdict(&foreign)) {
        assert!(v.is_err(), "a child under another network: {who} accepted it");
    }
    assert!(
        matches!(f.sa.check_step_files([Some(&other_file), Some(&f.bytes[p])], step), Err(LoadError::Child { slot: 0, .. })),
        "a prover took a child file of another network"
    );
}

/// **A proof decided at another network is refused**
/// (`docs/network-parameters.md` §4.5): `alice.prepare`'s file, decided by
/// a decider and a verifier setup told another network, is refused before
/// anything runs (`Error::Params`, `LoadError::Header`); with its header
/// rewritten to that network, by the run.
#[test]
fn a_proof_at_another_network_is_refused() {
    let f = fixture();
    let p = at("alice.prepare");
    let (bytes, state) = (&f.bytes[p], f.cases[p].step.state);
    assert_eq!(&bytes[PARAMS_AT], &synthetic::PARAMS, "the header names the history's network");
    let elsewhere = Expected { params: &synthetic::OTHER_PARAMS, ..f.expected(p) };
    let vp = VerifierSetup::<1, morps_artifact::mode::Pads>::of_family(&f.fam, P, &f.files, synthetic::LABEL)
        .and_then(|v| v.at_params(&synthetic::OTHER_PARAMS))
        .expect("P's verifier at another network");
    assert!(matches!(f.decider().decide(bytes, elsewhere), Err(morps_decider::Error::Params { .. })), "decided at another network");
    assert!(matches!(vp.verify(bytes, &state), Err(LoadError::Header(_))), "verified at another network");
    let mut rewritten = bytes.clone();
    rewritten[PARAMS_AT].copy_from_slice(&synthetic::OTHER_PARAMS);
    assert!(matches!(f.decider().decide(&rewritten, elsewhere), Err(morps_decider::Error::Verify(_))), "a rewritten header: the decider's run");
    assert!(matches!(vp.verify(&rewritten, &state), Err(LoadError::Proof { .. })), "a rewritten header: the verifier setup's run");
    assert!(vp.at_params(&[0; 32]).is_err(), "a verifier of two parameters for a family of one");
}

/// **F9: a family of two parameter counts is refused**
/// (`docs/network-parameters.md` §3.4): `A` at one parameter beside `P` of
/// the family keygen'd at none, named by one manifest, is refused at
/// admission by its own rule, before its groups are held.
#[test]
fn a_family_of_two_parameter_counts_is_refused() {
    let f = fixture();
    let (mut a, mut p) = synthetic::roles(dense_search_opts(), dense_search_opts());
    let (none, _) = cache::keygen_family(&mut morps_snark::recursion::finder::FamilySpec::new().with(&mut a).with(&mut p), find_family);
    let mut files = f.files.clone();
    files.0.extend(cache::kept_family(&none).0);
    let mut d = morps_decider::Decider::new(cache::store_of(&files).expect("the store"), morps_snark::recursion::leaf_table());
    let arts = [&f.fam.artifacts[0][..], &none.family.artifacts[1][..]];
    let manifest = morps_artifact::family::Manifest::new(arts.iter().map(|b| morps_core::artifact::hash(b)).collect()).expect("a manifest");
    let refused = d.admit_family(&manifest.encode(), &arts).expect_err("two parameter counts admitted");
    assert!(matches!(refused, morps_decider::Error::ParamCount { expected: 1, found: 0, .. }), "{refused}");
    assert_eq!(refused.family_rule(), Some("F9"));
    d.admit_family(&none.family.manifest.encode(), &none.family.artifacts.iter().map(Vec::as_slice).collect::<Vec<_>>()).expect("the family of none admits");
}

/// **A zero placeholder does not move the system** (`docs/recursion.md`
/// §7.4, `docs/network-parameters.md` §3.3): each role's plan, made under
/// keygen's placeholder (a zero key, a zero parameter, the null state), is
/// its plan under the family key, the history's network and a state.
#[test]
fn a_zero_placeholder_does_not_move_the_system() {
    use morps_core::transcript::Keyed;
    let f = fixture();
    let key = f.fam.manifest.key();
    for (name, n) in [("A", at("bob.receive")), ("P", at("alice.prepare"))] {
        let content = match &f.proofs[n] {
            Proof::A(l) => l.art().artifact().content(),
            Proof::P(l) => l.art().artifact().content(),
        };
        assert_eq!(morps_core::channel::n_params(content.tape.inputs), synthetic::N_PARAMS, "{name} reads the family's parameters");
        let placeholder = morps_core::channel::placeholder(&[0; 32], synthetic::N_PARAMS);
        let real = morps_core::channel::public_item(&key, &synthetic::PARAMS, &f.cases[n].step.state);
        let plan = |public: &[u8]| morps_snark::recursion::honest::plan(&content, Keyed::new(synthetic::LABEL, public)).expect("the plan");
        assert!(plan(&placeholder) == plan(&real), "{name}: the plan moved with the public item");
    }
}

/// **WHAT-IF over `P`'s rate**: the family found and built at
/// `ρ_A = 1/64` and `ρ_P ∈ {1/64, 1/256, 1/1024}`, each role's shape, own
/// `Aux`, permutations a child and proof bound printed, or that its search
/// does not close. From shapes alone.
///
/// ```text
/// cargo test --profile check-release -p morps-snark --test synthetic_family the_rate_sweep -- --ignored --nocapture
/// ```
#[test]
#[ignore = "measurement"]
fn the_rate_sweep() {
    for rho_p in [6usize, 8, 10] {
        let at = |r: usize| morps_pcs::SearchOpts { rate0: Some(r), ..dense_search_opts() };
        let (mut a, mut p) = synthetic::roles(at(6), at(rho_p));
        let t0 = std::time::Instant::now();
        let declared = match find_family(&mut synthetic::spec(&mut a, &mut p)) {
            Ok(declared) => declared,
            Err(e) => {
                eprintln!("sweep rho_P 1/2^{rho_p}: refused, {e:?} ({:.1} s)", t0.elapsed().as_secs_f64());
                continue;
            }
        };
        let walked = build_family(&mut synthetic::spec(&mut a, &mut p), &declared).expect("{A, P} at its found shape");
        let (sa, sp) = (a.analytic(&walked, A).stats(), p.analytic(&walked, P).stats());
        eprintln!(
            "sweep rho_A 1/64 rho_P 1/2^{rho_p}: A proof <= {} B (Aux {}, perms {}, {:?}), P proof <= {} B (Aux {}, perms {}, {:?}); {} rounds, stepped off {:?}, {:.1} s",
            sa.proof_bytes_max,
            sa.own_aux,
            sa.child_perms,
            declared.0[0].pcs,
            sp.proof_bytes_max,
            sp.own_aux,
            sp.child_perms,
            declared.0[1].pcs,
            walked.rounds,
            walked.stepped_off,
            t0.elapsed().as_secs_f64()
        );
    }
}
