//! **A level from its files** (`docs/verifier-artifact-format.md` §10,
//! `docs/proof-format.md` §3.6): [`world`]'s fold-only level at both
//! pure-pad modes, its compiled tape's artifact (`MORPSA20`, `MORPSC20`) and
//! its proof file on disk, admitted, audited against its statement and
//! decided by a decider that holds nothing but the directory; the clear
//! mode's KATs; one mode's artifact refused as the other's; a store that
//! lacks a file the tape names refused by name.

use morps_artifact::artifact::{Artifact, ArtifactError, Rule};
use morps_artifact::family::{Manifest, RoleId, manifest_file_name};
use morps_artifact::file::{PROOF_EXT, ProofFile, artifact_file_name};
use morps_artifact::mode::{Clear, PadMode, Pads};
use morps_cart::store::MatrixStore;
use morps_core::testing::tamper::Plan;
use morps_decider::{Decider, Expected, State};
use morps_pcs::testing::tamper::{Judge, file_sweep, schedule_locator};
use morps_snark::Draw;
use morps_snark::NoStatement;
use morps_snark::testing::on_disk::{Inputs, LABEL, OnDisk, SEED, World, WorldProof, grid_pcs, on_disk_pads, world};
use morps_sumcheck::matrix::{FoldMatrixProver, OffsetLifted};

use crate::support::{Scratch, kinds};
use expect_test::{Expect, expect};

/// [`world`]'s level at mode `M` from its files ([`on_disk_pads`]): a
/// decider holding nothing but the directory's files admits the artifact,
/// audits it against the statement and its matrices, and decides the
/// proof's bytes, ending on the native verifier's sponge, its outputs the
/// prover's accumulator and its claims held by the files. Every cell of the
/// file moved is refused ([`file_sweep`]); a store without the files the
/// tape names refuses to run it, naming the matrix.
fn decided_from_files<M: Draw<Pcs: morps_pcs::mode::Mode>>(w: &World, tag: &str) -> OnDisk {
    let f = on_disk_pads::<M>(w);
    let files = f.files;
    let art = Artifact::<M>::decode(&files.artifact).expect("the artifact decodes");
    let scratch = Scratch::new(tag);
    let put = |name: &str, b: &[u8]| std::fs::write(scratch.0.join(name), b).unwrap();
    for (i, cart) in files.carts.iter().enumerate() {
        put(&format!("{i}.cart"), cart);
    }
    put(&artifact_file_name(&files.hash), &files.artifact);
    put(&manifest_file_name(&files.key), &files.manifest);
    put(&format!("level.{PROOF_EXT}"), &files.proof);
    let mut dir = morps_decider::Dir::read(&scratch.0).expect("the directory reads");
    let mut decider = Decider::new(MatrixStore::from_files(std::mem::take(&mut dir.carts)).unwrap(), kinds());
    assert_eq!(decider.admit_dir(&dir).expect("the family admits"), vec![files.key]);
    family_refusals(&scratch.0, &files, tag);
    let (r, c) = w.cfg.dims;
    let l1 = OffsetLifted::new(&w.m1, r, c, 0);
    let lid = OffsetLifted::new(&w.id, r, c, 0);
    let all: Vec<&dyn FoldMatrixProver> = vec![&w.m0, &l1, &lid];
    morps_snark::artifact::audit(&art, &w.cfg, &NoStatement, &all).expect("the statement derives the artifact");
    let read = std::fs::read(scratch.0.join(format!("level.{PROOF_EXT}"))).unwrap();
    let expected = Expected { label: LABEL, params: &[], state: State::KeyOnly, role: morps_decider::RoleId(0) };
    let mut decided = decider.decide(&read, expected).expect("the decider decides the level from its files");
    assert_eq!(decided.header, files.header);
    // The outputs are the walk's: the accumulator is read through the level's walk at its first ones, and its outgoing
    // claims hold against the files.
    let values: Vec<morps_core::F128> = decided.run.outputs.clone();
    assert_eq!(f.shape.accumulator_at(&w.cfg, &values).unwrap(), f.acc, "the decider's outputs are the prover's accumulator");
    decider.decide_claims(&w.cfg, &f.acc).expect("the outgoing claims hold against the files");
    // The caller states the label and state; a header that is not them is
    // refused before anything runs, though the proof ran under it.
    assert!(
        matches!(decider.decide(&read, Expected { label: b"another label", ..expected }), Err(morps_decider::Error::Label { .. })),
        "a proof under another label than the caller's"
    );
    for state in [State::Is([0; 32]), State::Any] {
        assert!(
            matches!(decider.decide(&read, Expected { state, ..expected }), Err(morps_decider::Error::State { .. })),
            "a key-only proof decided as {state:?}"
        );
    }
    // The network parameters (`docs/network-parameters.md` §4.2): a caller
    // expecting one is refused by name, and a header carrying a key, one
    // and a state, an item of no parameter-reading role's length, at its
    // length; both before anything runs.
    assert!(
        matches!(decider.decide(&read, Expected { params: &[7; 16], ..expected }), Err(morps_decider::Error::Params { .. })),
        "a proof under other parameters than the caller's"
    );
    let item = morps_core::channel::public_item(read[44..76].try_into().unwrap(), &[7; 16], &[0; 32]);
    let longer = [&read[..40], &(item.len() as u32).to_le_bytes(), &item, &read[76..]].concat();
    assert_eq!(
        decider.decide(&longer, Expected { params: &[7; 16], state: State::Any, ..expected }).err(),
        Some(morps_decider::Error::File(morps_artifact::file::FileError::Public(80))),
        "a public item that is not the role's length"
    );
    assert_eq!(decided.sponge.challenge(), files.after, "the decider ends where the native verifier does");
    // **An artifact short of the target still decides; the report says so**: the
    // world's grid PCS is a small test shape, well short of 100 bits, and
    // the decider decided it above. It reports, it does not refuse
    // (`docs/pcs-interface.md` §9).
    let security = decider.admitted(&files.hash).expect("admitted").security().expect("a positive radius");
    eprintln!("{tag}: accepts; {security}");
    assert!(security.bits() < 100.0, "{tag}: the test level is below the deployed target: {security}");
    assert!(matches!(security.reaches(100.0), Err(morps_artifact::security::Insecure::Short { .. })), "{tag}: the report compared with 100 bits falls short");

    // Every cell of the file — header, stream, count, columns, siblings —
    // moved, and the file cut and extended, through the decider
    // (`morps_core::testing::tamper`), whose verdict on the tape — its query
    // set among it — is the native verifier's on every one.
    let shape = art.file_shape().expect("the file's shape");
    let loc = schedule_locator(&shape);
    let lv = WorldProof::<M>::new(w);
    let native = |b: &[u8]| {
        ProofFile::parse(b, &shape).is_ok_and(|(h, f)| h.label == LABEL && h.public == files.key && lv.verify(w, (&art.tape, &files.key), &f).is_ok())
    };
    file_sweep(&format!("{tag} file through the decider"), &files.proof, &shape, &loc, Plan::Full, Judge::Verifier, |b| {
        let decided = decider.decide(b, expected).map(drop);
        assert_eq!(decided.is_ok(), native(b), "{tag}: the decider and the native verifier disagree: {decided:?}");
        decided
    })
    .assert_sound();

    // **The wrong file is named, not substituted**: a store holding only
    // an unrelated matrix refuses to admit the tape, naming the one it lacks
    // (`docs/verifier-artifact-format.md` §11).
    let scratch2 = Scratch::new(&format!("{tag}-wrong"));
    std::fs::write(scratch2.0.join("other.cart"), morps_pcs::testing::identity_artifact(1, 2, 10).unwrap()).unwrap();
    std::fs::write(scratch2.0.join(artifact_file_name(&files.hash)), &files.artifact).unwrap();
    std::fs::write(scratch2.0.join(manifest_file_name(&files.key)), &files.manifest).unwrap();
    let mut dir2 = morps_decider::Dir::read(&scratch2.0).expect("the directory reads");
    let mut wrong = Decider::new(MatrixStore::from_files(std::mem::take(&mut dir2.carts)).unwrap(), kinds());
    let err = wrong.admit_dir(&dir2).map(drop).unwrap_err();
    assert!(matches!(err, morps_decider::Error::UnknownMatrix(_)), "{err}");
    files
}

/// **Family admission's refusals, each by name** (`docs/family-key.md`
/// §7.2, §11), over `dir`, the level's family-of-one directory: a proof of
/// another role than the caller's (F7, `Role`), under a key no admitted
/// family has (`Key`); a directory whose manifest names a role it lacks
/// (F4, `MissingRole`), an artifact no manifest names (`NotInFamily`), a
/// manifest under another name than its key (F3) or off its bytes (F1).
fn family_refusals(path: &std::path::Path, files: &OnDisk, tag: &str) {
    use morps_decider::Error;
    let dir = morps_decider::Dir::read(path).expect("the directory reads");
    let fresh = || Decider::new(MatrixStore::from_files(morps_decider::Dir::read(path).expect("the directory reads").carts).unwrap(), kinds());
    let mut decider = fresh();
    decider.admit_dir(&dir).expect("the family admits");
    let expected = Expected { label: LABEL, params: &[], state: State::KeyOnly, role: RoleId(0) };
    let got = decider.decide(&files.proof, Expected { role: RoleId(1), ..expected }).map(drop);
    assert_eq!(got, Err(Error::Role { expected: RoleId(1), found: RoleId(0) }), "{tag}: another role");
    let mut other = files.proof.clone();
    let at = 8 + 32 + 4;
    other[at] ^= 1;
    assert!(matches!(decider.decide(&other, expected), Err(Error::Key { .. })), "{tag}: a key no family has");
    let with = |manifests: Vec<(std::path::PathBuf, Vec<u8>)>, artifacts: Vec<(std::path::PathBuf, Vec<u8>)>| {
        let d = morps_decider::Dir { carts: Vec::new(), manifests, artifacts };
        fresh().admit_dir(&d).map(drop)
    };
    let art = || dir.artifacts.clone();
    let two = Manifest::new(vec![files.hash, [7; 32]]).unwrap();
    let named = |m: &Manifest| (manifest_file_name(&m.key()).into(), m.encode());
    assert_eq!(with(vec![named(&two)], art()), Err(Error::MissingRole(RoleId(1))), "{tag}: a role the directory lacks");
    assert_eq!(with(vec![], art()), Err(Error::NotInFamily(files.hash)), "{tag}: an artifact no manifest names");
    let misnamed = vec![(manifest_file_name(&[0; 32]).into(), files.manifest.clone())];
    assert!(matches!(with(misnamed, art()), Err(Error::BadArtifact(_))), "{tag}: a manifest under another name than its key");
    let mut cut = files.manifest.clone();
    cut.pop();
    assert!(matches!(with(vec![(manifest_file_name(&files.key).into(), cut)], art()), Err(Error::Manifest(_))), "{tag}: a manifest cut short");
    for c in morps_snark::testing::admission::family_cases(&files.artifact) {
        let arts: Vec<&[u8]> = c.artifacts.iter().map(Vec::as_slice).collect();
        let got = fresh().admit_family(&c.manifest, &arts).map(drop);
        assert_eq!(got.as_ref().err().and_then(Error::family_rule), Some(c.rule), "{tag}: {}: {got:?}", c.name);
    }
    let not_mine = Manifest::one([7; 32]);
    assert_eq!(
        fresh().admit_family(&not_mine.encode(), &[&files.artifact]).map(drop),
        Err(Error::NotInFamily(files.hash)),
        "{tag}: an artifact of another family"
    );
}

/// **A clear level decided from its files, beside the padded one**
/// (`docs/zk-pads.md` §8): the same level at both modes, each from its
/// artifact and its proof file alone ([`decided_from_files`]). The clear
/// artifact is `MORPSC20` and its file carries no salts; one mode's artifact
/// is refused as the other's, by its magic and, relabelled, by its
/// leaves' salt (L10), and the decider
/// admits neither under a magic that is no level's: the source tape's
/// and the retired ones.
///
/// **The clear KATs**: the SHA3-256 of the clear artifact (`MORPSC20`) and of
/// its proof file (`MORPSP01`, unsalted). A clear proof draws nothing from
/// its seed, so both are functions of the statement and the witness.
/// Moving these is a deliberate format change: update them in the same
/// commit and say so in the message.
#[test]
fn a_clear_proof_is_decided_from_its_files() {
    let w = world(SEED);
    let padded = decided_from_files::<Pads>(&w, "padded-files");
    let clear = decided_from_files::<Clear>(&w, "clear-files");
    let hex = |b: &[u8]| morps_field::hex::encode(&morps_cart::file_digest(b));
    println!("clear vs padded: artifact {} vs {} B, proof file {} vs {} B", clear.artifact.len(), padded.artifact.len(), clear.proof.len(), padded.proof.len());
    assert!(clear.proof.len() < padded.proof.len(), "the clear proof is the smaller: no salts");
    CLEAR_ARTIFACT_KAT.assert_eq(&hex(&clear.artifact));
    CLEAR_PROOF_FILE_KAT.assert_eq(&hex(&clear.proof));
    assert_eq!(decided_from_files::<Clear>(&w, "clear-again").proof, clear.proof, "a clear proof file is deterministic");

    // One mode's artifact is not the other's: by its magic...
    let rule = |r: Result<(), ArtifactError>| r.unwrap_err().rule;
    assert_eq!(rule(Artifact::<Pads>::decode(&clear.artifact).map(drop)), Rule::Tape);
    assert_eq!(rule(Artifact::<Clear>::decode(&padded.artifact).map(drop)), Rule::Tape);
    // ...and relabelled, by its leaves (a hiding mode salts them, a plain
    // one does not: L10).
    let relabel = |b: &[u8], magic: [u8; 8]| [&magic[..], &b[8..]].concat();
    assert!(matches!(rule(Artifact::<Pads>::decode(&relabel(&clear.artifact, Pads::MAGIC)).map(drop)), Rule::L10));
    assert!(matches!(rule(Artifact::<Clear>::decode(&relabel(&padded.artifact, Clear::MAGIC)).map(drop)), Rule::L10));
    let mut decider = Decider::new(MatrixStore::new(), kinds());
    for magic in [*b"MORPSX09", *b"MORPSA12", *b"MORPSC12", *b"MORPSA11", *b"MORPSC11"] {
        let err = decider.admit(&relabel(&clear.artifact, magic)).unwrap_err();
        assert!(matches!(err, morps_decider::Error::Artifact(ArtifactError { rule: Rule::Tape, .. })), "{magic:?}: {err}");
    }
}

/// **The relations section is the native verifier's rows on every grid**
/// (`docs/zk-pads.md` §5.5): over the small level at each of the end-to-end
/// grids, the decider's relation rows (`walk`) equal the padded
/// domain's `K₁`, `K₂` from the native walk (`native_relations`),
/// coefficient by coefficient, on the honest proof and with every element
/// of its stream moved.
fn the_relations_are_the_native_rows<M: Draw<Pcs: morps_pcs::mode::Mode>>() {
    use morps_core::transcript::Keyed;
    let w = world(SEED);
    let grids = [None, Some((16, 0, 5, 7)), Some((4, 4, 7, 8))];
    for g in grids {
        let lv = match g {
            None => WorldProof::<M>::new(&w),
            Some((p_rows, l_rows, log_cols, log_domain)) => WorldProof::<M>::over(&w, grid_pcs::<M::Pcs>(p_rows, l_rows, log_cols, log_domain)),
        };
        let artifact = lv.artifact(&w);
        let art = Artifact::<M>::decode(&artifact).expect("the artifact decodes");
        let key = Manifest::one(art.hash).key();
        let carts =
            lv.carts(&w).into_iter().enumerate().map(|(i, c)| (format!("{i}.cart").into(), morps_cart::AlignedBytes::from_slice(&c))).collect::<Vec<_>>();
        let mut decider = Decider::new(MatrixStore::from_files(carts).unwrap(), kinds());
        decider.admit(&artifact).expect("the artifact admits");
        let (_, file) = lv.prove(&w, &Inputs::of(&w, 2), &key);
        let compare = |f: &morps_artifact::file::ProofFile, what: &str| {
            let run = decider.walk(&art.hash, Keyed::new(LABEL, &key), f);
            let native = lv.with_ctx(&w, |ctx| morps_snark::native_relations::<M, _, _>(&lv.pcs, ctx, (&art.tape, &key), Keyed::new(LABEL, &key), f));
            match (run, native) {
                (Ok((run, _)), Ok(native)) => assert_eq!(run.rows, native, "{g:?}, {what}: the relations are the native rows"),
                (Err(_), Err(_)) => {}
                (a, b) => panic!("{g:?}, {what}: the two walks disagree on running: {:?} / {:?}", a.map(|_| ()), b.map(|_| ())),
            }
        };
        compare(&file, "the honest proof");
        let e = morps_field::ELEM_BYTES;
        for i in 0..file.stream.len() / e {
            let mut bad = file.clone();
            bad.stream[i * e] ^= 1;
            compare(&bad, &format!("element {i} moved"));
        }
    }
}

#[test]
fn the_relations_are_the_native_rows_padded() {
    the_relations_are_the_native_rows::<Pads>();
}

#[test]
fn the_relations_are_the_native_rows_clear() {
    the_relations_are_the_native_rows::<Clear>();
}

/// [`a_clear_proof_is_decided_from_its_files`]'s clear artifact KAT.
const CLEAR_ARTIFACT_KAT: Expect = expect!["810fd26e35e5bc544120a71173cba520fa10e40ed166c2218dff973d91a000f5"];
/// [`a_clear_proof_is_decided_from_its_files`]'s clear proof file KAT.
const CLEAR_PROOF_FILE_KAT: Expect = expect!["00fed05a1bcb297fb2604476f04740a950b8614bbbc11ddf06df65608a248972"];
