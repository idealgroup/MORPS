//! Emit differential fixtures for foreign interpreters
//! (`docs/verifier-artifact-format.md` §15): field-mul KATs, the level-lincheck
//! artifact, and per-case proof read-streams with the Rust verifier's
//! verdict and outputs.
//!
//! Every case is a run under its artifact's key: the transcript absorbs
//! the label, then the artifact's hash (`Transcript::keyed`), so each
//! artifact is made in two passes — traced from a proof under a
//! placeholder key, then its cases proved under the real one.
//!
//! Each artifact names its leaf set (`"leaves"`), which is how a foreign
//! interpreter knows which registry ids to supply: the lincheck's
//! `level.matrix_mle` on a lifted identity.
//!
//!     cargo run -p morps-snark --example emit_fixtures --release
//!
//! Writes `python/fixtures/fixtures.json`. A foreign interpreter that
//! reproduces every verdict and output value, byte for byte, agrees
//! with the deployed verifier on these shapes.
//!
//! Also writes the **proof files** of `docs/proof-format.md` §9 into
//! `python/fixtures/proofs/`, laid out as §3.6 says: the deployed proof,
//! keyed with its artifact's hash (the decider's outermost check), as
//! `deployed-w128.morpsp` (the
//! `MORPSP01` file) beside the artifact that reads it, `<hex H(A)>.morpsa`,
//! and the CART files its tape names, `<hex SHA3>.cart`; and an index,
//! `proofs.json`, holding per proof the label, the public item, `H(A)`,
//! the opening record `O` (§3.4, as a check on the Python decoder: the
//! reader takes it from the artifact), the positions, and `after` — the
//! challenge the native verifier squeezes after the whole schedule. The
//! directory is then **read back and decided**: a decider holding
//! nothing but the directory's files admits the artifacts and decides
//! each proof from its bytes, ending on `after`. The `w = 128` file's
//! pin is `python/morpsa/run_fixtures.py`'s `PROOF_FILE_KATS`.
//!
//! And a **clear level** (`docs/zk-pads.md` §8) in a directory of its
//! own, `python/fixtures/clear/`, laid out the same way: the fold-only level
//! of `morps_snark::testing::on_disk` as `clear.morpsp` (unsalted) beside its
//! `MORPSC20` artifact, its CART files and its `proofs.json`, decided from
//! the directory the same way. Its two digests are the ones
//! `morps-decider`'s `a_clear_proof_is_decided_from_its_files` pins, and
//! `test_decider.py` pins them too.

#![allow(clippy::disallowed_methods, reason = "a test/example/bench crate: the truncating zip is allowed (clippy.toml)")]

use morps_core::testing::fixture::{Logged, hex, hexes, reads_json, verdict_json};
use morps_core::testing::rand_point_hi_first;
use std::fmt::Write as _;

use morps_core::channel::Verifier;
use morps_core::channel::{Prover, Sink as _};
use morps_core::interp::{self, Instance};
use morps_core::sym::Source as _;
use morps_core::sym::{Leaf, Plain};
use morps_core::trace::{Trace, Traced};
use morps_core::transcript::{Keyed, Transcript};
use morps_core::wire::{ProofReader, add};
use morps_core::{F128, artifact};
use morps_field::eq_table;
use morps_snark::recursion::case::{DeployedCase, DeployedWorkload};
use morps_sumcheck::accumulate::MatrixMleLeaf;
use morps_sumcheck::linrows::{self, LIN_EVAL_SHAPE, LinStatement, RowClaim, Scalar};
use morps_sumcheck::matrix::{DenseMatrix, FoldMatrixProver};

/// The key a tape is traced under: its artifact's hash does not exist
/// until the tape is serialized, and the key is never on the tape.
const PLACEHOLDER: [u8; 32] = [0u8; 32];

struct Case {
    name: &'static str,
    inputs: Vec<F128>,
    reads: Vec<(u8, Vec<F128>)>,
    trailing: bool,
    outputs: Option<Vec<F128>>, // Some = accept
}

fn write_case(s: &mut String, c: &Case) {
    write!(
        s,
        "{{\"name\":\"{}\",\"trailing\":{},\"inputs\":{},\"reads\":{},{}",
        c.name,
        c.trailing,
        hexes(&c.inputs),
        reads_json(&c.reads),
        verdict_json(c.outputs.as_deref())
    )
    .unwrap();
}

fn write_artifact(s: &mut String, name: &str, label: &[u8], leaves: &str, bytes: &[u8], cases: &[Case]) {
    write!(
        s,
        "{{\"name\":\"{name}\",\"label\":\"{}\",\"leaves\":{leaves},\"bytes\":\"{}\",\"hash\":\"{}\",\"cases\":[",
        String::from_utf8_lossy(label),
        morps_field::hex::encode(bytes),
        morps_field::hex::encode(&artifact::hash(bytes))
    )
    .unwrap();
    for (i, c) in cases.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        write_case(s, c);
    }
    write!(s, "]}}").unwrap();
}

// ---- the level lincheck (docs/matrix-folding.md §4), standalone: one
// deferred matrix (the lifted identity) and two claim rows on it, each a
// `level.matrix_mle` call. Each claim row is fixed on the transcript before
// the lincheck runs, as in a level an earlier sumcheck fixes it: its point
// squeezed, then its value sent as a `Scalar` (docs/transcript.md §4.1).
// So the artifact reads nothing in the clear and takes no input, and the
// oracle here is `morps_core::interp::run` on the traced tape.

const LIN_NU_R: usize = 2;
const LIN_NU: usize = 4;
const LIN_CLAIMS: usize = 2;
/// A stand-in for the identity's CART content hash: the fixture pins
/// the leaf's arithmetic, not the matrix table's resolution.
const LIN_DIGEST: [u8; 32] = [0x1d; 32];

/// The `2^LIN_NU_R`-square identity in the low corner of
/// `2^LIN_NU_R × 2^LIN_NU`: the fixture's one matrix.
fn lin_matrix() -> DenseMatrix {
    let (nu_r, nu) = (LIN_NU_R, LIN_NU);
    DenseMatrix {
        nu_rows: nu_r,
        nu_cols: nu,
        entries: (0..1usize << (nu_r + nu)).map(|i| if (i >> nu) == (i & ((1 << nu) - 1)) { F128::ONE } else { F128::ZERO }).collect(),
    }
}

struct LinInstance {
    stmt: LinStatement,
    claims: Vec<RowClaim>,
    /// The prover's log: the stream a verifier reads — each round's pair,
    /// then the evaluation.
    log: Vec<u8>,
}

fn lin_instance(seed: u64, label: &[u8], key: &[u8; 32]) -> LinInstance {
    let m = lin_matrix();
    let witness = rand_point_hi_first(seed ^ 0x2, 1 << LIN_NU);
    let dot = |a: &[F128], b: &[F128]| a.iter().zip(b).fold(F128::ZERO, |acc, (&x, &y)| acc + x * y);
    let mut tp = Prover::keyed(Keyed::new(label, key), Plain);
    let claims: Vec<RowClaim> = (0..LIN_CLAIMS)
        .map(|_| {
            let row = tp.challenges(LIN_NU_R);
            let value = dot(&m.apply_transpose(&eq_table(&row)), &witness);
            tp.run_phase(LIN_EVAL_SHAPE, 0, |k| {
                k.message(Scalar::new([value]));
            });
            RowClaim::new(0, row, value)
        })
        .collect();
    let stmt = LinStatement { digests: vec![LIN_DIGEST], nu: LIN_NU };
    let mats: Vec<&dyn FoldMatrixProver> = vec![&m];
    let _ = linrows::prove(&stmt, &claims, &mats, &witness, &mut tp);
    LinInstance { stmt, claims, log: tp.log().to_vec() }
}

fn trace_lin(inst: &LinInstance, label: &[u8]) -> Vec<u8> {
    let m = lin_matrix();
    let mats: Vec<&dyn FoldMatrixProver> = vec![&m];
    let mut tt = Verifier::keyed(Keyed::new(label, &PLACEHOLDER), Trace::new(), ProofReader::new(&inst.log));
    let one = <morps_core::sym::Fixed<Traced> as morps_core::sym::Arith>::one();
    let claims: Vec<RowClaim<morps_core::sym::Fixed<Traced>>> = inst
        .claims
        .iter()
        .map(|c| {
            let row = tt.challenges(LIN_NU_R);
            let value = tt.run_phase(LIN_EVAL_SHAPE, 0, |src| Ok(src.message::<Scalar>()?[0].clone())).expect("the claim's value");
            RowClaim::scaled(c.matrix, row, one.clone(), value)
        })
        .collect();
    let out = linrows::check(&inst.stmt, &claims, &mats, &mut tt).expect("trace lincheck");
    let dom = tt.domain_mut();
    for r in &out.r {
        dom.output(r.get());
    }
    artifact::encode_tape(&tt.into_domain().take_tape())
}

fn lin_case(name: &'static str, art: &artifact::TapeArtifact, label: &[u8], stream: &[u8]) -> Case {
    let m = lin_matrix();
    let leaf = MatrixMleLeaf { matrix: &m, digest: LIN_DIGEST };
    let leaves: Vec<&dyn Leaf> = (0..LIN_CLAIMS).map(|_| &leaf as &dyn Leaf).collect();
    let mut t = Transcript::keyed(Keyed::new(label, &art.hash));
    let inputs = interp::public_inputs(art.tape.inputs, &t).expect("the tape takes no input");
    let replay = Logged::new(stream);
    let log = replay.log.clone();
    let outputs = interp::run(&art.tape, &Instance { leaves: &leaves, inputs: &inputs }, &mut morps_core::interp::Queries::none(), &mut t, replay).ok();
    let reads = log.borrow().clone();
    let trailing = reads.iter().map(|(_, v)| 16 * v.len()).sum::<usize>() != stream.len();
    Case { name, inputs, reads, trailing, outputs }
}

fn lin_artifact(s: &mut String) {
    let label: &'static [u8] = b"fix-lincheck";
    let bytes = trace_lin(&lin_instance(0x5a, label, &PLACEHOLDER), label);
    let art = artifact::decode(&bytes).expect("validate lincheck");
    assert_eq!(art.tape.calls.iter().map(|c| c.id.as_str()).collect::<Vec<_>>(), ["level.matrix_mle"; LIN_CLAIMS]);
    let a = lin_instance(0x5a, label, &art.hash);
    let b = lin_instance(0x6b, label, &art.hash);
    assert_eq!(trace_lin(&b, label), bytes, "the lincheck tape is per-shape");

    let mut cases = vec![lin_case("lin-honest-a", &art, label, &a.log), lin_case("lin-honest-b", &art, label, &b.log)];
    assert!(cases.iter().all(|c| c.outputs.is_some()));
    // The stream: each claim's value (one element), then the lincheck's
    // round pairs, then its evaluation, the last element.
    let mut moved = a.log.clone();
    add(&mut moved, 0, 0, F128::ONE);
    cases.push(lin_case("lin-wrong-value", &art, label, &moved));
    let mut bad = a.log.clone();
    let end = bad.len();
    add(&mut bad, end - 16, 0, F128::ONE);
    cases.push(lin_case("lin-tampered-eval", &art, label, &bad));
    let mut short = a.log.clone();
    short.drain(end - 48..end - 16);
    cases.push(lin_case("lin-short", &art, label, &short));
    let mut moved = a.log.clone();
    add(&mut moved, 16, 0, F128::ONE);
    cases.push(lin_case("lin-wrong-second-value", &art, label, &moved));
    assert!(cases[2..].iter().all(|c| c.outputs.is_none()));
    assert!(a.claims.len() == LIN_CLAIMS && art.tape.inputs == 0);
    let leaves = format!("{{\"kind\":\"linrows\",\"nu_rows\":{LIN_NU_R},\"nu_cols\":{LIN_NU},\"inner\":[{LIN_NU_R},{LIN_NU_R}],\"n_claims\":{LIN_CLAIMS}}}");
    write_artifact(s, "lincheck", label, &leaves, &bytes, &cases);
}

fn main() {
    let mut s = String::from("{\n");

    // Field-mul KATs.
    let pts = rand_point_hi_first(0xf1e1d, 48);
    write!(s, "\"mul_kats\":[").unwrap();
    let kats: Vec<String> = pts.chunks(2).map(|p| hexes(&[p[0], p[1], p[0] * p[1]])).collect();
    writeln!(s, "{}],", kats.join(",")).unwrap();

    write!(s, "\"artifacts\":[").unwrap();

    // ---- The level lincheck.
    lin_artifact(&mut s);
    write!(s, "]\n}}\n").unwrap();

    std::fs::create_dir_all("python/fixtures").expect("mkdir");
    std::fs::write("python/fixtures/fixtures.json", &s).expect("write fixtures");
    println!("python/fixtures/fixtures.json: {} bytes", s.len());

    proof_files();
}

// ---- the proof files (`docs/proof-format.md` §9): the deployed proof,
// as a `MORPSP01` file beside the artifact that reads it.

/// Where the proof files go.
const PROOFS: &str = "python/fixtures/proofs";

/// The label the deployed proofs run under.
const DEPLOYED_LABEL: &[u8] = b"morps-deployed";

/// One proof file's index entry.
struct ProofEntry {
    name: String,
    label: &'static [u8],
    public: Vec<u8>,
    hash: [u8; 32],
    /// The opening's numbers its tape states, and a column's symbols.
    dims: (morps_artifact::security::OpeningDims, usize),
    positions: Vec<usize>,
    after: F128,
    bytes: usize,
}

/// One proof as written: its index entry, the file, its family's artifacts
/// in role order (its own among them), and the CART files their tapes name.
type Written = (ProofEntry, Vec<u8>, Vec<Vec<u8>>, Vec<Vec<u8>>);

/// A deployed level proved and recorded: its verifier's artifact, its
/// proof's file and `after`, from the native verifier.
struct Proved {
    art_bytes: Vec<u8>,
    art: morps_artifact::artifact::Artifact<morps_artifact::mode::Pads>,
    file: morps_artifact::file::ProofFile,
    after: F128,
    /// The level's own `level.system`, as a CART file.
    system: Vec<u8>,
}

/// **The deployed proof of `c` over `w`, recorded**: the level's
/// declaration ([`morps_snark::recursion::setup::with_proof_parts`])
/// proved at pinned prover seed 1 under `w`'s public item, its verifier traced
/// into an artifact, and `after` from the native verifier at the
/// artifact's shape.
fn prove_deployed(w: &DeployedWorkload, c: &DeployedCase, label: &[u8]) -> Proved {
    use morps_artifact::mode::Pads;
    use morps_snark::recursion::consumer::ScWitness;
    use morps_snark::recursion::proof::{ProofWitness, prove_proof, trace_proof};
    use morps_snark::recursion::setup::with_proof_parts;

    let key = w.public();
    with_proof_parts(w, c, |pt| {
        let d = &pt.d;
        let shape = d.derived::<Pads>(&c.pcs).map(|d| d.shape).expect("the level lays out");
        let witness =
            ProofWitness { inputs: &c.inputs, dense: &c.dense, aux: &c.aux, sc: &[ScWitness { widths: &w.children[0].plan.widths, z: w.children[0].z() }] };
        let mut p = Prover::keyed(Keyed::new(label, &key), morps_core::sym::Plain);
        let (_, file) =
            prove_proof::<Pads>(&c.pcs, d, &shape, pt.fold, &witness, morps_hash::prg::ProverSeed::pinned(1), &mut p).expect("the deployed proof proves");
        let tape = trace_proof::<Pads>(
            &c.pcs,
            d,
            &shape,
            &file,
            &mut Verifier::keyed(Keyed::new(label, &key), morps_core::trace::Trace::new(), ProofReader::new(&file.stream)),
        )
        .expect("it records");
        let (art_bytes, art) = morps_snark::artifact::emit::<Pads, _>(&tape, &c.pcs, &d.context(&shape), &[morps_artifact::family::RoleId(0)])
            .expect("the level's artifact emits");
        let read = morps_snark::verify::<Pads, _, _>(&c.pcs, &d.context(&shape), (&art.tape, &w.key), Keyed::new(label, &key), &file)
            .expect("the deployed proof verifies");
        let system = morps_snark::system::system_artifact(&shape.level.stack).expect("level.system emits");
        Proved { art_bytes, art, file, after: read.after, system }
    })
}

/// **The deployed proof, as a file, keyed with its artifact's
/// hash**: the shape's
/// artifact recorded once under the test key — no tape holds its key —
/// then the workload keyed with its hash proved, recorded (the same
/// artifact) and written under it. The stream is walked once more here,
/// by the interpreter's schedule walk over the file's own bytes, which
/// must end on the same `after`: the fixture is checked before Python
/// reads it. Returns the index entry, the file, the artifact, and the
/// CART files its tape names.
fn deployed_file() -> Written {
    use morps_artifact::file::Header;
    use morps_snark::recursion::fixtures::{deployed_case, deployed_workload, deployed_workload_keyed};

    let label = DEPLOYED_LABEL;
    // Its family is `{B, D}` (`docs/family-key.md` §11): the base child at
    // role 0, the deployed level at 1; both artifacts are the shapes', so a
    // proof under a placeholder key names them.
    let (hash, family) = {
        let w = deployed_workload();
        let d = prove_deployed(&w, &deployed_case(&w), label);
        let b = w.children[0].artifact.bytes_at(d.art.groups[0].mode);
        (d.art.hash, vec![b, d.art_bytes])
    };
    let manifest = morps_artifact::family::Manifest::new(family.iter().map(|b| morps_core::artifact::hash(b)).collect()).expect("the family");
    let w = deployed_workload_keyed(&manifest.key());
    let c = deployed_case(&w);
    let key = w.public();
    let Proved { art_bytes, art, file, after, system } = prove_deployed(&w, &c, label);
    assert_eq!(art.hash, hash, "the artifact moved with the key");
    assert!(art_bytes == family[1], "the family's artifact is the proof's");
    let shape = art.file_shape().expect("the file's shape");
    let header = Header { artifact: art.hash, public: key.to_vec(), label: label.to_vec() };
    let bytes = file.write(&header, &shape).expect("the proof writes");

    let dims = (art.dims, art.query.rows as usize);
    let positions = walked_positions(&art.tape, &dims.0, Keyed::new(label, &key), &file, after, "deployed");

    // The files the tape's matrix table names: the level's own — its `level.system` and the code its
    // query half's `code.at` reads among them —, the child's, and the
    // constants.
    let l = c.pcs.layout();
    let own_code = morps_core::code::OpeningCode::new(l.log_domain, morps_core::mle::log2_ceil(l.msg_len())).expect("the level's code");
    let child = &w.children[0].files;
    let (child_system, _) = child.system.as_ref().expect("the child's level.system");
    let carts = vec![
        system,
        morps_snark::system::system_artifact(child_system).expect("the child's level.system emits"),
        c.case.unpack.file.bytes().to_vec(),
        morps_iop::keccak::cart::keccak_m_artifact().expect("the map emits"),
        morps_iop::keccak::cart::fixed_vectors_artifact(&c.case.lowered.hashes).expect("the vectors emit"),
        own_code.artifact().expect("the level's code emits"),
        morps_artifact::leaf::untwisted_duals_artifact(),
        c.sc_bytes(),
        child.unpack.file.bytes().to_vec(),
        morps_iop::keccak::cart::file_vectors_artifact(&child.file).expect("the child's vectors emit"),
        morps_snark::recursion::cart::frobenius_artifact().expect("Φ emits"),
    ];
    // The base child's own files, which its admission as a role reads.
    let carts =
        carts.into_iter().chain(morps_snark::recursion::cache::carts(child).expect("the child's files emit").0.into_values().map(|b| b.to_vec())).collect();

    let entry = ProofEntry { name: "deployed-w128".to_string(), label, public: key.to_vec(), hash: art.hash, dims, positions, after, bytes: bytes.len() };
    (entry, bytes, family, carts)
}

/// **The schedule walked over a file's stream** (`interp::atoms` over the schedule):
/// the tape's sponge events, through the interpreter's
/// schedule walk under `keyed`. It must end on the native verifier's
/// `after`, and its last `n_queries` squeezes are the queries: returns the
/// distinct positions, one a column of `file`.
fn walked_positions(
    tape: &morps_core::trace::Tape,
    record: &morps_artifact::security::OpeningDims,
    keyed: Keyed<'_>,
    file: &morps_artifact::file::ProofFile,
    after: F128,
    what: &str,
) -> Vec<usize> {
    use morps_core::trace::Tape;
    let walk = Tape { msgs: tape.msgs, challenges: tape.challenges, ..Default::default() }.scheduled(&tape.schedule());
    let mut sponge = Transcript::keyed(keyed);
    let atoms = interp::atoms(&walk, &Instance { leaves: &[], inputs: &[] }, &mut interp::Queries::none(), &mut sponge, ProofReader::new(&file.stream))
        .expect("the stream walks its schedule");
    assert_eq!(sponge.challenge(), after, "{what}: the stream's walk is not in lockstep with the verifier");
    let mask = (1u128 << record.log_domain) - 1;
    let mut positions: Vec<usize> =
        atoms.challenges[atoms.challenges.len() - record.n_queries..].iter().map(|c| (c.to_u128() & u64::MAX as u128 & mask) as usize).collect();
    positions.sort_unstable();
    positions.dedup();
    assert_eq!(positions.len(), file.opened.columns().len(), "{what}: the columns are the positions");
    positions
}

/// The role of `e`'s artifact in the family its public item's key names.
fn role_of(decider: &morps_decider::Decider, e: &ProofEntry) -> morps_decider::RoleId {
    let key: [u8; 32] = e.public[..32].try_into().expect("a key");
    decider.family(&key).expect("its family is admitted").role_of(&e.hash).expect("a role of it")
}

/// **The directory read back and decided** (`docs/proof-format.md` §3.6 E): a
/// decider over nothing but `dir` — the store its `.cart` files, the SC
/// consumers' bit forms among them as `Frob` nodes over their field forms
/// (`docs/cart-format.md` §5.5), and every artifact admitted from its file under its hash — decides
/// each `.morpsp` from its bytes, ending on the index's `after`.
fn decide_dir(dir: &str, entries: &[ProofEntry]) {
    use morps_cart::store::MatrixStore;
    use morps_decider::Decider;
    let mut files = morps_decider::Dir::read(dir).expect("the directory reads");
    let store = MatrixStore::from_files(std::mem::take(&mut files.carts)).expect("the directory's CART files index, every expansion resolved");
    let mut decider = Decider::new(store, morps_snark::recursion::leaf_table());
    let keys = decider.admit_dir(&files).expect("the directory's families admit");
    for e in entries {
        assert!(keys.contains(&e.public[..32].try_into().expect("a key")), "{}: its family is in the directory", e.name);
        let path = format!("{dir}/{}.{}", e.name, morps_artifact::file::PROOF_EXT);
        let bytes = std::fs::read(&path).expect("the proof file reads");
        let t0 = std::time::Instant::now();
        // The files are this run's own: the label and state are the entry's.
        let state = if e.public.len() == 32 { morps_decider::State::KeyOnly } else { morps_decider::State::Any };
        let mut decided = decider
            .decide(&bytes, morps_decider::Expected { label: e.label, params: &[], state, role: role_of(&decider, e) })
            .unwrap_or_else(|err| panic!("{path}: the decider refuses it: {err}"));
        assert_eq!(decided.sponge.challenge(), e.after, "{path}: the decider's sponge is not the native verifier's");
        println!("{path}: decided from disk in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    }
}

/// **The clear level as a file** (`docs/zk-pads.md` §8): the fold-only
/// level of [`morps_snark::testing::on_disk`] at `Clear` — the
/// `MORPSC20` artifact and the unsalted `MORPSP01` file whose digests
/// `morps-decider`'s `a_clear_proof_is_decided_from_its_files` pins — its
/// stream walked as [`deployed_file`]'s is. Returns the index entry, the
/// file, the artifact, and the CART files its tape names.
fn clear_file() -> Written {
    use morps_artifact::artifact::Artifact;
    use morps_artifact::file::ProofFile;
    use morps_artifact::mode::Clear;
    use morps_snark::testing::on_disk::{LABEL, SEED, on_disk_pads, world};

    let files = on_disk_pads::<Clear>(&world(SEED)).files;
    let art = Artifact::<Clear>::decode(&files.artifact).expect("the clear artifact decodes");
    let shape = art.file_shape().expect("the file's shape");
    let (header, file) = ProofFile::parse(&files.proof, &shape).expect("the clear file parses");
    assert_eq!(header, files.header, "the clear file names its run");
    let dims = (art.dims, art.query.rows as usize);
    let key = &header.public;
    let positions = walked_positions(&art.tape, &dims.0, Keyed::new(LABEL, key), &file, files.after, "clear");
    let entry =
        ProofEntry { name: "clear".into(), label: LABEL, public: key.clone(), hash: files.hash, dims, positions, after: files.after, bytes: files.proof.len() };
    (entry, files.proof, vec![files.artifact], files.carts)
}

/// Where the clear level's files go: a directory of its own, so the
/// deployed proofs' directory and index are the padded files alone.
const CLEAR: &str = "python/fixtures/clear";

/// Where the family `{A, P}`'s files go (`docs/family-setup.md` §2.5).
const FAMILY: &str = "python/fixtures/family";

/// The label `{A, P}`'s proofs run under.
const CHAIN_LABEL: &[u8] = b"morps-chain";

/// **The family `{A, P}` as files** (`docs/family-setup.md` §2.5, F7):
/// keygen's cache, both setups from its directory, and the chain's first
/// four proofs ([`morps_snark::testing::family::ap_chain`]), each walked as
/// [`deployed_file`]'s is, beside both roles' artifacts and the CART files
/// the proofs reach.
fn family_files() -> Vec<Written> {
    use morps_artifact::family::RoleId;
    use morps_artifact::mode::{Clear, Pads};
    use morps_snark::recursion::{cache, setup::ProverSetup};
    use morps_snark::testing::family::{ApChain, ap_chain, ap_key};
    let (key, outcome) = ap_key(CHAIN_LABEL);
    println!("{{A, P}}: keygen {outcome}");
    let files = cache::kept_family(&key);
    let sa = ProverSetup::<2, Clear>::of_family(&key.family, RoleId(0), &files, CHAIN_LABEL).expect("A's setup");
    let sp = ProverSetup::<1, Pads>::of_family(&key.family, RoleId(1), &files, CHAIN_LABEL).expect("P's setup");
    let ApChain { a0, p1, a2, p3 } = ap_chain(&sa, &sp);
    let reached = [a2.child(), p3.child()].into_iter().flat_map(|c| cache::carts(&c.files).expect("the files emit").0);
    let mut out = vec![chain_file("ap-a0", &a0), chain_file("ap-p1", &p1), chain_file("ap-a2", &a2), chain_file("ap-p3", &p3)];
    out[0].3 = reached.collect::<std::collections::BTreeMap<_, _>>().into_values().map(|b| b.to_vec()).collect();
    out.iter_mut().for_each(|w| w.2 = key.family.artifacts.clone());
    out
}

/// A chain proof's file and index entry, its stream walked
/// ([`walked_positions`]); no artifact or CART file beside it.
fn chain_file<const K: usize, M: morps_snark::recursion::LevelMode>(name: &str, l: &morps_snark::recursion::setup::ChainProof<K, M>) -> Written {
    let art = l.art().artifact();
    let bytes = l.file().expect("the proof writes");
    let (public, after, dims) = (l.child().public.clone(), l.child().after(), (art.dims, art.query.rows as usize));
    let positions = walked_positions(&art.tape, &dims.0, Keyed::new(CHAIN_LABEL, &public), l.proof(), after, name);
    let entry = ProofEntry { name: name.into(), label: CHAIN_LABEL, public, hash: art.hash, dims, positions, after, bytes: bytes.len() };
    (entry, bytes, Vec::new(), Vec::new())
}

fn proof_files() {
    let (deployed, clear, ap) = (deployed_file(), clear_file(), family_files());
    let (family, clear_art, ap_arts) = (deployed.2.clone(), clear.2[0].clone(), ap[0].2.clone());
    write_dir(PROOFS, vec![deployed]);
    write_dir(CLEAR, vec![clear]);
    write_dir(FAMILY, ap);
    // The deployed level is role 1 of `{B, D}`; `P` is role 1 of `{A, P}`,
    // the cases of `A`, the two-group level, beside its group cases.
    write_admission::<morps_artifact::mode::Pads>(PROOFS, &family[1], morps_snark::testing::admission::family_group_cases(&family, 1));
    write_admission::<morps_artifact::mode::Clear>(CLEAR, &clear_art, Vec::new());
    write_admission::<morps_artifact::mode::Clear>(FAMILY, &ap_arts[0], morps_snark::testing::admission::family_group_cases(&ap_arts, 1));
}

/// **Admission's negative cases** of a directory's artifact
/// ([`morps_snark::testing::admission`]), each checked refused by Rust under
/// its rule, into `admission/`: one `.bytes` file a case and `cases.json`,
/// its name, rule and file, which `run_fixtures.py` holds Python's reader
/// to. A subdirectory, so the decider's directory holds no refused
/// artifact.
fn write_admission<M: morps_artifact::mode::PadMode>(dir: &str, art: &[u8], groups: Vec<morps_snark::testing::admission::FamilyCase>) {
    use morps_snark::testing::admission::{cases, refused_by_name};
    let out = format!("{dir}/admission");
    std::fs::create_dir_all(&out).expect("mkdir admission");
    let mut index = Vec::new();
    for (k, c) in cases::<M>(art).iter().enumerate() {
        refused_by_name::<M>(c).unwrap_or_else(|e| panic!("{dir}: {e}"));
        std::fs::write(format!("{out}/{k:02}.bytes"), &c.bytes).expect("write a case");
        index.push(format!("{{\"name\":\"{}\",\"rule\":\"{}\",\"file\":\"{k:02}.bytes\"}}", c.name, c.rule));
    }
    std::fs::write(format!("{out}/cases.json"), format!("{{\"cases\":[\n{}\n]}}\n", index.join(",\n"))).expect("write the cases");
    println!("{out}/cases.json: {} cases, each refused by Rust under its rule", index.len());
    write_family_admission(dir, art, groups);
}

/// **Family admission's negative cases** of a directory's artifact
/// ([`morps_snark::testing::admission::family_cases`]), each refused by a
/// Rust decider over the directory's CART files under its rule, into
/// `admission/families/`: per case a manifest and the artifacts handed in,
/// and `cases.json`, which `run_fixtures.py` holds Python's decider to.
fn write_family_admission(dir: &str, art: &[u8], groups: Vec<morps_snark::testing::admission::FamilyCase>) {
    let out = format!("{dir}/admission/families");
    std::fs::create_dir_all(&out).expect("mkdir families");
    let mut index = Vec::new();
    for (k, c) in morps_snark::testing::admission::family_cases(art).iter().chain(&groups).enumerate() {
        let store = morps_cart::store::MatrixStore::from_files(morps_decider::Dir::read(dir).expect("the directory reads").carts).expect("the store");
        let arts: Vec<&[u8]> = c.artifacts.iter().map(Vec::as_slice).collect();
        let got = morps_decider::Decider::new(store, morps_snark::recursion::leaf_table()).admit_family(&c.manifest, &arts).map(drop);
        assert_eq!(got.as_ref().err().and_then(morps_decider::Error::family_rule), Some(c.rule), "{dir}: {}: {got:?}", c.name);
        std::fs::write(format!("{out}/{k:02}.morpsf"), &c.manifest).expect("write a manifest");
        let files: Vec<String> = (0..c.artifacts.len()).map(|j| format!("\"{k:02}.{j}.morpsa\"")).collect();
        for (j, a) in c.artifacts.iter().enumerate() {
            std::fs::write(format!("{out}/{k:02}.{j}.morpsa"), a).expect("write an artifact");
        }
        index.push(format!("{{\"name\":\"{}\",\"rule\":\"{}\",\"manifest\":\"{k:02}.morpsf\",\"artifacts\":[{}]}}", c.name, c.rule, files.join(",")));
    }
    std::fs::write(format!("{out}/cases.json"), format!("{{\"cases\":[\n{}\n]}}\n", index.join(",\n"))).expect("write the cases");
    println!("{out}/cases.json: {} family cases, each refused by Rust under its rule", index.len());
}

/// One fixture directory: each proof's file, its artifact and the CART
/// files its tape names, then the directory read back and decided
/// ([`decide_dir`]), then the index, `proofs.json`.
fn write_dir(dir: &str, proved: Vec<Written>) {
    use morps_artifact::file::{PROOF_EXT, artifact_file_name};
    // A fresh directory: the store refuses a file indexed twice, and a
    // stale artifact would be admitted beside the new one.
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).expect("mkdir proofs");
    let mut entries = Vec::new();
    for (e, bytes, family, carts) in proved {
        std::fs::write(format!("{dir}/{}.{PROOF_EXT}", e.name), &bytes).expect("write the proof file");
        let hashes: Vec<[u8; 32]> = family.iter().map(|a| morps_core::artifact::hash(a)).collect();
        for (a, h) in family.iter().zip(&hashes) {
            std::fs::write(format!("{dir}/{}", artifact_file_name(h)), a).expect("write an artifact");
        }
        let manifest = morps_artifact::family::Manifest::new(hashes).expect("the family");
        std::fs::write(format!("{dir}/{}", morps_artifact::family::manifest_file_name(&manifest.key())), manifest.encode()).expect("write the manifest");
        let art = &family[manifest.role_of(&e.hash).expect("the proof's artifact is a role").0 as usize];
        // Each CART file under its digest: a file two levels share is
        // written once.
        for cart in &carts {
            std::fs::write(format!("{dir}/{}.cart", morps_field::hex::encode(&morps_cart::file_digest(cart))), cart).expect("write a CART file");
        }
        println!("{dir}/{}.{PROOF_EXT}: {} bytes (artifact {} bytes)", e.name, bytes.len(), art.len());
        entries.push(e);
    }
    decide_dir(dir, &entries);
    let body: Vec<String> = entries
        .iter()
        .map(|e| {
            let (r, n_rows) = &e.dims;
            let pos: Vec<String> = e.positions.iter().map(usize::to_string).collect();
            format!(
                "{{\"name\":\"{n}\",\"proof\":\"{n}.morpsp\",\"artifact\":\"{}\",\"label\":\"{}\",\"public\":\"{}\",\
                 \"hash\":\"{}\",\"opening\":{{\"n_rows\":{},\"log_domain\":{},\
                 \"n_queries\":{},\"grind_bits\":{},\"fold_grind_bits\":{}}},\"positions\":[{}],\"after\":{},\"bytes\":{}}}",
                morps_artifact::file::artifact_file_name(&e.hash),
                String::from_utf8_lossy(e.label),
                morps_field::hex::encode(&e.public),
                morps_field::hex::encode(&e.hash),
                n_rows,
                r.log_domain,
                r.n_queries,
                r.grind_bits,
                r.fold_grind_bits,
                pos.join(","),
                hex(e.after),
                e.bytes,
                n = e.name,
            )
        })
        .collect();
    let index = format!("{{\"proofs\":[\n{}\n]}}\n", body.join(",\n"));
    std::fs::write(format!("{dir}/proofs.json"), &index).expect("write the index");
    println!("{dir}/proofs.json: {} proofs", entries.len());
}
