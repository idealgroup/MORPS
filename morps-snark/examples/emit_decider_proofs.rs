//! **Proofs for the two-decider agreement** (`python/README.md`):
//! per shape, an honest `MORPSP01` proof and the proofs a sampled
//! wire sweep of `morps_core::testing::tamper` mutated it into, and at the
//! deployed and clear levels the sampled dishonest-prover sweep, each with the
//! Rust decider's verdict and the kind of its refusal; and, with
//! `--decide <dir> <files>`, the Rust decider's verdicts on a directory's
//! proofs under the artifact and CART files of `<files>`.
//!
//!     cargo run --release -p morps-snark --example emit_fixtures
//!     cargo run --release -p morps-snark --example emit_decider_proofs
//!
//! Writes `python/fixtures/decider/<shape>/`: `index.tsv` (the first line
//! `label\t<hex>\tstate\t<KeyOnly|Is|Any>\t<hex>\tafter\t<hex>`, then
//! `<file>\t<group>\t<verdict>\t<kind>` per proof, the group `honest`,
//! `wire`, `lie` or `fold-lie`), `honest.morpsp`, `t<NNNN>.morpsp`,
//! `artifact.key`, and the artifact and CART files.
//! `python3 -m morpsa.agree` decides the same files; the gate compares.
//!
//! The deployed level, the clear level and the family `{A, P}`'s four
//! chain proofs are read back from `emit_fixtures`' directories; `S` and `S₂` are proved here, from
//! keygen's cache, each over the chain's first proof.

#![allow(clippy::disallowed_methods, reason = "a test/example/bench crate")]

use std::cell::RefCell;
use std::path::{Path, PathBuf};

use morps_artifact::artifact::Artifact;
use morps_artifact::file::{Header, ProofFile};
use morps_artifact::mode::{Clear, PadMode, Pads};
use morps_cart::store::MatrixStore;
use morps_core::channel::Cap;
use morps_core::channel::{Message, Prover, Tag, public_item};
use morps_core::testing::tamper::{Plan, lie, lie_sweep, record};
use morps_core::transcript::Keyed;
use morps_core::{F128, VerifyError};
use morps_decider::{Decider, Dir, Error, Expected, State};
use morps_field::hex::encode as hex;
use morps_hash::prg::ProverSeed;
use morps_pcs::msg::PowNonce;
use morps_pcs::testing::tamper::{Judge, file_sweep, schedule_locator};
use morps_snark::recursion::cache;
use morps_snark::recursion::consumer::ScWitness;
use morps_snark::recursion::fixtures::{deployed_case, deployed_workload_keyed};
use morps_snark::recursion::proof::{ProofWitness, prove_proof};
use morps_snark::recursion::setup::{ProverSetup, with_proof_parts};
use morps_snark::testing::on_disk::{Inputs, LABEL as CLEAR_LABEL, SEED as CLEAR_SEED, WorldProof, world};

const FIXTURES: &str = "python/fixtures";
const LABEL_CHAIN: &[u8] = b"morps-chain";
const LABEL_DEPLOYED: &[u8] = b"morps-deployed";

fn unhex(s: &str) -> Vec<u8> {
    morps_field::hex::decode(s).expect("hex")
}

fn state_of(kind: &str, value: &str) -> State {
    match kind {
        "KeyOnly" => State::KeyOnly,
        "Is" => State::Is(unhex(value).try_into().expect("a 32-byte state")),
        "Any" => State::Any,
        _ => panic!("no state {kind}"),
    }
}

fn decider_of(dir: &Path) -> Decider {
    let mut files = Dir::read(dir).expect("the directory reads");
    let store = MatrixStore::from_files(std::mem::take(&mut files.carts)).expect("the CART files index");
    let mut decider = Decider::new(store, morps_snark::recursion::leaf_table());
    decider.admit_dir(&files).expect("the families admit");
    decider
}

/// **The kind of a refusal**, the part of it a second decider can match
/// (`morpsa.agree`'s mapping): which layer said no, and a tape's check by the
/// sub-protocol it names.
fn kind(e: &Error) -> String {
    match e {
        Error::File(_) => "file".into(),
        Error::UnknownArtifact(_) => "unknown-artifact".into(),
        Error::Key { .. } => "key".into(),
        Error::NotInFamily(_) => "not-in-family".into(),
        Error::Role { .. } => "role".into(),
        Error::Label { .. } => "label".into(),
        Error::State { .. } => "state".into(),
        Error::Verify(VerifyError::Reject { at, .. }) => format!("reject:{at}"),
        Error::Verify(VerifyError::Stream(_)) => "stream".into(),
        Error::Verify(VerifyError::Setup(s)) => format!("setup:{s}"),
        other => format!("setup:{other}"),
    }
}

/// One proof judged: `(file, group, verdict, kind)`.
type Row = (String, &'static str, &'static str, String);

/// One shape's directory being written.
struct Run {
    name: String,
    out: PathBuf,
    decider: Decider,
    label: Vec<u8>,
    state: (&'static str, String),
    /// The artifact's hash, which the proof's header names.
    key: [u8; 32],
    /// Its family's key, which the proof is keyed with.
    family: [u8; 32],
    /// The artifact's role in its family.
    role: morps_decider::RoleId,
    honest: Vec<u8>,
    after: F128,
    rows: RefCell<Vec<Row>>,
    next: RefCell<usize>,
}

impl Run {
    /// The directory, the artifact and CART files of `source`, the honest
    /// proof decided.
    fn open(name: &str, source: &[PathBuf], bytes: &[u8], label: &[u8], state: (&'static str, String)) -> Self {
        let out = PathBuf::from(FIXTURES).join("decider").join(name);
        std::fs::remove_dir_all(&out).ok();
        std::fs::create_dir_all(&out).expect("mkdir");
        let key = Header::artifact_of(bytes).expect("the file names its artifact");
        for s in source {
            let base = s.file_name().expect("a file name").to_string_lossy().into_owned();
            if base.ends_with(".morpsa") || base.ends_with(".cart") || base.ends_with(".morpsf") {
                std::fs::copy(s, out.join(&base)).expect("copy");
            }
        }
        std::fs::write(out.join("artifact.key"), hex(&key)).expect("write");
        let decider = decider_of(&out);
        let family: [u8; 32] = bytes[44..76].try_into().expect("the header's key");
        let role = decider.family(&family).expect("its family is admitted").role_of(&key).expect("a role of it");
        let expect = Expected { label, params: &[], state: state_of(state.0, &state.1), role };
        let mut honest = decider.decide(bytes, expect).unwrap_or_else(|e| panic!("{name}: the honest proof is refused: {e}"));
        std::fs::write(out.join("honest.morpsp"), bytes).expect("write");
        let after = honest.sponge.challenge();
        let rows = vec![("honest.morpsp".to_string(), "honest", "accept", String::new())];
        Self {
            name: name.into(),
            out,
            decider,
            label: label.to_vec(),
            state,
            key,
            family,
            role,
            honest: bytes.to_vec(),
            after,
            rows: RefCell::new(rows),
            next: RefCell::new(1),
        }
    }

    fn expect(&self) -> Expected<'_> {
        Expected { label: &self.label, params: &[], state: state_of(self.state.0, &self.state.1), role: self.role }
    }

    /// Decide `bytes` as a proof of `group`, keeping the file and the verdict.
    fn judge(&self, bytes: &[u8], group: &'static str) -> Result<(), String> {
        let n = *self.next.borrow();
        *self.next.borrow_mut() += 1;
        let file = format!("t{n:04}.morpsp");
        std::fs::write(self.out.join(&file), bytes).expect("write");
        self.rows.borrow_mut().push((file, group, "panic", String::new()));
        let r = self.decider.decide(bytes, self.expect());
        let at = self.rows.borrow().len() - 1;
        let (verdict, k) = match &r {
            Ok(_) => ("accept", String::new()),
            Err(e) => ("reject", kind(e)),
        };
        let mut rows = self.rows.borrow_mut();
        rows[at].2 = verdict;
        rows[at].3 = k;
        r.map(drop).map_err(|e| e.to_string())
    }

    /// The sampled wire sweep of the honest proof; the sweep's own honest run
    /// is its first call, and its row dropped.
    fn wire(&self, plan: Plan) {
        let at = self.rows.borrow().len();
        let decide = |b: &[u8]| self.judge(b, "wire");
        let name = &self.name;
        let shape = self.decider.admitted(&self.key).expect("the artifact is admitted").content().file_shape().expect("the file's shape");
        let cov = file_sweep(name, &self.honest, &shape, &schedule_locator(&shape), plan, Judge::Verifier, decide);
        cov.assert_sound();
        self.drop_sweeps_honest_run(at);
        println!("{name}: {} wire tampers", cov.tried());
    }

    /// The sweep's first verify is of the honest bytes.
    fn drop_sweeps_honest_run(&self, at: usize) {
        let (file, ..) = self.rows.borrow_mut().remove(at);
        std::fs::remove_file(self.out.join(file)).expect("remove");
    }

    /// The sampled dishonest-prover sweep over `prove`.
    fn lies<A: PadMode>(&self, art: &Artifact<A>, plan: Plan, prove: impl Fn() -> ProofFile) {
        let at = self.rows.borrow().len();
        let write = self.writer(art);
        let verify = |f: &ProofFile| match write(f) {
            Some(b) => self.judge(&b, "lie"),
            None => Err("a proof with no byte form".to_string()),
        };
        // The nonce is the prover's at a low grind; one cap entry is caught
        // only when a query lands under it.
        let free = [PowNonce::TAG, Cap::TAG];
        let cov = lie_sweep(&self.name, plan, &free, prove, verify);
        cov.assert_sound();
        self.drop_sweeps_honest_run(at);
        println!("{}: {} lies", self.name, cov.tried());
    }

    /// One lie in the query-padding block of `ū`, element `q_start`: the
    /// cube the row half reads does not hold it, so only the columns' fold
    /// against `Enc(ū)` can refuse it.
    fn fold_lie<A: PadMode>(&self, art: &Artifact<A>, q_start: usize, prove: impl Fn() -> ProofFile) {
        let (_, rec) = record(&prove);
        let ubar: Vec<usize> = rec.sent.iter().enumerate().filter(|(_, s)| s.tag == Tag::UBar as u8).map(|(k, _)| k).collect();
        let k = ubar[q_start / 8];
        let (file, _) = lie(k, q_start % 8, F128::from_u128(0x5A5A_0001), &prove);
        let bytes = self.writer(art)(&file).expect("the lie writes");
        let r = self.judge(&bytes, "fold-lie");
        assert!(r.is_err(), "{}: a lie in the query padding of ū was accepted", self.name);
    }

    fn writer<'s, A: PadMode>(&'s self, art: &'s Artifact<A>) -> impl Fn(&ProofFile) -> Option<Vec<u8>> + 's {
        let shape = art.file_shape().expect("the file's shape");
        let public = self.honest[44..44 + u32::from_le_bytes(self.honest[40..44].try_into().expect("four bytes")) as usize].to_vec();
        let header = Header { artifact: self.key, public, label: self.label.clone() };
        move |f: &ProofFile| f.write(&header, &shape).ok()
    }

    fn close(self) {
        let mut s = format!("label\t{}\tstate\t{}\t{}\tafter\t{:032x}\n", hex(&self.label), self.state.0, self.state.1, self.after.to_u128());
        let rows = self.rows.into_inner();
        for (file, group, verdict, k) in &rows {
            s.push_str(&format!("{file}\t{group}\t{verdict}\t{k}\n"));
        }
        std::fs::write(self.out.join("index.tsv"), s).expect("write");
        println!("{}: {} proofs written, {} accepted", self.name, rows.len(), rows.iter().filter(|r| r.2 == "accept").count());
    }
}

fn paths(dir: &str) -> Vec<PathBuf> {
    std::fs::read_dir(dir).expect("the directory reads").map(|e| e.expect("an entry").path()).collect()
}

fn fixture_bytes(dir: &str, file: &str) -> Vec<u8> {
    std::fs::read(format!("{FIXTURES}/{dir}/{file}.morpsp")).expect("emit_fixtures wrote it")
}

fn artifact_of<M: PadMode>(run: &Run) -> Artifact<M> {
    Artifact::<M>::decode(&std::fs::read(run.out.join(format!("{}.morpsa", hex(&run.key)))).expect("the artifact")).expect("decodes")
}

/// The deployed level: the wire sweep, then the prover re-run for the lie
/// sweep and the lie the fold alone refuses.
fn deployed(name: &str, wire: Plan, lies: Plan) {
    let bytes = fixture_bytes("proofs", "deployed-w128");
    let run = Run::open(name, &paths(&format!("{FIXTURES}/proofs")), &bytes, LABEL_DEPLOYED, ("Any", String::new()));
    run.wire(wire);
    let w = deployed_workload_keyed(&run.family);
    let c = deployed_case(&w);
    let key = w.public();
    let art = artifact_of::<Pads>(&run);
    with_proof_parts(&w, &c, |pt| {
        let d = &pt.d;
        let shape = d.derived::<Pads>(&c.pcs).map(|d| d.shape).expect("the level lays out");
        let witness =
            ProofWitness { inputs: &c.inputs, dense: &c.dense, aux: &c.aux, sc: &[ScWitness { widths: &w.children[0].plan.widths, z: w.children[0].z() }] };
        let prove = || {
            let mut p = Prover::keyed(Keyed::new(LABEL_DEPLOYED, &key), morps_core::sym::Plain);
            prove_proof::<Pads>(&c.pcs, d, &shape, pt.fold, &witness, ProverSeed::pinned(1), &mut p).expect("the deployed proof proves").1
        };
        assert_eq!(run.writer(&art)(&prove()).expect("writes"), run.honest, "{name}: the prover is not the fixture's");
        run.lies(&art, lies, prove);
        run.fold_lie(&art, c.pcs.layout().q_block_start(), prove);
    });
    run.close();
}

/// The clear level: the wire sweep and the lie sweep (no query padding).
fn clear(wire: Plan, lies: Plan) {
    let bytes = fixture_bytes("clear", "clear");
    let run = Run::open("Clear", &paths(&format!("{FIXTURES}/clear")), &bytes, CLEAR_LABEL, ("KeyOnly", String::new()));
    run.wire(wire);
    let w = world(CLEAR_SEED);
    let lv = WorldProof::<Clear>::new(&w);
    let inputs = Inputs::of(&w, 2);
    let art = artifact_of::<Clear>(&run);
    let prove = || lv.prove(&w, &inputs, &run.family).1;
    assert_eq!(run.writer(&art)(&prove()).expect("writes"), run.honest, "Clear: the prover is not the fixture's");
    run.lies(&art, lies, prove);
    run.close();
}

/// `S` (`K = 1`) or `S₂` (`K = 2`): the artifact from keygen's cache, the
/// first proof over fillers and the proof over it, written as a
/// file.
fn from_chain<const K: usize>(name: &str, plan: Plan) {
    let (found, outcome) = cache::keygen::<K, Pads>(LABEL_CHAIN, Default::default());
    println!("{name}: keygen {outcome}");
    let setup = ProverSetup::<K>::from_key(&found, LABEL_CHAIN).expect("the setup");
    eprintln!("S (K = {K}): setup built; {}", setup.security().expect("S's security"));
    let key = found.art.hash;
    let carts = cache::kept(&found);
    let tmp = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/agreement").join(name);
    std::fs::remove_dir_all(&tmp).ok();
    cache::write(&tmp, &carts).expect("write the entry");
    let firsts = setup.firsts("chain.first");
    let children: [morps_snark::recursion::honest::Child; K] = std::array::from_fn(|i| firsts[i].child().clone());
    let proof = setup.prove(children, &Default::default(), ProverSeed::pinned(0xA61));
    let public = public_item(&setup.key(), &[], &proof.state());
    let art = proof.art().artifact();
    let header = Header { artifact: key, public: public.to_vec(), label: LABEL_CHAIN.to_vec() };
    let bytes = proof.proof().write(&header, &art.file_shape().expect("the shape")).expect("the proof writes");
    let source: Vec<PathBuf> = std::fs::read_dir(&tmp).expect("the entry").map(|e| e.expect("an entry").path()).collect();
    let run = Run::open(name, &source, &bytes, LABEL_CHAIN, ("Is", hex(&proof.state())));
    run.wire(plan);
    run.close();
}

/// The counter application (`morps_snark::recursion::app::counter`):
/// keygen, a genesis and an increment, the increment written as a file.
fn from_counter(plan: Plan) {
    use morps_snark::recursion::app::counter;
    let app = counter::rows();
    let (found, outcome) = cache::keygen::<1, Pads>(LABEL_CHAIN, app);
    println!("Counter: keygen {outcome}");
    let setup = ProverSetup::<1>::from_key(&found, LABEL_CHAIN).expect("the setup");
    let key = found.art.hash;
    let tmp = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/agreement").join("Counter");
    std::fs::remove_dir_all(&tmp).ok();
    cache::write(&tmp, &cache::kept(&found)).expect("write the entry");
    let first = setup.first(&counter::step(counter::GENESIS, 0), ProverSeed::pinned(0xA62));
    let proof = setup.prove([first.child().clone()], &counter::step(counter::INCREMENT, 0), ProverSeed::pinned(0xA63));
    let header = Header { artifact: key, public: public_item(&setup.key(), &[], &proof.state()).to_vec(), label: LABEL_CHAIN.to_vec() };
    let bytes = proof.proof().write(&header, &proof.art().artifact().file_shape().expect("the shape")).expect("the proof writes");
    let source: Vec<PathBuf> = std::fs::read_dir(&tmp).expect("the entry").map(|e| e.expect("an entry").path()).collect();
    let run = Run::open("Counter", &source, &bytes, LABEL_CHAIN, ("Is", hex(&proof.state())));
    run.wire(plan);
    run.close();
}

/// The family `{A, P}`'s chain proof `file` (`emit_fixtures`' `family/`),
/// at the state its header states: the wire sweep under the family's files.
fn from_family(name: &str, file: &str, plan: Plan) {
    let bytes = fixture_bytes("family", file);
    let state = hex(&bytes[76..108]);
    let run = Run::open(name, &paths(&format!("{FIXTURES}/family")), &bytes, LABEL_CHAIN, ("Is", state));
    run.wire(plan);
    run.close();
}

fn sample(random: usize, seed: u64) -> Plan {
    Plan::Sample { random, seed }
}

/// `--decide <dir> <files>`: the Rust verdicts on `dir`'s proofs, under
/// `files`' artifact and CART files.
fn decide_verdicts(dir: &str, files: &str) {
    let index = std::fs::read_to_string(Path::new(dir).join("index.tsv")).expect("index.tsv");
    let mut lines = index.lines();
    let head: Vec<&str> = lines.next().expect("the header line").split('\t').collect();
    let label = unhex(head[1]);
    let decider = decider_of(Path::new(files));
    // The role the honest proof's header names in its family.
    let honest = std::fs::read(Path::new(dir).join("honest.morpsp")).expect("the honest proof");
    let family: [u8; 32] = honest[44..76].try_into().expect("the header's key");
    let hash = Header::artifact_of(&honest).expect("the header's artifact");
    let role = decider.family(&family).expect("its family is admitted").role_of(&hash).expect("a role of it");
    let expect = Expected { label: &label, params: &[], state: state_of(head[3], head[4]), role };
    for line in lines {
        let file = line.split('\t').next().expect("a file");
        let bytes = std::fs::read(Path::new(dir).join(file)).expect("a proof");
        match decider.decide(&bytes, expect) {
            Ok(_) => println!("{file}\taccept\t"),
            Err(e) => println!("{file}\treject\t{}", kind(&e)),
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let [flag, dir, files] = args.as_slice()
        && flag == "--decide"
    {
        decide_verdicts(dir, files);
        return;
    }
    // The wire: each kind of cell's first and last and two seeded others.
    // The lies: each kind's first and last message.
    deployed("Deployed128", sample(2, 0xD128), sample(0, 0xD1280));
    clear(sample(2, 0xC1EA), sample(0, 0xC1EB));
    from_chain::<1>("S", sample(2, 0x5A));
    from_chain::<2>("S2", sample(2, 0x5A2));
    from_counter(sample(2, 0xA99));
    for (name, file, seed) in [("AP-A0", "ap-a0", 0xA90), ("AP-P1", "ap-p1", 0xA91), ("AP-A2", "ap-a2", 0xA92), ("AP-P3", "ap-p3", 0xA93)] {
        from_family(name, file, sample(2, seed));
    }
}
