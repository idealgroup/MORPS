//! **A row reads a network parameter** (`docs/network-parameters.md` §2.4,
//! §4.3, §4.5) through `morps` alone: a counter whose `Genesis` sets its
//! value to zero and whose `Add` opens child 0's value and adds `π₀`, read
//! as a 16-bit parameter. One key directory, keygen'd once a binary, proves
//! and decides it under two networks (`π₀ = 5`, `π₀ = 7`): each proof is
//! decided at its own network and refused at the other's, honest header or
//! rewritten, and every tamper of a proof or of a child file is refused at
//! both networks (the tamper harness, over the whole verdict); a step filled
//! under the other network, proved regardless, is refused by both; the prover's judgement of the parameter's row is the
//! rows evaluator's, honest and lying; a fill refuses a parameter wider than
//! its read; a directory keygen'd at another count of parameters is refused
//! by `Family::check`, the validating prover and the verifier.
//!
//! ```text
//! cargo test --profile check-release -p morps --features testing --test params
//! ```

use std::sync::OnceLock;

use expect_test::expect;
use morps::app::{Builder, Class, Cs, Field, Fill, Filled, PAYLOAD_BYTES, Preimage, Refused, Rows, Shape, Step, add, digest, word};
use morps::testing::{Forged, holds};
use morps::{Error, Family, Group, KeyDir, Pads, Params, Prover, ProverSeed, RoleId, Search, Setup, Verifier};

/// `h₀`: the new record; `h₁`: the old; `h₂`: the pool; `h₃`: the selector.
const CLASS: Class = Class { hashes: 4, lg_t: 2 };
const GENESIS: usize = 0;
const ADD: usize = 1;
/// The record's label and its one field.
const RECORD: u8 = 1;
const VALUE: Field = Field::new(0, 8);
/// The bits `Add` reads `π₀` at: it bounds `π₀ < 2^16`.
const WIDTH: usize = 16;

/// The value is zero.
fn genesis<C: Cs<Witness = u64>>(mut cs: C) -> C::Done {
    let c = &mut cs;
    let mut record = Preimage::record(c, RECORD);
    let zero = word(c, 0);
    record.set(c, VALUE, &zero);
    let state = record.finish(c);
    cs.output(&state)
}

/// The value is child 0's, the witness, plus `π₀`.
fn add_param<C: Cs<Witness = u64>>(mut cs: C) -> C::Done {
    let c = &mut cs;
    let mut new = Preimage::record(c, RECORD);
    let mut old = Preimage::record(c, RECORD);
    let v = old.input(c, VALUE, |w| w.to_le_bytes().to_vec());
    let opened = old.finish(c);
    c.rule("the child's state is the old record");
    c.child_is(0, &opened);
    c.rule("π₀ is read");
    let mut p = c.param(0, WIDTH);
    p.extend(word(c, 0).into_iter().take(64 - WIDTH));
    let sum = add(c, &v, &p);
    new.set(c, VALUE, &sum);
    let state = new.finish(c);
    cs.output(&state)
}

fn rows() -> Rows {
    let mut b = Builder::new(CLASS.hashes);
    assert_eq!(b.transition(|t| _ = genesis::<Shape<u64>>(Shape::new(t))), GENESIS);
    assert_eq!(b.transition(|t| _ = add_param::<Shape<u64>>(Shape::new(t))), ADD);
    b.build()
}

/// Transition `index` over the old value `old`, under `params`.
fn step(index: usize, old: u64, children: &[[u8; 32]], params: &[u64]) -> Result<Filled, Refused> {
    let fill = Fill::new(CLASS, &old, children, params, index);
    if index == GENESIS { genesis(fill) } else { add_param(fill) }
}

/// The state of value `v`.
fn state(v: u64) -> [u8; 32] {
    let mut p = [0u8; PAYLOAD_BYTES];
    p[..8].copy_from_slice(&v.to_le_bytes());
    digest(&p)
}

const LABEL: &[u8] = b"morps-params";
const A: RoleId = RoleId(0);
/// The two networks.
const NETS: [u64; 2] = [5, 7];
/// A proof file's network parameter bytes: the public item's after the
/// key's 32 (`docs/proof-format.md` §3.1).
const PARAMS_AT: std::ops::Range<usize> = 76..92;

fn seed(n: u64) -> ProverSeed {
    ProverSeed::pinned(0x9a7).child("params", n)
}

/// One network's prover and verifier, and its chain: `A₀` the genesis over
/// an empty slot, `A₁` adding `π₀` over `A₀`.
struct Net {
    prover: Prover<1, Pads>,
    verifier: Verifier,
    a0: Vec<u8>,
    add: Step,
    a1: Vec<u8>,
}

struct Fixture {
    keys: KeyDir,
    setup: Setup,
    nets: [Net; 2],
}

fn fixture() -> &'static Fixture {
    static F: OnceLock<Fixture> = OnceLock::new();
    F.get_or_init(|| {
        let t = std::time::Instant::now();
        let family = Family::new(LABEL).params(1).role::<1, Pads>(&[Group { role: A, arity: 1 }], Some(&rows()), Search::deployed());
        let keys: KeyDir = family.expect("A's group is of arity 1").keygen().expect("{A} keygens");
        eprintln!("keygen of {{A}} at one parameter: {:.1} s", t.elapsed().as_secs_f64());
        let setup = Setup::new(keys.clone(), LABEL).expect("the setup");
        let nets = NETS.map(|pi| {
            let params = Params::new([pi]);
            let prover: Prover<1, Pads> = setup.prover(A, &params).expect("A's prover");
            let verifier = Verifier::new(&keys.for_verifier(), LABEL, &params).expect("the verifier");
            let genesis = step(GENESIS, 0, &[], &[pi]).expect("a genesis").step;
            let a0 = prover.prove([None], &genesis, seed(pi)).expect("A₀");
            let add = step(ADD, 0, &[state(0)], &[pi]).expect("an add").step;
            assert_eq!(add.state, state(pi), "the add's value is π₀");
            prover.check([Some(&a0)], &add).expect("A₁'s step holds");
            let a1 = prover.prove([Some(&a0)], &add, seed(10 + pi)).expect("A₁");
            Net { prover, verifier, a0, add, a1 }
        });
        Fixture { keys, setup, nets }
    })
}

/// **The rows are stated without `π`**: a build is a function of the
/// transitions alone, its digest pinned; the reference evaluator holds a
/// step at the network it was filled under and refuses it at another, at a
/// parameter past the read's width, and with a bit of the read moved; a
/// fill refuses a parameter wider than its read, and one the step does not
/// hold; keygen refuses the rows in a family of no parameter.
#[test]
fn rows_read_a_parameter() {
    let r = rows();
    assert_eq!(r, rows(), "a build is a function of the transitions");
    assert!(r.header_alone());
    let hex: String = r.digest().iter().map(|b| format!("{b:02x}")).collect();
    let slots: Vec<usize> = (0..1 << r.shape().lg_t).map(|t| r.rows_of(t)).collect();
    expect!["RowsShape { lg_rows: 7, lg_t: 2, hashes: 4 } [10, 86, 1, 5] e16da170ac8ee6b627a892d16388d2519872c714dce066374578ceff7400d74a"]
        .assert_eq(&format!("{:?} {slots:?} {hex}", r.shape()));

    let children = [state(0)];
    let at5 = step(ADD, 0, &children, &[5]).expect("an add at 5").step;
    assert!(holds(&r, ADD, &at5, &children, &[5]));
    assert!(!holds(&r, ADD, &at5, &children, &[7]), "another network");
    assert!(!holds(&r, ADD, &at5, &children, &[5 + (1 << WIDTH)]), "a parameter past the read's bits");
    let mut lie = at5.clone();
    lie.payloads[2][0] ^= 1;
    assert!(!holds(&r, ADD, &lie, &children, &[5]), "a bit of the read moved");
    step(ADD, 0, &children, &[(1 << WIDTH) - 1]).expect("the widest parameter the read holds");
    assert_eq!(step(ADD, 0, &children, &[1 << WIDTH]).err(), Some(Refused { rule: "a parameter wider than its read" }));
    assert_eq!(step(ADD, 0, &children, &[]).err(), Some(Refused { rule: "a parameter the step does not hold" }));
    let none = Family::new(LABEL).role::<1, Pads>(&[Group { role: A, arity: 1 }], Some(&r), Search::deployed()).expect("a role");
    let refused = { none }.keygen().map(drop);
    assert!(
        matches!(&refused, Err(Error::Keygen { why, .. }) if why.contains("network parameter 0 of a public block of 0")),
        "rows reading a parameter its family has not: {refused:?}"
    );
}

/// **One key directory serves two networks** (`docs/network-parameters.md`
/// §4.5): each network's proofs are decided at its own verifier, and at the
/// other's are refused, by the header ([`Error::Header`]) and with the
/// header rewritten to it by the run ([`Error::Rejected`]); both provers
/// and verifiers hold one key; parameters of another count are refused.
#[test]
fn one_key_serves_two_networks() {
    let f = fixture();
    let key = f.setup.key();
    for (i, net) in f.nets.iter().enumerate() {
        let other = &f.nets[1 - i];
        assert_eq!((net.prover.key(), net.verifier.key()), (key, key), "one key");
        assert_eq!(net.verifier.params(), &Params::new([NETS[i]]));
        for (name, file, st) in [("A₀", &net.a0, state(0)), ("A₁", &net.a1, net.add.state)] {
            assert_eq!(net.verifier.verify(file, A, &st), Ok(()), "{name} at its own network");
            assert!(matches!(other.verifier.verify(file, A, &st), Err(Error::Header(_))), "{name} at the other network");
            assert_eq!(&file[PARAMS_AT], &u128::from(NETS[i]).to_le_bytes(), "{name}'s header names its network");
            let mut rewritten = file.clone();
            rewritten[PARAMS_AT].copy_from_slice(&u128::from(NETS[1 - i]).to_le_bytes());
            assert!(matches!(other.verifier.verify(&rewritten, A, &st), Err(Error::Rejected { .. })), "{name} rewritten to the other network");
        }
    }
    assert!(matches!(f.setup.prover::<1, Pads>(A, &Params::default()), Err(Error::Key(_))), "a prover of no parameter");
    assert!(matches!(f.setup.prover::<1, Pads>(A, &Params::new([5, 7])), Err(Error::Key(_))), "a prover of two");
    assert!(matches!(f.setup.verifier(&Params::default()), Err(Error::Key(_))), "a verifier of no parameter");
}

/// **The prover judges the parameter's row as the rows do** (`AGENTS.md`
/// §8): `check`, on `R`'s rows as the key holds them, accepts exactly the
/// steps the rows evaluator holds, honest and lying, at its own network:
/// the honest add, one filled under the other network, one with a bit of
/// the read moved, and one at a network past the read's width; a child of
/// the other network is refused by its slot.
#[test]
fn the_prover_judges_the_parameter_row_as_the_rows_do() {
    let f = fixture();
    let r = rows();
    let wide = Params::new([NETS[0] + (1 << WIDTH)]);
    let wide_prover: Prover<1, Pads> = f.setup.prover(A, &wide).expect("a prover past the read's width");
    let mut moved = f.nets[0].add.clone();
    moved.payloads[2][0] ^= 1;
    let cases = [
        ("the honest add", &f.nets[0], &f.nets[0].add, NETS[0], true),
        ("an add of the other network", &f.nets[0], &f.nets[1].add, NETS[0], false),
        ("a bit of the read moved", &f.nets[0], &moved, NETS[0], false),
    ];
    for (what, net, s, pi, ok) in cases {
        let checked = net.prover.check([Some(&net.a0)], s);
        assert_eq!(holds(&r, ADD, s, &[state(0)], &[pi]), ok, "{what}: the rows");
        assert_eq!(checked.is_ok(), ok, "{what}: the prover, {checked:?}");
        if !ok {
            assert!(matches!(checked, Err(Error::Step(_))), "{what}: {checked:?}");
        }
    }
    assert!(!holds(&r, ADD, &f.nets[0].add, &[state(0)], wide.words()), "past the read's width: the rows");
    let wide_a0 = wide_prover.prove([None], &step(GENESIS, 0, &[], &[0]).expect("a genesis").step, seed(30)).expect("A₀ past the width");
    assert!(matches!(wide_prover.check([Some(&wide_a0)], &f.nets[0].add), Err(Error::Step(_))), "past the read's width: the prover");
    let foreign = f.nets[0].prover.check([Some(&f.nets[1].a0)], &f.nets[0].add);
    assert!(matches!(foreign, Err(Error::Child { slot: 0, .. })), "a child of the other network: {foreign:?}");
}

/// **A step of another network, proved regardless, is refused**
/// (`docs/network-parameters.md` §4.5): `π₀ = 5`'s prover proves `π₀ = 7`'s
/// add over its own `A₀`, its check skipped ([`Prover::forge`]); its own
/// verifier rejects it, the parameter's row failing, and the other's
/// refuses its header.
#[test]
fn a_step_of_another_network_is_refused() {
    let f = fixture();
    let (net, other) = (&f.nets[0], &f.nets[1]);
    let forged = net.prover.forge([Forged::File(&net.a0)], &other.add, seed(40)).expect("proved regardless");
    assert!(matches!(net.verifier.verify(&forged, A, &other.add.state), Err(Error::Rejected { .. })), "at its prover's network");
    assert!(matches!(other.verifier.verify(&forged, A, &other.add.state), Err(Error::Header(_))), "at the step's network");
    let honest = net.prover.forge([Forged::File(&net.a0)], &net.add, seed(41)).expect("the honest step");
    assert_eq!(net.verifier.verify(&honest, A, &net.add.state), Ok(()), "the same path over its own network's step");
}

/// `A`'s file shape, read off the key directory's artifact.
fn file_shape(keys: &KeyDir) -> morps_artifact::file::FileShape {
    let files = morps_snark::recursion::cache::Files::decode(&keys.encode()).expect("the directory decodes");
    let view = morps_snark::recursion::cache::family_view(&files).expect("the family");
    let art = morps_artifact::artifact::Artifact::<Pads>::decode(view.artifacts[A.0 as usize]).expect("A decodes");
    art.file_shape().expect("A's file shape")
}

/// **Every tamper of a proof is refused at both networks**
/// (`AGENTS.md` §8, `docs/network-parameters.md` §4.5): `π₀ = 5`'s `A₁`
/// swept by the tamper harness, each mutation judged by both networks'
/// verifiers, its verdict accepted when either accepts. So a mutation that
/// one network's verifier takes is a finding, whether it is `π₀ = 5`'s own
/// or `π₀ = 7`'s, which refuses the honest file by its header
/// ([`one_key_serves_two_networks`] names that refusal and the rewritten
/// header's). Sampled over the whole file, then every byte of the header's
/// parameter.
#[test]
fn a_tampered_proof_is_refused_at_both_networks() {
    use morps_core::testing::tamper::{Cells, Plan, sweep};
    use morps_pcs::testing::tamper::{Judge, file_sweep, schedule_locator};
    let f = fixture();
    let shape = file_shape(&f.keys);
    let (net, st) = (&f.nets[0], f.nets[0].add.state);
    let either = |b: &[u8]| f.nets[0].verifier.verify(b, A, &st).or_else(|_| f.nets[1].verifier.verify(b, A, &st));
    let loc = schedule_locator(&shape);
    file_sweep("A₁ at π₀ = 5, judged at both networks", &net.a1, &shape, &loc, Plan::Sample { random: 4, seed: 0x9a70 }, Judge::Verifier, either)
        .assert_sound();
    let mut header = Cells::new();
    for at in PARAMS_AT {
        header.push("header", "network parameter", at, 1);
    }
    sweep("A₁'s network parameter, judged at both networks", &net.a1, &header, Plan::Full, either).assert_sound();
}

/// **Every tamper of a child file of the other network is refused**
/// (`AGENTS.md` §8, `docs/network-parameters.md` §4.5): `π₀ = 7`'s `A₀`
/// swept as a child file, each mutation handed to both networks' provers
/// (in a dishonest scope, as over a false child) and the parent each makes
/// decided by its own network's verifier, the verdict accepted when either
/// network's parent is. The honest file is `π₀ = 7`'s child and `π₀ = 5`'s
/// prover refuses it by its slot
/// ([`the_prover_judges_the_parameter_row_as_the_rows_do`]); no mutation
/// makes either take it.
#[test]
fn a_tampered_child_of_another_network_is_refused() {
    use morps_core::testing::tamper::Plan;
    use morps_pcs::testing::tamper::{Judge, file_sweep, schedule_locator};
    let f = fixture();
    let shape = file_shape(&f.keys);
    let parent = |net: &Net, child: &[u8]| -> Result<(), Error> {
        let proof = morps_core::honesty::dishonest(|| net.prover.prove([Some(child)], &net.add, seed(50)))?;
        net.verifier.verify(&proof, A, &net.add.state)
    };
    let either = |b: &[u8]| parent(&f.nets[1], b).or_else(|_| parent(&f.nets[0], b));
    let loc = schedule_locator(&shape);
    file_sweep("π₀ = 7's A₀ through a parent at both networks", &f.nets[1].a0, &shape, &loc, Plan::Sample { random: 2, seed: 0x9a71 }, Judge::Parent, either)
        .assert_sound();
}

/// **A directory of another count of network parameters is refused by its
/// checks** (`docs/network-parameters.md` §4.3): a role of no application
/// keygen'd at zero parameters and at one, each directory checked by the
/// other count's family ([`Family::check`]), and loaded by its validating
/// prover and its verifier at that count.
#[test]
fn a_directory_of_another_parameter_count_is_refused() {
    let family = |n| Family::new(LABEL).params(n).role::<1, Pads>(&[Group { role: A, arity: 1 }], None, Search::deployed()).expect("a role");
    let dirs = [0, 1].map(|n| family(n).keygen().expect("keygen"));
    for (n, own, other) in [(0, &dirs[0], &dirs[1]), (1, &dirs[1], &dirs[0])] {
        let params = Params::new(vec![5; n]);
        assert_eq!(family(n).check(own), Ok(true), "{n} parameters: its own directory");
        let refused = family(n).check(other);
        assert!(matches!(&refused, Err(Error::Key(s)) if s.contains("network parameters")), "{n} parameters: the other directory, {refused:?}");
        let prover = Prover::<1, Pads>::checked(other, A, LABEL, &params).map(drop);
        assert!(matches!(&prover, Err(Error::Key(s)) if s.contains("parameter bytes")), "{n} parameters: its prover, {prover:?}");
        let verifier = Verifier::new(&other.for_verifier(), LABEL, &params).map(drop);
        assert!(matches!(&verifier, Err(Error::Key(s)) if s.contains("network parameters")), "{n} parameters: its verifier, {verifier:?}");
    }
}
