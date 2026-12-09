//! **An application through `morps::app` alone** (`docs/public-api.md`
//! §2.2): a balance whose `Open` reads no child and whose `Spend`
//! opens child 0's state as the old balance's record, compares the amount
//! with it on pool bits and hashes the rest. Its rows' digest is pinned, and
//! honest and lying steps are held against the rows evaluator. Then its
//! family `{A, P}` through `morps` alone (§2.3, §2.4): `A` clear, arity 2
//! over `(A, 1)` and `(P, 1)`, proving the balance; `P` padded, arity 1
//! over `(A, 1)`, with no application; keygen'd once a binary; a chain
//! proved by role and decided (§2.5, §2.6), lies refused by `check`, and
//! forged proofs by the verifier (§2.9). No other MORPS crate is named
//! here.
//!
//! ```text
//! cargo test --profile check-release -p morps --features testing --test app
//! ```

use std::sync::OnceLock;
use std::time::Instant;

use expect_test::expect;
use morps::app::{B, Builder, Class, Cs, Field, Fill, Filled, Out, PAYLOAD_BYTES, Preimage, Refused, Rows, Shape, Step, Usage, digest, le, le_bits, sub};
use morps::testing::{Forged, fill_selector, holds};
use morps::{Clear, Error, Family, Group, KeyDir, Pads, Params, Prover, ProverSeed, RoleId, Search, Setup, Verifier};

/// `h₀`: the new record; `h₁`: the old; `h₂`: the pool; `h₃`: the selector.
const CLASS: Class = Class { hashes: 4, lg_t: 2 };
const OPEN: usize = 0;
const SPEND: usize = 1;
/// The record's label and its one field.
const RECORD: u8 = 1;
const BALANCE: Field = Field::new(0, 8);
/// The balance, then the amount spent.
type W = (u64, u64);

/// The state is the record of the witness's balance.
fn open<C: Cs<Witness = W>>(mut cs: C) -> C::Done {
    let c = &mut cs;
    let mut record = Preimage::record(c, RECORD);
    record.input(c, BALANCE, |w| w.0.to_le_bytes().to_vec());
    let state = record.finish(c);
    cs.output(&state)
}

/// The state is the record of child 0's balance less an amount at most it.
fn spend<C: Cs<Witness = W>>(mut cs: C) -> C::Done {
    let c = &mut cs;
    let mut new = Preimage::record(c, RECORD);
    let mut old = Preimage::record(c, RECORD);
    let balance = old.input(c, BALANCE, |w| w.0.to_le_bytes().to_vec());
    let opened: Out<B<C>> = old.finish(c);
    c.rule("the child's state is the old record");
    c.child_is(0, &opened);
    let amount = c.free(64, |w| le_bits(w.1, 64));
    c.rule("the amount is at most the balance");
    le(c, &amount, &balance);
    let left = sub(c, &balance, &amount);
    new.set(c, BALANCE, &left);
    let state = new.finish(c);
    cs.output(&state)
}

fn rows() -> Rows {
    let mut b = Builder::new(CLASS.hashes);
    assert_eq!(b.transition(|t| _ = open::<Shape<W>>(Shape::new(t))), OPEN);
    assert_eq!(b.transition(|t| _ = spend::<Shape<W>>(Shape::new(t))), SPEND);
    b.build()
}

/// The family's label.
const LABEL: &[u8] = b"morps-app";
/// The balance's role, and the role over it.
const A: RoleId = RoleId(0);
const P: RoleId = RoleId(1);

/// **`{A, P}` under `label`**, `A` proving `rows`.
fn family(label: &[u8], rows: &Rows) -> Family {
    let (a, p) = (Group { role: A, arity: 1 }, Group { role: P, arity: 1 });
    let f = Family::new(label).role::<2, Clear>(&[a, p], Some(rows), Search::deployed()).expect("A's groups are of arity 2");
    f.role::<1, Pads>(&[a], None, Search::deployed()).expect("P's group is of arity 1")
}

/// The family's key directory, keygen'd once a binary.
fn keys() -> &'static KeyDir {
    static KEYS: OnceLock<KeyDir> = OnceLock::new();
    KEYS.get_or_init(|| {
        let t = Instant::now();
        let keys = family(LABEL, &rows()).keygen().expect("{A, P} keygens");
        eprintln!("keygen of {{A, P}}: {:.1} s, {} B", t.elapsed().as_secs_f64(), keys.encode().len());
        keys
    })
}

fn step(index: usize, w: &W, children: &[[u8; 32]]) -> Result<Filled, Refused> {
    let fill = Fill::new(CLASS, w, children, &[], index);
    if index == OPEN { open(fill) } else { spend(fill) }
}

/// The state of balance `v`.
fn state(v: u64) -> [u8; 32] {
    let mut p = [0u8; PAYLOAD_BYTES];
    p[..8].copy_from_slice(&v.to_le_bytes());
    digest(&p)
}

/// **The rows are stable**: their shape, each slot's rows and their digest
/// pinned; two builds equal.
#[test]
fn an_application_is_defined_through_morps_app() {
    let r = rows();
    assert_eq!(r, rows(), "a build is a function of the transitions");
    assert!(r.header_alone());
    let hex: String = r.digest().iter().map(|b| format!("{b:02x}")).collect();
    let slots: Vec<usize> = (0..1 << r.shape().lg_t).map(|t| r.rows_of(t)).collect();
    expect!["RowsShape { lg_rows: 8, lg_t: 2, hashes: 4 } [10, 149, 1, 5] 2930c373433fe83540f831405060ac44a2abe708f09eea051c00936a46e1f9f7"]
        .assert_eq(&format!("{:?} {slots:?} {hex}", r.shape()));
}

/// **Honest steps hold and lies do not**: a fill refuses a witness breaking
/// a rule by its name, and the rows refuse a step whose child, record, pool
/// or selector was moved.
#[test]
fn honest_steps_hold_and_lies_do_not() {
    let r = rows();
    let first = step(OPEN, &(10, 0), &[]).expect("an open");
    assert_eq!(first.step.state, state(10));
    assert!(holds(&r, OPEN, &first.step, &[], &[]));

    let children = [state(10)];
    let honest = step(SPEND, &(10, 3), &children).expect("a spend");
    assert_eq!((honest.step.state, honest.of(RECORD)[..8].to_vec()), (state(7), 7u64.to_le_bytes().to_vec()));
    assert_eq!(honest.usage, Usage { hashes: 2, pool_slots: 1 });
    assert!(holds(&r, SPEND, &honest.step, &children, &[]));
    assert_eq!(Step::decode(&honest.step.encode()), Some(honest.step.clone()));
    assert_eq!(Step::decode(&[0; 31]), None);
    assert_eq!(Step::decode(&[0; 33]), None);
    let mut selector = [0u8; PAYLOAD_BYTES];
    fill_selector(&mut selector, SPEND, CLASS.lg_t);
    assert_eq!(selector, honest.step.payloads[3], "the selector a fill writes");

    assert_eq!(step(SPEND, &(10, 11), &children).err(), Some(Refused { rule: "the amount is at most the balance" }));
    assert_eq!(step(SPEND, &(10, 3), &[state(9)]).err(), Some(Refused { rule: "the child's state is the old record" }));
    assert!(!holds(&r, SPEND, &honest.step, &[state(9)], &[]), "another child");
    for (hash, byte) in [(0, 0), (1, 0), (2, 0), (3, 0)] {
        let mut lie = honest.step.clone();
        lie.payloads[hash][byte] ^= 1;
        assert!(!holds(&r, SPEND, &lie, &children, &[]), "payload {hash} moved");
    }
}

/// **Every item an application's source imports has its `morps` path**
/// (`docs/public-api.md` §3.2).
#[allow(unused_imports, reason = "the imports are the check: each path resolves")]
const _: fn() = || {
    // The rows and their class.
    use morps::app::{Builder, Class, Fill, Filled, Refused, Rows, Shape};
    // Objects and their hashes.
    use morps::app::{Cs, Field, PAYLOAD_BYTES, Preimage, digest, lits};
    // Gadgets.
    use morps::app::{B, Out, add, all_zero, eq, le, le_bits, lt, not, sub, word};
    // Its tests.
    use morps::app::Usage;
    use morps::testing::{fill_selector, holds};
};

/// **A family is generated and checked** (`docs/public-api.md` §2.4): its
/// directory round-trips through its bytes, the validating load accepts
/// it, finds rows of the same shape not proved (`Ok(false)`) and refuses it
/// as another label's or another family's; the verifier's directory has
/// no prover key, the same family key, and is no prover's.
#[test]
fn a_family_is_generated_and_checked() {
    let keys = keys();
    let bytes = keys.encode();
    let back = KeyDir::decode(&bytes).expect("the directory decodes");
    assert!(back.encode() == bytes, "the directory round-trips");
    assert!(matches!(KeyDir::decode(&bytes[..bytes.len() - 1]), Err(Error::Key(_))), "a truncated directory");
    assert!(matches!(KeyDir::decode(b"MORPSD00"), Err(Error::Key(_))), "another magic");
    let t = Instant::now();
    assert!(family(LABEL, &rows()).check(&back).expect("the validating load"), "the family's own directory");
    eprintln!("check: {:.1} s", t.elapsed().as_secs_f64());

    let mut swapped = Builder::new(CLASS.hashes);
    swapped.transition(|t| _ = spend::<Shape<W>>(Shape::new(t)));
    swapped.transition(|t| _ = open::<Shape<W>>(Shape::new(t)));
    assert!(!family(LABEL, &swapped.build()).check(&back).expect("rows of the same shape"), "other rows");
    assert!(matches!(family(b"another label", &rows()).check(&back), Err(Error::Key(_))), "another label");
    let one = Family::new(LABEL).role::<2, Clear>(&[Group { role: A, arity: 2 }], Some(&rows()), Search::deployed()).expect("a role");
    assert!(matches!({ one }.check(&back), Err(Error::Key(_))), "a family of one role");
    assert!(matches!(Family::new(LABEL).role::<2, Clear>(&[Group { role: A, arity: 1 }], None, Search::deployed()), Err(Error::Keygen { role: Some(A), .. })));

    let verifier = keys.for_verifier();
    let key = keys.family_key().expect("the family key");
    assert_eq!(verifier.family_key().expect("the verifier's family key"), key);
    assert!(verifier.encode().len() < bytes.len(), "the verifier's directory is smaller");
    assert!(verifier.for_verifier().encode() == verifier.encode(), "it has no prover key");
    assert!(matches!(family(LABEL, &rows()).check(&verifier), Err(Error::Key(_))), "the verifier's directory proves nothing");
}

fn seed(n: u64) -> ProverSeed {
    ProverSeed::pinned(0xa99).child("app", n)
}

/// `P`'s states: it proves no application, so any.
const P1: [u8; 32] = [5; 32];
const P3: [u8; 32] = [6; 32];

/// **The chain** over [`keys`]: `A₀` opens a balance of 10 over two empty
/// slots, `P₁` over `A₀`, `A₂` spends 3 of `A₀`'s balance over `(A₀, P₁)`,
/// `P₃` over `A₂`; each a proof file, with its role and state.
struct Chain {
    a: Prover<2, Clear>,
    p: Prover<1, Pads>,
    verifier: Verifier,
    /// `A₂`'s step.
    spend: Step,
    /// `(name, role, state, file)`, in proof order.
    proofs: Vec<(&'static str, RoleId, [u8; 32], Vec<u8>)>,
}

fn chain() -> &'static Chain {
    static CHAIN: OnceLock<Chain> = OnceLock::new();
    CHAIN.get_or_init(|| {
        let keys = keys();
        let a = Prover::<2, Clear>::new(keys, A, LABEL, &Params::default()).expect("A's prover");
        let p = Prover::<1, Pads>::new(keys, P, LABEL, &Params::default()).expect("P's prover");
        let verifier = Verifier::new(&keys.for_verifier(), LABEL, &Params::default()).expect("the family's verifier");
        let open = step(OPEN, &(10, 0), &[]).expect("an open").step;
        let t = Instant::now();
        let a0 = a.prove([None, None], &open, seed(0)).expect("A₀");
        eprintln!("A₀ over two empty slots: {:.2} s, {} B", t.elapsed().as_secs_f64(), a0.len());
        let p1 = p.prove([Some(&a0)], &Step { state: P1, payloads: Vec::new() }, seed(1)).expect("P₁");
        let spend = step(SPEND, &(10, 3), &[state(10), P1]).expect("a spend").step;
        a.check([Some(&a0), Some(&p1)], &spend).expect("A₂'s step holds");
        let t = Instant::now();
        let a2 = a.prove([Some(&a0), Some(&p1)], &spend, seed(2)).expect("A₂");
        eprintln!("A₂ over two files: {:.2} s, {} B", t.elapsed().as_secs_f64(), a2.len());
        let p3 = p.prove([Some(&a2)], &Step { state: P3, payloads: Vec::new() }, seed(3)).expect("P₃");
        let proofs = vec![("A₀", A, state(10), a0), ("P₁", P, P1, p1), ("A₂", A, spend.state, a2), ("P₃", P, P3, p3)];
        Chain { a, p, verifier, spend, proofs }
    })
}

/// The proof named `name`.
fn proof(name: &str) -> &'static [u8] {
    &chain().proofs.iter().find(|p| p.0 == name).expect("a proof of the chain").3
}

/// `bytes` with the byte at `at` moved.
fn moved(bytes: &[u8], at: usize) -> Vec<u8> {
    let mut b = bytes.to_vec();
    b[at] ^= 1;
    b
}

/// **A chain is proved by role and decided** (`docs/public-api.md` §2.5,
/// §2.6): every proof decided at its role and state and refused at the
/// other role, at another state, by another family's verifier, truncated
/// and with a byte moved; the provers' and the verifier's keys are the
/// directory's; a prover at another arity, mode, role or label, or without
/// its prover key, is refused; the validating setup over one store proves
/// the trusting one's bytes.
#[test]
fn a_chain_is_proved_and_decided_by_role() {
    let Chain { a, p, verifier, proofs, spend } = chain();
    let keys = keys();
    let mut s = Family::new(LABEL).role::<1, Pads>(&[Group { role: RoleId(0), arity: 1 }], None, Search::deployed()).expect("a role");
    let foreign = Verifier::new(&s.keygen().expect("S keygens"), LABEL, &Params::default()).expect("another family's verifier");
    for (name, role, state, file) in proofs {
        verifier.verify(file, *role, state).unwrap_or_else(|e| panic!("{name}: {e}"));
        let wrong = if *role == A { P } else { A };
        assert_eq!(verifier.verify(file, wrong, state), Err(Error::Role { expected: wrong, found: *role }), "{name} at the other role");
        assert!(matches!(verifier.verify(file, *role, &[9; 32]), Err(Error::Header(_))), "{name} at another state");
        assert!(matches!(foreign.verify(file, *role, state), Err(Error::Header(_))), "{name} under another family");
        // A byte of the stream's middle, past the element there: at `P₁` the
        // midpoint is a fold nonce's high half, which the file refuses
        // before the run.
        let flipped = verifier.verify(&moved(file, file.len() / 2 + 16), *role, state);
        assert!(matches!(flipped, Err(Error::Rejected { .. })), "{name} with a byte moved: {flipped:?}");
        assert!(matches!(verifier.verify(&file[..file.len() - 1], *role, state), Err(Error::Proof(_))), "{name} truncated");
    }
    let key = keys.family_key().expect("the family key");
    assert_eq!((a.key(), p.key(), verifier.key()), (key, key, key), "every key is the family's");
    assert!(a.proves(&rows()) && !p.proves(&rows()), "A proves the balance, P nothing");
    assert!(matches!(Prover::<1, Pads>::new(keys, A, LABEL, &Params::default()), Err(Error::Key(_))), "A at arity 1");
    assert!(matches!(Prover::<2, Pads>::new(keys, A, LABEL, &Params::default()), Err(Error::Key(_))), "A padded");
    assert!(matches!(Prover::<1, Pads>::new(keys, RoleId(2), LABEL, &Params::default()), Err(Error::Key(_))), "a role past the family");
    assert!(matches!(Prover::<2, Clear>::new(keys, A, b"another label", &Params::default()), Err(Error::Key(_))), "another label");
    assert!(matches!(Prover::<2, Clear>::new(&keys.for_verifier(), A, LABEL, &Params::default()), Err(Error::Key(_))), "no prover key");
    Prover::<1, Pads>::checked(keys, P, LABEL, &Params::default()).expect("P's validating setup");
    let checked = Setup::checked(keys.clone(), LABEL).expect("the validating setup");
    let paired: Prover<2, Clear> = checked.prover(A, &Params::default()).expect("A's validating prover");
    let beside = checked.verifier(&Params::default()).expect("the family's verifier over the setup's store");
    let again = paired.prove([Some(proof("A₀")), Some(proof("P₁"))], spend, seed(2)).expect("A₂ over one store");
    assert!(again == proof("A₂"), "the validating setup proves the trusting one's bytes");
    beside.verify(&again, A, &spend.state).expect("its verifier decides it");
}

/// **`check` refuses a false step and a wrong role's child**, in every
/// build (`docs/public-api.md` §2.5): a moved payload, another account, the
/// spend over the empty slot it opens, each [`Error::Step`]; a proof of
/// `P` in `A`'s slot and of `A` in `P`'s, [`Error::Child`] by slot, from
/// `prove` too.
#[test]
fn a_false_step_is_refused_by_check() {
    let Chain { a, p, spend, .. } = chain();
    let (a0, p1, a2) = (proof("A₀"), proof("P₁"), proof("A₂"));
    let mut lie = spend.clone();
    lie.payloads[2][0] ^= 1;
    assert!(matches!(a.check([Some(a0), Some(p1)], &lie), Err(Error::Step(_))), "a moved payload");
    assert!(matches!(a.check([Some(a2), Some(p1)], spend), Err(Error::Step(_))), "another account");
    assert!(matches!(a.check([None, Some(p1)], spend), Err(Error::Step(_))), "the opened slot empty");
    for (what, r) in [
        ("a P in A's slot", a.check([Some(p1), Some(p1)], spend)),
        ("a P in A's slot, proved", a.prove([Some(p1), Some(p1)], spend, seed(10)).map(drop)),
        ("a truncated child", a.check([Some(&a0[..100]), Some(p1)], spend)),
    ] {
        assert!(matches!(r, Err(Error::Child { slot: 0, .. })), "{what}: {r:?}");
    }
    for (what, r) in
        [("an A in P's slot", a.check([Some(a0), Some(a0)], spend)), ("an A in P's slot, proved", a.prove([Some(a0), Some(a0)], spend, seed(11)).map(drop))]
    {
        assert!(matches!(r, Err(Error::Child { slot: 1, .. })), "{what}: {r:?}");
    }
    assert!(matches!(p.check([Some(p1)], &Step { state: P3, payloads: Vec::new() }), Err(Error::Child { slot: 0, .. })), "a P in P's slot");
    assert!(matches!(p.check([Some(a0)], spend), Err(Error::Step(_))), "payloads P has no hash for");
}

/// **Forged proofs are refused by the verifier** (`docs/public-api.md`
/// §2.9): an unproved account (flag on, off) and an empty slot in the slot
/// the spend opens, each proved regardless and rejected by the opening; an
/// unproved `P` and a file of `P` in `A`'s slot refused by the forge itself.
#[test]
fn forged_proofs_are_refused() {
    let Chain { a, p, verifier, spend, .. } = chain();
    let p1 = proof("P₁");
    let (on, off) = (a.unproved(state(10), true, seed(20)), a.unproved(state(10), false, seed(21)));
    for (what, slot0, n) in [
        ("an unproved account", Forged::Unproved(&on), 22),
        ("an unproved account, flag off", Forged::Unproved(&off), 23),
        ("an empty slot", Forged::Empty, 24),
    ] {
        let forged = a.forge([slot0, Forged::File(p1)], spend, seed(n)).unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(verifier.verify(&forged, A, &spend.state), Err(Error::Rejected { at: "opening" }), "{what}");
    }
    let wrong = p.unproved(P1, true, seed(25));
    assert!(matches!(a.forge([Forged::Unproved(&wrong), Forged::File(p1)], spend, seed(26)), Err(Error::Child { slot: 0, .. })), "an unproved P in A's slot");
    assert!(matches!(a.forge([Forged::File(p1), Forged::File(p1)], spend, seed(27)), Err(Error::Child { slot: 0, .. })), "a P's file in A's slot");
}
