//! The query set's tests: the check at the handle and in the
//! interpreter, the tamper sweeps, the recorder's placement and the
//! decoder's rules.

use super::*;
use crate::channel::{Count, Prover, Shape as Phases, Sink, Tag, Verifier};
use crate::interp::{self, Instance, Queries};
use crate::sym::{Domain, Native, Plain, Source};
use crate::testing::tamper::{Cells, Plan, lie_sweep, record, sweep};
use crate::trace::{Tape, Trace};
use crate::wire::ProofReader;
use morps_field::ELEM_BYTES;

#[allow(dead_code, reason = "the tests read some of these messages")]
mod msg {
    use crate::channel::Tag;
    crate::message!(CapEntry, Tag::Cap, { lo, hi });
    crate::message!(Coord, Tag::Scalar, { x });
    crate::message!(Fold, Tag::FoldNonce, { n });
    crate::message!(Nonce, Tag::PowNonce, { n });
}
use msg::{CapEntry, Coord, Fold, Nonce};

const CAP: Phases = Phases::new(&[(Tag::Cap, Count::Var)]);
const ROW: Phases = Phases::new(&[(Tag::Scalar, Count::Var)]);
const FOLD: Phases = Phases::new(&[(Tag::FoldNonce, Count::Fixed(1))]);
const NONCE: Phases = Phases::new(&[(Tag::PowNonce, Count::Fixed(1))]);
const LABEL: &[u8] = b"query-test";
/// A message of `K`, `ROWS` rows (a point of two), `Q` queries, one
/// grind bit on the first query and after each point challenge.
const K: usize = 2;
const ROWS: usize = 3;
const Q: usize = 3;
const G: u8 = 1;

fn f(v: u128) -> F128 {
    F128::from_u128(v)
}

/// The path's levels at `log`: all but one, so a cap of two entries.
fn path(log: u8) -> usize {
    (log as usize).saturating_sub(1)
}

/// The code, `2^log` rows by `K`, named by a made-up content hash.
struct Dense(Vec<Vec<F128>>);

impl Code for Dense {
    fn matrix(&self) -> [u8; 32] {
        [7u8; 32]
    }
    fn at(&self, u: &[F128], positions: &[u64]) -> Result<Vec<F128>, String> {
        positions.iter().map(|&p| self.0.get(p as usize).map(|row| morps_field::dot(row, u)).ok_or_else(|| "past the code".to_string())).collect()
    }
}

fn code(log: u8) -> Dense {
    Dense((0..1u128 << log).map(|i| vec![f(i + 1), f(3 * i + 5)]).collect())
}

fn elements(d: &Digest) -> [F128; 2] {
    let half = |h: &[u8]| F128::from_le_bytes(h.try_into().expect("16 bytes"));
    [half(&d[..16]), half(&d[16..])]
}

fn bytes(xs: &[F128]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn ground(c: F128, bits: u8) -> bool {
    (c.to_u128() >> 64) & ((1u128 << bits) - 1) == 0
}

/// The smallest nonce that, absorbed under `tag` after `tr` and followed
/// by `skip` squeezes, grinds the next one.
fn grind(tr: &crate::transcript::Transcript, tag: Tag, skip: usize) -> F128 {
    (0u128..)
        .map(f)
        .find(|&n| {
            let mut t = tr.clone();
            t.absorb_tagged(tag as u8, &[n]);
            (0..skip).for_each(|_| _ = t.challenge());
            ground(t.challenge(), G)
        })
        .expect("a nonce grinds")
}

/// A proof: its stream and its trailer.
struct Proof {
    stream: Vec<u8>,
    opened: Opened,
}

fn prove_at(log: u8) -> Proof {
    let (m, n, levels) = (code(log), 1usize << log, path(log));
    let msgs: Vec<[F128; K]> = (0..ROWS as u128).map(|r| [f(11 + r), f(0xabc * r + 7)]).collect();
    let enc: Vec<Vec<F128>> = msgs.iter().map(|u| m.0.iter().map(|row| morps_field::dot(row, u)).collect()).collect();
    let cols: Vec<Vec<F128>> = (0..n).map(|j| enc.iter().map(|r| r[j]).collect()).collect();
    let salts: Vec<F128> = (0..n as u128).map(|j| f(0x5a17 + j)).collect();
    let mut tree = vec![cols.iter().zip_eq(&salts).map(|(c, s)| PlainHash.hash(MERKLE_LEAF, Some(&s.to_le_bytes()), &bytes(c))).collect::<Vec<Digest>>()];
    for _ in 0..levels {
        let next = tree.last().unwrap().chunks(2).map(|p| PlainHash.hash(MERKLE_NODE, None, &[p[0], p[1]].concat())).collect();
        tree.push(next);
    }
    let mut p = Prover::new(LABEL, Plain);
    p.run_phase(CAP, tree[levels].len(), |k| tree[levels].iter().for_each(|d| _ = k.message(CapEntry::new(elements(d)))));
    let mut alphas = Vec::new();
    for _ in 0..2 {
        let nonce = grind(&p.snapshot(), Tag::FoldNonce, 1);
        p.run_phase(FOLD, 0, |k| _ = k.message(Fold::new([nonce])));
        alphas.push(p.challenge());
        let _ = p.challenge();
    }
    let point: Vec<F128> = alphas.iter().rev().copied().collect();
    let eq = morps_field::eq_table(&point);
    let u_bar: Vec<F128> = (0..K).map(|i| msgs.iter().zip_eq(&eq[..ROWS]).fold(F128::ZERO, |a, (u, e)| a + *e * u[i])).collect();
    p.run_phase(ROW, K, |k| u_bar.iter().for_each(|&x| _ = k.message(Coord::new([x]))));
    let nonce = grind(&p.snapshot(), Tag::PowNonce, 0);
    p.run_phase(NONCE, 0, |k| _ = k.message(Nonce::new([nonce])));
    let at: Vec<usize> = p.challenges(Q).iter().map(|c| c.to_u128() as usize & (n - 1)).collect();
    let wire = wire_positions(&at);
    let columns = wire.iter().map(|&j| (salts[j].to_le_bytes(), cols[j].clone())).collect();
    let siblings = wire.iter().flat_map(|&j| (0..levels).map(|d| tree[d][(j >> d) ^ 1]).collect::<Vec<_>>()).collect();
    Proof { stream: p.log().to_vec(), opened: Opened::from_parts(columns, siblings) }
}

/// The trailer's bytes (each column's salt and symbols, then the siblings)
/// for the tamper sweep, and back at `honest`'s shape: other lengths run
/// out or trail, as the file's parser refuses them.
fn image(o: &Opened) -> Vec<u8> {
    let cols = o.columns().flat_map(|(salt, symbols)| [&salt[..], &bytes(symbols)].concat());
    cols.chain(o.siblings.iter().flatten().copied()).collect()
}

fn from_image(honest: &Opened, b: &[u8]) -> Result<Opened, VerifyError> {
    let want = image(honest).len();
    if b.len() != want {
        return Err(if b.len() < want { crate::StreamError::Exhausted { tag: 0 } } else { crate::StreamError::Trailing }.into());
    }
    let elem = |c: &[u8]| F128::from_le_bytes(c.try_into().expect("16 bytes"));
    let width = SALT_BYTES + ELEM_BYTES * ROWS;
    let (cols, sibs) = b.split_at(width * honest.columns.len());
    let columns = cols.chunks(width).map(|c| (c[..SALT_BYTES].try_into().expect("a salt"), c[SALT_BYTES..].chunks(ELEM_BYTES).map(elem).collect())).collect();
    Ok(Opened::from_parts(columns, sibs.chunks(32).map(|d| d.try_into().expect("a digest")).collect()))
}

fn prove() -> Proof {
    prove_at(3)
}

/// **The verifier, written once over [`Domain`]**: the cap, two ground
/// rounds, the row and the nonce read, the queries squeezed, then one
/// query set, `edit` applied to it first.
fn verify_at<D: Domain>(log: u8, v: &mut Verifier<D>, edit: impl FnOnce(&mut Opening<'_, D::Val>)) -> Result<(), VerifyError> {
    let entries = 1usize << (log as usize - path(log));
    let root = v.run_phase(CAP, entries, |src| {
        let mut out = Vec::new();
        for _ in 0..entries {
            out.extend_from_slice(&src.clear_message::<CapEntry>()?[..2]);
        }
        Ok(out)
    })?;
    let (mut alphas, mut fold_nonces, mut fold_grinds) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..2 {
        fold_nonces.push(v.run_phase(FOLD, 0, |src| Ok(src.clear_message::<Fold>()?[0].clone()))?);
        alphas.push(v.challenge());
        fold_grinds.push(v.challenge());
    }
    let message = v.run_phase(ROW, K, |src| (0..K).map(|_| Ok(src.clear_message::<Coord>()?[0].clone())).collect::<Result<Vec<_>, VerifyError>>())?;
    let (nonce, queries) = v.run_phase(NONCE, 0, |src| Ok((src.clear_message::<Nonce>()?[0].clone(), src.challenges(Q))))?;
    let code = code(log);
    let point = alphas.into_iter().rev().collect();
    let mut set = Opening {
        root,
        queries,
        log_domain: log,
        grind: G,
        rows: ROWS as u32,
        salted: true,
        point,
        fold_grind: G,
        nonce,
        fold_nonces,
        fold_grinds,
        code: &code,
        message,
    };
    edit(&mut set);
    v.query_set(set)?;
    v.finish()
}

fn native_at(log: u8, stream: &[u8], advice: Advice<'_>) -> Result<(), VerifyError> {
    verify_at(log, &mut Verifier::new(LABEL, Native, ProofReader::new(stream)).with_advice(advice), |_| {})
}

fn traced(p: &Proof) -> Tape {
    let mut v = Verifier::new(LABEL, Trace::new(), ProofReader::new(&p.stream));
    verify_at(3, &mut v, |_| {}).expect("the honest proof records");
    v.into_domain().take_tape()
}

fn interpreted(tape: &Tape, stream: &[u8], opened: &Opened) -> Result<(), VerifyError> {
    let m = code(3);
    let fixed: [&dyn Code; 1] = [&m];
    let mut q = Queries { advice: opened.advice(), fixed: &fixed, hashes: PlainHash };
    let (mut sponge, Native) = Verifier::new(LABEL, Native, ProofReader::new(&[])).into_parts();
    interp::run(tape, &Instance { leaves: &[], inputs: &[] }, &mut q, &mut sponge, ProofReader::new(stream)).map(drop)
}

/// Both verdicts on one proof, which must agree; the native one returned.
fn both(tape: &Tape, stream: &[u8], opened: &Opened) -> Result<(), VerifyError> {
    let (n, i) = (native_at(3, stream, opened.advice()), interpreted(tape, stream, opened));
    assert_eq!(n.is_ok(), i.is_ok(), "native {n:?}, interpreted {i:?}");
    n
}

/// **The native run and the interpreted tape agree on the honest
/// proof**, the recording is one set admitted at decode, and its hashes
/// are every leaf then every path node.
#[test]
fn the_honest_set_is_accepted_recorded_and_admitted() {
    let p = prove();
    let tape = traced(&p);
    both(&tape, &p.stream, &p.opened).expect("the honest proof");
    assert_eq!(tape.query_sets.len(), 1);
    let (back, _) = crate::artifact::decode_tape(&crate::artifact::encode_tape(&tape)).expect("admitted");
    assert_eq!(back.query_sets, tape.query_sets);
    let mut kept = RecordHash::default();
    let m = code(3);
    let fixed: [&dyn Code; 1] = [&m];
    let mut q = Queries { advice: p.opened.advice(), fixed: &fixed, hashes: &mut kept };
    let (mut sponge, Native) = Verifier::new(LABEL, Native, ProofReader::new(&[])).into_parts();
    interp::run(&tape, &Instance { leaves: &[], inputs: &[] }, &mut q, &mut sponge, ProofReader::new(&p.stream)).expect("kept");
    assert_eq!((kept.classes[&MERKLE_LEAF].len(), kept.classes[&MERKLE_NODE].len()), (Q, Q * path(3)));
}

/// **Tampered, the two verdicts agree and refuse** (the tamper harness):
/// every element of the stream and of the trailer moved, the bytes cut
/// and extended; and a dishonest prover at every message, a cap entry
/// free (it changes only its subtree, seen only where a query lands).
#[test]
fn tampered_proofs_are_refused_alike() {
    let (p, rec) = record(prove);
    let tape = traced(&p);
    let (at, trailer) = (p.stream.len(), image(&p.opened));
    let mut cells = Cells::sent(&rec, 0);
    let width = SALT_BYTES + ELEM_BYTES * ROWS;
    for e in 0..trailer.len() / ELEM_BYTES {
        let (b, cols) = (e * ELEM_BYTES, width * p.opened.columns.len());
        let kind = if b >= cols {
            "sibling"
        } else if b % width < SALT_BYTES {
            "salt"
        } else {
            "column"
        };
        cells.push("advice", kind, at + b, ELEM_BYTES);
    }
    let proof = [&p.stream[..], &trailer[..]].concat();
    sweep("query set wire", &proof, &cells, Plan::Full, |b| {
        let cut = at.min(b.len());
        both(&tape, &b[..cut], &from_image(&p.opened, &b[cut..])?)
    })
    .assert_sound();
    lie_sweep("query set lies", Plan::Full, &[Tag::Cap as u8], prove, |q| both(&tape, &q.stream, &q.opened)).assert_sound();
}

/// **The edges of the shape**: at `log_domain = 0` every query opens the
/// one column (repeated positions), the cap is the leaf, and the honest
/// proof is accepted; a column a symbol short is refused by shape, a
/// column no query reads as trailing, never a panic.
#[test]
fn a_zero_log_domain_repeated_positions_and_a_short_advice() {
    let p = prove_at(0);
    native_at(0, &p.stream, p.opened.advice()).expect("one column, opened at every query");
    assert_eq!((p.opened.columns.len(), p.opened.siblings.len()), (1, 0), "one column, no sibling");
    let mut short = p.opened.clone();
    short.columns[0].symbols.pop();
    let err = native_at(0, &p.stream, short.advice()).unwrap_err();
    assert!(matches!(&err, VerifyError::Setup(m) if m.starts_with("shape")), "{err:?}");
    let mut long = prove();
    long.opened.columns.push(long.opened.columns[0].clone());
    assert!(matches!(native_at(3, &long.stream, long.opened.advice()), Err(VerifyError::Stream(crate::StreamError::Trailing))), "a column left unread");
}

/// **The trailer is one block, at its own positions**: opened at other
/// columns than its own, or twice, it is refused, never a panic.
#[test]
fn the_trailer_is_one_block_at_its_positions() {
    use crate::StreamError::{Exhausted, Trailing};
    let opened = Opened::from_parts(vec![([1; 16], vec![f(3), f(5)]), ([2; 16], vec![f(11), f(13)])], vec![[0; 32], [1; 32]]);
    let mut a = opened.advice();
    assert_eq!(a.open(&[0], true), Err(Trailing.into()), "fewer columns than the trailer's");
    assert_eq!(a.open(&[0, 1, 2], true), Err(Exhausted { tag: 0 }.into()), "more columns than the trailer's");
    assert!(!a.done());
    a.open(&[1, 0], true).expect("the trailer's block");
    assert!(a.done());
    assert_eq!(a.open(&[1, 0], true), Err(Exhausted { tag: 0 }.into()), "a second block");
    assert!(Advice::none().done() && Advice::none().open(&[0], false) == Err(Exhausted { tag: 0 }.into()), "no advice runs out at once");
}

/// **The recorder places the nonces**: a fold nonce, the query nonce or a
/// grind challenge other than the schedule's is refused while recording.
#[test]
fn the_recorder_refuses_a_misplaced_nonce_or_grind() {
    let p = prove();
    type Edit = fn(&mut Opening<'_, crate::sym::Fixed<crate::trace::Traced>>);
    let edits: [(&str, Edit); 3] = [
        ("the fold nonces swapped", |o| o.fold_nonces.swap(0, 1)),
        ("a grind challenge on the point", |o| o.fold_grinds[0] = o.point[1].clone()),
        ("the query nonce a fold nonce", |o| o.nonce = o.fold_nonces[0].clone()),
    ];
    for (what, edit) in edits {
        let mut v = Verifier::new(LABEL, Trace::new(), ProofReader::new(&p.stream));
        let err = verify_at(3, &mut v, edit).expect_err(what);
        assert!(format!("{err:?}").contains("not where the schedule places it"), "{what}: {err:?}");
    }
}

/// A hand-written tape: `events` and one set, for the decoder's rules.
fn hand(events: &[Event], set: QuerySet) -> Result<Tape, String> {
    let mut t = Tape { matrices: vec![[0; 32]], ..Tape::default() }.scheduled(events);
    t.query_sets.push(set);
    crate::artifact::decode_tape(&crate::artifact::encode_tape(&t)).map(|(t, _)| t)
}

/// **The decoder's query-set rules refuse by name** (`admit`): each
/// edit of an admitted hand-written set, its shape, its nonces' places,
/// Q1, Q2 and D both ways.
#[test]
fn the_query_set_rules_refuse_by_name() {
    let (r, s) = (Event::ReadClear { tag: Tag::Cap as u8, arity: 2 }, Event::Squeeze);
    let base = QuerySet {
        root: 0..4,
        queries: 1..3,
        log_domain: 1,
        grind: 0,
        rows: 2,
        salted: false,
        point: vec![0],
        fold_grind: 0,
        target: Target::Code { matrix: 0, message: 0..1 },
    };
    hand(&[r, r, s, s, s], base.clone()).expect("the base set is admitted");
    let refused = |what: &str, events: &[Event], set: QuerySet, rule: &str| {
        let e = hand(events, set).expect_err(what);
        assert!(e.contains(&format!("{rule}:")), "{what}: {e}");
    };
    let ev = [r, r, s, s, s];
    refused("a read between the queries", &[r, r, s, s, Event::ReadClear { tag: Tag::Cap as u8, arity: 1 }, s], base.clone(), "Q1 one message");
    refused("the point before the root", &[r, s, r, s, s], base.clone(), "Q2 messages first");
    refused("the point at the first query", &ev, QuerySet { point: vec![1], ..base.clone() }, "Q2 messages first");
    refused("a grind on the first query", &ev, QuerySet { fold_grind: 1, ..base.clone() }, "D distinct");
    let four = [r, r, s, s, s, s];
    refused("a grind on a point challenge", &four, QuerySet { rows: 4, point: vec![0, 1], queries: 2..4, fold_grind: 1, ..base.clone() }, "D distinct");
    refused("no element before the queries", &[s, r, r, s], QuerySet { root: 0..4, queries: 0..1, point: vec![], rows: 1, ..base.clone() }, "query set");
    let shapes: [(&str, QuerySet); 7] = [
        ("an odd root", QuerySet { root: 0..3, ..base.clone() }),
        ("a cap of three entries", QuerySet { root: 0..6, ..base.clone() }),
        ("a cap above the domain", QuerySet { log_domain: 0, ..base.clone() }),
        ("no row", QuerySet { rows: 0, point: vec![], ..base.clone() }),
        ("a point of the wrong length", QuerySet { point: vec![], ..base.clone() }),
        ("a grind of 65", QuerySet { grind: 65, ..base.clone() }),
        ("a fold grind of 65", QuerySet { fold_grind: 65, ..base.clone() }),
    ];
    for (what, set) in shapes {
        let events: &[Event] = if set.root.end > 4 { &[r, r, r, s, s, s] } else { &ev };
        refused(what, events, set, "query set");
    }
}
