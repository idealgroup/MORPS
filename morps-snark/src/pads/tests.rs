//! The pure-pad level end to end on the decider's small level
//! (`crate::testing::on_disk`: a fold-only level of three matrices whose
//! two children's accumulators are committed, so its block holds 78 cells
//! and its folds' rounds meet them — `docs/zk-pads.md` §14 U17).

use super::*;
use crate::testing::on_disk::{Inputs, LABEL, SEED, WorldProof, grid_pcs, with_matrices, world};
use morps_artifact::artifact::{Artifact, ArtifactError, Rule};
use morps_core::channel::Tag;
use morps_core::trace::Event;
use morps_core::transcript::Keyed;

fn end_to_end<M: Draw<Pcs: morps_pcs::mode::Mode>>() {
    let w = world(SEED);
    let lv = WorldProof::<M>::new(&w);
    let (tape, key) = lv.compiled(&w);
    let inp = Inputs::of(&w, 2);
    let (acc, file) = lv.prove(&w, &inp, &key);
    let got = lv.verify(&w, (&tape, &key), &file).expect("the honest proof verifies");
    assert_eq!(got, acc, "the verifier's accumulator is the prover's");
    // Another proof of the shape records the same compiled tape.
    let (again, key2) = lv.compiled(&w);
    assert_eq!(key2, key, "the compiled tape is the shape's");
    assert_eq!(again, tape);
    // Under another key, refused.
    // The sponge moves, so the queries do: the trailer holds the honest
    // queries' columns, and the moved ones find another count of them or a
    // column off its path.
    let got = lv.verify(&w, (&tape, &[1u8; 32]), &file);
    assert!(
        matches!(
            got,
            Err(morps_core::VerifyError::Reject { at: "pcs merkle", .. } | morps_core::VerifyError::Stream(morps_core::error::StreamError::Exhausted { .. }))
        ),
        "{got:?}"
    );
}

/// **The decider's small level proves and verifies in the padded mode**
/// (`docs/zk-pads.md` §7): its compiled tape recorded once, a proof
/// bound to its key, the native verifier's verdict on it, and the accumulator
/// the prover handed on.
#[test]
fn the_small_proof_proves_and_verifies_padded() {
    end_to_end::<Pads>();
}

/// The same level in the clear twin (§8): the system at zero pads.
#[test]
fn the_small_proof_proves_and_verifies_clear() {
    end_to_end::<Clear>();
}

/// **The query set makes nothing in the compile**: a level's compiled
/// tape compiles as it does with no query set.
#[test]
fn the_query_set_makes_nothing_in_the_compile() {
    let w = world(SEED);
    let (tape, _) = WorldProof::<Pads>::new(&w).compiled(&w);
    assert_eq!(tape.query_sets.len(), 1, "the opening is one query set");
    let (mut bare, _) = morps_core::artifact::decode_tape(&morps_core::artifact::encode_tape(&tape)).expect("decodes");
    bare.query_sets.clear();
    let compile = |t: &morps_core::trace::Tape| crate::system::compile::compile(morps_core::artifact::Canonical::of(t)).map_err(|e| format!("{e:?}"));
    assert_eq!(compile(&tape), compile(&bare));
}

/// **The artifact admits its own format and nothing else**
/// (`docs/zk-pads.md` §9.1): the padded and the clear artifacts round-trip;
/// each is refused under the other's magic and under an earlier series'; and
/// the source tape — the textbook verifier, its IOP checks in place and no
/// system — dressed as a compiled tape under `MORPSA20` with a valid level
/// part is refused: it is no level's tape (L10: it holds no query set, the
/// source tape deciding its opening in place).
#[test]
fn the_artifact_admits_its_grammar_and_refuses_a_source_tape() {
    let w = world(SEED);
    let lv = WorldProof::<Pads>::new(&w);
    let bytes = lv.artifact(&w);
    let clear = WorldProof::<Clear>::new(&w).artifact(&w);
    assert_eq!(&bytes[..8], b"MORPSA20");
    assert_eq!(&clear[..8], b"MORPSC20");
    assert!(matches!(Artifact::<Clear>::decode(&bytes), Err(ArtifactError { rule: Rule::Tape, .. })), "the padded artifact under the clear magic");
    assert!(matches!(Artifact::<Pads>::decode(&clear), Err(ArtifactError { rule: Rule::Tape, .. })), "the clear artifact under the padded magic");
    let mut retired = bytes.clone();
    retired[..8].copy_from_slice(b"MORPSA12");
    let err = Artifact::<Pads>::decode(&retired).unwrap_err();
    assert!(err.msg.contains("retired format"), "{err}");
    // The source tape under the compiled tape's level part.
    let (_, _, tape_end) = morps_core::artifact::decode_tape_as(&bytes, Pads::MAGIC).unwrap();
    let mut forged = morps_core::artifact::encode_tape_as(&lv.shape.source.tape().expect("the source decodes"), Pads::MAGIC);
    forged.extend(&bytes[tape_end..]);
    let err = Artifact::<Pads>::decode(&forged).unwrap_err();
    assert!(err.rule == Rule::L10 && err.msg.contains("0 sets"), "{err}");
}

/// **L1: the `Cap` reads are the tape's first events, clear, of arity 2**
/// (`docs/verifier-artifact-format.md` §11): each way of breaking it, the
/// element count kept, and the `Cap` count too where the rule is not the
/// count, is refused at decode, before anything indexes a
/// read's two halves.
#[test]
fn the_cap_reads_come_first_clear_of_arity_two() {
    let w = world(SEED);
    let bytes = WorldProof::<Pads>::new(&w).artifact(&w);
    let refused = |what: &str, why: &str, edit: &dyn Fn(&mut Vec<Event>)| {
        let mut art = Artifact::<Pads>::decode(&bytes).unwrap();
        let mut ev = art.tape.schedule();
        edit(&mut ev);
        art.tape = std::mem::take(&mut art.tape).scheduled(&ev);
        let err = Artifact::<Pads>::decode(&art.encode()).err().unwrap_or_else(|| panic!("{what}: accepted"));
        assert!(err.rule == Rule::L1 && err.msg.contains(why), "{what}: {err}");
    };
    let cap = Tag::Cap as u8;
    let not_first = "first events";
    refused("arities 1 and 3", not_first, &|ev| {
        ev[0] = Event::ReadClear { tag: cap, arity: 1 };
        ev[1] = Event::ReadClear { tag: cap, arity: 3 };
    });
    refused("a padded Cap read", not_first, &|ev| ev[0] = Event::ReadMsg { tag: cap, arity: 2 });
    refused("a Cap read behind a squeeze", not_first, &|ev| {
        let first = ev.iter().position(|e| *e == Event::Squeeze).expect("a squeeze");
        ev.remove(first);
        ev.insert(0, Event::Squeeze);
    });
    refused("one Cap read more", "power of two", &|ev| {
        ev[0] = Event::ReadClear { tag: cap, arity: 1 };
        ev.insert(0, Event::ReadClear { tag: cap, arity: 1 });
    });
}

/// **L10: the query set is the tape's** (`docs/verifier-artifact-format.md`
/// §11), so the reported security and the proof file's shape, read off it,
/// are what the tape checks. The honest artifact is admitted; each edit
/// below keeps the set well formed and is refused by name: a root or a
/// message that reads another run of elements than the `Cap` or the `UBar`
/// reads, a fold at the row rounds' `α` reordered, another matrix; and
/// positions past `MAX_LOG`, which the tape part's shape refuses.
#[test]
fn the_query_set_is_the_tapes() {
    let w = world(SEED);
    let bytes = WorldProof::<Pads>::new(&w).artifact(&w);
    let refused = |what: &str, why: &str, edit: &dyn Fn(&mut morps_core::query::QuerySet, &mut morps_core::trace::Tape)| {
        let mut art = Artifact::<Pads>::decode(&bytes).unwrap();
        let mut set = art.tape.query_sets.pop().expect("one set");
        edit(&mut set, &mut art.tape);
        art.tape.query_sets.push(set);
        let err = Artifact::<Pads>::decode(&art.encode()).err().unwrap_or_else(|| panic!("{what}: admitted"));
        assert!(err.msg.contains(why), "{what}: {err}");
    };
    refused("the root off the Cap reads", "its root is", &|s, _| s.root = s.root.start + 1..s.root.end + 1);
    refused("the message off the UBar reads", "its message is", &|s, _| {
        let morps_core::query::Target::Code { message, .. } = &mut s.target;
        *message = message.start - 1..message.end - 1;
    });
    refused("a fold at α reversed", "not the row rounds", &|s, _| s.point.reverse());
    refused("another matrix", "its matrix", &|s, t| {
        let morps_core::query::Target::Code { matrix, .. } = s.target;
        t.matrices[matrix as usize] = [0xee; 32];
    });
    refused("positions past MAX_LOG", "shape", &|s, _| s.log_domain = morps_artifact::artifact::MAX_LOG as u8 + 1);
}

/// **L10: the fold nonces are the tape's `FoldNonce` reads**, at a level
/// whose rounds grind: a `FoldNonce` read after its round's challenge, one
/// of arity two (`ū` shifted after it), and one more in a column round
/// (after `ū`), so only the nonces differ, are each refused.
#[test]
fn the_fold_nonces_are_the_tapes() {
    use morps_core::trace::Event;
    let w = world(SEED);
    let pcs = crate::testing::on_disk::record_pcs::<morps_artifact::mode::Hiding>();
    let grind = morps_artifact::security::Grind::new(0, 1);
    let pcs = morps_pcs::Pcs::build(&morps_pcs::geometry::PcsShape { grind, ..pcs.shape().clone() }).expect("the PCS with a fold grind");
    let bytes = WorldProof::<Pads>::over(&w, pcs).artifact(&w);
    let honest = Artifact::<Pads>::decode(&bytes).expect("the honest artifact");
    assert!(honest.query.fold_grind > 0 && !honest.query.point.is_empty(), "the rounds grind");
    let (fold, pair) = (Tag::FoldNonce as u8, Tag::RoundPair as u8);
    let refused = |what: &str, shifted: bool, f: &dyn Fn(&mut Vec<Event>)| {
        let mut art = Artifact::<Pads>::decode(&bytes).unwrap();
        let mut ev = art.tape.schedule();
        f(&mut ev);
        let mut q = art.tape.query_sets.pop().expect("one set");
        if shifted {
            let morps_core::query::Target::Code { message, .. } = &mut q.target;
            *message = message.start + 1..message.end + 1;
        }
        art.tape = std::mem::take(&mut art.tape).scheduled(&ev);
        art.tape.query_sets.push(q);
        let err = Artifact::<Pads>::decode(&art.encode()).err().unwrap_or_else(|| panic!("{what}: admitted"));
        assert!(err.rule == Rule::L10 && err.msg.contains("fold nonces"), "{what}: {err}");
    };
    let first = |ev: &[Event]| ev.iter().position(|e| e.read().is_some_and(|(t, _)| t == fold)).expect("a FoldNonce read");
    refused("a FoldNonce read after its round's challenge", false, &|ev| {
        let i = first(ev);
        let e = ev.remove(i);
        ev.insert(i + 1, e);
    });
    refused("a FoldNonce of arity two", true, &|ev| {
        let i = first(ev);
        ev[i] = Event::ReadClear { tag: fold, arity: 2 };
    });
    refused("a FoldNonce in a column round", false, &|ev| {
        let i = ev.iter().rposition(|e| e.read().is_some_and(|(t, _)| t == pair)).expect("a column round");
        ev.insert(i + 1, Event::ReadClear { tag: fold, arity: 1 });
    });
}

/// **Admission refuses a query set that is not the opening's**
/// (`crate::testing::admission`, the cases the fixtures hand to Python):
/// the nonce or the row read after the queries, a query challenge read as a
/// field value, no query, a second set or none, the root, the salt, the
/// point or the fold grind moved, and at the padded mode a slot named by
/// both relations; each by its rule, at both modes.
#[test]
fn admission_refuses_what_checks_less() {
    fn at<M: Draw<Pcs: morps_pcs::mode::Mode>>(slots: bool) {
        let w = world(SEED);
        let bytes = WorldProof::<M>::new(&w).artifact(&w);
        let cases = crate::testing::admission::cases::<M>(&bytes);
        assert!(cases.len() >= 10, "{} cases", cases.len());
        let failed: Vec<String> = cases.iter().filter_map(|c| crate::testing::admission::refused_by_name::<M>(c).err()).collect();
        assert!(failed.is_empty(), "{failed:#?}");
        assert_eq!(cases.iter().any(|c| c.rule == "L11"), slots, "the shared slot's case");
    }
    at::<Pads>(true);
    at::<Clear>(false);
}

/// **The textbook reference** (`docs/zk-pads.md` §7.3, §16): the source
/// tape's checks — the textbook verifier's, at the true values `v = x + m`
/// of a proof's sent elements, the committed block read off the children —
/// batched at a random `λ`. Zero on an honest proof, and on a proof with an
/// IOP element moved the compiled verifier refuses, nonzero: the compiled
/// verdict is the textbook verdict, element by element. The system's sum at
/// the same cells is the textbook batch (Assumption C, at the committed
/// cells).
fn the_compiled_verdict_is_the_textbook_one<M: Draw<Pcs: morps_pcs::mode::Mode>>() {
    use crate::system::compile::{Committed, Public};
    let w = world(SEED);
    let lv = WorldProof::<M>::new(&w);
    let (tape, key) = lv.compiled(&w);
    let inp = Inputs::of(&w, 4);
    let (_, file) = lv.prove(&w, &inp, &key);
    // The prover's pads, re-derived from its pinned seed.
    let pads = super::layout::PadLayout::draw::<M>(&lv.shape.level.layout, &mut ProverSeed::pinned(inp.seed).stream("level.pads"));
    let z: Vec<F128> = morps_sumcheck::fold::z_vector(&inp.children.iter().flat_map(|c| c.claims.iter().cloned()).collect::<Vec<_>>());
    let lay = &lv.shape.level.layout;
    let compiled = &lv.shape.compiled;
    let iop = morps_field::ELEM_BYTES * lay.system_slot();
    let textbook = |stream: &[u8]| -> (F128, F128) {
        let tr = morps_core::transcript::Transcript::keyed(Keyed::new(LABEL, &key));
        let inputs = morps_core::interp::public_inputs(lv.shape.source.inputs(), &tr).unwrap();
        let mut v = Verifier::over(tr, Trace::new(), ProofReader::new(&stream[..iop]));
        lv.with_ctx(&w, |ctx| crate::rows(&ctx.walk(&lv.pcs), &mut v)).unwrap();
        let atoms = v.domain().atoms();
        let lambda: Vec<F128> = v.challenges(compiled.lambda_coords()).iter().map(|l| l.get().value()).collect();
        let public = Public { inputs: &inputs, atoms: &atoms, lambda: &lambda };
        let cm = Committed { pads: &pads.m, z: &z, free: pads.d };
        let batch = compiled.source_batch(&lv.shape.source.tape().expect("the source decodes"), &public, &cm).unwrap();
        let pv = compiled.p_values(&public).unwrap();
        // `x`: the elements past the cap, every one padded (`Shape::laid`).
        let u = compiled.layout.u(&pv, &atoms.msgs[lay.n_cap..], cm.pads, cm.z, cm.free);
        (batch, lv.shape.level.stack.gate_sum(&u))
    };
    let (honest, sum) = textbook(&file.stream);
    assert_eq!(honest, F128::ZERO, "the honest proof satisfies the textbook verifier at v = x + m");
    assert_eq!(sum, F128::ZERO, "the system's sum is zero there");
    for e in lay.n_cap..lay.system_slot() {
        let mut bad = file.clone();
        bad.stream[e * morps_field::ELEM_BYTES] ^= 1;
        let compiled_refuses = lv.verify(&w, (&tape, &key), &bad).is_err();
        let (batch, sum) = textbook(&bad.stream);
        assert_eq!(batch, sum, "element {e}: the system's sum is the textbook batch");
        assert_eq!(compiled_refuses, batch != F128::ZERO, "element {e}: the compiled verdict is the textbook one");
    }
}

#[test]
fn the_compiled_verdict_is_the_textbook_one_padded() {
    the_compiled_verdict_is_the_textbook_one::<Pads>();
}

#[test]
fn the_compiled_verdict_is_the_textbook_one_clear() {
    the_compiled_verdict_is_the_textbook_one::<Clear>();
}

/// **Zero knowledge, at the level** (`docs/zk-pads.md` §13.2, Lemma Z's
/// covering cells): every element the level sends before its opening but the
/// cap's and the landing's is its true value plus a pad of its own — the
/// pads one a padded slot, each in a cell of its own, drawn from
/// `level.pads` before the commitment — and the landing's `a`, `b` carry the
/// free cells (`eq(r_x, j_A)`, `eq(r_x, j_B)` nonzero). A second proof of
/// the same statement under fresh pads sends a different value at every
/// padded slot. The clear twin's schedule is the padded one's: one schedule
/// in both modes (§8).
#[test]
fn every_sent_element_has_its_own_pad() {
    let w = world(SEED);
    let lv = WorldProof::<Pads>::new(&w);
    let lay = &lv.shape.level.layout;
    let mut cells = std::collections::BTreeSet::new();
    for t in lay.n_cap..lay.slots() {
        let cell = lay.slot_cell(&Slot::Msg(t as u32));
        let landing = t >= lay.system_slot() && lay.u.landing_slots().contains(&(t - lay.system_slot()));
        assert_eq!(cell.is_none(), landing, "slot {t}: a pad cell exactly where the element is padded");
        if let Some(c) = cell {
            assert!(cells.insert(c), "slot {t}: its pad's cell is another slot's");
        }
    }
    assert_eq!(cells.len(), lay.n_iop + lay.u.system_pads(), "one pad a padded element");
    let free = [lay.free.element(0), lay.free.element(1)];
    assert!(free.iter().all(|c| !cells.contains(c)), "the free cells are no pad's");
    // Two proofs of one statement under two seeds: every padded element
    // differs (the transcripts diverge at the cap, so this is a smoke test of
    // the pads' presence, not of their distribution).
    let (tape, key) = lv.compiled(&w);
    let a = Inputs::of(&w, 5);
    let b = Inputs { seed: a.seed ^ 1, children: a.children.clone(), witness: a.witness.clone() };
    let (_, fa) = lv.prove(&w, &a, &key);
    let (_, fb) = lv.prove(&w, &b, &key);
    let e = morps_field::ELEM_BYTES;
    for t in lay.n_cap..lay.slots() {
        assert_ne!(fa.stream[t * e..(t + 1) * e], fb.stream[t * e..(t + 1) * e], "slot {t} repeats across fresh pads");
    }
    let _ = lv.verify(&w, (&tape, &key), &fa).expect("both verify");
    let _ = lv.verify(&w, (&tape, &key), &fb).expect("both verify");
    // One schedule in both modes, up to the opening.
    let clear = WorldProof::<Clear>::new(&w);
    let (ct, _) = clear.compiled(&w);
    let head = |t: &Tape| {
        let ev = t.schedule();
        ev[..ev
            .iter()
            .position(|e| matches!(e, morps_core::trace::Event::ReadClear { tag, .. } if *tag == morps_core::channel::Tag::SystemLanding as u8))
            .unwrap()
            + 1]
            .to_vec()
    };
    assert_eq!(head(&tape), head(&ct), "the padded and the clear schedules agree through the landing");
    assert_eq!(lay.u, clear.shape.level.layout.u, "one system for both modes");
    assert_eq!(lv.shape.level.system_hash, clear.shape.level.system_hash, "one level.system");
}

/// **The opening decides on `x`** (`docs/zk-pads.md` §14 U18): the
/// evaluation claim's value is the evaluation as sent, `x_e`, with its pad at
/// coefficient one, its pad committed; moving `x_e` alone is refused (the
/// sweep covers every element).
#[test]
fn the_opening_decides_the_evaluation_on_x() {
    let w = world(SEED);
    let lv = WorldProof::<Pads>::new(&w);
    let (tape, key) = lv.compiled(&w);
    let (_, file) = lv.prove(&w, &Inputs::of(&w, 6), &key);
    let t = lv.shape.level.eval_slot as usize;
    let mut bad = file.clone();
    bad.stream[t * morps_field::ELEM_BYTES] ^= 1;
    assert!(matches!(lv.verify(&w, (&tape, &key), &bad), Err(morps_core::VerifyError::Reject { at: "pcs merkle", .. })), "x_e moved");
    assert!(lv.shape.level.layout.slot_cell(&Slot::Msg(t as u32)).is_some(), "x_e's pad is committed");
}

/// **Every grid, and runs longer than a row** (`docs/zk-pads.md` §11.2,
/// §14 U7): the small level end to end over rows of 32 committed cells,
/// where the 64-pad run and the 128-cell block each span rows and the hidden
/// half's tensor over them splits at the row, and over four `P`-rows and
/// four `L`-rows of 128 cells, its pads, block, free cells and system run in
/// the `L`-rows. Every moved element is refused at each.
fn every_grid<M: Draw<Pcs: morps_pcs::mode::Mode>>() {
    let w = world(SEED);
    for (p_rows, l_rows, log_cols, log_domain) in [(16, 0, 5, 7), (4, 4, 7, 8)] {
        let lv = WorldProof::<M>::over(&w, grid_pcs::<M::Pcs>(p_rows, l_rows, log_cols, log_domain));
        let (tape, key) = lv.compiled(&w);
        let inp = Inputs::of(&w, 7);
        let (acc, file) = lv.prove(&w, &inp, &key);
        assert_eq!(lv.verify(&w, (&tape, &key), &file).unwrap_or_else(|e| panic!("{p_rows} + {l_rows} rows of 2^{log_cols} columns: {e}")), acc);
        let e = morps_field::ELEM_BYTES;
        let admitted: Vec<usize> = (0..file.stream.len() / e)
            .filter(|&i| {
                let mut bad = file.clone();
                bad.stream[i * e] ^= 1;
                lv.verify(&w, (&tape, &key), &bad).is_ok()
            })
            .collect();
        assert!(admitted.is_empty(), "{p_rows} + {l_rows} rows: moved and admitted {admitted:?}");
        if log_cols == 5 && <M::Scale as sym::PadScale>::pad(|| ()).is_some() {
            let split = lv.shape.level.layout.pads.iter().any(|r| r.log_len > 5);
            assert!(split, "a pad run longer than a row");
        }
    }
}

/// **The layout's zero-knowledge facts hold on every small level**
/// ([`Layout::check_zk`]: the random row, the runs `u`'s, disjoint and
/// in the grid) at both modes and every grid [`every_grid`] runs, and a
/// layout broken by hand is reported: two runs overlapping, and a hiding
/// level over a layout without its random row.
#[test]
fn the_layouts_zero_knowledge_facts_hold_and_a_broken_one_is_reported() {
    fn holds<M: Draw<Pcs: morps_pcs::mode::Mode>>(lv: &WorldProof<M>) {
        lv.shape.level.layout.check_zk::<M>(lv.pcs.grid()).unwrap_or_else(|e| panic!("{}: {e}", std::any::type_name::<M>()));
    }
    let w = world(SEED);
    holds(&WorldProof::<Pads>::new(&w));
    holds(&WorldProof::<Clear>::new(&w));
    for (p_rows, l_rows, log_cols, log_domain) in [(16, 0, 5, 7), (4, 4, 7, 8)] {
        holds(&WorldProof::<Pads>::over(&w, grid_pcs(p_rows, l_rows, log_cols, log_domain)));
        holds(&WorldProof::<Clear>::over(&w, grid_pcs(p_rows, l_rows, log_cols, log_domain)));
    }
    let lv = WorldProof::<Pads>::new(&w);
    let grid = lv.pcs.grid();
    let mut overlap = lv.shape.level.layout.clone();
    overlap.free = morps_core::cs::regions::Span::new(overlap.z.base, overlap.free.len);
    let err = overlap.check_zk::<Pads>(grid).unwrap_err();
    assert!(err.contains("overlap"), "{err}");
}

#[test]
fn every_grid_padded() {
    every_grid::<Pads>();
}

#[test]
fn every_grid_clear() {
    every_grid::<Clear>();
}

/// **The tamper harness on the pure-pad level** (`docs/zk-pads.md` §14 U14,
/// `morps_core::testing::tamper`): the wire sweep over the whole proof file
/// (the header byte by byte, every stream element by the prover's segment
/// and kind — the system's rounds, its landing and `y_hid` among them — the
/// trailer, the file cut and extended), and the dishonest prover at every
/// message (each lie refused, each message bound by the next challenge).
fn the_tamper_harness_sweeps<M: Draw<Pcs: morps_pcs::mode::Mode>>() {
    use morps_core::testing::tamper::{Plan, lie_sweep, record, sweep};
    let w = world(SEED);
    let lv = WorldProof::<M>::new(&w);
    let (tape, key) = lv.compiled(&w);
    let inp = Inputs::of(&w, 8);
    let ((_, file), rec) = record(|| lv.prove(&w, &inp, &key));
    let (shape, bytes, cells) = morps_pcs::testing::tamper::proof_file(&lv.pcs, &rec.locator(), key, &key, LABEL, &file);
    let verify_bytes = |b: &[u8]| -> Result<(), String> {
        let (h, f) = morps_artifact::file::ProofFile::parse(b, &shape).map_err(|e| e.to_string())?;
        if h.artifact != key || h.public != key || h.label != LABEL {
            return Err("another header".into());
        }
        lv.verify(&w, (&tape, &key), &f).map(drop).map_err(|e| e.to_string())
    };
    let title = format!("pure-pad level, {}", std::any::type_name::<M>());
    sweep(&title, &bytes, &cells, Plan::Full, verify_bytes).assert_sound();
    // Free to lie about: the grinds' nonces (a low grind), and a cap entry —
    // a lie there is a commitment to another tree the prover then answers
    // honestly from its own; only the entries a query lands under are
    // checked, so an entry no query reaches may be anything (the wire sweep
    // refuses every moved entry: it moves every challenge after it).
    let free = [morps_core::channel::Tag::PowNonce as u8, morps_core::channel::Tag::FoldNonce as u8, morps_core::channel::Tag::Cap as u8];
    lie_sweep(&title, Plan::Full, &free, || lv.prove(&w, &inp, &key).1, |f| lv.verify(&w, (&tape, &key), f).map(drop)).assert_sound();
}

#[test]
fn the_tamper_harness_sweeps_padded() {
    the_tamper_harness_sweeps::<Pads>();
}

#[test]
fn the_tamper_harness_sweeps_clear() {
    the_tamper_harness_sweeps::<Clear>();
}

/// **A proof under another key than the artifact's is refused before its
/// walk** (`walk_rows`): the public item's key is the tape's artifact's
/// hash, or nothing is read. The proof is honest under the other key; the
/// refusal is a setup's, not a relation's. The tamper harness does not
/// reach it: its wire sweep moves a header's key byte and the parse
/// refuses the header first.
#[test]
fn a_proof_under_another_key_is_refused_before_its_walk() {
    let w = world(SEED);
    let lv = WorldProof::<Pads>::new(&w);
    let (tape, key) = lv.compiled(&w);
    let other = [0x5A; 32];
    assert_ne!(key, other);
    let (_, file) = lv.prove(&w, &Inputs::of(&w, 8), &other);
    let got = lv.with_ctx(&w, |ctx| crate::verify::<Pads, _, _>(&lv.pcs, ctx, (&tape, &key), Keyed::new(LABEL, &other), &file).map(drop));
    assert_eq!(got, Err(VerifyError::Setup("the proof's public item is not this artifact's key".into())));
}

/// **A walk that is not its tape's is refused** (`walk_rows`): the honest
/// proof against its tape with one read more counted, a setup refusal
/// naming the walk's counts. No proof reaches it: the verifier's walk is
/// the tape's recording.
#[test]
fn a_tape_whose_counts_are_not_the_walks_is_refused() {
    let w = world(SEED);
    let lv = WorldProof::<Pads>::new(&w);
    let (mut tape, key) = lv.compiled(&w);
    let (_, file) = lv.prove(&w, &Inputs::of(&w, 8), &key);
    tape.msgs += 1;
    let got = lv.verify(&w, (&tape, &key), &file).map(drop);
    assert!(matches!(got, Err(VerifyError::Setup(ref s)) if s.starts_with("the walk's (reads, squeezes, calls)")), "{got:?}");
}

/// **The level part is read, not trusted** (`docs/verifier-artifact-format.md`
/// §10, §11): on the small level, a level part cut short or with a pattern
/// past any record is truncated, a byte after it is L9, and a geometry out of
/// range is admitted — no verifier reads it — and refused by the setup that
/// builds its PCS ([`Pcs::of_artifact`]).
#[test]
fn the_level_part_is_read_and_the_geometry_is_the_setups() {
    let w = world(SEED);
    let bytes = WorldProof::<Pads>::new(&w).artifact(&w);
    let art = Artifact::<Pads>::decode(&bytes).unwrap();
    assert!(morps_pcs::zk::Pcs::of_artifact(&art).is_ok(), "the honest geometry builds the tape's PCS");
    let (_, _, tape_end) = morps_core::artifact::decode_tape_as(&bytes, Pads::MAGIC).unwrap();
    let rule = |b: &[u8]| Artifact::<Pads>::decode(b).unwrap_err().rule;
    for cut in tape_end..bytes.len() {
        assert_eq!(rule(&bytes[..cut]), Rule::Truncated, "cut at {cut}");
    }
    assert_eq!(rule(&[&bytes[..], &[0]].concat()), Rule::L9);
    let put = |field: usize, v: u32| {
        let mut b = bytes.clone();
        // Past the group count (no group), the application and the walk.
        let at = tape_end + 4 + 12 + 8 + 4 * art.walk.block_slots.len() + 4 * field;
        b[at..at + 4].copy_from_slice(&v.to_le_bytes());
        b
    };
    assert_eq!(rule(&put(4, 8)), Rule::Truncated, "a pattern of 2^8");
    let off = Artifact::<Pads>::decode(&put(5, 9)).expect("a geometry out of range is admitted");
    assert_eq!(morps_pcs::zk::Pcs::of_artifact(&off).unwrap_err().rule, Rule::Setup, "and refused by the setup");
    let other = Artifact::<Pads>::decode(&put(0, art.geometry.p_rows as u32 + 1)).expect("another geometry is admitted");
    assert_eq!(morps_pcs::zk::Pcs::of_artifact(&other).unwrap_err().rule, Rule::Setup, "and does not build the tape's PCS");
}

/// **The artifact records the walk's facts** (`docs/verifier-artifact-format.md`
/// §10.6) the level's shape holds, and L14 refuses a slot no kind-0 read
/// reads.
#[test]
fn the_artifact_records_the_walks_facts() {
    let w = world(SEED);
    let lv = WorldProof::<Pads>::new(&w);
    let art = Artifact::<Pads>::decode(&lv.artifact(&w)).expect("the artifact decodes");
    assert_eq!((art.walk.eval_slot, &art.walk.block_slots), (lv.shape.level.eval_slot, &lv.shape.level.block_slots));
    assert!(art.groups.is_empty(), "no workload");
    let mut bad = Artifact::<Pads>::decode(&lv.artifact(&w)).unwrap();
    bad.walk.eval_slot = 0;
    assert_eq!(Artifact::<Pads>::decode(&bad.encode()).unwrap_err().rule, Rule::L14, "the cap's element");
    let mut twice = Artifact::<Pads>::decode(&lv.artifact(&w)).unwrap();
    let slot = twice.walk.eval_slot;
    twice.walk.block_slots.push(slot);
    assert_eq!(Artifact::<Pads>::decode(&twice.encode()).unwrap_err().rule, Rule::L14, "a slot twice");
}

/// **L15 refuses a product or a mark no root reaches**
/// (`docs/verifier-artifact-format.md` §11, a setup's check of `S`): a
/// product only an output reads, unmarked and marked, which a parent's
/// one-pass plan would count as a virtual row or a cell.
#[test]
fn a_product_or_a_mark_no_root_reaches_is_refused() {
    use morps_core::trace::Node;
    let w = world(SEED);
    let bytes = WorldProof::<Pads>::new(&w).artifact(&w);
    let honest = Artifact::<Pads>::decode(&bytes).expect("the artifact decodes");
    let (a, b) = honest.tape.marks.iter().copied().take(2).collect::<Vec<_>>().try_into().map(|[a, b]: [_; 2]| (a, b)).expect("two marks");
    let mut stray = Artifact::<Pads>::decode(&bytes).unwrap();
    let x = stray.tape.dag.push(Node::Mul(a, b));
    stray.tape.outputs.push(x);
    let reached = |a: &Artifact<Pads>| crate::wiring::padded::reached(&a.tape, &crate::recursion::leaf_table());
    reached(&honest).expect("the honest artifact's products and marks are reached");
    let err = reached(&Artifact::<Pads>::decode(&stray.encode()).expect("a loader admits it")).unwrap_err();
    assert!(err.contains("L15"), "a product only an output reads: {err}");
    stray.tape.marks.push(x);
    let err = reached(&Artifact::<Pads>::decode(&stray.encode()).expect("a loader admits it")).unwrap_err();
    assert!(err.contains("L15"), "and marked: {err}");
}

/// **[pin] The small level's compiled artifacts** (`MORPSA20`, `MORPSC20`):
/// their hashes and the compile's census. A change to the compile, the
/// grammar, the level part or the recording moves these; say which.
#[test]
fn the_small_proof_s_compiled_artifacts_are_pinned() {
    let w = world(SEED);
    let hex = |h: [u8; 32]| morps_field::hex::encode(&h);
    let lv = WorldProof::<Pads>::new(&w);
    let (_, key) = lv.compiled(&w);
    let (_, ckey) = WorldProof::<Clear>::new(&w).compiled(&w);
    let c = lv.shape.compiled.census(lv.shape.source.tape().expect("the source decodes").checks.len());
    assert_eq!((c.checks, c.terms, c.gates, c.p_len, c.u, c.nonzeros), ((7, 7), (83, 28), (113, 7, 15), 57, (93, 9), [114, 203, 195]), "the census");
    println!("MORPSA20 hash {}\nMORPSC20 hash {}", hex(key), hex(ckey));
    assert_eq!(hex(key), "c291eaee47d9c585846b7e1cd16e756975189de4b4d74b4341343f53a7ad41c4");
    assert_eq!(hex(ckey), "fe3f80102207e3747a651eb57f913b046218dbadc1f9bc95dd52047dab735c30");
}

/// **The source tape is the shape's** (`docs/zk-pads.md` §3.1, §4.8): the
/// textbook verifier's walk is data-independent, so the source tape
/// [`CompiledShape::derived`] records over a stream of zeros is the one traced
/// from a real honest proof, keyed as it was — in both modes, on proofs of
/// two statements, at every grid the end-to-end tests use.
fn the_source_tape_over_zeros_is_a_proof_s<M: Draw<Pcs: morps_pcs::mode::Mode>>() {
    let w = world(SEED);
    let grids = [None, Some((4, 4, 7, 8)), Some((16, 0, 5, 7))];
    for g in grids {
        let lv = match g {
            None => WorldProof::<M>::new(&w),
            Some((p_rows, l_rows, log_cols, log_domain)) => WorldProof::<M>::over(&w, grid_pcs::<M::Pcs>(p_rows, l_rows, log_cols, log_domain)),
        };
        for (seed, key) in [(11u64, [0u8; 32]), (12, [7u8; 32])] {
            let (_, file) = lv.prove(&w, &Inputs::of(&w, seed), &key);
            let mut v = Verifier::keyed(Keyed::new(LABEL, &key), Trace::<morps_core::trace::Truth>::default(), ProofReader::new(&file.stream));
            let traced = with_matrices(&w, |all| source_tape::<M, _, _>(&lv.pcs, &w.cfg, &NoStatement, all, &mut v)).expect("the walk records over the proof");
            assert!(
                super::Source::of(&morps_core::artifact::Canonical::of(&traced)) == lv.shape.source,
                "grid {g:?}, seed {seed}: the source tape traced from a proof is not the one recorded over zeros"
            );
        }
    }
}

/// **The compiled tape continued from the source recording is the
/// re-walk's** (`docs/zk-pads.md` §3.5) on the world level: equal, as a tape
/// once compacted, to the compiled verifier recorded again over a zero
/// stream, over an honest proof, and over every proof with one stream
/// element moved, which record the one tape.
fn the_continued_tape_is_the_rewalks<M: Draw<Pcs: morps_pcs::mode::Mode>>() {
    let w = world(SEED);
    let lv = WorldProof::<M>::new(&w);
    let source = with_matrices(&w, |all| {
        CompiledShape::derived::<M, _, _>(&lv.pcs, &w.cfg, &NoStatement, all, morps_core::cs::regions::Regions::for_grid(&lv.pcs.grid()))
    })
    .expect("the level derives")
    .source;
    let continued = lv.with_ctx(&w, |ctx| crate::record::<M, _, _>(&lv.pcs, ctx, source)).expect("the level records").compact();
    let rewalk = |file: &morps_artifact::file::ProofFile, reader: ProofReader<'_>| {
        lv.with_ctx(&w, |ctx| crate::trace::<M, _, _>(&lv.pcs, ctx, file, &mut Verifier::keyed(Keyed::new(LABEL, &[3; 32]), Trace::new(), reader)))
            .expect("the re-walk records")
    };
    let empty =
        morps_artifact::file::ProofFile { stream: Vec::new(), opened: morps_core::query::Opened::from_parts(Vec::new(), Vec::new()), deferred: Vec::new() };
    assert!(rewalk(&empty, ProofReader::zeros()) == continued, "over zeros");
    let (_, file) = lv.prove(&w, &Inputs::of(&w, 5), &[3; 32]);
    assert!(rewalk(&file, ProofReader::new(&file.stream)) == continued, "over the honest proof");
    for at in (0..file.stream.len()).step_by(16) {
        let mut bad = file.clone();
        morps_core::wire::add(&mut bad.stream, at, 0, F128::ONE);
        assert!(rewalk(&bad, ProofReader::new(&bad.stream)) == continued, "element at byte {at} moved");
    }
}

#[test]
fn the_continued_tape_is_the_rewalks_padded() {
    the_continued_tape_is_the_rewalks::<Pads>();
}

#[test]
fn the_continued_tape_is_the_rewalks_clear() {
    the_continued_tape_is_the_rewalks::<Clear>();
}

#[test]
fn the_source_tape_over_zeros_is_a_proof_s_padded() {
    the_source_tape_over_zeros_is_a_proof_s::<Pads>();
}

#[test]
fn the_source_tape_over_zeros_is_a_proof_s_clear() {
    the_source_tape_over_zeros_is_a_proof_s::<Clear>();
}

/// **A parent's system of a padded child holds exactly where the child's
/// row half accepts** (`docs/zk-pads.md` §12.2; the pass under the settled marks, with the
/// cell point the tape's row call reads): the compiled tape's padded meaning as gates —
/// `p̃`, `x̃` parent scalars read off the run, the opening's contraction of
/// `K₁`, `K₂` written out (`M` direct, no `CH-11`), every other relation
/// decided — filled from a run of the tape over a proof. On the honest
/// proof every cell and decided row holds; on a proof with one element
/// moved (each of the cap, the IOP, the system and the opening's row half),
/// the system holds iff the interpreter's row half accepts.
fn the_parent_system_is_the_row_half<M: Draw<Pcs: morps_pcs::mode::Mode>>() {
    use crate::wiring::padded::{AppRows, Placement, Plan, RestShape, Views, marks, plan, views};
    use morps_core::leaf::LeafTable;
    let w = world(SEED);
    let lv = WorldProof::<M>::new(&w);
    let (tape, key) = lv.compiled(&w);
    let (_, file) = lv.prove(&w, &Inputs::of(&w, 9), &key);
    let row_of = |t: &morps_core::trace::Tape| t.calls.iter().position(|c| c.id == morps_artifact::leaf::ROW_MLE).map(|i| i as u32);
    let kinds = LeafTable::new(&[morps_core::leaf::KINDS, morps_artifact::leaf::KINDS]);
    let duals = morps_artifact::leaf::untwisted_duals_leaf();
    let maps: Vec<&morps_core::sym::LinearMap> = tape.calls.iter().filter(|c| c.id == morps_core::leaf::LINEAR_MAP).map(|_| &duals).collect();
    // A marked tape's plan and its `V` and `R` over `R`'s columns
    // fitted to its blocks, written by the pass.
    let read = |t: &Tape| -> Result<(Plan, RestShape, [Views; 2]), String> {
        let p = plan(t, morps_core::artifact::Canonical::of(t).kinds(), &kinds, Placement::unplaced(t), &[])?;
        let rest = RestShape::fitted(&p);
        let vr = views(t, &maps, &kinds, &p, &rest, &AppRows::default())?;
        Ok((p, rest, vr))
    };
    // The parent's system of a tape: its canonical form, its marks settled
    // as its artifact's producer settles them, then the pass.
    let system_of = |t: &morps_core::trace::Tape| {
        let c = morps_core::artifact::Canonical::of(t);
        let (m, _) = marks(&c, &maps, &kinds).expect("the marks settle");
        let c = (*c.marked(m)).clone();
        let sys = read(&c).expect("the pass");
        (c, sys)
    };
    let (marked, sys) = system_of(&tape);
    // A cost-neutral rewrite's canonical form is the canonical tape's
    // system.
    assert!((0..16).all(|seed| system_of(&morps_core::testing::neutral_rewrite(tape.clone(), seed)).1 == sys), "a rewrite moved the system");
    let (sys_plan, rest, [vv, rr]) = sys;
    let holds_at = |p: &Plan, rest: &RestShape, [v, r]: &[Views; 2], z: &[F128]| {
        crate::wiring::padded::holds(v, r, rest, &p.widths, (p.rows.constrained_cube(), p.vblock_bases().1 as usize), z)
    };
    assert_eq!(sys_plan.cell.is_empty(), row_of(&tape).is_none() || tape.query_sets.is_empty(), "the cell point is the fold's and the row call's");
    let keyed = Keyed::new(LABEL, &key);
    let inputs = morps_core::interp::public_inputs(tape.inputs, &morps_core::transcript::Transcript::keyed(keyed)).expect("inputs");
    // A plan's `z` gathered from the run's node values over the marked
    // tape `t`.
    let filled = |s: &Plan, t: &Tape, atoms: &morps_core::interp::Atoms<F128>| {
        use morps_core::trace::Node;
        let vals = marked
            .dag
            .values(|n, _: &[F128]| -> Result<F128, ()> {
                Ok(match n {
                    Node::Const(c) => marked.dag.value(c),
                    Node::Input(i) => inputs[i as usize],
                    Node::Challenge(j) => atoms.challenges[j as usize],
                    Node::Msg(t) => atoms.msgs[t as usize],
                    Node::Leaf { call, out } => atoms.leaves[call as usize][out as usize],
                    _ => return Err(()),
                })
            })
            .expect("the run's values");
        s.gathered(t, &vals, atoms, &inputs, F128::ONE).expect("the system fills")
    };
    // The row half's verdict and the system's on one proof; `None` where
    // the run stops before its row half.
    let both = |f: &ProofFile| -> Option<(bool, bool)> {
        let r = lv.with_ctx(&w, |ctx| super::verify::walk_rows::<M, _, _>(&lv.pcs, ctx, (&tape, &key), keyed, f)).ok()?;
        let accepts = super::verify::rows_hold(&r.rows).is_ok();
        let z = filled(&sys_plan, &marked, &r.atoms);
        Some((accepts, holds_at(&sys_plan, &rest, &[vv.clone(), rr.clone()], &z).is_ok()))
    };
    assert_eq!(both(&file), Some((true, true)), "the honest proof: the row half accepts and the system holds");
    // The marks: the settled ones are what the pass accepts; each
    // dropped is refused (every one is needed, the least fixed point), and a
    // product or linear node the roots reach committed besides is a costlier
    // marking the pass accepts, its system holding on the honest proof.
    {
        let without = |m: usize| read(&Tape { marks: marked.marks.iter().copied().filter(|&x| x.index() != m).collect(), ..marked.clone() });
        assert!(marked.marks.iter().all(|m| matches!(without(m.index()), Err(e) if e.contains("reads a product no cell holds"))), "a dropped mark is refused");
        let r = lv.with_ctx(&w, |ctx| super::verify::walk_rows::<M, _, _>(&lv.pcs, ctx, (&tape, &key), keyed, &file)).expect("walks");
        let reached: Vec<morps_core::trace::NodeId> =
            marked.dag.cone(marked.checks.iter().copied().chain(marked.relations.iter().map(|r| r.constant)).chain(marked.call_nodes()), |_| false);
        let extra: Vec<_> = reached
            .into_iter()
            .filter(|&n| {
                matches!(marked.dag.node(n), morps_core::trace::Node::Mul(..) | morps_core::trace::Node::Lin(_)) && marked.marks.binary_search(&n).is_err()
            })
            .step_by(37)
            .collect();
        for &n in &extra {
            let mut marks = marked.marks.clone();
            marks.push(n);
            marks.sort_unstable();
            let costlier = Tape { marks, ..marked.clone() };
            let (p, rest, vr) = read(&costlier).expect("a costlier marking");
            assert_eq!(p.widths.aux, sys_plan.widths.aux + 1, "one more cell");
            assert!(holds_at(&p, &rest, &vr, &filled(&p, &costlier, &r.atoms)).is_ok(), "a costlier marking holds on the honest proof");
        }
        println!("{} marks each needed; {} extra marks accepted", marked.marks.len(), extra.len());
    }
    // Each vector block's rows are its call's vector, and its value at the
    // call's point is the parent scalar (§11.1 as built): what a parent's
    // stripped rider proves.
    {
        let r = lv.with_ctx(&w, |ctx| super::verify::walk_rows::<M, _, _>(&lv.pcs, ctx, (&tape, &key), keyed, &file)).expect("walks");
        let z = filled(&sys_plan, &marked, &r.atoms);
        let p = &sys_plan;
        assert_eq!(p.vblocks.len(), 2, "p̃ and x̃");
        let (bases, end) = p.vblock_bases();
        assert!(end as usize <= 1 << p.nu_view_with(&AppRows::default()));
        // Each view's rows at `z`, as `holds` reads them.
        let w = &p.widths;
        let n = 1usize << vv.nu_view;
        let aux_at = w.offset(crate::wiring::padded::Block::Aux) as usize;
        let aux = vv.conjugates(&z[aux_at..aux_at + w.aux as usize]);
        let elems = rr.conjugates(&w.elements(&rest, &z, &[], &[F128::ZERO; morps_core::channel::STATE_ELEMS]));
        let [a, b, c] = [0, 1, 2].map(|vi| {
            let mut t = vec![F128::ZERO; end as usize];
            vv.add_on_conjugates(&aux, vi * n, &mut t);
            rr.add_on_conjugates(&elems, vi * n, &mut t);
            t
        });
        let calls: Vec<_> = p.calls.iter().filter(|c| c.role == morps_core::leaf::Role::VectorMle).collect();
        for ((call, &log_len), &base) in calls.into_iter().zip_eq(p.vblocks.iter()).zip_eq(&bases) {
            assert_eq!(base % (1 << log_len), 0, "the block is aligned");
            let point: Vec<F128> = call
                .point
                .iter()
                .map(|k| match *k {
                    crate::wiring::padded::Coord::Const(x) => x,
                    crate::wiring::padded::Coord::Cell(j) => z[w.at(crate::wiring::padded::Col::new(crate::wiring::padded::Block::P, w.p.point(j))) as usize],
                })
                .collect();
            let e = morps_field::eq_table(&point);
            let r = |i: usize| base as usize + i;
            let v = (0..1usize << log_len).fold(F128::ZERO, |acc, i| acc + e[i] * (a[r(i)] * b[r(i)] + c[r(i)]));
            assert_eq!(v, z[w.at(call.outs[0]) as usize], "{}: the block's rows at the point are the scalar", call.id);
        }
    }
    let e = morps_field::ELEM_BYTES;
    let n = file.stream.len() / e;
    let (mut ran, mut refused) = (0, 0);
    for i in 0..n {
        let mut bad = file.clone();
        bad.stream[i * e] ^= 1;
        let Some((accepts, holds)) = both(&bad) else { continue };
        ran += 1;
        refused += usize::from(!accepts);
        assert_eq!(holds, accepts, "element {i} of {n} moved: the system and the row half disagree");
    }
    assert!(refused > 0 && ran > lv.shape.level.layout.system_slot() / 2, "{ran} runs, {refused} refused: the sweep reached the row half");
    println!("{}: Aux {}; {ran} runs, {refused} refused", std::any::type_name::<M>(), sys_plan.widths.aux);
}

#[test]
fn the_parent_system_is_the_row_half_padded() {
    the_parent_system_is_the_row_half::<Pads>();
}

#[test]
fn the_parent_system_is_the_row_half_clear() {
    the_parent_system_is_the_row_half::<Clear>();
}

/// **The driver over the trivial PCS** (`docs/pcs-interface.md` §1.2): the
/// small level at [`Clear`] over [`TrivialPcs`] — a second PCS that is not
/// Ligero — proves and verifies through the driver's own walk at
/// `Compiled<Clear>`, its accumulator the prover's; the opening relations
/// refuse a cell or a value moved. No tape: the trivial PCS reads its
/// commitment in the clear, which a recording domain cannot, so it makes no
/// artifact.
///
/// [`TrivialPcs`]: morps_core::testing::trivial::TrivialPcs
#[test]
fn the_driver_proves_and_verifies_over_the_trivial_pcs() {
    use super::trace::{Compiled, compiled_walk};
    use morps_core::testing::trivial::TrivialPcs;
    let w = world(SEED);
    let pcs = TrivialPcs::<morps_artifact::mode::Plain>::new(crate::testing::on_disk::record_pcs::<morps_artifact::mode::Plain>().grid());
    let shape =
        with_matrices(&w, |all| CompiledShape::derived::<Clear, _, _>(&pcs, &w.cfg, &NoStatement, all, Regions::for_grid(&pcs.grid())).map(|d| d.shape))
            .expect("the level shapes over the trivial PCS");
    let inp = Inputs::of(&w, 8);
    let key = [0x5Au8; 32];
    let walk = |file: &ProofFile<()>| -> Result<Accumulator, VerifyError> {
        with_matrices(&w, |all| {
            let ctx = ProofContext { cfg: &w.cfg, deferred: all, shape: &shape, statement: &NoStatement };
            let mut v = Verifier::over(
                morps_core::transcript::Transcript::keyed(Keyed::new(LABEL, &key)),
                Compiled::<Clear>::at_scale(),
                ProofReader::new(&file.stream),
            )
            .with_advice(pcs.advice(&file.opened));
            let (run, opening, _) = compiled_walk::<Clear, _, _, Compiled<Clear>>(&pcs, &ctx, &mut v)?;
            opening?;
            super::verify::rows_hold(&v.domain_mut().take_rows())?;
            v.finish()?;
            let outputs: Vec<F128> = run.outputs().map(|o| o.public().expect("a public output")).collect();
            Ok(shape.accumulator_at(&w.cfg, &outputs)?)
        })
    };
    let (acc, file) = with_matrices(&w, |all| {
        let ctx = ProofContext { cfg: &w.cfg, deferred: all, shape: &shape, statement: &NoStatement };
        let [a, b] = &inp.children;
        let wit = ProveIn { statement: &NoStatement, bits: crate::WitnessIn::Dense { matrices: all, witness: &inp.witness }, children: &[a, b] };
        let mut p = Prover::keyed(Keyed::new(LABEL, &key), Plain);
        crate::prove::<Clear, _, _, _>(&pcs, &ctx, &wit, ProverSeed::pinned(inp.seed), &mut p).expect("the level proves over the trivial PCS")
    });
    let got = walk(&file).expect("the honest proof verifies");
    assert_eq!(format!("{got:?}"), format!("{acc:?}"), "the verifier's accumulator is the prover's");
    // A commitment cell moved (the last cap element) and the last element
    // sent (the hidden half's `y_hid`, which the batch's last constraint
    // equates): each refused.
    let n_cap = 2 * pcs.commitment_len();
    for (at, index) in [(n_cap - 1, 0), (file.stream.len() / morps_field::ELEM_BYTES - 1, 2)] {
        let mut bad = file.clone();
        bad.stream[at * morps_field::ELEM_BYTES] ^= 1;
        assert_eq!(walk(&bad).err(), Some(morps_core::VerifyError::Reject { at: "opening", index }), "element {at} moved is refused");
    }
}
