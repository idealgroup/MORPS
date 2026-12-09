//! **The deployed shape is at rate 1/64 whatever the witness.**
//!
//! The deployed proof's Ligero rate is fixed at 1/64 (owner decision): the domain is sixty-four times the committed
//! columns ([`morps_snark::recursion::finder::DEPLOYED_LOG_INV_RATE`]), and the search
//! chooses only the rows.
//!
//! What it holds: from 90% to 110% of the deployed workload, in 1%
//! steps, the dense search resolves, at the pinned rate,
//! over a full-width region whose columns are a power of two. The true
//! rate, message length over domain, is a little above 1/64 under
//! `Hiding` (the mask's columns are in the message) and is printed. It
//! searches shapes only; nothing is proved.

use morps_iop::keccak::classes::TRANSCRIPT;
use morps_iop::keccak::dense::DenseLayout;
use morps_iop::keccak::sponge::{HashClass, layout};
use morps_snark::recursion::finder::{DEPLOYED_LOG_INV_RATE, dense_search_opts, deployed_shape_with, find_case_over, slot_census};

/// The sweep, in percent of the deployed workload.
const PERCENTS: std::ops::RangeInclusive<usize> = 90..=110;

/// `n` scaled by `pct` percent, rounded, and at least one.
fn scaled(n: usize, pct: usize) -> usize {
    ((n * pct + 50) / 100).max(1)
}

/// **The deployed workload's dense layout at `pct` percent**: every
/// class with more than one hash has its count scaled, and so does the
/// transcript's block count, the cap's blocks among them.
fn dense_at(base: &morps_iop::keccak::sponge::Layout, pct: usize) -> DenseLayout {
    let classes: Vec<HashClass> = base
        .classes
        .iter()
        .enumerate()
        .map(|(ci, r)| {
            let hashes = if r.real > 1 { scaled(r.real, pct) } else { r.real };
            let payload_len = if ci == TRANSCRIPT { scaled(r.blocks, pct) * morps_hash::MESSAGE_RATE } else { r.payload_len };
            HashClass { hashes, payload_len, tag: r.tag, salt: r.salt }
        })
        .collect();
    // The transcript's calls are the deployed one's, and every block past
    // them a one-block step of three elements.
    let t = &base.classes[TRANSCRIPT];
    let lay = layout(&classes);
    let step = morps_core::absorb::Block { input: morps_core::absorb::Input::Opens { slots: 5 }, side: 0 };
    let calls: Vec<_> = (0..lay.classes[TRANSCRIPT].blocks).map(|j| t.calls.get(j).copied().unwrap_or(step)).collect();
    DenseLayout::with_transcript(&lay.with_calls(TRANSCRIPT, &calls), TRANSCRIPT)
}

/// **Every deployed shape in the sweep is at rate 1/64**: from 90% to
/// 110% of the deployed workload, in 1% steps, the
/// dense search resolves; its domain is `2^DEPLOYED_LOG_INV_RATE` times
/// the committed columns; its region is full width, the columns a power
/// of two; and the true rate is no lower than the nominal one.
///
/// The slot count is the deployed census, scaled with the rest. At 100%
/// the sweep's layout and shape are the deployed ones.
#[test]
fn every_deployed_shape_is_at_rate_one_sixty_fourth() {
    let w = crate::workload::deployed();
    let mut failures = Vec::new();
    let found = find_case_over::<1, morps_artifact::mode::Pads>(w, w.children[0].aux().len()).expect("the deployed case");
    let c = found.case.over::<1, morps_artifact::mode::Pads>(w, &found.pcs);
    let slots = slot_census(&found.level.shape);

    for pct in PERCENTS {
        // The child verifier's `Aux` is committed before `D` at its
        // own size: the child is the same whatever the workload's.
        let dl = dense_at(&c.case.lowered.hashes.lay, pct).after_aux(c.case.unpack.dense.aux_cells());
        if pct == 100 {
            assert_eq!(dl, *c.case.unpack.dense, "the sweep's 100% layout is not the deployed one");
        }
        let shape = match deployed_shape_with::<morps_artifact::mode::Hiding>(&dense_search_opts(), &dl, scaled(slots, pct)) {
            Ok(s) => s,
            Err(e) => {
                failures.push(format!("{pct}%: no deployed shape: {e}"));
                continue;
            }
        };
        let r = &shape.grid;
        if pct == 100 {
            assert_eq!(
                (shape.rows, shape.log_domain, shape.n_queries),
                (found.shape.rows, found.shape.log_domain, found.shape.n_queries),
                "the sweep's 100% shape is not the deployed one"
            );
        }
        let l = shape.layout();
        let (msg, domain) = (l.msg_len(), l.codeword_len());
        eprintln!(
            "{pct:3}%: {} instances, {} run bits, {} slots; {} x {} region \
             (+{} L), rows {}, domain 2^{}, rate {msg}/{domain} = 1/{:.2}, {} queries, \
             {} verifier perms, {:.0} bytes",
            dl.instances(),
            dl.run_bits(),
            scaled(slots, pct),
            r.committed,
            r.wit_cols(),
            r.l_rows,
            shape.rows,
            shape.log_domain,
            domain as f64 / msg as f64,
            shape.n_queries,
            shape.costs().verifier_perms,
            shape.costs().proof_bytes,
        );
        let mut bad = Vec::new();
        if shape.log_domain != r.log_wit_cols + DEPLOYED_LOG_INV_RATE {
            bad.push(format!("domain 2^{} over 2^{} columns", shape.log_domain, r.log_wit_cols));
        }
        if l.wit_cols != r.wit_cols() {
            bad.push(format!("a {} of 2^{} column region, not full width", l.wit_cols, r.log_wit_cols));
        }
        if msg << DEPLOYED_LOG_INV_RATE < domain {
            bad.push(format!("true rate {msg}/{domain} below the nominal"));
        }
        if !bad.is_empty() {
            failures.push(format!("{pct}%: {}", bad.join("; ")));
        }
    }
    assert!(failures.is_empty(), "the deployed shape left rate 1/64:\n{}", failures.join("\n"));
}

/// **The deployed opening's soundness schedule** (`docs/pcs-interface.md`
/// §9): every class of the opening's challenges is worth at least the
/// 120-bit target, and the PCS the deployed case commits with carries the
/// schedule's grinds. The deployed proof's domain is `2^15` at a true rate a
/// little above 1/64: a BEEP fold round is worth 113.24 bits there
/// (`docs/beep-opening.md` §4.3), so each row round grinds 7 bits, and a
/// query is worth 2.674 bits: the 16-bit grind budget picks 39 queries,
/// 104.29 bits, and the schedule grinds the 16 bits they leave, so the
/// queries reach 120.29. (At `2^16`, `S₂`'s domain, a round is worth 112.23
/// and grinds 8: `fixed_point.rs`'s
/// `s2_the_schedule_is_the_soundness_records`.) The
/// shape the finder finds is the one the deployed proof is stated at
/// (`morps_snark::recursion::fixtures::deployed_shape`).
#[test]
fn the_deployed_schedule_reaches_the_target() {
    let w = crate::workload::deployed();
    let found = find_case_over::<1, morps_artifact::mode::Pads>(w, w.children[0].aux().len()).expect("the deployed case");
    assert_eq!(found.case.pcs, morps_snark::recursion::fixtures::deployed_shape(), "the finder's shape is not the deployed proof's stated one");
    let c = found.case.over::<1, morps_artifact::mode::Pads>(w, &found.pcs);
    let shape = &found.shape;
    for class in shape.challenge_classes() {
        eprintln!(
            "{:>12} × {:>2}: exceptional 2^{:.2}, grind {:>2}, worth {:.2} bits",
            class.name, class.count, class.exceptional_bits, class.grind, class.total
        );
        assert!(class.total >= shape.target, "{} is worth {:.2} bits, under {}", class.name, class.total, shape.target);
    }
    let queries = shape.challenge_classes()[4];
    assert!(queries.total < shape.target + 1.0, "the query grind is trimmed: {:.2} bits", queries.total);
    assert_eq!((shape.target, shape.log_domain, shape.grind), (120.0, 15, 16));
    assert_eq!((shape.n_queries, shape.query_grind, shape.fold_grind), (39, 16, 7));
    assert_eq!(c.pcs.grind(), morps_artifact::security::Grind::new(16, 7), "the PCS opens with the schedule's grinds");
}
