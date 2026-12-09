//! What a proof of the chain harness measures beside its shape ([`ProofStats`]):
//! its verifier's cost, its transcript and own `Aux`
//! by phase ([`Breakdown`]) and the objects its child owes claims on
//! ([`OwedRow`]). Measurement only: nothing here is read by a proof.

use super::*;
use crate::recursion::honest::{Below, ChildFiles};
use morps_core::cs::Pcs as _;
use morps_sumcheck::matrix::FoldMatrixProver;

/// **What a proof of the chain harness measures**, beside its shape.
#[derive(Clone, Debug)]
pub struct ProofStats {
    /// Permutations the native verifier runs.
    pub verify_perms: u64,
    /// The proof's wire size ([`proof_bytes`]).
    pub proof_bytes: usize,
    /// The proof's stream, bytes.
    pub stream_bytes: usize,
    /// The verifier's multiplications, off its compiled tape
    /// ([`morps_core::audit::audit_with_calls`]: the leaves' arguments, the `p` program among them, too).
    pub verifier_muls: usize,
    /// The verifier's own `Aux`, as its parent commits it: one cell a gate
    /// of its extraction in the padded meaning.
    pub own_aux: usize,
    /// The compile's census of its source tape (`docs/zk-pads.md` §4.4).
    pub compiled: crate::system::compile::Census,
    /// The grid's elements and the layout's end in them.
    pub cells: (usize, usize),
    /// The witness block's elements.
    pub witness_cells: usize,
    /// The committed block's cells (the SC consumer's, its children's
    /// stacked) and its aligned run.
    pub block: (usize, usize),
    /// The IOP's pads, the system's.
    pub pads: (usize, usize),
    /// The Fiat–Shamir blocks its transcript runs, through the opening:
    /// what its parent re-hashes as the transcript class.
    pub fs_blocks: usize,
    /// The outgoing accumulator: matrix claims, owed claims.
    pub acc: (usize, usize),
    /// The owed claims the level takes: the objects its child's calls read
    /// ([`crate::recursion::selector::RegionStatement::routes`]).
    pub owed_objects: usize,
    /// Of those, the ones joined, by route.
    pub joined: Vec<String>,
    /// **Its own `level.system`'s cubes** as its parent's SC consumer
    /// declares it.
    pub middle_dims: (usize, usize),
    /// Its transcript and its own verifier's `Aux`, by phase.
    pub breakdown: Breakdown,
    /// The objects its child owes claims on, one a row.
    pub owed: Vec<OwedRow>,
    /// Its SC consumer: wire field elements, committed block cells, `Z` cells
    /// and point cells (`docs/recursion.md` §3.2).
    pub sc: (usize, usize, usize, usize),
    /// Its owed folds of their own (one per cube no host takes): cubes,
    /// rounds, scalars.
    pub separate: (usize, usize, usize),
    /// The statement folds' one schedule (`docs/recursion.md`
    /// §5): folds, rounds, scalars, and the transcript blocks its rounds
    /// absorb ([`morps_sumcheck::fold::Schedule::blocks`]).
    pub schedule: (usize, usize, usize, usize),
    /// Its SC consumer's committed block, `2^lg_f` cells, which its opening
    /// reads as one tensor: `lg_f`.
    pub lg_f: usize,
}

impl<const K: usize, M: LevelMode> ChainProof<K, M> {
    /// What it measured ([`ProofStats`]): its native verifier run once more to
    /// count permutations, its tape decoded and audited, its transcript
    /// placed, its statement built again.
    ///
    /// # Panics
    ///
    /// If its parts do not rebuild, or its tape does not place.
    pub fn stats(&self) -> ProofStats {
        let public = self.w.public();
        let keyed = Keyed::new(&self.label, &public);
        let tape = &self.kept.artifact.tape;
        let (c, w, acc) = (&self.case, &self.w, &self.acc);
        let shape = self.compiled_shape();
        with_proof_parts(w, c, |pt| {
            let perms = morps_hash::perm_count();
            // Counted whatever the verdict: `Self::verify` gives that.
            let _ = crate::recursion::proof::verify_proof::<M>(&c.pcs, &pt.d, shape, (tape, &w.key), keyed, self.proof());
            let verify_perms = morps_hash::perm_count() - perms;
            let check = pt.d.check;
            let calls = c.owed_calls();
            let owed = owed_rows(w, c, check, tape);
            let joined = owed
                .iter()
                .filter_map(|o| match &o.handling {
                    Handling::Joined(name) => Some(name.clone()),
                    Handling::Contraction | Handling::Separate => None,
                })
                .collect();
            let image = morps_core::absorb::place(tape.transcript().map(|(_, e)| e), keyed);
            let fs_blocks = image.perms();
            let art = self.art.artifact();
            // The phase marks its verifier's recording passes over its proof.
            let mut tv = morps_core::channel::Verifier::keyed(keyed, morps_core::trace::Trace::new(), morps_core::wire::ProofReader::new(&self.proof().stream));
            let (_, marks) = morps_core::trace::with_marks(|| crate::recursion::proof::trace_proof::<M>(&c.pcs, &pt.d, shape, self.proof(), &mut tv));
            let breakdown = breakdown(tape, &marks, &image, &art.query, &self.child.plan);
            // Group 0's System step's shape (`sc`, `lg_f` are its); the
            // System steps' elements are every one's segment, to the
            // pipeline's.
            let sh = &c.case.lowered.systems()[0].sc.shape;
            let loc = morps_core::wire::Locator::new(&tape.schedule(), &marks.iter().map(|&(l, (events, _))| (l, events)).collect::<Vec<_>>());
            let segment = |mark: &str| loc.mark_at(mark).unwrap_or_else(|| panic!("the verifier passed no {mark}"));
            let sc_elements = (segment("v.stmt.pipeline") - segment("v.consumer.sc")) / morps_field::ELEM_BYTES;
            let sc = (sc_elements, sh.block_len(), sh.plan.widths.z as usize, sh.plan.widths.p.points as usize);
            let plan = check.owed_plan().expect("the owed plan");
            // No committed child hands the level claims on the middle
            // matrix: its child's claims are its SC consumer's.
            let sched = check.fold_schedule(0).expect("the folds' schedule");
            // The middle matrix's fold — every proof the harness makes has
            // an SC consumer — and one a cube.
            let schedule = (c.case.lowered.systems().len() + plan.folds.len(), sched.len(), sched.scalars(), sched.blocks());
            let separate =
                (plan.folds.len(), plan.folds.iter().map(|f| f.dims.0 + f.dims.1).sum(), plan.folds.iter().map(crate::recursion::owed::Cube::scalars).sum());
            let lay = &shape.level.layout;
            let bits = morps_field::PACKING;
            let stack = &shape.level.stack;
            ProofStats {
                verify_perms,
                proof_bytes: art.file_shape().ok().and_then(|f| f.proof_bytes(self.proof().opened.columns().len())).expect("the proof's size"),
                stream_bytes: self.proof().stream.len(),
                verifier_muls: morps_core::audit::audit_with_calls(tape).muls,
                own_aux: self.child.plan.widths.aux as usize,
                compiled: shape.compiled.census(shape.source.tape().expect("the level's source tape decodes").checks.len()),
                cells: (c.pcs.grid().packed_len(), lay.n_cells),
                witness_cells: lay.witness.end().div_ceil(bits),
                block: (lay.n_z, lay.z.len / bits),
                pads: (lay.n_iop, lay.u.system_pads()),
                fs_blocks,
                acc: (acc.claims.len(), acc.owed.len()),
                owed_objects: calls.len(),
                joined,
                middle_dims: (stack.matrix().nu_rows(), stack.matrix().nu_cols()),
                breakdown,
                owed,
                sc,
                separate,
                schedule,
                lg_f: sh.rest.lg_f,
            }
        })
    }
}

/// The segment a verifier phase mark opens ([`Breakdown`]), by name.
fn segment(label: &str) -> Option<&'static str> {
    Some(match label {
        "v.level.statement" | "v.stmt.consumers" => "statement setup",
        "v.consumer.query" => "Query",
        "v.consumer.path" => "Path",
        "v.consumer.sc" => "Sc head",
        "v.sc.rounds" => "Sc rounds (part, shared, landing, view)",
        "v.sc.short" => "Sc short sumcheck",
        "v.stmt.pipeline" | "region.fixed" => "fixed-bytes claims",
        "region.select.preimages" => "Preimages selector",
        "region.split" | "region.x_value" => "split",
        "region.select.hashes" => "Hashes selector",
        "region.chain" => "chain χ layers",
        "v.chain.witness" => "witness layer",
        "v.chain.accum" | "region.out" => "map accumulation (+ joined)",
        "v.stmt.folds" => "statement folds, one schedule",
        "v.stmt.end" => "statement end",
        "v.level.lincheck" => "level lincheck",
        "v.level.fold" => "level fold",
        "v.level.end" => "opening: ring switch",
        _ => return None,
    })
}

/// **One segment of a level's transcript and of its own verifier's `Aux`.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    /// The phase.
    pub name: &'static str,
    /// Its transcript blocks.
    pub blocks: usize,
    /// The challenges its verifier squeezes (a block per two in a phase that
    /// absorbs nothing).
    pub challenges: usize,
    /// The `Aux` gates of the level's own verifier first computable in this
    /// segment: each gate at the latest transcript block any cell it reads
    /// depends on.
    pub aux: usize,
}

/// A level's transcript and its own verifier's `Aux`, by phase. The blocks
/// are cut at the verifier's phase marks (the first block a phase opens, by
/// its first absorbed element or squeeze), then the opening's runs. An `Aux`
/// gate is placed at the latest block it depends on: a `Msg` slot at its
/// block, a `Ch` cell at the block its squeeze follows, a `Z` or `P` cell at
/// its call's inputs, an `Aux` cell at its gate's.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Breakdown {
    /// The segments, in transcript order, one a name.
    pub segments: Vec<Segment>,
}

impl Breakdown {
    /// The segment of `name`, or zeros.
    pub fn get(&self, name: &str) -> (usize, usize) {
        self.segments.iter().find(|s| s.name == name).map_or((0, 0), |s| (s.blocks, s.aux))
    }
}

/// The segment cuts of a level's transcript ([`Breakdown`]): each cut's
/// segment, its first block and the tape's events there, and each block's
/// cut.
fn cut_blocks(
    tape: &morps_core::trace::Tape,
    marks: &[(&'static str, (usize, usize))],
    image: &morps_core::absorb::Image,
    opening: &morps_core::query::QuerySet,
) -> (Vec<(&'static str, usize, usize)>, Vec<usize>) {
    use morps_core::absorb::{elements, squeezes};
    use morps_core::trace::Event;
    let perms = image.perms();
    let events = &tape.schedule();
    // The first block a phase opening at event `n` spends: its first
    // absorbed element's, or its first squeeze's, whichever is earlier —
    // a phase may squeeze before it absorbs, or never absorb at all. A
    // squeeze that starts a digest pair right after another squeeze
    // closes an empty block and permutes it, the one before the state it
    // reads, so that block is its phase's; any other squeeze reads a state
    // an earlier item's permutation made.
    let block_of_event = |n: usize| {
        let n = n.min(events.len());
        let absorbed = image.element(elements(&events[..n])).map_or(perms, |s| s.block as usize);
        let squeezed = image.challenge(squeezes(&events[..n])).map_or(perms, |s| {
            let after_squeeze = events[..n].last().is_some_and(|e| matches!(e, Event::Squeeze));
            s.block as usize - usize::from(s.byte == 0 && after_squeeze)
        });
        absorbed.min(squeezed)
    };
    // The walk's marks: the recording run's, from the statement mark's
    // last passing.
    let from = marks.iter().rposition(|(l, _)| *l == "v.level.statement").unwrap_or(0);
    // Each cut: its segment, its first block, and the tape's events there.
    // The block an element is absorbed in, and the `Hashes` block a
    // challenge is read from.
    let elem = |e: usize| image.element(e).map_or(perms, |s| s.block as usize);
    let chal = |c: usize| image.challenge(c).map_or(perms, |s| s.block as usize - 1);
    let mut cuts: Vec<(&'static str, usize, usize)> = vec![("label and key", 0, 0), ("cap", elem(opening.root.start as usize), 0)];
    for &(label, (at, _)) in &marks[from..] {
        if let Some(name) = segment(label) {
            cuts.push((name, block_of_event(at).max(cuts[cuts.len() - 1].1), at.min(events.len())));
        }
    }
    let end = cuts[cuts.len() - 1].1;
    // The opening's runs are cut at its items' blocks, not at the marks:
    // the tape's squeezes past the last mark all count to the segment it
    // opens.
    for (name, at) in [
        ("opening: rounds", opening.point.last().map_or(0, |&c| chal(c as usize))),
        ("opening: row ū", elem(opening.message().start as usize)),
        ("opening: nonce and grind", elem(opening.message().end as usize)),
        ("opening: queries", chal(opening.queries.start as usize)),
    ] {
        cuts.push((name, at.max(end), events.len()));
    }
    cuts.push(("end", perms, events.len()));
    // Each block's segment.
    let mut seg_of = vec![0usize; perms + 1];
    for (i, w) in cuts.windows(2).enumerate() {
        let (lo, hi) = (w[0].1.min(perms + 1), w[1].1.min(perms + 1));
        seg_of[lo..hi.max(lo)].iter_mut().for_each(|s| *s = i);
    }
    (cuts, seg_of)
}

/// [`Breakdown`] of a level whose tape `tape` its walk recorded under the
/// marks `marks`, whose transcript is `image` and its opening `opening`, and
/// whose plan, its transcript placed, is `plan`.
fn breakdown(
    tape: &morps_core::trace::Tape,
    marks: &[(&'static str, (usize, usize))],
    image: &morps_core::absorb::Image,
    opening: &morps_core::query::QuerySet,
    plan: &crate::wiring::padded::Plan,
) -> Breakdown {
    use morps_core::absorb::squeezes;
    use morps_core::trace::{Arg, Node};
    use morps_hash::SLOTS;
    let perms = image.perms();
    let events = &tape.schedule();
    let (cuts, seg_of) = cut_blocks(tape, marks, image, opening);
    // Each node's block, the latest its operands read: a placed `Msg` cell
    // is slot `SLOTS·block + k` of the block its element is absorbed in,
    // and a `Ch` cell `2·(block − 1) + half` of the digest pair it is
    // squeezed from (`Placement`), so the cell's index alone is its block.
    // A call's outputs are at its inputs' latest; a few passes for the
    // calls' outputs read before their inputs.
    let dag = &tape.dag;
    let mut node_t = vec![0usize; dag.len()];
    let mut call_t = vec![0usize; tape.calls.len()];
    for _ in 0..3 {
        for (c, call) in tape.calls.iter().enumerate() {
            call_t[c] = call
                .inputs
                .iter()
                .map(|a| match *a {
                    Arg::Node(x) => node_t[x.index()],
                    Arg::Span { call: e, .. } => call_t[e as usize],
                })
                .max()
                .unwrap_or(0);
        }
        for (id, node) in dag.iter() {
            node_t[id.index()] = match node {
                Node::Challenge(j) => plan.place.ch_at.get(j as usize).map_or(0, |&h| h as usize / 2),
                Node::Msg(m) => plan.place.msg_at.get(m as usize).map_or(0, |&e| e as usize / SLOTS),
                Node::Leaf { call, .. } => call_t[call as usize],
                Node::Mul(a, b) => node_t[a.index()].max(node_t[b.index()]),
                Node::Sq(a) | Node::Frob(a, _) => node_t[a.index()],
                Node::Lin(t) => dag.terms(t).iter().map(|&(x, _)| node_t[x.index()]).max().unwrap_or(0),
                _ => 0,
            };
        }
    }
    let aux_t: Vec<usize> = tape.marks.iter().map(|m| node_t[m.index()]).collect();
    let mut segments: Vec<Segment> = Vec::new();
    for (i, w) in cuts.windows(2).enumerate() {
        let blocks = w[1].1.saturating_sub(w[0].1);
        let challenges = squeezes(&events[w[0].2..w[1].2.max(w[0].2)]);
        let aux = aux_t.iter().filter(|&&t| seg_of[t.min(perms)] == i).count();
        match segments.iter_mut().find(|s| s.name == w[0].0) {
            Some(s) => {
                s.blocks += blocks;
                s.challenges += challenges;
                s.aux += aux;
            }
            None => segments.push(Segment { name: w[0].0, blocks, challenges, aux }),
        }
    }
    Breakdown { segments }
}

/// Whether an owed object joined (`docs/recursion.md` §4.3).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Handling {
    /// Every claim on it joined one of the proof's own hosts: a fold, or
    /// the vectors' riders.
    Joined(String),
    /// A contraction: no proof folds one.
    Contraction,
    /// Any other object a cube folds ([`crate::recursion::owed::OwedPlan::outgoing`]):
    /// one whose digest, dims or call is not the proof's own, as a child
    /// under another artifact owes (never at `S`), or one of whose claims
    /// its host cannot ride.
    Separate,
}

/// **One object the level's SC consumer's child owes claims on.**
#[derive(Clone, Debug)]
pub struct OwedRow {
    /// The object.
    pub call: morps_core::claim::DeferredCall,
    /// What it is: `unpack`, `map`, `V`, `level.system`, `R`, a vector's
    /// name, or `contraction of` one.
    pub kind: String,
    /// How the level took its claims.
    pub handling: Handling,
    /// Whether the level makes the same call on its own object.
    pub own: bool,
    /// Its claims (`Z` cells).
    pub claims: usize,
    /// The point cells its claims read, and how many of them no other
    /// object's claim reads.
    pub points: (usize, usize),
    /// Its cube, and the round scalars its claims cost there.
    pub dims: (usize, usize),
}

impl OwedRow {
    /// The round scalars its claims send.
    pub fn scalars(&self) -> usize {
        self.claims * (self.dims.0 + self.dims.1)
    }
}

/// The owed objects of a level over `w`, as its case `c` takes them.
fn owed_rows<const K: usize, M: LevelMode>(
    w: &DeployedWorkload<K>,
    c: &DeployedCase<M>,
    check: &crate::recursion::selector::RegionStatement<'_>,
    tape: &morps_core::trace::Tape,
) -> Vec<OwedRow> {
    // Each group's children's calls, one child's each, by group.
    let owed: Vec<(usize, &crate::recursion::sc::Owed)> =
        c.case.lowered.systems().into_iter().enumerate().flat_map(|(g, sc)| sc.sc.shape.owed.iter().map(move |o| (g, o))).collect();
    let calls = c.owed_calls();
    let routes = check.routes().expect("the level's routes");
    // The objects a cube folds: the plan's, whatever routes name them.
    let folded = check.owed_plan().expect("the owed plan").outgoing();
    // The objects of the groups' children's files and their descendants',
    // depth first.
    let (mut generations, mut todo): (Vec<&ChildFiles>, Vec<&ChildFiles>) = (Vec::new(), w.group_files().into_iter().rev().collect());
    while let Some(l) = todo.pop() {
        generations.push(l);
        if let Below::Groups(groups, _) = &l.below {
            todo.extend(groups.iter().rev().map(|b| &*b.files));
        }
    }
    let names = ["unpack", "map", "V", "level.system", "R"];
    let kind_of = |call: &morps_core::claim::DeferredCall| -> String {
        for l in &generations {
            if l.system.as_ref().is_some_and(|(_, d)| *d == call.digest) {
                return "level.system".into();
            }
            if let Some(k) = l.cfg.digests.iter().position(|x| *x == call.digest) {
                // A level's matrices: its own two, `V`, a `level.system`
                // a group, `R`.
                let last = l.cfg.digests.len() - 1;
                return names[if k < 3 {
                    k
                } else if k == last {
                    4
                } else {
                    3
                }]
                .to_string();
            }
            if let Some(v) = l.file.iter().find(|v| v.digest == call.digest) {
                let what = match call.id.as_str() {
                    morps_iop::keccak::leaf::FIXED_CONTRACT => format!("contraction of {}", v.name),
                    _ => v.name.clone(),
                };
                return what;
            }
        }
        "unknown".into()
    };
    // The level's own deferred calls, from its tape: those on its own
    // matrices and vectors, not its owed folds' on its child's.
    let own_object = |d: &[u8; 32]| c.case.cfg.digests.contains(d) || c.case.lowered.fixed.iter().any(|v| v.digest == *d);
    let own_calls: Vec<morps_core::claim::DeferredCall> = tape
        .calls
        .iter()
        .filter_map(|x| {
            let digest = *tape.matrix_of(x)?;
            own_object(&digest).then(|| morps_core::claim::DeferredCall { id: x.id.clone(), param: x.param.clone(), digest })
        })
        .collect();
    // A point cell is its group's: `(group, cell)`.
    let cells_of = |k: usize| -> Vec<(usize, u32)> {
        let (g, o) = owed[k];
        o.point
            .iter()
            .filter_map(|x| match x {
                crate::wiring::padded::Coord::Cell(j) => Some((g, *j)),
                crate::wiring::padded::Coord::Const(_) => None,
            })
            .collect()
    };
    calls
        .iter()
        .map(|call| {
            let claims: Vec<usize> = (0..owed.len()).filter(|&k| owed[k].1.call == *call).collect();
            let mut mine: Vec<(usize, u32)> = claims.iter().flat_map(|&k| cells_of(k)).collect();
            mine.sort_unstable();
            mine.dedup();
            let others: Vec<(usize, u32)> = (0..owed.len()).filter(|k| !claims.contains(k)).flat_map(cells_of).collect();
            let exclusive = mine.iter().filter(|j| !others.contains(j)).count();
            let kind = kind_of(call);
            let dims = claims.first().map_or((0, 0), |&k| {
                let n = owed[k].1.point.len();
                match call.matrix_dims() {
                    Some((r, _)) => (r, n - r),
                    None => (n, 0),
                }
            });
            let handling = match routes.iter().find(|r| r.call == *call).filter(|_| !folded.contains(call)) {
                Some(r) => Handling::Joined(r.name.to_string()),
                None if call.id == morps_iop::keccak::leaf::FIXED_CONTRACT => Handling::Contraction,
                None => Handling::Separate,
            };
            OwedRow { own: own_calls.contains(call), call: call.clone(), kind, handling, claims: claims.len(), points: (mine.len(), exclusive), dims }
        })
        .collect()
}
