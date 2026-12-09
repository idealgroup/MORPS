//! The tape interpreter: the small fixed program of
//! `docs/verifier-artifact.md` §5, over the in-memory [`Tape`].
//!
//! A run is one straight-line pass over the nodes in id order, a read
//! pulling a tag-framed message through [`Replay`] and absorbing it as
//! [`crate::channel::Phase`] would, a leaf's call made at its first output,
//! then the query sets (`docs/verifier-artifact-format.md` §9). The sponge
//! is byte-identical to the generic verifier's, so a schedule divergence is
//! a challenge mismatch, and the verdict equals the `Native` run's, with
//! coarser errors (`docs/verifier-artifact.md` §7).
//!
//! Entry points: [`run`] decides a tape, [`run_proof`] walks a level's
//! compiled tape, `atoms` (test support) resolves the atoms. The caller supplies
//! the leaves in call order; one whose id differs from the recorded call is
//! an error, never a substitution.

use crate::F128;
use crate::channel::{MAX_ARITY, Replay};
use crate::error::{StreamError, VerifyError};
use crate::query::{Advice, Code, HashSink, PlainHash};
use crate::sym::{Affine, Fixed, Leaf, Slot};
use crate::trace::{Arg, Node, NodeId, Tape};
use crate::transcript::Transcript;
use morps_hash::PermSink;

/// What a tape's query sets read that the tape does not hold
/// ([`crate::query`]): the proof's advice, the codes they name, and where
/// the hashes go ([`PlainHash`] to decide, a [`crate::query::RecordHash`]
/// to keep a parent's hash witness).
pub struct Queries<'a, H> {
    /// The proof's advice, one block a set.
    pub advice: Advice<'a>,
    /// The codes the sets name, each found by its content hash
    /// ([`Code::matrix`]).
    pub fixed: &'a [&'a dyn Code],
    /// Where the hashes go.
    pub hashes: H,
}

impl Queries<'static, PlainHash> {
    /// No advice and no code: what a tape that opens nothing reads.
    pub fn none() -> Self {
        Self { advice: Advice::none(), fixed: &[], hashes: PlainHash }
    }
}

/// What one interpretation is of: the context a tape does not hold,
/// supplied by the caller (`run`, [`run_proof`]).
#[derive(Clone, Copy)]
pub struct Instance<'a> {
    /// The instantiated leaf functions, in call order.
    pub leaves: &'a [&'a dyn Leaf],
    /// Values for the tape's [`Node::Input`] nodes, in order. A deciding run
    /// (`run`, [`run_proof`]) takes only the
    /// public item its sponge's constructor absorbed ([`public_inputs`]) and
    /// refuses anything else; `atoms`, which decides nothing, takes what
    /// the witness is filled over.
    pub inputs: &'a [F128],
}

/// The inputs a deciding run of `tape` takes on `sponge`: the public item
/// its constructor absorbed, as the verifier's walk reads it — the key's two
/// elements, the parameters', then the state's ([`Transcript::key`],
/// [`Transcript::params`], [`Transcript::state`], `docs/transcript.md`
/// §2.1), zero where none was absorbed — the first `tape.inputs` of them. A
/// tape's inputs are fixed only as the public item: a value a caller hands
/// in beside the transcript is bound by nothing (`docs/transcript.md` §4.1).
///
/// # Errors
///
/// A tape reading more inputs than the public item has elements
/// ([`crate::channel::public_elems`]).
pub fn public_inputs<O: PermSink>(inputs: u32, sponge: &Transcript<O>) -> Result<Vec<F128>, VerifyError> {
    let public: Vec<F128> = crate::channel::key_elements(sponge.key())
        .into_iter()
        .chain(crate::channel::params_elements(sponge.params()))
        .chain(crate::channel::state_elements(sponge.state()))
        .collect();
    let n = inputs as usize;
    public.get(..n).map(<[F128]>::to_vec).ok_or_else(|| format!("interp: the tape reads {n} inputs, the public item has {} elements", public.len()).into())
}

/// Refuse `inputs` unless they are [`public_inputs`] on `sponge`.
fn require_public<O: PermSink>(tape: &Tape, inputs: &[F128], sponge: &Transcript<O>) -> Result<(), VerifyError> {
    if inputs != public_inputs(tape.inputs, sponge)? {
        return Err("interp: the inputs are not the public item the sponge absorbed".into());
    }
    Ok(())
}

/// **Decide `tape` against one proof**: one run ([`run_proof`]), every
/// check and every relation's constant zero, the outputs returned. A
/// relation's terms are not read: every pad is zero on a tape no opening
/// discharges (`docs/verifier-artifact-format.md` §9). `queries` is what
/// its query sets read ([`Queries::none`] for a tape that opens nothing).
///
/// `sponge` is the caller's, in the state the traced walk started from: for
/// a whole verifier, [`Transcript::keyed`] under the run's label and the
/// caller's own hash of the loaded artifact, so a proof made against any
/// other verifier diverges at the first squeeze. `inst.inputs` must be
/// [`public_inputs`] on `sponge`.
///
/// # Errors
///
/// As [`run_proof`]; [`VerifyError::reject`] at the first check or
/// relation that does not vanish.
pub fn run<R: Replay, H: HashSink>(
    tape: &Tape,
    inst: &Instance<'_>,
    queries: &mut Queries<'_, H>,
    sponge: &mut Transcript,
    replay: R,
) -> Result<Vec<F128>, VerifyError> {
    run_proof(tape, inst, queries, sponge, replay)?.0.decide()
}

/// What one run of a level's tape produces ([`run_proof`]), nothing decided.
pub struct ProofWalk {
    /// One row per relation: its nodes' values, over the pads of its slots.
    pub rows: Vec<Affine<F128>>,
    /// The checks' values, in check order.
    pub checks: Vec<F128>,
    /// The declared outputs.
    pub outputs: Vec<F128>,
    /// The challenges squeezed, in transcript order: what a caller that
    /// continues the transcript past the tape reads its inputs from. Fixed:
    /// each is a squeeze of the run's sponge.
    pub challenges: Vec<Fixed<F128>>,
}

impl ProofWalk {
    /// [`run`]'s verdict on this run: the outputs, or a refusal at `tape`
    /// of the first check or relation constant that does not vanish.
    fn decide(self) -> Result<Vec<F128>, VerifyError> {
        match self.checks.iter().chain(self.rows.iter().map(Affine::constant_part)).position(|c| !c.is_zero()) {
            Some(i) => Err(VerifyError::Reject { at: "tape", index: i }),
            None => Ok(self.outputs),
        }
    }
}

/// **Run a level's tape over a proof** (`docs/verifier-artifact-format.md`
/// §9): the relations, checks and outputs evaluated, nothing decided.
/// Returns the run and its atoms.
///
/// # Errors
///
/// `inst.inputs` other than [`public_inputs`] on `sponge`, a tape that
/// names a committed cell or a true value, and the run's refusals (`atoms`).
pub fn run_proof<R: Replay, H: HashSink, O: PermSink>(
    tape: &Tape,
    inst: &Instance<'_>,
    queries: &mut Queries<'_, H>,
    sponge: &mut Transcript<O>,
    replay: R,
) -> Result<(ProofWalk, Atoms<F128>), VerifyError> {
    require_public(tape, inst.inputs, sponge)?;
    let (vals, atoms) = valued_walk(tape, inst, queries, sponge, replay)?;
    Ok((walk_of(tape, &vals, &atoms), atoms))
}

/// **[`run_proof`]'s node values**, one a node in id order, and its atoms:
/// the run with no relation's row built, what a parent gathers a child's
/// cells from (`docs/zk-pads.md` §12.2).
///
/// # Errors
///
/// As [`run_proof`].
pub fn run_values<R: Replay, H: HashSink, O: PermSink>(
    tape: &Tape,
    inst: &Instance<'_>,
    queries: &mut Queries<'_, H>,
    sponge: &mut Transcript<O>,
    replay: R,
) -> Result<(Vec<F128>, Atoms<F128>), VerifyError> {
    require_public(tape, inst.inputs, sponge)?;
    valued_walk(tape, inst, queries, sponge, replay)
}

/// **A tape's node values at atoms handed in**: [`run_values`]' with the
/// stream's elements `msgs` and the challenges `challenges` given, every
/// call made — nothing read, absorbed or squeezed, and no query set
/// checked. What a tape computes at a transcript no sponge ran: a dummy
/// child's, whose elements and challenges are zero
/// (`docs/recursion.md` §8).
///
/// # Errors
///
/// Atoms, inputs or leaves of another count than the tape's; a call that
/// is not its leaf's.
pub fn values_at(tape: &Tape, inst: &Instance<'_>, msgs: &[F128], challenges: &[F128]) -> Result<(Vec<F128>, Atoms<F128>), VerifyError> {
    let Instance { leaves, inputs } = *inst;
    if (inputs.len(), leaves.len(), msgs.len(), challenges.len()) != (tape.inputs as usize, tape.calls.len(), tape.msgs as usize, tape.challenges as usize) {
        return Err("interp: inputs, leaves or atoms of another count than the tape's".into());
    }
    let mut outs: Vec<Option<Vec<F128>>> = vec![None; tape.calls.len()];
    let vals = tape.dag.values(|node, vals| -> Result<F128, VerifyError> {
        Ok(match node {
            Node::Const(c) => tape.dag.value(c),
            Node::Input(i) => inputs[i as usize],
            Node::Challenge(j) => challenges[j as usize],
            Node::Msg(t) => msgs[t as usize],
            Node::Truth(_) | Node::Z(_) => F128::ZERO,
            Node::Leaf { call, out } => {
                make_call(tape, leaves, &mut outs, call as usize, vals)?;
                *outs[call as usize].as_deref().expect("just made").get(out as usize).ok_or("interp: a call's output out of range")?
            }
            Node::Lin(_) | Node::Mul(..) | Node::Sq(..) | Node::Frob(..) => unreachable!("an operation is not an atom"),
        })
    })?;
    for k in 0..tape.calls.len() {
        make_call(tape, leaves, &mut outs, k, &vals)?;
    }
    let leaves = outs.into_iter().map(|o| o.expect("every call made")).collect();
    Ok((vals, Atoms { msgs: msgs.to_vec(), challenges: challenges.to_vec(), leaves }))
}

/// **A run's walk read off its node values** ([`run_values`]): the
/// relations' rows, the checks, the outputs and the challenges, what
/// [`run_proof`] returns.
pub fn walk_of(tape: &Tape, vals: &[F128], atoms: &Atoms<F128>) -> ProofWalk {
    let at = |n: &NodeId| vals[n.index()];
    let challenges = atoms.challenges.iter().map(|&c| Fixed::new(c)).collect();
    ProofWalk { rows: rows_of(tape, vals), checks: tape.checks.iter().map(at).collect(), outputs: tape.outputs.iter().map(at).collect(), challenges }
}

/// [`walk`] over a tape that names no committed cell or true value, which
/// have no value in an interpretation (§9).
fn valued_walk<R: Replay, H: HashSink, O: PermSink>(
    tape: &Tape,
    inst: &Instance<'_>,
    queries: &mut Queries<'_, H>,
    sponge: &mut Transcript<O>,
    replay: R,
) -> Result<(Vec<F128>, Atoms<F128>), VerifyError> {
    if let Some((_, n)) = tape.dag.iter().find(|(_, n)| matches!(n, Node::Z(_) | Node::Truth(_))) {
        return Err(format!("interp: the tape names {n:?}, which has no value in an interpretation").into());
    }
    walk(tape, inst, queries, sponge, replay)
}

/// The relations' rows over the node values `vals`: each one's constant
/// and its nonzero coefficients, on their pads' slots.
fn rows_of(tape: &Tape, vals: &[F128]) -> Vec<Affine<F128>> {
    let at = |n: &NodeId| vals[n.index()];
    tape.relations
        .iter()
        .map(|r| {
            let terms = r.terms.iter().map(|(slot, c)| (Slot::Msg(*slot), at(c))).filter(|(_, c)| !c.is_zero()).collect();
            Affine::from_parts(at(&r.constant), terms)
        })
        .collect()
}

/// Whether any leaf call's arguments read the run's inputs
/// ([`Node::Input`]), directly or through an earlier leaf's outputs, over
/// every call but those whose id is in `exempt`. When
/// none does, a tape's atoms do not depend on its inputs ([`run_proof`]). An exempt call is one a
/// reader recomputes from something else than the run's atoms —
/// a padded parent's vector MLEs, which its system refills from their rows
/// blocks (`docs/zk-pads.md` §12.2 item 3) — neither reads nor carries an
/// input. One pass in id order, a call's answer made at its first output.
pub fn leaves_read_inputs_but(tape: &Tape, exempt: &[&str]) -> bool {
    /// Whether call `k` reads an input, `reads` the nodes' so far.
    fn call(tape: &Tape, exempt: &[&str], k: usize, reads: &[bool], by_call: &mut [Option<bool>]) -> bool {
        if let Some(r) = by_call[k] {
            return r;
        }
        let c = &tape.calls[k];
        let r = !exempt.contains(&c.id.as_str())
            && c.inputs.iter().any(|a| match *a {
                Arg::Node(n) => reads.get(n.index()).copied().unwrap_or(true),
                Arg::Span { call: j, .. } => (j as usize) >= k || call(tape, exempt, j as usize, reads, by_call),
            });
        by_call[k] = Some(r);
        r
    }
    let mut by_call = vec![None; tape.calls.len()];
    let mut reads: Vec<bool> = Vec::with_capacity(tape.dag.len());
    for (_, node) in tape.dag.iter() {
        let r = match node {
            Node::Input(_) => true,
            Node::Leaf { call: k, .. } => by_call.get(k as usize).is_none() || call(tape, exempt, k as usize, &reads, &mut by_call),
            n => tape.dag.operands(n).any(|c| reads[c.index()]),
        };
        reads.push(r);
    }
    (0..tape.calls.len()).any(|k| call(tape, exempt, k, &reads, &mut by_call))
}

/// **The shared run** (`docs/verifier-artifact-format.md` §9): one pass
/// over the node ids ([`Dag::values`](crate::trace::Dag::values)), each
/// value written once from earlier ones. A read's first element takes the
/// message from the stream and absorbs it, a challenge is squeezed, a call
/// is made at its first output (the rest after the pass); then the query sets,
/// in order. Returns every node's value and the atoms. A committed cell or
/// a true value is a placeholder zero here: a run that reads values refuses a tape
/// that names one ([`run_proof`]), and no call reads one (the decoder's
/// rule, `crate::artifact::decode_tape`).
fn walk<R: Replay, H: HashSink, O: PermSink>(
    tape: &Tape,
    inst: &Instance<'_>,
    queries: &mut Queries<'_, H>,
    sponge: &mut Transcript<O>,
    replay: R,
) -> Result<(Vec<F128>, Atoms<F128>), VerifyError> {
    let Instance { leaves, inputs } = *inst;
    if inputs.len() != tape.inputs as usize {
        return Err(format!("interp: {} inputs supplied, tape names {}", inputs.len(), tape.inputs).into());
    }
    if leaves.len() != tape.calls.len() {
        return Err(format!("interp: {} leaves supplied, tape records {} calls", leaves.len(), tape.calls.len()).into());
    }
    let mut run = Run {
        tape,
        leaves,
        inputs,
        sponge,
        replay,
        read: 0,
        msgs: Vec::with_capacity(tape.msgs as usize),
        chs: Vec::with_capacity(tape.challenges as usize),
        outs: vec![None; tape.calls.len()],
    };
    let vals = tape.dag.values(|n, vals| run.atom(n, vals))?;
    // Same both-directions count check the channel's finalize performs.
    if !run.replay.is_eof() {
        return Err(StreamError::Trailing.into());
    }
    for k in 0..tape.calls.len() {
        run.call(k, &vals)?;
    }
    let Run { msgs, chs, outs, .. } = run;
    let outs = outs.into_iter().map(|o| o.expect("every call made")).collect();
    let before = if tape.query_sets.is_empty() { Vec::new() } else { crate::query::before(tape.schedule()) };
    for set in &tape.query_sets {
        let crate::query::Target::Code { matrix, .. } = set.target;
        let hash = *tape.matrices.get(matrix as usize).ok_or("interp: a query set names a matrix the table lacks")?;
        let code = queries
            .fixed
            .iter()
            .find(|l| l.matrix() == hash)
            .ok_or_else(|| VerifyError::Setup(format!("interp: no matrix supplied for a query set's {:02x}{:02x}..", hash[0], hash[1])))?;
        let o = crate::query::resolve(set, &before, &msgs, &chs, *code)?;
        crate::query::check(&o, &mut queries.advice, &mut queries.hashes)?;
    }
    if !queries.advice.done() {
        return Err(StreamError::Trailing.into());
    }
    Ok((vals, Atoms { msgs, challenges: chs, leaves: outs }))
}

/// One run's state as its pass reads it: the stream and the sponge, the
/// atoms so far, and its calls' outputs, each made once.
struct Run<'a, R, O: PermSink> {
    tape: &'a Tape,
    leaves: &'a [&'a dyn Leaf],
    inputs: &'a [F128],
    sponge: &'a mut Transcript<O>,
    replay: R,
    /// The events passed ([`Tape::events`]), the next read among those after.
    read: usize,
    msgs: Vec<F128>,
    chs: Vec<F128>,
    outs: Vec<Option<Vec<F128>>>,
}

impl<R: Replay, O: PermSink> Run<'_, R, O> {
    /// Atom `node`'s value, `vals` the nodes' before it: the next read's
    /// first element reads and absorbs its message, the next challenge is
    /// squeezed.
    fn atom(&mut self, node: Node, vals: &[F128]) -> Result<F128, VerifyError> {
        let get =
            |xs: &[F128], i: u32, what: &str| xs.get(i as usize).copied().ok_or_else(|| VerifyError::from(format!("interp: {what} {i} out of schedule order")));
        Ok(match node {
            Node::Const(c) => self.tape.dag.value(c),
            Node::Input(i) => get(self.inputs, i, "input")?,
            Node::Challenge(j) => {
                if j as usize == self.chs.len() {
                    self.chs.push(self.sponge.challenge());
                }
                get(&self.chs, j, "challenge")?
            }
            // A true value places its read as `Msg` does; its value is a placeholder.
            n @ (Node::Msg(t) | Node::Truth(t)) => {
                if t as usize == self.msgs.len() {
                    self.next_read()?;
                }
                if n == Node::Msg(t) { get(&self.msgs, t, "message")? } else { F128::ZERO }
            }
            Node::Leaf { call, out } => {
                self.call(call as usize, vals)?;
                get(self.outs[call as usize].as_deref().expect("just made"), out, &format!("call {call}'s output"))?
            }
            Node::Z(_) => F128::ZERO,
            Node::Lin(_) | Node::Mul(..) | Node::Sq(..) | Node::Frob(..) => unreachable!("an operation is not an atom"),
        })
    }

    /// The next read: its message from the stream, absorbed tag-framed.
    fn next_read(&mut self) -> Result<(), VerifyError> {
        // The events in node order: the squeezes before this read are behind it.
        let (tag, arity) = loop {
            let &(_, e) = self.tape.events.get(self.read).ok_or("interp: an element past the tape's reads")?;
            self.read += 1;
            if let Some(r) = e.read() {
                break r;
            }
        };
        let mut buf = [F128::ZERO; MAX_ARITY];
        let buf = &mut buf[..arity as usize];
        if !self.replay.get(tag, buf) {
            return Err(StreamError::Exhausted { tag }.into());
        }
        self.sponge.absorb_tagged(tag, buf);
        self.msgs.extend_from_slice(buf);
        Ok(())
    }

    /// Make call `k`, once ([`make_call`]).
    fn call(&mut self, k: usize, vals: &[F128]) -> Result<(), VerifyError> {
        make_call(self.tape, self.leaves, &mut self.outs, k, vals)
    }
}

/// Make call `k` of `tape` with `leaves[k]` into `outs`, once, its spans'
/// calls first, `vals` the nodes' so far: every node argument must be among
/// them, and the leaf's id, params and output count the recorded call's.
fn make_call(tape: &Tape, leaves: &[&dyn Leaf], outs: &mut [Option<Vec<F128>>], k: usize, vals: &[F128]) -> Result<(), VerifyError> {
    if outs.get(k).ok_or_else(|| format!("interp: leaf call {k} out of range"))?.is_some() {
        return Ok(());
    }
    let rec = &tape.calls[k];
    let mut ins: Vec<F128> = Vec::with_capacity(rec.n_inputs());
    for arg in &rec.inputs {
        match *arg {
            Arg::Node(n) => ins.push(*vals.get(n.index()).ok_or_else(|| format!("interp: call {k} reads node {}, numbered after its output", n.index()))?),
            Arg::Span { call, from, to } => {
                if call as usize >= k {
                    return Err(format!("interp: call {k} reads a span of call {call}").into());
                }
                make_call(tape, leaves, outs, call as usize, vals)?;
                let made = outs[call as usize].as_deref().expect("just made");
                ins.extend_from_slice(made.get(from as usize..to as usize).ok_or_else(|| format!("interp: span {call}.{from}..{to} out of range"))?);
            }
        }
    }
    let leaf = leaves[k];
    if leaf.id() != rec.id {
        return Err(format!("interp: call {k} is {} on the tape, {} was supplied", rec.id, leaf.id()).into());
    }
    if leaf.param() != rec.param {
        return Err(format!("interp: call {k} ({}) was supplied with different parameters", rec.id).into());
    }
    let got = leaf.eval(&ins);
    if got.len() != rec.outs as usize {
        return Err(format!("interp: leaf {} produced {} values, tape records {}", rec.id, got.len(), rec.outs).into());
    }
    outs[k] = Some(got);
    Ok(())
}

// ------------------------------------------------------------ a staged run

/// The transcript atoms a staged run reads ([`Staged`]), `None` for one
/// not yet known (`docs/zk-pads.md` §7.1).
pub trait Known {
    /// Element `t` of the stream.
    fn msg(&self, t: u32) -> Option<F128>;
    /// Challenge `j`.
    fn challenge(&self, j: u32) -> Option<F128>;
}

/// **A tape's run in stages** (`docs/zk-pads.md` §7.1): [`run_proof`]'s
/// values, each stage the cone of its roots over the atoms a [`Known`]
/// holds, nothing absorbed or squeezed; a cone that reads an atom not yet
/// known is refused. Each call is made once, across stages, and only when a
/// cone reads it.
pub struct Staged<'a> {
    tape: &'a Tape,
    inst: Instance<'a>,
    outs: Vec<Option<Vec<F128>>>,
}

impl<'a> Staged<'a> {
    /// A staged run of `tape` over `inst`, nothing evaluated.
    ///
    /// # Errors
    ///
    /// `inst`'s counts not the tape's.
    pub fn new(tape: &'a Tape, inst: Instance<'a>) -> Result<Self, VerifyError> {
        if inst.inputs.len() != tape.inputs as usize || inst.leaves.len() != tape.calls.len() {
            return Err(format!(
                "interp: {} inputs and {} leaves for a tape of {} and {}",
                inst.inputs.len(),
                inst.leaves.len(),
                tape.inputs,
                tape.calls.len()
            )
            .into());
        }
        Ok(Self { tape, inst, outs: vec![None; tape.calls.len()] })
    }

    /// **One stage**: the cone of `roots` and of `calls`' arguments
    /// evaluated over `known`'s atoms, and `calls` made; the node values,
    /// zero outside the cone.
    ///
    /// # Errors
    ///
    /// The cone reads an atom `known` does not hold, a committed cell or a
    /// true value (§9), or a call refuses.
    pub fn advance(&mut self, known: &impl Known, roots: &[NodeId], calls: &[usize]) -> Result<Vec<F128>, VerifyError> {
        let tape = self.tape;
        // The cone: operands, and a leaf output's call's arguments.
        let mut cone = vec![false; tape.dag.len()];
        let (mut nodes, mut todo): (Vec<NodeId>, Vec<usize>) = (roots.to_vec(), calls.to_vec());
        let mut seen_call = vec![false; tape.calls.len()];
        loop {
            while let Some(k) = todo.pop() {
                if std::mem::replace(&mut seen_call[k], true) {
                    continue;
                }
                for a in &tape.calls[k].inputs {
                    match *a {
                        Arg::Node(n) => nodes.push(n),
                        Arg::Span { call, .. } => todo.push(call as usize),
                    }
                }
            }
            let Some(n) = nodes.pop() else { break };
            if std::mem::replace(&mut cone[n.index()], true) {
                continue;
            }
            let node = tape.dag.node(n);
            if let Node::Leaf { call, .. } = node {
                todo.push(call as usize);
            }
            nodes.extend(tape.dag.operands(node));
        }
        let Instance { leaves, inputs } = self.inst;
        let outs = &mut self.outs;
        let vals = tape.dag.values(|n, vals: &[F128]| -> Result<F128, VerifyError> {
            if !cone[vals.len()] {
                return Ok(F128::ZERO);
            }
            Ok(match n {
                Node::Const(c) => tape.dag.value(c),
                Node::Input(i) => inputs[i as usize],
                Node::Challenge(j) => known.challenge(j).ok_or("interp: a challenge the run does not know")?,
                Node::Msg(t) => known.msg(t).ok_or("interp: an element the run does not know")?,
                Node::Leaf { call, out } => {
                    make_call(tape, leaves, outs, call as usize, vals)?;
                    *outs[call as usize].as_deref().expect("just made").get(out as usize).ok_or("interp: a call's output out of range")?
                }
                n => return Err(format!("interp: the run reads {n:?}, which has no value in an interpretation").into()),
            })
        })?;
        for &k in calls {
            make_call(tape, leaves, outs, k, &vals)?;
        }
        Ok(vals)
    }

    /// Call `k`'s outputs, once made.
    pub fn outputs(&self, k: usize) -> Option<&[F128]> {
        self.outs.get(k)?.as_deref()
    }

    /// The relations' rows over a stage's values ([`Self::advance`] with
    /// every relation node among its roots, [`Tape::relation_nodes`]): what
    /// [`run_proof`] returns as its rows.
    pub fn rows(&self, vals: &[F128]) -> Vec<Affine<F128>> {
        rows_of(self.tape, vals)
    }
}

/// A tape's atoms resolved against a proof: what a witness generator
/// cannot compute for itself (everything else in a tape is arithmetic over
/// these). They come from the interpreter's own walk.
#[derive(Clone, Debug, Default)]
pub struct Atoms<V> {
    /// Proof elements, in transcript order.
    pub msgs: Vec<V>,
    /// Squeezed challenges, in transcript order.
    pub challenges: Vec<V>,
    /// Each leaf call's outputs, in call order.
    pub leaves: Vec<Vec<F128>>,
}

impl Atoms<F128> {
    /// The atom `a` names, `inputs` the run's inputs; `None` for one the run
    /// has not made.
    pub fn get(&self, a: crate::trace::Recorded, inputs: &[F128]) -> Option<F128> {
        use crate::trace::Recorded;
        match a {
            Recorded::Msg(t) => self.msgs.get(t as usize).copied(),
            Recorded::Challenge(j) => self.challenges.get(j as usize).copied(),
            Recorded::Input(i) => inputs.get(i as usize).copied(),
            Recorded::Leaf { call, out } => self.leaves.get(call as usize)?.get(out as usize).copied(),
        }
    }

    /// `next`'s atoms after these: a sub-protocol's, as its phase closes.
    pub(crate) fn extend(&mut self, next: Self) {
        self.msgs.extend(next.msgs);
        self.challenges.extend(next.challenges);
        self.leaves.extend(next.leaves);
    }
}

/// Resolve a tape's atoms against a proof, without deciding anything. A
/// source tape resolves its atoms too: its checks reach pads and committed
/// cells, which the run takes as zero, but no call's argument does (the
/// decoder's rule, a recording's refusal). The checks' values are the
/// generator's business
/// (`morps_snark::wiring::padded::Plan::gathered`).
///
/// It decides nothing but the query sets, which read no input, so
/// `inst.inputs` are the ones the witness is filled
/// over, which may be other than the public item `sponge` absorbed (a child
/// filled for its parent, `morps_snark::recursion::honest::fill`); only
/// their count is checked. Test support.
#[cfg(any(test, feature = "testing"))]
pub fn atoms<R: Replay, H: HashSink>(
    tape: &Tape,
    inst: &Instance<'_>,
    queries: &mut Queries<'_, H>,
    sponge: &mut Transcript,
    replay: R,
) -> Result<Atoms<F128>, VerifyError> {
    walk(tape, inst, queries, sponge, replay).map(|(_, atoms)| atoms)
}

/// Deciding runs over inputs nothing fixed: a standalone fragment's tape
/// whose inputs stand for a claim its caller hands it (a layer's claimed
/// sum, a chain's point), which no transcript absorbed. Test-only, and
/// named so a reader finds every such run (`docs/transcript.md` §4.1):
/// a production run takes the public item ([`public_inputs`]).
#[cfg(any(test, feature = "testing"))]
pub mod assume_fixed {
    use super::{Atoms, Instance, ProofWalk};
    use crate::F128;
    use crate::channel::Replay;
    use crate::error::VerifyError;
    use crate::trace::Tape;
    use crate::transcript::Transcript;

    /// [`super::run`] taking `inst.inputs` as given.
    pub fn run<R: Replay>(tape: &Tape, inst: &Instance<'_>, sponge: &mut Transcript, replay: R) -> Result<Vec<F128>, VerifyError> {
        run_proof(tape, inst, sponge, replay)?.0.decide()
    }

    /// [`super::run_proof`] taking `inst.inputs` as given.
    pub fn run_proof<R: Replay>(tape: &Tape, inst: &Instance<'_>, sponge: &mut Transcript, replay: R) -> Result<(ProofWalk, Atoms<F128>), VerifyError> {
        let (vals, atoms) = super::valued_walk(tape, inst, &mut super::Queries::none(), sponge, replay)?;
        Ok((super::walk_of(tape, &vals, &atoms), atoms))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trace::Event;

    use crate::testing::fixture::Given;
    use crate::trace::{Build, LeafCall, Relation};

    /// A setup refusal's text: what these tests read.
    fn setup(e: &VerifyError) -> &str {
        match e {
            VerifyError::Setup(s) => s,
            e => panic!("not a setup refusal: {e:?}"),
        }
    }

    fn f(v: u128) -> F128 {
        F128::from_u128(v)
    }

    /// **A deciding run's inputs are the public item its sponge absorbed**
    /// (`docs/transcript.md` §4.1): a tape outputting its four
    /// inputs returns the key's and the state's elements on a sponge keyed
    /// with them, and refuses any other value, at both meanings; on a sponge
    /// keyed with a key alone the state is zero; no tape reads a fifth.
    #[test]
    fn a_deciding_run_takes_only_the_absorbed_public_item() {
        let nb = Build::default();
        let key = [0x5au8; 32];
        let state = [0x6bu8; 32];
        let item = crate::channel::public_item(&key, &[], &state);
        let tape = Tape {
            events: Vec::new(),
            marks: Vec::new(),
            msgs: 0,
            challenges: 0,
            inputs: 4,
            z_cells: 0,
            calls: vec![],
            checks: vec![],
            relations: Vec::new(),
            outputs: (0..4).map(|i| nb.input(i)).collect(),
            matrices: Vec::new(),
            deferred: Vec::new(),
            query_sets: Vec::new(),
            dag: nb.dag(),
        }
        .scheduled(&[]);
        let keyed = || Transcript::keyed(crate::transcript::Keyed::new(b"interp-test", &item));
        let none = || Given(Default::default());
        let [k0, k1] = crate::channel::key_elements(&key);
        let [s0, s1] = crate::channel::state_elements(&state);
        let public = [k0, k1, s0, s1];
        assert_eq!(public_inputs(tape.inputs, &keyed()).unwrap(), public);
        let at = |inputs: &[F128]| run(&tape, &Instance { leaves: &[], inputs }, &mut Queries::none(), &mut keyed(), none());
        assert_eq!(at(&public), Ok(public.to_vec()));
        let mut wrong = public;
        wrong[2] += F128::ONE;
        assert!(setup(&at(&wrong).unwrap_err()).contains("not the public item"));
        let supplied = run_proof(&tape, &Instance { leaves: &[], inputs: &wrong }, &mut Queries::none(), &mut keyed(), none());
        assert!(matches!(supplied, Err(VerifyError::Setup(ref s)) if s.contains("not the public item")));

        // A key alone leaves the state zero, as the verifier's walk reads it
        // (`Transcript::state`).
        let mut key_only = Transcript::keyed(crate::transcript::Keyed::new(b"interp-test", &key));
        assert_eq!(public_inputs(tape.inputs, &key_only).unwrap(), [k0, k1, F128::ZERO, F128::ZERO]);
        let refused = run(&tape, &Instance { leaves: &[], inputs: &public }, &mut Queries::none(), &mut key_only, none());
        assert!(setup(&refused.unwrap_err()).contains("not the public item"));
        let wide = Tape { inputs: 5, ..tape };
        assert!(setup(&public_inputs(wide.inputs, &keyed()).unwrap_err()).contains("reads 5 inputs"));

        // A parameter sits between the key and the state
        // (`docs/network-parameters.md` §2.2): a fifth input.
        let param = [0x7cu8; 16];
        let with = crate::channel::public_item(&key, &param, &state);
        let p0 = crate::channel::params_elements(&param)[0];
        assert_eq!(public_inputs(wide.inputs, &Transcript::keyed(crate::transcript::Keyed::new(b"interp-test", &with))).unwrap(), [k0, k1, p0, s0, s1]);
    }

    /// **A staged run is the one-pass run, stage by stage**: a node of the
    /// first read and squeeze is their run's value once they are known; one
    /// of the second is refused until then.
    #[test]
    fn a_staged_run_is_the_run_stage_by_stage() {
        struct Log(Vec<F128>, Vec<F128>);
        impl Known for Log {
            fn msg(&self, t: u32) -> Option<F128> {
                self.0.get(t as usize).copied()
            }
            fn challenge(&self, j: u32) -> Option<F128> {
                self.1.get(j as usize).copied()
            }
        }
        let nb = Build::default();
        let early = nb.add(nb.msg(0), nb.mul(nb.ch(0), nb.msg(1)));
        let late = nb.add(nb.mul(early, nb.ch(1)), nb.add(nb.msg(2), nb.input(0)));
        let tape = Tape {
            marks: Vec::new(),
            events: Vec::new(),
            msgs: 3,
            challenges: 2,
            inputs: 1,
            z_cells: 0,
            calls: vec![],
            checks: vec![],
            relations: Vec::new(),
            outputs: vec![early, late],
            matrices: Vec::new(),
            deferred: Vec::new(),
            query_sets: Vec::new(),
            dag: nb.dag(),
        }
        .scheduled(&[Event::ReadMsg { tag: 0x04, arity: 2 }, Event::Squeeze, Event::ReadMsg { tag: 0x05, arity: 1 }, Event::Squeeze]);
        let msgs = vec![f(3), f(9), f(27)];
        let mut ts = Transcript::new(b"staged");
        ts.absorb_tagged(0x04, &msgs[..2]);
        let r = ts.challenge();
        ts.absorb_tagged(0x05, &msgs[2..]);
        let s = ts.challenge();
        let inst = Instance { leaves: &[], inputs: &[f(5)] };
        let want =
            assume_fixed::run_proof(&tape, &inst, &mut Transcript::new(b"staged"), Given([(0x04, msgs[..2].to_vec()), (0x05, msgs[2..].to_vec())].into()))
                .expect("the run")
                .0
                .outputs;
        // Scheduling renumbers the nodes: the outputs name them.
        let (early, late) = (tape.outputs[0], tape.outputs[1]);
        let mut run = Staged::new(&tape, inst).expect("a staged run");
        let first = Log(msgs[..2].to_vec(), vec![r]);
        assert_eq!(run.advance(&first, &[early], &[]).expect("ready")[early.index()], want[0]);
        assert!(
            matches!(run.advance(&first, &[late], &[]), Err(VerifyError::Setup(s)) if s.contains("an element the run does not know")),
            "a node of the second read is not ready"
        );
        let all = Log(msgs, vec![r, s]);
        assert_eq!(run.advance(&all, &[late], &[]).expect("ready")[late.index()], want[1]);
    }

    /// A hand-built tape: read one 2-element message, squeeze, and check
    /// `m0 + r·m1 + input = claimed`. Accepts exactly when the check
    /// value matches, rejects a tampered message, and refuses a
    /// mis-supplied leaf — the id gate.
    #[test]
    fn a_hand_built_tape_decides_its_relation() {
        let nb = Build::default();
        struct Wrong;
        impl Leaf for Wrong {
            fn id(&self) -> &'static str {
                "test.wrong"
            }
            fn eval(&self, _: &[F128]) -> Vec<F128> {
                vec![]
            }
        }

        let m0 = nb.msg(0);
        let m1 = nb.msg(1);
        let r = nb.ch(0);
        let x = nb.input(0);
        // m0 + r*m1 + x (char 2: equality as a vanishing sum).
        let check = nb.add(nb.add(m0, nb.mul(r, m1)), x);
        let tape = Tape {
            events: Vec::new(),
            marks: Vec::new(),
            msgs: 2,
            challenges: 1,
            inputs: 1,
            z_cells: 0,
            calls: vec![],
            checks: vec![check],
            relations: Vec::new(),
            outputs: vec![nb.msg(0)],
            matrices: Vec::new(),
            deferred: Vec::new(),
            query_sets: Vec::new(),
            dag: nb.dag(),
        }
        .scheduled(&[Event::ReadMsg { tag: 0x04, arity: 2 }, Event::Squeeze]);

        let run_with = |vals: [F128; 2], claim_from: &dyn Fn(F128) -> F128| {
            // Recompute the honest claim against the same sponge walk.
            let mut ts = Transcript::new(b"interp-test");
            ts.absorb_tagged(0x04, &vals);
            let r = ts.challenge();
            let input = claim_from(vals[0] + r * vals[1]);
            let replay = Given([(0x04, vals.to_vec())].into());
            let mut t = Transcript::new(b"interp-test");
            // The input stands for a claim handed in: nothing absorbed it.
            assume_fixed::run(&tape, &Instance { leaves: &[], inputs: &[input] }, &mut t, replay)
        };

        assert_eq!(run_with([f(3), f(9)], &|honest| honest), Ok(vec![f(3)]));
        let bad = run_with([f(3), f(9)], &|honest| honest + F128::ONE);
        assert_eq!(bad, Err(VerifyError::Reject { at: "tape", index: 0 }));

        // **The proof must be exhausted** (`docs/verifier-artifact-format.md`
        // §9): the honest stream with one element past the schedule is
        // refused, at both meanings, though every relation holds.
        let vals = [f(3), f(9)];
        let mut ts = Transcript::new(b"interp-test");
        ts.absorb_tagged(0x04, &vals);
        let input = vals[0] + ts.challenge() * vals[1];
        let trailing = || Given([(0x04, vals.to_vec()), (0x04, vec![f(1), f(2)])].into());
        let inst = Instance { leaves: &[], inputs: &[input] };
        assert_eq!(
            assume_fixed::run(&tape, &inst, &mut Transcript::new(b"interp-test"), trailing()),
            Err(StreamError::Trailing.into()),
            "a trailing message was left unread"
        );
        assert!(
            matches!(assume_fixed::run_proof(&tape, &inst, &mut Transcript::new(b"interp-test"), trailing()), Err(VerifyError::Stream(StreamError::Trailing))),
            "a trailing message was left unread in a level's run"
        );

        // A tape that records a call must be given the same leaf back.
        let tape2 = Tape {
            events: Vec::new(),
            marks: Vec::new(),
            msgs: 0,
            challenges: 0,
            inputs: 0,
            z_cells: 0,
            calls: vec![LeafCall { id: "test.leaf".into(), param: vec![], inputs: vec![], outs: 1, matrix: None }],
            checks: vec![],
            relations: Vec::new(),
            outputs: vec![],
            matrices: Vec::new(),
            deferred: Vec::new(),
            query_sets: Vec::new(),
            dag: Default::default(),
        }
        .scheduled(&[]);
        let err = run(&tape2, &Instance { leaves: &[&Wrong], inputs: &[] }, &mut Queries::none(), &mut Transcript::new(b"interp-test"), Given([].into()))
            .unwrap_err();
        // The id gate's own text: a leaf of the wrong id also gives the
        // wrong count, whose refusal names the call's id too.
        assert_eq!(setup(&err), "interp: call 0 is test.leaf on the tape, test.wrong was supplied", "id gate");

        // The same id with other parameters: the param gate.
        struct Other;
        impl Leaf for Other {
            fn id(&self) -> &'static str {
                "test.leaf"
            }
            fn eval(&self, _: &[F128]) -> Vec<F128> {
                vec![F128::ONE]
            }
            fn param(&self) -> Vec<F128> {
                vec![F128::ONE]
            }
        }
        let err = run(&tape2, &Instance { leaves: &[&Other], inputs: &[] }, &mut Queries::none(), &mut Transcript::new(b"interp-test"), Given([].into()))
            .unwrap_err();
        assert_eq!(setup(&err), "interp: call 0 (test.leaf) was supplied with different parameters", "param gate");
    }

    /// The toy's relation over `(x₀, x₁, x₂)`:
    /// `σ + r·x₁ + x₂ + m₀ + r·m₁ + m₂`, with the output `r·x₁`.
    fn relation_tape() -> Tape {
        let nb = Build::default();
        let m = |t: u32| nb.msg(t);
        let r = nb.ch(0);
        let one = nb.c(F128::ONE);
        let product = nb.mul(r, m(1));
        let constant = nb.add(nb.add(m(0), product), m(2));
        Tape {
            msgs: 3,
            challenges: 1,
            relations: vec![Relation { constant, terms: vec![(0, one), (1, r), (2, one)] }],
            outputs: vec![product, m(2)],
            dag: nb.dag(),
            ..Tape::default()
        }
        .scheduled(&[Event::ReadMsg { tag: 0x0F, arity: 1 }, Event::Squeeze, Event::ReadMsg { tag: 0x0C, arity: 2 }])
    }

    /// The KATs' honest stream at sent values `x`: `x₂` the one that makes
    /// `σ + r·v₁ + v₂` vanish at true values `v = x + m`.
    fn kat_stream(x0: F128, x1: F128, m: [F128; 3]) -> Vec<u8> {
        let mut t = Transcript::new(b"kat-toy");
        t.absorb_tagged(0x0F, &[x0]);
        let r = t.challenge();
        let x2 = (x0 + m[0]) + r * (x1 + m[1]) + m[2];
        [x0, x1, x2].iter().flat_map(|&v| v.to_le_bytes()).collect()
    }

    use morps_field::hex::encode as hex;

    fn plain() -> Instance<'static> {
        Instance { leaves: &[], inputs: &[] }
    }

    /// **The node each kind means, and a true value has none** (rule G2): a
    /// deciding run refuses a check that reaches a true value.
    #[test]
    fn a_deciding_run_refuses_a_true_value() {
        let nb = Build::default();
        let tape = Tape { msgs: 1, checks: vec![nb.truth(0)], dag: nb.dag(), ..Tape::default() }.scheduled(&[Event::ReadMsg { tag: 0x04, arity: 1 }]);
        let got = run(&tape, &plain(), &mut Queries::none(), &mut Transcript::new(b"interp-test"), Given([(0x04, vec![F128::ZERO])].into()));
        assert!(setup(&got.unwrap_err()).contains("no value"));
    }

    /// **A tape-only run decides a relation's constant as a check**, its
    /// terms not read (`docs/verifier-artifact-format.md` §9): the toy's
    /// relation at no pads on the honest stream at no pads accepts; moved, it
    /// is refused.
    #[test]
    fn a_tape_only_run_decides_each_constant() {
        let tape = relation_tape();
        let good = kat_stream(f(0x1111), f(0x2222), [F128::ZERO; 3]);
        run(&tape, &plain(), &mut Queries::none(), &mut Transcript::new(b"kat-toy"), crate::wire::ProofReader::new(&good)).expect("accepted");
        let mut bad = good.clone();
        bad[16 * 2] ^= 1;
        let got = run(&tape, &plain(), &mut Queries::none(), &mut Transcript::new(b"kat-toy"), crate::wire::ProofReader::new(&bad));
        assert_eq!(got, Err(VerifyError::Reject { at: "tape", index: 0 }));
    }

    /// **The cross-implementation KAT of a tape-only artifact**
    /// (`docs/verifier-artifact-format.md` §3, §4): the toy's tape with its
    /// check `σ + r·x₁ + x₂` under `MORPSA20`, an honest proof of it, and the
    /// run's outputs, pinned so the other implementations are held to the
    /// same bytes (`python/morpsa/test_kats.py`'s `test_source_tape_kat`).
    #[test]
    fn the_source_tape_kat() {
        let mut tape = relation_tape();
        tape.checks = vec![tape.relations.remove(0).constant];
        let bytes = crate::artifact::encode_tape(&tape);
        let proof = kat_stream(f(0x1111), f(0x2222), [F128::ZERO; 3]);
        let outs = run(&tape, &plain(), &mut Queries::none(), &mut Transcript::new(b"kat-toy"), crate::wire::ProofReader::new(&proof)).expect("accepted");
        let outs: Vec<String> = outs.iter().map(|o| format!("{:032x}", o.to_u128())).collect();
        assert_eq!(hex(&bytes), SOURCE_KAT_ARTIFACT);
        assert_eq!(hex(&proof), SOURCE_KAT_PROOF);
        assert_eq!(outs, SOURCE_KAT_OUTPUTS);
        let mut bad = proof.clone();
        bad[0] ^= 1;
        assert_eq!(
            run(&tape, &plain(), &mut Queries::none(), &mut Transcript::new(b"kat-toy"), crate::wire::ProofReader::new(&bad)).err(),
            Some(VerifyError::Reject { at: "tape", index: 0 }),
            "a moved claim accepted"
        );
    }

    const SOURCE_KAT_ARTIFACT: &str = concat!(
        "4d4f525053413230030000000100000000000000000000000200000001000000000000000000000001000000",
        "0100000000000000010000000000000000000000000000000000000001000000020000000000000000000000",
        "0000000003000000000000000000000000000000010000000000000000000000020000000000000000000000",
        "00000000060000000100000000000000000000000000000010000f01020000000010000c0203020000000601",
        "000000020000000f0300040100050000000400000003000000",
    );
    const SOURCE_KAT_PROOF: &str = "111100000000000000000000000000002222000000000000000000000000000068f75ddb2b4f6b1883952ee21eabc76d";
    const SOURCE_KAT_OUTPUTS: [&str; 2] = ["6dc7ab1ee22e9583186b4f2bdb5de679", "6dc7ab1ee22e9583186b4f2bdb5df768"];

    /// **The cross-implementation KAT of the relations section**
    /// (`docs/verifier-artifact-format.md` §5): the toy's relation under
    /// `MORPSA20`, a proof padded at committed pads `m`, and its row at the
    /// run's values, pinned: its constant and its pad coefficients, and the
    /// row at the committed pads is zero — a moved pad or element is not.
    /// `python/morpsa/test_kats.py`'s `test_padded_row_kat` evaluates the same
    /// row at the same pads.
    #[test]
    fn the_padded_row_kat() {
        let tape = relation_tape();
        let bytes = crate::artifact::encode_tape(&tape);
        let (back, _) = crate::artifact::decode_tape(&bytes).expect("the tape decodes");
        let pads = [f(0x5151), f(0x6262), f(0x7373)];
        let proof = kat_stream(f(0x1111), f(0x2222), pads);
        let walk = |tape: &Tape, proof: &[u8]| {
            assume_fixed::run_proof(tape, &plain(), &mut Transcript::new(b"kat-toy"), crate::wire::ProofReader::new(proof)).expect("the level's run").0
        };
        let rows = walk(&back, &proof).rows;
        let at = |pads: &[F128; 3]| {
            rows[0].eval(|s| match s {
                Slot::Msg(t) => pads[*t as usize],
                Slot::Z(_) => unreachable!("a relation names pads"),
            })
        };
        assert_eq!(at(&pads), F128::ZERO, "the honest row vanishes at the committed pads");
        assert_ne!(at(&[pads[0] + F128::ONE, pads[1], pads[2]]), F128::ZERO, "a moved pad");
        let coefs: Vec<String> = rows[0].linear_part().iter().map(|(s, c)| format!("{s:?}={:032x}", c.to_u128())).collect();
        let row = format!("{:032x} {}", rows[0].constant_part().to_u128(), coefs.join(" "));
        assert_eq!(hex(&bytes), PADDED_KAT_ARTIFACT);
        assert_eq!(hex(&proof), PADDED_KAT_PROOF);
        assert_eq!(row, PADDED_KAT_ROW);
        let mut bad = proof.clone();
        bad[16 * 2] ^= 1;
        let moved = walk(&back, &bad).rows;
        assert_ne!(
            moved[0].eval(|s| match s {
                Slot::Msg(t) => pads[*t as usize],
                Slot::Z(_) => unreachable!(),
            }),
            F128::ZERO,
            "a moved element"
        );
    }

    const PADDED_KAT_ARTIFACT: &str = concat!(
        "4d4f525053413230030000000100000000000000000000000200000001000000010000000000000001000000",
        "0100000000000000010000000000000000000000000000000000000001000000020000000000000000000000",
        "0000000003000000000000000000000000000000000000000100000003000000020000000000000000000000",
        "00000000090000000100000000000000000000000000000010000f01020000000010000c0203020000000601",
        "000000020000000f030004010000000000000500000003000000000000000600000001000000010000000200",
        "0000060000000400000003000000",
    );
    const PADDED_KAT_PROOF: &str = "1111000000000000000000000000000022220000000000000000000000000000e4d192428f3dca1142f40d150d53f0c7";
    const PADDED_KAT_ROW: &str = "aa37f813f72361c109a172a499cf268c Msg(0)=00000000000000000000000000000001 Msg(1)=bc7b64a5e9dd89be6f672008fec3c9df Msg(2)=00000000000000000000000000000001";
}
