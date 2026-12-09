//! **The compile step** (`docs/zk-pads.md` §4): a level's source tape turned
//! into one system of fixed matrices `U`, `A`, `B` over `u = (p ‖ x ‖ m ‖ z ‖ d)`
//! whose batched sum is an identity in the sent elements, the pads and the
//! block's cells ([`compile`]); the [`Program`] computes `p` from the run's
//! public atoms. A pure function of the tape's canonical form (§4.8).
//!
//! Classification, the reverse pass, the layout of `p` and `u` ([`ULayout`])
//! and the `level.system` file (`write`) follow §4.1–§4.4.
//! [`Compiled::stack`] is the stacked `[U;A;B]` ([`Stack`]) read back from
//! that file; `Compiled::p_values`, [`ULayout::u`] and [`Stack::gate_sum`]
//! evaluate the system on one run, and `Compiled::source_batch` the source
//! checks, which the differential tests compare. The system's own protocol
//! is [`crate::system`] (§5).
mod graph;
mod pass;
mod program;
#[cfg(test)]
mod tests;
mod write;

use std::fmt;

#[cfg(any(test, feature = "testing"))]
use morps_field::ZipEq;
#[cfg(any(test, feature = "testing"))]
use std::collections::BTreeMap;

use morps_core::F128;
use morps_core::artifact::Canonical;
use morps_core::interp::Atoms;
use morps_core::trace::{Arg, Node};
#[cfg(any(test, feature = "testing"))]
use morps_core::trace::{NodeId, Recorded, Tape};

use super::{Stack, ULayout};

use graph::{Graph, READS_CAP};

pub use program::{Origin, Program};
pub use write::Counts;

/// A shape the reverse pass does not expand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unsupported {
    /// A product of two hidden operands neither of which is admissible.
    Product,
    /// The square of a hidden node that is not admissible.
    Square,
}

/// **Why the compile refuses a source tape** (`docs/zk-pads.md` §3.4).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompileError {
    /// The tape names what its schedule does not hold.
    Malformed(&'static str),
    /// A system check of hidden degree above 2 (rule 1).
    Degree {
        /// The check, by index into the source tape's checks.
        check: usize,
        /// Its hidden degree, 3 standing for "3 or more".
        degree: u8,
    },
    /// A system check that reads the cap.
    ReadsCap {
        /// The check.
        check: usize,
    },
    /// A leaf call with an argument of positive hidden degree (rule 2).
    HiddenLeafInput {
        /// The call, by index into the source tape's calls.
        call: usize,
    },
    /// An output of hidden degree above 1 (rule 3).
    HiddenOutput {
        /// The output, by index into the source tape's outputs.
        output: usize,
        /// Its hidden degree.
        degree: u8,
    },
    /// A product or square the pass does not expand.
    Unsupported(Unsupported),
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed(e) => write!(f, "a malformed source tape: {e}"),
            Self::Degree { check, degree } => write!(f, "check {check} has hidden degree {degree}, above 2"),
            Self::ReadsCap { check } => write!(f, "system check {check} reads the cap"),
            Self::HiddenLeafInput { call } => write!(f, "leaf call {call} has an argument of positive hidden degree"),
            Self::HiddenOutput { output, degree } => write!(f, "output {output} has hidden degree {degree}, above 1"),
            Self::Unsupported(u) => write!(f, "the reverse pass does not expand {u:?}"),
        }
    }
}

impl std::error::Error for CompileError {}

/// **Why an evaluation of the system fails**: the run does not hold what
/// the compiled system reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EvalError {
    /// An atom of this kind the run does not hold.
    Missing(&'static str),
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing(w) => write!(f, "the run holds no {w} the system reads"),
        }
    }
}

impl std::error::Error for EvalError {}

/// **An entry of `u`** (`docs/zk-pads.md` §1): a primitive, an element as
/// sent and its pad as one true value, a block cell. The order is
/// the gates' sort order (§4.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Entry {
    /// `p_0 = 1`.
    One,
    /// The primitive `p_k`, `k ≥ 1`.
    Prim(u32),
    /// A padded element's true value `v_c = x_c + m_c`.
    V(u32),
    /// Block cell `z_k`.
    Z(u32),
}

/// What a primitive is (the census's kinds, `docs/zk-pads.md` §4.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PrimKind {
    /// `p_0 = 1`.
    One,
    /// A challenge of the IOP (every one is laid out, named or not).
    Challenge,
    /// A coordinate of `λ`.
    Lambda,
    /// An input of the source tape.
    Input,
    /// A leaf output.
    Leaf,
    /// A product of the source tape's public cone.
    ConeProduct,
    /// A product of the reverse pass.
    PassProduct,
    /// A product of the `λ` weights' eq table.
    LambdaProduct,
    /// A square of the source tape's public cone.
    ConeSquare,
}

/// One entry of the laid-out `p`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Prim {
    /// The program operation computing it (`None` for `p_0`).
    pub op: Option<u32>,
    /// What it is.
    pub kind: PrimKind,
    /// Whether a row of `U`, `A` or `B` reads it (laid-out challenges need
    /// not be).
    pub named: bool,
}

/// **The compiled system** of one source tape: the `p` program and
/// layout, the gates, `u`'s layout, and which source checks and outputs
/// are what.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Compiled {
    /// The `p` program.
    pub program: Program,
    /// `p` as laid out (§2.3).
    pub p: Vec<Prim>,
    /// `u`'s layout.
    pub layout: ULayout,
    /// `[U;A;B]`, the CART matrix `level.system`, and its content hash.
    pub system: (std::sync::Arc<Stack>, [u8; 32]),
    /// What the census counts of the terms.
    pub counts: Counts,
    /// The block's cells the tape names (its run holds them, aligned).
    pub z_cells: u32,
    /// The system checks, by index into the source tape's checks: check
    /// `i` of the batch is `system_checks[i − 1]`.
    pub system_checks: Vec<u32>,
    /// The outputs of hidden degree 1, by index into the source's outputs.
    pub hidden_outputs: Vec<u32>,
    /// Each system check's weight `λ_i`, as a program operation.
    pub lambda: Vec<u32>,
    /// What each element of the source tape is, in transcript order.
    pub elements: Vec<Element>,
}

/// What an element of the source tape is to the system.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Element {
    /// Padded (kind 0): `x_c` and `m_c` at compact index `c`.
    Padded(u32),
    /// The cap's or its sample's (kind 6, before the first padded read).
    Cap,
}

/// **What one compile counts** (`docs/zk-pads.md` §4.4's census), for
/// tests and measurements.
#[cfg(any(test, feature = "testing"))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Census {
    /// The source tape's checks, the system's.
    pub checks: (usize, usize),
    /// Product terms and linear terms.
    pub terms: (usize, usize),
    /// Gates with the free pair; `n_g`; spare gates in the box.
    pub gates: (usize, u32, usize),
    /// The named primitives by kind (`One` excluded).
    pub named: BTreeMap<PrimKind, usize>,
    /// `p` as laid out (the constant and every IOP challenge included).
    pub p_len: usize,
    /// Nonzeros of `U`, `A`, `B`.
    pub nonzeros: [usize; 3],
    /// Coefficient formation: the reverse pass's products, the `λ` table's.
    pub coefficient_muls: (usize, usize),
    /// Multiplications the program spends on the named primitives (their
    /// whole cone: public cone, `λ` table and pass products).
    pub p_muls: usize,
    /// Coefficients that are one primitive at a constant, and the rest.
    pub coefficients: (usize, usize),
    /// `n_x`, `n_y`.
    pub u: (u32, u32),
}

/// **Compile a source tape**, in its canonical form (`docs/zk-pads.md` §4,
/// §4.8).
///
/// # Errors
///
/// [`CompileError`]: a system check of hidden degree above 2, one that
/// reads the cap, a leaf with a hidden argument, a hidden output of degree
/// above 1, or a shape the pass does not expand.
pub fn compile(source: Canonical) -> Result<Compiled, CompileError> {
    let g = Graph::of(source)?;
    let tape = &g.tape;
    for (call, c) in tape.calls.iter().enumerate() {
        for a in &c.inputs {
            if let Arg::Node(n) = a
                && g.deg[n.index()] > 0
            {
                return Err(CompileError::HiddenLeafInput { call });
            }
        }
    }
    let mut hidden_outputs = Vec::new();
    for (output, o) in tape.outputs.iter().enumerate() {
        match g.deg[o.index()] {
            0 => {}
            1 => hidden_outputs.push(output as u32),
            degree => return Err(CompileError::HiddenOutput { output, degree }),
        }
    }
    let (mut system_checks, mut roots) = (Vec::new(), Vec::new());
    for (check, c) in tape.checks.iter().enumerate() {
        let id = c.index() as u32;
        if g.reads[id as usize] & READS_CAP != 0 {
            return Err(CompileError::ReadsCap { check });
        } else if g.deg[id as usize] > 2 {
            return Err(CompileError::Degree { check, degree: g.deg[id as usize] });
        } else {
            system_checks.push(check as u32);
            roots.push(id);
        }
    }
    let mut terms = pass::run(&g, &roots)?;

    // The named primitives: every operation a coefficient reads, every
    // public node a form names.
    let mut named: Vec<u32> = Vec::new();
    {
        let mut nodes: Vec<u32> = Vec::new();
        let forms = terms.prod.keys().flat_map(|(a, b)| a.iter().chain(b.iter())).map(|(e, _)| *e);
        for e in forms.chain(terms.lin.keys().copied()) {
            if let Entry::Prim(i) = e {
                nodes.push(i);
            }
        }
        for i in nodes {
            named.push(pass::import(&g, &mut terms.builder, &mut terms.imported, i)?);
        }
        for lc in terms.prod.values().chain(terms.lin.values()) {
            named.extend(lc.keys().copied());
        }
    }
    named.sort_unstable();
    named.dedup();
    let mut challenges: Vec<u32> = (0..g.iop_challenges).map(|j| terms.builder.node(Node::Challenge(j), Origin::Source)).collect();
    let n_lambda = pass::lambda_bits(system_checks.len()) as u32;
    challenges.extend((0..n_lambda).map(|k| terms.builder.node(Node::Challenge(g.iop_challenges + k), Origin::Lambda)));
    let program = std::mem::take(&mut terms.builder).program();
    let mut p = lay_out(&program, &named, &challenges, g.iop_challenges)?;
    p.shrink_to_fit();
    let mut p_index = vec![u32::MAX; program.origin.len()];
    for (k, q) in p.iter().enumerate() {
        if let Some(o) = q.op {
            p_index[o as usize] = k as u32;
        }
    }

    let log2 = |n: usize| morps_core::mle::log2_ceil(n);
    let block = (tape.z_cells > 0).then(|| log2(tape.z_cells as usize));
    let prim: Vec<u32> = terms.imported.iter().map(|&o| p_index.get(o as usize).copied().unwrap_or(u32::MAX)).collect();
    let (system, hash, layout, counts) =
        write::system(&terms, &prim, &p_index, |live| ULayout::new(log2(live), log2(p.len()), log2(g.n_x as usize), g.n_x as usize, block))?;
    let lambda = terms.lambda.clone();
    let compiled = Compiled {
        program,
        p,
        system: (std::sync::Arc::new(system), hash),
        counts,
        layout,
        z_cells: tape.z_cells,
        system_checks,
        hidden_outputs,
        lambda,
        elements: g.elems,
    };
    Ok(compiled)
}

/// Lay `p` out (`docs/zk-pads.md` §2.3): the constant; every IOP challenge
/// and `λ`'s coordinates (`challenges`' operations, the first `iop_challenges`
/// the IOP's, `λ` last), in transcript order; the named inputs; the named
/// leaf outputs in call order; the named products in program order; the
/// named squares in program order.
fn lay_out(prog: &Program, named: &[u32], challenges: &[u32], iop_challenges: u32) -> Result<Vec<Prim>, CompileError> {
    let mut is_named = vec![false; prog.origin.len()];
    named.iter().for_each(|&o| is_named[o as usize] = true);
    let mut p = vec![Prim { op: None, kind: PrimKind::One, named: true }];
    for (j, &op) in challenges.iter().enumerate() {
        let kind = if j as u32 >= iop_challenges { PrimKind::Lambda } else { PrimKind::Challenge };
        p.push(Prim { op: Some(op), kind, named: is_named[op as usize] });
    }
    let mut inputs = Vec::new();
    let mut leaves = Vec::new();
    let mut products = Vec::new();
    let mut squares = Vec::new();
    for &o in named {
        let origin = prog.origin[o as usize];
        match prog.dag.node(prog.id(o)) {
            // The IOP's challenges and `λ`, laid out already.
            Node::Challenge(j) if (j as usize) < challenges.len() => {}
            Node::Input(k) => inputs.push((k, o)),
            Node::Leaf { call, out } => leaves.push(((call, out), o)),
            Node::Mul(..) => products.push((
                o,
                match origin {
                    Origin::Source => PrimKind::ConeProduct,
                    Origin::Pass => PrimKind::PassProduct,
                    Origin::Lambda => PrimKind::LambdaProduct,
                },
            )),
            Node::Sq(_) => squares.push((o, PrimKind::ConeSquare)),
            _ => return Err(CompileError::Malformed("a primitive that is neither a challenge, an input, a leaf output, a product nor a square")),
        }
    }
    inputs.sort_unstable();
    leaves.sort_unstable();
    p.extend(inputs.into_iter().map(|(_, o)| Prim { op: Some(o), kind: PrimKind::Input, named: true }));
    p.extend(leaves.into_iter().map(|(_, o)| Prim { op: Some(o), kind: PrimKind::Leaf, named: true }));
    p.extend(products.into_iter().map(|(o, kind)| Prim { op: Some(o), kind, named: true }));
    p.extend(squares.into_iter().map(|(o, kind)| Prim { op: Some(o), kind, named: true }));
    Ok(p)
}

/// The public atoms one evaluation of the system reads.
#[derive(Clone, Copy)]
pub struct Public<'a> {
    /// The source tape's inputs.
    pub inputs: &'a [F128],
    /// The atoms the source tape's interpretation resolved on the proof.
    pub atoms: &'a Atoms<F128>,
    /// `λ`'s coordinates ([`Compiled::lambda_coords`]).
    pub lambda: &'a [F128],
}

/// The committed values one evaluation of the system reads.
#[derive(Clone, Copy)]
pub struct Committed<'a> {
    /// One pad per padded element, by compact index.
    pub pads: &'a [F128],
    /// The block's cells the tape names.
    pub z: &'a [F128],
    /// `d_A`, `d_B`.
    pub free: [F128; 2],
}

impl Compiled {
    /// **The stacked matrix** `[U;A;B]`, the CART object `level.system`.
    pub fn stack(&self) -> &Stack {
        &self.system.0
    }

    /// The program's value of every operation on one run.
    ///
    /// # Errors
    ///
    /// An atom the run does not hold.
    #[cfg(any(test, feature = "testing"))]
    pub fn program_values(&self, public: &Public<'_>) -> Result<Vec<F128>, EvalError> {
        let get = |a, what| public.atoms.get(a, public.inputs).ok_or(EvalError::Missing(what));
        let first = self.lambda_challenge();
        self.program.dag.values(|n, _| match n {
            Node::Const(c) => Ok(self.program.dag.value(c)),
            Node::Input(i) => get(Recorded::Input(i), "input"),
            Node::Challenge(j) if j >= first => public.lambda.get((j - first) as usize).copied().ok_or(EvalError::Missing("λ")),
            Node::Challenge(j) => get(Recorded::Challenge(j), "challenge"),
            Node::Leaf { call, out } => get(Recorded::Leaf { call, out }, "leaf output"),
            _ => unreachable!("a program's atoms are constants, inputs, challenges and leaf outputs"),
        })
    }

    /// `λ`'s first challenge in the program: the one after the IOP's
    /// (`docs/zk-pads.md` §3.2 item 4).
    pub fn lambda_challenge(&self) -> u32 {
        self.p.iter().filter(|q| q.kind == PrimKind::Challenge).count() as u32
    }

    /// How many coordinates `λ` has, each a challenge.
    pub fn lambda_coords(&self) -> usize {
        self.p.iter().filter(|q| q.kind == PrimKind::Lambda).count()
    }

    /// **`p` on one run**, as laid out, for the differential tests; the
    /// prover reads `p` and `x` off its own run or walk
    /// (`docs/zk-pads.md` §7.1).
    ///
    /// # Errors
    ///
    /// An atom the run does not hold.
    #[cfg(any(test, feature = "testing"))]
    pub fn p_values(&self, public: &Public<'_>) -> Result<Vec<F128>, EvalError> {
        let v = self.program_values(public)?;
        Ok(self.p.iter().map(|q| q.op.map_or(F128::ONE, |o| v[o as usize])).collect())
    }

    /// The weights `λ_i` on one run, in system-check order.
    ///
    /// # Errors
    ///
    /// An atom the run does not hold.
    #[cfg(any(test, feature = "testing"))]
    pub fn lambda_values(&self, public: &Public<'_>) -> Result<Vec<F128>, EvalError> {
        let v = self.program_values(public)?;
        Ok(self.lambda.iter().map(|&o| v[o as usize]).collect())
    }

    /// **The source checks' batch, evaluated directly**: `Σ_i λ_i R_i` with
    /// every atom of `source` read at its value — `Msg` the element as sent,
    /// `Truth` the element as sent plus its pad, a block cell `z` — independent of the pass. `source` is the tape compiled.
    ///
    /// # Errors
    ///
    /// An atom the run does not hold, or committed values of the wrong length.
    #[cfg(any(test, feature = "testing"))]
    pub fn source_batch(&self, source: &Tape, public: &Public<'_>, c: &Committed<'_>) -> Result<F128, EvalError> {
        let lam = self.lambda_values(public)?;
        let vals = Truth { sys: self, source, public, c }.eval(&self.system_checks.iter().map(|&i| source.checks[i as usize]).collect::<Vec<_>>())?;
        Ok(vals.iter().zip_eq(&lam).map(|(v, l)| *l * *v).fold(F128::ZERO, |a, b| a + b))
    }

    /// **The system checks at their true values**, by source check index,
    /// those that do not vanish: what `Self::source_batch` batches, one by
    /// one (a diagnostic: an honest run lists none).
    ///
    /// # Errors
    ///
    /// As `Self::source_batch`.
    #[cfg(any(test, feature = "testing"))]
    pub fn source_failures(&self, source: &Tape, public: &Public<'_>, c: &Committed<'_>) -> Result<Vec<u32>, EvalError> {
        let vals = Truth { sys: self, source, public, c }.eval(&self.system_checks.iter().map(|&i| source.checks[i as usize]).collect::<Vec<_>>())?;
        Ok(self.system_checks.iter().zip_eq(&vals).filter(|(_, v)| !v.is_zero()).map(|(&i, _)| i).collect())
    }

    /// Source output `i` at its true value (as [`Self::source_batch`] reads
    /// nodes): for a hidden output, the value the batch hands on.
    ///
    /// # Errors
    ///
    /// As [`Self::source_batch`].
    #[cfg(any(test, feature = "testing"))]
    pub fn source_output(&self, source: &Tape, i: usize, public: &Public<'_>, c: &Committed<'_>) -> Result<F128, EvalError> {
        Ok(Truth { sys: self, source, public, c }.eval(&[source.outputs[i]])?[0])
    }

    /// **The census** (`docs/zk-pads.md` §4.4).
    #[cfg(any(test, feature = "testing"))]
    pub fn census(&self, checks: usize) -> Census {
        let stack = self.stack();
        let mut named: BTreeMap<PrimKind, usize> = BTreeMap::new();
        for q in self.p.iter().filter(|q| q.named && q.kind != PrimKind::One) {
            *named.entry(q.kind).or_default() += 1;
        }
        let muls = |o: Origin| self.program.dag.iter().filter(|&(i, _)| self.program.origin[i.index()] == o && self.program.is_product(i)).count();
        let (single, terms) = (self.counts.single, self.counts.terms.0 + self.counts.terms.1);
        let n_g = self.layout.n_g as u32;
        let gates = terms + 2;
        Census {
            checks: (checks, self.system_checks.len()),
            terms: self.counts.terms,
            gates: (gates, n_g, (1usize << n_g) - gates),
            named,
            p_len: self.p.len(),
            nonzeros: stack.nonzeros(),
            coefficient_muls: (muls(Origin::Pass), muls(Origin::Lambda)),
            p_muls: self.program.muls_for(self.p.iter().filter(|q| q.named).filter_map(|q| q.op)),
            coefficients: (single, terms - single),
            u: (self.layout.n_pads as u32, self.layout.n_y as u32),
        }
    }
}

/// The direct evaluation of [`Compiled::source_batch`]: a memo over a
/// source tape's nodes at their true values.
#[cfg(any(test, feature = "testing"))]
struct Truth<'a> {
    sys: &'a Compiled,
    source: &'a Tape,
    public: &'a Public<'a>,
    c: &'a Committed<'a>,
}

#[cfg(any(test, feature = "testing"))]
impl<'a> Truth<'a> {
    fn atom(&self, e: Node) -> Result<F128, EvalError> {
        let get = |a, what| self.public.atoms.get(a, self.public.inputs).ok_or(EvalError::Missing(what));
        let elem = |t: u32| self.sys.elements.get(t as usize).copied().ok_or(EvalError::Missing("sent element"));
        Ok(match e {
            Node::Const(v) => self.source.dag.value(v),
            Node::Input(i) => get(Recorded::Input(i), "input")?,
            Node::Challenge(j) => get(Recorded::Challenge(j), "challenge")?,
            Node::Leaf { call, out } => get(Recorded::Leaf { call, out }, "leaf output")?,
            Node::Msg(t) => get(Recorded::Msg(t), "sent element")?,
            Node::Truth(t) => match elem(t)? {
                Element::Padded(c) => get(Recorded::Msg(t), "sent element")? + *self.c.pads.get(c as usize).ok_or(EvalError::Missing("pad"))?,
                Element::Cap => return Err(EvalError::Missing("the pad of an unpadded element")),
            },
            Node::Z(k) => *self.c.z.get(k as usize).ok_or(EvalError::Missing("block cell"))?,
            Node::Lin(_) | Node::Mul(..) | Node::Sq(_) | Node::Frob(..) => unreachable!("an operation is not an atom"),
        })
    }

    /// `roots`' values, from every node's ([`morps_core::trace::Dag::values`]).
    fn eval(&self, roots: &[NodeId]) -> Result<Vec<F128>, EvalError> {
        let v = self.source.dag.values(|n, _| self.atom(n))?;
        Ok(roots.iter().map(|r| v[r.index()]).collect())
    }
}
